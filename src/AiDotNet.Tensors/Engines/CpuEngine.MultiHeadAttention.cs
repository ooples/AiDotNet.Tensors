using System;
using System.Buffers;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Compilation.Serialization;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <summary>
    /// Fused multi-head attention forward — does Q/K/V projection, multi-head
    /// reshape, scaled dot-product attention, and output projection in a
    /// single call. Returns <c>[B, seq, dModel]</c>.
    ///
    /// <para>
    /// Equivalent to chaining the existing primitives:
    /// </para>
    /// <code>
    /// q   = TensorMatMul(input, qWeight)                  // [B, seq, dModel]
    /// k   = TensorMatMul(input, kWeight)                  // [B, seq, dModel]
    /// v   = TensorMatMul(input, vWeight)                  // [B, seq, dModel]
    /// q   = q.Reshape(B, seq, numHeads, dHead).Permute(0,2,1,3)   // [B, H, seq, dH]
    /// k   = k.Reshape(B, seq, numHeads, dHead).Permute(0,2,1,3)
    /// v   = v.Reshape(B, seq, numHeads, dHead).Permute(0,2,1,3)
    /// out = ScaledDotProductAttention(q, k, v)            // [B, H, seq, dH]
    /// out = out.Permute(0,2,1,3).Reshape(B, seq, dModel)
    /// out = TensorMatMul(out, outWeight)                  // [B, seq, dModel]
    /// </code>
    ///
    /// <para>
    /// Why the wrapper exists at all when the parts already exist: the AIsEval
    /// fair-comparison rerun (issue #436 P0) showed Transformer
    /// <c>Predict()</c> at <c>bs=128</c> was <b>16.8× slower than PyTorch</b>
    /// (233 ms vs 13.85 ms). The MHA forward path
    /// (<c>AiDotNet.NeuralNetworks.Layers.MultiHeadAttentionLayer</c>) records
    /// 5+ ops on the autograd tape per call (Q proj, K proj, V proj, SDPA,
    /// output proj — plus the reshapes), each entering and exiting a
    /// <c>GraphMode</c>-aware recording path. Inference doesn't need any of
    /// those tape entries. Bundling the whole MHA chain into one engine call
    /// that explicitly bypasses graph mode reduces 5 dispatches to 1 and
    /// reclaims the autograd-recording overhead. The float fast path goes
    /// further: it calls <see cref="SimdGemm.Sgemm"/> directly for all four
    /// GEMMs and writes Q/K/V into <c>[B, heads, seq, dHead]</c> layout
    /// inline (so the four large strided-transpose materializations that
    /// dominated the wrapper's cost are gone).
    /// </para>
    ///
    /// <para>
    /// <b>Training.</b> Under an active <c>GradientTape</c> a float call records one fused node whose backward
    /// recomputes the attention from the saved softmax log-sum-exp; other element types and streamed-quantized weights
    /// record the decomposed, differentiable chain. Either way gradients reach the input and all four weights.
    /// </para>
    /// </summary>
    /// <param name="input">[B, seq, dModel] input sequence.</param>
    /// <param name="qWeight">[dModel, dModel] query projection.</param>
    /// <param name="kWeight">[dModel, dModel] key projection.</param>
    /// <param name="vWeight">[dModel, dModel] value projection.</param>
    /// <param name="outWeight">[dModel, dModel] output projection.</param>
    /// <param name="numHeads">Number of attention heads. Must divide dModel.</param>
    public virtual Tensor<T> MultiHeadAttentionForward<T>(
        Tensor<T> input,
        Tensor<T> qWeight,
        Tensor<T> kWeight,
        Tensor<T> vWeight,
        Tensor<T> outWeight,
        int numHeads,
        Tensor<bool>? mask = null)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (qWeight is null) throw new ArgumentNullException(nameof(qWeight));
        if (kWeight is null) throw new ArgumentNullException(nameof(kWeight));
        if (vWeight is null) throw new ArgumentNullException(nameof(vWeight));
        if (outWeight is null) throw new ArgumentNullException(nameof(outWeight));
        if (mask is not null)
            GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);
        if (input.Rank != 3)
            throw new ArgumentException($"MultiHeadAttentionForward expects rank-3 input [B, seq, dModel]; got rank {input.Rank}.", nameof(input));
        if (numHeads <= 0)
            throw new ArgumentOutOfRangeException(nameof(numHeads), "numHeads must be positive.");

        int batch = input.Shape[0];
        int seqLen = input.Shape[1];
        int dModel = input.Shape[2];

        if (dModel % numHeads != 0)
            throw new ArgumentException($"dModel ({dModel}) must be divisible by numHeads ({numHeads}).", nameof(numHeads));
        int dHead = dModel / numHeads;

        if (qWeight.Rank != 2 || qWeight.Shape[0] != dModel || qWeight.Shape[1] != dModel)
            throw new ArgumentException($"qWeight must be [{dModel}, {dModel}].", nameof(qWeight));
        if (kWeight.Rank != 2 || kWeight.Shape[0] != dModel || kWeight.Shape[1] != dModel)
            throw new ArgumentException($"kWeight must be [{dModel}, {dModel}].", nameof(kWeight));
        if (vWeight.Rank != 2 || vWeight.Shape[0] != dModel || vWeight.Shape[1] != dModel)
            throw new ArgumentException($"vWeight must be [{dModel}, {dModel}].", nameof(vWeight));
        if (outWeight.Rank != 2 || outWeight.Shape[0] != dModel || outWeight.Shape[1] != dModel)
            throw new ArgumentException($"outWeight must be [{dModel}, {dModel}].", nameof(outWeight));

        if (GraphMode.IsActive)
        {
            // Compiled training must retain a differentiable primitive graph. Compiled inference,
            // however, must preserve this fused operation as one replay step; decomposing it there
            // recreates the dispatch/transposition cliff this kernel exists to avoid.
            if (!GraphMode.IsInferenceTrace)
            {
                var expandedMask = ExpandAttentionMaskForGraph(mask, batch, numHeads, seqLen, seqLen);
                return MultiHeadAttentionForwardGraph(
                    input, qWeight, kWeight, vWeight, outWeight,
                    expandedMask, batch, seqLen, dModel, numHeads, dHead);
            }

            var scope = GraphMode.Current!; scope.BindEngineIfUnset(this);
            var graphInputs = new[] { input, qWeight, kWeight, vWeight, outWeight };
            var capturedMask = mask;
            var savedState = new object[PlanFormatConstants.MultiHeadAttentionSavedStateCount];
            savedState[PlanFormatConstants.MultiHeadAttentionNumHeadsStateIndex] = numHeads;
            if (mask is not null)
            {
                // A snapshot: the saved state is serialized with the plan and rebuilt into a tensor of its own.
                savedState[PlanFormatConstants.MultiHeadAttentionMaskDataStateIndex] = mask.ReadFlattened().ToArray();
                savedState[PlanFormatConstants.MultiHeadAttentionMaskShapeStateIndex] = (int[])mask._shape.Clone();
            }
            return scope.RecordVariadic(
                LazyNodeType.MultiHeadAttentionForward,
                "MultiHeadAttentionForward",
                graphInputs,
                (int[])input._shape.Clone(),
                (eng, output) =>
                {
                    if (eng.TryGet<DirectGpuTensorEngine>(out var gpu)
                        && gpu.TryMultiHeadAttentionForwardInto(
                            output, graphInputs[0], graphInputs[1], graphInputs[2], graphInputs[3], graphInputs[4],
                            numHeads, capturedMask))
                    {
                        return;
                    }
                    var eager = eng.MultiHeadAttentionForward(
                        graphInputs[0], graphInputs[1], graphInputs[2], graphInputs[3], graphInputs[4],
                        numHeads, capturedMask);
                    DirectGpuTensorEngine.CopyResultInto(eng, eager, output);
                }, backwardFn: AiDotNet.Tensors.Engines.Autodiff.BackwardFunctions<T>.ReplayUnderTape(eng => eng.MultiHeadAttentionForward(
                        graphInputs[0], graphInputs[1], graphInputs[2], graphInputs[3], graphInputs[4],
                        numHeads, capturedMask)),
                savedState);
        }

        // Under an eager gradient tape the fused kernels below would return a tensor with no backward edge: every
        // gradient through the attention (input and all four weights) silently became zero. The decomposed chain
        // records each step, so a training call gets the gradients the composition defines.
        if (DifferentiableOps.ThreadTapeActive())
        {
            // Float with plain weights: one fused tape node (CpuEngine.MultiHeadAttentionBackward.cs), computed on the host.
            // Streamed int8 / int4 weights and other element types record the decomposed chain, and so does a GPU engine
            // falling back here (no kernel for a shape): its chain still dispatches each op to the GPU.
            if (typeof(T) == typeof(float) && !SupportsGpu && !HasStreamingQuantizedWeight(qWeight, kWeight, vWeight, outWeight))
            {
                ValidateMhaMask(mask, batch, numHeads, seqLen, seqLen);
                return (Tensor<T>)(object)MultiHeadAttentionForwardFloatTrain(
                    (Tensor<float>)(object)input, (Tensor<float>)(object)qWeight, (Tensor<float>)(object)kWeight,
                    (Tensor<float>)(object)vWeight, (Tensor<float>)(object)outWeight,
                    mask, batch, seqLen, dModel, numHeads, dHead);
            }
            var expandedMask = ExpandAttentionMaskForGraph(mask, batch, numHeads, seqLen, seqLen);
            return MultiHeadAttentionForwardGraph(
                input, qWeight, kWeight, vWeight, outWeight,
                expandedMask, batch, seqLen, dModel, numHeads, dHead);
        }

        // Float fast path: direct SimdGemm + in-layout Q/K/V scratch + a
        // single output-projection transpose. Avoids the 4 strided-transpose
        // materializations and 4 Tensor<float> intermediates that the
        // generic-T path goes through. This is the path that closes the
        // AIsEval Transformer-inference gap.
        if (typeof(T) == typeof(float))
            return (Tensor<T>)(object)MultiHeadAttentionForwardFloat(
                (Tensor<float>)(object)input,
                (Tensor<float>)(object)qWeight,
                (Tensor<float>)(object)kWeight,
                (Tensor<float>)(object)vWeight,
                (Tensor<float>)(object)outWeight,
                mask,
                batch, seqLen, dModel, numHeads, dHead);

        // Double fast path (#478 / #1675): the generic-T path below materializes the FULL
        // [B*heads, seq, seq] attention scores + weights + four strided-transpose tensors per call,
        // none pooled (scores exceed ArrayPool.Shared's 2^20-element bucket). At paper scale that is
        // ~50x the float path's allocation per MHA layer (measured 54x), and the resulting GC/heap
        // churn — not the math — is what makes a <double> transformer forward ~65x slower than
        // <float> on a memory-bounded host. Route double through the same per-head, single-reused-
        // scratch structure the float fast path uses (no full-scores matrix, no transpose buffers).
        if (typeof(T) == typeof(double))
            return (Tensor<T>)(object)MultiHeadAttentionForwardDouble(
                (Tensor<double>)(object)input,
                (Tensor<double>)(object)qWeight,
                (Tensor<double>)(object)kWeight,
                (Tensor<double>)(object)vWeight,
                (Tensor<double>)(object)outWeight,
                mask, batch, seqLen, dModel, numHeads, dHead);

        return MultiHeadAttentionForwardGeneric(
            input, qWeight, kWeight, vWeight, outWeight, mask,
            batch, seqLen, dModel, numHeads, dHead);
    }

    /// <summary>
    /// Float32 fast path. Calls <see cref="SimdGemm.Sgemm"/> directly for normal
    /// weights and the no-upcast int8/int4 kernels for streamed weights, writes
    /// Q/K/V into <c>[B, heads, seq, dHead]</c>
    /// layout inline via a small post-GEMM scatter (one O(B*seq*dModel)
    /// memory pass instead of three through <see cref="Tensor{T}.Transpose"/>),
    /// reuses pooled scratch buffers across the whole call, and only
    /// constructs <see cref="Tensor{T}"/> wrappers at the boundaries with
    /// <see cref="ScaledDotProductAttention{T}"/>.
    /// </summary>
    [MethodImpl(Hot)]
    private unsafe Tensor<float> MultiHeadAttentionForwardFloat(
        Tensor<float> input,
        Tensor<float> qWeight, Tensor<float> kWeight, Tensor<float> vWeight, Tensor<float> outWeight,
        Tensor<bool>? mask,
        int batch, int seqLen, int dModel, int numHeads, int dHead)
    {
        int totalRows = batch * seqLen;
        var pool = ArrayPool<float>.Shared;

#if NET5_0_OR_GREATER
        // Resolve the kernel-ready forms before touching any weight span. AsSpan is the
        // intentional generic fallback that dequantizes a streamed weight to fp32; doing
        // that for four paper-scale attention matrices defeated streaming and was visible
        // as TensorBase.DequantizeStreamingInt8 in exact-model traces.
        var qQ8 = qWeight.GetMaterializedStreamingInt8();
        var kQ8 = kWeight.GetMaterializedStreamingInt8();
        var vQ8 = vWeight.GetMaterializedStreamingInt8();
        var oQ8 = outWeight.GetMaterializedStreamingInt8();
        var qQ4 = qQ8 is null ? qWeight.GetMaterializedStreamingInt4() : null;
        var kQ4 = kQ8 is null ? kWeight.GetMaterializedStreamingInt4() : null;
        var vQ4 = vQ8 is null ? vWeight.GetMaterializedStreamingInt4() : null;
        var oQ4 = oQ8 is null ? outWeight.GetMaterializedStreamingInt4() : null;
        bool hasQuantizedProjection = qQ8 is not null || kQ8 is not null || vQ8 is not null || oQ8 is not null
            || qQ4 is not null || kQ4 is not null || vQ4 is not null || oQ4 is not null;
#else
        StreamingInt8Weight? qQ8 = null, kQ8 = null, vQ8 = null, oQ8 = null;
        StreamingInt4Weight? qQ4 = null, kQ4 = null, vQ4 = null, oQ4 = null;
        bool hasQuantizedProjection = false;
#endif

        // Fused QKV projection: one [B*seq, dModel] @ [dModel, 3*dModel] GEMM
        // instead of three @ [dModel, dModel]. Reads `input` once (vs 3×), one
        // dispatch (vs 3), and a wider N=3*dModel that the SIMD microkernel
        // utilizes far better than N=dModel — #476 root-cause-2 (managed
        // projection GEMM quality). Output rows are [q(dModel)|k(dModel)|v(dModel)].
        int dModel3 = 3 * dModel;
        // #436: batch-fused path. With small projection weights, one dispatch runs every stage for whole batch
        // elements on one worker: [seq, dModel] @ fusedW, each head's attention, @ outWeight. No barrier between the
        // stages and no [B*seq, 3*dModel] intermediate to round-trip through the caches; the three-phase path below
        // pays a fork/join and a pass over B*seq rows per phase.
        // Fewer batch elements than workers leaves workers idle on the fused path, which the three-phase path's parallel
        // GEMMs do not, once an element's projection is big enough to matter: a batch-8 ViT (65 x 192 tokens, 7.2M
        // multiply-adds an element) took 14.5 ms fused against 13.6 three-phase on 32 threads, while a batch-8 transformer
        // (32 x 64, 0.4M) took 0.66-0.73 fused against 1.04-1.10.
        int mhaWorkers = Math.Min(CpuParallelSettings.MaxDegreeOfParallelism, PersistentParallelExecutor.Instance.MaxParticipants);
        bool underfilledHeavyBatch = batch < mhaWorkers && (long)seqLen * dModel * dModel3 > MhaBatchFusedMaxElementMacsUnderfilled;
        bool batchFused = !hasQuantizedProjection && MhaBatchFusedEnabled && batch > 1
            && (long)dModel * dModel3 <= MhaBatchFusedMaxWeightFloats && !underfilledHeavyBatch;
        var qkvFlatBuf = batchFused ? System.Array.Empty<float>() : pool.Rent(totalRows * dModel3);
        // Quantized kernels produce one contiguous projection at a time; normal fp32
        // retains the faster single fused-QKV GEMM. Rent only the scratch each route uses.
        var fusedWBuf = hasQuantizedProjection ? null : pool.Rent(dModel * dModel3);
        var projectionBuf = hasQuantizedProjection ? pool.Rent(totalRows * dModel) : null;
        var concatBuf = batchFused ? System.Array.Empty<float>() : pool.Rent(totalRows * dModel); // [B*seq, dModel] attention output, pre out-proj

        var output = AutoTensorCache.RentOrAllocate<float>(new[] { batch, seqLen, dModel });

        try
        {
            // ---- Fused Q/K/V projection. ----
            // Concatenate [qW | kW | vW] column-wise into a [dModel, 3*dModel]
            // weight once (cheap: dModel*3*dModel = ~48 KB at the AIsEval shape),
            // then ONE GEMM input[B*seq, dModel] @ fusedW[dModel, 3*dModel] ->
            // qkvFlat[B*seq, 3*dModel]. Each output row is [q|k|v].
            var inputArray = ReadOnlyKernelArray.Of(input.ReadRealized());
            ReadOnlySpan<float> inputSpan = inputArray.AsSpan(0, totalRows * dModel);
            int batchSeqRows = totalRows;
            if (hasQuantizedProjection)
            {
                ProjectMhaFloat(inputArray, qWeight, qQ8, qQ4, projectionBuf!, batchSeqRows, dModel);
                CopyMhaProjection(projectionBuf!, qkvFlatBuf, batchSeqRows, dModel, dModel3, 0);
                ProjectMhaFloat(inputArray, kWeight, kQ8, kQ4, projectionBuf!, batchSeqRows, dModel);
                CopyMhaProjection(projectionBuf!, qkvFlatBuf, batchSeqRows, dModel, dModel3, dModel);
                ProjectMhaFloat(inputArray, vWeight, vQ8, vQ4, projectionBuf!, batchSeqRows, dModel);
                CopyMhaProjection(projectionBuf!, qkvFlatBuf, batchSeqRows, dModel, dModel3, 2 * dModel);
            }
            else
            {
                using var qWSLease = qWeight.Lease();
                var qWS = qWSLease.Span;
                using var kWSLease = kWeight.Lease();
                var kWS = kWSLease.Span;
                using var vWSLease = vWeight.Lease();
                var vWS = vWSLease.Span;
                var fW = fusedWBuf!.AsSpan();
                for (int kk = 0; kk < dModel; kk++)
                {
                    int dstRow = kk * dModel3;
                    qWS.Slice(kk * dModel, dModel).CopyTo(fW.Slice(dstRow, dModel));
                    kWS.Slice(kk * dModel, dModel).CopyTo(fW.Slice(dstRow + dModel, dModel));
                    vWS.Slice(kk * dModel, dModel).CopyTo(fW.Slice(dstRow + 2 * dModel, dModel));
                }
                if (batchFused)
                {
                    // A lease, not GetDataArray: the raw-array accessor marks the result escaped, which stops its
                    // array from ever being recycled, so each call would allocate (and page in) a fresh large output.
                    using (var outLease = output.LeaseArray())
                        MultiHeadAttentionBatchFused(inputArray, fusedWBuf!, outWeight, mask, outLease.Array,
                            batch, seqLen, dModel, numHeads, dHead);
                    return output;
                }
                using (Profiling.Profiler.OpScope("MHA.QKVproj"))
                SimdGemm.Sgemm(
                    inputSpan, dModel, false,
                    fusedWBuf.AsSpan(0, dModel * dModel3), dModel3, false,
                    qkvFlatBuf.AsSpan(0, totalRows * dModel3),
                    batchSeqRows, dModel, dModel3);
            }

            // ---- Transpose-fused SDPA (#476 root-cause-2). ----
            // Instead of three full [B,seq,dModel]→[B,H,seq,dHead] transpose
            // passes + buffers, an SDPA output buffer, and an inverse-transpose
            // pass, fold the per-head gather straight into the SDPA loop: each
            // (b,h) worker GATHERS its Q/K/V slice from the fused qkvFlat buffer
            // (K gathered already-transposed), runs Q·Kᵀ → softmax → P·V, and
            // SCATTERS the result directly into concatBuf at [B,seq,H,dHead] =
            // [B*seq,dModel]. Removes 4 transpose passes + 4 pooled buffers; the
            // gather/scatter is the same byte movement but fused with the GEMMs
            // (per-slice locality, no separate memory round-trips).
            double scaleVal = 1.0 / Math.Sqrt(dHead);
            using (Profiling.Profiler.OpScope("MHA.SDPA"))
            MultiHeadAttentionFusedSdpa(
                qkvFlatBuf, dModel3, /*qCol*/0, /*kCol*/dModel, /*vCol*/2 * dModel,
                mask, scaleVal,
                batch, numHeads, seqLen, dHead,
                concatBuf, dModel);

            // ---- Output projection: [B*seq, dModel] @ outWeight [dModel, dModel] -> output. ----
            using (Profiling.Profiler.OpScope("MHA.OutProj"))
            if (hasQuantizedProjection)
            {
                ProjectMhaFloat(
                    concatBuf, outWeight, oQ8, oQ4,
                    (float[])(object)output.GetDataArrayUnmarked(), batchSeqRows, dModel);
            }
            else
            {
                using var outWeightKeep1 = new KeepAliveScope(outWeight);
                using var outputKeep1 = new KeepAliveScope(output);
                SimdGemm.Sgemm(
                    concatBuf.AsSpan(0, totalRows * dModel), dModel, false,
                    outWeight.AsSpanUnmarked(), dModel, false,
                    output.AsWritableSpanUnmarked(),
                    batchSeqRows, dModel, dModel);
            }

            return output;
        }
        finally
        {
            if (!batchFused) pool.Return(qkvFlatBuf);
            if (fusedWBuf is not null) pool.Return(fusedWBuf);
            if (projectionBuf is not null) pool.Return(projectionBuf);
            if (!batchFused) pool.Return(concatBuf);
        }
    }

    /// <summary>Projects one MHA matrix without dequantizing a streamed weight.</summary>
    private static void ProjectMhaFloat(
        [ReadOnlyOperand] float[] input,
        Tensor<float> weight,
        StreamingInt8Weight? q8,
        StreamingInt4Weight? q4,
        float[] output,
        int rows,
        int dModel)
    {
#if NET5_0_OR_GREATER
        if (q8 is not null && q8.Rows == dModel && q8.K == dModel)
        {
            SimdGemm.SgemmWithInt8RowScaledCachedB(
                input, q8.Data, q8.Scales, output, rows, dModel, dModel);
            return;
        }

        if (q4 is not null && q4.Rows == dModel && q4.K == dModel)
        {
            SimdGemm.SgemmWithInt4GroupScaledDispatch(
                input, q4.Data, q4.GroupScales, q4.GroupSize,
                output, rows, dModel, dModel);
            return;
        }
#endif

        using var weightKeep1 = new KeepAliveScope(weight);
        SimdGemm.Sgemm(
            input.AsSpan(0, rows * dModel), dModel, false,
            weight.AsSpanUnmarked(), dModel, false,
            output.AsSpan(0, rows * dModel), rows, dModel, dModel);
    }

    /// <summary>
    /// Scatters one projection's rows into a column block of the interleaved concat buffer.
    /// </summary>
    /// <remarks>
    /// The MHA fast paths keep Q, K and V side by side in a single rented buffer so the three
    /// projection GEMMs write into one allocation; this places <paramref name="source"/> at
    /// <paramref name="destinationColumn"/> within a row of <paramref name="destinationStride"/>.
    /// </remarks>
    [MethodImpl(Hot)]
    private static void CopyMhaProjection(
        float[] source, float[] destination,
        int rows, int dModel, int destinationStride, int destinationColumn)
    {
        for (int row = 0; row < rows; row++)
        {
            source.AsSpan(row * dModel, dModel).CopyTo(
                destination.AsSpan(row * destinationStride + destinationColumn, dModel));
        }
    }

    /// <summary>
    /// Broadcasts one attention-mask axis index per the IEngine contract (the mask is broadcastable
    /// to [batch, heads, seq_q, seq_k]): a size-1 axis maps EVERY index to 0 (NumPy-style), so a
    /// shared mask such as [1, 1, seq, seq] or [batch, 1, seq, seq] is read correctly instead of
    /// indexing past its bounds. Returns <paramref name="idx"/> unchanged when the axis is full-sized.
    /// </summary>
    private static int BroadcastMaskIndex(int idx, int dimSize) => dimSize == 1 ? 0 : idx;

    /// <summary>
    /// Transpose-fused scaled-dot-product attention for the MHA float path
    /// (#476 root-cause-2). Reads Q/K/V for each (batch, head) slice DIRECTLY
    /// from the fused QKV projection buffer — no separate [B,H,seq,dHead]
    /// transpose passes or buffers — runs Q·Kᵀ → scaled+masked softmax → P·V
    /// per slice, and scatters the result straight into <paramref name="concat"/>
    /// in [B, seq, H, dHead] = [B*seq, dModel] layout (ready for the output
    /// projection, no inverse transpose).
    /// </summary>
    /// <param name="qkv">Fused projection buffer; row r=(b*seq+s) has stride
    /// <paramref name="qkvRowStride"/>; q/k/v blocks start at qCol/kCol/vCol and
    /// within a block the per-head layout is [..., h*dHead + d].</param>
    [MethodImpl(Hot)]
    private unsafe void MultiHeadAttentionFusedSdpa(
        float[] qkv, int qkvRowStride, int qCol, int kCol, int vCol,
        Tensor<bool>? mask, double scaleValue,
        int batch, int heads, int seq, int dHead,
        float[] concat, int dModel)
    {
        int bhCount = batch * heads;
        float scaleF = (float)scaleValue;
        var pool = System.Buffers.ArrayPool<float>.Shared;

        // Per-slice scratch (see SdpaSliceFloat): Q [seq×dHead] | V [seq×dHead] | Kᵀ [dHead×seq] | scores [seq×seq].
        int scratchLen = 3 * seq * dHead + seq * seq;

        // Mask broadcasting (IEngine contract: the attention mask is broadcastable to
        // [batch, heads, seq_q, seq_k] — e.g. [1,1,seq,seq] shared-causal or [batch,1,seq,seq]
        // per-batch padding). A size-1 dimension maps every index to 0 (NumPy-style); without this
        // a broadcast mask would index past its bounds (IndexOutOfRangeException / wrong data).
        int mB = mask is null ? 1 : mask.Shape[0];
        int mH = mask is null ? 1 : mask.Shape[1];
        int mSq = mask is null ? 1 : mask.Shape[2];
        int mSk = mask is null ? 1 : mask.Shape[3];

        // Parallelize over batch·heads using the SAME PersistentParallelExecutor as
        // the GEMMs/LayerNorm (NOT Parallel.For/ThreadPool) — a second pool in the
        // forward pass oversubscribed the cores and forced park/wakeup between ops.
        // One pool keeps workers hot across QKV-GEMM → SDPA → out-proj. Each chunk
        // rents scratch once and strides over its (b,h) slices.
        int _sdpaChunks = Math.Max(1, Math.Min(bhCount, CpuParallelSettings.MaxDegreeOfParallelism));
        PersistentParallelExecutor.Instance.Execute(_sdpaChunks, [MethodImpl(Hot)] (chunk) =>
        {
            var scratch = pool.Rent(scratchLen);
            try
            {
                for (int bh = chunk; bh < bhCount; bh += _sdpaChunks)
                {
                    int b = bh / heads;
                    int h = bh % heads;
                    SdpaSliceFloat(qkv, qkvRowStride, b * seq, qCol, kCol, vCol, h, mask,
                        BroadcastMaskIndex(b, mB), BroadcastMaskIndex(h, mH), mSq, mSk,
                        scaleF, seq, dHead, scratch, concat, b * seq, dModel);
                } // end for bh slice in this chunk
            }
            finally
            {
                pool.Return(scratch);
            }
        });
    }

    /// <summary>
    /// One (batch, head) slice of the transpose-fused SDPA: gathers Q, V and Kᵀ for head <paramref name="h"/> from the
    /// rows of <paramref name="qkv"/> starting at <paramref name="qkvRowBase"/>, runs Q·Kᵀ, the scaled and masked
    /// softmax and P·V, and scatters the result into <paramref name="concat"/> rows starting at
    /// <paramref name="concatRowBase"/>. <paramref name="scratch"/> holds at least 3·seq·dHead + seq² floats.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void SdpaSliceFloat(
        float[] qkv, int qkvRowStride, int qkvRowBase, int qCol, int kCol, int vCol, int h,
        Tensor<bool>? mask, int mb, int mh, int mSq, int mSk, float scaleF,
        int seq, int dHead, float[] scratch, float[] concat, int concatRowBase, int dModel)
    {
        float negInfF = float.NegativeInfinity;
        int qSoff = 0;
        int vSoff = seq * dHead;
        int ktoff = 2 * seq * dHead;
        int scoff = 3 * seq * dHead;
        int hQ = qCol + h * dHead;
        int hK = kCol + h * dHead;
        int hV = vCol + h * dHead;

        // Gather: Q contiguous [seq×dHead], V contiguous [seq×dHead],
        // K already TRANSPOSED into [dHead×seq] (so the score GEMM is a
        // plain no-transpose A·B). One strided read pass per slice.
        for (int s = 0; s < seq; s++)
        {
            int rowBase = (qkvRowBase + s) * qkvRowStride;
            int qsrc = rowBase + hQ, vsrc = rowBase + hV, ksrc = rowBase + hK;
            int qdst = qSoff + s * dHead, vdst = vSoff + s * dHead;
            for (int d = 0; d < dHead; d++)
            {
                scratch[qdst + d] = qkv[qsrc + d];
                scratch[vdst + d] = qkv[vsrc + d];
                scratch[ktoff + d * seq + s] = qkv[ksrc + d];   // Kᵀ
            }
        }

        // scores[seq×seq] = Q[seq×dHead] · Kᵀ[dHead×seq]
        Engines.Simd.SimdGemm.SgemmSequential(
            scratch.AsSpan(qSoff, seq * dHead),
            scratch.AsSpan(ktoff, dHead * seq),
            scratch.AsSpan(scoff, seq * seq),
            seq, dHead, seq);

        // In-place scale + numerically-stable softmax, row by row.
        // SIMD fast path: no mask + seq%8==0 (the transformer-encoder case)
        // — vectorized scale/max, SIMD exp (HerumiExp256.Exp8), vectorized
        // sum/normalize. The scalar MathF.Exp loop (524K exp/forward at
        // bs128) was profiled as ~31% of the whole transformer forward.
#if NET5_0_OR_GREATER
        if (mask == null && (seq & 7) == 0 && Avx2.IsSupported && Fma.IsSupported)
        {
            fixed (float* scPtr = scratch)
            fixed (float* tbl = HerumiExp256._table)
            {
                var vScale = Vector256.Create(scaleF);
                for (int i = 0; i < seq; i++)
                {
                    float* row = scPtr + scoff + i * seq;
                    var vmax = Vector256.Create(negInfF);
                    for (int j = 0; j < seq; j += 8)
                    {
                        var v = Avx.Multiply(Avx.LoadVector256(row + j), vScale);
                        Avx.Store(row + j, v);
                        vmax = Avx.Max(vmax, v);
                    }
                    float maxVal = HMax256(vmax);
                    var vMaxB = Vector256.Create(maxVal);
                    var vsum = Vector256<float>.Zero;
                    for (int j = 0; j < seq; j += 8)
                    {
                        var e = HerumiExp256.Exp8(Avx.Subtract(Avx.LoadVector256(row + j), vMaxB), tbl);
                        Avx.Store(row + j, e);
                        vsum = Avx.Add(vsum, e);
                    }
                    float sumExp = HSum256(vsum);
                    float inv = sumExp != 0f ? 1f / sumExp : 0f;
                    var vinv = Vector256.Create(inv);
                    for (int j = 0; j < seq; j += 8)
                        Avx.Store(row + j, Avx.Multiply(Avx.LoadVector256(row + j), vinv));
                }
            }
        }
        else
#endif
        {
            for (int i = 0; i < seq; i++)
            {
                int rowOff = scoff + i * seq;
                float maxVal = negInfF;
                for (int j = 0; j < seq; j++)
                {
                    float v = scratch[rowOff + j] * scaleF;
                    if (mask != null && !mask[mb, mh, BroadcastMaskIndex(i, mSq), BroadcastMaskIndex(j, mSk)]) v = negInfF;
                    if (v > maxVal) maxVal = v;
                    scratch[rowOff + j] = v;
                }
                if (float.IsNegativeInfinity(maxVal))
                {
                    for (int j = 0; j < seq; j++) scratch[rowOff + j] = 0f;
                    continue;   // a fully masked row attends to nothing
                }
                float sumExp = 0f;
                for (int j = 0; j < seq; j++)
                {
                    float e = MathF.Exp(scratch[rowOff + j] - maxVal);
                    scratch[rowOff + j] = e;
                    sumExp += e;
                }
                float inv = sumExp != 0f ? 1f / sumExp : 0f;
                for (int j = 0; j < seq; j++) scratch[rowOff + j] *= inv;
            }
        }

        // out[seq×dHead] = P[seq×seq] · V[seq×dHead]. Reuse the Q region
        // (no longer needed) as the output buffer.
        Engines.Simd.SimdGemm.SgemmSequential(
            scratch.AsSpan(scoff, seq * seq),
            scratch.AsSpan(vSoff, seq * dHead),
            scratch.AsSpan(qSoff, seq * dHead),
            seq, seq, dHead);

        // Scatter into concat[B, seq, H, dHead] = [B*seq, dModel].
        for (int s = 0; s < seq; s++)
        {
            int dst = (concatRowBase + s) * dModel + h * dHead;
            int src = qSoff + s * dHead;
            for (int d = 0; d < dHead; d++)
                concat[dst + d] = scratch[src + d];
        }
    }

    /// <summary>
    /// #436: <see cref="MultiHeadAttentionForward{T}"/> at small width runs as one parallel dispatch over batch
    /// elements: each worker projects its elements' rows to Q|K|V, runs every head's attention and the output
    /// projection in its own scratch, and writes final rows. Enabled by default; AIDOTNET_MHA_BATCH_FUSED=0 restores
    /// the three-phase path (QKV GEMM, SDPA over (batch, head) slices, output GEMM).
    /// </summary>
    internal static bool MhaBatchFusedEnabled
    {
        get => CpuEngineOptions.MultiHeadAttentionBatchFusedOption.Value;
        set => CpuEngineOptions.MultiHeadAttentionBatchFusedOption.SetOrClear(value);
    }

    // [dModel, 3*dModel] fused projection weight at most 3*256*256 floats (768 KB): a worker's per-element GEMMs read it
    // from L2/L3 once per element. Wider models keep the three-phase path, whose large GEMMs parallelize internally.
    private const long MhaBatchFusedMaxWeightFloats = 3L * 256 * 256;

    // An element's projection multiply-adds (seq x dModel x 3 dModel) above which a batch smaller than the worker count
    // takes the three-phase path (see the batchFused gate).
    private const long MhaBatchFusedMaxElementMacsUnderfilled = 1_000_000;

    [MethodImpl(Hot)]
    internal static void MultiHeadAttentionBatchFused(
        [ReadOnlyOperand] float[] input, float[] fusedW, Tensor<float> outWeight, Tensor<bool>? mask, float[] output,
        int batch, int seq, int dModel, int heads, int dHead)
    {
        int dModel3 = 3 * dModel;
        float scaleF = (float)(1.0 / Math.Sqrt(dHead));
        var pool = ArrayPool<float>.Shared;
        // The output weight as a plain array for the workers (a [dModel, dModel] copy: 16 KB at dModel 64).
        var outW = pool.Rent(dModel * dModel);
        using (var lease = outWeight.Lease()) lease.Span.Slice(0, dModel * dModel).CopyTo(outW);
        int mB = mask is null ? 1 : mask.Shape[0];
        int mH = mask is null ? 1 : mask.Shape[1];
        int mSq = mask is null ? 1 : mask.Shape[2];
        int mSk = mask is null ? 1 : mask.Shape[3];
        int scratchLen = 3 * seq * dHead + seq * seq;
        int chunks = Math.Max(1, Math.Min(batch,
            Math.Min(CpuParallelSettings.MaxDegreeOfParallelism, PersistentParallelExecutor.Instance.MaxParticipants)));
        try
        {
            PersistentParallelExecutor.Instance.Execute(chunks, [MethodImpl(Hot)] (chunk) =>
            {
                var qkv = pool.Rent(seq * dModel3);
                var concat = pool.Rent(seq * dModel);
                var scratch = pool.Rent(scratchLen);
                try
                {
                    for (int b = chunk; b < batch; b += chunks)
                    {
                        int rows = b * seq * dModel;
                        SimdGemm.SgemmSequential(input.AsSpan(rows, seq * dModel), fusedW.AsSpan(0, dModel * dModel3),
                            qkv.AsSpan(0, seq * dModel3), seq, dModel, dModel3);
                        int mb = BroadcastMaskIndex(b, mB);
                        for (int h = 0; h < heads; h++)
                            SdpaSliceFloat(qkv, dModel3, 0, 0, dModel, 2 * dModel, h, mask,
                                mb, BroadcastMaskIndex(h, mH), mSq, mSk, scaleF, seq, dHead, scratch, concat, 0, dModel);
                        SimdGemm.SgemmSequential(concat.AsSpan(0, seq * dModel), outW.AsSpan(0, dModel * dModel),
                            output.AsSpan(rows, seq * dModel), seq, dModel, dModel);
                    }
                }
                finally
                {
                    pool.Return(qkv);
                    pool.Return(concat);
                    pool.Return(scratch);
                }
            });
        }
        finally
        {
            pool.Return(outW);
        }
    }

#if NET5_0_OR_GREATER
    /// <summary>Horizontal sum of an AVX vector — the softmax denominator for one row.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float HSum256(Vector256<float> v)
    {
        float* t = stackalloc float[8]; Avx.Store(t, v);
        return t[0] + t[1] + t[2] + t[3] + t[4] + t[5] + t[6] + t[7];
    }

    /// <summary>Horizontal maximum of an AVX vector — the shift that keeps softmax stable.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe float HMax256(Vector256<float> v)
    {
        float* t = stackalloc float[8]; Avx.Store(t, v);
        float m = t[0];
        for (int i = 1; i < 8; i++) if (t[i] > m) m = t[i];
        return m;
    }
#endif

    /// <summary>
    /// Double fast path (#478 / #1675). Same allocation discipline as the float fast path — fused
    /// Q/K/V projections into pooled scratch, a per-head fused SDPA that reuses ONE pooled scratch
    /// buffer across all heads (never materializing the full [B*H, seq, seq] scores or the four
    /// strided transposes the generic path allocates), and the output projection — but in managed
    /// (no-intrinsic) code so it runs on both TFMs. The per-head math is identical to
    /// <see cref="ScaledDotProductAttention{T}"/>'s double path; only the buffering changes.
    /// </summary>
    private Tensor<double> MultiHeadAttentionForwardDouble(
        Tensor<double> input,
        Tensor<double> qWeight, Tensor<double> kWeight, Tensor<double> vWeight, Tensor<double> outWeight,
        Tensor<bool>? mask,
        int batch, int seqLen, int dModel, int numHeads, int dHead)
    {
        int totalRows = batch * seqLen;
        int proj = totalRows * dModel;
        var ops = MathHelper.GetNumericOperations<double>();
        var pool = ArrayPool<double>.Shared;

        // Pooled projection scratch (returned at end of call) instead of fresh Tensor intermediates.
        var qBuf = pool.Rent(proj);
        var kBuf = pool.Rent(proj);
        var vBuf = pool.Rent(proj);
        var concatBuf = pool.Rent(proj);
        var output = AutoTensorCache.RentOrAllocate<double>(new[] { batch, seqLen, dModel });
        try
        {
            var inArr = ReadOnlyKernelArray.Of(input.ReadFlattened());
            var qW = ReadOnlyKernelArray.Of(qWeight.ReadFlattened());
            var kW = ReadOnlyKernelArray.Of(kWeight.ReadFlattened());
            var vW = ReadOnlyKernelArray.Of(vWeight.ReadFlattened());
            var oW = ReadOnlyKernelArray.Of(outWeight.ReadFlattened());
            var inMem = new ReadOnlyMemory<double>(inArr, 0, proj);

            // Q/K/V = input[totalRows, dModel] @ W[dModel, dModel]. MultiplyBlocked accumulates into C,
            // so the (un-zeroed) pooled destination must be cleared first.
            void Project([ReadOnlyOperand] double[] w, double[] dst)
            {
                Array.Clear(dst, 0, proj);
                MatrixMultiplyHelper.MultiplyBlocked(ops, inMem,
                    new ReadOnlyMemory<double>(w, 0, dModel * dModel),
                    new Memory<double>(dst, 0, proj),
                    totalRows, dModel, dModel, dModel, dModel, dModel, allowParallel: true);
            }
            Project(qW, qBuf);
            Project(kW, kBuf);
            Project(vW, vBuf);

            MultiHeadAttentionFusedSdpaDouble(qBuf, kBuf, vBuf, dModel, mask,
                1.0 / Math.Sqrt(dHead), batch, numHeads, seqLen, dHead, concatBuf, dModel);

            // Output projection: concat[totalRows, dModel] @ outWeight[dModel, dModel] -> output.
            var outArr = output.GetDataArrayUnmarked();
            Array.Clear(outArr, 0, proj);
            MatrixMultiplyHelper.MultiplyBlocked(ops,
                new ReadOnlyMemory<double>(concatBuf, 0, proj),
                new ReadOnlyMemory<double>(oW, 0, dModel * dModel),
                new Memory<double>(outArr, 0, proj),
                totalRows, dModel, dModel, dModel, dModel, dModel, allowParallel: true);

            return output;
        }
        finally
        {
            pool.Return(qBuf);
            pool.Return(kBuf);
            pool.Return(vBuf);
            pool.Return(concatBuf);
        }
    }

    /// <summary>
    /// Per-head fused SDPA for the double MHA fast path. Mirrors the float
    /// <see cref="MultiHeadAttentionFusedSdpa"/>: each (batch, head) slice gathers Q/V contiguous
    /// and K already-transposed into ONE pooled scratch (reused across the chunk's slices), runs
    /// Q·Kᵀ → scaled+masked stable softmax → P·V, and scatters into <paramref name="concat"/> in
    /// [B, seq, H, dHead] = [B*seq, dModel] layout. No full-scores matrix, no transpose buffers.
    /// </summary>
    private void MultiHeadAttentionFusedSdpaDouble(
        double[] qd, double[] kd, double[] vd, int rowStride,
        Tensor<bool>? mask, double scaleValue,
        int batch, int heads, int seq, int dHead,
        double[] concat, int dModel)
    {
        int bhCount = batch * heads;
        var ops = MathHelper.GetNumericOperations<double>();
        int qSoff = 0;
        int vSoff = seq * dHead;
        int ktoff = 2 * seq * dHead;
        int scoff = 3 * seq * dHead;
        // Query rows are independent. Bound the score workspace per worker and keep the
        // complete key axis so the softmax and both dot products retain their reduction order.
        const int MaxScoreRowsPerWorker = 128;
        int tileRows = Math.Min(seq, MaxScoreRowsPerWorker);
        int scratchLen = checked(scoff + tileRows * seq);
        var pool = ArrayPool<double>.Shared;

        // Mask broadcasting (IEngine contract: broadcastable to [batch, heads, seq_q, seq_k]). A
        // size-1 dimension maps every index to 0; without this a broadcast mask (e.g. [1,1,seq,seq])
        // indexes past its bounds. See BroadcastMaskIndex.
        int mB = mask is null ? 1 : mask.Shape[0];
        int mH = mask is null ? 1 : mask.Shape[1];
        int mSq = mask is null ? 1 : mask.Shape[2];
        int mSk = mask is null ? 1 : mask.Shape[3];

        int chunks = Math.Max(1, Math.Min(bhCount, CpuParallelSettings.MaxDegreeOfParallelism));

        PersistentParallelExecutor.Instance.Execute(chunks, [MethodImpl(Hot)] (chunk) =>
        {
            var scratch = pool.Rent(scratchLen);
            try
            {
                for (int bh = chunk; bh < bhCount; bh += chunks)
                {
                    int b = bh / heads;
                    int h = bh % heads;
                    int mb = BroadcastMaskIndex(b, mB);   // broadcast batch/head indices into the mask
                    int mh = BroadcastMaskIndex(h, mH);
                    int headOff = h * dHead;

                    // Gather: Q [seq×dHead], V [seq×dHead] contiguous; K transposed into [dHead×seq].
                    for (int s = 0; s < seq; s++)
                    {
                        int row = (b * seq + s) * rowStride + headOff;
                        int qdst = qSoff + s * dHead;
                        int vdst = vSoff + s * dHead;
                        for (int d = 0; d < dHead; d++)
                        {
                            scratch[qdst + d] = qd[row + d];
                            scratch[vdst + d] = vd[row + d];
                            scratch[ktoff + d * seq + s] = kd[row + d];   // Kᵀ
                        }
                    }

                    for (int start = 0; start < seq; start += tileRows)
                    {
                        int rows = Math.Min(tileRows, seq - start);
                        // scores[rows×seq] = Q[rows×dHead] · Kᵀ[dHead×seq]. MultiplyBlocked accumulates → clear.
                        var scoresMem = new Memory<double>(scratch, scoff, rows * seq);
                        scoresMem.Span.Clear();
                        MatrixMultiplyHelper.MultiplyBlocked(ops,
                            new ReadOnlyMemory<double>(scratch, qSoff + start * dHead, rows * dHead),
                            new ReadOnlyMemory<double>(scratch, ktoff, dHead * seq),
                            scoresMem,
                            rows, dHead, seq, dHead, seq, seq, allowParallel: false);

                        // In-place scale + numerically-stable softmax, row by row.
                        for (int i = 0; i < rows; i++)
                        {
                            int rowOff = scoff + i * seq;
                            double maxVal = double.NegativeInfinity;
                            for (int j = 0; j < seq; j++)
                            {
                                double v = scratch[rowOff + j] * scaleValue;
                                if (mask != null && !mask[mb, mh, BroadcastMaskIndex(start + i, mSq), BroadcastMaskIndex(j, mSk)]) v = double.NegativeInfinity;
                                if (v > maxVal) maxVal = v;
                                scratch[rowOff + j] = v;
                            }
                            if (double.IsNegativeInfinity(maxVal))
                            {
                                for (int j = 0; j < seq; j++) scratch[rowOff + j] = 0d;
                                continue;
                            }
                            double sumExp = 0d;
                            for (int j = 0; j < seq; j++)
                            {
                                double e = Math.Exp(scratch[rowOff + j] - maxVal);
                                scratch[rowOff + j] = e;
                                sumExp += e;
                            }
                            // All-masked rows have already continued. A finite row
                            // includes exp(maxVal - maxVal), so its sum is at least one.
                            double inv = 1d / sumExp;
                            for (int j = 0; j < seq; j++) scratch[rowOff + j] *= inv;
                        }

                        // out[rows×dHead] = P[rows×seq] · V[seq×dHead], reusing the Q region as output.
                        var outMem = new Memory<double>(scratch, qSoff + start * dHead, rows * dHead);
                        outMem.Span.Clear();
                        MatrixMultiplyHelper.MultiplyBlocked(ops,
                            new ReadOnlyMemory<double>(scratch, scoff, rows * seq),
                            new ReadOnlyMemory<double>(scratch, vSoff, seq * dHead),
                            outMem,
                            rows, seq, dHead, seq, dHead, dHead, allowParallel: false);
                    }

                    // Scatter into concat[B, seq, H, dHead] = [B*seq, dModel].
                    for (int s = 0; s < seq; s++)
                    {
                        int dst = (b * seq + s) * dModel + headOff;
                        int src = qSoff + s * dHead;
                        for (int d = 0; d < dHead; d++)
                            concat[dst + d] = scratch[src + d];
                    }
                }
            }
            finally
            {
                pool.Return(scratch);
            }
        });
    }

    /// <summary>
    /// Generic-T path. Composes existing tensor-level primitives. Used for
    /// double/decimal/BigInteger/custom numerics — those callers tend to
    /// be correctness-driven and don't pay the per-call dispatch overhead
    /// that motivates the float fast path above.
    /// </summary>
    private Tensor<T> MultiHeadAttentionForwardGeneric<T>(
        Tensor<T> input,
        Tensor<T> qWeight, Tensor<T> kWeight, Tensor<T> vWeight, Tensor<T> outWeight,
        Tensor<bool>? mask,
        int batch, int seqLen, int dModel, int numHeads, int dHead)
    {
        var inputFlat = input.Reshape(new[] { batch * seqLen, dModel });
        var qFlat = TensorMatMul(inputFlat, qWeight);
        var kFlat = TensorMatMul(inputFlat, kWeight);
        var vFlat = TensorMatMul(inputFlat, vWeight);

        var q = qFlat.Reshape(new[] { batch, seqLen, numHeads, dHead }).Transpose(new[] { 0, 2, 1, 3 });
        var k = kFlat.Reshape(new[] { batch, seqLen, numHeads, dHead }).Transpose(new[] { 0, 2, 1, 3 });
        var v = vFlat.Reshape(new[] { batch, seqLen, numHeads, dHead }).Transpose(new[] { 0, 2, 1, 3 });

        var attnOut = ScaledDotProductAttention<T>(q, k, v, mask: mask, scale: null, out _);

        var concat = attnOut.Transpose(new[] { 0, 2, 1, 3 }).Reshape(new[] { batch, seqLen, dModel });
        var concatFlat = concat.Reshape(new[] { batch * seqLen, dModel });
        var outFlat = TensorMatMul(concatFlat, outWeight);
        return outFlat.Reshape(new[] { batch, seqLen, dModel });
    }

    private Tensor<T> MultiHeadAttentionForwardGraph<T>(
        Tensor<T> input,
        Tensor<T> qWeight,
        Tensor<T> kWeight,
        Tensor<T> vWeight,
        Tensor<T> outWeight,
        Tensor<bool>? mask,
        int batch,
        int seqLen,
        int dModel,
        int numHeads,
        int dHead)
    {
        var inputFlat = Reshape(input, new[] { batch * seqLen, dModel });
        var qFlat = TensorMatMul(inputFlat, qWeight);
        var kFlat = TensorMatMul(inputFlat, kWeight);
        var vFlat = TensorMatMul(inputFlat, vWeight);

        var q = TensorPermute(Reshape(qFlat, new[] { batch, seqLen, numHeads, dHead }), new[] { 0, 2, 1, 3 });
        var k = TensorPermute(Reshape(kFlat, new[] { batch, seqLen, numHeads, dHead }), new[] { 0, 2, 1, 3 });
        var v = TensorPermute(Reshape(vFlat, new[] { batch, seqLen, numHeads, dHead }), new[] { 0, 2, 1, 3 });
        var attended = ScaledDotProductAttention(q, k, v, mask, scale: null, out _);
        var concat = Reshape(
            TensorPermute(attended, new[] { 0, 2, 1, 3 }),
            new[] { batch * seqLen, dModel });
        return Reshape(TensorMatMul(concat, outWeight), new[] { batch, seqLen, dModel });
    }

    /// <summary>Rejects a mask that is not rank 4 or does not broadcast to [batch, heads, seqQ, seqK].</summary>
    private static void ValidateMhaMask(Tensor<bool>? mask, int batch, int heads, int seqQ, int seqK)
    {
        if (mask is null) return;
        if (mask.Rank != 4)
            throw new ArgumentException("Attention mask must be rank 4.", nameof(mask));
        int[] target = { batch, heads, seqQ, seqK };
        for (int axis = 0; axis < 4; axis++)
        {
            if (mask._shape[axis] != 1 && mask._shape[axis] != target[axis])
                throw new ArgumentException(
                    $"Attention mask axis {axis} has extent {mask._shape[axis]}; expected 1 or {target[axis]}.",
                    nameof(mask));
        }
    }

    /// <summary>Whether any projection weight is a streamed int8 / int4 weight (no fused training path for those).</summary>
    private static bool HasStreamingQuantizedWeight<T>(params Tensor<T>[] weights)
    {
#if NET5_0_OR_GREATER
        foreach (var w in weights)
            if (w.GetMaterializedStreamingInt8() is not null || w.GetMaterializedStreamingInt4() is not null) return true;
#endif
        return false;
    }
    [MethodImpl(Hot)]
    private static Tensor<bool>? ExpandAttentionMaskForGraph(
        Tensor<bool>? mask, int batch, int heads, int seqQ, int seqK)
    {
        if (mask is null) return null;
        ValidateMhaMask(mask, batch, heads, seqQ, seqK);

        if (mask._shape[0] == batch && mask._shape[1] == heads &&
            mask._shape[2] == seqQ && mask._shape[3] == seqK)
            return mask;

        int expandedLen = CheckedSdpaBufferLength(
            (long)batch * heads * seqQ * seqK,
            sizeof(bool),
            "expanded mask",
            batch, heads, seqQ, seqK,
            nameof(mask));
        var expanded = new bool[expandedLen];
        int dst = 0;
        for (int b = 0; b < batch; b++)
            for (int h = 0; h < heads; h++)
                for (int q = 0; q < seqQ; q++)
                    for (int k = 0; k < seqK; k++)
                        expanded[dst++] = mask[
                            mask._shape[0] == 1 ? 0 : b,
                            mask._shape[1] == 1 ? 0 : h,
                            mask._shape[2] == 1 ? 0 : q,
                            mask._shape[3] == 1 ? 0 : k];
        return new Tensor<bool>(expanded, new[] { batch, heads, seqQ, seqK });
    }
}
