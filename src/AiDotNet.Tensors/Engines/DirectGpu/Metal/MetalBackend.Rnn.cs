// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for full license information.

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

/// <summary>
/// Metal GPU backend implementation - RNN/LSTM/GRU Sequence Operations.
/// Provides efficient sequence modeling for recurrent neural networks with BPTT support.
/// </summary>
public partial class MetalBackend : IGatedDeltaNetBackwardBackend, IGatedDeltaRuleForwardBackend
{
    #region RNN (LSTM/GRU) Sequence Operations

    // ── Fused recurrence / LM-head GPU kernels (#1464) ─────────────────────────────────────
    // Real MSL compute shaders (MetalRecurrenceKernels). One thread per the same work-item the
    // other backends use. Forward only — the differentiable backward runs through the CpuEngine
    // tape (the engine override is forward-only and defers to base when a tape is active).

    // Dispatch a recurrence kernel: bind buffers 0..b-1, then int scalars b..b+s-1, over `total` threads.
    private void DispatchRecurrence(string kernelName, int total, MetalGpuBuffer[] buffers, int[] scalars)
    {
        ThrowIfDisposed();
        var pipeline = GetPipeline("Recurrence", _recurrenceLibrary, kernelName);
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(total);
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        int idx = 0;
        foreach (var buf in buffers) encoder.SetBuffer(buf, idx++);
        foreach (var sc in scalars) encoder.SetBytes(sc, (ulong)idx++);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    private static MetalGpuBuffer M(IGpuBuffer b) => (MetalGpuBuffer)b;

    public void GlaScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer gate, IGpuBuffer output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
        => DispatchRecurrence("gla_scan_forward", batch * numHeads * headDim,
            new[] { M(q), M(k), M(v), M(gate), M(output) },
            new[] { batch, seqLen, modelDim, numHeads, headDim });

    // GLA BPTT backward — real MSL kernels: gla_scan_backward_slices, one 256-thread threadgroup per (batch, head,
    // key-column slice), every reduction in a fixed order and every output element stored (deterministic, no atomics,
    // no zero-fill); with several slices dV/dG come out as per-slice partials that gla_scan_backward_reduce_slices adds
    // in slice order.

    public void GlaScanBackward(
        IGpuBuffer dOut, IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer gate,
        IGpuBuffer dQ, IGpuBuffer dK, IGpuBuffer dV, IGpuBuffer dG,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        if (batch <= 0 || seqLen <= 0 || modelDim <= 0 || numHeads <= 0 || headDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(batch), "GLA dimensions must be positive.");
        if (modelDim != numHeads * headDim)
            throw new ArgumentException($"modelDim ({modelDim}) must equal numHeads * headDim ({numHeads * headDim}).");
        if (headDim > MetalRecurrenceKernels.MaxHeadDim)
            throw new InvalidOperationException($"GLA headDim ({headDim}) exceeds max ({MetalRecurrenceKernels.MaxHeadDim}).");
        const int GlaSliceThreads = MetalRecurrenceKernels.GlaSliceThreads;
        int nSlices = (headDim + MetalRecurrenceKernels.GlaSliceColumns - 1) / MetalRecurrenceKernels.GlaSliceColumns;
        long groupsLong = checked((long)batch * numHeads * nSlices);
        long nVLong = checked((long)batch * seqLen * modelDim), nGLong = checked((long)batch * seqLen * numHeads);
        if (groupsLong * GlaSliceThreads > int.MaxValue || (nVLong + nGLong) * nSlices > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(batch), "GLA dimensions exceed Metal launch/buffer limits.");
        int nV = (int)nVLong, nG = (int)nGLong;
        ThrowIfDisposed();
        var pipeline = GetPipeline("Recurrence", _recurrenceLibrary, "gla_scan_backward_slices");
        if (pipeline.MaxTotalThreadsPerThreadgroup < GlaSliceThreads)
            throw new GpuCapabilityUnavailableException(
                $"gla_scan_backward_slices needs {GlaSliceThreads} threads per threadgroup; the pipeline allows {pipeline.MaxTotalThreadsPerThreadgroup}.");
        // State checkpoints every `chunk` steps plus one chunk of recomputed states instead of the full
        // batch*heads*seqLen*headDim^2 trajectory (GlaScanCheckpoint).
        var (chunk, ckptLen, scratchLen) = GlaScanCheckpoint.Plan(batch, seqLen, numHeads, headDim);
        using var ckpt = AllocateBuffer(ckptLen);
        using var scratch = AllocateBuffer(scratchLen);
        using var vParts = nSlices > 1 ? AllocateBuffer(nSlices * nV) : null;
        using var gParts = nSlices > 1 ? AllocateBuffer(nSlices * nG) : null;
        using (var encoder = _commandQueue.CreateScopedComputeEncoder())
        {
            encoder.SetPipelineState(pipeline.Handle);
            int idx = 0;
            foreach (var buf in new[] { M(dOut), M(q), M(k), M(v), M(gate), M(ckpt), M(scratch), M(dQ), M(dK), M(vParts ?? dV), M(gParts ?? dG) })
                encoder.SetBuffer(buf, idx++);
            foreach (var sc in new[] { batch, seqLen, modelDim, numHeads, headDim, chunk, nSlices })
                encoder.SetBytes(sc, (ulong)idx++);
            encoder.DispatchThreadgroups(
                new MetalNativeBindings.MTLSize((ulong)groupsLong, 1, 1), new MetalNativeBindings.MTLSize(GlaSliceThreads, 1, 1));
        }
        if (vParts is null) return;
        DispatchRecurrence("gla_scan_backward_reduce_slices", nV + nG,
            new[] { M(vParts), M(gParts!), M(dV), M(dG) }, new[] { nV, nG, nSlices });
    }

    public void XLstmScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v,
        IGpuBuffer iGate, IGpuBuffer fGate, IGpuBuffer oGate, IGpuBuffer output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
        => DispatchRecurrence("xlstm_scan_forward", batch * numHeads,
            new[] { M(q), M(k), M(v), M(iGate), M(fGate), M(oGate), M(output) },
            new[] { batch, seqLen, modelDim, numHeads, headDim });

    public void GatedDeltaNetScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer alpha, IGpuBuffer beta, IGpuBuffer output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim)
        => ((IGatedDeltaRuleForwardBackend)this).GatedDeltaNetScanForward(q, k, v, alpha, beta, output,
            batch, seqLen, modelDim, numHeads, headDim, GatedDeltaNetBackwardResolver.OriginalKeyScale(headDim), false);

    void IGatedDeltaRuleForwardBackend.GatedDeltaNetScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer alpha, IGpuBuffer beta, IGpuBuffer output,
        int batch, int seqLen, int modelDim, int numHeads, int headDim, float keyScale, bool decayFirst)
        => DispatchRecurrence("gated_delta_scan_forward", batch * numHeads * headDim,
            new[] { M(q), M(k), M(v), M(alpha), M(beta), M(output) },
            new[] { batch, seqLen, modelDim, numHeads, headDim,
                GatedDeltaNetBackwardResolver.FloatBits(keyScale), decayFirst ? 1 : 0 });

    void IGatedDeltaNetBackwardBackend.GatedDeltaNetScanBackward(
        IGpuBuffer dOut, IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer alpha, IGpuBuffer beta,
        IGpuBuffer dQ, IGpuBuffer dK, IGpuBuffer dV, IGpuBuffer dAlpha, IGpuBuffer dBeta,
        int batch, int seqLen, int modelDim, int numHeads, int headDim, float keyScale, bool decayFirst)
    {
        if (batch <= 0 || seqLen <= 0 || modelDim <= 0 || numHeads <= 0 || headDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(batch), "GatedDeltaNet dimensions must be positive.");
        if (modelDim != numHeads * headDim || headDim > MetalRecurrenceKernels.MaxHeadDim)
            throw new ArgumentException($"Invalid GatedDeltaNet head layout (modelDim={modelDim}, numHeads={numHeads}, headDim={headDim}).");
        GatedDeltaNetBackwardResolver.ValidateBuffers(dOut, q, k, v, alpha, beta, dQ, dK, dV, dAlpha, dBeta, batch, seqLen, modelDim, numHeads);
        // Checkpointed, deterministic BPTT (GatedDeltaNetCheckpoint): O(sqrt(seqLen)) state memory per head instead of
        // the seqLen * headDim^2 trajectory, every gradient element written, nothing to clear first.
        var (chunk, headStride, workLen) = GatedDeltaNetCheckpoint.Plan(batch, seqLen, numHeads, headDim);
        using var work = AllocateBuffer(workLen);
        ThrowIfDisposed();
        var pipeline = GetPipeline("Recurrence", _recurrenceLibrary, GatedDeltaNetCheckpoint.KernelName);
        // The kernel's threads stride over the state rows, so any threadgroup size the pipeline allows is correct.
        int groupSize = GatedDeltaNetCheckpoint.GroupSize(headDim, pipeline.MaxTotalThreadsPerThreadgroup);
        var buffers = new[] { M(dOut), M(q), M(k), M(v), M(alpha), M(beta), M(work), M(dQ), M(dK), M(dV), M(dAlpha), M(dBeta) };
        var scalars = new[] { batch, seqLen, modelDim, numHeads, headDim, chunk, headStride,
            GatedDeltaNetBackwardResolver.FloatBits(keyScale), decayFirst ? 1 : 0 };
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        int idx = 0;
        foreach (var buf in buffers) encoder.SetBuffer(buf, idx++);
        foreach (var sc in scalars) encoder.SetBytes(sc, (ulong)idx++);
        encoder.DispatchThreadgroups(new MetalNativeBindings.MTLSize((ulong)(batch * numHeads), 1, 1), new MetalNativeBindings.MTLSize((ulong)groupSize, 1, 1));
    }

    public void RgLruScanForward(
        IGpuBuffer value, IGpuBuffer recGate, IGpuBuffer inpGate, IGpuBuffer decay, IGpuBuffer output,
        int batch, int seqLen, int recDim)
        => DispatchRecurrence("rglru_scan_forward", batch * recDim,
            new[] { M(value), M(recGate), M(inpGate), M(decay), M(output) },
            new[] { batch, seqLen, recDim });

    public void Rwkv4WkvForward(
        IGpuBuffer r, IGpuBuffer k, IGpuBuffer v, IGpuBuffer timeDecay, IGpuBuffer timeFirst, IGpuBuffer output,
        int batch, int seqLen, int modelDim)
        => DispatchRecurrence("rwkv4_wkv_forward", batch * modelDim,
            new[] { M(r), M(k), M(v), M(timeDecay), M(timeFirst), M(output) },
            new[] { batch, seqLen, modelDim });

    public void MambaSelectiveScanForward(
        IGpuBuffer x, IGpuBuffer delta, IGpuBuffer aLog, IGpuBuffer bParam, IGpuBuffer cParam, IGpuBuffer dParam,
        IGpuBuffer output, int batch, int seqLen, int innerDim, int stateDim)
        => DispatchRecurrence("mamba_selective_scan_forward", batch * innerDim,
            new[] { M(x), M(delta), M(aLog), M(bParam), M(cParam), M(dParam), M(output) },
            new[] { batch, seqLen, innerDim, stateDim });

    public void ComplexDiagonalSsmScanForward(
        IGpuBuffer input, IGpuBuffer transitionReal, IGpuBuffer transitionImag,
        IGpuBuffer inputMapReal, IGpuBuffer inputMapImag,
        IGpuBuffer outputMapReal, IGpuBuffer outputMapImag, IGpuBuffer skip,
        IGpuBuffer output, int batch, int time, int groups, int width, int state)
    {
        if (batch <= 0 || time <= 0 || groups <= 0 || width <= 0 || state <= 0 || width > 256 || state > 256)
            throw new ArgumentOutOfRangeException(nameof(batch), "Complex diagonal SSM width/state must be in [1,256].");
        DispatchRecurrence("complex_diagonal_ssm_scan_forward", batch * groups,
            new[] { M(input), M(transitionReal), M(transitionImag), M(inputMapReal), M(inputMapImag),
                M(outputMapReal), M(outputMapImag), M(skip), M(output) },
            new[] { batch, time, groups, width, state });
    }

    public void MesaScanForward(
        IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer initialWeights,
        IGpuBuffer regularization, IGpuBuffer output,
        IGpuBuffer workWeights, IGpuBuffer covariance,
        int batch, int time, int model, int heads, int headDim)
    {
        if (batch <= 0 || time <= 0 || model <= 0 || heads <= 0 || headDim <= 0 ||
            model != heads * headDim || headDim > 32)
            throw new ArgumentOutOfRangeException(nameof(batch), "Mesa dimensions are invalid or headDim exceeds 32.");
        DispatchRecurrence("mesa_scan_forward", batch * heads,
            new[] { M(q), M(k), M(v), M(initialWeights), M(regularization), M(output), M(workWeights), M(covariance) },
            new[] { batch, time, model, heads, headDim });
    }

    public void RoutedDiagonalSsmScanForward(
        IGpuBuffer input,IGpuBuffer activeMask,IGpuBuffer transition,IGpuBuffer inputMap,IGpuBuffer outputMap,IGpuBuffer skip,
        IGpuBuffer output,IGpuBuffer stateScratch,int batch,int time,int model,int experts,int state)
    {
        if(batch<=0||time<=0||model<=0||experts<=0||state<=0)throw new ArgumentOutOfRangeException(nameof(batch));
        DispatchRecurrence("routed_diagonal_ssm_scan_forward",batch*experts,
            new[]{M(input),M(activeMask),M(transition),M(inputMap),M(outputMap),M(skip),M(output),M(stateScratch)},
            new[]{batch,time,model,experts,state});
    }

    public void Mamba2SsdScanForward(
        IGpuBuffer x, IGpuBuffer delta, IGpuBuffer aLog, IGpuBuffer bParam, IGpuBuffer cParam, IGpuBuffer dParam,
        IGpuBuffer output, int batch, int seqLen, int innerDim, int numHeads, int headDim, int stateDim)
        => DispatchRecurrence("mamba2_ssd_scan_forward", batch * innerDim,
            new[] { M(x), M(delta), M(aLog), M(bParam), M(cParam), M(dParam), M(output) },
            new[] { batch, seqLen, innerDim, numHeads, headDim, stateDim });

    // CE kernels write a per-row loss vector; the host sums the N-element vector (the expensive
    // logit work stays on the GPU). Returns the mean cross-entropy.
    public float FusedLinearCrossEntropyIndex(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer targetIds, int n, int d, int vocab)
        => FusedCeRowLoss("fused_linear_ce_index", hidden, weight, bias, targetIds, n, d, vocab);

    public float FusedLinearCrossEntropyDense(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer target, int n, int d, int vocab)
        => FusedCeRowLoss("fused_linear_ce_dense", hidden, weight, bias, target, n, d, vocab);

    public void FusedLinearCrossEntropyIndex(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer targetIds,
        IGpuBuffer meanLoss, int n, int d, int vocab)
        => FusedCeRowLossResident("fused_linear_ce_index", hidden, weight, bias, targetIds, meanLoss, n, d, vocab);

    public void FusedLinearCrossEntropyDense(
        IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer target,
        IGpuBuffer meanLoss, int n, int d, int vocab)
        => FusedCeRowLossResident("fused_linear_ce_dense", hidden, weight, bias, target, meanLoss, n, d, vocab);

    private float FusedCeRowLoss(
        string kernelName, IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer tgt, int n, int d, int vocab)
    {
        using var meanLoss = AllocateBuffer(1);
        FusedCeRowLossResident(kernelName, hidden, weight, bias, tgt, meanLoss, n, d, vocab);
        return DownloadBuffer(meanLoss)[0];
    }

    private void FusedCeRowLossResident(
        string kernelName, IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer tgt,
        IGpuBuffer meanLoss, int n, int d, int vocab)
    {
        if (n <= 0 || d <= 0 || vocab <= 0)
            throw new ArgumentOutOfRangeException(nameof(n), "Fused CE dimensions (n, d, vocab) must be positive.");
        using var rowLoss = AllocateBuffer(n);
        DispatchRecurrence(kernelName, n,
            new[] { M(hidden), M(weight), M(bias), M(tgt), M(rowLoss) }, new[] { n, d, vocab });
        SumAxis(rowLoss, meanLoss, 1, n);
        Scale(meanLoss, meanLoss, 1f / n, 1);
    }

    /// <summary>
    /// Forward pass for LSTM sequence - processes all timesteps in a single kernel launch.
    /// Efficient for BPTT training with minimal kernel launch overhead.
    /// </summary>
    /// <param name="input">Input sequence [seqLen * batch * inputSize].</param>
    /// <param name="hInit">Initial hidden state [batch * hiddenSize].</param>
    /// <param name="cInit">Initial cell state [batch * hiddenSize].</param>
    /// <param name="weightsIh">Input-to-hidden weights [4 * hiddenSize * inputSize] (gates: i, f, g, o).</param>
    /// <param name="weightsHh">Hidden-to-hidden weights [4 * hiddenSize * hiddenSize].</param>
    /// <param name="biasIh">Input-to-hidden bias [4 * hiddenSize].</param>
    /// <param name="biasHh">Hidden-to-hidden bias [4 * hiddenSize].</param>
    /// <param name="output">Output sequence [seqLen * batch * hiddenSize].</param>
    /// <param name="hFinal">Final hidden state [batch * hiddenSize].</param>
    /// <param name="cFinal">Final cell state [batch * hiddenSize].</param>
    /// <param name="allH">All hidden states cache [(seqLen + 1) * batch * hiddenSize] for backward.</param>
    /// <param name="allC">All cell states cache [(seqLen + 1) * batch * hiddenSize] for backward.</param>
    /// <param name="cacheGates">Gate cache [seqLen * batch * hiddenSize * 4] for backward.</param>
    /// <param name="seqLen">Sequence length.</param>
    /// <param name="batch">Batch size.</param>
    /// <param name="inputSize">Input feature size.</param>
    /// <param name="hiddenSize">Hidden state size.</param>
    public void LstmForwardSequence(
        IGpuBuffer input, IGpuBuffer hInit, IGpuBuffer cInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer biasIh, IGpuBuffer biasHh,
        IGpuBuffer output, IGpuBuffer hFinal, IGpuBuffer cFinal,
        IGpuBuffer allH, IGpuBuffer allC, IGpuBuffer cacheGates,
        int seqLen, int batch, int inputSize, int hiddenSize)
    {
        ThrowIfDisposed();
        // The shared lstm_p_ kernels (#1107): the source verified on OpenCL, Vulkan and HIP, translated for Metal.
        PortableLstmSequence.Forward(this, LaunchBatch, input, hInit, cInit, weightsIh, weightsHh, biasIh, biasHh,
            output, hFinal, cFinal, allH, allC, cacheGates, seqLen, batch, inputSize, hiddenSize);
    }

    /// <summary>
    /// Backward pass for LSTM sequence - computes gradients via BPTT.
    /// </summary>
    public void LstmBackwardSequence(
        IGpuBuffer gradOutput, IGpuBuffer allH, IGpuBuffer allC, IGpuBuffer cacheGates,
        IGpuBuffer hInit, IGpuBuffer cInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer input,
        IGpuBuffer gradInput, IGpuBuffer gradHInit, IGpuBuffer gradCInit,
        IGpuBuffer gradWeightsIh, IGpuBuffer gradWeightsHh, IGpuBuffer gradBiasIh, IGpuBuffer gradBiasHh,
        int seqLen, int batch, int inputSize, int hiddenSize)
    {
        ThrowIfDisposed();
        PortableLstmSequence.Backward(this, LaunchBatch, gradOutput, allH, allC, cacheGates, weightsIh, weightsHh, input,
            gradInput, gradHInit, gradCInit, gradWeightsIh, gradWeightsHh, gradBiasIh, gradBiasHh,
            seqLen, batch, inputSize, hiddenSize);
    }

    /// <summary>
    /// Forward pass for GRU sequence - processes all timesteps in a single kernel launch.
    /// Efficient for BPTT training with minimal kernel launch overhead.
    /// </summary>
    public void GruForwardSequence(
        IGpuBuffer input, IGpuBuffer hInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer biasIh, IGpuBuffer biasHh,
        IGpuBuffer output, IGpuBuffer hFinal, IGpuBuffer allH, IGpuBuffer cacheGates,
        int seqLen, int batch, int inputSize, int hiddenSize)
    {
        ThrowIfDisposed();
        if (seqLen <= 0 || batch <= 0 || inputSize <= 0 || hiddenSize <= 0) return;
        int stateSize = checked(batch * hiddenSize);
        Copy(hInit, 0, allH, 0, stateSize);
        DispatchResidentMetal("gru_forward_sequence", batch,
            new[] { input, weightsIh, weightsHh, biasIh, biasHh, output, allH, cacheGates },
            (uint)seqLen, (uint)batch, (uint)inputSize, (uint)hiddenSize);
        Copy(allH, checked(seqLen * stateSize), hFinal, 0, stateSize);
    }

    /// <summary>
    /// Backward pass for GRU sequence - computes gradients via BPTT.
    /// </summary>
    public void GruBackwardSequence(
        IGpuBuffer gradOutput, IGpuBuffer allH, IGpuBuffer cacheGates,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer input,
        IGpuBuffer gradInput, IGpuBuffer gradHInit, IGpuBuffer dHBuffer,
        IGpuBuffer gradWeightsIh, IGpuBuffer gradWeightsHh, IGpuBuffer gradBiasIh, IGpuBuffer gradBiasHh,
        int seqLen, int batch, int inputSize, int hiddenSize)
    {
        ThrowIfDisposed();
        if (seqLen <= 0 || batch <= 0 || inputSize <= 0 || hiddenSize <= 0) return;
        DispatchResidentMetal("gru_backward_sequence_serial", 1,
            new[] { gradOutput, allH, cacheGates, weightsIh, weightsHh, input,
                gradInput, gradHInit, dHBuffer, gradWeightsIh, gradWeightsHh, gradBiasIh },
            (uint)seqLen, (uint)batch, (uint)inputSize, (uint)hiddenSize);
        Copy(gradBiasIh, gradBiasHh, checked(3 * hiddenSize));
    }

    /// <summary>
    /// Backward pass for a single GRU cell - computes gate gradients and gradient to previous hidden state.
    /// </summary>
    public void GruCellBackward(
        IGpuBuffer gradH, IGpuBuffer gateR, IGpuBuffer gateZ, IGpuBuffer gateN, IGpuBuffer prevH,
        IGpuBuffer weightsHh,
        IGpuBuffer gradPrevH, IGpuBuffer gradGateR, IGpuBuffer gradGateZ, IGpuBuffer gradGateN,
        int batch, int hiddenSize)
    {
        ThrowIfDisposed();
        int count = checked(batch * hiddenSize);
        if (count <= 0) return;
        DispatchResidentMetal("gru_cell_backward", count,
            new[] { gradH, gateR, gateZ, gateN, prevH, weightsHh,
                gradPrevH, gradGateR, gradGateZ, gradGateN },
            (uint)batch, (uint)hiddenSize);
    }

    #endregion

    #region Helper Methods for RNN

    /// <summary>
    /// Sigmoid activation function for RNN gate computations.
    /// </summary>
    /// <param name="x">Input value.</param>
    /// <returns>Sigmoid of x: 1 / (1 + exp(-x)).</returns>
    private static float SigmoidActivation(float x)
    {
        // Use numerically stable sigmoid implementation
        if (x >= 0)
        {
            float expNegX = (float)Math.Exp(-x);
            return 1.0f / (1.0f + expNegX);
        }
        else
        {
            float expX = (float)Math.Exp(x);
            return expX / (1.0f + expX);
        }
    }

    #endregion
}
