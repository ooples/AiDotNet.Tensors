// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    private static readonly ConditionalWeakTable<int[], ConcurrentDictionary<IDirectGpuBackend, IGpuBuffer>> s_cachedPackedCsrBuffers = new();
    private static readonly ConditionalWeakTable<IDirectGpuBackend, StrongBox<IGpuBuffer?>> s_cachedZeroScalarBuffers = new();
    private static readonly ConcurrentDictionary<(string Op, Type Exception), byte> s_loggedGpuFallbacks = new();

    private static IGpuBuffer GetOrCreatePackedCsrBuffer(
        IDirectGpuBackend backend,
        int[] sparseRowOffsets,
        int[] sparseColIndices,
        int nnz)
    {
        var perBackend = s_cachedPackedCsrBuffers.GetValue(
            sparseRowOffsets,
            static _ => new ConcurrentDictionary<IDirectGpuBackend, IGpuBuffer>());
        if (perBackend.TryGetValue(backend, out var existing) && IsLiveDeviceBuffer(existing))
        {
            return existing;
        }

        var created = backend.AllocateIntBuffer(PackCsr(sparseRowOffsets, sparseColIndices, nnz));
        perBackend[backend] = created;
        return created;
    }

    // A one-element zero buffer per backend: the bias of a bias-free call and the buffer of any empty weight.
    private static IGpuBuffer GetOrCreateZeroScalarBuffer(IDirectGpuBackend backend)
    {
        var box = s_cachedZeroScalarBuffers.GetValue(backend, static _ => new StrongBox<IGpuBuffer?>(null));
        lock (box)
        {
            if (box.Value is { } existing && IsLiveDeviceBuffer(existing))
            {
                return existing;
            }

            var created = backend.AllocateBuffer(new[] { 0f });
            box.Value = created;
            return created;
        }
    }
    public Tensor<float> FusedLoRAForward(
        Tensor<float> input,
        Tensor<float> baseOutput,
        Tensor<float> loraA,
        Tensor<float> loraB,
        float scaling)
    {
        ValidateLoRA(input, baseOutput, loraA, loraB, out int batch, out _, out _, out int outFeat);
        var output = new Tensor<float>(new[] { batch, outFeat });
        FusedLoRAForwardInto(output, input, baseOutput, loraA, loraB, scaling);
        return output;
    }

    /// <summary>
    /// Destination-aware variant: writes into a pre-allocated <paramref name="output"/>
    /// instead of allocating + copying. Compiled-graph fusion lowers to this so the
    /// fused-LoRA node doesn't pay the same allocate-then-CopyTo round-trip the
    /// allocate-and-return overload would.
    /// </summary>
    public void FusedLoRAForwardInto(
        Tensor<float> output,
        Tensor<float> input,
        Tensor<float> baseOutput,
        Tensor<float> loraA,
        Tensor<float> loraB,
        float scaling)
    {
        using var __gpuOp = EnterGpuOp();
        if (output is null) throw new ArgumentNullException(nameof(output));
        ValidateLoRA(input, baseOutput, loraA, loraB, out int batch, out int inFeat, out int rank, out int outFeat);
        if (output.Rank != 2 || output.Shape[0] != batch || output.Shape[1] != outFeat)
            throw new ArgumentException(
                $"output shape must be [{batch}, {outFeat}].", nameof(output));

        if (TryGetBackend(out var backend) && backend is IFusedAdvancedKernels fusedBackend)
        {
            try
            {
                output.EnsureOwnedForDeviceWrite();
                using var gi = new QueuedLease(backend, ResidentStepActive
                    ? GetResidentOrPersistentInputBuffer(backend, input)
                    : GetOrAllocateContiguousInputBuffer(backend, input));
                using var gb = new QueuedLease(backend, ResidentStepActive
                    ? GetResidentOrPersistentInputBuffer(backend, baseOutput)
                    : GetOrAllocateContiguousInputBuffer(backend, baseOutput));
                using var ga = new QueuedLease(backend, GetWeightBufferPreferResident(backend, loraA, PersistentTensorRole.Weights));
                using var glb = new QueuedLease(backend, GetWeightBufferPreferResident(backend, loraB, PersistentTensorRole.Weights));
                var go = GetOrCreateResidentBuffer(backend, output, batch * outFeat, fullyWritten: true);
                fusedBackend.FusedLoRAForward(gi.Buffer, gb.Buffer, ga.Buffer, glb.Buffer, go, batch, inFeat, rank, outFeat, scaling);
                ResidentSyncCheck("FusedLoRAForwardInto");
                output.IncrementVersion();
                BindResidentBuffer(output, go, backend);
                return;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                if (ThrowOnGpuKernelFallback) throw;
                // CPU fallback — preserves correctness when GPU dispatch fails.
                LogGpuFallback(nameof(FusedLoRAForwardInto), ex);
            }
        }

        CpuFusedOperations.FusedLoRAForward(input, baseOutput, loraA, loraB, scaling, output);
    }

    public Tensor<float> FusedDDIMStep(
        Tensor<float> xT,
        Tensor<float> epsilonTheta,
        float alphaBarT,
        float alphaBarTMinus1)
    {
        ValidateDDIM(xT, epsilonTheta, alphaBarT, alphaBarTMinus1);
        var output = new Tensor<float>(xT.Shape.ToArray());
        FusedDDIMStepInto(output, xT, epsilonTheta, alphaBarT, alphaBarTMinus1);
        return output;
    }

    /// <summary>Destination-aware variant of <see cref="FusedDDIMStep"/>.</summary>
    public void FusedDDIMStepInto(
        Tensor<float> output,
        Tensor<float> xT,
        Tensor<float> epsilonTheta,
        float alphaBarT,
        float alphaBarTMinus1)
    {
        using var __gpuOp = EnterGpuOp();
        if (output is null) throw new ArgumentNullException(nameof(output));
        ValidateDDIM(xT, epsilonTheta, alphaBarT, alphaBarTMinus1);
        // Shape-preserving op: output's shape must exactly match xT, not just
        // its element count. Length-only equality lets callers feed in a
        // wrong-rank/wrong-shape destination whose metadata becomes invalid.
        if (output.Rank != xT.Rank)
            throw new ArgumentException(
                $"output rank {output.Rank} must equal xT rank {xT.Rank}.", nameof(output));
        for (int i = 0; i < xT.Rank; i++)
        {
            if (output.Shape[i] != xT.Shape[i])
                throw new ArgumentException(
                    $"output shape [{string.Join(",", output.Shape)}] " +
                    $"must equal xT shape [{string.Join(",", xT.Shape)}].",
                    nameof(output));
        }

        if (TryGetBackend(out var backend) && backend is IFusedAdvancedKernels fusedBackend)
        {
            try
            {
                output.EnsureOwnedForDeviceWrite();
                using var gx = new QueuedLease(backend, ResidentStepActive
                    ? GetResidentOrPersistentInputBuffer(backend, xT)
                    : GetOrAllocateContiguousInputBuffer(backend, xT));
                using var ge = new QueuedLease(backend, ResidentStepActive
                    ? GetResidentOrPersistentInputBuffer(backend, epsilonTheta)
                    : GetOrAllocateContiguousInputBuffer(backend, epsilonTheta));
                var go = GetOrCreateResidentBuffer(backend, output, xT.Length, fullyWritten: true);
                fusedBackend.FusedDDIMStep(gx.Buffer, ge.Buffer, go, xT.Length, alphaBarT, alphaBarTMinus1);
                ResidentSyncCheck("FusedDDIMStepInto");
                output.IncrementVersion();
                BindResidentBuffer(output, go, backend);
                return;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                if (ThrowOnGpuKernelFallback) throw;
                LogGpuFallback(nameof(FusedDDIMStepInto), ex);
            }
        }

        CpuFusedOperations.FusedDDIMStep(xT, epsilonTheta, alphaBarT, alphaBarTMinus1, output);
    }

    public Tensor<float> FusedSparseLinear(
        Tensor<float> input,
        int[] sparseRowOffsets,
        int[] sparseColIndices,
        Tensor<float> sparseValues,
        Tensor<float>? bias,
        FusedActivationType activation)
    {
        ValidateSparseLinear(input, sparseRowOffsets, sparseColIndices, sparseValues, bias,
            out int batch, out _, out int outFeat, out _);
        var output = new Tensor<float>(new[] { batch, outFeat });
        FusedSparseLinearInto(output, input, sparseRowOffsets, sparseColIndices, sparseValues, bias, activation);
        return output;
    }

    /// <summary>Destination-aware variant of <see cref="FusedSparseLinear"/>.</summary>
    public void FusedSparseLinearInto(
        Tensor<float> output,
        Tensor<float> input,
        int[] sparseRowOffsets,
        int[] sparseColIndices,
        Tensor<float> sparseValues,
        Tensor<float>? bias,
        FusedActivationType activation)
    {
        using var __gpuOp = EnterGpuOp();
        if (output is null) throw new ArgumentNullException(nameof(output));
        ValidateSparseLinear(input, sparseRowOffsets, sparseColIndices, sparseValues, bias,
            out int batch, out int inFeat, out int outFeat, out int nnz);
        if (output.Rank != 2 || output.Shape[0] != batch || output.Shape[1] != outFeat)
            throw new ArgumentException(
                $"output shape must be [{batch}, {outFeat}].", nameof(output));

        if (IsGpuSparseActivationSupported(activation)
            && TryGetBackend(out var backend)
            && backend is IFusedAdvancedKernels fusedBackend)
        {
            try
            {
                output.EnsureOwnedForDeviceWrite();
                using var gi = new QueuedLease(backend, ResidentStepActive
                    ? GetResidentOrPersistentInputBuffer(backend, input)
                    : GetOrAllocateContiguousInputBuffer(backend, input));
                // A CSR with no non-zeros (an all-zero weight, e.g. a zero-initialized projection traced into a
                // compiled plan) has an empty values tensor: the weight cache binds the shared zero buffer for it.
                using var gv = new QueuedLease(backend, GetWeightBufferPreferResident(backend, sparseValues, PersistentTensorRole.Weights));
                var csrBuf = GetOrCreatePackedCsrBuffer(backend, sparseRowOffsets, sparseColIndices, nnz);
                using var biasHandle = new QueuedLease(backend, bias is not null
                    ? GetWeightBufferPreferResident(backend, bias, PersistentTensorRole.Biases)
                    : default);
                var gb = bias is not null ? biasHandle.Buffer : GetOrCreateZeroScalarBuffer(backend);
                var go = GetOrCreateResidentBuffer(backend, output, batch * outFeat, fullyWritten: true);

                fusedBackend.FusedSparseLinear(
                    gi.Buffer, csrBuf, gv.Buffer, gb, go,
                    batch, inFeat, outFeat, nnz, bias is null ? 0 : 1, (int)activation);

                ResidentSyncCheck("FusedSparseLinearInto");
                output.IncrementVersion();
                BindResidentBuffer(output, go, backend);
                return;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                if (ThrowOnGpuKernelFallback) throw;
                LogGpuFallback(nameof(FusedSparseLinearInto), ex);
            }
        }

        CpuFusedOperations.FusedSparseLinear(
            input, sparseRowOffsets, sparseColIndices, sparseValues, bias, activation, output);
    }

    /// <summary>
    /// output = activation(input @ weights + bias) into <paramref name="output"/>'s device buffer, for a compiled
    /// sparse-linear step whose weight was rewritten dense: the GEMM, bias and activation run on the device with no
    /// per-call allocation or host read, so the step stays capturable. A failure falls back to the host GEMM.
    /// </summary>
    internal void FusedDenseLinearInto(
        Tensor<float> output, Tensor<float> input, Tensor<float> weights, Tensor<float>? bias, FusedActivationType activation)
    {
        using var __gpuOp = EnterGpuOp();
        int inFeat = weights.Shape[0], outFeat = weights.Shape[1], batch = input.Shape[0];
        if (inFeat > 0 && outFeat > 0 && input.Length == (long)batch * inFeat && output.Length == (long)batch * outFeat
            && TryGetBackend(out var backend) && backend is IGpuBatchExecution cb)
        {
            try
            {
                output.EnsureOwnedForDeviceWrite();
                using var gi = new QueuedLease(backend, ResidentStepActive
                    ? GetResidentOrPersistentInputBuffer(backend, input)
                    : GetOrAllocateContiguousInputBuffer(backend, input));
                using var gw = new QueuedLease(backend, GetWeightBufferPreferResident(backend, weights, PersistentTensorRole.Weights));
                using var biasHandle = new QueuedLease(backend, bias is not null
                    ? GetWeightBufferPreferResident(backend, bias, PersistentTensorRole.Biases)
                    : default);
                var go = GetOrCreateResidentBuffer(backend, output, batch * outFeat, fullyWritten: true);
                if (bias is null)
                {
                    cb.Gemm(gi.Buffer, gw.Buffer, go, batch, outFeat, inFeat, 1.0f, 0.0f);
                    if (activation != FusedActivationType.None) ApplyGpuActivation(backend, go, batch * outFeat, activation);
                }
                else if (!(backend is IGemmBiasActivationBackend oneKernel
                    && oneKernel.TryGemmBiasActivation(gi.Buffer, gw.Buffer, biasHandle.Buffer, go, batch, outFeat, inFeat, activation)))
                {
                    cb.Gemm(gi.Buffer, gw.Buffer, go, batch, outFeat, inFeat, 1.0f, 0.0f);
                    if (!(activation != FusedActivationType.None && backend is IBiasActivationBackend fusedBias
                        && fusedBias.TryBiasAddActivation(go, biasHandle.Buffer, go, batch, outFeat, activation)))
                    {
                        cb.BiasAdd(go, biasHandle.Buffer, go, batch, outFeat);
                        if (activation != FusedActivationType.None) ApplyGpuActivation(backend, go, batch * outFeat, activation);
                    }
                }

                ResidentSyncCheck("FusedDenseLinearInto");
                output.IncrementVersion();
                BindResidentBuffer(output, go, backend);
                return;
            }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                if (ThrowOnGpuKernelFallback) throw;
                LogGpuFallback(nameof(FusedDenseLinearInto), ex);
            }
        }

        var outArr = output.GetDataArrayForWrite();
        CpuFusedOperations.FusedGemmBiasActivationUnchecked(
            input.ToArray(), weights.ToArray(), bias?.ToArray(), outArr, batch, outFeat, inFeat, activation, allowCachedB: false);
        output.IncrementVersion();
    }

    private static void LogGpuFallback(string opName, Exception ex)
    {
        // Recorded through the shared fallback channel (GpuLaunchProbe.Fallbacks and the
        // AIDOTNET_GPU_FALLBACK_LOG file) so a swallowed device failure is observable in Release builds too:
        // Debug.WriteLine alone is compiled out there, which left a sparse-linear step silently on the host
        // kernel (and its host read silently aborting CUDA graph capture).
        GpuLaunchProbe.OnFallback(opName, ex);
        // A backend that cannot run an op fails the same way on every call: the warning is written once per op and
        // exception type (the probe above counts every occurrence).
        if (s_loggedGpuFallbacks.TryAdd((opName, ex.GetType()), 0))
            System.Diagnostics.Trace.TraceWarning(
                $"[DirectGpuTensorEngine.{opName}] GPU dispatch failed, falling back to CPU: {ex.GetType().Name}: {ex.Message}");
    }

    private static void ValidateLoRA(
        Tensor<float> input,
        Tensor<float> baseOutput,
        Tensor<float> loraA,
        Tensor<float> loraB,
        out int batch,
        out int inFeat,
        out int rank,
        out int outFeat)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (baseOutput is null) throw new ArgumentNullException(nameof(baseOutput));
        if (loraA is null) throw new ArgumentNullException(nameof(loraA));
        if (loraB is null) throw new ArgumentNullException(nameof(loraB));
        if (input.Rank != 2) throw new ArgumentException("input must be rank-2 [batch, in].", nameof(input));
        if (loraA.Rank != 2) throw new ArgumentException("loraA must be rank-2 [in, rank].", nameof(loraA));
        if (loraB.Rank != 2) throw new ArgumentException("loraB must be rank-2 [rank, out].", nameof(loraB));
        if (baseOutput.Rank != 2) throw new ArgumentException("baseOutput must be rank-2 [batch, out].", nameof(baseOutput));

        batch = input.Shape[0];
        inFeat = input.Shape[1];
        rank = loraA.Shape[1];
        outFeat = loraB.Shape[1];

        if (loraA.Shape[0] != inFeat)
            throw new ArgumentException("loraA inner dim must equal input feature dim.", nameof(loraA));
        if (loraB.Shape[0] != rank)
            throw new ArgumentException("loraB inner dim must equal LoRA rank.", nameof(loraB));
        if (baseOutput.Shape[0] != batch || baseOutput.Shape[1] != outFeat)
            throw new ArgumentException("baseOutput shape must be [batch, out].", nameof(baseOutput));
    }

    private static void ValidateDDIM(
        Tensor<float> xT,
        Tensor<float> epsilonTheta,
        float alphaBarT,
        float alphaBarTMinus1)
    {
        if (xT is null) throw new ArgumentNullException(nameof(xT));
        if (epsilonTheta is null) throw new ArgumentNullException(nameof(epsilonTheta));
        // DDIM is shape-preserving — accept only exact shape match, not just
        // matching element counts. A length-equal but rank/shape-different
        // epsilon would let callers produce a result tensor with invalid
        // metadata even though the numeric buffer happened to fit.
        if (xT.Rank != epsilonTheta.Rank)
            throw new ArgumentException(
                $"epsilonTheta rank {epsilonTheta.Rank} must equal xT rank {xT.Rank}.",
                nameof(epsilonTheta));
        for (int i = 0; i < xT.Rank; i++)
        {
            if (xT.Shape[i] != epsilonTheta.Shape[i])
                throw new ArgumentException(
                    $"epsilonTheta shape [{string.Join(",", epsilonTheta.Shape)}] " +
                    $"must equal xT shape [{string.Join(",", xT.Shape)}].",
                    nameof(epsilonTheta));
        }
        if (!(alphaBarT > 0f && alphaBarT <= 1f))
            throw new ArgumentOutOfRangeException(nameof(alphaBarT), "alphaBarT must be in (0, 1].");
        if (!(alphaBarTMinus1 >= 0f && alphaBarTMinus1 <= 1f))
            throw new ArgumentOutOfRangeException(nameof(alphaBarTMinus1), "alphaBarTMinus1 must be in [0, 1].");
    }

    private static void ValidateSparseLinear(
        Tensor<float> input,
        int[] sparseRowOffsets,
        int[] sparseColIndices,
        Tensor<float> sparseValues,
        Tensor<float>? bias,
        out int batch,
        out int inFeat,
        out int outFeat,
        out int nnz)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (sparseRowOffsets is null) throw new ArgumentNullException(nameof(sparseRowOffsets));
        if (sparseColIndices is null) throw new ArgumentNullException(nameof(sparseColIndices));
        if (sparseValues is null) throw new ArgumentNullException(nameof(sparseValues));
        if (input.Rank != 2) throw new ArgumentException("input must be rank-2 [batch, in].", nameof(input));
        if (sparseRowOffsets.Length < 2)
            throw new ArgumentException("sparseRowOffsets must contain at least one output row plus the terminal nnz.", nameof(sparseRowOffsets));

        batch = input.Shape[0];
        inFeat = input.Shape[1];
        outFeat = sparseRowOffsets.Length - 1;
        if (sparseRowOffsets[0] != 0)
            throw new ArgumentException("sparseRowOffsets[0] must be 0.", nameof(sparseRowOffsets));
        for (int i = 1; i < sparseRowOffsets.Length; i++)
        {
            if (sparseRowOffsets[i] < sparseRowOffsets[i - 1])
                throw new ArgumentException("sparseRowOffsets must be monotonically non-decreasing.", nameof(sparseRowOffsets));
        }

        nnz = sparseRowOffsets[outFeat];
        if (sparseColIndices.Length < nnz)
            throw new ArgumentException("sparseColIndices length must be at least nnz.", nameof(sparseColIndices));
        if (sparseValues.Length < nnz)
            throw new ArgumentException("sparseValues length must be at least nnz.", nameof(sparseValues));
        if (bias is not null && (bias.Rank != 1 || bias.Length != outFeat))
            throw new ArgumentException("bias length must equal sparse output feature count.", nameof(bias));
        for (int i = 0; i < nnz; i++)
        {
            int col = sparseColIndices[i];
            if ((uint)col >= (uint)inFeat)
                throw new ArgumentException("sparseColIndices contains an out-of-range input feature index.", nameof(sparseColIndices));
        }
    }

    private static int[] PackCsr(int[] rowOffsets, int[] colIndices, int nnz)
    {
        var packed = new int[rowOffsets.Length + nnz];
        Array.Copy(rowOffsets, packed, rowOffsets.Length);
        Array.Copy(colIndices, 0, packed, rowOffsets.Length, nnz);
        return packed;
    }

    private static bool IsGpuSparseActivationSupported(FusedActivationType activation)
        => activation is FusedActivationType.None
            or FusedActivationType.ReLU
            or FusedActivationType.GELU
            or FusedActivationType.Sigmoid
            or FusedActivationType.Tanh
            or FusedActivationType.LeakyReLU
            or FusedActivationType.Swish;
}
