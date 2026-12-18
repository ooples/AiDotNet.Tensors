// Copyright (c) CrowdTrainer LLC. All rights reserved.
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <summary>
    /// Executes RMSNorm directly into caller-owned destination buffers (<paramref name="output"/> and optional
    /// <paramref name="capturedRms"/>) without allocating intermediate output tensors or launching extra device-to-device
    /// copy kernels. Preserves GPU residency and whole-step CUDA Graph capture during compiled training and inference.
    /// </summary>
    internal bool TryExecuteRmsNormInto<T>(
        Tensor<T> output,
        Tensor<T> input,
        Tensor<T> gamma,
        double epsilon,
        Tensor<T>? capturedRms = null)
    {
        using var gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || DirectGpuEngine.ShouldFallbackForPrecision<T>())
            return false;
        if (input is null || gamma is null || output is null)
            return false;
        if (input.Rank < 2 || gamma.Length <= 0 || input.Length <= 0 || input.Length % gamma.Length != 0)
            return false;
        if (!IsCanonicalDenseAllocation(output) || (capturedRms is not null && !IsCanonicalDenseAllocation(capturedRms)))
            return false;
        if (!TryGetBackend(out var backend))
            return false;

        try
        {
            int normSize = gamma.Length;
            int outerSize = input.Length / normSize;
            if (capturedRms is not null && capturedRms.Length != outerSize)
                return false;

            output.EnsureOwnedForDeviceWrite();
            capturedRms?.EnsureOwnedForDeviceWrite();

            using var sourceInput = new QueuedLease(backend, ResidentStepActive
                ? GetResidentOrPersistentInputBuffer(backend, input)
                : GetOrAllocateContiguousInputBuffer(backend, input));
            using var sourceGamma = new QueuedLease(backend, GetWeightBufferPreferResident(backend, gamma, PersistentTensorRole.Weights));
            var outBuf = GetOrCreateResidentBuffer(backend, output, input.Length, fullyWritten: true);

            if (capturedRms is not null)
            {
                var rmsBuf = GetOrCreateResidentBuffer(backend, capturedRms, outerSize, fullyWritten: true);
                using var savedInput = new QueuedLease(backend, SnapshotWeightNormAlias(backend, sourceInput.Buffer, input.Length, outBuf, rmsBuf));
                using var savedGamma = new QueuedLease(backend, SnapshotWeightNormAlias(backend, sourceGamma.Buffer, gamma.Length, outBuf, rmsBuf));
                backend.RmsNorm(savedInput.Buffer, outBuf, savedGamma.Buffer, rmsBuf, outerSize, normSize, (float)epsilon);
                ResidentSyncCheck("RMSNorm");
                output.IncrementVersion();
                capturedRms.IncrementVersion();
                BindResidentBuffer(output, outBuf, backend);
                BindResidentBuffer(capturedRms, rmsBuf, backend);
            }
            else
            {
                using var scratchRms = new QueuedLease(backend, AllocateTransientScratch(backend, outerSize, fullyWritten: true));
                using var savedInput = new QueuedLease(backend, SnapshotWeightNormAlias(backend, sourceInput.Buffer, input.Length, outBuf, scratchRms.Buffer));
                using var savedGamma = new QueuedLease(backend, SnapshotWeightNormAlias(backend, sourceGamma.Buffer, gamma.Length, outBuf, scratchRms.Buffer));
                backend.RmsNorm(savedInput.Buffer, outBuf, savedGamma.Buffer, scratchRms.Buffer, outerSize, normSize, (float)epsilon);
                ResidentSyncCheck("RMSNorm");
                output.IncrementVersion();
                BindResidentBuffer(output, outBuf, backend);
            }
            return true;
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return false;
        }
    }

    /// <summary>
    /// Executes LayerNorm directly into caller-owned destination buffer <paramref name="output"/> in a single
    /// GPU kernel launch without allocating intermediate output tensors, computing unused variance conversions,
    /// or launching extra device-to-device copy kernels. Preserves whole-step CUDA Graph capture during inference.
    /// </summary>
    internal bool TryExecuteLayerNormInto<T>(
        Tensor<T> output,
        Tensor<T> input,
        Tensor<T> gamma,
        Tensor<T> beta,
        double epsilon)
    {
        using var gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || DirectGpuEngine.ShouldFallbackForPrecision<T>())
            return false;
        if (input is null || gamma is null || beta is null || output is null)
            return false;
        if (input.Rank < 2 || gamma.Length <= 0 || beta.Length != gamma.Length || input.Length <= 0 || input.Length % gamma.Length != 0)
            return false;
        if (!IsCanonicalDenseAllocation(output))
            return false;
        if (!TryGetBackend(out var backend))
            return false;

        try
        {
            int normSize = gamma.Length;
            int outerSize = input.Length / normSize;
            output.EnsureOwnedForDeviceWrite();

            using var sourceInput = new QueuedLease(backend, ResidentStepActive
                ? GetResidentOrPersistentInputBuffer(backend, input)
                : GetOrAllocateContiguousInputBuffer(backend, input));
            using var sourceGamma = new QueuedLease(backend, GetWeightBufferPreferResident(backend, gamma, PersistentTensorRole.Weights));
            using var sourceBeta = new QueuedLease(backend, GetWeightBufferPreferResident(backend, beta, PersistentTensorRole.Biases));
            var outBuf = GetOrCreateResidentBuffer(backend, output, input.Length, fullyWritten: true);
            using var scratchMean = new QueuedLease(backend, AllocateTransientScratch(backend, outerSize, fullyWritten: true));
            using var scratchInvStd = new QueuedLease(backend, AllocateTransientScratch(backend, outerSize, fullyWritten: true));
            using var savedInput = new QueuedLease(backend, SnapshotWeightNormAlias(backend, sourceInput.Buffer, input.Length, outBuf, scratchMean.Buffer));
            using var savedGamma = new QueuedLease(backend, SnapshotWeightNormAlias(backend, sourceGamma.Buffer, gamma.Length, outBuf, scratchMean.Buffer));
            using var savedBeta = new QueuedLease(backend, SnapshotWeightNormAlias(backend, sourceBeta.Buffer, beta.Length, outBuf, scratchMean.Buffer));

            backend.LayerNorm(
                savedInput.Buffer,
                outBuf,
                savedGamma.Buffer,
                savedBeta.Buffer,
                scratchMean.Buffer,
                scratchInvStd.Buffer,
                outerSize,
                normSize,
                (float)epsilon);
            ResidentSyncCheck("LayerNorm");
            output.IncrementVersion();
            BindResidentBuffer(output, outBuf, backend);
            return true;
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return false;
        }
    }

    internal bool TryExecuteSoftmaxBackwardInto<T>(
        Tensor<T> gradInput,
        Tensor<T> gradOutput,
        Tensor<T> output,
        int axis,
        bool accumulate)
    {
        using var gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || DirectGpuEngine.ShouldFallbackForPrecision<T>())
            return false;
        if (gradInput is null || gradOutput is null || output is null)
            return false;
        if (gradOutput.Length != output.Length || gradInput.Length != output.Length || output.Length <= 0)
            return false;
        int rank = output.Rank;
        int eff = axis < 0 ? rank + axis : axis;
        if (eff != rank - 1 || !IsCanonicalDenseAllocation(gradInput))
            return false;
        int features = output.Shape._dims[rank - 1];
        if (features <= 0 || output.Length % features != 0)
            return false;
        if (!TryGetBackend(out var backend))
            return false;

        try
        {
            int outerSize = output.Length / features;
            gradInput.EnsureOwnedForDeviceWrite();
            using var gBuf = new QueuedLease(backend, ResidentStepActive
                ? GetResidentOrPersistentInputBuffer(backend, gradOutput)
                : GetOrAllocateContiguousInputBuffer(backend, gradOutput));
            using var oBuf = new QueuedLease(backend, ResidentStepActive
                ? GetResidentOrPersistentInputBuffer(backend, output)
                : GetOrAllocateContiguousInputBuffer(backend, output));
            var dstBuf = GetOrCreateResidentBuffer(backend, gradInput, output.Length, fullyWritten: !accumulate);
            if (dstBuf.Handle == System.IntPtr.Zero || dstBuf.Size < output.Length)
                return false;

            if (!accumulate
                && dstBuf.Handle != gBuf.Buffer.Handle
                && dstBuf.Handle != oBuf.Buffer.Handle)
            {
                backend.SoftmaxBackward(gBuf.Buffer, oBuf.Buffer, dstBuf, outerSize, features);
            }
            else if (accumulate)
            {
                using var scratch = new QueuedLease(backend, AllocateTransientScratch(backend, output.Length, fullyWritten: true));
                backend.SoftmaxBackward(gBuf.Buffer, oBuf.Buffer, scratch.Buffer, outerSize, features);
                backend.Add(dstBuf, scratch.Buffer, dstBuf, output.Length);
            }
            else
            {
                using var scratch = new QueuedLease(backend, AllocateTransientScratch(backend, output.Length, fullyWritten: true));
                backend.SoftmaxBackward(gBuf.Buffer, oBuf.Buffer, scratch.Buffer, outerSize, features);
                backend.Copy(scratch.Buffer, 0, dstBuf, 0, output.Length);
            }

            ResidentSyncCheck("SoftmaxBackwardInto");
            gradInput.IncrementVersion();
            BindResidentBuffer(gradInput, dstBuf, backend);
            return true;
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return false;
        }
    }

    internal bool TryExecuteNegateInto<T>(
        Tensor<T> destination,
        Tensor<T> source,
        bool accumulate)
    {
        using var gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || DirectGpuEngine.ShouldFallbackForPrecision<T>())
            return false;
        if (destination is null || source is null || destination.Length != source.Length || source.Length <= 0)
            return false;
        if (!IsCanonicalDenseAllocation(destination) || !TryGetBackend(out var backend))
            return false;

        try
        {
            int len = source.Length;
            destination.EnsureOwnedForDeviceWrite();
            using var sBuf = new QueuedLease(backend, ResidentStepActive
                ? GetResidentOrPersistentInputBuffer(backend, source)
                : GetOrAllocateContiguousInputBuffer(backend, source));
            var dstBuf = GetOrCreateResidentBuffer(backend, destination, len, fullyWritten: !accumulate);
            if (dstBuf.Handle == System.IntPtr.Zero || dstBuf.Size < len)
                return false;

            if (!accumulate)
            {
                backend.Negate(sBuf.Buffer, dstBuf, len);
            }
            else
            {
                backend.Subtract(dstBuf, sBuf.Buffer, dstBuf, len);
            }

            ResidentSyncCheck("NegateInto");
            destination.IncrementVersion();
            BindResidentBuffer(destination, dstBuf, backend);
            return true;
        }
        catch
        {
            if (ThrowOnGpuKernelFallback) throw;
            return false;
        }
    }

    internal bool TryLayerNormBackwardFromInvStd(
        Tensor<float> gradOutput,
        Tensor<float> x,
        Tensor<float> residual,
        Tensor<float> gamma,
        Tensor<float> mean,
        Tensor<float> invStd,
        float epsilon,
        out Tensor<float> gradSum,
        out Tensor<float> gradGamma,
        out Tensor<float> gradBeta)
    {
        gradSum = gradOutput;
        gradGamma = gamma;
        gradBeta = gamma;
        using var gpuOp = EnterGpuOp();
        if (DirectGpuEngine.ShouldFallbackForPrecision<float>() || !ResidentStepActive || !TryGetBackend(out var backend))
            return false;
        int normalizedSize = gamma.Length;
        int total = x.Length;
        if (normalizedSize <= 0 || total <= 0 || total % normalizedSize != 0 || residual.Length != total || gradOutput.Length != total)
            return false;
        int batchSize = total / normalizedSize;
        if (mean.Length != batchSize || invStd.Length != batchSize)
            return false;

        try
        {
            using var gB = new QueuedLease(backend, GetOrAllocateContiguousInputBuffer(backend, gradOutput));
            using var xB = new QueuedLease(backend, GetOrAllocateContiguousInputBuffer(backend, x));
            using var rB = new QueuedLease(backend, GetOrAllocateContiguousInputBuffer(backend, residual));
            using var gamB = new QueuedLease(backend, GetWeightBufferPreferResident(backend, gamma, PersistentTensorRole.Weights));
            using var meanB = new QueuedLease(backend, GetOrAllocateContiguousInputBuffer(backend, mean));
            using var invStdB = new QueuedLease(backend, GetOrAllocateContiguousInputBuffer(backend, invStd));
            if (gB.Buffer.Handle == System.IntPtr.Zero || xB.Buffer.Handle == System.IntPtr.Zero
                || rB.Buffer.Handle == System.IntPtr.Zero || gamB.Buffer.Handle == System.IntPtr.Zero
                || meanB.Buffer.Handle == System.IntPtr.Zero || invStdB.Buffer.Handle == System.IntPtr.Zero)
            {
                return false;
            }

            using var sumScratch = new QueuedLease(backend, AllocateTransientScratch(backend, total, fullyWritten: true));
            backend.Add(xB.Buffer, rB.Buffer, sumScratch.Buffer, total);

            var giT = Tensor<float>.CreateGpuResident((int[])x._shape.Clone(), backend.DeviceType);
            var ggT = Tensor<float>.CreateGpuResident((int[])gamma._shape.Clone(), backend.DeviceType);
            var gbT = Tensor<float>.CreateGpuResident((int[])gamma._shape.Clone(), backend.DeviceType);
            var giBuf = GetOrCreateResidentBuffer(backend, giT, total, fullyWritten: true);
            var ggBuf = GetOrCreateResidentBuffer(backend, ggT, normalizedSize);
            var gbBuf = GetOrCreateResidentBuffer(backend, gbT, normalizedSize);
            if (giBuf.Handle == System.IntPtr.Zero || ggBuf.Handle == System.IntPtr.Zero || gbBuf.Handle == System.IntPtr.Zero)
                return false;

            backend.LayerNormBackward(
                gB.Buffer, sumScratch.Buffer, gamB.Buffer, meanB.Buffer, invStdB.Buffer, giBuf, ggBuf, gbBuf,
                batchSize, normalizedSize, epsilon);
            ResidentSyncCheck("LayerNormBackwardFromInvStd");
            BindResidentBuffer(giT, giBuf, backend);
            BindResidentBuffer(ggT, ggBuf, backend);
            BindResidentBuffer(gbT, gbBuf, backend);
            gradSum = giT;
            gradGamma = ggT;
            gradBeta = gbT;
            return true;
        }
        catch (System.Exception ex) when (ex is not System.OutOfMemoryException)
        {
            if (ThrowOnGpuKernelFallback) throw;
            return false;
        }
    }

    internal bool TryExecuteMultiplyOneSidedInto<T>(
        Tensor<T> gradOutput,
        Tensor<T> otherOperand,
        Tensor<T>? intoTarget,
        bool addTarget,
        out Tensor<T>? gradResult)
    {
        gradResult = null;
        using var gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || DirectGpuEngine.ShouldFallbackForPrecision<T>()
            || !ResidentStepActive || Compilation.GraphMode.IsActive
            || gradOutput.Length <= 0 || gradOutput.Length != otherOperand.Length
            || !gradOutput.IsContiguous || !otherOperand.IsContiguous
            || !TryGetBackend(out var backend))
        {
            return false;
        }

        int n = gradOutput.Length;
        var gR = ResolveResidentBufferNoUpload(backend, gradOutput, n);
        var oR = ResolveResidentBufferNoUpload(backend, otherOperand, n);
        if (gR is null || oR is null)
            return false;

        if (!addTarget && intoTarget is not null
            && ResolveDirectGradTarget(backend, intoTarget, n, gR, oR, null) is { } directBuf)
        {
            backend.Multiply(gR, oR, directBuf, n);
            ResidentSyncCheck("MultiplyOneSidedDirect");
            intoTarget.IncrementVersion();
            BindResidentBuffer(intoTarget, directBuf, backend);
            gradResult = intoTarget;
            return true;
        }

        return false;
    }

    internal bool TryRmsNormBackwardDirect<T>(
        Tensor<T> gradOutput,
        Tensor<T> input,
        Tensor<T> gamma,
        Tensor<T> rms,
        double epsilon,
        bool needInput,
        bool needGamma,
        Tensor<T>? intoInput,
        bool addInput,
        Tensor<T>? intoGamma,
        bool addGamma,
        out Tensor<T>? gradInput,
        out Tensor<T>? gradGamma)
    {
        gradInput = null;
        gradGamma = null;
        using var gpuOp = EnterGpuOp();
        if (typeof(T) != typeof(float) || DirectGpuEngine.ShouldFallbackForPrecision<T>()
            || !ResidentStepActive || Compilation.GraphMode.IsActive
            || !TryGetBackend(out var backend))
        {
            return false;
        }

        int normalizedSize = gamma.Length;
        int total = input.Length;
        if (normalizedSize <= 0 || total <= 0 || total % normalizedSize != 0 || gradOutput.Length != total)
            return false;
        int batchSize = total / normalizedSize;
        if (rms.Length != batchSize)
            return false;

        var gR = ResolveResidentBufferNoUpload(backend, gradOutput, total);
        var iR = ResolveResidentBufferNoUpload(backend, input, total);
        var gamR = ResolveResidentBufferNoUpload(backend, gamma, normalizedSize);
        var rmsR = ResolveResidentBufferNoUpload(backend, rms, batchSize);
        if (gR is null || iR is null || gamR is null || rmsR is null)
            return false;

        IGpuBuffer? giBuf = null;
        Tensor<T>? giOut = null;
        OwnedBuffer scratchGi = default;
        if (needInput)
        {
            if (!addInput && intoInput is not null
                && ResolveDirectGradTarget(backend, intoInput, total, gR, iR, gamR) is { } directGi
                && directGi.Handle != rmsR.Handle)
            {
                giBuf = directGi;
                giOut = intoInput;
            }
            else
            {
                giOut = CreateResidentOutput<T>(backend, (int[])input._shape.Clone());
                giBuf = GetOrCreateResidentBuffer(backend, giOut, total, fullyWritten: true);
            }
        }
        else
        {
            scratchGi = AllocateTransientScratch(backend, total, fullyWritten: true);
            giBuf = scratchGi.Buffer;
        }

        IGpuBuffer? ggBuf = null;
        Tensor<T>? ggOut = null;
        OwnedBuffer scratchGg = default;
        try
        {
            if (giBuf is null || giBuf.Handle == System.IntPtr.Zero)
                return false;

            if (needGamma)
            {
                if (!addGamma && intoGamma is not null
                    && ResolveDirectGradTarget(backend, intoGamma, normalizedSize, gR, iR, gamR) is { } directGg
                    && directGg.Handle != rmsR.Handle
                    && directGg.Handle != giBuf.Handle)
                {
                    ggBuf = directGg;
                    ggOut = intoGamma;
                }
                else
                {
                    ggOut = CreateResidentOutput<T>(backend, (int[])gamma._shape.Clone());
                    ggBuf = GetOrCreateResidentBuffer(backend, ggOut, normalizedSize);
                }
            }
            else
            {
                scratchGg = AllocateTransientScratch(backend, normalizedSize, fullyWritten: true);
                ggBuf = scratchGg.Buffer;
            }

            if (ggBuf is null || ggBuf.Handle == System.IntPtr.Zero)
                return false;

            backend.RmsNormBackward(gR, iR, gamR, rmsR, giBuf, ggBuf, batchSize, normalizedSize, (float)epsilon);
            ResidentSyncCheck("RmsNormBackwardDirect");

            if (giOut is not null)
            {
                giOut.IncrementVersion();
                BindResidentBuffer(giOut, giBuf, backend);
            }
            if (ggOut is not null)
            {
                ggOut.IncrementVersion();
                BindResidentBuffer(ggOut, ggBuf, backend);
            }
            gradInput = giOut;
            gradGamma = ggOut;
            return true;
        }
        finally
        {
            scratchGi.DisposeAfterQueuedUse(backend);
            scratchGg.DisposeAfterQueuedUse(backend);
        }
    }
}
