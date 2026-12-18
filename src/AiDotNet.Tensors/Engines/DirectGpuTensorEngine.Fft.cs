// Copyright (c) CrowdTrainer LLC. All rights reserved.
// DirectGpuTensorEngine entry point for the public Fft module. Backends that
// implement IGenericFftBackend (CUDA, Vulkan) expose generic-precision radix-2
// and Bluestein transforms through IEngine. Legacy power-of-two backends remain
// available to the public Fft module, but an explicit IEngine.FftGeneric
// request never performs a hidden host fallback.

using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Fft;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <inheritdoc/>
    public override bool SupportsFftElementType(FftElementType type)
    {
        using var __gpuOp = EnterGpuOp();
        _ = type.ByteSize();
        return TryGetBackend(out var backend)
            && backend is IGenericFftBackend generic
            && generic.SupportsFftElementType(type);
    }

    /// <inheritdoc/>
    public override Tensor<float> FftGeneric(
        Tensor<float> input,
        bool inverse = false,
        FftElementType elementType = FftElementType.Float32)
    {
        using var __gpuOp = EnterGpuOp();
        ValidateGenericFftInput(input);
        // Under graph capture the device transform is recorded as one node, re-run on live inputs at every replay.
        if (TryRecordCompiledOp("FftGeneric", new Tensor<float>?[] { input }, e => e.FftGeneric(input, inverse, elementType),
                out var compiledNode, inInferenceTrace: true))
            return compiledNode;
        _ = elementType.ByteSize();

        if (!TryGetBackend(out var backend) || backend is not IGenericFftBackend generic)
        {
            string backendName = backend?.BackendName ?? "unavailable DirectGpu backend";
            throw new NotSupportedException(
                $"{backendName} does not implement generic-precision arbitrary-length FFT. No host fallback was performed.");
        }

        if (!generic.SupportsFftElementType(elementType))
        {
            throw new NotSupportedException(
                $"{backend.BackendName} cannot execute {elementType} FFT storage on this device/toolkit. " +
                "The capability result is authoritative; no host fallback was performed.");
        }

        Tensor<float> result = ExecuteGenericFft(backend, generic, input, inverse, elementType);
        int n = input._shape[^1] / 2;
        if (inverse)
            FftAutograd.RecordIFft1(result, input, n, FftNorm.Backward);
        else
            FftAutograd.RecordFft1(result, input, n, FftNorm.Backward);
        return result;
    }

    /// <summary>
    /// Attempt a GPU FFT on an interleaved real/imag float tensor. Returns
    /// <c>null</c> when the current backend doesn't ship a kernel we can
    /// dispatch; callers route to CPU in that case.
    /// </summary>
    /// <param name="interleaved">Input with last axis = <c>2·n</c> (re/im pairs).</param>
    /// <param name="inverse">Inverse transform when true.</param>
    internal Tensor<float>? TryBackendFft(Tensor<float> interleaved, bool inverse)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend)) return null;

        int rank = interleaved.Rank;
        if (rank == 0) return null;
        int last = interleaved.Shape[rank - 1];
        if (last < 2 || last % 2 != 0) return null;
        int n = last / 2;
        int batch = interleaved.Length / last;

        // Preferred generic path: arbitrary length, batched, and fully device-resident. CUDA takes it for every
        // length. A backend that also has an established power-of-two kernel keeps that kernel for
        // power-of-two lengths and takes this path for the lengths that otherwise had no device route at all.
        // The public Fft module records the backward operation after this method returns.
        bool powerOfTwo = (n & (n - 1)) == 0;
        if (backend is IGenericFftBackend generic && (generic.PrefersGenericFftForPowerOfTwo || !powerOfTwo) &&
            generic.SupportsFftElementType(FftElementType.Float32))
        {
            try
            {
                return ExecuteGenericFft(backend, generic, interleaved, inverse, FftElementType.Float32);
            }
            catch (Exception ex) when (
                ex is not GenericFftRecoveryException &&
                (ex is InvalidOperationException or NotSupportedException or ArgumentException))
            {
                GpuLaunchProbe.OnFallback("FftGeneric", ex);
                if (ThrowOnGpuKernelFallback) throw;
                System.Diagnostics.Trace.TraceWarning(
                    $"{backend.BackendName} generic FFT fallback: {ex.GetType().Name}: {ex.Message}");
            }
        }

        if (!powerOfTwo) return null; // legacy backends remain radix-2-only

        // Path A: IFftBackend (Metal / Vulkan — interleaved layout, single buffer).
        if (backend is IFftBackend fftBackend)
        {
            OwnedBuffer buf = default, outBuf = default;
            // Pre-handoff phase: outBuf still owned by us. Narrow the catch
            // to the exceptions GPU dispatch is expected to throw when a
            // kernel isn't supported on this hardware (InvalidOperation for
            // library-not-compiled, NotSupported for out-of-contract shapes,
            // ArgumentOutOfRange for dimension guards). Other exceptions are
            // real bugs and should propagate.
            try
            {
                buf = GetOrAllocateBuffer(backend, interleaved);
                // Kernel is in-place; allocate a separate output buffer so we can
                // preserve the input (some call paths expect the input tensor to
                // still contain its original data — GetOrAllocateBuffer returns
                // a buffer that may be cached).
                outBuf = AllocateFullyWrittenOutputBuffer(backend, interleaved.Length);
                backend.CopyBuffer(buf.Buffer, outBuf.Buffer, interleaved.Length);
                fftBackend.LaunchFft(outBuf.Buffer, batch, n, inverse);
                var result = DeferTensorResult<float>(backend, outBuf.Buffer,
                    interleaved.Length, (int[])interleaved._shape.Clone());
                outBuf.RelinquishOwnership();
                return result;
            }
            catch (Exception ex) when (
                ex is InvalidOperationException
                   or NotSupportedException
                   or ArgumentException)
            {
                GpuLaunchProbe.OnFallback("LaunchFft", ex);
                if (ThrowOnGpuKernelFallback) throw;
            }
            finally
            {
                outBuf.DisposeAfterQueuedUse(backend);
                buf.DisposeAfterQueuedUse(backend);
            }
        }

        // Path B: split real/imag FFT. Deinterleave and reassemble with strided
        // device copies so the public FFT module never materializes an intermediate.
        OwnedBuffer input = default, realInput = default, imaginaryInput = default;
        OwnedBuffer realOutput = default, imaginaryOutput = default, interleavedOutput = default;
        try
        {
            input = GetOrAllocateBuffer(backend, interleaved);
            int complexCount = checked(batch * n);
            realInput = AllocateTransientScratch(backend, complexCount, fullyWritten: true);
            imaginaryInput = AllocateTransientScratch(backend, complexCount, fullyWritten: true);
            realOutput = AllocateTransientScratch(backend, complexCount, fullyWritten: true);
            imaginaryOutput = AllocateTransientScratch(backend, complexCount, fullyWritten: true);
            interleavedOutput = AllocateFullyWrittenOutputBuffer(backend, interleaved.Length);

            backend.StridedGather(input.Buffer, realInput.Buffer, 0, 2, complexCount);
            backend.StridedGather(input.Buffer, imaginaryInput.Buffer, 1, 2, complexCount);
            backend.BatchedFFT(realInput.Buffer, imaginaryInput.Buffer, realOutput.Buffer, imaginaryOutput.Buffer,
                batch, n, inverse);
            backend.StridedScatter(realOutput.Buffer, interleavedOutput.Buffer, 0, 2, complexCount);
            backend.StridedScatter(imaginaryOutput.Buffer, interleavedOutput.Buffer, 1, 2, complexCount);

            var result = DeferTensorResult<float>(backend, interleavedOutput.Buffer,
                interleaved.Length, (int[])interleaved._shape.Clone());
            interleavedOutput.RelinquishOwnership();
            return result;
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            GpuLaunchProbe.OnFallback("BatchedFFT", ex);
            if (ThrowOnGpuKernelFallback) throw;
            System.Diagnostics.Trace.TraceWarning(
                $"GPU interleaved FFT fallback: {ex.GetType().Name}: {ex.Message}");
            return null;
        }
        finally
        {
            interleavedOutput.DisposeAfterQueuedUse(backend);
            imaginaryOutput.DisposeAfterQueuedUse(backend);
            realOutput.DisposeAfterQueuedUse(backend);
            imaginaryInput.DisposeAfterQueuedUse(backend);
            realInput.DisposeAfterQueuedUse(backend);
            input.DisposeAfterQueuedUse(backend);
        }
    }

    private static void ValidateGenericFftInput(Tensor<float> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank == 0)
            throw new ArgumentException("Generic FFT input must have at least one dimension.", nameof(input));
        int last = input._shape[^1];
        if (last < 2 || (last & 1) != 0)
        {
            throw new ArgumentException(
                "The final input dimension must contain one or more interleaved real/imaginary pairs.",
                nameof(input));
        }
    }

    private Tensor<float> ExecuteGenericFft(
        IDirectGpuBackend device,
        IGenericFftBackend generic,
        Tensor<float> interleaved,
        bool inverse,
        FftElementType elementType)
    {
        int last = interleaved._shape[^1];
        int n = last / 2;
        int batch = interleaved.Length / last;
        int complexCount = checked(batch * n);

        OwnedBuffer input = default, realFloat = default, imaginaryFloat = default;
        OwnedBuffer realStorage = default, imaginaryStorage = default, interleavedOutput = default;
        bool ownsSeparateStorage = false;
        bool outputHandedOff = false;
        bool deviceWorkMayBePending = false;
        Exception? dispatchFailure = null;
        try
        {
            input = GetOrAllocateBuffer(device, interleaved);
            realFloat = AllocateTransientScratch(device, complexCount, fullyWritten: true);
            imaginaryFloat = AllocateTransientScratch(device, complexCount, fullyWritten: true);
            deviceWorkMayBePending = true;
            device.StridedGather(input.Buffer, realFloat.Buffer, 0, 2, complexCount);
            device.StridedGather(input.Buffer, imaginaryFloat.Buffer, 1, 2, complexCount);

            IGpuBuffer realStorageBuf;
            IGpuBuffer imaginaryStorageBuf;
            if (elementType == FftElementType.Float32)
            {
                realStorageBuf = realFloat.Buffer;
                imaginaryStorageBuf = imaginaryFloat.Buffer;
            }
            else
            {
                // Whole 32-bit words: several backends pack two 16-bit values per word.
                int storageBytes = checked((complexCount * elementType.ByteSize() + 3) & ~3);
                realStorage = new OwnedBuffer(device.AllocateByteBuffer(storageBytes), ownsBuffer: true);
                imaginaryStorage = new OwnedBuffer(device.AllocateByteBuffer(storageBytes), ownsBuffer: true);
                ownsSeparateStorage = true;
                realStorageBuf = realStorage.Buffer;
                imaginaryStorageBuf = imaginaryStorage.Buffer;
                generic.ConvertFloatToFftStorage(realFloat.Buffer, realStorageBuf, complexCount, elementType);
                generic.ConvertFloatToFftStorage(imaginaryFloat.Buffer, imaginaryStorageBuf, complexCount, elementType);
            }

            generic.LaunchFftGeneric(realStorageBuf, imaginaryStorageBuf, batch, n, inverse, elementType);

            if (ownsSeparateStorage)
            {
                generic.ConvertFftStorageToFloat(realStorageBuf, realFloat.Buffer, complexCount, elementType);
                generic.ConvertFftStorageToFloat(imaginaryStorageBuf, imaginaryFloat.Buffer, complexCount, elementType);
            }

            interleavedOutput = AllocateFullyWrittenOutputBuffer(device, interleaved.Length);
            device.StridedScatter(realFloat.Buffer, interleavedOutput.Buffer, 0, 2, complexCount);
            device.StridedScatter(imaginaryFloat.Buffer, interleavedOutput.Buffer, 1, 2, complexCount);

            var result = DeferTensorResult<float>(device, interleavedOutput.Buffer,
                interleaved.Length, (int[])interleaved._shape.Clone());
            interleavedOutput.RelinquishOwnership();
            outputHandedOff = true;
            return result;
        }
        catch (Exception ex)
        {
            dispatchFailure = ex;
            throw;
        }
        finally
        {
            // A generic FFT error may occur after one or more asynchronous launches. Do not
            // release or reuse any device buffer, or enter a legacy GPU fallback, until the
            // stream proves those launches completed. If synchronization itself reports a
            // device fault, surface a non-fallback exception and leave cleanup to backend
            // teardown rather than risk a use-after-free on a faulted device.
            if (!outputHandedOff && deviceWorkMayBePending && dispatchFailure is not null)
            {
                try
                {
                    device.Synchronize();
                }
                catch (Exception synchronizationFailure)
                {
                    throw new GenericFftRecoveryException(device.BackendName, dispatchFailure, synchronizationFailure);
                }

                // Each storage token is released on its own: the real one may be allocated when the imaginary
                // allocation then throws, before ownsSeparateStorage is set. An unset token is a no-op.
                imaginaryStorage.Dispose();
                realStorage.Dispose();
                interleavedOutput.Dispose();
                imaginaryFloat.Dispose();
                realFloat.Dispose();
                input.Dispose();
            }
            else
            {
                imaginaryStorage.DisposeAfterQueuedUse(device);
                realStorage.DisposeAfterQueuedUse(device);
                interleavedOutput.DisposeAfterQueuedUse(device);
                imaginaryFloat.DisposeAfterQueuedUse(device);
                realFloat.DisposeAfterQueuedUse(device);
                input.DisposeAfterQueuedUse(device);
            }
        }
    }

    private sealed class GenericFftRecoveryException : InvalidOperationException
    {
        internal GenericFftRecoveryException(string backendName, Exception dispatchFailure, Exception synchronizationFailure)
            : base(
                backendName + " generic FFT failed and the device could not be synchronized safely; " +
                "legacy GPU fallback was blocked to preserve the original device fault.",
                new AggregateException(dispatchFailure, synchronizationFailure))
        {
        }
    }
}
