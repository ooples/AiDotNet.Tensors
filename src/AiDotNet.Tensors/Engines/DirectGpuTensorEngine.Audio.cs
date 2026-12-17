// Copyright (c) CrowdTrainer LLC. All rights reserved.
// GPU dispatch for the audio primitives that have native kernels (the
// composable ops — Spectrogram, PitchShift, TimeStretch — stay on the
// inherited CpuEngine path since they internally call the already
// GPU-accelerated STFT).

using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <inheritdoc/>
    public override Tensor<T> AmplitudeToDB<T>(Tensor<T> input, float minAmplitude = 1e-10f, float? topDb = null)
    {
        if (typeof(T) == typeof(float) && !topDb.HasValue)
        {
            using var __gpuOp = EnterGpuOp();
            // topDb=null has no reduction dependency so the GPU path is
            // safe. topDb path needs a global peak; we leave it to CPU.
            if (TryGetBackend(out var backend) && backend is IAudioBackend audio)
            {
                int len = input.Length;
                if (len == 0) return new Tensor<T>((int[])input._shape.Clone());
                OwnedBuffer inBuf = default, outBuf = default;
                try
                {
                    inBuf = GetOrAllocateBuffer(backend, input);
                    outBuf = AllocateFullyWrittenOutputBuffer(backend, len);
                    audio.AmplitudeToDB(inBuf.Buffer, outBuf.Buffer, len,
                        minAmplitude, 0.0f, clipTopDb: false);
                    // Keeps main's deferred-download result (DeferTensorResult +
                    // RelinquishOwnership) and adds the tape recording this override was missing.
                    // Returning without recording made the GPU path silently non-differentiable
                    // for an op OpRegistry classifies as differentiable — no tape node, so
                    // gradients were zero with no error anywhere. Recording the deferred tensor is
                    // safe: RecordUnary stores the reference, and materialization happens on
                    // access, which is exactly when the backward reads it.
                    var result = DeferTensorResult<T>(
                        backend, outBuf.Buffer, len, (int[])input._shape.Clone());
                    outBuf.RelinquishOwnership();
                    DifferentiableOps.RecordUnary("AmplitudeToDB", result, input,
                        BackwardFunctions<T>.AmplitudeToDBBackward,
                        new object[] { minAmplitude });
                    return result;
                }
                finally
                {
                    outBuf.DisposeAfterQueuedUse(backend);
                    inBuf.DisposeAfterQueuedUse(backend);
                }
            }
        }
        return base.AmplitudeToDB(input, minAmplitude, topDb);
    }

    /// <inheritdoc/>
    public override Tensor<int> MuLawEncoding<T>(Tensor<T> input, int quantizationChannels = 256)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.MixedElementTypes);

        if (quantizationChannels <= 1)
            throw new ArgumentException("quantizationChannels must be > 1 (μ = qc − 1 must be positive).",
                nameof(quantizationChannels));
        if (typeof(T) == typeof(float))
        {
            using var __gpuOp = EnterGpuOp();
            if (TryGetBackend(out var backend) && backend is IAudioBackend audio)
            {
                int len = input.Length;
                if (len == 0) return new Tensor<int>((int[])input._shape.Clone());
                OwnedBuffer inBuf = default, outBuf = default;
                try
                {
                    inBuf = GetOrAllocateBuffer(backend, input);
                    outBuf = AllocateFullyWrittenOutputBuffer(backend, len);
                    audio.MuLawEncoding(inBuf.Buffer, outBuf.Buffer, len, quantizationChannels);
                    var result = DeferTensorResult<int>(
                        backend, outBuf.Buffer, len, (int[])input._shape.Clone());
                    outBuf.RelinquishOwnership();
                    return result;
                }
                finally
                {
                    outBuf.DisposeAfterQueuedUse(backend);
                    inBuf.DisposeAfterQueuedUse(backend);
                }
            }
        }
        return base.MuLawEncoding(input, quantizationChannels);
    }

    /// <inheritdoc/>
    public override Tensor<T> MuLawDecoding<T>(Tensor<int> input, int quantizationChannels = 256)
    {
        GraphMode.ThrowIfInferenceUnsupported(GraphCaptureLimitation.HeterogeneousInput);

        if (quantizationChannels <= 1)
            throw new ArgumentException("quantizationChannels must be > 1.", nameof(quantizationChannels));
        if (typeof(T) == typeof(float))
        {
            using var __gpuOp = EnterGpuOp();
            if (TryGetBackend(out var backend) && backend is IAudioBackend audio)
            {
                int len = input.Length;
                if (len == 0) return new Tensor<T>((int[])input._shape.Clone());
                var contiguousInput = input.IsContiguous
                    ? input
                    : (Tensor<int>)input.Contiguous();
                OwnedBuffer inBuf = default, outBuf = default;
                try
                {
                    inBuf = GetOrAllocateInt32IndexBuffer(backend, contiguousInput);
                    outBuf = AllocateFullyWrittenOutputBuffer(backend, len);
                    audio.MuLawDecoding(inBuf.Buffer, outBuf.Buffer, len, quantizationChannels);
                    var result = DeferTensorResult<T>(
                        backend, outBuf.Buffer, len, (int[])input._shape.Clone());
                    outBuf.RelinquishOwnership();
                    return result;
                }
                finally
                {
                    outBuf.DisposeAfterQueuedUse(backend);
                    inBuf.DisposeAfterQueuedUse(backend);
                }
            }
        }
        return base.MuLawDecoding<T>(input, quantizationChannels);
    }

    /// <inheritdoc/>
    public override Tensor<T> ComputeDeltas<T>(Tensor<T> input, int winLength = 5)
    {
        if (winLength < 3 || (winLength & 1) == 0)
            throw new ArgumentException(
                "winLength must be an odd integer >= 3 (denominator 2·Σk² collapses to 0 otherwise).",
                nameof(winLength));
        if (typeof(T) == typeof(float) && input.Rank >= 1)
        {
            using var __gpuOp = EnterGpuOp();
            if (TryGetBackend(out var backend) && backend is IAudioBackend audio)
            {
                int timeAxis = input._shape[input.Rank - 1];
                if (timeAxis == 0)
                    return new Tensor<T>((int[])input._shape.Clone());
                int leading = input.Length / timeAxis;
                OwnedBuffer inBuf = default, outBuf = default;
                try
                {
                    inBuf = GetOrAllocateBuffer(backend, input);
                    outBuf = AllocateFullyWrittenOutputBuffer(backend, input.Length);
                    audio.ComputeDeltas(inBuf.Buffer, outBuf.Buffer, leading, timeAxis, winLength);
                    // main's deferred result + the missing tape recording — see AmplitudeToDB.
                    var result = DeferTensorResult<T>(
                        backend, outBuf.Buffer, input.Length, (int[])input._shape.Clone());
                    outBuf.RelinquishOwnership();
                    DifferentiableOps.RecordUnary("ComputeDeltas", result, input,
                        BackwardFunctions<T>.ComputeDeltasBackward,
                        new object[] { winLength });
                    return result;
                }
                finally
                {
                    outBuf.DisposeAfterQueuedUse(backend);
                    inBuf.DisposeAfterQueuedUse(backend);
                }
            }
        }
        return base.ComputeDeltas(input, winLength);
    }

    /// <inheritdoc/>
    public override Tensor<T> Resample<T>(Tensor<T> waveform, int origRate, int newRate)
    {
        // Under GraphMode the CpuEngine op records the compiled node; each replay re-enters here outside
        // graph mode and runs the GPU kernel.
        if (Compilation.GraphMode.IsActive) return base.Resample(waveform, origRate, newRate);
        var result = ResampleOnGpu(waveform, origRate, newRate);
        // The CPU op's tape edge, on a result the kernel produced (#1680): without it every input got a zero
        // gradient on the GPU engine. A result the CPU fallback produced already carries the edge.
        if (result.GradFn is null)
        {
            BindTapeIfRecording<T>();
            Autodiff.DifferentiableOps.RecordUnary("Resample", result, waveform, Autodiff.BackwardFunctions<T>.ResampleBackward, new object[] { origRate, newRate });
        }
        return result;
    }

    private Tensor<T> ResampleOnGpu<T>(Tensor<T> waveform, int origRate, int newRate)
    {
        using var __gpuOp = EnterGpuOp();
        if (waveform is null) throw new ArgumentNullException(nameof(waveform));
        if (typeof(T) == typeof(float) && origRate > 0 && newRate == origRate
            && TryGetBackend(out var copyBackend))
        {
            var inputBuffer = GetOrAllocateBuffer(copyBackend, waveform);
            try
            {
                return DispatchDeferredGpuOp<T>(copyBackend, waveform.Length, (int[])waveform._shape.Clone(),
                    output => copyBackend.Copy(inputBuffer.Buffer, output, waveform.Length), fullyWritten: true);
            }
            finally
            {
                inputBuffer.DisposeAfterQueuedUse(copyBackend);
            }
        }
        if (typeof(T) == typeof(float) && waveform.Rank >= 1
            && origRate > 0 && newRate > 0 && origRate != newRate)
        {
            if (TryGetBackend(out var backend) && backend is IAudioBackend audio)
            {
                int inLen = waveform._shape[waveform.Rank - 1];
                if (inLen == 0)
                {
                    var emptyShape = (int[])waveform._shape.Clone();
                    emptyShape[waveform.Rank - 1] = 0;
                    return new Tensor<T>(emptyShape);
                }
                int gcd = Gcd(origRate, newRate);
                int up = newRate / gcd;
                int down = origRate / gcd;
                int halfWidth = Math.Max(8, Math.Min(256, up * 8));
                // The kernels place each output exactly with 32-bit integer math (ot = q*up + r), which needs
                // up*down < 2^31. Coprime rates beyond that (e.g. 48000:47999) take the exact CPU path.
                if ((long)up * down >= int.MaxValue) return base.Resample(waveform, origRate, newRate);

                int outLen = (int)((long)inLen * up / down);
                int leading = waveform.Length / inLen;
                // Widened arithmetic guards int overflow on huge waveforms.
                long outTotal64 = checked((long)leading * outLen);
                if (outTotal64 > int.MaxValue)
                    throw new OverflowException(
                        $"Resample output element count {outTotal64} exceeds Int32.MaxValue.");
                int outTotal = (int)outTotal64;
                if (outTotal == 0)
                {
                    var emptyShape = (int[])waveform._shape.Clone();
                    emptyShape[waveform.Rank - 1] = outLen;
                    return new Tensor<T>(emptyShape);
                }

                OwnedBuffer inBuf = default, outBuf = default;
                try
                {
                    inBuf = GetOrAllocateBuffer(backend, waveform);
                    outBuf = AllocateFullyWrittenOutputBuffer(backend, outTotal);
                    audio.Resample(inBuf.Buffer, outBuf.Buffer, leading, inLen, outLen, up, down, halfWidth);
                    var outShape = (int[])waveform._shape.Clone();
                    outShape[waveform.Rank - 1] = outLen;
                    // main's deferred result + the missing tape recording — see AmplitudeToDB.
                    var result = DeferTensorResult<T>(backend, outBuf.Buffer, outTotal, outShape);
                    outBuf.RelinquishOwnership();
                    DifferentiableOps.RecordUnary("Resample", result, waveform,
                        BackwardFunctions<T>.ResampleBackward,
                        new object[] { origRate, newRate });
                    return result;
                }
                finally
                {
                    outBuf.DisposeAfterQueuedUse(backend);
                    inBuf.DisposeAfterQueuedUse(backend);
                }
            }
        }
        return base.Resample(waveform, origRate, newRate);
    }

    private static int Gcd(int a, int b) { while (b != 0) { int t = b; b = a % b; a = t; } return a; }
}
