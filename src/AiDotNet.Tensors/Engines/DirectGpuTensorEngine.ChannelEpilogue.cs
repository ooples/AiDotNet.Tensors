// Copyright (c) CrowdTrainer LLC. All rights reserved.
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    /// <summary>
    /// A convolution output's per-channel epilogue in one launch (<see cref="AiDotNet.Tensors.Engines.DirectGpu.IChannelEpilogueBackend"/>):
    /// <c>act(((z + bias[c]) * scale[c]) + shift[c])</c> over an NCHW <paramref name="z"/>, each of bias, scale and shift
    /// optional (any shape holding the channel count's values: a rank-1 [C] bias, an inference BatchNorm's [1, C, 1, 1]
    /// scale and shift). <paramref name="activation"/> is a <see cref="AiDotNet.Tensors.Engines.DirectGpu.ChannelEpilogueActivation"/> code. Null --
    /// nothing launched -- when the backend or shape does not take it; the caller runs the separate ops. Records nothing:
    /// the compiled plan's fusion supplies the backward. <paramref name="channelsLast"/>: z is channels-last.
    /// </summary>
    internal Tensor<float>? TryChannelEpilogue(Tensor<float> z, Tensor<float>? bias, Tensor<float>? scale,
        Tensor<float>? shift, int activation, float slope, bool channelsLast = false)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not AiDotNet.Tensors.Engines.DirectGpu.IChannelEpilogueBackend epilogue
            || !TryChannelLayout(z, bias, scale, shift, channelsLast, out int batch, out int channels, out int spatial)
            || !AiDotNet.Tensors.Engines.DirectGpu.ChannelEpilogueActivation.Accepts(activation, slope))
            return null;
        using var bufZ = new QueuedLease(backend, GetOrAllocateBuffer(backend, z));
        using var bufBias = new QueuedLease(backend, bias is null ? default : GetWeightBufferPreferResident(backend, bias, PersistentTensorRole.Biases));
        using var bufScale = new QueuedLease(backend, scale is null ? default : GetWeightBufferPreferResident(backend, scale, PersistentTensorRole.NormalizationParams));
        using var bufShift = new QueuedLease(backend, shift is null ? default : GetWeightBufferPreferResident(backend, shift, PersistentTensorRole.NormalizationParams));
        var bufOut = AllocateFullyWrittenOutputBuffer(backend, z.Length);
        try
        {
            bool ran = epilogue.TryChannelEpilogue(bufZ.Buffer, bias is null ? null : bufBias.Buffer,
                scale is null ? null : bufScale.Buffer, shift is null ? null : bufShift.Buffer, bufOut.Buffer,
                batch, channels, spatial, activation, slope);
            if (!ran) return null;
            var result = DeferTensorResult<float>(backend, bufOut.Buffer, z.Length, z.Shape.ToArray());
            bufOut.RelinquishOwnership();
            return result;
        }
        finally
        {
            bufOut.DisposeAfterQueuedUse(backend);
        }
    }

    /// <summary>
    /// The epilogue's backward to z in one launch: <c>act'(output) * gradOutput * scale[c]</c>, the mask from the
    /// forward's <paramref name="output"/>. Null -- nothing launched -- as for the forward.
    /// </summary>
    internal Tensor<float>? TryChannelEpilogueBackward(Tensor<float> gradOutput, Tensor<float> output,
        Tensor<float>? scale, int activation, float slope, bool channelsLast = false)
    {
        using var __gpuOp = EnterGpuOp();
        if (!TryGetBackend(out var backend) || backend is not AiDotNet.Tensors.Engines.DirectGpu.IChannelEpilogueBackend epilogue
            || gradOutput.Length != output.Length
            || !TryChannelLayout(output, null, scale, null, channelsLast, out int batch, out int channels, out int spatial)
            || !AiDotNet.Tensors.Engines.DirectGpu.ChannelEpilogueActivation.Accepts(activation, slope))
            return null;
        using var bufDy = new QueuedLease(backend, GetOrAllocateBuffer(backend, gradOutput));
        using var bufY = new QueuedLease(backend, GetOrAllocateBuffer(backend, output));
        using var bufScale = new QueuedLease(backend, scale is null ? default : GetWeightBufferPreferResident(backend, scale, PersistentTensorRole.NormalizationParams));
        var bufDz = AllocateFullyWrittenOutputBuffer(backend, output.Length);
        try
        {
            bool ran = epilogue.TryChannelEpilogueBackward(bufDy.Buffer, bufY.Buffer, scale is null ? null : bufScale.Buffer,
                bufDz.Buffer, batch, channels, spatial, activation, slope);
            if (!ran) return null;
            var result = DeferTensorResult<float>(backend, bufDz.Buffer, output.Length, output.Shape.ToArray());
            bufDz.RelinquishOwnership();
            return result;
        }
        finally
        {
            bufDz.DisposeAfterQueuedUse(backend);
        }
    }

    // A contiguous rank-4 activation and per-channel operands of exactly C values each. NCHW: [batch, channels, spatial];
    // channels-last: [n * h * w, channels], the epilogue's batch the rows and its spatial extent 1.
    private static bool TryChannelLayout(Tensor<float> z, Tensor<float>? bias, Tensor<float>? scale, Tensor<float>? shift,
        bool channelsLast, out int batch, out int channels, out int spatial)
    {
        batch = channels = spatial = 0;
        if (z.Rank != 4 || !z.IsContiguous) return false;
        var d = z.Shape._dims;
        channels = d[1];
        batch = channelsLast ? d[0] * d[2] * d[3] : d[0];
        spatial = channelsLast ? 1 : d[2] * d[3];
        if (batch <= 0 || channels <= 0 || spatial <= 0) return false;
        return (bias is null || bias.Length == channels && bias.IsContiguous)
               && (scale is null || scale.Length == channels && scale.IsContiguous)
               && (shift is null || shift.Length == channels && shift.IsContiguous);
    }
}
