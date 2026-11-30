// Copyright (c) CrowdTrainer LLC. All rights reserved.
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// A channels-last 16-bit convolution's backward prologue in one pass (#1751): the activation's backward over dY, the
/// bias gradient's reduction and dY's narrowing into the 16-bit channels-last copy both backward passes read. Before,
/// three passes read dY's whole plane, each memory-bound.
/// </summary>
[BackendSpecificRoute("CUDA one-pass convolution backward prologue; every backend runs its relu backward, bias-gradient sum and channels-last narrowing as passes of their own",
    nameof(IDirectGpuBackend.ReluBackward), nameof(IDirectGpuBackend.SumAxis))]
internal interface IConvBackwardPrologueBackend
{
    /// <summary>The FP32 scratch <see cref="TryConvBackwardPrologue"/> asks for its bias partials; 0: unsupported.</summary>
    int ConvBackwardPrologueScratchFloats(int batch, int channels, int spatial);

    /// <summary>
    /// Over FP32 NCHW [batch][channels][spatial]: g = relu ? (output &gt; 0 ? gradOutput : 0) : gradOutput (relu_backward's
    /// rule over the post-activation output) written to <paramref name="gradPreActivation"/>, narrowed into 16-bit
    /// [batch][spatial][channels] <paramref name="narrowed"/> (as IChannelsLastMixedConvBackend.NarrowToChannelsLast),
    /// and summed over batch and spatial into <paramref name="gradBias"/> (when not null) in a fixed order. False --
    /// nothing written -- when the backend cannot.
    /// </summary>
    bool TryConvBackwardPrologue(IGpuBuffer gradOutput, IGpuBuffer? output, IGpuBuffer gradPreActivation,
        IGpuBuffer narrowed, IGpuBuffer scratch, IGpuBuffer? gradBias, int batch, int channels, int spatial,
        GpuMixedPrecisionDataType dataType, bool relu);
}
