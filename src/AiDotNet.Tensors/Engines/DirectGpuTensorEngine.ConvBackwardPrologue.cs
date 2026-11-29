// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

public partial class DirectGpuTensorEngine
{
    private long _convBackwardPrologues;

    /// <summary>Fused convolution backward prologues this engine ran (test hook).</summary>
    internal long ConvBackwardPrologueCount => Interlocked.Read(ref _convBackwardPrologues);

    /// <summary>
    /// The backward prologue of a convolution with a bias and activation epilogue, in one pass, inside a compiled step
    /// whose convolution backward runs channels-last in 16 bits (#1751): the pre-activation gradient
    /// (<paramref name="relu"/>: relu_backward over the post-activation <paramref name="output"/>), the bias gradient
    /// (when <paramref name="wantBiasGradient"/>) and dY's 16-bit channels-last copy, which the convolution's two
    /// backward passes then read instead of narrowing it themselves. <paramref name="scope"/> holds the backward's
    /// precision and that copy: dispose it after the convolution's backward. False -- nothing launched -- where it does
    /// not apply; the caller runs the passes separately.
    /// </summary>
    internal bool TryConvBackwardPrologue<T>(Tensor<T> gradOutput, Tensor<T> output, bool relu, bool wantBiasGradient,
        object[] savedState, out Tensor<T>? gradPreActivation, out Tensor<T>? gradBias, out IDisposable? scope)
    {
        gradPreActivation = null;
        gradBias = null;
        scope = null;
        // FP32 throughout, as the GPU precision policy runs the relu backward and the bias reduction under any autocast
        // precision (its typed kernels cover neither), so the typed-elementwise gate of the resident paths is not needed.
        if (typeof(T) != typeof(float) || !ResidentStepActive
            || gradOutput.Rank != 4 || !gradOutput.IsContiguous || !output.IsContiguous
            || output.Length != gradOutput.Length || !TryGetBackend(out var backend)
            || backend is not IConvBackwardPrologueBackend prologue)
            return false;
        int batch = gradOutput._shape[0], channels = gradOutput._shape[1];
        long spatialLong = (long)gradOutput._shape[2] * gradOutput._shape[3];
        if (spatialLong > int.MaxValue) return false;
        int spatial = (int)spatialLong, count = gradOutput.Length;
        int partialFloats = prologue.ConvBackwardPrologueScratchFloats(batch, channels, spatial);
        if (partialFloats <= 0) return false;

        using var __gpuOp = EnterGpuOp();
        // The precision the convolution's backward replays, and the share its passes look the copy up in.
        var precision = PushBackwardConvPrecision(savedState, this);
        bool entered = false;
        OwnedBuffer narrowed = default, partials = default;
        try
        {
            if (!TryResolveAutocastConvRoute(backend, out var route)
                || route.Conv is not IChannelsLastMixedConvBackend channelsLast
                || !channelsLast.SupportsChannelsLastMixedConv(route.DataType)
                || NarrowedOperandShare.Current is not { } share)
                return false;
            var g = ResolveResidentBufferNoUpload(backend, gradOutput, count);
            var o = relu ? ResolveResidentBufferNoUpload(backend, output, count) : null;
            if (g is null || (relu && o is null)) return false;

            var pre = CreateResidentOutput<T>(backend, gradOutput.Shape._dims);
            var preBuffer = GetOrCreateResidentBuffer(backend, pre, count, fullyWritten: true);
            Tensor<T>? bias = null;
            IGpuBuffer? biasBuffer = null;
            if (wantBiasGradient)
            {
                bias = CreateResidentOutput<T>(backend, new[] { channels });
                biasBuffer = GetOrCreateResidentBuffer(backend, bias, channels, fullyWritten: true);
            }
            narrowed = AllocateTransientScratch(backend, HalfStorageFloats(count), fullyWritten: true);
            partials = AllocateTransientScratch(backend, partialFloats, fullyWritten: true);
            if (!prologue.TryConvBackwardPrologue(g, o, preBuffer, narrowed.Buffer, partials.Buffer, biasBuffer, batch,
                    channels, spatial, route.DataType, relu))
                return false;
            ResidentSyncCheck("ConvBackwardPrologue");
            BindResidentBuffer(pre, preBuffer, backend);
            if (bias is not null) BindResidentBuffer(bias, biasBuffer!, backend);
            share.Adopt(preBuffer, batch, channels, spatial, (int)route.DataType, narrowed, backend);
            gradPreActivation = pre;
            gradBias = bias;
            scope = precision;
            entered = true;
            Interlocked.Increment(ref _convBackwardPrologues);
            return true;
        }
        finally
        {
            partials.DisposeAfterQueuedUse(backend);
            narrowed.DisposeAfterQueuedUse(backend);   // a no-op once the share adopted it
            if (!entered) precision.Dispose();
        }
    }
}
