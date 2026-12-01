// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

[assembly: AwaitableKernelExclusion("ComputeDistancesAsync",
    "An approximate-nearest-neighbour index primitive (IAnnBackend) the ANN indexes call on host arrays; no IEngine operation computes it.")]
[assembly: AwaitableKernelExclusion("IvfAssignAsync",
    "The IVF coarse-quantizer assignment of the ANN indexes (IAnnBackend); no IEngine operation computes it.")]
[assembly: AwaitableKernelExclusion("PqComputeDistanceTablesAsync",
    "The product-quantization distance tables of the ANN indexes (IAnnBackend); no IEngine operation computes it.")]
[assembly: AwaitableKernelExclusion("PqAdcScanAsync",
    "The product-quantization asymmetric distance scan of the ANN indexes (IAnnBackend); no IEngine operation computes it.")]

// RS0026: the grid-sample twins mirror IEngine's overload pairs, which differ in required parameters; the only
// optional parameter they share is the trailing cancellation token, so no call can bind to the wrong overload.
#pragma warning disable RS0026

namespace AiDotNet.Tensors.Engines;

// Geometry, detection, RoI and audio twins (#1811). Each runs its kernel for float tensors in the shapes the
// synchronous GPU engine sends to the same kernel (NCHW images, [n, 4] boxes, [K, 5] RoIs, the last axis as time),
// and answers through the CPU engine otherwise; see the class remarks.
public sealed partial class AwaitableGpuTensorEngine
{
    // ---- Geometry ----------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> InterpolateAsync<T>(Tensor<T> input, int[] sizes, InterpolateMode mode, bool alignCorners = false,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (sizes is null) throw new ArgumentNullException(nameof(sizes));
        Func<Tensor<T>> onCpu = () => _cpu.Interpolate(input, sizes, mode, alignCorners);
        // The kernel resizes the two spatial axes of an NCHW image; linear (1D) and trilinear (3D) stay on the CPU.
        if (DeviceKind<T>() != GpuElementType.Float32 || input.Rank != 4 || sizes.Length != 2 || input.Length == 0
            || (mode != InterpolateMode.Nearest && mode != InterpolateMode.Bilinear && mode != InterpolateMode.Bicubic
                && mode != InterpolateMode.Area))
            return Completed(onCpu);
        int n = input._shape[0], c = input._shape[1], hin = input._shape[2], win = input._shape[3];
        int hout = sizes[0], wout = sizes[1];
        if (hout <= 0 || wout <= 0 || !FitsInt(out int size, n, c, hout, wout)) return Completed(onCpu);
        return OnDevice(new[] { input }, size, new[] { n, c, hout, wout }, GpuElementType.Float32,
            (be, inputs, output) => be.Interpolate2DAsync(inputs[0], output, n, c, hin, win, hout, wout, (int)mode, alignCorners),
            onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleAsync<T>(Tensor<T> input, Tensor<T> grid, CancellationToken cancellationToken = default)
        // This overload is torchvision's default: bilinear, zero padding, align_corners false.
        => GridSampleOnDevice(input, grid, GridSampleMode.Bilinear, GridSamplePadding.Zeros, alignCorners: false,
            cancellationToken, () => _cpu.GridSample(input, grid));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleAsync<T>(Tensor<T> input, Tensor<T> grid, GridSampleMode mode, GridSamplePadding padding,
        bool alignCorners, CancellationToken cancellationToken = default)
        => GridSampleOnDevice(input, grid, mode, padding, alignCorners, cancellationToken,
            () => _cpu.GridSample(input, grid, mode, padding, alignCorners));

    private ValueTask<Tensor<T>> GridSampleOnDevice<T>(Tensor<T> input, Tensor<T> grid, GridSampleMode mode,
        GridSamplePadding padding, bool alignCorners, CancellationToken cancellationToken, Func<Tensor<T>> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (grid is null) throw new ArgumentNullException(nameof(grid));
        // NCHW input [N, C, H, W], grid [N, outH, outW, 2] -> [N, C, outH, outW]. A mismatched batch is reported by the CPU.
        if (DeviceKind<T>() != GpuElementType.Float32 || input.Rank != 4 || grid.Rank != 4 || grid._shape[3] != 2
            || grid._shape[0] != input._shape[0] || input.Length == 0 || grid.Length == 0)
            return Completed(onCpu);
        int n = input._shape[0], c = input._shape[1], h = input._shape[2], w = input._shape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        if (!FitsInt(out int size, n, c, outH, outW)) return Completed(onCpu);
        return OnDevice(new[] { input, grid }, size, new[] { n, c, outH, outW }, GpuElementType.Float32,
            (be, inputs, output) => be.GridSample2DAsync(inputs[0], inputs[1], output, n, h, w, c, outH, outW,
                (int)mode, (int)padding, alignCorners),
            onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleBackwardInputAsync<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape,
        CancellationToken cancellationToken = default)
        => GridSampleBackwardInputOnDevice(gradOutput, grid, inputShape, GridSampleMode.Bilinear, GridSamplePadding.Zeros,
            alignCorners: false, cancellationToken, () => _cpu.GridSampleBackwardInput(gradOutput, grid, inputShape));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleBackwardInputAsync<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners, CancellationToken cancellationToken = default)
        => GridSampleBackwardInputOnDevice(gradOutput, grid, inputShape, mode, padding, alignCorners, cancellationToken,
            () => _cpu.GridSampleBackwardInput(gradOutput, grid, inputShape, mode, padding, alignCorners));

    private ValueTask<Tensor<T>> GridSampleBackwardInputOnDevice<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners, CancellationToken cancellationToken, Func<Tensor<T>> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (grid is null) throw new ArgumentNullException(nameof(grid));
        if (inputShape is null) throw new ArgumentNullException(nameof(inputShape));
        if (DeviceKind<T>() != GpuElementType.Float32 || inputShape.Length != 4 || gradOutput.Rank != 4 || grid.Rank != 4
            || grid._shape[3] != 2 || gradOutput.Length == 0)
            return Completed(onCpu);
        int n = inputShape[0], c = inputShape[1], h = inputShape[2], w = inputShape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        // A mismatched shape would read out of bounds on the device; the CPU reports it.
        if (grid._shape[0] != n || !SameShape(gradOutput.Shape.ToArray(), new[] { n, c, outH, outW })
            || n <= 0 || c <= 0 || h <= 0 || w <= 0 || !FitsInt(out int size, n, c, h, w))
            return Completed(onCpu);
        var shape = (int[])inputShape.Clone();
        // The kernel accumulates (several sampling points can read one pixel), so its output starts zeroed.
        return OnDeviceFloat(new[] { FloatOperand(gradOutput), FloatOperand(grid) }, new[] { size }, zeroOutputs: true,
            (be, inputs, outputs) => be.GridSample2DBackwardInputAsync(inputs[0], inputs[1], outputs[0], n, h, w, c, outH, outW,
                (int)mode, (int)padding, alignCorners),
            results => FromDevice<T>(results[0], size, shape), onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleBackwardGridAsync<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid,
        CancellationToken cancellationToken = default)
        => GridSampleBackwardGridOnDevice(gradOutput, input, grid, GridSampleMode.Bilinear, GridSamplePadding.Zeros,
            alignCorners: false, cancellationToken, () => _cpu.GridSampleBackwardGrid(gradOutput, input, grid));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleBackwardGridAsync<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners, CancellationToken cancellationToken = default)
        => GridSampleBackwardGridOnDevice(gradOutput, input, grid, mode, padding, alignCorners, cancellationToken,
            () => _cpu.GridSampleBackwardGrid(gradOutput, input, grid, mode, padding, alignCorners));

    private ValueTask<Tensor<T>> GridSampleBackwardGridOnDevice<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners, CancellationToken cancellationToken, Func<Tensor<T>> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (grid is null) throw new ArgumentNullException(nameof(grid));
        if (DeviceKind<T>() != GpuElementType.Float32 || input.Rank != 4 || gradOutput.Rank != 4 || grid.Rank != 4
            || grid._shape[3] != 2 || grid.Length == 0 || gradOutput.Length == 0 || input.Length == 0)
            return Completed(onCpu);
        int n = input._shape[0], c = input._shape[1], h = input._shape[2], w = input._shape[3];
        int outH = grid._shape[1], outW = grid._shape[2];
        if (grid._shape[0] != n || !SameShape(gradOutput.Shape.ToArray(), new[] { n, c, outH, outW }))
            return Completed(onCpu);
        return OnDevice(new[] { gradOutput, input, grid }, grid.Length, grid.Shape.ToArray(), GpuElementType.Float32,
            (be, inputs, output) => be.GridSample2DBackwardGridAsync(inputs[0], inputs[1], inputs[2], output, n, h, w, c,
                outH, outW, (int)mode, (int)padding, alignCorners),
            onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> AffineGrid3DAsync<T>(Tensor<T> theta, int outputDepth, int outputHeight, int outputWidth,
        bool alignCorners = false, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (theta is null) throw new ArgumentNullException(nameof(theta));
        Func<Tensor<T>> onCpu = () => _cpu.AffineGrid3D(theta, outputDepth, outputHeight, outputWidth, alignCorners);
        // theta [N, 3, 4] -> grid [N, D, H, W, 3].
        if (DeviceKind<T>() != GpuElementType.Float32 || theta.Rank != 3 || theta._shape[1] != 3 || theta._shape[2] != 4
            || theta.Length == 0 || outputDepth <= 0 || outputHeight <= 0 || outputWidth <= 0)
            return Completed(onCpu);
        int n = theta._shape[0];
        if (!FitsInt(out int size, n, outputDepth, outputHeight, outputWidth, 3)) return Completed(onCpu);
        return OnDevice(new[] { theta }, size, new[] { n, outputDepth, outputHeight, outputWidth, 3 }, GpuElementType.Float32,
            (be, inputs, output) => be.AffineGrid3DAsync(inputs[0], output, n, outputDepth, outputHeight, outputWidth, alignCorners),
            onCpu);
    }

    // ---- Detection ---------------------------------------------------------------------------------------------

    private delegate Task PairwiseKernel(IAwaitableGpuBackend backend, IGpuBuffer boxesA, IGpuBuffer boxesB, IGpuBuffer output,
        int n, int m);

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> BoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
        => Pairwise(boxesA, boxesB, cancellationToken, (be, a, b, o, n, m) => be.BoxIouAsync(a, b, o, n, m),
            () => _cpu.BoxIou(boxesA, boxesB));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GeneralizedBoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
        => Pairwise(boxesA, boxesB, cancellationToken, (be, a, b, o, n, m) => be.GeneralizedBoxIouAsync(a, b, o, n, m),
            () => _cpu.GeneralizedBoxIou(boxesA, boxesB));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> DistanceBoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
        => Pairwise(boxesA, boxesB, cancellationToken, (be, a, b, o, n, m) => be.DistanceBoxIouAsync(a, b, o, n, m),
            () => _cpu.DistanceBoxIou(boxesA, boxesB));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> CompleteBoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
        => Pairwise(boxesA, boxesB, cancellationToken, (be, a, b, o, n, m) => be.CompleteBoxIouAsync(a, b, o, n, m),
            () => _cpu.CompleteBoxIou(boxesA, boxesB));

    private ValueTask<Tensor<T>> Pairwise<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken,
        PairwiseKernel kernel, Func<Tensor<T>> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (boxesA is null) throw new ArgumentNullException(nameof(boxesA));
        if (boxesB is null) throw new ArgumentNullException(nameof(boxesB));
        if (DeviceKind<T>() != GpuElementType.Float32 || !IsBoxList(boxesA) || !IsBoxList(boxesB))
            return Completed(onCpu);
        int n = boxesA._shape[0], m = boxesB._shape[0];
        if (n == 0 || m == 0 || !FitsInt(out int size, n, m)) return Completed(onCpu);
        return OnDevice(new[] { boxesA, boxesB }, size, new[] { n, m }, GpuElementType.Float32,
            (be, inputs, output) => kernel(be, inputs[0], inputs[1], output, n, m), onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> BoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA,
        Tensor<T> boxesB, CancellationToken cancellationToken = default)
        => IouBackward(gradOutput, boxesA, boxesB, 0, cancellationToken, () => _cpu.BoxIouBackward(gradOutput, boxesA, boxesB));

    /// <inheritdoc/>
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> GeneralizedBoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA,
        Tensor<T> boxesB, CancellationToken cancellationToken = default)
        => IouBackward(gradOutput, boxesA, boxesB, 1, cancellationToken,
            () => _cpu.GeneralizedBoxIouBackward(gradOutput, boxesA, boxesB));

    /// <inheritdoc/>
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> DistanceBoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA,
        Tensor<T> boxesB, CancellationToken cancellationToken = default)
        => IouBackward(gradOutput, boxesA, boxesB, 2, cancellationToken,
            () => _cpu.DistanceBoxIouBackward(gradOutput, boxesA, boxesB));

    /// <inheritdoc/>
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> CompleteBoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA,
        Tensor<T> boxesB, CancellationToken cancellationToken = default)
        => IouBackward(gradOutput, boxesA, boxesB, 3, cancellationToken,
            () => _cpu.CompleteBoxIouBackward(gradOutput, boxesA, boxesB));

    // variant is the kernel's code: 0 IoU, 1 GIoU, 2 DIoU, 3 CIoU.
    private ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> IouBackward<T>(Tensor<T> gradOutput, Tensor<T> boxesA, Tensor<T> boxesB,
        int variant, CancellationToken cancellationToken, Func<(Tensor<T> gradA, Tensor<T> gradB)> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (gradOutput is null) throw new ArgumentNullException(nameof(gradOutput));
        if (boxesA is null) throw new ArgumentNullException(nameof(boxesA));
        if (boxesB is null) throw new ArgumentNullException(nameof(boxesB));
        if (DeviceKind<T>() != GpuElementType.Float32 || !IsBoxList(boxesA) || !IsBoxList(boxesB))
            return new ValueTask<(Tensor<T>, Tensor<T>)>(onCpu());
        int n = boxesA._shape[0], m = boxesB._shape[0];
        if (n == 0 || m == 0 || !SameShape(gradOutput.Shape.ToArray(), new[] { n, m }) || !FitsInt(out _, n, m))
            return new ValueTask<(Tensor<T>, Tensor<T>)>(onCpu());
        return OnDeviceFloat(new[] { FloatOperand(gradOutput), FloatOperand(boxesA), FloatOperand(boxesB) },
            new[] { n * 4, m * 4 }, zeroOutputs: false,
            (be, inputs, outputs) => be.IouFamilyBackwardAsync(inputs[0], inputs[1], inputs[2], outputs[0], outputs[1], n, m, variant),
            results => (FromDevice<T>(results[0], n * 4, new[] { n, 4 }), FromDevice<T>(results[1], m * 4, new[] { m, 4 })),
            onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> BoxAreaAsync<T>(Tensor<T> boxes, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (boxes is null) throw new ArgumentNullException(nameof(boxes));
        Func<Tensor<T>> onCpu = () => _cpu.BoxArea(boxes);
        if (DeviceKind<T>() != GpuElementType.Float32 || !IsBoxList(boxes) || boxes.Length == 0) return Completed(onCpu);
        int n = boxes._shape[0];
        return OnDevice(new[] { boxes }, n, new[] { n }, GpuElementType.Float32,
            (be, inputs, output) => be.BoxAreaAsync(inputs[0], output, n), onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> BoxConvertAsync<T>(Tensor<T> boxes, BoxFormat from, BoxFormat to, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (boxes is null) throw new ArgumentNullException(nameof(boxes));
        Func<Tensor<T>> onCpu = () => _cpu.BoxConvert(boxes, from, to);
        // Any leading shape of 4-element boxes; the same format is the CPU's copy.
        if (DeviceKind<T>() != GpuElementType.Float32 || from == to || boxes.Rank < 1 || boxes._shape[boxes.Rank - 1] != 4
            || boxes.Length == 0 || (uint)from > 2 || (uint)to > 2)
            return Completed(onCpu);
        int n = boxes.Length / 4;
        return OnDevice(new[] { boxes }, boxes.Length, boxes.Shape.ToArray(), GpuElementType.Float32,
            (be, inputs, output) => be.BoxConvertAsync(inputs[0], output, n, (int)from, (int)to), onCpu);
    }

    // ---- RoI ---------------------------------------------------------------------------------------------------

    private delegate Task RoiKernel(IAwaitableGpuBackend backend, IGpuBuffer input, IGpuBuffer boxes, IGpuBuffer output,
        int n, int c, int h, int w, int k);

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> RoIAlignAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        float spatialScale, int samplingRatio, bool aligned, CancellationToken cancellationToken = default)
        => Roi(input, boxes, outputChannels: null, outputHeight, outputWidth, cancellationToken,
            (be, x, b, o, n, c, h, w, k) => be.RoIAlignAsync(x, b, o, n, c, h, w, k, outputHeight, outputWidth,
                spatialScale, samplingRatio, aligned),
            () => _cpu.RoIAlign(input, boxes, outputHeight, outputWidth, spatialScale, samplingRatio, aligned));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> RoIPoolAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        float spatialScale, CancellationToken cancellationToken = default)
        => Roi(input, boxes, outputChannels: null, outputHeight, outputWidth, cancellationToken,
            (be, x, b, o, n, c, h, w, k) => be.RoIPoolAsync(x, b, o, n, c, h, w, k, outputHeight, outputWidth, spatialScale),
            () => _cpu.RoIPool(input, boxes, outputHeight, outputWidth, spatialScale));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> PsRoIAlignAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        int outputChannels, float spatialScale, int samplingRatio, CancellationToken cancellationToken = default)
        => Roi(input, boxes, outputChannels, outputHeight, outputWidth, cancellationToken,
            (be, x, b, o, n, c, h, w, k) => be.PsRoIAlignAsync(x, b, o, n, c, h, w, k, outputHeight, outputWidth,
                outputChannels, spatialScale, samplingRatio),
            () => _cpu.PsRoIAlign(input, boxes, outputHeight, outputWidth, outputChannels, spatialScale, samplingRatio));

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> PsRoIPoolAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        int outputChannels, float spatialScale, CancellationToken cancellationToken = default)
        => Roi(input, boxes, outputChannels, outputHeight, outputWidth, cancellationToken,
            (be, x, b, o, n, c, h, w, k) => be.PsRoIPoolAsync(x, b, o, n, c, h, w, k, outputHeight, outputWidth,
                outputChannels, spatialScale),
            () => _cpu.PsRoIPool(input, boxes, outputHeight, outputWidth, outputChannels, spatialScale));

    // input [N, C, H, W] and boxes [K, 5] (batch index, x1, y1, x2, y2) -> [K, C or outputChannels, outH, outW].
    private ValueTask<Tensor<T>> Roi<T>(Tensor<T> input, Tensor<T> boxes, int? outputChannels, int outputHeight, int outputWidth,
        CancellationToken cancellationToken, RoiKernel kernel, Func<Tensor<T>> onCpu)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (boxes is null) throw new ArgumentNullException(nameof(boxes));
        if (DeviceKind<T>() != GpuElementType.Float32 || input.Rank != 4 || boxes.Rank != 2 || boxes._shape[1] != 5
            || input.Length == 0 || boxes.Length == 0 || outputHeight <= 0 || outputWidth <= 0)
            return Completed(onCpu);
        int n = input._shape[0], c = input._shape[1], h = input._shape[2], w = input._shape[3];
        int k = boxes._shape[0];
        var floatBoxes = (Tensor<float>)(object)boxes;
        for (int i = 0; i < k; i++)
        {
            double image = Math.Truncate(floatBoxes.GetFlat(i * 5));
            if (!(image >= 0 && image < n)) return Completed(onCpu);
        }
        int channels = outputChannels ?? c;
        if (channels <= 0 || !FitsInt(out int size, k, channels, outputHeight, outputWidth)) return Completed(onCpu);
        // Position-sensitive pooling needs one input channel per output channel and bin; the CPU reports any other count.
        if (outputChannels is int oc && (long)oc * outputHeight * outputWidth != c) return Completed(onCpu);
        return OnDevice(new[] { input, boxes }, size, new[] { k, channels, outputHeight, outputWidth }, GpuElementType.Float32,
            (be, inputs, output) => kernel(be, inputs[0], inputs[1], output, n, c, h, w, k), onCpu);
    }

    // ---- Audio -------------------------------------------------------------------------------------------------

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> AmplitudeToDBAsync<T>(Tensor<T> input, float minAmplitude = 1e-10f, float? topDb = null,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (input is null) throw new ArgumentNullException(nameof(input));
        Func<Tensor<T>> onCpu = () => _cpu.AmplitudeToDB(input, minAmplitude, topDb);
        // A top-dB floor is relative to the tensor's peak, a reduction the kernel does not do: the CPU answers, as on the
        // synchronous engine. So does a non-positive floor, which the CPU reports.
        if (DeviceKind<T>() != GpuElementType.Float32 || topDb.HasValue || !(minAmplitude > 0f) || input.Length == 0)
            return Completed(onCpu);
        int length = input.Length;
        return OnDevice(new[] { input }, length, input.Shape.ToArray(), GpuElementType.Float32,
            (be, inputs, output) => be.AmplitudeToDBAsync(inputs[0], output, length, minAmplitude, 0f, clipTopDb: false), onCpu);
    }

    // 2^16 channels keep float32's error under 1/256 of a code; 256 (8-bit audio) is the usual count.
    private const int MaxDeviceMuLawChannels = 1 << 16;

    /// <inheritdoc/>
    public ValueTask<Tensor<int>> MuLawEncodingAsync<T>(Tensor<T> input, int quantizationChannels = 256,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (input is null) throw new ArgumentNullException(nameof(input));
        Func<Tensor<int>> onCpu = () => _cpu.MuLawEncoding(input, quantizationChannels);
        // The kernel computes each code in float32 and writes it as a float. Its rounding error grows with the code
        // range (about qc * 2^-24 of a code), so channel counts past MaxDeviceMuLawChannels go to the CPU, where the
        // highest codes would otherwise round to a neighbour or, past 2^24, not be representable at all.
        if (DeviceKind<T>() != GpuElementType.Float32 || quantizationChannels < 2 || quantizationChannels > MaxDeviceMuLawChannels
            || input.Length == 0)
            return new ValueTask<Tensor<int>>(onCpu());
        int length = input.Length;
        var shape = input.Shape.ToArray();
        return OnDeviceFloat(new[] { FloatOperand(input) }, new[] { length }, zeroOutputs: false,
            (be, inputs, outputs) => be.MuLawEncodingAsync(inputs[0], outputs[0], length, quantizationChannels),
            results =>
            {
                var codes = new int[length];
                for (int i = 0; i < length; i++) codes[i] = (int)results[0][i];
                return new Tensor<int>(codes, shape);
            },
            onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> MuLawDecodingAsync<T>(Tensor<int> input, int quantizationChannels = 256,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (input is null) throw new ArgumentNullException(nameof(input));
        Func<Tensor<T>> onCpu = () => _cpu.MuLawDecoding<T>(input, quantizationChannels);
        if (DeviceKind<T>() != GpuElementType.Float32 || quantizationChannels < 2 || input.Length == 0)
            return Completed(onCpu);
        int length = input.Length;
        var shape = input.Shape.ToArray();
        return OnDeviceFloat(new Func<IAwaitableGpuBackend, IGpuBuffer>[] { be => be.AllocateIntBuffer(input.ToArray()) },
            new[] { length }, zeroOutputs: false,
            (be, inputs, outputs) => be.MuLawDecodingAsync(inputs[0], outputs[0], length, quantizationChannels),
            results => FromDevice<T>(results[0], length, shape), onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> ComputeDeltasAsync<T>(Tensor<T> input, int winLength = 5, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (input is null) throw new ArgumentNullException(nameof(input));
        Func<Tensor<T>> onCpu = () => _cpu.ComputeDeltas(input, winLength);
        // An even or short window has no centred regression; the CPU reports it.
        if (DeviceKind<T>() != GpuElementType.Float32 || winLength < 3 || (winLength & 1) == 0 || input.Rank < 1
            || input.Length == 0)
            return Completed(onCpu);
        int timeAxis = input._shape[input.Rank - 1];
        int leading = input.Length / timeAxis;
        return OnDevice(new[] { input }, input.Length, input.Shape.ToArray(), GpuElementType.Float32,
            (be, inputs, output) => be.ComputeDeltasAsync(inputs[0], output, leading, timeAxis, winLength), onCpu);
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> ResampleAsync<T>(Tensor<T> waveform, int origRate, int newRate, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (waveform is null) throw new ArgumentNullException(nameof(waveform));
        Func<Tensor<T>> onCpu = () => _cpu.Resample(waveform, origRate, newRate);
        // Equal rates are the CPU's copy; invalid rates are reported there.
        if (DeviceKind<T>() != GpuElementType.Float32 || waveform.Rank < 1 || waveform.Length == 0
            || origRate <= 0 || newRate <= 0 || origRate == newRate)
            return Completed(onCpu);
        int inLen = waveform._shape[waveform.Rank - 1];
        int gcd = GreatestCommonDivisor(origRate, newRate);
        int up = newRate / gcd, down = origRate / gcd;
        // The synchronous engine's filter: the same taps as the CPU's windowed sinc.
        int halfWidth = (int)Math.Max(8L, Math.Min(256L, (long)up * 8));
        long outLength = (long)inLen * up / down;
        int leading = waveform.Length / inLen;
        // The kernel places each output with 32-bit integer math (ot = q * up + r), which needs up * down < 2^31.
        if ((long)up * down >= int.MaxValue || outLength == 0 || outLength > int.MaxValue) return Completed(onCpu);
        int outLen = (int)outLength;
        if (!FitsInt(out int size, leading, outLen)) return Completed(onCpu);
        var shape = waveform.Shape.ToArray();
        shape[shape.Length - 1] = outLen;
        return OnDevice(new[] { waveform }, size, shape, GpuElementType.Float32,
            (be, inputs, output) => be.ResampleAsync(inputs[0], output, leading, inLen, outLen, up, down, halfWidth), onCpu);
    }

    // ---- Routing -----------------------------------------------------------------------------------------------

    private delegate Task MultiLaunch(IAwaitableGpuBackend backend, IGpuBuffer[] inputs, IGpuBuffer[] outputs);

    private Func<IAwaitableGpuBackend, IGpuBuffer> FloatOperand<T>(Tensor<T> tensor)
        => _ => Upload(tensor, GpuElementType.Float32);

    // A float kernel with any operands (an int32 one included) and several outputs. Outputs the kernel accumulates into
    // start zeroed: a pooled buffer can hold an earlier operation's values. Each output is read back, then shaped by
    // fromDevice; the CPU answers on a capability gap or a buffer past the device's cap, as in OnDevice.
    private async ValueTask<TResult> OnDeviceFloat<TResult>(Func<IAwaitableGpuBackend, IGpuBuffer>[] operands, int[] outputSizes,
        bool zeroOutputs, MultiLaunch launch, Func<float[][], TResult> fromDevice, Func<TResult> onCpu)
    {
        ThrowIfDisposed();
        float[][]? results = null;
        var buffers = new List<IGpuBuffer>(operands.Length + outputSizes.Length);
        try
        {
            var inputs = new IGpuBuffer[operands.Length];
            for (int i = 0; i < operands.Length; i++)
            {
                inputs[i] = operands[i](_backend);
                buffers.Add(inputs[i]);
            }
            var outputs = new IGpuBuffer[outputSizes.Length];
            for (int i = 0; i < outputSizes.Length; i++)
            {
                outputs[i] = zeroOutputs ? _backend.AllocateBuffer(new float[outputSizes[i]]) : _backend.AllocateBuffer(outputSizes[i]);
                buffers.Add(outputs[i]);
            }
            await launch(_backend, inputs, outputs).ConfigureAwait(false);
            var downloaded = new float[outputSizes.Length][];
            for (int i = 0; i < outputSizes.Length; i++)
                downloaded[i] = await _backend.DownloadBufferAsync(outputs[i]).ConfigureAwait(false);
            results = downloaded;
        }
        catch (NotSupportedException)
        {
            results = null;
        }
        catch (GpuBufferTooLargeException) when (BufferCapFallsBackToCpu)
        {
            results = null;
        }
        finally
        {
            foreach (var buffer in buffers) buffer.Dispose();
        }
        return results is null ? onCpu() : fromDevice(results);
    }

    private static bool IsBoxList<T>(Tensor<T> boxes) => boxes.Rank == 2 && boxes._shape[1] == 4;

    // The product of the extents, when it fits a device buffer's int element count; a larger one is the CPU's.
    private static bool FitsInt(out int size, params int[] extents)
    {
        long product = 1;
        foreach (int extent in extents)
        {
            product *= extent;
            if (product > int.MaxValue)
            {
                size = 0;
                return false;
            }
        }
        size = (int)product;
        return true;
    }

    private static int GreatestCommonDivisor(int a, int b)
    {
        while (b != 0)
        {
            int t = b;
            b = a % b;
            a = t;
        }
        return a;
    }
}
