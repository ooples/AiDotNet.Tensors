// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.LinearAlgebra;

// RS0026: the grid-sample twins mirror IEngine's overload pairs, which differ in required parameters; the only
// optional parameter they share is the trailing cancellation token, so no call can bind to the wrong overload.
#pragma warning disable RS0026

namespace AiDotNet.Tensors.Engines;

// Geometry, detection, RoI and audio twins (#1811): the synchronous result, already complete. The parameterless
// grid-sample backward overloads are dispatched through IEngine, where a derived engine maps them explicitly.
public partial class CpuEngine
{
    /// <inheritdoc/>
    public ValueTask<Tensor<T>> InterpolateAsync<T>(Tensor<T> input, int[] sizes, InterpolateMode mode, bool alignCorners = false, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(Interpolate(input, sizes, mode, alignCorners));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleAsync<T>(Tensor<T> input, Tensor<T> grid, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(GridSample(input, grid));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleAsync<T>(Tensor<T> input, Tensor<T> grid, GridSampleMode mode, GridSamplePadding padding,
        bool alignCorners, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(GridSample(input, grid, mode, padding, alignCorners));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleBackwardInputAsync<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(((IEngine)this).GridSampleBackwardInput(gradOutput, grid, inputShape));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleBackwardInputAsync<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(GridSampleBackwardInput(gradOutput, grid, inputShape, mode, padding, alignCorners));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleBackwardGridAsync<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(((IEngine)this).GridSampleBackwardGrid(gradOutput, input, grid));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GridSampleBackwardGridAsync<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(GridSampleBackwardGrid(gradOutput, input, grid, mode, padding, alignCorners));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> AffineGrid3DAsync<T>(Tensor<T> theta, int outputDepth, int outputHeight, int outputWidth,
        bool alignCorners = false, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(AffineGrid3D(theta, outputDepth, outputHeight, outputWidth, alignCorners));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> BoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(BoxIou(boxesA, boxesB));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> GeneralizedBoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(GeneralizedBoxIou(boxesA, boxesB));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> DistanceBoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(DistanceBoxIou(boxesA, boxesB));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> CompleteBoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(CompleteBoxIou(boxesA, boxesB));
    }

    /// <inheritdoc/>
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> BoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<(Tensor<T> gradA, Tensor<T> gradB)>(BoxIouBackward(gradOutput, boxesA, boxesB));
    }

    /// <inheritdoc/>
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> GeneralizedBoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<(Tensor<T> gradA, Tensor<T> gradB)>(GeneralizedBoxIouBackward(gradOutput, boxesA, boxesB));
    }

    /// <inheritdoc/>
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> DistanceBoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<(Tensor<T> gradA, Tensor<T> gradB)>(DistanceBoxIouBackward(gradOutput, boxesA, boxesB));
    }

    /// <inheritdoc/>
    public ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> CompleteBoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<(Tensor<T> gradA, Tensor<T> gradB)>(CompleteBoxIouBackward(gradOutput, boxesA, boxesB));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> BoxAreaAsync<T>(Tensor<T> boxes, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(BoxArea(boxes));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> BoxConvertAsync<T>(Tensor<T> boxes, BoxFormat from, BoxFormat to, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(BoxConvert(boxes, from, to));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> RoIAlignAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        float spatialScale, int samplingRatio, bool aligned, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(RoIAlign(input, boxes, outputHeight, outputWidth, spatialScale, samplingRatio, aligned));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> RoIPoolAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        float spatialScale, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(RoIPool(input, boxes, outputHeight, outputWidth, spatialScale));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> PsRoIAlignAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        int outputChannels, float spatialScale, int samplingRatio, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(PsRoIAlign(input, boxes, outputHeight, outputWidth, outputChannels, spatialScale, samplingRatio));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> PsRoIPoolAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        int outputChannels, float spatialScale, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(PsRoIPool(input, boxes, outputHeight, outputWidth, outputChannels, spatialScale));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> AmplitudeToDBAsync<T>(Tensor<T> input, float minAmplitude = 1e-10f, float? topDb = null, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(AmplitudeToDB(input, minAmplitude, topDb));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<int>> MuLawEncodingAsync<T>(Tensor<T> input, int quantizationChannels = 256, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<int>>(MuLawEncoding(input, quantizationChannels));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> MuLawDecodingAsync<T>(Tensor<int> input, int quantizationChannels = 256, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(MuLawDecoding<T>(input, quantizationChannels));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> ComputeDeltasAsync<T>(Tensor<T> input, int winLength = 5, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(ComputeDeltas(input, winLength));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> ResampleAsync<T>(Tensor<T> waveform, int origRate, int newRate, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(Resample(waveform, origRate, newRate));
    }
}
