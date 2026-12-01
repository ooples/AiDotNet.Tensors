// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.LinearAlgebra;

// RS0026: the grid-sample twins mirror IEngine's overload pairs, which differ in required parameters; the only
// optional parameter they share is the trailing cancellation token, so no call can bind to the wrong overload.
#pragma warning disable RS0026

namespace AiDotNet.Tensors.Engines;

// Geometry (resizing, grid sampling), detection (boxes, IoU), RoI pooling and audio operations (#1811).
public partial interface IAsyncEngine
{
    /// <summary>Resizes the spatial axes (see <see cref="IEngine.Interpolate{T}"/>).</summary>
    [AwaitableKernel("Interpolate2DAsync")]
    ValueTask<Tensor<T>> InterpolateAsync<T>(Tensor<T> input, int[] sizes, InterpolateMode mode, bool alignCorners = false,
        CancellationToken cancellationToken = default);

    /// <summary>Bilinear grid sampling, zero padding (see <see cref="IEngine.GridSample{T}(Tensor{T}, Tensor{T})"/>).</summary>
    [AwaitableKernel("GridSample2DAsync")]
    ValueTask<Tensor<T>> GridSampleAsync<T>(Tensor<T> input, Tensor<T> grid, CancellationToken cancellationToken = default);

    /// <summary>Grid sampling (see <see cref="IEngine.GridSample{T}(Tensor{T}, Tensor{T}, GridSampleMode, GridSamplePadding, bool)"/>).</summary>
    [AwaitableKernel("GridSample2DAsync")]
    ValueTask<Tensor<T>> GridSampleAsync<T>(Tensor<T> input, Tensor<T> grid, GridSampleMode mode, GridSamplePadding padding,
        bool alignCorners, CancellationToken cancellationToken = default);

    /// <summary>The input gradient of the bilinear, zero-padded grid sample (see <see cref="IEngine.GridSampleBackwardInput{T}(Tensor{T}, Tensor{T}, int[])"/>).</summary>
    [AwaitableKernel("GridSample2DBackwardInputAsync")]
    ValueTask<Tensor<T>> GridSampleBackwardInputAsync<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape,
        CancellationToken cancellationToken = default);

    /// <summary>The input gradient of a grid sample (see <see cref="IEngine.GridSampleBackwardInput{T}(Tensor{T}, Tensor{T}, int[], GridSampleMode, GridSamplePadding, bool)"/>).</summary>
    [AwaitableKernel("GridSample2DBackwardInputAsync")]
    ValueTask<Tensor<T>> GridSampleBackwardInputAsync<T>(Tensor<T> gradOutput, Tensor<T> grid, int[] inputShape,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners, CancellationToken cancellationToken = default);

    /// <summary>The grid gradient of the bilinear, zero-padded grid sample (see <see cref="IEngine.GridSampleBackwardGrid{T}(Tensor{T}, Tensor{T}, Tensor{T})"/>).</summary>
    [AwaitableKernel("GridSample2DBackwardGridAsync")]
    ValueTask<Tensor<T>> GridSampleBackwardGridAsync<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid,
        CancellationToken cancellationToken = default);

    /// <summary>The grid gradient of a grid sample (see <see cref="IEngine.GridSampleBackwardGrid{T}(Tensor{T}, Tensor{T}, Tensor{T}, GridSampleMode, GridSamplePadding, bool)"/>).</summary>
    [AwaitableKernel("GridSample2DBackwardGridAsync")]
    ValueTask<Tensor<T>> GridSampleBackwardGridAsync<T>(Tensor<T> gradOutput, Tensor<T> input, Tensor<T> grid,
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners, CancellationToken cancellationToken = default);

    /// <summary>A 3D affine sampling grid (see <see cref="IEngine.AffineGrid3D{T}"/>).</summary>
    [AwaitableKernel("AffineGrid3DAsync")]
    ValueTask<Tensor<T>> AffineGrid3DAsync<T>(Tensor<T> theta, int outputDepth, int outputHeight, int outputWidth,
        bool alignCorners = false, CancellationToken cancellationToken = default);

    /// <summary>Pairwise IoU (see <see cref="IEngine.BoxIou{T}"/>).</summary>
    [AwaitableKernel("BoxIouAsync")]
    ValueTask<Tensor<T>> BoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default);

    /// <summary>Pairwise generalized IoU (see <see cref="IEngine.GeneralizedBoxIou{T}"/>).</summary>
    [AwaitableKernel("GeneralizedBoxIouAsync")]
    ValueTask<Tensor<T>> GeneralizedBoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default);

    /// <summary>Pairwise distance IoU (see <see cref="IEngine.DistanceBoxIou{T}"/>).</summary>
    [AwaitableKernel("DistanceBoxIouAsync")]
    ValueTask<Tensor<T>> DistanceBoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default);

    /// <summary>Pairwise complete IoU (see <see cref="IEngine.CompleteBoxIou{T}"/>).</summary>
    [AwaitableKernel("CompleteBoxIouAsync")]
    ValueTask<Tensor<T>> CompleteBoxIouAsync<T>(Tensor<T> boxesA, Tensor<T> boxesB, CancellationToken cancellationToken = default);

    /// <summary>The gradients of <see cref="BoxIouAsync{T}"/> (see <see cref="IEngine.BoxIouBackward{T}"/>).</summary>
    [AwaitableKernel("IouFamilyBackwardAsync")]
    ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> BoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA, Tensor<T> boxesB,
        CancellationToken cancellationToken = default);

    /// <summary>The gradients of <see cref="GeneralizedBoxIouAsync{T}"/> (see <see cref="IEngine.GeneralizedBoxIouBackward{T}"/>).</summary>
    [AwaitableKernel("IouFamilyBackwardAsync")]
    ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> GeneralizedBoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA,
        Tensor<T> boxesB, CancellationToken cancellationToken = default);

    /// <summary>The gradients of <see cref="DistanceBoxIouAsync{T}"/> (see <see cref="IEngine.DistanceBoxIouBackward{T}"/>).</summary>
    [AwaitableKernel("IouFamilyBackwardAsync")]
    ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> DistanceBoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA,
        Tensor<T> boxesB, CancellationToken cancellationToken = default);

    /// <summary>The gradients of <see cref="CompleteBoxIouAsync{T}"/> (see <see cref="IEngine.CompleteBoxIouBackward{T}"/>).</summary>
    [AwaitableKernel("IouFamilyBackwardAsync")]
    ValueTask<(Tensor<T> gradA, Tensor<T> gradB)> CompleteBoxIouBackwardAsync<T>(Tensor<T> gradOutput, Tensor<T> boxesA,
        Tensor<T> boxesB, CancellationToken cancellationToken = default);

    /// <summary>The area of each box (see <see cref="IEngine.BoxArea{T}"/>).</summary>
    [AwaitableKernel("BoxAreaAsync")]
    ValueTask<Tensor<T>> BoxAreaAsync<T>(Tensor<T> boxes, CancellationToken cancellationToken = default);

    /// <summary>Converts boxes between formats (see <see cref="IEngine.BoxConvert{T}"/>).</summary>
    [AwaitableKernel("BoxConvertAsync")]
    ValueTask<Tensor<T>> BoxConvertAsync<T>(Tensor<T> boxes, BoxFormat from, BoxFormat to, CancellationToken cancellationToken = default);

    /// <summary>RoIAlign (see <see cref="IEngine.RoIAlign{T}"/>).</summary>
    [AwaitableKernel("RoIAlignAsync")]
    ValueTask<Tensor<T>> RoIAlignAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        float spatialScale, int samplingRatio, bool aligned, CancellationToken cancellationToken = default);

    /// <summary>RoI max pooling (see <see cref="IEngine.RoIPool{T}"/>).</summary>
    [AwaitableKernel("RoIPoolAsync")]
    ValueTask<Tensor<T>> RoIPoolAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        float spatialScale, CancellationToken cancellationToken = default);

    /// <summary>Position-sensitive RoIAlign (see <see cref="IEngine.PsRoIAlign{T}"/>).</summary>
    [AwaitableKernel("PsRoIAlignAsync")]
    ValueTask<Tensor<T>> PsRoIAlignAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        int outputChannels, float spatialScale, int samplingRatio, CancellationToken cancellationToken = default);

    /// <summary>Position-sensitive RoI pooling (see <see cref="IEngine.PsRoIPool{T}"/>).</summary>
    [AwaitableKernel("PsRoIPoolAsync")]
    ValueTask<Tensor<T>> PsRoIPoolAsync<T>(Tensor<T> input, Tensor<T> boxes, int outputHeight, int outputWidth,
        int outputChannels, float spatialScale, CancellationToken cancellationToken = default);

    /// <summary>Amplitude to decibels (see <see cref="IEngine.AmplitudeToDB{T}"/>).</summary>
    [AwaitableKernel("AmplitudeToDBAsync")]
    ValueTask<Tensor<T>> AmplitudeToDBAsync<T>(Tensor<T> input, float minAmplitude = 1e-10f, float? topDb = null,
        CancellationToken cancellationToken = default);

    /// <summary>μ-law encoding to integer codes (see <see cref="IEngine.MuLawEncoding{T}"/>).</summary>
    [AwaitableKernel("MuLawEncodingAsync")]
    ValueTask<Tensor<int>> MuLawEncodingAsync<T>(Tensor<T> input, int quantizationChannels = 256,
        CancellationToken cancellationToken = default);

    /// <summary>μ-law decoding of integer codes (see <see cref="IEngine.MuLawDecoding{T}"/>).</summary>
    [AwaitableKernel("MuLawDecodingAsync")]
    ValueTask<Tensor<T>> MuLawDecodingAsync<T>(Tensor<int> input, int quantizationChannels = 256,
        CancellationToken cancellationToken = default);

    /// <summary>Delta coefficients over the last axis (see <see cref="IEngine.ComputeDeltas{T}"/>).</summary>
    [AwaitableKernel("ComputeDeltasAsync")]
    ValueTask<Tensor<T>> ComputeDeltasAsync<T>(Tensor<T> input, int winLength = 5, CancellationToken cancellationToken = default);

    /// <summary>Resamples the last axis from one rate to another (see <see cref="IEngine.Resample{T}"/>).</summary>
    [AwaitableKernel("ResampleAsync")]
    ValueTask<Tensor<T>> ResampleAsync<T>(Tensor<T> waveform, int origRate, int newRate, CancellationToken cancellationToken = default);
}
