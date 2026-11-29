// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

// The shape, scan and index operations of IAsyncEngine: the synchronous result, already complete.
public partial class CpuEngine
{
    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCumSumAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorCumSum(tensor, axis));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCumProdAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorCumProd(tensor, axis));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCumMaxAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorCumMax(tensor, axis));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCumMinAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorCumMin(tensor, axis));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorLogCumSumExpAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorLogCumSumExp(tensor, axis));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorFlipAsync<T>(Tensor<T> tensor, int[] axes, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorFlip(tensor, axes));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorRollAsync<T>(Tensor<T> tensor, int[] shifts, int[] axes, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorRoll(tensor, shifts, axes));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorTriuAsync<T>(Tensor<T> tensor, int diagonal = 0, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorTriu(tensor, diagonal));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorTrilAsync<T>(Tensor<T> tensor, int diagonal = 0, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorTril(tensor, diagonal));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorDiagEmbedAsync<T>(Tensor<T> tensor, int offset = 0, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorDiagEmbed(tensor, offset));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorTakeAsync<T>(Tensor<T> tensor, Tensor<int> indices, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorTake(tensor, indices));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorTakeAlongDimAsync<T>(Tensor<T> tensor, Tensor<int> indices, int dim,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorTakeAlongDim(tensor, indices, dim));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorIndexFillAsync<T>(Tensor<T> tensor, int axis, Tensor<int> indices, T value,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorIndexFill(tensor, axis, indices, value));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorIndexCopyAsync<T>(Tensor<T> tensor, int axis, Tensor<int> indices, Tensor<T> source,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorIndexCopy(tensor, axis, indices, source));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCDistAsync<T>(Tensor<T> x1, Tensor<T> x2, double p = 2.0, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorCDist(x1, x2, p));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorCosineSimilarityAsync<T>(Tensor<T> x1, Tensor<T> x2, int dim = -1, double eps = 1e-8,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorCosineSimilarity(x1, x2, dim, eps));
    }

    /// <inheritdoc/>
    public ValueTask<(Tensor<T> Output, Tensor<T> Mean, Tensor<T> Variance)> LayerNormAsync<T>(Tensor<T> input, Tensor<T> gamma,
        Tensor<T> beta, double epsilon, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var output = LayerNorm(input, gamma, beta, epsilon, out var mean, out var variance);
        return new ValueTask<(Tensor<T>, Tensor<T>, Tensor<T>)>((output, mean, variance));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> PadAsync<T>(Tensor<T> input, int padTop, int padBottom, int padLeft, int padRight, T padValue,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(Pad(input, padTop, padBottom, padLeft, padRight, padValue));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> PadNdAsync<T>(Tensor<T> input, int[] pad, PadMode mode, T value = default!,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(PadNd(input, pad, mode, value));
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> TensorMatMulTransposedAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Tensor<T>>(TensorMatMulTransposed(a, b));
    }

    /// <inheritdoc/>
    public ValueTask<Vector<T>> StridedGatherAsync<T>(Vector<T> source, int offset, int stride, int count = -1,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new ValueTask<Vector<T>>(StridedGather(source, offset, stride, count));
    }

    /// <inheritdoc/>
    public ValueTask StridedScatterAsync<T>(Vector<T> destination, Vector<T> source, int offset, int stride,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        StridedScatter(destination, source, offset, stride);
        return default;
    }

    /// <inheritdoc/>
    public ValueTask<(Tensor<T> Real, Tensor<T> Imaginary)> FFTAsync<T>(Tensor<T> inputReal, Tensor<T> inputImag,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        FFT(inputReal, inputImag, out var real, out var imaginary);
        return new ValueTask<(Tensor<T>, Tensor<T>)>((real, imaginary));
    }

    /// <inheritdoc/>
    public ValueTask<(Tensor<T> Real, Tensor<T> Imaginary)> IFFTAsync<T>(Tensor<T> inputReal, Tensor<T> inputImag,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        IFFT(inputReal, inputImag, out var real, out var imaginary);
        return new ValueTask<(Tensor<T>, Tensor<T>)>((real, imaginary));
    }
}
