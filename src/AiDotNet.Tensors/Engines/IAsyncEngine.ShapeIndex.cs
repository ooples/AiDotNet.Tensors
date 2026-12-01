// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

// Shape, scan and index operations (#1811): cumulative scans, flips and rolls, triangular masks, diagonal embedding,
// index gathers and writes, pairwise distances, layer normalization, padding, the transposed product, strided copies
// and the complex FFT.
public partial interface IAsyncEngine
{
    /// <summary>Cumulative sum along <paramref name="axis"/> (see <see cref="IEngine.TensorCumSum{T}"/>).</summary>
    [AwaitableKernel("Parity210CumSumAsync")]
    ValueTask<Tensor<T>> TensorCumSumAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default);

    /// <summary>Cumulative product along <paramref name="axis"/> (see <see cref="IEngine.TensorCumProd{T}"/>).</summary>
    [AwaitableKernel("Parity210CumProdAsync")]
    ValueTask<Tensor<T>> TensorCumProdAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default);

    /// <summary>Running maximum along <paramref name="axis"/> (see <see cref="IEngine.TensorCumMax{T}"/>).</summary>
    [AwaitableKernel("Parity210CumMaxAsync")]
    ValueTask<Tensor<T>> TensorCumMaxAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default);

    /// <summary>Running minimum along <paramref name="axis"/> (see <see cref="IEngine.TensorCumMin{T}"/>).</summary>
    [AwaitableKernel("Parity210CumMinAsync")]
    ValueTask<Tensor<T>> TensorCumMinAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default);

    /// <summary>log(cumsum(exp(x))) along <paramref name="axis"/> (see <see cref="IEngine.TensorLogCumSumExp{T}"/>).</summary>
    [AwaitableKernel("Parity210LogCumSumExpAsync")]
    ValueTask<Tensor<T>> TensorLogCumSumExpAsync<T>(Tensor<T> tensor, int axis, CancellationToken cancellationToken = default);

    /// <summary>Reverses the order along each of <paramref name="axes"/> (see <see cref="IEngine.TensorFlip{T}"/>).</summary>
    [AwaitableKernel("Parity210FlipAxisAsync")]
    ValueTask<Tensor<T>> TensorFlipAsync<T>(Tensor<T> tensor, int[] axes, CancellationToken cancellationToken = default);

    /// <summary>Rotates the elements along each of <paramref name="axes"/> (see <see cref="IEngine.TensorRoll{T}"/>).</summary>
    [AwaitableKernel("Parity210Roll1DAsync")]
    ValueTask<Tensor<T>> TensorRollAsync<T>(Tensor<T> tensor, int[] shifts, int[] axes, CancellationToken cancellationToken = default);

    /// <summary>The upper triangle of the trailing matrices (see <see cref="IEngine.TensorTriu{T}"/>).</summary>
    [AwaitableKernel("Parity210TriuAsync")]
    ValueTask<Tensor<T>> TensorTriuAsync<T>(Tensor<T> tensor, int diagonal = 0, CancellationToken cancellationToken = default);

    /// <summary>The lower triangle of the trailing matrices (see <see cref="IEngine.TensorTril{T}"/>).</summary>
    [AwaitableKernel("Parity210TrilAsync")]
    ValueTask<Tensor<T>> TensorTrilAsync<T>(Tensor<T> tensor, int diagonal = 0, CancellationToken cancellationToken = default);

    /// <summary>Square matrices with the last axis on a diagonal (see <see cref="IEngine.TensorDiagEmbed{T}"/>).</summary>
    [AwaitableKernel("Parity210DiagEmbedAsync")]
    ValueTask<Tensor<T>> TensorDiagEmbedAsync<T>(Tensor<T> tensor, int offset = 0, CancellationToken cancellationToken = default);

    /// <summary>Elements at flat positions, shaped like the indices (see <see cref="IEngine.TensorTake{T}"/>).</summary>
    [AwaitableKernel("Parity210TakeLinearAsync")]
    ValueTask<Tensor<T>> TensorTakeAsync<T>(Tensor<T> tensor, Tensor<int> indices, CancellationToken cancellationToken = default);

    /// <summary>A gather along <paramref name="dim"/> (see <see cref="IEngine.TensorTakeAlongDim{T}"/>).</summary>
    [AwaitableKernel("Parity210TakeAlongDimAsync")]
    ValueTask<Tensor<T>> TensorTakeAlongDimAsync<T>(Tensor<T> tensor, Tensor<int> indices, int dim,
        CancellationToken cancellationToken = default);

    /// <summary>A copy with the indexed slices set to <paramref name="value"/> (see <see cref="IEngine.TensorIndexFill{T}"/>).</summary>
    [AwaitableKernel("Parity210IndexFillAsync")]
    ValueTask<Tensor<T>> TensorIndexFillAsync<T>(Tensor<T> tensor, int axis, Tensor<int> indices, T value,
        CancellationToken cancellationToken = default);

    /// <summary>A copy with the indexed slices taken from <paramref name="source"/> (see <see cref="IEngine.TensorIndexCopy{T}"/>).</summary>
    [AwaitableKernel("Parity210IndexCopyAsync")]
    ValueTask<Tensor<T>> TensorIndexCopyAsync<T>(Tensor<T> tensor, int axis, Tensor<int> indices, Tensor<T> source,
        CancellationToken cancellationToken = default);

    /// <summary>Pairwise p-norm distances between rows (see <see cref="IEngine.TensorCDist{T}"/>).</summary>
    [AwaitableKernel("Parity210CdistL2Async")]
    ValueTask<Tensor<T>> TensorCDistAsync<T>(Tensor<T> x1, Tensor<T> x2, double p = 2.0, CancellationToken cancellationToken = default);

    /// <summary>Cosine similarity along <paramref name="dim"/> (see <see cref="IEngine.TensorCosineSimilarity{T}"/>).</summary>
    [AwaitableKernel("Parity210CosineSimilarityLastAsync")]
    ValueTask<Tensor<T>> TensorCosineSimilarityAsync<T>(Tensor<T> x1, Tensor<T> x2, int dim = -1, double eps = 1e-8,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Layer normalization over the trailing axes <paramref name="gamma"/> spans, with the per-row mean and (biased)
    /// variance the synchronous operation returns through its out parameters (see <see cref="IEngine.LayerNorm{T}"/>).
    /// </summary>
    [AwaitableKernel("LayerNormAsync")]
    ValueTask<(Tensor<T> Output, Tensor<T> Mean, Tensor<T> Variance)> LayerNormAsync<T>(Tensor<T> input, Tensor<T> gamma,
        Tensor<T> beta, double epsilon, CancellationToken cancellationToken = default);

    /// <summary>Pads the last two axes with a constant (see <see cref="IEngine.Pad{T}"/>).</summary>
    [AwaitableKernel("Pad4DAsync")]
    ValueTask<Tensor<T>> PadAsync<T>(Tensor<T> input, int padTop, int padBottom, int padLeft, int padRight, T padValue,
        CancellationToken cancellationToken = default);

    /// <summary>Pads the trailing axes in a <see cref="PadMode"/> (see <see cref="IEngine.PadNd{T}"/>).</summary>
    [AwaitableKernel("Pad4DAsync")]
    ValueTask<Tensor<T>> PadNdAsync<T>(Tensor<T> input, int[] pad, PadMode mode, T value = default!,
        CancellationToken cancellationToken = default);

    /// <summary>a · bᵀ with b stored as [N, K] (see <see cref="IEngine.TensorMatMulTransposed{T}"/>).</summary>
    [AwaitableKernel("MatMulTransposedAsync")]
    ValueTask<Tensor<T>> TensorMatMulTransposedAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken cancellationToken = default);

    /// <summary>source[offset + i * stride] for each i (see <see cref="IEngine.StridedGather{T}"/>).</summary>
    [AwaitableKernel("StridedGatherAsync")]
    ValueTask<Vector<T>> StridedGatherAsync<T>(Vector<T> source, int offset, int stride, int count = -1,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Writes source[i] to destination[offset + i * stride], in place (see <see cref="IEngine.StridedScatter{T}"/>).
    /// </summary>
    [AwaitableKernel("StridedScatterAsync")]
    ValueTask StridedScatterAsync<T>(Vector<T> destination, Vector<T> source, int offset, int stride,
        CancellationToken cancellationToken = default);

    /// <summary>The complex FFT along the last axis of split real and imaginary parts (see <see cref="IEngine.FFT{T}"/>).</summary>
    [AwaitableKernel("LaunchFftAsync")]
    ValueTask<(Tensor<T> Real, Tensor<T> Imaginary)> FFTAsync<T>(Tensor<T> inputReal, Tensor<T> inputImag,
        CancellationToken cancellationToken = default);

    /// <summary>The inverse complex FFT along the last axis, scaled by 1/n (see <see cref="IEngine.IFFT{T}"/>).</summary>
    [AwaitableKernel("LaunchFftAsync")]
    ValueTask<(Tensor<T> Real, Tensor<T> Imaginary)> IFFTAsync<T>(Tensor<T> inputReal, Tensor<T> inputImag,
        CancellationToken cancellationToken = default);
}
