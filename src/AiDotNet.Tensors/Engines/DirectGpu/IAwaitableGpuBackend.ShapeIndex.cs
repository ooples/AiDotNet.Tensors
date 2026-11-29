// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Threading.Tasks;

namespace AiDotNet.Tensors.Engines.DirectGpu;

// Shape, scan and index kernels (#1811). Arguments mean what they mean on IParity210Backend, IGeometryBackend and
// IDirectGpuBackend; every row-major layout is [outerSize, axisSize, innerSize] around the axis an operation works on.
public partial interface IAwaitableGpuBackend
{
    /// <summary>
    /// A new <see cref="GpuElementType.Int32"/> buffer holding <paramref name="data"/>: an index operand. The upload is
    /// queued, not waited on.
    /// </summary>
    IGpuBuffer AllocateIntBuffer(int[] data);

    /// <summary>Inclusive running sum along the axis.</summary>
    Task Parity210CumSumAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize);

    /// <summary>Inclusive running product along the axis.</summary>
    Task Parity210CumProdAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize);

    /// <summary>Running maximum along the axis (a leading NaN stays, ties keep the earlier element).</summary>
    Task Parity210CumMaxAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize);

    /// <summary>Running minimum along the axis (a leading NaN stays, ties keep the earlier element).</summary>
    Task Parity210CumMinAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize);

    /// <summary>Running log(sum(exp)) along the axis.</summary>
    Task Parity210LogCumSumExpAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize);

    /// <summary>Reverses the axis.</summary>
    Task Parity210FlipAxisAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize);

    /// <summary>output[.., i, ..] = input[.., (i - shift) mod axisSize, ..].</summary>
    Task Parity210Roll1DAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize, int shift);

    /// <summary>Keeps the elements with column - row &gt;= diagonal of each [rows, cols] matrix, zeroes the rest.</summary>
    Task Parity210TriuAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int rows, int cols, int diagonal);

    /// <summary>Keeps the elements with column - row &lt;= diagonal of each [rows, cols] matrix, zeroes the rest.</summary>
    Task Parity210TrilAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int rows, int cols, int diagonal);

    /// <summary>Each [diagLen] row placed on diagonal <paramref name="offset"/> of a zero [matSize, matSize] matrix.</summary>
    Task Parity210DiagEmbedAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int diagLen, int matSize, int offset);

    /// <summary>output[i] = input[indices[i]], zero for an index outside [0, inputLinearLen).</summary>
    Task Parity210TakeLinearAsync(IGpuBuffer input, IGpuBuffer indicesInt32, IGpuBuffer output, int outSize, int inputLinearLen);

    /// <summary>output[o, i, n] = input[o, indices[o, i, n], n] over an index axis of idxAxis and a source axis of srcAxis.</summary>
    Task Parity210TakeAlongDimAsync(IGpuBuffer input, IGpuBuffer indicesInt32, IGpuBuffer output,
        int outerSize, int idxAxis, int innerSize, int srcAxis);

    /// <summary>
    /// In place: output[o, indices[i], n] = source[o, i, n]. The writes of repeated indices race, so the indices must be
    /// distinct for a defined result.
    /// </summary>
    Task Parity210IndexCopyAsync(IGpuBuffer output, IGpuBuffer indicesInt32, IGpuBuffer source,
        int outerSize, int dstAxis, int innerSize, int idxLen);

    /// <summary>In place: output[o, indices[i], n] = fillValue.</summary>
    Task Parity210IndexFillAsync(IGpuBuffer output, IGpuBuffer indicesInt32, float fillValue,
        int outerSize, int dstAxis, int innerSize, int idxLen);

    /// <summary>output[i, j] = ‖x1[i] - x2[j]‖₂ for x1 [n, d] and x2 [m, d].</summary>
    Task Parity210CdistL2Async(IGpuBuffer x1, IGpuBuffer x2, IGpuBuffer output, int n, int m, int d);

    /// <summary>output[i] = a[i]·b[i] / (max(‖a[i]‖, eps) · max(‖b[i]‖, eps)) over rows of length d.</summary>
    Task Parity210CosineSimilarityLastAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int n, int d, float eps);

    /// <summary>Normalizes each row of a [batchSize, featureSize] matrix, then scales by gamma and shifts by beta.</summary>
    Task LayerNormAsync(IGpuBuffer input, IGpuBuffer gamma, IGpuBuffer beta, IGpuBuffer output, int batchSize, int featureSize,
        float epsilon = 1e-5f);

    /// <summary>Pads an [N, C, H, W] tensor; <paramref name="mode"/> is a <see cref="PadMode"/>.</summary>
    Task Pad4DAsync(IGpuBuffer input, IGpuBuffer output, int N, int C, int Hin, int Win,
        int padN0, int padN1, int padC0, int padC1, int padH0, int padH1, int padW0, int padW1, int mode, float padValue);

    /// <summary>C[M, N] = alpha · A[M, K] · B[N, K]ᵀ + beta · C, row-major.</summary>
    Task MatMulTransposedAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f);

    /// <summary>dst[i] = src[offset + i * stride] for i below count.</summary>
    Task StridedGatherAsync(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count);

    /// <summary>dst[offset + i * stride] = src[i] for i below count.</summary>
    Task StridedScatterAsync(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count);

    /// <summary>
    /// In place, the complex FFT of each of <paramref name="batchCount"/> rows of n interleaved (re, im) pairs; the
    /// inverse is scaled by 1/n. n must be a power of two.
    /// </summary>
    Task LaunchFftAsync(IGpuBuffer buffer, int batchCount, int n, bool inverse);
}
