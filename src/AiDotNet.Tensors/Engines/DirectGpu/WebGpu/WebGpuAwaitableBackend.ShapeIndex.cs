// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NET7_0_OR_GREATER
using System.Threading.Tasks;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

// Shape, scan and index kernels (#1811), each the core's task-returning kernel of the same name.
public sealed partial class WebGpuAwaitableBackend
{
    Task IAwaitableGpuBackend.Parity210CumSumAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => _core.Parity210CumSumAsync(input, output, outerSize, axisSize, innerSize);

    Task IAwaitableGpuBackend.Parity210CumProdAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => _core.Parity210CumProdAsync(input, output, outerSize, axisSize, innerSize);

    Task IAwaitableGpuBackend.Parity210CumMaxAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => _core.Parity210CumMaxAsync(input, output, outerSize, axisSize, innerSize);

    Task IAwaitableGpuBackend.Parity210CumMinAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => _core.Parity210CumMinAsync(input, output, outerSize, axisSize, innerSize);

    Task IAwaitableGpuBackend.Parity210LogCumSumExpAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => _core.Parity210LogCumSumExpAsync(input, output, outerSize, axisSize, innerSize);

    Task IAwaitableGpuBackend.Parity210FlipAxisAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize)
        => _core.Parity210FlipAxisAsync(input, output, outerSize, axisSize, innerSize);

    Task IAwaitableGpuBackend.Parity210Roll1DAsync(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize, int shift)
    {
        if (axisSize > 0)
        {
            shift %= axisSize;
            if (shift < 0) shift += axisSize;
        }
        return _core.Parity210Roll1DAsync(input, output, outerSize, axisSize, innerSize, shift);
    }

    Task IAwaitableGpuBackend.Parity210TriuAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int rows, int cols, int diagonal)
        => _core.Parity210TriuAsync(input, output, batchSize, rows, cols, diagonal);

    Task IAwaitableGpuBackend.Parity210TrilAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int rows, int cols, int diagonal)
        => _core.Parity210TrilAsync(input, output, batchSize, rows, cols, diagonal);

    Task IAwaitableGpuBackend.Parity210DiagEmbedAsync(IGpuBuffer input, IGpuBuffer output, int batchSize, int diagLen, int matSize, int offset)
        => _core.Parity210DiagEmbedAsync(input, output, batchSize, diagLen, matSize, offset);

    Task IAwaitableGpuBackend.Parity210TakeLinearAsync(IGpuBuffer input, IGpuBuffer indicesInt32, IGpuBuffer output, int outSize,
        int inputLinearLen)
        => _core.Parity210TakeLinearAsync(input, indicesInt32, output, outSize, inputLinearLen);

    Task IAwaitableGpuBackend.Parity210TakeAlongDimAsync(IGpuBuffer input, IGpuBuffer indicesInt32, IGpuBuffer output,
        int outerSize, int idxAxis, int innerSize, int srcAxis)
        => _core.Parity210TakeAlongDimAsync(input, indicesInt32, output, outerSize, idxAxis, innerSize, srcAxis);

    Task IAwaitableGpuBackend.Parity210IndexCopyAsync(IGpuBuffer output, IGpuBuffer indicesInt32, IGpuBuffer source,
        int outerSize, int dstAxis, int innerSize, int idxLen)
        => _core.Parity210IndexCopyAsync(output, indicesInt32, source, outerSize, dstAxis, innerSize, idxLen);

    Task IAwaitableGpuBackend.Parity210IndexFillAsync(IGpuBuffer output, IGpuBuffer indicesInt32, float fillValue,
        int outerSize, int dstAxis, int innerSize, int idxLen)
        => _core.Parity210IndexFillAsync(output, indicesInt32, fillValue, outerSize, dstAxis, innerSize, idxLen);

    Task IAwaitableGpuBackend.Parity210CdistL2Async(IGpuBuffer x1, IGpuBuffer x2, IGpuBuffer output, int n, int m, int d)
        => _core.Parity210CdistL2Async(x1, x2, output, n, m, d);

    Task IAwaitableGpuBackend.Parity210CosineSimilarityLastAsync(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int n, int d, float eps)
        => _core.Parity210CosineSimilarityLastAsync(a, b, output, n, d, eps);

    Task IAwaitableGpuBackend.LayerNormAsync(IGpuBuffer input, IGpuBuffer gamma, IGpuBuffer beta, IGpuBuffer output, int batchSize,
        int featureSize, float epsilon)
        => _core.LayerNormAsync(input, gamma, beta, output, batchSize, featureSize, epsilon);

    Task IAwaitableGpuBackend.Pad4DAsync(IGpuBuffer input, IGpuBuffer output, int N, int C, int Hin, int Win,
        int padN0, int padN1, int padC0, int padC1, int padH0, int padH1, int padW0, int padW1, int mode, float padValue)
        => _core.Pad4DAsync(input, output, N, C, Hin, Win, padN0, padN1, padC0, padC1, padH0, padH1, padW0, padW1, mode, padValue);

    Task IAwaitableGpuBackend.MatMulTransposedAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha, float beta)
        => _core.MatMulTransposedAsync(A, B, C, M, N, K, alpha, beta);

    Task IAwaitableGpuBackend.StridedGatherAsync(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
        => _core.StridedGatherAsync(src, dst, offset, stride, count);

    Task IAwaitableGpuBackend.StridedScatterAsync(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
        => _core.StridedScatterAsync(src, dst, offset, stride, count);

    Task IAwaitableGpuBackend.LaunchFftAsync(IGpuBuffer buffer, int batchCount, int n, bool inverse)
        => _core.LaunchFftAsync(buffer, batchCount, n, inverse);
}
#endif
