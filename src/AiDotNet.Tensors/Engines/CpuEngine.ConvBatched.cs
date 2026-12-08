using System;
using System.Buffers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// The float32 im2col conv over the whole batch at once, forward and backward. The forward's per-image paths ran
/// strided and small-plane convs 2-15x slower than one batch-wide GEMM. In the backward, the per-image path ran one
/// GEMM per image whose reduction axis was that image's output positions - 16 for a 256->512 stride-2 conv on 8x8
/// inputs - so each GEMM
/// rewrote the full kernel-sized output for a handful of multiply-adds, and the batch-parallel variant then allocated
/// a kernel-sized gradient per image and summed them serially. Laying the batch's columns side by side gives one GEMM
/// whose reduction axis is batch x output positions.
/// </summary>
public partial class CpuEngine
{
    // The batch-wide column buffer is colH x (batch * colW) floats. 16M (64 MB) is also the largest operand SimdGemm
    // materializes a transpose of; larger problems keep the per-image path. Without native BLAS the GEMMs run on SimdGemm:
    // BlasProvider.GemmEx would serve them from BlasManaged, measured ~5x slower on transposed operands.
    private const long ConvBackwardBatchedMaxColumnElements = 16L * 1024 * 1024;

    // Stride-1 input gradients run as a transposed conv, which wins on large planes (1.4 ms against 8 ms batched at 64
    // channels on 32x32) and loses on small ones; the batched path takes output planes up to this many positions.
    private const int ConvBackwardInputBatchedMaxPlane = 64;

    // The batched forward's GEMM is [outC, colH] x [colH, batch*colW]. SimdGemm's direct kernels win up to this depth
    // (64->128 stride 2 on 32x32: 1.3 ms against 2.1 ms on BlasManaged); past it BlasManaged's packed kernel does
    // (512 channels on 4x4, K = 4608: 1.8 ms against 4.2 ms).
    private const int ConvForwardBatchedSimdGemmMaxK = 1152;

    /// <summary>
    /// Whether a batched float32 forward conv takes the batch-wide im2col GEMM: strided convs, whose per-image paths
    /// measured 2-15x slower (64->128 stride 2 on 32x32: 20 ms against 1.3 ms), and small output planes, where the
    /// Winograd and implicit-GEMM routes are starved for columns. Large stride-1 planes keep the existing dispatch.
    /// </summary>
    private static bool UseBatchedConvForward(int batch, int inChannels, int kernelHeight, int kernelWidth,
        int strideH, int strideW, int outputHeight, int outputWidth, int outChannels)
        => (strideH > 1 || strideW > 1 || outputHeight * outputWidth <= ConvBackwardInputBatchedMaxPlane)
           && UseBatchedConv(batch, inChannels * kernelHeight * kernelWidth, outputHeight * outputWidth, outChannels);

    private static bool UseBatchedConv(int batch, int colH, int colW, int outChannels)
        => batch > 1
           && (long)colH * batch * colW <= ConvBackwardBatchedMaxColumnElements
           && (long)outChannels * batch * colW <= ConvBackwardBatchedMaxColumnElements;

    /// <summary>Repacks a [batch, outChannels, colW] gradient as [outChannels, batch * colW].</summary>
    private static void PackConvGradOutputByChannel([ReadOnlyOperand] float[] gradOutput, float[] packed, int batch, int outChannels, int colW)
    {
        int colWAll = batch * colW;
        CpuParallelSettings.ParallelForOrSerial(0, outChannels, (long)outChannels * colWAll, oc =>
        {
            for (int b = 0; b < batch; b++)
                Array.Copy(gradOutput, (b * outChannels + oc) * colW, packed, oc * colWAll + b * colW, colW);
        }, deterministicSafe: true);
    }

    private static void Conv2DBackwardKernelBatchedFloat(
        float[] destF, int destOff, bool accumulate, [ReadOnlyOperand] float[] gradOutputF, [ReadOnlyOperand] float[] inputF,
        int batch, int inChannels, int height, int width,
        int outChannels, int kernelHeight, int kernelWidth,
        int strideH, int strideW, int padH, int padW, int dilationH, int dilationW,
        int outputHeight, int outputWidth)
    {
        int colH = inChannels * kernelHeight * kernelWidth;
        int colW = outputHeight * outputWidth;
        int colWAll = batch * colW;
        int totalLen = outChannels * colH;
        int inputSliceSize = inChannels * height * width;
        var pool = ArrayPool<float>.Shared;
        var cols = pool.Rent(colH * colWAll);
        var packedGrad = pool.Rent(outChannels * colWAll);
        // dW is G . cols^T, both operands rows of batch*colW. GEMM materializes a transposed operand, so transpose the
        // smaller one: with fewer output channels than column rows (every DenseNet/ResNet bottleneck), compute
        // dW^T = cols . G^T with G packed straight into G^T, never a cols-sized copy (up to 64 MB the pool then kept).
        bool transposedProduct = outChannels < colH;
        var result = accumulate || transposedProduct ? pool.Rent(totalLen) : destF;
        int resultOff = accumulate || transposedProduct ? 0 : destOff;
        try
        {
            CpuParallelSettings.ParallelForOrSerial(0, batch * inChannels, (long)colH * colWAll, bc =>
            {
                int b = bc / inChannels, c = bc % inChannels;
                Im2ColHelper.Im2ColStridedSingleChannelRange(
                    new ReadOnlySpan<float>(inputF, b * inputSliceSize, inputSliceSize),
                    new Span<float>(cols, 0, colH * colWAll), colWAll, b * colW,
                    c, c + 1, height, width, kernelHeight, kernelWidth,
                    strideH, strideW, padH, padW, dilationH, dilationW, outputHeight, outputWidth);
            }, deterministicSafe: true);
            if (transposedProduct)
            {
                PackConvGradOutputTransposed(gradOutputF, packedGrad, batch, outChannels, colW);
                // dW^T[colH, outC] = cols[colH, batch*colW] . G^T[batch*colW, outC] (Sgemm overwrites)
                Simd.SimdGemm.Sgemm(
                    new ReadOnlySpan<float>(cols, 0, colH * colWAll), colWAll, false,
                    new ReadOnlySpan<float>(packedGrad, 0, colWAll * outChannels), outChannels, false,
                    new Span<float>(result, 0, totalLen),
                    colH, colWAll, outChannels);
                for (int oc = 0; oc < outChannels; oc++)
                {
                    int row = destOff + oc * colH;
                    if (accumulate)
                        for (int h = 0; h < colH; h++) destF[row + h] += result[h * outChannels + oc];
                    else
                        for (int h = 0; h < colH; h++) destF[row + h] = result[h * outChannels + oc];
                }
                return;
            }
            PackConvGradOutputByChannel(gradOutputF, packedGrad, batch, outChannels, colW);

            // dW[outC, colH] = G[outC, batch*colW] . cols[colH, batch*colW]^T (Sgemm overwrites, so no clear first)
            Simd.SimdGemm.Sgemm(
                new ReadOnlySpan<float>(packedGrad, 0, outChannels * colWAll), colWAll, false,
                new ReadOnlySpan<float>(cols, 0, colH * colWAll), colWAll, true,
                new Span<float>(result, resultOff, totalLen),
                outChannels, colWAll, colH);
            if (accumulate)
                for (int i = 0; i < totalLen; i++) destF[destOff + i] += result[i];
        }
        finally
        {
            pool.Return(cols);
            pool.Return(packedGrad);
            if (accumulate || transposedProduct) pool.Return(result);
        }
    }

    /// <summary>
    /// Repacks a [batch, outChannels, colW] gradient as G^T, [batch * colW, outChannels]: each image's [outChannels, colW]
    /// block transposed into its rows, in tiles so both sides stay in cache.
    /// </summary>
    private static void PackConvGradOutputTransposed([ReadOnlyOperand] float[] gradOutput, float[] packedT, int batch, int outChannels, int colW)
    {
        const int Tile = 32;
        int pTiles = (colW + Tile - 1) / Tile;
        CpuParallelSettings.ParallelForOrSerial(0, batch * pTiles, (long)batch * outChannels * colW, item =>
        {
            int b = item / pTiles, p0 = (item % pTiles) * Tile, p1 = Math.Min(colW, p0 + Tile);
            int src = b * outChannels * colW, dst = b * colW * outChannels;
            for (int oc0 = 0; oc0 < outChannels; oc0 += Tile)
            {
                int oc1 = Math.Min(outChannels, oc0 + Tile);
                for (int oc = oc0; oc < oc1; oc++)
                {
                    int row = src + oc * colW;
                    for (int p = p0; p < p1; p++) packedT[dst + p * outChannels + oc] = gradOutput[row + p];
                }
            }
        }, deterministicSafe: true);
    }

    /// <summary>
    /// Accumulates into <paramref name="destF"/>; the caller clears it first when not accumulating. With
    /// <paramref name="overwritePointwise"/> (a 1x1, stride-1, unpadded kernel, whose col2im is a plain copy) it
    /// overwrites instead, so the caller need not clear.
    /// </summary>
    private static void Conv2DBackwardInputBatchedFloat(
        float[] destF, int destOff, [ReadOnlyOperand] float[] gradOutputF, [ReadOnlyOperand] float[] kernelF,
        int batch, int inChannels, int height, int width,
        int outChannels, int kernelHeight, int kernelWidth,
        int strideH, int strideW, int padH, int padW, int dilationH, int dilationW,
        int outputHeight, int outputWidth, bool overwritePointwise = false)
    {
        int kHW = kernelHeight * kernelWidth;
        int colH = inChannels * kHW;
        int colW = outputHeight * outputWidth;
        int colWAll = batch * colW;
        int planeSize = height * width;
        var pool = ArrayPool<float>.Shared;
        var cols = pool.Rent(colH * colWAll);
        var packedGrad = pool.Rent(outChannels * colWAll);
        try
        {
            PackConvGradOutputByChannel(gradOutputF, packedGrad, batch, outChannels, colW);

            // cols[colH, batch*colW] = W[outC, colH]^T . G[outC, batch*colW] (Sgemm overwrites, so no clear first)
            Simd.SimdGemm.Sgemm(
                new ReadOnlySpan<float>(kernelF, 0, outChannels * colH), colH, true,
                new ReadOnlySpan<float>(packedGrad, 0, outChannels * colWAll), colWAll, false,
                new Span<float>(cols, 0, colH * colWAll),
                colH, outChannels, colWAll);

            // Each (image, channel) plane is written by exactly one worker.
            CpuParallelSettings.ParallelForOrSerial(0, batch * inChannels, (long)colH * colWAll, bc =>
            {
                int b = bc / inChannels, c = bc % inChannels;
                if (overwritePointwise)
                {
                    Array.Copy(cols, c * colWAll + b * colW, destF, destOff + (b * inChannels + c) * planeSize, planeSize);
                    return;
                }
                Im2ColHelper.Col2ImAccumulateStrided(
                    new ReadOnlySpan<float>(cols, c * kHW * colWAll, kHW * colWAll), colWAll, b * colW,
                    new Span<float>(destF, destOff + (b * inChannels + c) * planeSize, planeSize),
                    1, height, width, kernelHeight, kernelWidth,
                    strideH, strideW, padH, padW, dilationH, dilationW, outputHeight, outputWidth);
            }, deterministicSafe: true);
        }
        finally
        {
            pool.Return(cols);
            pool.Return(packedGrad);
        }
    }

    // A weight gradient of at most 64K elements (colH x outChannels) reduced over a batch of columns: too small an
    // output for one GEMM to keep the workers busy (DCGAN's last transposed conv: 48 x 64 over K = 65536 took 50 ms,
    // oneDNN 9 ms). Chunks of about this many column positions keep each chunk's operands cache-sized.
    private const int ChunkedWeightGradMaxOutput = 1 << 16;
    private const int ChunkedWeightGradPositions = 2048;

    /// <summary>Weight gradients that took the chunked route (tests).</summary>
    internal static long ChunkedWeightGradients;

    private static bool UseChunkedWeightGradient(int batch, int colH, int outChannels, int colW)
        => batch >= 2 && (long)colH * outChannels <= ChunkedWeightGradMaxOutput
           && colW <= ChunkedWeightGradPositions
           && batch * (long)colW >= 4L * ChunkedWeightGradPositions;

    /// <summary>
    /// gradKernelT[colH, outC] = sum over images of im2col(x_b) . g_b^T, as fixed chunks of images: each chunk builds its
    /// own columns and transposed gradient and runs a sequential GEMM into a partial, then the partials are summed in
    /// chunk order. The chunking depends on the shape only, so the result is the same bits at any thread count.
    /// Overwrites <paramref name="gradKernelT"/>[0, colH * outChannels).
    /// </summary>
    private static unsafe void ConvWeightGradientChunked(
        [ReadOnlyOperand] float[] inputF, [ReadOnlyOperand] float[] gradOutputF, float[] gradKernelT,
        int batch, int inChannels, int height, int width, int outChannels,
        int kernelHeight, int kernelWidth, int strideH, int strideW, int padH, int padW, int dilationH, int dilationW,
        int outputHeight, int outputWidth)
    {
        int colH = inChannels * kernelHeight * kernelWidth;
        int colW = outputHeight * outputWidth;
        int outSize = colH * outChannels;
        int perChunk = Math.Max(1, ChunkedWeightGradPositions / colW);
        int chunks = (batch + perChunk - 1) / perChunk;
        int inputSliceSize = inChannels * height * width;
        // The transpose below reads gradOutputF through a raw pointer: prove every image's [outC, colW] block is inside it.
        if ((long)batch * outChannels * colW > gradOutputF.Length || (long)batch * inputSliceSize > inputF.Length
            || (long)outSize > gradKernelT.Length)
            throw new ArgumentException("ConvWeightGradientChunked: an operand is shorter than its geometry.");
        var pool = ArrayPool<float>.Shared;
        float[] partials = pool.Rent(chunks * outSize);
        try
        {
            CpuParallelSettings.ParallelForOrSerial(0, chunks, (long)batch * colW * outSize, j =>
            {
                int b0 = j * perChunk, nb = Math.Min(perChunk, batch - b0), cw = nb * colW;
                float[] cols = pool.Rent(colH * cw);
                float[] gT = pool.Rent(cw * outChannels);
                try
                {
                    int block = outChannels * colW;
                    for (int b = 0; b < nb; b++)
                    {
                        Im2ColHelper.Im2ColStridedSingle(
                            new ReadOnlySpan<float>(inputF, (b0 + b) * inputSliceSize, inputSliceSize),
                            new Span<float>(cols, 0, colH * cw), cw, b * colW,
                            inChannels, height, width, kernelHeight, kernelWidth,
                            strideH, strideW, padH, padW, dilationH, dilationW, outputHeight, outputWidth);
                        // g_b is [outC, colW]; its rows of gT are [colW, outC]. Each image's block is taken as a span, so
                        // its first and last element are bounds-checked against the arrays before any pointer is formed.
                        var source = new ReadOnlySpan<float>(gradOutputF, checked((b0 + b) * block), block);
                        var target = new Span<float>(gT, checked(b * block), block);
#if NET5_0_OR_GREATER
                        fixed (float* src = source, dst = target)
                            Simd.SimdTranspose.TransposeSerial(src, dst, outChannels, colW);
#else
                        for (int oc = 0; oc < outChannels; oc++)
                            for (int n = 0; n < colW; n++)
                                target[n * outChannels + oc] = source[oc * colW + n];
#endif
                    }
                    Simd.SimdGemm.SgemmForAutotune(
                        new ReadOnlySpan<float>(cols, 0, colH * cw),
                        new ReadOnlySpan<float>(gT, 0, cw * outChannels),
                        new Span<float>(partials, j * outSize, outSize),
                        colH, cw, outChannels, Simd.SgemmExecutionMode.Sequential);
                }
                finally
                {
                    pool.Return(cols);
                    pool.Return(gT);
                }
            }, deterministicSafe: true);

            // Chunk order per element: disjoint element ranges, each summed j = 0..chunks-1.
            const int Span = 4096;
            CpuParallelSettings.ParallelForOrSerial(0, (outSize + Span - 1) / Span, (long)outSize * chunks, s =>
            {
                int start = s * Span, count = Math.Min(Span, outSize - start);
                var dst = new Span<float>(gradKernelT, start, count);
                new ReadOnlySpan<float>(partials, start, count).CopyTo(dst);
                for (int j = 1; j < chunks; j++)
                {
                    var src = new ReadOnlySpan<float>(partials, j * outSize + start, count);
                    for (int i = 0; i < count; i++) dst[i] += src[i];
                }
            }, deterministicSafe: true);
        }
        finally
        {
            pool.Return(partials);
        }
        System.Threading.Interlocked.Increment(ref ChunkedWeightGradients);
    }

    // A per-image column block of at most 1 MB (an L2's worth on the targets measured) and a reduction short enough that
    // a sequential GEMM per image beats one batch-wide GEMM, with at least one image per worker.
    private const int PerImageSmallKMaxColH = 256;
    private const long PerImageSmallKMaxColElements = 1L << 18;

    /// <summary>Forwards that took the per-image small-K route (tests).</summary>
    internal static long PerImageSmallKForwards;

    private static bool PerImageSmallKForward(int batch, int colH, int colW)
        => colH <= PerImageSmallKMaxColH
           && (long)colH * colW <= PerImageSmallKMaxColElements
           && batch >= CpuParallelSettings.MaxDegreeOfParallelism;

    /// <summary>
    /// Forward conv as one GEMM over the batch: out[outC, batch*colW] = W[outC, colH] . cols[colH, batch*colW], then
    /// unpacked to [batch, outC, colW]. Overwrites every element of <paramref name="outputF"/>.
    /// </summary>
    private static void Conv2DForwardBatchedFloat(
        [ReadOnlyOperand] float[] inputF, [ReadOnlyOperand] float[] kernelF, float[] outputF,
        int batch, int inChannels, int height, int width,
        int outChannels, int kernelHeight, int kernelWidth,
        int strideH, int strideW, int padH, int padW, int dilationH, int dilationW,
        int outputHeight, int outputWidth)
    {
        int colH = inChannels * kernelHeight * kernelWidth;
        int colW = outputHeight * outputWidth;
        int colWAll = batch * colW;
        int inputSliceSize = inChannels * height * width;
        var pool = ArrayPool<float>.Shared;
        if (PerImageSmallKForward(batch, colH, colW))
        {
            // A short reduction (an RGB stem: 3 channels x 4x4 = 48) over many images: each image's columns fit in L2,
            // so one worker per image builds them and runs its own sequential GEMM straight into the image's output.
            // The whole-batch form wrote and re-read a 25 MB column stack and a 33 MB packed output, and split a K = 48
            // GEMM in two dimensions: 62-107 ms for DCGAN's batch-128 stem, against oneDNN's 13 ms. Each output
            // element is one GEMM's, summed in the same order at any thread count.
            CpuParallelSettings.ParallelForOrSerial(0, batch, (long)batch * outChannels * colH * colW, b =>
            {
                var col = pool.Rent(colH * colW);
                try
                {
                    Im2ColHelper.Im2ColStridedSingleChannelRange(
                        new ReadOnlySpan<float>(inputF, b * inputSliceSize, inputSliceSize),
                        new Span<float>(col, 0, colH * colW), colW, 0,
                        0, inChannels, height, width, kernelHeight, kernelWidth,
                        strideH, strideW, padH, padW, dilationH, dilationW, outputHeight, outputWidth);
                    Simd.SimdGemm.SgemmForAutotune(
                        new ReadOnlySpan<float>(kernelF, 0, outChannels * colH),
                        new ReadOnlySpan<float>(col, 0, colH * colW),
                        new Span<float>(outputF, b * outChannels * colW, outChannels * colW),
                        outChannels, colH, colW, Simd.SgemmExecutionMode.Sequential);
                }
                finally
                {
                    pool.Return(col);
                }
            }, deterministicSafe: true);
            System.Threading.Interlocked.Increment(ref PerImageSmallKForwards);
            return;
        }
        var cols = pool.Rent(colH * colWAll);
        var packedOut = pool.Rent(outChannels * colWAll);
        try
        {
            CpuParallelSettings.ParallelForOrSerial(0, batch * inChannels, (long)colH * colWAll, bc =>
            {
                int b = bc / inChannels, c = bc % inChannels;
                Im2ColHelper.Im2ColStridedSingleChannelRange(
                    new ReadOnlySpan<float>(inputF, b * inputSliceSize, inputSliceSize),
                    new Span<float>(cols, 0, colH * colWAll), colWAll, b * colW,
                    c, c + 1, height, width, kernelHeight, kernelWidth,
                    strideH, strideW, padH, padW, dilationH, dilationW, outputHeight, outputWidth);
            }, deterministicSafe: true);

            Array.Clear(packedOut, 0, outChannels * colWAll);
            if (colH > ConvForwardBatchedSimdGemmMaxK)
                Engines.BlasManaged.BlasManaged.Gemm<float>(
                    new ReadOnlySpan<float>(kernelF, 0, outChannels * colH), colH, false,
                    new ReadOnlySpan<float>(cols, 0, colH * colWAll), colWAll, false,
                    new Span<float>(packedOut, 0, outChannels * colWAll), colWAll,
                    outChannels, colWAll, colH);
            else
            {
                Simd.SimdGemm.Sgemm(
                    new ReadOnlySpan<float>(kernelF, 0, outChannels * colH), colH, false,
                    new ReadOnlySpan<float>(cols, 0, colH * colWAll), colWAll, false,
                    new Span<float>(packedOut, 0, outChannels * colWAll),
                    outChannels, colH, colWAll);
            }

            CpuParallelSettings.ParallelForOrSerial(0, outChannels, (long)outChannels * colWAll, oc =>
            {
                for (int b = 0; b < batch; b++)
                    Array.Copy(packedOut, oc * colWAll + b * colW, outputF, (b * outChannels + oc) * colW, colW);
            }, deterministicSafe: true);
        }
        finally
        {
            pool.Return(cols);
            pool.Return(packedOut);
        }
    }
}