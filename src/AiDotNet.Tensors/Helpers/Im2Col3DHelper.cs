using System;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Builds the row-major receptive-field matrix used by the CPU Conv3D GEMM path.
/// Kept in the tensor engine so every Conv3D consumer shares the same optimized
/// implementation instead of rebuilding seven nested loops in individual layers.
/// </summary>
internal static class CpuIm2Col3DHelper
{
    /// <summary>
    /// Converts NCDHW input into [B*OD*OH*OW, C*KD*KH*KW] rows. The destination
    /// is cleared first so padded positions remain numeric zero.
    /// </summary>
    internal static void BuildColumns<T>(
        [ReadOnlyOperand] T[] input,
        T[] columns,
        int batch,
        int channels,
        int depth,
        int height,
        int width,
        int kernelDepth,
        int kernelHeight,
        int kernelWidth,
        int outputDepth,
        int outputHeight,
        int outputWidth,
        int strideDepth,
        int strideHeight,
        int strideWidth,
        int padDepth,
        int padHeight,
        int padWidth,
        int dilationDepth,
        int dilationHeight,
        int dilationWidth)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (columns is null) throw new ArgumentNullException(nameof(columns));

        int columnsPerRow = checked(channels * kernelDepth * kernelHeight * kernelWidth);
        int rowsPerDepth = checked(outputHeight * outputWidth);
        int rowsPerBatch = checked(outputDepth * rowsPerDepth);
        int expectedColumns = checked(batch * rowsPerBatch * columnsPerRow);
        if (columns.Length < expectedColumns)
            throw new ArgumentException(
                $"Im2Col3D destination is too short: expected at least {expectedColumns}, got {columns.Length}.",
                nameof(columns));

        BuildColumnsRange(
            input, columns, 0, batch * rowsPerBatch,
            batch, channels, depth, height, width,
            kernelDepth, kernelHeight, kernelWidth,
            outputDepth, outputHeight, outputWidth,
            strideDepth, strideHeight, strideWidth,
            padDepth, padHeight, padWidth,
            dilationDepth, dilationHeight, dilationWidth);
    }

    /// <summary>
    /// Builds a contiguous row range of the im2col matrix. This is the bounded-workspace primitive
    /// used by Conv3D: paper-scale volumes can be tiled through GEMM without allocating the full
    /// [B*OD*OH*OW, C*KD*KH*KW] matrix at once.
    /// </summary>
    internal static void BuildColumnsRange<T>(
        [ReadOnlyOperand] T[] input,
        T[] columns,
        int rowStart,
        int rowCount,
        int batch,
        int channels,
        int depth,
        int height,
        int width,
        int kernelDepth,
        int kernelHeight,
        int kernelWidth,
        int outputDepth,
        int outputHeight,
        int outputWidth,
        int strideDepth,
        int strideHeight,
        int strideWidth,
        int padDepth,
        int padHeight,
        int padWidth,
        int dilationDepth,
        int dilationHeight,
        int dilationWidth)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (columns is null) throw new ArgumentNullException(nameof(columns));

        int columnsPerRow = checked(channels * kernelDepth * kernelHeight * kernelWidth);
        int rowsPerDepth = checked(outputHeight * outputWidth);
        int rowsPerBatch = checked(outputDepth * rowsPerDepth);
        int totalRows = checked(batch * rowsPerBatch);
        if (rowStart < 0 || rowCount < 0 || rowStart > totalRows - rowCount)
            throw new ArgumentOutOfRangeException(nameof(rowStart),
                $"Im2Col3D row range [{rowStart}, {rowStart + (long)rowCount}) exceeds {totalRows} rows.");

        int expectedColumns = checked(rowCount * columnsPerRow);
        if (columns.Length < expectedColumns)
            throw new ArgumentException(
                $"Im2Col3D destination is too short: expected at least {expectedColumns}, got {columns.Length}.",
                nameof(columns));

        if (rowCount > 0)
        {
            int maxBatch = (rowStart + rowCount - 1) / rowsPerBatch + 1;
            long expectedInput = checked((long)maxBatch * channels * depth * height * width);
            if (input.Length < expectedInput)
                throw new ArgumentException(
                    $"Im2Col3D source is too short: expected at least {expectedInput}, got {input.Length}.",
                    nameof(input));
        }

        if (typeof(T) == typeof(float))
        {
            BuildColumnsRangeFloat(
                (float[])(object)input, (float[])(object)columns, rowStart, rowCount,
                channels, depth, height, width,
                kernelDepth, kernelHeight, kernelWidth,
                outputWidth, rowsPerDepth, rowsPerBatch, columnsPerRow,
                strideDepth, strideHeight, strideWidth,
                padDepth, padHeight, padWidth,
                dilationDepth, dilationHeight, dilationWidth,
                expectedColumns);
            return;
        }

        if (typeof(T) == typeof(double))
        {
            BuildColumnsRangeDouble(
                (double[])(object)input, (double[])(object)columns, rowStart, rowCount,
                channels, depth, height, width,
                kernelDepth, kernelHeight, kernelWidth,
                outputWidth, rowsPerDepth, rowsPerBatch, columnsPerRow,
                strideDepth, strideHeight, strideWidth,
                padDepth, padHeight, padWidth,
                dilationDepth, dilationHeight, dilationWidth,
                expectedColumns);
            return;
        }

        Array.Clear(columns, 0, expectedColumns);

        // Each worker owns a complete destination row, so writes are disjoint. Global row decoding
        // preserves the exact NCDHW traversal order used by the full-matrix implementation.
        CpuParallelSettings.ParallelForOrSerial(0, rowCount, expectedColumns, localRow =>
        {
            int globalRow = rowStart + localRow;
            int b = globalRow / rowsPerBatch;
            int rowWithinBatch = globalRow - b * rowsPerBatch;
            int od = rowWithinBatch / rowsPerDepth;
            int rowWithinDepth = rowWithinBatch - od * rowsPerDepth;
            int oh = rowWithinDepth / outputWidth;
            int ow = rowWithinDepth - oh * outputWidth;
            int sourceDepthOrigin = od * strideDepth - padDepth;
            int sourceHeightOrigin = oh * strideHeight - padHeight;
            int sourceWidthOrigin = ow * strideWidth - padWidth;
            int batchInputBase = b * channels * depth * height * width;
            int destinationRowBase = localRow * columnsPerRow;

            for (int channel = 0; channel < channels; channel++)
            {
                int channelInputBase = batchInputBase + channel * depth * height * width;
                int channelColumnBase = destinationRowBase
                    + channel * kernelDepth * kernelHeight * kernelWidth;

                for (int kd = 0; kd < kernelDepth; kd++)
                {
                    int sourceDepth = sourceDepthOrigin + kd * dilationDepth;
                    if ((uint)sourceDepth >= (uint)depth) continue;
                    int depthInputBase = channelInputBase + sourceDepth * height * width;
                    int depthColumnBase = channelColumnBase + kd * kernelHeight * kernelWidth;

                    for (int kh = 0; kh < kernelHeight; kh++)
                    {
                        int sourceHeight = sourceHeightOrigin + kh * dilationHeight;
                        if ((uint)sourceHeight >= (uint)height) continue;
                        int sourceRowBase = depthInputBase + sourceHeight * width;
                        int destinationKernelRow = depthColumnBase + kh * kernelWidth;

                        // The overwhelmingly common dilation-W=1 case is a contiguous row slice.
                        // Copy it in bulk, clipping only the padded edges.
                        if (dilationWidth == 1)
                        {
                            int firstKernelWidth = Math.Max(0, -sourceWidthOrigin);
                            int endKernelWidth = Math.Min(kernelWidth, width - sourceWidthOrigin);
                            int copyLength = endKernelWidth - firstKernelWidth;
                            if (copyLength > 0)
                            {
                                Array.Copy(
                                    input,
                                    sourceRowBase + sourceWidthOrigin + firstKernelWidth,
                                    columns,
                                    destinationKernelRow + firstKernelWidth,
                                    copyLength);
                            }
                            continue;
                        }

                        for (int kw = 0; kw < kernelWidth; kw++)
                        {
                            int sourceWidth = sourceWidthOrigin + kw * dilationWidth;
                            if ((uint)sourceWidth < (uint)width)
                                columns[destinationKernelRow + kw] = input[sourceRowBase + sourceWidth];
                        }
                    }
                }
            }
        });
    }

    private static unsafe void BuildColumnsRangeFloat(
        [ReadOnlyOperand] float[] input,
        float[] columns,
        int rowStart,
        int rowCount,
        int channels,
        int depth,
        int height,
        int width,
        int kernelDepth,
        int kernelHeight,
        int kernelWidth,
        int outputWidth,
        int rowsPerDepth,
        int rowsPerBatch,
        int columnsPerRow,
        int strideDepth,
        int strideHeight,
        int strideWidth,
        int padDepth,
        int padHeight,
        int padWidth,
        int dilationDepth,
        int dilationHeight,
        int dilationWidth,
        int expectedColumns)
    {
        if (rowCount == 0) return;

        int inputPlane = height * width;
        int inputSpatial = depth * inputPlane;
        int batchInputStride = channels * inputSpatial;
        int kernelPlane = kernelHeight * kernelWidth;
        int kernelVolume = kernelDepth * kernelPlane;
        int maxInteriorWidthOrigin = width - kernelWidth;
        bool isKW3D1 = kernelWidth == 3 && dilationWidth == 1;
        bool isD1 = dilationWidth == 1;

        int numChunks = Math.Min(rowCount, Math.Max(1, Environment.ProcessorCount * 4));
        int chunkSize = (rowCount + numChunks - 1) / numChunks;

        CpuParallelSettings.ParallelForOrSerial(0, numChunks, expectedColumns, chunkIdx =>
        {
            int chunkStart = chunkIdx * chunkSize;
            int chunkEnd = Math.Min(rowCount, chunkStart + chunkSize);
            if (chunkStart >= chunkEnd) return;

            fixed (float* pInput = input)
            fixed (float* pCols = columns)
            {
                for (int localRow = chunkStart; localRow < chunkEnd; localRow++)
                {
                    int globalRow = rowStart + localRow;
                    int b = globalRow / rowsPerBatch;
                    int rowWithinBatch = globalRow - b * rowsPerBatch;
                    int od = rowWithinBatch / rowsPerDepth;
                    int rowWithinDepth = rowWithinBatch - od * rowsPerDepth;
                    int oh = rowWithinDepth / outputWidth;
                    int ow = rowWithinDepth - oh * outputWidth;

                    int sourceDepthOrigin = od * strideDepth - padDepth;
                    int sourceHeightOrigin = oh * strideHeight - padHeight;
                    int sourceWidthOrigin = ow * strideWidth - padWidth;
                    float* pBatchIn = pInput + b * batchInputStride;
                    float* pRowOut = pCols + localRow * columnsPerRow;

                    bool interiorW = isD1 && width >= kernelWidth && (uint)sourceWidthOrigin <= (uint)maxInteriorWidthOrigin;

                    for (int channel = 0; channel < channels; channel++)
                    {
                        float* pChanIn = pBatchIn + channel * inputSpatial;
                        float* pChanOut = pRowOut + channel * kernelVolume;

                        for (int kd = 0; kd < kernelDepth; kd++)
                        {
                            int sourceDepth = sourceDepthOrigin + kd * dilationDepth;
                            float* pDepthOut = pChanOut + kd * kernelPlane;
                            if ((uint)sourceDepth >= (uint)depth)
                            {
                                for (int z = 0; z < kernelPlane; z++) pDepthOut[z] = 0f;
                                continue;
                            }

                            float* pDepthIn = pChanIn + sourceDepth * inputPlane;

                            for (int kh = 0; kh < kernelHeight; kh++)
                            {
                                int sourceHeight = sourceHeightOrigin + kh * dilationHeight;
                                float* dst = pDepthOut + kh * kernelWidth;
                                if ((uint)sourceHeight >= (uint)height)
                                {
                                    for (int z = 0; z < kernelWidth; z++) dst[z] = 0f;
                                    continue;
                                }

                                float* pSrcRow = pDepthIn + sourceHeight * width;

                                if (interiorW)
                                {
                                    float* src = pSrcRow + sourceWidthOrigin;
                                    if (isKW3D1)
                                    {
                                        dst[0] = src[0];
                                        dst[1] = src[1];
                                        dst[2] = src[2];
                                    }
                                    else
                                    {
                                        for (int kw = 0; kw < kernelWidth; kw++)
                                            dst[kw] = src[kw];
                                    }
                                }
                                else if (isD1)
                                {
                                    int firstKW = sourceWidthOrigin < 0 ? -sourceWidthOrigin : 0;
                                    if (firstKW > kernelWidth) firstKW = kernelWidth;
                                    int endKW = width - sourceWidthOrigin;
                                    if (endKW > kernelWidth) endKW = kernelWidth;
                                    if (endKW < firstKW) endKW = firstKW;

                                    for (int kw = 0; kw < firstKW; kw++) dst[kw] = 0f;
                                    float* src = pSrcRow + sourceWidthOrigin;
                                    for (int kw = firstKW; kw < endKW; kw++) dst[kw] = src[kw];
                                    for (int kw = endKW; kw < kernelWidth; kw++) dst[kw] = 0f;
                                }
                                else
                                {
                                    for (int kw = 0; kw < kernelWidth; kw++)
                                    {
                                        int sourceWidth = sourceWidthOrigin + kw * dilationWidth;
                                        dst[kw] = (uint)sourceWidth < (uint)width ? pSrcRow[sourceWidth] : 0f;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }

    private static unsafe void BuildColumnsRangeDouble(
        [ReadOnlyOperand] double[] input,
        double[] columns,
        int rowStart,
        int rowCount,
        int channels,
        int depth,
        int height,
        int width,
        int kernelDepth,
        int kernelHeight,
        int kernelWidth,
        int outputWidth,
        int rowsPerDepth,
        int rowsPerBatch,
        int columnsPerRow,
        int strideDepth,
        int strideHeight,
        int strideWidth,
        int padDepth,
        int padHeight,
        int padWidth,
        int dilationDepth,
        int dilationHeight,
        int dilationWidth,
        int expectedColumns)
    {
        if (rowCount == 0) return;

        int inputPlane = height * width;
        int inputSpatial = depth * inputPlane;
        int batchInputStride = channels * inputSpatial;
        int kernelPlane = kernelHeight * kernelWidth;
        int kernelVolume = kernelDepth * kernelPlane;
        int maxInteriorWidthOrigin = width - kernelWidth;
        bool isKW3D1 = kernelWidth == 3 && dilationWidth == 1;
        bool isD1 = dilationWidth == 1;

        int numChunks = Math.Min(rowCount, Math.Max(1, Environment.ProcessorCount * 4));
        int chunkSize = (rowCount + numChunks - 1) / numChunks;

        CpuParallelSettings.ParallelForOrSerial(0, numChunks, expectedColumns, chunkIdx =>
        {
            int chunkStart = chunkIdx * chunkSize;
            int chunkEnd = Math.Min(rowCount, chunkStart + chunkSize);
            if (chunkStart >= chunkEnd) return;

            fixed (double* pInput = input)
            fixed (double* pCols = columns)
            {
                for (int localRow = chunkStart; localRow < chunkEnd; localRow++)
                {
                    int globalRow = rowStart + localRow;
                    int b = globalRow / rowsPerBatch;
                    int rowWithinBatch = globalRow - b * rowsPerBatch;
                    int od = rowWithinBatch / rowsPerDepth;
                    int rowWithinDepth = rowWithinBatch - od * rowsPerDepth;
                    int oh = rowWithinDepth / outputWidth;
                    int ow = rowWithinDepth - oh * outputWidth;

                    int sourceDepthOrigin = od * strideDepth - padDepth;
                    int sourceHeightOrigin = oh * strideHeight - padHeight;
                    int sourceWidthOrigin = ow * strideWidth - padWidth;
                    double* pBatchIn = pInput + b * batchInputStride;
                    double* pRowOut = pCols + localRow * columnsPerRow;

                    bool interiorW = isD1 && width >= kernelWidth && (uint)sourceWidthOrigin <= (uint)maxInteriorWidthOrigin;

                    for (int channel = 0; channel < channels; channel++)
                    {
                        double* pChanIn = pBatchIn + channel * inputSpatial;
                        double* pChanOut = pRowOut + channel * kernelVolume;

                        for (int kd = 0; kd < kernelDepth; kd++)
                        {
                            int sourceDepth = sourceDepthOrigin + kd * dilationDepth;
                            double* pDepthOut = pChanOut + kd * kernelPlane;
                            if ((uint)sourceDepth >= (uint)depth)
                            {
                                for (int z = 0; z < kernelPlane; z++) pDepthOut[z] = 0.0;
                                continue;
                            }

                            double* pDepthIn = pChanIn + sourceDepth * inputPlane;

                            for (int kh = 0; kh < kernelHeight; kh++)
                            {
                                int sourceHeight = sourceHeightOrigin + kh * dilationHeight;
                                double* dst = pDepthOut + kh * kernelWidth;
                                if ((uint)sourceHeight >= (uint)height)
                                {
                                    for (int z = 0; z < kernelWidth; z++) dst[z] = 0.0;
                                    continue;
                                }

                                double* pSrcRow = pDepthIn + sourceHeight * width;

                                if (interiorW)
                                {
                                    double* src = pSrcRow + sourceWidthOrigin;
                                    if (isKW3D1)
                                    {
                                        dst[0] = src[0];
                                        dst[1] = src[1];
                                        dst[2] = src[2];
                                    }
                                    else
                                    {
                                        for (int kw = 0; kw < kernelWidth; kw++)
                                            dst[kw] = src[kw];
                                    }
                                }
                                else if (isD1)
                                {
                                    int firstKW = sourceWidthOrigin < 0 ? -sourceWidthOrigin : 0;
                                    if (firstKW > kernelWidth) firstKW = kernelWidth;
                                    int endKW = width - sourceWidthOrigin;
                                    if (endKW > kernelWidth) endKW = kernelWidth;
                                    if (endKW < firstKW) endKW = firstKW;

                                    for (int kw = 0; kw < firstKW; kw++) dst[kw] = 0.0;
                                    double* src = pSrcRow + sourceWidthOrigin;
                                    for (int kw = firstKW; kw < endKW; kw++) dst[kw] = src[kw];
                                    for (int kw = endKW; kw < kernelWidth; kw++) dst[kw] = 0.0;
                                }
                                else
                                {
                                    for (int kw = 0; kw < kernelWidth; kw++)
                                    {
                                        int sourceWidth = sourceWidthOrigin + kw * dilationWidth;
                                        dst[kw] = (uint)sourceWidth < (uint)width ? pSrcRow[sourceWidth] : 0.0;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    }
}
