using System;
using System.Buffers;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    // Target tile size (32 MB) for Conv3D NCDHW im2col workspace so common 3D U-Net volumes
    // run in a single GEMM per batch item with full N-dimension parallelism.
    private const long Conv3DIm2ColTileTargetBytes = 32L * 1024 * 1024;

    /// <summary>
    /// Fast float Conv3D using NCDHW-native [K, tileSpatial] im2col + direct GEMM
    /// (Output[b, OC, spatial] = Kernel[OC, K] * Col[K, spatial]).
    /// Eliminates the NDHWC flatOutput buffer, eliminates the post-GEMM scatter pass,
    /// avoids full-buffer Array.Clear, and parallelizes im2col via PersistentParallelExecutor.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe bool TryConv3DFloatFast(
        Tensor<float> input,
        Tensor<float> kernel,
        int batch,
        int inChannels,
        int depth,
        int height,
        int width,
        int outChannels,
        int kernelDepth,
        int kernelHeight,
        int kernelWidth,
        int outputDepth,
        int outputHeight,
        int outputWidth,
        int strideD,
        int strideH,
        int strideW,
        int padD,
        int padH,
        int padW,
        int dilationD,
        int dilationH,
        int dilationW,
        out Tensor<float> result)
    {
        result = null!;

        long columnsPerRowLong = (long)inChannels * kernelDepth * kernelHeight * kernelWidth;
        long ohOwLong = (long)outputHeight * outputWidth;
        long spatialLong = (long)outputDepth * ohOwLong;
        if (columnsPerRowLong <= 0 || spatialLong <= 0
            || columnsPerRowLong > int.MaxValue || spatialLong > int.MaxValue)
        {
            return false;
        }

        int columnsPerRow = (int)columnsPerRowLong;
        int ohOw = (int)ohOwLong;
        int spatial = (int)spatialLong;

        long bytesPerDepthSlice = checked(columnsPerRowLong * ohOwLong * sizeof(float));
        if (bytesPerDepthSlice > Conv3DIm2ColWorkspaceBytes)
            return false;

        int maxTileDepth = (int)Math.Min(outputDepth,
            Math.Max(1L, Conv3DIm2ColTileTargetBytes / Math.Max(1L, bytesPerDepthSlice)));
        int maxTileSpatial = checked(maxTileDepth * ohOw);
        long colCapacityLong = (long)columnsPerRow * maxTileSpatial;
        if (colCapacityLong > int.MaxValue)
            return false;

        int colCapacity = (int)colCapacityLong;
        float[]? col = null;
        Tensor<float>? allocatedResult = null;

        try
        {
            col = ArrayPool<float>.Shared.Rent(colCapacity);
            var inputData = ReadOnlyKernelArray.Of(input.ReadRealized());
            var kernelData = ReadOnlyKernelArray.Of(kernel.ReadRealized());
            allocatedResult = TensorAllocator.Rent<float>(
                [batch, outChannels, outputDepth, outputHeight, outputWidth]);
            using var outputDataLease = allocatedResult.LeaseArray();
            var outputData = outputDataLease.Array;
            result = allocatedResult;

            int khKw = kernelHeight * kernelWidth;
            int kdKhKw = kernelDepth * khKw;
            int inPlaneSize = height * width;
            int inChannelSize = depth * inPlaneSize;
            int inBatchSize = inChannels * inChannelSize;
            int outBatchSize = outChannels * spatial;
            bool unitStrideW = strideW == 1 && dilationW == 1;

            for (int b = 0; b < batch; b++)
            {
                int batchInputBase = b * inBatchSize;
                int batchOutputBase = b * outBatchSize;

                for (int odStart = 0; odStart < outputDepth; odStart += maxTileDepth)
                {
                    int tileDepth = Math.Min(maxTileDepth, outputDepth - odStart);
                    int tileSpatial = tileDepth * ohOw;
                    int capturedOdStart = odStart;

                    // Parallelize over K rows: each kRow owns a disjoint [tileSpatial] row in col.
                    PersistentParallelExecutor.Instance.Execute(
                        columnsPerRow,
                        (long)columnsPerRow * tileSpatial,
                        kRow =>
                        {
                            int ic = kRow / kdKhKw;
                            int rem = kRow - ic * kdKhKw;
                            int kd = rem / khKw;
                            rem -= kd * khKw;
                            int kh = rem / kernelWidth;
                            int kw = rem - kh * kernelWidth;

                            int channelBase = batchInputBase + ic * inChannelSize;
                            int kdOff = kd * dilationD - padD;
                            int khOff = kh * dilationH - padH;
                            int kwOff = kw * dilationW - padW;

                            fixed (float* pIn = inputData)
                            fixed (float* pCol = col)
                            {
                                float* dstRow = pCol + (long)kRow * tileSpatial;

                                if (unitStrideW)
                                {
                                    int owValidStart = kwOff < 0 ? -kwOff : 0;
                                    int owValidEnd = width - kwOff;
                                    if (owValidEnd > outputWidth) owValidEnd = outputWidth;
                                    int validCount = owValidEnd - owValidStart;
                                    if (validCount < 0) validCount = 0;
                                    int rightPad = outputWidth - owValidEnd;
                                    long validBytes = (long)validCount * sizeof(float);

                                    for (int odLocal = 0; odLocal < tileDepth; odLocal++)
                                    {
                                        int id = (capturedOdStart + odLocal) * strideD + kdOff;
                                        float* dstDepth = dstRow + odLocal * ohOw;
                                        if ((uint)id >= (uint)depth)
                                        {
                                            Unsafe.InitBlockUnaligned(dstDepth, 0, (uint)(ohOw * sizeof(float)));
                                            continue;
                                        }

                                        float* srcDepth = pIn + channelBase + id * inPlaneSize;
                                        for (int oh = 0; oh < outputHeight; oh++)
                                        {
                                            int ih = oh * strideH + khOff;
                                            float* dstH = dstDepth + oh * outputWidth;
                                            if ((uint)ih >= (uint)height)
                                            {
                                                Unsafe.InitBlockUnaligned(dstH, 0, (uint)(outputWidth * sizeof(float)));
                                                continue;
                                            }

                                            if (owValidStart > 0)
                                                Unsafe.InitBlockUnaligned(dstH, 0, (uint)(owValidStart * sizeof(float)));
                                            if (validCount > 0)
                                            {
                                                float* srcH = srcDepth + ih * width + kwOff + owValidStart;
                                                Buffer.MemoryCopy(srcH, dstH + owValidStart, validBytes, validBytes);
                                            }
                                            if (rightPad > 0)
                                                Unsafe.InitBlockUnaligned(dstH + owValidEnd, 0, (uint)(rightPad * sizeof(float)));
                                        }
                                    }
                                }
                                else
                                {
                                    for (int odLocal = 0; odLocal < tileDepth; odLocal++)
                                    {
                                        int id = (capturedOdStart + odLocal) * strideD + kdOff;
                                        float* dstDepth = dstRow + odLocal * ohOw;
                                        if ((uint)id >= (uint)depth)
                                        {
                                            Unsafe.InitBlockUnaligned(dstDepth, 0, (uint)(ohOw * sizeof(float)));
                                            continue;
                                        }

                                        float* srcDepth = pIn + channelBase + id * inPlaneSize;
                                        for (int oh = 0; oh < outputHeight; oh++)
                                        {
                                            int ih = oh * strideH + khOff;
                                            float* dstH = dstDepth + oh * outputWidth;
                                            if ((uint)ih >= (uint)height)
                                            {
                                                Unsafe.InitBlockUnaligned(dstH, 0, (uint)(outputWidth * sizeof(float)));
                                                continue;
                                            }

                                            float* srcH = srcDepth + ih * width;
                                            for (int ow = 0; ow < outputWidth; ow++)
                                            {
                                                int iw = ow * strideW + kwOff;
                                                dstH[ow] = (uint)iw < (uint)width ? srcH[iw] : 0f;
                                            }
                                        }
                                    }
                                }
                            }
                        });

                    // Direct GEMM into NCDHW output: [OC, K] * [K, tileSpatial] -> [OC, tileSpatial] with ldc = spatial.
#if NET5_0_OR_GREATER
                    if (BlasManaged.GotoGemmFp32.IsAvailable
                        && (long)outChannels * tileSpatial * columnsPerRow >= BlasManaged.GotoGemmFp32.ParallelMinWork)
                    {
                        var (gmc, gnc, gkc) = BlasManaged.GotoGemmFp32.ChooseParallelBlocks(outChannels, tileSpatial);
                        // Ensure enough (ic, jc) tiles to saturate all CPU workers when M (outChannels) is thin.
                        const int MinTileSpatialForNcTune = 128;
                        const int NcPanelAlign = 16;
                        const int MinTunedNc = 64;
                        int maxWorkers = Math.Max(1, PersistentParallelExecutor.Instance.MaxParticipants);
                        int numIc = (outChannels + gmc - 1) / gmc;
                        if (numIc * ((tileSpatial + gnc - 1) / gnc) < maxWorkers && tileSpatial >= MinTileSpatialForNcTune)
                        {
                            int targetJc = Math.Max(1, (maxWorkers + numIc - 1) / numIc);
                            int tunedNc = ((tileSpatial / targetJc) / NcPanelAlign) * NcPanelAlign;
                            if (tunedNc < MinTunedNc) tunedNc = MinTunedNc;
                            if (tunedNc < gnc) gnc = tunedNc;
                        }
                        fixed (float* pKernel = kernelData)
                        fixed (float* pCol = col)
                        fixed (float* pOut = outputData)
                        {
                            BlasManaged.GotoGemmFp32.RunParallel(
                                pKernel, columnsPerRow,
                                pCol, tileSpatial,
                                pOut + batchOutputBase + odStart * ohOw, spatial,
                                outChannels, tileSpatial, columnsPerRow,
                                gmc, gnc, gkc);
                        }
                    }
                    else
#endif
                    {
                        BlasProvider.GemmEx(
                            outChannels, tileSpatial, columnsPerRow,
                            kernelData, 0, columnsPerRow, false,
                            col, 0, tileSpatial, false,
                            outputData, batchOutputBase + odStart * ohOw, spatial);
                    }
                }
            }

            return true;
        }
        catch
        {
            allocatedResult?.Dispose();
            result = null!;
            throw;
        }
        finally
        {
            if (col is not null)
                ArrayPool<float>.Shared.Return(col);
        }
    }

    /// <summary>
    /// Fast AVX2 + PersistentParallelExecutor float MaxPool3D.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void MaxPool3DFloatFast(
        [ReadOnlyOperand] float[] inputData,
        float[] outputData,
        int batch,
        int channels,
        int depth,
        int height,
        int width,
        int outputDepth,
        int outputHeight,
        int outputWidth,
        int poolD,
        int poolH,
        int poolW,
        int strideD,
        int strideH,
        int strideW,
        int padD,
        int padH,
        int padW)
    {
        int bcTotal = batch * channels;
        int totalSlices = bcTotal * outputDepth;
        int inPlane = height * width;
        int inChanStride = depth * inPlane;
        int outPlane = outputHeight * outputWidth;
        int outChanStride = outputDepth * outPlane;

        if (poolD == 2 && poolH == 2 && poolW == 2
            && strideD == 2 && strideH == 2 && strideW == 2
            && padD == 0 && padH == 0 && padW == 0)
        {
            PersistentParallelExecutor.Instance.Execute(
                totalSlices,
                (long)totalSlices * outPlane * 8,
                sliceIdx =>
                {
                    int bc = sliceIdx / outputDepth;
                    int od = sliceIdx - bc * outputDepth;
                    int id0 = od << 1;

                    fixed (float* pIn = inputData)
                    fixed (float* pOut = outputData)
                    {
                        float* inD0 = pIn + (long)bc * inChanStride + (long)id0 * inPlane;
                        float* inD1 = inD0 + inPlane;
                        float* outD = pOut + (long)bc * outChanStride + (long)od * outPlane;

                        for (int oh = 0; oh < outputHeight; oh++)
                        {
                            int ih0 = oh << 1;
                            float* r00 = inD0 + ih0 * width;
                            float* r01 = r00 + width;
                            float* r10 = inD1 + ih0 * width;
                            float* r11 = r10 + width;
                            float* dst = outD + oh * outputWidth;

                            int ow = 0;
#if NET5_0_OR_GREATER
                            if (Avx2.IsSupported)
                            {
                                int simdEnd = outputWidth - 7;
                                for (; ow < simdEnd; ow += 8)
                                {
                                    int iw = ow << 1;
                                    var m0 = Avx.Max(
                                        Avx.Max(Avx.LoadVector256(r00 + iw), Avx.LoadVector256(r01 + iw)),
                                        Avx.Max(Avx.LoadVector256(r10 + iw), Avx.LoadVector256(r11 + iw)));
                                    var m1 = Avx.Max(
                                        Avx.Max(Avx.LoadVector256(r00 + iw + 8), Avx.LoadVector256(r01 + iw + 8)),
                                        Avx.Max(Avx.LoadVector256(r10 + iw + 8), Avx.LoadVector256(r11 + iw + 8)));

                                    var even = Avx.Shuffle(m0, m1, 0b10_00_10_00);
                                    var odd = Avx.Shuffle(m0, m1, 0b11_01_11_01);
                                    var pairMax = Avx.Max(even, odd);
                                    var ordered = Avx2.Permute4x64(pairMax.AsDouble(), 0b11_01_10_00).AsSingle();
                                    Avx.Store(dst + ow, ordered);
                                }
                            }
#endif
                            for (; ow < outputWidth; ow++)
                            {
                                int iw = ow << 1;
                                float a = r00[iw];
                                float b = r00[iw + 1];
                                float c = r01[iw];
                                float d = r01[iw + 1];
                                float e = r10[iw];
                                float f = r10[iw + 1];
                                float g = r11[iw];
                                float h = r11[iw + 1];
                                float m0 = b > a ? b : a;
                                float m1 = d > c ? d : c;
                                float m2 = f > e ? f : e;
                                float m3 = h > g ? h : g;
                                float m01 = m1 > m0 ? m1 : m0;
                                float m23 = m3 > m2 ? m3 : m2;
                                dst[ow] = m23 > m01 ? m23 : m01;
                            }
                        }
                    }
                });
            return;
        }

        // General float MaxPool3D (no numOps overhead, parallel over batch*channels*outputDepth)
        PersistentParallelExecutor.Instance.Execute(
            totalSlices,
            (long)totalSlices * outPlane * poolD * poolH * poolW,
            sliceIdx =>
            {
                int bc = sliceIdx / outputDepth;
                int od = sliceIdx - bc * outputDepth;
                int dStart = Math.Max(0, od * strideD - padD);
                int dEnd = Math.Min(depth, od * strideD - padD + poolD);

                fixed (float* pIn = inputData)
                fixed (float* pOut = outputData)
                {
                    float* inChan = pIn + (long)bc * inChanStride;
                    float* outD = pOut + (long)bc * outChanStride + (long)od * outPlane;

                    for (int oh = 0; oh < outputHeight; oh++)
                    {
                        int hStart = Math.Max(0, oh * strideH - padH);
                        int hEnd = Math.Min(height, oh * strideH - padH + poolH);
                        float* dst = outD + oh * outputWidth;

                        for (int ow = 0; ow < outputWidth; ow++)
                        {
                            int wStart = Math.Max(0, ow * strideW - padW);
                            int wEnd = Math.Min(width, ow * strideW - padW + poolW);

                            float maxVal = float.NegativeInfinity;
                            bool found = false;
                            for (int id = dStart; id < dEnd; id++)
                            {
                                float* inD = inChan + id * inPlane;
                                for (int ih = hStart; ih < hEnd; ih++)
                                {
                                    float* inH = inD + ih * width;
                                    for (int iw = wStart; iw < wEnd; iw++)
                                    {
                                        float v = inH[iw];
                                        if (!found || v > maxVal)
                                        {
                                            maxVal = v;
                                            found = true;
                                        }
                                    }
                                }
                            }
                            dst[ow] = found ? maxVal : 0f;
                        }
                    }
                }
            });
    }

    /// <summary>
    /// Fast AVX2 + PersistentParallelExecutor float AvgPool3D.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void AvgPool3DFloatFast(
        [ReadOnlyOperand] float[] inputData,
        float[] outputData,
        int batch,
        int channels,
        int depth,
        int height,
        int width,
        int outputDepth,
        int outputHeight,
        int outputWidth,
        int poolD,
        int poolH,
        int poolW,
        int strideD,
        int strideH,
        int strideW,
        int padD,
        int padH,
        int padW)
    {
        int bcTotal = batch * channels;
        int totalSlices = bcTotal * outputDepth;
        int inPlane = height * width;
        int inChanStride = depth * inPlane;
        int outPlane = outputHeight * outputWidth;
        int outChanStride = outputDepth * outPlane;

        if (poolD == 2 && poolH == 2 && poolW == 2
            && strideD == 2 && strideH == 2 && strideW == 2
            && padD == 0 && padH == 0 && padW == 0)
        {
            PersistentParallelExecutor.Instance.Execute(
                totalSlices,
                (long)totalSlices * outPlane * 8,
                sliceIdx =>
                {
                    int bc = sliceIdx / outputDepth;
                    int od = sliceIdx - bc * outputDepth;
                    int id0 = od << 1;

                    fixed (float* pIn = inputData)
                    fixed (float* pOut = outputData)
                    {
                        float* inD0 = pIn + (long)bc * inChanStride + (long)id0 * inPlane;
                        float* inD1 = inD0 + inPlane;
                        float* outD = pOut + (long)bc * outChanStride + (long)od * outPlane;

#if NET5_0_OR_GREATER
                        var scaleVec = Vector256.Create(0.125f);
#endif
                        for (int oh = 0; oh < outputHeight; oh++)
                        {
                            int ih0 = oh << 1;
                            float* r00 = inD0 + ih0 * width;
                            float* r01 = r00 + width;
                            float* r10 = inD1 + ih0 * width;
                            float* r11 = r10 + width;
                            float* dst = outD + oh * outputWidth;

                            int ow = 0;
#if NET5_0_OR_GREATER
                            if (Avx2.IsSupported)
                            {
                                int simdEnd = outputWidth - 7;
                                for (; ow < simdEnd; ow += 8)
                                {
                                    int iw = ow << 1;
                                    var s0 = Avx.Add(
                                        Avx.Add(Avx.LoadVector256(r00 + iw), Avx.LoadVector256(r01 + iw)),
                                        Avx.Add(Avx.LoadVector256(r10 + iw), Avx.LoadVector256(r11 + iw)));
                                    var s1 = Avx.Add(
                                        Avx.Add(Avx.LoadVector256(r00 + iw + 8), Avx.LoadVector256(r01 + iw + 8)),
                                        Avx.Add(Avx.LoadVector256(r10 + iw + 8), Avx.LoadVector256(r11 + iw + 8)));

                                    var even = Avx.Shuffle(s0, s1, 0b10_00_10_00);
                                    var odd = Avx.Shuffle(s0, s1, 0b11_01_11_01);
                                    var pairAvg = Avx.Multiply(Avx.Add(even, odd), scaleVec);
                                    var ordered = Avx2.Permute4x64(pairAvg.AsDouble(), 0b11_01_10_00).AsSingle();
                                    Avx.Store(dst + ow, ordered);
                                }
                            }
#endif
                            for (; ow < outputWidth; ow++)
                            {
                                int iw = ow << 1;
                                float sum = (r00[iw] + r00[iw + 1]) + (r01[iw] + r01[iw + 1])
                                          + (r10[iw] + r10[iw + 1]) + (r11[iw] + r11[iw + 1]);
                                dst[ow] = sum * 0.125f;
                            }
                        }
                    }
                });
            return;
        }

        // General float AvgPool3D (no numOps overhead, parallel over batch*channels*outputDepth)
        PersistentParallelExecutor.Instance.Execute(
            totalSlices,
            (long)totalSlices * outPlane * poolD * poolH * poolW,
            sliceIdx =>
            {
                int bc = sliceIdx / outputDepth;
                int od = sliceIdx - bc * outputDepth;
                int dStart = Math.Max(0, od * strideD - padD);
                int dEnd = Math.Min(depth, od * strideD - padD + poolD);

                fixed (float* pIn = inputData)
                fixed (float* pOut = outputData)
                {
                    float* inChan = pIn + (long)bc * inChanStride;
                    float* outD = pOut + (long)bc * outChanStride + (long)od * outPlane;

                    for (int oh = 0; oh < outputHeight; oh++)
                    {
                        int hStart = Math.Max(0, oh * strideH - padH);
                        int hEnd = Math.Min(height, oh * strideH - padH + poolH);
                        float* dst = outD + oh * outputWidth;

                        for (int ow = 0; ow < outputWidth; ow++)
                        {
                            int wStart = Math.Max(0, ow * strideW - padW);
                            int wEnd = Math.Min(width, ow * strideW - padW + poolW);

                            float sum = 0f;
                            int count = (dEnd - dStart) * (hEnd - hStart) * (wEnd - wStart);
                            if (count > 0)
                            {
                                for (int id = dStart; id < dEnd; id++)
                                {
                                    float* inD = inChan + id * inPlane;
                                    for (int ih = hStart; ih < hEnd; ih++)
                                    {
                                        float* inH = inD + ih * width;
                                        for (int iw = wStart; iw < wEnd; iw++)
                                            sum += inH[iw];
                                    }
                                }
                                dst[ow] = sum / count;
                            }
                            else
                            {
                                dst[ow] = 0f;
                            }
                        }
                    }
                }
            });
    }
}
