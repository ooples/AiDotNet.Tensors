using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    private const int ReductionFastParallelMinElements = 65536;
    private const int ReductionFastChunkMinElements = 32768;
    private const int ReductionFastRowParallelMinWork = 32768;
    private const int LogSumExpFastRowParallelMinWork = 16384;
    private const int CumSumParallelMinElements = 32768;

    internal static unsafe void ArgMaxFloatFast([ReadOnlyOperand] float[] src, int srcOff, int[] dst, int outerSize, int axisSize, int innerSize)
    {
        if (outerSize == 0 || axisSize == 0 || innerSize == 0)
            return;

        fixed (float* srcBase = src)
        fixed (int* dstBase = dst)
        {
            float* pSrc = srcBase + srcOff;
            int* pDst = dstBase;

            if (innerSize == 1)
            {
                if (outerSize == 1)
                {
                    if (axisSize >= ReductionFastParallelMinElements)
                    {
                        int workers = Math.Min(Environment.ProcessorCount, Math.Max(1, axisSize / ReductionFastChunkMinElements));
                        if (workers > 1)
                        {
                            float* partialMax = stackalloc float[workers];
                            int* partialIdx = stackalloc int[workers];
                            nint srcAddr = (nint)pSrc;
                            nint pMaxAddr = (nint)partialMax;
                            nint pIdxAddr = (nint)partialIdx;
                            int chunkSize = (axisSize + workers - 1) / workers;
                            // Align chunkSize to 32 for clean AVX2 boundaries
                            chunkSize = (chunkSize + 31) & ~31;

                            PersistentParallelExecutor.Instance.Execute(workers, w =>
                            {
                                int start = w * chunkSize;
                                if (start >= axisSize)
                                {
                                    ((float*)pMaxAddr)[w] = float.NegativeInfinity;
                                    ((int*)pIdxAddr)[w] = -1;
                                    return;
                                }
                                int len = Math.Min(chunkSize, axisSize - start);
                                int localIdx = ArgMaxRowFloat((float*)srcAddr + start, len, out float localMax);
                                ((float*)pMaxAddr)[w] = localMax;
                                ((int*)pIdxAddr)[w] = start + localIdx;
                            });

                            float bestVal = partialMax[0];
                            int bestIdx = partialIdx[0];
                            if (float.IsNaN(bestVal))
                            {
                                pDst[0] = bestIdx;
                                return;
                            }
                            for (int w = 1; w < workers; w++)
                            {
                                if (partialIdx[w] < 0) continue;
                                float v = partialMax[w];
                                if (float.IsNaN(v))
                                {
                                    // A later chunk started with NaN, masking subsequent finite values in that chunk;
                                    // fall back to single-pass scan to preserve exact scalar ArgMax semantics.
                                    pDst[0] = ArgMaxRowFloat(pSrc, axisSize, out _);
                                    return;
                                }
                                if (v > bestVal)
                                {
                                    bestVal = v;
                                    bestIdx = partialIdx[w];
                                }
                            }
                            pDst[0] = bestIdx;
                            return;
                        }
                    }

                    pDst[0] = ArgMaxRowFloat(pSrc, axisSize, out _);
                    return;
                }

                // outerSize >= 2, innerSize == 1
                long totalWork = (long)outerSize * axisSize;
                if (totalWork >= ReductionFastRowParallelMinWork)
                {
                    int workers = Math.Min(Environment.ProcessorCount, outerSize);
                    nint srcAddr = (nint)pSrc;
                    nint dstAddr = (nint)pDst;
                    PersistentParallelExecutor.Instance.Execute(workers, w =>
                    {
                        int rStart = (int)((long)w * outerSize / workers);
                        int rEnd = (int)((long)(w + 1) * outerSize / workers);
                        float* s = (float*)srcAddr;
                        int* d = (int*)dstAddr;
                        for (int r = rStart; r < rEnd; r++)
                        {
                            d[r] = ArgMaxRowFloat(s + (long)r * axisSize, axisSize, out _);
                        }
                    });
                }
                else
                {
                    for (int r = 0; r < outerSize; r++)
                    {
                        pDst[r] = ArgMaxRowFloat(pSrc + (long)r * axisSize, axisSize, out _);
                    }
                }
                return;
            }

            // innerSize > 1: reduce along axisSize with stride innerSize.
            // Tile columns in groups of 32 (4x Vector256<float>) for contiguous SIMD loads.
            long totalCols = (long)outerSize * innerSize;
            long work = totalCols * axisSize;
            if (work >= ReductionFastRowParallelMinWork && innerSize >= 32)
            {
                int colTilesPerOuter = (innerSize + 31) >> 5;
                int totalTiles = outerSize * colTilesPerOuter;
                int workers = Math.Min(Environment.ProcessorCount, totalTiles);
                nint srcAddr = (nint)pSrc;
                nint dstAddr = (nint)pDst;

                PersistentParallelExecutor.Instance.Execute(workers, w =>
                {
                    int tStart = (int)((long)w * totalTiles / workers);
                    int tEnd = (int)((long)(w + 1) * totalTiles / workers);
                    float* s = (float*)srcAddr;
                    int* d = (int*)dstAddr;

                    for (int t = tStart; t < tEnd; t++)
                    {
                        int o = t / colTilesPerOuter;
                        int c = (t % colTilesPerOuter) << 5;
                        int cLen = Math.Min(32, innerSize - c);
                        float* baseRow = s + (long)o * axisSize * innerSize + c;
                        int* dstTile = d + (long)o * innerSize + c;
                        ArgMaxColTileFloat(baseRow, dstTile, axisSize, innerSize, cLen);
                    }
                });
                return;
            }

            for (int o = 0; o < outerSize; o++)
            {
                float* outerBase = pSrc + (long)o * axisSize * innerSize;
                int* dstBaseRow = pDst + (long)o * innerSize;
                for (int c = 0; c < innerSize; c += 32)
                {
                    int cLen = Math.Min(32, innerSize - c);
                    ArgMaxColTileFloat(outerBase + c, dstBaseRow + c, axisSize, innerSize, cLen);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe int ArgMaxRowFloat([ReadOnlyOperand] float* row, int len, out float bestVal)
    {
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && len >= 32)
        {
            var vMax0 = Avx.LoadVector256(row);
            var vMax1 = Avx.LoadVector256(row + 8);
            var vMax2 = Avx.LoadVector256(row + 16);
            var vMax3 = Avx.LoadVector256(row + 24);

            var initNan = Avx.Or(
                Avx.Or(
                    Avx.Compare(vMax0, vMax0, FloatComparisonMode.UnorderedNonSignaling),
                    Avx.Compare(vMax1, vMax1, FloatComparisonMode.UnorderedNonSignaling)),
                Avx.Or(
                    Avx.Compare(vMax2, vMax2, FloatComparisonMode.UnorderedNonSignaling),
                    Avx.Compare(vMax3, vMax3, FloatComparisonMode.UnorderedNonSignaling)));
            if (Avx.MoveMask(initNan) == 0)
            {
                var vIdx0 = Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7);
                var vIdx1 = Vector256.Create(8, 9, 10, 11, 12, 13, 14, 15);
                var vIdx2 = Vector256.Create(16, 17, 18, 19, 20, 21, 22, 23);
                var vIdx3 = Vector256.Create(24, 25, 26, 27, 28, 29, 30, 31);

                var vStep = Vector256.Create(32);
                var vCur0 = Avx2.Add(vIdx0, vStep);
                var vCur1 = Avx2.Add(vIdx1, vStep);
                var vCur2 = Avx2.Add(vIdx2, vStep);
                var vCur3 = Avx2.Add(vIdx3, vStep);

                int i = 32;
                int limit = len - 31;
                for (; i < limit; i += 32)
                {
                    var x0 = Avx.LoadVector256(row + i);
                    var x1 = Avx.LoadVector256(row + i + 8);
                    var x2 = Avx.LoadVector256(row + i + 16);
                    var x3 = Avx.LoadVector256(row + i + 24);

                    var m0 = Avx.Compare(x0, vMax0, FloatComparisonMode.OrderedGreaterThanNonSignaling);
                    var m1 = Avx.Compare(x1, vMax1, FloatComparisonMode.OrderedGreaterThanNonSignaling);
                    var m2 = Avx.Compare(x2, vMax2, FloatComparisonMode.OrderedGreaterThanNonSignaling);
                    var m3 = Avx.Compare(x3, vMax3, FloatComparisonMode.OrderedGreaterThanNonSignaling);

                    vMax0 = Avx.BlendVariable(vMax0, x0, m0);
                    vIdx0 = Avx2.BlendVariable(vIdx0, vCur0, m0.AsInt32());

                    vMax1 = Avx.BlendVariable(vMax1, x1, m1);
                    vIdx1 = Avx2.BlendVariable(vIdx1, vCur1, m1.AsInt32());

                    vMax2 = Avx.BlendVariable(vMax2, x2, m2);
                    vIdx2 = Avx2.BlendVariable(vIdx2, vCur2, m2.AsInt32());

                    vMax3 = Avx.BlendVariable(vMax3, x3, m3);
                    vIdx3 = Avx2.BlendVariable(vIdx3, vCur3, m3.AsInt32());

                    vCur0 = Avx2.Add(vCur0, vStep);
                    vCur1 = Avx2.Add(vCur1, vStep);
                    vCur2 = Avx2.Add(vCur2, vStep);
                    vCur3 = Avx2.Add(vCur3, vStep);
                }

                // Merge 4 vectors down to 1 (preserve smaller index on ties)
                float* vals = stackalloc float[32];
                int* idxs = stackalloc int[32];
                Avx.Store(vals, vMax0);
                Avx.Store(vals + 8, vMax1);
                Avx.Store(vals + 16, vMax2);
                Avx.Store(vals + 24, vMax3);
                Avx.Store(idxs, vIdx0);
                Avx.Store(idxs + 8, vIdx1);
                Avx.Store(idxs + 16, vIdx2);
                Avx.Store(idxs + 24, vIdx3);

                float bVal = vals[0];
                int bIdx = idxs[0];
                for (int k = 1; k < 32; k++)
                {
                    float v = vals[k];
                    int idx = idxs[k];
                    if (v > bVal || (v == bVal && idx < bIdx))
                    {
                        bVal = v;
                        bIdx = idx;
                    }
                }

                for (; i < len; i++)
                {
                    float v = row[i];
                    if (v > bVal)
                    {
                        bVal = v;
                        bIdx = i;
                    }
                }

                bestVal = bVal;
                return bIdx;
            }
        }
#endif
        float maxV = row[0];
        int maxI = 0;
        for (int i = 1; i < len; i++)
        {
            float v = row[i];
            if (v > maxV)
            {
                maxV = v;
                maxI = i;
            }
        }
        bestVal = maxV;
        return maxI;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void ArgMaxColTileFloat([ReadOnlyOperand] float* baseRow, int* dstTile, int axisSize, int stride, int cLen)
    {
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && cLen == 32)
        {
            var vMax0 = Avx.LoadVector256(baseRow);
            var vMax1 = Avx.LoadVector256(baseRow + 8);
            var vMax2 = Avx.LoadVector256(baseRow + 16);
            var vMax3 = Avx.LoadVector256(baseRow + 24);

            var vIdx0 = Vector256<int>.Zero;
            var vIdx1 = Vector256<int>.Zero;
            var vIdx2 = Vector256<int>.Zero;
            var vIdx3 = Vector256<int>.Zero;

            var vOne = Vector256.Create(1);
            var vCur = vOne;

            float* p = baseRow + stride;
            for (int a = 1; a < axisSize; a++, p += stride)
            {
                var x0 = Avx.LoadVector256(p);
                var x1 = Avx.LoadVector256(p + 8);
                var x2 = Avx.LoadVector256(p + 16);
                var x3 = Avx.LoadVector256(p + 24);

                var m0 = Avx.Compare(x0, vMax0, FloatComparisonMode.OrderedGreaterThanNonSignaling);
                var m1 = Avx.Compare(x1, vMax1, FloatComparisonMode.OrderedGreaterThanNonSignaling);
                var m2 = Avx.Compare(x2, vMax2, FloatComparisonMode.OrderedGreaterThanNonSignaling);
                var m3 = Avx.Compare(x3, vMax3, FloatComparisonMode.OrderedGreaterThanNonSignaling);

                vMax0 = Avx.BlendVariable(vMax0, x0, m0);
                vIdx0 = Avx2.BlendVariable(vIdx0, vCur, m0.AsInt32());

                vMax1 = Avx.BlendVariable(vMax1, x1, m1);
                vIdx1 = Avx2.BlendVariable(vIdx1, vCur, m1.AsInt32());

                vMax2 = Avx.BlendVariable(vMax2, x2, m2);
                vIdx2 = Avx2.BlendVariable(vIdx2, vCur, m2.AsInt32());

                vMax3 = Avx.BlendVariable(vMax3, x3, m3);
                vIdx3 = Avx2.BlendVariable(vIdx3, vCur, m3.AsInt32());

                vCur = Avx2.Add(vCur, vOne);
            }

            Avx.Store(dstTile, vIdx0);
            Avx.Store(dstTile + 8, vIdx1);
            Avx.Store(dstTile + 16, vIdx2);
            Avx.Store(dstTile + 24, vIdx3);
            return;
        }
#endif
        for (int c = 0; c < cLen; c++)
        {
            float maxV = baseRow[c];
            int maxI = 0;
            float* p = baseRow + stride + c;
            for (int a = 1; a < axisSize; a++, p += stride)
            {
                float v = *p;
                if (v > maxV)
                {
                    maxV = v;
                    maxI = a;
                }
            }
            dstTile[c] = maxI;
        }
    }

    internal static unsafe void LogSumExpAxisFloatFast([ReadOnlyOperand] float[] src, int srcOff, float[] dst, int outerSize, int axisSize, int innerSize)
    {
        if (outerSize == 0 || innerSize == 0)
            return;

        if (axisSize == 0)
        {
            dst.AsSpan(0, outerSize * innerSize).Fill(float.NegativeInfinity);
            return;
        }

        fixed (float* srcBase = src)
        fixed (float* dstBase = dst)
        {
            float* pSrc = srcBase + srcOff;
            float* pDst = dstBase;

            if (innerSize == 1)
            {
                if (outerSize == 1)
                {
                    pDst[0] = LogSumExpFullFloatPtr(pSrc, axisSize);
                    return;
                }

                long totalWork = (long)outerSize * axisSize;
                if (totalWork >= LogSumExpFastRowParallelMinWork)
                {
                    int workers = Math.Min(Environment.ProcessorCount, outerSize);
                    nint srcAddr = (nint)pSrc;
                    nint dstAddr = (nint)pDst;
                    PersistentParallelExecutor.Instance.Execute(workers, w =>
                    {
                        int rStart = (int)((long)w * outerSize / workers);
                        int rEnd = (int)((long)(w + 1) * outerSize / workers);
                        float* s = (float*)srcAddr;
                        float* d = (float*)dstAddr;
                        for (int r = rStart; r < rEnd; r++)
                        {
                            d[r] = LogSumExpRowFloat(s + (long)r * axisSize, axisSize);
                        }
                    });
                }
                else
                {
                    for (int r = 0; r < outerSize; r++)
                    {
                        pDst[r] = LogSumExpRowFloat(pSrc + (long)r * axisSize, axisSize);
                    }
                }
                return;
            }

            // innerSize > 1: tile columns in groups of 32 (4x Vector256<float>)
            long totalCols = (long)outerSize * innerSize;
            long work = totalCols * axisSize;
            if (work >= LogSumExpFastRowParallelMinWork && innerSize >= 32)
            {
                int colTilesPerOuter = (innerSize + 31) >> 5;
                int totalTiles = outerSize * colTilesPerOuter;
                int workers = Math.Min(Environment.ProcessorCount, totalTiles);
                nint srcAddr = (nint)pSrc;
                nint dstAddr = (nint)pDst;

                PersistentParallelExecutor.Instance.Execute(workers, w =>
                {
                    int tStart = (int)((long)w * totalTiles / workers);
                    int tEnd = (int)((long)(w + 1) * totalTiles / workers);
                    float* s = (float*)srcAddr;
                    float* d = (float*)dstAddr;

                    for (int t = tStart; t < tEnd; t++)
                    {
                        int o = t / colTilesPerOuter;
                        int c = (t % colTilesPerOuter) << 5;
                        int cLen = Math.Min(32, innerSize - c);
                        float* baseRow = s + (long)o * axisSize * innerSize + c;
                        float* dstTile = d + (long)o * innerSize + c;
                        LogSumExpColTileFloat(baseRow, dstTile, axisSize, innerSize, cLen);
                    }
                });
                return;
            }

            for (int o = 0; o < outerSize; o++)
            {
                float* outerBase = pSrc + (long)o * axisSize * innerSize;
                float* dstBaseRow = pDst + (long)o * innerSize;
                for (int c = 0; c < innerSize; c += 32)
                {
                    int cLen = Math.Min(32, innerSize - c);
                    LogSumExpColTileFloat(outerBase + c, dstBaseRow + c, axisSize, innerSize, cLen);
                }
            }
        }
    }

    internal static unsafe float LogSumExpFullFloatFast([ReadOnlyOperand] float[] src, int srcOff, int length)
    {
        if (length == 0) return float.NegativeInfinity;
        fixed (float* srcBase = src)
        {
            return LogSumExpFullFloatPtr(srcBase + srcOff, length);
        }
    }

    private static unsafe float LogSumExpFullFloatPtr([ReadOnlyOperand] float* ptr, int length)
    {
        if (length == 0) return float.NegativeInfinity;
        if (length < ReductionFastParallelMinElements)
            return LogSumExpRowFloat(ptr, length);

        int workers = Math.Min(Environment.ProcessorCount, Math.Max(1, length / ReductionFastChunkMinElements));
        if (workers <= 1)
            return LogSumExpRowFloat(ptr, length);

        float* partialMax = stackalloc float[workers];
        double* partialSums = stackalloc double[workers];
        nint srcAddr = (nint)ptr;
        nint maxAddr = (nint)partialMax;
        nint sumAddr = (nint)partialSums;
        int chunkSize = ((length + workers - 1) / workers + 31) & ~31;

        PersistentParallelExecutor.Instance.Execute(workers, w =>
        {
            int start = w * chunkSize;
            if (start >= length)
            {
                ((float*)maxAddr)[w] = float.NegativeInfinity;
                return;
            }
            int len = Math.Min(chunkSize, length - start);
            ((float*)maxAddr)[w] = SimdKernels.MaxUnsafe((float*)srcAddr + start, len);
        });

        float maxVal = float.NegativeInfinity;
        for (int w = 0; w < workers; w++)
        {
            float v = partialMax[w];
            if (v > maxVal || float.IsNaN(v))
            {
                maxVal = v;
                if (float.IsNaN(v)) return maxVal;
            }
        }
        if (float.IsNegativeInfinity(maxVal)) return float.NegativeInfinity;
        if (float.IsPositiveInfinity(maxVal)) return float.PositiveInfinity;

        PersistentParallelExecutor.Instance.Execute(workers, w =>
        {
            int start = w * chunkSize;
            if (start >= length)
            {
                ((double*)sumAddr)[w] = 0.0;
                return;
            }
            int len = Math.Min(chunkSize, length - start);
            ((double*)sumAddr)[w] = ExpShiftedSumRowFloat((float*)srcAddr + start, len, maxVal);
        });

        double totalSum = 0.0;
        for (int w = 0; w < workers; w++)
            totalSum += partialSums[w];

        return maxVal + (float)Math.Log(totalSum);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe float LogSumExpRowFloat([ReadOnlyOperand] float* row, int len)
    {
        if (len == 0) return float.NegativeInfinity;
        float maxVal = SimdKernels.MaxUnsafe(row, len);
        if (float.IsNegativeInfinity(maxVal)) return float.NegativeInfinity;
        if (float.IsPositiveInfinity(maxVal) || float.IsNaN(maxVal)) return maxVal;
        double sum = ExpShiftedSumRowFloat(row, len, maxVal);
        return maxVal + (float)Math.Log(sum);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe double ExpShiftedSumRowFloat([ReadOnlyOperand] float* row, int len, float maxVal)
    {
        double sum = 0.0;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && len >= 32)
        {
            var vMax = Vector256.Create(maxVal);
            var vSum0 = Vector256<float>.Zero;
            var vSum1 = Vector256<float>.Zero;
            var vSum2 = Vector256<float>.Zero;
            var vSum3 = Vector256<float>.Zero;

            int limit = len - 31;
            for (; i < limit; i += 32)
            {
                var d0 = Avx.Subtract(Avx.LoadVector256(row + i), vMax);
                var d1 = Avx.Subtract(Avx.LoadVector256(row + i + 8), vMax);
                var d2 = Avx.Subtract(Avx.LoadVector256(row + i + 16), vMax);
                var d3 = Avx.Subtract(Avx.LoadVector256(row + i + 24), vMax);

                vSum0 = Avx.Add(vSum0, SimdKernels.FastExp256(d0));
                vSum1 = Avx.Add(vSum1, SimdKernels.FastExp256(d1));
                vSum2 = Avx.Add(vSum2, SimdKernels.FastExp256(d2));
                vSum3 = Avx.Add(vSum3, SimdKernels.FastExp256(d3));
            }

            var vSum = Avx.Add(Avx.Add(vSum0, vSum1), Avx.Add(vSum2, vSum3));
            for (; i <= len - 8; i += 8)
            {
                var d = Avx.Subtract(Avx.LoadVector256(row + i), vMax);
                vSum = Avx.Add(vSum, SimdKernels.FastExp256(d));
            }
            sum = Vector256.Sum(vSum);
        }
#endif
        for (; i < len; i++)
        {
            sum += Math.Exp(row[i] - maxVal);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void LogSumExpColTileFloat([ReadOnlyOperand] float* baseRow, float* dstTile, int axisSize, int stride, int cLen)
    {
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && cLen == 32)
        {
            var vMax0 = Avx.LoadVector256(baseRow);
            var vMax1 = Avx.LoadVector256(baseRow + 8);
            var vMax2 = Avx.LoadVector256(baseRow + 16);
            var vMax3 = Avx.LoadVector256(baseRow + 24);

            var vNan0 = Avx.Compare(vMax0, vMax0, FloatComparisonMode.UnorderedNonSignaling);
            var vNan1 = Avx.Compare(vMax1, vMax1, FloatComparisonMode.UnorderedNonSignaling);
            var vNan2 = Avx.Compare(vMax2, vMax2, FloatComparisonMode.UnorderedNonSignaling);
            var vNan3 = Avx.Compare(vMax3, vMax3, FloatComparisonMode.UnorderedNonSignaling);

            float* p = baseRow + stride;
            for (int a = 1; a < axisSize; a++, p += stride)
            {
                var x0 = Avx.LoadVector256(p);
                var x1 = Avx.LoadVector256(p + 8);
                var x2 = Avx.LoadVector256(p + 16);
                var x3 = Avx.LoadVector256(p + 24);

                vNan0 = Avx.Or(vNan0, Avx.Compare(x0, x0, FloatComparisonMode.UnorderedNonSignaling));
                vNan1 = Avx.Or(vNan1, Avx.Compare(x1, x1, FloatComparisonMode.UnorderedNonSignaling));
                vNan2 = Avx.Or(vNan2, Avx.Compare(x2, x2, FloatComparisonMode.UnorderedNonSignaling));
                vNan3 = Avx.Or(vNan3, Avx.Compare(x3, x3, FloatComparisonMode.UnorderedNonSignaling));

                vMax0 = Avx.Max(vMax0, x0);
                vMax1 = Avx.Max(vMax1, x1);
                vMax2 = Avx.Max(vMax2, x2);
                vMax3 = Avx.Max(vMax3, x3);
            }

            var vSum0 = Vector256<float>.Zero;
            var vSum1 = Vector256<float>.Zero;
            var vSum2 = Vector256<float>.Zero;
            var vSum3 = Vector256<float>.Zero;

            p = baseRow;
            for (int a = 0; a < axisSize; a++, p += stride)
            {
                vSum0 = Avx.Add(vSum0, SimdKernels.FastExp256(Avx.Subtract(Avx.LoadVector256(p), vMax0)));
                vSum1 = Avx.Add(vSum1, SimdKernels.FastExp256(Avx.Subtract(Avx.LoadVector256(p + 8), vMax1)));
                vSum2 = Avx.Add(vSum2, SimdKernels.FastExp256(Avx.Subtract(Avx.LoadVector256(p + 16), vMax2)));
                vSum3 = Avx.Add(vSum3, SimdKernels.FastExp256(Avx.Subtract(Avx.LoadVector256(p + 24), vMax3)));
            }

            float* maxBuf = stackalloc float[32];
            float* sumBuf = stackalloc float[32];
            int* nanBuf = stackalloc int[32];
            Avx.Store(maxBuf, vMax0);
            Avx.Store(maxBuf + 8, vMax1);
            Avx.Store(maxBuf + 16, vMax2);
            Avx.Store(maxBuf + 24, vMax3);
            Avx.Store(sumBuf, vSum0);
            Avx.Store(sumBuf + 8, vSum1);
            Avx.Store(sumBuf + 16, vSum2);
            Avx.Store(sumBuf + 24, vSum3);
            Avx.Store(nanBuf, vNan0.AsInt32());
            Avx.Store(nanBuf + 8, vNan1.AsInt32());
            Avx.Store(nanBuf + 16, vNan2.AsInt32());
            Avx.Store(nanBuf + 24, vNan3.AsInt32());

            for (int k = 0; k < 32; k++)
            {
                if (nanBuf[k] != 0)
                {
                    dstTile[k] = float.NaN;
                    continue;
                }
                float m = maxBuf[k];
                if (float.IsNegativeInfinity(m)) dstTile[k] = float.NegativeInfinity;
                else if (float.IsPositiveInfinity(m)) dstTile[k] = float.PositiveInfinity;
                else dstTile[k] = m + MathF.Log(sumBuf[k]);
            }
            return;
        }
#endif
        for (int c = 0; c < cLen; c++)
        {
            float maxV = baseRow[c];
            bool hasNaN = float.IsNaN(maxV);
            float* p = baseRow + stride + c;
            for (int a = 1; a < axisSize; a++, p += stride)
            {
                float v = *p;
                if (float.IsNaN(v)) hasNaN = true;
                else if (v > maxV) maxV = v;
            }
            if (hasNaN)
            {
                dstTile[c] = float.NaN;
                continue;
            }
            if (float.IsNegativeInfinity(maxV))
            {
                dstTile[c] = float.NegativeInfinity;
                continue;
            }
            if (float.IsPositiveInfinity(maxV))
            {
                dstTile[c] = maxV;
                continue;
            }
            double sum = 0.0;
            p = baseRow + c;
            for (int a = 0; a < axisSize; a++, p += stride)
            {
                sum += Math.Exp(*p - maxV);
            }
            dstTile[c] = maxV + (float)Math.Log(sum);
        }
    }
}
