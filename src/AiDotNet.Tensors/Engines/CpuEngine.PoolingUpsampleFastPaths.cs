using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines;

public partial class CpuEngine
{
    /// <summary>
    /// Fast AVX2 kernel for non-overlapping 2x2 stride-2 unpadded AvgPool2D backward on float[].
    /// When <paramref name="accumulate"/> is false, overwrites the covered [0..2*outputHeight, 0..2*outputWidth]
    /// region directly without requiring a single-threaded Array.Clear of the entire buffer, only clearing
    /// any uncovered trailing odd row/column per plane in parallel.
    /// </summary>
    internal static unsafe void AvgPool2DBackwardFloat2x2Stride2NoPad(
        [ReadOnlyOperand] float[] gradOut, int gradOutOffset,
        float[] gradIn, int gradInOffset,
        int planes, int height, int width, int outputHeight, int outputWidth,
        bool accumulate)
    {
        int inPlane = height * width;
        int outPlane = outputHeight * outputWidth;
        int coveredH = outputHeight * 2;
        int coveredW = outputWidth * 2;
        bool hasTailH = height > coveredH;
        bool hasTailW = width > coveredW;

        CpuParallelSettings.ParallelForOrSerial(0, planes, (long)planes * inPlane, [MethodImpl(Compatibility.MethodImplHelper.Hot)] (p) =>
        {
            fixed (float* pOutBase = gradOut)
            fixed (float* pInBase = gradIn)
            {
                float* pOut = pOutBase + gradOutOffset + p * outPlane;
                float* pIn = pInBase + gradInOffset + p * inPlane;

                if (!accumulate)
                {
                    if (hasTailH)
                    {
                        int tailStart = coveredH * width;
                        new Span<float>(pIn + tailStart, inPlane - tailStart).Clear();
                    }

                    for (int oh = 0; oh < outputHeight; oh++)
                    {
                        float* gRow = pOut + oh * outputWidth;
                        float* d0 = pIn + (2 * oh) * width;
                        float* d1 = d0 + width;
                        int ow = 0;
#if NET5_0_OR_GREATER
                        if (Avx2.IsSupported && outputWidth >= 8)
                        {
                            var vQuarter = Vector256.Create(0.25f);
                            for (; ow + 8 <= outputWidth; ow += 8)
                            {
                                var v = Avx.Multiply(Avx.LoadVector256(gRow + ow), vQuarter);
                                var lo = Avx.UnpackLow(v, v);
                                var hi = Avx.UnpackHigh(v, v);
                                var out0 = Avx2.Permute2x128(lo, hi, 0x20);
                                var out1 = Avx2.Permute2x128(lo, hi, 0x31);
                                int iw = ow * 2;
                                Avx.Store(d0 + iw, out0);
                                Avx.Store(d0 + iw + 8, out1);
                                Avx.Store(d1 + iw, out0);
                                Avx.Store(d1 + iw + 8, out1);
                            }
                        }
#endif
                        for (; ow < outputWidth; ow++)
                        {
                            float g = gRow[ow] * 0.25f;
                            int iw = ow * 2;
                            d0[iw] = g;
                            d0[iw + 1] = g;
                            d1[iw] = g;
                            d1[iw + 1] = g;
                        }

                        if (hasTailW)
                        {
                            for (int iw = coveredW; iw < width; iw++)
                            {
                                d0[iw] = 0f;
                                d1[iw] = 0f;
                            }
                        }
                    }
                }
                else
                {
                    for (int oh = 0; oh < outputHeight; oh++)
                    {
                        float* gRow = pOut + oh * outputWidth;
                        float* d0 = pIn + (2 * oh) * width;
                        float* d1 = d0 + width;
                        int ow = 0;
#if NET5_0_OR_GREATER
                        if (Avx2.IsSupported && outputWidth >= 8)
                        {
                            var vQuarter = Vector256.Create(0.25f);
                            for (; ow + 8 <= outputWidth; ow += 8)
                            {
                                var v = Avx.Multiply(Avx.LoadVector256(gRow + ow), vQuarter);
                                var lo = Avx.UnpackLow(v, v);
                                var hi = Avx.UnpackHigh(v, v);
                                var out0 = Avx2.Permute2x128(lo, hi, 0x20);
                                var out1 = Avx2.Permute2x128(lo, hi, 0x31);
                                int iw = ow * 2;
                                Avx.Store(d0 + iw, Avx.Add(Avx.LoadVector256(d0 + iw), out0));
                                Avx.Store(d0 + iw + 8, Avx.Add(Avx.LoadVector256(d0 + iw + 8), out1));
                                Avx.Store(d1 + iw, Avx.Add(Avx.LoadVector256(d1 + iw), out0));
                                Avx.Store(d1 + iw + 8, Avx.Add(Avx.LoadVector256(d1 + iw + 8), out1));
                            }
                        }
#endif
                        for (; ow < outputWidth; ow++)
                        {
                            float g = gRow[ow] * 0.25f;
                            int iw = ow * 2;
                            d0[iw] += g;
                            d0[iw + 1] += g;
                            d1[iw] += g;
                            d1[iw + 1] += g;
                        }
                    }
                }
            }
        }, deterministicSafe: true);
    }

    /// <summary>
    /// Fast AVX2 kernel for 2x2 nearest-neighbor upsample on float[].
    /// </summary>
    internal static unsafe void UpsampleFloat2x2(
        [ReadOnlyOperand] float[] src, int srcOffset,
        float[] dst, int dstOffset,
        int planes, int height, int width)
    {
        int outH = height * 2;
        int outW = width * 2;
        int inPlane = height * width;
        int outPlane = outH * outW;

        CpuParallelSettings.ParallelForOrSerial(0, planes, (long)planes * outPlane, [MethodImpl(Compatibility.MethodImplHelper.Hot)] (p) =>
        {
            fixed (float* pSrcBase = src)
            fixed (float* pDstBase = dst)
            {
                float* pSrc = pSrcBase + srcOffset + p * inPlane;
                float* pDst = pDstBase + dstOffset + p * outPlane;

                for (int ih = 0; ih < height; ih++)
                {
                    float* sRow = pSrc + ih * width;
                    float* d0 = pDst + (2 * ih) * outW;
                    float* d1 = d0 + outW;
                    int iw = 0;
#if NET5_0_OR_GREATER
                    if (Avx2.IsSupported && width >= 8)
                    {
                        for (; iw + 8 <= width; iw += 8)
                        {
                            var v = Avx.LoadVector256(sRow + iw);
                            var lo = Avx.UnpackLow(v, v);
                            var hi = Avx.UnpackHigh(v, v);
                            var out0 = Avx2.Permute2x128(lo, hi, 0x20);
                            var out1 = Avx2.Permute2x128(lo, hi, 0x31);
                            int ow = iw * 2;
                            Avx.Store(d0 + ow, out0);
                            Avx.Store(d0 + ow + 8, out1);
                            Avx.Store(d1 + ow, out0);
                            Avx.Store(d1 + ow + 8, out1);
                        }
                    }
#endif
                    for (; iw < width; iw++)
                    {
                        float v = sRow[iw];
                        int ow = iw * 2;
                        d0[ow] = v;
                        d0[ow + 1] = v;
                        d1[ow] = v;
                        d1[ow + 1] = v;
                    }
                }
            }
        }, deterministicSafe: true);
    }

    /// <summary>
    /// Division-free generic integer-scale nearest-neighbor upsample on float[].
    /// </summary>
    internal static unsafe void UpsampleFloatGeneric(
        [ReadOnlyOperand] float[] src, int srcOffset,
        float[] dst, int dstOffset,
        int planes, int height, int width, int scaleH, int scaleW)
    {
        int outH = height * scaleH;
        int outW = width * scaleW;
        int inPlane = height * width;
        int outPlane = outH * outW;
        long rowBytes = (long)outW * sizeof(float);

        CpuParallelSettings.ParallelForOrSerial(0, planes, (long)planes * outPlane, [MethodImpl(Compatibility.MethodImplHelper.Hot)] (p) =>
        {
            fixed (float* pSrcBase = src)
            fixed (float* pDstBase = dst)
            {
                float* pSrc = pSrcBase + srcOffset + p * inPlane;
                float* pDst = pDstBase + dstOffset + p * outPlane;

                for (int ih = 0; ih < height; ih++)
                {
                    float* sRow = pSrc + ih * width;
                    float* d0 = pDst + (ih * scaleH) * outW;
                    float* dstPtr = d0;
                    for (int iw = 0; iw < width; iw++)
                    {
                        float v = sRow[iw];
                        for (int sw = 0; sw < scaleW; sw++)
                            *dstPtr++ = v;
                    }
                    for (int sh = 1; sh < scaleH; sh++)
                    {
                        Buffer.MemoryCopy(d0, d0 + sh * outW, rowBytes, rowBytes);
                    }
                }
            }
        }, deterministicSafe: true);
    }

    /// <summary>
    /// Fast AVX2 kernel for 2x2 nearest-neighbor upsample backward on float[].
    /// Overwrites every element of gradIn directly (no prior zeroing required).
    /// </summary>
    internal static unsafe void UpsampleBackwardFloat2x2(
        [ReadOnlyOperand] float[] gradOut, int gradOutOffset,
        float[] gradIn, int gradInOffset,
        int planes, int height, int width)
    {
        int outH = height * 2;
        int outW = width * 2;
        int inPlane = height * width;
        int outPlane = outH * outW;

        CpuParallelSettings.ParallelForOrSerial(0, planes, (long)planes * outPlane, [MethodImpl(Compatibility.MethodImplHelper.Hot)] (p) =>
        {
            fixed (float* pOutBase = gradOut)
            fixed (float* pInBase = gradIn)
            {
                float* pOut = pOutBase + gradOutOffset + p * outPlane;
                float* pIn = pInBase + gradInOffset + p * inPlane;

                for (int ih = 0; ih < height; ih++)
                {
                    float* r0 = pOut + (2 * ih) * outW;
                    float* r1 = r0 + outW;
                    float* dRow = pIn + ih * width;
                    int iw = 0;
#if NET5_0_OR_GREATER
                    if (Avx2.IsSupported && width >= 8)
                    {
                        for (; iw + 8 <= width; iw += 8)
                        {
                            int ow = iw * 2;
                            var h0 = Avx.HorizontalAdd(Avx.LoadVector256(r0 + ow), Avx.LoadVector256(r0 + ow + 8));
                            var h1 = Avx.HorizontalAdd(Avx.LoadVector256(r1 + ow), Avx.LoadVector256(r1 + ow + 8));
                            var sum = Avx.Add(h0, h1);
                            var res = Avx2.Permute4x64(sum.AsDouble(), 0b11_01_10_00).AsSingle();
                            Avx.Store(dRow + iw, res);
                        }
                    }
#endif
                    for (; iw < width; iw++)
                    {
                        int ow = iw * 2;
                        dRow[iw] = (r0[ow] + r0[ow + 1]) + (r1[ow] + r1[ow + 1]);
                    }
                }
            }
        }, deterministicSafe: true);
    }

    /// <summary>
    /// Division-free generic integer-scale nearest-neighbor upsample backward on float[].
    /// Overwrites every element of gradIn directly (no prior zeroing required).
    /// </summary>
    internal static unsafe void UpsampleBackwardFloatGeneric(
        [ReadOnlyOperand] float[] gradOut, int gradOutOffset,
        float[] gradIn, int gradInOffset,
        int planes, int height, int width, int scaleH, int scaleW)
    {
        int outH = height * scaleH;
        int outW = width * scaleW;
        int inPlane = height * width;
        int outPlane = outH * outW;

        CpuParallelSettings.ParallelForOrSerial(0, planes, (long)planes * outPlane, [MethodImpl(Compatibility.MethodImplHelper.Hot)] (p) =>
        {
            fixed (float* pOutBase = gradOut)
            fixed (float* pInBase = gradIn)
            {
                float* pOut = pOutBase + gradOutOffset + p * outPlane;
                float* pIn = pInBase + gradInOffset + p * inPlane;

                for (int ih = 0; ih < height; ih++)
                {
                    float* dRow = pIn + ih * width;
                    int ohBase = ih * scaleH;
                    for (int iw = 0; iw < width; iw++)
                    {
                        float sum = 0f;
                        int owBase = iw * scaleW;
                        for (int sh = 0; sh < scaleH; sh++)
                        {
                            float* r = pOut + (ohBase + sh) * outW + owBase;
                            for (int sw = 0; sw < scaleW; sw++)
                                sum += r[sw];
                        }
                        dRow[iw] = sum;
                    }
                }
            }
        }, deterministicSafe: true);
    }
}
