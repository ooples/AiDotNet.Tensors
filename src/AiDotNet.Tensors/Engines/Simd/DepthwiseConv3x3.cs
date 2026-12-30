// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Numerics;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// Float 3x3 depthwise convolution with padding 1 and stride 1 or 2 (MobileNet's and EfficientNet's every depthwise
/// layer): forward, input gradient and weight gradient, NCHW, one filter per channel. Each plane is copied once into a
/// zero-bordered scratch plane (for stride 2 split into its even and odd columns), so every tap is an unconditional
/// vector load along the output row; the nine taps of a vector of outputs accumulate in a register.
/// <para>
/// The input gradient is the same stride-1 product with the kernel turned 180 degrees, over the output gradient (for
/// stride 2 spread onto the input grid with zeros between). The weight gradient keeps nine vector accumulators per
/// channel across the batch and sums their lanes at the end. Forward and input gradient split over planes, the weight
/// gradient over channels, and every output is summed by one task in one order, so results do not depend on the thread
/// count.
/// </para>
/// <para>
/// The generic loops these replace ran the backward serially and scalar: on a 4-vCPU runner MobileNetV2's b16 depthwise
/// layers took 818 ms for forward plus both gradients against PyTorch's 68 ms.
/// </para>
/// </summary>
internal static unsafe partial class DepthwiseConv3x3
{
    /// <summary>A/B and test switch: true sends every shape to the generic loops.</summary>
    internal static bool s_disable;

    /// <summary>
    /// Whether the batch-norm epilogue rounds its multiply-add once (FMA), as <see cref="NchwcBatchNorm"/> does on the
    /// same hardware. A test clears it to run the form used where there is no FMA.
    /// </summary>
#if NET5_0_OR_GREATER
    internal static bool s_epilogueFma = Fma.IsSupported;
#endif

    [ThreadStatic] private static float[]? t_scratch;

    /// <summary>Whether these kernels cover the convolution.</summary>
    internal static bool Applies(int multiplier, int kH, int kW, int strideH, int strideW, int padH, int padW)
        => !s_disable && Vector.IsHardwareAccelerated && multiplier == 1 && kH == 3 && kW == 3 && padH == 1 && padW == 1
           && strideH == strideW && (strideH == 1 || strideH == 2);

    private static int VW => Vector<float>.Count;

    private static int RoundUp(int n) => (n + VW - 1) / VW * VW;

    private static float[] Scratch(int length)
    {
        var s = t_scratch;
        if (s is null || s.Length < length) t_scratch = s = new float[length];
        return s;
    }

    // Planes per task: enough outputs that the dispatch and the scratch setup are small next to the work (one 7x7
    // plane per task cost more in dispatch than in arithmetic).
    private const int TaskOutputs = 8192;

    private static int GroupSize(int planeOutputs) => Math.Max(1, TaskOutputs / Math.Max(1, planeOutputs));

    /// <summary>y [B, C, oH, oW] = depthwise 3x3 of x [B, C, H, W], w [C, 1, 3, 3].</summary>
    internal static void Forward([ReadOnlyOperand] float[] x, [ReadOnlyOperand] float[] w, float[] y, int batch, int channels, int h, int wd, int stride)
        => Forward(x, w, y, batch, channels, h, wd, stride, null, null, 0f, 0f);

    /// <summary>
    /// y = clamp(depthwise(x) * scale[c] + bias[c], low, high) per channel c in the same pass when
    /// <paramref name="scale"/> is given (an inference batch norm and its ReLU/ReLU6 after a depthwise convolution), else
    /// the plain product. The epilogue is <see cref="NchwcBatchNorm"/>'s: one fused multiply-add then the clamp with the
    /// bound first, on the stored float product, so the result equals the depthwise convolution followed by that batch
    /// norm bit for bit without writing and re-reading the intermediate activation.
    /// </summary>
    internal static void Forward([ReadOnlyOperand] float[] x, [ReadOnlyOperand] float[] w, float[] y, int batch, int channels, int h, int wd, int stride,
        [ReadOnlyOperand] float[]? scale, [ReadOnlyOperand] float[]? bias, float low, float high)
    {
#if NET5_0_OR_GREATER
        if (stride == 1 ? UseChannelBlocksStride1Product(channels, wd) : UseChannelBlocks(channels, wd))
        {
            ForwardChannelBlocks(x, w, y, batch, channels, h, wd, stride, flip: false, scale, bias, low, high);
            return;
        }
#endif
        int oH = (h - 1) / stride + 1, oW = (wd - 1) / stride + 1;
        int planes = batch * channels;
        int group = GroupSize(oH * oW), tasks = (planes + group - 1) / group;
        CpuParallelSettings.ParallelForOrSerial(0, tasks, (long)planes * oH * oW * 9, t =>
        {
            int rowLen = PaddedRowLength(oW, stride);
            int planeLen = (h + 2) * rowLen;
            var scratch = Scratch(planeLen * stride);
            float* k = stackalloc float[9];
            fixed (float* px = x, pw = w, py = y, sp = scratch)
            {
                // Pad never writes the border, so one clear serves every plane of the task.
                new Span<float>(sp, planeLen * stride).Clear();
                for (int p = t * group, end = Math.Min(planes, p + group); p < end; p++)
                {
                    int c = p % channels;
                    float* wc = pw + c * 9;
                    for (int i = 0; i < 9; i++) k[i] = wc[i];
                    Pad(px + (long)p * h * wd, h, wd, stride, rowLen, sp);
                    var epi = scale is null ? default : new Epilogue(scale[c], bias![c], low, high);
                    ConvPadded(sp, rowLen, planeLen, stride, k, py + (long)p * oH * oW, oH, oW, epi);
                }
            }
        }, deterministicSafe: true);
    }

    /// <summary>dx [B, C, H, W] from dy [B, C, oH, oW] and w [C, 1, 3, 3]; every element written.</summary>
    internal static void BackwardInput([ReadOnlyOperand] float[] dy, [ReadOnlyOperand] float[] w, float[] dx, int batch, int channels, int h, int wd, int stride)
    {
#if NET5_0_OR_GREATER
        if (stride == 1 && UseChannelBlocksStride1Product(channels, wd))
        {
            ForwardChannelBlocks(dy, w, dx, batch, channels, h, wd, 1, flip: true);
            return;
        }
        if (stride == 2 && UseChannelBlocks(channels, wd))
        {
            BackwardInputStride2ChannelBlocks(dy, w, dx, batch, channels, h, wd);
            return;
        }
        if (stride == 2 && Avx2.IsSupported)
        {
            BackwardInputStride2Parity(dy, w, dx, batch, channels, h, wd);
            return;
        }
#endif
        int oH = (h - 1) / stride + 1, oW = (wd - 1) / stride + 1;
        int planes = batch * channels;
        int group = GroupSize(h * wd), tasks = (planes + group - 1) / group;
        CpuParallelSettings.ParallelForOrSerial(0, tasks, (long)planes * h * wd * 9, t =>
        {
            // dx[i][j] = sum over (a, b) of D[i - 1 + a][j - 1 + b] * w[2 - a][2 - b], D the output gradient on the input
            // grid (stride 2: at even coordinates, zero between), i.e. the stride-1 product of D, zero-bordered, with the
            // kernel turned 180 degrees.
            int rowLen = PaddedRowLength(wd, 1);
            int planeLen = (h + 2) * rowLen;
            var scratch = Scratch(planeLen);
            float* k = stackalloc float[9];
            fixed (float* pdy = dy, pw = w, pdx = dx, sp = scratch)
            {
                // Every plane writes the same positions, so the zeros between them survive from this one clear.
                new Span<float>(sp, planeLen).Clear();
                for (int p = t * group, end = Math.Min(planes, p + group); p < end; p++)
                {
                    float* wc = pw + (p % channels) * 9;
                    for (int i = 0; i < 9; i++) k[i] = wc[8 - i];
                    float* src = pdy + (long)p * oH * oW;
                    if (stride == 1)
                    {
                        Pad(src, h, wd, 1, rowLen, sp);
                    }
                    else
                    {
                        for (int oh = 0; oh < oH; oh++)
                        {
                            float* dst = sp + (2 * oh + 1) * rowLen + 1;
                            float* row = src + oh * oW;
                            for (int ow = 0; ow < oW; ow++) dst[2 * ow] = row[ow];
                        }
                    }
                    ConvPadded(sp, rowLen, planeLen, 1, k, pdx + (long)p * h * wd, h, wd, default);
                }
            }
        }, deterministicSafe: true);
    }

#if NET5_0_OR_GREATER
    /// <summary>
    /// Stride-2 input gradient by input parity. With y[i][j] = sum w[a][b] x[2i - 1 + a][2j - 1 + b], each input
    /// position takes only the taps of its row and column parity: dx[2i][2j] = w11 D[i][j];
    /// dx[2i][2j+1] = w10 D[i][j+1] + w12 D[i][j]; dx[2i+1][2j] = w01 D[i+1][j] + w21 D[i][j];
    /// dx[2i+1][2j+1] = w00 D[i+1][j+1] + w02 D[i+1][j] + w20 D[i][j+1] + w22 D[i][j], D the output gradient with a zero
    /// row and column past its end. Nine products per four inputs, against thirty-six for the stride-1 product over the
    /// output gradient spread with zeros. Even and odd columns are vectors over D's rows, interleaved on store.
    /// </summary>
    private static void BackwardInputStride2Parity([ReadOnlyOperand] float[] dy, [ReadOnlyOperand] float[] w, float[] dx, int batch, int channels, int h, int wd)
    {
        int oH = (h - 1) / 2 + 1, oW = (wd - 1) / 2 + 1;
        int planes = batch * channels;
        int group = GroupSize(h * wd), tasks = (planes + group - 1) / group;
        CpuParallelSettings.ParallelForOrSerial(0, tasks, (long)planes * h * wd * 3, t =>
        {
            int pairs = (wd + 1) / 2;                   // column pairs (2j, 2j + 1) per dx row
            int rowLen = (pairs + 7) / 8 * 8 + 8;       // D row: each 8-pair pass reads D[.][j .. j + 8]
            int planeLen = (oH + 1) * rowLen;
            var scratch = Scratch(planeLen + 16);
            fixed (float* pdy = dy, pw = w, pdx = dx, sp = scratch)
            {
                float* tail = sp + planeLen;
                // Every plane writes the same positions, so the zero row and columns survive from this one clear.
                new Span<float>(sp, planeLen).Clear();
                for (int p = t * group, end = Math.Min(planes, p + group); p < end; p++)
                {
                    float* wc = pw + (p % channels) * 9;
                    var w00 = Vector256.Create(wc[0]); var w01 = Vector256.Create(wc[1]); var w02 = Vector256.Create(wc[2]);
                    var w10 = Vector256.Create(wc[3]); var w11 = Vector256.Create(wc[4]); var w12 = Vector256.Create(wc[5]);
                    var w20 = Vector256.Create(wc[6]); var w21 = Vector256.Create(wc[7]); var w22 = Vector256.Create(wc[8]);
                    float* src = pdy + (long)p * oH * oW;
                    for (int i = 0; i < oH; i++)
                        Buffer.MemoryCopy(src + i * oW, sp + i * rowLen, (long)oW * 4, (long)oW * 4);
                    float* plane = pdx + (long)p * h * wd;
                    for (int r = 0; r < h; r++)
                    {
                        float* d0 = sp + (r >> 1) * rowLen, d1 = d0 + rowLen;
                        float* row = plane + (long)r * wd;
                        bool oddRow = (r & 1) != 0;
                        for (int j = 0; j < pairs; j += 8)
                        {
                            var a = Avx.LoadVector256(d0 + j);
                            var b = Avx.LoadVector256(d0 + j + 1);
                            Vector256<float> even, odd;
                            if (!oddRow)
                            {
                                even = Avx.Multiply(w11, a);
                                odd = Avx.Add(Avx.Multiply(w10, b), Avx.Multiply(w12, a));
                            }
                            else
                            {
                                var c = Avx.LoadVector256(d1 + j);
                                var e = Avx.LoadVector256(d1 + j + 1);
                                even = Avx.Add(Avx.Multiply(w01, c), Avx.Multiply(w21, a));
                                odd = Avx.Add(Avx.Add(Avx.Multiply(w00, e), Avx.Multiply(w02, c)),
                                    Avx.Add(Avx.Multiply(w20, b), Avx.Multiply(w22, a)));
                            }
                            var lo = Avx.UnpackLow(even, odd);    // e0 o0 e1 o1 | e4 o4 e5 o5
                            var hi = Avx.UnpackHigh(even, odd);   // e2 o2 e3 o3 | e6 o6 e7 o7
                            var first = Avx.Permute2x128(lo, hi, 0x20);
                            var second = Avx.Permute2x128(lo, hi, 0x31);
                            int col = 2 * j;
                            if (col + 16 <= wd)
                            {
                                Avx.Store(row + col, first);
                                Avx.Store(row + col + 8, second);
                            }
                            else
                            {
                                Avx.Store(tail, first);
                                Avx.Store(tail + 8, second);
                                for (int k = 0; col + k < wd; k++) row[col + k] = tail[k];
                            }
                        }
                    }
                }
            }
        }, deterministicSafe: true);
    }
#endif

    /// <summary>Row length of the zero-bordered scratch plane(s) for an output row of oW at the stride: room for the
    /// last vector's three taps.</summary>
    private static int PaddedRowLength(int oW, int stride) => stride == 1 ? RoundUp(oW) + 2 : RoundUp(oW) + 1;

    /// <summary>dw [C, 1, 3, 3] from dy [B, C, oH, oW] and x [B, C, H, W]; summed over the batch per channel.</summary>
    internal static void BackwardKernel([ReadOnlyOperand] float[] dy, [ReadOnlyOperand] float[] x, float[] dw, int batch, int channels, int h, int wd, int stride)
    {
#if NET9_0_OR_GREATER
        if (UseAvx512Blocks(channels, wd))
        {
            BackwardKernelChannelBlocks16(dy, x, dw, batch, channels, h, wd, stride);
            return;
        }
#endif
#if NET5_0_OR_GREATER
        if (UseChannelBlocks(channels, wd))
        {
            BackwardKernelChannelBlocks(dy, x, dw, batch, channels, h, wd, stride);
            return;
        }
#endif
        int oH = (h - 1) / stride + 1, oW = (wd - 1) / stride + 1;
        CpuParallelSettings.ParallelForOrSerial(0, channels, (long)batch * channels * oH * oW * 9, c =>
        {
            int vw = VW;
            int rowLen = PaddedRowLength(oW, stride);
            int planeLen = (h + 2) * rowLen;
            var scratch = Scratch(planeLen * stride + vw);
#if NET5_0_OR_GREATER
            if (Fma.IsSupported && Avx.IsSupported && vw == 8)
            {
                Vector256<float> v0 = Vector256<float>.Zero, v1 = v0, v2 = v0, v3 = v0, v4 = v0, v5 = v0, v6 = v0, v7 = v0, v8 = v0;
                fixed (float* s = scratch)
                {
                    float* g = s + planeLen * stride;
                    new Span<float>(s, planeLen * stride).Clear();
                    for (int b = 0; b < batch; b++)
                    {
                        long p = (long)b * channels + c;
                        fixed (float* px = &x[p * h * wd])
                        fixed (float* pdy = &dy[p * oH * oW])
                        {
                            Pad(px, h, wd, stride, rowLen, s);
                            float* e = s, o = s + planeLen;
                            if (stride == 1)
                            {
                                for (int oh = 0; oh < oH; oh++)
                                {
                                    float* dyRow = pdy + oh * oW;
                                    float* r0 = e + oh * rowLen, r1 = r0 + rowLen, r2 = r1 + rowLen;
                                    int ow = 0;
                                    for (; ow + 8 <= oW; ow += 8)
                                    {
                                        var gv = Avx.LoadVector256(dyRow + ow);
                                        v0 = Avx.Add(v0, Avx.Multiply(gv, Avx.LoadVector256(r0 + ow)));
                                        v1 = Avx.Add(v1, Avx.Multiply(gv, Avx.LoadVector256(r0 + ow + 1)));
                                        v2 = Avx.Add(v2, Avx.Multiply(gv, Avx.LoadVector256(r0 + ow + 2)));
                                        v3 = Avx.Add(v3, Avx.Multiply(gv, Avx.LoadVector256(r1 + ow)));
                                        v4 = Avx.Add(v4, Avx.Multiply(gv, Avx.LoadVector256(r1 + ow + 1)));
                                        v5 = Avx.Add(v5, Avx.Multiply(gv, Avx.LoadVector256(r1 + ow + 2)));
                                        v6 = Avx.Add(v6, Avx.Multiply(gv, Avx.LoadVector256(r2 + ow)));
                                        v7 = Avx.Add(v7, Avx.Multiply(gv, Avx.LoadVector256(r2 + ow + 1)));
                                        v8 = Avx.Add(v8, Avx.Multiply(gv, Avx.LoadVector256(r2 + ow + 2)));
                                    }
                                    if (ow < oW)
                                    {
                                        for (int i = 0; i < 8; i++) g[i] = ow + i < oW ? dyRow[ow + i] : 0f;
                                        var gv = Avx.LoadVector256(g);
                                        v0 = Avx.Add(v0, Avx.Multiply(gv, Avx.LoadVector256(r0 + ow)));
                                        v1 = Avx.Add(v1, Avx.Multiply(gv, Avx.LoadVector256(r0 + ow + 1)));
                                        v2 = Avx.Add(v2, Avx.Multiply(gv, Avx.LoadVector256(r0 + ow + 2)));
                                        v3 = Avx.Add(v3, Avx.Multiply(gv, Avx.LoadVector256(r1 + ow)));
                                        v4 = Avx.Add(v4, Avx.Multiply(gv, Avx.LoadVector256(r1 + ow + 1)));
                                        v5 = Avx.Add(v5, Avx.Multiply(gv, Avx.LoadVector256(r1 + ow + 2)));
                                        v6 = Avx.Add(v6, Avx.Multiply(gv, Avx.LoadVector256(r2 + ow)));
                                        v7 = Avx.Add(v7, Avx.Multiply(gv, Avx.LoadVector256(r2 + ow + 1)));
                                        v8 = Avx.Add(v8, Avx.Multiply(gv, Avx.LoadVector256(r2 + ow + 2)));
                                    }
                                }
                            }
                            else
                            {
                                for (int oh = 0; oh < oH; oh++)
                                {
                                    float* dyRow = pdy + oh * oW;
                                    int rBase = 2 * oh * rowLen;
                                    for (int ow = 0; ow < oW; ow += 8)
                                    {
                                        Vector256<float> gv;
                                        if (ow + 8 <= oW) gv = Avx.LoadVector256(dyRow + ow);
                                        else
                                        {
                                            for (int i = 0; i < 8; i++) g[i] = ow + i < oW ? dyRow[ow + i] : 0f;
                                            gv = Avx.LoadVector256(g);
                                        }
                                        int r = rBase + ow;
                                        float* e0 = e + r, o0 = o + r, e1 = e0 + rowLen, o1 = o0 + rowLen, e2 = e1 + rowLen, o2 = o1 + rowLen;
                                        v0 = Avx.Add(v0, Avx.Multiply(gv, Avx.LoadVector256(e0)));
                                        v1 = Avx.Add(v1, Avx.Multiply(gv, Avx.LoadVector256(o0)));
                                        v2 = Avx.Add(v2, Avx.Multiply(gv, Avx.LoadVector256(e0 + 1)));
                                        v3 = Avx.Add(v3, Avx.Multiply(gv, Avx.LoadVector256(e1)));
                                        v4 = Avx.Add(v4, Avx.Multiply(gv, Avx.LoadVector256(o1)));
                                        v5 = Avx.Add(v5, Avx.Multiply(gv, Avx.LoadVector256(e1 + 1)));
                                        v6 = Avx.Add(v6, Avx.Multiply(gv, Avx.LoadVector256(e2)));
                                        v7 = Avx.Add(v7, Avx.Multiply(gv, Avx.LoadVector256(o2)));
                                        v8 = Avx.Add(v8, Avx.Multiply(gv, Avx.LoadVector256(e2 + 1)));
                                    }
                                }
                            }
                        }
                    }
                }
                int kIdx = c * 9;
                dw[kIdx] = Vector256.Sum(v0); dw[kIdx + 1] = Vector256.Sum(v1);
                dw[kIdx + 2] = Vector256.Sum(v2); dw[kIdx + 3] = Vector256.Sum(v3);
                dw[kIdx + 4] = Vector256.Sum(v4); dw[kIdx + 5] = Vector256.Sum(v5);
                dw[kIdx + 6] = Vector256.Sum(v6); dw[kIdx + 7] = Vector256.Sum(v7);
                dw[kIdx + 8] = Vector256.Sum(v8);
                return;
            }
#endif
            Vector<float> a0 = Vector<float>.Zero, a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0, a8 = a0;
            fixed (float* s = scratch)
            {
                float* g = s + planeLen * stride;   // the zero-padded tail chunk of a dy row
                new Span<float>(s, planeLen * stride).Clear();
                for (int b = 0; b < batch; b++)
                {
                    long p = (long)b * channels + c;
                    fixed (float* px = &x[p * h * wd])
                    fixed (float* pdy = &dy[p * oH * oW])
                    {
                        Pad(px, h, wd, stride, rowLen, s);
                        float* e = s, o = s + planeLen;
                        for (int oh = 0; oh < oH; oh++)
                        {
                            float* dyRow = pdy + oh * oW;
                            for (int ow = 0; ow < oW; ow += vw)
                            {
                                Vector<float> gv;
                                if (ow + vw <= oW) gv = *(Vector<float>*)(dyRow + ow);
                                else
                                {
                                    for (int i = 0; i < vw; i++) g[i] = ow + i < oW ? dyRow[ow + i] : 0f;
                                    gv = *(Vector<float>*)g;
                                }
                                if (stride == 1)
                                {
                                    float* r0 = e + oh * rowLen + ow, r1 = r0 + rowLen, r2 = r1 + rowLen;
                                    a0 += gv * *(Vector<float>*)r0; a1 += gv * *(Vector<float>*)(r0 + 1); a2 += gv * *(Vector<float>*)(r0 + 2);
                                    a3 += gv * *(Vector<float>*)r1; a4 += gv * *(Vector<float>*)(r1 + 1); a5 += gv * *(Vector<float>*)(r1 + 2);
                                    a6 += gv * *(Vector<float>*)r2; a7 += gv * *(Vector<float>*)(r2 + 1); a8 += gv * *(Vector<float>*)(r2 + 2);
                                }
                                else
                                {
                                    int r = 2 * oh * rowLen + ow;
                                    float* e0 = e + r, o0 = o + r, e1 = e0 + rowLen, o1 = o0 + rowLen, e2 = e1 + rowLen, o2 = o1 + rowLen;
                                    a0 += gv * *(Vector<float>*)e0; a1 += gv * *(Vector<float>*)o0; a2 += gv * *(Vector<float>*)(e0 + 1);
                                    a3 += gv * *(Vector<float>*)e1; a4 += gv * *(Vector<float>*)o1; a5 += gv * *(Vector<float>*)(e1 + 1);
                                    a6 += gv * *(Vector<float>*)e2; a7 += gv * *(Vector<float>*)o2; a8 += gv * *(Vector<float>*)(e2 + 1);
                                }
                            }
                        }
                    }
                }
            }
            int k = c * 9;
            dw[k] = Vector.Dot(a0, Vector<float>.One); dw[k + 1] = Vector.Dot(a1, Vector<float>.One);
            dw[k + 2] = Vector.Dot(a2, Vector<float>.One); dw[k + 3] = Vector.Dot(a3, Vector<float>.One);
            dw[k + 4] = Vector.Dot(a4, Vector<float>.One); dw[k + 5] = Vector.Dot(a5, Vector<float>.One);
            dw[k + 6] = Vector.Dot(a6, Vector<float>.One); dw[k + 7] = Vector.Dot(a7, Vector<float>.One);
            dw[k + 8] = Vector.Dot(a8, Vector<float>.One);
        }, deterministicSafe: true);
    }

    /// <summary>
    /// Copies plane src [h, wd] into scratch, whose border the caller has zeroed (this never writes it): stride 1 one plane P[r][c] = src[r - 1][c - 1]; stride 2
    /// its even columns E[r][j] = P[r][2j] then its odd columns O[r][j] = P[r][2j + 1], each (h + 2) x rowLen.
    /// </summary>
    private static void Pad([ReadOnlyOperand] float* src, int h, int wd, int stride, int rowLen, float* dst)
    {
        int planeLen = (h + 2) * rowLen;
        if (stride == 1)
        {
            for (int r = 0; r < h; r++)
                Buffer.MemoryCopy(src + r * wd, dst + (r + 1) * rowLen + 1, (long)wd * 4, (long)wd * 4);
            return;
        }
        float* odd = dst + planeLen;
        for (int r = 0; r < h; r++)
        {
            float* s = src + r * wd;
            float* ev = dst + (r + 1) * rowLen, od = odd + (r + 1) * rowLen;
            // P column c holds src column c - 1: even P columns 2j take src 2j - 1, odd ones 2j + 1 take src 2j.
            int j = 0;
#if NET5_0_OR_GREATER
            if (System.Runtime.Intrinsics.X86.Avx2.IsSupported)
            {
                // 16 source columns per pass: in-lane shuffles pick the even and odd columns of each 128-bit half, and a
                // 64-bit permute puts the halves in order.
                for (; 2 * j + 16 <= wd; j += 8)
                {
                    var a = System.Runtime.Intrinsics.X86.Avx.LoadVector256(s + 2 * j);
                    var b = System.Runtime.Intrinsics.X86.Avx.LoadVector256(s + 2 * j + 8);
                    var evens = System.Runtime.Intrinsics.X86.Avx.Shuffle(a, b, 0b10_00_10_00);
                    var odds = System.Runtime.Intrinsics.X86.Avx.Shuffle(a, b, 0b11_01_11_01);
                    evens = System.Runtime.Intrinsics.X86.Avx2.Permute4x64(evens.AsDouble(), 0b11_01_10_00).AsSingle();
                    odds = System.Runtime.Intrinsics.X86.Avx2.Permute4x64(odds.AsDouble(), 0b11_01_10_00).AsSingle();
                    System.Runtime.Intrinsics.X86.Avx.Store(od + j, evens);
                    System.Runtime.Intrinsics.X86.Avx.Store(ev + j + 1, odds);
                }
            }
#endif
            for (; 2 * j < wd; j++)
            {
                od[j] = s[2 * j];
                if (2 * j + 1 < wd) ev[j + 1] = s[2 * j + 1];
            }
        }
    }

    /// <summary>One plane's 3x3 product (kernel k) at the given stride from its padded scratch into y [oH, oW].</summary>
    private static void ConvPadded(float* s, int rowLen, int planeLen, int stride, float* k, float* y, int oH, int oW,
        Epilogue epi)
    {
        if (stride == 1)
        {
            Stride1FromPadded(s, rowLen, k, y, oH, oW, epi);
            return;
        }
        int vw = VW;
        float* tail = stackalloc float[vw];
        Vector<float> k0 = new(k[0]), k1 = new(k[1]), k2 = new(k[2]), k3 = new(k[3]), k4 = new(k[4]),
            k5 = new(k[5]), k6 = new(k[6]), k7 = new(k[7]), k8 = new(k[8]);
        float* e = s, o = s + planeLen;
        for (int oh = 0; oh < oH; oh++)
        {
            float* yRow = y + oh * oW;
            for (int ow = 0; ow < oW; ow += vw)
            {
                int r = 2 * oh * rowLen + ow;
                float* e0 = e + r, o0 = o + r, e1 = e0 + rowLen, o1 = o0 + rowLen, e2 = e1 + rowLen, o2 = o1 + rowLen;
                var acc = *(Vector<float>*)e0 * k0 + *(Vector<float>*)o0 * k1 + *(Vector<float>*)(e0 + 1) * k2
                    + *(Vector<float>*)e1 * k3 + *(Vector<float>*)o1 * k4 + *(Vector<float>*)(e1 + 1) * k5
                    + *(Vector<float>*)e2 * k6 + *(Vector<float>*)o2 * k7 + *(Vector<float>*)(e2 + 1) * k8;
                Store(epi.Apply(acc), yRow, ow, oW, tail);
            }
        }
    }

    /// <summary>Stride-1 3x3 product over a zero-bordered plane P (row length rowLen) into y [oH, oW].</summary>
    private static void Stride1FromPadded(float* p, int rowLen, float* k, float* y, int oH, int oW, Epilogue epi)
    {
#if NET5_0_OR_GREATER
        if (Fma.IsSupported && Avx.IsSupported && VW == 8 && !epi.IsOn)
        {
            var vk0 = Vector256.Create(k[0]); var vk1 = Vector256.Create(k[1]); var vk2 = Vector256.Create(k[2]);
            var vk3 = Vector256.Create(k[3]); var vk4 = Vector256.Create(k[4]); var vk5 = Vector256.Create(k[5]);
            var vk6 = Vector256.Create(k[6]); var vk7 = Vector256.Create(k[7]); var vk8 = Vector256.Create(k[8]);
            float* tail256 = stackalloc float[8];
            for (int oh = 0; oh < oH; oh++)
            {
                float* yRow = y + oh * oW;
                float* r0 = p + oh * rowLen, r1 = r0 + rowLen, r2 = r1 + rowLen;
                int ow = 0;
                for (; ow + 8 <= oW; ow += 8)
                {
                    var acc = Avx.Multiply(Avx.LoadVector256(r0 + ow), vk0);
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r0 + ow + 1), vk1));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r0 + ow + 2), vk2));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r1 + ow), vk3));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r1 + ow + 1), vk4));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r1 + ow + 2), vk5));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r2 + ow), vk6));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r2 + ow + 1), vk7));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r2 + ow + 2), vk8));
                    Avx.Store(yRow + ow, acc);
                }
                if (ow < oW)
                {
                    var acc = Avx.Multiply(Avx.LoadVector256(r0 + ow), vk0);
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r0 + ow + 1), vk1));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r0 + ow + 2), vk2));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r1 + ow), vk3));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r1 + ow + 1), vk4));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r1 + ow + 2), vk5));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r2 + ow), vk6));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r2 + ow + 1), vk7));
                    acc = Avx.Add(acc, Avx.Multiply(Avx.LoadVector256(r2 + ow + 2), vk8));
                    Avx.Store(tail256, acc);
                    for (int i = 0; ow + i < oW; i++) yRow[ow + i] = tail256[i];
                }
            }
            return;
        }
#endif
        int vw = VW;
        float* tail = stackalloc float[vw];
        Vector<float> k0 = new(k[0]), k1 = new(k[1]), k2 = new(k[2]), k3 = new(k[3]), k4 = new(k[4]),
            k5 = new(k[5]), k6 = new(k[6]), k7 = new(k[7]), k8 = new(k[8]);
        for (int oh = 0; oh < oH; oh++)
        {
            float* yRow = y + oh * oW;
            float* r0 = p + oh * rowLen, r1 = r0 + rowLen, r2 = r1 + rowLen;
            for (int ow = 0; ow < oW; ow += vw)
            {
                var acc = *(Vector<float>*)(r0 + ow) * k0 + *(Vector<float>*)(r0 + ow + 1) * k1 + *(Vector<float>*)(r0 + ow + 2) * k2
                    + *(Vector<float>*)(r1 + ow) * k3 + *(Vector<float>*)(r1 + ow + 1) * k4 + *(Vector<float>*)(r1 + ow + 2) * k5
                    + *(Vector<float>*)(r2 + ow) * k6 + *(Vector<float>*)(r2 + ow + 1) * k7 + *(Vector<float>*)(r2 + ow + 2) * k8;
                Store(epi.Apply(acc), yRow, ow, oW, tail);
            }
        }
    }

    /// <summary>
    /// One channel's batch-norm epilogue, clamp(v * Scale + Bias, Low, High), rounded as <see cref="NchwcBatchNorm"/>
    /// rounds it: a fused multiply-add where FMA is available, the product and the sum rounded separately otherwise, and
    /// the clamp with the bound first, so a NaN passes through. Every form stays in vector registers: the form without
    /// FMA (Arm64, x86 without FMA, .NET Framework) used to copy each vector to a new array, clamp its lanes one by one
    /// and build a vector from it, two heap allocations for every vector of outputs. Default: no epilogue.
    /// </summary>
    private readonly struct Epilogue
    {
        private readonly float _scale, _bias, _low, _high;
        private readonly bool _on;
        internal bool IsOn => _on;
#if NET5_0_OR_GREATER
        private readonly bool _fused;
#endif

        internal Epilogue(float scale, float bias, float low, float high)
        {
            _scale = scale; _bias = bias; _low = low; _high = high; _on = true;
#if NET5_0_OR_GREATER
            _fused = s_epilogueFma;
#endif
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal Vector<float> Apply(Vector<float> v)
        {
            if (!_on) return v;
#if NET5_0_OR_GREATER
            if (_fused)
            {
                if (Vector<float>.Count == 8)
                {
                    var r = Fma.MultiplyAdd(v.AsVector256(), Vector256.Create(_scale), Vector256.Create(_bias));
                    return Avx.Min(Vector256.Create(_high), Avx.Max(Vector256.Create(_low), r)).AsVector();
                }
                if (Vector<float>.Count == 4)
                {
                    var r = Fma.MultiplyAdd(v.AsVector128(), Vector128.Create(_scale), Vector128.Create(_bias));
                    return Sse.Min(Vector128.Create(_high), Sse.Max(Vector128.Create(_low), r)).AsVector();
                }
                return ApplyFusedLanes(v);
            }
#endif
            // v < low ? low : v, then v > high ? high : v, as NchwcBatchNorm's scalar clamp: a NaN fails both
            // comparisons and passes through, and a negative zero is kept.
            var low = new Vector<float>(_low);
            var high = new Vector<float>(_high);
            var unfused = v * new Vector<float>(_scale) + new Vector<float>(_bias);
            unfused = Vector.ConditionalSelect(Vector.LessThan(unfused, low), low, unfused);
            return Vector.ConditionalSelect(Vector.GreaterThan(unfused, high), high, unfused);
        }

#if NET5_0_OR_GREATER
        // FMA with a vector width that has no form above (16 lanes, when the runtime is told to prefer 512-bit vectors).
        // Not inlined: the lanes live on this frame, which a loop in the caller would otherwise grow every iteration.
        [MethodImpl(MethodImplOptions.NoInlining)]
        private Vector<float> ApplyFusedLanes(Vector<float> v)
        {
            Span<float> lanes = stackalloc float[Vector<float>.Count];
            v.CopyTo(lanes);
            for (int i = 0; i < lanes.Length; i++)
            {
                float r = MathF.FusedMultiplyAdd(lanes[i], _scale, _bias);
                if (r < _low) r = _low;
                if (r > _high) r = _high;
                lanes[i] = r;
            }
            return new Vector<float>(lanes);
        }
#endif
    }

    private static void Store(Vector<float> v, float* row, int ow, int oW, float* tail)
    {
        int vw = VW;
        if (ow + vw <= oW)
        {
            *(Vector<float>*)(row + ow) = v;
            return;
        }
        *(Vector<float>*)tail = v;
        for (int i = 0; ow + i < oW; i++) row[ow + i] = tail[i];
    }
}
