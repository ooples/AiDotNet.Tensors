// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET5_0_OR_GREATER
using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// 3x3, stride-1, padding-1 convolution (NCHW, float) of planes no larger than 2x2, the deep layers of a small-image
/// network (ResNet-18 on CIFAR at 1x1 and 2x2). On such a plane every (output pixel p, input pixel q) pair meets exactly
/// one tap, (q - p + 1), and the padding contributes nothing, so each pass is a few channel GEMMs over those pairs only:
/// <list type="bullet">
/// <item>forward: y[., ., p] = sum over q of X_q [N x C] W_tap [C x K];</item>
/// <item>input gradient: dx[., ., q] = sum over p of dY_p [N x K] W_tap^T [K x C];</item>
/// <item>weight gradient: dw[., ., tap] = sum over the pairs at that tap of dY_p^T [K x N] X_q [N x C].</item>
/// </list>
/// A 1x1 plane is its centre tap alone. The GEMMs (<see cref="WinogradF23.BlockGemm"/>) sum each dot product in runs of
/// sixteen added in order, and the pairs are added one after another, so a gradient over K = 512 channels rounds like a
/// sum of 48 terms where the general kernels round like 512 or 4608. Every element is the same sequence of operations
/// whatever the thread count.
/// </summary>
internal static unsafe class SmallPlaneConv3x3
{
    /// <summary>Output columns per job.</summary>
    private const int ColumnBlock = 64;

    /// <summary>Whether this kernel takes the 3x3 stride-1 padding-1 convolution of the given shape.</summary>
    internal static bool Applies(int batch, int inChannels, int outChannels, int height, int width, int kernelH,
        int kernelW, int strideH, int strideW, int padH, int padW, int dilationH, int dilationW)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported || DirectConvAvx2.SuppressedOnThisThread) return false;
        if (kernelH != 3 || kernelW != 3 || strideH != 1 || strideW != 1 || padH != 1 || padW != 1
            || dilationH != 1 || dilationW != 1) return false;
        if (height < 1 || width < 1 || height > 2 || width > 2 || batch <= 0) return false;
        if (inChannels <= 0 || outChannels <= 0 || inChannels % 8 != 0 || outChannels % 8 != 0) return false;
        // Packed weights (nine taps of C x K) and the packed operands stay addressable with int offsets: the weight
        // gradient packs one row per (pixel pair, image), (H W)^2 pairs, the other passes one per (pixel, image).
        long pairs = (long)height * width * height * width;
        return 9L * inChannels * outChannels <= Array.MaxLength
            && pairs * batch * Math.Max(inChannels, outChannels) <= Array.MaxLength;
    }

    // Tap index (row-major in the 3x3 kernel) joining output pixel p and input pixel q of a plane `width` wide.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int TapOf(int p, int q, int width)
        => (q / width - p / width + 1) * 3 + (q % width - p % width + 1);

    /// <summary>y [N, K, H, W] (=, or += when accumulate) = the convolution of x [N, C, H, W] with w [K, C, 3, 3].</summary>
    internal static void Forward([ReadOnlyOperand] float[] x, int xOff, [ReadOnlyOperand] float[] w, int wOff, float[] y, int yOff, bool accumulate,
        int batch, int inChannels, int height, int width, int outChannels)
        => Run(x, xOff, w, wOff, y, yOff, accumulate, batch, inChannels, height, width, outChannels, inputGradient: false);

    /// <summary>dx [N, C, H, W] (=, or += when accumulate) = the input gradient from dy [N, K, H, W] and w [K, C, 3, 3].</summary>
    internal static void BackwardInput(float[] dy, int dyOff, float[] w, int wOff, float[] dx, int dxOff, bool accumulate,
        int batch, int inChannels, int height, int width, int outChannels)
        => Run(dy, dyOff, w, wOff, dx, dxOff, accumulate, batch, outChannels, height, width, inChannels, inputGradient: true);

    // out[., ., p] = sum over q of in_q [N x cIn] B_tap(p, q) [cIn x cOut], B packed from w: the forward's
    // w[cOut][cIn][tap] (inputGradient false), or the input gradient's w[cIn][cOut][tap] (its forward weights) with the
    // pair's tap taken from q to p.
    private static void Run([ReadOnlyOperand] float[] input, int inOff, [ReadOnlyOperand] float[] w, int wOff, float[] output, int outOff, bool accumulate,
        int batch, int cIn, int height, int width, int cOut, bool inputGradient)
    {
        int hw = height * width;
        // Packed weights: b[tap][cIn][cOut]; a 1x1 plane needs only the centre tap.
        int taps = hw == 1 ? 1 : 9;
        long tapFloats = (long)cIn * cOut;
        float[] packed = ArrayPool<float>.Shared.Rent((int)(taps * tapFloats));
        // One [N x cOut] block per output pixel when the plane has more than one (the GEMM writes rows of cOut).
        float[]? block = hw == 1 ? null : ArrayPool<float>.Shared.Rent(hw * batch * cOut);
        try
        {
            PackWeights(w, wOff, packed, cIn, cOut, hw == 1, inputGradient);
            int columnJobs = (cOut + ColumnBlock - 1) / ColumnBlock;
            CpuParallelSettings.ParallelForOrSerial(0, columnJobs, (long)batch * hw * hw * cIn * cOut * 2,
                [MethodImpl(MethodImplOptions.AggressiveOptimization)] (job) =>
            {
                int j0 = job * ColumnBlock, cols = Math.Min(ColumnBlock, cOut - j0);
                fixed (float* ip = input, bp = packed, op = output, tp = block)
                {
                    for (int p = 0; p < hw; p++)
                    {
                        // hw == 1: straight into the output, whose rows are [cOut] per image.
                        float* c = hw == 1 ? op + outOff + j0 : tp + (long)p * batch * cOut + j0;
                        for (int q = 0; q < hw; q++)
                        {
                            int tap = hw == 1 ? 0 : inputGradient ? TapOf(q, p, width) : TapOf(p, q, width);
                            WinogradF23.BlockGemm(ip + inOff + q, cIn * hw, hw, bp + tap * tapFloats + j0, cOut, c, cOut,
                                batch, cIn, cols, accumulate: q > 0 || (hw == 1 && accumulate));
                        }
                    }
                    if (hw == 1) return;
                    // Scatter the pixel blocks into NCHW.
                    for (int n = 0; n < batch; n++)
                        for (int k = j0; k < j0 + cols; k++)
                        {
                            float* dst = op + outOff + ((long)n * cOut + k) * hw;
                            for (int p = 0; p < hw; p++)
                            {
                                float value = tp[((long)p * batch + n) * cOut + k];
                                dst[p] = accumulate ? dst[p] + value : value;
                            }
                        }
                }
            }, deterministicSafe: true);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(packed);
            if (block is not null) ArrayPool<float>.Shared.Return(block);
        }
    }

    // b[tap][cIn][cOut] (centreOnly: the centre tap alone, at tap 0) from the forward weights: w[cOut][cIn][3][3] for the
    // forward, w[cIn][cOut][3][3] for the input gradient (this pass's inputs are the forward's outputs).
    private static void PackWeights([ReadOnlyOperand] float[] w, int wOff, float[] b, int cIn, int cOut, bool centreOnly, bool inputGradient)
    {
        int outBlocks = cOut / 8;
        // Lane l reads output column 8 ob + l: forward w[o][i] at o * cIn * 9 + i * 9; input gradient w[i][o] at
        // i * cOut * 9 + o * 9.
        int laneStride = inputGradient ? 9 : cIn * 9;
        var lanes = Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7) * laneStride;
        long tapFloats = (long)cIn * cOut;
        CpuParallelSettings.ParallelForOrSerial(0, cIn, (long)cIn * cOut * (centreOnly ? 1 : 9),
            [MethodImpl(MethodImplOptions.AggressiveOptimization)] (ic) =>
        {
            fixed (float* wp = w, bp = b)
            {
                for (int ob = 0; ob < outBlocks; ob++)
                {
                    int o0 = ob * 8;
                    float* basePtr = wp + wOff + (inputGradient ? (long)ic * cOut * 9 + (long)o0 * 9 : (long)o0 * cIn * 9 + (long)ic * 9);
                    float* dst = bp + (long)ic * cOut + o0;
                    if (centreOnly)
                    {
                        Avx.Store(dst, Avx2.GatherVector256(basePtr + 4, lanes, 4));
                        continue;
                    }
                    for (int t = 0; t < 9; t++)
                        Avx.Store(dst + t * tapFloats, Avx2.GatherVector256(basePtr + t, lanes, 4));
                }
            }
        }, deterministicSafe: true);
    }

    /// <summary>
    /// dw [K, C, 3, 3] (=, or += when accumulate) = the weight gradient from x [N, C, H, W] and dy [N, K, H, W]. Taps no
    /// pair meets (all but the centre on a 1x1 plane) are zero.
    /// </summary>
    internal static void BackwardKernel(float[] x, int xOff, float[] dy, int dyOff, float[] dw, int dwOff, bool accumulate,
        int batch, int cIn, int height, int width, int cOut)
    {
        int hw = height * width;
        long tapFloats = (long)cOut * cIn;
        // Each tap's pairs (p, q), in a fixed order, become one GEMM whose depth runs over pair x image:
        // sums[tap] [K x C] = A_tap [K x (pairs N)] B_tap [(pairs N) x C], with A_tap's column (i, n) = dy[n][., p_i] and
        // B_tap's row (i, n) = x[n][., q_i], both packed (pair i of the tap's list).
        var tapFirstPair = new int[10];   // tap t owns pairs tapFirstPair[t] .. tapFirstPair[t + 1] - 1; read-only once the jobs start
        Span<int> pairP = stackalloc int[16], pairQ = stackalloc int[16];
        int pairs = 0, metMask = 0;
        for (int t = 0; t < 9; t++)
        {
            tapFirstPair[t] = pairs;
            for (int p = 0; p < hw; p++)
                for (int q = 0; q < hw; q++)
                    if (TapOf(p, q, width) == t)
                    {
                        pairP[pairs] = p; pairQ[pairs] = q; pairs++;
                        metMask |= 1 << t;
                    }
        }
        tapFirstPair[9] = pairs;
        int depthAll = pairs * batch;
        float[] packedA = ArrayPool<float>.Shared.Rent(cOut * depthAll);
        float[] packedB = ArrayPool<float>.Shared.Rent(depthAll * cIn);
        float[] sums = ArrayPool<float>.Shared.Rent((int)(9 * tapFloats));
        try
        {
            // A_tap blocks side by side within each row k: row k is [pairs N], the tap's columns from tapFirstPair[t] N.
            for (int k = 0; k < cOut; k++)
            {
                var aRow = packedA.AsSpan(k * depthAll, depthAll);
                for (int i = 0; i < pairs; i++)
                    for (int n = 0; n < batch; n++)
                        aRow[i * batch + n] = dy[dyOff + (n * cOut + k) * hw + pairP[i]];
            }
            for (int i = 0; i < pairs; i++)
                for (int n = 0; n < batch; n++)
                {
                    var bRow = packedB.AsSpan((i * batch + n) * cIn, cIn);
                    int src = xOff + n * cIn * hw + pairQ[i];
                    for (int c = 0; c < cIn; c++) bRow[c] = x[src + c * hw];
                }
            int columnJobs = (cIn + ColumnBlock - 1) / ColumnBlock;
            CpuParallelSettings.ParallelForOrSerial(0, columnJobs, (long)batch * hw * hw * cIn * cOut * 2,
                [MethodImpl(MethodImplOptions.AggressiveOptimization)] (job) =>
            {
                int j0 = job * ColumnBlock, cols = Math.Min(ColumnBlock, cIn - j0);
                fixed (float* ap = packedA, bp = packedB, sp = sums)
                {
                    for (int t = 0; t < 9; t++)
                    {
                        int d0 = tapFirstPair[t] * batch, depth = (tapFirstPair[t + 1] - tapFirstPair[t]) * batch;
                        if (depth == 0) continue;
                        WinogradF23.BlockGemm(ap + d0, depthAll, 1, bp + (long)d0 * cIn + j0, cIn,
                            sp + t * tapFloats + j0, cIn, cOut, depth, cols, accumulate: false);
                    }
                }
            }, deterministicSafe: true);
            // dw[k][c][t] from sums[t][k][c]: a written row is cleared first so the taps no pair meets are zero.
            CpuParallelSettings.ParallelForOrSerial(0, cOut, (long)cOut * cIn * 9, [MethodImpl(MethodImplOptions.AggressiveOptimization)] (k) =>
            {
                fixed (float* sp = sums, wp = dw)
                {
                    float* row = wp + dwOff + (long)k * cIn * 9;
                    if (!accumulate) new Span<float>(row, cIn * 9).Clear();
                    for (int t = 0; t < 9; t++)
                    {
                        if ((metMask & (1 << t)) == 0) continue;
                        float* src = sp + t * tapFloats + (long)k * cIn;
                        if (accumulate)
                            for (int c = 0; c < cIn; c++) row[c * 9 + t] += src[c];
                        else
                            for (int c = 0; c < cIn; c++) row[c * 9 + t] = src[c];
                    }
                }
            }, deterministicSafe: true);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(packedA);
            ArrayPool<float>.Shared.Return(packedB);
            ArrayPool<float>.Shared.Return(sums);
        }
    }
}
#endif
