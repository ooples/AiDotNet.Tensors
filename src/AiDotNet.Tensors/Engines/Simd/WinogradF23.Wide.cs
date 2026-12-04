// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET5_0_OR_GREATER
using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines.Simd;

// Wide layers on few patches, the batch-wide weight gradient and the 512-bit GEMM tile. None changes what a sum adds or
// in which order: every product is the same FP32 product and every dot product still sums DepthChunk terms at a time in
// registers, each run added to the stored partial in depth order, so the accuracy of the patch-blocked form holds.
internal static unsafe partial class WinogradF23
{
    /// <summary>Whether the GEMMs run the 512-bit tile (8 rows x 32 columns): the runtime accelerates 512-bit vectors here.
    /// Each output sums the same products in the same order as on the 256-bit tile, so the results are the same bits.</summary>
    private static bool UseGemm512 =>
#if NET9_0_OR_GREATER
        SimdGemm.UseVector512Direct;
#else
        false;
#endif

    /// <summary>Most patches (batch x 2x2 tiles) the few-patch forward takes.</summary>
    internal const int FewMaxPatches = 128;

    /// <summary>Fewest input and output channels the few-patch forward takes: narrower, U is small enough to stream.</summary>
    internal const int FewMinChannels = 128;

    /// <summary>Input channels per transformed-weight slab of the few-patch forward: a multiple of
    /// <see cref="DepthChunk"/>, so each slab's GEMM adds whole register runs in the order the patch-blocked GEMM adds
    /// them.</summary>
    private const int FewSlabChannels = 64;

    /// <summary>
    /// Whether the forward or input gradient runs in the few-patch form: at most <see cref="FewMaxPatches"/> patches over
    /// layers at least <see cref="FewMinChannels"/> wide whose output channels fill whole panels. There the transformed
    /// weights U (16 C K floats, 16.8 MB at 512 -> 512) are used by a few dozen patch rows each, so writing U whole and
    /// reading it back cost more than the multiplies; the few-patch form transforms each job's weights a slab at a time
    /// in its own cache and splits the work by output channels. ResNet-18 at batch 8, four threads, Ryzen 7 5825U (AVX2),
    /// forward / input gradient against the patch-blocked form with U unpacked: 512 -> 512 on 4x4 planes (32 patches)
    /// 3.0 / 3.1 ms against 7.4 / 6.2; 256 -> 256 on 8x8 (128 patches) about a fifth faster than through packed U.
    /// </summary>
    internal static bool UsesFewPatches(int batch, int cIn, int cOut, int height, int width)
    {
        long patches = (long)batch * ((height + Tile - 1) / Tile) * ((width + Tile - 1) / Tile);
        return patches <= FewMaxPatches && Math.Min(cIn, cOut) >= FewMinChannels && cOut % PanelColumns == 0;
    }

    // The few-patch form of Run: V [16][patches][cIn] for the batch (one job per image), then one job per panel of kb
    // output channels: the panel's weights a slab of FewSlabChannels input channels at a time (staged by transposes,
    // transformed into slab [16][cb][kb]), each slab multiplied into the job's M [16][patches][kb], then the output
    // transform.
    private static void RunFewPatches([ReadOnlyOperand] float[] x, int xOff, [ReadOnlyOperand] float[] w, int wOff, float[] y, int yOff, bool accumulate,
        int batch, int cIn, int height, int width, int cOut, bool inputGradient, int kb)
    {
        int tilesH = (height + Tile - 1) / Tile, tilesW = (width + Tile - 1) / Tile, tiles = tilesH * tilesW;
        int patches = batch * tiles, hw = height * width;
        int padW = tilesW * Tile + 2, outW = tilesW * Tile;
        int inTileFloats = (tilesH * Tile + 2) * padW * 8;
        long vStride = PointStride(patches, cIn);
        int vLength = (int)(Points * vStride);
        float[] v = ArrayPool<float>.Shared.Rent(vLength);
        try
        {
            CpuParallelSettings.ParallelForOrSerial(0, batch, (long)batch * hw * cIn * 8,
                [MethodImpl(MethodImplOptions.AggressiveOptimization)] (n) =>
            {
                float[] tb = ThreadBuffer(ref t_blockTile, inTileFloats);
                try
                {
                    fixed (float* xp = x, vp = v, tp = tb)
                    {
                        var d = stackalloc Vector256<float>[16];
                        var t = stackalloc Vector256<float>[16];
                        TransformInputBand(xp + xOff, vp, vStride, n * tiles, patches, cIn, n, 0, tilesH, tilesW, cIn,
                            height, width, tp, d, t);
                    }
                }
                finally
                {
                    ReleaseThreadBuffer(tb, inTileFloats);
                }
            }, deterministicSafe: true);

            int cb = FewSlabChannels, groups = kb / 8;
            long slabPoint = (long)cb * kb;
            int slabFloats = (int)(Points * slabPoint), stageFloats = 9 * cb * kb;
            long mPoint = (long)patches * kb + PointPad;
            int mFloats = (int)(Points * mPoint);
            int bandFloats = tilesH * Tile * outW * 8;
            int scratchFloats = slabFloats + stageFloats;
            int tileFloats = bandFloats + 64;
            CpuParallelSettings.ParallelForOrSerial(0, cOut / kb, (long)batch * hw * cIn * cOut * 4,
                [MethodImpl(MethodImplOptions.AggressiveOptimization)] (job) =>
            {
                int k0 = job * kb;
                float[] mb = ThreadBuffer(ref t_blockM, mFloats);
                float[] sb = ThreadBuffer(ref t_blockV, scratchFloats);
                float[] tb = ThreadBuffer(ref t_blockTile, tileFloats);
                try
                {
                    fixed (float* vp = v, wp = w, yp = y, mp = mb, sp = sb, tp = tb)
                    {
                        float* slab = sp, stage = sp + slabFloats;
                        var g = stackalloc Vector256<float>[9];
                        var t = stackalloc Vector256<float>[16];
                        var uu = stackalloc Vector256<float>[16];
                        for (int c0 = 0; c0 < cIn; c0 += cb)
                        {
                            int cCount = Math.Min(cb, cIn - c0);
                            StageWeights(wp + wOff, stage, k0, groups, c0, cCount, cb, cIn, cOut, inputGradient);
                            for (int c = 0; c < cCount; c++)
                                for (int grp = 0; grp < groups; grp++)
                                    TransformStagedTaps(stage + (grp * cb * 9 + c * 9) * 8, slab + c * kb + grp * 8, slabPoint,
                                        g, t, uu);
                            for (int xi = 0; xi < Points; xi++)
                                BlockGemm(vp + xi * vStride + c0, cIn, 1, slab + xi * slabPoint, kb, mp + xi * mPoint, kb,
                                    patches, cCount, kb, accumulate: c0 != 0);
                        }
                        // Output transform, as Run's: eight output channels at a time through a whole-image band.
                        float* tmp = tp + bandFloats;
                        for (int n = 0; n < batch; n++)
                            for (int grp = 0; grp < groups; grp++)
                            {
                                for (int th = 0; th < tilesH; th++)
                                    for (int tw = 0; tw < tilesW; tw++)
                                    {
                                        float* src = mp + (long)(n * tiles + th * tilesW + tw) * kb + grp * 8;
                                        for (int xi = 0; xi < Points; xi++) uu[xi] = Avx.LoadVector256(src + xi * mPoint);
                                        for (int j = 0; j < 4; j++) OutputTransform(uu, j, 4, t, j, 4);
                                        for (int a = 0; a < 2; a++) OutputTransform(t, a * 4, 1, uu, a * 2, 1);
                                        float* dst = tp + (th * Tile * outW + tw * Tile) * 8;
                                        Avx.Store(dst, uu[0]);
                                        Avx.Store(dst + 8, uu[1]);
                                        Avx.Store(dst + outW * 8, uu[2]);
                                        Avx.Store(dst + outW * 8 + 8, uu[3]);
                                    }
                                StoreOutputRows(tp, outW, yp + yOff + ((long)n * cOut + k0 + grp * 8) * hw, 0, height, width,
                                    hw, accumulate, tmp);
                            }
                    }
                }
                finally
                {
                    ReleaseThreadBuffer(mb, mFloats);
                    ReleaseThreadBuffer(sb, scratchFloats);
                    ReleaseThreadBuffer(tb, tileFloats);
                }
            }, deterministicSafe: true);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(v);
        }
    }

    // stage [groups][cb][9][8]: the 3x3 taps of input channels c0..c0+cCount (a multiple of 8) for output channels
    // k0..k0+8 groups, eight output channels per vector. Forward w is [cOut][cIn][3][3]: an output channel's taps for the
    // slab are 9 cCount consecutive floats, so 8x8 transposes move them. Input gradient: w is [cIn][cOut][3][3], read
    // turned 180 degrees (tap e of the staged row is the stored tap 8 - e).
    private static void StageWeights([ReadOnlyOperand] float* w, float* stage, int k0, int groups, int c0, int cCount, int cb, int cIn,
        int cOut, bool inputGradient)
    {
        for (int grp = 0; grp < groups; grp++)
        {
            float* dst = stage + grp * cb * 9 * 8;
            int kh = k0 + grp * 8;
            if (!inputGradient)
            {
                float* src = w + (long)kh * cIn * 9 + (long)c0 * 9;
                for (int chunk = 0; chunk < cCount * 9 / 8; chunk++)
                    Transpose8x8(src + chunk * 8, (long)cIn * 9, dst + chunk * 64, 8);
            }
            else
            {
                // Eight output channels' taps are 72 consecutive floats [8][9]: taps 0..7 transpose into rows 8..1
                // (written upwards: tap e lands at row 8 - e), tap 8 into row 0.
                for (int c = 0; c < cCount; c++)
                {
                    float* src = w + (long)(c0 + c) * cOut * 9 + (long)kh * 9;
                    float* rows = dst + c * 72;
                    Transpose8x8(src, 9, rows + 64, -8);
                    for (int l = 0; l < 8; l++) rows[l] = src[l * 9 + 8];
                }
            }
        }
    }

    // TransformWeightBlock on staged taps (taps [9][8]): the same operations in the same order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void TransformStagedTaps(float* taps, float* dst, long pointStride, Vector256<float>* g,
        Vector256<float>* t, Vector256<float>* uu)
    {
        for (int e = 0; e < 9; e++) g[e] = Avx.LoadVector256(taps + e * 8);
        for (int j = 0; j < 3; j++) KernelTransform(g, j, 3, t, j, 3);
        for (int i = 0; i < 4; i++) KernelTransform(t, i * 3, 1, uu, i * 4, 1);
        for (int xi = 0; xi < Points; xi++) Avx.Store(dst + xi * pointStride, uu[xi]);
    }

    /// <summary>Most floats the batch-wide weight gradient holds (V and D together): 2^24, 64 MiB.</summary>
    internal const long MaxBatchWideFloats = 1L << 24;

    /// <summary>Fewest input and output channels the batch-wide weight gradient takes.</summary>
    internal const int BatchWideMinChannels = 128;

    /// <summary>
    /// Whether the weight gradient runs batch-wide: V and D for the whole batch, then one GEMM per transformed point and
    /// panel of input channels over every patch, with no partials. The patch-blocked form adds each 32-patch job's
    /// D^T V into a partial of 16 C K floats, so with C K large against the patches a job owns it spends its time
    /// streaming the partial (and with one job, as at 512 -> 512 on 4x4 planes at batch 8, runs on one thread).
    /// Batch-wide sums each weight's patches in DepthChunk runs added in order, as one job of the patch-blocked form
    /// does, rather than in per-split partials. ResNet-18 at batch 8, four threads, Ryzen 7 5825U, batch-wide against
    /// patch-blocked: 256 -> 256 on 8x8 2.5 ms against 4.8; 128 -> 128 on 16x16 the same (2.8). Narrower layers stay
    /// patch-blocked (64 -> 64 on 32x32 ran 1.5x slower batch-wide).
    /// </summary>
    internal static bool UsesBatchWideWeightGradient(int batch, int cIn, int cOut, int height, int width)
    {
        long patches = (long)batch * ((height + Tile - 1) / Tile) * ((width + Tile - 1) / Tile);
        long workspace = Points * (patches * ((long)cIn + cOut) + 2L * PointPad);
        return Math.Min(cIn, cOut) >= BatchWideMinChannels && workspace <= MaxBatchWideFloats;
    }

    // dw [K, C, 3, 3] (=, or += when accumulate) batch-wide: V [16][C panels][patches][panel] and D [16][patches][K] for
    // the batch (one job per image), then per block of output channels and panel of input channels M_xi = D_xi^T V_xi
    // with every patch in one sum and the weight transform of that block.
    private static void BackwardKernelBatchWide(float[] x, int xOff, float[] dy, int dyOff, float[] dw, int dwOff,
        bool accumulate, int batch, int cIn, int height, int width, int cOut)
    {
        int kb = PanelColumns;
        int tilesH = (height + Tile - 1) / Tile, tilesW = (width + Tile - 1) / Tile, tiles = tilesH * tilesW;
        int patches = batch * tiles;
        int padW = tilesW * Tile + 2;
        int tileFloats = Math.Max((tilesH * Tile + 2) * padW * 8, tilesH * Tile * tilesW * Tile * 8);
        long vStride = PointStride(patches, cIn), dStride = PointStride(patches, cOut);
        float[] v = ArrayPool<float>.Shared.Rent((int)(Points * vStride));
        float[]? d = null;
        try
        {
            float[] dBuffer = d = ArrayPool<float>.Shared.Rent((int)(Points * dStride));
            CpuParallelSettings.ParallelForOrSerial(0, batch, (long)batch * height * width * (cIn + cOut) * 8,
                [MethodImpl(MethodImplOptions.AggressiveOptimization)] (n) =>
            {
                float[] tb = ThreadBuffer(ref t_blockTile, tileFloats);
                try
                {
                    fixed (float* xp = x, gp = dy, vp = v, dp = dBuffer, tp = tb)
                    {
                        var r = stackalloc Vector256<float>[16];
                        var t = stackalloc Vector256<float>[16];
                        TransformInputBand(xp + xOff, vp, vStride, n * tiles, patches, kb, n, 0, tilesH, tilesW, cIn, height,
                            width, tp, r, t);
                        TransformOutputGradientBand(gp + dyOff, dp + (long)n * tiles * cOut, dStride, n, 0, tilesH, tilesW,
                            cOut, height, width, tp, r, t);
                    }
                }
                finally
                {
                    ReleaseThreadBuffer(tb, tileFloats);
                }
            }, deterministicSafe: true);
            // One task per block of output channels and panel of input channels: its 16 points' GEMMs into a local
            // M [16][rows][panel] that stays in the core's cache, then G^T M G straight into dw (a whole-layer M is
            // 16 C K floats, 16 MiB at 512 -> 512, written once and read back).
            int panels = (cIn + kb - 1) / kb, rowBlocks = (cOut + WeightGradientRowBlock - 1) / WeightGradientRowBlock;
            long lStride = (long)WeightGradientRowBlock * kb + PointPad;
            int lFloats = (int)(Points * lStride);
            CpuParallelSettings.ParallelForOrSerial(0, rowBlocks * panels, (long)patches * cIn * cOut * Points * 2,
                [MethodImpl(MethodImplOptions.AggressiveOptimization)] (task) =>
            {
                int o0 = task / panels * WeightGradientRowBlock, rows = Math.Min(WeightGradientRowBlock, cOut - o0);
                int j = task % panels * kb, columns = PanelWidth(j, cIn, kb);
                float[] lb = ThreadBuffer(ref t_blockM, lFloats);
                try
                {
                    fixed (float* vp = v, dp = dBuffer, lp = lb, wp = dw)
                    {
                        // M_xi [rows x panel] = D_xi^T [rows x patches] V_xi panel [patches x panel].
                        for (int xi = 0; xi < Points; xi++)
                            BlockGemm(dp + xi * dStride + o0, 1, cOut, vp + xi * vStride + (long)j * patches, columns,
                                lp + xi * lStride, columns, rows, patches, columns, accumulate: false);
                        var mm = stackalloc Vector256<float>[16];
                        var t = stackalloc Vector256<float>[12];
                        var r = stackalloc Vector256<float>[9];
                        float* lanes = stackalloc float[72];
                        for (int o = 0; o < rows; o++)
                            for (int i0 = 0; i0 < columns; i0 += 8)
                            {
                                SumAndTransformGradientBlock(lp + (long)o * columns + i0, 1, 0, lStride, mm, t, r, lanes);
                                float* dst = wp + dwOff + ((long)(o0 + o) * cIn + j + i0) * 9;
                                for (int l = 0; l < 8; l++)
                                    for (int e = 0; e < 9; e++)
                                    {
                                        float value = lanes[e * 8 + l];
                                        if (accumulate) dst[l * 9 + e] += value;
                                        else dst[l * 9 + e] = value;
                                    }
                            }
                    }
                }
                finally
                {
                    ReleaseThreadBuffer(lb, lFloats);
                }
            }, deterministicSafe: true);
        }
        finally
        {
            if (d is not null) ArrayPool<float>.Shared.Return(d);
            ArrayPool<float>.Shared.Return(v);
        }
    }

    /// <summary>Output channels per task of the batch-wide weight gradient: its local M (16 points x 64 rows x a panel)
    /// is 64-128 KiB.</summary>
    private const int WeightGradientRowBlock = 64;

#if NET9_0_OR_GREATER
    // BlockGemm on the 512-bit registers: eight rows x 32 columns per register tile (sixteen accumulators, two loads and
    // eight broadcasts per depth step), then a 16-column tail, then the 256-bit tile for an 8-column tail. The same
    // DepthChunk runs added in the same order as BlockGemm256, so the same bits.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BlockGemm512([ReadOnlyOperand] float* a, int aRow, int aStep, float* b, int ldb, float* c, int ldc, int rows,
        int depth, int cols, bool accumulate)
    {
        int j = 0;
        for (; j + 32 <= cols; j += 32)
            for (int i = 0; i < rows; i += 8)
            {
                int live = Math.Min(8, rows - i);
                // Rows past `live` alias row 0: computed but never stored.
                float* a0 = a + (long)i * aRow;
                float* a1 = live > 1 ? a0 + 1L * aRow : a0, a2 = live > 2 ? a0 + 2L * aRow : a0;
                float* a3 = live > 3 ? a0 + 3L * aRow : a0, a4 = live > 4 ? a0 + 4L * aRow : a0;
                float* a5 = live > 5 ? a0 + 5L * aRow : a0, a6 = live > 6 ? a0 + 6L * aRow : a0;
                float* a7 = live > 7 ? a0 + 7L * aRow : a0;
                float* c0 = c + (long)i * ldc + j;
                for (int k0 = 0; k0 < depth; k0 += DepthChunk)
                {
                    int k1 = Math.Min(depth, k0 + DepthChunk);
                    Vector512<float> s00 = default, s01 = default, s10 = default, s11 = default;
                    Vector512<float> s20 = default, s21 = default, s30 = default, s31 = default;
                    Vector512<float> s40 = default, s41 = default, s50 = default, s51 = default;
                    Vector512<float> s60 = default, s61 = default, s70 = default, s71 = default;
                    float* bk = b + (long)k0 * ldb + j;
                    long ka = (long)k0 * aStep;
                    for (int k = k0; k < k1; k++, bk += ldb, ka += aStep)
                    {
                        var b0 = Vector512.Load(bk); var b1 = Vector512.Load(bk + 16);
                        var g = Vector512.Create(a0[ka]);
                        s00 = Vector512.FusedMultiplyAdd(g, b0, s00); s01 = Vector512.FusedMultiplyAdd(g, b1, s01);
                        g = Vector512.Create(a1[ka]);
                        s10 = Vector512.FusedMultiplyAdd(g, b0, s10); s11 = Vector512.FusedMultiplyAdd(g, b1, s11);
                        g = Vector512.Create(a2[ka]);
                        s20 = Vector512.FusedMultiplyAdd(g, b0, s20); s21 = Vector512.FusedMultiplyAdd(g, b1, s21);
                        g = Vector512.Create(a3[ka]);
                        s30 = Vector512.FusedMultiplyAdd(g, b0, s30); s31 = Vector512.FusedMultiplyAdd(g, b1, s31);
                        g = Vector512.Create(a4[ka]);
                        s40 = Vector512.FusedMultiplyAdd(g, b0, s40); s41 = Vector512.FusedMultiplyAdd(g, b1, s41);
                        g = Vector512.Create(a5[ka]);
                        s50 = Vector512.FusedMultiplyAdd(g, b0, s50); s51 = Vector512.FusedMultiplyAdd(g, b1, s51);
                        g = Vector512.Create(a6[ka]);
                        s60 = Vector512.FusedMultiplyAdd(g, b0, s60); s61 = Vector512.FusedMultiplyAdd(g, b1, s61);
                        g = Vector512.Create(a7[ka]);
                        s70 = Vector512.FusedMultiplyAdd(g, b0, s70); s71 = Vector512.FusedMultiplyAdd(g, b1, s71);
                    }
                    bool add = accumulate || k0 > 0;
                    Put512(c0, s00, s01, add);
                    if (live > 1) Put512(c0 + 1L * ldc, s10, s11, add);
                    if (live > 2) Put512(c0 + 2L * ldc, s20, s21, add);
                    if (live > 3) Put512(c0 + 3L * ldc, s30, s31, add);
                    if (live > 4) Put512(c0 + 4L * ldc, s40, s41, add);
                    if (live > 5) Put512(c0 + 5L * ldc, s50, s51, add);
                    if (live > 6) Put512(c0 + 6L * ldc, s60, s61, add);
                    if (live > 7) Put512(c0 + 7L * ldc, s70, s71, add);
                }
            }
        for (; j + 16 <= cols; j += 16)
            for (int i = 0; i < rows; i++)
            {
                float* ai = a + (long)i * aRow;
                float* ci = c + (long)i * ldc + j;
                for (int k0 = 0; k0 < depth; k0 += DepthChunk)
                {
                    int k1 = Math.Min(depth, k0 + DepthChunk);
                    var s0 = Vector512<float>.Zero;
                    float* bk = b + (long)k0 * ldb + j;
                    for (int k = k0; k < k1; k++, bk += ldb)
                        s0 = Vector512.FusedMultiplyAdd(Vector512.Create(ai[(long)k * aStep]), Vector512.Load(bk), s0);
                    (accumulate || k0 > 0 ? Vector512.Load(ci) + s0 : s0).Store(ci);
                }
            }
        if (j < cols) BlockGemm256(a, aRow, aStep, b + j, ldb, c + j, ldc, rows, depth, cols - j, accumulate);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Put512(float* c, Vector512<float> s0, Vector512<float> s1, bool add)
    {
        if (add)
        {
            s0 = Vector512.Load(c) + s0;
            s1 = Vector512.Load(c + 16) + s1;
        }
        s0.Store(c);
        s1.Store(c + 16);
    }
#endif
}
#endif
