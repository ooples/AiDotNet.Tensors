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
/// 3x3, stride-1, padding-1 convolution (NCHW, float) as Winograd F(2x2, 3x3): each 2x2 output tile is
/// A^T [ (G g G^T) . (B^T d B) ] A over its 4x4 input patch d, 16 multiplies per tile and channel pair against the direct
/// form's 36. Its transforms hold only 0, +-1 and +-1/2, so they add little rounding, and each output sums 16 channel
/// dot products in place of one over C x 9 taps. Against an exact reference its FP32 error is below a direct sum's and
/// PyTorch's CPU kernel's (ResNet-18 layers, relative L2 error, this / PyTorch: forward 0.3-0.4, input gradient 0.8-0.9,
/// weight gradient 0.1-0.15). F(4x4, 3x3), whose transforms scale by up to 8 and 1/24, ran about a fifth faster but 4-11
/// times PyTorch's error, and was removed for it.
/// <para>
/// Patch-blocked: one job takes a band of an image's tile rows, or whole images when an image has fewer than
/// <see cref="BlockPatches"/> patches, transforms it into V [16][patches][C] (eight channels a vector), multiplies by the
/// transformed weights U [16][C][K] into M [16][patches][K] and transforms M back into the output rows, with V and M in
/// the core's cache throughout. The multiplies sum each dot product in runs of <see cref="DepthChunk"/> channels added
/// in order, so its rounding grows with C / 16 + 16 terms rather than C. The input gradient is this forward of dY with the
/// kernel turned 180 degrees and its channel axes swapped; the weight gradient is the forward's adjoint. Every output
/// element is the same sequence of operations whatever the thread count.
/// </para>
/// <para>
/// One thread on an i7-13850HX (AVX2), against PyTorch 2.x's oneDNN kernel, forward / input gradient / weight gradient in
/// ms: 64 -> 64 on 32x32 planes at batch 32, 12.5 / 12.5 / 12.4 against 16.2 / 15.4 / 16.1; 128 -> 128 on 16x16,
/// 12.2 / 12.1 / 11.3 against 17.0 / 16.1 / 15.2; 512 -> 512 on 4x4, 16.6 / 16.2 / 17.7 against 20.9 / 17.6 / 18.7.
/// </para>
/// </summary>
internal static unsafe partial class WinogradF23
{
    private const int Alpha = 4;              // patch side
    private const int Points = Alpha * Alpha; // 16 transformed points
    private const int Tile = 2;               // output tile side

    /// <summary>Patches per job (whole tile rows, at least one): 48 fills the GEMMs' six- and eight-row register tiles,
    /// where 32 left a third of the last six-row tile computed and discarded (ResNet-18 at batch 8, four threads, Ryzen 7
    /// 5825U: forward and input gradient 3-5% faster on 64 -> 64 at 32x32 and 128 -> 128 at 16x16).</summary>
    private const int BlockPatches = 48;

    /// <summary>Patches per job of the split weight gradient. Its GEMMs take the patches as depth, not rows, so the
    /// register-tile argument for <see cref="BlockPatches"/> does not apply; 32 keeps the partial boundaries (and so
    /// the rounding) the weight gradient has always had.</summary>
    private const int WeightGradientBlockPatches = 32;

    /// <summary>Channels each register accumulator sums before it is added to the stored partial.</summary>
    private const int DepthChunk = 16;

    /// <summary>Most partial weight gradients: the count depends on the shape alone (not the thread count), so every
    /// host sums the same partials in the same order.</summary>
    private const int WeightGradientSplits = 8;

    /// <summary>Most floats the partial weight gradients hold together (32 MiB, not counting each point's padding) when
    /// there is more than one: a 512 -> 512
    /// layer's partial is 4.2M floats, so it runs two splits rather than eight. It bounds the split count, not the
    /// single partial every weight gradient needs (16 points x K x C, 64 MiB at 1024 -> 1024): that one is the
    /// transformed gradient itself, the same size as the transformed weights the forward holds.</summary>
    private const long MaxPartialFloats = 1L << 23;

    /// <summary>The weight gradient's partials for a shape: at most <see cref="WeightGradientSplits"/>, one per job at
    /// most, and within <see cref="MaxPartialFloats"/>.</summary>
    private static int WeightGradientPartials(int jobs, int inChannels, int outChannels)
    {
        // Unpadded: the point padding (16 floats a point) must not cost a 512 -> 512 layer its second split.
        long partial = (long)Points * outChannels * inChannels;
        return (int)Math.Max(1, Math.Min(Math.Min(jobs, WeightGradientSplits), MaxPartialFloats / partial));
    }

    /// <summary>
    /// Floats between consecutive points of a V, M or D block past its patches x channels: a whole number of 4 KiB pages
    /// (32 patches x 64 channels) would put a patch's 16 points in one L1 set, more than its ways, so each point starts a
    /// cache line further along.
    /// </summary>
    private const int PointPad = 16;

    /// <summary>Floats between the points of a block of <paramref name="patches"/> x <paramref name="channels"/>.</summary>
    private static long PointStride(int patches, int channels) => (long)patches * channels + PointPad;

    [ThreadStatic] private static float[]? t_blockV;
    [ThreadStatic] private static float[]? t_blockM;
    [ThreadStatic] private static float[]? t_blockTile;

    /// <summary>Largest scratch a worker keeps between calls (16 MiB): a wider block (a plane thousands of tiles wide)
    /// is rented for the job and returned, so one unusual convolution does not pin its scratch to every worker.</summary>
    private const int CachedScratchFloats = 1 << 22;

    private static float[] ThreadBuffer(ref float[]? slot, int length)
    {
        if (length > CachedScratchFloats) return ArrayPool<float>.Shared.Rent(length);
        var s = slot;
        if (s is null || s.Length < length) slot = s = new float[length];
        return s;
    }

    private static void ReleaseThreadBuffer(float[] buffer, int length)
    {
        if (length > CachedScratchFloats) ArrayPool<float>.Shared.Return(buffer);
    }

    /// <summary>Whether U, a job's V and M blocks and the weight gradient's partials stay addressable with int offsets
    /// (a job holds up to max(<see cref="BlockPatches"/>, a row of tiles) patches).</summary>
    internal static bool Fits(int inChannels, int outChannels, int width)
    {
        long channels = Math.Max(inChannels, outChannels);
        long jobPatches = Math.Max(BlockPatches, (width + Tile - 1) / Tile);
        return (long)Points * PointStride(inChannels, outChannels) <= Array.MaxLength
               && Points * (jobPatches * channels + PointPad) <= Array.MaxLength;
    }

    /// <summary>y [N, K, H, W] (=, or += when accumulate) = the 3x3 padding-1 convolution of x [N, C, H, W] with w [K, C, 3, 3].</summary>
    internal static void Forward([ReadOnlyOperand] float[] x, int xOff, [ReadOnlyOperand] float[] w, int wOff, float[] y, int yOff, bool accumulate,
        int batch, int inChannels, int height, int width, int outChannels)
        => Run(x, xOff, w, wOff, y, yOff, accumulate, batch, inChannels, height, width, outChannels, inputGradient: false);

    /// <summary>dx [N, C, H, W] (=, or += when accumulate) = the input gradient of that convolution from dy [N, K, H, W]
    /// and the forward weights w [K, C, 3, 3].</summary>
    internal static void BackwardInput(float[] dy, int dyOff, float[] w, int wOff, float[] dx, int dxOff, bool accumulate,
        int batch, int inChannels, int height, int width, int outChannels)
        => Run(dy, dyOff, w, wOff, dx, dxOff, accumulate, batch, outChannels, height, width, inChannels, inputGradient: true);

    /// <summary>
    /// How the patches split into jobs: a job is a band of <see cref="BandRows"/> tile rows of one image or, when a whole
    /// image has fewer than <see cref="BlockPatches"/> patches, <see cref="Images"/> whole images (so a job still runs
    /// enough patches to pay for streaming U through the cache).
    /// </summary>
    private readonly struct Blocking
    {
        public readonly int TilesH, TilesW, BandRows, Bands, Images, Jobs, MaxPatches;

        public Blocking(int batch, int height, int width, int blockPatches = BlockPatches)
        {
            TilesH = (height + Tile - 1) / Tile;
            TilesW = (width + Tile - 1) / Tile;
            int tiles = TilesH * TilesW;
            BandRows = Math.Max(1, Math.Min(TilesH, blockPatches / TilesW));
            Bands = (TilesH + BandRows - 1) / BandRows;
            Images = Bands == 1 ? Math.Max(1, Math.Min(batch, blockPatches / tiles)) : 1;
            Jobs = Bands == 1 ? (batch + Images - 1) / Images : batch * Bands;
            MaxPatches = Images * BandRows * TilesW;
        }

        // Images n0..n1 and tile rows r0..r1 of each.
        public void Job(int job, int batch, out int n0, out int n1, out int r0, out int r1)
        {
            if (Bands == 1)
            {
                n0 = job * Images; n1 = Math.Min(batch, n0 + Images); r0 = 0; r1 = TilesH;
                return;
            }
            n0 = job / Bands; n1 = n0 + 1;
            r0 = (job - n0 * Bands) * BandRows; r1 = Math.Min(TilesH, r0 + BandRows);
        }
    }

    // A convolution with cIn input and cOut output channels. inputGradient: w is [cIn][cOut][3][3] (the forward weights,
    // whose output channels are this pass's inputs) and is read turned 180 degrees; otherwise [cOut][cIn][3][3].
    private static void Run([ReadOnlyOperand] float[] x, int xOff, [ReadOnlyOperand] float[] w, int wOff, float[] y, int yOff, bool accumulate,
        int batch, int cIn, int height, int width, int cOut, bool inputGradient)
    {
        int panelColumns = PanelColumns;
        if (UsesFewPatches(batch, cIn, cOut, height, width))
        {
            RunFewPatches(x, xOff, w, wOff, y, yOff, accumulate, batch, cIn, height, width, cOut, inputGradient, panelColumns);
            return;
        }
        var blocking = new Blocking(batch, height, width);
        int tilesW = blocking.TilesW, bandRows = blocking.BandRows;
        int padW = tilesW * Tile + 2, outW = tilesW * Tile;
        int inTileFloats = (bandRows * Tile + 2) * padW * 8, outTileFloats = bandRows * Tile * outW * 8;
        int hw = height * width;
        long uStride = PointStride(cIn, cOut);
        // Fewer patch jobs than workers (a small batch of small planes): each also splits its output channels into
        // column groups. Every output element sums the same products in the same order whatever its group, so the
        // result does not depend on the split.
        int columnGroups = ColumnGroups(blocking.Jobs, cOut);
        int groupColumns = ((cOut + panelColumns - 1) / panelColumns + columnGroups - 1) / columnGroups * panelColumns;
        float[] u = ArrayPool<float>.Shared.Rent((int)(Points * uStride));
        try
        {
            TransformWeights(w, wOff, u, uStride, cIn, cOut, inputGradient, panelColumns);
            CpuParallelSettings.ParallelForOrSerial(0, blocking.Jobs * columnGroups, (long)batch * hw * cIn * cOut * 4,
                [MethodImpl(MethodImplOptions.AggressiveOptimization)] (task) =>
            {
                int job = task / columnGroups, k0 = task % columnGroups * groupColumns;
                int k1 = Math.Min(cOut, k0 + groupColumns);
                if (k0 >= k1) return;
                blocking.Job(job, batch, out int n0, out int n1, out int r0, out int r1);
                int imagePatches = (r1 - r0) * tilesW, patches = (n1 - n0) * imagePatches;
                int vLength = (int)(Points * PointStride(blocking.MaxPatches, cIn));
                int mLength = (int)(Points * PointStride(blocking.MaxPatches, cOut));
                int tLength = Math.Max(inTileFloats, outTileFloats + 64);
                float[] vb = ThreadBuffer(ref t_blockV, vLength), mb = ThreadBuffer(ref t_blockM, mLength);
                float[] tb = ThreadBuffer(ref t_blockTile, tLength);
                try
                {
                fixed (float* xp = x, up = u, yp = y, vp = vb, mp = mb, tp = tb)
                {
                    var d = stackalloc Vector256<float>[16];
                    var t = stackalloc Vector256<float>[16];
                    long vStride = PointStride(patches, cIn), mStride = PointStride(patches, cOut);
                    for (int n = n0; n < n1; n++)
                        TransformInputBand(xp + xOff, vp, vStride, (n - n0) * imagePatches, patches, cIn, n, r0, r1, tilesW,
                            cIn, height, width, tp, d, t);
                    for (int xi = 0; xi < Points; xi++)
                        for (int j = k0; j < k1; j += panelColumns)
                        {
                            int panel = PanelWidth(j, cOut, panelColumns);
                            BlockGemm(vp + xi * vStride, cIn, 1, up + xi * uStride + (long)j * cIn, panel,
                                mp + xi * mStride + j, cOut, patches, cIn, panel, accumulate: false);
                        }
                    // Output transform: rows t[a, j] = A^T m[., j] (2 x 4); columns r[a, b] = t[a, .] A (2 x 2).
                    float* tmp = tp + outTileFloats;
                    int rowLo = r0 * Tile, rowHi = Math.Min(height, r1 * Tile);
                    for (int n = n0; n < n1; n++)
                    {
                        float* mImage = mp + (long)(n - n0) * imagePatches * cOut;
                        for (int kb = k0 / 8; kb < k1 / 8; kb++)
                        {
                            for (int th = 0; th < r1 - r0; th++)
                                for (int tw = 0; tw < tilesW; tw++)
                                {
                                    float* src = mImage + (long)(th * tilesW + tw) * cOut + kb * 8;
                                    for (int xi = 0; xi < Points; xi++) d[xi] = Avx.LoadVector256(src + xi * mStride);
                                    for (int j = 0; j < 4; j++) OutputTransform(d, j, 4, t, j, 4);
                                    for (int a = 0; a < 2; a++) OutputTransform(t, a * 4, 1, d, a * 2, 1);
                                    float* dst = tp + (th * Tile * outW + tw * Tile) * 8;
                                    Avx.Store(dst, d[0]);
                                    Avx.Store(dst + 8, d[1]);
                                    Avx.Store(dst + outW * 8, d[2]);
                                    Avx.Store(dst + outW * 8 + 8, d[3]);
                                }
                            StoreOutputRows(tp, outW, yp + yOff + ((long)n * cOut + kb * 8) * hw, rowLo,
                                rowHi, width, hw, accumulate, tmp);
                        }
                    }
                }
                }
                finally
                {
                    ReleaseThreadBuffer(vb, vLength);
                    ReleaseThreadBuffer(mb, mLength);
                    ReleaseThreadBuffer(tb, tLength);
                }
            }, deterministicSafe: true);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(u);
        }
    }

    /// <summary>Output-channel groups per patch job: enough that the jobs reach the worker count, each at least 32
    /// channels wide (a narrower GEMM no longer pays for its share of the repeated input transform).</summary>
    private static int ColumnGroups(int jobs, int cOut)
    {
        int workers = Math.Max(1, CpuParallelSettings.MaxDegreeOfParallelism);
        if (jobs >= workers) return 1;
        return Math.Max(1, Math.Min((workers + jobs - 1) / jobs, cOut / 32));
    }

    /// <summary>
    /// dw [K, C, 3, 3] (=, or += when accumulate) = the weight gradient of that convolution from x [N, C, H, W] and
    /// dy [N, K, H, W]: dw = G^T [ sum over patches of (B^T d B) . (A dy_tile A^T) ] G. Each of a fixed number of splits
    /// takes a run of bands, transforms each band's V and D and adds D_xi^T V_xi into its own partial; the weight transform
    /// sums the partials in order.
    /// </summary>
    internal static void BackwardKernel(float[] x, int xOff, float[] dy, int dyOff, float[] dw, int dwOff, bool accumulate,
        int batch, int cIn, int height, int width, int cOut)
    {
        if (UsesBatchWideWeightGradient(batch, cIn, cOut, height, width))
        {
            BackwardKernelBatchWide(x, xOff, dy, dyOff, dw, dwOff, accumulate, batch, cIn, height, width, cOut);
            return;
        }
        var blocking = new Blocking(batch, height, width, WeightGradientBlockPatches);
        int tilesW = blocking.TilesW, bandRows = blocking.BandRows;
        int splits = WeightGradientPartials(blocking.Jobs, cIn, cOut);
        int padW = tilesW * Tile + 2;
        int tileFloats = Math.Max((bandRows * Tile + 2) * padW * 8, bandRows * Tile * tilesW * Tile * 8);
        long mStride = PointStride(cOut, cIn), partialFloats = Points * mStride;
        float[] m = ArrayPool<float>.Shared.Rent((int)(splits * partialFloats));
        try
        {
            CpuParallelSettings.ParallelForOrSerial(0, splits, (long)batch * height * width * cIn * cOut * 4,
                [MethodImpl(MethodImplOptions.AggressiveOptimization)] (split) =>
            {
                int first = (int)((long)split * blocking.Jobs / splits);
                int last = (int)((long)(split + 1) * blocking.Jobs / splits);
                int vLength = (int)(Points * PointStride(blocking.MaxPatches, cIn));
                int mLength = (int)(Points * PointStride(blocking.MaxPatches, cOut));
                float[] vb = ThreadBuffer(ref t_blockV, vLength), db = ThreadBuffer(ref t_blockM, mLength);
                float[] tb = ThreadBuffer(ref t_blockTile, tileFloats);
                int tLength = tileFloats;
                try
                {
                fixed (float* xp = x, gp = dy, mp = m, vp = vb, dp = db, tp = tb)
                {
                    var d = stackalloc Vector256<float>[16];
                    var t = stackalloc Vector256<float>[16];
                    float* mSplit = mp + split * partialFloats;
                    for (int job = first; job < last; job++)
                    {
                        blocking.Job(job, batch, out int n0, out int n1, out int r0, out int r1);
                        int imagePatches = (r1 - r0) * tilesW, patches = (n1 - n0) * imagePatches;
                        long vStride = PointStride(patches, cIn), dStride = PointStride(patches, cOut);
                        for (int n = n0; n < n1; n++)
                        {
                            long local = (long)(n - n0) * imagePatches;
                            TransformInputBand(xp + xOff, vp, vStride, (int)local, patches, cIn, n, r0, r1, tilesW, cIn,
                                height, width, tp, d, t);
                            TransformOutputGradientBand(gp + dyOff, dp + local * cOut, dStride, n, r0, r1, tilesW, cOut,
                                height, width, tp, d, t);
                        }
                        // M_xi [cOut x cIn] (+)= D_xi^T [cOut x patches] V_xi [patches x cIn].
                        for (int xi = 0; xi < Points; xi++)
                            BlockGemm(dp + xi * dStride, 1, cOut, vp + xi * vStride, cIn, mSplit + xi * mStride, cIn,
                                cOut, patches, cIn, accumulate: job != first);
                    }
                }
                }
                finally
                {
                    ReleaseThreadBuffer(vb, vLength);
                    ReleaseThreadBuffer(db, mLength);
                    ReleaseThreadBuffer(tb, tLength);
                }
            }, deterministicSafe: true);
            TransformWeightGradient(m, splits, partialFloats, mStride, dw, dwOff, accumulate, cIn, cOut);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(m);
        }
    }

    /// <summary>
    /// Columns per panel of a packed GEMM operand (U, and the batch-wide weight gradient's V): the register tile's width,
    /// 32 where the 512-bit tile runs and 16 otherwise. The GEMM reads a panel's rows back to back, so they cover every
    /// L1 set; rows a whole layer apart (cOut floats, U unpacked) put a 16-column panel of a 256- or 512-wide layer in two
    /// to four sets, and the panel missed L1 on every row tile (ResNet-18's 512 -> 512 forward on 4x4 planes at batch 8,
    /// four threads, Ryzen 7 5825U: the GEMMs' summed thread time 12.1 ms unpacked, 6.0 packed).
    /// </summary>
    private static int PanelColumns => UseGemm512 ? 32 : 16;

    /// <summary>Columns of the panel starting at channel <paramref name="j"/> (a multiple of
    /// <paramref name="panelColumns"/>): the panel width, or what remains of <paramref name="channels"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int PanelWidth(int j, int channels, int panelColumns) => Math.Min(panelColumns, channels - j);

    /// <summary>Input channels per staged slab of <see cref="TransformWeights"/>.</summary>
    private const int WeightStageChannels = 16;

    // U [16][cOut panels][cIn][panel width] = G g G^T per (input channel, output channel), eight output channels per
    // vector. One job per panel, its input channels in order, so each point's panel rows fill whole cache lines in
    // sequence; the taps are staged by 8x8 transposes (StageWeights) a slab of input channels at a time rather than
    // gathered one channel at a time across eight weight rows.
    private static void TransformWeights([ReadOnlyOperand] float[] w, int wOff, float[] u, long uStride, int cIn, int cOut, bool inputGradient,
        int panelColumns)
    {
        int panels = (cOut + panelColumns - 1) / panelColumns;
        CpuParallelSettings.ParallelForOrSerial(0, panels, (long)cIn * cOut * 40, [MethodImpl(MethodImplOptions.AggressiveOptimization)] (panel) =>
        {
            var g = stackalloc Vector256<float>[9];
            var t = stackalloc Vector256<float>[16];
            var uu = stackalloc Vector256<float>[16];
            const int cb = WeightStageChannels;
            float* stage = stackalloc float[9 * cb * 32];
            int j0 = panel * panelColumns, width = PanelWidth(j0, cOut, panelColumns), groups = width / 8;
            fixed (float* wp = w)
            fixed (float* up = u)
            {
                float* panelBase = up + (long)j0 * cIn;
                for (int c0 = 0; c0 < cIn; c0 += cb)
                {
                    int cCount = Math.Min(cb, cIn - c0);
                    StageWeights(wp + wOff, stage, j0, groups, c0, cCount, cb, cIn, cOut, inputGradient);
                    for (int c = 0; c < cCount; c++)
                        for (int grp = 0; grp < groups; grp++)
                            TransformStagedTaps(stage + (grp * cb * 9 + c * 9) * 8, panelBase + (long)(c0 + c) * width + grp * 8,
                                uStride, g, t, uu);
                }
            }
        }, deterministicSafe: true);
    }
    // G (4 x 3) = [1 0 0; 1/2 1/2 1/2; 1/2 -1/2 1/2; 0 0 1] applied to src[s + r * ss], written to dst[o + r * os].
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void KernelTransform(Vector256<float>* src, int s, int ss, Vector256<float>* dst, int o, int os)
    {
        var a = src[s]; var b = src[s + ss]; var c = src[s + 2 * ss];
        var half = Vector256.Create(0.5f);
        var ac = Avx.Add(a, c);
        dst[o] = a;
        dst[o + os] = Avx.Multiply(Avx.Add(ac, b), half);
        dst[o + 2 * os] = Avx.Multiply(Avx.Subtract(ac, b), half);
        dst[o + 3 * os] = c;
    }

    // V [16][patches][cIn] for tile rows r0..r1 of image n, whose first patch is the block's firstPatch: eight channels at
    // a time through a padded band of the image (tp holds (r1 - r0) * 2 + 2 rows of tilesW * 2 + 2 eight-channel
    // columns). Each point's block is stored in panels of panelColumns channels, [panel][patches][panel width]; a
    // panelColumns of cIn or more is the plain [patches][cIn].
    private static void TransformInputBand([ReadOnlyOperand] float* x, float* v, long vStride, int firstPatch, int patches, int panelColumns,
        int n, int r0, int r1, int tilesW, int cIn, int height, int width, float* tp, Vector256<float>* d,
        Vector256<float>* t)
    {
        int padW = tilesW * Tile + 2, hw = height * width;
        int firstRow = r0 * Tile - 1;                       // input row of the band's padded row 0
        int bandPadRows = (r1 - r0) * Tile + 2;
        int rightPadCols = padW - 1 - width;
        // Zero only the border cells (out-of-bounds rows + left/right padding columns) once before the
        // channel-block loop; ToBlocked overwrites all interior [1..width] columns on every cb iteration.
        for (int pr = 0; pr < bandPadRows; pr++)
        {
            int h = firstRow + pr;
            float* rowPtr = tp + pr * padW * 8;
            if (h < 0 || h >= height)
            {
                new Span<float>(rowPtr, padW * 8).Clear();
            }
            else
            {
                new Span<float>(rowPtr, 8).Clear();
                if (rightPadCols > 0)
                    new Span<float>(rowPtr + (width + 1) * 8, rightPadCols * 8).Clear();
            }
        }
        for (int cb = 0; cb < cIn / 8; cb++)
        {
            float* planes = x + ((long)n * cIn + cb * 8) * hw;
            for (int pr = 0; pr < bandPadRows; pr++)
            {
                int h = firstRow + pr;
                if (h < 0 || h >= height) continue;
                ToBlocked(planes + h * width, hw, width, tp + (pr * padW + 1) * 8);
            }
            int c = cb * 8, j0 = c - c % panelColumns, panel = Math.Min(panelColumns, cIn - j0);
            float* column = v + (long)j0 * patches + (c - j0) + (long)firstPatch * panel;
            for (int th = 0; th < r1 - r0; th++)
                for (int tw = 0; tw < tilesW; tw++)
                {
                    TransformInputTile(tp + (th * Tile * padW + tw * Tile) * 8, padW, d, t,
                        column + (long)(th * tilesW + tw) * panel, vStride);
                }
        }
    }

    // One 4x4 input tile of eight channels (blocked rows padW x 8 floats from src) to its 16 transformed points,
    // stored vStride apart from dst.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void TransformInputTile(float* src, int padW, Vector256<float>* d, Vector256<float>* t, float* dst,
        long vStride)
    {
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 4; c++)
                d[r * 4 + c] = Avx.LoadVector256(src + (r * padW + c) * 8);
        // Columns: t[., j] = B^T d[., j]; rows: V[i, .] = t[i, .] B.
        for (int j = 0; j < 4; j++) InputTransform(d, j, 4, t, j, 4);
        for (int i = 0; i < 4; i++) InputTransform(t, i * 4, 1, d, i * 4, 1);
        for (int xi = 0; xi < Points; xi++) Avx.Store(dst + xi * vStride, d[xi]);
    }

    // B^T = [1 0 -1 0; 0 1 1 0; 0 -1 1 0; 0 1 0 -1] applied to src[s + r * ss], written to dst[o + r * os].
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void InputTransform(Vector256<float>* src, int s, int ss, Vector256<float>* dst, int o, int os)
    {
        var d0 = src[s]; var d1 = src[s + ss]; var d2 = src[s + 2 * ss]; var d3 = src[s + 3 * ss];
        dst[o] = Avx.Subtract(d0, d2);
        dst[o + os] = Avx.Add(d1, d2);
        dst[o + 2 * os] = Avx.Subtract(d2, d1);
        dst[o + 3 * os] = Avx.Subtract(d1, d3);
    }

    // A^T = [1 1 1 0; 0 1 -1 -1] applied to src[s + r * ss], written as two to dst[o + r * os].
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void OutputTransform(Vector256<float>* src, int s, int ss, Vector256<float>* dst, int o, int os)
    {
        var m0 = src[s]; var m1 = src[s + ss]; var m2 = src[s + 2 * ss]; var m3 = src[s + 3 * ss];
        dst[o] = Avx.Add(Avx.Add(m0, m1), m2);
        dst[o + os] = Avx.Subtract(Avx.Subtract(m1, m2), m3);
    }

    // D [16][patches][cOut] = A t A^T for tile rows r0..r1 of image n, t the 2x2 output-gradient tiles (zero past the
    // plane); tp holds (r1 - r0) * 2 rows of tilesW * 2 eight-channel columns.
    private static void TransformOutputGradientBand(float* dy, float* dPoints, long dStride, int n, int r0, int r1,
        int tilesW, int cOut, int height, int width, float* tp, Vector256<float>* g, Vector256<float>* t)
    {
        int outW = tilesW * Tile, hw = height * width;
        int rowLo = r0 * Tile, rowHi = Math.Min(height, r1 * Tile);
        int bandRows = (r1 - r0) * Tile;
        int validRows = Math.Max(0, rowHi - rowLo);
        // Zero only trailing out-of-bounds rows/columns once before the channel-block loop;
        // ToBlocked overwrites all [0..validRows) x [0..width) cells on every kb iteration.
        if (outW > width)
        {
            int rightPadFloats = (outW - width) * 8;
            for (int pr = 0; pr < validRows; pr++)
                new Span<float>(tp + (pr * outW + width) * 8, rightPadFloats).Clear();
        }
        if (validRows < bandRows)
        {
            new Span<float>(tp + validRows * outW * 8, (bandRows - validRows) * outW * 8).Clear();
        }
        var r = stackalloc Vector256<float>[16];
        for (int kb = 0; kb < cOut / 8; kb++)
        {
            float* planes = dy + ((long)n * cOut + kb * 8) * hw;
            for (int h = rowLo; h < rowHi; h++) ToBlocked(planes + h * width, hw, width, tp + (h - rowLo) * outW * 8);
            for (int th = 0; th < r1 - r0; th++)
                for (int tw = 0; tw < tilesW; tw++)
                {
                    float* src = tp + (th * Tile * outW + tw * Tile) * 8;
                    g[0] = Avx.LoadVector256(src);
                    g[1] = Avx.LoadVector256(src + 8);
                    g[2] = Avx.LoadVector256(src + outW * 8);
                    g[3] = Avx.LoadVector256(src + outW * 8 + 8);
                    // Columns: t[., b] = A g[., b] (4 x 2); rows: r[i, .] = t[i, .] A^T (4 x 4).
                    for (int b = 0; b < 2; b++) GradientTransform(g, b, 2, t, b, 2);
                    for (int i = 0; i < 4; i++) GradientTransform(t, i * 2, 1, r, i * 4, 1);
                    float* dst = dPoints + (long)(th * tilesW + tw) * cOut + kb * 8;
                    for (int xi = 0; xi < Points; xi++) Avx.Store(dst + xi * dStride, r[xi]);
                }
        }
    }

    // A (4 x 2) = [1 0; 1 1; 1 -1; 0 -1] applied to src[s], src[s + ss], written as four to dst[o + r * os].
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GradientTransform(Vector256<float>* src, int s, int ss, Vector256<float>* dst, int o, int os)
    {
        var r0 = src[s]; var r1 = src[s + ss];
        dst[o] = r0;
        dst[o + os] = Avx.Add(r0, r1);
        dst[o + 2 * os] = Avx.Subtract(r0, r1);
        dst[o + 3 * os] = Avx.Subtract(Vector256<float>.Zero, r1);
    }

    // dw[o][i] (3 x 3) = G^T M[., o, i] G, eight input channels per vector; one job per output channel. M is the sum of
    // `partials` blocks partialStride floats apart, added in order as they load.
    private static void TransformWeightGradient(float[] m, int partials, long partialStride, long pointStride, float[] dw,
        int dwOff, bool accumulate, int cIn, int cOut)
    {
        CpuParallelSettings.ParallelForOrSerial(0, cOut, (long)cOut * cIn * 24, [MethodImpl(MethodImplOptions.AggressiveOptimization)] (o) =>
        {
            var mm = stackalloc Vector256<float>[16];
            var t = stackalloc Vector256<float>[12];
            var r = stackalloc Vector256<float>[9];
            float* lanes = stackalloc float[72];
            fixed (float* mp = m)
            fixed (float* wp = dw)
            {
                for (int i0 = 0; i0 < cIn; i0 += 8)
                {
                    SumAndTransformGradientBlock(mp + (long)o * cIn + i0, partials, partialStride, pointStride, mm, t, r, lanes);
                    float* dst = wp + dwOff + ((long)o * cIn + i0) * 9;
                    for (int l = 0; l < 8; l++)
                        for (int e = 0; e < 9; e++)
                        {
                            float value = lanes[e * 8 + l];
                            if (accumulate) dst[l * 9 + e] += value;
                            else dst[l * 9 + e] = value;
                        }
                }
            }
        }, deterministicSafe: true);
    }

    // Eight input channels' 16 transformed-gradient points (src, pointStride apart), summed over the partials
    // (partialStride apart) in order, to their 3x3 weight gradients: lanes[e * 8 + l] is tap e of channel l.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SumAndTransformGradientBlock(float* src, int partials, long partialStride, long pointStride,
        Vector256<float>* mm, Vector256<float>* t, Vector256<float>* r, float* lanes)
    {
        for (int xi = 0; xi < Points; xi++) mm[xi] = Avx.LoadVector256(src + xi * pointStride);
        for (int s = 1; s < partials; s++)
        {
            float* part = src + s * partialStride;
            for (int xi = 0; xi < Points; xi++) mm[xi] = Avx.Add(mm[xi], Avx.LoadVector256(part + xi * pointStride));
        }
        // Columns: t[., j] = G^T mm[., j] (3 x 4); rows: r[a, .] = t[a, .] G (3 x 3).
        for (int j = 0; j < 4; j++) KernelGradientTransform(mm, j, 4, t, j, 4);
        for (int a = 0; a < 3; a++) KernelGradientTransform(t, a * 4, 1, r, a * 3, 1);
        for (int e = 0; e < 9; e++) Avx.Store(lanes + e * 8, r[e]);
    }

    // G^T (3 x 4) = [1 1/2 1/2 0; 0 1/2 -1/2 0; 0 1/2 1/2 1] applied to src[s + r * ss], written as three to dst[o + r * os].
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void KernelGradientTransform(Vector256<float>* src, int s, int ss, Vector256<float>* dst, int o, int os)
    {
        var m0 = src[s]; var m1 = src[s + ss]; var m2 = src[s + 2 * ss]; var m3 = src[s + 3 * ss];
        var half = Vector256.Create(0.5f);
        var p = Avx.Multiply(Avx.Add(m1, m2), half);
        dst[o] = Avx.Add(m0, p);
        dst[o + os] = Avx.Multiply(Avx.Subtract(m1, m2), half);
        dst[o + 2 * os] = Avx.Add(p, m3);
    }

    // c [rows x cols] (=, or += when accumulate) = a [rows x depth] b [depth x cols], b and c row-major (ldb and ldc floats
    // between rows), cols a multiple of eight; a's element (i, k) at a[i * aRow + k * aStep]. Six rows x 16 columns per register tile (twelve
    // accumulators, two loads and six broadcasts per depth step: fifteen of the sixteen AVX registers), one 16-column
    // panel of b at a time across every row so the panel stays in L1. The registers sum DepthChunk steps at a time and
    // each run is added to c in order. Rows past the last multiple of six alias row 0 and are never stored.
    internal static void BlockGemm([ReadOnlyOperand] float* a, int aRow, int aStep, float* b, int ldb, float* c, int ldc, int rows,
        int depth, int cols, bool accumulate)
    {
#if NET9_0_OR_GREATER
        if (UseGemm512 && cols >= 16)
        {
            BlockGemm512(a, aRow, aStep, b, ldb, c, ldc, rows, depth, cols, accumulate);
            return;
        }
#endif
        BlockGemm256(a, aRow, aStep, b, ldb, c, ldc, rows, depth, cols, accumulate);
    }

    // BlockGemm on the 256-bit registers.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BlockGemm256([ReadOnlyOperand] float* a, int aRow, int aStep, float* b, int ldb, float* c, int ldc, int rows,
        int depth, int cols, bool accumulate)
    {
        int wide = cols & ~15;
        for (int j = 0; j < wide; j += 16)
            for (int i = 0; i < rows; i += 6)
            {
                int live = Math.Min(6, rows - i);
                float* a0 = a + (long)i * aRow;
                float* c0 = c + (long)i * ldc + j;
                float* a1 = live > 1 ? a0 + 1L * aRow : a0;
                float* c1 = c0 + 1L * ldc;
                float* a2 = live > 2 ? a0 + 2L * aRow : a0;
                float* c2 = c0 + 2L * ldc;
                float* a3 = live > 3 ? a0 + 3L * aRow : a0;
                float* c3 = c0 + 3L * ldc;
                float* a4 = live > 4 ? a0 + 4L * aRow : a0;
                float* c4 = c0 + 4L * ldc;
                float* a5 = live > 5 ? a0 + 5L * aRow : a0;
                float* c5 = c0 + 5L * ldc;
                for (int k0 = 0; k0 < depth; k0 += DepthChunk)
                {
                    int k1 = Math.Min(depth, k0 + DepthChunk);
                    Vector256<float> s00 = Vector256<float>.Zero, s01 = Vector256<float>.Zero, s10 = Vector256<float>.Zero, s11 = Vector256<float>.Zero, s20 = Vector256<float>.Zero, s21 = Vector256<float>.Zero, s30 = Vector256<float>.Zero, s31 = Vector256<float>.Zero, s40 = Vector256<float>.Zero, s41 = Vector256<float>.Zero, s50 = Vector256<float>.Zero, s51 = Vector256<float>.Zero;
                    float* bk = b + (long)k0 * ldb + j;
                    long ka = (long)k0 * aStep;
                    for (int k = k0; k < k1; k++, bk += ldb, ka += aStep)
                    {
                        var b0 = Avx.LoadVector256(bk); var b1 = Avx.LoadVector256(bk + 8);
                        var g0 = Vector256.Create(a0[ka]);
                        s00 = Fma.MultiplyAdd(g0, b0, s00); s01 = Fma.MultiplyAdd(g0, b1, s01);
                        var g1 = Vector256.Create(a1[ka]);
                        s10 = Fma.MultiplyAdd(g1, b0, s10); s11 = Fma.MultiplyAdd(g1, b1, s11);
                        var g2 = Vector256.Create(a2[ka]);
                        s20 = Fma.MultiplyAdd(g2, b0, s20); s21 = Fma.MultiplyAdd(g2, b1, s21);
                        var g3 = Vector256.Create(a3[ka]);
                        s30 = Fma.MultiplyAdd(g3, b0, s30); s31 = Fma.MultiplyAdd(g3, b1, s31);
                        var g4 = Vector256.Create(a4[ka]);
                        s40 = Fma.MultiplyAdd(g4, b0, s40); s41 = Fma.MultiplyAdd(g4, b1, s41);
                        var g5 = Vector256.Create(a5[ka]);
                        s50 = Fma.MultiplyAdd(g5, b0, s50); s51 = Fma.MultiplyAdd(g5, b1, s51);
                    }
                    bool add = accumulate || k0 > 0;
                    Put(c0, s00, s01, add);
                    if (live > 1) Put(c1, s10, s11, add);
                    if (live > 2) Put(c2, s20, s21, add);
                    if (live > 3) Put(c3, s30, s31, add);
                    if (live > 4) Put(c4, s40, s41, add);
                    if (live > 5) Put(c5, s50, s51, add);
                }
            }
        for (int j = wide; j < cols; j += 8)
            for (int i = 0; i < rows; i++)
            {
                float* ai = a + (long)i * aRow;
                float* ci = c + (long)i * ldc + j;
                for (int k0 = 0; k0 < depth; k0 += DepthChunk)
                {
                    int k1 = Math.Min(depth, k0 + DepthChunk);
                    var s0 = Vector256<float>.Zero;
                    float* bk = b + (long)k0 * ldb + j;
                    for (int k = k0; k < k1; k++, bk += ldb)
                        s0 = Fma.MultiplyAdd(Vector256.Create(ai[(long)k * aStep]), Avx.LoadVector256(bk), s0);
                    Avx.Store(ci, accumulate || k0 > 0 ? Avx.Add(Avx.LoadVector256(ci), s0) : s0);
                }
            }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Put(float* c, Vector256<float> s0, Vector256<float> s1, bool add)
    {
        if (add)
        {
            s0 = Avx.Add(Avx.LoadVector256(c), s0);
            s1 = Avx.Add(Avx.LoadVector256(c + 8), s1);
        }
        Avx.Store(c, s0);
        Avx.Store(c + 8, s1);
    }

    // One row of eight planes (hw floats apart) to [width][8] at dst.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ToBlocked([ReadOnlyOperand] float* src, int hw, int width, float* dst)
    {
        int q = 0;
        for (; q + 8 <= width; q += 8) Transpose8x8(src + q, hw, dst + q * 8, 8);
        for (; q < width; q++)
            for (int l = 0; l < 8; l++) dst[q * 8 + l] = src[(long)l * hw + q];
    }

    // Rows rowLo..rowHi of eight output planes (planes, hw floats apart) from a band tp of [rows][outW][8 channels]
    // (row 0 = rowLo), written or added (accumulate); tmp holds 64 floats.
    private static void StoreOutputRows(float* tp, int outW, float* planes, int rowLo, int rowHi, int width, int hw,
        bool accumulate, float* tmp)
    {
        for (int h = rowLo; h < rowHi; h++)
        {
            float* src = tp + (h - rowLo) * outW * 8;
            float* dstRow = planes + h * width;
            int q = 0;
            if (accumulate)
            {
                for (; q + 8 <= width; q += 8)
                {
                    Transpose8x8(src + q * 8, 8, tmp, 8);
                    for (int l = 0; l < 8; l++)
                    {
                        float* row = dstRow + (long)l * hw + q;
                        Avx.Store(row, Avx.Add(Avx.LoadVector256(row), Avx.LoadVector256(tmp + l * 8)));
                    }
                }
                for (; q < width; q++)
                    for (int l = 0; l < 8; l++) dstRow[(long)l * hw + q] += src[q * 8 + l];
            }
            else
            {
                for (; q + 8 <= width; q += 8) Transpose8x8(src + q * 8, 8, dstRow + q, hw);
                for (; q < width; q++)
                    for (int l = 0; l < 8; l++) dstRow[(long)l * hw + q] = src[q * 8 + l];
            }
        }
    }

    // d[j * dStride + c] = s[c * sStride + j] for an 8x8 block.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Transpose8x8([ReadOnlyOperand] float* s, long sStride, float* d, long dStride)
    {
        var r0 = Avx.LoadVector256(s); var r1 = Avx.LoadVector256(s + sStride);
        var r2 = Avx.LoadVector256(s + 2 * sStride); var r3 = Avx.LoadVector256(s + 3 * sStride);
        var r4 = Avx.LoadVector256(s + 4 * sStride); var r5 = Avx.LoadVector256(s + 5 * sStride);
        var r6 = Avx.LoadVector256(s + 6 * sStride); var r7 = Avx.LoadVector256(s + 7 * sStride);
        var t0 = Avx.UnpackLow(r0, r1); var t1 = Avx.UnpackHigh(r0, r1);
        var t2 = Avx.UnpackLow(r2, r3); var t3 = Avx.UnpackHigh(r2, r3);
        var t4 = Avx.UnpackLow(r4, r5); var t5 = Avx.UnpackHigh(r4, r5);
        var t6 = Avx.UnpackLow(r6, r7); var t7 = Avx.UnpackHigh(r6, r7);
        var u0 = Avx.Shuffle(t0, t2, 0x44); var u1 = Avx.Shuffle(t0, t2, 0xEE);
        var u2 = Avx.Shuffle(t1, t3, 0x44); var u3 = Avx.Shuffle(t1, t3, 0xEE);
        var u4 = Avx.Shuffle(t4, t6, 0x44); var u5 = Avx.Shuffle(t4, t6, 0xEE);
        var u6 = Avx.Shuffle(t5, t7, 0x44); var u7 = Avx.Shuffle(t5, t7, 0xEE);
        Avx.Store(d, Avx.Permute2x128(u0, u4, 0x20));
        Avx.Store(d + dStride, Avx.Permute2x128(u1, u5, 0x20));
        Avx.Store(d + 2 * dStride, Avx.Permute2x128(u2, u6, 0x20));
        Avx.Store(d + 3 * dStride, Avx.Permute2x128(u3, u7, 0x20));
        Avx.Store(d + 4 * dStride, Avx.Permute2x128(u0, u4, 0x31));
        Avx.Store(d + 5 * dStride, Avx.Permute2x128(u1, u5, 0x31));
        Avx.Store(d + 6 * dStride, Avx.Permute2x128(u2, u6, 0x31));
        Avx.Store(d + 7 * dStride, Avx.Permute2x128(u3, u7, 0x31));
    }
}
#endif
