using System;
using AiDotNet.Tensors.Helpers;
using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.CpuJit;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
// Path A: pre-pack weight B matrices. ConditionalWeakTable holds packed
// subs keyed on the B array's object identity so GC still reclaims when
// the weight tensor is freed. Hit rate is ~100% in inference workloads
// where the same initializer B is used on every forward call.
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif


namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// High-performance General Matrix Multiply (GEMM) using BLIS/GotoBLAS tiled architecture.
/// C[m,n] += A[m,k] * B[k,n] with FMA micro-kernel, panel packing, and cache-level blocking.
/// </summary>
internal static partial class SimdGemm
{
    // Cache blocking parameters (tuned for typical L1=32KB, L2=512KB, L3=8MB+)
    // Iter 2: Mc lowered 256→128 for more row blocks (better parallel utilization).
    // Iter 3 (reverted): Mc=64 regressed across the board — too small for cache reuse.
    // Iter 8 (reverted): Kc=256 was tried to fit per-tile working set in L2, but the
    // extra pc iterations (4 instead of 2) doubled the number of parallel barriers and
    // regressed 512² by 1.5x. The L2-fit argument was wrong because packed A gets
    // evicted by packed B during the inner loop anyway. Kept at 512.
    //
    // Iter 31: Mc 128→192 attacked Square 4608² (flipped from 1.10× loss to 0.95×
    // win, + 13-18% gains on DiT projections). One residual: Square 1152² moved
    // from 0.99× parity to 1.05× loss because m=1152/Mc=192 gives numRowBlocks=6
    // and dispatches to 2D-parallel with 12 tiles for 16 cores (4 idle).
    //
    // Iter 31b (reverted): tightening the 2D gate forced Square 1152² to 1D which
    // made it 2.2× worse (1D at 6 row blocks leaves 10 cores idle). Confirmed
    // 2D@Mc=192 is the minimum regression for that shape.
    //
    // Iter 32 (reverted): Mc 192→162 for "perfect 16-tile coverage" on m=1152.
    // Didn't help — Square 1152² actually got slightly worse (+14% vs iter 18c
    // baseline, iter 31 was +9%). The partial-tile mask-path overhead and lost
    // DiT win (QKV fused +5.8%) made it net-negative vs iter 31.
    //
    // Iter 33: adaptive Mc with m-threshold (reverted to iter 36 below).
    //
    // Iter 36: adaptive Mc with work-based threshold (m*k*n >= 3G FMAs).
    // The m-threshold was too coarse — it missed DiT projections at m=1024
    // which have enough K*N work (4-5G FMAs) to amortize Mc=192's larger
    // packed-A panel, but were stuck on Mc=128. Switching to a work floor
    // captures them:
    //   - Square 1152²  (1.53G): Mc=128  — protects from Mc=192's 2D-dispatch
    //                                       regression (m=1152 → numRowBlocks=6)
    //   - DiT attn out  (1.36G): Mc=128  — already below 3G; stays as-is
    //   - DiT QKV fused (4.08G): Mc=192  — RESTORES iter 31's big win
    //   - DiT MLP up    (5.44G): Mc=192  — RESTORES iter 31's big win
    //   - DiT MLP down  (5.44G): Mc=192  — RESTORES iter 31's big win
    //   - Batched B=4   (5.44G): Mc=192  — RESTORES iter 31's big win
    //   - Batched B=1   (1.36G): Mc=128  — unchanged from iter 34
    //   - Square 4608²  (97.8G): Mc=192  — preserves iter 31 flagship win
    //   - Per-head Attn (4.7M):  N/A — routed through SgemmDirect, no packing
    private const int SmallMc = 128;
    private const int LargeMc = 192;
    private const long AdaptiveMcWorkThreshold = 3_000_000_000L; // 3G FMAs

    // #209 close-parity: for medium-sized SQUARE GEMMs (e.g. 512³ at 134M FMAs)
    // Salykova's Ryzen tuning recommends Mc=192-400 — larger panels reduce
    // packing overhead. Keep SmallMc for non-square / batched shapes (those
    // were tuned at iter 31 to use Mc=128 for parallelism granularity).
    // Reference: salykova.github.io/matmul-cpu — Mc 200-400 for AVX2 Ryzen.
    private const long SquareMediumWorkLow = 64_000_000L;   // 64M (256³ + headroom)
    private const long SquareMediumWorkHigh = 1_500_000_000L; // 1.5G

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ChooseAdaptiveMc(int m, int k, int n)
    {
        long work = (long)m * k * n;
        if (work >= AdaptiveMcWorkThreshold) return LargeMc;
        // Square-shape medium regime: 512³, 768³ etc. fit all 3 operands in
        // L3 (Zen 2 is 16 MB shared) and benefit from a larger A panel that
        // reduces outer-loop packing iterations.
        if (m == n && n == k && work >= SquareMediumWorkLow && work <= SquareMediumWorkHigh)
            return LargeMc;

        // #653: small-M shapes (transformer FFN/QKV: m = batch×seq) get too few
        // row blocks at SmallMc to fill a many-core box. Shrink Mc toward
        // numRowBlocks ≈ maxThreads (floored at MinParallelMc, rounded to Mr) so
        // SgemmTiled's M-fan and per-row-block packing both saturate the cores.
        //
        // OPT-IN (AIDOTNET_GEMM_SMALLM_TILING=1) — NOT default-on. A directional
        // bench of the canonical FFN-up shape [512,1024]x[1024,4096] (32-core box)
        // showed NO measurable change with the lever on vs off (min ~16.2ms both
        // ways, busyCores ~8/32 both ways): that shape draws its parallelism from
        // N=4096 (256 Nr-column blocks), so the M row-block count is irrelevant
        // and the kernel is bandwidth-bound at ~8 effective cores regardless of Mc.
        // The lever only matters in the narrow regime where BOTH m and n are small
        // relative to the core count (so columns under-supply parallelism too),
        // which this box can't validate cleanly (>10× run-to-run variance). Kept
        // opt-in until a quiet-box bench proves a win on that regime.
        //
        // The guard below is still safe-by-construction for when it IS enabled —
        // the only Mc it changes is non-square AND severely under-tiled:
        //   * SQUARE shapes (m == n) are excluded — square-1152/768 etc. have a
        //     hand-tuned Mc (the Salykova large-panel regime above); reshaping
        //     them for parallelism would trade their cache-blocking win.
        //   * Shapes already filling > half the cores (curRowBlocks*2 > maxThreads)
        //     keep their tuned SmallMc — the shrink fires only on SEVERE
        //     under-tiling (≥ half the cores would sit idle).
        //   * The shrunk Mc is floored at MinParallelMc (8×Mr) so each Mr=6
        //     micro-kernel panel stays packing-efficient.
        if (SmallMRowBlockTargeting && m != n)              // never reshape square (cache-tuned)
        {
            int maxThreads = Helpers.CpuParallelSettings.MaxDegreeOfParallelism;
            int curRowBlocks = (m + SmallMc - 1) / SmallMc;
            if (maxThreads > 1
                && m >= MinParallelMc * 2                   // enough rows to split finer
                && work >= ParallelWorkThreshold            // parallel-eligible at all
                && curRowBlocks * 2 <= maxThreads)          // SEVERELY under-tiled (≤ half cores busy)
            {
                int targetMc = ((m / maxThreads) / Mr) * Mr;    // ~maxThreads row blocks, Mr-aligned
                if (targetMc < MinParallelMc) targetMc = MinParallelMc;
                if (targetMc < SmallMc) return targetMc;
            }
        }
        return SmallMc;
    }
    private const int Kc = 512;  // Panel depth (fits in L1)
    private const int Nc = 4096; // Panel width for B (fits in L3)

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool UsesParallelColumnsForFewRows(int m, int k, int n)
        => m > 0 && m <= NParallelSmallMMaxM && n >= Nr && (long)m * k * n >= ParallelWorkThreshold;

#if NET5_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool UsesDirect2D(int m, int k, int n)
        => UseDirectParallel2D && Avx2.IsSupported && Fma.IsSupported && m >= Mr
            && m <= DirectParallel2DMaxM && k <= DirectParallel2DMaxK && n >= Nr
            && (long)m * k * n >= ParallelWorkThreshold;
#endif

    // The sparse rewrite of TensorMatMul needs the same reduction as the dense
    // no-transpose dispatcher. A tiled kernel sums each K panel separately.
    internal static (bool Fuse, int ShortDepth, int LongDepth, int Slices) SparseProjectionReduction(int m, int k, int n)
    {
#if NET5_0_OR_GREATER
        if (m >= CpuEngine.BlasManagedParallelMinM)
            return ((Avx2.IsSupported && Fma.IsSupported) || System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported, 0, 0, 1);
        bool tiled = Avx2.IsSupported && Fma.IsSupported && m >= Mr;
        if (UseParallelGemm && UsesDirect2D(m, k, n))
            return (true, 0, 0, 1);
        if (QualifiesForLargeK(false, false, k, m, k, n))
            return (true, 0, 0, LargeKSlices(m, k, n));
        if (UseParallelGemm && UsesParallelColumnsForFewRows(m, k, n))
            return (false, 0, 0, 1);
        int slices = QualifiesForSplitK(false, false, m, k, n) ? SplitKSliceCount(m, k, n) : 1;
        if (!tiled)
            return (!Vector.IsHardwareAccelerated, 0, 0, slices);
        if (UseParallelGemm && PrefersParallelN(m, k, n))
            return (true, 0, 0, 1);

        // SgemmSplitK partitions at floor(i * k / slices). Adjacent slice lengths can
        // straddle the direct-2D work threshold, so plan both reductions once per call.
        int Depth(int length) => length > Kc && !UsesDirect2D(m, length, n) ? Kc : 0;
        int shorter = k / slices;
        int shortDepth = Depth(shorter);
        return (true, shortDepth, k % slices == 0 ? shortDepth : Depth(shorter + 1), slices);
#else
        return (false, 0, 0, 1);
#endif
    }

    // #653: small-M row-block targeting. A transformer FFN/QKV matmul has small M
    // (m = batch×seq, e.g. 512) but the adaptive Mc=128 yields only m/Mc = 4 row
    // blocks. SgemmTiled fans M-rows across cores, so 4 blocks on a 16-core box
    // leaves >half the cores idle (measured: [512,1024]x[1024,4096] scaled only
    // 4.9× / ~8 cores at maxdop=16, vs 11× for a 2048³ GEMM with 11 row blocks).
    // ChooseAdaptiveMc shrinks Mc for these under-tiled shapes so numRowBlocks ≈
    // maxThreads, floored at MinParallelMc to keep each Mr=6 micro-kernel panel
    // efficient. OPT-IN (AIDOTNET_GEMM_SMALLM_TILING=1): a directional bench of the
    // canonical FFN-up shape showed no measurable win (that shape's parallelism
    // comes from N, not M — see ChooseAdaptiveMc), so the default stays off pending
    // a quiet-box bench of the small-m-AND-small-n regime where it would matter.
    // The guard is safe-by-construction when enabled (square excluded; fires only
    // on severe under-tiling).
    private static bool SmallMRowBlockTargeting => CpuEngineOptions.GemmSmallMTiling;
    private const int MinParallelMc = 48; // 8 × Mr — floor for the shrunk small-M Mc

    // Micro-kernel register block: 6 rows x 16 columns
    // 6 rows * 16 cols = 96 floats = 12 Vector256<float> accumulators
    private const int Mr = 6;
    private const int Nr = 16;

    // A/B test toggle: set to false to force sequential SgemmTiled for baseline
    // comparisons. Defaults to true so multi-core systems get parallel execution.
    // Intended for benchmark A/B iteration, not production config.
    internal static bool UseParallelGemm = true;

    // Opt-in (AIDOTNET_ONEDNN_GEMM=1): route large no-transpose float GEMMs through
    // oneDNN's JIT'd dnnl_sgemm (shape-specialized brgemm, 5-8× the managed kernel
    // on small-K/N). Default OFF — managed kernel keeps the supply-chain-independent
    // path. See the head-to-head in OneDnnProvider.TrySgemm.
    private static bool _oneDnnGemm => CpuEngineOptions.OneDnnGemm;

    // Opt-in (AIDOTNET_JIT_GEMM=1): route large no-transpose float GEMMs through
    // the runtime-JIT'd AVX2 kernel (JitGemmAvx2) — 600-700 GFLOP/s on small-K/N,
    // beats both the managed kernel and oneDNN, on our own pool. Default OFF.
    private static bool _jitGemm => CpuEngineOptions.JitGemm;

    // Small-K asm panel kernel (JitGemmAvx2 6xN). Measured to beat BOTH the managed
    // RyuJIT kernel AND OpenBLAS at small contraction depth with enough row-blocks to
    // parallelize: transformer FFN [1024,64,128] 285 vs 111(mgd)/164(blas) GF/s, QKV
    // [1024,64,192] 260 vs 93/200. At small K the 6-row A panel stays L1-resident, so
    // streaming B across all column-blocks in one call (no per-tile transition) is a
    // pure win. Default ON when the kernel is available; AIDOTNET_JIT_SMALLK=0 disables.
    // Gated to: K <= JitSmallKMaxK (above it A[6,K] spills L1 and OpenBLAS/managed win),
    // work >= JitSmallKMinWork (below it the serial path loses — needs parallel row-blocks),
    // and the no-transpose contiguous top-level path.
    private static bool _jitSmallK => CpuEngineOptions.JitSmallK;
    internal static int JitSmallKMaxK => CpuEngineOptions.JitSmallKMaxK;
    internal static long JitSmallKMinWork => CpuEngineOptions.JitSmallKMinWork;

    // Work CEILING for the panel route. The 6xN panel re-reads the whole B panel
    // once per 6-row block (it is unpacked by design); B traffic = (M/6)*K*N*4 bytes.
    // At the proven shapes (M~1024: 4-13M MACs, ~5MB B traffic) that is fine and the
    // panel wins 227-234 GF/s. At giant-M (transformer bs=128: M=4096, 33-50M MACs,
    // 22-33MB B re-reads per GEMM) it saturates memory bandwidth and an interleaved
    // end-to-end A/B showed a 16% regression — those shapes fall through to the
    // managed kernel, whose packed/blocked path handles large M. Env-tunable.
    internal static long JitSmallKMaxWork => CpuEngineOptions.JitSmallKMaxWork;

    // Row ceiling for the panel route. B-reread traffic scales with the row-block
    // count (M/6), so giant-M shapes (transformer bs=128: M=4096, 682 row-blocks)
    // regressed in interleaved A/Bs with ANY giant-M shape routed (FFN, QKV, or just
    // the input projection) while the proven M~1024 regime kept a 22-24% end-to-end
    // win. Cap M so the route engages exactly where the bake-off + end-to-end A/Bs
    // validated it; larger M falls through to the managed packed/blocked kernel.
    internal static int JitSmallKMaxM => CpuEngineOptions.JitSmallKMaxM;

    /// <summary>
    /// C[m,n] = op(A)·op(B) (overwrite) through the small-K asm panel kernel, for the layouts of a linear layer's
    /// forward and its two gradients. Returns false (nothing written) when the shape is outside the band where this wins:
    /// <list type="bullet">
    /// <item>no transpose: <see cref="TryJitSmallK"/>;</item>
    /// <item>B transposed (dX = dY·Wᵀ): Wᵀ is materialized into pooled scratch (it is the small operand) and the
    /// product runs as no-transpose. [2048,128]x[128,64]: 79-83 µs vs 222-241 µs through BlasProvider (3990X).</item>
    /// <item>A transposed (dW = Xᵀ·dY, deep k): split-k over fixed row chunks, each into its own partial, summed in
    /// chunk order. [64,2048]x[2048,128]: 96-168 µs vs 255-260 µs through BlasProvider (PyTorch 87).</item>
    /// </list>
    /// <paramref name="lda"/>/<paramref name="ldb"/> are the row strides of A and B as stored.
    /// </summary>
    internal static bool TryGemmSmallJit(
        float[] a, int lda, bool transA, float[] b, int ldb, bool transB, float[] c, int m, int k, int n)
    {
        float[]? destination = c;
        return TryGemmSmallJitCore(a, lda, transA, b, ldb, transB, ref destination, m, k, n, useScratch: false);
    }

    // Compiled accumulating gradients need a product buffer only when the overwrite-only kernel accepts the shape.
    internal static bool TryGemmSmallJitWithScratch(
        float[] a, int lda, bool transA, float[] b, int ldb, bool transB, ref float[]? scratch, int m, int k, int n)
        => TryGemmSmallJitCore(a, lda, transA, b, ldb, transB, ref scratch, m, k, n, useScratch: true);

    private static bool TryGemmSmallJitCore(
        float[] a, int lda, bool transA, float[] b, int ldb, bool transB, ref float[]? destination,
        int m, int k, int n, bool useScratch)
    {
#if NETCOREAPP
        if (!_jitSmallK || !JitGemmAvx2.Available || m <= 0 || n <= 0 || k <= 0) return false;
        // Same operand contract as every other entry here: the paths below slice, index and hand raw spans to the
        // native kernel, so a short buffer must be rejected before any of that.
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (b is null) throw new ArgumentNullException(nameof(b));
        if (!useScratch && destination is null) throw new ArgumentNullException("c");
        ValidateGemmOperands(a.Length, lda, transA, b.Length, ldb, transB,
            useScratch ? int.MaxValue : destination!.Length, m, k, n);
        if (!transA && !transB)
        {
            if (lda != k || ldb != n || !InJitSmallKBand(m, n, k, transB: false)) return false;
            var c = GetSmallJitDestination(ref destination, m, n);
            JitGemmAvx2.RunJit(a.AsSpan(0, m * k), b.AsSpan(0, k * n), c.AsSpan(0, m * n), m, n, k);
            return true;
        }

        if (!transA && transB)
        {
            // B is stored [n, k]; Bᵀ [k, n] is the small operand.
            if (lda != k || ldb != k || (long)k * n > SmallJitMaxTransposeElements || !InJitSmallKBand(m, n, k, transB: true))
                return false;
            var c = GetSmallJitDestination(ref destination, m, n);
            var bt = System.Buffers.ArrayPool<float>.Shared.Rent(k * n);
            try
            {
                Transpose(b, 0, k, bt, 0, n, n, k);   // bt[i * n + j] = b[j * k + i]
                JitGemmAvx2.RunJit(a.AsSpan(0, m * k), bt.AsSpan(0, k * n), c.AsSpan(0, m * n), m, n, k);
            }
            finally { System.Buffers.ArrayPool<float>.Shared.Return(bt); }
            return true;
        }

        if (transA && !transB && s_splitKTransA)
        {
            // dW = Xᵀ·dY: A stored [k, m] with k the deep reduction (batch rows), C [m, n] small. Split k into fixed
            // chunks; each transposes its slice of A into a [mPad, rows] scratch (m padded to the panel's 6 rows with
            // zero rows, so no row falls to the managed edge code) and runs the panel kernel serially into its own
            // partial; partials are summed in chunk order (deterministic for any thread count).
            if (lda != m || ldb != n || m < 6 || n < 16 || m > SplitKMaxOutput || n > SplitKMaxOutput
                || (long)m * n * k < JitSmallKMinWork) return false;
            int mPad = (m + 5) / 6 * 6;
            int chunkRows = Math.Min(JitSmallKMaxK, k);
            int chunks = (k + chunkRows - 1) / chunkRows;
            if (chunks < 2) return false;
            var c = GetSmallJitDestination(ref destination, m, n);
            var pool = System.Buffers.ArrayPool<float>.Shared;
            var partial = pool.Rent(chunks * mPad * n);
            try
            {
                Helpers.CpuParallelSettings.ParallelForOrSerial(0, chunks, (long)m * n * k, chunk =>
                {
                    int r0 = chunk * chunkRows, rows = Math.Min(chunkRows, k - r0);
                    // Thread-local, not ArrayPool.Shared: per-chunk rent/return from every worker contends on the
                    // shared pool's locked partitions.
                    var at = t_splitKScratch is { } cached && cached.Length >= mPad * rows
                        ? cached : (t_splitKScratch = new float[mPad * rows]);
                    {
                        Transpose(a, r0 * lda, lda, at, 0, rows, rows, m);   // at[f * rows + r] = a[(r0 + r) * lda + f]
                        if (mPad > m) Array.Clear(at, m * rows, (mPad - m) * rows);
                        JitGemmAvx2.RunJit(at.AsSpan(0, mPad * rows), b.AsSpan(r0 * n, rows * n),
                            partial.AsSpan(chunk * mPad * n, mPad * n), mPad, n, rows, forceParallel: false);
                    }
                }, deterministicSafe: true);
                // c[i, :] = sum over chunks of partial[chunk][i, :], rows split across the pool.
                Helpers.CpuParallelSettings.ParallelForOrSerial(0, m, (long)m * n * chunks, i =>
                {
                    var dst = c.AsSpan(i * n, n);
                    partial.AsSpan(i * n, n).CopyTo(dst);
                    for (int ch = 1; ch < chunks; ch++)
                    {
                        var src = partial.AsSpan((ch * mPad + i) * n, n);
                        int w = System.Numerics.Vector<float>.Count, j = 0;
                        for (; j <= n - w; j += w)
                            (new System.Numerics.Vector<float>(dst.Slice(j)) + new System.Numerics.Vector<float>(src.Slice(j))).CopyTo(dst.Slice(j));
                        for (; j < n; j++) dst[j] += src[j];
                    }
                }, deterministicSafe: true);
            }
            finally { pool.Return(partial); }
            return true;
        }
#endif
        return false;
    }

    private static float[] GetSmallJitDestination(ref float[]? destination, int rows, int cols)
    {
        int length = checked(rows * cols);
        if (destination is null || destination.Length < length) destination = new float[length];
        return destination;
    }

    /// <summary>Shapes the small-K panel kernel wins at: shallow k, enough rows to parallelize, and either total work
    /// under <see cref="JitSmallKMaxWork"/> or B re-read traffic under <see cref="JitSmallKMaxBTrafficBytes"/> -- less
    /// the thin-M box BlasManaged's direct-parallel kernel serves. Inside that box the panel's 6-row blocks leave M
    /// unsplit enough to idle most cores, and the transposed-B route adds a serial transpose of B: [64,128]x[128,512]
    /// took 72 µs here vs 36 there, and dY[64,128]·Wᵀ (W [512,128]) 204 vs 34 (Ryzen 4800H). Past its bounds (M 2048)
    /// the panel still wins, 62 vs 139 µs at [2048,64]x[64,64].</summary>
    private static bool InJitSmallKBand(int m, int n, int k, bool transB)
    {
        long work = (long)m * n * k;
        long bTraffic = (long)(m / 6) * k * n * sizeof(float);
        return k <= JitSmallKMaxK && m >= 6 && m <= JitSmallKMaxM && n >= 16 && work >= JitSmallKMinWork
            && (work <= JitSmallKMaxWork || bTraffic <= JitSmallKMaxBTrafficBytes)
            && !BlasManaged.BlasManaged.ThinMDirectServesShape(m, n, k, transA: false, transB);
    }

    // B re-read traffic ceiling for the panel route (bytes): the giant-M regressions were at 22-33 MB.
    internal static long JitSmallKMaxBTrafficBytes => CpuEngineOptions.JitSmallKMaxBTrafficBytes;

    // Split-k weight-gradient route of TryGemmSmallJit (AIDOTNET_JIT_SPLITK=0 disables) and its output-size ceiling
    // per dimension (each chunk's partial is mPad x n).
#if NETCOREAPP
    [ThreadStatic] private static float[]? t_splitKScratch;
#endif
    private static bool s_splitKTransA => CpuEngineOptions.JitSplitK;

    /// <summary>Whether the small-K routes of <see cref="TryGemmSmallJit"/> are switched on (AIDOTNET_JIT_SMALLK).</summary>
    internal static bool JitSmallKEnabled => _jitSmallK;

    /// <summary>Whether its split-k transposed-A route is switched on (AIDOTNET_JIT_SPLITK).</summary>
    internal static bool SplitKTransAEnabled => s_splitKTransA;
    private const int SplitKMaxOutput = 512;

    // Transposed-B operand ceiling for TryGemmSmallJit (elements): the transpose is a per-call copy of the small side.
    private const long SmallJitMaxTransposeElements = 64 * 1024;

    /// <summary>
    /// C = A·B (overwrite; A [m,k], B [k,n], C [m,n], all row-major contiguous) through the small-K asm panel
    /// kernel, when the shape is in the band where it wins. B is read as passed (no identity cache), so callers whose
    /// B changes between calls -- a compiled training plan's weights, updated in place by the optimizer -- may use it.
    /// Returns false (nothing written) outside the band or when the kernel is unavailable.
    /// </summary>
    internal static bool TryJitSmallK(System.ReadOnlySpan<float> a, System.ReadOnlySpan<float> b, System.Span<float> c,
        int m, int n, int k)
    {
#if NETCOREAPP
        long work = (long)m * n * k;
        // The work ceiling stands in for B re-read traffic, (m/6)*k*n*4 bytes, which is what regressed at giant M
        // (22-33 MB). A shape just over the ceiling with modest traffic -- the [2048,64]x[64,128] FFN GEMM, 16.8M MACs
        // and 11 MB -- is admitted on the traffic test.
        if (_jitSmallK && JitGemmAvx2.Available && InJitSmallKBand(m, n, k, transB: false))
        {
            JitGemmAvx2.RunJit(a, b.Slice(0, k * n), c, m, n, k);
            return true;
        }
#endif
        return false;
    }

    // ─── Stale-weight invalidation epoch ────────────────────────────────────
    // The identity-keyed weight caches (pre-packed B below on net5+, the
    // Conv2D kernel-transpose cache in CpuEngine) never re-read the weight
    // array's contents. In-place weight mutation (optimizer steps,
    // SetParameters/WithParameters-style bulk loads) therefore left the
    // derived copy STALE: inference after a weight update silently used the
    // old weights (caught by AiDotNet's Issue1296 grad-accum equivalence
    // probe — two models with bit-identical parameters produced different
    // forwards because one had a pack from its pre-load random init).
    //
    // Invalidation is a single global epoch counter rather than per-array
    // removal because the thread-static MRU slots (_threadPrePackedBKey0/1)
    // live on OTHER threads and cannot be cleared from the invalidating
    // thread — an epoch comparison on every hit path covers them all. Cost
    // per lookup is one Interlocked read; cost per invalidation is a full
    // repack of every live weight on next use, which is inherent (the
    // weights changed). Exposed publicly via Engines.InferenceWeightCache.
    // Lives OUTSIDE the NET5_0_OR_GREATER region: the kernel-transpose cache
    // consumes the epoch on every target framework.
    private static long _weightCacheEpoch;

    internal static long WeightCacheEpoch => System.Threading.Interlocked.Read(ref _weightCacheEpoch);

    /// <summary>
    /// Invalidate every cached derived weight (pre-packed float/int8 B,
    /// transposed conv kernels). Must be called after mutating a weight
    /// array in place that may have been consumed by a weight-cached fast
    /// path; the next call re-derives from the live array contents.
    /// </summary>
    internal static void InvalidateCachedWeights() => System.Threading.Interlocked.Increment(ref _weightCacheEpoch);

    // ─── Per-array invalidation (review AiDotNet#1488) ──────────────────────
    // The global epoch above evicts EVERY model's derived-weight caches; a
    // training loop calling it per optimizer step keeps evicting the hot
    // packs of every other model in the process. Per-array versions give
    // targeted invalidation: each weight array gets a monotonically
    // increasing version (CWT-keyed by identity, GC'd with the array), the
    // cache entry records the version it was built from, and every hit path
    // — including the cross-thread MRU slots, which per-array REMOVAL could
    // never reach — requires it to match. A hit is therefore valid iff
    //   entry.Epoch == WeightCacheEpoch            (no global flush since)
    //   AND entry.SourceVersion == version(array)  (this array not dirtied)
    internal sealed class WeightArrayVersion
    {
        internal long Version;

        // Something writes the array without going through a tensor accessor (see MarkRewrittenInPlace), so no form
        // derived from it may be reused.
        internal volatile bool RewrittenInPlace;

        // Set once the entry is in the table and counted, and every write from before that is visible to this process.
        internal volatile bool Published;
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<System.Array, WeightArrayVersion> _weightArrayVersions = new();

    // Version entries ever published. An entry exists only for an array a derived cache was built from (or that was
    // marked dirty), so 0 means no array can be stale and the recycle/write hooks skip their lookup. Monotonic, and
    // raised only after an entry is in the table: a caller that reads the count first and then finds no entry knows
    // there is none as long as the count stays the same.
    private static long s_versionEntriesCreated;

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<System.Array, WeightArrayVersion>.CreateValueCallback
        s_createVersion = static _ => new WeightArrayVersion();

    /// <summary>Tests: runs between inserting an entry and counting it, on the inserting thread.</summary>
    [System.ThreadStatic] internal static System.Action? BeforePublishForTests;

    /// <summary>
    /// The array's version entry, created on demand. Read the version, and then the array's contents, only after this
    /// returns: a write is then either in those contents or finds the entry and bumps it.
    /// </summary>
    private static WeightArrayVersion PublishedEntryOf([ReadOnlyOperand] System.Array array)
    {
        var entry = _weightArrayVersions.GetValue(array, s_createVersion);
        if (!entry.Published) Publish(entry);
        return entry;
    }

    // A second thread that finds the entry unpublished publishes it too instead of going on: counting twice is harmless.
    private static void Publish(WeightArrayVersion entry)
    {
        BeforePublishForTests?.Invoke();
        System.Threading.Interlocked.Increment(ref s_versionEntriesCreated);
        // Writers store the element and then read the count, without a fence of their own. A writer that read the old
        // count may still have its store buffered; this makes it visible before the caller reads the contents.
        FlushWriteBuffersOfAllThreads();
        entry.Published = true;
    }

    // It interrupts all cores, which only the first caching of an array pays; the hot writing side needs no fence then.
#if NETFRAMEWORK
    [System.Runtime.InteropServices.DllImport("kernel32.dll", EntryPoint = "FlushProcessWriteBuffers")]
    private static extern void FlushWriteBuffersOfAllThreads();
#elif NET5_0_OR_GREATER
    private static void FlushWriteBuffersOfAllThreads() => System.Threading.Interlocked.MemoryBarrierProcessWide();
#else
    // .NET Standard 2.0 has none; its hot side fences instead (VectorBase.NoteDerivedCacheWrite).
    private static void FlushWriteBuffersOfAllThreads() => System.Threading.Interlocked.MemoryBarrier();
#endif

    // Derived weight forms built (packed B, int8 packs, transposed conv kernels, row sums): a cache miss each. Tests and
    // benchmarks read it to check that a weight is re-derived once per update and not on every call.
    private static long s_derivedWeightBuilds;

    /// <summary>Derived weight forms built so far, process-wide (diagnostics, tests).</summary>
    internal static long DerivedWeightBuilds => System.Threading.Interlocked.Read(ref s_derivedWeightBuilds);

    [System.ThreadStatic] private static long t_derivedWeightBuilds;

    /// <summary>Derived weight forms built on this thread (tests: unaffected by other tests running in parallel).</summary>
    internal static long DerivedWeightBuildsOnThisThread => t_derivedWeightBuilds;

    /// <summary>Counts one derived weight form built on a cache miss.</summary>
    internal static void CountDerivedWeightBuild()
    {
        System.Threading.Interlocked.Increment(ref s_derivedWeightBuilds);
        t_derivedWeightBuilds++;
    }

    /// <summary>How many version entries have been published; 0 while no derived cache has seen any array.</summary>
    internal static long VersionEntriesCreated
    {
        [MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
        get => System.Threading.Volatile.Read(ref s_versionEntriesCreated);
    }

    /// <summary>Bumps the version of a just written array if it has an entry; false if it has none.</summary>
    internal static bool TryNoteArrayWritten(System.Array array, long stamp) => NoteArrayWrittenSlow(array, stamp);

    /// <summary>Current mutation version of <paramref name="weights"/>;
    /// 0 until the first <see cref="MarkWeightDirty"/>.</summary>
    internal static long WeightArrayVersionOf([ReadOnlyOperand] System.Array weights)
        => _weightArrayVersions.TryGetValue(weights, out var v)
            ? v.RewrittenInPlace ? -1L : System.Threading.Interlocked.Read(ref v.Version)
            : 0L;

    /// <summary>
    /// The version a derived cache records when it builds from <paramref name="weights"/>. Unlike
    /// <see cref="WeightArrayVersionOf"/> it creates the array's version entry, so that a later pool recycle or write
    /// (<see cref="NoteArrayReused"/>) can reach it: an array with no entry has nothing to bump, and a cache built at
    /// version 0 would stay valid for whatever the array holds next.
    /// </summary>
    internal static long WeightArrayVersionForCaching([ReadOnlyOperand] System.Array weights)
    {
        var entry = PublishedEntryOf(weights);
        // A version nobody saw before: every lookup misses and derives from the live contents.
        return entry.RewrittenInPlace
            ? System.Threading.Interlocked.Increment(ref entry.Version)
            : System.Threading.Interlocked.Read(ref entry.Version);
    }

    /// <summary>
    /// The version entry of <paramref name="weights"/>, for a holder that compares it on every use: one field read
    /// instead of a table lookup. Read its version before the array's contents.
    /// </summary>
    internal static WeightArrayVersion VersionEntryForCaching([ReadOnlyOperand] System.Array weights)
        => PublishedEntryOf(weights);

    /// <summary>
    /// <paramref name="array"/> is written through a reference no tensor accessor sees: a compiled plan's closures
    /// capture their output and gradient arrays once and refill them every step, and a DLPack consumer holds the
    /// address. No derived form of it is reused from here on, until the array changes owner
    /// (<see cref="NoteArrayReused"/>).
    /// </summary>
    internal static void MarkRewrittenInPlace(System.Array array)
        => PublishedEntryOf(array).RewrittenInPlace = true;

    /// <summary>
    /// Invalidate the cached derived forms of ONE weight array (packed
    /// GEMM panels, int8 packs, transposed conv kernels built from it),
    /// leaving every other array's caches hot. Call after mutating that
    /// array in place.
    /// </summary>
    internal static void MarkWeightDirty(System.Array weights)
    {
        var box = PublishedEntryOf(weights);
        System.Threading.Interlocked.Increment(ref box.Version);
    }

    /// <summary>
    /// <paramref name="array"/> changed owner (a pool took it back or handed it out) or is being written. Bumps its
    /// version when a derived cache was built from it, so no cache serves the previous contents; otherwise one failed
    /// lookup, or nothing at all while no cache has seen any array.
    /// </summary>
    [MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    internal static void NoteArrayReused(object? array)
    {
        if (array is System.Array a && System.Threading.Volatile.Read(ref s_versionEntriesCreated) != 0)
            NoteArrayReusedSlow(a);
    }

    private static void NoteArrayReusedSlow(System.Array array)
    {
        if (_weightArrayVersions.TryGetValue(array, out var box))
        {
            // The version moves before the flag drops, so no reader pairs the old contents with a reusable version.
            System.Threading.Interlocked.Increment(ref box.Version);
            box.RewrittenInPlace = false;
        }
    }

    // The last array this thread wrote and its version entry (null: none), valid while no entry was created since.
    // A loop writing one tensor element by element then pays a thread-static read per write, not a table lookup.
    // The array is held weakly so a large buffer is not kept alive by this thread's memo.
    [System.ThreadStatic] private static System.WeakReference<System.Array>? t_lastWritten;
    [System.ThreadStatic] private static WeightArrayVersion? t_lastWrittenEntry;
    [System.ThreadStatic] private static long t_lastWrittenStamp;

    /// <summary>
    /// <paramref name="array"/> is being (or has just been) written in place. Bumps its version when a derived cache
    /// was built from it. One volatile read while no cache has seen any array; a thread-static check when the same
    /// array is written repeatedly.
    /// </summary>
    [MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    internal static void NoteArrayWritten(System.Array array)
    {
#if !NET5_0_OR_GREATER && !NETFRAMEWORK
        System.Threading.Interlocked.MemoryBarrier();   // as in VectorBase.NoteDerivedCacheWrite
#endif
        long stamp = System.Threading.Volatile.Read(ref s_versionEntriesCreated);
        if (stamp != 0) NoteArrayWrittenSlow(array, stamp);
    }

    private static bool NoteArrayWrittenSlow(System.Array array, long stamp)
    {
        WeightArrayVersion? entry;
        var last = t_lastWritten;
        if (t_lastWrittenStamp == stamp && last is not null && last.TryGetTarget(out var lastArray)
            && ReferenceEquals(lastArray, array))
        {
            entry = t_lastWrittenEntry;
        }
        else
        {
            _weightArrayVersions.TryGetValue(array, out entry);
            if (last is null) t_lastWritten = new System.WeakReference<System.Array>(array);
            else last.SetTarget(array);
            t_lastWrittenEntry = entry;
            t_lastWrittenStamp = stamp;
        }
        if (entry is null) return false;
        System.Threading.Interlocked.Increment(ref entry.Version);
        return true;
    }

#if NET5_0_OR_GREATER
    // ─── Path A: pre-packed B cache ────────────────────────────────────────
    //
    // ONNX inference calls MatMul with the SAME B (initializer weights) on
    // every forward pass. PackB re-packs B's panels identically every call.
    // SgemmRootCauseDiag measured PackB as 18-20% of Sgemm wall time on
    // BERT FFN shapes — effectively free performance if we cache it.
    //
    // The cache keys on the B float[] object identity via
    // ConditionalWeakTable, so GC still collects when the weight tensor
    // is released. Cache entry holds per-(pcIter, csIdx) packed buffers
    // matching the layout SgemmTiledParallel2D would produce, with a
    // metadata snapshot so shape/threading changes trigger re-pack.

    internal sealed class PrePackedB
    {
        internal int K;
        internal int N;
        internal int Kc;
        internal int Mc;                   // for row-block count consistency
        internal int NumColSubBlocks;
        internal int ColSubSize;
        // Per (pcIter, csIdx), the packed buffer.
        // Flat index: pcIter * NumColSubBlocks + csIdx.
        internal float[][] PackedSubs = System.Array.Empty<float[]>();
        internal int NumPcIters;
        // WeightCacheEpoch value at build time. A hit is only valid while
        // this matches the current global epoch — see _weightCacheEpoch.
        internal long Epoch;
        // WeightArrayVersionOf(b) at build time — per-array invalidation
        // (see MarkWeightDirty). Checked alongside Epoch on every hit path.
        internal long SourceVersion;
        // Content fingerprint of the source weight (first K*N elements) at
        // build time. Re-checked on every cache hit so an IN-PLACE mutation of
        // the weight buffer — an optimizer step or any raw Data.Span write that
        // does NOT call MarkWeightDirty — is detected and forces a re-pack.
        // Without this the cache served stale packed weights after training
        // mutated them in place (the post-train / clone inference divergence,
        // AiDotNet #1221 / #1331). The explicit FrozenWeightRegistry path keeps
        // its zero-overhead "caller guarantees immutability" contract instead.
        internal ulong Fingerprint;

        private long _accountedBytes;

        /// <summary>Counts this pack's buffers against <see cref="PackedWeightCacheBytes"/> (once, on admission).</summary>
        internal long PackedBytes()
        {
            long bytes = 0;
            foreach (var sub in PackedSubs) bytes += 4L * (sub?.Length ?? 0);
            return bytes;
        }

        internal void AccountBytes()
        {
            long bytes = PackedBytes();
            if (System.Threading.Interlocked.CompareExchange(ref _accountedBytes, bytes, 0) == 0)
                System.Threading.Interlocked.Add(ref s_packedWeightCacheBytes, bytes);
        }

        /// <summary>Returns this pack's bytes to the budget (on a re-pack, or when its weight array is collected).</summary>
        internal void ReleaseAccountedBytes()
        {
            long bytes = System.Threading.Interlocked.Exchange(ref _accountedBytes, 0);
            if (bytes != 0) System.Threading.Interlocked.Add(ref s_packedWeightCacheBytes, -bytes);
        }

        // The cache's ConditionalWeakTable drops this entry when its weight array dies; the finalizer is what
        // returns its bytes then.
        ~PrePackedB() => ReleaseAccountedBytes();
    }

    /// <summary>
    /// Content fingerprint (FNV-1a over the float bit-patterns + length) used to
    /// validate the transparent prepacked-B cache against an in-place weight
    /// mutation that bypasses the MarkWeightDirty version path (an optimizer
    /// step / raw Data.Span write).
    /// </summary>
    /// <remarks>
    /// EXACT for small weights (full scan, cheap) and a fixed STRIDED SAMPLE for
    /// large ones, so the per-hit cost stays O(~1K) regardless of weight size and
    /// does not erode the prepacked-cache speedup (PrePackSpeedupTest). A training
    /// step or a weight reload changes essentially every element, so the sample
    /// reliably detects the "weights changed" case this guards against (AiDotNet
    /// #1221 / #1331). Callers with genuinely immutable weights should use the
    /// zero-overhead <see cref="FrozenWeightRegistry"/> path instead, which trades
    /// this validation for an explicit MarkDirty contract.
    /// </remarks>
    [MethodImpl(Hot)]
    internal static ulong ComputeWeightFingerprint(System.ReadOnlySpan<float> data)
    {
        var bits = MemoryMarshal.Cast<float, uint>(data);
        int n = bits.Length;
        unchecked
        {
            ulong h = 1469598103934665603UL ^ (ulong)(uint)n; // FNV offset basis ⊕ length
            if (n == 0) return h;
            const int FullScanMax = 16384;
            const int Samples = 1024;
            int stride = n <= FullScanMax ? 1 : n / Samples;
            for (int i = 0; i < n; i += stride)
                h = (h ^ bits[i]) * 1099511628211UL;
            h = (h ^ bits[n - 1]) * 1099511628211UL; // always fold the tail element
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdUL;
            h ^= h >> 29;
            return h;
        }
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<float[], PrePackedB> _prePackedBCache = new();
    private static readonly object _prePackedBCacheLock = new();
    [ThreadStatic]
    private static float[]? _threadPackedABuffer;
    [ThreadStatic]
    private static WeakReference<float[]>? _threadPrePackedBKey0;
    // Held weakly so the per-thread MRU does not strand the (potentially large)
    // packed buffers after the source weight array becomes eligible for GC.
    [ThreadStatic]
    private static WeakReference<PrePackedB>? _threadPrePackedBValue0;
    [ThreadStatic]
    private static WeakReference<float[]>? _threadPrePackedBKey1;
    [ThreadStatic]
    private static WeakReference<PrePackedB>? _threadPrePackedBValue1;

    /// <summary>The bytes <see cref="BuildPrePackedB"/> allocates for this shape (its layout arithmetic, sizes only).</summary>
    internal static long PrePackedBBytes(int k, int n, int m)
    {
        int Mc = ChooseAdaptiveMc(m, k, n);
        int numRowBlocks = (m + Mc - 1) / Mc;
        int maxThreads = Helpers.CpuParallelSettings.MaxDegreeOfParallelism;
        int numPcIters = (k + Kc - 1) / Kc;
        int nc0 = System.Math.Min(Nc, n);
        int desiredColSubs = System.Math.Max(1, maxThreads / numRowBlocks);
        int maxColSubs = System.Math.Max(1, nc0 / (Nr * 4));
        int numColSubBlocks = System.Math.Min(desiredColSubs, maxColSubs);
        int colSubSize = (nc0 / numColSubBlocks / Nr) * Nr;
        if (colSubSize < Nr) { colSubSize = nc0; numColSubBlocks = 1; }
        int colSubRounded = ((colSubSize + Nr - 1) / Nr) * Nr;
        int lastColSubWidth = nc0 - (numColSubBlocks - 1) * colSubSize;
        int lastColSubRounded = ((lastColSubWidth + Nr - 1) / Nr) * Nr;
        long perSub = (long)System.Math.Min(Kc, k) * System.Math.Max(colSubRounded, lastColSubRounded);
        return 4L * numPcIters * numColSubBlocks * perSub;
    }

    /// <summary>
    /// Pre-pack B into SgemmTiledParallel2D's expected layout. Builds the
    /// full set of per-(pcIter, csIdx) packed buffers. Called on cache miss.
    /// </summary>
    [MethodImpl(Hot)]
    private static PrePackedB BuildPrePackedB([ReadOnlyOperand] float[] b, int k, int n, int m)
    {
        // Capture the mutation version BEFORE reading any of b's contents.
        // Stamping at the end would race MarkWeightDirty: a mutation landing
        // mid-pack could leave PRE-mutation data stamped with the POST-
        // mutation version, and future hits would accept the stale pack as
        // current. Capturing first is conservatively safe — the same race
        // then leaves the entry stamped with the OLD version, the next
        // lookup sees a mismatch, and the pack rebuilds.
        long sourceVersion = WeightArrayVersionForCaching(b);
        int Mc = ChooseAdaptiveMc(m, k, n);
        int numRowBlocks = (m + Mc - 1) / Mc;
        int maxThreads = Helpers.CpuParallelSettings.MaxDegreeOfParallelism;
        int numPcIters = (k + Kc - 1) / Kc;

        // Mirror SgemmTiledParallel2D's numColSubs adaptive choice at jc=0
        int nc0 = System.Math.Min(Nc, n);
        int desiredColSubs = System.Math.Max(1, maxThreads / numRowBlocks);
        int maxColSubs = System.Math.Max(1, nc0 / (Nr * 4));
        int numColSubBlocks = System.Math.Min(desiredColSubs, maxColSubs);
        int colSubSize = (nc0 / numColSubBlocks / Nr) * Nr;
        if (colSubSize < Nr)
        {
            colSubSize = nc0;
            numColSubBlocks = 1;
        }

        int colSubRounded = ((colSubSize + Nr - 1) / Nr) * Nr;
        int lastColSubWidth = nc0 - (numColSubBlocks - 1) * colSubSize;
        int lastColSubRounded = ((lastColSubWidth + Nr - 1) / Nr) * Nr;
        // Panels are laid out with the real depth (kc = min(Kc, k - pc)), so a weight shallower than Kc needs only
        // k rows: sizing by Kc held 4x the memory for a k = 128 weight in every cached pack.
        int packedBSizePerSub = System.Math.Min(Kc, k) * System.Math.Max(colSubRounded, lastColSubRounded);

        var packedSubs = new float[numPcIters * numColSubBlocks][];
        var bSpan = new System.ReadOnlySpan<float>(b);
        for (int pcIter = 0; pcIter < numPcIters; pcIter++)
        {
            int pc = pcIter * Kc;
            int kc = System.Math.Min(Kc, k - pc);
            for (int cs = 0; cs < numColSubBlocks; cs++)
            {
                int jStart = cs * colSubSize;
                int subNc = (cs == numColSubBlocks - 1) ? (nc0 - jStart) : colSubSize;
                var buf = new float[packedBSizePerSub];
                PackB(bSpan, buf, n, pc, kc, jStart, subNc);
                packedSubs[pcIter * numColSubBlocks + cs] = buf;
            }
        }

        return new PrePackedB
        {
            K = k,
            N = n,
            Kc = Kc,
            Mc = Mc,
            NumColSubBlocks = numColSubBlocks,
            ColSubSize = colSubSize,
            PackedSubs = packedSubs,
            NumPcIters = numPcIters,
            Epoch = WeightCacheEpoch,
            SourceVersion = sourceVersion,
            Fingerprint = ComputeWeightFingerprint(new System.ReadOnlySpan<float>(b, 0, k * n)),
        };
    }

    /// <summary>
    /// Whether the packed pointer kernels the cached-B paths below run can execute on this machine.
    /// </summary>
    /// <remarks>
    /// MacroKernel and the micro-kernels it calls use <c>Fma.MultiplyAdd</c>, <c>Avx.LoadVector256</c> and
    /// <c>Avx.MaskStore</c> with no checks of their own, and an intrinsic the hardware does not have throws
    /// PlatformNotSupportedException instead of degrading. The cached-B entry points are public and do not pass
    /// through SgemmAddInternal, which carries the same condition at its own dispatch, so each one tests this and
    /// routes to the portable Vector/scalar path instead. Without it every cached-B GEMM threw on a CPU without
    /// AVX2 -- about 80 AiDotNet model tests per cross-ISA partition failed under DOTNET_EnableAVX2=0 while the
    /// default and AVX-512-off configurations passed.
    /// </remarks>
    private static bool PackedKernelsSupported => Avx2.IsSupported && Fma.IsSupported;

    /// <summary>
    /// Compute C = A·B using a cached pre-packed B keyed on the B array's
    /// object identity. On cache miss, pre-packs B and stores. On hit,
    /// skips the PackB work entirely (18-20% of Sgemm time saved on BERT
    /// FFN shapes).
    ///
    /// <para>Requirements for cache hit: same B array identity AND same
    /// (k, n) shape AND same (m) row-block count as the cached build.
    /// Jc is assumed to be 0 and nc = n (single jc-pass) — which holds
    /// for all shapes where n ≤ Nc = 4096, including every BERT MatMul.
    /// Falls through to standard Sgemm for shapes outside this band.</para>
    /// </summary>
    public static void SgemmWithCachedB(
        System.ReadOnlySpan<float> a,
        [ReadOnlyOperand] float[] b,
        System.Span<float> c,
        int m, int k, int n)
    {
        // Public entry into the pointer kernels: it does not pass through
        // SgemmAddInternal, so it carries its own precondition. Strides are implicit in
        // this overload's contract -- A is [m,k] at lda=k, B is [k,n] at ldb=n.
        if (m > 0 && n > 0 && k > 0)
        {
            ValidateGemmOperands(
                a.Length, k, false,
                b.Length, n, false,
                c.Length, m, k, n);
        }

#if NETCOREAPP
        // Our JIT'd AVX2 kernel first (opt-in). This is the entry the MLP's
        // MlpForward path and FusedLinear's tier-3 fallback use — without this
        // hook the JIT (376-700 GFLOP/s) never reached the MLP, which is why a
        // pure-GEMM MLP didn't translate the GFLOP/s win. Row-major contiguous.
        if (_jitGemm && JitGemmAvx2.TryMultiply(a, b.AsSpan(0, k * n), c, m, n, k))
            return;

        // Small-K asm panel kernel (default on; AIDOTNET_JIT_SMALLK=0 disables).
        // This entry is how FusedLinear routes the transformer FFN GEMMs
        // ([B*seq,64]@[64,128]: K·N=8K <= 200K prefers cached-B) — without this
        // hook the panel kernel never reached the FFN, only the MHA projections
        // (which call Sgemm directly). Same gates as the Sgemm route: the 4-way
        // bake-off shows the panel-parallel at 227-234 GF/s vs ~100 for managed
        // (serial OR parallel) and 135-165 for OpenBLAS at these shapes, while
        // below the work gate (e.g. bs=8's 2.1M) the cached-B/managed path wins.
        if (TryJitSmallK(a, b.AsSpan(0, k * n), c, m, n, k))
            return;
#endif

        // Cache-eligibility gate: if n > Nc, the outer loop iterates jc multiple
        // times and our single-jc assumption breaks. Also skip when this machine
        // cannot run the packed kernels at all (see PackedKernelsSupported).
        // AVX-512 hosts take this path too: the gate once also skipped it there for "the AVX-512 kernel's layout",
        // but SgemmAddInternal never runs an AVX-512 kernel, so it only cost those hosts the cached B pack and the
        // direct small/medium kernels below (the same AVX2 kernels every AVX-512 CPU runs).
        if (n > Nc || !PackedKernelsSupported)
        {
            c.Clear();
            SgemmAddInternal(a, k, false, b.AsSpan(), n, false, c, m, k, n,
                allowParallel: UseParallelGemm, clearedOutput: true);
            return;
        }

        // Preserve the existing direct AVX2/FMA small/medium GEMM fast path.
        // The cached-B packed path helps large inference GEMMs by avoiding
        // PackB, but issue #299/#300's chain shape [128,256]x[256,256] sits
        // squarely in SgemmDirectParallelM's tuned range. Forcing it through
        // cached packing loses to both our direct kernel and PyTorch. The
        // second chain GEMM is narrow (N=10), where packing overhead dominates
        // compute, so route that through SgemmDirectNarrowN as well.
        long directWork = (long)m * k * n;
        bool narrowDirect = n > 0 && n < Nr;
        bool mediumParallelDirect = n >= Nr
            && directWork >= ParallelDirectWorkThreshold
            && m >= ParallelDirectMinM
            && (n % 8 == 0);
        if (Avx2.IsSupported && Fma.IsSupported
            && m >= Mr
            && directWork <= SmallMatmulWorkThreshold
            && k <= SmallMatmulKThreshold
            && (narrowDirect || mediumParallelDirect))
        {
            // SgemmAddInternal accumulates into c. We need overwrite semantics
            // for SgemmWithCachedB, so zero c before passing clearedOutput:true.
            c.Clear();
            SgemmAddInternal(a, k, false, b.AsSpan(), n, false, c, m, k, n,
                allowParallel: UseParallelGemm, clearedOutput: true);
            return;
        }

        c.Clear();
        if (!PackedCacheHoldsOrAdmits(b, k, n, m))
        {
            // A reopened model can reach this branch even though its original weights
            // fit in the cache. Match the cached kernel's Kc panels, FMA reduction
            // and panel summation exactly. The general dispatcher can use a different
            // reduction order. Below the direct kernel's packing crossover, read
            // B in place. Each kernel builds a panel sum before adding it to C.
            if (m > 0 && m < PackPanelMinRows && k > 0 && n > 0)
            {
                for (int pc = 0; pc < k;)
                {
                    int kc = Math.Min(Kc, k - pc);
                    var left = a.Slice(pc);
                    var right = new ReadOnlySpan<float>(b, pc * n, kc * n);
                    if (UseParallelGemm && n >= Nr && (long)m * kc * n >= ParallelWorkThreshold)
                        SgemmDirectParallelN(left, k, right, n, c, m, kc, n, clearedOutput: false);
                    else
                        SgemmDirect(left, k, right, n, c, m, kc, n, clearedOutput: false);
                    pc += kc;
                }
                return;
            }

            SgemmTiled(a, k, false, b.AsSpan(), n, false, c, m, k, n, UseParallelGemm);
            return;
        }

        int expectedMc = ChooseAdaptiveMc(m, k, n);
        var cached = GetOrBuildPrePackedB(b, k, n, m, expectedMc);

        t_cachedBTiledCalls++;
        SgemmTiledWithCached(a, cached, c, m, k, n);
    }

    [ThreadStatic] private static int t_cachedBTiledCalls;

    /// <summary>
    /// The most bytes of packed weight copies <see cref="SgemmWithCachedB"/> keeps (default 1 GiB). The cache once
    /// held one packed copy of every weight it ever multiplied, with no bound, so a model served from the CPU held its
    /// weights twice: a 2-layer cut of a 6.9B-parameter mixture-of-experts model (4.2 GB of fp32 weights) peaked at 21.1 GB private instead of
    /// 15.5 GB, and the full 6.9B model would have carried 27.6 GB of copies. A weight is admitted while the cache has
    /// room; one whose packed copy exceeds a quarter of the budget is never cached (it would crowd out everything
    /// else for a saving that is small next to its own GEMM). A weight that is not admitted takes the standard route,
    /// which packs B per call into per-thread scratch. Admission is first come, so a model larger than the budget does
    /// not churn the cache. Entries leave with their weight arrays (or a re-pack), releasing their bytes.
    /// </summary>
    internal static long PackedWeightCacheBudgetBytes = 1L << 30;

    private static long s_packedWeightCacheBytes;

    /// <summary>Bytes of packed weight copies the cache holds now (diagnostics, tests).</summary>
    internal static long PackedWeightCacheBytes => System.Threading.Interlocked.Read(ref s_packedWeightCacheBytes);

    /// <summary>True when <paramref name="b"/> already has a cached pack or the cache can admit one.</summary>
    private static bool PackedCacheHoldsOrAdmits([ReadOnlyOperand] float[] b, int k, int n, int m)
    {
        if (_prePackedBCache.TryGetValue(b, out _)) return true;
        long estimate = PrePackedBBytes(k, n, m);
        long budget = System.Threading.Volatile.Read(ref PackedWeightCacheBudgetBytes);
        return estimate <= budget / 4 && PackedWeightCacheBytes + estimate <= budget;
    }

    /// <summary>How many SgemmWithCachedB calls on this thread reached the prepacked-B tiled path (tests: which route ran).</summary>
    internal static int CachedBTiledCallsOnThisThread => t_cachedBTiledCalls;

    private static PrePackedB GetOrBuildPrePackedB([ReadOnlyOperand] float[] b, int k, int n, int m, int expectedMc)
    {
        // Content fingerprint of the live weight — re-validated against the
        // cached entry so an in-place mutation that bypassed MarkWeightDirty
        // (optimizer step / raw Data.Span write) is caught and forces a re-pack
        // instead of serving stale packed weights (AiDotNet #1221 / #1331).
        ulong fingerprint = ComputeWeightFingerprint(new System.ReadOnlySpan<float>(b, 0, k * n));

        if (TryGetThreadPrePackedB(b, k, n, expectedMc, fingerprint, out var threadCached) && threadCached is not null)
            return threadCached;

        long epoch = WeightCacheEpoch;
        long sourceVersion = WeightArrayVersionForCaching(b);
        if (_prePackedBCache.TryGetValue(b, out var existing)
            && existing.K == k && existing.N == n
            && existing.Mc == expectedMc
            && existing.Epoch == epoch
            && existing.SourceVersion == sourceVersion
            && existing.Fingerprint == fingerprint)
        {
            RememberThreadPrePackedB(b, existing);
            return existing;
        }

        lock (_prePackedBCacheLock)
        {
            if (_prePackedBCache.TryGetValue(b, out existing))
            {
                if (existing.K == k && existing.N == n
                    && existing.Mc == expectedMc
                    && existing.Epoch == epoch
                    && existing.SourceVersion == sourceVersion
                    && existing.Fingerprint == fingerprint)
                {
                    RememberThreadPrePackedB(b, existing);
                    return existing;
                }

                _prePackedBCache.Remove(b);
                existing.ReleaseAccountedBytes();
            }

            var cached = BuildPrePackedB(b, k, n, m);
            CountDerivedWeightBuild();
            // Admission is decided again here, where every admission is serialized: the caller's check ran outside
            // the lock, so two threads could each have seen room for one more pack, and a re-pack of a cached weight
            // at a new shape skipped it. A pack the budget cannot take serves this call only and is not cached.
            long budget = System.Threading.Volatile.Read(ref PackedWeightCacheBudgetBytes);
            long bytes = cached.PackedBytes();
            if (bytes > budget / 4 || PackedWeightCacheBytes + bytes > budget) return cached;
            cached.AccountBytes();
            _prePackedBCache.Add(b, cached);
            RememberThreadPrePackedB(b, cached);
            return cached;
        }
    }

    private static bool TryGetThreadPrePackedB(
        [ReadOnlyOperand] float[] b, int k, int n, int expectedMc, ulong fingerprint, out PrePackedB? cached)
    {
        if (TryGetThreadPrePackedBSlot(_threadPrePackedBKey0, _threadPrePackedBValue0,
                b, k, n, expectedMc, fingerprint, out cached))
        {
            return true;
        }

        if (TryGetThreadPrePackedBSlot(_threadPrePackedBKey1, _threadPrePackedBValue1,
                b, k, n, expectedMc, fingerprint, out cached))
        {
            return true;
        }

        cached = null;
        return false;
    }

    private static bool TryGetThreadPrePackedBSlot(
        WeakReference<float[]>? keyRef,
        WeakReference<PrePackedB>? valueRef,
        [ReadOnlyOperand] float[] b, int k, int n, int expectedMc, ulong fingerprint,
        out PrePackedB? cached)
    {
        if (valueRef is not null
            && valueRef.TryGetTarget(out var value)
            && value.K == k && value.N == n && value.Mc == expectedMc
            && value.Epoch == WeightCacheEpoch
            // Per-array invalidation reaches the cross-thread MRU slots
            // through this version comparison — the invalidating thread
            // cannot CLEAR another thread's slot, but it CAN make the
            // recorded SourceVersion stale.
            && value.SourceVersion == WeightArrayVersionOf(b)
            // Content fingerprint guards against an in-place weight mutation
            // that bypassed MarkWeightDirty (so SourceVersion alone wouldn't
            // catch it) — see ComputeWeightFingerprint / AiDotNet #1221.
            && value.Fingerprint == fingerprint
            && keyRef is not null
            && keyRef.TryGetTarget(out var key)
            && ReferenceEquals(key, b))
        {
            cached = value;
            return true;
        }

        cached = null;
        return false;
    }

    private static void RememberThreadPrePackedB([ReadOnlyOperand] float[] b, PrePackedB cached)
    {
        if (_threadPrePackedBKey0 is not null
            && _threadPrePackedBKey0.TryGetTarget(out var key0)
            && ReferenceEquals(key0, b))
        {
            _threadPrePackedBValue0 = new WeakReference<PrePackedB>(cached);
            return;
        }

        _threadPrePackedBKey1 = _threadPrePackedBKey0;
        _threadPrePackedBValue1 = _threadPrePackedBValue0;
        _threadPrePackedBKey0 = new WeakReference<float[]>(b);
        _threadPrePackedBValue0 = new WeakReference<PrePackedB>(cached);
    }

    private static float[] GetThreadPackedABuffer(int length)
    {
        var buffer = _threadPackedABuffer;
        if (buffer is null || buffer.Length < length)
        {
            buffer = new float[length];
            _threadPackedABuffer = buffer;
        }
        return buffer;
    }

    // ─── Path D: weight-only int8 SGEMM ────────────────────────────────────
    //
    // Same shape as Path A's pre-packed-B cache, but the cached B is stored
    // as int8 with a per-tensor symmetric scale. Per-call cost: dequant int8
    // sub → float scratch panel just before MacroKernel. Per-cache cost
    // (one-time): quantize + pack + 4× smaller cache footprint.
    //
    // Wins on this hardware (AMD Zen 2, no VNNI):
    //   - 4× lower DRAM bandwidth on weight loads (cold-start path)
    //   - 4× smaller L3 footprint per MatMul → multiple weights coexist
    //   - Per-tile dequant is L1-resident and fast (memory-bound, ~32 KB
    //     scratch buffer per Nr panel)
    //
    // Quality: Int8Quantizer.RoundTripError typically reports 35-40 dB SNR
    // on Gaussian-distributed transformer weights. Output max relative error
    // for values >100× scale is ≤0.5%, well below typical layer-output noise.

    internal sealed class Int8PrePackedB
    {
        internal int K;
        internal int N;
        internal int Kc;
        internal int Mc;
        internal int NumColSubBlocks;
        internal int ColSubSize;
        internal sbyte[][] PackedSubs = System.Array.Empty<sbyte[]>();
        internal int NumPcIters;
        internal float Scale;
        // WeightCacheEpoch value at build time — see _weightCacheEpoch.
        internal long Epoch;
        // WeightArrayVersionOf(b) at build time — see MarkWeightDirty.
        internal long SourceVersion;
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<float[], Int8PrePackedB> _int8PrePackedBCache = new();
    private static readonly object _int8PrePackedBCacheLock = new();

    /// <summary>
    /// Build the int8 pre-packed cache for B: compute symmetric scale,
    /// quantize, pack each (pcIter, csIdx) tile in the layout
    /// SgemmTiledParallel2D expects (matches <see cref="BuildPrePackedB"/>
    /// exactly, just with sbyte instead of float). Each tile is allocated
    /// and packed once at first call; subsequent inferences reuse.
    /// </summary>
    [MethodImpl(Hot)]
    private static Int8PrePackedB BuildInt8PrePackedB(float[] b, int k, int n, int m)
    {
        // Capture BEFORE reading b — see BuildPrePackedB for the race.
        long sourceVersion = WeightArrayVersionForCaching(b);
        float scale = Int8Quantizer.ComputeSymmetricScale(b);

        int Mc = ChooseAdaptiveMc(m, k, n);
        int numRowBlocks = (m + Mc - 1) / Mc;
        int maxThreads = Helpers.CpuParallelSettings.MaxDegreeOfParallelism;
        int numPcIters = (k + Kc - 1) / Kc;

        int nc0 = System.Math.Min(Nc, n);
        int desiredColSubs = System.Math.Max(1, maxThreads / numRowBlocks);
        int maxColSubs = System.Math.Max(1, nc0 / (Nr * 4));
        int numColSubBlocks = System.Math.Min(desiredColSubs, maxColSubs);
        int colSubSize = (nc0 / numColSubBlocks / Nr) * Nr;
        if (colSubSize < Nr)
        {
            colSubSize = nc0;
            numColSubBlocks = 1;
        }

        int colSubRounded = ((colSubSize + Nr - 1) / Nr) * Nr;
        int lastColSubWidth = nc0 - (numColSubBlocks - 1) * colSubSize;
        int lastColSubRounded = ((lastColSubWidth + Nr - 1) / Nr) * Nr;
        // Panels are laid out with the real depth (kc = min(Kc, k - pc)), so a weight shallower than Kc needs only
        // k rows: sizing by Kc held 4x the memory for a k = 128 weight in every cached pack.
        int packedBSizePerSub = System.Math.Min(Kc, k) * System.Math.Max(colSubRounded, lastColSubRounded);

        // Build a temporary float-packed sub then quantize. Allocates one
        // float buffer of packedBSizePerSub size (reused across tiles).
        var floatScratch = new float[packedBSizePerSub];
        var packedSubs = new sbyte[numPcIters * numColSubBlocks][];
        var bSpan = new System.ReadOnlySpan<float>(b);
        for (int pcIter = 0; pcIter < numPcIters; pcIter++)
        {
            int pc = pcIter * Kc;
            int kc = System.Math.Min(Kc, k - pc);
            for (int cs = 0; cs < numColSubBlocks; cs++)
            {
                int jStart = cs * colSubSize;
                int subNc = (cs == numColSubBlocks - 1) ? (nc0 - jStart) : colSubSize;
                System.Array.Clear(floatScratch, 0, packedBSizePerSub);
                PackB(bSpan, floatScratch, n, pc, kc, jStart, subNc);
                var int8Buf = new sbyte[packedBSizePerSub];
                Int8Quantizer.QuantizeFloat32ToInt8(floatScratch, int8Buf, scale);
                packedSubs[pcIter * numColSubBlocks + cs] = int8Buf;
            }
        }

        return new Int8PrePackedB
        {
            K = k,
            N = n,
            Kc = Kc,
            Mc = Mc,
            NumColSubBlocks = numColSubBlocks,
            ColSubSize = colSubSize,
            PackedSubs = packedSubs,
            NumPcIters = numPcIters,
            Scale = scale,
            Epoch = WeightCacheEpoch,
            SourceVersion = sourceVersion,
        };
    }

    /// <summary>
    /// Compute C = A·B with weight-only int8 quantization on B. The cache
    /// stores the int8 pre-packed B + scale; per-call cost is one dequant
    /// per macro-kernel invocation (int8 sub → float scratch). Saves 4× DRAM
    /// bandwidth on weight loads vs <see cref="SgemmWithCachedB"/>.
    ///
    /// <para>Numerical quality: per-tensor symmetric int8 quantization of
    /// transformer weights typically gives 35-40 dB SNR on the matmul output
    /// — below float32 by ~1 ULP and acceptable for inference. Use the
    /// float-cached path when bit-exact float32 results are required.</para>
    /// </summary>
    public static void SgemmWithInt8CachedB(
        System.ReadOnlySpan<float> a,
        float[] b,
        System.Span<float> c,
        int m, int k, int n)
    {
        // Public entry into the pointer kernels: it does not pass through
        // SgemmAddInternal, so it carries its own precondition. Strides are implicit in
        // this overload's contract -- A is [m,k] at lda=k, B is [k,n] at ldb=n.
        if (m > 0 && n > 0 && k > 0)
        {
            ValidateGemmOperands(
                a.Length, k, false,
                b.Length, n, false,
                c.Length, m, k, n);
        }

        c.Clear();

        // The same gate as the float cached-B entry above, including the machine that cannot run the
        // packed kernels: the int8 path dequantises into the very same MacroKernel.
        if (n > Nc || !PackedKernelsSupported)
        {
            SgemmAddInternal(a, k, false, b.AsSpan(), n, false, c, m, k, n,
                allowParallel: UseParallelGemm, clearedOutput: true);
            return;
        }

        int expectedMc = ChooseAdaptiveMc(m, k, n);
        var cached = GetOrBuildInt8PrePackedB(b, k, n, m, expectedMc);

        SgemmTiledWithInt8Cached(a, cached, c, m, k, n);
    }

    private static Int8PrePackedB GetOrBuildInt8PrePackedB(float[] b, int k, int n, int m, int expectedMc)
    {
        long epoch = WeightCacheEpoch;
        long sourceVersion = WeightArrayVersionForCaching(b);
        if (_int8PrePackedBCache.TryGetValue(b, out var existing)
            && existing.K == k && existing.N == n
            && existing.Mc == expectedMc
            && existing.Epoch == epoch
            && existing.SourceVersion == sourceVersion)
        {
            return existing;
        }

        lock (_int8PrePackedBCacheLock)
        {
            if (_int8PrePackedBCache.TryGetValue(b, out existing))
            {
                if (existing.K == k && existing.N == n
                    && existing.Mc == expectedMc
                    && existing.Epoch == epoch
                    && existing.SourceVersion == sourceVersion)
                {
                    return existing;
                }

                _int8PrePackedBCache.Remove(b);
            }

            var cached = BuildInt8PrePackedB(b, k, n, m);
            CountDerivedWeightBuild();
            _int8PrePackedBCache.Add(b, cached);
            return cached;
        }
    }

    /// <summary>
    /// Tiled SGEMM using int8 cached B + per-tile dequantization. For each
    /// (jc, pc) macro-kernel call, dequantize the int8 sub buffer into a
    /// float scratch (rented from ArrayPool), then run the standard float
    /// MacroKernel. The dequant scratch fits in L1 (≤32 KB per panel), so
    /// per-tile dequant is fast and the float MicroKernel sees identical
    /// input layout to the float-cached path.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void SgemmTiledWithInt8Cached(
        System.ReadOnlySpan<float> a,
        Int8PrePackedB cached,
        System.Span<float> c,
        int m, int k, int n)
    {
        int Mc = cached.Mc;
        int numRowBlocks = (m + Mc - 1) / Mc;
        int maxThreads = Helpers.CpuParallelSettings.MaxDegreeOfParallelism;
        bool canParallelize = UseParallelGemm
            && maxThreads > 1
            && numRowBlocks >= 1
            && (long)m * k * n >= ParallelWorkThreshold;
        // Row blocks alone are enough to split: a prepacked B with one column sub-block (a narrow output, as ViT's
        // 192- and 768-wide feed-forward projections) ran the whole product on one thread however many rows it had,
        // 71% of a ViT predict. The tile loop below handles a single column sub-block; the tiles stay disjoint.
        bool useParallel2D = canParallelize && (cached.NumColSubBlocks >= 2 || numRowBlocks >= 2);

        int mcRounded = ((Mc + Mr - 1) / Mr) * Mr;
        int packedASizePerRow = mcRounded * Kc;
        int packedBSizePerSub = cached.PackedSubs.Length > 0 ? cached.PackedSubs[0].Length : 0;

        var packedABufs = useParallel2D ? new float[numRowBlocks][] : Array.Empty<float[]>();
        if (useParallel2D)
            for (int r = 0; r < numRowBlocks; r++)
                packedABufs[r] = System.Buffers.ArrayPool<float>.Shared.Rent(packedASizePerRow);
        float[] packedABuf = useParallel2D
            ? Array.Empty<float>()
            : System.Buffers.ArrayPool<float>.Shared.Rent(packedASizePerRow);

        // One dequant scratch per col-sub for parallel mode; one for sequential.
        var dequantBufs = useParallel2D
            ? new float[cached.NumColSubBlocks][]
            : Array.Empty<float[]>();
        if (useParallel2D)
            for (int cs = 0; cs < cached.NumColSubBlocks; cs++)
                dequantBufs[cs] = System.Buffers.ArrayPool<float>.Shared.Rent(packedBSizePerSub);
        float[] dequantBuf = useParallel2D
            ? Array.Empty<float>()
            : System.Buffers.ArrayPool<float>.Shared.Rent(packedBSizePerSub);

        try
        {
            int jc = 0;
            int nc = System.Math.Min(Nc, n);
            float cachedScale = cached.Scale;

            for (int pcIter = 0; pcIter < cached.NumPcIters; pcIter++)
            {
                int pc = pcIter * Kc;
                int kc = System.Math.Min(Kc, k - pc);
                int subsBase = pcIter * cached.NumColSubBlocks;

                if (useParallel2D)
                {
                    int localNumRowBlocks = numRowBlocks;
                    int localMc = Mc;
                    int localM = m;
                    int localK = k;
                    int localN = n;
                    int localPc = pc;
                    int localKc = kc;
                    int localColSubSize = cached.ColSubSize;
                    int localNumColSubs = cached.NumColSubBlocks;
                    int localNc = nc;
                    var localPackedABufs = packedABufs;
                    var localDequantBufs = dequantBufs;
                    var localCachedSubs = cached.PackedSubs;
                    int localSubsBase = subsBase;
                    float localScale = cachedScale;

                    fixed (float* aPtr0 = a)
                    fixed (float* cPtr0 = c)
                    {
                        float* localAPtr = aPtr0;
                        int localALen = a.Length;
                        float* localCPtr = cPtr0;
                        int localCLen = c.Length;

                        // Phase 1: parallel pack-A AND parallel int8 dequant
                        // (each col-sub dequants its int8 panel into its own
                        // float scratch buffer).
                        int numPackTasks = localNumRowBlocks + localNumColSubs;
                        Helpers.CpuParallelSettings.LightweightParallel(numPackTasks, taskId =>
                        {
                            if (taskId < localNumRowBlocks)
                            {
                                int r = taskId;
                                int ic = r * localMc;
                                int mcLocal = System.Math.Min(localMc, localM - ic);
                                if (mcLocal > 0)
                                {
                                    var aSpan = new System.ReadOnlySpan<float>(localAPtr, localALen);
                                    PackA(aSpan, localPackedABufs[r], localK, ic, mcLocal, localPc, localKc);
                                }
                            }
                            else
                            {
                                int cs = taskId - localNumRowBlocks;
                                var int8Sub = localCachedSubs[localSubsBase + cs];
                                Int8Quantizer.DequantizeInt8ToFloat32(
                                    int8Sub, localDequantBufs[cs], localScale);
                            }
                        });

                        // Phase 2: parallel compute
                        int totalTiles = localNumRowBlocks * localNumColSubs;
                        Helpers.CpuParallelSettings.LightweightParallel(totalTiles, tileId =>
                        {
                            int r = tileId / localNumColSubs;
                            int cs = tileId % localNumColSubs;
                            int ic = r * localMc;
                            int mcLocal = System.Math.Min(localMc, localM - ic);
                            int jStart = cs * localColSubSize;
                            int subNc = (cs == localNumColSubs - 1) ? (localNc - jStart) : localColSubSize;
                            if (mcLocal > 0 && subNc > 0)
                            {
                                var cSpan = new System.Span<float>(localCPtr, localCLen);
                                MacroKernel(
                                    localPackedABufs[r], localDequantBufs[cs],
                                    cSpan, mcLocal, subNc, localKc, localN,
                                    ic, jc + jStart);
                            }
                        });
                    }
                }
                else
                {
                    // Sequential fallback
                    PackA(a, packedABuf, k, false, ic: 0, mc: System.Math.Min(Mc, m), pc, kc);
                    for (int ic = 0; ic < m; ic += Mc)
                    {
                        int mc = System.Math.Min(Mc, m - ic);
                        if (ic > 0)
                            PackA(a, packedABuf, k, false, ic, mc, pc, kc);

                        for (int cs = 0; cs < cached.NumColSubBlocks; cs++)
                        {
                            int jStart = cs * cached.ColSubSize;
                            int subNc = (cs == cached.NumColSubBlocks - 1) ? (nc - jStart) : cached.ColSubSize;
                            if (subNc > 0)
                            {
                                Int8Quantizer.DequantizeInt8ToFloat32(
                                    cached.PackedSubs[subsBase + cs], dequantBuf, cachedScale);
                                MacroKernel(
                                    packedABuf, dequantBuf,
                                    c, mc, subNc, kc, n,
                                    ic, jc + jStart);
                            }
                        }
                    }
                }
            }
        }
        finally
        {
            if (!useParallel2D)
                System.Buffers.ArrayPool<float>.Shared.Return(packedABuf);
            if (!useParallel2D)
                System.Buffers.ArrayPool<float>.Shared.Return(dequantBuf);
            if (useParallel2D)
                for (int r = 0; r < numRowBlocks; r++)
                    System.Buffers.ArrayPool<float>.Shared.Return(packedABufs[r]);
            if (useParallel2D)
                for (int cs = 0; cs < cached.NumColSubBlocks; cs++)
                    System.Buffers.ArrayPool<float>.Shared.Return(dequantBufs[cs]);
        }
    }

    /// <summary>Products up to this many FMAs take <see cref="SgemmTiledWithCachedOneDispatch"/>.</summary>
    private const long CachedOneDispatchMaxWork = 32L * 1024 * 1024;

    /// <summary>Below this many FMAs a prepacked-B product runs on the calling thread.</summary>
    private const long CachedParallelMinWork = 512L * 1024;

    [ThreadStatic] private static float[]? t_cachedTilePackedA;

    /// <summary>
    /// A small product against a prepacked B in one parallel dispatch: each (row block, column sub-block) tile packs
    /// its own rows of A and runs every K panel itself, where the general path dispatched twice per K panel (pack A,
    /// then compute). At batch-1 transformer sizes the dispatches cost more than the multiply. Each output still sums
    /// the K panels in order, so the result is the general path's.
    /// </summary>
    private static unsafe void SgemmTiledWithCachedOneDispatch(
        System.ReadOnlySpan<float> a, PrePackedB cached, System.Span<float> c, int m, int k, int n, int mc, int numRowBlocks)
    {
        int numColSubs = cached.NumColSubBlocks, colSubSize = cached.ColSubSize, numPc = cached.NumPcIters;
        int nc = System.Math.Min(Nc, n);
        int packedSize = ((mc + Mr - 1) / Mr) * Mr * Kc;
        var subs = cached.PackedSubs;
        fixed (float* aPtr = a)
        fixed (float* cPtr = c)
        {
            float* ap = aPtr, cp = cPtr;
            int aLen = a.Length, cLen = c.Length;
            Helpers.CpuParallelSettings.LightweightParallel(numRowBlocks * numColSubs, tile =>
            {
                int r = tile / numColSubs, cs = tile % numColSubs;
                int ic = r * mc, mcLocal = System.Math.Min(mc, m - ic);
                int jStart = cs * colSubSize;
                int subNc = cs == numColSubs - 1 ? nc - jStart : colSubSize;
                if (mcLocal <= 0 || subNc <= 0) return;
                var packedA = t_cachedTilePackedA;
                if (packedA is null || packedA.Length < packedSize) t_cachedTilePackedA = packedA = new float[packedSize];
                var aSpan = new System.ReadOnlySpan<float>(ap, aLen);
                var cSpan = new System.Span<float>(cp, cLen);
                for (int p = 0; p < numPc; p++)
                {
                    int pc = p * Kc, kc = System.Math.Min(Kc, k - pc);
                    PackA(aSpan, packedA, k, ic, mcLocal, pc, kc);
                    MacroKernel(packedA, subs[p * numColSubs + cs], cSpan, mcLocal, subNc, kc, n, ic, jStart);
                }
            });
        }
    }

    /// <summary>
    /// Tiled SGEMM using a pre-packed B. Mirrors SgemmTiled's jc/pc outer
    /// loop but reuses <see cref="PrePackedB.PackedSubs"/> instead of
    /// packing each call. Only PackA runs per-call (A is the activations,
    /// which vary).
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void SgemmTiledWithCached(
        System.ReadOnlySpan<float> a,
        PrePackedB cached,
        System.Span<float> c,
        int m, int k, int n)
    {
        int Mc = cached.Mc;
        int numRowBlocks = (m + Mc - 1) / Mc;
        int maxThreads = Helpers.CpuParallelSettings.MaxDegreeOfParallelism;
        bool canParallelize = UseParallelGemm
            && maxThreads > 1
            && numRowBlocks >= 1
            // Lower than the general threshold: a small product here is one dispatch (SgemmTiledWithCachedOneDispatch).
            && (long)m * k * n >= CachedParallelMinWork;
        // Too few tiles for the threads: split the rows finer. A narrow output has few column sub-blocks (3 at n = 192),
        // so a batch-1 ViT's [65, 768] x [768, 192] projection ran on 3 threads: 182 us against PyTorch's 66. B's
        // packing does not depend on the row-block height, and each output still sums K in the same order, so the
        // result is unchanged.
        if (canParallelize && numRowBlocks * cached.NumColSubBlocks < maxThreads)
        {
            int rowBlocksWanted = (maxThreads + cached.NumColSubBlocks - 1) / cached.NumColSubBlocks;
            int splitMc = Math.Max(2 * Mr, ((m + rowBlocksWanted - 1) / rowBlocksWanted + Mr - 1) / Mr * Mr);
            if (splitMc < Mc)
            {
                Mc = splitMc;
                numRowBlocks = (m + Mc - 1) / Mc;
            }
        }
        // Row blocks alone are enough to split: a prepacked B with one column sub-block (a narrow output, as ViT's
        // 192- and 768-wide feed-forward projections) ran the whole product on one thread however many rows it had,
        // 71% of a ViT predict. The tile loop below handles a single column sub-block; the tiles stay disjoint.
        bool useParallel2D = canParallelize && (cached.NumColSubBlocks >= 2 || numRowBlocks >= 2);

        if (useParallel2D && (long)m * k * n <= CachedOneDispatchMaxWork)
        {
            SgemmTiledWithCachedOneDispatch(a, cached, c, m, k, n, Mc, numRowBlocks);
            return;
        }
        int mcRounded = ((Mc + Mr - 1) / Mr) * Mr;
        int packedASizePerRow = mcRounded * Kc;
        float[] packedABuf = useParallel2D
            ? Array.Empty<float>()
            : GetThreadPackedABuffer(packedASizePerRow);
        var packedABufs = useParallel2D ? new float[numRowBlocks][] : Array.Empty<float[]>();
        if (useParallel2D)
        {
            for (int r = 0; r < numRowBlocks; r++)
                packedABufs[r] = System.Buffers.ArrayPool<float>.Shared.Rent(packedASizePerRow);
        }

        try
        {
            int jc = 0;
            int nc = System.Math.Min(Nc, n);

            for (int pcIter = 0; pcIter < cached.NumPcIters; pcIter++)
            {
                int pc = pcIter * Kc;
                int kc = System.Math.Min(Kc, k - pc);

                int subsBase = pcIter * cached.NumColSubBlocks;

                if (useParallel2D)
                {
                    // 2D parallel: row blocks × col subs
                    int localNumRowBlocks = numRowBlocks;
                    int localMc = Mc;
                    int localM = m;
                    int localK = k;
                    int localN = n;
                    int localPc = pc;
                    int localKc = kc;
                    int localColSubSize = cached.ColSubSize;
                    int localNumColSubs = cached.NumColSubBlocks;
                    int localNc = nc;
                    var localPackedABufs = packedABufs;
                    var localCachedSubs = cached.PackedSubs;
                    int localSubsBase = subsBase;

                    fixed (float* aPtr0 = a)
                    fixed (float* cPtr0 = c)
                    {
                        float* localAPtr = aPtr0;
                        int localALen = a.Length;
                        float* localCPtr = cPtr0;
                        int localCLen = c.Length;

                        // Phase 1: pack A only (B already cached)
                        Helpers.CpuParallelSettings.LightweightParallel(localNumRowBlocks, taskId =>
                        {
                            int r = taskId;
                            int ic = r * localMc;
                            int mcLocal = System.Math.Min(localMc, localM - ic);
                            if (mcLocal > 0)
                            {
                                var aSpan = new System.ReadOnlySpan<float>(localAPtr, localALen);
                                PackA(aSpan, localPackedABufs[r], localK, ic, mcLocal, localPc, localKc);
                            }
                        });

                        // Phase 2: compute
                        int totalTiles = localNumRowBlocks * localNumColSubs;
                        Helpers.CpuParallelSettings.LightweightParallel(totalTiles, tileId =>
                        {
                            int r = tileId / localNumColSubs;
                            int cs = tileId % localNumColSubs;
                            int ic = r * localMc;
                            int mcLocal = System.Math.Min(localMc, localM - ic);
                            int jStart = cs * localColSubSize;
                            int subNc = (cs == localNumColSubs - 1) ? (localNc - jStart) : localColSubSize;
                            if (mcLocal > 0 && subNc > 0)
                            {
                                var cSpan = new System.Span<float>(localCPtr, localCLen);
                                MacroKernel(
                                    localPackedABufs[r], localCachedSubs[localSubsBase + cs],
                                    cSpan, mcLocal, subNc, localKc, localN,
                                    ic, jc + jStart);
                            }
                        });
                    }
                }
                else
                {
                    // Sequential fallback
                    var packedA = packedABuf;
                    PackA(a, packedA, k, false, ic: 0, mc: System.Math.Min(Mc, m), pc, kc);
                    for (int ic = 0; ic < m; ic += Mc)
                    {
                        int mc = System.Math.Min(Mc, m - ic);
                        if (ic > 0)
                            PackA(a, packedA, k, false, ic, mc, pc, kc);

                        for (int cs = 0; cs < cached.NumColSubBlocks; cs++)
                        {
                            int jStart = cs * cached.ColSubSize;
                            int subNc = (cs == cached.NumColSubBlocks - 1) ? (nc - jStart) : cached.ColSubSize;
                            if (subNc > 0)
                                MacroKernel(
                                    packedA, cached.PackedSubs[subsBase + cs],
                                    c, mc, subNc, kc, n,
                                    ic, jc + jStart);
                        }
                    }
                }
            }
        }
        finally
        {
            if (useParallel2D)
            {
                for (int r = 0; r < numRowBlocks; r++)
                    System.Buffers.ArrayPool<float>.Shared.Return(packedABufs[r]);
            }
        }
    }

#else
    // net471 fallback: no cache, just call the uncached path.
    public static void SgemmWithCachedB(
        System.ReadOnlySpan<float> a, [ReadOnlyOperand] float[] b, System.Span<float> c,
        int m, int k, int n)
    {
        // The SAME precondition as the net5+ definition above. This overload has a twin, and
        // guarding only the one visible on the framework you happen to build locally leaves the
        // other route unprotected: it delegates to the obsolete no-trans shim, which forwards to
        // BlasManaged rather than through any of the guarded paths, so an undersized b arrived at
        // the kernel as an IndexOutOfRangeException instead of a named ArgumentException. Caught by
        // SgemmWithCachedB_ValidatesItsOperands running on the net471 leg.
        if (m > 0 && n > 0 && k > 0)
        {
            ValidateGemmOperands(
                a.Length, k, false,
                b.Length, n, false,
                c.Length, m, k, n);
        }

#pragma warning disable CS0618 // Self-call to the [Obsolete] no-trans shim — SgemmWithCachedB is a net471 wrapper that legitimately delegates here.
        Sgemm(a, b.AsSpan(), c, m, k, n);
#pragma warning restore CS0618
    }
#endif

    // Minimum problem size (m*n*k, count as flops/2) to enable parallel dispatch.
    // Iter 2 (2026-04-11): raised 4M → 20M after measuring that 256² (16.8M) regressed
    // with parallel on a 16-core Ryzen 9 3950X — thread-pool dispatch overhead scales
    // with core count (barrier latency is roughly O(log cores) + per-thread work-steal
    // setup). 512² (134M) and 1024² (1B) are the real winners at 16 cores.
    //
    // Issue #162 context: AiDotNet CI runners have 2 cores (Windows) / 4 cores (Linux).
    // At those core counts, thread-dispatch overhead is much lower, so parallel dispatch
    // becomes beneficial at smaller problem sizes. The fixed 20M threshold leaves 2-core
    // boxes running sequential on medium matmuls that would benefit from parallelism.
    //
    // Scale the threshold linearly with core count, floored at 2M (tiny matmuls never
    // parallelize no matter the core count), capped at 20M (preserves the empirically-
    // tuned iter-2 value at 16+ cores).
    //
    // Example thresholds (computed = 1,310,720 × cores, clamped to [2M, 20M]):
    //   2 cores:  2.62 Mi work-elements  → gates parallel on ~137² and above
    //   4 cores:  5.24 Mi  (CI Linux)
    //   8 cores: 10.48 Mi
    //  16 cores: 20 Mi   (iter 2 cap — unchanged)
    //  32 cores: 20 Mi   (capped)
    /// <summary>
    /// Work threshold (M·K·N) at and above which the SGEMM dispatch will run
    /// the kernel in parallel via Parallel.For. Below this, the kernel runs
    /// sequentially regardless of <see cref="UseParallelGemm"/>. Exposed
    /// internally so callers (e.g. backward MatMul fast paths in
    /// <c>BackwardFunctions</c>) can mirror the gate exactly instead of
    /// hardcoding a duplicate value that drifts when this changes.
    /// </summary>
    internal static long ParallelWorkThreshold => CpuEngineOptions.GemmParallelMinWork ?? s_defaultParallelWorkThreshold;

    private static readonly long s_defaultParallelWorkThreshold = ComputeParallelWorkThreshold();

    /// <summary>
    /// Minimum FMAs a single parallel chunk must carry to justify waking a
    /// <see cref="Helpers.PersistentParallelExecutor"/> worker on the direct-parallel-M
    /// GEMM paths (<see cref="SgemmDirectParallelM"/> and the TransA/TransB variants).
    /// The direct paths bypass <see cref="ParallelWorkThreshold"/> (they are reached via
    /// the #368 thin-M fast path in <c>BlasManaged.TryThinMDirect</c>, not the strategy
    /// dispatcher) and previously split by M-block count alone, so on a many-core box a
    /// tiny N-BEATS-scale GEMM — e.g. [64x256]x[256x256] ≈ 4.2M FMA — was split ~5 ways
    /// (~0.8M FMA/chunk), waking pool workers for microseconds of work while the resident
    /// 32-worker pool spun (measured: ~18 avg-cores of which most was worker re-arm spin,
    /// PyTorch runs the same shape single-threaded). Capping the chunk count so each chunk
    /// carries at least this many FMAs runs those GEMMs SERIAL (pool stays parked) while a
    /// genuinely large GEMM (tens of M+ FMAs) still fans out. Env override:
    /// AIDOTNET_GEMM_MIN_FMAS_PER_CHUNK.
    /// </summary>
    internal static long MinFmasPerParallelChunk => CpuEngineOptions.GemmMinFmasPerChunk; // 1M FMAs/chunk — a [64x96]x[96x256]≈1.5M stays serial,
                                       // a [64x256]x[256x256]≈4.2M fans to ~4 chunks (its measured
                                       // sweet spot), a large MLP/attention GEMM still fans wide.

    /// <summary>
    /// Cap a proposed parallel chunk count so every chunk carries at least
    /// <see cref="MinFmasPerParallelChunk"/> FMAs of work. Returns 1 (serial) when the
    /// total work can't fill even a single chunk beyond the floor. Pure dispatch decision —
    /// does not change numerics (the kernels write disjoint output rows in fixed K order).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int CapDirectChunksByWork(int numChunks, long work)
    {
        if (numChunks <= 1) return numChunks;
        long byWork = work / MinFmasPerParallelChunk;
        if (byWork < 1) return 1;
        return byWork < numChunks ? (int)byWork : numChunks;
    }

    // #653 Phase 1 parallel-work-threshold scaling constants (see ComputeParallelWorkThreshold).
    private const long ParallelFmasPerCore = 256L * 1024;          // ~256K FMAs per woken core
    private const long ParallelWorkFloor = 1L * 1024 * 1024;       // 1M FMAs — tiny GEMMs stay serial
    private const long ParallelWorkCeiling = 4L * 1024 * 1024;     // 4M FMAs — dead-zone cap

    private static long ComputeParallelWorkThreshold()
    {
        // Total FMA work (m*k*n) above which a single SGEMM fans its m-tiles out across the
        // pool. The gate exists to amortize parallel-dispatch overhead — which is governed by
        // the (now cheap, cooperative-pool) per-dispatch cost, so the bar is ~256K FMAs per
        // core that would be woken.
        //
        // #653 Phase 1: the old clamp (max 20M) scaled UP with core count and, on a 16-32 core
        // box, refused to parallelize ANY GEMM below ~20M FMAs. Diffusion/transformer forwards
        // are dominated by GEMMs squarely in the 4-20M "dead zone" (e.g. a [256,256]x[256,256]
        // projection = 16.7M), so those ran fully serial and left the box ~50% idle. Profiled
        // on the #653 attention probe: dropping the cap to ~4M sped the dead-zone block +22%
        // (cpuUtil 67%->77%) with no regression on larger blocks (their GEMMs were already
        // above the bar). The 4M cap means even a 32-core box parallelizes the dead-zone, while
        // the 1M floor keeps genuinely tiny GEMMs (per-head attention, 1x1 convs) serial so
        // they don't pay dispatch for nothing. Override with AIDOTNET_GEMM_PARALLEL_MINWORK.
        int cores = Math.Max(1, Environment.ProcessorCount);
        long scaled = ParallelFmasPerCore * cores;
        if (scaled < ParallelWorkFloor) scaled = ParallelWorkFloor;
        if (scaled > ParallelWorkCeiling) scaled = ParallelWorkCeiling;
        return scaled;
    }

    /// <summary>
    /// Computes C = A * B where A is [m,k], B is [k,n], C is [m,n].
    /// All matrices are in row-major order. C is cleared before computation.
    /// </summary>
    /// <remarks>
    /// K1 (#358): forwarded to <see cref="AiDotNet.Tensors.Engines.BlasManaged.BlasManaged.Gemm{T}"/>
    /// so all ~30 call sites migrate transparently. BlasManaged handles clearing C,
    /// picks (mr, nr) based on AVX availability, and dispatches the right strategy.
    /// The full-trans overload and SgemmAdd/SgemmSequential remain on the old path
    /// (per-call-site migration in later K tasks).
    /// </remarks>
    [Obsolete("Use BlasManaged.Gemm<float>() directly. This no-trans shim forwards to it transparently and will be removed one release after v" +
              "1.0. See docs/superpowers/specs/2026-05-16-blas-managed-design.md for migration guidance.")]
    [MethodImpl(Hot)]
    public static void Sgemm(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m,
        int k,
        int n)
    {
        // Match original contract for degenerate shapes (k=0 etc.) where
        // BlasManaged isn't called: callers expect a zeroed C. On the normal
        // forwarding path BlasManaged.Gemm<float> owns overwrite semantics,
        // so a pre-dispatch Clear() would write C twice — wasted memory
        // bandwidth on the hot path (CodeRabbit #366).
        if (m <= 0 || n <= 0 || k <= 0)
        {
            c.Clear();
            return;
        }

        // DisableAutotune: use the static heuristic directly, no autotune cache
        // read/write and no global stats increment. The shim path is a transparent
        // pass-through; autotune learning belongs in callers that call Gemm<T> directly.
        AiDotNet.Tensors.Engines.BlasManaged.BlasManaged.Gemm<float>(
            a, lda: k, transA: false,
            b, ldb: n, transB: false,
            c, ldc: n,
            m, n, k,
            new AiDotNet.Tensors.Engines.BlasManaged.BlasOptions<float>
            {
                PackingMode = AiDotNet.Tensors.Engines.BlasManaged.PackingMode.DisableAutotune
            });
    }

    /// <summary>
    /// Consult <see cref="Helpers.Autotune.AutotuneCache"/> for a cached
    /// winner of the SGEMM dispatch choice at this shape. Returns the
    /// default <see cref="UseParallelGemm"/> when there's no hit.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool ResolveParallelFromAutotune(int m, int n, int k)
    {
        var choice = Helpers.Autotune.AutotuneCache.Lookup(
            Helpers.Autotune.BuiltInCatalog.SGEMM,
            new Helpers.Autotune.ShapeProfile(m, n, k));
        if (choice is null) return UseParallelGemm;
        // Variant strings come from BuiltInCatalog.SgemmVariants.
        return choice.Variant == "parallel";
    }

    /// <summary>
    /// Sequential SGEMM — forces the tiled kernel to run without internal parallelism
    /// even when work would normally exceed <see cref="ParallelWorkThreshold"/>.
    ///
    /// Use this inside an outer <c>Parallel.For</c> that already provides parallelism
    /// (e.g. per-head attention where the batch*heads loop parallelizes per slice):
    /// letting SgemmTiled also spawn workers would over-subscribe and create more tasks
    /// than cores, hurting throughput. This overload threads an <c>allowParallel=false</c>
    /// flag through the dispatch instead of mutating the shared <see cref="UseParallelGemm"/>
    /// field, so it is safe to call concurrently from many worker threads.
    /// </summary>
    [MethodImpl(Hot)]
    public static void SgemmSequential(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m, int k, int n)
    {
#if NET5_0_OR_GREATER
        // Direct-2D kernel overwrites every output element without reading c, so skip the redundant c.Clear().
        if (m > 0 && n > 0 && k > 0 && UsesDirect2D(m, k, n))
        {
            ValidateGemmOperands(a.Length, k, false, b.Length, n, false, c.Length, m, k, n);
            if (TrySgemmDirectParallel2D(a, k, b, n, c, m, k, n, allowParallel: false))
                return;
        }
#endif
        c.Clear();
        SgemmAddInternal(a, k, false, b, n, false, c, m, k, n, allowParallel: false, clearedOutput: true);
    }

    /// <summary>
    /// Sequential (single-threaded) SGEMM with optional transpose flags for A and/or B.
    /// Used by batched matmul backward to compute dA = grad @ B^T and dB = A^T @ grad
    /// without materializing transposed copies.
    /// </summary>
    [MethodImpl(Hot)]
    public static void SgemmSequential(
        ReadOnlySpan<float> a, int lda, bool transA,
        ReadOnlySpan<float> b, int ldb, bool transB,
        Span<float> c,
        int m, int k, int n)
    {
        c.Clear();
        SgemmAddInternal(a, lda, transA, b, ldb, transB, c, m, k, n, allowParallel: false, clearedOutput: true);
    }

#if NET5_0_OR_GREATER
    // The packing kernels these share are .NET 5+ only.
    /// <summary>
    /// Whether <see cref="SgemmSharedA"/> beats one <see cref="SgemmSequential"/> per pair: when the per-pair GEMM
    /// would pack A (it misses the unpacked direct kernel), since that packing is what sharing saves. Where the direct
    /// kernel applies it won, e.g. b128 [960,160]x[160,16] 0.82 ms against 0.97 shared; [320,960]x[960,16] took
    /// 1.77 ms shared against 3.42 per pair.
    /// </summary>
    internal static bool PrefersSharedA(int m, int k, int n)
        => n <= Nc && !(n >= Nr && n % 8 == 0 && k <= SmallMatmulKThreshold && (long)m * k * n <= SmallMatmulWorkThreshold);

    /// <summary>Column-tile width of <see cref="SgemmSharedAColumns"/>: four micro-kernel panels.</summary>
    private const int SharedAColumnTile = 4 * Nr;

    /// <summary>
    /// A 1x1 convolution over small maps as one GEMM across the batch: out[b, o, p] = sum_i A[o, i] * x[b, i, p], with
    /// the batch's (image, pixel) pairs as one run of <c>count * hw</c> columns. Per image there are only hw columns
    /// (1 at 1x1, 4 at 2x2), so a per-image GEMM filled 1/16 or 1/4 of each 16-wide micro-tile. A and every column tile
    /// of the input are packed once, in parallel; then each (column tile, row block) task runs the micro-kernels into a
    /// private tile and scatters it to the images' outputs. Every output is summed by one task in one order, so the
    /// result does not depend on the thread count.
    /// </summary>
    internal static void SgemmSharedAColumns(
        [ReadOnlyOperand] float[] a, int aOffset, [ReadOnlyOperand] float[] x, int xOffset, int xImageStride, float[] c, int cOffset, int cImageStride,
        int m, int k, int hw, int count)
    {
        if (!PackedKernelsSupported)
        {
            SharedAPerPair(a, aOffset, x, xOffset, xImageStride, c, cOffset, cImageStride, m, k, hw, count);
            return;
        }
        int columns = count * hw;
        int tiles = (columns + SharedAColumnTile - 1) / SharedAColumnTile;
        int depthBlocks = (k + Kc - 1) / Kc;
        // Enough row blocks that tiles x row blocks keeps every thread busy, each still several micro-panels tall.
        int wantedTasks = 2 * Math.Max(1, Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
        int rowBlocksWanted = Math.Max(1, (wantedTasks + tiles - 1) / tiles);
        int mc = Math.Min(SmallMc, Math.Max(4 * Mr, (((m + rowBlocksWanted - 1) / rowBlocksWanted + Mr - 1) / Mr) * Mr));
        int rowBlocks = (m + mc - 1) / mc;

        var packedA = new float[depthBlocks * rowBlocks][];
        var packedX = new float[depthBlocks * tiles][];
        var aSource = new ReadOnlyMemory<float>(a, aOffset, m * k);
        try
        {
            // PackA pads a block to whole Mr-row panels (SmallMc is not a multiple of Mr).
            for (int i = 0; i < packedA.Length; i++) packedA[i] = ArrayPool<float>.Shared.Rent((mc + Mr - 1) / Mr * Mr * Kc);
            for (int i = 0; i < packedX.Length; i++) packedX[i] = ArrayPool<float>.Shared.Rent(Kc * SharedAColumnTile);
            Helpers.CpuParallelSettings.ParallelForOrSerial(0, packedA.Length + packedX.Length, (long)(m + columns) * k, job =>
            {
                if (job < packedA.Length)
                {
                    int pc = (job / rowBlocks) * Kc, ic = (job % rowBlocks) * mc;
                    PackA(aSource.Span, packedA[job], k, false, ic, Math.Min(mc, m - ic), pc, Math.Min(Kc, k - pc));
                }
                else
                {
                    int block = job - packedA.Length;
                    int pBlock = block / tiles, tile = block % tiles;
                    PackColumnTile(x, xOffset, xImageStride, hw, pBlock * Kc, Math.Min(Kc, k - pBlock * Kc),
                        tile * SharedAColumnTile, Math.Min(SharedAColumnTile, columns - tile * SharedAColumnTile),
                        packedX[block]);
                }
            }, deterministicSafe: true);

            Helpers.CpuParallelSettings.ParallelForOrSerial(0, tiles * rowBlocks, 2L * m * k * columns, task =>
            {
                int tile = task / rowBlocks, rBlock = task % rowBlocks;
                int col0 = tile * SharedAColumnTile, cols = Math.Min(SharedAColumnTile, columns - col0);
                int ic = rBlock * mc, rows = Math.Min(mc, m - ic);
                var local = t_sharedAColumnTile;
                if (local is null || local.Length < SmallMc * SharedAColumnTile)
                    t_sharedAColumnTile = local = new float[SmallMc * SharedAColumnTile];
                var tileSpan = new Span<float>(local, 0, rows * cols);
                tileSpan.Clear();
                for (int pBlock = 0; pBlock < depthBlocks; pBlock++)
                    MacroKernel(packedA[pBlock * rowBlocks + rBlock], packedX[pBlock * tiles + tile], tileSpan,
                        rows, cols, Math.Min(Kc, k - pBlock * Kc), cols, 0, 0);
                for (int j = 0; j < cols; j++)
                {
                    int column = col0 + j, image = column / hw, pixel = column - image * hw;
                    int dst = cOffset + image * cImageStride + ic * hw + pixel;
                    for (int r = 0; r < rows; r++) c[dst + r * hw] = local[r * cols + j];
                }
            }, deterministicSafe: true);
        }
        finally
        {
            foreach (var block in packedA) if (block is not null) ArrayPool<float>.Shared.Return(block);
            foreach (var block in packedX) if (block is not null) ArrayPool<float>.Shared.Return(block);
        }
    }

    [ThreadStatic] private static float[]? t_sharedAColumnTile;

    /// <summary>
    /// The shared-A entry points on a host without AVX2+FMA: one <see cref="SgemmSequential"/> per pair, which routes
    /// to the portable path there. Both entry points pack for and call <see cref="MacroKernel"/>, whose intrinsics
    /// throw PlatformNotSupportedException without that ISA (see <see cref="PackedKernelsSupported"/>); unguarded,
    /// every stride-1 1x1 convolution on a small map threw under DOTNET_EnableAVX2=0 (ooples/AiDotNet#2388). Each
    /// pair is still written by one sequential GEMM, so the result does not depend on the thread count.
    /// </summary>
    private static void SharedAPerPair([ReadOnlyOperand] float[] a, int aOffset, [ReadOnlyOperand] float[] b, int bOffset, int bStride, float[] c,
        int cOffset, int cStride, int m, int k, int n, int count)
    {
        Helpers.CpuParallelSettings.ParallelForOrSerial(0, count, 2L * count * m * k * n, pair =>
            SgemmSequential(
                new ReadOnlySpan<float>(a, aOffset, m * k),
                new ReadOnlySpan<float>(b, bOffset + pair * bStride, k * n),
                new Span<float>(c, cOffset + pair * cStride, m * n),
                m, k, n),
            deterministicSafe: true);
    }

    /// <summary>
    /// Packs input rows [pc, pc + kc) of columns [col0, col0 + cols) of the batch-as-columns view (column = image * hw +
    /// pixel) into the micro-kernel's B layout: Nr-wide panels, each kc x Nr, columns past the end zero.
    /// </summary>
    private static void PackColumnTile([ReadOnlyOperand] float[] x, int xOffset, int xImageStride, int hw, int pc, int kc, int col0,
        int cols, float[] packed)
    {
        Span<int> source = stackalloc int[Nr];
        int panels = (cols + Nr - 1) / Nr;
        for (int panel = 0; panel < panels; panel++)
        {
            int width = Math.Min(Nr, cols - panel * Nr);
            for (int j = 0; j < width; j++)
            {
                int column = col0 + panel * Nr + j, image = column / hw;
                source[j] = xOffset + image * xImageStride + (column - image * hw) + pc * hw;
            }
            int baseIndex = panel * kc * Nr;
            for (int kk = 0; kk < kc; kk++)
            {
                int row = baseIndex + kk * Nr, step = kk * hw;
                for (int j = 0; j < width; j++) packed[row + j] = x[source[j] + step];
                for (int j = width; j < Nr; j++) packed[row + j] = 0f;
            }
        }
    }

    // Per-thread packing buffer for one pair's B panel.
    [ThreadStatic] private static float[]? t_sharedAPackedB;

    /// <summary>
    /// Computes C_i = A · B_i for <paramref name="count"/> independent [k, n] / [m, n] pairs that share one [m, k] A,
    /// as a 1x1 convolution does with its weight over a batch of images. A is packed once, not once per pair: with a
    /// small n (a 4x4 or 8x8 map) repacking the weight for every image cost more than the multiply. Pairs run in
    /// parallel, each written by one sequential pass in a fixed order, so the result does not depend on the thread
    /// count and matches <see cref="SgemmSequential"/> on each pair.
    /// </summary>
    internal static void SgemmSharedA(
        [ReadOnlyOperand] float[] a, int aOffset, [ReadOnlyOperand] float[] b, int bOffset, int bStride, float[] c, int cOffset, int cStride,
        int m, int k, int n, int count)
    {
        if (n > Nc) throw new ArgumentOutOfRangeException(nameof(n), $"n must be at most {Nc}.");
        if (!PackedKernelsSupported)
        {
            SharedAPerPair(a, aOffset, b, bOffset, bStride, c, cOffset, cStride, m, k, n, count);
            return;
        }
        int mc0 = SmallMc;
        int rowBlocks = (m + mc0 - 1) / mc0, depthBlocks = (k + Kc - 1) / Kc;
        int packedASize = ((mc0 + Mr - 1) / Mr) * Mr * Kc;
        var packedA = new float[rowBlocks * depthBlocks][];
        var aSpanSource = new ReadOnlyMemory<float>(a, aOffset, m * k);
        try
        {
            for (int i = 0; i < packedA.Length; i++) packedA[i] = ArrayPool<float>.Shared.Rent(packedASize);
            Helpers.CpuParallelSettings.ParallelForOrSerial(0, packedA.Length, (long)m * k, block =>
            {
                int pc = (block / rowBlocks) * Kc, ic = (block % rowBlocks) * mc0;
                PackA(aSpanSource.Span, packedA[block], k, false, ic, Math.Min(mc0, m - ic), pc, Math.Min(Kc, k - pc));
            }, deterministicSafe: true);

            // Tile N into L2-resident panels so packedB stays hot in L2 across all rowBlocks of A.
            // Target ~64-128 KB per thread for packedB: e.g. kc=64 * 256 * 4 = 64 KB.
            const int SharedANcTile = 256;
            int ncTile = Math.Min(n, SharedANcTile);
            int packedBSize = Math.Min(Kc, k) * (((ncTile + Nr - 1) / Nr) * Nr);
            Helpers.CpuParallelSettings.ParallelForOrSerial(0, count, 2L * count * m * k * n, pair =>
            {
                var packedB = t_sharedAPackedB;
                if (packedB is null || packedB.Length < packedBSize) t_sharedAPackedB = packedB = new float[packedBSize];
                var bPair = new ReadOnlySpan<float>(b, bOffset + pair * bStride, k * n);
                var cPair = new Span<float>(c, cOffset + pair * cStride, m * n);
                cPair.Clear();
                for (int pBlock = 0; pBlock < depthBlocks; pBlock++)
                {
                    int pc = pBlock * Kc, kc = Math.Min(Kc, k - pc);
                    for (int jc = 0; jc < n; jc += ncTile)
                    {
                        int nc = Math.Min(ncTile, n - jc);
                        PackB(bPair, packedB, n, false, pc, kc, jc, nc);
                        for (int rBlock = 0; rBlock < rowBlocks; rBlock++)
                        {
                            int ic = rBlock * mc0;
                            MacroKernel(packedA[pBlock * rowBlocks + rBlock], packedB, cPair, Math.Min(mc0, m - ic), nc, kc, n, ic, jc);
                        }
                    }
                }
            }, deterministicSafe: true);
        }
        finally
        {
            foreach (var block in packedA)
                if (block is not null) ArrayPool<float>.Shared.Return(block);
        }
    }

#endif

    /// <summary>Sequential recurrent projection with a write-first direct kernel.
    /// Only the store-only route skips clearing; other shapes retain normal dispatch.</summary>
    internal static void SgemmRecurrentOverwrite(
        ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int k, int n)
    {
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && m >= Mr && k > 0 && k <= 512
            && n >= Nr && n % 8 == 0 && (long)m * k * n <= SmallMatmulWorkThreshold)
        {
            ValidateGemmOperands(a.Length, k, false, b.Length, n, false, c.Length, m, k, n);
            SgemmDirect(a, k, b, n, c, m, k, n, clearedOutput: true);
            return;
        }
#endif
        SgemmSequential(a, b, c, m, k, n);
    }

    /// <summary>
    /// Runs the managed SGEMM implementation under an explicit per-call execution policy for autotuning.
    /// </summary>
    /// <remarks>
    /// This bypasses the process-wide <see cref="UseParallelGemm"/> switch. It lets startup and background
    /// tuning compare both policies without changing the behavior of concurrent production GEMM calls.
    /// </remarks>
    internal static void SgemmForAutotune(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m,
        int k,
        int n,
        SgemmExecutionMode executionMode)
    {
        if (!Enum.IsDefined(typeof(SgemmExecutionMode), executionMode))
            throw new ArgumentOutOfRangeException(nameof(executionMode));

        c.Clear();
        SgemmAddInternal(
            a, k, false,
            b, n, false,
            c, m, k, n,
            allowParallel: executionMode == SgemmExecutionMode.Parallel,
            clearedOutput: true);
    }

    /// <summary>
    /// Computes C = op(A) * op(B) with optional transpose on either operand.
    /// op(X) = X when transX=false, op(X) = X^T when transX=true.
    /// lda/ldb are the leading dimensions (row strides) of the source storage.
    /// This enables zero-copy matmul on transposed stride-based views.
    /// </summary>
    [MethodImpl(Hot)]
    public static void Sgemm(
        ReadOnlySpan<float> a, int lda, bool transA,
        ReadOnlySpan<float> b, int ldb, bool transB,
        Span<float> c,
        int m, int k, int n)
    {
        // Before the JIT / oneDNN fast paths below, which take fixed pointers of their own and
        // would therefore bypass the check in SgemmAddInternal.
        if (m > 0 && n > 0 && k > 0)
        {
            ValidateGemmOperands(
                a.Length, lda, transA,
                b.Length, ldb, transB,
                c.Length, m, k, n);
        }

        // A few rows of A against a B stored [n, k]: one dot product per output (see SgemmSkinnyTransB). The paths
        // below transposed all of B per call for this shape: 51 ms for one row against a [51865, 384] table.
        if (QualifiesForSkinnyTransB(transA, transB, m, k, n))
        {
            c.Slice(0, (int)((long)m * n)).Clear();
            SgemmSkinnyTransB(a, lda, b, ldb, c, m, k, n, allowParallel: UseParallelGemm);
            return;
        }

#if NETCOREAPP
#if NET5_0_OR_GREATER
        // A tall product with a large A: row blocks that read A once, ahead of the column-panel route (see
        // PrefersTallMForBigA). A transposed B is small here and is transposed once. Both store all of C.
        if (UseParallelGemm && !transA && lda == k && (transB ? ldb == k : ldb == n) && PrefersTallMForBigA(m, k, n))
        {
            if (!transB)
            {
                SgemmTallM(a, lda, b, ldb, c, m, k, n, clearedOutput: true, allowParallel: true);
                return;
            }
            float[] bt = Helpers.ThreadLocalTensorCache<float>.RentOrAllocateExact(k * n);
            try
            {
                SimdTranspose.Transpose(b.Slice(0, n * k), bt, n, k);
                SgemmTallM(a, lda, bt, n, c, m, k, n, clearedOutput: true, allowParallel: true);
            }
            finally
            {
                Helpers.ThreadLocalTensorCache<float>.TryReturn(bt);
            }
            return;
        }
#endif

        // Direct-2D first where it applies, as in SgemmAddInternal (measured faster than the column panel on every
        // shape both take). Its store kernels write every element of C, so C is not cleared first (that pass was ~3%
        // of a CPU MLP training step); any route below overwrites C if it declines.
        if (UseParallelGemm && !transA && !transB && lda == k && ldb == n && UsesDirect2D(m, k, n))
        {
            if (TrySgemmDirectParallel2D(a, lda, b, ldb, c, m, k, n, allowParallel: true))
                return;
        }

        // Column-panel direct GEMM where it wins (see PrefersParallelN): ahead of the JIT small-K,
        // OpenBLAS and M-sliced routes below, which it beats at every shape it accepts. The store
        // kernels overwrite C, so no Clear is needed.
        if (UseParallelGemm && !transA && !transB && lda == k && ldb == n && PrefersParallelN(m, k, n))
        {
            SgemmDirectParallelN(a, lda, b, ldb, c, m, k, n, clearedOutput: true);
            return;
        }

        // A·Bᵀ with B stored [n x k] (attention scores, and x·Wᵀ for weights stored [out x in]):
        // transpose B once (SIMD, recycled scratch) and take the column-panel path. The transB direct
        // route re-reads B column-strided for every 6-row block: Q[512x64]·Kᵀ took 291 µs against
        // 19 µs (transpose) + 59 µs here.
        if (UseParallelGemm && !transA && transB && lda == k && ldb == k && PrefersParallelN(m, k, n)
            && (long)k * n * sizeof(float) <= ParallelNMaxABytes)
        {
            float[] bt = Helpers.ThreadLocalTensorCache<float>.RentOrAllocateExact(k * n);
            try
            {
                SimdTranspose.Transpose(b.Slice(0, n * k), bt, n, k);
                SgemmDirectParallelN(a, lda, bt, n, c, m, k, n, clearedOutput: true);
            }
            finally
            {
                Helpers.ThreadLocalTensorCache<float>.TryReturn(bt);
            }
            return;
        }

        // (lda==k, ldb==n). Beats managed + oneDNN on small-K/N, on our own pool.
        if (_jitGemm && !transA && !transB && lda == k && ldb == n
            && JitGemmAvx2.TryMultiply(a, b, c, m, n, k))
            return;

        // oneDNN JIT'd GEMM (opt-in). Catches the fused-MHA QKV + output-projection
        // GEMMs (no transpose, row-major contiguous: lda==k, ldb==n) where oneDNN's
        // brgemm is 5-8× the managed kernel. Size-gated; the tiny per-head SDPA uses
        // SgemmSequential (separate entry) so it stays on the managed path.
        if (_oneDnnGemm && !transA && !transB && lda == k && ldb == n
            && (long)m * k * n >= 262_144)
        {
            unsafe
            {
                fixed (float* pa = a, pb = b, pc = c)
                {
                    if (Helpers.OneDnnProvider.TrySgemm(pa, pb, pc, m, k, n))
                        return;
                }
            }
        }

        // Small-K asm panel kernel (default on): beats managed AND OpenBLAS at K<=128
        // with enough row-blocks to parallelize (the transformer's FFN/QKV GEMMs).
        // 285/260 GF/s vs 111/93 managed on FFN/QKV b32. The 6-row A panel stays
        // L1-resident at small K, so the 6xN kernel streams B once with no per-tile
        // managed->native transition.
        if (_jitSmallK && JitGemmAvx2.Available && !transA && !transB && lda == k && ldb == n
            && k <= JitSmallKMaxK && m >= 6 && m <= JitSmallKMaxM && n >= 16
            && (long)m * n * k >= JitSmallKMinWork && (long)m * n * k <= JitSmallKMaxWork)
        {
            JitGemmAvx2.RunJit(a, b, c, m, n, k);
            return;
        }
#endif
#if NET5_0_OR_GREATER
        // Both routes store every element of C, so C need not be cleared first: for a freshly allocated gradient the clear
        // was also the first touch of its pages (~2.6% of a fused-attention training step's main-thread time).
        if (QualifiesForTallM(transA, transB, m, k, n))
        {
            SgemmTallM(a, lda, b, ldb, c, m, k, n, clearedOutput: true, allowParallel: UseParallelGemm);
            return;
        }
        if (QualifiesForLargeK(transA, transB, lda, m, k, n))
        {
            SgemmLargeK(a, lda, transA, b, ldb, c, m, k, n, clearedOutput: true, allowParallel: UseParallelGemm);
            return;
        }
#endif
        c.Clear();
        SgemmAddInternal(a, lda, transA, b, ldb, transB, c, m, k, n, allowParallel: UseParallelGemm, clearedOutput: true);
    }

    /// <summary>
    /// Computes C = beta*C + A*B. When beta=0, overwrites C (clears first).
    /// When beta=1, accumulates into C. Matches BLAS sgemm semantics.
    /// </summary>
    [MethodImpl(Hot)]
    public static void Sgemm(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m, int k, int n,
        float beta)
    {
        bool clearedC = false;
        if (beta == 0f)
        {
            c.Clear();
            clearedC = true;
        }
        else if (beta != 1f)
        {
            for (int i = 0; i < c.Length; i++)
                c[i] *= beta;
        }
        // clearedC=true allows the small-matmul fast path to use store-only kernels
        // (saves load-add per micro-tile). beta=1 uses load-add-store accumulate.
        SgemmAddInternal(a, k, false, b, n, false, c, m, k, n, allowParallel: UseParallelGemm, clearedOutput: clearedC);
    }

    /// <summary>
    /// Computes C += A * B (accumulates into C without clearing).
    /// </summary>
    [MethodImpl(Hot)]
    public static void SgemmAdd(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m,
        int k,
        int n)
    {
        SgemmAdd(a, k, false, b, n, false, c, m, k, n);
    }

    /// <summary>
    /// Computes C += op(A) * op(B) with stride and transpose support.
    /// </summary>
    [MethodImpl(Hot)]
    public static void SgemmAdd(
        ReadOnlySpan<float> a, int lda, bool transA,
        ReadOnlySpan<float> b, int ldb, bool transB,
        Span<float> c,
        int m, int k, int n)
    {
        // SgemmAdd is C += A·B by definition — do NOT pass clearedOutput=true here.
        SgemmAddInternal(a, lda, transA, b, ldb, transB, c, m, k, n, allowParallel: UseParallelGemm, clearedOutput: false);
    }

    /// <summary>
    /// Shared implementation of C += op(A) * op(B) with an explicit parallel gate.
    /// Used by both <see cref="SgemmAdd"/> (allowParallel=true) and
    /// <see cref="SgemmSequential"/> (allowParallel=false). Threading the flag here
    /// avoids races on the global <see cref="UseParallelGemm"/> field when the
    /// caller is itself inside a parallel region.
    ///
    /// <paramref name="clearedOutput"/> (iter 39): when true, the caller has just
    /// zeroed C, so SgemmDirect can use store-only kernels (skip the load-add at
    /// kernel exit, saving ~10-15 µs per per-head-attn matmul). False for the
    /// SgemmAdd accumulate path. SgemmTiled doesn't currently use this flag —
    /// the packed micro-kernels still load-add-store because they accumulate
    /// across multiple Kc-tiles into the same C location.
    /// </summary>
    [MethodImpl(Hot)]

    /// <summary>
    /// Rejects operand spans that are too small for the requested shape and strides.
    /// </summary>
    /// <remarks>
    /// <para>
    /// THE KERNELS WALK RAW POINTERS. <see cref="SgemmDirect"/> and the packed paths take
    /// <c>fixed</c> pointers into <paramref name="a"/>, <paramref name="b"/> and
    /// <paramref name="c"/> and index them with lda / ldb / n. Nothing checked those spans were
    /// large enough, so a caller that got a stride wrong did not get an exception - it read and
    /// wrote past the end of the buffer. Observed as
    /// <c>System.AccessViolationException: Attempted to read or write protected memory</c> raised
    /// inside <c>SgemmDirect</c> on a backward pass, which kills the process outright: no catch
    /// block runs, no shapes are reported, and a test host dies with "Test host process crashed".
    /// </para>
    /// <para>
    /// The check is integer arithmetic on values already in registers, once per GEMM, against
    /// kernels that then do m*n*k FMAs - it is not measurable. What it buys is that an undersized
    /// operand becomes an <see cref="ArgumentException"/> naming the operand, its shape, its
    /// stride and the length it needed, at the boundary where the caller is still on the stack.
    /// </para>
    /// <para>
    /// Row-major minimums, transpose-aware. A is [m,k] read with row stride lda, or [k,m] when
    /// <paramref name="transA"/>; B is [k,n] with row stride ldb, or [n,k] when
    /// <paramref name="transB"/>; C is [m,n] with row stride n. The last row needs only its own
    /// columns, hence (rows-1)*stride + cols rather than rows*stride - a caller passing an exactly
    /// sized final row is legal and must not be rejected.
    /// </para>
    /// </remarks>
    private static void ValidateGemmOperands(
        int aLength, int lda, bool transA,
        int bLength, int ldb, bool transB,
        int cLength,
        int m, int k, int n)
    {
        int aRows = transA ? k : m;
        int aCols = transA ? m : k;
        int bRows = transB ? n : k;
        int bCols = transB ? k : n;

        if (lda < aCols)
        {
            throw new ArgumentException(
                $"GEMM operand A has row stride lda={lda} but {aCols} columns; the stride must be "
                    + "at least the column count.", nameof(lda));
        }

        if (ldb < bCols)
        {
            throw new ArgumentException(
                $"GEMM operand B has row stride ldb={ldb} but {bCols} columns; the stride must be "
                    + "at least the column count.", nameof(ldb));
        }

        long needA = (long)(aRows - 1) * lda + aCols;
        if (aLength < needA)
        {
            throw new ArgumentException(
                $"GEMM operand A is {aLength} elements but [{aRows}x{aCols}] at lda={lda} needs "
                    + $"{needA} (m={m}, k={k}, n={n}, transA={transA}).", "a");
        }

        long needB = (long)(bRows - 1) * ldb + bCols;
        if (bLength < needB)
        {
            throw new ArgumentException(
                $"GEMM operand B is {bLength} elements but [{bRows}x{bCols}] at ldb={ldb} needs "
                    + $"{needB} (m={m}, k={k}, n={n}, transB={transB}).", "b");
        }

        long needC = (long)m * n;
        if (cLength < needC)
        {
            throw new ArgumentException(
                $"GEMM output C is {cLength} elements but [{m}x{n}] needs {needC}.", "c");
        }
    }

    [MethodImpl(Hot)]
    internal static void SgemmAddInternal(
        ReadOnlySpan<float> a, int lda, bool transA,
        ReadOnlySpan<float> b, int ldb, bool transB,
        Span<float> c,
        int m, int k, int n,
        bool allowParallel,
        bool clearedOutput = false)
    {
        // Degenerate shapes are a documented quiet no-op, and the kernels never touch the
        // operands, so validating them would reject callers the contract accepts - an empty c or
        // an unused ldb is legal when there is no work to do.
        if (m > 0 && n > 0 && k > 0)
        {
            ValidateGemmOperands(
                a.Length, lda, transA,
                b.Length, ldb, transB,
                c.Length, m, k, n);
        }

        // A few rows of A against a B stored [n, k]: one dot product per output, B streamed once (see
        // SgemmSkinnyTransB). Every path below materialized a transposed copy of B per call for this shape.
        if (QualifiesForSkinnyTransB(transA, transB, m, k, n))
        {
            SgemmSkinnyTransB(a, lda, b, ldb, c, m, k, n, allowParallel);
            return;
        }

        // batch=1 / small-M, large-N, no-transpose: parallelize over N (output features). The
        // small-matmul fast path below requires m >= Mr and SgemmDirectParallelM requires m >= 64,
        // so a tiny-M GEMM (foundation-model batch=1 / decode forward, fused QKV/FFN projections)
        // otherwise runs single-threaded over a huge N. N-partitioning saturates the cores even at
        // m=1. Gated above ParallelWorkThreshold so small GEMMs stay serial (dispatch would
        // dominate). Race-free: each worker owns a disjoint column range (overwrite or accumulate).
        if (allowParallel && !transA && !transB && UsesParallelColumnsForFewRows(m, k, n))
        {
            SgemmNParallelSmallM(a, lda, b, ldb, c, m, k, n, clearedOutput);
            return;
        }
#if NET5_0_OR_GREATER
        // Not gated on allowParallel: the same shape must sum in the same order on one thread or many. .NET 5+ only,
        // like the direct kernels each slice runs.
        if (QualifiesForTallM(transA, transB, m, k, n))
        {
            SgemmTallM(a, lda, b, ldb, c, m, k, n, clearedOutput, allowParallel);
            return;
        }
        if (QualifiesForLargeK(transA, transB, lda, m, k, n))
        {
            SgemmLargeK(a, lda, transA, b, ldb, c, m, k, n, clearedOutput, allowParallel);
            return;
        }
        if (!t_inSplitK && QualifiesForSplitK(transA, transB, m, k, n))
        {
            SgemmSplitK(a, lda, b, ldb, c, m, k, n, clearedOutput, allowParallel);
            return;
        }

        // Ahead of the column panel below: on the shapes both take, direct-2D measured 75 vs 150 us (16x576x1024),
        // 114 vs 183 (64x784x512), 174 vs 186 (32x144x4096) and tied at 128x512x512. The column panel still serves
        // what direct-2D does not (accumulating output, shapes past its bounds).
        // Small-M (training-batch) GEMMs: the direct kernel fanned over both output axes. Ahead of the
        // paths below, which split only rows (too few at m <= 192) or pack A in one task per K panel.
        // Partition-independent results; see SimdGemm.DirectParallel2D.cs.
        // Gated on shape only (allowParallel just picks the chunk count), so a gated GEMM computes the same
        // bits whether or not it may fan out.
        if (clearedOutput && !transA && !transB && UsesDirect2D(m, k, n)
            && TrySgemmDirectParallel2D(a, lda, b, ldb, c, m, k, n, allowParallel))
            return;

        // Column-panel split where it wins (see PrefersParallelN). Here for SgemmAdd (accumulate) and
        // the strided entry points; Sgemm checks it before its own fast paths.
        // Every path below slices M (SgemmDirectParallelM needs m >= 64) and SgemmNParallelSmallM
        // takes only m <= 8, so 9 <= m < 64 ran on one thread however large n was — the core GEMM of
        // every conv layer with 9-63 output channels. A [32x144]·[144x4096] GEMM (1x16x64x64 conv,
        // 32 filters) took 611 µs at 1, 16 and 128 threads alike.
        if (allowParallel && !transA && !transB && PrefersParallelN(m, k, n))
        {
            SgemmDirectParallelN(a, lda, b, ldb, c, m, k, n, clearedOutput);
            return;
        }

        if (Avx2.IsSupported && Fma.IsSupported && m >= Mr && n > 0)
        {
            // Iter 34: small-matmul fast path — no packing, direct 6×16 FMA
            // with fully vectorized masked edge kernels (proper fix for iter
            // 29's scalar-edge disaster). Targets per-head-attention shapes
            // where SgemmTiled's PackA + PackB + parallel dispatch overhead
            // dominates the compute time (MKL hits ~85µs, we hit ~163µs in
            // iter 18c/31/33 — ~2× MKL gap is pure packing overhead).
            //
            // Gate conditions (all required):
            //   - work ≤ SmallMatmulWorkThreshold (8M FMAs): above this,
            //     SgemmTiled's packing cost amortizes and is competitive
            //   - k ≤ SmallMatmulKThreshold (512): keeps 6-row A panel at
            //     ≤ 12KB in L1d during the inner kernel
            //   - no transpose: direct-stride path only handles row-major
            //   - (n % 8 == 0) OR n >= Nr+8: ensures N-edges are 8-aligned
            //     (handled by DirectKernel6x8 / masked 6×8) or big enough to
            //     fall through to the normal split. For DiT-XL shapes n=256
            //     and n=72 both have n % 8 == 0.
            long directWork = (long)m * k * n;
            // Tall-thin gate: M≥256, K≤256, work ≤ 4G.
            // Targets transformer GEMMs that fall above the standard
            // small-matmul threshold but where SgemmTiled's two-phase
            // dispatch starves PersistentParallelExecutor (measured: 5-12
            // active cores of 32 on M=2048,K=128,N=384). SgemmDirectParallelM
            // skips packing and dispatches Mr=6 row blocks → near-32-core
            // saturation for M=2048. Same n%8==0 alignment requirement as
            // the standard gate so the masked-tail kernel handles narrow-N
            // cleanly.
            bool tallThin = !transA && !transB
                && n >= Nr
                && (n % 8 == 0)
                && m >= TallThinMatmulMinM
                && k <= TallThinMatmulKThreshold
                && directWork <= TallThinMatmulWorkThreshold;

            if (!transA && !transB
                && n >= Nr
                && (directWork <= SmallMatmulWorkThreshold || tallThin)
                && (k <= SmallMatmulKThreshold || tallThin)
                && (n % 8 == 0))
            {
                // #209 close-parity: parallel-M dispatcher for medium shapes.
                // SgemmDirect itself is single-threaded; for 256³ MatMul (16M FMAs)
                // that left 15 cores idle. Parallel-M splits the outer-M loop
                // across cores via PersistentParallelExecutor (~5 µs dispatch).
                // Gate at 4M FMAs + m >= 64 (enough Mr=6 blocks to slice).
                if (allowParallel
                    && directWork >= ParallelDirectWorkThreshold
                    && m >= ParallelDirectMinM)
                {
                    SgemmDirectParallelM(a, lda, b, ldb, c, m, k, n, clearedOutput);
                    return;
                }
                SgemmDirect(a, lda, b, ldb, c, m, k, n, clearedOutput);
                return;
            }

            if (!transA && !transB
                && n < Nr
                && directWork <= SmallMatmulWorkThreshold
                && k <= SmallMatmulKThreshold)
            {
                SgemmDirectNarrowN(a, lda, b, ldb, c, m, k, n, clearedOutput);
                return;
            }

            // #209 close-parity: AttentionQKT (Q·K^T) and other transB=true
            // small-K shapes were forced through SgemmTiled's packed path.
            // For small K (≤ SmallMatmulKThreshold) the explicit transpose
            // of B into a [k, n] row-major scratch is cheap (O(K·N) writes,
            // ~10 µs for K=64, N=512) and lets us hit the no-packing
            // SgemmDirect fast path. This eliminates the 5× gap to libtorch
            // on the 512×64 → 512×512 attention shape.
            if (!transA && transB
                && n >= Nr
                && directWork <= SmallMatmulWorkThresholdTransB
                && k <= SmallMatmulKThreshold
                && (n % 8 == 0))
            {
                var bT = ArrayPool<float>.Shared.Rent(k * n);
                try
                {
                    // B is [n, k] row-major (since transB=true): tile-transpose it to [k, n], then dispatch the
                    // untransposed product. A serial strided copy followed by the M-only split cost 5x the
                    // untransposed GEMM on a [64x128]x[128x3136] input gradient (64 rows give the M split
                    // ~10 chunks); the untransposed dispatch reaches the 2-D direct path, which splits N too.
                    TransposeInto(b, ldb, n, k, bT, allowParallel);
                    SgemmAddInternal(a, lda, false, new ReadOnlySpan<float>(bT, 0, k * n), n, false, c, m, k, n,
                        allowParallel, clearedOutput);
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(bT);
                }
                return;
            }

            // Transposed operands at training-batch scale. The packed path below ran these 3-4x slower than the
            // direct no-transpose kernels run the same product (a dense layer's backward on a [128, 784] -> 512
            // layer: dX = dY.W^T in 2.3 ms and dW = X^T.dY in 2.0 ms, against 0.6 ms untransposed). Copy each
            // transposed operand once into row-major order - O(m.k + k.n) moves against O(m.k.n) multiply-adds -
            // and dispatch the untransposed product, which then takes the 2-D direct or tall-thin path.
            long transposedWork = (long)m * k * n;
            if ((transA || transB) && UseTransposeMaterialization
                && transposedWork >= ParallelWorkThreshold && transposedWork <= TransposeMaterializeMaxWork
                && (!transA || (long)m * k <= TransposeMaterializeMaxElements)
                && (!transB || (long)k * n <= TransposeMaterializeMaxElements))
            {
                SgemmWithMaterializedTransposes(a, lda, transA, b, ldb, transB, c, m, k, n, allowParallel, clearedOutput);
                return;
            }

            SgemmTiled(a, lda, transA, b, ldb, transB, c, m, k, n, allowParallel);
            return;
        }
#endif
        // Non-intrinsics path (net471, or net5+ when Avx2/Fma unavailable).
        // Use System.Numerics.Vector<float> — a portable SIMD primitive that
        // the JIT lowers to SSE2 on net471, AVX2 on net5+ where available.
        // Typical wins on net471: ~4-8× over the pure scalar triple-loop,
        // closing most of the gap with the net5+ Avx2/Fma fast path.
        //
        // The Vector path does row-axpy (contiguous reads of B's p-th row
        // into C's i-th row), so it requires transA=false and transB=false.
        // For transB=true (common on Conv2DBackwardKernel's gradOut·im2col^T
        // gemm), pre-transpose B into scratch and call the non-transpose path;
        // the transpose cost is O(k*n) and amortized over the M*K work.
        // For transA=true (less common), fall through to SgemmScalar — fixing
        // that case is future work.
        if (Vector.IsHardwareAccelerated && !transA && m > 0 && k > 0 && n > 0)
        {
            if (!transB)
            {
                SgemmVector(a, lda, b, ldb, c, m, k, n);
                return;
            }
            // transB=true: B is laid out as [n, k] (original shape pre-transpose).
            // b[j*ldb + p] is the logical B[p,j]. Transpose B once into scratch
            // in [k, n] row-major, then use the regular axpy path with ldbT = n.
            var bT = ArrayPool<float>.Shared.Rent(k * n);
            try
            {
                for (int j = 0; j < n; j++)
                    for (int p = 0; p < k; p++)
                        bT[p * n + j] = b[j * ldb + p];
                SgemmVector(a, lda, new ReadOnlySpan<float>(bT, 0, k * n), n, c, m, k, n);
                return;
            }
            finally
            {
                ArrayPool<float>.Shared.Return(bT);
            }
        }
        SgemmScalar(a, lda, transA, b, ldb, transB, c, m, k, n);
    }

    // Iter 34 small-matmul gate. Originally 8M FMAs captured per-head attention
    // [256,72]×[72,256] (4.7M) and [256,256]×[256,72] (4.7M); raised to 32M for
    // #209 close-parity to capture 256³ MatMul (16.8M) as well. K ≤ 512 keeps
    // the 6-row A panel at 12 KB, still well within Zen 2's 32 KB L1d.
    // Above 32M (e.g. 512³ = 134M, 1024² = 1B), the packed SgemmTiled path's
    // better cache reuse wins.
    private const long SmallMatmulWorkThreshold = 32L * 1024 * 1024;

    /// <summary>A/B and test toggle: false sends transposed GEMMs back to the packed path. Not a production setting.</summary>
    internal static bool UseTransposeMaterialization = true;

    // The transposed-operand route's bounds: past 4G multiply-adds the packed path's cache blocking wins, and an operand
    // over 16M floats (64 MB) is not worth a scratch copy.
    private const long TransposeMaterializeMaxWork = 4L * 1024 * 1024 * 1024;
    private const long TransposeMaterializeMaxElements = 16L * 1024 * 1024;

    // Square tile of the blocked transpose: a 32x32 float tile is 4 KB read and 4 KB written, so both sides stay in L1.
    private const int TransposeTile = 32;

    /// <summary>
    /// <c>C = op(A) . op(B)</c> with each transposed operand copied into row-major scratch first, then the untransposed
    /// product dispatched through <see cref="SgemmAddInternal"/>.
    /// </summary>
    // dst += src, vectorized.
    private static void AddInto(Span<float> dst, ReadOnlySpan<float> src)
    {
        int vw = System.Numerics.Vector<float>.Count;
        var dv = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(dst);
        var sv = System.Runtime.InteropServices.MemoryMarshal.Cast<float, System.Numerics.Vector<float>>(src);
        for (int v = 0; v < dv.Length && v < sv.Length; v++) dv[v] += sv[v];
        for (int i = Math.Min(dv.Length, sv.Length) * vw; i < dst.Length; i++) dst[i] += src[i];
    }

    // Set while a split-K slice (or its single-slice fallback) runs, so the dispatch it calls cannot split again.
    [ThreadStatic] private static bool t_inSplitK;

    /// <summary>A/B and test toggle for <see cref="SgemmSplitK"/>.</summary>
    internal static bool UseSplitK = true;

    /// <summary>
    /// Whether <see cref="SgemmAddInternal"/> splits this shape over K: a small output (few row/column tiles) with a long
    /// K. The single source of the gate, so a caller that routes shapes here for split-K (BlasManaged) cannot drift
    /// from it. Depends on the shape only, never on the thread budget.
    /// </summary>
    internal static bool QualifiesForSplitK(bool transA, bool transB, int m, int k, int n)
    {
#if NET5_0_OR_GREATER
        return !transA && !transB && UseSplitK
            && m >= Mr && m <= DirectParallel2DMaxM && n >= Nr && k > DirectParallel2DMaxK
            && (long)m * n <= SplitKDirectMaxOutput
            && (long)m * k * n >= ParallelWorkThreshold;
#else
        return false;
#endif
    }
    // Largest output (m*n) split over K: a bigger output has enough row/column tiles for the 2-D paths.
    private const long SplitKDirectMaxOutput = 64L * 1024;

    // Smallest K slice a split-K worker gets (keeps each slice's direct kernel efficient).
    private const int SplitKMinSlice = 256;

    // Most K slices a split-K GEMM is cut into: a constant, so the plan never follows the thread budget.
    private const int SplitKMaxSlices = 16;

    private static int SplitKSliceCount(int m, int k, int n)
    {
        int byWork = CapDirectChunksByWork(SplitKMaxSlices, (long)m * k * n);
        return Math.Max(1, Math.Min(byWork, k / SplitKMinSlice));
    }

    // Split-K for a small output with a long K ([64 x 3136] x [3136 x 128], a flatten-to-dense layer): the output
    // has too few tiles to fill the pool and K exceeds the 2-D direct path's L1 bound, so it went to the packed
    // path nearly serial (~100 GFLOP/s). Each worker runs the serial direct kernel on one K slice into its own
    // partial buffer; the partials are then summed in fixed slice order over a shape-only slice plan, so the
    // result does not depend on the thread budget.
    private static unsafe void SgemmSplitK(
        ReadOnlySpan<float> a, int lda, ReadOnlySpan<float> b, int ldb, Span<float> c,
        int m, int k, int n, bool clearedOutput, bool allowParallel)
    {
        // The slice plan depends on the shape alone, never on the thread budget: the partial sums are added in a
        // fixed order, so the result is bit-identical on a quiet machine and a loaded one (GEMM determinism contract).
        int cores = Math.Max(1, Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
        int slices = SplitKSliceCount(m, k, n);
        if (slices <= 1)
        {
            // Not reachable with today's bounds (k > 1024 and the work floor give at least 4 slices), but a single
            // slice must neither re-enter split-K nor overwrite an accumulating call: dispatch once, unsplit.
            bool prev = t_inSplitK;
            t_inSplitK = true;
            try { SgemmAddInternal(a, lda, false, b, ldb, false, c, m, k, n, allowParallel, clearedOutput); }
            finally { t_inSplitK = prev; }
            return;
        }
        int outSize = m * n;
        var partials = ArrayPool<float>.Shared.Rent(slices * outSize);
        try
        {
            fixed (float* pA = a, pB = b)
            {
                IntPtr ipA = (IntPtr)pA, ipB = (IntPtr)pB;
                int aLen = a.Length, bLen = b.Length;
                void Slice(int sIdx)
                {
                    int k0 = (int)((long)sIdx * k / slices), k1 = (int)((long)(sIdx + 1) * k / slices);
                    var aSlice = new ReadOnlySpan<float>((float*)ipA + k0, aLen - k0);
                    var bSlice = new ReadOnlySpan<float>((float*)ipB + (long)k0 * ldb, bLen - k0 * ldb);
                    var part = new Span<float>(partials, sIdx * outSize, outSize);
                    part.Clear();
                    // A slice longer than the 2-D bound would otherwise split again on this (worker) thread.
                    bool prev = t_inSplitK;
                    t_inSplitK = true;
                    try
                    {
                        SgemmAddInternal(aSlice, lda, false, bSlice, ldb, false, part, m, k1 - k0, n,
                            allowParallel: false, clearedOutput: true);
                    }
                    finally { t_inSplitK = prev; }
                }
                if (allowParallel && cores > 1) Helpers.CpuParallelSettings.LightweightParallel(slices, Slice);
                else for (int sIdx = 0; sIdx < slices; sIdx++) Slice(sIdx);
            }
            // Reduce in slice order, parallel over output chunks.
            int chunks = allowParallel ? Math.Min(cores, Math.Max(1, outSize / 4096)) : 1;
            int per = (outSize + chunks - 1) / chunks;
            fixed (float* pC = c)
            {
                IntPtr ipC = (IntPtr)pC;
                bool cleared = clearedOutput;
                Helpers.CpuParallelSettings.LightweightParallel(chunks, ch =>
                {
                    int i0 = ch * per, i1 = Math.Min(outSize, i0 + per);
                    if (i0 >= i1) return;
                    var dst = new Span<float>((float*)ipC + i0, i1 - i0);
                    if (cleared) new ReadOnlySpan<float>(partials, i0, i1 - i0).CopyTo(dst);
                    else AddInto(dst, new ReadOnlySpan<float>(partials, i0, i1 - i0));
                    for (int sIdx = 1; sIdx < slices; sIdx++)
                        AddInto(dst, new ReadOnlySpan<float>(partials, sIdx * outSize + i0, i1 - i0));
                });
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(partials);
        }
    }

    private static void SgemmWithMaterializedTransposes(
        ReadOnlySpan<float> a, int lda, bool transA,
        ReadOnlySpan<float> b, int ldb, bool transB,
        Span<float> c, int m, int k, int n, bool allowParallel, bool clearedOutput)
    {
        float[]? aRows = null, bRows = null;
        try
        {
            ReadOnlySpan<float> a2 = a, b2 = b;
            int lda2 = lda, ldb2 = ldb;
            if (transA)
            {
                // A is stored [k, m] (stride lda); op(A) = A^T is [m, k].
                aRows = ArrayPool<float>.Shared.Rent(m * k);
                TransposeInto(a, lda, k, m, aRows, allowParallel);
                a2 = new ReadOnlySpan<float>(aRows, 0, m * k);
                lda2 = k;
            }
            if (transB)
            {
                // B is stored [n, k] (stride ldb); op(B) = B^T is [k, n].
                bRows = ArrayPool<float>.Shared.Rent(k * n);
                TransposeInto(b, ldb, n, k, bRows, allowParallel);
                b2 = new ReadOnlySpan<float>(bRows, 0, k * n);
                ldb2 = n;
            }
            SgemmAddInternal(a2, lda2, false, b2, ldb2, false, c, m, k, n, allowParallel, clearedOutput);
        }
        finally
        {
            if (aRows is not null) ArrayPool<float>.Shared.Return(aRows);
            if (bRows is not null) ArrayPool<float>.Shared.Return(bRows);
        }
    }

    /// <summary>
    /// <c>dst[c * rows + r] = src[r * ld + c]</c>: the [rows, cols] matrix at <paramref name="src"/> (row stride
    /// <paramref name="ld"/>) written transposed, as [cols, rows] row-major, in L1-sized tiles; tile rows in parallel
    /// when allowed and large enough.
    /// </summary>
    private static unsafe void TransposeInto(ReadOnlySpan<float> src, int ld, int rows, int cols, float[] dst, bool allowParallel)
    {
        int rowTiles = (rows + TransposeTile - 1) / TransposeTile;
        int colTiles = (cols + TransposeTile - 1) / TransposeTile;
        fixed (float* ps = src)
        fixed (float* pd = dst)
        {
            float* s = ps, d = pd;
            // One work item per tile of the 2-D grid, not per row strip: a backward operand is often short and
            // wide ([64, 3136] as A^T of a weight gradient), which made only two row strips, so the transpose ran
            // on two threads and cost more than the GEMM it fed.
            void Tile(int t)
            {
                int rt = t / colTiles, ct = t % colTiles;
                int r0 = rt * TransposeTile, r1 = Math.Min(rows, r0 + TransposeTile);
                int c0 = ct * TransposeTile, c1 = Math.Min(cols, c0 + TransposeTile);
#if NET5_0_OR_GREATER
                // Interior tiles can transpose eight contiguous rows with AVX shuffles.
                // Keep the scalar copy for ragged edges and non-AVX machines.
                if (Avx.IsSupported && ((r1 - r0) & 7) == 0 && ((c1 - c0) & 7) == 0)
                {
                    for (int r = r0; r < r1; r += 8)
                        for (int col = c0; col < c1; col += 8)
                            Transpose8x8Avx(s + (long)r * ld + col, ld, d + (long)col * rows + r, rows, 1f, scaled: false);
                    return;
                }
#endif
                for (int r = r0; r < r1; r++)
                {
                    float* row = s + (long)r * ld;
                    for (int col = c0; col < c1; col++)
                        d[(long)col * rows + r] = row[col];
                }
            }
            int tiles = rowTiles * colTiles;
            if (!allowParallel || tiles <= 1 || (long)rows * cols < TransposeParallelElements)
            {
                for (int t = 0; t < tiles; t++) Tile(t);
                return;
            }
            // Strips along whichever axis has more tiles. A short, wide operand ([64, 3136] as A^T of a weight
            // gradient) has two row strips, which left the transpose on two threads; its column strips each write
            // whole destination rows contiguously. (One pool item per 32x32 tile was slower than both.)
            if (rowTiles >= colTiles)
                Helpers.CpuParallelSettings.LightweightParallel(rowTiles, rt =>
                {
                    for (int ct = 0; ct < colTiles; ct++) Tile(rt * colTiles + ct);
                });
            else
                Helpers.CpuParallelSettings.LightweightParallel(colTiles, ct =>
                {
                    for (int rt = 0; rt < rowTiles; rt++) Tile(rt * colTiles + ct);
                });
        }
    }

    private const long TransposeParallelElements = 64L * 1024;

    // Tall-thin transformer GEMMs (M=2048, K=128, N=384-8192) at
    // 100M-2.1G FMAs were going through SgemmTiled, where at K=128 the inner
    // compute per tile is small (~12KB packed A panel, ~50K FMAs/tile) so the
    // two-phase dispatch (PackA||PackB, then compute) burned more wall in
    // PersistentParallelExecutor wake/wait than in actual FMAs. SgemmDirect
    // skips packing entirely and dispatches Mr=6 row blocks via a single
    // PersistentParallelExecutor call: M=2048 yields 341 row blocks, clean
    // numChunks=32 → 32-core saturation.
    //
    // The tall-thin gate qualifies M ≥ 256 AND K ≤ 256 AND work ≤ 4G:
    //   - M ≥ 256 ensures ≥ 43 Mr=6 row blocks (plenty of slicing).
    //   - K ≤ 256 keeps the 6-row A panel ≤ 6 KB (well within L1d).
    //   - work ≤ 4G absorbs QKV (100M), FFN up (134M), FFN down (134M),
    //     AND the 2.1G output proj — measured Phase A: 12 cores → ~22 cores
    //     after this raise on the [32,64,128]×[128,8192] shape.
    //
    // Above 4G, square shapes (4608² = 97G, etc.) still need SgemmTiled's
    // packed cache-blocking; the direct path's A-panel-per-iter approach
    // doesn't amortize at that scale.
    private const long TallThinMatmulWorkThreshold = 4L * 1024 * 1024 * 1024;
    // Raised 256 → 512 to capture the FFN-down backward shape (K=FfDim=512)
    // in the consumer Transformer. L1d cache footprint: 6-row × K=512 × 4 B
    // = 12 KB, still well under Zen 2's 32 KB L1d.
    private const int TallThinMatmulKThreshold = 512;
    private const int TallThinMatmulMinM = 256;

    // For transB=true (e.g. AttentionQKT Q·K^T), now that SgemmDirect has
    // a parallel-M dispatcher (SgemmDirectParallelM), the pre-transpose +
    // SgemmDirect path is no longer single-threaded for medium shapes.
    // Restored to 32M to match the !transB threshold — AttentionQKT
    // 512×64 (16.8M FMAs) takes pre-transpose + parallel SgemmDirect.
    private const long SmallMatmulWorkThresholdTransB = 32L * 1024 * 1024;
    private const int SmallMatmulKThreshold = 512;

    // #209 close-parity: parallel-M SgemmDirect threshold.
    // A/B-tuned (--ab-attention-qkt): at 4M FMAs the dispatch overhead
    // dominated and 256×64 attention regressed 114→157 µs. At 8M FMAs the
    // crossover stabilizes — 16M+ shapes win 1.2-2.3× from parallelism.
    // m ≥ 64 ensures ≥10 Mr=6 blocks to slice across the 16-core pool.
    private const long ParallelDirectWorkThreshold = 8L * 1024 * 1024;  // 8M FMAs
    private const int ParallelDirectMinM = 64;

    /// <summary>
    /// Scalar GEMM fallback with stride/transpose support.
    /// </summary>
    [MethodImpl(Hot)]
    private static void SgemmScalar(
        ReadOnlySpan<float> a, int lda, bool transA,
        ReadOnlySpan<float> b, int ldb, bool transB,
        Span<float> c,
        int m, int k, int n)
    {
        for (int i = 0; i < m; i++)
        {
            int cRowBase = i * n;
            for (int p = 0; p < k; p++)
            {
                // op(A)[i,p]: if transA, read A[p,i] = a[p*lda+i]; else A[i,p] = a[i*lda+p]
                float aip = transA ? a[p * lda + i] : a[i * lda + p];
                for (int j = 0; j < n; j++)
                {
                    // op(B)[p,j]: if transB, read B[j,p] = b[j*ldb+p]; else B[p,j] = b[p*ldb+j]
                    float bpj = transB ? b[j * ldb + p] : b[p * ldb + j];
#if NET5_0_OR_GREATER
                    c[cRowBase + j] = MathF.FusedMultiplyAdd(aip, bpj, c[cRowBase + j]);
#else
                    c[cRowBase + j] += aip * bpj;
#endif
                }
            }
        }
    }

    /// <summary>
    /// Non-transpose GEMM using <see cref="Vector{T}"/> — a portable SIMD
    /// primitive available on both .NET Framework 4.7.1 and .NET 5+. This is
    /// the path taken when <c>System.Runtime.Intrinsics</c> (Avx2/Fma) is not
    /// available: net471 in particular previously fell through to
    /// <see cref="SgemmScalar"/>'s pure scalar triple-loop, leaving the
    /// Conv2D im2col+GEMM path ~4× over naive instead of the ~10× seen on
    /// net5+. Vector&lt;float&gt; typically reaches ~8× over scalar on AVX2
    /// hardware and ~4× on SSE2, closing most of the gap.
    ///
    /// <para><b>Algorithm:</b> axpy over N — for each (i, p), broadcast
    /// A[i, p] into a Vector&lt;float&gt; and fused-multiply-add with B[p, :]
    /// into C[i, :]. B's p-th row and C's i-th row are both contiguous in
    /// the non-transpose case, so <see cref="MemoryMarshal.Cast{TFrom,TTo}(Span{TFrom})"/>
    /// gives zero-copy Vector&lt;float&gt; views over them.</para>
    ///
    /// <para><b>Caller contract:</b> transA and transB must both be false. The
    /// dispatcher in <see cref="SgemmAddInternal"/> enforces this before
    /// calling.</para>
    /// </summary>
    [MethodImpl(Hot)]
    private static void SgemmVector(
        ReadOnlySpan<float> a, int lda,
        ReadOnlySpan<float> b, int ldb,
        Span<float> c,
        int m, int k, int n)
    {
        int vcount = Vector<float>.Count;
        int nvec = n / vcount;
        int nVecElems = nvec * vcount;
        int nvecUnroll = nvec & ~3; // largest multiple of 4 ≤ nvec

        for (int i = 0; i < m; i++)
        {
            int cRowBase = i * n;
            int aRowBase = i * lda;
            var cRow = c.Slice(cRowBase, n);
            var cRowVec = MemoryMarshal.Cast<float, Vector<float>>(cRow.Slice(0, nVecElems));

            for (int p = 0; p < k; p++)
            {
                float aip = a[aRowBase + p];
                var aipVec = new Vector<float>(aip);

                int bRowBase = p * ldb;
                var bRow = b.Slice(bRowBase, n);
                var bRowVec = MemoryMarshal.Cast<float, Vector<float>>(bRow.Slice(0, nVecElems));

                // Unrolled x4 inner loop — exposes independent FMAs to the CPU's
                // out-of-order pipeline. On net471 (SSE2/AVX2 via Vector<T>) the
                // simple += form only issues one FMA per iteration, bottlenecked
                // by the load-store dependency chain. Unrolling by 4 lets the
                // CPU issue up to 4 independent vector loads + FMAs per cycle,
                // roughly doubling throughput for small-k GEMMs.
                int jv = 0;
                for (; jv < nvecUnroll; jv += 4)
                {
                    cRowVec[jv] += aipVec * bRowVec[jv];
                    cRowVec[jv + 1] += aipVec * bRowVec[jv + 1];
                    cRowVec[jv + 2] += aipVec * bRowVec[jv + 2];
                    cRowVec[jv + 3] += aipVec * bRowVec[jv + 3];
                }
                for (; jv < nvec; jv++)
                    cRowVec[jv] += aipVec * bRowVec[jv];

                // Scalar tail for the last (n % vcount) elements.
                for (int j = nVecElems; j < n; j++)
                    c[cRowBase + j] += aip * b[bRowBase + j];
            }
        }
    }

#if NET5_0_OR_GREATER
    /// <summary>
    /// Iter 34: libxsmm-style no-packing GEMM dispatch for small matmuls.
    /// <para>
    /// Walks M in Mr=6 blocks and N in Nr=16 blocks. Full 6×16 tiles use
    /// <see cref="DirectKernel6x16"/> (no masking, fastest). Any edge tile
    /// (mc &lt; 6 OR nc &lt; 16) uses <see cref="DirectKernelMxNMasked"/>
    /// which shares the same 12-accumulator FMA body with per-row mc_actual
    /// guarding and precomputed lane masks for the N partial.
    /// </para>
    /// <para>
    /// Unlike the iter 29 attempt (scalar N-edge fallback → 5.6× regression
    /// on A·V), every edge path here stays vectorized.
    /// </para>
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void SgemmDirect(
        ReadOnlySpan<float> a, int lda,
        ReadOnlySpan<float> b, int ldb,
        Span<float> c,
        int m, int k, int n,
        bool clearedOutput)
    {
        int mFull = (m / Mr) * Mr;
        int nFull = (n / Nr) * Nr;

        // Iter 37 (REVERTED): tried packing B into a 64B-aligned [numNrTiles,
        // k, Nr] layout to convert strided B reads (ldb=256 for Q·K^T = 1024
        // byte stride per K iter = 16 cache lines apart) into sequential
        // 64-byte stride per K iter (1 cache line). Hypothesis: HW prefetcher
        // would handle the sequential stream better, closing the 1.26× gap
        // to MKL on per-head attention. Result: NEUTRAL on Q·K^T (107µs
        // unchanged), slightly NEGATIVE on A·V (109µs → 122µs in Par=F).
        //
        // Why it failed: B = 73 KB for both per-head shapes. After the first
        // Mr-tile pass through B, it's all in L2 (512KB) and stays there
        // for the remaining 41 Mr-tile passes. L2 access ~12 cycles per
        // cache line regardless of stride pattern. The HW prefetcher's
        // "trouble with stride" only costs us when data has to come from L3
        // or DRAM — for these L2-resident B matrices, stride doesn't matter.
        // Packing added ~2-3 µs of overhead with no compensating speedup.
        //
        // The remaining 1.26× gap is likely from:
        //   1. MKL using a different micro-kernel layout (e.g. 4×24)
        //   2. MKL using aligned loads (vmovaps) vs our vmovups
        //   3. MKL hand-tuned instruction scheduling beyond what RyuJIT does
        // None of those are easily addressable without a fat-kernel JIT.
        //
        // Iter 35 revert note (still relevant): tried JIT-emitting the 6×16
        // direct kernel — regressed 34% on Q·K^T because P/Invoke overhead
        // per call dominated at small k. The C# DirectKernel6x16 gets RyuJIT-
        // inlined at the call site so dispatch cost is zero. Beating MKL on
        // per-head attn would need fat-kernel JIT (one P/Invoke per matmul).

        // Iter 42: TRUE fat-kernel JIT — entire SgemmDirect M×N loop as ONE
        // machine-code blob. One dispatch per matmul (not 672 per-tile calls).
        // Gate: clearedOutput, k ≤ 128, n % Nr == 0, m ≥ Mr. The M-edge
        // (m - mFull rows) is handled after the fat kernel by the existing
        // C# masked kernel (rare path, ≤ 1 tile per matmul).
        int mFullIter42 = (m / Mr) * Mr;
        // Gate the JIT dispatch on CpuJitSelfTest.IsVerified (which itself
        // gates on Windows x64 + AVX2/FMA + a one-time correctness check).
        // GetFatKernelPtr already guards against non-Windows internally, but
        // skipping the dictionary lookup entirely on unsupported platforms
        // saves a few ns per matmul AND makes the safety property locally
        // obvious at this call site.
        IntPtr fatFn = (clearedOutput
            && CpuJitSelfTest.IsVerified
            && (n % Nr == 0)
            && mFullIter42 >= Mr
            && k <= 128)
            ? CpuJitKernels.GetFatKernelPtr(mFullIter42, n, k, lda, ldb, n)
            : IntPtr.Zero;

        fixed (float* pAroot = a, pBroot = b, pCroot = c)
        {
            if (fatFn != IntPtr.Zero)
            {
                // Iter 42: ONE JIT dispatch does the entire [mFullIter42, n]
                // output region. Outer M and N loops are in machine code.
                Helpers.JitKernelCalls.Fat(fatFn, pAroot, pBroot, pCroot);

                // Handle M-edge in C# (≤ Mr-1 rows, at most one per matmul).
                int mcTail42 = m - mFullIter42;
                if (mcTail42 > 0)
                {
                    float* pARow = pAroot + mFullIter42 * lda;
                    float* pCRow = pCroot + mFullIter42 * n;

                    int j = 0;
                    for (; j + Nr <= n; j += Nr)
                    {
                        DirectKernelMxNMaskedStore(
                            pARow, lda, pBroot + j, ldb, pCRow + j, n,
                            k, mcActual: mcTail42, ncActual: Nr);
                    }

                    int ncTail = n - j;
                    if (ncTail > 0)
                    {
                        DirectKernelMxNMaskedStore(
                            pARow, lda, pBroot + j, ldb, pCRow + j, n,
                            k, mcActual: mcTail42, ncActual: ncTail);
                    }
                }
            }
            else if (clearedOutput)
            {
                // Store-only path — caller cleared C, so kernel can OVERWRITE.
                for (int i = 0; i < mFull; i += Mr)
                {
                    float* pARow = pAroot + i * lda;
                    float* pCRow = pCroot + i * n;

                    int j = 0;
                    for (; j + Nr <= n; j += Nr)
                    {
                        DirectKernel6x16Store(pARow, lda, pBroot + j, ldb, pCRow + j, n, k);
                    }

                    int ncTail = n - j;
                    if (ncTail > 0)
                    {
                        DirectKernelMxNMaskedStore(
                            pARow, lda, pBroot + j, ldb, pCRow + j, n,
                            k, mcActual: Mr, ncActual: ncTail);
                    }
                }

                int mcTailS = m - mFull;
                if (mcTailS > 0)
                {
                    float* pARow = pAroot + mFull * lda;
                    float* pCRow = pCroot + mFull * n;

                    int j = 0;
                    for (; j + Nr <= n; j += Nr)
                    {
                        DirectKernelMxNMaskedStore(
                            pARow, lda, pBroot + j, ldb, pCRow + j, n,
                            k, mcActual: mcTailS, ncActual: Nr);
                    }

                    int ncTail = n - j;
                    if (ncTail > 0)
                    {
                        DirectKernelMxNMaskedStore(
                            pARow, lda, pBroot + j, ldb, pCRow + j, n,
                            k, mcActual: mcTailS, ncActual: ncTail);
                    }
                }
            }
            else
            {
                // Accumulate path (load-add-store) — caller may have prior
                // values in C (SgemmAdd or Sgemm-with-beta=1).
                for (int i = 0; i < mFull; i += Mr)
                {
                    float* pARow = pAroot + i * lda;
                    float* pCRow = pCroot + i * n;

                    int j = 0;
                    for (; j + Nr <= n; j += Nr)
                    {
                        DirectKernel6x16(pARow, lda, pBroot + j, ldb, pCRow + j, n, k);
                    }

                    int ncTail = n - j;
                    if (ncTail > 0)
                    {
                        DirectKernelMxNMasked(
                            pARow, lda, pBroot + j, ldb, pCRow + j, n,
                            k, mcActual: Mr, ncActual: ncTail);
                    }
                }

                int mcTail = m - mFull;
                if (mcTail > 0)
                {
                    float* pARow = pAroot + mFull * lda;
                    float* pCRow = pCroot + mFull * n;

                    int j = 0;
                    for (; j + Nr <= n; j += Nr)
                    {
                        DirectKernelMxNMasked(
                            pARow, lda, pBroot + j, ldb, pCRow + j, n,
                            k, mcActual: mcTail, ncActual: Nr);
                    }

                    int ncTail = n - j;
                    if (ncTail > 0)
                    {
                        DirectKernelMxNMasked(
                            pARow, lda, pBroot + j, ldb, pCRow + j, n,
                            k, mcActual: mcTail, ncActual: ncTail);
                    }
                }
            }
        }
    }

    /// <summary>Largest A (bytes) re-streamed per column panel by <see cref="SgemmDirectParallelN"/>.</summary>
    private const long ParallelNMaxABytes = 4L * 1024 * 1024;

    /// <summary>Largest K for <see cref="SgemmDirectParallelN"/>: its 16-wide B panel (K x 16 floats) stays
    /// in L2. 1024x1024x1024 measured 2190 µs here against 4370 µs on the OpenBLAS route.</summary>
    private const int ParallelNMaxK = 1024;

    /// <summary>
    /// True when a row-major, untransposed <c>[m x k]·[k x n]</c> GEMM takes
    /// <see cref="SgemmDirectParallelN"/>: K small enough for the direct kernel, A small enough to
    /// stream once per column panel (each worker keeps its B panel in L1), and enough work to
    /// parallelize. Callers with their own GEMM routing (the im2col conv) use it too.
    /// </summary>
    /// <remarks>
    /// On a 128-thread host, against the routes it now precedes (M-sliced direct, JIT small-K panel,
    /// OpenBLAS on our pool), all in µs: [512x64]·[64x512] 168 -> 59, [256x256]·[256x256] 82 -> 42,
    /// [2048x64]·[64x256] 352 -> 78, [128x512]·[512x512] 194 -> 49, [4096x64]·[64x256] 686 -> 349,
    /// [1024x64]·[64x128] 80 -> 78, [32x144]·[144x4096] 611 -> 166. M-sliced routes re-read all of B
    /// for every 6-row block.
    /// </remarks>
    /// <param name="requireAlignedN">The direct-GEMM gate keeps N a multiple of 8; callers that split N
    /// into their own panels (the row-block conv uses masked edge kernels on each) pass false.</param>
    internal static bool PrefersParallelN(int m, int k, int n, bool requireAlignedN = true)
    {
#if NET5_0_OR_GREATER
        return Avx2.IsSupported && Fma.IsSupported
            && AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism > 1   // one un-packed panel over all of N streams B from L3
            && m > NParallelSmallMMaxM
            && (long)m * k * sizeof(float) <= ParallelNMaxABytes
            && (!requireAlignedN || n % 8 == 0) && n >= 4 * Nr
            && k <= ParallelNMaxK
            && (long)m * k * n >= ParallelDirectWorkThreshold;
#else
        return false;
#endif
    }

    /// <summary>
    /// No-pack direct GEMM (row-major, no transpose) with the OUTPUT COLUMNS split across cores:
    /// each worker owns a contiguous panel of whole <see cref="Nr"/>-wide tiles and runs the same
    /// 6×16 register kernels over every row of it. Panels are disjoint, so it is race-free for both
    /// overwrite and accumulate, and each C element is still produced by one thread in the same k
    /// order — bit-identical for any thread count. For medium M (too few rows to slice) and wide N.
    /// </summary>
    // Rows a task must cover before packing its B panel pays: below this the copy is a large share of the work.
    private const int PackPanelMinRows = 4 * Mr;

    // Depth below which the strided B panel is small enough for L2 to hold whatever its pages (k = 256: 16 KB, measured
    // 33-44 µs unpacked against ~50 µs packed for 256^3), so the copy only costs.
    private const int PackPanelMinK = 384;

    [ThreadStatic] private static float[]? t_panelBuffer;

    /// <summary>This thread's reusable B-panel buffer, grown to at least <paramref name="length"/> floats.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float[] PanelBuffer(int length)
    {
        var buffer = t_panelBuffer;
        if (buffer is null || buffer.Length < length)
            t_panelBuffer = buffer = new float[length];
        return buffer;
    }

    private static unsafe void SgemmDirectParallelN(
        ReadOnlySpan<float> a, int lda,
        ReadOnlySpan<float> b, int ldb,
        Span<float> c,
        int m, int k, int n,
        bool clearedOutput)
    {
        int nTiles = (n + Nr - 1) / Nr;
        long work = (long)m * k * n;
        // The threads this dispatch actually runs on (the pool plus the caller), not the configured maximum: sized from
        // the 128-thread default, a 512x512x512 product became 32 panels x 4 row parts = 128 tasks for 33
        // participants (4 tasks on most, 3 on the rest, panels re-read across CCXs), 238-266 us against
        // 177-217 us sized to the participants, and which split a process ended up favouring was luck.
        int threads = Math.Min(AiDotNet.Tensors.Helpers.CpuParallelSettings.MaxDegreeOfParallelism,
            AiDotNet.Tensors.Helpers.PersistentParallelExecutor.Instance.MaxParticipants);
        // Enough panels to occupy the machine, but each one carries at least ~64K FMAs.
        int numChunks = (int)Math.Max(1, Math.Min(Math.Min(nTiles, threads), work / 65536));
        int tilesPerChunk = (nTiles + numChunks - 1) / numChunks;
        numChunks = (nTiles + tilesPerChunk - 1) / tilesPerChunk;
        // Fewer column panels than threads (512x512x512 has 32 tiles on a 128-thread host): split the
        // rows too, in whole 6-row blocks of at least 24 rows, so every task still owns a disjoint
        // block of C (bit-identical for any split) and the remaining cores get work.
        int mBlocks = (m + Mr - 1) / Mr;
        int mParts = Math.Max(1, Math.Min(threads / Math.Max(1, numChunks), mBlocks / 4));
        mParts = (int)Math.Max(1, Math.Min(mParts, work / (65536L * numChunks)));
        int blocksPerPart = (mBlocks + mParts - 1) / mParts;
        mParts = (mBlocks + blocksPerPart - 1) / blocksPerPart;

        fixed (float* pAroot = a, pBroot = b, pCroot = c)
        {
            IntPtr ipA = (IntPtr)pAroot, ipB = (IntPtr)pBroot, ipC = (IntPtr)pCroot;
            int mCap = m, kCap = k, nCap = n, ldaCap = lda, ldbCap = ldb, tiles = tilesPerChunk;
            bool cleared = clearedOutput;
            int parts = mParts, rowsPerPart = blocksPerPart * Mr;
            // [MethodImpl(Hot)]: the task body holds the panel-copy loop; at Tier-0 the first calls of a process ran
            // ~900 µs instead of ~300 µs for 512^3 (the cold-call regime).
            AiDotNet.Tensors.Helpers.PersistentParallelExecutor.Instance.Execute(numChunks * parts, [MethodImpl(Hot)] (task) =>
            {
                int chunk = task / parts, part = task % parts;
                int j0 = chunk * tiles * Nr;
                int i0 = part * rowsPerPart;
                if (j0 >= nCap || i0 >= mCap) return;
                int panel = Math.Min(nCap - j0, tiles * Nr);
                int rows = Math.Min(mCap - i0, rowsPerPart);
                float* pA = (float*)ipA + (long)i0 * ldaCap, pC = (float*)ipC + (long)i0 * nCap + j0;
                if (rows < PackPanelMinRows || kCap < PackPanelMinK)
                {
                    DirectPanel(pA, ldaCap, (float*)ipB + j0, ldbCap, pC, nCap, rows, kCap, panel, cleared);
                    return;
                }
                // Copy this task's B column panel into a contiguous buffer first. Read in place, the kernel walks B
                // down its columns with a stride of ldb floats; at ldb = 1024 (4 KB) or 512 every k row's slice
                // falls in its own page at the same page offset, and whether those lines then collide in the cache
                // depends on the physical pages the process happened to get: [128x1024]·[1024x1024] took ~250 µs in
                // some processes and 2.5-6 ms in others, with all 32 tasks starting together and each running ~20x
                // slower. Packed, consecutive k rows are adjacent, whatever the pages. Copying is k x panel floats
                // against rows x k x panel multiply-adds.
                int ldp = panel;
                float[] packed = PanelBuffer(kCap * ldp);
                fixed (float* pPacked = packed)
                {
                    float* src = (float*)ipB + j0;
                    long rowBytes = (long)panel * sizeof(float);
                    for (int kk = 0; kk < kCap; kk++)
                        Buffer.MemoryCopy(src + (long)kk * ldbCap, pPacked + (long)kk * ldp, rowBytes, rowBytes);
                    DirectPanel(pA, ldaCap, pPacked, ldp, pC, nCap, rows, kCap, panel, cleared);
                }
            });
        }
    }

    /// <summary>
    /// Serial direct GEMM with explicit strides, overwriting C:
    /// <c>C[m x n] (row stride ldc) = A[m x k] (lda) · B[k x n] (ldb)</c>. For callers that already
    /// parallelize at a coarser grain (the row-block conv) and need one cache-local GEMM per task.
    /// </summary>
    internal static unsafe void SgemmDirectSerialStrided(
        [ReadOnlyOperand] float* a, int lda, [ReadOnlyOperand] float* b, int ldb, float* c, int ldc, int m, int k, int n)
        => DirectPanel(a, lda, b, ldb, c, ldc, m, k, n, clearedOutput: true);

    /// <summary>One column panel of <see cref="SgemmDirectParallelN"/>: C[:, 0..panelN) of a row-major C
    /// with row stride <paramref name="ldc"/>, using the direct 6×16 kernels and masked edges.</summary>
    [MethodImpl(Hot)]
    private static unsafe void DirectPanel(
        [ReadOnlyOperand] float* pA, int lda, [ReadOnlyOperand] float* pB, int ldb, float* pC, int ldc,
        int m, int k, int panelN, bool clearedOutput)
    {
        int mFull = (m / Mr) * Mr;
        for (int i = 0; i < m; i += Mr)
        {
            int mc = Math.Min(Mr, m - i);
            float* pARow = pA + (long)i * lda;
            float* pCRow = pC + (long)i * ldc;
            int j = 0;
            for (; j + Nr <= panelN; j += Nr)
            {
                if (mc == Mr)
                {
                    if (clearedOutput) DirectKernel6x16Store(pARow, lda, pB + j, ldb, pCRow + j, ldc, k);
                    else DirectKernel6x16(pARow, lda, pB + j, ldb, pCRow + j, ldc, k);
                }
                else if (clearedOutput)
                    DirectKernelMxNMaskedStore(pARow, lda, pB + j, ldb, pCRow + j, ldc, k, mcActual: mc, ncActual: Nr);
                else
                    DirectKernelMxNMasked(pARow, lda, pB + j, ldb, pCRow + j, ldc, k, mcActual: mc, ncActual: Nr);
            }
            int ncTail = panelN - j;
            if (ncTail > 0)
            {
                if (clearedOutput)
                    DirectKernelMxNMaskedStore(pARow, lda, pB + j, ldb, pCRow + j, ldc, k, mcActual: mc, ncActual: ncTail);
                else
                    DirectKernelMxNMasked(pARow, lda, pB + j, ldb, pCRow + j, ldc, k, mcActual: mc, ncActual: ncTail);
            }
        }
    }

    /// <summary>
    /// Overwrite GEMM (C = A·B) via the no-pack direct 6×16 kernel with parallel
    /// M-stripes (<see cref="SgemmDirectParallelM"/>), bypassing the small-matmul
    /// gate. For thin/moderate-M, N-aligned, large-K shapes (the AIsEval MLP L0
    /// 128×784×512 regime) this beats both the packed path and native OpenBLAS — the
    /// no-pack kernel keeps B resident in cache while every core works on disjoint
    /// output rows (so it is also deterministic across thread counts). Contiguous
    /// row-major operands (lda=k, ldb=n, ldc=n). <b>Precondition:</b> n % 8 == 0 (the
    /// masked 6×8 edge kernel); callers gate on shape — outside the winning regime
    /// (large M or large N) the packed path / OpenBLAS win (see #368 thin-M, #475).
    /// </summary>
    [MethodImpl(Hot)]
    public static void SgemmDirectParallelMInto(
        ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c,
        int m, int k, int n)
    {
        // Public entry into the pointer kernels: it does not pass through
        // SgemmAddInternal, so it carries its own precondition. Strides are implicit in
        // this overload's contract -- A is [m,k] at lda=k, B is [k,n] at ldb=n.
        if (m > 0 && n > 0 && k > 0)
        {
            ValidateGemmOperands(
                a.Length, k, false,
                b.Length, n, false,
                c.Length, m, k, n);
        }

        c.Clear();
        SgemmDirectParallelM(a, k, b, n, c, m, k, n, clearedOutput: true);
    }

    /// <summary>
    /// beta=0 write-first sibling of <see cref="SgemmDirectParallelMInto"/>: computes
    /// C := A·B WITHOUT the leading <c>c.Clear()</c>. Safe because
    /// <see cref="SgemmDirectParallelM"/> with <c>clearedOutput: true</c> dispatches only the
    /// store-only kernels (<c>DirectKernel6x16Store</c> / <c>DirectKernelMxNMaskedStore</c>),
    /// which OVERWRITE every element of the [m, n] tile (full Mr-row blocks over all N,
    /// masked N-tail, and the M-edge rows) — nothing is read from C. The result is therefore
    /// bit-identical to zero-then-store, just without the redundant memset. Callers that need
    /// C accumulated (C += A·B) must NOT use this; use the SgemmAdd entry points instead.
    /// </summary>
    [MethodImpl(Hot)]
    public static void SgemmDirectParallelMOverwrite(
        ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c,
        int m, int k, int n)
    {
        // Public entry into the pointer kernels: it does not pass through
        // SgemmAddInternal, so it carries its own precondition. Strides are implicit in
        // this overload's contract -- A is [m,k] at lda=k, B is [k,n] at ldb=n.
        if (m > 0 && n > 0 && k > 0)
        {
            ValidateGemmOperands(
                a.Length, k, false,
                b.Length, n, false,
                c.Length, m, k, n);
        }

        SgemmDirectParallelM(a, k, b, n, c, m, k, n, clearedOutput: true);
    }

    /// <summary>
    /// FP64 analog of <see cref="SgemmDirectParallelMInto"/> (#368): overwrite GEMM
    /// (C = A·B) via a no-pack register-blocked 4×8 <see cref="Vector256{T}"/> double
    /// microkernel, parallelised over disjoint M-row-blocks. For thin/moderate-M
    /// shapes this beats the packed-strategy and #409 machine-code FP64 paths (which
    /// carry pack / macro-loop overhead at thin-M, ~60 GF/s). Each output row is
    /// written by exactly one thread in fixed K order, so it is deterministic across
    /// thread counts. Contiguous row-major (lda=k, ldb=n, ldc=n); requires Fma +
    /// Any n: the 8-wide column loop peels its tail into a masked block. It previously declared
    /// "n % 8 == 0 (caller gates)" and stored full width regardless, which wrote past the end of C
    /// for any caller that did not gate -- and this entry does not validate operands at all.
    /// Every C element is overwritten (full 4-row × 8-col
    /// tiles cover the M-full / N region; the M%4 tail rows are computed scalar), so
    /// no pre-clear is needed.
    /// </summary>
    [MethodImpl(Hot)]
    public static unsafe void DgemmDirectParallelMInto(
        ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> c,
        int m, int k, int n)
    {
        const int MRd = 4;
        int mFull = (m / MRd) * MRd;
        int numFullBlocks = mFull / MRd;
        int cores = Math.Max(1, Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
        int numChunks = Math.Min(cores, Math.Max(1, (numFullBlocks + 1) / 2));

        fixed (double* pA = a, pB = b, pC = c)
        {
            IntPtr ipA = (IntPtr)pA, ipB = (IntPtr)pB, ipC = (IntPtr)pC;
            int kCap = k, nCap = n;

            if (numChunks <= 1 || numFullBlocks == 0)
            {
                DgemmDirectBlockRange(pA, pB, pC, 0, numFullBlocks, kCap, nCap);
            }
            else
            {
                int blocksPerChunk = (numFullBlocks + numChunks - 1) / numChunks;
                Helpers.PersistentParallelExecutor.Instance.Execute(numChunks, chunk =>
                {
                    int bs = chunk * blocksPerChunk;
                    int be = Math.Min(bs + blocksPerChunk, numFullBlocks);
                    if (bs < be)
                        DgemmDirectBlockRange((double*)ipA, (double*)ipB, (double*)ipC, bs, be, kCap, nCap);
                });
            }

            // M-tail rows [mFull, m) — at most MRd-1 rows; scalar (negligible).
            for (int i = mFull; i < m; i++)
            {
                double* ci = pC + (long)i * n;
                double* ai = pA + (long)i * k;
                for (int j = 0; j < n; j++)
                {
                    double acc = 0.0;
                    for (int p = 0; p < k; p++) acc += ai[p] * pB[(long)p * n + j];
                    ci[j] = acc;
                }
            }
        }
    }

    /// <summary>4-row × 8-col register-blocked FP64 microkernel over M-blocks
    /// [blockStart, blockEnd). Any n (the column tail is masked); overwrites C.</summary>
    [MethodImpl(Hot)]
    private static unsafe void DgemmDirectBlockRange(
        [ReadOnlyOperand] double* A, [ReadOnlyOperand] double* B, double* C, int blockStart, int blockEnd, int k, int n)
    {
        const int MRd = 4;

        // See SgemmTransABlock for the full account. In short: this loop is 8 columns wide and n
        // need not be, and a full-width store on the final step writes 8 - n % 8 doubles past the
        // end of each C row it touches. Those spills corrupted the NEXT row's already-written
        // values (wrong results for every row but the last of each block), and on the last block ran
        // past the end of C itself (GC heap corruption, surfacing as an ExecutionEngineException at
        // some later collection). The header used to declare "n % 8 == 0", but this entry point
        // does not enforce it -- DgemmDirectParallelMInto does not validate operands at all.
        int nFull = (n / 8) * 8;
        int nTail = n - nFull;
        int tailLane0 = nTail >= 4 ? 4 : nTail;
        int tailLane1 = nTail > 4 ? nTail - 4 : 0;
        var tailMask0 = _partialD4Masks[tailLane0].AsDouble();
        var tailMask1 = _partialD4Masks[tailLane1].AsDouble();
        bool tailHasHighLane = tailLane1 > 0;

        for (int blk = blockStart; blk < blockEnd; blk++)
        {
            int i0 = blk * MRd;
            double* a0 = A + (long)(i0 + 0) * k;
            double* a1 = A + (long)(i0 + 1) * k;
            double* a2 = A + (long)(i0 + 2) * k;
            double* a3 = A + (long)(i0 + 3) * k;
            for (int j = 0; j < nFull; j += 8)
            {
                var c00 = Vector256<double>.Zero; var c01 = Vector256<double>.Zero;
                var c10 = Vector256<double>.Zero; var c11 = Vector256<double>.Zero;
                var c20 = Vector256<double>.Zero; var c21 = Vector256<double>.Zero;
                var c30 = Vector256<double>.Zero; var c31 = Vector256<double>.Zero;
                double* bj = B + j;
                for (int p = 0; p < k; p++)
                {
                    double* bp = bj + (long)p * n;
                    var b0 = Avx.LoadVector256(bp);
                    var b1 = Avx.LoadVector256(bp + 4);
                    var av = Vector256.Create(a0[p]); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
                    av = Vector256.Create(a1[p]); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
                    av = Vector256.Create(a2[p]); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
                    av = Vector256.Create(a3[p]); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
                }
                double* o0 = C + (long)(i0 + 0) * n + j; Avx.Store(o0, c00); Avx.Store(o0 + 4, c01);
                double* o1 = C + (long)(i0 + 1) * n + j; Avx.Store(o1, c10); Avx.Store(o1 + 4, c11);
                double* o2 = C + (long)(i0 + 2) * n + j; Avx.Store(o2, c20); Avx.Store(o2 + 4, c21);
                double* o3 = C + (long)(i0 + 3) * n + j; Avx.Store(o3, c30); Avx.Store(o3 + 4, c31);
            }

            if (nTail > 0)
            {
                var c00 = Vector256<double>.Zero; var c01 = Vector256<double>.Zero;
                var c10 = Vector256<double>.Zero; var c11 = Vector256<double>.Zero;
                var c20 = Vector256<double>.Zero; var c21 = Vector256<double>.Zero;
                var c30 = Vector256<double>.Zero; var c31 = Vector256<double>.Zero;
                double* bj = B + nFull;
                for (int p = 0; p < k; p++)
                {
                    double* bp = bj + (long)p * n;
                    var b0 = Avx.MaskLoad(bp, tailMask0);
                    var b1 = tailHasHighLane ? Avx.MaskLoad(bp + 4, tailMask1) : Vector256<double>.Zero;
                    var av = Vector256.Create(a0[p]); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
                    av = Vector256.Create(a1[p]); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
                    av = Vector256.Create(a2[p]); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
                    av = Vector256.Create(a3[p]); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
                }
                double* t0 = C + (long)(i0 + 0) * n + nFull; Avx.MaskStore(t0, tailMask0, c00); if (tailHasHighLane) Avx.MaskStore(t0 + 4, tailMask1, c01);
                double* t1 = C + (long)(i0 + 1) * n + nFull; Avx.MaskStore(t1, tailMask0, c10); if (tailHasHighLane) Avx.MaskStore(t1 + 4, tailMask1, c11);
                double* t2 = C + (long)(i0 + 2) * n + nFull; Avx.MaskStore(t2, tailMask0, c20); if (tailHasHighLane) Avx.MaskStore(t2 + 4, tailMask1, c21);
                double* t3 = C + (long)(i0 + 3) * n + nFull; Avx.MaskStore(t3, tailMask0, c30); if (tailHasHighLane) Avx.MaskStore(t3 + 4, tailMask1, c31);
            }
        }
    }

    /// <summary>
    /// FP64 thin-M GEMM with A transposed (#368): C = Aᵀ·B where A is stored [k,m]
    /// (lda=m) and B is [k,n]. Same broadcast-A 4×8 kernel as
    /// <see cref="DgemmDirectParallelMInto"/> but A is read strided (a[i,p] = A[p·m+i],
    /// the 4 row values at a depth are contiguous), so NO transpose is materialised —
    /// the transpose-into-scratch alternative regresses at thin-M. Any n (the column tail is
    /// masked); n-major contiguous B and C; parallel over disjoint M-row-blocks (deterministic).
    /// </summary>
    [MethodImpl(Hot)]
    public static unsafe void DgemmDirectParallelMIntoTransA(
        ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> c, int m, int k, int n)
    {
        const int MRd = 4;
        int mFull = (m / MRd) * MRd;
        int numFullBlocks = mFull / MRd;
        int cores = Math.Max(1, Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
        int numChunks = Math.Min(cores, Math.Max(1, (numFullBlocks + 1) / 2));
        fixed (double* pA = a, pB = b, pC = c)
        {
            IntPtr ipA = (IntPtr)pA, ipB = (IntPtr)pB, ipC = (IntPtr)pC;
            int kCap = k, nCap = n, mCap = m;
            if (numChunks <= 1 || numFullBlocks == 0)
                DgemmTransABlock(pA, pB, pC, 0, numFullBlocks, kCap, nCap, mCap);
            else
            {
                int blocksPerChunk = (numFullBlocks + numChunks - 1) / numChunks;
                Helpers.PersistentParallelExecutor.Instance.Execute(numChunks, chunk =>
                {
                    int bs = chunk * blocksPerChunk, be = Math.Min(bs + blocksPerChunk, numFullBlocks);
                    if (bs < be) DgemmTransABlock((double*)ipA, (double*)ipB, (double*)ipC, bs, be, kCap, nCap, mCap);
                });
            }
            for (int i = mFull; i < m; i++)
            {
                double* ci = pC + (long)i * n;
                for (int j = 0; j < n; j++)
                {
                    double acc = 0.0;
                    for (int p = 0; p < k; p++) acc += pA[(long)p * m + i] * pB[(long)p * n + j];
                    ci[j] = acc;
                }
            }
        }
    }

    [MethodImpl(Hot)]
    private static unsafe void DgemmTransABlock([ReadOnlyOperand] double* A, [ReadOnlyOperand] double* B, double* C, int blockStart, int blockEnd, int k, int n, int m)
    {
        const int MRd = 4;

        // Same 8-wide column loop, same unguarded tail, same consequence as DgemmDirectBlockRange:
        // a full-width store on the final step runs past the end of each C row, and past the end of
        // C on the last block. See SgemmTransABlock for the full account.
        int nFull = (n / 8) * 8;
        int nTail = n - nFull;
        int tailLane0 = nTail >= 4 ? 4 : nTail;
        int tailLane1 = nTail > 4 ? nTail - 4 : 0;
        var tailMask0 = _partialD4Masks[tailLane0].AsDouble();
        var tailMask1 = _partialD4Masks[tailLane1].AsDouble();
        bool tailHasHighLane = tailLane1 > 0;

        for (int blk = blockStart; blk < blockEnd; blk++)
        {
            int i0 = blk * MRd;
            for (int j = 0; j < nFull; j += 8)
            {
                var c00 = Vector256<double>.Zero; var c01 = Vector256<double>.Zero;
                var c10 = Vector256<double>.Zero; var c11 = Vector256<double>.Zero;
                var c20 = Vector256<double>.Zero; var c21 = Vector256<double>.Zero;
                var c30 = Vector256<double>.Zero; var c31 = Vector256<double>.Zero;
                double* bj = B + j;
                for (int p = 0; p < k; p++)
                {
                    double* bp = bj + (long)p * n;
                    var b0 = Avx.LoadVector256(bp);
                    var b1 = Avx.LoadVector256(bp + 4);
                    double* ap = A + (long)p * m + i0; // 4 row values, contiguous
                    var av = Vector256.Create(ap[0]); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
                    av = Vector256.Create(ap[1]); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
                    av = Vector256.Create(ap[2]); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
                    av = Vector256.Create(ap[3]); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
                }
                double* o0 = C + (long)(i0 + 0) * n + j; Avx.Store(o0, c00); Avx.Store(o0 + 4, c01);
                double* o1 = C + (long)(i0 + 1) * n + j; Avx.Store(o1, c10); Avx.Store(o1 + 4, c11);
                double* o2 = C + (long)(i0 + 2) * n + j; Avx.Store(o2, c20); Avx.Store(o2 + 4, c21);
                double* o3 = C + (long)(i0 + 3) * n + j; Avx.Store(o3, c30); Avx.Store(o3 + 4, c31);
            }

            if (nTail > 0)
            {
                var c00 = Vector256<double>.Zero; var c01 = Vector256<double>.Zero;
                var c10 = Vector256<double>.Zero; var c11 = Vector256<double>.Zero;
                var c20 = Vector256<double>.Zero; var c21 = Vector256<double>.Zero;
                var c30 = Vector256<double>.Zero; var c31 = Vector256<double>.Zero;
                double* bj = B + nFull;
                for (int p = 0; p < k; p++)
                {
                    double* bp = bj + (long)p * n;
                    var b0 = Avx.MaskLoad(bp, tailMask0);
                    var b1 = tailHasHighLane ? Avx.MaskLoad(bp + 4, tailMask1) : Vector256<double>.Zero;
                    double* ap = A + (long)p * m + i0;
                    var av = Vector256.Create(ap[0]); c00 = Fma.MultiplyAdd(av, b0, c00); c01 = Fma.MultiplyAdd(av, b1, c01);
                    av = Vector256.Create(ap[1]); c10 = Fma.MultiplyAdd(av, b0, c10); c11 = Fma.MultiplyAdd(av, b1, c11);
                    av = Vector256.Create(ap[2]); c20 = Fma.MultiplyAdd(av, b0, c20); c21 = Fma.MultiplyAdd(av, b1, c21);
                    av = Vector256.Create(ap[3]); c30 = Fma.MultiplyAdd(av, b0, c30); c31 = Fma.MultiplyAdd(av, b1, c31);
                }
                double* t0 = C + (long)(i0 + 0) * n + nFull; Avx.MaskStore(t0, tailMask0, c00); if (tailHasHighLane) Avx.MaskStore(t0 + 4, tailMask1, c01);
                double* t1 = C + (long)(i0 + 1) * n + nFull; Avx.MaskStore(t1, tailMask0, c10); if (tailHasHighLane) Avx.MaskStore(t1 + 4, tailMask1, c11);
                double* t2 = C + (long)(i0 + 2) * n + nFull; Avx.MaskStore(t2, tailMask0, c20); if (tailHasHighLane) Avx.MaskStore(t2 + 4, tailMask1, c21);
                double* t3 = C + (long)(i0 + 3) * n + nFull; Avx.MaskStore(t3, tailMask0, c30); if (tailHasHighLane) Avx.MaskStore(t3 + 4, tailMask1, c31);
            }
        }
    }

    /// <summary>
    /// FP64 thin-M GEMM with B transposed (#368): C = A·Bᵀ where B is stored [n,k]
    /// (ldb=k). Both A[i,:] and Bstored[j,:] are contiguous rows of length k, so this
    /// is the NT (dot-product) microkernel — 4 A-rows × 2 Bstored-rows, vector-FMA over
    /// k with a horizontal reduce, no transpose materialised. n % 2 == 0; parallel over
    /// disjoint M-row-blocks (deterministic). Slightly lower peak than the no-trans
    /// kernel (the horizontal reductions) but far above the ~57 GF/s the packed path
    /// gives transposed thin-M.
    /// </summary>
    [MethodImpl(Hot)]
    public static unsafe void DgemmDirectParallelMIntoTransB(
        ReadOnlySpan<double> a, ReadOnlySpan<double> b, Span<double> c, int m, int k, int n)
    {
        const int MRd = 4;
        int mFull = (m / MRd) * MRd;
        int numFullBlocks = mFull / MRd;
        int cores = Math.Max(1, Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
        int numChunks = Math.Min(cores, Math.Max(1, (numFullBlocks + 1) / 2));
        fixed (double* pA = a, pB = b, pC = c)
        {
            IntPtr ipA = (IntPtr)pA, ipB = (IntPtr)pB, ipC = (IntPtr)pC;
            int kCap = k, nCap = n;
            if (numChunks <= 1 || numFullBlocks == 0)
                DgemmTransBBlock(pA, pB, pC, 0, numFullBlocks, kCap, nCap);
            else
            {
                int blocksPerChunk = (numFullBlocks + numChunks - 1) / numChunks;
                Helpers.PersistentParallelExecutor.Instance.Execute(numChunks, chunk =>
                {
                    int bs = chunk * blocksPerChunk, be = Math.Min(bs + blocksPerChunk, numFullBlocks);
                    if (bs < be) DgemmTransBBlock((double*)ipA, (double*)ipB, (double*)ipC, bs, be, kCap, nCap);
                });
            }
            for (int i = mFull; i < m; i++)
            {
                double* ai = pA + (long)i * k;
                double* ci = pC + (long)i * n;
                for (int j = 0; j < n; j++)
                {
                    double* bj = pB + (long)j * k;
                    double acc = 0.0;
                    for (int p = 0; p < k; p++) acc += ai[p] * bj[p];
                    ci[j] = acc;
                }
            }
        }
    }

    [MethodImpl(Hot)]
    private static unsafe void DgemmTransBBlock([ReadOnlyOperand] double* A, [ReadOnlyOperand] double* B, double* C, int blockStart, int blockEnd, int k, int n)
    {
        const int MRd = 4, NRd = 2;
        int kVec = (k / 4) * 4;
        for (int blk = blockStart; blk < blockEnd; blk++)
        {
            int i0 = blk * MRd;
            double* a0 = A + (long)(i0 + 0) * k; double* a1 = A + (long)(i0 + 1) * k;
            double* a2 = A + (long)(i0 + 2) * k; double* a3 = A + (long)(i0 + 3) * k;
            for (int j = 0; j + NRd <= n; j += NRd)
            {
                double* bj0 = B + (long)(j + 0) * k; double* bj1 = B + (long)(j + 1) * k;
                var acc00 = Vector256<double>.Zero; var acc01 = Vector256<double>.Zero;
                var acc10 = Vector256<double>.Zero; var acc11 = Vector256<double>.Zero;
                var acc20 = Vector256<double>.Zero; var acc21 = Vector256<double>.Zero;
                var acc30 = Vector256<double>.Zero; var acc31 = Vector256<double>.Zero;
                for (int p = 0; p < kVec; p += 4)
                {
                    var av0 = Avx.LoadVector256(a0 + p); var av1 = Avx.LoadVector256(a1 + p);
                    var av2 = Avx.LoadVector256(a2 + p); var av3 = Avx.LoadVector256(a3 + p);
                    var bv0 = Avx.LoadVector256(bj0 + p); var bv1 = Avx.LoadVector256(bj1 + p);
                    acc00 = Fma.MultiplyAdd(av0, bv0, acc00); acc01 = Fma.MultiplyAdd(av0, bv1, acc01);
                    acc10 = Fma.MultiplyAdd(av1, bv0, acc10); acc11 = Fma.MultiplyAdd(av1, bv1, acc11);
                    acc20 = Fma.MultiplyAdd(av2, bv0, acc20); acc21 = Fma.MultiplyAdd(av2, bv1, acc21);
                    acc30 = Fma.MultiplyAdd(av3, bv0, acc30); acc31 = Fma.MultiplyAdd(av3, bv1, acc31);
                }
                double s00 = Vector256.Sum(acc00), s01 = Vector256.Sum(acc01);
                double s10 = Vector256.Sum(acc10), s11 = Vector256.Sum(acc11);
                double s20 = Vector256.Sum(acc20), s21 = Vector256.Sum(acc21);
                double s30 = Vector256.Sum(acc30), s31 = Vector256.Sum(acc31);
                for (int p = kVec; p < k; p++)
                {
                    double a0p = a0[p], a1p = a1[p], a2p = a2[p], a3p = a3[p], b0p = bj0[p], b1p = bj1[p];
                    s00 += a0p * b0p; s01 += a0p * b1p; s10 += a1p * b0p; s11 += a1p * b1p;
                    s20 += a2p * b0p; s21 += a2p * b1p; s30 += a3p * b0p; s31 += a3p * b1p;
                }
                double* r0 = C + (long)(i0 + 0) * n + j; r0[0] = s00; r0[1] = s01;
                double* r1 = C + (long)(i0 + 1) * n + j; r1[0] = s10; r1[1] = s11;
                double* r2 = C + (long)(i0 + 2) * n + j; r2[0] = s20; r2[1] = s21;
                double* r3 = C + (long)(i0 + 3) * n + j; r3[0] = s30; r3[1] = s31;
            }
        }
    }

    /// <summary>FP32 thin-M GEMM with A transposed (#368): C = Aᵀ·B, A stored [k,m]
    /// (lda=m), strided-A 4×8 broadcast kernel (no transpose). Any n (the column tail is masked);
    /// parallel-M (deterministic). Float analog of
    /// <see cref="DgemmDirectParallelMIntoTransA"/>.</summary>
    [MethodImpl(Hot)]
    public static unsafe void SgemmDirectParallelMIntoTransA(
        ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int k, int n)
    {
        // Public entry into the pointer kernels: it does not pass through
        // SgemmAddInternal, so it carries its own precondition. Strides are implicit in
        // this overload's contract -- A is [k,m] at lda=m (transposed), B is [k,n] at ldb=n.
        if (m > 0 && n > 0 && k > 0)
        {
            ValidateGemmOperands(
                a.Length, m, true,
                b.Length, n, false,
                c.Length, m, k, n);
        }

        // Rows [0, mFull) -- mFull a multiple of 4, the boundary of the original 4x8 kernel -- are each one FMA
        // chain over p = 0..k-1, now computed six rows x sixteen columns at a time (12 accumulators: the 4x8
        // kernel's 4 left FMA latency exposed, ~150 GFLOP/s on 16 threads at the [784x64]x[64x512] dW of a dense
        // layer). Same chain per element, so the result is bit-identical to the 4x8 kernel. Rows [mFull, m) keep
        // the scalar loop below, as before.
        int mFull = (m / 4) * 4;
        int numFullBlocks = (mFull + TransAMr - 1) / TransAMr;   // the last block may hold 2 or 4 rows
        int cores = Math.Max(1, Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
        int numChunks = Math.Min(cores, Math.Max(1, (numFullBlocks + 1) / 2));
        numChunks = CapDirectChunksByWork(numChunks, (long)m * k * n);
        fixed (float* pA = a, pB = b, pC = c)
        {
            IntPtr ipA = (IntPtr)pA, ipB = (IntPtr)pB, ipC = (IntPtr)pC;
            int kCap = k, nCap = n, mCap = m, mFullCap = mFull;
            if (numChunks <= 1 || numFullBlocks == 0)
                SgemmTransABlock(pA, pB, pC, 0, numFullBlocks, kCap, nCap, mCap, mFullCap);
            else
            {
                int blocksPerChunk = (numFullBlocks + numChunks - 1) / numChunks;
                Helpers.PersistentParallelExecutor.Instance.Execute(numChunks, chunk =>
                {
                    int bs = chunk * blocksPerChunk, be = Math.Min(bs + blocksPerChunk, numFullBlocks);
                    if (bs < be) SgemmTransABlock((float*)ipA, (float*)ipB, (float*)ipC, bs, be, kCap, nCap, mCap, mFullCap);
                });
            }
            for (int i = mFull; i < m; i++)
            {
                float* ci = pC + (long)i * n;
                for (int j = 0; j < n; j++)
                {
                    float acc = 0f;
                    for (int p = 0; p < k; p++) acc += pA[(long)p * m + i] * pB[(long)p * n + j];
                    ci[j] = acc;
                }
            }
        }
    }

    /// <summary>Rows per register block of the transposed-A kernel below.</summary>
    private const int TransAMr = 6;

    /// <summary>Whether the 512-bit transposed-A tile reads its six-row panels of At from a contiguous copy
    /// (AIDOTNET_TRANSA_PACK_A=0 reads them in place). Same FMA chains either way: bit-identical.</summary>
    internal static bool s_transAPackA
    {
        get => CpuEngineOptions.TransposedAPackAOption.Value;
        set => CpuEngineOptions.TransposedAPackAOption.SetOrClear(value);
    }

    private const long TransAPackMaxFloats = 1L << 20;

    [ThreadStatic] private static float[]? t_transAPack;

    private static float[] TransAPackABuffer(int floats)
    {
        var buffer = t_transAPack;
        if (buffer is null || buffer.Length < floats) t_transAPack = buffer = new float[floats];
        return buffer;
    }

    /// <summary>
    /// C[i, :] = sum over p of At[i, p] * B[p, :] for the 6-row blocks [blockStart, blockEnd) of rows [0, mFull), with
    /// A stored [k, m] (lda = m), B [k, n] and C [m, n]. Each block is swept in 16-column strips (12 accumulators; the
    /// six A values for row block i0 at step p are contiguous at A + p*m + i0); the last block may hold fewer than six
    /// rows and the last strip fewer than sixteen columns.
    /// <para>
    /// n NEED NOT BE A MULTIPLE OF 8, and the column tail is MASKED on both the B load and the C store. The 4x8
    /// kernel this replaces once stored a full 8 floats on its last column step: the spill from row i overwrote the
    /// start of row i+1 (written earlier, never rewritten) and the spill from the last row ran past the end of C,
    /// corrupting the GC heap ("Internal CLR error" at some later allocation). Its B load over-read the same way.
    /// The public entry validates operand LENGTHS only and lets any n through, so the tail must stay masked.
    /// </para>
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void SgemmTransABlock([ReadOnlyOperand] float* A, [ReadOnlyOperand] float* B, float* C, int blockStart, int blockEnd, int k, int n, int m, int mFull)
    {
        int nFull = (n / 16) * 16;
        int nTail = n - nFull;
        int lane0N = nTail >= 8 ? 8 : nTail;
        int lane1N = nTail >= 8 ? nTail - 8 : 0;
        var mask0 = _partialNrMasks[lane0N].AsSingle();
        var mask1 = _partialNrMasks[lane1N].AsSingle();

        // Full six-row blocks with full 32-column strips: strip outer, each strip of B copied once into a contiguous
        // buffer the chunk's row blocks all read (see s_packStrip512). The loop below then starts past those strips.
        int packedColumns = 0;
#if NET9_0_OR_GREATER
        if (UseVector512Direct && s_packStrip512 && k <= MaxPackedStripK && nFull >= Nr512 && blockEnd - blockStart >= 2)
        {
            packedColumns = (nFull / Nr512) * Nr512;
            int fullEnd = Math.Min(blockEnd, mFull / TransAMr);
            int fullBlocks = fullEnd - blockStart;
            if (s_transAPackA && fullBlocks > 0 && (long)fullBlocks * k * TransAMr <= TransAPackMaxFloats)
            {
                // Each six-row panel of At copied once, contiguous ([p][6]): read in place, a tile's six broadcasts
                // per step sit m floats apart (3 KB at a 784-wide layer), past the L1 stride prefetcher's reach, and
                // every strip re-reads them. Measured on the dense dW (784x128 . 128x512): Xeon 6973P 0.373 -> 0.299 ms,
                // MLP step ratio on Xeon 8370C 1.44-1.55 -> 1.29-1.34; EPYC 9V45/9V74 within 1%.
                float[] aBuf = TransAPackABuffer(fullBlocks * k * TransAMr + 8);
                fixed (float* ap = aBuf)
                fixed (float* strip = PackedStripBuffer(k))
                {
                    for (int b = 0; b < fullBlocks; b++)
                    {
                        // Six floats a step as one eight-float copy: the two extra floats land in the next step's
                        // slot (or the next panel's first, written after) and in the buffer's slack after the last.
                        // The read runs two floats past the panel; only on A's last row can that leave A, so a panel
                        // ending within two floats of the row end copies its last step by element.
                        int i0 = (blockStart + b) * TransAMr;
                        float* src = A + i0;
                        float* dst = ap + (long)b * k * TransAMr;
                        int wide = i0 + 8 <= m ? k : k - 1;
                        int p = 0;
                        for (; p < wide; p++, src += m, dst += TransAMr)
                            Vector256.Store(Vector256.Load(src), dst);
                        for (; p < k; p++, src += m, dst += TransAMr)
                        {
                            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2];
                            dst[3] = src[3]; dst[4] = src[4]; dst[5] = src[5];
                        }
                    }
                    for (int j = 0; j < packedColumns; j += Nr512)
                    {
                        PackStrip32(B + j, n, strip, k);
                        for (int b = 0; b < fullBlocks; b++)
                            TransAKernel6x32(ap + (long)b * k * TransAMr, TransAMr, strip, Nr512,
                                C + (long)(blockStart + b) * TransAMr * n + j, n, k);
                    }
                }
            }
            else
            fixed (float* strip = PackedStripBuffer(k))
            {
                for (int j = 0; j < packedColumns; j += Nr512)
                {
                    PackStrip32(B + j, n, strip, k);
                    for (int blk = blockStart; blk < blockEnd; blk++)
                    {
                        int i0 = blk * TransAMr;
                        if (mFull - i0 < TransAMr) continue;
                        TransAKernel6x32(A + i0, m, strip, Nr512, C + (long)i0 * n + j, n, k);
                    }
                }
            }
        }
#endif
        for (int blk = blockStart; blk < blockEnd; blk++)
        {
            int i0 = blk * TransAMr;
            int mc = Math.Min(TransAMr, mFull - i0);
            float* cRow = C + (long)i0 * n;
            if (mc == TransAMr)
            {
                int j = packedColumns;
#if NET9_0_OR_GREATER
                // 32-column steps on the 512-bit tile where the host accelerates it (the same FMA chain per element).
                if (UseVector512Direct)
                    for (; j + Nr512 <= nFull; j += Nr512)
                        TransAKernel6x32(A + i0, m, B + j, n, cRow + j, n, k);
#endif
                for (; j < nFull; j += 16)
                    TransAKernel6x16(A + i0, m, B + j, n, cRow + j, k);
            }
            else
            {
                for (int j = 0; j < nFull; j += 16)
                    TransAKernelRows(A + i0, m, B + j, n, cRow + j, k, mc,
                        Vector256<float>.AllBitsSet, Vector256<float>.AllBitsSet, lane1Any: true, masked: false);
            }
            if (nTail > 0)
                TransAKernelRows(A + i0, m, B + nFull, n, cRow + nFull, k, mc, mask0, mask1, lane1Any: lane1N > 0, masked: true);
        }
    }

    /// <summary>Six rows x sixteen columns of C = At*B, overwriting C; pA points at row i0 of At (A + i0), lda = m,
    /// and C's row stride equals B's (n).</summary>
    [MethodImpl(HotInline)]
    private static unsafe void TransAKernel6x16([ReadOnlyOperand] float* pA, int lda, [ReadOnlyOperand] float* pB, int ldb, float* pC, int k)
    {
        var c00 = Vector256<float>.Zero; var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero; var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero; var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero; var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero; var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero; var c51 = Vector256<float>.Zero;
        for (int p = 0; p < k; p++)
        {
            var b0 = Avx.LoadVector256(pB);
            var b1 = Avx.LoadVector256(pB + 8);
            var a0 = Vector256.Create(pA[0]);
            c00 = Fma.MultiplyAdd(a0, b0, c00); c01 = Fma.MultiplyAdd(a0, b1, c01);
            var a1 = Vector256.Create(pA[1]);
            c10 = Fma.MultiplyAdd(a1, b0, c10); c11 = Fma.MultiplyAdd(a1, b1, c11);
            var a2 = Vector256.Create(pA[2]);
            c20 = Fma.MultiplyAdd(a2, b0, c20); c21 = Fma.MultiplyAdd(a2, b1, c21);
            var a3 = Vector256.Create(pA[3]);
            c30 = Fma.MultiplyAdd(a3, b0, c30); c31 = Fma.MultiplyAdd(a3, b1, c31);
            var a4 = Vector256.Create(pA[4]);
            c40 = Fma.MultiplyAdd(a4, b0, c40); c41 = Fma.MultiplyAdd(a4, b1, c41);
            var a5 = Vector256.Create(pA[5]);
            c50 = Fma.MultiplyAdd(a5, b0, c50); c51 = Fma.MultiplyAdd(a5, b1, c51);
            pA += lda;
            pB += ldb;
        }
        Avx.Store(pC + 0, c00); Avx.Store(pC + 8, c01); pC += ldb;
        Avx.Store(pC + 0, c10); Avx.Store(pC + 8, c11); pC += ldb;
        Avx.Store(pC + 0, c20); Avx.Store(pC + 8, c21); pC += ldb;
        Avx.Store(pC + 0, c30); Avx.Store(pC + 8, c31); pC += ldb;
        Avx.Store(pC + 0, c40); Avx.Store(pC + 8, c41); pC += ldb;
        Avx.Store(pC + 0, c50); Avx.Store(pC + 8, c51);
    }

    /// <summary>
    /// The general case of <see cref="TransAKernel6x16"/>: <paramref name="mc"/> (1..6) rows and, when
    /// <paramref name="masked"/>, a column tail selected by <paramref name="mask0"/> / <paramref name="mask1"/>
    /// (loads and stores both masked, so lanes outside the mask are never read or written).
    /// </summary>
    private static unsafe void TransAKernelRows([ReadOnlyOperand] float* pA, int lda, [ReadOnlyOperand] float* pB, int ldb, float* pC, int k, int mc,
        Vector256<float> mask0, Vector256<float> mask1, bool lane1Any, bool masked)
    {
        var c00 = Vector256<float>.Zero; var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero; var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero; var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero; var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero; var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero; var c51 = Vector256<float>.Zero;
        for (int p = 0; p < k; p++)
        {
            Vector256<float> b0, b1;
            if (masked)
            {
                b0 = Avx.MaskLoad(pB, mask0);
                b1 = lane1Any ? Avx.MaskLoad(pB + 8, mask1) : Vector256<float>.Zero;
            }
            else
            {
                b0 = Avx.LoadVector256(pB);
                b1 = Avx.LoadVector256(pB + 8);
            }
            var a0 = Vector256.Create(pA[0]);
            c00 = Fma.MultiplyAdd(a0, b0, c00); c01 = Fma.MultiplyAdd(a0, b1, c01);
            if (mc > 1) { var a1 = Vector256.Create(pA[1]); c10 = Fma.MultiplyAdd(a1, b0, c10); c11 = Fma.MultiplyAdd(a1, b1, c11); }
            if (mc > 2) { var a2 = Vector256.Create(pA[2]); c20 = Fma.MultiplyAdd(a2, b0, c20); c21 = Fma.MultiplyAdd(a2, b1, c21); }
            if (mc > 3) { var a3 = Vector256.Create(pA[3]); c30 = Fma.MultiplyAdd(a3, b0, c30); c31 = Fma.MultiplyAdd(a3, b1, c31); }
            if (mc > 4) { var a4 = Vector256.Create(pA[4]); c40 = Fma.MultiplyAdd(a4, b0, c40); c41 = Fma.MultiplyAdd(a4, b1, c41); }
            if (mc > 5) { var a5 = Vector256.Create(pA[5]); c50 = Fma.MultiplyAdd(a5, b0, c50); c51 = Fma.MultiplyAdd(a5, b1, c51); }
            pA += lda;
            pB += ldb;
        }
        TransAStoreRow(pC, mask0, mask1, c00, c01, masked);
        if (mc > 1) TransAStoreRow(pC + ldb, mask0, mask1, c10, c11, masked);
        if (mc > 2) TransAStoreRow(pC + 2L * ldb, mask0, mask1, c20, c21, masked);
        if (mc > 3) TransAStoreRow(pC + 3L * ldb, mask0, mask1, c30, c31, masked);
        if (mc > 4) TransAStoreRow(pC + 4L * ldb, mask0, mask1, c40, c41, masked);
        if (mc > 5) TransAStoreRow(pC + 5L * ldb, mask0, mask1, c50, c51, masked);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void TransAStoreRow(float* row, Vector256<float> m0, Vector256<float> m1,
        Vector256<float> v0, Vector256<float> v1, bool masked)
    {
        if (masked)
        {
            Avx.MaskStore(row, m0, v0);
            Avx.MaskStore(row + 8, m1, v1);
        }
        else
        {
            Avx.Store(row, v0);
            Avx.Store(row + 8, v1);
        }
    }

    /// <summary>FP32 thin-M GEMM with B transposed (#368): C = A·Bᵀ, B stored [n,k]
    /// (ldb=k), NT 4×2 dot-product kernel (Bstored rows contiguous; no transpose).
    /// parallel-M (deterministic). Float analog of
    /// <see cref="DgemmDirectParallelMIntoTransB"/>.</summary>
    [MethodImpl(Hot)]
    public static unsafe void SgemmDirectParallelMIntoTransB(
        ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> c, int m, int k, int n)
    {
        // Public entry into the pointer kernels: it does not pass through
        // SgemmAddInternal, so it carries its own precondition. Strides are implicit in
        // this overload's contract -- A is [m,k] at lda=k, B is [n,k] at ldb=k (transposed).
        if (m > 0 && n > 0 && k > 0)
        {
            ValidateGemmOperands(
                a.Length, k, false,
                b.Length, k, true,
                c.Length, m, k, n);
        }

        const int MRf = 4;
        int mFull = (m / MRf) * MRf;
        int numFullBlocks = mFull / MRf;
        int cores = Math.Max(1, Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
        int numChunks = Math.Min(cores, Math.Max(1, (numFullBlocks + 1) / 2));
        numChunks = CapDirectChunksByWork(numChunks, (long)m * k * n);
        fixed (float* pA = a, pB = b, pC = c)
        {
            IntPtr ipA = (IntPtr)pA, ipB = (IntPtr)pB, ipC = (IntPtr)pC;
            int kCap = k, nCap = n;
            if (numChunks <= 1 || numFullBlocks == 0)
                SgemmTransBBlock(pA, pB, pC, 0, numFullBlocks, kCap, nCap);
            else
            {
                int blocksPerChunk = (numFullBlocks + numChunks - 1) / numChunks;
                Helpers.PersistentParallelExecutor.Instance.Execute(numChunks, chunk =>
                {
                    int bs = chunk * blocksPerChunk, be = Math.Min(bs + blocksPerChunk, numFullBlocks);
                    if (bs < be) SgemmTransBBlock((float*)ipA, (float*)ipB, (float*)ipC, bs, be, kCap, nCap);
                });
            }
            for (int i = mFull; i < m; i++)
            {
                float* ai = pA + (long)i * k;
                float* ci = pC + (long)i * n;
                for (int j = 0; j < n; j++)
                {
                    float* bj = pB + (long)j * k;
                    float acc = 0f;
                    for (int p = 0; p < k; p++) acc += ai[p] * bj[p];
                    ci[j] = acc;
                }
            }
        }
    }

    /// <summary>
    /// Rows [4*blockStart, 4*blockEnd) of C = A*Bt, B stored [n, k]: every element is an 8-lane FMA dot product over the
    /// vectorizable k, summed across lanes, plus the scalar k tail - the same arithmetic in every column group below,
    /// so the grouping does not change a bit. Columns run three at a time (12 accumulators: 7 loads per 12 FMAs against
    /// the two-column group's 6 per 8), then two, then one, so an odd n writes its last column too.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void SgemmTransBBlock([ReadOnlyOperand] float* A, [ReadOnlyOperand] float* B, float* C, int blockStart, int blockEnd, int k, int n)
    {
        const int MRf = 4;
        int kVec = (k / 8) * 8;
        for (int blk = blockStart; blk < blockEnd; blk++)
        {
            int i0 = blk * MRf;
            float* a0 = A + (long)(i0 + 0) * k; float* a1 = A + (long)(i0 + 1) * k;
            float* a2 = A + (long)(i0 + 2) * k; float* a3 = A + (long)(i0 + 3) * k;
            float* r0 = C + (long)(i0 + 0) * n; float* r1 = C + (long)(i0 + 1) * n;
            float* r2 = C + (long)(i0 + 2) * n; float* r3 = C + (long)(i0 + 3) * n;
            int j = 0;
            for (; j + 3 <= n; j += 3)
            {
                float* bj0 = B + (long)(j + 0) * k; float* bj1 = B + (long)(j + 1) * k; float* bj2 = B + (long)(j + 2) * k;
                var acc00 = Vector256<float>.Zero; var acc01 = Vector256<float>.Zero; var acc02 = Vector256<float>.Zero;
                var acc10 = Vector256<float>.Zero; var acc11 = Vector256<float>.Zero; var acc12 = Vector256<float>.Zero;
                var acc20 = Vector256<float>.Zero; var acc21 = Vector256<float>.Zero; var acc22 = Vector256<float>.Zero;
                var acc30 = Vector256<float>.Zero; var acc31 = Vector256<float>.Zero; var acc32 = Vector256<float>.Zero;
                for (int p = 0; p < kVec; p += 8)
                {
                    var bv0 = Avx.LoadVector256(bj0 + p); var bv1 = Avx.LoadVector256(bj1 + p); var bv2 = Avx.LoadVector256(bj2 + p);
                    var av = Avx.LoadVector256(a0 + p);
                    acc00 = Fma.MultiplyAdd(av, bv0, acc00); acc01 = Fma.MultiplyAdd(av, bv1, acc01); acc02 = Fma.MultiplyAdd(av, bv2, acc02);
                    av = Avx.LoadVector256(a1 + p);
                    acc10 = Fma.MultiplyAdd(av, bv0, acc10); acc11 = Fma.MultiplyAdd(av, bv1, acc11); acc12 = Fma.MultiplyAdd(av, bv2, acc12);
                    av = Avx.LoadVector256(a2 + p);
                    acc20 = Fma.MultiplyAdd(av, bv0, acc20); acc21 = Fma.MultiplyAdd(av, bv1, acc21); acc22 = Fma.MultiplyAdd(av, bv2, acc22);
                    av = Avx.LoadVector256(a3 + p);
                    acc30 = Fma.MultiplyAdd(av, bv0, acc30); acc31 = Fma.MultiplyAdd(av, bv1, acc31); acc32 = Fma.MultiplyAdd(av, bv2, acc32);
                }
                float s00 = Vector256.Sum(acc00), s01 = Vector256.Sum(acc01), s02 = Vector256.Sum(acc02);
                float s10 = Vector256.Sum(acc10), s11 = Vector256.Sum(acc11), s12 = Vector256.Sum(acc12);
                float s20 = Vector256.Sum(acc20), s21 = Vector256.Sum(acc21), s22 = Vector256.Sum(acc22);
                float s30 = Vector256.Sum(acc30), s31 = Vector256.Sum(acc31), s32 = Vector256.Sum(acc32);
                for (int p = kVec; p < k; p++)
                {
                    float a0p = a0[p], a1p = a1[p], a2p = a2[p], a3p = a3[p], b0p = bj0[p], b1p = bj1[p], b2p = bj2[p];
                    s00 += a0p * b0p; s01 += a0p * b1p; s02 += a0p * b2p;
                    s10 += a1p * b0p; s11 += a1p * b1p; s12 += a1p * b2p;
                    s20 += a2p * b0p; s21 += a2p * b1p; s22 += a2p * b2p;
                    s30 += a3p * b0p; s31 += a3p * b1p; s32 += a3p * b2p;
                }
                r0[j] = s00; r0[j + 1] = s01; r0[j + 2] = s02;
                r1[j] = s10; r1[j + 1] = s11; r1[j + 2] = s12;
                r2[j] = s20; r2[j + 1] = s21; r2[j + 2] = s22;
                r3[j] = s30; r3[j + 1] = s31; r3[j + 2] = s32;
            }
            for (; j + 2 <= n; j += 2)
            {
                float* bj0 = B + (long)(j + 0) * k; float* bj1 = B + (long)(j + 1) * k;
                var acc00 = Vector256<float>.Zero; var acc01 = Vector256<float>.Zero;
                var acc10 = Vector256<float>.Zero; var acc11 = Vector256<float>.Zero;
                var acc20 = Vector256<float>.Zero; var acc21 = Vector256<float>.Zero;
                var acc30 = Vector256<float>.Zero; var acc31 = Vector256<float>.Zero;
                for (int p = 0; p < kVec; p += 8)
                {
                    var av0 = Avx.LoadVector256(a0 + p); var av1 = Avx.LoadVector256(a1 + p);
                    var av2 = Avx.LoadVector256(a2 + p); var av3 = Avx.LoadVector256(a3 + p);
                    var bv0 = Avx.LoadVector256(bj0 + p); var bv1 = Avx.LoadVector256(bj1 + p);
                    acc00 = Fma.MultiplyAdd(av0, bv0, acc00); acc01 = Fma.MultiplyAdd(av0, bv1, acc01);
                    acc10 = Fma.MultiplyAdd(av1, bv0, acc10); acc11 = Fma.MultiplyAdd(av1, bv1, acc11);
                    acc20 = Fma.MultiplyAdd(av2, bv0, acc20); acc21 = Fma.MultiplyAdd(av2, bv1, acc21);
                    acc30 = Fma.MultiplyAdd(av3, bv0, acc30); acc31 = Fma.MultiplyAdd(av3, bv1, acc31);
                }
                float s00 = Vector256.Sum(acc00), s01 = Vector256.Sum(acc01);
                float s10 = Vector256.Sum(acc10), s11 = Vector256.Sum(acc11);
                float s20 = Vector256.Sum(acc20), s21 = Vector256.Sum(acc21);
                float s30 = Vector256.Sum(acc30), s31 = Vector256.Sum(acc31);
                for (int p = kVec; p < k; p++)
                {
                    float a0p = a0[p], a1p = a1[p], a2p = a2[p], a3p = a3[p], b0p = bj0[p], b1p = bj1[p];
                    s00 += a0p * b0p; s01 += a0p * b1p; s10 += a1p * b0p; s11 += a1p * b1p;
                    s20 += a2p * b0p; s21 += a2p * b1p; s30 += a3p * b0p; s31 += a3p * b1p;
                }
                r0[j] = s00; r0[j + 1] = s01;
                r1[j] = s10; r1[j + 1] = s11;
                r2[j] = s20; r2[j + 1] = s21;
                r3[j] = s30; r3[j + 1] = s31;
            }
            for (; j < n; j++)
            {
                float* bj0 = B + (long)j * k;
                var acc0 = Vector256<float>.Zero; var acc1 = Vector256<float>.Zero;
                var acc2 = Vector256<float>.Zero; var acc3 = Vector256<float>.Zero;
                for (int p = 0; p < kVec; p += 8)
                {
                    var bv = Avx.LoadVector256(bj0 + p);
                    acc0 = Fma.MultiplyAdd(Avx.LoadVector256(a0 + p), bv, acc0);
                    acc1 = Fma.MultiplyAdd(Avx.LoadVector256(a1 + p), bv, acc1);
                    acc2 = Fma.MultiplyAdd(Avx.LoadVector256(a2 + p), bv, acc2);
                    acc3 = Fma.MultiplyAdd(Avx.LoadVector256(a3 + p), bv, acc3);
                }
                float s0 = Vector256.Sum(acc0), s1 = Vector256.Sum(acc1), s2 = Vector256.Sum(acc2), s3 = Vector256.Sum(acc3);
                for (int p = kVec; p < k; p++)
                {
                    float b0p = bj0[p];
                    s0 += a0[p] * b0p; s1 += a1[p] * b0p; s2 += a2[p] * b0p; s3 += a3[p] * b0p;
                }
                r0[j] = s0; r1[j] = s1; r2[j] = s2; r3[j] = s3;
            }
        }
    }
    /// <summary>
    /// #209 close-parity: parallel-M wrapper around SgemmDirect's tile loop.
    /// Distributes the outer-M loop's Mr=6 blocks across cores via the
    /// persistent thread pool. Each chunk handles a contiguous range of
    /// Mr-row blocks; chunks write to disjoint output rows (no contention).
    ///
    /// <para>Skips the JIT fat-kernel path (one-shot machine-code blob for
    /// the entire [mFull, n] region) — that path was tuned for sub-µs
    /// dispatch but is single-threaded; for medium shapes parallelism wins
    /// more than P/Invoke amortization.</para>
    ///
    /// <para>Uses store-only kernels (DirectKernel6x16Store / MaskedStore)
    /// because callers go through SgemmAddInternal with clearedOutput=true
    /// (the outer Sgemm clears C). Accumulating callers stay on
    /// single-threaded SgemmDirect.</para>
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void SgemmDirectParallelM(
        ReadOnlySpan<float> a, int lda,
        ReadOnlySpan<float> b, int ldb,
        Span<float> c,
        int m, int k, int n,
        bool clearedOutput)
    {
        // Fall back to single-threaded for the accumulate path — it's a
        // rare entry point (SgemmAdd with non-cleared C) and parallelizing
        // it would race on read-modify-write of C.
        if (!clearedOutput)
        {
            SgemmDirect(a, lda, b, ldb, c, m, k, n, clearedOutput);
            return;
        }

        int mFull = (m / Mr) * Mr;
        int numFullBlocks = mFull / Mr;     // count of complete Mr-row blocks
        int cores = Math.Max(1, Helpers.CpuParallelSettings.MaxDegreeOfParallelism);
        int numChunks = Math.Min(cores, (numFullBlocks + 1) / 2);
        // Per-chunk work floor: keep tiny (N-BEATS-scale) GEMMs SERIAL so the resident
        // worker pool stays parked instead of spinning through a microsecond dispatch.
        numChunks = CapDirectChunksByWork(numChunks, (long)m * k * n);
        if (numChunks <= 1)
        {
            // Not enough work to parallelize meaningfully.
            SgemmDirect(a, lda, b, ldb, c, m, k, n, clearedOutput);
            return;
        }
        int blocksPerChunk = (numFullBlocks + numChunks - 1) / numChunks;
        numChunks = (numFullBlocks + blocksPerChunk - 1) / blocksPerChunk;

        // 2D split: a short M (a linear layer's batch of 128 is 21 six-row blocks, so at most ~11 row chunks) left
        // most cores idle while every chunk streamed all of B. Column groups of whole 16-wide tiles fill the rest;
        // each task keeps one narrow B strip hot. The m % Mr tail rows run inside the last row chunk's tasks, not
        // serially afterwards. Every C element is still computed by exactly one task in the same K order.
        int nTiles = n / Nr;
        // Total tasks obey the same work cap as the row chunks: a small GEMM fanned over every core costs more in
        // dispatch than it gains (a transformer backward 64x256x192 went from 5 tasks to 30).
        int taskCap = CapDirectChunksByWork(cores, (long)m * k * n);
        int colGroups = Math.Max(1, Math.Min(nTiles, taskCap / numChunks));
        int tilesPerGroup = nTiles > 0 ? (nTiles + colGroups - 1) / colGroups : 0;
        if (nTiles > 0) colGroups = (nTiles + tilesPerGroup - 1) / tilesPerGroup;
        int mcTail = m - mFull;

        fixed (float* pAroot = a, pBroot = b, pCroot = c)
        {
            IntPtr ipA = (IntPtr)pAroot;
            IntPtr ipB = (IntPtr)pBroot;
            IntPtr ipC = (IntPtr)pCroot;
            int kCap = k, nCap = n, ldaCap = lda, ldbCap = ldb, rowChunks = numChunks;

            Helpers.PersistentParallelExecutor.Instance.Execute(rowChunks * colGroups, [MethodImpl(Hot)] (task) =>
            {
                int chunk = task / colGroups, group = task % colGroups;
                int blockStart = chunk * blocksPerChunk;
                int blockEnd = Math.Min(blockStart + blocksPerChunk, numFullBlocks);
                bool lastGroup = group == colGroups - 1;
                int jStart = group * tilesPerGroup * Nr;
                int jEnd = lastGroup ? nTiles * Nr : Math.Min(jStart + tilesPerGroup * Nr, nTiles * Nr);
                int ncTail = lastGroup ? nCap - nTiles * Nr : 0;

                float* pA = (float*)ipA;
                float* pB = (float*)ipB;
                float* pC = (float*)ipC;

                for (int i = blockStart * Mr; i < blockEnd * Mr; i += Mr)
                {
                    float* pARow = pA + i * ldaCap;
                    float* pCRow = pC + i * nCap;
                    for (int j = jStart; j < jEnd; j += Nr)
                        DirectKernel6x16Store(pARow, ldaCap, pB + j, ldbCap, pCRow + j, nCap, kCap);
                    if (ncTail > 0)
                    {
                        DirectKernelMxNMaskedStore(
                            pARow, ldaCap, pB + jEnd, ldbCap, pCRow + jEnd, nCap,
                            kCap, mcActual: Mr, ncActual: ncTail);
                    }
                }

                if (mcTail > 0 && chunk == rowChunks - 1)
                {
                    float* pARow = pA + mFull * ldaCap;
                    float* pCRow = pC + mFull * nCap;
                    for (int j = jStart; j < jEnd; j += Nr)
                    {
                        DirectKernelMxNMaskedStore(
                            pARow, ldaCap, pB + j, ldbCap, pCRow + j, nCap,
                            kCap, mcActual: mcTail, ncActual: Nr);
                    }
                    if (ncTail > 0)
                    {
                        DirectKernelMxNMaskedStore(
                            pARow, ldaCap, pB + jEnd, ldbCap, pCRow + jEnd, nCap,
                            kCap, mcActual: mcTail, ncActual: ncTail);
                    }
                }
            });
        }
    }

    [MethodImpl(Hot)]
    private static unsafe void SgemmDirectNarrowN(
        ReadOnlySpan<float> a, int lda,
        ReadOnlySpan<float> b, int ldb,
        Span<float> c,
        int m, int k, int n,
        bool clearedOutput)
    {
        int mFull = (m / Mr) * Mr;

        fixed (float* pAroot = a, pBroot = b, pCroot = c)
        {
#if NET9_0_OR_GREATER
            // Where the 512-bit tile runs: 16-lane dot products against B transposed, every lane busy.
            if (TrySgemmNarrowN512(pAroot, lda, pBroot, ldb, pCroot, n, m, k, n, clearedOutput)) return;
#endif
            for (int i = 0; i < mFull; i += Mr)
            {
                DirectKernelMxNarrow(
                    pAroot + i * lda, lda,
                    pBroot, ldb,
                    pCroot + i * n, n,
                    k, Mr, n, clearedOutput);
            }

            int mcTail = m - mFull;
            if (mcTail > 0)
            {
                DirectKernelMxNarrow(
                    pAroot + mFull * lda, lda,
                    pBroot, ldb,
                    pCroot + mFull * n, n,
                    k, mcTail, n, clearedOutput);
            }
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe void DirectKernelMxNarrow(
        [ReadOnlyOperand] float* pA, int lda,
        [ReadOnlyOperand] float* pB, int ldb,
        float* pC, int ldc,
        int k, int mcActual, int ncActual,
        bool clearedOutput)
    {
        var c00 = Vector256<float>.Zero; var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero; var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero; var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero; var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero; var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero; var c51 = Vector256<float>.Zero;

        int lane0N = ncActual >= 8 ? 8 : ncActual;
        int lane1N = ncActual > 8 ? ncActual - 8 : 0;
        var mask0 = _partialNrMasks[lane0N].AsSingle();
        var mask1 = _partialNrMasks[lane1N].AsSingle();
        bool hasTail = lane1N > 0;

        float* pA0 = pA;
        float* pA1 = pA + lda;
        float* pA2 = pA + lda * 2;
        float* pA3 = pA + lda * 3;
        float* pA4 = pA + lda * 4;
        float* pA5 = pA + lda * 5;

        for (int p = 0; p < k; p++)
        {
            var b0 = lane0N == 8 ? Avx.LoadVector256(pB) : Avx.MaskLoad(pB, mask0);
            var b1 = hasTail ? Avx.MaskLoad(pB + 8, mask1) : Vector256<float>.Zero;

            var a0 = Vector256.Create(pA0[p]);
            c00 = Fma.MultiplyAdd(a0, b0, c00);
            if (hasTail) c01 = Fma.MultiplyAdd(a0, b1, c01);

            if (mcActual > 1)
            {
                var a1 = Vector256.Create(pA1[p]);
                c10 = Fma.MultiplyAdd(a1, b0, c10);
                if (hasTail) c11 = Fma.MultiplyAdd(a1, b1, c11);
            }
            if (mcActual > 2)
            {
                var a2 = Vector256.Create(pA2[p]);
                c20 = Fma.MultiplyAdd(a2, b0, c20);
                if (hasTail) c21 = Fma.MultiplyAdd(a2, b1, c21);
            }
            if (mcActual > 3)
            {
                var a3 = Vector256.Create(pA3[p]);
                c30 = Fma.MultiplyAdd(a3, b0, c30);
                if (hasTail) c31 = Fma.MultiplyAdd(a3, b1, c31);
            }
            if (mcActual > 4)
            {
                var a4 = Vector256.Create(pA4[p]);
                c40 = Fma.MultiplyAdd(a4, b0, c40);
                if (hasTail) c41 = Fma.MultiplyAdd(a4, b1, c41);
            }
            if (mcActual > 5)
            {
                var a5 = Vector256.Create(pA5[p]);
                c50 = Fma.MultiplyAdd(a5, b0, c50);
                if (hasTail) c51 = Fma.MultiplyAdd(a5, b1, c51);
            }

            pB += ldb;
        }

        if (mcActual > 0) StoreNarrowRow(pC, mask0, mask1, c00, c01, hasTail, clearedOutput);
        if (mcActual > 1) StoreNarrowRow(pC + ldc, mask0, mask1, c10, c11, hasTail, clearedOutput);
        if (mcActual > 2) StoreNarrowRow(pC + ldc * 2, mask0, mask1, c20, c21, hasTail, clearedOutput);
        if (mcActual > 3) StoreNarrowRow(pC + ldc * 3, mask0, mask1, c30, c31, hasTail, clearedOutput);
        if (mcActual > 4) StoreNarrowRow(pC + ldc * 4, mask0, mask1, c40, c41, hasTail, clearedOutput);
        if (mcActual > 5) StoreNarrowRow(pC + ldc * 5, mask0, mask1, c50, c51, hasTail, clearedOutput);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StoreNarrowRow(
        float* row,
        Vector256<float> mask0,
        Vector256<float> mask1,
        Vector256<float> v0,
        Vector256<float> v1,
        bool hasTail,
        bool clearedOutput)
    {
        if (clearedOutput)
        {
            Avx.MaskStore(row, mask0, v0);
            if (hasTail) Avx.MaskStore(row + 8, mask1, v1);
            return;
        }

        Avx.MaskStore(row, mask0, Avx.Add(Avx.MaskLoad(row, mask0), v0));
        if (hasTail)
            Avx.MaskStore(row + 8, mask1, Avx.Add(Avx.MaskLoad(row + 8, mask1), v1));
    }

    /// <summary>
    /// Iter 34 hot kernel: direct 6×16 FMA over native strides. No packing,
    /// no fixed statements inside the inner loop (caller pins root pointers).
    /// Same 12-accumulator layout as <see cref="MicroKernel6x16"/> but reads
    /// A with stride lda (one scalar per row per K iter) and B with stride ldb
    /// (two YMM loads of contiguous 256+256 bits per K iter).
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void DirectKernel6x16(
        [ReadOnlyOperand] float* pA, int lda,
        [ReadOnlyOperand] float* pB, int ldb,
        float* pC, int ldc,
        int k)
    {
        var c00 = Vector256<float>.Zero; var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero; var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero; var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero; var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero; var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero; var c51 = Vector256<float>.Zero;

        // Hoist per-row A base pointers out of the K loop (avoids an IMUL per iter).
        float* pA0 = pA;
        float* pA1 = pA + lda;
        float* pA2 = pA + lda * 2;
        float* pA3 = pA + lda * 3;
        float* pA4 = pA + lda * 4;
        float* pA5 = pA + lda * 5;

        // Iter 38/38b (REVERTED): tried pre-broadcasting 6 A's (REGRESSED 44%
        // due to YMM register spilling — 12 accum + 2 B + 6 A = 20 needed,
        // only 16 available) and a separate 2× K-unroll-only variant
        // (NEUTRAL — RyuJIT already handles loop overhead at this density,
        // adding manual unroll didn't help and added code volume).
        // Reverted to iter 34 straight K-loop with broadcast→FMA interleaving
        // which keeps live YMM count at 14 (each A broadcast dies after 2
        // FMAs and recycles for the next row).
        for (int p = 0; p < k; p++)
        {
            var b0 = Avx.LoadVector256(pB);
            var b1 = Avx.LoadVector256(pB + 8);

            var a0 = Vector256.Create(pA0[p]);
            c00 = Fma.MultiplyAdd(a0, b0, c00); c01 = Fma.MultiplyAdd(a0, b1, c01);

            var a1 = Vector256.Create(pA1[p]);
            c10 = Fma.MultiplyAdd(a1, b0, c10); c11 = Fma.MultiplyAdd(a1, b1, c11);

            var a2 = Vector256.Create(pA2[p]);
            c20 = Fma.MultiplyAdd(a2, b0, c20); c21 = Fma.MultiplyAdd(a2, b1, c21);

            var a3 = Vector256.Create(pA3[p]);
            c30 = Fma.MultiplyAdd(a3, b0, c30); c31 = Fma.MultiplyAdd(a3, b1, c31);

            var a4 = Vector256.Create(pA4[p]);
            c40 = Fma.MultiplyAdd(a4, b0, c40); c41 = Fma.MultiplyAdd(a4, b1, c41);

            var a5 = Vector256.Create(pA5[p]);
            c50 = Fma.MultiplyAdd(a5, b0, c50); c51 = Fma.MultiplyAdd(a5, b1, c51);

            pB += ldb;
        }

        // Accumulate into C (load-add-store). Caller cleared C via Sgemm() so
        // on first call C contains zeros, but repeated MacroKernel-style
        // invocations compose correctly.
        Avx.Store(pC + 0, Avx.Add(c00, Avx.LoadVector256(pC + 0)));
        Avx.Store(pC + 8, Avx.Add(c01, Avx.LoadVector256(pC + 8)));
        pC += ldc;
        Avx.Store(pC + 0, Avx.Add(c10, Avx.LoadVector256(pC + 0)));
        Avx.Store(pC + 8, Avx.Add(c11, Avx.LoadVector256(pC + 8)));
        pC += ldc;
        Avx.Store(pC + 0, Avx.Add(c20, Avx.LoadVector256(pC + 0)));
        Avx.Store(pC + 8, Avx.Add(c21, Avx.LoadVector256(pC + 8)));
        pC += ldc;
        Avx.Store(pC + 0, Avx.Add(c30, Avx.LoadVector256(pC + 0)));
        Avx.Store(pC + 8, Avx.Add(c31, Avx.LoadVector256(pC + 8)));
        pC += ldc;
        Avx.Store(pC + 0, Avx.Add(c40, Avx.LoadVector256(pC + 0)));
        Avx.Store(pC + 8, Avx.Add(c41, Avx.LoadVector256(pC + 8)));
        pC += ldc;
        Avx.Store(pC + 0, Avx.Add(c50, Avx.LoadVector256(pC + 0)));
        Avx.Store(pC + 8, Avx.Add(c51, Avx.LoadVector256(pC + 8)));
    }

    /// <summary>
    /// Iter 34 edge kernel: masked 6×N or M×16 or M×N with direct A/B access.
    ///
    /// <para>
    /// Same 12-accumulator FMA body as <see cref="DirectKernel6x16"/>. The
    /// FMA loop always computes all 6×16 lanes (accumulators for inactive
    /// rows get zeroed later). Store phase uses <see cref="_partialNrMasks"/>
    /// for N lane masking and per-row mcActual guards for M.
    /// </para>
    /// <para>
    /// Critical invariant (that iter 29 violated): when mcActual &lt; Mr,
    /// rows past mcActual in pA are OUT OF BOUNDS. We must not deref those
    /// addresses. Guarded via explicit `if (mcActual &gt; N)` branches
    /// inside the K loop. Branches are loop-invariant and branch-predict
    /// perfectly, so they're effectively free after first-iter warmup.
    /// </para>
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void DirectKernelMxNMasked(
        [ReadOnlyOperand] float* pA, int lda,
        [ReadOnlyOperand] float* pB, int ldb,
        float* pC, int ldc,
        int k, int mcActual, int ncActual)
    {
        var c00 = Vector256<float>.Zero; var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero; var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero; var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero; var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero; var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero; var c51 = Vector256<float>.Zero;

        // Per-row A base pointers (avoid IMUL per K iter). We always compute
        // pA0..pA5 addresses but only *deref* the ones within mcActual.
        float* pA0 = pA;
        float* pA1 = pA + lda;
        float* pA2 = pA + lda * 2;
        float* pA3 = pA + lda * 3;
        float* pA4 = pA + lda * 4;
        float* pA5 = pA + lda * 5;

        // COLUMN LANE MASKS, HOISTED ABOVE THE K-LOOP because the B LOADS need them too.
        //
        // These kernels are entered for the N tail, where ncActual is 1..Nr-1, and they used to
        // load a full 16-wide B row on every k step regardless:
        //
        //     var b0 = Avx.LoadVector256(pB);
        //     var b1 = Avx.LoadVector256(pB + 8);
        //
        // The masks existed but were built AFTER the loop and used only to mask the STORE, so the
        // reads ran past the end of B. On the final k row the last address touched is
        // (k-1)*ldb + j + 15 while the operand check guarantees only (k-1)*ldb + n, and j + ncActual
        // equals n -- so a tail of ncActual columns over-reads by 16 - ncActual floats with no
        // slack to absorb it. It is harmless until that overhang crosses onto an unmapped page, and
        // then it is an AccessViolationException that kills the process rather than failing a test:
        // observed on a Linux CI runner as "Test Run Aborted / the host process exited
        // unexpectedly" inside a backward-pass GEMM, on a shard that reported 250 tests executed
        // and 0 failed.
        //
        // DirectKernelMxNarrow in this same file already loads B this way; these two kernels simply
        // did not. The full-width lane keeps its unmasked load so the ncActual == Nr callers (the M
        // tail, which passes ncActual: Nr) are not slowed down.
        int lane0N = ncActual >= 8 ? 8 : ncActual;
        int lane1N = ncActual >= 8 ? ncActual - 8 : 0;
        var mask0 = _partialNrMasks[lane0N].AsSingle();
        var mask1 = _partialNrMasks[lane1N].AsSingle();
        bool bLane0Full = lane0N == 8;
        bool bLane1Full = lane1N == 8;
        bool bLane1Any = lane1N > 0;

        for (int p = 0; p < k; p++)
        {
            var b0 = bLane0Full ? Avx.LoadVector256(pB) : Avx.MaskLoad(pB, mask0);
            var b1 = bLane1Full
                ? Avx.LoadVector256(pB + 8)
                : (bLane1Any ? Avx.MaskLoad(pB + 8, mask1) : Vector256<float>.Zero);

            // Row 0 always active (mcActual >= 1 guaranteed by caller).
            var a0 = Vector256.Create(pA0[p]);
            c00 = Fma.MultiplyAdd(a0, b0, c00); c01 = Fma.MultiplyAdd(a0, b1, c01);

            if (mcActual > 1)
            {
                var a1 = Vector256.Create(pA1[p]);
                c10 = Fma.MultiplyAdd(a1, b0, c10); c11 = Fma.MultiplyAdd(a1, b1, c11);
            }
            if (mcActual > 2)
            {
                var a2 = Vector256.Create(pA2[p]);
                c20 = Fma.MultiplyAdd(a2, b0, c20); c21 = Fma.MultiplyAdd(a2, b1, c21);
            }
            if (mcActual > 3)
            {
                var a3 = Vector256.Create(pA3[p]);
                c30 = Fma.MultiplyAdd(a3, b0, c30); c31 = Fma.MultiplyAdd(a3, b1, c31);
            }
            if (mcActual > 4)
            {
                var a4 = Vector256.Create(pA4[p]);
                c40 = Fma.MultiplyAdd(a4, b0, c40); c41 = Fma.MultiplyAdd(a4, b1, c41);
            }
            if (mcActual > 5)
            {
                var a5 = Vector256.Create(pA5[p]);
                c50 = Fma.MultiplyAdd(a5, b0, c50); c51 = Fma.MultiplyAdd(a5, b1, c51);
            }

            pB += ldb;
        }


        // Masked accumulate-and-store, row by row, skipping rows past mcActual.
        if (mcActual > 0) StoreMaskedAccumRowDirect(pC, mask0, mask1, c00, c01);
        if (mcActual > 1) StoreMaskedAccumRowDirect(pC + ldc, mask0, mask1, c10, c11);
        if (mcActual > 2) StoreMaskedAccumRowDirect(pC + ldc * 2, mask0, mask1, c20, c21);
        if (mcActual > 3) StoreMaskedAccumRowDirect(pC + ldc * 3, mask0, mask1, c30, c31);
        if (mcActual > 4) StoreMaskedAccumRowDirect(pC + ldc * 4, mask0, mask1, c40, c41);
        if (mcActual > 5) StoreMaskedAccumRowDirect(pC + ldc * 5, mask0, mask1, c50, c51);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StoreMaskedAccumRowDirect(
        float* row, Vector256<float> m0, Vector256<float> m1,
        Vector256<float> v0, Vector256<float> v1)
    {
        var existing0 = Avx.MaskLoad(row, m0);
        var existing1 = Avx.MaskLoad(row + 8, m1);
        Avx.MaskStore(row, m0, Avx.Add(existing0, v0));
        Avx.MaskStore(row + 8, m1, Avx.Add(existing1, v1));
    }

    // ───────────────────────────────────────────────────────────────────────
    // Iter 39: Store-only variants of the direct kernels. Identical FMA body
    // to the load-add-store versions, but the store phase OVERWRITES C
    // instead of accumulating. Caller (SgemmDirect with clearedOutput=true)
    // guarantees C was zeroed before the call, so overwriting is correct.
    // Saves 12 vmovups loads + 12 vaddps adds per micro-tile (about 24-36
    // cycles on Zen 2 = 7-10 ns per call × 672 calls ≈ 5-7 µs per Q·K^T).
    // ───────────────────────────────────────────────────────────────────────

    /// <summary>
    /// Iter 39: store-only variant of <see cref="DirectKernel6x16"/>. Same
    /// 12-accumulator FMA body, plain Avx.Store at exit (no load-add).
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void DirectKernel6x16Store(
        [ReadOnlyOperand] float* pA, int lda,
        [ReadOnlyOperand] float* pB, int ldb,
        float* pC, int ldc,
        int k)
    {
        var c00 = Vector256<float>.Zero; var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero; var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero; var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero; var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero; var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero; var c51 = Vector256<float>.Zero;

        float* pA0 = pA;
        float* pA1 = pA + lda;
        float* pA2 = pA + lda * 2;
        float* pA3 = pA + lda * 3;
        float* pA4 = pA + lda * 4;
        float* pA5 = pA + lda * 5;

        for (int p = 0; p < k; p++)
        {
            var b0 = Avx.LoadVector256(pB);
            var b1 = Avx.LoadVector256(pB + 8);

            var a0 = Vector256.Create(pA0[p]);
            c00 = Fma.MultiplyAdd(a0, b0, c00); c01 = Fma.MultiplyAdd(a0, b1, c01);

            var a1 = Vector256.Create(pA1[p]);
            c10 = Fma.MultiplyAdd(a1, b0, c10); c11 = Fma.MultiplyAdd(a1, b1, c11);

            var a2 = Vector256.Create(pA2[p]);
            c20 = Fma.MultiplyAdd(a2, b0, c20); c21 = Fma.MultiplyAdd(a2, b1, c21);

            var a3 = Vector256.Create(pA3[p]);
            c30 = Fma.MultiplyAdd(a3, b0, c30); c31 = Fma.MultiplyAdd(a3, b1, c31);

            var a4 = Vector256.Create(pA4[p]);
            c40 = Fma.MultiplyAdd(a4, b0, c40); c41 = Fma.MultiplyAdd(a4, b1, c41);

            var a5 = Vector256.Create(pA5[p]);
            c50 = Fma.MultiplyAdd(a5, b0, c50); c51 = Fma.MultiplyAdd(a5, b1, c51);

            pB += ldb;
        }

        // Store-only: caller cleared C, so OVERWRITE not accumulate.
        Avx.Store(pC + 0, c00); Avx.Store(pC + 8, c01); pC += ldc;
        Avx.Store(pC + 0, c10); Avx.Store(pC + 8, c11); pC += ldc;
        Avx.Store(pC + 0, c20); Avx.Store(pC + 8, c21); pC += ldc;
        Avx.Store(pC + 0, c30); Avx.Store(pC + 8, c31); pC += ldc;
        Avx.Store(pC + 0, c40); Avx.Store(pC + 8, c41); pC += ldc;
        Avx.Store(pC + 0, c50); Avx.Store(pC + 8, c51);
    }

    /// <summary>
    /// Iter 39: store-only variant of <see cref="DirectKernelMxNMasked"/>.
    /// Same 12-accumulator FMA body with mcActual guards, plain MaskStore
    /// at exit (no MaskLoad-add). Caller cleared C.
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void DirectKernelMxNMaskedStore(
        [ReadOnlyOperand] float* pA, int lda,
        [ReadOnlyOperand] float* pB, int ldb,
        float* pC, int ldc,
        int k, int mcActual, int ncActual)
    {
        var c00 = Vector256<float>.Zero; var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero; var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero; var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero; var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero; var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero; var c51 = Vector256<float>.Zero;

        float* pA0 = pA;
        float* pA1 = pA + lda;
        float* pA2 = pA + lda * 2;
        float* pA3 = pA + lda * 3;
        float* pA4 = pA + lda * 4;
        float* pA5 = pA + lda * 5;

        // COLUMN LANE MASKS, HOISTED ABOVE THE K-LOOP because the B LOADS need them too.
        //
        // These kernels are entered for the N tail, where ncActual is 1..Nr-1, and they used to
        // load a full 16-wide B row on every k step regardless:
        //
        //     var b0 = Avx.LoadVector256(pB);
        //     var b1 = Avx.LoadVector256(pB + 8);
        //
        // The masks existed but were built AFTER the loop and used only to mask the STORE, so the
        // reads ran past the end of B. On the final k row the last address touched is
        // (k-1)*ldb + j + 15 while the operand check guarantees only (k-1)*ldb + n, and j + ncActual
        // equals n -- so a tail of ncActual columns over-reads by 16 - ncActual floats with no
        // slack to absorb it. It is harmless until that overhang crosses onto an unmapped page, and
        // then it is an AccessViolationException that kills the process rather than failing a test:
        // observed on a Linux CI runner as "Test Run Aborted / the host process exited
        // unexpectedly" inside a backward-pass GEMM, on a shard that reported 250 tests executed
        // and 0 failed.
        //
        // DirectKernelMxNarrow in this same file already loads B this way; these two kernels simply
        // did not. The full-width lane keeps its unmasked load so the ncActual == Nr callers (the M
        // tail, which passes ncActual: Nr) are not slowed down.
        int lane0N = ncActual >= 8 ? 8 : ncActual;
        int lane1N = ncActual >= 8 ? ncActual - 8 : 0;
        var mask0 = _partialNrMasks[lane0N].AsSingle();
        var mask1 = _partialNrMasks[lane1N].AsSingle();
        bool bLane0Full = lane0N == 8;
        bool bLane1Full = lane1N == 8;
        bool bLane1Any = lane1N > 0;

        for (int p = 0; p < k; p++)
        {
            var b0 = bLane0Full ? Avx.LoadVector256(pB) : Avx.MaskLoad(pB, mask0);
            var b1 = bLane1Full
                ? Avx.LoadVector256(pB + 8)
                : (bLane1Any ? Avx.MaskLoad(pB + 8, mask1) : Vector256<float>.Zero);

            var a0 = Vector256.Create(pA0[p]);
            c00 = Fma.MultiplyAdd(a0, b0, c00); c01 = Fma.MultiplyAdd(a0, b1, c01);

            if (mcActual > 1)
            {
                var a1 = Vector256.Create(pA1[p]);
                c10 = Fma.MultiplyAdd(a1, b0, c10); c11 = Fma.MultiplyAdd(a1, b1, c11);
            }
            if (mcActual > 2)
            {
                var a2 = Vector256.Create(pA2[p]);
                c20 = Fma.MultiplyAdd(a2, b0, c20); c21 = Fma.MultiplyAdd(a2, b1, c21);
            }
            if (mcActual > 3)
            {
                var a3 = Vector256.Create(pA3[p]);
                c30 = Fma.MultiplyAdd(a3, b0, c30); c31 = Fma.MultiplyAdd(a3, b1, c31);
            }
            if (mcActual > 4)
            {
                var a4 = Vector256.Create(pA4[p]);
                c40 = Fma.MultiplyAdd(a4, b0, c40); c41 = Fma.MultiplyAdd(a4, b1, c41);
            }
            if (mcActual > 5)
            {
                var a5 = Vector256.Create(pA5[p]);
                c50 = Fma.MultiplyAdd(a5, b0, c50); c51 = Fma.MultiplyAdd(a5, b1, c51);
            }

            pB += ldb;
        }


        // Store-only: plain MaskStore (no MaskLoad-add).
        if (mcActual > 0) StoreMaskedRowDirect(pC, mask0, mask1, c00, c01);
        if (mcActual > 1) StoreMaskedRowDirect(pC + ldc, mask0, mask1, c10, c11);
        if (mcActual > 2) StoreMaskedRowDirect(pC + ldc * 2, mask0, mask1, c20, c21);
        if (mcActual > 3) StoreMaskedRowDirect(pC + ldc * 3, mask0, mask1, c30, c31);
        if (mcActual > 4) StoreMaskedRowDirect(pC + ldc * 4, mask0, mask1, c40, c41);
        if (mcActual > 5) StoreMaskedRowDirect(pC + ldc * 5, mask0, mask1, c50, c51);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StoreMaskedRowDirect(
        float* row, Vector256<float> m0, Vector256<float> m1,
        Vector256<float> v0, Vector256<float> v1)
    {
        // Plain MaskStore — no MaskLoad-add. Caller guarantees C was cleared
        // (zeros where ncActual == Nr; lane masking still preserves the
        // surrounding-data invariant for partial-nc tiles where the masked-out
        // lanes shouldn't be touched).
        Avx.MaskStore(row, m0, v0);
        Avx.MaskStore(row + 8, m1, v1);
    }

    /// <summary>
    /// Tiled GEMM with panel packing and FMA micro-kernel.
    /// Follows BLIS architecture: loop order is jc -> pc -> ic -> jr -> ir.
    /// Supports parallelism over both M and N dimensions for different matrix shapes.
    /// </summary>
    /// <summary>
    /// Small-M GEMM: for M &lt;= 64, skip packing and compute directly.
    /// Each row of C is computed as a dot product of a row of A with columns of B,
    /// using SIMD to process 8 columns of B at a time.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void SgemmSmallM(
        ReadOnlySpan<float> a, int lda, bool transA,
        ReadOnlySpan<float> b, int ldb, bool transB,
        Span<float> c,
        int m, int k, int n)
    {
        fixed (float* pA = a, pB = b, pC = c)
        {
            for (int i = 0; i < m; i++)
            {
                int cRow = i * n;
                // Process N in chunks of 8 (AVX2 width)
                int j = 0;
                for (; j + 8 <= n; j += 8)
                {
                    var acc = Vector256<float>.Zero;
                    for (int p = 0; p < k; p++)
                    {
                        float aVal = transA ? pA[p * lda + i] : pA[i * lda + p];
                        var aVec = Vector256.Create(aVal);
                        int bIdx = transB ? (j * ldb + p) : (p * ldb + j);
                        // For transB, elements are strided — need gather or scalar
                        if (!transB)
                        {
                            var bVec = Avx.LoadVector256(pB + bIdx);
                            acc = Fma.MultiplyAdd(aVec, bVec, acc);
                        }
                        else
                        {
                            // Gather from transposed B — each element at stride ldb
                            var bVec = Vector256.Create(
                                pB[j * ldb + p], pB[(j + 1) * ldb + p], pB[(j + 2) * ldb + p], pB[(j + 3) * ldb + p],
                                pB[(j + 4) * ldb + p], pB[(j + 5) * ldb + p], pB[(j + 6) * ldb + p], pB[(j + 7) * ldb + p]);
                            acc = Fma.MultiplyAdd(aVec, bVec, acc);
                        }
                    }
                    Avx.Store(pC + cRow + j, acc);
                }
                // Scalar tail — use FMA to match SIMD rounding behavior
                for (; j < n; j++)
                {
                    float sum = 0;
                    for (int p = 0; p < k; p++)
                    {
                        float aVal = transA ? pA[p * lda + i] : pA[i * lda + p];
                        float bVal = transB ? pB[j * ldb + p] : pB[p * ldb + j];
                        sum = MathF.FusedMultiplyAdd(aVal, bVal, sum);
                    }
                    pC[cRow + j] = sum;
                }
            }
        }
    }

    /// <summary>
    /// Packed-panel sizes for one <see cref="SgemmTiled"/> call: a panel is at most Mc x Kc of A and Kc x Nc of B, and
    /// never more than the problem itself (rounded up to the micro-tile). Sizing by the Mc/Kc/Nc ceilings alone rented
    /// 8 MB for B on every thread, whatever the shape: a compiled training step's [64 x 32] weight-gradient GEMM paid
    /// that once per worker thread.
    /// </summary>
    internal static (int PackedA, int PackedB) TiledPackSizes(int mc, int m, int k, int n)
    {
        int panelM = Math.Min(mc, m), panelK = Math.Min(Kc, k), panelN = Math.Min(Nc, n);
        int mcRounded = ((panelM + Mr - 1) / Mr) * Mr;   // PackA/PackB pad to whole micro-tiles
        int ncRounded = ((panelN + Nr - 1) / Nr) * Nr;
        return (mcRounded * panelK, panelK * ncRounded);
    }

    [MethodImpl(Hot)]
    private static void SgemmTiled(
        ReadOnlySpan<float> a, int lda, bool transA,
        ReadOnlySpan<float> b, int ldb, bool transB,
        Span<float> c,
        int m, int k, int n,
        bool allowParallel = true)
    {
        // Decide parallel vs sequential up front. Parallel dispatches either:
        //   - 1D parallel (SgemmTiledParallelM): row blocks only, when nc is too small
        //     to justify col-sub parallelism OR when numRowBlocks already matches the
        //     target core count.
        //   - 2D parallel (SgemmTiledParallel2D): (row block × col sub) grid, when
        //     either M or N alone doesn't saturate available cores. Handles row-heavy
        //     problems (1024²) by splitting columns too, AND col-heavy problems
        //     (LM-head [64, 128]x[128, 50257]) by parallelizing the 1 row block across
        //     many col subs.
        //
        // allowParallel=false: caller is inside an outer Parallel.For region and is
        // already providing parallelism (e.g. SDPA per-head dispatch). Force sequential
        // to avoid spawning (outer_workers × inner_workers) tasks for (cores) cores.
        int maxThreads = Helpers.CpuParallelSettings.MaxDegreeOfParallelism;
        // Adaptive Mc (iter 33): Small m (< 2048) uses SmallMc=128 for cache
        // behavior that matches iter 18c's parity on Square 1152² and keeps
        // 1D dispatch at numRowBlocks=9 (9 tiles for 16 cores is fine, avoids
        // 2D dispatch overhead). Large m (≥ 2048) uses LargeMc=192 for Square
        // 4608²'s L2 saturation win (0.95× of MKL). Shadowed as `Mc` locally
        // so the rest of SgemmTiled's body reads unchanged.
        int Mc = ChooseAdaptiveMc(m, k, n);
        int numRowBlocks = (m + Mc - 1) / Mc;
        bool canParallelize = allowParallel
            && maxThreads > 1
            && numRowBlocks >= 1
            && !transA && !transB  // Parallel path uses the no-transpose Pack overloads
            && (long)m * k * n >= ParallelWorkThreshold;

        var (packedASize, packedBSize) = TiledPackSizes(Mc, m, k, n);
        float[] packedABuf = ArrayPool<float>.Shared.Rent(packedASize);
        float[] packedBBuf = ArrayPool<float>.Shared.Rent(packedBSize);

        try
        {
            for (int jc = 0; jc < n; jc += Nc)
            {
                int nc = Math.Min(Nc, n - jc);

                for (int pc = 0; pc < k; pc += Kc)
                {
                    int kc = Math.Min(Kc, k - pc);

                    // Decide per-tile parallel dispatch. numColSubs is adaptive to
                    // logical core count so numRowBlocks * numColSubs ≈ maxThreads.
                    // Iter 5: logical cores, not physical — SMT siblings help because
                    // blocked GEMM is load-port-limited not FMA-port-limited.
                    // Iter 7: allow numRowBlocks=1 through the 2D path so col-heavy
                    // problems like LM-head [64,128]x[128,50257] get parallelism.
                    int desiredColSubs = canParallelize ? Math.Max(1, maxThreads / numRowBlocks) : 1;
                    int maxColSubs = Math.Max(1, nc / (Nr * 4));
                    int numColSubs = Math.Min(desiredColSubs, maxColSubs);
                    int totalTiles = numRowBlocks * numColSubs;

                    // Iter 31b (REVERTED): tried gating 2D with (a) numRowBlocks
                    // * 2 < maxThreads AND (b) totalWork >= 2.5G to prevent the
                    // Square 1152² regression from iter 31. Catastrophic result:
                    // shapes that got kicked from 2D to 1D regressed 100-360%
                    // because 1D at numRowBlocks=6 leaves 10 of 16 cores idle
                    // (and Batched B=1's numRowBlocks=2 at Mc=192 leaves 14
                    // cores idle). The 2D dispatch was PROTECTING these shapes,
                    // not hurting them. Data:
                    //   Square 1152² Mc=192+2D: 4,487 µs (+9% vs iter 18c)
                    //   Square 1152² Mc=192+1D: 9,005 µs (+119% vs iter 18c)
                    //   Batched B=1  Mc=192+2D: 5,612 µs
                    //   Batched B=1  Mc=192+1D: 26,069 µs (+364%)
                    // So 2D at Mc=192 is the MINIMUM regression possible for
                    // these shapes. Kept the original unconditional-2D gate.
                    // The Square 1152² +9% under iter 31 is an accepted cost
                    // of Mc=192; see iter31b-run.log for evidence.
                    bool used2D = canParallelize && numColSubs >= 2 && totalTiles >= 2;
                    bool used1D = canParallelize && !used2D && numRowBlocks >= 2;

                    if (used2D)
                    {
                        SgemmTiledParallel2D(
                            a, b, c,
                            m, k, n,
                            jc, nc, pc, kc,
                            numRowBlocks, numColSubs);
                    }
                    else if (used1D)
                    {
                        // 1D parallel-M: each worker owns a disjoint row block with its
                        // own packed-A, B is packed once and shared read-only. Output
                        // row ranges are disjoint so no synchronization on C is needed.
                        SgemmTiledParallelM(
                            a, b, c,
                            m, k, n,
                            jc, nc, pc, kc,
                            numRowBlocks, packedBBuf);
                    }
                    else
                    {
                        // Sequential path (original)
                        PackA(a, packedABuf, lda, transA, ic: 0, mc: Math.Min(Mc, m), pc, kc);
                        PackB(b, packedBBuf, ldb, transB, pc, kc, jc, nc);

                        for (int ic = 0; ic < m; ic += Mc)
                        {
                            int mc = Math.Min(Mc, m - ic);
                            if (ic > 0) // first block already packed above
                                PackA(a, packedABuf, lda, transA, ic, mc, pc, kc);
                            MacroKernel(packedABuf, packedBBuf, c, mc, nc, kc, n, ic, jc);
                        }
                    }
                }
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(packedABuf);
            ArrayPool<float>.Shared.Return(packedBBuf);
        }
    }

    /// <summary>
    /// N-dimension parallel GEMM: splits columns across workers.
    /// Ideal for small M, large N (e.g. Conv2D im2col where M=outChannels, N=outputSize).
    /// Each worker packs its own B slice and processes all M rows for that column range.
    /// Uses unsafe pinned pointers to avoid array copies for closure capture.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void SgemmTiledParallelN(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m, int k, int n,
        int jc, int nc, int pc, int kc,
        int numNrBlocks, int maxThreads,
        float[] packedABuf)
    {
        int numWorkers = Math.Min(maxThreads, numNrBlocks);
        int nrPerWorker = (numNrBlocks + numWorkers - 1) / numWorkers;

        // Iter 33: adaptive Mc (must match SgemmTiled's choice for consistency)
        int Mc = ChooseAdaptiveMc(m, k, n);

        // Pre-pack A (shared across all workers, m is small so only 1 Mc block)
        int firstMc = Math.Min(Mc, m);
        PackA(a, packedABuf, k, 0, firstMc, pc, kc);

        // Pre-pack B slices for each worker
        var packedBSlices = new float[numWorkers][];
        var sliceNcs = new int[numWorkers];
        var sliceJStarts = new int[numWorkers];
        int actualWorkers = numWorkers;

        for (int w = 0; w < numWorkers; w++)
        {
            int nrStart = w * nrPerWorker;
            if (nrStart >= numNrBlocks) { actualWorkers = w; break; }
            int nrEnd = Math.Min(nrStart + nrPerWorker, numNrBlocks);
            int jStart = nrStart * Nr;
            int jEnd = Math.Min(nrEnd * Nr, nc);
            int localNc = jEnd - jStart;
            sliceNcs[w] = localNc;
            sliceJStarts[w] = jStart;

            // Round up to Nr boundary since PackB pads remaining columns
            int packedNc = ((localNc + Nr - 1) / Nr) * Nr;
            packedBSlices[w] = ArrayPool<float>.Shared.Rent(kc * packedNc);
            PackB(b, packedBSlices[w], n, pc, kc, jc + jStart, localNc);
        }

        // Pin A (only needed if m > Mc for additional blocks)
        float[]? aArr = null;
        GCHandle aHandle = default;
        float* aPtr = null;
        if (m > Mc)
        {
            aArr = ArrayPool<float>.Shared.Rent(a.Length);
            a.CopyTo(aArr);
            aHandle = GCHandle.Alloc(aArr, GCHandleType.Pinned);
            aPtr = (float*)aHandle.AddrOfPinnedObject();
        }

        try
        {
            // Capture locals for closure
            var localPackedABuf = packedABuf;
            var localPackedBSlices = packedBSlices;
            var localSliceNcs = sliceNcs;
            var localSliceJStarts = sliceJStarts;
            var localAPtr = aPtr;
            int localALen = a.Length;
            int localM = m, localK = k, localN = n;
            int localJc = jc, localPc = pc, localKc = kc;
            int localFirstMc = firstMc;
            int cLen = c.Length;

            // Pin C for direct pointer access (workers write to non-overlapping columns)
            fixed (float* cPtr = c)
            {
                var localCPtr = cPtr;
                var localCLen = cLen;

                Helpers.CpuParallelSettings.LightweightParallel(actualWorkers, [MethodImpl(Hot)] (workerId) =>
                {
                    int workerNc = localSliceNcs[workerId];
                    int jStart = localSliceJStarts[workerId];
                    var cSpan = new Span<float>(localCPtr, localCLen);

                    // First Mc block: use shared pre-packed A
                    MacroKernel(localPackedABuf, localPackedBSlices[workerId],
                        cSpan, localFirstMc, workerNc, localKc, localN, 0, localJc + jStart);

                    // Additional Mc blocks (if m > Mc)
                    for (int ic = Mc; ic < localM; ic += Mc)
                    {
                        int mc = Math.Min(Mc, localM - ic);
                        // Round up to Mr boundary since PackA pads remaining rows
                        int packedMc = ((mc + Mr - 1) / Mr) * Mr;
                        float[] workerPackedA = ArrayPool<float>.Shared.Rent(packedMc * localKc);
                        try
                        {
                            var aSpan = new ReadOnlySpan<float>(localAPtr, localALen);
                            PackA(aSpan, workerPackedA, localK, ic, mc, localPc, localKc);
                            MacroKernel(workerPackedA, localPackedBSlices[workerId],
                                cSpan, mc, workerNc, localKc, localN, ic, localJc + jStart);
                        }
                        finally
                        {
                            ArrayPool<float>.Shared.Return(workerPackedA);
                        }
                    }
                });
            }
        }
        finally
        {
            if (aHandle.IsAllocated) aHandle.Free();
            if (aArr is not null) ArrayPool<float>.Shared.Return(aArr);
            for (int w = 0; w < actualWorkers; w++)
            {
                ArrayPool<float>.Shared.Return(packedBSlices[w]);
            }
        }
    }

    /// <summary>
    /// M-dimension parallel GEMM: splits rows across workers.
    /// Ideal for tall matrices (m >= 512). Uses pinned pointers to avoid array copies.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void SgemmTiledParallelM(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m, int k, int n,
        int jc, int nc, int pc, int kc,
        int numRowBlocks, float[] packedBBuf)
    {
        // Iter 33: adaptive Mc (must match SgemmTiled's choice for consistency)
        int Mc = ChooseAdaptiveMc(m, k, n);

        // Pack B once (shared across all M workers, read-only)
        PackB(b, packedBBuf, n, pc, kc, jc, nc);

        // Pin A for closure capture (workers read non-overlapping rows)
        float[] aArr = ArrayPool<float>.Shared.Rent(a.Length);
        a.CopyTo(aArr);
        var aHandle = GCHandle.Alloc(aArr, GCHandleType.Pinned);

        try
        {
            var localPackedBBuf = packedBBuf;
            int localM = m, localK = k, localN = n;
            int localJc = jc, localNc = nc, localPc = pc, localKc = kc;
            float* localAPtr = (float*)aHandle.AddrOfPinnedObject();
            int localALen = a.Length;
            int cLen = c.Length;

            // Pin C for direct pointer access (workers write to non-overlapping rows)
            fixed (float* cPtr = c)
            {
                var localCPtr = cPtr;
                var localCLen = cLen;

                Helpers.CpuParallelSettings.LightweightParallel(numRowBlocks, iiBlock =>
                {
                    int ic = iiBlock * Mc;
                    int mc = Math.Min(Mc, localM - ic);
                    // Round up to Mr boundary since PackA pads remaining rows
                    int packedMc = ((mc + Mr - 1) / Mr) * Mr;
                    float[] localPackedA = ArrayPool<float>.Shared.Rent(packedMc * localKc);
                    try
                    {
                        var aSpan = new ReadOnlySpan<float>(localAPtr, localALen);
                        var cSpan = new Span<float>(localCPtr, localCLen);
                        PackA(aSpan, localPackedA, localK, ic, mc, localPc, localKc);
                        MacroKernel(localPackedA, localPackedBBuf, cSpan, mc, localNc, localKc, localN, ic, localJc);
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(localPackedA);
                    }
                });
            }
        }
        finally
        {
            aHandle.Free();
            ArrayPool<float>.Shared.Return(aArr);
        }
    }

    /// <summary>
    /// 2D parallel GEMM: dispatches a grid of (ic_block × jc_sub) tiles in parallel.
    /// Iter 4 (2026-04-11): breaks past the numRowBlocks parallelism ceiling. On a
    /// 16-core machine at 1024² with Mc=128, the 1D M-parallel path was limited to
    /// 8 workers; this variant adds col-sub parallelism to fill the remaining cores.
    ///
    /// Layout:
    ///   - Each row block r has its own packed-A buffer, shared across all col subs
    ///     (so PackA runs numRowBlocks times total, not numRowBlocks * numColSubs).
    ///   - Each col sub cs has its own packed-B buffer, shared across all row blocks
    ///     (so PackB runs numColSubs times, not numRowBlocks * numColSubs).
    ///   - Compute dispatches numRowBlocks * numColSubs tiles in parallel, each
    ///     reading its row's packed-A and its col-sub's packed-B, writing to a
    ///     disjoint (mc x subNc) region of C.
    ///
    /// Determinism: output regions are disjoint per tile, inner pc loop is still
    /// sequential, and the micro-kernel's FMA order is fixed. Results are bit-exact
    /// identical to the sequential and 1D-parallel paths.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void SgemmTiledParallel2D(
        ReadOnlySpan<float> a,
        ReadOnlySpan<float> b,
        Span<float> c,
        int m, int k, int n,
        int jc, int nc, int pc, int kc,
        int numRowBlocks, int numColSubBlocks)
    {
        // Iter 33: adaptive Mc (must match SgemmTiled's choice for consistency)
        int Mc = ChooseAdaptiveMc(m, k, n);

        // colSubSize: number of B columns per sub-block, rounded down to a multiple
        // of Nr so MacroKernel's Nr panel loop stays clean. The last sub absorbs the
        // remainder. If nc < numColSubBlocks*Nr, fall back to the 1D parallel path.
        int colSubSize = (nc / numColSubBlocks / Nr) * Nr;
        if (colSubSize < Nr)
        {
            // Degenerate — not enough cols per sub. Caller should have checked,
            // but we guard here to avoid a zero-sized sub.
            colSubSize = nc;
            numColSubBlocks = 1;
        }

        int mcRounded = ((Mc + Mr - 1) / Mr) * Mr;
        int packedASizePerRow = mcRounded * Kc;
        int colSubRounded = ((colSubSize + Nr - 1) / Nr) * Nr;
        int lastColSubWidth = nc - (numColSubBlocks - 1) * colSubSize;
        int lastColSubRounded = ((lastColSubWidth + Nr - 1) / Nr) * Nr;
        int packedBSizePerSub = Kc * Math.Max(colSubRounded, lastColSubRounded);

        var packedABufs = new float[numRowBlocks][];
        var packedBBufs = new float[numColSubBlocks][];
        for (int r = 0; r < numRowBlocks; r++)
            packedABufs[r] = ArrayPool<float>.Shared.Rent(packedASizePerRow);
        for (int cs = 0; cs < numColSubBlocks; cs++)
            packedBBufs[cs] = ArrayPool<float>.Shared.Rent(packedBSizePerSub);

        try
        {
            var localPackedABufs = packedABufs;
            var localPackedBBufs = packedBBufs;
            int localM = m, localK = k, localN = n;
            int localJc = jc, localNc = nc, localPc = pc, localKc = kc;
            int localColSubSize = colSubSize;
            int localNumColSubs = numColSubBlocks;
            int localMc = Mc;

            // Pin A, B, C directly via the input spans — no extra copy. The fixed
            // block outlives every LightweightParallel call below (synchronous
            // dispatch waits for all workers before returning), so the pointers
            // stay valid throughout. Iter 6: previous version copied A and B into
            // rented arrays for pinning, which added 8MB of serial copy at 1024².
            fixed (float* aPtr0 = a)
            fixed (float* bPtr0 = b)
            fixed (float* cPtr0 = c)
            {
                float* localAPtr = aPtr0;
                int localALen = a.Length;
                float* localBPtr = bPtr0;
                int localBLen = b.Length;
                float* localCPtr = cPtr0;
                int localCLen = c.Length;

                // Iter 12: fuse phases 1 (pack A) and 2 (pack B) into a single parallel
                // dispatch to save one barrier per (jc, pc) iteration. Tasks 0..numRowBlocks-1
                // pack A, tasks numRowBlocks..numRowBlocks+numColSubs-1 pack B. All
                // independent output buffers — no contention, all can run concurrently.
                int numPackTasks = numRowBlocks + numColSubBlocks;
                int localNumRowBlocks = numRowBlocks;
                Helpers.CpuParallelSettings.LightweightParallel(numPackTasks, taskId =>
                {
                    if (taskId < localNumRowBlocks)
                    {
                        // Pack A for row block r = taskId
                        int r = taskId;
                        int ic = r * localMc;
                        int mcLocal = Math.Min(localMc, localM - ic);
                        if (mcLocal > 0)
                        {
                            var aSpan = new ReadOnlySpan<float>(localAPtr, localALen);
                            PackA(aSpan, localPackedABufs[r], localK, ic, mcLocal, localPc, localKc);
                        }
                    }
                    else
                    {
                        // Pack B for col sub cs = taskId - numRowBlocks
                        int cs = taskId - localNumRowBlocks;
                        int jStart = cs * localColSubSize;
                        int subNc = (cs == localNumColSubs - 1) ? (localNc - jStart) : localColSubSize;
                        if (subNc > 0)
                        {
                            var bSpan = new ReadOnlySpan<float>(localBPtr, localBLen);
                            PackB(bSpan, localPackedBBufs[cs], localN, localPc, localKc, localJc + jStart, subNc);
                        }
                    }
                });

                // Phase 2 (was 3): parallel compute for all (ic, jc_sub) tiles.
                int totalTiles = numRowBlocks * numColSubBlocks;
                Helpers.CpuParallelSettings.LightweightParallel(totalTiles, tileId =>
                {
                    int r = tileId / localNumColSubs;
                    int cs = tileId % localNumColSubs;
                    int ic = r * localMc;
                    int mcLocal = Math.Min(localMc, localM - ic);
                    int jStart = cs * localColSubSize;
                    int subNc = (cs == localNumColSubs - 1) ? (localNc - jStart) : localColSubSize;
                    if (mcLocal > 0 && subNc > 0)
                    {
                        var cSpan = new Span<float>(localCPtr, localCLen);
                        MacroKernel(
                            localPackedABufs[r], localPackedBBufs[cs],
                            cSpan, mcLocal, subNc, localKc, localN,
                            ic, localJc + jStart);
                    }
                });
            }
        }
        finally
        {
            for (int r = 0; r < numRowBlocks; r++)
                ArrayPool<float>.Shared.Return(packedABufs[r]);
            for (int cs = 0; cs < numColSubBlocks; cs++)
                ArrayPool<float>.Shared.Return(packedBBufs[cs]);
        }
    }

    /// <summary>
    /// Pack op(A)[ic:ic+mc, pc:pc+kc] into row-panel format for sequential access in micro-kernel.
    /// When transA=false: reads A[row, col] = a[row*lda + col] (row-major).
    /// When transA=true:  reads A^T[row, col] = a[col*lda + row] (transposed).
    /// Layout: groups of Mr rows, each stored as Mr x kc contiguous block.
    /// Iter 14: non-transpose full-Mr panel path uses direct pointer arithmetic with
    /// 6 hoisted row pointers and inner-loop unroll-by-4. Eliminates the JIT's bounds
    /// checks and repeated index calculations, cutting pack A time substantially.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void PackA(ReadOnlySpan<float> a, float[] packed, int lda, bool transA, int ic, int mc, int pc, int kc)
    {
        int pos = 0;
        int i = 0;

#if NET5_0_OR_GREATER
        // Fast path: non-transpose, full Mr-row panels. Hoist 6 row pointers out
        // of the p-loop, unroll p by 4.
        if (!transA)
        {
            fixed (float* aPtr = a)
            fixed (float* packedPtr = packed)
            {
                for (; i + Mr <= mc; i += Mr)
                {
                    float* row0 = aPtr + (ic + i + 0) * lda + pc;
                    float* row1 = aPtr + (ic + i + 1) * lda + pc;
                    float* row2 = aPtr + (ic + i + 2) * lda + pc;
                    float* row3 = aPtr + (ic + i + 3) * lda + pc;
                    float* row4 = aPtr + (ic + i + 4) * lda + pc;
                    float* row5 = aPtr + (ic + i + 5) * lda + pc;
                    float* pp = packedPtr + pos;

                    int p = 0;
                    for (; p + 4 <= kc; p += 4)
                    {
                        pp[0] = row0[0]; pp[1] = row1[0]; pp[2] = row2[0]; pp[3] = row3[0]; pp[4] = row4[0]; pp[5] = row5[0];
                        pp[6] = row0[1]; pp[7] = row1[1]; pp[8] = row2[1]; pp[9] = row3[1]; pp[10] = row4[1]; pp[11] = row5[1];
                        pp[12] = row0[2]; pp[13] = row1[2]; pp[14] = row2[2]; pp[15] = row3[2]; pp[16] = row4[2]; pp[17] = row5[2];
                        pp[18] = row0[3]; pp[19] = row1[3]; pp[20] = row2[3]; pp[21] = row3[3]; pp[22] = row4[3]; pp[23] = row5[3];
                        pp += 24;
                        row0 += 4; row1 += 4; row2 += 4; row3 += 4; row4 += 4; row5 += 4;
                    }
                    for (; p < kc; p++)
                    {
                        pp[0] = row0[0]; pp[1] = row1[0]; pp[2] = row2[0]; pp[3] = row3[0]; pp[4] = row4[0]; pp[5] = row5[0];
                        pp += 6;
                        row0++; row1++; row2++; row3++; row4++; row5++;
                    }
                    pos += Mr * kc;
                }
            }
        }
        else
#endif
        {
            // Scalar fallback (transpose path or older TFMs)
            for (; i + Mr <= mc; i += Mr)
            {
                for (int p = 0; p < kc; p++)
                {
                    for (int ii = 0; ii < Mr; ii++)
                    {
                        int row = ic + i + ii;
                        int col = pc + p;
                        packed[pos++] = transA ? a[col * lda + row] : a[row * lda + col];
                    }
                }
            }
        }

        // Remaining rows (less than Mr)
        int remaining = mc - i;
        if (remaining > 0)
        {
            for (int p = 0; p < kc; p++)
            {
                for (int ii = 0; ii < remaining; ii++)
                {
                    int row = ic + i + ii;
                    int col = pc + p;
                    packed[pos++] = transA ? a[col * lda + row] : a[row * lda + col];
                }
                for (int ii = remaining; ii < Mr; ii++)
                {
                    packed[pos++] = 0;
                }
            }
        }
    }

    /// <summary>
    /// Backward-compatible PackA without transpose (used by parallel paths).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackA(ReadOnlySpan<float> a, float[] packed, int lda, int ic, int mc, int pc, int kc)
        => PackA(a, packed, lda, false, ic, mc, pc, kc);

    /// <summary>
    /// Pack op(B)[pc:pc+kc, jc:jc+nc] into column-panel format.
    /// When transB=false: reads B[row, col] = b[row*ldb + col] (row-major).
    /// When transB=true:  reads B^T[row, col] = b[col*ldb + row] (transposed).
    /// Layout: groups of Nr columns, each stored as kc x Nr contiguous block.
    /// Iter 11: non-transpose full-Nr path uses 2x Vector256 loads/stores per k
    /// iteration — reads 16 contiguous floats from a B row and writes them to
    /// the packed buffer as two 256-bit aligned writes. ~8x faster than the
    /// scalar fallback on cached data.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void PackB(ReadOnlySpan<float> b, float[] packed, int ldb, bool transB, int pc, int kc, int jc, int nc)
    {
        int pos = 0;
        int j = 0;

#if NET5_0_OR_GREATER
        // Fast path: non-transpose, full Nr-column panels with SIMD copy.
        // Nr=16 floats per row → 2 Vector256<float> = 64 bytes per iter.
        if (!transB && Avx.IsSupported)
        {
            fixed (float* pBBase = b)
            fixed (float* pPackedBase = packed)
            {
                for (; j + Nr <= nc; j += Nr)
                {
                    float* pPacked = pPackedBase + pos;
                    float* pBCol = pBBase + pc * ldb + (jc + j);
                    for (int p = 0; p < kc; p++)
                    {
                        var v0 = Avx.LoadVector256(pBCol);
                        var v1 = Avx.LoadVector256(pBCol + 8);
                        Avx.Store(pPacked, v0);
                        Avx.Store(pPacked + 8, v1);
                        pBCol += ldb;
                        pPacked += Nr;
                    }
                    pos += kc * Nr;
                }
            }
        }
#endif

        // Remaining full panels (transpose path or older TFMs) — scalar loop.
        for (; j + Nr <= nc; j += Nr)
        {
            for (int p = 0; p < kc; p++)
            {
                for (int jj = 0; jj < Nr; jj++)
                {
                    int row = pc + p;
                    int col = jc + j + jj;
                    packed[pos++] = transB ? b[col * ldb + row] : b[row * ldb + col];
                }
            }
        }

        // Remaining columns (less than Nr)
        int remaining = nc - j;
        if (remaining > 0)
        {
            for (int p = 0; p < kc; p++)
            {
                for (int jj = 0; jj < remaining; jj++)
                {
                    int row = pc + p;
                    int col = jc + j + jj;
                    packed[pos++] = transB ? b[col * ldb + row] : b[row * ldb + col];
                }
                for (int jj = remaining; jj < Nr; jj++)
                {
                    packed[pos++] = 0;
                }
            }
        }
    }

    /// <summary>
    /// Backward-compatible PackB without transpose (used by parallel paths).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackB(ReadOnlySpan<float> b, float[] packed, int ldb, int pc, int kc, int jc, int nc)
        => PackB(b, packed, ldb, false, pc, kc, jc, nc);

    /// <summary>
    /// Macro-kernel: iterate over packed panels with Mr x Nr micro-kernel tiles.
    /// Uses JIT-compiled micro-kernel when available for guaranteed optimal register allocation.
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void MacroKernel(
        float[] packedA,
        float[] packedB,
        Span<float> c,
        int mc, int nc, int kc,
        int ldc, int icOffset, int jcOffset)
    {
        int nrBlocks = (nc + Nr - 1) / Nr;
        int mrBlocks = (mc + Mr - 1) / Mr;

        // Try JIT micro-kernel: bakes ldc as immediate, guarantees 12 YMM accumulators in registers
        CpuJitKernels.GemmMicroKernel? jitKernel =
            CpuJitSelfTest.IsVerified ? CpuJitKernels.GetGemmMicroKernel(kc, ldc) : null;

        // Iter 10 (reverted): tried pinning packedA/B/C once around the whole micro-
        // kernel loop to eliminate per-call fixed overhead. It regressed ~14% at 512².
        // The JIT was already eliding the inner-loop fixed statements, and the outer
        // fixed created a longer-lived GC pin that seemed to hurt. Reverted.
        for (int jr = 0; jr < nrBlocks; jr++)
        {
            int jLocal = jr * Nr;
            int nc_actual = Math.Min(Nr, nc - jLocal);
            int bPanelOffset = jr * kc * Nr;

            for (int ir = 0; ir < mrBlocks; ir++)
            {
                int iLocal = ir * Mr;
                int mc_actual = Math.Min(Mr, mc - iLocal);
                int aPanelOffset = ir * kc * Mr;

                // Iter 19 (oneDNN-style next-A-panel prefetch): before dispatching the
                // current micro-kernel, issue prefetcht2 hints on the NEXT ir's packedA
                // panel. The hardware prefetcher handles *within-panel* sequential access
                // well (iter 16 verified this on Zen 2) but doesn't reliably cross the
                // ir → ir+1 boundary. Prefetching ~4 cache lines (256 B) at the start of
                // the next panel lets the HW prefetcher pick up from there and have the
                // data warm in L1/L2 by the time MicroKernel6x16 first touches it.
                //
                // prefetcht2 specifically (not t0/t1): keeps the hint from evicting the
                // current Mr-panel from L1/L2 and from competing with inner-loop loads
                // for load-port bandwidth. Iter 9's prefetcht0 inside the K loop was
                // reverted in iter 16 precisely because it competed with loads; placing
                // the hints *outside* the K loop and using the weakest level avoids that.
                if (ir + 1 < mrBlocks)
                {
                    int nextAPanelOffset = (ir + 1) * kc * Mr;
                    unsafe
                    {
                        fixed (float* pNextA = &packedA[nextAPanelOffset])
                        {
                            Sse.Prefetch2(pNextA);
                            Sse.Prefetch2(pNextA + 16);
                            Sse.Prefetch2(pNextA + 32);
                            Sse.Prefetch2(pNextA + 48);
                        }
                    }
                }

                if (mc_actual == Mr && nc_actual == Nr)
                {
                    if (jitKernel is not null)
                    {
                        // JIT micro-kernel: pass pointers directly
                        fixed (float* pA = &packedA[aPanelOffset])
                        fixed (float* pB = &packedB[bPanelOffset])
                        fixed (float* pC = c)
                        {
                            int cOffset = (icOffset + iLocal) * ldc + (jcOffset + jLocal);
                            jitKernel(pA, pB, pC + cOffset, kc);
                        }
                    }
                    else
                    {
                        // C# intrinsics micro-kernel fallback
                        MicroKernel6x16(
                            packedA, aPanelOffset,
                            packedB, bPanelOffset,
                            c, ldc,
                            icOffset + iLocal, jcOffset + jLocal,
                            kc);
                    }
                }
                else if (mc_actual > 0 && nc_actual > 0)
                {
                    // Iter 18a + 18b: any partial tile (mc ≤ Mr or nc ≤ Nr) with at
                    // least one active lane. Previously fell through to MicroKernelScalar
                    // (fully scalar K-loop) for any edge case — dominated per-head
                    // attention A·V [256,256]×[256,72] (10.3× slower than MKL; now 2.7×
                    // after iter 18a covered only the nc-edge, and closing further with
                    // this mc-edge extension).
                    //
                    // The masked vector kernel uses the same 12-accumulator FMA path as
                    // MicroKernel6x16. PackA zero-pads rows past mc_actual (lines 772-775
                    // of PackA) and PackB zero-pads cols past nc_actual (lines 830-833 of
                    // PackB), so FMAs on inactive positions contribute nothing to the
                    // accumulators. The store phase masks per-row (mc_actual) and per-col
                    // (nc_actual) so we only write the active output cells.
                    MicroKernelMxNMasked(
                        packedA, aPanelOffset,
                        packedB, bPanelOffset,
                        c, ldc,
                        icOffset + iLocal, jcOffset + jLocal,
                        kc, mc_actual, nc_actual);
                }
            }
        }
    }

    /// <summary>
    /// 6x16 FMA micro-kernel: computes a 6-row x 16-column tile of C.
    /// Uses 12 Vector256 accumulators (6 rows x 2 vectors of 8 floats = 16 columns).
    /// Inner loop over K dimension broadcasts A elements and FMA with B row.
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void MicroKernel6x16(
        float[] packedA, int aOffset,
        float[] packedB, int bOffset,
        Span<float> c, int ldc,
        int cRow, int cCol,
        int kc)
    {
        // 12 accumulators: 6 rows x 2 Vector256 (16 columns)
        var c00 = Vector256<float>.Zero; var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero; var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero; var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero; var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero; var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero; var c51 = Vector256<float>.Zero;

        ref float aRef = ref MemoryMarshal.GetArrayDataReference(packedA);
        ref float bRef = ref MemoryMarshal.GetArrayDataReference(packedB);

        // Iter 16: removed software prefetch entirely. Zen 2's hardware prefetcher
        // already handles sequential access well. Iter 9's explicit Sse.Prefetch0
        // hints consumed load ports (10 loads per iter → 12 with 2 prefetches =
        // 6 cycles load-limited vs 5 without), slightly slowing the critical path.
        // The branch check (if p < prefetchLimit) also hurt loop predictability.
        //
        // Iter 20: 4-way manual K unroll (vs single-step loop). Motivation from
        // OpenBLAS's sgemm_kernel_16x4_haswell.S which uses 8-way K unroll — we
        // take a lighter 4-way to stay within a reasonable basic-block size for
        // RyuJIT while still cutting the loop branch overhead by 4× and giving
        // the scheduler 48 FMAs per loop body to overlap. Same 12 accumulators,
        // same live-register budget, same A-broadcast ping-pong pattern — the
        // only change is 4 K iterations per pass instead of 1.
        int pEnd4 = kc & ~3;  // round down to multiple of 4
        int p = 0;
        for (; p < pEnd4; p += 4)
        {
            int bBase = bOffset + p * Nr;
            int aBase = aOffset + p * Mr;

            // --- K iteration +0 ---
            var b0 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bBase)));
            var b1 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bBase + 8)));
            var a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 0));
            c00 = Fma.MultiplyAdd(a, b0, c00); c01 = Fma.MultiplyAdd(a, b1, c01);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 1));
            c10 = Fma.MultiplyAdd(a, b0, c10); c11 = Fma.MultiplyAdd(a, b1, c11);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 2));
            c20 = Fma.MultiplyAdd(a, b0, c20); c21 = Fma.MultiplyAdd(a, b1, c21);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 3));
            c30 = Fma.MultiplyAdd(a, b0, c30); c31 = Fma.MultiplyAdd(a, b1, c31);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 4));
            c40 = Fma.MultiplyAdd(a, b0, c40); c41 = Fma.MultiplyAdd(a, b1, c41);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 5));
            c50 = Fma.MultiplyAdd(a, b0, c50); c51 = Fma.MultiplyAdd(a, b1, c51);

            // --- K iteration +1 ---
            b0 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bBase + Nr)));
            b1 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bBase + Nr + 8)));
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + Mr + 0));
            c00 = Fma.MultiplyAdd(a, b0, c00); c01 = Fma.MultiplyAdd(a, b1, c01);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + Mr + 1));
            c10 = Fma.MultiplyAdd(a, b0, c10); c11 = Fma.MultiplyAdd(a, b1, c11);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + Mr + 2));
            c20 = Fma.MultiplyAdd(a, b0, c20); c21 = Fma.MultiplyAdd(a, b1, c21);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + Mr + 3));
            c30 = Fma.MultiplyAdd(a, b0, c30); c31 = Fma.MultiplyAdd(a, b1, c31);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + Mr + 4));
            c40 = Fma.MultiplyAdd(a, b0, c40); c41 = Fma.MultiplyAdd(a, b1, c41);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + Mr + 5));
            c50 = Fma.MultiplyAdd(a, b0, c50); c51 = Fma.MultiplyAdd(a, b1, c51);

            // --- K iteration +2 ---
            b0 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bBase + 2 * Nr)));
            b1 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bBase + 2 * Nr + 8)));
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 2 * Mr + 0));
            c00 = Fma.MultiplyAdd(a, b0, c00); c01 = Fma.MultiplyAdd(a, b1, c01);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 2 * Mr + 1));
            c10 = Fma.MultiplyAdd(a, b0, c10); c11 = Fma.MultiplyAdd(a, b1, c11);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 2 * Mr + 2));
            c20 = Fma.MultiplyAdd(a, b0, c20); c21 = Fma.MultiplyAdd(a, b1, c21);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 2 * Mr + 3));
            c30 = Fma.MultiplyAdd(a, b0, c30); c31 = Fma.MultiplyAdd(a, b1, c31);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 2 * Mr + 4));
            c40 = Fma.MultiplyAdd(a, b0, c40); c41 = Fma.MultiplyAdd(a, b1, c41);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 2 * Mr + 5));
            c50 = Fma.MultiplyAdd(a, b0, c50); c51 = Fma.MultiplyAdd(a, b1, c51);

            // --- K iteration +3 ---
            b0 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bBase + 3 * Nr)));
            b1 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bBase + 3 * Nr + 8)));
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 3 * Mr + 0));
            c00 = Fma.MultiplyAdd(a, b0, c00); c01 = Fma.MultiplyAdd(a, b1, c01);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 3 * Mr + 1));
            c10 = Fma.MultiplyAdd(a, b0, c10); c11 = Fma.MultiplyAdd(a, b1, c11);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 3 * Mr + 2));
            c20 = Fma.MultiplyAdd(a, b0, c20); c21 = Fma.MultiplyAdd(a, b1, c21);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 3 * Mr + 3));
            c30 = Fma.MultiplyAdd(a, b0, c30); c31 = Fma.MultiplyAdd(a, b1, c31);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 3 * Mr + 4));
            c40 = Fma.MultiplyAdd(a, b0, c40); c41 = Fma.MultiplyAdd(a, b1, c41);
            a = Vector256.Create(Unsafe.Add(ref aRef, aBase + 3 * Mr + 5));
            c50 = Fma.MultiplyAdd(a, b0, c50); c51 = Fma.MultiplyAdd(a, b1, c51);
        }

        // Scalar K tail (kc % 4 remainder, 0..3 iterations)
        for (; p < kc; p++)
        {
            int bIdx = bOffset + p * Nr;
            var b0 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bIdx)));
            var b1 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bIdx + 8)));
            int aIdx = aOffset + p * Mr;
            var a = Vector256.Create(Unsafe.Add(ref aRef, aIdx));
            c00 = Fma.MultiplyAdd(a, b0, c00); c01 = Fma.MultiplyAdd(a, b1, c01);
            a = Vector256.Create(Unsafe.Add(ref aRef, aIdx + 1));
            c10 = Fma.MultiplyAdd(a, b0, c10); c11 = Fma.MultiplyAdd(a, b1, c11);
            a = Vector256.Create(Unsafe.Add(ref aRef, aIdx + 2));
            c20 = Fma.MultiplyAdd(a, b0, c20); c21 = Fma.MultiplyAdd(a, b1, c21);
            a = Vector256.Create(Unsafe.Add(ref aRef, aIdx + 3));
            c30 = Fma.MultiplyAdd(a, b0, c30); c31 = Fma.MultiplyAdd(a, b1, c31);
            a = Vector256.Create(Unsafe.Add(ref aRef, aIdx + 4));
            c40 = Fma.MultiplyAdd(a, b0, c40); c41 = Fma.MultiplyAdd(a, b1, c41);
            a = Vector256.Create(Unsafe.Add(ref aRef, aIdx + 5));
            c50 = Fma.MultiplyAdd(a, b0, c50); c51 = Fma.MultiplyAdd(a, b1, c51);
        }

        // Store results back to C (accumulate)
        ref float cRef = ref MemoryMarshal.GetReference(c);
        StoreAccumRow(ref cRef, cRow, cCol, ldc, c00, c01);
        StoreAccumRow(ref cRef, cRow + 1, cCol, ldc, c10, c11);
        StoreAccumRow(ref cRef, cRow + 2, cCol, ldc, c20, c21);
        StoreAccumRow(ref cRef, cRow + 3, cCol, ldc, c30, c31);
        StoreAccumRow(ref cRef, cRow + 4, cCol, ldc, c40, c41);
        StoreAccumRow(ref cRef, cRow + 5, cCol, ldc, c50, c51);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreAccumRow(
        ref float cRef, int row, int col, int ldc,
        Vector256<float> v0, Vector256<float> v1)
    {
        int offset = row * ldc + col;
        ref float target = ref Unsafe.Add(ref cRef, offset);

        var existing0 = Unsafe.ReadUnaligned<Vector256<float>>(
            ref Unsafe.As<float, byte>(ref target));
        var existing1 = Unsafe.ReadUnaligned<Vector256<float>>(
            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref target, 8)));

        Unsafe.WriteUnaligned(
            ref Unsafe.As<float, byte>(ref target),
            Avx.Add(existing0, v0));
        Unsafe.WriteUnaligned(
            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref target, 8)),
            Avx.Add(existing1, v1));
    }

    // Iter 18a: precomputed masked-store masks for partial-Nr tiles, indexed by the
    // number of active lanes (0..8). Used to widen the masked 6×N kernel without
    // constructing a mask from scratch per call. MSB=1 in a lane means that lane
    // is active for MaskLoad/MaskStore.
    private static readonly Vector256<int>[] _partialNrMasks = new[]
    {
        Vector256.Create( 0,  0,  0,  0,  0,  0,  0,  0),
        Vector256.Create(-1,  0,  0,  0,  0,  0,  0,  0),
        Vector256.Create(-1, -1,  0,  0,  0,  0,  0,  0),
        Vector256.Create(-1, -1, -1,  0,  0,  0,  0,  0),
        Vector256.Create(-1, -1, -1, -1,  0,  0,  0,  0),
        Vector256.Create(-1, -1, -1, -1, -1,  0,  0,  0),
        Vector256.Create(-1, -1, -1, -1, -1, -1,  0,  0),
        Vector256.Create(-1, -1, -1, -1, -1, -1, -1,  0),
        Vector256.Create(-1, -1, -1, -1, -1, -1, -1, -1),
    };

    /// <summary>
    /// The FP64 counterpart of <see cref="_partialNrMasks"/>, indexed by active lanes (0..4).
    /// </summary>
    /// <remarks>
    /// A <c>Vector256&lt;double&gt;</c> holds four lanes, so the FP64 block kernels -- which walk
    /// columns eight at a time as two of these -- need a four-entry table rather than the eight-entry
    /// one above. MSB=1 in a lane means that lane is active for MaskLoad/MaskStore.
    /// </remarks>
    private static readonly Vector256<long>[] _partialD4Masks = new[]
    {
        Vector256.Create(0L, 0L, 0L, 0L),
        Vector256.Create(-1L, 0L, 0L, 0L),
        Vector256.Create(-1L, -1L, 0L, 0L),
        Vector256.Create(-1L, -1L, -1L, 0L),
        Vector256.Create(-1L, -1L, -1L, -1L),
    };

    /// <summary>
    /// Iter 18a + 18b masked Mr×Nr micro-kernel for any partial tile
    /// (0 &lt; mc_actual &lt;= Mr, 0 &lt; nc_actual &lt;= Nr).
    ///
    /// Shares the 12-accumulator FMA inner loop with <see cref="MicroKernel6x16"/>.
    /// PackA zero-pads rows past mc_actual (SimdGemm.cs:772-775) and PackB zero-
    /// pads cols past nc_actual (SimdGemm.cs:830-833), so FMAs at inactive
    /// positions contribute 0 to the accumulators. The store phase uses per-row
    /// guards (mc_actual) and per-column masked load/store (nc_actual) so we only
    /// touch the active output cells — surrounding data is preserved.
    ///
    /// Iter 18a covered only the mc==Mr, nc&lt;Nr edge. Iter 18b extends to the
    /// mc&lt;Mr cases (all four combinations: mc==Mr/nc&lt;Nr, mc&lt;Mr/nc==Nr,
    /// mc&lt;Mr/nc&lt;Nr). The full-tile case mc==Mr && nc==Nr is still handled by
    /// the fast path above (JIT or plain MicroKernel6x16).
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void MicroKernelMxNMasked(
        float[] packedA, int aOffset,
        float[] packedB, int bOffset,
        Span<float> c, int ldc,
        int cRow, int cCol,
        int kc, int mc_actual, int nc_actual)
    {
        // 12 accumulators — identical to MicroKernel6x16.
        var c00 = Vector256<float>.Zero; var c01 = Vector256<float>.Zero;
        var c10 = Vector256<float>.Zero; var c11 = Vector256<float>.Zero;
        var c20 = Vector256<float>.Zero; var c21 = Vector256<float>.Zero;
        var c30 = Vector256<float>.Zero; var c31 = Vector256<float>.Zero;
        var c40 = Vector256<float>.Zero; var c41 = Vector256<float>.Zero;
        var c50 = Vector256<float>.Zero; var c51 = Vector256<float>.Zero;

        ref float aRef = ref MemoryMarshal.GetArrayDataReference(packedA);
        ref float bRef = ref MemoryMarshal.GetArrayDataReference(packedB);

        for (int p = 0; p < kc; p++)
        {
            int bIdx = bOffset + p * Nr;
            var b0 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bIdx)));
            var b1 = Unsafe.ReadUnaligned<Vector256<float>>(
                ref Unsafe.As<float, byte>(ref Unsafe.Add(ref bRef, bIdx + 8)));

            int aIdx = aOffset + p * Mr;
            var a = Vector256.Create(Unsafe.Add(ref aRef, aIdx));
            c00 = Fma.MultiplyAdd(a, b0, c00); c01 = Fma.MultiplyAdd(a, b1, c01);

            a = Vector256.Create(Unsafe.Add(ref aRef, aIdx + 1));
            c10 = Fma.MultiplyAdd(a, b0, c10); c11 = Fma.MultiplyAdd(a, b1, c11);

            a = Vector256.Create(Unsafe.Add(ref aRef, aIdx + 2));
            c20 = Fma.MultiplyAdd(a, b0, c20); c21 = Fma.MultiplyAdd(a, b1, c21);

            a = Vector256.Create(Unsafe.Add(ref aRef, aIdx + 3));
            c30 = Fma.MultiplyAdd(a, b0, c30); c31 = Fma.MultiplyAdd(a, b1, c31);

            a = Vector256.Create(Unsafe.Add(ref aRef, aIdx + 4));
            c40 = Fma.MultiplyAdd(a, b0, c40); c41 = Fma.MultiplyAdd(a, b1, c41);

            a = Vector256.Create(Unsafe.Add(ref aRef, aIdx + 5));
            c50 = Fma.MultiplyAdd(a, b0, c50); c51 = Fma.MultiplyAdd(a, b1, c51);
        }

        // Build column lane masks from nc_actual.
        //   nc_actual ∈ (0, 8]:  lane 0 is partial (nc_actual lanes), lane 1 skipped.
        //   nc_actual ∈ (8, 16]: lane 0 fully used, lane 1 is partial (nc_actual - 8).
        //   (nc_actual == 16 lands lane1N=8, which is the "all lanes" mask — same
        //    behavior as an unmasked store, which is what we want for the nc==Nr case.)
        int lane0N = nc_actual >= 8 ? 8 : nc_actual;
        int lane1N = nc_actual >= 8 ? nc_actual - 8 : 0;
        Vector256<int> mask0 = _partialNrMasks[lane0N];
        Vector256<int> mask1 = _partialNrMasks[lane1N];

        // Masked accumulate-and-store back to C, row-by-row with mc_actual guard.
        // When mc_actual < Mr, rows past mc_actual are skipped entirely — their
        // accumulators (which are zero, since PackA zero-padded the A rows) would
        // otherwise overwrite valid data in the NEXT Ir block or past end of C.
        fixed (float* pC = c)
        {
            float* row = pC + cRow * ldc + cCol;
            if (mc_actual > 0) StoreMaskedAccumRow(row, mask0, mask1, c00, c01);
            if (mc_actual > 1) StoreMaskedAccumRow(row + ldc, mask0, mask1, c10, c11);
            if (mc_actual > 2) StoreMaskedAccumRow(row + ldc * 2, mask0, mask1, c20, c21);
            if (mc_actual > 3) StoreMaskedAccumRow(row + ldc * 3, mask0, mask1, c30, c31);
            if (mc_actual > 4) StoreMaskedAccumRow(row + ldc * 4, mask0, mask1, c40, c41);
            if (mc_actual > 5) StoreMaskedAccumRow(row + ldc * 5, mask0, mask1, c50, c51);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StoreMaskedAccumRow(
        float* row, Vector256<int> mask0, Vector256<int> mask1,
        Vector256<float> v0, Vector256<float> v1)
    {
        // Masked accumulate: (read-existing, add, write). Avx.MaskLoad/MaskStore for
        // float take a Vector256<float> mask — reinterpret the int mask (MSB in each
        // int lane acts as the selector, bit-identical to the float-mask convention
        // since the int lane bits overlay the float lane bits).
        var m0f = mask0.AsSingle();
        var m1f = mask1.AsSingle();
        var existing0 = Avx.MaskLoad(row, m0f);
        var existing1 = Avx.MaskLoad(row + 8, m1f);
        Avx.MaskStore(row, m0f, Avx.Add(existing0, v0));
        Avx.MaskStore(row + 8, m1f, Avx.Add(existing1, v1));
    }

    /// <summary>
    /// Scalar micro-kernel for edge cases where tile is smaller than Mr x Nr.
    /// </summary>
    [MethodImpl(HotInline)]
    private static void MicroKernelScalar(
        float[] packedA, int aOffset,
        float[] packedB, int bOffset,
        Span<float> c, int ldc,
        int cRow, int cCol,
        int kc, int mr, int nr)
    {
        for (int p = 0; p < kc; p++)
        {
            for (int i = 0; i < mr; i++)
            {
                float aVal = packedA[aOffset + p * Mr + i];
                int cIdx = (cRow + i) * ldc + cCol;
                int bIdx = bOffset + p * Nr;
                for (int j = 0; j < nr; j++)
                {
#if NET5_0_OR_GREATER
                    c[cIdx + j] = MathF.FusedMultiplyAdd(aVal, packedB[bIdx + j], c[cIdx + j]);
#else
                    c[cIdx + j] += aVal * packedB[bIdx + j];
#endif
                }
            }
        }
    }
#endif
}
