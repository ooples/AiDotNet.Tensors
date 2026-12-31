using System;
using System.Runtime.InteropServices;
using System.Threading;
using AiDotNet.Tensors.Helpers;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines.BlasManaged;

/// <summary>
/// BLIS-style managed GEMM kernel. Replaces Avx512Sgemm + SimdGemm as the
/// codebase's primary GEMM path. See docs/superpowers/specs/2026-05-16-blas-managed-design.md.
/// </summary>
public static partial class BlasManaged
{
    /// <summary>
    /// Process-wide default execution mode. Applied when a caller's
    /// <see cref="BlasOptions{T}.Mode"/> equals <see cref="BlasMode.Deterministic"/>
    /// (the field default) — i.e., when the caller didn't explicitly opt in to
    /// <see cref="BlasMode.Fast"/>. Set once at process start by the routing
    /// shim (Sub-issue F, #374); otherwise stays <see cref="BlasMode.Deterministic"/>.
    /// </summary>
    public static BlasMode DefaultMode { get; set; } = BlasMode.Deterministic;

    /// <summary>
    /// Sub-issue C (#371): work threshold (M·N·K) below which <see cref="Gemm{T}"/>
    /// bypasses strategy selection / autotune / microkernel-tile picking and
    /// routes directly to <see cref="StreamingStrategy"/>. Measured on tiny shapes
    /// where dispatcher overhead exceeded actual compute by 100×+.
    /// </summary>
    internal const long TinyShapeWorkThreshold = 100_000;

    /// <summary>
    /// #403 Phase D: minimum M·N·K work for the Sub-S machine-code microkernel
    /// fast path to be worth taking. The machine kernel has higher fixed per-call
    /// overhead than the managed strategies (JIT-cache lookup + M-stripe parallel
    /// partition + unpacked-B streamed over K), so below this it loses to managed
    /// PackBoth/Streaming. Measured at the DCGAN conv-forward shape
    /// (M=64,N=49,K=1024 → 3.2M work): machine-code ~218-316µs vs managed ~60µs
    /// (~4-5× slower); machine-code becomes competitive by ~16M work. The
    /// conv-forward GEMM is the only NN (non-transposed) conv shape that reaches
    /// this gate — the backward GEMMs are transposed and route to Streaming. Set
    /// conservatively above the conv-forward shape but well below where the
    /// machine kernel's throughput dominates (large square GEMMs run 100+ GF/s
    /// here and stay on the fast path).
    /// </summary>
    internal const long MachineKernelMinWork = 4_000_000;
    private const int DenseTransAMinDimension = 512;


    // #653 machine-code GEBP investigation: force the machine-code kernel ON even for shapes the
    // PrefersStrategyOverMachineKernel gate would route to the managed strategy, so the two paths
    // can be A/B-benchmarked on the SAME shape without trusting stale routing comments. Diagnostic
    // only (default off); does NOT change production routing.
    private static bool s_forceMachineKernel => BlasGemmOptions.ForceMachineKernel;

    // GotoBLAS FP32 parallel path (the rewrite) is the default for large float GEMM (see the hook in
    // Gemm{T}). Tests that must exercise the UNDERLYING strategy paths (N-axis vs M-axis parity, the
    // machine-kernel dispatch, etc.) set this to true to disable the GotoGemm interception, mirroring
    // PackBothStrategy.s_disableNAxis. Production leaves it false. Opt-out env: AIDOTNET_DISABLE_GOTO=1.
    internal static bool s_disableGotoGemm
    {
        get => !BlasGemmOptions.GotoGemm;
        set => BlasGemmOptions.GotoGemmOption.SetOrClear(!value);
    }

    // AIDOTNET_GEMM_DETERMINISTIC_GOTO=0 keeps deterministic DisableAutotune calls off GotoGemm (the previous routing).
    internal static bool s_disableDeterministicGoto
    {
        get => !BlasGemmOptions.DeterministicGotoGemm;
        set => BlasGemmOptions.DeterministicGotoGemmOption.SetOrClear(!value);
    }

    // Deterministic DisableAutotune products run on GotoGemm on this thread (test observable).
    [ThreadStatic] internal static int t_deterministicGotoRuns;

    // OPT-IN bf16-B GEMM (AIDOTNET_GEMM_BF16=1, default OFF). Stores the streamed B operand as bf16
    // (half the bytes → ~2× bandwidth headroom), A stays fp32, fp32 accumulate. PRECISION-CHANGING
    // (~3 significant digits; rel-err ~3e-3) so it is NEVER default — only large bandwidth-bound shapes
    // benefit (measured: sq2048 1.13×, sq4096 1.19×, BEATS MKL 147% on sq4096; HURTS the compute-bound
    // sq1024 0.80×). Gated to the GotoGemm regime + GotoGemmFp32.ShouldUseBf16 (large work). For users
    // who accept bf16 precision (common in diffusion inference) and want the bandwidth win on big GEMMs.
    internal static bool s_gemmBf16 => BlasGemmOptions.GemmBf16;

    // #653: extend the PackBoth parallelism-floor + wide-N blocking optimizations to the
    // DisableAutotune shim path the forward GEMM uses (CpuEngine.BatchMatMul -> 6-arg
    // SimdGemm.Sgemm -> Gemm{DisableAutotune}). Those optimizations were gated on
    // strategy == ForcePackBoth, so the forward FFN/QKV matmuls skipped them and capped
    // M-axis parallelism (512x1024x4096 -> mc=60/nc=512 -> numMB=9, ~9 of 16 cores).
    // With this on, the same shape gets nc widened to N + mc shrunk -> numMB=15, 4.9x -> 8.0x
    // at 16 cores (measured). DEFAULT ON (opt-out AIDOTNET_GEMM_FORWARD_PACKBOTH=0): a
    // min-of-many A/B across 10 shapes on a 32-core Zen2 box (squares 768/1152/2048, FFN-up
    // [512,1024,4096] 16.0->9.05ms, FFN-down [512,4096,1024] 16.1->8.2ms, QKV, batched
    // [2048,1024,4096], and the LM-head [512,768,50304]) shows it FASTER or NEUTRAL on every
    // shape and never a regression — the huge-N LM head is correctly neutral because nc can't
    // widen to N (numNB>1), so the wide-N path self-limits and falls back. The prior "too
    // noisy to validate" concern was measuring the off-path SgemmTiled SmallM lever (which the
    // forward never reaches); the PackBoth path here measures cleanly on min-of-many. Only
    // affects the DisableAutotune path; direct ForcePackBoth callers already had these.
    private static bool s_forwardPackBothBlocking => BlasGemmOptions.ForwardPackBothBlocking;

    // #653 wave-quantization mc guard: when the M-axis path's block count lands JUST above the
    // physical-core count (e.g. numMB=18 on 16 cores → 1 full wave + a 2-block straggler wave that
    // idles 14 cores), shrink mc so the work splits into ~2 even waves. Catches the catastrophic
    // numMB ∈ (cores, cores+cores/4] case WITHOUT touching well-quantized shapes (e.g. numMB=26).
    // Measured: 1024³ FP32 493→~600 GF/s (scaling 7.0×→~8.6×). Opt-in for A/B; default-off.
    private static bool s_waveMc => BlasGemmOptions.WaveQuantizedMc;

    // #653 cache-blocking sweep hook: env overrides for the PackBoth Mc/Nc/Kc so the
    // cache-residency-optimal blocking can be found empirically (the MKL/BLIS tuning art).
    // 0 = unset (use the computed value). Only applied on the effective-PackBoth path.
    private static int s_envMc => BlasGemmOptions.GemmMc is int mc and > 0 ? mc : 0;
    private static int s_envNc => BlasGemmOptions.GemmNc is int nc and > 0 ? nc : 0;
    private static int s_envKc => BlasGemmOptions.GemmKc is int kc and > 0 ? kc : 0;

    /// <summary>
    /// #368 thin-M fast path bounds. The no-pack direct 6×16 parallel kernel
    /// (<see cref="Simd.SimdGemm.SgemmDirectParallelMInto"/>) beats both the
    /// machine-code path and native OpenBLAS for thin/moderate-M, N-aligned GEMMs
    /// (measured on a 32-thread AVX2 box, K=784, N=512: M128 464 vs OpenBLAS 335,
    /// M512 745 vs 523 GF/s; the general dispatch otherwise routes these to the
    /// #409 machine-code path at ~55 GF/s). It loses past these bounds, where the
    /// B re-stream cost dominates and the packed paths win (M2048 613 vs 692,
    /// N1024 510 vs 629). Bounds are deliberately conservative — only the proven
    /// winning box — to keep every other shape on its tuned path.
    /// </summary>
    private const int ThinMDirectMinM = 64;     // enough Mr=6 blocks to parallelize
    private const int ThinMDirectMaxM = 1024;   // above this the packed path wins
    private const int ThinMDirectMaxN = 512;    // above this B re-stream dominates
    private const int ThinMDirectTransBMaxN = 1024; // NT kernel: Bᵀ rows read once per row chunk
    private const int ThinMDirectMaxK = 1024;   // tested winning range
    private const int ThinMDirectPackedMinK = 512; // past this the no-transpose thin-M GEMM runs packed (TryThinMDirect)...
    private const int ThinMDirectPackedMinM = 128; // ...from this many rows
    // Tiny GEMMs (e.g. 72×72×48 ≈ 0.25M) gain nothing from the parallel direct kernel
    // and should stay on the strategy/autotune path (which learns + caches a winner for
    // repeated small shapes). The validated wins are at the MLP-layer scale (L1 ≈ 8.4M,
    // L0 ≈ 51M), so a 1M floor excludes only negligible shapes.
    private const long ThinMDirectMinWork = 1L << 20; // 1,048,576

    /// <summary>
    /// Whether a deep-K thin-M GEMM takes the packed GotoBLAS route below. Its machine-code microkernel is 256-bit
    /// (ymm), measured as the winner on AVX2 hosts; where the 512-bit direct tile runs (packed, k-blocked B strips)
    /// and serves the shape, that tile takes the product instead. AIDOTNET_THINM_GOTO_512=1 keeps the packed route.
    /// </summary>
    internal static bool ThinMDeepKTakesGoto(int m, int k) =>
#if NET9_0_OR_GREATER
        !Simd.SimdGemm.UseVector512Direct || s_thinMGotoOn512 || !Simd.SimdGemm.UseDirectParallel2D
        || m > Simd.SimdGemm.DirectParallel2DMaxM || k > Simd.SimdGemm.DirectParallel2DMaxK;
#else
        true;
#endif

    internal static bool s_thinMGotoOn512
    {
        get => BlasGemmOptions.ThinMGotoOn512Option.Value;
        set => BlasGemmOptions.ThinMGotoOn512Option.SetOrClear(value);
    }

    /// <summary>GEMMs on this thread that the thin-M route handed to PackBoth via <see cref="ThinMTransAYieldsToPackBoth"/>; a test probe.</summary>
    [ThreadStatic] internal static int t_thinMTransAYieldRuns;

    /// <summary>
    /// Whether an FP32 Aᵀ·B (a linear layer's weight gradient Xᵀ·dY) inside the thin-M box runs on PackBoth rather than the
    /// strided-A thin-M kernel. Only where that kernel runs its 256-bit tile: on AVX2 the unpacked kernel re-reads the
    /// strided A panel and the [k, 16] B column strip for every six-row block, while PackBoth reads both packed. Measured
    /// (ms, thin-M vs PackBoth, 2 threads): EPYC 7763 784x512x128 1.04-1.25 vs 0.64, 512x256x128 0.24-0.25 vs 0.22-0.23,
    /// 1024x256x512 2.9 vs 1.7, 512x128x1024 1.26-1.33 vs 0.93-0.95; Threadripper 3990X 0.83 vs 0.69, 0.27 vs 0.27,
    /// 2.8 vs 2.0, 0.90 vs 0.81. The thin-M kernel keeps the rest: fewer rows or columns (128x512x256 0.29 vs 0.39,
    /// 784x128x64 0.07 vs 0.11 on the 7763), a 64-row reduction (512x512x64 0.18 vs 0.30 on the 3990X), and k up to 128
    /// past two threads, where it scales across real cores and PackBoth does not (784x512x128 on four 3990X cores 0.28
    /// vs 0.46). On 512-bit hosts its packed-strip tile beats PackBoth on every shape (EPYC 9V74 784x512x128 0.54-0.64
    /// vs 0.69).
    /// </summary>
    internal static bool ThinMTransAYieldsToPackBoth(int m, int n, int k)
    {
#if NET9_0_OR_GREATER
        if (Simd.SimdGemm.UseVector512Direct) return false;
#endif
        if (m < 512 || k < 128) return false;
        return k >= 512 || (n >= 256 && CpuParallelSettings.MaxDegreeOfParallelism <= 2);
    }

#if NET5_0_OR_GREATER
    /// <summary>
    /// #368 thin-M fast path (see the call site in <see cref="Gemm{T}"/>). Routes the
    /// measured winning regime to the no-pack direct-parallel kernel
    /// (<see cref="Simd.SimdGemm.SgemmDirectParallelMInto"/> /
    /// <see cref="Simd.SimdGemm.DgemmDirectParallelMInto"/>) and returns true; returns
    /// false to fall through to the tuned strategy paths. Transposed operands are
    /// transposed into pooled scratch (cheap relative to the GEMM at thin-M, and far
    /// faster than the ~57 GF/s the packed/strategy path gives transposed thin-M); a
    /// fused bias/activation epilogue is applied after the GEMM. The kernels write
    /// disjoint output rows in fixed K order, so the result is deterministic across
    /// thread counts.
    /// </summary>
    private static bool TryThinMDirect<T>(
        ReadOnlySpan<T> a, int lda, bool transA,
        ReadOnlySpan<T> b, int ldb, bool transB,
        Span<T> c, int ldc, int m, int n, int k,
        in BlasOptions<T> options, bool betaZero, out bool yieldedToPackBoth) where T : unmanaged
    {
        yieldedToPackBoth = false;
        if (!(typeof(T) == typeof(float) || typeof(T) == typeof(double))) return false;
        if (!System.Runtime.Intrinsics.X86.Fma.IsSupported) return false;
        if (options.PackingMode != PackingMode.Auto && options.PackingMode != PackingMode.DisableAutotune) return false;
        if (options.PackedA is not null || options.PackedB is not null) return false;
        // both-transposed is rare and would need strided A *and* strided B (no
        // contiguous vector dimension) — left on the strategy.
        if (ldc != n || !ThinMDirectServesShape(m, n, k, transA, transB)) return false;
        // Each operand must be contiguous in its stored (possibly transposed) layout:
        // !transA → A is [m,k] (lda=k); transA → Aᵀ is [k,m] (lda=m). Likewise B.
        if (lda != (transA ? m : k)) return false;
        if (ldb != (transB ? k : n)) return false;

        bool isFloat = typeof(T) == typeof(float);
        if (transA && isFloat && ThinMTransAYieldsToPackBoth(m, n, k))
        {
            yieldedToPackBoth = true;
            return false;
        }
        if (transA)
        {
            // Aᵀ·B via the strided-A kernel (no transpose materialised).
            if (isFloat)
                Simd.SimdGemm.SgemmDirectParallelMIntoTransA(
                    MemoryMarshal.Cast<T, float>(a), MemoryMarshal.Cast<T, float>(b),
                    MemoryMarshal.Cast<T, float>(c), m, k, n);
            else
                Simd.SimdGemm.DgemmDirectParallelMIntoTransA(
                    MemoryMarshal.Cast<T, double>(a), MemoryMarshal.Cast<T, double>(b),
                    MemoryMarshal.Cast<T, double>(c), m, k, n);
        }
        else if (transB)
        {
            // A·Bᵀ via the NT dot-product kernel (Bstored rows are contiguous).
            if (isFloat)
                Simd.SimdGemm.SgemmDirectParallelMIntoTransB(
                    MemoryMarshal.Cast<T, float>(a), MemoryMarshal.Cast<T, float>(b),
                    MemoryMarshal.Cast<T, float>(c), m, k, n);
            else
                Simd.SimdGemm.DgemmDirectParallelMIntoTransB(
                    MemoryMarshal.Cast<T, double>(a), MemoryMarshal.Cast<T, double>(b),
                    MemoryMarshal.Cast<T, double>(c), m, k, n);
        }
        else if (isFloat && k > ThinMDirectPackedMinK && m >= ThinMDirectPackedMinM && (n & 15) == 0
            && ThinMDeepKTakesGoto(m, k)
            && (long)m * n * k >= GotoGemmFp32.ParallelMinWork && GotoGemmFp32.IsAvailable)
        {
            // Deep K: the packed GotoBLAS kernel (machine-code microkernel on L2-resident panels) beats the unpacked
            // direct kernel, which streams B at row stride for every 6-row block. The parity MLP's first layer
            // [128,784]x[784,512] on a Ryzen 7 4800H: 0.52-0.57 against 0.67-0.71 ms on 2 threads, 0.29 against 0.33 on
            // 8, even on 16; with B evicted first (a training step's weights) 0.76 against 0.93 on 2, level on 8, 0.66
            // against 0.80 on 16. At K = 512, or 64 rows with B evicted, the direct kernel still wins on 8-16 threads, so
            // it keeps those. With n a multiple of
            // 16 no column falls in GotoGemm's scalar N-tail, so every element is the same FMA chain (K blocked by kc)
            // however its thread-count-dependent tile width splits the columns: the result is the same at every count.
            var (gmc, gnc, gkc) = GotoGemmFp32.ChooseParallelBlocks(m, n);
            unsafe
            {
                fixed (float* pa = MemoryMarshal.Cast<T, float>(a))
                fixed (float* pb = MemoryMarshal.Cast<T, float>(b))
                fixed (float* pc = MemoryMarshal.Cast<T, float>(c))
                    GotoGemmFp32.RunParallel(pa, lda, pb, ldb, pc, ldc, m, n, k, gmc, gnc, gkc);
            }
        }
        else if (isFloat && Simd.SimdGemm.UseDirectParallel2D
            && m <= Simd.SimdGemm.DirectParallel2DMaxM && k <= Simd.SimdGemm.DirectParallel2DMaxK
            && Simd.SimdGemm.TrySgemmDirectParallel2D(MemoryMarshal.Cast<T, float>(a), lda, MemoryMarshal.Cast<T, float>(b), ldb,
                MemoryMarshal.Cast<T, float>(c), m, k, n, allowParallel: true))
        {
            // A batch-sized M splits the OUTPUT COLUMNS first: each worker reads its own slab of B once. The row split
            // below has every worker stream all of B, which held while B was cache-resident but not in a training step,
            // where the optimizer has just rewritten the weights and evicted them: [64,784]x[784,512] with the cache
            // evicted ran 674-1160 us that way against 284-336 us here (Ryzen 4800H), and no slower with it hot.
        }
        else if (isFloat)
        {
            // FP64 no-trans and both trans variants already OVERWRITE every C element
            // (zero-init accumulators + store + scalar-tail writes), so they never needed a
            // pre-clear. Only the FP32 no-trans path carries a redundant internal c.Clear();
            // under beta=0 use the write-first sibling that skips it (bit-identical — the
            // store-only kernels overwrite the whole tile).
            if (betaZero)
                Simd.SimdGemm.SgemmDirectParallelMOverwrite(
                    MemoryMarshal.Cast<T, float>(a), MemoryMarshal.Cast<T, float>(b),
                    MemoryMarshal.Cast<T, float>(c), m, k, n);
            else
                Simd.SimdGemm.SgemmDirectParallelMInto(
                    MemoryMarshal.Cast<T, float>(a), MemoryMarshal.Cast<T, float>(b),
                    MemoryMarshal.Cast<T, float>(c), m, k, n);
        }
        else
            Simd.SimdGemm.DgemmDirectParallelMInto(
                MemoryMarshal.Cast<T, double>(a), MemoryMarshal.Cast<T, double>(b),
                MemoryMarshal.Cast<T, double>(c), m, k, n);

        // Fused bias/activation epilogue applied after the GEMM (a cheap elementwise
        // pass) — lets thin-M FusedLinear hit the fast kernel instead of the strategy.
        var epi = options.Epilogue;
        EpilogueChain.Apply<T>(c, ldc, m, n, in epi);
        return true;
    }
#endif

    /// <summary>
    /// Whether the JIT small-GEMM generator should stand aside for the thin-M direct-parallel kernel: a dense no-trans
    /// GEMM inside that kernel's box, with more than one thread to run it on. The generator runs on one thread, so a
    /// batch-64 linear layer's [64,512]x[512,128] took 90 us there against 42 us on the parallel kernel (3950X).
    /// </summary>
    private static bool ThinMDirectTakesDenseShape(int m, int n, int k, int lda, int ldb, int ldc) =>
        CpuParallelSettings.MaxDegreeOfParallelism > 1
        && lda == k && ldb == n && ldc == n
        && ThinMDirectServesShape(m, n, k, transA: false, transB: false);

    /// <summary>
    /// Whether <see cref="Gemm{T}"/> runs a dense, unpacked GEMM of this shape (row-major, ldc = n) through the thin-M
    /// direct-parallel kernel. Other kernels consult it to stand aside where that kernel wins.
    /// </summary>
    internal static bool ThinMDirectServesShape(int m, int n, int k, bool transA, bool transB)
    {
#if NET5_0_OR_GREATER
        if (!System.Runtime.Intrinsics.X86.Fma.IsSupported) return false;
        // both-transposed is rare and would need strided A *and* strided B (no
        // contiguous vector dimension) — left on the strategy.
        if (transA && transB) return false;
        if ((n & 7) != 0) return false;
        // B transposed runs the NT dot-product kernel, which reads Bᵀ rows contiguously and does not re-stream a
        // [k, n] B per row chunk, so its N ceiling is wider: a linear layer's input gradient dY·W at 784 outputs
        // fell to the streaming strategy at 2.2x the time (128x512x784: 0.38 ms vs 0.17 here).
        int maxN = transB && !transA ? ThinMDirectTransBMaxN : ThinMDirectMaxN;
        if (m < ThinMDirectMinM || m > ThinMDirectMaxM || n > maxN || k > ThinMDirectMaxK) return false;
        return (long)m * n * k >= ThinMDirectMinWork; // tiny GEMMs stay on the strategy/autotune path
#else
        return false;
#endif
    }

    // #475 Phase 1: route small FP32 GEMMs to the libxsmm-style JIT generator, which exceeds OpenBLAS
    // 1.5-6x for n<=128 (measured --ab-jit). Gate to the win region (large-N unpacked streaming loses
    // to OpenBLAS's blocking — Phase 1 extension adds K-blocking). A/B toggle; default on.
    internal static bool s_useJitGemm = true;
    private const int JitMaxN = 128, JitMaxM = 256, JitMaxK = 1024;

    // #375: the earlier opt-in Gemm-level autotune (EnableAutotuneV2 + AutotuneCacheV2 +
    // a synchronous warmup sweep) was superseded by the hybrid hardware-aware strategy
    // selection — a per-fingerprint, disk-persistent, non-blocking learned cache wired into
    // Dispatcher.SelectStrategy (see StrategyDefaultTable + BlasManagedAutotune.TryLookupStrategy
    // + BackgroundAutotuner). The hybrid does the same job strictly better (persistent,
    // default-on, no first-call sweep cost), so the redundant V2 path was removed.

    /// <summary>
    /// Computes C = op(A) · op(B), where op(X) is X or X^T.
    ///
    /// <para>
    /// The strategy (packing mode) is selected by <see cref="Dispatcher.SelectStrategy{T}"/>
    /// based on the user's <see cref="BlasOptions{T}.PackingMode"/> override or, when it is
    /// <see cref="PackingMode.Auto"/>, a static heuristic on K and M·N work size:
    /// </para>
    ///
    /// <list type="bullet">
    ///   <item>K &lt; 32 or M·N &lt; 1024 → <see cref="StreamingStrategy"/> (no pack overhead).</item>
    ///   <item>K &lt; 128 → <see cref="PackAOnlyStrategy"/> (pack A; B reuse too low to justify packing).</item>
    ///   <item>Otherwise → <see cref="PackBothStrategy"/> (pack A and B for maximum cache locality).</item>
    /// </list>
    ///
    /// <para>
    /// <c>C</c> is always zeroed on entry so the result is C := op(A)·op(B),
    /// not C += op(A)·op(B). A future beta=1 option may skip this zero.
    /// </para>
    ///
    /// <para>
    /// <see cref="PackingMode.DisableAutotune"/> falls through to the default Auto heuristic
    /// in this phase; the autotune cache is added in Phase H.
    /// </para>
    ///
    /// <para>
    /// An early return is taken when any of M, N, or K is zero; caller-supplied C is preserved.
    /// </para>
    ///
    /// <para>
    /// Optional epilogue (bias, activation, skip, dropout, output scale) and other advanced
    /// settings are specified via <paramref name="options"/>.
    /// Defaults when omitted: no epilogue, single-threaded, no autotune key.
    /// </para>
    /// </summary>
    // Shapes where the cache-blocking packed strategy (Dispatcher → PackBoth) beats the
    // #409 machine-code microkernel in PRODUCTION (deterministic) mode, so the Sub-S
    // interception below should DEFER to the strategy path instead. Measured by
    // ManagedVsNativeGemmAudit (perf/managed-blas-vs-native-audit) on a 32-core Ryzen:
    //   • thin-N (n < 128, k ≥ 128): the 6×Nr microkernel can't fill its Nr-wide tile when
    //     n is tiny → idle SIMD lanes. Packed wins ~3.6× for BOTH dtypes (4096×512×16:
    //     float 22→80, double 14→50 GF/s).
    //   • very large work (≥ 4e9): aggressive cache blocking pays for both dtypes
    //     (2048³: float 290→462, double 285→319). 1024³ (1.07e9) stays on the microkernel
    //     (153>81), so the cutoff is above it.
    //   • FP32-only wide-N / wide-K skew (FFN): packed wins big (512×512×2048 106→174;
    //     512×2048×512 101→177). FP64 is EXCLUDED — its microkernel BEATS packed on FFN
    //     (512×512×2048 double: 187 microkernel vs 80 packed), so FP64 falls through to the
    //     microkernel for these shapes.
    // The microkernel still wins (and is kept) for small/medium near-square shapes
    // (512³, 256×784×128, 128×64×256), where its low per-call overhead dominates.
    /// <summary>
    /// #475 tiny-K routing. When true (default), FP32 GEMMs with a small contraction
    /// dimension (K ≤ 128) but large M·N — the 1×1-conv / im2col shapes that dominate
    /// diffusion (e.g. 13824×1536×64) — are routed to the machine-code kernel instead of
    /// the cache-blocking packed strategy, whose A/B packing cost does not amortize over a
    /// tiny K. Measured on Kandinsky train (A/B in one process, MaxDOP=4): the 13824×1536×64
    /// shape went from 1.23s @ ~31 GF/s on the packed path to fast enough to drop off the
    /// top-8 (machine kernel ~5×), cutting total GEMM time 18.4s → 16.4s/iter. Settable for
    /// A/B regression testing.
    /// </summary>
    public static bool TinyKPreferMachineKernel = true;

    private static bool PrefersStrategyOverMachineKernel(int m, int n, int k, bool isFloat)
    {
        long work = (long)m * n * k;
        // #475: tiny-K, large-M·N FP32 (1×1-conv / im2col) — let the machine kernel take it.
        // Checked before the work>=250M cutoff that would otherwise force the packed path.
        if (isFloat && TinyKPreferMachineKernel && k <= 128 && (long)m * n >= 1_000_000L)
            return false;
        // #475 DEAD END (min-of-N isolated, do NOT re-add): routing mid-large FP32 (≥250M) to
        // the machine kernel is 19-77% SLOWER than PackBoth on the diffusion FFN shapes
        // (384×4096×3456: PackBoth 221 vs MK 125 GF/s). PackBoth's cache-blocking beats the
        // un-blocked machine microkernel at large K; the machine kernel only wins at tiny-K
        // (above) and small squares (1024³ +13%). PackBoth already runs ~230-280 GF/s here
        // (near MKL) — so "avoid RyuJIT to beat MKL" does not hold for these shapes.
        if (n < 128 && k >= 128) return true;                 // thin-N (both dtypes)
        if (!isFloat)
            // FP64 microkernel is competitive on FFN and mid squares (1024³ double 211 > packed
            // 172); packed only pays at very large work (2048³: 316 -> 323). So FP64 defers only
            // for thin-N (above) and the very-large tail.
            return work >= 4_000_000_000L;
        // FP32: the cache-blocking packed strategy wins on all mid-large work — squares from
        // ~640³ (microkernel 110 -> packed ~192 GF/s; 1024³ 178 -> 315; stable across runs) and
        // FFN (106 -> 174) — and on wide-N/wide-K skew. The microkernel only leads on SMALL
        // near-square shapes (512³ 552, 256×784×128 674), where packing overhead would crater
        // the packed path (512³ packed is only 45 GF/s). The cutoff sits just below 640³
        // (2.6e8) and safely above 512³ (1.3e8) — conservative because mis-routing a small shape
        // to the packed path is a ~12× loss, while mis-keeping a mid shape on the microkernel is mild.
        if (work >= 250_000_000L) return true;                // FP32 mid-large (squares ≥ ~640³, FFN)
        if (n >= 1024 && n > 2L * m) return true;             // FP32 wide-N skew below the cutoff
        if (k >= 1024 && k > 2L * m) return true;             // FP32 wide-K skew below the cutoff
        return false;
    }

    // Validate that <paramref name="span"/> backs a [rows × cols] row-major tile with the given
    // leading dimension (ld) — i.e. the last element the JIT kernel touches,
    // (rows-1)*ld + cols, is in bounds. Used to gate the unsafe JIT GEMM path: if any operand fails
    // this check we fall back to the bounds-checked managed path instead of issuing raw native
    // loads/stores past the end of a span (invalid lda/ldb/ldc or a caller-truncated buffer).
    private static bool HasRowMajorTile<T>(ReadOnlySpan<T> span, int rows, int cols, int ld)
    {
        if (rows <= 0 || cols <= 0) return true;
        if (ld < cols) return false;
        long required = (long)(rows - 1) * ld + cols;
        return required <= span.Length;
    }

    /// <summary>
    /// Zero the logical [m, n] output tile of C (respecting the leading dimension), NOT the
    /// whole backing span. With an ldc-padded or offset-based caller the span extends past the
    /// tile, and a blanket <c>c.Clear()</c> would clobber data the caller owns outside it.
    /// Used both for the default (beta=1) pre-zero and as the localized beta=0 fallback for any
    /// strategy path that read-modify-writes C rather than overwriting it.
    /// </summary>
    [MethodImpl(Hot)]
    private static void ClearOutputTile<T>(Span<T> c, int ldc, int m, int n) where T : unmanaged
    {
        if (ldc == n)
        {
            // Contiguous rows — the tile is a single [0, m*n) run.
            c.Slice(0, m * n).Clear();
        }
        else
        {
            for (int row = 0; row < m; row++)
                c.Slice(row * ldc, n).Clear();
        }
    }

    // ClearOutputTile split across the pool by row bands once C is large enough for the dispatch to pay (1 MB).
    private static unsafe void ClearOutputTileParallel<T>(Span<T> c, int ldc, int m, int n) where T : unmanaged
    {
        int bands = Math.Min(m, Math.Max(1, CpuParallelSettings.MaxDegreeOfParallelism));
        if ((long)m * n * sizeof(T) < (1 << 20) || bands < 2)
        {
            ClearOutputTile(c, ldc, m, n);
            return;
        }
        fixed (T* p = c)
        {
            nint addr = (nint)p;
            int mL = m, nL = n, ldcL = ldc;
            CpuParallelSettings.ParallelForOrSerial(0, bands, (long)m * n, band =>
            {
                int r0 = (int)((long)band * mL / bands), r1 = (int)((long)(band + 1) * mL / bands);
                T* basePtr = (T*)addr;
                if (ldcL == nL)
                    new Span<T>(basePtr + (long)r0 * nL, (r1 - r0) * nL).Clear();
                else
                    for (int row = r0; row < r1; row++)
                        new Span<T>(basePtr + (long)row * ldcL, nL).Clear();
            }, deterministicSafe: true);
        }
    }

    // Diagnostic timing wrapper (#475 shape audit). When GemmShapeHistogram.Enabled it times
    // only the TOP-LEVEL Gemm call (a ThreadStatic guard skips internal re-dispatches so a
    // shape is attributed once, to the outer call). Disabled → a single bool read + straight
    // tail-call into GemmCore, no Stopwatch, no measurable overhead.
    [ThreadStatic] private static bool s_gemmTiming;

    public static void Gemm<T>(
        ReadOnlySpan<T> a, int lda, bool transA,
        ReadOnlySpan<T> b, int ldb, bool transB,
        Span<T> c, int ldc,
        int m, int n, int k,
        in BlasOptions<T> options = default) where T : unmanaged
    {
        if (!GemmShapeHistogram.IsRecording || s_gemmTiming)
        {
            GemmCore(a, lda, transA, b, ldb, transB, c, ldc, m, n, k, in options);
            return;
        }
        s_gemmTiming = true;
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
        try
        {
            GemmCore(a, lda, transA, b, ldb, transB, c, ldc, m, n, k, in options);
        }
        finally
        {
            long elapsed = System.Diagnostics.Stopwatch.GetTimestamp() - start;
            s_gemmTiming = false;
            if (m > 0 && n > 0 && k > 0)
                GemmShapeHistogram.Record(m, n, k, transA, transB, typeof(T) == typeof(float), elapsed);
        }
    }

    // A^T with many rows and a short K: SimdGemm transposes A along its longer axis and runs the direct kernel, which
    // beats packing here (CNN dW 3136x64x128: 0.35 -> 0.26 ms).
    private const int TallTransAMinM = 1024;
    private const int TallTransAMaxK = 128;
    private const int TallTransAMinN = 16;

    /// <summary>
    /// Two float shape classes where <see cref="Simd.SimdGemm"/> beats this dispatcher by 4-5x, measured head to head
    /// (min of 150): a small output with a long K, which SimdGemm splits over K (a [64,3136]x[3136,128] dense layer:
    /// 0.08 ms against 0.30), and a tall A^T with a small K, which SimdGemm transposes once and runs untransposed (its
    /// weight gradient, 3136x64x128 with A^T: 0.25 ms against 1.25). Every other measured shape is faster here, so
    /// only these route out, and only for plain products: no pre-packed operand, no epilogue, a dense output.
    /// Both SimdGemm routes sum in a fixed order that does not follow the thread budget.
    /// </summary>
    internal static bool TryRouteToSimdGemm<T>(
        ReadOnlySpan<T> a, int lda, bool transA, ReadOnlySpan<T> b, int ldb, bool transB,
        Span<T> c, int ldc, int m, int n, int k, in BlasOptions<T> options) where T : unmanaged
    {
        // Like the JIT shortcut, this route answers only an Auto request: a caller that names a packing mode, thread count
        // or blocking gets that plan. It used to take explicit ForcePackBoth / NumThreads=-1 calls to SimdGemm's parallel
        // split-K kernel whenever ldc == n, so the same product summed K in a different order depending on whether the call
        // covered the full width (the implicit and full-matrix conv routes disagreed in the last bits at M=128, K=2304).
        if (options.PackingMode != PackingMode.Auto || options.NumThreads != 0
            || options.Mc != 0 || options.Nc != 0 || options.Kc != 0)
            return false;
        if (ldc != n || options.PackedA is not null || options.PackedB is not null
            || !options.Epilogue.BiasN.IsEmpty || options.Epilogue.Activation != FusedActivationType.None
            || !options.Epilogue.SkipMxN.IsEmpty || options.Epilogue.DropoutMask != 0)
            return false;
        bool splitK = Simd.SimdGemm.QualifiesForSplitK(transA, transB, m, k, n);
        bool tallTransA = transA && !transB && m >= TallTransAMinM && k <= TallTransAMaxK && n >= TallTransAMinN;
        if (!splitK && !tallTransA) return false;
        var af = MemoryMarshal.Cast<T, float>(a);
        var bf = MemoryMarshal.Cast<T, float>(b);
        var cf = MemoryMarshal.Cast<T, float>(c).Slice(0, m * n);
        // BlasManaged overwrites C whatever BetaZero says (it only promises a write-first kernel may skip the clear);
        // the overwriting entry also unlocks SimdGemm's write-first paths.
        Simd.SimdGemm.Sgemm(af, lda, transA, bf, ldb, transB, cf, m, k, n);
        var epilogue = options.Epilogue;
        EpilogueChain.Apply<T>(c, ldc, m, n, in epilogue);
        return true;
    }

    // The narrow-N transposition (GemmCore): narrower than the streaming kernel's 8-column vector block (which already
    // runs n = 8 well: 52 us against 81 transposed on 256 x 8 x 2304) but not a single column (the GEMV
    // routes keep n = 1: 234 us against 1604 transposed on 512 x 1 x 4608), deep enough that the dot-product kernel's
    // vector loop pays for the transpose (512 x 4 x 4608: 3661 -> 202 us; at K = 512, 128 x 10 went 24 -> 33 us), and
    // enough rows to amortize it.
    private const int NarrowNTransposeMinN = 2;
    private const int NarrowNTransposeMaxN = 8;
    private const int NarrowNTransposeMinK = 1024;
    private const int NarrowNTransposeMinM = 16;

    private static void GemmCore<T>(
        ReadOnlySpan<T> a, int lda, bool transA,
        ReadOnlySpan<T> b, int ldb, bool transB,
        Span<T> c, int ldc,
        int m, int n, int k,
        in BlasOptions<T> options = default) where T : unmanaged
    {
        if (m <= 0 || n <= 0) return;
        // Validate row-major leading dimensions before any span-length arithmetic or unsafe pointer dispatch.
        if (ldc < n)
            throw new ArgumentException("Leading dimension 'ldc' must be at least n.", nameof(ldc));
        if (k > 0 && options.PackedA is null && lda < (transA ? m : k))
            throw new ArgumentException("Leading dimension 'lda' is too small for the given m, k, and transA.", nameof(lda));
        if (k > 0 && options.PackedB is null && ldb < (transB ? k : n))
            throw new ArgumentException("Leading dimension 'ldb' is too small for the given k, n, and transB.", nameof(ldb));
        // The SIMD kernels read and write through raw pointers with no bounds checks of their own, so an undersized
        // span must fail here rather than read or write past its end. A pre-packed operand comes from its handle,
        // not the span, which may then be empty.
        if (c.Length < (long)(m - 1) * ldc + n)
            throw new ArgumentException("Span 'c' is too short for m rows of ldc.", nameof(c));
        if (k > 0 && options.PackedA is null
            && a.Length < (transA ? (long)(k - 1) * lda + m : (long)(m - 1) * lda + k))
            throw new ArgumentException("Span 'a' is too short for the given m, k, lda and transA.", nameof(a));
        if (k > 0 && options.PackedB is null
            && b.Length < (transB ? (long)(n - 1) * ldb + k : (long)(k - 1) * ldb + n))
            throw new ArgumentException("Span 'b' is too short for the given k, n, ldb and transB.", nameof(b));
        if (k <= 0)
        {
            // An empty reduction is still C = A · B = 0: the overwrite contract holds, so a destination that held an
            // earlier result (FusedLinearInto reuses its output) reads zeros plus the epilogue, not stale values.
            if (ldc == n) c.Slice(0, m * n).Clear();
            else for (int row = 0; row < m; row++) c.Slice(row * ldc, n).Clear();
            var emptyEpilogue = options.Epilogue;
            EpilogueChain.Apply<T>(c, ldc, m, n, in emptyEpilogue);
            return;
        }

        // An explicitly activated evolutionary result owns the whole execution decision. Re-enter
        // once with a concrete packing mode and the exact measured axis/block/thread configuration,
        // which also prevents an earlier Auto-only JIT/GEMV/Goto shortcut from silently bypassing
        // the deployed winner. Processes that never activate evolution pay only the guarded count read.
        bool deterministic = BlasProvider.IsDeterministicMode || options.Mode == BlasMode.Deterministic;
        if (options.PackingMode == PackingMode.Auto &&
            BlasManagedAutotune.TryLookupEvolutionStrategy<T>(
                m, n, k, transA, transB, deterministic, out BlasManagedGemmConfiguration evolved) &&
            IsEvolutionReplayEligible(in options))
        {
            var evolvedOptions = new BlasOptions<T>
            {
                PackingMode = evolved.PackingMode,
                Epilogue = options.Epilogue,
                Workspace = options.Workspace,
                ConvPacking = options.ConvPacking,
                PackedA = options.PackedA,
                PackedB = options.PackedB,
                NumThreads = evolved.ThreadCount,
                ParallelismAxis = evolved.ParallelismAxis,
                Mc = evolved.Mc,
                Nc = evolved.Nc,
                Kc = evolved.Kc,
                AutotuneKey = options.AutotuneKey,
                MaxJitCacheBytes = options.MaxJitCacheBytes,
                Mode = options.Mode,
                BetaZero = options.BetaZero,
            };
            GemmCore(a, lda, transA, b, ldb, transB, c, ldc, m, n, k, in evolvedOptions);
            return;
        }

        // A float product with fewer columns than one 8-wide vector block (an im2col convolution on a 2 x 2 or
        // 1 x 1 map at batch 1: n = OH x OW): every column fell into GotoGemm's scalar tail, and VGG-11's 512-channel
        // 2 x 2 layers made a batch-1 CPU forward 13 ms against PyTorch's 9.7. B (K x n) is small, so transpose it once
        // and take the transposed-B route, whose kernel is a vectorized dot product along K per output.
        if (typeof(T) == typeof(float) && !transA && !transB && n >= NarrowNTransposeMinN && n < NarrowNTransposeMaxN
            && k >= NarrowNTransposeMinK
            && m >= NarrowNTransposeMinM && options.PackedB is null && options.PackingMode == PackingMode.Auto)
        {
            T[] bT = System.Buffers.ArrayPool<T>.Shared.Rent(n * k);
            try
            {
                for (int kk = 0; kk < k; kk++)
                    for (int j = 0; j < n; j++)
                        bT[j * k + kk] = b[kk * ldb + j];
                GemmCore(a, lda, false, new ReadOnlySpan<T>(bT, 0, n * k), k, true, c, ldc, m, n, k, in options);
            }
            finally
            {
                System.Buffers.ArrayPool<T>.Shared.Return(bT);
            }
            return;
        }

        // Thin-M pre-packed B re-dispatch: the fast thin-M / machine-code kernels below cannot
        // consume pre-packed tiles (they're gated on PackedB == null), so a pre-packed thin-M GEMM
        // falls to the slow tuned strategy. That strategy parallelizes over the M-axis, so with few
        // M-rows AND heavy per-row work (large N·K) it leaves cores idle — measured ~7× slower than
        // fresh-pack at M=8/N=1024/K=1024 (PrePackSpeedupTest). Re-dispatch without the handle so it
        // takes the fast fresh-pack path (machine-code kernel parallelizes the N-axis); the result is
        // bit-identical (packing is only a memory-layout optimization). The per-row-work guard keeps
        // the handle for small-N·K thin-M GEMMs (e.g. M=32 K=128 N=64) where the tuned strategy is
        // already fast and dropping it would skip the pre-pack consumption other callers rely on.
        if (typeof(T) == typeof(float) && TryRouteToSimdGemm(a, lda, transA, b, ldb, transB, c, ldc, m, n, k, in options))
            return;
        const long ThinMPrePackDropMinRowWork = 1L << 16; // 64K = N·K above which thin-M pre-pack stalls
        if (options.PackedB is not null && options.PackedA is null && m < ThinMDirectMinM
            && (long)n * k >= ThinMPrePackDropMinRowWork
            && !transA && !transB && options.PackingMode == PackingMode.Auto)
        {
            Gemm<T>(a, lda, transA, b, ldb, transB, c, ldc, m, n, k,
                new BlasOptions<T>
                {
                    PackingMode = options.PackingMode,
                    Epilogue = options.Epilogue,
                    Workspace = options.Workspace,
                    ConvPacking = options.ConvPacking,
                    PackedA = options.PackedA,
                    PackedB = null,
                    NumThreads = options.NumThreads,
                    ParallelismAxis = options.ParallelismAxis,
                    Mc = options.Mc,
                    Nc = options.Nc,
                    Kc = options.Kc,
                    AutotuneKey = options.AutotuneKey,
                    MaxJitCacheBytes = options.MaxJitCacheBytes,
                    Mode = options.Mode,
                });
            return;
        }

        // #475 Phase 1: small FP32/FP64 GEMMs go to the JIT generator (exceeds OpenBLAS 1.5-6x for
        // n<=128). It writes C := A·B directly (no pre-zero needed), then the managed epilogue is
        // applied. Gated to the win region + Auto packing + no transpose + n a multiple of the lane.
        if (s_useJitGemm && !transA && !transB
            && options.PackingMode == PackingMode.Auto
            && options.PackedA is null && options.PackedB is null
            && n <= JitMaxN && m <= JitMaxM && k <= JitMaxK
            // Validate the row-major tiles BEFORE the unsafe JIT path pins the spans and issues raw
            // native loads/stores: an invalid lda/ldb/ldc or a short span would otherwise become an
            // out-of-bounds native access instead of falling back to the bounds-checked managed path.
            && HasRowMajorTile(a, m, k, lda)
            && HasRowMajorTile(b, k, n, ldb)
            && HasRowMajorTile(c, m, n, ldc)
            && !ThinMDirectTakesDenseShape(m, n, k, lda, ldb, ldc)
            && JitGemmGenerator.IsSupported)
        {
            var jitEpi = options.Epilogue;
            var eflags = EpilogueFlagsCompute.Compute<T>(in jitEpi);
            bool jitOk = false, fused = false;
            if (typeof(T) == typeof(float) && (n & 7) == 0)
            {
                // Phase 4: fuse bias + ReLU into the kernel store when the epilogue is ONLY those
                // (no skip/dropout/scale, activation None or ReLU). Anything else → plain JIT + Apply.
                bool wantBias = (eflags & EpilogueFlags.HasBias) != 0;
                // A fused bias reads bias[col] per output column inside the kernel, so a short BiasN
                // would be an out-of-bounds native read. If bias is requested but BiasN is shorter
                // than n, drop OUT of the fused path so the bounds-checked managed epilogue
                // (EpilogueChain.Apply) applies/validates the bias instead of the raw kernel store.
                bool fuseable = (eflags & ~(EpilogueFlags.HasBias | EpilogueFlags.HasActivation)) == 0
                    && (jitEpi.Activation == FusedActivationType.None || jitEpi.Activation == FusedActivationType.ReLU)
                    && (!wantBias || jitEpi.BiasN.Length >= n);
                bool wantRelu = jitEpi.Activation == FusedActivationType.ReLU;
                System.ReadOnlySpan<float> biasSpan = (fuseable && wantBias) ? MemoryMarshal.Cast<T, float>(jitEpi.BiasN) : default;
                unsafe
                {
                    fixed (float* pa = MemoryMarshal.Cast<T, float>(a))
                    fixed (float* pb = MemoryMarshal.Cast<T, float>(b))
                    fixed (float* pc = MemoryMarshal.Cast<T, float>(c))
                    fixed (float* pbias = biasSpan)
                    {
                        if (fuseable)
                        {
                            jitOk = JitGemmGenerator.TryRunFp32(pa, lda, pb, ldb, pc, ldc, m, n, k, wantBias ? pbias : null, wantRelu);
                            fused = jitOk;
                        }
                        else
                        {
                            jitOk = JitGemmGenerator.TryRunFp32(pa, lda, pb, ldb, pc, ldc, m, n, k);
                        }
                    }
                }
            }
            else if (typeof(T) == typeof(double) && (n & 3) == 0)
                unsafe
                {
                    fixed (double* pa = MemoryMarshal.Cast<T, double>(a))
                    fixed (double* pb = MemoryMarshal.Cast<T, double>(b))
                    fixed (double* pc = MemoryMarshal.Cast<T, double>(c))
                        jitOk = JitGemmGenerator.TryRunFp64(pa, lda, pb, ldb, pc, ldc, m, n, k);
                }
            if (jitOk)
            {
                if (!fused) EpilogueChain.Apply<T>(c, ldc, m, n, in jitEpi);
                return;
            }
        }

        // beta=0 (write-first) hint. When set, the caller wants a pure C := op(A)·op(B) and
        // does NOT need C preserved/accumulated, so paths that provably overwrite the whole
        // [m, n] tile may skip the redundant memset. Every path that does NOT overwrite falls
        // back to a localized ClearOutputTile below, so correctness never depends on the flag.
        bool betaZero = options.BetaZero;

#if NET5_0_OR_GREATER
        // #368 thin-M fast path — MOVED above the output clear. The thin-M direct kernels
        // OVERWRITE every element of C: FP64 no-trans and both transposed variants zero-init
        // their register accumulators and store (never reading C), and the FP32 no-trans path
        // dispatches store-only kernels. So the [m, n] clear below is pure redundancy for this
        // path; running it first lets thin-M (e.g. the N-BEATS m=256 forward shape) skip the
        // memset entirely — bit-identical to clear-then-overwrite. Under beta=0 the FP32 path
        // also drops its own internal c.Clear() (the store-only kernels overwrite the full
        // tile). BlasManaged's general dispatch parallelises thin-M GEMM poorly (the packed /
        // machine-code paths lose to the no-pack disjoint-row kernel here); this interception
        // keeps it on the fast kernel and is bounded to the measured winning regime. Force*
        // pack modes, pre-packed operands, both-transposed, out-of-box and non-FMA shapes fall
        // through to the tuned strategy paths (see TryThinMDirect). Disjoint rows →
        // bit-deterministic across thread counts. A fused bias/activation epilogue is applied
        // after the GEMM so thin-M FusedLinear hits the fast kernel too.
        bool thinMYieldedToPackBoth;
        if (TryThinMDirect<T>(a, lda, transA, b, ldb, transB, c, ldc, m, n, k, in options, betaZero, out thinMYieldedToPackBoth))
            return;
#else
        bool thinMYieldedToPackBoth = false; // no thin-M route below net5
#endif

        // Strategies do read-modify-write on C; zero it here so the first call produces
        // C = A · B (not C += A · B). Under beta=0 (BetaZero) the caller wants a pure overwrite
        // and every downstream path either WRITES every C element (thin-M above) or does its
        // own localized clear before accumulating, so this global memset is skipped.
        //
        // Clear only the logical [m, n] output tile, NOT the whole span: with an
        // ldc-padded or offset-based caller the backing span extends past the
        // tile, and c.Clear() would clobber data the caller owns outside it.
        if (!betaZero)
            ClearOutputTile(c, ldc, m, n);

        // Sub-R (#408): GEMV fast path. M=1 (row × matrix), N=1 (matrix × col),
        // or K=1 (outer product) bypass the GEMM dispatcher entirely — per-call
        // dispatch overhead (~10-30 µs of strategy + autotune + tile-pick +
        // epilogue) dominates actual compute for these vector ops. Honours
        // PackingMode.Auto only; explicit pack-mode overrides take the regular
        // path so callers can force-test the strategy if needed.
        if (GemvKernel.QualifiesFor(m, n, k) && options.PackingMode == PackingMode.Auto)
        {
            // GEMV read-modify-writes C; under beta=0 the global clear was skipped, so zero the
            // tile here before it accumulates (GEMV is not converted to write-first).
            if (betaZero) ClearOutputTile(c, ldc, m, n);
            GemvKernel.Run<T>(a, lda, transA, b, ldb, transB, c, ldc, m, n, k);
            var gemvEpilogue = options.Epilogue;
            EpilogueChain.Apply<T>(c, ldc, m, n, in gemvEpilogue);
            return;
        }

        // Sub-issue C (#371): tiny-shape fast path. For very small (M, N, K),
        // dispatcher + autotune overhead exceeds the GEMM compute itself
        // (Tiny_8x6x4 at 192 flops takes 70us on the regular path → 99% overhead).
        // When M*N*K is below the threshold AND the caller hasn't requested
        // a specific PackingMode, skip strategy selection / autotune /
        // microkernel-tile picking and route directly to StreamingStrategy.
        if (IsTinyShapeBypassEligible(m, n, k, in options, deterministic))
        {
            // Streaming read-modify-writes C; zero the tile under beta=0 (not write-first).
            if (betaZero) ClearOutputTile(c, ldc, m, n);
            StreamingStrategy.Run<T>(
                a, lda, transA,
                b, ldb, transB,
                c, ldc,
                m, n, k,
                in options);
            // Apply epilogue if any (cheap check; rare for tiny shapes).
            var fastEpilogue = options.Epilogue;
            EpilogueChain.Apply<T>(c, ldc, m, n, in fastEpilogue);
            return;
        }

#if NET5_0_OR_GREATER
        // GotoBLAS FP32 parallel path (the rewrite) — the production large-float GEMM. Fires for BOTH
        // PackingMode.Auto AND DisableAutotune: the engine's hot float path (CpuEngine.TensorMatMul2D)
        // dispatches with DisableAutotune, so gating to Auto alone left this DEAD for real models (they ran
        // on PackBoth). With the fix, measured 1.3-2.5x over PackBoth through the engine. A clean GotoBLAS
        // macro-kernel over per-thread L2-resident A/B tiles. Deterministic by construction (each C element
        // computed by one thread in fixed K order ⇒ thread-count-independent, Deterministic/DisableAutotune-
        // contract safe). Write-first: the first K-panel overwrites C, so no pre-clear is needed; handles its own M/N
        // tails. Gated to float, no trans, no pre-pack, no epilogue, large-shape regime. (The CCX-aware
        // pinned-pool variant beats this ~2x at the kernel level but its win is masked by per-call engine
        // overhead — deferred until that overhead is cut; prototype in tests/CcxGemmBench.)
        int gotoThreadBudget = CpuParallelSettings.MaxDegreeOfParallelism;
        if (gotoThreadBudget <= 0) gotoThreadBudget = Environment.ProcessorCount;
        // A deterministic DisableAutotune call (the engine's float matmul under the default deterministic mode) must
        // use the same reduction at every thread count. GotoGemm's per-tile route gives that when n is a multiple of
        // its 16-column panel: mc comes from m, kc is fixed, and with no scalar N-tail every element is the same FMA
        // chain whatever thread-count-dependent nc splits the columns (the deep-K thin-M route relies on the same
        // property). What did vary was the decision to take it, so here it is decided on the machine's processor
        // count like the tail split below, and the busy-dependent CCX pool and the precision-changing bf16 route are
        // skipped. Before, these calls fell to PackBoth: 1.6-3.1x slower at 8-32 threads on the DiT M=256 linears (#653).
        bool deterministicGoto = options.PackingMode == PackingMode.DisableAutotune && deterministic
            && !s_disableDeterministicGoto && GotoGemmFp32.IsThreadCountInvariant(n);
        if (deterministicGoto) gotoThreadBudget = Environment.ProcessorCount;
        // The deterministic route also serves an explicit thread count (-1 or 1: on this thread; N: at most N tiles at
        // once): the same shape must give the same bits whatever count is asked for.
        if (typeof(T) == typeof(float) && !s_disableGotoGemm && !transB
            && (!transA || (k >= 1024 && options.NumThreads == 0 && options.Mc == 0 && options.Nc == 0 && options.Kc == 0))
            && options.PackedA is null && options.PackedB is null
            // only the default (all-core) budget; explicit -1/>0 requests honored below, except on the deterministic route
            && (options.NumThreads == 0 || deterministicGoto)
            && (options.PackingMode == PackingMode.Auto
                || (options.PackingMode == PackingMode.DisableAutotune && (!deterministic || deterministicGoto)))
            && GotoGemmFp32.PreferShape(m, n, k, gotoThreadBudget)
            && GotoGemmFp32.IsAvailable)
        {
            // The fp32 GotoGemm routes (per-tile RunTile, CCX RunTilePackedB / RunMacroPanelStep) are write-first:
            // the first K-panel stores C through the overwrite kernel and zeroes its scalar tail strips, so a
            // beta=0 pre-clear of C was a redundant full pass over the output (a [1024, 49152] logits product
            // spent ~2% of a CPU LM step in it). The gate above needs m*n*k >= ParallelMinWork, so k > 0 and a
            // panel always runs; only the opt-in bf16 route, which accumulates, still clears first.
            var gepi = options.Epilogue;
            {
                var gfa = MemoryMarshal.Cast<T, float>(a);
                var gfb = MemoryMarshal.Cast<T, float>(b);
                var gfc = MemoryMarshal.Cast<T, float>(c);
                unsafe
                {
                    fixed (float* pa = gfa)
                    fixed (float* pb = gfb)
                    fixed (float* pc = gfc)
                    {
                        var (gmc, gnc, gkc) = GotoGemmFp32.ChooseParallelBlocks(m, n);
                        if (transA)
                        {
                            if (deterministicGoto) t_deterministicGotoRuns++;
                            GotoGemmFp32.RunParallelTransA(pa, lda, pb, ldb, pc, ldc, m, n, k, gmc, gnc, gkc,
                                maxWorkers: options.NumThreads < 0 ? 1 : options.NumThreads);
                        }
                        // OPT-IN bf16-B (AIDOTNET_GEMM_BF16=1): on large bandwidth-bound shapes store B as
                        // bf16 to halve the streamed bytes (beats fp32 AND MKL on the big squares). Precision-
                        // changing ⇒ never default; falls through to exact fp32 for smaller/wide-N shapes.
                        else if (deterministicGoto)
                        {
                            t_deterministicGotoRuns++;
                            GotoGemmFp32.RunParallel(pa, lda, pb, ldb, pc, ldc, m, n, k, gmc, gnc, gkc,
                                maxWorkers: options.NumThreads < 0 ? 1 : options.NumThreads);
                        }
                        else if (s_gemmBf16 && GotoGemmFp32.ShouldUseBf16(m, n, k))
                        {
                            if (betaZero) ClearOutputTile(c, ldc, m, n);
                            GotoGemmFp32.RunParallelBf16(pa, lda, pb, ldb, pc, ldc, m, n, k, gmc, gnc, gkc);
                        }
                        // CCX-aware pinned pool for large BALANCED shapes (per-CCX L3-resident B-strips →
                        // less cross-CCX/DRAM traffic; ~49% MKL on squares vs ~37-47% per-tile). Returns
                        // false (→ per-tile) when busy/nested/restricted or out of the win regime.
                        else if (!CcxGemmPool.TryRun(pa, lda, pb, ldb, pc, ldc, m, n, k))
                        {
                            GotoGemmFp32.RunParallel(pa, lda, pb, ldb, pc, ldc, m, n, k, gmc, gnc, gkc);
                        }
                    }
                }
                // #93 FUSION: apply bias + activation + skip on the FAST path. This branch was gated to
                // EpilogueFlags.None, so every diffusion GEMM with an activation fell through to the
                // slower PackBoth path. GotoGemm overwrites C := A·B (pre-zeroed), then EpilogueChain
                // applies the IDENTICAL post-ops PackBoth would (all FusedActivationType + bias + skip) —
                // same result, faster GEMM (GotoGemm beats PackBoth 1.3-2.5× on these shapes). The
                // Apply call is a cheap no-op when the epilogue is None (the prior fast path).
                EpilogueChain.Apply<T>(c, ldc, m, n, in gepi);
                return;
            }
        }
#endif

        // Sub-S (#409): machine-code microkernel fast path for the remaining Auto shapes (small float +
        // all double), no transpose, no epilogue, no pre-pack. C is pre-zeroed above (kernel accumulates).
        if (options.PackingMode == PackingMode.Auto && !transA && !transB
            && options.PackedA is null && options.PackedB is null)
        {
            int mkMr = 0, mkNr = 0;
            bool mkAvail = false;
            if (typeof(T) == typeof(double) && MachineKernelGemm.IsFp64Available)
            { mkMr = MachineKernelGemm.Fp64Mr; mkNr = MachineKernelGemm.ActiveFp64Nr; mkAvail = true; }
            else if (typeof(T) == typeof(float) && MachineKernelGemm.IsFp32Available)
            { mkMr = MachineKernelGemm.Fp32Mr; mkNr = MachineKernelGemm.ActiveFp32Nr; mkAvail = true; }

            var epi409 = options.Epilogue;
            if (mkAvail && m >= mkMr && n >= mkNr
                && (long)m * n * k >= MachineKernelMinWork
                && (s_forceMachineKernel || !PrefersStrategyOverMachineKernel(m, n, k, typeof(T) == typeof(float)))
                && EpilogueFlagsCompute.Compute(in epi409) == EpilogueFlags.None)
            {
                // Machine-code kernel accumulates into a pre-zeroed C; under beta=0 the global clear was
                // skipped, so zero here (in parallel for a large C: a serial clear of a 1000² double C was
                // most of the 2.2 ms before the first dispatch, #1218). It takes any m, n: the partial last
                // stripe / tile runs on zero-padded panels inside the parallel loop, where the M/N tails
                // used to run serially through StreamingStrategy afterwards.
                if (betaZero) ClearOutputTileParallel(c, ldc, m, n);
                bool ran = typeof(T) == typeof(double)
                    ? MachineKernelGemm.TryGemmFp64(
                        MemoryMarshal.Cast<T, double>(a), lda, false,
                        MemoryMarshal.Cast<T, double>(b), ldb, false,
                        MemoryMarshal.Cast<T, double>(c), ldc, m, n, k, false, false)
                    : MachineKernelGemm.TryGemmFp32(
                        MemoryMarshal.Cast<T, float>(a), lda, false,
                        MemoryMarshal.Cast<T, float>(b), ldb, false,
                        MemoryMarshal.Cast<T, float>(c), ldc, m, n, k, false, false);
                if (ran)
                    return;
            }
        }

        // #375 hybrid: pass transA/transB so the learned-strategy cache key matches the
        // actual call (the shapes reaching strategy selection are typically transposed —
        // Sub-S already handled non-transposed aligned GEMM above).
        PackingMode strategy = Dispatcher.SelectStrategy(m, n, k, transA, transB, in options);

        // DisableAutotune runs the strategy the default (Auto) selection picks. Resolved here rather than at dispatch, so the
        // tile choice and the tail split below see the concrete strategy: resolved late, a PackAOnly product kept the 6-row
        // PackBoth tile, tail-split on it, and ran its aligned rows through PackAOnly on the scalar 4x4 tile. That was the
        // linear layers' A^T weight gradient (which asks for DisableAutotune) on hardware whose default table picks
        // PackAOnly: the CNN classifier's 3136 x 64 x 128 took 6.0-8.1 ms on Zen 4 and Sapphire/Granite Rapids runners
        // against PyTorch's 0.12-0.46. Same options as the dispatch-time fallback (no pre-pack), so the choice is unchanged.
        if (strategy == PackingMode.DisableAutotune)
            strategy = Dispatcher.SelectStrategy(m, n, k, transA, transB, new BlasOptions<T> { PackingMode = PackingMode.Auto });

        // An Aᵀ·B the thin-M route declined in favour of PackBoth (see ThinMTransAYieldsToPackBoth) runs there, whatever
        // the default table would have picked.
        if (thinMYieldedToPackBoth)
        {
            strategy = PackingMode.ForcePackBoth;
            t_thinMTransAYieldRuns++;
        }

        // A new default must not invalidate an Auto caller's PackAOnly-compatible constraints.
        // PackBoth needs Nc when blocking is explicit, and its FP64 path cannot split over N.
        bool usesDefaultStrategy = options.PackingMode is PackingMode.Auto or PackingMode.DisableAutotune;
        if (strategy == PackingMode.ForcePackBoth && usesDefaultStrategy && !transB)
        {
            bool hasPrePack = options.PackedA is not null || options.PackedB is not null;
            bool packAOnlyBlocking = options.Nc == 0 && options.Mc > 0 && options.Kc > 0;
            bool fp64NAxis = options.Nc == 0 && typeof(T) == typeof(double)
                && options.ParallelismAxis == ParallelismAxis.N;
            if (!hasPrePack && (packAOnlyBlocking || fp64NAxis))
                strategy = PackingMode.ForcePackAOnly;
        }


        // beta=0 fallback for the tuned-strategy family (Streaming / PackAOnly / PackBoth and
        // the partial-M/N tail decomposition): these all read-modify-write C (Streaming loads
        // the C accumulator; PackBoth accumulates C across K-panels; the tail-split relies on a
        // globally pre-zeroed C). None is converted to write-first, so under beta=0 — where the
        // global clear was skipped — zero the [m, n] tile once here. Every path below is then
        // identical to the historical clear-then-accumulate contract (bit-exact, no numeric
        // risk); the memset-skip win is confined to the proven-overwrite thin-M path above.
        if (betaZero)
            ClearOutputTile(c, ldc, m, n);

        // PackAOnly does not support transB=true in Phase B — fall back to
        // PackBoth (which absorbs the transpose into its pack) or Streaming
        // (which handles transB via in-place index branching).
        if (strategy == PackingMode.ForcePackAOnly && transB)
            strategy = PackingMode.ForcePackBoth;

        // Sub-G (#375): Streaming per-call-overhead fast path. Streaming streams A
        // and B in place — it uses no packing/blocking params (mc/nc/kc) and no
        // microkernel tile (mr/nr), and handles its own M/N tails internally. So
        // for any shape SelectStrategy routes to Streaming (small shapes above the
        // TinyShapeWorkThreshold, thin-K tall-skinny, etc.), the PickMicrokernelTile
        // + partial-M/N split + AutotuneDispatcher.Decide work below is pure
        // overhead — and Decide does a JSON disk write on a cache miss, which on a
        // ~60 µs streaming GEMM dwarfs the actual compute. Dispatch directly here.
        if (strategy == PackingMode.ForceStreaming)
        {
            StreamingStrategy.Run<T>(
                a, lda, transA,
                b, ldb, transB,
                c, ldc,
                m, n, k,
                in options);
            var streamingFastEpilogue = options.Epilogue;
            EpilogueChain.Apply<T>(c, ldc, m, n, in streamingFastEpilogue);
            return;
        }

        // Pick SIMD-aware (mr, nr) for PackBoth using the AVX-512 → AVX2 → Neon → scalar
        // hierarchy. Fall back to (4, 4) scalar only when the shape is too small for
        // the SIMD tile to even start (m < mr or n < nr), or when m is not an exact
        // multiple of mr (M-tail kernels deferred to a future phase).
        // When m % mr == 0 but n % nr != 0, PackBothStrategy handles the partial-N
        // column-block via Avx2Tail/Avx512Tail (Task G2).
        // PackAOnly always uses scalar (4, 4) because its strided-B path has no
        // AVX2/AVX-512 RunStridedB variant yet (deferred to Phase Cx).
        //
        // #409 S.3: the live (non-pre-packed) path takes the mode-gated tile (Fast → 6×16);
        // a supplied pre-packed handle must consume with the SAME 8×8 tile it was packed
        // against (PickMicrokernelTilePrePack), independent of mode.
        var (mr, nr) = (options.PackedB is null && options.PackedA is null)
            ? PickMicrokernelTile<T>(deterministic)
            : PickMicrokernelTilePrePack<T>();

        // The FP32 6×16 kernel is PackBoth-ONLY: PackAOnly's strided-B path uses an 8×8
        // (Avx2Fp32_8x8) tile, so the tail-split alignment and packing layout must stay on 8×8
        // when the dispatcher picked PackAOnly. Without this, the interior is aligned to mr=6 and
        // then handed to PackAOnly, which needs a multiple of 8 and slices out of range
        // (ArgumentOutOfRangeException). PackBoth keeps the faster 6×16 tile.
        if (strategy == PackingMode.ForcePackAOnly && typeof(T) == typeof(float)
            && mr == 6 && Avx2Fp32_8x8.IsSupported)
        {
            mr = 8;
            nr = 8;
        }

        // Sub-D4 (#372 follow-up): partial-M/N tail splitting. When the shape is
        // big enough for the SIMD tile (m >= mr AND n >= nr) but not aligned
        // (m % mr != 0 OR n % nr != 0), split the work into:
        //   (a) aligned interior — fast path through the regular dispatcher
        //   (b) M-tail rows                 — small, Streaming
        //   (c) N-tail cols                 — small, Streaming
        //   (d) MN corner (only if both)    — tiny, Streaming
        // This avoids the entire shape falling to Streaming for a 1-7 row/col tail.
        // Sub-D D.1 had previously routed all of (a..d) through Streaming for
        // correctness, sacrificing the AVX2 perf on the aligned bulk. This restores it.
        //
        // Parallelism gate: PackBoth uses M-axis parallel; when m_aligned has too
        // few mr-blocks to keep all cores busy, the streaming-N path wins despite
        // the slower scalar microkernel because it parallelizes N-axis. Concrete
        // example: ResNet50_layer4 m=49 → m_aligned=48 → 6 mr-blocks; on 16 cores
        // most threads idle, so PackBoth ends up slower than Streaming with N
        // split. Gate: m_aligned >= procs * mr (every core gets at least one
        // mr-block).
        //
        // c.Clear() at the top of Gemm already zeroed all of c, so each sub-call
        // accumulates from zero on its disjoint region (Streaming reads-modifies-
        // writes; the recursive Gemm call re-clears its sub-slice, harmless).
        // Epilogue is applied once at the very end on the full (m, n) — sub-calls
        // get an inner options with Epilogue stripped to avoid double-application.
        int splitMAligned = m - (m % mr);
        int splitNAligned = n - (n % nr);
        // CORRECTNESS (reproducibility): the tail-split decomposition — aligned interior via the
        // SIMD microkernel + Streaming for the M/N tails — picks which kernel computes each output
        // element. It MUST be a function of the shape and the MACHINE only, never the per-call
        // thread count, or the same shape takes a different path (and a different microkernel) at
        // different thread counts and the output stops being bit-identical across them, violating
        // the deterministic-mode contract. The old gate used options.NumThreads, so a tailed shape
        // tail-split at NumThreads=1 (interior on the fast kernel) but fell through to all-Streaming
        // at NumThreads=N — different bits. This was a LATENT reproducibility bug that the FP32 6×16
        // tile (Mr=6 leaves an M-tail on most shapes) exposes; 8×8 only escaped because the test
        // shapes are 8-aligned. Gate on the fixed machine core count instead — a thread-count-
        // INVARIANT measure of "is the aligned interior big enough for its fast kernel to beat
        // all-Streaming?" The actual parallel degree still honours options.NumThreads downstream.
        int gateProcs = System.Environment.ProcessorCount;
        if (m >= mr && n >= nr && (m % mr != 0 || n % nr != 0))
        {
            // Dense transposed-A products amortize packing even when the aligned rows cannot
            // occupy every logical CPU. On 128-thread AVX2, 512x2048x3072 took ~643 ms
            // streaming versus ~22 ms packed; 512x1024x512 also favored packing. Keep the
            // small-shape gate, and keep this decision independent of the requested thread count.
            bool denseTransA = typeof(T) == typeof(float) && mr == 6 && transA && !transB
                && options.ParallelismAxis != ParallelismAxis.N
                && m >= DenseTransAMinDimension && n >= DenseTransAMinDimension && k >= DenseTransAMinDimension;
            // Deep transposed-B products past the work range the Streaming transB routing was measured on
            // (StrategyDefaultTable.VeryWideTransBStreamingMaxWork): the packed interior wins even when its
            // mr-blocks leave cores idle. 512x256x49152 transB (an LM head's dLogits . W^T) on a 128-thread
            // 3990X: all-Streaming 1332 ms, while its 510-row aligned interior alone packs in 301 ms.
            bool deepTransB = typeof(T) == typeof(float) && transB && !transA
                && (long)m * n * k > StrategyDefaultTable.VeryWideTransBStreamingMaxWork;
            if (splitMAligned < gateProcs * mr && options.PackingMode == PackingMode.Auto && !denseTransA && !deepTransB)
            {
                // Auto + too few aligned mr-blocks for the packed kernel to beat all-Streaming,
                // and a tail IS present — route the WHOLE shape to Streaming, which handles the
                // m%mr / n%nr tails internally and parallelizes the N axis. Decided by the fixed
                // machine core count (NOT options.NumThreads), so the same shape takes this path
                // at every thread count → bit-identical across thread counts. Force* pack modes
                // skip this and tail-split below (the caller explicitly asked for that strategy);
                // the tail-split keeps PackBoth's "caller guarantees m%mr==0" contract intact (it
                // never receives an unaligned m, which it would silently skip).
                StreamingStrategy.Run<T>(a, lda, transA, b, ldb, transB, c, ldc, m, n, k, in options);
                var streamWholeEpi = options.Epilogue;
                EpilogueChain.Apply<T>(c, ldc, m, n, in streamWholeEpi);
                return;
            }

            int m_aligned = splitMAligned;
            int n_aligned = splitNAligned;
            int m_tail = m - m_aligned;
            int n_tail = n - n_aligned;

            // Strip epilogue for sub-calls; apply once at the end on full (m, n).
            var innerOptions = new BlasOptions<T>
            {
                // Keep the outer plan when DisableAutotune resolves before tail splitting.
                PackingMode = options.PackingMode == PackingMode.DisableAutotune ? strategy : options.PackingMode,
                Workspace = options.Workspace,
                ConvPacking = options.ConvPacking,
                PackedA = options.PackedA,
                PackedB = options.PackedB,
                NumThreads = options.NumThreads,
                ParallelismAxis = options.ParallelismAxis,
                Mc = options.Mc,
                Nc = options.Nc,
                Kc = options.Kc,
                AutotuneKey = options.AutotuneKey,
                MaxJitCacheBytes = options.MaxJitCacheBytes,
                Mode = options.Mode,
                // Epilogue intentionally omitted.
            };

            // (a) Aligned interior — recursive Gemm on (m_aligned, n_aligned).
            // m_aligned % mr == 0 AND n_aligned % nr == 0 by construction, so the
            // recursion won't re-enter this branch.
            if (m_aligned > 0 && n_aligned > 0)
            {
                Gemm<T>(a, lda, transA, b, ldb, transB, c, ldc,
                        m_aligned, n_aligned, k, in innerOptions);
            }

            // (b) M-tail rows: [m_aligned, m) × [0, n_aligned)
            if (m_tail > 0 && n_aligned > 0)
            {
                var aTail = transA ? a.Slice(m_aligned) : a.Slice(m_aligned * lda);
                var cTail = c.Slice(m_aligned * ldc);
                StreamingStrategy.Run<T>(
                    aTail, lda, transA, b, ldb, transB,
                    cTail, ldc, m_tail, n_aligned, k, in innerOptions);
            }

            // (c) N-tail cols: [0, m_aligned) × [n_aligned, n)
            if (n_tail > 0 && m_aligned > 0)
            {
                var bTail = transB ? b.Slice(n_aligned * ldb) : b.Slice(n_aligned);
                var cTail = c.Slice(n_aligned);
                StreamingStrategy.Run<T>(
                    a, lda, transA, bTail, ldb, transB,
                    cTail, ldc, m_aligned, n_tail, k, in innerOptions);
            }

            // (d) Corner: [m_aligned, m) × [n_aligned, n)
            if (m_tail > 0 && n_tail > 0)
            {
                var aTail = transA ? a.Slice(m_aligned) : a.Slice(m_aligned * lda);
                var bTail = transB ? b.Slice(n_aligned * ldb) : b.Slice(n_aligned);
                var cTail = c.Slice(m_aligned * ldc + n_aligned);
                StreamingStrategy.Run<T>(
                    aTail, lda, transA, bTail, ldb, transB,
                    cTail, ldc, m_tail, n_tail, k, in innerOptions);
            }

            // Apply epilogue once on the full (m, n).
            var splitEpilogue = options.Epilogue;
            EpilogueChain.Apply<T>(c, ldc, m, n, in splitEpilogue);
            return;
        }

        // Shapes too small for, or unaligned to, the CHOSEN SIMD tile (mr, nr) route to Streaming,
        // which correctly handles arbitrary tiny / unaligned shapes. The previous "reset to mr=nr=4
        // then run PackBoth" fallback was UNSAFE for fp32: PackBoth's fp32 pack + 6×16 microkernel
        // assume the mr=6/nr=16 tile, so an mr=4 fallback (e.g. m=4 — the 1×1 stride-2 conv whose
        // im2col SGEMM is m=4, k=512, n=1024, which every ResNet/diffusion CNN forward hits) packed
        // and indexed with a mismatched tile and overran ArrayPool<float>.Shared, corrupting the pool
        // and crashing the test host with an AccessViolation on a later Rent. The Sub-D4 tail-split
        // above already covers m >= mr && n >= nr unaligned shapes (aligned interior recurses to
        // PackBoth; the m/n tails use Streaming); this catches the genuinely-small (m < mr or n < nr)
        // and any residual unaligned shape. Note: m % mr / n % nr here use the ORIGINAL chosen tile,
        // not a reset 4×4 — the reset was exactly what let m=4 slip past into the broken PackBoth path.
        if (m < mr || n < nr || m % mr != 0 || n % nr != 0)
        {
            StreamingStrategy.Run<T>(
                a, lda, transA,
                b, ldb, transB,
                c, ldc,
                m, n, k,
                in options);
            var streamingEpilogue = options.Epilogue;
            EpilogueChain.Apply<T>(c, ldc, m, n, in streamingEpilogue);
            return;
        }

        // Consult the autotune dispatcher for blocking parameters. The axis is
        // informational for now — strategy integration is a future task.
        bool hasEpilogue = options.Epilogue.Activation != AiDotNet.Tensors.Engines.FusedActivationType.None
            || !options.Epilogue.BiasN.IsEmpty
            || !options.Epilogue.SkipMxN.IsEmpty;
        // Honor NumThreads = -1 as explicit single-thread (matches splitProcs above).
        int procs = options.NumThreads switch
        {
            -1 => 1,
            > 0 => options.NumThreads,
            _ => Environment.ProcessorCount,
        };
        var (_, autotuneMc, autotuneNc, autotuneKc, _) =
            AutotuneDispatcher.Decide<T>(
                m, n, k,
                transA, transB,
                mr, nr,
                procs,
                deterministic,
                hasEpilogue,
                options.PackingMode);

        int mcFromAutotune = autotuneMc;
        int ncFromAutotune = autotuneNc;
        int kcFromAutotune = autotuneKc;

        bool hasExplicitBlocking = options.Mc != 0 || options.Nc != 0 || options.Kc != 0;
        if (hasExplicitBlocking && strategy == PackingMode.ForcePackBoth)
        {
            if (options.Mc <= 0 || options.Nc <= 0 || options.Kc <= 0)
                throw new ArgumentException("Mc, Nc, and Kc must all be positive when explicit blocking is used.", nameof(options));
            (mcFromAutotune, ncFromAutotune, kcFromAutotune) = AutotuneDispatcher.ClampBlocking(
                options.Mc, options.Nc, options.Kc, m, n, k, mr, nr);
        }
        else if (hasExplicitBlocking && strategy == PackingMode.ForcePackAOnly)
        {
            if (options.Mc <= 0 || options.Nc != 0 || options.Kc <= 0)
                throw new ArgumentException("PackAOnly explicit blocking requires positive Mc/Kc and an unused Nc of zero.", nameof(options));
            (mcFromAutotune, _, kcFromAutotune) = AutotuneDispatcher.ClampBlocking(
                options.Mc, nr, options.Kc, m, n, k, mr, nr);
        }
        else if (hasExplicitBlocking)
        {
            throw new ArgumentException("Streaming configurations do not consume blocking factors.", nameof(options));
        }

        // Sub-E (#373): when a multi-panel pre-pack handle is supplied, override
        // the autotuner's tile choice to match the handle. Otherwise the strategy
        // would reject the handle (tile-size mismatch) and fall back to live pack,
        // making the pre-pack a no-op. The handle's tile sizes are authoritative
        // because they were baked into the packed-byte layout at PrePack time.
        if (options.PackedA != null && options.PackedA.MultiPanelStride > 0
            && options.PackedA.TileMc > 0 && options.PackedA.TileKc > 0)
        {
            mcFromAutotune = options.PackedA.TileMc;
            kcFromAutotune = options.PackedA.TileKc;
        }
        if (options.PackedB != null && options.PackedB.MultiPanelStride > 0
            && options.PackedB.TileMc > 0 && options.PackedB.TileKc > 0)
        {
            ncFromAutotune = options.PackedB.TileMc;  // PackedB stores Nc in TileMc slot
            kcFromAutotune = options.PackedB.TileKc;
        }

        // #653: the parallelism-floor + A-repack-reduction blocking optimizations below were gated
        // on strategy == ForcePackBoth, so they were SKIPPED for the DisableAutotune shim path the
        // forward GEMM uses (CpuEngine.BatchMatMul -> 6-arg SimdGemm.Sgemm -> Gemm{DisableAutotune}).
        // That left the FFN/QKV forward matmuls at the autotuner's cache-sized mc (e.g. the FFN
        // 512×1024×4096 -> mc=60/nc=512 -> numMB=9, ~9 of 16 cores busy). Resolve the EFFECTIVE
        // PackBoth decision (strategy, which a DisableAutotune request has already resolved to its default above) so these
        // blocking optimizations fire on that path too, unless s_forwardPackBothBlocking turns them off for it.
        bool effectivePackBoth = UsesPackBothBlocking(strategy, options.PackingMode);

        // Parallelism floor (PackBoth, no pre-pack): the autotuner sizes mc/nc for cache, but
        // on high core counts a shape can yield fewer (m/mc)×(n/nc) blocks than cores, leaving
        // cores idle. When N fits a single nc-block the 2D MN-grid can't add N-parallelism
        // (PackBothStrategy handles the multi-N-block case), so the only lever is mc. Shrink it
        // toward ~procs M-blocks — bounded to a multiple of mr (panels stay tile-aligned) and
        // never below 2·mr — so e.g. FFN-down 512×2048×512 (mc=64 → 8 M-blocks on 32 cores)
        // parallelizes across all cores via the shared-B M-axis path (no redundant B-pack).
        //
        // Gated to LARGE K (≥1024): a smaller mc means more A-panels and thus more pack passes,
        // which only pays off when K is large enough to amortize the pack over the FMA work.
        // On small-K shapes (e.g. 640³, K=640) the extra pack overhead dominates and the shrink
        // REGRESSES — so leave those on the autotuner's larger mc.
        //
        // NOTE: this is deliberately limited to numNB==1 (genuinely under-parallelized, ≤8 blocks).
        // Extending it to multi-N-block shapes (e.g. 1024³, mc=64 → 16 M-blocks) REGRESSED them:
        // the box is 16 PHYSICAL cores (32 SMT threads) and compute-bound GEMM gets nothing from
        // SMT, so 16 M-blocks already saturates the cores — shrinking mc only shrinks the panels.
        if (effectivePackBoth && k >= 1024
            && options.PackedA is null && options.PackedB is null && procs > 1)
        {
            int numNB = (n + ncFromAutotune - 1) / ncFromAutotune;
            int numMB = (m + mcFromAutotune - 1) / mcFromAutotune;
            if (numNB == 1 && numMB < procs && mcFromAutotune > 2 * mr)
            {
                int targetMc = Math.Max(2 * mr, (m + procs - 1) / procs);
                targetMc = ((targetMc + mr - 1) / mr) * mr; // round up to a whole mr tile
                if (targetMc < mcFromAutotune) mcFromAutotune = targetMc;
            }
        }

        // A-repack reduction (run AFTER the floor so it doesn't perturb the floor's numNB check):
        // the M-axis path re-packs A[ic,pc] once per nc-panel because the jc loop is outermost, so
        // numNB nc-blocks means A is packed numNB times. The autotuner sizes nc for L2 B-residency
        // (~512), but the kernel only ever reads a Kc×Nr B micro-panel (L1-sized) at a time — the
        // full Kc×Nc B-panel merely has to fit L3. So widen nc to span all of N when the Kc×N panel
        // fits an L3 budget: numNB collapses to 1 and A is packed ONCE (this is why OpenBLAS uses a
        // large Nc). Pure win — fewer pack passes, identical reduction order (bit-exact).
        if (effectivePackBoth
            && options.PackedA is null && options.PackedB is null && m >= 256)
        {
            int elemSz = System.Runtime.CompilerServices.Unsafe.SizeOf<T>();
            const long L3PanelBudgetBytes = 8L * 1024 * 1024;
            long fullPanelBytes = (long)kcFromAutotune * n * elemSz;
            if (n > ncFromAutotune && fullPanelBytes <= L3PanelBudgetBytes)
            {
                ncFromAutotune = ((n + nr - 1) / nr) * nr; // span all of N → numNB == 1, A packed once

                // With numNB now == 1, A is packed ONCE regardless of mc (total A-pack = M×K either
                // way), so the small-mc A-repack penalty that the floor avoids no longer applies.
                // That lets a wide-N moderate-M shape (e.g. FFN-up 512×512×2048, numMB=8) fill the
                // cores via the shared-B M-axis with NO redundant B-pack — strictly better than the
                // 2D grid, which re-packs B per ic-block. Shrink mc to ~physical M-blocks when under.
                int physicalCores = Math.Max(1, procs / 2); // 2-way SMT assumption
                int numMBwide = (m + mcFromAutotune - 1) / mcFromAutotune;
                if (numMBwide < physicalCores && mcFromAutotune > 2 * mr)
                {
                    int targetMc = Math.Max(2 * mr, (m + physicalCores - 1) / physicalCores);
                    targetMc = ((targetMc + mr - 1) / mr) * mr; // round up to a whole mr tile
                    if (targetMc < mcFromAutotune) mcFromAutotune = targetMc;
                }
                // Wave-quantization guard: numMB just OVER physicalCores (a small straggler wave that
                // idles most cores). Re-split into ~2 even waves (≈2·physicalCores blocks). Only the
                // narrow (cores, cores+cores/4] band — wider tails (e.g. numMB=26 on 16) quantize fine
                // and shrinking mc there over-subscribes the shared B panel (L3 pressure → regression).
                else if (s_waveMc && mcFromAutotune > 2 * mr)
                {
                    int tailBand = Math.Max(1, physicalCores / 4);
                    if (numMBwide > physicalCores && numMBwide <= physicalCores + tailBand)
                    {
                        int targetMc = Math.Max(2 * mr, (m + 2 * physicalCores - 1) / (2 * physicalCores));
                        targetMc = ((targetMc + mr - 1) / mr) * mr; // round up to a whole mr tile
                        if (targetMc < mcFromAutotune) mcFromAutotune = targetMc;
                    }
                }
            }
        }

        // #653 cache-blocking sweep hook: env overrides applied last, so a sweep can probe the
        // cache-residency-optimal (Mc, Nc, Kc) directly. Rounded to the micro-tile so the packed
        // panels stay tile-aligned. Effective-PackBoth only (the path the forward GEMM runs).
        if (effectivePackBoth && (s_envMc > 0 || s_envNc > 0 || s_envKc > 0))
        {
            if (s_envMc > 0) mcFromAutotune = ((s_envMc + mr - 1) / mr) * mr;
            if (s_envNc > 0) ncFromAutotune = Math.Min(((s_envNc + nr - 1) / nr) * nr, ((n + nr - 1) / nr) * nr);
            kcFromAutotune = ResolvePanelDepth(kcFromAutotune, k);
        }

        switch (strategy)
        {
            case PackingMode.ForcePackBoth:
                PackBothStrategy.Run<T>(
                    a, lda, transA,
                    b, ldb, transB,
                    c, ldc,
                    m, n, k,
                    mc: mcFromAutotune, nc: ncFromAutotune, kc: kcFromAutotune,
                    mr: mr, nr: nr,
                    options);
                break;
            case PackingMode.ForcePackAOnly:
                {
                    // Sub-D D.3 (FP32) + Sub-D2 (FP64): use AVX2 strided-B kernel
                    // when shape aligns to the tile width. Respect PickMicrokernelTile's
                    // mode-based selection (Fast → 6×8, Deterministic → 4×8 for FP64).
                    //   FP32 — Avx2Fp32_8x8: Mr=8, Nr=8 → requires m%8==0, n%8==0
                    //   FP64 — mode-gated: (6,8) Fast or (4,8) Deterministic → requires m%(6or4)==0, n%8==0
                    int paoMr = 4, paoNr = 4;
                    // AVX-only hosts pre-pack A at the same 8x8 tile (PickMicrokernelTile), so they take it here too:
                    // on 4x4 the handle's PackMr would not match and every call would repack A.
                    if (typeof(T) == typeof(float)
                        && (Avx2Fp32_8x8.IsSupported || AvxFp32_8x8.IsSupported)
                        && m % 8 == 0 && n % 8 == 0)
                    {
                        paoMr = 8;
                        paoNr = 8;
                    }
                    else if (typeof(T) == typeof(double))
                    {
                        // Query PickMicrokernelTile to respect Fast/Deterministic mode.
                        var (tileMr, tileNr) = PickMicrokernelTile<T>(deterministic);
                        if (tileMr == 6 && tileNr == 8 && Avx2Fp64_6x8.IsSupported
                            && m % 6 == 0 && n % 8 == 0)
                        {
                            paoMr = 6;
                            paoNr = 8;
                        }
                        else if (Avx2Fp64_4x8.IsSupported
                            && m % 4 == 0 && n % 8 == 0)
                        {
                            paoMr = 4;
                            paoNr = 8;
                        }
                    }
                    PackAOnlyStrategy.Run<T>(
                        a, lda, transA,
                        b, ldb,
                        c, ldc,
                        m, n, k,
                        mc: mcFromAutotune, kc: kcFromAutotune,
                        mr: paoMr, nr: paoNr,
                        options);
                }
                break;
            case PackingMode.ForceStreaming:
                // Streaming dispatches AVX2 internally — no Mr/Nr tiling parameter.
                StreamingStrategy.Run<T>(
                    a, lda, transA,
                    b, ldb, transB,
                    c, ldc,
                    m, n, k,
                    in options);
                break;
            case PackingMode.DisableAutotune:
                throw new InvalidOperationException("A DisableAutotune request is resolved to its default strategy above.");
            case PackingMode.Auto:
                throw new InvalidOperationException("Dispatcher.SelectStrategy should never return Auto.");
            default:
                throw new NotSupportedException($"Unknown PackingMode: {strategy}");
        }

        // Apply fused epilogue chain (post-pass). Fast-path when no stages are active.
        // Copy epilogue to a local so we can pass it by-ref (ref structs cannot be passed
        // in from a property of another in ref struct directly).
        var epilogue = options.Epilogue;
        EpilogueChain.Apply<T>(c, ldc, m, n, in epilogue);
    }

    /// <summary>
    /// The current first-party evolution protocol measures the unadorned default GEMM call context.
    /// Do not replay that evidence into paths whose workspace, prepack, epilogue, or explicit controls
    /// can change the executed algorithm or timed work.
    /// </summary>
    internal static bool IsEvolutionReplayEligible<T>(in BlasOptions<T> options)
        where T : unmanaged
    {
        var epilogue = options.Epilogue;
        return options.PackingMode == PackingMode.Auto &&
            options.Workspace.IsEmpty &&
            options.PackedA is null &&
            options.PackedB is null &&
            options.NumThreads == 0 &&
            options.ParallelismAxis is null &&
            options.Mc == 0 &&
            options.Nc == 0 &&
            options.Kc == 0 &&
            options.AutotuneKey == 0 &&
            options.MaxJitCacheBytes == 0 &&
            !options.BetaZero &&
            EpilogueFlagsCompute.Compute(in epilogue) == EpilogueFlags.None;
    }

    /// <summary>
    /// Returns whether a small default GEMM cannot form even one complete SIMD output tile and should therefore
    /// skip dispatcher work before reaching the same Streaming fallback. Product alone is insufficient: an aligned
    /// 16x16 output can profit from the packed microkernel even when its total work is below the old threshold.
    /// </summary>
    internal static bool IsTinyShapeBypassEligible<T>(
        int m,
        int n,
        int k,
        in BlasOptions<T> options,
        bool deterministic)
        where T : unmanaged
    {
        if ((long)m * n * k > TinyShapeWorkThreshold ||
            options.PackingMode != PackingMode.Auto ||
            options.PackedA is not null ||
            options.PackedB is not null)
        {
            return false;
        }

        (int mr, int nr) = PickMicrokernelTile<T>(deterministic);
        return m < mr || n < nr;
    }

    /// <summary>
    /// Pre-pack the A matrix into BLIS vpanel layout, returning a handle
    /// that subsequent <see cref="Gemm{T}"/> calls can reuse via
    /// <see cref="BlasOptions{T}.PackedA"/>. Eliminates the pack step on
    /// every iteration of a training loop (PyTorch CPU re-packs every call;
    /// this is the PyTorch-surpassing feature).
    ///
    /// <para>
    /// Call <see cref="WeightPackHandle.MarkDirty"/> after mutating the
    /// underlying weight tensor (e.g., from an optimizer step); the next
    /// Gemm call will re-pack before use.
    /// </para>
    /// </summary>
    /// <typeparam name="T">Element type. Must be float or double.</typeparam>
    /// <param name="a">Source A buffer, length depends on lda × M or lda × K (depending on transA).</param>
    /// <param name="lda">Leading dimension of A.</param>
    /// <param name="transA">True if A is stored as A^T.</param>
    /// <param name="m">Logical M dimension (rows of op(A)).</param>
    /// <param name="k">Logical K dimension (cols of op(A)).</param>
    /// <param name="options">Options — currently used for <see cref="BlasOptions{T}.PackingMode"/> selection.</param>
    [MethodImpl(Hot)]
    public static WeightPackHandle PrePackA<T>(
        ReadOnlySpan<T> a, int lda, bool transA,
        int m, int k,
        in BlasOptions<T> options = default) where T : unmanaged
    {
        var (mr, _) = PickMicrokernelTilePrePack<T>();

        // Sub-E (#373): multi-panel pre-pack. Pack the entire weight into
        // (numIcBlocks × numPcBlocks) tiles, each of size Mc × Kc. Strategies
        // index by (ic/Mc, pc/Kc) at runtime via the new MultiPanelStride
        // metadata on the handle.
        //
        // Tile dimensions MUST match the autotuner's FallbackToHeuristic
        // defaults so the override at BlasManaged.Gemm (search "TileMc") sees
        // the same (Mc, Kc) the live-pack path would have used — otherwise
        // pre-pack forces a smaller block size on the consume path, multiplying
        // the inner-loop iteration count and producing a NET SLOWDOWN. Sub-Q
        // (#407) upgraded the autotune defaults to BLIS-style (128, 512, 256);
        // PrePackA's contract is "give the consume path identical tiling to
        // what live-pack would have produced" so we mirror those defaults.
        int mc = Math.Min(128, m);
        int kc = Math.Min(512, k); // sync with FallbackToHeuristic Kc=512 (b373b9d) — else pre-pack tiles at a smaller K-panel than live-pack and the consume path slows down
        // Round mc UP to a multiple of mr (microkernel row tile height) so the
        // packed-byte layout matches what ScalarPack.PackA / Avx2Pack.PackA
        // expects. CodeRabbit #402: the previous gated form (`if (mc < m ...`)
        // skipped tiny-panel cases where Math.Min(128, m) made mc start equal
        // to m, leaving mc unaligned to mr. Concrete repro: m=2, mr=4 →
        // mc=Min(128,2)=2, mc<m is false, mc>m is false, no round-up runs and
        // tileBytes is sized for 2 rows instead of the mr-aligned padded
        // stripe the packer reads. Unconditional round-up handles both
        // "smaller than full tile" (mc=m < 128) and "edge of full tile"
        // (mc=128 already mr-aligned) consistently.
        if ((mc % mr) != 0) mc = ((mc + mr - 1) / mr) * mr;
        if (kc > k) kc = k;
        if (mc <= 0)
            throw new ArgumentException($"M={m} smaller than microkernel Mr={mr}; pre-pack not supported.", nameof(m));

        int numIcBlocks = (m + mc - 1) / mc;
        int numPcBlocks = (k + kc - 1) / kc;
        int elemSize = Marshal.SizeOf<T>();
        // PR #402 CodeRabbit fix: guard against int overflow on large shapes.
        // mc * kc * elemSize alone can hit ~32 MB for double/64×64; multiplied
        // by numIcBlocks × numPcBlocks for a 100k×100k pre-pack the product
        // overflows int.MaxValue silently and produces an invalid alloc size.
        long tileBytes64 = (long)mc * kc * elemSize;
        long packedBytes64 = (long)numIcBlocks * numPcBlocks * tileBytes64;
        if (tileBytes64 <= 0 || tileBytes64 > int.MaxValue
            || packedBytes64 <= 0 || packedBytes64 > int.MaxValue)
        {
            throw new ArgumentOutOfRangeException(nameof(k),
                $"Packed buffer size ({packedBytes64} bytes) exceeds supported limits " +
                $"for m={m} k={k} mc={mc} kc={kc} elemSize={elemSize}.");
        }
        int tileBytes = (int)tileBytes64;
        int packedBytes = (int)packedBytes64;

        var key = (mc, kc, transA, options.PackingMode, typeof(T));
        var handle = WeightPackCache.Allocate(packedBytes, key, isForA: true);
        handle.FullM = m;
        handle.FullK = k;
        handle.TileMc = mc;
        handle.TileKc = kc;
        handle.NumIcBlocks = numIcBlocks;
        handle.NumPcBlocks = numPcBlocks;
        handle.MultiPanelStride = tileBytes;
        // Record the microkernel row tile the panel stripes are interleaved with —
        // consumers must run the SAME mr or fall back to live packing (see
        // WeightPackHandle.PackMr).
        handle.PackMr = mr;
        BlasManagedStatsTracker.AddPackCacheBytes(packedBytes);

        // Snapshot Version BEFORE packing so a concurrent MarkDirty doesn't
        // race the post-pack MarkCacheCurrent and mark stale data current.
        long packedVersion = Interlocked.Read(ref handle.Version);

        // Pack each (icIdx, pcIdx) tile at its offset in the multi-panel buffer.
        for (int icIdx = 0; icIdx < numIcBlocks; icIdx++)
        {
            int ic = icIdx * mc;
            int effectiveMc = Math.Min(mc, m - ic);
            for (int pcIdx = 0; pcIdx < numPcBlocks; pcIdx++)
            {
                int pc = pcIdx * kc;
                int effectiveKc = Math.Min(kc, k - pc);

                int tileOffsetBytes = (icIdx * numPcBlocks + pcIdx) * tileBytes;
                int aSliceOffset = transA ? pc * lda + ic : ic * lda + pc;

                if (typeof(T) == typeof(double))
                {
                    var packedSpan = MemoryMarshal.Cast<byte, double>(
                        handle.PackedBuffer.AsSpan(tileOffsetBytes, tileBytes));
                    ScalarPack.PackA<double>(
                        MemoryMarshal.Cast<T, double>(a).Slice(aSliceOffset),
                        lda, transA,
                        packedSpan, effectiveMc, effectiveKc, mr);
                }
                else if (typeof(T) == typeof(float))
                {
                    var packedSpan = MemoryMarshal.Cast<byte, float>(
                        handle.PackedBuffer.AsSpan(tileOffsetBytes, tileBytes));
                    ScalarPack.PackA<float>(
                        MemoryMarshal.Cast<T, float>(a).Slice(aSliceOffset),
                        lda, transA,
                        packedSpan, effectiveMc, effectiveKc, mr);
                }
                else
                {
                    throw new NotSupportedException($"PrePackA does not support T={typeof(T).Name}.");
                }
            }
        }

        WeightPackCache.MarkCacheCurrent(handle, packedVersion);
        return handle;
    }

    /// <summary>
    /// Pre-pack the B matrix into BLIS stripe layout. See <see cref="PrePackA{T}"/>
    /// for the broader rationale.
    /// </summary>
    /// <typeparam name="T">Element type. Must be float or double.</typeparam>
    /// <param name="b">Source B buffer, length depends on ldb × K or ldb × N (depending on transB).</param>
    /// <param name="ldb">Leading dimension of B.</param>
    /// <param name="transB">True if B is stored as B^T.</param>
    /// <param name="k">Logical K dimension (rows of op(B)).</param>
    /// <param name="n">Logical N dimension (cols of op(B)).</param>
    /// <param name="options">Options — currently used for <see cref="BlasOptions{T}.PackingMode"/> selection.</param>
    [MethodImpl(Hot)]
    public static WeightPackHandle PrePackB<T>(
        ReadOnlySpan<T> b, int ldb, bool transB,
        int k, int n,
        in BlasOptions<T> options = default) where T : unmanaged
    {
        var (_, nr) = PickMicrokernelTilePrePack<T>();

        // Sub-E (#373): multi-panel pre-pack — see PrePackA above. Tile sizes
        // MUST match the autotuner's FallbackToHeuristic defaults (Sub-Q #407
        // upgraded these to BLIS-style Nc=512, Kc=256). The consume-path
        // override at BlasManaged.Gemm (search "TileMc") replaces the
        // autotune-picked Nc/Kc with the handle's TileMc/TileKc — so any
        // mismatch forces a smaller block size and hurts the GEMM (regression
        // was 0.35× speedup on FFN_128×768×768: pre-pack forced 64×64 tiles
        // = 6× more inner-loop iterations + far worse cache reuse than the
        // 512×256 live-pack baseline).
        int nc = Math.Min(512, n);
        int kc = Math.Min(512, k); // sync with FallbackToHeuristic Kc=512 (b373b9d) — else pre-pack tiles at a smaller K-panel than live-pack and the consume path slows down
        // Round nc UP to a multiple of nr (microkernel column tile width) — the
        // packed-buffer layout in ScalarPack.PackB / Avx2Pack.PackB always
        // writes ceil(nc / nr) * nr columns per Kc row, zero-padding the tail
        // stripe. Pre-fix the code below clamped nc back DOWN to n when n < nr,
        // so a [k×n] PrePackB with n=2 nr=4 would size the tile as kc*n*sizeof(T)
        // but ScalarPack.PackB would still write kc*nr*sizeof(T) (one full
        // zero-padded stripe), producing an IndexOutOfRangeException in the
        // packed-buffer span. Keep nc aligned UP and let effectiveNc bound the
        // logical read range in the per-tile inner loop.
        // CodeRabbit #402: unconditional round-up (same rationale as PrePackA
        // above). The previous gated form skipped tiny-panel cases where
        // Math.Min(512, n) made nc == n on a value already smaller than nr.
        if ((nc % nr) != 0) nc = ((nc + nr - 1) / nr) * nr;
        if (kc > k) kc = k;
        if (nc <= 0)
            throw new ArgumentException($"N={n} smaller than microkernel Nr={nr}; pre-pack not supported.", nameof(n));

        int numJcBlocks = (n + nc - 1) / nc;
        int numPcBlocks = (k + kc - 1) / kc;
        int elemSize = Marshal.SizeOf<T>();
        // PR #402 CodeRabbit fix: same int-overflow guard as PrePackA.
        long tileBytes64 = (long)kc * nc * elemSize;
        long packedBytes64 = (long)numJcBlocks * numPcBlocks * tileBytes64;
        if (tileBytes64 <= 0 || tileBytes64 > int.MaxValue
            || packedBytes64 <= 0 || packedBytes64 > int.MaxValue)
        {
            throw new ArgumentOutOfRangeException(nameof(n),
                $"Packed buffer size ({packedBytes64} bytes) exceeds supported limits " +
                $"for k={k} n={n} kc={kc} nc={nc} elemSize={elemSize}.");
        }
        int tileBytes = (int)tileBytes64;
        int packedBytes = (int)packedBytes64;

        var key = (nc, kc, transB, options.PackingMode, typeof(T));
        var handle = WeightPackCache.Allocate(packedBytes, key, isForA: false);
        handle.FullM = n;          // B-side: store n in FullM slot
        handle.FullK = k;
        handle.TileMc = nc;        // B-side: store nc in TileMc slot
        handle.TileKc = kc;
        handle.NumIcBlocks = numJcBlocks;  // B-side: jc-blocks live in NumIcBlocks slot
        handle.NumPcBlocks = numPcBlocks;
        handle.MultiPanelStride = tileBytes;
        // Record the microkernel column tile the panel stripes are interleaved
        // with — consumers must run the SAME nr or fall back to live packing (see
        // WeightPackHandle.PackNr).
        handle.PackNr = nr;
        BlasManagedStatsTracker.AddPackCacheBytes(packedBytes);

        long packedVersion = Interlocked.Read(ref handle.Version);

        for (int jcIdx = 0; jcIdx < numJcBlocks; jcIdx++)
        {
            int jc = jcIdx * nc;
            int effectiveNc = Math.Min(nc, n - jc);
            for (int pcIdx = 0; pcIdx < numPcBlocks; pcIdx++)
            {
                int pc = pcIdx * kc;
                int effectiveKc = Math.Min(kc, k - pc);

                int tileOffsetBytes = (jcIdx * numPcBlocks + pcIdx) * tileBytes;
                int bSliceOffset = transB ? jc * ldb + pc : pc * ldb + jc;

                if (typeof(T) == typeof(double))
                {
                    var packedSpan = MemoryMarshal.Cast<byte, double>(
                        handle.PackedBuffer.AsSpan(tileOffsetBytes, tileBytes));
                    ScalarPack.PackB<double>(
                        MemoryMarshal.Cast<T, double>(b).Slice(bSliceOffset),
                        ldb, transB,
                        packedSpan, effectiveNc, effectiveKc, nr);
                }
                else if (typeof(T) == typeof(float))
                {
                    var packedSpan = MemoryMarshal.Cast<byte, float>(
                        handle.PackedBuffer.AsSpan(tileOffsetBytes, tileBytes));
                    ScalarPack.PackB<float>(
                        MemoryMarshal.Cast<T, float>(b).Slice(bSliceOffset),
                        ldb, transB,
                        packedSpan, effectiveNc, effectiveKc, nr);
                }
                else
                {
                    throw new NotSupportedException($"PrePackB does not support T={typeof(T).Name}.");
                }
            }
        }

        WeightPackCache.MarkCacheCurrent(handle, packedVersion);
        return handle;
    }

    /// <summary>
    /// Returns a snapshot of process-wide BlasManaged diagnostic counters
    /// (autotune hits/misses, JIT cache stats, weight pre-pack cache stats).
    /// </summary>
    public static BlasManagedStats GetStats() => BlasManagedStatsTracker.Snapshot();

    /// <summary>
    /// Reset diagnostic counters AND clear in-memory caches. The on-disk
    /// autotune cache persists across calls — this clears the counters only.
    /// </summary>
    public static void ClearCaches()
    {
        BlasManagedStatsTracker.Reset();
        JittedKernelCache.Clear();
        JitGemmGenerator.ClearCache(); // release retained executable JIT-GEMM kernels (#475)
        BlasManagedAutotune.ClearStrategyMemo(); // in-memory strategy memo (#375 G13)
        // Future: clear weight pre-pack cache entries that are still in memory.
    }

    /// <summary>A/B switch (AIDOTNET_AVX512_GEMM_TILE=0): AVX-512 hosts pack for the AVX2 tiles instead of 16x16.</summary>
    internal static bool s_avx512Fp32Tile => BlasGemmOptions.Avx512GemmTile;

    /// <summary>
    /// Pick the microkernel (mr, nr) tile widths based on element type and
    /// runtime SIMD availability. The selection follows a four-tier hierarchy
    /// — AVX-512 → AVX2 → Neon → scalar — so the widest available vector ISA
    /// is used. On any host only one of {AVX-512, AVX2, Neon} can be active:
    /// AVX paths are x64-only; Neon is ARM64-only.
    /// <list type="bullet">
    ///   <item>FP64: (8, 16) AVX-512 → (4, 8) AVX2 → (4, 4) Neon or scalar.</item>
    ///   <item>FP32: (16, 16) AVX-512 → (8, 8) AVX2 → (8, 4) Neon → (4, 4) scalar.</item>
    /// </list>
    /// For FP64 the Neon tile (Mr=4, Nr=4) is identical to the scalar tile, so
    /// no new branch is needed — <see cref="PackBothStrategy"/> picks between
    /// <see cref="NeonFp64_4x4"/> and <see cref="ScalarFp64_4x4"/> at dispatch time.
    /// For FP32 the Neon tile (Mr=8, Nr=4) differs from scalar (4, 4) so it
    /// requires its own branch here.
    /// This selection drives the layout of packed-A and packed-B, so it must
    /// match the microkernel the strategy ultimately dispatches to.
    /// </summary>
    private static (int Mr, int Nr) PickMicrokernelTile<T>() where T : unmanaged =>
        PickMicrokernelTile<T>(Helpers.BlasProvider.IsDeterministicMode);

    private static bool UsesPackBothBlocking(PackingMode strategy, PackingMode requested) =>
        strategy == PackingMode.ForcePackBoth
        && (requested != PackingMode.DisableAutotune || s_forwardPackBothBlocking);

    private static int ResolvePanelDepth(int computed, int k)
    {
        int depth = s_envKc;
        return depth > 0 ? Math.Min(depth, k) : computed;
    }

    // Both scalar and portable 4x4 FP32 kernels accumulate in double. Vector<T>
    // acceleration alone does not identify the selected GEMM implementation
    // (in particular on .NET Framework). Null denotes a native FP32 reduction.
    // A zero depth means the streaming path rounds only after the complete dot.
    internal static (int Rows, int Columns, int Depth)? WideProjectionPanels(int m, int k, int n)
    {
        var (mr, nr) = PickMicrokernelTile<float>();
        if (mr != 4 || nr != 4) return null;
        var strategy = Dispatcher.SelectStrategy<float>(m, n, k, default);
        if (strategy == PackingMode.ForceStreaming) return (0, 0, 0);
        int rows = m - m % mr;
        int columns = n - n % nr;
        if (rows == 0 || columns == 0) return (0, 0, 0);
        // Gemm pins the resolved strategy when recursing on an aligned interior.
        // A fully aligned forward product retains its DisableAutotune request.
        var request = rows == m && columns == n ? PackingMode.DisableAutotune : strategy;
        var panels = AutotuneDispatcher.Decide<float>(rows, columns, k, false, false,
            mr, nr, Environment.ProcessorCount, Helpers.BlasProvider.IsDeterministicMode,
            false, request);
        int depth = UsesPackBothBlocking(strategy, request)
            ? ResolvePanelDepth(panels.Kc, k)
            : panels.Kc;
        return (rows, columns, depth);
    }

    private static (int Mr, int Nr) PickMicrokernelTile<T>(bool deterministic) where T : unmanaged
    {
        if (typeof(T) == typeof(double))
        {
            if (Avx512Fp64_8x16.IsSupported) return (8, 16);
            // #409 S.4: the higher-arithmetic-intensity 6×8 FP64 kernel (1.5 FMA/load,
            // ~82% of peak vs the 4×8's 1.33 / ~75%) is used in FAST (non-deterministic)
            // mode only — the FP64 analog of the S.3 FP32 6×16 win. Deterministic mode
            // keeps 4×8 because 6×8's different reduction order (plain K-loop vs the 4×8's
            // unroll-4) would break the bit-exact invariant the Streaming bypass /
            // serial-vs-parallel paths assert (acceptable only where Fast mode is set).
            if (!deterministic && Avx2Fp64_6x8.IsSupported) return (6, 8);
            if (Avx2Fp64_4x8.IsSupported) return (4, 8);
            // Neon FP64 uses (4, 4) — same as scalar; DispatchMicrokernel picks the right kernel.
            return (4, 4);
        }
        if (typeof(T) == typeof(float))
        {
            if (Avx512Fp32_16x16.IsSupported && s_avx512Fp32Tile) return (16, 16);
            // #409 S.3: the higher-arithmetic-intensity 6×16 kernel (1.5 FMA/load, ~66% of
            // peak vs the load-bound 8×8's ~0.89 / ~49-59%) is used in FAST (non-deterministic)
            // mode only. Deterministic mode keeps 8×8 because 6×16's Mr=6 leaves an M-tail on
            // most shapes that gets computed by Streaming, and 6×16's interior bits do NOT match
            // Streaming's (8×8's DO) — so when the parallel M-split shifts the interior/tail
            // boundary, a row flips between 6×16 and Streaming and the output stops being
            // bit-identical across thread counts (verified: 6×16 fails 4 bit-exact tests, incl.
            // DeterministicParallelGemmContractTests at m=16). Acceptable only in Fast mode.
            if (Avx2Fp32_6x16.IsSupported) return (6, 16);   // now deterministic too — see gate fix in Gemm
            if (Avx2Fp32_8x8.IsSupported) return (8, 8);
            // AVX without AVX2/FMA (or DOTNET_EnableAVX2=0): the same 8x8 tile with multiply + add.
            if (AvxFp32_8x8.IsSupported) return (8, 8);
            if (NeonFp32_8x4.IsSupported) return (8, 4);
            return (4, 4);
        }
        return (4, 4);
    }

    internal static (int Mr, int Nr) GetEvolutionTuningTile<T>(
        PackingMode packingMode,
        bool deterministic)
        where T : unmanaged
    {
        var tile = PickMicrokernelTile<T>(deterministic);
        if (packingMode == PackingMode.ForcePackAOnly && typeof(T) == typeof(float)
            && tile.Mr == 6 && Avx2Fp32_8x8.IsSupported)
        {
            return (8, 8);
        }
        return tile;
    }

    /// <summary>
    /// Tile selection for the PRE-PACK path (<see cref="PrePackA{T}"/> / <see cref="PrePackB{T}"/>
    /// and the consume side when a pre-packed handle is supplied). FP32 AVX2 stays on the legacy
    /// 8×8 tile regardless of Fast/Deterministic mode: a pre-packed handle's pack-time and
    /// consume-time tiles MUST agree, and the multi-panel byte layout + offset math are validated
    /// for 8×8. #409's 6×16 applies only to the live (non-pre-packed) Fast-mode path.
    /// </summary>
    private static (int Mr, int Nr) PickMicrokernelTilePrePack<T>() where T : unmanaged
    {
        if (typeof(T) == typeof(float)
            && !(Avx512Fp32_16x16.IsSupported && s_avx512Fp32Tile)   // AVX-512 FP32 already uses 16×16 (unchanged)
            && Avx2Fp32_8x8.IsSupported)
            return (8, 8);
        // #409 S.4: FP64 pre-pack stays on the legacy 4×8 tile regardless of Fast/
        // Deterministic mode — a pre-packed handle's pack-time and consume-time tiles MUST
        // agree, and the byte layout + offset math are validated for 4×8. The 6×8 applies
        // only to the live (non-pre-packed) Fast-mode path.
        if (typeof(T) == typeof(double)
            && !Avx512Fp64_8x16.IsSupported   // AVX-512 FP64 already uses 8×16 (unchanged)
            && Avx2Fp64_4x8.IsSupported)
            return (4, 8);
        return PickMicrokernelTile<T>();
    }
}
