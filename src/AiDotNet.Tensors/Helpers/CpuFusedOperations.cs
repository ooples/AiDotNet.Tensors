#pragma warning disable CS0618 // SimdGemm.Sgemm (no-trans shim) is [Obsolete] — pending migration to BlasManaged.Gemm<T> in a later K task.
using System;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Engines.Simd;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Provides SIMD-optimized fused CPU operations that combine multiple operations
/// into single-pass algorithms for better cache efficiency and reduced memory allocation.
/// </summary>
/// <remarks>
/// <para>
/// Unlike GPU fused operations which primarily eliminate kernel launch overhead, CPU fused
/// operations provide performance benefits through:
/// <list type="bullet">
/// <item>Cache locality: Processing data in a single pass keeps it in L1/L2 cache</item>
/// <item>Reduced allocations: No intermediate tensors needed between operations</item>
/// <item>SIMD vectorization: Uses TensorPrimitives for hardware-accelerated operations</item>
/// <item>Tiling: Cache-efficient blocking for large matrix operations</item>
/// </list>
/// </para>
/// <para>
/// <b>Performance Characteristics:</b>
/// <list type="bullet">
/// <item>FusedGemmBiasActivation: 20-40% faster than separate operations</item>
/// <item>FusedLayerNorm: 30-50% faster due to single-pass mean/variance calculation</item>
/// <item>FusedResidualLayerNorm: 40-60% faster for Transformer blocks</item>
/// </list>
/// </para>
/// </remarks>
public static class CpuFusedOperations
{
    // Threshold for parallelization (number of elements)
    private const int PARALLEL_THRESHOLD = 4096;

    // The fewest rows ApplyBiasActivationInPlace splits across threads: it parallelizes by row, so a matrix with fewer
    // rows than this runs serially whatever its element count.
    private const int MinParallelRows = 4;

    #region Fused GEMM + Bias + Activation (Float Arrays)

    /// <summary>
    /// Performs fused GEMM + Bias + ReLU: output = ReLU(A * B + bias).
    /// Single-pass operation with cache-efficient processing.
    /// </summary>
    /// <param name="A">Input matrix (M x K), row-major.</param>
    /// <param name="B">Weight matrix (K x N), row-major.</param>
    /// <param name="bias">Bias vector (N elements), or null.</param>
    /// <param name="output">Output matrix (M x N), row-major.</param>
    /// <param name="M">Number of rows in A.</param>
    /// <param name="N">Number of columns in B.</param>
    /// <param name="K">Shared dimension (columns of A, rows of B).</param>
    public static void FusedGemmBiasRelu(
        float[] A,
        float[] B,
        float[]? bias,
        float[] output,
        int M, int N, int K)
    {
        FusedGemmBiasActivation(A, B, bias, output, M, N, K, FusedActivationType.ReLU);
    }

    /// <summary>
    /// Performs fused GEMM + Bias + GELU: output = GELU(A * B + bias).
    /// Uses the fast tanh approximation for GELU.
    /// </summary>
    public static void FusedGemmBiasGelu(
        float[] A,
        float[] B,
        float[]? bias,
        float[] output,
        int M, int N, int K)
    {
        FusedGemmBiasActivation(A, B, bias, output, M, N, K, FusedActivationType.GELU);
    }

    /// <summary>
    /// Performs fused GEMM + Bias + Sigmoid: output = Sigmoid(A * B + bias).
    /// </summary>
    public static void FusedGemmBiasSigmoid(
        float[] A,
        float[] B,
        float[]? bias,
        float[] output,
        int M, int N, int K)
    {
        FusedGemmBiasActivation(A, B, bias, output, M, N, K, FusedActivationType.Sigmoid);
    }

    /// <summary>
    /// Performs fused GEMM + Bias + Tanh: output = Tanh(A * B + bias).
    /// </summary>
    public static void FusedGemmBiasTanh(
        float[] A,
        float[] B,
        float[]? bias,
        float[] output,
        int M, int N, int K)
    {
        FusedGemmBiasActivation(A, B, bias, output, M, N, K, FusedActivationType.Tanh);
    }

    /// <summary>
    /// Performs fused GEMM + Bias + Activation with configurable activation function.
    /// Uses cache-efficient tiling for large matrices.
    /// </summary>
    /// <param name="A">Input matrix (M x K), row-major.</param>
    /// <param name="B">Weight matrix (K x N), row-major.</param>
    /// <param name="bias">Bias vector (N elements), or null for no bias.</param>
    /// <param name="output">Output matrix (M x N), row-major.</param>
    /// <param name="M">Number of rows in A (batch size).</param>
    /// <param name="N">Number of columns in B (output features).</param>
    /// <param name="K">Shared dimension (input features).</param>
    /// <param name="activation">Activation function to apply.</param>
    /// <param name="activationParams">Optional parametric-activation settings
    /// (LeakyReLU/RReLU slope, ELU/CELU/ThresholdedReLU/ScaledTanh params). Null
    /// uses each activation's default.</param>
    public static void FusedGemmBiasActivation(
        float[] A,
        float[] B,
        float[]? bias,
        float[] output,
        int M, int N, int K,
        FusedActivationType activation,
        FusedActivationParams? activationParams = null)
    {
        if (A.Length < M * K)
            throw new ArgumentException($"A must have at least {M * K} elements", nameof(A));
        if (B.Length < K * N)
            throw new ArgumentException($"B must have at least {K * N} elements", nameof(B));
        if (output.Length < M * N)
            throw new ArgumentException($"output must have at least {M * N} elements", nameof(output));
        if (bias != null && bias.Length < N)
            throw new ArgumentException($"bias must have at least {N} elements", nameof(bias));

        FusedGemmBiasActivationUnchecked(A, B, bias, output, M, N, K, activation, activationParams: activationParams);
    }

    // Small/medium-M cutover for routing the fused GEMM through the packed managed
    // kernel instead of native TryGemm (mirrors CpuEngine.TensorMatMul2D). At/below
    // this M the managed kernel wins; above it native BLAS's raw throughput wins.
    private const int SmallMGemmCutover = 1024;

    internal static void FusedGemmBiasActivationUnchecked(
        [ReadOnlyOperand] float[] A,
        [ReadOnlyOperand] float[] B,
        [ReadOnlyOperand] float[]? bias,
        float[] output,
        int M, int N, int K,
        FusedActivationType activation,
        bool allowCachedB = true,
        FusedActivationParams? activationParams = null)
    {
        // Small/medium-M fast path: at small M (the batch dimension, e.g. training/
        // inference at batch 64) native BLAS leaves cores idle and pays worker-pool
        // dispatch overhead — the packed managed kernel is 2-5.8x faster and clears
        // 75 GFLOP/s for M up to the cutover (profiled; min-of-N on a noisy rig).
        // Route here BEFORE TryGemm so the small-M GEMM doesn't fall into the slow
        // native path. Above the cutover, native BLAS's raw throughput wins (below).
        //   * allowCachedB (inference, frozen weights): identity-cached pre-pack.
        //   * else (training, weights mutated in place by optimizer.Step): pack-fresh
        //     SimdGemm.Sgemm — re-packs B every call so it correctly sees the update
        //     (the cached kernel would serve a stale pack → wrong gradients).
        // Small-K panel kernel first: it reads B as passed (no identity cache), so it serves training plans, whose
        // weights the optimizer rewrites in place, as well as inference. A training plan's [2048,64]x[64,64]
        // projection went through BlasProvider at 152-700 µs depending on the thread cap vs 47 µs here (3990X).
        if (SimdGemm.TryJitSmallK(A.AsSpan(0, M * K), B.AsSpan(0, K * N), output.AsSpan(0, M * N), M, N, K))
        {
            ApplyBiasActivationInPlace(output, bias, M, N, activation, activationParams);
            return;
        }

        if (M <= SmallMGemmCutover)
        {
            if (allowCachedB)
                SimdGemm.SgemmWithCachedB(A.AsSpan(0, M * K), B, output.AsSpan(0, M * N), M, K, N);
            else if (Engines.BlasManaged.BlasManaged.ThinMDirectServesShape(M, N, K, transA: false, transB: false))
                // Fresh weights each call, M-parallel: [64,784]x[784,512] 162 µs vs 198 for the pack-fresh kernel below.
                Engines.BlasManaged.BlasManaged.Gemm<float>(A.AsSpan(0, M * K), K, false, B.AsSpan(0, K * N), N, false,
                    output.AsSpan(0, M * N), N, M, N, K,
                    new Engines.BlasManaged.BlasOptions<float> { PackingMode = Engines.BlasManaged.PackingMode.DisableAutotune });
            else
                SimdGemm.Sgemm(A.AsSpan(0, M * K), K, false, B.AsSpan(0, K * N), N, false,
                               output.AsSpan(0, M * N), M, K, N);
            ApplyBiasActivationInPlace(output, bias, M, N, activation, activationParams);
            return;
        }

        // Use BLAS for the O(MNK) GEMM, then fuse bias+activation in a cheap O(MN) second pass.
        BlasProvider.Gemm(M, N, K, A, 0, K, B, 0, N, output, 0, N);
        ApplyBiasActivationInPlace(output, bias, M, N, activation, activationParams);
    }

    /// <summary>
    /// Applies bias addition and activation function in-place over the GEMM output.
    /// Single O(MN) pass — cheap compared to the O(MNK) GEMM.
    /// </summary>
    /// <summary>
    /// Channel-wise bias + activation for a NCHW Conv2D output. Bias is [C]
    /// — scalar per channel. Output is [N, C, H, W]. Broadcast: each
    /// output[n, c, :, :] gets bias[c] added then activation applied.
    /// Parallelises across (N × C) "planes"; each worker processes HW
    /// elements with a scalar bias broadcast via Vector256.Create + SIMD add.
    /// </summary>
    [MethodImpl(Hot)]
    internal static void ApplyBiasActivationNCHWInPlace(
        float[] output, [ReadOnlyOperand] float[]? bias,
        int N, int C, int H, int W, FusedActivationType activation)
    {
        bool hasBias = bias != null;
        bool hasActivation = activation != FusedActivationType.None;
        if (!hasBias && !hasActivation) return;

        int hw = H * W;
        int totalPlanes = N * C;

#if NET5_0_OR_GREATER
        // Any plane size: the plane kernel's scalar tail covers planes shorter than a vector. Planes under 8 pixels (2x2
        // late-stage maps) took the serial per-element delegate loop below, a third of a MobileNetV2 b128 epilogue.
        if (Avx.IsSupported && hw >= 1 &&
            (activation == FusedActivationType.None
             || activation == FusedActivationType.ReLU
             || activation == FusedActivationType.ReLU6))
        {
            // A ReLU6 is the ReLU with an upper clamp at 6 in the same pass (MobileNetV2's expansion convolutions); it fell
            // to the generic per-element activation handler, a second and much slower pass over the output.
            bool applyRelu = activation != FusedActivationType.None;
            float upper = activation == FusedActivationType.ReLU6 ? 6f : float.PositiveInfinity;
            // Per-plane work is `hw` elements ≈ hw/8 AVX256 vector ops.
            // For ResNet-style shapes (C=256, hw=14×14=196) per-plane
            // work is ~50 ns — the Parallel.For dispatch + sync cost
            // (~1 µs per task in a contested thread pool) is >>
            // the work it dispatches, and the fused path becomes
            // slower than the unfused (Conv + BroadcastAdd) reference.
            // CI runners with 2-4 vCPUs see this as a 5× regression.
            // Gate parallelism on TOTAL element count: only spin up
            // workers when the work amortises the dispatch overhead.
            // 65536 ≈ 8 µs of SIMD work — a comfortable floor.
            const long ParallelElementThreshold = 65536L;
            long totalElements = (long)totalPlanes * hw;
            if (totalPlanes >= 4 && totalElements >= ParallelElementThreshold)
            {
                CpuParallelSettings.ParallelForOrSerial(0, totalPlanes, totalElements, p =>
                    ApplyNchwPlaneSimd(output, bias, p, C, hw, applyRelu, upper),
                    deterministicSafe: true);   // element-wise per plane: the same values at any thread count
            }
            else
            {
                for (int p = 0; p < totalPlanes; p++)
                    ApplyNchwPlaneSimd(output, bias, p, C, hw, applyRelu, upper);
            }
            return;
        }
#endif

        Func<float, float>? activationFn = hasActivation ? GetFloatActivation(activation) : null;
        for (int n = 0; n < N; n++)
        {
            for (int c = 0; c < C; c++)
            {
                float b = hasBias ? bias![c] : 0f;
                int offset = (n * C + c) * hw;
                for (int i = 0; i < hw; i++)
                {
                    float val = output[offset + i];
                    if (hasBias) val += b;
                    if (activationFn != null) val = activationFn(val);
                    output[offset + i] = val;
                }
            }
        }
    }

#if NET5_0_OR_GREATER
    // ──────────────────────────────────────────────────────────────────────
    // NaN-preserving ReLU primitives.
    //
    // x86 MAXPS / MAXPD / VMAXPS / VMAXPD all return SRC2 when SRC1 is NaN
    // (Intel SDM Vol.2, MAXPD pseudocode). So `Avx.Max(v, vZero)` silently
    // turns every NaN lane into +0.0 — divergent from the scalar fallback
    // `val < 0 ? 0 : val`, where `NaN < 0` is false (ordered) so NaN is
    // preserved. That divergence makes numerical results depend on which
    // CPU SIMD level is active and silently masks invalid activations
    // during training.
    //
    // The compare-and-AndNot form below mirrors the scalar semantics on
    // every SIMD path: build a mask of the strict-negative lanes (NaN
    // gives ordered-false → mask 0), then `(NOT mask) AND v` keeps the
    // bit pattern of v where v >= 0 OR v is NaN, and zeroes lanes where
    // v < 0. NaN bit patterns survive identically.
    // ──────────────────────────────────────────────────────────────────────
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ReluNaNSafeAvx(Vector256<float> v, Vector256<float> vZero)
    {
        var ltZero = Avx.Compare(v, vZero, FloatComparisonMode.OrderedLessThanNonSignaling);
        return Avx.AndNot(ltZero, v);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> ReluNaNSafeAvx(Vector256<double> v, Vector256<double> vZero)
    {
        var ltZero = Avx.Compare(v, vZero, FloatComparisonMode.OrderedLessThanNonSignaling);
        return Avx.AndNot(ltZero, v);
    }

#if NET8_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> ReluNaNSafeAvx512(Vector512<float> v, Vector512<float> vZero)
    {
        var ltZero = Avx512F.CompareLessThan(v, vZero);
        return Avx512F.AndNot(ltZero.AsUInt32(), v.AsUInt32()).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> ReluNaNSafeAvx512(Vector512<double> v, Vector512<double> vZero)
    {
        var ltZero = Avx512F.CompareLessThan(v, vZero);
        return Avx512F.AndNot(ltZero.AsUInt64(), v.AsUInt64()).AsDouble();
    }
#endif

    /// <summary>
    /// SIMD per-(n, c) plane kernel: scalar bias[c] broadcast to vector,
    /// added to each HW position, optional ReLU, in-place store. 32-float
    /// unroll for load-store throughput. Used by ApplyBiasActivationNCHWInPlace.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void ApplyNchwPlaneSimd(
        float[] output, [ReadOnlyOperand] float[]? bias, int planeIdx, int C, int hw, bool applyRelu, float upper)
    {
        // An upper bound (6 for a ReLU6) is applied after the NaN-safe ReLU with the bound as the FIRST min operand:
        // MINPS returns its second operand when either is NaN, so a NaN lane stays NaN, as in the scalar tail.
        bool clampUpper = !float.IsPositiveInfinity(upper);
        int c = planeIdx % C;
        float b = bias is not null ? bias[c] : 0f;
        int offset = planeIdx * hw;
        fixed (float* pOut = &output[offset])
        {
            int j = 0;
            var vZero = Vector256<float>.Zero;
            var vBias = Vector256.Create(b);
            var vUpper = Vector256.Create(upper);

#if NET8_0_OR_GREATER
            if (CpuFeatures.HasAVX512F)
            {
                var vZero512 = Vector512<float>.Zero;
                var vBias512 = Vector512.Create(b);
                var vUpper512 = Vector512.Create(upper);
                int simdLen512 = hw & ~31;
                for (; j < simdLen512; j += 32)
                {
                    var v0 = Avx512F.Add(Avx512F.LoadVector512(pOut + j), vBias512);
                    var v1 = Avx512F.Add(Avx512F.LoadVector512(pOut + j + 16), vBias512);
                    if (applyRelu)
                    {
                        v0 = ReluNaNSafeAvx512(v0, vZero512);
                        v1 = ReluNaNSafeAvx512(v1, vZero512);
                    }
                    if (clampUpper)
                    {
                        v0 = Avx512F.Min(vUpper512, v0);
                        v1 = Avx512F.Min(vUpper512, v1);
                    }
                    Avx512F.Store(pOut + j, v0);
                    Avx512F.Store(pOut + j + 16, v1);
                }
                for (; j + 16 <= hw; j += 16)
                {
                    var v = Avx512F.Add(Avx512F.LoadVector512(pOut + j), vBias512);
                    if (applyRelu) v = ReluNaNSafeAvx512(v, vZero512);
                    if (clampUpper) v = Avx512F.Min(vUpper512, v);
                    Avx512F.Store(pOut + j, v);
                }
                for (; j < hw; j++)
                    pOut[j] = ScalarBiasActivation(pOut[j] + b, applyRelu, upper);
                return;
            }
#endif

            int simdLen = hw & ~31;
            for (; j < simdLen; j += 32)
            {
                var v0 = Avx.Add(Avx.LoadVector256(pOut + j),      vBias);
                var v1 = Avx.Add(Avx.LoadVector256(pOut + j + 8),  vBias);
                var v2 = Avx.Add(Avx.LoadVector256(pOut + j + 16), vBias);
                var v3 = Avx.Add(Avx.LoadVector256(pOut + j + 24), vBias);
                if (applyRelu)
                {
                    v0 = ReluNaNSafeAvx(v0, vZero);
                    v1 = ReluNaNSafeAvx(v1, vZero);
                    v2 = ReluNaNSafeAvx(v2, vZero);
                    v3 = ReluNaNSafeAvx(v3, vZero);
                }
                if (clampUpper)
                {
                    v0 = Avx.Min(vUpper, v0);
                    v1 = Avx.Min(vUpper, v1);
                    v2 = Avx.Min(vUpper, v2);
                    v3 = Avx.Min(vUpper, v3);
                }
                Avx.Store(pOut + j,      v0);
                Avx.Store(pOut + j + 8,  v1);
                Avx.Store(pOut + j + 16, v2);
                Avx.Store(pOut + j + 24, v3);
            }
            for (; j + 8 <= hw; j += 8)
            {
                var v = Avx.Add(Avx.LoadVector256(pOut + j), vBias);
                if (applyRelu) v = ReluNaNSafeAvx(v, vZero);
                if (clampUpper) v = Avx.Min(vUpper, v);
                Avx.Store(pOut + j, v);
            }
            for (; j < hw; j++)
                pOut[j] = ScalarBiasActivation(pOut[j] + b, applyRelu, upper);
        }
    }

    // The scalar tail of a plane: a NaN-preserving ReLU (NaN < 0 is false), then the upper clamp (NaN > upper is false).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ScalarBiasActivation(float val, bool applyRelu, float upper)
    {
        if (applyRelu && val < 0f) val = 0f;
        if (val > upper) val = upper;
        return val;
    }
#endif

    /// <summary>
    /// Double-precision counterpart of <see cref="ApplyBiasActivationNCHWInPlace(float[], float[], int, int, int, int, FusedActivationType)"/>.
    /// Same tiling + parallelisation strategy, but SIMD registers hold 4
    /// doubles (AVX2) or 8 doubles (AVX-512) so the per-lane unroll is
    /// halved. Closes the issue #251 hot path: ResNet50 double-precision
    /// training decomposed Conv+Bias into three engine calls + two
    /// intermediate tensor allocations per conv layer; with this kernel
    /// the bias broadcast folds into a single in-place SIMD pass over
    /// the Conv2D output.
    /// </summary>
    /// <remarks>
    /// The NCHW plane layout makes bias broadcast trivial: for each
    /// (n, c) plane the bias value <c>bias[c]</c> is a scalar that we
    /// broadcast into a SIMD register once, then add against successive
    /// vector loads from the <c>H·W</c> output positions. The
    /// per-plane SIMD helper mirrors <see cref="ApplyNchwPlaneSimd"/>
    /// but with double register widths and no GELU branch (double GELU
    /// isn't currently a bottleneck for the workloads that hit this
    /// path — add it when a concrete request surfaces).
    /// </remarks>
    [MethodImpl(Hot)]
    internal static void ApplyBiasActivationNCHWInPlace(
        double[] output, [ReadOnlyOperand] double[]? bias,
        int N, int C, int H, int W, FusedActivationType activation)
    {
        bool hasBias = bias != null;
        bool hasActivation = activation != FusedActivationType.None;
        if (!hasBias && !hasActivation) return;

        int hw = H * W;
        int totalPlanes = N * C;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && hw >= 4 &&
            (activation == FusedActivationType.None
             || activation == FusedActivationType.ReLU))
        {
            // Same parallel-dispatch threshold rationale as the float
            // overload above. Doubles process half the lanes per AVX
            // register but the dispatch overhead is identical, so the
            // crossover point in element count is roughly the same.
            // Without this gate, ResNet-style [1, 64, 14, 14] inputs
            // (12544 elements) trigger a Parallel.For across 64 tiny
            // tasks and the fused path slows down 5× on CI runners
            // with limited vCPUs vs the unfused (Conv + BroadcastAdd)
            // reference — the exact regression issue #251 introduced
            // this fast path to AVOID.
            const long ParallelElementThreshold = 65536L;
            long totalElements = (long)totalPlanes * hw;
            if (totalPlanes >= 4 && totalElements >= ParallelElementThreshold)
            {
                CpuParallelSettings.ParallelForOrSerial(0, totalPlanes, totalElements, p =>
                    ApplyNchwPlaneSimdDouble(output, bias, p, C, hw, activation == FusedActivationType.ReLU),
                    deterministicSafe: true);   // element-wise per plane: the same values at any thread count
            }
            else
            {
                for (int p = 0; p < totalPlanes; p++)
                    ApplyNchwPlaneSimdDouble(output, bias, p, C, hw, activation == FusedActivationType.ReLU);
            }
            return;
        }
#endif

        // Scalar fallback — every runtime that doesn't hit the SIMD
        // branch (pre-AVX x86, ARM without vectorisation, net471).
        // Resolve the activation delegate once outside the loop so
        // every supported FusedActivationType value works here, not
        // only ReLU. Mirrors the float overload's GetFloatActivation
        // path — same surface, same semantics.
        Func<double, double>? activationFn = hasActivation ? GetDoubleActivation(activation) : null;
        for (int n = 0; n < N; n++)
        {
            for (int c = 0; c < C; c++)
            {
                double b = hasBias ? bias![c] : 0.0;
                int offset = (n * C + c) * hw;
                for (int i = 0; i < hw; i++)
                {
                    double val = output[offset + i];
                    if (hasBias) val += b;
                    if (activationFn != null) val = activationFn(val);
                    output[offset + i] = val;
                }
            }
        }
    }

#if NET5_0_OR_GREATER
    /// <summary>
    /// Per-(n, c) plane kernel for doubles — broadcast bias[c] once,
    /// add to each HW position via AVX/AVX-512, optional ReLU, in-place
    /// store. Mirrors <see cref="ApplyNchwPlaneSimd"/> at half the lane
    /// count (4 doubles per AVX-256 register, 8 per AVX-512).
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void ApplyNchwPlaneSimdDouble(
        double[] output, [ReadOnlyOperand] double[]? bias, int planeIdx, int C, int hw, bool applyRelu)
    {
        int c = planeIdx % C;
        double b = bias is not null ? bias[c] : 0.0;
        int offset = planeIdx * hw;
        fixed (double* pOut = &output[offset])
        {
            int j = 0;
            var vZero = Vector256<double>.Zero;
            var vBias = Vector256.Create(b);

#if NET8_0_OR_GREATER
            if (CpuFeatures.HasAVX512F)
            {
                var vZero512 = Vector512<double>.Zero;
                var vBias512 = Vector512.Create(b);
                int simdLen512 = hw & ~15;
                for (; j < simdLen512; j += 16)
                {
                    var v0 = Avx512F.Add(Avx512F.LoadVector512(pOut + j), vBias512);
                    var v1 = Avx512F.Add(Avx512F.LoadVector512(pOut + j + 8), vBias512);
                    if (applyRelu)
                    {
                        v0 = ReluNaNSafeAvx512(v0, vZero512);
                        v1 = ReluNaNSafeAvx512(v1, vZero512);
                    }
                    Avx512F.Store(pOut + j, v0);
                    Avx512F.Store(pOut + j + 8, v1);
                }
                for (; j + 8 <= hw; j += 8)
                {
                    var v = Avx512F.Add(Avx512F.LoadVector512(pOut + j), vBias512);
                    if (applyRelu) v = ReluNaNSafeAvx512(v, vZero512);
                    Avx512F.Store(pOut + j, v);
                }
                for (; j < hw; j++)
                {
                    double val = pOut[j] + b;
                    pOut[j] = applyRelu && val < 0.0 ? 0.0 : val;
                }
                return;
            }
#endif

            // AVX path — 4 doubles per register, 4× unroll = 16 per block.
            int simdLen = hw & ~15;
            for (; j < simdLen; j += 16)
            {
                var v0 = Avx.Add(Avx.LoadVector256(pOut + j),      vBias);
                var v1 = Avx.Add(Avx.LoadVector256(pOut + j + 4),  vBias);
                var v2 = Avx.Add(Avx.LoadVector256(pOut + j + 8),  vBias);
                var v3 = Avx.Add(Avx.LoadVector256(pOut + j + 12), vBias);
                if (applyRelu)
                {
                    v0 = ReluNaNSafeAvx(v0, vZero);
                    v1 = ReluNaNSafeAvx(v1, vZero);
                    v2 = ReluNaNSafeAvx(v2, vZero);
                    v3 = ReluNaNSafeAvx(v3, vZero);
                }
                Avx.Store(pOut + j,      v0);
                Avx.Store(pOut + j + 4,  v1);
                Avx.Store(pOut + j + 8,  v2);
                Avx.Store(pOut + j + 12, v3);
            }
            for (; j + 4 <= hw; j += 4)
            {
                var v = Avx.Add(Avx.LoadVector256(pOut + j), vBias);
                if (applyRelu) v = ReluNaNSafeAvx(v, vZero);
                Avx.Store(pOut + j, v);
            }
            for (; j < hw; j++)
            {
                double val = pOut[j] + b;
                pOut[j] = applyRelu && val < 0.0 ? 0.0 : val;
            }
        }
    }
#endif

    [MethodImpl(Hot)]
    internal static void ApplyBiasActivationInPlace(float[] output, [ReadOnlyOperand] float[]? bias, int M, int N, FusedActivationType activation, FusedActivationParams? activationParams = null)
    {
        bool hasBias = bias != null;
        bool hasActivation = activation != FusedActivationType.None;
        if (!hasBias && !hasActivation) return;

        // PReLU / Softmax / Softmin need per-column or per-row context (not a
        // pointwise scalar), so they get a dedicated bias-then-activation pass
        // via the shared RowwiseFusedActivations (also used by the BlasManaged epilogue).
        if (RowwiseFusedActivations.Handles(activation))
        {
            if (hasBias)
                for (int i = 0; i < M; i++)
                    for (int j = 0; j < N; j++)
                        output[i * N + j] += bias![j];
            RowwiseFusedActivations.ApplyFloat(output, N, M, N, activation, activationParams);
            return;
        }

#if NET5_0_OR_GREATER
        // Path B: SIMD-vectorised bias + activation epilogue. The prior scalar
        // loop with per-element delegate dispatch took ~8 ms on BERT FFN
        // up output [256, 3072] (786 KB, memory-bound budget is ~200 µs).
        //
        // None / ReLU: fused single-pass kernel writes bias + activation in
        //   one SIMD loop per row.
        // GELU: bias add via the SIMD path, then SimdKernels.GELUUnsafe in
        //   a second pass — already vectorised + 4×-unrolled. Two passes
        //   double the memory traffic (~300 µs vs 150 µs for a true fused
        //   kernel) but still 25× faster than the scalar baseline.
        if (Avx.IsSupported && (M * N) >= 4096 &&
            (activation == FusedActivationType.None
             || activation == FusedActivationType.ReLU
             || activation == FusedActivationType.GELU))
        {
            bool simdRelu = activation == FusedActivationType.ReLU;
            bool simdGelu = activation == FusedActivationType.GELU;
            // 64K elems → parallelise. Below this the Parallel.For dispatch
            // cost (~5–10 µs + ~3 KB allocation per call for closure +
            // partitioner state) outweighs the SIMD pass it's amortising.
            // For a 32K-element bias+activation pass (256×128 — the
            // ChainAsync BS=128 case in issue #296) the SIMD-only loop
            // measures ~5 µs vs ~10 µs with Parallel.For dispatch. The
            // 64K threshold matches the (unrelated but related)
            // ApplyBiasActivationNCHWInPlace floor in this same file.
            // Closes the per-call allocation gap to PyTorch flagged by
            // issue #296 acceptance criterion #5 at BS=128 (3.7 KB →
            // ≈400 B once Parallel.For is bypassed).
            int parallelThreshold = 64 * 1024;

            if (simdGelu && hasBias)
            {
                // The fused kernel below uses Fma.MultiplyAdd and SimdKernels.FastSigmoid256, whose
                // PadeSigmoid.Sigmoid8 calls Avx2.Add and Avx2.ShiftLeftLogical unguarded: it is written for
                // the Avx2+Fma guard its callers inside SimdKernels carry. This arm is reached on
                // Avx.IsSupported alone, so a machine with AVX but not both threw
                // PlatformNotSupportedException out of the epilogue. Take the two-pass form this path
                // replaced instead — bias through the AVX row kernel, then the guarded GELU pass — which
                // keeps the epilogue vectorised rather than dropping to the scalar loop.
                if (!Fma.IsSupported || !Avx2.IsSupported)
                {
                    if (M * N >= parallelThreshold && M >= MinParallelRows)
                        CpuParallelSettings.ParallelForOrSerial(0, M, (long)M * N, i => ApplyBiasReluRowSimd(output, bias, i, N, false));
                    else
                        for (int i = 0; i < M; i++)
                            ApplyBiasReluRowSimd(output, bias, i, N, false);

                    unsafe
                    {
                        fixed (float* pOut = output)
                            SimdKernels.GELUUnsafe(pOut, pOut, M * N);
                    }
                    return;
                }

                // Truly fused bias+GELU path — one SIMD pass over output
                // adds bias and applies GELU. Saves the ~786 KB memory
                // round-trip the two-pass form needed (load+bias+store,
                // then load+gelu+store). For BERT FFN up this cuts
                // ~200 µs per call; 12 calls per BERT = ~2.4 ms.
                if (M * N >= parallelThreshold && M >= MinParallelRows)
                    CpuParallelSettings.ParallelForOrSerial(0, M, (long)M * N, i => ApplyBiasGeluRowSimd(output, bias!, i, N));
                else
                    for (int i = 0; i < M; i++)
                        ApplyBiasGeluRowSimd(output, bias!, i, N);
                return;
            }

            if (hasBias)
            {
                if (M * N >= parallelThreshold && M >= MinParallelRows)
                {
                    CpuParallelSettings.ParallelForOrSerial(0, M, (long)M * N, i => ApplyBiasReluRowSimd(output, bias, i, N, simdRelu));
                }
                else
                {
                    for (int i = 0; i < M; i++)
                        ApplyBiasReluRowSimd(output, bias, i, N, simdRelu);
                }
            }
            else if (simdRelu)
            {
                // Pure ReLU, no bias
                if (M * N >= parallelThreshold && M >= MinParallelRows)
                    CpuParallelSettings.ParallelForOrSerial(0, M, (long)M * N, i => ApplyBiasReluRowSimd(output, null, i, N, true));
                else
                    for (int i = 0; i < M; i++)
                        ApplyBiasReluRowSimd(output, null, i, N, true);
            }

            // GELU without bias: still needs the separate GELU pass.
            if (simdGelu && !hasBias)
            {
                unsafe
                {
                    fixed (float* pOut = output)
                        SimdKernels.GELUUnsafe(pOut, pOut, M * N);
                }
            }
            return;
        }
#endif

        // Hoist the delegate lookup outside the hot loop to avoid per-element dictionary access
        Func<float, float>? activationFn = hasActivation ? GetFloatActivation(activation, activationParams) : null;

        for (int i = 0; i < M; i++)
        {
            int rowOffset = i * N;
            for (int j = 0; j < N; j++)
            {
                float val = output[rowOffset + j];
                if (hasBias) val += bias![j];
                if (activationFn != null) val = activationFn(val);
                output[rowOffset + j] = val;
            }
        }
    }

#if NET5_0_OR_GREATER
    /// <summary>
    /// Fused bias + GELU(tanh approximation) row kernel — single SIMD pass
    /// over output. GELU(x) = 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715·x³))).
    /// Inputs: output row (post-MatMul), bias row, N columns. Output is
    /// written back in-place with bias added and GELU applied.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void ApplyBiasGeluRowSimd(float[] output, [ReadOnlyOperand] float[] bias, int row, int N)
    {
        int rowOff = row * N;
        fixed (float* pOut = &output[rowOff])
        fixed (float* pBias = bias)
        {
            int j = 0;

#if NET8_0_OR_GREATER
            // AVX-512 path: 16 floats per lane with Vector512. Uses the
            // AVX-512 Padé sigmoid variant for the tanh-via-sigmoid
            // reformulation. ~2× throughput vs the Vector256 path on
            // Zen 5 / Intel Ice Lake+ / Sapphire Rapids.
            if (CpuFeatures.HasAVX512F && N >= 16)
            {
                var vSqrt2OverPi512 = Vector512.Create(0.7978845608028654f);
                var vCoeff512       = Vector512.Create(0.044715f);
                var vHalf512        = Vector512.Create(0.5f);
                var vOne512         = Vector512.Create(1.0f);
                var vTwo512         = Vector512.Create(2.0f);
                int simdLen512 = N & ~15;
                for (; j < simdLen512; j += 16)
                {
                    var biased = Avx512F.Add(Avx512F.LoadVector512(pOut + j), Avx512F.LoadVector512(pBias + j));
                    var biasedSq = Avx512F.Multiply(biased, biased);
                    var biasedCu = Avx512F.Multiply(biasedSq, biased);
                    var inner    = Avx512F.FusedMultiplyAdd(vCoeff512, biasedCu, biased);
                    var tanhArg  = Avx512F.Multiply(vSqrt2OverPi512, inner);
                    var sigArg   = Avx512F.Multiply(vTwo512, tanhArg);
                    var sig      = PadeSigmoid.Sigmoid16(sigArg);
                    var tanh     = Avx512F.Subtract(Avx512F.Multiply(vTwo512, sig), vOne512);
                    var onePlusTanh = Avx512F.Add(vOne512, tanh);
                    var result   = Avx512F.Multiply(vHalf512, Avx512F.Multiply(biased, onePlusTanh));
                    Avx512F.Store(pOut + j, result);
                }
                for (; j < N; j++)
                {
                    float b = pOut[j] + pBias[j];
                    float inner = 0.7978845608028654f * (b + 0.044715f * b * b * b);
                    float tanh = MathF.Tanh(inner);
                    pOut[j] = 0.5f * b * (1.0f + tanh);
                }
                return;
            }
#endif

            // GELU constants (AVX2 8-wide)
            var vSqrt2OverPi = Vector256.Create(0.7978845608028654f);
            var vCoeff       = Vector256.Create(0.044715f);
            var vHalf        = Vector256.Create(0.5f);
            var vOne         = Vector256.Create(1.0f);
            var vTwo         = Vector256.Create(2.0f);

            int simdLen = N & ~7;
            for (; j < simdLen; j += 8)
            {
                // Fused: biased = output[j..j+8] + bias[j..j+8]
                var biased = Avx.Add(Avx.LoadVector256(pOut + j), Avx.LoadVector256(pBias + j));

                // GELU(biased) = 0.5 * biased * (1 + tanh(sqrt(2/pi) * (biased + 0.044715 * biased^3)))
                //             = 0.5 * biased * (1 + (2*sigmoid(2z) - 1))
                //             = biased * sigmoid(2z), where z = sqrt(2/pi) * (biased + 0.044715*biased³)
                var biasedSq = Avx.Multiply(biased, biased);
                var biasedCu = Avx.Multiply(biasedSq, biased);
                var inner    = Fma.MultiplyAdd(vCoeff, biasedCu, biased);
                var tanhArg  = Avx.Multiply(vSqrt2OverPi, inner);
                // tanh via 2*sigmoid(2x) - 1
                var sigArg   = Avx.Multiply(vTwo, tanhArg);
                var sig      = SimdKernels.FastSigmoid256(sigArg);
                var tanh     = Avx.Subtract(Avx.Multiply(vTwo, sig), vOne);
                var onePlusTanh = Avx.Add(vOne, tanh);
                var result   = Avx.Multiply(vHalf, Avx.Multiply(biased, onePlusTanh));
                Avx.Store(pOut + j, result);
            }
            for (; j < N; j++)
            {
                float b = pOut[j] + pBias[j];
                float inner = 0.7978845608028654f * (b + 0.044715f * b * b * b);
                float tanh = MathF.Tanh(inner);
                pOut[j] = 0.5f * b * (1.0f + tanh);
            }
        }
    }

    /// <summary>
    /// SIMD row kernel: output[row, :] = output[row, :] + bias; optionally ReLU.
    /// 32-float unroll (4× Vector256) for load-store throughput. Memory-bound
    /// on most CPUs — the compute is trivial relative to the read+write bandwidth.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void ApplyBiasReluRowSimd(float[] output, [ReadOnlyOperand] float[]? bias, int row, int N, bool applyRelu)
    {
        int rowOff = row * N;
        fixed (float* pOut = &output[rowOff])
        fixed (float* pBias = bias)  // null-safe: becomes null ptr when bias is null
        {
            int j = 0;

#if NET8_0_OR_GREATER
            // AVX-512 path: 16-wide Vector512, still 32-float unroll per
            // iter (2× Vector512) so register pressure stays balanced vs
            // the AVX2 4×Vector256 form. ~2× throughput on Zen 5 / Ice Lake+.
            if (CpuFeatures.HasAVX512F && bias is not null)
            {
                var vZero512 = Vector512<float>.Zero;
                int simdLen512 = N & ~31;
                for (; j < simdLen512; j += 32)
                {
                    var v0 = Avx512F.Add(Avx512F.LoadVector512(pOut + j),      Avx512F.LoadVector512(pBias + j));
                    var v1 = Avx512F.Add(Avx512F.LoadVector512(pOut + j + 16), Avx512F.LoadVector512(pBias + j + 16));
                    if (applyRelu)
                    {
                        v0 = ReluNaNSafeAvx512(v0, vZero512);
                        v1 = ReluNaNSafeAvx512(v1, vZero512);
                    }
                    Avx512F.Store(pOut + j,      v0);
                    Avx512F.Store(pOut + j + 16, v1);
                }
                for (; j + 16 <= N; j += 16)
                {
                    var v = Avx512F.Add(Avx512F.LoadVector512(pOut + j), Avx512F.LoadVector512(pBias + j));
                    if (applyRelu) v = ReluNaNSafeAvx512(v, vZero512);
                    Avx512F.Store(pOut + j, v);
                }
                for (; j < N; j++)
                {
                    float val = pOut[j] + pBias[j];
                    pOut[j] = applyRelu && val < 0f ? 0f : val;
                }
                return;
            }
#endif

            var vZero = Vector256<float>.Zero;

            if (bias is not null)
            {
                int simdLen = N & ~31;
                for (; j < simdLen; j += 32)
                {
                    var v0 = Avx.Add(Avx.LoadVector256(pOut + j),      Avx.LoadVector256(pBias + j));
                    var v1 = Avx.Add(Avx.LoadVector256(pOut + j + 8),  Avx.LoadVector256(pBias + j + 8));
                    var v2 = Avx.Add(Avx.LoadVector256(pOut + j + 16), Avx.LoadVector256(pBias + j + 16));
                    var v3 = Avx.Add(Avx.LoadVector256(pOut + j + 24), Avx.LoadVector256(pBias + j + 24));
                    if (applyRelu)
                    {
                        v0 = ReluNaNSafeAvx(v0, vZero);
                        v1 = ReluNaNSafeAvx(v1, vZero);
                        v2 = ReluNaNSafeAvx(v2, vZero);
                        v3 = ReluNaNSafeAvx(v3, vZero);
                    }
                    Avx.Store(pOut + j,      v0);
                    Avx.Store(pOut + j + 8,  v1);
                    Avx.Store(pOut + j + 16, v2);
                    Avx.Store(pOut + j + 24, v3);
                }
                for (; j + 8 <= N; j += 8)
                {
                    var v = Avx.Add(Avx.LoadVector256(pOut + j), Avx.LoadVector256(pBias + j));
                    if (applyRelu) v = ReluNaNSafeAvx(v, vZero);
                    Avx.Store(pOut + j, v);
                }
                for (; j < N; j++)
                {
                    float val = pOut[j] + pBias[j];
                    pOut[j] = applyRelu && val < 0f ? 0f : val;
                }
            }
            else  // Relu only
            {
                int simdLen = N & ~31;
                for (; j < simdLen; j += 32)
                {
                    Avx.Store(pOut + j,      ReluNaNSafeAvx(Avx.LoadVector256(pOut + j),      vZero));
                    Avx.Store(pOut + j + 8,  ReluNaNSafeAvx(Avx.LoadVector256(pOut + j + 8),  vZero));
                    Avx.Store(pOut + j + 16, ReluNaNSafeAvx(Avx.LoadVector256(pOut + j + 16), vZero));
                    Avx.Store(pOut + j + 24, ReluNaNSafeAvx(Avx.LoadVector256(pOut + j + 24), vZero));
                }
                for (; j + 8 <= N; j += 8)
                    Avx.Store(pOut + j, ReluNaNSafeAvx(Avx.LoadVector256(pOut + j), vZero));
                for (; j < N; j++)
                    if (pOut[j] < 0f) pOut[j] = 0f;
            }
        }
    }
#endif

    #endregion

    #region Fused LayerNorm + Activation

    /// <summary>
    /// Performs fused LayerNorm + Activation in a single pass.
    /// Computes mean and variance in first pass, then normalizes and applies activation.
    /// </summary>
    /// <param name="input">Input tensor data (flattened).</param>
    /// <param name="gamma">Scale parameter (per feature).</param>
    /// <param name="beta">Shift parameter (per feature).</param>
    /// <param name="output">Output tensor data (flattened).</param>
    /// <param name="batchSize">Number of samples in batch.</param>
    /// <param name="featureSize">Number of features per sample.</param>
    /// <param name="epsilon">Small constant for numerical stability.</param>
    /// <param name="activation">Activation function to apply after normalization.</param>
    public static void FusedLayerNormActivation(
        float[] input,
        float[] gamma,
        float[] beta,
        float[] output,
        int batchSize,
        int featureSize,
        float epsilon,
        FusedActivationType activation)
    {
        ValidateRowBuffers(batchSize, featureSize, input, nameof(input), output, nameof(output));
        ValidateParamBuffer(gamma, nameof(gamma), featureSize);
        ValidateParamBuffer(beta, nameof(beta), featureSize);

        if (batchSize >= 4)
        {
            CpuParallelSettings.ParallelForOrSerial(0, batchSize, (long)batchSize * featureSize, b =>
            {
                FusedLayerNormSingleSample(input, gamma, beta, output, b, featureSize, epsilon, activation);
            });
        }
        else
        {
            for (int b = 0; b < batchSize; b++)
            {
                FusedLayerNormSingleSample(input, gamma, beta, output, b, featureSize, epsilon, activation);
            }
        }
    }

    /// <summary>
    /// Performs LayerNorm + Activation for a single sample in one pass.
    /// Uses Welford's online algorithm for numerically stable mean/variance.
    /// </summary>
    private static unsafe void FusedLayerNormSingleSample(
        float[] input,
        float[] gamma,
        float[] beta,
        float[] output,
        int batchIndex,
        int featureSize,
        float epsilon,
        FusedActivationType activation)
    {
        int offset = batchIndex * featureSize;
        if (featureSize <= 0) return;

        float mean;
        float variance;
        float invStd;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && featureSize >= 8)
        {
            fixed (float* pInBase = input)
            fixed (float* pGamma = gamma)
            fixed (float* pBeta = beta)
            fixed (float* pOutBase = output)
            {
                float* pIn = pInBase + offset;
                float* pOut = pOutBase + offset;
                int simdLen = featureSize & ~7;
                int i = 0;

                // Pass 1: Vectorized mean
                var vSum = Vector256<float>.Zero;
                for (; i < simdLen; i += 8)
                    vSum = Avx.Add(vSum, Avx.LoadVector256(pIn + i));
                float sum = Vector256.Sum(vSum);
                for (; i < featureSize; i++)
                    sum += pIn[i];
                mean = sum / featureSize;

                // Pass 1.5: Vectorized variance
                var vMean = Vector256.Create(mean);
                var vVar = Vector256<float>.Zero;
                i = 0;
                if (Fma.IsSupported)
                {
                    for (; i < simdLen; i += 8)
                    {
                        var diff = Avx.Subtract(Avx.LoadVector256(pIn + i), vMean);
                        vVar = Fma.MultiplyAdd(diff, diff, vVar);
                    }
                }
                else
                {
                    for (; i < simdLen; i += 8)
                    {
                        var diff = Avx.Subtract(Avx.LoadVector256(pIn + i), vMean);
                        vVar = Avx.Add(vVar, Avx.Multiply(diff, diff));
                    }
                }
                variance = Vector256.Sum(vVar);
                for (; i < featureSize; i++)
                {
                    float diff = pIn[i] - mean;
                    variance += diff * diff;
                }
                variance /= featureSize;
                invStd = 1f / MathF.Sqrt(variance + epsilon);

                // Pass 2: Vectorized normalize, scale, shift (and fuse ReLU inline)
                var vInvStd = Vector256.Create(invStd);
                bool fuseRelu = activation == FusedActivationType.ReLU;
                var vZero = Vector256<float>.Zero;
                i = 0;
                if (Fma.IsSupported)
                {
                    for (; i < simdLen; i += 8)
                    {
                        var norm = Avx.Multiply(Avx.Subtract(Avx.LoadVector256(pIn + i), vMean), vInvStd);
                        var scaled = Fma.MultiplyAdd(norm, Avx.LoadVector256(pGamma + i), Avx.LoadVector256(pBeta + i));
                        if (fuseRelu) scaled = ReluNaNSafeAvx(scaled, vZero);
                        Avx.Store(pOut + i, scaled);
                    }
                }
                else
                {
                    for (; i < simdLen; i += 8)
                    {
                        var norm = Avx.Multiply(Avx.Subtract(Avx.LoadVector256(pIn + i), vMean), vInvStd);
                        var scaled = Avx.Add(Avx.Multiply(norm, Avx.LoadVector256(pGamma + i)), Avx.LoadVector256(pBeta + i));
                        if (fuseRelu) scaled = ReluNaNSafeAvx(scaled, vZero);
                        Avx.Store(pOut + i, scaled);
                    }
                }
                for (; i < featureSize; i++)
                {
                    float scaled = (pIn[i] - mean) * invStd * pGamma[i] + pBeta[i];
                    pOut[i] = fuseRelu ? (scaled > 0f ? scaled : (float.IsNaN(scaled) ? scaled : 0f)) : scaled;
                }

                if (activation != FusedActivationType.None && !fuseRelu)
                {
                    ApplyVectorizedActivationInPlace(pOut, featureSize, activation);
                }
            }
            return;
        }
#endif

        // Scalar fallback
        float sSum = 0f;
        for (int i = 0; i < featureSize; i++)
            sSum += input[offset + i];
        mean = sSum / featureSize;

        variance = 0f;
        for (int i = 0; i < featureSize; i++)
        {
            float diff = input[offset + i] - mean;
            variance += diff * diff;
        }
        variance /= featureSize;
        invStd = 1f / MathF.Sqrt(variance + epsilon);

        var activationFn = activation != FusedActivationType.None ? GetFloatActivation(activation) : null;
        for (int i = 0; i < featureSize; i++)
        {
            float normalized = (input[offset + i] - mean) * invStd;
            float scaled = normalized * gamma[i] + beta[i];
            output[offset + i] = activationFn != null ? activationFn(scaled) : scaled;
        }
    }

#if NET5_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void ApplyVectorizedActivationInPlace(float* data, int length, FusedActivationType activation)
    {
        switch (activation)
        {
            case FusedActivationType.GELU:
                SimdKernels.GELUUnsafe(data, data, length);
                return;
            case FusedActivationType.Sigmoid:
                SimdKernels.SigmoidUnsafe(data, data, length);
                return;
            case FusedActivationType.Tanh:
                SimdKernels.TanhUnsafe(data, data, length);
                return;
            case FusedActivationType.Swish:
                SimdKernels.FusedSwishUnsafe(data, data, length);
                return;
            case FusedActivationType.HardSwish:
                SimdKernels.HardSwishUnsafe(data, data, length);
                return;
            case FusedActivationType.HardSigmoid:
                SimdKernels.HardSigmoidUnsafe(data, data, length);
                return;
            default:
                var fn = GetFloatActivation(activation);
                for (int i = 0; i < length; i++)
                    data[i] = fn(data[i]);
                return;
        }
    }
#endif

    #endregion

    #region Fused Residual + LayerNorm (Transformer blocks)

    /// <summary>
    /// Performs fused Residual + LayerNorm: output = LayerNorm(input + residual).
    /// Critical optimization for Transformer blocks.
    /// </summary>
    /// <param name="input">Input tensor data.</param>
    /// <param name="residual">Residual connection data.</param>
    /// <param name="gamma">LayerNorm scale parameter.</param>
    /// <param name="beta">LayerNorm shift parameter.</param>
    /// <param name="output">Output tensor data.</param>
    /// <param name="batchSize">Number of samples.</param>
    /// <param name="featureSize">Features per sample.</param>
    /// <param name="epsilon">Numerical stability constant.</param>
    public static void FusedResidualLayerNorm(
        float[] input,
        float[] residual,
        float[] gamma,
        float[] beta,
        float[] output,
        int batchSize,
        int featureSize,
        float epsilon)
    {
        // The row kernels write through raw pointers, so every buffer is checked up front.
        ValidateRowBuffers(batchSize, featureSize, input, nameof(input), output, nameof(output));
        ValidateRowBuffers(batchSize, featureSize, residual, nameof(residual), output, nameof(output));
        ValidateParamBuffer(gamma, nameof(gamma), featureSize);
        ValidateParamBuffer(beta, nameof(beta), featureSize);

        if (batchSize >= 4)
        {
            CpuParallelSettings.ParallelForOrSerial(0, batchSize, (long)batchSize * featureSize, b =>
            {
                FusedResidualLayerNormSingle(input, residual, gamma, beta, output, b, featureSize, epsilon);
            });
        }
        else
        {
            for (int b = 0; b < batchSize; b++)
            {
                FusedResidualLayerNormSingle(input, residual, gamma, beta, output, b, featureSize, epsilon);
            }
        }
    }

    private static unsafe void FusedResidualLayerNormSingle(
        float[] input,
        float[] residual,
        float[] gamma,
        float[] beta,
        float[] output,
        int batchIndex,
        int featureSize,
        float epsilon)
    {
        int offset = batchIndex * featureSize;
        if (featureSize <= 0) return;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && featureSize >= 8)
        {
            fixed (float* pInBase = input)
            fixed (float* pResBase = residual)
            fixed (float* pGamma = gamma)
            fixed (float* pBeta = beta)
            fixed (float* pOutBase = output)
            {
                float* pIn = pInBase + offset;
                float* pRes = pResBase + offset;
                float* pOut = pOutBase + offset;
                int simdLen = featureSize & ~7;
                int i = 0;

                var vSum = Vector256<float>.Zero;
                for (; i < simdLen; i += 8)
                {
                    var val = Avx.Add(Avx.LoadVector256(pIn + i), Avx.LoadVector256(pRes + i));
                    Avx.Store(pOut + i, val);
                    vSum = Avx.Add(vSum, val);
                }
                float sum = Vector256.Sum(vSum);
                for (; i < featureSize; i++)
                {
                    float val = pIn[i] + pRes[i];
                    pOut[i] = val;
                    sum += val;
                }
                float mean = sum / featureSize;

                var vMean = Vector256.Create(mean);
                var vVar = Vector256<float>.Zero;
                i = 0;
                if (Fma.IsSupported)
                {
                    for (; i < simdLen; i += 8)
                    {
                        var diff = Avx.Subtract(Avx.LoadVector256(pOut + i), vMean);
                        vVar = Fma.MultiplyAdd(diff, diff, vVar);
                    }
                }
                else
                {
                    for (; i < simdLen; i += 8)
                    {
                        var diff = Avx.Subtract(Avx.LoadVector256(pOut + i), vMean);
                        vVar = Avx.Add(vVar, Avx.Multiply(diff, diff));
                    }
                }
                float variance = Vector256.Sum(vVar);
                for (; i < featureSize; i++)
                {
                    float diff = pOut[i] - mean;
                    variance += diff * diff;
                }
                variance /= featureSize;
                float invStd = 1f / MathF.Sqrt(variance + epsilon);

                var vInvStd = Vector256.Create(invStd);
                i = 0;
                if (Fma.IsSupported)
                {
                    for (; i < simdLen; i += 8)
                    {
                        var norm = Avx.Multiply(Avx.Subtract(Avx.LoadVector256(pOut + i), vMean), vInvStd);
                        Avx.Store(pOut + i, Fma.MultiplyAdd(norm, Avx.LoadVector256(pGamma + i), Avx.LoadVector256(pBeta + i)));
                    }
                }
                else
                {
                    for (; i < simdLen; i += 8)
                    {
                        var norm = Avx.Multiply(Avx.Subtract(Avx.LoadVector256(pOut + i), vMean), vInvStd);
                        Avx.Store(pOut + i, Avx.Add(Avx.Multiply(norm, Avx.LoadVector256(pGamma + i)), Avx.LoadVector256(pBeta + i)));
                    }
                }
                for (; i < featureSize; i++)
                {
                    float normalized = (pOut[i] - mean) * invStd;
                    pOut[i] = normalized * pGamma[i] + pBeta[i];
                }
            }
            return;
        }
#endif

        // Compute residual sum and mean in single pass
        float sSum = 0f;
        for (int i = 0; i < featureSize; i++)
        {
            float val = input[offset + i] + residual[offset + i];
            output[offset + i] = val;
            sSum += val;
        }
        float sMean = sSum / featureSize;

        float sVariance = 0f;
        for (int i = 0; i < featureSize; i++)
        {
            float diff = output[offset + i] - sMean;
            sVariance += diff * diff;
        }
        sVariance /= featureSize;

        float sInvStd = 1f / MathF.Sqrt(sVariance + epsilon);

        for (int i = 0; i < featureSize; i++)
        {
            float normalized = (output[offset + i] - sMean) * sInvStd;
            output[offset + i] = normalized * gamma[i] + beta[i];
        }
    }

    #endregion

    #region Fused Softmax (Attention)

    private static void ValidateRowBuffers(int rows, int cols, float[] input, string inputName, float[] output, string outputName)
    {
        if (input is null) throw new ArgumentNullException(inputName);
        if (output is null) throw new ArgumentNullException(outputName);
        if (rows < 0) throw new ArgumentOutOfRangeException(nameof(rows), "Row count must be non-negative.");
        if (cols < 0) throw new ArgumentOutOfRangeException(nameof(cols), "Row length must be non-negative.");
        long total = (long)rows * cols;
        if (input.Length < total) throw new ArgumentException($"{inputName} must hold at least {total} elements.", inputName);
        if (output.Length < total) throw new ArgumentException($"{outputName} must hold at least {total} elements.", outputName);
    }

    private static void ValidateParamBuffer(float[] parameter, string name, int featureSize)
    {
        if (parameter is null) throw new ArgumentNullException(name);
        if (parameter.Length < featureSize) throw new ArgumentException($"{name} must hold at least {featureSize} elements.", name);
    }

    /// <summary>
    /// Performs fused scaled softmax for attention: softmax(x / sqrt(d)).
    /// Single pass with numerical stability (max subtraction).
    /// </summary>
    /// <param name="input">Input logits (batch_size x seq_len).</param>
    /// <param name="output">Output probabilities.</param>
    /// <param name="batchSize">Number of rows.</param>
    /// <param name="seqLen">Sequence length (number of columns).</param>
    /// <param name="scale">Scale factor (typically 1/sqrt(d_k)).</param>
    public static void FusedScaledSoftmax(
        float[] input,
        float[] output,
        int batchSize,
        int seqLen,
        float scale)
    {
        // The row kernel writes through raw pointers, so both buffers are checked up front.
        ValidateRowBuffers(batchSize, seqLen, input, nameof(input), output, nameof(output));

        if (batchSize >= 4)
        {
            CpuParallelSettings.ParallelForOrSerial(0, batchSize, (long)batchSize * seqLen * seqLen, b =>
            {
                FusedScaledSoftmaxRow(input, output, b, seqLen, scale);
            });
        }
        else
        {
            for (int b = 0; b < batchSize; b++)
            {
                FusedScaledSoftmaxRow(input, output, b, seqLen, scale);
            }
        }
    }

    private static unsafe void FusedScaledSoftmaxRow(
        float[] input,
        float[] output,
        int batchIndex,
        int seqLen,
        float scale)
    {
        int offset = batchIndex * seqLen;
        if (seqLen <= 0) return;

#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && seqLen >= 8)
        {
            fixed (float* pInBase = input)
            fixed (float* pOutBase = output)
            {
                float* pIn = pInBase + offset;
                float* pOut = pOutBase + offset;
                int simdLen = seqLen & ~7;
                int i = 0;

                // Pass 1: Find max of (x * scale)
                var vScale = Vector256.Create(scale);
                var vMax = Vector256.Create(float.NegativeInfinity);
                for (; i < simdLen; i += 8)
                    vMax = Avx.Max(vMax, Avx.Multiply(Avx.LoadVector256(pIn + i), vScale));
                var vMaxHi = Avx.ExtractVector128(vMax, 1);
                var vMax128 = Sse.Max(vMax.GetLower(), vMaxHi);
                vMax128 = Sse.Max(vMax128, Sse.MoveHighToLow(vMax128, vMax128));
                vMax128 = Sse.Max(vMax128, Sse.Shuffle(vMax128, vMax128, 0x55));
                float maxVal = vMax128.ToScalar();
                for (; i < seqLen; i++)
                {
                    float val = pIn[i] * scale;
                    if (val > maxVal) maxVal = val;
                }

                // Pass 2: Compute exp(x * scale - maxVal) and sum. Round x * scale before subtracting, as the max
                // pass and the scalar tail do; an FMA here shifts every lane by the rounding of x * scale.
                var vMaxVal = Vector256.Create(maxVal);
                var vSum = Vector256<float>.Zero;
                i = 0;
                for (; i < simdLen; i += 8)
                {
                    var shifted = Avx.Subtract(Avx.Multiply(Avx.LoadVector256(pIn + i), vScale), vMaxVal);
                    var expV = SimdKernels.FastExp256ForSoftmax(shifted);
                    Avx.Store(pOut + i, expV);
                    vSum = Avx.Add(vSum, expV);
                }
                float sum = Vector256.Sum(vSum);
                for (; i < seqLen; i++)
                {
                    float val = MathF.Exp(pIn[i] * scale - maxVal);
                    pOut[i] = val;
                    sum += val;
                }

                // Pass 3: Normalize
                float invSum = 1f / sum;
                var vInvSum = Vector256.Create(invSum);
                i = 0;
                for (; i < simdLen; i += 8)
                    Avx.Store(pOut + i, Avx.Multiply(Avx.LoadVector256(pOut + i), vInvSum));
                for (; i < seqLen; i++)
                    pOut[i] *= invSum;
            }
            return;
        }
#endif

        // Find max for numerical stability
        float sMaxVal = float.NegativeInfinity;
        for (int i = 0; i < seqLen; i++)
        {
            float val = input[offset + i] * scale;
            if (val > sMaxVal) sMaxVal = val;
        }

        // Compute exp(x * scale - max) and sum
        float sSum = 0f;
        for (int i = 0; i < seqLen; i++)
        {
            float val = MathF.Exp(input[offset + i] * scale - sMaxVal);
            output[offset + i] = val;
            sSum += val;
        }

        // Normalize
        float sInvSum = 1f / sSum;
        for (int i = 0; i < seqLen; i++)
        {
            output[offset + i] *= sInvSum;
        }
    }

    #endregion

    #region Fused Bias + Dropout (Training)

    /// <summary>
    /// Performs fused Bias + Dropout for training.
    /// Combines bias addition and dropout in single pass.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="bias">Bias vector (per feature).</param>
    /// <param name="output">Output tensor.</param>
    /// <param name="dropoutMask">Pre-generated dropout mask (0 or 1).</param>
    /// <param name="batchSize">Batch size.</param>
    /// <param name="featureSize">Feature size.</param>
    /// <param name="dropoutScale">Scale factor (1 / (1 - dropout_rate)).</param>
    public static void FusedBiasDropout(
        float[] input,
        float[] bias,
        float[] output,
        float[] dropoutMask,
        int batchSize,
        int featureSize,
        float dropoutScale)
    {
        int totalElements = batchSize * featureSize;

        // #294 Phase 4 wiring: this kernel is a textbook
        // LoopOptimizer.Tile2D consumer — a 2D iteration over
        // (batch, feature) with a fused per-element body. Using the
        // helper makes the iteration shape uniform with the rest of
        // the codebase's tiled patterns; the inner per-tile loop is a
        // tight scalar fused-op stream that the JIT can vectorize.
        // Tile size of 64 covers the cache-line stride for floats
        // (16 floats per 64B cache line × 4 lines) and matches the
        // typical bias-row reuse pattern.
        const int FusedTileSize = 64;
        if (totalElements >= PARALLEL_THRESHOLD)
        {
            // Large tensors: tile in 2D and dispatch the tiles through
            // LoopOptimizer.ParallelTile2D, which routes onto the repo's
            // CpuParallelSettings.LightweightParallel persistent worker
            // pool. Replaces the previous raw Parallel.For so we honour
            // the configured MaxDegreeOfParallelism cap and share the
            // pool with SimdConvHelper / Im2ColHelper instead of
            // spinning up a fresh ThreadPool slice per call.
            LoopOptimizer.ParallelTile2D(batchSize, featureSize, FusedTileSize,
                new FusedBiasDropoutTile(input, bias, output, dropoutMask, featureSize, dropoutScale));
        }
        else
        {
            // Sequential path uses Tile2D with one row per tile so
            // the fused body sees a contiguous feature span.
            LoopOptimizer.Tile2D(batchSize, featureSize, FusedTileSize,
                new FusedBiasDropoutTile(input, bias, output, dropoutMask, featureSize, dropoutScale));
        }
    }

    /// <summary>
    /// Inner per-row body for the fused bias+dropout fused op.
    /// Hoisted into a helper so both the parallel and the tiled
    /// sequential paths can share the same scalar/vectorizable body
    /// without delegate allocation.
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static unsafe void FusedBiasDropoutRow(
        float[] input, float[] bias, float[] output, float[] dropoutMask,
        int rowOffset, int featureSize, float dropoutScale)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && featureSize >= 8)
        {
            fixed (float* pInBase = input)
            fixed (float* pBias = bias)
            fixed (float* pOutBase = output)
            fixed (float* pMaskBase = dropoutMask)
            {
                float* pIn = pInBase + rowOffset;
                float* pOut = pOutBase + rowOffset;
                float* pMask = pMaskBase + rowOffset;
                var vScale = Vector256.Create(dropoutScale);
                int simdLen = featureSize & ~7;
                for (; i < simdLen; i += 8)
                {
                    var sum = Avx.Add(Avx.LoadVector256(pIn + i), Avx.LoadVector256(pBias + i));
                    var masked = Avx.Multiply(sum, Avx.LoadVector256(pMask + i));
                    Avx.Store(pOut + i, Avx.Multiply(masked, vScale));
                }
                for (; i < featureSize; i++)
                    pOut[i] = (pIn[i] + pBias[i]) * pMask[i] * dropoutScale;
            }
            return;
        }
#endif
        for (; i < featureSize; i++)
        {
            int idx = rowOffset + i;
            output[idx] = (input[idx] + bias[i]) * dropoutMask[idx] * dropoutScale;
        }
    }

    /// <summary>
    /// Struct callback for <see cref="LoopOptimizer.Tile2D{TAction}"/>
    /// that runs <see cref="FusedBiasDropoutRow"/> over each tile's
    /// row range. Struct (not delegate) so RyuJIT specializes the
    /// helper per concrete callee, devirtualizes Invoke, and inlines
    /// the body into the Tile2D loop — same shape as
    /// <see cref="System.Numerics.Vector{T}"/>'s callbacks.
    /// </summary>
    private readonly struct FusedBiasDropoutTile : LoopOptimizer.ITile2DAction
    {
        private readonly float[] _input, _bias, _output, _dropoutMask;
        private readonly int _featureSize;
        private readonly float _dropoutScale;
        public FusedBiasDropoutTile(float[] input, float[] bias, float[] output, float[] dropoutMask,
            int featureSize, float dropoutScale)
        {
            _input = input; _bias = bias; _output = output; _dropoutMask = dropoutMask;
            _featureSize = featureSize; _dropoutScale = dropoutScale;
        }
        public void Invoke(int i0, int i1, int j0, int j1)
        {
            for (int b = i0; b < i1; b++)
            {
                int rowOffset = b * _featureSize;
                for (int j = j0; j < j1; j++)
                {
                    int idx = rowOffset + j;
                    _output[idx] = (_input[idx] + _bias[j]) * _dropoutMask[idx] * _dropoutScale;
                }
            }
        }
    }

    #endregion

    #region Activation Functions

    /// <summary>
    /// OCP-compliant activation dispatch table for pointwise float activations.
    /// Resolve once before a loop, then call the returned delegate per element with zero lookup overhead.
    /// </summary>
    private static readonly Dictionary<FusedActivationType, Func<float, float>> _floatActivations = new()
    {
        { FusedActivationType.None, x => x },
        // NaN-preserving: `x < 0 ? 0 : x` — when x is NaN, `x < 0` is false (ordered),
        // so NaN survives. The seemingly equivalent `x > 0 ? x : 0` would convert
        // NaN to 0, masking invalid activations during training.
        { FusedActivationType.ReLU, x => x < 0f ? 0f : x },
        { FusedActivationType.GELU, ApplyGelu },
        { FusedActivationType.Sigmoid, x => 1f / (1f + MathF.Exp(-x)) },
        { FusedActivationType.Tanh, MathF.Tanh },
        { FusedActivationType.LeakyReLU, x => x > 0f ? x : 0.01f * x },
        { FusedActivationType.Swish, x => x / (1f + MathF.Exp(-x)) },
        { FusedActivationType.ELU, ApplyElu },
        { FusedActivationType.SELU, ApplySelu },
        { FusedActivationType.Softplus, ApplySoftplus },
        { FusedActivationType.Mish, ApplyMish },
        { FusedActivationType.HardSwish, ApplyHardSwish },
        { FusedActivationType.HardSigmoid, ApplyHardSigmoid },
        { FusedActivationType.HardTanh, ApplyHardTanh },
        // NaN-preserving clamp (see ReLU note above): x<0 false / x>6 false on NaN ⇒ NaN survives.
        { FusedActivationType.ReLU6, x => x < 0f ? 0f : (x > 6f ? 6f : x) },
        { FusedActivationType.SoftSign, x => x / (1f + MathF.Abs(x)) },
        // Softmax is NOT pointwise (depends on entire row) — must not appear here.
        // Fused paths that include Softmax should apply it separately after the GEMM loop.
    };

    /// <summary>Gets the float activation function delegate for use in tight loops.
    /// Resolve once outside the loop, then call the returned delegate per element.</summary>
    internal static Func<float, float> GetFloatActivation(FusedActivationType activation, FusedActivationParams? p = null)
    {
        // Parametric activations: build a closure from p, falling back to each
        // activation's canonical default. LeakyReLU/ELU only intercept here when an
        // explicit alpha is supplied; otherwise they use the hardcoded-default dict
        // entry below. CELU/ThresholdedReLU/ScaledTanh are parametric-only.
        switch (activation)
        {
            case FusedActivationType.LeakyReLU when p?.Alpha is float la:
                return x => x > 0f ? x : la * x;
            case FusedActivationType.RReLU:
            {
                // Inference/eval: deterministic slope (lower+upper)/2. PyTorch default ≈ 0.2292.
                float a = p?.Alpha ?? 0.22916667f;
                return x => x > 0f ? x : a * x;
            }
            case FusedActivationType.ELU when p?.Alpha is float ea:
                return x => x > 0f ? x : ea * (MathF.Exp(x) - 1f);
            case FusedActivationType.CELU:
            {
                // max(0,x)+min(0,a*(exp(x/a)-1)) reduces to this piecewise form.
                float a = p?.Alpha ?? 1f;
                if (!(a > 0f))
                    throw new ArgumentOutOfRangeException(nameof(p), "CELU alpha must be > 0 (the activation divides by it).");
                return x => x >= 0f ? x : a * (MathF.Exp(x / a) - 1f);
            }
            case FusedActivationType.ThresholdedReLU:
            {
                float t = p?.Theta ?? 1f;
                return x => x > t ? x : 0f;
            }
            case FusedActivationType.ScaledTanh:
            {
                float a = p?.Alpha ?? 1f, b = p?.Beta ?? 1f;
                return x => a * MathF.Tanh(b * x);
            }
            case FusedActivationType.Sign:
                return x => x < 0f ? -1f : (x > 0f ? 1f : 0f);
            case FusedActivationType.BentIdentity:
                return x => 0.5f * (MathF.Sqrt(x * x + 1f) - 1f) + x;
            case FusedActivationType.Gaussian:
                return x => MathF.Exp(-x * x);
            case FusedActivationType.LiSHT:
                return x => x * MathF.Tanh(x); // tanh is bounded ⇒ no overflow; → |x| for large |x|
            case FusedActivationType.ISRU:
            {
                float a = p?.Alpha ?? 1f;
                return x => x / MathF.Sqrt(1f + a * x * x);
            }
            case FusedActivationType.SQRBF:
            {
                float b = p?.Beta ?? 1f;
                return x => MathF.Exp(-b * x * x);
            }
            case FusedActivationType.BinarySpiking:
            {
                float t = p?.Theta ?? 1f;
                return x => x >= t ? 1f : 0f;
            }
        }
        if (_floatActivations.TryGetValue(activation, out var fn))
            return fn;
        throw new ArgumentException($"No float activation registered for type: {activation}");
    }

    /// <summary>Returns f'(x) for the pointwise fused activation — the exact analytic
    /// derivative of the matching <see cref="GetFloatActivation"/> form, for use in the
    /// fused-activation backward pass. Sign/BinarySpiking are hard (piecewise-constant)
    /// nonlinearities whose derivative is 0 almost everywhere — they return 0 (use a
    /// surrogate-gradient layer for SNN training).</summary>
    internal static Func<float, float> GetFloatActivationDerivative(FusedActivationType activation, FusedActivationParams? p = null)
    {
        switch (activation)
        {
            case FusedActivationType.LeakyReLU:
            {
                float a = p?.Alpha ?? 0.01f;
                return x => x > 0f ? 1f : a;
            }
            case FusedActivationType.RReLU:
            {
                float a = p?.Alpha ?? 0.22916667f;
                return x => x > 0f ? 1f : a;
            }
            case FusedActivationType.ELU:
            {
                float a = p?.Alpha ?? 1f;
                return x => x > 0f ? 1f : a * MathF.Exp(x);
            }
            case FusedActivationType.SELU:
                return x => SeluScale * (x > 0f ? 1f : SeluAlpha * MathF.Exp(x));
            case FusedActivationType.CELU:
            {
                float a = p?.Alpha ?? 1f;
                if (!(a > 0f))
                    throw new ArgumentOutOfRangeException(nameof(p), "CELU alpha must be > 0 (the activation divides by it).");
                return x => x >= 0f ? 1f : MathF.Exp(x / a);
            }
            case FusedActivationType.Softplus:
                return x => x > 20f ? 1f : 1f / (1f + MathF.Exp(-x));
            case FusedActivationType.Mish:
                return x =>
                {
                    float sp = ApplySoftplus(x);
                    float t = MathF.Tanh(sp);
                    float sig = x > 20f ? 1f : 1f / (1f + MathF.Exp(-x));
                    return t + x * sig * (1f - t * t);
                };
            case FusedActivationType.HardSwish:
                return x => x <= -3f ? 0f : (x >= 3f ? 1f : (2f * x + 3f) / 6f);
            case FusedActivationType.HardSigmoid:
                return x => (x > -3f && x < 3f) ? 1f / 6f : 0f;
            case FusedActivationType.HardTanh:
                return x => (x > -1f && x < 1f) ? 1f : 0f;
            case FusedActivationType.ReLU6:
                return x => (x > 0f && x < 6f) ? 1f : 0f;
            case FusedActivationType.SoftSign:
                return x => { float d = 1f + MathF.Abs(x); return 1f / (d * d); };
            case FusedActivationType.ThresholdedReLU:
            {
                float t = p?.Theta ?? 1f;
                return x => x > t ? 1f : 0f;
            }
            case FusedActivationType.ScaledTanh:
            {
                float a = p?.Alpha ?? 1f, b = p?.Beta ?? 1f;
                return x => { float th = MathF.Tanh(b * x); return a * b * (1f - th * th); };
            }
            case FusedActivationType.BentIdentity:
                return x => x / (2f * MathF.Sqrt(x * x + 1f)) + 1f;
            case FusedActivationType.Gaussian:
                return x => -2f * x * MathF.Exp(-x * x);
            case FusedActivationType.LiSHT:
                return x => { float t = MathF.Tanh(x); return t + x * (1f - t * t); };
            case FusedActivationType.ISRU:
            {
                float a = p?.Alpha ?? 1f;
                return x => { float denom = 1f + a * x * x; return 1f / (denom * MathF.Sqrt(denom)); };
            }
            case FusedActivationType.SQRBF:
            {
                float b = p?.Beta ?? 1f;
                return x => -2f * b * x * MathF.Exp(-b * x * x);
            }
            case FusedActivationType.Sign:
            case FusedActivationType.BinarySpiking:
                return _ => 0f;  // derivative 0 a.e.; documented hard nonlinearity
        }
        throw new ArgumentException($"No float activation derivative registered for type: {activation}");
    }

    /// <summary>
    /// GELU activation using fast tanh approximation.
    /// GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static float ApplyGelu(float x)
    {
        const float sqrt2OverPi = 0.7978845608028654f;
        const float coeff = 0.044715f;

        float xCubed = x * x * x;
        float inner = sqrt2OverPi * (x + coeff * xCubed);
        return 0.5f * x * (1f + MathF.Tanh(inner));
    }

    // SELU constants (Klambauer et al., 2017 — self-normalizing networks).
    private const float SeluAlpha = 1.6732632423543772f;
    private const float SeluScale = 1.0507009873554805f;

    [MethodImpl(Hot)]
    private static float ApplyElu(float x) => x > 0f ? x : MathF.Exp(x) - 1f; // alpha = 1
    [MethodImpl(Hot)]
    private static float ApplySelu(float x) => SeluScale * (x > 0f ? x : SeluAlpha * (MathF.Exp(x) - 1f));
    // Softplus with the standard large-x linear cutoff (matches PyTorch's threshold=20)
    // so exp() can't overflow; above the threshold log(1+e^x) ≈ x to float precision.
    [MethodImpl(Hot)]
    private static float ApplySoftplus(float x) => x > 20f ? x : MathF.Log(1f + MathF.Exp(x));
    [MethodImpl(Hot)]
    private static float ApplyMish(float x) => x * MathF.Tanh(ApplySoftplus(x));
    [MethodImpl(Hot)]
    private static float ApplyHardSwish(float x)
    {
        float t = (x + 3f) / 6f;
        t = t < 0f ? 0f : (t > 1f ? 1f : t);
        return x * t;
    }
    [MethodImpl(Hot)]
    private static float ApplyHardSigmoid(float x)
    {
        float t = (x + 3f) / 6f;
        return t < 0f ? 0f : (t > 1f ? 1f : t);
    }
    [MethodImpl(Hot)]
    private static float ApplyHardTanh(float x) => x < -1f ? -1f : (x > 1f ? 1f : x);

    #endregion

    #region Double Precision Overloads

    /// <summary>
    /// Performs fused GEMM + Bias + Activation for double precision.
    /// </summary>
    public static void FusedGemmBiasActivation(
        double[] A,
        double[] B,
        double[]? bias,
        double[] output,
        int M, int N, int K,
        FusedActivationType activation,
        FusedActivationParams? activationParams = null)
    {
        if (A.Length < M * K)
            throw new ArgumentException($"A must have at least {M * K} elements", nameof(A));
        if (B.Length < K * N)
            throw new ArgumentException($"B must have at least {K * N} elements", nameof(B));
        if (output.Length < M * N)
            throw new ArgumentException($"output must have at least {M * N} elements", nameof(output));
        if (bias != null && bias.Length < N)
            throw new ArgumentException($"bias must have at least {N} elements", nameof(bias));

        // Use BLAS for the O(MNK) GEMM, then fuse bias+activation in a cheap O(MN) second pass.
        BlasProvider.Gemm(M, N, K, A, 0, K, B, 0, N, output, 0, N);
        ApplyBiasActivationInPlaceDouble(output, bias, M, N, activation, activationParams);
    }

    /// <summary>
    /// Applies bias addition and activation function in-place over the double GEMM output.
    /// </summary>
    [MethodImpl(Hot)]
    internal static void ApplyBiasActivationInPlaceDouble(double[] output, [ReadOnlyOperand] double[]? bias, int M, int N, FusedActivationType activation, FusedActivationParams? activationParams = null)
    {
        bool hasBias = bias != null;
        bool hasActivation = activation != FusedActivationType.None;
        if (!hasBias && !hasActivation) return;

        // Channel/row-wise activations (PReLU, the softmax family, Sparsemax,
        // Squash, …) via the shared RowwiseFusedActivations.
        if (RowwiseFusedActivations.Handles(activation))
        {
            if (hasBias)
                for (int i = 0; i < M; i++)
                    for (int j = 0; j < N; j++)
                        output[i * N + j] += bias![j];
            RowwiseFusedActivations.ApplyDouble(output, N, M, N, activation, activationParams);
            return;
        }

        // Hoist the delegate lookup outside the hot loop
        Func<double, double>? activationFn = hasActivation ? GetDoubleActivation(activation, activationParams) : null;

        for (int i = 0; i < M; i++)
        {
            int rowOffset = i * N;
            for (int j = 0; j < N; j++)
            {
                double val = output[rowOffset + j];
                if (hasBias) val += bias![j];
                if (activationFn != null) val = activationFn(val);
                output[rowOffset + j] = val;
            }
        }
    }

    /// <summary>OCP-compliant double activation dispatch table.</summary>
    private static readonly Dictionary<FusedActivationType, Func<double, double>> _doubleActivations = new()
    {
        { FusedActivationType.None, x => x },
        // NaN-preserving: see _floatActivations comment above.
        { FusedActivationType.ReLU, x => x < 0.0 ? 0.0 : x },
        { FusedActivationType.GELU, ApplyGeluDouble },
        { FusedActivationType.Sigmoid, x => 1.0 / (1.0 + Math.Exp(-x)) },
        { FusedActivationType.Tanh, Math.Tanh },
        { FusedActivationType.LeakyReLU, x => x > 0.0 ? x : 0.01 * x },
        { FusedActivationType.Swish, x => x / (1.0 + Math.Exp(-x)) },
        { FusedActivationType.ELU, ApplyEluDouble },
        { FusedActivationType.SELU, ApplySeluDouble },
        { FusedActivationType.Softplus, ApplySoftplusDouble },
        { FusedActivationType.Mish, ApplyMishDouble },
        { FusedActivationType.HardSwish, ApplyHardSwishDouble },
        { FusedActivationType.HardSigmoid, ApplyHardSigmoidDouble },
        { FusedActivationType.HardTanh, ApplyHardTanhDouble },
        { FusedActivationType.ReLU6, x => x < 0.0 ? 0.0 : (x > 6.0 ? 6.0 : x) },
        { FusedActivationType.SoftSign, x => x / (1.0 + Math.Abs(x)) },
        // Softmax is NOT pointwise — must not appear here.
    };

    /// <summary>Gets the double activation function delegate for use in tight loops.
    /// Resolve once outside the loop, then call the returned delegate per element.</summary>
    internal static Func<double, double> GetDoubleActivation(FusedActivationType activation, FusedActivationParams? p = null)
    {
        switch (activation)
        {
            case FusedActivationType.LeakyReLU when p?.Alpha is float la:
                return x => x > 0.0 ? x : la * x;
            case FusedActivationType.RReLU:
            {
                double a = p?.Alpha ?? 0.22916667f;
                return x => x > 0.0 ? x : a * x;
            }
            case FusedActivationType.ELU when p?.Alpha is float ea:
                return x => x > 0.0 ? x : ea * (Math.Exp(x) - 1.0);
            case FusedActivationType.CELU:
            {
                double a = p?.Alpha ?? 1f;
                if (!(a > 0.0))
                    throw new ArgumentOutOfRangeException(nameof(p), "CELU alpha must be > 0 (the activation divides by it).");
                return x => x >= 0.0 ? x : a * (Math.Exp(x / a) - 1.0);
            }
            case FusedActivationType.ThresholdedReLU:
            {
                double t = p?.Theta ?? 1f;
                return x => x > t ? x : 0.0;
            }
            case FusedActivationType.ScaledTanh:
            {
                double a = p?.Alpha ?? 1f, b = p?.Beta ?? 1f;
                return x => a * Math.Tanh(b * x);
            }
            case FusedActivationType.Sign:
                return x => x < 0.0 ? -1.0 : (x > 0.0 ? 1.0 : 0.0);
            case FusedActivationType.BentIdentity:
                return x => 0.5 * (Math.Sqrt(x * x + 1.0) - 1.0) + x;
            case FusedActivationType.Gaussian:
                return x => Math.Exp(-x * x);
            case FusedActivationType.LiSHT:
                return x => x * Math.Tanh(x);
            case FusedActivationType.ISRU:
            {
                double a = p?.Alpha ?? 1f;
                return x => x / Math.Sqrt(1.0 + a * x * x);
            }
            case FusedActivationType.SQRBF:
            {
                double b = p?.Beta ?? 1f;
                return x => Math.Exp(-b * x * x);
            }
            case FusedActivationType.BinarySpiking:
            {
                double t = p?.Theta ?? 1f;
                return x => x >= t ? 1.0 : 0.0;
            }
        }
        if (_doubleActivations.TryGetValue(activation, out var fn))
            return fn;
        throw new ArgumentException($"No double activation registered for type: {activation}");
    }

    /// <summary>Double-precision f'(x) for the pointwise fused activation — exact analytic
    /// derivative of the matching <see cref="GetDoubleActivation"/> form. See the float
    /// overload for the Sign/BinarySpiking note.</summary>
    internal static Func<double, double> GetDoubleActivationDerivative(FusedActivationType activation, FusedActivationParams? p = null)
    {
        switch (activation)
        {
            case FusedActivationType.LeakyReLU:
            {
                double a = p?.Alpha ?? 0.01;
                return x => x > 0.0 ? 1.0 : a;
            }
            case FusedActivationType.RReLU:
            {
                double a = p?.Alpha ?? 0.22916667f;  // the forward's (float) slope, so f' is the derivative of f
                return x => x > 0.0 ? 1.0 : a;
            }
            case FusedActivationType.ELU:
            {
                double a = p?.Alpha ?? 1.0;
                return x => x > 0.0 ? 1.0 : a * Math.Exp(x);
            }
            case FusedActivationType.SELU:
                return x => 1.0507009873554805 * (x > 0.0 ? 1.0 : 1.6732632423543772 * Math.Exp(x));
            case FusedActivationType.CELU:
            {
                double a = p?.Alpha ?? 1.0;
                if (!(a > 0.0))
                    throw new ArgumentOutOfRangeException(nameof(p), "CELU alpha must be > 0 (the activation divides by it).");
                return x => x >= 0.0 ? 1.0 : Math.Exp(x / a);
            }
            case FusedActivationType.Softplus:
                return x => x > 20.0 ? 1.0 : 1.0 / (1.0 + Math.Exp(-x));
            case FusedActivationType.Mish:
                return x =>
                {
                    double sp = ApplySoftplusDouble(x);
                    double t = Math.Tanh(sp);
                    double sig = x > 20.0 ? 1.0 : 1.0 / (1.0 + Math.Exp(-x));
                    return t + x * sig * (1.0 - t * t);
                };
            case FusedActivationType.HardSwish:
                return x => x < -3.0 ? 0.0 : (x > 3.0 ? 1.0 : (2.0 * x + 3.0) / 6.0);
            case FusedActivationType.HardSigmoid:
                return x => (x > -3.0 && x < 3.0) ? 1.0 / 6.0 : 0.0;
            case FusedActivationType.HardTanh:
                return x => (x > -1.0 && x < 1.0) ? 1.0 : 0.0;
            case FusedActivationType.ReLU6:
                return x => (x > 0.0 && x < 6.0) ? 1.0 : 0.0;
            case FusedActivationType.SoftSign:
                return x => { double d = 1.0 + Math.Abs(x); return 1.0 / (d * d); };
            case FusedActivationType.ThresholdedReLU:
            {
                double t = p?.Theta ?? 1.0;
                return x => x > t ? 1.0 : 0.0;
            }
            case FusedActivationType.ScaledTanh:
            {
                double a = p?.Alpha ?? 1.0, b = p?.Beta ?? 1.0;
                return x => { double th = Math.Tanh(b * x); return a * b * (1.0 - th * th); };
            }
            case FusedActivationType.BentIdentity:
                return x => x / (2.0 * Math.Sqrt(x * x + 1.0)) + 1.0;
            case FusedActivationType.Gaussian:
                return x => -2.0 * x * Math.Exp(-x * x);
            case FusedActivationType.LiSHT:
                return x => { double t = Math.Tanh(x); return t + x * (1.0 - t * t); };
            case FusedActivationType.ISRU:
            {
                double a = p?.Alpha ?? 1.0;
                return x => { double denom = 1.0 + a * x * x; return 1.0 / (denom * Math.Sqrt(denom)); };
            }
            case FusedActivationType.SQRBF:
            {
                double b = p?.Beta ?? 1.0;
                return x => -2.0 * b * x * Math.Exp(-b * x * x);
            }
            case FusedActivationType.Sign:
            case FusedActivationType.BinarySpiking:
                return _ => 0.0;  // derivative 0 a.e.; documented hard nonlinearity
        }
        throw new ArgumentException($"No double activation derivative registered for type: {activation}");
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private static double ApplyGeluDouble(double x)
    {
        const double sqrt2OverPi = 0.7978845608028654;
        const double coeff = 0.044715;

        double xCubed = x * x * x;
        double inner = sqrt2OverPi * (x + coeff * xCubed);
        return 0.5 * x * (1.0 + Math.Tanh(inner));
    }

    [MethodImpl(Hot)]
    private static double ApplyEluDouble(double x) => x > 0.0 ? x : Math.Exp(x) - 1.0;
    [MethodImpl(Hot)]
    private static double ApplySeluDouble(double x) => 1.0507009873554805 * (x > 0.0 ? x : 1.6732632423543772 * (Math.Exp(x) - 1.0));
    [MethodImpl(Hot)]
    private static double ApplySoftplusDouble(double x) => Math.Max(x, 0.0) + Math.Log(1.0 + Math.Exp(-Math.Abs(x)));
    [MethodImpl(Hot)]
    private static double ApplyMishDouble(double x) => x * Math.Tanh(ApplySoftplusDouble(x));
    [MethodImpl(Hot)]
    private static double ApplyHardSwishDouble(double x)
    {
        double t = (x + 3.0) / 6.0;
        t = t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
        return x * t;
    }
    [MethodImpl(Hot)]
    private static double ApplyHardSigmoidDouble(double x)
    {
        double t = (x + 3.0) / 6.0;
        return t < 0.0 ? 0.0 : (t > 1.0 ? 1.0 : t);
    }
    [MethodImpl(Hot)]
    private static double ApplyHardTanhDouble(double x) => x < -1.0 ? -1.0 : (x > 1.0 ? 1.0 : x);

    #endregion

    #region Fused LoRA Forward (Issue #301 — Workstream 1)

    /// <summary>
    /// Fused LoRA-adapter forward pass.
    /// Computes <c>output = baseOutput + scaling · (input · A · B)</c> in a
    /// single pass with no <c>[batch, rank]</c> intermediate materialised.
    ///
    /// <para>Replaces the 5-call decomposed sequence:</para>
    /// <code>
    /// intermed = MatMul(input, A)            // [batch, rank]
    /// delta    = MatMul(intermed, B)         // [batch, out]
    /// scaled   = MultiplyScalar(delta, α)
    /// output   = Add(baseOutput, scaled)
    /// </code>
    /// </summary>
    /// <param name="input">Input tensor, shape <c>[batch, in]</c>.</param>
    /// <param name="baseOutput">Pre-computed <c>base.Forward(input)</c>,
    /// shape <c>[batch, out]</c>. Read-only.</param>
    /// <param name="loraA">LoRA-A factor, shape <c>[in, rank]</c>, row-major.</param>
    /// <param name="loraB">LoRA-B factor, shape <c>[rank, out]</c>, row-major.</param>
    /// <param name="scaling">LoRA scale (α / rank).</param>
    /// <param name="output">Output tensor, shape <c>[batch, out]</c>; written in place.</param>
    /// <remarks>
    /// Per-row strategy: hold a <c>rank</c>-element accumulator on the stack,
    /// build it via SIMD AXPY against rows of A, then SIMD-AXPY each
    /// rank-weighted column of B into the output row that started as a copy
    /// of baseOutput. Memory traffic vs the decomposed path:
    /// <list type="bullet">
    ///   <item>No <c>[batch, rank]</c> intermed allocation</item>
    ///   <item>No <c>[batch, out]</c> delta allocation</item>
    ///   <item>baseOutput streamed once (not read twice)</item>
    /// </list>
    /// Aliasing: <paramref name="output"/> may alias <paramref name="baseOutput"/>
    /// (in-place over the base), but must not alias <paramref name="input"/>,
    /// <paramref name="loraA"/>, or <paramref name="loraB"/>.
    /// </remarks>
    public static void FusedLoRAForward(
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> input,
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> baseOutput,
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> loraA,
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> loraB,
        float scaling,
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> output)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (baseOutput is null) throw new ArgumentNullException(nameof(baseOutput));
        if (loraA is null) throw new ArgumentNullException(nameof(loraA));
        if (loraB is null) throw new ArgumentNullException(nameof(loraB));
        if (output is null) throw new ArgumentNullException(nameof(output));

        // Shape contracts: [batch, in] · [in, rank] · [rank, out] → [batch, out]
        if (input.Rank != 2) throw new ArgumentException("input must be rank-2 [batch, in].", nameof(input));
        if (loraA.Rank != 2) throw new ArgumentException("loraA must be rank-2 [in, rank].", nameof(loraA));
        if (loraB.Rank != 2) throw new ArgumentException("loraB must be rank-2 [rank, out].", nameof(loraB));
        if (baseOutput.Rank != 2) throw new ArgumentException("baseOutput must be rank-2 [batch, out].", nameof(baseOutput));
        if (output.Rank != 2) throw new ArgumentException("output must be rank-2 [batch, out].", nameof(output));

        int batch = input.Shape[0];
        int inFeat = input.Shape[1];
        int rank = loraA.Shape[1];
        int outFeat = loraB.Shape[1];

        if (loraA.Shape[0] != inFeat)
            throw new ArgumentException(
                $"loraA inner dim {loraA.Shape[0]} must equal input.Shape[1] {inFeat}.", nameof(loraA));
        if (loraB.Shape[0] != rank)
            throw new ArgumentException(
                $"loraB inner dim {loraB.Shape[0]} must equal loraA.Shape[1] {rank}.", nameof(loraB));
        if (baseOutput.Shape[0] != batch || baseOutput.Shape[1] != outFeat)
            throw new ArgumentException(
                $"baseOutput shape [{baseOutput.Shape[0]}, {baseOutput.Shape[1]}] must equal [batch, out] = [{batch}, {outFeat}].",
                nameof(baseOutput));
        if (output.Shape[0] != batch || output.Shape[1] != outFeat)
            throw new ArgumentException(
                $"output shape [{output.Shape[0]}, {output.Shape[1]}] must equal [batch, out] = [{batch}, {outFeat}].",
                nameof(output));

        // Stack-allocation budget: per-batch-row accumulator is `rank`
        // floats. Cap at 256 (1 KB) for stackalloc safety; above that, fall
        // back to a heap rented array per row. Typical LoRA rank is 4–32
        // so the stackalloc path covers the entire common case.
        const int StackallocRankCap = 256;

        var inArr = input.GetDataArray() as float[]
            ?? throw new InvalidOperationException("input data array missing — non-blittable storage.");
        var baseArr = baseOutput.GetDataArray() as float[]
            ?? throw new InvalidOperationException("baseOutput data array missing.");
        var aArr = loraA.GetDataArray() as float[]
            ?? throw new InvalidOperationException("loraA data array missing.");
        var bArr = loraB.GetDataArray() as float[]
            ?? throw new InvalidOperationException("loraB data array missing.");
        var outArr = output.GetDataArrayForWrite() as float[]
            ?? throw new InvalidOperationException("output data array missing.");

        bool stackallocOk = rank <= StackallocRankCap;
        // Parallel threshold: per-row work is roughly (in*rank + rank*out)
        // FMAs. Below this we run sequentially to avoid Parallel.For
        // dispatch overhead on tiny LoRA shapes (rank=4, in=out=128).
        long rowWork = (long)inFeat * rank + (long)rank * outFeat;
        bool parallel = batch >= 4 && rowWork * batch >= PARALLEL_THRESHOLD;

        if (parallel)
        {
            CpuParallelSettings.ParallelForOrSerial(0, batch, rowWork * batch, b =>
                FusedLoRAProcessRow(inArr, baseArr, aArr, bArr, outArr,
                    b, inFeat, rank, outFeat, scaling, stackallocOk));
        }
        else
        {
            for (int b = 0; b < batch; b++)
                FusedLoRAProcessRow(inArr, baseArr, aArr, bArr, outArr,
                    b, inFeat, rank, outFeat, scaling, stackallocOk);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FusedLoRAProcessRow(
        float[] input, float[] baseOutput, float[] A, float[] B, float[] output,
        int row, int inFeat, int rank, int outFeat, float scaling, bool stackallocOk)
    {
        int inputBase = row * inFeat;
        int rowBase = row * outFeat;

        // Stage 1 — build acc[rank] = input_row · A.
        // Outer-product accumulation: for each i, broadcast input[i] and
        // SIMD-AXPY A_row[i, :] into acc. This walks A in row-major order
        // (cache-friendly) and lets the SIMD width run along the rank
        // dimension (which is small but contiguous).
        if (stackallocOk)
        {
            Span<float> acc = stackalloc float[rank];
            acc.Clear();
            FusedLoRABuildAcc(input.AsSpan(inputBase, inFeat),
                A.AsSpan(0, inFeat * rank), rank, acc);
            FusedLoRAEmitRow(baseOutput.AsSpan(rowBase, outFeat),
                B.AsSpan(0, rank * outFeat),
                output.AsSpan(rowBase, outFeat),
                rank, outFeat, scaling, acc);
        }
        else
        {
            // rank > 256 is unusual for LoRA; rent a heap buffer.
            var rented = System.Buffers.ArrayPool<float>.Shared.Rent(rank);
            try
            {
                Array.Clear(rented, 0, rank);
                FusedLoRABuildAcc(input.AsSpan(inputBase, inFeat),
                    A.AsSpan(0, inFeat * rank), rank, rented.AsSpan(0, rank));
                FusedLoRAEmitRow(baseOutput.AsSpan(rowBase, outFeat),
                    B.AsSpan(0, rank * outFeat),
                    output.AsSpan(rowBase, outFeat),
                    rank, outFeat, scaling, rented.AsSpan(0, rank));
            }
            finally
            {
                System.Buffers.ArrayPool<float>.Shared.Return(rented);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FusedLoRABuildAcc(
        ReadOnlySpan<float> inputRow, ReadOnlySpan<float> A,
        int rank, Span<float> acc)
    {
        int inFeat = inputRow.Length;
        for (int i = 0; i < inFeat; i++)
        {
            float xi = inputRow[i];
            // acc += xi * A_row[i, :]
            FusedLoRAAxpy(xi, A.Slice(i * rank, rank), acc);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FusedLoRAEmitRow(
        ReadOnlySpan<float> baseRow, ReadOnlySpan<float> B,
        Span<float> outputRow, int rank, int outFeat, float scaling,
        ReadOnlySpan<float> acc)
    {
        // output_row = baseRow (start point), then add scaling · (acc · B).
        // baseRow.CopyTo(outputRow) handles both the disjoint case and the
        // alias-as-baseOutput case — Span.CopyTo routes to Buffer.Memmove
        // which is overlap-safe.
        baseRow.CopyTo(outputRow);
        // For each rank k, AXPY (scaling · acc[k]) · B_row[k, :] into output.
        for (int k = 0; k < rank; k++)
        {
            float scale = scaling * acc[k];
            if (scale == 0f) continue; // skip zero-weighted rows entirely
            FusedLoRAAxpy(scale, B.Slice(k * outFeat, outFeat), outputRow);
        }
    }

    /// <summary>
    /// SIMD AXPY: <c>y += a · x</c>. Vector256 hot path on AVX2,
    /// Vector128 fallback on SSE/NEON, scalar tail.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FusedLoRAAxpy(float a, ReadOnlySpan<float> x, Span<float> y)
    {
        int len = x.Length;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Vector256.IsHardwareAccelerated && len >= Vector256<float>.Count)
        {
            var vA = Vector256.Create(a);
            int vCount = len - (len % Vector256<float>.Count);
            for (; i < vCount; i += Vector256<float>.Count)
            {
                var vx = Vector256.LoadUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(x), (nuint)i);
                var vy = Vector256.LoadUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(y), (nuint)i);
                var r = Vector256.Add(vy, Vector256.Multiply(vA, vx));
                r.StoreUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(y), (nuint)i);
            }
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<float>.Count)
        {
            var vA = Vector128.Create(a);
            int vCount = len - (len % Vector128<float>.Count);
            for (; i < vCount; i += Vector128<float>.Count)
            {
                var vx = Vector128.LoadUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(x), (nuint)i);
                var vy = Vector128.LoadUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(y), (nuint)i);
                var r = Vector128.Add(vy, Vector128.Multiply(vA, vx));
                r.StoreUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(y), (nuint)i);
            }
        }
#endif
        for (; i < len; i++) y[i] += a * x[i];
    }

    #endregion

    #region Fused DDIM Step (Issue #301 — Workstream 2)

    /// <summary>
    /// Fused DDIM denoising step.
    /// Computes <c>x_{t-1} = sqrt(ᾱ_{t-1}) · x_0_pred + sqrt(1 - ᾱ_{t-1}) · ε_θ</c>
    /// where <c>x_0_pred = (x_t − sqrt(1 - ᾱ_t) · ε_θ) / sqrt(ᾱ_t)</c>.
    ///
    /// <para>Substituting and collapsing into a single coefficient form:
    /// <c>x_{t-1} = c_xt · x_t + c_eps · ε_θ</c> where
    /// <c>c_xt = sqrt(ᾱ_{t-1}) / sqrt(ᾱ_t)</c> and
    /// <c>c_eps = sqrt(1 - ᾱ_{t-1}) - sqrt(1 - ᾱ_t) · sqrt(ᾱ_{t-1}) / sqrt(ᾱ_t)</c>.
    /// One SIMD elementwise pass — replaces the 5–10 op sampler-update path.</para>
    /// </summary>
    /// <param name="xT">Current latent <c>x_t</c>, any rank, contiguous.</param>
    /// <param name="epsilonTheta">Noise predictor output, same shape as <paramref name="xT"/>.</param>
    /// <param name="alphaBarT">Schedule constant <c>ᾱ_t</c>, must be in (0, 1].</param>
    /// <param name="alphaBarTMinus1">Schedule constant <c>ᾱ_{t-1}</c>, must be in [0, 1].
    /// At <c>t = 1</c> the previous step is the clean image: pass 1.0.</param>
    /// <param name="xTMinus1">Output <c>x_{t-1}</c>, same shape as <paramref name="xT"/>; written in place.</param>
    public static void FusedDDIMStep(
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> xT,
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> epsilonTheta,
        float alphaBarT,
        float alphaBarTMinus1,
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> xTMinus1)
    {
        if (xT is null) throw new ArgumentNullException(nameof(xT));
        if (epsilonTheta is null) throw new ArgumentNullException(nameof(epsilonTheta));
        if (xTMinus1 is null) throw new ArgumentNullException(nameof(xTMinus1));

        int len = xT.Length;
        if (epsilonTheta.Length != len)
            throw new ArgumentException(
                $"epsilonTheta length {epsilonTheta.Length} must equal xT length {len}.", nameof(epsilonTheta));
        if (xTMinus1.Length != len)
            throw new ArgumentException(
                $"xTMinus1 length {xTMinus1.Length} must equal xT length {len}.", nameof(xTMinus1));

        // ᾱ_t ∈ (0, 1] — closed at 1 (initial pure-noise step), open at
        // 0 because we divide by sqrt(ᾱ_t). ᾱ_{t-1} ∈ [0, 1] because the
        // previous step can in principle be the clean image with ᾱ=1
        // (the DDIM final step) or the limit ᾱ=0; both endpoints are
        // numerically fine — only ᾱ_t == 0 is unsafe.
        if (!(alphaBarT > 0f && alphaBarT <= 1f))
            throw new ArgumentOutOfRangeException(nameof(alphaBarT),
                $"alphaBarT must be in (0, 1]; got {alphaBarT}.");
        if (!(alphaBarTMinus1 >= 0f && alphaBarTMinus1 <= 1f))
            throw new ArgumentOutOfRangeException(nameof(alphaBarTMinus1),
                $"alphaBarTMinus1 must be in [0, 1]; got {alphaBarTMinus1}.");
        // DDIM is a denoising (backward-time) sampler: at step t-1 the latent
        // is closer to the clean image so its signal level ᾱ_{t-1} must be
        // >= ᾱ_t. Reversed inputs would silently produce a noise-adding step
        // (the c_eps coefficient flips sign), corrupting the sample.
        if (alphaBarTMinus1 < alphaBarT)
            throw new ArgumentException(
                $"alphaBarTMinus1 ({alphaBarTMinus1}) must be >= alphaBarT ({alphaBarT}); " +
                "DDIM steps backward in time, so the previous step has more signal.",
                nameof(alphaBarTMinus1));

        // Pre-collapse the two-stage formula into per-element coefficients.
        // Doing this in double avoids catastrophic cancellation at the
        // very small-noise tail (alphaBarT very close to 1) where
        // sqrt(1 - alphaBarT) is a small number subtracted from another
        // small number.
        double sqrtAt = Math.Sqrt(alphaBarT);
        double sqrtAtMinus1 = Math.Sqrt(alphaBarTMinus1);
        double sqrtOneMinusAt = Math.Sqrt(1.0 - alphaBarT);
        double sqrtOneMinusAtMinus1 = Math.Sqrt(1.0 - alphaBarTMinus1);
        float cXt = (float)(sqrtAtMinus1 / sqrtAt);
        float cEps = (float)(sqrtOneMinusAtMinus1 - sqrtOneMinusAt * sqrtAtMinus1 / sqrtAt);

        var xtArr = ReadOnlyKernelArray.Of(xT.ReadFlattened()) as float[]
            ?? throw new InvalidOperationException("xT data array missing.");
        var epsArr = ReadOnlyKernelArray.Of(epsilonTheta.ReadFlattened()) as float[]
            ?? throw new InvalidOperationException("epsilonTheta data array missing.");
        var outArr = xTMinus1.GetDataArray() as float[]
            ?? throw new InvalidOperationException("xTMinus1 data array missing.");

        FusedDDIMStepInner(xtArr.AsSpan(0, len), epsArr.AsSpan(0, len),
            outArr.AsSpan(0, len), cXt, cEps);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FusedDDIMStepInner(
        ReadOnlySpan<float> xT, ReadOnlySpan<float> epsilon,
        Span<float> output, float cXt, float cEps)
    {
        int len = xT.Length;
        int i = 0;
#if NET5_0_OR_GREATER
        if (Vector256.IsHardwareAccelerated && len >= Vector256<float>.Count)
        {
            var vCxt = Vector256.Create(cXt);
            var vCeps = Vector256.Create(cEps);
            int vCount = len - (len % Vector256<float>.Count);
            for (; i < vCount; i += Vector256<float>.Count)
            {
                var vx = Vector256.LoadUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(xT), (nuint)i);
                var ve = Vector256.LoadUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(epsilon), (nuint)i);
                var r = Vector256.Add(Vector256.Multiply(vCxt, vx), Vector256.Multiply(vCeps, ve));
                r.StoreUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(output), (nuint)i);
            }
        }
        else if (Vector128.IsHardwareAccelerated && len >= Vector128<float>.Count)
        {
            var vCxt = Vector128.Create(cXt);
            var vCeps = Vector128.Create(cEps);
            int vCount = len - (len % Vector128<float>.Count);
            for (; i < vCount; i += Vector128<float>.Count)
            {
                var vx = Vector128.LoadUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(xT), (nuint)i);
                var ve = Vector128.LoadUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(epsilon), (nuint)i);
                var r = Vector128.Add(Vector128.Multiply(vCxt, vx), Vector128.Multiply(vCeps, ve));
                r.StoreUnsafe(
                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(output), (nuint)i);
            }
        }
#endif
        for (; i < len; i++) output[i] = cXt * xT[i] + cEps * epsilon[i];
    }

    #endregion

    #region Fused Sparse Linear (Issue #301 — Workstream 3)

    /// <summary>
    /// Fused sparse-linear forward.
    /// Computes <c>output[b, j] = activation(sum_{k where mask[j,k]=1} input[b, k] · W[j, k] + bias[j])</c>
    /// over CSR-format sparse weights, achieving FLOPs proportional to <c>nnz</c>
    /// rather than <c>in · out</c>.
    /// </summary>
    /// <param name="input">Dense input, shape <c>[batch, in]</c>.</param>
    /// <param name="sparseRowOffsets">CSR row pointers, length <c>out + 1</c>.
    /// <c>sparseRowOffsets[j]</c> is the starting index in
    /// <paramref name="sparseColIndices"/> / <paramref name="sparseValues"/>
    /// for output row <c>j</c>; <c>sparseRowOffsets[out]</c> equals total nnz.</param>
    /// <param name="sparseColIndices">Column indices into the input feature
    /// axis, length nnz. Each <c>sparseColIndices[p] ∈ [0, in)</c>. Rows may be
    /// unsorted. Entries are accumulated in column order, retaining input order for ties.</param>
    /// <param name="sparseValues">Non-zero weight values, length nnz.</param>
    /// <param name="bias">Optional bias of length out. <c>null</c> = no bias.</param>
    /// <param name="activation">Fused activation applied after the bias add.</param>
    /// <param name="output">Dense output, shape <c>[batch, out]</c>; written in place.</param>
    public static void FusedSparseLinear(
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> input,
        int[] sparseRowOffsets,
        int[] sparseColIndices,
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> sparseValues,
        AiDotNet.Tensors.LinearAlgebra.Tensor<float>? bias,
        FusedActivationType activation,
        AiDotNet.Tensors.LinearAlgebra.Tensor<float> output)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (sparseRowOffsets is null) throw new ArgumentNullException(nameof(sparseRowOffsets));
        if (sparseColIndices is null) throw new ArgumentNullException(nameof(sparseColIndices));
        if (sparseValues is null) throw new ArgumentNullException(nameof(sparseValues));
        if (output is null) throw new ArgumentNullException(nameof(output));

        if (input.Rank != 2) throw new ArgumentException("input must be rank-2 [batch, in].", nameof(input));
        if (output.Rank != 2) throw new ArgumentException("output must be rank-2 [batch, out].", nameof(output));

        int batch = input.Shape[0];
        int inFeat = input.Shape[1];
        int outFeat = output.Shape[1];
        if (output.Shape[0] != batch)
            throw new ArgumentException(
                $"output.Shape[0] ({output.Shape[0]}) must equal input.Shape[0] ({batch}).", nameof(output));

        if (sparseRowOffsets.Length != outFeat + 1)
            throw new ArgumentException(
                $"sparseRowOffsets length {sparseRowOffsets.Length} must equal out+1 ({outFeat + 1}).",
                nameof(sparseRowOffsets));
        if (sparseRowOffsets[0] != 0)
            throw new ArgumentException("sparseRowOffsets[0] must be 0.", nameof(sparseRowOffsets));
        for (int i = 1; i < sparseRowOffsets.Length; i++)
        {
            if (sparseRowOffsets[i] < sparseRowOffsets[i - 1])
                throw new ArgumentException(
                    $"sparseRowOffsets must be monotonically non-decreasing; index {i - 1}={sparseRowOffsets[i - 1]}, index {i}={sparseRowOffsets[i]}.",
                    nameof(sparseRowOffsets));
        }

        int nnz = sparseRowOffsets[outFeat];
        if (nnz < 0)
            throw new ArgumentException($"CSR nnz must be non-negative; got {nnz}.", nameof(sparseRowOffsets));
        if (sparseColIndices.Length < nnz)
            throw new ArgumentException(
                $"sparseColIndices length {sparseColIndices.Length} < nnz {nnz}.", nameof(sparseColIndices));
        if (sparseValues.Length < nnz)
            throw new ArgumentException(
                $"sparseValues length {sparseValues.Length} < nnz {nnz}.", nameof(sparseValues));
        if (bias is not null && bias.Length != outFeat)
            throw new ArgumentException(
                $"bias length {bias.Length} must equal out ({outFeat}).", nameof(bias));

        var inArr = input.GetDataArray() as float[]
            ?? throw new InvalidOperationException("input data array missing.");
        var valArr = sparseValues.GetDataArray() as float[]
            ?? throw new InvalidOperationException("sparseValues data array missing.");
        var biasArr = bias?.GetDataArray() as float[];
        var outArr = output.GetDataArrayForWrite() as float[]
            ?? throw new InvalidOperationException("output data array missing.");

        // The reduction walks K panels in column order. Compiled CSR already has
        // that order. Check caller-supplied rows in the existing validation pass.
        var sourceColumns = sparseColIndices;
        var sourceValues = valArr;
        for (int j = 0; j < outFeat; j++)
        {
            int start = sparseRowOffsets[j], end = sparseRowOffsets[j + 1];
            int previous = -1;
            bool unsorted = false;
            for (int p = start; p < end; p++)
            {
                int col = sourceColumns[p];
                if ((uint)col >= (uint)inFeat)
                    throw new ArgumentException(
                        $"sparseColIndices[{p}] = {col} out of range [0, {inFeat}).",
                        nameof(sparseColIndices));
                unsorted |= col < previous;
                previous = col;
            }
            if (unsorted)
                OrderSparseRow(sourceColumns, sourceValues, start, end, nnz, ref sparseColIndices, ref valArr);
        }

        // OCP: resolve the activation delegate ONCE via the existing
        // _floatActivations registry (line ~1198) so adding a new
        // activation type doesn't require touching this kernel — the
        // registry is the single source of truth for the open extension
        // axis. Per-element invocation pays one virtual dispatch on the
        // delegate; the registry path is what FusedGemmBiasActivation,
        // FusedLayerNormActivation, etc. all use.
        var activationFn = (activation == FusedActivationType.None || activation == FusedActivationType.ReLU)
            ? null
            : GetFloatActivation(activation);

        // Per-(batch, output-row) work is `nnz_per_row` FMAs. We parallelise
        // over the FLAT (batch, outRow) index — not just batch — so that
        // batch=1 (the latency-sensitive sparse-inference regime) can still
        // use multiple cores when outFeat is large. The dispatch threshold
        // amortises across nnz/row · totalRows since per-row work scales
        // with row sparsity.
        long totalWork = (long)batch * outFeat;
        var reduction = new SparseReduction(batch, inFeat, outFeat);
        bool parallel = totalWork >= PARALLEL_THRESHOLD;
        if (parallel)
        {
            int totalRows = batch * outFeat;
            CpuParallelSettings.ParallelForOrSerial(0, totalRows, totalWork, idx =>
            {
                int b = idx / outFeat;
                int j = idx - b * outFeat;
                FusedSparseLinearOneRow(inArr, sparseRowOffsets, sparseColIndices,
                    valArr, biasArr, outArr, reduction, b, j, inFeat, outFeat, activation, activationFn);
            });
        }
        else
        {
            for (int b = 0; b < batch; b++)
                FusedSparseLinearProcessRow(inArr, sparseRowOffsets, sparseColIndices,
                    valArr, biasArr, outArr, reduction, b, inFeat, outFeat, activation, activationFn);
        }
    }

    // Use the destination column buffer as an indirect sort, preserving the original
    // order of duplicate entries. Allocate the two private arrays only on first inversion.
    private static void OrderSparseRow(int[] sourceColumns, float[] sourceValues,
        int start, int end, int nnz, ref int[] columns, ref float[] values)
    {
        if (ReferenceEquals(sourceColumns, columns))
        {
            columns = new int[nnz];
            values = new float[nnz];
            Array.Copy(sourceColumns, columns, nnz);
            Array.Copy(sourceValues, values, nnz);
        }

        for (int p = start; p < end; p++) columns[p] = p;
        Array.Sort(columns, start, end - start, System.Collections.Generic.Comparer<int>.Create((a, b) =>
        {
            int comparison = sourceColumns[a].CompareTo(sourceColumns[b]);
            return comparison != 0 ? comparison : a.CompareTo(b);
        }));
        for (int p = start; p < end; p++)
        {
            int index = columns[p];
            columns[p] = sourceColumns[index];
            values[p] = sourceValues[index];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FusedSparseLinearProcessRow(
        float[] input, int[] rowOffsets, int[] colIndices, float[] values,
        float[]? bias, float[] output,
        in SparseReduction reduction, int batchIdx, int inFeat, int outFeat, FusedActivationType activation, Func<float, float>? activationFn)
    {
        int inputBase = batchIdx * inFeat;
        int outputBase = batchIdx * outFeat;
        ref int rowRef = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(rowOffsets.AsSpan());
        ref float outRef = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(output.AsSpan());
        bool isRelu = activation == FusedActivationType.ReLU;

        for (int j = 0; j < outFeat; j++)
        {
            int start = Unsafe.Add(ref rowRef, j);
            int end = Unsafe.Add(ref rowRef, j + 1);
            float sum = SparseDot(input, colIndices, values, inputBase, start, end, reduction, batchIdx, j);
            if (bias is not null) sum += bias[j];
            if (activationFn is not null)
                sum = activationFn(sum);
            else if (isRelu && sum < 0f)
                sum = 0f;
            Unsafe.Add(ref outRef, outputBase + j) = sum;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FusedSparseLinearOneRow(
        float[] input, int[] rowOffsets, int[] colIndices, float[] values,
        float[]? bias, float[] output,
        in SparseReduction reduction, int batchIdx, int j, int inFeat, int outFeat, FusedActivationType activation, Func<float, float>? activationFn)
    {
        int inputBase = batchIdx * inFeat;
        int outputBase = batchIdx * outFeat;
        int start = rowOffsets[j];
        int end = rowOffsets[j + 1];
        float sum = SparseDot(input, colIndices, values, inputBase, start, end, reduction, batchIdx, j);
        if (bias is not null) sum += bias[j];
        if (activationFn is not null)
            sum = activationFn(sum);
        else if (activation == FusedActivationType.ReLU && sum < 0f)
            sum = 0f;
        output[outputBase + j] = sum;
    }

    private readonly struct SparseReduction
    {
        internal readonly bool Fuse;
        internal readonly int ShortDepth;
        internal readonly int LongDepth;
        internal readonly int ShortLength;
        internal readonly int Slices;
        internal readonly int InputWidth;
        internal readonly bool Wide;
        internal readonly (int Rows, int Columns, int Depth) ScalarPanels;

        internal SparseReduction(int batch, int input, int output)
        {
            (Fuse, ShortDepth, LongDepth, Slices) = SimdGemm.SparseProjectionReduction(batch, input, output);
            ShortLength = input / Slices;
            InputWidth = input;
            var panels = batch >= CpuEngine.BlasManagedParallelMinM
                ? Engines.BlasManaged.BlasManaged.WideProjectionPanels(batch, input, output)
                : null;
            Wide = panels.HasValue;
            ScalarPanels = panels.GetValueOrDefault();
        }
    }

    // Match the dense GEMM that the sparse rewrite replaces. In particular, rounding
    // the product before adding it changes bilinear interpolation near cancellation.
    // The caller applies the bias after the completed product, as in eager execution.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float SparseDot(float[] inputData, int[] columnIndices, float[] weights,
        int inputBase, int start, int end, in SparseReduction reduction, int row, int feature)
    {
        ref float input = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(inputData.AsSpan());
        ref int columns = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(columnIndices.AsSpan());
        ref float values = ref System.Runtime.InteropServices.MemoryMarshal.GetReference(weights.AsSpan());
        if (reduction.Wide)
        {
            var panels = reduction.ScalarPanels;
            int depth = row < panels.Rows && feature < panels.Columns ? panels.Depth : 0;
            double wide = 0;
            int panel = 0;
            for (int p = start; p < end; p++)
            {
                int col = Unsafe.Add(ref columns, p);
                if (depth > 0 && col / depth != panel)
                {
                    wide = (float)wide;
                    panel = col / depth;
                }
                wide += (double)Unsafe.Add(ref input, inputBase + col) * Unsafe.Add(ref values, p);
            }
            return (float)wide;
        }

#if NET5_0_OR_GREATER
        if (reduction.ShortDepth > 0 || reduction.Slices > 1)
        {
            // The dense kernel sums populated K panels inside each slice, then
            // merges the slice partials in order. Work only on stored entries.
            float total = 0f;
            int p = start;
            for (int slice = 0; slice < reduction.Slices && p < end; slice++)
            {
                int first = (int)((long)slice * reduction.InputWidth / reduction.Slices);
                int limit = (int)((long)(slice + 1) * reduction.InputWidth / reduction.Slices);
                int depth = limit - first == reduction.ShortLength ? reduction.ShortDepth : reduction.LongDepth;
                float partial = 0f, part = 0f;
                int panel = 0;
                for (; p < end; p++)
                {
                    int col = Unsafe.Add(ref columns, p);
                    if (col >= limit) break;
                    int index = depth == 0 ? 0 : (col - first) / depth;
                    if (panel != index)
                    {
                        partial += part;
                        part = 0f;
                        panel = index;
                    }
                    float value = Unsafe.Add(ref input, inputBase + col);
                    float weight = Unsafe.Add(ref values, p);
                    part = reduction.Fuse ? MathF.FusedMultiplyAdd(value, weight, part) : part + value * weight;
                }
                total += partial + part;
            }
            return total;
        }
#endif
        float sum = 0f;
        for (int p = start; p < end; p++)
        {
            int col = Unsafe.Add(ref columns, p);
            float value = Unsafe.Add(ref input, inputBase + col);
            float weight = Unsafe.Add(ref values, p);
#if NET5_0_OR_GREATER
            sum = reduction.Fuse ? MathF.FusedMultiplyAdd(value, weight, sum) : sum + value * weight;
#else
            sum += value * weight;
#endif
        }
        return sum;
    }

    #endregion
}
