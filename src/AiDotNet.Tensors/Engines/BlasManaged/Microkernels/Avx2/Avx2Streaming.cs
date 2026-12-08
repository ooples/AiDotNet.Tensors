using AiDotNet.Tensors.Helpers;
using System;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Engines.BlasManaged;

/// <summary>
/// AVX2 streaming microkernel for FP64 and FP32. Reads A and B directly in
/// caller-supplied strides — no pack step. Used by the AVX2 streaming
/// strategy when K is small (typically &lt; 32).
///
/// <para>
/// SIMD-accelerates the NN and TN cases (B is contiguous along N). For NT
/// and TT (B is strided), falls back to <see cref="ScalarStreaming"/> — the
/// strided gather is not worth the AVX2 complexity at this scale.
/// </para>
/// </summary>
internal static class Avx2Streaming
{
    internal const int Fp64ColumnTileWidth = 4;
    internal const int Fp32ColumnTileWidth = 8;

#if NET5_0_OR_GREATER
    /// <summary>Runtime support gate.</summary>
    public static bool IsSupported => Avx2.IsSupported && Fma.IsSupported;

    /// <summary>
    /// Compute C += op(A) · op(B) directly without packing. C is read-modify-write.
    /// </summary>
    [MethodImpl(Hot)]
    public static unsafe void RunFp64(
        ReadOnlySpan<double> a, int lda, bool transA,
        ReadOnlySpan<double> b, int ldb, bool transB,
        Span<double> c, int ldc,
        int m, int n, int k)
    {
        if (!IsSupported)
            throw new PlatformNotSupportedException("Avx2Streaming requires Avx2 + Fma.");

        if (transB)
        {
            // TT: A strided along K — keep scalar (rare).
            if (transA)
            {
                ScalarStreaming.RunFp64(a, lda, transA, b, ldb, transB, c, ldc, m, n, k);
                return;
            }
            // NT (#639): contiguous-K dot product, vectorized. See the FP32 path.
            RunFp64Nt(a, lda, b, ldb, c, ldc, m, n, k);
            return;
        }

        // Sub-D8 — multi-accumulator FP64 streaming. Two SIMD tiers:
        //   4-acc loop: 16 cols per iter (4 Vector256<double> accumulators)
        //   1-acc loop: 4-col tail
        // Then scalar tail for n % 4.
        // FP64 vec width = 4 doubles, so 4-acc covers 16 cols which is the sweet
        // spot for Zen3 FMA pipelining (needs 5+ acc, but 4 + B-load chain is close).
        int nBig = (n / 16) * 16;     // largest multiple of 16 ≤ n
        int nBlocks = n / Fp64ColumnTileWidth;           // 4-col blocks for the tail
        int nBig4_blocks = nBig / Fp64ColumnTileWidth;   // covered by the 4-acc loop

        fixed (double* aPtr = a)
        fixed (double* bPtr = b)
        fixed (double* cPtr = c)
        {
            for (int i = 0; i < m; i++)
            {
                // ── 4-acc SIMD path: 16 cols per iter ──────────────────────────
                for (int jStart = 0; jStart < nBig; jStart += 16)
                {
                    Vector256<double> acc0 = Avx.LoadVector256(cPtr + i * ldc + jStart + 0);
                    Vector256<double> acc1 = Avx.LoadVector256(cPtr + i * ldc + jStart + 4);
                    Vector256<double> acc2 = Avx.LoadVector256(cPtr + i * ldc + jStart + 8);
                    Vector256<double> acc3 = Avx.LoadVector256(cPtr + i * ldc + jStart + 12);
                    for (int kk = 0; kk < k; kk++)
                    {
                        double aval = transA ? aPtr[kk * lda + i] : aPtr[i * lda + kk];
                        Vector256<double> aVec = Vector256.Create(aval);
                        double* bRow = bPtr + kk * ldb + jStart;
                        acc0 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 0), acc0);
                        acc1 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 4), acc1);
                        acc2 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 8), acc2);
                        acc3 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 12), acc3);
                    }
                    Avx.Store(cPtr + i * ldc + jStart + 0, acc0);
                    Avx.Store(cPtr + i * ldc + jStart + 4, acc1);
                    Avx.Store(cPtr + i * ldc + jStart + 8, acc2);
                    Avx.Store(cPtr + i * ldc + jStart + 12, acc3);
                }
                // ── 1-acc SIMD path: remaining 4-col blocks ──
                for (int jb = nBig4_blocks; jb < nBlocks; jb++)
                {
                    int jStart = jb * Fp64ColumnTileWidth;
                    Vector256<double> acc = Avx.LoadVector256(cPtr + i * ldc + jStart);
                    for (int kk = 0; kk < k; kk++)
                    {
                        double aval = transA ? aPtr[kk * lda + i] : aPtr[i * lda + kk];
                        Vector256<double> aVec = Vector256.Create(aval);
                        Vector256<double> bVec = Avx.LoadVector256(bPtr + kk * ldb + jStart);
                        acc = Fma.MultiplyAdd(aVec, bVec, acc);
                    }
                    Avx.Store(cPtr + i * ldc + jStart, acc);
                }
                // Scalar tail for n % 4.
                for (int j = nBlocks * Fp64ColumnTileWidth; j < n; j++)
                {
                    double sum = cPtr[i * ldc + j];
                    for (int kk = 0; kk < k; kk++)
                    {
                        double aval = transA ? aPtr[kk * lda + i] : aPtr[i * lda + kk];
                        sum += aval * bPtr[kk * ldb + j];
                    }
                    cPtr[i * ldc + j] = sum;
                }
            }
        }
    }

    /// <summary>The fewest rows <see cref="RunFp32NnBlocked"/> takes; fewer stream B row by row.</summary>
    internal const int NnBlockedMinRows = 4;

    // K depth and column width of the B tile the blocked path keeps in L1: 256 x 16 floats, 16 KB.
    private const int NnBlockK = 256;
    private const int NnBlockCols = 16;
    private const int NnBlockRows = 4;

    // C[m, n] += A[m, k] * B[k, n] (B row-major, n a multiple of 8): K in NnBlockK slices, then 16-column (or a last
    // 8-column) blocks of B, then 4-row blocks of A, each a register tile of 4 rows x 2 vectors that starts from C and
    // adds k in ascending order, so each output sees exactly the row loop's sequence of operations.
    [MethodImpl(Hot)]
    private static unsafe void RunFp32NnBlocked(
        ReadOnlySpan<float> a, int lda, bool transA,
        ReadOnlySpan<float> b, int ldb,
        Span<float> c, int ldc,
        int m, int n, int k)
    {
        fixed (float* aPtr = a)
        fixed (float* bPtr = b)
        fixed (float* cPtr = c)
        {
            for (int k0 = 0; k0 < k; k0 += NnBlockK)
            {
                int k1 = Math.Min(k, k0 + NnBlockK);
                for (int j = 0; j < n; j += NnBlockCols)
                {
                    bool pair = j + NnBlockCols <= n;
                    int i = 0;
                    for (; i + NnBlockRows <= m; i += NnBlockRows)
                    {
                        float* c0 = cPtr + i * ldc + j, c1 = c0 + ldc, c2 = c1 + ldc, c3 = c2 + ldc;
                        Vector256<float> r0a = Avx.LoadVector256(c0), r1a = Avx.LoadVector256(c1);
                        Vector256<float> r2a = Avx.LoadVector256(c2), r3a = Avx.LoadVector256(c3);
                        Vector256<float> r0b = default, r1b = default, r2b = default, r3b = default;
                        if (pair)
                        {
                            r0b = Avx.LoadVector256(c0 + 8); r1b = Avx.LoadVector256(c1 + 8);
                            r2b = Avx.LoadVector256(c2 + 8); r3b = Avx.LoadVector256(c3 + 8);
                        }
                        for (int kk = k0; kk < k1; kk++)
                        {
                            float* bRow = bPtr + kk * ldb + j;
                            Vector256<float> bA = Avx.LoadVector256(bRow);
                            Vector256<float> a0 = Vector256.Create(transA ? aPtr[kk * lda + i] : aPtr[i * lda + kk]);
                            Vector256<float> a1 = Vector256.Create(transA ? aPtr[kk * lda + i + 1] : aPtr[(i + 1) * lda + kk]);
                            Vector256<float> a2 = Vector256.Create(transA ? aPtr[kk * lda + i + 2] : aPtr[(i + 2) * lda + kk]);
                            Vector256<float> a3 = Vector256.Create(transA ? aPtr[kk * lda + i + 3] : aPtr[(i + 3) * lda + kk]);
                            r0a = Fma.MultiplyAdd(a0, bA, r0a); r1a = Fma.MultiplyAdd(a1, bA, r1a);
                            r2a = Fma.MultiplyAdd(a2, bA, r2a); r3a = Fma.MultiplyAdd(a3, bA, r3a);
                            if (pair)
                            {
                                Vector256<float> bB = Avx.LoadVector256(bRow + 8);
                                r0b = Fma.MultiplyAdd(a0, bB, r0b); r1b = Fma.MultiplyAdd(a1, bB, r1b);
                                r2b = Fma.MultiplyAdd(a2, bB, r2b); r3b = Fma.MultiplyAdd(a3, bB, r3b);
                            }
                        }
                        Avx.Store(c0, r0a); Avx.Store(c1, r1a); Avx.Store(c2, r2a); Avx.Store(c3, r3a);
                        if (pair)
                        {
                            Avx.Store(c0 + 8, r0b); Avx.Store(c1 + 8, r1b); Avx.Store(c2 + 8, r2b); Avx.Store(c3 + 8, r3b);
                        }
                    }
                    for (; i < m; i++)
                    {
                        float* cr = cPtr + i * ldc + j;
                        Vector256<float> ra = Avx.LoadVector256(cr);
                        Vector256<float> rb = pair ? Avx.LoadVector256(cr + 8) : default;
                        for (int kk = k0; kk < k1; kk++)
                        {
                            float* bRow = bPtr + kk * ldb + j;
                            Vector256<float> av = Vector256.Create(transA ? aPtr[kk * lda + i] : aPtr[i * lda + kk]);
                            ra = Fma.MultiplyAdd(av, Avx.LoadVector256(bRow), ra);
                            if (pair) rb = Fma.MultiplyAdd(av, Avx.LoadVector256(bRow + 8), rb);
                        }
                        Avx.Store(cr, ra);
                        if (pair) Avx.Store(cr + 8, rb);
                    }
                }
            }
        }
    }
    /// <summary>
    /// FP32 mirror of <see cref="RunFp64"/>. Uses Vector256&lt;float&gt; (8 lanes).
    ///
    /// <para>
    /// <b>Sub-D6 (#372 follow-up):</b> processes 4 col-blocks (32 cols) per inner
    /// iteration using 4 accumulators in parallel. The FMA latency (4-5 cycles on
    /// Zen3) is hidden by the independent accumulators — peak throughput becomes
    /// ~1 FMA/cycle instead of 1 FMA per 4 cycles. Per-iter K-loop cost is the
    /// same (4 FMAs + 4 B-loads + 1 broadcast), but pipelined.
    /// </para>
    /// </summary>
    [MethodImpl(Hot)]
    public static unsafe void RunFp32(
        ReadOnlySpan<float> a, int lda, bool transA,
        ReadOnlySpan<float> b, int ldb, bool transB,
        Span<float> c, int ldc,
        int m, int n, int k)
    {
        if (!IsSupported)
            throw new PlatformNotSupportedException("Avx2Streaming requires Avx2 + Fma.");

        if (transB)
        {
            // TT (A also transposed): A is strided along K, so the contiguous-K
            // dot product below doesn't apply — keep the scalar reference (rare).
            if (transA)
            {
                ScalarStreaming.RunFp32(a, lda, transA, b, ldb, transB, c, ldc, m, n, k);
                return;
            }
            // NT (#639): C[i,j] += dot(A[i,:K], B[j,:K]). With transB=true, B is [N,K]
            // row-major so B's row j is contiguous along K — same as A's row i. This is
            // the conv-backward dX = dY·Wᵀ shape, which previously fell to the SCALAR
            // kernel for the WHOLE GEMM (no SIMD at all — the top compiled-plan compute
            // frame on an AVX2 box). Vectorize it as an 8-wide FMA dot product, 4 output
            // columns per inner pass so one A-row load feeds four B-row FMAs.
            RunFp32Nt(a, lda, b, ldb, c, ldc, m, n, k);
            return;
        }

        // Several rows over B[K, N]: block K and N so a 256 x 16 tile of B stays in L1 while every 4-row block of A
        // reuses it. Row by row below, each row streamed all of B again: a 32 x 4096 x 4096 product (VGG-11's classifier
        // at batch 32) read its 67 MB of weights 32 times and took 98 ms. The 8-wide column blocks go here; the last
        // n % 8 columns go through the row loop below. Bit-identical to it: every output still starts from C and adds its
        // products in ascending k.
        if (m >= NnBlockedMinRows && n >= Fp32ColumnTileWidth)
        {
            int n8 = n - n % Fp32ColumnTileWidth;
            RunFp32NnBlocked(a, lda, transA, b, ldb, c, ldc, m, n8, k);
            if (n8 == n) return;
            RunFp32(a, lda, transA, b.Slice(n8), ldb, false, c.Slice(n8), ldc, m, n - n8, k);
            return;
        }

        // Sub-D9: for M=1 (gemv pattern, memory-bound), use 4-acc only.
        // The 8-acc inner loop adds register pressure that the compiler spills
        // on M=1 shapes (M=1 means no outer row reuse, so register pressure
        // is the dominant cost vs FMA throughput). 4-acc was the sweet spot
        // in the D6 baseline for these shapes (ResNet50_fc, MobileNetV2_fc).
        int nBig = m == 1 ? 0 : (n / 64) * 64;       // M=1: skip 8-acc loop entirely
        int nBig32 = (n / 32) * 32;     // largest multiple of 32 ≤ n

        fixed (float* aPtr = a)
        fixed (float* bPtr = b)
        fixed (float* cPtr = c)
        {
            for (int i = 0; i < m; i++)
            {
                // ── 8-acc SIMD path: 64 cols per iter ──────────────────────────
                for (int jStart = 0; jStart < nBig; jStart += 64)
                {
                    Vector256<float> acc0 = Avx.LoadVector256(cPtr + i * ldc + jStart + 0);
                    Vector256<float> acc1 = Avx.LoadVector256(cPtr + i * ldc + jStart + 8);
                    Vector256<float> acc2 = Avx.LoadVector256(cPtr + i * ldc + jStart + 16);
                    Vector256<float> acc3 = Avx.LoadVector256(cPtr + i * ldc + jStart + 24);
                    Vector256<float> acc4 = Avx.LoadVector256(cPtr + i * ldc + jStart + 32);
                    Vector256<float> acc5 = Avx.LoadVector256(cPtr + i * ldc + jStart + 40);
                    Vector256<float> acc6 = Avx.LoadVector256(cPtr + i * ldc + jStart + 48);
                    Vector256<float> acc7 = Avx.LoadVector256(cPtr + i * ldc + jStart + 56);
                    for (int kk = 0; kk < k; kk++)
                    {
                        float aval = transA ? aPtr[kk * lda + i] : aPtr[i * lda + kk];
                        Vector256<float> aVec = Vector256.Create(aval);
                        float* bRow = bPtr + kk * ldb + jStart;
                        acc0 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 0), acc0);
                        acc1 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 8), acc1);
                        acc2 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 16), acc2);
                        acc3 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 24), acc3);
                        acc4 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 32), acc4);
                        acc5 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 40), acc5);
                        acc6 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 48), acc6);
                        acc7 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 56), acc7);
                    }
                    Avx.Store(cPtr + i * ldc + jStart + 0, acc0);
                    Avx.Store(cPtr + i * ldc + jStart + 8, acc1);
                    Avx.Store(cPtr + i * ldc + jStart + 16, acc2);
                    Avx.Store(cPtr + i * ldc + jStart + 24, acc3);
                    Avx.Store(cPtr + i * ldc + jStart + 32, acc4);
                    Avx.Store(cPtr + i * ldc + jStart + 40, acc5);
                    Avx.Store(cPtr + i * ldc + jStart + 48, acc6);
                    Avx.Store(cPtr + i * ldc + jStart + 56, acc7);
                }
                // ── 4-acc SIMD path: 32 cols per iter for [nBig, nBig32) ──────
                for (int jStart = nBig; jStart < nBig32; jStart += 32)
                {
                    Vector256<float> acc0 = Avx.LoadVector256(cPtr + i * ldc + jStart + 0);
                    Vector256<float> acc1 = Avx.LoadVector256(cPtr + i * ldc + jStart + 8);
                    Vector256<float> acc2 = Avx.LoadVector256(cPtr + i * ldc + jStart + 16);
                    Vector256<float> acc3 = Avx.LoadVector256(cPtr + i * ldc + jStart + 24);
                    for (int kk = 0; kk < k; kk++)
                    {
                        float aval = transA ? aPtr[kk * lda + i] : aPtr[i * lda + kk];
                        Vector256<float> aVec = Vector256.Create(aval);
                        float* bRow = bPtr + kk * ldb + jStart;
                        acc0 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 0), acc0);
                        acc1 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 8), acc1);
                        acc2 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 16), acc2);
                        acc3 = Fma.MultiplyAdd(aVec, Avx.LoadVector256(bRow + 24), acc3);
                    }
                    Avx.Store(cPtr + i * ldc + jStart + 0, acc0);
                    Avx.Store(cPtr + i * ldc + jStart + 8, acc1);
                    Avx.Store(cPtr + i * ldc + jStart + 16, acc2);
                    Avx.Store(cPtr + i * ldc + jStart + 24, acc3);
                }
            }
            // Columns past the last 32-wide block (all of them when n < 32: a classifier head's 10 outputs).
            if (nBig32 < n) RemainderColumnsFp32(aPtr, lda, transA, bPtr, ldb, cPtr, ldc, m, nBig32, n, k);
        }
    }

    /// <summary>
    /// C[:, j0..n) += op(A) B[:, j0..n) for fewer than 32 columns, four rows at a time over 16-column pairs of vectors
    /// (masked at the edge): eight independent FMA chains per K step against one per row and vector before, when this
    /// tail ran one 8-wide accumulator per row (latency-bound) and scalar columns for n % 8. A 128 x 256 x 10 product
    /// spent ~0.09 ms there. Every element is the same K-ordered FMA chain from C whichever rows share its block, so the
    /// result does not depend on how M or N is partitioned.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void RemainderColumnsFp32([ReadOnlyOperand] float* aPtr, int lda, bool transA, [ReadOnlyOperand] float* bPtr, int ldb, float* cPtr,
        int ldc, int m, int j0, int n, int k)
    {
        // Row step of A along K and between rows.
        int aK = transA ? lda : 1, aRow = transA ? 1 : lda;
        var iota = Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7);
        for (int j = j0; j < n; j += 16)
        {
            int w = Math.Min(16, n - j);
            var m0 = Avx2.CompareGreaterThan(Vector256.Create(w), iota).AsSingle();
            var m1 = Avx2.CompareGreaterThan(Vector256.Create(w - 8), iota).AsSingle();
            bool two = w > 8;
            float* bCol = bPtr + j;
            int i = 0;
            for (; i + 4 <= m; i += 4)
            {
                float* a0 = aPtr + i * aRow;
                float* c0 = cPtr + i * ldc + j, c1 = c0 + ldc, c2 = c1 + ldc, c3 = c2 + ldc;
                var x0 = Avx.MaskLoad(c0, m0); var x1 = Avx.MaskLoad(c1, m0);
                var x2 = Avx.MaskLoad(c2, m0); var x3 = Avx.MaskLoad(c3, m0);
                if (two)
                {
                    var y0 = Avx.MaskLoad(c0 + 8, m1); var y1 = Avx.MaskLoad(c1 + 8, m1);
                    var y2 = Avx.MaskLoad(c2 + 8, m1); var y3 = Avx.MaskLoad(c3 + 8, m1);
                    for (int kk = 0; kk < k; kk++)
                    {
                        float* ak = a0 + kk * aK;
                        float* bRow = bCol + kk * ldb;
                        var b0 = Avx.MaskLoad(bRow, m0);
                        var b1 = Avx.MaskLoad(bRow + 8, m1);
                        var v0 = Vector256.Create(ak[0]);
                        var v1 = Vector256.Create(ak[aRow]);
                        var v2 = Vector256.Create(ak[2 * aRow]);
                        var v3 = Vector256.Create(ak[3 * aRow]);
                        x0 = Fma.MultiplyAdd(v0, b0, x0); y0 = Fma.MultiplyAdd(v0, b1, y0);
                        x1 = Fma.MultiplyAdd(v1, b0, x1); y1 = Fma.MultiplyAdd(v1, b1, y1);
                        x2 = Fma.MultiplyAdd(v2, b0, x2); y2 = Fma.MultiplyAdd(v2, b1, y2);
                        x3 = Fma.MultiplyAdd(v3, b0, x3); y3 = Fma.MultiplyAdd(v3, b1, y3);
                    }
                    Avx.MaskStore(c0 + 8, m1, y0); Avx.MaskStore(c1 + 8, m1, y1);
                    Avx.MaskStore(c2 + 8, m1, y2); Avx.MaskStore(c3 + 8, m1, y3);
                }
                else
                {
                    for (int kk = 0; kk < k; kk++)
                    {
                        float* ak = a0 + kk * aK;
                        var b0 = Avx.MaskLoad(bCol + kk * ldb, m0);
                        x0 = Fma.MultiplyAdd(Vector256.Create(ak[0]), b0, x0);
                        x1 = Fma.MultiplyAdd(Vector256.Create(ak[aRow]), b0, x1);
                        x2 = Fma.MultiplyAdd(Vector256.Create(ak[2 * aRow]), b0, x2);
                        x3 = Fma.MultiplyAdd(Vector256.Create(ak[3 * aRow]), b0, x3);
                    }
                }
                Avx.MaskStore(c0, m0, x0); Avx.MaskStore(c1, m0, x1);
                Avx.MaskStore(c2, m0, x2); Avx.MaskStore(c3, m0, x3);
            }
            for (; i < m; i++)
            {
                float* a0 = aPtr + i * aRow;
                float* c0 = cPtr + i * ldc + j;
                var x0 = Avx.MaskLoad(c0, m0);
                var y0 = two ? Avx.MaskLoad(c0 + 8, m1) : Vector256<float>.Zero;
                for (int kk = 0; kk < k; kk++)
                {
                    var v0 = Vector256.Create(a0[kk * aK]);
                    float* bRow = bCol + kk * ldb;
                    x0 = Fma.MultiplyAdd(v0, Avx.MaskLoad(bRow, m0), x0);
                    if (two) y0 = Fma.MultiplyAdd(v0, Avx.MaskLoad(bRow + 8, m1), y0);
                }
                Avx.MaskStore(c0, m0, x0);
                if (two) Avx.MaskStore(c0 + 8, m1, y0);
            }
        }
    }

    /// <summary>
    /// #639 NT microkernel (transB=true, transA=false): C[i,j] += Σ_k A[i,k]·B[j,k].
    /// Both A row i and B row j are contiguous along K, so each output is a vectorized
    /// 8-wide FMA dot product. Processes 4 output columns per pass so a single A-row
    /// load feeds four independent accumulators (hides FMA latency, amortizes the load).
    /// C is read-modify-write (caller zeroed it on the first streaming call).
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void RunFp32Nt(
        ReadOnlySpan<float> a, int lda,
        ReadOnlySpan<float> b, int ldb,
        Span<float> c, int ldc,
        int m, int n, int k)
    {
        int kVec = (k / 8) * 8;
        fixed (float* aPtr = a)
        fixed (float* bPtr = b)
        fixed (float* cPtr = c)
        {
            for (int i = 0; i < m; i++)
            {
                float* aRow = aPtr + i * lda;
                float* cRow = cPtr + i * ldc;
                int j = 0;
                for (; j + 4 <= n; j += 4)
                {
                    float* b0 = bPtr + (j + 0) * ldb;
                    float* b1 = bPtr + (j + 1) * ldb;
                    float* b2 = bPtr + (j + 2) * ldb;
                    float* b3 = bPtr + (j + 3) * ldb;
                    Vector256<float> acc0 = Vector256<float>.Zero;
                    Vector256<float> acc1 = Vector256<float>.Zero;
                    Vector256<float> acc2 = Vector256<float>.Zero;
                    Vector256<float> acc3 = Vector256<float>.Zero;
                    for (int kk = 0; kk < kVec; kk += 8)
                    {
                        Vector256<float> av = Avx.LoadVector256(aRow + kk);
                        acc0 = Fma.MultiplyAdd(av, Avx.LoadVector256(b0 + kk), acc0);
                        acc1 = Fma.MultiplyAdd(av, Avx.LoadVector256(b1 + kk), acc1);
                        acc2 = Fma.MultiplyAdd(av, Avx.LoadVector256(b2 + kk), acc2);
                        acc3 = Fma.MultiplyAdd(av, Avx.LoadVector256(b3 + kk), acc3);
                    }
                    float s0 = HSum256(acc0), s1 = HSum256(acc1), s2 = HSum256(acc2), s3 = HSum256(acc3);
                    for (int kk = kVec; kk < k; kk++)
                    {
                        float av = aRow[kk];
                        s0 += av * b0[kk]; s1 += av * b1[kk]; s2 += av * b2[kk]; s3 += av * b3[kk];
                    }
                    cRow[j + 0] += s0; cRow[j + 1] += s1; cRow[j + 2] += s2; cRow[j + 3] += s3;
                }
                for (; j < n; j++)
                {
                    float* bj = bPtr + j * ldb;
                    Vector256<float> acc = Vector256<float>.Zero;
                    for (int kk = 0; kk < kVec; kk += 8)
                        acc = Fma.MultiplyAdd(Avx.LoadVector256(aRow + kk), Avx.LoadVector256(bj + kk), acc);
                    float s = HSum256(acc);
                    for (int kk = kVec; kk < k; kk++) s += aRow[kk] * bj[kk];
                    cRow[j] += s;
                }
            }
        }
    }

    /// <summary>FP64 mirror of <see cref="RunFp32Nt"/> (Vector256&lt;double&gt;, 4 lanes).</summary>
    [MethodImpl(Hot)]
    private static unsafe void RunFp64Nt(
        ReadOnlySpan<double> a, int lda,
        ReadOnlySpan<double> b, int ldb,
        Span<double> c, int ldc,
        int m, int n, int k)
    {
        int kVec = (k / 4) * 4;
        fixed (double* aPtr = a)
        fixed (double* bPtr = b)
        fixed (double* cPtr = c)
        {
            for (int i = 0; i < m; i++)
            {
                double* aRow = aPtr + i * lda;
                double* cRow = cPtr + i * ldc;
                int j = 0;
                for (; j + 4 <= n; j += 4)
                {
                    double* b0 = bPtr + (j + 0) * ldb;
                    double* b1 = bPtr + (j + 1) * ldb;
                    double* b2 = bPtr + (j + 2) * ldb;
                    double* b3 = bPtr + (j + 3) * ldb;
                    Vector256<double> acc0 = Vector256<double>.Zero;
                    Vector256<double> acc1 = Vector256<double>.Zero;
                    Vector256<double> acc2 = Vector256<double>.Zero;
                    Vector256<double> acc3 = Vector256<double>.Zero;
                    for (int kk = 0; kk < kVec; kk += 4)
                    {
                        Vector256<double> av = Avx.LoadVector256(aRow + kk);
                        acc0 = Fma.MultiplyAdd(av, Avx.LoadVector256(b0 + kk), acc0);
                        acc1 = Fma.MultiplyAdd(av, Avx.LoadVector256(b1 + kk), acc1);
                        acc2 = Fma.MultiplyAdd(av, Avx.LoadVector256(b2 + kk), acc2);
                        acc3 = Fma.MultiplyAdd(av, Avx.LoadVector256(b3 + kk), acc3);
                    }
                    double s0 = HSum256(acc0), s1 = HSum256(acc1), s2 = HSum256(acc2), s3 = HSum256(acc3);
                    for (int kk = kVec; kk < k; kk++)
                    {
                        double av = aRow[kk];
                        s0 += av * b0[kk]; s1 += av * b1[kk]; s2 += av * b2[kk]; s3 += av * b3[kk];
                    }
                    cRow[j + 0] += s0; cRow[j + 1] += s1; cRow[j + 2] += s2; cRow[j + 3] += s3;
                }
                for (; j < n; j++)
                {
                    double* bj = bPtr + j * ldb;
                    Vector256<double> acc = Vector256<double>.Zero;
                    for (int kk = 0; kk < kVec; kk += 4)
                        acc = Fma.MultiplyAdd(Avx.LoadVector256(aRow + kk), Avx.LoadVector256(bj + kk), acc);
                    double s = HSum256(acc);
                    for (int kk = kVec; kk < k; kk++) s += aRow[kk] * bj[kk];
                    cRow[j] += s;
                }
            }
        }
    }

    /// <summary>Horizontal sum of an 8-lane FP32 vector.</summary>
    private static float HSum256(Vector256<float> v)
    {
        Vector128<float> s = Sse.Add(v.GetLower(), v.GetUpper());   // 4 partials
        s = Sse.Add(s, Sse.MoveHighToLow(s, s));                    // 2 partials
        s = Sse.AddScalar(s, Sse.Shuffle(s, s, 0x55));              // + lane 1
        return s.ToScalar();
    }

    /// <summary>Horizontal sum of a 4-lane FP64 vector.</summary>
    private static double HSum256(Vector256<double> v)
    {
        Vector128<double> s = Sse2.Add(v.GetLower(), v.GetUpper());  // 2 partials
        s = Sse2.AddScalar(s, Sse2.UnpackHigh(s, s));               // + lane 1
        return s.ToScalar();
    }

#else
    /// <summary>Runtime support gate (always false on net471 — no Vector256&lt;T&gt; intrinsics).</summary>
    public static bool IsSupported => false;

    /// <summary>
    /// net471 stub: delegates to <see cref="ScalarStreaming.RunFp64"/> (no AVX2 available).
    /// </summary>
    public static void RunFp64(
        ReadOnlySpan<double> a, int lda, bool transA,
        ReadOnlySpan<double> b, int ldb, bool transB,
        Span<double> c, int ldc,
        int m, int n, int k) =>
        ScalarStreaming.RunFp64(a, lda, transA, b, ldb, transB, c, ldc, m, n, k);

    /// <summary>
    /// net471 stub: delegates to <see cref="ScalarStreaming.RunFp32"/> (no AVX2 available).
    /// </summary>
    public static void RunFp32(
        ReadOnlySpan<float> a, int lda, bool transA,
        ReadOnlySpan<float> b, int ldb, bool transB,
        Span<float> c, int ldc,
        int m, int n, int k) =>
        ScalarStreaming.RunFp32(a, lda, transA, b, ldb, transB, c, ldc, m, n, k);
#endif
}
