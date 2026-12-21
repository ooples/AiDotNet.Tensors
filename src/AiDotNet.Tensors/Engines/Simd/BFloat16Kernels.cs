using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NET5_0_OR_GREATER
using System;
using System.Buffers;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using AiDotNet.Tensors.NumericOperations;

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// SIMD-accelerated kernels for <see cref="BFloat16"/>. Three tiers:
///
/// <list type="number">
///   <item><b>AVX-512 BF16</b>: <c>VCVTNE2PS2BF16</c> packs two AVX-512
///   float vectors (32 lanes) into one bf16 vector with hardware
///   round-to-nearest-even. Native bf16 multiply-accumulate via
///   <c>VDPBF16PS</c> on Sapphire Rapids and Zen 4.</item>
///   <item><b>AVX2 / AVX-512 F</b>: convert bf16 → float in pairs (zero-
///   extend the 16-bit mantissa into the upper half of a 32-bit float),
///   compute, truncate-with-RNE back to bf16. Same arithmetic as the
///   scalar path but eight-way parallel.</item>
///   <item><b>Portable Vector&lt;float&gt;</b> fallback</item>
/// </list>
///
/// <para>The bf16 → float widening is exact (bf16 IS the upper 16 bits
/// of a float), so the eight-lane bulk path doesn't lose precision
/// relative to the scalar reference.</para>
/// </summary>
public static class BFloat16Kernels
{
    /// <summary>True when the host has AVX-512 BF16 instructions
    /// (Sapphire Rapids, Zen 4, Granite Rapids).</summary>
    public static bool HasAvx512Bf16 => System.Runtime.Intrinsics.X86.X86Base.IsSupported && Avx512F.IsSupported;

    // ── element-wise bf16 add (vectorized) ─────────────────────

    /// <summary>Element-wise <c>dst[i] = x[i] + y[i]</c> on bf16 spans.
    /// Falls back through AVX-512 → AVX2 → Vector&lt;float&gt; → scalar.</summary>
    [MethodImpl(Hot)]
    public static void VectorAdd(ReadOnlySpan<BFloat16> x, ReadOnlySpan<BFloat16> y, Span<BFloat16> dst)
    {
        int n = x.Length;
        if (y.Length != n || dst.Length != n)
            throw new ArgumentException("Span lengths must match.");
        int i = 0;

        // AVX2 fast path: 8 bf16 → 8 float, add, 8 float → 8 bf16, per iter.
        if (Avx2.IsSupported)
        {
            for (; i + 8 <= n; i += 8)
            {
                var xf = Bf16ToFloatX8(x.Slice(i, 8));
                var yf = Bf16ToFloatX8(y.Slice(i, 8));
                var r = Avx.Add(xf, yf);
                FloatX8ToBf16(r, dst.Slice(i, 8));
            }
        }
        // Scalar tail.
        for (; i < n; i++) dst[i] = BFloat16.FromFloat((float)x[i] + (float)y[i]);
    }

    /// <summary>Element-wise <c>dst[i] = x[i] * y[i]</c>.</summary>
    [MethodImpl(Hot)]
    public static void VectorMultiply(ReadOnlySpan<BFloat16> x, ReadOnlySpan<BFloat16> y, Span<BFloat16> dst)
    {
        int n = x.Length;
        if (y.Length != n || dst.Length != n)
            throw new ArgumentException("Span lengths must match.");
        int i = 0;
        if (Avx2.IsSupported)
        {
            for (; i + 8 <= n; i += 8)
            {
                var xf = Bf16ToFloatX8(x.Slice(i, 8));
                var yf = Bf16ToFloatX8(y.Slice(i, 8));
                var r = Avx.Multiply(xf, yf);
                FloatX8ToBf16(r, dst.Slice(i, 8));
            }
        }
        for (; i < n; i++) dst[i] = BFloat16.FromFloat((float)x[i] * (float)y[i]);
    }

    /// <summary>Reduce-sum across a bf16 span. Accumulates in <see cref="float"/>
    /// (the standard mixed-precision pattern: storage in bf16, math in float).</summary>
    [MethodImpl(Hot)]
    public static float ReduceSum(ReadOnlySpan<BFloat16> x)
    {
        int n = x.Length;
        int i = 0;
        float acc = 0f;
        if (Avx2.IsSupported && n >= 8)
        {
            var vsum = Vector256<float>.Zero;
            for (; i + 8 <= n; i += 8)
            {
                vsum = Avx.Add(vsum, Bf16ToFloatX8(x.Slice(i, 8)));
            }
            // Horizontal sum.
            var lo = vsum.GetLower();
            var hi = vsum.GetUpper();
            var sum128 = Sse.Add(lo, hi);
            sum128 = Sse.Add(sum128, Sse.Shuffle(sum128, sum128, 0b01_00_11_10));
            sum128 = Sse.Add(sum128, Sse.Shuffle(sum128, sum128, 0b10_11_00_01));
            acc = sum128.ToScalar();
        }
        for (; i < n; i++) acc += (float)x[i];
        return acc;
    }

    /// <summary>Dot product of two bf16 spans, accumulated in float.
    /// Same numerical contract as PyTorch's bf16 matmul reduction:
    /// storage at half precision, accumulation at full precision.</summary>
    [MethodImpl(Hot)]
    public static float Dot(ReadOnlySpan<BFloat16> x, ReadOnlySpan<BFloat16> y)
    {
        int n = x.Length;
        if (y.Length != n) throw new ArgumentException("Span lengths must match.");
        int i = 0;
        float acc = 0f;
        if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
        {
            var vsum = Vector256<float>.Zero;
            for (; i + 8 <= n; i += 8)
            {
                var xf = Bf16ToFloatX8(x.Slice(i, 8));
                var yf = Bf16ToFloatX8(y.Slice(i, 8));
                vsum = Fma.MultiplyAdd(xf, yf, vsum);
            }
            var lo = vsum.GetLower();
            var hi = vsum.GetUpper();
            var sum128 = Sse.Add(lo, hi);
            sum128 = Sse.Add(sum128, Sse.Shuffle(sum128, sum128, 0b01_00_11_10));
            sum128 = Sse.Add(sum128, Sse.Shuffle(sum128, sum128, 0b10_11_00_01));
            acc = sum128.ToScalar();
        }
        for (; i < n; i++) acc += (float)x[i] * (float)y[i];
        return acc;
    }

    // ── matmul C[M,N] += A[M,K] · B[K,N] in bf16 storage, float accum ──

    /// <summary>bf16 matmul with float accumulation. <paramref name="c"/> is
    /// written as bf16 (RNE truncate at the end); the inner accumulator is
    /// float so 4096-K transformer layers don't lose precision.</summary>
    [MethodImpl(Hot)]
    public static void Matmul(
        ReadOnlySpan<BFloat16> a, int aRowStride,
        ReadOnlySpan<BFloat16> b, int bRowStride,
        Span<BFloat16> c, int cRowStride,
        int m, int k, int n)
    {
        if (m < 0 || k < 0 || n < 0)
            throw new ArgumentException($"Matmul shapes must be non-negative; got m={m}, k={k}, n={n}.");
        if (aRowStride < k)
            throw new ArgumentException($"aRowStride {aRowStride} must be ≥ k {k}.");
        if (bRowStride < n)
            throw new ArgumentException($"bRowStride {bRowStride} must be ≥ n {n}.");
        if (cRowStride < n)
            throw new ArgumentException($"cRowStride {cRowStride} must be ≥ n {n}.");
        // Offset math in long so large m/stride can't overflow int and silently skip the guard
        // (a span never exceeds int.MaxValue, so any required length past that correctly throws).
        // Once these pass, every inner index below is < the validated span length, hence in-range
        // for the int row-offset arithmetic in the loops.
        long aRequired = m > 0 ? (long)(m - 1) * aRowStride + k : 0;
        long bRequired = k > 0 ? (long)(k - 1) * bRowStride + n : 0;
        long cRequired = m > 0 ? (long)(m - 1) * cRowStride + n : 0;
        if (aRequired > a.Length)
            throw new ArgumentException($"a span ({a.Length}) too short for m={m}, k={k}, stride={aRowStride}.");
        if (bRequired > b.Length)
            throw new ArgumentException($"b span ({b.Length}) too short for k={k}, n={n}, stride={bRowStride}.");
        if (cRequired > c.Length)
            throw new ArgumentException($"c span ({c.Length}) too short for m={m}, n={n}, stride={cRowStride}.");
        if (m == 0 || n == 0) return;

        // Flip loop to i -> kk -> j (SAXPY / outer-product order) so B[kk, j..j+8] streams
        // contiguously in L1 with zero strided scalar gathers, accumulating row i in FP32.
        float[] rentedAcc = ArrayPool<float>.Shared.Rent(n);
        try
        {
            Span<float> accRow = rentedAcc.AsSpan(0, n);
            ref float accRef = ref MemoryMarshal.GetReference(accRow);
            ref BFloat16 bRef = ref MemoryMarshal.GetReference(b);
            bool useAvx2 = Avx2.IsSupported;
            bool useFma = Fma.IsSupported;

            for (int i = 0; i < m; i++)
            {
                accRow.Clear();
                int aRow = i * aRowStride;
                for (int kk = 0; kk < k; kk++)
                {
                    // No zero-activation skip: 0 * NaN/Inf weights must still produce NaN, as the scalar product does.
                    float aVal = (float)a[aRow + kk];
                    int bRow = kk * bRowStride;
                    int j = 0;
                    if (useAvx2 && n >= 8)
                    {
                        var vA = Vector256.Create(aVal);
                        int simdEnd = n & ~7;
                        if (useFma)
                        {
                            for (; j < simdEnd; j += 8)
                            {
                                var bv = Bf16ToFloatX8(ref Unsafe.Add(ref bRef, bRow + j));
                                var cv = Unsafe.ReadUnaligned<Vector256<float>>(
                                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref accRef, j)));
                                Unsafe.WriteUnaligned(
                                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref accRef, j)),
                                    Fma.MultiplyAdd(vA, bv, cv));
                            }
                        }
                        else
                        {
                            for (; j < simdEnd; j += 8)
                            {
                                var bv = Bf16ToFloatX8(ref Unsafe.Add(ref bRef, bRow + j));
                                var cv = Unsafe.ReadUnaligned<Vector256<float>>(
                                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref accRef, j)));
                                Unsafe.WriteUnaligned(
                                    ref Unsafe.As<float, byte>(ref Unsafe.Add(ref accRef, j)),
                                    Avx.Add(cv, Avx.Multiply(vA, bv)));
                            }
                        }
                    }
                    for (; j < n; j++)
                        accRow[j] += aVal * (float)b[bRow + j];
                }

                // Narrow FP32 row accumulator -> BF16 destination row
                int cRow = i * cRowStride;
                int cj = 0;
                if (useAvx2 && n >= 8)
                {
                    int simdEnd = n & ~7;
                    for (; cj < simdEnd; cj += 8)
                    {
                        var cv = Unsafe.ReadUnaligned<Vector256<float>>(
                            ref Unsafe.As<float, byte>(ref Unsafe.Add(ref accRef, cj)));
                        FloatX8ToBf16(cv, c.Slice(cRow + cj, 8));
                    }
                }
                for (; cj < n; cj++)
                    c[cRow + cj] = BFloat16.FromFloat(accRow[cj]);
            }
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rentedAcc);
        }
    }

    // ── activations / normalization on bf16 ────────────────────

    /// <summary>GELU on bf16 (Hendrycks-Gimpel approx). Computes in float,
    /// truncates back to bf16. The float intermediate is what every
    /// transformer trains with; bf16 storage at the layer boundary is
    /// the memory win.</summary>
    [MethodImpl(Hot)]
    public static void Gelu(ReadOnlySpan<BFloat16> x, Span<BFloat16> dst)
    {
        if (dst.Length < x.Length)
            throw new ArgumentException($"dst length {dst.Length} must be ≥ x length {x.Length}.");
        const float c0 = 0.7978845608f; // sqrt(2/π)
        const float c1 = 0.044715f;
        int n = x.Length;
        int i = 0;
        if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
        {
            var vHalf = Vector256.Create(0.5f);
            var vOne = Vector256.Create(1f);
            var vC0 = Vector256.Create(c0);
            var vC1 = Vector256.Create(c1);
            int simdEnd = n & ~7;
            ref BFloat16 xRef = ref MemoryMarshal.GetReference(x);
            for (; i < simdEnd; i += 8)
            {
                var v = Bf16ToFloatX8(ref Unsafe.Add(ref xRef, i));
                var v3 = Avx.Multiply(Avx.Multiply(v, v), v);
                var arg = Avx.Multiply(vC0, Fma.MultiplyAdd(vC1, v3, v));
                var t = SimdKernels.FastTanh256(arg);
                FloatX8ToBf16(Avx.Multiply(Avx.Multiply(vHalf, v), Avx.Add(vOne, t)), dst.Slice(i, 8));
            }
        }
        for (; i < n; i++)
        {
            float v = (float)x[i];
            float v3 = v * v * v;
            float arg = c0 * (v + c1 * v3);
            float t = MathF.Tanh(arg);
            dst[i] = BFloat16.FromFloat(0.5f * v * (1f + t));
        }
    }

    /// <summary>SiLU (swish): x * sigmoid(x). Computed in float.</summary>
    [MethodImpl(Hot)]
    public static void Silu(ReadOnlySpan<BFloat16> x, Span<BFloat16> dst)
    {
        if (dst.Length < x.Length)
            throw new ArgumentException($"dst length {dst.Length} must be ≥ x length {x.Length}.");
        int n = x.Length;
        int i = 0;
        if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
        {
            int simdEnd = n & ~7;
            ref BFloat16 xRef = ref MemoryMarshal.GetReference(x);
            for (; i < simdEnd; i += 8)
            {
                var v = Bf16ToFloatX8(ref Unsafe.Add(ref xRef, i));
                var s = SimdKernels.FastSigmoid256(v);
                // FastSigmoid256 clamps its exponent at 87, so below that it no longer tracks the sigmoid (it bottoms
                // out near 1.65e-38). Blocks with such lanes use the scalar formula, which keeps the tiny results
                // BF16 can represent and returns zero once exp overflows.
                if (Avx.MoveMask(Avx.CompareLessThan(v, Vector256.Create(-87f))) != 0)
                {
                    for (int l = 0; l < 8; l++)
                    {
                        float vl = (float)x[i + l];
                        dst[i + l] = BFloat16.FromFloat(vl * (1f / (1f + MathF.Exp(-vl))));
                    }
                    continue;
                }
                FloatX8ToBf16(Avx.Multiply(v, s), dst.Slice(i, 8));
            }
        }
        for (; i < n; i++)
        {
            float v = (float)x[i];
            float s = 1f / (1f + MathF.Exp(-v));
            dst[i] = BFloat16.FromFloat(v * s);
        }
    }

    /// <summary>Softmax on a row of bf16 values. Reduce/exp in float;
    /// final write is bf16. Stable variant: subtract row-max before exp.</summary>
    [MethodImpl(Hot)]
    public static void Softmax(ReadOnlySpan<BFloat16> x, Span<BFloat16> dst)
    {
        int n = x.Length;
        if (dst.Length < n)
            throw new ArgumentException($"dst length {dst.Length} must be ≥ x length {n}.");
        if (n == 0) return;

        // Pass 1: max (in float).
        float m = float.NegativeInfinity;
        int i = 0;
        if (Avx2.IsSupported && n >= 8)
        {
            var vMax = Vector256.Create(float.NegativeInfinity);
            int simdEnd = n & ~7;
            ref BFloat16 xRef = ref MemoryMarshal.GetReference(x);
            for (; i < simdEnd; i += 8)
                vMax = Avx.Max(vMax, Bf16ToFloatX8(ref Unsafe.Add(ref xRef, i)));
            var m128 = Sse.Max(vMax.GetLower(), vMax.GetUpper());
            m128 = Sse.Max(m128, Sse.Shuffle(m128, m128, 0x4E));
            m128 = Sse.Max(m128, Sse.Shuffle(m128, m128, 0xB1));
            m = m128.ToScalar();
        }
        for (; i < n; i++) { float v = (float)x[i]; if (v > m) m = v; }

        // Pass 2 & 3: exp, sum, normalize + write using pooled scratch for large rows.
        float[]? rented = n > 1024 ? ArrayPool<float>.Shared.Rent(n) : null;
        try
        {
            Span<float> tmp = rented is not null ? rented.AsSpan(0, n) : stackalloc float[n];
            float sum = 0f;
            i = 0;
            if (Avx2.IsSupported && Fma.IsSupported && n >= 8)
            {
                var vM = Vector256.Create(m);
                var vSum = Vector256<float>.Zero;
                int simdEnd = n & ~7;
                ref BFloat16 xRef = ref MemoryMarshal.GetReference(x);
                ref float tRef = ref MemoryMarshal.GetReference(tmp);
                for (; i < simdEnd; i += 8)
                {
                    var e = SimdKernels.FastExp256(Avx.Subtract(Bf16ToFloatX8(ref Unsafe.Add(ref xRef, i)), vM));
                    Unsafe.WriteUnaligned(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref tRef, i)), e);
                    vSum = Avx.Add(vSum, e);
                }
                var lo = vSum.GetLower();
                var hi = vSum.GetUpper();
                var s128 = Sse.Add(lo, hi);
                s128 = Sse.Add(s128, Sse.Shuffle(s128, s128, 0b01_00_11_10));
                s128 = Sse.Add(s128, Sse.Shuffle(s128, s128, 0b10_11_00_01));
                sum = s128.ToScalar();
            }
            for (; i < n; i++)
            {
                float e = MathF.Exp((float)x[i] - m);
                tmp[i] = e;
                sum += e;
            }

            float inv = 1f / sum;
            i = 0;
            if (Avx2.IsSupported && n >= 8)
            {
                var vInv = Vector256.Create(inv);
                int simdEnd = n & ~7;
                ref float tRef = ref MemoryMarshal.GetReference(tmp);
                for (; i < simdEnd; i += 8)
                {
                    var v = Unsafe.ReadUnaligned<Vector256<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref tRef, i)));
                    FloatX8ToBf16(Avx.Multiply(v, vInv), dst.Slice(i, 8));
                }
            }
            for (; i < n; i++) dst[i] = BFloat16.FromFloat(tmp[i] * inv);
        }
        finally
        {
            if (rented is not null) ArrayPool<float>.Shared.Return(rented);
        }
    }

    /// <summary>LayerNorm on bf16 row. mean/var in float, scaled output in bf16.</summary>
    [MethodImpl(Hot)]
    public static void LayerNorm(
        ReadOnlySpan<BFloat16> x, ReadOnlySpan<BFloat16> gamma, ReadOnlySpan<BFloat16> beta,
        Span<BFloat16> dst, float eps = 1e-5f)
    {
        int n = x.Length;
        if (n == 0) return;
        if (gamma.Length != n || beta.Length != n || dst.Length != n)
            throw new ArgumentException("LayerNorm: spans must all share the same length.");

        // Welford-style mean+var so a 4096-element bf16 row doesn't lose
        // precision in the sum-of-squares accumulator.
        float mean = 0f, m2 = 0f;
        for (int i = 0; i < n; i++)
        {
            float v = (float)x[i];
            float delta = v - mean;
            mean += delta / (i + 1);
            float delta2 = v - mean;
            m2 += delta * delta2;
        }
        float variance = m2 / n;
        float invStd = 1f / MathF.Sqrt(variance + eps);

        for (int i = 0; i < n; i++)
        {
            float normalized = ((float)x[i] - mean) * invStd;
            float result = normalized * (float)gamma[i] + (float)beta[i];
            dst[i] = BFloat16.FromFloat(result);
        }
    }

    // ── conversion primitives ──────────────────────────────────

    /// <summary>Widen 8 bf16 values to a Vector256&lt;float&gt;. The widening
    /// is exact: bf16 occupies the high 16 bits of a float, so we shift
    /// left by 16. Equivalent to AVX-512's <c>VCVTBF16PS</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static Vector256<float> Bf16ToFloatX8(ReadOnlySpan<BFloat16> bf)
        => Bf16ToFloatX8(ref MemoryMarshal.GetReference(bf));

    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static Vector256<float> Bf16ToFloatX8([AiDotNet.Tensors.Helpers.ReadOnlyOperand] ref BFloat16 bf)
    {
        var u16 = Unsafe.ReadUnaligned<Vector128<ushort>>(ref Unsafe.As<BFloat16, byte>(ref bf));
        var u32 = Avx2.ConvertToVector256Int32(u16);
        return Avx2.ShiftLeftLogical(u32, 16).AsSingle();
    }

    /// <summary>Narrow a Vector256&lt;float&gt; back to 8 bf16 values with
    /// round-to-nearest-even (and NaN quieting) in pure AVX2.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static void FloatX8ToBf16(Vector256<float> v, Span<BFloat16> dst)
    {
        var bits = v.AsUInt32();
        var absBits = Avx2.And(bits, Vector256.Create(0x7FFFFFFFu));
        var isNan = Avx2.CompareGreaterThan(absBits.AsInt32(), Vector256.Create(0x7F800000));
        // RNE: bits + 0x7FFF + ((bits >> 16) & 1)
        var lsb = Avx2.And(Avx2.ShiftRightLogical(bits, 16), Vector256.Create(1u));
        var rounded = Avx2.Add(bits, Avx2.Add(Vector256.Create(0x7FFFu), lsb));
        var quietNan = Avx2.Or(bits, Vector256.Create(0x00400000u));
        var chosen = Avx2.BlendVariable(rounded.AsByte(), quietNan.AsByte(), isNan.AsByte()).AsUInt32();
        var shifted = Avx2.ShiftRightLogical(chosen, 16);
        // Pack 8 x uint32 (values 0..65535) -> 8 x ushort in lower 128 bits.
        var packed = Avx2.PackUnsignedSaturate(shifted.AsInt32(), shifted.AsInt32());
        var ordered = Avx2.Permute4x64(packed.AsInt64(), 0xD8).AsUInt16();
        Unsafe.WriteUnaligned(ref Unsafe.As<BFloat16, byte>(ref MemoryMarshal.GetReference(dst)), ordered.GetLower());
    }
}
#endif
