using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// Padé [3,3] rational approximation for sigmoid — fuses exp and divide into one.
///
/// Mathematical foundation:
///   exp(x) ≈ P(x)/Q(x), sigmoid = Q(-r) / (Q(-r) + 2^n * P(-r))
///
///   P(r) = 1 + r/2 + r²/10 + r³/120
///   Q(r) = 1 - r/2 + r²/10 - r³/120
///   Even/odd splitting: even = 1 + r²/10, odd = r/2 + r³/120
///   P = even + odd, Q = even - odd (parallel FMA chains)
///
///   Range reduction: x = n*ln2 + r, then 2^n via IEEE bit manipulation.
///   n is clamped to [-20, 20] off the critical path to prevent overflow.
///
/// Accuracy: 1.19e-7 max error (float32 exact precision).
/// </summary>
internal static class PadeSigmoid
{
    /// <summary>
    /// Input clamp applied before range reduction: float exp's range. It keeps n within
    /// [-126, 126], where 2^n is a normal float built from its exponent bits, so the reduction and
    /// the exponent always agree and +/-infinity saturate instead of becoming NaN.
    /// </summary>
    private const float ReductionLimit = 87.0f;

    /// <summary>Largest |n| whose 2^n is a normal float (exponent field n + 127 in [1, 253]).</summary>
    private const float MaxExponent = 126.0f;

#if NET5_0_OR_GREATER
    /// <summary>
    /// Padé [3,3] fused sigmoid: 8 floats at a time, single divide, no exp call.
    /// P and Q computed in parallel via even/odd splitting.
    /// Max error: 1.19e-7 (float32 exact precision).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> Sigmoid8(Vector256<float> x)
    {
        // sigmoid(x) = 1/(1+exp(-x)) = Q(-r) / (Q(-r) + 2^n * P(-r))
        // Clamp BEFORE range reduction, to float exp's range, so r and n always agree. Reducing first
        // and clamping n to +/-20 afterwards computed r = inf - inf*ln2 = NaN for x = +/-inf
        // (sigmoid(-inf) returned NaN, not 0) and left 2^n out of step with r for every |x| past
        // ~13.9, saturating there at 9.5e-7 instead of ~0. x is the SECOND operand of Max/Min, which
        // return their second operand when either is NaN, so NaN still propagates.
        var limit = Vector256.Create(ReductionLimit);
        var negX = Avx.Min(limit, Avx.Max(Avx.Subtract(Vector256<float>.Zero, limit), Avx.Subtract(Vector256<float>.Zero, x)));

        // Range reduction: -x = n*ln2 + r
        var log2e = Vector256.Create(1.44269504088896341f);
        var ln2 = Vector256.Create(0.6931471805599453f);
        var n = Avx.RoundToNearestInteger(Avx.Multiply(negX, log2e));
        var r = Fma.MultiplyAddNegated(n, ln2, negX);

        // With |negX| <= 87, n is already within +/-126; the clamp only guards the bit construction.
        n = Avx.Max(Vector256.Create(-MaxExponent), Avx.Min(Vector256.Create(MaxExponent), n));

        // Padé [3,3]: P(r) = 1 + r/2 + r²/10 + r³/120
        //              Q(r) = 1 - r/2 + r²/10 - r³/120
        var r2 = Avx.Multiply(r, r);
        var r3 = Avx.Multiply(r2, r);

        var r2_10 = Avx.Multiply(Vector256.Create(0.1f), r2);           // r²/10
        var r_half = Avx.Multiply(Vector256.Create(0.5f), r);            // r/2
        var r3_120 = Avx.Multiply(Vector256.Create(1.0f / 120.0f), r3); // r³/120

        var one = Vector256.Create(1.0f);
        var even = Avx.Add(one, r2_10);
        var odd = Avx.Add(r_half, r3_120);

        var P = Avx.Add(even, odd);
        var Q = Avx.Subtract(even, odd);

        // 2^n via IEEE bit manipulation (n is clamped, so nInt+127 is in [1, 253])
        var nInt = Avx.ConvertToVector256Int32(n);
        var pow2n = Avx2.ShiftLeftLogical(
            Avx2.Add(nInt, Vector256.Create(127)), 23).AsSingle();

        // sigmoid = Q / (Q + 2^n * P)
        var denom = Fma.MultiplyAdd(pow2n, P, Q);
        return Avx.Divide(Q, denom);
    }

#if NET8_0_OR_GREATER
    /// <summary>
    /// AVX-512 Padé [3,3] fused sigmoid: 16 floats per call, same algorithm
    /// as <see cref="Sigmoid8"/> just 2× wider. Used by FastSigmoid512 and
    /// the fused bias+GELU AVX-512 epilogue. Max error: 1.19e-7 (float32
    /// exact precision).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector512<float> Sigmoid16(Vector512<float> x)
    {
        // Same clamp-before-reduction as Sigmoid8.
        var limit = Vector512.Create(ReductionLimit);
        var negX = Avx512F.Min(limit, Avx512F.Max(Avx512F.Subtract(Vector512<float>.Zero, limit), Avx512F.Subtract(Vector512<float>.Zero, x)));

        var log2e = Vector512.Create(1.44269504088896341f);
        var ln2 = Vector512.Create(0.6931471805599453f);
        var n = Avx512F.RoundScale(Avx512F.Multiply(negX, log2e), 0);
        var r = Avx512F.FusedMultiplyAddNegated(n, ln2, negX);

        n = Avx512F.Max(Vector512.Create(-MaxExponent), Avx512F.Min(Vector512.Create(MaxExponent), n));

        var r2 = Avx512F.Multiply(r, r);
        var r3 = Avx512F.Multiply(r2, r);

        var r2_10 = Avx512F.Multiply(Vector512.Create(0.1f), r2);
        var r_half = Avx512F.Multiply(Vector512.Create(0.5f), r);
        var r3_120 = Avx512F.Multiply(Vector512.Create(1.0f / 120.0f), r3);

        var one = Vector512.Create(1.0f);
        var even = Avx512F.Add(one, r2_10);
        var odd = Avx512F.Add(r_half, r3_120);

        var P = Avx512F.Add(even, odd);
        var Q = Avx512F.Subtract(even, odd);

        var nInt = Avx512F.ConvertToVector512Int32(n);
        var pow2n = Avx512F.ShiftLeftLogical(
            Avx512F.Add(nInt, Vector512.Create(127)), 23).AsSingle();

        var denom = Avx512F.FusedMultiplyAdd(pow2n, P, Q);
        return Avx512F.Divide(Q, denom);
    }
#endif
#endif

    /// <summary>Scalar Padé [3,3] sigmoid.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Sigmoid(float x)
    {
        // Same clamp-before-reduction as Sigmoid8: the old +/-20 clamp made the scalar tail saturate
        // at sigmoid(-20) = 2.1e-9 while vector lanes carried on towards 0, so one input gave two
        // answers depending on its position. MathF.Min/Max propagate NaN, so NaN still returns NaN.
        float negX = MathF.Max(-ReductionLimit, MathF.Min(ReductionLimit, -x));
        float n = MathF.Round(negX * 1.44269504088896341f);
        float r = negX - n * 0.6931471805599453f;
        n = MathF.Max(-MaxExponent, MathF.Min(MaxExponent, n));
        float r2 = r * r;
        float r3 = r2 * r;
        float even = 1f + r2 * 0.1f;
        float odd = r * 0.5f + r3 / 120f;
        float P = even + odd;
        float Q = even - odd;
        int nInt = (int)n;
        int bits = (nInt + 127) << 23;
        float pow2n = Unsafe.As<int, float>(ref bits);
        float denom = Q + pow2n * P;
        return Q / denom;
    }

    /// <summary>
    /// Process array using Padé sigmoid.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    internal static unsafe void SigmoidArray(float* input, float* output, int length)
    {
        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx2.IsSupported && Fma.IsSupported && length >= 32)
        {
            int simdLen = length & ~31;
            for (; i < simdLen; i += 32)
            {
                Avx.Store(output + i, Sigmoid8(Avx.LoadVector256(input + i)));
                Avx.Store(output + i + 8, Sigmoid8(Avx.LoadVector256(input + i + 8)));
                Avx.Store(output + i + 16, Sigmoid8(Avx.LoadVector256(input + i + 16)));
                Avx.Store(output + i + 24, Sigmoid8(Avx.LoadVector256(input + i + 24)));
            }
        }
        if (Avx2.IsSupported && Fma.IsSupported && length - i >= 8)
        {
            int simdLen = i + ((length - i) & ~7);
            for (; i < simdLen; i += 8)
                Avx.Store(output + i, Sigmoid8(Avx.LoadVector256(input + i)));
        }
#endif
        for (; i < length; i++)
            output[i] = Sigmoid(input[i]);
    }

}
