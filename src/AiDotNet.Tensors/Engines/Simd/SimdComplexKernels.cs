using System;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
// ARM NEON not yet implemented — AVX-only for now
#endif

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// SIMD-accelerated kernels for split real/imaginary complex operations.
/// Uses AVX (256-bit) on x86 with FMA when available.
/// Falls back to scalar on non-AVX platforms (including ARM).
/// </summary>
public static class SimdComplexKernels
{
    /// <summary>
    /// SIMD complex multiply: outR = aR*bR - aI*bI, outI = aR*bI + aI*bR
    /// </summary>
    [MethodImpl(HotInline)]
    public static void ComplexMultiply(ReadOnlySpan<float> aR, ReadOnlySpan<float> aI,
        ReadOnlySpan<float> bR, ReadOnlySpan<float> bI,
        Span<float> outR, Span<float> outI)
    {
        int n = aR.Length;
        int i = 0;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 8)
        {
            int simdLen = n & ~7;
            for (; i < simdLen; i += 8)
            {
                var ar = SimdKernels.ReadVector256(aR, i);
                var ai = SimdKernels.ReadVector256(aI, i);
                var br = SimdKernels.ReadVector256(bR, i);
                var bi = SimdKernels.ReadVector256(bI, i);

                // outR = ar*br - ai*bi
                SimdKernels.WriteVector256(outR, i, Avx.Subtract(Avx.Multiply(ar, br), Avx.Multiply(ai, bi)));
                // outI = ar*bi + ai*br
                SimdKernels.WriteVector256(outI, i, Avx.Add(Avx.Multiply(ar, bi), Avx.Multiply(ai, br)));
            }
        }
#endif

        // Scalar fallback
        for (; i < n; i++)
        {
            outR[i] = aR[i] * bR[i] - aI[i] * bI[i];
            outI[i] = aR[i] * bI[i] + aI[i] * bR[i];
        }
    }

    /// <summary>
    /// SIMD complex pointwise multiply for single precision, with optional
    /// conjugate-b ("HRR unbind") flag. Float mirror of
    /// <see cref="ComplexMultiplyDouble"/> — the engine layer dispatches
    /// to whichever matches <c>T</c>. Uses Vector256&lt;float&gt; (8 lanes)
    /// plus FMA when available.
    /// </summary>
    [MethodImpl(HotInline)]
    public static void ComplexMultiplyFloatConjugatable(
        ReadOnlySpan<float> aR, ReadOnlySpan<float> aI,
        ReadOnlySpan<float> bR, ReadOnlySpan<float> bI,
        Span<float> cR, Span<float> cI,
        bool conjugateB = false)
    {
        int n = aR.Length;
        if (aI.Length != n || bR.Length != n || bI.Length != n || cR.Length != n || cI.Length != n)
            throw new ArgumentException(
                "All six spans must have identical length for ComplexMultiplyFloatConjugatable.");

        int i = 0;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 8)
        {
            int simdLen = n & ~7;
            if (conjugateB)
            {
                for (; i < simdLen; i += 8)
                {
                    var ar = SimdKernels.ReadVector256(aR, i);
                    var ai = SimdKernels.ReadVector256(aI, i);
                    var br = SimdKernels.ReadVector256(bR, i);
                    var bi = SimdKernels.ReadVector256(bI, i);

                    if (Fma.IsSupported)
                    {
                        SimdKernels.WriteVector256(cR, i, Fma.MultiplyAdd(ai, bi, Avx.Multiply(ar, br)));
                        SimdKernels.WriteVector256(cI, i, Fma.MultiplyAddNegated(ar, bi, Avx.Multiply(ai, br)));
                    }
                    else
                    {
                        SimdKernels.WriteVector256(cR, i, Avx.Add(Avx.Multiply(ar, br), Avx.Multiply(ai, bi)));
                        SimdKernels.WriteVector256(cI, i, Avx.Subtract(Avx.Multiply(ai, br), Avx.Multiply(ar, bi)));
                    }
                }
            }
            else
            {
                for (; i < simdLen; i += 8)
                {
                    var ar = SimdKernels.ReadVector256(aR, i);
                    var ai = SimdKernels.ReadVector256(aI, i);
                    var br = SimdKernels.ReadVector256(bR, i);
                    var bi = SimdKernels.ReadVector256(bI, i);

                    if (Fma.IsSupported)
                    {
                        SimdKernels.WriteVector256(cR, i, Fma.MultiplyAddNegated(ai, bi, Avx.Multiply(ar, br)));
                        SimdKernels.WriteVector256(cI, i, Fma.MultiplyAdd(ai, br, Avx.Multiply(ar, bi)));
                    }
                    else
                    {
                        SimdKernels.WriteVector256(cR, i, Avx.Subtract(Avx.Multiply(ar, br), Avx.Multiply(ai, bi)));
                        SimdKernels.WriteVector256(cI, i, Avx.Add(Avx.Multiply(ar, bi), Avx.Multiply(ai, br)));
                    }
                }
            }
        }
#endif

        if (conjugateB)
        {
            for (; i < n; i++)
            {
                float ar = aR[i], ai = aI[i], br = bR[i], bi = bI[i];
                cR[i] = ar * br + ai * bi;
                cI[i] = ai * br - ar * bi;
            }
        }
        else
        {
            for (; i < n; i++)
            {
                float ar = aR[i], ai = aI[i], br = bR[i], bi = bI[i];
                cR[i] = ar * br - ai * bi;
                cI[i] = ar * bi + ai * br;
            }
        }
    }

    /// <summary>
    /// SIMD complex pointwise multiply for double precision, with optional
    /// conjugate-b ("HRR unbind") flag. Computes per element:
    /// <code>
    ///     conjugateB = false:  c = a · b                → cR = aR·bR − aI·bI,  cI = aR·bI + aI·bR
    ///     conjugateB = true:   c = a · conj(b)          → cR = aR·bR + aI·bI,  cI = aI·bR − aR·bI
    /// </code>
    ///
    /// <para>Single kernel that replaces the 6 chained <c>TensorPrimitives</c>
    /// elementwise calls (Multiply × 4, Subtract, Add) previously required
    /// for HRR bind / unbind (issue #248). AVX2 + FMA Vector256&lt;double&gt;
    /// path on NET5+; scalar fallback otherwise. The <paramref name="conjugateB"/>
    /// branch is constant-folded by the JIT so the SIMD loop has no inner
    /// conditional — the two variants become two specialized copies of the
    /// same FMA sequence differing only in add/sub signs.</para>
    /// </summary>
    [MethodImpl(HotInline)]
    public static void ComplexMultiplyDouble(
        ReadOnlySpan<double> aR, ReadOnlySpan<double> aI,
        ReadOnlySpan<double> bR, ReadOnlySpan<double> bI,
        Span<double> cR, Span<double> cI,
        bool conjugateB = false)
    {
        int n = aR.Length;
        if (aI.Length != n || bR.Length != n || bI.Length != n || cR.Length != n || cI.Length != n)
            throw new ArgumentException(
                "All six spans must have identical length for ComplexMultiplyDouble.");

        int i = 0;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 4)
        {
            int simdLen = n & ~3;
            if (conjugateB)
            {
                for (; i < simdLen; i += 4)
                {
                    var ar = SimdKernels.ReadVector256(aR, i);
                    var ai = SimdKernels.ReadVector256(aI, i);
                    var br = SimdKernels.ReadVector256(bR, i);
                    var bi = SimdKernels.ReadVector256(bI, i);

                    // c = a · conj(b): cR = aR·bR + aI·bI,  cI = aI·bR − aR·bI
                    if (Fma.IsSupported)
                    {
                        // cR = aR·bR + aI·bI  →  fma(aI, bI, aR*bR)
                        SimdKernels.WriteVector256(cR, i, Fma.MultiplyAdd(ai, bi, Avx.Multiply(ar, br)));
                        // cI = aI·bR − aR·bI  →  fma(-aR, bI, aI*bR) = aI*bR - aR*bI
                        SimdKernels.WriteVector256(cI, i, Fma.MultiplyAddNegated(ar, bi, Avx.Multiply(ai, br)));
                    }
                    else
                    {
                        SimdKernels.WriteVector256(cR, i, Avx.Add(Avx.Multiply(ar, br), Avx.Multiply(ai, bi)));
                        SimdKernels.WriteVector256(cI, i, Avx.Subtract(Avx.Multiply(ai, br), Avx.Multiply(ar, bi)));
                    }
                }
            }
            else
            {
                for (; i < simdLen; i += 4)
                {
                    var ar = SimdKernels.ReadVector256(aR, i);
                    var ai = SimdKernels.ReadVector256(aI, i);
                    var br = SimdKernels.ReadVector256(bR, i);
                    var bi = SimdKernels.ReadVector256(bI, i);

                    // c = a · b: cR = aR·bR − aI·bI,  cI = aR·bI + aI·bR
                    if (Fma.IsSupported)
                    {
                        SimdKernels.WriteVector256(cR, i, Fma.MultiplyAddNegated(ai, bi, Avx.Multiply(ar, br)));
                        SimdKernels.WriteVector256(cI, i, Fma.MultiplyAdd(ai, br, Avx.Multiply(ar, bi)));
                    }
                    else
                    {
                        SimdKernels.WriteVector256(cR, i, Avx.Subtract(Avx.Multiply(ar, br), Avx.Multiply(ai, bi)));
                        SimdKernels.WriteVector256(cI, i, Avx.Add(Avx.Multiply(ar, bi), Avx.Multiply(ai, br)));
                    }
                }
            }
        }
#endif

        if (conjugateB)
        {
            for (; i < n; i++)
            {
                double ar = aR[i], ai = aI[i], br = bR[i], bi = bI[i];
                cR[i] = ar * br + ai * bi;
                cI[i] = ai * br - ar * bi;
            }
        }
        else
        {
            for (; i < n; i++)
            {
                double ar = aR[i], ai = aI[i], br = bR[i], bi = bI[i];
                cR[i] = ar * br - ai * bi;
                cI[i] = ar * bi + ai * br;
            }
        }
    }

    /// <summary>SIMD complex conjugate (double): outR = inR, outI = -inI</summary>
    [MethodImpl(HotInline)]
    public static void ComplexConjugateDouble(ReadOnlySpan<double> inR, ReadOnlySpan<double> inI,
        Span<double> outR, Span<double> outI)
    {
        int n = inR.Length;
        // Explicit length guards on all companion spans — ReadVector256 /
        // WriteVector256 use unchecked Unsafe.Add so a shorter peer span
        // would read/write past its allocation with undefined behavior.
        // Match ComplexMultiplyDouble's contract.
        if (inI.Length != n || outR.Length != n || outI.Length != n)
            throw new ArgumentException(
                "All four spans (inR, inI, outR, outI) must have identical length.");

        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 4)
        {
            var negMask = Vector256.Create(-0.0);
            int simdLen = n & ~3;
            for (; i < simdLen; i += 4)
            {
                SimdKernels.WriteVector256(outR, i, SimdKernels.ReadVector256(inR, i));
                SimdKernels.WriteVector256(outI, i, Avx.Xor(SimdKernels.ReadVector256(inI, i), negMask));
            }
        }
#endif
        for (; i < n; i++)
        {
            outR[i] = inR[i];
            outI[i] = -inI[i];
        }
    }

    /// <summary>SIMD complex magnitude (double): out = sqrt(re² + im²)</summary>
    [MethodImpl(HotInline)]
    public static void ComplexMagnitudeDouble(ReadOnlySpan<double> inR, ReadOnlySpan<double> inI, Span<double> output)
    {
        int n = inR.Length;
        if (inI.Length != n || output.Length != n)
            throw new ArgumentException(
                "All three spans (inR, inI, output) must have identical length.");

        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 4)
        {
            int simdLen = n & ~3;
            for (; i < simdLen; i += 4)
            {
                var re = SimdKernels.ReadVector256(inR, i);
                var im = SimdKernels.ReadVector256(inI, i);
                var magSq = Avx.Add(Avx.Multiply(re, re), Avx.Multiply(im, im));
                SimdKernels.WriteVector256(output, i, Avx.Sqrt(magSq));
            }
        }
#endif
        for (; i < n; i++)
            output[i] = Math.Sqrt(inR[i] * inR[i] + inI[i] * inI[i]);
    }

    /// <summary>SIMD complex magnitude squared (double): out = re² + im²</summary>
    [MethodImpl(HotInline)]
    public static void ComplexMagnitudeSquaredDouble(ReadOnlySpan<double> inR, ReadOnlySpan<double> inI, Span<double> output)
    {
        int n = inR.Length;
        if (inI.Length != n || output.Length != n)
            throw new ArgumentException(
                "All three spans (inR, inI, output) must have identical length.");

        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 4)
        {
            int simdLen = n & ~3;
            for (; i < simdLen; i += 4)
            {
                var re = SimdKernels.ReadVector256(inR, i);
                var im = SimdKernels.ReadVector256(inI, i);
                SimdKernels.WriteVector256(output, i, Avx.Add(Avx.Multiply(re, re), Avx.Multiply(im, im)));
            }
        }
#endif
        for (; i < n; i++)
            output[i] = inR[i] * inR[i] + inI[i] * inI[i];
    }

    /// <summary>SIMD complex add (double): outR = aR + bR, outI = aI + bI</summary>
    [MethodImpl(HotInline)]
    public static void ComplexAddDouble(ReadOnlySpan<double> aR, ReadOnlySpan<double> aI,
        ReadOnlySpan<double> bR, ReadOnlySpan<double> bI,
        Span<double> outR, Span<double> outI)
    {
        int n = aR.Length;
        if (aI.Length != n || bR.Length != n || bI.Length != n || outR.Length != n || outI.Length != n)
            throw new ArgumentException(
                "All six spans (aR, aI, bR, bI, outR, outI) must have identical length.");

        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 4)
        {
            int simdLen = n & ~3;
            for (; i < simdLen; i += 4)
            {
                SimdKernels.WriteVector256(outR, i, Avx.Add(SimdKernels.ReadVector256(aR, i), SimdKernels.ReadVector256(bR, i)));
                SimdKernels.WriteVector256(outI, i, Avx.Add(SimdKernels.ReadVector256(aI, i), SimdKernels.ReadVector256(bI, i)));
            }
        }
#endif
        for (; i < n; i++)
        {
            outR[i] = aR[i] + bR[i];
            outI[i] = aI[i] + bI[i];
        }
    }

    /// <summary>SIMD complex scale (double): outR = inR * s, outI = inI * s</summary>
    [MethodImpl(HotInline)]
    public static void ComplexScaleDouble(ReadOnlySpan<double> inR, ReadOnlySpan<double> inI,
        Span<double> outR, Span<double> outI, double scalar)
    {
        int n = inR.Length;
        if (inI.Length != n || outR.Length != n || outI.Length != n)
            throw new ArgumentException(
                "All four spans (inR, inI, outR, outI) must have identical length.");

        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 4)
        {
            var s = Vector256.Create(scalar);
            int simdLen = n & ~3;
            for (; i < simdLen; i += 4)
            {
                SimdKernels.WriteVector256(outR, i, Avx.Multiply(SimdKernels.ReadVector256(inR, i), s));
                SimdKernels.WriteVector256(outI, i, Avx.Multiply(SimdKernels.ReadVector256(inI, i), s));
            }
        }
#endif
        for (; i < n; i++)
        {
            outR[i] = inR[i] * scalar;
            outI[i] = inI[i] * scalar;
        }
    }

    /// <summary>SIMD cross-spectral density (double): X * conj(Y)</summary>
    [MethodImpl(HotInline)]
    public static void ComplexCrossSpectralDouble(ReadOnlySpan<double> xR, ReadOnlySpan<double> xI,
        ReadOnlySpan<double> yR, ReadOnlySpan<double> yI,
        Span<double> outR, Span<double> outI)
    {
        int n = xR.Length;
        if (xI.Length != n || yR.Length != n || yI.Length != n || outR.Length != n || outI.Length != n)
            throw new ArgumentException(
                "All six spans (xR, xI, yR, yI, outR, outI) must have identical length.");

        int i = 0;
#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 4)
        {
            int simdLen = n & ~3;
            for (; i < simdLen; i += 4)
            {
                var xr = SimdKernels.ReadVector256(xR, i);
                var xi = SimdKernels.ReadVector256(xI, i);
                var yr = SimdKernels.ReadVector256(yR, i);
                var yi = SimdKernels.ReadVector256(yI, i);
                SimdKernels.WriteVector256(outR, i, Avx.Add(Avx.Multiply(xr, yr), Avx.Multiply(xi, yi)));
                SimdKernels.WriteVector256(outI, i, Avx.Subtract(Avx.Multiply(xi, yr), Avx.Multiply(xr, yi)));
            }
        }
#endif
        for (; i < n; i++)
        {
            outR[i] = xR[i] * yR[i] + xI[i] * yI[i];
            outI[i] = xI[i] * yR[i] - xR[i] * yI[i];
        }
    }

    /// <summary>
    /// SIMD complex conjugate: outR = inR, outI = -inI
    /// </summary>
    [MethodImpl(HotInline)]
    public static void ComplexConjugate(ReadOnlySpan<float> inR, ReadOnlySpan<float> inI,
        Span<float> outR, Span<float> outI)
    {
        int n = inR.Length;
        int i = 0;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 8)
        {
            var negMask = Vector256.Create(-0.0f); // sign bit
            int simdLen = n & ~7;
            for (; i < simdLen; i += 8)
            {
                SimdKernels.WriteVector256(outR, i, SimdKernels.ReadVector256(inR, i));
                SimdKernels.WriteVector256(outI, i, Avx.Xor(SimdKernels.ReadVector256(inI, i), negMask));
            }
        }
#endif

        for (; i < n; i++)
        {
            outR[i] = inR[i];
            outI[i] = -inI[i];
        }
    }

    /// <summary>
    /// SIMD complex magnitude: out = sqrt(re^2 + im^2)
    /// </summary>
    [MethodImpl(HotInline)]
    public static void ComplexMagnitude(ReadOnlySpan<float> inR, ReadOnlySpan<float> inI, Span<float> output)
    {
        int n = inR.Length;
        int i = 0;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 8)
        {
            int simdLen = n & ~7;
            for (; i < simdLen; i += 8)
            {
                var re = SimdKernels.ReadVector256(inR, i);
                var im = SimdKernels.ReadVector256(inI, i);
                var magSq = Avx.Add(Avx.Multiply(re, re), Avx.Multiply(im, im));
                SimdKernels.WriteVector256(output, i, Avx.Sqrt(magSq));
            }
        }
#endif

        for (; i < n; i++)
        {
            output[i] = MathF.Sqrt(inR[i] * inR[i] + inI[i] * inI[i]);
        }
    }

    /// <summary>
    /// SIMD complex magnitude squared: out = re^2 + im^2 (no sqrt)
    /// </summary>
    [MethodImpl(HotInline)]
    public static void ComplexMagnitudeSquared(ReadOnlySpan<float> inR, ReadOnlySpan<float> inI, Span<float> output)
    {
        int n = inR.Length;
        int i = 0;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 8)
        {
            int simdLen = n & ~7;
            for (; i < simdLen; i += 8)
            {
                var re = SimdKernels.ReadVector256(inR, i);
                var im = SimdKernels.ReadVector256(inI, i);
                SimdKernels.WriteVector256(output, i, Avx.Add(Avx.Multiply(re, re), Avx.Multiply(im, im)));
            }
        }
#endif

        for (; i < n; i++)
        {
            output[i] = inR[i] * inR[i] + inI[i] * inI[i];
        }
    }

    /// <summary>
    /// SIMD complex scale: outR = inR * scalar, outI = inI * scalar
    /// </summary>
    [MethodImpl(HotInline)]
    public static void ComplexScale(ReadOnlySpan<float> inR, ReadOnlySpan<float> inI,
        Span<float> outR, Span<float> outI, float scalar)
    {
        int n = inR.Length;
        int i = 0;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 8)
        {
            var s = Vector256.Create(scalar);
            int simdLen = n & ~7;
            for (; i < simdLen; i += 8)
            {
                SimdKernels.WriteVector256(outR, i, Avx.Multiply(SimdKernels.ReadVector256(inR, i), s));
                SimdKernels.WriteVector256(outI, i, Avx.Multiply(SimdKernels.ReadVector256(inI, i), s));
            }
        }
#endif

        for (; i < n; i++)
        {
            outR[i] = inR[i] * scalar;
            outI[i] = inI[i] * scalar;
        }
    }

    /// <summary>
    /// SIMD complex add: outR = aR + bR, outI = aI + bI
    /// </summary>
    [MethodImpl(HotInline)]
    public static void ComplexAdd(ReadOnlySpan<float> aR, ReadOnlySpan<float> aI,
        ReadOnlySpan<float> bR, ReadOnlySpan<float> bI,
        Span<float> outR, Span<float> outI)
    {
        int n = aR.Length;
        int i = 0;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 8)
        {
            int simdLen = n & ~7;
            for (; i < simdLen; i += 8)
            {
                SimdKernels.WriteVector256(outR, i, Avx.Add(SimdKernels.ReadVector256(aR, i), SimdKernels.ReadVector256(bR, i)));
                SimdKernels.WriteVector256(outI, i, Avx.Add(SimdKernels.ReadVector256(aI, i), SimdKernels.ReadVector256(bI, i)));
            }
        }
#endif

        for (; i < n; i++)
        {
            outR[i] = aR[i] + bR[i];
            outI[i] = aI[i] + bI[i];
        }
    }

    /// <summary>
    /// SIMD cross-spectral density: X * conj(Y)
    /// outR = xR*yR + xI*yI, outI = xI*yR - xR*yI
    /// </summary>
    [MethodImpl(HotInline)]
    public static void ComplexCrossSpectral(ReadOnlySpan<float> xR, ReadOnlySpan<float> xI,
        ReadOnlySpan<float> yR, ReadOnlySpan<float> yI,
        Span<float> outR, Span<float> outI)
    {
        int n = xR.Length;
        int i = 0;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 8)
        {
            int simdLen = n & ~7;
            for (; i < simdLen; i += 8)
            {
                var xr = SimdKernels.ReadVector256(xR, i);
                var xi = SimdKernels.ReadVector256(xI, i);
                var yr = SimdKernels.ReadVector256(yR, i);
                var yi = SimdKernels.ReadVector256(yI, i);

                SimdKernels.WriteVector256(outR, i, Avx.Add(Avx.Multiply(xr, yr), Avx.Multiply(xi, yi)));
                SimdKernels.WriteVector256(outI, i, Avx.Subtract(Avx.Multiply(xi, yr), Avx.Multiply(xr, yi)));
            }
        }
#endif

        for (; i < n; i++)
        {
            outR[i] = xR[i] * yR[i] + xI[i] * yI[i];
            outI[i] = xI[i] * yR[i] - xR[i] * yI[i];
        }
    }

    /// <summary>
    /// SIMD complex phase: out = atan2(im, re) using an SVML-style polynomial approximation.
    /// ~1e-7 max abs error (near float epsilon), ~4x faster than scalar Math.Atan2.
    /// </summary>
    [MethodImpl(HotInline)]
    public static void ComplexPhase(ReadOnlySpan<float> inR, ReadOnlySpan<float> inI, Span<float> output)
    {
        int n = inR.Length;
        int i = 0;

#if NET5_0_OR_GREATER
        if (Avx.IsSupported && n >= 8)
        {
            // Degree-15 odd minimax for atan(x) on |x| <= 1 (8 coefficients), accurate to ~1e-7 —
            // the previous 4-term poly was ~0.02 off at x=1 (atan(1)=pi/4), which showed up as a
            // ~1.8% CPU-vs-GPU phase divergence. For |x| > 1 the swap below maps into [0,1].
            var c0 = Vector256.Create(0.9999993329f);
            var c1 = Vector256.Create(-0.3332985605f);
            var c2 = Vector256.Create(0.1994653599f);
            var c3 = Vector256.Create(-0.1390853351f);
            var c4 = Vector256.Create(0.0964200441f);
            var c5 = Vector256.Create(-0.0559098861f);
            var c6 = Vector256.Create(0.0218612288f);
            var c7 = Vector256.Create(-0.0040540580f);
            var halfPi = Vector256.Create(MathF.PI / 2f);
            var pi = Vector256.Create(MathF.PI);
            var zero = Vector256<float>.Zero;
            var one = Vector256.Create(1.0f);
            var negOne = Vector256.Create(-1.0f);
            var signMask = Vector256.Create(-0.0f);

            int simdLen = n & ~7;
            for (; i < simdLen; i += 8)
            {
                var re = SimdKernels.ReadVector256(inR, i);
                var im = SimdKernels.ReadVector256(inI, i);

                // Compute atan2(im, re) via atan(im/re) with quadrant correction
                var absRe = Avx.AndNot(signMask, re); // |re|
                var absIm = Avx.AndNot(signMask, im); // |im|

                // swap = |im| > |re| (use reciprocal for better range)
                var swap = Avx.Compare(absIm, absRe, FloatComparisonMode.OrderedGreaterThanSignaling);
                var num = Avx.BlendVariable(absIm, absRe, swap);
                var den = Avx.BlendVariable(absRe, absIm, swap);
                den = Avx.Max(den, Vector256.Create(1e-30f)); // avoid div by zero

                var t = Avx.Divide(num, den); // t = min/max, so |t| <= 1
                var t2 = Avx.Multiply(t, t);

                // Horner: atan(t) = t * (c0 + t2*(c1 + ... + t2*c7))
                var poly = Fma.IsSupported
                    ? Fma.MultiplyAdd(t2, c7, c6)
                    : Avx.Add(Avx.Multiply(t2, c7), c6);
                poly = Fma.IsSupported ? Fma.MultiplyAdd(t2, poly, c5) : Avx.Add(Avx.Multiply(t2, poly), c5);
                poly = Fma.IsSupported ? Fma.MultiplyAdd(t2, poly, c4) : Avx.Add(Avx.Multiply(t2, poly), c4);
                poly = Fma.IsSupported ? Fma.MultiplyAdd(t2, poly, c3) : Avx.Add(Avx.Multiply(t2, poly), c3);
                poly = Fma.IsSupported ? Fma.MultiplyAdd(t2, poly, c2) : Avx.Add(Avx.Multiply(t2, poly), c2);
                poly = Fma.IsSupported ? Fma.MultiplyAdd(t2, poly, c1) : Avx.Add(Avx.Multiply(t2, poly), c1);
                poly = Fma.IsSupported ? Fma.MultiplyAdd(t2, poly, c0) : Avx.Add(Avx.Multiply(t2, poly), c0);
                var atanVal = Avx.Multiply(t, poly);

                // If swapped: atan = pi/2 - atan
                atanVal = Avx.BlendVariable(atanVal, Avx.Subtract(halfPi, atanVal), swap);

                // Quadrant correction: re < 0, or re = -0 (atan2(+-0, -0) is +-pi, as Math.Atan2 and the scalar tail give).
                // A compare sees -0 == 0, so -0 is told from its sign bit: the equal-to-zero mask ANDed with re keeps
                // the sign bit only for -0, which BlendVariable reads.
                var reNeg = Avx.Or(
                    Avx.Compare(re, zero, FloatComparisonMode.OrderedLessThanSignaling),
                    Avx.And(Avx.Compare(re, zero, FloatComparisonMode.OrderedEqualNonSignaling), re));
                atanVal = Avx.BlendVariable(atanVal, Avx.Subtract(pi, atanVal), reNeg);

                // Sign from im
                var imSign = Avx.And(im, signMask);
                atanVal = Avx.Or(Avx.AndNot(signMask, atanVal), imSign);

                SimdKernels.WriteVector256(output, i, atanVal);
            }
        }
#endif

        for (; i < n; i++)
            output[i] = MathF.Atan2(inI[i], inR[i]);
    }

    /// <summary>
    /// SIMD complex from polar: outR = mag*cos(phase), outI = mag*sin(phase)
    /// Uses SVML-style polynomial sin/cos approximation.
    /// ~6 ulp max error, ~4x faster than scalar Math.Sin/Cos.
    /// </summary>
    [MethodImpl(HotInline)]
    public static void ComplexFromPolar(ReadOnlySpan<float> mag, ReadOnlySpan<float> phase,
        Span<float> outR, Span<float> outI)
    {
        if (mag.Length != phase.Length || mag.Length != outR.Length || mag.Length != outI.Length)
            throw new ArgumentException("All spans must have the same length.");

        // Reuse the quadrant-reduced SIMD implementation. The previous polynomial
        // evaluated sin(x + pi/2) directly over [-pi, pi], where its error grows to
        // several percent near the endpoints.
        SimdKernels.SinCos(phase, outI, outR);
        SimdKernels.VectorMultiply(mag, outR, outR);
        SimdKernels.VectorMultiply(mag, outI, outI);
    }
}
