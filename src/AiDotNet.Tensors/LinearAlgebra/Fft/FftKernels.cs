// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Self-contained, allocation-lean FFT kernels:
//   - PowerOfTwoNoScale — Stockham radix-4 (FftStockham) for n = 2^k
//   - Bluestein      — chirp-z for arbitrary n via a length-M ≥ 2n-1 power-of-2 FFT
//   - ApplyScale     — per-FftNorm pre/post scaling
//
// Layout convention: interleaved real/imag pairs in `double[2 * n]`. Stride-free,
// cache-friendly, zero generic overhead. Upper tiers (Tensor-level, per-dtype)
// convert to/from this double layout once per call.
//
// Supply-chain note: no external FFT library is called. Twiddles are materialized
// from sin/cos; Bluestein chirps from the same. This is the entire numerical
// FFT surface for the library.

using System;
using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Tensors.LinearAlgebra.Fft;

internal static class FftKernels
{
    /// <summary>
    /// In-place 1D FFT (arbitrary length). <paramref name="buf"/> is interleaved
    /// real/imag with <c>buf.Length == 2 * n</c>. On return, <paramref name="buf"/>
    /// holds the transformed spectrum; the chosen <see cref="FftNorm"/> scaling is applied.
    /// </summary>
    /// <param name="buf">Interleaved complex buffer, modified in place.</param>
    /// <param name="n">Logical transform length (<c>buf.Length / 2</c>).</param>
    /// <param name="inverse">True for IFFT (conjugate twiddles), false for FFT.</param>
    /// <param name="norm">Normalization convention; see <see cref="FftNorm"/>.</param>
    internal static void Transform1D(Span<double> buf, int n, bool inverse, FftNorm norm)
    {
        if (n <= 0) return;
        if (buf.Length < 2 * n) throw new ArgumentException("buf must hold at least 2*n doubles.", nameof(buf));
        if (n == 1)
        {
            ApplyScale(buf, n, inverse, norm);
            return;
        }
        if (IsPowerOfTwo(n))
        {
            PowerOfTwoNoScale(buf, n, inverse);
        }
        else
        {
            Bluestein(buf, n, inverse);
        }
        ApplyScale(buf, n, inverse, norm);
    }

    /// <summary>
    /// Unnormalized transform for a power-of-two length: the caller owns the 1/n scaling.
    /// </summary>
    internal static void PowerOfTwoNoScale(Span<double> buf, int n, bool inverse)
        => FftStockham.Transform(buf, n, inverse);

    /// <summary>
    /// Unnormalized transform for a length that is NOT a power of two.
    /// </summary>
    /// <remarks>
    /// Same raw contract as <see cref="PowerOfTwoNoScale"/>: no 1/n scaling is applied, the
    /// caller owns normalization. Exposed for the engine's native FFT paths, whose radix-2
    /// butterfly reads past the end of the buffer for any other length.
    /// </remarks>
    internal static void BluesteinNoScale(Span<double> buf, int n, bool inverse)
        => Bluestein(buf, n, inverse);

    // ── Bluestein chirp-z for arbitrary n ──────────────────────────────────
    // Identity: n*k = (n² + k² − (k−n)²) / 2, so the DFT
    //   X[k] = Σ x[n] · e^{−iπk²/N} · e^{iπ(k−n)²/N} · e^{−iπn²/N}
    //        = e^{−iπk²/N} · (a ⊛ b)[k]   with
    //   a[n] = x[n] · e^{−iπn²/N},    b[n] = e^{iπn²/N}
    // where ⊛ is aperiodic convolution. Compute the convolution with a length
    // M ≥ 2N − 1 power-of-2 FFT; "wrap" b into the negative-index half
    // of the length-M buffer so the circular convolution mod M realizes the
    // desired aperiodic convolution for indices 0..N−1.
    //
    // For the inverse transform we conjugate: a[n] = x[n] · e^{+iπn²/N} etc.
    private static void Bluestein(Span<double> buf, int n, bool inverse)
    {
        var plan = FftPlanCache.GetOrCreateBluestein(n, inverse);
        int m = plan.M;
        var cRe = plan.ChirpRe;
        var cIm = plan.ChirpIm;

        // a[i] = x[i] * c[i]  for i in [0, n), zero-padded to M.
        double[] rented = ArrayPool<double>.Shared.Rent(2 * m);
        try
        {
            Span<double> a = rented.AsSpan(0, 2 * m);
            for (int i = 0; i < n; i++)
            {
                double xRe = buf[2 * i];
                double xIm = buf[2 * i + 1];
                a[2 * i] = xRe * cRe[i] - xIm * cIm[i];
                a[2 * i + 1] = xRe * cIm[i] + xIm * cRe[i];
            }
            if (m > n)
                a.Slice(2 * n, 2 * (m - n)).Clear();

            // Convolve: A = FFT(a); multiply by pre-transformed B spectrum from the
            // cached plan (plan.BSpectrum{Re,Im}); IFFT; final chirp multiply.
            PowerOfTwoNoScale(a, m, inverse: false);
            var bRe = plan.BSpectrumRe;
            var bIm = plan.BSpectrumIm;
            for (int i = 0; i < m; i++)
            {
                double aRe = a[2 * i];
                double aIm = a[2 * i + 1];
                a[2 * i] = aRe * bRe[i] - aIm * bIm[i];
                a[2 * i + 1] = aRe * bIm[i] + aIm * bRe[i];
            }
            PowerOfTwoNoScale(a, m, inverse: true);

            // Final chirp multiply fused with 1/M inverse scaling (only 0..n-1 needed).
            double invM = 1.0 / m;
            for (int k = 0; k < n; k++)
            {
                double rRe = a[2 * k] * invM;
                double rIm = a[2 * k + 1] * invM;
                buf[2 * k] = rRe * cRe[k] - rIm * cIm[k];
                buf[2 * k + 1] = rRe * cIm[k] + rIm * cRe[k];
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// Apply the <see cref="FftNorm"/> scale factor to an in-place transform
    /// result. <paramref name="inverse"/> selects which side of the norm
    /// receives the extra factor.
    /// </summary>
    internal static void ApplyScale(Span<double> buf, int n, bool inverse, FftNorm norm)
        => ApplyScale(buf, n, n, inverse, norm);

    /// <summary>The scale of a length-<paramref name="n"/> transform, applied to its first <paramref name="count"/> values.</summary>
    internal static void ApplyScale(Span<double> buf, int n, int count, bool inverse, FftNorm norm)
    {
        double scale = ScaleFor(n, inverse, norm);
        if (scale == 1.0) return;
        int len = 2 * count;
        int i = 0;
        int w = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= w)
        {
            var vScale = new System.Numerics.Vector<double>(scale);
            int end = len - (len % w);
            ref double bRef = ref MemoryMarshal.GetReference(buf);
            for (; i < end; i += w)
            {
                var v = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                    ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, i)));
                Unsafe.WriteUnaligned(
                    ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, i)), v * vScale);
            }
        }
        for (; i < len; i++) buf[i] *= scale;
    }

    /// <summary>
    /// Returns the scalar applied to a length-<paramref name="n"/> transform
    /// under the requested normalization convention.
    /// </summary>
    internal static double ScaleFor(int n, bool inverse, FftNorm norm) => norm switch
    {
        FftNorm.Backward => inverse ? 1.0 / n : 1.0,
        FftNorm.Forward => inverse ? 1.0 : 1.0 / n,
        FftNorm.Ortho => 1.0 / Math.Sqrt(n),
        _ => throw new ArgumentOutOfRangeException(nameof(norm), norm, "Unknown FftNorm."),
    };

    internal static bool IsPowerOfTwo(int n) => n > 0 && (n & (n - 1)) == 0;
}
