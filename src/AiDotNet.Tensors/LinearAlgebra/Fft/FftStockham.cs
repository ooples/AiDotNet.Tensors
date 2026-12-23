// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Power-of-two FFT: Stockham's self-sorting radix-4 passes (a radix-2 pass ends an odd power), out of place between the
// caller's buffer and a scratch buffer of the same size, so there is no bit reversal and every pass walks memory in order.
// Twiddle factors come from tables computed with Math.Cos and Math.Sin directly; a recurrence loses digits as it steps.
// A transform larger than the cache is split into columns and rows that fit it, so memory is walked twice and not once a pass.

using System;
using System.Buffers;
using System.Threading;
#if NET7_0_OR_GREATER
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.LinearAlgebra.Fft;

internal static class FftStockham
{
    // Tables[b] belongs to passes over subsequences of length L = 2^b, b >= 3. For each pair of positions p, p + 1 below L / 4
    // it holds w^p, w^(p+1), w^2p, w^2(p+1), w^3p, w^3(p+1) with w = exp(-2 pi i / L), each as real, imaginary.
    private static readonly double[]?[] Tables = new double[32][];

    // Roots[b] holds exp(-2 pi i k / 2^b) for k below 2^b / 4, as real, imaginary.
    private static readonly double[]?[] Roots = new double[32][];

    // From this length on a transform goes through columns and rows, of which this many are worked on together.
    private const int SplitLength = 1 << 16;
    private const int Together = 8;

    private static int Bits(int length)
    {
        int bits = 0;
        while (1 << bits < length) bits++;
        return bits;
    }

    private static double[] FirstRoots(int length)
    {
        int bits = Bits(length);
        double[]? roots = Volatile.Read(ref Roots[bits]);
        if (roots is not null) return roots;

        roots = new double[length / 2];
        for (int k = 0; k < length / 4; k++)
        {
            double angle = -2.0 * Math.PI * k / length;
            roots[2 * k] = Math.Cos(angle);
            roots[(2 * k) + 1] = Math.Sin(angle);
        }

        Volatile.Write(ref Roots[bits], roots);
        return roots;
    }

    private static double[] Table(int length)
    {
        int bits = Bits(length);
        double[]? table = Volatile.Read(ref Tables[bits]);
        if (table is not null) return table;

        int positions = length / 4;
        table = new double[6 * positions];
        double step = -2.0 * Math.PI / length;
        for (int p = 0; p < positions; p++)
        {
            int at = (12 * (p / 2)) + (2 * (p & 1));
            for (int power = 1; power <= 3; power++, at += 4)
            {
                double angle = step * ((long)power * p);
                table[at] = Math.Cos(angle);
                table[at + 1] = Math.Sin(angle);
            }
        }

        // Two threads may compute the same table; either copy will do.
        Volatile.Write(ref Tables[bits], table);
        return table;
    }

    /// <summary>
    /// Transforms <paramref name="data"/>, <paramref name="n"/> interleaved complex values (a power of two), in place and
    /// without scaling. The inverse conjugates the twiddle factors.
    /// </summary>
    internal static unsafe void Transform(Span<double> data, int n, bool inverse)
    {
        fixed (double* start = data) Transform(start, n, inverse);
    }

    private static unsafe void Transform(double* start, int n, bool inverse)
    {
        if (n < 2) return;
        double[] rented = ArrayPool<double>.Shared.Rent(2 * n);
        try
        {
            fixed (double* scratch = rented)
            {
                if (n >= SplitLength)
                {
                    Split(start, scratch, n, inverse);
                    return;
                }

                double* result = Passes(start, scratch, n, 1, inverse);
                if (result != start) Buffer.MemoryCopy(result, start, 16L * n, 16L * n);
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rented);
        }
    }

    // Transforms `stride` interleaved signals of `length` values between two buffers; returns the one that holds the result.
    private static unsafe double* Passes(double* from, double* to, int length, int stride, bool inverse)
    {
        for (; length >= 4; length >>= 2, stride <<= 2)
        {
            Pass4(from, to, length, stride, inverse);
            double* swap = from;
            from = to;
            to = swap;
        }

        if (length < 2) return from;
        Pass2(from, to, stride);
        return to;
    }

    // With t = r columns + c and k = u + rows v, the transform is one over r for every column c, a twist by exp(-2 pi i c u / n),
    // and one over c for every row u.
    private static unsafe void Split(double* data, double* scratch, int n, bool inverse)
    {
        int shift = Bits(n) / 2, columns = 1 << shift, rows = n / columns;
        double sign = inverse ? 1.0 : -1.0;
        double[] rented = ArrayPool<double>.Shared.Rent((4 * Together * Math.Max(rows, columns)) + (4 * columns) + (2 * rows));
        try
        {
            fixed (double* work = rented)
            {
                double* other = work + (2 * Together * Math.Max(rows, columns));
                // exp(-+2 pi i m / n) is the product of the entries for m % columns and for m / columns.
                double* fine = other + (2 * Together * Math.Max(rows, columns)), coarse = fine + (2 * columns);
                for (int j = 0; j < columns; j++)
                {
                    fine[2 * j] = Math.Cos(2.0 * Math.PI * j / n);
                    fine[(2 * j) + 1] = sign * Math.Sin(2.0 * Math.PI * j / n);
                }

                for (int j = 0; j < rows; j++)
                {
                    coarse[2 * j] = Math.Cos(2.0 * Math.PI * j / rows);
                    coarse[(2 * j) + 1] = sign * Math.Sin(2.0 * Math.PI * j / rows);
                }

                for (int c = 0; c < columns; c += Together)
                {
                    for (int row = 0; row < rows; row++)
                    {
                        Buffer.MemoryCopy(data + (2L * ((row * columns) + c)), work + (2 * Together * row), 16 * Together, 16 * Together);
                    }

                    double* turned = Passes(work, other, rows, Together, inverse);
                    for (int u = 0; u < rows; u++)
                    {
                        double* from = turned + (2 * Together * u), to = scratch + (2L * ((u * columns) + c));
                        for (int j = 0; j < Together; j++)
                        {
                            int m = u * (c + j);
                            double* a = fine + (2 * (m & (columns - 1))), b = coarse + (2 * (m >> shift));
                            double wRe = (a[0] * b[0]) - (a[1] * b[1]), wIm = (a[0] * b[1]) + (a[1] * b[0]);
                            double re = from[2 * j], im = from[(2 * j) + 1];
                            to[2 * j] = (re * wRe) - (im * wIm);
                            to[(2 * j) + 1] = (re * wIm) + (im * wRe);
                        }
                    }
                }

                for (int u = 0; u < rows; u += Together)
                {
                    // Interleaved, the rows are transformed together and leave the passes in the order the result wants.
                    for (int c = 0; c < columns; c++)
                    {
                        for (int j = 0; j < Together; j++)
                        {
                            double* from = scratch + (2L * (((u + j) * columns) + c)), to = work + (2 * ((Together * c) + j));
                            to[0] = from[0];
                            to[1] = from[1];
                        }
                    }

                    double* turned = Passes(work, other, columns, Together, inverse);
                    for (int v = 0; v < columns; v++)
                    {
                        Buffer.MemoryCopy(turned + (2 * Together * v), data + (2L * ((rows * v) + u)), 16 * Together, 16 * Together);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<double>.Shared.Return(rented);
        }
    }

    /// <summary>
    /// The half spectrum of a real signal: bins 0 to n / 2 as interleaved complex values in <paramref name="spectrum"/>, whose
    /// first n values hold the signal on entry (n a power of two, at least 2). The even and odd samples form one complex signal
    /// of half the length, and its spectrum is taken apart by symmetry.
    /// </summary>
    internal static unsafe void RealForward(Span<double> spectrum, int n)
    {
        fixed (double* start = spectrum) RealForward(start, n);
    }

    /// <summary><see cref="RealForward(Span{double}, int)"/> on n + 2 values that start at <paramref name="first"/>.</summary>
    internal static unsafe void RealForward(ref double first, int n)
    {
        fixed (double* start = &first) RealForward(start, n);
    }

    private static unsafe void RealForward(double* spectrum, int n)
    {
        int half = n / 2;
        Transform(spectrum, half, inverse: false);
        double re = spectrum[0], im = spectrum[1];
        spectrum[0] = re + im;
        spectrum[1] = 0.0;
        spectrum[n] = re - im;
        spectrum[n + 1] = 0.0;
        if (half < 2) return;

        // X[k] = E[k] + w^k O[k] and X[half - k] = conj(E[k] - w^k O[k]), where E[k] = (Z[k] + conj Z[half - k]) / 2 and
        // O[k] = (Z[k] - conj Z[half - k]) / 2i are the spectra of the even and the odd samples.
        spectrum[half + 1] = -spectrum[half + 1];
        if (half < 4) return;
        fixed (double* roots = FirstRoots(n))
        {
            int k = 1;
#if NET7_0_OR_GREATER
            if (Fma.IsSupported)
            {
                Vector256<double> halves = Vector256.Create(0.5), conjugate = Vector256.Create(0.0, -0.0, 0.0, -0.0);
                for (; k + 2 <= half / 2; k += 2)
                {
                    double* first = spectrum + (2 * k), last = spectrum + (2 * (half - k - 1));
                    Vector256<double> low = Avx.LoadVector256(first), w = Avx.LoadVector256(roots + (2 * k));
                    Vector256<double> stored = Avx.LoadVector256(last);
                    Vector256<double> high = Avx.Xor(Avx.Permute2x128(stored, stored, 0x01), conjugate);
                    Vector256<double> even = Avx.Multiply(halves, Avx.Add(low, high));
                    // -i (low - high) / 2
                    Vector256<double> odd = Avx.Xor(Avx.Permute(Avx.Multiply(halves, Avx.Subtract(low, high)), 0b0101), conjugate);
                    Vector256<double> turned = Times(odd, Avx.Permute(w, 0b0000), Avx.Permute(w, 0b1111));
                    Avx.Store(first, Avx.Add(even, turned));
                    Vector256<double> mirrored = Avx.Xor(Avx.Subtract(even, turned), conjugate);
                    Avx.Store(last, Avx.Permute2x128(mirrored, mirrored, 0x01));
                }
            }
#endif
            for (; k < half / 2; k++)
            {
                double* low = spectrum + (2 * k), high = spectrum + (2 * (half - k)), w = roots + (2 * k);
                double evenRe = 0.5 * (low[0] + high[0]), evenIm = 0.5 * (low[1] - high[1]);
                double oddRe = 0.5 * (low[1] + high[1]), oddIm = 0.5 * (high[0] - low[0]);
                double turnedRe = (w[0] * oddRe) - (w[1] * oddIm), turnedIm = (w[0] * oddIm) + (w[1] * oddRe);
                low[0] = evenRe + turnedRe;
                low[1] = evenIm + turnedIm;
                high[0] = evenRe - turnedRe;
                high[1] = turnedIm - evenIm;
            }
        }
    }

    private static unsafe void Pass2(double* from, double* to, int stride)
    {
        int count = 2 * stride, i = 0;
#if NET7_0_OR_GREATER
        for (; i + 4 <= count; i += 4)
        {
            Vector256<double> a = Vector256.Load(from + i), b = Vector256.Load(from + count + i);
            (a + b).Store(to + i);
            (a - b).Store(to + count + i);
        }
#endif
        for (; i < count; i++)
        {
            double a = from[i], b = from[count + i];
            to[i] = a + b;
            to[count + i] = a - b;
        }
    }

    // One radix-4 pass over `stride` interleaved subsequences of `length` values.
    private static unsafe void Pass4(double* from, double* to, int length, int stride, bool inverse)
    {
        int quarter = length / 4, block = 2 * stride, leap = block * quarter;
        if (length == 4)
        {
            // Every twiddle factor is one.
            Butterflies(from, to, block, leap, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, inverse);
            return;
        }

        double sign = inverse ? -1.0 : 1.0;
        fixed (double* table = Table(length))
        {
#if NET7_0_OR_GREATER
            if (stride == 1 && Fma.IsSupported)
            {
                FirstPass(from, to, quarter, table, inverse);
                return;
            }
#endif
            for (int p = 0; p < quarter; p++)
            {
                double* w = table + (12 * (p / 2)) + (2 * (p & 1));
                Butterflies(
                    from + (block * p), to + (4L * block * p), block, leap,
                    w[0], sign * w[1], w[4], sign * w[5], w[8], sign * w[9], inverse);
            }
        }
    }

    // The butterflies that share their twiddle factors: `block` doubles from each of four places `leap` apart, to four places
    // `block` apart.
    private static unsafe void Butterflies(
        double* from, double* to, int block, int leap,
        double w1Re, double w1Im, double w2Re, double w2Im, double w3Re, double w3Im, bool inverse)
    {
        double* second = from + leap, third = second + leap, fourth = third + leap;
        double* to1 = to + block, to2 = to1 + block, to3 = to2 + block;
        int i = 0;
#if NET7_0_OR_GREATER
        if (Fma.IsSupported)
        {
            Vector256<double> re1 = Vector256.Create(w1Re), im1 = Vector256.Create(w1Im), re2 = Vector256.Create(w2Re);
            Vector256<double> im2 = Vector256.Create(w2Im), re3 = Vector256.Create(w3Re), im3 = Vector256.Create(w3Im);
            Vector256<double> turn = QuarterTurn(inverse);
            for (; i + 4 <= block; i += 4)
            {
                Vector256<double> a = Avx.LoadVector256(from + i), b = Avx.LoadVector256(second + i);
                Vector256<double> c = Avx.LoadVector256(third + i), d = Avx.LoadVector256(fourth + i);
                Vector256<double> sum = Avx.Add(a, c), difference = Avx.Subtract(a, c), other = Avx.Add(b, d);
                Vector256<double> turned = Avx.Xor(Avx.Permute(Avx.Subtract(b, d), 0b0101), turn);
                Avx.Store(to + i, Avx.Add(sum, other));
                Avx.Store(to1 + i, Times(Avx.Add(difference, turned), re1, im1));
                Avx.Store(to2 + i, Times(Avx.Subtract(sum, other), re2, im2));
                Avx.Store(to3 + i, Times(Avx.Subtract(difference, turned), re3, im3));
            }
        }
#endif
        double sign = inverse ? -1.0 : 1.0;
        for (; i < block; i += 2)
        {
            double sumRe = from[i] + third[i], sumIm = from[i + 1] + third[i + 1];
            double differenceRe = from[i] - third[i], differenceIm = from[i + 1] - third[i + 1];
            double otherRe = second[i] + fourth[i], otherIm = second[i + 1] + fourth[i + 1];
            // -i (b - d), or i (b - d) for the inverse.
            double turnedRe = sign * (second[i + 1] - fourth[i + 1]), turnedIm = -sign * (second[i] - fourth[i]);
            to[i] = sumRe + otherRe;
            to[i + 1] = sumIm + otherIm;
            double re = differenceRe + turnedRe, im = differenceIm + turnedIm;
            to1[i] = (re * w1Re) - (im * w1Im);
            to1[i + 1] = (re * w1Im) + (im * w1Re);
            re = sumRe - otherRe;
            im = sumIm - otherIm;
            to2[i] = (re * w2Re) - (im * w2Im);
            to2[i + 1] = (re * w2Im) + (im * w2Re);
            re = differenceRe - turnedRe;
            im = differenceIm - turnedIm;
            to3[i] = (re * w3Re) - (im * w3Im);
            to3[i + 1] = (re * w3Im) + (im * w3Re);
        }
    }

#if NET7_0_OR_GREATER
    // The signs that make a swapped pair (im, re) into -i (re + i im) = (im, -re), or for the inverse i (re + i im) = (-im, re).
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> QuarterTurn(bool inverse) =>
        inverse ? Vector256.Create(-0.0, 0.0, -0.0, 0.0) : Vector256.Create(0.0, -0.0, 0.0, -0.0);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> Times(Vector256<double> value, Vector256<double> re, Vector256<double> im) =>
        Fma.MultiplyAddSubtract(value, re, Avx.Multiply(Avx.Permute(value, 0b0101), im));

    // The pass with stride 1, two positions at a time; `quarter` is even.
    private static unsafe void FirstPass(double* from, double* to, int quarter, double* table, bool inverse)
    {
        double* second = from + (2 * quarter), third = second + (2 * quarter), fourth = third + (2 * quarter);
        Vector256<double> turn = QuarterTurn(inverse), conjugate = Vector256.Create(inverse ? -0.0 : 0.0);
        for (int i = 0; i < 2 * quarter; i += 4, table += 12, to += 16)
        {
            Vector256<double> a = Avx.LoadVector256(from + i), b = Avx.LoadVector256(second + i);
            Vector256<double> c = Avx.LoadVector256(third + i), d = Avx.LoadVector256(fourth + i);
            Vector256<double> w1 = Avx.LoadVector256(table), w2 = Avx.LoadVector256(table + 4), w3 = Avx.LoadVector256(table + 8);
            Vector256<double> sum = Avx.Add(a, c), difference = Avx.Subtract(a, c), other = Avx.Add(b, d);
            Vector256<double> turned = Avx.Xor(Avx.Permute(Avx.Subtract(b, d), 0b0101), turn);
            Vector256<double> r0 = Avx.Add(sum, other);
            Vector256<double> r1 = Times(Avx.Add(difference, turned), Avx.Permute(w1, 0b0000), Avx.Xor(Avx.Permute(w1, 0b1111), conjugate));
            Vector256<double> r2 = Times(Avx.Subtract(sum, other), Avx.Permute(w2, 0b0000), Avx.Xor(Avx.Permute(w2, 0b1111), conjugate));
            Vector256<double> r3 = Times(Avx.Subtract(difference, turned), Avx.Permute(w3, 0b0000), Avx.Xor(Avx.Permute(w3, 0b1111), conjugate));
            Avx.Store(to, Avx.Permute2x128(r0, r1, 0x20));
            Avx.Store(to + 4, Avx.Permute2x128(r2, r3, 0x20));
            Avx.Store(to + 8, Avx.Permute2x128(r0, r1, 0x31));
            Avx.Store(to + 12, Avx.Permute2x128(r2, r3, 0x31));
        }
    }
#endif
}
