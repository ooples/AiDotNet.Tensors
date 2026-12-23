using System;
using static AiDotNet.Tensors.LinearAlgebra.Decompositions.DenseKernels;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// The matrix exponential by scaling, a Padé quotient of degree 13 and squaring (Higham 2005), and with it its derivative
/// in one direction (Al-Mohy and Higham 2009), which costs about three exponentials instead of the eight of one matrix
/// of twice the size. The exponential itself is scaled by its powers instead of its norm (Al-Mohy and Higham 2010, "A New Scaling
/// and Squaring Algorithm for the Matrix Exponential"), because a matrix with large entries can have small powers, and every
/// squaring that is not needed costs digits.
/// </summary>
internal static class MatrixExponential
{
    // Up to these 1-norms degree 13 is exact to double precision, for the exponential and for its derivative.
    private const double LargestNorm = 5.371920351148152;
    private const double LargestNormOfDerivative = 4.74;
    private const int BlockSize = 32;

    // A direction with larger entries is scaled down, which leaves room for the sums of its products.
    private const double LargestEntry = 1e290;

    // Divided by the first one, so that a product with a large entry stays finite.
    private static readonly double[] Pade = Array.ConvertAll(
        new[]
        {
            64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0, 129060195264000.0, 10559470521600.0,
            670442572800.0, 33522128640.0, 1323241920.0, 40840800.0, 960960.0, 16380.0, 182.0, 1.0,
        },
        c => c / 64764752532480000.0);

    // The base 2 logarithm of the first coefficient of the backward error, 1 / (26! / 13!^2 * 27!).
    private static readonly double LogOfErrorCoefficient = -Math.Log(113250775606021113483283660800000000.0, 2.0);

    /// <summary>exp(A), and the derivative of exp at A in the given direction; all n x n and stored by column.</summary>
    internal static (double[] Value, double[]? Derivative) Compute(double[] a, int n, double[]? direction = null)
    {
        double largest = 0.0;
        foreach (double entry in a) largest = Math.Abs(entry) <= largest ? largest : Math.Abs(entry); // Keeps NaN.
        if (double.IsNaN(largest) || double.IsInfinity(largest))
            return (Filled(n * n, double.NaN), direction is null ? null : Filled(n * n, double.NaN));

        // A = 2^unit X. The unit is 0 unless the norm or a power overflows then; otherwise the norm of X is at most 1.
        int unit = 0;
        double[] x = a, x2 = Times(x, x, n), x4 = Times(x2, x2, n), x6 = Times(x4, x2, n);
        double norm = Norm(x, n), powers = norm + Norm(x2, n) + Norm(x4, n) + Norm(x6, n);
        if (double.IsNaN(powers) || double.IsInfinity(powers))
        {
            // Large and small entries that face each other become alike by balancing; one scale for all would lose the small ones.
            if (Balance(a, n) is { } exponents) return ComputeBalanced(a, n, direction, exponents);

            unit = Math.Max(0, (int)Math.Ceiling(Math.Log(largest, 2.0) + Math.Log(n, 2.0)));
            x = Shifted(a, -unit);
            x2 = Times(x, x, n);
            x4 = Times(x2, x2, n);
            x6 = Times(x4, x2, n);
            norm = Norm(x, n);
        }

        int squarings;
        if (direction is null)
        {
            double size = Math.Max(Math.Pow(Norm(x4, n), 1.0 / 4.0), Math.Pow(Norm(x6, n), 1.0 / 6.0));
            squarings = Squarings(size, unit, LargestNorm);
            // Entries of different signs can make the powers small while the coefficients still lose digits.
            double lost = LogOfErrorCoefficient + LogOfPower(x, n, 27) + 26.0 * (unit - squarings) - Math.Log(norm, 2.0) + 53.0;
            if (lost > 0.0) squarings += (int)Math.Ceiling(lost / 26.0);
        }
        else
        {
            squarings = Squarings(norm, unit, LargestNormOfDerivative);
        }

        int shift = unit - squarings;
        if (shift != 0) (x, x2, x4, x6) = (Shifted(x, shift), Shifted(x2, 2 * shift), Shifted(x4, 4 * shift), Shifted(x6, 6 * shift));
        double[] w1 = Sum(x6, Pade[13], x4, Pade[11], x2, Pade[9]), w2 = Sum(x6, Pade[7], x4, Pade[5], x2, Pade[3]);
        double[] z1 = Sum(x6, Pade[12], x4, Pade[10], x2, Pade[8]), z2 = Sum(x6, Pade[6], x4, Pade[4], x2, Pade[2]);
        for (int i = 0; i < n; i++)
        {
            w2[i * n + i] += Pade[1];
            z2[i * n + i] += Pade[0];
        }

        double[] w = Sum(Times(x6, w1, n), 1.0, w2, 1.0), u = Times(x, w, n), v = Sum(Times(x6, z1, n), 1.0, z2, 1.0);
        double[] lu = Sum(v, 1.0, u, -1.0), value = Sum(v, 1.0, u, 1.0);
        int[] pivots = Factor(lu, n);
        Solve(lu, pivots, value, n);

        double[]? derivative = null;
        double length = 1.0;
        if (direction is not null)
        {
            // The derivative of every line above. It is linear in the direction, which is made smaller only when its largest entry
            // could overflow, so that entries far below that one keep their digits.
            double biggest = 0.0;
            foreach (double d in direction) biggest = Math.Max(biggest, Math.Abs(d));
            if (biggest > LargestEntry && !double.IsInfinity(biggest)) length = Math.Pow(2.0, Math.Ceiling(Math.Log(biggest / LargestEntry, 2.0)));
            double[] e = Shifted(Array.ConvertAll(direction, d => d / length), -squarings);
            double[] m2 = Sum(Times(x, e, n), 1.0, Times(e, x, n), 1.0), m4 = Sum(Times(x2, m2, n), 1.0, Times(m2, x2, n), 1.0);
            double[] m6 = Sum(Times(x4, m2, n), 1.0, Times(m4, x2, n), 1.0);
            double[] dw = Sum(
                Times(x6, Sum(m6, Pade[13], m4, Pade[11], m2, Pade[9]), n), 1.0, Times(m6, w1, n), 1.0,
                Sum(m6, Pade[7], m4, Pade[5], m2, Pade[3]), 1.0);
            double[] du = Sum(Times(x, dw, n), 1.0, Times(e, w, n), 1.0);
            double[] dv = Sum(
                Times(x6, Sum(m6, Pade[12], m4, Pade[10], m2, Pade[8]), n), 1.0, Times(m6, z1, n), 1.0,
                Sum(m6, Pade[6], m4, Pade[4], m2, Pade[2]), 1.0);
            derivative = Sum(du, 1.0, dv, 1.0, Times(Sum(du, 1.0, dv, -1.0), value, n), 1.0);
            Solve(lu, pivots, derivative, n);
        }

        for (int s = 0; s < squarings; s++)
        {
            if (derivative is not null) derivative = Sum(Times(value, derivative, n), 1.0, Times(derivative, value, n), 1.0);
            value = Times(value, value, n);
        }

        for (int i = 0; i < derivative?.Length; i++) derivative[i] *= length;
        return (value, derivative);
    }

    // exp(A) = D exp(D^-1 A D) D^-1, and the derivative in the direction E is D L(D^-1 A D, D^-1 E D) D^-1.
    private static (double[] Value, double[]? Derivative) ComputeBalanced(double[] a, int n, double[]? direction, int[] exponents)
    {
        var (value, derivative) = Compute(Similar(a, n, exponents, 1), n, direction is null ? null : Similar(direction, n, exponents, 1));
        return (Similar(value, n, exponents, -1), derivative is null ? null : Similar(derivative, n, exponents, -1));
    }

    // The exponents of the powers of two D for which every row and column of D^-1 A D that are both nonzero have a largest entry
    // of about the same size beside the diagonal, as LAPACK's gebal; null when A is like that already.
    private static int[]? Balance(double[] a, int n)
    {
        var logs = Array.ConvertAll(a, v => v == 0.0 ? double.NegativeInfinity : Math.Log(Math.Abs(v), 2.0));
        var exponents = new int[n];
        bool changed = true, any = false;
        for (int sweep = 0; changed && sweep < 100; sweep++)
        {
            changed = false;
            for (int k = 0; k < n; k++)
            {
                double column = double.NegativeInfinity, row = double.NegativeInfinity;
                for (int i = 0; i < n; i++)
                {
                    if (i == k) continue;
                    column = Math.Max(column, logs[k * n + i] - exponents[i]);
                    row = Math.Max(row, logs[i * n + k] + exponents[i]);
                }

                if (double.IsNegativeInfinity(column) || double.IsNegativeInfinity(row)) continue;
                int best = (int)Math.Round((row - column) / 2.0);
                if (Math.Abs(best - exponents[k]) <= 1) continue;
                exponents[k] = best;
                changed = any = true;
            }
        }

        return any ? exponents : null;
    }

    // Entry (i, j) times 2^(sign (exponents[j] - exponents[i])).
    private static double[] Similar(double[] a, int n, int[] exponents, int sign)
    {
        var result = new double[a.Length];
        for (int j = 0; j < n; j++)
            for (int i = 0; i < n; i++)
            {
                int exponent = sign * (exponents[j] - exponents[i]), half = exponent / 2;
                result[j * n + i] = a[j * n + i] * Math.Pow(2.0, half) * Math.Pow(2.0, exponent - half);
            }

        return result;
    }

    // The number of halvings after which 2^unit size is at most the limit.
    private static int Squarings(double size, int unit, double limit)
        => size == 0.0 ? 0 : Math.Max(0, (int)Math.Ceiling(Math.Log(size / limit, 2.0) + unit));

    // The base 2 logarithm of the 1-norm of |A|^power.
    private static double LogOfPower(double[] a, int n, int power)
    {
        double log = 0.0;
        double[] sums = Filled(n, 1.0);
        for (int step = 0; step < power; step++)
        {
            var next = new double[n];
            double largest = 0.0;
            for (int j = 0; j < n; j++)
            {
                for (int i = 0; i < n; i++) next[j] += Math.Abs(a[j * n + i]) * sums[i];
                largest = Math.Max(largest, next[j]);
            }

            if (largest == 0.0) return double.NegativeInfinity;
            log += Math.Log(largest, 2.0);
            sums = Array.ConvertAll(next, v => v / largest);
        }

        return log;
    }

    private static double Norm(double[] a, int n)
    {
        double norm = 0.0;
        for (int j = 0; j < n; j++)
        {
            double sum = 0.0;
            for (int i = 0; i < n; i++) sum += Math.Abs(a[j * n + i]);
            norm = Math.Max(norm, sum);
        }

        return norm;
    }

    // 2^exponent A, in steps that are powers in the range of double.
    private static double[] Shifted(double[] a, int exponent)
    {
        var result = (double[])a.Clone();
        while (exponent != 0)
        {
            int step = Math.Max(-1000, Math.Min(1000, exponent));
            double factor = Math.Pow(2.0, step);
            for (int i = 0; i < result.Length; i++) result[i] *= factor;
            exponent -= step;
        }

        return result;
    }

    private static double[] Times(double[] a, double[] b, int n)
    {
        var result = new double[n * n];
        Multiply(n, n, n, a, 0, n, false, b, 0, n, false, result, 0, n);
        return result;
    }

    private static double[] Sum(double[] a, double x, double[] b, double y, double[]? c = null, double z = 0.0)
    {
        var result = new double[a.Length];
        for (int i = 0; i < result.Length; i++) result[i] = x * a[i] + y * b[i];
        if (c is not null) AddScaled(z, c, 0, result, 0, result.Length);
        return result;
    }

    // LU with row exchanges, in place; row i was exchanged with row pivots[i].
    private static int[] Factor(double[] a, int n)
    {
        var pivots = new int[n];
        for (int first = 0; first < n; first += BlockSize)
        {
            int next = Math.Min(n, first + BlockSize);
            for (int k = first; k < next; k++)
            {
                int column = k * n, pivot = k;
                for (int i = k + 1; i < n; i++)
                    if (Math.Abs(a[column + i]) > Math.Abs(a[column + pivot])) pivot = i;
                pivots[k] = pivot;
                Exchange(a, n, n, k, pivot);
                double diagonal = a[column + k];
                for (int i = k + 1; i < n; i++) a[column + i] /= diagonal;
                for (int j = k + 1; j < next; j++) AddScaled(-a[j * n + k], a, column + k + 1, a, j * n + k + 1, n - k - 1);
            }

            for (int j = next; j < n; j++)
                for (int k = first; k < next; k++) AddScaled(-a[j * n + k], a, k * n + k + 1, a, j * n + k + 1, next - k - 1);
            SubtractProduct(n - next, n - next, next - first, a, first * n + next, n, a, next * n + first, n, false, a, next * n + next, n);
        }

        return pivots;
    }

    // B becomes the solution X of L U X = P B.
    private static void Solve(double[] lu, int[] pivots, double[] b, int n)
    {
        for (int i = 0; i < n; i++) Exchange(b, n, n, i, pivots[i]);
        for (int first = 0; first < n; first += BlockSize)
        {
            int next = Math.Min(n, first + BlockSize);
            for (int j = 0; j < n; j++)
                for (int k = first; k < next; k++) AddScaled(-b[j * n + k], lu, k * n + k + 1, b, j * n + k + 1, next - k - 1);
            SubtractProduct(n - next, n, next - first, lu, first * n + next, n, b, first, n, false, b, next, n);
        }

        for (int next = n; next > 0;)
        {
            int first = (next - 1) / BlockSize * BlockSize;
            for (int j = 0; j < n; j++)
                for (int k = next - 1; k >= first; k--)
                {
                    b[j * n + k] /= lu[k * n + k];
                    AddScaled(-b[j * n + k], lu, k * n + first, b, j * n + first, k - first);
                }

            SubtractProduct(first, n, next - first, lu, first * n, n, b, first, n, false, b, 0, n);
            next = first;
        }
    }

    private static void Exchange(double[] a, int n, int columns, int row, int other)
    {
        if (row == other) return;
        for (int j = 0; j < columns; j++) (a[j * n + row], a[j * n + other]) = (a[j * n + other], a[j * n + row]);
    }
}
