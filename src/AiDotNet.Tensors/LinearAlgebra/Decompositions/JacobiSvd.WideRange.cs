using System;
using static AiDotNet.Tensors.LinearAlgebra.Decompositions.DenseKernels;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

// The decomposition of a matrix whose entries lie so far apart that no common scale keeps them all, such as
// diag(1e300, 1e-300). The steps are those of ComputeTall, one column at a time, on numbers that cannot overflow or
// underflow; that is much slower, and such matrices are rare.
internal static partial class JacobiSvd
{
    private const double TwoTo500 = 3.273390607896142e150;

    // Scaling the matrix cannot change the ratio in a Householder tail. Below
    // 2^-1000 use wide arithmetic to keep the division by |alpha| + norm normal,
    // including the extra factor of up to 2 * sqrt(m) in the denominator.
    private static bool NeedsWideRange(double smallest, double largest) => smallest * TwoTo500 < largest / TwoTo500;

    private static (double[] U, double[] S, double[] V) ComputeWide(double[] a, int m, int n, int uColumns)
    {
        int[] rowOrder = SortRows(ref a, m, n);
        WideNumber[] qr = Array.ConvertAll(a, WideNumber.From);

        // A P = Q R, with column pivoting.
        var tauQ = new WideNumber[n];
        var permutation = new int[n];
        for (int j = 0; j < n; j++)
        {
            permutation[j] = j;
        }

        int rank = 0;
        for (; rank < n; rank++)
        {
            int pivot = rank;
            WideNumber largest = default;
            for (int j = rank; j < n; j++)
            {
                WideNumber norm = WideDot(qr, j * m + rank, qr, j * m + rank, m - rank);
                if (norm > largest)
                {
                    largest = norm;
                    pivot = j;
                }
            }

            if (largest.IsZero)
            {
                break;
            }

            (permutation[rank], permutation[pivot]) = (permutation[pivot], permutation[rank]);
            for (int i = 0; i < m && pivot != rank; i++)
            {
                (qr[rank * m + i], qr[pivot * m + i]) = (qr[pivot * m + i], qr[rank * m + i]);
            }

            tauQ[rank] = Eliminate(qr, m, n, rank);
        }

        // R^T = Q1 L^T, so R = L Q1^T.
        var rows = new WideNumber[n * rank];
        for (int j = 0; j < n; j++)
        {
            for (int k = 0; k <= Math.Min(j, rank - 1); k++)
            {
                rows[k * n + j] = qr[j * m + k];
            }
        }

        var tauL = new WideNumber[rank];
        for (int k = 0; k < rank; k++)
        {
            tauL[k] = Eliminate(rows, n, rank, k);
        }

        // The columns of L above those of the accumulated rotations.
        int height = 2 * rank;
        var work = new WideNumber[height * rank];
        for (int j = 0; j < rank; j++)
        {
            for (int i = j; i < rank; i++)
            {
                work[j * height + i] = rows[i * n + j];
            }

            work[j * height + rank + j] = WideNumber.From(1.0);
        }

        RotateWide(work, rank);

        var norms = new WideNumber[rank];
        var order = new int[rank];
        for (int j = 0; j < rank; j++)
        {
            norms[j] = WideDot(work, j * height, work, j * height, rank).Sqrt();
            order[j] = j;
        }

        Array.Sort(order, (x, y) => norms[x] > norms[y] ? -1 : norms[y] > norms[x] ? 1 : x.CompareTo(y));
        var s = new double[n];
        var u = new WideNumber[m * uColumns];
        var v = new WideNumber[n * n];
        for (int j = 0; j < rank; j++)
        {
            int source = order[j] * height;
            s[j] = norms[order[j]].ToDouble();
            for (int i = 0; i < rank; i++)
            {
                u[j * m + i] = work[source + i] / norms[order[j]];
                v[j * n + i] = work[source + rank + i];
            }
        }

        for (int j = rank; j < uColumns; j++)
        {
            u[j * m + j] = WideNumber.From(1.0);
        }

        for (int j = rank; j < n; j++)
        {
            v[j * n + j] = WideNumber.From(1.0);
        }

        for (int k = rank - 1; k >= 0; k--)
        {
            WideReflect(qr, k * m + k, tauQ[k], u, k, m, m - k, uColumns);
            WideReflect(rows, k * n + k, tauL[k], v, k, n, n - k, n);
        }

        // Rows of U in their first order, and row permutation[i] of V is row i of the product.
        var left = new double[m * uColumns];
        for (int j = 0; j < uColumns; j++)
        {
            for (int i = 0; i < m; i++)
            {
                left[j * m + rowOrder[i]] = u[j * m + i].ToDouble();
            }
        }

        var right = new double[n * n];
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < n; i++)
            {
                right[j * n + permutation[i]] = v[j * n + i].ToDouble();
            }
        }

        return (left, s, right);
    }

    // The Householder step for column k: R in and above the diagonal, the vector below it, with a leading 1 that is implied.
    private static WideNumber Eliminate(WideNumber[] a, int m, int n, int k)
    {
        int start = k * m + k;
        WideNumber alpha = a[start];
        WideNumber below = WideDot(a, start + 1, a, start + 1, m - k - 1);
        if (below.IsZero)
        {
            return default;
        }

        WideNumber norm = (alpha * alpha + below).Sqrt();
        WideNumber beta = alpha.IsNegative ? norm : -norm;
        WideNumber head = alpha - beta;
        for (int i = 1; i < m - k; i++)
        {
            a[start + i] /= head;
        }

        WideNumber tau = (beta - alpha) / beta;
        WideReflect(a, start, tau, a, (k + 1) * m + k, m, m - k, n - k - 1);
        a[start] = beta;
        return tau;
    }

    // Applies the reflector with vector v, whose leading 1 is implied, to columns of a.
    private static void WideReflect(WideNumber[] v, int offset, WideNumber tau, WideNumber[] a, int first, int stride, int length, int columns)
    {
        for (int j = 0; j < columns && !tau.IsZero; j++)
        {
            int column = first + j * stride;
            WideNumber along = (a[column] + WideDot(v, offset + 1, a, column + 1, length - 1)) * tau;
            a[column] -= along;
            for (int i = 1; i < length; i++)
            {
                a[column + i] -= along * v[offset + i];
            }
        }
    }

    private static void RotateWide(WideNumber[] work, int n)
    {
        int height = 2 * n;
        double tolerance = Epsilon * Math.Sqrt(Math.Max(n, 4));
        for (int sweep = 0; sweep < MaxSweeps; sweep++)
        {
            bool rotated = false;
            for (int p = 0; p < n - 1; p++)
            {
                for (int q = p + 1; q < n; q++)
                {
                    int x = p * height;
                    int y = q * height;
                    WideNumber np = WideDot(work, x, work, x, n).Sqrt();
                    WideNumber nq = WideDot(work, y, work, y, n).Sqrt();
                    if (np.IsZero || nq.IsZero)
                    {
                        continue;
                    }

                    double cosine = (WideDot(work, x, work, y, n) / np / nq).ToDouble();
                    if (Math.Abs(cosine) <= tolerance)
                    {
                        continue;
                    }

                    rotated = true;
                    bool descending = np > nq;
                    WideNumber ratio = descending ? nq / np : np / nq;
                    double near = ratio.ToDouble();
                    WideNumber t = near >= 1e-8
                        ? WideNumber.From(descending ? Tangent(cosine, 1.0, near) : Tangent(cosine, near, 1.0))
                        : WideNumber.From(descending ? -cosine : cosine) * ratio;
                    double tangent = t.ToDouble();
                    WideNumber c = WideNumber.From(1.0 / Math.Sqrt(1.0 + tangent * tangent));
                    for (int i = 0; i < height; i++)
                    {
                        WideNumber a = work[x + i];
                        WideNumber b = work[y + i];
                        work[x + i] = c * (a - t * b);
                        work[y + i] = c * (b + t * a);
                    }
                }
            }

            if (!rotated)
            {
                return;
            }
        }

        throw new ArithmeticException(
            $"Svd: the Jacobi rotations did not converge in {MaxSweeps} sweeps (LAPACK info > 0).");
    }

    private static WideNumber WideDot(WideNumber[] x, int xOffset, WideNumber[] y, int yOffset, int length)
    {
        WideNumber sum = default;
        for (int i = 0; i < length; i++)
        {
            sum += x[xOffset + i] * y[yOffset + i];
        }

        return sum;
    }

    /// <summary>A number with the 53 bits of a double and an exponent of its own: mantissa * 2^exponent, 1 &lt;= |mantissa| &lt; 2, or 0.</summary>
    internal readonly struct WideNumber
    {
        private const long ExponentBits = 0x7FF0000000000000L;

        private readonly double _mantissa;
        private readonly int _exponent;

        private WideNumber(double mantissa, int exponent) => (_mantissa, _exponent) = (mantissa, exponent);

        internal bool IsZero => _mantissa == 0.0;

        internal bool IsNegative => _mantissa < 0.0;

        // The value must not be NaN or infinite.
        internal static WideNumber From(double value)
            => Math.Abs(value) < 1e-300 ? Normalized(value * TwoTo500, -500) : Normalized(value, 0);

        internal double ToDouble()
        {
            if (_exponent > 1023)
            {
                return _mantissa > 0.0 ? double.PositiveInfinity : double.NegativeInfinity;
            }

            // Below the normal numbers in two steps, because 2^exponent itself can be too small.
            return _exponent >= -1000 ? _mantissa * Math.Pow(2.0, _exponent)
                : _exponent < -1080 ? 0.0
                : _mantissa * Math.Pow(2.0, _exponent + 500) / TwoTo500;
        }

        internal WideNumber Sqrt()
        {
            int odd = _exponent & 1;
            return Normalized(Math.Sqrt(odd == 0 ? _mantissa : 2.0 * _mantissa), (_exponent - odd) / 2);
        }

        public static WideNumber operator -(WideNumber a) => new(-a._mantissa, a._exponent);

        public static WideNumber operator *(WideNumber a, WideNumber b) => Normalized(a._mantissa * b._mantissa, a._exponent + b._exponent);

        public static WideNumber operator /(WideNumber a, WideNumber b) => Normalized(a._mantissa / b._mantissa, a._exponent - b._exponent);

        public static WideNumber operator -(WideNumber a, WideNumber b) => a + -b;

        public static WideNumber operator +(WideNumber a, WideNumber b)
        {
            if (a.IsZero)
            {
                return b;
            }

            if (b.IsZero)
            {
                return a;
            }

            int apart = a._exponent - b._exponent;
            return apart > 60 ? a
                : apart < -60 ? b
                : apart >= 0 ? Normalized(a._mantissa + b._mantissa / (1L << apart), a._exponent)
                : Normalized(b._mantissa + a._mantissa / (1L << -apart), b._exponent);
        }

        public static bool operator >(WideNumber a, WideNumber b) => (a - b)._mantissa > 0.0;

        public static bool operator <(WideNumber a, WideNumber b) => b > a;

        private static WideNumber Normalized(double value, int exponent)
        {
            if (value == 0.0)
            {
                return default;
            }

            long bits = BitConverter.DoubleToInt64Bits(value);
            int own = (int)((bits & ExponentBits) >> 52) - 1023;
            return new WideNumber(BitConverter.Int64BitsToDouble((bits & ~ExponentBits) | (1023L << 52)), exponent + own);
        }
    }
}
