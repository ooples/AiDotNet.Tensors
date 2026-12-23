using System;
using AiDotNet.Tensors.Helpers;
using VectorD = System.Numerics.Vector<double>;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Eigendecomposition of a dense symmetric double matrix by Householder reduction to tridiagonal form
/// and implicitly shifted QL sweeps.
/// </summary>
/// <remarks>
/// <para>
/// The method of LAPACK's syev (Golub and Van Loan, Matrix Computations, 8.3). The plane rotations of
/// the sweeps are recorded and applied in batches to panels of rows, which keeps the rows in cache and
/// lets panels run in parallel (Van Zee, van de Geijn and Quintana-Orti, "Restructuring the tridiagonal
/// and bidiagonal QR algorithms for performance", ACM TOMS 40(3), 2014). Every row sees the same
/// operations in the same order, so the result does not depend on the number of threads.
/// </para>
/// <para>
/// Matrices are stored by column. As in LAPACK, the input is scaled only when its largest absolute value is
/// outside the range in which squares neither overflow nor underflow, and then only into that range, so that
/// small eigenvalues of a block that is separate from a large one keep as many of their digits as possible.
/// </para>
/// </remarks>
internal static class HouseholderEigen
{
    private const double Epsilon = 2.220446049250313e-16;

    // The largest absolute value the algorithm works with: the square roots of LAPACK's safe minimum and its inverse.
    private const double SmallestScale = 1e-146;
    private const double LargestScale = 1e146;

    // The smallest normal number: absorbs denormal leftovers only. A block far smaller than the rest of the matrix is
    // judged by its own size, as LAPACK's steqr does by scaling each block.
    private const double Negligible = 2.2250738585072014e-308;

    // LAPACK allows 30 sweeps per value; two or three are typical.
    private const int MaxSweepsPerValue = 75;

    // Sweeps per value in which an off-diagonal entry is compared with its neighbours only.
    private const int LocalSweeps = 10;

    // Rows per panel of the accumulated rotations: a multiple of twice every vector width up to 512 bits.
    private const int PanelRows = 16;

    // Columns reduced before the rest of the matrix is updated, and the order below which one
    // column at a time is as fast.
    private const int ReductionBlock = 32;
    private const int BlockedOrder = 96;

    /// <summary>
    /// Eigenvalues in ascending order and orthonormal eigenvectors of a symmetric matrix.
    /// </summary>
    /// <param name="a">The n x n matrix by column; only its lower triangle is read. Overwritten.</param>
    /// <param name="n">The order of the matrix.</param>
    /// <returns>The eigenvalues, and the eigenvectors by column.</returns>
    /// <exception cref="ArithmeticException">Thrown when the sweeps do not converge.</exception>
    internal static (double[] Values, double[] Vectors) Eigh(double[] a, int n)
    {
        double largest = LargestLower(a, n);
        if (double.IsNaN(largest) || double.IsInfinity(largest))
        {
            return (Filled(n, double.NaN), Filled(n * n, double.NaN));
        }

        if (largest == 0.0)
        {
            return (new double[n], Identity(n));
        }

        double scale = largest > LargestScale ? largest / LargestScale : largest < SmallestScale ? largest / SmallestScale : 1.0;
        if (scale != 1.0)
        {
            Divide(a, scale);
        }

        var d = new double[n];
        var e = new double[n];
        var tau = new double[n];
        Tridiagonalize(a, n, d, e, tau);

        var z = new RotationBatch(n);
        TridiagonalQl(d, e, n, z);

        var order = AscendingOrder(d);
        var values = new double[n];
        var vectors = new double[n * n];
        for (int j = 0; j < n; j++)
        {
            values[j] = d[order[j]] * scale;
            z.CopyColumn(order[j], vectors, j * n);
        }

        // Reflector k acts on rows k+1..n-1 and is stored below the subdiagonal of column k.
        ForEach(n, (long)n * n, j =>
        {
            for (int k = n - 3; k >= 0; k--)
            {
                Reflect(a, k * n + k + 1, tau[k], vectors, j * n + k + 1, n - k - 1);
            }
        });
        return (values, vectors);
    }

    /// <summary>
    /// Reduces a symmetric matrix to tridiagonal form; e[k] couples rows k and k + 1.
    /// </summary>
    /// <remarks>
    /// As LAPACK's sytrd: the reflectors of a block of columns are collected with V and W such that the
    /// updated matrix is A - V W^T - W V^T, and the rest of the matrix is updated once per block.
    /// </remarks>
    private static void Tridiagonalize(double[] a, int n, double[] d, double[] e, double[] tau)
    {
        int k = 0;
        if (n > BlockedOrder)
        {
            // The blocked part multiplies with whole columns, so it needs both triangles.
            for (int j = 1; j < n; j++)
            {
                for (int i = 0; i < j; i++)
                {
                    a[j * n + i] = a[i * n + j];
                }
            }

            var w = new double[n * ReductionBlock];
            for (; n - k > BlockedOrder; k += ReductionBlock)
            {
                TridiagonalizeBlock(a, n, k, d, e, tau, w);
            }
        }

        TridiagonalizeRest(a, n, k, d, e, tau);
    }

    private static void TridiagonalizeBlock(double[] a, int n, int first, double[] d, double[] e, double[] tau, double[] w)
    {
        for (int i = 0; i < ReductionBlock; i++)
        {
            int k = first + i;
            for (int p = 0; p < i; p++)
            {
                AddTwoScaled(
                    -w[p * n + k], a, (first + p) * n + k,
                    -a[(first + p) * n + k], w, p * n + k,
                    a, k * n + k, n - k);
            }

            d[k] = a[k * n + k];
            int start = k + 1;
            int length = n - start;
            int v = k * n + start;
            (e[k], tau[k]) = MakeReflector(a, v, length);
            int target = i * n + start;
            if (tau[k] == 0.0)
            {
                Array.Clear(w, target, length);
                continue;
            }

            // w = tau (A - V W^T - W V^T) v, then w loses its component along v.
            ForEach(length, length, j => w[target + j] = Dot(a, (start + j) * n + start, a, v, length));
            for (int p = 0; p < i; p++)
            {
                double alongW = Dot(w, p * n + start, a, v, length);
                double alongV = Dot(a, (first + p) * n + start, a, v, length);
                AddTwoScaled(
                    -alongW, a, (first + p) * n + start, -alongV, w, p * n + start, w, target, length);
            }

            for (int j = 0; j < length; j++)
            {
                w[target + j] *= tau[k];
            }

            AddScaled(-0.5 * tau[k] * Dot(w, target, a, v, length), a, v, w, target, length);
        }

        int next = first + ReductionBlock;
        ForEach(n - next, (long)ReductionBlock * (n - next), j =>
        {
            int column = (next + j) * n + next;
            for (int p = 0; p < ReductionBlock; p++)
            {
                AddTwoScaled(
                    -w[p * n + next + j], a, (first + p) * n + next,
                    -a[(first + p) * n + next + j], w, p * n + next, a, column, n - next);
            }
        });
    }

    private static void TridiagonalizeRest(double[] a, int n, int first, double[] d, double[] e, double[] tau)
    {
        var v = new double[n];
        var w = new double[n];
        for (int k = first; k < n - 1; k++)
        {
            d[k] = a[k * n + k];
            int length = n - k - 1;
            int offset = k * n + k + 1;
            if (length == 1)
            {
                e[k] = a[offset];
                continue;
            }

            (e[k], tau[k]) = MakeReflector(a, offset, length);
            if (tau[k] == 0.0)
            {
                continue;
            }

            // w = tau A v - (tau^2 / 2) (v . A v) v, then A becomes A - v w^T - w v^T.
            Array.Copy(a, offset, v, 0, length);
            Array.Clear(w, 0, length);
            for (int j = 0; j < length; j++)
            {
                int diagonal = (k + 1 + j) * n + k + 1 + j;
                w[j] += a[diagonal] * v[j]
                    + AddScaledAndDot(v[j], a, diagonal + 1, w, j + 1, v, j + 1, length - j - 1);
            }

            double half = -0.5 * tau[k] * tau[k] * Dot(v, 0, w, 0, length);
            for (int j = 0; j < length; j++)
            {
                w[j] = tau[k] * w[j] + half * v[j];
            }

            for (int j = 0; j < length; j++)
            {
                AddTwoScaled(-w[j], v, j, -v[j], w, j, a, (k + 1 + j) * n + k + 1 + j, length - j);
            }
        }

        d[n - 1] = a[(n - 1) * n + n - 1];
    }

    /// <summary>
    /// Replaces x by the vector v of H = I - tau v v^T, v[0] = 1, with H x = (beta, 0, ..., 0).
    /// </summary>
    private static (double Beta, double Tau) MakeReflector(double[] x, int offset, int length)
    {
        double alpha = x[offset];
        double largest = 0.0;
        for (int i = 1; i < length; i++)
        {
            largest = Math.Max(largest, Math.Abs(x[offset + i]));
        }

        if (largest == 0.0)
        {
            x[offset] = 1.0;
            return (alpha, 0.0);
        }

        largest = Math.Max(largest, Math.Abs(alpha));
        double sum = 0.0;
        for (int i = 0; i < length; i++)
        {
            double ratio = x[offset + i] / largest;
            sum += ratio * ratio;
        }

        double norm = largest * Math.Sqrt(sum);
        double beta = alpha >= 0.0 ? -norm : norm;
        double head = alpha - beta;
        for (int i = 1; i < length; i++)
        {
            x[offset + i] /= head;
        }

        x[offset] = 1.0;
        return (beta, (beta - alpha) / beta);
    }

    /// <summary>Implicit QL sweeps on the tridiagonal matrix with diagonal d and off-diagonal e.</summary>
    private static void TridiagonalQl(double[] d, double[] e, int n, RotationBatch rotations)
    {
        double largest = 0.0;
        for (int i = 0; i < n; i++)
        {
            largest = Math.Max(largest, Math.Max(Math.Abs(d[i]), i < n - 1 ? Math.Abs(e[i]) : 0.0));
        }

        for (int l = 0; l < n; l++)
        {
            for (int sweep = 0; ; sweep++)
            {
                // Rounding noise of a singular matrix can keep an off-diagonal entry above the size of its
                // neighbours for ever; it is then judged by the size of the matrix, which is as accurate as
                // the reduction to this form.
                double negligible = sweep < LocalSweeps ? Negligible : Epsilon * largest;
                int m = l;
                while (m < n - 1
                    && Math.Abs(e[m]) > negligible + Epsilon * (Math.Abs(d[m]) + Math.Abs(d[m + 1])))
                {
                    m++;
                }

                if (m < n - 1)
                {
                    e[m] = 0.0;
                }

                if (m == l)
                {
                    break;
                }

                if (sweep == MaxSweepsPerValue)
                {
                    throw new ArithmeticException(
                        $"Eigh: eigenvalue {l} of {n} did not converge in {MaxSweepsPerValue} sweeps (LAPACK info > 0).");
                }

                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = Hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
                double s = 1.0;
                double c = 1.0;
                double p = 0.0;
                bool split = false;
                for (int i = m - 1; i >= l; i--)
                {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = Hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0)
                    {
                        // The bulge vanished: the matrix has split here.
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        split = true;
                        break;
                    }

                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    rotations.Add(i + 1, i, c, s);
                }

                if (!split)
                {
                    d[l] -= p;
                    e[l] = g;
                    e[m] = 0.0;
                }
            }
        }

        rotations.Flush();
    }

    private static double Hypot(double a, double b)
    {
        double x = Math.Abs(a);
        double y = Math.Abs(b);
        double large = Math.Max(x, y);
        double small = Math.Min(x, y);
        if (small == 0.0)
        {
            return large;
        }

        double ratio = small / large;
        return large * Math.Sqrt(1.0 + ratio * ratio);
    }

    /// <summary>
    /// Accumulates plane rotations into an n x n orthogonal matrix that starts as the identity.
    /// </summary>
    /// <remarks>
    /// The matrix is held in panels of <see cref="PanelRows"/> rows, each panel column by column, so
    /// one sweep over neighbouring columns reads one panel from front to back. The column shared by two
    /// consecutive rotations stays in registers.
    /// </remarks>
    private sealed class RotationBatch
    {
        private readonly double[] _panels;
        private readonly int _n;
        private readonly int[] _first;
        private readonly int[] _second;
        private readonly double[] _cosine;
        private readonly double[] _sine;
        private int _count;

        internal RotationBatch(int n)
        {
            _n = n;
            _panels = new double[PanelCount * PanelRows * n];
            for (int i = 0; i < n; i++)
            {
                _panels[Position(i, i)] = 1.0;
            }

            int capacity = Math.Max(64, 32 * n);
            _first = new int[capacity];
            _second = new int[capacity];
            _cosine = new double[capacity];
            _sine = new double[capacity];
        }

        private int PanelCount => (_n + PanelRows - 1) / PanelRows;

        private int Position(int row, int column)
            => (row / PanelRows * _n + column) * PanelRows + row % PanelRows;

        /// <summary>Columns x and y become c x + s y and c y - s x.</summary>
        internal void Add(int x, int y, double c, double s)
        {
            if (_count == _first.Length)
            {
                Flush();
            }

            _first[_count] = x * PanelRows;
            _second[_count] = y * PanelRows;
            _cosine[_count] = c;
            _sine[_count] = s;
            _count++;
        }

        /// <summary>Applies the pending rotations and copies column j into the target.</summary>
        internal void CopyColumn(int column, double[] target, int offset)
        {
            for (int i = 0; i < _n; i++)
            {
                target[offset + i] = _panels[Position(i, column)];
            }
        }

        internal void Flush()
        {
            ForEach(PanelCount, (long)_count * PanelRows * 2, ApplyToPanel);
            _count = 0;
        }

        private void ApplyToPanel(int panel)
        {
            int start = panel * PanelRows * _n;
            int k = 0;
            while (k < _count)
            {
                int end = k + 1;
                while (end < _count && _first[end] == _second[end - 1] && _second[end] != _first[end - 1])
                {
                    end++;
                }

                for (int row = 0; row < PanelRows; row += 2 * VectorD.Count)
                {
                    ApplyRun(start + row, k, end);
                }

                k = end;
            }
        }

        /// <summary>Rotations k..end-1, each of which starts at the column where the last one ended.</summary>
        private void ApplyRun(int start, int k, int end)
        {
            int width = VectorD.Count;
            var q = _panels;
            int column = start + _first[k];
            var x0 = new VectorD(q, column);
            var x1 = new VectorD(q, column + width);
            for (; k < end; k++)
            {
                var c = new VectorD(_cosine[k]);
                var s = new VectorD(_sine[k]);
                int next = start + _second[k];
                var y0 = new VectorD(q, next);
                var y1 = new VectorD(q, next + width);
                (c * x0 + s * y0).CopyTo(q, column);
                (c * x1 + s * y1).CopyTo(q, column + width);
                x0 = c * y0 - s * x0;
                x1 = c * y1 - s * x1;
                column = next;
            }

            x0.CopyTo(q, column);
            x1.CopyTo(q, column + width);
        }
    }

    /// <summary>
    /// Runs the body for 0..count-1; pieces write to separate memory, so the order does not matter.
    /// </summary>
    private static void ForEach(int count, long workPerItem, Action<int> body)
        => CpuParallelSettings.ParallelForOrSerial(0, count, count * workPerItem, body, deterministicSafe: true);

    /// <summary>x becomes x - tau (v . x) v.</summary>
    private static void Reflect(double[] v, int vOffset, double tau, double[] x, int xOffset, int length)
    {
        if (tau == 0.0)
        {
            return;
        }

        double dot = Dot(v, vOffset, x, xOffset, length);
        if (dot != 0.0)
        {
            AddScaled(-tau * dot, v, vOffset, x, xOffset, length);
        }
    }

    private static double Dot(double[] x, int xOffset, double[] y, int yOffset, int length)
    {
        int width = VectorD.Count;
        var sum = VectorD.Zero;
        var sum2 = VectorD.Zero;
        int i = 0;
        for (; i <= length - 2 * width; i += 2 * width)
        {
            sum += new VectorD(x, xOffset + i) * new VectorD(y, yOffset + i);
            sum2 += new VectorD(x, xOffset + i + width) * new VectorD(y, yOffset + i + width);
        }

        double dot = System.Numerics.Vector.Dot(sum + sum2, VectorD.One);
        for (; i < length; i++)
        {
            dot += x[xOffset + i] * y[yOffset + i];
        }

        return dot;
    }

    /// <summary>y becomes y + factor x.</summary>
    private static void AddScaled(double factor, double[] x, int xOffset, double[] y, int yOffset, int length)
    {
        int width = VectorD.Count;
        var scale = new VectorD(factor);
        int i = 0;
        for (; i <= length - width; i += width)
        {
            (new VectorD(y, yOffset + i) + scale * new VectorD(x, xOffset + i)).CopyTo(y, yOffset + i);
        }

        for (; i < length; i++)
        {
            y[yOffset + i] += factor * x[xOffset + i];
        }
    }

    /// <summary>y becomes y + factor x, and the result is x . z.</summary>
    private static double AddScaledAndDot(
        double factor, double[] x, int xOffset, double[] y, int yOffset, double[] z, int zOffset, int length)
    {
        int width = VectorD.Count;
        var scale = new VectorD(factor);
        var sum = VectorD.Zero;
        int i = 0;
        for (; i <= length - width; i += width)
        {
            var column = new VectorD(x, xOffset + i);
            (new VectorD(y, yOffset + i) + scale * column).CopyTo(y, yOffset + i);
            sum += column * new VectorD(z, zOffset + i);
        }

        double dot = System.Numerics.Vector.Dot(sum, VectorD.One);
        for (; i < length; i++)
        {
            y[yOffset + i] += factor * x[xOffset + i];
            dot += x[xOffset + i] * z[zOffset + i];
        }

        return dot;
    }

    /// <summary>y becomes y + a x + b z.</summary>
    private static void AddTwoScaled(
        double a, double[] x, int xOffset, double b, double[] z, int zOffset, double[] y, int yOffset, int length)
    {
        int width = VectorD.Count;
        var first = new VectorD(a);
        var second = new VectorD(b);
        int i = 0;
        for (; i <= length - width; i += width)
        {
            (new VectorD(y, yOffset + i) + first * new VectorD(x, xOffset + i) + second * new VectorD(z, zOffset + i))
                .CopyTo(y, yOffset + i);
        }

        for (; i < length; i++)
        {
            y[yOffset + i] += a * x[xOffset + i] + b * z[zOffset + i];
        }
    }

    private static double LargestLower(double[] a, int n)
    {
        double largest = 0.0;
        for (int j = 0; j < n; j++)
        {
            for (int i = j; i < n; i++)
            {
                largest = Math.Max(largest, Math.Abs(a[j * n + i]));
            }
        }

        return largest;
    }

    private static void Divide(double[] a, double scale)
    {
        for (int i = 0; i < a.Length; i++)
        {
            a[i] /= scale;
        }
    }

    /// <summary>Sorted positions; the index breaks ties, so equal values keep their order.</summary>
    private static int[] AscendingOrder(double[] values)
    {
        var order = new int[values.Length];
        for (int i = 0; i < order.Length; i++)
        {
            order[i] = i;
        }

        Array.Sort(order, (x, y) =>
        {
            int comparison = values[x].CompareTo(values[y]);
            return comparison != 0 ? comparison : x.CompareTo(y);
        });
        return order;
    }

    private static double[] Identity(int n)
    {
        var result = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            result[i * n + i] = 1.0;
        }

        return result;
    }

    private static double[] Filled(int length, double value)
    {
        var result = new double[length];
        for (int i = 0; i < length; i++)
        {
            result[i] = value;
        }

        return result;
    }
}
