using System;
using AiDotNet.Tensors.Helpers;
using VectorD = System.Numerics.Vector<double>;
using static AiDotNet.Tensors.LinearAlgebra.Decompositions.DenseKernels;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Eigendecomposition of a dense symmetric double matrix by Householder reduction to tridiagonal form
/// and divide and conquer.
/// </summary>
/// <remarks>
/// <para>
/// The method of LAPACK's syevd (Golub and Van Loan, Matrix Computations, 8.3 and 8.5). Small matrices and
/// the smallest parts of large ones are solved by implicitly shifted QL sweeps. Every step has a fixed
/// order of operations, so the result does not depend on the number of threads.
/// </para>
/// <para>
/// Matrices are stored by column. Scale only when needed to keep squares in range, so that a
/// much smaller, independent block retains its eigenvalues.
/// </para>
/// </remarks>
internal static class HouseholderEigen
{
    // The largest absolute value the algorithm works with: the square roots of LAPACK's safe minimum and its inverse.
    private const double SmallestScale = 1e-146;
    private const double LargestScale = 1e146;

    // LAPACK allows 30 sweeps per value; two or three are typical.
    private const int MaxSweepsPerValue = 75;

    // Sweeps per value in which an off-diagonal entry is compared with its neighbours only.
    private const int LocalSweeps = 10;

    // Order from which divide and conquer is faster than QL sweeps.
    private const int DivideOrder = 48;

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
        // A tridiagonal matrix needs no Householder updates. Leave room for the
        // QL shifts, but avoid erasing a tiny block before QL can split it off.
        if (scale > 1 && largest <= double.MaxValue / 8 && !CanNormalize(a, scale) && IsTridiagonal(a, n))
            scale = 1;
        if (scale != 1.0)
        {
            Divide(a, scale);
        }

        var d = new double[n];
        var e = new double[n];
        var tau = new double[n];
        Tridiagonalize(a, n, d, e, tau);

        double[] vectors;
        // The secular solver compares the diagonal to unit-vector components during
        // deflation, so its tridiagonal input must be normalized. Even a nonzero
        // coupling can separate blocks that QL must solve at their own scales.
        double normalizer = largest / scale;
        if (n >= DivideOrder && !HasLocalSplit(d, e)
            && CanNormalize(d, normalizer) && CanNormalize(e, normalizer))
        {
            Divide(d, normalizer);
            Divide(e, normalizer);
            scale = largest;
            vectors = TridiagonalDivideAndConquer.Solve(d, e, n, SolveByQl);
        }
        else
        {
            vectors = new double[n * n];
            SolveByQl(d, e, n, vectors, 0, n);
        }

        for (int j = 0; j < n; j++)
        {
            d[j] *= scale;
        }

        // Reflector k acts on rows k+1..n-1 and is stored below the subdiagonal of column k.
        ApplyReflectors(a, n, 1, tau, n - 2, vectors, n, n);
        return (d, vectors);
    }

    private static double LocalTolerance(double[] d, int i)
        => Epsilon * (Math.Abs(d[i]) + Math.Abs(d[i + 1]));

    private static bool HasLocalSplit(double[] d, double[] e)
    {
        for (int i = 0; i < d.Length - 1; i++)
            if (Math.Abs(e[i]) <= LocalTolerance(d, i)) return true;
        return false;
    }

    private static bool IsTridiagonal(double[] a, int n)
    {
        for (int j = 0; j < n - 2; j++)
            for (int i = j + 2; i < n; i++)
                if (a[j * n + i] != 0) return false;
        return true;
    }

    // Use QL if normalization would erase entries or lose precision in the subnormal range.
    private static bool CanNormalize(double[] entries, double normalizer)
    {
        const double minNormal = 2.2250738585072014e-308;
        if (normalizer <= 1.0) return true;
        foreach (double entry in entries)
            if (entry != 0 && Math.Abs(entry) < normalizer * minNormal) return false;
        return true;
    }

    /// <summary>
    /// Replaces d by the ascending eigenvalues of a tridiagonal matrix and writes the eigenvectors by column.
    /// </summary>
    private static void SolveByQl(double[] d, double[] e, int n, double[] vectors, int offset, int stride)
    {
        var z = new RotationBatch(n);
        TridiagonalQl(d, e, n, z);
        var order = AscendingOrder(d);
        var values = (double[])d.Clone();
        for (int j = 0; j < n; j++)
        {
            d[j] = values[order[j]];
            z.CopyColumn(order[j], vectors, offset + j * stride);
        }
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
            var w = new double[n * ReductionBlock];
            var left = new double[2 * n * ReductionBlock];
            var right = new double[2 * n * ReductionBlock];
            var partial = new double[n * SymmetricParts];
            for (; n - k > BlockedOrder; k += ReductionBlock)
            {
                TridiagonalizeBlock(a, n, k, d, e, tau, w, left, right, partial);
            }
        }

        TridiagonalizeRest(a, n, k, d, e, tau);
    }

    private static void TridiagonalizeBlock(double[] a, int n, int first, double[] d, double[] e, double[] tau, double[] w,
        double[] left, double[] right, double[] partial)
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
            SymmetricTimesVector(a, start * n + start, n, length, a, v, w, target, partial);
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

        // A - V W^T - W V^T as one product [V W] [W V]^T.
        int next = first + ReductionBlock;
        int rest = n - next;
        for (int p = 0; p < ReductionBlock; p++)
        {
            Array.Copy(a, (first + p) * n + next, left, p * rest, rest);
            Array.Copy(w, p * n + next, left, (ReductionBlock + p) * rest, rest);
            Array.Copy(w, p * n + next, right, p * rest, rest);
            Array.Copy(a, (first + p) * n + next, right, (ReductionBlock + p) * rest, rest);
        }

        SubtractSymmetricProduct(rest, 2 * ReductionBlock, left, rest, right, rest, a, next * n + next, n);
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
                // An independent block can be far smaller than the matrix scale. Use only its
                // neighbours for the initial split test, even near the underflow limit.
                double negligible = sweep < LocalSweeps ? 0.0 : Epsilon * largest;
                int m = l;
                while (m < n - 1
                    && Math.Abs(e[m]) > negligible + LocalTolerance(d, m))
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

                    if (r < 2.2250738585072014e-308)
                    {
                        // A subnormal radius lacks the precision to normalize a rotation.
                        // Keep the original radius in e, and form its direction at a safe scale.
                        f *= 1e300;
                        g *= 1e300;
                        r = Hypot(f, g);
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
}
