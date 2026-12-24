using System;
using static AiDotNet.Tensors.LinearAlgebra.Decompositions.DenseKernels;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Singular value decomposition of a dense double matrix by Householder reduction to bidiagonal form and
/// divide and conquer.
/// </summary>
/// <remarks>
/// The method of LAPACK's gesdd, which NumPy and PyTorch use on the CPU (Golub and Van Loan, Matrix
/// Computations, 8.6). Every singular value is accurate relative to the largest one, so values below about
/// 1e-16 times the largest carry no correct digits; <see cref="JacobiSvd"/> keeps those of matrices whose
/// rows or columns are only badly scaled. Every step has a fixed order of operations, so the result does
/// not depend on the number of threads. Matrices are stored by column.
/// </remarks>
internal static class DivideAndConquerSvd
{
    // Columns reduced before the rest of the matrix is updated.
    private const int ReductionBlock = 32;

    // Order from which divide and conquer is faster than QR sweeps.
    private const int DivideOrder = 48;

    // Rows per column from which a QR factorization first is faster (LAPACK's crossover is 11/6).
    private const double TallRatio = 1.6;

    /// <summary>The decomposition A = U diag(S) V^T with S in descending order.</summary>
    /// <param name="a">The m x n matrix by column. Overwritten.</param>
    /// <param name="m">The number of rows.</param>
    /// <param name="n">The number of columns.</param>
    /// <param name="full">True for square U and V, false for min(m, n) columns in each.</param>
    /// <param name="divide">False to use QR sweeps at every size, as LAPACK's gesvd.</param>
    /// <returns>U and V by column, and the singular values.</returns>
    /// <exception cref="ArithmeticException">Thrown when an iteration does not converge.</exception>
    internal static (double[] U, double[] S, double[] V) Compute(double[] a, int m, int n, bool full, bool divide = true)
    {
        if (m >= n)
        {
            return ComputeTall(a, m, n, full ? m : n, divide);
        }

        var (v, s, u) = ComputeTall(JacobiSvd.Transpose(a, m, n), n, m, full ? n : m, divide);
        return (u, s, v);
    }

    /// <summary>The singular values in descending order, without forming vectors.</summary>
    internal static double[] Values(double[] a, int m, int n)
    {
        if (m < n)
        {
            a = JacobiSvd.Transpose(a, m, n);
            (m, n) = (n, m);
        }

        if (!Scale(a, out double scale))
        {
            return Filled(n, double.NaN);
        }

        if (m >= TallRatio * n)
        {
            JacobiSvd.PlainQr(a, m, n, new double[n]);
            a = UpperTriangle(a, m, n);
            m = n;
        }

        var d = new double[n];
        var e = new double[n];
        Bidiagonalize(a, m, n, d, e, new double[n], new double[n], new double[n * n]);
        BidiagonalQr.Solve(d, e, 0, n, false, null, null, n);
        Array.Sort(d);
        Array.Reverse(d);
        for (int i = 0; i < n; i++)
        {
            d[i] *= scale;
        }

        return d;
    }

    private static (double[] U, double[] S, double[] V) ComputeTall(double[] a, int m, int n, int uColumns, bool divide)
    {
        if (!Scale(a, out double scale))
        {
            return (Filled(m * uColumns, double.NaN), Filled(n, double.NaN), Filled(n * n, double.NaN));
        }

        bool triangular = m >= TallRatio * n;
        double[] reduced = a;
        int rows = m;
        var tauQr = new double[n];
        if (triangular)
        {
            JacobiSvd.PlainQr(a, m, n, tauQr);
            reduced = UpperTriangle(a, m, n);
            rows = n;
        }

        var d = new double[n];
        var e = new double[n];
        var tauLeft = new double[n];
        var tauRight = new double[n];
        var rightReflectors = new double[n * n];
        Bidiagonalize(reduced, rows, n, d, e, tauLeft, tauRight, rightReflectors);
        var (small, v) = Decompose(d, e, n, divide);

        // The vectors of the bidiagonal matrix, extended by unit vectors when U has more columns.
        int inner = triangular ? n : uColumns;
        double[] left = rows == n ? small : new double[rows * inner];
        if (rows != n)
        {
            Embed(small, n, left, rows, inner);
        }

        ApplyReflectors(reduced, rows, 0, tauLeft, n, left, rows, inner);
        ApplyReflectors(rightReflectors, n, 1, tauRight, n - 2, v, n, n);
        double[] u = left;
        if (triangular)
        {
            u = new double[m * uColumns];
            Embed(left, n, u, m, uColumns);
            ApplyReflectors(a, m, 0, tauQr, n, u, m, uColumns);
        }

        for (int i = 0; i < n; i++)
        {
            d[i] *= scale;
        }

        return (u, d, v);
    }

    /// <summary>Divides by a power of two near the largest entry; false when an entry is not finite.</summary>
    internal static bool Scale(double[] a, out double scale)
    {
        double largest = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            largest = Math.Max(largest, Math.Abs(a[i]));
        }

        scale = 1.0;
        if (double.IsNaN(largest) || double.IsInfinity(largest))
        {
            return false;
        }

        if (largest != 0.0)
        {
            int exponent = (int)Math.Floor(Math.Log(largest, 2.0));
            scale = Math.Pow(2.0, Math.Max(-1000, Math.Min(1000, exponent)));
            for (int i = 0; i < a.Length; i++)
            {
                a[i] /= scale;
            }
        }

        return true;
    }

    private static double[] UpperTriangle(double[] a, int m, int n)
    {
        var r = new double[n * n];
        for (int j = 0; j < n; j++)
        {
            Array.Copy(a, j * m, r, j * n, j + 1);
        }

        return r;
    }

    /// <summary>The n x n matrix in the top left corner of a larger one that is the identity elsewhere.</summary>
    private static void Embed(double[] small, int n, double[] target, int rows, int columns)
    {
        for (int j = 0; j < n; j++)
        {
            Array.Copy(small, j * n, target, j * rows, n);
        }

        for (int j = n; j < columns; j++)
        {
            target[j * rows + j] = 1.0;
        }
    }

    private static (double[] U, double[] V) Decompose(double[] d, double[] e, int n, bool divide)
    {
        if (divide && n >= DivideOrder)
        {
            return BidiagonalDivideAndConquer.Solve(d, e, n);
        }

        var u = new double[n * n];
        var v = new double[n * n];
        BidiagonalQr.Solve(d, e, 0, n, false, u, v, n);
        var order = new int[n];
        for (int j = 0; j < n; j++)
        {
            order[j] = j;
        }

        var values = (double[])d.Clone();
        Array.Sort(order, (x, y) => values[x] != values[y] ? values[y].CompareTo(values[x]) : x.CompareTo(y));
        var sortedU = new double[n * n];
        var sortedV = new double[n * n];
        for (int j = 0; j < n; j++)
        {
            d[j] = values[order[j]];
            Array.Copy(u, order[j] * n, sortedU, j * n, n);
            Array.Copy(v, order[j] * n, sortedV, j * n, n);
        }

        return (sortedU, sortedV);
    }

    /// <summary>
    /// Reduces an m x n matrix, m >= n, to upper bidiagonal form; e[k] is in row k, column k + 1.
    /// </summary>
    /// <remarks>
    /// As LAPACK's gebrd: the left reflectors U and right reflectors V of a block are collected with Y and X
    /// such that the updated matrix is A - U Y^T - X V^T, and the rest is updated once per block. The left
    /// reflectors replace the columns of a, and column k of right holds a right one from row k + 1 on.
    /// </remarks>
    private static void Bidiagonalize(
        double[] a, int m, int n, double[] d, double[] e, double[] tauLeft, double[] tauRight, double[] right)
    {
        var x = new double[m * ReductionBlock];
        var y = new double[n * ReductionBlock];
        var along = new double[2 * ReductionBlock];
        for (int first = 0; first < n; first += ReductionBlock)
        {
            int size = Math.Min(ReductionBlock, n - first);
            for (int i = 0; i < size; i++)
            {
                int k = first + i;
                int column = k * m + k;
                for (int p = 0; p < i; p++)
                {
                    AddTwoScaled(
                        -y[p * n + k], a, (first + p) * m + k, -right[(first + p) * n + k], x, p * m + k, a, column, m - k);
                }

                (d[k], tauLeft[k]) = MakeReflector(a, column, m - k);
                int rest = n - k - 1;
                if (rest == 0)
                {
                    continue;
                }

                // y = tau (A - U Y^T - X V^T)^T u
                int target = i * n + k + 1;
                TransposeTimesVector(a, column + m, m, m - k, rest, a, column, y, target);
                for (int p = 0; p < i; p++)
                {
                    along[2 * p] = Dot(a, (first + p) * m + k, a, column, m - k);
                    along[2 * p + 1] = Dot(x, p * m + k, a, column, m - k);
                }

                for (int p = 0; p < i; p++)
                {
                    AddTwoScaled(
                        -along[2 * p], y, p * n + k + 1, -along[2 * p + 1], right, (first + p) * n + k + 1, y, target, rest);
                }

                for (int j = 0; j < rest; j++)
                {
                    y[target + j] *= tauLeft[k];
                }

                // Row k of the updated matrix and its reflector.
                int row = k * n + k + 1;
                for (int j = 0; j < rest; j++)
                {
                    right[row + j] = a[(k + 1 + j) * m + k] - y[target + j];
                }

                for (int p = 0; p < i; p++)
                {
                    AddTwoScaled(
                        -a[(first + p) * m + k], y, p * n + k + 1, -x[p * m + k], right, (first + p) * n + k + 1, right, row, rest);
                }

                (e[k], tauRight[k]) = MakeReflector(right, row, rest);

                // x = tau (A - U Y^T - X V^T) v
                int below = m - k - 1;
                int targetX = i * m + k + 1;
                MatrixTimesVector(a, (k + 1) * m + k + 1, m, below, rest, right, row, x, targetX);
                for (int p = 0; p <= i; p++)
                {
                    double alongY = Dot(y, p * n + k + 1, right, row, rest);
                    double alongV = p == i ? 0.0 : Dot(right, (first + p) * n + k + 1, right, row, rest);
                    AddTwoScaled(
                        -alongY, a, (first + p) * m + k + 1, -alongV, x, p * m + k + 1, x, targetX, below);
                }

                for (int j = 0; j < below; j++)
                {
                    x[targetX + j] *= tauRight[k];
                }
            }

            // A - U Y^T - X V^T as one product [U X] [Y V]^T.
            int next = first + size;
            int height = m - next;
            int width = n - next;
            if (width == 0)
            {
                continue;
            }

            var tall = new double[2 * size * height];
            var wide = new double[2 * size * width];
            for (int p = 0; p < size; p++)
            {
                Array.Copy(a, (first + p) * m + next, tall, p * height, height);
                Array.Copy(x, p * m + next, tall, (size + p) * height, height);
                Array.Copy(y, p * n + next, wide, p * width, width);
                Array.Copy(right, (first + p) * n + next, wide, (size + p) * width, width);
            }

            SubtractProduct(height, width, 2 * size, tall, 0, height, wide, 0, width, true, a, next * m + next, m);
        }
    }
}
