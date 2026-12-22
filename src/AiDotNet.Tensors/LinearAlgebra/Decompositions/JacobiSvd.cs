using System;
using AiDotNet.Tensors.Helpers;
using VectorD = System.Numerics.Vector<double>;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Singular value decomposition of a dense double matrix by preconditioned one-sided Jacobi rotations.
/// </summary>
/// <remarks>
/// <para>
/// The method of LAPACK's gejsv (Drmac and Veselic, "New fast and accurate Jacobi SVD algorithm I", SIAM
/// J. Matrix Anal. Appl. 29(4), 2008): a QR factorization with column pivoting, an LQ factorization of its
/// triangular factor, and one-sided Jacobi rotations on the resulting lower triangle. A small singular
/// value keeps its accuracy relative to itself when the columns of A are only badly scaled; a method that
/// first reduces A to bidiagonal form keeps it relative to the largest one.
/// </para>
/// <para>
/// The rotations run over pairs of column blocks in tournament order. The pairs of one round share no
/// column, so they run in parallel and the result does not depend on the number of threads.
/// Matrices are stored by column.
/// </para>
/// </remarks>
internal static class JacobiSvd
{
    private const double Epsilon = 2.220446049250313e-16;
    private const int MaxSweeps = 60;
    private const int ColumnBlock = 24;

    // Order from which an approximate set of right singular vectors pays for itself.
    private const int PreconditionedOrder = 32;

    // Outside this range the square of an entry may leave the range of double.
    private const double SafeSmall = 1e-120;
    private const double SafeLarge = 1e120;

    /// <summary>The decomposition A = U diag(S) V^T with S in descending order.</summary>
    /// <param name="a">The m x n matrix by column. Overwritten.</param>
    /// <param name="m">The number of rows.</param>
    /// <param name="n">The number of columns.</param>
    /// <param name="full">True for square U and V, false for min(m, n) columns in each.</param>
    /// <returns>U and V by column, and the singular values.</returns>
    /// <exception cref="ArithmeticException">Thrown when the rotations do not converge.</exception>
    internal static (double[] U, double[] S, double[] V) Compute(double[] a, int m, int n, bool full)
    {
        if (m >= n)
        {
            return ComputeTall(a, m, n, full ? m : n);
        }

        var (v, s, u) = ComputeTall(Transpose(a, m, n), n, m, full ? n : m);
        return (u, s, v);
    }

    private static (double[] U, double[] S, double[] V) ComputeTall(double[] a, int m, int n, int uColumns)
    {
        double largest = 0.0;
        for (int i = 0; i < a.Length; i++)
        {
            largest = Math.Max(largest, Math.Abs(a[i]));
        }

        if (double.IsNaN(largest) || double.IsInfinity(largest))
        {
            return (Filled(m * uColumns), Filled(n), Filled(n * n));
        }

        // A power of two, so scaling is exact; only used when squares could overflow or all vanish.
        double scale = 1.0;
        if (largest != 0.0 && (largest > SafeLarge || largest < SafeSmall))
        {
            int exponent = (int)Math.Floor(Math.Log(largest, 2.0));
            scale = Math.Pow(2.0, Math.Max(-1000, Math.Min(1000, exponent)));
            for (int i = 0; i < a.Length; i++)
            {
                a[i] /= scale;
            }
        }

        // With the largest rows first, the pivoted QR has a small error relative to every row (Cox and
        // Higham, "Stability of Householder QR factorization for weighted least squares", 1998).
        int[] rowOrder = SortRows(ref a, m, n);

        // A P = Q R
        var tauQ = new double[n];
        var permutation = new int[n];
        int rank = PivotedQr(a, m, n, tauQ, permutation);

        // The rows of R as columns: R^T = Q1 L^T, so R = L Q1^T.
        var rows = new double[n * rank];
        for (int j = 0; j < n; j++)
        {
            for (int k = 0; k <= Math.Min(j, rank - 1); k++)
            {
                rows[k * n + j] = a[j * m + k];
            }
        }

        var tauL = new double[rank];
        PlainQr(rows, n, rank, tauL);

        // Each column of work holds a column of L above the matching column of the accumulated V.
        int height = 2 * rank;
        var work = new double[height * rank];
        for (int j = 0; j < rank; j++)
        {
            for (int i = j; i < rank; i++)
            {
                work[j * height + i] = rows[i * n + j];
            }

            work[j * height + rank + j] = 1.0;
        }

        if (rank >= PreconditionedOrder)
        {
            work = Precondition(work, rank);
        }

        Rotate(work, rank);

        var s = new double[n];
        var order = new int[rank];
        for (int j = 0; j < rank; j++)
        {
            s[j] = Norm(work, j * height, rank);
            order[j] = j;
        }

        var norms = (double[])s.Clone();
        Array.Sort(order, (x, y) => norms[x] != norms[y] ? norms[y].CompareTo(norms[x]) : x.CompareTo(y));

        var u = new double[m * uColumns];
        var v = new double[n * n];
        for (int j = 0; j < rank; j++)
        {
            int source = order[j] * height;
            double norm = norms[order[j]];
            s[j] = norm * scale;
            for (int i = 0; i < rank; i++)
            {
                u[j * m + i] = work[source + i] / norm;
                v[j * n + i] = work[source + rank + i];
            }
        }

        for (int j = rank; j < uColumns; j++)
        {
            u[j * m + j] = 1.0;
        }

        for (int j = rank; j < n; j++)
        {
            v[j * n + j] = 1.0;
        }

        ForEach(uColumns, 2L * m * rank, j => ApplyReflectors(a, m, tauQ, rank, u, j * m));
        ForEach(n, 2L * n * rank, j => ApplyReflectors(rows, n, tauL, rank, v, j * n));

        var ordered = new double[m * uColumns];
        for (int j = 0; j < uColumns; j++)
        {
            for (int i = 0; i < m; i++)
            {
                ordered[j * m + rowOrder[i]] = u[j * m + i];
            }
        }

        // Row permutation[i] of V is row i of the product.
        var unpermuted = new double[n * n];
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < n; i++)
            {
                unpermuted[j * n + permutation[i]] = v[j * n + i];
            }
        }

        return (ordered, s, unpermuted);
    }

    private static int[] SortRows(ref double[] a, int m, int n)
    {
        var size = new double[m];
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < m; i++)
            {
                size[i] = Math.Max(size[i], Math.Abs(a[j * m + i]));
            }
        }

        var order = new int[m];
        for (int i = 0; i < m; i++)
        {
            order[i] = i;
        }

        Array.Sort(order, (x, y) => size[x] != size[y] ? size[y].CompareTo(size[x]) : x.CompareTo(y));
        var sorted = new double[a.Length];
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < m; i++)
            {
                sorted[j * m + i] = a[j * m + order[i]];
            }
        }

        a = sorted;
        return order;
    }

    /// <summary>Householder QR with column pivoting (LAPACK's geqp3); returns the number of nonzero rows of R.</summary>
    private static int PivotedQr(double[] a, int m, int n, double[] tau, int[] permutation)
    {
        var norms = new double[n];
        var reference = new double[n];
        for (int j = 0; j < n; j++)
        {
            permutation[j] = j;
            norms[j] = reference[j] = Norm(a, j * m, m);
        }

        for (int k = 0; k < n; k++)
        {
            int pivot = k;
            for (int j = k + 1; j < n; j++)
            {
                if (norms[j] > norms[pivot])
                {
                    pivot = j;
                }
            }

            if (norms[pivot] == 0.0)
            {
                return k;
            }

            if (pivot != k)
            {
                for (int i = 0; i < m; i++)
                {
                    (a[k * m + i], a[pivot * m + i]) = (a[pivot * m + i], a[k * m + i]);
                }

                (permutation[k], permutation[pivot]) = (permutation[pivot], permutation[k]);
                norms[pivot] = norms[k];
                reference[pivot] = reference[k];
            }

            double beta;
            (beta, tau[k]) = MakeReflector(a, k * m + k, m - k);
            int row = k;
            ForEach(n - k - 1, 4L * (m - k), offset =>
            {
                int j = row + 1 + offset;
                Reflect(a, row * m + row, tau[row], a, j * m + row, m - row);
                if (norms[j] == 0.0)
                {
                    return;
                }

                // The norm of what is left of column j, recomputed when the update would lose digits.
                double ratio = Math.Abs(a[j * m + row]) / norms[j];
                double rest = Math.Max(0.0, (1.0 + ratio) * (1.0 - ratio));
                double relative = norms[j] / reference[j];
                if (rest * relative * relative <= 1.5e-8)
                {
                    norms[j] = reference[j] = Norm(a, j * m + row + 1, m - row - 1);
                }
                else
                {
                    norms[j] *= Math.Sqrt(rest);
                }
            });

            // The diagonal of R replaces the leading 1 of the reflector, which ApplyReflectors implies.
            a[k * m + k] = beta;
        }

        return n;
    }

    private static void PlainQr(double[] a, int m, int n, double[] tau)
    {
        for (int k = 0; k < n; k++)
        {
            double beta;
            (beta, tau[k]) = MakeReflector(a, k * m + k, m - k);
            int row = k;
            ForEach(n - k - 1, 4L * (m - k), offset =>
                Reflect(a, row * m + row, tau[row], a, (row + 1 + offset) * m + row, m - row));
            a[k * m + k] = beta;
        }
    }

    /// <summary>One column becomes H_0 H_1 ... H_(count-1) times itself.</summary>
    private static void ApplyReflectors(double[] a, int m, double[] tau, int count, double[] x, int offset)
    {
        for (int k = count - 1; k >= 0; k--)
        {
            if (tau[k] == 0.0)
            {
                continue;
            }

            int below = m - k - 1;
            double dot = x[offset + k] + Dot(a, k * m + k + 1, x, offset + k + 1, below);
            x[offset + k] -= tau[k] * dot;
            AddScaled(-tau[k] * dot, a, k * m + k + 1, x, offset + k + 1, below);
        }
    }

    /// <summary>
    /// Multiplies L by the eigenvectors V of L^T L, which makes its columns nearly orthogonal, so that
    /// the rotations only have to finish the work.
    /// </summary>
    /// <remarks>
    /// Forming L^T L loses the small singular values, but only V is taken from it and V is orthogonal to
    /// rounding whatever its columns are. The product L V has a small error relative to each row of L, the
    /// same as the rotations themselves, so the accuracy of the small values is not affected.
    /// </remarks>
    private static double[] Precondition(double[] work, int n)
    {
        int height = 2 * n;
        var lower = new double[n * n];
        for (int j = 0; j < n; j++)
        {
            Array.Copy(work, j * height, lower, j * n, n);
        }

        var transposed = Transpose(lower, n, n);
        var gram = new double[n * n];
        Multiply(transposed, lower, n, gram, 0, n);
        var (_, ascending) = HouseholderEigen.Eigh(gram, n);

        var vectors = new double[n * n];
        for (int j = 0; j < n; j++)
        {
            Array.Copy(ascending, (n - 1 - j) * n, vectors, j * n, n);
        }

        var result = new double[height * n];
        Multiply(lower, vectors, n, result, 0, height);
        for (int j = 0; j < n; j++)
        {
            Array.Copy(vectors, j * n, result, j * height + n, n);
        }

        return result;
    }

    /// <summary>The n x n product of a and b, added to the columns of the result.</summary>
    private static void Multiply(double[] a, double[] b, int n, double[] result, int offset, int stride)
    {
        const int rowBlock = 128;
        ForEach((n + rowBlock - 1) / rowBlock, 2L * rowBlock * n * n, block =>
        {
            int row = block * rowBlock;
            int count = Math.Min(rowBlock, n - row);
            for (int j = 0; j < n; j++)
            {
                int target = offset + j * stride + row;
                int k = 0;
                for (; k <= n - 4; k += 4)
                {
                    AddFourScaled(b, j * n + k, a, k * n + row, n, result, target, count);
                }

                for (; k < n; k++)
                {
                    AddScaled(b[j * n + k], a, k * n + row, result, target, count);
                }
            }
        });
    }

    /// <summary>y becomes y plus four neighbouring columns of a times four neighbouring factors.</summary>
    private static void AddFourScaled(
        double[] factors, int factor, double[] a, int column, int stride, double[] y, int yOffset, int length)
    {
        int width = VectorD.Count;
        double f0 = factors[factor], f1 = factors[factor + 1], f2 = factors[factor + 2], f3 = factors[factor + 3];
        var v0 = new VectorD(f0);
        var v1 = new VectorD(f1);
        var v2 = new VectorD(f2);
        var v3 = new VectorD(f3);
        int i = 0;
        for (; i <= length - width; i += width)
        {
            (new VectorD(y, yOffset + i)
                + v0 * new VectorD(a, column + i)
                + v1 * new VectorD(a, column + stride + i)
                + v2 * new VectorD(a, column + 2 * stride + i)
                + v3 * new VectorD(a, column + 3 * stride + i)).CopyTo(y, yOffset + i);
        }

        for (; i < length; i++)
        {
            y[yOffset + i] += f0 * a[column + i] + f1 * a[column + stride + i]
                + f2 * a[column + 2 * stride + i] + f3 * a[column + 3 * stride + i];
        }
    }

    /// <summary>Makes the first n rows of the columns orthogonal; each column has 2 n rows.</summary>
    private static void Rotate(double[] work, int n)
    {
        int height = 2 * n;
        double tolerance = Epsilon * Math.Sqrt(Math.Max(n, 4));
        int blocks = (n + ColumnBlock - 1) / ColumnBlock;
        int players = blocks + blocks % 2;
        var norms = new double[n];
        var rotated = new bool[Math.Max(1, players)];
        for (int sweep = 0; sweep < MaxSweeps; sweep++)
        {
            ForEach(n, n, j => norms[j] = Norm(work, j * height, n));
            Array.Clear(rotated, 0, rotated.Length);

            ForEach(blocks, (long)ColumnBlock * ColumnBlock * height * 3, block =>
            {
                int start = block * ColumnBlock;
                int end = Math.Min(n, start + ColumnBlock);
                for (int p = start; p < end - 1; p++)
                {
                    for (int q = p + 1; q < end; q++)
                    {
                        rotated[block] |= RotatePair(work, n, p, q, norms, tolerance);
                    }
                }
            });

            for (int round = 0; round < players - 1; round++)
            {
                int current = round;
                ForEach(players / 2, (long)ColumnBlock * ColumnBlock * height * 6, table =>
                {
                    // Circle method: the last player stays, the others move one place per round.
                    int x = table == 0 ? players - 1 : (current + table) % (players - 1);
                    int y = (current + players - 1 - table) % (players - 1);
                    int first = Math.Min(x, y);
                    int second = Math.Max(x, y);
                    if (second >= blocks)
                    {
                        return;
                    }

                    int firstEnd = (first + 1) * ColumnBlock;
                    int secondEnd = Math.Min(n, (second + 1) * ColumnBlock);
                    for (int p = first * ColumnBlock; p < firstEnd; p++)
                    {
                        for (int q = second * ColumnBlock; q < secondEnd; q++)
                        {
                            rotated[first] |= RotatePair(work, n, p, q, norms, tolerance);
                        }
                    }
                });
            }

            if (Array.IndexOf(rotated, true) < 0)
            {
                return;
            }
        }

        throw new ArithmeticException(
            $"Svd: the Jacobi rotations did not converge in {MaxSweeps} sweeps (LAPACK info > 0).");
    }

    private static bool RotatePair(double[] work, int n, int p, int q, double[] norms, double tolerance)
    {
        int height = 2 * n;
        int x = p * height;
        int y = q * height;
        double np = norms[p];
        double nq = norms[q];
        if (np == 0.0 || nq == 0.0)
        {
            return false;
        }

        double cosine = np > SafeSmall && nq > SafeSmall
            ? Dot(work, x, work, y, n) / np / nq
            : ScaledDot(work, x, np, y, nq, n);
        if (Math.Abs(cosine) <= tolerance)
        {
            return false;
        }

        // zeta = (nq^2 - np^2) / (2 x.y) and t = sign(zeta) / (|zeta| + sqrt(1 + zeta^2)), written with the
        // ratio of the norms, which lies in (0, 1] and cannot overflow.
        double ratio = np <= nq ? np / nq : nq / np;
        double t;
        if (ratio < 1e-8)
        {
            t = cosine * ratio;
        }
        else
        {
            double zeta = (1.0 / ratio - ratio) / (2.0 * Math.Abs(cosine));
            t = 1.0 / (zeta + Math.Sqrt(1.0 + zeta * zeta));
            if (cosine < 0.0)
            {
                t = -t;
            }
        }

        if (np > nq)
        {
            t = -t;
        }

        double c = 1.0 / Math.Sqrt(1.0 + t * t);
        ApplyRotation(work, x, y, c, c * t, height);

        // |x'|^2 = |x|^2 - t x.y and |y'|^2 = |y|^2 + t x.y; recomputed when most of the norm cancels.
        double xShrink = 1.0 - t * cosine * (nq / np);
        double yShrink = 1.0 + t * cosine * (np / nq);
        norms[p] = xShrink > 0.1 ? np * Math.Sqrt(xShrink) : Norm(work, x, n);
        norms[q] = yShrink > 0.1 ? nq * Math.Sqrt(yShrink) : Norm(work, y, n);
        return true;
    }

    private static double ScaledDot(double[] a, int x, double nx, int y, double ny, int length)
    {
        double sum = 0.0;
        for (int i = 0; i < length; i++)
        {
            sum += a[x + i] / nx * (a[y + i] / ny);
        }

        return sum;
    }

    /// <summary>Columns x and y become c x - s y and s x + c y.</summary>
    private static void ApplyRotation(double[] a, int x, int y, double c, double s, int length)
    {
        int width = VectorD.Count;
        // c = 1 - s tan(angle / 2): written this way a small rotation makes a small change, and
        // rounding does not build up over many rotations.
        double tangent = s / (1.0 + c);
        var half = new VectorD(tangent);
        var sine = new VectorD(s);
        int i = 0;
        for (; i <= length - width; i += width)
        {
            var p = new VectorD(a, x + i);
            var q = new VectorD(a, y + i);
            (p - sine * (q + half * p)).CopyTo(a, x + i);
            (q + sine * (p - half * q)).CopyTo(a, y + i);
        }

        for (; i < length; i++)
        {
            double p = a[x + i];
            double q = a[y + i];
            a[x + i] = p - s * (q + tangent * p);
            a[y + i] = q + s * (p - tangent * q);
        }
    }

    /// <summary>
    /// Replaces x by the vector v of H = I - tau v v^T, v[0] = 1, with H x = (beta, 0, ..., 0).
    /// </summary>
    private static (double Beta, double Tau) MakeReflector(double[] x, int offset, int length)
    {
        double alpha = x[offset];
        double below = Norm(x, offset + 1, length - 1);
        x[offset] = 1.0;
        if (below == 0.0)
        {
            return (alpha, 0.0);
        }

        double norm = Hypot(alpha, below);
        double beta = alpha >= 0.0 ? -norm : norm;
        double head = alpha - beta;
        for (int i = 1; i < length; i++)
        {
            x[offset + i] /= head;
        }

        return (beta, (beta - alpha) / beta);
    }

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

    private static double Norm(double[] x, int offset, int length)
    {
        double sum = Dot(x, offset, x, offset, length);
        if (sum > SafeSmall && sum < SafeLarge)
        {
            return Math.Sqrt(sum);
        }

        double largest = 0.0;
        for (int i = 0; i < length; i++)
        {
            largest = Math.Max(largest, Math.Abs(x[offset + i]));
        }

        if (largest == 0.0)
        {
            return 0.0;
        }

        sum = 0.0;
        for (int i = 0; i < length; i++)
        {
            double ratio = x[offset + i] / largest;
            sum += ratio * ratio;
        }

        return largest * Math.Sqrt(sum);
    }

    private static double Hypot(double a, double b)
    {
        double large = Math.Max(Math.Abs(a), Math.Abs(b));
        double small = Math.Min(Math.Abs(a), Math.Abs(b));
        double ratio = large == 0.0 ? 0.0 : small / large;
        return large * Math.Sqrt(1.0 + ratio * ratio);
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

    /// <summary>Runs the body for 0..count-1; pieces write to separate memory.</summary>
    private static void ForEach(int count, long workPerItem, Action<int> body)
        => CpuParallelSettings.ParallelForOrSerial(0, count, count * workPerItem, body, deterministicSafe: true);

    private static double[] Transpose(double[] a, int m, int n)
    {
        var result = new double[a.Length];
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < m; i++)
            {
                result[i * n + j] = a[j * m + i];
            }
        }

        return result;
    }

    private static double[] Filled(int length)
    {
        var result = new double[length];
        for (int i = 0; i < length; i++)
        {
            result[i] = double.NaN;
        }

        return result;
    }
}
