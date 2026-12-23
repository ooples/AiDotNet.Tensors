using System;
using AiDotNet.Tensors.Helpers;
using VectorD = System.Numerics.Vector<double>;
using static AiDotNet.Tensors.LinearAlgebra.Decompositions.DenseKernels;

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
internal static partial class JacobiSvd
{
    private const int MaxSweeps = 60;
    private const int ColumnBlock = 24;

    // Order from which an approximate set of right singular vectors pays for itself.
    private const int PreconditionedOrder = 32;

    // Rounding errors of a dependent column can shrink from step to step down to numbers with few digits, which no
    // rotation makes orthogonal; from here on they count as zero.
    private const double Vanishing = 1e-280;

    // Ratio of the last to the first pivot above which the second factorization is skipped.
    private const double DirectCondition = 1e-5;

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
        double smallest = double.MaxValue;
        for (int i = 0; i < a.Length; i++)
        {
            double size = Math.Abs(a[i]);
            largest = Math.Max(largest, size);
            if (size != 0.0)
            {
                smallest = Math.Min(smallest, size);
            }
        }

        if (double.IsNaN(largest) || double.IsInfinity(largest))
        {
            return (Filled(m * uColumns, double.NaN), Filled(n, double.NaN), Filled(n * n, double.NaN));
        }

        if (NeedsWideRange(smallest, largest))
        {
            return ComputeWide(a, m, n, uColumns);
        }

        // The largest entry becomes about 2^180: its square is far from overflow, and what falls below Vanishing
        // is smaller than any double next to an entry of 1. A power of two keeps the scaling exact.
        double scale = 1.0;
        if (largest != 0.0)
        {
            int exponent = (int)Math.Floor(Math.Log(largest, 2.0)) - 180;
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

        // Unless R is badly conditioned the rotations finish as quickly on R^T itself.
        bool direct = rank == n && Math.Abs(a[(n - 1) * m + n - 1]) > DirectCondition * Math.Abs(a[0]);
        var tauL = new double[rank];
        if (!direct)
        {
            PlainQr(rows, n, rank, tauL);
        }

        // Each column of work holds a column of L (or R^T) above the matching column of the accumulated V.
        int height = 2 * rank;
        var work = new double[height * rank];
        for (int j = 0; j < rank; j++)
        {
            for (int i = j; i < rank; i++)
            {
                work[j * height + i] = direct ? rows[j * n + i] : rows[i * n + j];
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
            double[] left = direct ? v : u;
            double[] right = direct ? u : v;
            int leftColumn = j * (direct ? n : m);
            int rightColumn = j * (direct ? m : n);
            for (int i = 0; i < rank; i++)
            {
                left[leftColumn + i] = work[source + i] / norm;
                right[rightColumn + i] = work[source + rank + i];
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

        ApplyReflectors(a, m, 0, tauQ, rank, u, m, uColumns);
        if (!direct)
        {
            ApplyReflectors(rows, n, 0, tauL, rank, v, n, n);
        }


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

    /// <summary>
    /// Householder QR with column pivoting (LAPACK's geqp3); returns the number of nonzero rows of R.
    /// </summary>
    /// <remarks>
    /// Within a block only the pivot column and pivot row are updated; f collects the products with the
    /// reflectors, so the rest of the matrix is updated once per block.
    /// </remarks>
    internal static int PivotedQr(double[] a, int m, int n, double[] tau, int[] permutation)
    {
        var norms = new double[n];
        var reference = new double[n];
        for (int j = 0; j < n; j++)
        {
            permutation[j] = j;
            norms[j] = reference[j] = Norm(a, j * m, m);
        }

        var f = new double[n * ReflectorBlock];
        var alongV = new double[ReflectorBlock];
        var diagonal = new double[ReflectorBlock];
        var stale = new bool[n];
        int first = 0;
        while (first < n)
        {
            int size = Math.Min(ReflectorBlock, n - first);
            int done = 0;
            bool anyStale = false;
            for (; done < size && !anyStale; done++)
            {
                int k = first + done;
                int pivot = k;
                for (int j = k + 1; j < n; j++)
                {
                    if (norms[j] > norms[pivot])
                    {
                        pivot = j;
                    }
                }

                if (norms[pivot] <= Vanishing)
                {
                    for (int p = 0; p < done; p++)
                    {
                        a[(first + p) * m + first + p] = diagonal[p];
                    }

                    return k;
                }

                if (pivot != k)
                {
                    for (int i = 0; i < m; i++)
                    {
                        (a[k * m + i], a[pivot * m + i]) = (a[pivot * m + i], a[k * m + i]);
                    }

                    for (int p = 0; p < done; p++)
                    {
                        (f[p * n + k], f[p * n + pivot]) = (f[p * n + pivot], f[p * n + k]);
                    }

                    (permutation[k], permutation[pivot]) = (permutation[pivot], permutation[k]);
                    norms[pivot] = norms[k];
                    reference[pivot] = reference[k];
                }

                // Bring the pivot column up to date and take its reflector.
                for (int p = 0; p < done; p++)
                {
                    AddScaled(-f[p * n + k], a, (first + p) * m + k, a, k * m + k, m - k);
                }

                double beta;
                (beta, tau[k]) = MakeReflector(a, k * m + k, m - k);

                // f_k = tau (A - V F^T)^T v for the columns that are left.
                int rest = n - k - 1;
                int target = done * n + k + 1;
                if (tau[k] == 0.0)
                {
                    Array.Clear(f, target, rest);
                }
                else
                {
                    TransposeTimesVector(a, (k + 1) * m + k, m, m - k, rest, a, k * m + k, f, target);
                    for (int p = 0; p < done; p++)
                    {
                        alongV[p] = Dot(a, (first + p) * m + k, a, k * m + k, m - k);
                    }

                    for (int p = 0; p < done; p++)
                    {
                        AddScaled(-alongV[p], f, p * n + k + 1, f, target, rest);
                    }

                    for (int j = 0; j < rest; j++)
                    {
                        f[target + j] *= tau[k];
                    }
                }

                for (int j = k + 1; j < n; j++)
                {
                    double entry = a[j * m + k];
                    for (int p = 0; p <= done; p++)
                    {
                        entry -= a[(first + p) * m + k] * f[p * n + j];
                    }

                    a[j * m + k] = entry;
                    if (norms[j] == 0.0)
                    {
                        continue;
                    }

                    // The norm of what is left of column j; recomputed after the block, which then ends,
                    // when the update would lose digits.
                    double ratio = Math.Abs(entry) / norms[j];
                    double remaining = Math.Max(0.0, (1.0 + ratio) * (1.0 - ratio));
                    double relative = norms[j] / reference[j];
                    if (remaining * relative * relative <= 1.5e-8)
                    {
                        stale[j] = true;
                        anyStale = true;
                    }
                    else
                    {
                        norms[j] *= Math.Sqrt(remaining);
                    }
                }

                // The diagonal of R replaces the leading 1 of the reflector, which is implied from here on;
                // the rows of the block are finished, so the updates below do not read it.
                diagonal[done] = beta;
            }

            int next = first + done;
            SubtractProduct(
                m - next, n - next, done, a, first * m + next, m, f, next, n, true, a, next * m + next, m);
            for (int p = 0; p < done; p++)
            {
                a[(first + p) * m + first + p] = diagonal[p];
            }

            for (int j = next; anyStale && j < n; j++)
            {
                if (stale[j])
                {
                    norms[j] = reference[j] = Norm(a, j * m + next, m - next);
                    stale[j] = false;
                }
            }

            first = next;
        }

        return n;
    }

    internal static void PlainQr(double[] a, int m, int n, double[] tau)
    {
        for (int first = 0; first < n; first += ReflectorBlock)
        {
            int end = Math.Min(n, first + ReflectorBlock);
            for (int k = first; k < end; k++)
            {
                double beta;
                (beta, tau[k]) = MakeReflector(a, k * m + k, m - k);
                for (int j = k + 1; j < end; j++)
                {
                    Reflect(a, k * m + k, tau[k], a, j * m + k, m - k);
                }

                a[k * m + k] = beta;
            }

            ApplyBlockTransposed(a, m, first, end - first, tau, a, end, n - end);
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

        var gram = new double[n * n];
        Multiply(n, n, n, lower, 0, n, true, lower, 0, n, false, gram, 0, n);
        var (_, ascending) = HouseholderEigen.Eigh(gram, n);

        var vectors = new double[n * n];
        for (int j = 0; j < n; j++)
        {
            Array.Copy(ascending, (n - 1 - j) * n, vectors, j * n, n);
        }

        var result = new double[height * n];
        Multiply(n, n, n, lower, 0, n, false, vectors, 0, n, false, result, 0, height);
        for (int j = 0; j < n; j++)
        {
            Array.Copy(vectors, j * n, result, j * height + n, n);
        }

        return result;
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
        Refinement? refinement = n >= PreconditionedOrder ? new Refinement(n) : null;
        for (int sweep = 0; sweep < MaxSweeps; sweep++)
        {
            if (refinement is not null)
            {
                Progress progress = refinement.Apply(work, tolerance);
                if (progress == Progress.Finished)
                {
                    return;
                }

                if (progress == Progress.Improved)
                {
                    continue;
                }
            }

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

    private enum Progress
    {
        /// <summary>All columns are orthogonal.</summary>
        Finished,

        /// <summary>The columns were updated and have to be tested again.</summary>
        Improved,

        /// <summary>The angles are too large for a joint update.</summary>
        NeedsRotations,
    }

    /// <summary>
    /// Tests all pairs of columns with one matrix product and, once every angle is small, applies all
    /// rotations of a sweep together.
    /// </summary>
    /// <remarks>
    /// With E the antisymmetric matrix of the rotation angles, I + E + E^2 / 2 is orthogonal up to
    /// |E|^4 / 4, which the limit on |E| puts below rounding. An entry of E is the cosine of the pair times
    /// the ratio of the smaller to the larger norm, so the update of a short column is small relative to
    /// that column and the accuracy of the small singular values is kept.
    /// </remarks>
    private sealed class Refinement
    {
        private const double LargestAngle = 1e-4;

        private readonly int _n;
        private readonly double[] _norms;
        private readonly double[] _unit;
        private readonly double[] _cosines;
        private readonly double[] _angles;
        private readonly double[] _update;

        internal Refinement(int n)
        {
            _n = n;
            _norms = new double[n];
            _unit = new double[n * n];
            _cosines = new double[n * n];
            _angles = new double[n * n];
            _update = new double[2 * n * n];
        }

        internal Progress Apply(double[] work, double tolerance)
        {
            int n = _n;
            int height = 2 * n;
            ForEach(n, 4L * n, j =>
            {
                double norm = Norm(work, j * height, n);
                _norms[j] = norm;
                if (norm == 0.0)
                {
                    Array.Clear(_unit, j * n, n);
                    return;
                }

                for (int i = 0; i < n; i++)
                {
                    _unit[j * n + i] = work[j * height + i] / norm;
                }
            });
            Multiply(n, n, n, _unit, 0, n, true, _unit, 0, n, false, _cosines, 0, n);

            // _update holds the sums of squares of the angles and of the cosines per column here.
            ForEach(n, 8L * n, j =>
            {
                double sum = 0.0;
                double cosines = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double cosine = _cosines[j * n + i];
                    double angle = 0.0;
                    if (i != j && Math.Abs(cosine) > tolerance)
                    {
                        cosines += cosine * cosine;
                        angle = i < j ? Tangent(cosine, _norms[i], _norms[j]) : -Tangent(cosine, _norms[j], _norms[i]);
                    }

                    _angles[j * n + i] = angle;
                    sum += angle * angle;
                }

                _update[2 * j] = sum;
                _update[2 * j + 1] = cosines;
            });

            double total = 0.0;
            double cosineTotal = 0.0;
            for (int j = 0; j < n; j++)
            {
                total += _update[2 * j];
                cosineTotal += _update[2 * j + 1];
            }

            if (cosineTotal == 0.0)
            {
                return Progress.Finished;
            }

            if (!(total <= LargestAngle * LargestAngle))
            {
                return Progress.NeedsRotations;
            }

            // Below 1e-8 the square is below rounding.
            if (total > 1e-16)
            {
                Multiply(n, n, n, _angles, 0, n, false, _angles, 0, n, false, _cosines, 0, n);
                ForEach(n, n, j => AddScaled(0.5, _cosines, j * n, _angles, j * n, n));
            }

            Multiply(height, n, n, work, 0, height, false, _angles, 0, n, false, _update, 0, height);
            ForEach(n, height, j => AddScaled(1.0, _update, j * height, work, j * height, height));

            // For columns of very different lengths even a large correlation can give a tiny
            // rotation angle. The relative update of the shorter column scales with the cosine,
            // so include its square in the second-order bound before skipping the next sweep.
            return cosineTotal + total <= 0.1 * tolerance ? Progress.Finished : Progress.Improved;
        }
    }

    /// <summary>
    /// The tangent of the angle that makes columns x (norm np) and y (norm nq) orthogonal when they become
    /// c x - s y and s x + c y.
    /// </summary>
    private static double Tangent(double cosine, double np, double nq)
    {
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

        return np > nq ? -t : t;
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

        double t = Tangent(cosine, np, nq);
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

    internal static double[] Transpose(double[] a, int m, int n)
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
}
