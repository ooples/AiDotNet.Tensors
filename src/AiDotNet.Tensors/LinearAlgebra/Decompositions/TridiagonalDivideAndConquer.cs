using System;
using VectorD = System.Numerics.Vector<double>;
using static AiDotNet.Tensors.LinearAlgebra.Decompositions.DenseKernels;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Eigendecomposition of a symmetric tridiagonal matrix by divide and conquer.
/// </summary>
/// <remarks>
/// The method of LAPACK's stedc (Cuppen, Numer. Math. 36, 1981; Gu and Eisenstat, "A divide-and-conquer
/// algorithm for the symmetric tridiagonal eigenproblem", SIAM J. Matrix Anal. Appl. 16(1), 1995). The
/// matrix is split into two halves plus a rank-one matrix. The values of the whole are the roots of a
/// secular equation, and its vectors follow from the vectors of the halves by one matrix product.
/// Taking the vectors from a rank-one matrix that has exactly the computed roots keeps them orthogonal
/// even for close values.
/// </remarks>
internal static class TridiagonalDivideAndConquer
{
    /// <summary>Largest part that is solved directly.</summary>
    internal const int LeafOrder = 32;

    private const int MaxRootSteps = 400;

    /// <summary>Solves one small tridiagonal matrix: ascending values into d, vectors by column.</summary>
    internal delegate void LeafSolver(double[] d, double[] e, int n, double[] vectors, int offset, int stride);

    /// <summary>
    /// Replaces d by the eigenvalues in ascending order and returns the eigenvectors by column.
    /// </summary>
    /// <param name="d">The diagonal.</param>
    /// <param name="e">The off-diagonal; e[k] couples rows k and k + 1. Overwritten.</param>
    /// <param name="n">The order of the matrix.</param>
    /// <param name="solveLeaf">The solver of the smallest parts.</param>
    internal static double[] Solve(double[] d, double[] e, int n, LeafSolver solveLeaf)
    {
        int parts = 1;
        while ((n + parts - 1) / parts > LeafOrder)
        {
            parts *= 2;
        }

        int Start(int part) => (int)((long)part * n / parts);

        // Every split subtracts |e| from the two diagonal entries next to it.
        for (int part = 1; part < parts; part++)
        {
            int row = Start(part);
            double coupling = Math.Abs(e[row - 1]);
            d[row - 1] -= coupling;
            d[row] -= coupling;
        }

        var q = new double[n * n];
        ForEach(parts, 10L * LeafOrder * LeafOrder * LeafOrder, part =>
        {
            int start = Start(part);
            int size = Start(part + 1) - start;
            var diagonal = new double[size];
            var off = new double[size];
            Array.Copy(d, start, diagonal, 0, size);
            Array.Copy(e, start, off, 0, size - 1);
            solveLeaf(diagonal, off, size, q, start * n + start, n);
            Array.Copy(diagonal, 0, d, start, size);
        });

        // Values and vectors stay where a merge puts them; rank lists the columns of each part in
        // ascending order of their values.
        var rank = new int[n];
        for (int part = 0; part < parts; part++)
        {
            for (int i = Start(part); i < Start(part + 1); i++)
            {
                rank[i] = i - Start(part);
            }
        }

        var work = new double[n * n];
        for (int width = 2; width <= parts; width *= 2)
        {
            int merges = parts / width;
            int span = width;
            void Body(int merge)
            {
                int start = Start(merge * span);
                int middle = Start(merge * span + span / 2);
                int end = Start((merge + 1) * span);
                Merge(d, rank, q, work, n, start, middle - start, end - start, e[middle - 1]);
            }

            if (merges >= 4)
            {
                ForEach(merges, (long)n * n * n / merges / merges / merges, Body);
            }
            else
            {
                // The products inside use all threads.
                for (int merge = 0; merge < merges; merge++)
                {
                    Body(merge);
                }
            }

            (q, work) = (work, q);
        }

        if (parts == 1)
        {
            return q;
        }

        var values = (double[])d.Clone();
        ForEach(n, n, j =>
        {
            d[j] = values[rank[j]];
            Array.Copy(q, rank[j] * n, work, j * n, n);
        });
        return work;
    }

    /// <summary>
    /// Joins two neighbouring parts. The vectors are read from q, which is overwritten, and written to
    /// target; both are blocks on the diagonal of n x n matrices.
    /// </summary>
    private static void Merge(
        double[] allValues, int[] rank, double[] q, double[] target, int stride, int start, int firstSize, int size, double coupling)
    {
        int origin = start * stride + start;
        var d = new double[size];
        var z = new double[size];
        Array.Copy(allValues, start, d, 0, size);
        double sign = coupling < 0.0 ? -1.0 : 1.0;
        double root = Math.Sqrt(0.5);
        for (int j = 0; j < size; j++)
        {
            z[j] = root * (j < firstSize
                ? q[origin + j * stride + firstSize - 1]
                : sign * q[origin + j * stride + firstSize]);
        }

        double rho = 2.0 * Math.Abs(coupling);

        // Merge the two ascending orders.
        var order = new int[size];
        for (int i = 0, x = 0, y = firstSize; i < size; i++)
        {
            int nextFirst = x < firstSize ? rank[start + x] : -1;
            int nextSecond = y < size ? firstSize + rank[start + y] : -1;
            bool first = nextSecond < 0 || (nextFirst >= 0 && d[nextFirst] <= d[nextSecond]);
            order[i] = first ? nextFirst : nextSecond;
            x += first ? 1 : 0;
            y += first ? 0 : 1;
        }

        double largest = 0.0;
        for (int i = 0; i < size; i++)
        {
            largest = Math.Max(largest, Math.Max(Math.Abs(d[i]), Math.Abs(z[i])));
        }

        // Deflation: a value whose vector has no weight in the coupling is final, and of two equal values
        // one can be given all the weight.
        double tolerance = 8.0 * Epsilon * largest;
        var kept = new int[size];
        var final = new int[size];
        var mixed = new bool[size];
        int count = 0;
        int finals = 0;
        int previous = -1;
        for (int i = 0; i < size; i++)
        {
            int column = order[i];
            if (rho * Math.Abs(z[column]) <= tolerance)
            {
                final[finals++] = column;
                continue;
            }

            if (previous >= 0)
            {
                double norm = Hypot(z[column], z[previous]);
                double c = z[column] / norm;
                double s = -z[previous] / norm;
                double gap = d[column] - d[previous];
                if (Math.Abs(gap * c * s) <= tolerance)
                {
                    z[column] = norm;
                    z[previous] = 0.0;
                    bool top = Reaches(previous, true) || Reaches(column, true);
                    bool bottom = Reaches(previous, false) || Reaches(column, false);
                    Rotate(q, origin + previous * stride, origin + column * stride, c, s, size);
                    mixed[previous] = mixed[column] = top && bottom;
                    double low = d[previous] * c * c + d[column] * s * s;
                    d[column] = d[previous] * s * s + d[column] * c * c;
                    d[previous] = low;
                    final[finals++] = previous;
                    previous = column;
                    continue;
                }

                kept[count++] = previous;
            }

            previous = column;
        }

        if (previous >= 0)
        {
            kept[count++] = previous;
        }

        bool Reaches(int column, bool top) => mixed[column] || column < firstSize == top;

        var values = new double[size];
        double[] small = count == 0 ? Array.Empty<double>() : SolveSecular(d, z, rho, kept, count, values);
        for (int i = 0; i < finals; i++)
        {
            values[count + i] = d[final[i]];
        }

        var position = new int[size];
        for (int i = 0; i < size; i++)
        {
            position[i] = i;
        }

        Array.Sort(position, (x, y) => values[x] != values[y] ? values[x].CompareTo(values[y]) : x.CompareTo(y));
        for (int i = 0; i < size; i++)
        {
            rank[start + i] = position[i];
            allValues[start + i] = values[i];
        }

        // New vectors = old vectors times small, followed by the vectors that did not change. An old vector
        // is zero in the other half unless a rotation mixed it, so each half is a product of its own.
        var row = new int[size];
        for (int i = 0; i < size; i++)
        {
            row[i] = -1;
        }

        bool anyMixed = false;
        for (int i = 0; i < count; i++)
        {
            row[kept[i]] = i;
            anyMixed |= mixed[kept[i]];
        }

        MultiplyHalf(0, firstSize);
        MultiplyHalf(firstSize, size - firstSize);
        for (int i = 0; i < finals; i++)
        {
            Array.Copy(q, origin + final[i] * stride, target, origin + (count + i) * stride, size);
        }

        void MultiplyHalf(int firstRow, int rows)
        {
            // Without mixed vectors the block of this half is used in place; a vector that did not change
            // gets a row of zeros.
            int from = anyMixed ? 0 : firstRow;
            int columns = anyMixed ? size : rows;
            var right = new double[columns * count];
            for (int j = 0; j < count; j++)
            {
                for (int i = 0; i < columns; i++)
                {
                    int source = row[from + i];
                    right[j * columns + i] = source < 0 ? 0.0 : small[j * count + source];
                }
            }

            Multiply(
                rows, count, columns, q, origin + from * stride + firstRow, stride, false,
                right, 0, columns, false, target, origin + firstRow, stride);
        }
    }

    /// <summary>
    /// Eigendecomposition of diag(d) + rho z z^T over the kept entries, whose d ascend strictly.
    /// </summary>
    private static double[] SolveSecular(double[] d, double[] z, double rho, int[] kept, int count, double[] values)
    {
        var pole = new double[count];
        var weight = new double[count];
        for (int i = 0; i < count; i++)
        {
            pole[i] = d[kept[i]];
            weight[i] = z[kept[i]];
        }

        // Column j holds pole[i] - value[j], formed from the nearest pole so that it is accurate.
        var difference = new double[count * count];
        ForEach(count, 40L * count, j => values[j] = FindRoot(pole, weight, rho, j, difference));

        // The weights for which the computed values are exact (Loewner's formula).
        var exact = new double[count];
        ForEach(count, 4L * count, i =>
        {
            double product = -difference[i * count + i];
            for (int j = 0; j < count; j++)
            {
                if (j != i)
                {
                    product *= difference[j * count + i] / (pole[i] - pole[j]);
                }
            }

            double magnitude = Math.Sqrt(Math.Abs(product));
            exact[i] = weight[i] < 0.0 ? -magnitude : magnitude;
        });

        ForEach(count, 4L * count, j =>
        {
            int column = j * count;
            for (int i = 0; i < count; i++)
            {
                difference[column + i] = exact[i] / difference[column + i];
            }

            double norm = Norm(difference, column, count);
            for (int i = 0; i < count; i++)
            {
                difference[column + i] /= norm;
            }
        });
        return difference;
    }

    /// <summary>
    /// Root j of 1 + rho sum weight[i]^2 / (pole[i] - x) = 0, which lies between poles j and j + 1.
    /// </summary>
    /// <remarks>
    /// Rational interpolation with the two poles around the root (Li, "Solving secular equations stably and
    /// efficiently", LAPACK Working Note 89, 1993), with bisection whenever a step leaves the bracket.
    /// </remarks>
    private static double FindRoot(double[] pole, double[] weight, double rho, int j, double[] difference)
    {
        int n = pole.Length;
        int column = j * n;
        if (n == 1)
        {
            double shift = rho * weight[0] * weight[0];
            difference[0] = -shift;
            return pole[0] + shift;
        }

        bool last = j == n - 1;
        int left = last ? n - 2 : j;
        int right = left + 1;
        double gap;
        int origin;
        double low;
        double high;
        double x;
        if (last)
        {
            double sum = 0.0;
            for (int i = 0; i < n; i++)
            {
                sum += weight[i] * weight[i];
            }

            gap = rho * sum;
            origin = j;
            low = 0.0;
            high = gap * (1.0 + 4.0 * n * Epsilon);
            x = 0.5 * gap;
        }
        else
        {
            // The sign at the midpoint tells which of the two poles is nearer.
            gap = pole[right] - pole[left];
            double half = 0.5 * gap;
            double middle = 1.0;
            double rest = 1.0;
            for (int i = 0; i < n; i++)
            {
                double term = rho * weight[i] * weight[i] / (pole[i] - pole[left] - half);
                middle += term;
                rest += i == left || i == right ? 0.0 : term;
            }

            double leftWeight = rho * weight[left] * weight[left];
            double rightWeight = rho * weight[right] * weight[right];
            if (middle >= 0.0)
            {
                origin = left;
                low = 0.0;
                high = half;
                x = RootInside(rest, rest * gap + leftWeight + rightWeight, leftWeight * gap, 0.0, low, high);
            }
            else
            {
                origin = right;
                low = -half;
                high = 0.0;
                x = RootInside(rest, -rest * gap + leftWeight + rightWeight, -rightWeight * gap, 0.0, low, high);
            }

            if (double.IsNaN(x))
            {
                x = 0.5 * (low + high);
            }
        }

        double shifted = pole[origin];
        for (int step = 0; step < MaxRootSteps; step++)
        {
            // difference = pole - x; psi and phi are the sums over the poles left and right of the split.
            var (psi, psiSlope) = SumTerms(pole, weight, shifted, x, 0, right, difference, column);
            var (phi, phiSlope) = SumTerms(pole, weight, shifted, x, right, n, difference, column + right);
            double value = 1.0 + rho * (psi + phi);
            double error = Epsilon * (1.0 + rho * (Math.Abs(psi) + Math.Abs(phi)) * 8.0 + rho * Math.Abs(x) * (psiSlope + phiSlope));
            if (Math.Abs(value) <= error)
            {
                return shifted + x;
            }

            if (value < 0.0)
            {
                low = Math.Max(low, x);
            }
            else
            {
                high = Math.Min(high, x);
            }

            double toLeft = difference[column + left];
            double toRight = difference[column + right];
            double slope = rho * (psiSlope + phiSlope);
            double next = RootInside(
                value - rho * (toLeft * psiSlope + toRight * phiSlope),
                (toLeft + toRight) * value - toLeft * toRight * slope,
                toLeft * toRight * value,
                x, low, high);
            if (double.IsNaN(next))
            {
                next = x - value / slope;
                if (!(next > low && next < high))
                {
                    next = 0.5 * (low + high);
                }
            }

            if (next == x || next == low || next == high)
            {
                return shifted + x;
            }

            x = next;
        }

        throw new ArithmeticException(
            $"Eigh: root {j} of {n} of the secular equation was not found in {MaxRootSteps} steps (LAPACK info > 0).");
    }

    /// <summary>shift plus the root of c y^2 - a y + b = 0 that puts it strictly inside the bracket, or NaN.</summary>
    private static double RootInside(double c, double a, double b, double shift, double low, double high)
    {
        double discriminant = Math.Sqrt(Math.Max(0.0, a * a - 4.0 * b * c));
        double q = 0.5 * (a >= 0.0 ? a + discriminant : a - discriminant);
        double first = shift + b / q;
        if (first > low && first < high)
        {
            return first;
        }

        double second = shift + q / c;
        return second > low && second < high ? second : double.NaN;
    }

    /// <summary>The sums of w^2 / (p - x) and w^2 / (p - x)^2 over the poles from..to-1.</summary>
    private static (double Sum, double Slope) SumTerms(
        double[] pole, double[] weight, double origin, double x, int from, int to, double[] difference, int target)
    {
        int width = VectorD.Count;
        var start = new VectorD(origin);
        var offset = new VectorD(x);
        var sum = VectorD.Zero;
        var slope = VectorD.Zero;
        int i = from;
        for (; i <= to - width; i += width)
        {
            var delta = new VectorD(pole, i) - start - offset;
            delta.CopyTo(difference, target + i - from);
            var ratio = new VectorD(weight, i) / delta;
            sum += new VectorD(weight, i) * ratio;
            slope += ratio * ratio;
        }

        double total = System.Numerics.Vector.Dot(sum, VectorD.One);
        double totalSlope = System.Numerics.Vector.Dot(slope, VectorD.One);
        for (; i < to; i++)
        {
            double delta = pole[i] - origin - x;
            difference[target + i - from] = delta;
            double ratio = weight[i] / delta;
            total += weight[i] * ratio;
            totalSlope += ratio * ratio;
        }

        return (total, totalSlope);
    }

    /// <summary>Columns x and y become c x + s y and c y - s x.</summary>
    private static void Rotate(double[] q, int x, int y, double c, double s, int length)
    {
        for (int i = 0; i < length; i++)
        {
            double p = q[x + i];
            double r = q[y + i];
            q[x + i] = c * p + s * r;
            q[y + i] = c * r - s * p;
        }
    }
}
