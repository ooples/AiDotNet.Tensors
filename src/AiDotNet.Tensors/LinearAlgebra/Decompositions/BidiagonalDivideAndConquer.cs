using System;
using VectorD = System.Numerics.Vector<double>;
using static AiDotNet.Tensors.LinearAlgebra.Decompositions.DenseKernels;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Singular value decomposition of an upper bidiagonal matrix by divide and conquer.
/// </summary>
/// <remarks>
/// The method of LAPACK's bdsdc (Gu and Eisenstat, "A divide-and-conquer algorithm for the bidiagonal SVD",
/// SIAM J. Matrix Anal. Appl. 16(1), 1995). Taking out one row leaves two smaller bidiagonal matrices, the
/// first with one column more than rows. With their decompositions the whole becomes a diagonal matrix plus
/// that row; its singular values are the roots of a secular equation. Its vectors are formed for the row
/// that has exactly the computed roots, which keeps them orthogonal even for close values.
/// </remarks>
internal static class BidiagonalDivideAndConquer
{
    /// <summary>Largest part that is solved by QR sweeps.</summary>
    internal const int LeafOrder = 28;

    private const int MaxRootSteps = 400;

    /// <summary>
    /// Decomposes the n x n matrix with diagonal d and superdiagonal e, whose largest entry is about 1.
    /// </summary>
    /// <param name="d">The diagonal; replaced by the singular values in descending order.</param>
    /// <param name="e">The superdiagonal; e[k] is in row k, column k + 1. Overwritten.</param>
    /// <param name="n">The order of the matrix.</param>
    /// <returns>The left and right singular vectors by column.</returns>
    internal static (double[] U, double[] V) Solve(double[] d, double[] e, int n)
    {
        int parts = 1;
        while (n / parts > LeafOrder)
        {
            parts *= 2;
        }

        // Row Start(p) - 1 separates parts p - 1 and p.
        int Start(int part) => part == parts ? n + 1 : (int)((long)part * (n + 1) / parts);

        double largest = 0.0;
        for (int i = 0; i < n; i++)
        {
            largest = Math.Max(largest, Math.Max(Math.Abs(d[i]), i < n - 1 ? Math.Abs(e[i]) : 0.0));
        }

        var u = new double[n * n];
        var v = new double[n * n];
        if (largest == 0.0)
        {
            for (int i = 0; i < n; i++)
            {
                u[i * n + i] = 1.0;
                v[i * n + i] = 1.0;
            }

            return (u, v);
        }

        var values = (double[])d.Clone();
        var rank = new int[n];
        ForEach(parts, 20L * LeafOrder * LeafOrder * LeafOrder, part =>
        {
            int start = Start(part);
            int size = Start(part + 1) - start - 1;
            BidiagonalQr.Solve(values, e, start, size, part < parts - 1, u, v, n);
            for (int i = 0; i < size; i++)
            {
                rank[start + i] = i;
            }

            Array.Sort(rank, start, size, new ByValue(values, start));
            if (part < parts - 1)
            {
                u[(start + size) * n + start + size] = 1.0;
            }
        });

        var nextU = new double[n * n];
        var nextV = new double[n * n];
        for (int width = 2; width <= parts; width *= 2)
        {
            int merges = parts / width;
            int span = width;
            void Body(int merge)
            {
                int start = Start(merge * span);
                int row = Start(merge * span + span / 2) - 1;
                int size = Start((merge + 1) * span) - start - 1;
                new Merger(values, rank, u, v, nextU, nextV, n, start, row - start, size, merge < merges - 1, 32.0 * Epsilon * largest)
                    .Run(d[row], e[row]);
            }

            if (merges >= 4)
            {
                ForEach(merges, 2L * n * n * n / merges / merges / merges, Body);
            }
            else
            {
                // The products inside use all threads.
                for (int merge = 0; merge < merges; merge++)
                {
                    Body(merge);
                }
            }

            // The rows between the merged parts are still to come; their left vectors are unit vectors.
            for (int merge = 1; merge < merges; merge++)
            {
                int row = Start(merge * span) - 1;
                Array.Clear(nextU, row * n, n);
                nextU[row * n + row] = 1.0;
            }

            (u, nextU) = (nextU, u);
            (v, nextV) = (nextV, v);
        }

        for (int j = 0; j < n; j++)
        {
            int source = rank[n - 1 - j];
            d[j] = values[source];
            Array.Copy(u, source * n, nextU, j * n, n);
            Array.Copy(v, source * n, nextV, j * n, n);
        }

        return (nextU, nextV);
    }

    private sealed class ByValue : System.Collections.Generic.IComparer<int>
    {
        private readonly double[] _values;
        private readonly int _start;

        internal ByValue(double[] values, int start) => (_values, _start) = (values, start);

        public int Compare(int x, int y)
        {
            int comparison = _values[_start + x].CompareTo(_values[_start + y]);
            return comparison != 0 ? comparison : x.CompareTo(y);
        }
    }

    /// <summary>
    /// Joins two neighbouring parts and the row between them.
    /// </summary>
    /// <remarks>
    /// Inside the block, columns 0..first-1 of U and V belong to the first part and first+1.. to the second.
    /// Column "first" of V is the vector the first part maps to zero, and that of U the unit vector of the
    /// row between. When the block has one column more than rows, the last column of V is the vector the
    /// second part maps to zero.
    /// </remarks>
    private sealed class Merger
    {
        private readonly double[] _values;
        private readonly int[] _rank;
        private readonly double[] _u;
        private readonly double[] _v;
        private readonly double[] _targetU;
        private readonly double[] _targetV;
        private readonly int _stride;
        private readonly int _start;
        private readonly int _origin;
        private readonly int _first;
        private readonly int _size;
        private readonly int _columns;
        private readonly double _tolerance;

        // Which of the two parts a column has entries in.
        private readonly bool[] _top;
        private readonly bool[] _bottom;

        internal Merger(
            double[] values, int[] rank, double[] u, double[] v, double[] targetU, double[] targetV,
            int stride, int start, int first, int size, bool extraColumn, double tolerance)
        {
            _values = values;
            _rank = rank;
            _u = u;
            _v = v;
            _targetU = targetU;
            _targetV = targetV;
            _stride = stride;
            _start = start;
            _origin = start * stride + start;
            _first = first;
            _size = size;
            _columns = extraColumn ? size + 1 : size;
            _tolerance = tolerance;
            _top = new bool[_columns];
            _bottom = new bool[_columns];
        }

        internal void Run(double alpha, double beta)
        {
            // The row between the parts in the basis of V.
            var z = new double[_columns];
            for (int j = 0; j < _columns; j++)
            {
                bool top = j <= _first;
                _top[j] = top;
                _bottom[j] = !top;
                z[j] = top
                    ? alpha * _v[_origin + j * _stride + _first]
                    : beta * _v[_origin + j * _stride + _first + 1];
            }

            if (_columns > _size && z[_size] != 0.0)
            {
                TurnIntoRow(_size, z);
            }

            var d = new double[_size];
            Array.Copy(_values, _start, d, 0, _size);
            d[_first] = 0.0;

            var kept = new int[_size];
            var final = new int[_size];
            kept[0] = _first;
            int count = 1;
            int finals = 0;
            int previous = -1;
            for (int i = 0, x = 0, y = 0; i < _size - 1; i++)
            {
                int nextFirst = x < _first ? _rank[_start + x] : -1;
                int nextSecond = y < _size - _first - 1 ? _first + 1 + _rank[_start + _first + 1 + y] : -1;
                bool first = nextSecond < 0 || (nextFirst >= 0 && d[nextFirst] <= d[nextSecond]);
                int column = first ? nextFirst : nextSecond;
                x += first ? 1 : 0;
                y += first ? 0 : 1;

                // A value whose vector has no weight in the row is final; so is a zero, whose weight can be
                // given to the row's own column; and of two equal values one can be given all the weight.
                if (Math.Abs(z[column]) <= _tolerance)
                {
                    final[finals++] = column;
                }
                else if (d[column] <= _tolerance)
                {
                    TurnIntoRow(column, z);
                    d[column] = 0.0;
                    final[finals++] = column;
                }
                else
                {
                    if (previous >= 0 && d[column] - d[previous] <= _tolerance)
                    {
                        double norm = Hypot(z[column], z[previous]);
                        double c = z[column] / norm;
                        double s = z[previous] / norm;
                        z[column] = norm;
                        z[previous] = 0.0;
                        Rotate(_u, _origin + column * _stride, _origin + previous * _stride, c, s, _size);
                        Rotate(_v, _origin + column * _stride, _origin + previous * _stride, c, s, _columns);
                        Share(column, previous);
                        final[finals++] = previous;
                    }
                    else if (previous >= 0)
                    {
                        kept[count++] = previous;
                    }

                    previous = column;
                }
            }

            if (previous >= 0)
            {
                kept[count++] = previous;
            }

            if (Math.Abs(z[_first]) <= _tolerance)
            {
                z[_first] = z[_first] < 0.0 ? -_tolerance : _tolerance;
            }

            var values = new double[_size];
            var (left, right) = SolveSecular(d, z, kept, count, values);
            for (int i = 0; i < finals; i++)
            {
                values[count + i] = d[final[i]];
            }

            for (int i = 0; i < _size; i++)
            {
                _rank[_start + i] = i;
                _values[_start + i] = values[i];
            }

            Array.Sort(_rank, _start, _size, new ByValue(_values, _start));

            // New vectors = old vectors times the small ones, followed by the vectors that did not change. An
            // old vector is mostly zero outside its own part, so the rows of each part need its columns only.
            Combine(_u, _targetU, 0, _first, _top, kept, count, left, true);
            Combine(_u, _targetU, _first + 1, _size - _first - 1, _bottom, kept, count, left, true);
            for (int j = 0; j < count; j++)
            {
                _targetU[_origin + j * _stride + _first] = left[j * count];
            }

            Combine(_v, _targetV, 0, _first + 1, _top, kept, count, right, false);
            Combine(_v, _targetV, _first + 1, _columns - _first - 1, _bottom, kept, count, right, false);
            for (int i = 0; i < finals; i++)
            {
                Array.Copy(_u, _origin + final[i] * _stride, _targetU, _origin + (count + i) * _stride, _size);
                Array.Copy(_v, _origin + final[i] * _stride, _targetV, _origin + (count + i) * _stride, _columns);
            }

            if (_columns > _size)
            {
                Array.Copy(_v, _origin + _size * _stride, _targetV, _origin + _size * _stride, _columns);
            }
        }

        /// <summary>Moves the weight of a column whose value is zero to the column of the row.</summary>
        private void TurnIntoRow(int column, double[] z)
        {
            double norm = Hypot(z[_first], z[column]);
            Rotate(
                _v, _origin + _first * _stride, _origin + column * _stride, z[_first] / norm, z[column] / norm, _columns);
            z[_first] = norm;
            z[column] = 0.0;
            Share(_first, column);
        }

        private void Share(int x, int y)
        {
            _top[x] = _top[y] = _top[x] || _top[y];
            _bottom[x] = _bottom[y] = _bottom[x] || _bottom[y];
        }

        private void Combine(
            double[] source, double[] target, int firstRow, int rows, bool[] present, int[] kept, int count, double[] small, bool skipRow)
        {
            int used = 0;
            var from = new int[count];
            for (int i = skipRow ? 1 : 0; i < count; i++)
            {
                if (present[kept[i]])
                {
                    from[used++] = i;
                }
            }

            var left = new double[rows * used];
            var right = new double[used * count];
            for (int i = 0; i < used; i++)
            {
                Array.Copy(source, _origin + kept[from[i]] * _stride + firstRow, left, i * rows, rows);
            }

            for (int j = 0; j < count; j++)
            {
                for (int i = 0; i < used; i++)
                {
                    right[j * used + i] = small[j * count + from[i]];
                }
            }

            Multiply(rows, count, used, left, 0, rows, false, right, 0, used, false, target, _origin + firstRow, _stride);
        }
    }

    /// <summary>
    /// Decomposes the matrix with diagonal d and the row z in the place of the first, whose d is 0. The
    /// other kept d ascend strictly.
    /// </summary>
    private static (double[] Left, double[] Right) SolveSecular(double[] d, double[] z, int[] kept, int count, double[] values)
    {
        var pole = new double[count];
        var weight = new double[count];
        for (int i = 0; i < count; i++)
        {
            pole[i] = d[kept[i]];
            weight[i] = z[kept[i]];
        }

        // Column j holds pole[i]^2 - value[j]^2, formed from the nearest pole so that it is accurate.
        var right = new double[count * count];
        ForEach(count, 50L * count, j => values[j] = FindRoot(pole, weight, j, right));

        // The row for which the computed values are exact (Loewner's formula).
        var exact = new double[count];
        ForEach(count, 5L * count, i =>
        {
            double product = -right[i * count + i];
            for (int j = 0; j < count; j++)
            {
                if (j != i)
                {
                    product *= right[j * count + i] / ((pole[i] - pole[j]) * (pole[i] + pole[j]));
                }
            }

            double magnitude = Math.Sqrt(Math.Abs(product));
            exact[i] = weight[i] < 0.0 ? -magnitude : magnitude;
        });

        var left = new double[count * count];
        ForEach(count, 8L * count, j =>
        {
            int column = j * count;
            for (int i = 0; i < count; i++)
            {
                double entry = exact[i] / right[column + i];
                right[column + i] = entry;
                left[column + i] = pole[i] * entry;
            }

            left[column] = -1.0;
            Normalize(left, column, count);
            Normalize(right, column, count);
        });
        return (left, right);
    }

    private static void Normalize(double[] x, int offset, int length)
    {
        double norm = Norm(x, offset, length);
        for (int i = 0; i < length; i++)
        {
            x[offset + i] /= norm;
        }
    }

    /// <summary>
    /// Root j of 1 + sum weight[i]^2 / (pole[i]^2 - x^2) = 0, which lies between poles j and j + 1.
    /// </summary>
    /// <remarks>
    /// The iteration of the symmetric eigenproblem in the variable x^2, but the root is kept as its distance
    /// from the nearest pole, so squares are never subtracted from each other.
    /// </remarks>
    private static double FindRoot(double[] pole, double[] weight, int j, double[] difference)
    {
        int n = pole.Length;
        int column = j * n;
        if (n == 1)
        {
            difference[0] = -weight[0] * weight[0];
            return Math.Abs(weight[0]);
        }

        bool last = j == n - 1;
        int left = last ? n - 2 : j;
        int right = left + 1;
        int origin;
        double low;
        double high;
        double x;
        if (last)
        {
            double sum = Dot(weight, 0, weight, 0, n);
            origin = j;
            low = 0.0;
            high = sum / (pole[j] + Math.Sqrt(pole[j] * pole[j] + sum)) * (1.0 + 4.0 * n * Epsilon);
            x = 0.5 * high;
        }
        else
        {
            // The sign at the midpoint tells which of the two poles is nearer.
            double half = 0.5 * (pole[right] - pole[left]);
            double gap = (pole[right] - pole[left]) * (pole[right] + pole[left]);
            double middle = 1.0;
            double rest = 1.0;
            for (int i = 0; i < n; i++)
            {
                double term = weight[i] * weight[i] / ((pole[i] - pole[left] - half) * (pole[i] + pole[left] + half));
                middle += term;
                rest += i == left || i == right ? 0.0 : term;
            }

            double leftWeight = weight[left] * weight[left];
            double rightWeight = weight[right] * weight[right];
            double square;
            if (middle >= 0.0)
            {
                origin = left;
                low = 0.0;
                high = half;
                square = TridiagonalDivideAndConquer.RootInside(
                    rest, rest * gap + leftWeight + rightWeight, leftWeight * gap, 0.0, 0.0, half * (2.0 * pole[left] + half));
            }
            else
            {
                origin = right;
                low = -half;
                high = 0.0;
                square = TridiagonalDivideAndConquer.RootInside(
                    rest, -rest * gap + leftWeight + rightWeight, -rightWeight * gap, 0.0, -half * (2.0 * pole[right] - half), 0.0);
            }

            x = Step(pole[origin], square);
            if (!(x > low && x < high))
            {
                x = 0.5 * (low + high);
            }
        }

        double shifted = pole[origin];
        for (int step = 0; step < MaxRootSteps; step++)
        {
            // difference = pole^2 - root^2; psi and phi are the sums over the poles left and right of the split.
            double root = shifted + x;
            var (psi, psiSlope) = SumTerms(pole, weight, shifted, x, 0, right, difference, column);
            var (phi, phiSlope) = SumTerms(pole, weight, shifted, x, right, n, difference, column + right);
            double value = 1.0 + psi + phi;
            double slope = psiSlope + phiSlope;
            double error = Epsilon * (1.0 + (Math.Abs(psi) + Math.Abs(phi)) * 8.0 + 2.0 * root * Math.Abs(x) * slope);
            if (Math.Abs(value) <= error)
            {
                return root;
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
            double square = TridiagonalDivideAndConquer.RootInside(
                value - (toLeft * psiSlope + toRight * phiSlope),
                (toLeft + toRight) * value - toLeft * toRight * slope,
                toLeft * toRight * value,
                0.0, (low - x) * (low + shifted + root), (high - x) * (high + shifted + root));
            double next = x + Step(root, double.IsNaN(square) ? -value / slope : square);
            if (!(next > low && next < high))
            {
                next = 0.5 * (low + high);
            }

            if (next == x || next == low || next == high)
            {
                return root;
            }

            x = next;
        }

        throw new ArithmeticException(
            $"SVD: root {j} of {n} of the secular equation was not found in {MaxRootSteps} steps (LAPACK info > 0).");
    }

    /// <summary>sqrt(root^2 + change) - root without cancellation; NaN when there is no such root.</summary>
    private static double Step(double root, double change) => change / (root + Math.Sqrt(root * root + change));

    /// <summary>The sums of w^2 / (p^2 - r^2) and w^2 / (p^2 - r^2)^2 over the poles from..to-1, r = origin + x.</summary>
    private static (double Sum, double Slope) SumTerms(
        double[] pole, double[] weight, double origin, double x, int from, int to, double[] difference, int target)
    {
        int width = VectorD.Count;
        var start = new VectorD(origin);
        var offset = new VectorD(x);
        var root = new VectorD(origin + x);
        var sum = VectorD.Zero;
        var slope = VectorD.Zero;
        int i = from;
        for (; i <= to - width; i += width)
        {
            var p = new VectorD(pole, i);
            var delta = (p - start - offset) * (p + root);
            delta.CopyTo(difference, target + i - from);
            var w = new VectorD(weight, i);
            var ratio = w / delta;
            sum += w * ratio;
            slope += ratio * ratio;
        }

        double total = System.Numerics.Vector.Dot(sum, VectorD.One);
        double totalSlope = System.Numerics.Vector.Dot(slope, VectorD.One);
        for (; i < to; i++)
        {
            double delta = (pole[i] - origin - x) * (pole[i] + (origin + x));
            difference[target + i - from] = delta;
            double ratio = weight[i] / delta;
            total += weight[i] * ratio;
            totalSlope += ratio * ratio;
        }

        return (total, totalSlope);
    }
}
