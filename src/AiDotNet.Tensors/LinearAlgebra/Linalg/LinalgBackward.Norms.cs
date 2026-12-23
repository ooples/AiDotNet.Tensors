using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;

namespace AiDotNet.Tensors.LinearAlgebra;

// Gradients of the norms, the condition number and the pseudoinverse, as in PyTorch. Where a norm has a kink, because
// entries, sums or singular values tie for the largest or smallest, the gradient is shared evenly between them.
internal static partial class LinalgBackward
{
    /// <summary>Gradient of the p-norm of the entries over the given dimensions, or over all of them.</summary>
    internal static BackwardFunction<T> EntryNormBackward<T>(double p, int[]? dim) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (p == 2.0) return RootOfSquaresBackward<T>(dim);
        return (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            var a = inputs[0];
            var values = ReadOnlyKernelArray.Of(a.ReadFlattened());
            var gradA = new Tensor<T>((int[])a._shape.Clone());
            using (var lease = gradA.LeaseArray())
            {
                T[] target = lease.Array;
                double[] incoming = ToDoubles(gradOutput), norms = ToDoubles(output);
                if (double.IsInfinity(p))
                {
                    // Each norm is the size of one of the entries, so equality finds the ties.
                    var ties = new int[norms.Length];
                    ForEachEntry(a._shape, dim, (i, norm) => ties[norm] += Math.Abs(ToD(values[i])) == norms[norm] ? 1 : 0);
                    ForEachEntry(a._shape, dim, (i, norm) =>
                    {
                        double value = ToD(values[i]);
                        if (Math.Abs(value) == norms[norm]) target[i] = FromD<T>(incoming[norm] * Slope(value) / ties[norm]);
                        else if (double.IsNaN(norms[norm])) target[i] = FromD<T>(double.NaN);
                    });
                }
                else if (p != 0.0) // The count of nonzero entries is constant wherever it has a derivative.
                {
                    ForEachEntry(a._shape, dim, (i, norm) =>
                    {
                        double value = ToD(values[i]);
                        if (value != 0.0 && norms[norm] != 0.0)
                            target[i] = FromD<T>(incoming[norm] * Slope(value) * Math.Pow(Math.Abs(value) / norms[norm], p - 1.0));
                    });
                }
            }

            Accumulate(grads, a, gradA);
        };
    }

    /// <summary>Gradient of a matrix norm: 1, -1, 2, -2, the infinities or "nuc", over two dimensions.</summary>
    internal static BackwardFunction<T> MatrixNormBackward<T>(object ord, int[] dim, KeptFactors<T>? kept)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int[] shape = inputs[0]._shape;
            int rank = shape.Length, rows = dim[0] < 0 ? dim[0] + rank : dim[0], columns = dim[1] < 0 ? dim[1] + rank : dim[1];
            int m = shape[rows], n = shape[columns], down = Step(shape, rows), along = Step(shape, columns);
            double[] a = ToDoubles(inputs[0]), incoming = ToDoubles(gradOutput), result = new double[a.Length];
            int[] starts = Starts(shape, rows, columns);
            var block = new double[m * n];
            for (int b = 0; b < starts.Length && block.Length > 0; b++)
            {
                if (incoming[b] == 0.0) continue;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++) block[i * n + j] = a[starts[b] + i * down + j * along];
                double[] slope = Order(ord) is var order && Spectral(order)
                    ? NormFromValues(Kept(kept, b), block, m, n, order, Rounding<T>())
                    : NormFromSums(block, m, n, (double)order);
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n; j++) result[starts[b] + i * down + j * along] = incoming[b] * slope[i * n + j];
            }

            Accumulate(grads, inputs[0], ToTensor<T>(result, shape));
        };

    /// <summary>Gradient of the condition number.</summary>
    internal static BackwardFunction<T> CondBackward<T>(object ord, KeptFactors<T>? kept) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int rank = inputs[0].Rank, m = inputs[0].Shape[rank - 2], n = inputs[0].Shape[rank - 1];
            double[] a = ToDoubles(inputs[0]), incoming = ToDoubles(gradOutput), values = ToDoubles(output);
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], incoming, (b, target) =>
            {
                if (double.IsNaN(values[b]) || double.IsInfinity(values[b]))
                    throw new InvalidOperationException(
                        $"The gradient of Linalg.Cond does not exist for matrix {b} of the batch: the matrix is singular, so its condition " +
                        "number is infinite.");
                var block = new double[m * n];
                Array.Copy(a, b * m * n, block, 0, block.Length);
                object order = Order(ord);
                double[] slope = Spectral(order)
                    ? CondFromValues(Kept(kept, b), m, n, order)
                    : CondFromInverse(block, n, (double)order);
                for (int i = 0; i < slope.Length; i++) target[i] = incoming[b] * slope[i];
            }));
        };

    /// <summary>
    /// Gradient of the pseudoinverse P (Golub and Pereyra 1973):
    /// gradA = -Pᵀ G Pᵀ + (I - A P) Gᵀ P Pᵀ + Pᵀ P Gᵀ (I - P A).
    /// </summary>
    internal static BackwardFunction<T> PinvBackward<T>(double? rcond, KeptFactors<T>? kept) where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            int rank = inputs[0].Rank, m = inputs[0].Shape[rank - 2], n = inputs[0].Shape[rank - 1], k = Math.Min(m, n);
            double[] a = ToDoubles(inputs[0]), pinv = ToDoubles(output), incoming = ToDoubles(gradOutput);
            double cutoff = rcond ?? Math.Max(m, n) * Rounding<T>();
            Accumulate(grads, inputs[0], ForEachMatrix(inputs[0], incoming, (b, target) =>
            {
                double[] s = Kept(kept, b).S;
                if (s[k - 1] <= cutoff * s[0])
                    throw new InvalidOperationException(
                        $"The gradient of Linalg.Pinv does not exist for matrix {b} of the batch: its rank is less than {k}, and the " +
                        "pseudoinverse jumps when the rank changes. Remove dependent rows or columns, or regularize the matrix.");
                var x = a.AsSpan(b * m * n, m * n);
                var p = pinv.AsSpan(b * m * n, m * n);
                var g = incoming.AsSpan(b * m * n, m * n);
                double[] gp = new double[n * n], pg = new double[m * m];
                Product(g, m, false, p, m, true, gp, n, n, m);
                Product(p, m, true, g, m, false, pg, m, m, n);
                Product(p, m, true, gp, n, false, target, m, n, n);
                for (int i = 0; i < target.Length; i++) target[i] = -target[i];
                var term = new double[m * n];
                if (m > n)
                {
                    // (Gᵀ - A (P Gᵀ)) P Pᵀ, with P Gᵀ the transpose of G Pᵀ.
                    var rest = new double[m * n];
                    var square = new double[n * n];
                    Product(x, n, false, gp, n, true, rest, m, n, n);
                    for (int i = 0; i < m; i++)
                        for (int j = 0; j < n; j++) rest[i * n + j] = g[j * m + i] - rest[i * n + j];
                    Product(p, m, false, p, m, true, square, n, n, m);
                    Product(rest, n, false, square, n, false, term, m, n, n);
                }
                else if (n > m)
                {
                    // Pᵀ P (Gᵀ - (Gᵀ P) A), with Gᵀ P the transpose of Pᵀ G.
                    var rest = new double[m * n];
                    var square = new double[m * m];
                    Product(pg, m, true, x, n, false, rest, m, n, m);
                    for (int i = 0; i < m; i++)
                        for (int j = 0; j < n; j++) rest[i * n + j] = g[j * m + i] - rest[i * n + j];
                    Product(p, m, true, p, m, false, square, m, m, n);
                    Product(square, m, false, rest, n, false, term, m, n, m);
                }

                for (int i = 0; i < target.Length; i++) target[i] += term[i];
            }));
        };

    // The orders that need singular values.
    private static bool Spectral(object order) => order is string or 2.0 or -2.0;

    private static (double[] U, double[] S, double[] Vh) Kept<T>(KeptFactors<T>? kept, int block)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => (kept ?? throw new InvalidOperationException("The singular vectors were not kept, because no tape recorded the call."))[block];

    // The slopes are for "nuc", 2 and -2.
    private static double[] NormFromValues(
        (double[] U, double[] S, double[] Vh) factors, double[] a, int m, int n, object ord, double rounding)
    {
        double[] s = factors.S;
        if (ord is not string) return FromFactors(factors.U, Share(s, ord is 2.0), factors.Vh, m, n);
        double tolerance = EqualWithin * rounding * s[0];
        if (s[0] != 0.0 && s[s.Length - 1] <= tolerance && IsBadlyScaledOnly(a, m, n, rounding))
        {
            // No value is zero, and Jacobi rotations find the vectors of the small ones as well.
            var (u, _, vh) = SvdWrapper.Full(new Tensor<double>((double[])a.Clone(), new[] { m, n }), false, SvdMethod.Jacobi);
            return FromFactors(ToDoubles(u), s.Select(_ => 1.0).ToArray(), ToDoubles(vh), m, n);
        }

        // Of the possible slopes of a singular value of zero, the one that does not depend on its vectors.
        return FromFactors(factors.U, s.Select(v => v > tolerance ? 1.0 : 0.0).ToArray(), factors.Vh, m, n);
    }

    // Whether the matrix has full rank beyond rounding once its rows and columns are scaled to a common size: then its small
    // singular values come from small rows or columns, not from rounding.
    private static bool IsBadlyScaledOnly(double[] a, int m, int n, double rounding)
    {
        var scaled = (double[])a.Clone();
        for (int i = 0; i < m; i++) Scale(i * n, 1, n);
        for (int j = 0; j < n; j++) Scale(j, n, m);
        double[] s = ToDoubles(SvdWrapper.Full(new Tensor<double>(scaled, new[] { m, n }), false).S);
        return s[s.Length - 1] > EqualWithin * rounding * s[0];

        void Scale(int start, int step, int count)
        {
            double largest = 0.0;
            for (int i = 0; i < count; i++) largest = Math.Max(largest, Math.Abs(scaled[start + i * step]));
            for (int i = 0; i < count && largest != 0.0; i++) scaled[start + i * step] /= largest;
        }
    }

    private static double[] NormFromSums(double[] a, int m, int n, double p)
    {
        bool byColumn = Math.Abs(p) == 1.0;
        var sums = new double[byColumn ? n : m];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) sums[byColumn ? j : i] += Math.Abs(a[i * n + j]);
        double[] shares = Share(sums, p > 0.0);
        var result = new double[m * n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) result[i * n + j] = shares[byColumn ? j : i] * Slope(a[i * n + j]);
        return result;
    }

    private static double[] CondFromValues((double[] U, double[] S, double[] Vh) factors, int m, int n, object ord)
    {
        var (u, s, vh) = factors;
        double largest = s[0], smallest = s[s.Length - 1];
        double[] slopes;
        if (ord is string name)
        {
            // The product of the norms of the singular values and of their inverses.
            double sum = name == "fro" ? Math.Sqrt(s.Sum(v => v * v)) : s.Sum();
            double inverse = name == "fro" ? Math.Sqrt(s.Sum(v => 1.0 / (v * v))) : s.Sum(v => 1.0 / v);
            slopes = s.Select(v => name == "fro"
                ? v / sum * inverse - sum / (v * v * v * inverse)
                : inverse - sum / (v * v)).ToArray();
        }
        else
        {
            bool reciprocal = ord is -2.0;
            double[] top = Share(s, true), bottom = Share(s, false);
            slopes = s.Select((_, i) => reciprocal
                ? bottom[i] / largest - top[i] * (smallest / largest) / largest
                : top[i] / smallest - bottom[i] * (largest / smallest) / smallest).ToArray();
        }

        return FromFactors(u, slopes, vh, m, n);
    }

    // For ||A|| ||B|| with B the inverse of A: gradA = ||B|| N(A) - ||A|| Bᵀ N(B) Bᵀ, with N the gradient of the norm.
    private static double[] CondFromInverse(double[] a, int n, double ord)
    {
        double[] inverse = ToDoubles(LinalgInverses.Inv(new Tensor<double>(a, new[] { n, n })));
        double Norm(double[] x) => ToDoubles(LinalgNorms.MatrixNorm(new Tensor<double>(x, new[] { n, n }), ord, null, false))[0];
        double normA = Norm(a), normB = Norm(inverse);
        double[] result = NormFromSums(a, n, n, ord), inner = NormFromSums(inverse, n, n, ord);
        double[] half = new double[n * n], full = new double[n * n];
        Product(inverse, n, true, inner, n, false, half, n, n, n);
        Product(half, n, false, inverse, n, true, full, n, n, n);
        for (int i = 0; i < result.Length; i++) result[i] = normB * result[i] - normA * full[i];
        return result;
    }

    private static double[] FromFactors(double[] u, double[] slopes, double[] vh, int m, int n)
    {
        int k = slopes.Length;
        var result = new double[m * n];
        Product(ScaleColumns(u, k, m, k, slopes), k, false, vh, n, false, result, m, n, k);
        return result;
    }

    // One, shared by the entries that are the largest or the smallest.
    private static double[] Share(double[] values, bool wantLargest)
    {
        double best = wantLargest ? values.Max() : values.Min();
        double share = 1.0 / values.Count(v => v == best);
        return values.Select(v => v == best ? share : 0.0).ToArray();
    }

    private static double Slope(double value) => value > 0.0 ? 1.0 : value < 0.0 ? -1.0 : 0.0;

    // "fro", "nuc" or a number.
    private static object Order(object ord) => ord is "fro" or "nuc" ? ord : LinalgNorms.ToDoubleOrd(ord, 2.0);

    // Calls the body with each entry and the position of its norm when the given dimensions, or all, are reduced.
    private static void ForEachEntry(int[] shape, int[]? dim, Action<int, int> body)
    {
        int rank = shape.Length, length = 1;
        foreach (int size in shape) length *= size;
        var steps = new int[rank];
        for (int i = rank - 1, step = 1; i >= 0; i--)
        {
            if (dim is null || Array.IndexOf(dim, i) >= 0 || Array.IndexOf(dim, i - rank) >= 0) continue;
            steps[i] = step;
            step *= shape[i];
        }

        var position = new int[rank];
        for (int i = 0, group = 0; i < length; i++)
        {
            body(i, group);
            for (int axis = rank - 1; axis >= 0; axis--)
            {
                group += steps[axis];
                if (++position[axis] < shape[axis]) break;
                group -= steps[axis] * position[axis];
                position[axis] = 0;
            }
        }
    }

    // The number of entries from one position to the next along a dimension.
    private static int Step(int[] shape, int axis) => shape.Skip(axis + 1).Aggregate(1, (x, y) => x * y);

    // The first entry of every line or matrix along the given dimensions.
    private static int[] Starts(int[] shape, params int[] along)
    {
        IEnumerable<int> starts = new[] { 0 };
        for (int axis = 0; axis < shape.Length; axis++)
        {
            if (along.Contains(axis)) continue;
            int step = Step(shape, axis), size = shape[axis];
            starts = starts.SelectMany(start => Enumerable.Range(0, size), (start, i) => start + i * step);
        }

        return starts.ToArray();
    }

    internal static Tensor<T> ToTensor<T>(double[] values, int[] shape) where T : unmanaged, IEquatable<T>, IComparable<T>
        => new(Array.ConvertAll(values, FromD<T>), (int[])shape.Clone());
}
