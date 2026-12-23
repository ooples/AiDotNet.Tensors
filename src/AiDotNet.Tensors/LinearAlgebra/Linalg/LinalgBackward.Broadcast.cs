using System;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;

namespace AiDotNet.Tensors.LinearAlgebra;

// The product of a matrix that broadcasts to a larger shape with a few vectors, without forming the large matrix.
internal static partial class LinalgBackward
{
    /// <summary>
    /// op(A) op(V), where A broadcasts to the given shape. V has the batch dimensions of that shape, or is one matrix for all.
    /// </summary>
    internal static Tensor<T> BroadcastProduct<T>(Tensor<T> a, int[] shape, Tensor<T> vectors, bool transpose, bool transposeVectors)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var layout = new Broadcast(a._shape, shape, vectors._shape, transpose, transposeVectors);
        var resultShape = (int[])shape.Clone();
        resultShape[shape.Length - 2] = layout.Rows;
        resultShape[shape.Length - 1] = layout.Count;
        var result = new Tensor<T>(resultShape);
        T[] left = ReadOnlyKernelArray.Of(a.Contiguous().ReadFlattened()), right = ReadOnlyKernelArray.Of(vectors.Contiguous().ReadFlattened());
        using var lease = result.LeaseArray();
        T[] reduced = new T[layout.InnerA * layout.Count], product = new T[layout.RowsA * layout.Count];
        for (int b = 0; b < layout.Batch; b++)
        {
            // Where A repeats one column, the vectors are added up first.
            Reduce(right.AsSpan(layout.OffsetV(b), layout.Inner * layout.Count), layout.Inner, layout.Count, transposeVectors, reduced, layout.InnerA);
            Multiply(left.AsSpan(layout.OffsetA(b), layout.RowsA * layout.InnerA), transpose, reduced, layout.Count, false, product, layout.RowsA, layout.Count, layout.InnerA);
            Expand(product, layout.RowsA, layout.Count, lease.Array.AsSpan(b * layout.Rows * layout.Count, layout.Rows * layout.Count), layout.Rows, false);
        }

        return result;
    }

    internal static BackwardFunction<T> BroadcastProductBackward<T>(int[] shape, bool transpose, bool transposeVectors)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => (gradOutput, inputs, output, savedState, engine, grads) =>
        {
            Tensor<T> a = inputs[0], vectors = inputs[1];
            var layout = new Broadcast(a._shape, shape, vectors._shape, transpose, transposeVectors);
            T[] left = ReadOnlyKernelArray.Of(a.Contiguous().ReadFlattened()), right = ReadOnlyKernelArray.Of(vectors.Contiguous().ReadFlattened()),
                incoming = ReadOnlyKernelArray.Of(gradOutput.Contiguous().ReadFlattened());
            T[]? gradA = DifferentiableOps.IsGradientRequired(a) ? new T[a.Length] : null;
            T[]? gradV = DifferentiableOps.IsGradientRequired(vectors) ? new T[vectors.Length] : null;
            int k = layout.Count;
            T[] reduced = new T[layout.InnerA * k], g = new T[layout.RowsA * k];
            T[] blockA = new T[layout.RowsA * layout.InnerA], blockV = new T[layout.InnerA * k], whole = new T[layout.Inner * k];
            for (int b = 0; b < layout.Batch; b++)
            {
                Reduce(incoming.AsSpan(b * layout.Rows * k, layout.Rows * k), layout.Rows, k, false, g, layout.RowsA);
                if (gradA is not null)
                {
                    Reduce(right.AsSpan(layout.OffsetV(b), layout.Inner * k), layout.Inner, k, transposeVectors, reduced, layout.InnerA);
                    if (transpose) Multiply(reduced, false, g, k, true, blockA, layout.InnerA, layout.RowsA, k);
                    else Multiply(g, false, reduced, k, true, blockA, layout.RowsA, layout.InnerA, k);
                    Add(blockA, gradA.AsSpan(layout.OffsetA(b), blockA.Length));
                }

                if (gradV is not null)
                {
                    Multiply(left.AsSpan(layout.OffsetA(b), blockA.Length), !transpose, g, k, false, blockV, layout.InnerA, k, layout.RowsA);
                    Expand(blockV, layout.InnerA, k, whole, layout.Inner, transposeVectors);
                    Add(whole, gradV.AsSpan(layout.OffsetV(b), whole.Length));
                }
            }

            if (gradA is not null) Accumulate(grads, a, new Tensor<T>(gradA, (int[])a._shape.Clone()));
            if (gradV is not null) Accumulate(grads, vectors, new Tensor<T>(gradV, (int[])vectors._shape.Clone()));
        };

    // The sizes of op(A) (RowsA x InnerA, each 1 where A repeats) and op(V) (Inner x Count), and where each block starts.
    private sealed class Broadcast
    {
        private readonly int[] _blocksA;
        private readonly bool _sameVectors;

        internal Broadcast(int[] a, int[] shape, int[] vectors, bool transpose, bool transposeVectors)
        {
            int rank = shape.Length, rows = a[a.Length - 2], columns = a[a.Length - 1];
            (RowsA, InnerA) = transpose ? (columns, rows) : (rows, columns);
            (Rows, Inner) = transpose ? (shape[rank - 1], shape[rank - 2]) : (shape[rank - 2], shape[rank - 1]);
            Count = vectors[vectors.Length - (transposeVectors ? 2 : 1)];
            Batch = 1;
            for (int i = 0; i < rank - 2; i++) Batch *= shape[i];
            _sameVectors = vectors.Length == 2;
            _blocksA = new int[Batch];
            for (int b = 0; b < Batch; b++)
                for (int back = 3, rest = b, step = 1; back <= a.Length; back++)
                {
                    int size = a[a.Length - back];
                    if (size > 1) _blocksA[b] += rest % size * step;
                    step *= size;
                    rest /= shape[rank - back];
                }
        }

        internal int Rows { get; }

        internal int Inner { get; }

        internal int RowsA { get; }

        internal int InnerA { get; }

        internal int Count { get; }

        internal int Batch { get; }

        internal int OffsetA(int block) => _blocksA[block] * RowsA * InnerA;

        internal int OffsetV(int block) => _sameVectors ? 0 : block * Inner * Count;
    }

    // Brings the matrix into rows x k order, and adds its rows up when only one is wanted.
    private static void Reduce<T>(ReadOnlySpan<T> source, int rows, int k, bool transposed, T[] target, int wanted)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (wanted == rows && !transposed)
        {
            source.CopyTo(target);
            return;
        }

        Array.Clear(target, 0, target.Length);
        for (int i = 0; i < rows; i++)
        {
            int to = wanted == rows ? i * k : 0;
            for (int j = 0; j < k; j++)
                target[to + j] = Sum(target[to + j], source[transposed ? j * rows + i : i * k + j]);
        }
    }

    // The opposite: repeats the only row.
    private static void Expand<T>(T[] source, int given, int k, Span<T> target, int rows, bool transposed)
    {
        for (int i = 0; i < rows; i++)
        {
            int from = given == rows ? i * k : 0;
            for (int j = 0; j < k; j++) target[transposed ? j * rows + i : i * k + j] = source[from + j];
        }
    }

    private static void Add<T>(T[] source, Span<T> target) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        for (int i = 0; i < source.Length; i++) target[i] = Sum(target[i], source[i]);
    }

    private static T Sum<T>(T x, T y) where T : unmanaged, IEquatable<T>, IComparable<T>
        => typeof(T) == typeof(double) || typeof(T) == typeof(float) ? FromD<T>(ToD(x) + ToD(y)) : (new Real<T>(x) + new Real<T>(y)).V;

    // C = op(A) op(B) by row, with op(A) m x k and op(B) k x n, both without gaps.
    private static void Multiply<T>(
        ReadOnlySpan<T> a, bool transposeA, ReadOnlySpan<T> b, int ldb, bool transposeB, T[] c, int m, int n, int k)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => BlasManaged.Gemm(a, transposeA ? m : k, transposeA, b, ldb, transposeB, c.AsSpan(), n, m, n, k);
}
