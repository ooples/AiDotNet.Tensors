using System;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;

namespace AiDotNet.Tensors.LinearAlgebra;

// The gradients for the singular matrices of a batch, which SolveEx, InvEx, Det and SlogDet accept.
internal static partial class LinalgBackward
{
    /// <summary>
    /// The tensor with zeros or the identity in place of the blocks that belong to singular matrices, so that they pass a
    /// gradient of zero. Throws when the loss uses the result of such a matrix.
    /// </summary>
    private static Tensor<T> ReplaceSingular<T>(
        string method, Tensor<int> info, Tensor<T> gradOutput, Tensor<T> tensor, bool identity = false)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        ReadOnlySpan<int> pivots = info.ReadFlattened().Span;
        Tensor<T>? result = null;
        for (int b = 0; b < pivots.Length; b++)
        {
            if (pivots[b] == 0) continue;
            int length = gradOutput.Length / pivots.Length, size = tensor.Length / pivots.Length;
            foreach (T value in gradOutput.ReadFlattened().Span.Slice(b * length, length))
                if (ToD(value) != 0.0)
                    throw new InvalidOperationException(
                        $"{method} has no gradient for a singular matrix (matrix {b}: pivot {pivots[b]} is zero). " +
                        "Leave its result out of the loss.");
            result ??= ToTensor<T>(ToDoubles(tensor), tensor._shape);
            using var lease = result.LeaseArray();
            Array.Clear(lease.Array, b * size, size);
            int n = tensor.Shape[tensor.Rank - 1];
            for (int i = 0; identity && i < n; i++) lease.Array[b * size + i * n + i] = FromD<T>(1.0);
        }

        return result ?? tensor;
    }

    /// <summary>
    /// The gradient of the determinant is the cofactor matrix, which is finite for a singular matrix as well:
    /// det(U) det(Vh) U diag(the product of the other singular values) Vh.
    /// </summary>
    private static void CofactorsWhereSingular<T>(Tensor<int> info, Tensor<T> a, Tensor<T> gradOutput, Tensor<T> gradA)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        ReadOnlySpan<int> pivots = info.ReadFlattened().Span;
        int n = a.Shape[a.Rank - 1];
        double[] incoming = ToDoubles(gradOutput);
        for (int b = 0; b < pivots.Length; b++)
        {
            if (pivots[b] == 0) continue;
            var (u, s, vh) = SvdWrapper.Full(new Tensor<double>(ReadBlock(a, b, n, n), new[] { n, n }), false, SvdMethod.Jacobi);
            double sign = ToDoubles(LinalgScalars.Det(u))[0] * ToDoubles(LinalgScalars.Det(vh))[0] < 0.0 ? -1.0 : 1.0;
            double[] values = ToDoubles(s), others = new double[n];
            for (int i = 0; i < n; i++)
            {
                others[i] = sign * incoming[b];
                for (int j = 0; j < n; j++)
                    if (j != i) others[i] *= values[j];
            }

            double[] gradient = FromFactors(ToDoubles(u), others, ToDoubles(vh), n, n);
            using var lease = gradA.LeaseArray();
            for (int i = 0; i < gradient.Length; i++) lease.Array[b * n * n + i] = FromD<T>(gradient[i]);
        }
    }
}
