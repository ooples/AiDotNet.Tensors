using System;
using System.Buffers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// General-purpose SVD wrapper — the <see cref="Linalg.Svd"/> /
/// <see cref="Linalg.SvdVals"/> / <see cref="Linalg.SvdLowRank"/> backends. The
/// pre-existing <see cref="SvdDecomposition"/> is specialized for low-rank
/// approximation; this wrapper provides the full <c>(U, S, Vᵀ)</c> surface that
/// PyTorch callers expect.
///
/// <para>The managed implementation is the one-sided Jacobi SVD for every element type (float iterates in
/// double). It never forms AᵀA, so small singular values keep their relative accuracy.</para>
/// </summary>
internal static class SvdWrapper
{
    internal static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) Full<T>(Tensor<T> input, bool fullMatrices)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 2) throw new ArgumentException("SVD requires at least a 2D tensor.", nameof(input));

        int rank = input.Rank;
        int m = input.Shape[rank - 2];
        int n = input.Shape[rank - 1];
        int k = Math.Min(m, n);

        int uCols = fullMatrices ? m : k;
        int vRows = fullMatrices ? n : k;

        var uShape = (int[])input._shape.Clone();
        uShape[rank - 1] = uCols;
        var sShape = new int[rank - 1];
        for (int i = 0; i < rank - 2; i++) sShape[i] = input._shape[i];
        sShape[rank - 2] = k;
        var vhShape = (int[])input._shape.Clone();
        vhShape[rank - 2] = vRows;

        var U = new Tensor<T>(uShape);
        var S = new Tensor<T>(sShape);
        var Vh = new Tensor<T>(vhShape);

        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];

        var inData = ReadOnlyKernelArray.Of(input.Contiguous().ReadFlattened());
        using var uDataLease = U.LeaseArray();
        var uData = uDataLease.Array;
        using var sDataLease = S.LeaseArray();
        var sData = sDataLease.Array;
        using var vhDataLease = Vh.LeaseArray();
        var vhData = vhDataLease.Array;
        int inStride = m * n;
        int uStride = m * uCols;
        int sStride = k;
        int vhStride = vRows * n;

        // With an empty factor dimension and fullMatrices, the non-empty U (m×m) or Vh (n×n) must
        // still be orthonormal: let the generic path below complete it.
        if (batch == 0 || (k == 0 && !fullMatrices))
            return (U, S, Vh);

        if (k > 0 && inData is float[] srcF && uData is float[] uF && sData is float[] sF && vhData is float[] vhF)
        {
            var a = ArrayPool<double>.Shared.Rent(inStride);
            var uD = ArrayPool<double>.Shared.Rent(uStride);
            var sD = ArrayPool<double>.Shared.Rent(sStride);
            var vhD = ArrayPool<double>.Shared.Rent(vhStride);
            try
            {
                for (int b = 0; b < batch; b++)
                {
                    int offSrc = b * inStride, offU = b * uStride, offS = b * sStride, offVh = b * vhStride;
                    for (int i = 0; i < inStride; i++) a[i] = srcF[offSrc + i];
                    Array.Clear(uD, 0, uStride);
                    Array.Clear(sD, 0, sStride);
                    Array.Clear(vhD, 0, vhStride);
                    GenericLinalg<double>.Svd(a, 0, uD, 0, sD, 0, vhD, 0, m, n, uCols, vRows);
                    for (int i = 0; i < uStride; i++) uF[offU + i] = (float)uD[i];
                    for (int i = 0; i < k; i++) sF[offS + i] = (float)sD[i];
                    for (int i = 0; i < vhStride; i++) vhF[offVh + i] = (float)vhD[i];
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(a);
                ArrayPool<double>.Shared.Return(uD);
                ArrayPool<double>.Shared.Return(sD);
                ArrayPool<double>.Shared.Return(vhD);
            }
            return (U, S, Vh);
        }

        for (int b = 0; b < batch; b++)
        {
            GenericLinalg<T>.Svd(inData, b * inStride, uData, b * uStride,
                sData, b * sStride, vhData, b * vhStride, m, n, uCols, vRows);
        }

        return (U, S, Vh);
    }

    internal static Tensor<T> ValuesOnly<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => Full(input, fullMatrices: false).S;

    internal static (Tensor<T> U, Tensor<T> S, Tensor<T> Vh) LowRank<T>(Tensor<T> input, int rank, int q)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Truncated SVD: computes the full SVD and returns the top-`rank`
        // components. A full Halko 2011 randomized sketch (A·Ω →
        // orthonormalize → project → small SVD) would be cheaper at
        // rank ≪ min(M,N); that path lives behind this API for when it
        // lands, but today `q` (subspace iterations) and the randomization
        // are not yet applied.
        if (rank < 1) throw new ArgumentException("rank must be positive.", nameof(rank));
        _ = q; // reserved for future randomized sketch, see comment above.
        var full = Full(input, fullMatrices: false);
        int fullK = full.S.Shape[full.S.Rank - 1];
        int k = Math.Min(rank, fullK);

        // Truncate U, S, Vh to the top `k` components.
        int inputRank = input.Rank;
        var uShape = (int[])full.U._shape.Clone();
        uShape[inputRank - 1] = k;
        var sShape = (int[])full.S._shape.Clone();
        sShape[sShape.Length - 1] = k;
        var vhShape = (int[])full.Vh._shape.Clone();
        vhShape[inputRank - 2] = k;

        var U = new Tensor<T>(uShape);
        var S = new Tensor<T>(sShape);
        var Vh = new Tensor<T>(vhShape);

        int batch = 1;
        for (int i = 0; i < inputRank - 2; i++) batch *= input._shape[i];
        int m = input.Shape[inputRank - 2];
        int n = input.Shape[inputRank - 1];

        using var uFLease = full.U.LeaseReadMemory();
        var uF = ReadOnlyKernelArray.Of(uFLease.Memory);
        using var sFLease = full.S.LeaseReadMemory();
        var sF = ReadOnlyKernelArray.Of(sFLease.Memory);
        using var vhFLease = full.Vh.LeaseReadMemory();
        var vhF = ReadOnlyKernelArray.Of(vhFLease.Memory);
        using var uDLease = U.LeaseArray();
        var uD = uDLease.Array;
        using var sDLease = S.LeaseArray();
        var sD = sDLease.Array;
        using var vhDLease = Vh.LeaseArray();
        var vhD = vhDLease.Array;

        for (int b = 0; b < batch; b++)
        {
            for (int i = 0; i < m; i++)
                Array.Copy(uF, b * m * fullK + i * fullK, uD, b * m * k + i * k, k);
            Array.Copy(sF, b * fullK, sD, b * k, k);
            Array.Copy(vhF, b * fullK * n, vhD, b * k * n, k * n);
        }

        return (U, S, Vh);
    }
}
