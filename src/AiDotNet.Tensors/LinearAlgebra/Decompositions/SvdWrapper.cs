using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// General-purpose SVD wrapper — the <see cref="Linalg.Svd"/> /
/// <see cref="Linalg.SvdVals"/> / <see cref="Linalg.SvdLowRank"/> backends. The
/// pre-existing <see cref="SvdDecomposition"/> is specialized for low-rank
/// approximation; this wrapper provides the full <c>(U, S, Vᵀ)</c> surface that
/// PyTorch callers expect.
///
/// <para>The managed implementation is a one-sided Jacobi SVD for every element type, so small singular
/// values keep their relative accuracy. float and double run <see cref="JacobiSvd"/> in double.</para>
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

        if (k > 0 && (typeof(T) == typeof(float) || typeof(T) == typeof(double)))
        {
            for (int b = 0; b < batch; b++)
            {
                FullSingle(inData, b * inStride, uData, b * uStride,
                    sData, b * sStride, vhData, b * vhStride, m, n, uCols, vRows);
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

    /// <summary>One float or double matrix, in double precision and rounded once at the end.</summary>
    private static void FullSingle<T>(
        [ReadOnlyOperand] T[] src, int offSrc, T[] u, int offU, T[] s, int offS, T[] vh, int offVh,
        int m, int n, int uCols, int vRows)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var a = new double[m * n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                a[j * m + i] = ToDouble(src[offSrc + i * n + j]);
            }
        }

        var (left, values, right) = JacobiSvd.Compute(a, m, n, full: uCols == m && vRows == n);
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < uCols; j++)
            {
                u[offU + i * uCols + j] = FromDouble<T>(left[j * m + i]);
            }
        }

        for (int i = 0; i < values.Length; i++)
        {
            s[offS + i] = FromDouble<T>(values[i]);
        }

        // V stored by column is Vh stored by row.
        for (int i = 0; i < vRows * n; i++)
        {
            vh[offVh + i] = FromDouble<T>(right[i]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ToDouble<T>(T value)
        => typeof(T) == typeof(float) ? Unsafe.As<T, float>(ref value) : Unsafe.As<T, double>(ref value);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T FromDouble<T>(double value)
    {
        if (typeof(T) == typeof(double)) return Unsafe.As<double, T>(ref value);
        float single = (float)value;
        return Unsafe.As<float, T>(ref single);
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
