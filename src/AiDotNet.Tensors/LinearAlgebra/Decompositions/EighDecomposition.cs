using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Symmetric eigendecomposition. float and double run <see cref="HouseholderEigen"/> in double
/// precision; the other element types run cyclic Jacobi in their own arithmetic.
///
/// <para>Returns eigenvalues in ascending order with corresponding
/// eigenvectors as columns of the returned matrix.</para>
/// </summary>
internal static class EighDecomposition
{
    internal static (Tensor<T> Eigenvalues, Tensor<T> Eigenvectors) Compute<T>(Tensor<T> input, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 2) throw new ArgumentException("Eigh requires at least a 2D tensor.", nameof(input));

        int rank = input.Rank;
        int n = input.Shape[rank - 1];
        if (input.Shape[rank - 2] != n) throw new ArgumentException("Eigh requires a square matrix.");

        var valShape = new int[rank - 1];
        for (int i = 0; i < rank - 2; i++) valShape[i] = input._shape[i];
        valShape[rank - 2] = n;
        var eigvals = new Tensor<T>(valShape);
        var eigvecs = new Tensor<T>((int[])input._shape.Clone());

        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];

        var inData = ReadOnlyKernelArray.Of(input.Contiguous().ReadFlattened());
        using var valDataLease = eigvals.LeaseArray();
        var valData = valDataLease.Array;
        using var vecDataLease = eigvecs.LeaseArray();
        var vecData = vecDataLease.Array;
        int matStride = n * n;
        int valStride = n;

        if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
        {
            for (int b = 0; b < batch; b++)
                GenericLinalg<T>.Eigh(inData, b * matStride, valData, b * valStride, vecData, b * matStride, n, upper);
            return (eigvals, eigvecs);
        }

        if (batch == 0 || n == 0) return (eigvals, eigvecs);

        for (int b = 0; b < batch; b++)
            ComputeSingle(inData, b * matStride, valData, b * valStride, vecData, b * matStride, n, upper);

        return (eigvals, eigvecs);
    }

    private static void ComputeSingle<T>(
        [ReadOnlyOperand] T[] src, int offSrc, T[] w, int offW, T[] v, int offV, int n, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // The kernel reads the lower triangle, by column, so only the selected triangle of the input counts.
        var a = new double[n * n];
        for (int j = 0; j < n; j++)
        {
            for (int i = j; i < n; i++)
            {
                a[j * n + i] = ToDouble(src[offSrc + (upper ? j * n + i : i * n + j)]);
            }
        }

        var (values, vectors) = HouseholderEigen.Eigh(a, n);
        for (int j = 0; j < n; j++)
        {
            w[offW + j] = FromDouble<T>(values[j]);
        }

        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                v[offV + i * n + j] = FromDouble<T>(vectors[j * n + i]);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ToDouble<T>(T v)
    {
        if (typeof(T) == typeof(float)) return Unsafe.As<T, float>(ref v);
        if (typeof(T) == typeof(double)) return Unsafe.As<T, double>(ref v);
        throw new NotSupportedException($"Eigh requires float or double, got {typeof(T).Name}.");
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T FromDouble<T>(double v)
    {
        if (typeof(T) == typeof(float))
        {
            float f = (float)v;
            return Unsafe.As<float, T>(ref f);
        }
        if (typeof(T) == typeof(double)) return Unsafe.As<double, T>(ref v);
        throw new NotSupportedException($"Eigh requires float or double, got {typeof(T).Name}.");
    }
}
