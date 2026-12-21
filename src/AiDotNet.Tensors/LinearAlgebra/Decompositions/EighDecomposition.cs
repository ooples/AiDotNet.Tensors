using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Symmetric/Hermitian eigendecomposition. Managed implementation uses
/// cyclic Jacobi rotations for all sizes — O(n³) per iteration, converges in
/// a few sweeps for most matrices and is naturally parallelizable if we want
/// to go faster later. Native LAPACK <c>?syevd</c> is the stubbed fallback.
///
/// <para>Returns eigenvalues in ascending order with corresponding
/// eigenvectors as columns of the returned matrix.</para>
/// </summary>
internal static class EighDecomposition
{
    private const double Tolerance = 1e-12;
    private const int MaxSweeps = 100;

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

        var a = ArrayPool<double>.Shared.Rent(matStride);
        var vmat = ArrayPool<double>.Shared.Rent(matStride);
        var eigVals = ArrayPool<double>.Shared.Rent(n);
        var order = ArrayPool<int>.Shared.Rent(n);
        try
        {
            for (int b = 0; b < batch; b++)
                ComputeSingle(inData, b * matStride, valData, b * valStride, vecData, b * matStride, n, upper, a, vmat, eigVals, order);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(a);
            ArrayPool<double>.Shared.Return(vmat);
            ArrayPool<double>.Shared.Return(eigVals);
            ArrayPool<int>.Shared.Return(order);
        }

        return (eigvals, eigvecs);
    }

    private static void ComputeSingle<T>(
        [ReadOnlyOperand] T[] src, int offSrc, T[] w, int offW, T[] v, int offV, int n, bool upper,
        double[] a, double[] vmat, double[] eigVals, int[] order)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Copy symmetric input to scratch A (working matrix), init V = I.
        Array.Clear(vmat, 0, n * n);
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                // Symmetrize via the selected triangle so numerical noise on the
                // opposite triangle doesn't bias the Jacobi updates.
                a[i * n + j] = upper
                    ? (i <= j ? ToDouble(src[offSrc + i * n + j]) : ToDouble(src[offSrc + j * n + i]))
                    : (i >= j ? ToDouble(src[offSrc + i * n + j]) : ToDouble(src[offSrc + j * n + i]));
            }
            vmat[i * n + i] = 1.0;
        }

        // Cyclic Jacobi.
        for (int sweep = 0; sweep < MaxSweeps; sweep++)
        {
            double off = 0;
            for (int p = 0; p < n - 1; p++)
                for (int q = p + 1; q < n; q++)
                    off += a[p * n + q] * a[p * n + q];
            off = Math.Sqrt(off);
            if (off < Tolerance) break;

            for (int p = 0; p < n - 1; p++)
            {
                for (int q = p + 1; q < n; q++)
                {
                    double apq = a[p * n + q];
                    if (Math.Abs(apq) < Tolerance) continue;

                    double app = a[p * n + p];
                    double aqq = a[q * n + q];
                    double theta = (aqq - app) / (2.0 * apq);
                    double t = Math.Sign(theta) / (Math.Abs(theta) + Math.Sqrt(1.0 + theta * theta));
                    if (theta == 0.0) t = 1.0;
                    double c = 1.0 / Math.Sqrt(1.0 + t * t);
                    double s = t * c;

                    // Update A: rotate rows/cols p and q.
                    for (int i = 0; i < n; i++)
                    {
                        double aip = a[i * n + p];
                        double aiq = a[i * n + q];
                        a[i * n + p] = c * aip - s * aiq;
                        a[i * n + q] = s * aip + c * aiq;
                    }
                    for (int i = 0; i < n; i++)
                    {
                        double api = a[p * n + i];
                        double aqi = a[q * n + i];
                        a[p * n + i] = c * api - s * aqi;
                        a[q * n + i] = s * api + c * aqi;
                    }
                    // Update V (eigenvector accumulator).
                    for (int i = 0; i < n; i++)
                    {
                        double vip = vmat[i * n + p];
                        double viq = vmat[i * n + q];
                        vmat[i * n + p] = c * vip - s * viq;
                        vmat[i * n + q] = s * vip + c * viq;
                    }
                }
            }
        }

        // Read eigenvalues off the diagonal and sort ascending.
        for (int i = 0; i < n; i++) { eigVals[i] = a[i * n + i]; order[i] = i; }
        Array.Sort(eigVals, order, 0, n);

        for (int i = 0; i < n; i++)
        {
            w[offW + i] = FromDouble<T>(eigVals[i]);
            for (int r = 0; r < n; r++)
                v[offV + r * n + i] = FromDouble<T>(vmat[r * n + order[i]]);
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
