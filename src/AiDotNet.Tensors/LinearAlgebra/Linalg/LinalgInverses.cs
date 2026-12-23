using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.LinearAlgebra.Solvers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>Inv / InvEx / Pinv — inverses and Moore–Penrose pseudoinverse.</summary>
internal static class LinalgInverses
{
    internal static Tensor<T> Inv<T>(Tensor<T> input, string method = "Linalg.Inv")
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Solve A·X = I via LU factorization.
        if (input.Rank < 2) throw new ArgumentException("Inv needs a square matrix.", nameof(input));
        int rank = input.Rank;
        int n = input.Shape[rank - 1];
        if (input.Shape[rank - 2] != n) throw new ArgumentException("Inv needs a square matrix.");
        var eye = Eye<T>(input._shape, n);
        return LinearSolvers.Solve(input, eye, method);
    }

    internal static (Tensor<T> Inverse, Tensor<int> Info) InvEx<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input.Rank < 2) throw new ArgumentException("InvEx needs a square matrix.", nameof(input));
        int rank = input.Rank;
        int n = input.Shape[rank - 1];
        if (input.Shape[rank - 2] != n)
            throw new ArgumentException("InvEx needs a square matrix.", nameof(input));
        var eye = Eye<T>(input._shape, n);
        return LinearSolvers.SolveEx(input, eye);
    }

    internal static Tensor<T> Pinv<T>(Tensor<T> input, double? rcond, SvdMethod method = SvdMethod.Auto, KeptFactors<T>? kept = null)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Pinv = V·Σ⁺·Uᵀ, where Σ⁺ is the reciprocal of singular values above threshold.
        var (U, S, Vh) = SvdWrapper.Full(input, fullMatrices: false, method);
        kept?.Add(U, S, Vh);
        int rank = input.Rank;
        int m = input.Shape[rank - 2];
        int n = input.Shape[rank - 1];
        int k = Math.Min(m, n);
        double eps = typeof(T) == typeof(float) ? LinalgScalars.FloatEpsilon : LinalgScalars.DoubleEpsilon;
        double cutoff = rcond ?? (Math.Max(m, n) * eps);

        using var sDataLease = S.LeaseReadMemory();
        var sData = ReadOnlyKernelArray.Of(sDataLease.Memory);
        using var uDataLease = U.LeaseReadMemory();
        var uData = ReadOnlyKernelArray.Of(uDataLease.Memory);
        using var vhDataLease = Vh.LeaseReadMemory();
        var vhData = ReadOnlyKernelArray.Of(vhDataLease.Memory);

        // Result shape: (..., N, M).
        var pShape = (int[])input._shape.Clone();
        pShape[rank - 2] = n;
        pShape[rank - 1] = m;
        var pinv = new Tensor<T>(pShape);
        using var pDataLease = pinv.LeaseArray();
        var pData = pDataLease.Array;

        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];
        int uStride = m * k;
        int sStride = k;
        int vhStride = k * n;
        int pStride = n * m;

        if (batch > 0 && k > 0)
        {
            double[] left = new double[n * k], right = new double[m * k], product = new double[n * m];
            for (int b = 0; b < batch; b++)
            {
                double threshold = cutoff * ToDouble(sData[b * sStride]);
                int active = 0;
                while (active < k && ToDouble(sData[b * sStride + active]) > threshold) active++;

                // V·Σ⁺ and U. A subnormal sigma has no finite reciprocal, so a part of it moves over to U.
                for (int r = 0; r < active; r++)
                {
                    double sigma = ToDouble(sData[b * sStride + r]), lift = sigma < 1e-300 ? 1e30 : 1.0;
                    for (int i = 0; i < n; i++) left[i * k + r] = ToDouble(vhData[b * vhStride + r * n + i]) / (sigma * lift);
                    for (int j = 0; j < m; j++) right[j * k + r] = ToDouble(uData[b * uStride + j * k + r]) * lift;
                }

                if (active == 0) continue; // The pseudoinverse of a zero matrix is zero.
                BlasManaged.Gemm<double>(left, k, false, right, k, true, product, m, n, m, active);
                for (int i = 0; i < product.Length; i++) pData[b * pStride + i] = FromDouble<T>(product[i]);
            }
        }

        return pinv;
    }

    // ── Helpers ─────────────────────────────────────────────────────────────

    private static Tensor<T> Eye<T>(int[] inputShape, int n)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var shape = (int[])inputShape.Clone();
        var eye = new Tensor<T>(shape);
        using var dataLease = eye.LeaseArray();
        var data = dataLease.Array;
        int batch = 1;
        for (int i = 0; i < inputShape.Length - 2; i++) batch *= inputShape[i];
        int stride = n * n;
        T one = Helpers.MathHelper.GetNumericOperations<T>().One;
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < n; i++)
                data[b * stride + i * n + i] = one;
        return eye;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ToDouble<T>(T v)
    {
        if (typeof(T) == typeof(float)) return Unsafe.As<T, float>(ref v);
        if (typeof(T) == typeof(double)) return Unsafe.As<T, double>(ref v);
        throw new NotSupportedException();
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
        throw new NotSupportedException();
    }
}
