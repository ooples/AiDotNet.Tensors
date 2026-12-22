using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using AiDotNet.Tensors.LinearAlgebra.Solvers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>Inv / InvEx / Pinv — inverses and Moore–Penrose pseudoinverse.</summary>
internal static class LinalgInverses
{
    internal static Tensor<T> Inv<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Solve A·X = I via LU factorization.
        if (input.Rank < 2) throw new ArgumentException("Inv needs a square matrix.", nameof(input));
        int rank = input.Rank;
        int n = input.Shape[rank - 1];
        if (input.Shape[rank - 2] != n) throw new ArgumentException("Inv needs a square matrix.");
        var eye = Eye<T>(input._shape, n);
        return LinearSolvers.Solve(input, eye);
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

    internal static Tensor<T> Pinv<T>(Tensor<T> input, double? rcond, SvdMethod method = SvdMethod.Auto)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Pinv = V·Σ⁺·Uᵀ, where Σ⁺ is the reciprocal of singular values above threshold.
        var (U, S, Vh) = SvdWrapper.Full(input, fullMatrices: false, method);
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
            var invSigma = ArrayPool<double>.Shared.Rent(k);
            try
            {
                for (int b = 0; b < batch; b++)
                {
                    int sBase = b * sStride;
                    int uBase = b * uStride;
                    int vhBase = b * vhStride;
                    int pBase = b * pStride;

                    // Find max singular value for relative threshold.
                    double maxS = 0;
                    for (int i = 0; i < k; i++) maxS = Math.Max(maxS, ToDouble(sData[sBase + i]));
                    double threshold = cutoff * maxS;

                    // Precompute reciprocal singular values once per batch instead of m * n times.
                    int activeK = 0;
                    for (int r = 0; r < k; r++)
                    {
                        double sigma = ToDouble(sData[sBase + r]);
                        if (sigma > threshold)
                        {
                            invSigma[r] = 1.0 / sigma;
                            activeK = r + 1;
                        }
                        else
                        {
                            invSigma[r] = 0.0;
                        }
                    }

                    // Compute V·Σ⁺·Uᵀ.
                    for (int i = 0; i < n; i++)
                    {
                        int pRow = pBase + i * m;
                        for (int j = 0; j < m; j++)
                        {
                            int uRow = uBase + j * k;
                            double val = 0;
                            for (int r = 0; r < activeK; r++)
                            {
                                double invS = invSigma[r];
                                if (invS == 0.0) continue;
                                double vri = ToDouble(vhData[vhBase + r * n + i]);  // Vh[r,i] = V[i,r]
                                double urj = ToDouble(uData[uRow + r]);              // U[j,r]
                                // A subnormal sigma has no finite reciprocal; divide directly then.
                                val += double.IsInfinity(invS)
                                    ? vri * urj / ToDouble(sData[sBase + r])
                                    : vri * urj * invS;
                            }
                            pData[pRow + j] = FromDouble<T>(val);
                        }
                    }
                }
            }
            finally
            {
                ArrayPool<double>.Shared.Return(invSigma);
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
