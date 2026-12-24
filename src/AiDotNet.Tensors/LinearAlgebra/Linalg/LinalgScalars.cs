using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Scalar summaries — <see cref="Linalg.Det"/>, <see cref="Linalg.SlogDet"/>,
/// <see cref="Linalg.MatrixRank"/>, <see cref="Linalg.Cond"/>.
/// </summary>
internal static class LinalgScalars
{
    // numpy.finfo(dtype).eps
    internal const double FloatEpsilon = 1.1920928955078125e-07;
    internal const double DoubleEpsilon = 2.220446049250313e-16;

    internal static Tensor<T> Det<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 2) throw new ArgumentException("Det needs a 2D+ tensor.", nameof(input));
        int rank = input.Rank;
        int n = input.Shape[rank - 1];
        if (input.Shape[rank - 2] != n)
            throw new ArgumentException("Det needs a square matrix.", nameof(input));

        // det(A) = (sign of perm) · product of LU diagonal.
        var (lu, pivots) = LuDecomposition.Factor(input);

        var outShape = rank > 2
            ? TakePrefix(input._shape, rank - 2)
            : new[] { 1 };
        var det = new Tensor<T>(outShape);
        using var detDataLease = det.LeaseArray();
        var detData = detDataLease.Array;
        using var luDataLease = lu.LeaseArray();
        var luData = luDataLease.Array;
        using var pivDataLease = pivots.LeaseArray();
        var pivData = pivDataLease.Array;

        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];

        if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
        {
            // decimal / Half / BFloat16: product of the pivots carried out in T.
            for (int b = 0; b < batch; b++)
                detData[b] = GenericLinalg<T>.DetFromLu(luData, b * n * n, pivData, b * n, n);
            return det;
        }

        for (int b = 0; b < batch; b++)
        {
            double val = 1.0;
            int sign = 1;
            for (int i = 0; i < n; i++)
            {
                val *= ToDouble(luData[b * n * n + i * n + i]);
                if (pivData[b * n + i] != i) sign = -sign;
            }
            detData[b] = FromDouble<T>(sign * val);
        }

        return det;
    }

    internal static (Tensor<T> Sign, Tensor<T> LogAbsDet) SlogDet<T>(Tensor<T> input)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 2) throw new ArgumentException("SlogDet needs a 2D+ tensor.", nameof(input));
        int rank = input.Rank;
        int n = input.Shape[rank - 1];
        if (input.Shape[rank - 2] != n)
            throw new ArgumentException("SlogDet needs a square matrix.", nameof(input));

        var (lu, pivots) = LuDecomposition.Factor(input);

        var outShape = rank > 2 ? TakePrefix(input._shape, rank - 2) : new[] { 1 };
        var sign = new Tensor<T>(outShape);
        var logAbs = new Tensor<T>(outShape);
        using var signDataLease = sign.LeaseArray();
        var signData = signDataLease.Array;
        using var laDataLease = logAbs.LeaseArray();
        var laData = laDataLease.Array;
        using var luDataLease = lu.LeaseReadMemory();
        var luData = ReadOnlyKernelArray.Of(luDataLease.Memory);
        using var pivDataLease = pivots.LeaseReadMemory();
        var pivData = ReadOnlyKernelArray.Of(pivDataLease.Memory);

        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];

        for (int b = 0; b < batch; b++)
        {
            int s = 1;
            double logAbsDet = 0;
            bool singular = false;
            for (int i = 0; i < n; i++)
            {
                double v = ToDouble(luData[b * n * n + i * n + i]);
                if (v == 0.0)
                {
                    // det(A) = 0: sign is 0, log|det| is −∞. Stop walking further.
                    singular = true;
                    break;
                }
                if (v < 0) s = -s;
                logAbsDet += Math.Log(Math.Abs(v));
                if (pivData[b * n + i] != i) s = -s;
            }
            if (singular)
            {
                signData[b] = FromDouble<T>(0.0);
                laData[b] = FromDouble<T>(double.NegativeInfinity);
            }
            else
            {
                signData[b] = FromDouble<T>(s);
                laData[b] = FromDouble<T>(logAbsDet);
            }
        }

        return (sign, logAbs);
    }

    internal static Tensor<int> MatrixRank<T>(
        Tensor<T> input, double? atol, double? rtol, bool hermitian, SvdMethod method = SvdMethod.Auto)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 2) throw new ArgumentException("MatrixRank needs a 2D+ tensor.", nameof(input));
        int rank = input.Rank;
        int m = input.Shape[rank - 2];
        int n = input.Shape[rank - 1];
        if (hermitian && m != n)
            throw new ArgumentException("MatrixRank with hermitian: true needs a square matrix.", nameof(input));

        // The singular values of a symmetric matrix are the sizes of its eigenvalues.
        Tensor<T> values = hermitian
            ? EighDecomposition.Compute(input, upper: false).Eigenvalues
            : SvdWrapper.ValuesOnly(input, method);
        int k = Math.Min(m, n);

        // An absolute tolerance alone replaces the relative default, as in torch.linalg.matrix_rank.
        double atolEff = atol ?? 0.0;
        double rtolEff = rtol ?? (atolEff > 0.0 ? 0.0 : Math.Max(m, n) * (typeof(T) == typeof(float) ? FloatEpsilon : DoubleEpsilon));

        var outShape = rank > 2 ? TakePrefix(input._shape, rank - 2) : new[] { 1 };
        var result = new Tensor<int>(outShape);
        using var rDataLease = result.LeaseArray();
        var rData = rDataLease.Array;
        using var sDataLease = values.LeaseReadMemory();
        var sData = ReadOnlyKernelArray.Of(sDataLease.Memory);

        int batch = 1;
        for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];

        for (int b = 0; b < batch; b++)
        {
            double maxS = 0;
            for (int i = 0; i < k; i++) maxS = Math.Max(maxS, Math.Abs(ToDouble(sData[b * k + i])));
            double threshold = Math.Max(atolEff, rtolEff * maxS);
            int count = 0;
            for (int i = 0; i < k; i++)
                if (Math.Abs(ToDouble(sData[b * k + i])) > threshold) count++;
            rData[b] = count;
        }

        return result;
    }

    internal static Tensor<T> Cond<T>(Tensor<T> input, object? p, SvdMethod method = SvdMethod.Auto, KeptFactors<T>? kept = null)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 2) throw new ArgumentException("Cond needs a 2D+ tensor.", nameof(input));

        // Default p = 2 (ratio of largest to smallest singular value).
        var pOrd = p ?? 2.0;
        bool useSvd = pOrd is double d && (d == 2.0 || d == -2.0)
                   || pOrd is int ip && (ip == 2 || ip == -2)
                   || pOrd is string s && (s == "fro" || s == "nuc");

        int rank = input.Rank;
        var outShape = rank > 2 ? TakePrefix(input._shape, rank - 2) : new[] { 1 };
        var result = new Tensor<T>(outShape);
        using var rDataLease = result.LeaseArray();
        var rData = rDataLease.Array;

        if (useSvd)
        {
            var singular = KeptFactors<T>.Values(input, method, kept);
            int m = input.Shape[rank - 2];
            int n = input.Shape[rank - 1];
            int k = Math.Min(m, n);
            using var sDataLease = singular.LeaseReadMemory();
            var sData = ReadOnlyKernelArray.Of(sDataLease.Memory);
            int batch = 1;
            for (int i = 0; i < rank - 2; i++) batch *= input._shape[i];

            for (int b = 0; b < batch; b++)
            {
                double maxS = 0, minS = double.PositiveInfinity;
                for (int i = 0; i < k; i++)
                {
                    double v = ToDouble(sData[b * k + i]);
                    if (v > maxS) maxS = v;
                    if (v < minS) minS = v;
                }
                double condVal;
                if (pOrd is string str)
                {
                    if (str == "fro")
                    {
                        double fro2 = 0;
                        for (int i = 0; i < k; i++) fro2 += ToDouble(sData[b * k + i]) * ToDouble(sData[b * k + i]);
                        // For square matrices, cond_fro(A) = ||A||_F · ||A⁻¹||_F.
                        // ||A⁻¹||_F² = Σ 1/σᵢ². Any zero singular value makes
                        // A singular, so ||A⁻¹||_F = ∞ — skipping zeros would
                        // incorrectly claim a finite condition number.
                        double inv2 = 0;
                        bool isSingular = false;
                        for (int i = 0; i < k; i++)
                        {
                            double v = ToDouble(sData[b * k + i]);
                            if (v > 0) inv2 += 1.0 / (v * v);
                            else { isSingular = true; break; }
                        }
                        condVal = isSingular ? double.PositiveInfinity : Math.Sqrt(fro2 * inv2);
                    }
                    else // "nuc" — ||A||_nuc · ||A⁻¹||_nuc = (Σσᵢ) · (Σ 1/σᵢ).
                    {
                        double nucA = 0;
                        double nucInv = 0;
                        for (int i = 0; i < k; i++)
                        {
                            double v = ToDouble(sData[b * k + i]);
                            nucA += v;
                            if (v > 0) nucInv += 1.0 / v;
                            else { nucInv = double.PositiveInfinity; break; }
                        }
                        condVal = double.IsInfinity(nucInv) ? double.PositiveInfinity : nucA * nucInv;
                    }
                }
                else if (pOrd is double dp && dp < 0 || pOrd is int ipn && ipn < 0)
                {
                    // p = −2 returns the *reciprocal* 2-norm condition number
                    // σ_min / σ_max. For rank-deficient but nonzero matrices
                    // that ratio is legitimately 0 (σ_min = 0 < σ_max).
                    // Only a true zero matrix (σ_max = 0) yields 0/0 → NaN;
                    // we report ∞ for that degenerate case to stay consistent
                    // with PyTorch.
                    condVal = maxS == 0 ? double.PositiveInfinity : minS / maxS;
                }
                else
                    condVal = minS > 0 ? maxS / minS : double.PositiveInfinity;
                rData[b] = FromDouble<T>(condVal);
            }
        }
        else
        {
            // Norm-based cond (||A||_p · ||A⁻¹||_p). Expensive but correct for p ∈ {1, inf, -1, -inf}.
            var (inv, info) = LinalgInverses.InvEx(input);
            var aNorm = LinalgNorms.MatrixNorm(input, pOrd, null!, false);
            var iNorm = LinalgNorms.MatrixNorm(inv, pOrd, null!, false);
            using var anDataLease = aNorm.LeaseReadMemory();
            var anData = ReadOnlyKernelArray.Of(anDataLease.Memory);
            using var inDataLease = iNorm.LeaseReadMemory();
            var inData = ReadOnlyKernelArray.Of(inDataLease.Memory);
            var singular = ReadOnlyKernelArray.Of(info.ReadFlattened());
            for (int b = 0; b < rData.Length; b++)
                rData[b] = FromDouble<T>(singular[b] != 0 ? double.PositiveInfinity : ToDouble(anData[b]) * ToDouble(inData[b]));
        }

        return result;
    }

    private static int[] TakePrefix(int[] shape, int len)
    {
        var result = new int[len];
        for (int i = 0; i < len; i++) result[i] = shape[i];
        return result;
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
