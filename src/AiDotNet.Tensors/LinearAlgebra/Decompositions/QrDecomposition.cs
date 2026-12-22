using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Householder-based QR factorization. Supports three output modes:
/// <list type="bullet">
///   <item><c>"reduced"</c> (default): <c>Q</c> is <c>M×K</c>, <c>R</c> is <c>K×N</c>, <c>K = min(M,N)</c>.</item>
///   <item><c>"complete"</c>: <c>Q</c> is <c>M×M</c>, <c>R</c> is <c>M×N</c>.</item>
///   <item><c>"r"</c>: only <c>R</c> is returned (<c>Q</c> is empty).</item>
/// </list>
/// </summary>
internal static class QrDecomposition
{
    // Within these bounds the squares of a column neither underflow nor overflow.
    private const double SafeMinimum = 1e-140;
    private const double SafeMaximum = 1e140;

    internal static (Tensor<T> Q, Tensor<T> R) Compute<T>(Tensor<T> input, string mode)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 2) throw new ArgumentException("QR requires at least a 2D tensor.", nameof(input));
        if (mode != "reduced" && mode != "complete" && mode != "r")
            throw new ArgumentException($"Unknown QR mode '{mode}'. Expected 'reduced', 'complete', or 'r'.", nameof(mode));

        int rank = input.Rank;
        int m = input.Shape[rank - 2];
        int n = input.Shape[rank - 1];
        int k = Math.Min(m, n);
        int qCols = mode == "complete" ? m : k;

        var qShape = (int[])input._shape.Clone();
        qShape[rank - 2] = m;
        qShape[rank - 1] = qCols;
        var rShape = (int[])input._shape.Clone();
        rShape[rank - 2] = qCols;
        rShape[rank - 1] = n;

        var Q = mode == "r" ? new Tensor<T>(new int[rank]) : new Tensor<T>(qShape);
        var R = new Tensor<T>(rShape);
        int batch = BatchSize(input._shape, rank);

        var inData = ReadOnlyKernelArray.Of(input.Contiguous().ReadFlattened());
        using var qDataLease = Q.LeaseArray();
        var qData = qDataLease.Array;
        using var rDataLease = R.LeaseArray();
        var rData = rDataLease.Array;
        int inStride = m * n;
        int qStride = m * qCols;
        int rStride = qCols * n;

        bool computeQ = mode != "r";
        if (batch == 0) return (Q, R);
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
        {
            for (int b = 0; b < batch; b++)
            {
                GenericLinalg<T>.Qr(inData, b * inStride, qData, Q.Length == 0 ? 0 : b * qStride,
                    rData, b * rStride, m, n, qCols, computeQ);
            }
            return (Q, R);
        }

        int aSize = m * n;
        int vTotal = k * m;
        int qSize = computeQ ? m * qCols : 0;
        double[] aD = aSize == 0 ? Array.Empty<double>() : ArrayPool<double>.Shared.Rent(aSize);
        double[] vsFlat = Array.Empty<double>();
        double[] betas = Array.Empty<double>();
        double[] qD = Array.Empty<double>();
        try
        {
            if (vTotal > 0) vsFlat = ArrayPool<double>.Shared.Rent(vTotal);
            if (k > 0) betas = ArrayPool<double>.Shared.Rent(k);
            if (qSize > 0) qD = ArrayPool<double>.Shared.Rent(qSize);
            for (int b = 0; b < batch; b++)
            {
                ComputeSingle(inData, b * inStride, qData, Q.Length == 0 ? 0 : b * qStride,
                    rData, b * rStride, m, n, qCols, computeQ, aD, vsFlat, betas, qD);
            }
        }
        finally
        {
            if (qD.Length > 0) ArrayPool<double>.Shared.Return(qD);
            if (betas.Length > 0) ArrayPool<double>.Shared.Return(betas);
            if (vsFlat.Length > 0) ArrayPool<double>.Shared.Return(vsFlat);
            if (aD.Length > 0) ArrayPool<double>.Shared.Return(aD);
        }

        return (Q, R);
    }

    private static void ComputeSingle<T>(
        [ReadOnlyOperand] T[] a, int offA, T[] q, int offQ, T[] r, int offR,
        int m, int n, int qCols, bool computeQ,
        double[] aD, double[] vsFlat, double[] betas, double[] qD)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Householder QR: for each column j, compute a reflector that zeros
        // the sub-diagonal of A[:, j] from row j+1 down, apply to trailing
        // submatrix, and (optionally) accumulate into Q.
        int k = Math.Min(m, n);

        // Copy A into aD (upper part accumulates R).
        for (int i = 0; i < m * n; i++) aD[i] = ToDouble(a[offA + i]);

        for (int j = 0; j < k; j++)
        {
            int colLen = m - j;
            int vOff = j * m;
            double largest = 0;
            bool anyBelow = false;
            for (int i = 0; i < colLen; i++)
            {
                double val = aD[(j + i) * n + j];
                vsFlat[vOff + i] = val;
                largest = Math.Max(largest, Math.Abs(val));
                anyBelow |= i > 0 && val != 0.0;
            }

            // As LAPACK's ?larfg: a column that is already zero below the diagonal stays as it is, sign included.
            if (!anyBelow)
            {
                betas[j] = 0.0;
                continue;
            }

            // Only the direction of v matters, so a column whose squares would underflow or overflow is scaled first.
            if (largest < SafeMinimum || largest > SafeMaximum)
                for (int i = 0; i < colLen; i++) vsFlat[vOff + i] /= largest;

            double norm2 = 0;
            for (int i = 0; i < colLen; i++) norm2 += vsFlat[vOff + i] * vsFlat[vOff + i];
            double norm = Math.Sqrt(norm2);
            double v0 = vsFlat[vOff];
            double alpha = v0 >= 0.0 ? -norm : norm;
            vsFlat[vOff] = v0 - alpha;
            double vNorm2 = 0;
            for (int i = 0; i < colLen; i++)
            {
                double vi = vsFlat[vOff + i];
                vNorm2 += vi * vi;
            }
            double beta = vNorm2 == 0.0 ? 0.0 : 2.0 / vNorm2;
            betas[j] = beta;

            // Apply to trailing submatrix.
            for (int c = j; c < n; c++)
            {
                double dot = 0;
                for (int i = 0; i < colLen; i++) dot += vsFlat[vOff + i] * aD[(j + i) * n + c];
                double scale = beta * dot;
                for (int i = 0; i < colLen; i++)
                    aD[(j + i) * n + c] -= scale * vsFlat[vOff + i];
            }
        }

        // Copy R (upper triangle of aD) into r.
        for (int i = 0; i < qCols; i++)
        {
            for (int c = 0; c < n; c++)
            {
                r[offR + i * n + c] = FromDouble<T>(i <= c && i < m ? aD[i * n + c] : 0.0);
            }
        }

        if (!computeQ) return;

        // Accumulate Q by applying reflectors in reverse to the identity (size m × qCols).
        int qSize = m * qCols;
        Array.Clear(qD, 0, qSize);
        for (int i = 0; i < Math.Min(m, qCols); i++) qD[i * qCols + i] = 1.0;

        for (int j = k - 1; j >= 0; j--)
        {
            double beta = betas[j];
            if (beta == 0.0) continue;
            int colLen = m - j;
            int vOff = j * m;

            for (int c = 0; c < qCols; c++)
            {
                double dot = 0;
                for (int i = 0; i < colLen; i++) dot += vsFlat[vOff + i] * qD[(j + i) * qCols + c];
                double scale = beta * dot;
                for (int i = 0; i < colLen; i++)
                    qD[(j + i) * qCols + c] -= scale * vsFlat[vOff + i];
            }
        }

        for (int i = 0; i < qSize; i++) q[offQ + i] = FromDouble<T>(qD[i]);
    }

    private static int BatchSize(int[] shape, int rank)
    {
        int n = 1;
        for (int i = 0; i < rank - 2; i++) n *= shape[i];
        return n;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ToDouble<T>(T v)
    {
        if (typeof(T) == typeof(float)) return Unsafe.As<T, float>(ref v);
        if (typeof(T) == typeof(double)) return Unsafe.As<T, double>(ref v);
        throw new NotSupportedException($"QR requires float or double, got {typeof(T).Name}.");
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
        throw new NotSupportedException($"QR requires float or double, got {typeof(T).Name}.");
    }
}
