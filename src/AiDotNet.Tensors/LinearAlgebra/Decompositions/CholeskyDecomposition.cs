using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Decompositions;

/// <summary>
/// Cholesky factorization of a symmetric positive-definite matrix —
/// <c>A = L·Lᵀ</c> (or <c>A = Uᵀ·U</c>). Managed right-looking implementation;
/// native LAPACK <c>?potrf</c> is the stubbed fallback tier.
/// </summary>
internal static class CholeskyDecomposition
{
    /// <summary>
    /// Computes the Cholesky factor. Returns <c>Info[b] == 0</c> on success;
    /// a positive value <c>k</c> indicates the leading minor of order k was not
    /// positive definite (the factorization was aborted at that minor).
    /// </summary>
    internal static (Tensor<T> Factor, Tensor<int> Info) Compute<T>(Tensor<T> input, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (input.Rank < 2) throw new ArgumentException("Cholesky requires at least a 2D tensor.", nameof(input));

        int rank = input.Rank;
        int n = input.Shape[rank - 1];
        if (input.Shape[rank - 2] != n)
            throw new ArgumentException("Cholesky requires a square matrix.", nameof(input));

        var factor = new Tensor<T>((int[])input._shape.Clone());
        Array.Copy(ReadOnlyKernelArray.Of(input.ReadFlattened()), factor.GetDataArray(), input.Length);

        var infoShape = new int[Math.Max(rank - 2, 1)];
        if (rank > 2)
        {
            for (int i = 0; i < rank - 2; i++) infoShape[i] = input._shape[i];
        }
        else
        {
            infoShape[0] = 1;
        }
        var info = new Tensor<int>(infoShape);

        int batch = BatchSize(input._shape, rank);
        using var fDataLease = factor.LeaseArray();
        var fData = fDataLease.Array;
        using var iDataLease = info.LeaseArray();
        var iData = iDataLease.Array;
        int matStride = n * n;

        for (int b = 0; b < batch; b++)
        {
            int status = FactorSingle(fData, b * matStride, n, upper);
            iData[b] = status;
            // Zero out the opposite triangle for a clean factor view.
            ZeroOpposite(fData, b * matStride, n, upper);
        }

        return (factor, info);
    }

    /// <summary>Solves <c>A·X = B</c> via Cholesky (assumes <paramref name="factor"/> is L or U as stored).</summary>
    internal static Tensor<T> Solve<T>(Tensor<T> factor, Tensor<T> b, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // A = L·Lᵀ  ⇒  solve L·y = b, then Lᵀ·x = y.
        var y = Solvers.LinearSolvers.SolveTriangularInternal(factor, b, upper: upper, transpose: upper, unitDiagonal: false);
        return Solvers.LinearSolvers.SolveTriangularInternal(factor, y, upper: upper, transpose: !upper, unitDiagonal: false);
    }

    // ── Kernels ─────────────────────────────────────────────────────────────

    private static int FactorSingle<T>(T[] a, int off, int n, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        // Try native tier — stubbed false today but dispatches both fp32 and fp64.
        if (LapackProvider.HasLapack)
        {
            if (typeof(T) == typeof(float))
            {
                var span = new Span<T>(a, off, n * n);
                if (LapackProvider.TryPotrf(upper, n,
                    System.Runtime.InteropServices.MemoryMarshal.Cast<T, float>(span), n, out int info))
                    return info;
            }
            else if (typeof(T) == typeof(double))
            {
                var span = new Span<T>(a, off, n * n);
                if (LapackProvider.TryPotrf(upper, n,
                    System.Runtime.InteropServices.MemoryMarshal.Cast<T, double>(span), n, out int info))
                    return info;
            }
        }

        // decimal / Half / BFloat16: the same right-looking algorithm carried out in T.
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double))
            return GenericLinalg<T>.CholeskyFactor(a, off, n, upper);

        // Large matrices: blocked right-looking factorization, so the O(n^3) work runs in the GEMM core.
        if (n >= 2 * FactorBlock)
        {
            // float: the blocked Schur updates round in float, so a pivot that is positive only by less than a float
            // ulp of the diagonal can come out zero. Keep the input to retry such a failure with the loop below, which
            // accumulates in double; a genuinely indefinite matrix fails there too and reports the same minor.
            T[]? original = typeof(T) == typeof(float) ? ArrayPool<T>.Shared.Rent(n * n) : null;
            try
            {
                if (original is not null) Array.Copy(a, off, original, 0, n * n);
                if (upper) TransposeInPlace(a, off, n);
                int blockedStatus = FactorBlockedLower(a, off, n);
                if (upper) TransposeInPlace(a, off, n);
                if (blockedStatus == 0 || original is null) return blockedStatus;
                Array.Copy(original, 0, a, off, n * n);
            }
            finally
            {
                if (original is not null) ArrayPool<T>.Shared.Return(original);
            }
        }

        // Managed right-looking Cholesky. Fails gracefully: returns k+1 when the
        // leading minor of order k+1 is not positive definite.
        if (upper)
        {
            for (int j = 0; j < n; j++)
            {
                double diag = ToDouble(a[off + j * n + j]);
                for (int k = 0; k < j; k++)
                    diag -= ToDouble(a[off + k * n + j]) * ToDouble(a[off + k * n + j]);
                if (diag <= 0.0) return j + 1;
                double sqrtDiag = Math.Sqrt(diag);
                a[off + j * n + j] = FromDouble<T>(sqrtDiag);
                for (int i = j + 1; i < n; i++)
                {
                    double sum = ToDouble(a[off + j * n + i]);
                    for (int k = 0; k < j; k++)
                        sum -= ToDouble(a[off + k * n + i]) * ToDouble(a[off + k * n + j]);
                    a[off + j * n + i] = FromDouble<T>(sum / sqrtDiag);
                }
            }
        }
        else
        {
            for (int j = 0; j < n; j++)
            {
                double diag = ToDouble(a[off + j * n + j]);
                for (int k = 0; k < j; k++)
                    diag -= ToDouble(a[off + j * n + k]) * ToDouble(a[off + j * n + k]);
                if (diag <= 0.0) return j + 1;
                double sqrtDiag = Math.Sqrt(diag);
                a[off + j * n + j] = FromDouble<T>(sqrtDiag);
                for (int i = j + 1; i < n; i++)
                {
                    double sum = ToDouble(a[off + i * n + j]);
                    for (int k = 0; k < j; k++)
                        sum -= ToDouble(a[off + i * n + k]) * ToDouble(a[off + j * n + k]);
                    a[off + i * n + j] = FromDouble<T>(sum / sqrtDiag);
                }
            }
        }
        return 0;
    }

    // Width of the diagonal blocks of the blocked factorization.
    private const int FactorBlock = 64;

    /// <summary>
    /// Lower factorization A = L·Lᵀ in blocks of <see cref="FactorBlock"/> columns: factor the diagonal block
    /// unblocked, solve the panel below it (L21 = A21·L11⁻ᵀ, a right triangular solve) and subtract L21·L21ᵀ from the
    /// trailing matrix (a symmetric rank-b update). Reads only the lower triangle. Returns 0, or k+1 when the leading
    /// minor of order k+1 is not positive definite.
    /// </summary>
    private static int FactorBlockedLower<T>(T[] a, int off, int n)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var ops = MathHelper.GetNumericOperations<T>();
        T one = ops.One, minusOne = ops.Negate(one);
        int panelLen = (n - FactorBlock) * FactorBlock;
        var panel = ArrayPool<T>.Shared.Rent(panelLen);
        // float/double: the panel solve is a GEMM against the diagonal block's inverse (LAPACK-style recursive inverse,
        // ~b³/3 flops), not a triangular solve whose scalar diagonal kernels dominated the factorization.
        bool gemmSolve = typeof(T) == typeof(float) || typeof(T) == typeof(double);
        T[]? diagonalInverse = gemmSolve ? ArrayPool<T>.Shared.Rent(FactorBlock * FactorBlock) : null;
        T[]? solved = gemmSolve ? ArrayPool<T>.Shared.Rent(panelLen) : null;
        try
        {
            for (int k0 = 0; k0 < n; k0 += FactorBlock)
            {
                int b = Math.Min(FactorBlock, n - k0);
                int status = FactorLowerBlock(a, off, n, k0, b);
                if (status != 0) return k0 + status;
                int r = n - k0 - b;
                if (r == 0) break;

                // The panel is copied out so the solve and the update work on a contiguous r×b block.
                for (int i = 0; i < r; i++)
                    Array.Copy(a, off + (k0 + b + i) * n + k0, panel, i * b, b);
                var diagonal = new ReadOnlySpan<T>(a, off + k0 * n + k0, (b - 1) * n + b);
                var result = panel;
                if (gemmSolve && diagonalInverse is not null && solved is not null)
                {
                    // L21 = A21·L11⁻ᵀ
                    Array.Clear(diagonalInverse, 0, b * b);
                    Linalg.InvertLowerTriangular(diagonal, n, new Span<T>(diagonalInverse, 0, b * b), b, b);
                    BlasManaged.Gemm<T>(new ReadOnlySpan<T>(panel, 0, r * b), b, false, new ReadOnlySpan<T>(diagonalInverse, 0, b * b), b,
                        true, new Span<T>(solved, 0, r * b), b, r, b, b);
                    result = solved;
                }
                else
                {
                    BlasManaged.Trsm(Side.Right, Uplo.Lower, true, Diag.NonUnit, r, b, one, diagonal, n, new Span<T>(panel, 0, r * b), b);
                }
                for (int i = 0; i < r; i++)
                    Array.Copy(result, i * b, a, off + (k0 + b + i) * n + k0, b);

                int trailing = off + (k0 + b) * n + k0 + b;
                BlasManaged.Syrk(Uplo.Lower, false, r, b, minusOne, new ReadOnlySpan<T>(result, 0, r * b), b, one,
                    new Span<T>(a, trailing, (r - 1) * n + r), n);
            }
            return 0;
        }
        finally
        {
            ArrayPool<T>.Shared.Return(panel);
            if (diagonalInverse is not null) ArrayPool<T>.Shared.Return(diagonalInverse);
            if (solved is not null) ArrayPool<T>.Shared.Return(solved);
        }
    }

    // Unblocked lower factorization of the b×b diagonal block at (k0, k0) of the n×n matrix at off.
    private static int FactorLowerBlock<T>(T[] a, int off, int n, int k0, int b)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        int origin = off + k0 * n + k0;
        for (int j = 0; j < b; j++)
        {
            int rowJ = origin + j * n;
            double diag = ToDouble(a[rowJ + j]);
            for (int k = 0; k < j; k++)
            {
                double l = ToDouble(a[rowJ + k]);
                diag -= l * l;
            }
            if (diag <= 0.0) return j + 1;
            double sqrtDiag = Math.Sqrt(diag);
            a[rowJ + j] = FromDouble<T>(sqrtDiag);
            for (int i = j + 1; i < b; i++)
            {
                int rowI = origin + i * n;
                double sum = ToDouble(a[rowI + j]);
                for (int k = 0; k < j; k++)
                    sum -= ToDouble(a[rowI + k]) * ToDouble(a[rowJ + k]);
                a[rowI + j] = FromDouble<T>(sum / sqrtDiag);
            }
        }
        return 0;
    }

    private static void TransposeInPlace<T>(T[] a, int off, int n)
    {
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                (a[off + i * n + j], a[off + j * n + i]) = (a[off + j * n + i], a[off + i * n + j]);
    }

    private static void ZeroOpposite<T>(T[] a, int off, int n, bool upper)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        T zero = default;
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                if (upper ? i > j : i < j)
                    a[off + i * n + j] = zero;
            }
        }
    }

    // ── Helpers ─────────────────────────────────────────────────────────────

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
        throw new NotSupportedException($"Cholesky requires float or double, got {typeof(T).Name}.");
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
        throw new NotSupportedException($"Cholesky requires float or double, got {typeof(T).Name}.");
    }
}
