using System;
using System.Buffers;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines.BlasManaged;

public static partial class BlasManaged
{
    /// <summary>
    /// Banded matrix-vector multiply: y = α·op(A)·x + β·y, where A is an m×n band
    /// matrix with <paramref name="kl"/> sub- and <paramref name="ku"/> super-diagonals,
    /// stored in the LAPACK band layout (lda ≥ kl+ku+1, column-major band: the logical
    /// element A(i,j) lives at a[j·lda + (ku - j + i)]). Drop-in for cblas_sgbmv/cblas_dgbmv.
    /// </summary>
    public static void Gbmv<T>(
        bool transA, int m, int n, int kl, int ku, T alpha,
        ReadOnlySpan<T> a, int lda,
        ReadOnlySpan<T> x, int incx, T beta,
        Span<T> y, int incy,
        in BlasOptions<T> options = default) where T : unmanaged
    {
        if (m <= 0 || n <= 0) return;
        if (kl < 0 || ku < 0)
            throw new ArgumentOutOfRangeException(nameof(kl), "kl and ku must be non-negative.");
        if (incx <= 0 || incy <= 0)
            throw new ArgumentOutOfRangeException(nameof(incx), "incx and incy must be positive.");
        if (lda < kl + ku + 1)
            throw new ArgumentOutOfRangeException(nameof(lda), "lda must be >= kl + ku + 1.");

        int lenX = transA ? m : n;   // length of x (column index range)
        int lenY = transA ? n : m;   // length of y (row index range)
        long needA = (long)lda * n;
        long needX = 1L + (long)(lenX - 1) * incx;
        long needY = 1L + (long)(lenY - 1) * incy;
        if (a.Length < needA)
            throw new ArgumentException("Span 'a' is too short for lda*n band storage.", nameof(a));
        if (x.Length < needX)
            throw new ArgumentException("Span 'x' is too short for the given length/incx.", nameof(x));
        if (y.Length < needY)
            throw new ArgumentException("Span 'y' is too short for the given length/incy.", nameof(y));

        var ops = MathHelper.GetNumericOperations<T>();

        // float/double take a typed band matvec (typed AXPY accumulation over the band +
        // typed β-scale); the generic INumericOperations path is kept for other types.
        if (typeof(T) == typeof(float))
        {
            GbmvFloat(transA, m, n, kl, ku, Unsafe.As<T, float>(ref alpha), MemoryMarshal.Cast<T, float>(a), lda,
                MemoryMarshal.Cast<T, float>(x), incx, Unsafe.As<T, float>(ref beta), MemoryMarshal.Cast<T, float>(y), incy, lenY);
            return;
        }
        if (typeof(T) == typeof(double))
        {
            GbmvDouble(transA, m, n, kl, ku, Unsafe.As<T, double>(ref alpha), MemoryMarshal.Cast<T, double>(a), lda,
                MemoryMarshal.Cast<T, double>(x), incx, Unsafe.As<T, double>(ref beta), MemoryMarshal.Cast<T, double>(y), incy, lenY);
            return;
        }

        // Scale y by beta.
        for (int o = 0; o < lenY; o++)
        {
            int yo = o * incy;
            y[yo] = ops.Multiply(beta, y[yo]);
        }

        if (!transA)
        {
            // y[i] += α · Σ_j A(i,j)·x[j], j over the band [max(0,i-kl), min(n-1,i+ku)].
            for (int i = 0; i < m; i++)
            {
                int jlo = Math.Max(0, i - kl);
                int jhi = Math.Min(n - 1, i + ku);
                T acc = ops.Zero;
                for (int j = jlo; j <= jhi; j++)
                {
                    T aval = a[j * lda + (ku - j + i)];
                    acc = ops.Add(acc, ops.Multiply(aval, x[j * incx]));
                }
                int yi = i * incy;
                y[yi] = ops.Add(y[yi], ops.Multiply(alpha, acc));
            }
        }
        else
        {
            // y[j] += α · Σ_i A(i,j)·x[i], i over the band [max(0,j-ku), min(m-1,j+kl)].
            for (int j = 0; j < n; j++)
            {
                int ilo = Math.Max(0, j - ku);
                int ihi = Math.Min(m - 1, j + kl);
                T acc = ops.Zero;
                for (int i = ilo; i <= ihi; i++)
                {
                    T aval = a[j * lda + (ku - j + i)];
                    acc = ops.Add(acc, ops.Multiply(aval, x[i * incx]));
                }
                int yj = j * incy;
                y[yj] = ops.Add(y[yj], ops.Multiply(alpha, acc));
            }
        }
    }

    [MethodImpl(Hot)]
    private static void GbmvFloat(
        bool transA, int m, int n, int kl, int ku, float alpha,
        ReadOnlySpan<float> a, int lda, ReadOnlySpan<float> x, int incx, float beta,
        Span<float> y, int incy, int lenY)
    {
        if (beta == 0f)
        {
            if (incy == 1) y.Slice(0, lenY).Clear();
            else for (int o = 0; o < lenY; o++) y[o * incy] = 0f;
        }
        else if (beta != 1f)
        {
            for (int o = 0; o < lenY; o++) y[o * incy] *= beta;
        }
        if (!transA)
        {
            // Column-major band layout: column j is contiguous in memory, so iterate by column j for cache locality!
            // Accumulate A·x column by column, then apply alpha once: pre-scaling x by alpha can underflow
            // a product that alpha·(A·x) represents. With alpha == 1 and unit stride, accumulate straight into y.
            float[]? rented = alpha == 1f && incy == 1 ? null : ArrayPool<float>.Shared.Rent(m);
            Span<float> acc = rented is null ? y.Slice(0, m) : rented.AsSpan(0, m);
            if (rented is not null) acc.Clear();
            try
            {
                for (int j = 0; j < n; j++)
                {
                    float xj = x[j * incx];
                    if (xj == 0f) continue;
                    int ilo = Math.Max(0, j - ku), ihi = Math.Min(m - 1, j + kl);
                    if (ihi < ilo) continue; // band column lies outside the m rows
                    int colOff = j * lda + (ku - j);
                    int len = ihi - ilo + 1;
                    var aCol = a.Slice(colOff + ilo, len);
                    var ySlice = acc.Slice(ilo, len);
                    int idx = 0;
#if NET5_0_OR_GREATER
                    if (System.Numerics.Vector.IsHardwareAccelerated && len >= System.Numerics.Vector<float>.Count)
                    {
                        int w = System.Numerics.Vector<float>.Count;
                        var vx = new System.Numerics.Vector<float>(xj);
                        for (; idx <= len - w; idx += w)
                            (new System.Numerics.Vector<float>(ySlice.Slice(idx)) + vx * new System.Numerics.Vector<float>(aCol.Slice(idx))).CopyTo(ySlice.Slice(idx));
                    }
#endif
                    for (; idx < len; idx++) ySlice[idx] += xj * aCol[idx];
                }
                if (rented is not null)
                {
                    for (int i = 0; i < m; i++) y[i * incy] += alpha * acc[i];
                }
            }
            finally
            {
                if (rented is not null) ArrayPool<float>.Shared.Return(rented);
            }
        }
        else
        {
            for (int j = 0; j < n; j++)
            {
                int ilo = Math.Max(0, j - ku), ihi = Math.Min(m - 1, j + kl);
                int colOff = j * lda + (ku - j);
                float acc = 0f;
                if (incx == 1 && ihi >= ilo)
                {
                    int len = ihi - ilo + 1;
                    var aCol = a.Slice(colOff + ilo, len);
                    var xSlice = x.Slice(ilo, len);
                    int idx = 0;
#if NET5_0_OR_GREATER
                    if (System.Numerics.Vector.IsHardwareAccelerated && len >= System.Numerics.Vector<float>.Count)
                    {
                        int w = System.Numerics.Vector<float>.Count;
                        var vacc = System.Numerics.Vector<float>.Zero;
                        for (; idx <= len - w; idx += w)
                            vacc += new System.Numerics.Vector<float>(aCol.Slice(idx)) * new System.Numerics.Vector<float>(xSlice.Slice(idx));
                        acc = System.Numerics.Vector.Dot(vacc, System.Numerics.Vector<float>.One);
                    }
#endif
                    for (; idx < len; idx++) acc += aCol[idx] * xSlice[idx];
                }
                else
                {
                    for (int i = ilo; i <= ihi; i++) acc += a[colOff + i] * x[i * incx];
                }
                y[j * incy] += alpha * acc;
            }
        }
    }

    [MethodImpl(Hot)]
    private static void GbmvDouble(
        bool transA, int m, int n, int kl, int ku, double alpha,
        ReadOnlySpan<double> a, int lda, ReadOnlySpan<double> x, int incx, double beta,
        Span<double> y, int incy, int lenY)
    {
        if (beta == 0.0)
        {
            if (incy == 1) y.Slice(0, lenY).Clear();
            else for (int o = 0; o < lenY; o++) y[o * incy] = 0.0;
        }
        else if (beta != 1.0)
        {
            for (int o = 0; o < lenY; o++) y[o * incy] *= beta;
        }
        if (!transA)
        {
            // Accumulate A·x column by column, then apply alpha once: pre-scaling x by alpha can underflow
            // a product that alpha·(A·x) represents. With alpha == 1 and unit stride, accumulate straight into y.
            double[]? rented = alpha == 1.0 && incy == 1 ? null : ArrayPool<double>.Shared.Rent(m);
            Span<double> acc = rented is null ? y.Slice(0, m) : rented.AsSpan(0, m);
            if (rented is not null) acc.Clear();
            try
            {
                for (int j = 0; j < n; j++)
                {
                    double xj = x[j * incx];
                    if (xj == 0.0) continue;
                    int ilo = Math.Max(0, j - ku), ihi = Math.Min(m - 1, j + kl);
                    if (ihi < ilo) continue; // band column lies outside the m rows
                    int colOff = j * lda + (ku - j);
                    int len = ihi - ilo + 1;
                    var aCol = a.Slice(colOff + ilo, len);
                    var ySlice = acc.Slice(ilo, len);
                    int idx = 0;
#if NET5_0_OR_GREATER
                    if (System.Numerics.Vector.IsHardwareAccelerated && len >= System.Numerics.Vector<double>.Count)
                    {
                        int w = System.Numerics.Vector<double>.Count;
                        var vx = new System.Numerics.Vector<double>(xj);
                        for (; idx <= len - w; idx += w)
                            (new System.Numerics.Vector<double>(ySlice.Slice(idx)) + vx * new System.Numerics.Vector<double>(aCol.Slice(idx))).CopyTo(ySlice.Slice(idx));
                    }
#endif
                    for (; idx < len; idx++) ySlice[idx] += xj * aCol[idx];
                }
                if (rented is not null)
                {
                    for (int i = 0; i < m; i++) y[i * incy] += alpha * acc[i];
                }
            }
            finally
            {
                if (rented is not null) ArrayPool<double>.Shared.Return(rented);
            }
        }
        else
        {
            for (int j = 0; j < n; j++)
            {
                int ilo = Math.Max(0, j - ku), ihi = Math.Min(m - 1, j + kl);
                int colOff = j * lda + (ku - j);
                double acc = 0.0;
                if (incx == 1 && ihi >= ilo)
                {
                    int len = ihi - ilo + 1;
                    var aCol = a.Slice(colOff + ilo, len);
                    var xSlice = x.Slice(ilo, len);
                    int idx = 0;
#if NET5_0_OR_GREATER
                    if (System.Numerics.Vector.IsHardwareAccelerated && len >= System.Numerics.Vector<double>.Count)
                    {
                        int w = System.Numerics.Vector<double>.Count;
                        var vacc = System.Numerics.Vector<double>.Zero;
                        for (; idx <= len - w; idx += w)
                            vacc += new System.Numerics.Vector<double>(aCol.Slice(idx)) * new System.Numerics.Vector<double>(xSlice.Slice(idx));
                        acc = System.Numerics.Vector.Dot(vacc, System.Numerics.Vector<double>.One);
                    }
#endif
                    for (; idx < len; idx++) acc += aCol[idx] * xSlice[idx];
                }
                else
                {
                    for (int i = ilo; i <= ihi; i++) acc += a[colOff + i] * x[i * incx];
                }
                y[j * incy] += alpha * acc;
            }
        }
    }
}
