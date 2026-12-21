using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.LinearAlgebra.Solvers;

/// <summary>
/// Iterative Krylov-subspace solvers — <see cref="Linalg.CG"/>, <see cref="Linalg.GMRES"/>,
/// <see cref="Linalg.BiCGSTAB"/>. PyTorch ships none of these; users reach for
/// scipy. This ships them as first-class tensor ops.
///
/// <para>All three accept an optional <paramref name="preconditioner"/> delegate
/// that must return <c>M⁻¹·r</c>. Left preconditioning only for this first pass.
/// Non-batched (2D / 1D inputs) for v1; batched Krylov solvers are a follow-up
/// because the restart/convergence policy needs per-batch state.</para>
/// </summary>
internal static class IterativeSolvers
{
    internal static Tensor<T> CG<T>(Tensor<T> a, Tensor<T> b,
        int maxIter, double tol, Func<Tensor<T>, Tensor<T>>? precond)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (a.Rank != 2 || a.Shape[0] != a.Shape[1]) throw new ArgumentException("CG needs a 2D square matrix.");
        if (b.Rank != 1) throw new ArgumentException("CG needs a 1D RHS.");
        int n = a.Shape[0];
        if (n == 0) return new Tensor<T>(new[] { 0 });

        using var aDLease = a.LeaseArray();
        var aD = aDLease.Array;
        using var bDLease = b.LeaseReadMemory();
        var bD = ReadOnlyKernelArray.Of(bDLease.Memory);

        double[] x = ArrayPool<double>.Shared.Rent(n);
        double[] r = Array.Empty<double>();
        double[] z = Array.Empty<double>();
        double[] p = Array.Empty<double>();
        double[] ap = Array.Empty<double>();
        try
        {
            r = ArrayPool<double>.Shared.Rent(n);
            z = ArrayPool<double>.Shared.Rent(n);
            p = ArrayPool<double>.Shared.Rent(n);
            ap = ArrayPool<double>.Shared.Rent(n);

            // Start at x = 0.
            Array.Clear(x, 0, n);
            for (int i = 0; i < n; i++) r[i] = ToDouble(bD[i]);
            if (precond is null) Array.Copy(r, z, n);
            else ApplyPrecondInto(precond, r, z, n);
            Array.Copy(z, p, n);

            double rzOld = Dot(r, z, n);
            double rrNorm0 = Math.Sqrt(Dot(r, r, n));

            for (int iter = 0; iter < maxIter; iter++)
            {
                MatVecInto(aD, p, ap, n);
                double pAp = Dot(p, ap, n);
                if (pAp == 0) break;
                double alpha = rzOld / pAp;

                for (int i = 0; i < n; i++) x[i] += alpha * p[i];
                for (int i = 0; i < n; i++) r[i] -= alpha * ap[i];
                if (Math.Sqrt(Dot(r, r, n)) / Math.Max(rrNorm0, 1e-30) < tol) break;

                if (precond is null) Array.Copy(r, z, n);
                else ApplyPrecondInto(precond, r, z, n);
                double rzNew = Dot(r, z, n);
                double beta = rzNew / rzOld;
                for (int i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
                rzOld = rzNew;
            }

            var result = new Tensor<T>(new[] { n });
            using var rdstLease = result.LeaseArray();
            var rdst = rdstLease.Array;
            for (int i = 0; i < n; i++) rdst[i] = FromDouble<T>(x[i]);
            return result;
        }
        finally
        {
            if (ap.Length > 0) ArrayPool<double>.Shared.Return(ap);
            if (p.Length > 0) ArrayPool<double>.Shared.Return(p);
            if (z.Length > 0) ArrayPool<double>.Shared.Return(z);
            if (r.Length > 0) ArrayPool<double>.Shared.Return(r);
            ArrayPool<double>.Shared.Return(x);
        }
    }

    internal static Tensor<T> GMRES<T>(Tensor<T> a, Tensor<T> b,
        int maxIter, int restart, double tol, Func<Tensor<T>, Tensor<T>>? precond)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (a.Rank != 2 || a.Shape[0] != a.Shape[1]) throw new ArgumentException("GMRES needs a 2D square matrix.");
        if (b.Rank != 1) throw new ArgumentException("GMRES needs a 1D RHS.");
        int n = a.Shape[0];
        if (n == 0) return new Tensor<T>(new[] { 0 });

        using var aDLease = a.LeaseArray();
        var aD = aDLease.Array;
        using var bDLease = b.LeaseArray();
        var bD = bDLease.Array;

        double rrNorm0 = 0;
        for (int i = 0; i < n; i++)
        {
            double bi = ToDouble(bD[i]);
            rrNorm0 += bi * bi;
        }
        rrNorm0 = Math.Sqrt(rrNorm0);
        if (rrNorm0 == 0) return new Tensor<T>(new[] { n });

        int maxM = Math.Max(1, Math.Min(restart, maxIter));
        double[] x = ArrayPool<double>.Shared.Rent(n);
        double[] r = Array.Empty<double>();
        double[] ax = Array.Empty<double>();
        double[] w = Array.Empty<double>();
        double[] vFlat = Array.Empty<double>();
        double[] hFlat = Array.Empty<double>();
        double[] g = Array.Empty<double>();
        double[] y = Array.Empty<double>();
        try
        {
            r = ArrayPool<double>.Shared.Rent(n);
            ax = ArrayPool<double>.Shared.Rent(n);
            w = ArrayPool<double>.Shared.Rent(n);
            int vCapVecs = Math.Min(maxM + 1, 2);
            vFlat = ArrayPool<double>.Shared.Rent(vCapVecs * n);
            Array.Clear(x, 0, n);

            int total = 0;
            while (total < maxIter)
            {
                // Residual r = b − A·x.
                MatVecInto(aD, x, ax, n);
                for (int i = 0; i < n; i++) r[i] = ToDouble(bD[i]) - ax[i];
                if (precond != null)
                {
                    ApplyPrecondInto(precond, r, w, n);
                    Array.Copy(w, r, n);
                }

                double beta = Math.Sqrt(Dot(r, r, n));
                if (beta / rrNorm0 < tol) break;

                // Arnoldi iteration up to `restart`. The Hessenberg workspace is sized only once a cycle needs it, so a
                // start that already meets the tolerance returns without it however large restart is.
                int m = Math.Min(restart, maxIter - total);
                if (hFlat.Length == 0)
                {
                    hFlat = ArrayPool<double>.Shared.Rent(checked((maxM + 1) * maxM));
                    g = ArrayPool<double>.Shared.Rent(checked(maxM + 1));
                    y = ArrayPool<double>.Shared.Rent(maxM);
                }
                for (int i = 0; i < n; i++) vFlat[i] = r[i] / beta;
                Array.Clear(hFlat, 0, (m + 1) * m);

                int actual = m;
                for (int j = 0; j < m; j++)
                {
                    MatVecOffsetInto(aD, vFlat, j * n, w, n);
                    if (precond != null)
                    {
                        ApplyPrecondInto(precond, w, ax, n);
                        Array.Copy(ax, w, n);
                    }
                    for (int i = 0; i <= j; i++)
                    {
                        int viOff = i * n;
                        double hij = DotOffset(vFlat, viOff, w, n);
                        hFlat[i * m + j] = hij;
                        for (int k = 0; k < n; k++) w[k] -= hij * vFlat[viOff + k];
                    }
                    double hNext = Math.Sqrt(Dot(w, w, n));
                    hFlat[(j + 1) * m + j] = hNext;
                    if (hNext < 1e-14) { actual = j + 1; break; }
                    if (j + 1 >= vCapVecs)
                    {
                        int newCap = Math.Min(maxM + 1, Math.Max(j + 2, vCapVecs * 2));
                        double[] grown = ArrayPool<double>.Shared.Rent(checked(newCap * n));
                        Array.Copy(vFlat, grown, (j + 1) * n);
                        ArrayPool<double>.Shared.Return(vFlat);
                        vFlat = grown;
                        vCapVecs = newCap;
                    }
                    int vNextOff = (j + 1) * n;
                    double invH = 1.0 / hNext;
                    for (int k = 0; k < n; k++) vFlat[vNextOff + k] = w[k] * invH;
                }

                // Solve least-squares min || β·e1 − H·y || via Givens-based QR on the small Hessenberg.
                SolveLeastSquaresHessenbergInPlace(hFlat, m, beta, actual, g, y);
                for (int j = 0; j < actual; j++)
                {
                    double yj = y[j];
                    int vjOff = j * n;
                    for (int i = 0; i < n; i++) x[i] += yj * vFlat[vjOff + i];
                }

                total += actual;
                double newResid = Residual(aD, x, bD, n);
                if (newResid / rrNorm0 < tol) break;
            }

            var result = new Tensor<T>(new[] { n });
            using var rdstLease = result.LeaseArray();
            var rdst = rdstLease.Array;
            for (int i = 0; i < n; i++) rdst[i] = FromDouble<T>(x[i]);
            return result;
        }
        finally
        {
            if (y.Length > 0) ArrayPool<double>.Shared.Return(y);
            if (g.Length > 0) ArrayPool<double>.Shared.Return(g);
            if (hFlat.Length > 0) ArrayPool<double>.Shared.Return(hFlat);
            if (vFlat.Length > 0) ArrayPool<double>.Shared.Return(vFlat);
            if (w.Length > 0) ArrayPool<double>.Shared.Return(w);
            if (ax.Length > 0) ArrayPool<double>.Shared.Return(ax);
            if (r.Length > 0) ArrayPool<double>.Shared.Return(r);
            ArrayPool<double>.Shared.Return(x);
        }
    }

    internal static Tensor<T> BiCGSTAB<T>(Tensor<T> a, Tensor<T> b,
        int maxIter, double tol, Func<Tensor<T>, Tensor<T>>? precond)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        if (a.Rank != 2 || a.Shape[0] != a.Shape[1]) throw new ArgumentException("BiCGSTAB needs a 2D square matrix.");
        if (b.Rank != 1) throw new ArgumentException("BiCGSTAB needs a 1D RHS.");
        int n = a.Shape[0];
        if (n == 0) return new Tensor<T>(new[] { 0 });

        using var aDLease = a.LeaseArray();
        var aD = aDLease.Array;
        using var bDLease = b.LeaseReadMemory();
        var bD = ReadOnlyKernelArray.Of(bDLease.Memory);

        double[] x = ArrayPool<double>.Shared.Rent(n);
        double[] r = Array.Empty<double>();
        double[] rHat = Array.Empty<double>();
        double[] p = Array.Empty<double>();
        double[] v = Array.Empty<double>();
        double[] s = Array.Empty<double>();
        double[] t = Array.Empty<double>();
        double[] pHatBuf = Array.Empty<double>();
        double[] sHatBuf = Array.Empty<double>();
        try
        {
            r = ArrayPool<double>.Shared.Rent(n);
            rHat = ArrayPool<double>.Shared.Rent(n);
            p = ArrayPool<double>.Shared.Rent(n);
            v = ArrayPool<double>.Shared.Rent(n);
            s = ArrayPool<double>.Shared.Rent(n);
            t = ArrayPool<double>.Shared.Rent(n);
            if (precond is not null)
            {
                pHatBuf = ArrayPool<double>.Shared.Rent(n);
                sHatBuf = ArrayPool<double>.Shared.Rent(n);
            }

            Array.Clear(x, 0, n);
            Array.Clear(p, 0, n);
            Array.Clear(v, 0, n);
            for (int i = 0; i < n; i++) r[i] = ToDouble(bD[i]);
            Array.Copy(r, rHat, n);
            double rho = 1, alpha = 1, omega = 1;
            double rrNorm0 = Math.Sqrt(Dot(r, r, n));
            if (rrNorm0 == 0) return new Tensor<T>(new[] { n });

            for (int iter = 0; iter < maxIter; iter++)
            {
                double rhoNew = Dot(rHat, r, n);
                if (rhoNew == 0) break;
                double beta = (rhoNew / rho) * (alpha / omega);
                for (int i = 0; i < n; i++) p[i] = r[i] + beta * (p[i] - omega * v[i]);

                double[] pHat;
                if (precond is null) pHat = p;
                else
                {
                    ApplyPrecondInto(precond, p, pHatBuf, n);
                    pHat = pHatBuf;
                }
                MatVecInto(aD, pHat, v, n);
                alpha = rhoNew / Dot(rHat, v, n);

                for (int i = 0; i < n; i++) s[i] = r[i] - alpha * v[i];
                if (Math.Sqrt(Dot(s, s, n)) / rrNorm0 < tol)
                {
                    for (int i = 0; i < n; i++) x[i] += alpha * pHat[i];
                    break;
                }

                double[] sHat;
                if (precond is null) sHat = s;
                else
                {
                    ApplyPrecondInto(precond, s, sHatBuf, n);
                    sHat = sHatBuf;
                }
                MatVecInto(aD, sHat, t, n);
                double tt = Dot(t, t, n);
                // Breakdown check: if t is (nearly) the zero vector, ω is undefined
                // and the algorithm has stagnated. Accept the current x (which
                // already includes the α·p̂ update below for the Bi-step pass)
                // and exit rather than producing NaN/Inf.
                if (tt < double.Epsilon)
                {
                    for (int i = 0; i < n; i++) x[i] += alpha * pHat[i];
                    break;
                }
                omega = Dot(t, s, n) / tt;
                for (int i = 0; i < n; i++) x[i] += alpha * pHat[i] + omega * sHat[i];
                for (int i = 0; i < n; i++) r[i] = s[i] - omega * t[i];
                if (Math.Sqrt(Dot(r, r, n)) / rrNorm0 < tol) break;
                rho = rhoNew;
            }

            var result = new Tensor<T>(new[] { n });
            using var rdstLease = result.LeaseArray();
            var rdst = rdstLease.Array;
            for (int i = 0; i < n; i++) rdst[i] = FromDouble<T>(x[i]);
            return result;
        }
        finally
        {
            if (sHatBuf.Length > 0) ArrayPool<double>.Shared.Return(sHatBuf);
            if (pHatBuf.Length > 0) ArrayPool<double>.Shared.Return(pHatBuf);
            if (t.Length > 0) ArrayPool<double>.Shared.Return(t);
            if (s.Length > 0) ArrayPool<double>.Shared.Return(s);
            if (v.Length > 0) ArrayPool<double>.Shared.Return(v);
            if (p.Length > 0) ArrayPool<double>.Shared.Return(p);
            if (rHat.Length > 0) ArrayPool<double>.Shared.Return(rHat);
            if (r.Length > 0) ArrayPool<double>.Shared.Return(r);
            ArrayPool<double>.Shared.Return(x);
        }
    }

    // ── Kernel helpers ──────────────────────────────────────────────────────

    private static void MatVecInto<T>(T[] a, double[] x, double[] dst, int n)
    {
        for (int i = 0; i < n; i++)
        {
            double s = 0;
            int row = i * n;
            for (int j = 0; j < n; j++) s += ToDouble(a[row + j]) * x[j];
            dst[i] = s;
        }
    }

    private static void MatVecOffsetInto<T>(T[] a, double[] xFlat, int xOff, double[] dst, int n)
    {
        for (int i = 0; i < n; i++)
        {
            double s = 0;
            int row = i * n;
            for (int j = 0; j < n; j++) s += ToDouble(a[row + j]) * xFlat[xOff + j];
            dst[i] = s;
        }
    }

    private static double Dot(double[] a, double[] b, int n)
    {
        double s = 0;
        for (int i = 0; i < n; i++) s += a[i] * b[i];
        return s;
    }

    private static double DotOffset(double[] aFlat, int aOff, double[] b, int n)
    {
        double s = 0;
        for (int i = 0; i < n; i++) s += aFlat[aOff + i] * b[i];
        return s;
    }

    private static double Residual<T>(T[] a, double[] x, T[] b, int n)
    {
        double s = 0;
        for (int i = 0; i < n; i++)
        {
            double ax = 0;
            int row = i * n;
            for (int j = 0; j < n; j++) ax += ToDouble(a[row + j]) * x[j];
            double d = ToDouble(b[i]) - ax;
            s += d * d;
        }
        return Math.Sqrt(s);
    }

    private static void SolveLeastSquaresHessenbergInPlace(
        double[] h, int hCols, double beta, int m, double[] g, double[] y)
    {
        // Givens QR in-place on the (m+1) × m Hessenberg stored in row-major stride hCols, then back-solve for y.
        Array.Clear(g, 0, m + 1);
        g[0] = beta;
        for (int k = 0; k < m; k++)
        {
            double a = h[k * hCols + k], b = h[(k + 1) * hCols + k];
            double r = Math.Sqrt(a * a + b * b);
            if (r == 0) continue;
            double cs = a / r;
            double ss = b / r;
            int rowK = k * hCols;
            int rowK1 = (k + 1) * hCols;
            for (int j = k; j < m; j++)
            {
                double hkj = h[rowK + j];
                double hk1j = h[rowK1 + j];
                h[rowK + j] = cs * hkj + ss * hk1j;
                h[rowK1 + j] = -ss * hkj + cs * hk1j;
            }
            double g1 = cs * g[k] + ss * g[k + 1];
            double g2 = -ss * g[k] + cs * g[k + 1];
            g[k] = g1;
            g[k + 1] = g2;
        }
        for (int i = m - 1; i >= 0; i--)
        {
            double s = g[i];
            int rowI = i * hCols;
            for (int j = i + 1; j < m; j++) s -= h[rowI + j] * y[j];
            double diag = h[rowI + i];
            y[i] = diag == 0 ? 0 : s / diag;
        }
    }

    private static void ApplyPrecondInto<T>(Func<Tensor<T>, Tensor<T>> precond, double[] v, double[] dst, int n)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var input = new Tensor<T>(new[] { n });
        using var idLease = input.LeaseArray();
        var id = idLease.Array;
        for (int i = 0; i < n; i++) id[i] = FromDouble<T>(v[i]);
        var result = precond(input);
        using var rdLease = result.LeaseReadMemory();
        var rd = ReadOnlyKernelArray.Of(rdLease.Memory);
        for (int i = 0; i < n; i++) dst[i] = ToDouble(rd[i]);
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
