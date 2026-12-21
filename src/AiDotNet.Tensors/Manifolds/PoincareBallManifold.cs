using System;
using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Manifolds;

/// <summary>
/// Provides core operations for the Poincare ball model of hyperbolic space.
/// </summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
public sealed class PoincareBallManifold<T>
{
    private readonly INumericOperations<T> _ops;
    private readonly T _epsilon;
    private readonly double _curvatureD;
    private readonly double _sqrtCurvatureD;

    public T Curvature { get; }

    public PoincareBallManifold()
    {
        _ops = MathHelper.GetNumericOperations<T>();
        Curvature = _ops.FromDouble(1.0);
        _epsilon = _ops.FromDouble(1e-12);
        _curvatureD = 1.0;
        _sqrtCurvatureD = 1.0;
        ValidateCurvature();
    }

    public PoincareBallManifold(T curvature)
    {
        _ops = MathHelper.GetNumericOperations<T>();
        Curvature = curvature;
        _epsilon = _ops.FromDouble(1e-12);
        _curvatureD = _ops.ToDouble(curvature);
        ValidateCurvature();
        _sqrtCurvatureD = Math.Sqrt(_curvatureD);
    }

    public Vector<T> MobiusAdd(Vector<T> x, Vector<T> y)
    {
        EnsureSameLength(x, y);
        if (typeof(T) == typeof(float)) return MobiusAddFloat(x, y);
        if (typeof(T) == typeof(double)) return MobiusAddDouble(x, y);

        T x2 = Dot(x, x);
        T y2 = Dot(y, y);
        T xy = Dot(x, y);
        T two = _ops.FromDouble(2.0);

        T cxy2 = _ops.Multiply(two, _ops.Multiply(Curvature, xy));
        T numeratorScaleX = _ops.Add(_ops.Add(_ops.One, cxy2), _ops.Multiply(Curvature, y2));
        T numeratorScaleY = _ops.Subtract(_ops.One, _ops.Multiply(Curvature, x2));
        T denom = _ops.Add(_ops.One, _ops.Add(cxy2, _ops.Multiply(_ops.Multiply(Curvature, Curvature), _ops.Multiply(x2, y2))));

        denom = SafeDenominator(denom);
        var numerator = Add(Scale(x, numeratorScaleX), Scale(y, numeratorScaleY));
        return Scale(numerator, _ops.Divide(_ops.One, denom));
    }

    public Vector<T> ExpMap(Vector<T> tangent, Vector<T> basePoint)
    {
        EnsureSameLength(tangent, basePoint);
        if (typeof(T) == typeof(float)) return ExpMapFloat(tangent, basePoint);
        if (typeof(T) == typeof(double)) return ExpMapDouble(tangent, basePoint);

        T norm = Norm(tangent);
        if (_ops.Equals(norm, _ops.Zero))
            return basePoint;

        T sqrtC = _ops.Sqrt(Curvature);
        T lambda = Lambda(basePoint);
        T scaledNorm = _ops.Divide(_ops.Multiply(_ops.Multiply(sqrtC, lambda), norm), _ops.FromDouble(2.0));
        double tanhArg = Convert.ToDouble(scaledNorm);
        T tanh = _ops.FromDouble(Math.Tanh(tanhArg));
        T scale = _ops.Divide(tanh, _ops.Multiply(sqrtC, norm));

        var direction = Scale(tangent, scale);
        return MobiusAdd(basePoint, direction);
    }

    public Vector<T> LogMap(Vector<T> point, Vector<T> basePoint)
    {
        EnsureSameLength(point, basePoint);
        if (typeof(T) == typeof(float)) return LogMapFloat(point, basePoint);
        if (typeof(T) == typeof(double)) return LogMapDouble(point, basePoint);

        var diff = MobiusAdd(Negate(basePoint), point);
        T norm = Norm(diff);
        if (_ops.Equals(norm, _ops.Zero))
            return CreateZeroVector(point.Length);

        T sqrtC = _ops.Sqrt(Curvature);
        T lambda = Lambda(basePoint);
        T arg = _ops.Multiply(sqrtC, norm);
        // Clamp to valid atanh domain: |arg| < 1
        double argDouble = Convert.ToDouble(arg);
        double maxArg = 1.0 - 1e-10;
        argDouble = Math.Max(-maxArg, Math.Min(maxArg, argDouble));
        double atanh = MathHelper.Atanh(argDouble);
        T factor = _ops.Divide(_ops.Multiply(_ops.FromDouble(2.0), _ops.FromDouble(atanh)), _ops.Multiply(sqrtC, lambda));
        T scale = _ops.Divide(factor, norm);
        return Scale(diff, scale);
    }

    public T Distance(Vector<T> x, Vector<T> y)
    {
        EnsureSameLength(x, y);
        if (typeof(T) == typeof(float)) return DistanceFloat(x, y);
        if (typeof(T) == typeof(double)) return DistanceDouble(x, y);
        var diff = MobiusAdd(Negate(x), y);
        T norm = Norm(diff);
        T sqrtC = _ops.Sqrt(Curvature);
        // Clamp to valid atanh domain: |arg| < 1
        double argDouble = Convert.ToDouble(_ops.Multiply(sqrtC, norm));
        double maxArg = 1.0 - 1e-10;
        argDouble = Math.Max(-maxArg, Math.Min(maxArg, argDouble));
        double atanh = MathHelper.Atanh(argDouble);
        T factor = _ops.Multiply(_ops.FromDouble(2.0), _ops.FromDouble(atanh));
        return _ops.Divide(factor, sqrtC);
    }

    public Vector<T> ParallelTransport(Vector<T> x, Vector<T> y, Vector<T> v)
    {
        EnsureSameLength(x, y);
        EnsureSameLength(x, v);
        if (typeof(T) == typeof(float)) return ParallelTransportFloat(x, y, v);
        if (typeof(T) == typeof(double)) return ParallelTransportDouble(x, y, v);

        var gyr = Gyration(y, Negate(x), v);
        T lambdaX = Lambda(x);
        T lambdaY = Lambda(y);
        T scale = _ops.Divide(lambdaX, lambdaY);
        return Scale(gyr, scale);
    }

    private Vector<T> Gyration(Vector<T> a, Vector<T> b, Vector<T> v)
    {
        var ab = MobiusAdd(a, b);
        var bv = MobiusAdd(b, v);
        var abv = MobiusAdd(a, bv);
        return MobiusAdd(abv, Negate(ab));
    }

    private T Lambda(Vector<T> x)
    {
        T x2 = Dot(x, x);
        T denom = _ops.Subtract(_ops.One, _ops.Multiply(Curvature, x2));
        denom = SafeDenominator(denom);
        return _ops.Divide(_ops.FromDouble(2.0), denom);
    }

    private T Dot(Vector<T> a, Vector<T> b)
    {
        EnsureSameLength(a, b);
        return _ops.Dot(a.AsSpan(), b.AsSpan());
    }

    private T Norm(Vector<T> v)
    {
        return _ops.Sqrt(Dot(v, v));
    }

    private Vector<T> Add(Vector<T> a, Vector<T> b)
    {
        EnsureSameLength(a, b);
        var result = new T[a.Length];
        using var aKeep1 = new KeepAliveScope(a);
        using var bKeep1 = new KeepAliveScope(b);
        _ops.Add(a.AsSpanUnmarked(), b.AsSpanUnmarked(), result);
        return new Vector<T>(result);
    }

    private Vector<T> Scale(Vector<T> v, T scalar)
    {
        var result = new T[v.Length];
        using var vKeep1 = new KeepAliveScope(v);
        _ops.MultiplyScalar(v.AsSpanUnmarked(), scalar, result);
        return new Vector<T>(result);
    }

    private Vector<T> Negate(Vector<T> v)
    {
        var result = new T[v.Length];
        using var vKeep2 = new KeepAliveScope(v);
        _ops.Negate(v.AsSpanUnmarked(), result);
        return new Vector<T>(result);
    }

    private Vector<T> CreateZeroVector(int length)
    {
        var data = new T[length];
        _ops.Fill(data, _ops.Zero);
        return new Vector<T>(data);
    }

    private T SafeDenominator(T value)
    {
        if (_ops.GreaterThan(_ops.Abs(value), _epsilon))
            return value;

        return _ops.GreaterThanOrEquals(value, _ops.Zero) ? _epsilon : _ops.Negate(_epsilon);
    }

    private void EnsureSameLength(Vector<T> a, Vector<T> b)
    {
        if (a.Length != b.Length)
            throw new ArgumentException("Vectors must have the same length.");
    }

    private void ValidateCurvature()
    {
        if (_curvatureD <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(Curvature), "Curvature must be positive.");
    }

    private static double SafeDenomD(double v) => Math.Abs(v) > 1e-12 ? v : (v >= 0.0 ? 1e-12 : -1e-12);

    private static void MobiusAddD(ReadOnlySpan<double> x, ReadOnlySpan<double> y, Span<double> dst, double c)
    {
        int n = x.Length;
        double x2 = 0.0, y2 = 0.0, xy = 0.0;
        for (int i = 0; i < n; i++) { double xi = x[i], yi = y[i]; x2 += xi * xi; y2 += yi * yi; xy += xi * yi; }
        double cxy2 = 2.0 * c * xy;
        double invDenom = 1.0 / SafeDenomD(1.0 + cxy2 + c * c * x2 * y2);
        double sx = (1.0 + cxy2 + c * y2) * invDenom;
        double sy = (1.0 - c * x2) * invDenom;
        for (int i = 0; i < n; i++) dst[i] = sx * x[i] + sy * y[i];
    }

    private Vector<T> MobiusAddFloat(Vector<T> x, Vector<T> y)
    {
        var xs = ((Vector<float>)(object)x).AsSpan();
        var ys = ((Vector<float>)(object)y).AsSpan();
        int n = xs.Length;
        double c = _curvatureD;
        double x2 = 0.0, y2 = 0.0, xy = 0.0;
        for (int i = 0; i < n; i++) { double xi = xs[i], yi = ys[i]; x2 += xi * xi; y2 += yi * yi; xy += xi * yi; }
        double cxy2 = 2.0 * c * xy;
        double invDenom = 1.0 / SafeDenomD(1.0 + cxy2 + c * c * x2 * y2);
        double sx = (1.0 + cxy2 + c * y2) * invDenom;
        double sy = (1.0 - c * x2) * invDenom;
        var res = new float[n];
        for (int i = 0; i < n; i++) res[i] = (float)(sx * xs[i] + sy * ys[i]);
        return (Vector<T>)(object)new Vector<float>(res);
    }

    private Vector<T> MobiusAddDouble(Vector<T> x, Vector<T> y)
    {
        var xs = ((Vector<double>)(object)x).AsSpan();
        var ys = ((Vector<double>)(object)y).AsSpan();
        var res = new double[xs.Length];
        MobiusAddD(xs, ys, res, _curvatureD);
        return (Vector<T>)(object)new Vector<double>(res);
    }

    private Vector<T> ExpMapFloat(Vector<T> tangent, Vector<T> basePoint)
    {
        var ts = ((Vector<float>)(object)tangent).AsSpan();
        var bs = ((Vector<float>)(object)basePoint).AsSpan();
        int n = ts.Length;
        double t2 = 0.0, b2 = 0.0, bt = 0.0;
        for (int i = 0; i < n; i++) { double ti = ts[i], bi = bs[i]; t2 += ti * ti; b2 += bi * bi; bt += bi * ti; }
        double norm = Math.Sqrt(t2);
        if (norm == 0.0) return basePoint;
        double c = _curvatureD, sqrtC = _sqrtCurvatureD;
        double lambda = 2.0 / SafeDenomD(1.0 - c * b2);
        double dScale = Math.Tanh(0.5 * sqrtC * lambda * norm) / (sqrtC * norm);
        double d2 = t2 * dScale * dScale;
        double bd = bt * dScale;
        double cbd2 = 2.0 * c * bd;
        double invDenom = 1.0 / SafeDenomD(1.0 + cbd2 + c * c * b2 * d2);
        double sb = (1.0 + cbd2 + c * d2) * invDenom;
        double st = (1.0 - c * b2) * dScale * invDenom;
        var res = new float[n];
        for (int i = 0; i < n; i++) res[i] = (float)(sb * bs[i] + st * ts[i]);
        return (Vector<T>)(object)new Vector<float>(res);
    }

    private Vector<T> ExpMapDouble(Vector<T> tangent, Vector<T> basePoint)
    {
        var ts = ((Vector<double>)(object)tangent).AsSpan();
        var bs = ((Vector<double>)(object)basePoint).AsSpan();
        int n = ts.Length;
        double t2 = 0.0, b2 = 0.0, bt = 0.0;
        for (int i = 0; i < n; i++) { double ti = ts[i], bi = bs[i]; t2 += ti * ti; b2 += bi * bi; bt += bi * ti; }
        double norm = Math.Sqrt(t2);
        if (norm == 0.0) return basePoint;
        double c = _curvatureD, sqrtC = _sqrtCurvatureD;
        double lambda = 2.0 / SafeDenomD(1.0 - c * b2);
        double dScale = Math.Tanh(0.5 * sqrtC * lambda * norm) / (sqrtC * norm);
        double d2 = t2 * dScale * dScale;
        double bd = bt * dScale;
        double cbd2 = 2.0 * c * bd;
        double invDenom = 1.0 / SafeDenomD(1.0 + cbd2 + c * c * b2 * d2);
        double sb = (1.0 + cbd2 + c * d2) * invDenom;
        double st = (1.0 - c * b2) * dScale * invDenom;
        var res = new double[n];
        for (int i = 0; i < n; i++) res[i] = sb * bs[i] + st * ts[i];
        return (Vector<T>)(object)new Vector<double>(res);
    }

    private Vector<T> LogMapFloat(Vector<T> point, Vector<T> basePoint)
    {
        var ps = ((Vector<float>)(object)point).AsSpan();
        var bs = ((Vector<float>)(object)basePoint).AsSpan();
        int n = ps.Length;
        double c = _curvatureD, sqrtC = _sqrtCurvatureD;
        double b2 = 0.0, p2 = 0.0, bp = 0.0;
        for (int i = 0; i < n; i++) { double bi = bs[i], pi = ps[i]; b2 += bi * bi; p2 += pi * pi; bp += bi * pi; }
        // MobiusAdd(-b, p): (-b)·p = -bp
        double cxy2 = -2.0 * c * bp;
        double invDenom = 1.0 / SafeDenomD(1.0 + cxy2 + c * c * b2 * p2);
        double sb = -(1.0 + cxy2 + c * p2) * invDenom;
        double sp = (1.0 - c * b2) * invDenom;
        // Norm of the Möbius difference taken componentwise: the expanded form
        // sb²|b|² + 2·sb·sp·(b·p) + sp²|p|² cancels catastrophically for nearby points.
        double diff2 = 0.0;
        for (int i = 0; i < n; i++) { double di = sb * bs[i] + sp * ps[i]; diff2 += di * di; }
        double norm = Math.Sqrt(diff2);
        var res = new float[n];
        if (norm == 0.0) return (Vector<T>)(object)new Vector<float>(res);
        double lambda = 2.0 / SafeDenomD(1.0 - c * b2);
        double maxArg = 1.0 - 1e-10;
        double arg = Math.Max(-maxArg, Math.Min(maxArg, sqrtC * norm));
        double scale = (2.0 * MathHelper.Atanh(arg)) / (sqrtC * lambda * norm);
        double fsb = sb * scale, fsp = sp * scale;
        for (int i = 0; i < n; i++) res[i] = (float)(fsb * bs[i] + fsp * ps[i]);
        return (Vector<T>)(object)new Vector<float>(res);
    }

    private Vector<T> LogMapDouble(Vector<T> point, Vector<T> basePoint)
    {
        var ps = ((Vector<double>)(object)point).AsSpan();
        var bs = ((Vector<double>)(object)basePoint).AsSpan();
        int n = ps.Length;
        double c = _curvatureD, sqrtC = _sqrtCurvatureD;
        double b2 = 0.0, p2 = 0.0, bp = 0.0;
        for (int i = 0; i < n; i++) { double bi = bs[i], pi = ps[i]; b2 += bi * bi; p2 += pi * pi; bp += bi * pi; }
        double cxy2 = -2.0 * c * bp;
        double invDenom = 1.0 / SafeDenomD(1.0 + cxy2 + c * c * b2 * p2);
        double sb = -(1.0 + cxy2 + c * p2) * invDenom;
        double sp = (1.0 - c * b2) * invDenom;
        // Norm of the Möbius difference taken componentwise: the expanded form
        // sb²|b|² + 2·sb·sp·(b·p) + sp²|p|² cancels catastrophically for nearby points.
        double diff2 = 0.0;
        for (int i = 0; i < n; i++) { double di = sb * bs[i] + sp * ps[i]; diff2 += di * di; }
        double norm = Math.Sqrt(diff2);
        var res = new double[n];
        if (norm == 0.0) return (Vector<T>)(object)new Vector<double>(res);
        double lambda = 2.0 / SafeDenomD(1.0 - c * b2);
        double maxArg = 1.0 - 1e-10;
        double arg = Math.Max(-maxArg, Math.Min(maxArg, sqrtC * norm));
        double scale = (2.0 * MathHelper.Atanh(arg)) / (sqrtC * lambda * norm);
        double fsb = sb * scale, fsp = sp * scale;
        for (int i = 0; i < n; i++) res[i] = fsb * bs[i] + fsp * ps[i];
        return (Vector<T>)(object)new Vector<double>(res);
    }

    private T DistanceFloat(Vector<T> x, Vector<T> y)
    {
        var xs = ((Vector<float>)(object)x).AsSpan();
        var ys = ((Vector<float>)(object)y).AsSpan();
        int n = xs.Length;
        double c = _curvatureD, sqrtC = _sqrtCurvatureD;
        double x2 = 0.0, y2 = 0.0, xy = 0.0;
        for (int i = 0; i < n; i++) { double xi = xs[i], yi = ys[i]; x2 += xi * xi; y2 += yi * yi; xy += xi * yi; }
        double cxy2 = -2.0 * c * xy;
        double invDenom = 1.0 / SafeDenomD(1.0 + cxy2 + c * c * x2 * y2);
        double sx = -(1.0 + cxy2 + c * y2) * invDenom;
        double sy = (1.0 - c * x2) * invDenom;
        // Componentwise, not the expanded quadratic form, which cancels for nearby points.
        double diff2 = 0.0;
        for (int i = 0; i < n; i++) { double di = sx * xs[i] + sy * ys[i]; diff2 += di * di; }
        double norm = Math.Sqrt(diff2);
        double maxArg = 1.0 - 1e-10;
        double arg = Math.Max(-maxArg, Math.Min(maxArg, sqrtC * norm));
        float dist = (float)(2.0 * MathHelper.Atanh(arg) / sqrtC);
        return Unsafe.As<float, T>(ref dist);
    }

    private T DistanceDouble(Vector<T> x, Vector<T> y)
    {
        var xs = ((Vector<double>)(object)x).AsSpan();
        var ys = ((Vector<double>)(object)y).AsSpan();
        int n = xs.Length;
        double c = _curvatureD, sqrtC = _sqrtCurvatureD;
        double x2 = 0.0, y2 = 0.0, xy = 0.0;
        for (int i = 0; i < n; i++) { double xi = xs[i], yi = ys[i]; x2 += xi * xi; y2 += yi * yi; xy += xi * yi; }
        double cxy2 = -2.0 * c * xy;
        double invDenom = 1.0 / SafeDenomD(1.0 + cxy2 + c * c * x2 * y2);
        double sx = -(1.0 + cxy2 + c * y2) * invDenom;
        double sy = (1.0 - c * x2) * invDenom;
        // Componentwise, not the expanded quadratic form, which cancels for nearby points.
        double diff2 = 0.0;
        for (int i = 0; i < n; i++) { double di = sx * xs[i] + sy * ys[i]; diff2 += di * di; }
        double norm = Math.Sqrt(diff2);
        double maxArg = 1.0 - 1e-10;
        double arg = Math.Max(-maxArg, Math.Min(maxArg, sqrtC * norm));
        double dist = 2.0 * MathHelper.Atanh(arg) / sqrtC;
        return Unsafe.As<double, T>(ref dist);
    }

    private Vector<T> ParallelTransportFloat(Vector<T> x, Vector<T> y, Vector<T> v)
    {
        var xs = ((Vector<float>)(object)x).AsSpan();
        var ys = ((Vector<float>)(object)y).AsSpan();
        var vs = ((Vector<float>)(object)v).AsSpan();
        int n = xs.Length;
        double c = _curvatureD;
        double[] negX = ArrayPool<double>.Shared.Rent(n);
        double[] yd = ArrayPool<double>.Shared.Rent(n);
        double[] vd = ArrayPool<double>.Shared.Rent(n);
        double[] ab = ArrayPool<double>.Shared.Rent(n);
        double[] bv = ArrayPool<double>.Shared.Rent(n);
        double[] abv = ArrayPool<double>.Shared.Rent(n);
        try
        {
            double x2 = 0.0, y2 = 0.0;
            for (int i = 0; i < n; i++)
            {
                double xi = xs[i], yi = ys[i];
                negX[i] = -xi; yd[i] = yi; vd[i] = vs[i];
                x2 += xi * xi; y2 += yi * yi;
            }
            var sY = yd.AsSpan(0, n);
            var sNegX = negX.AsSpan(0, n);
            var sV = vd.AsSpan(0, n);
            var sAb = ab.AsSpan(0, n);
            var sBv = bv.AsSpan(0, n);
            var sAbv = abv.AsSpan(0, n);
            MobiusAddD(sY, sNegX, sAb, c);
            MobiusAddD(sNegX, sV, sBv, c);
            MobiusAddD(sY, sBv, sAbv, c);
            for (int i = 0; i < n; i++) sAb[i] = -sAb[i];
            MobiusAddD(sAbv, sAb, sBv, c);
            double scale = SafeDenomD(1.0 - c * y2) / SafeDenomD(1.0 - c * x2);
            var res = new float[n];
            for (int i = 0; i < n; i++) res[i] = (float)(sBv[i] * scale);
            return (Vector<T>)(object)new Vector<float>(res);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(negX);
            ArrayPool<double>.Shared.Return(yd);
            ArrayPool<double>.Shared.Return(vd);
            ArrayPool<double>.Shared.Return(ab);
            ArrayPool<double>.Shared.Return(bv);
            ArrayPool<double>.Shared.Return(abv);
        }
    }

    private Vector<T> ParallelTransportDouble(Vector<T> x, Vector<T> y, Vector<T> v)
    {
        var xs = ((Vector<double>)(object)x).AsSpan();
        var ys = ((Vector<double>)(object)y).AsSpan();
        var vs = ((Vector<double>)(object)v).AsSpan();
        int n = xs.Length;
        double c = _curvatureD;
        double[] negX = ArrayPool<double>.Shared.Rent(n);
        double[] ab = ArrayPool<double>.Shared.Rent(n);
        double[] bv = ArrayPool<double>.Shared.Rent(n);
        double[] abv = ArrayPool<double>.Shared.Rent(n);
        try
        {
            double x2 = 0.0, y2 = 0.0;
            for (int i = 0; i < n; i++) { double xi = xs[i], yi = ys[i]; negX[i] = -xi; x2 += xi * xi; y2 += yi * yi; }
            var sNegX = negX.AsSpan(0, n);
            var sAb = ab.AsSpan(0, n);
            var sBv = bv.AsSpan(0, n);
            var sAbv = abv.AsSpan(0, n);
            MobiusAddD(ys, sNegX, sAb, c);
            MobiusAddD(sNegX, vs, sBv, c);
            MobiusAddD(ys, sBv, sAbv, c);
            for (int i = 0; i < n; i++) sAb[i] = -sAb[i];
            var res = new double[n];
            MobiusAddD(sAbv, sAb, res, c);
            double scale = SafeDenomD(1.0 - c * y2) / SafeDenomD(1.0 - c * x2);
            for (int i = 0; i < n; i++) res[i] *= scale;
            return (Vector<T>)(object)new Vector<double>(res);
        }
        finally
        {
            ArrayPool<double>.Shared.Return(negX);
            ArrayPool<double>.Shared.Return(ab);
            ArrayPool<double>.Shared.Return(bv);
            ArrayPool<double>.Shared.Return(abv);
        }
    }
}
