using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Manifolds;

/// <summary>
/// Provides core operations for the hyperboloid model of hyperbolic space.
/// </summary>
/// <typeparam name="T">The numeric type used for computations.</typeparam>
public sealed class HyperboloidManifold<T>
{
    private readonly INumericOperations<T> _ops;
    private readonly T _epsilon;
    private readonly double _curvatureD;
    private readonly double _sqrtCurvatureD;

    public T Curvature { get; }

    public HyperboloidManifold()
    {
        _ops = MathHelper.GetNumericOperations<T>();
        Curvature = _ops.FromDouble(1.0);
        _epsilon = _ops.FromDouble(1e-12);
        _curvatureD = 1.0;
        _sqrtCurvatureD = 1.0;
        ValidateCurvature();
    }

    public HyperboloidManifold(T curvature)
    {
        _ops = MathHelper.GetNumericOperations<T>();
        Curvature = curvature;
        _epsilon = _ops.FromDouble(1e-12);
        _curvatureD = _ops.ToDouble(curvature);
        ValidateCurvature();
        _sqrtCurvatureD = Math.Sqrt(_curvatureD);
    }

    public Vector<T> ExpMap(Vector<T> tangent, Vector<T> basePoint)
    {
        EnsureSameLength(tangent, basePoint);
        if (typeof(T) == typeof(float)) return ExpMapFloat(tangent, basePoint);
        if (typeof(T) == typeof(double)) return ExpMapDouble(tangent, basePoint);

        T sqrtC = _ops.Sqrt(Curvature);
        var baseScaled = Scale(basePoint, sqrtC);
        var tangentScaled = Scale(tangent, sqrtC);

        T norm = MinkowskiNorm(tangentScaled);
        if (_ops.Equals(norm, _ops.Zero))
            return basePoint;

        double normD = Convert.ToDouble(norm);
        T cosh = _ops.FromDouble(Math.Cosh(normD));
        T sinh = _ops.FromDouble(Math.Sinh(normD));
        T scale = _ops.Divide(sinh, norm);

        var term1 = Scale(baseScaled, cosh);
        var term2 = Scale(tangentScaled, scale);
        var resultScaled = Add(term1, term2);
        return Scale(resultScaled, _ops.Divide(_ops.One, sqrtC));
    }

    public Vector<T> LogMap(Vector<T> point, Vector<T> basePoint)
    {
        EnsureSameLength(point, basePoint);
        if (typeof(T) == typeof(float)) return LogMapFloat(point, basePoint);
        if (typeof(T) == typeof(double)) return LogMapDouble(point, basePoint);

        T sqrtC = _ops.Sqrt(Curvature);
        var baseScaled = Scale(basePoint, sqrtC);
        var pointScaled = Scale(point, sqrtC);

        T dot = MinkowskiDot(baseScaled, pointScaled);
        double alpha = -Convert.ToDouble(dot);
        if (alpha < 1.0 + Convert.ToDouble(_epsilon))
            return CreateZeroVector(point.Length);

        double dist = Acosh(alpha);
        double denom = Math.Sqrt(alpha * alpha - 1.0);
        double factor = dist / denom;

        var scaled = Scale(Subtract(pointScaled, Scale(baseScaled, _ops.FromDouble(alpha))), _ops.FromDouble(factor));
        return Scale(scaled, _ops.Divide(_ops.One, sqrtC));
    }

    public T Distance(Vector<T> x, Vector<T> y)
    {
        EnsureSameLength(x, y);
        if (typeof(T) == typeof(float)) return DistanceFloat(x, y);
        if (typeof(T) == typeof(double)) return DistanceDouble(x, y);

        // Scale inputs by sqrt(Curvature) for consistency with ExpMap, LogMap, ParallelTransport
        T sqrtC = _ops.Sqrt(Curvature);
        var xScaled = Scale(x, sqrtC);
        var yScaled = Scale(y, sqrtC);

        T dot = MinkowskiDot(xScaled, yScaled);
        double alpha = -Convert.ToDouble(dot);
        alpha = Math.Max(alpha, 1.0);
        double dist = Acosh(alpha);
        return _ops.Divide(_ops.FromDouble(dist), sqrtC);
    }

    public Vector<T> ParallelTransport(Vector<T> x, Vector<T> y, Vector<T> v)
    {
        EnsureSameLength(x, y);
        EnsureSameLength(x, v);
        if (typeof(T) == typeof(float)) return ParallelTransportFloat(x, y, v);
        if (typeof(T) == typeof(double)) return ParallelTransportDouble(x, y, v);

        T sqrtC = _ops.Sqrt(Curvature);
        var xScaled = Scale(x, sqrtC);
        var yScaled = Scale(y, sqrtC);
        var vScaled = Scale(v, sqrtC);

        T denom = _ops.Add(_ops.One, MinkowskiDot(xScaled, yScaled));
        denom = SafeDenominator(denom);
        T factor = _ops.Divide(MinkowskiDot(yScaled, vScaled), denom);
        var correction = Scale(Add(xScaled, yScaled), factor);
        var transported = Subtract(vScaled, correction);
        return Scale(transported, _ops.Divide(_ops.One, sqrtC));
    }

    private T MinkowskiDot(Vector<T> a, Vector<T> b)
    {
        EnsureSameLength(a, b);
        if (a.Length == 0)
            throw new ArgumentException("Vectors must have at least one dimension.");

        T sum = _ops.Negate(_ops.Multiply(a[0], b[0]));
        for (int i = 1; i < a.Length; i++)
            sum = _ops.Add(sum, _ops.Multiply(a[i], b[i]));
        return sum;
    }

    private T MinkowskiNorm(Vector<T> v)
    {
        T dot = MinkowskiDot(v, v);
        return _ops.Sqrt(_ops.Abs(dot));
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

    private Vector<T> Subtract(Vector<T> a, Vector<T> b)
    {
        EnsureSameLength(a, b);
        var result = new T[a.Length];
        using var aKeep2 = new KeepAliveScope(a);
        using var bKeep2 = new KeepAliveScope(b);
        _ops.Subtract(a.AsSpanUnmarked(), b.AsSpanUnmarked(), result);
        return new Vector<T>(result);
    }

    private Vector<T> Scale(Vector<T> v, T scalar)
    {
        var result = new T[v.Length];
        using var vKeep1 = new KeepAliveScope(v);
        _ops.MultiplyScalar(v.AsSpanUnmarked(), scalar, result);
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

    private static double Acosh(double x)
    {
        if (x < 1.0)
            throw new ArgumentOutOfRangeException(nameof(x), "Acosh is only defined for x >= 1.");

        return Math.Log(x + Math.Sqrt(x * x - 1.0));
    }

    private static double SafeDenomD(double v) => Math.Abs(v) > 1e-12 ? v : (v >= 0.0 ? 1e-12 : -1e-12);

    private static double MinkowskiDotFloat(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        if (a.Length == 0) throw new ArgumentException("Vectors must have at least one dimension.");
        double sum = -(double)a[0] * b[0];
        for (int i = 1; i < a.Length; i++) sum += (double)a[i] * b[i];
        return sum;
    }

    private static double MinkowskiDotDouble(ReadOnlySpan<double> a, ReadOnlySpan<double> b)
    {
        if (a.Length == 0) throw new ArgumentException("Vectors must have at least one dimension.");
        double sum = -a[0] * b[0];
        for (int i = 1; i < a.Length; i++) sum += a[i] * b[i];
        return sum;
    }

    private Vector<T> ExpMapFloat(Vector<T> tangent, Vector<T> basePoint)
    {
        var ts = ((Vector<float>)(object)tangent).AsSpan();
        var bs = ((Vector<float>)(object)basePoint).AsSpan();
        double norm = Math.Sqrt(Math.Abs(_curvatureD * MinkowskiDotFloat(ts, ts)));
        if (norm == 0.0) return basePoint;
        double cosh = Math.Cosh(norm);
        double sinhScale = Math.Sinh(norm) / norm;
        int n = ts.Length;
        var res = new float[n];
        for (int i = 0; i < n; i++) res[i] = (float)(cosh * bs[i] + sinhScale * ts[i]);
        return (Vector<T>)(object)new Vector<float>(res);
    }

    private Vector<T> ExpMapDouble(Vector<T> tangent, Vector<T> basePoint)
    {
        var ts = ((Vector<double>)(object)tangent).AsSpan();
        var bs = ((Vector<double>)(object)basePoint).AsSpan();
        double norm = Math.Sqrt(Math.Abs(_curvatureD * MinkowskiDotDouble(ts, ts)));
        if (norm == 0.0) return basePoint;
        double cosh = Math.Cosh(norm);
        double sinhScale = Math.Sinh(norm) / norm;
        int n = ts.Length;
        var res = new double[n];
        for (int i = 0; i < n; i++) res[i] = cosh * bs[i] + sinhScale * ts[i];
        return (Vector<T>)(object)new Vector<double>(res);
    }

    private Vector<T> LogMapFloat(Vector<T> point, Vector<T> basePoint)
    {
        var ps = ((Vector<float>)(object)point).AsSpan();
        var bs = ((Vector<float>)(object)basePoint).AsSpan();
        double alpha = -(_curvatureD * MinkowskiDotFloat(bs, ps));
        int n = ps.Length;
        var res = new float[n];
        if (alpha < 1.0 + 1e-12) return (Vector<T>)(object)new Vector<float>(res);
        double factor = Acosh(alpha) / Math.Sqrt(alpha * alpha - 1.0);
        for (int i = 0; i < n; i++) res[i] = (float)((ps[i] - alpha * bs[i]) * factor);
        return (Vector<T>)(object)new Vector<float>(res);
    }

    private Vector<T> LogMapDouble(Vector<T> point, Vector<T> basePoint)
    {
        var ps = ((Vector<double>)(object)point).AsSpan();
        var bs = ((Vector<double>)(object)basePoint).AsSpan();
        double alpha = -(_curvatureD * MinkowskiDotDouble(bs, ps));
        int n = ps.Length;
        var res = new double[n];
        if (alpha < 1.0 + 1e-12) return (Vector<T>)(object)new Vector<double>(res);
        double factor = Acosh(alpha) / Math.Sqrt(alpha * alpha - 1.0);
        for (int i = 0; i < n; i++) res[i] = (ps[i] - alpha * bs[i]) * factor;
        return (Vector<T>)(object)new Vector<double>(res);
    }

    private T DistanceFloat(Vector<T> x, Vector<T> y)
    {
        var xs = ((Vector<float>)(object)x).AsSpan();
        var ys = ((Vector<float>)(object)y).AsSpan();
        double alpha = Math.Max(1.0, -(_curvatureD * MinkowskiDotFloat(xs, ys)));
        float dist = (float)(Acosh(alpha) / _sqrtCurvatureD);
        return Unsafe.As<float, T>(ref dist);
    }

    private T DistanceDouble(Vector<T> x, Vector<T> y)
    {
        var xs = ((Vector<double>)(object)x).AsSpan();
        var ys = ((Vector<double>)(object)y).AsSpan();
        double alpha = Math.Max(1.0, -(_curvatureD * MinkowskiDotDouble(xs, ys)));
        double dist = Acosh(alpha) / _sqrtCurvatureD;
        return Unsafe.As<double, T>(ref dist);
    }

    private Vector<T> ParallelTransportFloat(Vector<T> x, Vector<T> y, Vector<T> v)
    {
        var xs = ((Vector<float>)(object)x).AsSpan();
        var ys = ((Vector<float>)(object)y).AsSpan();
        var vs = ((Vector<float>)(object)v).AsSpan();
        double denom = SafeDenomD(1.0 + _curvatureD * MinkowskiDotFloat(xs, ys));
        double factor = (_curvatureD * MinkowskiDotFloat(ys, vs)) / denom;
        int n = xs.Length;
        var res = new float[n];
        for (int i = 0; i < n; i++) res[i] = (float)(vs[i] - (xs[i] + ys[i]) * factor);
        return (Vector<T>)(object)new Vector<float>(res);
    }

    private Vector<T> ParallelTransportDouble(Vector<T> x, Vector<T> y, Vector<T> v)
    {
        var xs = ((Vector<double>)(object)x).AsSpan();
        var ys = ((Vector<double>)(object)y).AsSpan();
        var vs = ((Vector<double>)(object)v).AsSpan();
        double denom = SafeDenomD(1.0 + _curvatureD * MinkowskiDotDouble(xs, ys));
        double factor = (_curvatureD * MinkowskiDotDouble(ys, vs)) / denom;
        int n = xs.Length;
        var res = new double[n];
        for (int i = 0; i < n; i++) res[i] = vs[i] - (xs[i] + ys[i]) * factor;
        return (Vector<T>)(object)new Vector<double>(res);
    }
}
