using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Groups;

/// <summary>
/// Lie group operations for SU(2).
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
public sealed class Su2Group<T> : ILieGroup<T, Su2<T>>
{
    private readonly INumericOperations<T> _ops;

    public Su2Group()
    {
        _ops = MathHelper.GetNumericOperations<T>();
    }

    public Su2<T> Identity => new Su2<T>(_ops.One, _ops.Zero, _ops.Zero, _ops.Zero);

    public Su2<T> Compose(Su2<T> a, Su2<T> b)
    {
        T w = _ops.Subtract(_ops.Subtract(_ops.Subtract(_ops.Multiply(a.W, b.W), _ops.Multiply(a.X, b.X)), _ops.Multiply(a.Y, b.Y)), _ops.Multiply(a.Z, b.Z));
        T x = _ops.Add(_ops.Add(_ops.Multiply(a.W, b.X), _ops.Multiply(a.X, b.W)), _ops.Subtract(_ops.Multiply(a.Y, b.Z), _ops.Multiply(a.Z, b.Y)));
        T y = _ops.Add(_ops.Add(_ops.Multiply(a.W, b.Y), _ops.Multiply(a.Y, b.W)), _ops.Subtract(_ops.Multiply(a.Z, b.X), _ops.Multiply(a.X, b.Z)));
        T z = _ops.Add(_ops.Add(_ops.Multiply(a.W, b.Z), _ops.Multiply(a.Z, b.W)), _ops.Subtract(_ops.Multiply(a.X, b.Y), _ops.Multiply(a.Y, b.X)));

        return new Su2<T>(w, x, y, z);
    }

    public Su2<T> Inverse(Su2<T> value)
        => new Su2<T>(value.W, _ops.Negate(value.X), _ops.Negate(value.Y), _ops.Negate(value.Z));

    public Su2<T> Exp(Vector<T> tangent)
    {
        if (tangent.Length != 3)
            throw new ArgumentException("SU(2) tangent vectors must be length 3.");

        if (typeof(T) == typeof(float)) return ExpFloat(tangent);
        if (typeof(T) == typeof(double)) return ExpDouble(tangent);

        double x = Convert.ToDouble(tangent[0]);
        double y = Convert.ToDouble(tangent[1]);
        double z = Convert.ToDouble(tangent[2]);
        double theta = Math.Sqrt(x * x + y * y + z * z);

        if (theta < 1e-8)
        {
            return new Su2<T>(_ops.One,
                _ops.FromDouble(0.5 * x),
                _ops.FromDouble(0.5 * y),
                _ops.FromDouble(0.5 * z));
        }

        double halfTheta = 0.5 * theta;
        double sinHalf = Math.Sin(halfTheta);
        double scale = sinHalf / theta;

        return new Su2<T>(
            _ops.FromDouble(Math.Cos(halfTheta)),
            _ops.FromDouble(x * scale),
            _ops.FromDouble(y * scale),
            _ops.FromDouble(z * scale));
    }

    public Vector<T> Log(Su2<T> value)
    {
        if (typeof(T) == typeof(float)) return LogFloat(value);
        if (typeof(T) == typeof(double)) return LogDouble(value);

        double w = Convert.ToDouble(value.W);
        double x = Convert.ToDouble(value.X);
        double y = Convert.ToDouble(value.Y);
        double z = Convert.ToDouble(value.Z);
        double norm = Math.Sqrt(x * x + y * y + z * z);

        if (norm < 1e-8)
        {
            return new Vector<T>(new[] { _ops.Zero, _ops.Zero, _ops.Zero });
        }

        double theta = 2.0 * Math.Atan2(norm, w);
        double scale = theta / norm;

        return new Vector<T>(new[]
        {
            _ops.FromDouble(x * scale),
            _ops.FromDouble(y * scale),
            _ops.FromDouble(z * scale)
        });
    }

    public Matrix<T> Adjoint(Su2<T> value)
    {
        if (typeof(T) == typeof(float)) return AdjointFloat(value);
        if (typeof(T) == typeof(double)) return AdjointDouble(value);

        double w = Convert.ToDouble(value.W);
        double x = Convert.ToDouble(value.X);
        double y = Convert.ToDouble(value.Y);
        double z = Convert.ToDouble(value.Z);

        double r00 = 1.0 - 2.0 * (y * y + z * z);
        double r01 = 2.0 * (x * y - w * z);
        double r02 = 2.0 * (x * z + w * y);

        double r10 = 2.0 * (x * y + w * z);
        double r11 = 1.0 - 2.0 * (x * x + z * z);
        double r12 = 2.0 * (y * z - w * x);

        double r20 = 2.0 * (x * z - w * y);
        double r21 = 2.0 * (y * z + w * x);
        double r22 = 1.0 - 2.0 * (x * x + y * y);

        var result = new Matrix<T>(3, 3);
        result[0, 0] = _ops.FromDouble(r00);
        result[0, 1] = _ops.FromDouble(r01);
        result[0, 2] = _ops.FromDouble(r02);
        result[1, 0] = _ops.FromDouble(r10);
        result[1, 1] = _ops.FromDouble(r11);
        result[1, 2] = _ops.FromDouble(r12);
        result[2, 0] = _ops.FromDouble(r20);
        result[2, 1] = _ops.FromDouble(r21);
        result[2, 2] = _ops.FromDouble(r22);

        return result;
    }

    private static T FromF(float v) => Unsafe.As<float, T>(ref v);
    private static T FromD(double v) => Unsafe.As<double, T>(ref v);
    private static float ToF(T v) => Unsafe.As<T, float>(ref v);
    private static double ToD(T v) => Unsafe.As<T, double>(ref v);

    private static Su2<T> ExpFloat(Vector<T> tangent)
    {
        var s = ((Vector<float>)(object)tangent).AsSpan();
        double x = s[0], y = s[1], z = s[2];
        double theta = Math.Sqrt(x * x + y * y + z * z);
        if (theta < 1e-8)
            return new Su2<T>(FromF(1f), FromF((float)(0.5 * x)), FromF((float)(0.5 * y)), FromF((float)(0.5 * z)));
        double halfTheta = 0.5 * theta;
        double scale = Math.Sin(halfTheta) / theta;
        return new Su2<T>(FromF((float)Math.Cos(halfTheta)), FromF((float)(x * scale)), FromF((float)(y * scale)), FromF((float)(z * scale)));
    }

    private static Su2<T> ExpDouble(Vector<T> tangent)
    {
        var s = ((Vector<double>)(object)tangent).AsSpan();
        double x = s[0], y = s[1], z = s[2];
        double theta = Math.Sqrt(x * x + y * y + z * z);
        if (theta < 1e-8)
            return new Su2<T>(FromD(1.0), FromD(0.5 * x), FromD(0.5 * y), FromD(0.5 * z));
        double halfTheta = 0.5 * theta;
        double scale = Math.Sin(halfTheta) / theta;
        return new Su2<T>(FromD(Math.Cos(halfTheta)), FromD(x * scale), FromD(y * scale), FromD(z * scale));
    }

    private static Vector<T> LogFloat(Su2<T> value)
    {
        double w = ToF(value.W), x = ToF(value.X), y = ToF(value.Y), z = ToF(value.Z);
        double norm = Math.Sqrt(x * x + y * y + z * z);
        if (norm < 1e-8) return (Vector<T>)(object)new Vector<float>(new float[3]);
        double scale = 2.0 * Math.Atan2(norm, w) / norm;
        return (Vector<T>)(object)new Vector<float>(new[] { (float)(x * scale), (float)(y * scale), (float)(z * scale) });
    }

    private static Vector<T> LogDouble(Su2<T> value)
    {
        double w = ToD(value.W), x = ToD(value.X), y = ToD(value.Y), z = ToD(value.Z);
        double norm = Math.Sqrt(x * x + y * y + z * z);
        if (norm < 1e-8) return (Vector<T>)(object)new Vector<double>(new double[3]);
        double scale = 2.0 * Math.Atan2(norm, w) / norm;
        return (Vector<T>)(object)new Vector<double>(new[] { x * scale, y * scale, z * scale });
    }

    private static Matrix<T> AdjointFloat(Su2<T> value)
    {
        double w = ToF(value.W), x = ToF(value.X), y = ToF(value.Y), z = ToF(value.Z);
        var m = new Matrix<float>(3, 3);
        var s = m.AsWritableSpan();
        s[0] = (float)(1.0 - 2.0 * (y * y + z * z)); s[1] = (float)(2.0 * (x * y - w * z)); s[2] = (float)(2.0 * (x * z + w * y));
        s[3] = (float)(2.0 * (x * y + w * z)); s[4] = (float)(1.0 - 2.0 * (x * x + z * z)); s[5] = (float)(2.0 * (y * z - w * x));
        s[6] = (float)(2.0 * (x * z - w * y)); s[7] = (float)(2.0 * (y * z + w * x)); s[8] = (float)(1.0 - 2.0 * (x * x + y * y));
        return (Matrix<T>)(object)m;
    }

    private static Matrix<T> AdjointDouble(Su2<T> value)
    {
        double w = ToD(value.W), x = ToD(value.X), y = ToD(value.Y), z = ToD(value.Z);
        var m = new Matrix<double>(3, 3);
        var s = m.AsWritableSpan();
        s[0] = 1.0 - 2.0 * (y * y + z * z); s[1] = 2.0 * (x * y - w * z); s[2] = 2.0 * (x * z + w * y);
        s[3] = 2.0 * (x * y + w * z); s[4] = 1.0 - 2.0 * (x * x + z * z); s[5] = 2.0 * (y * z - w * x);
        s[6] = 2.0 * (x * z - w * y); s[7] = 2.0 * (y * z + w * x); s[8] = 1.0 - 2.0 * (x * x + y * y);
        return (Matrix<T>)(object)m;
    }
}
