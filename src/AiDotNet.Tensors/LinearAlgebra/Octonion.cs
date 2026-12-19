using System;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Represents an octonion (a + b e1 + ... + h e7) with a scalar and seven imaginary components.
/// </summary>
/// <typeparam name="T">The numeric type used for components.</typeparam>
public readonly struct Octonion<T>
{
    private static readonly INumericOperations<T> s_ops = MathHelper.GetNumericOperations<T>();
    private readonly INumericOperations<T> _ops;
    private INumericOperations<T> Ops => _ops ?? s_ops;

    public T Scalar { get; }
    public T E1 { get; }
    public T E2 { get; }
    public T E3 { get; }
    public T E4 { get; }
    public T E5 { get; }
    public T E6 { get; }
    public T E7 { get; }

    public Octonion(T scalar, T e1, T e2, T e3, T e4, T e5, T e6, T e7)
    {
        Scalar = scalar;
        E1 = e1;
        E2 = e2;
        E3 = e3;
        E4 = e4;
        E5 = e5;
        E6 = e6;
        E7 = e7;
        _ops = s_ops;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ToFloat(T v) => Unsafe.As<T, float>(ref v);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double ToDouble(T v) => Unsafe.As<T, double>(ref v);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T FromFloat(float v) => Unsafe.As<float, T>(ref v);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T FromDouble(double v) => Unsafe.As<double, T>(ref v);

    public T NormSquared
    {
        get
        {
            if (typeof(T) == typeof(float))
            {
                float s = ToFloat(Scalar), e1 = ToFloat(E1), e2 = ToFloat(E2), e3 = ToFloat(E3),
                      e4 = ToFloat(E4), e5 = ToFloat(E5), e6 = ToFloat(E6), e7 = ToFloat(E7);
                return FromFloat(s * s + e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 + e6 * e6 + e7 * e7);
            }
            if (typeof(T) == typeof(double))
            {
                double s = ToDouble(Scalar), e1 = ToDouble(E1), e2 = ToDouble(E2), e3 = ToDouble(E3),
                       e4 = ToDouble(E4), e5 = ToDouble(E5), e6 = ToDouble(E6), e7 = ToDouble(E7);
                return FromDouble(s * s + e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 + e6 * e6 + e7 * e7);
            }
            var ops = Ops;
            T sum = ops.Add(ops.Square(Scalar), ops.Square(E1));
            sum = ops.Add(sum, ops.Square(E2));
            sum = ops.Add(sum, ops.Square(E3));
            sum = ops.Add(sum, ops.Square(E4));
            sum = ops.Add(sum, ops.Square(E5));
            sum = ops.Add(sum, ops.Square(E6));
            sum = ops.Add(sum, ops.Square(E7));
            return sum;
        }
    }

    public T Magnitude
    {
        get
        {
            if (typeof(T) == typeof(float))
                return FromFloat((float)Math.Sqrt(ToFloat(NormSquared)));
            if (typeof(T) == typeof(double))
                return FromDouble(Math.Sqrt(ToDouble(NormSquared)));
            return Ops.Sqrt(NormSquared);
        }
    }

    public T VectorMagnitude
    {
        get
        {
            if (typeof(T) == typeof(float))
            {
                float e1 = ToFloat(E1), e2 = ToFloat(E2), e3 = ToFloat(E3),
                      e4 = ToFloat(E4), e5 = ToFloat(E5), e6 = ToFloat(E6), e7 = ToFloat(E7);
                return FromFloat((float)Math.Sqrt(e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 + e6 * e6 + e7 * e7));
            }
            if (typeof(T) == typeof(double))
            {
                double e1 = ToDouble(E1), e2 = ToDouble(E2), e3 = ToDouble(E3),
                       e4 = ToDouble(E4), e5 = ToDouble(E5), e6 = ToDouble(E6), e7 = ToDouble(E7);
                return FromDouble(Math.Sqrt(e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 + e6 * e6 + e7 * e7));
            }
            var ops = Ops;
            T sum = ops.Add(ops.Square(E1), ops.Square(E2));
            sum = ops.Add(sum, ops.Square(E3));
            sum = ops.Add(sum, ops.Square(E4));
            sum = ops.Add(sum, ops.Square(E5));
            sum = ops.Add(sum, ops.Square(E6));
            sum = ops.Add(sum, ops.Square(E7));
            return ops.Sqrt(sum);
        }
    }

    public bool IsScalar
    {
        get
        {
            var ops = Ops;
            return ops.Equals(E1, ops.Zero) &&
                   ops.Equals(E2, ops.Zero) &&
                   ops.Equals(E3, ops.Zero) &&
                   ops.Equals(E4, ops.Zero) &&
                   ops.Equals(E5, ops.Zero) &&
                   ops.Equals(E6, ops.Zero) &&
                   ops.Equals(E7, ops.Zero);
        }
    }

    public Octonion<T> Conjugate()
    {
        if (typeof(T) == typeof(float))
            return new Octonion<T>(Scalar,
                FromFloat(-ToFloat(E1)), FromFloat(-ToFloat(E2)), FromFloat(-ToFloat(E3)),
                FromFloat(-ToFloat(E4)), FromFloat(-ToFloat(E5)), FromFloat(-ToFloat(E6)),
                FromFloat(-ToFloat(E7)));
        if (typeof(T) == typeof(double))
            return new Octonion<T>(Scalar,
                FromDouble(-ToDouble(E1)), FromDouble(-ToDouble(E2)), FromDouble(-ToDouble(E3)),
                FromDouble(-ToDouble(E4)), FromDouble(-ToDouble(E5)), FromDouble(-ToDouble(E6)),
                FromDouble(-ToDouble(E7)));
        var ops = Ops;
        return new Octonion<T>(
            Scalar,
            ops.Negate(E1),
            ops.Negate(E2),
            ops.Negate(E3),
            ops.Negate(E4),
            ops.Negate(E5),
            ops.Negate(E6),
            ops.Negate(E7));
    }

    public Octonion<T> Scale(T scalar)
    {
        if (typeof(T) == typeof(float))
        {
            float k = ToFloat(scalar);
            return new Octonion<T>(
                FromFloat(ToFloat(Scalar) * k), FromFloat(ToFloat(E1) * k), FromFloat(ToFloat(E2) * k), FromFloat(ToFloat(E3) * k),
                FromFloat(ToFloat(E4) * k), FromFloat(ToFloat(E5) * k), FromFloat(ToFloat(E6) * k), FromFloat(ToFloat(E7) * k));
        }
        if (typeof(T) == typeof(double))
        {
            double k = ToDouble(scalar);
            return new Octonion<T>(
                FromDouble(ToDouble(Scalar) * k), FromDouble(ToDouble(E1) * k), FromDouble(ToDouble(E2) * k), FromDouble(ToDouble(E3) * k),
                FromDouble(ToDouble(E4) * k), FromDouble(ToDouble(E5) * k), FromDouble(ToDouble(E6) * k), FromDouble(ToDouble(E7) * k));
        }
        var ops = Ops;
        return new Octonion<T>(
            ops.Multiply(Scalar, scalar),
            ops.Multiply(E1, scalar),
            ops.Multiply(E2, scalar),
            ops.Multiply(E3, scalar),
            ops.Multiply(E4, scalar),
            ops.Multiply(E5, scalar),
            ops.Multiply(E6, scalar),
            ops.Multiply(E7, scalar));
    }

    public Octonion<T> Inverse()
    {
        if (typeof(T) == typeof(float))
        {
            float s = ToFloat(Scalar), e1 = ToFloat(E1), e2 = ToFloat(E2), e3 = ToFloat(E3),
                  e4 = ToFloat(E4), e5 = ToFloat(E5), e6 = ToFloat(E6), e7 = ToFloat(E7);
            float norm = s * s + e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 + e6 * e6 + e7 * e7;
            if (norm == 0f)
                throw new DivideByZeroException("Cannot invert an octonion with zero norm.");
            float inv = 1f / norm;
            return new Octonion<T>(
                FromFloat(s * inv), FromFloat(-e1 * inv), FromFloat(-e2 * inv), FromFloat(-e3 * inv),
                FromFloat(-e4 * inv), FromFloat(-e5 * inv), FromFloat(-e6 * inv), FromFloat(-e7 * inv));
        }
        if (typeof(T) == typeof(double))
        {
            double s = ToDouble(Scalar), e1 = ToDouble(E1), e2 = ToDouble(E2), e3 = ToDouble(E3),
                   e4 = ToDouble(E4), e5 = ToDouble(E5), e6 = ToDouble(E6), e7 = ToDouble(E7);
            double norm = s * s + e1 * e1 + e2 * e2 + e3 * e3 + e4 * e4 + e5 * e5 + e6 * e6 + e7 * e7;
            if (norm == 0.0)
                throw new DivideByZeroException("Cannot invert an octonion with zero norm.");
            double inv = 1.0 / norm;
            return new Octonion<T>(
                FromDouble(s * inv), FromDouble(-e1 * inv), FromDouble(-e2 * inv), FromDouble(-e3 * inv),
                FromDouble(-e4 * inv), FromDouble(-e5 * inv), FromDouble(-e6 * inv), FromDouble(-e7 * inv));
        }
        var ops = Ops;
        T normG = NormSquared;
        if (ops.Equals(normG, ops.Zero))
            throw new DivideByZeroException("Cannot invert an octonion with zero norm.");

        var conjugate = Conjugate();
        T invNorm = ops.Divide(ops.One, normG);
        return conjugate.Scale(invNorm);
    }

    public static Octonion<T> operator +(Octonion<T> a, Octonion<T> b)
    {
        if (typeof(T) == typeof(float))
            return new Octonion<T>(
                FromFloat(ToFloat(a.Scalar) + ToFloat(b.Scalar)), FromFloat(ToFloat(a.E1) + ToFloat(b.E1)),
                FromFloat(ToFloat(a.E2) + ToFloat(b.E2)), FromFloat(ToFloat(a.E3) + ToFloat(b.E3)),
                FromFloat(ToFloat(a.E4) + ToFloat(b.E4)), FromFloat(ToFloat(a.E5) + ToFloat(b.E5)),
                FromFloat(ToFloat(a.E6) + ToFloat(b.E6)), FromFloat(ToFloat(a.E7) + ToFloat(b.E7)));
        if (typeof(T) == typeof(double))
            return new Octonion<T>(
                FromDouble(ToDouble(a.Scalar) + ToDouble(b.Scalar)), FromDouble(ToDouble(a.E1) + ToDouble(b.E1)),
                FromDouble(ToDouble(a.E2) + ToDouble(b.E2)), FromDouble(ToDouble(a.E3) + ToDouble(b.E3)),
                FromDouble(ToDouble(a.E4) + ToDouble(b.E4)), FromDouble(ToDouble(a.E5) + ToDouble(b.E5)),
                FromDouble(ToDouble(a.E6) + ToDouble(b.E6)), FromDouble(ToDouble(a.E7) + ToDouble(b.E7)));
        var ops = a.Ops;
        return new Octonion<T>(
            ops.Add(a.Scalar, b.Scalar),
            ops.Add(a.E1, b.E1),
            ops.Add(a.E2, b.E2),
            ops.Add(a.E3, b.E3),
            ops.Add(a.E4, b.E4),
            ops.Add(a.E5, b.E5),
            ops.Add(a.E6, b.E6),
            ops.Add(a.E7, b.E7));
    }

    public static Octonion<T> operator -(Octonion<T> a, Octonion<T> b)
    {
        if (typeof(T) == typeof(float))
            return new Octonion<T>(
                FromFloat(ToFloat(a.Scalar) - ToFloat(b.Scalar)), FromFloat(ToFloat(a.E1) - ToFloat(b.E1)),
                FromFloat(ToFloat(a.E2) - ToFloat(b.E2)), FromFloat(ToFloat(a.E3) - ToFloat(b.E3)),
                FromFloat(ToFloat(a.E4) - ToFloat(b.E4)), FromFloat(ToFloat(a.E5) - ToFloat(b.E5)),
                FromFloat(ToFloat(a.E6) - ToFloat(b.E6)), FromFloat(ToFloat(a.E7) - ToFloat(b.E7)));
        if (typeof(T) == typeof(double))
            return new Octonion<T>(
                FromDouble(ToDouble(a.Scalar) - ToDouble(b.Scalar)), FromDouble(ToDouble(a.E1) - ToDouble(b.E1)),
                FromDouble(ToDouble(a.E2) - ToDouble(b.E2)), FromDouble(ToDouble(a.E3) - ToDouble(b.E3)),
                FromDouble(ToDouble(a.E4) - ToDouble(b.E4)), FromDouble(ToDouble(a.E5) - ToDouble(b.E5)),
                FromDouble(ToDouble(a.E6) - ToDouble(b.E6)), FromDouble(ToDouble(a.E7) - ToDouble(b.E7)));
        var ops = a.Ops;
        return new Octonion<T>(
            ops.Subtract(a.Scalar, b.Scalar),
            ops.Subtract(a.E1, b.E1),
            ops.Subtract(a.E2, b.E2),
            ops.Subtract(a.E3, b.E3),
            ops.Subtract(a.E4, b.E4),
            ops.Subtract(a.E5, b.E5),
            ops.Subtract(a.E6, b.E6),
            ops.Subtract(a.E7, b.E7));
    }

    public static Octonion<T> operator *(Octonion<T> a, Octonion<T> b)
    {
        if (typeof(T) == typeof(float)) return MultiplyFloat(a, b);
        if (typeof(T) == typeof(double)) return MultiplyDouble(a, b);
        var ops = a.Ops;
        T a0 = a.Scalar;
        T a1 = a.E1;
        T a2 = a.E2;
        T a3 = a.E3;
        T a4 = a.E4;
        T a5 = a.E5;
        T a6 = a.E6;
        T a7 = a.E7;

        T b0 = b.Scalar;
        T b1 = b.E1;
        T b2 = b.E2;
        T b3 = b.E3;
        T b4 = b.E4;
        T b5 = b.E5;
        T b6 = b.E6;
        T b7 = b.E7;

        T c0 = ops.Multiply(a0, b0);
        c0 = ops.Subtract(c0, ops.Multiply(a1, b1));
        c0 = ops.Subtract(c0, ops.Multiply(a2, b2));
        c0 = ops.Subtract(c0, ops.Multiply(a3, b3));
        c0 = ops.Subtract(c0, ops.Multiply(a4, b4));
        c0 = ops.Subtract(c0, ops.Multiply(a5, b5));
        c0 = ops.Subtract(c0, ops.Multiply(a6, b6));
        c0 = ops.Subtract(c0, ops.Multiply(a7, b7));

        T c1 = ops.Multiply(a0, b1);
        c1 = ops.Add(c1, ops.Multiply(a1, b0));
        c1 = ops.Add(c1, ops.Multiply(a2, b3));
        c1 = ops.Subtract(c1, ops.Multiply(a3, b2));
        c1 = ops.Add(c1, ops.Multiply(a4, b5));
        c1 = ops.Subtract(c1, ops.Multiply(a5, b4));
        c1 = ops.Subtract(c1, ops.Multiply(a6, b7));
        c1 = ops.Add(c1, ops.Multiply(a7, b6));

        T c2 = ops.Multiply(a0, b2);
        c2 = ops.Subtract(c2, ops.Multiply(a1, b3));
        c2 = ops.Add(c2, ops.Multiply(a2, b0));
        c2 = ops.Add(c2, ops.Multiply(a3, b1));
        c2 = ops.Add(c2, ops.Multiply(a4, b6));
        c2 = ops.Add(c2, ops.Multiply(a5, b7));
        c2 = ops.Subtract(c2, ops.Multiply(a6, b4));
        c2 = ops.Subtract(c2, ops.Multiply(a7, b5));

        T c3 = ops.Multiply(a0, b3);
        c3 = ops.Add(c3, ops.Multiply(a1, b2));
        c3 = ops.Subtract(c3, ops.Multiply(a2, b1));
        c3 = ops.Add(c3, ops.Multiply(a3, b0));
        c3 = ops.Add(c3, ops.Multiply(a4, b7));
        c3 = ops.Subtract(c3, ops.Multiply(a5, b6));
        c3 = ops.Add(c3, ops.Multiply(a6, b5));
        c3 = ops.Subtract(c3, ops.Multiply(a7, b4));

        T c4 = ops.Multiply(a0, b4);
        c4 = ops.Subtract(c4, ops.Multiply(a1, b5));
        c4 = ops.Subtract(c4, ops.Multiply(a2, b6));
        c4 = ops.Subtract(c4, ops.Multiply(a3, b7));
        c4 = ops.Add(c4, ops.Multiply(a4, b0));
        c4 = ops.Add(c4, ops.Multiply(a5, b1));
        c4 = ops.Add(c4, ops.Multiply(a6, b2));
        c4 = ops.Add(c4, ops.Multiply(a7, b3));

        T c5 = ops.Multiply(a0, b5);
        c5 = ops.Add(c5, ops.Multiply(a1, b4));
        c5 = ops.Subtract(c5, ops.Multiply(a2, b7));
        c5 = ops.Add(c5, ops.Multiply(a3, b6));
        c5 = ops.Subtract(c5, ops.Multiply(a4, b1));
        c5 = ops.Add(c5, ops.Multiply(a5, b0));
        c5 = ops.Subtract(c5, ops.Multiply(a6, b3));
        c5 = ops.Add(c5, ops.Multiply(a7, b2));

        T c6 = ops.Multiply(a0, b6);
        c6 = ops.Add(c6, ops.Multiply(a1, b7));
        c6 = ops.Add(c6, ops.Multiply(a2, b4));
        c6 = ops.Subtract(c6, ops.Multiply(a3, b5));
        c6 = ops.Subtract(c6, ops.Multiply(a4, b2));
        c6 = ops.Add(c6, ops.Multiply(a5, b3));
        c6 = ops.Add(c6, ops.Multiply(a6, b0));
        c6 = ops.Subtract(c6, ops.Multiply(a7, b1));

        T c7 = ops.Multiply(a0, b7);
        c7 = ops.Subtract(c7, ops.Multiply(a1, b6));
        c7 = ops.Add(c7, ops.Multiply(a2, b5));
        c7 = ops.Add(c7, ops.Multiply(a3, b4));
        c7 = ops.Subtract(c7, ops.Multiply(a4, b3));
        c7 = ops.Subtract(c7, ops.Multiply(a5, b2));
        c7 = ops.Add(c7, ops.Multiply(a6, b1));
        c7 = ops.Add(c7, ops.Multiply(a7, b0));

        return new Octonion<T>(c0, c1, c2, c3, c4, c5, c6, c7);
    }

    private static Octonion<T> MultiplyFloat(Octonion<T> a, Octonion<T> b)
    {
        float a0 = ToFloat(a.Scalar), a1 = ToFloat(a.E1), a2 = ToFloat(a.E2), a3 = ToFloat(a.E3),
              a4 = ToFloat(a.E4), a5 = ToFloat(a.E5), a6 = ToFloat(a.E6), a7 = ToFloat(a.E7);
        float b0 = ToFloat(b.Scalar), b1 = ToFloat(b.E1), b2 = ToFloat(b.E2), b3 = ToFloat(b.E3),
              b4 = ToFloat(b.E4), b5 = ToFloat(b.E5), b6 = ToFloat(b.E6), b7 = ToFloat(b.E7);

        float c0 = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3 - a4 * b4 - a5 * b5 - a6 * b6 - a7 * b7;
        float c1 = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2 + a4 * b5 - a5 * b4 - a6 * b7 + a7 * b6;
        float c2 = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1 + a4 * b6 + a5 * b7 - a6 * b4 - a7 * b5;
        float c3 = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0 + a4 * b7 - a5 * b6 + a6 * b5 - a7 * b4;
        float c4 = a0 * b4 - a1 * b5 - a2 * b6 - a3 * b7 + a4 * b0 + a5 * b1 + a6 * b2 + a7 * b3;
        float c5 = a0 * b5 + a1 * b4 - a2 * b7 + a3 * b6 - a4 * b1 + a5 * b0 - a6 * b3 + a7 * b2;
        float c6 = a0 * b6 + a1 * b7 + a2 * b4 - a3 * b5 - a4 * b2 + a5 * b3 + a6 * b0 - a7 * b1;
        float c7 = a0 * b7 - a1 * b6 + a2 * b5 + a3 * b4 - a4 * b3 - a5 * b2 + a6 * b1 + a7 * b0;

        return new Octonion<T>(
            FromFloat(c0), FromFloat(c1), FromFloat(c2), FromFloat(c3),
            FromFloat(c4), FromFloat(c5), FromFloat(c6), FromFloat(c7));
    }

    private static Octonion<T> MultiplyDouble(Octonion<T> a, Octonion<T> b)
    {
        double a0 = ToDouble(a.Scalar), a1 = ToDouble(a.E1), a2 = ToDouble(a.E2), a3 = ToDouble(a.E3),
               a4 = ToDouble(a.E4), a5 = ToDouble(a.E5), a6 = ToDouble(a.E6), a7 = ToDouble(a.E7);
        double b0 = ToDouble(b.Scalar), b1 = ToDouble(b.E1), b2 = ToDouble(b.E2), b3 = ToDouble(b.E3),
               b4 = ToDouble(b.E4), b5 = ToDouble(b.E5), b6 = ToDouble(b.E6), b7 = ToDouble(b.E7);

        double c0 = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3 - a4 * b4 - a5 * b5 - a6 * b6 - a7 * b7;
        double c1 = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2 + a4 * b5 - a5 * b4 - a6 * b7 + a7 * b6;
        double c2 = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1 + a4 * b6 + a5 * b7 - a6 * b4 - a7 * b5;
        double c3 = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0 + a4 * b7 - a5 * b6 + a6 * b5 - a7 * b4;
        double c4 = a0 * b4 - a1 * b5 - a2 * b6 - a3 * b7 + a4 * b0 + a5 * b1 + a6 * b2 + a7 * b3;
        double c5 = a0 * b5 + a1 * b4 - a2 * b7 + a3 * b6 - a4 * b1 + a5 * b0 - a6 * b3 + a7 * b2;
        double c6 = a0 * b6 + a1 * b7 + a2 * b4 - a3 * b5 - a4 * b2 + a5 * b3 + a6 * b0 - a7 * b1;
        double c7 = a0 * b7 - a1 * b6 + a2 * b5 + a3 * b4 - a4 * b3 - a5 * b2 + a6 * b1 + a7 * b0;

        return new Octonion<T>(
            FromDouble(c0), FromDouble(c1), FromDouble(c2), FromDouble(c3),
            FromDouble(c4), FromDouble(c5), FromDouble(c6), FromDouble(c7));
    }

    public static Octonion<T> operator /(Octonion<T> a, Octonion<T> b)
        => a * b.Inverse();

    public static bool operator ==(Octonion<T> left, Octonion<T> right) => left.Equals(right);

    public static bool operator !=(Octonion<T> left, Octonion<T> right) => !left.Equals(right);

    public bool Equals(Octonion<T> other)
    {
        var ops = Ops;
        return ops.Equals(Scalar, other.Scalar) &&
               ops.Equals(E1, other.E1) &&
               ops.Equals(E2, other.E2) &&
               ops.Equals(E3, other.E3) &&
               ops.Equals(E4, other.E4) &&
               ops.Equals(E5, other.E5) &&
               ops.Equals(E6, other.E6) &&
               ops.Equals(E7, other.E7);
    }

    public override bool Equals(object? obj) => obj is Octonion<T> other && Equals(other);

    public override int GetHashCode()
    {
        unchecked
        {
            int hash = 17;
            hash = hash * 23 + (Scalar?.GetHashCode() ?? 0);
            hash = hash * 23 + (E1?.GetHashCode() ?? 0);
            hash = hash * 23 + (E2?.GetHashCode() ?? 0);
            hash = hash * 23 + (E3?.GetHashCode() ?? 0);
            hash = hash * 23 + (E4?.GetHashCode() ?? 0);
            hash = hash * 23 + (E5?.GetHashCode() ?? 0);
            hash = hash * 23 + (E6?.GetHashCode() ?? 0);
            hash = hash * 23 + (E7?.GetHashCode() ?? 0);
            return hash;
        }
    }

    public override string ToString()
    {
        return $"{Scalar} + {E1}e1 + {E2}e2 + {E3}e3 + {E4}e4 + {E5}e5 + {E6}e6 + {E7}e7";
    }
}
