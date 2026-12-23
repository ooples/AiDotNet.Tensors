using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the inverse tangent function (atan(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct AtanOperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes atan(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => Math.Atan(x);

#if NET8_0_OR_GREATER
    private const double Sqrt3 = 1.73205080756887729353;
    private const double TanPi12 = 0.26794919243112270647;
    private const double Tan5Pi12 = 3.73205080756887729353;
    private const double PiOver6 = 0.52359877559829887308;
    private const double PiOver3 = 1.04719755119659774615;
    private const double PiOver2 = 1.57079632679489661923;
    private const double C1 = -0.33333333333333333333;
    private const double C2 = 0.2;
    private const double C3 = -0.14285714285714285714;
    private const double C4 = 0.11111111111111111111;
    private const double C5 = -0.09090909090909090909;
    private const double C6 = 0.07692307692307692308;
    private const double C7 = -0.06666666666666666667;
    private const double C8 = 0.05882352941176470588;
    private const double C9 = -0.05263157894736842105;
    private const double C10 = 0.04761904761904761905;
    private const double C11 = -0.04347826086956521739;
    private const double C12 = 0.04;
    private const double C13 = -0.03703703703703703704;

    /// <summary>
    /// Computes atan(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        var isNan = ~Vector128.Equals(x, x);
        var ax = Vector128.Abs(x);
        var signBit = x.AsUInt64() & Vector128.Create(0x8000000000000000UL);

        var gtTanPi12 = Vector128.GreaterThan(ax, Vector128.Create(TanPi12));
        var gtOne = Vector128.GreaterThan(ax, Vector128<double>.One);
        var gtTan5Pi12 = Vector128.GreaterThan(ax, Vector128.Create(Tan5Pi12));

        var z1 = (ax * Vector128.Create(Sqrt3) - Vector128<double>.One) / (ax + Vector128.Create(Sqrt3));
        var z2 = (ax - Vector128.Create(Sqrt3)) / (Vector128<double>.One + Vector128.Create(Sqrt3) * ax);
        var z3 = -Vector128<double>.One / ax;

        var z = Vector128.ConditionalSelect(gtTanPi12, z1, ax);
        var off = Vector128.ConditionalSelect(gtTanPi12, Vector128.Create(PiOver6), Vector128<double>.Zero);
        z = Vector128.ConditionalSelect(gtOne, z2, z);
        off = Vector128.ConditionalSelect(gtOne, Vector128.Create(PiOver3), off);
        z = Vector128.ConditionalSelect(gtTan5Pi12, z3, z);
        off = Vector128.ConditionalSelect(gtTan5Pi12, Vector128.Create(PiOver2), off);

        var zz = z * z;
        var poly = Vector128.Create(C13) * zz + Vector128.Create(C12);
        poly = poly * zz + Vector128.Create(C11);
        poly = poly * zz + Vector128.Create(C10);
        poly = poly * zz + Vector128.Create(C9);
        poly = poly * zz + Vector128.Create(C8);
        poly = poly * zz + Vector128.Create(C7);
        poly = poly * zz + Vector128.Create(C6);
        poly = poly * zz + Vector128.Create(C5);
        poly = poly * zz + Vector128.Create(C4);
        poly = poly * zz + Vector128.Create(C3);
        poly = poly * zz + Vector128.Create(C2);
        poly = poly * zz + Vector128.Create(C1);

        var absRes = off + z * (Vector128<double>.One + zz * poly);
        var result = (absRes.AsUInt64() | signBit).AsDouble();
        return Vector128.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes atan(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        var isNan = ~Vector256.Equals(x, x);
        var ax = Vector256.Abs(x);
        var signBit = x.AsUInt64() & Vector256.Create(0x8000000000000000UL);

        var gtTanPi12 = Vector256.GreaterThan(ax, Vector256.Create(TanPi12));
        var gtOne = Vector256.GreaterThan(ax, Vector256<double>.One);
        var gtTan5Pi12 = Vector256.GreaterThan(ax, Vector256.Create(Tan5Pi12));

        var z1 = (ax * Vector256.Create(Sqrt3) - Vector256<double>.One) / (ax + Vector256.Create(Sqrt3));
        var z2 = (ax - Vector256.Create(Sqrt3)) / (Vector256<double>.One + Vector256.Create(Sqrt3) * ax);
        var z3 = -Vector256<double>.One / ax;

        var z = Vector256.ConditionalSelect(gtTanPi12, z1, ax);
        var off = Vector256.ConditionalSelect(gtTanPi12, Vector256.Create(PiOver6), Vector256<double>.Zero);
        z = Vector256.ConditionalSelect(gtOne, z2, z);
        off = Vector256.ConditionalSelect(gtOne, Vector256.Create(PiOver3), off);
        z = Vector256.ConditionalSelect(gtTan5Pi12, z3, z);
        off = Vector256.ConditionalSelect(gtTan5Pi12, Vector256.Create(PiOver2), off);

        var zz = z * z;
        var poly = Vector256.Create(C13) * zz + Vector256.Create(C12);
        poly = poly * zz + Vector256.Create(C11);
        poly = poly * zz + Vector256.Create(C10);
        poly = poly * zz + Vector256.Create(C9);
        poly = poly * zz + Vector256.Create(C8);
        poly = poly * zz + Vector256.Create(C7);
        poly = poly * zz + Vector256.Create(C6);
        poly = poly * zz + Vector256.Create(C5);
        poly = poly * zz + Vector256.Create(C4);
        poly = poly * zz + Vector256.Create(C3);
        poly = poly * zz + Vector256.Create(C2);
        poly = poly * zz + Vector256.Create(C1);

        var absRes = off + z * (Vector256<double>.One + zz * poly);
        var result = (absRes.AsUInt64() | signBit).AsDouble();
        return Vector256.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes atan(x) for a Vector512 of doubles (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector512<double> Invoke(Vector512<double> x)
    {
        return Vector512.Create(Invoke(x.GetLower()), Invoke(x.GetUpper()));
    }
#elif NET5_0_OR_GREATER
    public Vector128<double> Invoke(Vector128<double> x)
    {
        Span<double> values = stackalloc double[Vector128<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Atan(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Atan(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Atan(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the inverse tangent function (atan(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct AtanOperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes atan(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => MathF.Atan(x);

#if NET8_0_OR_GREATER
    private const float TanPi8 = 0.41421356f;
    private const float Tan3Pi8 = 2.41421356f;
    private const float PiOver4 = 0.78539816f;
    private const float PiOver2 = 1.57079633f;
    private const float C1 = -0.33333334f;
    private const float C2 = 0.2f;
    private const float C3 = -0.14285715f;
    private const float C4 = 0.11111111f;
    private const float C5 = -0.09090909f;
    private const float C6 = 0.07692308f;

    /// <summary>
    /// Computes atan(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        var isNan = ~Vector128.Equals(x, x);
        var ax = Vector128.Abs(x);
        var signBit = x.AsUInt32() & Vector128.Create(0x80000000U);

        var gtTanPi8 = Vector128.GreaterThan(ax, Vector128.Create(TanPi8));
        var gtTan3Pi8 = Vector128.GreaterThan(ax, Vector128.Create(Tan3Pi8));

        var z1 = (ax - Vector128<float>.One) / (ax + Vector128<float>.One);
        var z2 = -Vector128<float>.One / ax;

        var z = Vector128.ConditionalSelect(gtTanPi8, z1, ax);
        var off = Vector128.ConditionalSelect(gtTanPi8, Vector128.Create(PiOver4), Vector128<float>.Zero);
        z = Vector128.ConditionalSelect(gtTan3Pi8, z2, z);
        off = Vector128.ConditionalSelect(gtTan3Pi8, Vector128.Create(PiOver2), off);

        var zz = z * z;
        var poly = Vector128.Create(C6) * zz + Vector128.Create(C5);
        poly = poly * zz + Vector128.Create(C4);
        poly = poly * zz + Vector128.Create(C3);
        poly = poly * zz + Vector128.Create(C2);
        poly = poly * zz + Vector128.Create(C1);

        var absRes = off + z * (Vector128<float>.One + zz * poly);
        var result = (absRes.AsUInt32() | signBit).AsSingle();
        return Vector128.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes atan(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        var isNan = ~Vector256.Equals(x, x);
        var ax = Vector256.Abs(x);
        var signBit = x.AsUInt32() & Vector256.Create(0x80000000U);

        var gtTanPi8 = Vector256.GreaterThan(ax, Vector256.Create(TanPi8));
        var gtTan3Pi8 = Vector256.GreaterThan(ax, Vector256.Create(Tan3Pi8));

        var z1 = (ax - Vector256<float>.One) / (ax + Vector256<float>.One);
        var z2 = -Vector256<float>.One / ax;

        var z = Vector256.ConditionalSelect(gtTanPi8, z1, ax);
        var off = Vector256.ConditionalSelect(gtTanPi8, Vector256.Create(PiOver4), Vector256<float>.Zero);
        z = Vector256.ConditionalSelect(gtTan3Pi8, z2, z);
        off = Vector256.ConditionalSelect(gtTan3Pi8, Vector256.Create(PiOver2), off);

        var zz = z * z;
        var poly = Vector256.Create(C6) * zz + Vector256.Create(C5);
        poly = poly * zz + Vector256.Create(C4);
        poly = poly * zz + Vector256.Create(C3);
        poly = poly * zz + Vector256.Create(C2);
        poly = poly * zz + Vector256.Create(C1);

        var absRes = off + z * (Vector256<float>.One + zz * poly);
        var result = (absRes.AsUInt32() | signBit).AsSingle();
        return Vector256.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes atan(x) for a Vector512 of floats (16 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector512<float> Invoke(Vector512<float> x)
    {
        return Vector512.Create(Invoke(x.GetLower()), Invoke(x.GetUpper()));
    }
#elif NET5_0_OR_GREATER
    public Vector128<float> Invoke(Vector128<float> x)
    {
        Span<float> values = stackalloc float[Vector128<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Atan(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Atan(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Atan(values[i]);
        return Vector512.Create(values);
    }
#endif
}
