using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the inverse hyperbolic sine function (asinh(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct AsinhOperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes asinh(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x)
    {
#if NET5_0_OR_GREATER
        return Math.Asinh(x);
#else
        return Math.Log(x + Math.Sqrt(x * x + 1.0));
#endif
    }

#if NET8_0_OR_GREATER
    private const double Sqrt2 = 1.4142135623730950488;
    private const double Ln2 = 0.69314718055994530942;
    private const double LargeThreshold = 1e8;
    private const double SmallThreshold = 0.25;
    private const double S1 = -0.16666666666666666;
    private const double S2 = 0.075;
    private const double S3 = -0.044642857142857144;
    private const double S4 = 0.030381944444444444;
    private const double S5 = -0.02237215909090909;
    private const double S6 = 0.017352764423076924;
    private const double S7 = -0.01396484375;
    private const double S8 = 0.011551800896139706;
    private const double L1 = 0.33333333333333333333;
    private const double L2 = 0.2;
    private const double L3 = 0.14285714285714285714;
    private const double L4 = 0.11111111111111111111;
    private const double L5 = 0.09090909090909090909;
    private const double L6 = 0.07692307692307692308;
    private const double L7 = 0.06666666666666666667;
    private const double L8 = 0.05882352941176470588;
    private const double L9 = 0.05263157894736842105;
    private const double S9 = -12155.0 / (65536.0 * 19.0);

    /// <summary>
    /// Computes asinh(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        var isNan = ~Vector128.Equals(x, x);
        var ax = Vector128.Abs(x);
        var signBit = x.AsUInt64() & Vector128.Create(0x8000000000000000UL);
        var isInf = Vector128.Equals(ax, Vector128.Create(double.PositiveInfinity));
        var isSmall = Vector128.LessThan(ax, Vector128.Create(SmallThreshold));
        var isLarge = Vector128.GreaterThan(ax, Vector128.Create(LargeThreshold));

        var x2 = ax * ax;
        var sp = Vector128.Create(S9) * x2 + Vector128.Create(S8);
        sp = sp * x2 + Vector128.Create(S7);
        sp = sp * x2 + Vector128.Create(S6);
        sp = sp * x2 + Vector128.Create(S5);
        sp = sp * x2 + Vector128.Create(S4);
        sp = sp * x2 + Vector128.Create(S3);
        sp = sp * x2 + Vector128.Create(S2);
        sp = sp * x2 + Vector128.Create(S1);
        var smallAbs = ax * (Vector128<double>.One + x2 * sp);

        var y = Vector128.ConditionalSelect(isLarge, ax, ax + Vector128.Sqrt(x2 + Vector128<double>.One));
        var bits = y.AsInt64();
        var e = Vector128.ConvertToDouble(Vector128.ShiftRightLogical(bits, 52) - Vector128.Create(1023L));
        var m = ((bits & Vector128.Create(0x000FFFFFFFFFFFFFL)) | Vector128.Create(0x3FF0000000000000L)).AsDouble();
        var gtSqrt2 = Vector128.GreaterThan(m, Vector128.Create(Sqrt2));
        m = Vector128.ConditionalSelect(gtSqrt2, m * Vector128.Create(0.5), m);
        e = Vector128.ConditionalSelect(gtSqrt2, e + Vector128<double>.One, e);
        var u = (m - Vector128<double>.One) / (m + Vector128<double>.One);
        var u2 = u * u;
        var lp = Vector128.Create(L9) * u2 + Vector128.Create(L8);
        lp = lp * u2 + Vector128.Create(L7);
        lp = lp * u2 + Vector128.Create(L6);
        lp = lp * u2 + Vector128.Create(L5);
        lp = lp * u2 + Vector128.Create(L4);
        lp = lp * u2 + Vector128.Create(L3);
        lp = lp * u2 + Vector128.Create(L2);
        lp = lp * u2 + Vector128.Create(L1);
        var lnY = e * Vector128.Create(Ln2) + (u + u) * (Vector128<double>.One + u2 * lp);
        var logAbs = Vector128.ConditionalSelect(isLarge, lnY + Vector128.Create(Ln2), lnY);

        var absRes = Vector128.ConditionalSelect(isSmall, smallAbs, logAbs);
        absRes = Vector128.ConditionalSelect(isInf, Vector128.Create(double.PositiveInfinity), absRes);
        var result = (absRes.AsUInt64() | signBit).AsDouble();
        return Vector128.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes asinh(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        var isNan = ~Vector256.Equals(x, x);
        var ax = Vector256.Abs(x);
        var signBit = x.AsUInt64() & Vector256.Create(0x8000000000000000UL);
        var isInf = Vector256.Equals(ax, Vector256.Create(double.PositiveInfinity));
        var isSmall = Vector256.LessThan(ax, Vector256.Create(SmallThreshold));
        var isLarge = Vector256.GreaterThan(ax, Vector256.Create(LargeThreshold));

        var x2 = ax * ax;
        var sp = Vector256.Create(S9) * x2 + Vector256.Create(S8);
        sp = sp * x2 + Vector256.Create(S7);
        sp = sp * x2 + Vector256.Create(S6);
        sp = sp * x2 + Vector256.Create(S5);
        sp = sp * x2 + Vector256.Create(S4);
        sp = sp * x2 + Vector256.Create(S3);
        sp = sp * x2 + Vector256.Create(S2);
        sp = sp * x2 + Vector256.Create(S1);
        var smallAbs = ax * (Vector256<double>.One + x2 * sp);

        var y = Vector256.ConditionalSelect(isLarge, ax, ax + Vector256.Sqrt(x2 + Vector256<double>.One));
        var bits = y.AsInt64();
        var e = Vector256.ConvertToDouble(Vector256.ShiftRightLogical(bits, 52) - Vector256.Create(1023L));
        var m = ((bits & Vector256.Create(0x000FFFFFFFFFFFFFL)) | Vector256.Create(0x3FF0000000000000L)).AsDouble();
        var gtSqrt2 = Vector256.GreaterThan(m, Vector256.Create(Sqrt2));
        m = Vector256.ConditionalSelect(gtSqrt2, m * Vector256.Create(0.5), m);
        e = Vector256.ConditionalSelect(gtSqrt2, e + Vector256<double>.One, e);
        var u = (m - Vector256<double>.One) / (m + Vector256<double>.One);
        var u2 = u * u;
        var lp = Vector256.Create(L9) * u2 + Vector256.Create(L8);
        lp = lp * u2 + Vector256.Create(L7);
        lp = lp * u2 + Vector256.Create(L6);
        lp = lp * u2 + Vector256.Create(L5);
        lp = lp * u2 + Vector256.Create(L4);
        lp = lp * u2 + Vector256.Create(L3);
        lp = lp * u2 + Vector256.Create(L2);
        lp = lp * u2 + Vector256.Create(L1);
        var lnY = e * Vector256.Create(Ln2) + (u + u) * (Vector256<double>.One + u2 * lp);
        var logAbs = Vector256.ConditionalSelect(isLarge, lnY + Vector256.Create(Ln2), lnY);

        var absRes = Vector256.ConditionalSelect(isSmall, smallAbs, logAbs);
        absRes = Vector256.ConditionalSelect(isInf, Vector256.Create(double.PositiveInfinity), absRes);
        var result = (absRes.AsUInt64() | signBit).AsDouble();
        return Vector256.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes asinh(x) for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = Math.Asinh(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Asinh(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Asinh(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the inverse hyperbolic sine function (asinh(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct AsinhOperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes asinh(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x)
    {
#if NET5_0_OR_GREATER
        return MathF.Asinh(x);
#else
        return (float)Math.Log(x + Math.Sqrt(x * x + 1f));
#endif
    }

#if NET8_0_OR_GREATER
    private const float Sqrt2 = 1.41421356f;
    private const float Ln2 = 0.69314718f;
    private const float LargeThreshold = 1e4f;
    private const float SmallThreshold = 0.25f;
    private const float S1 = -0.16666667f;
    private const float S2 = 0.075f;
    private const float S3 = -0.044642858f;
    private const float S4 = 0.030381944f;
    private const float L1 = 0.33333334f;
    private const float L2 = 0.2f;
    private const float L3 = 0.14285715f;
    private const float L4 = 0.11111111f;

    /// <summary>
    /// Computes asinh(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        var isNan = ~Vector128.Equals(x, x);
        var ax = Vector128.Abs(x);
        var signBit = x.AsUInt32() & Vector128.Create(0x80000000U);
        var isInf = Vector128.Equals(ax, Vector128.Create(float.PositiveInfinity));
        var isSmall = Vector128.LessThan(ax, Vector128.Create(SmallThreshold));
        var isLarge = Vector128.GreaterThan(ax, Vector128.Create(LargeThreshold));

        var x2 = ax * ax;
        var sp = Vector128.Create(S4) * x2 + Vector128.Create(S3);
        sp = sp * x2 + Vector128.Create(S2);
        sp = sp * x2 + Vector128.Create(S1);
        var smallAbs = ax * (Vector128<float>.One + x2 * sp);

        var y = Vector128.ConditionalSelect(isLarge, ax, ax + Vector128.Sqrt(x2 + Vector128<float>.One));
        var bits = y.AsInt32();
        var e = Vector128.ConvertToSingle(Vector128.ShiftRightLogical(bits, 23) - Vector128.Create(127));
        var m = ((bits & Vector128.Create(0x007FFFFF)) | Vector128.Create(0x3F800000)).AsSingle();
        var gtSqrt2 = Vector128.GreaterThan(m, Vector128.Create(Sqrt2));
        m = Vector128.ConditionalSelect(gtSqrt2, m * Vector128.Create(0.5f), m);
        e = Vector128.ConditionalSelect(gtSqrt2, e + Vector128<float>.One, e);
        var u = (m - Vector128<float>.One) / (m + Vector128<float>.One);
        var u2 = u * u;
        var lp = Vector128.Create(L4) * u2 + Vector128.Create(L3);
        lp = lp * u2 + Vector128.Create(L2);
        lp = lp * u2 + Vector128.Create(L1);
        var lnY = e * Vector128.Create(Ln2) + (u + u) * (Vector128<float>.One + u2 * lp);
        var logAbs = Vector128.ConditionalSelect(isLarge, lnY + Vector128.Create(Ln2), lnY);

        var absRes = Vector128.ConditionalSelect(isSmall, smallAbs, logAbs);
        absRes = Vector128.ConditionalSelect(isInf, Vector128.Create(float.PositiveInfinity), absRes);
        var result = (absRes.AsUInt32() | signBit).AsSingle();
        return Vector128.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes asinh(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        var isNan = ~Vector256.Equals(x, x);
        var ax = Vector256.Abs(x);
        var signBit = x.AsUInt32() & Vector256.Create(0x80000000U);
        var isInf = Vector256.Equals(ax, Vector256.Create(float.PositiveInfinity));
        var isSmall = Vector256.LessThan(ax, Vector256.Create(SmallThreshold));
        var isLarge = Vector256.GreaterThan(ax, Vector256.Create(LargeThreshold));

        var x2 = ax * ax;
        var sp = Vector256.Create(S4) * x2 + Vector256.Create(S3);
        sp = sp * x2 + Vector256.Create(S2);
        sp = sp * x2 + Vector256.Create(S1);
        var smallAbs = ax * (Vector256<float>.One + x2 * sp);

        var y = Vector256.ConditionalSelect(isLarge, ax, ax + Vector256.Sqrt(x2 + Vector256<float>.One));
        var bits = y.AsInt32();
        var e = Vector256.ConvertToSingle(Vector256.ShiftRightLogical(bits, 23) - Vector256.Create(127));
        var m = ((bits & Vector256.Create(0x007FFFFF)) | Vector256.Create(0x3F800000)).AsSingle();
        var gtSqrt2 = Vector256.GreaterThan(m, Vector256.Create(Sqrt2));
        m = Vector256.ConditionalSelect(gtSqrt2, m * Vector256.Create(0.5f), m);
        e = Vector256.ConditionalSelect(gtSqrt2, e + Vector256<float>.One, e);
        var u = (m - Vector256<float>.One) / (m + Vector256<float>.One);
        var u2 = u * u;
        var lp = Vector256.Create(L4) * u2 + Vector256.Create(L3);
        lp = lp * u2 + Vector256.Create(L2);
        lp = lp * u2 + Vector256.Create(L1);
        var lnY = e * Vector256.Create(Ln2) + (u + u) * (Vector256<float>.One + u2 * lp);
        var logAbs = Vector256.ConditionalSelect(isLarge, lnY + Vector256.Create(Ln2), lnY);

        var absRes = Vector256.ConditionalSelect(isSmall, smallAbs, logAbs);
        absRes = Vector256.ConditionalSelect(isInf, Vector256.Create(float.PositiveInfinity), absRes);
        var result = (absRes.AsUInt32() | signBit).AsSingle();
        return Vector256.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes asinh(x) for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Asinh(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Asinh(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Asinh(values[i]);
        return Vector512.Create(values);
    }
#endif
}
