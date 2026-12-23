using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the inverse hyperbolic tangent function (atanh(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct AtanhOperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes atanh(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x)
    {
#if NET5_0_OR_GREATER
        return Math.Atanh(x);
#else
        if (Math.Abs(x) >= 1.0)
            return Math.Abs(x) == 1.0 ? (x > 0 ? double.PositiveInfinity : double.NegativeInfinity) : double.NaN;
        return 0.5 * Math.Log((1.0 + x) / (1.0 - x));
#endif
    }

#if NET8_0_OR_GREATER
    private const double Sqrt2 = 1.4142135623730950488;
    private const double Ln2 = 0.69314718055994530942;
    private const double SmallThreshold = 0.25;
    private const double L1 = 0.33333333333333333333;
    private const double L2 = 0.2;
    private const double L3 = 0.14285714285714285714;
    private const double L4 = 0.11111111111111111111;
    private const double L5 = 0.09090909090909090909;
    private const double L6 = 0.07692307692307692308;
    private const double L7 = 0.06666666666666666667;
    private const double L8 = 0.05882352941176470588;
    private const double L9 = 0.05263157894736842105;

    /// <summary>
    /// Computes atanh(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        var ax = Vector128.Abs(x);
        var signBit = x.AsUInt64() & Vector128.Create(0x8000000000000000UL);
        var isInvalid = ~Vector128.LessThanOrEqual(ax, Vector128<double>.One);
        var isOne = Vector128.Equals(ax, Vector128<double>.One);
        var isSmall = Vector128.LessThan(ax, Vector128.Create(SmallThreshold));

        var y = (Vector128<double>.One + ax) / Vector128.Max(Vector128<double>.One - ax, Vector128.Create(1e-300));
        var bits = y.AsInt64();
        var e = Vector128.ConvertToDouble(Vector128.ShiftRightLogical(bits, 52) - Vector128.Create(1023L));
        var m = ((bits & Vector128.Create(0x000FFFFFFFFFFFFFL)) | Vector128.Create(0x3FF0000000000000L)).AsDouble();
        var gtSqrt2 = Vector128.GreaterThan(m, Vector128.Create(Sqrt2));
        m = Vector128.ConditionalSelect(gtSqrt2, m * Vector128.Create(0.5), m);
        e = Vector128.ConditionalSelect(gtSqrt2, e + Vector128<double>.One, e);
        var uLarge = (m - Vector128<double>.One) / (m + Vector128<double>.One);

        var u = Vector128.ConditionalSelect(isSmall, ax, uLarge);
        var u2 = u * u;
        var lp = Vector128.Create(L9) * u2 + Vector128.Create(L8);
        lp = lp * u2 + Vector128.Create(L7);
        lp = lp * u2 + Vector128.Create(L6);
        lp = lp * u2 + Vector128.Create(L5);
        lp = lp * u2 + Vector128.Create(L4);
        lp = lp * u2 + Vector128.Create(L3);
        lp = lp * u2 + Vector128.Create(L2);
        lp = lp * u2 + Vector128.Create(L1);
        var atanhPart = u * (Vector128<double>.One + u2 * lp);

        var absRes = Vector128.ConditionalSelect(isSmall, atanhPart, Vector128.Create(0.5 * Ln2) * e + atanhPart);
        absRes = Vector128.ConditionalSelect(isOne, Vector128.Create(double.PositiveInfinity), absRes);
        var result = (absRes.AsUInt64() | signBit).AsDouble();
        return Vector128.ConditionalSelect(isInvalid, Vector128.Create(double.NaN), result);
    }

    /// <summary>
    /// Computes atanh(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        var ax = Vector256.Abs(x);
        var signBit = x.AsUInt64() & Vector256.Create(0x8000000000000000UL);
        var isInvalid = ~Vector256.LessThanOrEqual(ax, Vector256<double>.One);
        var isOne = Vector256.Equals(ax, Vector256<double>.One);
        var isSmall = Vector256.LessThan(ax, Vector256.Create(SmallThreshold));

        var y = (Vector256<double>.One + ax) / Vector256.Max(Vector256<double>.One - ax, Vector256.Create(1e-300));
        var bits = y.AsInt64();
        var e = Vector256.ConvertToDouble(Vector256.ShiftRightLogical(bits, 52) - Vector256.Create(1023L));
        var m = ((bits & Vector256.Create(0x000FFFFFFFFFFFFFL)) | Vector256.Create(0x3FF0000000000000L)).AsDouble();
        var gtSqrt2 = Vector256.GreaterThan(m, Vector256.Create(Sqrt2));
        m = Vector256.ConditionalSelect(gtSqrt2, m * Vector256.Create(0.5), m);
        e = Vector256.ConditionalSelect(gtSqrt2, e + Vector256<double>.One, e);
        var uLarge = (m - Vector256<double>.One) / (m + Vector256<double>.One);

        var u = Vector256.ConditionalSelect(isSmall, ax, uLarge);
        var u2 = u * u;
        var lp = Vector256.Create(L9) * u2 + Vector256.Create(L8);
        lp = lp * u2 + Vector256.Create(L7);
        lp = lp * u2 + Vector256.Create(L6);
        lp = lp * u2 + Vector256.Create(L5);
        lp = lp * u2 + Vector256.Create(L4);
        lp = lp * u2 + Vector256.Create(L3);
        lp = lp * u2 + Vector256.Create(L2);
        lp = lp * u2 + Vector256.Create(L1);
        var atanhPart = u * (Vector256<double>.One + u2 * lp);

        var absRes = Vector256.ConditionalSelect(isSmall, atanhPart, Vector256.Create(0.5 * Ln2) * e + atanhPart);
        absRes = Vector256.ConditionalSelect(isOne, Vector256.Create(double.PositiveInfinity), absRes);
        var result = (absRes.AsUInt64() | signBit).AsDouble();
        return Vector256.ConditionalSelect(isInvalid, Vector256.Create(double.NaN), result);
    }

    /// <summary>
    /// Computes atanh(x) for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = Math.Atanh(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Atanh(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Atanh(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the inverse hyperbolic tangent function (atanh(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct AtanhOperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes atanh(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x)
    {
#if NET5_0_OR_GREATER
        return MathF.Atanh(x);
#else
        if (Math.Abs(x) >= 1f)
            return Math.Abs(x) == 1f ? (x > 0 ? float.PositiveInfinity : float.NegativeInfinity) : float.NaN;
        return (float)(0.5 * Math.Log((1.0 + x) / (1.0 - x)));
#endif
    }

#if NET8_0_OR_GREATER
    private const float Sqrt2 = 1.41421356f;
    private const float Ln2 = 0.69314718f;
    private const float SmallThreshold = 0.25f;
    private const float L1 = 0.33333334f;
    private const float L2 = 0.2f;
    private const float L3 = 0.14285715f;
    private const float L4 = 0.11111111f;

    /// <summary>
    /// Computes atanh(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        var ax = Vector128.Abs(x);
        var signBit = x.AsUInt32() & Vector128.Create(0x80000000U);
        var isInvalid = ~Vector128.LessThanOrEqual(ax, Vector128<float>.One);
        var isOne = Vector128.Equals(ax, Vector128<float>.One);
        var isSmall = Vector128.LessThan(ax, Vector128.Create(SmallThreshold));

        var y = (Vector128<float>.One + ax) / Vector128.Max(Vector128<float>.One - ax, Vector128.Create(1e-37f));
        var bits = y.AsInt32();
        var e = Vector128.ConvertToSingle(Vector128.ShiftRightLogical(bits, 23) - Vector128.Create(127));
        var m = ((bits & Vector128.Create(0x007FFFFF)) | Vector128.Create(0x3F800000)).AsSingle();
        var gtSqrt2 = Vector128.GreaterThan(m, Vector128.Create(Sqrt2));
        m = Vector128.ConditionalSelect(gtSqrt2, m * Vector128.Create(0.5f), m);
        e = Vector128.ConditionalSelect(gtSqrt2, e + Vector128<float>.One, e);
        var uLarge = (m - Vector128<float>.One) / (m + Vector128<float>.One);

        var u = Vector128.ConditionalSelect(isSmall, ax, uLarge);
        var u2 = u * u;
        var lp = Vector128.Create(L4) * u2 + Vector128.Create(L3);
        lp = lp * u2 + Vector128.Create(L2);
        lp = lp * u2 + Vector128.Create(L1);
        var atanhPart = u * (Vector128<float>.One + u2 * lp);

        var absRes = Vector128.ConditionalSelect(isSmall, atanhPart, Vector128.Create(0.5f * Ln2) * e + atanhPart);
        absRes = Vector128.ConditionalSelect(isOne, Vector128.Create(float.PositiveInfinity), absRes);
        var result = (absRes.AsUInt32() | signBit).AsSingle();
        return Vector128.ConditionalSelect(isInvalid, Vector128.Create(float.NaN), result);
    }

    /// <summary>
    /// Computes atanh(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        var ax = Vector256.Abs(x);
        var signBit = x.AsUInt32() & Vector256.Create(0x80000000U);
        var isInvalid = ~Vector256.LessThanOrEqual(ax, Vector256<float>.One);
        var isOne = Vector256.Equals(ax, Vector256<float>.One);
        var isSmall = Vector256.LessThan(ax, Vector256.Create(SmallThreshold));

        var y = (Vector256<float>.One + ax) / Vector256.Max(Vector256<float>.One - ax, Vector256.Create(1e-37f));
        var bits = y.AsInt32();
        var e = Vector256.ConvertToSingle(Vector256.ShiftRightLogical(bits, 23) - Vector256.Create(127));
        var m = ((bits & Vector256.Create(0x007FFFFF)) | Vector256.Create(0x3F800000)).AsSingle();
        var gtSqrt2 = Vector256.GreaterThan(m, Vector256.Create(Sqrt2));
        m = Vector256.ConditionalSelect(gtSqrt2, m * Vector256.Create(0.5f), m);
        e = Vector256.ConditionalSelect(gtSqrt2, e + Vector256<float>.One, e);
        var uLarge = (m - Vector256<float>.One) / (m + Vector256<float>.One);

        var u = Vector256.ConditionalSelect(isSmall, ax, uLarge);
        var u2 = u * u;
        var lp = Vector256.Create(L4) * u2 + Vector256.Create(L3);
        lp = lp * u2 + Vector256.Create(L2);
        lp = lp * u2 + Vector256.Create(L1);
        var atanhPart = u * (Vector256<float>.One + u2 * lp);

        var absRes = Vector256.ConditionalSelect(isSmall, atanhPart, Vector256.Create(0.5f * Ln2) * e + atanhPart);
        absRes = Vector256.ConditionalSelect(isOne, Vector256.Create(float.PositiveInfinity), absRes);
        var result = (absRes.AsUInt32() | signBit).AsSingle();
        return Vector256.ConditionalSelect(isInvalid, Vector256.Create(float.NaN), result);
    }

    /// <summary>
    /// Computes atanh(x) for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Atanh(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Atanh(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Atanh(values[i]);
        return Vector512.Create(values);
    }
#endif
}
