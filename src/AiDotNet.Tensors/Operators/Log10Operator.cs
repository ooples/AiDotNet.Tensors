using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the base-10 logarithm function (log10(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct Log10OperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes log10(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => Math.Log10(x);

#if NET8_0_OR_GREATER
    private const double Sqrt2 = 1.4142135623730950488;
    private const double Log10Of2 = 0.30102999566398119521;
    private const double Log10OfE = 0.43429448190325182765;
    private const double TwoPow52 = 4503599627370496.0;
    private const double MinNormal = 2.2250738585072014e-308;
    private const double C1 = 0.33333333333333333333;
    private const double C2 = 0.2;
    private const double C3 = 0.14285714285714285714;
    private const double C4 = 0.11111111111111111111;
    private const double C5 = 0.09090909090909090909;
    private const double C6 = 0.07692307692307692308;
    private const double C7 = 0.06666666666666666667;
    private const double C8 = 0.05882352941176470588;
    private const double C9 = 0.05263157894736842105;

    /// <summary>
    /// Computes log10(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        var isZero = Vector128.Equals(x, Vector128<double>.Zero);
        var isNegOrNan = ~Vector128.GreaterThanOrEqual(x, Vector128<double>.Zero);
        var isPosInf = Vector128.Equals(x, Vector128.Create(double.PositiveInfinity));

        var isSubnormal = Vector128.LessThan(x, Vector128.Create(MinNormal)) & ~isZero & ~isNegOrNan;
        var xs = Vector128.ConditionalSelect(isSubnormal, x * Vector128.Create(TwoPow52), x);
        var subAdjust = Vector128.ConditionalSelect(isSubnormal, Vector128.Create(-52.0), Vector128<double>.Zero);

        var bits = xs.AsInt64();
        var expBits = Vector128.ShiftRightLogical(bits, 52) - Vector128.Create(1023L);
        var e = Vector128.ConvertToDouble(expBits) + subAdjust;

        var mantBits = (bits & Vector128.Create(0x000FFFFFFFFFFFFFL)) | Vector128.Create(0x3FF0000000000000L);
        var m = mantBits.AsDouble();

        var gtSqrt2 = Vector128.GreaterThan(m, Vector128.Create(Sqrt2));
        m = Vector128.ConditionalSelect(gtSqrt2, m * Vector128.Create(0.5), m);
        e = Vector128.ConditionalSelect(gtSqrt2, e + Vector128<double>.One, e);

        var u = (m - Vector128<double>.One) / (m + Vector128<double>.One);
        var u2 = u * u;
        var poly = Vector128.Create(C9) * u2 + Vector128.Create(C8);
        poly = poly * u2 + Vector128.Create(C7);
        poly = poly * u2 + Vector128.Create(C6);
        poly = poly * u2 + Vector128.Create(C5);
        poly = poly * u2 + Vector128.Create(C4);
        poly = poly * u2 + Vector128.Create(C3);
        poly = poly * u2 + Vector128.Create(C2);
        poly = poly * u2 + Vector128.Create(C1);
        var lnM = (u + u) * (Vector128<double>.One + u2 * poly);

        var result = e * Vector128.Create(Log10Of2) + lnM * Vector128.Create(Log10OfE);
        result = Vector128.ConditionalSelect(isZero, Vector128.Create(double.NegativeInfinity), result);
        result = Vector128.ConditionalSelect(isPosInf, Vector128.Create(double.PositiveInfinity), result);
        result = Vector128.ConditionalSelect(isNegOrNan, Vector128.Create(double.NaN), result);
        return result;
    }

    /// <summary>
    /// Computes log10(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        var isZero = Vector256.Equals(x, Vector256<double>.Zero);
        var isNegOrNan = ~Vector256.GreaterThanOrEqual(x, Vector256<double>.Zero);
        var isPosInf = Vector256.Equals(x, Vector256.Create(double.PositiveInfinity));

        var isSubnormal = Vector256.LessThan(x, Vector256.Create(MinNormal)) & ~isZero & ~isNegOrNan;
        var xs = Vector256.ConditionalSelect(isSubnormal, x * Vector256.Create(TwoPow52), x);
        var subAdjust = Vector256.ConditionalSelect(isSubnormal, Vector256.Create(-52.0), Vector256<double>.Zero);

        var bits = xs.AsInt64();
        var expBits = Vector256.ShiftRightLogical(bits, 52) - Vector256.Create(1023L);
        var e = Vector256.ConvertToDouble(expBits) + subAdjust;

        var mantBits = (bits & Vector256.Create(0x000FFFFFFFFFFFFFL)) | Vector256.Create(0x3FF0000000000000L);
        var m = mantBits.AsDouble();

        var gtSqrt2 = Vector256.GreaterThan(m, Vector256.Create(Sqrt2));
        m = Vector256.ConditionalSelect(gtSqrt2, m * Vector256.Create(0.5), m);
        e = Vector256.ConditionalSelect(gtSqrt2, e + Vector256<double>.One, e);

        var u = (m - Vector256<double>.One) / (m + Vector256<double>.One);
        var u2 = u * u;
        var poly = Vector256.Create(C9) * u2 + Vector256.Create(C8);
        poly = poly * u2 + Vector256.Create(C7);
        poly = poly * u2 + Vector256.Create(C6);
        poly = poly * u2 + Vector256.Create(C5);
        poly = poly * u2 + Vector256.Create(C4);
        poly = poly * u2 + Vector256.Create(C3);
        poly = poly * u2 + Vector256.Create(C2);
        poly = poly * u2 + Vector256.Create(C1);
        var lnM = (u + u) * (Vector256<double>.One + u2 * poly);

        var result = e * Vector256.Create(Log10Of2) + lnM * Vector256.Create(Log10OfE);
        result = Vector256.ConditionalSelect(isZero, Vector256.Create(double.NegativeInfinity), result);
        result = Vector256.ConditionalSelect(isPosInf, Vector256.Create(double.PositiveInfinity), result);
        result = Vector256.ConditionalSelect(isNegOrNan, Vector256.Create(double.NaN), result);
        return result;
    }

    /// <summary>
    /// Computes log10(x) for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = Math.Log10(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Log10(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Log10(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the base-10 logarithm function (log10(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct Log10OperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes log10(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => MathF.Log10(x);

#if NET8_0_OR_GREATER
    private const float Sqrt2 = 1.41421356f;
    private const float Log10Of2 = 0.301029996f;
    private const float Log10OfE = 0.434294482f;
    private const float TwoPow23 = 8388608.0f;
    private const float MinNormal = 1.17549435e-38f;
    private const float C1 = 0.33333334f;
    private const float C2 = 0.2f;
    private const float C3 = 0.14285715f;
    private const float C4 = 0.11111111f;

    /// <summary>
    /// Computes log10(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        var isZero = Vector128.Equals(x, Vector128<float>.Zero);
        var isNegOrNan = ~Vector128.GreaterThanOrEqual(x, Vector128<float>.Zero);
        var isPosInf = Vector128.Equals(x, Vector128.Create(float.PositiveInfinity));

        var isSubnormal = Vector128.LessThan(x, Vector128.Create(MinNormal)) & ~isZero & ~isNegOrNan;
        var xs = Vector128.ConditionalSelect(isSubnormal, x * Vector128.Create(TwoPow23), x);
        var subAdjust = Vector128.ConditionalSelect(isSubnormal, Vector128.Create(-23.0f), Vector128<float>.Zero);

        var bits = xs.AsInt32();
        var expBits = Vector128.ShiftRightLogical(bits, 23) - Vector128.Create(127);
        var e = Vector128.ConvertToSingle(expBits) + subAdjust;

        var mantBits = (bits & Vector128.Create(0x007FFFFF)) | Vector128.Create(0x3F800000);
        var m = mantBits.AsSingle();

        var gtSqrt2 = Vector128.GreaterThan(m, Vector128.Create(Sqrt2));
        m = Vector128.ConditionalSelect(gtSqrt2, m * Vector128.Create(0.5f), m);
        e = Vector128.ConditionalSelect(gtSqrt2, e + Vector128<float>.One, e);

        var u = (m - Vector128<float>.One) / (m + Vector128<float>.One);
        var u2 = u * u;
        var poly = Vector128.Create(C4) * u2 + Vector128.Create(C3);
        poly = poly * u2 + Vector128.Create(C2);
        poly = poly * u2 + Vector128.Create(C1);
        var lnM = (u + u) * (Vector128<float>.One + u2 * poly);

        var result = e * Vector128.Create(Log10Of2) + lnM * Vector128.Create(Log10OfE);
        result = Vector128.ConditionalSelect(isZero, Vector128.Create(float.NegativeInfinity), result);
        result = Vector128.ConditionalSelect(isPosInf, Vector128.Create(float.PositiveInfinity), result);
        result = Vector128.ConditionalSelect(isNegOrNan, Vector128.Create(float.NaN), result);
        return result;
    }

    /// <summary>
    /// Computes log10(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        var isZero = Vector256.Equals(x, Vector256<float>.Zero);
        var isNegOrNan = ~Vector256.GreaterThanOrEqual(x, Vector256<float>.Zero);
        var isPosInf = Vector256.Equals(x, Vector256.Create(float.PositiveInfinity));

        var isSubnormal = Vector256.LessThan(x, Vector256.Create(MinNormal)) & ~isZero & ~isNegOrNan;
        var xs = Vector256.ConditionalSelect(isSubnormal, x * Vector256.Create(TwoPow23), x);
        var subAdjust = Vector256.ConditionalSelect(isSubnormal, Vector256.Create(-23.0f), Vector256<float>.Zero);

        var bits = xs.AsInt32();
        var expBits = Vector256.ShiftRightLogical(bits, 23) - Vector256.Create(127);
        var e = Vector256.ConvertToSingle(expBits) + subAdjust;

        var mantBits = (bits & Vector256.Create(0x007FFFFF)) | Vector256.Create(0x3F800000);
        var m = mantBits.AsSingle();

        var gtSqrt2 = Vector256.GreaterThan(m, Vector256.Create(Sqrt2));
        m = Vector256.ConditionalSelect(gtSqrt2, m * Vector256.Create(0.5f), m);
        e = Vector256.ConditionalSelect(gtSqrt2, e + Vector256<float>.One, e);

        var u = (m - Vector256<float>.One) / (m + Vector256<float>.One);
        var u2 = u * u;
        var poly = Vector256.Create(C4) * u2 + Vector256.Create(C3);
        poly = poly * u2 + Vector256.Create(C2);
        poly = poly * u2 + Vector256.Create(C1);
        var lnM = (u + u) * (Vector256<float>.One + u2 * poly);

        var result = e * Vector256.Create(Log10Of2) + lnM * Vector256.Create(Log10OfE);
        result = Vector256.ConditionalSelect(isZero, Vector256.Create(float.NegativeInfinity), result);
        result = Vector256.ConditionalSelect(isPosInf, Vector256.Create(float.PositiveInfinity), result);
        result = Vector256.ConditionalSelect(isNegOrNan, Vector256.Create(float.NaN), result);
        return result;
    }

    /// <summary>
    /// Computes log10(x) for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Log10(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Log10(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Log10(values[i]);
        return Vector512.Create(values);
    }
#endif
}
