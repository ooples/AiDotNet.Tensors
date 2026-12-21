using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the log(1 + x) function with numerical stability for small x values.
/// </summary>
public readonly struct Log1POperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes log(1 + x) for a single double value with numerical stability.
    /// </summary>
    /// <param name="x">Input value</param>
    /// <returns>log(1 + x) computed with numerical stability for small x</returns>
#if NET8_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => double.LogP1(x);
#else
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => Math.Log(1.0 + x);
#endif

#if NET8_0_OR_GREATER
    private const double Sqrt2 = 1.4142135623730950488;
    private const double Ln2 = 0.69314718055994530942;
    private const double SmallThreshold = 0.25;
    private const double C1 = 0.33333333333333333333;
    private const double C2 = 0.2;
    private const double C3 = 0.14285714285714285714;
    private const double C4 = 0.11111111111111111111;
    private const double C5 = 0.09090909090909090909;
    private const double C6 = 0.07692307692307692308;
    private const double C7 = 0.06666666666666666667;

    /// <summary>
    /// Computes log(1 + x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        var isNegOne = Vector128.Equals(x, Vector128.Create(-1.0));
        var isInvalid = ~Vector128.GreaterThanOrEqual(x, Vector128.Create(-1.0));
        var isPosInf = Vector128.Equals(x, Vector128.Create(double.PositiveInfinity));
        var isSmall = Vector128.LessThan(Vector128.Abs(x), Vector128.Create(SmallThreshold));

        var y = Vector128<double>.One + x;
        var bits = y.AsInt64();
        var expBits = Vector128.ShiftRightLogical(bits, 52) - Vector128.Create(1023L);
        var e = Vector128.ConvertToDouble(expBits);
        var mantBits = (bits & Vector128.Create(0x000FFFFFFFFFFFFFL)) | Vector128.Create(0x3FF0000000000000L);
        var m = mantBits.AsDouble();

        var gtSqrt2 = Vector128.GreaterThan(m, Vector128.Create(Sqrt2));
        m = Vector128.ConditionalSelect(gtSqrt2, m * Vector128.Create(0.5), m);
        e = Vector128.ConditionalSelect(gtSqrt2, e + Vector128<double>.One, e);

        var uLarge = (m - Vector128<double>.One) / (m + Vector128<double>.One);
        var uSmall = x / (Vector128.Create(2.0) + x);
        var u = Vector128.ConditionalSelect(isSmall, uSmall, uLarge);

        var u2 = u * u;
        var poly = Vector128.Create(C7) * u2 + Vector128.Create(C6);
        poly = poly * u2 + Vector128.Create(C5);
        poly = poly * u2 + Vector128.Create(C4);
        poly = poly * u2 + Vector128.Create(C3);
        poly = poly * u2 + Vector128.Create(C2);
        poly = poly * u2 + Vector128.Create(C1);
        var lnPart = (u + u) * (Vector128<double>.One + u2 * poly);

        var result = Vector128.ConditionalSelect(isSmall, lnPart, e * Vector128.Create(Ln2) + lnPart);
        result = Vector128.ConditionalSelect(isNegOne, Vector128.Create(double.NegativeInfinity), result);
        result = Vector128.ConditionalSelect(isPosInf, Vector128.Create(double.PositiveInfinity), result);
        result = Vector128.ConditionalSelect(isInvalid, Vector128.Create(double.NaN), result);
        return result;
    }

    /// <summary>
    /// Computes log(1 + x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        var isNegOne = Vector256.Equals(x, Vector256.Create(-1.0));
        var isInvalid = ~Vector256.GreaterThanOrEqual(x, Vector256.Create(-1.0));
        var isPosInf = Vector256.Equals(x, Vector256.Create(double.PositiveInfinity));
        var isSmall = Vector256.LessThan(Vector256.Abs(x), Vector256.Create(SmallThreshold));

        var y = Vector256<double>.One + x;
        var bits = y.AsInt64();
        var expBits = Vector256.ShiftRightLogical(bits, 52) - Vector256.Create(1023L);
        var e = Vector256.ConvertToDouble(expBits);
        var mantBits = (bits & Vector256.Create(0x000FFFFFFFFFFFFFL)) | Vector256.Create(0x3FF0000000000000L);
        var m = mantBits.AsDouble();

        var gtSqrt2 = Vector256.GreaterThan(m, Vector256.Create(Sqrt2));
        m = Vector256.ConditionalSelect(gtSqrt2, m * Vector256.Create(0.5), m);
        e = Vector256.ConditionalSelect(gtSqrt2, e + Vector256<double>.One, e);

        var uLarge = (m - Vector256<double>.One) / (m + Vector256<double>.One);
        var uSmall = x / (Vector256.Create(2.0) + x);
        var u = Vector256.ConditionalSelect(isSmall, uSmall, uLarge);

        var u2 = u * u;
        var poly = Vector256.Create(C7) * u2 + Vector256.Create(C6);
        poly = poly * u2 + Vector256.Create(C5);
        poly = poly * u2 + Vector256.Create(C4);
        poly = poly * u2 + Vector256.Create(C3);
        poly = poly * u2 + Vector256.Create(C2);
        poly = poly * u2 + Vector256.Create(C1);
        var lnPart = (u + u) * (Vector256<double>.One + u2 * poly);

        var result = Vector256.ConditionalSelect(isSmall, lnPart, e * Vector256.Create(Ln2) + lnPart);
        result = Vector256.ConditionalSelect(isNegOne, Vector256.Create(double.NegativeInfinity), result);
        result = Vector256.ConditionalSelect(isPosInf, Vector256.Create(double.PositiveInfinity), result);
        result = Vector256.ConditionalSelect(isInvalid, Vector256.Create(double.NaN), result);
        return result;
    }

    /// <summary>
    /// Computes log(1 + x) for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = Math.Log(1.0 + values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Log(1.0 + values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Log(1.0 + values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the log(1 + x) function for single-precision floats with numerical stability for small x values.
/// </summary>
public readonly struct Log1POperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes log(1 + x) for a single float value with numerical stability.
    /// </summary>
    /// <param name="x">Input value</param>
    /// <returns>log(1 + x) computed with numerical stability for small x</returns>
#if NET8_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => float.LogP1(x);
#else
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => MathF.Log(1.0f + x);
#endif

#if NET8_0_OR_GREATER
    private const float Sqrt2 = 1.41421356f;
    private const float Ln2 = 0.69314718f;
    private const float SmallThreshold = 0.25f;
    private const float C1 = 0.33333334f;
    private const float C2 = 0.2f;
    private const float C3 = 0.14285715f;
    private const float C4 = 0.11111111f;

    /// <summary>
    /// Computes log(1 + x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        var isNegOne = Vector128.Equals(x, Vector128.Create(-1.0f));
        var isInvalid = ~Vector128.GreaterThanOrEqual(x, Vector128.Create(-1.0f));
        var isPosInf = Vector128.Equals(x, Vector128.Create(float.PositiveInfinity));
        var isSmall = Vector128.LessThan(Vector128.Abs(x), Vector128.Create(SmallThreshold));

        var y = Vector128<float>.One + x;
        var bits = y.AsInt32();
        var expBits = Vector128.ShiftRightLogical(bits, 23) - Vector128.Create(127);
        var e = Vector128.ConvertToSingle(expBits);
        var mantBits = (bits & Vector128.Create(0x007FFFFF)) | Vector128.Create(0x3F800000);
        var m = mantBits.AsSingle();

        var gtSqrt2 = Vector128.GreaterThan(m, Vector128.Create(Sqrt2));
        m = Vector128.ConditionalSelect(gtSqrt2, m * Vector128.Create(0.5f), m);
        e = Vector128.ConditionalSelect(gtSqrt2, e + Vector128<float>.One, e);

        var uLarge = (m - Vector128<float>.One) / (m + Vector128<float>.One);
        var uSmall = x / (Vector128.Create(2.0f) + x);
        var u = Vector128.ConditionalSelect(isSmall, uSmall, uLarge);

        var u2 = u * u;
        var poly = Vector128.Create(C4) * u2 + Vector128.Create(C3);
        poly = poly * u2 + Vector128.Create(C2);
        poly = poly * u2 + Vector128.Create(C1);
        var lnPart = (u + u) * (Vector128<float>.One + u2 * poly);

        var result = Vector128.ConditionalSelect(isSmall, lnPart, e * Vector128.Create(Ln2) + lnPart);
        result = Vector128.ConditionalSelect(isNegOne, Vector128.Create(float.NegativeInfinity), result);
        result = Vector128.ConditionalSelect(isPosInf, Vector128.Create(float.PositiveInfinity), result);
        result = Vector128.ConditionalSelect(isInvalid, Vector128.Create(float.NaN), result);
        return result;
    }

    /// <summary>
    /// Computes log(1 + x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        var isNegOne = Vector256.Equals(x, Vector256.Create(-1.0f));
        var isInvalid = ~Vector256.GreaterThanOrEqual(x, Vector256.Create(-1.0f));
        var isPosInf = Vector256.Equals(x, Vector256.Create(float.PositiveInfinity));
        var isSmall = Vector256.LessThan(Vector256.Abs(x), Vector256.Create(SmallThreshold));

        var y = Vector256<float>.One + x;
        var bits = y.AsInt32();
        var expBits = Vector256.ShiftRightLogical(bits, 23) - Vector256.Create(127);
        var e = Vector256.ConvertToSingle(expBits);
        var mantBits = (bits & Vector256.Create(0x007FFFFF)) | Vector256.Create(0x3F800000);
        var m = mantBits.AsSingle();

        var gtSqrt2 = Vector256.GreaterThan(m, Vector256.Create(Sqrt2));
        m = Vector256.ConditionalSelect(gtSqrt2, m * Vector256.Create(0.5f), m);
        e = Vector256.ConditionalSelect(gtSqrt2, e + Vector256<float>.One, e);

        var uLarge = (m - Vector256<float>.One) / (m + Vector256<float>.One);
        var uSmall = x / (Vector256.Create(2.0f) + x);
        var u = Vector256.ConditionalSelect(isSmall, uSmall, uLarge);

        var u2 = u * u;
        var poly = Vector256.Create(C4) * u2 + Vector256.Create(C3);
        poly = poly * u2 + Vector256.Create(C2);
        poly = poly * u2 + Vector256.Create(C1);
        var lnPart = (u + u) * (Vector256<float>.One + u2 * poly);

        var result = Vector256.ConditionalSelect(isSmall, lnPart, e * Vector256.Create(Ln2) + lnPart);
        result = Vector256.ConditionalSelect(isNegOne, Vector256.Create(float.NegativeInfinity), result);
        result = Vector256.ConditionalSelect(isPosInf, Vector256.Create(float.PositiveInfinity), result);
        result = Vector256.ConditionalSelect(isInvalid, Vector256.Create(float.NaN), result);
        return result;
    }

    /// <summary>
    /// Computes log(1 + x) for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Log(1.0f + values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Log(1.0f + values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Log(1.0f + values[i]);
        return Vector512.Create(values);
    }
#endif
}
