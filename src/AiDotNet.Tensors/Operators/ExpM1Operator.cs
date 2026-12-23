using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the exp(x) - 1 function with numerical stability for small x values.
/// </summary>
public readonly struct ExpM1OperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes exp(x) - 1 for a single double value with numerical stability.
    /// </summary>
    /// <param name="x">Input value</param>
    /// <returns>exp(x) - 1 computed with numerical stability for small x</returns>
#if NET7_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => double.ExpM1(x);
#else
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => Math.Exp(x) - 1.0;
#endif

#if NET8_0_OR_GREATER
    private const double InvLn2 = 1.44269504088896340736;
    private const double Ln2Hi = 0.6931471803691238;
    private const double Ln2Lo = 1.9082149292705877e-10;
    private const double MaxInput = 709.782712893384;
    private const double MinInput = -40.0;
    private const double SmallThreshold = 0.35;
    private const double C2 = 0.5;
    private const double C3 = 0.16666666666666666;
    private const double C4 = 0.041666666666666664;
    private const double C5 = 0.008333333333333333;
    private const double C6 = 0.001388888888888889;
    private const double C7 = 0.0001984126984126984;
    private const double C8 = 2.48015873015873e-5;
    private const double C9 = 2.755731922398589e-6;
    private const double C10 = 2.755731922398589e-7;
    private const double C11 = 2.505210838544172e-8;
    private const double C12 = 2.08767569878681e-9;
    private const double C13 = 1.6059043836821613e-10;

    /// <summary>
    /// Computes exp(x) - 1 for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        var isNan = ~Vector128.Equals(x, x);
        var isOverflow = Vector128.GreaterThan(x, Vector128.Create(MaxInput));
        var isUnderflow = Vector128.LessThan(x, Vector128.Create(MinInput));
        var isSmall = Vector128.LessThan(Vector128.Abs(x), Vector128.Create(SmallThreshold));

        var xc = Vector128.Min(Vector128.Max(x, Vector128.Create(MinInput)), Vector128.Create(MaxInput));
        var k = Vector128.Floor(xc * Vector128.Create(InvLn2) + Vector128.Create(0.5));
        var r = Vector128.ConditionalSelect(isSmall, x, (xc - k * Vector128.Create(Ln2Hi)) - k * Vector128.Create(Ln2Lo));

        var poly = Vector128.Create(C13) * r + Vector128.Create(C12);
        poly = poly * r + Vector128.Create(C11);
        poly = poly * r + Vector128.Create(C10);
        poly = poly * r + Vector128.Create(C9);
        poly = poly * r + Vector128.Create(C8);
        poly = poly * r + Vector128.Create(C7);
        poly = poly * r + Vector128.Create(C6);
        poly = poly * r + Vector128.Create(C5);
        poly = poly * r + Vector128.Create(C4);
        poly = poly * r + Vector128.Create(C3);
        poly = poly * r + Vector128.Create(C2);
        var smallRes = r * (Vector128<double>.One + r * poly);

        var ki = Vector128.ConvertToInt64(k);
        var k1 = Vector128.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector128.ShiftLeft(k1 + Vector128.Create(1023L), 52).AsDouble();
        var s2 = Vector128.ShiftLeft(k2 + Vector128.Create(1023L), 52).AsDouble();
        var largeRes = ((Vector128<double>.One + smallRes) * s1) * s2 - Vector128<double>.One;

        var result = Vector128.ConditionalSelect(isSmall, smallRes, largeRes);
        result = Vector128.ConditionalSelect(isUnderflow, Vector128.Create(-1.0), result);
        result = Vector128.ConditionalSelect(isOverflow, Vector128.Create(double.PositiveInfinity), result);
        result = Vector128.ConditionalSelect(isNan, x, result);
        return result;
    }

    /// <summary>
    /// Computes exp(x) - 1 for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        var isNan = ~Vector256.Equals(x, x);
        var isOverflow = Vector256.GreaterThan(x, Vector256.Create(MaxInput));
        var isUnderflow = Vector256.LessThan(x, Vector256.Create(MinInput));
        var isSmall = Vector256.LessThan(Vector256.Abs(x), Vector256.Create(SmallThreshold));

        var xc = Vector256.Min(Vector256.Max(x, Vector256.Create(MinInput)), Vector256.Create(MaxInput));
        var k = Vector256.Floor(xc * Vector256.Create(InvLn2) + Vector256.Create(0.5));
        var r = Vector256.ConditionalSelect(isSmall, x, (xc - k * Vector256.Create(Ln2Hi)) - k * Vector256.Create(Ln2Lo));

        var poly = Vector256.Create(C13) * r + Vector256.Create(C12);
        poly = poly * r + Vector256.Create(C11);
        poly = poly * r + Vector256.Create(C10);
        poly = poly * r + Vector256.Create(C9);
        poly = poly * r + Vector256.Create(C8);
        poly = poly * r + Vector256.Create(C7);
        poly = poly * r + Vector256.Create(C6);
        poly = poly * r + Vector256.Create(C5);
        poly = poly * r + Vector256.Create(C4);
        poly = poly * r + Vector256.Create(C3);
        poly = poly * r + Vector256.Create(C2);
        var smallRes = r * (Vector256<double>.One + r * poly);

        var ki = Vector256.ConvertToInt64(k);
        var k1 = Vector256.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector256.ShiftLeft(k1 + Vector256.Create(1023L), 52).AsDouble();
        var s2 = Vector256.ShiftLeft(k2 + Vector256.Create(1023L), 52).AsDouble();
        var largeRes = ((Vector256<double>.One + smallRes) * s1) * s2 - Vector256<double>.One;

        var result = Vector256.ConditionalSelect(isSmall, smallRes, largeRes);
        result = Vector256.ConditionalSelect(isUnderflow, Vector256.Create(-1.0), result);
        result = Vector256.ConditionalSelect(isOverflow, Vector256.Create(double.PositiveInfinity), result);
        result = Vector256.ConditionalSelect(isNan, x, result);
        return result;
    }

    /// <summary>
    /// Computes exp(x) - 1 for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++)
        {
#if NET7_0_OR_GREATER
            values[i] = double.ExpM1(values[i]);
#else
            values[i] = Math.Exp(values[i]) - 1.0;
#endif
        }
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++)
        {
#if NET7_0_OR_GREATER
            values[i] = double.ExpM1(values[i]);
#else
            values[i] = Math.Exp(values[i]) - 1.0;
#endif
        }
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++)
        {
#if NET7_0_OR_GREATER
            values[i] = double.ExpM1(values[i]);
#else
            values[i] = Math.Exp(values[i]) - 1.0;
#endif
        }
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the exp(x) - 1 function for single-precision floats with numerical stability for small x values.
/// </summary>
public readonly struct ExpM1OperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes exp(x) - 1 for a single float value with numerical stability.
    /// </summary>
    /// <param name="x">Input value</param>
    /// <returns>exp(x) - 1 computed with numerical stability for small x</returns>
#if NET7_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => float.ExpM1(x);
#else
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => MathF.Exp(x) - 1.0f;
#endif

#if NET8_0_OR_GREATER
    private const float InvLn2 = 1.44269504f;
    private const float Ln2Hi = 0.693115234375f;
    private const float Ln2Lo = 3.194618329871446e-5f;
    private const float MaxInput = 88.722839f;
    private const float MinInput = -18.0f;
    private const float SmallThreshold = 0.35f;
    private const float C2 = 0.5f;
    private const float C3 = 0.16666667f;
    private const float C4 = 0.041666668f;
    private const float C5 = 0.008333334f;
    private const float C6 = 0.0013888889f;

    /// <summary>
    /// Computes exp(x) - 1 for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        var isNan = ~Vector128.Equals(x, x);
        var isOverflow = Vector128.GreaterThan(x, Vector128.Create(MaxInput));
        var isUnderflow = Vector128.LessThan(x, Vector128.Create(MinInput));
        var isSmall = Vector128.LessThan(Vector128.Abs(x), Vector128.Create(SmallThreshold));

        var xc = Vector128.Min(Vector128.Max(x, Vector128.Create(MinInput)), Vector128.Create(MaxInput));
        var k = Vector128.Floor(xc * Vector128.Create(InvLn2) + Vector128.Create(0.5f));
        var r = Vector128.ConditionalSelect(isSmall, x, (xc - k * Vector128.Create(Ln2Hi)) - k * Vector128.Create(Ln2Lo));

        var poly = Vector128.Create(C6) * r + Vector128.Create(C5);
        poly = poly * r + Vector128.Create(C4);
        poly = poly * r + Vector128.Create(C3);
        poly = poly * r + Vector128.Create(C2);
        var smallRes = r * (Vector128<float>.One + r * poly);

        var ki = Vector128.ConvertToInt32(k);
        var k1 = Vector128.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector128.ShiftLeft(k1 + Vector128.Create(127), 23).AsSingle();
        var s2 = Vector128.ShiftLeft(k2 + Vector128.Create(127), 23).AsSingle();
        var largeRes = ((Vector128<float>.One + smallRes) * s1) * s2 - Vector128<float>.One;

        var result = Vector128.ConditionalSelect(isSmall, smallRes, largeRes);
        result = Vector128.ConditionalSelect(isUnderflow, Vector128.Create(-1.0f), result);
        result = Vector128.ConditionalSelect(isOverflow, Vector128.Create(float.PositiveInfinity), result);
        result = Vector128.ConditionalSelect(isNan, x, result);
        return result;
    }

    /// <summary>
    /// Computes exp(x) - 1 for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        var isNan = ~Vector256.Equals(x, x);
        var isOverflow = Vector256.GreaterThan(x, Vector256.Create(MaxInput));
        var isUnderflow = Vector256.LessThan(x, Vector256.Create(MinInput));
        var isSmall = Vector256.LessThan(Vector256.Abs(x), Vector256.Create(SmallThreshold));

        var xc = Vector256.Min(Vector256.Max(x, Vector256.Create(MinInput)), Vector256.Create(MaxInput));
        var k = Vector256.Floor(xc * Vector256.Create(InvLn2) + Vector256.Create(0.5f));
        var r = Vector256.ConditionalSelect(isSmall, x, (xc - k * Vector256.Create(Ln2Hi)) - k * Vector256.Create(Ln2Lo));

        var poly = Vector256.Create(C6) * r + Vector256.Create(C5);
        poly = poly * r + Vector256.Create(C4);
        poly = poly * r + Vector256.Create(C3);
        poly = poly * r + Vector256.Create(C2);
        var smallRes = r * (Vector256<float>.One + r * poly);

        var ki = Vector256.ConvertToInt32(k);
        var k1 = Vector256.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector256.ShiftLeft(k1 + Vector256.Create(127), 23).AsSingle();
        var s2 = Vector256.ShiftLeft(k2 + Vector256.Create(127), 23).AsSingle();
        var largeRes = ((Vector256<float>.One + smallRes) * s1) * s2 - Vector256<float>.One;

        var result = Vector256.ConditionalSelect(isSmall, smallRes, largeRes);
        result = Vector256.ConditionalSelect(isUnderflow, Vector256.Create(-1.0f), result);
        result = Vector256.ConditionalSelect(isOverflow, Vector256.Create(float.PositiveInfinity), result);
        result = Vector256.ConditionalSelect(isNan, x, result);
        return result;
    }

    /// <summary>
    /// Computes exp(x) - 1 for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++)
        {
#if NET7_0_OR_GREATER
            values[i] = float.ExpM1(values[i]);
#else
            values[i] = MathF.Exp(values[i]) - 1.0f;
#endif
        }
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++)
        {
#if NET7_0_OR_GREATER
            values[i] = float.ExpM1(values[i]);
#else
            values[i] = MathF.Exp(values[i]) - 1.0f;
#endif
        }
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++)
        {
#if NET7_0_OR_GREATER
            values[i] = float.ExpM1(values[i]);
#else
            values[i] = MathF.Exp(values[i]) - 1.0f;
#endif
        }
        return Vector512.Create(values);
    }
#endif
}
