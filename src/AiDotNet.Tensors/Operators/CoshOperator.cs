using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the hyperbolic cosine function (cosh(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct CoshOperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes cosh(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => Math.Cosh(x);

#if NET8_0_OR_GREATER
    private const double InvLn2 = 1.44269504088896340736;
    private const double Ln2 = 0.69314718055994530942;
    private const double Ln2Hi = 0.6931471803691238;
    private const double Ln2Lo = 1.9082149292705877e-10;
    private const double MaxInput = 710.4758600739439;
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

    /// <summary>
    /// Computes cosh(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        var isNan = ~Vector128.Equals(x, x);
        var ax = Vector128.Abs(x);
        var isOverflow = Vector128.GreaterThan(ax, Vector128.Create(MaxInput));

        var t = Vector128.Min(ax, Vector128.Create(MaxInput)) - Vector128.Create(Ln2);
        var k = Vector128.Floor(t * Vector128.Create(InvLn2) + Vector128.Create(0.5));
        var r = (t - k * Vector128.Create(Ln2Hi)) - k * Vector128.Create(Ln2Lo);

        var ep = Vector128.Create(C11) * r + Vector128.Create(C10);
        ep = ep * r + Vector128.Create(C9);
        ep = ep * r + Vector128.Create(C8);
        ep = ep * r + Vector128.Create(C7);
        ep = ep * r + Vector128.Create(C6);
        ep = ep * r + Vector128.Create(C5);
        ep = ep * r + Vector128.Create(C4);
        ep = ep * r + Vector128.Create(C3);
        ep = ep * r + Vector128.Create(C2);
        ep = ep * r + Vector128<double>.One;
        ep = ep * r + Vector128<double>.One;

        var ki = Vector128.ConvertToInt64(k);
        var k1 = Vector128.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector128.ShiftLeft(k1 + Vector128.Create(1023L), 52).AsDouble();
        var s2 = Vector128.ShiftLeft(k2 + Vector128.Create(1023L), 52).AsDouble();
        var eHalf = (ep * s1) * s2;
        var result = eHalf + Vector128.Create(0.25) / eHalf;

        result = Vector128.ConditionalSelect(isOverflow, Vector128.Create(double.PositiveInfinity), result);
        return Vector128.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes cosh(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        var isNan = ~Vector256.Equals(x, x);
        var ax = Vector256.Abs(x);
        var isOverflow = Vector256.GreaterThan(ax, Vector256.Create(MaxInput));

        var t = Vector256.Min(ax, Vector256.Create(MaxInput)) - Vector256.Create(Ln2);
        var k = Vector256.Floor(t * Vector256.Create(InvLn2) + Vector256.Create(0.5));
        var r = (t - k * Vector256.Create(Ln2Hi)) - k * Vector256.Create(Ln2Lo);

        var ep = Vector256.Create(C11) * r + Vector256.Create(C10);
        ep = ep * r + Vector256.Create(C9);
        ep = ep * r + Vector256.Create(C8);
        ep = ep * r + Vector256.Create(C7);
        ep = ep * r + Vector256.Create(C6);
        ep = ep * r + Vector256.Create(C5);
        ep = ep * r + Vector256.Create(C4);
        ep = ep * r + Vector256.Create(C3);
        ep = ep * r + Vector256.Create(C2);
        ep = ep * r + Vector256<double>.One;
        ep = ep * r + Vector256<double>.One;

        var ki = Vector256.ConvertToInt64(k);
        var k1 = Vector256.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector256.ShiftLeft(k1 + Vector256.Create(1023L), 52).AsDouble();
        var s2 = Vector256.ShiftLeft(k2 + Vector256.Create(1023L), 52).AsDouble();
        var eHalf = (ep * s1) * s2;
        var result = eHalf + Vector256.Create(0.25) / eHalf;

        result = Vector256.ConditionalSelect(isOverflow, Vector256.Create(double.PositiveInfinity), result);
        return Vector256.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes cosh(x) for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = Math.Cosh(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Cosh(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Cosh(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the hyperbolic cosine function (cosh(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct CoshOperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes cosh(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => MathF.Cosh(x);

#if NET8_0_OR_GREATER
    private const float InvLn2 = 1.44269504f;
    private const float Ln2 = 0.69314718f;
    private const float Ln2Hi = 0.693115234375f;
    private const float Ln2Lo = 3.194618329871446e-5f;
    private const float MaxInput = 89.415986f;
    private const float C2 = 0.5f;
    private const float C3 = 0.16666667f;
    private const float C4 = 0.041666668f;
    private const float C5 = 0.008333334f;
    private const float C6 = 0.0013888889f;

    /// <summary>
    /// Computes cosh(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        var isNan = ~Vector128.Equals(x, x);
        var ax = Vector128.Abs(x);
        var isOverflow = Vector128.GreaterThan(ax, Vector128.Create(MaxInput));

        var t = Vector128.Min(ax, Vector128.Create(MaxInput)) - Vector128.Create(Ln2);
        var k = Vector128.Floor(t * Vector128.Create(InvLn2) + Vector128.Create(0.5f));
        var r = (t - k * Vector128.Create(Ln2Hi)) - k * Vector128.Create(Ln2Lo);

        var ep = Vector128.Create(C6) * r + Vector128.Create(C5);
        ep = ep * r + Vector128.Create(C4);
        ep = ep * r + Vector128.Create(C3);
        ep = ep * r + Vector128.Create(C2);
        ep = ep * r + Vector128<float>.One;
        ep = ep * r + Vector128<float>.One;

        var ki = Vector128.ConvertToInt32(k);
        var k1 = Vector128.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector128.ShiftLeft(k1 + Vector128.Create(127), 23).AsSingle();
        var s2 = Vector128.ShiftLeft(k2 + Vector128.Create(127), 23).AsSingle();
        var eHalf = (ep * s1) * s2;
        var result = eHalf + Vector128.Create(0.25f) / eHalf;
        var isFiniteOverflow = Vector128.Equals(result, Vector128.Create(float.PositiveInfinity)) & ~isOverflow;
        result = Vector128.ConditionalSelect(isFiniteOverflow, Vector128.Create(float.MaxValue), result);

        result = Vector128.ConditionalSelect(isOverflow, Vector128.Create(float.PositiveInfinity), result);
        return Vector128.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes cosh(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        var isNan = ~Vector256.Equals(x, x);
        var ax = Vector256.Abs(x);
        var isOverflow = Vector256.GreaterThan(ax, Vector256.Create(MaxInput));

        var t = Vector256.Min(ax, Vector256.Create(MaxInput)) - Vector256.Create(Ln2);
        var k = Vector256.Floor(t * Vector256.Create(InvLn2) + Vector256.Create(0.5f));
        var r = (t - k * Vector256.Create(Ln2Hi)) - k * Vector256.Create(Ln2Lo);

        var ep = Vector256.Create(C6) * r + Vector256.Create(C5);
        ep = ep * r + Vector256.Create(C4);
        ep = ep * r + Vector256.Create(C3);
        ep = ep * r + Vector256.Create(C2);
        ep = ep * r + Vector256<float>.One;
        ep = ep * r + Vector256<float>.One;

        var ki = Vector256.ConvertToInt32(k);
        var k1 = Vector256.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector256.ShiftLeft(k1 + Vector256.Create(127), 23).AsSingle();
        var s2 = Vector256.ShiftLeft(k2 + Vector256.Create(127), 23).AsSingle();
        var eHalf = (ep * s1) * s2;
        var result = eHalf + Vector256.Create(0.25f) / eHalf;
        var isFiniteOverflow = Vector256.Equals(result, Vector256.Create(float.PositiveInfinity)) & ~isOverflow;
        result = Vector256.ConditionalSelect(isFiniteOverflow, Vector256.Create(float.MaxValue), result);

        result = Vector256.ConditionalSelect(isOverflow, Vector256.Create(float.PositiveInfinity), result);
        return Vector256.ConditionalSelect(isNan, x, result);
    }

    /// <summary>
    /// Computes cosh(x) for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Cosh(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Cosh(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Cosh(values[i]);
        return Vector512.Create(values);
    }
#endif
}
