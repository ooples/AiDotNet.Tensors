using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the exponential function (e^x) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct ExpOperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes e^x for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => Math.Exp(x);

#if NET8_0_OR_GREATER
    private const double InvLn2 = 1.44269504088896340736;
    private const double Ln2Hi = 0.693147180369123816490;
    private const double Ln2Lo = 1.90821492927058770002e-10;
    private const double MaxInput = 709.782712893384;
    private const double MinInput = -745.1332191019412;

    /// <summary>
    /// Computes e^x for a Vector128 of doubles (2 values) using Cody-Waite range reduction and degree-11 polynomial.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        var clamped = Vector128.Min(Vector128.Max(x, Vector128.Create(MinInput)), Vector128.Create(MaxInput));
        var k = Vector128.Floor(clamped * Vector128.Create(InvLn2) + Vector128.Create(0.5));
        var r = (clamped - k * Vector128.Create(Ln2Hi)) - k * Vector128.Create(Ln2Lo);

        var p = Vector128.Create(1.0 / 39916800.0);
        p = p * r + Vector128.Create(1.0 / 3628800.0);
        p = p * r + Vector128.Create(1.0 / 362880.0);
        p = p * r + Vector128.Create(1.0 / 40320.0);
        p = p * r + Vector128.Create(1.0 / 5040.0);
        p = p * r + Vector128.Create(1.0 / 720.0);
        p = p * r + Vector128.Create(1.0 / 120.0);
        p = p * r + Vector128.Create(1.0 / 24.0);
        p = p * r + Vector128.Create(1.0 / 6.0);
        p = p * r + Vector128.Create(0.5);
        p = p * r + Vector128.Create(1.0);
        p = p * r + Vector128.Create(1.0);

        var ki = Vector128.ConvertToInt64(k);
        var k1 = Vector128.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector128.ShiftLeft(k1 + Vector128.Create(1023L), 52).AsDouble();
        var s2 = Vector128.ShiftLeft(k2 + Vector128.Create(1023L), 52).AsDouble();
        var res = (p * s1) * s2;

        res = Vector128.ConditionalSelect(Vector128.GreaterThan(x, Vector128.Create(MaxInput)), Vector128.Create(double.PositiveInfinity), res);
        res = Vector128.ConditionalSelect(Vector128.LessThan(x, Vector128.Create(MinInput)), Vector128<double>.Zero, res);
        return Vector128.ConditionalSelect(Vector128.Equals(x, x), res, x);
    }

    /// <summary>
    /// Computes e^x for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        var clamped = Vector256.Min(Vector256.Max(x, Vector256.Create(MinInput)), Vector256.Create(MaxInput));
        var k = Vector256.Floor(clamped * Vector256.Create(InvLn2) + Vector256.Create(0.5));
        var r = (clamped - k * Vector256.Create(Ln2Hi)) - k * Vector256.Create(Ln2Lo);

        var p = Vector256.Create(1.0 / 39916800.0);
        p = p * r + Vector256.Create(1.0 / 3628800.0);
        p = p * r + Vector256.Create(1.0 / 362880.0);
        p = p * r + Vector256.Create(1.0 / 40320.0);
        p = p * r + Vector256.Create(1.0 / 5040.0);
        p = p * r + Vector256.Create(1.0 / 720.0);
        p = p * r + Vector256.Create(1.0 / 120.0);
        p = p * r + Vector256.Create(1.0 / 24.0);
        p = p * r + Vector256.Create(1.0 / 6.0);
        p = p * r + Vector256.Create(0.5);
        p = p * r + Vector256.Create(1.0);
        p = p * r + Vector256.Create(1.0);

        var ki = Vector256.ConvertToInt64(k);
        var k1 = Vector256.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector256.ShiftLeft(k1 + Vector256.Create(1023L), 52).AsDouble();
        var s2 = Vector256.ShiftLeft(k2 + Vector256.Create(1023L), 52).AsDouble();
        var res = (p * s1) * s2;

        res = Vector256.ConditionalSelect(Vector256.GreaterThan(x, Vector256.Create(MaxInput)), Vector256.Create(double.PositiveInfinity), res);
        res = Vector256.ConditionalSelect(Vector256.LessThan(x, Vector256.Create(MinInput)), Vector256<double>.Zero, res);
        return Vector256.ConditionalSelect(Vector256.Equals(x, x), res, x);
    }

    /// <summary>
    /// Computes e^x for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = Math.Exp(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Exp(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Exp(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the exponential function (e^x) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct ExpOperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes e^x for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => MathF.Exp(x);

#if NET8_0_OR_GREATER
    private const float InvLn2 = 1.4426950408889634f;
    private const float Ln2Hi = 0.693145751953125f;
    private const float Ln2Lo = 1.4286068203094172e-6f;
    private const float MaxInput = 88.722839f;
    private const float MinInput = -103.972077f;

    /// <summary>
    /// Computes e^x for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        var clamped = Vector128.Min(Vector128.Max(x, Vector128.Create(MinInput)), Vector128.Create(MaxInput));
        var k = Vector128.Floor(clamped * Vector128.Create(InvLn2) + Vector128.Create(0.5f));
        var r = (clamped - k * Vector128.Create(Ln2Hi)) - k * Vector128.Create(Ln2Lo);

        var p = Vector128.Create(1.0f / 5040.0f);
        p = p * r + Vector128.Create(1.0f / 720.0f);
        p = p * r + Vector128.Create(1.0f / 120.0f);
        p = p * r + Vector128.Create(1.0f / 24.0f);
        p = p * r + Vector128.Create(1.0f / 6.0f);
        p = p * r + Vector128.Create(0.5f);
        p = (Vector128.Create(1.0f) + r) + (r * r) * p;

        var ki = Vector128.ConvertToInt32(k);
        var k1 = Vector128.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector128.ShiftLeft(k1 + Vector128.Create(127), 23).AsSingle();
        var s2 = Vector128.ShiftLeft(k2 + Vector128.Create(127), 23).AsSingle();
        var res = (p * s1) * s2;

        res = Vector128.ConditionalSelect(Vector128.GreaterThan(x, Vector128.Create(MaxInput)), Vector128.Create(float.PositiveInfinity), res);
        res = Vector128.ConditionalSelect(Vector128.LessThan(x, Vector128.Create(MinInput)), Vector128<float>.Zero, res);
        return Vector128.ConditionalSelect(Vector128.Equals(x, x), res, x);
    }

    /// <summary>
    /// Computes e^x for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        var clamped = Vector256.Min(Vector256.Max(x, Vector256.Create(MinInput)), Vector256.Create(MaxInput));
        var k = Vector256.Floor(clamped * Vector256.Create(InvLn2) + Vector256.Create(0.5f));
        var r = (clamped - k * Vector256.Create(Ln2Hi)) - k * Vector256.Create(Ln2Lo);

        var p = Vector256.Create(1.0f / 5040.0f);
        p = p * r + Vector256.Create(1.0f / 720.0f);
        p = p * r + Vector256.Create(1.0f / 120.0f);
        p = p * r + Vector256.Create(1.0f / 24.0f);
        p = p * r + Vector256.Create(1.0f / 6.0f);
        p = p * r + Vector256.Create(0.5f);
        p = (Vector256.Create(1.0f) + r) + (r * r) * p;

        var ki = Vector256.ConvertToInt32(k);
        var k1 = Vector256.ShiftRightArithmetic(ki, 1);
        var k2 = ki - k1;
        var s1 = Vector256.ShiftLeft(k1 + Vector256.Create(127), 23).AsSingle();
        var s2 = Vector256.ShiftLeft(k2 + Vector256.Create(127), 23).AsSingle();
        var res = (p * s1) * s2;

        res = Vector256.ConditionalSelect(Vector256.GreaterThan(x, Vector256.Create(MaxInput)), Vector256.Create(float.PositiveInfinity), res);
        res = Vector256.ConditionalSelect(Vector256.LessThan(x, Vector256.Create(MinInput)), Vector256<float>.Zero, res);
        return Vector256.ConditionalSelect(Vector256.Equals(x, x), res, x);
    }

    /// <summary>
    /// Computes e^x for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Exp(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Exp(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Exp(values[i]);
        return Vector512.Create(values);
    }
#endif
}
