using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the hyperbolic tangent function (tanh(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct TanhOperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes tanh(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => Math.Tanh(x);

#if NET8_0_OR_GREATER
    private const double SatLimit = 19.1;
    private const double SmallLimit = 1e-3;

    /// <summary>
    /// Computes tanh(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        var absX = Vector128.Abs(x);
        var signMask = Vector128.BitwiseAnd(x.AsInt64(), Vector128.Create(unchecked((long)0x8000000000000000UL)));

        var clamped = Vector128.Min(absX, Vector128.Create(SatLimit));
        var e2 = default(ExpOperatorDouble).Invoke(clamped + clamped);
        var one = Vector128.Create(1.0);
        var mag = (e2 - one) / (e2 + one);

        // Avoid cancellation in (exp(2x) - 1) for small |x|
        var x2 = absX * absX;
        var small = absX * (one - x2 * (Vector128.Create(1.0 / 3.0) - x2 * Vector128.Create(2.0 / 15.0)));
        mag = Vector128.ConditionalSelect(Vector128.LessThan(absX, Vector128.Create(SmallLimit)), small, mag);
        mag = Vector128.ConditionalSelect(Vector128.GreaterThanOrEqual(absX, Vector128.Create(SatLimit)), one, mag);

        var res = Vector128.BitwiseOr(mag.AsInt64(), signMask).AsDouble();
        return Vector128.ConditionalSelect(Vector128.Equals(x, x), res, x);
    }

    /// <summary>
    /// Computes tanh(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        var absX = Vector256.Abs(x);
        var signMask = Vector256.BitwiseAnd(x.AsInt64(), Vector256.Create(unchecked((long)0x8000000000000000UL)));

        var clamped = Vector256.Min(absX, Vector256.Create(SatLimit));
        var e2 = default(ExpOperatorDouble).Invoke(clamped + clamped);
        var one = Vector256.Create(1.0);
        var mag = (e2 - one) / (e2 + one);

        var x2 = absX * absX;
        var small = absX * (one - x2 * (Vector256.Create(1.0 / 3.0) - x2 * Vector256.Create(2.0 / 15.0)));
        mag = Vector256.ConditionalSelect(Vector256.LessThan(absX, Vector256.Create(SmallLimit)), small, mag);
        mag = Vector256.ConditionalSelect(Vector256.GreaterThanOrEqual(absX, Vector256.Create(SatLimit)), one, mag);

        var res = Vector256.BitwiseOr(mag.AsInt64(), signMask).AsDouble();
        return Vector256.ConditionalSelect(Vector256.Equals(x, x), res, x);
    }

    /// <summary>
    /// Computes tanh(x) for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = Math.Tanh(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Tanh(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Tanh(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the hyperbolic tangent function (tanh(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct TanhOperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes tanh(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => MathF.Tanh(x);

#if NET8_0_OR_GREATER
    private const float SatLimit = 9.05f;
    private const float SmallLimit = 0.05f;

    /// <summary>
    /// Computes tanh(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        var absX = Vector128.Abs(x);
        var signMask = Vector128.BitwiseAnd(x.AsInt32(), Vector128.Create(unchecked((int)0x80000000)));

        var clamped = Vector128.Min(absX, Vector128.Create(SatLimit));
        var e2 = default(ExpOperatorFloat).Invoke(clamped + clamped);
        var one = Vector128.Create(1.0f);
        var mag = (e2 - one) / (e2 + one);

        var x2 = absX * absX;
        var small = absX * (one - x2 * (Vector128.Create(1.0f / 3.0f) - x2 * Vector128.Create(2.0f / 15.0f)));
        mag = Vector128.ConditionalSelect(Vector128.LessThan(absX, Vector128.Create(SmallLimit)), small, mag);
        mag = Vector128.ConditionalSelect(Vector128.GreaterThanOrEqual(absX, Vector128.Create(SatLimit)), one, mag);

        var res = Vector128.BitwiseOr(mag.AsInt32(), signMask).AsSingle();
        return Vector128.ConditionalSelect(Vector128.Equals(x, x), res, x);
    }

    /// <summary>
    /// Computes tanh(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        var absX = Vector256.Abs(x);
        var signMask = Vector256.BitwiseAnd(x.AsInt32(), Vector256.Create(unchecked((int)0x80000000)));

        var clamped = Vector256.Min(absX, Vector256.Create(SatLimit));
        var e2 = default(ExpOperatorFloat).Invoke(clamped + clamped);
        var one = Vector256.Create(1.0f);
        var mag = (e2 - one) / (e2 + one);

        var x2 = absX * absX;
        var small = absX * (one - x2 * (Vector256.Create(1.0f / 3.0f) - x2 * Vector256.Create(2.0f / 15.0f)));
        mag = Vector256.ConditionalSelect(Vector256.LessThan(absX, Vector256.Create(SmallLimit)), small, mag);
        mag = Vector256.ConditionalSelect(Vector256.GreaterThanOrEqual(absX, Vector256.Create(SatLimit)), one, mag);

        var res = Vector256.BitwiseOr(mag.AsInt32(), signMask).AsSingle();
        return Vector256.ConditionalSelect(Vector256.Equals(x, x), res, x);
    }

    /// <summary>
    /// Computes tanh(x) for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Tanh(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Tanh(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Tanh(values[i]);
        return Vector512.Create(values);
    }
#endif
}
