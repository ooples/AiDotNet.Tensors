using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the ceiling function (ceiling(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct CeilingOperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes ceiling(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => Math.Ceiling(x);

#if NET8_0_OR_GREATER
    /// <summary>
    /// Computes ceiling(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x) => Vector128.Ceiling(x);

    /// <summary>
    /// Computes ceiling(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x) => Vector256.Ceiling(x);

    /// <summary>
    /// Computes ceiling(x) for a Vector512 of doubles (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector512<double> Invoke(Vector512<double> x) => Vector512.Ceiling(x);
#elif NET5_0_OR_GREATER
    public Vector128<double> Invoke(Vector128<double> x)
    {
        Span<double> values = stackalloc double[Vector128<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Ceiling(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Ceiling(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Ceiling(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the ceiling function (ceiling(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct CeilingOperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes ceiling(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => MathF.Ceiling(x);

#if NET8_0_OR_GREATER
    /// <summary>
    /// Computes ceiling(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x) => Vector128.Ceiling(x);

    /// <summary>
    /// Computes ceiling(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x) => Vector256.Ceiling(x);

    /// <summary>
    /// Computes ceiling(x) for a Vector512 of floats (16 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector512<float> Invoke(Vector512<float> x) => Vector512.Ceiling(x);
#elif NET5_0_OR_GREATER
    public Vector128<float> Invoke(Vector128<float> x)
    {
        Span<float> values = stackalloc float[Vector128<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Ceiling(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Ceiling(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Ceiling(values[i]);
        return Vector512.Create(values);
    }
#endif
}
