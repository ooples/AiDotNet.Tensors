using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.Intrinsics.Arm;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the round-to-nearest-even function (round(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct RoundOperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes round(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => Math.Round(x);

#if NET9_0_OR_GREATER
    /// <summary>
    /// Computes round(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x) => Vector128.Round(x);

    /// <summary>
    /// Computes round(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x) => Vector256.Round(x);

    /// <summary>
    /// Computes round(x) for a Vector512 of doubles (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector512<double> Invoke(Vector512<double> x) => Vector512.Round(x);
#elif NET8_0_OR_GREATER
    /// <summary>
    /// Computes round(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        if (Sse41.IsSupported) return Sse41.RoundToNearestInteger(x);
        if (AdvSimd.Arm64.IsSupported) return AdvSimd.Arm64.RoundToNearest(x);
        Span<double> values = stackalloc double[Vector128<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Round(values[i]);
        return Vector128.Create(values);
    }

    /// <summary>
    /// Computes round(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        if (Avx.IsSupported) return Avx.RoundToNearestInteger(x);
        return Vector256.Create(Invoke(x.GetLower()), Invoke(x.GetUpper()));
    }

    /// <summary>
    /// Computes round(x) for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = Math.Round(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Round(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Round(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the round-to-nearest-even function (round(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct RoundOperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes round(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => MathF.Round(x);

#if NET9_0_OR_GREATER
    /// <summary>
    /// Computes round(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x) => Vector128.Round(x);

    /// <summary>
    /// Computes round(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x) => Vector256.Round(x);

    /// <summary>
    /// Computes round(x) for a Vector512 of floats (16 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector512<float> Invoke(Vector512<float> x) => Vector512.Round(x);
#elif NET8_0_OR_GREATER
    /// <summary>
    /// Computes round(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        if (Sse41.IsSupported) return Sse41.RoundToNearestInteger(x);
        if (AdvSimd.IsSupported) return AdvSimd.RoundToNearest(x);
        Span<float> values = stackalloc float[Vector128<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Round(values[i]);
        return Vector128.Create(values);
    }

    /// <summary>
    /// Computes round(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        if (Avx.IsSupported) return Avx.RoundToNearestInteger(x);
        return Vector256.Create(Invoke(x.GetLower()), Invoke(x.GetUpper()));
    }

    /// <summary>
    /// Computes round(x) for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Round(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Round(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Round(values[i]);
        return Vector512.Create(values);
    }
#endif
}
