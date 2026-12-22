using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the tangent function (tan(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct TanOperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes tan(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => Math.Tan(x);

#if NET8_0_OR_GREATER
    private const double TwoOverPi = 0.63661977236758134308;
    private const double MaxRangeReduce = 1048576.0;
    private const double PiOver2Hi = 1.57079632673412561417;
    private const double PiOver2Lo = 6.07710050650619224932e-11;
    private const double S1 = -0.16666666666666666;
    private const double S2 = 0.008333333333333333;
    private const double S3 = -0.0001984126984126984;
    private const double S4 = 2.755731922398589e-6;
    private const double S5 = -2.505210838544172e-8;
    private const double S6 = 1.6059043836821613e-10;
    private const double S7 = -7.647163731819816e-13;
    private const double C1 = -0.5;
    private const double C2 = 0.041666666666666664;
    private const double C3 = -0.001388888888888889;
    private const double C4 = 2.48015873015873e-5;
    private const double C5 = -2.755731922398589e-7;
    private const double C6 = 2.08767569878681e-9;
    private const double C7 = -1.1470745597729725e-11;
    private const double C8 = 4.779477332387385e-14;

    /// <summary>
    /// Computes tan(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        if (!Vector128.EqualsAll(Vector128.GreaterThan(Vector128.Abs(x), Vector128.Create(MaxRangeReduce)), Vector128<double>.Zero))
            return InvokeLargeFallback(x);

        var isNonFinite = ~Vector128.Equals(x - x, Vector128<double>.Zero);
        var n = Vector128.Floor(x * Vector128.Create(TwoOverPi) + Vector128.Create(0.5));
        var r = (x - n * Vector128.Create(PiOver2Hi)) - n * Vector128.Create(PiOver2Lo);
        var r2 = r * r;

        var sp = Vector128.Create(S7) * r2 + Vector128.Create(S6);
        sp = sp * r2 + Vector128.Create(S5);
        sp = sp * r2 + Vector128.Create(S4);
        sp = sp * r2 + Vector128.Create(S3);
        sp = sp * r2 + Vector128.Create(S2);
        sp = sp * r2 + Vector128.Create(S1);
        var s = r * (Vector128<double>.One + r2 * sp);

        var cp = Vector128.Create(C8) * r2 + Vector128.Create(C7);
        cp = cp * r2 + Vector128.Create(C6);
        cp = cp * r2 + Vector128.Create(C5);
        cp = cp * r2 + Vector128.Create(C4);
        cp = cp * r2 + Vector128.Create(C3);
        cp = cp * r2 + Vector128.Create(C2);
        cp = cp * r2 + Vector128.Create(C1);
        var c = Vector128<double>.One + r2 * cp;

        var nInt = Vector128.ConvertToInt64(n);
        var isOdd = Vector128.Equals(nInt & Vector128.Create(1L), Vector128.Create(1L)).AsDouble();
        var result = Vector128.ConditionalSelect(isOdd, -c / s, s / c);
        return Vector128.ConditionalSelect(isNonFinite, Vector128.Create(double.NaN), result);
    }

    /// <summary>
    /// Computes tan(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        if (!Vector256.EqualsAll(Vector256.GreaterThan(Vector256.Abs(x), Vector256.Create(MaxRangeReduce)), Vector256<double>.Zero))
            return InvokeLargeFallback(x);

        var isNonFinite = ~Vector256.Equals(x - x, Vector256<double>.Zero);
        var n = Vector256.Floor(x * Vector256.Create(TwoOverPi) + Vector256.Create(0.5));
        var r = (x - n * Vector256.Create(PiOver2Hi)) - n * Vector256.Create(PiOver2Lo);
        var r2 = r * r;

        var sp = Vector256.Create(S7) * r2 + Vector256.Create(S6);
        sp = sp * r2 + Vector256.Create(S5);
        sp = sp * r2 + Vector256.Create(S4);
        sp = sp * r2 + Vector256.Create(S3);
        sp = sp * r2 + Vector256.Create(S2);
        sp = sp * r2 + Vector256.Create(S1);
        var s = r * (Vector256<double>.One + r2 * sp);

        var cp = Vector256.Create(C8) * r2 + Vector256.Create(C7);
        cp = cp * r2 + Vector256.Create(C6);
        cp = cp * r2 + Vector256.Create(C5);
        cp = cp * r2 + Vector256.Create(C4);
        cp = cp * r2 + Vector256.Create(C3);
        cp = cp * r2 + Vector256.Create(C2);
        cp = cp * r2 + Vector256.Create(C1);
        var c = Vector256<double>.One + r2 * cp;

        var nInt = Vector256.ConvertToInt64(n);
        var isOdd = Vector256.Equals(nInt & Vector256.Create(1L), Vector256.Create(1L)).AsDouble();
        var result = Vector256.ConditionalSelect(isOdd, -c / s, s / c);
        return Vector256.ConditionalSelect(isNonFinite, Vector256.Create(double.NaN), result);
    }

    /// <summary>
    /// Computes tan(x) for a Vector512 of doubles (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector512<double> Invoke(Vector512<double> x)
    {
        return Vector512.Create(Invoke(x.GetLower()), Invoke(x.GetUpper()));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Vector128<double> InvokeLargeFallback(Vector128<double> x)
    {
        Span<double> values = stackalloc double[Vector128<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Tan(values[i]);
        return Vector128.Create(values);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Vector256<double> InvokeLargeFallback(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Tan(values[i]);
        return Vector256.Create(values);
    }
#elif NET5_0_OR_GREATER
    public Vector128<double> Invoke(Vector128<double> x)
    {
        Span<double> values = stackalloc double[Vector128<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Tan(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Tan(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Tan(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the tangent function (tan(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct TanOperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes tan(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => MathF.Tan(x);

#if NET8_0_OR_GREATER
    private const float TwoOverPi = 0.63661977f;
    private const float MaxRangeReduce = 4096.0f;
    private const float PiOver2Hi = 1.5703125f;
    private const float PiOver2Lo = 4.83751297e-4f;
    private const float PiOver2Lo2 = 7.54978995e-8f;
    private const float S1 = -0.16666667f;
    private const float S2 = 0.008333334f;
    private const float S3 = -0.00019841270f;
    private const float S4 = 2.7557319e-6f;
    private const float C1 = -0.5f;
    private const float C2 = 0.041666668f;
    private const float C3 = -0.0013888889f;
    private const float C4 = 2.4801587e-5f;

    /// <summary>
    /// Computes tan(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        if (!Vector128.EqualsAll(Vector128.GreaterThan(Vector128.Abs(x), Vector128.Create(MaxRangeReduce)), Vector128<float>.Zero))
            return InvokeLargeFallback(x);

        var isNonFinite = ~Vector128.Equals(x - x, Vector128<float>.Zero);
        var n = Vector128.Floor(x * Vector128.Create(TwoOverPi) + Vector128.Create(0.5f));
        var r = ((x - n * Vector128.Create(PiOver2Hi)) - n * Vector128.Create(PiOver2Lo)) - n * Vector128.Create(PiOver2Lo2);
        var r2 = r * r;

        var sp = Vector128.Create(S4) * r2 + Vector128.Create(S3);
        sp = sp * r2 + Vector128.Create(S2);
        sp = sp * r2 + Vector128.Create(S1);
        var s = r * (Vector128<float>.One + r2 * sp);

        var cp = Vector128.Create(C4) * r2 + Vector128.Create(C3);
        cp = cp * r2 + Vector128.Create(C2);
        cp = cp * r2 + Vector128.Create(C1);
        var c = Vector128<float>.One + r2 * cp;

        var nInt = Vector128.ConvertToInt32(n);
        var isOdd = Vector128.Equals(nInt & Vector128.Create(1), Vector128.Create(1)).AsSingle();
        var result = Vector128.ConditionalSelect(isOdd, -c / s, s / c);
        return Vector128.ConditionalSelect(isNonFinite, Vector128.Create(float.NaN), result);
    }

    /// <summary>
    /// Computes tan(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        if (!Vector256.EqualsAll(Vector256.GreaterThan(Vector256.Abs(x), Vector256.Create(MaxRangeReduce)), Vector256<float>.Zero))
            return InvokeLargeFallback(x);

        var isNonFinite = ~Vector256.Equals(x - x, Vector256<float>.Zero);
        var n = Vector256.Floor(x * Vector256.Create(TwoOverPi) + Vector256.Create(0.5f));
        var r = ((x - n * Vector256.Create(PiOver2Hi)) - n * Vector256.Create(PiOver2Lo)) - n * Vector256.Create(PiOver2Lo2);
        var r2 = r * r;

        var sp = Vector256.Create(S4) * r2 + Vector256.Create(S3);
        sp = sp * r2 + Vector256.Create(S2);
        sp = sp * r2 + Vector256.Create(S1);
        var s = r * (Vector256<float>.One + r2 * sp);

        var cp = Vector256.Create(C4) * r2 + Vector256.Create(C3);
        cp = cp * r2 + Vector256.Create(C2);
        cp = cp * r2 + Vector256.Create(C1);
        var c = Vector256<float>.One + r2 * cp;

        var nInt = Vector256.ConvertToInt32(n);
        var isOdd = Vector256.Equals(nInt & Vector256.Create(1), Vector256.Create(1)).AsSingle();
        var result = Vector256.ConditionalSelect(isOdd, -c / s, s / c);
        return Vector256.ConditionalSelect(isNonFinite, Vector256.Create(float.NaN), result);
    }

    /// <summary>
    /// Computes tan(x) for a Vector512 of floats (16 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector512<float> Invoke(Vector512<float> x)
    {
        return Vector512.Create(Invoke(x.GetLower()), Invoke(x.GetUpper()));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Vector128<float> InvokeLargeFallback(Vector128<float> x)
    {
        Span<float> values = stackalloc float[Vector128<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Tan(values[i]);
        return Vector128.Create(values);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Vector256<float> InvokeLargeFallback(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Tan(values[i]);
        return Vector256.Create(values);
    }
#elif NET5_0_OR_GREATER
    public Vector128<float> Invoke(Vector128<float> x)
    {
        Span<float> values = stackalloc float[Vector128<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Tan(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Tan(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Tan(values[i]);
        return Vector512.Create(values);
    }
#endif
}
