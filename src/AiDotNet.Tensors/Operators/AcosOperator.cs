using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the inverse cosine function (acos(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct AcosOperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes acos(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => Math.Acos(x);

#if NET8_0_OR_GREATER
    private const double SqrtHalf = 0.7071067811865475244;
    private const double Sqrt3 = 1.73205080756887729353;
    private const double TanPi12 = 0.26794919243112270647;
    private const double PiOver6 = 0.52359877559829887308;
    private const double PiOver2 = 1.57079632679489661923;
    private const double Pi = 3.14159265358979323846;
    private const double C1 = -0.33333333333333333333;
    private const double C2 = 0.2;
    private const double C3 = -0.14285714285714285714;
    private const double C4 = 0.11111111111111111111;
    private const double C5 = -0.09090909090909090909;
    private const double C6 = 0.07692307692307692308;
    private const double C7 = -0.06666666666666666667;
    private const double C8 = 0.05882352941176470588;
    private const double C9 = -0.05263157894736842105;
    private const double C10 = 0.04761904761904761905;
    private const double C11 = -0.04347826086956521739;
    private const double C12 = 0.04;
    private const double C13 = -0.03703703703703703704;

    /// <summary>
    /// Computes acos(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        var ax = Vector128.Abs(x);
        var isInvalid = ~Vector128.LessThanOrEqual(ax, Vector128<double>.One);
        var isNeg = Vector128.LessThan(x, Vector128<double>.Zero);

        var axc = Vector128.Min(ax, Vector128<double>.One);
        var s = Vector128.Sqrt(Vector128.Max(Vector128<double>.Zero, (Vector128<double>.One - axc) * (Vector128<double>.One + axc)));
        var gtHalf = Vector128.GreaterThan(axc, Vector128.Create(SqrtHalf));
        var t = Vector128.ConditionalSelect(gtHalf, s / axc, axc / s);

        var gtTan = Vector128.GreaterThan(t, Vector128.Create(TanPi12));
        var z = Vector128.ConditionalSelect(gtTan, (t * Vector128.Create(Sqrt3) - Vector128<double>.One) / (t + Vector128.Create(Sqrt3)), t);
        var off = Vector128.ConditionalSelect(gtTan, Vector128.Create(PiOver6), Vector128<double>.Zero);

        var zz = z * z;
        var poly = Vector128.Create(C13) * zz + Vector128.Create(C12);
        poly = poly * zz + Vector128.Create(C11);
        poly = poly * zz + Vector128.Create(C10);
        poly = poly * zz + Vector128.Create(C9);
        poly = poly * zz + Vector128.Create(C8);
        poly = poly * zz + Vector128.Create(C7);
        poly = poly * zz + Vector128.Create(C6);
        poly = poly * zz + Vector128.Create(C5);
        poly = poly * zz + Vector128.Create(C4);
        poly = poly * zz + Vector128.Create(C3);
        poly = poly * zz + Vector128.Create(C2);
        poly = poly * zz + Vector128.Create(C1);

        var at = off + z * (Vector128<double>.One + zz * poly);
        var posRes = Vector128.ConditionalSelect(gtHalf, at, Vector128.Create(PiOver2) - at);
        var result = Vector128.ConditionalSelect(isNeg, Vector128.Create(Pi) - posRes, posRes);
        return Vector128.ConditionalSelect(isInvalid, Vector128.Create(double.NaN), result);
    }

    /// <summary>
    /// Computes acos(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        var ax = Vector256.Abs(x);
        var isInvalid = ~Vector256.LessThanOrEqual(ax, Vector256<double>.One);
        var isNeg = Vector256.LessThan(x, Vector256<double>.Zero);

        var axc = Vector256.Min(ax, Vector256<double>.One);
        var s = Vector256.Sqrt(Vector256.Max(Vector256<double>.Zero, (Vector256<double>.One - axc) * (Vector256<double>.One + axc)));
        var gtHalf = Vector256.GreaterThan(axc, Vector256.Create(SqrtHalf));
        var t = Vector256.ConditionalSelect(gtHalf, s / axc, axc / s);

        var gtTan = Vector256.GreaterThan(t, Vector256.Create(TanPi12));
        var z = Vector256.ConditionalSelect(gtTan, (t * Vector256.Create(Sqrt3) - Vector256<double>.One) / (t + Vector256.Create(Sqrt3)), t);
        var off = Vector256.ConditionalSelect(gtTan, Vector256.Create(PiOver6), Vector256<double>.Zero);

        var zz = z * z;
        var poly = Vector256.Create(C13) * zz + Vector256.Create(C12);
        poly = poly * zz + Vector256.Create(C11);
        poly = poly * zz + Vector256.Create(C10);
        poly = poly * zz + Vector256.Create(C9);
        poly = poly * zz + Vector256.Create(C8);
        poly = poly * zz + Vector256.Create(C7);
        poly = poly * zz + Vector256.Create(C6);
        poly = poly * zz + Vector256.Create(C5);
        poly = poly * zz + Vector256.Create(C4);
        poly = poly * zz + Vector256.Create(C3);
        poly = poly * zz + Vector256.Create(C2);
        poly = poly * zz + Vector256.Create(C1);

        var at = off + z * (Vector256<double>.One + zz * poly);
        var posRes = Vector256.ConditionalSelect(gtHalf, at, Vector256.Create(PiOver2) - at);
        var result = Vector256.ConditionalSelect(isNeg, Vector256.Create(Pi) - posRes, posRes);
        return Vector256.ConditionalSelect(isInvalid, Vector256.Create(double.NaN), result);
    }

    /// <summary>
    /// Computes acos(x) for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = Math.Acos(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Acos(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Acos(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the inverse cosine function (acos(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct AcosOperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes acos(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => MathF.Acos(x);

#if NET8_0_OR_GREATER
    private const float PiOver2 = 1.57079633f;
    private const float Pi = 3.14159265f;
    private const float P1 = 0.16666667f;
    private const float P2 = 0.075f;
    private const float P3 = 0.044642858f;
    private const float P4 = 0.030381944f;
    private const float P5 = 0.022372159f;
    private const float P6 = 0.017352764f;
    private const float P7 = 0.013964844f;
    private const float P8 = 0.011551801f;

    /// <summary>
    /// Computes acos(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        var ax = Vector128.Abs(x);
        var isInvalid = ~Vector128.LessThanOrEqual(ax, Vector128<float>.One);
        var isNeg = Vector128.LessThan(x, Vector128<float>.Zero);

        var axc = Vector128.Min(ax, Vector128<float>.One);
        var gtHalf = Vector128.GreaterThan(axc, Vector128.Create(0.5f));
        var z2 = Vector128.ConditionalSelect(gtHalf, Vector128.Create(0.5f) * (Vector128<float>.One - axc), axc * axc);
        var z = Vector128.ConditionalSelect(gtHalf, Vector128.Sqrt(z2), axc);

        var poly = Vector128.Create(P8) * z2 + Vector128.Create(P7);
        poly = poly * z2 + Vector128.Create(P6);
        poly = poly * z2 + Vector128.Create(P5);
        poly = poly * z2 + Vector128.Create(P4);
        poly = poly * z2 + Vector128.Create(P3);
        poly = poly * z2 + Vector128.Create(P2);
        poly = poly * z2 + Vector128.Create(P1);

        var p = z * (Vector128<float>.One + z2 * poly);
        var posRes = Vector128.ConditionalSelect(gtHalf, p + p, Vector128.Create(PiOver2) - p);
        var result = Vector128.ConditionalSelect(isNeg, Vector128.Create(Pi) - posRes, posRes);
        return Vector128.ConditionalSelect(isInvalid, Vector128.Create(float.NaN), result);
    }

    /// <summary>
    /// Computes acos(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        var ax = Vector256.Abs(x);
        var isInvalid = ~Vector256.LessThanOrEqual(ax, Vector256<float>.One);
        var isNeg = Vector256.LessThan(x, Vector256<float>.Zero);

        var axc = Vector256.Min(ax, Vector256<float>.One);
        var gtHalf = Vector256.GreaterThan(axc, Vector256.Create(0.5f));
        var z2 = Vector256.ConditionalSelect(gtHalf, Vector256.Create(0.5f) * (Vector256<float>.One - axc), axc * axc);
        var z = Vector256.ConditionalSelect(gtHalf, Vector256.Sqrt(z2), axc);

        var poly = Vector256.Create(P8) * z2 + Vector256.Create(P7);
        poly = poly * z2 + Vector256.Create(P6);
        poly = poly * z2 + Vector256.Create(P5);
        poly = poly * z2 + Vector256.Create(P4);
        poly = poly * z2 + Vector256.Create(P3);
        poly = poly * z2 + Vector256.Create(P2);
        poly = poly * z2 + Vector256.Create(P1);

        var p = z * (Vector256<float>.One + z2 * poly);
        var posRes = Vector256.ConditionalSelect(gtHalf, p + p, Vector256.Create(PiOver2) - p);
        var result = Vector256.ConditionalSelect(isNeg, Vector256.Create(Pi) - posRes, posRes);
        return Vector256.ConditionalSelect(isInvalid, Vector256.Create(float.NaN), result);
    }

    /// <summary>
    /// Computes acos(x) for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Acos(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Acos(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Acos(values[i]);
        return Vector512.Create(values);
    }
#endif
}
