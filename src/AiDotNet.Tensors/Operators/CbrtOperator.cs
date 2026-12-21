using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the cube root function (cbrt(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct CbrtOperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes cbrt(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x)
    {
#if NET5_0_OR_GREATER
        return Math.Cbrt(x);
#else
        return x < 0 ? -Math.Pow(-x, 1.0 / 3.0) : Math.Pow(x, 1.0 / 3.0);
#endif
    }

#if NET8_0_OR_GREATER
    private const double MinNormal = 2.2250738585072014e-308;
    private const double TwoPow54 = 18014398509481984.0;
    private const double InvTwoPow18 = 1.0 / 262144.0;
    private const double OneThird = 0.33333333333333333333;
    private const double Cbrt2 = 1.25992104989487316477;
    private const double Cbrt4 = 1.58740105196819947475;

    /// <summary>
    /// Computes cbrt(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        var ax = Vector128.Abs(x);
        var signBit = x.AsUInt64() & Vector128.Create(0x8000000000000000UL);
        var isSpecial = Vector128.Equals(ax, Vector128<double>.Zero) | ~Vector128.Equals(ax - ax, Vector128<double>.Zero);

        var isSub = Vector128.LessThan(ax, Vector128.Create(MinNormal)) & ~isSpecial;
        var a = Vector128.ConditionalSelect(isSub, ax * Vector128.Create(TwoPow54), ax);
        a = Vector128.ConditionalSelect(isSpecial, Vector128<double>.One, a);

        var bits = a.AsInt64();
        var e = Vector128.ConvertToDouble(Vector128.ShiftRightLogical(bits, 52) - Vector128.Create(1023L));
        var m = ((bits & Vector128.Create(0x000FFFFFFFFFFFFFL)) | Vector128.Create(0x3FF0000000000000L)).AsDouble();

        var q = Vector128.Floor(e * Vector128.Create(OneThird));
        var rem = e - Vector128.Create(3.0) * q;
        var mScaled = Vector128.ConditionalSelect(
            Vector128.Equals(rem, Vector128<double>.Zero),
            m,
            Vector128.ConditionalSelect(Vector128.Equals(rem, Vector128<double>.One), m + m, m * Vector128.Create(4.0)));
        var remScale = Vector128.ConditionalSelect(
            Vector128.Equals(rem, Vector128<double>.Zero),
            Vector128<double>.One,
            Vector128.ConditionalSelect(Vector128.Equals(rem, Vector128<double>.One), Vector128.Create(Cbrt2), Vector128.Create(Cbrt4)));

        var y = remScale * (Vector128.Create(0.625) + Vector128.Create(0.375) * m);

        var twoM = mScaled + mScaled;
        var y3 = y * y * y;
        y = y * (y3 + twoM) / (y3 + y3 + mScaled);
        y3 = y * y * y;
        y = y * (y3 + twoM) / (y3 + y3 + mScaled);
        y3 = y * y * y;
        y = y * (y3 + twoM) / (y3 + y3 + mScaled);

        var qi = Vector128.ConvertToInt64(q);
        var pow2q = Vector128.ShiftLeft(qi + Vector128.Create(1023L), 52).AsDouble();
        y *= pow2q;

        y = Vector128.ConditionalSelect(isSub, y * Vector128.Create(InvTwoPow18), y);
        var result = (y.AsUInt64() | signBit).AsDouble();
        return Vector128.ConditionalSelect(isSpecial, x, result);
    }

    /// <summary>
    /// Computes cbrt(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        var ax = Vector256.Abs(x);
        var signBit = x.AsUInt64() & Vector256.Create(0x8000000000000000UL);
        var isSpecial = Vector256.Equals(ax, Vector256<double>.Zero) | ~Vector256.Equals(ax - ax, Vector256<double>.Zero);

        var isSub = Vector256.LessThan(ax, Vector256.Create(MinNormal)) & ~isSpecial;
        var a = Vector256.ConditionalSelect(isSub, ax * Vector256.Create(TwoPow54), ax);
        a = Vector256.ConditionalSelect(isSpecial, Vector256<double>.One, a);

        var bits = a.AsInt64();
        var e = Vector256.ConvertToDouble(Vector256.ShiftRightLogical(bits, 52) - Vector256.Create(1023L));
        var m = ((bits & Vector256.Create(0x000FFFFFFFFFFFFFL)) | Vector256.Create(0x3FF0000000000000L)).AsDouble();

        var q = Vector256.Floor(e * Vector256.Create(OneThird));
        var rem = e - Vector256.Create(3.0) * q;
        var mScaled = Vector256.ConditionalSelect(
            Vector256.Equals(rem, Vector256<double>.Zero),
            m,
            Vector256.ConditionalSelect(Vector256.Equals(rem, Vector256<double>.One), m + m, m * Vector256.Create(4.0)));
        var remScale = Vector256.ConditionalSelect(
            Vector256.Equals(rem, Vector256<double>.Zero),
            Vector256<double>.One,
            Vector256.ConditionalSelect(Vector256.Equals(rem, Vector256<double>.One), Vector256.Create(Cbrt2), Vector256.Create(Cbrt4)));

        var y = remScale * (Vector256.Create(0.625) + Vector256.Create(0.375) * m);

        var twoM = mScaled + mScaled;
        var y3 = y * y * y;
        y = y * (y3 + twoM) / (y3 + y3 + mScaled);
        y3 = y * y * y;
        y = y * (y3 + twoM) / (y3 + y3 + mScaled);
        y3 = y * y * y;
        y = y * (y3 + twoM) / (y3 + y3 + mScaled);

        var qi = Vector256.ConvertToInt64(q);
        var pow2q = Vector256.ShiftLeft(qi + Vector256.Create(1023L), 52).AsDouble();
        y *= pow2q;

        y = Vector256.ConditionalSelect(isSub, y * Vector256.Create(InvTwoPow18), y);
        var result = (y.AsUInt64() | signBit).AsDouble();
        return Vector256.ConditionalSelect(isSpecial, x, result);
    }

    /// <summary>
    /// Computes cbrt(x) for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = Math.Cbrt(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Cbrt(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = Math.Cbrt(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the cube root function (cbrt(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct CbrtOperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes cbrt(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x)
    {
#if NET5_0_OR_GREATER
        return MathF.Cbrt(x);
#else
        return x < 0 ? -(float)Math.Pow(-x, 1.0 / 3.0) : (float)Math.Pow(x, 1.0 / 3.0);
#endif
    }

#if NET8_0_OR_GREATER
    private const float MinNormal = 1.17549435e-38f;
    private const float TwoPow24 = 16777216.0f;
    private const float InvTwoPow8 = 1.0f / 256.0f;
    private const float OneThird = 0.33333334f;
    private const float Cbrt2 = 1.25992105f;
    private const float Cbrt4 = 1.58740105f;

    /// <summary>
    /// Computes cbrt(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        var ax = Vector128.Abs(x);
        var signBit = x.AsUInt32() & Vector128.Create(0x80000000U);
        var isSpecial = Vector128.Equals(ax, Vector128<float>.Zero) | ~Vector128.Equals(ax - ax, Vector128<float>.Zero);

        var isSub = Vector128.LessThan(ax, Vector128.Create(MinNormal)) & ~isSpecial;
        var a = Vector128.ConditionalSelect(isSub, ax * Vector128.Create(TwoPow24), ax);
        a = Vector128.ConditionalSelect(isSpecial, Vector128<float>.One, a);

        var bits = a.AsInt32();
        var e = Vector128.ConvertToSingle(Vector128.ShiftRightLogical(bits, 23) - Vector128.Create(127));
        var m = ((bits & Vector128.Create(0x007FFFFF)) | Vector128.Create(0x3F800000)).AsSingle();

        var q = Vector128.Floor(e * Vector128.Create(OneThird));
        var rem = e - Vector128.Create(3.0f) * q;
        var mScaled = Vector128.ConditionalSelect(
            Vector128.Equals(rem, Vector128<float>.Zero),
            m,
            Vector128.ConditionalSelect(Vector128.Equals(rem, Vector128<float>.One), m + m, m * Vector128.Create(4.0f)));
        var remScale = Vector128.ConditionalSelect(
            Vector128.Equals(rem, Vector128<float>.Zero),
            Vector128<float>.One,
            Vector128.ConditionalSelect(Vector128.Equals(rem, Vector128<float>.One), Vector128.Create(Cbrt2), Vector128.Create(Cbrt4)));

        var y = remScale * (Vector128.Create(0.625f) + Vector128.Create(0.375f) * m);

        var twoM = mScaled + mScaled;
        var y3 = y * y * y;
        y = y * (y3 + twoM) / (y3 + y3 + mScaled);
        y3 = y * y * y;
        y = y * (y3 + twoM) / (y3 + y3 + mScaled);

        var qi = Vector128.ConvertToInt32(q);
        var pow2q = Vector128.ShiftLeft(qi + Vector128.Create(127), 23).AsSingle();
        y *= pow2q;

        y = Vector128.ConditionalSelect(isSub, y * Vector128.Create(InvTwoPow8), y);
        var result = (y.AsUInt32() | signBit).AsSingle();
        return Vector128.ConditionalSelect(isSpecial, x, result);
    }

    /// <summary>
    /// Computes cbrt(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        var ax = Vector256.Abs(x);
        var signBit = x.AsUInt32() & Vector256.Create(0x80000000U);
        var isSpecial = Vector256.Equals(ax, Vector256<float>.Zero) | ~Vector256.Equals(ax - ax, Vector256<float>.Zero);

        var isSub = Vector256.LessThan(ax, Vector256.Create(MinNormal)) & ~isSpecial;
        var a = Vector256.ConditionalSelect(isSub, ax * Vector256.Create(TwoPow24), ax);
        a = Vector256.ConditionalSelect(isSpecial, Vector256<float>.One, a);

        var bits = a.AsInt32();
        var e = Vector256.ConvertToSingle(Vector256.ShiftRightLogical(bits, 23) - Vector256.Create(127));
        var m = ((bits & Vector256.Create(0x007FFFFF)) | Vector256.Create(0x3F800000)).AsSingle();

        var q = Vector256.Floor(e * Vector256.Create(OneThird));
        var rem = e - Vector256.Create(3.0f) * q;
        var mScaled = Vector256.ConditionalSelect(
            Vector256.Equals(rem, Vector256<float>.Zero),
            m,
            Vector256.ConditionalSelect(Vector256.Equals(rem, Vector256<float>.One), m + m, m * Vector256.Create(4.0f)));
        var remScale = Vector256.ConditionalSelect(
            Vector256.Equals(rem, Vector256<float>.Zero),
            Vector256<float>.One,
            Vector256.ConditionalSelect(Vector256.Equals(rem, Vector256<float>.One), Vector256.Create(Cbrt2), Vector256.Create(Cbrt4)));

        var y = remScale * (Vector256.Create(0.625f) + Vector256.Create(0.375f) * m);

        var twoM = mScaled + mScaled;
        var y3 = y * y * y;
        y = y * (y3 + twoM) / (y3 + y3 + mScaled);
        y3 = y * y * y;
        y = y * (y3 + twoM) / (y3 + y3 + mScaled);

        var qi = Vector256.ConvertToInt32(q);
        var pow2q = Vector256.ShiftLeft(qi + Vector256.Create(127), 23).AsSingle();
        y *= pow2q;

        y = Vector256.ConditionalSelect(isSub, y * Vector256.Create(InvTwoPow8), y);
        var result = (y.AsUInt32() | signBit).AsSingle();
        return Vector256.ConditionalSelect(isSpecial, x, result);
    }

    /// <summary>
    /// Computes cbrt(x) for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Cbrt(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Cbrt(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathF.Cbrt(values[i]);
        return Vector512.Create(values);
    }
#endif
}
