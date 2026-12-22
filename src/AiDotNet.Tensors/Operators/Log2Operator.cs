using System;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
#endif
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;

namespace AiDotNet.Tensors.Operators;

/// <summary>
/// Implements the base-2 logarithm function (log2(x)) using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct Log2OperatorDouble : IUnaryOperator<double, double>
{
    /// <summary>
    /// Computes log2(x) for a single double value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public double Invoke(double x) => MathHelper.Log2(x);

#if NET8_0_OR_GREATER
    private const double TwoOverLn2 = 2.885390081777926814719849362004;
    private const double Sqrt2 = 1.414213562373095048801688724210;
    private const double MinNormal = 2.2250738585072014e-308;
    private const double SubnormalScale = 4503599627370496.0;

    /// <summary>
    /// Computes log2(x) for a Vector128 of doubles (2 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<double> Invoke(Vector128<double> x)
    {
        if (!Vector128.EqualsAll(Vector128.LessThanOrEqual(x, Vector128<double>.Zero), Vector128<double>.Zero))
            throw new ArgumentOutOfRangeException(nameof(x), "Logarithm is undefined for zero or negative values.");

        var isSubnormal = Vector128.BitwiseAnd(Vector128.GreaterThan(x, Vector128<double>.Zero), Vector128.LessThan(x, Vector128.Create(MinNormal)));
        var adjX = Vector128.ConditionalSelect(isSubnormal, x * Vector128.Create(SubnormalScale), x);
        var expBias = Vector128.ConditionalSelect(isSubnormal, Vector128.Create(1075.0), Vector128.Create(1023.0));

        var bits = adjX.AsInt64();
        var e = Vector128.ConvertToDouble(Vector128.ShiftRightLogical(bits, 52)) - expBias;
        var m = Vector128.BitwiseOr(Vector128.BitwiseAnd(bits, Vector128.Create(0x000FFFFFFFFFFFFFL)), Vector128.Create(0x3FF0000000000000L)).AsDouble();

        var gtSqrt2 = Vector128.GreaterThanOrEqual(m, Vector128.Create(Sqrt2));
        m = Vector128.ConditionalSelect(gtSqrt2, m * Vector128.Create(0.5), m);
        e = Vector128.ConditionalSelect(gtSqrt2, e + Vector128.Create(1.0), e);

        var u = (m - Vector128.Create(1.0)) / (m + Vector128.Create(1.0));
        var u2 = u * u;
        var p = Vector128.Create(1.0 / 19.0);
        p = p * u2 + Vector128.Create(1.0 / 17.0);
        p = p * u2 + Vector128.Create(1.0 / 15.0);
        p = p * u2 + Vector128.Create(1.0 / 13.0);
        p = p * u2 + Vector128.Create(1.0 / 11.0);
        p = p * u2 + Vector128.Create(1.0 / 9.0);
        p = p * u2 + Vector128.Create(1.0 / 7.0);
        p = p * u2 + Vector128.Create(1.0 / 5.0);
        p = p * u2 + Vector128.Create(1.0 / 3.0);
        p = p * u2 + Vector128.Create(1.0);
        var res = e + Vector128.Create(TwoOverLn2) * u * p;

        res = Vector128.ConditionalSelect(Vector128.Equals(x, Vector128<double>.Zero), Vector128.Create(double.NegativeInfinity), res);
        res = Vector128.ConditionalSelect(Vector128.Equals(x, Vector128.Create(double.PositiveInfinity)), Vector128.Create(double.PositiveInfinity), res);
        var invalid = Vector128.BitwiseOr(Vector128.LessThan(x, Vector128<double>.Zero), Vector128.OnesComplement(Vector128.Equals(x, x)));
        return Vector128.ConditionalSelect(invalid, Vector128.Create(double.NaN), res);
    }

    /// <summary>
    /// Computes log2(x) for a Vector256 of doubles (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<double> Invoke(Vector256<double> x)
    {
        if (!Vector256.EqualsAll(Vector256.LessThanOrEqual(x, Vector256<double>.Zero), Vector256<double>.Zero))
            throw new ArgumentOutOfRangeException(nameof(x), "Logarithm is undefined for zero or negative values.");

        var isSubnormal = Vector256.BitwiseAnd(Vector256.GreaterThan(x, Vector256<double>.Zero), Vector256.LessThan(x, Vector256.Create(MinNormal)));
        var adjX = Vector256.ConditionalSelect(isSubnormal, x * Vector256.Create(SubnormalScale), x);
        var expBias = Vector256.ConditionalSelect(isSubnormal, Vector256.Create(1075.0), Vector256.Create(1023.0));

        var bits = adjX.AsInt64();
        var e = Vector256.ConvertToDouble(Vector256.ShiftRightLogical(bits, 52)) - expBias;
        var m = Vector256.BitwiseOr(Vector256.BitwiseAnd(bits, Vector256.Create(0x000FFFFFFFFFFFFFL)), Vector256.Create(0x3FF0000000000000L)).AsDouble();

        var gtSqrt2 = Vector256.GreaterThanOrEqual(m, Vector256.Create(Sqrt2));
        m = Vector256.ConditionalSelect(gtSqrt2, m * Vector256.Create(0.5), m);
        e = Vector256.ConditionalSelect(gtSqrt2, e + Vector256.Create(1.0), e);

        var u = (m - Vector256.Create(1.0)) / (m + Vector256.Create(1.0));
        var u2 = u * u;
        var p = Vector256.Create(1.0 / 19.0);
        p = p * u2 + Vector256.Create(1.0 / 17.0);
        p = p * u2 + Vector256.Create(1.0 / 15.0);
        p = p * u2 + Vector256.Create(1.0 / 13.0);
        p = p * u2 + Vector256.Create(1.0 / 11.0);
        p = p * u2 + Vector256.Create(1.0 / 9.0);
        p = p * u2 + Vector256.Create(1.0 / 7.0);
        p = p * u2 + Vector256.Create(1.0 / 5.0);
        p = p * u2 + Vector256.Create(1.0 / 3.0);
        p = p * u2 + Vector256.Create(1.0);
        var res = e + Vector256.Create(TwoOverLn2) * u * p;

        res = Vector256.ConditionalSelect(Vector256.Equals(x, Vector256<double>.Zero), Vector256.Create(double.NegativeInfinity), res);
        res = Vector256.ConditionalSelect(Vector256.Equals(x, Vector256.Create(double.PositiveInfinity)), Vector256.Create(double.PositiveInfinity), res);
        var invalid = Vector256.BitwiseOr(Vector256.LessThan(x, Vector256<double>.Zero), Vector256.OnesComplement(Vector256.Equals(x, x)));
        return Vector256.ConditionalSelect(invalid, Vector256.Create(double.NaN), res);
    }

    /// <summary>
    /// Computes log2(x) for a Vector512 of doubles (8 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathHelper.Log2(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<double> Invoke(Vector256<double> x)
    {
        Span<double> values = stackalloc double[Vector256<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathHelper.Log2(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<double> Invoke(Vector512<double> x)
    {
        Span<double> values = stackalloc double[Vector512<double>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathHelper.Log2(values[i]);
        return Vector512.Create(values);
    }
#endif
}

/// <summary>
/// Implements the base-2 logarithm function (log2(x)) for single-precision floats using hardware-accelerated SIMD instructions.
/// </summary>
public readonly struct Log2OperatorFloat : IUnaryOperator<float, float>
{
    /// <summary>
    /// Computes log2(x) for a single float value.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public float Invoke(float x) => (float)MathHelper.Log2(x);

#if NET8_0_OR_GREATER
    private const float TwoOverLn2 = 2.8853900817779268f;
    private const float Sqrt2 = 1.4142135623730951f;
    private const float MinNormal = 1.17549435e-38f;
    private const float SubnormalScale = 16777216.0f;

    /// <summary>
    /// Computes log2(x) for a Vector128 of floats (4 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector128<float> Invoke(Vector128<float> x)
    {
        if (!Vector128.EqualsAll(Vector128.LessThanOrEqual(x, Vector128<float>.Zero), Vector128<float>.Zero))
            throw new ArgumentOutOfRangeException(nameof(x), "Logarithm is undefined for zero or negative values.");

        var isSubnormal = Vector128.BitwiseAnd(Vector128.GreaterThan(x, Vector128<float>.Zero), Vector128.LessThan(x, Vector128.Create(MinNormal)));
        var adjX = Vector128.ConditionalSelect(isSubnormal, x * Vector128.Create(SubnormalScale), x);
        var expBias = Vector128.ConditionalSelect(isSubnormal, Vector128.Create(151.0f), Vector128.Create(127.0f));

        var bits = adjX.AsInt32();
        var e = Vector128.ConvertToSingle(Vector128.ShiftRightLogical(bits, 23)) - expBias;
        var m = Vector128.BitwiseOr(Vector128.BitwiseAnd(bits, Vector128.Create(0x007FFFFF)), Vector128.Create(0x3F800000)).AsSingle();

        var gtSqrt2 = Vector128.GreaterThanOrEqual(m, Vector128.Create(Sqrt2));
        m = Vector128.ConditionalSelect(gtSqrt2, m * Vector128.Create(0.5f), m);
        e = Vector128.ConditionalSelect(gtSqrt2, e + Vector128.Create(1.0f), e);

        var u = (m - Vector128.Create(1.0f)) / (m + Vector128.Create(1.0f));
        var u2 = u * u;
        var p = Vector128.Create(1.0f / 9.0f);
        p = p * u2 + Vector128.Create(1.0f / 7.0f);
        p = p * u2 + Vector128.Create(1.0f / 5.0f);
        p = p * u2 + Vector128.Create(1.0f / 3.0f);
        p = p * u2 + Vector128.Create(1.0f);
        var res = e + Vector128.Create(TwoOverLn2) * u * p;

        res = Vector128.ConditionalSelect(Vector128.Equals(x, Vector128<float>.Zero), Vector128.Create(float.NegativeInfinity), res);
        res = Vector128.ConditionalSelect(Vector128.Equals(x, Vector128.Create(float.PositiveInfinity)), Vector128.Create(float.PositiveInfinity), res);
        var invalid = Vector128.BitwiseOr(Vector128.LessThan(x, Vector128<float>.Zero), Vector128.OnesComplement(Vector128.Equals(x, x)));
        return Vector128.ConditionalSelect(invalid, Vector128.Create(float.NaN), res);
    }

    /// <summary>
    /// Computes log2(x) for a Vector256 of floats (8 values).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Vector256<float> Invoke(Vector256<float> x)
    {
        if (!Vector256.EqualsAll(Vector256.LessThanOrEqual(x, Vector256<float>.Zero), Vector256<float>.Zero))
            throw new ArgumentOutOfRangeException(nameof(x), "Logarithm is undefined for zero or negative values.");

        var isSubnormal = Vector256.BitwiseAnd(Vector256.GreaterThan(x, Vector256<float>.Zero), Vector256.LessThan(x, Vector256.Create(MinNormal)));
        var adjX = Vector256.ConditionalSelect(isSubnormal, x * Vector256.Create(SubnormalScale), x);
        var expBias = Vector256.ConditionalSelect(isSubnormal, Vector256.Create(151.0f), Vector256.Create(127.0f));

        var bits = adjX.AsInt32();
        var e = Vector256.ConvertToSingle(Vector256.ShiftRightLogical(bits, 23)) - expBias;
        var m = Vector256.BitwiseOr(Vector256.BitwiseAnd(bits, Vector256.Create(0x007FFFFF)), Vector256.Create(0x3F800000)).AsSingle();

        var gtSqrt2 = Vector256.GreaterThanOrEqual(m, Vector256.Create(Sqrt2));
        m = Vector256.ConditionalSelect(gtSqrt2, m * Vector256.Create(0.5f), m);
        e = Vector256.ConditionalSelect(gtSqrt2, e + Vector256.Create(1.0f), e);

        var u = (m - Vector256.Create(1.0f)) / (m + Vector256.Create(1.0f));
        var u2 = u * u;
        var p = Vector256.Create(1.0f / 9.0f);
        p = p * u2 + Vector256.Create(1.0f / 7.0f);
        p = p * u2 + Vector256.Create(1.0f / 5.0f);
        p = p * u2 + Vector256.Create(1.0f / 3.0f);
        p = p * u2 + Vector256.Create(1.0f);
        var res = e + Vector256.Create(TwoOverLn2) * u * p;

        res = Vector256.ConditionalSelect(Vector256.Equals(x, Vector256<float>.Zero), Vector256.Create(float.NegativeInfinity), res);
        res = Vector256.ConditionalSelect(Vector256.Equals(x, Vector256.Create(float.PositiveInfinity)), Vector256.Create(float.PositiveInfinity), res);
        var invalid = Vector256.BitwiseOr(Vector256.LessThan(x, Vector256<float>.Zero), Vector256.OnesComplement(Vector256.Equals(x, x)));
        return Vector256.ConditionalSelect(invalid, Vector256.Create(float.NaN), res);
    }

    /// <summary>
    /// Computes log2(x) for a Vector512 of floats (16 values).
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
        for (int i = 0; i < values.Length; i++) values[i] = MathHelper.Log2(values[i]);
        return Vector128.Create(values);
    }

    public Vector256<float> Invoke(Vector256<float> x)
    {
        Span<float> values = stackalloc float[Vector256<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathHelper.Log2(values[i]);
        return Vector256.Create(values);
    }

    public Vector512<float> Invoke(Vector512<float> x)
    {
        Span<float> values = stackalloc float[Vector512<float>.Count];
        x.CopyTo(values);
        for (int i = 0; i < values.Length; i++) values[i] = MathHelper.Log2(values[i]);
        return Vector512.Create(values);
    }
#endif
}
