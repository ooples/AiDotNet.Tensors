// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// IEEE 754-2019 minimum/maximum on every target framework.
/// <para>
/// <see cref="Math.Min(double, double)"/> and <see cref="Math.Max(double, double)"/> follow IEEE 754-2019 on
/// .NET Core 3.0+ (a NaN operand propagates, and <c>-0.0 &lt; +0.0</c>), but on .NET Framework they compare with
/// <c>&lt;</c>/<c>&gt;</c> only, so <c>Math.Min(-0.0, +0.0)</c> returns <c>+0.0</c> and the CPU engine disagreed with
/// the device kernels (fminf/fmaxf) on the sign of a zero result. Element-value min/max goes through this type so
/// the result is the same on every runtime.
/// </para>
/// </summary>
internal static class IeeeMinMax
{
    /// <summary>IEEE 754-2019 <c>maximum</c>: a NaN operand propagates; <c>+0.0</c> is greater than <c>-0.0</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double Max(double x, double y)
    {
#if NETCOREAPP3_0_OR_GREATER
        return Math.Max(x, y);
#else
        if (double.IsNaN(x)) return x;
        if (double.IsNaN(y)) return y;
        if (x != y) return x > y ? x : y;
        return BitConverter.DoubleToInt64Bits(x) < 0 ? y : x;   // equal: only ±0 can differ; prefer +0
#endif
    }

    /// <summary>IEEE 754-2019 <c>minimum</c>: a NaN operand propagates; <c>-0.0</c> is less than <c>+0.0</c>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double Min(double x, double y)
    {
#if NETCOREAPP3_0_OR_GREATER
        return Math.Min(x, y);
#else
        if (double.IsNaN(x)) return x;
        if (double.IsNaN(y)) return y;
        if (x != y) return x < y ? x : y;
        return BitConverter.DoubleToInt64Bits(x) < 0 ? x : y;   // equal: only ±0 can differ; prefer -0
#endif
    }

    /// <summary>IEEE 754-2019 <c>maximum</c> for <see cref="float"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Max(float x, float y)
    {
#if NETCOREAPP3_0_OR_GREATER
        return Math.Max(x, y);
#else
        if (float.IsNaN(x)) return x;
        if (float.IsNaN(y)) return y;
        if (x != y) return x > y ? x : y;
        return IsNegativeZeroOrNegative(x) ? y : x;
#endif
    }

    /// <summary>IEEE 754-2019 <c>minimum</c> for <see cref="float"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Min(float x, float y)
    {
#if NETCOREAPP3_0_OR_GREATER
        return Math.Min(x, y);
#else
        if (float.IsNaN(x)) return x;
        if (float.IsNaN(y)) return y;
        if (x != y) return x < y ? x : y;
        return IsNegativeZeroOrNegative(x) ? x : y;
#endif
    }

    /// <summary>C <c>fmax</c> (IEEE 754-2019 <c>maximumNumber</c>): a NaN operand yields the other one.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double MaxNumber(double x, double y)
        => double.IsNaN(x) ? y : double.IsNaN(y) ? x : Max(x, y);

    /// <summary>C <c>fmin</c> (IEEE 754-2019 <c>minimumNumber</c>): a NaN operand yields the other one.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static double MinNumber(double x, double y)
        => double.IsNaN(x) ? y : double.IsNaN(y) ? x : Min(x, y);

#if !NETCOREAPP3_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool IsNegativeZeroOrNegative(float value)
        => BitConverter.DoubleToInt64Bits(value) < 0;   // widening keeps the sign bit, including for -0
#endif
}
