// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace AiDotNet.Tensors.NumericOperations;

/// <summary>Bit-level helpers for <see cref="Half"/>. .NET 5+ has
/// <c>BitConverter.HalfToUInt16Bits</c> but net471 doesn't; this helper
/// keeps the call site portable.</summary>
internal static class HalfBits
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ushort GetBits(Half value)
    {
#if NET5_0_OR_GREATER
        return BitConverter.HalfToUInt16Bits(value);
#else
        // The .NET Framework / .NET Standard Half stores its binary16 bits, so they are read as they are.
        return value.RawValue;
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Half FromBits(ushort raw)
    {
#if NET5_0_OR_GREATER
        return BitConverter.UInt16BitsToHalf(raw);
#else
        // Raw bits, not a float round trip: a signalling NaN such as 0x7C01 is restored exactly.
        return Half.FromRawBits(raw);
#endif
    }

    // ── IEEE 754 binary16 conversions (System.Half semantics, bit for bit) ───────────────────────────────────────

    internal const int MantissaBits = 10, ExponentBias = 15, ExponentMask = 0x1F;
    internal const ushort SignBit = 0x8000;
    internal const ushort MagnitudeMask = 0x7FFF;
    internal const ushort MantissaMask = 0x03FF;
    internal const ushort QuietBit = 0x0200;            // highest mantissa bit
    internal const ushort PositiveInfinityBits = 0x7C00;
    internal const ushort NegativeInfinityBits = SignBit | PositiveInfinityBits;
    internal const ushort NaNBits = SignBit | PositiveInfinityBits | QuietBit; // what (Half)float.NaN gives on .NET
    internal const ushort MaxValueBits = 0x7BFF;        // 65504
    internal const ushort MinValueBits = SignBit | MaxValueBits;
    internal const ushort EpsilonBits = 0x0001;         // 2^-24, the smallest subnormal
    internal const ushort NegativeZeroBits = SignBit;

    private const int SingleMantissaBits = 23, SingleExponentBias = 127;
    private const uint SingleExponentField = 0xFF;
    private const int DoubleMantissaBits = 52, DoubleExponentBias = 1023;
    private const int DoubleExponentField = 0x7FF;
    // Smallest binary16 subnormal, 2^(1 - bias - mantissa bits) = 2^-24: the unit a subnormal mantissa counts.
    private const float SubnormalUnit = 1f / (1 << (ExponentBias - 1 + MantissaBits));

    /// <summary>Rounds a double to binary16 (round to nearest, ties to even; overflow to infinity; quiet NaN).</summary>
    internal static ushort FromDouble(double value)
    {
        ulong bits = (ulong)BitConverter.DoubleToInt64Bits(value);
        ushort sign = (ushort)((bits >> 48) & SignBit);
        int exponent = (int)(bits >> DoubleMantissaBits) & DoubleExponentField;
        ulong mantissa = bits & ((1UL << DoubleMantissaBits) - 1);
        if (exponent == DoubleExponentField)
            return mantissa == 0 ? (ushort)(sign | PositiveInfinityBits)
                : (ushort)(sign | PositiveInfinityBits | QuietBit | (ushort)(mantissa >> (DoubleMantissaBits - MantissaBits)));
        if (exponent == 0) return sign; // double subnormals are far below half's smallest subnormal
        int e = exponent - DoubleExponentBias;
        if (e > ExponentBias) return (ushort)(sign | PositiveInfinityBits);
        int eh = Math.Max(e, 1 - ExponentBias);
        // |value| = M·2^(e-52); the result's unit is 2^(eh-10), so q = M >> shift with shift = 42 + eh - e.
        int shift = DoubleMantissaBits - MantissaBits + eh - e;
        if (shift > DoubleMantissaBits + 1) return sign; // below half the smallest subnormal
        ulong m = mantissa | (1UL << DoubleMantissaBits);
        ulong q = m >> shift;
        ulong remainder = m & ((1UL << shift) - 1);
        ulong halfway = 1UL << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (q & 1) != 0)) q++;
        // q carries the implicit bit for normals, so adding it to the exponent field is the encoding, and a rounding
        // carry moves into the exponent (or to infinity) by itself.
        ulong encoded = ((ulong)(eh + ExponentBias - 1) << MantissaBits) + q;
        return encoded >= PositiveInfinityBits ? (ushort)(sign | PositiveInfinityBits) : (ushort)(sign | (ushort)encoded);
    }

    /// <summary>Rounds a float to binary16 (one rounding: the float widens to double exactly).</summary>
    internal static ushort FromSingle(float value) => FromDouble(value);

    /// <summary>The exact float value of binary16 bits.</summary>
    internal static float ToSingle(ushort bits)
    {
        const int widen = SingleMantissaBits - MantissaBits;
        uint sign = (uint)(bits & SignBit) << 16;
        uint exponent = (uint)(bits >> MantissaBits) & ExponentMask;
        uint mantissa = bits & (uint)MantissaMask;
        if (exponent == ExponentMask) return FromSingleBits(sign | (SingleExponentField << SingleMantissaBits) | (mantissa << widen));
        if (exponent != 0)
            return FromSingleBits(sign | ((exponent + SingleExponentBias - ExponentBias) << SingleMantissaBits) | (mantissa << widen));
        float magnitude = mantissa * SubnormalUnit;
        return sign != 0 ? -magnitude : magnitude;
    }

    private static unsafe float FromSingleBits(uint bits) => *(float*)&bits;

    internal static bool IsNaN(ushort bits) => (bits & MagnitudeMask) > PositiveInfinityBits;
    internal static bool IsInfinity(ushort bits) => (bits & MagnitudeMask) == PositiveInfinityBits;
    internal static bool IsZero(ushort bits) => (bits & MagnitudeMask) == 0;
}
