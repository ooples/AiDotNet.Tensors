using System;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// IEEE 754 binary16 bit conversions, matching .NET's <c>System.Half</c> bit for bit: a single round to nearest even
/// from double or float (subnormals included), overflow to infinity, quiet NaN with the high payload bits kept.
/// The .NET Framework / .NET Standard <c>System.Half</c> stand-in is built on these.
/// </summary>
internal static class HalfBits
{
    internal const ushort PositiveInfinityBits = 0x7C00;
    internal const ushort NegativeInfinityBits = 0xFC00;
    internal const ushort NaNBits = 0xFE00;          // what (Half)float.NaN gives on .NET
    internal const ushort MaxValueBits = 0x7BFF;     // 65504
    internal const ushort MinValueBits = 0xFBFF;     // -65504
    internal const ushort EpsilonBits = 0x0001;      // 2^-24, the smallest subnormal
    internal const ushort NegativeZeroBits = 0x8000;
    private const int ExponentBias = 15, MantissaBits = 10, DoubleMantissaBits = 52, DoubleBias = 1023;

    /// <summary>Rounds a double to binary16 (round to nearest, ties to even).</summary>
    internal static ushort FromDouble(double value)
    {
        ulong bits = (ulong)BitConverter.DoubleToInt64Bits(value);
        ushort sign = (ushort)((bits >> 48) & 0x8000);
        int exponent = (int)((bits >> DoubleMantissaBits) & 0x7FF);
        ulong mantissa = bits & ((1UL << DoubleMantissaBits) - 1);
        if (exponent == 0x7FF)
            return mantissa == 0 ? (ushort)(sign | PositiveInfinityBits)
                : (ushort)(sign | PositiveInfinityBits | 0x200 | (ushort)(mantissa >> (DoubleMantissaBits - MantissaBits)));
        if (exponent == 0) return sign; // double subnormals are far below half's smallest subnormal
        int e = exponent - DoubleBias;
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
        // q carries the implicit bit (1024) for normals, so adding it to the exponent field is the encoding, and a
        // rounding carry to 2048 moves into the exponent (or to infinity) by itself.
        ulong encoded = ((ulong)(eh + ExponentBias - 1) << MantissaBits) + q;
        return encoded >= PositiveInfinityBits ? (ushort)(sign | PositiveInfinityBits) : (ushort)(sign | (ushort)encoded);
    }

    /// <summary>Rounds a float to binary16 (one rounding: the float widens to double exactly).</summary>
    internal static ushort FromSingle(float value) => FromDouble(value);

    /// <summary>The exact float value of binary16 bits.</summary>
    internal static float ToSingle(ushort bits)
    {
        uint sign = (uint)(bits & 0x8000) << 16;
        uint exponent = (uint)(bits >> MantissaBits) & 0x1F;
        uint mantissa = bits & 0x3FFu;
        if (exponent == 0x1F) return FromBits((sign | 0x7F800000u | (mantissa << 13)));
        if (exponent != 0)
            return FromBits((sign | ((exponent + 127 - ExponentBias) << 23) | (mantissa << 13)));
        float magnitude = mantissa * (1f / 16777216f);
        return sign != 0 ? -magnitude : magnitude;
    }

    private static unsafe float FromBits(uint bits) => *(float*)&bits;

    internal static bool IsNaN(ushort bits) => (bits & 0x7FFF) > PositiveInfinityBits;
    internal static bool IsZero(ushort bits) => (bits & 0x7FFF) == 0;
}
