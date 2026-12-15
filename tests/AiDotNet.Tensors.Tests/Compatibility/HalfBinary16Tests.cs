using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Compatibility;

/// <summary>
/// <c>System.Half</c> is binary16 on every target: the .NET Framework stand-in (built on <see cref="HalfBits"/>) and
/// the runtime's type give the same bits for the same sweep. On net10.0 the sweep is checked against the runtime's
/// <c>System.Half</c> value by value; both frameworks then check the same fingerprint.
/// </summary>
public class HalfBinary16Tests
{
    private static ushort Bits(Half value)
    {
#if NET5_0_OR_GREATER
        return BitConverter.HalfToUInt16Bits(value);
#else
        return value.RawValue;
#endif
    }

    private static Half FromBits(ushort bits)
    {
#if NET5_0_OR_GREATER
        return BitConverter.UInt16BitsToHalf(bits);
#else
        return Half.FromRawBits(bits);
#endif
    }

    // Edge cases plus a deterministic spread over every binade a float can reach, both signs.
    private static List<double> Sweep()
    {
        var values = new List<double>
        {
            0, -0.0, 1, -1, 65504, 65519.99, 65520, 65536, 1e5, double.MaxValue, 1e-8, 2.98e-8, 2.9802322387695312e-8,
            2.9802322387695313e-8, 5.9604644775390625e-8, 8.940696716308594e-8, 6.097555160522461e-5, 6.103515625e-5,
            1.00048828125, 1.000732421875, 1.0009765625, 2049, 2050, 2051, 4097, 0.1, 1.0 / 3, Math.PI, 1e-300, 5e-324,
            double.PositiveInfinity, double.NegativeInfinity, double.NaN, double.Epsilon,
        };
        var random = new Random(2026);
        for (int i = 0; i < 20000; i++)
        {
            double mantissa = random.NextDouble() + 1;
            int exponent = random.Next(-30, 18);
            values.Add((random.Next(2) == 0 ? -1 : 1) * mantissa * Math.Pow(2, exponent));
        }
        // Exact halfway points between neighbouring halves (ties to even) and one ulp of double either side.
        for (int bits = 0; bits < 0x7C00; bits += 37)
        {
            double low = HalfBits.ToSingle((ushort)bits), high = HalfBits.ToSingle((ushort)(bits + 1));
            double mid = (low + high) / 2;
            values.Add(mid);
            values.Add(BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(mid) + 1));
            values.Add(BitConverter.Int64BitsToDouble(BitConverter.DoubleToInt64Bits(mid) - 1));
        }
        return values;
    }

    private static long Fingerprint(IEnumerable<ushort> bits)
    {
        long hash = 17;
        foreach (ushort b in bits) hash = unchecked(hash * 31 + b);
        return hash;
    }

    // From the net10.0 runtime System.Half over Sweep(): the same value is required of the stand-in.
    private const long SweepFingerprintDouble = -798715610973772773;
    private const long SweepFingerprintSingle = 2586014696469705723;

    [Fact]
    public void ConversionsMatchSystemHalfAndAgreeAcrossFrameworks()
    {
        var sweep = Sweep();
        var fromDouble = sweep.Select(v => Bits((Half)v)).ToArray();
        var fromSingle = sweep.Select(v => Bits((Half)(float)v)).ToArray();
        for (int i = 0; i < sweep.Count; i++)
        {
            Assert.Equal(HalfBits.FromDouble(sweep[i]), fromDouble[i]);
            Assert.Equal(HalfBits.FromSingle((float)sweep[i]), fromSingle[i]);
        }
        Assert.Equal(SweepFingerprintDouble, Fingerprint(fromDouble));
        Assert.Equal(SweepFingerprintSingle, Fingerprint(fromSingle));
    }

    [Fact]
    public void EveryBitPatternWidensExactlyAndRoundTrips()
    {
        for (int bits = 0; bits <= ushort.MaxValue; bits++)
        {
            var half = FromBits((ushort)bits);
            float widened = (float)half;
            Assert.Equal(HalfBits.ToSingle((ushort)bits), widened);
            Assert.Equal((double)widened, (double)half);
            Assert.Equal(float.IsNaN(widened), Half.IsNaN(half));
            if (!float.IsNaN(widened)) Assert.Equal((ushort)bits, Bits((Half)widened));
            else Assert.True(Half.IsNaN((Half)widened));
        }
    }

    [Fact]
    public void ConstantsAreTheBinary16Limits()
    {
        Assert.Equal(Math.Pow(2, -24), (double)Half.Epsilon);
        Assert.Equal(65504.0, (double)Half.MaxValue);
        Assert.Equal(-65504.0, (double)Half.MinValue);
        Assert.Equal((ushort)0x0001, Bits(Half.Epsilon));
        Assert.Equal((ushort)0x7BFF, Bits(Half.MaxValue));
        Assert.Equal((ushort)0xFBFF, Bits(Half.MinValue));
        Assert.Equal((ushort)0x7C00, Bits(Half.PositiveInfinity));
        Assert.Equal((ushort)0xFC00, Bits(Half.NegativeInfinity));
        Assert.Equal((ushort)0xFE00, Bits(Half.NaN));
        Assert.Equal((ushort)0xFE00, Bits((Half)float.NaN));
        Assert.True(Half.IsPositiveInfinity((Half)65520f));
        Assert.True(Half.IsNegativeInfinity((Half)(-1e6)));
        Assert.Equal(65504f, (float)(Half)65519.99f);
        Assert.Equal(0f, (float)(Half)2.98e-8f);                    // below half of the smallest subnormal
        Assert.Equal(Math.Pow(2, -24), (double)(Half)3e-8f);        // above it: rounds up to Epsilon
        Assert.True(Half.IsSubnormal(Half.Epsilon));
        Assert.True(Half.IsNormal((Half)1f));
        Assert.True(Half.IsFinite(Half.MaxValue));
        Assert.False(Half.IsFinite(Half.NaN));
        Assert.True(Half.IsNegative(Half.NegativeZero));
        Assert.Equal((ushort)0x8000, Bits(-(Half)0f));
    }

    [Fact]
    public void ArithmeticAndComparisonsRoundLikeSystemHalf()
    {
        var operands = new float[] { 0f, -0f, 1f, -1f, 0.1f, 3f, 1000f, 65504f, 6e-5f, 6e-8f, 2049f, float.NaN, float.PositiveInfinity };
        var results = new List<ushort>();
        foreach (float x in operands)
        foreach (float y in operands)
        {
            Half a = (Half)x, b = (Half)y;
            float fa = (float)a, fb = (float)b;
            Assert.Equal(HalfBits.FromSingle(fa + fb), Bits(a + b));
            Assert.Equal(HalfBits.FromSingle(fa - fb), Bits(a - b));
            Assert.Equal(HalfBits.FromSingle(fa * fb), Bits(a * b));
            Assert.Equal(HalfBits.FromSingle(fa / fb), Bits(a / b));
            Assert.Equal(HalfBits.FromSingle(fa % fb), Bits(a % b));
            Assert.Equal(fa == fb, a == b);
            Assert.Equal(fa < fb, a < b);
            Assert.Equal(fa >= fb, a >= b);
            Assert.Equal(fa.CompareTo(fb), a.CompareTo(b));
            Assert.Equal(fa.Equals(fb), a.Equals(b));
            if (a.Equals(b)) Assert.Equal(a.GetHashCode(), b.GetHashCode());
            results.Add(Bits(a + b));
            results.Add(Bits(a * b));
        }
        Assert.Equal((ushort)0x3C00, Bits((Half)1f + (Half)0.0004f));     // 1 + 0.0004 rounds back to 1
        Assert.True(Half.IsPositiveInfinity(Half.MaxValue + (Half)32f));   // 65536 overflows
        Assert.Equal("65500", Half.MaxValue.ToString(System.Globalization.CultureInfo.InvariantCulture));
        Assert.Equal("0.1", ((Half)0.1f).ToString(System.Globalization.CultureInfo.InvariantCulture));
        Assert.Equal("6E-08", Half.Epsilon.ToString(System.Globalization.CultureInfo.InvariantCulture));
        Assert.Equal("6e-08", Half.Epsilon.ToString("g", System.Globalization.CultureInfo.InvariantCulture));
        Assert.Equal("1.526E-05", ((Half)0.0000152587890625f).ToString("G", System.Globalization.CultureInfo.InvariantCulture));
        Assert.Equal("1.526e-05", ((Half)0.0000152587890625f).ToString("g", System.Globalization.CultureInfo.InvariantCulture));
        // Raw bits round-trip exactly, including a signalling NaN payload.
        Assert.Equal((ushort)0x7C01, HalfBits.GetBits(HalfBits.FromBits(0x7C01)));
        Assert.Equal((ushort)0xFE7F, HalfBits.GetBits(HalfBits.FromBits(0xFE7F)));
    }
}
