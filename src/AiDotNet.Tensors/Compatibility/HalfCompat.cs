using System;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.NumericOperations;

#if !NET5_0_OR_GREATER
namespace System
{
    /// <summary>
    /// IEEE 754 binary16 (FP16) for .NET Framework and .NET Standard, where the runtime has no <c>System.Half</c>.
    /// It stores the 16 bits and behaves like .NET's <c>System.Half</c> bit for bit: conversions round once to nearest
    /// even (subnormals included) and overflow to infinity, NaN and ±infinity are kept, and arithmetic is computed in
    /// float and rounded back to 16 bits.
    /// </summary>
    public readonly struct Half : IComparable, IFormattable, IComparable<Half>, IEquatable<Half>
    {
        private readonly ushort _bits;

        private Half(ushort bits, bool raw)
        {
            _bits = bits;
        }

        private Half(double value)
        {
            _bits = HalfBits.FromDouble(value);
        }

        /// <summary>The raw binary16 bits.</summary>
        internal ushort RawValue => _bits;

        internal static Half FromRawBits(ushort bits) => new Half(bits, raw: true);

        private float Value => HalfBits.ToSingle(_bits);

        /// <summary>-65504, the most negative finite value.</summary>
        public static Half MinValue => new Half(HalfBits.MinValueBits, raw: true);
        /// <summary>65504, the largest finite value.</summary>
        public static Half MaxValue => new Half(HalfBits.MaxValueBits, raw: true);
        /// <summary>2^-24 (about 5.96e-8), the smallest positive value.</summary>
        public static Half Epsilon => new Half(HalfBits.EpsilonBits, raw: true);
        public static Half NaN => new Half(HalfBits.NaNBits, raw: true);
        public static Half NegativeInfinity => new Half(HalfBits.NegativeInfinityBits, raw: true);
        public static Half PositiveInfinity => new Half(HalfBits.PositiveInfinityBits, raw: true);
        public static Half NegativeZero => new Half(HalfBits.NegativeZeroBits, raw: true);

        public static implicit operator Half(float value) => new Half(HalfBits.FromSingle(value), raw: true);
        public static explicit operator float(Half value) => value.Value;
        public static explicit operator Half(double value) => new Half(value);
        public static explicit operator double(Half value) => value.Value;

        public static explicit operator Half(int value) => new Half((double)value);
        public static explicit operator Half(long value) => new Half((double)value);
        public static explicit operator Half(byte value) => new Half((double)value);
        public static explicit operator Half(short value) => new Half((double)value);
        public static explicit operator Half(uint value) => new Half((double)value);
        public static explicit operator Half(ulong value) => new Half((double)value);
        public static explicit operator Half(ushort value) => new Half((double)value);
        public static explicit operator Half(sbyte value) => new Half((double)value);
        public static explicit operator Half(decimal value) => new Half((double)value);

        public static bool IsNaN(Half value) => HalfBits.IsNaN(value._bits);
        public static bool IsInfinity(Half value) => HalfBits.IsInfinity(value._bits);
        public static bool IsPositiveInfinity(Half value) => value._bits == HalfBits.PositiveInfinityBits;
        public static bool IsNegativeInfinity(Half value) => value._bits == HalfBits.NegativeInfinityBits;
        public static bool IsFinite(Half value) => (value._bits & HalfBits.MagnitudeMask) < HalfBits.PositiveInfinityBits;
        public static bool IsNegative(Half value) => (value._bits & HalfBits.SignBit) != 0;
        public static bool IsNormal(Half value)
        {
            int exponent = (value._bits >> HalfBits.MantissaBits) & HalfBits.ExponentMask;
            return exponent != 0 && exponent != HalfBits.ExponentMask;
        }
        public static bool IsSubnormal(Half value) =>
            ((value._bits >> HalfBits.MantissaBits) & HalfBits.ExponentMask) == 0 && (value._bits & HalfBits.MantissaMask) != 0;

        public int CompareTo(object obj)
        {
            if (obj is Half other)
                return CompareTo(other);
            if (obj is null) return 1;
            throw new ArgumentException("Object must be of type Half");
        }

        public int CompareTo(Half other) => Value.CompareTo(other.Value);
        public bool Equals(Half other) => _bits == other._bits || (HalfBits.IsZero(_bits) && HalfBits.IsZero(other._bits))
            || (IsNaN(this) && IsNaN(other));
        public override bool Equals(object obj) => obj is Half other && Equals(other);
        public override int GetHashCode()
        {
            if (IsNaN(this) || HalfBits.IsZero(_bits)) return _bits & HalfBits.PositiveInfinityBits;
            return _bits;
        }

        /// <summary>The shortest decimal that converts back to this value, like <c>System.Half</c>.</summary>
        public override string ToString() => Format(null, null);
        public string ToString(string format) => Format(format, null);
        public string ToString(IFormatProvider provider) => Format(null, provider);
        public string ToString(string format, IFormatProvider provider) => Format(format, provider);

        private string Format(string? format, IFormatProvider? provider)
        {
            float value = Value;
            if (!string.IsNullOrEmpty(format) && format != "G" && format != "g" && format != "R" && format != "r")
                return value.ToString(format, provider);
            if (IsNaN(this) || IsInfinity(this) || HalfBits.IsZero(_bits)) return value.ToString(provider);
            // "g" and "r" keep a lowercase exponent, as System.Half does; the default and "G"/"R" use uppercase.
            string general = format is "g" or "r" ? "g" : "G";
            for (int digits = 1; digits < 9; digits++)
            {
                string text = value.ToString("G" + digits.ToString(Globalization.CultureInfo.InvariantCulture), provider);
                float shortest = float.Parse(text, Globalization.NumberStyles.Float, provider);
                if (HalfBits.FromSingle(shortest) == _bits) return shortest.ToString(general, provider);
            }
            return value.ToString(general == "g" ? "r" : "R", provider);
        }

        public static bool operator ==(Half left, Half right) => left.Value == right.Value;
        public static bool operator !=(Half left, Half right) => left.Value != right.Value;
        public static bool operator <(Half left, Half right) => left.Value < right.Value;
        public static bool operator >(Half left, Half right) => left.Value > right.Value;
        public static bool operator <=(Half left, Half right) => left.Value <= right.Value;
        public static bool operator >=(Half left, Half right) => left.Value >= right.Value;
        public static Half operator -(Half value) => new Half((ushort)(value._bits ^ HalfBits.SignBit), raw: true);
        public static Half operator +(Half value) => value;
        public static Half operator +(Half left, Half right) => (Half)(left.Value + right.Value);
        public static Half operator -(Half left, Half right) => (Half)(left.Value - right.Value);
        public static Half operator *(Half left, Half right) => (Half)(left.Value * right.Value);
        public static Half operator /(Half left, Half right) => (Half)(left.Value / right.Value);
        public static Half operator %(Half left, Half right) => (Half)(left.Value % right.Value);
    }
}
#endif

namespace System
{
    public static class MathExtensions
    {
#if !NET5_0_OR_GREATER
        public static T Clamp<T>(T value, T min, T max) where T : IComparable<T>
        {
            if (value.CompareTo(min) < 0) return min;
            if (value.CompareTo(max) > 0) return max;
            return value;
        }

        public static int Clamp(int value, int min, int max)
        {
            return MathHelper.Clamp(value, min, max);
        }

        public static long Clamp(long value, long min, long max)
        {
            return MathHelper.Clamp(value, min, max);
        }
#else
        // For NET5+, delegate int/long to Math.Clamp; generic T uses custom implementation
        public static T Clamp<T>(T value, T min, T max) where T : IComparable<T>
        {
            if (value.CompareTo(min) < 0) return min;
            if (value.CompareTo(max) > 0) return max;
            return value;
        }

        public static int Clamp(int value, int min, int max)
        {
            return MathHelper.Clamp(value, min, max);
        }

        public static long Clamp(long value, long min, long max)
        {
            return MathHelper.Clamp(value, min, max);
        }
#endif
    }
}
