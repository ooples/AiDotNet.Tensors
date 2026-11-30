// Copyright (c) CrowdTrainer LLC. All rights reserved.
// The CPU reference contract of the HIP matrix-core GEMMs (#1747 step C).
using System;
using AiDotNet.Tensors.NumericOperations;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

/// <summary>An FP8 E4M3 encoding.</summary>
internal enum Fp8E4M3Format
{
    /// <summary>OCP E4M3FN: bias 7, NaN S.1111.111, max 448, signed zero. gfx950's FP8 MFMA reads this.</summary>
    Fn,

    /// <summary>E4M3FNUZ: bias 8, NaN only 0x80, max 240, no negative zero. gfx940/941/942's FP8 MFMA reads this.</summary>
    Fnuz,
}

/// <summary>
/// The numeric contract the HIP matrix-core GEMMs are held to, and its CPU reference.
/// </summary>
/// <remarks>
/// <list type="bullet">
/// <item><b>Rounding of inputs</b> (host side): FP32 to BF16, FP16, FP8 and MX elements round to nearest, ties to even;
/// FP8 and MX elements saturate to the largest finite value (no infinities are produced); NaN stays NaN.
/// Subnormal inputs are kept and decoded exactly, except where <see cref="FlushesDenormals"/>: gfx90a's (MI200) FP16
/// and BF16 MFMA instructions flush denormal inputs and outputs to zero (documented for MI200 by AMD and by the
/// PyTorch ROCm numerical-accuracy notes; rocBLAS's "fp16 alt impl" flag exists to work around it), so there the
/// reference flushes subnormal FP16 / BF16 inputs and the bound allows FP32 results below 2^-126 to be zero. The engine's exact routing
/// (<see cref="TryEncodeExact"/>) never sends a subnormal to a flushing GEMM.</item>
/// <item><b>Scale layout</b>: FP8 GEMM, one FP32 scale per operand (tensor-wise), folded into alpha. MX GEMM, one E8M0
/// scale (2^(s - 127); 255 is NaN) per 32 consecutive K elements of each row of A [M x K] and of Bt [N x K]: scaleA
/// [M x K/32], scaleB [N x K/32], row-major (<see cref="ScalingRecipe.BlockWise1x32"/>, <see cref="ScaleSwizzle.None"/>).
/// MX scales come from the block's largest magnitude: <c>floor(log2(amax)) - emax(element)</c> (OCP MX v1.0).</item>
/// <item><b>Accumulate dtype</b>: FP32. Products of 16-bit and narrower inputs are exact in FP32; the order of the K
/// sum is the hardware's and is not specified, so results are held to a bound, not to bits.</item>
/// <item><b>Tolerance</b>: <c>|C - ref| &lt;= (K + 2) * 2^-24 * (|alpha| * sum_k |a_k b_k| + |beta * C0|)</c> where ref
/// is the double-precision product of the decoded inputs (the standard gamma_n bound for a length-K FP32 dot product
/// plus the epilogue). Split-K results are bit-reproducible run to run (fixed reduction order).</item>
/// </list>
/// The lane-level emulation (scripts/ci/hip-emu) checks the kernels against this same bound.
/// </remarks>
internal static class HipMatrixCoreNumerics
{
    /// <summary>The FP8 encoding the target's FP8 MFMA reads; null when the target has no FP8 MFMA.</summary>
    internal static Fp8E4M3Format? NativeFp8Format(string architectureTarget) => architectureTarget switch
    {
        "gfx940" or "gfx941" or "gfx942" => Fp8E4M3Format.Fnuz,
        "gfx950" => Fp8E4M3Format.Fn,
        _ => null,
    };

    /// <summary>
    /// Whether the target's matrix GEMM for <paramref name="input"/> flushes denormal inputs (and FP32 outputs) to zero:
    /// gfx90a's FP16 / BF16 MFMA. The WMMA (RDNA3/4), the CDNA3/4 MFMAs and gfx908's are taken to keep them.
    /// </summary>
    internal static bool FlushesDenormals(string architectureTarget, MatrixCoreGemmInput input) =>
        architectureTarget == "gfx90a" && input is MatrixCoreGemmInput.Float16 or MatrixCoreGemmInput.BFloat16;

    /// <summary>The smallest normal magnitude of <paramref name="input"/>'s element type.</summary>
    internal static double MinNormal(MatrixCoreGemmInput input) => input switch
    {
        MatrixCoreGemmInput.Float16 => Math.Pow(2, -14),
        MatrixCoreGemmInput.BFloat16 or MatrixCoreGemmInput.Float32 => Math.Pow(2, -126),
        _ => Math.Pow(2, -7),
    };

    // ---- exact encoding (engine routing) ---------------------------------------------------------------------

    /// <summary>
    /// The code of <paramref name="value"/> in a sign / <paramref name="exponentBits"/> / <paramref name="mantissaBits"/>
    /// minifloat with <paramref name="bias"/> whose largest finite magnitude is <paramref name="maxFinite"/>, when the
    /// value is exactly representable (zero of either sign encodes as +0); false otherwise, NaN and infinity included.
    /// O(1): the engine checks every operand element before routing a GEMM to a narrow matrix-core input.
    /// </summary>
    internal static bool TryEncodeExact(float value, int exponentBits, int mantissaBits, int bias, double maxFinite,
        bool allowSubnormal, out uint code)
    {
        code = 0;
        if (value == 0f) return true;
        double mag = Math.Abs((double)value);
        if (double.IsNaN(mag) || mag > maxFinite) return false;   // infinity too
        int e = FloorLog2(mag);
        int minExp = 1 - bias;
        if (e < minExp && !allowSubnormal) return false;
        double quantum = Math.Pow(2, Math.Max(e, minExp) - mantissaBits);
        double units = mag / quantum;                               // exact: a power-of-two scaling of a double
        if (units != Math.Floor(units)) return false;
        uint biased = e < minExp ? 0u : (uint)(e + bias);
        uint mantissa = e < minExp ? (uint)units : (uint)units - (1u << mantissaBits);
        code = (value < 0 ? 1u << (exponentBits + mantissaBits) : 0u) | (biased << mantissaBits) | mantissa;
        return true;
    }

    private static int FloorLog2(double positive)
    {
        long bits = BitConverter.DoubleToInt64Bits(positive);
        int exp = (int)((bits >> 52) & 0x7FF);
        if (exp != 0) return exp - 1023;
        // A double subnormal: below 2^-1022, far outside every format here; any value that small is not exact.
        return -1075;
    }

    /// <summary>Exact encoding in a matrix-core GEMM input type (the FP8 one in <paramref name="fp8"/>).</summary>
    internal static bool TryEncodeExact(float value, MatrixCoreGemmInput input, Fp8E4M3Format fp8, bool allowSubnormal,
        out uint code) => input switch
    {
        MatrixCoreGemmInput.Float16 => TryEncodeExact(value, 5, 10, 15, 65504, allowSubnormal, out code),
        MatrixCoreGemmInput.BFloat16 => TryEncodeExact(value, 8, 7, 127, 3.3895313892515355e38, allowSubnormal, out code),
        MatrixCoreGemmInput.Float8E4M3 => fp8 == Fp8E4M3Format.Fnuz
            ? TryEncodeExact(value, 4, 3, 8, 240, allowSubnormal, out code)
            : TryEncodeExact(value, 4, 3, 7, 448, allowSubnormal, out code),
        _ => throw new ArgumentOutOfRangeException(nameof(input)),
    };

    /// <summary>Exact encoding as an MX element.</summary>
    internal static bool TryEncodeExact(float value, MxElementFormat format, out uint code) => format switch
    {
        MxElementFormat.E4M3 => TryEncodeExact(value, 4, 3, 7, 448, true, out code),
        MxElementFormat.E5M2 => TryEncodeExact(value, 5, 2, 15, 57344, true, out code),
        MxElementFormat.E2M3 => TryEncodeExact(value, 2, 3, 1, 7.5, true, out code),
        MxElementFormat.E3M2 => TryEncodeExact(value, 3, 2, 3, 28, true, out code),
        MxElementFormat.E2M1 => TryEncodeExact(value, 2, 1, 1, 6, true, out code),
        _ => throw new ArgumentOutOfRangeException(nameof(format)),
    };

    /// <summary>The E8M0 code of a power-of-two scale 2^-127 .. 2^127; false for anything else.</summary>
    internal static bool TryEncodeE8M0(float scale, out byte code)
    {
        code = 0;
        if (!(scale > 0f) || float.IsInfinity(scale)) return false;
        int e = FloorLog2(scale);
        if (e < -127 || e > 127 || Math.Pow(2, e) != scale) return false;
        code = (byte)(e + 127);
        return true;
    }

    /// <summary>
    /// Packs element codes of <paramref name="rows"/> x <paramref name="k"/> (row-major) into the little-endian bit
    /// stream <see cref="HipMfmaMxKernel"/> reads (element (r, j) at bit (r * k + j) * bits), as <see cref="PackMx"/>.
    /// </summary>
    internal static uint[] PackMxCodes(uint[] codes, int rows, int k, MxElementFormat format)
    {
        int bits = MxBits(format);
        var words = new uint[((long)rows * k * bits + 31) / 32];
        for (long i = 0; i < (long)rows * k; i++)
        {
            uint e = codes[i] & ((1u << bits) - 1u);
            long bit = i * bits;
            words[bit >> 5] |= e << (int)(bit & 31);
            if ((bit & 31) + bits > 32) words[(bit >> 5) + 1] |= e >> (int)(32 - (bit & 31));
        }

        return words;
    }

    // ---- generic minifloats ----------------------------------------------------------------------------------

    private static double Minifloat(uint v, int eb, int mb, int bias)
    {
        uint mag = v & ((1u << (eb + mb)) - 1u);
        bool neg = ((v >> (eb + mb)) & 1u) != 0;
        int e = (int)(mag >> mb), m = (int)(mag & ((1u << mb) - 1u));
        double x = e == 0 ? m * Math.Pow(2, 1 - bias - mb) : ((1 << mb) + m) * Math.Pow(2, e - bias - mb);
        return neg ? -x : x;
    }

    /// <summary>Decodes an FP8 E4M3 code.</summary>
    internal static double DecodeFp8(byte code, Fp8E4M3Format format) => format == Fp8E4M3Format.Fnuz
        ? (code == 0x80 ? double.NaN : Minifloat(code, 4, 3, 8))
        : ((code & 0x7F) == 0x7F ? double.NaN : Minifloat(code, 4, 3, 7));

    /// <summary>Encodes to FP8 E4M3: round to nearest even, saturating; NaN to the format's NaN.</summary>
    internal static byte EncodeFp8(float value, Fp8E4M3Format format)
    {
        if (float.IsNaN(value)) return format == Fp8E4M3Format.Fnuz ? (byte)0x80 : (byte)0x7F;
        byte best = Nearest(value, 0x7F, code => DecodeFp8(code, format), excludeNaN: true);
        if (format == Fp8E4M3Format.Fnuz && best == 0x80) best = 0;   // FNUZ has no negative zero
        return best;
    }

    /// <summary>Decodes an MX element code (its low <see cref="MxBits"/> bits).</summary>
    internal static double DecodeMx(uint code, MxElementFormat format) => format switch
    {
        MxElementFormat.E4M3 => DecodeFp8((byte)code, Fp8E4M3Format.Fn),
        MxElementFormat.E5M2 => ((code >> 2) & 31u) == 31u
            ? ((code & 3u) != 0 ? double.NaN : ((code & 0x80u) != 0 ? double.NegativeInfinity : double.PositiveInfinity))
            : Minifloat(code, 5, 2, 15),
        MxElementFormat.E2M3 => Minifloat(code, 2, 3, 1),
        MxElementFormat.E3M2 => Minifloat(code, 3, 2, 3),
        MxElementFormat.E2M1 => Minifloat(code, 2, 1, 1),
        _ => throw new ArgumentOutOfRangeException(nameof(format)),
    };

    /// <summary>Bits per element.</summary>
    internal static int MxBits(MxElementFormat format) => format switch
    {
        MxElementFormat.E4M3 or MxElementFormat.E5M2 => 8,
        MxElementFormat.E2M3 or MxElementFormat.E3M2 => 6,
        MxElementFormat.E2M1 => 4,
        _ => throw new ArgumentOutOfRangeException(nameof(format)),
    };

    /// <summary>Exponent of the largest normal power of two (emax): 8, 15, 2, 4, 2.</summary>
    internal static int MxEmax(MxElementFormat format) => format switch
    {
        MxElementFormat.E4M3 => 8,
        MxElementFormat.E5M2 => 15,
        MxElementFormat.E2M3 => 2,
        MxElementFormat.E3M2 => 4,
        MxElementFormat.E2M1 => 2,
        _ => throw new ArgumentOutOfRangeException(nameof(format)),
    };

    /// <summary>Encodes an MX element: round to nearest even, saturating to the largest finite magnitude.</summary>
    internal static uint EncodeMx(double value, MxElementFormat format)
    {
        int bits = MxBits(format);
        uint sign = 1u << (bits - 1);
        if (double.IsNaN(value))
        {
            return format switch
            {
                MxElementFormat.E4M3 => 0x7Fu,
                MxElementFormat.E5M2 => 0x7Fu,
                _ => throw new ArgumentException("MX FP6 / FP4 have no NaN.", nameof(value)),
            };
        }

        return Nearest(value, (int)(sign - 1u), code => DecodeMx(code, format), excludeNaN: true, signBit: sign);
    }

    /// <summary>The value of an E8M0 scale code: 2^(code - 127), NaN for 255.</summary>
    internal static double DecodeE8M0(byte code) => code == 255 ? double.NaN : Math.Pow(2, code - 127);

    // Nearest code by magnitude (codes 0..maxMagnitudeCode are the non-negative values in increasing order), ties to
    // the even code (even mantissa); beyond the largest finite value, that value (saturation).
    private static byte Nearest(double value, int maxMagnitudeCode, Func<byte, double> decode, bool excludeNaN,
        uint signBit = 0x80u)
    {
        double mag = Math.Abs(value);
        int bestCode = 0, maxCode = 0;
        double bestErr = double.PositiveInfinity, maxFinite = 0;
        for (int c = 0; c <= maxMagnitudeCode; c++)
        {
            double d = decode((byte)c);
            if (excludeNaN && (double.IsNaN(d) || double.IsInfinity(d))) continue;
            if (d > maxFinite) { maxFinite = d; maxCode = c; }
            double err = Math.Abs(d - mag);
            if (err < bestErr || (err == bestErr && (c & 1) == 0))
            {
                bestErr = err;
                bestCode = c;
            }
        }

        if (mag >= maxFinite) bestCode = maxCode;   // saturate (infinity included)

        bool negative = value < 0 || (value == 0 && BitConverter.DoubleToInt64Bits(value) < 0);
        return (byte)(negative && bestCode != 0 ? bestCode | (int)signBit : negative && bestCode == 0 ? (int)signBit : bestCode);
    }

    /// <summary>FP32 to BF16 bits, round to nearest even (NaN stays a quiet NaN).</summary>
    internal static ushort EncodeBf16(float value)
    {
        uint bits = FloatBits.SingleToUInt32Bits(value);
        if (float.IsNaN(value)) return (ushort)((bits >> 16) | 0x40);
        uint rounded = bits + 0x7FFFu + ((bits >> 16) & 1u);
        return (ushort)(rounded >> 16);
    }

    internal static float DecodeBf16(ushort bits) => FloatBits.UInt32BitsToSingle((uint)bits << 16);

    // ---- MX packing ------------------------------------------------------------------------------------------

    /// <summary>
    /// Quantizes <paramref name="rows"/> x <paramref name="k"/> values (row-major) to MX: per 32-element block the
    /// E8M0 scale <c>clamp(floor(log2(amax)) - emax + 127, 0, 254)</c> (127 for an all-zero block) and the elements
    /// <c>Encode(v / 2^(scale - 127))</c>, packed as <see cref="HipMfmaMxKernel"/> reads them.
    /// </summary>
    internal static (uint[] Words, byte[] Scales) PackMx(ReadOnlySpan<float> values, int rows, int k, MxElementFormat format)
    {
        if (rows < 0 || k <= 0 || k % 32 != 0) throw new ArgumentException("K must be a positive multiple of 32.", nameof(k));
        if (values.Length != rows * k) throw new ArgumentException("values must be rows x k.", nameof(values));
        int bits = MxBits(format), kBlocks = k / 32;
        var words = new uint[(long)rows * kBlocks * bits];
        var scales = new byte[rows * kBlocks];
        for (int r = 0; r < rows; r++)
        {
            for (int blk = 0; blk < kBlocks; blk++)
            {
                double amax = 0;
                for (int j = 0; j < 32; j++) amax = Math.Max(amax, Math.Abs(values[r * k + blk * 32 + j]));
                int exp = amax > 0 && !double.IsInfinity(amax) ? (int)Math.Floor(Math.Log(amax, 2)) : 0;
                // Math.Log can land a hair under an exact power of two.
                if (amax > 0 && Math.Pow(2, exp + 1) <= amax) exp++;
                if (amax > 0 && Math.Pow(2, exp) > amax) exp--;
                int code = amax > 0 ? Math.Min(254, Math.Max(0, exp - MxEmax(format) + 127)) : 127;
                scales[r * kBlocks + blk] = (byte)code;
                double inv = Math.Pow(2, 127 - code);
                for (int j = 0; j < 32; j++)
                {
                    uint e = EncodeMx(values[r * k + blk * 32 + j] * inv, format);
                    long bit = ((long)r * kBlocks * 32 + (long)blk * 32 + j) * bits;
                    words[bit >> 5] |= e << (int)(bit & 31);
                    if ((bit & 31) + bits > 32) words[(bit >> 5) + 1] |= e >> (int)(32 - (bit & 31));
                }
            }
        }

        return (words, scales);
    }

    /// <summary>Element (r, j) of an MX matrix packed by <see cref="PackMx"/>, decoded and scaled.</summary>
    internal static double UnpackMx(uint[] words, byte[] scales, int k, MxElementFormat format, int r, int j)
    {
        int bits = MxBits(format), kBlocks = k / 32;
        long bit = ((long)r * k + j) * bits;
        uint v = words[bit >> 5] >> (int)(bit & 31);
        if ((bit & 31) + bits > 32) v |= words[(bit >> 5) + 1] << (int)(32 - (bit & 31));
        v &= (1u << bits) - 1u;
        return DecodeMx(v, format) * DecodeE8M0(scales[r * kBlocks + j / 32]);
    }

    // ---- reference and bound ---------------------------------------------------------------------------------

    /// <summary>
    /// The reference <c>alpha * A x B + beta * C0</c> in double over decoded inputs (A [M x K], B [K x N] given by
    /// accessors), and the per-element tolerance of the contract.
    /// </summary>
    internal static (double[] Reference, double[] Bound) ReferenceGemm(int m, int n, int k, Func<int, int, double> a,
        Func<int, int, double> b, float alpha, float beta, ReadOnlySpan<float> c0) =>
        ReferenceGemm(m, n, k, a, b, alpha, beta, c0, flushInput: null);

    /// <summary>
    /// <see cref="ReferenceGemm(int, int, int, Func{int, int, double}, Func{int, int, double}, float, float, ReadOnlySpan{float})"/>
    /// for a GEMM that <see cref="FlushesDenormals"/>: inputs below <paramref name="flushInput"/>'s smallest normal are
    /// taken as zero and each bound gains 2^-126 (an FP32 result that small may flush to zero).
    /// </summary>
    internal static (double[] Reference, double[] Bound) ReferenceGemm(int m, int n, int k, Func<int, int, double> a,
        Func<int, int, double> b, float alpha, float beta, ReadOnlySpan<float> c0, MatrixCoreGemmInput? flushInput)
    {
        if (flushInput is { } flushed)
        {
            double minNormal = MinNormal(flushed);
            var rawA = a;
            var rawB = b;
            a = (i, kk) => { double v = rawA(i, kk); return Math.Abs(v) < minNormal ? 0.0 : v; };
            b = (kk, j) => { double v = rawB(kk, j); return Math.Abs(v) < minNormal ? 0.0 : v; };
        }

        double outputFlush = flushInput is null ? 0 : Math.Pow(2, -126);
        var reference = new double[m * n];
        var bound = new double[m * n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double s = 0, mag = 0;
                for (int kk = 0; kk < k; kk++)
                {
                    double p = a(i, kk) * b(kk, j);
                    s += p;
                    mag += Math.Abs(p);
                }

                double c = beta == 0f ? 0 : c0[i * n + j];
                reference[i * n + j] = alpha * s + beta * c;
                bound[i * n + j] = Tolerance(k, Math.Abs(alpha) * mag + Math.Abs(beta * c)) + outputFlush;
            }
        }

        return (reference, bound);
    }

    /// <summary>MX reference: A [M x K] and Bt [N x K] packed by <see cref="PackMx"/>.</summary>
    internal static (double[] Reference, double[] Bound) ReferenceMxGemm(int m, int n, int k, MxElementFormat format,
        uint[] a, byte[] scaleA, uint[] bt, byte[] scaleB, float alpha, float beta, ReadOnlySpan<float> c0) =>
        ReferenceGemm(m, n, k, (i, kk) => UnpackMx(a, scaleA, k, format, i, kk), (kk, j) => UnpackMx(bt, scaleB, k, format, j, kk),
            alpha, beta, c0);

    /// <summary>(K + 2) * 2^-24 * magnitude: the FP32 dot-product bound the contract allows.</summary>
    internal static double Tolerance(int k, double magnitude) => (k + 2) * Math.Pow(2, -24) * magnitude;
}
