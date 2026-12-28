using System;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Portable CPU reference implementations for Block-128 Fast Walsh-Hadamard Transform (RHT-128),
/// Gaussian Lloyd-Max 4/3/2-bit Dequant-GEMV, vector RMSNorm, paired SwiGLU, and MoE weighted accumulation.
/// </summary>
public static class DequantGemvMoeCpuReference
{
    /// <summary>Group size (128 weights per quantization group / RHT block).</summary>
    public const int GroupSize = 128;

    /// <summary>Unit-variance Gaussian Lloyd-Max 4-bit centroids (16 levels).</summary>
    public static readonly float[] LloydMax4Centroids =
    {
        -2.7326126f, -2.0690000f, -1.6180000f, -1.2562500f,
        -0.9424000f, -0.6568000f, -0.3881000f, -0.1284000f,
         0.1284000f,  0.3881000f,  0.6568000f,  0.9424000f,
         1.2562500f,  1.6180000f,  2.0690000f,  2.7326126f
    };

    /// <summary>Unit-variance Gaussian Lloyd-Max 3-bit centroids (8 levels).</summary>
    public static readonly float[] LloydMax3Centroids =
    {
        -2.1519063f, -1.3439000f, -0.7560000f, -0.2450893f,
         0.2450893f,  0.7560000f,  1.3439000f,  2.1519063f
    };

    /// <summary>Unit-variance Gaussian Lloyd-Max 2-bit centroids (4 levels).</summary>
    public static readonly float[] LloydMax2Centroids =
    {
        -1.5104000f, -0.4528000f, 0.4528000f, 1.5104000f
    };

    /// <summary>Generates a deterministic +/-1 sign vector of length 128 for Block-RHT-128.</summary>
    public static float[] BuildRht128Signs(int seed = 0x51345233)
    {
        var rng = new Random(seed);
        var signs = new float[GroupSize];
        for (int i = 0; i < GroupSize; i++)
        {
            signs[i] = rng.Next(2) == 0 ? 1.0f : -1.0f;
        }
        return signs;
    }

    /// <summary>Applies normalized Block-128 randomized Walsh-Hadamard transform (optionally pre-multiplying by invDiagH).</summary>
    public static void BlockRht128Fp32(
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> signs,
        ReadOnlySpan<float> invDiagH,
        bool applyDiagH,
        Span<float> xRot)
    {
        int cols = x.Length;
        if (cols % GroupSize != 0)
            throw new ArgumentException($"cols ({cols}) must be a multiple of {GroupSize}.", nameof(x));
        if (signs.Length < GroupSize)
            throw new ArgumentException($"signs must have at least {GroupSize} elements.", nameof(signs));
        if (xRot.Length < cols)
            throw new ArgumentException("xRot is smaller than x.", nameof(xRot));
        if (applyDiagH && invDiagH.Length < cols)
            throw new ArgumentException("invDiagH is smaller than x.", nameof(invDiagH));

        const float invSqrt128 = 0.0883883476f;
        var buf = new float[GroupSize];
        int numBlocks = cols / GroupSize;

        for (int b = 0; b < numBlocks; b++)
        {
            int off = b * GroupSize;
            for (int t = 0; t < GroupSize; t++)
            {
                float v = x[off + t] * signs[t];
                if (applyDiagH) v *= invDiagH[off + t];
                buf[t] = v;
            }

            for (int len = 1; len < GroupSize; len <<= 1)
            {
                int jump = len << 1;
                for (int i = 0; i < GroupSize; i += jump)
                {
                    for (int j = i; j < i + len; j++)
                    {
                        float u = buf[j];
                        float v = buf[j + len];
                        buf[j] = u + v;
                        buf[j + len] = u - v;
                    }
                }
            }

            for (int t = 0; t < GroupSize; t++)
            {
                xRot[off + t] = buf[t] * invSqrt128;
            }
        }
    }

    /// <summary>
    /// Computes fused Gaussian Lloyd-Max INT4/INT3/INT2 Dequant-GEMV <c>y = W_quant * xRot</c> on CPU.
    /// </summary>
    public static void DequantGemvLloydMaxRht128(
        int bits,
        ReadOnlySpan<byte> codes,
        ReadOnlySpan<ushort> scalesFp16Bits,
        ReadOnlySpan<float> xRot,
        Span<float> y,
        int rows,
        int cols)
    {
        if (bits != 4 && bits != 3 && bits != 2)
            throw new ArgumentOutOfRangeException(nameof(bits), bits, "Supported bit widths are 4, 3, and 2.");
        if (rows < 0)
            throw new ArgumentOutOfRangeException(nameof(rows), "rows must be non-negative.");
        if (cols < 0)
            throw new ArgumentOutOfRangeException(nameof(cols), "cols must be non-negative.");
        if (rows == 0)
            return;
        if (cols == 0)
            throw new ArgumentOutOfRangeException(nameof(cols), "cols must be positive when rows > 0.");
        if (cols % GroupSize != 0)
            throw new ArgumentException($"cols ({cols}) must be a multiple of {GroupSize}.", nameof(cols));

        int groupsPerRow = cols / GroupSize;
        int codeBytesPerGroup = bits * 16;
        long totalGroups = (long)rows * groupsPerRow;
        long requiredCodes = totalGroups * codeBytesPerGroup;
        if (codes.Length < requiredCodes)
            throw new ArgumentException($"codes span too small: {codes.Length} < {requiredCodes}.", nameof(codes));
        if (scalesFp16Bits.Length < totalGroups)
            throw new ArgumentException($"scalesFp16Bits span too small: {scalesFp16Bits.Length} < {totalGroups}.", nameof(scalesFp16Bits));
        if (xRot.Length < cols)
            throw new ArgumentException($"xRot span too small: {xRot.Length} < {cols}.", nameof(xRot));
        if (y.Length < rows)
            throw new ArgumentException($"y span too small: {y.Length} < {rows}.", nameof(y));

        for (int r = 0; r < rows; r++)
        {
            float acc = 0f;
            int rowBaseGroup = r * groupsPerRow;
            for (int g = 0; g < groupsPerRow; g++)
            {
                int groupIdx = rowBaseGroup + g;
                float scale = HalfBitsToSingle(scalesFp16Bits[groupIdx]);
                int codeOff = groupIdx * codeBytesPerGroup;
                int xOff = g * GroupSize;
                float groupDot = 0f;

                if (bits == 4)
                {
                    for (int b = 0; b < 64; b++)
                    {
                        byte packed = codes[codeOff + b];
                        groupDot += LloydMax4Centroids[packed & 0xF] * xRot[xOff + (b << 1)];
                        groupDot += LloydMax4Centroids[(packed >> 4) & 0xF] * xRot[xOff + (b << 1) + 1];
                    }
                }
                else if (bits == 3)
                {
                    for (int chunk = 0; chunk < 16; chunk++)
                    {
                        int cOff = codeOff + chunk * 3;
                        int packed24 = codes[cOff] | (codes[cOff + 1] << 8) | (codes[cOff + 2] << 16);
                        int wBase = xOff + chunk * 8;
                        for (int k = 0; k < 8; k++)
                        {
                            int idx = (packed24 >> (k * 3)) & 7;
                            groupDot += LloydMax3Centroids[idx] * xRot[wBase + k];
                        }
                    }
                }
                else
                {
                    for (int b = 0; b < 32; b++)
                    {
                        byte packed = codes[codeOff + b];
                        int wBase = xOff + (b << 2);
                        groupDot += LloydMax2Centroids[packed & 3] * xRot[wBase];
                        groupDot += LloydMax2Centroids[(packed >> 2) & 3] * xRot[wBase + 1];
                        groupDot += LloydMax2Centroids[(packed >> 4) & 3] * xRot[wBase + 2];
                        groupDot += LloydMax2Centroids[(packed >> 6) & 3] * xRot[wBase + 3];
                    }
                }

                acc += groupDot * scale;
            }
            y[r] = acc;
        }
    }

    /// <summary>Computes single-vector RMSNorm <c>y[i] = x[i] * weight[i] / sqrt(mean(x^2) + eps)</c>.</summary>
    public static void RmsNormVectorFp32(
        ReadOnlySpan<float> x,
        ReadOnlySpan<float> weight,
        Span<float> y,
        float epsilon = 1e-6f)
    {
        int dim = x.Length;
        if (float.IsNaN(epsilon) || float.IsInfinity(epsilon) || epsilon < 0f)
            throw new ArgumentOutOfRangeException(nameof(epsilon), "epsilon must be non-negative and finite.");
        if (weight.Length < dim)
            throw new ArgumentException($"weight span too small: {weight.Length} < {dim}.", nameof(weight));
        if (y.Length < dim)
            throw new ArgumentException($"y span too small: {y.Length} < {dim}.", nameof(y));
        if (dim == 0) return;

        double sumSq = 0.0;
        for (int i = 0; i < dim; i++)
        {
            double v = x[i];
            sumSq += v * v;
        }
        double denom = sumSq / dim + epsilon;
        double invRms = denom > 0.0 ? 1.0 / Math.Sqrt(denom) : 0.0;
        for (int i = 0; i < dim; i++)
        {
            y[i] = (float)(x[i] * invRms * weight[i]);
        }
    }

    /// <summary>Computes fused <c>output[i] = SiLU(gate[i]) * up[i]</c>.</summary>
    public static void SwiGluPairFp32(ReadOnlySpan<float> gate, ReadOnlySpan<float> up, Span<float> output)
    {
        int n = gate.Length;
        if (up.Length < n)
            throw new ArgumentException($"up span too small: {up.Length} < {n}.", nameof(up));
        if (output.Length < n)
            throw new ArgumentException($"output span too small: {output.Length} < {n}.", nameof(output));
        for (int i = 0; i < n; i++)
        {
            float g = gate[i];
            float sig;
            if (g >= 0f)
            {
                sig = 1.0f / (1.0f + (float)Math.Exp(-g));
            }
            else
            {
                float e = (float)Math.Exp(g);
                sig = e / (1.0f + e);
            }
            output[i] = g * sig * up[i];
        }
    }

    /// <summary>Computes in-place weighted accumulation <c>dst[i] += weight * expertOut[i]</c>.</summary>
    public static void MoeWeightedAccumFp32(Span<float> dst, ReadOnlySpan<float> expertOut, float weight)
    {
        int n = dst.Length;
        if (expertOut.Length < n)
            throw new ArgumentException($"expertOut span too small: {expertOut.Length} < {n}.", nameof(expertOut));
        for (int i = 0; i < n; i++)
        {
            dst[i] += weight * expertOut[i];
        }
    }

    /// <summary>Converts an IEEE-754 binary16 bit pattern to FP32 across all target frameworks.</summary>
    public static float HalfBitsToSingle(ushort h)
    {
        uint sign = (h & 0x8000u) << 16;
        uint exp = (uint)((h >> 10) & 0x1F);
        uint mant = h & 0x03FFu;
        uint bits;

        if (exp == 0)
        {
            if (mant == 0)
            {
                bits = sign;
            }
            else
            {
                exp = 127 - 14;
                while ((mant & 0x0400u) == 0)
                {
                    mant <<= 1;
                    exp--;
                }
                mant &= 0x03FFu;
                bits = sign | (exp << 23) | (mant << 13);
            }
        }
        else if (exp == 31)
        {
            bits = sign | 0x7F800000u | (mant << 13);
        }
        else
        {
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }

        return BitConverter.ToSingle(BitConverter.GetBytes(bits), 0);
    }

    /// <summary>Converts an FP32 value to an IEEE-754 binary16 bit pattern (round-to-nearest-even).</summary>
    public static ushort SingleToHalfBits(float value)
    {
        uint bits = BitConverter.ToUInt32(BitConverter.GetBytes(value), 0);
        uint sign = (bits >> 16) & 0x8000u;
        int rawExp = (int)((bits >> 23) & 0xFFu);
        uint mant = bits & 0x007FFFFFu;

        if (rawExp == 255)
        {
            if (mant == 0) return (ushort)(sign | 0x7C00u); // +/-Inf
            uint qnanPayload = (mant >> 13) | 0x0200u;
            return (ushort)(sign | 0x7C00u | qnanPayload);
        }

        int exp = rawExp - 127 + 15;
        if (exp <= 0)
        {
            if (exp < -10) return (ushort)sign;
            mant |= 0x00800000u;
            int shift = 14 - exp;
            uint halfMant = mant >> shift;
            uint remainder = mant & ((1u << shift) - 1u);
            uint halfPoint = 1u << (shift - 1);
            if (remainder > halfPoint || (remainder == halfPoint && (halfMant & 1u) != 0u))
            {
                halfMant++;
            }
            return (ushort)(sign | halfMant);
        }

        if (exp >= 31)
        {
            return (ushort)(sign | 0x7C00u); // finite overflow -> +/-Inf
        }

        uint roundedMant = mant >> 13;
        uint rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (roundedMant & 1u) != 0u))
        {
            roundedMant++;
            if ((roundedMant & 0x0400u) != 0u)
            {
                roundedMant = 0;
                exp++;
                if (exp >= 31)
                {
                    return (ushort)(sign | 0x7C00u);
                }
            }
        }

        return (ushort)(sign | ((uint)exp << 10) | roundedMant);
    }
}
