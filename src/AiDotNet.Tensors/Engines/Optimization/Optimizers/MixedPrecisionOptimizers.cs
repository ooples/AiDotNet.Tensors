using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Tensors.Engines.Optimization.Optimizers;

/// <summary>
/// Adam with BF16 first/second moments and FP32 master parameters.
///
/// Memory layout per parameter (length N):
///   * <c>p_master</c>      — FP32 master copy of parameters (4N bytes)
///   * <c>exp_avg_bf16</c>  — BF16 first moment    (2N bytes)
///   * <c>exp_avg_sq_bf16</c> — BF16 second moment (2N bytes)
/// Total: 8N bytes vs FP32-Adam's 12N bytes — a ~33% reduction in optimizer-state RAM
/// without measurable degradation on standard training runs.
///
/// The user-facing parameter buffer in the <c>ParamGroup</c> is the FP32 working tensor;
/// <c>p_master</c> is a deep-copy snapshot that keeps full precision across many step
/// updates so accumulated rounding does not pollute the parameters used at inference.
///
/// Reference: NVIDIA / DeepSpeed mixed-precision Adam, bitsandbytes <c>AdamW8bit</c>.
/// </summary>
[CudaGraphSafe(Note = "BF16 pack/unpack is bitwise; no data-dependent host control flow")]
public sealed class BF16AdamOptimizer : OptimizerBase
{
    private static readonly Dictionary<string, double> _defaults = new Dictionary<string, double>
    {
        ["lr"] = 1e-3, ["beta1"] = 0.9, ["beta2"] = 0.999, ["eps"] = 1e-8,
        ["weight_decay"] = 0.0, ["maximize"] = 0.0,
    };
    private static readonly string[] _stateNames = new[] { "step" };
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, double> Defaults => _defaults;
    /// <inheritdoc />
    protected override IReadOnlyList<string> StateNames => _stateNames;

    /// <inheritdoc />
    public override void Step()
    {
        BeginStep();
        try
        {
            for (int gi = 0; gi < ParamGroups.Count; gi++)
            {
                var g = ParamGroups[gi];
                float lr = (float)g.LearningRate;
                float b1 = (float)g.GetOption("beta1", 0.9);
                float b2 = (float)g.GetOption("beta2", 0.999);
                float eps = (float)g.GetOption("eps", 1e-8);
                float wd = (float)g.GetOption("weight_decay", 0.0);
                for (int pi = 0; pi < g.Parameters.Count; pi++)
                {
                    if (!ShouldStep(gi, pi) || StepOnDevice(gi, pi)) continue;
                    float[] p = HostParameter(gi, pi);
                    var slot = GetOrCreateState(gi, pi, p.Length);

                    // Lazy-allocate the BF16 moments + FP32 master copy on first step.
                    if (!slot.ContainsKey("exp_avg_bf16"))
                    {
                        slot["exp_avg_bf16"]    = OptimizerStateValue.FromTensor(new float[(p.Length + 1) / 2]); // u16-packed in float[]
                        slot["exp_avg_sq_bf16"] = OptimizerStateValue.FromTensor(new float[(p.Length + 1) / 2]);
                        var master = new float[p.Length];
                        Array.Copy(p, master, p.Length);
                        slot["p_master"] = OptimizerStateValue.FromTensor(master);
                    }

                    int step = (slot["step"].IntValue ?? 0) + 1;
                    slot["step"].IntValue = step;
                    var mPacked = slot["exp_avg_bf16"].Tensor!;
                    var vPacked = slot["exp_avg_sq_bf16"].Tensor!;
                    var pMaster = slot["p_master"].Tensor!;

                    float bc1 = 1f - MathF.Pow(b1, step);
                    float bc2 = 1f - MathF.Pow(b2, step);
                    float invBc1 = 1f / bc1;
                    float invBc2 = 1f / bc2;
                    float oneMinusB1 = 1f - b1;
                    float oneMinusB2 = 1f - b2;
                    float lrAdj = lr * invBc1;

                    // True sparse path: BF16 dequant/requant + Adam math at touched indices
                    // only. Untouched moments stay in their BF16 storage — no quantization
                    // round-trip for unchanged positions.
                    if (TryGetSparseGradient(gi, pi, out var sIdx, out var sVal, out var sNnz))
                    {
                        if (sNnz == 0) continue;
                        for (int k = 0; k < sNnz; k++)
                        {
                            int i = sIdx[k];
                            float gi_ = sVal[k] + wd * pMaster[i];
                            float mFp32 = UnpackBF16(mPacked, i);
                            float vFp32 = UnpackBF16(vPacked, i);
                            mFp32 = b1 * mFp32 + oneMinusB1 * gi_;
                            vFp32 = b2 * vFp32 + oneMinusB2 * gi_ * gi_;
                            PackBF16(mPacked, i, mFp32);
                            PackBF16(vPacked, i, vFp32);
                            float vHat = vFp32 * invBc2;
                            pMaster[i] -= lrAdj * mFp32 / (MathF.Sqrt(vHat) + eps);
                            p[i] = pMaster[i];
                        }
                        continue;
                    }

                    // Chunks start at even indices (ElementwiseChunk is even), so no packed cell spans two chunks.
                    var grad = DenseGradient(gi, pi, p);
                    ForEachChunk(p.Length, (start, count) =>
                    {
                        float[] ga = grad.Array;
                        int go = grad.Offset;
                        int end = start + count;
                        int i = start;
                        int pairEnd = end - 1;
                        // Process aligned pairs so each packed BF16 cell (2 lanes per float) is read and written once.
                        for (; i < pairEnd; i += 2)
                        {
                            int cell = i >> 1;
                            uint mCell = (uint)BitConverterCompat.SingleToInt32Bits(mPacked[cell]);
                            uint vCell = (uint)BitConverterCompat.SingleToInt32Bits(vPacked[cell]);

                            float m0 = BitConverterCompat.Int32BitsToSingle((int)(mCell << 16));
                            float v0 = BitConverterCompat.Int32BitsToSingle((int)(vCell << 16));
                            float g0 = ga[go + i] + wd * pMaster[i];
                            m0 = b1 * m0 + oneMinusB1 * g0;
                            v0 = b2 * v0 + oneMinusB2 * g0 * g0;
                            float pm0 = pMaster[i] - lrAdj * m0 / (MathF.Sqrt(v0 * invBc2) + eps);
                            pMaster[i] = pm0;
                            p[i] = pm0;

                            int i1 = i + 1;
                            float m1 = BitConverterCompat.Int32BitsToSingle((int)(mCell & 0xFFFF0000u));
                            float v1 = BitConverterCompat.Int32BitsToSingle((int)(vCell & 0xFFFF0000u));
                            float g1 = ga[go + i1] + wd * pMaster[i1];
                            m1 = b1 * m1 + oneMinusB1 * g1;
                            v1 = b2 * v1 + oneMinusB2 * g1 * g1;
                            float pm1 = pMaster[i1] - lrAdj * m1 / (MathF.Sqrt(v1 * invBc2) + eps);
                            pMaster[i1] = pm1;
                            p[i1] = pm1;

                            uint newMCell = (uint)FloatToBF16Bits(m0) | ((uint)FloatToBF16Bits(m1) << 16);
                            uint newVCell = (uint)FloatToBF16Bits(v0) | ((uint)FloatToBF16Bits(v1) << 16);
                            mPacked[cell] = BitConverterCompat.Int32BitsToSingle((int)newMCell);
                            vPacked[cell] = BitConverterCompat.Int32BitsToSingle((int)newVCell);
                        }
                        if (i < end)
                        {
                            float gi_ = ga[go + i] + wd * pMaster[i];
                            float mFp32 = UnpackBF16(mPacked, i);
                            float vFp32 = UnpackBF16(vPacked, i);
                            mFp32 = b1 * mFp32 + oneMinusB1 * gi_;
                            vFp32 = b2 * vFp32 + oneMinusB2 * gi_ * gi_;
                            PackBF16(mPacked, i, mFp32);
                            PackBF16(vPacked, i, vFp32);

                            float pm = pMaster[i] - lrAdj * mFp32 / (MathF.Sqrt(vFp32 * invBc2) + eps);
                            pMaster[i] = pm;
                            p[i] = pm;
                        }
                    });
                }
            }
        }
        finally { EndStep(); }
    }

    // BF16 = upper 16 bits of FP32. Packed two-per-float[] cell: low 16 bits = even index, high 16 bits = odd index.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static ushort FloatToBF16Bits(float v)
    {
        // Round-to-nearest-even via adding 0x7FFF + LSB-of-result-of-shift.
        uint bits = (uint)BitConverterCompat.SingleToInt32Bits(v);
        uint rounding = ((bits >> 16) & 1u) + 0x7FFFu;
        return (ushort)((bits + rounding) >> 16);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void PackBF16(float[] packed, int i, float v)
    {
        ushort bf = FloatToBF16Bits(v);
        int cell = i >> 1;
        uint cellBits = (uint)BitConverterCompat.SingleToInt32Bits(packed[cell]);
        if ((i & 1) == 0) cellBits = (cellBits & 0xFFFF0000u) | bf;
        else              cellBits = (cellBits & 0x0000FFFFu) | ((uint)bf << 16);
        packed[cell] = BitConverterCompat.Int32BitsToSingle((int)cellBits);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float UnpackBF16(float[] packed, int i)
    {
        int cell = i >> 1;
        uint cellBits = (uint)BitConverterCompat.SingleToInt32Bits(packed[cell]);
        ushort bf = (i & 1) == 0 ? (ushort)(cellBits & 0xFFFFu) : (ushort)(cellBits >> 16);
        return BitConverterCompat.Int32BitsToSingle((int)((uint)bf << 16));
    }
}

/// <summary>
/// FP8-Lion: Lion optimizer (Chen et al., 2023) with FP8 (E4M3) first-moment EMA
/// and a per-tensor FP32 scale factor.
///
/// Lion is uniquely well-suited for FP8 storage:
///  * No division by sqrt(v) — so the moment doesn't appear in a denominator,
///    avoiding the dynamic-range squeeze that breaks FP8 Adam.
///  * The actual update is <c>sign(c)</c>, so very-low-precision moments still produce
///    bit-identical sign decisions on most steps.
///
/// E4M3 (4-bit exponent, 3-bit mantissa, 1 sign) covers ~[2⁻⁹, 448] in magnitude.
/// We rescale per-tensor (one FP32 scale per parameter slot) so the dynamic range
/// is fully utilised, then re-quantise on every write. Memory: 1 byte per moment +
/// 1 FP32 scale, vs 4 bytes for plain Lion → ~75% reduction.
/// </summary>
public sealed class FP8LionOptimizer : OptimizerBase
{
    private static readonly Dictionary<string, double> _defaults = new Dictionary<string, double>
    {
        ["lr"] = 1e-4, ["beta1"] = 0.9, ["beta2"] = 0.99, ["weight_decay"] = 0.0,
    };
    private static readonly string[] _stateNames = new[] { "step" };
    /// <inheritdoc />
    protected override IReadOnlyDictionary<string, double> Defaults => _defaults;
    /// <inheritdoc />
    protected override IReadOnlyList<string> StateNames => _stateNames;

    /// <inheritdoc />
    public override void Step()
    {
        BeginStep();
        try {
        for (int gi = 0; gi < ParamGroups.Count; gi++)
        {
            var g = ParamGroups[gi];
            float lr  = (float)g.LearningRate;
            float b1  = (float)g.GetOption("beta1", 0.9);
            float b2  = (float)g.GetOption("beta2", 0.99);
            float wd  = (float)g.GetOption("weight_decay", 0.0);

            for (int pi = 0; pi < g.Parameters.Count; pi++)
            {
                if (!ShouldStep(gi, pi) || StepOnDevice(gi, pi)) continue;
                float[] p = HostParameter(gi, pi);
                var slot = GetOrCreateState(gi, pi, p.Length);

                if (!slot.ContainsKey("exp_avg_fp8"))
                {
                    // 1 byte per element, packed in float[] (4 bytes each).
                    slot["exp_avg_fp8"]  = OptimizerStateValue.FromTensor(new float[(p.Length + 3) / 4]);
                    slot["m_scale"]      = OptimizerStateValue.FromFloat(1f);
                }

                var packed = slot["exp_avg_fp8"].Tensor!;
                float scale = slot["m_scale"].FloatValue ?? 1f;
                const float fp8Max = 448f;

                // True sparse path: dequantize → Lion math → requantize only at touched
                // indices. Per-tensor scale tracking degrades gracefully — we use the
                // touched-only max-abs as a proxy, accepting that an untouched moment can
                // drift to saturation if its absolute value exceeds fp8Max * scale.
                // In practice rare embedding rows update incrementally so the moments
                // stay well within range; the hysteresis catches the rare cases where
                // touched moments themselves grow large.
                if (TryGetSparseGradient(gi, pi, out var sIdx, out var sVal, out var sNnz))
                {
                    if (sNnz == 0) continue;
                    // As in the dense path, the scale is settled before the touched moments are written, so a moment
                    // that outgrew the old scale is not clamped to it first. Hysteresis: refresh only when the touched
                    // moments leave the safe band; the refresh re-encodes every moment (untouched ones would otherwise
                    // be read against the wrong scale), which is O(N) but rare.
                    float newMaxAbs = 0f;
                    for (int k = 0; k < sNnz; k++)
                    {
                        float mOld = E4M3ToFloat(ReadFp8(packed, sIdx[k])) * scale;
                        float absM = MathF.Abs(b2 * mOld + (1f - b2) * sVal[k]);
                        if (absM > newMaxAbs) newMaxAbs = absM;
                    }
                    float sparseScale = scale;
                    if (newMaxAbs > fp8Max * scale * 0.95f || newMaxAbs < fp8Max * scale * 0.1f)
                    {
                        // The new scale must hold every stored moment, not only the touched ones: an untouched row
                        // (rarely-seen embeddings) can be far larger than this batch's, and re-encoding it against
                        // a scale sized for the batch alone would clamp it for good.
                        float allMaxAbs = newMaxAbs;
                        for (int i = 0; i < p.Length; i++)
                        {
                            float stored = MathF.Abs(E4M3ToFloat(ReadFp8(packed, i)) * scale);
                            if (stored > allMaxAbs) allMaxAbs = stored;
                        }
                        sparseScale = allMaxAbs > 0 ? allMaxAbs / (fp8Max * 0.5f) : 1f;
                        for (int i = 0; i < p.Length; i++)
                        {
                            float mFp32 = E4M3ToFloat(ReadFp8(packed, i)) * scale;
                            WriteFp8(packed, i, FloatToE4M3(mFp32 / sparseScale));
                        }
                        slot["m_scale"].FloatValue = sparseScale;
                    }
                    for (int k = 0; k < sNnz; k++)
                    {
                        int i = sIdx[k];
                        float mFp32 = E4M3ToFloat(ReadFp8(packed, i)) * sparseScale;
                        float gV = sVal[k];
                        float c = b1 * mFp32 + (1f - b1) * gV;
                        float signC = c > 0f ? 1f : (c < 0f ? -1f : 0f);
                        p[i] -= lr * (signC + wd * p[i]);
                        float mNew = b2 * mFp32 + (1f - b2) * gV;
                        WriteFp8(packed, i, FloatToE4M3(mNew / sparseScale));
                    }
                    continue;
                }

                // Dense path. The new moments' max-abs picks the scale (E4M3 tops out near 448, with hysteresis so
                // the scale only moves when needed) BEFORE any moment is written, so each one is quantized once,
                // against the scale it is stored with: encoding against the old scale first would clamp a moment
                // that outgrew it, and re-encoding the clamped byte would keep the clamp.
                // One decode pass applies the update and stages the new moments at full precision (pooled scratch,
                // released before the next parameter); the encode pass then quantizes each once against its scale.
                var grad = DenseGradient(gi, pi, p).Span;
                var staged = System.Buffers.ArrayPool<float>.Shared.Rent(p.Length);
                try
                {
                    float oneMinusB1 = 1f - b1;
                    float oneMinusB2 = 1f - b2;
                    float[] decodeTable = E4M3DecodeTable;
                    float newMaxAbsD = 0f;
                    int len = p.Length;
                    int quadEnd = len & ~3;
                    int i = 0;
                    // Decode 4 packed FP8 bytes per float cell with a single read per 4 elements.
                    for (; i < quadEnd; i += 4)
                    {
                        uint cellBits = (uint)BitConverterCompat.SingleToInt32Bits(packed[i >> 2]);
                        for (int lane = 0; lane < 4; lane++)
                        {
                            int idx = i + lane;
                            float mFp32 = decodeTable[(cellBits >> (lane * 8)) & 0xFFu] * scale;
                            float gVal = grad[idx];

                            float c = b1 * mFp32 + oneMinusB1 * gVal;
                            float signC = c > 0f ? 1f : (c < 0f ? -1f : 0f);
                            p[idx] -= lr * (signC + wd * p[idx]);

                            float mNew = b2 * mFp32 + oneMinusB2 * gVal;
                            staged[idx] = mNew;
                            float absM = MathF.Abs(mNew);
                            if (absM > newMaxAbsD) newMaxAbsD = absM;
                        }
                    }
                    for (; i < len; i++)
                    {
                        float mFp32 = decodeTable[ReadFp8(packed, i)] * scale;
                        float gVal = grad[i];

                        float c = b1 * mFp32 + oneMinusB1 * gVal;
                        float signC = c > 0f ? 1f : (c < 0f ? -1f : 0f);
                        p[i] -= lr * (signC + wd * p[i]);

                        float mNew = b2 * mFp32 + oneMinusB2 * gVal;
                        staged[i] = mNew;
                        float absM = MathF.Abs(mNew);
                        if (absM > newMaxAbsD) newMaxAbsD = absM;
                    }
                    float storeScale = scale;
                    if (newMaxAbsD > fp8Max * scale * 0.95f || newMaxAbsD < fp8Max * scale * 0.1f)
                    {
                        storeScale = newMaxAbsD > 0 ? newMaxAbsD / (fp8Max * 0.5f) : 1f;
                        slot["m_scale"].FloatValue = storeScale;
                    }
                    // Divide, not multiply by 1/scale: a subnormal scale has an infinite reciprocal (0 * inf = NaN).
                    int j = 0;
                    // Pack 4 FP8 bytes per float cell with a single write per 4 elements.
                    for (; j < quadEnd; j += 4)
                    {
                        uint b0 = FloatToE4M3(staged[j] / storeScale);
                        uint b1v = FloatToE4M3(staged[j + 1] / storeScale);
                        uint b2v = FloatToE4M3(staged[j + 2] / storeScale);
                        uint b3v = FloatToE4M3(staged[j + 3] / storeScale);
                        uint cellBits = b0 | (b1v << 8) | (b2v << 16) | (b3v << 24);
                        packed[j >> 2] = BitConverterCompat.Int32BitsToSingle((int)cellBits);
                    }
                    for (; j < len; j++) WriteFp8(packed, j, FloatToE4M3(staged[j] / storeScale));
                }
                finally
                {
                    System.Buffers.ArrayPool<float>.Shared.Return(staged);
                }
            }
        }
        } finally { EndStep(); }
    }

    private static byte ReadFp8(float[] packed, int i)
    {
        int cell = i >> 2; int slot = i & 3;
        uint bits = (uint)BitConverterCompat.SingleToInt32Bits(packed[cell]);
        return (byte)((bits >> (slot * 8)) & 0xFFu);
    }

    private static void WriteFp8(float[] packed, int i, byte value)
    {
        int cell = i >> 2; int slot = i & 3;
        uint bits = (uint)BitConverterCompat.SingleToInt32Bits(packed[cell]);
        bits = (bits & ~(0xFFu << (slot * 8))) | ((uint)value << (slot * 8));
        packed[cell] = BitConverterCompat.Int32BitsToSingle((int)bits);
    }

    /// <summary>E4M3: 1 sign + 4 exponent (bias 7) + 3 mantissa. NaN encoding 0xFF / 0x7F.</summary>
    private static byte FloatToE4M3(float v)
    {
        if (float.IsNaN(v)) return 0x7F;
        if (v == 0f) return 0;
        uint bits = (uint)BitConverterCompat.SingleToInt32Bits(v);
        uint sign = (bits >> 31) & 1u;
        int exp = (int)((bits >> 23) & 0xFFu) - 127;
        uint mantissa = bits & 0x7FFFFFu;

        // Round mantissa from 23 bits to 3 bits with round-to-nearest-even.
        uint roundShift = 20;  // 23 - 3
        uint rounded = (mantissa + (1u << ((int)roundShift - 1))) >> (int)roundShift;
        if (rounded >= 8) { rounded = 0; exp++; }

        int e4m3Exp = exp + 7; // bias 7
        if (e4m3Exp <= 0)
        {
            // Subnormal / underflow: clamp to 0.
            return (byte)(sign << 7);
        }
        if (e4m3Exp >= 15)
        {
            // Overflow: clamp to max representable (S 1110 111 = ±448).
            return (byte)((sign << 7) | (0b1110 << 3) | 0b111);
        }
        return (byte)((sign << 7) | ((uint)e4m3Exp << 3) | rounded);
    }

    private static readonly float[] E4M3DecodeTable = BuildE4M3DecodeTable();

    private static float[] BuildE4M3DecodeTable()
    {
        var table = new float[256];
        for (int b = 0; b < 256; b++)
        {
            if (b == 0 || b == 0x80) { table[b] = 0f; continue; }
            if (b == 0x7F || b == 0xFF) { table[b] = float.NaN; continue; }
            uint sign = ((uint)b >> 7) & 1u;
            uint exp = ((uint)b >> 3) & 0xFu;
            uint mantissa = (uint)b & 0x7u;
            int e = exp == 0 ? -6 : (int)exp - 7;
            float m = exp == 0 ? mantissa / 8f : 1f + mantissa / 8f;
            float v = m * MathF.Pow(2f, e);
            table[b] = sign == 0 ? v : -v;
        }
        return table;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float E4M3ToFloat(byte b) => E4M3DecodeTable[b];
}

/// <summary>net471 polyfill bridge for <c>BitConverter.SingleToInt32Bits</c> /
/// <c>Int32BitsToSingle</c> which only ship on .NET Core+.</summary>
internal static class BitConverterCompat
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int SingleToInt32Bits(float value)
    {
#if NET5_0_OR_GREATER
        return BitConverter.SingleToInt32Bits(value);
#else
        return Unsafe.As<float, int>(ref value);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float Int32BitsToSingle(int value)
    {
#if NET5_0_OR_GREATER
        return BitConverter.Int32BitsToSingle(value);
#else
        return Unsafe.As<int, float>(ref value);
#endif
    }
}
