using System.Buffers;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.NumericOperations;

/// <summary>
/// Per-tensor or per-group quantization scale. Produced by
/// <see cref="QuantizationHelpers.Quantize"/> variants and consumed by
/// <see cref="QuantizationHelpers.Dequantize"/> and the packed
/// matmul kernels.
///
/// <para>Two modes:</para>
/// <list type="bullet">
/// <item><b>Per-tensor:</b> <see cref="GroupSize"/> is 0; a single
/// <see cref="Scales"/> value covers the whole tensor.</item>
/// <item><b>Per-group:</b> <see cref="GroupSize"/> is the count of
/// consecutive elements sharing one scale (32 / 64 / 128 is typical;
/// 32 is llama.cpp Q4_0's choice). <see cref="Scales"/> is the scale
/// array of length <c>N / GroupSize</c>.</item>
/// </list>
///
/// <para>Per-group lets int4 recover most of the accuracy it would lose
/// as per-tensor — activations spanning &gt; 2 orders of magnitude are
/// common inside a tensor but rare within a 32-element group.</para>
/// </summary>
public sealed class QuantizationScale
{
    /// <summary>Scale factor(s). Length 1 for per-tensor; length
    /// <c>N / GroupSize</c> for per-group.</summary>
    public float[] Scales { get; }

    /// <summary>Number of consecutive elements that share one scale,
    /// or 0 for per-tensor.</summary>
    public int GroupSize { get; }

    /// <summary>Optional zero-point per scale (for asymmetric quant).
    /// Zero-length means symmetric quantization (zero-point = 0).</summary>
    public int[] ZeroPoints { get; }

    public QuantizationScale(float[] scales, int groupSize, int[]? zeroPoints = null)
    {
        Scales = scales ?? throw new ArgumentNullException(nameof(scales));
        // Negative GroupSize is meaningless — dequantizers either divide by it
        // or use it as an index base, both of which produce garbage. Fail at
        // construction rather than deep inside a dequant loop where the
        // symptom (OOB / DivideByZero) hides the cause (bad metadata). Zero
        // is still valid — it signals "per-tensor / single scale".
        if (groupSize < 0)
            throw new ArgumentOutOfRangeException(
                nameof(groupSize),
                $"groupSize must be non-negative (got {groupSize}). " +
                "Use 0 for per-tensor scale, or a positive value for per-group scale.");
        GroupSize = groupSize;
        ZeroPoints = zeroPoints ?? Array.Empty<int>();
        if (ZeroPoints.Length != 0 && ZeroPoints.Length != scales.Length)
            throw new ArgumentException(
                $"ZeroPoints length {ZeroPoints.Length} must match Scales length {scales.Length}.",
                nameof(zeroPoints));
    }
}

/// <summary>
/// Quantize / dequantize helpers for the <see cref="PackedInt1"/> and
/// <see cref="PackedInt4"/> types. Shipped as static methods so they
/// compose into any pipeline (CPU, GPU upload, disk serialization)
/// without forcing a framework choice.
/// </summary>
public static class QuantizationHelpers
{
    // ──────────── int4 symmetric per-group ────────────

    /// <summary>
    /// Quantize <paramref name="src"/> to int4 with per-group symmetric
    /// scales. Group size defaults to 32 (llama.cpp Q4_0) — match that
    /// for GGUF interop. Output buffer must hold
    /// <c>(src.Length + 1) / 2</c> packed bytes.
    /// </summary>
    /// <returns>The scale metadata needed by <see cref="DequantizeInt4"/>
    /// / matmul kernels.</returns>
    public static QuantizationScale QuantizeInt4(
        ReadOnlySpan<float> src,
        Span<PackedInt4> dst,
        int groupSize = 32)
    {
        if (groupSize <= 0 || (groupSize & 1) != 0)
            throw new ArgumentException(
                "groupSize must be positive and even.", nameof(groupSize));
        int expectedDst = (src.Length + 1) / 2;
        if (dst.Length < expectedDst)
            throw new ArgumentException(
                $"dst must hold at least {expectedDst} packed bytes.", nameof(dst));

        int groups = (src.Length + groupSize - 1) / groupSize;
        var scales = new float[groups];
        int n = src.Length;

        for (int g = 0; g < groups; g++)
        {
            int start = g * groupSize;
            int end = Math.Min(start + groupSize, n);
            float absMax = FindAbsMax(src.Slice(start, end - start));

            // Max int4 magnitude is 7 (use 7 for symmetric, leaves -8
            // unused but avoids tipping the dequant into 8/-8 asymmetry).
            float scale = absMax == 0f ? 1f : absMax / 7f;
            scales[g] = scale;
            float invScale = 1f / scale;

            // Quantize pairs: each byte of dst holds two consecutive ints (groupSize is even so start is even).
            int i = start;
            int pairEnd = end - 1;
            for (; i < pairEnd; i += 2)
            {
                int q0 = ClampInt4((int)Math.Round(ScaleQ(src[i], scale, invScale)));
                int q1 = ClampInt4((int)Math.Round(ScaleQ(src[i + 1], scale, invScale)));
                dst[i >> 1] = new PackedInt4((byte)((q0 & 0x0F) | ((q1 & 0x0F) << 4)));
            }
            if (i < end)
            {
                int q0 = ClampInt4((int)Math.Round(ScaleQ(src[i], scale, invScale)));
                int dstByte = i >> 1;
                dst[dstByte] = new PackedInt4((byte)((dst[dstByte].RawValue & 0xF0) | (q0 & 0x0F)));
            }
        }

        return new QuantizationScale(scales, groupSize);
    }

    /// <summary>x / s via the cached reciprocal, falling back to division when s is subnormal and
    /// the reciprocal overflows (x * inf would turn 0 into NaN and push every code to the extreme).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float ScaleQ(float x, float s, float inv) => float.IsInfinity(inv) ? x / s : x * inv;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ClampInt4(int q)
    {
        if (q < PackedInt4.MinValue) return PackedInt4.MinValue;
        if (q > PackedInt4.MaxValue) return PackedInt4.MaxValue;
        return q;
    }

    private static float FindAbsMax(ReadOnlySpan<float> span)
    {
        int len = span.Length;
        float absMax = 0f;
        int i = 0;
        int simdWidth = Vector<float>.Count;
        if (len >= simdWidth)
        {
            ref float srcRef = ref MemoryMarshal.GetReference(span);
            var vMax = Vector<float>.Zero;
            int limit = len - simdWidth;
            for (; i <= limit; i += simdWidth)
            {
                var v = Vector.Abs(Unsafe.ReadUnaligned<Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref srcRef, i))));
                vMax = Vector.Max(vMax, v);
            }
            for (int lane = 0; lane < simdWidth; lane++)
                if (vMax[lane] > absMax) absMax = vMax[lane];
        }
        for (; i < len; i++)
        {
            float a = Math.Abs(span[i]);
            if (a > absMax) absMax = a;
        }
        return absMax;
    }

    /// <summary>
    /// Inverse of <see cref="QuantizeInt4"/>. Writes reconstructed floats
    /// into <paramref name="dst"/>, one per packed nibble, using the
    /// supplied scale metadata.
    /// </summary>
    public static void DequantizeInt4(
        ReadOnlySpan<PackedInt4> src,
        QuantizationScale scale,
        Span<float> dst)
    {
        if (scale is null) throw new ArgumentNullException(nameof(scale));
        int groupSize = scale.GroupSize;
        // Int4 dequant is strictly per-group — the `g = i / groupSize` index
        // below divides by groupSize, so 0 throws DivideByZeroException
        // deep in the loop. Reject at the boundary with a clear message
        // instead. Callers that really mean per-tensor should build an
        // appropriately sized Scales array; the shared QuantizationScale
        // zero-signifies-per-tensor convention doesn't apply to the int4 path.
        if (groupSize <= 0)
            throw new ArgumentException(
                $"scale.GroupSize must be positive for int4 dequantization (got {groupSize}).",
                nameof(scale));
        int n = dst.Length;
        int expectedSrc = (n + 1) / 2;
        if (src.Length < expectedSrc)
            throw new ArgumentException(
                $"src must hold at least {expectedSrc} packed bytes.", nameof(src));
        int groups = n == 0 ? 0 : 1 + (n - 1) / groupSize;
        if (scale.Scales.Length < groups)
            throw new ArgumentException(
                $"scale.Scales length {scale.Scales.Length} insufficient for {groups} groups.",
                nameof(scale));

        if (n == 0) return;

        float[] scales = scale.Scales;
#if NET8_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            unsafe
            {
                fixed (PackedInt4* pSrcPacked = src)
                fixed (float* pDst = dst)
                {
                    byte* pSrcBytes = (byte*)pSrcPacked;
                    var mask0F = Vector128.Create((byte)0x0F);
                    var v8 = Vector128.Create((byte)8);
                    for (int g = 0; g < groups; g++)
                    {
                        int start = g * groupSize;
                        int end = start + Math.Min(groupSize, n - start);
                        float s = scales[g];
                        var vScale = Vector256.Create(s);
                        int i = start;

                        if ((i & 1) != 0 && i < end)
                        {
                            int hi = (pSrcBytes[i >> 1] >> 4) & 0x0F;
                            pDst[i] = ((hi ^ 8) - 8) * s;
                            i++;
                        }

                        byte* pBytes = pSrcBytes + (i >> 1);
                        int rem = end - i;
                        int simd32End = i + (rem & ~31);
                        for (; i < simd32End; i += 32, pBytes += 16)
                        {
                            var packed = Sse2.LoadVector128(pBytes);
                            var lo = Sse2.And(packed, mask0F);
                            var hi = Sse2.And(Sse2.ShiftRightLogical(packed.AsUInt16(), 4).AsByte(), mask0F);
                            var nib0 = Sse2.UnpackLow(lo, hi);
                            var nib1 = Sse2.UnpackHigh(lo, hi);
                            var s0 = Sse2.Subtract(Sse2.Xor(nib0, v8), v8).AsSByte();
                            var s1 = Sse2.Subtract(Sse2.Xor(nib1, v8), v8).AsSByte();

                            var wf0 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(s0));
                            var wf1 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(s0, 8)));
                            var wf2 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(s1));
                            var wf3 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(s1, 8)));

                            Avx.Store(pDst + i, Avx.Multiply(wf0, vScale));
                            Avx.Store(pDst + i + 8, Avx.Multiply(wf1, vScale));
                            Avx.Store(pDst + i + 16, Avx.Multiply(wf2, vScale));
                            Avx.Store(pDst + i + 24, Avx.Multiply(wf3, vScale));
                        }

                        for (; i + 1 < end; i += 2, pBytes++)
                        {
                            byte b = *pBytes;
                            pDst[i] = (((b & 0x0F) ^ 8) - 8) * s;
                            pDst[i + 1] = ((((b >> 4) & 0x0F) ^ 8) - 8) * s;
                        }
                        if (i < end)
                        {
                            pDst[i] = (((*pBytes & 0x0F) ^ 8) - 8) * s;
                        }
                    }
                }
            }
            return;
        }
#endif
        for (int g = 0; g < groups; g++)
        {
            int start = g * groupSize;
            int end = start + Math.Min(groupSize, n - start);
            float s = scales[g];
            for (int i = start; i < end; i++)
            {
                int nibble = (i & 1) == 0 ? src[i >> 1].LoNibble : src[i >> 1].HiNibble;
                dst[i] = nibble * s;
            }
        }
    }

    // ──────────── int1 (BitNet sign) ────────────

    /// <summary>
    /// Quantize <paramref name="src"/> to 1-bit sign encoding. Output
    /// buffer must hold <c>(src.Length + 7) / 8</c> packed bytes.
    /// </summary>
    /// <returns>A per-tensor scale (absmean, as in BitNet 1.58b) or
    /// per-group absmean if <paramref name="groupSize"/> &gt; 0.</returns>
    public static QuantizationScale QuantizeInt1(
        ReadOnlySpan<float> src,
        Span<PackedInt1> dst,
        int groupSize = 0)
    {
        int expectedDst = (src.Length + PackedInt1.ValuesPerByte - 1) / PackedInt1.ValuesPerByte;
        if (dst.Length < expectedDst)
            throw new ArgumentException(
                $"dst must hold at least {expectedDst} packed bytes.", nameof(dst));
        if (groupSize < 0 || (groupSize > 0 && groupSize % PackedInt1.ValuesPerByte != 0))
            throw new ArgumentException(
                "groupSize must be 0 (per-tensor) or a multiple of 8.", nameof(groupSize));

        int n = src.Length;
        int groups = groupSize == 0 ? 1 : (n + groupSize - 1) / groupSize;
        int effectiveGroup = groupSize == 0 ? n : groupSize;
        var scales = new float[groups];
        int simdWidth = Vector<float>.Count;

        for (int g = 0; g < groups; g++)
        {
            int start = g * effectiveGroup;
            int end = Math.Min(start + effectiveGroup, n);
            int count = end - start;
            float absSum = 0f;
            int i = start;
            if (count >= simdWidth)
            {
                ref float srcRef = ref MemoryMarshal.GetReference(src);
                var vSum = Vector<float>.Zero;
                int limit = end - simdWidth;
                for (; i <= limit; i += simdWidth)
                    vSum += Vector.Abs(Unsafe.ReadUnaligned<Vector<float>>(ref Unsafe.As<float, byte>(ref Unsafe.Add(ref srcRef, i))));
                for (int lane = 0; lane < simdWidth; lane++) absSum += vSum[lane];
            }
            for (; i < end; i++) absSum += Math.Abs(src[i]);
            scales[g] = count == 0 ? 0f : absSum / count;
        }

        // Pack signs — lane i of byte b holds sign(src[b * 8 + i]).
        int fullBytes = n >> 3;
        int b = 0;
#if NET8_0_OR_GREATER
        if (Avx.IsSupported && fullBytes > 0)
        {
            unsafe
            {
                fixed (float* pSrc = src)
                fixed (PackedInt1* pDst = dst)
                {
                    var vZero = Vector256<float>.Zero;
                    for (; b < fullBytes; b++)
                    {
                        var v = Avx.LoadVector256(pSrc + (b << 3));
                        int mask = Avx.MoveMask(Avx.CompareGreaterThanOrEqual(v, vZero));
                        pDst[b] = new PackedInt1((byte)mask);
                    }
                }
            }
        }
#endif
        for (; b < fullBytes; b++)
        {
            int baseIdx = b << 3;
            byte raw = 0;
            if (src[baseIdx + 0] >= 0f) raw |= 1;
            if (src[baseIdx + 1] >= 0f) raw |= 2;
            if (src[baseIdx + 2] >= 0f) raw |= 4;
            if (src[baseIdx + 3] >= 0f) raw |= 8;
            if (src[baseIdx + 4] >= 0f) raw |= 16;
            if (src[baseIdx + 5] >= 0f) raw |= 32;
            if (src[baseIdx + 6] >= 0f) raw |= 64;
            if (src[baseIdx + 7] >= 0f) raw |= 128;
            dst[b] = new PackedInt1(raw);
        }
        if (b < expectedDst)
        {
            byte raw = 0;
            int baseIdx = b << 3;
            for (int i = 0; i < PackedInt1.ValuesPerByte && baseIdx + i < n; i++)
                if (src[baseIdx + i] >= 0f) raw |= (byte)(1 << i);
            dst[b] = new PackedInt1(raw);
        }

        return new QuantizationScale(scales, groupSize);
    }

    /// <summary>
    /// Inverse of <see cref="QuantizeInt1"/>. Dequantized value is
    /// <c>scale × sign(packed_bit)</c>.
    /// </summary>
    public static void DequantizeInt1(
        ReadOnlySpan<PackedInt1> src,
        QuantizationScale scale,
        Span<float> dst)
    {
        if (scale is null) throw new ArgumentNullException(nameof(scale));
        int n = dst.Length;
        // scale.GroupSize == 0 means "per-tensor" (single scale applied to
        // every element); treat that as "one group of length n". Positive
        // values are real groupings.
        int groupSize = scale.GroupSize == 0 ? n : scale.GroupSize;

        // Validate src + scale.Scales lengths up front so a malformed caller
        // gets a deterministic ArgumentException instead of an
        // IndexOutOfRangeException from deep in the loop — matches the
        // fail-fast contract of DequantizeInt4 and the quantize entry points.
        int expectedSrc = (n + PackedInt1.ValuesPerByte - 1) / PackedInt1.ValuesPerByte;
        if (src.Length < expectedSrc)
            throw new ArgumentException(
                $"src must hold at least {expectedSrc} packed bytes (got {src.Length}).",
                nameof(src));
        int groups = scale.GroupSize == 0 ? 1 : (n + groupSize - 1) / groupSize;
        if (scale.Scales.Length < groups)
            throw new ArgumentException(
                $"scale.Scales length {scale.Scales.Length} insufficient for {groups} groups.",
                nameof(scale));

        if (n == 0) return;
        float[] scales = scale.Scales;
        for (int g = 0; g < groups; g++)
        {
            int start = g * groupSize;
            int end = Math.Min(start + groupSize, n);
            float posS = scales[g];
            float negS = -posS;
            int i = start;
            while (i < end && (i & 7) != 0)
            {
                dst[i] = ((src[i >> 3].RawValue >> (i & 7)) & 1) != 0 ? posS : negS;
                i++;
            }
            int byteLimit = end - 7;
            for (; i < byteLimit; i += 8)
            {
                byte raw = src[i >> 3].RawValue;
                dst[i + 0] = (raw & 1) != 0 ? posS : negS;
                dst[i + 1] = (raw & 2) != 0 ? posS : negS;
                dst[i + 2] = (raw & 4) != 0 ? posS : negS;
                dst[i + 3] = (raw & 8) != 0 ? posS : negS;
                dst[i + 4] = (raw & 16) != 0 ? posS : negS;
                dst[i + 5] = (raw & 32) != 0 ? posS : negS;
                dst[i + 6] = (raw & 64) != 0 ? posS : negS;
                dst[i + 7] = (raw & 128) != 0 ? posS : negS;
            }
            for (; i < end; i++)
                dst[i] = ((src[i >> 3].RawValue >> (i & 7)) & 1) != 0 ? posS : negS;
        }
    }

    // ──────────── Int2 symmetric per-group ────────────

    /// <summary>
    /// Quantize to 2-bit with per-group symmetric scaling. Step magnitude
    /// cap is 1 (range [-2, 1] on the dequant side); groupSize default 16
    /// matches GGUF Q2_K sub-block size.
    /// </summary>
    public static QuantizationScale QuantizeInt2(
        ReadOnlySpan<float> src,
        Span<PackedInt2> dst,
        int groupSize = 16)
    {
        if (groupSize <= 0 || groupSize % PackedInt2.ValuesPerByte != 0)
            throw new ArgumentException(
                $"groupSize must be positive and a multiple of {PackedInt2.ValuesPerByte}.",
                nameof(groupSize));
        int expectedDst = (src.Length + PackedInt2.ValuesPerByte - 1) / PackedInt2.ValuesPerByte;
        if (dst.Length < expectedDst)
            throw new ArgumentException(
                $"dst must hold at least {expectedDst} packed bytes.", nameof(dst));

        int n = src.Length;
        int groups = (n + groupSize - 1) / groupSize;
        var scales = new float[groups];
        // Map absmax to 1 (Int2.MaxValue) so abs values saturate to ±1 × scale;
        // int2 -2 gives slight asymmetric headroom for negatives, tolerated.
        for (int g = 0; g < groups; g++)
        {
            int start = g * groupSize;
            int end = Math.Min(start + groupSize, n);
            float absMax = FindAbsMax(src.Slice(start, end - start));
            float s = absMax == 0f ? 1f : absMax;
            scales[g] = s;
            float invScale = 1f / s;
            int i = start;
            int quadLimit = end - 3;
            for (; i < quadLimit; i += 4)
            {
                int q0 = ClampInt2((int)Math.Round(ScaleQ(src[i + 0], s, invScale)));
                int q1 = ClampInt2((int)Math.Round(ScaleQ(src[i + 1], s, invScale)));
                int q2 = ClampInt2((int)Math.Round(ScaleQ(src[i + 2], s, invScale)));
                int q3 = ClampInt2((int)Math.Round(ScaleQ(src[i + 3], s, invScale)));
                dst[i >> 2] = PackedInt2.FromInts(q0, q1, q2, q3);
            }
            if (i < end)
            {
                int q0 = ClampInt2((int)Math.Round(ScaleQ(src[i], s, invScale)));
                int q1 = i + 1 < end ? ClampInt2((int)Math.Round(ScaleQ(src[i + 1], s, invScale))) : 0;
                int q2 = i + 2 < end ? ClampInt2((int)Math.Round(ScaleQ(src[i + 2], s, invScale))) : 0;
                dst[i >> 2] = PackedInt2.FromInts(q0, q1, q2, 0);
            }
        }

        return new QuantizationScale(scales, groupSize);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int ClampInt2(int q)
    {
        if (q < PackedInt2.MinValue) return PackedInt2.MinValue;
        if (q > PackedInt2.MaxValue) return PackedInt2.MaxValue;
        return q;
    }

    /// <summary>Inverse of <see cref="QuantizeInt2"/>.</summary>
    public static void DequantizeInt2(
        ReadOnlySpan<PackedInt2> src, QuantizationScale scale, Span<float> dst)
    {
        if (scale is null) throw new ArgumentNullException(nameof(scale));
        int gs = scale.GroupSize;
        if (gs <= 0)
            throw new ArgumentException(
                $"scale.GroupSize must be positive for int2 dequantization (got {gs}).",
                nameof(scale));
        int expectedSrc = (dst.Length + PackedInt2.ValuesPerByte - 1) / PackedInt2.ValuesPerByte;
        if (src.Length < expectedSrc)
            throw new ArgumentException(
                $"src must hold at least {expectedSrc} packed bytes (got {src.Length}).",
                nameof(src));
        int groups = (dst.Length + gs - 1) / gs;
        if (scale.Scales.Length < groups)
            throw new ArgumentException(
                $"scale.Scales length {scale.Scales.Length} insufficient for {groups} groups.",
                nameof(scale));
        int n = dst.Length;
        float[] scales = scale.Scales;
        for (int g = 0; g < groups; g++)
        {
            int start = g * gs;
            int end = Math.Min(start + gs, n);
            float s = scales[g];
            int i = start;
            while (i < end && (i & 3) != 0)
            {
                dst[i] = src[i >> 2].GetLane(i & 3) * s;
                i++;
            }
            int quadLimit = end - 3;
            for (; i < quadLimit; i += 4)
            {
                PackedInt2 p = src[i >> 2];
                dst[i + 0] = p.GetLane(0) * s;
                dst[i + 1] = p.GetLane(1) * s;
                dst[i + 2] = p.GetLane(2) * s;
                dst[i + 3] = p.GetLane(3) * s;
            }
            for (; i < end; i++)
                dst[i] = src[i >> 2].GetLane(i & 3) * s;
        }
    }

    // ──────────── Int3 symmetric per-group ────────────

    /// <summary>
    /// Quantize to 3-bit per-group. Output is a 3-byte block for every
    /// 8 consecutive values (<see cref="PackedInt3Block"/>). Group size
    /// must be a multiple of 8.
    /// </summary>
    public static QuantizationScale QuantizeInt3(
        ReadOnlySpan<float> src,
        Span<PackedInt3Block> dst,
        int groupSize = 32)
    {
        if (groupSize <= 0 || groupSize % PackedInt3Block.ValuesPerBlock != 0)
            throw new ArgumentException(
                $"groupSize must be a positive multiple of {PackedInt3Block.ValuesPerBlock}.",
                nameof(groupSize));
        int expectedBlocks = (src.Length + PackedInt3Block.ValuesPerBlock - 1) / PackedInt3Block.ValuesPerBlock;
        if (dst.Length < expectedBlocks)
            throw new ArgumentException(
                $"dst must hold at least {expectedBlocks} 3-byte blocks.", nameof(dst));

        int groups = (src.Length + groupSize - 1) / groupSize;
        var scales = new float[groups];
        for (int g = 0; g < groups; g++)
        {
            int start = g * groupSize;
            int end = Math.Min(start + groupSize, src.Length);
            float absMax = 0f;
            for (int i = start; i < end; i++)
                absMax = Math.Max(absMax, Math.Abs(src[i]));
            // Max positive is 3; use it to map the range.
            scales[g] = absMax == 0f ? 1f : absMax / 3f;
        }

        Span<int> block = stackalloc int[PackedInt3Block.ValuesPerBlock];
        for (int bl = 0; bl < expectedBlocks; bl++)
        {
            block.Clear();
            for (int lane = 0; lane < PackedInt3Block.ValuesPerBlock; lane++)
            {
                int idx = bl * PackedInt3Block.ValuesPerBlock + lane;
                if (idx >= src.Length) break;
                int g = idx / groupSize;
                float invScale = scales[g] == 0f ? 0f : 1f / scales[g];
                int q = (int)Math.Round(ScaleQ(src[idx], scales[g], invScale));
                if (q < PackedInt3Block.MinValue) q = PackedInt3Block.MinValue;
                if (q > PackedInt3Block.MaxValue) q = PackedInt3Block.MaxValue;
                block[lane] = q;
            }
            dst[bl] = PackedInt3Block.FromInts(block);
        }
        return new QuantizationScale(scales, groupSize);
    }

    /// <summary>Inverse of <see cref="QuantizeInt3"/>.</summary>
    public static void DequantizeInt3(
        ReadOnlySpan<PackedInt3Block> src, QuantizationScale scale, Span<float> dst)
    {
        if (scale is null) throw new ArgumentNullException(nameof(scale));
        int gs = scale.GroupSize;
        if (gs <= 0)
            throw new ArgumentException(
                $"scale.GroupSize must be positive for int3 dequantization (got {gs}).",
                nameof(scale));
        int expectedSrc = (dst.Length + PackedInt3Block.ValuesPerBlock - 1) / PackedInt3Block.ValuesPerBlock;
        if (src.Length < expectedSrc)
            throw new ArgumentException(
                $"src must hold at least {expectedSrc} packed blocks (got {src.Length}).",
                nameof(src));
        int groups = (dst.Length + gs - 1) / gs;
        if (scale.Scales.Length < groups)
            throw new ArgumentException(
                $"scale.Scales length {scale.Scales.Length} insufficient for {groups} groups.",
                nameof(scale));
        for (int i = 0; i < dst.Length; i++)
        {
            int blockIdx = i / PackedInt3Block.ValuesPerBlock;
            int laneIdx = i % PackedInt3Block.ValuesPerBlock;
            int g = i / gs;
            dst[i] = src[blockIdx].GetLane(laneIdx) * scale.Scales[g];
        }
    }

    // ──────────── NF4 (QLoRA NormalFloat-4) ────────────

    /// <summary>
    /// Quantize to NF4 (non-uniform 4-bit) with per-group absmax
    /// scaling. Reuses <see cref="PackedInt4"/> storage layout
    /// (two nibbles per byte); the nibble value is a
    /// <see cref="NormalFloat4.Table"/> index in [0, 15].
    /// </summary>
    public static QuantizationScale QuantizeNF4(
        ReadOnlySpan<float> src,
        Span<PackedInt4> dst,
        int groupSize = 64)
    {
        if (groupSize <= 0 || (groupSize & 1) != 0)
            throw new ArgumentException("groupSize must be a positive even integer.", nameof(groupSize));
        int expectedDst = (src.Length + 1) / 2;
        if (dst.Length < expectedDst)
            throw new ArgumentException($"dst must hold at least {expectedDst} packed bytes.", nameof(dst));

        int n = src.Length;
        int groups = (n + groupSize - 1) / groupSize;
        var scales = new float[groups];
        for (int g = 0; g < groups; g++)
        {
            int start = g * groupSize;
            int end = Math.Min(start + groupSize, n);
            float absMax = FindAbsMax(src.Slice(start, end - start));
            float s = absMax == 0f ? 1f : absMax;
            scales[g] = s;
            float invScale = 1f / s;
            int i = start;
            int pairEnd = end - 1;
            for (; i < pairEnd; i += 2)
            {
                int idx0 = NormalFloat4.ToIndex(ScaleQ(src[i], s, invScale)) & 0x0F;
                int idx1 = NormalFloat4.ToIndex(ScaleQ(src[i + 1], s, invScale)) & 0x0F;
                dst[i >> 1] = new PackedInt4((byte)(idx0 | (idx1 << 4)));
            }
            if (i < end)
            {
                int idx0 = NormalFloat4.ToIndex(ScaleQ(src[i], s, invScale)) & 0x0F;
                int dstByte = i >> 1;
                dst[dstByte] = new PackedInt4((byte)((dst[dstByte].RawValue & 0xF0) | idx0));
            }
        }
        return new QuantizationScale(scales, groupSize);
    }

    /// <summary>Inverse of <see cref="QuantizeNF4"/>.</summary>
    public static void DequantizeNF4(
        ReadOnlySpan<PackedInt4> src, QuantizationScale scale, Span<float> dst)
    {
        if (scale is null) throw new ArgumentNullException(nameof(scale));
        int gs = scale.GroupSize;
        if (gs <= 0)
            throw new ArgumentException(
                $"scale.GroupSize must be positive for NF4 dequantization (got {gs}).",
                nameof(scale));
        int expectedSrc = (dst.Length + 1) / 2;
        if (src.Length < expectedSrc)
            throw new ArgumentException(
                $"src must hold at least {expectedSrc} packed bytes (got {src.Length}).",
                nameof(src));
        int groups = (dst.Length + gs - 1) / gs;
        if (scale.Scales.Length < groups)
            throw new ArgumentException(
                $"scale.Scales length {scale.Scales.Length} insufficient for {groups} groups.",
                nameof(scale));
        int n = dst.Length;
        float[] scales = scale.Scales;
        for (int g = 0; g < groups; g++)
        {
            int start = g * gs;
            int end = Math.Min(start + gs, n);
            float s = scales[g];
            int i = start;
            if ((i & 1) != 0 && i < end)
            {
                dst[i] = NormalFloat4.FromIndex((src[i >> 1].RawValue >> 4) & 0x0F) * s;
                i++;
            }
            int pairEnd = end - 1;
            for (; i < pairEnd; i += 2)
            {
                byte raw = src[i >> 1].RawValue;
                dst[i] = NormalFloat4.FromIndex(raw & 0x0F) * s;
                dst[i + 1] = NormalFloat4.FromIndex((raw >> 4) & 0x0F) * s;
            }
            if (i < end)
                dst[i] = NormalFloat4.FromIndex(src[i >> 1].RawValue & 0x0F) * s;
        }
    }

    // ──────────── FP4 (MXFP4 E2M1) ────────────

    /// <summary>
    /// Quantize to FP4 (1s/2e/1m, MXFP4). Like NF4 but uses a float
    /// value table instead of a normal-quantile table.
    /// </summary>
    public static QuantizationScale QuantizeFp4(
        ReadOnlySpan<float> src,
        Span<PackedInt4> dst,
        int groupSize = 32)
    {
        if (groupSize <= 0 || (groupSize & 1) != 0)
            throw new ArgumentException("groupSize must be a positive even integer.", nameof(groupSize));
        int expectedDst = (src.Length + 1) / 2;
        if (dst.Length < expectedDst)
            throw new ArgumentException($"dst must hold at least {expectedDst} packed bytes.", nameof(dst));

        int n = src.Length;
        int groups = (n + groupSize - 1) / groupSize;
        var scales = new float[groups];
        for (int g = 0; g < groups; g++)
        {
            int start = g * groupSize;
            int end = Math.Min(start + groupSize, n);
            float absMax = FindAbsMax(src.Slice(start, end - start));
            // FP4 max representable is 6.
            float s = absMax == 0f ? 1f : absMax / 6f;
            scales[g] = s;
            float invScale = 1f / s;
            int i = start;
            int pairEnd = end - 1;
            for (; i < pairEnd; i += 2)
            {
                int idx0 = Fp4E2M1.ToIndex(ScaleQ(src[i], s, invScale)) & 0x0F;
                int idx1 = Fp4E2M1.ToIndex(ScaleQ(src[i + 1], s, invScale)) & 0x0F;
                dst[i >> 1] = new PackedInt4((byte)(idx0 | (idx1 << 4)));
            }
            if (i < end)
            {
                int idx0 = Fp4E2M1.ToIndex(ScaleQ(src[i], s, invScale)) & 0x0F;
                int dstByte = i >> 1;
                dst[dstByte] = new PackedInt4((byte)((dst[dstByte].RawValue & 0xF0) | idx0));
            }
        }
        return new QuantizationScale(scales, groupSize);
    }

    /// <summary>Inverse of <see cref="QuantizeFp4"/>.</summary>
    public static void DequantizeFp4(
        ReadOnlySpan<PackedInt4> src, QuantizationScale scale, Span<float> dst)
    {
        if (scale is null) throw new ArgumentNullException(nameof(scale));
        int gs = scale.GroupSize;
        if (gs <= 0)
            throw new ArgumentException(
                $"scale.GroupSize must be positive for FP4 dequantization (got {gs}).",
                nameof(scale));
        int expectedSrc = (dst.Length + 1) / 2;
        if (src.Length < expectedSrc)
            throw new ArgumentException(
                $"src must hold at least {expectedSrc} packed bytes (got {src.Length}).",
                nameof(src));
        int groups = (dst.Length + gs - 1) / gs;
        if (scale.Scales.Length < groups)
            throw new ArgumentException(
                $"scale.Scales length {scale.Scales.Length} insufficient for {groups} groups.",
                nameof(scale));
        int n = dst.Length;
        float[] scales = scale.Scales;
        for (int g = 0; g < groups; g++)
        {
            int start = g * gs;
            int end = Math.Min(start + gs, n);
            float s = scales[g];
            int i = start;
            if ((i & 1) != 0 && i < end)
            {
                dst[i] = Fp4E2M1.FromIndex((src[i >> 1].RawValue >> 4) & 0x0F) * s;
                i++;
            }
            int pairEnd = end - 1;
            for (; i < pairEnd; i += 2)
            {
                byte raw = src[i >> 1].RawValue;
                dst[i] = Fp4E2M1.FromIndex(raw & 0x0F) * s;
                dst[i + 1] = Fp4E2M1.FromIndex((raw >> 4) & 0x0F) * s;
            }
            if (i < end)
                dst[i] = Fp4E2M1.FromIndex(src[i >> 1].RawValue & 0x0F) * s;
        }
    }

    // ──────────── QAT: fake-quantize with straight-through estimator ────────────

    /// <summary>
    /// Fake-quantize forward: quantize + dequantize + write back to
    /// <paramref name="dst"/>. Used by quantization-aware training
    /// (QAT) where the forward pass sees a quantized approximation but
    /// the straight-through estimator (gradient identity through the
    /// fake-quant) lets backward flow the full-precision gradient.
    /// Caller is expected to wire the gradient itself (trivial — it's
    /// an identity copy).
    /// </summary>
    public static void FakeQuantizeInt4(
        ReadOnlySpan<float> src, Span<float> dst, int groupSize = 32)
    {
        // The inner Dequantize only fills dst.Length elements, so a
        // shorter dst silently truncates the QAT forward pass and hides
        // caller bugs. Fail fast so mismatched buffers surface immediately.
        if (dst.Length < src.Length)
            throw new ArgumentException(
                $"dst length {dst.Length} must be at least src length {src.Length} for fake-quant.",
                nameof(dst));
        int packedLen = (src.Length + 1) / 2;
        if (packedLen <= 256)
        {
            Span<PackedInt4> tmp = stackalloc PackedInt4[packedLen];
            var scale = QuantizeInt4(src, tmp, groupSize);
            DequantizeInt4(tmp, scale, dst.Slice(0, src.Length));
            return;
        }
        var rented = ArrayPool<PackedInt4>.Shared.Rent(packedLen);
        try
        {
            var tmp = rented.AsSpan(0, packedLen);
            var scale = QuantizeInt4(src, tmp, groupSize);
            DequantizeInt4(tmp, scale, dst.Slice(0, src.Length));
        }
        finally
        {
            ArrayPool<PackedInt4>.Shared.Return(rented);
        }
    }

    /// <summary>FP8-style fake-quantize for NF4.</summary>
    public static void FakeQuantizeNF4(
        ReadOnlySpan<float> src, Span<float> dst, int groupSize = 64)
    {
        if (dst.Length < src.Length)
            throw new ArgumentException(
                $"dst length {dst.Length} must be at least src length {src.Length} for fake-quant.",
                nameof(dst));
        int packedLen = (src.Length + 1) / 2;
        if (packedLen <= 256)
        {
            Span<PackedInt4> tmp = stackalloc PackedInt4[packedLen];
            var scale = QuantizeNF4(src, tmp, groupSize);
            DequantizeNF4(tmp, scale, dst.Slice(0, src.Length));
            return;
        }
        var rented = ArrayPool<PackedInt4>.Shared.Rent(packedLen);
        try
        {
            var tmp = rented.AsSpan(0, packedLen);
            var scale = QuantizeNF4(src, tmp, groupSize);
            DequantizeNF4(tmp, scale, dst.Slice(0, src.Length));
        }
        finally
        {
            ArrayPool<PackedInt4>.Shared.Return(rented);
        }
    }

    /// <summary>Fake-quantize for Int1 (BitNet's sign-STE).</summary>
    public static void FakeQuantizeInt1(
        ReadOnlySpan<float> src, Span<float> dst, int groupSize = 0)
    {
        if (dst.Length < src.Length)
            throw new ArgumentException(
                $"dst length {dst.Length} must be at least src length {src.Length} for fake-quant.",
                nameof(dst));
        int packedLen = (src.Length + 7) / 8;
        if (packedLen <= 256)
        {
            Span<PackedInt1> tmp = stackalloc PackedInt1[packedLen];
            var scale = QuantizeInt1(src, tmp, groupSize);
            DequantizeInt1(tmp, scale, dst.Slice(0, src.Length));
            return;
        }
        var rented = ArrayPool<PackedInt1>.Shared.Rent(packedLen);
        try
        {
            var tmp = rented.AsSpan(0, packedLen);
            var scale = QuantizeInt1(src, tmp, groupSize);
            DequantizeInt1(tmp, scale, dst.Slice(0, src.Length));
        }
        finally
        {
            ArrayPool<PackedInt1>.Shared.Return(rented);
        }
    }
}
