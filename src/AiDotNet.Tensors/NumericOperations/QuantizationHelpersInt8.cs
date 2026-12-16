// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
#if NET8_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.NumericOperations;

/// <summary>
/// int8 symmetric per-group quantization. Companion to the int4 / int2 /
/// int3 / NF4 / FP4 paths in <see cref="QuantizationHelpers"/>; matches
/// the GGUF Q8_0 layout (block of 32 with one float scale per block).
/// </summary>
public static class QuantizationHelpersInt8
{
    /// <summary>Quantize a float span to int8 with per-group symmetric
    /// scales. Default group size of 32 matches llama.cpp Q8_0.</summary>
    public static QuantizationScale QuantizeInt8(
        ReadOnlySpan<float> src, Span<sbyte> dst, int groupSize = 32)
    {
        if (dst.Length != src.Length)
            throw new ArgumentException($"dst.Length {dst.Length} must equal src.Length {src.Length} for int8.");
        if (groupSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(groupSize), "groupSize must be > 0.");
        int n = src.Length;
        int groups = (n + groupSize - 1) / groupSize;
        var scales = new float[groups];

        for (int g = 0; g < groups; g++)
        {
            int start = g * groupSize;
            int end = Math.Min(start + groupSize, n);
            float maxAbs = 0f;
            for (int i = start; i < end; i++)
            {
                float a = Math.Abs(src[i]);
                if (a > maxAbs) maxAbs = a;
            }
            // sbyte range is [-128, 127]; clamp denominator to 127 so
            // the maxAbs element maps to ±127.
            float scale = maxAbs / 127f;
            if (scale == 0f) scale = 1f; // avoid div-by-zero on all-zero group
            scales[g] = scale;
            float invScale = 1f / scale;
            for (int i = start; i < end; i++)
            {
                // GGUF Q8_0 / llama.cpp use roundf (round-half-AWAY-from-zero),
                // not Math.Round's default banker's-rounding. Mismatch here
                // would produce off-by-one quant indices vs the reference
                // and break GGUF interop on edge values like 0.5.
                int q = (int)Math.Round(src[i] * invScale, MidpointRounding.AwayFromZero);
                if (q < -127) q = -127;
                if (q > 127) q = 127;
                dst[i] = (sbyte)q;
            }
        }
        return new QuantizationScale(scales, groupSize);
    }

    /// <summary>Inverse of <see cref="QuantizeInt8"/>.</summary>
    public static void DequantizeInt8(
        ReadOnlySpan<sbyte> src, QuantizationScale scale, Span<float> dst)
    {
        if (scale is null) throw new ArgumentNullException(nameof(scale));
        // Symmetric-only contract — asymmetric requires a separate kernel.
        if (scale.ZeroPoints.Length != 0)
            throw new NotSupportedException(
                "DequantizeInt8 supports symmetric quantization only (ZeroPoints must be empty).");
        if (dst.Length != src.Length)
            throw new ArgumentException($"dst.Length {dst.Length} must equal src.Length {src.Length}.");
        // Empty-input guard: with src.Length == 0 and scale.GroupSize <= 0,
        // the group derivation below would divide by zero.
        if (src.Length == 0)
        {
            if (scale.Scales.Length > 1)
                throw new ArgumentException(
                    $"scale.Scales.Length {scale.Scales.Length} must be 0 or 1 when src is empty.",
                    nameof(scale));
            return;
        }
        int groupSize = scale.GroupSize <= 0 ? src.Length : scale.GroupSize;
        int groups = (src.Length + groupSize - 1) / groupSize;
        if (scale.Scales.Length != groups)
            throw new ArgumentException(
                $"scale.Scales.Length {scale.Scales.Length} must match group count {groups} (n={src.Length}, group={groupSize}).");

        float[] scales = scale.Scales;
#if NET8_0_OR_GREATER
        if (Avx2.IsSupported)
        {
            unsafe
            {
                fixed (sbyte* pSrc = src)
                fixed (float* pDst = dst)
                {
                    for (int g = 0; g < groups; g++)
                    {
                        int start = g * groupSize;
                        int end = Math.Min(start + groupSize, src.Length);
                        float s = scales[g];
                        var vScale = Vector256.Create(s);
                        int i = start;
                        int simd32End = start + ((end - start) & ~31);
                        for (; i < simd32End; i += 32)
                        {
                            var s0 = Sse2.LoadVector128(pSrc + i);
                            var s1 = Sse2.LoadVector128(pSrc + i + 16);
                            var wf0 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(s0));
                            var wf1 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(s0, 8)));
                            var wf2 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(s1));
                            var wf3 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(s1, 8)));
                            Avx.Store(pDst + i, Avx.Multiply(wf0, vScale));
                            Avx.Store(pDst + i + 8, Avx.Multiply(wf1, vScale));
                            Avx.Store(pDst + i + 16, Avx.Multiply(wf2, vScale));
                            Avx.Store(pDst + i + 24, Avx.Multiply(wf3, vScale));
                        }
                        int simd8End = start + ((end - start) & ~7);
                        for (; i < simd8End; i += 8)
                        {
                            var s8 = Vector128.CreateScalarUnsafe(*(long*)(pSrc + i)).AsSByte();
                            var wf = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(s8));
                            Avx.Store(pDst + i, Avx.Multiply(wf, vScale));
                        }
                        for (; i < end; i++)
                            pDst[i] = pSrc[i] * s;
                    }
                }
            }
            return;
        }
#endif
        for (int g = 0; g < groups; g++)
        {
            int start = g * groupSize;
            int end = Math.Min(start + groupSize, src.Length);
            float s = scales[g];
            for (int i = start; i < end; i++) dst[i] = src[i] * s;
        }
    }
}
