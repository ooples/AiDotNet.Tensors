// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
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

#if NET8_0_OR_GREATER
        if (Avx2.IsSupported && n > 0)
        {
            unsafe
            {
                var signMask = Vector256.Create(-0.0f);
                var absMask = Vector256.Create(0x7FFFFFFF).AsSingle();
                var halfVec = Vector256.Create(0.5f);
                var oneVec = Vector256.Create(1.0f);
                var minQ = Vector256.Create(-127);
                var maxQ = Vector256.Create(127);
                fixed (float* pSrc = src)
                fixed (sbyte* pDst = dst)
                {
                    for (int g = 0; g < groups; g++)
                    {
                        int start = g * groupSize;
                        int end = Math.Min(start + groupSize, n);
                        int len = end - start;

                        float maxAbs = 0f;
                        int i = start;
                        int simd8End = start + (len & ~7);
                        if (simd8End > start)
                        {
                            var vMax = Vector256<float>.Zero;
                            for (; i < simd8End; i += 8)
                            {
                                var v = Avx.And(Avx.LoadVector256(pSrc + i), absMask);
                                vMax = Avx.Max(vMax, v);
                            }
                            var hi = vMax.GetUpper();
                            var lo = vMax.GetLower();
                            var m128 = Sse.Max(lo, hi);
                            m128 = Sse.Max(m128, Sse.Shuffle(m128, m128, 0x4E));
                            m128 = Sse.Max(m128, Sse.Shuffle(m128, m128, 0xB1));
                            maxAbs = m128.ToScalar();
                        }
                        for (; i < end; i++)
                        {
                            float a = MathF.Abs(pSrc[i]);
                            if (a > maxAbs) maxAbs = a;
                        }

                        float scale = maxAbs / 127f;
                        if (scale == 0f) scale = 1f;
                        scales[g] = scale;
                        float invScale = 1f / scale;
                        var vInv = Vector256.Create(invScale);

                        i = start;
                        int simd32End = start + (len & ~31);
                        for (; i < simd32End; i += 32)
                        {
                            var q0 = RoundAwayFromZeroClamped(Avx.Multiply(Avx.LoadVector256(pSrc + i), vInv), signMask, absMask, halfVec, oneVec, minQ, maxQ);
                            var q1 = RoundAwayFromZeroClamped(Avx.Multiply(Avx.LoadVector256(pSrc + i + 8), vInv), signMask, absMask, halfVec, oneVec, minQ, maxQ);
                            var q2 = RoundAwayFromZeroClamped(Avx.Multiply(Avx.LoadVector256(pSrc + i + 16), vInv), signMask, absMask, halfVec, oneVec, minQ, maxQ);
                            var q3 = RoundAwayFromZeroClamped(Avx.Multiply(Avx.LoadVector256(pSrc + i + 24), vInv), signMask, absMask, halfVec, oneVec, minQ, maxQ);

                            // Pack 32 x int32 -> 32 x sbyte in-lane then fix AVX2 lane permute
                            var p01 = Avx2.PackSignedSaturate(q0, q1);
                            var p23 = Avx2.PackSignedSaturate(q2, q3);
                            p01 = Avx2.Permute4x64(p01.AsInt64(), 0xD8).AsInt16();
                            p23 = Avx2.Permute4x64(p23.AsInt64(), 0xD8).AsInt16();
                            var packed = Avx2.PackSignedSaturate(p01, p23);
                            packed = Avx2.Permute4x64(packed.AsInt64(), 0xD8).AsSByte();
                            Avx.Store(pDst + i, packed);
                        }
                        for (; i < end; i++)
                        {
                            int q = (int)MathF.Round(pSrc[i] * invScale, MidpointRounding.AwayFromZero);
                            if (q < -127) q = -127;
                            else if (q > 127) q = 127;
                            pDst[i] = (sbyte)q;
                        }
                    }
                }
            }
            return new QuantizationScale(scales, groupSize);
        }
#endif

        int vecWidth = Vector<float>.Count;
        ref float srcRef = ref MemoryMarshal.GetReference(src);
        for (int g = 0; g < groups; g++)
        {
            int start = g * groupSize;
            int end = Math.Min(start + groupSize, n);
            float maxAbs = 0f;
            int i = start;
            if (Vector.IsHardwareAccelerated && end - start >= vecWidth)
            {
                var vMax = Vector<float>.Zero;
                int simdEnd = start + ((end - start) - ((end - start) % vecWidth));
                for (; i < simdEnd; i += vecWidth)
                {
                    var v = Unsafe.ReadUnaligned<Vector<float>>(
                        ref Unsafe.As<float, byte>(ref Unsafe.Add(ref srcRef, i)));
                    vMax = Vector.Max(vMax, Vector.Abs(v));
                }
                for (int lane = 0; lane < vecWidth; lane++)
                    if (vMax[lane] > maxAbs) maxAbs = vMax[lane];
            }
            for (; i < end; i++)
            {
                float a = Math.Abs(Unsafe.Add(ref srcRef, i));
                if (a > maxAbs) maxAbs = a;
            }
            float scale = maxAbs / 127f;
            if (scale == 0f) scale = 1f;
            scales[g] = scale;
            float invScale = 1f / scale;
            for (i = start; i < end; i++)
            {
#if NET5_0_OR_GREATER
                int q = (int)MathF.Round(Unsafe.Add(ref srcRef, i) * invScale, MidpointRounding.AwayFromZero);
#else
                int q = (int)Math.Round(Unsafe.Add(ref srcRef, i) * invScale, MidpointRounding.AwayFromZero);
#endif
                if (q < -127) q = -127;
                else if (q > 127) q = 127;
                dst[i] = (sbyte)q;
            }
        }
        return new QuantizationScale(scales, groupSize);
    }

#if NET8_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> RoundAwayFromZeroClamped(
        Vector256<float> x,
        Vector256<float> signMask,
        Vector256<float> absMask,
        Vector256<float> halfVec,
        Vector256<float> oneVec,
        Vector256<int> minQ,
        Vector256<int> maxQ)
    {
        var absX = Avx.And(x, absMask);
        var trunc = Avx.Floor(absX);
        var frac = Avx.Subtract(absX, trunc);
        var bump = Avx.And(Avx.CompareGreaterThanOrEqual(frac, halfVec), oneVec);
        var roundedAbs = Avx.Add(trunc, bump);
        var signed = Avx.Or(roundedAbs, Avx.And(x, signMask));
        var qi = Avx.ConvertToVector256Int32WithTruncation(signed);
        return Avx2.Min(Avx2.Max(qi, minQ), maxQ);
    }
#endif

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
