using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NET5_0_OR_GREATER
using System;
using System.Buffers;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// Fused dequantize-matmul kernels for int8 (Q8_0) and int4 (Q4_0)
/// quantized weights. Issue #276 sub-feature 3 closes the inference-
/// throughput gap: instead of dequantizing the entire weight matrix into
/// a temporary float buffer and calling a float matmul, the inner loop
/// folds dequant into the per-tile multiply-accumulate so the int8/int4
/// payload streams through cache once and produces float outputs
/// directly.
///
/// <para>Kernel layout matches llama.cpp Q8_0 / Q4_0:
/// <list type="bullet">
///   <item><b>Q8_0</b>: 32 sbyte values per group with one float scale.
///   AVX2 path streams row-major across N (unit-stride weight and output
///   loads), widening 32 sbytes/iter via VPMOVSXBD + VCVTDQ2PS + VFMADD.</item>
///   <item><b>Q4_0</b>: 32 int4 values packed two-per-byte with one float
///   scale. AVX2 unpacks 16 bytes (32 nibbles) on the fly in registers
///   with zero heap allocation.</item>
/// </list></para>
///
/// <para>Numerical contract: identical to dequantize-then-matmul to within
/// the FP32 round-off accumulated across the K dimension.</para>
/// </summary>
public static class FusedDequantMatmulKernels
{
    /// <summary>
    /// Fused Q8_0 matmul: <c>C[M,N] = activations[M,K] · weights[K,N]</c>
    /// where weights are int8-quantized per <see cref="QuantizationHelpers"/>.
    /// Output is float (activations are float; weights dequant on the fly).
    /// </summary>
    [MethodImpl(Hot)]
    public static unsafe void Q8MatMul(
        ReadOnlySpan<float> activations,
        ReadOnlySpan<sbyte> weightsInt8,
        QuantizationScale weightsScale,
        Span<float> output,
        int m, int k, int n)
    {
        if (weightsScale is null) throw new ArgumentNullException(nameof(weightsScale));
        if (m < 0 || k < 0 || n < 0)
            throw new ArgumentException($"shapes must be non-negative; got m={m}, k={k}, n={n}");
        long actCount = (long)m * k;
        long weightCount = (long)k * n;
        long outCount = (long)m * n;
        if (activations.Length != actCount)
            throw new ArgumentException($"activations length {activations.Length} != m*k {actCount}");
        if (weightsInt8.Length != weightCount)
            throw new ArgumentException($"weights length {weightsInt8.Length} != k*n {weightCount}");
        if (output.Length != outCount)
            throw new ArgumentException($"output length {output.Length} != m*n {outCount}");
        if (weightsScale.ZeroPoints.Length != 0)
            throw new NotSupportedException(
                "Q8MatMul currently supports symmetric quantization only. " +
                "Asymmetric (non-empty ZeroPoints) requires a separate kernel.");
        if (m == 0 || k == 0 || n == 0)
        {
            output.Clear();
            return;
        }

        // QuantizationHelpersInt8.QuantizeInt8 emits scales over consecutive
        // groups of the FLATTENED row-major weight buffer (flat index = kk * n + j).
        int totalElements = checked((int)weightCount);
        int groupSize = weightsScale.GroupSize <= 0 ? totalElements : weightsScale.GroupSize;
        int totalGroups = 1 + (totalElements - 1) / groupSize;
        int expectedScaleCount = weightsScale.Scales.Length == 1 ? 1 : totalGroups;
        if (weightsScale.Scales.Length != expectedScaleCount)
            throw new ArgumentException(
                $"Scales length {weightsScale.Scales.Length} must be 1 (per-tensor) or {totalGroups} " +
                $"(groups over flat k*n with groupSize={groupSize}).");
        bool perTensor = weightsScale.Scales.Length == 1;
        float[] scales = weightsScale.Scales;

        // Preserve overlapping activation/output spans (e.g. in-place 1x1 product) by copying activations first.
        float[]? rentedAct = null;
        if (activations.Overlaps(output))
        {
            rentedAct = ArrayPool<float>.Shared.Rent(activations.Length);
            activations.CopyTo(rentedAct);
            activations = rentedAct.AsSpan(0, activations.Length);
        }

        try
        {
            output.Clear();

            fixed (float* pAct = activations)
            fixed (sbyte* pW = weightsInt8)
            fixed (float* pOut = output)
            {
                if (perTensor)
                {
                    float perTensorScale = scales[0];
                    for (int i = 0; i < m; i++)
                    {
                        float* actRow = pAct + i * k;
                        float* outRow = pOut + i * n;
                        for (int kk = 0; kk < k; kk++)
                        {
                            AxpyInt8Row(actRow[kk], perTensorScale, pW + kk * n, outRow, n);
                        }
                    }
                    return;
                }

                // Per-group path: flip loop order to i -> kk -> j so both weightsInt8[kk*n + j]
                // and output[i*n + j] stream contiguously (unit stride), and each contiguous
                // group segment shares a single scale with zero per-element integer division.
                for (int i = 0; i < m; i++)
                {
                    float* actRow = pAct + i * k;
                    float* outRow = pOut + i * n;
                    for (int kk = 0; kk < k; kk++)
                    {
                        float aVal = actRow[kk];
                        int rowFlatStart = kk * n;
                        int g = rowFlatStart / groupSize;
                        int gRem = groupSize - (rowFlatStart % groupSize);
                        int j = 0;
                        while (j < n)
                        {
                            int segLen = Math.Min(n - j, gRem);
                            AxpyInt8Row(aVal, scales[g], pW + rowFlatStart + j, outRow + j, segLen);
                            j += segLen;
                            g++;
                            gRem = groupSize;
                        }
                    }
                }
            }
        }
        finally
        {
            if (rentedAct is not null)
                ArrayPool<float>.Shared.Return(rentedAct);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void AxpyInt8Row(float aVal, float scale, [AiDotNet.Tensors.Helpers.ReadOnlyOperand] sbyte* wRow, float* outRow, int len)
    {
        if (len <= 0) return;
        float aScale = aVal * scale;
        // Preserve exact aVal * (w * scale) semantics if aVal * scale overflows/underflows
        // (e.g. huge aVal * scale with zero weights must yield 0, not Inf * 0 = NaN).
        // Reassociating to (aVal * scale) * w, or skipping a zero activation, is exact-enough only while every
        // dequantized weight w * scale is finite (|w| <= 128 for int8); otherwise keep aVal * (w * scale), which
        // yields the Inf/NaN the unfused product does.
        bool weightScaleFinite = Math.Abs(scale) <= float.MaxValue / 128f;
        bool safeFusedScale = weightScaleFinite && aScale != 0f && !float.IsInfinity(aScale) && !float.IsNaN(aScale);
        if (aVal == 0f && weightScaleFinite) return;
        int j = 0;
        if (Avx2.IsSupported && len >= 8)
        {
            if (safeFusedScale)
            {
                var vAS = Vector256.Create(aScale);
                if (Fma.IsSupported)
                {
                    int simd32 = len & ~31;
                    for (; j < simd32; j += 32)
                    {
                        var s0 = Sse2.LoadVector128(wRow + j);
                        var s1 = Sse2.LoadVector128(wRow + j + 16);
                        var wf0 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(s0));
                        var wf1 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(s0, 8)));
                        var wf2 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(s1));
                        var wf3 = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(s1, 8)));
                        Avx.Store(outRow + j, Fma.MultiplyAdd(vAS, wf0, Avx.LoadVector256(outRow + j)));
                        Avx.Store(outRow + j + 8, Fma.MultiplyAdd(vAS, wf1, Avx.LoadVector256(outRow + j + 8)));
                        Avx.Store(outRow + j + 16, Fma.MultiplyAdd(vAS, wf2, Avx.LoadVector256(outRow + j + 16)));
                        Avx.Store(outRow + j + 24, Fma.MultiplyAdd(vAS, wf3, Avx.LoadVector256(outRow + j + 24)));
                    }
                    int simd8 = len & ~7;
                    for (; j < simd8; j += 8)
                    {
                        var s8 = Vector128.CreateScalarUnsafe(*(long*)(wRow + j)).AsSByte();
                        var wf = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(s8));
                        Avx.Store(outRow + j, Fma.MultiplyAdd(vAS, wf, Avx.LoadVector256(outRow + j)));
                    }
                }
                else
                {
                    int simd8 = len & ~7;
                    for (; j < simd8; j += 8)
                    {
                        var s8 = Vector128.CreateScalarUnsafe(*(long*)(wRow + j)).AsSByte();
                        var wf = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(s8));
                        Avx.Store(outRow + j, Avx.Add(Avx.LoadVector256(outRow + j), Avx.Multiply(vAS, wf)));
                    }
                }
            }
            else
            {
                var vA = Vector256.Create(aVal);
                var vS = Vector256.Create(scale);
                int simd8 = len & ~7;
                for (; j < simd8; j += 8)
                {
                    var s8 = Vector128.CreateScalarUnsafe(*(long*)(wRow + j)).AsSByte();
                    var wf = Avx.Multiply(Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(s8)), vS);
                    Avx.Store(outRow + j, Avx.Add(Avx.LoadVector256(outRow + j), Avx.Multiply(vA, wf)));
                }
            }
        }
        if (safeFusedScale)
        {
            for (; j < len; j++)
                outRow[j] += aScale * wRow[j];
        }
        else
        {
            for (; j < len; j++)
                outRow[j] += aVal * (wRow[j] * scale);
        }
    }

    /// <summary>
    /// Fused Q4_0 matmul. int4 weights are unpacked from a byte-packed
    /// payload (two int4 values per byte: lower nibble first, sign-extend
    /// to int8) on the fly in SIMD registers with zero heap allocation.
    /// </summary>
    [MethodImpl(Hot)]
    public static unsafe void Q4MatMul(
        ReadOnlySpan<float> activations,
        ReadOnlySpan<PackedInt4> weightsInt4,
        QuantizationScale weightsScale,
        Span<float> output,
        int m, int k, int n)
    {
        if (weightsScale is null) throw new ArgumentNullException(nameof(weightsScale));
        if (m < 0 || k < 0 || n < 0)
            throw new ArgumentException($"shapes must be non-negative; got m={m}, k={k}, n={n}");
        long actCount = (long)m * k;
        long weightCount = (long)k * n;
        long expectedPackedLen = (weightCount + 1L) / 2L;
        long outCount = (long)m * n;
        if (activations.Length != actCount)
            throw new ArgumentException($"activations length {activations.Length} != m*k {actCount}");
        if (weightsInt4.Length != expectedPackedLen)
            throw new ArgumentException($"weightsInt4 length {weightsInt4.Length} != ceil(k*n/2) {expectedPackedLen}");
        if (output.Length != outCount)
            throw new ArgumentException($"output length {output.Length} != m*n {outCount}");
        if (weightsScale.ZeroPoints.Length != 0)
            throw new NotSupportedException(
                "Q4MatMul currently supports symmetric quantization only.");
        if (m == 0 || k == 0 || n == 0)
        {
            output.Clear();
            return;
        }

        int totalElements = checked((int)weightCount);
        int groupSize = weightsScale.GroupSize <= 0 ? totalElements : weightsScale.GroupSize;
        int totalGroups = 1 + (totalElements - 1) / groupSize;
        int expectedScaleCount = weightsScale.Scales.Length == 1 ? 1 : totalGroups;
        if (weightsScale.Scales.Length != expectedScaleCount)
            throw new ArgumentException(
                $"Scales length {weightsScale.Scales.Length} must be 1 (per-tensor) or {totalGroups} " +
                $"(groups over flat k*n with groupSize={groupSize}).");
        bool perTensor = weightsScale.Scales.Length == 1;
        float[] scales = weightsScale.Scales;

        float[]? rentedAct = null;
        if (activations.Overlaps(output))
        {
            rentedAct = ArrayPool<float>.Shared.Rent(activations.Length);
            activations.CopyTo(rentedAct);
            activations = rentedAct.AsSpan(0, activations.Length);
        }

        try
        {
            output.Clear();

            fixed (float* pAct = activations)
            fixed (PackedInt4* pWPacked = weightsInt4)
            fixed (float* pOut = output)
            {
                byte* pWBytes = (byte*)pWPacked;
                if (perTensor)
                {
                    float perTensorScale = scales[0];
                    for (int i = 0; i < m; i++)
                    {
                        float* actRow = pAct + i * k;
                        float* outRow = pOut + i * n;
                        for (int kk = 0; kk < k; kk++)
                        {
                            AxpyInt4Segment(actRow[kk], perTensorScale, pWBytes, kk * n, outRow, n);
                        }
                    }
                    return;
                }

                for (int i = 0; i < m; i++)
                {
                    float* actRow = pAct + i * k;
                    float* outRow = pOut + i * n;
                    for (int kk = 0; kk < k; kk++)
                    {
                        float aVal = actRow[kk];
                        int rowFlatStart = kk * n;
                        int g = rowFlatStart / groupSize;
                        int gRem = groupSize - (rowFlatStart % groupSize);
                        int j = 0;
                        while (j < n)
                        {
                            int segLen = Math.Min(n - j, gRem);
                            AxpyInt4Segment(aVal, scales[g], pWBytes, rowFlatStart + j, outRow + j, segLen);
                            j += segLen;
                            g++;
                            gRem = groupSize;
                        }
                    }
                }
            }
        }
        finally
        {
            if (rentedAct is not null)
                ArrayPool<float>.Shared.Return(rentedAct);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    private static unsafe void AxpyInt4Segment(float aVal, float scale, [AiDotNet.Tensors.Helpers.ReadOnlyOperand] byte* packedBase, int flatStart, float* outPtr, int len)
    {
        if (len <= 0) return;
        float aScale = aVal * scale;
        // Reassociating to (aVal * scale) * w, or skipping a zero activation, is exact-enough only while every
        // dequantized weight w * scale is finite (|w| <= 8 for int4); otherwise keep aVal * (w * scale), which
        // yields the Inf/NaN the unfused product does.
        bool weightScaleFinite = Math.Abs(scale) <= float.MaxValue / 8f;
        bool safeFusedScale = weightScaleFinite && aScale != 0f && !float.IsInfinity(aScale) && !float.IsNaN(aScale);
        if (aVal == 0f && weightScaleFinite) return;

        // Align flatStart to an even nibble boundary so each byte holds two consecutive elements.
        if ((flatStart & 1) != 0)
        {
            int hi = (packedBase[flatStart >> 1] >> 4) & 0x0F;
            int signedVal = (hi ^ 8) - 8;
            outPtr[0] += safeFusedScale ? aScale * signedVal : aVal * (signedVal * scale);
            flatStart++;
            outPtr++;
            len--;
        }

        int j = 0;
        byte* pBytes = packedBase + (flatStart >> 1);
        if (Avx2.IsSupported && len >= 32 && safeFusedScale)
        {
            var vAS = Vector256.Create(aScale);
            var mask0F = Vector128.Create((byte)0x0F);
            var v8 = Vector128.Create((byte)8);
            int simd32 = len & ~31;
            if (Fma.IsSupported)
            {
                for (; j < simd32; j += 32, pBytes += 16)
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

                    Avx.Store(outPtr + j, Fma.MultiplyAdd(vAS, wf0, Avx.LoadVector256(outPtr + j)));
                    Avx.Store(outPtr + j + 8, Fma.MultiplyAdd(vAS, wf1, Avx.LoadVector256(outPtr + j + 8)));
                    Avx.Store(outPtr + j + 16, Fma.MultiplyAdd(vAS, wf2, Avx.LoadVector256(outPtr + j + 16)));
                    Avx.Store(outPtr + j + 24, Fma.MultiplyAdd(vAS, wf3, Avx.LoadVector256(outPtr + j + 24)));
                }
            }
            else
            {
                for (; j < simd32; j += 32, pBytes += 16)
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

                    Avx.Store(outPtr + j, Avx.Add(Avx.LoadVector256(outPtr + j), Avx.Multiply(vAS, wf0)));
                    Avx.Store(outPtr + j + 8, Avx.Add(Avx.LoadVector256(outPtr + j + 8), Avx.Multiply(vAS, wf1)));
                    Avx.Store(outPtr + j + 16, Avx.Add(Avx.LoadVector256(outPtr + j + 16), Avx.Multiply(vAS, wf2)));
                    Avx.Store(outPtr + j + 24, Avx.Add(Avx.LoadVector256(outPtr + j + 24), Avx.Multiply(vAS, wf3)));
                }
            }
        }

        // Scalar tail (2 elements per byte, then optional final odd element)
        if (safeFusedScale)
        {
            for (; j + 1 < len; j += 2, pBytes++)
            {
                byte b = *pBytes;
                int loVal = ((b & 0x0F) ^ 8) - 8;
                int hiVal = (((b >> 4) & 0x0F) ^ 8) - 8;
                outPtr[j] += aScale * loVal;
                outPtr[j + 1] += aScale * hiVal;
            }
            if (j < len)
            {
                int loVal = ((*pBytes & 0x0F) ^ 8) - 8;
                outPtr[j] += aScale * loVal;
            }
        }
        else
        {
            for (; j + 1 < len; j += 2, pBytes++)
            {
                byte b = *pBytes;
                int loVal = ((b & 0x0F) ^ 8) - 8;
                int hiVal = (((b >> 4) & 0x0F) ^ 8) - 8;
                outPtr[j] += aVal * (loVal * scale);
                outPtr[j + 1] += aVal * (hiVal * scale);
            }
            if (j < len)
            {
                int loVal = ((*pBytes & 0x0F) ^ 8) - 8;
                outPtr[j] += aVal * (loVal * scale);
            }
        }
    }
}
#endif
