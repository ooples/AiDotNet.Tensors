// Copyright (c) CrowdTrainer LLC. All rights reserved.
//
// int4-NATIVE VNNI GEMM (Phase A / #1622, L5a compute rung).
//
// SgemmWithInt4GroupScaled (the sibling file) keeps the activation in fp32 and only the WEIGHT
// int4 — accurate but the compute is fp32-rate. This kernel additionally quantizes the activation
// to uint8 per row and runs the matmul as a u8×s8 integer dot via VPDPBUSD (AVX-VNNI), the same
// machinery the int8 path uses, so quantized GEMM runs at int8 throughput (2-4x fp32). The weight
// stays 4-bit in memory (unpacked to int8 per element in the supplied buffer); group-quant means
// one fp32 scale per `groupSize` block, so the int32 accumulation + dequant is done PER GROUP:
//   c[i,j] = Σ_g (Σ_{p∈g} u8[i,p]·w8[j,p]  −  128·Σ_{p∈g} w8[j,p]) · actScale[i] · groupScale[g]
// The −128·Σw term removes the uint8 zero-point (u8 = s8 + 128), identical to the int8 path's
// bRowSum correction but evaluated per group. N-parallel (partitions output features), so batch=1
// saturates all cores. Both runs of a self-relative test quantize identically, so the activation
// quantization is invisible to the assertions.
//
// #1622 K1/K2: the same integer math also runs on AVX2 (32 lanes) and AVX-512BW (64 lanes) through
// VPMADDUBSW + VPMADDWD, which cannot saturate with int4 weights, so hosts without AVX-VNNI (the
// AVX2-only CI runners, and net8.0 everywhere) get integer-rate int4 instead of the fp32 fallback.

using System;
using System.Buffers;
using System.Runtime.CompilerServices;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif
using AiDotNet.Tensors.Helpers;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines.Simd;

internal static partial class SimdGemm
{
    /// <summary>
    /// True when the int4-native VNNI path can run (AVX-VNNI present).
    /// Gated NET9_0_OR_GREATER (not NET8): <see cref="AvxVnni"/> is
    /// <c>[RequiresPreviewFeatures]</c> on net8.0 (CA2252) and only stable from
    /// .NET 9.
    /// </summary>
    internal static bool Int4VnniAvailable =>
#if NET9_0_OR_GREATER
        AvxVnni.IsSupported;
#else
        false;
#endif

    /// <summary>
    /// True when the AVX-512BW integer path can run: 64 lanes of <c>VPMADDUBSW</c> + <c>VPMADDWD</c> per step, the
    /// AVX-512 rung for hosts without AVX-VNNI (Skylake-SP, Cascade Lake and Ice Lake servers, Zen 4). .NET 10 exposes
    /// no 512-bit <c>VPDPBUSD</c> (AVX512_VNNI) intrinsic, so this two-instruction form is the 512-bit integer dot
    /// product managed code can issue. With int4 weights it cannot saturate (see <see cref="Int4IntegerPath"/>).
    /// </summary>
    internal static bool Int4Avx512BWAvailable =>
#if NET8_0_OR_GREATER
        Avx512BW.IsSupported;
#else
        false;
#endif

    /// <summary>
    /// True when the AVX2 integer path can run: 32 lanes of <c>VPMADDUBSW</c> + <c>VPMADDWD</c> per step, the integer
    /// rung for AVX2-only hosts (Zen 2/3, Haswell to Coffee Lake), which previously fell back to the fp32 weight-only
    /// kernel.
    /// </summary>
    internal static bool Int4Avx2Available =>
#if NET8_0_OR_GREATER
        Avx2.IsSupported;
#else
        false;
#endif

    /// <summary>
    /// The inner-loop instruction set of the activation-quantized int4 GEMM. Every path computes the same exact int32
    /// per-group dot product and weight sum, so their outputs are bit-identical. <c>VPMADDUBSW</c> forms
    /// <c>u8·s8 + u8·s8</c> in int16 with saturation, but an int4 weight lies in [-8, 7], so a pair is at most
    /// 2·255·8 = 4080 in magnitude and never saturates.
    /// </summary>
    internal enum Int4IntegerPath
    {
        /// <summary>Scalar integer loop (every target).</summary>
        Scalar,
        /// <summary>AVX2 <c>VPMADDUBSW</c> + <c>VPMADDWD</c>, 32 lanes.</summary>
        Avx2,
        /// <summary>AVX-512BW <c>VPMADDUBSW</c> + <c>VPMADDWD</c>, 64 lanes.</summary>
        Avx512BW,
        /// <summary>AVX-VNNI <c>VPDPBUSD</c>, 32 lanes.</summary>
        AvxVnni,
    }

    /// <summary>Whether <paramref name="path"/> can run on this host and target framework.</summary>
    internal static bool IsInt4IntegerPathSupported(Int4IntegerPath path) => path switch
    {
        Int4IntegerPath.Scalar => true,
        Int4IntegerPath.Avx2 => Int4Avx2Available,
        Int4IntegerPath.Avx512BW => Int4Avx512BWAvailable,
        Int4IntegerPath.AvxVnni => Int4VnniAvailable,
        _ => false,
    };

    /// <summary>
    /// The fastest integer path this host supports: AVX-VNNI, then AVX-512BW, then AVX2;
    /// <see cref="Int4IntegerPath.Scalar"/> when none is present.
    /// </summary>
    internal static Int4IntegerPath BestInt4IntegerPath =>
        Int4VnniAvailable ? Int4IntegerPath.AvxVnni
        : Int4Avx512BWAvailable ? Int4IntegerPath.Avx512BW
        : Int4Avx2Available ? Int4IntegerPath.Avx2
        : Int4IntegerPath.Scalar;

    /// <summary>
    /// Routes an int4 group-scaled weight-only GEMM to the activation-quantized integer kernel when the host has a SIMD
    /// integer dot product (AVX-VNNI, AVX-512BW or AVX2; integer throughput at the cost of int8 activation rounding),
    /// otherwise to the fp32 weight-only path (exact activation, dequantized int4 weight). The int4 route is only
    /// reached for weights a model deliberately stored int4 (foundation-scale), so the activation rounding is already
    /// opted into. Activations holding NaN or an infinity take the fp32 path: rounding them to uint8 would turn them
    /// into finite codes and the output would hide the NaN, where the fp32 path propagates it as IEEE arithmetic does.
    /// </summary>
    internal static void SgemmWithInt4GroupScaledDispatch(
        [ReadOnlyOperand] float[] a, sbyte[] wData, float[] groupScales, int groupSize, float[] c, int m, int k, int n)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        var path = BestInt4IntegerPath;
        if (path != Int4IntegerPath.Scalar && m > 0 && k > 0
            && !ContainsNonFinite(a, (int)Math.Min(a.Length, (long)m * k)))
            SgemmWithInt4GroupScaledInteger(a, wData, groupScales, groupSize, c, m, k, n, path);
        else
            SgemmWithInt4GroupScaled(a, wData, groupScales, groupSize, c, m, k, n);
    }

    /// <summary>
    /// True when <c>a[0..length)</c> holds a NaN or an infinity. <c>x - x</c> is 0 for every finite <c>x</c> and NaN
    /// otherwise, so the running sum of those differences turns NaN exactly when some element is not finite.
    /// </summary>
    internal static bool ContainsNonFinite([ReadOnlyOperand] float[] a, int length)
    {
        int i = 0;
        if (System.Numerics.Vector.IsHardwareAccelerated)
        {
            int width = System.Numerics.Vector<float>.Count;
            var acc = System.Numerics.Vector<float>.Zero;
            for (; i <= length - width; i += width)
            {
                var x = new System.Numerics.Vector<float>(a, i);
                acc += x - x;
            }
            for (int lane = 0; lane < width; lane++)
                if (float.IsNaN(acc[lane])) return true;
        }
        for (; i < length; i++)
        {
            if (float.IsNaN(a[i]) || float.IsInfinity(a[i])) return true;
        }
        return false;
    }

    /// <summary>
    /// Activation-rounded int4 weight-only GEMM on the best integer path (<see cref="BestInt4IntegerPath"/>):
    /// <c>C[m,n] = A[m,k] · Wᵀ</c> with <c>W[n,k]</c> supplied as sign-extended int4 (<paramref name="wData"/>) +
    /// per-group fp32 scales (<paramref name="groupScales"/>), with per-group dequant. Output is overwritten.
    /// </summary>
    [MethodImpl(Hot)]
    internal static void SgemmWithInt4GroupScaledVnni(
        [ReadOnlyOperand] float[] a,
        sbyte[] wData, float[] groupScales, int groupSize,
        float[] c,
        int m, int k, int n)
        => SgemmWithInt4GroupScaledInteger(a, wData, groupScales, groupSize, c, m, k, n, BestInt4IntegerPath);

    /// <summary>
    /// <see cref="SgemmWithInt4GroupScaledVnni"/> on a chosen <paramref name="path"/>, so tests and benchmarks can run
    /// each instruction set against the scalar one on the same host.
    /// </summary>
    /// <exception cref="PlatformNotSupportedException">The host cannot run <paramref name="path"/>.</exception>
    [MethodImpl(Hot)]
    internal static void SgemmWithInt4GroupScaledInteger(
        [ReadOnlyOperand] float[] a,
        sbyte[] wData, float[] groupScales, int groupSize,
        float[] c,
        int m, int k, int n,
        Int4IntegerPath path)
    {
        if (a is null) throw new ArgumentNullException(nameof(a));
        if (wData is null) throw new ArgumentNullException(nameof(wData));
        if (groupScales is null) throw new ArgumentNullException(nameof(groupScales));
        if (c is null) throw new ArgumentNullException(nameof(c));
        if (!IsInt4IntegerPathSupported(path))
            throw new PlatformNotSupportedException($"The int4 integer path {path} is not supported on this host.");
        if (m <= 0 || n <= 0) return;
        if (k <= 0) { Array.Clear(c, 0, Math.Min(c.Length, m * n)); return; }
        if (groupSize <= 0) throw new ArgumentOutOfRangeException(nameof(groupSize));
        if (wData.Length < (long)n * k) throw new ArgumentException("wData.Length must be >= n*k", nameof(wData));
        if (a.Length < (long)m * k) throw new ArgumentException("a.Length must be >= m*k", nameof(a));
        if (c.Length < (long)m * n) throw new ArgumentException("c.Length must be >= m*n", nameof(c));

        // Activations → uint8 per row (dynamic), reusing the int8 path's helper.
        int actLen = m * k;
        var aU8 = ArrayPool<byte>.Shared.Rent(actLen);
        var actScale = ArrayPool<float>.Shared.Rent(m);
        try
        {
            Int8Quantizer.QuantizeActivationsPerRowToUint8(a, m, k, aU8.AsSpan(0, actLen), actScale.AsSpan(0, m));

            int cores = Math.Max(1, CpuParallelSettings.MaxDegreeOfParallelism);
            int numChunks = Math.Max(1, Math.Min(n, cores * 4));
            int perChunk = (n + numChunks - 1) / numChunks;

            CpuParallelSettings.LightweightParallel(numChunks, [MethodImpl(Hot)] (chunk) =>
            {
                int j0 = chunk * perChunk;
                if (j0 >= n) return;
                int j1 = Math.Min(j0 + perChunk, n);
                for (int j = j0; j < j1; j++)
                    ComputeColumn(aU8, actScale, wData, groupScales, groupSize, c, m, k, n, j, path);
            });
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(aU8);
            ArrayPool<float>.Shared.Return(actScale);
        }
    }

    [MethodImpl(Hot)]
    private static void ComputeColumn(
        byte[] aU8, float[] actScale, sbyte[] wData, float[] groupScales, int groupSize,
        float[] c, int m, int k, int n, int j, Int4IntegerPath path)
    {
        long wBase = (long)j * k;
        for (int i = 0; i < m; i++)
        {
            long aBase = (long)i * k;
            double acc = 0.0;
            int p = 0;
            while (p < k)
            {
                long flat = wBase + p;
                int g = (int)(flat / groupSize);
                // Length of the run that stays inside BOTH this row's remaining k and group g.
                int runToGroupEnd = (int)((long)(g + 1) * groupSize - flat);
                int len = Math.Min(runToGroupEnd, k - p);

                int dot = Int4RunDot(aU8, (int)(aBase + p), wData, (int)(wBase + p), len, path, out int wsum);
                int signed = dot - 128 * wsum;          // remove uint8 zero-point (u8 = s8 + 128)
                acc += signed * (double)groupScales[g]; // per-group weight scale
                p += len;
            }
            c[(long)i * n + j] = (float)(acc * actScale[i]); // per-row activation scale
        }
    }

    /// <summary>
    /// The exact integer dot product <c>Σ u8·w</c> and weight sum <c>Σ w</c> of one run of <paramref name="len"/>
    /// elements. The SIMD paths cover the run in 64- or 32-lane steps and the scalar loop finishes the remainder; every
    /// path produces the same integers.
    /// </summary>
    [MethodImpl(Hot)]
    private static int Int4RunDot(
        byte[] aU8, int aOff, sbyte[] wData, int wOff, int len, Int4IntegerPath path, out int wsum)
    {
        int dot = 0, sum = 0, t = 0;
#if NET9_0_OR_GREATER
        if (path == Int4IntegerPath.AvxVnni && len >= 32)
        {
            var accV = Vector256<int>.Zero;
            var sumV = Vector256<int>.Zero;
            var ones = Vector256.Create((byte)1);
            for (; t + 32 <= len; t += 32)
            {
                var av = Vector256.LoadUnsafe(ref aU8[aOff + t]);
                var wv = Vector256.LoadUnsafe(ref Unsafe.As<sbyte, byte>(ref wData[wOff + t])).AsSByte();
                accV = AvxVnni.MultiplyWideningAndAdd(accV, av, wv);   // Σ u8·s8
                sumV = AvxVnni.MultiplyWideningAndAdd(sumV, ones, wv); // Σ s8 (for zero-point)
            }
            dot += HorizontalSum(accV);
            sum += HorizontalSum(sumV);
        }
#endif
#if NET8_0_OR_GREATER
        if (path == Int4IntegerPath.Avx512BW && len - t >= 64)
        {
            var accV = Vector512<int>.Zero;
            var sumV = Vector512<int>.Zero;
            var ones16 = Vector512.Create((short)1);
            var onesU8 = Vector512.Create((byte)1);
            for (; t + 64 <= len; t += 64)
            {
                var av = Vector512.LoadUnsafe(ref aU8[aOff + t]);
                var wv = Vector512.LoadUnsafe(ref Unsafe.As<sbyte, byte>(ref wData[wOff + t])).AsSByte();
                // u8·s8 pairs → int16 (VPMADDUBSW, exact for int4 weights), then a ×1 pair-sum → int32 (VPMADDWD).
                accV = Avx512F.Add(accV, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(av, wv), ones16));
                sumV = Avx512F.Add(sumV, Avx512BW.MultiplyAddAdjacent(Avx512BW.MultiplyAddAdjacent(onesU8, wv), ones16));
            }
            dot += Vector512.Sum(accV);
            sum += Vector512.Sum(sumV);
        }

        // AVX2, and the 32-lane remainder of the AVX-512BW path.
        if ((path == Int4IntegerPath.Avx2 || path == Int4IntegerPath.Avx512BW) && len - t >= 32)
        {
            var accV = Vector256<int>.Zero;
            var sumV = Vector256<int>.Zero;
            var ones16 = Vector256.Create((short)1);
            var onesU8 = Vector256.Create((byte)1);
            for (; t + 32 <= len; t += 32)
            {
                var av = Vector256.LoadUnsafe(ref aU8[aOff + t]);
                var wv = Vector256.LoadUnsafe(ref Unsafe.As<sbyte, byte>(ref wData[wOff + t])).AsSByte();
                accV = Avx2.Add(accV, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(av, wv), ones16));
                sumV = Avx2.Add(sumV, Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(onesU8, wv), ones16));
            }
            dot += Vector256.Sum(accV);
            sum += Vector256.Sum(sumV);
        }
#endif
        for (; t < len; t++) { dot += aU8[aOff + t] * wData[wOff + t]; sum += wData[wOff + t]; }
        wsum = sum;
        return dot;
    }

#if NET5_0_OR_GREATER
    private static int HorizontalSum(Vector256<int> v)
    {
        var lo = v.GetLower();
        var hi = v.GetUpper();
        var s = Sse2.Add(lo, hi);                       // 4 lanes
        s = Sse2.Add(s, Sse2.Shuffle(s, 0b_01_00_11_10));
        s = Sse2.Add(s, Sse2.Shuffle(s, 0b_00_01_00_01));
        return s.ToScalar();
    }
#endif
}
