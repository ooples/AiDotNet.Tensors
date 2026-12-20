using System;
using System.Threading.Tasks;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;
#if NET5_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
#endif

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// Max / Average / Global pooling kernels for NCHWc8 float tensors.
///
/// <para>Each output spatial cell reduces a <c>kH × kW</c> window across
/// exactly 8 channel-lanes that sit contiguous in memory — a single
/// <c>Vector256&lt;float&gt;</c> load/store per source cell, and one SIMD
/// Max/Add per window step. No broadcast, no lane-crossing.</para>
///
/// <para>The 8 lanes correspond to 8 different global channels, so the
/// pool reduction is trivially per-channel. No shuffles needed.</para>
/// </summary>
internal static class NchwcPool
{
    public const int CBlock = 8;

    /// <summary>
    /// MaxPool on NCHWc8 <c>[N, cg, H, W, 8]</c> → <c>[N, cg, oH, oW, 8]</c>.
    /// </summary>
    [MethodImpl(Hot)]
    public static void MaxPoolNchwc8(
        float[] input, float[] output,
        int N, int C, int H, int W, int oH, int oW,
        int kH, int kW, int sH, int sW, int padH, int padW)
    {
        int cg = C / CBlock;
        int inStrideN = checked(cg * H * W * CBlock);
        int inStrideCg = checked(H * W * CBlock);
        int inStrideH = checked(W * CBlock);
        int outStrideN = checked(cg * oH * oW * CBlock);
        int outStrideCg = checked(oH * oW * CBlock);
        int outStrideH = checked(oW * CBlock);
        int requiredIn = checked(N * inStrideN);
        int requiredOut = checked(N * outStrideN);
        if (input is null || input.Length < requiredIn)
            throw new ArgumentException($"Input buffer length ({input?.Length ?? 0}) is smaller than required NCHWc8 extent ({requiredIn}).", nameof(input));
        if (output is null || output.Length < requiredOut)
            throw new ArgumentException($"Output buffer length ({output?.Length ?? 0}) is smaller than required NCHWc8 extent ({requiredOut}).", nameof(output));

        // Closure captures the caller's arrays directly — no ToArray()
        // copies, no allocation of a temporary output buffer.
        var inArr = input;
        var outArr = output;
#if NET5_0_OR_GREATER
        bool useSimd = Avx.IsSupported;
#else
        // audit-2026-05 phase 5 slice 3: net471 BCL SIMD. The NCHWc block is 8 wide,
        // so the BCL Vector<float> path only applies when the JIT lane width is exactly
        // 8 (AVX2 host); on SSE2-only (4 lanes) a contiguous load would cover half the
        // block, so fall through to scalar.
        bool useBcl = System.Numerics.Vector<float>.Count == CBlock;
#endif

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, N * cg, (long)N * cg * outStrideCg, [MethodImpl(Hot)] (task) =>
        {
            int n = task / cg;
            int ocg = task % cg;
            int inBase = n * inStrideN + ocg * inStrideCg;
            int outBase = n * outStrideN + ocg * outStrideCg;
#if NET7_0_OR_GREATER
            if (useSimd)
            {
                ref float inRef = ref MemoryMarshal.GetArrayDataReference(inArr);
                ref float outRef = ref MemoryMarshal.GetArrayDataReference(outArr);
                var negInf = Vector256.Create(float.NegativeInfinity);
                for (int oh = 0; oh < oH; oh++)
                {
                    int outHBase = outBase + oh * outStrideH;
                    for (int ow = 0; ow < oW; ow++)
                    {
                        var vMax = negInf;
                        for (int kh = 0; kh < kH; kh++)
                        {
                            int ih = oh * sH + kh - padH;
                            if ((uint)ih >= (uint)H) continue;
                            int inHBase = inBase + ih * inStrideH;
                            for (int kw = 0; kw < kW; kw++)
                            {
                                int iw = ow * sW + kw - padW;
                                if ((uint)iw >= (uint)W) continue;
                                vMax = Avx.Max(vMax, Vector256.LoadUnsafe(ref Unsafe.Add(ref inRef, inHBase + iw * CBlock)));
                            }
                        }
                        Vector256.StoreUnsafe(vMax, ref Unsafe.Add(ref outRef, outHBase + ow * CBlock));
                    }
                }
                return;
            }
#elif !NET5_0_OR_GREATER
            if (useBcl)
            {
                var negInf = new System.Numerics.Vector<float>(float.NegativeInfinity);
                for (int oh = 0; oh < oH; oh++)
                {
                    int outHBase = outBase + oh * outStrideH;
                    for (int ow = 0; ow < oW; ow++)
                    {
                        var vMaxBcl = negInf;
                        for (int kh = 0; kh < kH; kh++)
                        {
                            int ih = oh * sH + kh - padH;
                            if ((uint)ih >= (uint)H) continue;
                            int inHBase = inBase + ih * inStrideH;
                            for (int kw = 0; kw < kW; kw++)
                            {
                                int iw = ow * sW + kw - padW;
                                if ((uint)iw >= (uint)W) continue;
                                vMaxBcl = System.Numerics.Vector.Max(vMaxBcl, new System.Numerics.Vector<float>(inArr, inHBase + iw * CBlock));
                            }
                        }
                        vMaxBcl.CopyTo(outArr, outHBase + ow * CBlock);
                    }
                }
                return;
            }
#endif
            Span<float> acc = stackalloc float[CBlock];

            for (int oh = 0; oh < oH; oh++)
            {
                for (int ow = 0; ow < oW; ow++)
                {
                    for (int i = 0; i < CBlock; i++) acc[i] = float.NegativeInfinity;

                    for (int kh = 0; kh < kH; kh++)
                    {
                        int ih = oh * sH + kh - padH;
                        if ((uint)ih >= (uint)H) continue;
                        int inHBase = inBase + ih * inStrideH;
                        for (int kw = 0; kw < kW; kw++)
                        {
                            int iw = ow * sW + kw - padW;
                            if ((uint)iw >= (uint)W) continue;
                            int idx = inHBase + iw * CBlock;
                            for (int cb = 0; cb < CBlock; cb++)
                                if (inArr[idx + cb] > acc[cb]) acc[cb] = inArr[idx + cb];
                        }
                    }

                    int outIdx = outBase + oh * outStrideH + ow * CBlock;
                    for (int cb = 0; cb < CBlock; cb++) outArr[outIdx + cb] = acc[cb];
                }
            }
        });
        // `outArr` IS the caller's `output` — writes land directly.
    }

    /// <summary>
    /// AvgPool on NCHWc8 <c>[N, cg, H, W, 8]</c> → <c>[N, cg, oH, oW, 8]</c>.
    /// Divisor honours <paramref name="countIncludePad"/>:
    /// <list type="bullet">
    ///   <item><c>true</c> — divisor is the full kernel area <c>kH*kW</c>
    ///     (ONNX <c>count_include_pad = 1</c>).</item>
    ///   <item><c>false</c> — divisor is the number of in-bounds source
    ///     cells contributing to the output, so pad cells don't dilute the
    ///     average (ONNX default <c>count_include_pad = 0</c>).</item>
    /// </list>
    /// </summary>
    [MethodImpl(Hot)]
    public static void AvgPoolNchwc8(
        float[] input, float[] output,
        int N, int C, int H, int W, int oH, int oW,
        int kH, int kW, int sH, int sW, int padH, int padW,
        bool countIncludePad)
    {
        int cg = C / CBlock;
        int inStrideN = checked(cg * H * W * CBlock);
        int inStrideCg = checked(H * W * CBlock);
        int inStrideH = checked(W * CBlock);
        int outStrideN = checked(cg * oH * oW * CBlock);
        int outStrideCg = checked(oH * oW * CBlock);
        int outStrideH = checked(oW * CBlock);
        int kernelArea = checked(kH * kW);
        int requiredIn = checked(N * inStrideN);
        int requiredOut = checked(N * outStrideN);
        if (input is null || input.Length < requiredIn)
            throw new ArgumentException($"Input buffer length ({input?.Length ?? 0}) is smaller than required NCHWc8 extent ({requiredIn}).", nameof(input));
        if (output is null || output.Length < requiredOut)
            throw new ArgumentException($"Output buffer length ({output?.Length ?? 0}) is smaller than required NCHWc8 extent ({requiredOut}).", nameof(output));

        var inArr = input;
        var outArr = output;
#if NET5_0_OR_GREATER
        bool useSimd = Avx.IsSupported;
#else
        bool useBcl = System.Numerics.Vector<float>.Count == CBlock;
#endif

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, N * cg, (long)N * cg * outStrideCg, [MethodImpl(Hot)] (task) =>
        {
            int n = task / cg;
            int ocg = task % cg;
            int inBase = n * inStrideN + ocg * inStrideCg;
            int outBase = n * outStrideN + ocg * outStrideCg;
#if NET7_0_OR_GREATER
            if (useSimd)
            {
                ref float inRef = ref MemoryMarshal.GetArrayDataReference(inArr);
                ref float outRef = ref MemoryMarshal.GetArrayDataReference(outArr);
                for (int oh = 0; oh < oH; oh++)
                {
                    int outHBase = outBase + oh * outStrideH;
                    for (int ow = 0; ow < oW; ow++)
                    {
                        var vSum = Vector256<float>.Zero;
                        int count = 0;
                        for (int kh = 0; kh < kH; kh++)
                        {
                            int ih = oh * sH + kh - padH;
                            if ((uint)ih >= (uint)H) continue;
                            int inHBase = inBase + ih * inStrideH;
                            for (int kw = 0; kw < kW; kw++)
                            {
                                int iw = ow * sW + kw - padW;
                                if ((uint)iw >= (uint)W) continue;
                                count++;
                                vSum = Avx.Add(vSum, Vector256.LoadUnsafe(ref Unsafe.Add(ref inRef, inHBase + iw * CBlock)));
                            }
                        }
                        float inv = 1f / (countIncludePad ? kernelArea : Math.Max(count, 1));
                        Vector256.StoreUnsafe(Avx.Multiply(vSum, Vector256.Create(inv)), ref Unsafe.Add(ref outRef, outHBase + ow * CBlock));
                    }
                }
                return;
            }
#elif !NET5_0_OR_GREATER
            if (useBcl)
            {
                for (int oh = 0; oh < oH; oh++)
                {
                    int outHBase = outBase + oh * outStrideH;
                    for (int ow = 0; ow < oW; ow++)
                    {
                        var vSumBcl = System.Numerics.Vector<float>.Zero;
                        int count = 0;
                        for (int kh = 0; kh < kH; kh++)
                        {
                            int ih = oh * sH + kh - padH;
                            if ((uint)ih >= (uint)H) continue;
                            int inHBase = inBase + ih * inStrideH;
                            for (int kw = 0; kw < kW; kw++)
                            {
                                int iw = ow * sW + kw - padW;
                                if ((uint)iw >= (uint)W) continue;
                                count++;
                                vSumBcl += new System.Numerics.Vector<float>(inArr, inHBase + iw * CBlock);
                            }
                        }
                        float inv = 1f / (countIncludePad ? kernelArea : Math.Max(count, 1));
                        (vSumBcl * new System.Numerics.Vector<float>(inv)).CopyTo(outArr, outHBase + ow * CBlock);
                    }
                }
                return;
            }
#endif
            Span<float> acc = stackalloc float[CBlock];

            for (int oh = 0; oh < oH; oh++)
            {
                for (int ow = 0; ow < oW; ow++)
                {
                    for (int i = 0; i < CBlock; i++) acc[i] = 0f;
                    int count = 0;

                    for (int kh = 0; kh < kH; kh++)
                    {
                        int ih = oh * sH + kh - padH;
                        if ((uint)ih >= (uint)H) continue;
                        int inHBase = inBase + ih * inStrideH;
                        for (int kw = 0; kw < kW; kw++)
                        {
                            int iw = ow * sW + kw - padW;
                            if ((uint)iw >= (uint)W) continue;
                            int idx = inHBase + iw * CBlock;
                            count++;
                            for (int cb = 0; cb < CBlock; cb++) acc[cb] += inArr[idx + cb];
                        }
                    }

                    float inv = 1f / (countIncludePad ? kernelArea : Math.Max(count, 1));
                    int outIdx = outBase + oh * outStrideH + ow * CBlock;
                    for (int cb = 0; cb < CBlock; cb++) outArr[outIdx + cb] = acc[cb] * inv;
                }
            }
        });
        // `outArr` IS the caller's `output` — writes land directly.
    }

    /// <summary>
    /// GlobalAvgPool on NCHWc8: <c>[N, cg, H, W, 8]</c> → <c>[N, C]</c> flat,
    /// then reshaped by caller to <c>[N, C, 1, 1]</c>. Divisor is <c>H*W</c>.
    /// </summary>
    [MethodImpl(Hot)]
    public static void GlobalAvgPoolNchwc8(
        float[] input, float[] output,
        int N, int C, int H, int W)
    {
        int cg = C / CBlock;
        int spatial = checked(H * W);
        int inStrideN = checked(cg * spatial * CBlock);
        int inStrideCg = checked(spatial * CBlock);
        int requiredIn = checked(N * inStrideN);
        int requiredOut = checked(N * C);
        if (input is null || input.Length < requiredIn)
            throw new ArgumentException($"Input buffer length ({input?.Length ?? 0}) is smaller than required NCHWc8 extent ({requiredIn}).", nameof(input));
        if (output is null || output.Length < requiredOut)
            throw new ArgumentException($"Output buffer length ({output?.Length ?? 0}) is smaller than required NCHWc8 extent ({requiredOut}).", nameof(output));
        float inv = 1f / spatial;

        var inArr = input;
        var outArr = output;
#if NET5_0_OR_GREATER
        bool useSimd = Avx.IsSupported;
#else
        bool useBcl = System.Numerics.Vector<float>.Count == CBlock;
#endif

        AiDotNet.Tensors.Helpers.CpuParallelSettings.ParallelForOrSerial(0, N * cg, (long)N * cg * inStrideCg, [MethodImpl(Hot)] (task) =>
        {
            int n = task / cg;
            int ocg = task % cg;
            int inBase = n * inStrideN + ocg * inStrideCg;
            int outBase = n * C + ocg * CBlock;
#if NET7_0_OR_GREATER
            if (useSimd)
            {
                ref float inRef = ref MemoryMarshal.GetArrayDataReference(inArr);
                ref float outRef = ref MemoryMarshal.GetArrayDataReference(outArr);
                var vSum = Vector256<float>.Zero;
                for (int sp = 0; sp < spatial; sp++)
                    vSum = Avx.Add(vSum, Vector256.LoadUnsafe(ref Unsafe.Add(ref inRef, inBase + sp * CBlock)));
                Vector256.StoreUnsafe(Avx.Multiply(vSum, Vector256.Create(inv)), ref Unsafe.Add(ref outRef, outBase));
                return;
            }
#elif !NET5_0_OR_GREATER
            if (useBcl)
            {
                var vSumBcl = System.Numerics.Vector<float>.Zero;
                for (int sp = 0; sp < spatial; sp++)
                    vSumBcl += new System.Numerics.Vector<float>(inArr, inBase + sp * CBlock);
                (vSumBcl * new System.Numerics.Vector<float>(inv)).CopyTo(outArr, outBase);
                return;
            }
#endif
            Span<float> acc = stackalloc float[CBlock];
            acc.Clear();
            for (int sp = 0; sp < spatial; sp++)
            {
                int idx = inBase + sp * CBlock;
                for (int cb = 0; cb < CBlock; cb++) acc[cb] += inArr[idx + cb];
            }
            for (int cb = 0; cb < CBlock; cb++) outArr[outBase + cb] = acc[cb] * inv;
        });
        // `outArr` IS the caller's `output`.
    }
}
