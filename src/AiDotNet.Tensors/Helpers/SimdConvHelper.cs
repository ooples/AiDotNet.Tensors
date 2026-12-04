using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Engines;
using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.Simd;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// SIMD-optimized convolution kernels using AVX2/AVX-512 intrinsics.
/// Provides highly optimized direct convolution for common kernel sizes.
/// </summary>
internal static class SimdConvHelper
{
    private static readonly bool UseAvx512 = Avx512F.IsSupported;
    private static readonly bool UseAvx2 = Avx2.IsSupported;
    private static readonly bool UseFma = Fma.IsSupported;
    private static readonly bool UseSse41 = Sse41.IsSupported;

    // Minimum output size for parallel processing (lowered for more parallelism)
    private const int ParallelThreshold = 1024; // 32x32 output

    // Output channel block size for better cache utilization
    private const int ChannelBlockSize = 4;

    // Below this many FMAs a 3x3 conv (forward or kernel gradient) runs serially: the pool dispatch costs more than
    // the work it would split.
    private const long MinParallelConvFmas = 100_000L;

    // Below this many padded elements the per-image padding pass runs serially.
    private const long MinParallelPadElements = 32 * 1024;

    // Largest output-channel and input-channel blocks one kernel-gradient task accumulates in registers.
    private const int MaxKernelGradOcBlock = 8;
    private const int MaxKernelGradIcBlock = 4;

    // #209 close-parity A/B testing: choose the Conv3x3Stride1 variant at runtime.
    //   "per-channel"  → existing Conv3x3Stride1SingleChannel kernel (1 oc per task)
    //   "block4"       → Conv3x3Stride1Pad1_OcBlock4 (4 oc per task, register-resident)
    //   "block2"       → Conv3x3Stride1Pad1_OcBlock2 (2 oc per task, balances parallelism)
    //   "auto"         → choose based on outChannels and core count
    // Set via env var AIDOTNET_CONV3X3_VARIANT or by direct field assignment.
    internal enum Conv3x3Variant { Auto, PerChannel, Block2, Block4 }
    internal static Conv3x3Variant ActiveConv3x3Variant = ParseConv3x3VariantFromEnv();

    private static Conv3x3Variant ParseConv3x3VariantFromEnv()
    {
        // Normalise to lowercase so "Block4" / "BLOCK4" / "PerChannel" all
        // resolve. Other env-var parsers in this repo (e.g. MatrixMultiplyHelper.ReadEnvBool,
        // OpenClBackend.InitDiagnosticOutput) are case-insensitive; matching
        // that convention avoids surprising failures when users copy-paste
        // a variant name with a different casing into their CI / shell config.
        var v = CpuEngineOptions.Conv3x3Variant?.ToLowerInvariant();
        return v switch
        {
            "per-channel" or "perchannel" or "per_channel" => Conv3x3Variant.PerChannel,
            "block2"                                       => Conv3x3Variant.Block2,
            "block4"                                       => Conv3x3Variant.Block4,
            _                                              => Conv3x3Variant.Auto,
        };
    }

    /// <summary>
    /// Check if SIMD-optimized double-precision convolution is available.
    /// Stage 5 (#415) extension: covers 3×3 s=1 (ResNet/VGG/transformer
    /// hot path), 1×1 s=1 (ResNet bottleneck pointwise), 3×3 s=2 (ResNet
    /// bottleneck transitions), and 7×7 s=2 (ResNet50 stem).
    /// </summary>
    public static bool CanUseSimdConvDouble(int kernelH, int kernelW, int strideH, int strideW)
    {
        if (!UseAvx2 || !UseFma) return false;
        if (strideH != strideW) return false;
        if (kernelH != kernelW) return false;
        return (kernelH == 3 && strideH == 1)   // existing Conv3x3Stride1Double
            || (kernelH == 1 && strideH == 1)   // Stage 5 Conv1x1Stride1Double
            || (kernelH == 3 && strideH == 2)   // Stage 5 Conv3x3Stride2Double
            || (kernelH == 7 && strideH == 2);  // Stage 5 Conv7x7Stride2Double
    }

    /// <summary>
    /// Stage 5 (#415) — dispatcher to the per-(K,S) FP64 direct kernels.
    /// Centralizes the routing so CpuEngine's Conv2D dispatch stays one
    /// guarded branch rather than four. All kernels are pure C# AVX2+FMA
    /// using <see cref="System.Runtime.Intrinsics.Vector256{T}"/>.
    /// </summary>
    public static unsafe void Conv2DDirectDouble(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernel, double* output,
        int batch, int inChannels, int height, int width,
        int outChannels, int kernelH, int kernelW, int strideH, int strideW,
        int padH, int padW, int dilationH, int dilationW)
    {
        if (kernelH == 3 && kernelW == 3 && strideH == 1 && strideW == 1)
        {
            Conv3x3Stride1Double(input, kernel, output,
                batch, inChannels, height, width, outChannels, padH, padW, dilationH, dilationW);
        }
        else if (kernelH == 1 && kernelW == 1 && strideH == 1 && strideW == 1)
        {
            Conv1x1Stride1Double(input, kernel, output,
                batch, inChannels, height, width, outChannels);
        }
        else if (kernelH == 3 && kernelW == 3 && strideH == 2 && strideW == 2)
        {
            Conv3x3Stride2Double(input, kernel, output,
                batch, inChannels, height, width, outChannels, padH, padW);
        }
        else if (kernelH == 7 && kernelW == 7 && strideH == 2 && strideW == 2)
        {
            Conv7x7Stride2Double(input, kernel, output,
                batch, inChannels, height, width, outChannels, padH, padW);
        }
        else
        {
            throw new ArgumentException(
                $"Conv2DDirectDouble does not support kernel={kernelH}x{kernelW} stride={strideH}x{strideW}. " +
                $"Check CanUseSimdConvDouble before dispatch.");
        }
    }

    /// <summary>
    /// Stage 5 (#415): 1×1 stride=1 FP64 direct conv. Routes to
    /// <see cref="SimdGemm.Dgemm"/> as a per-batch GEMM C=A·B with
    /// A=kernel[OC,IC], B=input[IC,H·W], C=output[OC,H·W]. No im2col
    /// scratch (1×1 im2col would be the identity transform with extra
    /// allocation overhead). 32 ResNet bottlenecks per forward step
    /// — eliminates the per-call malloc that ResNet50 MoreData was
    /// blocked on.
    /// </summary>
    public static unsafe void Conv1x1Stride1Double(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernel, double* output,
        int batch, int inChannels, int height, int width, int outChannels)
    {
        int spatial = height * width;
        long perBatchA = (long)inChannels * spatial;
        long perBatchC = (long)outChannels * spatial;
        for (int b = 0; b < batch; b++)
        {
            // A = kernel [OC, IC], B = input[b] [IC, spatial], C = output[b] [OC, spatial].
            // Route to BlasManaged.Gemm directly (SimdGemm.Dgemm is the obsolete
            // shim that just forwards here anyway — calling it would trip the
            // [Obsolete] error on this PR's branch).
            var aSpan = new ReadOnlySpan<double>(kernel, outChannels * inChannels);
            var bSpan = new ReadOnlySpan<double>(input + b * perBatchA, inChannels * spatial);
            var cSpan = new Span<double>(output + b * perBatchC, outChannels * spatial);
            AiDotNet.Tensors.Engines.BlasManaged.BlasManaged.Gemm<double>(
                aSpan, lda: inChannels, transA: false,
                bSpan, ldb: spatial, transB: false,
                cSpan, ldc: spatial,
                outChannels, spatial, inChannels,
                new AiDotNet.Tensors.Engines.BlasManaged.BlasOptions<double>
                {
                    PackingMode = AiDotNet.Tensors.Engines.BlasManaged.PackingMode.DisableAutotune
                });
        }
    }

    /// <summary>
    /// Stage 5 (#415): 3×3 stride=2 FP64 direct conv. SIMD vectorizes
    /// over input channels (per output cell, sum across IC is the inner
    /// reduction). Padding handled per-cell. Used by ResNet bottleneck
    /// transitions (5 layers per ResNet50 forward step).
    /// </summary>
    public static unsafe void Conv3x3Stride2Double(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernel, double* output,
        int batch, int inChannels, int height, int width,
        int outChannels, int padH, int padW)
    {
        int outHeight = (height + 2 * padH - 3) / 2 + 1;
        int outWidth = (width + 2 * padW - 3) / 2 + 1;
        int outputSize = outHeight * outWidth;
        int spatial = height * width;
        // #415 Phase F: per-task FMA threshold — see Conv3x3Stride1Double for
        // the rationale. Each outChannel task does inChannels × outputSize × 9
        // FMAs; gate on that being ≥ 1M (~5× ThreadPool dispatch overhead).
        long perTaskFmas = (long)inChannels * outputSize * 9L;
        bool useParallel = perTaskFmas >= 1_000_000L
                          && outChannels >= 2
                          && Environment.ProcessorCount > 1;

        for (int b = 0; b < batch; b++)
        {
            double* inputBatch = input + b * inChannels * spatial;
            double* outputBatch = output + b * outChannels * outputSize;

            void RunOc(int oc) => Conv3x3Stride2SingleOcDouble(
                inputBatch, kernel + oc * inChannels * 9,
                outputBatch + oc * outputSize,
                inChannels, height, width, outHeight, outWidth, padH, padW);

            if (useParallel) CpuParallelSettings.LightweightParallel(outChannels, RunOc);
            else for (int oc = 0; oc < outChannels; oc++) RunOc(oc);
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3Stride2SingleOcDouble(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernelOc, double* outputChannel,
        int inChannels, int height, int width, int outHeight, int outWidth,
        int padH, int padW)
    {
        int outputSize = outHeight * outWidth;
        new Span<double>(outputChannel, outputSize).Clear();
        int channelSpatial = height * width;

        for (int oh = 0; oh < outHeight; oh++)
        {
            int ihBase = oh * 2 - padH;
            for (int ow = 0; ow < outWidth; ow++)
            {
                int iwBase = ow * 2 - padW;
                // Bounds-check the 3×3 window once.
                int khStart = ihBase < 0 ? -ihBase : 0;
                int khEnd = ihBase + 3 > height ? height - ihBase : 3;
                int kwStart = iwBase < 0 ? -iwBase : 0;
                int kwEnd = iwBase + 3 > width ? width - iwBase : 3;

                // Inner channel-accumulation loop with Vector256<double> across IC.
                double sum = 0.0;
                int ic = 0;
                if (inChannels >= 4)
                {
                    var vsum = Vector256<double>.Zero;
                    for (; ic + 4 <= inChannels; ic += 4)
                    {
                        for (int kh = khStart; kh < khEnd; kh++)
                        {
                            int ih = ihBase + kh;
                            for (int kw = kwStart; kw < kwEnd; kw++)
                            {
                                int iw = iwBase + kw;
                                int kIdx = kh * 3 + kw;
                                // Gather 4 IC values at the same (ih,iw).
                                var vIn = Vector256.Create(
                                    input[(ic + 0) * channelSpatial + ih * width + iw],
                                    input[(ic + 1) * channelSpatial + ih * width + iw],
                                    input[(ic + 2) * channelSpatial + ih * width + iw],
                                    input[(ic + 3) * channelSpatial + ih * width + iw]);
                                var vK = Vector256.Create(
                                    kernelOc[(ic + 0) * 9 + kIdx],
                                    kernelOc[(ic + 1) * 9 + kIdx],
                                    kernelOc[(ic + 2) * 9 + kIdx],
                                    kernelOc[(ic + 3) * 9 + kIdx]);
                                vsum = Fma.MultiplyAdd(vIn, vK, vsum);
                            }
                        }
                    }
                    // Horizontal reduce.
                    var lo = vsum.GetLower();
                    var hi = vsum.GetUpper();
                    var s = Sse2.Add(lo, hi);
                    sum += s.GetElement(0) + s.GetElement(1);
                }
                for (; ic < inChannels; ic++)
                {
                    double* ip = input + ic * channelSpatial;
                    double* kp = kernelOc + ic * 9;
                    for (int kh = khStart; kh < khEnd; kh++)
                    {
                        int ih = ihBase + kh;
                        for (int kw = kwStart; kw < kwEnd; kw++)
                        {
                            int iw = iwBase + kw;
                            sum += ip[ih * width + iw] * kp[kh * 3 + kw];
                        }
                    }
                }
                outputChannel[oh * outWidth + ow] = sum;
            }
        }
    }

    /// <summary>
    /// Stage 5 (#415): 7×7 stride=2 FP64 direct conv. The ResNet50 stem
    /// — one layer per forward step over [B,3,224,224] → [B,64,112,112].
    /// SIMD vectorizes the inner 7-wide kernel row via two Vector256
    /// loads (4 + 3 doubles per row). 49 muls/output cell vs the dense
    /// im2col-then-Dgemm path that allocates a 49× scratch.
    /// </summary>
    public static unsafe void Conv7x7Stride2Double(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernel, double* output,
        int batch, int inChannels, int height, int width,
        int outChannels, int padH, int padW)
    {
        int outHeight = (height + 2 * padH - 7) / 2 + 1;
        int outWidth = (width + 2 * padW - 7) / 2 + 1;
        int outputSize = outHeight * outWidth;
        int spatial = height * width;
        // #415 Phase F: per-task FMA threshold — see Conv3x3Stride1Double for
        // the rationale. Each outChannel task does inChannels × outputSize × 49
        // FMAs (49 = 7×7 taps); gate on that being ≥ 1M.
        long perTaskFmas = (long)inChannels * outputSize * 49L;
        bool useParallel = perTaskFmas >= 1_000_000L
                          && outChannels >= 2
                          && Environment.ProcessorCount > 1;

        for (int b = 0; b < batch; b++)
        {
            double* inputBatch = input + b * inChannels * spatial;
            double* outputBatch = output + b * outChannels * outputSize;

            void RunOc(int oc) => Conv7x7Stride2SingleOcDouble(
                inputBatch, kernel + oc * inChannels * 49,
                outputBatch + oc * outputSize,
                inChannels, height, width, outHeight, outWidth, padH, padW);

            if (useParallel) CpuParallelSettings.LightweightParallel(outChannels, RunOc);
            else for (int oc = 0; oc < outChannels; oc++) RunOc(oc);
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe void Conv7x7Stride2SingleOcDouble(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernelOc, double* outputChannel,
        int inChannels, int height, int width, int outHeight, int outWidth,
        int padH, int padW)
    {
        int outputSize = outHeight * outWidth;
        new Span<double>(outputChannel, outputSize).Clear();
        int channelSpatial = height * width;

        for (int ic = 0; ic < inChannels; ic++)
        {
            double* inputChannel = input + ic * channelSpatial;
            double* kernelChannel = kernelOc + ic * 49;
            for (int oh = 0; oh < outHeight; oh++)
            {
                int ihBase = oh * 2 - padH;
                for (int ow = 0; ow < outWidth; ow++)
                {
                    int iwBase = ow * 2 - padW;
                    double sum = 0.0;
                    int khStart = ihBase < 0 ? -ihBase : 0;
                    int khEnd = ihBase + 7 > height ? height - ihBase : 7;
                    int kwStart = iwBase < 0 ? -iwBase : 0;
                    int kwEnd = iwBase + 7 > width ? width - iwBase : 7;

                    // Inner loop over kh, kw — when full 7-wide row is in bounds
                    // (no left/right pad), SIMD across kw with one Vector256+1 scalar.
                    for (int kh = khStart; kh < khEnd; kh++)
                    {
                        int ih = ihBase + kh;
                        double* iRow = inputChannel + ih * width;
                        double* kRow = kernelChannel + kh * 7;
                        if (kwStart == 0 && kwEnd == 7)
                        {
                            // SIMD: load 4 + load 4 (overlap last lane), 7 valid muls.
                            var v0 = Avx.LoadVector256(iRow + iwBase);
                            var v1 = Avx.LoadVector256(iRow + iwBase + 3);
                            var k0 = Avx.LoadVector256(kRow);
                            var k1 = Avx.LoadVector256(kRow + 3);
                            var p0 = Avx.Multiply(v0, k0);
                            var p1 = Avx.Multiply(v1, k1);
                            // Sum p0 fully + p1 with first lane discarded (overlap).
                            var lo0 = p0.GetLower(); var hi0 = p0.GetUpper();
                            var s0 = Sse2.Add(lo0, hi0);
                            sum += s0.GetElement(0) + s0.GetElement(1);
                            // p1 covers kw {3,4,5,6} — but we already added kw 3
                            // via v0/k0 (lane 3). Subtract that double-counted term.
                            sum -= iRow[iwBase + 3] * kRow[3];
                            var lo1 = p1.GetLower(); var hi1 = p1.GetUpper();
                            var s1 = Sse2.Add(lo1, hi1);
                            sum += s1.GetElement(0) + s1.GetElement(1);
                        }
                        else
                        {
                            for (int kw = kwStart; kw < kwEnd; kw++)
                            {
                                int iw = iwBase + kw;
                                sum += iRow[iw] * kRow[kw];
                            }
                        }
                    }
                    outputChannel[oh * outWidth + ow] += sum;
                }
            }
        }
    }

    /// <summary>
    /// Performs 3x3 convolution with stride=1 dilation=1 for double precision.
    /// Register-resident Vector256&lt;double&gt; (4 doubles/vec) inner kernel.
    /// Mirrors the float Conv3x3Stride1 design — eliminates the im2col+GEMM
    /// detour that was the cause of the 3.8× gap to libtorch on Conv2D_Double.
    /// </summary>
    public static unsafe void Conv3x3Stride1Double(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernel, double* output,
        int batch, int inChannels, int height, int width,
        int outChannels, int padH, int padW, int dilationH, int dilationW)
    {
        int outHeight = height + 2 * padH - (dilationH * 2 + 1) + 1;
        int outWidth = width + 2 * padW - (dilationW * 2 + 1) + 1;
        int outputSize = outHeight * outWidth;

        // #415 Phase F: gate on PER-TASK FMA work — the natural correctness
        // criterion for parallel-over-outChannels dispatch. The original
        // `outputSize >= 1024` gate forced serial dispatch on small-spatial ×
        // high-channel shapes (VGG b4 backward-input ran serial at 684 ms
        // despite 1.85 GFMAs); a total-FMAs threshold fixes that but is
        // brittle across host core counts. A per-task threshold scales
        // naturally: parallel wins iff each outChannel task's compute exceeds
        // ThreadPool dispatch overhead (~0.05 ms = ~200K FMAs at 4 GFLOPS;
        // 1M gives 5× margin). Empirically on the VGG/ResNet shape catalog
        // this leaves VGG b5 [1,512,14,14] (0.9M per task) serial — its
        // smaller per-task workload doesn't amortise the dispatch + cache-
        // contention cost — while VGG b4 (3.6M per task) wins ~6×.
        long perTaskFmas = (long)inChannels * outputSize * 9L;
        bool useParallel = perTaskFmas >= 1_000_000L
                          && outChannels >= 2
                          && Environment.ProcessorCount > 1;

        // #415 Phase F prepad fast path: kernel=3×3, stride=1, padH=padW=1,
        // dilation=1, outWidth ≥ 4 (the only shape the CpuEngine backward-
        // input branch ever calls this with — see CpuEngine.cs:13178). Pre-
        // pad the input by 1 px once per call, then dispatch a boundary-
        // free SIMD inner loop. The pre-pad alloc is ~14% extra transient
        // memory at VGG b4 ([1,512,28,28] padded to [1,512,30,30] = 3.7 MB
        // vs 3.2 MB original; ArrayPool-rented so amortised across calls).
        // The boundary-free kernel runs at SIMD peak across every output
        // pixel — closes the 110 ms vs 83 ms gap between VGG b4 and b1/b3
        // (same FMA count, ~30% boundary fraction at 28×28).
        bool canPrepad = padH == 1 && padW == 1
                        && dilationH == 1 && dilationW == 1
                        && outWidth >= 4;
        long paddedTotal = canPrepad
            ? (long)batch * inChannels * (height + 2) * (width + 2)
            : 0;
        if (canPrepad && paddedTotal > 0 && paddedTotal <= int.MaxValue)
        {
            int paddedH = height + 2;
            int paddedW = width + 2;
            int paddedBatchStride = inChannels * paddedH * paddedW;
            int paddedChannelStride = paddedH * paddedW;
            var pool = System.Buffers.ArrayPool<double>.Shared;
            double[] paddedBuf = pool.Rent((int)paddedTotal);
            try
            {
                // Zero-init covers borders + any extra pool slack past the
                // logical end.
                Array.Clear(paddedBuf, 0, (int)paddedTotal);

                // Copy interior pixels row by row using Span.CopyTo — much
                // faster than per-element pointer writes and avoids pinning
                // gymnastics on the destination managed array.
                for (int b = 0; b < batch; b++)
                {
                    for (int ic = 0; ic < inChannels; ic++)
                    {
                        int srcChannelBase = (b * inChannels + ic) * height * width;
                        int dstChannelBase = (b * inChannels + ic) * paddedChannelStride;
                        for (int ih = 0; ih < height; ih++)
                        {
                            var srcRow = new ReadOnlySpan<double>(input + srcChannelBase + ih * width, width);
                            // dst row is shifted by (+1 row, +1 col) — the
                            // single-pixel border.
                            int dstRowBase = dstChannelBase + (ih + 1) * paddedW + 1;
                            var dstRow = new Span<double>(paddedBuf, dstRowBase, width);
                            srcRow.CopyTo(dstRow);
                        }
                    }
                }

                fixed (double* paddedPtr = paddedBuf)
                {
                    for (int b = 0; b < batch; b++)
                    {
                        double* inputBatchPad = paddedPtr + b * paddedBatchStride;
                        double* outputBatch = output + b * outChannels * outputSize;

                        if (useParallel)
                        {
                            CpuParallelSettings.LightweightParallel(outChannels, oc =>
                            {
                                Conv3x3Stride1SingleChannelDoublePrepadded(
                                    inputBatchPad, paddedH, paddedW,
                                    kernel + oc * inChannels * 9,
                                    outputBatch + oc * outputSize,
                                    inChannels, outHeight, outWidth);
                            });
                        }
                        else
                        {
                            for (int oc = 0; oc < outChannels; oc++)
                            {
                                Conv3x3Stride1SingleChannelDoublePrepadded(
                                    inputBatchPad, paddedH, paddedW,
                                    kernel + oc * inChannels * 9,
                                    outputBatch + oc * outputSize,
                                    inChannels, outHeight, outWidth);
                            }
                        }
                    }
                }
                return;
            }
            finally
            {
                pool.Return(paddedBuf);
            }
        }

        // Non-prepad path (dilation != 1, outWidth < 4, padding != 1, or
        // padded size overflowing int.MaxValue) — falls back to the
        // boundary-aware inner kernel.
        for (int b = 0; b < batch; b++)
        {
            double* inputBatch = input + b * inChannels * height * width;
            double* outputBatch = output + b * outChannels * outHeight * outWidth;

            if (useParallel)
            {
                CpuParallelSettings.LightweightParallel(outChannels, oc =>
                {
                    Conv3x3Stride1SingleChannelDouble(
                        inputBatch, kernel + oc * inChannels * 9,
                        outputBatch + oc * outputSize,
                        inChannels, height, width, outHeight, outWidth, padH, padW, dilationH, dilationW);
                });
            }
            else
            {
                for (int oc = 0; oc < outChannels; oc++)
                {
                    Conv3x3Stride1SingleChannelDouble(
                        inputBatch, kernel + oc * inChannels * 9,
                        outputBatch + oc * outputSize,
                        inChannels, height, width, outHeight, outWidth, padH, padW, dilationH, dilationW);
                }
            }
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3Stride1SingleChannelDouble(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernelOc, double* outputChannel,
        int inChannels, int height, int width, int outHeight, int outWidth,
        int padH, int padW, int dilationH, int dilationW)
    {
        int outputSize = outHeight * outWidth;
        new Span<double>(outputChannel, outputSize).Clear();

        for (int ic = 0; ic < inChannels; ic++)
        {
            double* inputChannel = input + ic * height * width;
            double* kernelChannel = kernelOc + ic * 9;
            Conv3x3SingleChannelFmaDouble(inputChannel, kernelChannel, outputChannel,
                height, width, outHeight, outWidth, padH, padW, dilationH, dilationW);
        }
    }

    /// <summary>
    /// #415 Phase F prepadded variant of <see cref="Conv3x3Stride1SingleChannelDouble"/>.
    /// Caller has pre-padded the input by 1 px on each side and zero-filled
    /// the borders, so the inner FMA loop has no per-row boundary handling.
    /// Removes the ~30% boundary-code overhead that bottlenecked VGG b4
    /// [1,512,28,28] dX (110 ms with boundary code; ~80 ms expected without).
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3Stride1SingleChannelDoublePrepadded(
        double* paddedInput, int paddedH, int paddedW,
        [ReadOnlyOperand] double* kernelOc,
        double* outputChannel,
        int inChannels, int outHeight, int outWidth)
    {
        int outputSize = outHeight * outWidth;
        new Span<double>(outputChannel, outputSize).Clear();

        int paddedChannelStride = paddedH * paddedW;
        for (int ic = 0; ic < inChannels; ic++)
        {
            double* paddedChannel = paddedInput + ic * paddedChannelStride;
            double* kernelChannel = kernelOc + ic * 9;
            Conv3x3SingleChannelFmaDoublePrepadded(
                paddedChannel, paddedW,
                kernelChannel,
                outputChannel,
                outHeight, outWidth);
        }
    }

    /// <summary>
    /// #415 Phase F: prepadded-input 3×3 FMA microkernel. Input has been
    /// zero-padded by 1 px on each side by the caller so kernel taps at
    /// padded[oh+kh, ow+kw] never read out of bounds — the entire inner
    /// loop runs at SIMD peak with no scalar boundary fallback.
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3SingleChannelFmaDoublePrepadded(
        double* paddedInput, int paddedW,
        [ReadOnlyOperand] double* kernel,
        double* output,
        int outHeight, int outWidth)
    {
        // 9 broadcasted kernel values held across the entire (oh, ow) sweep.
        Vector256<double> k00 = Vector256.Create(kernel[0]);
        Vector256<double> k01 = Vector256.Create(kernel[1]);
        Vector256<double> k02 = Vector256.Create(kernel[2]);
        Vector256<double> k10 = Vector256.Create(kernel[3]);
        Vector256<double> k11 = Vector256.Create(kernel[4]);
        Vector256<double> k12 = Vector256.Create(kernel[5]);
        Vector256<double> k20 = Vector256.Create(kernel[6]);
        Vector256<double> k21 = Vector256.Create(kernel[7]);
        Vector256<double> k22 = Vector256.Create(kernel[8]);

        // SIMD-vector width = 4 doubles. The widest tap-offset load is
        // paddedInput[ow+2..ow+5], which needs ow+5 < paddedW. Since the
        // caller guarantees paddedW = outWidth + 2 (padH=padW=1 invariant),
        // the SIMD-store bound (ow + 4 ≤ outWidth) is the binding one.
        int simdLast = outWidth - 4;

        for (int oh = 0; oh < outHeight; oh++)
        {
            double* row0 = paddedInput + oh * paddedW;
            double* row1 = paddedInput + (oh + 1) * paddedW;
            double* row2 = paddedInput + (oh + 2) * paddedW;
            double* outRow = output + oh * outWidth;

            int ow = 0;
            for (; ow <= simdLast; ow += 4)
            {
                Vector256<double> r0_0 = Avx.LoadVector256(row0 + ow);
                Vector256<double> r0_1 = Avx.LoadVector256(row0 + ow + 1);
                Vector256<double> r0_2 = Avx.LoadVector256(row0 + ow + 2);
                Vector256<double> r1_0 = Avx.LoadVector256(row1 + ow);
                Vector256<double> r1_1 = Avx.LoadVector256(row1 + ow + 1);
                Vector256<double> r1_2 = Avx.LoadVector256(row1 + ow + 2);
                Vector256<double> r2_0 = Avx.LoadVector256(row2 + ow);
                Vector256<double> r2_1 = Avx.LoadVector256(row2 + ow + 1);
                Vector256<double> r2_2 = Avx.LoadVector256(row2 + ow + 2);

                Vector256<double> acc = Fma.MultiplyAdd(r0_0, k00, Vector256<double>.Zero);
                acc = Fma.MultiplyAdd(r0_1, k01, acc);
                acc = Fma.MultiplyAdd(r0_2, k02, acc);
                acc = Fma.MultiplyAdd(r1_0, k10, acc);
                acc = Fma.MultiplyAdd(r1_1, k11, acc);
                acc = Fma.MultiplyAdd(r1_2, k12, acc);
                acc = Fma.MultiplyAdd(r2_0, k20, acc);
                acc = Fma.MultiplyAdd(r2_1, k21, acc);
                acc = Fma.MultiplyAdd(r2_2, k22, acc);

                Vector256<double> current = Avx.LoadVector256(outRow + ow);
                Avx.Store(outRow + ow, Avx.Add(current, acc));
            }

            // Scalar tail for outWidth % 4 != 0 (e.g., VGG b5 outWidth=14
            // → SIMD does ow ∈ {0,4,8}, tail does ow ∈ {12,13}). Reads from
            // padded input so still no boundary checks needed.
            for (; ow < outWidth; ow++)
            {
                double sum = outRow[ow];
                sum += row0[ow + 0] * kernel[0];
                sum += row0[ow + 1] * kernel[1];
                sum += row0[ow + 2] * kernel[2];
                sum += row1[ow + 0] * kernel[3];
                sum += row1[ow + 1] * kernel[4];
                sum += row1[ow + 2] * kernel[5];
                sum += row2[ow + 0] * kernel[6];
                sum += row2[ow + 1] * kernel[7];
                sum += row2[ow + 2] * kernel[8];
                outRow[ow] = sum;
            }
        }
    }

    [MethodImpl(HotInline)]
    private static void GetInteriorRowRange(int outputHeight, int padding, out int start, out int end)
    {
        int boundaryRows = Math.Max(0, padding);
        start = Math.Min(boundaryRows, outputHeight);
        // Clamp the bottom boundary after the top boundary. Without this,
        // inputs whose padded output is shorter than both boundary regions
        // process the same row in both loops (for example, 1x1 + 3x3/pad1).
        end = Math.Max(start, outputHeight - boundaryRows);
    }

    /// <summary>
    /// Per-(ic, oc) Vector256&lt;double&gt; 3×3 conv. Loads 9 broadcasted kernel
    /// values, then sweeps the output rows with 4-double FMA accumulators.
    /// Boundary rows/cols use a scalar fallback for correctness.
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3SingleChannelFmaDouble(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernel, double* output,
        int height, int width, int outHeight, int outWidth,
        int padH, int padW, int dilationH, int dilationW)
    {
        // 9 broadcasted kernel values held across the entire (oh, ow) sweep.
        Vector256<double> k00 = Vector256.Create(kernel[0]);
        Vector256<double> k01 = Vector256.Create(kernel[1]);
        Vector256<double> k02 = Vector256.Create(kernel[2]);
        Vector256<double> k10 = Vector256.Create(kernel[3]);
        Vector256<double> k11 = Vector256.Create(kernel[4]);
        Vector256<double> k12 = Vector256.Create(kernel[5]);
        Vector256<double> k20 = Vector256.Create(kernel[6]);
        Vector256<double> k21 = Vector256.Create(kernel[7]);
        Vector256<double> k22 = Vector256.Create(kernel[8]);

        if (dilationH == 1 && dilationW == 1)
        {
            GetInteriorRowRange(outHeight, padH, out int ohStart, out int ohEnd);

            // Top boundary rows
            for (int topOh = 0; topOh < ohStart && topOh < outHeight; topOh++)
                ProcessBoundaryRowDouble(input, kernel, output + topOh * outWidth,
                    height, width, outWidth, topOh, padH, padW);

            // Interior rows: SIMD sweep on 4-double output chunks.
            // Edge cols (left ow < padW, right ow >= outWidth - padW - 3)
            // handled by scalar fallback.
            for (int oh = ohStart; oh < ohEnd; oh++)
            {
                int ih0 = oh - padH;
                double* inputRow0 = input + ih0       * width;
                double* inputRow1 = input + (ih0 + 1) * width;
                double* inputRow2 = input + (ih0 + 2) * width;
                double* outputRow = output + oh * outWidth;

                int owStart = padW > 0 ? padW : 0;
                int owEnd = outWidth - (padW > 0 ? padW : 0) - 3;

                // Left boundary cols
                for (int leftOw = 0; leftOw < owStart && leftOw < outWidth; leftOw++)
                    outputRow[leftOw] += ScalarConv3x3Double(input, kernel, height, width, oh, leftOw, padH, padW);

                int ow = owStart;
                for (; ow < owEnd; ow += 4)
                {
                    int iw = ow - padW;
                    Vector256<double> r0_0 = Avx.LoadVector256(inputRow0 + iw);
                    Vector256<double> r0_1 = Avx.LoadVector256(inputRow0 + iw + 1);
                    Vector256<double> r0_2 = Avx.LoadVector256(inputRow0 + iw + 2);
                    Vector256<double> r1_0 = Avx.LoadVector256(inputRow1 + iw);
                    Vector256<double> r1_1 = Avx.LoadVector256(inputRow1 + iw + 1);
                    Vector256<double> r1_2 = Avx.LoadVector256(inputRow1 + iw + 2);
                    Vector256<double> r2_0 = Avx.LoadVector256(inputRow2 + iw);
                    Vector256<double> r2_1 = Avx.LoadVector256(inputRow2 + iw + 1);
                    Vector256<double> r2_2 = Avx.LoadVector256(inputRow2 + iw + 2);

                    Vector256<double> acc = Fma.MultiplyAdd(r0_0, k00, Vector256<double>.Zero);
                    acc = Fma.MultiplyAdd(r0_1, k01, acc);
                    acc = Fma.MultiplyAdd(r0_2, k02, acc);
                    acc = Fma.MultiplyAdd(r1_0, k10, acc);
                    acc = Fma.MultiplyAdd(r1_1, k11, acc);
                    acc = Fma.MultiplyAdd(r1_2, k12, acc);
                    acc = Fma.MultiplyAdd(r2_0, k20, acc);
                    acc = Fma.MultiplyAdd(r2_1, k21, acc);
                    acc = Fma.MultiplyAdd(r2_2, k22, acc);

                    Vector256<double> current = Avx.LoadVector256(outputRow + ow);
                    Avx.Store(outputRow + ow, Avx.Add(current, acc));
                }

                // Right boundary cols (scalar)
                for (; ow < outWidth; ow++)
                    outputRow[ow] += ScalarConv3x3Double(input, kernel, height, width, oh, ow, padH, padW);
            }

            // Bottom boundary rows
            for (int bottomOh = ohEnd; bottomOh < outHeight; bottomOh++)
                ProcessBoundaryRowDouble(input, kernel, output + bottomOh * outWidth,
                    height, width, outWidth, bottomOh, padH, padW);
        }
        else
        {
            // Dilation: scalar fallback (rare path)
            for (int oh = 0; oh < outHeight; oh++)
                for (int ow = 0; ow < outWidth; ow++)
                    output[oh * outWidth + ow] += ScalarConv3x3DoubleDilated(
                        input, kernel, height, width, oh, ow, padH, padW, dilationH, dilationW);
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe double ScalarConv3x3Double(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernel,
        int height, int width, int oh, int ow, int padH, int padW)
    {
        double sum = 0;
        int ihBase = oh - padH;
        int iwBase = ow - padW;
        for (int kh = 0; kh < 3; kh++)
        {
            int ih = ihBase + kh;
            if (ih < 0 || ih >= height) continue;
            for (int kw = 0; kw < 3; kw++)
            {
                int iw = iwBase + kw;
                if (iw < 0 || iw >= width) continue;
                sum += input[ih * width + iw] * kernel[kh * 3 + kw];
            }
        }
        return sum;
    }

    [MethodImpl(HotInline)]
    private static unsafe double ScalarConv3x3DoubleDilated(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernel,
        int height, int width, int oh, int ow, int padH, int padW, int dilationH, int dilationW)
    {
        double sum = 0;
        int ihBase = oh - padH;
        int iwBase = ow - padW;
        for (int kh = 0; kh < 3; kh++)
        {
            int ih = ihBase + kh * dilationH;
            if (ih < 0 || ih >= height) continue;
            for (int kw = 0; kw < 3; kw++)
            {
                int iw = iwBase + kw * dilationW;
                if (iw < 0 || iw >= width) continue;
                sum += input[ih * width + iw] * kernel[kh * 3 + kw];
            }
        }
        return sum;
    }

    [MethodImpl(HotInline)]
    private static unsafe void ProcessBoundaryRowDouble(
        [ReadOnlyOperand] double* input, [ReadOnlyOperand] double* kernel, double* outputRow,
        int height, int width, int outWidth, int oh, int padH, int padW)
    {
        for (int ow = 0; ow < outWidth; ow++)
            outputRow[ow] += ScalarConv3x3Double(input, kernel, height, width, oh, ow, padH, padW);
    }

    /// <summary>
    /// #415 Phase B-2: direct backward-kernel for 3×3 / stride=1 / padding=1
    /// FP64. Computes
    ///   gradKernel[oc, ic, kh, kw] += sum_{b, oh, ow}
    ///     gradOutput[b, oc, oh, ow] * input[b, ic, oh+kh-1, ow+kw-1]
    /// directly (no im2col allocation) with AVX2/FMA Vector256&lt;double&gt;
    /// vectorization along the contiguous ow dim. Parallelizes over oc so
    /// per-thread work is well-defined and the small gradKernel output
    /// (outC × inC × 9 doubles) lets us accumulate into the final
    /// destination directly without per-batch staging buffers.
    /// <para>
    /// Caller (CpuEngine.Conv2DBackwardKernel double branch) gates this on
    /// AVX2/FMA availability + the same FMA-budget / spatial-density rule
    /// that the forward direct kernel uses. Caller passes <c>height</c>
    /// and <c>outputHeight</c> separately because they're not strictly
    /// equal for general s/p combinations — but for the 3×3/s=1/p=1
    /// shape this kernel is gated on they ARE equal (outH = H, outW = W).
    /// </para>
    /// </summary>
    public static unsafe void Conv3x3Stride1BackwardKernelDouble(
        [ReadOnlyOperand] double[] gradOutput, [ReadOnlyOperand] double[] input, double[] gradKernel,
        int batch, int inChannels, int outChannels,
        int height, int width, int outHeight, int outWidth,
        int padH, int padW)
    {
        if (gradOutput == null) throw new ArgumentNullException(nameof(gradOutput));
        if (input == null) throw new ArgumentNullException(nameof(input));
        if (gradKernel == null) throw new ArgumentNullException(nameof(gradKernel));
        if (padH != 1 || padW != 1) throw new ArgumentException("Phase B-2 kernel is specialized for padding=1.");
        if (outHeight != height || outWidth != width)
            throw new ArgumentException("Phase B-2 kernel requires outHeight==height and outWidth==width (the 3×3/s=1/p=1 invariant).");

        Array.Clear(gradKernel, 0, outChannels * inChannels * 9);

        int outputSize = outHeight * outWidth;
        int gradOutBatchStride = outChannels * outputSize;
        int inputBatchStride = inChannels * height * width;

        // Parallel over outChannels: outC×inC pairs per task gives the
        // right granularity to saturate workers without per-(oc,ic) task
        // dispatch overhead. The inner ic loop benefits from input being
        // hot in L2 if successive ic share a cache line.
        bool useParallel = outChannels >= Math.Max(2, CpuParallelSettings.MaxDegreeOfParallelism);

        if (useParallel)
        {
            fixed (double* pGradOutFix = gradOutput)
            fixed (double* pInputFix = input)
            fixed (double* pGradKernelFix = gradKernel)
            {
                IntPtr goPtr = (IntPtr)pGradOutFix;
                IntPtr inPtr = (IntPtr)pInputFix;
                IntPtr gkPtr = (IntPtr)pGradKernelFix;
                int outChannelsCap = outChannels;
                int inChannelsCap = inChannels;
                int batchCap = batch;
                int heightCap = height;
                int widthCap = width;
                int outHeightCap = outHeight;
                int outWidthCap = outWidth;
                int gradOutBatchStrideCap = gradOutBatchStride;
                int inputBatchStrideCap = inputBatchStride;
                int outputSizeCap = outputSize;
                CpuParallelSettings.LightweightParallel(outChannels, oc =>
                {
                    Conv3x3BackwardKernelOneOcDouble(
                        (double*)goPtr, (double*)inPtr, (double*)gkPtr,
                        oc, batchCap, inChannelsCap, outChannelsCap,
                        heightCap, widthCap, outHeightCap, outWidthCap,
                        gradOutBatchStrideCap, inputBatchStrideCap, outputSizeCap);
                });
            }
        }
        else
        {
            fixed (double* pGradOut = gradOutput)
            fixed (double* pInput = input)
            fixed (double* pGradKernel = gradKernel)
            {
                for (int oc = 0; oc < outChannels; oc++)
                {
                    Conv3x3BackwardKernelOneOcDouble(
                        pGradOut, pInput, pGradKernel,
                        oc, batch, inChannels, outChannels,
                        height, width, outHeight, outWidth,
                        gradOutBatchStride, inputBatchStride, outputSize);
                }
            }
        }
    }

    /// <summary>
    /// Computes gradKernel[oc, :, :, :] (all inChannels × 9 entries for one
    /// output channel) by summing over (b, oh, ow). Split-oh, split-ow
    /// SIMD: the (oh, ow) iteration space is partitioned into 3 oh-bands
    /// (top boundary / interior / bottom boundary) × 3 ow-bands
    /// (left / interior / right) — 9 cells total. The dominant
    /// (interior-oh × interior-ow) cell runs branch-free with manual
    /// AVX2/FMA Vector256&lt;double&gt; (4-wide ow) and 9 vector
    /// accumulators per (oc, ic). Boundary cells (3% of work at typical
    /// 224×224 spatials) are scalar.
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3BackwardKernelOneOcDouble(
        [ReadOnlyOperand] double* gradOutput, [ReadOnlyOperand] double* input, double* gradKernel,
        int oc, int batch, int inChannels, int outChannels,
        int height, int width, int outHeight, int outWidth,
        int gradOutBatchStride, int inputBatchStride, int outputSize)
    {
        // gradKernel layout: [oc, ic, kh, kw] → flat index = ((oc*inC + ic)*3 + kh)*3 + kw
        double* gkOcBase = gradKernel + oc * inChannels * 9;

        // Interior column range (ow where all 3 kw positions are in
        // bounds): [1, outWidth - 1). SIMD chunk size = 4 doubles.
        int interiorWStart = 1;
        int interiorWEnd = outWidth - 1;
        int interiorWSpan = (interiorWEnd > interiorWStart) ? interiorWEnd - interiorWStart : 0;
        int simdSteps = interiorWSpan / 4;
        int simdEnd = interiorWStart + simdSteps * 4;
        bool useSimd = UseAvx2 && UseFma && simdSteps > 0;

        // Interior row range (oh where all 3 kh positions are in bounds):
        // [1, outHeight - 1).
        int interiorOhStart = 1;
        int interiorOhEnd = outHeight - 1;

        for (int ic = 0; ic < inChannels; ic++)
        {
            // 9 SIMD accumulators (interior contributions) + 9 scalar
            // accumulators (boundary contributions). Final result merges
            // the horizontal sums with the scalars.
            Vector256<double> v00 = Vector256<double>.Zero, v01 = Vector256<double>.Zero, v02 = Vector256<double>.Zero;
            Vector256<double> v10 = Vector256<double>.Zero, v11 = Vector256<double>.Zero, v12 = Vector256<double>.Zero;
            Vector256<double> v20 = Vector256<double>.Zero, v21 = Vector256<double>.Zero, v22 = Vector256<double>.Zero;
            double a00 = 0, a01 = 0, a02 = 0;
            double a10 = 0, a11 = 0, a12 = 0;
            double a20 = 0, a21 = 0, a22 = 0;

            for (int b = 0; b < batch; b++)
            {
                double* goBase = gradOutput + b * gradOutBatchStride + oc * outputSize;
                double* inBase = input + b * inputBatchStride + ic * height * width;

                // ============================================================
                // Top boundary row (oh = 0): kh=0 (ih=-1) invalid; only the
                // mid + bot rows contribute. Always scalar (single row,
                // boundary handling is cheap relative to interior).
                // ============================================================
                if (outHeight > 0)
                {
                    double* goRow = goBase;
                    double* inMid = inBase;                  // ih = 0
                    bool botValid0 = outHeight > 1;
                    double* inBot = botValid0 ? inBase + width : null;
                    for (int ow = 0; ow < outWidth; ow++)
                    {
                        double g = goRow[ow];
                        bool leftValid = ow >= 1;
                        bool rightValid = ow < outWidth - 1;
                        if (leftValid)  a10 += g * inMid[ow - 1];
                                        a11 += g * inMid[ow];
                        if (rightValid) a12 += g * inMid[ow + 1];
                        if (botValid0)
                        {
                            if (leftValid)  a20 += g * inBot[ow - 1];
                                            a21 += g * inBot[ow];
                            if (rightValid) a22 += g * inBot[ow + 1];
                        }
                    }
                }

                // ============================================================
                // Interior rows (oh ∈ [1, outHeight - 1)): all 3 kh
                // positions are in bounds. Each row is split into
                // (left boundary col, SIMD interior, scalar interior tail,
                // right boundary col). The SIMD inner is BRANCH-FREE — 9
                // unconditional Vector256<double> FMAs per 4-wide ow chunk.
                // ============================================================
                for (int oh = interiorOhStart; oh < interiorOhEnd; oh++)
                {
                    double* goRow = goBase + oh * outWidth;
                    double* inTop = inBase + (oh - 1) * width;
                    double* inMid = inBase + oh * width;
                    double* inBot = inBase + (oh + 1) * width;

                    // Left boundary col (ow=0): kw=0 (iw=-1) invalid.
                    if (outWidth > 0)
                    {
                        double g = goRow[0];
                        a01 += g * inTop[0]; if (outWidth > 1) a02 += g * inTop[1];
                        a11 += g * inMid[0]; if (outWidth > 1) a12 += g * inMid[1];
                        a21 += g * inBot[0]; if (outWidth > 1) a22 += g * inBot[1];
                    }

                    // Interior SIMD: ow ∈ [interiorWStart, simdEnd) step 4,
                    // all 9 positions in bounds. Branch-free hot path.
                    int ow2 = interiorWStart;
                    if (useSimd)
                    {
                        for (; ow2 < simdEnd; ow2 += 4)
                        {
                            int iwLeft = ow2 - 1;
                            Vector256<double> g = Avx.LoadVector256(goRow + ow2);

                            v00 = Fma.MultiplyAdd(g, Avx.LoadVector256(inTop + iwLeft),     v00);
                            v01 = Fma.MultiplyAdd(g, Avx.LoadVector256(inTop + ow2),        v01);
                            v02 = Fma.MultiplyAdd(g, Avx.LoadVector256(inTop + ow2 + 1),    v02);

                            v10 = Fma.MultiplyAdd(g, Avx.LoadVector256(inMid + iwLeft),     v10);
                            v11 = Fma.MultiplyAdd(g, Avx.LoadVector256(inMid + ow2),        v11);
                            v12 = Fma.MultiplyAdd(g, Avx.LoadVector256(inMid + ow2 + 1),    v12);

                            v20 = Fma.MultiplyAdd(g, Avx.LoadVector256(inBot + iwLeft),     v20);
                            v21 = Fma.MultiplyAdd(g, Avx.LoadVector256(inBot + ow2),        v21);
                            v22 = Fma.MultiplyAdd(g, Avx.LoadVector256(inBot + ow2 + 1),    v22);
                        }
                    }

                    // Scalar tail (ow ∈ [simdEnd, interiorWEnd)).
                    for (; ow2 < interiorWEnd; ow2++)
                    {
                        double g = goRow[ow2];
                        int iwLeft = ow2 - 1, iwRight = ow2 + 1;
                        a00 += g * inTop[iwLeft]; a01 += g * inTop[ow2]; a02 += g * inTop[iwRight];
                        a10 += g * inMid[iwLeft]; a11 += g * inMid[ow2]; a12 += g * inMid[iwRight];
                        a20 += g * inBot[iwLeft]; a21 += g * inBot[ow2]; a22 += g * inBot[iwRight];
                    }

                    // Right boundary col (ow=outWidth-1): kw=2 (iw=outWidth) invalid.
                    if (outWidth > 1)
                    {
                        int owLast = outWidth - 1;
                        double g = goRow[owLast];
                        a00 += g * inTop[owLast - 1]; a01 += g * inTop[owLast];
                        a10 += g * inMid[owLast - 1]; a11 += g * inMid[owLast];
                        a20 += g * inBot[owLast - 1]; a21 += g * inBot[owLast];
                    }
                }

                // ============================================================
                // Bottom boundary row (oh = outHeight - 1): kh=2 (ih=outH)
                // invalid; only top + mid contribute. Always scalar.
                // ============================================================
                if (outHeight > 1)
                {
                    int oh = outHeight - 1;
                    double* goRow = goBase + oh * outWidth;
                    double* inTop = inBase + (oh - 1) * width;
                    double* inMid = inBase + oh * width;
                    for (int ow = 0; ow < outWidth; ow++)
                    {
                        double g = goRow[ow];
                        bool leftValid = ow >= 1;
                        bool rightValid = ow < outWidth - 1;
                        if (leftValid)  a00 += g * inTop[ow - 1];
                                        a01 += g * inTop[ow];
                        if (rightValid) a02 += g * inTop[ow + 1];
                        if (leftValid)  a10 += g * inMid[ow - 1];
                                        a11 += g * inMid[ow];
                        if (rightValid) a12 += g * inMid[ow + 1];
                    }
                }
            }

            // Horizontal-sum the SIMD accumulators and combine with the
            // boundary scalars to produce the 9 final kernel-gradient
            // entries for this (oc, ic).
            double* gkIcBase = gkOcBase + ic * 9;
            gkIcBase[0] = a00 + HorizontalSumDouble(v00);
            gkIcBase[1] = a01 + HorizontalSumDouble(v01);
            gkIcBase[2] = a02 + HorizontalSumDouble(v02);
            gkIcBase[3] = a10 + HorizontalSumDouble(v10);
            gkIcBase[4] = a11 + HorizontalSumDouble(v11);
            gkIcBase[5] = a12 + HorizontalSumDouble(v12);
            gkIcBase[6] = a20 + HorizontalSumDouble(v20);
            gkIcBase[7] = a21 + HorizontalSumDouble(v21);
            gkIcBase[8] = a22 + HorizontalSumDouble(v22);
        }
    }

    [MethodImpl(HotInline)]
    private static double HorizontalSumDouble(Vector256<double> v)
    {
        var lo = v.GetLower();          // lanes [0, 1]
        var hi = v.GetUpper();          // lanes [2, 3]
        var pair = Sse2.Add(lo, hi);    // [0+2, 1+3]
        return pair.GetElement(0) + pair.GetElement(1);
    }

    /// <summary>
    /// Check if SIMD-optimized convolution is available for this configuration.
    /// </summary>
    public static bool CanUseSimdConv(int kernelH, int kernelW, int strideH, int strideW)
    {
        // SIMD convolution requires AVX2 and works best with stride=1
        if (!UseAvx2)
        {
            return false;
        }

        // Optimized for common kernel sizes with stride=1
        return (kernelH == 3 && kernelW == 3 && strideH == 1 && strideW == 1) ||
               (kernelH == 1 && kernelW == 1 && strideH == 1 && strideW == 1);
    }

    /// <summary>
    /// Performs 3x3 convolution with stride=1 using AVX2 intrinsics.
    /// </summary>
    public static unsafe void Conv3x3Stride1(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel, float* output,
        int batch, int inChannels, int height, int width,
        int outChannels, int padH, int padW, int dilationH, int dilationW)
    {
        int outHeight = height + 2 * padH - (dilationH * 2 + 1) + 1;
        int outWidth = width + 2 * padW - (dilationW * 2 + 1) + 1;
        int outputSize = outHeight * outWidth;

        // Default (Auto) route: every output position on the SIMD path, over a zero-padded copy of each image.
        // The OcBlock kernels below only vectorize the interior 8-column chunks and fall to a scalar, bounds-checked
        // loop for the border rows, border columns and the column tail. On small maps that scalar loop is most of
        // the work (14x14: 100 of 196 outputs), so it, not the FMA count, set the cost of the conv. An explicit
        // AIDOTNET_CONV3X3_VARIANT keeps the legacy kernels reachable for A/B.
        if (UseFma && dilationH == 1 && dilationW == 1 && ActiveConv3x3Variant == Conv3x3Variant.Auto
            && outHeight > 0 && outWidth > 0)
        {
            Conv3x3Stride1PaddedTiled(input, kernel, output, batch, inChannels, height, width,
                outChannels, padH, padW, outHeight, outWidth);
            return;
        }

        // #209 close-parity A/B: select Conv3x3 variant.
        // Pad=1 dilation=1 are required by the OcBlock kernels.
        bool padOneNoDilation = padH == 1 && padW == 1 && dilationH == 1 && dilationW == 1;
        bool canUseBlock4 = UseFma && padOneNoDilation && outChannels >= 4 && (outChannels & 3) == 0;
        bool canUseBlock2 = UseFma && padOneNoDilation && outChannels >= 2 && (outChannels & 1) == 0;

        // Auto policy: tasks are (batch item, channel block) pairs, so the whole batch feeds the pool. Prefer the
        // widest block that still gives every core a task: a wider block reuses each loaded input row across more
        // register-resident accumulators.
        Conv3x3Variant variant = ActiveConv3x3Variant;
        if (variant == Conv3x3Variant.Auto)
        {
            long cores = Math.Max(1, Environment.ProcessorCount);
            if (canUseBlock4 && (long)batch * (outChannels / 4) >= cores)
                variant = Conv3x3Variant.Block4;
            else if (canUseBlock2 && (long)batch * (outChannels / 2) >= cores)
                variant = Conv3x3Variant.Block2;
            else
                variant = Conv3x3Variant.PerChannel;
        }
        // Fallback if requested variant not applicable (wrong shape).
        if (variant == Conv3x3Variant.Block4 && !canUseBlock4) variant = Conv3x3Variant.PerChannel;
        if (variant == Conv3x3Variant.Block2 && !canUseBlock2) variant = Conv3x3Variant.PerChannel;

        // One flat parallel loop over (batch item, channel block). #642 gated on per-task work so deep
        // small-spatial convs fan out; but each batch item was still dispatched separately, so a small layer
        // (16 channels at 28x28: ~7K FMAs per task) never passed the gate and the whole batch ran on one
        // thread. Gate on the conv's total work instead and let the pool stride the tasks. MaxDegreeOfParallelism
        // pinned to 1 still means serial.
        int channelsPerTask = variant == Conv3x3Variant.Block4 ? 4
                            : variant == Conv3x3Variant.Block2 ? 2 : 1;
        int numConvTasks = outChannels / channelsPerTask;
        int totalTasks = checked(batch * numConvTasks);
        long totalFmas = (long)batch * outChannels * inChannels * outputSize * 9L;
        bool useParallel = totalTasks >= 2
                          && totalFmas >= MinParallelConvFmas
                          && CpuParallelSettings.MaxDegreeOfParallelism > 1;
        long inputBatchStride = (long)inChannels * height * width;
        long outputBatchStride = (long)outChannels * outputSize;
        long kernelTaskStride = (long)channelsPerTask * inChannels * 9;
        long outputTaskStride = (long)channelsPerTask * outputSize;

        [MethodImpl(Hot)]
        void RunTask(int task)
        {
            int b = task / numConvTasks, block = task - b * numConvTasks;
            float* inputBatch = input + b * inputBatchStride;
            float* outputTask = output + b * outputBatchStride + block * outputTaskStride;
            float* kernelTask = kernel + block * kernelTaskStride;
            if (variant == Conv3x3Variant.Block4)
                Conv3x3Stride1Pad1_OcBlock4(inputBatch, kernelTask, outputTask,
                    inChannels, height, width, outHeight, outWidth);
            else if (variant == Conv3x3Variant.Block2)
                Conv3x3Stride1Pad1_OcBlock2(inputBatch, kernelTask, outputTask,
                    inChannels, height, width, outHeight, outWidth);
            else
                Conv3x3Stride1SingleChannel(inputBatch, kernelTask, outputTask,
                    inChannels, height, width, outHeight, outWidth,
                    padH, padW, dilationH, dilationW);
        }

        if (useParallel)
            CpuParallelSettings.LightweightParallel(totalTasks, RunTask);
        else
            for (int task = 0; task < totalTasks; task++) RunTask(task);
    }

    /// <summary>
    /// The bias add and optional ReLU a <see cref="Conv3x3Stride1PaddedTiled"/> task applies to an output chunk as
    /// it stores it (<c>max(conv + bias[oc], +0)</c>), so a conv followed by a channel-bias add and a ReLU writes
    /// its final activation in one pass instead of writing the conv output and re-reading it.
    /// </summary>
    private readonly struct ConvStoreEpilogue
    {
        public readonly bool Active;
        public readonly bool Relu;
        public readonly Vector256<float> Bias0;
        public readonly Vector256<float> Bias1;

        public ConvStoreEpilogue(float bias0, float bias1, bool relu)
        {
            Active = true;
            Relu = relu;
            Bias0 = Vector256.Create(bias0);
            Bias1 = Vector256.Create(bias1);
        }
    }

    /// <summary>
    /// <c>output[n, oc] = act(conv3x3(input)[n, oc] + bias[oc])</c> with <c>act</c> = ReLU or identity, in one pass,
    /// when <see cref="Conv3x3Stride1"/> would run this convolution on its padded tiled FMA route (stride 1,
    /// dilation 1, the default variant). Returns false, writing nothing, otherwise; the caller then runs the
    /// convolution and the epilogue separately.
    /// </summary>
    /// <remarks>
    /// Bit-identical to the convolution followed by <c>CpuEngine.ChannelBiasActivationInto</c>: the conv sum is the
    /// same register value the plain kernel stores, then <c>sum + bias</c> and <c>max(x, +0)</c> exactly as that
    /// epilogue computes them, so a NaN or -0 sum becomes +0 under ReLU.
    /// </remarks>
    internal static unsafe bool TryConv3x3Stride1BiasActivation(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel, [ReadOnlyOperand] float* bias, float* output,
        int batch, int inChannels, int height, int width,
        int outChannels, int padH, int padW, int dilationH, int dilationW, bool relu)
    {
        int outHeight = height + 2 * padH - (dilationH * 2 + 1) + 1;
        int outWidth = width + 2 * padW - (dilationW * 2 + 1) + 1;
        if (!(UseFma && dilationH == 1 && dilationW == 1 && ActiveConv3x3Variant == Conv3x3Variant.Auto
              && outHeight > 0 && outWidth > 0))
            return false;
        Conv3x3Stride1PaddedTiled(input, kernel, output, batch, inChannels, height, width,
            outChannels, padH, padW, outHeight, outWidth, bias, relu);
        return true;
    }

    /// <summary>
    /// 3x3 stride-1 dilation-1 convolution (any padding) computed entirely with AVX2 FMAs. Each task copies one
    /// image into a zero-padded scratch whose row stride is a whole number of 8-wide column chunks plus the two
    /// halo columns, so every output position (borders included) is an unconditional vector FMA chain and the
    /// last, partial column chunk is written with a masked store. Each kernel call holds TWO output channels x
    /// FOUR output rows of accumulators (8 ymm) plus the six broadcast weights of one kernel row (6 ymm): one
    /// input vector load feeds two FMAs and one weight broadcast is reused across four rows.
    /// </summary>
    /// <remarks>
    /// Per output element the reduction order is input channel, then kernel row, then kernel column, with one FMA
    /// per tap -- the same order as the interior path of the OcBlock kernels, so interior outputs are
    /// bit-identical to them; padded taps add an exact 0. Tasks are (image, run of output-channel pairs) and each
    /// output element is written by exactly one task, so the result does not depend on the thread count.
    /// </remarks>
    private static unsafe void Conv3x3Stride1PaddedTiled(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel, float* output,
        int batch, int inChannels, int height, int width,
        int outChannels, int padH, int padW, int outHeight, int outWidth,
        [ReadOnlyOperand] float* bias = null, bool relu = false)
    {
        int colChunks = (outWidth + 7) >> 3;
        int paddedW = colChunks * 8 + 2;
        int paddedH = outHeight + 2;
        int plane = paddedH * paddedW;
        int imageLen = checked(inChannels * plane);
        int ocPairs = (outChannels + 1) >> 1;
        int outPlane = outHeight * outWidth;
        long inputImage = (long)inChannels * height * width;
        long outputImage = (long)outChannels * outPlane;
        int kernelPerOc = inChannels * 9;

        // Give the pool ~4 tasks per participant, but keep whole runs of channel pairs per task so the image
        // padding (inChannels * plane copies) is amortized over as many output channels as the split allows.
        long participants = Math.Max(1, CpuParallelSettings.MaxDegreeOfParallelism);
        int pairsPerTask = (int)Math.Max(1, Math.Min(ocPairs, (long)batch * ocPairs / (4 * participants)));
        int groups = (ocPairs + pairsPerTask - 1) / pairsPerTask;
        int totalTasks = checked(batch * groups);
        long totalFmas = (long)batch * outChannels * inChannels * outPlane * 9L;
        bool useParallel = totalTasks >= 2 && totalFmas >= MinParallelConvFmas && CpuParallelSettings.MaxDegreeOfParallelism > 1;

        [MethodImpl(Hot)]
        void RunTask(int task)
        {
            int b = task / groups, g = task - b * groups;
            // Rented per task (#1096 follow-up): a [ThreadStatic] cache was never released, so every pool thread kept
            // its largest padded image for the life of the process. The shared pool keeps a per-thread copy just as
            // cheaply between tasks and trims it under memory pressure. PadImageForConv3x3 writes every element,
            // borders included, so a recycled array needs no clearing.
            var scratch = System.Buffers.ArrayPool<float>.Shared.Rent(imageLen);
            try
            {
                fixed (float* padded = scratch)
                {
                    PadImageForConv3x3(input + b * inputImage, padded, inChannels, height, width,
                        padH, padW, paddedH, paddedW);
                    float* outImage = output + b * outputImage;
                    int pairEnd = Math.Min(ocPairs, (g + 1) * pairsPerTask);
                    for (int pair = g * pairsPerTask; pair < pairEnd; pair++)
                    {
                        int oc0 = pair * 2;
                        // An odd last channel runs the pair kernel with itself as the partner and drops the copy.
                        bool hasSecond = oc0 + 1 < outChannels;
                        float* k0 = kernel + (long)oc0 * kernelPerOc;
                        float* k1 = hasSecond ? k0 + kernelPerOc : k0;
                        float* o0 = outImage + (long)oc0 * outPlane;
                        float* o1 = hasSecond ? o0 + outPlane : null;
                        var epilogue = bias == null
                            ? default
                            : new ConvStoreEpilogue(bias[oc0], hasSecond ? bias[oc0 + 1] : bias[oc0], relu);
                        Conv3x3PairPlane(padded, plane, paddedW, k0, k1, inChannels, o0, o1,
                            outHeight, outWidth, colChunks, epilogue);
                    }
                }
            }
            finally
            {
                System.Buffers.ArrayPool<float>.Shared.Return(scratch);
            }
        }

        if (useParallel)
            CpuParallelSettings.LightweightParallel(totalTasks, RunTask);
        else
            for (int task = 0; task < totalTasks; task++) RunTask(task);
    }

    /// <summary>True when <see cref="Conv3x3KernelGradStride1"/> can run (AVX2 + FMA).</summary>
    internal static bool CanUseDirectKernelGrad => UseAvx2 && UseFma;

    /// <summary>
    /// Kernel gradient of a 3x3 stride-1 dilation-1 convolution (any padding), computed directly with AVX2 FMAs:
    /// <c>dK[oc, ic, kh, kw] = sum_b sum_oh sum_ow dY[b, oc, oh, ow] * Xpad[b, ic, oh + kh, ow + kw]</c>.
    /// Every image is first copied into the same zero-padded layout the forward kernel uses, then each task owns
    /// one (oc, ic) pair: nine vector accumulators (one per tap) run over every image, row and 8-wide column chunk
    /// (the last, partial chunk's gradient is loaded masked so columns past the row contribute nothing), and are
    /// reduced to the nine outputs at the end. Writes or (with <paramref name="accumulate"/>) adds into dK.
    /// </summary>
    /// <remarks>
    /// This replaces, for small per-image work, an im2col plus one native GEMM PER IMAGE fanned across the pool:
    /// the native calls serialise on the process-wide native compute gate, and every image's partial result was
    /// copied into a fresh array and summed on one thread. Here each dK element is produced by exactly one task in
    /// a fixed order (lane-wise over the images, row pairs, chunks and the pair's two rows; then lanes 0..7; then taps), so the result does
    /// not depend on the thread count and is identical from run to run.
    /// </remarks>
    internal static unsafe void Conv3x3KernelGradStride1(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* gradOutput, float* gradKernel,
        int batch, int inChannels, int height, int width,
        int outChannels, int padH, int padW, int outHeight, int outWidth, bool accumulate)
    {
        int colChunks = (outWidth + 7) >> 3;
        int paddedW = colChunks * 8 + 2;
        int paddedH = outHeight + 2;
        int plane = paddedH * paddedW;
        long paddedImage = (long)inChannels * plane;
        long inputImage = (long)inChannels * height * width;
        int outPlane = outHeight * outWidth;
        long gradImage = (long)outChannels * outPlane;
        long paddedLen = checked(batch * paddedImage);
        int tailValid = outWidth - (colChunks - 1) * 8;
        var tailMask = Vector256.LessThan(
            Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7), Vector256.Create(tailValid)).AsSingle();

        var pool = System.Buffers.ArrayPool<float>.Shared;
        float[] paddedArr = pool.Rent(checked((int)paddedLen));
        try
        {
            fixed (float* padded = paddedArr)
            {
                float* paddedBase = padded;
                long padWork = paddedLen;
                if (batch > 1 && padWork >= MinParallelPadElements && CpuParallelSettings.MaxDegreeOfParallelism > 1)
                    CpuParallelSettings.LightweightParallel(batch, [MethodImpl(Hot)] (int b) =>
                        PadImageForConv3x3(input + b * inputImage, paddedBase + b * paddedImage, inChannels, height,
                            width, padH, padW, paddedH, paddedW));
                else
                    for (int b = 0; b < batch; b++)
                        PadImageForConv3x3(input + b * inputImage, paddedBase + b * paddedImage, inChannels, height,
                            width, padH, padW, paddedH, paddedW);

                // Tasks are blocks of (output channel, input channel) pairs. A task walks the images once and, per
                // image, runs every pair of its block, parking each pair's nine accumulators in an L1 scratch between
                // images, so an input plane and a gradient plane are fetched once per block instead of once per pair
                // (a pair-per-task split streamed every image's planes from L2/L3 for each of the oc x ic pairs). Every
                // accumulator still sums lane-wise over images, rows and chunks in the same order: bit-identical.
                long targetTasks = 2L * Math.Max(1, CpuParallelSettings.MaxDegreeOfParallelism);
                int ocBlock = 1, icBlock = 1;
                while (ocBlock < MaxKernelGradOcBlock
                       && (long)((outChannels + 2 * ocBlock - 1) / (2 * ocBlock)) * inChannels >= targetTasks)
                    ocBlock *= 2;
                while (icBlock < MaxKernelGradIcBlock
                       && (long)((outChannels + ocBlock - 1) / ocBlock) * ((inChannels + 2 * icBlock - 1) / (2 * icBlock)) >= targetTasks)
                    icBlock *= 2;
                int ocBlocks = (outChannels + ocBlock - 1) / ocBlock, icBlocks = (inChannels + icBlock - 1) / icBlock;
                int tasks = checked(ocBlocks * icBlocks);
                long totalFmas = (long)outChannels * inChannels * batch * outPlane * 9L;
                [MethodImpl(Hot)]
                void RunTask(int task)
                {
                    int ob = task / icBlocks, ib = task - ob * icBlocks;
                    int oc0 = ob * ocBlock, oc1 = Math.Min(outChannels, oc0 + ocBlock);
                    int ic0 = ib * icBlock, ic1 = Math.Min(inChannels, ic0 + icBlock);
                    int icCount = ic1 - ic0;
                    int slots = (oc1 - oc0) * icCount * 9;
                    Vector256<float>* acc = stackalloc Vector256<float>[slots];
                    for (int i = 0; i < slots; i++) acc[i] = Vector256<float>.Zero;
                    for (int b = 0; b < batch; b++)
                    {
                        for (int oc = oc0; oc < oc1; oc++)
                        {
                            float* gPlane = gradOutput + b * gradImage + (long)oc * outPlane;
                            for (int ic = ic0; ic < ic1; ic++)
                            {
                                float* xPlane = paddedBase + b * paddedImage + (long)ic * plane;
                                Vector256<float>* s = acc + ((oc - oc0) * icCount + (ic - ic0)) * 9;
                                var a0 = s[0]; var a1 = s[1]; var a2 = s[2];
                                var a3 = s[3]; var a4 = s[4]; var a5 = s[5];
                                var a6 = s[6]; var a7 = s[7]; var a8 = s[8];
                                // Two output rows per pass share input rows 1 and 2 of their windows: 14 loads feed
                                // 18 FMAs (one row alone: 10 loads for 9).
                                int oh = 0;
                                for (; oh + 2 <= outHeight; oh += 2)
                                {
                                    float* gRow = gPlane + oh * outWidth;
                                    float* gRow1 = gRow + outWidth;
                                    float* r0 = xPlane + oh * paddedW;
                                    float* r1 = r0 + paddedW;
                                    float* r2 = r1 + paddedW;
                                    float* r3 = r2 + paddedW;
                                    for (int c = 0; c < colChunks; c++)
                                    {
                                        int ow = c * 8;
                                        Vector256<float> g, h;
                                        if (c < colChunks - 1 || tailValid == 8)
                                        {
                                            g = Avx.LoadVector256(gRow + ow);
                                            h = Avx.LoadVector256(gRow1 + ow);
                                        }
                                        else
                                        {
                                            g = Avx.MaskLoad(gRow + ow, tailMask);
                                            h = Avx.MaskLoad(gRow1 + ow, tailMask);
                                        }
                                        var x = Avx.LoadVector256(r0 + ow); a0 = Fma.MultiplyAdd(g, x, a0);
                                        x = Avx.LoadVector256(r0 + ow + 1); a1 = Fma.MultiplyAdd(g, x, a1);
                                        x = Avx.LoadVector256(r0 + ow + 2); a2 = Fma.MultiplyAdd(g, x, a2);
                                        x = Avx.LoadVector256(r1 + ow); a3 = Fma.MultiplyAdd(g, x, a3); a0 = Fma.MultiplyAdd(h, x, a0);
                                        x = Avx.LoadVector256(r1 + ow + 1); a4 = Fma.MultiplyAdd(g, x, a4); a1 = Fma.MultiplyAdd(h, x, a1);
                                        x = Avx.LoadVector256(r1 + ow + 2); a5 = Fma.MultiplyAdd(g, x, a5); a2 = Fma.MultiplyAdd(h, x, a2);
                                        x = Avx.LoadVector256(r2 + ow); a6 = Fma.MultiplyAdd(g, x, a6); a3 = Fma.MultiplyAdd(h, x, a3);
                                        x = Avx.LoadVector256(r2 + ow + 1); a7 = Fma.MultiplyAdd(g, x, a7); a4 = Fma.MultiplyAdd(h, x, a4);
                                        x = Avx.LoadVector256(r2 + ow + 2); a8 = Fma.MultiplyAdd(g, x, a8); a5 = Fma.MultiplyAdd(h, x, a5);
                                        x = Avx.LoadVector256(r3 + ow); a6 = Fma.MultiplyAdd(h, x, a6);
                                        x = Avx.LoadVector256(r3 + ow + 1); a7 = Fma.MultiplyAdd(h, x, a7);
                                        x = Avx.LoadVector256(r3 + ow + 2); a8 = Fma.MultiplyAdd(h, x, a8);
                                    }
                                }
                                for (; oh < outHeight; oh++)
                                {
                                    float* gRow = gPlane + oh * outWidth;
                                    float* r0 = xPlane + oh * paddedW;
                                    float* r1 = r0 + paddedW;
                                    float* r2 = r1 + paddedW;
                                    for (int c = 0; c < colChunks; c++)
                                    {
                                        int ow = c * 8;
                                        var g = c < colChunks - 1 || tailValid == 8
                                            ? Avx.LoadVector256(gRow + ow)
                                            : Avx.MaskLoad(gRow + ow, tailMask);
                                        a0 = Fma.MultiplyAdd(g, Avx.LoadVector256(r0 + ow), a0);
                                        a1 = Fma.MultiplyAdd(g, Avx.LoadVector256(r0 + ow + 1), a1);
                                        a2 = Fma.MultiplyAdd(g, Avx.LoadVector256(r0 + ow + 2), a2);
                                        a3 = Fma.MultiplyAdd(g, Avx.LoadVector256(r1 + ow), a3);
                                        a4 = Fma.MultiplyAdd(g, Avx.LoadVector256(r1 + ow + 1), a4);
                                        a5 = Fma.MultiplyAdd(g, Avx.LoadVector256(r1 + ow + 2), a5);
                                        a6 = Fma.MultiplyAdd(g, Avx.LoadVector256(r2 + ow), a6);
                                        a7 = Fma.MultiplyAdd(g, Avx.LoadVector256(r2 + ow + 1), a7);
                                        a8 = Fma.MultiplyAdd(g, Avx.LoadVector256(r2 + ow + 2), a8);
                                    }
                                }
                                s[0] = a0; s[1] = a1; s[2] = a2;
                                s[3] = a3; s[4] = a4; s[5] = a5;
                                s[6] = a6; s[7] = a7; s[8] = a8;
                            }
                        }
                    }
                    for (int oc = oc0; oc < oc1; oc++)
                    {
                        for (int ic = ic0; ic < ic1; ic++)
                        {
                            Vector256<float>* s = acc + ((oc - oc0) * icCount + (ic - ic0)) * 9;
                            float* dst = gradKernel + ((long)oc * inChannels + ic) * 9;
                            for (int k = 0; k < 9; k++) StoreKernelGradTap(dst + k, s[k], accumulate);
                        }
                    }
                }

                if (tasks >= 2 && totalFmas >= MinParallelConvFmas && CpuParallelSettings.MaxDegreeOfParallelism > 1)
                    CpuParallelSettings.LightweightParallel(tasks, RunTask);
                else
                    for (int task = 0; task < tasks; task++) RunTask(task);
            }
        }
        finally
        {
            pool.Return(paddedArr);
        }
    }

    /// <summary>Reduces one tap's eight lanes in lane order (0..7) and stores or adds it.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StoreKernelGradTap(float* dst, Vector256<float> acc, bool accumulate)
    {
        float s = acc.GetElement(0);
        s += acc.GetElement(1); s += acc.GetElement(2); s += acc.GetElement(3);
        s += acc.GetElement(4); s += acc.GetElement(5); s += acc.GetElement(6); s += acc.GetElement(7);
        *dst = accumulate ? *dst + s : s;
    }
    /// <summary>Copies one [channels, height, width] image into a zero-bordered [channels, paddedH, paddedW] plane set.</summary>
    [MethodImpl(Hot)]
    private static unsafe void PadImageForConv3x3(
        [ReadOnlyOperand] float* src, float* dst, int channels, int height, int width,
        int padH, int padW, int paddedH, int paddedW)
    {
        int right = paddedW - padW - width;
        long rowBytes = (long)width * sizeof(float);
        for (int c = 0; c < channels; c++)
        {
            float* srcPlane = src + (long)c * height * width;
            float* dstPlane = dst + (long)c * paddedH * paddedW;
            for (int r = 0; r < paddedH; r++)
            {
                float* dstRow = dstPlane + (long)r * paddedW;
                int ih = r - padH;
                if ((uint)ih >= (uint)height)
                {
                    new Span<float>(dstRow, paddedW).Clear();
                    continue;
                }
                if (padW > 0) new Span<float>(dstRow, padW).Clear();
                Buffer.MemoryCopy(srcPlane + (long)ih * width, dstRow + padW, rowBytes, rowBytes);
                if (right > 0) new Span<float>(dstRow + padW + width, right).Clear();
            }
        }
    }

    /// <summary>
    /// Writes one or two full output planes from a padded image (see <see cref="Conv3x3Stride1PaddedTiled"/>).
    /// <paramref name="out1"/> null means single-channel: the pair kernel runs with k1 == k0 and the second copy
    /// is discarded.
    /// </summary>
    [MethodImpl(Hot)]
    private static unsafe void Conv3x3PairPlane(
        float* padded, int plane, int paddedW, [ReadOnlyOperand] float* k0, [ReadOnlyOperand] float* k1, int inChannels,
        float* out0, float* out1, int outHeight, int outWidth, int colChunks, ConvStoreEpilogue epilogue)
    {
        int tailValid = outWidth - (colChunks - 1) * 8;
        var tailMask = Vector256.LessThan(
            Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7), Vector256.Create(tailValid)).AsSingle();
        for (int c = 0; c < colChunks; c++)
        {
            int ow = c * 8;
            bool full = c < colChunks - 1 || tailValid == 8;
            int oh = 0;
            for (; oh + 4 <= outHeight; oh += 4)
                Conv3x3PairRows4(padded + oh * paddedW + ow, plane, paddedW, k0, k1, inChannels,
                    out0 + oh * outWidth + ow, out1 == null ? null : out1 + oh * outWidth + ow,
                    outWidth, full, tailMask, epilogue);
            for (; oh < outHeight; oh++)
                Conv3x3PairRow1(padded + oh * paddedW + ow, plane, paddedW, k0, k1, inChannels,
                    out0 + oh * outWidth + ow, out1 == null ? null : out1 + oh * outWidth + ow,
                    full, tailMask, epilogue);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StoreConvChunk(float* dst, Vector256<float> v, bool full, Vector256<float> mask,
        in ConvStoreEpilogue epilogue, bool second)
    {
        if (epilogue.Active)
        {
            // value + bias, then ReLU: the channel-bias add's operand order and the ReLU kernel's NaN-keeping form.
            v = Avx.Add(v, second ? epilogue.Bias1 : epilogue.Bias0);
            if (epilogue.Relu) v = SimdKernels.ReluNaN256(v);
        }
        if (full) Avx.Store(dst, v);
        else Avx.MaskStore(dst, mask, v);
    }

    /// <summary>Two output channels x four output rows x one 8-wide column chunk.</summary>
    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3PairRows4(
        float* src, int plane, int paddedW, [ReadOnlyOperand] float* k0, [ReadOnlyOperand] float* k1, int inChannels,
        float* dst0, float* dst1, int outWidth, bool full, Vector256<float> mask, in ConvStoreEpilogue epilogue)
    {
        var a0 = Vector256<float>.Zero; var a1 = Vector256<float>.Zero;
        var a2 = Vector256<float>.Zero; var a3 = Vector256<float>.Zero;
        var b0 = Vector256<float>.Zero; var b1 = Vector256<float>.Zero;
        var b2 = Vector256<float>.Zero; var b3 = Vector256<float>.Zero;
        for (int ic = 0; ic < inChannels; ic++)
        {
            float* s = src + (long)ic * plane;
            float* w0 = k0 + ic * 9;
            float* w1 = k1 + ic * 9;
            for (int kh = 0; kh < 3; kh++)
            {
                var p0 = Vector256.Create(w0[kh * 3]);
                var p1 = Vector256.Create(w0[kh * 3 + 1]);
                var p2 = Vector256.Create(w0[kh * 3 + 2]);
                var q0 = Vector256.Create(w1[kh * 3]);
                var q1 = Vector256.Create(w1[kh * 3 + 1]);
                var q2 = Vector256.Create(w1[kh * 3 + 2]);
                float* r = s + kh * paddedW;
                Vector256<float> x;
                x = Avx.LoadVector256(r);     a0 = Fma.MultiplyAdd(x, p0, a0); b0 = Fma.MultiplyAdd(x, q0, b0);
                x = Avx.LoadVector256(r + 1); a0 = Fma.MultiplyAdd(x, p1, a0); b0 = Fma.MultiplyAdd(x, q1, b0);
                x = Avx.LoadVector256(r + 2); a0 = Fma.MultiplyAdd(x, p2, a0); b0 = Fma.MultiplyAdd(x, q2, b0);
                r += paddedW;
                x = Avx.LoadVector256(r);     a1 = Fma.MultiplyAdd(x, p0, a1); b1 = Fma.MultiplyAdd(x, q0, b1);
                x = Avx.LoadVector256(r + 1); a1 = Fma.MultiplyAdd(x, p1, a1); b1 = Fma.MultiplyAdd(x, q1, b1);
                x = Avx.LoadVector256(r + 2); a1 = Fma.MultiplyAdd(x, p2, a1); b1 = Fma.MultiplyAdd(x, q2, b1);
                r += paddedW;
                x = Avx.LoadVector256(r);     a2 = Fma.MultiplyAdd(x, p0, a2); b2 = Fma.MultiplyAdd(x, q0, b2);
                x = Avx.LoadVector256(r + 1); a2 = Fma.MultiplyAdd(x, p1, a2); b2 = Fma.MultiplyAdd(x, q1, b2);
                x = Avx.LoadVector256(r + 2); a2 = Fma.MultiplyAdd(x, p2, a2); b2 = Fma.MultiplyAdd(x, q2, b2);
                r += paddedW;
                x = Avx.LoadVector256(r);     a3 = Fma.MultiplyAdd(x, p0, a3); b3 = Fma.MultiplyAdd(x, q0, b3);
                x = Avx.LoadVector256(r + 1); a3 = Fma.MultiplyAdd(x, p1, a3); b3 = Fma.MultiplyAdd(x, q1, b3);
                x = Avx.LoadVector256(r + 2); a3 = Fma.MultiplyAdd(x, p2, a3); b3 = Fma.MultiplyAdd(x, q2, b3);
            }
        }
        StoreConvChunk(dst0, a0, full, mask, epilogue, false);
        StoreConvChunk(dst0 + outWidth, a1, full, mask, epilogue, false);
        StoreConvChunk(dst0 + 2 * outWidth, a2, full, mask, epilogue, false);
        StoreConvChunk(dst0 + 3 * outWidth, a3, full, mask, epilogue, false);
        if (dst1 != null)
        {
            StoreConvChunk(dst1, b0, full, mask, epilogue, true);
            StoreConvChunk(dst1 + outWidth, b1, full, mask, epilogue, true);
            StoreConvChunk(dst1 + 2 * outWidth, b2, full, mask, epilogue, true);
            StoreConvChunk(dst1 + 3 * outWidth, b3, full, mask, epilogue, true);
        }
    }

    /// <summary>Two output channels x one output row x one 8-wide column chunk (the row remainder).</summary>
    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3PairRow1(
        float* src, int plane, int paddedW, [ReadOnlyOperand] float* k0, [ReadOnlyOperand] float* k1, int inChannels,
        float* dst0, float* dst1, bool full, Vector256<float> mask, in ConvStoreEpilogue epilogue)
    {
        var a = Vector256<float>.Zero;
        var b = Vector256<float>.Zero;
        for (int ic = 0; ic < inChannels; ic++)
        {
            float* s = src + (long)ic * plane;
            float* w0 = k0 + ic * 9;
            float* w1 = k1 + ic * 9;
            for (int kh = 0; kh < 3; kh++)
            {
                float* r = s + kh * paddedW;
                var x0 = Avx.LoadVector256(r);
                var x1 = Avx.LoadVector256(r + 1);
                var x2 = Avx.LoadVector256(r + 2);
                a = Fma.MultiplyAdd(x0, Vector256.Create(w0[kh * 3]), a);
                a = Fma.MultiplyAdd(x1, Vector256.Create(w0[kh * 3 + 1]), a);
                a = Fma.MultiplyAdd(x2, Vector256.Create(w0[kh * 3 + 2]), a);
                b = Fma.MultiplyAdd(x0, Vector256.Create(w1[kh * 3]), b);
                b = Fma.MultiplyAdd(x1, Vector256.Create(w1[kh * 3 + 1]), b);
                b = Fma.MultiplyAdd(x2, Vector256.Create(w1[kh * 3 + 2]), b);
            }
        }
        StoreConvChunk(dst0, a, full, mask, epilogue, false);
        if (dst1 != null) StoreConvChunk(dst1, b, full, mask, epilogue, true);
    }

    /// <summary>
    /// 2-oc-blocked variant of <see cref="Conv3x3Stride1Pad1_OcBlock4"/>.
    /// Holds 2 accumulators per chunk for better parallelism granularity
    /// when outChannels / 2 ≈ core count (e.g. outChannels=32 on 16 cores
    /// gives 16 tasks vs 8 with the 4-oc variant).
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3Stride1Pad1_OcBlock2(
        [ReadOnlyOperand] float* input,
        [ReadOnlyOperand] float* kBlock,   // [2, inChannels, 9]
        float* outBlock, // [2, outHeight, outWidth]
        int inChannels, int height, int width,
        int outHeight, int outWidth)
    {
        int ocStride = outHeight * outWidth;
        int icSpatialStride = height * width;

        for (int oc = 0; oc < 2; oc++)
            new Span<float>(outBlock + oc * ocStride, ocStride).Clear();

        for (int oc = 0; oc < 2; oc++)
        {
            float* outChan = outBlock + oc * ocStride;
            float* kChan = kBlock + oc * inChannels * 9;
            ProcessConv3x3BoundaryRowAllIc(input, kChan, outChan,
                inChannels, icSpatialStride, height, width, outWidth, oh: 0);
            if (outHeight > 1)
                ProcessConv3x3BoundaryRowAllIc(input, kChan, outChan,
                    inChannels, icSpatialStride, height, width, outWidth, oh: outHeight - 1);
        }

        for (int oh = 1; oh < outHeight - 1; oh++)
        {
            int ihTop = oh - 1;
            // Left boundary col
            for (int oc = 0; oc < 2; oc++)
            {
                float* outChan = outBlock + oc * ocStride;
                float* kChan = kBlock + oc * inChannels * 9;
                outChan[oh * outWidth + 0] = ScalarConv3x3At(input, kChan,
                    inChannels, icSpatialStride, height, width, oh, 0, 1, 1);
            }

            int owStart = 1, owEnd = outWidth - 1;
            int owSimdEnd = owStart + ((owEnd - owStart) & ~7);

            for (int ow = owStart; ow < owSimdEnd; ow += 8)
            {
                int iw = ow - 1;
                var acc0 = Vector256<float>.Zero;
                var acc1 = Vector256<float>.Zero;

                for (int ic = 0; ic < inChannels; ic++)
                {
                    float* inputChan = input + ic * icSpatialStride;
                    var r0_0 = Avx.LoadVector256(inputChan + ihTop       * width + iw);
                    var r0_1 = Avx.LoadVector256(inputChan + ihTop       * width + iw + 1);
                    var r0_2 = Avx.LoadVector256(inputChan + ihTop       * width + iw + 2);
                    var r1_0 = Avx.LoadVector256(inputChan + (ihTop + 1) * width + iw);
                    var r1_1 = Avx.LoadVector256(inputChan + (ihTop + 1) * width + iw + 1);
                    var r1_2 = Avx.LoadVector256(inputChan + (ihTop + 1) * width + iw + 2);
                    var r2_0 = Avx.LoadVector256(inputChan + (ihTop + 2) * width + iw);
                    var r2_1 = Avx.LoadVector256(inputChan + (ihTop + 2) * width + iw + 1);
                    var r2_2 = Avx.LoadVector256(inputChan + (ihTop + 2) * width + iw + 2);

                    float* k0 = kBlock + 0 * inChannels * 9 + ic * 9;
                    float* k1 = kBlock + 1 * inChannels * 9 + ic * 9;

                    acc0 = Fma.MultiplyAdd(r0_0, Vector256.Create(k0[0]), acc0);
                    acc0 = Fma.MultiplyAdd(r0_1, Vector256.Create(k0[1]), acc0);
                    acc0 = Fma.MultiplyAdd(r0_2, Vector256.Create(k0[2]), acc0);
                    acc0 = Fma.MultiplyAdd(r1_0, Vector256.Create(k0[3]), acc0);
                    acc0 = Fma.MultiplyAdd(r1_1, Vector256.Create(k0[4]), acc0);
                    acc0 = Fma.MultiplyAdd(r1_2, Vector256.Create(k0[5]), acc0);
                    acc0 = Fma.MultiplyAdd(r2_0, Vector256.Create(k0[6]), acc0);
                    acc0 = Fma.MultiplyAdd(r2_1, Vector256.Create(k0[7]), acc0);
                    acc0 = Fma.MultiplyAdd(r2_2, Vector256.Create(k0[8]), acc0);

                    acc1 = Fma.MultiplyAdd(r0_0, Vector256.Create(k1[0]), acc1);
                    acc1 = Fma.MultiplyAdd(r0_1, Vector256.Create(k1[1]), acc1);
                    acc1 = Fma.MultiplyAdd(r0_2, Vector256.Create(k1[2]), acc1);
                    acc1 = Fma.MultiplyAdd(r1_0, Vector256.Create(k1[3]), acc1);
                    acc1 = Fma.MultiplyAdd(r1_1, Vector256.Create(k1[4]), acc1);
                    acc1 = Fma.MultiplyAdd(r1_2, Vector256.Create(k1[5]), acc1);
                    acc1 = Fma.MultiplyAdd(r2_0, Vector256.Create(k1[6]), acc1);
                    acc1 = Fma.MultiplyAdd(r2_1, Vector256.Create(k1[7]), acc1);
                    acc1 = Fma.MultiplyAdd(r2_2, Vector256.Create(k1[8]), acc1);
                }

                Avx.Store(outBlock + 0 * ocStride + oh * outWidth + ow, acc0);
                Avx.Store(outBlock + 1 * ocStride + oh * outWidth + ow, acc1);
            }

            for (int ow = owSimdEnd; ow < owEnd; ow++)
            {
                for (int oc = 0; oc < 2; oc++)
                {
                    float* outChan = outBlock + oc * ocStride;
                    float* kChan = kBlock + oc * inChannels * 9;
                    outChan[oh * outWidth + ow] = ScalarConv3x3At(input, kChan,
                        inChannels, icSpatialStride, height, width, oh, ow, 1, 1);
                }
            }

            for (int oc = 0; oc < 2; oc++)
            {
                float* outChan = outBlock + oc * ocStride;
                float* kChan = kBlock + oc * inChannels * 9;
                outChan[oh * outWidth + outWidth - 1] = ScalarConv3x3At(input, kChan,
                    inChannels, icSpatialStride, height, width, oh, outWidth - 1, 1, 1);
            }
        }
    }

    /// <summary>
    /// 3×3 stride=1 padding=1 dilation=1 conv that processes 4 output channels
    /// at a time. For each (oh, ow_chunk) position it holds 4 AVX2 accumulators
    /// in registers across the entire input-channel reduction loop, then writes
    /// 4 outputs once at the end. This eliminates the output round-trip
    /// (load+add+store per ic per chunk) that the per-channel kernel does.
    ///
    /// <para>Mirrors oneDNN's <c>jit_avx2_conv_kernel_f32</c> structure:
    /// <c>nb_oc_blocking = 4</c>, accumulators stay register-resident through
    /// the ic reduction. AVX2 has 16 ymm registers; we use 4 for accumulators
    /// + 9 for 3×3 input vectors per ic = 13 ymm budget — fits without spills.</para>
    ///
    /// <para>Boundary rows (oh = 0, oh = outHeight-1) and the 8-aligned tail
    /// of each row are handled by a scalar fallback for correctness; the
    /// interior dominates the FLOPs at ResNet/transformer shapes
    /// (e.g. 64×64 = 4096 outputs, 62×56 = 3472 are interior, 85% of work).</para>
    /// </summary>
    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3Stride1Pad1_OcBlock4(
        [ReadOnlyOperand] float* input,    // [inChannels, height, width]
        [ReadOnlyOperand] float* kBlock,   // [4, inChannels, 9] — 4 output channels' kernels (3×3 each)
        float* outBlock, // [4, outHeight, outWidth] — 4 output channels' outputs
        int inChannels, int height, int width,
        int outHeight, int outWidth)
    {
        int ocStride = outHeight * outWidth;
        int icSpatialStride = height * width;

        // Clear all 4 output channels.
        for (int oc = 0; oc < 4; oc++)
            new Span<float>(outBlock + oc * ocStride, ocStride).Clear();

        // Boundary rows: top (oh=0) and bottom (oh=outHeight-1) need
        // padding-aware kernel position skipping. Delegate to the existing
        // scalar fallback per-channel for correctness.
        for (int oc = 0; oc < 4; oc++)
        {
            float* outChan = outBlock + oc * ocStride;
            float* kChan = kBlock + oc * inChannels * 9;

            // Top boundary row
            ProcessConv3x3BoundaryRowAllIc(input, kChan, outChan,
                inChannels, icSpatialStride, height, width, outWidth, oh: 0);
            // Bottom boundary row (only if distinct from top)
            if (outHeight > 1)
            {
                ProcessConv3x3BoundaryRowAllIc(input, kChan, outChan,
                    inChannels, icSpatialStride, height, width, outWidth, oh: outHeight - 1);
            }
        }

        // Interior rows: oh in [1, outHeight - 2]. For these rows ih = oh - 1,
        // ih+1, ih+2 are all in-bounds (no top/bottom boundary), but the
        // left and right ow boundaries still need scalar handling.
        // Interior cols where ow_chunk + 8 <= outWidth-1 and ow_chunk >= 1
        // are the SIMD fast path.
        for (int oh = 1; oh < outHeight - 1; oh++)
        {
            int ihTop = oh - 1; // padH=1
            // Process the leftmost output column ow=0 with scalar (boundary).
            for (int oc = 0; oc < 4; oc++)
            {
                float* outChan = outBlock + oc * ocStride;
                float* kChan = kBlock + oc * inChannels * 9;
                outChan[oh * outWidth + 0] = ScalarConv3x3At(input, kChan,
                    inChannels, icSpatialStride, height, width, oh, 0, 1, 1);
            }

            // Interior columns: ow from 1 to outWidth - 2, processed in chunks
            // of 8. The chunk requires ih, ih+1, ih+2 input rows × ow-1, ow,
            // ow+1 column offsets — all in-bounds at padding=1 + interior oh.
            int owStart = 1;
            int owEnd = outWidth - 1; // exclusive — last col is right boundary
            int owSimdEnd = owStart + ((owEnd - owStart) & ~7);

            for (int ow = owStart; ow < owSimdEnd; ow += 8)
            {
                int iw = ow - 1; // padW=1, kernel column 0 starts at iw

                // Hold 4 oc accumulators across the ic reduction.
                var acc0 = Vector256<float>.Zero;
                var acc1 = Vector256<float>.Zero;
                var acc2 = Vector256<float>.Zero;
                var acc3 = Vector256<float>.Zero;

                for (int ic = 0; ic < inChannels; ic++)
                {
                    float* inputChan = input + ic * icSpatialStride;
                    // Load 9 input vectors (3 input rows × 3 column offsets) ONCE
                    // per ic — these are shared across all 4 output channels.
                    var r0_0 = Avx.LoadVector256(inputChan + ihTop       * width + iw);
                    var r0_1 = Avx.LoadVector256(inputChan + ihTop       * width + iw + 1);
                    var r0_2 = Avx.LoadVector256(inputChan + ihTop       * width + iw + 2);
                    var r1_0 = Avx.LoadVector256(inputChan + (ihTop + 1) * width + iw);
                    var r1_1 = Avx.LoadVector256(inputChan + (ihTop + 1) * width + iw + 1);
                    var r1_2 = Avx.LoadVector256(inputChan + (ihTop + 1) * width + iw + 2);
                    var r2_0 = Avx.LoadVector256(inputChan + (ihTop + 2) * width + iw);
                    var r2_1 = Avx.LoadVector256(inputChan + (ihTop + 2) * width + iw + 1);
                    var r2_2 = Avx.LoadVector256(inputChan + (ihTop + 2) * width + iw + 2);

                    // For each of the 4 output channels: broadcast the 9 kernel
                    // values for THIS (oc, ic) pair and FMA into the corresponding
                    // accumulator. This is the loop-tiling pattern PyTorch's
                    // oneDNN AVX2 kernel uses (jit_avx2_conv_kernel_f32).
                    float* k0 = kBlock + 0 * inChannels * 9 + ic * 9;
                    float* k1 = kBlock + 1 * inChannels * 9 + ic * 9;
                    float* k2 = kBlock + 2 * inChannels * 9 + ic * 9;
                    float* k3 = kBlock + 3 * inChannels * 9 + ic * 9;

                    acc0 = Fma.MultiplyAdd(r0_0, Vector256.Create(k0[0]), acc0);
                    acc0 = Fma.MultiplyAdd(r0_1, Vector256.Create(k0[1]), acc0);
                    acc0 = Fma.MultiplyAdd(r0_2, Vector256.Create(k0[2]), acc0);
                    acc0 = Fma.MultiplyAdd(r1_0, Vector256.Create(k0[3]), acc0);
                    acc0 = Fma.MultiplyAdd(r1_1, Vector256.Create(k0[4]), acc0);
                    acc0 = Fma.MultiplyAdd(r1_2, Vector256.Create(k0[5]), acc0);
                    acc0 = Fma.MultiplyAdd(r2_0, Vector256.Create(k0[6]), acc0);
                    acc0 = Fma.MultiplyAdd(r2_1, Vector256.Create(k0[7]), acc0);
                    acc0 = Fma.MultiplyAdd(r2_2, Vector256.Create(k0[8]), acc0);

                    acc1 = Fma.MultiplyAdd(r0_0, Vector256.Create(k1[0]), acc1);
                    acc1 = Fma.MultiplyAdd(r0_1, Vector256.Create(k1[1]), acc1);
                    acc1 = Fma.MultiplyAdd(r0_2, Vector256.Create(k1[2]), acc1);
                    acc1 = Fma.MultiplyAdd(r1_0, Vector256.Create(k1[3]), acc1);
                    acc1 = Fma.MultiplyAdd(r1_1, Vector256.Create(k1[4]), acc1);
                    acc1 = Fma.MultiplyAdd(r1_2, Vector256.Create(k1[5]), acc1);
                    acc1 = Fma.MultiplyAdd(r2_0, Vector256.Create(k1[6]), acc1);
                    acc1 = Fma.MultiplyAdd(r2_1, Vector256.Create(k1[7]), acc1);
                    acc1 = Fma.MultiplyAdd(r2_2, Vector256.Create(k1[8]), acc1);

                    acc2 = Fma.MultiplyAdd(r0_0, Vector256.Create(k2[0]), acc2);
                    acc2 = Fma.MultiplyAdd(r0_1, Vector256.Create(k2[1]), acc2);
                    acc2 = Fma.MultiplyAdd(r0_2, Vector256.Create(k2[2]), acc2);
                    acc2 = Fma.MultiplyAdd(r1_0, Vector256.Create(k2[3]), acc2);
                    acc2 = Fma.MultiplyAdd(r1_1, Vector256.Create(k2[4]), acc2);
                    acc2 = Fma.MultiplyAdd(r1_2, Vector256.Create(k2[5]), acc2);
                    acc2 = Fma.MultiplyAdd(r2_0, Vector256.Create(k2[6]), acc2);
                    acc2 = Fma.MultiplyAdd(r2_1, Vector256.Create(k2[7]), acc2);
                    acc2 = Fma.MultiplyAdd(r2_2, Vector256.Create(k2[8]), acc2);

                    acc3 = Fma.MultiplyAdd(r0_0, Vector256.Create(k3[0]), acc3);
                    acc3 = Fma.MultiplyAdd(r0_1, Vector256.Create(k3[1]), acc3);
                    acc3 = Fma.MultiplyAdd(r0_2, Vector256.Create(k3[2]), acc3);
                    acc3 = Fma.MultiplyAdd(r1_0, Vector256.Create(k3[3]), acc3);
                    acc3 = Fma.MultiplyAdd(r1_1, Vector256.Create(k3[4]), acc3);
                    acc3 = Fma.MultiplyAdd(r1_2, Vector256.Create(k3[5]), acc3);
                    acc3 = Fma.MultiplyAdd(r2_0, Vector256.Create(k3[6]), acc3);
                    acc3 = Fma.MultiplyAdd(r2_1, Vector256.Create(k3[7]), acc3);
                    acc3 = Fma.MultiplyAdd(r2_2, Vector256.Create(k3[8]), acc3);
                }

                // Store all 4 accumulators ONCE at the end of the ic reduction.
                Avx.Store(outBlock + 0 * ocStride + oh * outWidth + ow, acc0);
                Avx.Store(outBlock + 1 * ocStride + oh * outWidth + ow, acc1);
                Avx.Store(outBlock + 2 * ocStride + oh * outWidth + ow, acc2);
                Avx.Store(outBlock + 3 * ocStride + oh * outWidth + ow, acc3);
            }

            // Tail: scalar interior columns from owSimdEnd to outWidth-2.
            for (int ow = owSimdEnd; ow < owEnd; ow++)
            {
                for (int oc = 0; oc < 4; oc++)
                {
                    float* outChan = outBlock + oc * ocStride;
                    float* kChan = kBlock + oc * inChannels * 9;
                    outChan[oh * outWidth + ow] = ScalarConv3x3At(input, kChan,
                        inChannels, icSpatialStride, height, width, oh, ow, 1, 1);
                }
            }

            // Right boundary col (ow = outWidth - 1, scalar with boundary check).
            for (int oc = 0; oc < 4; oc++)
            {
                float* outChan = outBlock + oc * ocStride;
                float* kChan = kBlock + oc * inChannels * 9;
                outChan[oh * outWidth + outWidth - 1] = ScalarConv3x3At(input, kChan,
                    inChannels, icSpatialStride, height, width, oh, outWidth - 1, 1, 1);
            }
        }
    }

    /// <summary>Scalar 3×3 conv at one output position with full boundary handling.</summary>
    [MethodImpl(HotInline)]
    private static unsafe float ScalarConv3x3At(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernelOc,
        int inChannels, int icSpatialStride, int height, int width,
        int oh, int ow, int padH, int padW)
    {
        float sum = 0f;
        int ihBase = oh - padH;
        int iwBase = ow - padW;
        for (int ic = 0; ic < inChannels; ic++)
        {
            float* inputChan = input + ic * icSpatialStride;
            float* kChan = kernelOc + ic * 9;
            for (int kh = 0; kh < 3; kh++)
            {
                int ih = ihBase + kh;
                if (ih < 0 || ih >= height) continue;
                for (int kw = 0; kw < 3; kw++)
                {
                    int iw = iwBase + kw;
                    if (iw < 0 || iw >= width) continue;
                    sum += inputChan[ih * width + iw] * kChan[kh * 3 + kw];
                }
            }
        }
        return sum;
    }

    /// <summary>Process a full boundary row (oh = 0 or oh = outHeight-1) for one output channel.</summary>
    [MethodImpl(HotInline)]
    private static unsafe void ProcessConv3x3BoundaryRowAllIc(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernelOc, float* outChan,
        int inChannels, int icSpatialStride,
        int height, int width, int outWidth, int oh)
    {
        for (int ow = 0; ow < outWidth; ow++)
        {
            outChan[oh * outWidth + ow] += ScalarConv3x3At(input, kernelOc,
                inChannels, icSpatialStride, height, width, oh, ow, 1, 1);
        }
    }

    /// <summary>
    /// Performs 1x1 convolution (pointwise) using AVX2 intrinsics.
    /// </summary>
    public static unsafe void Conv1x1(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel, float* output,
        int batch, int inChannels, int height, int width, int outChannels)
    {
        int spatialSize = height * width;

        for (int b = 0; b < batch; b++)
        {
            float* inputBatch = input + b * inChannels * spatialSize;
            float* outputBatch = output + b * outChannels * spatialSize;

            // 1x1 conv is essentially matrix multiply: [outChannels, inChannels] @ [inChannels, spatialSize]
            // Use GEMM-like approach with AVX2
            Conv1x1Gemm(inputBatch, kernel, outputBatch, outChannels, inChannels, spatialSize);
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3Stride1SingleChannel(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernelOc, float* outputChannel,
        int inChannels, int height, int width, int outHeight, int outWidth,
        int padH, int padW, int dilationH, int dilationW)
    {
        // Clear output
        int outputSize = outHeight * outWidth;
        new Span<float>(outputChannel, outputSize).Clear();

        // Process each input channel
        for (int ic = 0; ic < inChannels; ic++)
        {
            float* inputChannel = input + ic * height * width;
            float* kernelChannel = kernelOc + ic * 9;

            // Load 3x3 kernel into registers
            if (UseFma)
            {
                Conv3x3SingleChannelFma(inputChannel, kernelChannel, outputChannel,
                    height, width, outHeight, outWidth, padH, padW, dilationH, dilationW);
            }
            else
            {
                Conv3x3SingleChannelAvx2(inputChannel, kernelChannel, outputChannel,
                    height, width, outHeight, outWidth, padH, padW, dilationH, dilationW);
            }
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3SingleChannelFma(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel, float* output,
        int height, int width, int outHeight, int outWidth,
        int padH, int padW, int dilationH, int dilationW)
    {
        // Load kernel values into SIMD registers (broadcast)
        Vector256<float> k00 = Vector256.Create(kernel[0]);
        Vector256<float> k01 = Vector256.Create(kernel[1]);
        Vector256<float> k02 = Vector256.Create(kernel[2]);
        Vector256<float> k10 = Vector256.Create(kernel[3]);
        Vector256<float> k11 = Vector256.Create(kernel[4]);
        Vector256<float> k12 = Vector256.Create(kernel[5]);
        Vector256<float> k20 = Vector256.Create(kernel[6]);
        Vector256<float> k21 = Vector256.Create(kernel[7]);
        Vector256<float> k22 = Vector256.Create(kernel[8]);

        // Pre-allocate boundary handling buffer outside loop to avoid CA2014
        float* boundaryBuffer = stackalloc float[8];

        // Fast path for no-dilation case (most common)
        if (dilationH == 1 && dilationW == 1)
        {
            // Process interior rows (no top/bottom boundary)
            GetInteriorRowRange(outHeight, padH, out int ohStart, out int ohEnd);

            // Handle boundary rows at top
            for (int topOh = 0; topOh < ohStart && topOh < outHeight; topOh++)
            {
                ProcessBoundaryRow(input, kernel, output + topOh * outWidth,
                    height, width, outWidth, topOh, padH, padW, boundaryBuffer);
            }

            // Fast interior processing with fully unrolled kernel
            // Process 2 output rows at a time for better instruction-level parallelism
            int oh = ohStart;
            for (; oh + 1 < ohEnd; oh += 2)
            {
                int ih0 = oh - padH;
                float* inputRow0 = input + ih0 * width;
                float* inputRow1 = input + (ih0 + 1) * width;
                float* inputRow2 = input + (ih0 + 2) * width;
                float* inputRow3 = input + (ih0 + 3) * width;
                float* outputRow0 = output + oh * outWidth;
                float* outputRow1 = output + (oh + 1) * outWidth;

                // Interior columns (no boundary handling needed)
                int owStart = padW > 0 ? padW : 0;
                int owEnd = outWidth - (padW > 0 ? padW : 0) - 7;

                // Handle left boundary columns
                for (int leftOw = 0; leftOw < owStart && leftOw < outWidth; leftOw++)
                {
                    outputRow0[leftOw] += ComputeScalarConv3x3(input, kernel, height, width, oh, leftOw, padH, padW);
                    outputRow1[leftOw] += ComputeScalarConv3x3(input, kernel, height, width, oh + 1, leftOw, padH, padW);
                }

                // Process 8 elements at a time in the interior - 2 rows simultaneously
                int ow = owStart;
                for (; ow < owEnd; ow += 8)
                {
                    int iw = ow - padW;

                    // Prefetch next cache line (64 bytes ahead = 16 floats)
                    if (UseSse41 && ow + 16 < owEnd)
                    {
                        Sse.Prefetch1(inputRow0 + iw + 16);
                        Sse.Prefetch1(inputRow1 + iw + 16);
                        Sse.Prefetch1(inputRow2 + iw + 16);
                        Sse.Prefetch1(inputRow3 + iw + 16);
                    }

                    // Load vectors for row 0 output
                    Vector256<float> r0_0 = Avx.LoadVector256(inputRow0 + iw);
                    Vector256<float> r0_1 = Avx.LoadVector256(inputRow0 + iw + 1);
                    Vector256<float> r0_2 = Avx.LoadVector256(inputRow0 + iw + 2);
                    Vector256<float> r1_0 = Avx.LoadVector256(inputRow1 + iw);
                    Vector256<float> r1_1 = Avx.LoadVector256(inputRow1 + iw + 1);
                    Vector256<float> r1_2 = Avx.LoadVector256(inputRow1 + iw + 2);
                    Vector256<float> r2_0 = Avx.LoadVector256(inputRow2 + iw);
                    Vector256<float> r2_1 = Avx.LoadVector256(inputRow2 + iw + 1);
                    Vector256<float> r2_2 = Avx.LoadVector256(inputRow2 + iw + 2);

                    // Convolution for first output row
                    Vector256<float> acc0 = Fma.MultiplyAdd(r0_0, k00, Vector256<float>.Zero);
                    acc0 = Fma.MultiplyAdd(r0_1, k01, acc0);
                    acc0 = Fma.MultiplyAdd(r0_2, k02, acc0);
                    acc0 = Fma.MultiplyAdd(r1_0, k10, acc0);
                    acc0 = Fma.MultiplyAdd(r1_1, k11, acc0);
                    acc0 = Fma.MultiplyAdd(r1_2, k12, acc0);
                    acc0 = Fma.MultiplyAdd(r2_0, k20, acc0);
                    acc0 = Fma.MultiplyAdd(r2_1, k21, acc0);
                    acc0 = Fma.MultiplyAdd(r2_2, k22, acc0);

                    // Load additional row for second output
                    Vector256<float> r3_0 = Avx.LoadVector256(inputRow3 + iw);
                    Vector256<float> r3_1 = Avx.LoadVector256(inputRow3 + iw + 1);
                    Vector256<float> r3_2 = Avx.LoadVector256(inputRow3 + iw + 2);

                    // Convolution for second output row (reuse r1, r2 rows)
                    Vector256<float> acc1 = Fma.MultiplyAdd(r1_0, k00, Vector256<float>.Zero);
                    acc1 = Fma.MultiplyAdd(r1_1, k01, acc1);
                    acc1 = Fma.MultiplyAdd(r1_2, k02, acc1);
                    acc1 = Fma.MultiplyAdd(r2_0, k10, acc1);
                    acc1 = Fma.MultiplyAdd(r2_1, k11, acc1);
                    acc1 = Fma.MultiplyAdd(r2_2, k12, acc1);
                    acc1 = Fma.MultiplyAdd(r3_0, k20, acc1);
                    acc1 = Fma.MultiplyAdd(r3_1, k21, acc1);
                    acc1 = Fma.MultiplyAdd(r3_2, k22, acc1);

                    // Store both output rows
                    Vector256<float> current0 = Avx.LoadVector256(outputRow0 + ow);
                    Vector256<float> current1 = Avx.LoadVector256(outputRow1 + ow);
                    Avx.Store(outputRow0 + ow, Avx.Add(current0, acc0));
                    Avx.Store(outputRow1 + ow, Avx.Add(current1, acc1));
                }

                // Handle right boundary columns
                for (; ow < outWidth; ow++)
                {
                    outputRow0[ow] += ComputeScalarConv3x3(input, kernel, height, width, oh, ow, padH, padW);
                    outputRow1[ow] += ComputeScalarConv3x3(input, kernel, height, width, oh + 1, ow, padH, padW);
                }
            }

            // Handle remaining single row if ohEnd - ohStart is odd
            for (; oh < ohEnd; oh++)
            {
                int ih0 = oh - padH;
                float* inputRow0 = input + ih0 * width;
                float* inputRow1 = input + (ih0 + 1) * width;
                float* inputRow2 = input + (ih0 + 2) * width;
                float* outputRow = output + oh * outWidth;

                int owStart = padW > 0 ? padW : 0;
                int owEnd = outWidth - (padW > 0 ? padW : 0) - 7;

                for (int leftOw = 0; leftOw < owStart && leftOw < outWidth; leftOw++)
                {
                    outputRow[leftOw] += ComputeScalarConv3x3(input, kernel, height, width, oh, leftOw, padH, padW);
                }

                int ow2 = owStart;
                for (; ow2 < owEnd; ow2 += 8)
                {
                    int iw = ow2 - padW;
                    Vector256<float> r0_0 = Avx.LoadVector256(inputRow0 + iw);
                    Vector256<float> r0_1 = Avx.LoadVector256(inputRow0 + iw + 1);
                    Vector256<float> r0_2 = Avx.LoadVector256(inputRow0 + iw + 2);
                    Vector256<float> r1_0 = Avx.LoadVector256(inputRow1 + iw);
                    Vector256<float> r1_1 = Avx.LoadVector256(inputRow1 + iw + 1);
                    Vector256<float> r1_2 = Avx.LoadVector256(inputRow1 + iw + 2);
                    Vector256<float> r2_0 = Avx.LoadVector256(inputRow2 + iw);
                    Vector256<float> r2_1 = Avx.LoadVector256(inputRow2 + iw + 1);
                    Vector256<float> r2_2 = Avx.LoadVector256(inputRow2 + iw + 2);

                    Vector256<float> acc = Fma.MultiplyAdd(r0_0, k00, Vector256<float>.Zero);
                    acc = Fma.MultiplyAdd(r0_1, k01, acc);
                    acc = Fma.MultiplyAdd(r0_2, k02, acc);
                    acc = Fma.MultiplyAdd(r1_0, k10, acc);
                    acc = Fma.MultiplyAdd(r1_1, k11, acc);
                    acc = Fma.MultiplyAdd(r1_2, k12, acc);
                    acc = Fma.MultiplyAdd(r2_0, k20, acc);
                    acc = Fma.MultiplyAdd(r2_1, k21, acc);
                    acc = Fma.MultiplyAdd(r2_2, k22, acc);

                    Vector256<float> current = Avx.LoadVector256(outputRow + ow2);
                    Avx.Store(outputRow + ow2, Avx.Add(current, acc));
                }

                for (; ow2 < outWidth; ow2++)
                {
                    outputRow[ow2] += ComputeScalarConv3x3(input, kernel, height, width, oh, ow2, padH, padW);
                }
            }

            // Handle boundary rows at bottom
            for (int bottomOh = ohEnd; bottomOh < outHeight; bottomOh++)
            {
                ProcessBoundaryRow(input, kernel, output + bottomOh * outWidth,
                    height, width, outWidth, bottomOh, padH, padW, boundaryBuffer);
            }
        }
        else
        {
            // Dilation case - use original general loop
            Conv3x3SingleChannelFmaWithDilation(input, kernel, output,
                height, width, outHeight, outWidth, padH, padW, dilationH, dilationW, boundaryBuffer);
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe float ComputeScalarConv3x3([ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel,
        int height, int width, int oh, int ow, int padH, int padW)
    {
        float sum = 0f;
        int ihBase = oh - padH;
        int iwBase = ow - padW;

        for (int kh = 0; kh < 3; kh++)
        {
            int ih = ihBase + kh;
            if (ih < 0 || ih >= height) continue;

            for (int kw = 0; kw < 3; kw++)
            {
                int iw = iwBase + kw;
                if (iw >= 0 && iw < width)
                {
#if NET5_0_OR_GREATER
                    sum = UseFma
                        ? MathF.FusedMultiplyAdd(input[ih * width + iw], kernel[kh * 3 + kw], sum)
                        : sum + (input[ih * width + iw] * kernel[kh * 3 + kw]);
#else
                    sum += input[ih * width + iw] * kernel[kh * 3 + kw];
#endif
                }
            }
        }
        return sum;
    }

    [MethodImpl(HotInline)]
    private static unsafe void ProcessBoundaryRow([ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel, float* outputRow,
        int height, int width, int outWidth, int oh, int padH, int padW, float* boundaryBuffer)
    {
        for (int ow = 0; ow < outWidth; ow++)
        {
            outputRow[ow] += ComputeScalarConv3x3(input, kernel, height, width, oh, ow, padH, padW);
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3SingleChannelFmaWithDilation(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel, float* output,
        int height, int width, int outHeight, int outWidth,
        int padH, int padW, int dilationH, int dilationW, float* boundaryBuffer)
    {
        // General case with dilation support
        for (int oh = 0; oh < outHeight; oh++)
        {
            int ihBase = oh - padH;
            float* outputRow = output + oh * outWidth;

            int ow = 0;
            int vectorEnd = outWidth - 7;

            for (; ow < vectorEnd; ow += 8)
            {
                Vector256<float> acc = Vector256.Create(0f);
                int iwBase = ow - padW;

                for (int kh = 0; kh < 3; kh++)
                {
                    int ih = ihBase + kh * dilationH;
                    if (ih < 0 || ih >= height) continue;

                    float* inputRow = input + ih * width;

                    for (int kw = 0; kw < 3; kw++)
                    {
                        int iwStart = iwBase + kw * dilationW;
                        float kVal = kernel[kh * 3 + kw];

                        Vector256<float> inputVec;
                        if (iwStart >= 0 && iwStart + 7 < width)
                        {
                            inputVec = Avx.LoadVector256(inputRow + iwStart);
                        }
                        else
                        {
                            for (int i = 0; i < 8; i++)
                            {
                                int iw = iwStart + i;
                                boundaryBuffer[i] = (iw >= 0 && iw < width) ? inputRow[iw] : 0f;
                            }
                            inputVec = Avx.LoadVector256(boundaryBuffer);
                        }

                        Vector256<float> kVec = Vector256.Create(kVal);
                        acc = Fma.MultiplyAdd(inputVec, kVec, acc);
                    }
                }

                Vector256<float> current = Avx.LoadVector256(outputRow + ow);
                Avx.Store(outputRow + ow, Avx.Add(current, acc));
            }

            for (; ow < outWidth; ow++)
            {
                outputRow[ow] += ComputeScalarConv3x3WithDilation(input, kernel, height, width, oh, ow, padH, padW, dilationH, dilationW);
            }
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe float ComputeScalarConv3x3WithDilation([ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel,
        int height, int width, int oh, int ow, int padH, int padW, int dilationH, int dilationW)
    {
        float sum = 0f;
        int ihBase = oh - padH;
        int iwBase = ow - padW;

        for (int kh = 0; kh < 3; kh++)
        {
            int ih = ihBase + kh * dilationH;
            if (ih < 0 || ih >= height) continue;

            for (int kw = 0; kw < 3; kw++)
            {
                int iw = iwBase + kw * dilationW;
                if (iw >= 0 && iw < width)
                {
#if NET5_0_OR_GREATER
                    sum = UseFma
                        ? MathF.FusedMultiplyAdd(input[ih * width + iw], kernel[kh * 3 + kw], sum)
                        : sum + (input[ih * width + iw] * kernel[kh * 3 + kw]);
#else
                    sum += input[ih * width + iw] * kernel[kh * 3 + kw];
#endif
                }
            }
        }
        return sum;
    }

    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3SingleChannelAvx2(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel, float* output,
        int height, int width, int outHeight, int outWidth,
        int padH, int padW, int dilationH, int dilationW)
    {
        // Load kernel values into SIMD registers (broadcast)
        Vector256<float> k00 = Vector256.Create(kernel[0]);
        Vector256<float> k01 = Vector256.Create(kernel[1]);
        Vector256<float> k02 = Vector256.Create(kernel[2]);
        Vector256<float> k10 = Vector256.Create(kernel[3]);
        Vector256<float> k11 = Vector256.Create(kernel[4]);
        Vector256<float> k12 = Vector256.Create(kernel[5]);
        Vector256<float> k20 = Vector256.Create(kernel[6]);
        Vector256<float> k21 = Vector256.Create(kernel[7]);
        Vector256<float> k22 = Vector256.Create(kernel[8]);

        // Pre-allocate boundary handling buffer outside loop to avoid CA2014
        float* boundaryBuffer = stackalloc float[8];

        // Fast path for no-dilation case (most common)
        if (dilationH == 1 && dilationW == 1)
        {
            // Process interior rows (no top/bottom boundary)
            GetInteriorRowRange(outHeight, padH, out int ohStart, out int ohEnd);

            // Handle boundary rows at top
            for (int oh = 0; oh < ohStart && oh < outHeight; oh++)
            {
                ProcessBoundaryRow(input, kernel, output + oh * outWidth,
                    height, width, outWidth, oh, padH, padW, boundaryBuffer);
            }

            // Fast interior processing with fully unrolled kernel
            for (int oh = ohStart; oh < ohEnd; oh++)
            {
                int ih0 = oh - padH;
                float* inputRow0 = input + ih0 * width;
                float* inputRow1 = input + (ih0 + 1) * width;
                float* inputRow2 = input + (ih0 + 2) * width;
                float* outputRow = output + oh * outWidth;

                // Interior columns (no boundary handling needed)
                int owStart = padW > 0 ? padW : 0;
                int owEnd = outWidth - (padW > 0 ? padW : 0) - 7;

                // Handle left boundary columns
                for (int leftOw = 0; leftOw < owStart && leftOw < outWidth; leftOw++)
                {
                    outputRow[leftOw] += ComputeScalarConv3x3(input, kernel, height, width, oh, leftOw, padH, padW);
                }

                // Process 8 elements at a time in the interior
                int ow = owStart;
                for (; ow < owEnd; ow += 8)
                {
                    int iw = ow - padW;

                    // Load vectors from each input row
                    Vector256<float> r0_0 = Avx.LoadVector256(inputRow0 + iw);
                    Vector256<float> r0_1 = Avx.LoadVector256(inputRow0 + iw + 1);
                    Vector256<float> r0_2 = Avx.LoadVector256(inputRow0 + iw + 2);
                    Vector256<float> r1_0 = Avx.LoadVector256(inputRow1 + iw);
                    Vector256<float> r1_1 = Avx.LoadVector256(inputRow1 + iw + 1);
                    Vector256<float> r1_2 = Avx.LoadVector256(inputRow1 + iw + 2);
                    Vector256<float> r2_0 = Avx.LoadVector256(inputRow2 + iw);
                    Vector256<float> r2_1 = Avx.LoadVector256(inputRow2 + iw + 1);
                    Vector256<float> r2_2 = Avx.LoadVector256(inputRow2 + iw + 2);

                    // Fully unrolled 3x3 convolution without FMA
                    Vector256<float> acc = Avx.Multiply(r0_0, k00);
                    acc = Avx.Add(acc, Avx.Multiply(r0_1, k01));
                    acc = Avx.Add(acc, Avx.Multiply(r0_2, k02));
                    acc = Avx.Add(acc, Avx.Multiply(r1_0, k10));
                    acc = Avx.Add(acc, Avx.Multiply(r1_1, k11));
                    acc = Avx.Add(acc, Avx.Multiply(r1_2, k12));
                    acc = Avx.Add(acc, Avx.Multiply(r2_0, k20));
                    acc = Avx.Add(acc, Avx.Multiply(r2_1, k21));
                    acc = Avx.Add(acc, Avx.Multiply(r2_2, k22));

                    // Add to output
                    Vector256<float> current = Avx.LoadVector256(outputRow + ow);
                    Avx.Store(outputRow + ow, Avx.Add(current, acc));
                }

                // Handle right boundary columns
                for (; ow < outWidth; ow++)
                {
                    outputRow[ow] += ComputeScalarConv3x3(input, kernel, height, width, oh, ow, padH, padW);
                }
            }

            // Handle boundary rows at bottom
            for (int oh = ohEnd; oh < outHeight; oh++)
            {
                ProcessBoundaryRow(input, kernel, output + oh * outWidth,
                    height, width, outWidth, oh, padH, padW, boundaryBuffer);
            }
        }
        else
        {
            // Dilation case - use general loop
            Conv3x3SingleChannelAvx2WithDilation(input, kernel, output,
                height, width, outHeight, outWidth, padH, padW, dilationH, dilationW, boundaryBuffer);
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe void Conv3x3SingleChannelAvx2WithDilation(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel, float* output,
        int height, int width, int outHeight, int outWidth,
        int padH, int padW, int dilationH, int dilationW, float* boundaryBuffer)
    {
        // General case with dilation support
        for (int oh = 0; oh < outHeight; oh++)
        {
            int ihBase = oh - padH;
            float* outputRow = output + oh * outWidth;

            int ow = 0;
            int vectorEnd = outWidth - 7;

            for (; ow < vectorEnd; ow += 8)
            {
                Vector256<float> acc = Vector256.Create(0f);
                int iwBase = ow - padW;

                for (int kh = 0; kh < 3; kh++)
                {
                    int ih = ihBase + kh * dilationH;
                    if (ih < 0 || ih >= height) continue;

                    float* inputRow = input + ih * width;

                    for (int kw = 0; kw < 3; kw++)
                    {
                        int iwStart = iwBase + kw * dilationW;
                        float kVal = kernel[kh * 3 + kw];

                        Vector256<float> inputVec;
                        if (iwStart >= 0 && iwStart + 7 < width)
                        {
                            inputVec = Avx.LoadVector256(inputRow + iwStart);
                        }
                        else
                        {
                            for (int i = 0; i < 8; i++)
                            {
                                int iw = iwStart + i;
                                boundaryBuffer[i] = (iw >= 0 && iw < width) ? inputRow[iw] : 0f;
                            }
                            inputVec = Avx.LoadVector256(boundaryBuffer);
                        }

                        Vector256<float> kVec = Vector256.Create(kVal);
                        acc = Avx.Add(acc, Avx.Multiply(inputVec, kVec));
                    }
                }

                Vector256<float> current = Avx.LoadVector256(outputRow + ow);
                Avx.Store(outputRow + ow, Avx.Add(current, acc));
            }

            for (; ow < outWidth; ow++)
            {
                outputRow[ow] += ComputeScalarConv3x3WithDilation(input, kernel, height, width, oh, ow, padH, padW, dilationH, dilationW);
            }
        }
    }

    [MethodImpl(HotInline)]
    private static unsafe void Conv1x1Gemm(
        [ReadOnlyOperand] float* input, [ReadOnlyOperand] float* kernel, float* output,
        int outChannels, int inChannels, int spatialSize)
    {
        // 1x1 conv is GEMM: output[oc, spatial] = sum_ic(kernel[oc, ic] * input[ic, spatial])
        //
        // #209 close-parity: register-resident accumulator across the ic loop.
        // Previously this loop did `output[oc, s] += kernel[oc, ic] * input[ic, s]`,
        // re-loading and re-storing the output row on every ic iteration —
        // a load+fma+store round-trip that bottlenecks on L1 bandwidth instead
        // of FMA throughput. The new form holds the accumulator vector in a
        // ymm register, FMAs across all ic values, then stores ONCE at the
        // end. Same idea as the Conv3x3Stride1Pad1_OcBlock4 fast path.
        //
        // 4-oc unrolling: when outChannels >= 4, hold 4 accumulator vectors
        // per spatial chunk and reuse the input load 4× (saves 75% of input
        // reads from memory).

        // Clear output
        new Span<float>(output, outChannels * spatialSize).Clear();

        if (UseFma && outChannels >= 4 && (outChannels & 3) == 0)
        {
            // 4-oc-blocked path: process 4 output channels per inner iteration.
            int spatialEnd8 = spatialSize - 7;
            for (int ocb = 0; ocb < outChannels; ocb += 4)
            {
                float* out0 = output + (ocb + 0) * spatialSize;
                float* out1 = output + (ocb + 1) * spatialSize;
                float* out2 = output + (ocb + 2) * spatialSize;
                float* out3 = output + (ocb + 3) * spatialSize;
                float* k0 = kernel + (ocb + 0) * inChannels;
                float* k1 = kernel + (ocb + 1) * inChannels;
                float* k2 = kernel + (ocb + 2) * inChannels;
                float* k3 = kernel + (ocb + 3) * inChannels;

                int s = 0;
                for (; s < spatialEnd8; s += 8)
                {
                    Vector256<float> acc0 = Vector256<float>.Zero;
                    Vector256<float> acc1 = Vector256<float>.Zero;
                    Vector256<float> acc2 = Vector256<float>.Zero;
                    Vector256<float> acc3 = Vector256<float>.Zero;
                    for (int ic = 0; ic < inChannels; ic++)
                    {
                        Vector256<float> inVec = Avx.LoadVector256(input + ic * spatialSize + s);
                        acc0 = Fma.MultiplyAdd(inVec, Vector256.Create(k0[ic]), acc0);
                        acc1 = Fma.MultiplyAdd(inVec, Vector256.Create(k1[ic]), acc1);
                        acc2 = Fma.MultiplyAdd(inVec, Vector256.Create(k2[ic]), acc2);
                        acc3 = Fma.MultiplyAdd(inVec, Vector256.Create(k3[ic]), acc3);
                    }
                    Avx.Store(out0 + s, acc0);
                    Avx.Store(out1 + s, acc1);
                    Avx.Store(out2 + s, acc2);
                    Avx.Store(out3 + s, acc3);
                }
                // Tail: scalar over remaining spatial elements
                for (; s < spatialSize; s++)
                {
                    float a0 = 0f, a1 = 0f, a2 = 0f, a3 = 0f;
                    for (int ic = 0; ic < inChannels; ic++)
                    {
                        float v = input[ic * spatialSize + s];
                        a0 += v * k0[ic]; a1 += v * k1[ic];
                        a2 += v * k2[ic]; a3 += v * k3[ic];
                    }
                    out0[s] = a0; out1[s] = a1; out2[s] = a2; out3[s] = a3;
                }
            }
            return;
        }

        // Fallback: per-oc register-resident accumulator (still better than
        // the previous load+fma+store round-trip).
        int spatialEnd8b = spatialSize - 7;
        for (int oc = 0; oc < outChannels; oc++)
        {
            float* outChan = output + oc * spatialSize;
            float* kRow = kernel + oc * inChannels;
            int s = 0;
            for (; s < spatialEnd8b; s += 8)
            {
                Vector256<float> acc = Vector256<float>.Zero;
                for (int ic = 0; ic < inChannels; ic++)
                {
                    Vector256<float> inVec = Avx.LoadVector256(input + ic * spatialSize + s);
                    Vector256<float> kVec = Vector256.Create(kRow[ic]);
                    acc = UseFma ? Fma.MultiplyAdd(inVec, kVec, acc) : Avx.Add(acc, Avx.Multiply(inVec, kVec));
                }
                Avx.Store(outChan + s, acc);
            }
            for (; s < spatialSize; s++)
            {
                float a = 0f;
                for (int ic = 0; ic < inChannels; ic++)
                    a += kRow[ic] * input[ic * spatialSize + s];
                outChan[s] = a;
            }
        }
    }
}
