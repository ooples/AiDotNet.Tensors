// Copyright (c) CrowdTrainer LLC. All rights reserved.
// The pre-activated convolution's input stage (IConvPreActivationBackend) and the two-input row concatenation
// (IRowConcatBackend) on HIP, Metal, OpenCL and Vulkan, written once in WinogradF23KernelTemplate's body conventions and
// emitted as HIP C++, OpenCL C, Metal Shading Language and Vulkan GLSL. WGSL keeps its own copy
// (WebGpu/WebGpuPreActivatedConvKernels.cs). CUDA applies the same affine and ReLU in its implicit-GEMM engine's input
// loads (CeAffPro in KernelSources/CudaConvolution.tail.c) and concatenates in concat_rows2_4.
using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// <c>preact_im2col</c>: the convolution's column matrix <c>col[P, B * L]</c> (P = Cin * kH * kW, L = outH * outW, the batch
/// inside each row so one GEMM covers every image) read through the inference batch norm and ReLU,
/// <c>relu(x * scale[c] + shift[c])</c> on every in-bounds tap (a NaN passes, as the CPU batch norm's ReLU passes it),
/// zero padding applied after it (CUDA's CeAffPro: the
/// normalized activation is never written). <c>concat_rows2</c>: row r of the destination is row r of a, then row r of b.
/// <c>conv_gemm_epilogue</c> / <c>conv_nchw_epilogue</c>: the im2col + GEMM convolution's layout back to NCHW, bias and
/// ReLU in one pass (out of place from the GEMM's <c>[Cout, B * L]</c>, or in place when B = 1).
/// One thread per output element over a 1-D grid of 256-wide groups; the element offset lets the host run a tensor past one
/// launch's grid in chunks (GLSL has no pointer arithmetic).
/// </summary>
internal static class PreActivatedConvKernelTemplate
{
    internal const string Im2Col = "preact_im2col";
    internal const string ConcatRows2 = "concat_rows2";
    internal const string GemmEpilogue = "conv_gemm_epilogue";
    internal const string NchwEpilogue = "conv_nchw_epilogue";

    /// <summary>Every kernel's group size.</summary>
    internal const int GroupSize = 256;

    // CeAffPro's relu(fma(x, s, t)) with a NaN passed (the CPU batch norm's ReLU passes it), tested on its bits: a
    // fast-math compiler (Metal's default) folds v != v to false, and GLSL's max with a NaN is undefined.
    private const string Im2ColBody = @"
    int i = offset + gid;
    if (gid < count)
    {
        int l = outH * outW;
        int bl = batch * l;
        int row = i / bl;
        int rem = i - row * bl;
        int b = rem / l;
        int s = rem - b * l;
        int oh = s / outW;
        int ow = s - oh * outW;
        int kw = row % kW;
        int t = row / kW;
        int kh = t % kH;
        int c = t / kH;
        int ih = oh * strideH - padH + kh * dilationH;
        int iw = ow * strideW - padW + kw * dilationW;
        float v = 0.0f;
        if (ih >= 0 && ih < height && iw >= 0 && iw < width)
        {
            v = FMA(xin[((b * channels + c) * height + ih) * width + iw], scl[c], shf[c]);
            v = v > 0.0f ? v : ((FBITS(v) & 0x7fffffff) > 0x7f800000 ? v : 0.0f);
        }
        colout[i] = v;
    }
";

    private const string ConcatBody = @"
    int i = offset + gid;
    if (gid < count)
    {
        int w = colsA + colsB;
        int r = i / w;
        int c = i - r * w;
        dst[i] = c < colsA ? ain[r * colsA + c] : bin[r * colsB + c - colsA];
    }
";

    // The im2col + GEMM convolution's output step in one pass (OpenCL's conv_gemm_epilogue): the GEMM leaves
    // gin[Cout, B * L]; this writes the NCHW output [B, Cout, L] with bias[c] (epi bit 0) and the ReLU (bit 1, a NaN
    // passing) applied. It replaces a permute, a bias-add and a ReLU pass. B = 1 runs NchwEpilogueBody in place instead:
    // WebGPU rejects one buffer bound both read-only and writable in a dispatch.
    private const string GemmEpilogueBody = @"
    int i = offset + gid;
    if (gid < count)
    {
        int p = i % plane;
        int bc = i / plane;
        int c = bc % cout;
        int b = bc / cout;
        float v = gin[(c * batch + b) * plane + p];
        if ((epi & 1) != 0) v = v + bias[c];
        if ((epi & 2) != 0) v = v > 0.0f ? v : ((FBITS(v) & 0x7fffffff) > 0x7f800000 ? v : 0.0f);
        outp[i] = v;
    }
";

    private const string NchwEpilogueBody = @"
    int i = offset + gid;
    if (gid < count)
    {
        float v = outp[i];
        if ((epi & 1) != 0) v = v + bias[(i / plane) % cout];
        if ((epi & 2) != 0) v = v > 0.0f ? v : ((FBITS(v) & 0x7fffffff) > 0x7f800000 ? v : 0.0f);
        outp[i] = v;
    }
";

    // Eight ints each: WGSL's uniform struct is a multiple of 16 bytes.
    internal static readonly string[] GemmEpilogueInts = { "count", "offset", "cout", "batch", "plane", "epi", "pad0", "pad1" };

    internal static readonly string[] NchwEpilogueInts = { "count", "offset", "cout", "plane", "epi", "pad0", "pad1", "pad2" };

    internal static readonly string[] Im2ColInts =
    {
        "count", "offset", "batch", "channels", "height", "width", "kH", "kW",
        "strideH", "strideW", "padH", "padW", "dilationH", "dilationW", "outH", "outW",
    };

    internal static readonly string[] ConcatInts = { "count", "offset", "colsA", "colsB" };

    /// <summary>The kernels, in this template's conventions (binding 1 written, every other binding read).</summary>
    internal static readonly WinogradF23KernelTemplate.Spec[] Kernels =
    {
        new(Im2Col, new[] { "xin", "colout", "scl", "shf" }, Im2ColInts, Im2ColBody),
        new(ConcatRows2, new[] { "ain", "dst", "bin" }, ConcatInts, ConcatBody),
        new(GemmEpilogue, new[] { "gin", "outp", "bias" }, GemmEpilogueInts, GemmEpilogueBody),
        new(NchwEpilogue, new[] { "bias", "outp" }, NchwEpilogueInts, NchwEpilogueBody),
    };

    internal static string[] GetKernelNames() => new[] { Im2Col, ConcatRows2, GemmEpilogue, NchwEpilogue };

    /// <summary>The kernels in one OpenCL C, HIP C++ or Metal Shading Language module.</summary>
    internal static string GetModuleSource(WinogradKernelDialect dialect)
        => WinogradF23KernelTemplate.EmitModule(Kernels, dialect);

    /// <summary>One kernel as a Vulkan compute shader (bindings in buffer order, the ints as push constants).</summary>
    internal static string GetGlslSource(string name)
    {
        foreach (var spec in Kernels)
            if (spec.Name == name) return WinogradF23KernelTemplate.EmitGlsl(spec);
        throw new KeyNotFoundException(name);
    }
}

/// <summary>
/// The host side of <see cref="IConvPreActivationBackend"/> and <see cref="IRowConcatBackend"/> on HIP, Metal, OpenCL,
/// Vulkan and WebGPU: the shape checks and the launches in chunks of at most <see cref="MaxGroups"/> groups. The
/// convolution is the pre-activated column matrix, then the backend's own GEMM (as its im2col + GEMM route) and the
/// bias / ReLU epilogue.
/// </summary>
internal static class PortablePreActivatedConv
{
    /// <summary>One launch: the kernel's buffers in binding order and its ints, over <paramref name="groups"/> groups of
    /// <see cref="PreActivatedConvKernelTemplate.GroupSize"/>.</summary>
    internal delegate void Launcher(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints);

    /// <summary>The convolution from a column matrix <c>col[P, B * L]</c>: the GEMM, the layout back to NCHW and the
    /// args' bias and activation.</summary>
    internal delegate void ColumnsConvolution(in TunedConv2DArgs args, IGpuBuffer columns);

    /// <summary>Whether the pre-activated route serves this convolution (see <see cref="ResolvesToIm2ColGemm"/>).</summary>
    internal delegate bool RouteAdmits(in TunedConv2DArgs args);

    /// <summary>
    /// The selection rule: the pre-activated route is the im2col + GEMM route with its im2col reading through the batch
    /// norm and ReLU, so it is taken exactly where the backend's convolution slot (measured per shape, or its profile,
    /// override or default) runs im2col + GEMM for the shape; there it saves the batch-norm pass and costs nothing more.
    /// Where the slot runs another route (Winograd, a direct or pointwise kernel), the base path -- the batch-norm pass,
    /// then that route -- serves. Taken unconditionally on an RTX 1000 Ada (#1749) it was up to 32x slower than the base
    /// path on Vulkan's 3x3 DenseNet layers, where the slot runs Winograd, and 1.28x slower on OpenCL's 64-channel 1x1.
    /// </summary>
    internal static bool ResolvesToIm2ColGemm(
        AiDotNet.Tensors.Helpers.Autotune.TunedKernels.TunedKernelSlot<TunedConv2DArgs> slot, in TunedConv2DArgs args,
        string im2colGemmId)
        => string.Equals(slot.Resolve(args.Shape(), args)?.Id, im2colGemmId, System.StringComparison.Ordinal);

    // Every API's guaranteed 1-D grid (WebGPU's 65535 workgroups per dimension).
    private const int MaxGroups = 65535;

    private const int G = PreActivatedConvKernelTemplate.GroupSize;

    private static void Run(Launcher launch, string name, IGpuBuffer[] buffers, int n, int[] tail)
    {
        const int chunk = MaxGroups * G;
        for (int offset = 0; offset < n; offset += chunk)
        {
            int count = System.Math.Min(chunk, n - offset);
            var ints = new int[2 + tail.Length];
            ints[0] = count;
            ints[1] = offset;
            System.Array.Copy(tail, 0, ints, 2, tail.Length);
            launch(name, (count + G - 1) / G, buffers, ints);
        }
    }

    /// <summary>As <see cref="IRowConcatBackend.TryConcatRows2"/>.</summary>
    internal static bool TryConcatRows2(Launcher launch, IGpuBuffer a, int colsA, IGpuBuffer b, int colsB,
        IGpuBuffer destination, int rows)
    {
        long n = (long)rows * ((long)colsA + colsB);
        if (rows <= 0 || colsA <= 0 || colsB <= 0 || n > int.MaxValue
            || a.Size < (long)rows * colsA || b.Size < (long)rows * colsB || destination.Size < n
            || ReferenceEquals(a, destination) || ReferenceEquals(b, destination))
            return false;
        Run(launch, PreActivatedConvKernelTemplate.ConcatRows2, new[] { a, destination, b }, (int)n,
            new[] { colsA, colsB });
        return true;
    }

    /// <summary>As <see cref="IConvPreActivationBackend.TryConv2DPreActivatedBiasActivation"/>: false (nothing launched)
    /// for an activation the epilogue does not apply, an empty shape, a column matrix past the im2col route's scratch
    /// limit (<see cref="TunedConv2DArgs.GemmScratchFits"/>), or a shape <paramref name="admits"/> leaves to the base
    /// path.</summary>
    internal static bool TryForward(IDirectGpuBackend backend, Launcher launch, RouteAdmits admits,
        ColumnsConvolution convolve,
        IGpuBuffer input, IGpuBuffer scale, IGpuBuffer shift, IGpuBuffer kernel, IGpuBuffer? bias, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth, int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, int dilationH, int dilationW,
        FusedActivationType activation)
    {
        if (!ConvEpilogue.Fuses(activation) || batch <= 0 || inChannels <= 0 || inHeight <= 0 || inWidth <= 0
            || outChannels <= 0 || outHeight <= 0 || outWidth <= 0 || kernelH <= 0 || kernelW <= 0
            || strideH <= 0 || strideW <= 0 || padH < 0 || padW < 0 || dilationH <= 0 || dilationW <= 0)
            return false;
        var args = new TunedConv2DArgs(input, kernel, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight,
            outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, bias, activation);
        long outCount = (long)batch * outChannels * outHeight * outWidth;
        if (!TunedConv2DArgs.GemmScratchFits(args.Shape()) || outCount > int.MaxValue
            || (long)batch * inChannels * inHeight * inWidth > int.MaxValue
            || input.Size < (long)batch * inChannels * inHeight * inWidth
            || kernel.Size < (long)outChannels * inChannels * kernelH * kernelW
            || scale.Size < inChannels || shift.Size < inChannels || output.Size < outCount
            || (bias is not null && bias.Size < outChannels) || !admits(args))
            return false;
        int columns = checked(batch * inChannels * kernelH * kernelW * outHeight * outWidth);
        using var col = backend.AllocateBuffer(columns);
        Run(launch, PreActivatedConvKernelTemplate.Im2Col, new[] { input, col, scale, shift }, columns, new[]
        {
            batch, inChannels, inHeight, inWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW,
            outHeight, outWidth,
        });
        convolve(args, col);
        return true;
    }

    /// <summary>Benchmarks: the permute, bias and ReLU as separate passes (the A arm against the one-pass epilogue).</summary>
    internal static volatile bool SeparateEpiloguePassesForBenchmarks;

    /// <summary>
    /// The im2col + GEMM convolution's output step: <paramref name="gemmOutput"/> is the GEMM's <c>[Cout, B * L]</c>
    /// (the output itself when B = 1); writes the NCHW output with the args' bias and ReLU in one pass. False (nothing
    /// launched) when the activation is not one the epilogue applies; the caller then permutes and runs the passes.
    /// </summary>
    internal static bool TryGemmEpilogue(Launcher launch, IGpuBuffer gemmOutput, in TunedConv2DArgs a)
    {
        if (SeparateEpiloguePassesForBenchmarks || !ConvEpilogue.Fuses(a.Activation)) return false;
        int total = a.OutputCount;
        if (total <= 0) return true;
        int flags = ConvEpilogue.Flags(a);
        int plane = a.OutHeight * a.OutWidth;
        // Without a bias the filter stands in for its binding (never read): a distinct read-only buffer on every API.
        var bias = a.Bias ?? a.Kernel;
        if (a.Batch == 1 || ReferenceEquals(gemmOutput, a.Output))
        {
            if (!ReferenceEquals(gemmOutput, a.Output)) return false;
            if (flags != 0)
                Run(launch, PreActivatedConvKernelTemplate.NchwEpilogue, new[] { bias, a.Output }, total,
                    new[] { a.OutChannels, plane, flags, 0, 0, 0 });
            return true;
        }
        Run(launch, PreActivatedConvKernelTemplate.GemmEpilogue, new[] { gemmOutput, a.Output, bias }, total,
            new[] { a.OutChannels, a.Batch, plane, flags, 0, 0 });
        return true;
    }
}
