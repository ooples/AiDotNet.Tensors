using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.Helpers.Autotune.TunedKernels;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// #1749: the pre-activated convolution (<see cref="IConvPreActivationBackend"/>:
/// <c>act(conv2d(relu(x * scale[c] + shift[c])) + bias)</c>, zero padding applied after the affine and ReLU) and the
/// two-input row concatenation (<see cref="IRowConcatBackend"/>) on every backend, against a host reference that
/// accumulates the convolution in double. Shapes are ragged (columns not a multiple of four, odd maps, dilation, stride,
/// padding wider than the filter's half) and degenerate (1 x 1 x 1). HIP's module is compiled as CUDA C++ under NVRTC.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class PreActivatedConvPortTests
{
    [SkippableFact]
    public void Cuda_matches_the_host_reference()
    {
        Skip.IfNot(AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend.IsCudaAvailable, "CUDA is not available.");
        using var backend = new AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA backend did not initialize.");
        // CUDA's convolution engine runs TF32 when the reduced-precision policy asks for it; its concatenation moves
        // float4s only, so the ragged rows are declined there and the engine copies them.
        CheckAll(backend, ragged: false, slot: null, route: null);
    }

    [SkippableFact]
    public void OpenCl_matches_the_host_reference()
    {
        Skip.IfNot(DirectOpenClContext.IsAvailable && DirectOpenClContext.GetDeviceCount() > 0, "No OpenCL device.");
        using var backend = new OpenClBackend(deviceIndex: 0);
        Skip.IfNot(backend.IsAvailable, "OpenCL backend did not initialize.");
        CheckAll(backend, ragged: true, backend.Conv2DForwardSlot, "opencl");
    }

    [SkippableFact]
    public void Vulkan_matches_the_host_reference()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        CheckAll(backend, ragged: true, backend.Conv2DForwardSlot, "vulkan");
    }

    [SkippableFact]
    public void Metal_matches_the_host_reference()
    {
        Skip.IfNot(System.Runtime.InteropServices.RuntimeInformation.IsOSPlatform(System.Runtime.InteropServices.OSPlatform.OSX),
            "Metal is only available on macOS.");
        using var backend = new MetalBackend();
        Skip.IfNot(backend.IsAvailable, "Metal is not available.");
        CheckAll(backend, ragged: true, backend.Conv2DForwardSlot, "metal");
    }

    [SkippableFact]
    public void Hip_matches_the_host_reference()
    {
        using var backend = new HipBackend();
        Skip.IfNot(backend.IsAvailable, "HIP is not available.");
        CheckAll(backend, ragged: true, backend.Conv2DForwardSlot, "hip");
    }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_matches_the_host_reference()
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        CheckAll(backend, ragged: true, backend.Conv2DForwardSlot, "webgpu");
    }
#endif

    [SkippableFact]
    public void Hip_module_compiles_as_cuda_cxx()
    {
        Skip.IfNot(AiDotNet.Tensors.Engines.DirectGpu.CUDA.NvrtcNativeBindings.IsAvailable, "NVRTC is not available.");
        string source = PreActivatedConvKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip);
        IntPtr program = IntPtr.Zero;
        Assert.Equal(AiDotNet.Tensors.Engines.DirectGpu.CUDA.NvrtcResult.Success,
            AiDotNet.Tensors.Engines.DirectGpu.CUDA.NvrtcNativeBindings.nvrtcCreateProgram(ref program, source,
                "preactivated_conv_hip", 0, IntPtr.Zero, IntPtr.Zero));
        try
        {
            var result = AiDotNet.Tensors.Engines.DirectGpu.CUDA.NvrtcNativeBindings.nvrtcCompileProgram(program, 1,
                new[] { "--gpu-architecture=compute_75" });
            Assert.True(result == AiDotNet.Tensors.Engines.DirectGpu.CUDA.NvrtcResult.Success,
                $"the HIP dialect did not compile ({result})");
        }
        finally
        {
            AiDotNet.Tensors.Engines.DirectGpu.CUDA.NvrtcNativeBindings.nvrtcDestroyProgram(ref program);
        }
    }

    [Fact]
    public void Every_dialect_declares_both_kernels()
    {
        foreach (var dialect in new[] { WinogradKernelDialect.OpenCl, WinogradKernelDialect.Hip, WinogradKernelDialect.Metal })
        {
            string source = PreActivatedConvKernelTemplate.GetModuleSource(dialect);
            foreach (var name in PreActivatedConvKernelTemplate.GetKernelNames())
                Assert.Contains(name + "(", source);
        }
        foreach (var name in PreActivatedConvKernelTemplate.GetKernelNames())
            Assert.Contains("void main()", PreActivatedConvKernelTemplate.GetGlslSource(name));
    }

    // batch, inC, H, W, outC, k, stride, pad, dilation, bias, ReLU.
    private static readonly int[][] Shapes =
    {
        new[] { 2, 16, 9, 7, 12, 1, 1, 0, 1, 0, 1 },    // DenseNet's dense layer (1x1, ReLU after)
        new[] { 2, 16, 9, 7, 12, 1, 1, 0, 1, 0, 0 },    // its transition (1x1, no activation)
        new[] { 2, 16, 9, 7, 12, 3, 1, 1, 1, 1, 1 },    // 3x3 padded: padding stays zero after the prologue
        new[] { 3, 3, 9, 7, 5, 3, 2, 1, 1, 1, 0 },      // strided, ragged channels
        new[] { 1, 5, 6, 5, 7, 3, 1, 2, 2, 1, 1 },      // dilated, padding wider than the filter's half
        new[] { 2, 4, 5, 5, 3, 1, 1, 1, 1, 0, 1 },      // a 1x1 filter padded: the border is relu(conv(0)) + bias
        new[] { 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1 },      // degenerate
        new[] { 2, 7, 17, 19, 33, 3, 1, 1, 1, 1, 1 },   // past a 256 group and a 64 x 64 GEMM tile
        // 144 x 116964 = 16.8M columns: past one launch's 65535 x 256 grid, so the im2col runs in two chunks (67 MB).
        new[] { 1, 16, 342, 342, 4, 3, 1, 1, 1, 1, 1 },
    };

    // One launch of the shape on throwaway data: whether the pre-activated route took it.
    private static bool Launch(IDirectGpuBackend backend, IConvPreActivationBackend pre, int[] s)
    {
        int batch = s[0], inC = s[1], h = s[2], w = s[3], outC = s[4], k = s[5], stride = s[6], pad = s[7], dil = s[8];
        int span = (k - 1) * dil + 1;
        int oh = (h + 2 * pad - span) / stride + 1, ow = (w + 2 * pad - span) / stride + 1;
        using var x = backend.AllocateBuffer(batch * inC * h * w);
        using var sc = backend.AllocateBuffer(inC);
        using var sh = backend.AllocateBuffer(inC);
        using var kk = backend.AllocateBuffer(outC * inC * k * k);
        using var y = backend.AllocateBuffer(batch * outC * oh * ow);
        bool took = pre.TryConv2DPreActivatedBiasActivation(x, sc, sh, kk, null, y, batch, inC, h, w, outC, oh, ow, k, k,
            stride, stride, pad, pad, dil, dil, FusedActivationType.ReLU);
        backend.Synchronize();
        return took;
    }

    // As Shapes, no activation after the convolution; the inputs get NaNs.
    private static readonly int[][] NanShapes =
    {
        new[] { 2, 3, 6, 5, 4, 3, 1, 1, 1, 1, 0 },     // 3x3 padded, bias: a NaN spreads to its 3x3 neighbourhood
        new[] { 1, 4, 5, 5, 3, 1, 1, 0, 1, 0, 0 },     // 1x1: a NaN reaches exactly its own pixel
    };

    private static float[] Rand(int n, int seed, float lo, float hi)
    {
        var rng = new Random(seed);
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = lo + (float)rng.NextDouble() * (hi - lo);
        return a;
    }

    // The pre-activated route serves where the convolution slot runs im2col + GEMM (PortablePreActivatedConv's selection
    // rule): forced there through the slot's override, every shape runs it; forced onto the direct kernel, it declines and
    // the engine's base path serves. Decisions are dropped around each so the override applies (a slot decides once).
    private static void CheckAll(IDirectGpuBackend backend, bool ragged,
        TunedKernelSlot<TunedConv2DArgs>? slot, string? route)
    {
        var pre = Assert.IsAssignableFrom<IConvPreActivationBackend>(backend);
        var op = TunedKernelOp.Conv2DForward;
        var previous = TunedKernelPolicy.OverrideFor(op);
        try
        {
            if (slot is not null)
            {
                TunedKernelPolicy.SetOverride(op, route + ".conv2d.direct");
                slot.InvalidateDecisions();
                Assert.False(Launch(backend, pre, Shapes[2]), "the direct route's shape took the pre-activated route");
                TunedKernelPolicy.SetOverride(op, route + ".conv2d.im2col_gemm");
                slot.InvalidateDecisions();
            }
            foreach (var s in Shapes) CheckConvolution(backend, pre, s, nanInputs: false);
            // NaN inputs: the pre-activation ReLU passes them (as the CPU batch norm's ReLU does), so every output whose
            // taps read one is NaN and every other output is finite. No activation after, so only the prologue decides.
            foreach (var s in NanShapes) CheckConvolution(backend, pre, s, nanInputs: true);
        }
        finally
        {
            TunedKernelPolicy.SetOverride(op, previous);
            slot?.InvalidateDecisions();
        }
        var concat = Assert.IsAssignableFrom<IRowConcatBackend>(backend);
        CheckConcat(backend, concat, 4, 12 * 64, 20 * 64, expectLaunch: true);
        CheckConcat(backend, concat, 2, 32, 4, expectLaunch: true);
        CheckConcat(backend, concat, 3, 5, 7, expectLaunch: ragged);
        CheckConcat(backend, concat, 1, 1, 1, expectLaunch: ragged);
        CheckConcat(backend, concat, 257, 3, 1, expectLaunch: ragged);
        using (var one = backend.AllocateBuffer(4))
        using (var dst = backend.AllocateBuffer(8))
        {
            Assert.False(concat.TryConcatRows2(one, 0, one, 4, dst, 1), "an empty input is the caller's to skip");
            Assert.False(concat.TryConcatRows2(one, 4, one, 4, dst, 2), "inputs shorter than rows x cols are refused");
        }
    }

    // A NaN-filled array: an output element a kernel never writes stays NaN and fails the comparison.
    private static float[] NaNs(int n)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = float.NaN;
        return a;
    }

    private static void CheckConvolution(IDirectGpuBackend backend, IConvPreActivationBackend pre, int[] s,
        bool nanInputs)
    {
        int batch = s[0], inC = s[1], h = s[2], w = s[3], outC = s[4], k = s[5], stride = s[6], pad = s[7], dil = s[8];
        bool withBias = s[9] != 0;
        var act = s[10] != 0 ? FusedActivationType.ReLU : FusedActivationType.None;
        int span = (k - 1) * dil + 1;
        int oh = (h + 2 * pad - span) / stride + 1, ow = (w + 2 * pad - span) / stride + 1;
        var x = Rand(batch * inC * h * w, 1, -1f, 1f);
        if (nanInputs)
            for (int i = 5; i < x.Length; i += 37) x[i] = float.NaN;
        var scale = Rand(inC, 2, 0.5f, 1.5f);
        var shift = Rand(inC, 3, -0.3f, 0.3f);
        var kernel = Rand(outC * inC * k * k, 4, -0.5f, 0.5f);
        var bias = Rand(outC, 5, -0.2f, 0.2f);
        string label = $"[{string.Join(",", s)}]";

        using var xBuf = backend.AllocateBuffer(x);
        using var sBuf = backend.AllocateBuffer(scale);
        using var tBuf = backend.AllocateBuffer(shift);
        using var kBuf = backend.AllocateBuffer(kernel);
        using var bBuf = backend.AllocateBuffer(bias);
        using var yBuf = backend.AllocateBuffer(NaNs(batch * outC * oh * ow));
        // An activation the epilogue does not apply launches nothing.
        Assert.False(pre.TryConv2DPreActivatedBiasActivation(xBuf, sBuf, tBuf, kBuf, withBias ? bBuf : null, yBuf, batch, inC,
            h, w, outC, oh, ow, k, k, stride, stride, pad, pad, dil, dil, FusedActivationType.Sigmoid), label + " sigmoid");
        Assert.True(pre.TryConv2DPreActivatedBiasActivation(xBuf, sBuf, tBuf, kBuf, withBias ? bBuf : null, yBuf, batch, inC,
            h, w, outC, oh, ow, k, k, stride, stride, pad, pad, dil, dil, act), label + " refused");
        backend.Synchronize();
        var y = backend.DownloadBuffer(yBuf);

        for (int n = 0; n < batch; n++)
            for (int o = 0; o < outC; o++)
                for (int py = 0; py < oh; py++)
                    for (int px = 0; px < ow; px++)
                    {
                        double sum = 0, magnitude = 0;
                        for (int c = 0; c < inC; c++)
                            for (int ky = 0; ky < k; ky++)
                                for (int kx = 0; kx < k; kx++)
                                {
                                    int iy = py * stride - pad + ky * dil, ix = px * stride - pad + kx * dil;
                                    if (iy < 0 || iy >= h || ix < 0 || ix >= w) continue;
                                    // CeAffPro: relu(fma(x, scale, shift)), a float.
                                    float a = (float)((double)x[((n * inC + c) * h + iy) * w + ix] * scale[c] + shift[c]);
                                    if (a < 0f) a = 0f;
                                    double term = (double)a * kernel[((o * inC + c) * k + ky) * k + kx];
                                    sum += term;
                                    magnitude += Math.Abs(term);
                                }
                        if (withBias) sum += bias[o];
                        if (act == FusedActivationType.ReLU && sum < 0) sum = 0;
                        float got = y[((n * outC + o) * oh + py) * ow + px];
                        // A float dot product of K terms: a few ulps of the terms' magnitude (TF32 on CUDA: ~1e-3).
                        double tol = (backend is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend ? 2e-3 : 1e-5)
                            * (1 + magnitude);
                        if (double.IsNaN(sum))
                        {
                            Assert.True(float.IsNaN(got), $"{label} y[{n},{o},{py},{px}] = {got}, expected NaN (a NaN input tap)");
                            continue;
                        }
                        Assert.True(Math.Abs(sum - got) <= tol,
                            $"{label} y[{n},{o},{py},{px}] = {got}, expected {sum} (tol {tol})");
                    }
    }

    private static void CheckConcat(IDirectGpuBackend backend, IRowConcatBackend concat, int rows, int colsA, int colsB,
        bool expectLaunch)
    {
        var a = Rand(rows * colsA, 7, -2f, 2f);
        var b = Rand(rows * colsB, 8, -2f, 2f);
        using var aBuf = backend.AllocateBuffer(a);
        using var bBuf = backend.AllocateBuffer(b);
        using var dBuf = backend.AllocateBuffer(NaNs(rows * (colsA + colsB)));
        bool launched = concat.TryConcatRows2(aBuf, colsA, bBuf, colsB, dBuf, rows);
        Assert.Equal(expectLaunch, launched);
        if (!launched) return;
        backend.Synchronize();
        var d = backend.DownloadBuffer(dBuf);
        int width = colsA + colsB;
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < width; c++)
            {
                float expected = c < colsA ? a[r * colsA + c] : b[r * colsB + c - colsA];
                Assert.True(TestHelpers.MathCompat.SingleToInt32Bits(expected)
                    == TestHelpers.MathCompat.SingleToInt32Bits(d[r * width + c]),
                    $"concat {rows}x({colsA}+{colsB}) [{r},{c}] = {d[r * width + c]}, expected {expected}");
            }
    }
}
