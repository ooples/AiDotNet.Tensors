using System;
using System.Runtime.InteropServices;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Diagnostics;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Engines.DirectGpu.WebGpu;
#endif
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The masked row logsumexp (<see cref="CpuEngine.TailLogSumExp{T}"/>) on each GPU backend, from a device-resident
/// log-softmax: the tail and its gradient against a float64 reference on the same float inputs, with nothing read back
/// to the host between the forward and the gradient (a backend that declined the kernel would fall back to the CPU loop
/// and show up as a download). Rows range from a broad softmax to one whose top-K hold all but about 1e-9 of the mass,
/// and K from a few ids to 1000, past the 256-thread workgroup, with rows wider than one 8192-column tile. Each test
/// skips where its backend is unavailable; the CI lanes select by name (Metal, Vulkan, OpenCl, Hip, Cuda, WebGpuDawn).
/// A decline is made to throw (ThrowOnGpuKernelFallback), so a backend cannot pass by computing on the host.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class TailLogSumExpBackendTests
{
    private readonly ITestOutputHelper _output;

    public TailLogSumExpBackendTests(ITestOutputHelper output) => _output = output;

    private static bool RequireGpu =>
        string.Equals(Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS"), "1", StringComparison.Ordinal);

    private static int OpenClDevice =>
        int.TryParse(Environment.GetEnvironmentVariable("AIDOTNET_TEST_OPENCL_DEVICE"), out int index) ? index : 0;

    // A float log-softmax whose rows put more and more mass on their ids (row r peaks at 2r), and the ids.
    private static (float[] Lsm, int[] Ids) Make(int rows, int cols, int k, int seed)
    {
        var rng = new Random(seed);
        var lsm = new float[rows * cols];
        var ids = new int[rows * k];
        for (int r = 0; r < rows; r++)
        {
            var chosen = Enumerable.Range(0, cols).OrderBy(_ => rng.Next()).Take(k).ToArray();
            var z = new double[cols];
            for (int c = 0; c < cols; c++) z[c] = rng.NextDouble() * 2 - 1;
            foreach (int c in chosen) z[c] = 2.0 * r + rng.NextDouble();
            double max = z.Max();
            double lse = max + Math.Log(z.Sum(v => Math.Exp(v - max)));
            for (int c = 0; c < cols; c++) lsm[r * cols + c] = (float)(z[c] - lse);
            Array.Copy(chosen, 0, ids, r * k, k);
        }

        return (lsm, ids);
    }

    // float64 on the float inputs: tail[r], and d(sum_r w[r] tail[r]) / d lsm.
    private static (double[] Tail, double[] Grad) Reference(float[] lsm, int[] ids, double[] w, int rows, int cols, int k)
    {
        var tail = new double[rows];
        var grad = new double[rows * cols];
        for (int r = 0; r < rows; r++)
        {
            var top = new System.Collections.Generic.HashSet<int>(ids.Skip(r * k).Take(k));
            double max = double.NegativeInfinity;
            for (int c = 0; c < cols; c++) if (!top.Contains(c)) max = Math.Max(max, lsm[r * cols + c]);
            double sum = 0;
            for (int c = 0; c < cols; c++) if (!top.Contains(c)) sum += Math.Exp(lsm[r * cols + c] - max);
            tail[r] = max + Math.Log(sum);
            for (int c = 0; c < cols; c++)
                grad[r * cols + c] = top.Contains(c) ? 0.0 : w[r] * Math.Exp(lsm[r * cols + c] - tail[r]);
        }

        return (tail, grad);
    }

    // A backend that is absent or failed to initialize skips the test, except under AIDOTNET_REQUIRE_GPU_TESTS=1, where
    // the lane exists to run it and a skip would pass without one assertion.
    private static void Unavailable(string reason)
    {
        if (RequireGpu)
            throw new InvalidOperationException(reason + " (AIDOTNET_REQUIRE_GPU_TESTS=1 requires the backend).");
        Skip.If(true, reason);
    }

    private static void Check(IDirectGpuBackend backend, bool borrowed)
    {
        // Every GPU backend implements the kernels; one that does not is a defect, not an absence.
        Assert.True(backend is ITailLogSumExpBackend, $"{backend.GetType().Name} has no masked logsumexp kernels.");
        // The tensor engine does not own a DirectGpuEngine it is handed, so both are disposed here.
        using var direct = new DirectGpuEngine(backend, borrowsBackend: borrowed);
        using var engine = new DirectGpuTensorEngine(direct);
        if (!engine.IsGpuAvailable) { Unavailable("The backend did not initialize."); return; }
        bool savedStrict = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        try
        {
            CheckCases(engine, backend);
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = savedStrict;
        }
    }

    private static void CheckCases(DirectGpuTensorEngine engine, IDirectGpuBackend backend)
    {
        foreach (var (rows, cols, k) in new[] { (13, 1000, 8), (5, 700, 200), (4, 20000, 300), (3, 3000, 1000) })
        {
            var (lsm, idArr) = Make(rows, cols, k, 17 + k);
            var w = Enumerable.Range(0, rows).Select(r => 0.5 + 0.1 * r).ToArray();
            var want = Reference(lsm, idArr, w, rows, cols, k);

            var x = engine.UploadToGpu(new Tensor<float>(lsm, new[] { rows, cols }), GpuTensorRole.Input);
            var weights = engine.UploadToGpu(new Tensor<float>(w.Select(v => (float)v).ToArray(), new[] { rows, 1 }), GpuTensorRole.Input);
            var ids = new Tensor<int>(idArr, new[] { rows, k });
            Tensor<float> tail;
            Tensor<float> grad;
            using (var residency = GpuResidencyScope.Begin(captureOperations: true))
            {
                using (var tape = new GradientTape<float>())
                {
                    tail = engine.TailLogSumExp(x, ids);
                    var loss = engine.ReduceSum(engine.TensorMultiply(tail, weights), new[] { 0, 1 }, keepDims: false);
                    grad = tape.ComputeGradients(loss, new[] { x })[x];
                }

                Assert.True(residency.Downloads == 0,
                    $"{backend.GetType().Name}: {residency.Downloads} downloads between the forward and the gradient: " +
                    string.Join("; ", residency.Events.Where(e => e.Kind == GpuTransferKind.DeviceToHost)
                        .Select(e => e.Operation ?? "?").Distinct()));
            }

            var gotTail = tail.ToArray();
            for (int r = 0; r < rows; r++)
            {
                Assert.True(Math.Abs(gotTail[r] - want.Tail[r]) <= 1e-4,
                    $"{backend.GetType().Name} K={k} row {r}: log tail {gotTail[r]:R}, float64 {want.Tail[r]:R}");
            }

            var gotGrad = grad.ToArray();
            double scale = want.Grad.Max(Math.Abs);
            double worst = 0;
            for (int i = 0; i < gotGrad.Length; i++) worst = Math.Max(worst, Math.Abs(gotGrad[i] - want.Grad[i]));
            Assert.True(worst <= 1e-4 * scale, $"{backend.GetType().Name} K={k}: gradient off by {worst:R} against max {scale:R}");
            for (int r = 0; r < rows; r++)
                for (int j = 0; j < k; j++)
                    Assert.Equal(0f, gotGrad[r * cols + idArr[r * k + j]]);
        }

        // A tail whose |max| dwarfs log(sum): -1e8 + log 2 rounds to -1e8, and the gradient must still split the mass
        // between the two unselected classes, not give each of them all of it.
        {
            var x = engine.UploadToGpu(new Tensor<float>(new[] { 0f, -1e8f, -1e8f }, new[] { 1, 3 }), GpuTensorRole.Input);
            var ids = new Tensor<int>(new[] { 0 }, new[] { 1, 1 });
            using var tape = new GradientTape<float>();
            var tail = engine.TailLogSumExp(x, ids);
            var grad = tape.ComputeGradients(engine.ReduceSum(tail, new[] { 0, 1 }, keepDims: false), new[] { x })[x];
            Assert.Equal(new[] { 0f, 0.5f, 0.5f }, grad.ToArray());
        }

        // Finite logits whose shifted difference overflows f32 (-3e38 - 3e38): the tail is the max and the far class
        // gets no weight.
        {
            var x = engine.UploadToGpu(new Tensor<float>(new[] { 0f, 3e38f, -3e38f }, new[] { 1, 3 }), GpuTensorRole.Input);
            var ids = new Tensor<int>(new[] { 0 }, new[] { 1, 1 });
            using var tape = new GradientTape<float>();
            var tail = engine.TailLogSumExp(x, ids);
            Assert.Equal(3e38f, tail.ToArray()[0]);
            var grad = tape.ComputeGradients(engine.ReduceSum(tail, new[] { 0, 1 }, keepDims: false), new[] { x })[x];
            Assert.Equal(new[] { 0f, 1f, 0f }, grad.ToArray());
        }

        // Under autocast the exact FP32 kernel still runs: strict fallback is on, so the host loop over device-resident
        // logits would throw.
        {
            var (lsm, idArr) = Make(13, 1000, 8, 5);
            var w = Enumerable.Repeat(1.0, 13).ToArray();
            var want = Reference(lsm, idArr, w, 13, 1000, 8);
            var x = engine.UploadToGpu(new Tensor<float>(lsm, new[] { 13, 1000 }), GpuTensorRole.Input);
            var ids = new Tensor<int>(idArr, new[] { 13, 8 });
            float[] got;
            using (new AutocastScope(PrecisionMode.Float16))
                got = engine.TailLogSumExp(x, ids).ToArray();
            for (int r = 0; r < 13; r++)
                Assert.True(Math.Abs(got[r] - want.Tail[r]) <= 1e-4,
                    $"{backend.GetType().Name} under autocast, row {r}: log tail {got[r]:R}, float64 {want.Tail[r]:R}");
        }
    }

    [SkippableFact]
    public void Cuda_TailLogSumExp_matches_float64_on_the_device()
    {
        CudaBackend backend;
        try { backend = new CudaBackend(); }
        catch (Exception e) when (!RequireGpu) { Skip.If(true, "CUDA: " + e.Message); return; }
        if (!backend.IsAvailable) { backend.Dispose(); Unavailable("CUDA is not available."); return; }
        Check(backend, borrowed: false);
    }

    [SkippableFact]
    public void OpenCl_TailLogSumExp_matches_float64_on_the_device()
    {
        OpenClBackend backend;
        try { backend = new OpenClBackend(OpenClDevice); }
        catch (Exception e) when (!RequireGpu) { Skip.If(true, "OpenCL: " + e.Message); return; }
        if (!backend.IsAvailable) { backend.Dispose(); Unavailable("OpenCL is not available."); return; }
        Check(backend, borrowed: false);
    }

    [SkippableFact]
    public void Hip_TailLogSumExp_matches_float64_on_the_device()
    {
        HipBackend backend;
        try { backend = new HipBackend(); }
        catch (Exception e) when (e is DllNotFoundException or PlatformNotSupportedException or TypeInitializationException
            or InvalidOperationException) { Unavailable("HIP: " + e.Message); return; }
        if (!backend.IsAvailable) { backend.Dispose(); Unavailable("HIP is not available."); return; }
        Check(backend, borrowed: false);
    }

    [SkippableFact]
    public void Metal_TailLogSumExp_matches_float64_on_the_device()
    {
        Skip.IfNot(RuntimeInformation.IsOSPlatform(OSPlatform.OSX), "Metal is only available on macOS.");
        var backend = new MetalBackend();
        if (!backend.IsAvailable) { backend.Dispose(); Unavailable("Metal is not available."); return; }
        Check(backend, borrowed: false);
    }

#if NET7_0_OR_GREATER
    // WebGpuBackend's WGSL masked logsumexp modules, run on Dawn (dawn.node) with WebGpuBackend's uniforms and grid;
    // buffers live on an OpenCL host (see DawnWebGpuTailBackend).
    [SkippableFact]
    public void WebGpuDawn_TailLogSumExp_matches_float64_on_the_device()
    {
        using var dawn = DawnWgslLauncher.TryCreate();
        if (dawn is null) { Unavailable("Set AIDOTNET_WEBGPU_NODE_DIR to a directory with node_modules/webgpu (npm install webgpu)."); return; }
        using var host = new OpenClBackend(OpenClDevice);
        if (!host.IsAvailable) { Unavailable("OpenCL (the buffer host) is not available."); return; }
        Check(new DawnWebGpuTailBackend(host, dawn), borrowed: true);
        _output.WriteLine("Dispatched on Dawn: " + string.Join(", ", dawn.Dispatched.OrderBy(e => e.Key).Select(e => $"{e.Key} x{e.Value}")));
        Assert.True(dawn.Dispatched.ContainsKey("TailLogSumExpFwd"), "The forward WGSL module never ran on Dawn.");
        Assert.True(dawn.Dispatched.ContainsKey("TailLogSumExpBwd"), "The backward WGSL module never ran on Dawn.");
    }
#endif

    [SkippableFact]
    public void Vulkan_TailLogSumExp_matches_float64_on_the_device()
    {
        var backend = VulkanBackend.Instance;
        if (!(backend.Initialize() && backend.IsGlslCompilerAvailable)) { Unavailable("Vulkan with a GLSL compiler is not available."); return; }
        Check(backend, borrowed: true);
    }

    // CPU-only source gates: every backend carries both kernels, and the GLSL compiles to SPIR-V where shaderc exists.
    [Fact]
    public void Every_backend_source_defines_the_masked_logsumexp_kernels()
    {
        foreach (string entry in new[] { TailLogSumExpKernels.ForwardName, TailLogSumExpKernels.BackwardName })
        {
            Assert.Contains(entry, CudaBackend.KnowledgeDistillationCudaSource);
            Assert.Contains(entry, HipBackend.KnowledgeDistillationHipSource);
            Assert.Contains(entry, OpenClBackend.KnowledgeDistillationOpenClSource);
            Assert.Contains(entry, MetalBackend.MslKnowledgeDistillationSource);
            Assert.Contains(entry, CudaBackend.KnowledgeDistillationCudaKernelNames);
            Assert.Contains(entry, OpenClBackend.KnowledgeDistillationOpenClKernelNames);
            Assert.Contains(entry, MetalBackend.KnowledgeDistillationMetalKernelNames);
        }

        foreach (string glsl in new[] { VulkanBackend.GlslTailLogSumExpFwd, VulkanBackend.GlslTailLogSumExpBwd })
        {
            Assert.StartsWith("#version 450", glsl);
            Assert.Contains("void main()", glsl);
            AssertBalanced(glsl);
        }

#if NET7_0_OR_GREATER
        foreach (string wgsl in new[] { WebGpuBackend.WgslTailLogSumExpFwd, WebGpuBackend.WgslTailLogSumExpBwd })
        {
            Assert.Contains("@compute @workgroup_size(256)", wgsl);
            Assert.Contains("fn main(", wgsl);
            Assert.DoesNotContain("?", wgsl);
            AssertBalanced(wgsl);
        }
#endif
    }

    [SkippableFact]
    public void Vulkan_masked_logsumexp_shaders_compile_to_spirv_on_the_cpu()
    {
        VulkanGlslCompiler? compiler;
        try { compiler = new VulkanGlslCompiler(); }
        catch (Exception ex) when (ex is DllNotFoundException or TypeInitializationException or BadImageFormatException) { compiler = null; }
        Skip.If(compiler is null || !compiler.IsAvailable, "libshaderc is unavailable on this host.");
        using (compiler)
        {
            foreach (var (name, source) in new[]
                     {
                         (nameof(VulkanBackend.GlslTailLogSumExpFwd), VulkanBackend.GlslTailLogSumExpFwd),
                         (nameof(VulkanBackend.GlslTailLogSumExpBwd), VulkanBackend.GlslTailLogSumExpBwd),
                     })
            {
                uint[]? spirv = compiler.CompileToSpirv(source);
                Assert.NotNull(spirv);
                Assert.True(spirv.Length > 5, $"{name} failed SPIR-V compilation: {compiler.LastError}");
                Assert.Equal(0x07230203u, spirv[0]);
            }
        }
    }

    // A float call on a GPU backend that cannot run the kernel is never computed on the host quietly: it throws under
    // the strict-fallback hook, and otherwise is counted as a fallback (and traced).
    [Fact]
    public void A_declined_masked_logsumexp_throws_under_strict_fallback_and_is_counted_otherwise()
    {
        bool saved = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        try
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            var ex = Assert.Throws<NotSupportedException>(
                () => DirectGpuTensorEngine.DeclineTailLogSumExp("TailLogSumExp", "TestBackend", null));
            Assert.Contains("TestBackend", ex.Message);

            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = false;
            DirectGpuTensorEngine.DeclineTailLogSumExp("TailLogSumExpGradient", "TestBackend", null);
            Assert.Contains(GpuLaunchProbe.Fallbacks, f => f.Contains("TailLogSumExpGradient"));
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = saved;
        }
    }

    private static void AssertBalanced(string source)
    {
        foreach (var (open, close) in new[] { ('(', ')'), ('{', '}'), ('[', ']') })
            Assert.Equal(source.Count(ch => ch == open), source.Count(ch => ch == close));
    }
}

#if NET7_0_OR_GREATER
/// <summary>
/// WebGpuBackend's masked logsumexp (its ITailLogSumExpBackend body: WgslTailLogSumExpFwd / Bwd, the same uniforms and
/// min(4096, rows) workgroups) dispatched on Dawn; buffers live on an OpenCL host and every other operation is forwarded
/// to it, as in DawnWebGpuKdBackend.
/// </summary>
internal sealed class DawnWebGpuTailBackend : DelegatingGpuBackend, ITailLogSumExpBackend
{
    private readonly OpenClBackend _host;
    private readonly DawnWgslLauncher _dawn;

    public DawnWebGpuTailBackend(OpenClBackend host, DawnWgslLauncher dawn) : base(host)
    {
        _host = host;
        _dawn = dawn;
    }

    private static float U32Bits(int value) => BitConverter.UInt32BitsToSingle((uint)value);

    // WebGpuBackend.ComputeWebGpuKdWorkgroups.
    private static int Workgroups(int rows) => Math.Min(4096, Math.Max(1, rows));

    bool ITailLogSumExpBackend.TryTailLogSumExpForward(IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols) return false;
        _dawn.Dispatch(_host, "TailLogSumExpFwd", WebGpuBackend.WgslTailLogSumExpFwd, "main", new[] { x, topIndices, tail },
            new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), 0f }, Workgroups(rows));
        return true;
    }

    bool ITailLogSumExpBackend.TryTailLogSumExpBackward(IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, IGpuBuffer gradTail,
        IGpuBuffer gradX, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols) return false;
        _dawn.Dispatch(_host, "TailLogSumExpBwd", WebGpuBackend.WgslTailLogSumExpBwd, "main", new[] { x, topIndices, tail, gradTail, gradX },
            new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), 0f }, Workgroups(rows));
        return true;
    }
}
#endif
