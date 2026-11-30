using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// #1749: the pre-activated convolution (<see cref="IConvPreActivationBackend"/>, falling back to the base path where it
/// declines) against the base path it replaces (the batch norm and ReLU as one pass, then the tuned convolution with its
/// bias and ReLU), median of 9 interleaved samples over DenseNet-121's convolution shapes at batch 8.
/// </summary>
/// <remarks>
/// Run each backend in its own process (filter on the method). With a Vulkan instance alive in the process, Intel's
/// OpenCL runtime on a RaptorLake iGPU ran every convolution route 4-330x slower and unevenly (fused Winograd 0.24 -> 82 ms,
/// im2col + GEMM 2.0 -> 21 ms), so the convolution slot's choices, measured or persisted in a clean process, no longer
/// ranked the routes. The engine never opens Vulkan beside OpenCL (Vulkan is opt-in, one backend per engine).
/// </remarks>
[Collection("DirectGpuSerial")]
[Trait("Category", "Benchmark")]
public sealed class PreActivatedConvRouteBenchmarks
{
    private readonly ITestOutputHelper _output;

    public PreActivatedConvRouteBenchmarks(ITestOutputHelper output) => _output = output;

    // inC, H(=W), outC, k (pad k / 2), ReLU after.
    private static readonly int[][] DenseNetShapes =
    {
        new[] { 64, 56, 128, 1, 1 }, new[] { 256, 56, 128, 1, 1 }, new[] { 128, 56, 32, 3, 0 },
        new[] { 128, 28, 128, 1, 1 }, new[] { 512, 28, 128, 1, 1 }, new[] { 128, 28, 32, 3, 0 },
        new[] { 256, 14, 128, 1, 1 }, new[] { 1024, 14, 128, 1, 1 }, new[] { 128, 14, 32, 3, 0 },
        new[] { 512, 7, 128, 1, 1 }, new[] { 1024, 7, 128, 1, 1 }, new[] { 128, 7, 32, 3, 0 },
        // transitions
        new[] { 256, 56, 128, 1, 0 }, new[] { 512, 28, 256, 1, 0 }, new[] { 1024, 14, 512, 1, 0 },
    };

    private const int Batch = 8;

    [SkippableFact]
    public void OpenCl_preactivated_route_vs_base_path()
    {
        Skip.IfNot(DirectOpenClContext.IsAvailable && DirectOpenClContext.GetDeviceCount() > 0, "No OpenCL device.");
        using var backend = new OpenClBackend(deviceIndex: 0);
        Skip.IfNot(backend.IsAvailable, "OpenCL backend did not initialize.");
        Run("OpenCL", backend, backend.Conv2DForwardSlot);
    }

    [SkippableFact]
    public void Vulkan_preactivated_route_vs_base_path()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        Run("Vulkan", backend, backend.Conv2DForwardSlot);
    }

    [SkippableFact]
    public void Vulkan_one_pass_gemm_epilogue_vs_separate_passes()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        RunEpilogue("Vulkan", backend);
    }

    // The im2col + GEMM output step as one pass (layout, bias, ReLU) against the permute, bias-add and ReLU passes it
    // replaced, through the pre-activated route (always im2col + GEMM), with a bias so all three passes are in play.
    // Shapes the route declines are reported and skipped. Median of 9 interleaved samples.
    private void RunEpilogue(string name, IDirectGpuBackend backend)
    {
        var pre = (IConvPreActivationBackend)backend;
        _output.WriteLine($"{name} device: {backend.DeviceName}");
        var rng = new Random(5);
        float[] Rand(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() - 0.5); return a; }
        try
        {
            foreach (var s in DenseNetShapes)
            {
                int c = s[0], hw = s[1], o = s[2], k = s[3], pad = k / 2;
                using var x = backend.AllocateBuffer(Rand(Batch * c * hw * hw));
                using var scale = backend.AllocateBuffer(Rand(c));
                using var shift = backend.AllocateBuffer(Rand(c));
                using var w = backend.AllocateBuffer(Rand(o * c * k * k));
                using var bias = backend.AllocateBuffer(Rand(o));
                using var y = backend.AllocateBuffer(Batch * o * hw * hw);
                bool Conv() => pre.TryConv2DPreActivatedBiasActivation(x, scale, shift, w, bias, y, Batch, c, hw, hw, o, hw, hw,
                    k, k, 1, 1, pad, pad, 1, 1, FusedActivationType.ReLU);
                bool took = false;
                for (int i = 0; i < 3; i++) took = Conv();
                if (!took) { _output.WriteLine($"{name} c{c} {hw}x{hw} o{o} k{k}: route declined (slot runs another route)"); continue; }
                var probe = Stopwatch.StartNew();
                Conv();
                backend.Synchronize();
                int reps = Math.Max(1, Math.Min(50, (int)(20.0 / Math.Max(0.01, probe.Elapsed.TotalMilliseconds))));
                var passes = new List<double>(); var onePass = new List<double>();
                for (int sample = 0; sample < 9; sample++)
                {
                    PortablePreActivatedConv.SeparateEpiloguePassesForBenchmarks = true;
                    passes.Add(Time(backend, () => Conv(), reps));
                    PortablePreActivatedConv.SeparateEpiloguePassesForBenchmarks = false;
                    onePass.Add(Time(backend, () => Conv(), reps));
                }
                passes.Sort(); onePass.Sort();
                _output.WriteLine($"{name} c{c} {hw}x{hw} o{o} k{k}: passes {passes[4]:F3} ms [{passes[0]:F3}-{passes[8]:F3}]  " +
                    $"one pass {onePass[4]:F3} ms [{onePass[0]:F3}-{onePass[8]:F3}]  ratio {onePass[4] / passes[4]:F2}");
            }
        }
        finally { PortablePreActivatedConv.SeparateEpiloguePassesForBenchmarks = false; }
    }

    private void Run(string name, IDirectGpuBackend backend,
        AiDotNet.Tensors.Helpers.Autotune.TunedKernels.TunedKernelSlot<TunedConv2DArgs> slot)
    {
        var pre = (IConvPreActivationBackend)backend;
        var epilogue = (IChannelEpilogueBackend)backend;
        var conv = (IConvBiasActivationBackend)backend;
        _output.WriteLine($"{name} device: {backend.DeviceName}");
        var rng = new Random(3);
        float[] Rand(int n) { var a = new float[n]; for (int i = 0; i < n; i++) a[i] = (float)(rng.NextDouble() - 0.5); return a; }
        foreach (var s in DenseNetShapes)
        {
            int c = s[0], hw = s[1], o = s[2], k = s[3], pad = k / 2;
            var act = s[4] != 0 ? FusedActivationType.ReLU : FusedActivationType.None;
            using var x = backend.AllocateBuffer(Rand(Batch * c * hw * hw));
            using var scale = backend.AllocateBuffer(Rand(c));
            using var shift = backend.AllocateBuffer(Rand(c));
            using var w = backend.AllocateBuffer(Rand(o * c * k * k));
            using var normalized = backend.AllocateBuffer(Batch * c * hw * hw);
            using var y = backend.AllocateBuffer(Batch * o * hw * hw);
            void BasePath()
            {
                Assert.True(epilogue.TryChannelEpilogue(x, null, scale, shift, normalized, Batch, c, hw * hw,
                    ChannelEpilogueActivation.Relu, 0f));
                Assert.True(conv.TryConv2DBiasActivation(normalized, w, null, y, Batch, c, hw, hw, o, hw, hw, k, k, 1, 1,
                    pad, pad, 1, 1, act));
            }
            bool took = false;
            void NewPath()
            {
                took = pre.TryConv2DPreActivatedBiasActivation(x, scale, shift, w, null, y, Batch, c, hw, hw, o, hw, hw, k, k,
                    1, 1, pad, pad, 1, 1, act);
                if (!took) BasePath();
            }
            // Warm-up: kernels built, the convolution slot tuned for both inputs.
            for (int i = 0; i < 3; i++) { BasePath(); NewPath(); }
            backend.Synchronize();
            var probe = Stopwatch.StartNew();
            BasePath();
            backend.Synchronize();
            int reps = Math.Max(1, Math.Min(50, (int)(20.0 / Math.Max(0.01, probe.Elapsed.TotalMilliseconds))));
            var a = new List<double>(); var b = new List<double>();
            for (int sample = 0; sample < 9; sample++)
            {
                a.Add(Time(backend, BasePath, reps));
                b.Add(Time(backend, NewPath, reps));
            }
            a.Sort(); b.Sort();
            double tBn = Time(backend, () => epilogue.TryChannelEpilogue(x, null, scale, shift, normalized, Batch, c, hw * hw,
                ChannelEpilogueActivation.Relu, 0f), reps);
            double tConv = Time(backend, () => conv.TryConv2DBiasActivation(normalized, w, null, y, Batch, c, hw, hw, o, hw, hw,
                k, k, 1, 1, pad, pad, 1, 1, act), reps);
            _output.WriteLine($"  reps {reps} bn {tBn:F3} conv {tConv:F3}");
            _output.WriteLine(
                $"{name} c{c} {hw}x{hw} o{o} k{k}: base {a[4]:F3} ms [{a[0]:F3}-{a[8]:F3}]  new {b[4]:F3} ms [{b[0]:F3}-{b[8]:F3}]  " +
                $"ratio {b[4] / a[4]:F2}  route {(took ? "preact" : "base")}  conv {Decision(slot, normalized, w, y, c, hw, o, k, act)}");
        }
    }

    // The convolution slot's decision for the base path's convolution: route, reason and measured times.
    private static string Decision(AiDotNet.Tensors.Helpers.Autotune.TunedKernels.TunedKernelSlot<TunedConv2DArgs> slot,
        IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output, int c, int hw, int o, int k, FusedActivationType act)
    {
        var shape = new TunedConv2DArgs(input, kernel, output, Batch, c, hw, hw, o, hw, hw, k, k, 1, 1, k / 2, k / 2, 1, 1,
            null, act).Shape();
        foreach (var d in slot.CachedDecisions)
            if (d.Shape.Equals(shape))
                return $"{d.CandidateId} ({d.Reason}; ref {d.ReferenceId} {d.ReferenceMilliseconds:F3} ms, cand {d.CandidateMilliseconds:F3} ms)";
        return "undecided";
    }

    private static double Time(IDirectGpuBackend backend, Action run, int reps)
    {
        backend.Synchronize();
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < reps; i++) run();
        backend.Synchronize();
        return sw.Elapsed.TotalMilliseconds / reps;
    }
}
