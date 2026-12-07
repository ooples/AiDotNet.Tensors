// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.IO;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// Inference over weights held in the streaming pool's bf16 store (read-only by design). The CPU engine read a bf16
/// weight's bias through the write-intent accessor, so a linear layer over bf16 weights threw "Cannot mutate a
/// streaming tensor"; the GPU engine uploaded such a weight at fp32 size. The values here are exact in bf16, so every
/// path must reproduce the plain fp32 reference.
/// </summary>
[Collection("WeightRegistry")]
public class StreamingBf16InferenceTests
{
    private const int M = 3, K = 8, N = 5;

    private static float Value(int i, int salt) => ((i * 7 + salt) % 17 - 8) / 64f;   // exact in bf16

    private static Tensor<T> Filled<T>(int[] shape, int salt, Func<float, T> cast)
    {
        var t = new Tensor<T>(shape);
        for (int i = 0; i < t.Length; i++) t.SetFlat(i, cast(Value(i, salt)));
        return t;
    }

    // The engine's backend, looked up under an op lease (GetBackend asserts one under AIDOTNET_GPU_LEASE_STRICT=1).
    private static IDirectGpuBackend? BackendOf(DirectGpuTensorEngine gpu)
    {
        using (gpu.EnterGpuOp()) return gpu.GetBackend();
    }

    private static bool HasDeviceMemory(DirectGpuTensorEngine gpu, IDeviceMemoryPressure memory)
    {
        using (gpu.EnterGpuOp()) return memory.TryGetDeviceMemory(out _, out _);
    }

    // The up and down forward GEMM kernels the fused MoE launches during run (PortableMoe.ForwardGemmObserver).
    private static System.Collections.Generic.List<string> ForwardGemms(Action run)
    {
        var launched = new System.Collections.Generic.List<string>();
        var before = PortableMoe.ForwardGemmObserver;
        PortableMoe.ForwardGemmObserver = launched.Add;
        try { run(); }
        finally { PortableMoe.ForwardGemmObserver = before; }
        return launched;
    }

    private static string Configure()
    {
        var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-bf16-inf-{Guid.NewGuid():N}");
        WeightRegistry.Configure(new GpuOffloadOptions
        {
            StreamingBackingStorePath = dir,
            StreamingPoolMaxResidentBytes = 1024L * 1024,
            StreamingStoreDtype = StreamingStoreDtype.Bf16,
        });
        WeightRegistry.SetStreamingExecutionTraining(false);
        return dir;
    }

    private static void Cleanup(string dir)
    {
        WeightRegistry.SetStreamingExecutionTraining(null);
        WeightRegistry.Reset();
        if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
    }

    private static Tensor<T> Stream<T>(Tensor<T> t)
    {
        t.Lifetime = WeightLifetime.Streaming;
        WeightRegistry.RegisterWeight(t);
        Assert.Equal((byte)1, t.StreamingStoreEncoding);   // bf16
        return t;
    }

    private static void Linear<T>(IEngine engine, Func<float, T> cast, Func<T, double> back)
    {
        var x = Filled(new[] { M, K }, 1, cast);
        // Reference: the same values in ordinary (non-streamed) tensors.
        var expected = new CpuEngine().FusedLinear(x, Filled(new[] { K, N }, 2, cast), Filled(new[] { N }, 3, cast), FusedActivationType.None);
        var dir = Configure();
        try
        {
            var w = Stream(Filled(new[] { K, N }, 2, cast));
            var b = Stream(Filled(new[] { N }, 3, cast));
            var y = engine.FusedLinear(x, w, b, FusedActivationType.None);
            for (int i = 0; i < M * N; i++)
                Assert.True(Math.Abs(back(y.GetFlat(i)) - back(expected.GetFlat(i))) <= 1e-5,
                    $"[{i}] {back(y.GetFlat(i))} vs {back(expected.GetFlat(i))}");
        }
        finally { Cleanup(dir); }
    }

    [Fact]
    public void Cpu_linear_layer_reads_bf16_streamed_weights_and_bias_float() => Linear(new CpuEngine(), v => v, v => v);

    [Fact]
    public void Cpu_linear_layer_reads_bf16_streamed_weights_and_bias_double() => Linear(new CpuEngine(), v => (double)v, v => v);

    [SkippableFact]
    public void Gpu_keeps_bf16_streamed_weights_bf16_on_the_device_and_matches_the_reference()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        try
        {
            long before = gpu.Bf16WeightBytesUploaded;
            Linear<float>(gpu, v => v, v => v);
            // The weight went up as bf16 (2 bytes per element), not through the fp32 host view.
            Assert.True(gpu.Bf16WeightBytesUploaded - before >= 2L * K * N,
                $"bf16 weight bytes uploaded {gpu.Bf16WeightBytesUploaded - before}, expected at least {2L * K * N}");
        }
        finally { gpu.Dispose(); }
    }

    /// <summary>
    /// A device byte budget on the bf16 weight copies: three layers whose bf16 copies need more than the budget run with
    /// the least recently used copies evicted and re-uploaded on reuse, and every output equals the unbounded result.
    /// Without the budget the engine kept every copy (device bytes above the budget, no evictions), so a model whose bf16
    /// weights exceed the card could not run.
    /// </summary>
    [SkippableFact]
    public void Gpu_bf16_weight_budget_evicts_least_recently_used_copies_and_keeps_results()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        if (BackendOf(gpu) is not IBf16WidenBackend { CanWidenBf16: true }) { gpu.Dispose(); Skip.If(true, "The backend keeps no bf16 weight copies"); return; }
        var cpu = new CpuEngine();
        var x = Filled(new[] { M, K }, 1, v => v);
        var dir = Configure();
        try
        {
            const int layers = 3;
            var w = new Tensor<float>[layers];
            var b = new Tensor<float>[layers];
            var expected = new Tensor<float>[layers];
            for (int l = 0; l < layers; l++)
            {
                expected[l] = cpu.FusedLinear(x, Filled(new[] { K, N }, 2 + l, v => v), Filled(new[] { N }, 7 + l, v => v), FusedActivationType.None);
                w[l] = Stream(Filled(new[] { K, N }, 2 + l, v => v));
                b[l] = Stream(Filled(new[] { N }, 7 + l, v => v));
            }
            long pair = 4L * ((2 * K * N + 3) / 4) + 4L * ((2 * N + 3) / 4);   // one layer's device copies
            gpu.Bf16WeightDeviceBudgetBytes = 2 * pair;
            long evictions0 = gpu.Bf16WeightEvictions, uploaded0 = gpu.Bf16WeightBytesUploaded;
            foreach (int l in new[] { 0, 1, 2, 0 })
            {
                var y = gpu.FusedLinear(x, w[l], b[l], FusedActivationType.None);
                for (int i = 0; i < M * N; i++)
                    Assert.True(Math.Abs(y.GetFlat(i) - expected[l].GetFlat(i)) <= 1e-5,
                        $"layer {l} [{i}] {y.GetFlat(i)} vs {expected[l].GetFlat(i)}");
                Assert.True(gpu.Bf16WeightDeviceBytes <= 2 * pair,
                    $"after layer {l}: {gpu.Bf16WeightDeviceBytes} device bytes held, budget {2 * pair}");
            }
            // Layer 2 evicts layer 0's pair; layer 0 again evicts layer 1's pair and is uploaded a second time.
            Assert.Equal(4, gpu.Bf16WeightEvictions - evictions0);
            Assert.Equal(2L * (4 * (K * N + N)), gpu.Bf16WeightBytesUploaded - uploaded0);
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    /// <summary>
    /// The fused mixture-of-experts forward over bf16-streamed expert banks reads the banks as bf16 (kept device copies,
    /// or copies streamed for the call under KeepAdmitted), with no fp32 copy of a bank: it matches the host forward over
    /// the same values, and with a budget smaller than one bank every bank is streamed and none is kept.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gpu_moe_forward_reads_bf16_expert_banks_directly(bool streamed)
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        if (BackendOf(gpu) is not IMoeKernelBackend { MoeKernelsReady: true, MoeBf16WeightGemm: true })
        { gpu.Dispose(); Skip.If(true, "The backend has no bf16-weight MoE GEMMs"); return; }
        const int n = 70, d = 24, g = 6, k = 2, f = 20;
        var cpu = new CpuEngine();
        var x = Filled(new[] { n, d }, 11, v => v);
        var scores = Filled(new[] { n, g }, 12, v => 0.5f + 0.4f * v);
        var dir = Configure();
        try
        {
            var w1 = Stream(Filled(new[] { g, d, f }, 13, v => 0.5f * v));
            var w3 = Stream(Filled(new[] { g, d, f }, 14, v => 0.5f * v));
            var w2 = Stream(Filled(new[] { g, f, d }, 15, v => 0.5f * v));
            // The reference reads the streamed weights' own (bf16-rounded) values on the host.
            var expected = MixtureOfExperts.SwiGluExperts(cpu, x, scores, null, w1.Clone(), w3.Clone(), w2.Clone(), k, 1, out _);
            long bank = 4L * ((2L * g * d * f + 3) / 4);
            if (streamed)
            {
                gpu.Bf16WeightDeviceBudgetBytes = bank / 2;
                gpu.Bf16WeightResidencyPolicy = Bf16WeightResidency.KeepAdmitted;
            }
            long streamed0 = gpu.Bf16WeightBytesStreamed;
            for (int rep = 0; rep < 3; rep++)
            {
                Tensor<float> y = null!;
                var gemms = ForwardGemms(() => y = MixtureOfExperts.SwiGluExperts(gpu, x, scores, null, w1, w3, w2, k, 1, out _));
                // Both GEMMs read the banks as bf16: an fp32 fallback over widened copies would give the same values.
                Assert.Equal(2, gemms.Count);
                Assert.All(gemms, name => Assert.EndsWith(MoeKernelTemplate.Bf16WeightSuffix, name));
                Assert.StartsWith(MoeKernelTemplate.Up, gemms[0]);
                Assert.StartsWith(MoeKernelTemplate.Down, gemms[1]);
                double scale = 1;
                for (int i = 0; i < expected.Length; i++) scale = Math.Max(scale, Math.Abs(expected.GetFlat(i)));
                for (int i = 0; i < expected.Length; i++)
                    Assert.True(Math.Abs(y.GetFlat(i) - expected.GetFlat(i)) <= 3e-3 * scale,
                        $"rep {rep} [{i}] {y.GetFlat(i)} vs {expected.GetFlat(i)}");
            }
            if (streamed)
            {
                Assert.Equal(3 * 3 * 2L * g * d * f, gpu.Bf16WeightBytesStreamed - streamed0);
                Assert.Equal(0, gpu.Bf16WeightDeviceBytes);
            }
            else
            {
                Assert.Equal(0, gpu.Bf16WeightBytesStreamed - streamed0);
                Assert.NotNull(gpu.Bf16DeviceCopyOf(w1));
                Assert.Equal(3 * bank, gpu.Bf16WeightDeviceBytes);
            }
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    /// <summary>
    /// The cp.async-staged bf16-weight tensor-core forward GEMMs (the default on eligible shapes) give bit-identical outputs
    /// to the register-staged ones: same expert passes, same mma order, same TF32 operands, and the SwiGLU activation the
    /// staged up-projection writes for the staged down-projection is the register-staged down-projection's own expression
    /// of the same h1 and h3. The shapes cover partial row and column tiles, row tiles that straddle experts, more k steps
    /// than pipeline stages, and expert widths that are a multiple of 32 but not of 64.
    /// </summary>
    [SkippableTheory]
    [InlineData(150, 48, 6, 2, 64)]
    [InlineData(130, 64, 8, 2, 96)]
    [InlineData(64, 32, 4, 1, 32)]
    [InlineData(97, 80, 8, 3, 128)]
    [InlineData(300, 256, 16, 4, 192)]
    public void Gpu_moe_async_staged_forward_is_bit_identical(int n, int d, int g, int k, int f)
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        // cp.async and the MoE tensor-core module need compute capability 8.0: a pre-Ampere CUDA device has neither variant
        // by design. Any other CUDA device that lacks them is a defect, and skips with the generic reason below.
        if (BackendOf(gpu) is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend { ComputeCapabilityMajorForTest: < 8 } cuda)
        {
            int major = cuda.ComputeCapabilityMajorForTest;
            gpu.Dispose();
            Skip.If(true, $"The cp.async-staged bf16-weight MoE GEMMs require sm_80 or later (compute capability {major}.x here)");
            return;
        }
        // Only a backend with the cp.async-staged GEMMs (CUDA) has two staging variants to compare.
        if (BackendOf(gpu) is not IMoeKernelBackend { MoeKernelsReady: true, MoeBf16WeightGemm: true, MoeTensorCoreGemm: true, MoeAsyncStagedGemm: true })
        { gpu.Dispose(); Skip.If(true, "The backend has no cp.async-staged bf16-weight MoE GEMMs"); return; }
        var x = Filled(new[] { n, d }, 21, v => v);
        var scores = Filled(new[] { n, g }, 22, v => 0.5f + 0.4f * v);
        var dir = Configure();
        bool before = MoeKernelTemplate.AsyncStagingEnabled;
        try
        {
            var w1 = Stream(Filled(new[] { g, d, f }, 23, v => 0.5f * v));
            var w3 = Stream(Filled(new[] { g, d, f }, 24, v => 0.5f * v));
            var w2 = Stream(Filled(new[] { g, f, d }, 25, v => 0.5f * v));
            string upRegister = MoeKernelTemplate.Up + MoeKernelTemplate.TensorCoreSuffix + MoeKernelTemplate.Bf16WeightSuffix;
            string downRegister = MoeKernelTemplate.Down + MoeKernelTemplate.TensorCoreSuffix + MoeKernelTemplate.Bf16WeightSuffix;
            string upAsync = MoeKernelTemplate.Up + MoeKernelTemplate.AsyncStagedSuffix + MoeKernelTemplate.SwiGluActSuffix + MoeKernelTemplate.Bf16WeightSuffix;
            string downAsync = MoeKernelTemplate.Down + MoeKernelTemplate.AsyncStagedSuffix + MoeKernelTemplate.SwiGluActSuffix + MoeKernelTemplate.Bf16WeightSuffix;
            MoeKernelTemplate.AsyncStagingEnabled = false;
            float[] reference = null!;
            var registerGemms = ForwardGemms(() => reference = MixtureOfExperts.SwiGluExperts(gpu, x, scores, null, w1, w3, w2, k, 1, out _).ToArray());
            Assert.Equal(new[] { upRegister, downRegister }, registerGemms);
            MoeKernelTemplate.AsyncStagingEnabled = true;
            Assert.True(MoeKernelTemplate.AsyncStagingApplies(true, 2 * f, d, f) && MoeKernelTemplate.AsyncStagingApplies(false, d, f, f));
            float[] staged = null!;
            var asyncGemms = ForwardGemms(() => staged = MixtureOfExperts.SwiGluExperts(gpu, x, scores, null, w1, w3, w2, k, 1, out _).ToArray());
            // Two different kernels, or the bit-identity below would compare a kernel with itself.
            Assert.Equal(new[] { upAsync, downAsync }, asyncGemms);
            Assert.Equal(reference.Length, staged.Length);
            for (int i = 0; i < reference.Length; i++)
                Assert.True(TestHelpers.MathCompat.SingleToInt32Bits(reference[i]) == TestHelpers.MathCompat.SingleToInt32Bits(staged[i]),
                    $"[{i}] {staged[i]:R} vs {reference[i]:R}");
        }
        finally
        {
            MoeKernelTemplate.AsyncStagingEnabled = before;
            gpu.Dispose(); Cleanup(dir);
        }
    }

    /// <summary>
    /// KeepAdmitted under a budget for two of three layers, over passes in layer order: the first two layers' copies stay
    /// (no eviction, no re-upload), the third is streamed on every use, and every output equals the unbounded result.
    /// Least-recently-used eviction re-uploads every layer on every pass of the same loop.
    /// </summary>
    [SkippableTheory]
    [InlineData(Bf16WeightResidency.KeepAdmitted)]
    [InlineData(Bf16WeightResidency.LeastRecentlyUsed)]
    public void Gpu_bf16_keep_admitted_streams_only_what_the_budget_cannot_hold(Bf16WeightResidency policy)
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        if (BackendOf(gpu) is not IBf16WidenBackend { CanWidenBf16: true }) { gpu.Dispose(); Skip.If(true, "The backend keeps no bf16 weight copies"); return; }
        var cpu = new CpuEngine();
        var x = Filled(new[] { M, K }, 1, v => v);
        var dir = Configure();
        try
        {
            const int layers = 3, passes = 4;
            var w = new Tensor<float>[layers];
            var b = new Tensor<float>[layers];
            var expected = new Tensor<float>[layers];
            for (int l = 0; l < layers; l++)
            {
                expected[l] = cpu.FusedLinear(x, Filled(new[] { K, N }, 2 + l, v => v), Filled(new[] { N }, 7 + l, v => v), FusedActivationType.None);
                w[l] = Stream(Filled(new[] { K, N }, 2 + l, v => v));
                b[l] = Stream(Filled(new[] { N }, 7 + l, v => v));
            }
            long pair = 4L * ((2 * K * N + 3) / 4) + 4L * ((2 * N + 3) / 4);   // one layer's device copies
            gpu.Bf16WeightDeviceBudgetBytes = 2 * pair;
            gpu.Bf16WeightResidencyPolicy = policy;
            long evictions0 = gpu.Bf16WeightEvictions, uploaded0 = gpu.Bf16WeightBytesUploaded, streamed0 = gpu.Bf16WeightBytesStreamed;
            for (int pass = 0; pass < passes; pass++)
                for (int l = 0; l < layers; l++)
                {
                    var y = gpu.FusedLinear(x, w[l], b[l], FusedActivationType.None);
                    for (int i = 0; i < M * N; i++)
                        Assert.True(Math.Abs(y.GetFlat(i) - expected[l].GetFlat(i)) <= 1e-5,
                            $"pass {pass} layer {l} [{i}] {y.GetFlat(i)} vs {expected[l].GetFlat(i)}");
                    Assert.True(gpu.Bf16WeightDeviceBytes <= 2 * pair,
                        $"pass {pass} layer {l}: {gpu.Bf16WeightDeviceBytes} device bytes held, budget {2 * pair}");
                }
            long layerBytes = 2L * (K * N + N);
            if (policy == Bf16WeightResidency.KeepAdmitted)
            {
                Assert.Equal(0, gpu.Bf16WeightEvictions - evictions0);
                Assert.Equal(passes * layerBytes, gpu.Bf16WeightBytesStreamed - streamed0);
                // Layers 0 and 1 once each, layer 2 on every pass.
                Assert.Equal((2 + passes) * layerBytes, gpu.Bf16WeightBytesUploaded - uploaded0);
                Assert.NotNull(gpu.Bf16DeviceCopyOf(w[0]));
                Assert.NotNull(gpu.Bf16DeviceCopyOf(w[1]));
                Assert.Null(gpu.Bf16DeviceCopyOf(w[2]));
            }
            else
            {
                // A cyclic scan under least-recently-used eviction: every use after the first two misses.
                Assert.Equal(0, gpu.Bf16WeightBytesStreamed - streamed0);
                Assert.Equal(layers * passes * layerBytes, gpu.Bf16WeightBytesUploaded - uploaded0);
            }
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    /// <summary>
    /// The device cap binds the bf16 copies, not only the budget: with a budget far above the card's free memory (a
    /// budget sized for the weights alone, ignoring activations, logits and temporaries), a copy is admitted only while
    /// the device keeps its headroom free, and the rest stream. When the forward's own allocations later take the
    /// headroom, kept copies are released (least recently used first) before anything else is admitted, under either
    /// policy. Outputs stay exact throughout. The device's free memory is simulated through the engine's probe.
    /// </summary>
    [SkippableTheory]
    [InlineData(Bf16WeightResidency.KeepAdmitted)]
    [InlineData(Bf16WeightResidency.LeastRecentlyUsed)]
    public void Gpu_bf16_copies_respect_the_device_headroom_not_only_the_budget(Bf16WeightResidency policy)
    {
        // Constructed directly: an initialization failure fails the test; only a missing GPU skips.
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        if (BackendOf(gpu) is not IBf16WidenBackend { CanWidenBf16: true }) { gpu.Dispose(); Skip.If(true, "The backend keeps no bf16 weight copies"); return; }
        var cpu = new CpuEngine();
        var x = Filled(new[] { M, K }, 1, v => v);
        var dir = Configure();
        try
        {
            const int layers = 3, passes = 3;
            var w = new Tensor<float>[layers];
            var b = new Tensor<float>[layers];
            var expected = new Tensor<float>[layers];
            for (int l = 0; l < layers; l++)
            {
                expected[l] = cpu.FusedLinear(x, Filled(new[] { K, N }, 2 + l, v => v), Filled(new[] { N }, 7 + l, v => v), FusedActivationType.None);
                w[l] = Stream(Filled(new[] { K, N }, 2 + l, v => v));
                b[l] = Stream(Filled(new[] { N }, 7 + l, v => v));
            }
            long pair = 4L * ((2 * K * N + 3) / 4) + 4L * ((2 * N + 3) / 4);   // one layer's device copies
            const long headroom = 1L << 20;
            long activations = 0;
            // A card whose free memory is two layers' copies above the headroom, minus what the copies and the
            // simulated activations hold. The budget alone would admit all three layers.
            gpu.Bf16WeightDeviceBudgetBytes = 100 * pair;
            gpu.Bf16WeightResidencyPolicy = policy;
            gpu.Bf16DeviceHeadroomBytes = headroom;
            gpu.Bf16DeviceMemoryProbe = () => (headroom + 2 * pair - gpu.Bf16WeightDeviceBytes - activations, 1L << 34);
            for (int pass = 0; pass < passes; pass++)
                for (int l = 0; l < layers; l++)
                {
                    var y = gpu.FusedLinear(x, w[l], b[l], FusedActivationType.None);
                    for (int i = 0; i < M * N; i++)
                        Assert.True(Math.Abs(y.GetFlat(i) - expected[l].GetFlat(i)) <= 1e-5,
                            $"pass {pass} layer {l} [{i}] {y.GetFlat(i)} vs {expected[l].GetFlat(i)}");
                    Assert.True(gpu.Bf16WeightDeviceBytes <= 2 * pair,
                        $"pass {pass} layer {l}: {gpu.Bf16WeightDeviceBytes} device bytes held, device room {2 * pair}");
                }
            // The forward's own allocations grow by one layer's copies: the next use must free room first.
            activations = pair;
            long evictions0 = gpu.Bf16WeightEvictions;
            for (int l = 0; l < layers; l++)
            {
                var y = gpu.FusedLinear(x, w[l], b[l], FusedActivationType.None);
                for (int i = 0; i < M * N; i++)
                    Assert.True(Math.Abs(y.GetFlat(i) - expected[l].GetFlat(i)) <= 1e-5, $"shrunk layer {l} [{i}]");
                Assert.True(gpu.Bf16WeightDeviceBytes <= pair,
                    $"after the activations grew, layer {l}: {gpu.Bf16WeightDeviceBytes} device bytes held, device room {pair}");
            }
            Assert.True(gpu.Bf16WeightEvictions > evictions0, "no kept copy was released when the headroom was taken");
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    /// <summary>
    /// Every way a streamed bf16 weight can reach the device gives the same bits:
    /// <list type="bullet">
    /// <item>straight from the page-locked store bytes;</item>
    /// <item>through the staging chunks after the driver refuses to page-lock the store;</item>
    /// <item>through the weight's fp32 buffer when the store is not page-locked and no staging chunk can be allocated;</item>
    /// <item>from store bytes the pool paged out to its backing file and back in between passes.</item>
    /// </list>
    /// Host memory pressure is what selects the last three, so a forward under pressure must not differ from one
    /// without it. Regression guard: this passes on the current code.
    /// </summary>
    [SkippableTheory]
    [InlineData("refused")]
    [InlineData("no-staging")]
    [InlineData("paged")]
    public void Gpu_streamed_bf16_weights_give_the_same_bits_on_every_upload_path(string path)
    {
        const int m = 37, k = 256, n = 384, layers = 3, passes = 3;
        var probe = new DirectGpuTensorEngine();
        bool cudaAvailable = probe.IsGpuAvailable && BackendOf(probe) is AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend;
        probe.Dispose();
        Skip.IfNot(cudaAvailable, "The upload paths are CUDA backend paths");
        var x = Filled(new[] { m, k }, 1, v => v);
        long layerBytes = 2L * k * n + 2L * n;

        float[][] Run(string variant)
        {
            var gpu = new DirectGpuTensorEngine();
            var cuda = BackendOf(gpu) as AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend
                ?? throw new InvalidOperationException("no CUDA backend");
            var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-bf16-inf-{Guid.NewGuid():N}");
            WeightRegistry.Configure(new GpuOffloadOptions
            {
                StreamingBackingStorePath = dir,
                // "paged": room for one layer's store bytes, so every pass pages the others in from the backing file.
                StreamingPoolMaxResidentBytes = variant == "paged" ? layerBytes + 4096 : 64L * 1024 * 1024,
                StreamingStoreDtype = StreamingStoreDtype.Bf16,
            });
            WeightRegistry.SetStreamingExecutionTraining(false);
            try
            {
                // "no-staging": the store is not page-locked and no staging chunk can be allocated either.
                if (variant is "refused" or "no-staging") cuda.RefuseWeightHostRegistrationForTest();
                if (variant == "no-staging") cuda.FailWeightStreamChunksForTest = true;
                var w = new Tensor<float>[layers];
                var b = new Tensor<float>[layers];
                for (int l = 0; l < layers; l++)
                {
                    w[l] = Stream(Filled(new[] { k, n }, 2 + l, v => v));
                    b[l] = Stream(Filled(new[] { n }, 7 + l, v => v));
                }
                // A 1-byte budget keeps no device copy: every use streams.
                gpu.Bf16WeightDeviceBudgetBytes = 1;
                long direct0 = cuda.WeightHostDirectBytes, reads0 = WeightRegistry.GetStreamingReport().DiskReadCount;
                var outputs = new float[passes * layers][];
                for (int pass = 0; pass < passes; pass++)
                    for (int l = 0; l < layers; l++)
                        outputs[pass * layers + l] = gpu.FusedLinear(x, w[l], b[l], FusedActivationType.None).ToArray();
                long direct = cuda.WeightHostDirectBytes - direct0, reads = WeightRegistry.GetStreamingReport().DiskReadCount - reads0;
                // Each arm took the path it names.
                if (variant == "direct") Assert.True(direct > 0, "no weight was copied from page-locked store bytes");
                if (variant is "refused" or "no-staging") Assert.Equal(0L, direct);
                if (variant == "paged") Assert.True(reads > 0, "the pool paged nothing back in");
                return outputs;
            }
            finally { gpu.Dispose(); Cleanup(dir); }
        }

        var reference = Run("direct");
        var actual = Run(path);
        for (int o = 0; o < reference.Length; o++)
            for (int i = 0; i < reference[o].Length; i++)
                Assert.True(TestHelpers.MathCompat.SingleToInt32Bits(reference[o][i]) == TestHelpers.MathCompat.SingleToInt32Bits(actual[o][i]),
                    $"{path}: pass {o / layers} layer {o % layers} [{i}] {actual[o][i]:R} vs {reference[o][i]:R}");
    }

    /// <summary>
    /// A streamed bf16 weight whose store bytes are resident is copied to the device straight from those bytes, page-locked
    /// once, with no staging copy: the host used to copy every streamed weight into small page-locked chunks first, and
    /// that copy (not the transfer or the kernels) took most of a forward over a mixture-of-experts teacher whose banks
    /// stream on every batch. Outputs stay exact, and when the pool drops the bytes the device stops reading them and
    /// they are unlocked.
    /// </summary>
    [SkippableFact]
    public void Gpu_streamed_bf16_weights_copy_straight_from_page_locked_store_bytes()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        if (BackendOf(gpu) is not AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend cuda)
        { gpu.Dispose(); Skip.If(true, "Page-locked store reads are a CUDA backend path"); return; }
        var cpu = new CpuEngine();
        var x = Filled(new[] { M, K }, 1, v => v);
        var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-bf16-inf-{Guid.NewGuid():N}");
        // A pool large enough that every store entry stays resident.
        WeightRegistry.Configure(new GpuOffloadOptions
        {
            StreamingBackingStorePath = dir,
            StreamingPoolMaxResidentBytes = 64L * 1024 * 1024,
            StreamingStoreDtype = StreamingStoreDtype.Bf16,
        });
        WeightRegistry.SetStreamingExecutionTraining(false);
        try
        {
            const int layers = 3, passes = 3;
            var w = new Tensor<float>[layers];
            var b = new Tensor<float>[layers];
            var expected = new Tensor<float>[layers];
            for (int l = 0; l < layers; l++)
            {
                expected[l] = cpu.FusedLinear(x, Filled(new[] { K, N }, 2 + l, v => v), Filled(new[] { N }, 7 + l, v => v), FusedActivationType.None);
                w[l] = Stream(Filled(new[] { K, N }, 2 + l, v => v));
                b[l] = Stream(Filled(new[] { N }, 7 + l, v => v));
            }
            long pair = 4L * ((2 * K * N + 3) / 4) + 4L * ((2 * N + 3) / 4);
            gpu.Bf16WeightDeviceBudgetBytes = 2 * pair;
            gpu.Bf16WeightResidencyPolicy = Bf16WeightResidency.KeepAdmitted;
            long direct0 = cuda.WeightHostDirectBytes, streamed0 = gpu.Bf16WeightBytesStreamed;
            for (int pass = 0; pass < passes; pass++)
                for (int l = 0; l < layers; l++)
                {
                    var y = gpu.FusedLinear(x, w[l], b[l], FusedActivationType.None);
                    for (int i = 0; i < M * N; i++)
                        Assert.True(Math.Abs(y.GetFlat(i) - expected[l].GetFlat(i)) <= 1e-5,
                            $"pass {pass} layer {l} [{i}] {y.GetFlat(i)} vs {expected[l].GetFlat(i)}");
                }
            long streamed = gpu.Bf16WeightBytesStreamed - streamed0;
            Assert.True(streamed > 0, "the budget should leave a layer to stream");
            // Every streamed byte (and the kept copies' first uploads) went straight from the page-locked store bytes.
            Assert.True(cuda.WeightHostDirectBytes - direct0 >= streamed,
                $"{cuda.WeightHostDirectBytes - direct0} bytes copied from page-locked store bytes, {streamed} streamed");
            var pool = WeightRegistry.CurrentStreamingPool;
            Assert.NotNull(pool);
            Assert.True(pool?.IsResidentPinned(w[2].StreamingPoolHandle) == true, "the streamed weight's store bytes are not pinned");
            long registered = cuda.RegisteredWeightHostBytes;
            Assert.True(registered >= 2L * K * N, $"{registered} host bytes page-locked");

            // The pool drops the streamed weight's bytes: the device stops reading them and they are unlocked first.
            pool?.Unregister(w[2].StreamingPoolHandle);
            Assert.False(pool?.IsResidentPinned(w[2].StreamingPoolHandle) == true);
            Assert.True(cuda.RegisteredWeightHostBytes <= registered - 2L * K * N,
                $"{cuda.RegisteredWeightHostBytes} host bytes still page-locked after the weight's bytes went (was {registered})");
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

#if NET5_0_OR_GREATER
    /// <summary>
    /// Evicting and re-uploading bf16 copies under a device budget makes no host copy of the weight. Each upload used to
    /// allocate two arrays of the weight's size (the store snapshot and a packed float[] of it); a model whose bf16
    /// weights exceed the budget re-uploads on every pass, and its host memory grew about two bytes per byte uploaded
    /// faster than the collector reclaimed it (a 7 GiB budget during one evaluation forward: 14 GB of host growth).
    /// </summary>
    /// <remarks>Both with the weights resident in the pool and paged out of it: a paged-out weight was read back into a
    /// fresh resident array on every upload (two for a compressed store), evicting another whose array became garbage.
    /// </remarks>
    [SkippableTheory]
    [InlineData(64L * 1024 * 1024, false)]
    [InlineData(64L * 1024, false)]
    [InlineData(64L * 1024, true)]
    public void Gpu_bf16_evict_and_reupload_cycles_make_no_host_copy_of_the_weight(long poolResidentBytes, bool compressed)
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        if (BackendOf(gpu) is not IBf16WidenBackend { CanWidenBf16: true }) { gpu.Dispose(); Skip.If(true, "The backend keeps no bf16 weight copies"); return; }
        EvictAndReuploadMakeNoHostCopy(gpu, poolResidentBytes, compressed);
    }

#if NET7_0_OR_GREATER
    /// <summary>
    /// <see cref="Gpu_bf16_evict_and_reupload_cycles_make_no_host_copy_of_the_weight"/> on the WebGPU backend, executing
    /// on Dawn (AIDOTNET_WEBGPU_NODE_DIR), which the default engine never selects. WebGPU uploads crossed to JavaScript
    /// as base64 text: each one made a byte array and a string of the data on top of a copy of the span.
    /// </summary>
    [SkippableTheory]
    [InlineData(64L * 1024 * 1024, false)]
    [InlineData(64L * 1024, false)]
    [InlineData(64L * 1024, true)]
    public void WebGpu_bf16_evict_and_reupload_cycles_make_no_host_copy_of_the_weight(long poolResidentBytes, bool compressed)
    {
        var backend = AiDotNet.Tensors.Tests.Engines.DirectGpu.DawnHostedWebGpu.BackendOrSkip();
        var gpu = new DirectGpuTensorEngine(new DirectGpuEngine(backend, borrowsBackend: true));
        Assert.True(gpu.IsGpuAvailable);
        EvictAndReuploadMakeNoHostCopy(gpu, poolResidentBytes, compressed);
    }
#endif

    private static void EvictAndReuploadMakeNoHostCopy(DirectGpuTensorEngine gpu, long poolResidentBytes, bool compressed)
    {
        const int k = 512, n = 1024;   // 1 MiB of bf16 per weight
        var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-bf16-churn-{Guid.NewGuid():N}");
        WeightRegistry.Configure(new GpuOffloadOptions
        {
            StreamingBackingStorePath = dir,
            // 64 MiB keeps both weights resident in the pool; 64 KiB pages them out, so every re-upload reads the disk.
            StreamingPoolMaxResidentBytes = poolResidentBytes,
            EnableCompression = compressed,
            StreamingStoreDtype = StreamingStoreDtype.Bf16,
        });
        WeightRegistry.SetStreamingExecutionTraining(false);
        try
        {
            var x = Filled(new[] { 1, k }, 1, v => v);
            var w = new[] { Stream(Filled(new[] { k, n }, 2, v => v)), Stream(Filled(new[] { k, n }, 3, v => v)) };
            var b = new[] { Stream(Filled(new[] { n }, 4, v => v)), Stream(Filled(new[] { n }, 5, v => v)) };
            long pair = 4L * ((2L * k * n + 3) / 4) + 4L * ((2L * n + 3) / 4);
            gpu.Bf16WeightDeviceBudgetBytes = pair;   // one layer: alternating layers evict and re-upload every time
            for (int l = 0; l < 2; l++) _ = gpu.FusedLinear(x, w[l], b[l], FusedActivationType.None).GetFlat(0);   // warm-up

            const int cycles = 20;
            long uploaded0 = gpu.Bf16WeightBytesUploaded, evictions0 = gpu.Bf16WeightEvictions;
            long allocated0 = GC.GetAllocatedBytesForCurrentThread();
            for (int c = 0; c < cycles; c++) _ = gpu.FusedLinear(x, w[c % 2], b[c % 2], FusedActivationType.None);
            long allocated = GC.GetAllocatedBytesForCurrentThread() - allocated0;
            long uploaded = gpu.Bf16WeightBytesUploaded - uploaded0;

            Assert.True(gpu.Bf16WeightEvictions - evictions0 >= 2 * (cycles - 1), "the budget did not force re-uploads");
            Assert.True(uploaded >= (long)cycles * 2 * k * n, $"uploaded {uploaded} bytes");
            if (poolResidentBytes < 2L * k * n)
                Assert.True(WeightRegistry.StreamingPool.GetReport().DiskReadBytes > 0, "the weights never paged out");
            // A few small host results and bookkeeping per call; one weight-sized array per upload would be 1 MiB each.
            Assert.True(allocated < uploaded / 8,
                $"{allocated} host bytes allocated for {uploaded} bf16 bytes uploaded over {cycles} re-uploads");
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }
#endif

    /// <summary>
    /// Device memory over many evict and re-upload cycles stays within the bf16 budget plus one layer's working set (its
    /// fp32 widened weight and output): the widened temporaries and evicted copies are reused or freed, not accumulated.
    /// </summary>
    [SkippableFact]
    public void Gpu_bf16_evict_and_reupload_cycles_keep_device_memory_within_the_budget_plus_one_layer()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        if (BackendOf(gpu) is not IBf16WidenBackend { CanWidenBf16: true } || BackendOf(gpu) is not IDeviceMemoryPressure memory
            || !HasDeviceMemory(gpu, memory))
        { gpu.Dispose(); Skip.If(true, "The backend keeps no bf16 weight copies or reports no device memory"); return; }
        const int k = 2048, n = 4096, layers = 4;   // 16 MiB of bf16, 32 MiB widened, per weight
        var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-bf16-dev-{Guid.NewGuid():N}");
        WeightRegistry.Configure(new GpuOffloadOptions
        {
            StreamingBackingStorePath = dir,
            StreamingPoolMaxResidentBytes = 256L * 1024 * 1024,
            StreamingStoreDtype = StreamingStoreDtype.Bf16,
        });
        WeightRegistry.SetStreamingExecutionTraining(false);
        try
        {
            var x = Filled(new[] { 8, k }, 1, v => v);
            var w = new Tensor<float>[layers];
            var b = new Tensor<float>[layers];
            for (int l = 0; l < layers; l++) { w[l] = Stream(Filled(new[] { k, n }, 2 + l, v => v)); b[l] = Stream(Filled(new[] { n }, 9 + l, v => v)); }
            long pair = 4L * ((2L * k * n + 3) / 4) + 4L * ((2L * n + 3) / 4);
            gpu.Bf16WeightDeviceBudgetBytes = 2 * pair;
            for (int l = 0; l < layers; l++) _ = gpu.FusedLinear(x, w[l], b[l], FusedActivationType.None).GetFlat(0);
            ulong free0; using (gpu.EnterGpuOp()) memory.TryGetDeviceMemory(out free0, out _);
            long peakGrowth = 0;
            for (int c = 0; c < 6 * layers; c++)
            {
                _ = gpu.FusedLinear(x, w[c % layers], b[c % layers], FusedActivationType.None).GetFlat(0);
                ulong free; using (gpu.EnterGpuOp()) memory.TryGetDeviceMemory(out free, out _);
                peakGrowth = Math.Max(peakGrowth, (long)free0 - (long)free);
            }
            long layerWorkingSet = 4L * k * n + 4L * n + 4L * 8 * n;
            Assert.True(peakGrowth <= gpu.Bf16WeightDeviceBudgetBytes + layerWorkingSet,
                $"device use grew {peakGrowth / 1048576.0:F1} MiB over the warm state; budget {gpu.Bf16WeightDeviceBudgetBytes / 1048576.0:F1} MiB, one layer {layerWorkingSet / 1048576.0:F1} MiB");
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    /// <summary>
    /// A layer-by-layer GPU forward over bf16-stored weights (each weight made ready before its op, as a layer's
    /// forward does) holds no fp32 host copy of them: the ops read the bf16 device copies. A Materialize before each op
    /// restored an fp32 host copy that stayed referenced up to the owner budget (half the pool's), so a mixture of
    /// experts grew the host by two bytes per bf16 byte its forward reached. A host read still sees the values.
    /// </summary>
    [SkippableFact]
    public void Gpu_forward_over_bf16_weights_holds_no_fp32_host_copy_of_them()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        if (BackendOf(gpu) is not IBf16WidenBackend { CanWidenBf16: true }) { gpu.Dispose(); Skip.If(true, "The backend keeps no bf16 weight copies"); return; }
        const int k = 512, n = 1024, experts = 16;   // 2 MiB of fp32 per expert weight
        var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-bf16-experts-{Guid.NewGuid():N}");
        WeightRegistry.Configure(new GpuOffloadOptions
        {
            StreamingBackingStorePath = dir,
            StreamingPoolMaxResidentBytes = 256L * 1024 * 1024,   // all resident; the owner budget is 128 MiB
            StreamingStoreDtype = StreamingStoreDtype.Bf16,
        });
        WeightRegistry.SetStreamingExecutionTraining(false);
        try
        {
            var x = Filled(new[] { 4, k }, 1, v => v);
            var w = new Tensor<float>[experts];
            var b = new Tensor<float>[experts];
            for (int e = 0; e < experts; e++)
            {
                w[e] = Stream(Filled(new[] { k, n }, 10 + e, v => v));
                b[e] = Stream(Filled(new[] { n }, 100 + e, v => v));
            }
            var cpu = new CpuEngine();
            var expected = new float[experts][];
            for (int e = 0; e < experts; e++)
                expected[e] = cpu.FusedLinear(x, w[e], b[e], FusedActivationType.None).ToArray();
            for (int e = 0; e < experts; e++) { WeightRegistry.ReleaseToPool(w[e]); WeightRegistry.ReleaseToPool(b[e]); }

            long before = GC.GetTotalMemory(forceFullCollection: true);
            var outputs = new Tensor<float>[experts];
            using (AiDotNetEngine.UseInCurrentContext(gpu))
                for (int e = 0; e < experts; e++)
                {
                    // A layer makes its weights ready before its op takes a lease: the query must need none.
                    gpu.StrictGpuLeases = true;
                    try
                    {
                        WeightRegistry.MaterializeForForward(w[e], gpu);
                        WeightRegistry.MaterializeForForward(b[e], gpu);
                    }
                    finally { gpu.StrictGpuLeases = false; }
                    outputs[e] = gpu.FusedLinear(x, w[e], b[e], FusedActivationType.None);
                    _ = outputs[e].GetFlat(0);
                }
            long held = GC.GetTotalMemory(forceFullCollection: true) - before;
            GC.KeepAlive(outputs);

            long oneWeight = 4L * k * n;
            Assert.True(held < oneWeight,
                $"{held} host bytes held after a forward over {experts} bf16 weights of {oneWeight} fp32 bytes each");
            // A view of a weight the forward left on the device pages it back in (a view shares the storage, and the
            // constructor used to find it empty): here the transposed weight's product on the GPU.
            WeightRegistry.MaterializeForForward(w[5], gpu);
            Assert.True(w[5].DataVector.Length != w[5].Length, "the forward restored a host copy of the weight");
            var viaView = gpu.TensorMatMul(x, w[5].Transpose(new[] { 1, 0 }).Transpose(new[] { 1, 0 })).ToArray();
            var direct = cpu.TensorMatMul(x, w[5]).ToArray();
            for (int i = 0; i < direct.Length; i++)
                Assert.True(Math.Abs(viaView[i] - direct[i]) <= 2e-2f * (1f + Math.Abs(direct[i])), $"view [{i}]: {viaView[i]} vs {direct[i]}");
            // The engine defaults to the current one.
            using (AiDotNetEngine.UseInCurrentContext(gpu)) WeightRegistry.MaterializeForForward(w[6]);
            Assert.True(w[6].DataVector.Length != w[6].Length, "the forward restored a host copy of the weight");
            var reshaped = w[6].Reshape(k * n).Reshape(k, n);   // built while the weight is dropped
            Assert.Equal(cpu.TensorMatMul(x, w[6]).ToArray(), cpu.TensorMatMul(x, reshaped).ToArray());
            // So does an in-place strided view of its storage.
            WeightRegistry.MaterializeForForward(w[7], gpu);
            Assert.True(w[7].DataVector.Length != w[7].Length, "the forward restored a host copy of the weight");
            var strided = new Tensor<float>(new[] { 1 });
            cpu.TensorSetInPlace(strided, w[7], 0, new[] { k, n }, new[] { n, 1 });
            Assert.Equal(cpu.TensorMatMul(x, w[7]).ToArray(), cpu.TensorMatMul(x, strided).ToArray());
            // A host read of a weight the forward left on the device pages it back in.
            Assert.Equal(new CpuEngine().FusedLinear(x, w[3], b[3], FusedActivationType.None).ToArray(), expected[3]);
            for (int e = 0; e < experts; e++)
            {
                var got = outputs[e].ToArray();
                for (int i = 0; i < got.Length; i++)
                    Assert.True(Math.Abs(got[i] - expected[e][i]) <= 2e-2f * (1f + Math.Abs(expected[e][i])),
                        $"expert {e} [{i}]: {got[i]} vs {expected[e][i]}");
            }
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    /// <summary>
    /// A view of a streaming weight that is already resident runs no owner-budget shed pass: it paged nothing in. A pass
    /// per view (a bias reshaped every forward) retried, under the registry lock, the write-back of a cold owner a live
    /// view pinned. A view that pages the weight in still runs one.
    /// </summary>
    [Fact]
    public void A_view_of_a_resident_streaming_weight_runs_no_shed_pass()
    {
        var dir = Configure();
        try
        {
            var w = Stream(Filled(new[] { K, N }, 2, v => v));
            WeightRegistry.Materialize(w);
            Assert.True(w.DataVector.Length == w.Length);
            long before = WeightRegistry.OwnerShedPassesOnThisThread;
            for (int i = 0; i < 20; i++) _ = w.Reshape(K * N);
            Assert.Equal(before, WeightRegistry.OwnerShedPassesOnThisThread);
            // The views above share w's storage, so w cannot be dropped now; a weight registration dropped pages in.
            var cold = Stream(Filled(new[] { K, N }, 2, v => v));
            Assert.True(cold.DataVector.Length != cold.Length);
            long beforePageIn = WeightRegistry.OwnerShedPassesOnThisThread;
            var paged = cold.Reshape(K * N);
            // Two passes: the page-in's own (Materialize), and the view's when it ends its use.
            Assert.True(WeightRegistry.OwnerShedPassesOnThisThread >= beforePageIn + 2, "a view that paged the weight in ran no shed pass");
            Assert.Equal(Filled(new[] { K, N }, 2, v => v).ToArray(), paged.ToArray());
        }
        finally { Cleanup(dir); }
    }

    /// <summary>
    /// TensorSum holds a streaming weight in use from its page-in through the read, and like a view runs the
    /// owner-budget shed pass only when it paged the weight in: a sum of a resident weight runs none.
    /// </summary>
    [Fact]
    public void A_sum_of_a_streaming_weight_sheds_only_after_paging_it_in()
    {
        var dir = Configure();
        try
        {
            var cpu = new CpuEngine();
            var values = Filled(new[] { K, N }, 2, v => v);
            float expected = cpu.TensorSum(values);
            var w = Stream(Filled(new[] { K, N }, 2, v => v));
            WeightRegistry.Materialize(w);
            Assert.True(w.DataVector.Length == w.Length);
            long before = WeightRegistry.OwnerShedPassesOnThisThread;
            for (int i = 0; i < 20; i++) Assert.Equal(expected, cpu.TensorSum(w));
            Assert.Equal(before, WeightRegistry.OwnerShedPassesOnThisThread);

            var cold = Stream(Filled(new[] { K, N }, 2, v => v));
            Assert.True(cold.DataVector.Length != cold.Length);
            long beforePageIn = WeightRegistry.OwnerShedPassesOnThisThread;
            Assert.Equal(expected, cpu.TensorSum(cold));
            // Two passes: the page-in's own (Materialize), and the sum's when it ends its use.
            Assert.True(WeightRegistry.OwnerShedPassesOnThisThread >= beforePageIn + 2, "a sum that paged the weight in ran no shed pass");
        }
        finally { Cleanup(dir); }
    }

    /// <summary>
    /// Views of a streaming weight that another thread keeps releasing to the pool. Each view either pages the weight
    /// in and holds its storage before a drop can empty it, or the drop lands first and the view pages in again. A
    /// release that had already claimed the owner used to drop the storage between a view's residency check and its
    /// storage reference, so the view wrapped the emptied storage (or failed to take a reference to it).
    /// </summary>
    [Fact]
    public void Views_of_a_streaming_weight_released_concurrently_always_see_its_values()
    {
        var dir = Configure();
        try
        {
            var w = Stream(Filled(new[] { K, N }, 4, v => v));
            var expected = Filled(new[] { K, N }, 4, v => v).ToArray();
            using var stop = new System.Threading.CancellationTokenSource();
            var releaser = System.Threading.Tasks.Task.Run(() =>
            {
                while (!stop.IsCancellationRequested) WeightRegistry.ReleaseToPool(w);
            });
            try
            {
                for (int i = 0; i < 2000; i++)
                {
                    using var view = w.Reshape(K * N);
                    Assert.Equal(expected, view.ToArray());
                }
            }
            finally
            {
                stop.Cancel();
                releaser.GetAwaiter().GetResult();
            }
        }
        finally { Cleanup(dir); }
    }

    /// <summary>
    /// An in-place strided view of a no-upcast int8 weight's storage dequantizes it first, as a host read does; it built
    /// a view over the empty fp32 storage. Re-striding a registered streaming weight itself is refused: it made the weight
    /// a view, which the pool never writes back or sheds.
    /// </summary>
    [Fact]
    public void In_place_strided_views_of_streaming_weights_page_in_or_are_refused()
    {
        const int r = 16, c = 32;   // the int8 store's per-output layout, as StreamingInt8NoUpcastTests uses
        var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-int8-inplace-{Guid.NewGuid():N}");
        WeightRegistry.Configure(new GpuOffloadOptions
        {
            StreamingBackingStorePath = dir,
            StreamingPoolMaxResidentBytes = 1024L * 1024,
            StreamingStoreDtype = StreamingStoreDtype.Int8,
        });
        WeightRegistry.SetStreamingExecutionTraining(false);
        try
        {
            var w = Filled(new[] { r, c }, 2, v => v);
            w.Lifetime = WeightLifetime.Streaming;
            WeightRegistry.RegisterWeight(w);
            WeightRegistry.Materialize(w);
            Assert.NotNull(w.StreamingInt8);
            Assert.Equal(0, w.DataVector.Length);
            var cpu = new CpuEngine();
            var strided = new Tensor<float>(new[] { 1 });
            cpu.TensorSetInPlace(strided, w, 0, new[] { r, c }, new[] { c, 1 });
            Assert.Equal(w.ToArray(), strided.ToArray());
            Assert.Throws<InvalidOperationException>(() => cpu.TensorAsStridedInPlace(w, new[] { c, r }, new[] { 1, c }));
            // Nor can the offset TensorSetInPlace make the registered weight a strided view, even of itself.
            Assert.Throws<InvalidOperationException>(() => cpu.TensorSetInPlace(w, w, 0, new[] { c, r }, new[] { 1, c }));
            Assert.Equal(new[] { r, c }, w.Shape.ToArray());
        }
        finally { Cleanup(dir); }
    }

    /// <summary>
    /// A host copy that is resident when a forward reaches its weight on the GPU stays the owner budget's most recent
    /// use, as it is after Materialize: the next copy made resident sheds an older owner, not the one the forward is
    /// using. The forward used to leave it at the budget's oldest place.
    /// </summary>
    [SkippableFact]
    public void Gpu_forward_over_a_resident_bf16_weight_keeps_it_most_recent_in_the_owner_budget()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        if (BackendOf(gpu) is not IBf16WidenBackend { CanWidenBf16: true }) { gpu.Dispose(); Skip.If(true, "The backend keeps no bf16 weight copies"); return; }
        const int k = 64, n = 64;   // 16 KiB of fp32 per weight
        long oneWeight = 4L * k * n;
        var dir = Path.Combine(Path.GetTempPath(), $"aidotnet-bf16-owners-{Guid.NewGuid():N}");
        WeightRegistry.Configure(new GpuOffloadOptions
        {
            StreamingBackingStorePath = dir,
            StreamingPoolMaxResidentBytes = 4 * oneWeight,   // the owner budget (half) holds two fp32 copies
            StreamingStoreDtype = StreamingStoreDtype.Bf16,
        });
        WeightRegistry.SetStreamingExecutionTraining(false);
        try
        {
            var a = Stream(Filled(new[] { k, n }, 1, v => v));
            var b = Stream(Filled(new[] { k, n }, 2, v => v));
            var c = Stream(Filled(new[] { k, n }, 3, v => v));
            WeightRegistry.ReleaseToPool(a); WeightRegistry.ReleaseToPool(b); WeightRegistry.ReleaseToPool(c);
            WeightRegistry.Materialize(a);
            WeightRegistry.Materialize(b);
            WeightRegistry.MaterializeForForward(a, gpu);   // a is in use again: the most recent
            WeightRegistry.Materialize(c);                  // over budget: the oldest, b, is shed
            Assert.True(a.DataVector.Length == a.Length, "the owner the forward used was shed");
            Assert.True(b.DataVector.Length != b.Length, "the oldest owner was kept");
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    /// <summary>
    /// A bf16 copy whose weight has been collected is released by the next upload, on an unbounded engine too. The copies
    /// are held strongly (the eviction list), so without that release a dropped model's copies stayed on the device until
    /// the engine was disposed.
    /// </summary>
    [SkippableFact]
    public void Gpu_bf16_copy_of_a_collected_weight_is_released_by_the_next_upload()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        if (BackendOf(gpu) is not IBf16WidenBackend { CanWidenBf16: true }) { gpu.Dispose(); Skip.If(true, "The backend keeps no bf16 weight copies"); return; }
        var x = Filled(new[] { M, K }, 1, v => v);
        var dir = Configure();
        try
        {
            long pair = 4L * ((2 * K * N + 3) / 4) + 4L * ((2 * N + 3) / 4);   // one layer's device copies
            long before = gpu.Bf16WeightDeviceBytes;
            RunDroppedLayer(gpu, x);
            Assert.Equal(before + pair, gpu.Bf16WeightDeviceBytes);
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();

            var w = Stream(Filled(new[] { K, N }, 5, v => v));
            var b = Stream(Filled(new[] { N }, 6, v => v));
            gpu.FusedLinear(x, w, b, FusedActivationType.None);
            Assert.Equal(before + pair, gpu.Bf16WeightDeviceBytes);   // the dropped layer's copies were released
            Assert.Equal(0, gpu.Bf16WeightEvictions);                  // released as dead, not evicted: no budget
            GC.KeepAlive(w);
            GC.KeepAlive(b);
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    // A layer whose weights are unreachable once this returns.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void RunDroppedLayer(DirectGpuTensorEngine gpu, Tensor<float> x)
    {
        var w = Stream(Filled(new[] { K, N }, 2, v => v));
        var b = Stream(Filled(new[] { N }, 3, v => v));
        gpu.FusedLinear(x, w, b, FusedActivationType.None);
    }

    /// <summary>
    /// A bf16 streaming weight trained after its device copy was made: switching to training promotes the store to a
    /// writable encoding, and each of several steps writes new values into the weight (as an optimizer step does) and
    /// runs the op on the GPU and the CPU. The GPU must read the written values, bit for bit with the CPU, and the bf16
    /// device copies made before the promotion must be released, not held until the weights are collected.
    /// </summary>
    [SkippableFact]
    public void Gpu_bf16_weight_written_after_its_device_copy_is_read_with_the_written_values()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        var cpu = new CpuEngine();
        var x = Filled(new[] { M, K }, 1, v => v);
        var dir = Configure();
        try
        {
            var w = Stream(Filled(new[] { K, N }, 2, v => v));
            var b = Stream(Filled(new[] { N }, 3, v => v));
            gpu.FusedLinear(x, w, b, FusedActivationType.None);   // makes the device copy from the stored bytes
            WeightRegistry.SetStreamingExecutionTraining(true);
            for (int step = 1; step <= 3; step++)
            {
                WeightRegistry.Materialize(w);
                for (int i = 0; i < w.Length; i++) w.SetFlat(i, Value(i, 2 + 5 * step));   // exact in bf16
                var expected = cpu.FusedLinear(x, w, b, FusedActivationType.None);
                var actual = gpu.FusedLinear(x, w, b, FusedActivationType.None);
                for (int i = 0; i < M * N; i++)
                    Assert.True(TestHelpers.MathCompat.SingleToInt32Bits(expected.GetFlat(i)) == TestHelpers.MathCompat.SingleToInt32Bits(actual.GetFlat(i)),
                        $"step {step} [{i}]: GPU {actual.GetFlat(i)} vs CPU {expected.GetFlat(i)}");
            }
            // The copies made from the bf16 store are dead once it is promoted, and their device memory is released.
            Assert.Equal(0L, gpu.Bf16WeightDeviceBytes);
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    /// <summary>
    /// A streamed bf16 load whose layers ran a GPU forward before their weights were streamed (a lazy layer's
    /// materializing forward, as an MoE builder runs for every expert): each forward cached the weight's fp32 device
    /// copy under its host array, and streaming the weight dropped the array but not the copy, so device memory grew by
    /// every layer's full-precision weights, outside the bf16 budget. The peak must stay within the budget plus one
    /// layer's working set.
    /// </summary>
    [SkippableFact]
    public void A_streamed_load_after_gpu_forwards_stays_within_the_budget_plus_one_layer()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable || BackendOf(gpu) is not { } backend) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        long Allocated() { using (gpu.EnterGpuOp()) return GpuMemoryStats.Snapshot(backend).AllocatedBytes; }
        const int Layers = 12, In = 256, Out = 512;
        long layerBytes = 4L * In * Out;
        var dir = Configure();
        try
        {
            gpu.Bf16WeightDeviceBudgetBytes = 2 * 2L * In * Out;   // two layers' bf16 copies
            var x = Filled(new[] { 1, In }, 1, v => v);
            var warm = Filled(new[] { In, Out }, 2, v => v);
            gpu.FusedLinear(x, warm, null, FusedActivationType.None);   // the engine's own scratch, before the baseline
            long baseline = Allocated();
            int cachedBefore = gpu.CachedTensorCount;
            long peak = 0;
            var kept = new Tensor<float>[Layers];
            for (int l = 0; l < Layers; l++)
            {
                var w = Filled(new[] { In, Out }, 10 + l, v => v);
                gpu.FusedLinear(x, w, null, FusedActivationType.None);   // the materializing forward
                kept[l] = Stream(w);
                gpu.FusedLinear(x, w, null, FusedActivationType.None);   // inference on the streamed weight
                peak = Math.Max(peak, Allocated() - baseline);
            }
            Assert.Equal(cachedBefore, gpu.CachedTensorCount);
            Assert.True(peak <= gpu.Bf16WeightDeviceBudgetBytes + 2 * layerBytes,
                $"device memory grew by {peak} bytes over {Layers} layers; budget {gpu.Bf16WeightDeviceBudgetBytes} + one layer's {layerBytes} (x2 for its output and scratch)");
            GC.KeepAlive(kept);
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    /// <summary>
    /// Dropping a streamed weight releases a device copy cached under its array only when nothing else can still read
    /// the array. Another tensor over the same data keeps it: freeing its device copy then would be a use-after-free.
    /// </summary>
    [SkippableFact]
    public void A_streaming_drop_keeps_the_device_copy_of_an_array_another_tensor_still_reads()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        const int In = 64, Out = 32;
        var dir = Configure();
        try
        {
            var x = Filled(new[] { 1, In }, 1, v => v);
            var shared = Filled(new[] { In, Out }, 3, v => v);
            var peer = new Tensor<float>(new[] { In, Out }, shared.DataVector);   // a second storage over the same data
            Skip.IfNot(ReferenceEquals(peer.DataVector, shared.DataVector), "The constructor copied the vector.");
            var expected = gpu.FusedLinear(x, peer, null, FusedActivationType.None).ToArray();
            int cached = gpu.CachedTensorCount;
            Stream(shared);
            Assert.Equal(cached, gpu.CachedTensorCount);
            Assert.Equal(expected, gpu.FusedLinear(x, peer, null, FusedActivationType.None).ToArray());
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    /// <summary>
    /// A recycled array's device copy is released from whatever thread recycled it, with no GPU op lease held there.
    /// The release used to borrow the backend through the leased path, which throws under strict leases after the
    /// cache entry was already removed, so the buffer was never freed and the exception escaped into the recycler.
    /// </summary>
    [SkippableFact]
    public void Recycling_an_array_releases_its_device_copy_without_a_lease()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        try
        {
            var x = Filled(new[] { 1, 64 }, 1, v => v);
            var w = Filled(new[] { 64, 32 }, 2, v => v);
            gpu.FusedLinear(x, w, null, FusedActivationType.None);
            int cached = gpu.CachedTensorCount;
            var array = w.GetBackingArrayForCacheLookupUnsafe();
            Assert.NotNull(array);
            gpu.StrictGpuLeases = true;
            AiDotNet.Tensors.Helpers.PooledArrayRecycling.Notify(array!);
            Assert.Equal(cached - 1, gpu.CachedTensorCount);
        }
        finally { gpu.StrictGpuLeases = false; gpu.Dispose(); }
    }

    /// <summary>
    /// An op over several bf16 weights (the MoE forward reading w1, w3 and w2 as bf16) keeps every kept copy it has
    /// resolved until it is queued. Under least-recently-used eviction with a budget of one bank, resolving w3 used to
    /// evict w1's copy while the lease already held w1's buffer (the lock is reentrant, so it did not stop that), and the
    /// forward then read released device memory. Now a lease pins its kept copies; a weight the pinned copies leave no
    /// room for is streamed for the call instead, and the budget still holds.
    /// </summary>
    [SkippableFact]
    public void Gpu_bf16_lease_keeps_the_copies_it_reads_until_the_op_is_queued()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        var backend = BackendOf(gpu);
        if (backend is not IMoeKernelBackend { MoeKernelsReady: true, MoeBf16WeightGemm: true })
        { gpu.Dispose(); Skip.If(true, "The backend has no bf16-weight MoE GEMMs"); return; }
        const int n = 70, d = 24, g = 6, k = 2, f = 20;
        var cpu = new CpuEngine();
        var x = Filled(new[] { n, d }, 11, v => v);
        var scores = Filled(new[] { n, g }, 12, v => 0.5f + 0.4f * v);
        var dir = Configure();
        try
        {
            var w1 = Stream(Filled(new[] { g, d, f }, 13, v => 0.5f * v));
            var w3 = Stream(Filled(new[] { g, d, f }, 14, v => 0.5f * v));
            var w2 = Stream(Filled(new[] { g, f, d }, 15, v => 0.5f * v));
            var expected = MixtureOfExperts.SwiGluExperts(cpu, x, scores, null, w1.Clone(), w3.Clone(), w2.Clone(), k, 1, out _);
            long bank = 4L * ((2L * g * d * f + 3) / 4);
            gpu.Bf16WeightDeviceBudgetBytes = bank;
            gpu.Bf16WeightResidencyPolicy = Bf16WeightResidency.LeastRecentlyUsed;

            // Direct backend work: under an op lease (GetBackend asserts one under AIDOTNET_GPU_LEASE_STRICT=1), held
            // through the lease's disposal.
            using (gpu.EnterGpuOp())
            using (var lease = gpu.TryBf16WeightBits(backend!, w1, w3, w2))
            {
                Assert.NotNull(lease);
                Assert.Equal(3, lease.Buffers.Length);
                // w1 was admitted first and the lease reads it: still the kept copy, not released by w3 or w2.
                Assert.Same(gpu.Bf16DeviceCopyOf(w1), lease.Buffers[0]);
                Assert.NotEqual(IntPtr.Zero, lease.Buffers[0].Handle);
                Assert.NotSame(lease.Buffers[0], lease.Buffers[1]);
                Assert.NotSame(lease.Buffers[0], lease.Buffers[2]);
                Assert.True(gpu.Bf16WeightDeviceBytes <= bank, $"{gpu.Bf16WeightDeviceBytes} device bytes held, budget {bank}");
            }

            for (int rep = 0; rep < 3; rep++)
            {
                var y = MixtureOfExperts.SwiGluExperts(gpu, x, scores, null, w1, w3, w2, k, 1, out _);
                double scale = 1;
                for (int i = 0; i < expected.Length; i++) scale = Math.Max(scale, Math.Abs(expected.GetFlat(i)));
                for (int i = 0; i < expected.Length; i++)
                    Assert.True(Math.Abs(y.GetFlat(i) - expected.GetFlat(i)) <= 3e-3 * scale,
                        $"rep {rep} [{i}] {y.GetFlat(i)} vs {expected.GetFlat(i)}");
                Assert.True(gpu.Bf16WeightDeviceBytes <= bank, $"rep {rep}: {gpu.Bf16WeightDeviceBytes} device bytes held, budget {bank}");
            }
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }

    /// <summary>
    /// A budget lowered after warm-up takes effect at the next upload under KeepAdmitted too: the copies admitted under
    /// the old budget are trimmed to the new one, least recently used first. KeepAdmitted used to stream every later
    /// miss and keep the copies above the lowered budget for good, so the device memory could not be reclaimed.
    /// </summary>
    [SkippableFact]
    public void Gpu_bf16_keep_admitted_trims_to_a_lowered_budget()
    {
        var gpu = new DirectGpuTensorEngine();
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }
        if (BackendOf(gpu) is not IBf16WidenBackend { CanWidenBf16: true }) { gpu.Dispose(); Skip.If(true, "The backend keeps no bf16 weight copies"); return; }
        var cpu = new CpuEngine();
        var x = Filled(new[] { M, K }, 1, v => v);
        var dir = Configure();
        try
        {
            const int layers = 3;
            var w = new Tensor<float>[layers];
            var b = new Tensor<float>[layers];
            var expected = new Tensor<float>[layers];
            for (int l = 0; l < layers; l++)
            {
                expected[l] = cpu.FusedLinear(x, Filled(new[] { K, N }, 2 + l, v => v), Filled(new[] { N }, 7 + l, v => v), FusedActivationType.None);
                w[l] = Stream(Filled(new[] { K, N }, 2 + l, v => v));
                b[l] = Stream(Filled(new[] { N }, 7 + l, v => v));
            }
            long pair = 4L * ((2 * K * N + 3) / 4) + 4L * ((2 * N + 3) / 4);   // one layer's device copies
            gpu.Bf16WeightDeviceBudgetBytes = 2 * pair;
            gpu.Bf16WeightResidencyPolicy = Bf16WeightResidency.KeepAdmitted;
            void RunLayer(int l, string when)
            {
                var y = gpu.FusedLinear(x, w[l], b[l], FusedActivationType.None);
                for (int i = 0; i < M * N; i++)
                    Assert.True(Math.Abs(y.GetFlat(i) - expected[l].GetFlat(i)) <= 1e-5,
                        $"{when}, layer {l} [{i}] {y.GetFlat(i)} vs {expected[l].GetFlat(i)}");
            }
            for (int l = 0; l < layers; l++) RunLayer(l, "warm-up");
            Assert.Equal(2 * pair, gpu.Bf16WeightDeviceBytes);   // layers 0 and 1 kept, layer 2 streamed

            gpu.Bf16WeightDeviceBudgetBytes = pair;
            long evictions0 = gpu.Bf16WeightEvictions;
            RunLayer(2, "after lowering the budget");
            Assert.True(gpu.Bf16WeightDeviceBytes <= pair,
                $"{gpu.Bf16WeightDeviceBytes} device bytes held after the budget was lowered to {pair}");
            Assert.Equal(2, gpu.Bf16WeightEvictions - evictions0);   // layer 0's weight and bias, the least recent
            Assert.Null(gpu.Bf16DeviceCopyOf(w[0]));
            Assert.NotNull(gpu.Bf16DeviceCopyOf(w[1]));
            for (int l = 0; l < layers; l++) RunLayer(l, "under the lowered budget");
            Assert.True(gpu.Bf16WeightDeviceBytes <= pair, $"{gpu.Bf16WeightDeviceBytes} device bytes held, budget {pair}");
        }
        finally { gpu.Dispose(); Cleanup(dir); }
    }
}
