using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using static AiDotNet.Tensors.Tests.Engines.FusedLinearSparseDistillationTests;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// <see cref="IEngine.FusedLinearSparseTopKTailDistillationLoss{T}"/> on the GPU engine against the unfused loss on the
/// CPU, a second backward over a persistent tape, and the chunk-bounded device memory under an enclosing tape. Shares the
/// CPU tests' collection: both set the static chunk budget.
/// </summary>
[Collection("FusedLinearSparseDistillation")]
public sealed class FusedLinearSparseDistillationGpuTests
{
    private static bool RequireGpu =>
        string.Equals(Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS"), "1", StringComparison.Ordinal);

    // A backend that fails to initialize is a failure where GPU tests are required, and a skip elsewhere.
    private static DirectGpuTensorEngine? Gpu()
    {
        DirectGpuTensorEngine gpu;
        try
        {
            gpu = new DirectGpuTensorEngine();
        }
        catch (Exception e) when (!RequireGpu)
        {
            Skip.If(true, "No GPU backend: " + e.Message);
            return null;
        }

        if (RequireGpu) Assert.True(gpu.IsGpuAvailable, "The required GPU backend failed to initialize.");
        if (!gpu.IsGpuAvailable)
        {
            gpu.Dispose();
            Skip.If(true, "No GPU available.");
            return null;
        }

        return gpu;
    }

    [SkippableTheory]
    [MemberData(nameof(FusedLinearSparseDistillationTests.Cases), MemberType = typeof(FusedLinearSparseDistillationTests))]
    public void Gpu_float_matches_the_unfused_loss_and_gradients(Case c, long chunk)
    {
        using var gpu = Gpu();
        if (gpu is null) return;
        foreach (bool readout in new[] { true, false })
        {
            var x = Make(c, v => (float)v);
            var want = Reference(new CpuEngine(), x, c, readout);
            using (new ChunkScope(chunk))
                AssertClose(x, want, Fused<float>(gpu, x, c, readout), readout, rel: 1e-4);
        }
    }

    [SkippableFact]
    public void Gpu_a_second_backward_over_a_persistent_tape_reads_its_recomputed_gradients()
    {
        using var gpu = Gpu();
        if (gpu is null) return;
        var c = new Case(37, 8, 50, 5, true, true, 1.0, 0.4, 0, 21);
        var x = Make(c, v => (float)v);
        using var _ = new ChunkScope(500L);
        using var tape = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var loss = gpu.FusedLinearSparseTopKTailDistillationLoss(
            x.Hidden, x.Weight, x.Bias, x.Probs, x.Ids, x.Labels, c.Temperature, c.Alpha);
        var sources = Sources(x, readout: true);
        var first = tape.ComputeGradients(loss, sources);
        var firstValues = sources.ToDictionary(s => s, s => first[s].ToArray());
        var second = tape.ComputeGradients(loss, sources);
        foreach (var s in sources)
        {
            var a = firstValues[s];
            var b = second[s].ToArray();
            Assert.Equal(a.Length, b.Length);
            for (int i = 0; i < a.Length; i++)
                Assert.True(Math.Abs(a[i] - b[i]) <= 1e-5f + 1e-4f * Math.Abs(a[i]), $"element {i}: {a[i]} vs {b[i]}");
        }
    }

    [SkippableFact]
    public void Gpu_chunk_logits_do_not_stay_resident_under_an_enclosing_tape()
    {
        using var gpu = Gpu();
        if (gpu is null) return;
        // 8 chunks of 32 rows; the full logits would be 256 x 4096 floats (4 MB).
        var c = new Case(256, 16, 4096, 8, true, false, 1.0, 0.0, 0, 22);
        var x = Make(c, v => (float)v);
        long fullLogitsBytes = (long)c.N * c.V * sizeof(float);
        using var _ = new ChunkScope(32L * c.V);
        using var tape = new GradientTape<float>();
        long before = gpu.CurrentActivationCacheBytes;
        var loss = gpu.FusedLinearSparseTopKTailDistillationLoss(x.Hidden, x.Weight, x.Bias, x.Probs, x.Ids);
        long grown = gpu.CurrentActivationCacheBytes - before;
        // The chunks' logits are not activations of the enclosing tape (they are computed off it, and each one's device
        // buffer is its own), so they must not collect in the cache that tape holds until it ends.
        Assert.True(grown < fullLogitsBytes / 2,
            $"the activation cache grew by {grown} bytes over the forward, against {fullLogitsBytes} for the full logits");
        var grads = tape.ComputeGradients(loss, new[] { x.Hidden, x.Weight });
        Assert.All(grads[x.Hidden].ToArray(), v => Assert.False(float.IsNaN(v) || float.IsInfinity(v)));
    }
}

/// <summary>
/// The fused sparse distillation tests set a static chunk budget and create GPU backends, so they run alone: as an
/// undefined (parallel) collection they ran beside the Dawn suites, and the test host crashed on Linux lavapipe.
/// </summary>
[CollectionDefinition("FusedLinearSparseDistillation", DisableParallelization = true)]
public sealed class FusedLinearSparseDistillationCollection
{
}
