using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Helpers;

/// <summary>
/// Issue #336: validates the WeightLifetime.GpuPinned wiring for the
/// optimizer-state-on-GPU work. Tags Adam m/v, BatchNorm running stats,
/// and weights with GpuPinned so they avoid the per-train-step
/// cuMemcpyHtoD/DtoH round-trip.
/// </summary>
[Collection("DirectGpuSerial")]
public class GpuPinnedLifetimeTests
{
    /// <summary>
    /// Whether this backend hands the kernels a device view of a pinned tensor's host buffer: its offload allocator can
    /// wrap the device pointer (<see cref="AiDotNet.Tensors.Engines.DirectGpu.IGpuDevicePointerWrapper"/>), and a
    /// pinned tensor does get a GPU buffer. Backends without that (the OpenCL allocator keeps a separate host buffer and
    /// cl_mem with no map/unmap pair) skip like the no-GPU hosts.
    /// </summary>
    /// <remarks>
    /// A capability check only: it never runs a kernel or reads a result back, so a backend that has the mapping but
    /// computes or mirrors wrongly fails the tests' own assertions instead of being skipped.
    /// </remarks>
    private static bool HasCoherentPinnedMapping()
    {
        if (WeightRegistry.OffloadAllocator is not AiDotNet.Tensors.Engines.DirectGpu.IGpuDevicePointerWrapper)
            return false;
        Tensor<float>? probe = null;
        try
        {
            probe = TensorAllocator.RentPinnedOnGpu<float>(new[] { 1 });
            return probe.TryGetGpuBuffer() is not null;
        }
        finally
        {
            if (probe is not null) WeightRegistry.UnregisterWeight(probe);
        }
    }

    [SkippableFact]
    public void GpuPinned_HostWriteAfterADeviceStep_ReachesTheNextStep()
    {
        // The managed array and the pinned buffer the kernel updates are two copies. A kernel result has to reach the
        // next host read, and a host write made after that read has to reach the next kernel: an optimizer state loaded
        // into a moment tensor mid-training is exactly that write.
        var priorEngine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var gpu = new AiDotNet.Tensors.Engines.DirectGpuTensorEngine();
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current = gpu;
        // Another collection resets the weight registry, which drops the process-wide offload allocator.
        AiDotNet.Tensors.Engines.AiDotNetEngine.EnsureGpuOffloadAllocator(gpu);
        try
        {
            Skip.If(gpu.GetBackend() is null, "DirectGpu backend is not available.");
            Skip.If(!HasCoherentPinnedMapping(),
                "The GPU pinned allocator cannot hand the kernels a device view of the host data on this backend: "
                    + AiDotNet.Tensors.Engines.AiDotNetEngine.DescribeGpuOffloadAllocatorState() + ".");
            var p = TensorAllocator.RentPinnedOnGpu<float>(new[] { 2 });
            var g = TensorAllocator.RentPinnedOnGpu<float>(new[] { 2 });
            try
            {
                p.GetDataArray()[0] = 10f; p.GetDataArray()[1] = -4f;
                g.GetDataArray()[0] = 2f; g.GetDataArray()[1] = 1f;
                Assert.True(AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TrySgdStep(p, g, learningRate: 1f));
                Assert.Equal(8f, p.GetDataArray()[0], 4);
                Assert.Equal(-5f, p.GetDataArray()[1], 4);

                p.GetDataArray()[0] = 20f;
                g.GetDataArray()[1] = 3f;
                Assert.True(AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TrySgdStep(p, g, learningRate: 1f));
                Assert.Equal(18f, p.GetDataArray()[0], 4);
                Assert.Equal(-8f, p.GetDataArray()[1], 4);
            }
            finally
            {
                WeightRegistry.UnregisterWeight(p);
                WeightRegistry.UnregisterWeight(g);
            }
        }
        finally
        {
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current = priorEngine;
            gpu.Dispose();
        }
    }

    [Fact]
    public void WeightLifetime_GpuPinned_EnumValueExists()
    {
        // Smoke check: the enum value is defined and distinct from the
        // existing values. Consumer code (AdamOptimizer._tapeM/v setter)
        // refers to this enum member by name.
        Assert.True(System.Enum.IsDefined(typeof(WeightLifetime), WeightLifetime.GpuPinned));
        Assert.NotEqual(WeightLifetime.GpuPinned, WeightLifetime.Default);
        Assert.NotEqual(WeightLifetime.GpuPinned, WeightLifetime.GpuOffload);
        Assert.NotEqual(WeightLifetime.GpuPinned, WeightLifetime.GpuManaged);
    }

    [Fact]
    public void RentPinnedOnGpu_CpuOnlyHost_FallsBackToCpuPinned_NotThrowing()
    {
        // On a host without GPU offload allocator (CPU CI), the accessor
        // must return a usable tensor — RentPinnedOnGpu's fallback path.
        var tensor = TensorAllocator.RentPinnedOnGpu<float>(new[] { 4, 8 });
        try
        {
            Assert.NotNull(tensor);
            Assert.Equal(32, tensor.Length);
        }
        finally
        {
            // On a GPU host this takes the GpuPinned path, which registers an offload allocation with the
            // process-wide WeightRegistry. Left to the GC, it stays registered until the tensor is collected, and a
            // later WeightRegistry.Configure fails with "the active GPU offload allocator has live allocations".
            if (tensor.Lifetime == WeightLifetime.GpuPinned) WeightRegistry.UnregisterWeight(tensor);
        }
    }

    [SkippableFact]
    public void RentPinnedOnGpu_GpuOffloadCapableHost_TagsTensorGpuPinned()
    {
        // When the offload allocator IS registered (GPU host), the tensor
        // comes back tagged GpuPinned (not GpuOffload — issue #336 uses
        // the new lifetime tag to distinguish "lives on GPU for the train
        // loop" from "may swap to host for large-model memory pressure").
        // The allocator is process-wide and belongs to whichever engine registered it: another collection resets the
        // registry, and an earlier test's engine takes its context with it. Like the optimizer tests below, this one
        // brings its own engine and asks for an allocator on it, so it does not depend on what ran before.
        var priorEngine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var gpu = new AiDotNet.Tensors.Engines.DirectGpuTensorEngine();
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current = gpu;
        try
        {
            AiDotNet.Tensors.Engines.AiDotNetEngine.EnsureGpuOffloadAllocator(gpu);
            Skip.If(WeightRegistry.OffloadAllocator is null
                || !WeightRegistry.OffloadAllocator.IsAvailable,
                "CPU-only host; fallback path is covered by RentPinnedOnGpu_CpuOnlyHost_FallsBackToCpuPinned_NotThrowing: "
                + AiDotNet.Tensors.Engines.AiDotNetEngine.DescribeGpuOffloadAllocatorState() + ".");
            AssertRentedTensorIsGpuPinned();
        }
        finally
        {
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current = priorEngine;
        }
    }

    private static void AssertRentedTensorIsGpuPinned()
    {

        // PR #345 review: tighten assertion to require GpuPinned exactly.
        // Permitting `Default` masked regressions in the new tagging
        // behavior — the whole point of issue #336 is that pinned-on-GPU
        // tensors are explicitly tagged as such. Also unregister the
        // tensor afterward so each test run doesn't accumulate
        // process-wide offload state.
        var tensor = TensorAllocator.RentPinnedOnGpu<float>(new[] { 16 });
        try
        {
            Assert.Equal(WeightLifetime.GpuPinned, tensor.Lifetime);
        }
        finally
        {
            WeightRegistry.UnregisterWeight(tensor);
        }
    }

    [Fact]
    public void Tensor_LifetimeSetter_AcceptsGpuPinned()
    {
        // Direct lifetime assignment must not throw — consumer code may
        // construct a tensor first and then tag it.
        var t = new Tensor<float>(new[] { 8 })
        {
            Lifetime = WeightLifetime.GpuPinned,
        };
        Assert.Equal(WeightLifetime.GpuPinned, t.Lifetime);
    }

    [Fact]
    public void TryGetGpuBuffer_CpuOnlyHost_ReturnsNull()
    {
        var t = new Tensor<float>(new[] { 16 });
        Assert.Null(t.TryGetGpuBuffer());
    }

    /// <summary>
    /// WeightRegistry.Reset frees every offload allocation even when the device results could not be copied back;
    /// the tensor's host values must then fail to read rather than read as current.
    /// </summary>
    [Fact]
    public void UnpreservedOffloadResults_MakeTheNextHostReadThrow()
    {
        var t = new Tensor<float>(new[] { 4 });
        var deviceAhead = typeof(TensorBase<float>).GetField("_offloadDeviceAhead",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance);
        Assert.NotNull(deviceAhead);
        deviceAhead.SetValue(t, true);

        ((IStreamingDroppable)t).ReleaseUnpreservedOffloadResults();

        var error = Assert.Throws<InvalidOperationException>(() => t.ToArray());
        Assert.Equal(TensorBase<float>.OffloadResultsLostMessage, error.Message);
    }

    [Fact]
    public void UnpreservedOffloadResults_WithNothingPending_LeaveTheTensorReadable()
    {
        var t = new Tensor<float>(new[] { 4 });
        t[1] = 3f;
        ((IStreamingDroppable)t).ReleaseUnpreservedOffloadResults();
        Assert.Equal(3f, t.ToArray()[1]);
    }

    [Fact]
    public void TryGetGpuBuffer_GpuPinnedTagWithoutPointer_ReturnsNull()
    {
        var t = new Tensor<float>(new[] { 16 })
        {
            Lifetime = WeightLifetime.GpuPinned,
        };
        Assert.Null(t.TryGetGpuBuffer());
    }

    [SkippableFact]
    public void GpuOptimizer_TryAdamStep_MatchesHandComputedReference_OnGpuHost()
    {
        // Issue #336 correctness gate. Runs a single Adam step on a tiny
        // 4-element parameter tensor with seeds reset to zero, then
        // compares against the closed-form one-step Adam update:
        //   m1 = beta1*0 + (1-beta1)*g       = (1-beta1)*g
        //   v1 = beta2*0 + (1-beta2)*g²      = (1-beta2)*g²
        //   m̂  = m1 / (1-beta1^1) = g
        //   v̂  = v1 / (1-beta2^1) = g²
        //   p1 = p0 - lr * m̂ / (sqrt(v̂) + eps)
        //      = p0 - lr * g / (|g| + eps)
        // Skips when no GPU is present.
        var priorEngine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var gpu = new AiDotNet.Tensors.Engines.DirectGpuTensorEngine();
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current = gpu;
        // Another collection resets the weight registry, which drops the process-wide offload allocator.
        AiDotNet.Tensors.Engines.AiDotNetEngine.EnsureGpuOffloadAllocator(gpu);
        try
        {
            Skip.If(gpu.GetBackend() is null, "DirectGpu backend is not available.");

            // RentPinnedOnGpu falls back to CPU-pinned on CPU-only hosts.
            // TryAdamStep then returns false (no GPU buffer), and the test
            // skips. On a real CUDA host the tensors get GPU mappings and
            // the kernel runs.
            var p = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            var g = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            var m = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            var v = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            try
            {
                // Need device-resident buffers to actually run the kernel; if
                // the tensors didn't bind to GPU buffers, TryAdamStep returns
                // false and we treat that as skip.
                Skip.If(p.TryGetGpuBuffer() is null
                    || g.TryGetGpuBuffer() is null
                    || m.TryGetGpuBuffer() is null
                    || v.TryGetGpuBuffer() is null,
                    "Pinned tensors did not bind to GPU buffers on this host: "
                        + AiDotNet.Tensors.Engines.AiDotNetEngine.DescribeGpuOffloadAllocatorState() + ".");
                // Some backends (current OpenCL allocator) return a GPU buffer but
                // do NOT provide zero-copy host↔device mapping — the optimizer kernel
                // runs against a separate buffer the host never sees written. Skip
                // in that case; this gate is independent of the no-GPU skip above.
                Skip.If(!HasCoherentPinnedMapping(),
                    "The GPU pinned allocator cannot hand the kernels a device view of the host data on this backend: "
                    + AiDotNet.Tensors.Engines.AiDotNetEngine.DescribeGpuOffloadAllocatorState() + ".");

                // Initialize values via flat-data span.
                var pData = p.GetDataArray();
                var gData = g.GetDataArray();
                pData[0] = 1.0f; pData[1] = 2.0f; pData[2] = 3.0f; pData[3] = 4.0f;
                gData[0] = 0.1f; gData[1] = 0.2f; gData[2] = 0.3f; gData[3] = 0.4f;
                // m, v left as zeros from RentPinnedOnGpu's zero-init contract.

                const float lr = 0.01f;
                const float beta1 = 0.9f;
                const float beta2 = 0.999f;
                const float eps = 1e-8f;

                bool ran = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryAdamStep(
                    p, g, m, v,
                    learningRate: lr, beta1: beta1, beta2: beta2,
                    epsilon: eps, weightDecay: 0f, step: 1);
                // GPU preconditions are already satisfied (backend not null
                // + GPU buffer bound), so a false here is a kernel-dispatch
                // regression, not a host-capability skip. Fail loudly.
                Assert.True(ran,
                    "GpuOptimizer.TryAdamStep returned false after GPU preconditions were met — kernel-dispatch regression.");
                // The step wrote the pinned buffer; the host array sees it at the next host read.
                pData = p.GetDataArray();

                // Closed-form expected post-step values.
                for (int i = 0; i < 4; i++)
                {
                    float gi = gData[i];
                    float expected = (i + 1) - lr * gi / ((float)System.Math.Abs(gi) + eps);
                    // Tolerance accounts for fp32 rounding in the kernel's
                    // division + sqrt + bias-correction chain.
                    Assert.InRange(pData[i], expected - 1e-4f, expected + 1e-4f);
                }
            }
            finally
            {
                // Release the pinned/offload registry slots so subsequent
                // tests don't observe accumulated state from this one.
                WeightRegistry.UnregisterWeight(p);
                WeightRegistry.UnregisterWeight(g);
                WeightRegistry.UnregisterWeight(m);
                WeightRegistry.UnregisterWeight(v);
            }
        }
        finally
        {
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current = priorEngine;
            gpu.Dispose();
        }
    }

    [SkippableFact]
    public void GpuOptimizer_TryAdamStep_MarksGpuUpdatedTensorsCurrent_OnGpuHost()
    {
        // Regression for post-training eval on GPU-resident model weights:
        // a successful on-device optimizer step mutates param/m/v in place.
        // The storage-wide GPU cache epoch differs from the per-tensor autodiff
        // Version. Both advance, and the live device buffer must match the
        // storage epoch so later inference does not upload stale host data.
        var priorEngine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var gpu = new AiDotNet.Tensors.Engines.DirectGpuTensorEngine();
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current = gpu;
        // Another collection resets the weight registry, which drops the process-wide offload allocator.
        AiDotNet.Tensors.Engines.AiDotNetEngine.EnsureGpuOffloadAllocator(gpu);
        try
        {
            Skip.If(gpu.GetBackend() is null, "DirectGpu backend is not available.");

            var p = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            var g = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            var m = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            var v = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            try
            {
                if (p.TryGetGpuBuffer() is null
                    || g.TryGetGpuBuffer() is null
                    || m.TryGetGpuBuffer() is null
                    || v.TryGetGpuBuffer() is null)
                    Skip.If(true, "Pinned tensors did not bind to GPU buffers on this host: "
                        + AiDotNet.Tensors.Engines.AiDotNetEngine.DescribeGpuOffloadAllocatorState() + ".");

                int pVersion = p.Version;
                int mVersion = m.Version;
                int vVersion = v.Version;
                int gVersion = g.Version;
                int pCacheVersion = p.GpuCacheVersion;
                int mCacheVersion = m.GpuCacheVersion;
                int vCacheVersion = v.GpuCacheVersion;

                bool ran = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryAdamStep(
                    p, g, m, v,
                    learningRate: 0.01f, beta1: 0.9f, beta2: 0.999f,
                    epsilon: 1e-8f, weightDecay: 0f, step: 1);
                Assert.True(ran,
                    "GpuOptimizer.TryAdamStep returned false after GPU buffers were bound.");

                Assert.True(p.Version > pVersion, "Parameter Version should advance after an in-place GPU Adam step.");
                Assert.True(m.Version > mVersion, "Adam m-state Version should advance after an in-place GPU Adam step.");
                Assert.True(v.Version > vVersion, "Adam v-state Version should advance after an in-place GPU Adam step.");
                Assert.Equal(gVersion, g.Version);

                Assert.True(p.GpuCacheVersion > pCacheVersion);
                Assert.True(m.GpuCacheVersion > mCacheVersion);
                Assert.True(v.GpuCacheVersion > vCacheVersion);
                Assert.Equal(p.GpuCacheVersion, p._gpuBufferVersion);
                Assert.Equal(m.GpuCacheVersion, m._gpuBufferVersion);
                Assert.Equal(v.GpuCacheVersion, v._gpuBufferVersion);

                Assert.NotNull(p.LastWriteSync);
                Assert.NotNull(m.LastWriteSync);
                Assert.NotNull(v.LastWriteSync);
                p.Synchronize();
                m.Synchronize();
                v.Synchronize();
                Assert.True(p.LastWriteSync!.IsComplete, "Parameter GPU write sync should complete after Synchronize().");
                Assert.True(m.LastWriteSync!.IsComplete, "Adam m-state GPU write sync should complete after Synchronize().");
                Assert.True(v.LastWriteSync!.IsComplete, "Adam v-state GPU write sync should complete after Synchronize().");
            }
            finally
            {
                WeightRegistry.UnregisterWeight(p);
                WeightRegistry.UnregisterWeight(g);
                WeightRegistry.UnregisterWeight(m);
                WeightRegistry.UnregisterWeight(v);
            }
        }
        finally
        {
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current = priorEngine;
            gpu.Dispose();
        }
    }

    [SkippableFact]
    public void GpuOptimizer_TrySgdStep_MatchesHandComputedReference_OnGpuHost()
    {
        // Single-step SGD: p1 = p0 - lr * g
        var priorEngine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var gpu = new AiDotNet.Tensors.Engines.DirectGpuTensorEngine();
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current = gpu;
        // Another collection resets the weight registry, which drops the process-wide offload allocator.
        AiDotNet.Tensors.Engines.AiDotNetEngine.EnsureGpuOffloadAllocator(gpu);
        try
        {
            Skip.If(gpu.GetBackend() is null, "DirectGpu backend is not available.");
            var p = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            var g = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            try
            {
                Skip.If(p.TryGetGpuBuffer() is null || g.TryGetGpuBuffer() is null,
                    "Pinned tensors did not bind to GPU buffers on this host: "
                        + AiDotNet.Tensors.Engines.AiDotNetEngine.DescribeGpuOffloadAllocatorState() + ".");
                // Some backends (current OpenCL allocator) return a GPU buffer but
                // do NOT provide zero-copy host↔device mapping — the optimizer kernel
                // runs against a separate buffer the host never sees written. Skip
                // in that case; this gate is independent of the no-GPU skip above.
                Skip.If(!HasCoherentPinnedMapping(),
                    "The GPU pinned allocator cannot hand the kernels a device view of the host data on this backend: "
                    + AiDotNet.Tensors.Engines.AiDotNetEngine.DescribeGpuOffloadAllocatorState() + ".");

                var pData = p.GetDataArray();
                var gData = g.GetDataArray();
                pData[0] = 10.0f; pData[1] = 20.0f; pData[2] = 30.0f; pData[3] = 40.0f;
                gData[0] = 1.0f;  gData[1] = 2.0f;  gData[2] = 3.0f;  gData[3] = 4.0f;

                const float lr = 0.1f;
                bool ran = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TrySgdStep(p, g, learningRate: lr);
                Assert.True(ran,
                    "GpuOptimizer.TrySgdStep returned false after GPU preconditions were met — kernel-dispatch regression.");
                // The step wrote the pinned buffer; the host array sees it at the next host read.
                pData = p.GetDataArray();

                for (int i = 0; i < 4; i++)
                {
                    float expected = (i + 1) * 10.0f - lr * (i + 1);
                    Assert.InRange(pData[i], expected - 1e-4f, expected + 1e-4f);
                }
            }
            finally
            {
                WeightRegistry.UnregisterWeight(p);
                WeightRegistry.UnregisterWeight(g);
            }
        }
        finally
        {
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current = priorEngine;
            gpu.Dispose();
        }
    }

    [SkippableFact]
    public void GpuOptimizer_TryAdamWStep_AppliesDecoupledWeightDecay_OnGpuHost()
    {
        // AdamW = Adam + decoupled weight decay. With weightDecay=0.01 and
        // lr=0.01, on a parameter with grad=0, AdamW would update solely
        // by p1 = p0 - lr*wd*p0 = 0.9999 * p0. Verifies the wd path runs.
        var priorEngine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var gpu = new AiDotNet.Tensors.Engines.DirectGpuTensorEngine();
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current = gpu;
        // Another collection resets the weight registry, which drops the process-wide offload allocator.
        AiDotNet.Tensors.Engines.AiDotNetEngine.EnsureGpuOffloadAllocator(gpu);
        try
        {
            Skip.If(gpu.GetBackend() is null, "DirectGpu backend is not available.");
            var p = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            var g = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            var m = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            var v = AiDotNet.Tensors.Helpers.TensorAllocator.RentPinnedOnGpu<float>(new[] { 4 });
            try
            {
                Skip.If(p.TryGetGpuBuffer() is null
                    || g.TryGetGpuBuffer() is null
                    || m.TryGetGpuBuffer() is null
                    || v.TryGetGpuBuffer() is null,
                    "Pinned tensors did not bind to GPU buffers on this host: "
                        + AiDotNet.Tensors.Engines.AiDotNetEngine.DescribeGpuOffloadAllocatorState() + ".");
                // Some backends (current OpenCL allocator) return a GPU buffer but
                // do NOT provide zero-copy host↔device mapping — the optimizer kernel
                // runs against a separate buffer the host never sees written. Skip
                // in that case; this gate is independent of the no-GPU skip above.
                Skip.If(!HasCoherentPinnedMapping(),
                    "The GPU pinned allocator cannot hand the kernels a device view of the host data on this backend: "
                    + AiDotNet.Tensors.Engines.AiDotNetEngine.DescribeGpuOffloadAllocatorState() + ".");

                var pData = p.GetDataArray();
                var initial = new float[] { 1.0f, 2.0f, 3.0f, 4.0f };
                pData[0] = initial[0]; pData[1] = initial[1]; pData[2] = initial[2]; pData[3] = initial[3];
                // grad zeros — m/v stay zero — the only update is the wd term.

                bool ran = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryAdamWStep(
                    p, g, m, v,
                    learningRate: 0.01f, beta1: 0.9f, beta2: 0.999f,
                    epsilon: 1e-8f, weightDecay: 0.01f, step: 1);
                Assert.True(ran,
                    "GpuOptimizer.TryAdamWStep returned false after GPU preconditions were met — kernel-dispatch regression.");
                // The step wrote the pinned buffer; the host array sees it at the next host read.
                pData = p.GetDataArray();

                // AdamW's decoupled weight decay updates `p -= lr * wd * p`
                // BEFORE the Adam moment update. With grad=0, the only thing
                // that moves the parameter is that decay term — so the
                // post-step magnitude MUST be smaller than the pre-step
                // magnitude. A finiteness check alone would pass even if the
                // decay path was silently broken (e.g. wd folded into a
                // non-firing branch).
                for (int i = 0; i < 4; i++)
                {
                    Assert.True(!float.IsNaN(pData[i]) && !float.IsInfinity(pData[i]),
                        $"AdamW step produced NaN/Inf at index {i}: {pData[i]}");
                    Assert.True(System.MathF.Abs(pData[i]) < System.MathF.Abs(initial[i]),
                        $"AdamW with grad=0 and weightDecay=0.01 should reduce |p[{i}]|: before={initial[i]}, after={pData[i]} (weight decay did not fire).");
                }
            }
            finally
            {
                WeightRegistry.UnregisterWeight(p);
                WeightRegistry.UnregisterWeight(g);
                WeightRegistry.UnregisterWeight(m);
                WeightRegistry.UnregisterWeight(v);
            }
        }
        finally
        {
            AiDotNet.Tensors.Engines.AiDotNetEngine.Current = priorEngine;
            gpu.Dispose();
        }
    }

    [Fact]
    public void AsGpuBuffer_AliasesTryGetGpuBuffer_CpuOnlyHost()
    {
        // Issue #336 names the accessor AsGpuBuffer<T>(); the impl is
        // TryGetGpuBuffer(). The alias keeps both spellings working for
        // callers reading the issue body vs. callers reading IntelliSense.
        var t = new Tensor<float>(new[] { 16 });
        Assert.Null(t.AsGpuBuffer());
        Assert.Equal(t.TryGetGpuBuffer(), t.AsGpuBuffer());
    }

    [Fact]
    public void GpuOptimizer_TryAdamStep_CpuEngine_ReturnsFalse()
    {
        var priorEngine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current = new AiDotNet.Tensors.Engines.CpuEngine();
        try
        {
            var param = new Tensor<float>(new[] { 4 });
            var grad = new Tensor<float>(new[] { 4 });
            var m = new Tensor<float>(new[] { 4 });
            var v = new Tensor<float>(new[] { 4 });
            var ran = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryAdamStep(
                param, grad, m, v,
                learningRate: 0.01f, beta1: 0.9f, beta2: 0.999f,
                epsilon: 1e-8f, weightDecay: 0f, step: 1);
            Assert.False(ran);
        }
        finally { AiDotNet.Tensors.Engines.AiDotNetEngine.Current = priorEngine; }
    }

    [Fact]
    public void GpuOptimizer_TrySgdStep_CpuEngine_ReturnsFalse()
    {
        var priorEngine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        AiDotNet.Tensors.Engines.AiDotNetEngine.Current = new AiDotNet.Tensors.Engines.CpuEngine();
        try
        {
            var param = new Tensor<float>(new[] { 4 });
            var grad = new Tensor<float>(new[] { 4 });
            var ran = AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TrySgdStep(param, grad, 0.01f);
            Assert.False(ran);
        }
        finally { AiDotNet.Tensors.Engines.AiDotNetEngine.Current = priorEngine; }
    }

    [Fact]
    public void GpuOptimizer_TryAdamStep_NullArg_Throws()
    {
        var t = new Tensor<float>(new[] { 4 });
        Assert.Throws<System.ArgumentNullException>(() =>
            AiDotNet.Tensors.Engines.Gpu.GpuOptimizer.TryAdamStep(
                null!, t, t, t, 0.01f, 0.9f, 0.999f, 1e-8f, 0f, 1));
    }
}
