using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.Serialization;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Engines.Gpu.Graph;
using AiDotNet.Tensors.Engines.Gpu.Graph.Optimization;
using AiDotNet.Tensors.Engines.Profiling.Memory;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave70Tests
{
    private static IAsyncGpuBackend CreateDummyAsyncBackend()
    {
#if NET6_0_OR_GREATER
        var obj = RuntimeHelpers.GetUninitializedObject(typeof(VulkanBackend));
#else
        var obj = FormatterServices.GetUninitializedObject(typeof(VulkanBackend));
#endif
        GC.SuppressFinalize(obj);
        return (IAsyncGpuBackend)obj;
    }

    [Fact]
    public void DeadCodeEliminationPass_And_PrefetchPass_RunCleanlyOnNodes()
    {
        var ctx = new OptimizationContext(new GpuExecutionOptions { EnablePrefetch = true }, CreateDummyAsyncBackend());
        var a = new Tensor<float>(new[] { 4, 4 });
        var b = new Tensor<float>(new[] { 4, 4 });
        var bias = new Tensor<float>(new[] { 4 });
        var nodes = new List<ExecutionNode>();
        for (int i = 0; i < 6; i++)
            nodes.Add(FusedKernelNode.CreateGemmBias(a, b, bias, new Tensor<float>(new[] { 4, 4 }), 4, 4, 4, (_, _) => { }));

        var dce = new DeadCodeEliminationPass();
        var afterDce = dce.Apply(nodes, ctx);
        Assert.Equal(3, afterDce.Count);

        var prefetch = new PrefetchPass();
        var afterPrefetch = prefetch.Apply(afterDce, ctx);
        Assert.Same(afterDce, afterPrefetch);
    }

    [Fact]
    public void MemoryProfiler_GetLargestLiveAllocations_TopKMatchesDescendingOrder()
    {
        var prevMode = MemoryProfiler.Mode;
        try
        {
            MemoryProfiler.Reset();
            MemoryProfiler.RecordHistory(MemoryProfiler.RecordMode.State);
            var ids = new long[100];
            for (int i = 0; i < 100; i++)
                ids[i] = MemoryProfiler.RecordAllocation("wave70", (i + 1) * 1024L);

            var top5 = MemoryProfiler.GetLargestLiveAllocations(5);
            Assert.Equal(5, top5.Count);
            Assert.Equal(100 * 1024L, top5[0].Bytes);
            Assert.Equal(99 * 1024L, top5[1].Bytes);
            Assert.Equal(98 * 1024L, top5[2].Bytes);
            Assert.Equal(97 * 1024L, top5[3].Bytes);
            Assert.Equal(96 * 1024L, top5[4].Bytes);

            Assert.Empty(MemoryProfiler.GetLargestLiveAllocations(0));

            for (int i = 0; i < 100; i++)
                MemoryProfiler.RecordFree(ids[i]);
            Assert.Equal(0, MemoryProfiler.CurrentBytes);
        }
        finally
        {
            MemoryProfiler.RecordHistory(prevMode);
            MemoryProfiler.Reset();
        }
    }

    [Fact]
    public void ClosureObjectiveGuard_TryRebind_DetectsParameterMismatchAndMatchesSameGeometry()
    {
        var eng = new CpuEngine();
        var w = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });
        var wOther = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });

        ClosureObjectiveGuard<float>? guard;
        using (ClosureObjectiveGuard<float>.BeginRecording())
        {
            using var scope = GraphMode.Enable();
            var x = new Tensor<float>(new float[] { 0.5f, -0.5f, 1.0f, 2.0f }, new[] { 2, 2 });
            var y = eng.TensorMatMul(x, w);
            var loss = eng.ReduceSum(y, new[] { 0, 1 }, keepDims: false);
            using var plan = scope.CompileTraining(new[] { w });
            guard = ClosureObjectiveGuard<float>.TakeRecorded(out _);
        }

        Assert.NotNull(guard);
        var mismatch = guard.TryRebind(() =>
        {
            var x2 = new Tensor<float>(new float[] { 1f, 1f, 1f, 1f }, new[] { 2, 2 });
            return eng.ReduceSum(eng.TensorMatMul(x2, wOther), new[] { 0, 1 }, keepDims: false);
        }, new[] { wOther }, out _);
        Assert.Equal(ClosureGuardResult.Mismatched, mismatch);

        var matched = guard.TryRebind(() =>
        {
            var x2 = new Tensor<float>(new float[] { 2f, 3f, 4f, 5f }, new[] { 2, 2 });
            return eng.ReduceSum(eng.TensorMatMul(x2, w), new[] { 0, 1 }, keepDims: false);
        }, new[] { w }, out _);
        Assert.Equal(ClosureGuardResult.Matched, matched);
    }
}
