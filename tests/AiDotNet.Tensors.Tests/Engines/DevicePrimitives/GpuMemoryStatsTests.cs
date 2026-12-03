using System;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DevicePrimitives.Cpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DevicePrimitives;

/// <summary>Serializes the tests that read GpuMemoryStats' process-wide counters.</summary>
[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class GpuMemoryStatsGlobalStateCollection
{
    public const string Name = "GpuMemoryStatsGlobalState";
}

/// <summary>
/// GpuMemoryStats is process-wide, and the engine records into it too (CudaPinnedBufferPool records every pinned
/// host allocation). These tests run alone (the collection disables parallelization) and assert DELTAS on their own
/// allocator label. They never call <see cref="GpuMemoryStats.Reset"/>: it zeroes every allocator's live counters,
/// and a live CUDA backend's pinned pool then freed more than its zeroed counter held ("Mismatched free for
/// allocator 'cuda_pinned_host'") when a later test released the engine.
/// </summary>
[Collection(GpuMemoryStatsGlobalStateCollection.Name)]
public class GpuMemoryStatsTests
{
    // Every device buffer of every backend now feeds the process-wide aggregate, and tests in other collections allocate
    // on the GPU in parallel with these, so exact deltas are asserted on this test's own label; the aggregate getters
    // must include them.
    [Fact]
    public void GpuMemoryStats_RecordAllocFree_ReflectInCounters()
    {
        string label = "test_alloc_" + Guid.NewGuid().ToString("N");
        GpuMemoryStats.RecordAllocation(label, 1024);
        GpuMemoryStats.RecordAllocation(label, 2048);
        try
        {
            var own = GpuMemoryStats.StatsByAllocator()[label];
            Assert.Equal(3072, own["allocated_bytes.current"]);
            Assert.Equal(3072, own["allocated_bytes.peak"]);
            Assert.Equal(3072, own["allocated_bytes.total"]);
            Assert.Equal(2, own["active.current"]);
            Assert.True(GpuMemoryStats.CurrentBytes >= 3072);
            Assert.True(GpuMemoryStats.TotalAllocatedBytes >= 3072);
            Assert.True(GpuMemoryStats.ActiveAllocations >= 2);

            GpuMemoryStats.RecordFree(label, 1024);
            own = GpuMemoryStats.StatsByAllocator()[label];
            Assert.Equal(2048, own["allocated_bytes.current"]);
            Assert.Equal(3072, own["allocated_bytes.peak"]); // peak is sticky
            Assert.Equal(1, own["active.current"]);

            GpuMemoryStats.ResetPeakStats();
            Assert.Equal(2048, GpuMemoryStats.StatsByAllocator()[label]["allocated_bytes.peak"]);
            Assert.True(GpuMemoryStats.PeakBytes >= 2048);
        }
        finally
        {
            GpuMemoryStats.RecordFree(label, 2048);
        }
    }

    [Fact]
    public void GpuMemoryStats_Stats_ExposesTorchParityKeys()
    {
        string label = "test_alloc_" + Guid.NewGuid().ToString("N");
        GpuMemoryStats.RecordAllocation(label, 512);
        try
        {
            var stats = GpuMemoryStats.Stats();
            foreach (var key in new[] { "allocated_bytes.current", "allocated_bytes.peak", "allocated_bytes.total", "active.current" })
                Assert.True(stats.ContainsKey(key), key);
            Assert.True(stats["allocated_bytes.current"] >= 512);
            Assert.True(stats["allocated_bytes.peak"] >= stats["allocated_bytes.current"]);   // one snapshot, taken under the lock
            Assert.True(stats["active.current"] >= 1);
            var own = GpuMemoryStats.StatsByAllocator()[label];
            Assert.Equal(512L, own["allocated_bytes.current"]);
            Assert.Equal(512L, own["allocated_bytes.total"]);
            Assert.Equal(1L, own["active.current"]);
        }
        finally
        {
            GpuMemoryStats.RecordFree(label, 512);
        }
    }

}
