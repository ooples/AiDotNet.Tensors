using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers.Autotune;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

[Collection("PerformanceProfilerInstance")]
public sealed class CpuGeneralAndServingWave65Tests
{
    [Fact]
    public void PerformanceProfiler_RecordGetAllAndReport_TracksCountsMinMaxAndOrder()
    {
        var profiler = PerformanceProfiler.Instance;
        bool prev = profiler.Enabled;
        profiler.Clear();
        profiler.Enabled = true;
        try
        {
            profiler.RecordOperation("Wave65_FastOp", 100, 64);
            profiler.RecordOperation("Wave65_FastOp", 250, 128);
            profiler.RecordOperation("Wave65_FastOp", 50, 32);
            profiler.RecordOperation("Wave65_SlowOp", 1000, 512);

            var fast = profiler.GetStats("Wave65_FastOp");
            Assert.NotNull(fast);
            Assert.Equal(3, fast.CallCount);
            Assert.Equal(400, fast.TotalTicks);
            Assert.Equal(50, fast.MinTicks);
            Assert.Equal(250, fast.MaxTicks);
            Assert.Equal(224, fast.TotalMemoryBytes);

            var all = profiler.GetAllStats();
            Assert.Equal(2, all.Length);
            Assert.Equal("Wave65_SlowOp", all[0].OperationName);
            Assert.Equal("Wave65_FastOp", all[1].OperationName);

            string report = profiler.GenerateReport();
            Assert.Contains("Wave65_SlowOp", report);
            Assert.Contains("Total operations: 2", report);
        }
        finally
        {
            profiler.Clear();
            profiler.Enabled = prev;
        }
    }

    [Fact]
    public void CommunityAutotune_MergeCommunityCandidates_OrdersByGflopsAndDeduplicates()
    {
        var local = new[] { new AutotuneCandidate("local_a"), new AutotuneCandidate("local_b") };
        var community = new[]
        {
            new GpuTuningProfile { Variant = "comm_low", MeasuredGflops = 100.0 },
            new GpuTuningProfile { Variant = "local_a", MeasuredGflops = 999.0 },
            new GpuTuningProfile { Variant = "comm_high", MeasuredGflops = 500.0 },
            new GpuTuningProfile { Variant = "comm_mid", MeasuredGflops = 300.0 },
            new GpuTuningProfile { Variant = "comm_blocked", MeasuredGflops = 800.0 },
        };

        var merged = CommunityAutotune.MergeCommunityCandidates(
            local, community, c => c.Variant != "comm_blocked", maxCommunity: 2);

        Assert.Equal(4, merged.Count);
        Assert.Equal("local_a", merged[0].Variant);
        Assert.Equal("local_b", merged[1].Variant);
        Assert.Equal("comm_high", merged[2].Variant);
        Assert.Equal("comm_mid", merged[3].Variant);
    }

    [Fact]
    public void MultiGpuManager_AllReduceGradients_AveragesAcrossDevices()
    {
        using var mgr = new MultiGpuManager(new[] { 0, 1 });
        var g0 = new Tensor<float>(new float[] { 2f, 4f, 6f, 8f }, new[] { 4 });
        var g1 = new Tensor<float>(new float[] { 6f, 8f, 10f, 12f }, new[] { 4 });
        var avg = mgr.AllReduceGradients(new Dictionary<int, Tensor<float>> { [0] = g0, [1] = g1 });

        Assert.Equal(4f, avg[0], 5);
        Assert.Equal(6f, avg[1], 5);
        Assert.Equal(8f, avg[2], 5);
        Assert.Equal(10f, avg[3], 5);
    }
}
