using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.Profiling;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave61Tests
{
    private static ProfileResult CreateSampleProfileResult()
    {
        return new ProfileResult
        {
            DeviceName = "TestDevice",
            PeakGflops = 20000.0,
            PeakBandwidthGBs = 1000.0,
            RidgePoint = 20.0,
            ProfileStartTime = new DateTime(2026, 1, 1, 12, 0, 0, DateTimeKind.Utc),
            ProfileDurationSeconds = 3.5,
            Entries = new List<GemmProfileEntry>
            {
                new GemmProfileEntry
                {
                    M = 256, N = 256, K = 256,
                    Gflops = 1200.0, EfficiencyPercent = 6.0, MemoryBandwidthGBs = 300.0,
                    ArithmeticIntensity = 4.0, RooflineLimitGflops = 4000.0,
                    QueueTimeUs = 5.0, SubmitToStartUs = 2.0, ExecutionTimeUs = 28.0, TotalTimeUs = 35.0,
                    Bottleneck = BottleneckType.LaunchOverhead, RecommendedAction = OptimizationAction.BatchOperations
                },
                new GemmProfileEntry
                {
                    M = 1024, N = 1024, K = 1024,
                    Gflops = 12000.0, EfficiencyPercent = 60.0, MemoryBandwidthGBs = 850.0,
                    ArithmeticIntensity = 14.1, RooflineLimitGflops = 14100.0,
                    QueueTimeUs = 4.0, SubmitToStartUs = 1.0, ExecutionTimeUs = 180.0, TotalTimeUs = 185.0,
                    Bottleneck = BottleneckType.MemoryBandwidth, RecommendedAction = OptimizationAction.OptimizeTiling
                },
                new GemmProfileEntry
                {
                    M = 4096, N = 4096, K = 4096,
                    Gflops = 18500.0, EfficiencyPercent = 92.5, MemoryBandwidthGBs = 920.0,
                    ArithmeticIntensity = 40.0, RooflineLimitGflops = 20000.0,
                    QueueTimeUs = 3.0, SubmitToStartUs = 1.0, ExecutionTimeUs = 7400.0, TotalTimeUs = 7404.0,
                    Bottleneck = BottleneckType.Compute, RecommendedAction = OptimizationAction.None
                },
                new GemmProfileEntry
                {
                    M = 512, N = 512, K = 512,
                    Gflops = 4800.0, EfficiencyPercent = 24.0, MemoryBandwidthGBs = 600.0,
                    ArithmeticIntensity = 8.0, RooflineLimitGflops = 8000.0,
                    QueueTimeUs = 4.0, SubmitToStartUs = 1.0, ExecutionTimeUs = 56.0, TotalTimeUs = 61.0,
                    Bottleneck = BottleneckType.MemoryBandwidth, RecommendedAction = OptimizationAction.Vectorize
                },
            }
        };
    }

    [Fact]
    public void ProfileResultAndExporter_StatsCsvJsonMarkdownAndSummary_MatchExpected()
    {
        var result = CreateSampleProfileResult();
        Assert.Equal(18500.0, result.BestGflops, 6);
        Assert.Equal(92.5, result.BestEfficiencyPercent, 6);
        Assert.Equal((4096, 4096, 4096), result.BestSize);
        Assert.Equal(512, result.GetGpuCrossoverSize(2000.0));
        Assert.Equal(-1, result.GetGpuCrossoverSize(50000.0));

        var groups = result.GetBottleneckGroups();
        Assert.Equal(3, groups.Count);
        Assert.Equal(2, groups[BottleneckType.MemoryBandwidth].Count);

        string jsonIndented = ProfileExporter.ToJson(result, indented: true);
        string jsonCompact = ProfileExporter.ToJson(result, indented: false);
        Assert.Contains("\"DeviceName\"", jsonIndented);
        Assert.Contains("\"MemoryBandwidth\"", jsonCompact);
        Assert.True(jsonCompact.Length < jsonIndented.Length);

        string csv = ProfileExporter.ToCsv(result, includeHeader: true);
        Assert.Contains("M,N,K,GFLOPS", csv);
        Assert.Contains("4096,4096,4096,18500.00", csv);

        string md = ProfileExporter.ToMarkdown(result);
        Assert.Contains("# GPU GEMM Profiling Report", md);
        Assert.Contains("### MemoryBandwidth", md);

        string compact = ProfileExporter.ToCompactSummary(result);
        Assert.Contains("Small (<=512):", compact);
        Assert.Contains("Medium (513-2048):", compact);
        Assert.Contains("Large (>2048):", compact);

        string console = result.GenerateConsoleReport();
        Assert.Contains("GPU GEMM PROFILING REPORT", console);
        Assert.Contains("BOTTLENECK SUMMARY:", console);
    }

    [Fact]
    public void GpuLaunchProbe_FormatFallbacks_SortsByKeyAndHandlesEmpty()
    {
        var empty = new ConcurrentDictionary<string, int>();
        Assert.Empty(GpuLaunchProbe.FormatFallbacks(empty));

        var dict = new ConcurrentDictionary<string, int>();
        dict["OpB: InvalidOperationException"] = 3;
        dict["OpA: NotSupportedException"] = 1;
        dict["OpC: guard or route declined"] = 2;

        var formatted = GpuLaunchProbe.FormatFallbacks(dict);
        Assert.Equal(3, formatted.Length);
        Assert.Equal("1x OpA: NotSupportedException", formatted[0]);
        Assert.Equal("3x OpB: InvalidOperationException", formatted[1]);
        Assert.Equal("2x OpC: guard or route declined", formatted[2]);
    }

    [Fact]
    public void TensorArena_IsArenaIssued_TracksLocalAndNonArenaArrays()
    {
        var plain = new float[16];
        Assert.False(TensorArena.IsArenaIssued(plain));

        using (var arena = TensorArena.Create())
        {
            var t = arena.TryRentTensor<float>(8, new[] { 8 });
            Assert.NotNull(t);
            Assert.True(((IBackingArraySource)t).TryGetBackingArray(out var backing));
            Assert.NotNull(backing);
            Assert.True(TensorArena.IsArenaIssued(backing));
            Assert.False(TensorArena.IsArenaIssued(plain));
        }
    }

    [Fact]
    public void HigherOrderLosses_LayerNormAndRmsNorm_SecondOrderMatchesFiniteDifferences()
    {
        var eng = AiDotNetEngine.Current;
        var x = new Tensor<double>(new double[] { 0.5, -1.2, 0.8, 1.5, -0.3, 0.7 }, new[] { 2, 3 });
        var gamma = new Tensor<double>(new double[] { 1.1, 0.9, 1.2 }, new[] { 3 });
        var beta = new Tensor<double>(new double[] { 0.1, -0.2, 0.05 }, new[] { 3 });

        Tensor<double> Ln(IReadOnlyList<Tensor<double>> xs)
            => eng.LayerNorm(xs[0], xs[1], xs[2], 1e-5, out _, out _);
        var lnRes = GradCheck.GradGradCheckMany<double>(
            Ln, new[] { x, gamma, beta }, new GradCheckOptions { Engine = eng, Seed = 31 });
        Assert.True(lnRes.Passed, lnRes.ToString());

        Tensor<double> Rms(IReadOnlyList<Tensor<double>> xs)
            => eng.RMSNorm(xs[0], xs[1], 1e-5, out _);
        var rmsRes = GradCheck.GradGradCheckMany<double>(
            Rms, new[] { x, gamma }, new GradCheckOptions { Engine = eng, Seed = 37 });
        Assert.True(rmsRes.Passed, rmsRes.ToString());
    }
}
