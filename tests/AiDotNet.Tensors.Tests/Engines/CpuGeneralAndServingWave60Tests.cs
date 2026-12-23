using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers.Autotune;
using AiDotNet.Tensors.Helpers.Autotune.TunedKernels;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave60Tests
{
    [Fact]
    public void GpuTimingDiagnostics_RecordSummaryAndBreakdown_MatchExpectedAggregates()
    {
        var diag = GpuTimingDiagnostics.CreateEnabled(maxRecords: 500);
        for (int i = 0; i < 20; i++)
        {
            diag.Record("GemmOp", GpuTimingCategory.KernelExecution, 1.5 + i * 0.1, 4096);
            diag.Record("UploadOp", GpuTimingCategory.CpuToGpuTransfer, 0.5, 8192);
        }

        string summary = diag.GetSummary();
        Assert.Contains("KernelExecution", summary);
        Assert.Contains("CpuToGpuTransfer", summary);
        Assert.Contains("GemmOp", summary);
        Assert.Contains("GRAND TOTAL", summary);

        string breakdown = diag.GetOperationBreakdown("Gemm");
        Assert.Contains("BREAKDOWN: Gemm", breakdown);
        Assert.Contains("KernelExecution", breakdown);
        Assert.Contains("Throughput", breakdown);

        var recent = diag.GetRecentRecords(10);
        Assert.Equal(10, recent.Length);
    }

    [Fact]
    public void TunedKernelSlot_SecondLowestSpeedupAndRobustNoiseRatio_MatchOrderStatistics()
    {
        var samples = new KernelTuningPairedSample[]
        {
            new KernelTuningPairedSample(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(200)),  // 2.0
            new KernelTuningPairedSample(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(120)),  // 1.2 (min1)
            new KernelTuningPairedSample(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(150)),  // 1.5 (min2)
            new KernelTuningPairedSample(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(300)),  // 3.0
            new KernelTuningPairedSample(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(250)),  // 2.5
            new KernelTuningPairedSample(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(180)),  // 1.8
            new KernelTuningPairedSample(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(220)),  // 2.2
        };
        var ev = new KernelTuningPairedEvidence(samples, 1.05);
        double secondLowest = TunedKernelSlot<int>.SecondLowestSpeedup(ev);
        Assert.Equal(1.5, secondLowest, 10);

        var control = new KernelTuningPairedSample[]
        {
            new KernelTuningPairedSample(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(102)),  // 1.02
            new KernelTuningPairedSample(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(500)),  // 5.0 (max1 - outlier)
            new KernelTuningPairedSample(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(80)),   // 1.25 (max2)
            new KernelTuningPairedSample(TimeSpan.FromMilliseconds(100), TimeSpan.FromMilliseconds(105)),  // 1.05
        };
        double noise = TunedKernelSlot<int>.RobustNoiseRatio(control);
        Assert.Equal(1.25, noise, 10);
    }

    [Fact]
    public void ScatterReduceProd_HigherOrderBackward_MatchesFiniteDifferences()
    {
        var eng = AiDotNetEngine.Current;
        var dst = new Tensor<double>(new double[] { 2.0, 3.0, 4.0 }, new[] { 3 });
        var src = new Tensor<double>(new double[] { 0.5, 0.0, 1.5, 2.0 }, new[] { 4 });
        var idx = new Tensor<int>(new int[] { 0, 0, 1, 1 }, new[] { 4 });
        Tensor<double> F(System.Collections.Generic.IReadOnlyList<Tensor<double>> xs)
            => eng.TensorScatterReduce(xs[0], 0, idx, xs[1], ScatterReduceMode.Prod, true);
        var res = GradCheck.GradGradCheckMany<double>(
            F,
            new[] { dst, src },
            new GradCheckOptions { Engine = eng, Seed = 23 });
        Assert.True(res.Passed, res.ToString());
    }
}
