using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Engines.Gpu.Graph;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers.Autotune;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Topology;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave69Tests
{
    [Fact]
    public void CompiledTrainingPlan_CpuLeakyReluDoubleBackward_MatchesReference()
    {
        var eng = new CpuEngine();
        int n = 1024;
        var xArr = new double[n];
        for (int i = 0; i < n; i++)
            xArr[i] = (i % 2 == 0 ? 1.0 : -1.0) * (0.1 + (i % 17) * 0.05);
        var x = new Tensor<double>(xArr, new[] { 32, 32 });
        double slope = 0.2;

        ICompiledTrainingPlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            var y = eng.LeakyReLU(x, slope);
            eng.ReduceSum(y, new[] { 0, 1 }, keepDims: false);
            plan = scope.CompileTraining(new[] { x });
        }

        using (plan)
        {
            plan.Step();
            Assert.NotNull(plan.Gradients[0]);
            Assert.Equal(n, plan.Gradients[0].Length);
            var gSpan = plan.Gradients[0].AsSpan();
            for (int i = 0; i < n; i++)
            {
                double expected = xArr[i] > 0.0 ? 1.0 : slope;
                Assert.Equal(expected, gSpan[i], precision: 12);
            }
        }
    }

    [Fact]
    public void CompiledGraphCache_EvictLeastUsed_EvictsLowestHitCount()
    {
        using var cache = new CompiledGraphCache(maxSize: 2);
        cache.Add("a", new ExecutionGraph(new List<ExecutionNode>()));
        cache.Add("b", new ExecutionGraph(new List<ExecutionNode>()));
        Assert.True(cache.TryGet("a", out _));
        // "b" has 0 hits, "a" has 1 hit -> adding "c" must evict "b"
        cache.Add("c", new ExecutionGraph(new List<ExecutionNode>()));

        Assert.Equal(2, cache.Count);
        Assert.True(cache.TryGet("a", out _));
        Assert.False(cache.TryGet("b", out _));
        Assert.True(cache.TryGet("c", out _));
    }

    [Fact]
    public void SimplicialComplex_MaxDimensionAndIncidenceMatrix_MatchExpected()
    {
        var complex = new SimplicialComplex();
        Assert.Equal(-1, complex.MaxDimension);
        complex.AddSimplex(new Simplex(new[] { 0, 1, 2 }));
        Assert.Equal(2, complex.MaxDimension);

        var incidence = complex.IncidenceMatrix<double>(1);
        Assert.Equal(3, incidence.Rows);
        Assert.Equal(3, incidence.Columns);
        double sum = 0.0;
        for (int i = 0; i < incidence.Rows; i++)
            for (int j = 0; j < incidence.Columns; j++)
                sum += incidence[i, j];
        Assert.Equal(6.0, sum, precision: 12);
    }

    [Fact]
    public void AutotuneKernelCatalog_EntriesAndEntriesForCategory_FilterCorrectly()
    {
        var id = new KernelId("wave69_cat", "wave69_kernel");
        var entry = new AutotuneCatalogEntry(
            id,
            _ => new[] { "default" },
            (_, _, _) => Task.FromResult(1.0));
        AutotuneKernelCatalog.Register(entry);

        var byCat = AutotuneKernelCatalog.EntriesForCategory("wave69_cat");
        Assert.Contains(byCat, e => e.Id.Equals(id));
        Assert.Contains(AutotuneKernelCatalog.Entries, e => e.Id.Equals(id));
    }

    [Fact]
    public void BlasBatchPass_And_PointwiseFusionPass_OptimizeExpectedPatterns()
    {
        var prevOptions = TensorCodecOptions.Current;
        TensorCodecOptions.SetCurrent(new TensorCodecOptions
        {
            EnableBlasBatch = true,
            EnablePointwiseFusion = true,
        });
        try
        {
            var eng = new CpuEngine();
            var a = new Tensor<float>(new[] { 4, 4 });
            var b = new Tensor<float>(new[] { 4, 4 });
            var o1 = new Tensor<float>(new[] { 4, 4 });
            var o2 = new Tensor<float>(new[] { 4, 4 });

            var matmulSteps = new[]
            {
                new CompiledStep<float>("TensorMatMul", (_, _) => { }, o1, new[] { a, b }, null, null),
                new CompiledStep<float>("TensorMatMul", (_, _) => { }, o2, new[] { a, b }, null, null),
            };
            var blasPass = new BlasBatchPass();
            Assert.True(blasPass.IsEnabled);
            var batched = blasPass.TryOptimize(matmulSteps, eng);
            Assert.NotNull(batched);
            Assert.Equal("BatchedMatMul", batched[0].OpName);

            var x = new Tensor<float>(new[] { 8 });
            var m1 = new Tensor<float>(new[] { 8 });
            var m2 = new Tensor<float>(new[] { 8 });
            var pwSteps = new[]
            {
                new CompiledStep<float>("ReLU", (_, _) => { }, m1, new[] { x }, null, null),
                new CompiledStep<float>("Sigmoid", (_, _) => { }, m2, new[] { m1 }, null, null),
            };
            var pwPass = new PointwiseFusionPass();
            Assert.True(pwPass.IsEnabled);
            var fused = pwPass.TryOptimize(pwSteps, eng);
            Assert.NotNull(fused);
            Assert.Single(fused);
        }
        finally
        {
            TensorCodecOptions.SetCurrent(prevOptions);
        }
    }
}
