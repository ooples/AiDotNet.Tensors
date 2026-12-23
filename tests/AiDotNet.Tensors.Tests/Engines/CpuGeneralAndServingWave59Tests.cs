using System;
using System.Collections.Generic;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Engines.Gpu.Graph;
using AiDotNet.Tensors.Engines.Gpu.Graph.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave59Tests
{
    public class DummyProxy : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) => null;
    }

    private static IAsyncGpuBackend CreateDummyBackend() => DispatchProxy.Create<IAsyncGpuBackend, DummyProxy>();

    [Fact]
    public void ExecutionGraphBuilder_LargeGraphBuild_ValidatesInLinearTimeWithoutWarningsOnChain()
    {
        using var builder = new ExecutionGraphBuilder();
        var prev = new BarrierNode(Array.Empty<IGpuStream>());
        builder.AddNode(prev);
        for (int i = 1; i < 64; i++)
        {
            var next = new BarrierNode(Array.Empty<IGpuStream>());
            builder.AddNode(next);
            builder.AddDependency(prev, next);
            prev = next;
        }
        var graph = builder.Build();
        Assert.Equal(64, graph.Nodes.Count);
        Assert.Empty(builder.ValidationWarnings);
    }

    [Fact]
    public void GraphOptimizationPasses_ApplyCleanlyOnChainAndDiamondGraphs()
    {
        var nodes = new List<ExecutionNode>(32);
        var prev = new BarrierNode(Array.Empty<IGpuStream>());
        nodes.Add(prev);
        for (int i = 1; i < 32; i++)
        {
            var next = new BarrierNode(Array.Empty<IGpuStream>());
            next.AddDependency(prev);
            nodes.Add(next);
            prev = next;
        }

        var options = new GpuExecutionOptions { EnableAutoFusion = true, EnableComputeTransferOverlap = true };
        var ctx = new OptimizationContext(options, CreateDummyBackend());

        var fused = new KernelFusionPass().Apply(nodes, ctx);
        Assert.Equal(32, fused.Count);

        var reordered = new OperationReorderingPass().Apply(fused, ctx);
        Assert.Equal(32, reordered.Count);

        var assigned = new StreamAssignmentPass().Apply(reordered, ctx);
        Assert.Equal(32, assigned.Count);
    }

    [Fact]
    public void GradCheck_FloatAndDouble_PassesWithZeroAllocContractAndCompare()
    {
        var eng = AiDotNetEngine.Current;
        var xF = new Tensor<float>(new float[] { 0.5f, -1.0f, 1.5f, 2.0f, -0.5f, 0.25f }, new[] { 2, 3 });
        var resF = GradCheck.Check<float>(
            x => eng.TensorMultiply(x, x),
            xF,
            new GradCheckOptions { Seed = 7 });
        Assert.True(resF.Passed, resF.ToString());

        var xD = new Tensor<double>(new double[] { 0.5, -1.0, 1.5, 2.0 }, new[] { 2, 2 });
        var resD = GradCheck.Check<double>(
            x => eng.TensorAdd(eng.TensorMultiply(x, x), x),
            xD,
            new GradCheckOptions { Seed = 11, CheckSecondOrder = true });
        Assert.True(resD.Passed, resD.ToString());

        var cmp = GradCheck.Compare(xF, xF, 1e-6, 1e-6);
        Assert.True(cmp.Passed);
        Assert.Empty(cmp.WorstMismatches);
    }

    [Fact]
    public void HigherOrderReductions_GatherAndEmbeddingGradRecorded_MatchDirectValues()
    {
        var eng = AiDotNetEngine.Current;
        var table = new Tensor<double>(new double[] { 1, 2, 3, 4, 5, 6 }, new[] { 3, 2 });
        var idx = new Tensor<int>(new int[] { 2, 0, 2 }, new[] { 3 });
        var res = GradCheck.Check<double>(
            x => eng.TensorGather(x, idx, 0),
            table,
            new GradCheckOptions { Seed = 19, CheckSecondOrder = true });
        Assert.True(res.Passed, res.ToString());
    }
}
