using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.Serialization;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Engines.Gpu.Graph;
using AiDotNet.Tensors.Engines.Gpu.Graph.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave67Tests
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
    public void ExecutionGraph_EmptyAndSingleNode_ComputesLevelsAndCost()
    {
        var empty = new ExecutionGraph(new List<ExecutionNode>());
        Assert.Equal(0, empty.TotalEstimatedCost);
        Assert.Equal(0, empty.CriticalPathLength);
        Assert.Equal(0, empty.MaxParallelism);
        empty.Dispose();

        var a = new Tensor<float>(new[] { 4, 4 });
        var b = new Tensor<float>(new[] { 4, 4 });
        var bias = new Tensor<float>(new[] { 4 });
        var out1 = new Tensor<float>(new[] { 4, 4 });
        var out2 = new Tensor<float>(new[] { 4, 4 });
        var n1 = FusedKernelNode.CreateGemmBias(a, b, bias, out1, 4, 4, 4, (_, _) => { });
        var n2 = FusedKernelNode.CreateGemmBias(a, b, bias, out2, 4, 4, 4, (_, _) => { });

        var graph = new ExecutionGraph(new List<ExecutionNode> { n1, n2 });
        Assert.Equal(n1.EstimatedCost + n2.EstimatedCost, graph.TotalEstimatedCost);
        Assert.Equal(1, graph.CriticalPathLength);
        Assert.Equal(2, graph.MaxParallelism);
        graph.Dispose();
    }

    [Fact]
    public void MemoryPlanningPass_DisabledAndEnabled_ReturnsExpectedNodes()
    {
        var ctx = new OptimizationContext(new GpuExecutionOptions(), CreateDummyAsyncBackend());
        var pass = new MemoryPlanningPass { IsEnabled = false };
        var nodes = new List<ExecutionNode>();
        var res = pass.Apply(nodes, ctx);
        Assert.Same(nodes, res);

        pass.IsEnabled = true;
        var resEnabled = pass.Apply(nodes, ctx);
        Assert.Same(nodes, resEnabled);
        Assert.True(ctx.Statistics.PassStats.ContainsKey(pass.Name));
    }

    [Fact]
    public void DeviceMemoryAccount_TotalSnapshot_Succeeds()
    {
        var snap = DeviceMemoryAccount.Total.Snapshot();
        Assert.True(snap.ReservedBytes >= 0);
        Assert.True(snap.PeakReservedBytes >= 0);
    }

    [Fact]
    public void HigherOrder_TryCompositeBackward_MatchesFiniteDifferences()
    {
        var eng = AiDotNetEngine.Current;
        var x = new Tensor<double>(new double[] { 0.4, -0.7, 1.1, -0.2, 0.9, 0.3 }, new[] { 2, 3 });
        var g = new Tensor<double>(new double[] { 1.0, 1.2, 0.8 }, new[] { 3 });
        var b = new Tensor<double>(new double[] { 0.0, 0.1, -0.1 }, new[] { 3 });

        Tensor<double> F(IReadOnlyList<Tensor<double>> xs)
            => eng.LayerNorm(xs[0], xs[1], xs[2], 1e-5, out _, out _);

        var res = GradCheck.GradGradCheckMany<double>(
            F, new[] { x, g, b }, new GradCheckOptions { Engine = eng, Seed = 67 });
        Assert.True(res.Passed, res.ToString());
    }
}
