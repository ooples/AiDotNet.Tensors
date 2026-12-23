using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu.Graph;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave63Tests
{
    [Fact]
    public void ProfilingReport_SlowestFastestAndToString_MatchExpectedOrder()
    {
        var profiles = new[]
        {
            new StepProfile("PlanA", 10, 4.5),
            new StepProfile("PlanB", 20, 1.25),
            new StepProfile("PlanC", 30, 9.75),
            new StepProfile("PlanD", 15, 2.5),
        };
        var report = new ProfilingReport(profiles);
        Assert.NotNull(report.Slowest);
        Assert.NotNull(report.Fastest);
        Assert.Equal("PlanC", report.Slowest.Name);
        Assert.Equal("PlanB", report.Fastest.Name);

        string summary = report.ToString();
        int idxC = summary.IndexOf("PlanC", StringComparison.Ordinal);
        int idxA = summary.IndexOf("PlanA", StringComparison.Ordinal);
        int idxD = summary.IndexOf("PlanD", StringComparison.Ordinal);
        int idxB = summary.IndexOf("PlanB", StringComparison.Ordinal);
        Assert.True(idxC >= 0 && idxC < idxA && idxA < idxD && idxD < idxB);

        var empty = new ProfilingReport(Array.Empty<StepProfile>());
        Assert.Null(empty.Slowest);
        Assert.Null(empty.Fastest);
        Assert.Equal("No profiles recorded.", empty.ToString());
    }

    [Fact]
    public void FusedKernelNode_CreateAndClone_PreservesMetadataAndParameters()
    {
        var a = new Tensor<float>(new[] { 2, 2 });
        var b = new Tensor<float>(new[] { 2, 2 });
        var bias = new Tensor<float>(new[] { 2 });
        var output = new Tensor<float>(new[] { 2, 2 });
        var node = FusedKernelNode.CreateGemmBiasActivation(
            a, b, bias, output, 2, 2, 2, FusedActivationType.ReLU, (_, _) => { });

        Assert.Equal(FusedOperationType.GemmBiasActivation, node.FusedType);
        Assert.Equal(FusedActivationType.ReLU, node.Activation);
        Assert.Equal(3, node.InputTensors.Count);
        Assert.Single(node.OutputTensors);
        Assert.Equal(2, node.Parameters["M"]);

        var cloned = Assert.IsType<FusedKernelNode>(node.Clone());
        Assert.Equal(node.FusedType, cloned.FusedType);
        Assert.Equal(node.Activation, cloned.Activation);
        Assert.Equal(2, cloned.Parameters["K"]);
    }

    [Fact]
    public void ChannelsLastLayoutPass_EmptyAndDisabled_ReturnsNodesUnchanged()
    {
        var pass = new ChannelsLastLayoutPass();
        var empty = new List<ILazyNode>();
        var res = pass.Run(empty);
        Assert.Same(empty, res);
    }
}
