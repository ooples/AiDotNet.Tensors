using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Export;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave66Tests
{
    [Fact]
    public void ProgramModel_NodeToStringAndFormatLiteral_MatchExpectedIrFormat()
    {
        var x = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });
        var program = TensorProgram.Trace<float>(
            input =>
            {
                var eng = AiDotNetEngine.Current;
                var r = eng.Reshape(input, new[] { 4 });
                return eng.TensorAdd(r, r);
            },
            x);

        Assert.True(program.Nodes.Count >= 2);
        string node0 = program.Nodes[0].ToString();
        string node1 = program.Nodes[1].ToString();
        Assert.Contains("Reshape", node0);
        Assert.Contains("[4]", node0);
        Assert.Contains("TensorAdd", node1);

        Assert.Equal("null", ProgramNode.FormatLiteral(null));
        Assert.Equal("\"abc\"", ProgramNode.FormatLiteral("abc"));
        Assert.Equal("true", ProgramNode.FormatLiteral(true));
        Assert.Equal("false", ProgramNode.FormatLiteral(false));
        Assert.Equal("42L", ProgramNode.FormatLiteral(42L));
        Assert.Equal("[1, 2, 3]", ProgramNode.FormatLiteral(new[] { 1, 2, 3 }));
        Assert.Equal("[1.5f, 2.5f]", ProgramNode.FormatLiteral(new[] { 1.5f, 2.5f }));
        Assert.Equal("[1.25, 2.75]", ProgramNode.FormatLiteral(new[] { 1.25, 2.75 }));
    }

    [Fact]
    public void CompilationBenchmark_MeasureEager_ProducesValidPositiveTiming()
    {
        int sum = 0;
        var res = CompilationBenchmark.MeasureEager(() => { sum += 1; }, warmupIterations: 5, measureIterations: 20);
        Assert.Equal(20, res.Iterations);
        Assert.True(res.TotalMs >= 0.0);
        Assert.Contains("iter/s", res.ToString());
        Assert.True(sum >= 25);
    }
}
