// Copyright (c) CrowdTrainer LLC. All rights reserved.

using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

[Collection("CompilationGlobalState")]
public sealed class ForwardCseComparisonTests
{
    // Graph optimization starts at twenty nodes. Exercise the same operators at depth.
    private static Tensor<float> Stage(CpuEngine engine, Tensor<float> x)
    {
        for (int i = 0; i < 12; ++i)
        {
            x = engine.Pad(x, 1, 1, 1, 1, 0f);
            x = engine.Crop(x, 1, 1, 3, 3);
        }
        return x;
    }

    [Theory]
    [InlineData("gt")]
    [InlineData("lt")]
    [InlineData("eq")]
    [InlineData("ne")]
    public void MaskBoundariesRemainDistinctOnRepeatedPredictions(string kind)
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { -.2f, -.05f, 0f, .05f, .2f, .05f, 1f, -.05f, -1f }, [1, 1, 3, 3]);
        Tensor<float> Forward()
        {
            var y = Stage(engine, x);
            Tensor<float> Compare(float value) => kind switch
            {
                "gt" => engine.TensorGreaterThan(y, value),
                "lt" => engine.TensorLessThan(y, value),
                "eq" => engine.TensorEquals(y, value),
                "ne" => engine.TensorNotEquals(y, value),
                _ => throw new System.ArgumentOutOfRangeException(nameof(kind))
            };
            return engine.TensorSubtract(Compare(-.05f), Compare(.05f));
        }

        var expected = Forward().ToArray();
        Assert.Contains(expected, value => value != 0f);
        using var cache = new CompiledModelCache<float>();
        var plan = cache.GetOrCompileInference(x, Forward);
        Assert.Equal(expected, plan.Execute().ToArray());

        x.SetFlat(0, kind == "lt" ? 0f : .05f);
        var changed = Forward().ToArray();
        Assert.NotEqual(expected[0], changed[0]);
        Assert.Equal(changed, plan.Execute().ToArray());
    }

    [Fact]
    public void SameHashDoesNotMakeDifferentArgumentsOrInputsEquivalent()
    {
        var x = new Tensor<double>(new double[] { 3 }, [1]);
        var other = new Tensor<double>(new double[] { 4 }, [1]);
        CompiledStep<double> Scale(Tensor<double> input, double scalar) =>
            new("TensorMultiplyScalar", (_, output) => output.SetFlat(0, input.GetFlat(0) * scalar),
                new Tensor<double>([1]), [input], savedState: [scalar]);

        const double a = 1;
        var b = System.BitConverter.Int64BitsToDouble(0x3ff0000100000001);
        Assert.NotEqual(a, b);
        Assert.Equal(a.GetHashCode(), b.GetHashCode());
        var engine = new CpuEngine();
        var steps = new[] { Scale(x, a), Scale(x, b), Scale(other, a), Scale(x, a) };
        var optimized = new ForwardCSEPass().TryOptimize(steps, engine);
        Assert.NotNull(optimized);
        Assert.Same(steps[1], optimized[1]);
        Assert.Same(steps[2], optimized[2]);
        Assert.Equal("CSE_Copy", optimized[3].OpName);
        foreach (var step in optimized) step.Execute(engine, step.OutputBuffer);
        Assert.Equal(3 * b, optimized[1].OutputBuffer.GetFlat(0));
        Assert.Equal(4d, optimized[2].OutputBuffer.GetFlat(0));
        Assert.Equal(3d, optimized[3].OutputBuffer.GetFlat(0));
    }

    [Fact]
    public void RewritingAnOperandRequiresRecomputation()
    {
        var x = new Tensor<float>(new float[] { 2 }, [1]);
        CompiledStep<float> Square() => new("TensorMultiply", (_, output) =>
            output.SetFlat(0, x.GetFlat(0) * x.GetFlat(0)), new Tensor<float>([1]), [x, x]);
        var set = new CompiledStep<float>("StateAssign", (_, output) => output.SetFlat(0, 3f), x, [x]);
        var steps = new[] { Square(), Square(), set, Square() };
        var engine = new CpuEngine();
        var optimized = new ForwardCSEPass().TryOptimize(steps, engine);
        Assert.NotNull(optimized);
        Assert.Equal("CSE_Copy", optimized[1].OpName);
        Assert.Same(steps[3], optimized[3]);
        foreach (var step in optimized) step.Execute(engine, step.OutputBuffer);
        Assert.Equal(4f, optimized[1].OutputBuffer.GetFlat(0));
        Assert.Equal(9f, optimized[3].OutputBuffer.GetFlat(0));
    }
}
