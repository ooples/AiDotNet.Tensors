using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

[Collection("CompilationGlobalState")]
public class RepeatInterleaveReplayTests : IDisposable
{
    private readonly IEngine _previous = AiDotNetEngine.Current;
    private readonly CpuEngine _cpu = new();

    public RepeatInterleaveReplayTests() => AiDotNetEngine.Current = _cpu;

    public void Dispose() => AiDotNetEngine.Current = _previous;

    [Theory]
    [InlineData(0, 2)]
    [InlineData(1, 3)]
    [InlineData(2, 5)]
    [InlineData(2, 1)]
    public void EagerAndReboundPlanPreserveBitsAndAxisOrder(int dim, int repeats)
    {
        var shape = new[] { 2, 3, 2 };
        var values = new[] { -0.0, double.NaN, 1.0, 2.0, 7.0, 5.0, 3.0, 4.0, 8.0, 6.0, double.PositiveInfinity, 9.0 };
        var input = new Tensor<double>(values, shape);
        using var cache = new CompiledModelCache<double>();
        var plan = cache.GetOrCompileInference(input, () => _cpu.TensorRepeatInterleave(input, repeats, dim));
        foreach (var sample in new[] { values, Enumerable.Reverse(values).ToArray() })
        {
            _cpu.TensorCopy(new Tensor<double>(sample, shape), input);
            var target = (int[])shape.Clone();
            target[dim] *= repeats;
            var expected = new long[sample.Length * repeats];
            int index = 0;
            for (int i = 0; i < target[0]; i++)
            for (int j = 0; j < target[1]; j++)
            for (int k = 0; k < target[2]; k++)
            {
                int a = dim == 0 ? i / repeats : i;
                int b = dim == 1 ? j / repeats : j;
                int c = dim == 2 ? k / repeats : k;
                expected[index++] = BitConverter.DoubleToInt64Bits(sample[(a * 3 + b) * 2 + c]);
            }

            foreach (var tensor in new[] { _cpu.TensorRepeatInterleave(input, repeats, dim), plan.Execute() })
            {
                Assert.Equal(target, tensor.Shape.ToArray());
                Assert.Equal(expected, tensor.AsSpan().ToArray().Select(BitConverter.DoubleToInt64Bits).ToArray());
            }
        }
    }

    [Fact]
    public void TransposedInputRepeatsItsLogicalRows()
    {
        var input = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 2, 3 }).Transpose();
        var result = _cpu.TensorRepeatInterleave(input, 2, 0);
        Assert.Equal(new float[] { 1, 4, 1, 4, 2, 5, 2, 5, 3, 6, 3, 6 }, result.AsSpan().ToArray());
    }

    [Fact]
    public void InteriorAxisSumsGradientsOverEachRepeatedSlice()
    {
        var input = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new[] { 1, 2, 2 });
        var weights = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new[] { 1, 4, 2 });
        using var tape = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var repeated = _cpu.TensorRepeatInterleave(input, 2, 1);
        var loss = _cpu.ReduceSum(_cpu.TensorMultiply(repeated, weights), null);
        var grads = tape.ComputeGradients(loss, new[] { input });
        Assert.Equal(new float[] { 4, 6, 12, 14 }, grads[input].AsSpan().ToArray());
    }
}
