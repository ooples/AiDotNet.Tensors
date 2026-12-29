using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

[Collection("CompilationGlobalState")]
public class CpuTileReplayTests
{
    [Theory]
    [InlineData(2, 32, 64, 64, 1)]
    [InlineData(1, 1, 3, 5, 7)]
    [InlineData(2, 4, 2, 1, 3)]
    public void SpatialBroadcastReplaysWithTheExactPerChannelGradient(
        int batch, int channels, int height, int width, int features)
    {
        var cpu = new CpuEngine();
        int[] shape = { batch, channels, 1, 1, features };
        int[] output = { batch, channels, height, width, features };
        Assert.True(CpuEngine.TryGetTileSlab(shape, output, out var slab, out var count));
        Assert.Equal(features, slab);
        Assert.Equal(height * width, count);

        using var input = new Tensor<double>(shape);
        using var weights = new Tensor<double>(output);
        for (int i = 0; i < weights.Length; i++) weights[i] = i % 17 - 8;
        ICompiledTrainingPlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            var expanded = cpu.TensorBroadcastTo(input, output);
            _ = cpu.ReduceSum(cpu.TensorMultiply(expanded, weights), null);
            plan = scope.CompileTraining(new[] { input });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0);
            for (int step = 1; step <= 2; step++)
            {
                for (int i = 0; i < input.Length; i++) input[i] = (i + 1) * step;
                var expected = new double[weights.Length];
                var gradients = new double[input.Length];
                double loss = 0;
                for (int i = 0; i < weights.Length; i++)
                {
                    int index = i / (height * width * features) * features + i % features;
                    expected[i] = input[index];
                    gradients[index] += weights[i];
                    loss += input[index] * weights[i];
                }
                using var eager = cpu.TensorBroadcastTo(input, output);
                Assert.Equal(output, eager.Shape.ToArray());
                Assert.Equal(expected, eager.ToArray());
                Assert.Equal(loss, plan.Step()[0]);
                Tensor<double> gradient = input.Grad ?? throw new System.InvalidOperationException("Broadcast did not produce an input gradient.");
                Assert.Equal(gradients, gradient.ToArray());
            }
        }
    }

    [Fact]
    public void SeparatedSingletonsAndMultipleNonSingletonRepeatsNeedGeneralIndexing()
    {
        Assert.False(CpuEngine.TryGetTileSlab(new[] { 1, 2, 1 }, new[] { 3, 2, 4 }, out _, out _));
        Assert.False(CpuEngine.TryGetTileSlab(new[] { 2, 1, 1 }, new[] { 4, 3, 5 }, out _, out _));
        Assert.False(CpuEngine.TryGetTileSlab(new[] { 1, 1 }, new[] { 3, 0 }, out _, out _));
        using var input = new Tensor<double>(new[] { 2d, 3d }, new[] { 1, 2, 1 });
        using var result = new CpuEngine().TensorBroadcastTo(input, new[] { 2, 2, 3 });
        Assert.Equal(new[] { 2d, 2d, 2d, 3d, 3d, 3d, 2d, 2d, 2d, 3d, 3d, 3d }, result.ToArray());
    }

    [Fact]
    public void ScalarBroadcastSupportsRankPaddingAndEmptyTargets()
    {
        var cpu = new CpuEngine();
        using var input = new Tensor<double>(new[] { -3.25 }, System.Array.Empty<int>());
        using var result = cpu.TensorBroadcastTo(input, new[] { 2, 3, 5 });
        Assert.Equal(30, result.Length);
        Assert.All(result.ToArray(), value => Assert.Equal(-3.25, value));
        using var empty = cpu.TensorBroadcastTo(input, new[] { 2, 0, 3 });
        Assert.Equal(new[] { 2, 0, 3 }, empty.Shape.ToArray());
        Assert.Empty(empty.ToArray());
    }

    [Theory]
    [InlineData(3, 1, 1)]
    [InlineData(1, 5, 1)]
    [InlineData(1, 1, 7)]
    [InlineData(2, 1, 3)]
    [InlineData(1, 1, 1)]
    public void ReplayReadsCurrentInputAndAccumulatesPerCopyGradients(int a, int b, int c)
    {
        var cpu = new CpuEngine();
        int[] repeats = { a, b, c };
        int[] shape = { 2, 3, 4 };
        int[] resultShape = { 2 * a, 3 * b, 4 * c };
        using var input = new Tensor<double>(shape);
        using var weights = new Tensor<double>(resultShape);
        for (int i = 0; i < weights.Length; i++) weights[i] = i % 13 - 6;
        ICompiledTrainingPlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            _ = cpu.ReduceSum(cpu.TensorMultiply(cpu.TensorTile(input, repeats), weights), null);
            plan = scope.CompileTraining(new[] { input });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0);
            for (int step = 1; step <= 3; step++)
            {
                for (int i = 0; i < input.Length; i++) input[i] = i * step + 1;
                var expectedGradient = new double[input.Length];
                double expectedLoss = 0;
                for (int i = 0; i < weights.Length; i++)
                {
                    int row = i / resultShape[2];
                    int batch = row / resultShape[1] % shape[0];
                    int time = row % resultShape[1] % shape[1];
                    int channel = i % resultShape[2] % shape[2];
                    int source = (batch * shape[1] + time) * shape[2] + channel;
                    expectedLoss += input[source] * weights[i];
                    expectedGradient[source] += weights[i];
                }
                Assert.Equal(expectedLoss, plan.Step()[0]);
                Tensor<double> gradient = input.Grad ?? throw new System.InvalidOperationException("Tile did not produce an input gradient.");
                Assert.Equal(expectedGradient, gradient.ToArray());
            }
        }
    }
}
