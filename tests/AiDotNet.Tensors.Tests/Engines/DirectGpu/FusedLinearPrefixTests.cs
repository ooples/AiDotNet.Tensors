#if NET6_0_OR_GREATER
using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>Project the final axis independently at every leading index, including every time step.</summary>
[Collection("DirectGpuSerial")]
public sealed class FusedLinearPrefixTests
{
    private const int Input = 5;

    private static (Tensor<float> Data, Tensor<float> Weights, Tensor<float>? Bias, float[] Expected)
        Example(int[] shape, int output, bool withBias, FusedActivationType activation)
    {
        int rows = shape.Take(shape.Length - 1).Aggregate(1, (a, b) => a * b);
        // Small dyadic values make the independent scalar sums exactly representable in FP32.
        float[] x = Enumerable.Range(0, rows * Input).Select(i => ((i * 13 + 3) % 31 - 15) / 16f).ToArray();
        float[] w = Enumerable.Range(0, Input * output).Select(i => ((i * 3 + 1) % 17 - 8) / 8f).ToArray();
        float[] b = Enumerable.Range(0, output).Select(i => (i % 11 - 5) / 8f).ToArray();
        var expected = new float[rows * output];
        for (int row = 0; row < rows; row++)
            for (int col = 0; col < output; col++)
            {
                float sum = withBias ? b[col] : 0;
                for (int feature = 0; feature < Input; feature++)
                    sum += x[row * Input + feature] * w[feature * output + col];
                expected[row * output + col] = activation == FusedActivationType.ReLU ? Math.Max(0f, sum) : sum;
            }

        return (new Tensor<float>(shape, new Vector<float>(x)),
            new Tensor<float>(new[] { Input, output }, new Vector<float>(w)),
            withBias ? new Tensor<float>(new[] { 1, output }, new Vector<float>(b)) : null,
            expected);
    }

    [Theory]
    [InlineData(new[] { 2, 0, Input }, 3, true, FusedActivationType.None)]
    [InlineData(new[] { Input }, 3, true, FusedActivationType.None)]
    [InlineData(new[] { 3, Input }, 4, false, FusedActivationType.ReLU)]
    [InlineData(new[] { 1, 12, Input }, 32, true, FusedActivationType.None)]
    [InlineData(new[] { 2, 3, Input }, 4, true, FusedActivationType.ReLU)]
    [InlineData(new[] { 2, 1, 3, 4, Input }, 3, false, FusedActivationType.None)]
    public void CpuMatchesEachProjectedRow(int[] shape, int output, bool bias, FusedActivationType activation)
    {
        var example = Example(shape, output, bias, activation);
        using var result = new CpuEngine().FusedLinear(example.Data, example.Weights, example.Bias, activation);
        Assert.Equal(shape.Take(shape.Length - 1).Append(output).ToArray(), result.Shape.ToArray());
        Assert.Equal(example.Expected, result.ToArray());
    }

    [SkippableTheory]
    [InlineData(new[] { 2, 0, Input }, 3, true, FusedActivationType.None)]
    [InlineData(new[] { Input }, 3, true, FusedActivationType.None)]
    [InlineData(new[] { 3, Input }, 4, false, FusedActivationType.ReLU)]
    [InlineData(new[] { 1, 12, Input }, 32, true, FusedActivationType.None)]
    [InlineData(new[] { 2, 3, Input }, 4, true, FusedActivationType.ReLU)]
    [InlineData(new[] { 2, 1, 3, 4, Input }, 3, false, FusedActivationType.None)]
    public void GpuPreservesLeadingAxesAndEveryRow(int[] shape, int output, bool bias, FusedActivationType activation)
    {
        using var engine = new DirectGpuTensorEngine();
        Skip.IfNot(engine.IsGpuAvailable, "No GPU backend is available.");
        var example = Example(shape, output, bias, activation);
        using var cpu = new CpuEngine().FusedLinear(example.Data, example.Weights, example.Bias, activation);
        using var direct = engine.FusedLinear(example.Data, example.Weights, example.Bias, activation);
        using var resident = engine.FusedLinearGpu(example.Data, example.Weights, example.Bias, activation);
        var expectedShape = shape.Take(shape.Length - 1).Append(output).ToArray();
        Assert.Equal(expectedShape, direct.Shape.ToArray());
        Assert.Equal(expectedShape, resident.Shape.ToArray());
        Assert.True(resident.IsGpuResident);
        Assert.Equal(example.Expected, cpu.ToArray());
        Assert.Equal(example.Expected, direct.ToArray());
        Assert.Equal(example.Expected, resident.ToArray());
    }

    [SkippableTheory]
    [InlineData(new[] { 0, Input }, 4)]
    [InlineData(new[] { 2, 0, Input }, 4)]
    [InlineData(new[] { 2, 3, Input }, 0)]
    [InlineData(new[] { Input }, 0)]
    public void GpuEmptyProjectionRetainsOwnedStorageForDeviceViews(int[] shape, int output)
    {
        using var engine = new DirectGpuTensorEngine();
        Skip.IfNot(engine.IsGpuAvailable, "No GPU backend is available.");
        using var input = new Tensor<float>(shape);
        using var weights = new Tensor<float>(new[] { Input, output });
        using var result = engine.FusedLinearGpu(input, weights, null, FusedActivationType.None);
        Assert.Equal(shape.Take(shape.Length - 1).Append(output).ToArray(), result.Shape.ToArray());
        Assert.True(result.IsGpuResident);
        Assert.Equal(0, result.Length);

        using (var peer = engine.FusedLinearGpu(input, weights, null, FusedActivationType.None))
            Assert.NotSame(result.Buffer, peer.Buffer);

        using (var view = engine.ReshapeGpu(result, new[] { 0, 4 }))
        {
            Assert.True(view.IsGpuResident);
            Assert.Same(result.Buffer, view.Buffer);
            Assert.Equal(new[] { 0, 4 }, view.Shape.ToArray());
            Assert.Empty(view.ToArray());
        }
        Assert.Empty(result.ToArray());
    }

    [SkippableFact]
    public void GpuRejectsWidthMismatchEvenWhenElementCountIsDivisible()
    {
        using var engine = new DirectGpuTensorEngine();
        Skip.IfNot(engine.IsGpuAvailable, "No GPU backend is available.");
        var x = new Tensor<float>(new[] { 2, 5, 3 });
        var w = new Tensor<float>(new[] { 5, 4 });
        Assert.Throws<ArgumentException>(() => engine.FusedLinear(x, w, null, FusedActivationType.None));
        Assert.Throws<ArgumentException>(() => engine.FusedLinearGpu(x, w, null, FusedActivationType.None));
    }
}
#endif
