// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CompiledReductionParityTests
{
    [Theory]
    [InlineData(16, 32)]
    [InlineData(16, 64)]
    [InlineData(7, 31)]
    [InlineData(2, 257)]
    public void ResidualFusionPreservesEagerOutputAndTrainingStatistics(int rows, int cols)
    {
        var engine = new AiDotNet.Tensors.Engines.CpuEngine();
        var random = new Random(454);
        var x = Values(random, rows, cols);
        var residual = Values(random, rows, cols);
        var gamma = Values(random, cols);
        var beta = Values(random, cols);
        const float epsilon = 1e-5f;
        var expected = engine.LayerNorm(engine.TensorAdd(x, residual), gamma, beta, epsilon,
            out var means, out var variances);
        var actual = new float[x.Length];
        var mean = new float[rows];
        var invStd = new float[rows];
        CompiledFusedKernels.LayerNormResidualForward(x.ToArray(), residual.ToArray(), gamma.ToArray(),
            beta.ToArray(), actual, mean, invStd, rows, cols, epsilon);
        Assert.Equal(expected.ToArray(), actual);
        Assert.Equal(means.ToArray(), mean);
        Assert.Equal(Array.ConvertAll(variances.ToArray(), v => 1f / (float)Math.Sqrt(v + epsilon)), invStd);
    }

    [Theory]
    [InlineData(16, 32, 32)]
    [InlineData(16, 128, 32)]
    [InlineData(16, 32, 128)]
    [InlineData(1, 32, 1)]
    public void CompiledTransposedProductPreservesEagerValues(int rows, int inner, int columns)
    {
        var engine = new AiDotNet.Tensors.Engines.CpuEngine();
        var random = new Random(454);
        var input = Values(random, rows, inner);
        var weights = Values(random, columns, inner);
        var expected = engine.TensorMatMulTransposed(input, weights).ToArray();
        using var cache = new CompiledModelCache<float>();
        var plan = cache.GetOrCompileInference(input, () => engine.TensorMatMulTransposed(input, weights));
        Assert.Equal(expected, plan.Execute().ToArray());
    }

    [Theory]
    [InlineData(8, 0)]
    [InlineData(32, 0)]
    [InlineData(64, 0)]
    [InlineData(257, 0)]
    [InlineData(257, 256)]
    public void FiniteOutlierPreservesRepresentableVariance(int width, int outlier)
    {
        var x = new float[width];
        x[outlier] = 1e19f;
        var zeros = new float[width];
        var gamma = Array.ConvertAll(zeros, _ => 1f);
        var actual = new float[width];
        var mean = new float[1];
        var invStd = new float[1];
        CompiledFusedKernels.LayerNormResidualForward(x, zeros, gamma, zeros, actual,
            mean, invStd, 1, width, 1e-5f);
        double peak = Math.Sqrt(width - 1);
        Assert.True(invStd[0] > 0);
        for (int i = 0; i < width; i++)
        {
            double expected = i == outlier ? peak : -1 / peak;
            Assert.InRange(Math.Abs(actual[i] / expected - 1), 0, 1e-5);
        }
    }

    private static Tensor<float> Values(Random random, params int[] shape)
    {
        var tensor = new Tensor<float>(shape);
        for (int i = 0; i < tensor.Length; ++i)
            tensor.SetFlat(i, (float)(random.NextDouble() * 2 - 1));
        return tensor;
    }
}
