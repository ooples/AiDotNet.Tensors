// Copyright (c) CrowdTrainer LLC. All rights reserved.
// FP32 training BatchNorm must form its batch statistics and backward sums without cancellation. Post-convolution
// activations carry a per-channel offset larger than their spread; a single FP32 pass of E[X^2] - E[X]^2 then lost
// about seven bits of the variance (100x PyTorch's error against an exact reference) and that error reached every
// gradient below the layer.

using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class BatchNormFp32AccuracyTests
{
    private const double Epsilon = 1e-5;

    // Spatial sizes on both sides of the kernel's SIMD paths (1, 4, 64 and 256 values per image and channel).
    [Theory]
    [InlineData(4, 16, 1, 1)]
    [InlineData(4, 16, 2, 2)]
    [InlineData(4, 16, 8, 8)]
    [InlineData(4, 16, 16, 16)]
    public void TrainingStatisticsAndGradientsMatchExactArithmetic(int batch, int channels, int height, int width)
    {
        var rng = new Random(7);
        int spatial = height * width, count = batch * spatial;
        var x = new Tensor<float>(new[] { batch, channels, height, width });
        var dy = new Tensor<float>(x.Shape.ToArray());
        var gamma = new Tensor<float>(new[] { channels });
        var beta = new Tensor<float>(new[] { channels });
        var offsets = new double[channels];
        for (int c = 0; c < channels; c++)
        {
            offsets[c] = 4 * (rng.NextDouble() * 2 - 1);
            gamma[c] = (float)(1 + 0.1 * (rng.NextDouble() * 2 - 1));
            beta[c] = (float)(0.1 * (rng.NextDouble() * 2 - 1));
        }
        for (int n = 0; n < batch; n++)
            for (int c = 0; c < channels; c++)
                for (int s = 0; s < spatial; s++)
                {
                    int i = (n * channels + c) * spatial + s;
                    x[i] = (float)(offsets[c] + 0.25 * Normal(rng));
                    dy[i] = (float)Normal(rng);
                }

        var engine = new CpuEngine();
        var y = engine.BatchNorm(x, gamma, beta, Epsilon, out var mean, out var variance);
        var dx = engine.BatchNormBackward(dy, x, gamma, mean, variance, Epsilon, out var dgamma, out var dbeta);

        // Exact reference: two passes in double over the same FP32 inputs.
        for (int c = 0; c < channels; c++)
        {
            double sum = 0, squares = 0, sumDy = 0, sumDyXhat = 0;
            for (int n = 0; n < batch; n++)
                for (int s = 0; s < spatial; s++) sum += x[(n * channels + c) * spatial + s];
            double m = sum / count;
            for (int n = 0; n < batch; n++)
                for (int s = 0; s < spatial; s++)
                {
                    double d = x[(n * channels + c) * spatial + s] - m;
                    squares += d * d;
                }
            double v = squares / count, invStd = 1 / Math.Sqrt(v + Epsilon);
            // The backward receives the saved FP32 statistics, as PyTorch's does; its reference uses those values.
            double savedMean = mean[c], savedInvStd = 1 / Math.Sqrt(variance[c] + Epsilon);
            for (int n = 0; n < batch; n++)
                for (int s = 0; s < spatial; s++)
                {
                    int i = (n * channels + c) * spatial + s;
                    sumDy += dy[i];
                    sumDyXhat += dy[i] * (x[i] - savedMean) * savedInvStd;
                }

            // Statistics are correctly rounded up to a couple of units in the last place.
            AssertRelative(m, mean[c], 2, $"mean[{c}]");
            AssertRelative(v, variance[c], 2, $"variance[{c}]");
            AssertRelative(sumDyXhat, dgamma[c], 4, $"dgamma[{c}]", scale: Math.Sqrt(count));
            AssertRelative(sumDy, dbeta[c], 4, $"dbeta[{c}]", scale: Math.Sqrt(count));
            for (int n = 0; n < batch; n++)
                for (int s = 0; s < spatial; s++)
                {
                    int i = (n * channels + c) * spatial + s;
                    AssertRelative(gamma[c] * (x[i] - m) * invStd + beta[c], y[i], 4, $"y[{i}]", scale: 1);
                    double savedXhat = (x[i] - savedMean) * savedInvStd;
                    double exactDx = gamma[c] * savedInvStd * (dy[i] - sumDy / count - savedXhat * sumDyXhat / count);
                    AssertRelative(exactDx, dx[i], 8, $"dx[{i}]", scale: gamma[c] * savedInvStd);
                }
        }
    }

    // |actual - exact| within units FP32 roundings of max(|exact|, scale).
    private static void AssertRelative(double exact, float actual, int units, string what, double scale = 0)
    {
        double bound = units * Math.Pow(2, -24) * Math.Max(Math.Abs(exact), scale);
        Assert.True(Math.Abs(actual - exact) <= bound,
            $"{what}: {actual:R} differs from {exact:R} by {Math.Abs(actual - exact):E3}, above {bound:E3}.");
    }

    private static double Normal(Random rng) =>
        Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble());
}
