// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class LayerNormOffsetTests
{
    [Theory]
    [InlineData(128, 8)]
    [InlineData(128, 31)]
    [InlineData(128, 64)]
    [InlineData(1024, 257)]
    public void CompiledLayerNormPreservesEagerValuesAtNonzeroOffsets(int rows, int width)
    {
        var engine = new CpuEngine();
        var random = new Random(510);
        var x = new Tensor<float>(new[] { rows, width });
        var g = new Tensor<float>(new[] { width });
        var b = new Tensor<float>(new[] { width });
        var padded = new Tensor<float>(new[] { rows + 2, width });
        var scale = new Tensor<float>(new[] { width + 1 });
        var bias = new Tensor<float>(new[] { width + 2 });
        for (int j = 0; j < width; j++)
        {
            g[j] = scale[j + 1] = 1f + j * 0.001f;
            b[j] = bias[j + 2] = -0.001f * j;
            for (int i = 0; i < rows; i++)
                x[i, j] = padded[i + 1, j] = (float)(random.NextDouble() * 2 - 1);
        }

        const float epsilon = 1e-5f;
        var expected = engine.LayerNorm(x, g, b, epsilon, out _, out _).ToArray();
        var arena = new Tensor<float>(new[] { rows + 2, width });
        arena[0, width - 1] = 13;
        arena[rows + 1, 0] = -17;
        var output = engine.TensorNarrow(arena, 0, 1, rows);
        Assert.True(CpuEngine.TryExecuteLayerNormFloatInto(x, g, b, epsilon, output));
        Assert.Equal(expected, output.ToArray());
        Assert.Equal(13f, arena[0, width - 1]);
        Assert.Equal(-17f, arena[rows + 1, 0]);

        var dense = new Tensor<float>(new[] { rows, width });
        Assert.True(CpuEngine.TryExecuteLayerNormFloatInto(
            engine.TensorNarrow(padded, 0, 1, rows),
            engine.TensorNarrow(scale, 0, 1, width),
            engine.TensorNarrow(bias, 0, 2, width), epsilon, dense));
        Assert.Equal(expected, dense.ToArray());
    }

    [Theory]
    [InlineData(8)]
    [InlineData(64)]
    [InlineData(257)]
    public void LayerNorm_DoublePrecisionFallback_HandlesNonZeroShiftOverflow(int width)
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new[] { 1, width });
        var g = new Tensor<float>(new[] { width });
        var b = new Tensor<float>(new[] { width });
        // Non-zero first element near 1e19f with remaining entries near 0f overflows the
        // single-precision shifted sum of squares while population variance stays finite.
        x[0, 0] = 1e19f;
        for (int j = 0; j < width; j++)
        {
            g[j] = 1f;
            b[j] = 0f;
            if (j > 0) x[0, j] = 0f;
        }

        const float epsilon = 1e-5f;
        var y = engine.LayerNorm(x, g, b, epsilon, out var mean, out var variance);

        double expectedMean = 1e19 / width;
        double d0 = 1e19 - expectedMean;
        double expectedVar = (d0 * d0 + (width - 1) * expectedMean * expectedMean) / width;
        double expectedInvStd = 1.0 / Math.Sqrt(expectedVar + epsilon);
        double expectedFirst = (1e19 - expectedMean) * expectedInvStd;
        double expectedRest = (0.0 - expectedMean) * expectedInvStd;

        Assert.True(!float.IsNaN(mean[0]) && !float.IsInfinity(mean[0]));
        Assert.True(!float.IsNaN(variance[0]) && !float.IsInfinity(variance[0]));
        Assert.InRange(Math.Abs(mean[0] - (float)expectedMean) / Math.Max(1.0, Math.Abs(expectedMean)), 0.0, 1e-5);
        Assert.InRange(Math.Abs(variance[0] - (float)expectedVar) / Math.Max(1.0, Math.Abs(expectedVar)), 0.0, 1e-5);
        Assert.All(y.ToArray(), v => Assert.True(!float.IsNaN(v) && !float.IsInfinity(v)));
        Assert.InRange(Math.Abs(y[0, 0] - (float)expectedFirst), 0f, 1e-4f);
        Assert.InRange(Math.Abs(y[0, width - 1] - (float)expectedRest), 0f, 1e-4f);
    }
}
