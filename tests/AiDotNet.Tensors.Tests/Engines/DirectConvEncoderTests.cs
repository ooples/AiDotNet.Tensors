#if NET5_0_OR_GREATER
using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

[Collection("BlasManaged-Stats-Serial")]
public sealed class DirectConvEncoderTests
{
    private static DirectConvShape Expansion(int channels, int height, int width)
        => new(DirectConvPass.Forward, 1, channels, channels * 2, height, width, 3, 3, 2, 2, 1, 1, 1, 1);

    [Fact]
    public void SingletonRuleLeavesOtherGeometriesUnchanged()
    {
        var shape = Expansion(64, 64, 64);
        Assert.True(DirectConvAvx2.DefaultChoosesDirect(shape));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(shape with { Pass = DirectConvPass.BackwardInput }));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(shape with { Pass = DirectConvPass.BackwardKernel }));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(shape with { OutChannels = 64 }));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(shape with { StrideH = 1 }));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(shape with { KernelWidth = 5 }));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(shape with { DilationW = 2 }));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(shape with { PadH = 0 }));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(Expansion(48, 32, 32)));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(Expansion(256, 32, 32)));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(Expansion(64, 31, 32)));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(Expansion(64, 128, 129)));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(Expansion(32, 16, 16)));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(Expansion(96, 16, 16)));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(Expansion(64, 15, 16)));
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(Expansion(64, 16, 17)));
    }

    [Fact]
    public void AnExplicitChoiceCanSelectTheDirectRouteForAnIntermediateWidth()
    {
        var shape = Expansion(96, 16, 16);
        Assert.False(DirectConvAvx2.DefaultChoosesDirect(shape));
        CheckConvolution(96, 16, 16, explicitlyTuned: true);
    }

    [Theory]
    [InlineData(32, 32, 32)]
    [InlineData(64, 48, 33)]
    [InlineData(96, 64, 32)]
    [InlineData(128, 32, 32)]
    [InlineData(64, 16, 16)]
    [InlineData(128, 16, 16)]
    public void EncoderConvolutionAgreesWithTheSameImageInsideABatch(int channels, int height, int width)
    {
        Assert.True(DirectConvAvx2.DefaultChoosesDirect(Expansion(channels, height, width)));
        CheckConvolution(channels, height, width);
    }

    [SkippableTheory]
    [InlineData(32, 32, 32, false)]
    [InlineData(64, 48, 33, false)]
    [InlineData(96, 64, 32, false)]
    [InlineData(128, 32, 32, false)]
    [InlineData(64, 16, 16, false)]
    [InlineData(128, 16, 16, false)]
    [InlineData(96, 16, 16, true)]
    public void TunedDirectBatchKeepsBothImagesBitExact(int channels, int height, int width, bool explicitlyTuned)
    {
        Skip.IfNot(DirectConvAvx2.IsSupported, "The direct kernel requires AVX2 and FMA.");
        CheckConvolution(channels, height, width, explicitlyTuned, tuneBatch: true);
    }

    private static void CheckConvolution(int channels, int height, int width, bool explicitlyTuned = false, bool tuneBatch = false)
    {
        var shape = Expansion(channels, height, width);
        var mixed = shape with { Batch = 2 };
        Assert.True(DirectConvAvx2.DefaultChoosesDirect(mixed));
        bool hadSingle = DirectConvTuning.TryGet(shape, out var singleChoice);
        bool hadMixed = DirectConvTuning.TryGet(mixed, out var mixedChoice);
        try
        {
            if (explicitlyTuned)
                DirectConvTuning.Activate(shape, new DirectConvConfiguration(DirectConvRoute.Direct, 0));
            else
                DirectConvTuning.Deactivate(shape);
            if (tuneBatch) DirectConvTuning.Activate(mixed, new DirectConvConfiguration(DirectConvRoute.Direct, 1));
            else DirectConvTuning.Deactivate(mixed);
            Assert.Equal(DirectConvAvx2.IsSupported, DirectConvAvx2.TryChoose(shape, out _));
            Assert.Equal(DirectConvAvx2.IsSupported, DirectConvAvx2.TryChoose(mixed, out int tasks));
            if (tuneBatch) Assert.Equal(1, tasks);
            CheckOutputs(channels, height, width, shape);
        }
        finally
        {
            if (hadSingle) DirectConvTuning.Activate(shape, singleChoice);
            else DirectConvTuning.Deactivate(shape);
            if (hadMixed) DirectConvTuning.Activate(mixed, mixedChoice);
            else DirectConvTuning.Deactivate(mixed);
        }
    }

    private static void CheckOutputs(int channels, int height, int width, DirectConvShape shape)
    {
        int n = channels * height * width;
        var rng = new Random(401);
        var rows = new float[2 * n];
        var weights = new float[shape.OutChannels * channels * 9];
        for (int i = 0; i < rows.Length; ++i) rows[i] = (float)(2 * rng.NextDouble() - 1);
        for (int i = 0; i < weights.Length; ++i) weights[i] = (float)((2 * rng.NextDouble() - 1) / Math.Sqrt(channels * 9));
        using var isolated = new Tensor<float>(rows.AsSpan(n).ToArray(), new[] { 1, channels, height, width });
        using var images = new Tensor<float>(rows, new[] { 2, channels, height, width });
        using var kernel = new Tensor<float>(weights, new[] { shape.OutChannels, channels, 3, 3 });
        var cpu = new CpuEngine();
        using var one = cpu.Conv2D(isolated, kernel, stride: 2, padding: 1);
        using var both = cpu.Conv2D(images, kernel, stride: 2, padding: 1);
        Assert.Equal(2 * one.Length, both.Length);
        if (DirectConvAvx2.IsSupported)
        {
            Assert.Equal(one.ToArray(), both.ToArray().AsSpan(one.Length).ToArray());
            using var first = new Tensor<float>(rows.AsSpan(0, n).ToArray(), new[] { 1, channels, height, width });
            using var leading = cpu.Conv2D(first, kernel, stride: 2, padding: 1);
            Assert.Equal(leading.ToArray(), both.ToArray().AsSpan(0, one.Length).ToArray());
        }

        // Validate independently against the scalar convolution at both edges
        // and an interior position, including partial tiles and zero padding.
        foreach (int outputChannel in new[] { 0, shape.OutChannels - 1 })
        foreach (int row in new[] { 0, shape.OutputHeight / 2, shape.OutputHeight - 1 })
        foreach (int col in new[] { 0, shape.OutputWidth / 2, shape.OutputWidth - 1 })
        {
            double reference = 0;
            for (int c = 0; c < channels; c++)
            for (int y = 0; y < 3; y++)
            for (int x = 0; x < 3; x++)
            {
                int iy = 2 * row + y - 1, ix = 2 * col + x - 1;
                if ((uint)iy >= (uint)height || (uint)ix >= (uint)width) continue;
                reference += (double)rows[n + (c * height + iy) * width + ix]
                    * weights[((outputChannel * channels + c) * 3 + y) * 3 + x];
            }
            int offset = (outputChannel * shape.OutputHeight + row) * shape.OutputWidth + col;
            Assert.InRange(Math.Abs(one[offset] - reference), 0.0, 1e-5);
            Assert.InRange(Math.Abs(both[one.Length + offset] - reference), 0.0, 1e-5);
        }
    }
}
#endif
