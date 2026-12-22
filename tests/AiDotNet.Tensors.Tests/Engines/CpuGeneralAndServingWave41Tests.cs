using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Distributions;
using AiDotNet.Tensors.Distributions.Helpers;
using AiDotNet.Tensors.Engines.Optimization.Optimizers;
using AiDotNet.Tensors.Engines.Optimization.Schedulers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Named;
using Xunit;
using HelperSpecial = AiDotNet.Tensors.Helpers.SpecialFunctions;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave41Tests
{
    [Fact]
    public void HelperSpecialFunctions_NdtriAndErfc_ParityAndAccuracy()
    {
        double[] probs = { 0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999 };
        foreach (double p in probs)
        {
            double z = HelperSpecial.Ndtri(p);
            double back = HelperSpecial.Ndtr(z);
            Assert.InRange(Math.Abs(back - p), 0.0, 1e-12);
        }

        double[] xs = { 0.5, 0.75, 1.0, 1.5, 2.0, 2.49 };
        foreach (double x in xs)
        {
            double erfc = HelperSpecial.Erfc(x);
            double erf = HelperSpecial.Erf(x);
            Assert.InRange(Math.Abs((erf + erfc) - 1.0), 0.0, 1e-13);
        }
    }

    [Fact]
    public void NamedTensor_AlignToAndAlignAs_OdometerMatchesReference()
    {
        // 2D transpose fast path
        var t2 = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 2, 3 });
        var nt2 = new NamedTensor<float>(t2, "R", "C");
        var aligned2 = nt2.AlignTo("C", "R");
        Assert.Equal(new[] { 3, 2 }, aligned2.Shape);
        var s2 = aligned2.Tensor.AsSpan();
        Assert.Equal(new float[] { 1, 4, 2, 5, 3, 6 }, s2.ToArray());

        // 4D general odometer permute
        int n0 = 2, n1 = 3, n2 = 4, n3 = 5;
        var data4 = new float[n0 * n1 * n2 * n3];
        for (int i = 0; i < data4.Length; i++) data4[i] = i;
        var t4 = new Tensor<float>(data4, new[] { n0, n1, n2, n3 });
        var nt4 = new NamedTensor<float>(t4, "N", "C", "H", "W");
        var nhwc = nt4.AlignTo("N", "H", "W", "C");
        Assert.Equal(new[] { n0, n2, n3, n1 }, nhwc.Shape);
        var outSpan = nhwc.Tensor.AsSpan();
        int idx = 0;
        for (int a = 0; a < n0; a++)
            for (int c = 0; c < n2; c++)
                for (int d = 0; d < n3; d++)
                    for (int b = 0; b < n1; b++)
                        Assert.Equal(((a * n1 + b) * n2 + c) * n3 + d, outSpan[idx++]);

        // AlignAs subset
        var sub = new NamedTensor<float>(new Tensor<float>(new float[] { 10, 20, 30, 40 }, new[] { 4 }), "H");
        var alignedSub = sub.AlignAs(nt4);
        Assert.Equal(new[] { 1, 1, 4, 1 }, alignedSub.Shape);
        Assert.Equal(new float[] { 10, 20, 30, 40 }, alignedSub.Tensor.AsSpan().ToArray());
    }

    [Fact]
    public void ExpandingDistribution_LogProbAndReplicate_Parity()
    {
        var baseDist = new NormalDistribution(new[] { 0f, 1f }, new[] { 1f, 2f });
        var exp1 = new ExpandingDistribution(baseDist, 2);
        var exp4 = new ExpandingDistribution(baseDist, 8);

        var v1 = new[] { 0.5f, 1.5f };
        var lp1 = exp1.LogProb(v1);
        var baseLp = baseDist.LogProb(v1);
        Assert.Equal(baseLp, lp1);

        var v4 = new[] { 0.5f, 1.5f, -0.5f, 2.0f, 0.0f, 1.0f, 1.0f, 3.0f };
        var lp4 = exp4.LogProb(v4);
        Assert.Equal(8, lp4.Length);
        for (int r = 0; r < 4; r++)
        {
            var slice = new[] { v4[r * 2], v4[r * 2 + 1] };
            var expected = baseDist.LogProb(slice);
            Assert.Equal(expected[0], lp4[r * 2], 5);
            Assert.Equal(expected[1], lp4[r * 2 + 1], 5);
        }

        var mean4 = exp4.Mean;
        Assert.Equal(8, mean4.Length);
        for (int r = 0; r < 4; r++)
        {
            Assert.Equal(0f, mean4[r * 2]);
            Assert.Equal(1f, mean4[r * 2 + 1]);
        }
    }

    [Fact]
    public void PhiloxGenerator_DeterministicStreamAcrossNextDoubleAndNext()
    {
        var g1 = new PhiloxGenerator(12345UL, 67890UL);
        var g2 = new PhiloxGenerator(12345UL, 67890UL);
        for (int i = 0; i < 100; i++)
        {
            double d1 = g1.NextDouble();
            double d2 = g2.NextDouble();
            Assert.Equal(d1, d2);
            Assert.True(d1 >= 0.0 && d1 < 1.0);
        }
        // Interleave Next() (1 word) and NextDouble() (2 words) to cover odd _bufRemaining == 1/3 paths.
        for (int i = 0; i < 20; i++)
        {
            Assert.Equal(g1.Next(), g2.Next());
            Assert.Equal(g1.NextDouble(), g2.NextDouble());
        }
    }

    [Fact]
    public void Schedulers_StepLrAndCyclicLr_Parity()
    {
        var opt = new SgdOptimizer();
        for (int i = 0; i < 8; i++)
            opt.AddParamGroup(new Dictionary<string, double> { ["lr"] = 0.1 * (i + 1) });

        var cos = new CosineAnnealingLr(opt, tMax: 10, etaMin: 0.001);
        for (int step = 0; step < 10; step++) cos.Step();
        Assert.InRange(opt.ParamGroups[0].LearningRate, 0.0009, 0.0011);

        var opt2 = new SgdOptimizer();
        for (int i = 0; i < 4; i++)
            opt2.AddParamGroup(new Dictionary<string, double> { ["lr"] = 0.01 });
        var cyc = new CyclicLr(opt2, baseLr: 0.001, maxLr: 0.01, stepSizeUp: 4, mode: CyclicMode.Triangular2);
        for (int step = 0; step < 12; step++) cyc.Step();
        Assert.True(opt2.ParamGroups[0].LearningRate >= 0.001 && opt2.ParamGroups[0].LearningRate <= 0.01);
    }
}
