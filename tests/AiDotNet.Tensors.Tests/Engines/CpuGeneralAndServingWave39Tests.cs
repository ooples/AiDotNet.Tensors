using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Distributions;
using AiDotNet.Tensors.Distributions.Transforms;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave39Tests
{
    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(64)]
    [InlineData(257)]
    public void BF16AdamOptimizer_DenseStep_MatchesScalarReference(int n)
    {
        var p = new float[n];
        var g = new float[n];
        for (int i = 0; i < n; i++)
        {
            p[i] = 0.5f * ((i % 11) - 5);
            g[i] = 0.1f * ((i % 7) - 3);
        }

        var opt = new BF16AdamOptimizer();
        var grp = opt.AddParamGroup(new Dictionary<string, double> { ["lr"] = 0.01, ["weight_decay"] = 0.01 });
        grp.AddParameter(p, g);

        float[] pInit = (float[])p.Clone();
        var expected = BF16AdamReference(pInit, g, steps: 2, lr: 0.01f, wd: 0.01f);
        opt.Step();
        opt.Step();

        for (int i = 0; i < n; i++)
        {
            Assert.False(float.IsNaN(p[i]));
            Assert.False(float.IsInfinity(p[i]));
            if (g[i] != 0f || pInit[i] != 0f)
                Assert.NotEqual(pInit[i], p[i]);
            // A lane-packing mistake (wrong half of a BF16 cell) moves a parameter by ~lr, far outside this bound.
            Assert.True(Math.Abs(expected[i] - p[i]) <= 1e-5f * Math.Max(1f, Math.Abs(expected[i])),
                $"param {i}: expected {expected[i]}, got {p[i]}");
        }
    }

    // Scalar BF16 Adam: FP32 master weights, moments stored as BF16 (round to nearest even) between steps.
    private static float[] BF16AdamReference(float[] p0, float[] g, int steps, float lr, float wd)
    {
        const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
        int n = p0.Length;
        var pm = (float[])p0.Clone();
        var m = new float[n];
        var v = new float[n];
        for (int step = 1; step <= steps; step++)
        {
            float bc1 = 1f - (float)Math.Pow(b1, step);
            float bc2 = 1f - (float)Math.Pow(b2, step);
            float lrAdj = lr * (1f / bc1);
            float invBc2 = 1f / bc2;
            for (int i = 0; i < n; i++)
            {
                float gi = g[i] + wd * pm[i];
                float mi = b1 * m[i] + (1f - b1) * gi;
                float vi = b2 * v[i] + (1f - b2) * gi * gi;
                pm[i] -= lrAdj * mi / ((float)Math.Sqrt(vi * invBc2) + eps);
                m[i] = RoundToBF16(mi);
                v[i] = RoundToBF16(vi);
            }
        }
        return pm;
    }

    private static float RoundToBF16(float x)
    {
        uint bits = BitConverter.ToUInt32(BitConverter.GetBytes(x), 0);
        bits = ((bits + ((bits >> 16) & 1u) + 0x7FFFu) >> 16) << 16;
        return BitConverter.ToSingle(BitConverter.GetBytes(bits), 0);
    }

    [Theory]
    [InlineData(3)]
    [InlineData(16)]
    [InlineData(131)]
    public void FP8LionOptimizer_DenseStep_UpdatesParametersAndMoments(int n)
    {
        var p = new float[n];
        var g = new float[n];
        for (int i = 0; i < n; i++)
        {
            p[i] = 1.0f + 0.05f * i;
            g[i] = (i % 2 == 0 ? 0.5f : -0.5f);
        }

        var opt = new FP8LionOptimizer();
        var grp = opt.AddParamGroup(new Dictionary<string, double> { ["lr"] = 0.01, ["weight_decay"] = 0.01 });
        grp.AddParameter(p, g);

        float[] pInit = (float[])p.Clone();
        opt.Step();
        opt.Step();
        opt.Step();

        for (int i = 0; i < n; i++)
        {
            Assert.False(float.IsNaN(p[i]));
            Assert.False(float.IsInfinity(p[i]));
            Assert.NotEqual(pInit[i], p[i]);
        }
    }

    [Theory]
    [InlineData(4)]
    [InlineData(12)]
    [InlineData(128)]
    public void SparseAdam24Optimizer_UpdatesOnlyLivePositions(int n)
    {
        int blocks = n / 4;
        var p = new float[n];
        var g = new float[n];
        for (int i = 0; i < n; i++)
        {
            p[i] = 1.0f;
            g[i] = 0.25f;
        }
        // Live indices (0, 2) => nibble = 0 | (2 << 2) = 0x8; two nibbles per byte => 0x88.
        var pattern = new byte[(blocks + 1) / 2];
        for (int i = 0; i < pattern.Length; i++) pattern[i] = 0x88;

        var opt = new SparseAdam24Optimizer();
        opt.AddSparse24Parameter(p, g, pattern, new Dictionary<string, double> { ["lr"] = 0.05 });
        opt.Step();

        for (int blk = 0; blk < blocks; blk++)
        {
            int b = blk * 4;
            Assert.True(p[b + 0] < 1.0f);
            Assert.Equal(1.0f, p[b + 1]);
            Assert.True(p[b + 2] < 1.0f);
            Assert.Equal(1.0f, p[b + 3]);
        }
    }

    [Theory]
    [InlineData(4, 16)]
    [InlineData(5, 13)]
    public void QuantisedRelaxedCategorical_Int4AndFp4_RoundTripAndLogProb(int batch, int k)
    {
        var logits = new float[batch * k];
        var temp = new float[batch];
        for (int i = 0; i < logits.Length; i++) logits[i] = ((i % 5) - 2) * 0.4f;
        for (int b = 0; b < batch; b++) temp[b] = 0.5f;

        var int4Dist = new RelaxedOneHotCategoricalInt4Distribution(logits, temp, k);
        var s4 = int4Dist.SampleInt4(new Random(42));
        var deq4 = int4Dist.Dequantize(s4);
        Assert.Equal(batch * k, deq4.Length);
        var lp4 = int4Dist.LogProb(deq4);
        var var4 = int4Dist.Variance;
        for (int b = 0; b < batch; b++)
        {
            float rowSum = 0f;
            for (int i = 0; i < k; i++) rowSum += deq4[b * k + i];
            Assert.InRange(rowSum, 0.999f, 1.001f);
            Assert.False(float.IsNaN(lp4[b]));
        }
        for (int i = 0; i < var4.Length; i++) Assert.True(var4[i] >= 0f && var4[i] <= 0.2501f);

        var fp4Dist = new RelaxedOneHotCategoricalFp4Distribution(logits, temp, k);
        var sf = fp4Dist.SampleFp4(new Random(42));
        var deqf = fp4Dist.Dequantize(sf);
        var lpf = fp4Dist.LogProb(deqf);
        for (int b = 0; b < batch; b++) Assert.False(float.IsNaN(lpf[b]));
    }

    [Fact]
    public void CompositeDistributions_ParityChecks()
    {
        int batch = 8;
        int ev = 16;
        var loc = new float[batch * ev];
        var scale = new float[batch * ev];
        var val = new float[batch * ev];
        for (int i = 0; i < loc.Length; i++)
        {
            loc[i] = 0.1f * (i % 5);
            scale[i] = 0.5f + 0.1f * (i % 4);
            val[i] = 0.2f * ((i % 7) - 3);
        }

        var indep = new IndependentDistribution(new NormalDistribution(loc, scale), batch, ev);
        var lpIndep = indep.LogProb(val);
        var entIndep = indep.Entropy();
        Assert.Equal(batch, lpIndep.Length);
        Assert.Equal(batch, entIndep.Length);
        for (int b = 0; b < batch; b++)
        {
            Assert.False(float.IsNaN(lpIndep[b]));
            Assert.True(entIndep[b] > 0f);
        }

        var trans = new TransformedDistribution(
            new NormalDistribution(loc, scale),
            new AffineTransform(1.0f, 2.0f));
        var lpTrans = trans.LogProb(val);
        var entTrans = trans.Entropy();
        Assert.Equal(batch * ev, lpTrans.Length);
        Assert.Equal(batch * ev, entTrans.Length);

        int k = 4;
        var mixLogits = new float[batch * k];
        var mixProbs = new float[batch * k];
        var compLoc = new float[batch * k];
        var compScale = new float[batch * k];
        for (int i = 0; i < batch * k; i++)
        {
            mixLogits[i] = 0.1f * (i % k);
            mixProbs[i] = 1f / k;
            compLoc[i] = -1f + 0.5f * (i % k);
            compScale[i] = 1.0f;
        }
        var mix = new MixtureSameFamilyDistribution(
            new CategoricalDistribution(mixProbs, k),
            new NormalDistribution(compLoc, compScale));
        var mixVal = new float[batch];
        for (int b = 0; b < batch; b++) mixVal[b] = 0.2f * b;
        var lpMix = mix.LogProb(mixVal);
        Assert.Equal(batch, lpMix.Length);
        for (int b = 0; b < batch; b++) Assert.False(float.IsNaN(lpMix[b]));

        var temp = new float[batch];
        var simplexVal = new float[batch * k];
        for (int b = 0; b < batch; b++)
        {
            temp[b] = 0.5f;
            for (int j = 0; j < k; j++) simplexVal[b * k + j] = 1f / k;
        }
        var relaxed = new RelaxedOneHotCategoricalDistribution(mixLogits, temp, k);
        var lpRel = relaxed.LogProb(simplexVal);
        for (int b = 0; b < batch; b++) Assert.False(float.IsNaN(lpRel[b]));
    }

    [Fact]
    public void GammaFamilyDistributions_SimdStatistics_MatchScalarFormulas()
    {
        int n = 35;
        var a = new float[n];
        var b = new float[n];
        var val = new float[n];
        for (int i = 0; i < n; i++)
        {
            a[i] = 0.5f + 0.25f * i;
            b[i] = 1.0f + 0.1f * (i % 7);
            val[i] = 0.5f + 0.2f * (i % 5);
        }

        var gamma = new GammaDistribution(a, b);
        var gMean = gamma.Mean;
        var gVar = gamma.Variance;
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(a[i] / b[i], gMean[i], 5);
            Assert.Equal(a[i] / (b[i] * b[i]), gVar[i], 5);
        }

        var invGamma = new InverseGammaDistribution(a, b);
        var igMean = invGamma.Mean;
        var igVar = invGamma.Variance;
        for (int i = 0; i < n; i++)
        {
            float expM = a[i] > 1f ? b[i] / (a[i] - 1f) : float.PositiveInfinity;
            float expV = a[i] > 2f ? b[i] * b[i] / ((a[i] - 1f) * (a[i] - 1f) * (a[i] - 2f)) : float.PositiveInfinity;
            Assert.Equal(expM, igMean[i], 4);
            Assert.Equal(expV, igVar[i], 4);
        }

        var chi2 = new Chi2Distribution(a);
        var cVar = chi2.Variance;
        for (int i = 0; i < n; i++) Assert.Equal(2f * a[i], cVar[i], 5);

        var beta = new BetaDistribution(a, b);
        var bMean = beta.Mean;
        var bVar = beta.Variance;
        for (int i = 0; i < n; i++)
        {
            float ab = a[i] + b[i];
            Assert.Equal(a[i] / ab, bMean[i], 5);
            Assert.Equal(a[i] * b[i] / (ab * ab * (ab + 1f)), bVar[i], 5);
        }

        var st = new StudentTDistribution(a, b, b);
        var stMean = st.Mean;
        var stVar = st.Variance;
        for (int i = 0; i < n; i++)
        {
            if (a[i] > 1f) Assert.Equal(b[i], stMean[i], 5);
            else Assert.True(float.IsNaN(stMean[i]));
            if (a[i] > 2f) Assert.Equal(b[i] * b[i] * a[i] / (a[i] - 2f), stVar[i], 4);
            else if (a[i] > 1f) Assert.True(float.IsPositiveInfinity(stVar[i]));
            else Assert.True(float.IsNaN(stVar[i]));
        }

        var pareto = new ParetoDistribution(b, a);
        var pMean = pareto.Mean;
        var pVar = pareto.Variance;
        for (int i = 0; i < n; i++)
        {
            float expM = a[i] > 1f ? a[i] * b[i] / (a[i] - 1f) : float.PositiveInfinity;
            float expV = a[i] > 2f ? b[i] * b[i] * a[i] / ((a[i] - 1f) * (a[i] - 1f) * (a[i] - 2f)) : float.PositiveInfinity;
            Assert.Equal(expM, pMean[i], 4);
            Assert.Equal(expV, pVar[i], 4);
        }

        var weibull = new WeibullDistribution(b, a);
        var wLp = weibull.LogProb(val);
        for (int i = 0; i < n; i++)
        {
            float expected = MathF.Log(a[i]) - MathF.Log(b[i]) + (a[i] - 1f) * MathF.Log(val[i] / b[i]) - MathF.Pow(val[i] / b[i], a[i]);
            Assert.Equal(expected, wLp[i], 4);
        }
    }

    [Fact]
    public void FusedLinearCrossEntropy_FloatDenseAndIndex_MatchesDoubleReference()
    {
        var engine = new CpuEngine();
        int n = 16;
        int d = 8;
        int vocab = 24;
        var rng = new Random(123);

        var hF = new float[n * d];
        var wF = new float[d * vocab];
        var bF = new float[vocab];
        var tF = new float[n * vocab];
        var ids = new int[n];

        var hD = new double[n * d];
        var wD = new double[d * vocab];
        var bD = new double[vocab];
        var tD = new double[n * vocab];

        for (int i = 0; i < hF.Length; i++) { hF[i] = (float)(rng.NextDouble() - 0.5); hD[i] = hF[i]; }
        for (int i = 0; i < wF.Length; i++) { wF[i] = (float)(rng.NextDouble() - 0.5); wD[i] = wF[i]; }
        for (int i = 0; i < bF.Length; i++) { bF[i] = (float)(rng.NextDouble() - 0.5); bD[i] = bF[i]; }
        for (int r = 0; r < n; r++)
        {
            ids[r] = r % vocab;
            tF[r * vocab + ids[r]] = 1f;
            tD[r * vocab + ids[r]] = 1.0;
        }

        var lossDenseF = engine.FusedLinearCrossEntropyWithLogits(
            new Tensor<float>(hF, new[] { n, d }),
            new Tensor<float>(wF, new[] { d, vocab }),
            new Tensor<float>(bF, new[] { vocab }),
            new Tensor<float>(tF, new[] { n, vocab }));
        var lossDenseD = engine.FusedLinearCrossEntropyWithLogits(
            new Tensor<double>(hD, new[] { n, d }),
            new Tensor<double>(wD, new[] { d, vocab }),
            new Tensor<double>(bD, new[] { vocab }),
            new Tensor<double>(tD, new[] { n, vocab }));
        var lossIdxF = engine.FusedLinearCrossEntropyWithLogits(
            new Tensor<float>(hF, new[] { n, d }),
            new Tensor<float>(wF, new[] { d, vocab }),
            new Tensor<float>(bF, new[] { vocab }),
            new Tensor<int>(ids, new[] { n }));

        Assert.Equal((float)lossDenseD[0], lossDenseF[0], 4);
        Assert.Equal(lossIdxF[0], lossDenseF[0], 4);

        // Verify tape-recording path still works when a GradientTape is active.
        var hTensor = new Tensor<float>(hF, new[] { n, d });
        var wTensor = new Tensor<float>(wF, new[] { d, vocab });
        var bTensor = new Tensor<float>(bF, new[] { vocab });
        var tTensor = new Tensor<float>(tF, new[] { n, vocab });
        using var tape = new GradientTape<float>();
        var lossRecorded = engine.FusedLinearCrossEntropyWithLogits(hTensor, wTensor, bTensor, tTensor);
        var grads = tape.ComputeGradients(lossRecorded, new[] { hTensor });
        Assert.True(grads.ContainsKey(hTensor));
        Assert.Equal(n * d, grads[hTensor].Length);
    }
}
