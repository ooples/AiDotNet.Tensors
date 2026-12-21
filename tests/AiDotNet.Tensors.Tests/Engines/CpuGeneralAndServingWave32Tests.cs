using System;
using System.Buffers;
using AiDotNet.Tensors.Distributions;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave32Tests
{
    private static void PoisonPools()
    {
        var f = ArrayPool<float>.Shared.Rent(4096);
        f.AsSpan().Fill(float.NaN);
        ArrayPool<float>.Shared.Return(f);

        var d = ArrayPool<double>.Shared.Rent(4096);
        d.AsSpan().Fill(double.NaN);
        ArrayPool<double>.Shared.Return(d);

        var iArr = ArrayPool<int>.Shared.Rent(4096);
        iArr.AsSpan().Fill(-999999);
        ArrayPool<int>.Shared.Return(iArr);
    }

    [Theory]
    [InlineData(GatedDeltaRule.Standard)]
    [InlineData(GatedDeltaRule.ScaledKeys)]
    public void GatedDeltaNetStep_FloatAndDouble_Parity(GatedDeltaRule rule)
    {
        var engine = new CpuEngine();
        var rng = new Random(321);
        int rows = 4, dv = 16, dk = 12;

        var sfArr = new float[rows * dv * dk];
        var sdArr = new double[rows * dv * dk];
        for (int i = 0; i < sfArr.Length; i++) { sdArr[i] = rng.NextDouble() * 0.4 - 0.2; sfArr[i] = (float)sdArr[i]; }

        var qfArr = new float[rows * dk]; var qdArr = new double[rows * dk];
        var kfArr = new float[rows * dk]; var kdArr = new double[rows * dk];
        for (int i = 0; i < qfArr.Length; i++)
        {
            qdArr[i] = rng.NextDouble() * 0.6 - 0.3; qfArr[i] = (float)qdArr[i];
            kdArr[i] = rng.NextDouble() * 0.6 - 0.3; kfArr[i] = (float)kdArr[i];
        }

        var vfArr = new float[rows * dv]; var vdArr = new double[rows * dv];
        for (int i = 0; i < vfArr.Length; i++) { vdArr[i] = rng.NextDouble() * 0.6 - 0.3; vfArr[i] = (float)vdArr[i]; }

        var afArr = new float[rows]; var adArr = new double[rows];
        var bfArr = new float[rows]; var bdArr = new double[rows];
        for (int i = 0; i < rows; i++)
        {
            adArr[i] = 0.7 + rng.NextDouble() * 0.25; afArr[i] = (float)adArr[i];
            bdArr[i] = 0.2 + rng.NextDouble() * 0.5; bfArr[i] = (float)bdArr[i];
        }

        var sf = new Tensor<float>(sfArr, new[] { rows, dv, dk });
        var sd = new Tensor<double>(sdArr, new[] { rows, dv, dk });
        var qf = new Tensor<float>(qfArr, new[] { rows, dk });
        var qd = new Tensor<double>(qdArr, new[] { rows, dk });
        var kf = new Tensor<float>(kfArr, new[] { rows, dk });
        var kd = new Tensor<double>(kdArr, new[] { rows, dk });
        var vf = new Tensor<float>(vfArr, new[] { rows, dv });
        var vd = new Tensor<double>(vdArr, new[] { rows, dv });
        var af = new Tensor<float>(afArr, new[] { rows });
        var ad = new Tensor<double>(adArr, new[] { rows });
        var bf = new Tensor<float>(bfArr, new[] { rows });
        var bd = new Tensor<double>(bdArr, new[] { rows });

        var of = engine.GatedDeltaNetStep(sf, qf, kf, vf, af, bf, rule);
        var od = engine.GatedDeltaNetStep(sd, qd, kd, vd, ad, bd, rule);

        for (int i = 0; i < of.Length; i++)
            Assert.True(Math.Abs(of.AsSpan()[i] - od.AsSpan()[i]) < 1e-5, $"Output mismatch at {i}");
        for (int i = 0; i < sf.Length; i++)
            Assert.True(Math.Abs(sf.AsSpan()[i] - sd.AsSpan()[i]) < 1e-5, $"State mismatch at {i}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void CholeskyDecomposition_FloatAndDouble_UnblockedAndBlocked_Parity(bool upper)
    {
        PoisonPools();
        var rng = new Random(322);
        foreach (int n in new[] { 16, 132 })
        {
            var a = new double[n * n];
            for (int i = 0; i < a.Length; i++) a[i] = rng.NextDouble() * 0.2 - 0.1;
            var spdD = new double[n * n];
            var spdF = new float[n * n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++)
                {
                    double s = i == j ? 4.0 : 0.0;
                    for (int k = 0; k < n; k++) s += a[i * n + k] * a[j * n + k];
                    spdD[i * n + j] = s;
                    spdF[i * n + j] = (float)s;
                }

            var (facF, infoF) = CholeskyDecomposition.Compute(new Tensor<float>(spdF, new[] { n, n }), upper);
            var (facD, infoD) = CholeskyDecomposition.Compute(new Tensor<double>(spdD, new[] { n, n }), upper);
            Assert.Equal(0, infoF.AsSpan()[0]);
            Assert.Equal(0, infoD.AsSpan()[0]);
            for (int i = 0; i < n * n; i++)
                Assert.True(Math.Abs(facF.AsSpan()[i] - facD.AsSpan()[i]) < 1e-3, $"Cholesky mismatch n={n} at {i}");
        }
    }

    [Fact]
    public void EighDecomposition_Pooled_FloatAndDouble_Parity()
    {
        PoisonPools();
        int batch = 2, n = 12;
        var rng = new Random(323);
        var ad = new double[batch * n * n];
        var af = new float[batch * n * n];
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < n; i++)
                for (int j = i; j < n; j++)
                {
                    double v = rng.NextDouble() * 2.0 - 1.0;
                    ad[b * n * n + i * n + j] = v;
                    ad[b * n * n + j * n + i] = v;
                    af[b * n * n + i * n + j] = (float)v;
                    af[b * n * n + j * n + i] = (float)v;
                }

        var (wf, vf) = EighDecomposition.Compute(new Tensor<float>(af, new[] { batch, n, n }), upper: false);
        var (wd, vd) = EighDecomposition.Compute(new Tensor<double>(ad, new[] { batch, n, n }), upper: false);

        for (int i = 0; i < wf.Length; i++)
        {
            Assert.False(float.IsNaN(wf.AsSpan()[i]));
            Assert.True(Math.Abs(wf.AsSpan()[i] - wd.AsSpan()[i]) < 1e-4);
        }
        // Check A * v = lambda * v for batch 0
        for (int k = 0; k < n; k++)
        {
            double lam = wd.AsSpan()[k];
            for (int r = 0; r < n; r++)
            {
                double av = 0.0;
                for (int c = 0; c < n; c++) av += ad[r * n + c] * vd.AsSpan()[c * n + k];
                Assert.True(Math.Abs(av - lam * vd.AsSpan()[r * n + k]) < 1e-9);
            }
        }
        Assert.Equal(wf.Length, wd.Length);
        Assert.Equal(vf.Length, vd.Length);
    }

    [Fact]
    public void SvdWrapper_PooledFloatAndDouble_Parity()
    {
        PoisonPools();
        int batch = 2, m = 12, n = 8;
        var rng = new Random(324);
        var ad = new double[batch * m * n];
        var af = new float[batch * m * n];
        for (int i = 0; i < ad.Length; i++) { ad[i] = rng.NextDouble() * 2.0 - 1.0; af[i] = (float)ad[i]; }

        var (uf, sf, vhf) = SvdWrapper.Full(new Tensor<float>(af, new[] { batch, m, n }), fullMatrices: false);
        var (ud, sd, vhd) = SvdWrapper.Full(new Tensor<double>(ad, new[] { batch, m, n }), fullMatrices: false);

        for (int i = 0; i < sf.Length; i++)
        {
            Assert.False(float.IsNaN(sf.AsSpan()[i]));
            Assert.True(Math.Abs(sf.AsSpan()[i] - sd.AsSpan()[i]) < 1e-4);
        }

        var (ul, sl, vhl) = SvdWrapper.LowRank(new Tensor<float>(af, new[] { batch, m, n }), rank: 4, q: 0);
        Assert.Equal(new[] { batch, m, 4 }, ul.Shape.ToArray());
        Assert.Equal(new[] { batch, 4 }, sl.Shape.ToArray());
        Assert.Equal(new[] { batch, 4, n }, vhl.Shape.ToArray());
        Assert.Equal(uf.Shape[0], ud.Shape[0]);
        Assert.Equal(vhf.Shape[0], vhd.Shape[0]);
    }

    [Fact]
    public void CsrGraph_PooledAndFromDenseAdjacency_Parity()
    {
        PoisonPools();
        int n = 32;
        var rng = new Random(325);
        var adjF = new float[n * n];
        var adjD = new double[n * n];
        int expectedEdges = 0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                if (i == j || rng.NextDouble() < 0.15)
                {
                    adjF[i * n + j] = 1f;
                    adjD[i * n + j] = 1.0;
                    expectedEdges++;
                }

        var gf = CsrGraph.FromDenseAdjacency(new Tensor<float>(adjF, new[] { n, n }));
        var gd = CsrGraph.FromDenseAdjacency(new Tensor<double>(adjD, new[] { n, n }));
        Assert.NotNull(gf);
        Assert.NotNull(gd);
        if (gf is null || gd is null) return;

        Assert.Equal(expectedEdges, gf.EdgeCount);
        Assert.Equal(gf.RowPointers, gd.RowPointers);
        Assert.Equal(gf.ColumnIndices, gd.ColumnIndices);
        Assert.True(gf.EveryRowHasEdge);

        var direct = new CsrGraph(n, gf.RowPointers, gf.ColumnIndices);
        Assert.Equal(gf.ColumnPointers, direct.ColumnPointers);
        Assert.Equal(gf.TransposeRowIndices, direct.TransposeRowIndices);
    }

    [Fact]
    public void MultivariateDistributions_PooledRSampleLogProbAndDirichletEntropy_Parity()
    {
        PoisonPools();
        int batch = 4, d = 10;
        var rng = new Random(326);
        var loc = new float[batch * d];
        var cov = new float[batch * d * d];
        var val = new float[batch * d];
        for (int b = 0; b < batch; b++)
        {
            for (int i = 0; i < d; i++)
            {
                loc[b * d + i] = (float)(rng.NextDouble() - 0.5);
                val[b * d + i] = loc[b * d + i] + (float)(rng.NextDouble() * 0.2 - 0.1);
            }
            for (int i = 0; i < d; i++)
                for (int j = 0; j < d; j++)
                    cov[b * d * d + i * d + j] = i == j ? 1.5f : 0.05f;
        }

        var mvn = new MultivariateNormalDistribution(loc, cov, d);
        var sample = mvn.RSample(new Random(77));
        var lp = mvn.LogProb(val);
        Assert.Equal(batch * d, sample.Length);
        for (int i = 0; i < sample.Length; i++) Assert.False(float.IsNaN(sample[i]));
        for (int b = 0; b < batch; b++) Assert.True(!float.IsNaN(lp[b]) && lp[b] < 0f);

        var dir = new DirichletDistribution(new float[] { 1.5f, 2.0f, 3.0f, 2.5f, 1.0f, 4.0f }, 3);
        var ent = dir.Entropy();
        Assert.Equal(2, ent.Length);
        for (int b = 0; b < 2; b++) Assert.False(float.IsNaN(ent[b]));
    }
}
