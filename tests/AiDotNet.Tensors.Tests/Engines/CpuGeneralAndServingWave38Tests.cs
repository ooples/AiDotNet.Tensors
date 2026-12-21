using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Distributions;
using AiDotNet.Tensors.Distributions.Transforms;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave38Tests
{
    private static void PoisonPools()
    {
        int[] sizes = { 64, 256, 1024 };
        var fl = new List<float[]>();
        var dl = new List<double[]>();
        foreach (int s in sizes)
        {
            var f = ArrayPool<float>.Shared.Rent(s);
            f.AsSpan().Fill(float.NaN);
            fl.Add(f);
            var d = ArrayPool<double>.Shared.Rent(s);
            d.AsSpan().Fill(double.NaN);
            dl.Add(d);
        }
        foreach (var f in fl) ArrayPool<float>.Shared.Return(f);
        foreach (var d in dl) ArrayPool<double>.Shared.Return(d);
    }

    [Theory]
    [InlineData(FusedActivationType.PReLU)]
    [InlineData(FusedActivationType.Softmax)]
    [InlineData(FusedActivationType.SphericalSoftmax)]
    [InlineData(FusedActivationType.TaylorSoftmax)]
    [InlineData(FusedActivationType.Squash)]
    [InlineData(FusedActivationType.Sparsemax)]
    public void RowwiseFusedActivations_Float_And_Double_Parity(FusedActivationType act)
    {
        PoisonPools();
        var rng = new Random(3801 + (int)act);
        int m = 11, n = 35, ldc = 38;
        var cF = new float[m * ldc]; var cD = new double[m * ldc];
        for (int i = 0; i < cF.Length; i++) { float v = (float)(rng.NextDouble() * 4.0 - 2.0); cF[i] = v; cD[i] = v; }
        var slope = new float[n];
        for (int j = 0; j < n; j++) slope[j] = 0.1f + 0.01f * j;
        var p = new FusedActivationParams { PReluSlope = slope };

        RowwiseFusedActivations.ApplyFloat(cF, ldc, m, n, act, p);
        RowwiseFusedActivations.ApplyDouble(cD, ldc, m, n, act, p);

        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                Assert.False(float.IsNaN(cF[i * ldc + j]));
                Assert.True(Math.Abs(cF[i * ldc + j] - cD[i * ldc + j]) < 1e-4, $"{act} mismatch at ({i},{j})");
            }
    }

    [Fact]
    public void ITransform_Affine_Exp_Power_Compose_Parity()
    {
        var rng = new Random(3802);
        int n = 131;
        var x = new float[n];
        for (int i = 0; i < n; i++) x[i] = (float)(0.2 + rng.NextDouble() * 3.0);

        var aff = new AffineTransform(1.5f, 2.5f);
        var ay = aff.Forward(x);
        var ax = aff.Inverse(ay);
        var al = aff.LogAbsDetJacobian(x, ay);
        for (int i = 0; i < n; i++)
        {
            Assert.True(Math.Abs(ay[i] - (1.5f + 2.5f * x[i])) < 1e-5f);
            Assert.True(Math.Abs(ax[i] - x[i]) < 1e-5f);
            Assert.True(Math.Abs(al[i] - MathF.Log(2.5f)) < 1e-5f);
        }

        var p2 = new PowerTransform(2f);
        var p2y = p2.Forward(x);
        var p2x = p2.Inverse(p2y);
        var ph = new PowerTransform(0.5f);
        var phy = ph.Forward(x);
        var phx = ph.Inverse(phy);
        for (int i = 0; i < n; i++)
        {
            Assert.True(Math.Abs(p2y[i] - x[i] * x[i]) < 1e-4f);
            Assert.True(Math.Abs(p2x[i] - x[i]) < 1e-4f);
            Assert.True(Math.Abs(phy[i] - MathF.Sqrt(x[i])) < 1e-5f);
            Assert.True(Math.Abs(phx[i] - x[i]) < 1e-4f);
        }

        var comp = new ComposeTransform(aff, p2);
        var cl = comp.LogAbsDetJacobian(x, comp.Forward(x));
        for (int i = 0; i < n; i++)
        {
            float expected = MathF.Log(2.5f) + MathF.Log(2f) + MathF.Log(ay[i]);
            Assert.True(Math.Abs(cl[i] - expected) < 1e-4f);
        }
    }

    [Fact]
    public void AdditionalFlowTransforms_Maf_And_NeuralSpline_Parity()
    {
        var rng = new Random(3803);
        int batch = 16, d = 8;
        var x = new float[batch * d];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var maf = new MaskedAutoregressiveFlowTransform(d, (idx, pref) =>
        {
            float sum = 0f;
            for (int k = 0; k < pref.Length; k++) sum += pref[k] * 0.1f;
            return (sum, 0.05f * idx);
        });
        var my = maf.Forward(x);
        var mx = maf.Inverse(my);
        for (int i = 0; i < x.Length; i++) Assert.True(Math.Abs(mx[i] - x[i]) < 1e-4f);

        int bins = 8;
        var widths = new float[batch * bins];
        var heights = new float[batch * bins];
        var derivs = new float[batch * (bins + 1)];
        for (int b = 0; b < batch; b++)
        {
            for (int k = 0; k < bins; k++) { widths[b * bins + k] = 4f / bins; heights[b * bins + k] = 4f / bins; }
            for (int k = 0; k <= bins; k++) derivs[b * (bins + 1) + k] = 1f + 0.1f * (k % 3);
        }
        var nsf = new NeuralSplineFlowTransform(-2f, 2f, bins, widths, heights, derivs, d);
        var ny = nsf.Forward(x);
        var nx = nsf.Inverse(ny);
        var nldj = nsf.LogAbsDetJacobian(x, ny);
        for (int i = 0; i < x.Length; i++)
        {
            Assert.True(Math.Abs(nx[i] - x[i]) < 1e-3f);
            Assert.False(float.IsNaN(nldj[i]));
        }
    }

    [Fact]
    public void Distributions_LocationScale_Discrete_AdditionalContinuous_Parity()
    {
        var rng = new Random(3804);
        int n = 131;
        var loc = new float[n]; var scale = new float[n]; var val = new float[n];
        var probs = new float[n]; var df1 = new float[n]; var df2 = new float[n];
        for (int i = 0; i < n; i++)
        {
            loc[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            scale[i] = (float)(0.2 + rng.NextDouble() * 2.0);
            val[i] = (float)(0.1 + rng.NextDouble() * 3.0);
            probs[i] = (float)(0.05 + rng.NextDouble() * 0.9);
            df1[i] = (float)(2.0 + rng.NextDouble() * 10.0);
            df2[i] = (float)(5.0 + rng.NextDouble() * 10.0);
        }

        var hn = new HalfNormalDistribution(scale);
        var hnM = hn.Mean; var hnV = hn.Variance;
        var cauchy = new CauchyDistribution(loc, scale);
        var cLp = cauchy.LogProb(val);
        var hc = new HalfCauchyDistribution(scale);
        var hcLp = hc.LogProb(val);
        var lap = new LaplaceDistribution(loc, scale);
        var lapV = lap.Variance;
        var bern = new BernoulliDistribution(probs);
        var bernV = bern.Variance;
        var fDist = new FisherSnedecorDistribution(df1, df2);
        var fM = fDist.Mean; var fV = fDist.Variance;

        for (int i = 0; i < n; i++)
        {
            Assert.True(Math.Abs(hnM[i] - scale[i] * 0.79788456080f) < 1e-5f);
            Assert.True(Math.Abs(hnV[i] - scale[i] * scale[i] * 0.36338022763f) < 1e-5f);
            float zc = (val[i] - loc[i]) / scale[i];
            Assert.True(Math.Abs(cLp[i] - (-MathF.Log(MathF.PI) - MathF.Log(scale[i]) - MathF.Log(1f + zc * zc))) < 1e-4f);
            float zhc = val[i] / scale[i];
            Assert.True(Math.Abs(hcLp[i] - (MathF.Log(2f / MathF.PI) - MathF.Log(scale[i]) - MathF.Log(1f + zhc * zhc))) < 1e-4f);
            Assert.True(Math.Abs(lapV[i] - 2f * scale[i] * scale[i]) < 1e-5f);
            Assert.True(Math.Abs(bernV[i] - probs[i] * (1f - probs[i])) < 1e-5f);
            Assert.True(Math.Abs(fM[i] - df2[i] / (df2[i] - 2f)) < 1e-5f);
            float expFv = 2f * df2[i] * df2[i] * (df1[i] + df2[i] - 2f) / (df1[i] * (df2[i] - 2f) * (df2[i] - 2f) * (df2[i] - 4f));
            Assert.True(Math.Abs(fV[i] - expFv) < 1e-4f);
        }
    }
}
