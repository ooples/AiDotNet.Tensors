using System;
using AiDotNet.Tensors.Distributions;
using AiDotNet.Tensors.Distributions.Transforms;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using AiDotNet.Tensors.Manifolds;
using AiDotNet.Tensors.NN.Activations;
using AiDotNet.Tensors.NN.Functional;
using AiDotNet.Tensors.NN.Losses;
using AiDotNet.Tensors.NN.Parametrizations;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests;

/// <summary>
/// Edge cases where a fast path (cached reciprocal, float-width SIMD accumulation, cached
/// parameters, unchecked loads) diverged from the reference arithmetic it replaced.
/// </summary>
public class FastPathEdgeCaseRegressionTests
{
    private static Tensor<float> F(int[] shape, params float[] data) => new Tensor<float>(data, shape);
    private static Tensor<double> D(int[] shape, params double[] data) => new Tensor<double>(data, shape);

    // ---------- Distributions ----------

    [Fact]
    public void Weibull_LogProb_AtFloatMax_StaysFinite()
    {
        var w = new WeibullDistribution(new[] { 1f }, new[] { 1f });
        Assert.Equal(-float.MaxValue, w.LogProb(new[] { float.MaxValue })[0]);
    }

    [Fact]
    public void Cauchy_LogProb_HugeScale_StaysFinite()
    {
        var c = new CauchyDistribution(new[] { 0f }, new[] { 1e38f });
        float lp = c.LogProb(new[] { 2e38f })[0];
        Assert.False(float.IsInfinity(lp));
        Assert.Equal(-90.2524f, lp, 2);
    }

    [Fact]
    public void Affine_Inverse_SubnormalScale_DividesDirectly()
    {
        var t = new AffineTransform(0f, 1e-40f);
        var x = t.Inverse(new[] { 0f, 1e-40f });
        Assert.Equal(0f, x[0]);
        Assert.Equal(1f, x[1], 5);
    }

    [Fact]
    public void Planar_TinyW_ForwardStaysFinite()
    {
        var t = new PlanarFlowTransform(new[] { 0f }, new[] { 1e-20f }, 0f);
        Assert.False(float.IsNaN(t.Forward(new[] { 0f })[0]));
    }

    [Fact]
    public void Planar_InPlaceParameterUpdate_MatchesFreshTransform()
    {
        var t = new PlanarFlowTransform(new[] { 0.3f }, new[] { 1f }, 0.1f);
        t.W[0] = 2f;
        var fresh = new PlanarFlowTransform(new[] { 0.3f }, new[] { 2f }, 0.1f);
        var x = new[] { 0.5f };
        Assert.Equal(fresh.Forward(x)[0], t.Forward(x)[0]);
        Assert.Equal(fresh.LogAbsDetJacobian(x, fresh.Forward(x))[0], t.LogAbsDetJacobian(x, t.Forward(x))[0]);
    }

    [Fact]
    public void Spline_InPlaceParameterUpdate_MatchesFreshTransform()
    {
        var t = new NeuralSplineFlowTransform(0f, 1f, 2, new[] { .5f, .5f }, new[] { .5f, .5f }, new[] { 1f, 1f, 1f }, 1);
        t.Widths[0] = .25f; t.Widths[1] = .75f;
        var fresh = new NeuralSplineFlowTransform(0f, 1f, 2, new[] { .25f, .75f }, new[] { .5f, .5f }, new[] { 1f, 1f, 1f }, 1);
        var x = new[] { .5f };
        Assert.Equal(fresh.Forward(x)[0], t.Forward(x)[0]);
        Assert.Equal(fresh.Inverse(x)[0], t.Inverse(x)[0]);
        Assert.Equal(fresh.LogAbsDetJacobian(x, x)[0], t.LogAbsDetJacobian(x, x)[0]);
    }

    [Fact]
    public void Spline_InputPastLastKnot_IsIdentity()
    {
        var t = new NeuralSplineFlowTransform(0f, 1f, 2, new[] { .9995f, .000001f }, new[] { .5f, .5f }, new[] { 1f, 1f, 1f }, 1);
        var x = new[] { 1f };
        Assert.Equal(1f, t.Forward(x)[0]);
        Assert.Equal(0f, t.LogAbsDetJacobian(x, x)[0]);
    }

    // ---------- Linear algebra ----------

    [Fact]
    public void Lu_SubnormalDiagonal_SolvesExactly()
    {
        var a = D(new[] { 2, 2 }, 1e-310, 0, 0, 1e-310);
        var (lu, piv) = LuDecomposition.Factor(a);
        var x = LuDecomposition.Solve(lu, piv, D(new[] { 2, 1 }, 1e-310, 1e-310));
        Assert.Equal(1.0, x[0, 0], 12);
        Assert.Equal(1.0, x[1, 0], 12);
    }

    [Theory]
    [InlineData(2, 0)]
    [InlineData(0, 2)]
    public void Svd_EmptyFullMatrices_CompletesOrthonormalFactor(int m, int n)
    {
        var (u, _, vh) = SvdWrapper.Full(new Tensor<float>(new[] { m, n }), fullMatrices: true);
        var q = m > 0 ? u : vh;
        int k = Math.Max(m, n);
        for (int i = 0; i < k; i++)
            for (int j = 0; j < k; j++)
            {
                float dot = 0f;
                for (int r = 0; r < k; r++) dot += q[r, i] * q[r, j];
                Assert.Equal(i == j ? 1f : 0f, dot, 5);
            }
    }

    [Fact]
    public void Pinv_SubnormalSingularValue_StaysFinite()
    {
        var a = D(new[] { 2, 2 }, 2e-309, 2e-309, 2e-309, 2e-309);
        var p = LinalgInverses.Pinv(a, 0.5);
        for (int i = 0; i < 4; i++) Assert.False(double.IsInfinity(p.GetFlat(i)));
    }

    [Fact]
    public void Sparse_FromDense_KeepsNaN()
    {
        var s = SparseTensor<float>.FromDense(F(new[] { 1, 2 }, float.NaN, 1f));
        Assert.True(float.IsNaN(s.ToDense()[0, 0]));
    }

    [Fact]
    public void Sparse_ToDense_RejectsOutOfRangeColumn()
    {
        var s = new SparseTensor<float>(1, 1, new[] { 0 }, new[] { 1 }, new[] { 1f });
        Assert.Throws<InvalidOperationException>(() => s.ToDense());
    }

    [Fact]
    public void AlignTo_RankZeroTensor_Unsqueezes()
    {
        var s = new Tensor<float>(Array.Empty<int>());
        Assert.Equal(new[] { 1 }, s.AlignTo("N").Shape.ToArray());
    }

    [Fact]
    public void Poincare_NearbyPoints_HaveNonzeroDistance()
    {
        var m = new PoincareBallManifold<double>(1.0);
        var b = new Vector<double>(new[] { 0.5 });
        var p = new Vector<double>(new[] { 0.5 + Math.Pow(2, -30) });
        Assert.True(m.Distance(b, p) > 0.0);
        Assert.True(Math.Abs(m.LogMap(p, b)[0]) > 0.0);
    }

    // ---------- NN ----------

    [Fact]
    public void Hardshrink_And_Threshold_KeepDoubleThreshold()
    {
        var x = F(new[] { 1 }, 1f);
        Assert.Equal(1f, Activations.Hardshrink(x, 0.99999999)[0]);
        Assert.Equal(1f, Activations.Threshold(x, 0.99999999, -5.0)[0]);
    }

    [Fact]
    public void ReGLU_PropagatesNaN()
    {
        var x = new float[64];
        x[0] = float.NaN;
        for (int i = 32; i < 64; i++) x[i] = 1f;
        x[31] = float.NaN;
        var y = Activations.ReGLU(F(new[] { 1, 64 }, x));
        Assert.True(float.IsNaN(y[0, 0]));
        Assert.True(float.IsNaN(y[0, 31]));
        Assert.Equal(0f, Activations.ReGLU(F(new[] { 1, 2 }, -1f, 1f))[0, 0]);
    }

    [Fact]
    public void Normalize_LargeValuesAndTinyEps_StayFinite()
    {
        var big = new float[32];
        for (int i = 0; i < 32; i++) big[i] = 1e20f;
        var y = Functional.Normalize(F(new[] { 1, 32 }, big));
        Assert.Equal(1f / MathF.Sqrt(32f), y[0, 0], 5);

        Assert.Equal(0f, Functional.Normalize(F(new[] { 1, 1 }, 0f), eps: 1e-40)[0, 0]);
        Assert.Equal(0.0, Functional.Normalize(D(new[] { 1, 1 }, 0.0), eps: 1e-320)[0, 0]);
    }

    [Fact]
    public void SmoothL1_SubnormalBeta_IsZeroForEqualInputs()
    {
        var z = F(new[] { 1 }, 0f);
        Assert.Equal(0f, Losses.SmoothL1Loss(z, z, beta: 1e-40, reduction: LossReduction.None)[0]);
        var zd = D(new[] { 1 }, 0.0);
        Assert.Equal(0.0, Losses.SmoothL1Loss(zd, zd, beta: 1e-320, reduction: LossReduction.None)[0]);
    }

    [Fact]
    public void MultiLabelSoftMargin_ShortWeight_Throws_And_EmptyClasses_Works()
    {
        var x = F(new[] { 1, 2 }, 0f, 0f);
        Assert.Throws<ArgumentException>(() =>
            Losses.MultiLabelSoftMarginLoss(x, x, F(new[] { 1 }, 1f), LossReduction.None));
        var e = new Tensor<float>(new[] { 0, 0 });
        Assert.Equal(0, Losses.MultiLabelSoftMarginLoss(e, e, null, LossReduction.None).Length);
    }

    [Fact]
    public void MarginRanking_PropagatesNaN()
    {
        var a = F(new[] { 1 }, float.NaN);
        var b = F(new[] { 1 }, 0f);
        var y = F(new[] { 1 }, 1f);
        Assert.True(float.IsNaN(Losses.MarginRankingLoss(a, b, y, reduction: LossReduction.None)[0]));
        Assert.True(float.IsNaN(Losses.MarginRankingLoss(a, b, y, reduction: LossReduction.Sum)[0]));
    }

    [Fact]
    public void SpectralNorm_ZeroIterations_IgnoresPooledGarbage()
    {
        var sn = new SpectralNorm<float>(outFeatures: 1, iters: 0);
        var a = sn.Forward(F(new[] { 1, 1 }, 2f))[0, 0];
        var b = sn.Forward(F(new[] { 1, 1 }, 2f))[0, 0];
        Assert.Equal(a, b);
        Assert.False(float.IsNaN(a));
    }

    [Fact]
    public void NF4_SubnormalScale_KeepsZeroAtZero()
    {
        var src = new[] { 1e-40f, 0f };
        var packed = new PackedInt4[1];
        var scale = QuantizationHelpers.QuantizeNF4(src, packed, groupSize: 2);
        var back = new float[2];
        QuantizationHelpers.DequantizeNF4(packed, scale, back);
        Assert.Equal(0f, back[1]);
    }
}
