using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Distributions;
using AiDotNet.Tensors.Distributions.Constraints;
using AiDotNet.Tensors.Engines.Optimization.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave40Tests
{
    [Theory]
    [InlineData(31)]
    [InlineData(64)]
    [InlineData(517)]
    public void QuantizationHelpers_Int4_Int1_Int2_NF4_Fp4_AndFakeQuant_RoundTrip(int n)
    {
        var rng = new Random(42);
        var src = new float[n];
        for (int i = 0; i < n; i++) src[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

        // Int4
        var p4 = new PackedInt4[(n + 1) / 2];
        var s4 = QuantizationHelpers.QuantizeInt4(src, p4, 32);
        var d4 = new float[n];
        QuantizationHelpers.DequantizeInt4(p4, s4, d4);
        var fq4 = new float[n];
        QuantizationHelpers.FakeQuantizeInt4(src, fq4, 32);
        for (int i = 0; i < n; i++) Assert.Equal(d4[i], fq4[i]);

        // Int1
        var p1 = new PackedInt1[(n + 7) / 8];
        var s1 = QuantizationHelpers.QuantizeInt1(src, p1, 32);
        var d1 = new float[n];
        QuantizationHelpers.DequantizeInt1(p1, s1, d1);
        var fq1 = new float[n];
        QuantizationHelpers.FakeQuantizeInt1(src, fq1, 32);
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(d1[i], fq1[i]);
            if (src[i] > 0f) Assert.True(d1[i] >= 0f);
            else if (src[i] < 0f) Assert.True(d1[i] <= 0f);
        }

        // Int2
        var p2 = new PackedInt2[(n + 3) / 4];
        var s2 = QuantizationHelpers.QuantizeInt2(src, p2, 16);
        var d2 = new float[n];
        QuantizationHelpers.DequantizeInt2(p2, s2, d2);
        for (int i = 0; i < n; i++) Assert.False(float.IsNaN(d2[i]));

        // NF4
        var pnf4 = new PackedInt4[(n + 1) / 2];
        var snf4 = QuantizationHelpers.QuantizeNF4(src, pnf4, 64);
        var dnf4 = new float[n];
        QuantizationHelpers.DequantizeNF4(pnf4, snf4, dnf4);
        var fqnf4 = new float[n];
        QuantizationHelpers.FakeQuantizeNF4(src, fqnf4, 64);
        for (int i = 0; i < n; i++) Assert.Equal(dnf4[i], fqnf4[i]);

        // FP4
        var pfp4 = new PackedInt4[(n + 1) / 2];
        var sfp4 = QuantizationHelpers.QuantizeFp4(src, pfp4, 32);
        var dfp4 = new float[n];
        QuantizationHelpers.DequantizeFp4(pfp4, sfp4, dfp4);
        for (int i = 0; i < n; i++) Assert.False(float.IsNaN(dfp4[i]));
    }

    [Theory]
    [InlineData(17)]
    [InlineData(256)]
    [InlineData(1031)]
    public void HelpersQuantization_Int8AndError_MatchesScalarReference(int n)
    {
        var rng = new Random(99);
        var data = new float[n];
        for (int i = 0; i < n; i++) data[i] = (float)(rng.NextDouble() * 6.0 - 3.0);

        var t = new Tensor<float>(data, new[] { n });
        var qpSym = QuantizationParams.FromTensor(t, QuantizationMode.Symmetric);
        var qSym = Quantization.QuantizeInt8(t, qpSym);
        var dqSym = Quantization.DequantizeInt8(qSym, qpSym);
        double mse = Quantization.ComputeQuantizationError(t, dqSym);
        Assert.True(mse >= 0.0 && mse < 0.01);

        var qpAsym = QuantizationParams.FromTensor(t, QuantizationMode.Asymmetric);
        var qAsym = Quantization.QuantizeInt8(t, qpAsym);
        var dqAsym = Quantization.DequantizeInt8(qAsym, qpAsym);
        var dqSpan = dqAsym.AsSpan();
        var qSpan = qAsym.AsSpan();
        for (int i = 0; i < n; i++)
        {
            float expected = (qSpan[i] - qpAsym.ZeroPoint) * qpAsym.Scale;
            Assert.Equal(expected, dqSpan[i], 5);
        }
    }

    [Fact]
    public void StreamingStoreCodec_Bf16AndInt8_RoundTripsWithSpecialValues()
    {
        int n = 135;
        var src = new float[n];
        var rng = new Random(13);
        for (int i = 0; i < n; i++) src[i] = (float)(rng.NextDouble() * 10.0 - 5.0);
        src[3] = float.PositiveInfinity;
        src[4] = float.NegativeInfinity;
        src[5] = float.NaN;
        src[19] = 0f;

        var bf16 = new byte[n * StreamingStoreCodec.Bf16ElementSize];
        StreamingStoreCodec.EncodeFloat(src, bf16, stochastic: false);
        var dec = new float[n];
        StreamingStoreCodec.DecodeFloat(bf16, dec);

        Assert.True(float.IsPositiveInfinity(dec[3]));
        Assert.True(float.IsNegativeInfinity(dec[4]));
        Assert.True(float.IsNaN(dec[5]));
        Assert.Equal(0f, dec[19]);
        for (int i = 0; i < n; i++)
        {
            if (float.IsNaN(src[i]) || float.IsInfinity(src[i])) continue;
            Assert.InRange(MathF.Abs(src[i] - dec[i]), 0f, MathF.Max(1e-2f, MathF.Abs(src[i]) * 0.01f));
        }

        int rows = 4, cols = 65;
        var mat = new float[rows * cols];
        for (int i = 0; i < mat.Length; i++) mat[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
        var enc8 = new byte[StreamingStoreCodec.Int8BufferBytes(mat.Length, rows)];
        StreamingStoreCodec.EncodeInt8Float(mat, enc8, rows);
        var dec8 = new float[mat.Length];
        StreamingStoreCodec.DecodeInt8Float(enc8, dec8);
        for (int i = 0; i < mat.Length; i++)
            Assert.InRange(MathF.Abs(mat[i] - dec8[i]), 0f, 0.05f);
    }

    [Fact]
    public void Constraints_SimdChecks_MatchScalarSemantics()
    {
        var vals = new float[37];
        for (int i = 0; i < vals.Length; i++) vals[i] = (i - 10) * 0.1f;
        vals[36] = float.NaN;

        var pos = PositiveConstraint.Instance.Check(vals);
        var nonNeg = NonNegativeConstraint.Instance.Check(vals);
        var unit = UnitIntervalConstraint.Instance.Check(vals);
        var interval = new IntervalConstraint(-0.5f, 1.5f).Check(vals);

        for (int i = 0; i < vals.Length; i++)
        {
            Assert.Equal(vals[i] > 0f, pos[i]);
            Assert.Equal(vals[i] >= 0f, nonNeg[i]);
            Assert.Equal(vals[i] > 0f && vals[i] < 1f, unit[i]);
            Assert.Equal(vals[i] >= -0.5f && vals[i] <= 1.5f, interval[i]);
        }

        int ev = 18;
        var simplex = new float[3 * ev];
        for (int j = 0; j < ev; j++)
        {
            simplex[j] = 1f / ev;
            simplex[ev + j] = 1f / ev;
            simplex[2 * ev + j] = 2f / ev;
        }
        simplex[ev + 5] = -0.1f;
        var simpOk = new SimplexConstraint(ev).Check(simplex);
        Assert.True(simpOk[0]);
        Assert.False(simpOk[1]);
        Assert.False(simpOk[2]);
    }

    [Fact]
    public void NormalDistribution_AndOptimizers_ParityChecks()
    {
        int n = 67;
        var loc = new float[n];
        var scale = new float[n];
        var val = new float[n];
        for (int i = 0; i < n; i++)
        {
            loc[i] = i * 0.05f;
            scale[i] = 0.5f + 0.05f * (i % 9);
            val[i] = loc[i] + 0.1f;
        }
        var norm = new NormalDistribution(loc, scale);
        var v = norm.Variance;
        var lp = norm.LogProb(val);
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(scale[i] * scale[i], v[i], 5);
            Assert.False(float.IsNaN(lp[i]));
        }

        // SgdOptimizer with momentum + dampening
        var p = new float[131];
        var g = new float[131];
        for (int i = 0; i < p.Length; i++) { p[i] = 1f; g[i] = 0.2f; }
        var sgd = new SgdOptimizer();
        sgd.AddParamGroup(new Dictionary<string, double> { ["lr"] = 0.1, ["momentum"] = 0.9, ["dampening"] = 0.2 }).AddParameter(p, g);
        sgd.Step();
        sgd.Step();
        for (int i = 0; i < p.Length; i++) Assert.True(p[i] < 1f && !float.IsNaN(p[i]));
    }
}
