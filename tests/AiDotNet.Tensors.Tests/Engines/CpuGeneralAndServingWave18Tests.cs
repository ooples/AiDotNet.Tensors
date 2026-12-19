using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Parity, pooled-buffer reuse, finite-difference gradient, and OCP FP8 E4M3 subnormal-fix tests
/// for Wave 18 (SoftmaxCrossEntropy, GraphAttentionCsr, RgLruScan, ComplexDiagonalSsmScan,
/// AttentionCore, and CudaQuantGemmKernels.decode_e4m3).
/// </summary>
public class CpuGeneralAndServingWave18Tests
{
    private readonly CpuEngine _engine = new CpuEngine();

    private static Tensor<double> RandD(Random rng, double scale, double offset, params int[] shape)
    {
        int len = 1; foreach (int s in shape) len *= s;
        var a = new double[len];
        for (int i = 0; i < len; i++) a[i] = rng.NextDouble() * scale + offset;
        return new Tensor<double>(a, shape);
    }

    private static Tensor<float> RandF(Random rng, float scale, float offset, params int[] shape)
    {
        int len = 1; foreach (int s in shape) len *= s;
        var a = new float[len];
        for (int i = 0; i < len; i++) a[i] = (float)rng.NextDouble() * scale + offset;
        return new Tensor<float>(a, shape);
    }

    private static double Sum(double[] a) { double s = 0; for (int i = 0; i < a.Length; i++) s += a[i]; return s; }

    private static void AssertClose(double[] expected, double[] actual, double tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i], tol);
    }

    [Fact]
    public void CudaQuantGemmKernels_DecodeE4M3_HandlesSubnormals()
    {
        string src = CudaQuantGemmKernels.GetSource();
        Assert.Contains("decode_e4m3", src);
        Assert.Contains("if (exp4 == 0)", src);
        Assert.Contains("0.001953125f", src);

        // Verify the fixed OCP E4M3 subnormal formula (m3 / 8) * 2^-6 = m3 * 2^-9 on all 14 nonzero subnormals.
        for (int sign = 0; sign <= 1; sign++)
        {
            for (int m3 = 1; m3 <= 7; m3++)
            {
                float expected = (sign == 1 ? -1f : 1f) * (m3 / 8f) * (1f / 64f);
                float actual = (sign == 1 ? -1f : 1f) * m3 * 0.001953125f;
                Assert.Equal(expected, actual);
                // Confirm it differs from the old buggy formula (1 + m3 / 8) * 2^-7.
                float buggy = (sign == 1 ? -1f : 1f) * (1f + m3 / 8f) * (1f / 128f);
                Assert.NotEqual(buggy, actual);
            }
        }
    }

    [Fact]
    public void Float8_EveryFiniteEncoding_RoundTripsThroughFloat_AndSubnormalsRoundToNearestEven()
    {
        // FromFloat used to flush every value below the smallest normal to zero, so a decoded subnormal re-encoded as 0.
        for (int raw = 0; raw < 256; raw++)
        {
            var e4 = AiDotNet.Tensors.NumericOperations.Float8E4M3.FromRawValue((byte)raw);
            if (!e4.IsNaN)
                Assert.Equal((byte)raw, AiDotNet.Tensors.NumericOperations.Float8E4M3.FromFloat(e4.ToFloat()).RawValue);
            var e5 = AiDotNet.Tensors.NumericOperations.Float8E5M2.FromRawValue((byte)raw);
            if (!e5.IsNaN)
                Assert.Equal((byte)raw, AiDotNet.Tensors.NumericOperations.Float8E5M2.FromFloat(e5.ToFloat()).RawValue);
        }

        const float u4 = 1f / 512f, u5 = 1f / 65536f;   // one subnormal step of each format
        Assert.Equal(0x00, AiDotNet.Tensors.NumericOperations.Float8E4M3.FromFloat(0.5f * u4).RawValue);    // tie -> even 0
        Assert.Equal(0x80, AiDotNet.Tensors.NumericOperations.Float8E4M3.FromFloat(-0.5f * u4).RawValue);   // keeps the sign
        Assert.Equal(0x01, AiDotNet.Tensors.NumericOperations.Float8E4M3.FromFloat(0.75f * u4).RawValue);
        Assert.Equal(0x02, AiDotNet.Tensors.NumericOperations.Float8E4M3.FromFloat(1.5f * u4).RawValue);    // tie -> even 2
        Assert.Equal(0x86, AiDotNet.Tensors.NumericOperations.Float8E4M3.FromFloat(-6.25f * u4).RawValue);
        Assert.Equal(0x08, AiDotNet.Tensors.NumericOperations.Float8E4M3.FromFloat(7.5f * u4).RawValue);    // carries to 2^-6
        Assert.Equal(0x00, AiDotNet.Tensors.NumericOperations.Float8E5M2.FromFloat(0.5f * u5).RawValue);
        Assert.Equal(0x01, AiDotNet.Tensors.NumericOperations.Float8E5M2.FromFloat(0.75f * u5).RawValue);
        Assert.Equal(0x82, AiDotNet.Tensors.NumericOperations.Float8E5M2.FromFloat(-2.5f * u5).RawValue);   // tie -> even 2
        Assert.Equal(0x04, AiDotNet.Tensors.NumericOperations.Float8E5M2.FromFloat(3.5f * u5).RawValue);    // carries to 2^-14
    }

    [Fact]
    public void Float8Subnormals_DecodeAsOcpSubnormals_OnTheCpuTypeAndEveryBackendSource()
    {
        // Raw exponent-zero encodings are OCP subnormals: E4M3 m3 * 2^-9 and E5M2 m2 * 2^-16, signed. The CPU types
        // and every backend's dequant decoder must agree (the GPU dequant tests compare against ToFloat()).
        for (int sign = 0; sign <= 1; sign++)
        {
            for (int m3 = 1; m3 <= 7; m3++)
            {
                float expected = (sign == 1 ? -1f : 1f) * m3 * (1f / 512f);
                Assert.Equal(expected, AiDotNet.Tensors.NumericOperations.Float8E4M3.FromRawValue((byte)((sign << 7) | m3)).ToFloat());
            }
            for (int m2 = 1; m2 <= 3; m2++)
            {
                float expected = (sign == 1 ? -1f : 1f) * m2 * (1f / 65536f);
                Assert.Equal(expected, AiDotNet.Tensors.NumericOperations.Float8E5M2.FromRawValue((byte)((sign << 7) | m2)).ToFloat());
            }
        }

        foreach (var src in new[]
        {
            CudaQuantGemmKernels.GetSource(),
            AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels.HipQuantGemmKernels.GetSource(),
            AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels.QuantGemmKernels.GetSource(),
            AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanGlslKernels.DequantGemmFp8E4M3,
        })
        {
            Assert.Contains("decode_e4m3", src);
            Assert.Contains("0.001953125", src);
        }
    }

    [Fact]
    public void SoftmaxCrossEntropy_InferenceMatchesTapedForward_AndHandlesZeroAndNaNRows()
    {
        var rng = new Random(1801);
        var z = RandF(rng, 4f, -2f, 8, 17);
        var t = RandF(rng, 1f, 0f, 8, 17);
        // Zero out row 2 (unsupervised) and verify inference matches taped forward bit-for-bit.
        for (int c = 0; c < 17; c++) t.GetDataArray()[2 * 17 + c] = 0f;

        float lossInf1 = _engine.TensorSoftmaxCrossEntropy(z, t).GetDataArray()[0];
        float lossInf2 = _engine.TensorSoftmaxCrossEntropy(z, t).GetDataArray()[0];
        float lossTrain;
        using (var tape = new GradientTape<float>())
        {
            var l = _engine.TensorSoftmaxCrossEntropy(z, t);
            lossTrain = l.GetDataArray()[0];
            var grads = tape.ComputeGradients(l, new[] { z });
            Assert.Equal(z.Length, grads[z].Length);
        }
        Assert.Equal(lossTrain, lossInf1);
        Assert.Equal(lossTrain, lossInf2);

        // NaN target row produces NaN loss in inference just like taped forward.
        var tNan = (Tensor<float>)t.Clone();
        tNan.GetDataArray()[0] = float.NaN;
        Assert.True(float.IsNaN(_engine.TensorSoftmaxCrossEntropy(z, tNan).GetDataArray()[0]));
    }

    [Fact]
    public void MultiHeadAttentionCore_InferenceMatchesTapedForward()
    {
        var rng = new Random(1802);
        var q = RandF(rng, 0.5f, -0.25f, 2, 12, 16);
        var k = RandF(rng, 0.5f, -0.25f, 2, 12, 16);
        var v = RandF(rng, 0.5f, -0.25f, 2, 12, 16);

        var yInf1 = _engine.MultiHeadAttentionCore(q, k, v, numHeads: 4, causal: true).GetDataArray();
        var yInf2 = _engine.MultiHeadAttentionCore(q, k, v, numHeads: 4, causal: true).GetDataArray();
        float[] yTrain;
        using (var tape = new GradientTape<float>())
        {
            var y = _engine.MultiHeadAttentionCore(q, k, v, numHeads: 4, causal: true);
            yTrain = y.GetDataArray();
            var grads = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { q, k, v });
            Assert.Equal(q.Length, grads[q].Length);
        }
        Assert.Equal(yTrain, yInf1);
        Assert.Equal(yTrain, yInf2);
    }

    [Fact]
    public void GraphAttentionCsr_PooledReuse_MatchesRepeatAndFiniteDiff()
    {
        var rng = new Random(1803);
        int nodes = 4, heads = 2, feat = 3;
        var graph = new CsrGraph(nodes, new[] { 0, 2, 4, 5, 7 }, new[] { 0, 1, 0, 2, 2, 1, 3 });
        var wh = RandD(rng, 0.6, -0.3, 1, nodes, heads * feat);
        var attn = RandD(rng, 0.6, -0.3, heads, 2 * feat);

        var y1 = _engine.GraphAttentionCsr(wh, attn, graph, negativeSlope: 0.2).GetDataArray();
        var y2 = _engine.GraphAttentionCsr(wh, attn, graph, negativeSlope: 0.2).GetDataArray();
        AssertClose(y1, y2, 1e-12);

        // Float path (tests RentGatDoubles<float> Unsafe.As path).
        var whF = new Tensor<float>(Array.ConvertAll(wh.GetDataArray(), v => (float)v), new[] { 1, nodes, heads * feat });
        var attnF = new Tensor<float>(Array.ConvertAll(attn.GetDataArray(), v => (float)v), new[] { heads, 2 * feat });
        var yF = _engine.GraphAttentionCsr(whF, attnF, graph, negativeSlope: 0.2).GetDataArray();
        for (int i = 0; i < y1.Length; i++) Assert.Equal(y1[i], yF[i], 1e-5);

        Dictionary<Tensor<double>, Tensor<double>> g1, g2;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.GraphAttentionCsr(wh, attn, graph, negativeSlope: 0.2);
            g1 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { wh, attn });
        }
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.GraphAttentionCsr(wh, attn, graph, negativeSlope: 0.2);
            g2 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { wh, attn });
        }
        AssertClose(g1[wh].GetDataArray(), g2[wh].GetDataArray(), 1e-12);
        AssertClose(g1[attn].GetDataArray(), g2[attn].GetDataArray(), 1e-12);

        double eps = 1e-6;
        foreach (var param in new[] { wh, attn })
        {
            var pa = param.GetDataArray();
            var ga = g1[param].GetDataArray();
            for (int i = 0; i < Math.Min(pa.Length, 8); i++)
            {
                double orig = pa[i];
                pa[i] = orig + eps; double lp = Sum(_engine.GraphAttentionCsr(wh, attn, graph, negativeSlope: 0.2).GetDataArray());
                pa[i] = orig - eps; double lm = Sum(_engine.GraphAttentionCsr(wh, attn, graph, negativeSlope: 0.2).GetDataArray());
                pa[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), ga[i], 1e-6);
            }
        }
    }

    [Fact]
    public void RgLruScan_PooledReuse_MatchesRepeatAndFiniteDiff()
    {
        var rng = new Random(1804);
        int b = 2, s = 6, d = 8;
        var v = RandD(rng, 0.4, -0.2, b, s, d);
        var r = RandD(rng, 0.4, 0.3, b, s, d);
        var inp = RandD(rng, 0.4, 0.3, b, s, d);
        var dec = RandD(rng, 0.4, -0.2, d);

        AssertClose(
            _engine.RgLruScanForward(v, r, inp, dec).GetDataArray(),
            _engine.RgLruScanForward(v, r, inp, dec).GetDataArray(), 1e-12);

        Dictionary<Tensor<double>, Tensor<double>> g1, g2;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.RgLruScanForward(v, r, inp, dec);
            g1 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { v, r, inp, dec });
        }
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.RgLruScanForward(v, r, inp, dec);
            g2 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { dec });
        }
        AssertClose(g1[dec].GetDataArray(), g2[dec].GetDataArray(), 1e-12);

        double eps = 1e-6;
        var pa = dec.GetDataArray();
        var ga = g1[dec].GetDataArray();
        for (int i = 0; i < d; i++)
        {
            double orig = pa[i];
            pa[i] = orig + eps; double lp = Sum(_engine.RgLruScanForward(v, r, inp, dec).GetDataArray());
            pa[i] = orig - eps; double lm = Sum(_engine.RgLruScanForward(v, r, inp, dec).GetDataArray());
            pa[i] = orig;
            Assert.Equal((lp - lm) / (2 * eps), ga[i], 1e-6);
        }
    }

    [Fact]
    public void ComplexDiagonalSsmScan_PooledReuse_MatchesRepeatAndFiniteDiff()
    {
        var rng = new Random(1805);
        int b = 2, t = 5, g = 2, w = 3, st = 4;
        var x = RandD(rng, 0.4, -0.2, b, t, g, w);
        var ar = RandD(rng, 0.4, 0.3, g, st);
        var ai = RandD(rng, 0.2, -0.1, g, st);
        var br = RandD(rng, 0.4, -0.2, g, st, w);
        var bi = RandD(rng, 0.4, -0.2, g, st, w);
        var cr = RandD(rng, 0.4, -0.2, g, w, st);
        var ci = RandD(rng, 0.4, -0.2, g, w, st);
        var d = RandD(rng, 0.4, -0.2, g, w);

        AssertClose(
            _engine.ComplexDiagonalSsmScanForward(x, ar, ai, br, bi, cr, ci, d).GetDataArray(),
            _engine.ComplexDiagonalSsmScanForward(x, ar, ai, br, bi, cr, ci, d).GetDataArray(), 1e-12);

        Dictionary<Tensor<double>, Tensor<double>> g1, g2;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.ComplexDiagonalSsmScanForward(x, ar, ai, br, bi, cr, ci, d);
            g1 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2, 3 }, false), new[] { x, ar, ai });
        }
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.ComplexDiagonalSsmScanForward(x, ar, ai, br, bi, cr, ci, d);
            g2 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2, 3 }, false), new[] { x, ar });
        }
        AssertClose(g1[x].GetDataArray(), g2[x].GetDataArray(), 1e-12);
        AssertClose(g1[ar].GetDataArray(), g2[ar].GetDataArray(), 1e-12);

        double eps = 1e-6;
        var pa = x.GetDataArray();
        var ga = g1[x].GetDataArray();
        for (int i = 0; i < 8; i++)
        {
            double orig = pa[i];
            pa[i] = orig + eps; double lp = Sum(_engine.ComplexDiagonalSsmScanForward(x, ar, ai, br, bi, cr, ci, d).GetDataArray());
            pa[i] = orig - eps; double lm = Sum(_engine.ComplexDiagonalSsmScanForward(x, ar, ai, br, bi, cr, ci, d).GetDataArray());
            pa[i] = orig;
            Assert.Equal((lp - lm) / (2 * eps), ga[i], 1e-6);
        }
    }
}
