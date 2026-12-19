using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Parity, pooled-buffer reuse, and finite-difference gradient tests for Wave 17 CPU optimizations
/// across Mamba selective scan, GLA scan, RWKV-7 sequence, xLSTM scan, ABC scan, and RWKV-4 WKV.
/// </summary>
public class CpuGeneralAndServingWave17Tests
{
    private readonly CpuEngine _engine = new CpuEngine();

    private static Tensor<double> RandD(Random rng, double scale, double offset, params int[] shape)
    {
        int len = 1;
        foreach (int s in shape) len *= s;
        var a = new double[len];
        for (int i = 0; i < len; i++) a[i] = rng.NextDouble() * scale + offset;
        return new Tensor<double>(a, shape);
    }

    private static Tensor<float> ToFloat(Tensor<double> t)
    {
        var shape = new int[t.Rank];
        for (int i = 0; i < t.Rank; i++) shape[i] = t.Shape[i];
        return new Tensor<float>(Array.ConvertAll(t.GetDataArray(), v => (float)v), shape);
    }

    private static double Sum(double[] a)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++) s += a[i];
        return s;
    }

    private static void AssertClose(double[] expected, double[] actual, double tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i], tol);
    }

    [Fact]
    public void MambaSelectiveScan_PooledReuse_MatchesRepeatAndFiniteDiff()
    {
        var rng = new Random(1701);
        int b = 2, s = 5, inner = 6, sd = 4;
        var x = RandD(rng, 0.4, -0.2, b, s, inner);
        var dt = RandD(rng, 0.2, 0.05, b, s, inner);
        var aLog = RandD(rng, 0.4, -0.2, inner, sd);
        var bp = RandD(rng, 0.4, -0.2, b, s, sd);
        var cp = RandD(rng, 0.4, -0.2, b, s, sd);
        var dp = RandD(rng, 0.4, -0.2, inner);

        // Pollute pool with a larger-magnitude call, then verify repeat matches identically.
        var xBig = RandD(rng, 4.0, 2.0, b, s, inner);
        _ = _engine.MambaSelectiveScanForward(xBig, dt, aLog, bp, cp, dp);
        var y1 = _engine.MambaSelectiveScanForward(x, dt, aLog, bp, cp, dp).GetDataArray();
        var y2 = _engine.MambaSelectiveScanForward(x, dt, aLog, bp, cp, dp).GetDataArray();
        AssertClose(y1, y2, 1e-12);

        Dictionary<Tensor<double>, Tensor<double>> g1, g2;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.MambaSelectiveScanForward(x, dt, aLog, bp, cp, dp);
            g1 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { x, bp, cp, aLog });
        }
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.MambaSelectiveScanForward(x, dt, aLog, bp, cp, dp);
            g2 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { x, bp, cp, aLog });
        }
        AssertClose(g1[bp].GetDataArray(), g2[bp].GetDataArray(), 1e-12);
        AssertClose(g1[cp].GetDataArray(), g2[cp].GetDataArray(), 1e-12);

        // Generic-T (float) forward & backward repeat.
        var xF = ToFloat(x); var dtF = ToFloat(dt); var aF = ToFloat(aLog);
        var bF = ToFloat(bp); var cF = ToFloat(cp); var dF = ToFloat(dp);
        Assert.Equal(
            _engine.MambaSelectiveScanForward(xF, dtF, aF, bF, cF, dF).GetDataArray(),
            _engine.MambaSelectiveScanForward(xF, dtF, aF, bF, cF, dF).GetDataArray());
        using (var tape = new GradientTape<float>())
        {
            var y = _engine.MambaSelectiveScanForward(xF, dtF, aF, bF, cF, dF);
            var gf = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { bF });
            Assert.Equal(bp.Length, gf[bF].Length);
        }

        double eps = 1e-6;
        foreach (var param in new[] { x, bp, cp })
        {
            var pa = param.GetDataArray();
            var ga = g1[param].GetDataArray();
            for (int i = 0; i < Math.Min(pa.Length, 8); i++)
            {
                double orig = pa[i];
                pa[i] = orig + eps; double lp = Sum(_engine.MambaSelectiveScanForward(x, dt, aLog, bp, cp, dp).GetDataArray());
                pa[i] = orig - eps; double lm = Sum(_engine.MambaSelectiveScanForward(x, dt, aLog, bp, cp, dp).GetDataArray());
                pa[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), ga[i], 1e-6);
            }
        }
    }

    [Fact]
    public void GlaScan_PooledReuse_MatchesRepeatAndFiniteDiff()
    {
        var rng = new Random(1702);
        int b = 2, s = 5, h = 2, d = 8;
        var q = RandD(rng, 0.4, -0.2, b, s, d);
        var k = RandD(rng, 0.4, -0.2, b, s, d);
        var v = RandD(rng, 0.4, -0.2, b, s, d);
        var g = RandD(rng, 0.4, 0.3, b, s, h);

        var y1 = _engine.GlaScanForward(q, k, v, g, h).GetDataArray();
        var y2 = _engine.GlaScanForward(q, k, v, g, h).GetDataArray();
        AssertClose(y1, y2, 1e-12);

        Dictionary<Tensor<double>, Tensor<double>> g1, g2;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.GlaScanForward(q, k, v, g, h);
            g1 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { q, k, v, g });
        }
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.GlaScanForward(q, k, v, g, h);
            g2 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { q, g });
        }
        AssertClose(g1[q].GetDataArray(), g2[q].GetDataArray(), 1e-12);
        AssertClose(g1[g].GetDataArray(), g2[g].GetDataArray(), 1e-12);

        // Generic-T (Half) repeat check.
        Tensor<Half> ToH(Tensor<double> t)
        {
            var sh = new int[t.Rank]; for (int i = 0; i < t.Rank; i++) sh[i] = t.Shape[i];
            return new Tensor<Half>(Array.ConvertAll(t.GetDataArray(), x => (Half)x), sh);
        }
        var qH = ToH(q); var kH = ToH(k); var vH = ToH(v); var gH = ToH(g);
        Assert.Equal(_engine.GlaScanForward(qH, kH, vH, gH, h).GetDataArray(), _engine.GlaScanForward(qH, kH, vH, gH, h).GetDataArray());

        double eps = 1e-6;
        foreach (var param in new[] { q, g })
        {
            var pa = param.GetDataArray();
            var ga = g1[param].GetDataArray();
            for (int i = 0; i < Math.Min(pa.Length, 8); i++)
            {
                double orig = pa[i];
                pa[i] = orig + eps; double lp = Sum(_engine.GlaScanForward(q, k, v, g, h).GetDataArray());
                pa[i] = orig - eps; double lm = Sum(_engine.GlaScanForward(q, k, v, g, h).GetDataArray());
                pa[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), ga[i], 1e-6);
            }
        }
    }

    [Fact]
    public void Rwkv7Sequence_PooledReuse_MatchesRepeatAndFiniteDiff()
    {
        var rng = new Random(1703);
        int b = 2, s = 5, h = 2, d = 8;
        var r = RandD(rng, 0.4, -0.2, b, s, d);
        var kap = RandD(rng, 0.6, 0.2, b, s, d);
        var kt = RandD(rng, 0.4, -0.2, b, s, d);
        var v = RandD(rng, 0.4, -0.2, b, s, d);
        var dec = RandD(rng, 0.4, -0.2, b, s, d);
        var icl = RandD(rng, 0.4, 0.2, b, s, d);

        var y1 = _engine.Rwkv7SequenceForward(r, kap, kt, v, dec, icl, h).GetDataArray();
        var y2 = _engine.Rwkv7SequenceForward(r, kap, kt, v, dec, icl, h).GetDataArray();
        AssertClose(y1, y2, 1e-12);

        Dictionary<Tensor<double>, Tensor<double>> g1, g2;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.Rwkv7SequenceForward(r, kap, kt, v, dec, icl, h);
            g1 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { r, kap, kt, v, dec, icl });
        }
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.Rwkv7SequenceForward(r, kap, kt, v, dec, icl, h);
            g2 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { r, kap, dec });
        }
        AssertClose(g1[kap].GetDataArray(), g2[kap].GetDataArray(), 1e-12);
        AssertClose(g1[dec].GetDataArray(), g2[dec].GetDataArray(), 1e-12);

        var rF = ToFloat(r); var kapF = ToFloat(kap); var ktF = ToFloat(kt);
        var vF = ToFloat(v); var decF = ToFloat(dec); var iclF = ToFloat(icl);
        using (var tape = new GradientTape<float>())
        {
            var y = _engine.Rwkv7SequenceForward(rF, kapF, ktF, vF, decF, iclF, h);
            var gf = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { kapF });
            Assert.Equal(kap.Length, gf[kapF].Length);
        }

        double eps = 1e-6;
        foreach (var param in new[] { r, kap, dec })
        {
            var pa = param.GetDataArray();
            var ga = g1[param].GetDataArray();
            for (int i = 0; i < Math.Min(pa.Length, 8); i++)
            {
                double orig = pa[i];
                pa[i] = orig + eps; double lp = Sum(_engine.Rwkv7SequenceForward(r, kap, kt, v, dec, icl, h).GetDataArray());
                pa[i] = orig - eps; double lm = Sum(_engine.Rwkv7SequenceForward(r, kap, kt, v, dec, icl, h).GetDataArray());
                pa[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), ga[i], 1e-6);
            }
        }
    }

    [Fact]
    public void XLstmScan_PooledReuse_MatchesRepeatAndFiniteDiff()
    {
        var rng = new Random(1704);
        int b = 2, s = 5, h = 2, d = 8;
        var q = RandD(rng, 0.4, -0.2, b, s, d);
        var k = RandD(rng, 0.4, -0.2, b, s, d);
        var v = RandD(rng, 0.4, -0.2, b, s, d);
        var ig = RandD(rng, 0.3, 0.5, b, s, h);
        var fg = RandD(rng, 0.3, 0.4, b, s, h);
        var og = RandD(rng, 0.3, 0.4, b, s, h);

        AssertClose(
            _engine.XLstmScanForward(q, k, v, ig, fg, og, h).GetDataArray(),
            _engine.XLstmScanForward(q, k, v, ig, fg, og, h).GetDataArray(), 1e-12);

        Dictionary<Tensor<double>, Tensor<double>> g1, g2;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.XLstmScanForward(q, k, v, ig, fg, og, h);
            g1 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { q, k, v, ig, fg, og });
        }
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.XLstmScanForward(q, k, v, ig, fg, og, h);
            g2 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { k, fg });
        }
        AssertClose(g1[k].GetDataArray(), g2[k].GetDataArray(), 1e-12);
        AssertClose(g1[fg].GetDataArray(), g2[fg].GetDataArray(), 1e-12);

        var qF = ToFloat(q); var kF = ToFloat(k); var vF = ToFloat(v);
        var iF = ToFloat(ig); var fF = ToFloat(fg); var oF = ToFloat(og);
        using (var tape = new GradientTape<float>())
        {
            var y = _engine.XLstmScanForward(qF, kF, vF, iF, fF, oF, h);
            var gf = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { kF });
            Assert.Equal(k.Length, gf[kF].Length);
        }

        double eps = 1e-6;
        foreach (var param in new[] { q, k, fg })
        {
            var pa = param.GetDataArray();
            var ga = g1[param].GetDataArray();
            for (int i = 0; i < Math.Min(pa.Length, 8); i++)
            {
                double orig = pa[i];
                pa[i] = orig + eps; double lp = Sum(_engine.XLstmScanForward(q, k, v, ig, fg, og, h).GetDataArray());
                pa[i] = orig - eps; double lm = Sum(_engine.XLstmScanForward(q, k, v, ig, fg, og, h).GetDataArray());
                pa[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), ga[i], 1e-6);
            }
        }
    }

    [Fact]
    public void AbcScan_PooledReuse_MatchesRepeatAndFiniteDiff()
    {
        var rng = new Random(1705);
        int b = 2, s = 5, h = 2, hd = 4, d = h * hd, slots = 3;
        var q = RandD(rng, 0.4, -0.2, b, s, d);
        var k = RandD(rng, 0.4, -0.2, b, s, d);
        var v = RandD(rng, 0.4, -0.2, b, s, d);
        var fg = RandD(rng, 0.3, 0.4, b, s, h);
        var sk = RandD(rng, 0.4, -0.2, h, slots, hd);

        AssertClose(
            _engine.AbcScanForward(q, k, v, fg, sk, h).GetDataArray(),
            _engine.AbcScanForward(q, k, v, fg, sk, h).GetDataArray(), 1e-12);

        Dictionary<Tensor<double>, Tensor<double>> g1, g2;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.AbcScanForward(q, k, v, fg, sk, h);
            g1 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { q, k, v, fg, sk });
        }
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.AbcScanForward(q, k, v, fg, sk, h);
            g2 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { q, sk });
        }
        AssertClose(g1[sk].GetDataArray(), g2[sk].GetDataArray(), 1e-12);

        var qF = ToFloat(q); var kF = ToFloat(k); var vF = ToFloat(v);
        var fF = ToFloat(fg); var skF = ToFloat(sk);
        using (var tape = new GradientTape<float>())
        {
            var y = _engine.AbcScanForward(qF, kF, vF, fF, skF, h);
            var gf = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { skF });
            Assert.Equal(sk.Length, gf[skF].Length);
        }

        double eps = 1e-6;
        foreach (var param in new[] { q, sk })
        {
            var pa = param.GetDataArray();
            var ga = g1[param].GetDataArray();
            for (int i = 0; i < Math.Min(pa.Length, 8); i++)
            {
                double orig = pa[i];
                pa[i] = orig + eps; double lp = Sum(_engine.AbcScanForward(q, k, v, fg, sk, h).GetDataArray());
                pa[i] = orig - eps; double lm = Sum(_engine.AbcScanForward(q, k, v, fg, sk, h).GetDataArray());
                pa[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), ga[i], 1e-6);
            }
        }
    }

    [Fact]
    public void Rwkv4Wkv_PooledReuse_MatchesRepeatAndFiniteDiff()
    {
        var rng = new Random(1706);
        int b = 2, s = 5, d = 8;
        var r = RandD(rng, 0.4, -0.2, b, s, d);
        var k = RandD(rng, 0.4, -0.2, b, s, d);
        var v = RandD(rng, 0.4, -0.2, b, s, d);
        var td = RandD(rng, 0.4, -0.5, d);
        var tf = RandD(rng, 0.4, -0.2, d);

        AssertClose(
            _engine.Rwkv4WkvForward(r, k, v, td, tf).GetDataArray(),
            _engine.Rwkv4WkvForward(r, k, v, td, tf).GetDataArray(), 1e-12);

        Dictionary<Tensor<double>, Tensor<double>> g1, g2;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.Rwkv4WkvForward(r, k, v, td, tf);
            g1 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { r, k, v, td, tf });
        }
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.Rwkv4WkvForward(r, k, v, td, tf);
            g2 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { td, tf });
        }
        AssertClose(g1[td].GetDataArray(), g2[td].GetDataArray(), 1e-12);
        AssertClose(g1[tf].GetDataArray(), g2[tf].GetDataArray(), 1e-12);

        var rF = ToFloat(r); var kF = ToFloat(k); var vF = ToFloat(v);
        var tdF = ToFloat(td); var tfF = ToFloat(tf);
        using (var tape = new GradientTape<float>())
        {
            var y = _engine.Rwkv4WkvForward(rF, kF, vF, tdF, tfF);
            var gf = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2 }, false), new[] { tdF });
            Assert.Equal(td.Length, gf[tdF].Length);
        }

        double eps = 1e-6;
        foreach (var param in new[] { r, td, tf })
        {
            var pa = param.GetDataArray();
            var ga = g1[param].GetDataArray();
            for (int i = 0; i < Math.Min(pa.Length, 8); i++)
            {
                double orig = pa[i];
                pa[i] = orig + eps; double lp = Sum(_engine.Rwkv4WkvForward(r, k, v, td, tf).GetDataArray());
                pa[i] = orig - eps; double lm = Sum(_engine.Rwkv4WkvForward(r, k, v, td, tf).GetDataArray());
                pa[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), ga[i], 1e-6);
            }
        }
    }
}
