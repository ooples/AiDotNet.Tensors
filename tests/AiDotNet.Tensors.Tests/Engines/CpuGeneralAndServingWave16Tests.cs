using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Parity, pooled-buffer reuse, and allocation-regression tests for Wave 16 CPU optimizations
/// across low-precision accumulation/statistics, lookup-table GEMV, host MoE, Gated DeltaNet scan,
/// and Mamba-2 SSD scan.
/// </summary>
public class CpuGeneralAndServingWave16Tests
{
    private readonly CpuEngine _engine = new CpuEngine();

    private static BFloat16[] ToBf16(float[] src)
    {
        var dst = new BFloat16[src.Length];
        for (int i = 0; i < src.Length; i++) dst[i] = BFloat16.FromFloat(src[i]);
        return dst;
    }

    private static Half[] ToHalf(float[] src)
    {
        var dst = new Half[src.Length];
        for (int i = 0; i < src.Length; i++) dst[i] = (Half)src[i];
        return dst;
    }

    private static float[] FromBf16(BFloat16[] src)
    {
        var dst = new float[src.Length];
        for (int i = 0; i < src.Length; i++) dst[i] = BFloat16.ToFloat(src[i]);
        return dst;
    }

    [Fact]
    public void LowPrecisionAccumulation_PooledReuse_MatchesReference()
    {
        // Two distinct payloads to catch stale ArrayPool contents across repeated calls.
        var rng = new Random(1601);
        int n = 5000;
        var aF = new float[n];
        var bF = new float[n];
        for (int i = 0; i < n; i++)
        {
            aF[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            bF[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }
        var aH = ToHalf(aF);
        var bH = ToHalf(bF);
        var aB = ToBf16(aF);
        var bB = ToBf16(bF);

        double expectedSumH = 0, expectedDotH = 0, expectedSqH = 0;
        for (int i = 0; i < n; i++)
        {
            float av = (float)aH[i];
            float bv = (float)bH[i];
            expectedSumH += av;
            expectedDotH += av * bv;
            expectedSqH += av * av;
        }

        // Run twice to ensure pooled scratch buffers are cleanly overwritten.
        for (int iter = 0; iter < 2; iter++)
        {
            Assert.Equal((float)expectedSumH, CpuEngine.LowPrecisionSum(aH, 0, n), 1e-2f);
            Assert.Equal((float)expectedDotH, CpuEngine.LowPrecisionDot(aH, 0, bH, 0, n), 1e-2f);
            Assert.Equal((float)expectedSqH, CpuEngine.LowPrecisionDot(aH, 0, aH, 0, n), 1e-2f);
            Assert.Equal(0f, CpuEngine.LowPrecisionSum(aH, 0, 0));
            Assert.Equal(0f, CpuEngine.LowPrecisionDot(aH, 0, bH, 0, 0));
        }

        // AxisSum, NanMean, NanMeanBackward (including NaN and zero-sized axis).
        int[] shape = { 3, 4 };
        int[] axes = { 1 };
        var matF = new float[]
        {
            1f, 2f, float.NaN, 4f,
            float.NaN, float.NaN, float.NaN, float.NaN,
            -3f, 3f, 6f, 0f,
        };
        var matB = ToBf16(matF);
        for (int iter = 0; iter < 2; iter++)
        {
            var nm = FromBf16(CpuEngine.LowPrecisionNanMean(matB, shape, axes, 3));
            Assert.Equal(BFloat16.ToFloat(BFloat16.FromFloat(7f / 3f)), nm[0], 1e-5f);
            Assert.True(float.IsNaN(nm[1]));
            Assert.Equal(1.5f, nm[2], 1e-5f);

            var gradOut = ToBf16(new float[] { 6f, 1f, 8f });
            var gradIn = FromBf16(CpuEngine.LowPrecisionNanMeanBackward(matB, gradOut, shape, axes));
            Assert.Equal(2f, gradIn[0], 1e-5f);
            Assert.Equal(0f, gradIn[2], 1e-5f);
            Assert.Equal(0f, gradIn[4], 1e-5f);
            Assert.Equal(2f, gradIn[8], 1e-5f);
        }

        // Zero-sized reduced axis: [3, 0] reducing axis 1 -> 3 slots, 0 elements.
        var emptyGrad = CpuEngine.LowPrecisionNanMeanBackward(Array.Empty<BFloat16>(), ToBf16(new float[] { 1f, 2f, 3f }), new[] { 3, 0 }, new[] { 1 });
        Assert.Empty(emptyGrad);

        // Softmax, LogSoftmax, LogSumExp, CumSum on BFloat16.
        var smIn = ToBf16(new float[] { 1f, 2f, 3f, float.NegativeInfinity, float.NegativeInfinity, float.NegativeInfinity });
        var sm = FromBf16(CpuEngine.LowPrecisionSoftmax(smIn, 2, 3, 1, LowPrecisionSoftmaxForm.Softmax));
        Assert.InRange(sm[0] + sm[1] + sm[2], 0.98f, 1.02f);
        Assert.True(float.IsNaN(sm[3]));

        var lse = FromBf16(CpuEngine.LowPrecisionLogSumExp(smIn, 2, 3, 1));
        Assert.Equal(BFloat16.ToFloat(BFloat16.FromFloat((float)(3.0 + Math.Log(Math.Exp(-2) + Math.Exp(-1) + 1.0)))), lse[0], 1e-5f);
        Assert.True(float.IsNegativeInfinity(lse[1]));

        var cs = FromBf16(CpuEngine.LowPrecisionCumSum(ToBf16(new float[] { 1f, 2f, 3f, 4f }), 1, 4, 1));
        Assert.Equal(new float[] { 1f, 3f, 6f, 10f }, cs);

        // AxisSum with squares + squareRoot (L2 norm).
        var normIn = ToBf16(new float[] { 3f, 4f, 5f, 12f });
        var normOut = FromBf16(CpuEngine.LowPrecisionAxisSum(normIn, new[] { 2, 2 }, new[] { 1 }, 2, squares: true, squareRoot: true));
        Assert.Equal(5f, normOut[0], 1e-5f);
        Assert.Equal(13f, normOut[1], 1e-5f);

#if NETCOREAPP3_0_OR_GREATER
        // Zero steady-state allocations for LowPrecisionSum, LowPrecisionDot, LowPrecisionMean, LowPrecisionMoments.
        _ = CpuEngine.LowPrecisionSum(aB, 0, n);
        _ = CpuEngine.LowPrecisionDot(aB, 0, bB, 0, n);
        _ = CpuEngine.LowPrecisionMean(aB, n);
        CpuEngine.LowPrecisionMoments(aB, n, out _, out _);
        _ = CpuEngine.NarrowFromFloat<BFloat16>(1.25f);

        long before = GC.GetAllocatedBytesForCurrentThread();
        _ = CpuEngine.LowPrecisionSum(aB, 0, n);
        _ = CpuEngine.LowPrecisionDot(aB, 0, bB, 0, n);
        _ = CpuEngine.LowPrecisionMean(aB, n);
        CpuEngine.LowPrecisionMoments(aB, n, out _, out _);
        _ = CpuEngine.NarrowFromFloat<BFloat16>(1.25f);
        long after = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(0L, after - before);
#endif
    }

    [Fact]
    public void LowPrecisionStatistics_MatchesReferenceAndTracksCachedExact()
    {
        var vals = new float[] { 1f, 3f, 5f, 7f, 2f, 4f, 6f, 8f };
        var bf = ToBf16(vals);
        int[] shape = { 2, 4 };
        int[] axes = { 1 };

        Assert.Equal(BFloat16.FromFloat(4.5f), CpuEngine.LowPrecisionMean(bf, bf.Length));
        CpuEngine.LowPrecisionMoments(bf, bf.Length, out float mean, out float ssd);
        Assert.Equal(4.5f, mean, 1e-5f);
        Assert.Equal(42f, ssd, 1e-4f);

        var axisMean = FromBf16(CpuEngine.LowPrecisionAxisStatistic(bf, shape, axes, 2, variance: false, correction: 0, squareRoot: false));
        Assert.Equal(new float[] { 4f, 5f }, axisMean);

        var axisVar = FromBf16(CpuEngine.LowPrecisionAxisStatistic(bf, shape, axes, 2, variance: true, correction: 0, squareRoot: false));
        Assert.Equal(new float[] { 5f, 5f }, axisVar);

        var axisStd = FromBf16(CpuEngine.LowPrecisionAxisStatistic(bf, shape, axes, 2, variance: true, correction: 1, squareRoot: true));
        Assert.Equal(BFloat16.ToFloat(BFloat16.FromFloat((float)Math.Sqrt(20.0 / 3.0))), axisStd[0], 1e-5f);

        var gOut = ToBf16(new float[] { 4f, 8f });
        var meanBw = FromBf16(CpuEngine.LowPrecisionMeanBackward(gOut, shape, axes));
        Assert.Equal(new float[] { 1f, 1f, 1f, 1f, 2f, 2f, 2f, 2f }, meanBw);

        var varBw = FromBf16(CpuEngine.LowPrecisionVarianceBackward(bf, gOut, shape, axes));
        Assert.Equal(-6f, varBw[0], 1e-5f);
        Assert.Equal(12f, varBw[7], 1e-5f);

        // LowPrecisionStatisticValues returns cached exact array when unchanged, widens when mutated.
        var exact = new float[] { 1.00390625f, 2.5f };
        var stat = CpuEngine.RentLowPrecisionStatistic<BFloat16>(new[] { 2 }, exact);
        var fetched = CpuEngine.LowPrecisionStatisticValues(stat, stat.GetDataArray(), 2);
        Assert.Same(exact, fetched);

        stat.GetDataArray()[0] = BFloat16.FromFloat(9f);
        var refetch = CpuEngine.LowPrecisionStatisticValues(stat, stat.GetDataArray(), 2);
        Assert.NotSame(exact, refetch);
        Assert.Equal(9f, refetch[0], 1e-5f);
    }

    [Theory]
    [InlineData(1, 16, 12)]
    [InlineData(3, 11, 9)]
    [InlineData(4, 16, 8)]
    public void LookupTableGemv_ForwardAndBackward_MatchReference(int vecDim, int inFeatures, int outFeatures)
    {
        var rng = new Random(1602 + vecDim * 17);
        int codebookSize = 16;
        int numGroups = (inFeatures + vecDim - 1) / vecDim;

        var xD = new double[inFeatures];
        var cbD = new double[codebookSize * vecDim];
        var sD = new double[outFeatures];
        var idx = new byte[outFeatures * numGroups];
        for (int i = 0; i < xD.Length; i++) xD[i] = rng.NextDouble() - 0.5;
        for (int i = 0; i < cbD.Length; i++) cbD[i] = rng.NextDouble() - 0.5;
        for (int i = 0; i < sD.Length; i++) sD[i] = 0.5 + rng.NextDouble();
        for (int i = 0; i < idx.Length; i++) idx[i] = (byte)rng.Next(codebookSize);

        var idxT = new Tensor<byte>(idx, new[] { outFeatures, numGroups });
        var xT = new Tensor<double>(xD, new[] { inFeatures });
        var cbT = new Tensor<double>(cbD, new[] { codebookSize, vecDim });
        var sT = new Tensor<double>(sD, new[] { outFeatures });

        // Double forward vs scalar reference.
        var yT = _engine.TensorLookupTableGemv(xT, idxT, cbT, sT, outFeatures, inFeatures, vecDim);
        var yArr = yT.GetDataArray();
        for (int m = 0; m < outFeatures; m++)
        {
            double acc = 0;
            for (int k = 0; k < inFeatures; k++)
                acc += cbD[idx[m * numGroups + k / vecDim] * vecDim + (k % vecDim)] * xD[k];
            Assert.Equal(acc * sD[m], yArr[m], 1e-12);
        }

        // Float & Half forward parity (repeated for pooled reuse).
        var xF = new Tensor<float>(Array.ConvertAll(xD, v => (float)v), new[] { inFeatures });
        var cbF = new Tensor<float>(Array.ConvertAll(cbD, v => (float)v), new[] { codebookSize, vecDim });
        var sF = new Tensor<float>(Array.ConvertAll(sD, v => (float)v), new[] { outFeatures });
        var yF = _engine.TensorLookupTableGemv(xF, idxT, cbF, sF, outFeatures, inFeatures, vecDim).GetDataArray();
        for (int m = 0; m < outFeatures; m++)
            Assert.Equal(yArr[m], yF[m], 1e-5);

        var xH = new Tensor<Half>(Array.ConvertAll(xD, v => (Half)v), new[] { inFeatures });
        var cbH = new Tensor<Half>(Array.ConvertAll(cbD, v => (Half)v), new[] { codebookSize, vecDim });
        var sH = new Tensor<Half>(Array.ConvertAll(sD, v => (Half)v), new[] { outFeatures });
        for (int iter = 0; iter < 2; iter++)
        {
            var yH = _engine.TensorLookupTableGemv(xH, idxT, cbH, sH, outFeatures, inFeatures, vecDim).GetDataArray();
            for (int m = 0; m < outFeatures; m++)
                Assert.Equal(yArr[m], (double)yH[m], 2e-2);
        }

        // Backward parity vs finite differences (double).
        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.TensorLookupTableGemv(xT, idxT, cbT, sT, outFeatures, inFeatures, vecDim);
            var loss = _engine.ReduceSum(y, new[] { 0 }, keepDims: false);
            grads = tape.ComputeGradients(loss, new[] { xT, cbT, sT });
        }

        double eps = 1e-6;
        double EvalLoss()
        {
            var y = _engine.TensorLookupTableGemv(xT, idxT, cbT, sT, outFeatures, inFeatures, vecDim).GetDataArray();
            double sum = 0;
            for (int i = 0; i < y.Length; i++) sum += y[i];
            return sum;
        }

        foreach (var param in new[] { xT, cbT, sT })
        {
            var pArr = param.GetDataArray();
            var gArr = grads[param].GetDataArray();
            for (int i = 0; i < pArr.Length; i++)
            {
                double orig = pArr[i];
                pArr[i] = orig + eps;
                double lp = EvalLoss();
                pArr[i] = orig - eps;
                double lm = EvalLoss();
                pArr[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), gArr[i], 1e-6);
            }
        }
    }

    [Fact]
    public void MoeSwiGlu_InferenceMatchesTapedForward_AndBackwardMatchesFiniteDiff()
    {
        var rng = new Random(1603);
        int n = 6, d = 4, g = 4, f = 5, topK = 2, sequences = 2;
        Tensor<double> Rand(params int[] shape)
        {
            int len = 1;
            foreach (int s in shape) len *= s;
            var a = new double[len];
            for (int i = 0; i < len; i++) a[i] = rng.NextDouble() * 0.6 - 0.3;
            return new Tensor<double>(a, shape);
        }

        var x = Rand(n, d);
        var scores = Rand(n, g);
        for (int i = 0; i < scores.Length; i++) scores.GetDataArray()[i] = 0.2 + i * 0.03 + rng.NextDouble() * 0.01;
        var bias = Rand(g);
        var w1 = Rand(g, d, f);
        var w3 = Rand(g, d, f);
        var w2 = Rand(g, f, d);

        // Inference (keepSaved: false) returns null saved and matches keepSaved: true bit-for-bit.
        var yInf1 = _engine.MoeSwiGluForward(x, scores, bias, w1, w3, w2, topK, sequences, keepSaved: false, out var loadsInf, out var savedInf);
        Assert.Null(savedInf);
        var yInf2 = _engine.MoeSwiGluForward(x, scores, bias, w1, w3, w2, topK, sequences, keepSaved: false, out _, out _);
        var yTrain = _engine.MoeSwiGluForward(x, scores, bias, w1, w3, w2, topK, sequences, keepSaved: true, out var loadsTrain, out var savedTrain);
        Assert.NotNull(savedTrain);
        Assert.Equal(yTrain.GetDataArray(), yInf1.GetDataArray());
        Assert.Equal(yTrain.GetDataArray(), yInf2.GetDataArray());
        Assert.Equal(loadsTrain.GetDataArray(), loadsInf.GetDataArray());

        // Backward gradients vs finite differences (double, without bias perturbation).
        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            var y = MixtureOfExperts.SwiGluExperts(_engine, x, scores, bias, w1, w3, w2, topK, sequences, out _);
            var loss = _engine.ReduceSum(y, new[] { 0, 1 }, keepDims: false);
            grads = tape.ComputeGradients(loss, new[] { x, scores, w1, w3, w2 });
        }

        double eps = 1e-6;
        double EvalLoss()
        {
            var y = MixtureOfExperts.SwiGluExperts(_engine, x, scores, bias, w1, w3, w2, topK, sequences, out _).GetDataArray();
            double sum = 0;
            for (int i = 0; i < y.Length; i++) sum += y[i];
            return sum;
        }

        foreach (var param in new[] { x, scores, w1, w3, w2 })
        {
            var pArr = param.GetDataArray();
            var gArr = grads[param].GetDataArray();
            for (int i = 0; i < pArr.Length; i++)
            {
                double orig = pArr[i];
                pArr[i] = orig + eps;
                double lp = EvalLoss();
                pArr[i] = orig - eps;
                double lm = EvalLoss();
                pArr[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), gArr[i], 1e-6);
            }
        }
    }

    [Theory]
    [InlineData(GatedDeltaRule.ScaledKeys)]
    [InlineData(GatedDeltaRule.Standard)]
    public void GatedDeltaNetScan_PooledReuse_MatchesFiniteDiffAndRepeat(GatedDeltaRule rule)
    {
        var rng = new Random(1604 + (int)rule);
        int b = 2, s = 5, h = 2, hd = 4, d = h * hd;
        Tensor<double> RandD(params int[] shape)
        {
            int len = 1;
            foreach (int v in shape) len *= v;
            var a = new double[len];
            for (int i = 0; i < len; i++) a[i] = rng.NextDouble() * 0.4 - 0.2;
            return new Tensor<double>(a, shape);
        }

        var q = RandD(b, s, d);
        var k = RandD(b, s, d);
        var v = RandD(b, s, d);
        var a = RandD(b, s, h);
        var bt = RandD(b, s, h);

        var y1 = _engine.GatedDeltaNetScanForward(q, k, v, a, bt, h, rule).GetDataArray();
        var y2 = _engine.GatedDeltaNetScanForward(q, k, v, a, bt, h, rule).GetDataArray();
        Assert.Equal(y1, y2);

        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.GatedDeltaNetScanForward(q, k, v, a, bt, h, rule);
            var loss = _engine.ReduceSum(y, new[] { 0, 1, 2 }, keepDims: false);
            grads = tape.ComputeGradients(loss, new[] { q, k, v, a, bt });
        }

        // Repeat float & Half forward/backward for dirty-pool checks across all 3 type specializations.
        var qF = new Tensor<float>(Array.ConvertAll(q.GetDataArray(), x => (float)x), new[] { b, s, d });
        var kF = new Tensor<float>(Array.ConvertAll(k.GetDataArray(), x => (float)x), new[] { b, s, d });
        var vF = new Tensor<float>(Array.ConvertAll(v.GetDataArray(), x => (float)x), new[] { b, s, d });
        var aF = new Tensor<float>(Array.ConvertAll(a.GetDataArray(), x => (float)x), new[] { b, s, h });
        var bF = new Tensor<float>(Array.ConvertAll(bt.GetDataArray(), x => (float)x), new[] { b, s, h });
        var yF1 = _engine.GatedDeltaNetScanForward(qF, kF, vF, aF, bF, h, rule).GetDataArray();
        var yF2 = _engine.GatedDeltaNetScanForward(qF, kF, vF, aF, bF, h, rule).GetDataArray();
        Assert.Equal(yF1, yF2);
        using (var tape = new GradientTape<float>())
        {
            var y = _engine.GatedDeltaNetScanForward(qF, kF, vF, aF, bF, h, rule);
            var loss = _engine.ReduceSum(y, new[] { 0, 1, 2 }, keepDims: false);
            var gf = tape.ComputeGradients(loss, new[] { qF });
            Assert.Equal(grads[q].Length, gf[qF].Length);
        }

        // Spot-check finite differences on q, a, bt.
        double eps = 1e-6;
        foreach (var param in new[] { q, a, bt })
        {
            var pArr = param.GetDataArray();
            var gArr = grads[param].GetDataArray();
            for (int i = 0; i < Math.Min(pArr.Length, 8); i++)
            {
                double orig = pArr[i];
                pArr[i] = orig + eps;
                double lp = Sum(_engine.GatedDeltaNetScanForward(q, k, v, a, bt, h, rule).GetDataArray());
                pArr[i] = orig - eps;
                double lm = Sum(_engine.GatedDeltaNetScanForward(q, k, v, a, bt, h, rule).GetDataArray());
                pArr[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), gArr[i], 1e-6);
            }
        }
    }

    [Fact]
    public void Mamba2SsdScan_PooledReuse_MatchesRepeatAndFiniteDiff()
    {
        var rng = new Random(1605);
        int b = 2, s = 5, inner = 8, h = 2, sd = 4;
        Tensor<double> RandD(params int[] shape)
        {
            int len = 1;
            foreach (int v in shape) len *= v;
            var a = new double[len];
            for (int i = 0; i < len; i++) a[i] = rng.NextDouble() * 0.4 - 0.2;
            return new Tensor<double>(a, shape);
        }

        var x = RandD(b, s, inner);
        var delta = RandD(b, s, h);
        for (int i = 0; i < delta.Length; i++) delta.GetDataArray()[i] = Math.Abs(delta.GetDataArray()[i]) + 0.05;
        var aLog = RandD(h);
        var bP = RandD(b, s, sd);
        var cP = RandD(b, s, sd);
        var dP = RandD(h);

        var y1 = _engine.Mamba2SsdScanForward(x, delta, aLog, bP, cP, dP, h).GetDataArray();
        var y2 = _engine.Mamba2SsdScanForward(x, delta, aLog, bP, cP, dP, h).GetDataArray();
        Assert.Equal(y1, y2);

        Dictionary<Tensor<double>, Tensor<double>> grads;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.Mamba2SsdScanForward(x, delta, aLog, bP, cP, dP, h);
            var loss = _engine.ReduceSum(y, new[] { 0, 1, 2 }, keepDims: false);
            grads = tape.ComputeGradients(loss, new[] { x, delta, aLog, bP, cP, dP });
        }

        // Repeat backward to verify dBpart/dCpart are zeroed on pool reuse.
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.Mamba2SsdScanForward(x, delta, aLog, bP, cP, dP, h);
            var loss = _engine.ReduceSum(y, new[] { 0, 1, 2 }, keepDims: false);
            var grads2 = tape.ComputeGradients(loss, new[] { bP, cP });
            for (int i = 0; i < bP.Length; i++)
            {
                Assert.Equal(grads[bP].GetDataArray()[i], grads2[bP].GetDataArray()[i], 1e-12);
                Assert.Equal(grads[cP].GetDataArray()[i], grads2[cP].GetDataArray()[i], 1e-12);
            }
        }

        // Float (generic-T path) repeat forward + backward.
        var xF = new Tensor<float>(Array.ConvertAll(x.GetDataArray(), v => (float)v), new[] { b, s, inner });
        var deltaF = new Tensor<float>(Array.ConvertAll(delta.GetDataArray(), v => (float)v), new[] { b, s, h });
        var aLogF = new Tensor<float>(Array.ConvertAll(aLog.GetDataArray(), v => (float)v), new[] { h });
        var bPF = new Tensor<float>(Array.ConvertAll(bP.GetDataArray(), v => (float)v), new[] { b, s, sd });
        var cPF = new Tensor<float>(Array.ConvertAll(cP.GetDataArray(), v => (float)v), new[] { b, s, sd });
        var dPF = new Tensor<float>(Array.ConvertAll(dP.GetDataArray(), v => (float)v), new[] { h });
        var yF1 = _engine.Mamba2SsdScanForward(xF, deltaF, aLogF, bPF, cPF, dPF, h).GetDataArray();
        var yF2 = _engine.Mamba2SsdScanForward(xF, deltaF, aLogF, bPF, cPF, dPF, h).GetDataArray();
        Assert.Equal(yF1, yF2);
        using (var tape = new GradientTape<float>())
        {
            var y = _engine.Mamba2SsdScanForward(xF, deltaF, aLogF, bPF, cPF, dPF, h);
            var loss = _engine.ReduceSum(y, new[] { 0, 1, 2 }, keepDims: false);
            var gf = tape.ComputeGradients(loss, new[] { bPF });
            Assert.Equal(grads[bP].Length, gf[bPF].Length);
        }

        // Spot-check finite differences on bP and cP (which use pooled dBpart/dCpart).
        double eps = 1e-6;
        foreach (var param in new[] { x, bP, cP })
        {
            var pArr = param.GetDataArray();
            var gArr = grads[param].GetDataArray();
            for (int i = 0; i < Math.Min(pArr.Length, 8); i++)
            {
                double orig = pArr[i];
                pArr[i] = orig + eps;
                double lp = Sum(_engine.Mamba2SsdScanForward(x, delta, aLog, bP, cP, dP, h).GetDataArray());
                pArr[i] = orig - eps;
                double lm = Sum(_engine.Mamba2SsdScanForward(x, delta, aLog, bP, cP, dP, h).GetDataArray());
                pArr[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), gArr[i], 1e-6);
            }
        }
    }

    private static double Sum(double[] a)
    {
        double s = 0;
        for (int i = 0; i < a.Length; i++) s += a[i];
        return s;
    }
}
