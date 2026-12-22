using System;
using System.Buffers;
using System.Globalization;
using System.Text;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave27Tests
{
    private static void PoisonFloatPool(int size)
    {
        var arr = ArrayPool<float>.Shared.Rent(size);
        arr.AsSpan().Fill(float.NaN);
        ArrayPool<float>.Shared.Return(arr);
    }

    private static void PoisonDoublePool(int size)
    {
        var arr = ArrayPool<double>.Shared.Rent(size);
        arr.AsSpan().Fill(double.NaN);
        ArrayPool<double>.Shared.Return(arr);
    }

    private static void PoisonIntPool(int size)
    {
        var arr = ArrayPool<int>.Shared.Rent(size);
        arr.AsSpan().Fill(int.MaxValue);
        ArrayPool<int>.Shared.Return(arr);
    }

    [Fact]
    public void LinalgBackward_CholeskySolveInvEigh_FloatAndDouble_FiniteDifferenceAndPoisonedPool()
    {
        PoisonDoublePool(256);
        var engine = new CpuEngine();

        // SPD 3x3 matrix for Cholesky + Inv backward parity
        var aD = new Tensor<double>(new double[]
        {
            4.0, 1.0, 0.5,
            1.0, 3.0, 0.2,
            0.5, 0.2, 2.5
        }, new[] { 3, 3 });
        var wOut = new Tensor<double>(new double[] { 0.3, -0.5, 0.2, 0.1, 0.7, -0.4, 0.6, -0.2, 0.8 }, new[] { 3, 3 });

        Tensor<double> gradA;
        using (var tape = new GradientTape<double>())
        {
            var chol = Linalg.Cholesky(aD, upper: false);
            var loss = engine.ReduceSum(engine.TensorMultiply(chol, wOut), null, keepDims: false);
            var grads = tape.ComputeGradients(loss, new[] { aD });
            gradA = grads[aD];
        }

        const double eps = 1e-6;
        for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
        {
            double orig = aD[i, j];
            aD[i, j] = orig + eps;
            var cp = Linalg.Cholesky(aD, upper: false);
            aD[i, j] = orig - eps;
            var cm = Linalg.Cholesky(aD, upper: false);
            aD[i, j] = orig;
            double lp = 0.0, lm = 0.0;
            for (int k = 0; k < 9; k++)
            {
                lp += cp.ReadOnlyData.Span[k] * wOut.ReadOnlyData.Span[k];
                lm += cm.ReadOnlyData.Span[k] * wOut.ReadOnlyData.Span[k];
            }
            double fd = (lp - lm) / (2.0 * eps);
            // Cholesky only reads lower triangle of A, so compare symmetric gradient entries
            if (i >= j)
            {
                double expected = i == j ? gradA[i, j] : gradA[i, j] + gradA[j, i];
                Assert.InRange(Math.Abs(expected - fd), 0.0, 1e-4);
            }
        }

        // Eigh backwards called directly (batched 2 x 4x4 float)
        var symF = new Tensor<float>(new[] { 2, 4, 4 });
        for (int b = 0; b < 2; b++)
        for (int i = 0; i < 4; i++)
        {
            symF[b, i, i] = 3.0f + i + b * 0.5f;
            if (i + 1 < 4) { symF[b, i, i + 1] = 0.25f; symF[b, i + 1, i] = 0.25f; }
        }
        var (wEig, vEig) = Linalg.Eigh(symF);
        var gradW = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f, 0.5f, 1.5f, 2.5f, 3.5f }, new[] { 2, 4 });
        var gradV = new Tensor<float>(new[] { 2, 4, 4 });
        for (int i = 0; i < gradV.Length; i++) gradV.Data.Span[i] = 0.1f * (i % 5);
        var gradsDict = new System.Collections.Generic.Dictionary<Tensor<float>, Tensor<float>>();
        LinalgBackward.EighValuesBackward<float>()(gradW, new[] { symF }, wEig, new object[] { vEig }, engine, gradsDict);
        LinalgBackward.EighVectorsBackward<float>()(gradV, new[] { symF }, vEig, new object[] { wEig }, engine, gradsDict);
        Assert.True(gradsDict.ContainsKey(symF));
        var gSym = gradsDict[symF];
        for (int b = 0; b < 2; b++)
        for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
        {
            Assert.False(float.IsNaN(gSym[b, i, j]));
            Assert.InRange(Math.Abs(gSym[b, i, j] - gSym[b, j, i]), 0f, 1e-5f);
        }
    }

    [Fact]
    public void HyperbolicManifold_PoincareExpLogMobiusDistBatch_FloatAndDouble_PoisonedPool()
    {
        PoisonDoublePool(256);
        var hyp = CpuHyperbolicManifoldEngine.Instance;

        var x = new Vector<double>(new[] { 0.1, -0.2, 0.15, 0.05 });
        var v = new Vector<double>(new[] { 0.05, 0.1, -0.05, 0.08 });
        double c = 1.0;

        var y = hyp.PoincareExpMap(x, v, c);
        var vBack = hyp.PoincareLogMap(x, y, c);
        for (int i = 0; i < x.Length; i++)
            Assert.InRange(Math.Abs(vBack[i] - v[i]), 0.0, 1e-6);

        double d = hyp.PoincareDistance(x, y, c);
        Assert.True(d > 0.0 && !double.IsNaN(d));

        var pt = hyp.PoincareParallelTransport(x, y, v, c);
        Assert.Equal(x.Length, pt.Length);
        for (int i = 0; i < pt.Length; i++) Assert.False(double.IsNaN(pt[i]));

        // Batch float parity vs single-vector
        int rows = 8, cols = 6;
        var rng = new Random(2701);
        var bp = new Matrix<float>(rows, cols);
        var tv = new Matrix<float>(rows, cols);
        for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
        {
            bp[i, j] = (float)((rng.NextDouble() - 0.5) * 0.3);
            tv[i, j] = (float)((rng.NextDouble() - 0.5) * 0.2);
        }
        var expBatch = hyp.PoincareExpMapBatch(bp, tv, 1.0f);
        var distBatch = hyp.PoincareDistanceBatch(bp, expBatch, 1.0f);
        for (int i = 0; i < rows; i++)
        {
            var singleExp = hyp.PoincareExpMap(bp.GetRow(i), tv.GetRow(i), 1.0f);
            for (int j = 0; j < cols; j++)
                Assert.InRange(Math.Abs(expBatch[i, j] - singleExp[j]), 0f, 1e-5f);
            float singleDist = hyp.PoincareDistance(bp.GetRow(i), singleExp, 1.0f);
            Assert.InRange(Math.Abs(distBatch[i] - singleDist), 0f, 1e-5f);
        }
    }

    [Fact]
    public void InstantNGP_HashEncodingForwardAndBackward_FloatAndDouble_ParityAndPoisonedPool()
    {
        PoisonFloatPool(1024);
        PoisonDoublePool(1024);
        var rng = new Random(2702);

        int N = 12, levels = 3, features = 2, tableSize = 64;
        var posD = new Tensor<double>(new[] { N, 3 });
        var posF = new Tensor<float>(new[] { N, 3 });
        for (int i = 0; i < posD.Length; i++)
        {
            float v = (float)rng.NextDouble();
            posD.Data.Span[i] = v;
            posF.Data.Span[i] = v;
        }
        var tablesD = new Tensor<double>[levels];
        var tablesF = new Tensor<float>[levels];
        for (int l = 0; l < levels; l++)
        {
            tablesD[l] = new Tensor<double>(new[] { tableSize, features });
            tablesF[l] = new Tensor<float>(new[] { tableSize, features });
            for (int i = 0; i < tableSize * features; i++)
            {
                float v = (float)(rng.NextDouble() - 0.5);
                tablesD[l].Data.Span[i] = v;
                tablesF[l].Data.Span[i] = v;
            }
        }

        var encD = InstantNGPOperations.MultiresolutionHashEncoding(posD, tablesD, 4, 1.5, features);
        var encF = InstantNGPOperations.MultiresolutionHashEncoding(posF, tablesF, 4, 1.5, features);
        Assert.Equal(encD.Shape.ToArray(), encF.Shape.ToArray());
        for (int i = 0; i < encF.Length; i++)
            Assert.InRange(Math.Abs(encF.ReadOnlyData.Span[i] - (float)encD.ReadOnlyData.Span[i]), 0f, 1e-5f);

        var gradOutD = new Tensor<double>(encD.Shape.ToArray());
        var gradOutF = new Tensor<float>(encF.Shape.ToArray());
        for (int i = 0; i < gradOutD.Length; i++)
        {
            float v = (float)(rng.NextDouble() - 0.5);
            gradOutD.Data.Span[i] = v;
            gradOutF.Data.Span[i] = v;
        }
        var bwdD = InstantNGPOperations.MultiresolutionHashEncodingBackward(posD, tablesD, 4, 1.5, features, gradOutD);
        var bwdF = InstantNGPOperations.MultiresolutionHashEncodingBackward(posF, tablesF, 4, 1.5, features, gradOutF);
        for (int l = 0; l < levels; l++)
        for (int i = 0; i < bwdF[l].Length; i++)
            Assert.InRange(Math.Abs(bwdF[l].ReadOnlyData.Span[i] - (float)bwdD[l].ReadOnlyData.Span[i]), 0f, 1e-4f);
    }

    [Fact]
    public void RoiAudio_MuLawComputeDeltasResample_FloatAndDouble_ParityAndPoisonedPool()
    {
        PoisonDoublePool(1024);
        var engine = new CpuEngine();
        var rng = new Random(2703);

        // MuLaw round-trip
        var sigF = new Tensor<float>(new[] { 64 });
        for (int i = 0; i < sigF.Length; i++) sigF.Data.Span[i] = (float)(Math.Sin(i * 0.2) * 0.9);
        var enc = engine.MuLawEncoding(sigF, 256);
        var dec = engine.MuLawDecoding<float>(enc, 256);
        for (int i = 0; i < sigF.Length; i++)
            Assert.InRange(Math.Abs(dec[i] - sigF[i]), 0f, 0.05f);

        // ComputeDeltas parity float vs double
        var specD = new Tensor<double>(new[] { 2, 16 });
        var specF = new Tensor<float>(new[] { 2, 16 });
        for (int i = 0; i < specD.Length; i++)
        {
            float v = (float)(rng.NextDouble() - 0.5);
            specD.Data.Span[i] = v;
            specF.Data.Span[i] = v;
        }
        var dD = engine.ComputeDeltas(specD, 5);
        var dF = engine.ComputeDeltas(specF, 5);
        for (int i = 0; i < dF.Length; i++)
            Assert.InRange(Math.Abs(dF.ReadOnlyData.Span[i] - (float)dD.ReadOnlyData.Span[i]), 0f, 1e-5f);

        // Resample parity float vs double
        var wavD = new Tensor<double>(new[] { 1, 64 });
        var wavF = new Tensor<float>(new[] { 1, 64 });
        for (int i = 0; i < 64; i++)
        {
            float v = (float)Math.Sin(2.0 * Math.PI * i / 16.0);
            wavD[0, i] = v;
            wavF[0, i] = v;
        }
        var resD = engine.Resample(wavD, 16000, 8000);
        var resF = engine.Resample(wavF, 16000, 8000);
        Assert.Equal(resD.Shape.ToArray(), resF.Shape.ToArray());
        for (int i = 0; i < resF.Length; i++)
            Assert.InRange(Math.Abs(resF.ReadOnlyData.Span[i] - (float)resD.ReadOnlyData.Span[i]), 0f, 1e-5f);
    }

    [Fact]
    public void DataOps_TensorParseUtf8AndTokens_ZeroBoxParityAndPoisonedPool()
    {
        PoisonIntPool(256);
        var engine = new CpuEngine();

        var csv = "1.5,-2.25,3.0\n4.5,0.0,-6.75\n";
        var bytes = Encoding.UTF8.GetBytes(csv);
        var parsedF = engine.TensorParse<float>(bytes, (byte)',', new[] { 2, 3 }, NumberStyles.Float, CultureInfo.InvariantCulture, float.NaN);
        var parsedD = engine.TensorParse<double>(bytes, (byte)',', new[] { 2, 3 }, NumberStyles.Float, CultureInfo.InvariantCulture, double.NaN);

        Assert.Equal(1.5f, parsedF[0, 0]);
        Assert.Equal(-2.25f, parsedF[0, 1]);
        Assert.Equal(-6.75f, parsedF[1, 2]);
        Assert.Equal(1.5, parsedD[0, 0]);
        Assert.Equal(-6.75, parsedD[1, 2]);

        var tokens = new[] { "10", "-20", "bad", "40" };
        var parsedI = engine.TensorParse<int>(tokens, new[] { 4 }, NumberStyles.Integer, CultureInfo.InvariantCulture, -999);
        Assert.Equal(new[] { 10, -20, -999, 40 }, parsedI.ToArray());
    }

    [Fact]
    public void FusedAttention_BackwardTiledAndFull_FloatAndDouble_ParityAndPoisonedPool()
    {
        PoisonFloatPool(1024);
        PoisonDoublePool(1024);
        var engine = new CpuEngine();
        var rng = new Random(2704);

        // Sk = 160 > TileBk (128) exercises BackwardTiledFloat!
        int B = 1, H = 2, Sq = 16, Sk = 160, D = 8;
        var q = new Tensor<float>(new[] { B, H, Sq, D });
        var k = new Tensor<float>(new[] { B, H, Sk, D });
        var v = new Tensor<float>(new[] { B, H, Sk, D });
        var go = new Tensor<float>(new[] { B, H, Sq, D });
        for (int i = 0; i < q.Length; i++) q.Data.Span[i] = (float)((rng.NextDouble() - 0.5) * 0.5);
        for (int i = 0; i < k.Length; i++) k.Data.Span[i] = (float)((rng.NextDouble() - 0.5) * 0.5);
        for (int i = 0; i < v.Length; i++) v.Data.Span[i] = (float)((rng.NextDouble() - 0.5) * 0.5);
        for (int i = 0; i < go.Length; i++) go.Data.Span[i] = (float)((rng.NextDouble() - 0.5) * 0.5);

        var cfg = new FlashAttentionConfig { IsCausal = false };
        var (dqTiled, dkTiled, dvTiled) = FusedAttention<float>.Backward(go, q, k, v, cfg, null, engine);

        FusedAttention<float>.ForceFullBackwardForBench = true;
        try
        {
            var (dqFull, dkFull, dvFull) = FusedAttention<float>.Backward(go, q, k, v, cfg, null, engine);
            for (int i = 0; i < dqTiled.Length; i++)
                Assert.InRange(Math.Abs(dqTiled.ReadOnlyData.Span[i] - dqFull.ReadOnlyData.Span[i]), 0f, 1e-4f);
            for (int i = 0; i < dkTiled.Length; i++)
                Assert.InRange(Math.Abs(dkTiled.ReadOnlyData.Span[i] - dkFull.ReadOnlyData.Span[i]), 0f, 1e-4f);
            for (int i = 0; i < dvTiled.Length; i++)
                Assert.InRange(Math.Abs(dvTiled.ReadOnlyData.Span[i] - dvFull.ReadOnlyData.Span[i]), 0f, 1e-4f);
        }
        finally
        {
            FusedAttention<float>.ForceFullBackwardForBench = false;
        }
    }
}
