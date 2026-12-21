using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Masked;
using AiDotNet.Tensors.LinearAlgebra.Nested;
using AiDotNet.Tensors.NN.Functional;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave35Tests
{
    [Fact]
    public void SortKernels_Sort_Argsort_TopK_Parity()
    {
        var rng = new Random(3501);
        int n = 128;
        var orig = new float[n];
        for (int i = 0; i < n; i++) orig[i] = (float)(rng.NextDouble() * 200.0 - 100.0);

        // SortFloatAscending
        var copy1 = (float[])orig.Clone();
        var refSorted = (float[])orig.Clone();
        Array.Sort(refSorted);
        SortKernels.SortFloatAscending(copy1);
        for (int i = 0; i < n; i++) Assert.Equal(refSorted[i], copy1[i]);

        // SortFloatWithIndicesAscending
        var copy2 = (float[])orig.Clone();
        var idx2 = new int[n];
        for (int i = 0; i < n; i++) idx2[i] = i;
        SortKernels.SortFloatWithIndicesAscending(copy2, idx2);
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(refSorted[i], copy2[i]);
            Assert.Equal(orig[idx2[i]], copy2[i]);
        }

        // TopKFloat (both small k <= n/8 heap path and large k > n/8 full sort path)
        foreach (int k in new[] { 5, 32 })
        {
            var topV = new float[k];
            var topI = new int[k];
            SortKernels.TopKFloat(orig, k, topV, topI);
            for (int i = 0; i < k; i++)
            {
                Assert.Equal(refSorted[n - 1 - i], topV[i]);
                Assert.Equal(orig[topI[i]], topV[i]);
                if (i > 0) Assert.True(topV[i - 1] >= topV[i]);
            }
        }
    }

    [Fact]
    public void Functional_Normalize_PairwiseDistance_Embedding_EmbeddingBag_Parity()
    {
        var rng = new Random(3502);
        int b = 16, d = 35;
        var aF = new float[b * d];
        var cF = new float[b * d];
        var aD = new double[b * d];
        var cD = new double[b * d];
        for (int i = 0; i < aF.Length; i++)
        {
            float v1 = (float)(rng.NextDouble() * 2.0 - 1.0);
            float v2 = (float)(rng.NextDouble() * 2.0 - 1.0);
            aF[i] = v1; aD[i] = v1;
            cF[i] = v2; cD[i] = v2;
        }

        // Normalize L2 (last dim) and L1 (dim 0)
        var nF = Functional.Normalize(new Tensor<float>(aF, new[] { b, d }), p: 2.0, dim: 1);
        var nD = Functional.Normalize(new Tensor<double>(aD, new[] { b, d }), p: 2.0, dim: 1);
        var nFS = nF.AsSpan();
        var nDS = nD.AsSpan();
        for (int r = 0; r < b; r++)
        {
            double normSq = 0;
            for (int j = 0; j < d; j++)
            {
                Assert.True(Math.Abs(nFS[r * d + j] - nDS[r * d + j]) < 1e-5);
                normSq += nDS[r * d + j] * nDS[r * d + j];
            }
            Assert.True(Math.Abs(normSq - 1.0) < 1e-10);
        }

        // PairwiseDistance L2
        var pdF = Functional.PairwiseDistance(new Tensor<float>(aF, new[] { b, d }), new Tensor<float>(cF, new[] { b, d }), p: 2.0, eps: 1e-6);
        var pdD = Functional.PairwiseDistance(new Tensor<double>(aD, new[] { b, d }), new Tensor<double>(cD, new[] { b, d }), p: 2.0, eps: 1e-6);
        for (int r = 0; r < b; r++)
            Assert.True(Math.Abs(pdF.AsSpan()[r] - pdD.AsSpan()[r]) < 1e-4);

        // Embedding + EmbeddingBag (Sum, Mean, Max)
        var idxArr = new[] { 0, 3, 2, 5, 1, 4, 2, 0 };
        var idxT = new Tensor<int>(idxArr, new[] { idxArr.Length });
        var embF = Functional.Embedding(idxT, new Tensor<float>(aF, new[] { b, d }), paddingIdx: 0);
        var embFS = embF.AsSpan();
        for (int j = 0; j < d; j++)
        {
            Assert.Equal(0f, embFS[j]);
            Assert.Equal(aF[3 * d + j], embFS[d + j]);
        }

        int[] offsets = { 0, 3, 6 };
        foreach (var mode in new[] { Functional.EmbeddingBagMode.Sum, Functional.EmbeddingBagMode.Mean, Functional.EmbeddingBagMode.Max })
        {
            var bagF = Functional.EmbeddingBag(idxT, new Tensor<float>(aF, new[] { b, d }), offsets, mode);
            var bagD = Functional.EmbeddingBag(idxT, new Tensor<double>(aD, new[] { b, d }), offsets, mode);
            var bf = bagF.AsSpan();
            var bd = bagD.AsSpan();
            for (int i = 0; i < bf.Length; i++)
                Assert.True(Math.Abs(bf[i] - bd[i]) < 1e-5);
        }
    }

    [Fact]
    public void MaskedOps_Float_And_Double_Parity_WithNaNInMaskedLanes()
    {
        var rng = new Random(3503);
        int n = 131;
        var v1F = new float[n]; var v2F = new float[n];
        var v1D = new double[n]; var v2D = new double[n];
        var m1 = new bool[n]; var m2 = new bool[n];
        for (int i = 0; i < n; i++)
        {
            // Mix full-true bytes, full-false bytes, and partial bytes
            m1[i] = (i < 32) || (i >= 48 && (i % 3 != 0));
            m2[i] = (i < 24) || (i >= 48 && (i % 2 == 0));
            float a = m1[i] ? (float)(rng.NextDouble() * 2.0 - 1.0) : float.NaN;
            float b = m2[i] ? (float)(rng.NextDouble() * 2.0 - 1.0) : float.PositiveInfinity;
            v1F[i] = a; v1D[i] = a;
            v2F[i] = b; v2D[i] = b;
        }

        var mt1F = new MaskedTensor<float>(new Tensor<float>(v1F, new[] { n }), m1);
        var mt2F = new MaskedTensor<float>(new Tensor<float>(v2F, new[] { n }), m2);
        var mt1D = new MaskedTensor<double>(new Tensor<double>(v1D, new[] { n }), m1);
        var mt2D = new MaskedTensor<double>(new Tensor<double>(v2D, new[] { n }), m2);

        double expectedSum = 0;
        int valid1 = 0;
        for (int i = 0; i < n; i++) if (m1[i]) { expectedSum += v1D[i]; valid1++; }
        double expectedMean = expectedSum / valid1;
        double expectedVar = 0;
        for (int i = 0; i < n; i++) if (m1[i]) { double d = v1D[i] - expectedMean; expectedVar += d * d; }
        expectedVar /= valid1;

        Assert.True(Math.Abs(MaskedOps.Sum(mt1F).AsSpan()[0] - expectedSum) < 1e-4);
        Assert.True(Math.Abs(MaskedOps.Sum(mt1D).AsSpan()[0] - expectedSum) < 1e-11);
        Assert.True(Math.Abs(MaskedOps.Var(mt1F).AsSpan()[0] - expectedVar) < 1e-4);
        Assert.True(Math.Abs(MaskedOps.Var(mt1D).AsSpan()[0] - expectedVar) < 1e-11);

        var addF = MaskedOps.Add(mt1F, mt2F);
        var addD = MaskedOps.Add(mt1D, mt2D);
        var mulF = MaskedOps.Multiply(mt1F, mt2F);
        var mulD = MaskedOps.Multiply(mt1D, mt2D);
        int expectedValid = 0;
        for (int i = 0; i < n; i++)
        {
            if (m1[i] && m2[i])
            {
                expectedValid++;
                Assert.True(Math.Abs(addF.Values.AsSpan()[i] - (v1D[i] + v2D[i])) < 1e-5);
                Assert.True(Math.Abs(addD.Values.AsSpan()[i] - (v1D[i] + v2D[i])) < 1e-12);
                Assert.True(Math.Abs(mulF.Values.AsSpan()[i] - (v1D[i] * v2D[i])) < 1e-5);
                Assert.True(Math.Abs(mulD.Values.AsSpan()[i] - (v1D[i] * v2D[i])) < 1e-12);
            }
        }
        Assert.Equal(expectedValid, addF.ValidCount);
        Assert.Equal(expectedValid, mulD.ValidCount);
    }

    [Fact]
    public void NestedOps_Add_Linear_LogSoftmax_GeLU_SiLU_Parity()
    {
        var rng = new Random(3504);
        int feat = 35;
        int[] lens = { 5, 9, 4 };
        var rowsF = new List<Tensor<float>>();
        var rowsD = new List<Tensor<double>>();
        foreach (int len in lens)
        {
            var af = new float[len * feat];
            var ad = new double[len * feat];
            for (int i = 0; i < af.Length; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); af[i] = v; ad[i] = v; }
            rowsF.Add(new Tensor<float>(af, new[] { len, feat }));
            rowsD.Add(new Tensor<double>(ad, new[] { len, feat }));
        }
        var ntF = NestedTensor<float>.FromList(rowsF);
        var ntD = NestedTensor<double>.FromList(rowsD);

        var biasF = new float[feat]; var biasD = new double[feat];
        for (int i = 0; i < feat; i++) { float v = (float)(rng.NextDouble() - 0.5); biasF[i] = v; biasD[i] = v; }

        var addF = NestedOps.Add(ntF, new Tensor<float>(biasF, new[] { feat }));
        var addD = NestedOps.Add(ntD, new Tensor<double>(biasD, new[] { feat }));
        var geluF = NestedOps.GeLU(ntF);
        var geluD = NestedOps.GeLU(ntD);
        var siluF = NestedOps.SiLU(ntF);
        var siluD = NestedOps.SiLU(ntD);
        var lsmF = NestedOps.LogSoftmax(ntF);
        var lsmD = NestedOps.LogSoftmax(ntD);

        double maxLsmDiff = 0;
        int worstI = -1;
        for (int i = 0; i < addF.Values.Length; i++)
        {
            Assert.True(Math.Abs(addF.Values.AsSpan()[i] - addD.Values.AsSpan()[i]) < 1e-5);
            Assert.True(Math.Abs(geluF.Values.AsSpan()[i] - geluD.Values.AsSpan()[i]) < 1e-5);
            Assert.True(Math.Abs(siluF.Values.AsSpan()[i] - siluD.Values.AsSpan()[i]) < 1e-5);
            double d = Math.Abs(lsmF.Values.AsSpan()[i] - lsmD.Values.AsSpan()[i]);
            Assert.True(d < 1e-3, $"LogSoftmax diff {d} at i={i}"); // NaN fails here; the max below would skip it
            if (d > maxLsmDiff) { maxLsmDiff = d; worstI = i; }
        }
        // CpuEngine.Softmax<float> uses SIMD FastExp (~7e-4 max relative error in log-space) vs double SoftmaxRowDoubleUnsafe.
        Assert.True(maxLsmDiff < 1e-3, $"maxLsmDiff={maxLsmDiff} at i={worstI}");
    }

    [Fact]
    public void SparseAutograd_PatternPreservingMatMul_Float_And_Double_Parity()
    {
        var rng = new Random(3505);
        int rows = 16, cols = 12, innerK = 35;
        var rIdx = new List<int>();
        var cIdx = new List<int>();
        var valsF = new List<float>();
        var valsD = new List<double>();
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                if (rng.NextDouble() < 0.3)
                {
                    float v = (float)(rng.NextDouble() * 2.0 - 1.0);
                    rIdx.Add(r); cIdx.Add(c); valsF.Add(v); valsD.Add(v);
                }

        var bFData = new float[cols * innerK];
        var bDData = new double[cols * innerK];
        for (int i = 0; i < bFData.Length; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); bFData[i] = v; bDData[i] = v; }

        var aF = new SparseTensor<float>(rows, cols, rIdx.ToArray(), cIdx.ToArray(), valsF.ToArray());
        var bF = new Tensor<float>(bFData, new[] { cols, innerK });
        var aD = new SparseTensor<double>(rows, cols, rIdx.ToArray(), cIdx.ToArray(), valsD.ToArray());
        var bD = new Tensor<double>(bDData, new[] { cols, innerK });

        var engine = new CpuEngine();
        Dictionary<Tensor<float>, Tensor<float>> gradsF;
        using (var tape = new GradientTape<float>())
        {
            var y = SparseAutograd.SparsePatternPreservingMatMulRecord(aF, bF);
            var loss = engine.ReduceSum(y, null);
            gradsF = tape.ComputeGradients(loss, new[] { bF });
        }

        Dictionary<Tensor<double>, Tensor<double>> gradsD;
        using (var tape = new GradientTape<double>())
        {
            var y = SparseAutograd.SparsePatternPreservingMatMulRecord(aD, bD);
            var loss = engine.ReduceSum(y, null);
            gradsD = tape.ComputeGradients(loss, new[] { bD });
        }

        var gbF = gradsF[bF].AsSpan();
        var gbD = gradsD[bD].AsSpan();
        for (int i = 0; i < gbF.Length; i++)
            Assert.True(Math.Abs(gbF[i] - gbD[i]) < 1e-4, $"SparseAutograd dB mismatch at {i}");
    }

    [Fact]
    public void HostElementwiseBackward_Exp_Log_Sqrt_Abs_Clamp_Parity()
    {
        var rng = new Random(3506);
        int n = 131;
        var posF = new float[n]; var posD = new double[n];
        var signedF = new float[n]; var signedD = new double[n];
        for (int i = 0; i < n; i++)
        {
            float p = (float)(0.2 + rng.NextDouble() * 2.0);
            float s = (float)(rng.NextDouble() * 4.0 - 2.0);
            posF[i] = p; posD[i] = p;
            signedF[i] = s; signedD[i] = s;
        }

        var engine = new CpuEngine();
        var xpF = new Tensor<float>(posF, new[] { n });
        var xpD = new Tensor<double>(posD, new[] { n });
        var xsF = new Tensor<float>(signedF, new[] { n });
        var xsD = new Tensor<double>(signedD, new[] { n });

        Dictionary<Tensor<float>, Tensor<float>> gF;
        using (var tape = new GradientTape<float>())
        {
            var a = engine.TensorExp(xpF);
            var b = engine.TensorLog(xpF);
            var c = engine.TensorSqrt(xpF);
            var d = engine.TensorAbs(xsF);
            var e = engine.TensorClamp(xsF, -1.0f, 1.0f);
            var sum = engine.TensorAdd(engine.TensorAdd(engine.TensorAdd(a, b), engine.TensorAdd(c, d)), e);
            var loss = engine.ReduceSum(sum, null);
            gF = tape.ComputeGradients(loss, new[] { xpF, xsF });
        }

        Dictionary<Tensor<double>, Tensor<double>> gD;
        using (var tape = new GradientTape<double>())
        {
            var a = engine.TensorExp(xpD);
            var b = engine.TensorLog(xpD);
            var c = engine.TensorSqrt(xpD);
            var d = engine.TensorAbs(xsD);
            var e = engine.TensorClamp(xsD, -1.0, 1.0);
            var sum = engine.TensorAdd(engine.TensorAdd(engine.TensorAdd(a, b), engine.TensorAdd(c, d)), e);
            var loss = engine.ReduceSum(sum, null);
            gD = tape.ComputeGradients(loss, new[] { xpD, xsD });
        }

        for (int i = 0; i < n; i++)
        {
            Assert.True(Math.Abs(gF[xpF].AsSpan()[i] - gD[xpD].AsSpan()[i]) < 1e-4);
            Assert.True(Math.Abs(gF[xsF].AsSpan()[i] - gD[xsD].AsSpan()[i]) < 1e-4);
        }
    }
}
