using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Distributions.Transforms;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NN.Pruning;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave37Tests
{
    private static void PoisonIntPool()
    {
        int[] sizes = { 64, 256, 1024, 4096 };
        var list = new List<int[]>();
        foreach (int s in sizes)
        {
            var a = ArrayPool<int>.Shared.Rent(s);
            a.AsSpan().Fill(-999999);
            list.Add(a);
        }
        foreach (var a in list) ArrayPool<int>.Shared.Return(a);
    }

    [Fact]
    public void BlasManaged_OutputScale_And_DropoutEpilogue_ExactParity()
    {
        var rng = new Random(3701);
        int m = 13, n = 35, ldc = 38;
        var cF = new float[m * ldc]; var cD = new double[m * ldc];
        var init = new double[m * ldc];
        for (int i = 0; i < cF.Length; i++) { float v = (float)(rng.NextDouble() * 4.0 - 2.0); cF[i] = v; cD[i] = v; init[i] = v; }

        OutputScaleEpilogue.Apply<float>(cF, ldc, m, n, 0.75f);
        OutputScaleEpilogue.Apply<double>(cD, ldc, m, n, 0.75);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                Assert.True(Math.Abs(cF[i * ldc + j] - init[i * ldc + j] * 0.75) < 1e-5);
                Assert.True(Math.Abs(cD[i * ldc + j] - init[i * ldc + j] * 0.75) < 1e-12);
            }

        uint seed = 0x12345678u;
        var dF = (float[])cF.Clone();
        var dD = (double[])cD.Clone();
        DropoutEpilogue.Apply<float>(dF, ldc, m, n, seed);
        DropoutEpilogue.Apply<double>(dD, ldc, m, n, seed);

        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                uint h = seed ^ ((uint)i * 0x9E3779B1u) ^ ((uint)j * 0x85EBCA77u);
                h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13;
                bool keep = (h & 1u) == 1u;
                double expF = keep ? 2.0 * cF[i * ldc + j] : 0.0;
                double expD = keep ? 2.0 * cD[i * ldc + j] : 0.0;
                Assert.Equal((float)expF, dF[i * ldc + j]);
                Assert.Equal(expD, dD[i * ldc + j]);
            }
    }

    [Fact]
    public void Pruning_L1_Ln_Random_Global_Float_And_Double_Parity()
    {
        PoisonIntPool();
        var rng = new Random(3702);
        int rows = 16, cols = 35;
        var aF = new float[rows * cols]; var aD = new double[rows * cols];
        for (int i = 0; i < aF.Length; i++) { float v = (float)(rng.NextDouble() * 4.0 - 2.0); aF[i] = v; aD[i] = v; }
        var tF = new Tensor<float>(aF, new[] { rows, cols });
        var tD = new Tensor<double>(aD, new[] { rows, cols });

        var l1F = Pruning.L1Unstructured(tF, 0.3);
        var l1D = Pruning.L1Unstructured(tD, 0.3);
        Assert.Equal(l1D.KeptCount, l1F.KeptCount);
        for (int i = 0; i < aF.Length; i++) Assert.Equal(l1D.IsKept(i), l1F.IsKept(i));

        foreach (int norm in new[] { 1, 2, 3 })
        {
            var lnF = Pruning.LnStructured(tF, 0.25, norm, dim: 0);
            var lnD = Pruning.LnStructured(tD, 0.25, norm, dim: 0);
            Assert.Equal(lnD.KeptCount, lnF.KeptCount);
            for (int i = 0; i < aF.Length; i++) Assert.Equal(lnD.IsKept(i), lnF.IsKept(i));
        }

        var rF = Pruning.RandomUnstructured(tF, 0.4, seed: 42);
        Assert.Equal(aF.Length - (int)Math.Round(0.4 * aF.Length), rF.KeptCount);

        var gF = Pruning.GlobalUnstructured(new[] { tF }, 0.3);
        Assert.Equal(l1F.KeptCount, gF[0].KeptCount);
    }

    [Fact]
    public void SparseRouting_TopKMix_Backward_PoisonedPool_Parity()
    {
        PoisonIntPool();
        var engine = new CpuEngine();
        var rng = new Random(3703);
        int rows = 32, numEntries = 16, k = 4, channels = 35;
        var tblF = new float[numEntries * channels]; var tblD = new double[numEntries * channels];
        var wF = new float[rows * k]; var wD = new double[rows * k];
        var idx = new int[rows * k];
        for (int i = 0; i < tblF.Length; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); tblF[i] = v; tblD[i] = v; }
        for (int i = 0; i < wF.Length; i++) { float v = (float)(rng.NextDouble()); wF[i] = v; wD[i] = v; idx[i] = rng.Next(numEntries); }

        var tTblF = new Tensor<float>(tblF, new[] { numEntries, channels });
        var tWF = new Tensor<float>(wF, new[] { rows, k });
        var tIdx = new Tensor<int>(idx, new[] { rows, k });
        var tTblD = new Tensor<double>(tblD, new[] { numEntries, channels });
        var tWD = new Tensor<double>(wD, new[] { rows, k });

        Dictionary<Tensor<float>, Tensor<float>> gF;
        using (var tape = new GradientTape<float>())
        {
            var y = engine.TopKWeightedRowMix(tTblF, tIdx, tWF);
            var loss = engine.ReduceSum(y, null);
            gF = tape.ComputeGradients(loss, new[] { tTblF, tWF });
        }
        Dictionary<Tensor<double>, Tensor<double>> gD;
        using (var tape = new GradientTape<double>())
        {
            var y = engine.TopKWeightedRowMix(tTblD, tIdx, tWD);
            var loss = engine.ReduceSum(y, null);
            gD = tape.ComputeGradients(loss, new[] { tTblD, tWD });
        }

        for (int i = 0; i < tblF.Length; i++)
            Assert.True(Math.Abs(gF[tTblF].AsSpan()[i] - gD[tTblD].AsSpan()[i]) < 1e-4);
        for (int i = 0; i < wF.Length; i++)
            Assert.True(Math.Abs(gF[tWF].AsSpan()[i] - gD[tWD].AsSpan()[i]) < 1e-4);
    }

    [Fact]
    public void FlowAndAdditionalTransforms_Parity()
    {
        var rng = new Random(3704);
        int batch = 16, d = 35;
        var u = new float[d]; var w = new float[d];
        for (int i = 0; i < d; i++) { u[i] = (float)(rng.NextDouble() * 0.2 - 0.1); w[i] = (float)(rng.NextDouble() * 0.2 - 0.1); }
        var x = new float[batch * d];
        var lpBase = new float[batch];
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int b = 0; b < batch; b++) lpBase[b] = -1.5f;

        var planar = new PlanarFlowTransform(u, w, 0.1f);
        var y = planar.Forward(x);
        var ldj = planar.LogAbsDetJacobian(x, y);
        var score = planar.ScoreFromBase(x, lpBase);
        for (int b = 0; b < batch; b++)
        {
            float sumLdj = 0f;
            for (int i = 0; i < d; i++) sumLdj += ldj[b * d + i];
            Assert.True(Math.Abs(score[b] - (lpBase[b] - sumLdj)) < 1e-4f);
        }

        var sm = new SoftmaxTransform(d);
        var smOut = sm.Forward(x);
        for (int b = 0; b < batch; b++)
        {
            float s = 0f;
            for (int i = 0; i < d; i++) s += smOut[b * d + i];
            Assert.True(Math.Abs(s - 1f) < 1e-5f);
        }

        var sb = new StickBreakingTransform(10);
        var sbIn = new float[batch * 9];
        for (int i = 0; i < sbIn.Length; i++) sbIn[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var sbOut = sb.Forward(sbIn);
        var sbInv = sb.Inverse(sbOut);
        for (int i = 0; i < sbIn.Length; i++)
            Assert.True(Math.Abs(sbIn[i] - sbInv[i]) < 1e-4f);

        var absOut = AbsTransform.Instance.Forward(x);
        for (int i = 0; i < x.Length; i++) Assert.Equal(MathF.Abs(x[i]), absOut[i]);
    }
}
