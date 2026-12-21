using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DevicePrimitives.Cpu;
using AiDotNet.Tensors.Engines.Optimization.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NN.Activations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave36Tests
{
    private static void PoisonPools()
    {
        int[] sizes = { 64, 256, 1024, 4096 };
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

    [Fact]
    public void BlasManaged_BiasAndSkipEpilogue_Float_And_Double_Parity()
    {
        var rng = new Random(3601);
        int m = 17, n = 35, ldc = 40;
        var cF = new float[m * ldc]; var cD = new double[m * ldc];
        var bF = new float[n]; var bD = new double[n];
        var sF = new float[m * n]; var sD = new double[m * n];
        var cInit = new double[m * ldc];
        for (int i = 0; i < cF.Length; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); cF[i] = v; cD[i] = v; cInit[i] = v; }
        for (int i = 0; i < n; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); bF[i] = v; bD[i] = v; }
        for (int i = 0; i < sF.Length; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); sF[i] = v; sD[i] = v; }

        BiasEpilogue.Apply<float>(cF, ldc, m, n, bF);
        BiasEpilogue.Apply<double>(cD, ldc, m, n, bD);
        SkipEpilogue.Apply<float>(cF, ldc, m, n, sF);
        SkipEpilogue.Apply<double>(cD, ldc, m, n, sD);

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double expected = cInit[i * ldc + j] + bD[j] + sD[i * n + j];
                Assert.True(Math.Abs(cF[i * ldc + j] - expected) < 1e-5);
                Assert.True(Math.Abs(cD[i * ldc + j] - expected) < 1e-12);
            }
        }
    }

    [Theory]
    [InlineData(FusedActivationType.ReLU)]
    [InlineData(FusedActivationType.LeakyReLU)]
    [InlineData(FusedActivationType.HardSwish)]
    [InlineData(FusedActivationType.HardSigmoid)]
    [InlineData(FusedActivationType.HardTanh)]
    [InlineData(FusedActivationType.ReLU6)]
    [InlineData(FusedActivationType.SoftSign)]
    public void BlasManaged_ActivationEpilogue_Float_And_Double_Parity(FusedActivationType act)
    {
        var rng = new Random(3602 + (int)act);
        int m = 13, n = 35, ldc = 38;
        var cF = new float[m * ldc]; var cD = new double[m * ldc];
        for (int i = 0; i < cF.Length; i++) { float v = (float)(rng.NextDouble() * 10.0 - 5.0); cF[i] = v; cD[i] = v; }

        ActivationEpilogue.Apply<float>(cF, ldc, m, n, act);
        ActivationEpilogue.Apply<double>(cD, ldc, m, n, act);

        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                Assert.True(Math.Abs(cF[i * ldc + j] - cD[i * ldc + j]) < 1e-4, $"{act} mismatch at ({i},{j})");
    }

    [Fact]
    public void NN_Activations_Float_And_Double_Parity()
    {
        var rng = new Random(3603);
        int b = 12, d = 36;
        var aF = new float[b * d]; var aD = new double[b * d];
        for (int i = 0; i < aF.Length; i++) { float v = (float)(rng.NextDouble() * 4.0 - 2.0); aF[i] = v; aD[i] = v; }
        var tF = new Tensor<float>(aF, new[] { b, d });
        var tD = new Tensor<double>(aD, new[] { b, d });

        var hsF = Activations.Hardshrink(tF, 0.5);
        var hsD = Activations.Hardshrink(tD, 0.5);
        var thF = Activations.Threshold(tF, 0.25, -1.0);
        var thD = Activations.Threshold(tD, 0.25, -1.0);
        var rgF = Activations.ReGLU(tF);
        var rgD = Activations.ReGLU(tD);
        var sgF = Activations.SwiGLU(tF);
        var sgD = Activations.SwiGLU(tD);
        var ggF = Activations.GEGLU(tF);
        var ggD = Activations.GEGLU(tD);

        for (int i = 0; i < aF.Length; i++)
        {
            Assert.True(Math.Abs(hsF.AsSpan()[i] - hsD.AsSpan()[i]) < 1e-5);
            Assert.True(Math.Abs(thF.AsSpan()[i] - thD.AsSpan()[i]) < 1e-5);
        }
        for (int i = 0; i < rgF.Length; i++)
        {
            Assert.True(Math.Abs(rgF.AsSpan()[i] - rgD.AsSpan()[i]) < 1e-5);
            Assert.True(Math.Abs(sgF.AsSpan()[i] - sgD.AsSpan()[i]) < 1e-5);
            Assert.True(Math.Abs(ggF.AsSpan()[i] - ggD.AsSpan()[i]) < 1e-5);
        }
    }

    [Fact]
    public void FactoredOptimizers_Adafactor_And_Muon_PoisonedPool_FiniteAndConvergent()
    {
        PoisonPools();
        var rng = new Random(3604);
        int rows = 16, cols = 24;
        var pAda = new float[rows * cols];
        var gAda = new float[rows * cols];
        var pMuon = new float[rows * cols];
        var gMuon = new float[rows * cols];
        for (int i = 0; i < pAda.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 2.0 - 1.0);
            pAda[i] = v; pMuon[i] = v;
        }

        var adafactor = new AdafactorOptimizer();
        adafactor.AddShapedParameter(new[] { rows, cols }, pAda, gAda, new Dictionary<string, double> { ["lr"] = 0.05, ["weight_decay"] = 0.01 });

        var muon = new MuonOptimizer();
        muon.AddShapedParameter(new[] { rows, cols }, pMuon, gMuon, new Dictionary<string, double> { ["lr"] = 0.02, ["weight_decay"] = 0.01 });

        double normAda0 = 0, normMuon0 = 0;
        for (int i = 0; i < pAda.Length; i++) { normAda0 += pAda[i] * pAda[i]; normMuon0 += pMuon[i] * pMuon[i]; }

        for (int step = 0; step < 5; step++)
        {
            PoisonPools();
            for (int i = 0; i < pAda.Length; i++) { gAda[i] = pAda[i]; gMuon[i] = pMuon[i]; }
            adafactor.Step();
            muon.Step();
        }

        double normAda1 = 0, normMuon1 = 0;
        for (int i = 0; i < pAda.Length; i++)
        {
            Assert.False(float.IsNaN(pAda[i]) || float.IsInfinity(pAda[i]));
            Assert.False(float.IsNaN(pMuon[i]) || float.IsInfinity(pMuon[i]));
            normAda1 += pAda[i] * pAda[i];
            normMuon1 += pMuon[i] * pMuon[i];
        }
        Assert.True(normAda1 < normAda0, "Adafactor should shrink quadratic objective");
        Assert.True(normMuon1 < normMuon0, "Muon should shrink quadratic objective");
    }

    [Fact]
    public void CpuDevicePrimitives_Reduce_Scan_Sort_ArgSort_Histogram_Parity()
    {
        PoisonPools();
        var prim = new CpuDevicePrimitives();
        var rng = new Random(3605);
        int rows = 12, cols = 35;
        var aF = new float[rows * cols]; var aD = new double[rows * cols];
        for (int i = 0; i < aF.Length; i++) { float v = (float)(rng.NextDouble() * 4.0 - 2.0); aF[i] = v; aD[i] = v; }
        var tF = new Tensor<float>(aF, new[] { rows, cols });
        var tD = new Tensor<double>(aD, new[] { rows, cols });

        foreach (var kind in new[] { ReductionKind.Sum, ReductionKind.Min, ReductionKind.Max })
        {
            var rAllF = prim.Reduce(tF, axis: -1, kind: kind);
            var rAllD = prim.Reduce(tD, axis: -1, kind: kind);
            Assert.True(Math.Abs(rAllF.AsSpan()[0] - rAllD.AsSpan()[0]) < 1e-3);

            var rAxisF = prim.Reduce(tF, axis: 1, kind: kind);
            var rAxisD = prim.Reduce(tD, axis: 1, kind: kind);
            for (int r = 0; r < rows; r++)
                Assert.True(Math.Abs(rAxisF.AsSpan()[r] - rAxisD.AsSpan()[r]) < 1e-3);

            var sF = prim.Scan(tF, axis: 1, kind: kind, exclusive: false);
            var sD = prim.Scan(tD, axis: 1, kind: kind, exclusive: false);
            for (int i = 0; i < sF.Length; i++)
                Assert.True(Math.Abs(sF.AsSpan()[i] - sD.AsSpan()[i]) < 1e-3);
        }

        var sortedF = prim.Sort(tF, axis: 1, descending: true);
        var sortedD = prim.Sort(tD, axis: 1, descending: true);
        var argF = prim.ArgSort(tF, axis: 1, descending: true);
        var argD = prim.ArgSort(tD, axis: 1, descending: true);
        for (int i = 0; i < sortedF.Length; i++)
        {
            Assert.True(Math.Abs(sortedF.AsSpan()[i] - sortedD.AsSpan()[i]) < 1e-6);
            Assert.Equal(argD.AsSpan()[i], argF.AsSpan()[i]);
        }

        var histF = prim.Histogram(tF, bins: 10, lo: -2f, hi: 2f);
        var histD = prim.Histogram(tD, bins: 10, lo: -2.0, hi: 2.0);
        for (int b = 0; b < 10; b++)
            Assert.Equal(histD.AsSpan()[b], histF.AsSpan()[b]);
    }
}
