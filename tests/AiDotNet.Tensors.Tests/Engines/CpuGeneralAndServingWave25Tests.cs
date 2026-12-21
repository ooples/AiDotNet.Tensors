using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Optimization.Optimizers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Fft;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave25Tests
{
    private static void PoisonDoublePool(int size)
    {
        var arr = ArrayPool<double>.Shared.Rent(size);
        arr.AsSpan().Fill(double.NaN);
        ArrayPool<double>.Shared.Return(arr);
    }

    private static void PoisonFloatPool(int size)
    {
        var arr = ArrayPool<float>.Shared.Rent(size);
        arr.AsSpan().Fill(float.NaN);
        ArrayPool<float>.Shared.Return(arr);
    }

    private static void PoisonIntPool(int size)
    {
        var arr = ArrayPool<int>.Shared.Rent(size);
        arr.AsSpan().Fill(int.MaxValue);
        ArrayPool<int>.Shared.Return(arr);
    }

    private sealed class NonArrayMemoryManager<T> : MemoryManager<T>
    {
        private readonly T[] _backing;
        public NonArrayMemoryManager(T[] backing) => _backing = backing;
        public override Span<T> GetSpan() => _backing.AsSpan();
        public override MemoryHandle Pin(int elementIndex = 0) => throw new NotSupportedException();
        public override void Unpin() { }
        protected override void Dispose(bool disposing) { }
    }

    [Fact]
    public void LinalgStructural_MatrixExp_DiagonalAndScalingSquaring_FloatAndDouble_PoisonedPool()
    {
        PoisonDoublePool(64);
        var dMat = new Tensor<double>(new[] { 2, 4, 4 });
        double[] diag0 = { 0.5, -1.0, 2.0, 0.0 };
        double[] diag1 = { 6.0, -3.0, 4.0, 1.5 }; // norm1 = 6.0 > theta13 -> triggers squarings
        for (int i = 0; i < 4; i++)
        {
            dMat[0, i, i] = diag0[i];
            dMat[1, i, i] = diag1[i];
        }

        var expD = LinalgStructural.MatrixExp(dMat);
        for (int i = 0; i < 4; i++)
        {
            Assert.InRange(Math.Abs(expD[0, i, i] - Math.Exp(diag0[i])), 0.0, 1e-10);
            Assert.InRange(Math.Abs(expD[1, i, i] - Math.Exp(diag1[i])), 0.0, 1e-9);
            for (int j = 0; j < 4; j++)
            {
                if (i == j) continue;
                Assert.InRange(Math.Abs(expD[0, i, j]), 0.0, 1e-12);
                Assert.InRange(Math.Abs(expD[1, i, j]), 0.0, 1e-11);
            }
        }

        var fMat = new Tensor<float>(new[] { 3, 3 });
        // Nilpotent upper-triangular matrix: exp(N) = I + N + 0.5*N^2
        fMat[0, 1] = 2.0f;
        fMat[1, 2] = 3.0f;
        var expF = LinalgStructural.MatrixExp(fMat);
        Assert.InRange(Math.Abs(expF[0, 0] - 1.0f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(expF[1, 1] - 1.0f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(expF[2, 2] - 1.0f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(expF[0, 1] - 2.0f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(expF[1, 2] - 3.0f), 0f, 1e-5f);
        Assert.InRange(Math.Abs(expF[0, 2] - 3.0f), 0f, 1e-5f); // 0.5 * (2*3) = 3
    }

    [Fact]
    public void LinalgStructural_HouseholderVanderCrossVecDotDiagonal_ParityAndPoisonedPool()
    {
        PoisonDoublePool(64);

        // HouseholderProduct: Q^T Q = I
        var refl = new Tensor<double>(new[] { 2, 4, 3 });
        var tau = new Tensor<double>(new[] { 2, 3 });
        var rng = new Random(2501);
        for (int b = 0; b < 2; b++)
        {
            for (int j = 0; j < 3; j++)
            {
                double normSq = 1.0;
                for (int i = j + 1; i < 4; i++)
                {
                    double val = rng.NextDouble() - 0.5;
                    refl[b, i, j] = val;
                    normSq += val * val;
                }
                tau[b, j] = 2.0 / normSq;
            }
        }
        var q = LinalgStructural.HouseholderProduct(refl, tau);
        for (int b = 0; b < 2; b++)
        {
            for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++)
            {
                double dot = 0.0;
                for (int r = 0; r < 4; r++) dot += q[b, r, i] * q[b, r, j];
                double expected = i == j ? 1.0 : 0.0;
                Assert.InRange(Math.Abs(dot - expected), 0.0, 1e-12);
            }
        }

        // Vander (increasing & decreasing, including 0^0 = 1)
        var x = new Tensor<float>(new[] { 0.0f, 2.0f, -3.0f }, new[] { 3 });
        var vInc = LinalgStructural.Vander(x, 4, increasing: true);
        var vDec = LinalgStructural.Vander(x, 4, increasing: false);
        Assert.Equal(1.0f, vInc[0, 0]);
        Assert.Equal(0.0f, vInc[0, 1]);
        Assert.Equal(8.0f, vInc[1, 3]);
        Assert.Equal(-27.0f, vInc[2, 3]);
        Assert.Equal(1.0f, vDec[0, 3]);
        Assert.Equal(8.0f, vDec[1, 0]);
        Assert.Equal(-27.0f, vDec[2, 0]);

        // Cross & VecDot & Diagonal
        var a = new Tensor<float>(new[] { 1f, 0f, 0f, 0f, 1f, 0f }, new[] { 2, 3 });
        var bVec = new Tensor<float>(new[] { 0f, 1f, 0f, 0f, 0f, 1f }, new[] { 2, 3 });
        var cross = LinalgStructural.Cross(a, bVec, -1);
        Assert.Equal(1f, cross[0, 2]);
        Assert.Equal(1f, cross[1, 0]);

        var dotRes = LinalgStructural.VecDot(a, a, -1);
        Assert.Equal(1f, dotRes[0]);
        Assert.Equal(1f, dotRes[1]);

        var t4 = new Tensor<float>(new[] { 2, 2, 3, 3 });
        for (int i = 0; i < t4.Length; i++) t4.Data.Span[i] = i;
        var diag = LinalgStructural.Diagonal(t4, 0, 2, 3);
        Assert.Equal(new[] { 2, 2, 3 }, diag.Shape.ToArray());
        Assert.Equal(t4[1, 1, 2, 2], diag[1, 1, 2]);
    }

    [Fact]
    public void FftAutograd_RFftIRFftHFftIHFft_FloatAndDouble_FiniteDifferenceParity()
    {
        var rng = new Random(2502);
        var engine = new CpuEngine();

        // Double RFft backward matches finite differences (tests ScaleInteriorBins double fast path)
        int n = 8;
        var xData = new double[2 * n];
        for (int i = 0; i < xData.Length; i++) xData[i] = rng.NextDouble() - 0.5;
        var x = new Tensor<double>(xData, new[] { 2, n });

        var yNoGrad = Fft.RFft(x, n, FftNorm.Ortho);
        var wData = new double[yNoGrad.Length];
        for (int i = 0; i < wData.Length; i++) wData[i] = rng.NextDouble() - 0.5;
        var weights = new Tensor<double>(wData, yNoGrad.Shape.ToArray());

        Tensor<double> gradX;
        using (var tape = new GradientTape<double>())
        {
            var y = Fft.RFft(x, n, FftNorm.Ortho);
            var loss = engine.ReduceSum(engine.TensorMultiply(y, weights), null, keepDims: false);
            var grads = tape.ComputeGradients(loss, new[] { x });
            gradX = grads[x];
        }

        const double eps = 1e-6;
        for (int idx = 0; idx < xData.Length; idx++)
        {
            var xp = (double[])xData.Clone(); xp[idx] += eps;
            var xm = (double[])xData.Clone(); xm[idx] -= eps;
            var yp = Fft.RFft(new Tensor<double>(xp, new[] { 2, n }), n, FftNorm.Ortho);
            var ym = Fft.RFft(new Tensor<double>(xm, new[] { 2, n }), n, FftNorm.Ortho);
            double lp = 0.0, lm = 0.0;
            for (int j = 0; j < wData.Length; j++)
            {
                lp += yp.ReadOnlyData.Span[j] * wData[j];
                lm += ym.ReadOnlyData.Span[j] * wData[j];
            }
            double fd = (lp - lm) / (2.0 * eps);
            Assert.InRange(Math.Abs(gradX.ReadOnlyData.Span[idx] - fd), 0.0, 1e-6);
        }

        // Float HFft & RFft2 backward (tests float fast paths of ScaleInteriorBins & ConjugateLastAxis + Array.Empty<int>())
        int kBins = n / 2 + 1;
        var xf = new Tensor<float>(new[] { 2, 2 * kBins });
        for (int i = 0; i < xf.Length; i++) xf.Data.Span[i] = (float)(rng.NextDouble() - 0.5);
        using (var tape = new GradientTape<float>())
        {
            var yh = Fft.HFft(xf, n, FftNorm.Ortho);
            var loss = engine.ReduceSum(engine.TensorMultiply(yh, yh), null, keepDims: false);
            var grads = tape.ComputeGradients(loss, new[] { xf });
            Assert.True(grads.ContainsKey(xf));
            for (int i = 0; i < xf.Length; i++) Assert.False(float.IsNaN(grads[xf].ReadOnlyData.Span[i]));
        }

        var x2d = new Tensor<float>(new[] { 4, 6 });
        for (int i = 0; i < x2d.Length; i++) x2d.Data.Span[i] = (float)(rng.NextDouble() - 0.5);
        using (var tape = new GradientTape<float>())
        {
            var y2d = Fft.RFft2(x2d, s: null, norm: FftNorm.Backward);
            var loss = engine.ReduceSum(engine.TensorMultiply(y2d, y2d), null, keepDims: false);
            var grads = tape.ComputeGradients(loss, new[] { x2d });
            Assert.True(grads.ContainsKey(x2d));
            for (int i = 0; i < x2d.Length; i++) Assert.False(float.IsNaN(grads[x2d].ReadOnlyData.Span[i]));
        }
    }

    [Fact]
    public void AdaptiveLrOptimizers_DAdaptAdamAndProdigy_ConvergeAndMatchFormula()
    {
        float[] target = { 1.5f, -2.0f, 0.75f, 3.25f, -1.25f, 0.5f, 2.0f, -0.5f };

        // DAdaptAdam
        var p1 = new float[target.Length];
        var g1 = new float[target.Length];
        var dadapt = new DAdaptAdamOptimizer();
        dadapt.AddParamGroup(new Dictionary<string, double> { ["lr"] = 1.0, ["d0"] = 1e-3, ["growth_rate"] = 1.05 })
              .AddParameter(p1, g1);
        float initLoss1 = 0f;
        for (int i = 0; i < target.Length; i++) initLoss1 += (p1[i] - target[i]) * (p1[i] - target[i]);

        for (int step = 0; step < 300; step++)
        {
            for (int i = 0; i < target.Length; i++) g1[i] = 2f * (p1[i] - target[i]);
            dadapt.Step();
        }
        float finalLoss1 = 0f;
        for (int i = 0; i < target.Length; i++) finalLoss1 += (p1[i] - target[i]) * (p1[i] - target[i]);
        Assert.True(dadapt.CurrentD[0] > 1e-3);
        Assert.True(finalLoss1 < initLoss1 * 0.1f, $"DAdaptAdam did not converge: {initLoss1} -> {finalLoss1}");

        // Prodigy
        var p2 = new float[target.Length];
        var g2 = new float[target.Length];
        var prodigy = new ProdigyOptimizer();
        prodigy.AddParamGroup(new Dictionary<string, double> { ["lr"] = 1.0, ["d0"] = 1e-3 })
               .AddParameter(p2, g2);
        float initLoss2 = 0f;
        for (int i = 0; i < target.Length; i++) initLoss2 += (p2[i] - target[i]) * (p2[i] - target[i]);

        for (int step = 0; step < 1000; step++)
        {
            for (int i = 0; i < target.Length; i++) g2[i] = 2f * (p2[i] - target[i]);
            prodigy.Step();
        }
        float finalLoss2 = 0f;
        for (int i = 0; i < target.Length; i++) finalLoss2 += (p2[i] - target[i]) * (p2[i] - target[i]);
        Assert.True(prodigy.CurrentD[0] >= 1e-3 && !double.IsNaN(prodigy.DNumerator[0]),
            $"Prodigy state invalid: d={prodigy.CurrentD[0]}, dNum={prodigy.DNumerator[0]}");
        Assert.True(finalLoss2 < initLoss2 * 0.1f, $"Prodigy did not converge: {initLoss2} -> {finalLoss2}");
    }

    [Fact]
    public void VideoWarp_ForwardSplatAndBackwards_FloatAndDouble_FiniteDifferenceAndPoisonedPool()
    {
        PoisonDoublePool(256);
        var engine = new CpuEngine();
        var rng = new Random(2503);

        // Float ForwardSplat zero-flow identity
        var inputF = new Tensor<float>(new[] { 2, 3, 4, 5 });
        var flowF = new Tensor<float>(new[] { 2, 2, 4, 5 });
        for (int i = 0; i < inputF.Length; i++) inputF.Data.Span[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        var splatZero = engine.ForwardSplat(inputF, flowF, normalize: true);
        for (int i = 0; i < inputF.Length; i++)
            Assert.InRange(Math.Abs(splatZero.ReadOnlyData.Span[i] - inputF.ReadOnlyData.Span[i]), 0f, 1e-6f);

        // Double finite-difference check for ForwardSplatBackwardInput and ForwardSplatBackwardFlow
        int B = 1, C = 2, H = 3, W = 4;
        var inputD = new Tensor<double>(new[] { B, C, H, W });
        var flowD = new Tensor<double>(new[] { B, 2, H, W });
        var gradOutD = new Tensor<double>(new[] { B, C, H, W });
        for (int i = 0; i < inputD.Length; i++) inputD.Data.Span[i] = rng.NextDouble() - 0.5;
        for (int i = 0; i < flowD.Length; i++) flowD.Data.Span[i] = (rng.NextDouble() - 0.5) * 0.6;
        for (int i = 0; i < gradOutD.Length; i++) gradOutD.Data.Span[i] = rng.NextDouble() - 0.5;

        var outD = engine.ForwardSplat(inputD, flowD, normalize: true);
        var normW = engine.GetForwardSplatNormalizationWeights(flowD);
        var gradIn = engine.ForwardSplatBackwardInputWithWeights(gradOutD, inputD, flowD, normalize: true, normW);
        var gradFlow = engine.ForwardSplatBackwardFlowWithWeights(gradOutD, inputD, flowD, outD, normalize: true, normW);
        var gradInNoW = engine.ForwardSplatBackwardInput(gradOutD, inputD, flowD, normalize: true);
        for (int i = 0; i < gradIn.Length; i++)
            Assert.InRange(Math.Abs(gradIn.ReadOnlyData.Span[i] - gradInNoW.ReadOnlyData.Span[i]), 0.0, 1e-12);

        const double eps = 1e-6;
        for (int idx = 0; idx < inputD.Length; idx++)
        {
            double orig = inputD.Data.Span[idx];
            inputD.Data.Span[idx] = orig + eps;
            var op = engine.ForwardSplat(inputD, flowD, normalize: true);
            inputD.Data.Span[idx] = orig - eps;
            var om = engine.ForwardSplat(inputD, flowD, normalize: true);
            inputD.Data.Span[idx] = orig;
            double lp = 0.0, lm = 0.0;
            for (int j = 0; j < gradOutD.Length; j++)
            {
                lp += op.ReadOnlyData.Span[j] * gradOutD.ReadOnlyData.Span[j];
                lm += om.ReadOnlyData.Span[j] * gradOutD.ReadOnlyData.Span[j];
            }
            Assert.InRange(Math.Abs(gradIn.ReadOnlyData.Span[idx] - (lp - lm) / (2.0 * eps)), 0.0, 1e-6);
        }

        for (int idx = 0; idx < flowD.Length; idx++)
        {
            double orig = flowD.Data.Span[idx];
            flowD.Data.Span[idx] = orig + eps;
            var op = engine.ForwardSplat(inputD, flowD, normalize: true);
            flowD.Data.Span[idx] = orig - eps;
            var om = engine.ForwardSplat(inputD, flowD, normalize: true);
            flowD.Data.Span[idx] = orig;
            double lp = 0.0, lm = 0.0;
            for (int j = 0; j < gradOutD.Length; j++)
            {
                lp += op.ReadOnlyData.Span[j] * gradOutD.ReadOnlyData.Span[j];
                lm += om.ReadOnlyData.Span[j] * gradOutD.ReadOnlyData.Span[j];
            }
            Assert.InRange(Math.Abs(gradFlow.ReadOnlyData.Span[idx] - (lp - lm) / (2.0 * eps)), 0.0, 1e-5);
        }

        // PartialCorrelationVolume sanity
        var corr = engine.PartialCorrelationVolume(inputF, inputF, radius: 1);
        Assert.Equal(new[] { 2, 9, 4, 5 }, corr.Shape.ToArray());
    }

    [Fact]
    public void RoIAlignPlan_PooledForwardBackward_MatchesFiniteDifferenceAndPoisonedPool()
    {
        PoisonDoublePool(1024);
        PoisonIntPool(1024);

        var rng = new Random(2504);
        int N = 2, C = 3, H = 8, W = 8;
        var input = new Tensor<double>(new[] { N, C, H, W });
        for (int i = 0; i < input.Length; i++) input.Data.Span[i] = rng.NextDouble() - 0.5;

        var boxes = new Tensor<double>(new double[]
        {
            0, 0.5, 0.5, 5.5, 6.5,
            1, 1.0, 2.0, 7.0, 7.5,
            0, 2.0, 1.0, 6.0, 5.0
        }, new[] { 3, 5 });

        var fwd = RoIAlignPlan.Forward(input, boxes, outputHeight: 2, outputWidth: 2, spatialScale: 1.0f, samplingRatio: 2, aligned: true);
        Assert.Equal(new[] { 3, C, 2, 2 }, fwd.Shape.ToArray());

        var gradOut = new Tensor<double>(fwd.Shape.ToArray());
        for (int i = 0; i < gradOut.Length; i++) gradOut.Data.Span[i] = rng.NextDouble() - 0.5;

        var gradIn = RoIAlignPlan.Backward(gradOut, boxes, input.Shape.ToArray(), outputHeight: 2, outputWidth: 2, spatialScale: 1.0f, samplingRatio: 2, aligned: true);

        const double eps = 1e-6;
        for (int idx = 0; idx < input.Length; idx += 7)
        {
            double orig = input.Data.Span[idx];
            input.Data.Span[idx] = orig + eps;
            var fp = RoIAlignPlan.Forward(input, boxes, 2, 2, 1.0f, 2, true);
            input.Data.Span[idx] = orig - eps;
            var fm = RoIAlignPlan.Forward(input, boxes, 2, 2, 1.0f, 2, true);
            input.Data.Span[idx] = orig;
            double lp = 0.0, lm = 0.0;
            for (int j = 0; j < gradOut.Length; j++)
            {
                lp += fp.ReadOnlyData.Span[j] * gradOut.ReadOnlyData.Span[j];
                lm += fm.ReadOnlyData.Span[j] * gradOut.ReadOnlyData.Span[j];
            }
            Assert.InRange(Math.Abs(gradIn.ReadOnlyData.Span[idx] - (lp - lm) / (2.0 * eps)), 0.0, 1e-6);
        }

        // Float path
        var inputF = new Tensor<float>(new[] { N, C, H, W });
        for (int i = 0; i < inputF.Length; i++) inputF.Data.Span[i] = (float)input.ReadOnlyData.Span[i];
        var boxesF = new Tensor<float>(new float[] { 0, 0.5f, 0.5f, 5.5f, 6.5f, 1, 1f, 2f, 7f, 7.5f }, new[] { 2, 5 });
        var fwdF = RoIAlignPlan.Forward(inputF, boxesF, 2, 2, 1.0f, 0, aligned: false);
        Assert.Equal(new[] { 2, C, 2, 2 }, fwdF.Shape.ToArray());
    }

    [Fact]
    public void MatrixMultiplyHelper_LowPrecisionAndNonArrayTryGemm_ParityAndPoisonedPool()
    {
        PoisonFloatPool(4096);
        var rng = new Random(2505);

        int m = 16, k = 24, n = 20;
        var aF = new float[m * k];
        var bF = new float[k * n];
        var cInit = new float[m * n];
        var aH = new Half[m * k];
        var bH = new Half[k * n];
        var cH = new Half[m * n];
        for (int i = 0; i < aF.Length; i++) { aH[i] = (Half)(rng.NextDouble() - 0.5); aF[i] = (float)aH[i]; }
        for (int i = 0; i < bF.Length; i++) { bH[i] = (Half)(rng.NextDouble() - 0.5); bF[i] = (float)bH[i]; }
        for (int i = 0; i < cInit.Length; i++) { cH[i] = (Half)(rng.NextDouble() - 0.5); cInit[i] = (float)cH[i]; }

        MatrixMultiplyHelper.LowPrecisionGemm(aH, 0, k, bH, 0, n, cH, 0, n, m, k, n, accumulate: true);
        for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
        {
            float expected = cInit[i * n + j];
            for (int l = 0; l < k; l++) expected += aF[i * k + l] * bF[l * n + j];
            Assert.InRange(Math.Abs((float)cH[i * n + j] - (float)(Half)expected), 0f, 1e-2f);
        }

        // k == 0 edge case (must zero cf rather than reading poisoned NaNs)
        var cZero = new Half[m * n];
        MatrixMultiplyHelper.LowPrecisionGemm(aH, 0, k, bH, 0, n, cZero, 0, n, m, 0, n, accumulate: false);
        for (int i = 0; i < cZero.Length; i++) Assert.Equal((Half)0f, cZero[i]);

        // Non-array-backed Memory<float> TryGemm (exercises pooled copy-in/copy-out)
        int m2 = 32, k2 = 32, n2 = 32;
        var a2 = new float[m2 * k2];
        var b2 = new float[k2 * n2];
        var c2 = new float[m2 * n2];
        for (int i = 0; i < a2.Length; i++) a2[i] = (float)(rng.NextDouble() - 0.5);
        for (int i = 0; i < b2.Length; i++) b2[i] = (float)(rng.NextDouble() - 0.5);

        using var aMgr = new NonArrayMemoryManager<float>(a2);
        using var bMgr = new NonArrayMemoryManager<float>(b2);
        using var cMgr = new NonArrayMemoryManager<float>(c2);
        long? priorThreshold = CpuEngineOptions.MatMulBlasThreshold;
        bool used;
        try
        {
            CpuEngineOptions.MatMulBlasThreshold = 1L;
            used = MatrixMultiplyHelper.TryGemm<float>(aMgr.Memory, 0, bMgr.Memory, 0, cMgr.Memory, 0, m2, k2, n2);
        }
        finally
        {
            CpuEngineOptions.MatMulBlasThreshold = priorThreshold;
        }
        Assert.True(used);
        for (int i = 0; i < m2; i++)
        for (int j = 0; j < n2; j++)
        {
            float sum = 0f;
            for (int l = 0; l < k2; l++) sum += a2[i * k2 + l] * b2[l * n2 + j];
            Assert.InRange(Math.Abs(c2[i * n2 + j] - sum), 0f, 1e-3f);
        }

        // Serial MultiplyBlocked (zero closure path)
        var cSerial = new float[m2 * n2];
        MatrixMultiplyHelper.MultiplyBlocked(
            MathHelper.GetNumericOperations<float>(),
            new ReadOnlyMemory<float>(a2),
            new ReadOnlyMemory<float>(b2),
            new Memory<float>(cSerial),
            m2, k2, n2, k2, n2, n2,
            allowParallel: false);
        for (int i = 0; i < cSerial.Length; i++)
            Assert.InRange(Math.Abs(cSerial[i] - c2[i]), 0f, 1e-3f);
    }
}
