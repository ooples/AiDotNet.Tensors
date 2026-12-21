using System;
using System.Buffers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Fft;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Parity, pooled-buffer reuse, edge-case, and autodiff regression tests for Wave 23
/// (Stft.Forward/Inverse, Linalg.VectorNorm/MatrixNorm, CpuEngine.TensorIndex,
/// CpuEngine.TensorConvolution, SparseTensor.Smm/Indices, and CpuEngine.TorchPool).
/// </summary>
public class CpuGeneralAndServingWave23Tests
{
    private readonly CpuEngine _engine = new CpuEngine();

    private static float[] RandF(Random rng, int n, float scale = 2f, float offset = -1f)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)rng.NextDouble() * scale + offset;
        return a;
    }

    private static double[] RandD(Random rng, int n, double scale = 2.0, double offset = -1.0)
    {
        var a = new double[n];
        for (int i = 0; i < n; i++) a[i] = rng.NextDouble() * scale + offset;
        return a;
    }

    private static void PoisonDoublePool(int size)
    {
        var buf = ArrayPool<double>.Shared.Rent(size);
        buf.AsSpan().Fill(double.NaN);
        ArrayPool<double>.Shared.Return(buf);
    }

    private static void PoisonIntPool(int size)
    {
        var buf = ArrayPool<int>.Shared.Rent(size);
        buf.AsSpan().Fill(int.MaxValue);
        ArrayPool<int>.Shared.Return(buf);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Stft_ForwardAndInverse_ReconstructAndSurvivePoisonedPool(bool returnComplex)
    {
        var rng = new Random(2301 + (returnComplex ? 1 : 0));
        int batch = 2, sigLen = 256, nFft = 64, hop = 16;
        var sigD = RandD(rng, batch * sigLen);
        var sigF = Array.ConvertAll(sigD, v => (float)v);
        var winD = new double[nFft];
        for (int i = 0; i < nFft; i++) winD[i] = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / nFft);
        var winF = Array.ConvertAll(winD, v => (float)v);

        PoisonDoublePool(2048);
        var specF = Stft.Forward(new Tensor<float>(sigF, new[] { batch, sigLen }), nFft, hop, nFft,
            new Tensor<float>(winF, new[] { nFft }), center: true, padMode: AiDotNet.Tensors.LinearAlgebra.Fft.PadMode.Reflect, normalized: false, onesided: true, returnComplex: returnComplex);
        var specD = Stft.Forward(new Tensor<double>(sigD, new[] { batch, sigLen }), nFft, hop, nFft,
            new Tensor<double>(winD, new[] { nFft }), center: true, padMode: AiDotNet.Tensors.LinearAlgebra.Fft.PadMode.Reflect, normalized: false, onesided: true, returnComplex: returnComplex);

        Assert.Equal(specD.Shape.ToArray(), specF.Shape.ToArray());
        for (int i = 0; i < specF.Length; i++)
            Assert.True(Math.Abs(specF[i] - specD[i]) < 1e-4, $"STFT mismatch at {i}");

        if (returnComplex)
        {
            PoisonDoublePool(2048);
            var reconF = Stft.Inverse(specF, nFft, hop, nFft, new Tensor<float>(winF, new[] { nFft }), center: true, normalized: false, onesided: true, length: sigLen);
            for (int i = 0; i < sigLen * batch; i++)
                Assert.True(Math.Abs(reconF[i] - sigF[i]) < 1e-4, $"ISTFT reconstruction mismatch at {i}");
        }
    }

    [Theory]
    [InlineData(2.0)]
    [InlineData(1.0)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    [InlineData(0.0)]
    [InlineData(3.0)]
    public void LinalgVectorNorm_GlobalAndAxisReductions_MatchReference(double ord)
    {
        var rng = new Random(2310 + (int)(double.IsInfinity(ord) ? (ord > 0 ? 99 : 98) : ord * 10));
        int d0 = 4, d1 = 6, d2 = 5;
        var aD = RandD(rng, d0 * d1 * d2);
        aD[3] = 0.0;
        var aF = Array.ConvertAll(aD, v => (float)v);

        var tF = new Tensor<float>(aF, new[] { d0, d1, d2 });
        var tD = new Tensor<double>(aD, new[] { d0, d1, d2 });

        var gF = Linalg.VectorNorm(tF, ord);
        var gD = Linalg.VectorNorm(tD, ord);
        Assert.True(Math.Abs(gF[0] - gD[0]) < 1e-4);

        var axF = Linalg.VectorNorm(tF, ord, new[] { 1 }, false);
        var axD = Linalg.VectorNorm(tD, ord, new[] { 1 }, false);
        Assert.Equal(new[] { d0, d2 }, axF.Shape.ToArray());
        for (int i = 0; i < axF.Length; i++)
            Assert.True(Math.Abs(axF[i] - axD[i]) < 1e-4, $"Axis norm mismatch at {i}");
    }

    [Fact]
    public void TensorIndex_AdvancedAndBooleanMask_MatchReferenceAndSurvivePoisonedPool()
    {
        var rng = new Random(2320);
        var data = RandF(rng, 4 * 5 * 6);
        var t = new Tensor<float>(data, new[] { 4, 5, 6 });

        var idx0 = new Tensor<int>(new[] { 0, 2, -1 }, new[] { 3, 1 });
        var idx2 = new Tensor<int>(new[] { 1, -2 }, new[] { 1, 2 });
        PoisonIntPool(256);
        var outAdv = _engine.TensorIndex(t, new Tensor<int>?[] { idx0, null, idx2 });
        Assert.Equal(new[] { 3, 2, 5 }, outAdv.Shape.ToArray());
        int[] r0 = { 0, 2, 3 };
        int[] r2 = { 1, 4 };
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 2; j++)
                for (int k = 0; k < 5; k++)
                    Assert.Equal(data[(r0[i] * 5 + k) * 6 + r2[j]], outAdv[(i * 2 + j) * 5 + k]);

        // Boolean mask over leading 2 dims.
        var maskArr = new bool[4 * 5];
        for (int i = 0; i < maskArr.Length; i++) maskArr[i] = (i % 3 == 0);
        var outMask = _engine.TensorIndex(t, new Tensor<bool>(maskArr, new[] { 4, 5 }));
        Assert.Equal(new[] { 7, 6 }, outMask.Shape.ToArray());
        int row = 0;
        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 5; j++)
                if (maskArr[i * 5 + j])
                {
                    for (int k = 0; k < 6; k++)
                        Assert.Equal(data[(i * 5 + j) * 6 + k], outMask[row * 6 + k]);
                    row++;
                }
    }

    [Fact]
    public void TensorConvolution_ForwardAndTransposed_MatchReference()
    {
        var rng = new Random(2330);
        var x = new Tensor<float>(RandF(rng, 2 * 4 * 8 * 8), new[] { 2, 4, 8, 8 });
        var w = new Tensor<float>(RandF(rng, 6 * 4 * 3 * 3), new[] { 6, 4, 3, 3 });
        var bias = new Tensor<float>(RandF(rng, 6), new[] { 6 });

        var y = _engine.TensorConvolution(x, w, bias, new[] { 1 }, new[] { 1 }, new[] { 1 }, transposed: false);
        var yRef = _engine.FusedConv2D(x, w, bias, 1, 1, 1, 1, 1, 1, FusedActivationType.None);
        Assert.Equal(yRef.Shape.ToArray(), y.Shape.ToArray());
        for (int i = 0; i < y.Length; i++)
            Assert.True(Math.Abs(y[i] - yRef[i]) < 1e-4f);

        // Transposed conv2d: weight shape [inC, outC, kH, kW].
        var wt = new Tensor<float>(RandF(rng, 4 * 3 * 3 * 3), new[] { 4, 3, 3, 3 });
        var bt = new Tensor<float>(RandF(rng, 3), new[] { 3 });
        var yt = _engine.TensorConvolution(x, wt, bt, new[] { 2, 2 }, new[] { 1, 1 }, new[] { 1, 1 }, transposed: true, outputPadding: new[] { 1, 1 });
        Assert.Equal(new[] { 2, 3, 16, 16 }, yt.Shape.ToArray());
        for (int i = 0; i < yt.Length; i++) Assert.False(float.IsNaN(yt[i]));
    }

    [Fact]
    public void SparseTensor_SmmAndIndices_MatchDenseProductWithDuplicates()
    {
        var rng = new Random(2340);
        int rows = 12, cols = 10, n = 8;
        var ri = new[] { 0, 0, 3, 7, 7, 11, 3 };
        var ci = new[] { 1, 1, 4, 2, 5, 9, 0 };
        var vf = new[] { 1.5f, -0.5f, 2.0f, -1.0f, 0.75f, 3.0f, 0.25f };
        var sp = new SparseTensor<float>(rows, cols, ri, ci, vf);
        var denseArr = RandF(rng, cols * n);
        var dense = new Tensor<float>(denseArr, new[] { cols, n });

        PoisonIntPool(256);
        var idx = sp.Indices();
        Assert.Equal(new[] { 2, 6 }, idx.Shape.ToArray()); // (0,1) duplicate merged

        var prod = SparseTensor<float>.Smm(sp, dense).ToDense();
        var spDense = sp.ToDense();
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double expected = 0;
                for (int k = 0; k < cols; k++) expected += (double)spDense[i, k] * dense[k, j];
                Assert.True(Math.Abs(prod[i, j] - expected) < 1e-4, $"Smm mismatch at ({i},{j})");
            }
        }
    }

    [Fact]
    public void TorchPool_AdaptiveAvgMaxAndUnpool_ForwardBackwardMatchAndSurvivePoisonedPool()
    {
        var rng = new Random(2350);
        var xD = RandD(rng, 2 * 3 * 6 * 6);
        var xF = Array.ConvertAll(xD, v => (float)v);

        PoisonDoublePool(1024);
        var txF = new Tensor<float>(xF, new[] { 2, 3, 6, 6 });
        var txD = new Tensor<double>(xD, new[] { 2, 3, 6, 6 });

        using var tapeF = new GradientTape<float>();
        var yAvgF = _engine.TensorAdaptiveAvgPool1D(txF, 3);
        var lossF = _engine.ReduceSum(yAvgF, null, false);
        var gradsF = tapeF.ComputeGradients(lossF, new[] { txF });

        using var tapeD = new GradientTape<double>();
        var yAvgD = _engine.TensorAdaptiveAvgPool1D(txD, 3);
        var lossD = _engine.ReduceSum(yAvgD, null, false);
        var gradsD = tapeD.ComputeGradients(lossD, new[] { txD });

        for (int i = 0; i < yAvgF.Length; i++) Assert.True(Math.Abs(yAvgF[i] - yAvgD[i]) < 1e-5);
        Assert.True(gradsF.TryGetValue(txF, out var dxF) && dxF is not null);
        Assert.True(gradsD.TryGetValue(txD, out var dxD) && dxD is not null);
        for (int i = 0; i < dxF.Length; i++) Assert.True(Math.Abs(dxF[i] - dxD[i]) < 1e-5);

        // MaxPool1DWithIndices + MaxUnpool round-trip.
        var x1d = new Tensor<float>(RandF(rng, 2 * 4 * 12), new[] { 2, 4, 12 });
        var (pooled, indices) = _engine.TensorMaxPool1DWithIndices(x1d, kernelSize: 2, stride: 2);
        var unpooled = _engine.TensorMaxUnpool(pooled, indices, new[] { 12 });
        Assert.Equal(new[] { 2, 4, 12 }, unpooled.Shape.ToArray());
        for (int p = 0; p < 8; p++)
            for (int i = 0; i < 6; i++)
                Assert.Equal(pooled[p * 6 + i], unpooled[p * 12 + indices[p * 6 + i]]);
    }
}
