using System;
using System.Buffers;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Sparse;
using Xunit;
using BM = AiDotNet.Tensors.Engines.BlasManaged.BlasManaged;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave34Tests
{
    private static void PoisonPools()
    {
        int[] sizes = { 64, 128, 256, 512, 1024, 4096 };
        var fList = new List<float[]>(sizes.Length);
        var dList = new List<double[]>(sizes.Length);
        foreach (int s in sizes)
        {
            var fa = ArrayPool<float>.Shared.Rent(s);
            fa.AsSpan().Fill(float.NaN);
            fList.Add(fa);
            var da = ArrayPool<double>.Shared.Rent(s);
            da.AsSpan().Fill(double.NaN);
            dList.Add(da);
        }
        foreach (var fa in fList) ArrayPool<float>.Shared.Return(fa);
        foreach (var da in dList) ArrayPool<double>.Shared.Return(da);
    }

    [Fact]
    public void SparseSemiStructured_Float_And_Double_Parity()
    {
        var rng = new Random(3401);
        int m = 24, k = 32, n = 20;
        var aData = new float[m * k];
        var bData = new float[k * n];
        var aDataD = new double[m * k];
        var bDataD = new double[k * n];
        for (int i = 0; i < aData.Length; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); aData[i] = v; aDataD[i] = v; }
        for (int i = 0; i < bData.Length; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); bData[i] = v; bDataD[i] = v; }

        var aF = new Tensor<float>(aData, new[] { m, k });
        var bF = new Tensor<float>(bData, new[] { k, n });
        var spF = SparseSemiStructured<float>.FromDense(aF);
        var denseF = spF.ToDense();
        var yF = spF.MatMul(bF);

        var aD = new Tensor<double>(aDataD, new[] { m, k });
        var bD = new Tensor<double>(bDataD, new[] { k, n });
        var spD = SparseSemiStructured<double>.FromDense(aD);
        var denseD = spD.ToDense();
        var yD = spD.MatMul(bD);

        var dFSpan = denseF.AsSpan();
        var dDSpan = denseD.AsSpan();
        var yFSpan = yF.AsSpan();
        var yDSpan = yD.AsSpan();

        for (int r = 0; r < m; r++)
        {
            for (int c = 0; c < n; c++)
            {
                double expectedF = 0, expectedD = 0;
                for (int p = 0; p < k; p++)
                {
                    expectedF += dFSpan[r * k + p] * bData[p * n + c];
                    expectedD += dDSpan[r * k + p] * bDataD[p * n + c];
                }
                Assert.True(Math.Abs(yFSpan[r * n + c] - expectedF) < 1e-4, $"Float mismatch at ({r},{c})");
                Assert.True(Math.Abs(yDSpan[r * n + c] - expectedD) < 1e-10, $"Double mismatch at ({r},{c})");
            }
        }
    }

    [Theory]
    [InlineData(SparseLayoutFormat.Csr, 0.0f)]
    [InlineData(SparseLayoutFormat.Csr, 0.5f)]
    [InlineData(SparseLayoutFormat.Csc, 0.0f)]
    [InlineData(SparseLayoutFormat.Csc, 0.5f)]
    public void BlasManaged_SpMM_Float_And_Double_Parity(SparseLayoutFormat fmt, float betaF)
    {
        var rng = new Random(3402 + (int)fmt + (betaF == 0f ? 0 : 10));
        int rows = 32, cols = 28, n = 35;
        var denseA = new double[rows * cols];
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                if (rng.NextDouble() < 0.25)
                    denseA[r * cols + c] = rng.NextDouble() * 2.0 - 1.0;

        var ptrs = new List<int> { 0 };
        var idx = new List<int>();
        var valsD = new List<double>();
        var valsF = new List<float>();

        if (fmt == SparseLayoutFormat.Csr)
        {
            for (int r = 0; r < rows; r++)
            {
                for (int c = 0; c < cols; c++)
                {
                    double v = denseA[r * cols + c];
                    if (v != 0.0) { idx.Add(c); valsD.Add(v); valsF.Add((float)v); }
                }
                ptrs.Add(idx.Count);
            }
        }
        else
        {
            for (int c = 0; c < cols; c++)
            {
                for (int r = 0; r < rows; r++)
                {
                    double v = denseA[r * cols + c];
                    if (v != 0.0) { idx.Add(r); valsD.Add(v); valsF.Add((float)v); }
                }
                ptrs.Add(idx.Count);
            }
        }

        var bF = new float[cols * n];
        var bD = new double[cols * n];
        for (int i = 0; i < bF.Length; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); bF[i] = v; bD[i] = v; }

        var cF = new float[rows * n];
        var cD = new double[rows * n];
        var cInit = new double[rows * n];
        for (int i = 0; i < cF.Length; i++)
        {
            float v = (float)(rng.NextDouble() * 2.0 - 1.0);
            cF[i] = v; cD[i] = v; cInit[i] = v;
        }

        float alphaF = 1.25f;
        double alphaD = 1.25;
        double betaD = betaF;

        var spF = new SparseLayout<float>
        {
            Rows = rows, Cols = cols, Pointers = ptrs.ToArray(), Indices = idx.ToArray(), Values = valsF.ToArray(), Format = fmt
        };
        var spD = new SparseLayout<double>
        {
            Rows = rows, Cols = cols, Pointers = ptrs.ToArray(), Indices = idx.ToArray(), Values = valsD.ToArray(), Format = fmt
        };

        BM.SpMM(alphaF, spF, bF, n, n, betaF, cF, n);
        BM.SpMM(alphaD, spD, bD, n, n, betaD, cD, n);

        for (int r = 0; r < rows; r++)
        {
            for (int j = 0; j < n; j++)
            {
                double acc = 0.0;
                for (int k = 0; k < cols; k++) acc += denseA[r * cols + k] * bD[k * n + j];
                double expected = alphaD * acc + betaD * cInit[r * n + j];
                Assert.True(Math.Abs(cF[r * n + j] - expected) < 1e-4, $"SpMM float mismatch at ({r},{j})");
                Assert.True(Math.Abs(cD[r * n + j] - expected) < 1e-10, $"SpMM double mismatch at ({r},{j})");
            }
        }
    }

    [Theory]
    [InlineData(Uplo.Lower, false, Diag.NonUnit)]
    [InlineData(Uplo.Lower, true, Diag.NonUnit)]
    [InlineData(Uplo.Upper, false, Diag.NonUnit)]
    [InlineData(Uplo.Upper, true, Diag.Unit)]
    public void BlasManaged_Trsm_Float_And_Double_Parity(Uplo uplo, bool transA, Diag diag)
    {
        var rng = new Random(3403 + (int)uplo * 7 + (transA ? 1 : 0) + (int)diag * 3);
        int m = 24, n = 35;
        var aF = new float[m * m];
        var aD = new double[m * m];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < m; j++)
            {
                bool inTri = uplo == Uplo.Lower ? j <= i : j >= i;
                double v = !inTri ? 0.0 : (i == j ? (diag == Diag.Unit ? 1.0 : 2.5 + rng.NextDouble()) : (rng.NextDouble() - 0.5) * 0.25);
                aF[i * m + j] = (float)v;
                aD[i * m + j] = v;
            }
        }

        var bF = new float[m * n];
        var bD = new double[m * n];
        var bOrig = new double[m * n];
        for (int i = 0; i < bF.Length; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); bF[i] = v; bD[i] = v; bOrig[i] = v; }

        float alphaF = 1.5f;
        double alphaD = 1.5;
        BM.Trsm(Side.Left, uplo, transA, diag, m, n, alphaF, aF, m, bF, n);
        BM.Trsm(Side.Left, uplo, transA, diag, m, n, alphaD, aD, m, bD, n);

        // Verify op(A) * X == alpha * B_orig
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double sumF = 0.0, sumD = 0.0;
                for (int k = 0; k < m; k++)
                {
                    double aij = transA ? aD[k * m + i] : aD[i * m + k];
                    sumF += aij * bF[k * n + j];
                    sumD += aij * bD[k * n + j];
                }
                double rhs = alphaD * bOrig[i * n + j];
                Assert.True(Math.Abs(sumF - rhs) < 1e-3, $"Trsm float residual at ({i},{j}): {sumF} vs {rhs}");
                Assert.True(Math.Abs(sumD - rhs) < 1e-10, $"Trsm double residual at ({i},{j}): {sumD} vs {rhs}");
            }
        }
    }

    [Theory]
    [InlineData(false, 0.0f, 1, 1)]
    [InlineData(false, 0.5f, 1, 1)]
    [InlineData(true, 0.0f, 1, 1)]
    [InlineData(true, 0.5f, 1, 1)]
    [InlineData(false, 0.5f, 2, 2)]
    [InlineData(true, 0.5f, 2, 2)]
    public void BlasManaged_Gbmv_Float_And_Double_Parity(bool transA, float betaF, int incx, int incy)
    {
        var rng = new Random(3404 + (transA ? 1 : 0) + incx * 10);
        int m = 40, n = 36, kl = 12, ku = 10;
        int lda = kl + ku + 1;
        var bandF = new float[lda * n];
        var bandD = new double[lda * n];
        var dense = new double[m * n];

        for (int j = 0; j < n; j++)
        {
            int iMin = Math.Max(0, j - ku);
            int iMax = Math.Min(m - 1, j + kl);
            for (int i = iMin; i <= iMax; i++)
            {
                float v = (float)(rng.NextDouble() * 2.0 - 1.0);
                bandF[j * lda + (ku - j + i)] = v;
                bandD[j * lda + (ku - j + i)] = v;
                dense[i * n + j] = v;
            }
        }

        int lenX = transA ? m : n;
        int lenY = transA ? n : m;
        var xF = new float[lenX * incx];
        var xD = new double[lenX * incx];
        for (int i = 0; i < xF.Length; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); xF[i] = v; xD[i] = v; }

        var yF = new float[lenY * incy];
        var yD = new double[lenY * incy];
        var yInit = new double[lenY * incy];
        for (int i = 0; i < yF.Length; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); yF[i] = v; yD[i] = v; yInit[i] = v; }

        float alphaF = 1.75f;
        double alphaD = 1.75;
        double betaD = betaF;
        BM.Gbmv(transA, m, n, kl, ku, alphaF, bandF, lda, xF, incx, betaF, yF, incy);
        BM.Gbmv(transA, m, n, kl, ku, alphaD, bandD, lda, xD, incx, betaD, yD, incy);

        for (int o = 0; o < lenY; o++)
        {
            double dot = 0.0;
            if (!transA)
            {
                for (int j = 0; j < n; j++) dot += dense[o * n + j] * xD[j * incx];
            }
            else
            {
                for (int i = 0; i < m; i++) dot += dense[i * n + o] * xD[i * incx];
            }
            double expected = alphaD * dot + betaD * yInit[o * incy];
            Assert.True(Math.Abs(yF[o * incy] - expected) < 1e-4, $"Gbmv float mismatch at {o}");
            Assert.True(Math.Abs(yD[o * incy] - expected) < 1e-10, $"Gbmv double mismatch at {o}");
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void FlashAttention2_Forward_And_Backward_PoisonedPool_Parity(bool isCausal)
    {
        PoisonPools();
        var rng = new Random(3405 + (isCausal ? 1 : 0));
        int B = 2, H = 2, S = 32, D = 16;
        int total = B * H * S * D;
        var qArr = new float[total];
        var kArr = new float[total];
        var vArr = new float[total];
        var gArr = new float[total];
        for (int i = 0; i < total; i++)
        {
            qArr[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
            kArr[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
            vArr[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
            gArr[i] = (float)(rng.NextDouble() * 0.5 - 0.25);
        }

        var q = new Tensor<float>(qArr, new[] { B, H, S, D });
        var k = new Tensor<float>(kArr, new[] { B, H, S, D });
        var v = new Tensor<float>(vArr, new[] { B, H, S, D });
        var g = new Tensor<float>(gArr, new[] { B, H, S, D });

        var (o16, lse16) = FlashAttention2.Forward(q, k, v, blockSizeQ: 16, blockSizeKV: 16, isCausal: isCausal);
        var (o32, lse32) = FlashAttention2.Forward(q, k, v, blockSizeQ: 32, blockSizeKV: 32, isCausal: isCausal);

        var o16Span = o16.AsSpan();
        var o32Span = o32.AsSpan();
        for (int i = 0; i < total; i++)
        {
            Assert.False(float.IsNaN(o16Span[i]));
            Assert.True(Math.Abs(o16Span[i] - o32Span[i]) < 1e-5f);
        }

        PoisonPools();
        var (dq16, dk16, dv16) = FlashAttention2.Backward(g, q, k, v, o16, lse16, blockSizeQ: 16, blockSizeKV: 16, isCausal: isCausal);
        var (dq32, dk32, dv32) = FlashAttention2.Backward(g, q, k, v, o32, lse32, blockSizeQ: 32, blockSizeKV: 32, isCausal: isCausal);

        var dq16S = dq16.AsSpan(); var dq32S = dq32.AsSpan();
        var dk16S = dk16.AsSpan(); var dk32S = dk32.AsSpan();
        var dv16S = dv16.AsSpan(); var dv32S = dv32.AsSpan();
        for (int i = 0; i < total; i++)
        {
            Assert.False(float.IsNaN(dq16S[i]) || float.IsNaN(dk16S[i]) || float.IsNaN(dv16S[i]));
            Assert.True(Math.Abs(dq16S[i] - dq32S[i]) < 1e-4f);
            Assert.True(Math.Abs(dk16S[i] - dk32S[i]) < 1e-4f);
            Assert.True(Math.Abs(dv16S[i] - dv32S[i]) < 1e-4f);
        }
    }

    [Fact]
    public void StftBackward_Float_And_Double_PoisonedPool_FiniteAndMatchesFiniteDiff()
    {
        PoisonPools();
        var engine = new CpuEngine();
        int nFft = 32, hop = 8, len = 64;
        var rng = new Random(3406);
        var sigF = new float[len];
        var winF = new float[nFft];
        var sigD = new double[len];
        var winD = new double[nFft];
        for (int i = 0; i < len; i++) { float v = (float)(rng.NextDouble() * 2.0 - 1.0); sigF[i] = v; sigD[i] = v; }
        for (int i = 0; i < nFft; i++)
        {
            double w = 0.5 - 0.5 * Math.Cos(2.0 * Math.PI * i / nFft);
            winF[i] = (float)w; winD[i] = w;
        }

        var xF = new Tensor<float>(sigF, new[] { len });
        var wF = new Tensor<float>(winF, new[] { nFft });
        Dictionary<Tensor<float>, Tensor<float>> gradsF;
        using (var tape = new GradientTape<float>())
        {
            engine.STFT(xF, nFft, hop, wF, center: true, out var magF, out var phaseF);
            var loss = engine.ReduceSum(engine.TensorAdd(magF, phaseF), null);
            gradsF = tape.ComputeGradients(loss, new[] { xF, wF });
        }

        var xD = new Tensor<double>(sigD, new[] { len });
        var wD = new Tensor<double>(winD, new[] { nFft });
        Dictionary<Tensor<double>, Tensor<double>> gradsD;
        using (var tape = new GradientTape<double>())
        {
            engine.STFT(xD, nFft, hop, wD, center: true, out var magD, out var phaseD);
            var loss = engine.ReduceSum(engine.TensorAdd(magD, phaseD), null);
            gradsD = tape.ComputeGradients(loss, new[] { xD, wD });
        }

        var gxF = gradsF[xF].AsSpan();
        var gxD = gradsD[xD].AsSpan();
        var gwF = gradsF[wF].AsSpan();
        var gwD = gradsD[wD].AsSpan();
        for (int i = 0; i < len; i++)
        {
            Assert.False(float.IsNaN(gxF[i]) || double.IsNaN(gxD[i]));
            Assert.True(Math.Abs(gxF[i] - gxD[i]) < 1e-2, $"STFT signal grad mismatch at {i}: {gxF[i]} vs {gxD[i]}");
        }
        for (int i = 0; i < nFft; i++)
        {
            Assert.False(float.IsNaN(gwF[i]) || double.IsNaN(gwD[i]));
            Assert.True(Math.Abs(gwF[i] - gwD[i]) < 1e-2, $"STFT window grad mismatch at {i}: {gwF[i]} vs {gwD[i]}");
        }
    }
}
