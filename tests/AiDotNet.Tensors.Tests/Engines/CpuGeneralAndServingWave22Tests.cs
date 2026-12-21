using System;
using System.Buffers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Decompositions;
using AiDotNet.Tensors.LinearAlgebra.Fft;
using AiDotNet.Tensors.LinearAlgebra.Solvers;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Parity, pooled-buffer reuse, edge-case, and cache-invalidation tests for Wave 22
/// (FusedConv2DBatchNorm, TensorRfftMagnitude fallback, QrDecomposition, SvdDecomposition,
/// IterativeSolvers CG/GMRES/BiCGSTAB, and FftConv.Conv2DSame).
/// </summary>
public class CpuGeneralAndServingWave22Tests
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

    private static void PoisonFloatPool(int size)
    {
        var buf = ArrayPool<float>.Shared.Rent(size);
        buf.AsSpan().Fill(float.NaN);
        ArrayPool<float>.Shared.Return(buf);
    }

    private static void PoisonDoublePool(int size)
    {
        var buf = ArrayPool<double>.Shared.Rent(size);
        buf.AsSpan().Fill(double.NaN);
        ArrayPool<double>.Shared.Return(buf);
    }

    [Fact]
    public void FusedConv2DBatchNorm_MatchesUnfusedAndInvalidatesOnVersionChange()
    {
        var rng = new Random(2201);
        var x = new Tensor<float>(RandF(rng, 2 * 4 * 8 * 8), new[] { 2, 4, 8, 8 });
        var w = new Tensor<float>(RandF(rng, 6 * 4 * 3 * 3), new[] { 6, 4, 3, 3 });
        var bias = new Tensor<float>(RandF(rng, 6), new[] { 6 });
        var gamma = new Tensor<float>(RandF(rng, 6, 1.5f, 0.25f), new[] { 6 });
        var beta = new Tensor<float>(RandF(rng, 6), new[] { 6 });
        var mean = new Tensor<float>(RandF(rng, 6), new[] { 6 });
        var varT = new Tensor<float>(RandF(rng, 6, 1.5f, 0.5f), new[] { 6 });

        var y1 = _engine.FusedConv2DBatchNorm(x, w, bias, gamma, beta, mean, varT, 1e-5, 1, 1, 1, 1, 1, 1, FusedActivationType.ReLU);
        var y2 = _engine.FusedConv2DBatchNorm(x, w, bias, gamma, beta, mean, varT, 1e-5, 1, 1, 1, 1, 1, 1, FusedActivationType.ReLU);
        for (int i = 0; i < y1.Length; i++) Assert.Equal(y1[i], y2[i]);

        // Unfused reference.
        var conv = _engine.FusedConv2D(x, w, bias, 1, 1, 1, 1, 1, 1, FusedActivationType.None);
        var bn = _engine.BatchNormAffine(conv, gamma, beta, mean, varT, 1e-5);
        var expected = _engine.ReLU(bn);
        for (int i = 0; i < y1.Length; i++)
            Assert.True(Math.Abs(y1[i] - expected[i]) < 1e-4f, $"Mismatch at {i}: {y1[i]} vs {expected[i]}");

        // Mutating gamma bumps its version and must refresh the cached fold.
        gamma[0] = gamma[0] + 2.0f;
        var y3 = _engine.FusedConv2DBatchNorm(x, w, bias, gamma, beta, mean, varT, 1e-5, 1, 1, 1, 1, 1, 1, FusedActivationType.ReLU);
        var bn2 = _engine.BatchNormAffine(conv, gamma, beta, mean, varT, 1e-5);
        var expected2 = _engine.ReLU(bn2);
        for (int i = 0; i < y3.Length; i++)
            Assert.True(Math.Abs(y3[i] - expected2[i]) < 1e-4f, $"Post-mutation mismatch at {i}");
    }

    [Fact]
    public void RfftMagnitude_AliasedForwardAndBackward_MatchOutOfPlace()
    {
        var rng = new Random(2210);
        int rows = 8, len = 32, bins = len / 2 + 1;
        var xArr = RandF(rng, rows * len);
        var goArr = RandF(rng, rows * bins);

        var x = new Tensor<float>((float[])xArr.Clone(), new[] { rows, len });
        var refOut = _engine.TensorRfftMagnitude(x, 1e-9);

        // Strided / aliased forward fallback.
        PoisonFloatPool(rows * len + 64);
        var xTrans = new Tensor<float>((float[])xArr.Clone(), new[] { len, rows }).Transpose(new[] { 1, 0 });
        var outStrided = new Tensor<float>(new[] { rows, bins });
        _engine.TensorRfftMagnitudeInto(outStrided, xTrans, 1e-9);
        var refTrans = _engine.TensorRfftMagnitude(xTrans.Contiguous(), 1e-9);
        for (int i = 0; i < refTrans.Length; i++)
            Assert.True(Math.Abs(outStrided[i] - refTrans[i]) < 1e-5f);

        // Aliased backward: gradInput aliases input.
        var go = new Tensor<float>((float[])goArr.Clone(), new[] { rows, bins });
        var dxRef = new Tensor<float>(new[] { rows, len });
        _engine.TensorRfftMagnitudeBackwardInto(go, x, dxRef, 1e-9, accumulate: false);

        PoisonFloatPool(rows * len + 64);
        var xAlias = new Tensor<float>((float[])xArr.Clone(), new[] { rows, len });
        _engine.TensorRfftMagnitudeBackwardInto(go, xAlias, xAlias, 1e-9, accumulate: false);
        for (int i = 0; i < dxRef.Length; i++)
            Assert.True(Math.Abs(dxRef[i] - xAlias[i]) < 1e-5f);
    }

    [Theory]
    [InlineData("reduced")]
    [InlineData("complete")]
    [InlineData("r")]
    public void QrDecomposition_BatchedFloatAndDouble_ReconstructAndSurvivePoisonedPool(string mode)
    {
        var rng = new Random(2220 + mode.Length);
        int b = 3, m = 9, n = 6;
        var aD = RandD(rng, b * m * n);
        var aF = Array.ConvertAll(aD, v => (float)v);

        PoisonDoublePool(512);
        var (qD, rD) = QrDecomposition.Compute(new Tensor<double>(aD, new[] { b, m, n }), mode);
        var (qF, rF) = QrDecomposition.Compute(new Tensor<float>(aF, new[] { b, m, n }), mode);

        for (int i = 0; i < rD.Length; i++)
            Assert.True(Math.Abs(rD[i] - rF[i]) < 1e-4, $"R mismatch at {i}");

        if (mode != "r")
        {
            int qCols = mode == "complete" ? m : Math.Min(m, n);
            for (int bi = 0; bi < b; bi++)
            {
                // Verify Q * R == A and Q^T * Q == I.
                for (int i = 0; i < m; i++)
                {
                    for (int j = 0; j < n; j++)
                    {
                        double sum = 0;
                        for (int k = 0; k < qCols; k++)
                            sum += qD[bi * m * qCols + i * qCols + k] * rD[bi * qCols * n + k * n + j];
                        Assert.True(Math.Abs(sum - aD[bi * m * n + i * n + j]) < 1e-10);
                    }
                }
                for (int i = 0; i < qCols; i++)
                {
                    for (int j = 0; j < qCols; j++)
                    {
                        double dot = 0;
                        for (int r = 0; r < m; r++)
                            dot += qD[bi * m * qCols + r * qCols + i] * qD[bi * m * qCols + r * qCols + j];
                        Assert.True(Math.Abs(dot - (i == j ? 1.0 : 0.0)) < 1e-10);
                    }
                }
            }
        }
    }

    [Fact]
    public void SvdDecomposition_LowRankMatrix_ReconstructsAndSpectralMatMulMatchesDense()
    {
        var rng = new Random(2230);
        int m = 24, n = 20, trueRank = 4;
        var uTrue = RandF(rng, m * trueRank);
        var vTrue = RandF(rng, trueRank * n);
        var mat = new float[m * n];
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
                for (int r = 0; r < trueRank; r++)
                    mat[i * n + j] += uTrue[i * trueRank + r] * vTrue[r * n + j];

        PoisonFloatPool(1024);
        var factorsNullable = SvdDecomposition.Decompose(mat, m, n, maxRank: 0, energyThreshold: 0.9999);
        Assert.True(factorsNullable.HasValue);
        var factors = factorsNullable.GetValueOrDefault();
        Assert.True(factors.Rank <= trueRank);
        Assert.True(factors.ApproximationError < 1e-3);

        int xRows = 7;
        var x = RandF(rng, xRows * m);
        var ySpec = new float[xRows * n];
        PoisonFloatPool(512);
        SvdDecomposition.SpectralMatMul(x, xRows, m, factors, ySpec, workspace: null);

        for (int i = 0; i < xRows; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double expected = 0;
                for (int k = 0; k < m; k++) expected += (double)x[i * m + k] * mat[k * n + j];
                Assert.True(Math.Abs(ySpec[i * n + j] - expected) < 1e-2, $"SpectralMatMul mismatch at ({i},{j})");
            }
        }
    }

    [Fact]
    public void IterativeSolvers_CgGmresBicgstab_SolveSpdAndNonSymmetricSystems()
    {
        var rng = new Random(2240);
        int n = 16;
        // Build well-conditioned SPD matrix A = M^T M + 5*I.
        var mArr = RandD(rng, n * n, 1.0, -0.5);
        var aSpd = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double s = 0;
                for (int k = 0; k < n; k++) s += mArr[k * n + i] * mArr[k * n + j];
                aSpd[i * n + j] = s + (i == j ? 5.0 : 0.0);
            }
        }
        var xTrue = RandD(rng, n);
        var bSpd = new double[n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                bSpd[i] += aSpd[i * n + j] * xTrue[j];

        // Non-symmetric diagonally dominant matrix for GMRES / BiCGSTAB.
        var aNonSym = RandD(rng, n * n, 0.4, -0.2);
        for (int i = 0; i < n; i++) aNonSym[i * n + i] += 6.0;
        var bNonSym = new double[n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                bNonSym[i] += aNonSym[i * n + j] * xTrue[j];

        PoisonDoublePool(2048);
        var xCg = IterativeSolvers.CG(new Tensor<double>(aSpd, new[] { n, n }), new Tensor<double>(bSpd, new[] { n }), 200, 1e-10, null);
        var xGmres = IterativeSolvers.GMRES(new Tensor<double>(aNonSym, new[] { n, n }), new Tensor<double>(bNonSym, new[] { n }), 200, 10, 1e-10, null);
        var xBi = IterativeSolvers.BiCGSTAB(new Tensor<double>(aNonSym, new[] { n, n }), new Tensor<double>(bNonSym, new[] { n }), 200, 1e-10, null);

        for (int i = 0; i < n; i++)
        {
            Assert.True(Math.Abs(xCg[i] - xTrue[i]) < 1e-7, $"CG mismatch at {i}");
            Assert.True(Math.Abs(xGmres[i] - xTrue[i]) < 1e-7, $"GMRES mismatch at {i}");
            Assert.True(Math.Abs(xBi[i] - xTrue[i]) < 1e-7, $"BiCGSTAB mismatch at {i}");
        }

        // Also check float path (exercises Unsafe.As<T, float> without boxing).
        var xCgF = IterativeSolvers.CG(
            new Tensor<float>(Array.ConvertAll(aSpd, v => (float)v), new[] { n, n }),
            new Tensor<float>(Array.ConvertAll(bSpd, v => (float)v), new[] { n }), 200, 1e-5, null);
        for (int i = 0; i < n; i++) Assert.True(Math.Abs(xCgF[i] - xTrue[i]) < 1e-4);
    }

    [Fact]
    public void FftConv2DSame_MatchesDirectCrossCorrelationAndSurvivesPoisonedPool()
    {
        var rng = new Random(2250);
        int n = 2, cin = 3, cout = 4, h = 9, w = 10, kh = 5, kw = 3;
        var xArr = RandF(rng, n * cin * h * w);
        var wArr = RandF(rng, cout * cin * kh * kw);
        var bArr = RandF(rng, cout);

        PoisonDoublePool(4096);
        var y = FftConv.Conv2DSame(
            new Tensor<float>(xArr, new[] { n, cin, h, w }),
            new Tensor<float>(wArr, new[] { cout, cin, kh, kw }),
            new Tensor<float>(bArr, new[] { cout }));

        int padH = kh / 2, padW = kw / 2;
        for (int bi = 0; bi < n; bi++)
        {
            for (int co = 0; co < cout; co++)
            {
                for (int r = 0; r < h; r++)
                {
                    for (int c = 0; c < w; c++)
                    {
                        double acc = bArr[co];
                        for (int ci = 0; ci < cin; ci++)
                        {
                            for (int kr = 0; kr < kh; kr++)
                            {
                                int ir = r + kr - padH;
                                if (ir < 0 || ir >= h) continue;
                                for (int kc = 0; kc < kw; kc++)
                                {
                                    int ic = c + kc - padW;
                                    if (ic < 0 || ic >= w) continue;
                                    acc += (double)xArr[((bi * cin + ci) * h + ir) * w + ic]
                                         * wArr[((co * cin + ci) * kh + kr) * kw + kc];
                                }
                            }
                        }
                        float actual = y[((bi * cout + co) * h + r) * w + c];
                        Assert.True(Math.Abs(actual - acc) < 1e-3, $"FftConv2D mismatch at ({bi},{co},{r},{c}): {actual} vs {acc}");
                    }
                }
            }
        }
    }
}
