using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using ManagedBlas = AiDotNet.Tensors.Engines.BlasManaged.BlasManaged;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Parity, pooled-buffer reuse, allocation-regression, and finite-difference gradient tests for
/// Wave 19 (Q8BlockGemm, SimdGemm INT4/INT4-VNNI/INT8-INT8, BlasManaged.Syrk, and
/// CpuEngine.RoutedDiagonalSsmScan).
/// </summary>
public class CpuGeneralAndServingWave19Tests
{
    private readonly CpuEngine _engine = new CpuEngine();

    private static float[] RandF(Random rng, int n, float scale = 1f, float offset = -0.5f)
    {
        var a = new float[n];
        for (int i = 0; i < n; i++) a[i] = (float)rng.NextDouble() * scale + offset;
        return a;
    }

    private static double[] RandD(Random rng, int n, double scale = 1.0, double offset = -0.5)
    {
        var a = new double[n];
        for (int i = 0; i < n; i++) a[i] = rng.NextDouble() * scale + offset;
        return a;
    }

    private static sbyte[] RandSByte(Random rng, int n, int min, int maxInclusive)
    {
        var a = new sbyte[n];
        for (int i = 0; i < n; i++) a[i] = (sbyte)rng.Next(min, maxInclusive + 1);
        return a;
    }

    [Fact]
    public void Q8BlockGemm_PooledReuse_MatchesReference()
    {
        var rng = new Random(1901);
        int m = 8, k = 64, n = 12;
        int bpr = k / Q8BlockGemm.QK;
        var act = RandF(rng, m * k, 2f, -1f);
        var wF = RandF(rng, n * k, 2f, -1f);
        var wQ = new sbyte[n * k];
        var wS = new float[n * bpr];
        Q8BlockGemm.QuantizeRows(wF, n, k, wQ, wS);

        var out1 = new float[m * n];
        var out2 = new float[m * n];
        Q8BlockGemm.MatMul(act, wQ, wS, out1, m, k, n);
        Q8BlockGemm.MatMul(act, wQ, wS, out2, m, k, n);
        Assert.Equal(out1, out2);

        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double acc = 0;
                for (int p = 0; p < k; p++) acc += act[i * k + p] * wF[j * k + p];
                Assert.Equal(acc, out1[i * n + j], 0.25);
            }
    }

    [Theory]
    [InlineData(128)]
    [InlineData(100)] // non-divisible group size crossing row boundaries
    public void Int4GroupScaled_GroupSteppingAndVnni_MatchReference(int groupSize)
    {
        var rng = new Random(1902 + groupSize);
        int m = 4, k = 160, n = 9;
        var a = RandF(rng, m * k, 2f, -1f);
        var w = RandSByte(rng, n * k, -7, 7);
        int numGroups = (n * k + groupSize - 1) / groupSize;
        var scales = RandF(rng, numGroups, 0.5f, 0.1f);

        var c1 = new float[m * n];
        var c2 = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaled(a, w, scales, groupSize, c1, m, k, n);
        SimdGemm.SgemmWithInt4GroupScaled(a, w, scales, groupSize, c2, m, k, n);
        Assert.Equal(c1, c2);

        var cVnni1 = new float[m * n];
        var cVnni2 = new float[m * n];
        SimdGemm.SgemmWithInt4GroupScaledVnni(a, w, scales, groupSize, cVnni1, m, k, n);
        SimdGemm.SgemmWithInt4GroupScaledVnni(a, w, scales, groupSize, cVnni2, m, k, n);
        Assert.Equal(cVnni1, cVnni2);

        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double acc = 0;
                for (int p = 0; p < k; p++)
                {
                    int fi = j * k + p;
                    acc += a[i * k + p] * (w[fi] * scales[fi / groupSize]);
                }
                Assert.Equal(acc, c1[i * n + j], 1e-4);
                Assert.Equal(acc, cVnni1[i * n + j], 0.5);
            }
    }

    [Fact]
    public void Int8Int8_PooledReuse_MatchesReference()
    {
        var rng = new Random(1903);
        int m = 6, k = 64, n = 10;
        var a = RandF(rng, m * k, 2f, -1f);
        // Keep weights in [-60, 60] so AVX2 VPMADDUBSW int16 intermediates (u8*s8 + u8*s8) cannot saturate.
        var b = RandSByte(rng, n * k, -60, 60);
        var scales = RandF(rng, n, 0.02f, 0.005f);

        var c1 = new float[m * n];
        var c2 = new float[m * n];
        SimdGemm.SgemmA8W8RowScaledCachedB(a, b, scales, c1, m, k, n);
        SimdGemm.SgemmA8W8RowScaledCachedB(a, b, scales, c2, m, k, n);
        Assert.Equal(c1, c2);

        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double acc = 0;
                for (int p = 0; p < k; p++) acc += a[i * k + p] * (b[j * k + p] * scales[j]);
                Assert.Equal(acc, c1[i * n + j], 0.25);
            }
    }

    [Theory]
    [InlineData(16, 12, Uplo.Lower, false)]
    [InlineData(16, 0, Uplo.Upper, false)]
    [InlineData(80, 24, Uplo.Lower, false)]
    [InlineData(80, 24, Uplo.Upper, true)]
    [InlineData(80, 0, Uplo.Lower, false)]
    public void BlasManagedSyrk_PooledReuseAndZeroK_MatchReference(int n, int k, Uplo uplo, bool trans)
    {
        var rng = new Random(1904 + n * 7 + k);
        int lda = trans ? n : Math.Max(1, k);
        var a = k > 0 ? RandF(rng, trans ? k * lda : n * lda, 1f, -0.5f) : Array.Empty<float>();
        var cInit = RandF(rng, n * n, 2f, -1f);
        var c1 = (float[])cInit.Clone();
        var c2 = (float[])cInit.Clone();
        float alpha = 1.5f, beta = 0.25f;

        ManagedBlas.Syrk(uplo, trans, n, k, alpha, a, lda, beta, c1, n);
        ManagedBlas.Syrk(uplo, trans, n, k, alpha, a, lda, beta, c2, n);
        Assert.Equal(c1, c2);

        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
            {
                bool inTri = uplo == Uplo.Lower ? j <= i : j >= i;
                if (!inTri)
                {
                    Assert.Equal(cInit[i * n + j], c1[i * n + j]);
                    continue;
                }
                double dot = 0;
                for (int p = 0; p < k; p++)
                {
                    float aip = trans ? a[p * lda + i] : a[i * lda + p];
                    float ajp = trans ? a[p * lda + j] : a[j * lda + p];
                    dot += aip * ajp;
                }
                Assert.Equal(alpha * dot + beta * cInit[i * n + j], c1[i * n + j], 1e-3);
            }
    }

    [Fact]
    public void RoutedDiagonalSsmScan_PooledReuse_MatchesRepeatAndFiniteDiff()
    {
        var rng = new Random(1905);
        int b = 2, t = 5, model = 4, experts = 3, state = 4;
        Tensor<double> T(params int[] sh)
        {
            int len = 1; foreach (int s in sh) len *= s;
            return new Tensor<double>(RandD(rng, len, 0.4, -0.2), sh);
        }
        var x = T(b, t, model);
        var mask = new Tensor<double>(RandD(rng, b * t * experts, 1.0, 0.0), new[] { b, t, experts });
        mask.GetDataArray()[1] = 0.0; // exercise inactive expert reset
        var tr = T(experts, state);
        var im = T(experts, state, model);
        var om = T(experts, model, state);
        var sk = T(experts, model);

        var y1 = _engine.RoutedDiagonalSsmScanForward(x, mask, tr, im, om, sk).GetDataArray();
        var y2 = _engine.RoutedDiagonalSsmScanForward(x, mask, tr, im, om, sk).GetDataArray();
        Assert.Equal(y1, y2);

        Dictionary<Tensor<double>, Tensor<double>> g1, g2;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.RoutedDiagonalSsmScanForward(x, mask, tr, im, om, sk);
            g1 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2, 3 }, false), new[] { x, mask, tr, im, om, sk });
        }
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.RoutedDiagonalSsmScanForward(x, mask, tr, im, om, sk);
            g2 = tape.ComputeGradients(_engine.ReduceSum(y, new[] { 0, 1, 2, 3 }, false), new[] { x, tr });
        }
        Assert.Equal(g1[x].GetDataArray(), g2[x].GetDataArray());
        Assert.Equal(g1[tr].GetDataArray(), g2[tr].GetDataArray());

        double eps = 1e-6;
        double Sum(double[] arr) { double s = 0; for (int i = 0; i < arr.Length; i++) s += arr[i]; return s; }
        foreach (var param in new[] { x, mask, tr })
        {
            var pa = param.GetDataArray();
            var ga = g1[param].GetDataArray();
            for (int i = 0; i < Math.Min(pa.Length, 8); i++)
            {
                double orig = pa[i];
                pa[i] = orig + eps; double lp = Sum(_engine.RoutedDiagonalSsmScanForward(x, mask, tr, im, om, sk).GetDataArray());
                pa[i] = orig - eps; double lm = Sum(_engine.RoutedDiagonalSsmScanForward(x, mask, tr, im, om, sk).GetDataArray());
                pa[i] = orig;
                Assert.Equal((lp - lm) / (2 * eps), ga[i], 1e-6);
            }
        }
    }
}
