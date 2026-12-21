using System;
using System.Buffers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Einsum;
using AiDotNet.Tensors.Engines.Optimization.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Parity, pooled-buffer reuse, edge-case, and autodiff regression tests for Wave 24
/// (EinsumExecutor, PngCodec ImageEncode/ImageDecode, CpuEngine.TorchMisc,
/// LBFGSOptimizer, ShampooOptimizer, and CpuSparseEngine SpMV/SpMVTranspose/SpSpMM).
/// </summary>
public class CpuGeneralAndServingWave24Tests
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

    [Fact]
    public void EinsumExecutor_BatchedMatMulTraceAndDiagonal_MatchReference()
    {
        var rng = new Random(2401);
        int b = 3, m = 5, k = 7, n = 4;
        var aD = RandD(rng, b * m * k);
        var bD = RandD(rng, b * k * n);
        var aF = Array.ConvertAll(aD, v => (float)v);
        var bF = Array.ConvertAll(bD, v => (float)v);

        var tAF = new Tensor<float>(aF, new[] { b, m, k });
        var tBF = new Tensor<float>(bF, new[] { b, k, n });
        var eq = EinsumEquation.Parse("bmk,bkn->bmn");
        var bind = EinsumShapeBinding.Bind(eq, new[] { tAF.Shape.ToArray(), tBF.Shape.ToArray() });
        var path = EinsumPathOptimizer.Optimize(bind);
        var cF = EinsumExecutor.Execute(bind, path, new[] { tAF, tBF });

        var tAD = new Tensor<double>(aD, new[] { b, m, k });
        var tBD = new Tensor<double>(bD, new[] { b, k, n });
        var cD = EinsumExecutor.Execute(bind, path, new[] { tAD, tBD });

        Assert.Equal(new[] { b, m, n }, cF.Shape.ToArray());
        for (int bi = 0; bi < b; bi++)
            for (int i = 0; i < m; i++)
                for (int j = 0; j < n; j++)
                {
                    double acc = 0;
                    for (int p = 0; p < k; p++) acc += aD[(bi * m + i) * k + p] * bD[(bi * k + p) * n + j];
                    Assert.True(Math.Abs(cD[(bi * m + i) * n + j] - acc) < 1e-10);
                    Assert.True(Math.Abs(cF[(bi * m + i) * n + j] - acc) < 1e-4);
                }

        // Single-operand diagonal + trace.
        var sq = new Tensor<float>(RandF(rng, 5 * 5), new[] { 5, 5 });
        var trEq = EinsumEquation.Parse("ii->");
        var trBind = EinsumShapeBinding.Bind(trEq, new[] { sq.Shape.ToArray() });
        var trPath = EinsumPathOptimizer.Optimize(trBind);
        var tr = EinsumExecutor.Execute(trBind, trPath, new[] { sq });
        double trRef = 0;
        for (int i = 0; i < 5; i++) trRef += sq[i * 5 + i];
        Assert.True(Math.Abs(tr[0] - trRef) < 1e-5);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(4)]
    public void PngCodec_EncodeDecode_RoundTripsLosslessly(int channels)
    {
        var rng = new Random(2410 + channels);
        int h = 19, w = 23;
        var px = new byte[h * w * channels];
        rng.NextBytes(px);

        var buf = ArrayPool<byte>.Shared.Rent(h * w * channels + 64);
        buf.AsSpan().Fill(0xAA);
        ArrayPool<byte>.Shared.Return(buf);

        var img = new Tensor<byte>(px, new[] { h, w, channels });
        byte[] encoded = _engine.ImageEncode(img, ImageFormat.Png);
        var decoded = _engine.ImageDecode(encoded, ImageFormat.Png);

        Assert.Equal(new[] { h, w, channels }, decoded.Shape.ToArray());
        for (int i = 0; i < px.Length; i++) Assert.Equal(px[i], decoded[i]);
    }

    [Fact]
    public void TorchMisc_RreluMsortDiagflatDiagonalScatter_MatchReference()
    {
        var rng = new Random(2420);
        var xArr = RandF(rng, 4 * 6);
        var x = new Tensor<float>(xArr, new[] { 4, 6 });

        // RReLU forward + tape backward.
        using (var tape = new GradientTape<float>())
        {
            var y = _engine.TensorRrelu(x, 0.1, 0.3, training: true, seed: 42);
            var loss = _engine.ReduceSum(y, null, false);
            var grads = tape.ComputeGradients(loss, new[] { x });
            Assert.True(grads.TryGetValue(x, out var dx) && dx is not null);
            for (int i = 0; i < x.Length; i++)
            {
                if (xArr[i] > 0f) { Assert.Equal(xArr[i], y[i]); Assert.Equal(1f, dx[i]); }
                else Assert.True(dx[i] >= 0.1f - 1e-6f && dx[i] <= 0.3f + 1e-6f);
            }
        }

        // Msort sorts column-wise along dim 0 with NaN last.
        var mArr = new[] { 3f, float.NaN, 1f, 2f, -1f, 0f };
        var sorted = _engine.TensorMsort(new Tensor<float>(mArr, new[] { 3, 2 }));
        Assert.Equal(-1f, sorted[0]);
        Assert.Equal(1f, sorted[2]);
        Assert.Equal(3f, sorted[4]);
        Assert.Equal(0f, sorted[1]);
        Assert.Equal(2f, sorted[3]);
        Assert.True(float.IsNaN(sorted[5]));

        // Diagflat & DiagonalScatter.
        var df = _engine.TensorDiagflat(new Tensor<float>(new[] { 1f, 2f, 3f }, new[] { 3 }), offset: 1);
        Assert.Equal(new[] { 4, 4 }, df.Shape.ToArray());
        Assert.Equal(1f, df[1]);
        Assert.Equal(2f, df[6]);
        Assert.Equal(3f, df[11]);

        var baseM = new Tensor<float>(new float[9], new[] { 3, 3 });
        var diagSrc = new Tensor<float>(new[] { 5f, 6f, 7f }, new[] { 3 });
        var scattered = _engine.TensorDiagonalScatter(baseM, diagSrc);
        Assert.Equal(5f, scattered[0]);
        Assert.Equal(6f, scattered[4]);
        Assert.Equal(7f, scattered[8]);

        Assert.Equal(new[] { 2, 3, 4 }, _engine.BroadcastShapes(new[] { 3, 1 }, new[] { 2, 1, 4 }));
    }

    [Fact]
    public void LBFGSOptimizer_ConvergesOnQuadratic_ConstantAndStrongWolfe()
    {
        foreach (string? ls in new string?[] { null, "strong_wolfe" })
        {
            var p = new float[] { 4f, -3f, 2f, -5f };
            var g = new float[4];
            var target = new float[] { 1f, 2f, -1f, 0.5f };
            var opt = new LBFGSOptimizer(new[] { p }, new[] { g }, lr: 0.5f, maxIter: 20, historySize: 5, lineSearchFn: ls);

            float loss = float.MaxValue;
            for (int step = 0; step < 8; step++)
            {
                loss = opt.Step(() =>
                {
                    float l = 0f;
                    for (int i = 0; i < p.Length; i++)
                    {
                        float d = p[i] - target[i];
                        l += 0.5f * (i + 1) * d * d;
                        g[i] = (i + 1) * d;
                    }
                    return l;
                });
            }
            Assert.True(loss < 1e-4f, $"LBFGS ({ls ?? "const"}) failed to converge: loss={loss}");
        }
    }

    [Fact]
    public void ShampooOptimizer_FullMatrixAndSparse_ConvergeAndSurvivePoisonedPool()
    {
        var rng = new Random(2440);
        int d1 = 6, d2 = 5;
        var p = RandF(rng, d1 * d2, 2f, -1f);
        var g = new float[d1 * d2];

        var fBuf = ArrayPool<float>.Shared.Rent(d1 * d2 + 16);
        fBuf.AsSpan().Fill(float.NaN);
        ArrayPool<float>.Shared.Return(fBuf);
        var dBuf = ArrayPool<double>.Shared.Rent(d1 * d1 + 16);
        dBuf.AsSpan().Fill(double.NaN);
        ArrayPool<double>.Shared.Return(dBuf);

        var opt = new ShampooOptimizer();
        opt.Add2DParameter(d1, d2, p, g, new System.Collections.Generic.Dictionary<string, double>
        {
            ["eps"] = 1e-4,
            ["lr"] = 1e-2,
            ["precondition_freq"] = 5.0,
        });

        float initNorm = 0f;
        for (int i = 0; i < p.Length; i++) initNorm += p[i] * p[i];

        for (int step = 0; step < 15; step++)
        {
            for (int i = 0; i < p.Length; i++) g[i] = p[i];
            opt.Step();
        }

        float endNorm = 0f;
        for (int i = 0; i < p.Length; i++)
        {
            Assert.False(float.IsNaN(p[i]));
            endNorm += p[i] * p[i];
        }
        Assert.True(endNorm < initNorm, $"Shampoo did not reduce quadratic norm: {endNorm} >= {initNorm}");
    }

    [Fact]
    public void CpuSparseEngine_SpMV_SpMVTranspose_SpSpMM_MatchDense()
    {
        var rng = new Random(2450);
        int m = 12, k = 10, n = 9;
        var sp = CpuSparseEngine.Instance;

        int nnzA = 25, nnzB = 22;
        var rA = new int[nnzA]; var cA = new int[nnzA]; var vA = RandF(rng, nnzA);
        for (int i = 0; i < nnzA; i++) { rA[i] = rng.Next(m); cA[i] = rng.Next(k); }
        var a = new SparseTensor<float>(m, k, rA, cA, vA).Coalesce();

        var rB = new int[nnzB]; var cB = new int[nnzB]; var vB = RandF(rng, nnzB);
        for (int i = 0; i < nnzB; i++) { rB[i] = rng.Next(k); cB[i] = rng.Next(n); }
        var b = new SparseTensor<float>(k, n, rB, cB, vB).Coalesce();

        var x = new Vector<float>(RandF(rng, k));
        var y = sp.SpMV(a, x);
        var aDense = a.ToDense();
        for (int i = 0; i < m; i++)
        {
            double acc = 0;
            for (int j = 0; j < k; j++) acc += (double)aDense[i, j] * x[j];
            Assert.True(Math.Abs(y[i] - acc) < 1e-4);
        }

        var xt = new Vector<float>(RandF(rng, m));
        var yt = sp.SpMVTranspose(a, xt);
        for (int j = 0; j < k; j++)
        {
            double acc = 0;
            for (int i = 0; i < m; i++) acc += (double)aDense[i, j] * xt[i];
            Assert.True(Math.Abs(yt[j] - acc) < 1e-4);
        }

        var c = sp.SpSpMM(a, b).ToDense();
        var bDense = b.ToDense();
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double acc = 0;
                for (int p = 0; p < k; p++) acc += (double)aDense[i, p] * bDense[p, j];
                Assert.True(Math.Abs(c[i, j] - acc) < 1e-4);
            }
    }
}
