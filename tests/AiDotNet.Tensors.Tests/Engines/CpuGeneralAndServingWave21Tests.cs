using System;
using System.Buffers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Parity, pooled-buffer reuse, edge-case, and autodiff regression tests for Wave 21
/// (TorchGridSample3D, LstmCellFromGates, TensorLinearFilter, TensorWeightNorm fallback,
/// MesaScanForward/Backward, and NchwcPool).
/// </summary>
public class CpuGeneralAndServingWave21Tests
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

    [Theory]
    [InlineData(GridSampleMode.Bilinear, GridSamplePadding.Zeros, false)]
    [InlineData(GridSampleMode.Bilinear, GridSamplePadding.Border, true)]
    [InlineData(GridSampleMode.Bilinear, GridSamplePadding.Reflection, false)]
    [InlineData(GridSampleMode.Nearest, GridSamplePadding.Zeros, true)]
    public void GridSample3D_FloatAndDouble_MatchAndSurvivePoisonedPool(
        GridSampleMode mode, GridSamplePadding padding, bool alignCorners)
    {
        var rng = new Random(2101 + (int)mode * 10 + (int)padding);
        int[] inShape = { 2, 3, 4, 5, 6 };
        int[] gridShape = { 2, 3, 4, 5, 3 };
        var xD = RandD(rng, 2 * 3 * 4 * 5 * 6);
        var gD = RandD(rng, 2 * 3 * 4 * 5 * 3, 2.4, -1.2);
        var xF = Array.ConvertAll(xD, v => (float)v);
        var gF = Array.ConvertAll(gD, v => (float)v);

        PoisonDoublePool(2048);
        var outF1 = _engine.TensorGridSample3D(new Tensor<float>(xF, inShape), new Tensor<float>(gF, gridShape), mode, padding, alignCorners);
        PoisonDoublePool(2048);
        var outF2 = _engine.TensorGridSample3D(new Tensor<float>(xF, inShape), new Tensor<float>(gF, gridShape), mode, padding, alignCorners);
        var outD = _engine.TensorGridSample3D(new Tensor<double>(xD, inShape), new Tensor<double>(gD, gridShape), mode, padding, alignCorners);

        Assert.Equal(outF1.Length, outF2.Length);
        for (int i = 0; i < outF1.Length; i++)
        {
            Assert.Equal(outF1[i], outF2[i]);
            Assert.True(Math.Abs(outF1[i] - outD[i]) < 1e-4, $"Mismatch at {i}: {outF1[i]} vs {outD[i]}");
        }
    }

    [Fact]
    public void GridSample3D_Backward_MatchesFloatAndDoubleAndSurvivesPoisonedPool()
    {
        var rng = new Random(2102);
        int[] inShape = { 2, 2, 3, 3, 3 };
        int[] gridShape = { 2, 2, 3, 2, 3 };
        var xD = RandD(rng, 2 * 2 * 3 * 3 * 3);
        var gD = RandD(rng, 2 * 2 * 3 * 2 * 3, 1.4, -0.7);
        var xF = Array.ConvertAll(xD, v => (float)v);
        var gF = Array.ConvertAll(gD, v => (float)v);

        var txF = new Tensor<float>(xF, inShape);
        var tgF = new Tensor<float>(gF, gridShape);
        PoisonDoublePool(1024);
        using var tapeF = new GradientTape<float>();
        var yF = _engine.TensorGridSample3D(txF, tgF, GridSampleMode.Bilinear, GridSamplePadding.Zeros, false);
        var lossF = _engine.ReduceSum(yF, null, false);
        var gradsF = tapeF.ComputeGradients(lossF, new[] { txF, tgF });

        var txD = new Tensor<double>(xD, inShape);
        var tgD = new Tensor<double>(gD, gridShape);
        using var tapeD = new GradientTape<double>();
        var yD = _engine.TensorGridSample3D(txD, tgD, GridSampleMode.Bilinear, GridSamplePadding.Zeros, false);
        var lossD = _engine.ReduceSum(yD, null, false);
        var gradsD = tapeD.ComputeGradients(lossD, new[] { txD, tgD });

        Assert.True(gradsF.TryGetValue(txF, out var dxF) && dxF is not null);
        Assert.True(gradsF.TryGetValue(tgF, out var dgF) && dgF is not null);
        Assert.True(gradsD.TryGetValue(txD, out var dxD) && dxD is not null);
        Assert.True(gradsD.TryGetValue(tgD, out var dgD) && dgD is not null);
        for (int i = 0; i < dxF.Length; i++) Assert.True(Math.Abs(dxF[i] - dxD[i]) < 1e-4);
        for (int i = 0; i < dgF.Length; i++) Assert.True(Math.Abs(dgF[i] - dgD[i]) < 1e-4);
    }

    [Theory]
    [InlineData(4, 13)]
    [InlineData(8, 32)]
    [InlineData(3, 64)]
    public void LstmCellFromGates_ForwardAndBackward_MatchReference(int batch, int hidden)
    {
        var rng = new Random(2110 + batch * 100 + hidden);
        var gD = RandD(rng, batch * 4 * hidden, 2.0, -1.0);
        var cD = RandD(rng, batch * hidden, 2.0, -1.0);
        var gF = Array.ConvertAll(gD, v => (float)v);
        var cF = Array.ConvertAll(cD, v => (float)v);

        PoisonFloatPool(batch * 4 * hidden + 64);
        var hF = _engine.LstmCellFromGates(new Tensor<float>(gF, new[] { batch, 4 * hidden }),
            new Tensor<float>(cF, new[] { batch, hidden }), out var nextCF);
        var hD = _engine.LstmCellFromGates(new Tensor<double>(gD, new[] { batch, 4 * hidden }),
            new Tensor<double>(cD, new[] { batch, hidden }), out var nextCD);

        for (int i = 0; i < hF.Length; i++)
        {
            Assert.True(Math.Abs(hF[i] - hD[i]) < 1e-5, $"h mismatch at {i}: {hF[i]} vs {hD[i]}");
            Assert.True(Math.Abs(nextCF[i] - nextCD[i]) < 1e-5, $"c mismatch at {i}: {nextCF[i]} vs {nextCD[i]}");
        }

        var tgF = new Tensor<float>(gF, new[] { batch, 4 * hidden });
        var tcF = new Tensor<float>(cF, new[] { batch, hidden });
        PoisonFloatPool(batch * 4 * hidden + 64);
        using var tapeF = new GradientTape<float>();
        var thF = _engine.LstmCellFromGates(tgF, tcF, out var tncF);
        var lossF = _engine.TensorAdd(_engine.ReduceSum(thF, null, false), _engine.ReduceSum(tncF, null, false));
        var gradsF = tapeF.ComputeGradients(lossF, new[] { tgF, tcF });

        var tgD = new Tensor<double>(gD, new[] { batch, 4 * hidden });
        var tcD = new Tensor<double>(cD, new[] { batch, hidden });
        using var tapeD = new GradientTape<double>();
        var thD = _engine.LstmCellFromGates(tgD, tcD, out var tncD);
        var lossD = _engine.TensorAdd(_engine.ReduceSum(thD, null, false), _engine.ReduceSum(tncD, null, false));
        var gradsD = tapeD.ComputeGradients(lossD, new[] { tgD, tcD });

        Assert.True(gradsF.TryGetValue(tgF, out var dgF) && dgF is not null);
        Assert.True(gradsF.TryGetValue(tcF, out var dcF) && dcF is not null);
        Assert.True(gradsD.TryGetValue(tgD, out var dgD) && dgD is not null);
        Assert.True(gradsD.TryGetValue(tcD, out var dcD) && dcD is not null);
        for (int i = 0; i < dgF.Length; i++) Assert.True(Math.Abs(dgF[i] - dgD[i]) < 1e-5);
        for (int i = 0; i < dcF.Length; i++) Assert.True(Math.Abs(dcF[i] - dcD[i]) < 1e-5);
    }

    [Fact]
    public void LinearFilter_MatchesReference_WithZiUnequalOrdersAndGuard()
    {
        var rng = new Random(2120);
        int signals = 5, length = 37;
        double[] b = { 0.4, -0.2 };
        double[] a = { 2.0, -0.6, 0.2, -0.05 };
        int order = 4;
        var xD = RandD(rng, signals * length);
        var ziD = RandD(rng, signals * (order - 1));

        PoisonDoublePool(512);
        var yD = _engine.TensorLinearFilter(
            new Tensor<double>(b, new[] { b.Length }),
            new Tensor<double>(a, new[] { a.Length }),
            new Tensor<double>(xD, new[] { signals, length }),
            new Tensor<double>(ziD, new[] { signals, order - 1 }));
        var yF = _engine.TensorLinearFilter(
            new Tensor<float>(Array.ConvertAll(b, v => (float)v), new[] { b.Length }),
            new Tensor<float>(Array.ConvertAll(a, v => (float)v), new[] { a.Length }),
            new Tensor<float>(Array.ConvertAll(xD, v => (float)v), new[] { signals, length }),
            new Tensor<float>(Array.ConvertAll(ziD, v => (float)v), new[] { signals, order - 1 }));

        // Direct form II transposed scalar reference.
        for (int s = 0; s < signals; s++)
        {
            var z = new double[order];
            Array.Copy(ziD, s * (order - 1), z, 0, order - 1);
            for (int n = 0; n < length; n++)
            {
                double xn = xD[s * length + n];
                double yn = (b[0] / a[0]) * xn + z[0];
                for (int k = 1; k < order; k++)
                {
                    double t = (k < b.Length ? (b[k] / a[0]) * xn : 0.0) - (k < a.Length ? (a[k] / a[0]) * yn : 0.0);
                    z[k - 1] = t + z[k];
                }
                Assert.True(Math.Abs(yD[s * length + n] - yn) < 1e-12);
                Assert.True(Math.Abs(yF[s * length + n] - yn) < 1e-5);
            }
        }

        // Guarded path clamps NaN and large magnitudes.
        var xGuard = new[] { 100.0, double.NaN, -100.0, 0.5 };
        var yGuard = _engine.TensorLinearFilterGuarded(
            new Tensor<double>(new[] { 1.0 }, new[] { 1 }),
            new Tensor<double>(new[] { 1.0 }, new[] { 1 }),
            new Tensor<double>(xGuard, new[] { 1, 4 }),
            null, 2.5);
        Assert.Equal(2.5, yGuard[0]);
        Assert.Equal(0.0, yGuard[1]);
        Assert.Equal(-2.5, yGuard[2]);
        Assert.Equal(0.5, yGuard[3]);

        // Zero a[0] throws.
        Assert.Throws<ArgumentException>(() => _engine.TensorLinearFilter(
            new Tensor<double>(b, new[] { b.Length }),
            new Tensor<double>(new[] { 0.0, 1.0 }, new[] { 2 }),
            new Tensor<double>(xD, new[] { signals, length })));
    }

    [Fact]
    public void WeightNorm_AliasedFallbackForwardAndBackward_MatchOutOfPlace()
    {
        var rng = new Random(2130);
        int rows = 16, cols = 48;
        var vArr = RandF(rng, rows * cols);
        var gArr = RandF(rng, rows, 1.5f, 0.25f);
        var goArr = RandF(rng, rows * cols);

        var vRef = new Tensor<float>((float[])vArr.Clone(), new[] { rows, cols });
        var gRef = new Tensor<float>((float[])gArr.Clone(), new[] { rows });
        var outRef = _engine.TensorWeightNorm(vRef, gRef, 1e-12);

        PoisonFloatPool(rows * cols + 64);
        var vInPlace = new Tensor<float>((float[])vArr.Clone(), new[] { rows, cols });
        _engine.TensorWeightNormInto(vInPlace, vInPlace, gRef, 1e-12);
        for (int i = 0; i < outRef.Length; i++)
            Assert.True(Math.Abs(outRef[i] - vInPlace[i]) < 1e-6);

        // Backward aliased vs out-of-place (with and without accumulate).
        var goRef = new Tensor<float>((float[])goArr.Clone(), new[] { rows, cols });
        var dvRef = new Tensor<float>(new[] { rows, cols });
        var dgRef = new Tensor<float>(new[] { rows });
        _engine.TensorWeightNormBackwardInto(goRef, vRef, gRef, dvRef, dgRef, 1e-12, false, false);

        PoisonFloatPool(rows * cols + 64);
        var goAlias = new Tensor<float>((float[])goArr.Clone(), new[] { rows, cols });
        var gAlias = new Tensor<float>((float[])gArr.Clone(), new[] { rows });
        _engine.TensorWeightNormBackwardInto(goAlias, vRef, gAlias, goAlias, gAlias, 1e-12, false, false);
        for (int i = 0; i < dvRef.Length; i++) Assert.True(Math.Abs(dvRef[i] - goAlias[i]) < 1e-6);
        for (int i = 0; i < dgRef.Length; i++) Assert.True(Math.Abs(dgRef[i] - gAlias[i]) < 1e-6);
    }

    [Fact]
    public void MesaScan_ForwardAndBackward_FloatMatchesDoubleAndSurvivesPoisonedPool()
    {
        var rng = new Random(2140);
        int b = 3, t = 9, heads = 4, dim = 6, model = heads * dim;
        var qD = RandD(rng, b * t * model, 0.5, -0.25);
        var kD = RandD(rng, b * t * model, 0.5, -0.25);
        var vD = RandD(rng, b * t * model, 0.5, -0.25);
        var w0D = RandD(rng, heads * dim * dim, 0.5, -0.25);
        var qF = Array.ConvertAll(qD, x => (float)x);
        var kF = Array.ConvertAll(kD, x => (float)x);
        var vF = Array.ConvertAll(vD, x => (float)x);
        var w0F = Array.ConvertAll(w0D, x => (float)x);

        PoisonDoublePool(4096);
        var tqF = new Tensor<float>(qF, new[] { b, t, model });
        var tkF = new Tensor<float>(kF, new[] { b, t, model });
        var tvF = new Tensor<float>(vF, new[] { b, t, model });
        var twF = new Tensor<float>(w0F, new[] { heads, dim, dim });
        using var tapeF = new GradientTape<float>();
        var yF = _engine.MesaScanForward(tqF, tkF, tvF, twF, 0.1f, heads);
        var lossF = _engine.ReduceSum(yF, null, false);
        var gradsF = tapeF.ComputeGradients(lossF, new[] { tqF, tkF, tvF, twF });

        var tqD = new Tensor<double>(qD, new[] { b, t, model });
        var tkD = new Tensor<double>(kD, new[] { b, t, model });
        var tvD = new Tensor<double>(vD, new[] { b, t, model });
        var twD = new Tensor<double>(w0D, new[] { heads, dim, dim });
        using var tapeD = new GradientTape<double>();
        var yD = _engine.MesaScanForward(tqD, tkD, tvD, twD, 0.1, heads);
        var lossD = _engine.ReduceSum(yD, null, false);
        var gradsD = tapeD.ComputeGradients(lossD, new[] { tqD, tkD, tvD, twD });

        for (int i = 0; i < yF.Length; i++) Assert.True(Math.Abs(yF[i] - yD[i]) < 1e-4, $"y mismatch at {i}");
        Assert.True(gradsF.TryGetValue(tqF, out var dqF) && dqF is not null);
        Assert.True(gradsF.TryGetValue(tkF, out var dkF) && dkF is not null);
        Assert.True(gradsF.TryGetValue(tvF, out var dvF) && dvF is not null);
        Assert.True(gradsF.TryGetValue(twF, out var dwF) && dwF is not null);
        Assert.True(gradsD.TryGetValue(tqD, out var dqD) && dqD is not null);
        Assert.True(gradsD.TryGetValue(tkD, out var dkD) && dkD is not null);
        Assert.True(gradsD.TryGetValue(tvD, out var dvD) && dvD is not null);
        Assert.True(gradsD.TryGetValue(twD, out var dwD) && dwD is not null);
        for (int i = 0; i < dqF.Length; i++) Assert.True(Math.Abs(dqF[i] - dqD[i]) < 1e-3);
        for (int i = 0; i < dkF.Length; i++) Assert.True(Math.Abs(dkF[i] - dkD[i]) < 1e-3);
        for (int i = 0; i < dvF.Length; i++) Assert.True(Math.Abs(dvF[i] - dvD[i]) < 1e-3);
        for (int i = 0; i < dwF.Length; i++) Assert.True(Math.Abs(dwF[i] - dwD[i]) < 1e-3);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NchwcPool_MaxAvgGlobal_MatchScalarReference(bool countIncludePad)
    {
        var rng = new Random(2150 + (countIncludePad ? 1 : 0));
        int n = 2, c = 24, cg = c / 8, h = 7, w = 9;
        int kH = 3, kW = 3, sH = 2, sW = 2, padH = 1, padW = 1;
        int oH = (h + 2 * padH - kH) / sH + 1;
        int oW = (w + 2 * padW - kW) / sW + 1;
        var input = RandF(rng, n * cg * h * w * 8);
        var outMax = new float[n * cg * oH * oW * 8];
        var outAvg = new float[n * cg * oH * oW * 8];
        var outGlob = new float[n * c];

        NchwcPool.MaxPoolNchwc8(input, outMax, n, c, h, w, oH, oW, kH, kW, sH, sW, padH, padW);
        NchwcPool.AvgPoolNchwc8(input, outAvg, n, c, h, w, oH, oW, kH, kW, sH, sW, padH, padW, countIncludePad);
        NchwcPool.GlobalAvgPoolNchwc8(input, outGlob, n, c, h, w);

        for (int bi = 0; bi < n; bi++)
        {
            for (int g = 0; g < cg; g++)
            {
                for (int oh = 0; oh < oH; oh++)
                {
                    for (int ow = 0; ow < oW; ow++)
                    {
                        for (int cb = 0; cb < 8; cb++)
                        {
                            float mx = float.NegativeInfinity, sm = 0f;
                            int cnt = 0;
                            for (int kh = 0; kh < kH; kh++)
                            {
                                int ih = oh * sH + kh - padH;
                                if (ih < 0 || ih >= h) continue;
                                for (int kw = 0; kw < kW; kw++)
                                {
                                    int iw = ow * sW + kw - padW;
                                    if (iw < 0 || iw >= w) continue;
                                    float v = input[(((bi * cg + g) * h + ih) * w + iw) * 8 + cb];
                                    if (v > mx) mx = v;
                                    sm += v;
                                    cnt++;
                                }
                            }
                            int oIdx = (((bi * cg + g) * oH + oh) * oW + ow) * 8 + cb;
                            float expectedAvg = sm / (countIncludePad ? kH * kW : Math.Max(cnt, 1));
                            Assert.Equal(mx, outMax[oIdx]);
                            Assert.True(Math.Abs(expectedAvg - outAvg[oIdx]) < 1e-6f);
                        }
                    }
                }
                for (int cb = 0; cb < 8; cb++)
                {
                    double sm = 0;
                    for (int ih = 0; ih < h; ih++)
                        for (int iw = 0; iw < w; iw++)
                            sm += input[(((bi * cg + g) * h + ih) * w + iw) * 8 + cb];
                    Assert.True(Math.Abs(sm / (h * w) - outGlob[bi * c + g * 8 + cb]) < 1e-5);
                }
            }
        }
    }
}
