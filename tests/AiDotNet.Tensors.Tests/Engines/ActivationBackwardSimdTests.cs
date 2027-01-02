using System;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Parity, ragged-length, IEEE-754 edge-case, and opt-in benchmark tests for SIMD + parallel
/// CPU activation backward kernels:
/// <c>LeakyReluBackward</c>, <c>SwishBackward</c>, <c>MishBackward</c>, <c>SoftplusBackward</c>,
/// <c>HardswishBackward</c>, <c>SeluBackward</c>, <c>HardsigmoidBackward</c>, <c>Relu6Backward</c>,
/// and <c>EluBackward</c>.
/// </summary>
public class ActivationBackwardSimdTests
{
    private const double SeluAlpha = 1.6732632423543772;
    private const double SeluScale = 1.0507009873554805;

    private readonly ITestOutputHelper _output;
    private readonly CpuEngine _engine = new();

    public ActivationBackwardSimdTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static readonly int[] RaggedLengths =
        { 0, 1, 3, 7, 8, 9, 15, 16, 17, 31, 33, 1025, 65537 };

    private static float[] MakeFloatData(int n, int seed, double scale = 6.0)
    {
        var data = new float[n];
        var rng = new Random(seed);
        for (int i = 0; i < n; i++)
            data[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
        return data;
    }

    private static double[] MakeDoubleData(int n, int seed, double scale = 6.0)
    {
        var data = new double[n];
        var rng = new Random(seed);
        for (int i = 0; i < n; i++)
            data[i] = (rng.NextDouble() * 2.0 - 1.0) * scale;
        return data;
    }

    private static void AssertFloatClose(float expected, float actual, float tol, string context)
    {
        if (float.IsNaN(expected))
        {
            Assert.True(float.IsNaN(actual), $"{context}: expected NaN, got {actual}");
            return;
        }
        if (float.IsInfinity(expected))
        {
            Assert.Equal(expected, actual);
            return;
        }
        float diff = Math.Abs(expected - actual);
        float limit = tol * Math.Max(1f, Math.Abs(expected));
        Assert.True(diff <= limit, $"{context}: expected {expected:G9}, actual {actual:G9}, diff {diff:E3} > {limit:E3}");
    }

    private static void AssertDoubleClose(double expected, double actual, double tol, string context)
    {
        if (double.IsNaN(expected))
        {
            Assert.True(double.IsNaN(actual), $"{context}: expected NaN, got {actual}");
            return;
        }
        if (double.IsInfinity(expected))
        {
            Assert.Equal(expected, actual);
            return;
        }
        double diff = Math.Abs(expected - actual);
        double limit = tol * Math.Max(1.0, Math.Abs(expected));
        Assert.True(diff <= limit, $"{context}: expected {expected:G17}, actual {actual:G17}, diff {diff:E3} > {limit:E3}");
    }

    [Fact]
    public void AllActivationBackwards_Float_RaggedLengths_MatchScalarReference()
    {
        const double negSlope = 0.2;
        const double eluAlpha = 1.5;

        foreach (int n in RaggedLengths)
        {
            var gArr = MakeFloatData(n, 1000 + n, 3.0);
            var xArr = MakeFloatData(n, 2000 + n, 8.0);
            var eluOutArr = new float[n];
            for (int i = 0; i < n; i++)
                eluOutArr[i] = xArr[i] > 0f ? xArr[i] : (float)(eluAlpha * (Math.Exp(xArr[i]) - 1.0));

            var g = new Tensor<float>(gArr, new[] { n });
            var x = new Tensor<float>(xArr, new[] { n });
            var eluOut = new Tensor<float>(eluOutArr, new[] { n });

            var rLeaky = _engine.LeakyReluBackward(g, x, negSlope).GetDataArray();
            var rSwish = _engine.SwishBackward(g, x).GetDataArray();
            var rMish = _engine.MishBackward(g, x).GetDataArray();
            var rSoftplus = _engine.SoftplusBackward(g, x).GetDataArray();
            var rHardswish = _engine.HardswishBackward(g, x).GetDataArray();
            var rSelu = _engine.SeluBackward(g, x).GetDataArray();
            var rHardsig = _engine.HardsigmoidBackward(g, x).GetDataArray();
            var rRelu6 = _engine.Relu6Backward(g, x).GetDataArray();
            var rElu = _engine.EluBackward(g, x, eluOut, eluAlpha).GetDataArray();

            for (int i = 0; i < n; i++)
            {
                float gi = gArr[i];
                float xi = xArr[i];
                double xd = xi;
                double gd = gi;

                // LeakyReLU
                AssertFloatClose(xi > 0f ? gi : gi * (float)negSlope, rLeaky[i], 1e-6f, $"LeakyRelu f32 n={n} i={i}");

                // Swish
                double sig = 1.0 / (1.0 + Math.Exp(-xd));
                AssertFloatClose((float)(gd * (sig + xd * sig * (1.0 - sig))), rSwish[i], 1e-5f, $"Swish f32 n={n} i={i}");

                // Mish
                double sp = Math.Log(1.0 + Math.Exp(xd));
                double tsp = Math.Tanh(sp);
                double mishD = tsp + xd * sig * (1.0 - tsp * tsp);
                AssertFloatClose((float)(gd * mishD), rMish[i], 1e-5f, $"Mish f32 n={n} i={i}");

                // Softplus
                AssertFloatClose((float)(gd * sig), rSoftplus[i], 1e-5f, $"Softplus f32 n={n} i={i}");

                // Hardswish (PyTorch convention: ramp includes endpoints -3 and +3)
                double hsD = xd < -3.0 ? 0.0 : xd > 3.0 ? 1.0 : (2.0 * xd + 3.0) / 6.0;
                AssertFloatClose((float)(gd * hsD), rHardswish[i], 1e-6f, $"Hardswish f32 n={n} i={i}");

                // SELU
                double seluD = xd >= 0.0 ? SeluScale : SeluScale * SeluAlpha * Math.Exp(xd);
                AssertFloatClose((float)(gd * seluD), rSelu[i], 1e-5f, $"Selu f32 n={n} i={i}");

                // Hardsigmoid
                float hsigD = (xi > -3f && xi < 3f) ? (1f / 6f) : 0f;
                AssertFloatClose(gi * hsigD, rHardsig[i], 1e-6f, $"Hardsigmoid f32 n={n} i={i}");

                // ReLU6
                AssertFloatClose((xi > 0f && xi < 6f) ? gi : 0f, rRelu6[i], 0f, $"Relu6 f32 n={n} i={i}");

                // ELU
                double eluD = xd > 0.0 ? 1.0 : (double)eluOutArr[i] + eluAlpha;
                AssertFloatClose((float)(gd * eluD), rElu[i], 1e-6f, $"Elu f32 n={n} i={i}");
            }
        }
    }

    [Fact]
    public void AllActivationBackwards_Double_RaggedLengths_MatchScalarReference()
    {
        const double negSlope = 0.2;
        const double eluAlpha = 1.5;

        foreach (int n in RaggedLengths)
        {
            var gArr = MakeDoubleData(n, 3000 + n, 3.0);
            var xArr = MakeDoubleData(n, 4000 + n, 8.0);
            var eluOutArr = new double[n];
            for (int i = 0; i < n; i++)
                eluOutArr[i] = xArr[i] > 0.0 ? xArr[i] : eluAlpha * (Math.Exp(xArr[i]) - 1.0);

            var g = new Tensor<double>(gArr, new[] { n });
            var x = new Tensor<double>(xArr, new[] { n });
            var eluOut = new Tensor<double>(eluOutArr, new[] { n });

            var rLeaky = _engine.LeakyReluBackward(g, x, negSlope).GetDataArray();
            var rSwish = _engine.SwishBackward(g, x).GetDataArray();
            var rMish = _engine.MishBackward(g, x).GetDataArray();
            var rSoftplus = _engine.SoftplusBackward(g, x).GetDataArray();
            var rHardswish = _engine.HardswishBackward(g, x).GetDataArray();
            var rSelu = _engine.SeluBackward(g, x).GetDataArray();
            var rHardsig = _engine.HardsigmoidBackward(g, x).GetDataArray();
            var rRelu6 = _engine.Relu6Backward(g, x).GetDataArray();
            var rElu = _engine.EluBackward(g, x, eluOut, eluAlpha).GetDataArray();

            for (int i = 0; i < n; i++)
            {
                double gi = gArr[i];
                double xi = xArr[i];

                AssertDoubleClose(xi > 0.0 ? gi : gi * negSlope, rLeaky[i], 1e-14, $"LeakyRelu f64 n={n} i={i}");

                double sig = 1.0 / (1.0 + Math.Exp(-xi));
                AssertDoubleClose(gi * (sig + xi * sig * (1.0 - sig)), rSwish[i], 1e-11, $"Swish f64 n={n} i={i}");

                double sp = Math.Log(1.0 + Math.Exp(xi));
                double tsp = Math.Tanh(sp);
                double mishD = tsp + xi * sig * (1.0 - tsp * tsp);
                AssertDoubleClose(gi * mishD, rMish[i], 1e-11, $"Mish f64 n={n} i={i}");

                AssertDoubleClose(gi * sig, rSoftplus[i], 1e-11, $"Softplus f64 n={n} i={i}");

                double hsD = xi < -3.0 ? 0.0 : xi > 3.0 ? 1.0 : (2.0 * xi + 3.0) / 6.0;
                AssertDoubleClose(gi * hsD, rHardswish[i], 1e-14, $"Hardswish f64 n={n} i={i}");

                double seluD = xi >= 0.0 ? SeluScale : SeluScale * SeluAlpha * Math.Exp(xi);
                AssertDoubleClose(gi * seluD, rSelu[i], 1e-11, $"Selu f64 n={n} i={i}");

                double hsigD = (xi > -3.0 && xi < 3.0) ? (1.0 / 6.0) : 0.0;
                AssertDoubleClose(gi * hsigD, rHardsig[i], 1e-14, $"Hardsigmoid f64 n={n} i={i}");

                AssertDoubleClose((xi > 0.0 && xi < 6.0) ? gi : 0.0, rRelu6[i], 0.0, $"Relu6 f64 n={n} i={i}");

                double eluD = xi > 0.0 ? 1.0 : eluOutArr[i] + eluAlpha;
                AssertDoubleClose(gi * eluD, rElu[i], 1e-14, $"Elu f64 n={n} i={i}");
            }
        }
    }

    [Fact]
    public void AllActivationBackwards_EdgeValues_MatchIeee754Reference()
    {
        float[] xEdgeF =
        {
            float.NaN, float.PositiveInfinity, float.NegativeInfinity,
            0f, -0f, -3f, 3f, 6f, -3.0001f, 2.9999f, 5.9999f, 6.0001f,
            float.Epsilon, -float.Epsilon, -20f, 20f, -50f, 50f, -100f, 100f,
            -1e-30f, 1e-30f, -1f, 1f
        };
        float[] gEdgeF = new float[xEdgeF.Length];
        float[] oEdgeF = new float[xEdgeF.Length];
        for (int i = 0; i < xEdgeF.Length; i++)
        {
            gEdgeF[i] = (i % 5 == 0) ? -2.5f : 1.75f;
            oEdgeF[i] = xEdgeF[i] > 0f ? xEdgeF[i] : (float)(Math.Exp(xEdgeF[i]) - 1.0);
        }

        var gF = new Tensor<float>(gEdgeF, new[] { xEdgeF.Length });
        var xF = new Tensor<float>(xEdgeF, new[] { xEdgeF.Length });
        var oF = new Tensor<float>(oEdgeF, new[] { xEdgeF.Length });

        var rLeakyF = _engine.LeakyReluBackward(gF, xF, 0.1).GetDataArray();
        var rSwishF = _engine.SwishBackward(gF, xF).GetDataArray();
        var rMishF = _engine.MishBackward(gF, xF).GetDataArray();
        var rSoftplusF = _engine.SoftplusBackward(gF, xF).GetDataArray();
        var rHardswishF = _engine.HardswishBackward(gF, xF).GetDataArray();
        var rSeluF = _engine.SeluBackward(gF, xF).GetDataArray();
        var rHardsigF = _engine.HardsigmoidBackward(gF, xF).GetDataArray();
        var rRelu6F = _engine.Relu6Backward(gF, xF).GetDataArray();
        var rEluF = _engine.EluBackward(gF, xF, oF, 1.0).GetDataArray();

        for (int i = 0; i < xEdgeF.Length; i++)
        {
            float xi = xEdgeF[i];
            float gi = gEdgeF[i];
            AssertFloatClose(xi > 0f ? gi : gi * 0.1f, rLeakyF[i], 1e-6f, $"Edge LeakyRelu f32 i={i}");

            float sig = 1f / (1f + (float)Math.Exp(-xi));
            AssertFloatClose(gi * (sig + xi * sig * (1f - sig)), rSwishF[i], 1e-5f, $"Edge Swish f32 i={i}");

            float mishExpectedF;
            if (xi > 20f)
            {
                mishExpectedF = gi;
            }
            else
            {
                float sp = (float)Math.Log(1.0 + Math.Exp(xi));
                float tsp = (float)Math.Tanh(sp);
                mishExpectedF = gi * (tsp + xi * sig * (1f - tsp * tsp));
            }
            AssertFloatClose(mishExpectedF, rMishF[i], 1e-5f, $"Edge Mish f32 i={i}");

            AssertFloatClose(gi * sig, rSoftplusF[i], 1e-5f, $"Edge Softplus f32 i={i}");

            double hsD = xi < -3.0 ? 0.0 : xi > 3.0 ? 1.0 : (2.0 * xi + 3.0) / 6.0;
            AssertFloatClose((float)(gi * hsD), rHardswishF[i], 1e-6f, $"Edge Hardswish f32 i={i}");

            double seluD = xi >= 0.0 ? SeluScale : SeluScale * SeluAlpha * Math.Exp(xi);
            AssertFloatClose((float)(gi * seluD), rSeluF[i], 1e-5f, $"Edge Selu f32 i={i}");

            float hsigD = (xi > -3f && xi < 3f) ? (1f / 6f) : 0f;
            AssertFloatClose(gi * hsigD, rHardsigF[i], 1e-6f, $"Edge Hardsigmoid f32 i={i}");

            AssertFloatClose((xi > 0f && xi < 6f) ? gi : 0f, rRelu6F[i], 0f, $"Edge Relu6 f32 i={i}");

            double eluD = xi > 0.0 ? 1.0 : (double)oEdgeF[i] + 1.0;
            AssertFloatClose((float)(gi * eluD), rEluF[i], 1e-6f, $"Edge Elu f32 i={i}");
        }

        double[] xEdgeD =
        {
            double.NaN, double.PositiveInfinity, double.NegativeInfinity,
            0.0, -0.0, -3.0, 3.0, 6.0, -3.0001, 2.9999, 5.9999, 6.0001,
            double.Epsilon, -double.Epsilon, -20.0, 20.0, -150.0, 150.0, -800.0, 800.0,
            -1e-100, 1e-100, -1.0, 1.0
        };
        double[] gEdgeD = new double[xEdgeD.Length];
        double[] oEdgeD = new double[xEdgeD.Length];
        for (int i = 0; i < xEdgeD.Length; i++)
        {
            gEdgeD[i] = (i % 5 == 0) ? -2.5 : 1.75;
            oEdgeD[i] = xEdgeD[i] > 0.0 ? xEdgeD[i] : Math.Exp(xEdgeD[i]) - 1.0;
        }

        var gD = new Tensor<double>(gEdgeD, new[] { xEdgeD.Length });
        var xD = new Tensor<double>(xEdgeD, new[] { xEdgeD.Length });
        var oD = new Tensor<double>(oEdgeD, new[] { xEdgeD.Length });

        var rLeakyD = _engine.LeakyReluBackward(gD, xD, 0.1).GetDataArray();
        var rSwishD = _engine.SwishBackward(gD, xD).GetDataArray();
        var rMishD = _engine.MishBackward(gD, xD).GetDataArray();
        var rSoftplusD = _engine.SoftplusBackward(gD, xD).GetDataArray();
        var rHardswishD = _engine.HardswishBackward(gD, xD).GetDataArray();
        var rSeluD = _engine.SeluBackward(gD, xD).GetDataArray();
        var rHardsigD = _engine.HardsigmoidBackward(gD, xD).GetDataArray();
        var rRelu6D = _engine.Relu6Backward(gD, xD).GetDataArray();
        var rEluD = _engine.EluBackward(gD, xD, oD, 1.0).GetDataArray();

        for (int i = 0; i < xEdgeD.Length; i++)
        {
            double xi = xEdgeD[i];
            double gi = gEdgeD[i];
            AssertDoubleClose(xi > 0.0 ? gi : gi * 0.1, rLeakyD[i], 1e-14, $"Edge LeakyRelu f64 i={i}");

            double sig = 1.0 / (1.0 + Math.Exp(-xi));
            AssertDoubleClose(gi * (sig + xi * sig * (1.0 - sig)), rSwishD[i], 1e-11, $"Edge Swish f64 i={i}");

            double sp = Math.Log(1.0 + Math.Exp(xi));
            double tsp = Math.Tanh(sp);
            AssertDoubleClose(gi * (tsp + xi * sig * (1.0 - tsp * tsp)), rMishD[i], 1e-11, $"Edge Mish f64 i={i}");

            AssertDoubleClose(gi * sig, rSoftplusD[i], 1e-11, $"Edge Softplus f64 i={i}");

            double hsD = xi < -3.0 ? 0.0 : xi > 3.0 ? 1.0 : (2.0 * xi + 3.0) / 6.0;
            AssertDoubleClose(gi * hsD, rHardswishD[i], 1e-14, $"Edge Hardswish f64 i={i}");

            double seluD = xi >= 0.0 ? SeluScale : SeluScale * SeluAlpha * Math.Exp(xi);
            AssertDoubleClose(gi * seluD, rSeluD[i], 1e-11, $"Edge Selu f64 i={i}");

            double hsigD = (xi > -3.0 && xi < 3.0) ? (1.0 / 6.0) : 0.0;
            AssertDoubleClose(gi * hsigD, rHardsigD[i], 1e-14, $"Edge Hardsigmoid f64 i={i}");

            AssertDoubleClose((xi > 0.0 && xi < 6.0) ? gi : 0.0, rRelu6D[i], 0.0, $"Edge Relu6 f64 i={i}");

            double eluD = xi > 0.0 ? 1.0 : oEdgeD[i] + 1.0;
            AssertDoubleClose(gi * eluD, rEluD[i], 1e-14, $"Edge Elu f64 i={i}");
        }
    }

    [Fact]
    public void AllActivationBackwards_NonContiguousTransposedViews_MatchContiguous()
    {
        const int rows = 37;
        const int cols = 29;
        var gFBase = new Tensor<float>(MakeFloatData(rows * cols, 501, 2.0), new[] { rows, cols });
        var xFBase = new Tensor<float>(MakeFloatData(rows * cols, 502, 5.0), new[] { rows, cols });
        var gFView = gFBase.Transpose(new[] { 1, 0 });
        var xFView = xFBase.Transpose(new[] { 1, 0 });
        var gFContig = gFView.Contiguous();
        var xFContig = xFView.Contiguous();

        Assert.Equal(_engine.SeluBackward(gFContig, xFContig).GetDataArray(), _engine.SeluBackward(gFView, xFView).GetDataArray());
        Assert.Equal(_engine.HardsigmoidBackward(gFContig, xFContig).GetDataArray(), _engine.HardsigmoidBackward(gFView, xFView).GetDataArray());
        Assert.Equal(_engine.Relu6Backward(gFContig, xFContig).GetDataArray(), _engine.Relu6Backward(gFView, xFView).GetDataArray());

        var gDBase = new Tensor<double>(MakeDoubleData(rows * cols, 601, 2.0), new[] { rows, cols });
        var xDBase = new Tensor<double>(MakeDoubleData(rows * cols, 602, 5.0), new[] { rows, cols });
        var oDBase = _engine.ELU(xDBase, 1.0);
        var gDView = gDBase.Transpose(new[] { 1, 0 });
        var xDView = xDBase.Transpose(new[] { 1, 0 });
        var oDView = oDBase.Transpose(new[] { 1, 0 });
        var gDContig = gDView.Contiguous();
        var xDContig = xDView.Contiguous();
        var oDContig = oDView.Contiguous();

        Assert.Equal(_engine.LeakyReluBackward(gDContig, xDContig, 0.2).GetDataArray(), _engine.LeakyReluBackward(gDView, xDView, 0.2).GetDataArray());
        Assert.Equal(_engine.SwishBackward(gDContig, xDContig).GetDataArray(), _engine.SwishBackward(gDView, xDView).GetDataArray());
        Assert.Equal(_engine.MishBackward(gDContig, xDContig).GetDataArray(), _engine.MishBackward(gDView, xDView).GetDataArray());
        Assert.Equal(_engine.SoftplusBackward(gDContig, xDContig).GetDataArray(), _engine.SoftplusBackward(gDView, xDView).GetDataArray());
        Assert.Equal(_engine.HardswishBackward(gDContig, xDContig).GetDataArray(), _engine.HardswishBackward(gDView, xDView).GetDataArray());
        Assert.Equal(_engine.SeluBackward(gDContig, xDContig).GetDataArray(), _engine.SeluBackward(gDView, xDView).GetDataArray());
        Assert.Equal(_engine.HardsigmoidBackward(gDContig, xDContig).GetDataArray(), _engine.HardsigmoidBackward(gDView, xDView).GetDataArray());
        Assert.Equal(_engine.Relu6Backward(gDContig, xDContig).GetDataArray(), _engine.Relu6Backward(gDView, xDView).GetDataArray());
        Assert.Equal(_engine.EluBackward(gDContig, xDContig, oDContig, 1.0).GetDataArray(), _engine.EluBackward(gDView, xDView, oDView, 1.0).GetDataArray());
    }

    [Fact]
    public void Benchmark_1M_Elements_OptIn()
    {
        if (Environment.GetEnvironmentVariable("AIDOTNET_RUN_ACTIVATION_BWD_BENCH") != "1")
            return;

        const int n = 1_000_000;
        const int warmup = 3;
        const int iters = 9;

        var gF = new Tensor<float>(MakeFloatData(n, 11, 2.0), new[] { n });
        var xF = new Tensor<float>(MakeFloatData(n, 22, 6.0), new[] { n });
        var oF = _engine.ELU(xF, 1.0);

        var gD = new Tensor<double>(MakeDoubleData(n, 33, 2.0), new[] { n });
        var xD = new Tensor<double>(MakeDoubleData(n, 44, 6.0), new[] { n });
        var oD = _engine.ELU(xD, 1.0);

        void Measure(string label, Action act)
        {
            for (int w = 0; w < warmup; w++) act();
            var times = new double[iters];
            var sw = new Stopwatch();
            for (int k = 0; k < iters; k++)
            {
                sw.Restart();
                act();
                sw.Stop();
                times[k] = sw.Elapsed.TotalMilliseconds;
            }
            Array.Sort(times);
            _output.WriteLine($"BENCH|{label}|median={times[iters / 2]:F3}|min={times[0]:F3}|max={times[iters - 1]:F3}");
        }

        Measure("LeakyReluBackward<float>", () => _engine.LeakyReluBackward(gF, xF, 0.2));
        Measure("LeakyReluBackward<double>", () => _engine.LeakyReluBackward(gD, xD, 0.2));
        Measure("SwishBackward<float>", () => _engine.SwishBackward(gF, xF));
        Measure("SwishBackward<double>", () => _engine.SwishBackward(gD, xD));
        Measure("MishBackward<float>", () => _engine.MishBackward(gF, xF));
        Measure("MishBackward<double>", () => _engine.MishBackward(gD, xD));
        Measure("SoftplusBackward<float>", () => _engine.SoftplusBackward(gF, xF));
        Measure("SoftplusBackward<double>", () => _engine.SoftplusBackward(gD, xD));
        Measure("HardswishBackward<float>", () => _engine.HardswishBackward(gF, xF));
        Measure("HardswishBackward<double>", () => _engine.HardswishBackward(gD, xD));
        Measure("SeluBackward<float>", () => _engine.SeluBackward(gF, xF));
        Measure("SeluBackward<double>", () => _engine.SeluBackward(gD, xD));
        Measure("HardsigmoidBackward<float>", () => _engine.HardsigmoidBackward(gF, xF));
        Measure("HardsigmoidBackward<double>", () => _engine.HardsigmoidBackward(gD, xD));
        Measure("Relu6Backward<float>", () => _engine.Relu6Backward(gF, xF));
        Measure("Relu6Backward<double>", () => _engine.Relu6Backward(gD, xD));
        Measure("EluBackward<float>", () => _engine.EluBackward(gF, xF, oF, 1.0));
        Measure("EluBackward<double>", () => _engine.EluBackward(gD, xD, oD, 1.0));
    }
}
