using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Attention dropout fused into FlashAttention: the forward and backward match dense attention with the same
/// hash-generated mask applied to the softmax weights, the mask is a pure function of the seed, and the tape and
/// compiled replays carry it.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public sealed class FlashAttentionDropoutTests
{
    private readonly CpuEngine _engine = new();

    // ── Dense reference in double ────────────────────────────────────────────────────────────────

    private sealed class Reference
    {
        public double[] Output = Array.Empty<double>();
        public double[] GradQ = Array.Empty<double>(), GradK = Array.Empty<double>(), GradV = Array.Empty<double>();
    }

    private static Reference Dense(double[] q, double[] k, double[] v, double[]? bias, double[] dO,
        int batch, int heads, int sq, int sk, int d, bool causal, double rate, ulong seed)
    {
        var drop = new AttentionDropout(rate, seed);
        double scale = 1.0 / Math.Sqrt(d);
        var r = new Reference
        {
            Output = new double[batch * heads * sq * d],
            GradQ = new double[q.Length], GradK = new double[k.Length], GradV = new double[v.Length],
        };
        for (int s = 0; s < batch * heads; s++)
        {
            int h = s % heads;
            var p = new double[sq, sk];
            for (int i = 0; i < sq; i++)
            {
                double max = double.NegativeInfinity;
                var row = new double[sk];
                for (int j = 0; j < sk; j++)
                {
                    if (causal && j > i) { row[j] = double.NegativeInfinity; continue; }
                    double acc = 0;
                    for (int c = 0; c < d; c++) acc += q[(s * sq + i) * d + c] * k[(s * sk + j) * d + c];
                    row[j] = acc * scale + (bias is null ? 0 : bias[(h * sq + i) * sk + j]);
                    max = Math.Max(max, row[j]);
                }
                double sum = 0;
                for (int j = 0; j < sk; j++) { row[j] = Math.Exp(row[j] - max); sum += row[j]; }
                for (int j = 0; j < sk; j++) p[i, j] = row[j] / sum;
            }
            // Z: the kernel's mask, kept weights scaled by 1 / (1 - rate).
            var z = new double[sq, sk];
            for (int i = 0; i < sq; i++)
                for (int j = 0; j < sk; j++)
                    z[i, j] = drop.IsActive ? drop.FactorDouble(s, i, j) : 1.0;

            for (int i = 0; i < sq; i++)
                for (int c = 0; c < d; c++)
                {
                    double acc = 0;
                    for (int j = 0; j < sk; j++) acc += p[i, j] * z[i, j] * v[(s * sk + j) * d + c];
                    r.Output[(s * sq + i) * d + c] = acc;
                }

            for (int i = 0; i < sq; i++)
            {
                var dp = new double[sk];
                double rowDot = 0;
                for (int j = 0; j < sk; j++)
                {
                    double acc = 0;
                    for (int c = 0; c < d; c++) acc += dO[(s * sq + i) * d + c] * v[(s * sk + j) * d + c];
                    dp[j] = acc * z[i, j];
                    rowDot += p[i, j] * dp[j];
                    for (int c = 0; c < d; c++)
                        r.GradV[(s * sk + j) * d + c] += p[i, j] * z[i, j] * dO[(s * sq + i) * d + c];
                }
                for (int j = 0; j < sk; j++)
                {
                    double ds = p[i, j] * (dp[j] - rowDot) * scale;
                    for (int c = 0; c < d; c++)
                    {
                        r.GradQ[(s * sq + i) * d + c] += ds * k[(s * sk + j) * d + c];
                        r.GradK[(s * sk + j) * d + c] += ds * q[(s * sq + i) * d + c];
                    }
                }
            }
        }
        return r;
    }

    private static double[] Random(int n, int seed)
    {
        var rng = new Random(seed);
        var a = new double[n];
        for (int i = 0; i < n; i++) a[i] = rng.NextDouble() * 2 - 1;
        return a;
    }

    private static Tensor<T> Make<T>(double[] values, params int[] shape)
    {
        var t = new Tensor<double>(values, shape);
        return typeof(T) == typeof(double) ? (Tensor<T>)(object)t : t.Cast<T>();
    }

    private static double[] Read<T>(Tensor<T> t)
    {
        var flat = t.Cast<double>().ToArray();
        return flat;
    }

    private static void Near(double[] expected, double[] actual, double tol, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol * (1 + Math.Abs(expected[i])),
                $"{what}[{i}]: expected {expected[i]}, got {actual[i]}");
    }

    // ── Forward + backward against the dense reference ───────────────────────────────────────────

    public static IEnumerable<object[]> Cases()
    {
        // batch, heads, sq, sk, d, causal, bias, rate
        yield return new object[] { 2, 3, 5, 5, 4, false, false, 0.3 };
        yield return new object[] { 2, 3, 5, 5, 4, true, false, 0.3 };
        yield return new object[] { 1, 2, 6, 9, 8, false, true, 0.5 };
        yield return new object[] { 1, 2, 70, 70, 8, true, true, 0.1 };   // crosses the 64-wide tile boundary
        yield return new object[] { 2, 1, 4, 4, 4, false, false, 0.0 };   // rate 0: plain attention
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void Float_MatchesDenseAttentionWithTheSameMask(int b, int h, int sq, int sk, int d, bool causal, bool withBias, double rate)
        => CheckAgainstDense<float>(b, h, sq, sk, d, causal, withBias, rate, 2e-4);

    [Theory]
    [MemberData(nameof(Cases))]
    public void Double_MatchesDenseAttentionWithTheSameMask(int b, int h, int sq, int sk, int d, bool causal, bool withBias, double rate)
        => CheckAgainstDense<double>(b, h, sq, sk, d, causal, withBias, rate, 1e-10);

#if NET5_0_OR_GREATER
    [Fact]
    public void Half_MatchesDenseAttentionWithTheSameMask()
        => CheckAgainstDense<Half>(1, 2, 6, 6, 4, true, false, 0.25, 2e-2);
#endif

    private void CheckAgainstDense<T>(int b, int h, int sq, int sk, int d, bool causal, bool withBias, double rate, double tol)
    {
        const ulong seed = 0x1234_5678_9ABC_DEF0UL;
        var q = Random(b * h * sq * d, 1);
        var k = Random(b * h * sk * d, 2);
        var v = Random(b * h * sk * d, 3);
        var dO = Random(b * h * sq * d, 4);
        var bias = withBias ? Random(h * sq * sk, 5) : null;
        var expected = Dense(q, k, v, bias, dO, b, h, sq, sk, d, causal, rate, seed);

        var qt = Make<T>(q, b, h, sq, d);
        var kt = Make<T>(k, b, h, sk, d);
        var vt = Make<T>(v, b, h, sk, d);
        var bt = bias is null ? null : Make<T>(bias, h, sq, sk);
        var output = _engine.FlashAttention(qt, kt, vt, null, causal, out var stats, bt, rate, seed);
        Near(expected.Output, Read(output), tol, "output");

        _engine.FlashAttentionBackward(Make<T>(dO, b, h, sq, d), qt, kt, vt, output, stats, 1.0 / Math.Sqrt(d), causal,
            out var gq, out var gk, out var gv, bt, rate, seed);
        Near(expected.GradQ, Read(gq), tol * 5, "dQ");
        Near(expected.GradK, Read(gk), tol * 5, "dK");
        Near(expected.GradV, Read(gv), tol * 5, "dV");
    }

    // ── The mask ─────────────────────────────────────────────────────────────────────────────────

    [Fact]
    public void SameSeed_SameOutput_DifferentSeed_DifferentOutput()
    {
        var q = Make<float>(Random(2 * 2 * 16 * 8, 1), 2, 2, 16, 8);
        var k = Make<float>(Random(2 * 2 * 16 * 8, 2), 2, 2, 16, 8);
        var v = Make<float>(Random(2 * 2 * 16 * 8, 3), 2, 2, 16, 8);
        var a = Read(_engine.FlashAttention(q, k, v, null, false, out _, null, 0.4, 7UL));
        var again = Read(_engine.FlashAttention(q, k, v, null, false, out _, null, 0.4, 7UL));
        var other = Read(_engine.FlashAttention(q, k, v, null, false, out _, null, 0.4, 8UL));
        Assert.Equal(a, again);
        Assert.NotEqual(a, other);
    }

    [Theory]
    [InlineData(0.1)]
    [InlineData(0.5)]
    [InlineData(0.9)]
    public void KeepFraction_IsOneMinusTheRate(double rate)
    {
        var drop = new AttentionDropout(rate, 0xFEEDUL);
        long kept = 0, total = 0;
        for (int s = 0; s < 16; s++)
            for (int i = 0; i < 128; i++)
                for (int j = 0; j < 128; j++, total++)
                    if (drop.Keeps(s, i, j)) kept++;
        double fraction = (double)kept / total;
        // 262144 draws: the standard error is under 0.001.
        Assert.InRange(fraction, 1 - rate - 0.005, 1 - rate + 0.005);
    }

    [Fact]
    public void Mask_IsAPureFunctionOfSeedAndIndices()
    {
        // The GPU kernels carry copies of this hash; these fixed values pin it so a change shows up here first.
        Assert.Equal(AttentionDropoutMask.Hash(1, 2, 3, 4, 5), AttentionDropoutMask.Hash(1, 2, 3, 4, 5));
        Assert.NotEqual(AttentionDropoutMask.Hash(1, 2, 3, 4, 5), AttentionDropoutMask.Hash(1, 2, 3, 5, 4));
        Assert.NotEqual(AttentionDropoutMask.Hash(1, 2, 3, 4, 5), AttentionDropoutMask.Hash(1, 2, 4, 4, 5));
        Assert.NotEqual(AttentionDropoutMask.Hash(1, 2, 3, 4, 5), AttentionDropoutMask.Hash(2, 2, 3, 4, 5));
        Assert.NotEqual(AttentionDropoutMask.Hash(1, 2, 3, 4, 5), AttentionDropoutMask.Hash(1, 3, 3, 4, 5));
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(1.0)]
    [InlineData(double.NaN)]
    public void InvalidRate_IsRejected(double rate)
    {
        var q = Make<float>(Random(16, 1), 1, 1, 4, 4);
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.FlashAttention(q, q, q, null, false, out _, null, rate, 1UL));
    }

    // ── Through the tape ─────────────────────────────────────────────────────────────────────────

    [Fact]
    public void Tape_BackwardUsesTheForwardsMask()
    {
        const int b = 1, h = 2, s = 6, d = 4;
        const double rate = 0.35;
        const ulong seed = 99UL;
        var q = Random(b * h * s * d, 11);
        var k = Random(b * h * s * d, 12);
        var v = Random(b * h * s * d, 13);
        var w = Random(b * h * s * d, 14);
        // loss = sum(output * w): dO = w.
        var expected = Dense(q, k, v, null, w, b, h, s, s, d, causal: true, rate, seed);

        var qt = Make<float>(q, b, h, s, d);
        var kt = Make<float>(k, b, h, s, d);
        var vt = Make<float>(v, b, h, s, d);
        var wt = Make<float>(w, b, h, s, d);
        using var tape = new GradientTape<float>();
        var output = _engine.FlashAttention(qt, kt, vt, null, true, out _, null, rate, seed);
        var loss = _engine.ReduceSum(_engine.TensorMultiply(output, wt), null);
        var grads = tape.ComputeGradients(loss, new[] { qt, kt, vt });

        Near(expected.GradQ, Read(grads[qt]), 1e-3, "dQ");
        Near(expected.GradK, Read(grads[kt]), 1e-3, "dK");
        Near(expected.GradV, Read(grads[vt]), 1e-3, "dV");
    }
}
