using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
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
        Assert.Equal(0xC98DC16Bu, AttentionDropoutMask.Hash(1, 2, 3, 4, 5));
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

    // ── Review regressions (#1945) ───────────────────────────────────────────────────────────────

    [Theory]
    [InlineData(0.99999999999)]        // threshold saturates: one hash in 2^32 kept
    [InlineData(0.9999999997)]         // within a few hashes of saturation
    [InlineData(0.3)]
    [InlineData(0.5)]
    public void KeepScale_IsTheReciprocalOfTheMasksKeepProbability(double rate)
    {
        var drop = new AttentionDropout(rate, 1UL);
        double keepProbability = (4294967296.0 - drop.Threshold) / 4294967296.0;
        // The expected multiplier E[factor] = P(keep) · scale must be 1 for every rate, not ~23 near rate 1.
        Assert.Equal(1.0, keepProbability * drop.KeepScale, 12);
        // Away from the resolution limit it is still 1 / (1 - rate) to within 2^-32.
        if (rate < 0.9) Assert.True(Math.Abs(drop.KeepScale * (1 - rate) - 1) < 1e-8, $"scale {drop.KeepScale}");
    }

    [Fact]
    public void KeepScale_NearOne_StaysBoundedByTheMaskResolution()
    {
        var drop = new AttentionDropout(0.99999999999, 1UL);
        Assert.Equal(uint.MaxValue, drop.Threshold);
        Assert.Equal(4294967296.0, drop.KeepScale);
    }

    [Fact]
    public void Forward_AppliesTheKeepScaleBeforeRoundingToFloat()
    {
        // Q = K = 0: uniform weights 1/4. Only key 0 survives at seed 4, rate 0.75, so the output is
        // V[0] / 4 · 4 = float.Epsilon; rounding V[0] / 4 to float first would give 0.
        const double rate = 0.75;
        ulong seed = 0;
        var drop = new AttentionDropout(rate, 0);
        for (; seed < 4096; seed++)
        {
            drop = new AttentionDropout(rate, seed);
            if (drop.Keeps(0, 0, 0) && !drop.Keeps(0, 0, 1) && !drop.Keeps(0, 0, 2) && !drop.Keeps(0, 0, 3)) break;
        }
        Assert.True(seed < 4096, "no seed keeps only key 0");
        var q = new Tensor<float>(new float[4], new[] { 1, 1, 1, 4 });
        var k = new Tensor<float>(new float[16], new[] { 1, 1, 4, 4 });
        var vData = new float[16];
        vData[0] = float.Epsilon;
        var v = new Tensor<float>(vData, new[] { 1, 1, 4, 4 });
        var output = _engine.FlashAttention(q, k, v, 1.0, false, out _, null, rate, seed).ToArray();
        Assert.Equal(float.Epsilon, output[0]);
    }

    [Fact]
    public void Backward_DroppedKeyWithOverflowingValue_HasNoNaN()
    {
        // One key, dropped: forward is 0. dO·V overflows (2 · MaxValue), and Inf · 0 would be NaN in dQ and dK.
        const double rate = 0.5;
        ulong seed = 0;
        for (; seed < 4096 && new AttentionDropout(rate, seed).Keeps(0, 0, 0); seed++) { }
        Assert.True(seed < 4096, "no seed drops the only key");

        void Check<T>(T max, T two)
        {
            var q = new Tensor<T>(new T[1], new[] { 1, 1, 1, 1 });
            var k = new Tensor<T>(new T[1], new[] { 1, 1, 1, 1 });
            var v = new Tensor<T>(new[] { max }, new[] { 1, 1, 1, 1 });
            var dO = new Tensor<T>(new[] { two }, new[] { 1, 1, 1, 1 });
            var output = _engine.FlashAttention(q, k, v, 1.0, false, out var stats, null, rate, seed);
            _engine.FlashAttentionBackward(dO, q, k, v, output, stats, 1.0, false,
                out var gq, out var gk, out var gv, null, rate, seed);
            foreach (var g in new[] { gq, gk, gv })
                foreach (var x in g.Cast<double>().ToArray())
                    Assert.False(double.IsNaN(x), $"{typeof(T).Name}: NaN gradient");
        }
        Check(float.MaxValue, 2f);
        Check(double.MaxValue, 2.0);
    }

    [Fact]
    public void Forward_Double_AppliesTheKeepScaleBeforeTheWideMeanRounds()
    {
        // Q = K = 0: uniform weights 1/4. Only key 0 survives at rate 0.75, so the output is V[0] / 4 · 4 = double.Epsilon;
        // letting the mean round double.Epsilon / 4 to zero before the keep scale would give 0.
        const double rate = 0.75;
        ulong seed = 0;
        for (; seed < 4096; seed++)
        {
            var drop = new AttentionDropout(rate, seed);
            if (drop.Keeps(0, 0, 0) && !drop.Keeps(0, 0, 1) && !drop.Keeps(0, 0, 2) && !drop.Keeps(0, 0, 3)) break;
        }
        Assert.True(seed < 4096, "no seed keeps only key 0");
        var q = new Tensor<double>(new double[1], new[] { 1, 1, 1, 1 });
        var k = new Tensor<double>(new double[4], new[] { 1, 1, 4, 1 });
        var v = new Tensor<double>(new[] { double.Epsilon, 0, 0, 0 }, new[] { 1, 1, 4, 1 });
        var output = _engine.FlashAttention(q, k, v, 1.0, false, out _, null, rate, seed).ToArray();
        Assert.Equal(double.Epsilon, output[0]);
    }

    [Fact]
    public void Backward_KeptKeyWhoseScaledValueOverflows_HasFiniteGradients()
    {
        // Q = K = 0, two keys, V = [MaxValue, 0], dO = 1, rate 0.5 with only key 0 kept: the forward is the finite
        // MaxValue. The kept key's k·dO·V = 2·MaxValue overflows on its own, but p·k·dO·V - p·dI = MaxValue / 2 does not,
        // and with Q = K = 0 the query and key gradients are exactly zero.
        const double rate = 0.5;
        ulong seed = 0;
        for (; seed < 4096; seed++)
        {
            var drop = new AttentionDropout(rate, seed);
            if (drop.Keeps(0, 0, 0) && !drop.Keeps(0, 0, 1)) break;
        }
        Assert.True(seed < 4096, "no seed keeps only key 0");

        void Check<T>(T max, T one)
        {
            var q = new Tensor<T>(new T[1], new[] { 1, 1, 1, 1 });
            var k = new Tensor<T>(new T[2], new[] { 1, 1, 2, 1 });
            var v = new Tensor<T>(new[] { max, default(T)! }, new[] { 1, 1, 2, 1 });
            var dO = new Tensor<T>(new[] { one }, new[] { 1, 1, 1, 1 });
            var output = _engine.FlashAttention(q, k, v, 1.0, false, out var stats, null, rate, seed);
            Assert.Equal(Convert.ToDouble(max), output.Cast<double>().ToArray()[0]);
            _engine.FlashAttentionBackward(dO, q, k, v, output, stats, 1.0, false,
                out var gq, out var gk, out _, null, rate, seed);
            Assert.All(gq.Cast<double>().ToArray(), x => Assert.Equal(0.0, x));
            Assert.All(gk.Cast<double>().ToArray(), x => Assert.Equal(0.0, x));
        }
        Check(float.MaxValue, 1f);
        Check(double.MaxValue, 1.0);
    }

    [Fact]
    public void Backward_KeptKeysWhoseWeightedValuesOverflowBeforeTheScale_HaveZeroQueryAndKeyGradients()
    {
        // Q = [0], K = [0, 0], V = [MaxValue, -MaxValue], dO = [1], scale 0.25, rate 0.75, seed 32: both keys survive, so
        // p = 0.5, p·k = 2 and the forward is 0 (dI = 0). Each p·k·dP = ±2·MaxValue overflows before the scale brings
        // dS = ±MaxValue / 2 back into range; an infinite dS would make dQ = dS·K and dK = dS·Q NaN (Inf · 0).
        const double rate = 0.75;
        const ulong seed = 32;
        var drop = new AttentionDropout(rate, seed);
        Assert.True(drop.Keeps(0, 0, 0) && drop.Keeps(0, 0, 1), "seed 32 must keep both keys");

        void Check<T>(T max, T negMax, T one)
        {
            var q = new Tensor<T>(new T[1], new[] { 1, 1, 1, 1 });
            var k = new Tensor<T>(new T[2], new[] { 1, 1, 2, 1 });
            var v = new Tensor<T>(new[] { max, negMax }, new[] { 1, 1, 2, 1 });
            var dO = new Tensor<T>(new[] { one }, new[] { 1, 1, 1, 1 });
            var output = _engine.FlashAttention(q, k, v, 0.25, false, out var stats, null, rate, seed);
            Assert.Equal(0.0, output.Cast<double>().ToArray()[0]);
            _engine.FlashAttentionBackward(dO, q, k, v, output, stats, 0.25, false,
                out var gq, out var gk, out var gv, null, rate, seed);
            Assert.All(gq.Cast<double>().ToArray(), x => Assert.Equal(0.0, x));
            Assert.All(gk.Cast<double>().ToArray(), x => Assert.Equal(0.0, x));
            Assert.All(gv.Cast<double>().ToArray(), x => Assert.Equal(2.0, x));
        }
        Check(float.MaxValue, -float.MaxValue, 1f);
        Check(double.MaxValue, -double.MaxValue, 1.0);
    }

    [Fact]
    public void Backward_SingleKeptKeyWhoseOutputDotOverflows_HasZeroQueryAndKeyGradients()
    {
        // Q = K = 0, one key V = 1e38 (5e307 in double), dO = 2, rate 0.5, seed 2 (the key survives): the output is
        // 2·V, so D = dO·O = 4·V overflows, as does p·k·dP. The exact dS is 0, so dQ and dK must be 0, not NaN.
        const double rate = 0.5;
        const ulong seed = 2;
        Assert.True(new AttentionDropout(rate, seed).Keeps(0, 0, 0), "seed 2 must keep the only key");

        void Check<T>(T big, T two)
        {
            var q = new Tensor<T>(new T[1], new[] { 1, 1, 1, 1 });
            var k = new Tensor<T>(new T[1], new[] { 1, 1, 1, 1 });
            var v = new Tensor<T>(new[] { big }, new[] { 1, 1, 1, 1 });
            var dO = new Tensor<T>(new[] { two }, new[] { 1, 1, 1, 1 });
            var output = _engine.FlashAttention(q, k, v, 1.0, false, out var stats, null, rate, seed);
            Assert.Equal(2 * Convert.ToDouble(big), output.Cast<double>().ToArray()[0], 1e-6 * Convert.ToDouble(big));
            _engine.FlashAttentionBackward(dO, q, k, v, output, stats, 1.0, false,
                out var gq, out var gk, out var gv, null, rate, seed);
            Assert.Equal(0.0, gq.Cast<double>().ToArray()[0]);
            Assert.Equal(0.0, gk.Cast<double>().ToArray()[0]);
            Assert.Equal(4.0, gv.Cast<double>().ToArray()[0]);
        }
        Check(1e38f, 2f);
        Check(5e307, 2.0);
    }

    [Fact]
    public void Backward_SingleKeptKeyWithLargeKeyInTheWideFallback_HasZeroQueryGradient()
    {
        // [1,1,1,1]: Q = 0, K = 1e10, V = 1e38, dO = 10, scale 1, rate 0.3, seed 4: the only key survives, so the output
        // (finite) does not depend on Q or K and dQ must be 0. dO·V overflows float, so the wide fallback runs; a D taken
        // from the float-rounded output left a residue (about -2.4e31) that K = 1e10 multiplied to -Inf.
        const double rate = 0.3;
        const ulong seed = 4;
        Assert.True(new AttentionDropout(rate, seed).Keeps(0, 0, 0), "seed 4 must keep the only key");
        var q = new Tensor<float>(new[] { 0f }, new[] { 1, 1, 1, 1 });
        var k = new Tensor<float>(new[] { 1e10f }, new[] { 1, 1, 1, 1 });
        var v = new Tensor<float>(new[] { 1e38f }, new[] { 1, 1, 1, 1 });
        var dO = new Tensor<float>(new[] { 10f }, new[] { 1, 1, 1, 1 });
        var output = _engine.FlashAttention(q, k, v, 1.0, false, out var stats, null, rate, seed);
        Assert.False(float.IsInfinity(output.ToArray()[0]));
        _engine.FlashAttentionBackward(dO, q, k, v, output, stats, 1.0, false,
            out var gq, out var gk, out _, null, rate, seed);
        Assert.Equal(0f, gq.ToArray()[0]);
        Assert.Equal(0f, gk.ToArray()[0]);
    }

    [Fact]
    public void Backward_Double_FallbackScalesByTheOperandMagnitudes()
    {
        // [1,1,1,1] double: Q = K = 0, V = 1e100, dO = 1e300, scale 1, rate 0.5, seed 2 (the key survives). The forward is
        // 2e100; dO·V = 1e400 overflows, and a fixed 2^-64 shift still leaves 5.4e280·1e100. dQ and dK must be 0 and dV
        // the finite 2e300.
        const double rate = 0.5;
        const ulong seed = 2;
        Assert.True(new AttentionDropout(rate, seed).Keeps(0, 0, 0), "seed 2 must keep the only key");
        var q = new Tensor<double>(new[] { 0.0 }, new[] { 1, 1, 1, 1 });
        var k = new Tensor<double>(new[] { 0.0 }, new[] { 1, 1, 1, 1 });
        var v = new Tensor<double>(new[] { 1e100 }, new[] { 1, 1, 1, 1 });
        var dO = new Tensor<double>(new[] { 1e300 }, new[] { 1, 1, 1, 1 });
        var output = _engine.FlashAttention(q, k, v, 1.0, false, out var stats, null, rate, seed);
        Assert.Equal(2e100, output.ToArray()[0], 1e86);
        _engine.FlashAttentionBackward(dO, q, k, v, output, stats, 1.0, false,
            out var gq, out var gk, out var gv, null, rate, seed);
        Assert.Equal(0.0, gq.ToArray()[0]);
        Assert.Equal(0.0, gk.ToArray()[0]);
        Assert.Equal(2e300, gv.ToArray()[0], 1e286);
    }

    [Fact]
    public void Backward_WideFallbacks_PropagateANaNInput()
    {
        // A NaN in the inputs must reach the gradients through the range fallbacks as it does through the fast path,
        // not be dropped by a fallback's zero test. Double: dO = [1e300, NaN] makes dO·V overflow (fallback) and the
        // row's largest-magnitude scan meet NaN. Float: K = [0, NaN] with dO·V overflowing makes the fallback's
        // probabilities NaN for the second key.
        const double rate = 0.5;
        const ulong seed = 2;
        Assert.True(new AttentionDropout(rate, seed).Keeps(0, 0, 0), "seed 2 must keep key 0");
        var qd = new Tensor<double>(new[] { 0.0, 0.0 }, new[] { 1, 1, 1, 2 });
        var kd = new Tensor<double>(new[] { 1.0, 0.0 }, new[] { 1, 1, 1, 2 });
        var vd = new Tensor<double>(new[] { 1e100, 1.0 }, new[] { 1, 1, 1, 2 });
        var dOd = new Tensor<double>(new[] { 1e300, double.NaN }, new[] { 1, 1, 1, 2 });
        var od = _engine.FlashAttention(qd, kd, vd, 1.0, false, out var sd, null, rate, seed);
        _engine.FlashAttentionBackward(dOd, qd, kd, vd, od, sd, 1.0, false, out var gqd, out _, out _, null, rate, seed);
        Assert.True(double.IsNaN(gqd.ToArray()[0]), $"double dQ = {gqd.ToArray()[0]}, expected NaN");

        ulong both = 0;
        for (; both < 4096; both++)
        {
            var drop = new AttentionDropout(rate, both);
            if (drop.Keeps(0, 0, 0) && drop.Keeps(0, 0, 1)) break;
        }
        Assert.True(both < 4096, "no seed keeps both keys");
        var qf = new Tensor<float>(new[] { 1f }, new[] { 1, 1, 1, 1 });
        var kf = new Tensor<float>(new[] { 0f, float.NaN }, new[] { 1, 1, 2, 1 });
        var vf = new Tensor<float>(new[] { 1e38f, 0f }, new[] { 1, 1, 2, 1 });
        var dOf = new Tensor<float>(new[] { 10f }, new[] { 1, 1, 1, 1 });
        var of = _engine.FlashAttention(qf, kf, vf, 1.0, false, out var sf, null, rate, both);
        _engine.FlashAttentionBackward(dOf, qf, kf, vf, of, sf, 1.0, false, out var gqf, out _, out _, null, rate, both);
        Assert.True(float.IsNaN(gqf.ToArray()[0]), $"float dQ = {gqf.ToArray()[0]}, expected NaN");
    }

    [Fact]
    public void Forward_Double_KeepScaleMeetsAnUnderflowingWeightedProduct()
    {
        // Q = [1], K = [-744, 0], V = [0.25, 0], scale 1, rate 0.5, seed 4: only key 0 survives. V is normal, so the
        // narrow accumulator runs; exp(-744)·0.25 alone rounds to 0, while the dropout output exp(-744)·0.25·2 / (1 + tiny)
        // rounds to double.Epsilon. Without dropout the same product correctly rounds to 0.
        const double rate = 0.5;
        const ulong seed = 4;
        var drop = new AttentionDropout(rate, seed);
        Assert.True(drop.Keeps(0, 0, 0) && !drop.Keeps(0, 0, 1), "seed 4 must keep key 0 only");
        var q = new Tensor<double>(new[] { 1.0 }, new[] { 1, 1, 1, 1 });
        var k = new Tensor<double>(new[] { -744.0, 0.0 }, new[] { 1, 1, 2, 1 });
        var v = new Tensor<double>(new[] { 0.25, 0.0 }, new[] { 1, 1, 2, 1 });
        Assert.Equal(double.Epsilon, _engine.FlashAttention(q, k, v, 1.0, false, out _, null, rate, seed).ToArray()[0]);
        Assert.Equal(0.0, _engine.FlashAttention(q, k, v, 1.0, false, out _, null, 0.0, seed).ToArray()[0]);
    }

    [Fact]
    public void Backward_SingleSurvivingKeyWithLargeKey_HasZeroQueryAndKeyGradients()
    {
        // One key, kept: the output is k·V whatever Q and K are, so dQ and dK are exactly 0. With K = 1e20 any rounding
        // mismatch between p·k·dP and p·dI (dI comes from the rounded output) is multiplied up into a huge gradient.
        const double rate = 0.3;
        ulong seed = 0;
        for (; seed < 4096 && !new AttentionDropout(rate, seed).Keeps(0, 0, 0); seed++) { }
        Assert.True(seed < 4096, "no seed keeps the only key");

        void Check<T>(T zero, T big, T one)
        {
            var q = new Tensor<T>(new[] { zero }, new[] { 1, 1, 1, 1 });
            var k = new Tensor<T>(new[] { big }, new[] { 1, 1, 1, 1 });
            var v = new Tensor<T>(new[] { one }, new[] { 1, 1, 1, 1 });
            var dO = new Tensor<T>(new[] { one }, new[] { 1, 1, 1, 1 });
            var output = _engine.FlashAttention(q, k, v, 1.0, false, out var stats, null, rate, seed);
            _engine.FlashAttentionBackward(dO, q, k, v, output, stats, 1.0, false,
                out var gq, out var gk, out _, null, rate, seed);
            Assert.Equal(0.0, gq.Cast<double>().ToArray()[0]);
            Assert.Equal(0.0, gk.Cast<double>().ToArray()[0]);
        }
        Check(0f, 1e20f, 1f);
        Check(0.0, 1e20, 1.0);
    }

#if NET5_0_OR_GREATER
    [Fact]
    public void HalfBackward_UsesDoublePrecisionStatistics()
    {
        // Q = [100], K = [100, 100]: scores 10000 and 10000, log-sum-exp 10000 + log 2, which Half rounds to 10000.
        // Rebuilt from that rounded statistic each weight is 1 instead of 0.5 and dV doubles.
        const double rate = 0.5;
        const ulong seed = 0;
        var drop = new AttentionDropout(rate, seed);
        var q = new Tensor<Half>(new[] { (Half)100 }, new[] { 1, 1, 1, 1 });
        var k = new Tensor<Half>(new[] { (Half)100, (Half)100 }, new[] { 1, 1, 2, 1 });
        var v = new Tensor<Half>(new[] { (Half)1, (Half)1 }, new[] { 1, 1, 2, 1 });
        var dO = new Tensor<Half>(new[] { (Half)1 }, new[] { 1, 1, 1, 1 });
        var output = _engine.FlashAttention(q, k, v, 1.0, false, out var stats, null, rate, seed);
        _engine.FlashAttentionBackward(dO, q, k, v, output, stats, 1.0, false,
            out _, out _, out var gv, null, rate, seed);
        var got = gv.Cast<double>().ToArray();
        for (int j = 0; j < 2; j++)
            Assert.Equal(0.5 * drop.FactorDouble(0, 0, j), got[j], 3);
    }
#endif

    [Fact]
    public void Compiled_EachStepDrawsTheNextSeedsMask_AndIsNeverGraphCaptured()
    {
        const int b = 1, h = 2, s = 3, d = 4;
        const double rate = 0.25;
        const ulong seed = 7UL;
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = _engine;
        try
        {
            var q = Make<double>(Random(b * h * s * d, 21), b, h, s, d);
            var k = Make<double>(Random(b * h * s * d, 22), b, h, s, d);
            var v = Make<double>(Random(b * h * s * d, 23), b, h, s, d);
            var parameters = new[] { q, k, v };

            Dictionary<Tensor<double>, double[]> Eager(ulong at)
            {
                using var tape = new GradientTape<double>();
                var o = _engine.FlashAttention(q, k, v, null, false, out _, null, rate, at);
                var g = tape.ComputeGradients(_engine.ReduceSum(o, null), parameters);
                var r = new Dictionary<Tensor<double>, double[]>();
                foreach (var p in parameters) r[p] = g[p].ToArray();
                return r;
            }

            // The test only discriminates if consecutive seeds' masks give different gradients.
            var atSeed = Eager(seed);
            var atNext = Eager(CpuEngine.NextAttentionDropoutSeed(seed));
            Assert.Contains(parameters, p => !System.Linq.Enumerable.SequenceEqual(atSeed[p], atNext[p]));

            ICompiledTrainingPlan<double> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                var traced = _engine.FlashAttention(q, k, v, null, false, out _, null, rate, seed);
                var node = Assert.IsType<LazyNode<double>>(traced.LazySource);
                Assert.True(node.ReplaysHostState, "the seed-advancing replay must keep the plan out of CUDA graph capture");
                _engine.ReduceSum(traced, null);
                plan = scope.CompileTraining(parameters);
            }
            using (plan)
            {
                // Each Step() draws the next seed of the SplitMix64 sequence from the traced seed (compilation may
                // itself consume one replay), and its gradient is the tape's at exactly that seed's mask.
                double MaxDiff(Dictionary<Tensor<double>, double[]> want)
                {
                    double worst = 0;
                    for (int i = 0; i < parameters.Length; i++)
                    {
                        var got = plan.Gradients[i].ToArray();
                        for (int j = 0; j < got.Length; j++)
                            worst = Math.Max(worst, Math.Abs(got[j] - want[parameters[i]][j]));
                    }
                    return worst;
                }

                plan.Step();
                ulong stepSeed = seed;
                int draws = 0;
                while (draws < 4)
                {
                    stepSeed = CpuEngine.NextAttentionDropoutSeed(stepSeed);
                    draws++;
                    if (MaxDiff(Eager(stepSeed)) <= 1e-12) break;
                }
                Assert.True(MaxDiff(Eager(stepSeed)) <= 1e-12,
                    "the first step's gradient matches no mask among the next four seeds of the traced seed");

                for (int step = 1; step < 3; step++)
                {
                    plan.Step();
                    stepSeed = CpuEngine.NextAttentionDropoutSeed(stepSeed);
                    var want = Eager(stepSeed);
                    for (int i = 0; i < parameters.Length; i++)
                        Near(want[parameters[i]], plan.Gradients[i].ToArray(), 1e-12, $"step {step} grad {i}");
                }
            }
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }
    }
}
