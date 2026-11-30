using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuFlashAttentionTileTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void WeightedMeanOfLargeFiniteValuesStaysFinite(int tile)
    {
        void CheckMean<T>(T value, T masked) where T : unmanaged
        {
            var shape = new[] { 1, 1, 2, 1 };
            var q = new Tensor<T>(shape);
            var k = new Tensor<T>(shape);
            var v = new Tensor<T>(new[] { value, value }, shape);
            var bias = new Tensor<T>(new[] { default(T), default(T), masked, masked }, new[] { 2, 2 });
            var (output, lse) = FlashAttention<T>.Forward(q, k, v, blockSizeKV: tile, attentionBias: bias);
            Assert.Equal(value, output.GetFlat(0));
            Assert.Equal(default(T), output.GetFlat(1));
            Assert.Equal(masked, lse.GetFlat(1));
        }

        CheckMean(2e38f, float.NegativeInfinity);
        CheckMean(1e308, double.NegativeInfinity);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(11)]
    public void Means_at_the_finite_limits_stay_bounded_across_tiles(int tile)
    {
        void Check<TValue>(TValue max, TValue min, TValue tiny, TValue masked) where TValue : unmanaged
        {
            const int keys = 22;
            var q = new Tensor<TValue>(new[] { 1, 1, 4, 1 });
            var k = new Tensor<TValue>(new[] { 1, 1, keys, 1 });
            var v = new Tensor<TValue>(new[] { 1, 1, keys, 3 });
            var bias = new Tensor<TValue>(new[] { 4, keys });
            for (int j = 0; j < keys; j++)
            {
                v.SetFlat(j * 3, max);
                v.SetFlat(j * 3 + 1, j < 11 ? min : max);
                v.SetFlat(j * 3 + 2, j == keys - 1 ? tiny : max);
                if (j >= (typeof(TValue) == typeof(float) ? 10 : 11)) bias.SetFlat(j, masked);
                if (j != keys - 1) bias.SetFlat(keys + j, masked);
                bias.SetFlat(2 * keys + j, masked);
            }
            var (output, lse) = FlashAttention<TValue>.Forward(q, k, v, blockSizeKV: tile, attentionBias: bias);
            for (int row = 0; row < 2; row++)
            {
                Assert.Equal(max, output.GetFlat(3 * row));
                Assert.Equal(row == 0 ? min : max, output.GetFlat(3 * row + 1));
                Assert.Equal(row == 0 ? max : tiny, output.GetFlat(3 * row + 2));
            }
            for (int d = 0; d < 3; d++) Assert.Equal(default(TValue), output.GetFlat(6 + d));
            Assert.Equal(masked, lse.GetFlat(2));
            // Equal counts of opposite extrema cancel, including when the sign changes at a tile boundary.
            double cancellation = Convert.ToDouble(output.GetFlat(10)) / Convert.ToDouble(max);
            Assert.InRange(Math.Abs(cancellation), 0.0, typeof(TValue) == typeof(float) ? 1e-6 : 1e-14);
        }
        Check(float.MaxValue, -float.MaxValue, float.Epsilon, float.NegativeInfinity);
        Check(double.MaxValue, -double.MaxValue, double.Epsilon, double.NegativeInfinity);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void Infinite_values_contribute_only_when_their_weight_is_positive(int tile)
    {
        void Check<TValue>(TValue positive, TValue negative, TValue one) where TValue : unmanaged
        {
            var shape = new[] { 1, 1, 2, 1 };
            var q = new Tensor<TValue>(shape);
            var k = new Tensor<TValue>(shape);
            var v = new Tensor<TValue>(new[] { positive, positive, one, negative, negative,
                positive, one, positive, negative, positive }, new[] { 1, 1, 2, 5 });
            var bias = new Tensor<TValue>(new[] { default(TValue), default(TValue), negative, default(TValue) }, new[] { 2, 2 });
            var (output, _) = FlashAttention<TValue>.Forward(q, k, v, blockSizeKV: tile, attentionBias: bias);
            Assert.Equal(positive, output.GetFlat(0));
            Assert.Equal(positive, output.GetFlat(1));
            Assert.Equal(positive, output.GetFlat(2));
            Assert.Equal(negative, output.GetFlat(3));
            Assert.True(double.IsNaN(Convert.ToDouble(output.GetFlat(4))));
            Assert.Equal(one, output.GetFlat(6)); // The first key's positive infinity was masked.
            Assert.Equal(positive, output.GetFlat(9)); // The first key's negative infinity was masked.
        }
        Check(float.PositiveInfinity, float.NegativeInfinity, 1f);
        Check(double.PositiveInfinity, double.NegativeInfinity, 1d);
    }

    [Fact]
    public void Masked_simd_lanes_have_exactly_zero_probability()
    {
        var q = new Tensor<float>(new[] { 1f }, new[] { 1, 1 });
        var k = new Tensor<float>(new[] { 8, 1 });
        var v = new Tensor<float>(new[] { 8, 1 });
        v.SetFlat(1, 1e30f);
        var (output, lse) = FlashAttention<float>.Forward(q, k, v, blockSizeKV: 8, isCausal: true);
        Assert.Equal(0f, output.GetFlat(0));
        var gradients = FlashAttention<float>.Backward(q, q, k, v, output, lse, blockSizeKV: 8, isCausal: true);
        Assert.Equal(1f, gradients.GradValue.GetFlat(0));
        for (int j = 1; j < 8; j++)
        {
            Assert.Equal(0f, gradients.GradValue.GetFlat(j));
            Assert.Equal(0f, gradients.GradKey.GetFlat(j));
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(4)]
    public void Subnormal_contributions_are_retained_across_keys_and_tiles(int tile)
    {
        void Check<TValue>(TValue tiny, TValue max, TValue mask) where TValue : unmanaged
        {
            var q = new Tensor<TValue>(new[] { 1, 1 });
            var k = new Tensor<TValue>(new[] { 2, 1 });
            var v = new Tensor<TValue>(new[] { tiny, tiny }, new[] { 2, 1 });
            Assert.Equal(tiny, FlashAttention<TValue>.Forward(q, k, v, blockSizeKV: tile).Output.GetFlat(0));

            k = new Tensor<TValue>(new[] { 5, 1 });
            v = new Tensor<TValue>(new[] { default(TValue), tiny, tiny, tiny, max }, new[] { 5, 1 });
            var bias = new Tensor<TValue>(new[] { 1, 5 });
            bias.SetFlat(4, mask);
            Assert.Equal(tiny, FlashAttention<TValue>.Forward(q, k, v, blockSizeKV: tile, attentionBias: bias).Output.GetFlat(0));
        }
        Check(float.Epsilon, float.MaxValue, float.NegativeInfinity);
        Check(double.Epsilon, double.MaxValue, double.NegativeInfinity);
    }

    [Fact]
    public void A_subnormal_rescale_keeps_the_represented_numerator()
    {
        // The first tile's numerator is MaxValue / 2; the second tile's max rescales it by exp(-740), a subnormal.
        var q = new Tensor<double>(new[] { 1.0 }, new[] { 1, 1 });
        var k = new Tensor<double>(new[] { 0.0, 0.0, 740.0 }, new[] { 3, 1 });
        var v = new Tensor<double>(new[] { double.MaxValue, -double.MaxValue / 2, 0.0 }, new[] { 3, 1 });
        double alpha = Math.Exp(-740.0);
        double expected = double.MaxValue / 2 * alpha / (1 + 2 * alpha);
        Assert.True(expected > 1e-14);
        double actual = FlashAttention<double>.Forward(q, k, v, blockSizeKV: 2, scale: 1).Output.GetFlat(0);
        Assert.InRange(Math.Abs(actual - expected), 0, 1e-12 * expected);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(3)]
    public void An_underflowing_quotient_keeps_a_representable_weighted_value(int tile)
    {
        // The first key's weight is exp(-740), a subnormal: its contribution MaxValue * exp(-740) / 2 is a normal double.
        var q = new Tensor<double>(new[] { 1, 1 });
        var k = new Tensor<double>(new[] { 3, 1 });
        var v = new Tensor<double>(new[] { double.MaxValue, 0.0, 0.0 }, new[] { 3, 1 });
        var bias = new Tensor<double>(new[] { -740.0, 0.0, 0.0 }, new[] { 1, 3 });
        double weight = Math.Exp(-740.0);
        double expected = double.MaxValue * weight / (2 + weight);
        Assert.True(expected > 1e-14);
        double actual = FlashAttention<double>.Forward(q, k, v, blockSizeKV: tile, attentionBias: bias).Output.GetFlat(0);
        Assert.InRange(Math.Abs(actual - expected), 0, 1e-12 * expected);

        // Equal weights of MaxValue still give MaxValue, not an overflow.
        v = new Tensor<double>(new[] { double.MaxValue, double.MaxValue, double.MaxValue }, new[] { 3, 1 });
        Assert.Equal(double.MaxValue, FlashAttention<double>.Forward(q, k, v, blockSizeKV: tile).Output.GetFlat(0));
    }

    [Fact]
    public void Masked_infinity_does_not_contribute_to_any_gradient()
    {
        void Check<TValue>(TValue one, TValue two, TValue four, TValue infinity, TValue mask) where TValue : unmanaged
        {
            var q = new Tensor<TValue>(new[] { one }, new[] { 1, 1 });
            var k = new Tensor<TValue>(new[] { one, default(TValue), default(TValue) }, new[] { 3, 1 });
            var v = new Tensor<TValue>(new[] { infinity, two, four }, new[] { 3, 1 });
            var bias = new Tensor<TValue>(new[] { mask, default(TValue), default(TValue) }, new[] { 1, 3 });
            var (output, lse) = FlashAttention<TValue>.Forward(q, k, v, attentionBias: bias);
            var g = FlashAttention<TValue>.Backward(q, q, k, v, output, lse, attentionBias: bias);
            Assert.Equal(3.0, Convert.ToDouble(output.GetFlat(0)), 6);
            Assert.Equal(0.0, Convert.ToDouble(g.GradQuery.GetFlat(0)));
            Assert.Equal(0.0, Convert.ToDouble(g.GradKey.GetFlat(0)));
            Assert.Equal(0.0, Convert.ToDouble(g.GradValue.GetFlat(0)));
            Assert.Equal(-0.5, Convert.ToDouble(g.GradKey.GetFlat(1)), 6);
            Assert.Equal(0.5, Convert.ToDouble(g.GradKey.GetFlat(2)), 6);
            Assert.Equal(0.5, Convert.ToDouble(g.GradValue.GetFlat(1)), 6);
            Assert.Equal(0.5, Convert.ToDouble(g.GradValue.GetFlat(2)), 6);
        }
        Check(1f, 2f, 4f, float.PositiveInfinity, float.NegativeInfinity);
        Check(1d, 2d, 4d, double.PositiveInfinity, double.NegativeInfinity);
    }

    [Theory]
    [InlineData(7)]
    [InlineData(8)]
    public void ScaleThenBiasMatchesBackwardAtCancellation(int keys)
    {
        var q = new Tensor<float>(new[] { 1f }, new[] { 1, 1, 1, 1 });
        var shape = new[] { 1, 1, keys, 1 };
        var k = new Tensor<float>(shape);
        var v = new Tensor<float>(shape);
        var bias = new Tensor<float>(new[] { 1, keys });
        k.SetFlat(0, 4097f);
        v.SetFlat(0, 1f);
        bias.SetFlat(0, -16785408f);
        var (output, lse) = FlashAttention<float>.Forward(q, k, v, blockSizeKV: keys, scale: 4097, attentionBias: bias);
        var grads = FlashAttention<float>.Backward(q, q, k, v, output, lse, scale: 4097, attentionBias: bias);
        Assert.InRange(Math.Abs(output.GetFlat(0) - 1f / keys), 0f, 1e-6f);
        for (int i = 0; i < keys; i++)
            Assert.InRange(Math.Abs(grads.GradValue.GetFlat(i) - 1f / keys), 0f, 1e-6f);
    }

    [Theory]
    [InlineData(false, false, 2, 69)]
    [InlineData(false, true, 2, 69)]
    [InlineData(true, false, 2, 69)]
    [InlineData(true, true, 2, 69)]
    [InlineData(false, true, 1, 81)]
    [InlineData(true, true, 1, 81)]
    public void RectangularTilesMatchDenseReferenceIncludingMaskedRows(bool doublePrecision, bool causal, int heads, int nk)
    {
        if (doublePrecision) Check<double>(x => x, x => x, 2e-12, causal, heads, nk);
        else Check<float>(x => (float)x, x => x, 3e-6, causal, heads, nk);
    }

    private static void Check<T>(Func<double, T> cast, Func<T, double> read, double tolerance, bool causal, int heads, int nk) where T : unmanaged
    {
        const int batch = 2, nq = 75, dim = 5;
        const double scale = 0.37;
        var cpu = new CpuEngine();
        Tensor<T> Make(int[] shape, Func<int, double> value) => new(shape,
            new Vector<T>(Enumerable.Range(0, shape.Aggregate(1, (x, y) => x * y)).Select(i => cast(value(i))).ToArray()));
        var q = Make(new[] { batch, heads, nq, dim }, i => Math.Cos(i * 0.37));
        var k = Make(new[] { batch, heads, nk, dim }, i => Math.Sin(i * 0.32));
        var v = Make(new[] { batch, heads, nk, dim }, i => Math.Cos(i * 0.43));
        // Rank three broadcasts across batches, rank four carries a distinct bias per batch.
        var bias = Make(causal ? new[] { heads, nq, nk } : new[] { batch, heads, nq, nk }, i =>
            (i / nk) % nq == 7 || ((i / nk) % nq == 70 && i % nk < 64)
                ? double.NegativeInfinity : Math.Sin(i * 0.07) * 0.1);
        if (heads == 1)
        {
            var padded = Make(new[] { heads + 1, nq, nk }, i => i < nq * nk ? 50.0 : read(bias.GetFlat(i - nq * nk)));
            bias = padded.Slice(0, 1, heads + 1);
            Assert.True(bias.IsContiguous);
            Assert.True(bias._storageOffset > 0);
        }
        else if (causal)
            bias = (Tensor<T>)bias.CloneShared();
        else
            bias = bias.Transpose(new[] { 0, 1, 3, 2 }).Contiguous().Transpose(new[] { 0, 1, 3, 2 });

        var dO = Make(new[] { batch, heads, nq, dim }, i => (i / dim) % nq == 7 ? double.NaN : Math.Sin(0.27 * i));
        var expectedQ = new double[q.Length];
        var expectedK = new double[k.Length];
        var expectedV = new double[v.Length];
        var result = cpu.FlashAttention(q, k, v, scale, causal, out var lse, bias);
        for (int h = 0; h < batch * heads; h++)
        for (int i = 0; i < nq; i++)
        {
            var scores = new double[nk];
            for (int j = 0; j < nk; j++)
            {
                double dot = 0;
                for (int d = 0; d < dim; d++)
                    dot += read(q.GetFlat((h * nq + i) * dim + d)) * read(k.GetFlat((h * nk + j) * dim + d));
                scores[j] = causal && j > i ? double.NegativeInfinity
                    : dot * scale + read(bias.GetFlat(((causal ? h % heads : h) * nq + i) * nk + j));
            }
            double max = scores.Max();
            if (double.IsNegativeInfinity(max))
            {
                Assert.Equal(double.NegativeInfinity, read(lse.GetFlat(h * nq + i)));
                for (int d = 0; d < dim; d++) Assert.Equal(0.0, read(result.GetFlat((h * nq + i) * dim + d)));
                continue;
            }
            double sum = scores.Sum(score => Math.Exp(score - max));
            Assert.InRange(Math.Abs(read(lse.GetFlat(h * nq + i)) - (max + Math.Log(sum))), 0, tolerance);
            var probabilities = scores.Select(score => Math.Exp(score - max) / sum).ToArray();
            var dP = new double[nk];
            for (int j = 0; j < nk; j++)
            for (int d = 0; d < dim; d++)
                dP[j] += read(dO.GetFlat((h * nq + i) * dim + d)) * read(v.GetFlat((h * nk + j) * dim + d));
            double projection = 0;
            for (int j = 0; j < nk; j++) projection += probabilities[j] * dP[j];
            for (int j = 0; j < nk; j++)
            for (int d = 0; d < dim; d++)
            {
                int qi = (h * nq + i) * dim + d;
                int ki = (h * nk + j) * dim + d;
                double dScore = probabilities[j] * (dP[j] - projection) * scale;
                expectedQ[qi] += dScore * read(k.GetFlat(ki));
                expectedK[ki] += dScore * read(q.GetFlat(qi));
                expectedV[ki] += probabilities[j] * read(dO.GetFlat(qi));
            }
            for (int d = 0; d < dim; d++)
            {
                double expected = 0;
                for (int j = 0; j < nk; j++)
                    expected += Math.Exp(scores[j] - max) / sum * read(v.GetFlat((h * nk + j) * dim + d));
                Assert.InRange(Math.Abs(read(result.GetFlat((h * nq + i) * dim + d)) - expected), 0, tolerance);
            }
        }

        void CheckGrad(Tensor<T> actual, double[] expected)
        {
            for (int i = 0; i < expected.Length; i++)
                Assert.InRange(Math.Abs(read(actual.GetFlat(i)) - expected[i]), 0, tolerance);
        }
        cpu.FlashAttentionBackward(dO, q, k, v, result, lse, scale, causal, out var dQ, out var dK, out var dV, bias);
        CheckGrad(dQ, expectedQ);
        CheckGrad(dK, expectedK);
        CheckGrad(dV, expectedV);
        // The generic causal API requires the query window to lie within the key sequence.
        if (!causal || nq <= nk)
        {
            var gradients = FlashAttention<T>.Backward(dO, q, k, v, result, lse,
                scale: scale, isCausal: causal, attentionBias: bias);
            CheckGrad(gradients.GradQuery, expectedQ);
            CheckGrad(gradients.GradKey, expectedK);
            CheckGrad(gradients.GradValue, expectedV);
        }
    }

#if NET5_0_OR_GREATER
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void BackwardDoesNotCopyACompleteBias(bool strided)
    {
        const int length = 256;
        var cpu = new CpuEngine();
        var q = new Tensor<float>(new[] { 1, 1, length, 4 });
        var denseBias = new Tensor<float>(new[] { 1, 1, length, length });
        var output = cpu.FlashAttention(q, q, q, 0.5, false, out var stats, denseBias);
        long BytesFor(Tensor<float>? bias)
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            cpu.FlashAttentionBackward(q, q, q, q, output, stats, 0.5, false, out _, out _, out _, bias);
            return GC.GetAllocatedBytesForCurrentThread() - before;
        }
        var view = strided ? denseBias.Transpose(new[] { 0, 1, 3, 2 }) : (Tensor<float>)denseBias.CloneShared();
        BytesFor(null);
        BytesFor(denseBias);
        BytesFor(view);
        long baseline = BytesFor(null);
        long limit = (long)length * length * sizeof(float) / 2;
        long denseExtra = BytesFor(denseBias) - baseline;
        long viewExtra = BytesFor(view) - baseline;
        Assert.True(denseExtra < limit, $"Additional dense bias allocation: {denseExtra} bytes.");
        Assert.True(viewExtra < limit, $"Additional view bias allocation: {viewExtra} bytes.");
    }
#endif
}
