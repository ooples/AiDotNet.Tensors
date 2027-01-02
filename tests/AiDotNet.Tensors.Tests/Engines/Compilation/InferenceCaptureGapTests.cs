using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// Three inference-capture gaps that made a compiled plan refuse (and fall back to eager) or replay the first call:
/// order-statistic ops (quantile, sort) that an inference trace refused as host reads, a step computed in another
/// element type (a float forward doing exact double maths and converting back), and a forward that read its own
/// input's values on the host while tracing, which compiled and then replayed the first call's input.
/// </summary>
public class InferenceCaptureGapTests
{
    private static Tensor<float> Input(int seed, params int[] shape)
    {
        var t = new Tensor<float>(shape);
        var rng = new Random(seed);
        for (int i = 0; i < t.Length; i++) t[i] = (float)(rng.NextDouble() * 4 - 2);
        return t;
    }

    private static void AssertBitwiseEqual(Tensor<float> expected, Tensor<float> actual)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
            Assert.True(BitConverter.ToInt32(BitConverter.GetBytes(e[i]), 0) == BitConverter.ToInt32(BitConverter.GetBytes(a[i]), 0),
                $"element {i}: eager {e[i]:R}, compiled {a[i]:R}");
    }

    // Compiles forward on a's shape, then checks the plan against eager for a and for b (a replay that kept a's values
    // would fail the second comparison).
    private static void AssertCompiledMatchesEager(Func<Tensor<float>, Tensor<float>> forward, Tensor<float> a, Tensor<float> b)
    {
        var expectedA = forward(a);
        var expectedB = forward(b);
        using var cache = new CompiledModelCache<float>();
        var plan = cache.GetOrCompileInference(a, forward);
        AssertBitwiseEqual(expectedA, plan.Execute());
        plan = cache.GetOrCompileInference(b, forward);
        AssertBitwiseEqual(expectedB, plan.Execute());
    }

    public enum OrderStatistic
    {
        UpperMedian,
        LinearQuantilePerRow,
        NanQuantile,
        Msort,
        SortValues
    }

    [Theory]
    [InlineData(OrderStatistic.UpperMedian)]
    [InlineData(OrderStatistic.LinearQuantilePerRow)]
    [InlineData(OrderStatistic.NanQuantile)]
    [InlineData(OrderStatistic.Msort)]
    [InlineData(OrderStatistic.SortValues)]
    public void OrderStatistics_CaptureInInferencePlans_WithEagersResult(OrderStatistic op)
    {
        var engine = new CpuEngine();
        Func<Tensor<float>, Tensor<float>> forward = op switch
        {
            // FastDVDNet's noise estimate: the upper median of a Laplacian magnitude, divided by a constant.
            OrderStatistic.UpperMedian => x => engine.TensorDivideScalar(
                engine.TensorQuantile(engine.Reshape(engine.TensorAbs(x), new[] { x.Length }), 0.5, 0, true,
                    QuantileInterpolation.Higher),
                (float)(0.6745 * Math.Sqrt(20.0))),
            OrderStatistic.LinearQuantilePerRow => x => engine.TensorAdd(engine.TensorQuantile(x, 0.3, 1), engine.TensorQuantile(x, 0.9, 1)),
            OrderStatistic.NanQuantile => x => engine.TensorNanQuantile(engine.TensorTanh(x), 0.75, 1, keepDim: true),
            OrderStatistic.Msort => x => engine.TensorMsort(engine.TensorMultiplyScalar(x, 3f)),
            OrderStatistic.SortValues => x => engine.TensorSort(engine.TensorExp(x), 1, descending: true).Values,
            _ => throw new ArgumentOutOfRangeException(nameof(op)),
        };

        AssertCompiledMatchesEager(forward, Input(1, 4, 7), Input(2, 4, 7));
    }

    [Fact]
    public void SortIndices_AreRefreshedByEachReplay()
    {
        var engine = new CpuEngine();
        Tensor<int>? tracedIndices = null;
        Tensor<float> Forward(Tensor<float> x)
        {
            var (values, indices) = engine.TensorSort(x, 1);
            tracedIndices = indices;
            return values;
        }

        var a = Input(11, 3, 6);
        var b = Input(12, 3, 6);
        var expectedB = engine.TensorSort(b, 1);
        using var cache = new CompiledModelCache<float>();
        cache.GetOrCompileInference(a, (Func<Tensor<float>, Tensor<float>>)Forward);
        var held = tracedIndices;
        Assert.NotNull(held);
        var plan = cache.GetOrCompileInference(b, (Func<Tensor<float>, Tensor<float>>)Forward);
        AssertBitwiseEqual(expectedB.Values, plan.Execute());
        Assert.Equal(expectedB.Indices.ToArray(), held?.ToArray());
    }

    // A float forward that computes one step in double: the cast out, double arithmetic whose float result differs from
    // float arithmetic, the cast back, and float ops around it.
    private static Tensor<float> ThroughDouble(IEngine engine, Tensor<float> x)
    {
        var d = engine.TensorCast<float, double>(engine.TensorMultiplyScalar(x, 1.5f));
        var third = engine.TensorMultiplyScalar(d, 1.0 / 3.0);
        var sum = engine.TensorAdd(engine.TensorMultiply(third, d), engine.TensorAddScalar(d, 0.1));
        var back = engine.TensorCast<double, float>(engine.TensorFloor(engine.TensorMultiplyScalar(sum, 1 << 20)));
        return engine.TensorAdd(engine.TensorMultiplyScalar(back, 1f / (1 << 20)), x);
    }

    [Fact]
    public void FloatToDoubleToFloat_CapturesAsOneGraph_AndMatchesEagerBitForBit()
    {
        var engine = new CpuEngine();
        Func<Tensor<float>, Tensor<float>> forward = x => ThroughDouble(engine, x);
        AssertCompiledMatchesEager(forward, Input(3, 3, 5), Input(4, 3, 5));

        // The double step is not float maths in disguise: the same arithmetic in float rounds differently.
        var x0 = Input(3, 3, 5);
        var inFloat = engine.TensorAdd(engine.TensorMultiplyScalar(engine.TensorFloor(engine.TensorMultiplyScalar(engine.TensorAdd(
            engine.TensorMultiply(engine.TensorMultiplyScalar(engine.TensorMultiplyScalar(x0, 1.5f), 1f / 3f),
                engine.TensorMultiplyScalar(x0, 1.5f)),
            engine.TensorAddScalar(engine.TensorMultiplyScalar(x0, 1.5f), 0.1f)), 1 << 20)), 1f / (1 << 20)), x0);
        Assert.NotEqual(inFloat.ToArray(), forward(x0).ToArray());
    }

    [Fact]
    public void TwoCastsBackFromOneDoubleValue_EachReplayTheirOwnValue()
    {
        var engine = new CpuEngine();
        Func<Tensor<float>, Tensor<float>> forward = x =>
        {
            var d = engine.TensorCast<float, double>(x);
            var first = engine.TensorCast<double, float>(engine.TensorMultiplyScalar(d, 1.0 / 7.0));
            var second = engine.TensorCast<double, float>(engine.TensorExp(d));
            return engine.TensorSubtract(second, first);
        };
        AssertCompiledMatchesEager(forward, Input(5, 2, 6), Input(6, 2, 6));
    }

    [Fact]
    public void ForwardReadingItsInputOnTheHost_IsRefusedAsAHostRead()
    {
        var engine = new CpuEngine();
        var a = Input(7, 2, 3);
        // The scale is the input's first element, read on the host: a plan would replay a's value for every input.
        Tensor<float> Forward(Tensor<float> x) => engine.TensorMultiplyScalar(x, x[0, 0]);

        using (var cache = new CompiledModelCache<float>())
        {
            var refused = Assert.Throws<GraphCaptureNotSupportedException>(() => cache.GetOrCompileInference(a, () => Forward(a)));
            Assert.Equal(GraphCaptureLimitation.HostBoundary, refused.Limitation);
            Assert.Contains("input", refused.Message);
        }
        using (var cache = new CompiledModelCache<float>())
        {
            var refused = Assert.Throws<GraphCaptureNotSupportedException>(() => cache.GetOrCompileInference(a._shape, () => Forward(a)));
            Assert.Equal(GraphCaptureLimitation.HostBoundary, refused.Limitation);
        }
        using (var cache = new CompiledModelCache<float>())
        {
            var refused = Assert.Throws<GraphCaptureNotSupportedException>(() => cache.GetOrCompileInference(a, (Func<Tensor<float>, Tensor<float>>)Forward));
            Assert.Equal(GraphCaptureLimitation.HostBoundary, refused.Limitation);
        }
    }

    [Fact]
    public void ForwardReadingAWeightOnTheHost_StillCompiles()
    {
        // Only a read of a plan input is refused: a weight's values are the same on every call.
        var engine = new CpuEngine();
        var w = Input(8, 2, 3);
        Func<Tensor<float>, Tensor<float>> forward = x => engine.TensorMultiplyScalar(engine.TensorAdd(x, w), w[1, 2]);
        AssertCompiledMatchesEager(forward, Input(9, 2, 3), Input(10, 2, 3));
    }
}
