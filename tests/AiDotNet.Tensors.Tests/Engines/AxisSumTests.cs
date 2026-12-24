using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// <see cref="CpuEngine.ReduceSum{T}"/> over every set of axes of consecutive, sliced, transposed and expanded tensors,
/// against a sum of the elements read one by one in double.
/// </summary>
[Collection("EngineCurrentGlobalState")]
public class AxisSumTests
{
    private readonly CpuEngine _engine = new();

    public static TheoryData<int[]> Shapes => new()
    {
        new[] { 7 }, new[] { 5, 6 }, new[] { 1, 9 }, new[] { 4, 1, 3 }, new[] { 3, 4, 5 }, new[] { 2, 3, 4, 5 },
        new[] { 2, 1, 3, 1, 4 }, new[] { 2, 300, 3 }, new[] { 3, 2, 300 }, new[] { 2, 2100, 2 }, new[] { 2, 3, 2, 270 },
    };

    [Theory]
    [MemberData(nameof(Shapes))]
    public void EverySetOfAxes_OfEveryView_MatchesElementByElementSums(int[] shape)
    {
        foreach (var view in Views(shape, (random, _) => random.NextDouble() * 2 - 1)) CheckAllAxes(view, 1e-10);
        foreach (var view in Views(shape, (random, _) => (float)(random.NextDouble() * 2 - 1))) CheckAllAxes(view, 1e-4);
    }

    [Theory]
    [InlineData(new[] { 3, 400_000 }, new[] { 1 })]             // Few long rows.
    [InlineData(new[] { 400_000, 3 }, new[] { 0 })]             // Few columns.
    [InlineData(new[] { 900, 700 }, new[] { 0 })]               // Columns.
    [InlineData(new[] { 900, 700 }, new[] { 1 })]               // Rows.
    [InlineData(new[] { 4, 64, 60, 60 }, new[] { 0, 2, 3 })]    // One channel each.
    [InlineData(new[] { 8, 3, 150, 150 }, new[] { 0, 2, 3 })]   // Fewer channels than threads.
    [InlineData(new[] { 16, 5000, 9 }, new[] { 1 })]            // An axis in the middle.
    [InlineData(new[] { 6, 90, 5, 300 }, new[] { 0, 2 })]       // Kept and summed axes in turn.
    [InlineData(new[] { 3, 5, 4, 9000 }, new[] { 0, 2 })]       // The same with columns wider than a buffer.
    [InlineData(new[] { 90, 80, 70 }, new[] { 0, 1, 2 })]       // Everything.
    public void LargeSums_AreCorrectAndHaveTheSameBitsOnAnyNumberOfThreads(int[] shape, int[] axes)
    {
        foreach (var view in Views(shape, (random, _) => (float)(random.NextDouble() * 2 - 1))) CheckThreads(view, axes, 2e-3);
        foreach (var view in Views(shape, (random, _) => random.NextDouble() * 2 - 1)) CheckThreads(view, axes, 1e-9);
    }

    [Fact]
    public void AFloatSumOfMillionsOfSmallValues_KeepsItsPrecision()
    {
        // One running float sum of 0.1 over four million elements is off by several percent.
        var tensor = new Tensor<float>(new[] { 4, 2, 500_000 });
        tensor.AsWritableSpan().Fill(0.1f);

        var sums = _engine.ReduceSum(tensor, new[] { 0, 2 });

        Assert.Equal(200_000d, sums[0], 0.1);
        Assert.Equal(200_000d, sums[1], 0.1);
    }

    [Theory]
    [InlineData(new[] { 0, 3 }, new[] { 0 }, 3)]
    [InlineData(new[] { 2, 0, 3 }, new[] { 1 }, 6)]
    [InlineData(new[] { 2, 0 }, new[] { 1 }, 2)]
    [InlineData(new[] { 2, 0, 3 }, new[] { 2 }, 0)]
    public void AnEmptyAxis_SumsToZero(int[] shape, int[] axes, int outputs)
    {
        var sums = _engine.ReduceSum(new Tensor<float>(shape), axes);

        Assert.Equal(outputs, sums.Length);
        Assert.All(sums.ToArray(), value => Assert.Equal(0f, value));
    }

    [Fact]
    public void InfinitiesAndNotANumber_StayInTheirOwnOutput()
    {
        var tensor = new Tensor<double>(new[] { 2, 4, 40 });
        tensor.AsWritableSpan().Fill(1);
        tensor[0, 1, 3] = double.PositiveInfinity;
        tensor[1, 2, 39] = double.NaN;

        var sums = _engine.ReduceSum(tensor, new[] { 0, 2 });

        Assert.Equal(new[] { 80d, double.PositiveInfinity, double.NaN, 80d }, sums.ToArray());
    }

    [Theory]
    [InlineData(new[] { 2, 200, 300 }, new[] { 0, 2 })]
    [InlineData(new[] { 2, 200, 300 }, new[] { 0, 1 })]
    [InlineData(new[] { 120_000, 2 }, new[] { 0 })]
    [InlineData(new[] { 2, 120_000 }, new[] { 1 })]
    [InlineData(new[] { 60, 50, 80 }, new[] { 0, 1, 2 })]
    public void AFloatSumOfMixedMagnitudes_IsAtLeastAsAccurateAsARunningSum(int[] shape, int[] axes)
    {
        // Magnitudes from 1e-4 to 1e4 with either sign.
        var random = RandomHelper.CreateSeededRandom(17);
        var tensor = new Tensor<float>(shape);
        var span = tensor.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
            span[i] = (float)(Math.Pow(10, random.NextDouble() * 8 - 4) * (random.NextDouble() < 0.4 ? -1 : 1));

        var exact = Reference(tensor, axes, (sum, value) => sum + value);
        var running = Reference(tensor, axes, (sum, value) => (float)((float)sum + (float)value));
        var sums = _engine.ReduceSum(tensor, axes).ToArray();

        double error = sums.Select((value, i) => Math.Abs(value - exact[i])).Max();
        double runningError = running.Select((value, i) => Math.Abs(value - exact[i])).Max();
        Assert.True(error <= runningError, $"Error {error}; a running float sum has {runningError}.");
    }

    [Theory]
    [InlineData(false, true)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public void NegativeStrides_ReadTheAxesBackwards(bool sumRows, bool sumColumns)
    {
        // [3, 40] read from its last element: element [i, j] of the view is element [2 - i, 39 - j] of the storage.
        const int rows = 3, columns = 40;
        var stored = Enumerable.Range(0, rows * columns).Select(i => (double)(i * i)).ToArray();
        var expected = new double[(sumRows ? 1 : rows) * (sumColumns ? 1 : columns)];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < columns; j++)
                expected[(sumRows ? 0 : i) * (sumColumns ? 1 : columns) + (sumColumns ? 0 : j)] += stored[(rows - 1 - i) * columns + columns - 1 - j];

        var sums = new double[expected.Length];
        AxisSumKernel.Sum(stored, stored.Length - 1, new[] { rows, columns }, new[] { -columns, -1 }, new[] { sumRows, sumColumns }, sums);
        var floatSums = new float[expected.Length];
        AxisSumKernel.Sum(stored.Select(v => (float)v).ToArray(), stored.Length - 1, new[] { rows, columns }, new[] { -columns, -1 },
            new[] { sumRows, sumColumns }, floatSums);

        Assert.Equal(expected, sums);
        Assert.Equal(expected.Select(v => (float)v), floatSums);
    }

    [Fact]
    public void NoAxes_SumEverything()
    {
        var tensor = new Tensor<double>(new[] { 2, 3, 4 });
        tensor.AsWritableSpan().Fill(0.5);

        Assert.Equal(12, _engine.ReduceSum(tensor, Array.Empty<int>()).ToArray().Single());
        Assert.Equal(12, _engine.ReduceSum(tensor).ToArray().Single());
    }

    [Fact]
    public void TheGradientOfATransposedViewsSum_ReachesTheOriginal()
    {
        var tensor = new Tensor<double>(new[] { 3, 4, 5 });
        tensor.AsWritableSpan().Fill(2);
        var weights = new Tensor<double>(new[] { 4 }, new Vector<double>(new[] { 1d, 2d, 3d, 4d }));

        using var tape = new GradientTape<double>();
        var sums = _engine.ReduceSum(_engine.TensorPermute(tensor, new[] { 2, 1, 0 }), new[] { 0, 2 });
        var loss = _engine.ReduceSum(_engine.TensorMultiply(sums, weights), new[] { 0 });
        var gradient = tape.ComputeGradients(loss, new[] { tensor })[tensor];

        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 4; j++)
                for (int k = 0; k < 5; k++)
                    Assert.Equal(j + 1, gradient[i, j, k]);
    }

    private void CheckAllAxes<T>(Tensor<T> view, double tolerance)
    {
        for (int mask = 1; mask < 1 << view.Rank; mask++)
        {
            var axes = Enumerable.Range(0, view.Rank).Where(d => (mask & (1 << d)) != 0).ToArray();
            foreach (bool keepDims in new[] { false, true })
            {
                var sums = _engine.ReduceSum(view, axes, keepDims);
                Assert.Equal(ReducedShape(view.Shape.ToArray(), axes, keepDims), sums.Shape.ToArray());
                CheckSums(view, axes, sums, tolerance);
            }
            CheckSums(view, axes, view.Sum(axes), tolerance * 10);
        }
    }

    private void CheckThreads<T>(Tensor<T> view, int[] axes, double tolerance)
    {
        int before = CpuParallelSettings.MaxDegreeOfParallelism;
        try
        {
            CpuParallelSettings.MaxDegreeOfParallelism = 1;
            var one = _engine.ReduceSum(view, axes);
            CheckSums(view, axes, one, tolerance);
            foreach (int threads in new[] { 2, 3, 8 })
            {
                CpuParallelSettings.MaxDegreeOfParallelism = threads;
                Assert.Equal(one.ToArray(), _engine.ReduceSum(view, axes).ToArray());
            }
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = before;
        }
    }

    private static int[] ReducedShape(int[] shape, int[] axes, bool keepDims)
        => shape.Select((size, d) => (size, summed: axes.Contains(d))).Where(a => keepDims || !a.summed)
            .Select(a => a.summed ? 1 : a.size).ToArray();

    private static void CheckSums<T>(Tensor<T> view, int[] axes, Tensor<T> sums, double tolerance)
    {
        var expected = Reference(view, axes, (sum, value) => sum + value);
        var magnitude = Reference(view, axes, (sum, value) => sum + Math.Abs(value));
        var shape = view.Shape.ToArray();
        double count = axes.Aggregate(1.0, (product, axis) => product * shape[axis]);
        double rounding = typeof(T) == typeof(float) ? Math.Pow(2, -24) : Math.Pow(2, -52);
        var actual = sums.ToArray();
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            // The rounding error a running sum of this many terms can have; for double the reference has one as well.
            double bound = Math.Max(tolerance, count * rounding * magnitude[i]);
            Assert.True(Math.Abs(expected[i] - Convert.ToDouble(actual[i])) <= bound, $"[{i}] {actual[i]} instead of {expected[i]}");
        }
    }

    private static double[] Reference<T>(Tensor<T> view, int[] axes, Func<double, double, double> add)
    {
        var shape = view.Shape.ToArray();
        var sums = new double[ReducedShape(shape, axes, keepDims: false).Aggregate(1, (a, b) => a * b)];
        var index = new int[shape.Length];
        foreach (T value in view.ToArray())
        {
            int output = 0;
            for (int d = 0; d < shape.Length; d++)
                if (Array.IndexOf(axes, d) < 0) output = output * shape[d] + index[d];
            sums[output] = add(sums[output], Convert.ToDouble(value));
            for (int d = shape.Length - 1; d >= 0 && ++index[d] == shape[d]; d--) index[d] = 0;
        }

        return sums;
    }

    /// <summary>The same shape as consecutive elements, behind an offset, with gaps, transposed and expanded.</summary>
    private IEnumerable<Tensor<T>> Views<T>(int[] shape, Func<Random, int, T> next)
    {
        var random = RandomHelper.CreateSeededRandom(shape.Length * 31 + shape[0]);
        Tensor<T> Filled(int[] size)
        {
            var tensor = new Tensor<T>(size);
            var span = tensor.AsWritableSpan();
            for (int i = 0; i < span.Length; i++) span[i] = next(random, i);
            return tensor;
        }

        yield return Filled(shape);

        // The second of two copies: consecutive elements that don't start at the storage's first one.
        yield return Filled(new[] { 2 }.Concat(shape).ToArray()).Slice(1);

        // Gaps after each step of the last axis.
        int last = shape.Length - 1;
        var wider = (int[])shape.Clone();
        wider[last] += 2;
        yield return Filled(wider).Slice(last, 1, shape[last] + 1);

        // Every cyclic order of the axes in memory.
        for (int turn = 1; turn < shape.Length; turn++)
        {
            var order = Enumerable.Range(0, shape.Length).Select(d => (d + turn) % shape.Length).ToArray();
            var stored = new int[shape.Length];
            for (int d = 0; d < shape.Length; d++) stored[order[d]] = shape[d];
            yield return Filled(stored).Transpose(order);
        }

        // The first axis repeats one block.
        if (shape.Length > 1)
        {
            var one = (int[])shape.Clone();
            one[0] = 1;
            yield return Filled(one).ExpandTo(shape);
        }
    }
}
