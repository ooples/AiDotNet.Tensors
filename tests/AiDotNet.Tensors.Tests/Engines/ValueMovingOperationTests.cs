using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// The operations that only move values, and their gradients, against a reference written position by position. An
/// operation is described by the input position each output position reads (-1 for a constant); that fixes the gradient too.
/// </summary>
public class ValueMovingOperationTests
{
    private static readonly CpuEngine Engine = new();

    // One small shape, and one large enough that the work is split over threads.
    public static IEnumerable<object[]> Shapes() => new[]
    {
        new object[] { new[] { 2, 3, 4, 5 } },
        new object[] { new[] { 3, 1, 2, 7 } },
        new object[] { new[] { 4, 16, 33, 41 } },
    };

    private static int[] Position(int flat, int[] shape)
    {
        var position = new int[shape.Length];
        for (int k = shape.Length - 1; k >= 0; k--)
        {
            position[k] = flat % shape[k];
            flat /= shape[k];
        }

        return position;
    }

    private static int Flat(int[] position, int[] shape)
    {
        int flat = 0;
        for (int k = 0; k < shape.Length; k++) flat = flat * shape[k] + position[k];
        return flat;
    }

    private static int Size(int[] shape) => shape.Aggregate(1, (a, b) => a * b);

    private static Tensor<T> Values<T>(int[] shape, Func<double, T> of, int seed = 1)
    {
        var random = new Random(seed);
        return new Tensor<T>(Enumerable.Range(0, Size(shape)).Select(_ => of(random.Next(1, 100000) / 64.0)).ToArray(), shape);
    }

    private static void Check(
        int[] shape, int[] outShape, Func<int[], int[]?> reads, Func<CpuEngine, object, object> run, double constant = 0)
    {
        var map = Enumerable.Range(0, Size(outShape))
            .Select(flat => reads(Position(flat, outShape)) is { } from ? Flat(from, shape) : -1).ToArray();
        CheckType(shape, outShape, map, run, v => (float)v, v => v, constant);
        CheckType(shape, outShape, map, run, v => v, v => v, constant);
        CheckType(shape, outShape, map, run, v => (int)v, v => v, constant, gradient: false);
    }

    private static void CheckType<T>(
        int[] shape, int[] outShape, int[] map, Func<CpuEngine, object, object> run, Func<double, T> of,
        Func<T, double> back, double constant, bool gradient = true)
    {
        var x = Values(shape, of);
        var values = x.ToArray();
        var result = (Tensor<T>)run(Engine, x);
        Assert.Equal(outShape, result.Shape.ToArray());
        Assert.Equal(map.Select(from => from < 0 ? of(constant) : values[from]), result.ToArray());

        // The same values through a transposed view, whose memory is in another order.
        var reversed = Enumerable.Range(0, shape.Length).Reverse().ToArray();
        var stored = Engine.TensorPermute(x, reversed).Contiguous();
        Assert.Equal(result.ToArray(), ((Tensor<T>)run(Engine, stored.Transpose(reversed))).ToArray());

        if (!gradient) return;
        var weights = Values(outShape, of, seed: 2);
        var weight = weights.ToArray();
        var expected = new double[values.Length];
        for (int k = 0; k < map.Length; k++)
            if (map[k] >= 0) expected[map[k]] += back(weight[k]);
        using var tape = new GradientTape<T>();
        var loss = Engine.ReduceSum(Engine.TensorMultiply((Tensor<T>)run(Engine, x), weights));
        var actual = tape.ComputeGradients(loss, new[] { x })[x].ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - back(actual[i])) <= 1e-6 * Math.Abs(expected[i]), $"{i}: {expected[i]} {actual[i]}");
    }

    // Runs a generic operation on whichever element type the check passes in.
    private static Func<CpuEngine, object, object> Op(
        Func<CpuEngine, Tensor<float>, Tensor<float>> f, Func<CpuEngine, Tensor<double>, Tensor<double>> d,
        Func<CpuEngine, Tensor<int>, Tensor<int>> i)
        => (e, x) => x switch
        {
            Tensor<float> single => f(e, single),
            Tensor<double> dual => d(e, dual),
            _ => i(e, (Tensor<int>)x),
        };

    [Theory]
    [MemberData(nameof(Shapes))]
    public void ConstantPad(int[] shape)
    {
        foreach (var padding in new[]
                 {
                     new[] { 1, 0 }, new[] { 2, 3 }, new[] { 1, 2, 3, 0 }, new[] { 0, 0, 0, 0, 1, 1 },
                     new[] { 1, 2, 0, 1, 2, 0, 1, 1 }, new[] { 1, 1, 1 }, Array.Empty<int>(),
                 })
        {
            var before = new int[4];
            var outShape = (int[])shape.Clone();
            for (int i = 0; i < padding.Length / 2; i++)
            {
                before[3 - i] = padding[2 * i];
                outShape[3 - i] += padding[2 * i] + padding[2 * i + 1];
            }

            Check(shape, outShape, at =>
                {
                    var from = at.Select((v, k) => v - before[k]).ToArray();
                    return from.Where((v, k) => v < 0 || v >= shape[k]).Any() ? null : from;
                },
                Op((e, x) => e.TensorConstantPad(x, padding, 7f), (e, x) => e.TensorConstantPad(x, padding, 7.0),
                    (e, x) => e.TensorConstantPad(x, padding, 7)), constant: 7);
        }
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void PadNd(int[] shape)
    {
        int[] pad = { 1, 2, 1, 0, 0, 1 }, before = { 0, 0, 1, 1 };
        int[] outShape = { shape[0], shape[1] + 1, shape[2] + 1, shape[3] + 3 };
        foreach (var mode in new[] { PadMode.Constant, PadMode.Reflect, PadMode.Replicate, PadMode.Circular })
        {
            int? Local(int v, int n)
            {
                if (v >= 0 && v < n) return v;
                switch (mode)
                {
                    case PadMode.Constant: return null;
                    case PadMode.Replicate: return v < 0 ? 0 : n - 1;
                    case PadMode.Circular: return ((v % n) + n) % n;
                    default:
                        while (n > 1 && (v < 0 || v >= n)) v = v < 0 ? -v : 2 * (n - 1) - v;
                        return n == 1 ? 0 : v;
                }
            }

            Check(shape, outShape, at =>
                {
                    var from = at.Select((v, k) => Local(v - before[k], shape[k])).ToArray();
                    return from.Any(v => v is null) ? null : from.Select(v => v ?? 0).ToArray();
                },
                Op((e, x) => e.PadNd(x, pad, mode, 7f), (e, x) => e.PadNd(x, pad, mode, 7.0), (e, x) => e.PadNd(x, pad, mode, 7)),
                constant: 7);
        }
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void FlipAndRoll(int[] shape)
    {
        foreach (var axes in new[] { new[] { 3 }, new[] { 2 }, new[] { 0, 3 }, new[] { 1, 2 }, new[] { 0, 1, 2, 3 } })
        {
            Check(shape, shape, at => at.Select((v, k) => axes.Contains(k) ? shape[k] - 1 - v : v).ToArray(),
                Op((e, x) => e.TensorFlip(x, axes), (e, x) => e.TensorFlip(x, axes), (e, x) => e.TensorFlip(x, axes)));

            var shifts = axes.Select((a, i) => i % 2 == 0 ? a + 1 : -2).ToArray();
            Check(shape, shape, at => at.Select((v, k) =>
                {
                    int i = Array.IndexOf(axes, k);
                    return i < 0 ? v : (((v - shifts[i]) % shape[k]) + shape[k]) % shape[k];
                }).ToArray(),
                Op((e, x) => e.TensorRoll(x, shifts, axes), (e, x) => e.TensorRoll(x, shifts, axes),
                    (e, x) => e.TensorRoll(x, shifts, axes)));
        }
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void RepeatInterleaveAndStack(int[] shape)
    {
        for (int axis = 0; axis < 4; axis++)
        {
            int dim = axis;
            foreach (int repeats in new[] { 1, 2, 9 })
            {
                var outShape = (int[])shape.Clone();
                outShape[dim] *= repeats;
                Check(shape, outShape, at => at.Select((v, k) => k == dim ? v / repeats : v).ToArray(),
                    Op((e, x) => e.TensorRepeatInterleave(x, repeats, dim), (e, x) => e.TensorRepeatInterleave(x, repeats, dim),
                        (e, x) => e.TensorRepeatInterleave(x, repeats, dim)));
            }
        }

        for (int axis = 0; axis <= 4; axis++)
        {
            int dim = axis;
            var outShape = shape.Take(dim).Concat(new[] { 3 }).Concat(shape.Skip(dim)).ToArray();
            Check(shape, outShape, at => at.Where((_, k) => k != dim).ToArray(),
                Op((e, x) => e.TensorStack(new[] { x, x, x }, dim), (e, x) => e.TensorStack(new[] { x, x, x }, dim),
                    (e, x) => e.TensorStack(new[] { x, x, x }, dim)));
        }
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void SliceAndSelectScatter(int[] shape)
    {
        for (int axis = 0; axis < 4; axis++)
        {
            int dim = axis, start = shape[dim] / 2, length = shape[dim] - start;
            var part = (int[])shape.Clone();
            part[dim] = length;
            // What stays of the tensor, and what is written over it.
            Check(shape, shape, at => at[dim] >= start ? null : at,
                Op((e, x) => e.TensorSliceScatter(x, new Tensor<float>(part), dim, start, length),
                    (e, x) => e.TensorSliceScatter(x, new Tensor<double>(part), dim, start, length),
                    (e, x) => e.TensorSliceScatter(x, new Tensor<int>(part), dim, start, length)));
            Check(part, shape, at => at[dim] < start ? null : at.Select((v, k) => k == dim ? v - start : v).ToArray(),
                Op((e, x) => e.TensorSliceScatter(new Tensor<float>(shape), x, dim, start, length),
                    (e, x) => e.TensorSliceScatter(new Tensor<double>(shape), x, dim, start, length),
                    (e, x) => e.TensorSliceScatter(new Tensor<int>(shape), x, dim, start, length)));

            var single = shape.Where((_, k) => k != dim).ToArray();
            Check(shape, shape, at => at[dim] == start ? null : at,
                Op((e, x) => e.TensorSelectScatter(x, new Tensor<float>(single), dim, start),
                    (e, x) => e.TensorSelectScatter(x, new Tensor<double>(single), dim, start),
                    (e, x) => e.TensorSelectScatter(x, new Tensor<int>(single), dim, start)));
            Check(single, shape, at => at[dim] == start ? at.Where((_, k) => k != dim).ToArray() : null,
                Op((e, x) => e.TensorSelectScatter(new Tensor<float>(shape), x, dim, start),
                    (e, x) => e.TensorSelectScatter(new Tensor<double>(shape), x, dim, start),
                    (e, x) => e.TensorSelectScatter(new Tensor<int>(shape), x, dim, start)));
        }
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void PutKeepsTheLastOfSeveralWrites(int[] shape)
    {
        int size = Size(shape);
        var random = new Random(3);
        var positions = Enumerable.Range(0, size).Select(_ => random.Next(size)).ToArray();
        var writer = Enumerable.Repeat(-1, size).ToArray();
        for (int i = 0; i < size; i++) writer[positions[i]] = i;
        var indices = new Tensor<int>(positions, shape);

        Check(shape, shape, at => writer[Flat(at, shape)] >= 0 ? null : at,
            Op((e, x) => e.TensorPut(x, indices, new Tensor<float>(shape)), (e, x) => e.TensorPut(x, indices, new Tensor<double>(shape)),
                (e, x) => e.TensorPut(x, indices, new Tensor<int>(shape))));
        Check(shape, shape, at => writer[Flat(at, shape)] is >= 0 and var from ? Position(from, shape) : null,
            Op((e, x) => e.TensorPut(new Tensor<float>(shape), indices, x), (e, x) => e.TensorPut(new Tensor<double>(shape), indices, x),
                (e, x) => e.TensorPut(new Tensor<int>(shape), indices, x)));
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void WhereAndMaskedFill(int[] shape)
    {
        var mask = Enumerable.Range(0, Size(shape)).Select(i => i % 3 == 0).ToArray();
        Check(shape, shape, at => mask[Flat(at, shape)] ? at : null,
            Op((e, x) => e.TensorWhere(mask, x, new Tensor<float>(shape)), (e, x) => e.TensorWhere(mask, x, new Tensor<double>(shape)),
                (e, x) => e.TensorWhere(mask, x, new Tensor<int>(shape))));
        Check(shape, shape, at => mask[Flat(at, shape)] ? null : at,
            Op((e, x) => e.TensorMaskedFill(x, mask, 7f), (e, x) => e.TensorMaskedFill(x, mask, 7.0),
                (e, x) => e.TensorMaskedFill(x, mask, 7)), constant: 7);
    }

    [Theory]
    [InlineData(2, 2, 2, 2, 0, 0)]
    [InlineData(3, 2, 1, 2, 1, 0)]
    [InlineData(3, 5, 2, 3, 2, 4)]
    [InlineData(1, 3, 1, 1, 0, 2)]
    public void Unfold(int kernelHeight, int kernelWidth, int strideHeight, int strideWidth, int padHeight, int padWidth)
    {
        foreach (var shape in new[] { new[] { 2, 3, 6, 7 }, new[] { 4, 8, 33, 41 } })
        {
            int high = (shape[2] + 2 * padHeight - kernelHeight) / strideHeight + 1;
            int wide = (shape[3] + 2 * padWidth - kernelWidth) / strideWidth + 1;
            int[] kernel = { kernelHeight, kernelWidth }, stride = { strideHeight, strideWidth }, pad = { padHeight, padWidth };
            Check(shape, new[] { shape[0], shape[1] * kernelHeight * kernelWidth, high * wide }, at =>
                {
                    int y = at[2] / wide * strideHeight + at[1] / kernelWidth % kernelHeight - padHeight;
                    int x = at[2] % wide * strideWidth + at[1] % kernelWidth - padWidth;
                    return y < 0 || y >= shape[2] || x < 0 || x >= shape[3]
                        ? null : new[] { at[0], at[1] / (kernelHeight * kernelWidth), y, x };
                },
                Op((e, x) => e.Unfold(x, kernel, stride, pad), (e, x) => e.Unfold(x, kernel, stride, pad),
                    (e, x) => e.Unfold(x, kernel, stride, pad)));
        }
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void CumulativeOperations(int[] shape)
    {
        // Near 1, so that a product over a whole axis stays in range.
        var x = Values(shape, v => 0.5 + v / 1600);
        var weights = Values(shape, v => v / 1600, seed: 2);
        for (int axis = 0; axis < 4; axis++)
        {
            int dim = axis;
            var source = x.ToArray();
            double[] Run(Func<double, double, double> next)
            {
                var y = new double[source.Length];
                for (int i = 0; i < y.Length; i++)
                {
                    var at = Position(i, shape);
                    if (at[dim]-- == 0) y[i] = source[i];
                    else y[i] = next(y[Flat(at, shape)], source[i]);
                }

                return y;
            }

            Assert.Equal(Run((a, b) => a + b), Engine.TensorCumSum(x, dim).ToArray());
            Assert.Equal(Run((a, b) => a * b), Engine.TensorCumProd(x, dim).ToArray());
            Assert.Equal(Run(Math.Max), Engine.TensorCumMax(x, dim).ToArray());
            Assert.Equal(Run(Math.Min), Engine.TensorCumMin(x, dim).ToArray());
        }
    }

    /// <summary>The input has zeros, whose own gradient a division by the input would turn into NaN.</summary>
    [Theory]
    [MemberData(nameof(Shapes))]
    public void CumulativeGradients(int[] shape)
    {
        var x = Values(shape, v => v < 100 ? 0 : 0.5 + v / 1600);
        var weights = Values(shape, v => v / 1600, seed: 2);
        double[] source = x.ToArray(), weight = weights.ToArray();
        for (int axis = 0; axis < 4; axis++)
        {
            int dim = axis, length = shape[dim], step = Size(shape.Skip(dim + 1).ToArray());
            var product = new double[source.Length];
            var highest = new double[source.Length];
            for (int first = 0; first < source.Length; first++)
            {
                if (first / step % length != 0) continue;
                int kept = first;
                for (int k = 0; k < length; k++)
                {
                    int at = first + k * step;
                    if (source[at] > source[kept]) kept = at;
                    highest[kept] += weight[at];
                    double others = 1;
                    for (int i = 0; i < length; i++)
                    {
                        if (i != k) others *= source[first + i * step];
                        if (i >= k) product[at] += weight[first + i * step] * others;
                    }
                }
            }

            void Same(double[] expected, Func<Tensor<double>, Tensor<double>> run)
            {
                using var tape = new GradientTape<double>();
                var loss = Engine.ReduceSum(Engine.TensorMultiply(run(x), weights));
                var actual = tape.ComputeGradients(loss, new[] { x })[x].ToArray();
                for (int i = 0; i < expected.Length; i++)
                    Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-9 * (1 + Math.Abs(expected[i])), $"{i}: {expected[i]} {actual[i]}");
            }

            Same(product, v => Engine.TensorCumProd(v, dim));
            Same(highest, v => Engine.TensorCumMax(v, dim));
        }
    }

    /// <summary>The factors after a value multiply to more, or less, than the number type holds; the gradient does not.</summary>
    [Fact]
    public void CumProdGradient_StaysInRangeWhereTheResultDoes()
    {
        static T[] Gradient<T>(T[] values, T[] weights)
        {
            var x = new Tensor<T>(values, new[] { values.Length });
            using var tape = new GradientTape<T>();
            var loss = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorCumProd(x, 0), new Tensor<T>(weights, new[] { weights.Length })));
            return tape.ComputeGradients(loss, new[] { x })[x].ToArray();
        }

        static void Close(double[] expected, double[] actual)
        {
            for (int i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs(actual[i] / expected[i] - 1) < 1e-5, $"{i}: {expected[i]} {actual[i]}");
        }

        Close(new[] { 1e30, 1e20, 1e-10, 1e-10 },
            Gradient(new[] { 1e-20f, 1e-10f, 1e20f, 1e20f }, new[] { 1f, 1f, 1f, 1f }).Select(v => (double)v).ToArray());
        Close(new[] { 1e300, 1e200, 1e-100, 1e-100 },
            Gradient(new[] { 1e-200, 1e-100, 1e200, 1e200 }, new[] { 1.0, 1.0, 1.0, 1.0 }));
        // Only the last product counts, so what underflows is the whole of the first gradients.
        Close(new[] { 1e-30, 1e-20, 1e10, 1e10 },
            Gradient(new[] { 1e20f, 1e10f, 1e-20f, 1e-20f }, new[] { 0f, 0f, 0f, 1f }).Select(v => (double)v).ToArray());
    }

    /// <summary>The gradients of one repeated value are added from left to right: here another order overflows.</summary>
    [Fact]
    public void PadNdGradient_AddsFromLeftToRight()
    {
        var x = new Tensor<float>(new[] { 1f }, new[] { 1 });
        using var tape = new GradientTape<float>();
        var padded = Engine.PadNd(x, new[] { 2, 0 }, PadMode.Replicate, 0f);
        var loss = Engine.ReduceSum(Engine.TensorMultiply(padded, new Tensor<float>(new[] { 3e38f, -3e38f, 3e38f }, new[] { 3 })));
        Assert.Equal(3e38f, tape.ComputeGradients(loss, new[] { x })[x].ToArray()[0]);
    }

    [Fact]
    public void Roll_OfAnEmptyTensorDoesNoWork()
    {
        var shape = Enumerable.Repeat(2, 31).ToArray();
        shape[0] = 0;
        var rolled = Engine.TensorRoll(new Tensor<float>(shape), Enumerable.Repeat(1, 30).ToArray(), Enumerable.Range(1, 30).ToArray());
        Assert.Equal(0, rolled.Length);
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void ScatterAndTakeAlongDim(int[] shape)
    {
        for (int axis = 0; axis < 4; axis++)
        {
            int dim = axis, last = shape[dim] - 1;
            // The last position is written twice; the second write stays.
            var rows = new Tensor<int>(new[] { last, 0, last }, new[] { 3 });
            var part = (int[])shape.Clone();
            part[dim] = 3;
            Check(shape, shape, at => at[dim] == 0 || at[dim] == last ? null : at,
                Op((e, x) => e.Scatter(x, rows, new Tensor<float>(part), dim), (e, x) => e.Scatter(x, rows, new Tensor<double>(part), dim),
                    (e, x) => e.Scatter(x, rows, new Tensor<int>(part), dim)));
            Check(part, shape,
                at => at[dim] == last || at[dim] == 0 ? at.Select((v, k) => k != dim ? v : v == last ? 2 : 1).ToArray() : null,
                Op((e, x) => e.Scatter(new Tensor<float>(shape), rows, x, dim), (e, x) => e.Scatter(new Tensor<double>(shape), rows, x, dim),
                    (e, x) => e.Scatter(new Tensor<int>(shape), rows, x, dim)));

            var random = new Random(4);
            var picks = Enumerable.Range(0, Size(part)).Select(_ => random.Next(shape[dim])).ToArray();
            var indices = new Tensor<int>(picks, part);
            Check(shape, part, at => at.Select((v, k) => k == dim ? picks[Flat(at, part)] : v).ToArray(),
                Op((e, x) => e.TensorTakeAlongDim(x, indices, dim), (e, x) => e.TensorTakeAlongDim(x, indices, dim),
                    (e, x) => e.TensorTakeAlongDim(x, indices, dim)));
        }
    }

    [Theory]
    [InlineData(5, 0)]
    [InlineData(5, 2)]
    [InlineData(5, -2)]
    [InlineData(4, 9)]
    [InlineData(4, -9)]
    public void TriangularMask(int size, int diagonal)
    {
        foreach (bool upper in new[] { false, true })
        {
            var mask = Engine.TensorTriangularMask<float>(size, upper, diagonal);
            for (int i = 0; i < size; i++)
                for (int j = 0; j < size; j++)
                    Assert.Equal((upper ? j >= i + diagonal : j <= i + diagonal) ? 1f : 0f, mask[i, j]);
        }
    }

    [Fact]
    public void OuterAndKron()
    {
        var a = Values(new[] { 2, 3 }, v => v);
        var b = Values(new[] { 4, 5 }, v => v, seed: 2);
        var kron = Engine.TensorKron(a, b);
        for (int i = 0; i < 8; i++)
            for (int j = 0; j < 15; j++)
                Assert.Equal(a[i / 4, j / 5] * b[i % 4, j % 5], kron[i, j]);

        var c = Values(new[] { 300 }, v => v);
        var d = Values(new[] { 200 }, v => v, seed: 2);
        var outer = Engine.TensorOuter(c, d);
        for (int i = 0; i < 300; i++)
            for (int j = 0; j < 200; j++)
                Assert.Equal(c[i] * d[j], outer[i, j]);
    }

    /// <summary>Octonions do not commute: the first operand has to stay on the left.</summary>
    [Fact]
    public void OuterAndKron_KeepTheOrderOfTheFactors()
    {
        var first = new Octonion<double>(0, 1, 0, 0, 0, 0, 0, 0);
        var second = new Octonion<double>(0, 0, 1, 0, 0, 0, 0, 0);
        Assert.NotEqual(first * second, second * first);
        var a = new Tensor<Octonion<double>>(new[] { first }, new[] { 1 });
        var b = new Tensor<Octonion<double>>(new[] { second }, new[] { 1 });
        Assert.Equal(first * second, Engine.TensorOuter(a, b).ToArray()[0]);
        Assert.Equal(first * second, Engine.TensorKron(a, b).ToArray()[0]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ClampTensor_SendsEachGradientToTheValueItKept(bool broadcast)
    {
        int[] shape = { 3, 4, 5 }, bound = broadcast ? new[] { 5 } : shape;
        var x = Values(shape, v => v / 800 - 1);
        var min = Values(bound, v => v / 3200 - 0.5, seed: 2);
        var max = Values(bound, v => v / 3200 + 0.2, seed: 3);
        var weights = Values(shape, v => v, seed: 4);
        double[] source = x.ToArray(), low = min.ToArray(), high = max.ToArray(), weight = weights.ToArray();
        double[] toX = new double[60], toMin = new double[low.Length], toMax = new double[high.Length];
        source[7] = double.NaN;
        x = new Tensor<double>(source, shape);
        var expected = new double[60];
        for (int i = 0; i < 60; i++)
        {
            int at = broadcast ? i % 5 : i;
            if (source[i] < low[at]) (expected[i], toMin[at]) = (low[at], toMin[at] + weight[i]);
            else if (source[i] > high[at]) (expected[i], toMax[at]) = (high[at], toMax[at] + weight[i]);
            else (expected[i], toX[i]) = (source[i], weight[i]);
        }

        using var tape = new GradientTape<double>();
        var y = Engine.TensorClampTensor(x, min, max);
        var grads = tape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(y, weights)), new[] { x, min, max });
        Assert.Equal(expected, y.ToArray());
        Assert.Equal(toX, grads[x].ToArray());
        Assert.Equal(toMin, grads[min].ToArray());
        Assert.Equal(toMax, grads[max].ToArray());
    }

    [Fact]
    public void BlockDiag_GivesEveryBlockItsOwnGradient()
    {
        var a = Values(new[] { 2, 3 }, v => v);
        var b = Values(new[] { 3, 2 }, v => v, seed: 2);
        var weights = Values(new[] { 5, 5 }, v => v, seed: 3);
        using var tape = new GradientTape<double>();
        var loss = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorBlockDiag(new[] { a, b }), weights));
        var grads = tape.ComputeGradients(loss, new[] { a, b });
        for (int i = 0; i < 2; i++) for (int j = 0; j < 3; j++) Assert.Equal(weights[i, j], grads[a][i, j]);
        for (int i = 0; i < 3; i++) for (int j = 0; j < 2; j++) Assert.Equal(weights[2 + i, 3 + j], grads[b][i, j]);
    }

    [Fact]
    public void CumProdBackward_FallbackPreservesProductRangeAcrossUnderflowAndOverflow()
    {
        // Reverse suffix overflows (1e25 * 1e25 > float.MaxValue) and unscaled forward product of remaining
        // factors underflows (1e-25 * 1e-25 < float.Epsilon), yet true dX[0] = 1e-25 * 1e-25 * 1e25 * 1e25 = 1f.
        var xf = new Tensor<float>(new[] { 1e10f, 1e-25f, 1e-25f, 1e25f, 1e25f }, new[] { 5 });
        var wf = new Tensor<float>(new[] { 0f, 0f, 0f, 0f, 1f }, new[] { 5 });
        using (var tape = new GradientTape<float>())
        {
            var loss = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorCumProd(xf, 0), wf));
            var grad = tape.ComputeGradients(loss, new[] { xf })[xf];
            Assert.InRange(grad[0], 0.99f, 1.01f);
        }

        // Same cancelling-scale test in double where 1e-200 * 1e-200 underflows FP64 and 1e200 * 1e200 overflows FP64.
        var xd = new Tensor<double>(new[] { 1e100, 1e-200, 1e-200, 1e200, 1e200 }, new[] { 5 });
        var wd = new Tensor<double>(new[] { 0.0, 0.0, 0.0, 0.0, 1.0 }, new[] { 5 });
        using (var tape = new GradientTape<double>())
        {
            var loss = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorCumProd(xd, 0), wd));
            var grad = tape.ComputeGradients(loss, new[] { xd })[xd];
            Assert.InRange(grad[0], 0.999999, 1.000001);
        }

        // Zero input combined with cancelling extreme scales: dX[1] = 1e25 * 1e-25 * 1e-25 * 1e25 = 1f, others 0f.
        var xz = new Tensor<float>(new[] { 1e25f, 0f, 1e-25f, 1e-25f, 1e25f }, new[] { 5 });
        using (var tape = new GradientTape<float>())
        {
            var loss = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorCumProd(xz, 0), wf));
            var grad = tape.ComputeGradients(loss, new[] { xz })[xz];
            Assert.Equal(0f, grad[0]);
            Assert.InRange(grad[1], 0.99f, 1.01f);
            Assert.Equal(0f, grad[2]);
            Assert.Equal(0f, grad[3]);
            Assert.Equal(0f, grad[4]);
        }

        // Suffix addition overflow: x = [1e-20, 0, 1], dY = [0, 2e38, 2e38] -> dX = [0, 4e18, 0].
        var xAdd = new Tensor<float>(new[] { 1e-20f, 0f, 1f }, new[] { 3 });
        var wAdd = new Tensor<float>(new[] { 0f, 2e38f, 2e38f }, new[] { 3 });
        using (var tape = new GradientTape<float>())
        {
            var loss = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorCumProd(xAdd, 0), wAdd));
            var grad = tape.ComputeGradients(loss, new[] { xAdd })[xAdd];
            Assert.Equal(0f, grad[0]);
            Assert.InRange(grad[1], 3.9e18f, 4.1e18f);
            Assert.Equal(0f, grad[2]);
        }

        // Cancelling huge terms (+1e418 and -1e418) in the scaled fallback: exact dX[0] = -3.3e38 + 4e38 = 7e37.
        var xCancelData = new float[13];
        xCancelData[0] = 1f;
        for (int i = 1; i <= 11; i++) xCancelData[i] = 1e38f;
        xCancelData[12] = 1f;
        var wCancelData = new float[13];
        wCancelData[0] = -3.3e38f;
        wCancelData[1] = 4f;
        wCancelData[11] = 1f;
        wCancelData[12] = -1f;
        var xCancel = new Tensor<float>(xCancelData, new[] { 13 });
        var wCancel = new Tensor<float>(wCancelData, new[] { 13 });
        using (var tape = new GradientTape<float>())
        {
            var loss = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorCumProd(xCancel, 0), wCancel));
            var grad = tape.ComputeGradients(loss, new[] { xCancel })[xCancel];
            Assert.True(!float.IsNaN(grad[0]) && !float.IsInfinity(grad[0]));
            Assert.InRange(grad[0], 6.5e37f, 7.5e37f);
        }

        // Decimal recurrence overflow falls back cleanly to the prefix-scaled loop.
        var xDec = new Tensor<decimal>(new[] { 1e-10m, 1e-5m, 1e15m, 1e15m }, new[] { 4 });
        var wDec = new Tensor<decimal>(new[] { 1m, 1m, 1m, 1m }, new[] { 4 });
        using (var tape = new GradientTape<decimal>())
        {
            var loss = Engine.ReduceSum(Engine.TensorMultiply(Engine.TensorCumProd(xDec, 0), wDec));
            var grad = tape.ComputeGradients(loss, new[] { xDec })[xDec];
            Assert.Equal(1m + 1e-5m + 1e10m + 1e25m, grad[0]);
            Assert.Equal(1e-10m + 1e5m + 1e20m, grad[1]);
        }
    }

    [Fact]
    public void CumProdBackward_CreateGraph_HandlesZeroInputsWithoutDivision()
    {
        var x = new Tensor<double>(new[] { 2.0, 0.0, 3.0 }, new[] { 3 });
        var w = new Tensor<double>(new[] { 1.0, 1.0, 1.0 }, new[] { 3 });
        using var tape = new GradientTape<double>(new GradientTapeOptions { Persistent = true });
        var y = Engine.TensorCumProd(x, 0);
        var loss = Engine.ReduceSum(Engine.TensorMultiply(y, w));
        var firstGrad = tape.ComputeGradients(loss, new[] { x }, createGraph: true)[x];

        Assert.Equal(1.0, firstGrad[0], 9);
        Assert.Equal(8.0, firstGrad[1], 9);
        Assert.Equal(0.0, firstGrad[2], 9);

        // Second-order derivative of dx[1] = x0 * (1 + x2) wrt x: d/dx0 = 4, d/dx1 = 0, d/dx2 = 2.
        var sel = new Tensor<double>(new[] { 0.0, 1.0, 0.0 }, new[] { 3 });
        var secondGrad = tape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(firstGrad, sel)), new[] { x })[x];
        Assert.Equal(4.0, secondGrad[0], 9);
        Assert.Equal(0.0, secondGrad[1], 9);
        Assert.Equal(2.0, secondGrad[2], 9);

        // CreateGraph range preservation: [1e-20f, 1e-10f, 1e20f, 1e20f] stays finite (~[1e30, 1e20, 1e-10, 1e-10]).
        var xf = new Tensor<float>(new[] { 1e-20f, 1e-10f, 1e20f, 1e20f }, new[] { 4 });
        var wf = new Tensor<float>(new[] { 1f, 1f, 1f, 1f }, new[] { 4 });
        using var fTape = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var yf = Engine.TensorCumProd(xf, 0);
        var gradf = fTape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(yf, wf)), new[] { xf }, createGraph: true)[xf];
        Assert.InRange(gradf[0], 0.99e30f, 1.01e30f);
        Assert.InRange(gradf[1], 0.99e20f, 1.01e20f);
        Assert.InRange(gradf[2], 0.99e-10f, 1.01e-10f);
        Assert.InRange(gradf[3], 0.99e-10f, 1.01e-10f);

        // Ordinary in-range CreateGraph path stays O(len) in recorded tape entries rather than O(len^2).
        const int longLen = 128;
        var onesData = new double[longLen];
        for (int i = 0; i < longLen; i++) onesData[i] = 1.0;
        var xLong = new Tensor<double>(onesData, new[] { longLen });
        using var longTape = new GradientTape<double>(new GradientTapeOptions { Persistent = true });
        var yLong = Engine.TensorCumProd(xLong, 0);
        var lossLong = Engine.ReduceSum(yLong);
        int entriesBefore = longTape.EntryCount;
        var gradLong = longTape.ComputeGradients(lossLong, new[] { xLong }, createGraph: true)[xLong];
        int recordedOps = longTape.EntryCount - entriesBefore;
        // Linear path records ~6 * longLen ops (narrow + suffix mul/add + prefix mul + concat);
        // the O(len^2) expansion would record > 16,000 ops for len = 128.
        Assert.True(recordedOps >= longLen, $"Expected create-graph recording to attach ops, got {recordedOps} entries for len={longLen}.");
        Assert.True(recordedOps < longLen * 10, $"Expected linear create-graph recording, got {recordedOps} entries for len={longLen}.");
        Assert.Equal((double)longLen, gradLong[0], 9);
        Assert.Equal(1.0, gradLong[longLen - 1], 9);

        // Verify higher-order connectivity on the linear long path: d(gradLong[0])/d(xLong[1]) = longLen - 1 = 127.
        var selLongData = new double[longLen];
        selLongData[0] = 1.0;
        var selLong = new Tensor<double>(selLongData, new[] { longLen });
        var secondGradLong = longTape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(gradLong, selLong)), new[] { xLong })[xLong];
        Assert.Equal((double)(longLen - 1), secondGradLong[1], 9);

        // Extreme-magnitude float CreateGraph fallback: [1e-30, 1, 1e38, 1e38] with upstream [0, 0, 0, 1e-30]
        // has representable dX[1] ~= 1e16 without intermediate overflow to Infinity, AND stays connected for 2nd order.
        var xExtreme = new Tensor<float>(new[] { 1e-30f, 1f, 1e38f, 1e38f }, new[] { 4 });
        var wExtreme = new Tensor<float>(new[] { 0f, 0f, 0f, 1e-30f }, new[] { 4 });
        using var extremeTape = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var yExtreme = Engine.TensorCumProd(xExtreme, 0);
        var gradExtreme = extremeTape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(yExtreme, wExtreme)), new[] { xExtreme }, createGraph: true)[xExtreme];
        Assert.InRange(gradExtreme[1], 0.99e16f, 1.01e16f);
        // Second derivative of gradExtreme[1] = w[3] * x[0] * x[2] * x[3] wrt x[2] is w[3] * x[0] * x[3] = 1e-22.
        var selExtreme = new Tensor<float>(new[] { 0f, 1f, 0f, 0f }, new[] { 4 });
        var secondExtreme = extremeTape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(gradExtreme, selExtreme)), new[] { xExtreme })[xExtreme];
        Assert.InRange(secondExtreme[2], 0.99e-22f, 1.01e-22f);

        // Zero-product preservation under large exponent in float CreateGraph fallback:
        // [0, 0, 2^100, 2^100] with upstream [1, 1, 1, 1] -> [1, 0, 0, 0] (no 0 * Inf = NaN).
        float p100 = (float)Math.Pow(2.0, 100);
        var xZeroLarge = new Tensor<float>(new[] { 0f, 0f, p100, p100 }, new[] { 4 });
        var wZeroLarge = new Tensor<float>(new[] { 1f, 1f, 1f, 1f }, new[] { 4 });
        using var zlTape = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var yZeroLarge = Engine.TensorCumProd(xZeroLarge, 0);
        var gradZeroLarge = zlTape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(yZeroLarge, wZeroLarge)), new[] { xZeroLarge }, createGraph: true)[xZeroLarge];
        Assert.Equal(1f, gradZeroLarge[0]);
        Assert.Equal(0f, gradZeroLarge[1]);
        Assert.Equal(0f, gradZeroLarge[2]);
        Assert.Equal(0f, gradZeroLarge[3]);

        // Higher-order derivative wrt zero-valued upstream weight w[3] stays connected:
        // x=[1, 1e-30, 1e30, 1e30], w=[0, 1e-30, 0, 0] -> d(1e-30 * dX[1])/dw[3] = 1e30.
        var xWeightConn = new Tensor<float>(new[] { 1f, 1e-30f, 1e30f, 1e30f }, new[] { 4 });
        var wWeightConn = new Tensor<float>(new[] { 0f, 1e-30f, 0f, 0f }, new[] { 4 });
        using var wcTape = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var yWeightConn = Engine.TensorCumProd(xWeightConn, 0);
        var gradWeightConn = wcTape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(yWeightConn, wWeightConn)), new[] { xWeightConn }, createGraph: true)[xWeightConn];
        var selWc = new Tensor<float>(new[] { 0f, 1e-30f, 0f, 0f }, new[] { 4 });
        var dW = wcTape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(gradWeightConn, selWc)), new[] { wWeightConn })[wWeightConn];
        Assert.InRange(dW[3], 0.98e30f, 1.02e30f);

        // Long float axis renormalization in CreateGraph fallback: 320 * 0.75f stays finite (dX[0] ~= 4).
        var x320Data = new float[320];
        var w320Data = new float[320];
        for (int i = 0; i < 320; i++) { x320Data[i] = 0.75f; w320Data[i] = 1f; }
        var x320 = new Tensor<float>(x320Data, new[] { 320 });
        var w320 = new Tensor<float>(w320Data, new[] { 320 });
        using var tape320 = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var y320 = Engine.TensorCumProd(x320, 0);
        var grad320 = tape320.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(y320, w320)), new[] { x320 }, createGraph: true)[x320];
        Assert.InRange(grad320[0], 3.99f, 4.01f);

        // Extreme-magnitude decimal fallback: [0.01, 0.1, 1e5, 1e25] with upstream [0, 0, 1e24, 0]
        // has representable dX[0] = 1e28 without throwing OverflowException.
        var xDec = new Tensor<decimal>(new[] { 0.01m, 0.1m, 1e5m, 1e25m }, new[] { 4 });
        var wDec = new Tensor<decimal>(new[] { 0m, 0m, 1e24m, 0m }, new[] { 4 });
        using var decTape = new GradientTape<decimal>();
        var yDec = Engine.TensorCumProd(xDec, 0);
        var gradDec = decTape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(yDec, wDec)), new[] { xDec })[xDec];
        Assert.Equal(1e28m, gradDec[0]);

        // Cancelling out-of-range decimal terms: x=[1e-20, 1, 1e15], g=[0, -5e28, 1e14] -> dX[0] = 5e28.
        var xDecCancel = new Tensor<decimal>(new[] { 1e-20m, 1m, 1e15m }, new[] { 3 });
        var wDecCancel = new Tensor<decimal>(new[] { 0m, -5e28m, 1e14m }, new[] { 3 });
        using var decCancelTape = new GradientTape<decimal>();
        var yDecCancel = Engine.TensorCumProd(xDecCancel, 0);
        var gradDecCancel = decCancelTape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(yDecCancel, wDecCancel)), new[] { xDecCancel })[xDecCancel];
        Assert.Equal(5e28m, gradDecCancel[0]);

        // Decimal CreateGraph fallback: x=[0.1, 0.1, 1e15, 1e15], g=[0, 0, 0, 0.1] -> [1e28, 1e28, 1e12, 1e12].
        var xDecGraph = new Tensor<decimal>(new[] { 0.1m, 0.1m, 1e15m, 1e15m }, new[] { 4 });
        var wDecGraph = new Tensor<decimal>(new[] { 0m, 0m, 0m, 0.1m }, new[] { 4 });
        using var decGraphTape = new GradientTape<decimal>(new GradientTapeOptions { Persistent = true });
        var yDecGraph = Engine.TensorCumProd(xDecGraph, 0);
        var gradDecGraph = decGraphTape.ComputeGradients(Engine.ReduceSum(Engine.TensorMultiply(yDecGraph, wDecGraph)), new[] { xDecGraph }, createGraph: true)[xDecGraph];
        Assert.Equal(1e28m, gradDecGraph[0]);
        Assert.Equal(1e28m, gradDecGraph[1]);
        Assert.Equal(1e12m, gradDecGraph[2]);
        Assert.Equal(1e12m, gradDecGraph[3]);
    }
}
