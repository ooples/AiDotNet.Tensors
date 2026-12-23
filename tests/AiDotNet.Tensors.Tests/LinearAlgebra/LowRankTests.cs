using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// Linalg.SvdLowRankRandomized against torch.svd_lowrank from the same random start. The reference values come from
/// tools/reference-data/generate_low_rank_reference.py.
/// </summary>
public class LowRankTests
{
    private static IEngine Engine => AiDotNetEngine.Current;

    [Fact]
    public void ExistingCalls_KeepExactComponentsForEveryMatrixAndIgnoreQ()
    {
        var input = Engine.Reshape(Random(12, 4, 42), new[] { 2, 6, 4 });
        var full = Linalg.Svd(input, fullMatrices: false);
        var (u, s, vh) = Linalg.SvdLowRank(input, 2, 0);
        Assert.Equal(new[] { 2, 6, 2 }, u.Shape.ToArray());
        Assert.Equal(new[] { 2, 2 }, s.Shape.ToArray());
        Assert.Equal(new[] { 2, 2, 4 }, vh.Shape.ToArray());
        Assert.Equal(Linalg.SvdLowRank(input, rank: 2, q: 17).S.ReadFlattened().ToArray(), s.ReadFlattened().ToArray());
        Assert.Equal(full.S.ReadFlattened().ToArray(), Linalg.SvdLowRank(input, 10).S.ReadFlattened().ToArray());
        for (int b = 0; b < 2; b++)
        for (int k = 0; k < 2; k++)
        {
            Assert.Equal(full.S[b, k], s[b, k]);
            for (int i = 0; i < 6; i++) Assert.Equal(full.U[b, i, k], u[b, i, k]);
            for (int j = 0; j < 4; j++) Assert.Equal(full.Vh[b, k, j], vh[b, k, j]);
        }
        Assert.Throws<ArgumentException>("rank", () => Linalg.SvdLowRank(input, 0));
    }

    public static IEnumerable<object[]> Names => LowRankReferenceData.Cases.Keys.Select(name => new object[] { name });

    [Theory]
    [MemberData(nameof(Names))]
    public void FactorsAndGradients_MatchPyTorch(string name)
    {
        Check(name, v => v, 1e-11);
        Check(name, v => (float)v, 2e-4);
    }

    private static void Check<T>(string name, Func<double, T> convert, double tolerance) where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        var c = LowRankReferenceData.Cases[name];
        var x = ToTensor(c.Shape, c.Data, convert);
        // Linalg.SvdLowRankRandomized turns a mean with one dimension into one row.
        var mean = c.Mean.Length == 0 ? null : ToTensor(c.MeanShape.Length == 1 ? new[] { 1, c.Mean.Length } : c.MeanShape, c.Mean, convert);
        using var tape = new GradientTape<T>();
        var (u, s, vh) = Linalg.LowRankFrom(x, ToTensor(c.StartShape, c.Start, convert), c.Iterations, mean);
        var (u2, v2) = (Engine.TensorMultiply(u, u), Engine.TensorMultiply(vh, vh));
        AssertClose(c.U2, u2, tolerance, name + " U");
        AssertClose(c.S, s, tolerance, name + " S");
        AssertClose(c.Vh2, v2, tolerance, name + " Vh");
        Assert.Equal(c.Data.Select(convert), x.ReadFlattened().ToArray());
        int used = 0;
        Tensor<T> Weighted(Tensor<T> part)
        {
            var weights = ToTensor(part.Shape.ToArray(), LowRankReferenceData.Weights.Skip(used).Take(part.Length).ToArray(), convert);
            used += part.Length;
            return Engine.ReduceSum(Engine.TensorMultiply(part, weights));
        }

        var loss = Engine.TensorAdd(Engine.TensorAdd(Weighted(u2), Weighted(s)), Weighted(v2));
        var gradients = tape.ComputeGradients(loss, mean is null ? new[] { x } : new[] { x, mean });
        AssertClose(c.Gradient, gradients[x], tolerance, name + " gradient");
        if (mean is not null) AssertClose(c.MeanGradient, gradients[mean], tolerance, name + " gradient of the mean");
    }

    [Theory]
    [InlineData(120, 50)]
    [InlineData(50, 120)]
    public void FastDecay_GivesTheLargestComponentsOfTheWholeDecomposition(int m, int n)
    {
        // Singular values 1, 1/2, 1/4, ...: the first five of ten are exact to rounding after two iterations.
        var (p, _, r) = Linalg.Svd(Random(m, n, 3), fullMatrices: false);
        int k = Math.Min(m, n);
        var scaled = Engine.TensorMultiply(p, ToTensor(new[] { 1, k }, Enumerable.Range(0, k).Select(i => Math.Pow(0.5, i)).ToArray(), v => v));
        var x = Engine.TensorMatMul(scaled, r);
        var (u, s, vh) = Linalg.SvdLowRankRandomized(x, 10, seed: 4);
        Assert.Equal(new[] { m, 10 }, u.Shape.ToArray());
        Assert.Equal(new[] { 10, n }, vh.Shape.ToArray());
        for (int i = 0; i < 5; i++) Assert.InRange(s.GetDataArray()[i] * Math.Pow(2, i), 1 - 1e-7, 1 + 1e-12);
        double[] uD = u.GetDataArray(), vD = vh.GetDataArray();
        for (int i = 0; i < 10; i++)
            for (int j = 0; j < 10; j++)
            {
                double left = Enumerable.Range(0, m).Sum(a => uD[a * 10 + i] * uD[a * 10 + j]);
                double right = Enumerable.Range(0, n).Sum(a => vD[i * n + a] * vD[j * n + a]);
                Assert.InRange(left, (i == j ? 1 : 0) - 1e-13, (i == j ? 1 : 0) + 1e-13);
                Assert.InRange(right, (i == j ? 1 : 0) - 1e-13, (i == j ? 1 : 0) + 1e-13);
            }
    }

    [Fact]
    public void LowerRankThanAsked_ReproducesTheMatrix()
    {
        var x = Engine.TensorMatMul(Random(20, 2, 5), Random(2, 12, 6));
        var (u, s, vh) = Linalg.SvdLowRankRandomized(x, seed: 1);
        double[] back = Engine.TensorMatMul(Engine.TensorMultiply(u, Engine.Reshape(s, new[] { 1, 6 })), vh).ReadFlattened().ToArray();
        AssertClose(x.ReadFlattened().ToArray(), ToTensor(new[] { 20, 12 }, back, v => v), 1e-13, "rank 2");
        Assert.InRange(s.GetDataArray()[2], 0.0, 1e-13);
    }

    [Fact]
    public void Seed_FixesTheResult_AndNoSeedDrawsAnother()
    {
        var x = Random(30, 30, 7);
        double[] Values(int? seed) => Linalg.SvdLowRankRandomized(x, 4, seed: seed).S.GetDataArray();
        Assert.Equal(Values(11), Values(11));
        Assert.NotEqual(Values(11), Values(12));
        Assert.NotEqual(Values(null), Values(null));
    }

    [Fact]
    public void Mean_IsSubtracted_InEveryShape()
    {
        var x = Random(12, 5, 8);
        var row = Random(1, 5, 9);
        double[] expected = Linalg.SvdLowRankRandomized(Engine.TensorSubtract(x, Engine.TensorMatMul(ToTensor(new[] { 12, 1 }, Enumerable.Repeat(1.0, 12).ToArray(), v => v), row)), 3, seed: 2).S.GetDataArray();
        AssertClose(expected, Linalg.SvdLowRankRandomized(x, 3, mean: row, seed: 2).S, 1e-13, "row");
        AssertClose(expected, Linalg.SvdLowRankRandomized(x, 3, mean: Engine.Reshape(row, new[] { 5 }), seed: 2).S, 1e-13, "vector");
    }

    [Fact]
    public void ArgumentsThatCannotWork_Throw()
    {
        var x = Random(4, 3, 10);
        Assert.Throws<ArgumentOutOfRangeException>("q", () => Linalg.SvdLowRankRandomized(x, 0));
        Assert.Throws<ArgumentOutOfRangeException>("q", () => Linalg.SvdLowRankRandomized(x, 4));
        Assert.Throws<ArgumentOutOfRangeException>("niter", () => Linalg.SvdLowRankRandomized(x, 2, -1));
        Assert.Throws<ArgumentException>("mean", () => Linalg.SvdLowRankRandomized(x, 2, mean: Random(4, 2, 1)));
        Assert.Throws<ArgumentException>("mean", () => Linalg.SvdLowRankRandomized(x, 2, mean: Engine.Reshape(Random(4, 3, 1), new[] { 1, 4, 3 })));
        Assert.Throws<ArgumentException>("input", () => Linalg.SvdLowRankRandomized(Engine.Reshape(x, new[] { 12 }), 2));
    }

    [Theory]
    [InlineData(null)]
    [InlineData(3)]
    public void CompiledStep_UsesOneStartForValueAndGradient(int? seed)
    {
        // The loss is the sum of the squared values. For the start that was used it is |Q'X|^2, whose gradient G has <G, X> = 2 loss.
        var x = Random(15, 9, 12);
        Engine.RegisterPersistentTensor(x, PersistentTensorRole.Weights);
        ICompiledTrainingPlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            var s = Linalg.SvdLowRankRandomized(x, 3, 0, seed: seed).S;
            Engine.ReduceSum(Engine.TensorMultiply(s, s));
            plan = scope.CompileTraining(new[] { x });
        }

        using (plan)
        {
            var losses = new List<double>();
            for (int step = 0; step < 4; step++)
            {
                double loss = plan.Step().ReadFlattened().ToArray()[0];
                double[] gradient = plan.Gradients[0].ReadFlattened().ToArray(), data = x.ReadFlattened().ToArray();
                Assert.InRange(gradient.Zip(data, (g, v) => g * v).Sum() / (2 * loss), 1 - 1e-12, 1 + 1e-12);
                losses.Add(loss);
            }

            Assert.Equal(seed is null ? 4 : 1, losses.Distinct().Count());
            if (seed is not null) Assert.Equal(Linalg.SvdLowRankRandomized(x, 3, 0, seed: seed).S.GetDataArray().Sum(v => v * v), losses[0], 12);
        }
    }

    private static Tensor<double> Random(int m, int n, int seed)
    {
        var random = new Random(seed);
        return ToTensor(new[] { m, n }, Enumerable.Range(0, m * n).Select(_ => random.NextDouble() - 0.5).ToArray(), v => v);
    }

    private static Tensor<T> ToTensor<T>(int[] shape, double[] data, Func<double, T> convert)
        where T : unmanaged, IEquatable<T>, IComparable<T>
        => new(data.Select(convert).ToArray(), shape);

    private static void AssertClose<T>(double[] expected, Tensor<T> actual, double tolerance, string name)
        where T : unmanaged, IEquatable<T>, IComparable<T>
    {
        double[] values = actual.ReadFlattened().ToArray().Select(v => Convert.ToDouble(v)).ToArray();
        Assert.Equal(expected.Length, values.Length);
        double largest = Math.Max(1.0, expected.Max(Math.Abs));
        for (int i = 0; i < values.Length; i++)
            Assert.True(Math.Abs(expected[i] - values[i]) <= tolerance * largest, $"{name}[{i}]: expected {expected[i]:R}, got {values[i]:R}");
    }
}
