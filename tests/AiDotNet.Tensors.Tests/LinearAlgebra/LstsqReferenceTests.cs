using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra;

/// <summary>
/// Linalg.Lstsq with each driver against SciPy (LAPACK), and its gradient against PyTorch. The reference values come from
/// tools/reference-data/generate_lstsq_reference.py.
/// </summary>
public class LstsqReferenceTests
{
    private static readonly string[] Drivers = { "gelsd", "gelss", "gelsy", "gels" };

    public static IEnumerable<object[]> Cases
        => from name in LstsqReferenceData.Cases.Keys
           from driver in Drivers
           where driver != "gels" || LstsqReferenceData.Gradients.ContainsKey(name) || name is "BadlyScaled" or "BadlyScaledRows" or "Tiny" or "Huge"
           select new object[] { name, driver };

    public static IEnumerable<object[]> GradientCases
        => from name in LstsqReferenceData.Gradients.Keys from driver in Drivers select new object[] { name, driver };

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesSciPy(string name, string driver)
    {
        var (a, b, rcond, x, residuals, rank, s) = LstsqReferenceData.Cases[name];
        var ta = ToTensor(a, v => v);
        var tb = ToTensor(b, v => v);
        double[] before = ta.GetDataArray().Concat(tb.GetDataArray()).ToArray();
        var actual = Linalg.Lstsq(ta, tb, rcond, driver);
        AssertClose(x.Cast<double>().ToArray(), actual.Solution.GetDataArray(), 1e-9);
        AssertClose(residuals, actual.Residuals.GetDataArray(), 1e-12);
        Assert.Equal(new[] { rank }, actual.Rank.GetDataArray());
        AssertClose(driver is "gelsd" or "gelss" ? s : new double[0], actual.SingularValues.GetDataArray(), 1e-14);
        Assert.Equal(before, ta.GetDataArray().Concat(tb.GetDataArray()).ToArray());

        // One vector gives the first column.
        var first = new Tensor<double>(Enumerable.Range(0, b.GetLength(0)).Select(i => b[i, 0]).ToArray(), new[] { b.GetLength(0) });
        var single = Linalg.Lstsq(ta, first, rcond, driver);
        Assert.Equal(new[] { a.GetLength(1) }, single.Solution.Shape.ToArray());
        AssertClose(Enumerable.Range(0, a.GetLength(1)).Select(i => x[i, 0]).ToArray(), single.Solution.GetDataArray(), 1e-9);
        AssertClose(residuals.Take(1).ToArray(), single.Residuals.GetDataArray(), 1e-12);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void InFloat_MatchesSciPy(string name, string driver)
    {
        if (name is "BadlyScaled" or "BadlyScaledRows" or "Tiny" or "Huge") return; // Outside the range, or below the default cutoff, of float.
        var (a, b, rcond, x, _, rank, _) = LstsqReferenceData.Cases[name];
        var actual = Linalg.Lstsq(ToTensor(a, v => (float)v), ToTensor(b, v => (float)v), rcond, driver);
        Assert.Equal(new[] { rank }, actual.Rank.GetDataArray());
        AssertClose(x.Cast<double>().ToArray(), actual.Solution.GetDataArray().Select(v => (double)v).ToArray(), 1e-5);
    }

    [Theory]
    [InlineData("gelsd")]
    [InlineData("gelss")]
    [InlineData("gelsy")]
    [InlineData("gels")]
    public void Batch_GivesTheResultOfEachMatrix(string driver)
    {
        var (a, b, _, x, residuals, rank, _) = LstsqReferenceData.Cases["Tall"];
        double[] Twice(double[,] v) => v.Cast<double>().Concat(v.Cast<double>().Select(e => 2 * e)).ToArray();
        var actual = Linalg.Lstsq(
            new Tensor<double>(Twice(a), new[] { 2, 6, 3 }), new Tensor<double>(Twice(b), new[] { 2, 6, 2 }), null, driver);
        Assert.Equal(new[] { 2, 3, 2 }, actual.Solution.Shape.ToArray());
        AssertClose(x.Cast<double>().Concat(x.Cast<double>()).ToArray(), actual.Solution.GetDataArray(), 1e-12);
        Assert.Equal(new[] { 2, 2 }, actual.Residuals.Shape.ToArray());
        AssertClose(residuals.Concat(residuals.Select(r => 4 * r)).ToArray(), actual.Residuals.GetDataArray(), 1e-12);
        Assert.Equal(new[] { rank, rank }, actual.Rank.GetDataArray());
    }

    [Theory]
    [InlineData(150, 80, 80, "gelsd")]
    [InlineData(150, 80, 80, "gelss")]
    [InlineData(150, 80, 80, "gelsy")]
    [InlineData(150, 80, 80, "gels")]
    [InlineData(80, 150, 80, "gels")]
    [InlineData(80, 150, 80, "gelsy")]
    [InlineData(150, 80, 50, "gelsd")]
    [InlineData(150, 80, 50, "gelss")]
    [InlineData(150, 80, 50, "gelsy")]
    [InlineData(80, 150, 50, "gelsd")]
    [InlineData(80, 150, 50, "gelsy")]
    public void LargerMatrix_HasTheResidualAndNormOfTheSolution(int m, int n, int rank, string driver)
    {
        var random = new Random(3);
        Tensor<double> Fill(int rows, int columns)
        {
            var t = new Tensor<double>(new[] { rows, columns });
            for (int i = 0; i < rows * columns; i++) t.GetDataArray()[i] = random.NextDouble() - 0.5;
            return t;
        }

        var engine = AiDotNetEngine.Current;
        var a = rank == Math.Min(m, n) ? Fill(m, n) : engine.TensorMatMul(Fill(m, rank), Fill(rank, n));
        var b = Fill(m, 3);
        var result = Linalg.Lstsq(a, b, null, driver);
        Assert.Equal(rank, result.Rank.GetDataArray()[0]);
        // The normal equations, and no part of x in the null space: x = pinv(A) A x.
        var residual = engine.TensorSubtract(b, engine.TensorMatMul(a, result.Solution));
        Assert.All(engine.TensorMatMul(engine.TensorTranspose(a), residual).ReadFlattened().ToArray(), v => Assert.InRange(v, -1e-10, 1e-10));
        var projected = engine.TensorMatMul(Linalg.Pinv(a), engine.TensorMatMul(a, result.Solution));
        AssertClose(result.Solution.GetDataArray(), projected.ReadFlattened().ToArray(), 1e-10);
    }

    [Theory]
    [MemberData(nameof(GradientCases))]
    public void Gradient_MatchesPyTorch(string name, string driver)
    {
        var (a, b, _, _, _, _, _) = LstsqReferenceData.Cases[name];
        var (w, fromA, fromB) = LstsqReferenceData.Gradients[name];
        var ta = ToTensor(a, v => v);
        var tb = ToTensor(b, v => v);
        var engine = AiDotNetEngine.Current;
        using var tape = new GradientTape<double>();
        var loss = engine.ReduceSum(engine.TensorMultiply(ToTensor(w, v => v), Linalg.Lstsq(ta, tb, null, driver).Solution));
        var gradients = tape.ComputeGradients(loss, new[] { ta, tb });
        AssertClose(fromA.Cast<double>().ToArray(), gradients[ta].ReadFlattened().ToArray(), 1e-11);
        AssertClose(fromB.Cast<double>().ToArray(), gradients[tb].ReadFlattened().ToArray(), 1e-11);
    }

    [Fact]
    public void Gradient_ThrowsBelowFullRank()
    {
        var (a, b, _, _, _, _, _) = LstsqReferenceData.Cases["TallRankTwo"];
        var ta = ToTensor(a, v => v);
        using var tape = new GradientTape<double>();
        var loss = AiDotNetEngine.Current.ReduceSum(Linalg.Lstsq(ta, ToTensor(b, v => v)).Solution);
        var error = Assert.Throws<InvalidOperationException>(() => tape.ComputeGradients(loss, new[] { ta }));
        Assert.Contains("its rank is 2, less than 4", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void WrongInput_Throws()
    {
        var a = ToTensor(new double[,] { { 1, 0 }, { 0, 0 }, { 0, 0 } }, v => v);
        var b = new Tensor<double>(new double[] { 1, 2, 3 }, new[] { 3 });
        Assert.Throws<ArgumentException>(() => Linalg.Lstsq(a, b, driver: "unknown"));
        Assert.Contains("full rank", Assert.Throws<ArgumentException>(() => Linalg.Lstsq(a, b, driver: "gels")).Message, StringComparison.Ordinal);
        Assert.Throws<ArgumentException>(() => Linalg.Lstsq(a, new Tensor<double>(new[] { 2 })));
        var missing = new Tensor<double>(new[] { 1, double.NaN, 3 }, new[] { 3 });
        Assert.Throws<ArgumentException>(() => Linalg.Lstsq(a, missing));
        Assert.Throws<NotSupportedException>(() => Linalg.Lstsq(new Tensor<decimal>(new[] { 2, 2 }), new Tensor<decimal>(new[] { 2 })));
    }

    private static Tensor<T> ToTensor<T>(double[,] a, Func<double, T> convert) where T : unmanaged
        => new(a.Cast<double>().Select(convert).ToArray(), new[] { a.GetLength(0), a.GetLength(1) });

    private static void AssertClose(double[] expected, double[] actual, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        if (expected.Length == 0) return;
        double limit = tolerance * Math.Max(expected.Max(v => Math.Abs(v)), 1e-300);
        // Residuals that are zero come out as rounding noise, in the reference as well. Smaller numbers belong to a scaled problem.
        if (expected.All(v => v == 0.0 || Math.Abs(v) is < 1e-14 and > 1e-60)) limit = tolerance;
        for (int i = 0; i < expected.Length; i++) Assert.InRange(actual[i], expected[i] - limit, expected[i] + limit);
    }
}
