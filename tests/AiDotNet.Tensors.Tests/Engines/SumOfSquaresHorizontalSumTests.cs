using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// TensorSumOfSquares against a scalar loop on both sides of the SIMD block length.
/// </summary>
/// <remarks>
/// The double horizontal sum shuffled with an shufps-style mask; shufpd reads only two bits, so the
/// mask selected lanes 0 and 1 unchanged and the result doubled lane 0 instead of adding lane 1. Every
/// double tensor of 16 or more elements was affected (Adafactor's parameter RMS read 21.29 for 17.17).
/// </remarks>
public class SumOfSquaresHorizontalSumTests
{
    private readonly CpuEngine _engine = new();

    // Distinct, sign-varying values so a dropped or doubled lane changes the sum.
    private static double Value(int i) => Math.Sin(0.7 * i + 0.3) * (1 + 0.01 * i);

    [Theory]
    [InlineData(1)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(17)]
    [InlineData(24)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(100)]
    public void Double_MatchesScalarSum(int length)
    {
        var data = new double[length];
        double expected = 0.0;
        for (int i = 0; i < length; i++)
        {
            data[i] = Value(i);
            expected += data[i] * data[i];
        }

        double actual = _engine.TensorSumOfSquares(new Tensor<double>(new[] { length }, new Vector<double>(data)));

        Assert.True(Math.Abs(actual - expected) <= 1e-12 * expected, $"length {length}: {actual} vs {expected}");
    }

    [Theory]
    [InlineData(1)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(48)]
    [InlineData(64)]
    [InlineData(100)]
    public void Float_MatchesScalarSum(int length)
    {
        var data = new float[length];
        double expected = 0.0;
        for (int i = 0; i < length; i++)
        {
            data[i] = (float)Value(i);
            expected += (double)data[i] * data[i];
        }

        float actual = _engine.TensorSumOfSquares(new Tensor<float>(new[] { length }, new Vector<float>(data)));

        Assert.True(Math.Abs(actual - expected) <= 1e-5 * expected, $"length {length}: {actual} vs {expected}");
    }

    // Non-contiguous views of the same values: a transpose, a permute, a narrow and slice of a padded vector, and a
    // strided column. Every target framework sums the view's own elements (net471's span fallback threw).
    [Theory]
    [InlineData(16)]
    [InlineData(40)]
    [InlineData(1000)]
    public void Double_NonContiguousViews_MatchScalarSum(int n)
    {
        var padded = new double[n + 7];
        for (int i = 0; i < padded.Length; i++) padded[i] = Value(i);
        double expected = 0.0;
        for (int i = 3; i < n + 3; i++) expected += padded[i] * padded[i];
        var body = new double[n];
        Array.Copy(padded, 3, body, 0, n);
        var wide = new double[n * 3];
        for (int i = 0; i < n; i++)
        {
            wide[i * 3] = 7.0;
            wide[i * 3 + 1] = body[i];
            wide[i * 3 + 2] = -3.0;
        }

        Tensor<double> Rank2() => new(new[] { 4, n / 4 }, new Vector<double>((double[])body.Clone()));
        Tensor<double> Padded() => new(new[] { n + 7 }, new Vector<double>((double[])padded.Clone()));
        var views = new[]
        {
            Rank2().Transpose(),
            _engine.TensorPermute(Rank2(), new[] { 1, 0 }),
            _engine.TensorNarrow(Padded(), 0, 3, n),
            _engine.TensorSlice(Padded(), new[] { 3 }, new[] { n }),
            _engine.TensorNarrow(new Tensor<double>(new[] { n, 3 }, new Vector<double>(wide)), 1, 1, 1),
        };

        foreach (var view in views)
        {
            double actual = _engine.TensorSumOfSquares(view);
            Assert.True(Math.Abs(actual - expected) <= 1e-12 * expected, $"n {n}: {actual} vs {expected}");
        }
    }

    [Fact]
    public void Float_StridedColumn_MatchesScalarSum()
    {
        const int n = 40;
        var wide = new float[n * 3];
        double expected = 0.0;
        for (int i = 0; i < n; i++)
        {
            float v = (float)Value(i);
            wide[i * 3] = 5f;
            wide[i * 3 + 1] = v;
            wide[i * 3 + 2] = -2f;
            expected += (double)v * v;
        }

        var column = _engine.TensorNarrow(new Tensor<float>(new[] { n, 3 }, new Vector<float>(wide)), 1, 1, 1);
        float actual = _engine.TensorSumOfSquares(column);

        Assert.True(Math.Abs(actual - expected) <= 1e-5 * expected, $"{actual} vs {expected}");
    }
}
