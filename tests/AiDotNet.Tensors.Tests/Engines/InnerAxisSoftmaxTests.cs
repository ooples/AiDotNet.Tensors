using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// ooples/AiDotNet#1622: softmax, log-softmax and softmax backward over a non-last axis walk tiles of adjacent columns
/// row by row instead of one strided column per task. Each column still sees the same operations in the same order, so
/// the results must be bit-identical to the column-at-a-time loop, reproduced here as the reference.
/// </summary>
public class InnerAxisSoftmaxTests
{
    [Theory]
    [InlineData(4, 16, 16, -1)] // MedicalSAM2 window attention
    [InlineData(3, 5, 17, 2)]   // SIMD tail and explicit axis
    [InlineData(1, 2, 3, -1)]   // short row
    public void Double_SoftmaxIntoMatchesEagerExactly(int batches, int rows, int width, int axis)
    {
        var engine = new CpuEngine();
        var shape = new[] { batches, rows, width };
        using var input = new Tensor<double>(shape);
        for (int i = 0; i < input.Length; i++) input[i] = Math.Sin(0.29 * i) * 0.25;
        using var expected = engine.Softmax(input, axis);
        using var actual = new Tensor<double>(shape);
        engine.SoftmaxInto(actual, input, axis);
        Assert.Equal(expected.ToArray(), actual.ToArray());
    }

    public static IEnumerable<object[]> Shapes()
    {
        // (shape, axis): axis 0 of a [4096-like, 256] block in small; a middle axis with an outer size; an inner size that
        // is not a multiple of any tile; an inner size below the smallest tile; a single-row axis.
        yield return new object[] { new[] { 300, 256 }, 0 };
        yield return new object[] { new[] { 3, 17, 45 }, 1 };
        yield return new object[] { new[] { 2, 5, 7, 33 }, 1 };
        yield return new object[] { new[] { 4, 9, 3 }, 1 };
        yield return new object[] { new[] { 1, 600 }, 0 };
        yield return new object[] { new[] { 6, 1029 }, 0 };
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void Float_SoftmaxLogSoftmaxAndBackward_MatchTheColumnLoopExactly(int[] shape, int axis)
    {
        var engine = new CpuEngine();
        var x = Random(shape, 11, 6.0);
        var g = Random(shape, 12, 1.0);
        Split(shape, axis, out int outer, out int axisSize, out int inner);

        var softmax = engine.Softmax(new Tensor<float>(x, shape), axis).ToArray();
        var logSoftmax = engine.TensorLogSoftmax(new Tensor<float>(x, shape), axis).ToArray();
        var backward = engine.SoftmaxBackward(new Tensor<float>(g, shape), new Tensor<float>(softmax, shape), axis).ToArray();

        AssertSame(ReferenceFloat(x, outer, axisSize, inner, log: false), softmax, "softmax");
        AssertSame(ReferenceFloat(x, outer, axisSize, inner, log: true), logSoftmax, "log-softmax");
        AssertSame(ReferenceBackwardFloat(g, softmax, outer, axisSize, inner), backward, "softmax backward");
    }

    [Theory]
    [MemberData(nameof(Shapes))]
    public void Double_SoftmaxLogSoftmaxAndBackward_MatchTheColumnLoopExactly(int[] shape, int axis)
    {
        var engine = new CpuEngine();
        var xf = Random(shape, 21, 6.0);
        var gf = Random(shape, 22, 1.0);
        var x = Array.ConvertAll(xf, v => (double)v * 1.000000123);
        var g = Array.ConvertAll(gf, v => (double)v);
        Split(shape, axis, out int outer, out int axisSize, out int inner);

        var softmax = engine.Softmax(new Tensor<double>(x, shape), axis).ToArray();
        var logSoftmax = engine.TensorLogSoftmax(new Tensor<double>(x, shape), axis).ToArray();
        var backward = engine.SoftmaxBackward(new Tensor<double>(g, shape), new Tensor<double>(softmax, shape), axis).ToArray();

        AssertSame(ReferenceDouble(x, outer, axisSize, inner, log: false), softmax, "softmax");
        AssertSame(ReferenceDouble(x, outer, axisSize, inner, log: true), logSoftmax, "log-softmax");
        AssertSame(ReferenceBackwardDouble(g, softmax, outer, axisSize, inner), backward, "softmax backward");
    }

    [Fact]
    public void Float_SoftmaxOverAxisZero_SumsToOneDownEachColumn()
    {
        var engine = new CpuEngine();
        int[] shape = { 512, 40 };
        var y = engine.Softmax(new Tensor<float>(Random(shape, 5, 20.0), shape), 0).ToArray();
        for (int j = 0; j < 40; j++)
        {
            double sum = 0;
            for (int i = 0; i < 512; i++) sum += y[i * 40 + j];
            Assert.InRange(sum, 1 - 1e-4, 1 + 1e-4);
        }
    }

    [Theory]
    [InlineData(new[] { 7, 5 }, 0)]
    [InlineData(new[] { 2, 6, 3 }, 1)]
    public void OtherElementTypes_KeepTheColumnLoop_AndMatchTheDoubleReference(int[] shape, int axis)
    {
        // Only float and double take the tiled kernels; any other element type (decimal here) runs the column loop.
        var engine = new CpuEngine();
        var xf = Random(shape, 31, 6.0);
        var gf = Random(shape, 32, 1.0);
        var x = Array.ConvertAll(xf, v => (decimal)v);
        var g = Array.ConvertAll(gf, v => (decimal)v);
        Split(shape, axis, out int outer, out int axisSize, out int inner);

        var softmax = engine.Softmax(new Tensor<decimal>(x, shape), axis).ToArray();
        var logSoftmax = engine.TensorLogSoftmax(new Tensor<decimal>(x, shape), axis).ToArray();
        var backward = engine.SoftmaxBackward(new Tensor<decimal>(g, shape), new Tensor<decimal>(softmax, shape), axis).ToArray();

        // The references start from the decimal inputs: decimal(float) keeps 7 significant digits, double(float) all of them.
        var xd = Array.ConvertAll(x, v => (double)v);
        var expectedSoftmax = ReferenceDouble(xd, outer, axisSize, inner, log: false);
        var expectedLog = ReferenceDouble(xd, outer, axisSize, inner, log: true);
        var expectedBackward = ReferenceBackwardDouble(Array.ConvertAll(g, v => (double)v),
            Array.ConvertAll(softmax, v => (double)v), outer, axisSize, inner);
        for (int i = 0; i < x.Length; i++)
        {
            Assert.Equal(expectedSoftmax[i], (double)softmax[i], 9);
            Assert.Equal(expectedLog[i], (double)logSoftmax[i], 9);
            Assert.Equal(expectedBackward[i], (double)backward[i], 9);
        }
    }

    private static void Split(int[] shape, int axis, out int outer, out int axisSize, out int inner)
    {
        outer = 1; inner = 1; axisSize = shape[axis];
        for (int i = 0; i < axis; i++) outer *= shape[i];
        for (int i = axis + 1; i < shape.Length; i++) inner *= shape[i];
    }

    private static float[] Random(int[] shape, int seed, double range)
    {
        int n = 1;
        foreach (int s in shape) n *= s;
        var rng = new Random(seed);
        var v = new float[n];
        for (int i = 0; i < n; i++) v[i] = (float)((rng.NextDouble() * 2 - 1) * range);
        return v;
    }

    // The former column loop, per element type: max, then exp(x - max) summed in axis order, then the divide or the
    // log subtraction; backward dot = sum g*y in axis order, then y * (g - dot).
    private static float[] ReferenceFloat(float[] x, int outer, int axisSize, int inner, bool log)
    {
        var y = new float[x.Length];
        for (int o = 0; o < outer; o++)
            for (int c = 0; c < inner; c++)
            {
                float max = float.MinValue;
                for (int i = 0; i < axisSize; i++) { float v = x[(o * axisSize + i) * inner + c]; if (v > max) max = v; }
                float sum = 0f;
                var e = new float[axisSize];
                for (int i = 0; i < axisSize; i++) { e[i] = (float)Math.Exp(x[(o * axisSize + i) * inner + c] - max); sum = sum + e[i]; }
                float logSum = (float)Math.Log(sum);
                for (int i = 0; i < axisSize; i++)
                {
                    int k = (o * axisSize + i) * inner + c;
                    y[k] = log ? (x[k] - max) - logSum : e[i] / sum;
                }
            }
        return y;
    }

    private static double[] ReferenceDouble(double[] x, int outer, int axisSize, int inner, bool log)
    {
        var y = new double[x.Length];
        for (int o = 0; o < outer; o++)
            for (int c = 0; c < inner; c++)
            {
                double max = double.MinValue;
                for (int i = 0; i < axisSize; i++) { double v = x[(o * axisSize + i) * inner + c]; if (v > max) max = v; }
                double sum = 0;
                var e = new double[axisSize];
                for (int i = 0; i < axisSize; i++) { e[i] = Math.Exp(x[(o * axisSize + i) * inner + c] - max); sum = sum + e[i]; }
                double logSum = Math.Log(sum);
                for (int i = 0; i < axisSize; i++)
                {
                    int k = (o * axisSize + i) * inner + c;
                    y[k] = log ? (x[k] - max) - logSum : e[i] / sum;
                }
            }
        return y;
    }

    private static float[] ReferenceBackwardFloat(float[] g, float[] y, int outer, int axisSize, int inner)
    {
        var dx = new float[g.Length];
        for (int o = 0; o < outer; o++)
            for (int c = 0; c < inner; c++)
            {
                float dot = 0f;
                for (int i = 0; i < axisSize; i++) { int k = (o * axisSize + i) * inner + c; dot = dot + g[k] * y[k]; }
                for (int i = 0; i < axisSize; i++) { int k = (o * axisSize + i) * inner + c; dx[k] = y[k] * (g[k] - dot); }
            }
        return dx;
    }

    private static double[] ReferenceBackwardDouble(double[] g, double[] y, int outer, int axisSize, int inner)
    {
        var dx = new double[g.Length];
        for (int o = 0; o < outer; o++)
            for (int c = 0; c < inner; c++)
            {
                double dot = 0;
                for (int i = 0; i < axisSize; i++) { int k = (o * axisSize + i) * inner + c; dot = dot + g[k] * y[k]; }
                for (int i = 0; i < axisSize; i++) { int k = (o * axisSize + i) * inner + c; dx[k] = y[k] * (g[k] - dot); }
            }
        return dx;
    }

    private static void AssertSame<T>(T[] expected, T[] actual, string label) where T : IEquatable<T>
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(expected[i].Equals(actual[i]), $"{label}: element {i} is {actual[i]}, the column loop gives {expected[i]}.");
    }
}
