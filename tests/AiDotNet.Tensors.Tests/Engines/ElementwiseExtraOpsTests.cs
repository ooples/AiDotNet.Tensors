using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// The tensor-level acosh, asinh, exp2, expm1, log10, log1p, log2, rsqrt, tan and trunc: values against the double
/// reference, precision where the naive formula loses it, and the recorded gradient against a central difference.
/// </summary>
public class ElementwiseExtraOpsTests
{
    private readonly IEngine _engine = new CpuEngine();

    public static TheoryData<string> Ops => new() { "acosh", "asinh", "exp2", "expm1", "log10", "log1p", "log2", "rsqrt", "tan", "trunc" };

    private Tensor<double> Apply(string op, Tensor<double> x) => op switch
    {
        "acosh" => _engine.TensorAcosh(x), "asinh" => _engine.TensorAsinh(x), "exp2" => _engine.TensorExp2(x),
        "expm1" => _engine.TensorExpm1(x), "log10" => _engine.TensorLog10(x), "log1p" => _engine.TensorLog1p(x),
        "log2" => _engine.TensorLog2(x), "rsqrt" => _engine.TensorRsqrt(x), "tan" => _engine.TensorTan(x),
        "trunc" => _engine.TensorTrunc(x), _ => throw new ArgumentException(op),
    };

    private static double Reference(string op, double v) => op switch
    {
        "acosh" => Math.Log(v + Math.Sqrt(v * v - 1)), "asinh" => Math.Log(v + Math.Sqrt(v * v + 1)),
        "exp2" => Math.Pow(2, v), "expm1" => Math.Exp(v) - 1, "log10" => Math.Log10(v), "log1p" => Math.Log(1 + v),
        "log2" => Math.Log(v) / Math.Log(2), "rsqrt" => 1 / Math.Sqrt(v), "tan" => Math.Tan(v), "trunc" => Math.Truncate(v),
        _ => throw new ArgumentException(op),
    };

    // Inside every op's domain (acosh needs >= 1) and away from tan's poles and trunc's jumps.
    private static double[] Inputs(string op) => op == "acosh"
        ? new[] { 1.25, 1.5, 2.0, 3.7 }
        : new[] { 0.15, 0.4, 0.9, 1.3 };

    [Theory]
    [MemberData(nameof(Ops))]
    public void Values_MatchTheDoubleReference(string op)
    {
        var xs = Inputs(op);
        var y = Apply(op, new Tensor<double>((double[])xs.Clone(), new[] { xs.Length })).ToArray();
        for (int i = 0; i < xs.Length; i++) Assert.Equal(Reference(op, xs[i]), y[i], 12);
    }

    [Fact]
    public void Log1pAndExpm1_KeepTheDigitsOfATinyArgument()
    {
        // 1 + 1e-12 rounds away most of 1e-12's digits; log1p / expm1 must not.
        var x = new Tensor<double>(new[] { 1e-12, -3e-15 }, new[] { 2 });
        var l = _engine.TensorLog1p(x).ToArray();
        var e = _engine.TensorExpm1(x).ToArray();
        // Relative error: the naive log(1 + x) / exp(x) - 1 are off by ~1e-4 relative here, the accurate forms by ~1e-16.
        static void Rel(double expected, double actual) =>
            Assert.True(Math.Abs(actual - expected) <= 1e-14 * Math.Abs(expected), $"expected {expected:R}, got {actual:R}");
        Rel(1e-12 - 0.5e-24, l[0]);
        Rel(1e-12 + 0.5e-24, e[0]);
        Rel(-3e-15, l[1]);
        Rel(-3e-15, e[1]);
    }

    [Fact]
    public void Log1pAndExpm1_StayFiniteAtTheTopOfTheRange()
    {
        // expm1(709.7) = 1.65e308 and log1p(1e308) = 709.2 are finite; forming um1 * x (or log(u) * x) before the divide
        // overflowed both to infinity.
        var e = _engine.TensorExpm1(new Tensor<double>(new[] { 709.7 }, new[] { 1 })).ToArray()[0];
        var l = _engine.TensorLog1p(new Tensor<double>(new[] { 1e308 }, new[] { 1 })).ToArray()[0];
        Assert.True(Math.Abs(e - Math.Exp(709.7)) <= 1e-14 * Math.Exp(709.7), $"expm1(709.7) = {e:R}");
        Assert.True(Math.Abs(l - Math.Log(1e308)) <= 1e-14 * Math.Log(1e308), $"log1p(1e308) = {l:R}");
    }

    [Theory]
    [MemberData(nameof(Ops))]
    public void Gradient_MatchesACentralDifference(string op)
    {
        var xs = Inputs(op);
        var x = new Tensor<double>((double[])xs.Clone(), new[] { xs.Length });
        double[] g;
        using (var tape = new GradientTape<double>())
        {
            var loss = _engine.ReduceSum(Apply(op, x), null);
            g = tape.ComputeGradients(loss, new[] { x })[x].ToArray();
        }
        const double h = 1e-6;
        for (int i = 0; i < xs.Length; i++)
        {
            double numeric = op == "trunc" ? 0 : (Reference(op, xs[i] + h) - Reference(op, xs[i] - h)) / (2 * h);
            Assert.Equal(numeric, g[i], 6);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(9)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(17)]
    [InlineData(31)]
    [InlineData(33)]
    [InlineData(65537)]
    public void Exp2Log2Log10_Float_RaggedLengths_MatchScalarReference(int length)
    {
        var expData = new float[length];
        var logData = new float[length];
        for (int i = 0; i < length; i++)
        {
            expData[i] = -20.0f + (i % 41) * 1.0f + 0.137f;
            logData[i] = 0.01f + (i % 1024) * 0.75f;
        }

        var expOut = _engine.TensorExp2(new Tensor<float>(expData, new[] { length })).ToArray();
        var log2Out = _engine.TensorLog2(new Tensor<float>(logData, new[] { length })).ToArray();
        var log10Out = _engine.TensorLog10(new Tensor<float>(logData, new[] { length })).ToArray();

        Assert.Equal(length, expOut.Length);
        Assert.Equal(length, log2Out.Length);
        Assert.Equal(length, log10Out.Length);

        for (int i = 0; i < length; i++)
        {
            float expRef = (float)Math.Pow(2.0, expData[i]);
            float log2Ref = (float)(Math.Log(logData[i]) / Math.Log(2.0));
            float log10Ref = (float)Math.Log10(logData[i]);

            Assert.True(Math.Abs(expOut[i] - expRef) <= 1e-5f * Math.Max(1.0f, Math.Abs(expRef)),
                $"exp2 float mismatch at {i} (len={length}): expected {expRef:R}, got {expOut[i]:R}");
            Assert.True(Math.Abs(log2Out[i] - log2Ref) <= 1e-5f * Math.Max(1.0f, Math.Abs(log2Ref)),
                $"log2 float mismatch at {i} (len={length}): expected {log2Ref:R}, got {log2Out[i]:R}");
            Assert.True(Math.Abs(log10Out[i] - log10Ref) <= 1e-5f * Math.Max(1.0f, Math.Abs(log10Ref)),
                $"log10 float mismatch at {i} (len={length}): expected {log10Ref:R}, got {log10Out[i]:R}");
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(9)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(17)]
    [InlineData(31)]
    [InlineData(33)]
    [InlineData(65537)]
    public void Exp2Log2Log10_Double_RaggedLengths_MatchScalarReference(int length)
    {
        var expData = new double[length];
        var logData = new double[length];
        for (int i = 0; i < length; i++)
        {
            expData[i] = -50.0 + (i % 101) * 1.0 + 0.137;
            logData[i] = 0.01 + (i % 1024) * 0.75;
        }

        var expOut = _engine.TensorExp2(new Tensor<double>(expData, new[] { length })).ToArray();
        var log2Out = _engine.TensorLog2(new Tensor<double>(logData, new[] { length })).ToArray();
        var log10Out = _engine.TensorLog10(new Tensor<double>(logData, new[] { length })).ToArray();

        Assert.Equal(length, expOut.Length);
        Assert.Equal(length, log2Out.Length);
        Assert.Equal(length, log10Out.Length);

        for (int i = 0; i < length; i++)
        {
            double expRef = Math.Pow(2.0, expData[i]);
            double log2Ref = Math.Log(logData[i]) / Math.Log(2.0);
            double log10Ref = Math.Log10(logData[i]);

            Assert.True(Math.Abs(expOut[i] - expRef) <= 1e-12 * Math.Max(1.0, Math.Abs(expRef)),
                $"exp2 double mismatch at {i} (len={length}): expected {expRef:R}, got {expOut[i]:R}");
            Assert.True(Math.Abs(log2Out[i] - log2Ref) <= 1e-12 * Math.Max(1.0, Math.Abs(log2Ref)),
                $"log2 double mismatch at {i} (len={length}): expected {log2Ref:R}, got {log2Out[i]:R}");
            Assert.True(Math.Abs(log10Out[i] - log10Ref) <= 1e-12 * Math.Max(1.0, Math.Abs(log10Ref)),
                $"log10 double mismatch at {i} (len={length}): expected {log10Ref:R}, got {log10Out[i]:R}");
        }
    }

    [Fact]
    public void Exp2Log2Log10_Float_Ieee754Edges_MatchScalarReference()
    {
        float[] expEdges =
        {
            float.NaN, float.PositiveInfinity, float.NegativeInfinity,
            0.0f, -0.0f, 1.0f, -1.0f, 126.0f, 127.0f, 128.0f, 1000.0f,
            -126.0f, -127.0f, -149.0f, -200.0f, float.Epsilon, -float.Epsilon,
            0.5f, -0.5f, 3.25f, -3.25f
        };
        float[] logEdges =
        {
            float.NaN, float.PositiveInfinity, float.NegativeInfinity,
            0.0f, -0.0f, -1.0f, -100.0f, float.Epsilon, 1e-40f,
            1.1754944e-38f, 0.5f, 1.0f, 2.0f, 10.0f, 100.0f, float.MaxValue,
            0.70710678f, 1.41421356f, 3.1415927f
        };

        var expOut = _engine.TensorExp2(new Tensor<float>(expEdges, new[] { expEdges.Length })).ToArray();
        for (int i = 0; i < expEdges.Length; i++)
        {
            float expected = (float)Math.Pow(2.0, expEdges[i]);
            AssertFloatParity(expected, expOut[i], $"exp2({expEdges[i]:R})");
        }

        var log2Out = _engine.TensorLog2(new Tensor<float>(logEdges, new[] { logEdges.Length })).ToArray();
        var log10Out = _engine.TensorLog10(new Tensor<float>(logEdges, new[] { logEdges.Length })).ToArray();
        for (int i = 0; i < logEdges.Length; i++)
        {
            float expectedLog2 = (float)(Math.Log(logEdges[i]) / Math.Log(2.0));
            float expectedLog10 = (float)Math.Log10(logEdges[i]);
            AssertFloatParity(expectedLog2, log2Out[i], $"log2({logEdges[i]:R})");
            AssertFloatParity(expectedLog10, log10Out[i], $"log10({logEdges[i]:R})");
        }
    }

    [Fact]
    public void Exp2Log2Log10_Double_Ieee754Edges_MatchScalarReference()
    {
        double[] expEdges =
        {
            double.NaN, double.PositiveInfinity, double.NegativeInfinity,
            0.0, -0.0, 1.0, -1.0, 1022.0, 1023.0, 1024.0, 5000.0,
            -1022.0, -1023.0, -1074.0, -2000.0, double.Epsilon, -double.Epsilon,
            0.5, -0.5, 3.25, -3.25
        };
        double[] logEdges =
        {
            double.NaN, double.PositiveInfinity, double.NegativeInfinity,
            0.0, -0.0, -1.0, -100.0, double.Epsilon, 1e-315,
            2.2250738585072014e-308, 0.5, 1.0, 2.0, 10.0, 100.0, double.MaxValue,
            0.7071067811865476, 1.4142135623730951, Math.PI
        };

        var expOut = _engine.TensorExp2(new Tensor<double>(expEdges, new[] { expEdges.Length })).ToArray();
        for (int i = 0; i < expEdges.Length; i++)
        {
            double expected = Math.Pow(2.0, expEdges[i]);
            AssertDoubleParity(expected, expOut[i], $"exp2({expEdges[i]:R})");
        }

        var log2Out = _engine.TensorLog2(new Tensor<double>(logEdges, new[] { logEdges.Length })).ToArray();
        var log10Out = _engine.TensorLog10(new Tensor<double>(logEdges, new[] { logEdges.Length })).ToArray();
        for (int i = 0; i < logEdges.Length; i++)
        {
            double expectedLog2 = Math.Log(logEdges[i]) / Math.Log(2.0);
            double expectedLog10 = Math.Log10(logEdges[i]);
            AssertDoubleParity(expectedLog2, log2Out[i], $"log2({logEdges[i]:R})");
            AssertDoubleParity(expectedLog10, log10Out[i], $"log10({logEdges[i]:R})");
        }
    }

    private static void AssertFloatParity(float expected, float actual, string label)
    {
        if (float.IsNaN(expected))
        {
            Assert.True(float.IsNaN(actual), $"{label}: expected NaN, got {actual:R}");
            return;
        }
        if (float.IsPositiveInfinity(expected))
        {
            Assert.True(float.IsPositiveInfinity(actual), $"{label}: expected +Inf, got {actual:R}");
            return;
        }
        if (float.IsNegativeInfinity(expected))
        {
            Assert.True(float.IsNegativeInfinity(actual), $"{label}: expected -Inf, got {actual:R}");
            return;
        }
        Assert.True(Math.Abs(actual - expected) <= 1e-5f * Math.Max(1.0f, Math.Abs(expected)),
            $"{label}: expected {expected:R}, got {actual:R}");
    }

    private static void AssertDoubleParity(double expected, double actual, string label)
    {
        if (double.IsNaN(expected))
        {
            Assert.True(double.IsNaN(actual), $"{label}: expected NaN, got {actual:R}");
            return;
        }
        if (double.IsPositiveInfinity(expected))
        {
            Assert.True(double.IsPositiveInfinity(actual), $"{label}: expected +Inf, got {actual:R}");
            return;
        }
        if (double.IsNegativeInfinity(expected))
        {
            Assert.True(double.IsNegativeInfinity(actual), $"{label}: expected -Inf, got {actual:R}");
            return;
        }
        Assert.True(Math.Abs(actual - expected) <= 1e-12 * Math.Max(1.0, Math.Abs(expected)),
            $"{label}: expected {expected:R}, got {actual:R}");
    }
}
