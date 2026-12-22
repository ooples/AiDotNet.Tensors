#if NET8_0_OR_GREATER
using System;
using System.Runtime.Intrinsics;
using AiDotNet.Tensors.Operators;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave54Tests
{
    private static readonly float[] FloatInputs =
    {
        -100f, -88.7f, -20f, -10f, -3.5f, -1.0f, -0.5f, -1e-4f, -1e-7f, -0.0f,
        0.0f, 1e-7f, 1e-4f, 0.5f, 1.0f, 3.5f, 10f, 20f, 88.0f, 100f
    };

    private static readonly double[] DoubleInputs =
    {
        -800.0, -709.0, -20.0, -10.0, -3.5, -1.0, -0.5, -1e-6, -1e-12, -0.0,
        0.0, 1e-12, 1e-6, 0.5, 1.0, 3.5, 10.0, 20.0, 709.0, 800.0
    };

    private static readonly float[] PositiveFloatInputs =
    {
        1e-40f, 1e-38f, 1e-20f, 1e-6f, 0.01f, 0.25f, 0.5f, 0.70710678f,
        1.0f, 1.41421356f, 2.0f, 2.7182818f, 10.0f, 100.0f, 1e10f, 1e30f
    };

    private static readonly double[] PositiveDoubleInputs =
    {
        1e-310, 1e-307, 1e-100, 1e-12, 0.01, 0.25, 0.5, 0.7071067811865476,
        1.0, 1.4142135623730951, 2.0, 2.718281828459045, 10.0, 100.0, 1e50, 1e200
    };

    private static void AssertCloseFloat(float expected, float actual, float relTol, float absTol, string ctx)
    {
        if (float.IsNaN(expected))
        {
            Assert.True(float.IsNaN(actual), $"{ctx}: expected NaN, got {actual}");
            return;
        }
        if (float.IsPositiveInfinity(expected))
        {
            Assert.True(float.IsPositiveInfinity(actual), $"{ctx}: expected +Inf, got {actual}");
            return;
        }
        if (float.IsNegativeInfinity(expected))
        {
            Assert.True(float.IsNegativeInfinity(actual), $"{ctx}: expected -Inf, got {actual}");
            return;
        }
        float diff = MathF.Abs(expected - actual);
        float limit = MathF.Max(absTol, relTol * MathF.Abs(expected));
        Assert.True(diff <= limit, $"{ctx}: expected {expected:R}, got {actual:R}, diff={diff:E}, limit={limit:E}");
    }

    private static void AssertCloseDouble(double expected, double actual, double relTol, double absTol, string ctx)
    {
        if (double.IsNaN(expected))
        {
            Assert.True(double.IsNaN(actual), $"{ctx}: expected NaN, got {actual}");
            return;
        }
        if (double.IsPositiveInfinity(expected))
        {
            Assert.True(double.IsPositiveInfinity(actual), $"{ctx}: expected +Inf, got {actual}");
            return;
        }
        if (double.IsNegativeInfinity(expected))
        {
            Assert.True(double.IsNegativeInfinity(actual), $"{ctx}: expected -Inf, got {actual}");
            return;
        }
        double diff = Math.Abs(expected - actual);
        double limit = Math.Max(absTol, relTol * Math.Abs(expected));
        Assert.True(diff <= limit, $"{ctx}: expected {expected:R}, got {actual:R}, diff={diff:E}, limit={limit:E}");
    }

    [Fact]
    public void ExpOperator_SimdFloatAndDouble_MatchesScalarAcrossWidthsAndEdgeCases()
    {
        var opF = new ExpOperatorFloat();
        for (int i = 0; i + 4 <= FloatInputs.Length; i += 4)
        {
            var v128 = Vector128.Create(FloatInputs[i], FloatInputs[i + 1], FloatInputs[i + 2], FloatInputs[i + 3]);
            var r128 = opF.Invoke(v128);
            for (int j = 0; j < 4; j++)
                AssertCloseFloat(opF.Invoke(v128.GetElement(j)), r128.GetElement(j), 2e-6f, 1e-37f, $"ExpF128[{i + j}]");
        }
        for (int i = 0; i + 8 <= FloatInputs.Length; i += 8)
        {
            var v256 = Vector256.Create(FloatInputs, i);
            var r256 = opF.Invoke(v256);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat(opF.Invoke(v256.GetElement(j)), r256.GetElement(j), 2e-6f, 1e-37f, $"ExpF256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(FloatInputs, 0);
            var r512 = opF.Invoke(v512);
            for (int j = 0; j < 16; j++)
                AssertCloseFloat(opF.Invoke(v512.GetElement(j)), r512.GetElement(j), 2e-6f, 1e-37f, $"ExpF512[{j}]");
        }
        var edgeF = Vector128.Create(float.NaN, float.PositiveInfinity, float.NegativeInfinity, 0.0f);
        var edgeFR = opF.Invoke(edgeF);
        Assert.True(float.IsNaN(edgeFR.GetElement(0)));
        Assert.True(float.IsPositiveInfinity(edgeFR.GetElement(1)));
        Assert.Equal(0.0f, edgeFR.GetElement(2));
        AssertCloseFloat(1.0f, edgeFR.GetElement(3), 1e-6f, 1e-6f, "ExpF(0)");

        var opD = new ExpOperatorDouble();
        for (int i = 0; i + 2 <= DoubleInputs.Length; i += 2)
        {
            var v128 = Vector128.Create(DoubleInputs[i], DoubleInputs[i + 1]);
            var r128 = opD.Invoke(v128);
            for (int j = 0; j < 2; j++)
                AssertCloseDouble(opD.Invoke(v128.GetElement(j)), r128.GetElement(j), 1e-13, 1e-307, $"ExpD128[{i + j}]");
        }
        for (int i = 0; i + 4 <= DoubleInputs.Length; i += 4)
        {
            var v256 = Vector256.Create(DoubleInputs, i);
            var r256 = opD.Invoke(v256);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(opD.Invoke(v256.GetElement(j)), r256.GetElement(j), 1e-13, 1e-307, $"ExpD256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(DoubleInputs, 0);
            var r512 = opD.Invoke(v512);
            for (int j = 0; j < 8; j++)
                AssertCloseDouble(opD.Invoke(v512.GetElement(j)), r512.GetElement(j), 1e-13, 1e-307, $"ExpD512[{j}]");
        }
        var edgeD = Vector256.Create(double.NaN, double.PositiveInfinity, double.NegativeInfinity, 0.0);
        var edgeDR = opD.Invoke(edgeD);
        Assert.True(double.IsNaN(edgeDR.GetElement(0)));
        Assert.True(double.IsPositiveInfinity(edgeDR.GetElement(1)));
        Assert.Equal(0.0, edgeDR.GetElement(2));
        AssertCloseDouble(1.0, edgeDR.GetElement(3), 1e-14, 1e-14, "ExpD(0)");
    }

    [Fact]
    public void Exp2Operator_SimdFloatAndDouble_MatchesScalarAcrossWidthsAndEdgeCases()
    {
        var opF = new Exp2OperatorFloat();
        for (int i = 0; i + 4 <= FloatInputs.Length; i += 4)
        {
            var v128 = Vector128.Create(FloatInputs[i], FloatInputs[i + 1], FloatInputs[i + 2], FloatInputs[i + 3]);
            var r128 = opF.Invoke(v128);
            for (int j = 0; j < 4; j++)
                AssertCloseFloat(opF.Invoke(v128.GetElement(j)), r128.GetElement(j), 2e-6f, 1e-37f, $"Exp2F128[{i + j}]");
        }
        for (int i = 0; i + 8 <= FloatInputs.Length; i += 8)
        {
            var v256 = Vector256.Create(FloatInputs, i);
            var r256 = opF.Invoke(v256);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat(opF.Invoke(v256.GetElement(j)), r256.GetElement(j), 2e-6f, 1e-37f, $"Exp2F256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(FloatInputs, 0);
            var r512 = opF.Invoke(v512);
            for (int j = 0; j < 16; j++)
                AssertCloseFloat(opF.Invoke(v512.GetElement(j)), r512.GetElement(j), 2e-6f, 1e-37f, $"Exp2F512[{j}]");
        }
        var edgeF = Vector128.Create(float.NaN, float.PositiveInfinity, float.NegativeInfinity, 3.0f);
        var edgeFR = opF.Invoke(edgeF);
        Assert.True(float.IsNaN(edgeFR.GetElement(0)));
        Assert.True(float.IsPositiveInfinity(edgeFR.GetElement(1)));
        Assert.Equal(0.0f, edgeFR.GetElement(2));
        AssertCloseFloat(8.0f, edgeFR.GetElement(3), 1e-6f, 1e-6f, "Exp2F(3)");

        var opD = new Exp2OperatorDouble();
        for (int i = 0; i + 4 <= DoubleInputs.Length; i += 4)
        {
            var v256 = Vector256.Create(DoubleInputs, i);
            var r256 = opD.Invoke(v256);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(opD.Invoke(v256.GetElement(j)), r256.GetElement(j), 1e-13, 1e-307, $"Exp2D256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(DoubleInputs, 0);
            var r512 = opD.Invoke(v512);
            for (int j = 0; j < 8; j++)
                AssertCloseDouble(opD.Invoke(v512.GetElement(j)), r512.GetElement(j), 1e-13, 1e-307, $"Exp2D512[{j}]");
        }
        var edgeD = Vector256.Create(double.NaN, double.PositiveInfinity, double.NegativeInfinity, 10.0);
        var edgeDR = opD.Invoke(edgeD);
        Assert.True(double.IsNaN(edgeDR.GetElement(0)));
        Assert.True(double.IsPositiveInfinity(edgeDR.GetElement(1)));
        Assert.Equal(0.0, edgeDR.GetElement(2));
        AssertCloseDouble(1024.0, edgeDR.GetElement(3), 1e-14, 1e-14, "Exp2D(10)");
    }

    [Fact]
    public void Exp10Operator_SimdFloatAndDouble_MatchesScalarAcrossWidthsAndEdgeCases()
    {
        float[] exp10F = { -40f, -35f, -10f, -2f, -0.5f, 0f, 0.5f, 1f, 2f, 5f, 10f, 20f, 35f, 38f, 40f, -0f };
        var opF = new Exp10OperatorFloat();
        for (int i = 0; i + 4 <= exp10F.Length; i += 4)
        {
            var v128 = Vector128.Create(exp10F[i], exp10F[i + 1], exp10F[i + 2], exp10F[i + 3]);
            var r128 = opF.Invoke(v128);
            for (int j = 0; j < 4; j++)
                AssertCloseFloat(opF.Invoke(v128.GetElement(j)), r128.GetElement(j), 5e-6f, 1e-37f, $"Exp10F128[{i + j}]");
        }
        for (int i = 0; i + 8 <= exp10F.Length; i += 8)
        {
            var v256 = Vector256.Create(exp10F, i);
            var r256 = opF.Invoke(v256);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat(opF.Invoke(v256.GetElement(j)), r256.GetElement(j), 5e-6f, 1e-37f, $"Exp10F256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(exp10F, 0);
            var r512 = opF.Invoke(v512);
            for (int j = 0; j < 16; j++)
                AssertCloseFloat(opF.Invoke(v512.GetElement(j)), r512.GetElement(j), 5e-6f, 1e-37f, $"Exp10F512[{j}]");
        }

        double[] exp10D = { -310.0, -200.0, -10.0, -0.5, 0.0, 0.5, 2.0, 10.0, 100.0, 200.0, 300.0, 310.0 };
        var opD = new Exp10OperatorDouble();
        for (int i = 0; i + 4 <= exp10D.Length; i += 4)
        {
            var v256 = Vector256.Create(exp10D, i);
            var r256 = opD.Invoke(v256);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(opD.Invoke(v256.GetElement(j)), r256.GetElement(j), 1e-12, 1e-307, $"Exp10D256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(exp10D, 0);
            var r512 = opD.Invoke(v512);
            for (int j = 0; j < 8; j++)
                AssertCloseDouble(opD.Invoke(v512.GetElement(j)), r512.GetElement(j), 1e-12, 1e-307, $"Exp10D512[{j}]");
        }
    }

    [Fact]
    public void LogOperator_SimdFloatAndDouble_MatchesScalarAcrossWidthsAndEdgeCases()
    {
        var opF = new LogOperatorFloat();
        for (int i = 0; i + 4 <= PositiveFloatInputs.Length; i += 4)
        {
            var v128 = Vector128.Create(PositiveFloatInputs[i], PositiveFloatInputs[i + 1], PositiveFloatInputs[i + 2], PositiveFloatInputs[i + 3]);
            var r128 = opF.Invoke(v128);
            for (int j = 0; j < 4; j++)
                AssertCloseFloat(opF.Invoke(v128.GetElement(j)), r128.GetElement(j), 2e-6f, 1e-6f, $"LogF128[{i + j}]");
        }
        for (int i = 0; i + 8 <= PositiveFloatInputs.Length; i += 8)
        {
            var v256 = Vector256.Create(PositiveFloatInputs, i);
            var r256 = opF.Invoke(v256);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat(opF.Invoke(v256.GetElement(j)), r256.GetElement(j), 2e-6f, 1e-6f, $"LogF256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(PositiveFloatInputs, 0);
            var r512 = opF.Invoke(v512);
            for (int j = 0; j < 16; j++)
                AssertCloseFloat(opF.Invoke(v512.GetElement(j)), r512.GetElement(j), 2e-6f, 1e-6f, $"LogF512[{j}]");
        }
        var edgeF = Vector128.Create(0.0f, -1.0f, float.PositiveInfinity, float.NaN);
        var edgeFR = opF.Invoke(edgeF);
        Assert.True(float.IsNegativeInfinity(edgeFR.GetElement(0)));
        Assert.True(float.IsNaN(edgeFR.GetElement(1)));
        Assert.True(float.IsPositiveInfinity(edgeFR.GetElement(2)));
        Assert.True(float.IsNaN(edgeFR.GetElement(3)));

        var opD = new LogOperatorDouble();
        for (int i = 0; i + 2 <= PositiveDoubleInputs.Length; i += 2)
        {
            var v128 = Vector128.Create(PositiveDoubleInputs[i], PositiveDoubleInputs[i + 1]);
            var r128 = opD.Invoke(v128);
            for (int j = 0; j < 2; j++)
                AssertCloseDouble(opD.Invoke(v128.GetElement(j)), r128.GetElement(j), 1e-13, 1e-14, $"LogD128[{i + j}]");
        }
        for (int i = 0; i + 4 <= PositiveDoubleInputs.Length; i += 4)
        {
            var v256 = Vector256.Create(PositiveDoubleInputs, i);
            var r256 = opD.Invoke(v256);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(opD.Invoke(v256.GetElement(j)), r256.GetElement(j), 1e-13, 1e-14, $"LogD256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(PositiveDoubleInputs, 0);
            var r512 = opD.Invoke(v512);
            for (int j = 0; j < 8; j++)
                AssertCloseDouble(opD.Invoke(v512.GetElement(j)), r512.GetElement(j), 1e-13, 1e-14, $"LogD512[{j}]");
        }
        var edgeD = Vector256.Create(0.0, -1.0, double.PositiveInfinity, double.NaN);
        var edgeDR = opD.Invoke(edgeD);
        Assert.True(double.IsNegativeInfinity(edgeDR.GetElement(0)));
        Assert.True(double.IsNaN(edgeDR.GetElement(1)));
        Assert.True(double.IsPositiveInfinity(edgeDR.GetElement(2)));
        Assert.True(double.IsNaN(edgeDR.GetElement(3)));
    }

    [Fact]
    public void Log2Operator_SimdFloatAndDouble_MatchesScalarAcrossWidthsAndEdgeCases()
    {
        var opF = new Log2OperatorFloat();
        for (int i = 0; i + 4 <= PositiveFloatInputs.Length; i += 4)
        {
            var v128 = Vector128.Create(PositiveFloatInputs[i], PositiveFloatInputs[i + 1], PositiveFloatInputs[i + 2], PositiveFloatInputs[i + 3]);
            var r128 = opF.Invoke(v128);
            for (int j = 0; j < 4; j++)
                AssertCloseFloat(opF.Invoke(v128.GetElement(j)), r128.GetElement(j), 2e-6f, 1e-6f, $"Log2F128[{i + j}]");
        }
        for (int i = 0; i + 8 <= PositiveFloatInputs.Length; i += 8)
        {
            var v256 = Vector256.Create(PositiveFloatInputs, i);
            var r256 = opF.Invoke(v256);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat(opF.Invoke(v256.GetElement(j)), r256.GetElement(j), 2e-6f, 1e-6f, $"Log2F256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(PositiveFloatInputs, 0);
            var r512 = opF.Invoke(v512);
            for (int j = 0; j < 16; j++)
                AssertCloseFloat(opF.Invoke(v512.GetElement(j)), r512.GetElement(j), 2e-6f, 1e-6f, $"Log2F512[{j}]");
        }
        var edgeF = Vector128.Create(0.0f, -2.0f, float.PositiveInfinity, 8.0f);
        var edgeFR = opF.Invoke(edgeF);
        Assert.True(float.IsNegativeInfinity(edgeFR.GetElement(0)));
        Assert.True(float.IsNaN(edgeFR.GetElement(1)));
        Assert.True(float.IsPositiveInfinity(edgeFR.GetElement(2)));
        AssertCloseFloat(3.0f, edgeFR.GetElement(3), 1e-6f, 1e-6f, "Log2F(8)");

        var opD = new Log2OperatorDouble();
        for (int i = 0; i + 4 <= PositiveDoubleInputs.Length; i += 4)
        {
            var v256 = Vector256.Create(PositiveDoubleInputs, i);
            var r256 = opD.Invoke(v256);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(opD.Invoke(v256.GetElement(j)), r256.GetElement(j), 1e-13, 1e-14, $"Log2D256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(PositiveDoubleInputs, 0);
            var r512 = opD.Invoke(v512);
            for (int j = 0; j < 8; j++)
                AssertCloseDouble(opD.Invoke(v512.GetElement(j)), r512.GetElement(j), 1e-13, 1e-14, $"Log2D512[{j}]");
        }
        var edgeD = Vector256.Create(0.0, -2.0, double.PositiveInfinity, 1024.0);
        var edgeDR = opD.Invoke(edgeD);
        Assert.True(double.IsNegativeInfinity(edgeDR.GetElement(0)));
        Assert.True(double.IsNaN(edgeDR.GetElement(1)));
        Assert.True(double.IsPositiveInfinity(edgeDR.GetElement(2)));
        AssertCloseDouble(10.0, edgeDR.GetElement(3), 1e-14, 1e-14, "Log2D(1024)");
    }

    [Fact]
    public void TanhOperator_SimdFloatAndDouble_MatchesScalarAcrossWidthsAndEdgeCases()
    {
        var opF = new TanhOperatorFloat();
        for (int i = 0; i + 4 <= FloatInputs.Length; i += 4)
        {
            var v128 = Vector128.Create(FloatInputs[i], FloatInputs[i + 1], FloatInputs[i + 2], FloatInputs[i + 3]);
            var r128 = opF.Invoke(v128);
            for (int j = 0; j < 4; j++)
                AssertCloseFloat(opF.Invoke(v128.GetElement(j)), r128.GetElement(j), 2e-6f, 2e-6f, $"TanhF128[{i + j}]");
        }
        for (int i = 0; i + 8 <= FloatInputs.Length; i += 8)
        {
            var v256 = Vector256.Create(FloatInputs, i);
            var r256 = opF.Invoke(v256);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat(opF.Invoke(v256.GetElement(j)), r256.GetElement(j), 2e-6f, 2e-6f, $"TanhF256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(FloatInputs, 0);
            var r512 = opF.Invoke(v512);
            for (int j = 0; j < 16; j++)
                AssertCloseFloat(opF.Invoke(v512.GetElement(j)), r512.GetElement(j), 2e-6f, 2e-6f, $"TanhF512[{j}]");
        }
        var edgeF = Vector128.Create(float.NaN, float.PositiveInfinity, float.NegativeInfinity, 0.0f);
        var edgeFR = opF.Invoke(edgeF);
        Assert.True(float.IsNaN(edgeFR.GetElement(0)));
        Assert.Equal(1.0f, edgeFR.GetElement(1));
        Assert.Equal(-1.0f, edgeFR.GetElement(2));
        Assert.Equal(0.0f, edgeFR.GetElement(3));

        var opD = new TanhOperatorDouble();
        for (int i = 0; i + 2 <= DoubleInputs.Length; i += 2)
        {
            var v128 = Vector128.Create(DoubleInputs[i], DoubleInputs[i + 1]);
            var r128 = opD.Invoke(v128);
            for (int j = 0; j < 2; j++)
                AssertCloseDouble(opD.Invoke(v128.GetElement(j)), r128.GetElement(j), 1e-13, 1e-13, $"TanhD128[{i + j}]");
        }
        for (int i = 0; i + 4 <= DoubleInputs.Length; i += 4)
        {
            var v256 = Vector256.Create(DoubleInputs, i);
            var r256 = opD.Invoke(v256);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(opD.Invoke(v256.GetElement(j)), r256.GetElement(j), 1e-13, 1e-13, $"TanhD256[{i + j}]");
        }
        {
            var v512 = Vector512.Create(DoubleInputs, 0);
            var r512 = opD.Invoke(v512);
            for (int j = 0; j < 8; j++)
                AssertCloseDouble(opD.Invoke(v512.GetElement(j)), r512.GetElement(j), 1e-13, 1e-13, $"TanhD512[{j}]");
        }
        var edgeD = Vector256.Create(double.NaN, double.PositiveInfinity, double.NegativeInfinity, 0.0);
        var edgeDR = opD.Invoke(edgeD);
        Assert.True(double.IsNaN(edgeDR.GetElement(0)));
        Assert.Equal(1.0, edgeDR.GetElement(1));
        Assert.Equal(-1.0, edgeDR.GetElement(2));
        Assert.Equal(0.0, edgeDR.GetElement(3));
    }
}
#endif
