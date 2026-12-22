#if NET8_0_OR_GREATER
using System;
using System.Runtime.Intrinsics;
using AiDotNet.Tensors.Operators;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave55Tests
{
    private static readonly float[] PositiveFloats =
    {
        1e-40f, 1e-38f, 1e-20f, 1e-6f, 0.01f, 0.1f, 0.5f, 1.0f,
        2.0f, 10.0f, 100.0f, 1000.0f, 1e6f, 1e12f, 1e24f, 1e35f
    };

    private static readonly double[] PositiveDoubles =
    {
        1e-310, 1e-307, 1e-100, 1e-12, 0.01, 0.1, 0.5, 1.0,
        2.0, 10.0, 100.0, 1000.0, 1e10, 1e50, 1e150, 1e300
    };

    private static readonly float[] SignedFloats =
    {
        -20f, -10f, -3.5f, -1.0f, -0.5f, -0.1f, -1e-4f, -1e-7f,
        0.0f, 1e-7f, 1e-4f, 0.1f, 0.5f, 1.0f, 3.5f, 20f
    };

    private static readonly double[] SignedDoubles =
    {
        -20.0, -10.0, -3.5, -1.0, -0.5, -0.1, -1e-6, -1e-12,
        0.0, 1e-12, 1e-6, 0.1, 0.5, 1.0, 3.5, 20.0
    };

    private static void AssertCloseFloat(float expected, float actual, float relTol, float absTol, string ctx)
    {
        if (float.IsNaN(expected)) { Assert.True(float.IsNaN(actual), $"{ctx}: expected NaN, got {actual}"); return; }
        if (float.IsPositiveInfinity(expected)) { Assert.True(float.IsPositiveInfinity(actual), $"{ctx}: expected +Inf, got {actual}"); return; }
        if (float.IsNegativeInfinity(expected)) { Assert.True(float.IsNegativeInfinity(actual), $"{ctx}: expected -Inf, got {actual}"); return; }
        float diff = MathF.Abs(expected - actual);
        float limit = MathF.Max(absTol, relTol * MathF.Abs(expected));
        Assert.True(diff <= limit, $"{ctx}: expected {expected:R}, got {actual:R}, diff={diff:E}, limit={limit:E}");
    }

    private static void AssertCloseDouble(double expected, double actual, double relTol, double absTol, string ctx)
    {
        if (double.IsNaN(expected)) { Assert.True(double.IsNaN(actual), $"{ctx}: expected NaN, got {actual}"); return; }
        if (double.IsPositiveInfinity(expected)) { Assert.True(double.IsPositiveInfinity(actual), $"{ctx}: expected +Inf, got {actual}"); return; }
        if (double.IsNegativeInfinity(expected)) { Assert.True(double.IsNegativeInfinity(actual), $"{ctx}: expected -Inf, got {actual}"); return; }
        double diff = Math.Abs(expected - actual);
        double limit = Math.Max(absTol, relTol * Math.Abs(expected));
        Assert.True(diff <= limit, $"{ctx}: expected {expected:R}, got {actual:R}, diff={diff:E}, limit={limit:E}");
    }

    [Fact]
    public void Log10Operator_SimdFloatAndDouble_MatchesScalarAndEdgeCases()
    {
        var opF = new Log10OperatorFloat();
        for (int i = 0; i < PositiveFloats.Length; i += 8)
        {
            var v = Vector256.Create(PositiveFloats, i);
            var r = opF.Invoke(v);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat(opF.Invoke(v.GetElement(j)), r.GetElement(j), 2e-6f, 1e-6f, $"Log10F256[{i + j}]");
        }
        var r512F = opF.Invoke(Vector512.Create(PositiveFloats, 0));
        for (int j = 0; j < 16; j++)
            AssertCloseFloat(opF.Invoke(PositiveFloats[j]), r512F.GetElement(j), 2e-6f, 1e-6f, $"Log10F512[{j}]");
        var edgeF = opF.Invoke(Vector128.Create(0.0f, -1.0f, float.PositiveInfinity, float.NaN));
        Assert.True(float.IsNegativeInfinity(edgeF.GetElement(0)));
        Assert.True(float.IsNaN(edgeF.GetElement(1)));
        Assert.True(float.IsPositiveInfinity(edgeF.GetElement(2)));
        Assert.True(float.IsNaN(edgeF.GetElement(3)));

        var opD = new Log10OperatorDouble();
        for (int i = 0; i < PositiveDoubles.Length; i += 4)
        {
            var v = Vector256.Create(PositiveDoubles, i);
            var r = opD.Invoke(v);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(opD.Invoke(v.GetElement(j)), r.GetElement(j), 1e-13, 1e-14, $"Log10D256[{i + j}]");
        }
        var r512D = opD.Invoke(Vector512.Create(PositiveDoubles, 0));
        for (int j = 0; j < 8; j++)
            AssertCloseDouble(opD.Invoke(PositiveDoubles[j]), r512D.GetElement(j), 1e-13, 1e-14, $"Log10D512[{j}]");
        var edgeD = opD.Invoke(Vector256.Create(0.0, -1.0, double.PositiveInfinity, double.NaN));
        Assert.True(double.IsNegativeInfinity(edgeD.GetElement(0)));
        Assert.True(double.IsNaN(edgeD.GetElement(1)));
        Assert.True(double.IsPositiveInfinity(edgeD.GetElement(2)));
        Assert.True(double.IsNaN(edgeD.GetElement(3)));
    }

    [Fact]
    public void ExpM1Operator_SimdFloatAndDouble_MatchesScalarAndSmallXPrecision()
    {
        var opF = new ExpM1OperatorFloat();
        for (int i = 0; i < SignedFloats.Length; i += 8)
        {
            var v = Vector256.Create(SignedFloats, i);
            var r = opF.Invoke(v);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat((float)double.ExpM1(v.GetElement(j)), r.GetElement(j), 2e-6f, 1e-37f, $"ExpM1F256[{i + j}]");
        }
        var r512F = opF.Invoke(Vector512.Create(SignedFloats, 0));
        for (int j = 0; j < 16; j++)
            AssertCloseFloat((float)double.ExpM1(SignedFloats[j]), r512F.GetElement(j), 2e-6f, 1e-37f, $"ExpM1F512[{j}]");
        var edgeF = opF.Invoke(Vector128.Create(float.NaN, 100f, -100f, 1e-7f));
        Assert.True(float.IsNaN(edgeF.GetElement(0)));
        Assert.True(float.IsPositiveInfinity(edgeF.GetElement(1)));
        Assert.Equal(-1.0f, edgeF.GetElement(2));
        AssertCloseFloat((float)double.ExpM1(1e-7f), edgeF.GetElement(3), 1e-6f, 1e-12f, "ExpM1F(1e-7)");

        var opD = new ExpM1OperatorDouble();
        for (int i = 0; i < SignedDoubles.Length; i += 4)
        {
            var v = Vector256.Create(SignedDoubles, i);
            var r = opD.Invoke(v);
            for (int j = 0; j < 4; j++)
            {
                double xv = v.GetElement(j);
                double expected = Math.Abs(xv) < 1e-4 ? xv + 0.5 * xv * xv + (xv * xv * xv) / 6.0 : opD.Invoke(xv);
                AssertCloseDouble(expected, r.GetElement(j), 1e-13, 1e-300, $"ExpM1D256[{i + j}]");
            }
        }
        var edgeD = opD.Invoke(Vector256.Create(double.NaN, 800.0, -100.0, 1e-14));
        Assert.True(double.IsNaN(edgeD.GetElement(0)));
        Assert.True(double.IsPositiveInfinity(edgeD.GetElement(1)));
        Assert.Equal(-1.0, edgeD.GetElement(2));
        AssertCloseDouble(1e-14 + 0.5e-28, edgeD.GetElement(3), 1e-13, 1e-26, "ExpM1D(1e-14)");
    }

    [Fact]
    public void Log1POperator_SimdFloatAndDouble_MatchesScalarAndSmallXPrecision()
    {
        float[] lpF = { -0.999f, -0.5f, -0.2f, -1e-4f, -1e-7f, 0.0f, 1e-7f, 1e-4f, 0.1f, 0.25f, 0.5f, 1.0f, 10.0f, 100.0f, 1e6f, 1e20f };
        var opF = new Log1POperatorFloat();
        for (int i = 0; i < lpF.Length; i += 8)
        {
            var v = Vector256.Create(lpF, i);
            var r = opF.Invoke(v);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat((float)double.LogP1(v.GetElement(j)), r.GetElement(j), 2e-6f, 1e-12f, $"Log1PF256[{i + j}]");
        }
        var edgeF = opF.Invoke(Vector128.Create(-1.0f, -2.0f, float.PositiveInfinity, float.NaN));
        Assert.True(float.IsNegativeInfinity(edgeF.GetElement(0)));
        Assert.True(float.IsNaN(edgeF.GetElement(1)));
        Assert.True(float.IsPositiveInfinity(edgeF.GetElement(2)));
        Assert.True(float.IsNaN(edgeF.GetElement(3)));

        double[] lpD = { -0.9999, -0.5, -0.2, -1e-6, -1e-14, 0.0, 1e-14, 1e-6, 0.1, 0.25, 0.5, 1.0, 10.0, 100.0, 1e10, 1e100 };
        var opD = new Log1POperatorDouble();
        for (int i = 0; i < lpD.Length; i += 4)
        {
            var v = Vector256.Create(lpD, i);
            var r = opD.Invoke(v);
            for (int j = 0; j < 4; j++)
            {
                double xv = v.GetElement(j);
                double expected = Math.Abs(xv) < 1e-4 ? xv - 0.5 * xv * xv + (xv * xv * xv) / 3.0 : opD.Invoke(xv);
                AssertCloseDouble(expected, r.GetElement(j), 1e-13, 1e-26, $"Log1PD256[{i + j}]");
            }
        }
        var edgeD = opD.Invoke(Vector256.Create(-1.0, -2.0, double.PositiveInfinity, double.NaN));
        Assert.True(double.IsNegativeInfinity(edgeD.GetElement(0)));
        Assert.True(double.IsNaN(edgeD.GetElement(1)));
        Assert.True(double.IsPositiveInfinity(edgeD.GetElement(2)));
        Assert.True(double.IsNaN(edgeD.GetElement(3)));
    }

    [Fact]
    public void SinhAndCoshOperators_SimdFloatAndDouble_MatchScalarAndEdgeCases()
    {
        var sinhF = new SinhOperatorFloat();
        var coshF = new CoshOperatorFloat();
        for (int i = 0; i < SignedFloats.Length; i += 8)
        {
            var v = Vector256.Create(SignedFloats, i);
            var rs = sinhF.Invoke(v);
            var rc = coshF.Invoke(v);
            for (int j = 0; j < 8; j++)
            {
                AssertCloseFloat(sinhF.Invoke(v.GetElement(j)), rs.GetElement(j), 2e-6f, 1e-37f, $"SinhF256[{i + j}]");
                AssertCloseFloat(coshF.Invoke(v.GetElement(j)), rc.GetElement(j), 2e-6f, 1e-6f, $"CoshF256[{i + j}]");
            }
        }
        var edgeSF = sinhF.Invoke(Vector128.Create(float.NaN, 100f, -100f, 0.0f));
        Assert.True(float.IsNaN(edgeSF.GetElement(0)));
        Assert.True(float.IsPositiveInfinity(edgeSF.GetElement(1)));
        Assert.True(float.IsNegativeInfinity(edgeSF.GetElement(2)));
        Assert.Equal(0.0f, edgeSF.GetElement(3));

        var edgeCF = coshF.Invoke(Vector128.Create(float.NaN, 100f, -100f, 0.0f));
        Assert.True(float.IsNaN(edgeCF.GetElement(0)));
        Assert.True(float.IsPositiveInfinity(edgeCF.GetElement(1)));
        Assert.True(float.IsPositiveInfinity(edgeCF.GetElement(2)));
        AssertCloseFloat(1.0f, edgeCF.GetElement(3), 1e-6f, 1e-6f, "CoshF(0)");

        // Verify finite inputs just below float overflow boundary do not spuriously return +Inf/-Inf
        var nearMaxF = Vector128.Create(89.415986f, -89.415986f, 89.0f, -89.0f);
        var nearMaxC128 = coshF.Invoke(nearMaxF);
        var nearMaxS128 = sinhF.Invoke(nearMaxF);
        for (int j = 0; j < 4; j++)
        {
            float xv = nearMaxF.GetElement(j);
            Assert.True(float.IsFinite(nearMaxC128.GetElement(j)), $"CoshF128({xv}) should be finite");
            AssertCloseFloat(MathF.Cosh(xv), nearMaxC128.GetElement(j), 5e-6f, 0f, $"CoshF128({xv})");
            Assert.True(float.IsFinite(nearMaxS128.GetElement(j)), $"SinhF128({xv}) should be finite");
            AssertCloseFloat(MathF.Sinh(xv), nearMaxS128.GetElement(j), 5e-6f, 0f, $"SinhF128({xv})");
        }
        var nearMaxF256 = Vector256.Create(89.415986f, -89.415986f, 89.0f, -89.0f, 89.415986f, -89.415986f, 89.0f, -89.0f);
        var nearMaxC256 = coshF.Invoke(nearMaxF256);
        var nearMaxS256 = sinhF.Invoke(nearMaxF256);
        for (int j = 0; j < 8; j++)
        {
            float xv = nearMaxF256.GetElement(j);
            Assert.True(float.IsFinite(nearMaxC256.GetElement(j)), $"CoshF256({xv}) should be finite");
            AssertCloseFloat(MathF.Cosh(xv), nearMaxC256.GetElement(j), 5e-6f, 0f, $"CoshF256({xv})");
            Assert.True(float.IsFinite(nearMaxS256.GetElement(j)), $"SinhF256({xv}) should be finite");
            AssertCloseFloat(MathF.Sinh(xv), nearMaxS256.GetElement(j), 5e-6f, 0f, $"SinhF256({xv})");
        }

        var sinhD = new SinhOperatorDouble();
        var coshD = new CoshOperatorDouble();
        for (int i = 0; i < SignedDoubles.Length; i += 4)
        {
            var v = Vector256.Create(SignedDoubles, i);
            var rs = sinhD.Invoke(v);
            var rc = coshD.Invoke(v);
            for (int j = 0; j < 4; j++)
            {
                AssertCloseDouble(sinhD.Invoke(v.GetElement(j)), rs.GetElement(j), 1e-13, 1e-300, $"SinhD256[{i + j}]");
                AssertCloseDouble(coshD.Invoke(v.GetElement(j)), rc.GetElement(j), 1e-13, 1e-14, $"CoshD256[{i + j}]");
            }
        }
        var edgeSD = sinhD.Invoke(Vector256.Create(double.NaN, 800.0, -800.0, 0.0));
        Assert.True(double.IsNaN(edgeSD.GetElement(0)));
        Assert.True(double.IsPositiveInfinity(edgeSD.GetElement(1)));
        Assert.True(double.IsNegativeInfinity(edgeSD.GetElement(2)));
        Assert.Equal(0.0, edgeSD.GetElement(3));
    }

    [Fact]
    public void TanOperator_SimdFloatAndDouble_MatchesScalarAcrossQuadrantsAndEdgeCases()
    {
        float[] tanF = { -10.0f, -3.0f, -2.0f, -1.0f, -0.5f, -0.1f, -1e-5f, 0.0f, 1e-5f, 0.1f, 0.5f, 0.78539816f, 1.0f, 2.0f, 3.0f, 10.0f };
        var opF = new TanOperatorFloat();
        for (int i = 0; i < tanF.Length; i += 8)
        {
            var v = Vector256.Create(tanF, i);
            var r = opF.Invoke(v);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat(opF.Invoke(v.GetElement(j)), r.GetElement(j), 5e-6f, 5e-6f, $"TanF256[{i + j}]");
        }
        var edgeF = opF.Invoke(Vector128.Create(float.NaN, float.PositiveInfinity, float.NegativeInfinity, 0.0f));
        Assert.True(float.IsNaN(edgeF.GetElement(0)));
        Assert.True(float.IsNaN(edgeF.GetElement(1)));
        Assert.True(float.IsNaN(edgeF.GetElement(2)));
        Assert.Equal(0.0f, edgeF.GetElement(3));

        double[] tanD = { -10.0, -3.0, -2.0, -1.0, -0.5, -0.1, -1e-8, 0.0, 1e-8, 0.1, 0.5, 0.7853981633974483, 1.0, 2.0, 3.0, 10.0 };
        var opD = new TanOperatorDouble();
        for (int i = 0; i < tanD.Length; i += 4)
        {
            var v = Vector256.Create(tanD, i);
            var r = opD.Invoke(v);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(opD.Invoke(v.GetElement(j)), r.GetElement(j), 1e-12, 1e-13, $"TanD256[{i + j}]");
        }
        var edgeD = opD.Invoke(Vector256.Create(double.NaN, double.PositiveInfinity, double.NegativeInfinity, 0.0));
        Assert.True(double.IsNaN(edgeD.GetElement(0)));
        Assert.True(double.IsNaN(edgeD.GetElement(1)));
        Assert.True(double.IsNaN(edgeD.GetElement(2)));
        Assert.Equal(0.0, edgeD.GetElement(3));
    }
}
#endif
