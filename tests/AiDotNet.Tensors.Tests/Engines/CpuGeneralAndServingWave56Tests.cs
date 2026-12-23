#if NET8_0_OR_GREATER
using System;
using System.Runtime.Intrinsics;
using AiDotNet.Tensors.Operators;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave56Tests
{
    private static readonly float[] UnitFloats =
    {
        -1.0f, -0.999f, -0.8f, -0.70710678f, -0.5f, -0.25f, -0.05f, -1e-6f,
        0.0f, 1e-6f, 0.05f, 0.25f, 0.5f, 0.70710678f, 0.8f, 1.0f
    };

    private static readonly double[] UnitDoubles =
    {
        -1.0, -0.9999, -0.8, -0.7071067811865476, -0.5, -0.25, -0.05, -1e-9,
        0.0, 1e-9, 0.05, 0.25, 0.5, 0.7071067811865476, 0.8, 1.0
    };

    private static readonly float[] SignedFloats =
    {
        -1e5f, -100f, -5.0f, -2.5f, -1.0f, -0.5f, -0.1f, -1e-6f,
        0.0f, 1e-6f, 0.1f, 0.5f, 1.0f, 2.5f, 100f, 1e5f
    };

    private static readonly double[] SignedDoubles =
    {
        -1e10, -100.0, -5.0, -2.5, -1.0, -0.5, -0.25, -0.249, -0.1, -1e-9,
        0.0, 1e-9, 0.1, 0.249, 0.25, 0.5, 1.0, 2.5, 100.0, 1e10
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
    public void AtanOperator_SimdFloatAndDouble_MatchesScalarAndEdgeCases()
    {
        var opF = new AtanOperatorFloat();
        for (int i = 0; i < SignedFloats.Length; i += 8)
        {
            var v = Vector256.Create(SignedFloats, i);
            var r = opF.Invoke(v);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat(opF.Invoke(v.GetElement(j)), r.GetElement(j), 2e-6f, 2e-6f, $"AtanF256[{i + j}]");
        }
        var edgeF = opF.Invoke(Vector128.Create(float.NaN, float.PositiveInfinity, float.NegativeInfinity, 0.0f));
        Assert.True(float.IsNaN(edgeF.GetElement(0)));
        AssertCloseFloat(MathF.PI * 0.5f, edgeF.GetElement(1), 1e-6f, 1e-6f, "AtanF(+Inf)");
        AssertCloseFloat(-MathF.PI * 0.5f, edgeF.GetElement(2), 1e-6f, 1e-6f, "AtanF(-Inf)");
        Assert.Equal(0.0f, edgeF.GetElement(3));

        var opD = new AtanOperatorDouble();
        for (int i = 0; i < SignedDoubles.Length; i += 4)
        {
            var v = Vector256.Create(SignedDoubles, i);
            var r = opD.Invoke(v);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(opD.Invoke(v.GetElement(j)), r.GetElement(j), 1e-13, 1e-14, $"AtanD256[{i + j}]");
        }
        var edgeD = opD.Invoke(Vector256.Create(double.NaN, double.PositiveInfinity, double.NegativeInfinity, 0.0));
        Assert.True(double.IsNaN(edgeD.GetElement(0)));
        AssertCloseDouble(Math.PI * 0.5, edgeD.GetElement(1), 1e-14, 1e-14, "AtanD(+Inf)");
        AssertCloseDouble(-Math.PI * 0.5, edgeD.GetElement(2), 1e-14, 1e-14, "AtanD(-Inf)");
        Assert.Equal(0.0, edgeD.GetElement(3));
    }

    [Fact]
    public void AsinAndAcosOperators_SimdFloatAndDouble_MatchScalarAndEdgeCases()
    {
        var asinF = new AsinOperatorFloat();
        var acosF = new AcosOperatorFloat();
        for (int i = 0; i < UnitFloats.Length; i += 8)
        {
            var v = Vector256.Create(UnitFloats, i);
            var rs = asinF.Invoke(v);
            var rc = acosF.Invoke(v);
            for (int j = 0; j < 8; j++)
            {
                AssertCloseFloat(asinF.Invoke(v.GetElement(j)), rs.GetElement(j), 2e-6f, 2e-6f, $"AsinF256[{i + j}]");
                AssertCloseFloat(acosF.Invoke(v.GetElement(j)), rc.GetElement(j), 2e-6f, 2e-6f, $"AcosF256[{i + j}]");
            }
        }
        var edgeSF = asinF.Invoke(Vector128.Create(float.NaN, 1.5f, -1.5f, 1.0f));
        Assert.True(float.IsNaN(edgeSF.GetElement(0)));
        Assert.True(float.IsNaN(edgeSF.GetElement(1)));
        Assert.True(float.IsNaN(edgeSF.GetElement(2)));
        AssertCloseFloat(MathF.PI * 0.5f, edgeSF.GetElement(3), 1e-6f, 1e-6f, "AsinF(1)");

        var edgeCF = acosF.Invoke(Vector128.Create(float.NaN, 1.5f, -1.0f, 1.0f));
        Assert.True(float.IsNaN(edgeCF.GetElement(0)));
        Assert.True(float.IsNaN(edgeCF.GetElement(1)));
        AssertCloseFloat(MathF.PI, edgeCF.GetElement(2), 1e-6f, 1e-6f, "AcosF(-1)");
        AssertCloseFloat(0.0f, edgeCF.GetElement(3), 1e-6f, 1e-6f, "AcosF(1)");

        var asinD = new AsinOperatorDouble();
        var acosD = new AcosOperatorDouble();
        for (int i = 0; i < UnitDoubles.Length; i += 4)
        {
            var v = Vector256.Create(UnitDoubles, i);
            var rs = asinD.Invoke(v);
            var rc = acosD.Invoke(v);
            for (int j = 0; j < 4; j++)
            {
                AssertCloseDouble(asinD.Invoke(v.GetElement(j)), rs.GetElement(j), 1e-13, 1e-14, $"AsinD256[{i + j}]");
                AssertCloseDouble(acosD.Invoke(v.GetElement(j)), rc.GetElement(j), 1e-13, 1e-14, $"AcosD256[{i + j}]");
            }
        }
    }

    [Fact]
    public void AsinhAcoshAtanhOperators_SimdFloatAndDouble_MatchScalarAndEdgeCases()
    {
        var asinhF = new AsinhOperatorFloat();
        for (int i = 0; i < SignedFloats.Length; i += 8)
        {
            var v = Vector256.Create(SignedFloats, i);
            var r = asinhF.Invoke(v);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat(asinhF.Invoke(v.GetElement(j)), r.GetElement(j), 2e-6f, 1e-12f, $"AsinhF256[{i + j}]");
        }
        var asinhD = new AsinhOperatorDouble();
        for (int i = 0; i < SignedDoubles.Length; i += 4)
        {
            var v = Vector256.Create(SignedDoubles, i);
            var r = asinhD.Invoke(v);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(asinhD.Invoke(v.GetElement(j)), r.GetElement(j), 1e-13, 1e-20, $"AsinhD256[{i + j}]");
        }

        float[] acF = { 1.0f, 1.0001f, 1.1f, 1.24f, 1.26f, 2.0f, 10.0f, 1e5f };
        var acoshF = new AcoshOperatorFloat();
        var rAcF = acoshF.Invoke(Vector256.Create(acF, 0));
        for (int j = 0; j < 8; j++)
            AssertCloseFloat(acoshF.Invoke(acF[j]), rAcF.GetElement(j), 2e-6f, 2e-6f, $"AcoshF256[{j}]");
        var edgeAcF = acoshF.Invoke(Vector128.Create(0.5f, -1.0f, float.PositiveInfinity, float.NaN));
        Assert.True(float.IsNaN(edgeAcF.GetElement(0)));
        Assert.True(float.IsNaN(edgeAcF.GetElement(1)));
        Assert.True(float.IsPositiveInfinity(edgeAcF.GetElement(2)));
        Assert.True(float.IsNaN(edgeAcF.GetElement(3)));

        double[] acD = { 1.0, 1.000001, 1.1, 1.24, 1.26, 2.0, 10.0, 1e10 };
        var acoshD = new AcoshOperatorDouble();
        for (int i = 0; i < acD.Length; i += 4)
        {
            var v = Vector256.Create(acD, i);
            var r = acoshD.Invoke(v);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(acoshD.Invoke(v.GetElement(j)), r.GetElement(j), 1e-13, 1e-14, $"AcoshD256[{i + j}]");
        }

        var atanhF = new AtanhOperatorFloat();
        for (int i = 0; i < UnitFloats.Length; i += 8)
        {
            var v = Vector256.Create(UnitFloats, i);
            var r = atanhF.Invoke(v);
            for (int j = 0; j < 8; j++)
                AssertCloseFloat(atanhF.Invoke(v.GetElement(j)), r.GetElement(j), 2e-6f, 1e-12f, $"AtanhF256[{i + j}]");
        }
        var edgeAtF = atanhF.Invoke(Vector128.Create(1.0f, -1.0f, 1.5f, float.NaN));
        Assert.True(float.IsPositiveInfinity(edgeAtF.GetElement(0)));
        Assert.True(float.IsNegativeInfinity(edgeAtF.GetElement(1)));
        Assert.True(float.IsNaN(edgeAtF.GetElement(2)));
        Assert.True(float.IsNaN(edgeAtF.GetElement(3)));

        var atanhD = new AtanhOperatorDouble();
        for (int i = 0; i < UnitDoubles.Length; i += 4)
        {
            var v = Vector256.Create(UnitDoubles, i);
            var r = atanhD.Invoke(v);
            for (int j = 0; j < 4; j++)
                AssertCloseDouble(atanhD.Invoke(v.GetElement(j)), r.GetElement(j), 1e-13, 1e-20, $"AtanhD256[{i + j}]");
        }
    }
}
#endif
