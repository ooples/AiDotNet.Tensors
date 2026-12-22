#if NET8_0_OR_GREATER
using System;
using System.Runtime.Intrinsics;
using AiDotNet.Tensors.Operators;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave57Tests
{
    private static readonly float[] RoundingFloats =
    {
        -10.5f, -3.7f, -2.5f, -1.5f, -0.5f, -0.1f, -0.0f, 0.0f,
        0.1f, 0.5f, 1.5f, 2.5f, 3.7f, 10.5f, 1e6f, -1e6f
    };

    private static readonly double[] RoundingDoubles =
    {
        -10.5, -3.7, -2.5, -1.5, -0.5, -0.1, -0.0, 0.0,
        0.1, 0.5, 1.5, 2.5, 3.7, 10.5, 1e12, -1e12
    };

    private static readonly float[] CbrtFloats =
    {
        -1e30f, -1000f, -27f, -8f, -1f, -0.125f, -1e-40f, -0.0f,
        0.0f, 1e-40f, 0.125f, 1f, 8f, 27f, 1000f, 1e30f
    };

    private static readonly double[] CbrtDoubles =
    {
        -1e200, -1000.0, -27.0, -8.0, -1.0, -0.125, -1e-310, -0.0,
        0.0, 1e-310, 0.125, 1.0, 8.0, 27.0, 1000.0, 1e200
    };

    [Fact]
    public void SqrtFloorCeilingRoundTruncate_SimdFloatAndDouble_MatchScalarExactly()
    {
        var sqrtF = new SqrtOperatorFloat();
        var floorF = new FloorOperatorFloat();
        var ceilF = new CeilingOperatorFloat();
        var roundF = new RoundOperatorFloat();
        var truncF = new TruncateOperatorFloat();

        for (int i = 0; i < RoundingFloats.Length; i += 8)
        {
            var v = Vector256.Create(RoundingFloats, i);
            var rf = floorF.Invoke(v);
            var rc = ceilF.Invoke(v);
            var rr = roundF.Invoke(v);
            var rt = truncF.Invoke(v);
            for (int j = 0; j < 8; j++)
            {
                float x = v.GetElement(j);
                Assert.Equal(floorF.Invoke(x), rf.GetElement(j));
                Assert.Equal(ceilF.Invoke(x), rc.GetElement(j));
                Assert.Equal(roundF.Invoke(x), rr.GetElement(j));
                Assert.Equal(truncF.Invoke(x), rt.GetElement(j));
            }
        }
        var v512F = Vector512.Create(RoundingFloats, 0);
        Assert.Equal(MathF.Floor(RoundingFloats[1]), floorF.Invoke(v512F).GetElement(1));
        Assert.Equal(MathF.Ceiling(RoundingFloats[1]), ceilF.Invoke(v512F).GetElement(1));
        Assert.Equal(MathF.Round(RoundingFloats[2]), roundF.Invoke(v512F).GetElement(2));
        Assert.Equal(MathF.Truncate(RoundingFloats[1]), truncF.Invoke(v512F).GetElement(1));

        var posF = Vector256.Create(0.0f, 1.0f, 4.0f, 9.0f, 2.0f, 1e-30f, 1e30f, float.PositiveInfinity);
        var rsF = sqrtF.Invoke(posF);
        for (int j = 0; j < 8; j++)
            Assert.Equal(sqrtF.Invoke(posF.GetElement(j)), rsF.GetElement(j));
        Assert.True(float.IsNaN(sqrtF.Invoke(Vector128.Create(-1.0f, float.NaN, 0f, 4f)).GetElement(0)));

        var sqrtD = new SqrtOperatorDouble();
        var floorD = new FloorOperatorDouble();
        var ceilD = new CeilingOperatorDouble();
        var roundD = new RoundOperatorDouble();
        var truncD = new TruncateOperatorDouble();

        for (int i = 0; i < RoundingDoubles.Length; i += 4)
        {
            var v = Vector256.Create(RoundingDoubles, i);
            var rf = floorD.Invoke(v);
            var rc = ceilD.Invoke(v);
            var rr = roundD.Invoke(v);
            var rt = truncD.Invoke(v);
            for (int j = 0; j < 4; j++)
            {
                double x = v.GetElement(j);
                Assert.Equal(floorD.Invoke(x), rf.GetElement(j));
                Assert.Equal(ceilD.Invoke(x), rc.GetElement(j));
                Assert.Equal(roundD.Invoke(x), rr.GetElement(j));
                Assert.Equal(truncD.Invoke(x), rt.GetElement(j));
            }
        }
        var posD = Vector256.Create(0.0, 2.0, 9.0, double.PositiveInfinity);
        var rsD = sqrtD.Invoke(posD);
        for (int j = 0; j < 4; j++)
            Assert.Equal(sqrtD.Invoke(posD.GetElement(j)), rsD.GetElement(j));
    }

    [Fact]
    public void CbrtOperator_SimdFloatAndDouble_MatchesScalarAndEdgeCases()
    {
        var opF = new CbrtOperatorFloat();
        for (int i = 0; i < CbrtFloats.Length; i += 8)
        {
            var v = Vector256.Create(CbrtFloats, i);
            var r = opF.Invoke(v);
            for (int j = 0; j < 8; j++)
            {
                float exp = opF.Invoke(v.GetElement(j));
                float act = r.GetElement(j);
                float lim = MathF.Max(1e-37f, 2e-6f * MathF.Abs(exp));
                Assert.True(MathF.Abs(exp - act) <= lim, $"CbrtF256[{i + j}]: exp={exp:R}, act={act:R}");
            }
        }
        var edgeF = opF.Invoke(Vector128.Create(float.NaN, float.PositiveInfinity, float.NegativeInfinity, 0.0f));
        Assert.True(float.IsNaN(edgeF.GetElement(0)));
        Assert.True(float.IsPositiveInfinity(edgeF.GetElement(1)));
        Assert.True(float.IsNegativeInfinity(edgeF.GetElement(2)));
        Assert.Equal(0.0f, edgeF.GetElement(3));

        var opD = new CbrtOperatorDouble();
        for (int i = 0; i < CbrtDoubles.Length; i += 4)
        {
            var v = Vector256.Create(CbrtDoubles, i);
            var r = opD.Invoke(v);
            for (int j = 0; j < 4; j++)
            {
                double exp = opD.Invoke(v.GetElement(j));
                double act = r.GetElement(j);
                double lim = Math.Max(1e-300, 1e-13 * Math.Abs(exp));
                Assert.True(Math.Abs(exp - act) <= lim, $"CbrtD256[{i + j}]: exp={exp:R}, act={act:R}");
            }
        }
        var edgeD = opD.Invoke(Vector256.Create(double.NaN, double.PositiveInfinity, double.NegativeInfinity, 0.0));
        Assert.True(double.IsNaN(edgeD.GetElement(0)));
        Assert.True(double.IsPositiveInfinity(edgeD.GetElement(1)));
        Assert.True(double.IsNegativeInfinity(edgeD.GetElement(2)));
        Assert.Equal(0.0, edgeD.GetElement(3));
    }
}
#endif
