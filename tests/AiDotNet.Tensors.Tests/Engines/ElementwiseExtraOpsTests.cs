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
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(1025)]
    [InlineData(65537)]
    public void RsqrtAndTrunc_FloatAndDouble_MatchScalarReferenceAcrossRaggedLengths(int length)
    {
        var rng = new Random(1096 + length);
        var fPos = new float[length];
        var dPos = new double[length];
        var fAny = new float[length];
        var dAny = new double[length];
        for (int i = 0; i < length; i++)
        {
            double p = 0.05 + rng.NextDouble() * 500.0;
            fPos[i] = (float)p;
            dPos[i] = p;
            double a = (rng.NextDouble() - 0.5) * 200.0;
            fAny[i] = (float)a;
            dAny[i] = a;
        }

        var fRsqrt = _engine.TensorRsqrt(new Tensor<float>(fPos, new[] { length })).ToArray();
        var dRsqrt = _engine.TensorRsqrt(new Tensor<double>(dPos, new[] { length })).ToArray();
        var fTrunc = _engine.TensorTrunc(new Tensor<float>(fAny, new[] { length })).ToArray();
        var dTrunc = _engine.TensorTrunc(new Tensor<double>(dAny, new[] { length })).ToArray();

        for (int i = 0; i < length; i++)
        {
            float expectedFRsqrt = (float)(1.0 / Math.Sqrt(fPos[i]));
            Assert.True(Math.Abs(fRsqrt[i] - expectedFRsqrt) <= 1e-6f * Math.Max(1.0f, Math.Abs(expectedFRsqrt)),
                $"Rsqrt<float> mismatch at {i} (len={length}): expected {expectedFRsqrt:R}, got {fRsqrt[i]:R}");
            Assert.Equal(1.0 / Math.Sqrt(dPos[i]), dRsqrt[i]);
            Assert.Equal((float)Math.Truncate(fAny[i]), fTrunc[i]);
            Assert.Equal(Math.Truncate(dAny[i]), dTrunc[i]);
        }
    }

    [Fact]
    public void RsqrtAndTrunc_EdgeValues_MatchIeee754Reference()
    {
        var fRsqrtIn = new[] { 0.0f, 1.0f, 4.0f, float.PositiveInfinity, float.NaN, -1.0f, 0.25f, 16.0f, 9.0f };
        var fRsqrtOut = _engine.TensorRsqrt(new Tensor<float>(fRsqrtIn, new[] { fRsqrtIn.Length })).ToArray();
        Assert.Equal(float.PositiveInfinity, fRsqrtOut[0]);
        Assert.Equal(1.0f, fRsqrtOut[1]);
        Assert.Equal(0.5f, fRsqrtOut[2]);
        Assert.Equal(0.0f, fRsqrtOut[3]);
        Assert.True(float.IsNaN(fRsqrtOut[4]));
        Assert.True(float.IsNaN(fRsqrtOut[5]));
        Assert.Equal(2.0f, fRsqrtOut[6]);
        Assert.Equal(0.25f, fRsqrtOut[7]);
        Assert.Equal(1.0f / 3.0f, fRsqrtOut[8], 6);

        var dTruncIn = new[] { -3.9, -0.5, -0.0, 0.0, 0.5, 3.9, double.PositiveInfinity, double.NegativeInfinity, double.NaN };
        var dTruncOut = _engine.TensorTrunc(new Tensor<double>(dTruncIn, new[] { dTruncIn.Length })).ToArray();
        Assert.Equal(-3.0, dTruncOut[0]);
        Assert.Equal(0.0, dTruncOut[1]);
        Assert.Equal(0.0, dTruncOut[2]);
        Assert.Equal(0.0, dTruncOut[3]);
        Assert.Equal(0.0, dTruncOut[4]);
        Assert.Equal(3.0, dTruncOut[5]);
        Assert.Equal(double.PositiveInfinity, dTruncOut[6]);
        Assert.Equal(double.NegativeInfinity, dTruncOut[7]);
        Assert.True(double.IsNaN(dTruncOut[8]));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(7)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(1025)]
    [InlineData(65537)]
    public void AllExtraUnaryOps_FloatAndDouble_MatchScalarReferenceAcrossRaggedLengths(int length)
    {
        var rng = new Random(10960 + length);
        var fAcoshIn = new float[length];
        var dAcoshIn = new double[length];
        var fPosIn = new float[length];
        var dPosIn = new double[length];
        var fSmallIn = new float[length];
        var dSmallIn = new double[length];
        for (int i = 0; i < length; i++)
        {
            double a = 1.05 + rng.NextDouble() * 50.0;
            fAcoshIn[i] = (float)a;
            dAcoshIn[i] = a;
            double p = 0.05 + rng.NextDouble() * 100.0;
            fPosIn[i] = (float)p;
            dPosIn[i] = p;
            double s = (rng.NextDouble() - 0.5) * 2.0; // [-1, 1], safe for exp2/expm1/log1p/tan/asinh
            fSmallIn[i] = (float)s;
            dSmallIn[i] = s;
        }

        var fAcosh = _engine.TensorAcosh(new Tensor<float>(fAcoshIn, new[] { length })).ToArray();
        var dAcosh = _engine.TensorAcosh(new Tensor<double>(dAcoshIn, new[] { length })).ToArray();
        var fAsinh = _engine.TensorAsinh(new Tensor<float>(fSmallIn, new[] { length })).ToArray();
        var dAsinh = _engine.TensorAsinh(new Tensor<double>(dSmallIn, new[] { length })).ToArray();
        var fExp2 = _engine.TensorExp2(new Tensor<float>(fSmallIn, new[] { length })).ToArray();
        var dExp2 = _engine.TensorExp2(new Tensor<double>(dSmallIn, new[] { length })).ToArray();
        var fExpm1 = _engine.TensorExpm1(new Tensor<float>(fSmallIn, new[] { length })).ToArray();
        var dExpm1 = _engine.TensorExpm1(new Tensor<double>(dSmallIn, new[] { length })).ToArray();
        var fLog10 = _engine.TensorLog10(new Tensor<float>(fPosIn, new[] { length })).ToArray();
        var dLog10 = _engine.TensorLog10(new Tensor<double>(dPosIn, new[] { length })).ToArray();
        var fLog1p = _engine.TensorLog1p(new Tensor<float>(fPosIn, new[] { length })).ToArray();
        var dLog1p = _engine.TensorLog1p(new Tensor<double>(dPosIn, new[] { length })).ToArray();
        var fLog2 = _engine.TensorLog2(new Tensor<float>(fPosIn, new[] { length })).ToArray();
        var dLog2 = _engine.TensorLog2(new Tensor<double>(dPosIn, new[] { length })).ToArray();
        var fTan = _engine.TensorTan(new Tensor<float>(fSmallIn, new[] { length })).ToArray();
        var dTan = _engine.TensorTan(new Tensor<double>(dSmallIn, new[] { length })).ToArray();

        static void CheckF(float expected, float actual, string name, int idx) =>
            Assert.True(Math.Abs(actual - expected) <= 1e-5f * Math.Max(1.0f, Math.Abs(expected)),
                $"{name}<float> mismatch at {idx}: expected {expected:R}, got {actual:R}");
        static void CheckD(double expected, double actual, string name, int idx) =>
            Assert.True(Math.Abs(actual - expected) <= 1e-12 * Math.Max(1.0, Math.Abs(expected)),
                $"{name}<double> mismatch at {idx}: expected {expected:R}, got {actual:R}");

        for (int i = 0; i < length; i++)
        {
            CheckF((float)Reference("acosh", fAcoshIn[i]), fAcosh[i], "acosh", i);
            CheckD(Reference("acosh", dAcoshIn[i]), dAcosh[i], "acosh", i);
            CheckF((float)Reference("asinh", fSmallIn[i]), fAsinh[i], "asinh", i);
            CheckD(Reference("asinh", dSmallIn[i]), dAsinh[i], "asinh", i);
            CheckF((float)Reference("exp2", fSmallIn[i]), fExp2[i], "exp2", i);
            CheckD(Reference("exp2", dSmallIn[i]), dExp2[i], "exp2", i);
            CheckF((float)Reference("expm1", fSmallIn[i]), fExpm1[i], "expm1", i);
            CheckD(Reference("expm1", dSmallIn[i]), dExpm1[i], "expm1", i);
            CheckF((float)Reference("log10", fPosIn[i]), fLog10[i], "log10", i);
            CheckD(Reference("log10", dPosIn[i]), dLog10[i], "log10", i);
            CheckF((float)Reference("log1p", fPosIn[i]), fLog1p[i], "log1p", i);
            CheckD(Reference("log1p", dPosIn[i]), dLog1p[i], "log1p", i);
            CheckF((float)Reference("log2", fPosIn[i]), fLog2[i], "log2", i);
            CheckD(Reference("log2", dPosIn[i]), dLog2[i], "log2", i);
            CheckF((float)Reference("tan", fSmallIn[i]), fTan[i], "tan", i);
            CheckD(Reference("tan", dSmallIn[i]), dTan[i], "tan", i);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(7)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(1025)]
    [InlineData(65537)]
    public void InverseTrigOps_FloatAndDouble_MatchScalarReferenceAcrossRaggedLengths(int length)
    {
        var rng = new Random(10961 + length);
        var fUnit = new float[length];
        var dUnit = new double[length];
        var fOther = new float[length];
        var dOther = new double[length];
        for (int i = 0; i < length; i++)
        {
            double u = (rng.NextDouble() - 0.5) * 1.9; // [-0.95, 0.95], strictly inside (-1, 1) for asin/acos/atanh
            fUnit[i] = (float)u;
            dUnit[i] = u;
            double v = (rng.NextDouble() - 0.5) * 10.0;
            fOther[i] = (float)v;
            dOther[i] = v;
        }

        var fAsin = _engine.TensorAsin(new Tensor<float>(fUnit, new[] { length })).ToArray();
        var dAsin = _engine.TensorAsin(new Tensor<double>(dUnit, new[] { length })).ToArray();
        var fAcos = _engine.TensorAcos(new Tensor<float>(fUnit, new[] { length })).ToArray();
        var dAcos = _engine.TensorAcos(new Tensor<double>(dUnit, new[] { length })).ToArray();
        var fAtan = _engine.TensorAtan(new Tensor<float>(fOther, new[] { length })).ToArray();
        var dAtan = _engine.TensorAtan(new Tensor<double>(dOther, new[] { length })).ToArray();
        var fAtanh = _engine.TensorAtanh(new Tensor<float>(fUnit, new[] { length })).ToArray();
        var dAtanh = _engine.TensorAtanh(new Tensor<double>(dUnit, new[] { length })).ToArray();
        var fAtan2 = _engine.TensorAtan2(new Tensor<float>(fUnit, new[] { length }), new Tensor<float>(fOther, new[] { length })).ToArray();
        var dAtan2 = _engine.TensorAtan2(new Tensor<double>(dUnit, new[] { length }), new Tensor<double>(dOther, new[] { length })).ToArray();

        static void CheckF(float expected, float actual, string name, int idx) =>
            Assert.True(Math.Abs(actual - expected) <= 1e-5f * Math.Max(1.0f, Math.Abs(expected)),
                $"{name}<float> mismatch at {idx}: expected {expected:R}, got {actual:R}");
        static void CheckD(double expected, double actual, string name, int idx) =>
            Assert.True(Math.Abs(actual - expected) <= 1e-12 * Math.Max(1.0, Math.Abs(expected)),
                $"{name}<double> mismatch at {idx}: expected {expected:R}, got {actual:R}");

        for (int i = 0; i < length; i++)
        {
            CheckF((float)Math.Asin(fUnit[i]), fAsin[i], "asin", i);
            CheckD(Math.Asin(dUnit[i]), dAsin[i], "asin", i);
            CheckF((float)Math.Acos(fUnit[i]), fAcos[i], "acos", i);
            CheckD(Math.Acos(dUnit[i]), dAcos[i], "acos", i);
            CheckF((float)Math.Atan(fOther[i]), fAtan[i], "atan", i);
            CheckD(Math.Atan(dOther[i]), dAtan[i], "atan", i);
            CheckF((float)(0.5 * Math.Log((1.0 + fUnit[i]) / (1.0 - fUnit[i]))), fAtanh[i], "atanh", i);
            CheckD(0.5 * Math.Log((1.0 + dUnit[i]) / (1.0 - dUnit[i])), dAtanh[i], "atanh", i);
            CheckF((float)Math.Atan2(fUnit[i], fOther[i]), fAtan2[i], "atan2", i);
            CheckD(Math.Atan2(dUnit[i], dOther[i]), dAtan2[i], "atan2", i);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(1025)]
    [InlineData(65537)]
    public void SpecialFastActivationsAndAngles_FloatAndDouble_MatchScalarReferenceAcrossRaggedLengths(int length)
    {
        var rng = new Random(10962 + length);
        var fIn = new float[length];
        var dIn = new double[length];
        for (int i = 0; i < length; i++)
        {
            double v = (rng.NextDouble() - 0.5) * 10.0;
            fIn[i] = (float)v;
            dIn[i] = v;
        }

        const double minV = -1.5, maxV = 2.0, alpha = 1.25;
        var fHt = _engine.TensorHardtanh(new Tensor<float>(fIn, new[] { length }), minV, maxV).ToArray();
        var dHt = _engine.TensorHardtanh(new Tensor<double>(dIn, new[] { length }), minV, maxV).ToArray();
        var fSs = _engine.TensorSoftsign(new Tensor<float>(fIn, new[] { length })).ToArray();
        var dSs = _engine.TensorSoftsign(new Tensor<double>(dIn, new[] { length })).ToArray();
        var fLs = _engine.TensorLogSigmoid(new Tensor<float>(fIn, new[] { length })).ToArray();
        var dLs = _engine.TensorLogSigmoid(new Tensor<double>(dIn, new[] { length })).ToArray();
        var fCe = _engine.TensorCelu(new Tensor<float>(fIn, new[] { length }), alpha).ToArray();
        var dCe = _engine.TensorCelu(new Tensor<double>(dIn, new[] { length }), alpha).ToArray();
        var fD2R = _engine.TensorDeg2Rad(new Tensor<float>(fIn, new[] { length })).ToArray();
        var dD2R = _engine.TensorDeg2Rad(new Tensor<double>(dIn, new[] { length })).ToArray();
        var fR2D = _engine.TensorRad2Deg(new Tensor<float>(fIn, new[] { length })).ToArray();
        var dR2D = _engine.TensorRad2Deg(new Tensor<double>(dIn, new[] { length })).ToArray();

        static void CheckF(float expected, float actual, string name, int idx) =>
            Assert.True(Math.Abs(actual - expected) <= 1e-5f * Math.Max(1.0f, Math.Abs(expected)),
                $"{name}<float> mismatch at {idx}: expected {expected:R}, got {actual:R}");
        static void CheckD(double expected, double actual, string name, int idx) =>
            Assert.True(Math.Abs(actual - expected) <= 1e-12 * Math.Max(1.0, Math.Abs(expected)),
                $"{name}<double> mismatch at {idx}: expected {expected:R}, got {actual:R}");

        for (int i = 0; i < length; i++)
        {
            double fx = fIn[i], dx = dIn[i];
            CheckF((float)Math.Min(Math.Max(fx, minV), maxV), fHt[i], "hardtanh", i);
            CheckD(Math.Min(Math.Max(dx, minV), maxV), dHt[i], "hardtanh", i);
            CheckF((float)(fx / (1.0 + Math.Abs(fx))), fSs[i], "softsign", i);
            CheckD(dx / (1.0 + Math.Abs(dx)), dSs[i], "softsign", i);
            CheckF((float)(Math.Min(fx, 0.0) - Math.Log(1.0 + Math.Exp(-Math.Abs(fx)))), fLs[i], "logsigmoid", i);
            CheckD(Math.Min(dx, 0.0) - Math.Log(1.0 + Math.Exp(-Math.Abs(dx))), dLs[i], "logsigmoid", i);
            CheckF((float)(fx > 0.0 ? fx : alpha * (Math.Exp(fx / alpha) - 1.0)), fCe[i], "celu", i);
            CheckD(dx > 0.0 ? dx : alpha * (Math.Exp(dx / alpha) - 1.0), dCe[i], "celu", i);
            CheckF((float)(fx * (Math.PI / 180.0)), fD2R[i], "deg2rad", i);
            CheckD(dx * (Math.PI / 180.0), dD2R[i], "deg2rad", i);
            CheckF((float)(fx * (180.0 / Math.PI)), fR2D[i], "rad2deg", i);
            CheckD(dx * (180.0 / Math.PI), dR2D[i], "rad2deg", i);
        }
    }

    [Fact]
    public void HardtanhAndSoftsign_EdgeValues_PreserveNaNAndBounds()
    {
        var fIn = new[] { float.NaN, float.NegativeInfinity, -5f, -1f, 0f, 1f, 5f, float.PositiveInfinity, float.NaN };
        var fHt = _engine.TensorHardtanh(new Tensor<float>(fIn, new[] { fIn.Length }), -1.0, 1.0).ToArray();
        Assert.True(float.IsNaN(fHt[0]));
        Assert.Equal(-1f, fHt[1]);
        Assert.Equal(-1f, fHt[2]);
        Assert.Equal(-1f, fHt[3]);
        Assert.Equal(0f, fHt[4]);
        Assert.Equal(1f, fHt[5]);
        Assert.Equal(1f, fHt[6]);
        Assert.Equal(1f, fHt[7]);
        Assert.True(float.IsNaN(fHt[8]));

        var dIn = new[] { double.NaN, -3.0, 0.0, 3.0, double.NaN };
        var dSs = _engine.TensorSoftsign(new Tensor<double>(dIn, new[] { dIn.Length })).ToArray();
        Assert.True(double.IsNaN(dSs[0]));
        Assert.Equal(-0.75, dSs[1], 12);
        Assert.Equal(0.0, dSs[2], 12);
        Assert.Equal(0.75, dSs[3], 12);
        Assert.True(double.IsNaN(dSs[4]));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(1025)]
    [InlineData(65537)]
    public void SpecialFastBinaryOps_FloatAndDouble_MatchScalarReferenceAcrossRaggedLengths(int length)
    {
        var rng = new Random(10963 + length);
        var fA = new float[length];
        var fB = new float[length];
        var dA = new double[length];
        var dB = new double[length];
        for (int i = 0; i < length; i++)
        {
            double a = (i % 7 == 0) ? 0.0 : (rng.NextDouble() - 0.5) * 20.0;
            double b = (rng.NextDouble() - 0.5) * 20.0;
            if (Math.Abs(b) < 0.1) b = b >= 0 ? 0.5 : -0.5;
            fA[i] = (float)a;
            fB[i] = (float)b;
            dA[i] = a;
            dB[i] = b;
        }

        var tFA = new Tensor<float>(fA, new[] { length });
        var tFB = new Tensor<float>(fB, new[] { length });
        var tDA = new Tensor<double>(dA, new[] { length });
        var tDB = new Tensor<double>(dB, new[] { length });

        var fGe = _engine.TensorGreaterEqual(tFA, tFB).ToArray();
        var dGe = _engine.TensorGreaterEqual(tDA, tDB).ToArray();
        var fLe = _engine.TensorLessEqual(tFA, tFB).ToArray();
        var dLe = _engine.TensorLessEqual(tDA, tDB).ToArray();
        var fFd = _engine.TensorFloorDivide(tFA, tFB).ToArray();
        var dFd = _engine.TensorFloorDivide(tDA, tDB).ToArray();
        var fHv = _engine.TensorHeaviside(tFA, tFB).ToArray();
        var dHv = _engine.TensorHeaviside(tDA, tDB).ToArray();
        var fMx = _engine.TensorFmax(tFA, tFB).ToArray();
        var dMx = _engine.TensorFmax(tDA, tDB).ToArray();
        var fMn = _engine.TensorFmin(tFA, tFB).ToArray();
        var dMn = _engine.TensorFmin(tDA, tDB).ToArray();

        for (int i = 0; i < length; i++)
        {
            Assert.Equal(fA[i] >= fB[i] ? 1f : 0f, fGe[i]);
            Assert.Equal(dA[i] >= dB[i] ? 1.0 : 0.0, dGe[i]);
            Assert.Equal(fA[i] <= fB[i] ? 1f : 0f, fLe[i]);
            Assert.Equal(dA[i] <= dB[i] ? 1.0 : 0.0, dLe[i]);
            Assert.Equal((float)Math.Floor(fA[i] / fB[i]), fFd[i]);
            Assert.Equal(Math.Floor(dA[i] / dB[i]), dFd[i]);
            Assert.Equal(fA[i] < 0f ? 0f : fA[i] > 0f ? 1f : fB[i], fHv[i]);
            Assert.Equal(dA[i] < 0.0 ? 0.0 : dA[i] > 0.0 ? 1.0 : dB[i], dHv[i]);
            Assert.Equal(Math.Max(fA[i], fB[i]), fMx[i]);
            Assert.Equal(Math.Max(dA[i], dB[i]), dMx[i]);
            Assert.Equal(Math.Min(fA[i], fB[i]), fMn[i]);
            Assert.Equal(Math.Min(dA[i], dB[i]), dMn[i]);
        }
    }

    [Fact]
    public void SpecialFastBinaryOps_NaNAndSignedZeroEdgeValues_MatchIeee754()
    {
        var fA = new[] { float.NaN, 1f, float.NaN, -0.0f, 0.0f, -2f, 0f, 2f, float.NaN };
        var fB = new[] { 1f, float.NaN, float.NaN, 0.0f, -0.0f, 5f, 0.5f, 5f, 0.5f };
        var tA = new Tensor<float>(fA, new[] { fA.Length });
        var tB = new Tensor<float>(fB, new[] { fB.Length });

        var fMx = _engine.TensorFmax(tA, tB).ToArray();
        var fMn = _engine.TensorFmin(tA, tB).ToArray();
        var fGe = _engine.TensorGreaterEqual(tA, tB).ToArray();
        var fHv = _engine.TensorHeaviside(tA, tB).ToArray();

        // Fmax ignores single NaN; +0.0 beats -0.0
        Assert.Equal(1f, fMx[0]);
        Assert.Equal(1f, fMx[1]);
        Assert.True(float.IsNaN(fMx[2]));
        Assert.Equal(0f, fMx[3]);
        Assert.True(float.IsPositiveInfinity(1f / fMx[3]));
        Assert.Equal(0f, fMx[4]);
        Assert.True(float.IsPositiveInfinity(1f / fMx[4]));

        // Fmin ignores single NaN; -0.0 beats +0.0
        Assert.Equal(1f, fMn[0]);
        Assert.Equal(1f, fMn[1]);
        Assert.True(float.IsNaN(fMn[2]));
        Assert.Equal(0f, fMn[3]);
        Assert.True(float.IsNegativeInfinity(1f / fMn[3]));
        Assert.Equal(0f, fMn[4]);
        Assert.True(float.IsNegativeInfinity(1f / fMn[4]));

        // GreaterEqual returns 0 on any NaN
        Assert.Equal(0f, fGe[0]);
        Assert.Equal(0f, fGe[1]);
        Assert.Equal(0f, fGe[2]);

        // Heaviside preserves NaN, maps <0 -> 0, ==0 -> v, >0 -> 1
        Assert.True(float.IsNaN(fHv[0]));
        Assert.Equal(0f, fHv[5]);
        Assert.Equal(0.5f, fHv[6]);
        Assert.Equal(1f, fHv[7]);
        Assert.True(float.IsNaN(fHv[8]));
    }

    [Fact]
    public void Exp2Log2Log10_FloatAndDouble_Ieee754Edges_MatchScalarReference()
    {
        float[] expEdgesF =
        {
            float.NaN, float.PositiveInfinity, float.NegativeInfinity,
            0.0f, -0.0f, 1.0f, -1.0f, 126.0f, 127.0f, 128.0f, 1000.0f,
            -126.0f, -127.0f, -149.0f, -200.0f, float.Epsilon, -float.Epsilon,
            0.5f, -0.5f, 3.25f, -3.25f
        };
        float[] logEdgesF =
        {
            float.NaN, float.PositiveInfinity, float.NegativeInfinity,
            0.0f, -0.0f, -1.0f, -100.0f, float.Epsilon, 1e-40f,
            1.1754944e-38f, 0.5f, 1.0f, 2.0f, 10.0f, 100.0f, float.MaxValue,
            0.70710678f, 1.41421356f, 3.1415927f
        };
        var expOutF = _engine.TensorExp2(new Tensor<float>(expEdgesF, new[] { expEdgesF.Length })).ToArray();
        for (int i = 0; i < expEdgesF.Length; i++)
            AssertFloatParity((float)Math.Pow(2.0, expEdgesF[i]), expOutF[i], $"exp2({expEdgesF[i]:R})");

        var log2OutF = _engine.TensorLog2(new Tensor<float>(logEdgesF, new[] { logEdgesF.Length })).ToArray();
        var log10OutF = _engine.TensorLog10(new Tensor<float>(logEdgesF, new[] { logEdgesF.Length })).ToArray();
        for (int i = 0; i < logEdgesF.Length; i++)
        {
            AssertFloatParity((float)(Math.Log(logEdgesF[i]) / Math.Log(2.0)), log2OutF[i], $"log2({logEdgesF[i]:R})");
            AssertFloatParity((float)Math.Log10(logEdgesF[i]), log10OutF[i], $"log10({logEdgesF[i]:R})");
        }

        double[] expEdgesD =
        {
            double.NaN, double.PositiveInfinity, double.NegativeInfinity,
            0.0, -0.0, 1.0, -1.0, 1022.0, 1023.0, 1024.0, 5000.0,
            -1022.0, -1023.0, -1074.0, -2000.0, double.Epsilon, -double.Epsilon,
            0.5, -0.5, 3.25, -3.25
        };
        double[] logEdgesD =
        {
            double.NaN, double.PositiveInfinity, double.NegativeInfinity,
            0.0, -0.0, -1.0, -100.0, double.Epsilon, 1e-315,
            2.2250738585072014e-308, 0.5, 1.0, 2.0, 10.0, 100.0, double.MaxValue,
            0.7071067811865476, 1.4142135623730951, Math.PI
        };
        var expOutD = _engine.TensorExp2(new Tensor<double>(expEdgesD, new[] { expEdgesD.Length })).ToArray();
        for (int i = 0; i < expEdgesD.Length; i++)
            AssertDoubleParity(Math.Pow(2.0, expEdgesD[i]), expOutD[i], $"exp2({expEdgesD[i]:R})");

        var log2OutD = _engine.TensorLog2(new Tensor<double>(logEdgesD, new[] { logEdgesD.Length })).ToArray();
        var log10OutD = _engine.TensorLog10(new Tensor<double>(logEdgesD, new[] { logEdgesD.Length })).ToArray();
        for (int i = 0; i < logEdgesD.Length; i++)
        {
            AssertDoubleParity(Math.Log(logEdgesD[i]) / Math.Log(2.0), log2OutD[i], $"log2({logEdgesD[i]:R})");
            AssertDoubleParity(Math.Log10(logEdgesD[i]), log10OutD[i], $"log10({logEdgesD[i]:R})");
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(1025)]
    [InlineData(65537)]
    public void IndicatorOps_FloatAndDouble_MatchScalarReferenceAcrossRaggedLengths(int length)
    {
        var fIn = new float[length];
        var dIn = new double[length];
        for (int i = 0; i < length; i++)
        {
            switch (i % 7)
            {
                case 0: fIn[i] = 0.0f; dIn[i] = 0.0; break;
                case 1: fIn[i] = -0.0f; dIn[i] = -0.0; break;
                case 2: fIn[i] = float.PositiveInfinity; dIn[i] = double.PositiveInfinity; break;
                case 3: fIn[i] = float.NegativeInfinity; dIn[i] = double.NegativeInfinity; break;
                case 4: fIn[i] = float.NaN; dIn[i] = double.NaN; break;
                case 5: fIn[i] = -3.5f; dIn[i] = -3.5; break;
                default: fIn[i] = 3.5f; dIn[i] = 3.5; break;
            }
        }

        var tF = new Tensor<float>(fIn, new[] { length });
        var tD = new Tensor<double>(dIn, new[] { length });

        var fSb = _engine.TensorSignbit(tF).ToArray();
        var dSb = _engine.TensorSignbit(tD).ToArray();
        var fPi = _engine.TensorIsPosInf(tF).ToArray();
        var dPi = _engine.TensorIsPosInf(tD).ToArray();
        var fNi = _engine.TensorIsNegInf(tF).ToArray();
        var dNi = _engine.TensorIsNegInf(tD).ToArray();
        var fRe = _engine.TensorIsReal(tF).ToArray();
        var dRe = _engine.TensorIsReal(tD).ToArray();

        for (int i = 0; i < length; i++)
        {
            Assert.Equal(BitConverter.DoubleToInt64Bits(fIn[i]) < 0 ? 1f : 0f, fSb[i]);
            Assert.Equal(BitConverter.DoubleToInt64Bits(dIn[i]) < 0 ? 1.0 : 0.0, dSb[i]);
            Assert.Equal(float.IsPositiveInfinity(fIn[i]) ? 1f : 0f, fPi[i]);
            Assert.Equal(double.IsPositiveInfinity(dIn[i]) ? 1.0 : 0.0, dPi[i]);
            Assert.Equal(float.IsNegativeInfinity(fIn[i]) ? 1f : 0f, fNi[i]);
            Assert.Equal(double.IsNegativeInfinity(dIn[i]) ? 1.0 : 0.0, dNi[i]);
            Assert.Equal(1f, fRe[i]);
            Assert.Equal(1.0, dRe[i]);
        }
    }
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(1025)]
    [InlineData(65537)]
    public void ParityBinaryMathOps_FloatAndDouble_MatchScalarReferenceAcrossRaggedLengths(int length)
    {
        var rng = new Random(109606 + length);
        var fa = new float[length];
        var fb = new float[length];
        var da = new double[length];
        var db = new double[length];
        var fy = new float[length];
        var dy = new double[length];

        for (int i = 0; i < length; i++)
        {
            double aVal = (i % 13) switch
            {
                0 => 0.0,
                1 => -0.0,
                2 => -3.5,
                3 => 3.5,
                4 => double.NaN,
                _ => rng.NextDouble() * 10.0 - 5.0
            };
            double bVal = (i % 11) switch
            {
                0 => 0.0,
                1 => -0.0,
                2 => -2.25,
                3 => 2.25,
                4 => double.NaN,
                _ => rng.NextDouble() * 8.0 - 4.0
            };
            double yVal = (i % 7 == 0 && aVal == 0.0) ? -1.0 : (rng.NextDouble() * 9.0 + 0.1);
            fa[i] = (float)aVal;
            fb[i] = (float)bVal;
            da[i] = aVal;
            db[i] = bVal;
            fy[i] = (float)yVal;
            dy[i] = yVal;
        }

        var taF = new Tensor<float>(fa, new[] { length });
        var tbF = new Tensor<float>(fb, new[] { length });
        var tyF = new Tensor<float>(fy, new[] { length });
        var taD = new Tensor<double>(da, new[] { length });
        var tbD = new Tensor<double>(db, new[] { length });
        var tyD = new Tensor<double>(dy, new[] { length });

        var fHypot = _engine.TensorHypot(taF, tbF).ToArray();
        var dHypot = _engine.TensorHypot(taD, tbD).ToArray();
        var fCopy = _engine.TensorCopysign(taF, tbF).ToArray();
        var dCopy = _engine.TensorCopysign(taD, tbD).ToArray();
        var fFmod = _engine.TensorFmod(taF, tbF).ToArray();
        var dFmod = _engine.TensorFmod(taD, tbD).ToArray();
        var fRem = _engine.TensorRemainder(taF, tbF).ToArray();
        var dRem = _engine.TensorRemainder(taD, tbD).ToArray();
        var fLae = _engine.TensorLogAddExp(taF, tbF).ToArray();
        var dLae = _engine.TensorLogAddExp(taD, tbD).ToArray();
        var fLae2 = _engine.TensorLogAddExp2(taF, tbF).ToArray();
        var dLae2 = _engine.TensorLogAddExp2(taD, tbD).ToArray();
        var fXlogy = _engine.TensorXlogy(taF, tyF).ToArray();
        var dXlogy = _engine.TensorXlogy(taD, tyD).ToArray();
        var fXlog1py = _engine.TensorXlog1py(taF, tyF).ToArray();
        var dXlog1py = _engine.TensorXlog1py(taD, tyD).ToArray();

        double ln2 = Math.Log(2.0);
        for (int i = 0; i < length; i++)
        {
            AssertFloatParity((float)Math.Sqrt((double)fa[i] * fa[i] + (double)fb[i] * fb[i]), fHypot[i], $"HypotF[{i}]");
            AssertDoubleParity(Math.Sqrt(da[i] * da[i] + db[i] * db[i]), dHypot[i], $"HypotD[{i}]");

            float expCopyF = BitConverter.DoubleToInt64Bits(fb[i]) < 0 ? -Math.Abs(fa[i]) : Math.Abs(fa[i]);
            double expCopyD = BitConverter.DoubleToInt64Bits(db[i]) < 0 ? -Math.Abs(da[i]) : Math.Abs(da[i]);
            if (float.IsNaN(fa[i])) Assert.True(float.IsNaN(fCopy[i]));
            else Assert.Equal(BitConverter.DoubleToInt64Bits(expCopyF), BitConverter.DoubleToInt64Bits(fCopy[i]));
            if (double.IsNaN(da[i])) Assert.True(double.IsNaN(dCopy[i]));
            else Assert.Equal(BitConverter.DoubleToInt64Bits(expCopyD), BitConverter.DoubleToInt64Bits(dCopy[i]));

            float expFmodF = fb[i] == 0.0f ? 0.0f : fa[i] - (float)Math.Truncate(fa[i] / fb[i]) * fb[i];
            double expFmodD = db[i] == 0.0 ? 0.0 : da[i] - Math.Truncate(da[i] / db[i]) * db[i];
            AssertFloatParity(expFmodF, fFmod[i], $"FmodF[{i}]");
            AssertDoubleParity(expFmodD, dFmod[i], $"FmodD[{i}]");

            float expRemF = fb[i] == 0.0f ? 0.0f : fa[i] - (float)Math.Floor(fa[i] / fb[i]) * fb[i];
            double expRemD = db[i] == 0.0 ? 0.0 : da[i] - Math.Floor(da[i] / db[i]) * db[i];
            AssertFloatParity(expRemF, fRem[i], $"RemF[{i}]");
            AssertDoubleParity(expRemD, dRem[i], $"RemD[{i}]");

            float laF = fa[i] > fb[i] ? fa[i] : fb[i];
            float smF = fa[i] > fb[i] ? fb[i] : fa[i];
            AssertFloatParity(laF + (float)Math.Log(1.0 + Math.Exp(smF - laF)), fLae[i], $"LogAddExpF[{i}]");
            AssertFloatParity(laF + (float)(Math.Log(1.0 + Math.Exp((smF - laF) * ln2)) / ln2), fLae2[i], $"LogAddExp2F[{i}]");

            double laD = da[i] > db[i] ? da[i] : db[i];
            double smD = da[i] > db[i] ? db[i] : da[i];
            AssertDoubleParity(laD + Math.Log(1.0 + Math.Exp(smD - laD)), dLae[i], $"LogAddExpD[{i}]");
            AssertDoubleParity(laD + Math.Log(1.0 + Math.Exp((smD - laD) * ln2)) / ln2, dLae2[i], $"LogAddExp2D[{i}]");

            AssertFloatParity(fa[i] == 0.0f ? 0.0f : fa[i] * (float)Math.Log(fy[i]), fXlogy[i], $"XlogyF[{i}]");
            AssertDoubleParity(da[i] == 0.0 ? 0.0 : da[i] * Math.Log(dy[i]), dXlogy[i], $"XlogyD[{i}]");
            AssertFloatParity(fa[i] == 0.0f ? 0.0f : fa[i] * (float)Math.Log(1.0 + fy[i]), fXlog1py[i], $"Xlog1pyF[{i}]");
            AssertDoubleParity(da[i] == 0.0 ? 0.0 : da[i] * Math.Log(1.0 + dy[i]), dXlog1py[i], $"Xlog1pyD[{i}]");
        }
    }

    private static void AssertFloatParity(float expected, float actual, string label)
    {
        if (float.IsNaN(expected)) { Assert.True(float.IsNaN(actual), $"{label}: expected NaN, got {actual:R}"); return; }
        if (float.IsPositiveInfinity(expected)) { Assert.True(float.IsPositiveInfinity(actual), $"{label}: expected +Inf, got {actual:R}"); return; }
        if (float.IsNegativeInfinity(expected)) { Assert.True(float.IsNegativeInfinity(actual), $"{label}: expected -Inf, got {actual:R}"); return; }
        Assert.True(Math.Abs(actual - expected) <= 1e-5f * Math.Max(1.0f, Math.Abs(expected)), $"{label}: expected {expected:R}, got {actual:R}");
    }

    private static void AssertDoubleParity(double expected, double actual, string label)
    {
        if (double.IsNaN(expected)) { Assert.True(double.IsNaN(actual), $"{label}: expected NaN, got {actual:R}"); return; }
        if (double.IsPositiveInfinity(expected)) { Assert.True(double.IsPositiveInfinity(actual), $"{label}: expected +Inf, got {actual:R}"); return; }
        if (double.IsNegativeInfinity(expected)) { Assert.True(double.IsNegativeInfinity(actual), $"{label}: expected -Inf, got {actual:R}"); return; }
        Assert.True(Math.Abs(actual - expected) <= 1e-12 * Math.Max(1.0, Math.Abs(expected)), $"{label}: expected {expected:R}, got {actual:R}");
    }
}
