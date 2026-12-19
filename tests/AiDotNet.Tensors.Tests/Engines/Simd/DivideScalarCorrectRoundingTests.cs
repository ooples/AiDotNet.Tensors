using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Simd;

/// <summary>
/// Scalar division is true IEEE division, bit-identical to <c>x / s</c> on every path (the AVX blocks, the SSE/NEON
/// block, the scalar tail and the System.Numerics bridge), as PyTorch's <c>div</c>.
/// </summary>
/// <remarks>
/// It multiplied by the rounded reciprocal before, which is up to 1 ulp off: a Half VarianceThreshold computed
/// 100.00000762939453 for a variance of exactly 100.
/// </remarks>
public class DivideScalarCorrectRoundingTests
{
    // Lengths on both sides of every block: 32-wide unrolled AVX, 8/4-wide AVX, 4/2-wide SSE/NEON and the tail.
    public static IEnumerable<object[]> Lengths()
    {
        foreach (int n in new[] { 0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 1000, 1027 })
            yield return new object[] { n };
    }

    private static readonly float[] FloatScalars =
    {
        3f, -3f, 7f, 0.1f, 10f, 1e-30f, 1e30f, 1.17549435e-38f, 1e-45f, float.MaxValue, 0f, -0f,
        float.PositiveInfinity, float.NegativeInfinity, float.NaN,
    };

    private static readonly double[] DoubleScalars =
    {
        3.0, -3.0, 7.0, 0.1, 10.0, 1e-300, 1e300, 2.2250738585072014e-308, 5e-324, double.MaxValue, 0.0, -0.0,
        double.PositiveInfinity, double.NegativeInfinity, double.NaN,
    };

    private static float[] FloatValues(int n, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var edges = new[]
        {
            0f, -0f, 1f, -1f, float.Epsilon, -float.Epsilon, 1.17549435e-38f, float.MaxValue, float.MinValue,
            float.PositiveInfinity, float.NegativeInfinity, float.NaN, 100f, 0.3f,
        };
        var values = new float[n];
        for (int i = 0; i < n; i++)
        {
            values[i] = i % 5 == 4
                ? edges[(i / 5) % edges.Length]
                : (float)((rng.NextDouble() * 2 - 1) * Math.Pow(10, rng.Next(-20, 21)));
        }

        return values;
    }

    private static double[] DoubleValues(int n, int seed)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var edges = new[]
        {
            0.0, -0.0, 1.0, -1.0, double.Epsilon, -double.Epsilon, 2.2250738585072014e-308, double.MaxValue,
            double.MinValue, double.PositiveInfinity, double.NegativeInfinity, double.NaN, 100.0, 0.3,
        };
        var values = new double[n];
        for (int i = 0; i < n; i++)
        {
            values[i] = i % 5 == 4
                ? edges[(i / 5) % edges.Length]
                : (rng.NextDouble() * 2 - 1) * Math.Pow(10, rng.Next(-200, 201));
        }

        return values;
    }

    private static void AssertBitwise(float[] expected, float[] actual, string context)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            int e = BitConverter.ToInt32(BitConverter.GetBytes(expected[i]), 0);
            int a = BitConverter.ToInt32(BitConverter.GetBytes(actual[i]), 0);
            Assert.True(e == a, $"{context} [{i}]: expected {expected[i]:R} (0x{e:X8}), got {actual[i]:R} (0x{a:X8})");
        }
    }

    private static void AssertBitwise(double[] expected, double[] actual, string context)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            long e = BitConverter.DoubleToInt64Bits(expected[i]);
            long a = BitConverter.DoubleToInt64Bits(actual[i]);
            Assert.True(e == a, $"{context} [{i}]: expected {expected[i]:R} (0x{e:X16}), got {actual[i]:R} (0x{a:X16})");
        }
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Float_SimdKernels_IsBitwiseScalarDivision(int n)
    {
        var x = FloatValues(n, seed: 17 + n);
        foreach (float s in FloatScalars)
        {
            var expected = new float[n];
            for (int i = 0; i < n; i++) expected[i] = x[i] / s;
            var actual = new float[n];
            SimdKernels.DivideScalar(x, s, actual);
            AssertBitwise(expected, actual, $"n={n} s={s:R}");
        }
    }

    [Theory]
    [MemberData(nameof(Lengths))]
    public void Double_SimdKernels_IsBitwiseScalarDivision(int n)
    {
        var x = DoubleValues(n, seed: 29 + n);
        foreach (double s in DoubleScalars)
        {
            var expected = new double[n];
            for (int i = 0; i < n; i++) expected[i] = x[i] / s;
            var actual = new double[n];
            SimdKernels.DivideScalar(x, s, actual);
            AssertBitwise(expected, actual, $"n={n} s={s:R}");
        }
    }

#if !NET5_0_OR_GREATER
    // The System.Numerics bridge is the kernel on frameworks without hardware intrinsics.
    [Theory]
    [MemberData(nameof(Lengths))]
    public void Bridge_IsBitwiseScalarDivision(int n)
    {
        var xf = FloatValues(n, seed: 41 + n);
        var xd = DoubleValues(n, seed: 43 + n);
        foreach (float s in FloatScalars)
        {
            var expected = new float[n];
            for (int i = 0; i < n; i++) expected[i] = xf[i] / s;
            var actual = new float[n];
            SystemNumericsVectorBridge.DivideScalar(xf, s, actual);
            AssertBitwise(expected, actual, $"float n={n} s={s:R}");
        }

        foreach (double s in DoubleScalars)
        {
            var expected = new double[n];
            for (int i = 0; i < n; i++) expected[i] = xd[i] / s;
            var actual = new double[n];
            SystemNumericsVectorBridge.DivideScalar(xd, s, actual);
            AssertBitwise(expected, actual, $"double n={n} s={s:R}");
        }
    }
#endif

    [Fact]
    public void Float_ReciprocalMultiplyCase_IsCorrectlyRounded()
    {
        // 0.3f * (1 / 3f) rounds differently from 0.3f / 3f; the kernel must give the quotient.
        var x = new float[40];
        for (int i = 0; i < x.Length; i++) x[i] = 0.3f;
        var actual = new float[x.Length];
        SimdKernels.DivideScalar(x, 3f, actual);
        float quotient = 0.3f / 3f;
        Assert.NotEqual(0.3f * (1f / 3f), quotient);
        foreach (float v in actual) Assert.Equal(quotient, v);
    }

    [Fact]
    public void Engine_TensorDivideScalar_IsBitwiseScalarDivision()
    {
        var engine = new CpuEngine();
        var xf = FloatValues(1000, seed: 5);
        var xd = DoubleValues(1000, seed: 6);

        var rf = engine.TensorDivideScalar(new Tensor<float>(new[] { 1000 }, new Vector<float>(xf)), 3f).ToArray();
        var rd = engine.TensorDivideScalar(new Tensor<double>(new[] { 1000 }, new Vector<double>(xd)), 3.0).ToArray();

        var ef = new float[1000];
        var ed = new double[1000];
        for (int i = 0; i < 1000; i++)
        {
            ef[i] = xf[i] / 3f;
            ed[i] = xd[i] / 3.0;
        }

        AssertBitwise(ef, rf, "engine float");
        AssertBitwise(ed, rd, "engine double");
    }
}
