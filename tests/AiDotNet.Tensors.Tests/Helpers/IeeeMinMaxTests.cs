using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Helpers;

/// <summary>
/// IEEE 754-2019 min/max must give the same signed-zero and NaN results on every runtime; .NET Framework's Math.Min/Max
/// ignore the sign of zero, which made the CPU engine's fmin/fmax disagree with the device kernels on net471.
/// </summary>
public class IeeeMinMaxTests
{
    private static long Bits(double v) => BitConverter.DoubleToInt64Bits(v);
    private static long Bits(float v) => BitConverter.DoubleToInt64Bits(v);   // widening keeps the sign bit
    private const double NegZero = -0.0;
    private const float NegZeroF = -0.0f;

    [Fact]
    public void Double_SignedZeroAndNaN()
    {
        Assert.Equal(Bits(0.0), Bits(IeeeMinMax.Max(NegZero, 0.0)));
        Assert.Equal(Bits(0.0), Bits(IeeeMinMax.Max(0.0, NegZero)));
        Assert.Equal(Bits(NegZero), Bits(IeeeMinMax.Max(NegZero, NegZero)));
        Assert.Equal(Bits(NegZero), Bits(IeeeMinMax.Min(NegZero, 0.0)));
        Assert.Equal(Bits(NegZero), Bits(IeeeMinMax.Min(0.0, NegZero)));
        Assert.Equal(Bits(0.0), Bits(IeeeMinMax.Min(0.0, 0.0)));
        Assert.True(double.IsNaN(IeeeMinMax.Max(double.NaN, 1.0)));
        Assert.True(double.IsNaN(IeeeMinMax.Min(1.0, double.NaN)));
        Assert.Equal(1.0, IeeeMinMax.MaxNumber(double.NaN, 1.0));
        Assert.Equal(1.0, IeeeMinMax.MinNumber(1.0, double.NaN));
        Assert.Equal(Bits(NegZero), Bits(IeeeMinMax.MinNumber(0.0, NegZero)));
        Assert.Equal(Bits(0.0), Bits(IeeeMinMax.MaxNumber(NegZero, 0.0)));
        Assert.Equal(3.0, IeeeMinMax.Max(-2.0, 3.0));
        Assert.Equal(-2.0, IeeeMinMax.Min(-2.0, 3.0));
    }

    [Fact]
    public void Single_SignedZeroAndNaN()
    {
        Assert.Equal(Bits(0.0f), Bits(IeeeMinMax.Max(NegZeroF, 0.0f)));
        Assert.Equal(Bits(NegZeroF), Bits(IeeeMinMax.Max(NegZeroF, NegZeroF)));
        Assert.Equal(Bits(NegZeroF), Bits(IeeeMinMax.Min(0.0f, NegZeroF)));
        Assert.Equal(Bits(0.0f), Bits(IeeeMinMax.Min(0.0f, 0.0f)));
        Assert.True(float.IsNaN(IeeeMinMax.Max(float.NaN, 1f)));
        Assert.True(float.IsNaN(IeeeMinMax.Min(1f, float.NaN)));
        Assert.Equal(Bits(NegZeroF), Bits(MathF.Min(0.0f, NegZeroF)));   // the net471 MathF polyfill too
        Assert.Equal(Bits(0.0f), Bits(MathF.Max(NegZeroF, 0.0f)));
    }

    [Fact]
    public void CpuEngineFminFmax_KeepTheSignOfZero()
    {
        var cpu = new CpuEngine();
        var a = new Tensor<float>(new[] { NegZeroF, 0.0f, NegZeroF, float.NaN }, new[] { 4 });
        var b = new Tensor<float>(new[] { 0.0f, NegZeroF, NegZeroF, 2f }, new[] { 4 });
        float[] min = cpu.TensorFmin(a, b).ToArray();
        float[] max = cpu.TensorFmax(a, b).ToArray();
        Assert.Equal(new[] { Bits(NegZeroF), Bits(NegZeroF), Bits(NegZeroF), Bits(2f) }, Array.ConvertAll(min, Bits));
        Assert.Equal(new[] { Bits(0.0f), Bits(0.0f), Bits(NegZeroF), Bits(2f) }, Array.ConvertAll(max, Bits));
    }
}
