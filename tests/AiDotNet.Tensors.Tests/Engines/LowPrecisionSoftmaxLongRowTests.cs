using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Half / BFloat16 softmax-family rows longer than Half's largest finite value (65,504) must still
/// normalise: the exponentials are summed in float (as PyTorch does), never in the storage type.
/// </summary>
/// <remarks>
/// A uniform row of 70,000 zeros has exp-sum 70,000. Summed in Half it overflows to +inf and every
/// output becomes 0; summed in BFloat16 it stalls at 256 (adding 1 no longer changes the value), so
/// every output becomes 1/256. The correct value is 1/70,000 for every element.
/// </remarks>
public sealed class LowPrecisionSoftmaxLongRowTests
{
    private const int Cols = 70_000;
    private const double Expected = 1.0 / Cols;

    private static void AssertUniform(float[] values, double expected, double relTol, string where)
    {
        for (int i = 0; i < values.Length; i += 997)
        {
            Assert.True(Math.Abs(values[i] - expected) <= Math.Abs(expected) * relTol,
                $"{where}: element {i} = {values[i]:R}, expected {expected:R}");
        }
    }

    private static float[] ToFloat(Tensor<Half> t)
    {
        var a = t.ToArray();
        var r = new float[a.Length];
        for (int i = 0; i < a.Length; i++) r[i] = (float)a[i];
        return r;
    }

    private static float[] ToFloat(Tensor<BFloat16> t)
    {
        var a = t.ToArray();
        var r = new float[a.Length];
        for (int i = 0; i < a.Length; i++) r[i] = a[i];
        return r;
    }

    // Half has 10 mantissa bits; 1/70000 sits in the subnormal range, so allow a few percent.
    private const double HalfTol = 0.05;
    private const double Bf16Tol = 0.01;

    [Fact]
    public void HalfSoftmax_LongRow_DoesNotOverflow()
    {
        var engine = new CpuEngine();
        var x = new Tensor<Half>(new[] { 1, Cols });
        AssertUniform(ToFloat(engine.Softmax(x, -1)), Expected, HalfTol, "Softmax<Half>");
        AssertUniform(ToFloat(engine.TensorSoftmax(x, -1)), Expected, HalfTol, "TensorSoftmax<Half>");
        AssertUniform(ToFloat(engine.TensorSoftmin(x, -1)), Expected, HalfTol, "TensorSoftmin<Half>");
        AssertUniform(ToFloat(engine.TensorSoftmaxRows(x)), Expected, HalfTol, "TensorSoftmaxRows<Half>");
        AssertUniform(ToFloat(engine.TensorLogSoftmax(x, -1)), Math.Log(Expected), 0.01, "TensorLogSoftmax<Half>");
        AssertUniform(ToFloat(engine.TensorLogSoftmin(x, -1)), Math.Log(Expected), 0.01, "TensorLogSoftmin<Half>");
    }

    [Fact]
    public void HalfSoftmax_LongNonLastAxis_DoesNotOverflow()
    {
        var engine = new CpuEngine();
        var x = new Tensor<Half>(new[] { Cols, 2 });
        AssertUniform(ToFloat(engine.Softmax(x, 0)), Expected, HalfTol, "Softmax<Half> axis 0");
        AssertUniform(ToFloat(engine.TensorSoftmin(x, 0)), Expected, HalfTol, "TensorSoftmin<Half> axis 0");
    }

    [Fact]
    public void BFloat16Softmax_LongRow_AccumulatesInFloat()
    {
        var engine = new CpuEngine();
        var x = new Tensor<BFloat16>(new[] { 1, Cols });
        AssertUniform(ToFloat(engine.Softmax(x, -1)), Expected, Bf16Tol, "Softmax<BFloat16>");
        AssertUniform(ToFloat(engine.TensorSoftmax(x, -1)), Expected, Bf16Tol, "TensorSoftmax<BFloat16>");
        AssertUniform(ToFloat(engine.TensorSoftmin(x, -1)), Expected, Bf16Tol, "TensorSoftmin<BFloat16>");
        AssertUniform(ToFloat(engine.TensorSoftmaxRows(x)), Expected, Bf16Tol, "TensorSoftmaxRows<BFloat16>");
        AssertUniform(ToFloat(engine.TensorLogSoftmax(x, -1)), Math.Log(Expected), 0.01, "TensorLogSoftmax<BFloat16>");
        AssertUniform(ToFloat(engine.TensorLogSoftmin(x, -1)), Math.Log(Expected), 0.01, "TensorLogSoftmin<BFloat16>");
    }
}
