using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

[Collection("CompilationGlobalState")]
public class CpuTanhPrecisionTests
{
    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(3)]
    [InlineData(4)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(17)]
    [InlineData(33)]
    public unsafe void ScalarAndVectorLanesPreserveTinyInputsAndSaturation(int length)
    {
        double[] cases =
        {
            0.0, -0.0, double.Epsilon, -double.Epsilon, 2e-30, -1e-17, 1e-10, -1e-10,
            12.95, -12.95, 18.95, -19, 19.2, -19.2, double.MaxValue, -double.MaxValue,
            double.PositiveInfinity, double.NegativeInfinity, double.NaN,
        };
        var source = new double[length];
        var output = new double[length];
        for (int offset = 0; offset < cases.Length; offset++)
        {
            for (int i = 0; i < length; i++)
                source[i] = cases[(i + offset) % cases.Length];
            fixed (double* src = source)
            fixed (double* dst = output)
                SimdKernels.TanhUnsafe(src, dst, length);

            SimdKernels.Tanh(source, source);
            for (int i = 0; i < length; i++)
            {
                var expected = Math.Tanh(cases[(i + offset) % cases.Length]);
                if (double.IsNaN(expected))
                {
                    Assert.True(double.IsNaN(source[i]));
                    Assert.True(double.IsNaN(output[i]));
                    continue;
                }
                Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(source[i]));
                Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(output[i]));
            }
        }
    }

    [Fact]
    public void EagerTanhRetainsDoublePrecisionAcrossTheRecoveryBranch()
    {
        var cpu = new CpuEngine();
        using var input = new Tensor<double>(new[] { 8193 });
        for (int i = 0; i < input.Length; i++)
            input[i] = (i - 4096) / 1024.0;
        using var actual = cpu.TensorTanh(input);
        for (int i = 0; i < input.Length; i++)
        {
            var expected = Math.Tanh(input[i]);
            long ulps = Math.Abs(BitConverter.DoubleToInt64Bits(expected) - BitConverter.DoubleToInt64Bits(actual[i]));
            Assert.InRange(ulps, 0L, 3L);
        }
    }

    [Fact]
    public void SmallTailProbabilitiesAndTheirGradientsSurviveEagerAndCompiledTraining()
    {
        // Independently rounded at 95 decimal digits using (exp(2x)-1)/(exp(2x)+1).
        // A single lost bit changes the small one-sided probability (1-tanh(x))/2.
        double[] x = { 8, 9.91, 12.5, 12.95, 13.452, 14, 16.2, 17, 18, 18.95 };
        double[] y =
        {
            0.9999997749296758, 0.9999999950647022, 0.9999999999722241, 0.9999999999887071,
            0.9999999999958622, 0.9999999999986171, 0.999999999999983, 0.9999999999999966,
            0.9999999999999996, 0.9999999999999999,
        };
        var cpu = new CpuEngine();
        using var input = new Tensor<double>(new[] { x.Length * 2 });
        using var ones = new Tensor<double>(new[] { input.Length });
        for (int i = 0; i < input.Length; i++)
        {
            input[i] = (i % 2 == 0 ? 1 : -1) * x[i / 2];
            ones[i] = 1;
        }

        using var actual = cpu.TensorTanh(input);
        using var backward = cpu.TanhBackward(ones, actual);
        ICompiledTrainingPlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            _ = cpu.ReduceSum(cpu.TensorTanh(input), null);
            plan = scope.CompileTraining(new[] { input });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0);
            _ = plan.Step();
            Tensor<double> gradient = input.Grad ?? throw new InvalidOperationException("Tanh did not produce an input gradient.");
            for (int i = 0; i < input.Length; i++)
            {
                var magnitude = y[i / 2];
                var expected = (i % 2 == 0 ? 1 : -1) * magnitude;
                Assert.Equal(BitConverter.DoubleToInt64Bits(expected), BitConverter.DoubleToInt64Bits(actual[i]));
                var derivative = 1 - magnitude * magnitude;
                Assert.Equal(derivative, backward[i]);
                Assert.Equal(derivative, gradient[i]);
            }
        }
    }
}
