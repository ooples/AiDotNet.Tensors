using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class FastWalshHadamardTests
{
    private readonly CpuEngine _engine = new();

    private static float[] MakeDeterministicFloat(int count, int seed = 42)
    {
        var rng = new Random(seed);
        var data = new float[count];
        for (int i = 0; i < count; i++)
            data[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
        return data;
    }

    private static double[] MakeDeterministicDouble(int count, int seed = 123)
    {
        var rng = new Random(seed);
        var data = new double[count];
        for (int i = 0; i < count; i++)
            data[i] = rng.NextDouble() * 4.0 - 2.0;
        return data;
    }

    [Fact]
    public void Fwht_BlockSize2And4_MatchesClosedFormHadamardMatrix()
    {
        // H_2 / sqrt(2) * [1, 3] = [4, -2] / sqrt(2)
        var x2 = new Tensor<double>(new[] { 1.0, 3.0, -2.0, 5.0 }, new[] { 4 });
        var y2 = _engine.TensorFastWalshHadamard(x2, blockSize: 2, axis: -1);
        double invSqrt2 = 1.0 / Math.Sqrt(2.0);
        double[] expected2 = { 4.0 * invSqrt2, -2.0 * invSqrt2, 3.0 * invSqrt2, -7.0 * invSqrt2 };
        for (int i = 0; i < expected2.Length; i++)
            Assert.Equal(expected2[i], y2[i], 12);

        // H_4 / 2 * [1, 2, 3, 4] = [10, -2, -4, 0] / 2 = [5, -1, -2, 0]
        var x4 = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 4.0 }, new[] { 4 });
        var y4 = _engine.TensorFastWalshHadamard(x4, blockSize: 4, axis: 0);
        double[] expected4 = { 5.0, -1.0, -2.0, 0.0 };
        for (int i = 0; i < expected4.Length; i++)
            Assert.Equal(expected4[i], y4[i], 12);
    }

    [Theory]
    [InlineData(2)]
    [InlineData(4)]
    [InlineData(8)]
    [InlineData(16)]
    [InlineData(64)]
    public void Fwht_Involutory_And_NormPreserving_Float(int blockSize)
    {
        int len = blockSize * 3;
        var input = new Tensor<float>(MakeDeterministicFloat(2 * len, seed: blockSize), new[] { 2, len });
        var transformed = _engine.TensorFastWalshHadamard(input, blockSize: blockSize, axis: -1);
        var roundTrip = _engine.TensorFastWalshHadamard(transformed, blockSize: blockSize, axis: -1);

        Assert.Equal(input.Shape.ToArray(), transformed.Shape.ToArray());

        double normIn = 0.0;
        double normOut = 0.0;
        for (int i = 0; i < input.Length; i++)
        {
            Assert.True(Math.Abs(input[i] - roundTrip[i]) < 1e-5f,
                $"Involutory mismatch at {i}: expected {input[i]}, got {roundTrip[i]}");
            normIn += (double)input[i] * input[i];
            normOut += (double)transformed[i] * transformed[i];
        }

        Assert.True(Math.Abs(Math.Sqrt(normIn) - Math.Sqrt(normOut)) < 1e-4,
            $"Norm mismatch: in={Math.Sqrt(normIn)}, out={Math.Sqrt(normOut)}");
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(-1)]
    [InlineData(-2)]
    [InlineData(-3)]
    public void Fwht_MultiAxis_3D_InvolutoryAndNormPreserving(int axis)
    {
        var input = new Tensor<double>(MakeDeterministicDouble(8 * 8 * 8, seed: 100 + axis), new[] { 8, 8, 8 });
        var y = _engine.TensorFastWalshHadamard(input, blockSize: 4, axis: axis);
        var roundTrip = _engine.TensorFastWalshHadamard(y, blockSize: 4, axis: axis);

        double normIn = 0.0;
        double normOut = 0.0;
        for (int i = 0; i < input.Length; i++)
        {
            Assert.True(Math.Abs(input[i] - roundTrip[i]) < 1e-12,
                $"Axis {axis} mismatch at {i}: expected {input[i]}, got {roundTrip[i]}");
            normIn += input[i] * input[i];
            normOut += y[i] * y[i];
        }

        Assert.True(Math.Abs(Math.Sqrt(normIn) - Math.Sqrt(normOut)) < 1e-11);
    }

    [Fact]
    public void Fwht_NonContiguousTransposedInput_IsInvolutory()
    {
        var baseTensor = new Tensor<float>(MakeDeterministicFloat(16 * 8, seed: 77), new[] { 16, 8 });
        // Tensor.Transpose is a strided view; TensorTranspose would return a contiguous copy.
        var transposed = baseTensor.Transpose(new[] { 1, 0 });
        Assert.False(transposed.IsContiguous);
        var y = _engine.TensorFastWalshHadamard(transposed, blockSize: 8, axis: -1);
        var rt = _engine.TensorFastWalshHadamard(y, blockSize: 8, axis: -1);

        var tContig = transposed.Contiguous();
        for (int i = 0; i < tContig.Length; i++)
            Assert.True(Math.Abs(tContig[i] - rt[i]) < 1e-5f);
    }

    [Fact]
    public void Fwht_AutodiffBackward_MatchesSelfAdjointAndFiniteDifference()
    {
        var x = new Tensor<double>(MakeDeterministicDouble(2 * 8, seed: 314), new[] { 2, 8 });
        var weights = new Tensor<double>(MakeDeterministicDouble(2 * 8, seed: 271), new[] { 2, 8 });

        Tensor<double> gradX;
        using (var tape = new GradientTape<double>())
        {
            var y = _engine.TensorFastWalshHadamard(x, blockSize: 4, axis: -1);
            var weighted = _engine.TensorMultiply(y, weights);
            var loss = _engine.ReduceSum(weighted, null, false);
            var grads = tape.ComputeGradients(loss, new[] { x });
            gradX = grads[x];
        }

        // Self-adjoint identity: d(sum(w * H x))/dx = H^T w = H w
        var expected = _engine.TensorFastWalshHadamard(weights, blockSize: 4, axis: -1);
        for (int i = 0; i < x.Length; i++)
            Assert.True(Math.Abs(gradX[i] - expected[i]) < 1e-12,
                $"Self-adjoint gradient mismatch at {i}: got {gradX[i]}, expected {expected[i]}");

        // Central finite-difference check
        const double eps = 1e-6;
        for (int i = 0; i < x.Length; i++)
        {
            var xPlus = x.Clone();
            var xMinus = x.Clone();
            xPlus[i] += eps;
            xMinus[i] -= eps;

            var yPlus = _engine.TensorFastWalshHadamard(xPlus, blockSize: 4, axis: -1);
            var yMinus = _engine.TensorFastWalshHadamard(xMinus, blockSize: 4, axis: -1);
            double lPlus = 0.0;
            double lMinus = 0.0;
            for (int k = 0; k < x.Length; k++)
            {
                lPlus += yPlus[k] * weights[k];
                lMinus += yMinus[k] * weights[k];
            }
            double fd = (lPlus - lMinus) / (2.0 * eps);
            Assert.True(Math.Abs(gradX[i] - fd) < 1e-7,
                $"Finite-difference gradient mismatch at {i}: analytic={gradX[i]}, fd={fd}");
        }
    }

    [Fact]
    public void Fwht_Validation_ThrowsOnInvalidArguments()
    {
        var x = new Tensor<float>(new float[12], new[] { 12 });
#pragma warning disable CS8625
        Assert.Throws<ArgumentNullException>(() => _engine.TensorFastWalshHadamard<float>(null, 4, -1));
#pragma warning restore CS8625
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.TensorFastWalshHadamard(x, blockSize: 1, axis: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.TensorFastWalshHadamard(x, blockSize: 3, axis: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.TensorFastWalshHadamard(x, blockSize: 0, axis: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.TensorFastWalshHadamard(x, blockSize: 4, axis: 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.TensorFastWalshHadamard(x, blockSize: 4, axis: -2));
        Assert.Throws<ArgumentException>(() => _engine.TensorFastWalshHadamard(x, blockSize: 8, axis: -1));
    }

    [Fact]
    public void Fwht_IntegerElementType_IsRejectedRatherThanScaledToZero()
    {
        // 1/sqrt(4) = 0.5 rounds to 0 in Int32, which would turn [1, 2, 3, 4] into zeros instead of [5, -1, -2, 0].
        var x = new Tensor<int>(new[] { 1, 2, 3, 4 }, new[] { 4 });
        var error = Assert.Throws<NotSupportedException>(() => _engine.TensorFastWalshHadamard(x, blockSize: 4));
        Assert.Contains("Int32", error.Message);
    }

    [Fact]
    public void Fwht_Complex_TransformsBothParts()
    {
        // Real parts [1, 2, 3, 4] and imaginary parts [-2, 0, 5, 1], block 4: each part is H4·v / 2 on its own.
        double[] re = { 1, 2, 3, 4 }, im = { -2, 0, 5, 1 };
        var x = new Tensor<Complex<double>>(Enumerable.Range(0, 4).Select(i => new Complex<double>(re[i], im[i])).ToArray(), new[] { 4 });
        var y = _engine.TensorFastWalshHadamard(x, blockSize: 4).ToArray();
        int[,] h = { { 1, 1, 1, 1 }, { 1, -1, 1, -1 }, { 1, 1, -1, -1 }, { 1, -1, -1, 1 } };
        for (int k = 0; k < 4; k++)
        {
            double er = 0, ei = 0;
            for (int j = 0; j < 4; j++) { er += h[k, j] * re[j]; ei += h[k, j] * im[j]; }
            Assert.Equal(er / 2, y[k].Real, 12);
            Assert.Equal(ei / 2, y[k].Imaginary, 12);
        }
    }

    [Fact]
    public void Fwht_ComplexOfFloat8_WidensEachComponent()
    {
        // 64 values of (8, -8): each component's unnormalized first coefficient is +-512, past Float8E4M3's 448.
        var v = new Complex<Float8E4M3>(Float8E4M3.FromFloat(8f), Float8E4M3.FromFloat(-8f));
        var x = new Tensor<Complex<Float8E4M3>>(Enumerable.Repeat(v, 64).ToArray(), new[] { 64 });
        var y = _engine.TensorFastWalshHadamard(x, blockSize: 64).ToArray();
        Assert.Equal(64f, y[0].Real.ToFloat());
        Assert.Equal(-64f, y[0].Imaginary.ToFloat());
        for (int i = 1; i < y.Length; i++) { Assert.Equal(0f, y[i].Real.ToFloat()); Assert.Equal(0f, y[i].Imaginary.ToFloat()); }
    }

    [Fact]
    public void Fwht_Float8_DoesNotSaturateTheUnnormalizedSums()
    {
        // 64 values of 8: the unnormalized first coefficient is 512, past Float8E4M3's 448; normalized it is 64.
        var x = new Tensor<Float8E4M3>(Enumerable.Repeat(Float8E4M3.FromFloat(8f), 64).ToArray(), new[] { 64 });
        var y = _engine.TensorFastWalshHadamard(x, blockSize: 64).ToArray();
        Assert.Equal(64f, y[0].ToFloat());
        for (int i = 1; i < y.Length; i++) Assert.Equal(0f, y[i].ToFloat());
    }

    [Fact]
    public void Fwht_Float8_LargeBlockKeepsAScaleTheTypeCannotHold()
    {
        // 1/sqrt(8192) underflows Float8E4M3; 8192 values of 1/64 still transform to sqrt(8192)/64 ~ 1.414 first.
        var x = new Tensor<Float8E4M3>(Enumerable.Repeat(Float8E4M3.FromFloat(0.015625f), 8192).ToArray(), new[] { 8192 });
        var y = _engine.TensorFastWalshHadamard(x, blockSize: 8192).ToArray();
        Assert.Equal(Float8E4M3.FromFloat((float)(Math.Sqrt(8192) / 64)).ToFloat(), y[0].ToFloat());
    }

    [Theory]
    [InlineData(0.0, 1.0, 2.0)]
    [InlineData(0.25, 2.0, 4.0)]
    [InlineData(0.5, 3.0, 6.0)]
    [InlineData(0.75, 4.0, 8.0)]
    [InlineData(1.0, 5.0, 10.0)]
    public void TensorQuantile_LinearInterpolation_And_KeepDim(double q, double expectedRow0, double expectedRow1)
    {
        var x = new Tensor<double>(new[]
        {
            5.0, 1.0, 3.0, 2.0, 4.0,
            10.0, 6.0, 2.0, 8.0, 4.0
        }, new[] { 2, 5 });

        var res = _engine.TensorQuantile(x, q, dim: -1, keepDim: false);
        Assert.Equal(new[] { 2 }, res.Shape.ToArray());
        Assert.Equal(expectedRow0, res[0], 12);
        Assert.Equal(expectedRow1, res[1], 12);

        var resKeep = _engine.TensorQuantile(x, q, dim: -1, keepDim: true);
        Assert.Equal(new[] { 2, 1 }, resKeep.Shape.ToArray());
        Assert.Equal(expectedRow0, resKeep[0], 12);
        Assert.Equal(expectedRow1, resKeep[1], 12);
    }

    [Fact]
    public void TensorQuantile_Axis0_And_InvalidQ()
    {
        var x = new Tensor<double>(new[] { 4.0, 1.0, 8.0, 3.0, 2.0, 5.0 }, new[] { 3, 2 });
        var q50 = _engine.TensorQuantile(x, 0.5, dim: 0, keepDim: false);
        Assert.Equal(new[] { 2 }, q50.Shape.ToArray());
        Assert.Equal(4.0, q50[0], 12);
        Assert.Equal(3.0, q50[1], 12);

        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.TensorQuantile(x, -0.01, dim: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => _engine.TensorQuantile(x, 1.01, dim: 0));
    }
}
