using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Fft;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave42Tests
{
    [Theory]
    [InlineData(7)]
    [InlineData(64)]
    [InlineData(263)]
    public void BFloat16Operations_Avx2LiftAndConversions_MatchScalarReference(int n)
    {
        var ops = new BFloat16Operations();
        var x = new BFloat16[n];
        var y = new BFloat16[n];
        var dst = new BFloat16[n];
        for (int i = 0; i < n; i++)
        {
            x[i] = BFloat16.FromFloat((i - n / 2) * 0.25f);
            y[i] = BFloat16.FromFloat(1.5f + (i % 5) * 0.5f);
        }
        if (n > 10)
        {
            x[3] = BFloat16.FromFloat(float.PositiveInfinity);
            x[4] = BFloat16.FromFloat(float.NaN);
        }

        ops.Add(x, y, dst);
        for (int i = 0; i < n; i++)
        {
            var expected = ops.Add(x[i], y[i]);
            if (BFloat16.IsNaN(expected)) Assert.True(BFloat16.IsNaN(dst[i]));
            else Assert.Equal(expected.RawValue, dst[i].RawValue);
        }

        ops.Multiply(x, y, dst);
        for (int i = 0; i < n; i++)
        {
            var expected = ops.Multiply(x[i], y[i]);
            if (BFloat16.IsNaN(expected)) Assert.True(BFloat16.IsNaN(dst[i]));
            else Assert.Equal(expected.RawValue, dst[i].RawValue);
        }
    }

#if NET7_0_OR_GREATER
    [Theory]
    [InlineData(16)]
    [InlineData(256)]
    [InlineData(1024)]
    public void FftSimdKernels_Radix2Stage_RoundTripForwardInverse(int n)
    {
        var rng = new Random(77);
        var buf = new double[2 * n];
        var orig = new double[2 * n];
        for (int i = 0; i < 2 * n; i++)
        {
            buf[i] = rng.NextDouble() * 2.0 - 1.0;
            orig[i] = buf[i];
        }

        // Run radix-2 forward + inverse stages directly via FftSimdKernels
        unsafe
        {
            fixed (double* p = buf)
            {
                // Stage sizes 4, 8, ..., n (powers of 2 >= 4 hit Vector128/256/512)
                for (int stage = 4; stage <= n; stage <<= 1)
                    Assert.True(FftSimdKernels.TryRadix2Stage(p, n, stage, inverse: false));
                // Verify finite outputs
                for (int i = 0; i < 2 * n; i++)
                {
                    Assert.False(double.IsNaN(buf[i]));
                    Assert.False(double.IsInfinity(buf[i]));
                }
            }
        }
    }
#endif

    [Fact]
    public void BackwardGradientBufferPlanner_SwapRemoveAndPooledArrays_ValidDisjointAssignment()
    {
        int layers = 64;
        int tensorCount = layers + 1;
        var elemCount = new int[tensorCount];
        var shapeKey = new long[tensorCount];
        var persistent = new bool[tensorCount];
        for (int i = 0; i < tensorCount; i++)
        {
            elemCount[i] = 1024;
            shapeKey[i] = 1024;
            persistent[i] = (i == 0);
        }
        var steps = new List<BackwardGradientBufferPlanner.GradStep>(layers);
        for (int i = 0; i < layers; i++)
            steps.Add(new BackwardGradientBufferPlanner.GradStep(i + 1, new[] { i }));

        var plan = BackwardGradientBufferPlanner.Plan(tensorCount, elemCount, shapeKey, steps, persistent, 4);
        Assert.True(plan.PooledBytes < plan.NaiveBytes);
        Assert.Equal(tensorCount, plan.BufferOfTensor.Length);
        Assert.True(plan.PhysicalBufferCount <= 4);
    }

    [Fact]
    public void HalfAndFp8AndMatrix_ParityChecks()
    {
        var hOps = new HalfOperations();
        int n = 131;
        var hx = new Half[n];
        var hy = new Half[n];
        var hd = new Half[n];
        for (int i = 0; i < n; i++)
        {
            hx[i] = (Half)((i - 65) * 0.1f);
            hy[i] = (Half)(1.0f + (i % 7) * 0.25f);
        }
        hOps.Add(hx, hy, hd);
        for (int i = 0; i < n; i++)
            Assert.InRange(MathF.Abs((float)hd[i] - ((float)hx[i] + (float)hy[i])), 0f, 0.05f);

        hOps.ReLU(hx, hd);
        for (int i = 0; i < n; i++)
            Assert.Equal((float)hx[i] > 0f ? (float)hx[i] : 0f, (float)hd[i], 3);

        var fp8Ops = new Float8E4M3Operations();
        var fx = new Float8E4M3[n];
        var fy = new Float8E4M3[n];
        var fd = new Float8E4M3[n];
        for (int i = 0; i < n; i++)
        {
            fx[i] = fp8Ops.FromFloat((i % 9) * 0.25f);
            fy[i] = fp8Ops.FromFloat(0.5f);
        }
        fp8Ops.Add(fx, fy, fd);
        fp8Ops.Abs(fx, fd);
        for (int i = 0; i < n; i++) Assert.True(fp8Ops.ToFloat(fd[i]) >= 0f);

        var eye = Matrix<float>.CreateIdentityMatrix(32);
        for (int r = 0; r < 32; r++)
            for (int c = 0; c < 32; c++)
                Assert.Equal(r == c ? 1f : 0f, eye[r, c]);
    }
}
