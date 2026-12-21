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
    [SkippableTheory]
    [InlineData(16, false)]
    [InlineData(256, false)]
    [InlineData(1024, false)]
    [InlineData(16, true)]
    [InlineData(1024, true)]
    public void FftSimdKernels_Radix2Stage_MatchesScalarButterfly(int n, bool inverse)
    {
        // Every SIMD stage path needs at least SSE2; elsewhere TryRadix2Stage correctly declines.
        Skip.IfNot(FftSimdKernels.Sse2Supported, "no x86 SIMD on this runtime");

        var rng = new Random(77);
        var buf = new double[2 * n];
        for (int i = 0; i < 2 * n; i++) buf[i] = rng.NextDouble() * 2.0 - 1.0;
        var reference = (double[])buf.Clone();

        // Stage sizes 4, 8, ..., n (powers of 2 >= 4 hit Vector128/256/512), each checked against an
        // independent scalar radix-2 butterfly with directly evaluated twiddles.
        for (int stage = 4; stage <= n; stage <<= 1)
        {
            unsafe
            {
                fixed (double* p = buf)
                    Assert.True(FftSimdKernels.TryRadix2Stage(p, n, stage, inverse));
            }
            ScalarRadix2Stage(reference, n, stage, inverse);
            for (int i = 0; i < 2 * n; i++)
                Assert.True(Math.Abs(buf[i] - reference[i]) <= 1e-9 * (1.0 + Math.Abs(reference[i])),
                    $"stage {stage}, index {i}: SIMD {buf[i]} vs scalar {reference[i]}");
        }
    }

    private static void ScalarRadix2Stage(double[] buf, int n, int stageSize, bool inverse)
    {
        int half = stageSize / 2;
        double sign = inverse ? 1.0 : -1.0;
        for (int start = 0; start < n; start += stageSize)
        {
            for (int k = 0; k < half; k++)
            {
                double angle = sign * 2.0 * Math.PI * k / stageSize;
                double wRe = Math.Cos(angle), wIm = Math.Sin(angle);
                int e = 2 * (start + k), o = 2 * (start + k + half);
                double tRe = wRe * buf[o] - wIm * buf[o + 1];
                double tIm = wRe * buf[o + 1] + wIm * buf[o];
                double eRe = buf[e], eIm = buf[e + 1];
                buf[e] = eRe + tRe; buf[e + 1] = eIm + tIm;
                buf[o] = eRe - tRe; buf[o + 1] = eIm - tIm;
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
            fx[i] = fp8Ops.FromFloat(((i % 9) - 4) * 0.25f);   // -1 .. 1 in quarter steps, all exact in E4M3
            fy[i] = fp8Ops.FromFloat(0.5f);
        }
        fp8Ops.Add(fx, fy, fd);
        for (int i = 0; i < n; i++) Assert.Equal(((i % 9) - 4) * 0.25f + 0.5f, fp8Ops.ToFloat(fd[i]));
        fp8Ops.Abs(fx, fd);
        for (int i = 0; i < n; i++) Assert.Equal(Math.Abs(((i % 9) - 4) * 0.25f), fp8Ops.ToFloat(fd[i]));

        var eye = Matrix<float>.CreateIdentityMatrix(32);
        for (int r = 0; r < 32; r++)
            for (int c = 0; c < 32; c++)
                Assert.Equal(r == c ? 1f : 0f, eye[r, c]);
    }
}
