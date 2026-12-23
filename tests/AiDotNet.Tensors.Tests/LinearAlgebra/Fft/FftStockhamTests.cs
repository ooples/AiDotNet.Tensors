// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Numerics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Fft;
using Xunit;

namespace AiDotNet.Tensors.Tests.LinearAlgebra.FftTests;

/// <summary>The power-of-two transform against the sum that defines it, for every pass layout and the split of long signals.</summary>
public class FftStockhamTests
{
    private static double[] Values(int count, int seed)
    {
        var random = new Random(seed);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = random.NextDouble() - 0.5;
        return values;
    }

    // Sum over t of x[t] exp(-+2 pi i k t / n), t k reduced modulo n so that the angle stays exact.
    private static Complex Bin(double[] x, int n, long k, bool inverse)
    {
        Complex sum = Complex.Zero;
        for (int t = 0; t < n; t++)
        {
            double angle = (inverse ? 2.0 : -2.0) * Math.PI * (k * t % n) / n;
            sum += new Complex(x[2 * t], x[(2 * t) + 1]) * new Complex(Math.Cos(angle), Math.Sin(angle));
        }

        return sum;
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Every_bin_is_the_defining_sum(bool inverse)
    {
        for (int n = 2; n <= 512; n *= 2)
        {
            double[] x = Values(2 * n, n), y = (double[])x.Clone();
            FftStockham.Transform(y, n, inverse);
            for (int k = 0; k < n; k++)
            {
                Complex expected = Bin(x, n, k, inverse);
                Assert.Equal(expected.Real, y[2 * k], 1e-12);
                Assert.Equal(expected.Imaginary, y[(2 * k) + 1], 1e-12);
            }
        }
    }

    // From 2^16 values on the transform is split into columns and rows, of equal and of unequal numbers.
    [Theory]
    [InlineData(1 << 16, false)]
    [InlineData(1 << 16, true)]
    [InlineData(1 << 17, false)]
    [InlineData(1 << 17, true)]
    public void A_long_transform_matches_the_defining_sum_and_is_undone_by_its_inverse(int n, bool inverse)
    {
        double[] x = Values(2 * n, 3), y = (double[])x.Clone();
        FftStockham.Transform(y, n, inverse);
        foreach (int k in new[] { 0, 1, 255, 256, 257, 4097, 31415, n / 2, n - 1 })
        {
            Complex expected = Bin(x, n, k, inverse);
            Assert.Equal(expected.Real, y[2 * k], 1e-9);
            Assert.Equal(expected.Imaginary, y[(2 * k) + 1], 1e-9);
        }

        FftStockham.Transform(y, n, !inverse);
        for (int i = 0; i < x.Length; i++) Assert.Equal(x[i], y[i] / n, 1e-13);
    }

    [Fact]
    public void The_real_transform_is_the_first_half_of_the_complex_one()
    {
        for (int n = 2; n <= 1 << 17; n *= n < 1024 ? 2 : 8)
        {
            double[] signal = Values(n, 5 + n), half = new double[n + 2], full = new double[2 * n];
            signal.CopyTo(half, 0);
            for (int i = 0; i < n; i++) full[2 * i] = signal[i];
            FftStockham.RealForward(half, n);
            FftStockham.Transform(full, n, inverse: false);
            for (int i = 0; i < half.Length; i++) Assert.Equal(full[i], half[i], 1e-10);
        }
    }

    // Rows of a batch, a length padded to the next power of two, and float input widened to double.
    [Fact]
    public void The_engine_gives_each_row_its_half_spectrum()
    {
        var engine = new CpuEngine();
        double[] data = Values(3 * 100, 9);
        var wide = engine.RFFT(new Tensor<double>((double[])data.Clone(), new[] { 3, 100 })).ToArray();
        var narrow = engine.RFFT(new Tensor<float>(Array.ConvertAll(data, value => (float)value), new[] { 3, 100 })).ToArray();
        Assert.Equal(3 * 130, wide.Length);
        for (int row = 0; row < 3; row++)
        {
            var padded = new double[256];
            for (int i = 0; i < 100; i++) padded[2 * i] = data[(row * 100) + i];
            for (int k = 0; k <= 64; k++)
            {
                Complex expected = Bin(padded, 128, k, inverse: false);
                Assert.Equal(expected.Real, wide[(row * 130) + (2 * k)], 1e-12);
                Assert.Equal(expected.Imaginary, wide[(row * 130) + (2 * k) + 1], 1e-12);
                Assert.True(Math.Abs(expected.Real - narrow[(row * 130) + (2 * k)]) < 1e-5);
                Assert.True(Math.Abs(expected.Imaginary - narrow[(row * 130) + (2 * k) + 1]) < 1e-5);
            }
        }
    }

    [Theory]
    [InlineData(64)]
    [InlineData(100)]
    public void The_engine_transform_and_its_inverse_agree_with_the_defining_sum(int n)
    {
        var engine = new CpuEngine();
        double[] re = Values(n, 1), im = Values(n, 2), x = new double[2 * n];
        for (int i = 0; i < n; i++) (x[2 * i], x[(2 * i) + 1]) = (re[i], im[i]);
        engine.FFT(new Tensor<double>(re, new[] { n }), new Tensor<double>(im, new[] { n }), out var real, out var imaginary);
        double[] r = real.ToArray(), j = imaginary.ToArray();
        for (int k = 0; k < n; k++)
        {
            Complex expected = Bin(x, n, k, inverse: false);
            Assert.Equal(expected.Real, r[k], 1e-11);
            Assert.Equal(expected.Imaginary, j[k], 1e-11);
        }

        engine.IFFT(real, imaginary, out var backReal, out var backImaginary);
        double[] a = backReal.ToArray(), b = backImaginary.ToArray();
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(re[i], a[i], 1e-12);
            Assert.Equal(im[i], b[i], 1e-12);
        }
    }
}
