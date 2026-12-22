using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Fft;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave43Tests
{
    [Theory]
    [InlineData(0.0f)]
    [InlineData(0.5f)]
    [InlineData(0.75f)]
    [InlineData(1.0f)]
    public void SmoothQuant_ComputeApplyAndAbsMax_MatchesReference(float alpha)
    {
        int batch = 19, outC = 23, inC = 67;
        var rng = new Random(4301);
        var act = new float[batch * inC];
        var w = new float[outC * inC];
        for (int i = 0; i < act.Length; i++) act[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        float[] actMax = SmoothQuant.PerColumnAbsMax(act, batch, inC);
        float[] wMax = SmoothQuant.PerColumnAbsMax(w, outC, inC);

        for (int j = 0; j < inC; j++)
        {
            float expA = 0f;
            for (int r = 0; r < batch; r++) expA = Math.Max(expA, Math.Abs(act[r * inC + j]));
            Assert.Equal(expA, actMax[j], 5);

            float expW = 0f;
            for (int r = 0; r < outC; r++) expW = Math.Max(expW, Math.Abs(w[r * inC + j]));
            Assert.Equal(expW, wMax[j], 5);
        }

        float[] s = SmoothQuant.ComputeSmoothingFactor(actMax, wMax, alpha, 1e-5f);
        for (int j = 0; j < inC; j++)
        {
            float ax = Math.Max(actMax[j], 1e-5f);
            float wx = Math.Max(wMax[j], 1e-5f);
            float expected = (float)(Math.Pow(ax, alpha) / Math.Pow(wx, 1.0 - alpha));
            if (expected < 1e-5f) expected = 1e-5f;
            if (expected > 1e5f) expected = 1e5f;
            Assert.InRange(Math.Abs(s[j] - expected), 0f, Math.Max(1e-5f, Math.Abs(expected) * 1e-5f));
        }

        // Algebraic invariance: X * W^T == (X * diag(1/s)) * (diag(s) * W^T)
        var actScaled = (float[])act.Clone();
        var wScaled = (float[])w.Clone();
        SmoothQuant.ApplyToActivations(actScaled, batch, inC, s);
        SmoothQuant.ApplyToWeights(wScaled, outC, inC, s);

        for (int r = 0; r < batch; r++)
        {
            for (int o = 0; o < outC; o++)
            {
                double origDot = 0, scaledDot = 0;
                for (int j = 0; j < inC; j++)
                {
                    origDot += (double)act[r * inC + j] * w[o * inC + j];
                    scaledDot += (double)actScaled[r * inC + j] * wScaled[o * inC + j];
                }
                Assert.True(Math.Abs(origDot - scaledDot) < 1e-4, $"Mismatch at ({r},{o}): {origDot} vs {scaledDot}");
            }
        }
    }

    [Theory]
    [InlineData(1, true)]
    [InlineData(64, true)]
    [InlineData(65, false)]
    public void Windows_AllStandardWindows_FloatAndDouble_MatchFormula(int length, bool periodic)
    {
        var hannF = Windows.Hann<float>(length, periodic);
        var hannD = Windows.Hann<double>(length, periodic);
        var hammF = Windows.Hamming<float>(length, periodic);
        var blackF = Windows.Blackman<float>(length, periodic);
        var nuttF = Windows.Nuttall<float>(length, periodic);
        var bartF = Windows.Bartlett<float>(length, periodic);
        var cosF = Windows.Cosine<float>(length, periodic);
        var gaussF = Windows.Gaussian<float>(length, 10.0, periodic);
        var expF = Windows.Exponential<float>(length, null, 8.0, periodic);
        var kaisF = Windows.Kaiser<float>(length, 8.6, periodic);

        Assert.Equal(length, hannF.Length);
        Assert.Equal(length, kaisF.Length);

        if (length == 1)
        {
            Assert.Equal(0f, hannF[0], 5);
            Assert.Equal(1f, bartF[0], 5);
            Assert.Equal(1f, kaisF[0], 5);
            return;
        }

        int m = periodic ? length : length - 1;
        for (int i = 0; i < length; i++)
        {
            double angle = 2.0 * Math.PI * i / m;
            double expHann = 0.5 - 0.5 * Math.Cos(angle);
            Assert.True(Math.Abs(hannF[i] - (float)expHann) < 1e-6f);
            Assert.True(Math.Abs(hannD[i] - expHann) < 1e-12);

            double expHamm = 0.54 - 0.46 * Math.Cos(angle);
            Assert.True(Math.Abs(hammF[i] - (float)expHamm) < 1e-6f);

            double expBlack = 0.42 - 0.5 * Math.Cos(angle) + 0.08 * Math.Cos(2.0 * angle);
            Assert.True(Math.Abs(blackF[i] - (float)expBlack) < 1e-6f);

            double expNutt = 0.3635819 - 0.4891775 * Math.Cos(angle) + 0.1365995 * Math.Cos(2.0 * angle) - 0.0106411 * Math.Cos(3.0 * angle);
            Assert.True(Math.Abs(nuttF[i] - (float)expNutt) < 1e-6f);

            double expBart = 1.0 - Math.Abs((2.0 * i - m) / (double)m);
            Assert.True(Math.Abs(bartF[i] - (float)expBart) < 1e-6f);

            double expCos = Math.Sin(Math.PI * (i + 0.5) / m);
            Assert.True(Math.Abs(cosF[i] - (float)expCos) < 1e-6f);

            double d = (i - m / 2.0) / 10.0;
            Assert.True(Math.Abs(gaussF[i] - (float)Math.Exp(-0.5 * d * d)) < 1e-6f);

            double c = (length - 1) / 2.0;
            Assert.True(Math.Abs(expF[i] - (float)Math.Exp(-Math.Abs(i - c) / 8.0)) < 1e-6f);

            Assert.InRange(kaisF[i], 0f, 1.0001f);
        }
    }

    [Theory]
    [InlineData(2, 1, 8, 8)]
    [InlineData(2, 16, 1, 1)]
    [InlineData(3, 37, 29, 31)]
    [InlineData(2, 64, 32, 32)]
    public void TensorLayout_NchwNhwcRoundTrip_MatchesExactIndexing(int n, int c, int h, int w)
    {
        var data = new float[n * c * h * w];
        for (int i = 0; i < data.Length; i++) data[i] = (i % 97) * 0.125f - 6f;

        var nchw = new Tensor<float>(data, new[] { n, c, h, w });
        var nhwc = AiDotNet.Tensors.Helpers.TensorLayout.ToNHWC(nchw);

        for (int b = 0; b < n; b++)
            for (int ch = 0; ch < c; ch++)
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                        Assert.Equal(nchw[b, ch, y, x], nhwc[b, y, x, ch]);

        var roundTrip = AiDotNet.Tensors.Helpers.TensorLayout.ToNCHW(nhwc);
        for (int i = 0; i < data.Length; i++)
            Assert.Equal(data[i], roundTrip.AsSpan()[i]);

        var nhwcInto = new Tensor<float>(new[] { n, h, w, c });
        AiDotNet.Tensors.Helpers.TensorLayout.ToNHWCInto(nhwcInto, nchw);
        var nchwInto = new Tensor<float>(new[] { n, c, h, w });
        AiDotNet.Tensors.Helpers.TensorLayout.ToNCHWInto(nchwInto, nhwcInto);
        for (int i = 0; i < data.Length; i++)
            Assert.Equal(data[i], nchwInto.AsSpan()[i]);
    }

    [Fact]
    public void CompiledMlp_MultiLayerAndAliasedSingleLayer_MatchReference()
    {
        var rng = new Random(4302);
        int batch = 16, k0 = 32, h1 = 48, outF = 24;
        var w0 = new float[k0 * h1];
        var b0 = new float[h1];
        var w1 = new float[h1 * outF];
        var b1 = new float[outF];
        var input = new float[batch * k0];
        for (int i = 0; i < w0.Length; i++) w0[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        for (int i = 0; i < b0.Length; i++) b0[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        for (int i = 0; i < w1.Length; i++) w1[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        for (int i = 0; i < b1.Length; i++) b1[i] = (float)(rng.NextDouble() * 0.1 - 0.05);
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var mlp = CompiledMlp.Create(
            new[] { w0, w1 },
            new float[]?[] { b0, b1 },
            new[] { k0, h1 },
            new[] { h1, outF },
            FusedActivationType.ReLU,
            FusedActivationType.None,
            maxBatch: 32);

        var output = new float[batch * outF];
        mlp.Run(input, batch, output);

        for (int r = 0; r < batch; r++)
        {
            var hid = new double[h1];
            for (int j = 0; j < h1; j++)
            {
                double sum = b0[j];
                for (int k = 0; k < k0; k++) sum += (double)input[r * k0 + k] * w0[k * h1 + j];
                hid[j] = sum > 0.0 ? sum : 0.0;
            }
            for (int j = 0; j < outF; j++)
            {
                double sum = b1[j];
                for (int k = 0; k < h1; k++) sum += hid[k] * w1[k * outF + j];
                Assert.True(Math.Abs(output[r * outF + j] - (float)sum) < 1e-4f);
            }
        }

        // Single-layer in-place alias (input == output) must still be safe
        int d = 16;
        var wSq = new float[d * d];
        for (int i = 0; i < wSq.Length; i++) wSq[i] = (float)(rng.NextDouble() * 0.2 - 0.1);
        var single = CompiledMlp.Create(new[] { wSq }, new float[]?[] { null }, new[] { d }, new[] { d }, FusedActivationType.None, FusedActivationType.None, maxBatch: 8);
        var buf = new float[4 * d];
        for (int i = 0; i < buf.Length; i++) buf[i] = (float)(rng.NextDouble() - 0.5);
        var bufCopy = (float[])buf.Clone();
        var refOut = new float[4 * d];
        single.Run(bufCopy, 4, refOut);
        single.Run(buf, 4, buf);
        for (int i = 0; i < refOut.Length; i++)
            Assert.Equal(refOut[i], buf[i], 5);
    }

    [Fact]
    public void CpuVsaOperations_HrrBindShiftedAndBatch_MatchReference()
    {
        var rng = new Random(4303);
        int slots = 12, codeDim = 37;
        var aF = new float[slots * 2 * codeDim];
        var bF = new float[slots * 2 * codeDim];
        for (int i = 0; i < aF.Length; i++)
        {
            aF[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
            bF[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }

        var tA = new Tensor<float>(aF, new[] { slots, 2 * codeDim });
        var tB = new Tensor<float>(bF, new[] { slots, 2 * codeDim });
        var tOut = new Tensor<float>(new[] { slots, 2 * codeDim });
        CpuVsaOperations.HrrBindShifted(tA, tB, slotOffset: 2, tOut);

        var outSpan = tOut.AsSpan();
        for (int t = 0; t < slots; t++)
        {
            int aOff = t * 2 * codeDim;
            int bSlot = t - 2;
            if (bSlot < 0)
            {
                for (int k = 0; k < 2 * codeDim; k++)
                    Assert.Equal(aF[aOff + k], outSpan[aOff + k], 5);
            }
            else
            {
                int bOff = bSlot * 2 * codeDim;
                for (int k = 0; k < codeDim; k++)
                {
                    float ar = aF[aOff + k], ai = aF[aOff + codeDim + k];
                    float br = bF[bOff + k], bi = bF[bOff + codeDim + k];
                    Assert.Equal(ar * br - ai * bi, outSpan[aOff + k], 5);
                    Assert.Equal(ar * bi + ai * br, outSpan[aOff + codeDim + k], 5);
                }
            }
        }

        // Batched HRR bind + unbind for power-of-2 N
        int B = 16, N = 64;
        var xArr = new float[B * N];
        var yArr = new float[B * N];
        for (int i = 0; i < xArr.Length; i++)
        {
            xArr[i] = (float)(rng.NextDouble() * 2.0 - 1.0) / MathF.Sqrt(N);
            yArr[i] = (float)(rng.NextDouble() * 2.0 - 1.0) / MathF.Sqrt(N);
        }
        var xT = new Tensor<float>(xArr, new[] { B, N });
        var yT = new Tensor<float>(yArr, new[] { B, N });
        var boundT = new Tensor<float>(new[] { B, N });
        CpuVsaOperations.HrrBindBatch(xT, yT, boundT);

        // Verify direct circular convolution on row 0 and row B-1
        var boundSpan = boundT.AsSpan();
        foreach (int row in new[] { 0, B - 1 })
        {
            for (int k = 0; k < N; k++)
            {
                double conv = 0;
                for (int j = 0; j < N; j++)
                    conv += (double)xArr[row * N + j] * yArr[row * N + ((k - j + N) % N)];
                Assert.True(Math.Abs(boundSpan[row * N + k] - (float)conv) < 1e-4f,
                    $"HRR bind mismatch at row={row}, k={k}: {boundSpan[row * N + k]} vs {conv}");
            }
        }
    }

    [Theory]
    [InlineData(1, 64, FftNorm.Backward)]
    [InlineData(16, 128, FftNorm.Backward)]
    [InlineData(64, 256, FftNorm.Ortho)]
    [InlineData(32, 64, FftNorm.Forward)]
    public void FftBatchFloat_ForwardInverseRoundTrip_MatchesExact(int batch, int n, FftNorm norm)
    {
        var rng = new Random(4304 + batch + n);
        var input = new float[batch * 2 * n];
        for (int i = 0; i < input.Length; i++)
            input[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var freq = new float[input.Length];
        var recon = new float[input.Length];
        Assert.True(FftBatchFloat.TryTransform(input, 2 * n, freq, 2 * n, batch, n, n, inverse: false, norm));
        Assert.True(FftBatchFloat.TryTransform(freq, 2 * n, recon, 2 * n, batch, n, n, inverse: true, norm));

        for (int i = 0; i < input.Length; i++)
            Assert.True(Math.Abs(input[i] - recon[i]) < 1e-4f, $"FFT round-trip mismatch at {i}: {input[i]} vs {recon[i]}");
    }
}
