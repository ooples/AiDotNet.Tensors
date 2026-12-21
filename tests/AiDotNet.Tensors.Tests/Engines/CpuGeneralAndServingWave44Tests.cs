using System;
using System.IO;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Fft;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave44Tests
{
    [Fact]
    public void SimdRandom_NextFloats_MatchesNextDoublesBitExact()
    {
        var r1 = new SimdRandom(4401);
        var r2 = new SimdRandom(4401);
        int len = 103;
        var f = new float[len];
        var d = new double[len];
        r1.NextFloats(f);
        r2.NextDoubles(d);
        for (int i = 0; i < len; i++)
        {
            float expected = Math.Min((float)d[i], 0.99999994f);
            Assert.Equal(expected, f[i]);
            Assert.InRange(f[i], 0f, 0.99999994f);
        }

        var n1 = new double[65];
        var n2 = new double[65];
        new SimdRandom(4402).NextNormalDoubles(n1);
        new SimdRandom(4402).NextNormalDoubles(n2);
        for (int i = 0; i < n1.Length; i++)
        {
            Assert.Equal(n1[i], n2[i]);
            Assert.False(double.IsNaN(n1[i]) || double.IsInfinity(n1[i]));
        }

        var sec = new float[131];
        SimdRandom.SecureFillFloats(sec);
        for (int i = 0; i < sec.Length; i++)
            Assert.InRange(sec[i], 0f, 1f);
    }

    [Fact]
    public void TorchSpecial_BitwiseAndSpecialOps_MatchReference()
    {
        var engine = new CpuEngine();
        int n = 137;
        var aInt = new int[n];
        var bInt = new int[n];
        for (int i = 0; i < n; i++) { aInt[i] = i * 31 - 500; bInt[i] = (i * 17) ^ 0x55AA; }
        var tA = new Tensor<int>(aInt, new[] { n });
        var tB = new Tensor<int>(bInt, new[] { n });

        var tAnd = engine.TensorBitwiseAnd(tA, tB).AsSpan();
        var tOr = engine.TensorBitwiseOr(tA, tB).AsSpan();
        var tXor = engine.TensorBitwiseXor(tA, tB).AsSpan();
        var tNot = engine.TensorBitwiseNot(tA).AsSpan();
        for (int i = 0; i < n; i++)
        {
            Assert.Equal(aInt[i] & bInt[i], tAnd[i]);
            Assert.Equal(aInt[i] | bInt[i], tOr[i]);
            Assert.Equal(aInt[i] ^ bInt[i], tXor[i]);
            Assert.Equal(~aInt[i], tNot[i]);
        }

        var xf = new float[64];
        var yf = new float[64];
        for (int i = 0; i < 64; i++) { xf[i] = (i - 32) * 0.1f; yf[i] = (32 - i) * 0.05f; }
        var tXf = new Tensor<float>(xf, new[] { 64 });
        var tYf = new Tensor<float>(yf, new[] { 64 });
        var erfOut = engine.TensorErf(tXf).AsSpan();
        var fmaxOut = engine.TensorFmax(tXf, tYf).AsSpan();
        for (int i = 0; i < 64; i++)
        {
            Assert.InRange(Math.Abs(erfOut[i] - (float)SpecialFunctions.Erf(xf[i])), 0f, 1e-6f);
            Assert.Equal(Math.Max(xf[i], yf[i]), fmaxOut[i]);
        }
    }

    [Fact]
    public void GgufWriter_Q8_0_Q4_0_Q4_K_ValidPayloadAndRoundTrip()
    {
        var rng = new Random(4403);
        int n = 512;
        var data = new float[n];
        for (int i = 0; i < n; i++) data[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

        using var ms = new MemoryStream();
        using (var writer = GgufWriter.ToStream(ms))
        {
            writer.AddQ8_0("w_q8", new long[] { n }, data);
            writer.AddQ4_0("w_q4", new long[] { n }, data);
            writer.AddQ4_K("w_q4k", new long[] { n }, data);
            writer.Save();
        }

        // Read the file back: names, types, shapes, and payload offsets that prove each payload's size
        // (Q8_0: 34 B per 32, Q4_0: 18 B per 32, Q4_K: 144 B per 256; every size here is a multiple of the
        // 32-byte alignment, so the payloads are contiguous).
        ms.Position = 0;
        var file = GgufReader.Read(ms);
        Assert.Equal(3, file.Tensors.Count);
        string[] names = { "w_q8", "w_q4", "w_q4k" };
        GgufType[] types = { GgufType.Q8_0, GgufType.Q4_0, GgufType.Q4_K };
        int q8Bytes = n / 32 * 34, q4Bytes = n / 32 * 18, q4kBytes = n / 256 * 144;
        ulong[] offsets = { 0, (ulong)q8Bytes, (ulong)(q8Bytes + q4Bytes) };
        for (int t = 0; t < 3; t++)
        {
            Assert.Equal(names[t], file.Tensors[t].Name);
            Assert.Equal(types[t], file.Tensors[t].Type);
            Assert.Equal(new long[] { n }, file.Tensors[t].Dimensions);
            Assert.Equal(offsets[t], file.Tensors[t].PayloadOffset);
        }
        byte[] bytes = ms.ToArray();
        int dataStart = bytes.Length - (q8Bytes + q4Bytes + q4kBytes);

        // Decode Q8_0 and Q4_0 with the reference GGML formulas and check every value against its block's
        // quantization step: Q8_0 x = d * q (d = absmax / 127, error <= d / 2); Q4_0 x = d * (q - 8)
        // (d = absmax / 8, low nibbles hold elements 0-15 and high nibbles 16-31, error <= d).
        for (int b = 0; b < n / 32; b++)
        {
            int q8 = dataStart + b * 34;
            float d8 = HalfBitsToFloat((ushort)(bytes[q8] | (bytes[q8 + 1] << 8)));
            int q4 = dataStart + q8Bytes + b * 18;
            float d4 = HalfBitsToFloat((ushort)(bytes[q4] | (bytes[q4 + 1] << 8)));
            float absMax = 0f;
            for (int i = 0; i < 32; i++) absMax = Math.Max(absMax, Math.Abs(data[b * 32 + i]));
            Assert.InRange(d8, absMax / 127f * 0.999f, absMax / 127f * 1.001f);
            Assert.InRange(d4, absMax / 8f * 0.999f, absMax / 8f * 1.001f);
            for (int i = 0; i < 32; i++)
            {
                float x = data[b * 32 + i];
                float v8 = d8 * (sbyte)bytes[q8 + 2 + i];
                Assert.InRange(Math.Abs(v8 - x), 0f, d8 * 0.5f + 1e-3f);
                int packed = bytes[q4 + 2 + (i & 15)];
                int nib = i < 16 ? packed & 0x0F : packed >> 4;
                float v4 = d4 * (nib - 8);
                Assert.InRange(Math.Abs(v4 - x), 0f, d4 * 1.0f + 1e-3f);
            }
        }

        // Q4_K super-blocks: finite, non-negative FP16 scale and min (stored at bytes 140-143 of each block).
        for (int sb = 0; sb < n / 256; sb++)
        {
            int blk = dataStart + q8Bytes + q4Bytes + sb * 144;
            float d = HalfBitsToFloat((ushort)(bytes[blk + 140] | (bytes[blk + 141] << 8)));
            float dmin = HalfBitsToFloat((ushort)(bytes[blk + 142] | (bytes[blk + 143] << 8)));
            Assert.True(d > 0f && !float.IsInfinity(d), $"Q4_K block {sb} scale {d}");
            Assert.True(dmin >= 0f && !float.IsInfinity(dmin), $"Q4_K block {sb} min {dmin}");
        }
    }

    // IEEE binary16 bits to float, independent of the library's converters.
    private static float HalfBitsToFloat(ushort h)
    {
        int sign = (h >> 15) != 0 ? -1 : 1;
        int exp = (h >> 10) & 0x1F;
        int mant = h & 0x3FF;
        if (exp == 0) return sign * mant * (float)Math.Pow(2, -24);
        if (exp == 31) return mant == 0 ? sign * float.PositiveInfinity : float.NaN;
        return sign * (1f + mant / 1024f) * (float)Math.Pow(2, exp - 15);
    }

    [Theory]
    [InlineData(32, 32)]
    [InlineData(100, 32)]
    [InlineData(256, 64)]
    public void QuantizationHelpersInt8_QuantizeAndDequantize_ExactAwayFromZero(int n, int groupSize)
    {
        var rng = new Random(4404 + n);
        var src = new float[n];
        for (int i = 0; i < n; i++) src[i] = (float)(rng.NextDouble() * 6.0 - 3.0);
        // Include exact half-way test values in first group
        if (n >= 4) { src[0] = 127f; src[1] = 0.5f; src[2] = -0.5f; src[3] = -127f; }

        var q = new sbyte[n];
        var scale = QuantizationHelpersInt8.QuantizeInt8(src, q, groupSize);

        for (int g = 0; g < scale.Scales.Length; g++)
        {
            int start = g * groupSize;
            int end = Math.Min(start + groupSize, n);
            float invS = 1f / scale.Scales[g];
            for (int i = start; i < end; i++)
            {
                int expQ = (int)Math.Round(src[i] * invS, MidpointRounding.AwayFromZero);
                if (expQ < -127) expQ = -127;
                if (expQ > 127) expQ = 127;
                Assert.Equal((sbyte)expQ, q[i]);
            }
        }

        var recon = new float[n];
        QuantizationHelpersInt8.DequantizeInt8(q, scale, recon);
        for (int i = 0; i < n; i++)
            Assert.InRange(Math.Abs(recon[i] - src[i]), 0f, scale.Scales[i / groupSize] + 1e-4f);
    }

    [Theory]
    [InlineData(15, FftNorm.Backward)]
    [InlineData(100, FftNorm.Ortho)]
    [InlineData(127, FftNorm.Forward)]
    public void FftKernels_BluesteinNonPowerOfTwo_RoundTripsExact(int n, FftNorm norm)
    {
        var rng = new Random(4405 + n);
        var orig = new double[2 * n];
        for (int i = 0; i < orig.Length; i++) orig[i] = rng.NextDouble() * 2.0 - 1.0;

        var buf = (double[])orig.Clone();
        FftKernels.Transform1D(buf, n, inverse: false, norm);
        FftKernels.Transform1D(buf, n, inverse: true, norm);

        for (int i = 0; i < orig.Length; i++)
            Assert.True(Math.Abs(orig[i] - buf[i]) < 1e-10, $"Bluestein round-trip mismatch at {i}: {orig[i]} vs {buf[i]}");
    }

    [Fact]
    public void LinalgMixedPrecision_SolveMixed_VectorAndMatrixRhs_HighAccuracy()
    {
        var rng = new Random(4406);
        int n = 32;
        var aArr = new double[n * n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
                aArr[i * n + j] = (rng.NextDouble() - 0.5) * 0.2;
            aArr[i * n + i] += 5.0; // diagonally dominant
        }
        var bVecArr = new double[n];
        for (int i = 0; i < n; i++) bVecArr[i] = rng.NextDouble() * 2.0 - 1.0;

        var aT = new Tensor<double>(aArr, new[] { n, n });
        var bVec = new Tensor<double>(bVecArr, new[] { n });
        var xVec = LinalgMixedPrecision.SolveMixed(aT, bVec, tolerance: 1e-12, maxIterations: 5);
        var xSpan = xVec.AsSpan();
        for (int i = 0; i < n; i++)
        {
            double sum = 0;
            for (int j = 0; j < n; j++) sum += aArr[i * n + j] * xSpan[j];
            Assert.True(Math.Abs(sum - bVecArr[i]) < 1e-10, $"Vector residual too high at {i}: {Math.Abs(sum - bVecArr[i])}");
        }

        int nrhs = 6;
        var bMatArr = new double[n * nrhs];
        for (int i = 0; i < bMatArr.Length; i++) bMatArr[i] = rng.NextDouble() * 2.0 - 1.0;
        var bMat = new Tensor<double>(bMatArr, new[] { n, nrhs });
        var xMat = LinalgMixedPrecision.SolveMixed(aT, bMat, tolerance: 1e-12, maxIterations: 5);
        var xmSpan = xMat.AsSpan();
        for (int i = 0; i < n; i++)
            for (int c = 0; c < nrhs; c++)
            {
                double sum = 0;
                for (int j = 0; j < n; j++) sum += aArr[i * n + j] * xmSpan[j * nrhs + c];
                Assert.True(Math.Abs(sum - bMatArr[i * nrhs + c]) < 1e-10);
            }
    }
}
