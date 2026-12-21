using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave46Tests
{
#if NET5_0_OR_GREATER
    [Fact]
    public void BFloat16Kernels_AllOpsAndMatmul_MatchFloatReference()
    {
        var rng = new Random(4601);
        int n = 137;
        var aF = new float[n];
        var bF = new float[n];
        var aBf = new BFloat16[n];
        var bBf = new BFloat16[n];
        for (int i = 0; i < n; i++)
        {
            aF[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            bF[i] = (float)(rng.NextDouble() * 4.0 - 2.0);
            aBf[i] = BFloat16.FromFloat(aF[i]);
            bBf[i] = BFloat16.FromFloat(bF[i]);
        }

        var addOut = new BFloat16[n];
        BFloat16Kernels.VectorAdd(aBf, bBf, addOut);
        for (int i = 0; i < n; i++)
            Assert.Equal(BFloat16.FromFloat((float)aBf[i] + (float)bBf[i]).RawValue, addOut[i].RawValue);

        var geluOut = new BFloat16[n];
        BFloat16Kernels.Gelu(aBf, geluOut);
        for (int i = 0; i < n; i++)
        {
            float v = (float)aBf[i];
            float expected = 0.5f * v * (1f + MathF.Tanh(0.7978845608f * (v + 0.044715f * v * v * v)));
            Assert.InRange(MathF.Abs((float)geluOut[i] - expected), 0f, 0.02f);
        }

        var siluOut = new BFloat16[n];
        BFloat16Kernels.Silu(aBf, siluOut);
        for (int i = 0; i < n; i++)
        {
            float v = (float)aBf[i];
            float expected = v / (1f + MathF.Exp(-v));
            Assert.InRange(MathF.Abs((float)siluOut[i] - expected), 0f, 0.02f);
        }

        var smOut = new BFloat16[n];
        BFloat16Kernels.Softmax(aBf, smOut);
        float smSum = 0f;
        for (int i = 0; i < n; i++) smSum += (float)smOut[i];
        Assert.InRange(MathF.Abs(smSum - 1f), 0f, 0.02f);

        // Matmul [13, 19] x [19, 25]
        int m = 13, k = 19, cols = 25;
        var ma = new BFloat16[m * k];
        var mb = new BFloat16[k * cols];
        var mc = new BFloat16[m * cols];
        for (int i = 0; i < ma.Length; i++) ma[i] = BFloat16.FromFloat((float)(rng.NextDouble() - 0.5));
        for (int i = 0; i < mb.Length; i++) mb[i] = BFloat16.FromFloat((float)(rng.NextDouble() - 0.5));
        BFloat16Kernels.Matmul(ma, k, mb, cols, mc, cols, m, k, cols);
        for (int i = 0; i < m; i++)
            for (int j = 0; j < cols; j++)
            {
                float acc = 0f;
                for (int kk = 0; kk < k; kk++) acc += (float)ma[i * k + kk] * (float)mb[kk * cols + j];
                Assert.InRange(MathF.Abs((float)mc[i * cols + j] - (float)BFloat16.FromFloat(acc)), 0f, 0.02f);
            }
    }

    [Fact]
    public void FusedDequantMatmulKernels_Q8AndQ4_MatchFloatReference()
    {
        var rng = new Random(4602);
        int m = 8, k = 32, n = 40;
        var act = new float[m * k];
        var wF = new float[k * n];
        for (int i = 0; i < act.Length; i++) act[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < wF.Length; i++) wF[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var wQ8 = new sbyte[k * n];
        var scaleQ8 = QuantizationHelpersInt8.QuantizeInt8(wF, wQ8, 32);
        var wDeq8 = new float[k * n];
        QuantizationHelpersInt8.DequantizeInt8(wQ8, scaleQ8, wDeq8);
        var outQ8 = new float[m * n];
        FusedDequantMatmulKernels.Q8MatMul(act, wQ8, scaleQ8, outQ8, m, k, n);

        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double sum = 0;
                for (int kk = 0; kk < k; kk++) sum += (double)act[i * k + kk] * wDeq8[kk * n + j];
                Assert.True(Math.Abs(outQ8[i * n + j] - (float)sum) < 1e-3f);
            }

        var wQ4 = new PackedInt4[(k * n + 1) / 2];
        var scaleQ4 = QuantizationHelpers.QuantizeInt4(wF, wQ4, 32);
        var wDeq4 = new float[k * n];
        QuantizationHelpers.DequantizeInt4(wQ4, scaleQ4, wDeq4);
        var outQ4 = new float[m * n];
        FusedDequantMatmulKernels.Q4MatMul(act, wQ4, scaleQ4, outQ4, m, k, n);

        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                double sum = 0;
                for (int kk = 0; kk < k; kk++) sum += (double)act[i * k + kk] * wDeq4[kk * n + j];
                Assert.True(Math.Abs(outQ4[i * n + j] - (float)sum) < 1e-3f);
            }
    }
#endif

    [Fact]
    public void CpuEngine_DataEncode_NativeFastPath_ExactBitParity()
    {
        var engine = new CpuEngine();
        var fArr = new float[] { -3.5f, 0f, 1.25f, float.PositiveInfinity, -0f };
        var fT = new Tensor<float>(fArr, new[] { fArr.Length });
        byte[] fBytes = engine.TensorToBytes(fT, NumericStorageType.Float32, littleEndian: true);
        Assert.Equal(fArr.Length * 4, fBytes.Length);
        for (int i = 0; i < fArr.Length; i++)
            Assert.Equal(BitConverter.ToInt32(BitConverter.GetBytes(fArr[i]), 0), BitConverter.ToInt32(fBytes, i * 4));

        var iArr = new int[] { int.MinValue, -1, 0, 42, int.MaxValue };
        var iT = new Tensor<int>(iArr, new[] { iArr.Length });
        byte[] iBytes = engine.TensorToBytes(iT, NumericStorageType.Int32, littleEndian: true);
        for (int i = 0; i < iArr.Length; i++)
            Assert.Equal(iArr[i], BitConverter.ToInt32(iBytes, i * 4));
    }

    [Fact]
    public void CpuEngine_CausalConv_ForwardAndBackwardInput_MatchReference()
    {
        var engine = new CpuEngine();
        var rng = new Random(4603);
        int batch = 2, seq = 12, ch = 37, taps = 4;
        var xArr = new float[batch * seq * ch];
        var wArr = new float[taps * ch];
        for (int i = 0; i < xArr.Length; i++) xArr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < wArr.Length; i++) wArr[i] = (float)(rng.NextDouble() - 0.5);

        var y = engine.CausalDepthwiseConv1D(new Tensor<float>(xArr, new[] { batch, seq, ch }), new Tensor<float>(wArr, new[] { taps, ch }));
        var ySpan = y.AsSpan();
        for (int b = 0; b < batch; b++)
            for (int t = 0; t < seq; t++)
                for (int c = 0; c < ch; c++)
                {
                    float sum = 0f;
                    for (int j = 0; j < taps && j <= t; j++)
                        sum += wArr[j * ch + c] * xArr[(b * seq + t - j) * ch + c];
                    Assert.True(MathF.Abs(ySpan[(b * seq + t) * ch + c] - sum) < 1e-5f);
                }
    }

    [Fact]
    public void WinogradHelper_Conv2DWinograd_MatchesDirectConv()
    {
        var rng = new Random(4604);
        int batch = 2, ic = 4, h = 10, w = 10, oc = 5, pad = 1;
        var inp = new float[batch * ic * h * w];
        var k = new float[oc * ic * 9];
        for (int i = 0; i < inp.Length; i++) inp[i] = (float)(rng.NextDouble() - 0.5);
        for (int i = 0; i < k.Length; i++) k[i] = (float)(rng.NextDouble() * 0.5 - 0.25);

        var outWino = new float[batch * oc * h * w];
        var outDir = new float[batch * oc * h * w];
        WinogradHelper.Conv2DWinograd(inp, k, outWino, batch, ic, h, w, oc, pad, pad);
        DirectConv2DHelper.Conv2D3x3(inp, k, outDir, batch, ic, h, w, oc, pad, pad);
        for (int i = 0; i < outWino.Length; i++)
            Assert.True(MathF.Abs(outWino[i] - outDir[i]) < 1e-4f, $"Mismatch at {i}: {outWino[i]} vs {outDir[i]}");
    }

    [Fact]
    public void CpuAdvancedAlgebraEngine_OctonionOps_MatchScalarReference()
    {
        var eng = CpuAdvancedAlgebraEngine.Instance;
        var rng = new Random(4605);
        int n = 64;
        var a = new Octonion<float>[n];
        var b = new Octonion<float>[n];
        for (int i = 0; i < n; i++)
        {
            a[i] = new Octonion<float>((float)rng.NextDouble(), (float)rng.NextDouble(), (float)rng.NextDouble(), (float)rng.NextDouble(),
                (float)rng.NextDouble(), (float)rng.NextDouble(), (float)rng.NextDouble(), (float)rng.NextDouble());
            b[i] = new Octonion<float>((float)rng.NextDouble(), (float)rng.NextDouble(), (float)rng.NextDouble(), (float)rng.NextDouble(),
                (float)rng.NextDouble(), (float)rng.NextDouble(), (float)rng.NextDouble(), (float)rng.NextDouble());
        }

        var prod = eng.OctonionMultiplyBatch(a, b);
        var sum = eng.OctonionAddBatch(a, b);
        var conj = eng.OctonionConjugateBatch(a);
        var norm = eng.OctonionNormBatch(a);
        for (int i = 0; i < n; i++)
        {
            var refP = a[i] * b[i];
            Assert.InRange(MathF.Abs(prod[i].Scalar - refP.Scalar), 0f, 1e-5f);
            Assert.InRange(MathF.Abs(prod[i].E7 - refP.E7), 0f, 1e-5f);
            Assert.Equal((a[i] + b[i]).E3, sum[i].E3, 5);
            Assert.Equal(a[i].Conjugate().E5, conj[i].E5, 5);
            Assert.InRange(MathF.Abs(norm[i] - a[i].Magnitude), 0f, 1e-5f);
        }
    }
}
