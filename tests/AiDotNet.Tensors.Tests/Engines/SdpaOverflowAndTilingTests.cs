using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Regression tests for int32 overflow prevention and row-tiled scores scratch
/// across CPU scaled dot-product attention paths (float, double, GQA, and Into).
/// </summary>
public class SdpaOverflowAndTilingTests
{
    private readonly CpuEngine _engine = new();

    private static Tensor<float> MakeRandomFloat(int[] shape, int seed)
    {
        int len = 1;
        for (int i = 0; i < shape.Length; i++) len *= shape[i];
        var data = new float[len];
        var rng = new Random(seed);
        for (int i = 0; i < len; i++)
            data[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        return new Tensor<float>(data, shape);
    }

    private static Tensor<double> MakeRandomDouble(int[] shape, int seed)
    {
        int len = 1;
        for (int i = 0; i < shape.Length; i++) len *= shape[i];
        var data = new double[len];
        var rng = new Random(seed);
        for (int i = 0; i < len; i++)
            data[i] = rng.NextDouble() * 2.0 - 1.0;
        return new Tensor<double>(data, shape);
    }

    private static Tensor<bool> MakeCausalMask(int seqQ, int seqK)
    {
        var data = new bool[seqQ * seqK];
        int offset = seqK - seqQ;
        for (int i = 0; i < seqQ; i++)
            for (int j = 0; j < seqK; j++)
                data[i * seqK + j] = j <= i + offset;
        return new Tensor<bool>(data, new[] { 1, 1, seqQ, seqK });
    }

    private static double[] ReferenceSdpaDouble(
        double[] q, double[] k, double[] v,
        bool[]? mask, int mB, int mH, int mQ, int mK,
        int batch, int heads, int seqQ, int seqK, int d_k, int d_v,
        double scale, double softcap)
    {
        var output = new double[batch * heads * seqQ * d_v];
        for (int b = 0; b < batch; b++)
        {
            for (int h = 0; h < heads; h++)
            {
                int bh = b * heads + h;
                int qOff = bh * seqQ * d_k;
                int kOff = bh * seqK * d_k;
                int vOff = bh * seqK * d_v;
                int oOff = bh * seqQ * d_v;
                int mb = mB == 1 ? 0 : b;
                int mh = mH == 1 ? 0 : h;

                var row = new double[seqK];
                for (int i = 0; i < seqQ; i++)
                {
                    int mq = mQ == 1 ? 0 : i;
                    double maxVal = double.NegativeInfinity;
                    for (int j = 0; j < seqK; j++)
                    {
                        double sum = 0.0;
                        for (int d = 0; d < d_k; d++)
                            sum += q[qOff + i * d_k + d] * k[kOff + j * d_k + d];
                        double val = sum * scale;
                        if (softcap > 0.0)
                            val = softcap * Math.Tanh(val / softcap);
                        if (mask is not null)
                        {
                            int mk = mK == 1 ? 0 : j;
                            int mIdx = ((mb * mH + mh) * mQ + mq) * mK + mk;
                            if (!mask[mIdx]) val = double.NegativeInfinity;
                        }
                        row[j] = val;
                        if (val > maxVal) maxVal = val;
                    }

                    if (double.IsNegativeInfinity(maxVal))
                    {
                        for (int d = 0; d < d_v; d++)
                            output[oOff + i * d_v + d] = 0.0;
                        continue;
                    }

                    double sumExp = 0.0;
                    for (int j = 0; j < seqK; j++)
                    {
                        row[j] = Math.Exp(row[j] - maxVal);
                        sumExp += row[j];
                    }
                    double inv = sumExp != 0.0 ? 1.0 / sumExp : 0.0;
                    for (int j = 0; j < seqK; j++)
                        row[j] *= inv;

                    for (int d = 0; d < d_v; d++)
                    {
                        double acc = 0.0;
                        for (int j = 0; j < seqK; j++)
                            acc += row[j] * v[vOff + j * d_v + d];
                        output[oOff + i * d_v + d] = acc;
                    }
                }
            }
        }
        return output;
    }

    [Fact]
    public void ScaledDotProductAttention_Float_WeightsExceedIntMax_ThrowsDescriptiveArgumentOutOfRange()
    {
        // 1 * 8 * 16385 * 16385 = 2,147,745,800 > int.MaxValue (wraps negative in 32-bit int),
        // while Q/K/V themselves are only ~2 MB each (524,320 floats).
        var q = new Tensor<float>(new[] { 1, 8, 16385, 4 });
        var k = new Tensor<float>(new[] { 1, 8, 16385, 4 });
        var v = new Tensor<float>(new[] { 1, 8, 16385, 4 });

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            _engine.ScaledDotProductAttention(q, k, v, null, null, out _));

        Assert.Contains("batch=1", ex.Message);
        Assert.Contains("heads=8", ex.Message);
        Assert.Contains("seqQ=16385", ex.Message);
        Assert.Contains("seqK=16385", ex.Message);
        Assert.Contains("bytes", ex.Message);
    }

    [Fact]
    public void ScaledDotProductAttention_Double_WeightsExceedIntMax_ThrowsDescriptiveArgumentOutOfRange()
    {
        var q = new Tensor<double>(new[] { 1, 8, 16385, 2 });
        var k = new Tensor<double>(new[] { 1, 8, 16385, 2 });
        var v = new Tensor<double>(new[] { 1, 8, 16385, 2 });

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            _engine.ScaledDotProductAttention(q, k, v, null, null, out _));

        Assert.Contains("batch=1", ex.Message);
        Assert.Contains("heads=8", ex.Message);
        Assert.Contains("seqQ=16385", ex.Message);
        Assert.Contains("seqK=16385", ex.Message);
        Assert.Contains("bytes", ex.Message);
    }

    [Fact]
    public void GroupedQueryAttention_Float_WeightsExceedIntMax_ThrowsDescriptiveArgumentOutOfRange()
    {
        var q = new Tensor<float>(new[] { 1, 8, 16385, 2 });
        var k = new Tensor<float>(new[] { 1, 2, 16385, 2 });
        var v = new Tensor<float>(new[] { 1, 2, 16385, 2 });

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            _engine.GroupedQueryAttention(q, k, v, numQueriesPerKV: 4, scale: null, isCausal: false, out _));

        Assert.Contains("batch=1", ex.Message);
        Assert.Contains("heads=8", ex.Message);
        Assert.Contains("seqQ=16385", ex.Message);
        Assert.Contains("seqK=16385", ex.Message);
        Assert.Contains("bytes", ex.Message);
    }

    [Fact]
    public void ScaledDotProductAttentionNoWeights_Float_ExceedsIntMaxScores_SucceedsWithBoundedScratch()
    {
        // 1 * 16 * 11586 * 11586 = 2,147,766,336 > int.MaxValue (wraps negative in int32).
        // Input tensors are only 185,376 floats (~724 KB each). With Q = 0, softmax weights are
        // uniform (1 / seqK), so every output row equals the exact analytical mean of V for its head.
        const int batch = 1;
        const int heads = 16;
        const int seq = 11586;
        const int dim = 1;

        var q = new Tensor<float>(new[] { batch, heads, seq, dim });
        var k = new Tensor<float>(new[] { batch, heads, seq, dim });
        var vData = new float[batch * heads * seq * dim];
        for (int h = 0; h < heads; h++)
        {
            float baseVal = (h + 1) * 0.5f;
            int headOff = h * seq;
            for (int i = 0; i < seq; i++)
            {
                // Even seq -> alternating +0.25/-0.25 cancels out, exact mean == baseVal.
                vData[headOff + i] = baseVal + ((i & 1) == 0 ? 0.25f : -0.25f);
            }
        }
        var v = new Tensor<float>(vData, new[] { batch, heads, seq, dim });
        var dst = new Tensor<float>(new[] { batch, heads, seq, dim });

        // 1. ScaledDotProductAttentionInto (uses row-tiled ScaledDotProductAttentionFloatInto)
        // Float32 summation over 11,586 terms with values up to 8.25 has ~2e-4 rounding error.
        _engine.ScaledDotProductAttentionInto(dst, q, k, v, scale: 1.0);
        var dstData = dst.GetDataArray();
        for (int h = 0; h < heads; h++)
        {
            float expected = (h + 1) * 0.5f;
            Assert.InRange(Math.Abs(dstData[h * seq] - expected), 0f, 1e-3f);
            Assert.InRange(Math.Abs(dstData[h * seq + seq / 2] - expected), 0f, 1e-3f);
            Assert.InRange(Math.Abs(dstData[h * seq + seq - 1] - expected), 0f, 1e-3f);
        }

        // 2. ScaledDotProductAttentionGqa (non-causal, non-recording uses non-weight-materializing core)
        var gqaOut = _engine.ScaledDotProductAttentionGqa(q, k, v, isCausal: false, scale: 1.0);
        var gqaData = gqaOut.GetDataArray();
        for (int h = 0; h < heads; h++)
        {
            float expected = (h + 1) * 0.5f;
            Assert.InRange(Math.Abs(gqaData[h * seq] - expected), 0f, 1e-3f);
            Assert.InRange(Math.Abs(gqaData[h * seq + seq - 1] - expected), 0f, 1e-3f);
        }
    }

    [Theory]
    [InlineData(2, 3, 73, 51, 16, 16, false)]  // odd seqQ > SdpaRowBlock (64), unmasked
    [InlineData(2, 3, 73, 51, 16, 16, true)]   // odd seqQ > SdpaRowBlock (64), causal mask
    [InlineData(1, 2, 135, 129, 24, 12, false)] // multi-tile asymmetric d_k != d_v
    [InlineData(1, 2, 135, 129, 24, 12, true)]  // multi-tile asymmetric causal
    public void ScaledDotProductAttention_Float_TiledNoWeights_MatchesWeightsPath(
        int batch, int heads, int seqQ, int seqK, int d_k, int d_v, bool causal)
    {
        var q = MakeRandomFloat(new[] { batch, heads, seqQ, d_k }, 101 + seqQ);
        var k = MakeRandomFloat(new[] { batch, heads, seqK, d_k }, 202 + seqK);
        var v = MakeRandomFloat(new[] { batch, heads, seqK, d_v }, 303 + d_v);
        Tensor<bool>? mask = causal ? MakeCausalMask(seqQ, seqK) : null;
        double scale = 1.0 / Math.Sqrt(d_k);

        var expected = _engine.ScaledDotProductAttention(q, k, v, mask, scale, out var weights);
        Assert.NotNull(weights);

        var intoDst = new Tensor<float>(new[] { batch, heads, seqQ, d_v });
        if (mask is null)
        {
            _engine.ScaledDotProductAttentionInto(intoDst, q, k, v, scale);
        }
        else
        {
            _engine.ScaledDotProductAttentionFloatInto(
                q.GetDataArray(), 0, heads * seqQ * d_k, seqQ * d_k, d_k,
                k.GetDataArray(), 0, heads * seqK * d_k, seqK * d_k, d_k,
                v.GetDataArray(), 0, heads * seqK * d_v, seqK * d_v, d_v,
                intoDst.GetDataArray(),
                mask, scale, batch, heads, seqQ, d_k, seqK, d_v);
        }

        var gqaOut = _engine.ScaledDotProductAttentionGqa(q, k, v, isCausal: causal, scale: scale);

        var expArr = expected.GetDataArray();
        var intoArr = intoDst.GetDataArray();
        var gqaArr = gqaOut.GetDataArray();
        Assert.Equal(expArr.Length, intoArr.Length);
        Assert.Equal(expArr.Length, gqaArr.Length);

        float maxIntoErr = 0f;
        float maxGqaErr = 0f;
        for (int i = 0; i < expArr.Length; i++)
        {
            Assert.False(float.IsNaN(expArr[i]) || float.IsNaN(intoArr[i]) || float.IsNaN(gqaArr[i]),
                $"Unexpected NaN at index {i}");
            float e1 = Math.Abs(expArr[i] - intoArr[i]);
            if (e1 > maxIntoErr) maxIntoErr = e1;
            float e2 = Math.Abs(expArr[i] - gqaArr[i]);
            if (e2 > maxGqaErr) maxGqaErr = e2;
        }

        Assert.True(maxIntoErr < 1e-5f, $"ScaledDotProductAttentionInto max abs diff {maxIntoErr} >= 1e-5");
        Assert.True(maxGqaErr < 1e-5f, $"ScaledDotProductAttentionGqa max abs diff {maxGqaErr} >= 1e-5");
    }

    [Theory]
    [InlineData(2, 2, 73, 51, 12, 10, false, 0.0)]   // crosses SdpaRowBlock=64, unmasked
    [InlineData(2, 2, 73, 51, 12, 10, true, 0.0)]    // crosses SdpaRowBlock=64, causal
    [InlineData(1, 3, 70, 45, 8, 8, false, 30.0)]    // Gemma-2 softcap
    [InlineData(1, 3, 70, 45, 8, 8, true, 30.0)]     // Gemma-2 softcap + causal
    public void ScaledDotProductAttention_Double_RowTiled_MatchesScalarReference(
        int batch, int heads, int seqQ, int seqK, int d_k, int d_v, bool causal, double softcap)
    {
        var q = MakeRandomDouble(new[] { batch, heads, seqQ, d_k }, 404 + seqQ);
        var k = MakeRandomDouble(new[] { batch, heads, seqK, d_k }, 505 + seqK);
        var v = MakeRandomDouble(new[] { batch, heads, seqK, d_v }, 606 + d_v);
        Tensor<bool>? mask = causal ? MakeCausalMask(seqQ, seqK) : null;
        double scale = 1.0 / Math.Sqrt(d_k);

        var expected = ReferenceSdpaDouble(
            q.GetDataArray(), k.GetDataArray(), v.GetDataArray(),
            mask?.GetDataArray(),
            mask is null ? 1 : mask.Shape[0],
            mask is null ? 1 : mask.Shape[1],
            mask is null ? 1 : mask.Shape[2],
            mask is null ? 1 : mask.Shape[3],
            batch, heads, seqQ, seqK, d_k, d_v, scale, softcap);

        // Weight-returning path
        var actualWithWeights = _engine.ScaledDotProductAttention(q, k, v, mask, scale, out var weights, softcap);
        Assert.NotNull(weights);
        var actualArr = actualWithWeights.GetDataArray();
        double maxErr = 0.0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.False(double.IsNaN(expected[i]) || double.IsNaN(actualArr[i]), $"Unexpected NaN at index {i}");
            double err = Math.Abs(expected[i] - actualArr[i]);
            if (err > maxErr) maxErr = err;
        }
        Assert.True(maxErr < 1e-12, $"Double SDPA with weights max abs diff {maxErr} >= 1e-12");

        // Non-weight-returning path (ScaledDotProductAttentionInto<double>) when unmasked and softcap == 0
        if (mask is null && softcap == 0.0)
        {
            var dst = new Tensor<double>(new[] { batch, heads, seqQ, d_v });
            _engine.ScaledDotProductAttentionInto(dst, q, k, v, scale);
            var dstArr = dst.GetDataArray();
            double maxIntoErr = 0.0;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(double.IsNaN(expected[i]) || double.IsNaN(dstArr[i]), $"Unexpected NaN in Into at index {i}");
                double err = Math.Abs(expected[i] - dstArr[i]);
                if (err > maxIntoErr) maxIntoErr = err;
            }
            Assert.True(maxIntoErr < 1e-12, $"Double SDPA Into max abs diff {maxIntoErr} >= 1e-12");
        }

        // Non-weight-returning GQA path (ScaledDotProductAttentionGqa<double>) when softcap == 0
        if (softcap == 0.0)
        {
            var gqaOut = _engine.ScaledDotProductAttentionGqa(q, k, v, isCausal: causal, scale: scale);
            var gqaArr = gqaOut.GetDataArray();
            double maxGqaErr = 0.0;
            for (int i = 0; i < expected.Length; i++)
            {
                Assert.False(double.IsNaN(expected[i]) || double.IsNaN(gqaArr[i]), $"Unexpected NaN in GQA at index {i}");
                double err = Math.Abs(expected[i] - gqaArr[i]);
                if (err > maxGqaErr) maxGqaErr = err;
            }
            Assert.True(maxGqaErr < 1e-12, $"Double SDPA GQA max abs diff {maxGqaErr} >= 1e-12");
        }
    }

    [Fact]
    public void ScaledDotProductAttention_BroadcastMaskWithFullyMaskedRow_ProducesZeroWithoutNaN()
    {
        const int batch = 2, heads = 2, seqQ = 70, seqK = 32, dim = 8;
        var qF = MakeRandomFloat(new[] { batch, heads, seqQ, dim }, 701);
        var kF = MakeRandomFloat(new[] { batch, heads, seqK, dim }, 702);
        var vF = MakeRandomFloat(new[] { batch, heads, seqK, dim }, 703);

        // Broadcast mask [batch, 1, seqQ, 1]: row 3 and row 67 are fully masked out for batch 1.
        var maskData = new bool[batch * 1 * seqQ * 1];
        for (int i = 0; i < maskData.Length; i++)
            maskData[i] = true;
        maskData[1 * seqQ + 3] = false;
        maskData[1 * seqQ + 67] = false;
        var mask = new Tensor<bool>(maskData, new[] { batch, 1, seqQ, 1 });

        var outF = _engine.ScaledDotProductAttention(qF, kF, vF, mask, null, out var weightsF);
        var outIntoF = new Tensor<float>(new[] { batch, heads, seqQ, dim });
        double defaultScale = 1.0 / Math.Sqrt(dim);
        _engine.ScaledDotProductAttentionFloatInto(
            qF.GetDataArray(), 0, heads * seqQ * dim, seqQ * dim, dim,
            kF.GetDataArray(), 0, heads * seqK * dim, seqK * dim, dim,
            vF.GetDataArray(), 0, heads * seqK * dim, seqK * dim, dim,
            outIntoF.GetDataArray(),
            mask, defaultScale, batch, heads, seqQ, dim, seqK, dim);

        var outFArr = outF.GetDataArray();
        var outIntoFArr = outIntoF.GetDataArray();
        var wFArr = weightsF.GetDataArray();

        for (int i = 0; i < outFArr.Length; i++)
        {
            Assert.False(float.IsNaN(outFArr[i]), $"NaN in outF at {i}");
            Assert.False(float.IsNaN(outIntoFArr[i]), $"NaN in outIntoF at {i}");
            Assert.InRange(Math.Abs(outFArr[i] - outIntoFArr[i]), 0f, 1e-5f);
        }

        // Verify fully masked rows in batch 1 have all-zero outputs and weights
        foreach (int maskedRow in new[] { 3, 67 })
        {
            for (int h = 0; h < heads; h++)
            {
                int bh = 1 * heads + h;
                for (int d = 0; d < dim; d++)
                {
                    Assert.Equal(0f, outFArr[(bh * seqQ + maskedRow) * dim + d]);
                    Assert.Equal(0f, outIntoFArr[(bh * seqQ + maskedRow) * dim + d]);
                }
                for (int j = 0; j < seqK; j++)
                {
                    Assert.Equal(0f, wFArr[(bh * seqQ + maskedRow) * seqK + j]);
                }
            }
        }
    }

#if NET5_0_OR_GREATER
    [Fact]
    public void ScaledDotProductAttention_Half_TinyPositiveSoftcap_DoesNotProduceNaN()
    {
        // For Half, 1.0 / 1e-5 = 100000 overflows Half.MaxValue (65504) to Infinity.
        // With zero logits (Q = 0), softcap must evaluate in double so 0 / softcap does not become 0 * Infinity = NaN.
        const int batch = 1, heads = 2, seq = 4, dim = 4;
        var q = new Tensor<Half>(new[] { batch, heads, seq, dim });
        var k = new Tensor<Half>(new[] { batch, heads, seq, dim });
        var vData = new Half[batch * heads * seq * dim];
        for (int i = 0; i < vData.Length; i++)
            vData[i] = (Half)1.0f;
        var v = new Tensor<Half>(vData, new[] { batch, heads, seq, dim });

        var output = _engine.ScaledDotProductAttention(q, k, v, mask: null, scale: 1.0, out var weights, softcap: 1e-5);
        Assert.NotNull(weights);

        var outArr = output.GetDataArray();
        for (int i = 0; i < outArr.Length; i++)
        {
            Assert.False(Half.IsNaN(outArr[i]), $"Half output produced NaN at index {i}");
            Assert.InRange(Math.Abs((double)outArr[i] - 1.0), 0.0, 1e-2);
        }
    }
#endif
}
