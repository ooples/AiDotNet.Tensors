using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class ScaledDotProductAttentionOverflowTests
{
    [Fact]
    public void ScaledDotProductAttentionFloat_ScoreMatrixExceedsIntMaxValue_ThrowsClearArgumentOutOfRange()
    {
        var engine = new CpuEngine();
        // batch * heads * seqQ * seqK = 1 * 1 * 50000 * 50000 = 2,500,000,000 > int.MaxValue (wraps negative in int32),
        // while Q, K, V themselves are tiny (50,000 floats = 200 KB each).
        var q = new Tensor<float>(new[] { 1, 1, 50000, 1 });
        var k = new Tensor<float>(new[] { 1, 1, 50000, 1 });
        var v = new Tensor<float>(new[] { 1, 1, 50000, 1 });

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            engine.ScaledDotProductAttention(q, k, v, mask: null, scale: 1.0, out _));

        Assert.Contains("batch=1", ex.Message, StringComparison.Ordinal);
        Assert.Contains("heads=1", ex.Message, StringComparison.Ordinal);
        Assert.Contains("seqQ=50000", ex.Message, StringComparison.Ordinal);
        Assert.Contains("seqK=50000", ex.Message, StringComparison.Ordinal);
        Assert.Contains("bytes", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ScaledDotProductAttentionDouble_ScoreMatrixExceedsIntMaxValue_ThrowsClearArgumentOutOfRange()
    {
        var engine = new CpuEngine();
        var q = new Tensor<double>(new[] { 1, 1, 50000, 1 });
        var k = new Tensor<double>(new[] { 1, 1, 50000, 1 });
        var v = new Tensor<double>(new[] { 1, 1, 50000, 1 });

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            engine.ScaledDotProductAttention(q, k, v, mask: null, scale: 1.0, out _));

        Assert.Contains("batch=1", ex.Message, StringComparison.Ordinal);
        Assert.Contains("heads=1", ex.Message, StringComparison.Ordinal);
        Assert.Contains("seqQ=50000", ex.Message, StringComparison.Ordinal);
        Assert.Contains("seqK=50000", ex.Message, StringComparison.Ordinal);
        Assert.Contains("bytes", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ScaledDotProductAttentionInto_MultiBlockRowChunked_MatchesFullAttentionParity()
    {
        var engine = new CpuEngine();
        const int batch = 2;
        const int heads = 3;
        const int seqQ = 135; // > 2 * SdpaRowBlock (64) to exercise multiple query-row blocks
        const int seqK = 97;
        const int dK = 16;
        const int dV = 12;

        var rng = new Random(2025);
        var qData = new float[batch * heads * seqQ * dK];
        var kData = new float[batch * heads * seqK * dK];
        var vData = new float[batch * heads * seqK * dV];
        for (int i = 0; i < qData.Length; i++) qData[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < kData.Length; i++) kData[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < vData.Length; i++) vData[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var q = new Tensor<float>(qData, new[] { batch, heads, seqQ, dK });
        var k = new Tensor<float>(kData, new[] { batch, heads, seqK, dK });
        var v = new Tensor<float>(vData, new[] { batch, heads, seqK, dV });

        double scale = 1.0 / Math.Sqrt(dK);
        var expected = engine.ScaledDotProductAttention(q, k, v, mask: null, scale: scale, out _);
        var destination = new Tensor<float>(new[] { batch, heads, seqQ, dV });

        engine.ScaledDotProductAttentionInto(destination, q, k, v, scale);

        var expArr = expected.GetDataArray();
        var actArr = destination.GetDataArray();
        Assert.Equal(expArr.Length, actArr.Length);
        for (int i = 0; i < expArr.Length; i++)
        {
            Assert.True(
                Math.Abs(expArr[i] - actArr[i]) < 1e-4f,
                $"Mismatch at index {i}: expected={expArr[i]}, actual={actArr[i]}");
        }
    }

    [Fact]
    public void ScaledDotProductAttentionInto_ProductExceedsIntMaxValue_SucceedsWithRowBlockScratch()
    {
        var engine = new CpuEngine();
        // batch * heads * seqQ * seqK = 32 * 32 * 2000 * 1050 = 2,150,400,000 > int.MaxValue,
        // which used to overflow int32 or throw ArgumentOutOfRangeException when allocating the full
        // [batch * heads * seqQ * seqK] scratch buffer. Per-block O(SdpaRowBlock * seqK) scratch is ~268 KB.
        const int batch = 32;
        const int heads = 32;
        const int seqQ = 2000;
        const int seqK = 1050;
        const int dK = 1;
        const int dV = 1;

        var qData = new float[batch * heads * seqQ * dK];
        var kData = new float[batch * heads * seqK * dK];
        var vData = new float[batch * heads * seqK * dV];
        for (int i = 0; i < vData.Length; i++) vData[i] = 2.5f;

        var q = new Tensor<float>(qData, new[] { batch, heads, seqQ, dK });
        var k = new Tensor<float>(kData, new[] { batch, heads, seqK, dK });
        var v = new Tensor<float>(vData, new[] { batch, heads, seqK, dV });
        var destination = new Tensor<float>(new[] { batch, heads, seqQ, dV });

        engine.ScaledDotProductAttentionInto(destination, q, k, v, scale: 1.0);

        var outData = destination.GetDataArray();
        // Constant V = 2.5f with uniform zero Q/K gives exact softmax average = 2.5f everywhere.
        Assert.InRange(outData[0], 2.49f, 2.51f);
        Assert.InRange(outData[outData.Length / 2], 2.49f, 2.51f);
        Assert.InRange(outData[outData.Length - 1], 2.49f, 2.51f);
    }

    [Fact]
    public void ScaledDotProductAttention_EmptyBatchWithHugeSeqProduct_SucceedsForFloatAndDouble()
    {
        var engine = new CpuEngine();

        var qf = new Tensor<float>(new[] { 0, 1, 50000, 1 });
        var kf = new Tensor<float>(new[] { 0, 1, 50000, 1 });
        var vf = new Tensor<float>(new[] { 0, 1, 50000, 1 });
        var outF = engine.ScaledDotProductAttention(qf, kf, vf, mask: null, scale: 1.0, out var weightsF);
        Assert.Equal(0, outF.Length);
        Assert.Equal(0, weightsF.Length);

        var qd = new Tensor<double>(new[] { 0, 1, 50000, 1 });
        var kd = new Tensor<double>(new[] { 0, 1, 50000, 1 });
        var vd = new Tensor<double>(new[] { 0, 1, 50000, 1 });
        var outD = engine.ScaledDotProductAttention(qd, kd, vd, mask: null, scale: 1.0, out var weightsD);
        Assert.Equal(0, outD.Length);
        Assert.Equal(0, weightsD.Length);
    }

    [Fact]
    public void ScaledDotProductAttentionInto_EmptySeqK_ClearsPrefilledDestination()
    {
        var engine = new CpuEngine();
        var q = new Tensor<float>(new[] { 1f, 2f }, new[] { 1, 1, 2, 1 });
        var k = new Tensor<float>(new[] { 1, 1, 0, 1 });
        var v = new Tensor<float>(new[] { 1, 1, 0, 1 });
        var destination = new Tensor<float>(new[] { 7f, 7f }, new[] { 1, 1, 2, 1 });

        engine.ScaledDotProductAttentionInto(destination, q, k, v, scale: 1.0);

        var outData = destination.GetDataArray();
        Assert.Equal(2, outData.Length);
        Assert.Equal(0f, outData[0]);
        Assert.Equal(0f, outData[1]);
    }
}
