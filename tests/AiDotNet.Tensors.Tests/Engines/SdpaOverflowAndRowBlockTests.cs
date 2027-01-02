using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Regression tests for ooples/AiDotNet.Tensors#2025:
/// 1) Checked long buffer-size arithmetic in ScaledDotProductAttention (float, double, generic)
///    prevents silent int32 wrap-around into negative ArrayPool.Rent lengths.
/// 2) Output-only ScaledDotProductAttentionFloatInto allocates per SdpaRowBlock tile for large
///    sequences so memory scales as O(SdpaRowBlock * seqK) instead of O(B * H * seqQ * seqK).
/// </summary>
public class SdpaOverflowAndRowBlockTests
{
    [Fact]
    public void CheckedAttentionBufferLength_OverflowingInt32_ThrowsDescriptiveArgumentOutOfRange()
    {
        const int batch = 1, heads = 1, seqQ = 50_000, seqK = 50_000;
        long elements = (long)batch * heads * seqQ * seqK; // 2,500,000,000 > int.MaxValue

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            CpuEngine.CheckedAttentionBufferLength(elements, sizeof(float), "weights", batch, heads, seqQ, seqK));

        Assert.Contains("batch=1", ex.Message);
        Assert.Contains("heads=1", ex.Message);
        Assert.Contains("seqQ=50000", ex.Message);
        Assert.Contains("seqK=50000", ex.Message);
        Assert.Contains("bytes", ex.Message);
    }

    [Fact]
    public void ScaledDotProductAttention_Float_WhenScoresExceedInt32_ThrowsClearShapeErrorInsteadOfNegativeRent()
    {
        var engine = new CpuEngine();
        // Q, K, V are tiny (50k * 1 = 200 KB each), while seqQ * seqK = 2,500,000,000 wraps negative in int32.
        var q = new Tensor<float>(new[] { 1, 1, 50_000, 1 });
        var k = new Tensor<float>(new[] { 1, 1, 50_000, 1 });
        var v = new Tensor<float>(new[] { 1, 1, 50_000, 1 });

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            engine.ScaledDotProductAttention(q, k, v, mask: null, scale: 1.0, out _));

        Assert.Contains("seqQ=50000", ex.Message);
        Assert.Contains("seqK=50000", ex.Message);
        Assert.DoesNotContain("minimumLength", ex.Message);
    }

    [Fact]
    public void ScaledDotProductAttention_Double_WhenScoresExceedInt32_ThrowsClearShapeErrorInsteadOfNegativeRent()
    {
        var engine = new CpuEngine();
        var q = new Tensor<double>(new[] { 1, 1, 50_000, 1 });
        var k = new Tensor<double>(new[] { 1, 1, 50_000, 1 });
        var v = new Tensor<double>(new[] { 1, 1, 50_000, 1 });

        var ex = Assert.Throws<ArgumentOutOfRangeException>(() =>
            engine.ScaledDotProductAttention(q, k, v, mask: null, scale: 1.0, out _));

        Assert.Contains("seqQ=50000", ex.Message);
        Assert.Contains("seqK=50000", ex.Message);
        Assert.DoesNotContain("minimumLength", ex.Message);
    }

    [Fact]
    public void ScaledDotProductAttentionFloatInto_AboveResidentThreshold_MatchesReferenceSdpa()
    {
        var engine = new CpuEngine();
        // batch=1, heads=2, seqQ=1536, seqK=1536 -> 4,718,592 floats > 4,194,304 resident threshold
        // exercises the per-SdpaRowBlock tiled path while remaining fast for reference comparison.
        const int batch = 1, heads = 2, seqQ = 1536, seqK = 1536, dk = 8, dv = 8;
        var rng = new Random(2025);
        var q = Rand(rng, batch, heads, seqQ, dk);
        var k = Rand(rng, batch, heads, seqK, dk);
        var v = Rand(rng, batch, heads, seqK, dv);

        double scale = 1.0 / Math.Sqrt(dk);
        var expected = engine.ScaledDotProductAttention(q, k, v, mask: null, scale: scale, out _);

        var actual = new float[batch * heads * seqQ * dv];
        engine.ScaledDotProductAttentionFloatInto(
            q.GetDataArray(), 0, heads * seqQ * dk, seqQ * dk, dk,
            k.GetDataArray(), 0, heads * seqK * dk, seqK * dk, dk,
            v.GetDataArray(), 0, heads * seqK * dv, seqK * dv, dv,
            actual, mask: null, scaleValue: scale,
            batch: batch, heads: heads, seqQ: seqQ, d_k: dk, seqK: seqK, d_v: dv);

        var expectedArr = expected.GetDataArray();
        Assert.Equal(expectedArr.Length, actual.Length);
        float maxDiff = 0f;
        for (int i = 0; i < actual.Length; i++)
        {
            float d = Math.Abs(expectedArr[i] - actual[i]);
            if (d > maxDiff) maxDiff = d;
        }

        Assert.True(maxDiff < 1e-4f, $"Tiled row-block SDPA diverged from reference by {maxDiff:E3}");
    }

    private static Tensor<float> Rand(Random rng, params int[] shape)
    {
        var t = new Tensor<float>(shape);
        var span = t.AsWritableSpan();
        for (int i = 0; i < span.Length; i++)
        {
            span[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        }

        return t;
    }
}
