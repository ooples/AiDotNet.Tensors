using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.LinearAlgebra.Named;
using AiDotNet.Tensors.LinearAlgebra.Nested;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave45Tests
{
    [Fact]
    public void BoolOperations_SimdVectorizedOps_MatchScalarSemantics()
    {
        var ops = new BoolOperations();
        int n = 137;
        var a = new bool[n];
        var b = new bool[n];
        for (int i = 0; i < n; i++) { a[i] = (i % 3) == 0; b[i] = (i % 5) == 0; }
        var dst = new bool[n];

        ops.Add(a, b, dst);
        for (int i = 0; i < n; i++) Assert.Equal(a[i] | b[i], dst[i]);

        ops.Subtract(a, b, dst);
        for (int i = 0; i < n; i++) Assert.Equal(a[i] ^ b[i], dst[i]);

        ops.Multiply(a, b, dst);
        for (int i = 0; i < n; i++) Assert.Equal(a[i] & b[i], dst[i]);

        ops.Negate(a, dst);
        for (int i = 0; i < n; i++) Assert.Equal(!a[i], dst[i]);

        Assert.True(ops.Dot(a, b));
        Assert.True(ops.Sum(a));
        Assert.True(ops.Max(a));
        Assert.False(ops.Min(a));

        var allTrue = new bool[n];
        for (int i = 0; i < n; i++) allTrue[i] = true;
        Assert.True(ops.Min(allTrue));
        var allFalse = new bool[n];
        Assert.False(ops.Sum(allFalse));
        Assert.False(ops.Dot(a, allFalse));

        var floats = new float[n];
        ops.ToFloatSpan(a, floats);
        var back = new bool[n];
        ops.FromFloatSpan(floats, back);
        for (int i = 0; i < n; i++) Assert.Equal(a[i], back[i]);
    }

    [Fact]
    public void BitOperations_SimdVectorizedOps_MatchScalarSemantics()
    {
        var ops = new BitOperations();
        int n = 137;
        var a = new Bit[n];
        var b = new Bit[n];
        for (int i = 0; i < n; i++) { a[i] = (i % 3) == 0 ? Bit.True : Bit.False; b[i] = (i % 5) == 0 ? Bit.True : Bit.False; }
        var dst = new Bit[n];

        ops.Add(a, b, dst);
        for (int i = 0; i < n; i++) Assert.Equal(a[i] | b[i], dst[i]);

        ops.Subtract(a, b, dst);
        for (int i = 0; i < n; i++) Assert.Equal(a[i] ^ b[i], dst[i]);

        ops.Multiply(a, b, dst);
        for (int i = 0; i < n; i++) Assert.Equal(a[i] & b[i], dst[i]);

        ops.Negate(a, dst);
        for (int i = 0; i < n; i++) Assert.Equal(!a[i], dst[i]);

        Assert.Equal(Bit.True, ops.Dot(a, b));
        Assert.Equal(Bit.True, ops.Sum(a));
        Assert.Equal(Bit.True, ops.Max(a));
        Assert.Equal(Bit.False, ops.Min(a));

        var floats = new float[n];
        ops.ToFloatSpan(a, floats);
        var back = new Bit[n];
        ops.FromFloatSpan(floats, back);
        for (int i = 0; i < n; i++) Assert.Equal(a[i], back[i]);
    }

    [Fact]
    public void NamedOps_AddAndMultiply_MonotonicAndPermuted_MatchReference()
    {
        int b = 4, c = 6, h = 5;
        var aData = new float[b * c * h];
        for (int i = 0; i < aData.Length; i++) aData[i] = i * 0.5f;
        var aNamed = new NamedTensor<float>(new Tensor<float>(aData, new[] { b, c, h }), "B", "C", "H");

        // Monotonic subset: ["C"]
        var cData = new float[c];
        for (int i = 0; i < c; i++) cData[i] = (i + 1) * 2f;
        var cNamed = new NamedTensor<float>(new Tensor<float>(cData, new[] { c }), "C");
        var sumMono = NamedOps.Add(aNamed, cNamed);
        var mulMono = NamedOps.Multiply(aNamed, cNamed);
        for (int bi = 0; bi < b; bi++)
            for (int ci = 0; ci < c; ci++)
                for (int hi = 0; hi < h; hi++)
                {
                    float aVal = aData[(bi * c + ci) * h + hi];
                    Assert.Equal(aVal + cData[ci], sumMono.Tensor[bi, ci, hi], 5);
                    Assert.Equal(aVal * cData[ci], mulMono.Tensor[bi, ci, hi], 5);
                }

        // Permuted subset: ["H", "B"]
        var hbData = new float[h * b];
        for (int i = 0; i < hbData.Length; i++) hbData[i] = (i + 1) * 0.25f;
        var hbNamed = new NamedTensor<float>(new Tensor<float>(hbData, new[] { h, b }), "H", "B");
        var sumPerm = NamedOps.Add(aNamed, hbNamed);
        var mulPerm = NamedOps.Multiply(aNamed, hbNamed);
        for (int bi = 0; bi < b; bi++)
            for (int ci = 0; ci < c; ci++)
                for (int hi = 0; hi < h; hi++)
                {
                    float aVal = aData[(bi * c + ci) * h + hi];
                    float hbVal = hbData[hi * b + bi];
                    Assert.Equal(aVal + hbVal, sumPerm.Tensor[bi, ci, hi], 5);
                    Assert.Equal(aVal * hbVal, mulPerm.Tensor[bi, ci, hi], 5);
                }
    }

    [Fact]
    public void NestedTensor_And_StructuredBridges_RoundTripExact()
    {
        var rows = new List<Tensor<float>>
        {
            new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6 }, new[] { 2, 3 }),
            new Tensor<float>(new float[] { 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18 }, new[] { 4, 3 }),
            new Tensor<float>(new float[] { 19, 20, 21 }, new[] { 1, 3 }),
        };
        var nested = NestedTensor<float>.FromList(rows);
        var padded = nested.ToPadded(-99f);
        Assert.Equal(new[] { 3, 4, 3 }, padded._shape);
        Assert.Equal(-99f, padded[0, 2, 0]);
        Assert.Equal(-99f, padded[2, 1, 2]);
        Assert.Equal(18f, padded[1, 3, 2]);

        var masked = StructuredBridges.NestedToMasked(nested, -99f);
        var restored = StructuredBridges.MaskedToNested(masked);
        Assert.Equal(nested.BatchSize, restored.BatchSize);
        Assert.Equal(nested.FeatureSize, restored.FeatureSize);
        for (int b = 0; b < nested.BatchSize; b++)
            Assert.Equal(nested.RowLength(b), restored.RowLength(b));
        for (int i = 0; i < nested.Values.Length; i++)
            Assert.Equal(nested.Values.AsSpan()[i], restored.Values.AsSpan()[i]);
    }

    [Fact]
    public void DirectConv2DHelper_Conv2D3x3_MatchesScalarReference()
    {
        int batch = 2, inC = 3, h = 12, w = 14, outC = 4, pad = 1;
        var rng = new Random(4501);
        var input = new float[batch * inC * h * w];
        var kernel = new float[outC * inC * 9];
        for (int i = 0; i < input.Length; i++) input[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < kernel.Length; i++) kernel[i] = (float)(rng.NextDouble() * 0.5 - 0.25);

        var output = new float[batch * outC * h * w];
        DirectConv2DHelper.Conv2D3x3(input, kernel, output, batch, inC, h, w, outC, pad, pad);

        for (int b = 0; b < batch; b++)
            for (int oc = 0; oc < outC; oc++)
                for (int oh = 0; oh < h; oh++)
                    for (int ow = 0; ow < w; ow++)
                    {
                        double sum = 0;
                        for (int ic = 0; ic < inC; ic++)
                            for (int kh = 0; kh < 3; kh++)
                                for (int kw = 0; kw < 3; kw++)
                                {
                                    int ih = oh + kh - pad;
                                    int iw = ow + kw - pad;
                                    if (ih >= 0 && ih < h && iw >= 0 && iw < w)
                                        sum += (double)input[((b * inC + ic) * h + ih) * w + iw] * kernel[(oc * inC + ic) * 9 + kh * 3 + kw];
                                }
                        Assert.True(Math.Abs(output[((b * outC + oc) * h + oh) * w + ow] - (float)sum) < 1e-4f);
                    }
    }
}
