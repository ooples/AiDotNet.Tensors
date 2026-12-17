// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Simd;

/// <summary>
/// Numerical parity and zero-allocation regression tests for CPU SIMD serving kernels:
/// SwiGLU, RMSNorm, ApplyRoPEInterleaved, Q8/Q4 fused dequant-GEMV, and Int4/Int8 dequantization.
/// </summary>
public sealed class CpuServingSimdTests
{
    [Theory]
    [InlineData(1, 1, 16, -1)]
    [InlineData(1, 1, 38, -1)]
    [InlineData(2, 5, 130, -1)]
    [InlineData(2, 12, 7, 1)]
    public void SwiGLU_Float_MatchesScalarReference(int d0, int d1, int d2, int dim)
    {
        var engine = new CpuEngine();
        var rng = new Random(101 + d0 * 7 + d1 * 13 + d2);
        int len = d0 * d1 * d2;
        var data = new float[len];
        for (int i = 0; i < len; i++)
            data[i] = (float)(rng.NextDouble() * 4.0 - 2.0);

        var input = new Tensor<float>(data, new[] { d0, d1, d2 });
        var output = engine.SwiGLU(input, dim);

        int actualDim = dim < 0 ? 3 + dim : dim;
        int dimSize = input._shape[actualDim];
        int halfSize = dimSize / 2;
        int innerSize = 1;
        for (int i = actualDim + 1; i < 3; i++) innerSize *= input._shape[i];
        int outerSize = 1;
        for (int i = 0; i < actualDim; i++) outerSize *= input._shape[i];

        var outSpan = output.AsSpan();
        Assert.Equal(len / 2, outSpan.Length);

        for (int outer = 0; outer < outerSize; outer++)
        {
            for (int h = 0; h < halfSize; h++)
            {
                for (int inner = 0; inner < innerSize; inner++)
                {
                    int aIdx = outer * dimSize * innerSize + h * innerSize + inner;
                    int bIdx = outer * dimSize * innerSize + (h + halfSize) * innerSize + inner;
                    int outIdx = outer * halfSize * innerSize + h * innerSize + inner;
                    float a = data[aIdx];
                    float b = data[bIdx];
                    float expected = a * (b / (1f + MathF.Exp(-b)));
                    float diff = MathF.Abs(outSpan[outIdx] - expected);
                    float tol = MathF.Max(1e-4f, MathF.Abs(expected) * 1e-4f);
                    Assert.True(diff <= tol, $"SwiGLU float mismatch at {outIdx}: got {outSpan[outIdx]}, expected {expected}, diff={diff}");
                }
            }
        }
    }

    [Fact]
    public void SwiGLU_Double_MatchesScalarReference()
    {
        var engine = new CpuEngine();
        var rng = new Random(202);
        var data = new double[2 * 3 * 26];
        for (int i = 0; i < data.Length; i++)
            data[i] = rng.NextDouble() * 4.0 - 2.0;

        var input = new Tensor<double>(data, new[] { 2, 3, 26 });
        var output = engine.SwiGLU(input, -1);
        var outSpan = output.AsSpan();

        for (int row = 0; row < 6; row++)
        {
            for (int h = 0; h < 13; h++)
            {
                double a = data[row * 26 + h];
                double b = data[row * 26 + 13 + h];
                double expected = a * (b / (1.0 + Math.Exp(-b)));
                Assert.InRange(Math.Abs(outSpan[row * 13 + h] - expected), 0.0, 1e-12);
            }
        }
    }

    [Theory]
    [InlineData(1, 19)]
    [InlineData(1, 64)]
    [InlineData(4, 131)]
    [InlineData(8, 512)]
    public void RMSNorm_Float_MatchesScalarReference(int rows, int fs)
    {
        var engine = new CpuEngine();
        var rng = new Random(303 + rows * 31 + fs);
        var xArr = new float[rows * fs];
        var gArr = new float[fs];
        for (int i = 0; i < xArr.Length; i++) xArr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < gArr.Length; i++) gArr[i] = (float)(rng.NextDouble() + 0.5);

        var x = new Tensor<float>(xArr, new[] { rows, fs });
        var gamma = new Tensor<float>(gArr, new[] { fs });
        const double eps = 1e-6;

        var y = engine.RMSNorm(x, gamma, eps, out var rms);
        var ySpan = y.AsSpan();
        var rmsSpan = rms.AsSpan();

        for (int r = 0; r < rows; r++)
        {
            double sumSq = 0.0;
            for (int f = 0; f < fs; f++)
            {
                double v = xArr[r * fs + f];
                sumSq += v * v;
            }
            float expectedRms = (float)Math.Sqrt(sumSq / fs + eps);
            Assert.InRange(MathF.Abs(rmsSpan[r] - expectedRms), 0f, 1e-5f);
            float invRms = 1f / expectedRms;
            for (int f = 0; f < fs; f++)
            {
                float expected = gArr[f] * (xArr[r * fs + f] * invRms);
                Assert.InRange(MathF.Abs(ySpan[r * fs + f] - expected), 0f, 1e-5f);
            }
        }
    }

    [Theory]
    [InlineData(1, 21)]
    [InlineData(4, 68)]
    public void RMSNorm_Double_MatchesScalarReference(int rows, int fs)
    {
        var engine = new CpuEngine();
        var rng = new Random(404 + rows * 17 + fs);
        var xArr = new double[rows * fs];
        var gArr = new double[fs];
        for (int i = 0; i < xArr.Length; i++) xArr[i] = rng.NextDouble() * 2.0 - 1.0;
        for (int i = 0; i < gArr.Length; i++) gArr[i] = rng.NextDouble() + 0.5;

        var x = new Tensor<double>(xArr, new[] { rows, fs });
        var gamma = new Tensor<double>(gArr, new[] { fs });
        const double eps = 1e-6;

        var y = engine.RMSNorm(x, gamma, eps, out var rms);
        var ySpan = y.AsSpan();
        var rmsSpan = rms.AsSpan();

        for (int r = 0; r < rows; r++)
        {
            double sumSq = 0.0;
            for (int f = 0; f < fs; f++)
            {
                double v = xArr[r * fs + f];
                sumSq += v * v;
            }
            double expectedRms = Math.Sqrt(sumSq / fs + eps);
            Assert.InRange(Math.Abs(rmsSpan[r] - expectedRms), 0.0, 1e-12);
            double invRms = 1.0 / expectedRms;
            for (int f = 0; f < fs; f++)
            {
                double expected = gArr[f] * (xArr[r * fs + f] * invRms);
                Assert.InRange(Math.Abs(ySpan[r * fs + f] - expected), 0.0, 1e-12);
            }
        }
    }

    [Theory]
    [InlineData(1, 4, 1, 6, 5)]
    [InlineData(1, 8, 1, 128, 17)]
    [InlineData(2, 4, 7, 38, 3)]
    public void ApplyRoPEInterleaved_Float_MatchesScalarReference(int batch, int heads, int seqLen, int headDim, int startPos)
    {
        var engine = new CpuEngine();
        var rng = new Random(505 + headDim * 11 + startPos);
        int half = headDim / 2;
        int maxSeq = startPos + seqLen + 4;

        var cosArr = new float[maxSeq * half];
        var sinArr = new float[maxSeq * half];
        for (int p = 0; p < maxSeq; p++)
        {
            for (int i = 0; i < half; i++)
            {
                double ang = p / Math.Pow(10000.0, 2.0 * i / headDim);
                cosArr[p * half + i] = (float)Math.Cos(ang);
                sinArr[p * half + i] = (float)Math.Sin(ang);
            }
        }

        var inArr = new float[batch * heads * seqLen * headDim];
        for (int i = 0; i < inArr.Length; i++) inArr[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var input = new Tensor<float>(inArr, new[] { batch, heads, seqLen, headDim });
        var cos = new Tensor<float>(cosArr, new[] { maxSeq, half });
        var sin = new Tensor<float>(sinArr, new[] { maxSeq, half });

        var output = engine.ApplyRoPEInterleaved(input, cos, sin, startPos);
        var outSpan = output.AsSpan();

        int rows = inArr.Length / headDim;
        for (int row = 0; row < rows; row++)
        {
            int pos = startPos + (row % seqLen);
            for (int i = 0; i < half; i++)
            {
                float c = cosArr[pos * half + i];
                float s = sinArr[pos * half + i];
                float xEven = inArr[row * headDim + 2 * i];
                float xOdd = inArr[row * headDim + 2 * i + 1];
                float expEven = xEven * c - xOdd * s;
                float expOdd = xEven * s + xOdd * c;
                Assert.InRange(MathF.Abs(outSpan[row * headDim + 2 * i] - expEven), 0f, 1e-5f);
                Assert.InRange(MathF.Abs(outSpan[row * headDim + 2 * i + 1] - expOdd), 0f, 1e-5f);
            }
        }
    }

#if NET5_0_OR_GREATER
    [Theory]
    [InlineData(1, 65, 37, 32)]
    [InlineData(2, 64, 96, 32)]
    [InlineData(1, 48, 128, 0)]
    public void Q8AndQ4MatMul_MatchDequantReference_AndZeroAlloc(int m, int k, int n, int groupSize)
    {
        var rng = new Random(606 + m * 13 + k * 7 + n);
        var act = new float[m * k];
        for (int i = 0; i < act.Length; i++) act[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var wFloat = new float[k * n];
        for (int i = 0; i < wFloat.Length; i++) wFloat[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        int effGroup = groupSize <= 0 ? k * n : groupSize;
        if ((effGroup & 1) != 0) effGroup++;

        // Q8
        var wInt8 = new sbyte[k * n];
        var scale8 = QuantizationHelpersInt8.QuantizeInt8(wFloat, wInt8, effGroup);
        var deq8 = new float[k * n];
        QuantizationHelpersInt8.DequantizeInt8(wInt8, scale8, deq8);

        var out8 = new float[m * n];
        FusedDequantMatmulKernels.Q8MatMul(act, wInt8, scale8, out8, m, k, n);
        long allocBefore8 = GC.GetAllocatedBytesForCurrentThread();
        FusedDequantMatmulKernels.Q8MatMul(act, wInt8, scale8, out8, m, k, n);
        long allocDelta8 = GC.GetAllocatedBytesForCurrentThread() - allocBefore8;
        Assert.Equal(0L, allocDelta8);

        // Q4
        var wInt4 = new PackedInt4[(k * n + 1) / 2];
        var scale4 = QuantizationHelpers.QuantizeInt4(wFloat, wInt4, effGroup);
        var deq4 = new float[k * n];
        QuantizationHelpers.DequantizeInt4(wInt4, scale4, deq4);

        var out4 = new float[m * n];
        FusedDequantMatmulKernels.Q4MatMul(act, wInt4, scale4, out4, m, k, n);
        long allocBefore4 = GC.GetAllocatedBytesForCurrentThread();
        FusedDequantMatmulKernels.Q4MatMul(act, wInt4, scale4, out4, m, k, n);
        long allocDelta4 = GC.GetAllocatedBytesForCurrentThread() - allocBefore4;
        Assert.Equal(0L, allocDelta4);

        // Verify numerical parity vs explicit dequantize + matmul
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                float ref8 = 0f, ref4 = 0f;
                for (int kk = 0; kk < k; kk++)
                {
                    ref8 += act[i * k + kk] * deq8[kk * n + j];
                    ref4 += act[i * k + kk] * deq4[kk * n + j];
                }
                float err8 = MathF.Abs(out8[i * n + j] - ref8) / MathF.Max(1e-5f, MathF.Abs(ref8));
                float err4 = MathF.Abs(out4[i * n + j] - ref4) / MathF.Max(1e-5f, MathF.Abs(ref4));
                Assert.True(err8 < 1e-4f, $"Q8 mismatch at ({i},{j}): got {out8[i * n + j]}, ref {ref8}, relErr={err8}");
                Assert.True(err4 < 1e-4f, $"Q4 mismatch at ({i},{j}): got {out4[i * n + j]}, ref {ref4}, relErr={err4}");
            }
        }
    }
#endif

    [Theory]
    [InlineData(1, 32)]
    [InlineData(31, 32)]
    [InlineData(33, 32)]
    [InlineData(100, 32)]
    [InlineData(257, 64)]
    public void DequantizeInt4AndInt8_MatchScalarReference(int n, int groupSize)
    {
        var rng = new Random(707 + n * 19 + groupSize);
        var src = new float[n];
        for (int i = 0; i < n; i++) src[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        // Int8
        var q8 = new sbyte[n];
        var s8 = QuantizationHelpersInt8.QuantizeInt8(src, q8, groupSize);
        var dst8 = new float[n];
        QuantizationHelpersInt8.DequantizeInt8(q8, s8, dst8);
        for (int i = 0; i < n; i++)
        {
            float expected = q8[i] * s8.Scales[i / groupSize];
            Assert.Equal(expected, dst8[i]);
        }

        // Int4
        var q4 = new PackedInt4[(n + 1) / 2];
        var s4 = QuantizationHelpers.QuantizeInt4(src, q4, groupSize);
        var dst4 = new float[n];
        QuantizationHelpers.DequantizeInt4(q4, s4, dst4);
        for (int i = 0; i < n; i++)
        {
            int nib = (i & 1) == 0 ? q4[i >> 1].LoNibble : q4[i >> 1].HiNibble;
            float expected = nib * s4.Scales[i / groupSize];
            Assert.Equal(expected, dst4[i]);
        }
    }

    [Fact]
    public void DequantizeInt4_OddGroupSize_HighNibbleStartAndOversizedGroup()
    {
        // 67 values with groupSize = 33 -> group 0: [0..32] (low start), group 1: [33..65] (high nibble start + 32-SIMD), group 2: [66] (tail).
        const int n = 67;
        const int groupSize = 33;
        var scales = new QuantizationScale(new[] { 0.25f, 1.5f, -3.0f }, groupSize);
        var packed = new PackedInt4[(n + 1) / 2];
        var expectedNibbles = new int[n];
        for (int i = 0; i < n; i++)
        {
            // Cover signed int4 range [-8, 7]
            expectedNibbles[i] = (i % 16) - 8;
        }
        for (int b = 0; b < packed.Length; b++)
        {
            int lo = expectedNibbles[b * 2];
            int hi = (b * 2 + 1 < n) ? expectedNibbles[b * 2 + 1] : 0;
            packed[b] = PackedInt4.FromInts(lo, hi);
        }

        var dst = new float[n];
        QuantizationHelpers.DequantizeInt4(packed, scales, dst);
        for (int i = 0; i < n; i++)
        {
            float expected = expectedNibbles[i] * scales.Scales[i / groupSize];
            Assert.Equal(expected, dst[i]);
        }

        // Oversized GroupSize = int.MaxValue must not overflow (n + groupSize - 1) / groupSize.
        var tinyPacked = new[] { new PackedInt4(0x21) }; // lo=1, hi=2
        var hugeGroupScale = new QuantizationScale(new[] { 2.0f }, int.MaxValue);
        var tinyDst = new float[2];
        QuantizationHelpers.DequantizeInt4(tinyPacked, hugeGroupScale, tinyDst);
        Assert.Equal(2.0f, tinyDst[0]);
        Assert.Equal(4.0f, tinyDst[1]);
    }

    [Fact]
    public void SwiGLU_ExtremeGates_VectorLanesMatchScalarTail()
    {
        var engine = new CpuEngine();
        // 9 pairs (8 SIMD lanes + 1 scalar tail) for each extreme case
        var cases = new (float a, float b)[]
        {
            (1.0f, -float.MaxValue),
            (1e38f, -100.0f),
            (float.MaxValue, -88.5f),
            (2.0f, 100.0f),
        };

        foreach (var (aVal, bVal) in cases)
        {
            var data = new float[18];
            for (int i = 0; i < 9; i++)
            {
                data[i] = aVal;
                data[9 + i] = bVal;
            }
            var input = new Tensor<float>(data, new[] { 18 });
            var output = engine.SwiGLU(input);
            float scalarTail = output[8];
            for (int i = 0; i < 8; i++)
            {
                Assert.Equal(scalarTail, output[i]);
            }
        }
    }

    [Fact]
    public void ApplyRoPEInterleaved_RejectsNegativeStartAndShortTables()
    {
        var engine = new CpuEngine();
        var input = new Tensor<float>(new float[1 * 4 * 8], new[] { 1, 4, 8 });
        var shortCos = new Tensor<float>(new float[2 * 4], new[] { 2, 4 });
        var validTable = new Tensor<float>(new float[4 * 4], new[] { 4, 4 });

        Assert.Throws<ArgumentOutOfRangeException>(() => engine.ApplyRoPEInterleaved(input, validTable, validTable, -1));
        Assert.Throws<ArgumentException>(() => engine.ApplyRoPEInterleaved(input, shortCos, validTable, 0));
        Assert.Throws<ArgumentException>(() => engine.ApplyRoPEInterleaved(input, validTable, shortCos, 0));

        // Valid [4,4] tables succeed
        var ok = engine.ApplyRoPEInterleaved(input, validTable, validTable, 0);
        Assert.Equal(new[] { 1, 4, 8 }, ok.Shape.ToArray());
    }

#if NET5_0_OR_GREATER
    [Fact]
    public void FusedDequantMatmul_ScaleOrderOverlapAndLongBounds()
    {
        // Scale applied to weight before activation: 2^127 * (0 * 2) = 0 (never NaN).
        float bigAct = MathF.Pow(2f, 127f);
        var act = new[] { bigAct };
        var w8 = new sbyte[] { 0 };
        var w4 = new[] { PackedInt4.FromInts(0, 0) };
        var scale = new QuantizationScale(new[] { 2.0f }, 0);
        var out8 = new float[1];
        var out4 = new float[1];

        FusedDequantMatmulKernels.Q8MatMul(act, w8, scale, out8, 1, 1, 1);
        FusedDequantMatmulKernels.Q4MatMul(act, w4, scale, out4, 1, 1, 1);
        Assert.Equal(0.0f, out8[0]);
        Assert.Equal(0.0f, out4[0]);

        // Overlapping activation/output span (in-place 1x1 product)
        var inplace8 = new[] { 3.0f };
        var w8One = new sbyte[] { 4 };
        FusedDequantMatmulKernels.Q8MatMul(inplace8, w8One, new QuantizationScale(new[] { 0.5f }, 0), inplace8, 1, 1, 1);
        Assert.Equal(6.0f, inplace8[0]);

        var inplace4 = new[] { 3.0f };
        var w4One = new[] { PackedInt4.FromInts(4, 0) };
        FusedDequantMatmulKernels.Q4MatMul(inplace4, w4One, new QuantizationScale(new[] { 0.5f }, 0), inplace4, 1, 1, 1);
        Assert.Equal(6.0f, inplace4[0]);

        // Dimension overflow check (65536 * 65536 wraps int32 to 0, must throw ArgumentException)
        Assert.Throws<ArgumentException>(() =>
            FusedDequantMatmulKernels.Q8MatMul(Array.Empty<float>(), Array.Empty<sbyte>(), scale, Array.Empty<float>(), 65536, 65536, 1));
        Assert.Throws<ArgumentException>(() =>
            FusedDequantMatmulKernels.Q4MatMul(Array.Empty<float>(), Array.Empty<PackedInt4>(), scale, Array.Empty<float>(), 65536, 65536, 1));
    }
#endif

    [Fact]
    public void AutoTensorCache_DoesNotReuseSharedStorageViewsForServingOps()
    {
        var engine = new CpuEngine();
        var parent = new Tensor<float>(new float[] { 10f, 20f, 30f, 40f, 50f, 60f, 70f, 80f }, new[] { 2, 4 });
        var rowView = parent.Slice(0, 1, 2); // [1, 4] view at offset 4 sharing parent storage (end index is exclusive)
        Assert.True(rowView.IsView);

        // Returning the view to AutoTensorCache must be ignored so subsequent ops cannot overwrite parent.
        AiDotNet.Tensors.Helpers.AutoTensorCache.Return(rowView);

        // SwiGLU [1, 8] -> [1, 4]
        var swigluIn = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f, 0.5f, 0.5f, 0.5f, 0.5f }, new[] { 1, 8 });
        var swigluOut = engine.SwiGLU(swigluIn);
        Assert.Equal(50f, parent[1, 0]);
        Assert.Equal(80f, parent[1, 3]);
        Assert.True(swigluOut[0, 0] > 0f && swigluOut[0, 0] < 1f);

        // RMSNorm [1, 4] -> [1, 4]
        var rmsIn = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 1, 4 });
        var gamma = new Tensor<float>(new float[] { 1f, 1f, 1f, 1f }, new[] { 4 });
        var rmsOut = engine.RMSNorm(rmsIn, gamma, 1e-6, out var rmsStat);
        Assert.Equal(50f, parent[1, 0]);
        Assert.Equal(80f, parent[1, 3]);
        Assert.True(Math.Abs(rmsOut[0, 0] - (1f / MathF.Sqrt(7.5f + 1e-6f))) < 1e-4f);
        Assert.True(Math.Abs(rmsStat[0] - MathF.Sqrt(7.5f + 1e-6f)) < 1e-4f);

        // RoPE [1, 4] -> [1, 4]
        var cos = new Tensor<float>(new float[] { 1f, 1f }, new[] { 1, 2 });
        var sin = new Tensor<float>(new float[] { 0f, 0f }, new[] { 1, 2 });
        var ropeOut = engine.ApplyRoPEInterleaved(rmsIn, cos, sin, 0);
        Assert.Equal(50f, parent[1, 0]);
        Assert.Equal(80f, parent[1, 3]);
        Assert.Equal(1f, ropeOut[0, 0]);
        Assert.Equal(4f, ropeOut[0, 3]);
    }
}
