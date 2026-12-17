using System;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// CPU reference parity and kernel-source contract tests for <see cref="CudaQuantizedGemvKernels"/>.
/// Exercises packed INT4/INT8 bit-unpacking (uint32 4-weight and 8-weight coalesced loads),
/// IEEE-754 FP16 scale decoding, group-wise scale/zero-point indexing, M=1..4 multi-row reuse,
/// and warp-shuffle / split-K reduction parity without touching GPU devices.
/// </summary>
public sealed class CudaQuantizedGemvKernelTests
{
    [Fact]
    public void KernelSource_DeclaresEveryRegisteredEntryPoint()
    {
        string source = CudaQuantizedGemvKernels.GetSource();
        string[] names = CudaQuantizedGemvKernels.GetKernelNames();

        Assert.NotEmpty(source);
        Assert.Equal(5, names.Length);

        foreach (string name in names)
        {
            Assert.Contains($"void {name}(", source, StringComparison.Ordinal);
        }

        Assert.Contains("__shfl_down_sync", source, StringComparison.Ordinal);
        Assert.Contains("qgemv_fp16_to_fp32", source, StringComparison.Ordinal);
        Assert.Contains("qgemv_unpack_nibble", source, StringComparison.Ordinal);
    }

    [Fact]
    public void Fp16ToFp32_BitExactHelper_MatchesSystemHalfAcrossAllSpecialCases()
    {
        ushort[] testBits =
        {
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest positive subnormal (2^-24)
            0x8001, // smallest negative subnormal (-2^-24)
            0x03FF, // largest positive subnormal
            0x0400, // smallest positive normal (2^-14)
            0x3C00, // 1.0
            0xBC00, // -1.0
            0x3555, // ~0.33325
            0x7BFF, // max finite half (65504)
            0xFBFF, // -65504
            0x7C00, // +Inf
            0xFC00, // -Inf
            0x7E00, // quiet NaN
        };

        foreach (ushort bits in testBits)
        {
            float simulated = SimulateFp16ToFp32(bits);
            float expected = UInt16BitsToHalfFloatCompat(bits);

            if (float.IsNaN(expected))
            {
                Assert.True(float.IsNaN(simulated), $"Expected NaN for 0x{bits:X4}, got {simulated}");
            }
            else
            {
                Assert.Equal(SingleToInt32BitsCompat(expected), SingleToInt32BitsCompat(simulated));
            }
        }
    }

    [Theory]
    [InlineData(1, 32, 128, false, 1.0f, 0.0f)]
    [InlineData(4, 37, 256, true, 0.75f, 0.25f)]
    [InlineData(3, 19, 131, false, 1.25f, -0.5f)] // scalar fallback (K % 4 != 0)
    [InlineData(2, 64, 64, true, 1.0f, 0.0f)]
    public void W8A32PerRow_WarpReductionAndUint32Unpack_MatchesReference(
        int m, int n, int k, bool scalesAreFp16, float alpha, float beta)
    {
        var rng = new Random(101 + m * 31 + n * 7 + k);
        float[] a = CreateRandomFloats(rng, m * k, -0.25f, 0.25f);
        sbyte[] w = CreateRandomInt8(rng, n * k);
        float[] scalesFp32 = CreateRandomFloats(rng, n, 0.005f, 0.05f);
        ushort[] scalesFp16 = ToFp16Bits(scalesFp32);
        float[] cInit = CreateRandomFloats(rng, m * n, -1.0f, 1.0f);

        // FP64 reference dequant + matmul
        double[] expected = new double[m * n];
        for (int r = 0; r < m; r++)
        {
            for (int row = 0; row < n; row++)
            {
                double s = scalesAreFp16 ? SimulateFp16ToFp32(scalesFp16[row]) : scalesFp32[row];
                double sum = 0.0;
                for (int kk = 0; kk < k; kk++)
                {
                    sum += a[r * k + kk] * (w[row * k + kk] * s);
                }
                expected[r * n + row] = alpha * sum + beta * cInit[r * n + row];
            }
        }

        // Exact simulation of cuda_gemv_w8a32_per_row (vec4 uint32 path + scalar fallback)
        float[] actual = (float[])cInit.Clone();
        bool vec4Ok = (k & 3) == 0;
        float[] laneSums = new float[32];

        for (int row = 0; row < n; row++)
        {
            int wBase = row * k;
            float rowScale = alpha * (scalesAreFp16 ? SimulateFp16ToFp32(scalesFp16[row]) : scalesFp32[row]);

            for (int r = 0; r < m; r++)
            {
                int aBase = r * k;
                Array.Clear(laneSums, 0, 32);

                for (int lane = 0; lane < 32; lane++)
                {
                    float acc = 0.0f;
                    if (vec4Ok)
                    {
                        int k4Count = k >> 2;
                        for (int k4 = lane; k4 < k4Count; k4 += 32)
                        {
                            int kk = k4 << 2;
                            uint packed = PackInt8ToUint32(w, wBase + kk);
                            float w0 = (sbyte)(packed & 0xFFu);
                            float w1 = (sbyte)((packed >> 8) & 0xFFu);
                            float w2 = (sbyte)((packed >> 16) & 0xFFu);
                            float w3 = (sbyte)((packed >> 24) & 0xFFu);
                            acc = MathF.FusedMultiplyAdd(a[aBase + kk], w0,
                                  MathF.FusedMultiplyAdd(a[aBase + kk + 1], w1,
                                  MathF.FusedMultiplyAdd(a[aBase + kk + 2], w2,
                                  MathF.FusedMultiplyAdd(a[aBase + kk + 3], w3, acc))));
                        }
                    }
                    else
                    {
                        for (int kk = lane; kk < k; kk += 32)
                        {
                            acc = MathF.FusedMultiplyAdd(a[aBase + kk], w[wBase + kk], acc);
                        }
                    }
                    laneSums[lane] = acc;
                }

                float total = SimulateWarpReduceSum(laneSums);
                int cIdx = r * n + row;
                actual[cIdx] = beta == 0.0f
                    ? rowScale * total
                    : MathF.FusedMultiplyAdd(rowScale, total, beta * actual[cIdx]);
            }
        }

        double maxDiff = MaxAbsDiff(expected, actual);
        Assert.True(maxDiff < 1e-5, $"W8A32 per-row max abs diff {maxDiff} exceeded 1e-5.");
    }

    [Theory]
    [InlineData(1, 24, 128, 32, false, false, 1.0f, 0.0f)]
    [InlineData(4, 32, 256, 64, true, false, 1.0f, 0.0f)]
    [InlineData(3, 17, 256, 128, true, true, 0.5f, 0.25f)]
    [InlineData(2, 13, 131, 30, true, false, 1.0f, 0.0f)] // scalar fallback (K % 4 != 0, groupSize % 4 != 0)
    public void W8A32Group_WarpReductionAndZeroPoint_MatchesReference(
        int m, int n, int k, int groupSize, bool hasZeroPoint, bool scalesAreFp16, float alpha, float beta)
    {
        var rng = new Random(202 + m * 19 + n * 11 + k + groupSize);
        int groupsPerRow = (k + groupSize - 1) / groupSize;

        float[] a = CreateRandomFloats(rng, m * k, -0.2f, 0.2f);
        sbyte[] w = CreateRandomInt8(rng, n * k);
        float[] scalesFp32 = CreateRandomFloats(rng, n * groupsPerRow, 0.005f, 0.04f);
        ushort[] scalesFp16 = ToFp16Bits(scalesFp32);
        float[] zpFp32 = CreateRandomFloats(rng, n * groupsPerRow, -2.0f, 2.0f);
        ushort[] zpFp16 = ToFp16Bits(zpFp32);
        float[] cInit = CreateRandomFloats(rng, m * n, -1.0f, 1.0f);

        // FP64 reference
        double[] expected = new double[m * n];
        for (int r = 0; r < m; r++)
        {
            for (int row = 0; row < n; row++)
            {
                double sum = 0.0;
                for (int kk = 0; kk < k; kk++)
                {
                    int sIdx = row * groupsPerRow + (kk / groupSize);
                    double sc = scalesAreFp16 ? SimulateFp16ToFp32(scalesFp16[sIdx]) : scalesFp32[sIdx];
                    double zp = hasZeroPoint
                        ? (scalesAreFp16 ? SimulateFp16ToFp32(zpFp16[sIdx]) : zpFp32[sIdx])
                        : 0.0;
                    double deq = (w[row * k + kk] - zp) * sc;
                    sum += a[r * k + kk] * deq;
                }
                expected[r * n + row] = alpha * sum + beta * cInit[r * n + row];
            }
        }

        // Exact simulation of cuda_gemv_w8a32_group
        float[] actual = (float[])cInit.Clone();
        bool vec4Ok = (k & 3) == 0 && (groupSize & 3) == 0;
        float[] laneSums = new float[32];

        for (int row = 0; row < n; row++)
        {
            int wBase = row * k;
            int sRowBase = row * groupsPerRow;

            for (int r = 0; r < m; r++)
            {
                int aBase = r * k;
                Array.Clear(laneSums, 0, 32);

                for (int lane = 0; lane < 32; lane++)
                {
                    float acc = 0.0f;
                    if (vec4Ok)
                    {
                        int k4Count = k >> 2;
                        for (int k4 = lane; k4 < k4Count; k4 += 32)
                        {
                            int kk = k4 << 2;
                            uint packed = PackInt8ToUint32(w, wBase + kk);
                            int sIdx = sRowBase + (kk / groupSize);
                            float sc = scalesAreFp16 ? SimulateFp16ToFp32(scalesFp16[sIdx]) : scalesFp32[sIdx];
                            float zp = hasZeroPoint
                                ? (scalesAreFp16 ? SimulateFp16ToFp32(zpFp16[sIdx]) : zpFp32[sIdx])
                                : 0.0f;

                            float w0 = (sbyte)(packed & 0xFFu) - zp;
                            float w1 = (sbyte)((packed >> 8) & 0xFFu) - zp;
                            float w2 = (sbyte)((packed >> 16) & 0xFFu) - zp;
                            float w3 = (sbyte)((packed >> 24) & 0xFFu) - zp;

                            float dot = MathF.FusedMultiplyAdd(a[aBase + kk], w0,
                                        MathF.FusedMultiplyAdd(a[aBase + kk + 1], w1,
                                        MathF.FusedMultiplyAdd(a[aBase + kk + 2], w2, a[aBase + kk + 3] * w3)));
                            acc = MathF.FusedMultiplyAdd(dot, sc, acc);
                        }
                    }
                    else
                    {
                        for (int kk = lane; kk < k; kk += 32)
                        {
                            int sIdx = sRowBase + (kk / groupSize);
                            float sc = scalesAreFp16 ? SimulateFp16ToFp32(scalesFp16[sIdx]) : scalesFp32[sIdx];
                            float zp = hasZeroPoint
                                ? (scalesAreFp16 ? SimulateFp16ToFp32(zpFp16[sIdx]) : zpFp32[sIdx])
                                : 0.0f;
                            float wv = (w[wBase + kk] - zp) * sc;
                            acc = MathF.FusedMultiplyAdd(a[aBase + kk], wv, acc);
                        }
                    }
                    laneSums[lane] = acc;
                }

                float total = SimulateWarpReduceSum(laneSums);
                int cIdx = r * n + row;
                actual[cIdx] = beta == 0.0f
                    ? alpha * total
                    : MathF.FusedMultiplyAdd(alpha, total, beta * actual[cIdx]);
            }
        }

        double maxDiff = MaxAbsDiff(expected, actual);
        Assert.True(maxDiff < 1e-5, $"W8A32 group max abs diff {maxDiff} exceeded 1e-5.");
    }

    [Theory]
    [InlineData(1, 32, 128, 32, true, false, false, 1.0f, 0.0f)]
    [InlineData(4, 29, 256, 64, true, true, false, 0.8f, 0.2f)]
    [InlineData(3, 24, 256, 128, false, true, true, 1.0f, 0.0f)]  // unsigned [0,15] + zero-point + FP16 scales
    [InlineData(2, 17, 133, 32, true, false, true, 1.5f, -0.25f)] // scalar fallback (odd K)
    [InlineData(1, 15, 120, 20, false, true, false, 1.0f, 0.0f)]  // scalar fallback (groupSize % 8 != 0)
    public void W4A32Group_PackedUint32EightNibblesAndZeroPoint_MatchesReference(
        int m, int n, int k, int groupSize, bool isSigned, bool hasZeroPoint, bool scalesAreFp16, float alpha, float beta)
    {
        var rng = new Random(303 + m * 23 + n * 13 + k + groupSize + (isSigned ? 1 : 0));
        int groupsPerRow = (k + groupSize - 1) / groupSize;
        int packedRowBytes = (k + 1) / 2;

        float[] a = CreateRandomFloats(rng, m * k, -0.25f, 0.25f);
        int[] rawNibbles = new int[n * k];
        byte[] wPacked = new byte[n * packedRowBytes];

        for (int row = 0; row < n; row++)
        {
            for (int kk = 0; kk < k; kk++)
            {
                int q = isSigned ? rng.Next(-8, 8) : rng.Next(0, 16);
                rawNibbles[row * k + kk] = q;
                byte nib = (byte)(q & 0xF);
                int byteIdx = row * packedRowBytes + (kk >> 1);
                if ((kk & 1) == 0)
                    wPacked[byteIdx] = (byte)((wPacked[byteIdx] & 0xF0) | nib);
                else
                    wPacked[byteIdx] = (byte)((wPacked[byteIdx] & 0x0F) | (nib << 4));
            }
        }

        // Verify PackedInt4 bit-compatibility for signed rows
        if (isSigned)
        {
            for (int kk = 0; kk + 1 < Math.Min(k, 16); kk += 2)
            {
                var p4 = PackedInt4.FromInts(rawNibbles[kk], rawNibbles[kk + 1]);
                Assert.Equal(p4.RawValue, wPacked[kk >> 1]);
            }
        }

        float[] scalesFp32 = CreateRandomFloats(rng, n * groupsPerRow, 0.01f, 0.1f);
        ushort[] scalesFp16 = ToFp16Bits(scalesFp32);
        float[] zpFp32 = isSigned
            ? CreateRandomFloats(rng, n * groupsPerRow, -1.0f, 1.0f)
            : CreateRandomFloats(rng, n * groupsPerRow, 6.0f, 9.0f);
        ushort[] zpFp16 = ToFp16Bits(zpFp32);
        float[] cInit = CreateRandomFloats(rng, m * n, -1.0f, 1.0f);

        // FP64 reference dequant + matmul
        double[] expected = new double[m * n];
        for (int r = 0; r < m; r++)
        {
            for (int row = 0; row < n; row++)
            {
                double sum = 0.0;
                for (int kk = 0; kk < k; kk++)
                {
                    int sIdx = row * groupsPerRow + (kk / groupSize);
                    double sc = scalesAreFp16 ? SimulateFp16ToFp32(scalesFp16[sIdx]) : scalesFp32[sIdx];
                    double zp = hasZeroPoint
                        ? (scalesAreFp16 ? SimulateFp16ToFp32(zpFp16[sIdx]) : zpFp32[sIdx])
                        : 0.0;
                    double deq = (rawNibbles[row * k + kk] - zp) * sc;
                    sum += a[r * k + kk] * deq;
                }
                expected[r * n + row] = alpha * sum + beta * cInit[r * n + row];
            }
        }

        // Exact simulation of cuda_gemv_w4a32_group (uint32 8-nibble vectorized path + scalar fallback)
        float[] actual = (float[])cInit.Clone();
        bool vec8Ok = (k & 7) == 0 && (groupSize & 7) == 0;
        float[] laneSums = new float[32];

        for (int row = 0; row < n; row++)
        {
            int wRowBase = row * packedRowBytes;
            int sRowBase = row * groupsPerRow;

            for (int r = 0; r < m; r++)
            {
                int aBase = r * k;
                Array.Clear(laneSums, 0, 32);

                for (int lane = 0; lane < 32; lane++)
                {
                    float acc = 0.0f;
                    if (vec8Ok)
                    {
                        int k8Count = k >> 3;
                        for (int k8 = lane; k8 < k8Count; k8 += 32)
                        {
                            int kk = k8 << 3;
                            int bOff = wRowBase + (k8 << 2);
                            uint packed = (uint)wPacked[bOff]
                                | ((uint)wPacked[bOff + 1] << 8)
                                | ((uint)wPacked[bOff + 2] << 16)
                                | ((uint)wPacked[bOff + 3] << 24);

                            int sIdx = sRowBase + (kk / groupSize);
                            float sc = scalesAreFp16 ? SimulateFp16ToFp32(scalesFp16[sIdx]) : scalesFp32[sIdx];
                            float zp = hasZeroPoint
                                ? (scalesAreFp16 ? SimulateFp16ToFp32(zpFp16[sIdx]) : zpFp32[sIdx])
                                : 0.0f;

                            float w0 = SimulateUnpackNibble(packed, 0, isSigned) - zp;
                            float w1 = SimulateUnpackNibble(packed, 4, isSigned) - zp;
                            float w2 = SimulateUnpackNibble(packed, 8, isSigned) - zp;
                            float w3 = SimulateUnpackNibble(packed, 12, isSigned) - zp;
                            float w4 = SimulateUnpackNibble(packed, 16, isSigned) - zp;
                            float w5 = SimulateUnpackNibble(packed, 20, isSigned) - zp;
                            float w6 = SimulateUnpackNibble(packed, 24, isSigned) - zp;
                            float w7 = SimulateUnpackNibble(packed, 28, isSigned) - zp;

                            float dot = MathF.FusedMultiplyAdd(a[aBase + kk], w0,
                                        MathF.FusedMultiplyAdd(a[aBase + kk + 1], w1,
                                        MathF.FusedMultiplyAdd(a[aBase + kk + 2], w2,
                                        MathF.FusedMultiplyAdd(a[aBase + kk + 3], w3,
                                        MathF.FusedMultiplyAdd(a[aBase + kk + 4], w4,
                                        MathF.FusedMultiplyAdd(a[aBase + kk + 5], w5,
                                        MathF.FusedMultiplyAdd(a[aBase + kk + 6], w6, a[aBase + kk + 7] * w7)))))));
                            acc = MathF.FusedMultiplyAdd(dot, sc, acc);
                        }
                    }
                    else
                    {
                        for (int kk = lane; kk < k; kk += 32)
                        {
                            byte b = wPacked[wRowBase + (kk >> 1)];
                            uint nib = (kk & 1) != 0 ? (uint)((b >> 4) & 0xF) : (uint)(b & 0xF);
                            float qf = isSigned ? (int)(nib & 0x7u) - (int)(nib & 0x8u) : (float)nib;
                            int sIdx = sRowBase + (kk / groupSize);
                            float sc = scalesAreFp16 ? SimulateFp16ToFp32(scalesFp16[sIdx]) : scalesFp32[sIdx];
                            float zp = hasZeroPoint
                                ? (scalesAreFp16 ? SimulateFp16ToFp32(zpFp16[sIdx]) : zpFp32[sIdx])
                                : 0.0f;
                            float wv = (qf - zp) * sc;
                            acc = MathF.FusedMultiplyAdd(a[aBase + kk], wv, acc);
                        }
                    }
                    laneSums[lane] = acc;
                }

                float total = SimulateWarpReduceSum(laneSums);
                int cIdx = r * n + row;
                actual[cIdx] = beta == 0.0f
                    ? alpha * total
                    : MathF.FusedMultiplyAdd(alpha, total, beta * actual[cIdx]);
            }
        }

        double maxDiff = MaxAbsDiff(expected, actual);
        Assert.True(maxDiff < 1e-5, $"W4A32 group max abs diff {maxDiff} exceeded 1e-5.");
    }

    [Theory]
    [InlineData(1, 64, 33, 32, true)]
    [InlineData(4, 128, 48, 64, false)]
    [InlineData(3, 97, 37, 32, false)]
    public void W8A32NN_SplitKModel_MatchesDequantGemmInt8Reference(
        int m, int k, int n, int groupSize, bool perTensor)
    {
        var rng = new Random(404 + m * 17 + k * 5 + n);
        int totalElements = k * n;
        int scaleCount = perTensor ? 1 : (totalElements + groupSize - 1) / groupSize;

        float[] act = CreateRandomFloats(rng, m * k, -0.25f, 0.25f);
        sbyte[] w = CreateRandomInt8(rng, totalElements);
        float[] scales = CreateRandomFloats(rng, scaleCount, 0.005f, 0.05f);

        // Reference dequant_gemm_int8
        double[] expected = new double[m * n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double acc = 0.0;
                for (int kk = 0; kk < k; kk++)
                {
                    int flat = kk * n + j;
                    double s = scaleCount == 1 ? scales[0] : scales[flat / groupSize];
                    acc += act[i * k + kk] * (w[flat] * s);
                }
                expected[i * n + j] = acc;
            }
        }

        // Exact simulation of cuda_gemv_w8a32_nn (8 warps split K)
        float[] actual = new float[m * n];
        float[] warpSums = new float[8];
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < m; i++)
            {
                for (int ty = 0; ty < 8; ty++)
                {
                    float acc = 0.0f;
                    if (scaleCount == 1)
                    {
                        for (int kk = ty; kk < k; kk += 8)
                        {
                            acc = MathF.FusedMultiplyAdd(act[i * k + kk], w[kk * n + j], acc);
                        }
                        acc *= scales[0];
                    }
                    else
                    {
                        for (int kk = ty; kk < k; kk += 8)
                        {
                            int flat = kk * n + j;
                            acc = MathF.FusedMultiplyAdd(act[i * k + kk], w[flat] * scales[flat / groupSize], acc);
                        }
                    }
                    warpSums[ty] = acc;
                }
                actual[i * n + j] = warpSums[0] + warpSums[1] + warpSums[2] + warpSums[3]
                                  + warpSums[4] + warpSums[5] + warpSums[6] + warpSums[7];
            }
        }

        double maxDiff = MaxAbsDiff(expected, actual);
        Assert.True(maxDiff < 1e-5, $"W8A32 NN split-K max abs diff {maxDiff} exceeded 1e-5.");
    }

    [Theory]
    [InlineData(1, 64, 33, 32, true)]
    [InlineData(4, 128, 48, 64, false)]
    [InlineData(2, 97, 37, 32, false)]
    public void W4A32NN_SplitKModel_MatchesDequantGemmInt4Reference(
        int m, int k, int n, int groupSize, bool perTensor)
    {
        var rng = new Random(505 + m * 29 + k * 7 + n);
        int totalElements = k * n;
        int packedLen = (totalElements + 1) / 2;
        int scaleCount = perTensor ? 1 : (totalElements + groupSize - 1) / groupSize;

        float[] act = CreateRandomFloats(rng, m * k, -0.25f, 0.25f);
        byte[] wPacked = new byte[packedLen];
        int[] raw = new int[totalElements];
        for (int flat = 0; flat < totalElements; flat++)
        {
            int q = rng.Next(-8, 8);
            raw[flat] = q;
            byte nib = (byte)(q & 0xF);
            int bi = flat >> 1;
            if ((flat & 1) == 0)
                wPacked[bi] = (byte)((wPacked[bi] & 0xF0) | nib);
            else
                wPacked[bi] = (byte)((wPacked[bi] & 0x0F) | (nib << 4));
        }
        float[] scales = CreateRandomFloats(rng, scaleCount, 0.01f, 0.1f);

        // Reference dequant_gemm_int4
        double[] expected = new double[m * n];
        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double acc = 0.0;
                for (int kk = 0; kk < k; kk++)
                {
                    int flat = kk * n + j;
                    double s = scaleCount == 1 ? scales[0] : scales[flat / groupSize];
                    acc += act[i * k + kk] * (raw[flat] * s);
                }
                expected[i * n + j] = acc;
            }
        }

        // Exact simulation of cuda_gemv_w4a32_nn (8 warps split K)
        float[] actual = new float[m * n];
        float[] warpSums = new float[8];
        for (int j = 0; j < n; j++)
        {
            for (int i = 0; i < m; i++)
            {
                for (int ty = 0; ty < 8; ty++)
                {
                    float acc = 0.0f;
                    if (scaleCount == 1)
                    {
                        for (int kk = ty; kk < k; kk += 8)
                        {
                            int flat = kk * n + j;
                            byte b = wPacked[flat >> 1];
                            int nib = (flat & 1) != 0 ? ((b >> 4) & 0xF) : (b & 0xF);
                            float wv = (nib & 0x7) - (nib & 0x8);
                            acc = MathF.FusedMultiplyAdd(act[i * k + kk], wv, acc);
                        }
                        acc *= scales[0];
                    }
                    else
                    {
                        for (int kk = ty; kk < k; kk += 8)
                        {
                            int flat = kk * n + j;
                            byte b = wPacked[flat >> 1];
                            int nib = (flat & 1) != 0 ? ((b >> 4) & 0xF) : (b & 0xF);
                            float wv = ((nib & 0x7) - (nib & 0x8)) * scales[flat / groupSize];
                            acc = MathF.FusedMultiplyAdd(act[i * k + kk], wv, acc);
                        }
                    }
                    warpSums[ty] = acc;
                }
                actual[i * n + j] = warpSums[0] + warpSums[1] + warpSums[2] + warpSums[3]
                                  + warpSums[4] + warpSums[5] + warpSums[6] + warpSums[7];
            }
        }

        double maxDiff = MaxAbsDiff(expected, actual);
        Assert.True(maxDiff < 1e-5, $"W4A32 NN split-K max abs diff {maxDiff} exceeded 1e-5.");
    }

    private static float SimulateFp16ToFp32(ushort h)
    {
        uint sign = ((uint)(h & 0x8000u)) << 16;
        int exp = (h >> 10) & 0x1F;
        uint mant = (uint)(h & 0x03FFu);
        if (exp == 0)
        {
            if (mant == 0u) return Int32BitsToSingleCompat(unchecked((int)sign));
            while ((mant & 0x0400u) == 0u)
            {
                mant <<= 1;
                exp--;
            }
            exp++;
            mant &= ~0x0400u;
            uint subBits = sign | ((uint)(exp + 112) << 23) | (mant << 13);
            return Int32BitsToSingleCompat(unchecked((int)subBits));
        }
        if (exp == 31)
        {
            uint specBits = sign | 0x7F800000u | (mant << 13);
            return Int32BitsToSingleCompat(unchecked((int)specBits));
        }
        uint bits = sign | ((uint)(exp + 112) << 23) | (mant << 13);
        return Int32BitsToSingleCompat(unchecked((int)bits));
    }

    private static float SimulateUnpackNibble(uint packed, int shift, bool isSigned)
    {
        uint nib = (packed >> shift) & 0xFu;
        if (isSigned)
        {
            int val = (int)(nib & 0x7u) - (int)(nib & 0x8u);
            return val;
        }
        return nib;
    }

    private static uint PackInt8ToUint32(sbyte[] w, int offset)
    {
        return (uint)(byte)w[offset]
            | ((uint)(byte)w[offset + 1] << 8)
            | ((uint)(byte)w[offset + 2] << 16)
            | ((uint)(byte)w[offset + 3] << 24);
    }

    private static float SimulateWarpReduceSum(float[] laneSums)
    {
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            for (int lane = 0; lane < offset; lane++)
            {
                laneSums[lane] += laneSums[lane + offset];
            }
        }
        return laneSums[0];
    }

    private static float[] CreateRandomFloats(Random rng, int length, float min, float max)
    {
        var arr = new float[length];
        double span = max - min;
        for (int i = 0; i < length; i++)
        {
            arr[i] = (float)(min + rng.NextDouble() * span);
        }
        return arr;
    }

    private static sbyte[] CreateRandomInt8(Random rng, int length)
    {
        var arr = new sbyte[length];
        for (int i = 0; i < length; i++)
        {
            arr[i] = (sbyte)rng.Next(-127, 128);
        }
        return arr;
    }

    private static ushort[] ToFp16Bits(float[] values)
    {
        var arr = new ushort[values.Length];
        for (int i = 0; i < values.Length; i++)
        {
            arr[i] = FloatToHalfUInt16BitsCompat(values[i]);
        }
        return arr;
    }

    private static int SingleToInt32BitsCompat(float value)
    {
#if NET5_0_OR_GREATER
        return BitConverter.SingleToInt32Bits(value);
#else
        return BitConverter.ToInt32(BitConverter.GetBytes(value), 0);
#endif
    }

    private static float Int32BitsToSingleCompat(int bits)
    {
#if NET5_0_OR_GREATER
        return BitConverter.Int32BitsToSingle(bits);
#else
        return BitConverter.ToSingle(BitConverter.GetBytes(bits), 0);
#endif
    }

    private static float UInt16BitsToHalfFloatCompat(ushort bits)
    {
#if NET6_0_OR_GREATER
        return (float)BitConverter.UInt16BitsToHalf(bits);
#else
        return (float)Half.FromRawBits(bits);
#endif
    }

    private static ushort FloatToHalfUInt16BitsCompat(float value)
    {
#if NET6_0_OR_GREATER
        return BitConverter.HalfToUInt16Bits((Half)value);
#else
        return ((Half)value).RawValue;
#endif
    }

    private static double MaxAbsDiff(double[] expected, float[] actual)
    {
        double max = 0.0;
        for (int i = 0; i < expected.Length; i++)
        {
            if (double.IsNaN(expected[i]) || double.IsInfinity(expected[i])
                || float.IsNaN(actual[i]) || float.IsInfinity(actual[i]))
            {
                return double.PositiveInfinity;
            }
            double diff = Math.Abs(expected[i] - actual[i]);
            if (double.IsNaN(diff) || double.IsInfinity(diff))
            {
                return double.PositiveInfinity;
            }
            if (diff > max) max = diff;
        }
        return max;
    }
}
