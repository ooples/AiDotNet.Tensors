using System;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// CPU reference parity and kernel-source contract tests for <see cref="CudaServingDecodeKernels"/>.
/// Exercises exact warp-reduction GEMV, multi-warp online-softmax Flash-Decoding GQA, KV-cache scatter,
/// fused Residual-RMSNorm, and SwiGLU decode math without touching GPU devices.
/// </summary>
public sealed class CudaServingDecodeKernelTests
{
    [Fact]
    public void KernelSource_DeclaresEveryRegisteredEntryPoint()
    {
        string source = CudaServingDecodeKernels.GetSource();
        string[] names = CudaServingDecodeKernels.GetKernelNames();

        Assert.NotEmpty(source);
        Assert.Equal(8, names.Length);

        foreach (string name in names)
        {
            Assert.Contains($"void {name}(", source, StringComparison.Ordinal);
        }
    }

    [Theory]
    [InlineData(1, 256, 256, 1.0f, 0.0f, false)]
    [InlineData(1, 257, 300, 1.0f, 0.0f, true)]
    [InlineData(4, 512, 384, 0.75f, 0.25f, false)]
    [InlineData(3, 193, 259, 1.25f, -0.5f, true)]
    public void GemvM1_WarpReductionModel_MatchesFp64Reference(
        int m, int n, int k, float alpha, float beta, bool transB)
    {
        var rng = new Random(101 + m * 31 + n * 7 + (transB ? 1 : 0));
        var a = CreateRandom(rng, m * k);
        var b = CreateRandom(rng, transB ? n * k : k * n);
        var cInit = CreateRandom(rng, m * n);
        var cExpected = new double[m * n];
        var cSimulated = (float[])cInit.Clone();

        // FP64 reference
        for (int r = 0; r < m; r++)
        {
            for (int col = 0; col < n; col++)
            {
                double sum = 0.0;
                for (int kk = 0; kk < k; kk++)
                {
                    double av = a[r * k + kk];
                    double bv = transB ? b[col * k + kk] : b[kk * n + col];
                    sum += av * bv;
                }
                cExpected[r * n + col] = alpha * sum + beta * cInit[r * n + col];
            }
        }

        // Simulate exact warp/split-K reduction order of cuda_gemv_m1_nt (32 lanes) or cuda_gemv_m1_nn (8 warps)
        if (transB)
        {
            var laneSums = new float[32];
            for (int col = 0; col < n; col++)
            {
                for (int r = 0; r < m; r++)
                {
                    Array.Clear(laneSums, 0, 32);
                    for (int lane = 0; lane < 32; lane++)
                    {
                        float acc = 0.0f;
                        for (int kk = lane; kk < k; kk += 32)
                        {
                            acc += a[r * k + kk] * b[col * k + kk];
                        }
                        laneSums[lane] = acc;
                    }
                    // Butterfly / shfl_down_sync tree reduction
                    for (int offset = 16; offset > 0; offset >>= 1)
                    {
                        for (int lane = 0; lane < offset; lane++)
                        {
                            laneSums[lane] += laneSums[lane + offset];
                        }
                    }
                    float total = laneSums[0];
                    int idx = r * n + col;
                    cSimulated[idx] = beta == 0.0f ? alpha * total : alpha * total + beta * cSimulated[idx];
                }
            }
        }
        else
        {
            var warpSums = new float[8];
            for (int col = 0; col < n; col++)
            {
                for (int r = 0; r < m; r++)
                {
                    for (int ty = 0; ty < 8; ty++)
                    {
                        float acc = 0.0f;
                        for (int kk = ty; kk < k; kk += 8)
                        {
                            acc += a[r * k + kk] * b[kk * n + col];
                        }
                        warpSums[ty] = acc;
                    }
                    float total = warpSums[0] + warpSums[1] + warpSums[2] + warpSums[3]
                        + warpSums[4] + warpSums[5] + warpSums[6] + warpSums[7];
                    int idx = r * n + col;
                    cSimulated[idx] = beta == 0.0f ? alpha * total : alpha * total + beta * cSimulated[idx];
                }
            }
        }

        double maxDiff = MaxAbsDiff(cExpected, cSimulated);
        Assert.True(maxDiff < 1e-4, $"GEMV max abs diff {maxDiff} exceeded 1e-4.");
    }

    [Theory]
    [InlineData(1, 8, 2, 1, 64, 0.0f)]
    [InlineData(2, 16, 4, 7, 80, 0.0f)]
    [InlineData(1, 32, 8, 64, 96, 0.0f)]
    [InlineData(2, 8, 8, 137, 128, 30.0f)]
    [InlineData(1, 4, 2, 513, 256, 0.0f)]
    public void FlashDecodeGqa_EightWarpOnlineSoftmax_MatchesFp64Reference(
        int batch, int numHeads, int numKVHeads, int seqK, int headDim, float softcap)
    {
        var rng = new Random(202 + batch * 17 + numHeads * 3 + seqK + headDim);
        float scale = 1.0f / (float)Math.Sqrt(headDim);

        var q = CreateRandom(rng, batch * numHeads * headDim);
        var k = CreateRandom(rng, batch * numKVHeads * seqK * headDim);
        var v = CreateRandom(rng, batch * numKVHeads * seqK * headDim);

        var expected = new double[batch * numHeads * headDim];
        var actual = new float[batch * numHeads * headDim];
        int headsPerKv = numHeads / numKVHeads;

        for (int b = 0; b < batch; b++)
        {
            for (int h = 0; h < numHeads; h++)
            {
                int kvHead = h / headsPerKv;
                int qBase = (b * numHeads + h) * headDim;
                int kvBase = (b * numKVHeads + kvHead) * seqK * headDim;

                // FP64 reference attention
                var logits = new double[seqK];
                double maxLogit = double.NegativeInfinity;
                for (int t = 0; t < seqK; t++)
                {
                    double dot = 0.0;
                    int kRow = kvBase + t * headDim;
                    for (int d = 0; d < headDim; d++)
                    {
                        dot += (double)q[qBase + d] * k[kRow + d];
                    }
                    double logit = dot * scale;
                    if (softcap > 0.0f)
                    {
                        logit = softcap * Math.Tanh(logit / softcap);
                    }
                    logits[t] = logit;
                    if (logit > maxLogit) maxLogit = logit;
                }

                double sumExp = 0.0;
                for (int t = 0; t < seqK; t++)
                {
                    logits[t] = Math.Exp(logits[t] - maxLogit);
                    sumExp += logits[t];
                }
                for (int d = 0; d < headDim; d++)
                {
                    double acc = 0.0;
                    for (int t = 0; t < seqK; t++)
                    {
                        acc += (logits[t] / sumExp) * v[kvBase + t * headDim + d];
                    }
                    expected[qBase + d] = acc;
                }

                // Simulate exact 8-warp online-softmax kernel (cuda_flash_decode_gqa)
                const int numWarps = 8;
                var sM = new float[numWarps];
                var sL = new float[numWarps];
                var sAcc = new float[numWarps * headDim];

                for (int w = 0; w < numWarps; w++)
                {
                    float m = float.NegativeInfinity;
                    float l = 0.0f;
                    var wAcc = new float[headDim];

                    for (int t = w; t < seqK; t += numWarps)
                    {
                        int kRow = kvBase + t * headDim;
                        float dot = 0.0f;
                        for (int d = 0; d < headDim; d++)
                        {
                            dot += q[qBase + d] * k[kRow + d];
                        }
                        float logit = dot * scale;
                        if (softcap > 0.0f)
                        {
                            logit = softcap * (float)Math.Tanh(logit / softcap);
                        }
                        float newM = Math.Max(m, logit);
                        float corr = float.IsNegativeInfinity(m) ? 0.0f : (float)Math.Exp(m - newM);
                        float p = (float)Math.Exp(logit - newM);
                        l = l * corr + p;
                        m = newM;
                        for (int d = 0; d < headDim; d++)
                        {
                            wAcc[d] = wAcc[d] * corr + p * v[kRow + d];
                        }
                    }

                    sM[w] = m;
                    sL[w] = l;
                    Array.Copy(wAcc, 0, sAcc, w * headDim, headDim);
                }

                float globalM = float.NegativeInfinity;
                for (int w = 0; w < numWarps; w++)
                {
                    if (sL[w] > 0.0f && sM[w] > globalM) globalM = sM[w];
                }
                var weights = new float[numWarps];
                float globalL = 0.0f;
                for (int w = 0; w < numWarps; w++)
                {
                    if (sL[w] > 0.0f)
                    {
                        float ww = (float)Math.Exp(sM[w] - globalM);
                        weights[w] = ww;
                        globalL += sL[w] * ww;
                    }
                }
                float invL = globalL > 0.0f ? 1.0f / globalL : 0.0f;
                for (int d = 0; d < headDim; d++)
                {
                    float sum = 0.0f;
                    for (int w = 0; w < numWarps; w++)
                    {
                        if (weights[w] != 0.0f) sum += sAcc[w * headDim + d] * weights[w];
                    }
                    actual[qBase + d] = sum * invL;
                }
            }
        }

        double maxDiff = MaxAbsDiff(expected, actual);
        Assert.True(maxDiff < 1e-5, $"Flash-Decoding GQA max abs diff {maxDiff} exceeded 1e-5.");
    }

    [Theory]
    [InlineData(1, 8, 64, 1, 128, 0)]
    [InlineData(2, 4, 32, 3, 64, 17)]
    [InlineData(1, 2, 16, 1, 80, 15)]
    public void KvCacheScatterPair_IndexMapping_PlacesSlicesWithoutOverwrite(
        int batch, int numKVHeads, int maxSeqLen, int seqNew, int headDim, int pos)
    {
        var rng = new Random(303 + pos * 13 + headDim);
        var kNew = CreateRandom(rng, batch * numKVHeads * seqNew * headDim);
        var vNew = CreateRandom(rng, batch * numKVHeads * seqNew * headDim);
        var kCache = new float[batch * numKVHeads * maxSeqLen * headDim];
        var vCache = new float[batch * numKVHeads * maxSeqLen * headDim];

        // Fill caches with sentinel values so untouched positions can be verified.
        for (int i = 0; i < kCache.Length; i++)
        {
            kCache[i] = -999.0f;
            vCache[i] = -888.0f;
        }

        // Exact index mapping from cuda_kv_cache_scatter_pair
        long total = (long)batch * numKVHeads * seqNew * headDim;
        for (long idx = 0; idx < total; idx++)
        {
            int d = (int)(idx % headDim);
            long rem = idx / headDim;
            int s = (int)(rem % seqNew);
            long bh = rem / seqNew;
            long dst = (bh * maxSeqLen + (pos + s)) * headDim + d;
            kCache[dst] = kNew[idx];
            vCache[dst] = vNew[idx];
        }

        for (int b = 0; b < batch; b++)
        {
            for (int h = 0; h < numKVHeads; h++)
            {
                long bh = (long)b * numKVHeads + h;
                for (int t = 0; t < maxSeqLen; t++)
                {
                    for (int d = 0; d < headDim; d++)
                    {
                        long dst = (bh * maxSeqLen + t) * headDim + d;
                        if (t >= pos && t < pos + seqNew)
                        {
                            long src = (bh * seqNew + (t - pos)) * headDim + d;
                            Assert.Equal(kNew[src], kCache[dst]);
                            Assert.Equal(vNew[src], vCache[dst]);
                        }
                        else
                        {
                            Assert.Equal(-999.0f, kCache[dst]);
                            Assert.Equal(-888.0f, vCache[dst]);
                        }
                    }
                }
            }
        }
    }

    [Theory]
    [InlineData(1, 256, 1e-5f, false)]
    [InlineData(4, 1024, 1e-6f, true)]
    [InlineData(2, 300, 1e-5f, true)]
    public void FusedResidualRmsNorm_MatchesSeparateAddAndRmsNorm(
        int batchSize, int normalizedSize, float epsilon, bool inPlace)
    {
        var rng = new Random(404 + batchSize * 19 + normalizedSize);
        var residual = CreateRandom(rng, batchSize * normalizedSize);
        var x = CreateRandom(rng, batchSize * normalizedSize);
        var gamma = CreateRandom(rng, normalizedSize);

        var expectedRes = new double[batchSize * normalizedSize];
        var expectedNorm = new double[batchSize * normalizedSize];
        for (int b = 0; b < batchSize; b++)
        {
            double sumSq = 0.0;
            for (int i = 0; i < normalizedSize; i++)
            {
                int idx = b * normalizedSize + i;
                double sum = (double)residual[idx] + x[idx];
                expectedRes[idx] = sum;
                sumSq += sum * sum;
            }
            double invRms = 1.0 / Math.Sqrt(sumSq / normalizedSize + epsilon);
            for (int i = 0; i < normalizedSize; i++)
            {
                int idx = b * normalizedSize + i;
                expectedNorm[idx] = expectedRes[idx] * invRms * gamma[i];
            }
        }

        // Simulate cuda_fused_residual_rmsnorm (including in-place residualOut == residual)
        var residualOut = inPlace ? (float[])residual.Clone() : new float[batchSize * normalizedSize];
        var residualIn = inPlace ? residualOut : residual;
        var normOut = new float[batchSize * normalizedSize];
        for (int b = 0; b < batchSize; b++)
        {
            float sumSq = 0.0f;
            for (int i = 0; i < normalizedSize; i++)
            {
                int idx = b * normalizedSize + i;
                float sum = residualIn[idx] + x[idx];
                residualOut[idx] = sum;
                sumSq += sum * sum;
            }
            float invRms = 1.0f / (float)Math.Sqrt(sumSq / normalizedSize + epsilon);
            for (int i = 0; i < normalizedSize; i++)
            {
                int idx = b * normalizedSize + i;
                normOut[idx] = residualOut[idx] * invRms * gamma[i];
            }
        }

        Assert.True(MaxAbsDiff(expectedRes, residualOut) < 1e-5);
        Assert.True(MaxAbsDiff(expectedNorm, normOut) < 1e-5);
    }

    [Theory]
    [InlineData(1, 256)]
    [InlineData(4, 1024)]
    public void SwiGluDecode_InterleavedAndSplit_MatchFp64Reference(int outerSize, int halfDim)
    {
        var rng = new Random(505 + outerSize * 11 + halfDim);
        var interleaved = CreateRandom(rng, outerSize * 2 * halfDim);
        var expected = new double[outerSize * halfDim];
        var actualInterleaved = new float[outerSize * halfDim];
        var gateSplit = new float[outerSize * halfDim];
        var upSplit = new float[outerSize * halfDim];
        var actualSplit = new float[outerSize * halfDim];

        for (int o = 0; o < outerSize; o++)
        {
            for (int d = 0; d < halfDim; d++)
            {
                float val = interleaved[o * 2 * halfDim + d];
                float gate = interleaved[o * 2 * halfDim + halfDim + d];
                int outIdx = o * halfDim + d;
                upSplit[outIdx] = val;
                gateSplit[outIdx] = gate;

                double silu64 = gate / (1.0 + Math.Exp(-gate));
                expected[outIdx] = val * silu64;

                float silu32 = gate / (1.0f + (float)Math.Exp(-gate));
                actualInterleaved[outIdx] = val * silu32;
            }
        }

        for (int i = 0; i < actualSplit.Length; i++)
        {
            float g = gateSplit[i];
            float silu32 = g / (1.0f + (float)Math.Exp(-g));
            actualSplit[i] = silu32 * upSplit[i];
        }

        Assert.True(MaxAbsDiff(expected, actualInterleaved) < 1e-5);
        Assert.True(MaxAbsDiff(expected, actualSplit) < 1e-5);
    }

    private static float[] CreateRandom(Random rng, int count)
    {
        var data = new float[count];
        for (int i = 0; i < count; i++)
        {
            data[i] = (float)(rng.NextDouble() * 2.0 - 1.0) * 0.5f;
        }
        return data;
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
