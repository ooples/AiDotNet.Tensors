using System;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.TestHelpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.Simd;

[Collection("CpuParallelSettings")]
public class CpuFlashDecodeAttentionTests
{
    private readonly ITestOutputHelper _output;

    public CpuFlashDecodeAttentionTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static float[] MakeRandomData(int count, int seed, float scale = 0.5f)
    {
        var rng = new Random(seed);
        var data = new float[count];
        for (int i = 0; i < count; i++)
            data[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
        return data;
    }

    private static float[] ReferenceGqaDecodeFp64(
        float[] q, float[] k, float[] v,
        int batch, int qHeads, int kvHeads, int seqK, int keyLimit,
        int headDim, int valueDim, double scale, double softcap)
    {
        int groupSize = qHeads / kvHeads;
        var output = new float[batch * qHeads * valueDim];
        var scores = new double[seqK];

        for (int b = 0; b < batch; b++)
        {
            for (int qh = 0; qh < qHeads; qh++)
            {
                int kvh = qh / groupSize;
                int qOff = (b * qHeads + qh) * headDim;
                int kOff = (b * kvHeads + kvh) * seqK * headDim;
                int vOff = (b * kvHeads + kvh) * seqK * valueDim;
                int oOff = (b * qHeads + qh) * valueDim;

                if (keyLimit <= 0)
                    continue;

                double maxScore = double.NegativeInfinity;
                for (int ki = 0; ki < keyLimit; ki++)
                {
                    double dot = 0.0;
                    for (int d = 0; d < headDim; d++)
                        dot += (double)q[qOff + d] * (double)k[kOff + ki * headDim + d];
                    double s = dot * scale;
                    if (softcap > 0.0)
                        s = softcap * Math.Tanh(s / softcap);
                    scores[ki] = s;
                    if (s > maxScore) maxScore = s;
                }

                double sumExp = 0.0;
                for (int ki = 0; ki < keyLimit; ki++)
                {
                    double e = Math.Exp(scores[ki] - maxScore);
                    scores[ki] = e;
                    sumExp += e;
                }

                double invSum = 1.0 / sumExp;
                for (int d = 0; d < valueDim; d++)
                {
                    double acc = 0.0;
                    for (int ki = 0; ki < keyLimit; ki++)
                        acc += (scores[ki] * invSum) * (double)v[vOff + ki * valueDim + d];
                    output[oOff + d] = (float)acc;
                }
            }
        }

        return output;
    }

    private static float MaxAbsDiff(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        Assert.Equal(a.Length, b.Length);
        float max = 0f;
        for (int i = 0; i < a.Length; i++)
        {
            float d = Math.Abs(a[i] - b[i]);
            if (float.IsNaN(d)) return float.NaN;
            if (d > max) max = d;
        }
        return max;
    }

    [Theory]
    [InlineData(1, 8, 8, 1, 64, false, 0.0)]
    [InlineData(1, 8, 4, 7, 64, true, 0.0)]
    [InlineData(1, 8, 2, 16, 72, false, 0.0)]
    [InlineData(1, 8, 1, 63, 96, true, 0.0)]
    [InlineData(2, 8, 4, 64, 128, true, 0.0)]
    [InlineData(1, 8, 2, 65, 64, true, 30.0)]
    [InlineData(1, 8, 1, 128, 128, false, 30.0)]
    [InlineData(1, 8, 4, 513, 64, true, 0.0)]
    [InlineData(1, 8, 1, 2048, 128, true, 0.0)]
    public void ScaledDotProductAttentionGqa_DecodeSq1_MatchesFp64Reference(
        int batch, int qHeads, int kvHeads, int seqK, int headDim, bool isCausal, double softcap)
    {
        int prevDop = CpuParallelSettings.MaxDegreeOfParallelism;
        CpuParallelSettings.MaxDegreeOfParallelism = Math.Min(prevDop, 4);
        try
        {
            var engine = new CpuEngine();
            double scale = 1.0 / Math.Sqrt(headDim);

            var qArr = MakeRandomData(batch * qHeads * 1 * headDim, seed: 101 + seqK);
            var kArr = MakeRandomData(batch * kvHeads * seqK * headDim, seed: 202 + seqK);
            var vArr = MakeRandomData(batch * kvHeads * seqK * headDim, seed: 303 + seqK);

            var q = new Tensor<float>(qArr, new[] { batch, qHeads, 1, headDim });
            var k = new Tensor<float>(kArr, new[] { batch, kvHeads, seqK, headDim });
            var v = new Tensor<float>(vArr, new[] { batch, kvHeads, seqK, headDim });

            var actual = engine.ScaledDotProductAttentionGqa(q, k, v, scale, isCausal, softcap);
            var expected = ReferenceGqaDecodeFp64(qArr, kArr, vArr, batch, qHeads, kvHeads, seqK, seqK, headDim, headDim, scale, softcap);

            Assert.Equal(new[] { batch, qHeads, 1, headDim }, actual.Shape.ToArray());
            float maxDiff = MaxAbsDiff(actual.GetDataArray(), expected);
            Assert.True(maxDiff < 1e-5f, $"MaxAbsDiff={maxDiff:E3} exceeded 1e-5 for GQA({qHeads}/{kvHeads}), seqK={seqK}, D={headDim}, softcap={softcap}");
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = prevDop;
        }
    }

    [Theory]
    [InlineData(false, 0.0, 64, 48)]
    [InlineData(true, 0.0, 64, 64)]
    [InlineData(false, 30.0, 72, 96)]
    public void FusedScaledDotProductAttention_DecodeSq1_MatchesFp64Reference(
        bool isCausal, double softcap, int headDim, int valueDim)
    {
        int prevDop = CpuParallelSettings.MaxDegreeOfParallelism;
        CpuParallelSettings.MaxDegreeOfParallelism = Math.Min(prevDop, 4);
        try
        {
            var engine = new CpuEngine();
            int batch = 2, heads = 4, seqK = 131;
            double scale = 1.0 / Math.Sqrt(headDim);

            var qArr = MakeRandomData(batch * heads * 1 * headDim, seed: 401);
            var kArr = MakeRandomData(batch * heads * seqK * headDim, seed: 402);
            var vArr = MakeRandomData(batch * heads * seqK * valueDim, seed: 403);

            var q = new Tensor<float>(qArr, new[] { batch, heads, 1, headDim });
            var k = new Tensor<float>(kArr, new[] { batch, heads, seqK, headDim });
            var v = new Tensor<float>(vArr, new[] { batch, heads, seqK, valueDim });

            var actual = engine.ScaledDotProductAttention(q, k, v, mask: null, scale: scale, isCausal: isCausal, softcap: softcap);
            int keyLimit = isCausal ? Math.Min(seqK, 1) : seqK;
            var expected = ReferenceGqaDecodeFp64(qArr, kArr, vArr, batch, heads, heads, seqK, keyLimit, headDim, valueDim, scale, softcap);

            Assert.Equal(new[] { batch, heads, 1, valueDim }, actual.Shape.ToArray());
            float maxDiff = MaxAbsDiff(actual.GetDataArray(), expected);
            Assert.True(maxDiff < 1e-5f, $"Fused SDPA Sq=1 MaxAbsDiff={maxDiff:E3}");
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = prevDop;
        }
    }

    [Fact]
    public void ScaledDotProductAttentionInto_DecodeSq1_MatchesReferenceAndZeroAlloc()
    {
        int prevDop = CpuParallelSettings.MaxDegreeOfParallelism;
        CpuParallelSettings.MaxDegreeOfParallelism = 1; // deterministic single-thread allocation check
        try
        {
            var engine = new CpuEngine();
            int batch = 1, heads = 8, seqK = 512, headDim = 128;
            double scale = 1.0 / Math.Sqrt(headDim);

            var qArr = MakeRandomData(batch * heads * 1 * headDim, seed: 501);
            var kArr = MakeRandomData(batch * heads * seqK * headDim, seed: 502);
            var vArr = MakeRandomData(batch * heads * seqK * headDim, seed: 503);

            var q = new Tensor<float>(qArr, new[] { batch, heads, 1, headDim });
            var k = new Tensor<float>(kArr, new[] { batch, heads, seqK, headDim });
            var v = new Tensor<float>(vArr, new[] { batch, heads, seqK, headDim });
            var dstDirect = new Tensor<float>(new[] { batch, heads, 1, headDim });
            var dstInto = new Tensor<float>(new[] { batch, heads, 1, headDim });

            // Warmup JIT and caches.
            var dstDirectArr = dstDirect.GetDataArray();
            var dstIntoArr = dstInto.GetDataArray();
            engine.ScaledDotProductAttentionInto(dstInto, q, k, v, scale);

            bool trackAlloc = ManagedAllocationCounter.SupportsCurrentThread;
            long beforeDirect = trackAlloc ? ManagedAllocationCounter.CurrentThread() : 0L;
            FusedAttention.FlashDecodeGqaFloat(
                qArr, 0, heads * headDim, headDim,
                kArr, 0, heads * seqK * headDim, seqK * headDim, headDim,
                vArr, 0, heads * seqK * headDim, seqK * headDim, headDim,
                dstDirectArr, 0, heads * headDim, headDim,
                lse: null, lseOffset: 0,
                batch, heads, heads, seqK, seqK, headDim, headDim, (float)scale, softcap: 0f);
            long directAllocBytes = trackAlloc ? ManagedAllocationCounter.CurrentThread() - beforeDirect : -1L;

            Array.Clear(dstIntoArr, 0, dstIntoArr.Length);
            long beforeBytes = trackAlloc ? ManagedAllocationCounter.CurrentThread() : 0L;
            engine.ScaledDotProductAttentionInto(dstInto, q, k, v, scale);
            long allocBytes = trackAlloc ? ManagedAllocationCounter.CurrentThread() - beforeBytes : -1L;

            var expected = ReferenceGqaDecodeFp64(qArr, kArr, vArr, batch, heads, heads, seqK, seqK, headDim, headDim, scale, 0.0);
            float directDiff = MaxAbsDiff(dstDirectArr, expected);
            float intoDiff = MaxAbsDiff(dstIntoArr, expected);
            Assert.True(directDiff < 1e-5f, $"FlashDecodeGqaFloat Sq=1 MaxAbsDiff={directDiff:E3}");
            Assert.True(intoDiff < 1e-5f, $"SDPAInto Sq=1 MaxAbsDiff={intoDiff:E3}");
            if (trackAlloc)
            {
                Assert.Equal(0L, directAllocBytes);
                Assert.True(allocBytes < 512, $"Expected < 512 B allocation on SDPAInto Sq=1 (zero score/K^T buffers), got {allocBytes} bytes");
            }
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = prevDop;
        }
    }

    [Fact]
    public void ScaledDotProductAttentionGqa_StridedPermutedInputs_MatchesContiguous()
    {
        int prevDop = CpuParallelSettings.MaxDegreeOfParallelism;
        CpuParallelSettings.MaxDegreeOfParallelism = Math.Min(prevDop, 4);
        try
        {
            var engine = new CpuEngine();
            int batch = 1, qHeads = 8, kvHeads = 2, seqK = 192, headDim = 64;
            double scale = 1.0 / Math.Sqrt(headDim);

            // Create [B, S, H, D] layout and permute to non-contiguous [B, H, S, D].
            var qBshd = new Tensor<float>(MakeRandomData(batch * 1 * qHeads * headDim, seed: 601), new[] { batch, 1, qHeads, headDim });
            var kBshd = new Tensor<float>(MakeRandomData(batch * seqK * kvHeads * headDim, seed: 602), new[] { batch, seqK, kvHeads, headDim });
            var vBshd = new Tensor<float>(MakeRandomData(batch * seqK * kvHeads * headDim, seed: 603), new[] { batch, seqK, kvHeads, headDim });

            var qStrided = qBshd.Transpose(new[] { 0, 2, 1, 3 });
            var kStrided = kBshd.Transpose(new[] { 0, 2, 1, 3 });
            var vStrided = vBshd.Transpose(new[] { 0, 2, 1, 3 });

            var qContig = qStrided.Contiguous();
            var kContig = kStrided.Contiguous();
            var vContig = vStrided.Contiguous();

            var outStrided = engine.ScaledDotProductAttentionGqa(qStrided, kStrided, vStrided, scale, isCausal: true);
            var outContig = engine.ScaledDotProductAttentionGqa(qContig, kContig, vContig, scale, isCausal: true);

            float maxDiff = MaxAbsDiff(outStrided.GetDataArray(), outContig.GetDataArray());
            Assert.True(maxDiff < 1e-6f, $"Strided vs contiguous GQA decode diff={maxDiff:E3}");
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = prevDop;
        }
    }

    [Theory]
    [InlineData(1, 8, 2, 1, 130, 64, true)]
    [InlineData(2, 8, 4, 4, 65, 96, true)]
    [InlineData(1, 8, 1, 1, 512, 128, false)]
    public void GroupedQueryAttention_FloatSimd_MatchesFp64Reference(
        int batch, int qHeads, int kvHeads, int seqQ, int seqK, int headDim, bool isCausal)
    {
        int prevDop = CpuParallelSettings.MaxDegreeOfParallelism;
        CpuParallelSettings.MaxDegreeOfParallelism = Math.Min(prevDop, 4);
        try
        {
            var engine = new CpuEngine();
            double scale = 1.0 / Math.Sqrt(headDim);
            int groupSize = qHeads / kvHeads;

            var qArr = MakeRandomData(batch * qHeads * seqQ * headDim, seed: 701);
            var kArr = MakeRandomData(batch * kvHeads * seqK * headDim, seed: 702);
            var vArr = MakeRandomData(batch * kvHeads * seqK * headDim, seed: 703);

            var q = new Tensor<float>(qArr, new[] { batch, qHeads, seqQ, headDim });
            var k = new Tensor<float>(kArr, new[] { batch, kvHeads, seqK, headDim });
            var v = new Tensor<float>(vArr, new[] { batch, kvHeads, seqK, headDim });

            var actual = engine.GroupedQueryAttention(q, k, v, groupSize, scale, isCausal, out var weights);

            // Reference for each query row
            var actualData = actual.GetDataArray();
            var weightsData = weights.GetDataArray();
            for (int b = 0; b < batch; b++)
            {
                for (int qh = 0; qh < qHeads; qh++)
                {
                    int kvh = qh / groupSize;
                    for (int qi = 0; qi < seqQ; qi++)
                    {
                        int qPos = qi + (seqK - seqQ);
                        int validKeys = isCausal ? Math.Max(0, Math.Min(seqK, qPos + 1)) : seqK;

                        double maxVal = double.NegativeInfinity;
                        var scores = new double[seqK];
                        for (int ki = 0; ki < validKeys; ki++)
                        {
                            double dot = 0.0;
                            int qRowOff = ((b * qHeads + qh) * seqQ + qi) * headDim;
                            int kRowOff = ((b * kvHeads + kvh) * seqK + ki) * headDim;
                            for (int d = 0; d < headDim; d++)
                                dot += (double)qArr[qRowOff + d] * (double)kArr[kRowOff + d];
                            scores[ki] = dot * scale;
                            if (scores[ki] > maxVal) maxVal = scores[ki];
                        }

                        double sumExp = 0.0;
                        for (int ki = 0; ki < validKeys; ki++)
                        {
                            scores[ki] = Math.Exp(scores[ki] - maxVal);
                            sumExp += scores[ki];
                        }

                        int wRowOff = ((b * qHeads + qh) * seqQ + qi) * seqK;
                        for (int ki = 0; ki < seqK; ki++)
                        {
                            double expectedW = ki < validKeys ? scores[ki] / sumExp : 0.0;
                            Assert.True(Math.Abs(weightsData[wRowOff + ki] - (float)expectedW) < 1e-5f);
                        }

                        int oRowOff = ((b * qHeads + qh) * seqQ + qi) * headDim;
                        for (int d = 0; d < headDim; d++)
                        {
                            double acc = 0.0;
                            for (int ki = 0; ki < validKeys; ki++)
                            {
                                int vRowOff = ((b * kvHeads + kvh) * seqK + ki) * headDim;
                                acc += (scores[ki] / sumExp) * (double)vArr[vRowOff + d];
                            }
                            Assert.True(Math.Abs(actualData[oRowOff + d] - (float)acc) < 1e-5f);
                        }
                    }
                }
            }
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = prevDop;
        }
    }

    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(15)]
    [InlineData(24)]
    [InlineData(32)]
    [InlineData(63)]
    [InlineData(512)]
    [InlineData(2048)]
    [InlineData(2049)]
    [InlineData(4096)]
    [InlineData(32768)]
    public void SoftmaxInto_VectorizedAllLengths_MatchesFp64Reference(int axisSize)
    {
        int prevDop = CpuParallelSettings.MaxDegreeOfParallelism;
        CpuParallelSettings.MaxDegreeOfParallelism = Math.Min(prevDop, 4);
        try
        {
            var engine = new CpuEngine();
            int rows = axisSize >= 4096 ? 2 : 4;
            var inputArr = MakeRandomData(rows * axisSize, seed: 800 + axisSize, scale: 3.0f);
            var input = new Tensor<float>(inputArr, new[] { rows, axisSize });
            var output = new Tensor<float>(new[] { rows, axisSize });

            engine.SoftmaxInto(output, input, axis: -1);
            var outArr = output.GetDataArray();

            for (int r = 0; r < rows; r++)
            {
                int off = r * axisSize;
                double maxV = double.NegativeInfinity;
                for (int i = 0; i < axisSize; i++)
                    if (inputArr[off + i] > maxV) maxV = inputArr[off + i];

                double sum = 0.0;
                var refRow = new double[axisSize];
                for (int i = 0; i < axisSize; i++)
                {
                    refRow[i] = Math.Exp(inputArr[off + i] - maxV);
                    sum += refRow[i];
                }

                double actualSum = 0.0;
                float maxDiff = 0f;
                for (int i = 0; i < axisSize; i++)
                {
                    actualSum += outArr[off + i];
                    float diff = Math.Abs(outArr[off + i] - (float)(refRow[i] / sum));
                    if (diff > maxDiff) maxDiff = diff;
                }

                Assert.True(Math.Abs(actualSum - 1.0) < 1e-4, $"Row sum={actualSum} for axisSize={axisSize}");
                Assert.True(maxDiff < 1e-4f, $"Softmax maxDiff={maxDiff:E3} for axisSize={axisSize}");
            }
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = prevDop;
        }
    }

    [Fact]
    public void Benchmark_FlashDecodeGqa_And_LargeRowSoftmax_BeforeVsAfter()
    {
        int prevDop = CpuParallelSettings.MaxDegreeOfParallelism;
        CpuParallelSettings.MaxDegreeOfParallelism = 4;
        try
        {
            var engine = new CpuEngine();
            int batch = 1, qHeads = 32, kvHeads = 4, seqK = 2048, headDim = 128;
            double scale = 1.0 / Math.Sqrt(headDim);

            var qArr = MakeRandomData(batch * qHeads * 1 * headDim, seed: 901);
            var kArr = MakeRandomData(batch * kvHeads * seqK * headDim, seed: 902);
            var vArr = MakeRandomData(batch * kvHeads * seqK * headDim, seed: 903);

            var q = new Tensor<float>(qArr, new[] { batch, qHeads, 1, headDim });
            var k = new Tensor<float>(kArr, new[] { batch, kvHeads, seqK, headDim });
            var v = new Tensor<float>(vArr, new[] { batch, kvHeads, seqK, headDim });

            // Pre-expanded KV for legacy SDPA comparison (simulates prior BroadcastKvHeads + weights-returning SDPA).
            static Tensor<float> LegacyBroadcastAndSdpa(CpuEngine eng, Tensor<float> qt, Tensor<float> kt, Tensor<float> vt, double sc)
            {
                int b = kt.Shape[0], kvh = kt.Shape[1], sk = kt.Shape[2], hd = kt.Shape[3];
                int qh = qt.Shape[1], group = qh / kvh, perHead = sk * hd;
                var kSrc = kt.GetDataArray();
                var vSrc = vt.GetDataArray();
                var kExp = new float[b * qh * perHead];
                var vExp = new float[b * qh * perHead];
                for (int bi = 0; bi < b; bi++)
                {
                    for (int h = 0; h < qh; h++)
                    {
                        int srcOff = (bi * kvh + h / group) * perHead;
                        int dstOff = (bi * qh + h) * perHead;
                        Array.Copy(kSrc, srcOff, kExp, dstOff, perHead);
                        Array.Copy(vSrc, srcOff, vExp, dstOff, perHead);
                    }
                }
                var kT = new Tensor<float>(kExp, new[] { b, qh, sk, hd });
                var vT = new Tensor<float>(vExp, new[] { b, qh, sk, hd });
                return eng.ScaledDotProductAttention(qt, kT, vT, mask: null, scale: sc, out _);
            }

            // Warmup
            var refOut = LegacyBroadcastAndSdpa(engine, q, k, v, scale);
            var fastOut = engine.ScaledDotProductAttentionGqa(q, k, v, scale, isCausal: true);
            Assert.True(MaxAbsDiff(refOut.GetDataArray(), fastOut.GetDataArray()) < 1e-5f);

            const int iters = 15;
            var legacyMs = new double[iters];
            var flashMs = new double[iters];

            bool trackAlloc = ManagedAllocationCounter.SupportsCurrentThread;
            long legacyAllocStart = trackAlloc ? ManagedAllocationCounter.CurrentThread() : 0L;
            for (int i = 0; i < iters; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                _ = LegacyBroadcastAndSdpa(engine, q, k, v, scale);
                legacyMs[i] = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
            }
            long legacyBytesPerCall = trackAlloc ? (ManagedAllocationCounter.CurrentThread() - legacyAllocStart) / iters : -1L;

            long flashAllocStart = trackAlloc ? ManagedAllocationCounter.CurrentThread() : 0L;
            for (int i = 0; i < iters; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                _ = engine.ScaledDotProductAttentionGqa(q, k, v, scale, isCausal: true);
                flashMs[i] = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
            }
            long flashBytesPerCall = trackAlloc ? (ManagedAllocationCounter.CurrentThread() - flashAllocStart) / iters : -1L;

            Array.Sort(legacyMs);
            Array.Sort(flashMs);
            double legacyMed = legacyMs[iters / 2];
            double flashMed = flashMs[iters / 2];

            // Large-row Softmax benchmark (vocab-sized row 32768 x 4 rows)
            int smRows = 4, smAxis = 32768;
            var smInArr = MakeRandomData(smRows * smAxis, seed: 950, scale: 3.0f);
            var smIn = new Tensor<float>(smInArr, new[] { smRows, smAxis });
            var smOut = new Tensor<float>(new[] { smRows, smAxis });
            var smRefOut = new float[smRows * smAxis];

            static void ScalarSoftmaxRef(float[] src, float[] dst, int rows, int axis)
            {
                for (int r = 0; r < rows; r++)
                {
                    int off = r * axis;
                    float maxV = float.NegativeInfinity;
                    for (int j = 0; j < axis; j++)
                        if (src[off + j] > maxV) maxV = src[off + j];
                    float sum = 0f;
                    for (int j = 0; j < axis; j++)
                    {
                        float e = MathF.Exp(src[off + j] - maxV);
                        dst[off + j] = e;
                        sum += e;
                    }
                    float inv = 1f / sum;
                    for (int j = 0; j < axis; j++)
                        dst[off + j] *= inv;
                }
            }

            // Warmup
            ScalarSoftmaxRef(smInArr, smRefOut, smRows, smAxis);
            engine.SoftmaxInto(smOut, smIn, -1);

            var smScalarMs = new double[iters];
            var smSimdMs = new double[iters];
            for (int i = 0; i < iters; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                ScalarSoftmaxRef(smInArr, smRefOut, smRows, smAxis);
                smScalarMs[i] = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
            }
            for (int i = 0; i < iters; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                engine.SoftmaxInto(smOut, smIn, -1);
                smSimdMs[i] = (Stopwatch.GetTimestamp() - t0) * 1000.0 / Stopwatch.Frequency;
            }
            Array.Sort(smScalarMs);
            Array.Sort(smSimdMs);

            _output.WriteLine($"GQA Decode (B=1, qH=32, kvH=4, S_kv=2048, D=128, DOP=4):");
            if (trackAlloc)
            {
                _output.WriteLine($"  Before (Broadcast+SDPA): median={legacyMed:F3} ms, alloc={legacyBytesPerCall:N0} B/call");
                _output.WriteLine($"  After  (FlashDecodeGqa): median={flashMed:F3} ms, alloc={flashBytesPerCall:N0} B/call");
                _output.WriteLine($"  Speedup: {legacyMed / flashMed:F2}x, Alloc reduction: {(double)legacyBytesPerCall / Math.Max(1, flashBytesPerCall):F1}x");
            }
            else
            {
                _output.WriteLine($"  Before (Broadcast+SDPA): median={legacyMed:F3} ms, alloc=N/A");
                _output.WriteLine($"  After  (FlashDecodeGqa): median={flashMed:F3} ms, alloc=N/A");
                _output.WriteLine($"  Speedup: {legacyMed / flashMed:F2}x");
            }
            _output.WriteLine($"Large-Row Softmax (rows={smRows}, axis={smAxis}, DOP=4):");
            _output.WriteLine($"  Before (Scalar >2048):   median={smScalarMs[iters / 2]:F3} ms");
            _output.WriteLine($"  After  (SIMD AVX2/512):  median={smSimdMs[iters / 2]:F3} ms");
            _output.WriteLine($"  Speedup: {smScalarMs[iters / 2] / smSimdMs[iters / 2]:F2}x");
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = prevDop;
        }
    }

}
