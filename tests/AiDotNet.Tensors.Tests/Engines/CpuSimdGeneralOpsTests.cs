using System;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.TestHelpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines;

[Collection("CpuParallelSettings")]
public sealed class CpuSimdGeneralOpsTests
{
    private readonly ITestOutputHelper _output;

    public CpuSimdGeneralOpsTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static float[] CreateRandomFloats(int length, int seed, float min = -5f, float max = 5f)
    {
        var rng = new Random(seed);
        var data = new float[length];
        double range = max - min;
        for (int i = 0; i < length; i++)
            data[i] = (float)(min + rng.NextDouble() * range);
        return data;
    }

    private static double[] CreateRandomDoubles(int length, int seed, double min = -5.0, double max = 5.0)
    {
        var rng = new Random(seed);
        var data = new double[length];
        double range = max - min;
        for (int i = 0; i < length; i++)
            data[i] = min + rng.NextDouble() * range;
        return data;
    }

    [Theory]
    [InlineData(1, 7)]
    [InlineData(4, 31)]
    [InlineData(8, 32)]
    [InlineData(16, 137)]
    [InlineData(64, 1024)]
    public void TensorCrossEntropyLoss_Float_SparseAndDense_MatchesFp64Reference(int batchSize, int numClasses)
    {
        var engine = new CpuEngine();
        var logitsArr = CreateRandomFloats(batchSize * numClasses, seed: 101 + batchSize + numClasses, min: -10f, max: 10f);
        var logits = new Tensor<float>(logitsArr, new[] { batchSize, numClasses });

        // Sparse targets
        var rng = new Random(202 + batchSize);
        var sparseArr = new float[batchSize];
        for (int b = 0; b < batchSize; b++)
            sparseArr[b] = rng.Next(0, numClasses);
        var sparseTargets = new Tensor<float>(sparseArr, new[] { batchSize });

        double expectedSparse = 0.0;
        for (int b = 0; b < batchSize; b++)
        {
            int off = b * numClasses;
            double maxVal = double.NegativeInfinity;
            for (int c = 0; c < numClasses; c++)
                if (logitsArr[off + c] > maxVal) maxVal = logitsArr[off + c];
            double sumExp = 0.0;
            for (int c = 0; c < numClasses; c++)
                sumExp += Math.Exp(logitsArr[off + c] - maxVal);
            double lse = maxVal + Math.Log(sumExp);
            int tc = (int)sparseArr[b];
            expectedSparse += -(logitsArr[off + tc] - lse);
        }
        expectedSparse /= batchSize;

        var actualSparseTensor = engine.TensorCrossEntropyLoss(logits, sparseTargets);
        float actualSparseScalar = engine.CrossEntropyLoss(logits, sparseTargets);
        Assert.True(Math.Abs(actualSparseTensor[0] - expectedSparse) < 1e-5,
            $"TensorCrossEntropyLoss sparse mismatch: got {actualSparseTensor[0]}, expected {expectedSparse}");
        Assert.True(Math.Abs(actualSparseScalar - expectedSparse) < 1e-5,
            $"CrossEntropyLoss sparse mismatch: got {actualSparseScalar}, expected {expectedSparse}");

        // Dense probability targets
        var denseArr = new float[batchSize * numClasses];
        for (int b = 0; b < batchSize; b++)
        {
            double rowSum = 0.0;
            for (int c = 0; c < numClasses; c++)
            {
                double v = rng.NextDouble();
                denseArr[b * numClasses + c] = (float)v;
                rowSum += v;
            }
            for (int c = 0; c < numClasses; c++)
                denseArr[b * numClasses + c] = (float)(denseArr[b * numClasses + c] / rowSum);
        }
        var denseTargets = new Tensor<float>(denseArr, new[] { batchSize, numClasses });

        double expectedDense = 0.0;
        for (int b = 0; b < batchSize; b++)
        {
            int off = b * numClasses;
            double maxVal = double.NegativeInfinity;
            for (int c = 0; c < numClasses; c++)
                if (logitsArr[off + c] > maxVal) maxVal = logitsArr[off + c];
            double sumExp = 0.0;
            for (int c = 0; c < numClasses; c++)
                sumExp += Math.Exp(logitsArr[off + c] - maxVal);
            double lse = maxVal + Math.Log(sumExp);
            for (int c = 0; c < numClasses; c++)
            {
                double t = denseArr[off + c];
                if (t > 0.0) expectedDense -= t * (logitsArr[off + c] - lse);
            }
        }
        expectedDense /= batchSize;

        var actualDenseTensor = engine.TensorCrossEntropyLoss(logits, denseTargets);
        float actualDenseScalar = engine.CrossEntropyLoss(logits, denseTargets);
        Assert.True(Math.Abs(actualDenseTensor[0] - expectedDense) < 1e-5,
            $"TensorCrossEntropyLoss dense mismatch: got {actualDenseTensor[0]}, expected {expectedDense}");
        Assert.True(Math.Abs(actualDenseScalar - expectedDense) < 1e-5,
            $"CrossEntropyLoss dense mismatch: got {actualDenseScalar}, expected {expectedDense}");

        // Backward parity (sparse & dense)
        var gradSparse = engine.CrossEntropyBackward(logits, sparseTargets);
        var gradDense = engine.CrossEntropyBackward(logits, denseTargets);
        double invB = 1.0 / batchSize;
        for (int b = 0; b < batchSize; b++)
        {
            int off = b * numClasses;
            double maxVal = double.NegativeInfinity;
            for (int c = 0; c < numClasses; c++)
                if (logitsArr[off + c] > maxVal) maxVal = logitsArr[off + c];
            double sumExp = 0.0;
            for (int c = 0; c < numClasses; c++)
                sumExp += Math.Exp(logitsArr[off + c] - maxVal);
            int tc = (int)sparseArr[b];
            for (int c = 0; c < numClasses; c++)
            {
                double prob = Math.Exp(logitsArr[off + c] - maxVal) / sumExp;
                double expGs = (prob - (c == tc ? 1.0 : 0.0)) * invB;
                double expGd = (prob - denseArr[off + c]) * invB;
                Assert.True(Math.Abs(gradSparse[b, c] - expGs) < 1e-5,
                    $"CrossEntropyBackward sparse mismatch at ({b},{c}): got {gradSparse[b, c]}, expected {expGs}");
                Assert.True(Math.Abs(gradDense[b, c] - expGd) < 1e-5,
                    $"CrossEntropyBackward dense mismatch at ({b},{c}): got {gradDense[b, c]}, expected {expGd}");
            }
        }
    }

    [Fact]
    public void TensorCrossEntropyLoss_Double_SparseAndDense_MatchesFp64Reference()
    {
        var engine = new CpuEngine();
        int batchSize = 16;
        int numClasses = 137;
        var logitsArr = CreateRandomDoubles(batchSize * numClasses, seed: 303, min: -10.0, max: 10.0);
        var logits = new Tensor<double>(logitsArr, new[] { batchSize, numClasses });

        var rng = new Random(404);
        var sparseArr = new double[batchSize];
        for (int b = 0; b < batchSize; b++) sparseArr[b] = rng.Next(0, numClasses);
        var sparseTargets = new Tensor<double>(sparseArr, new[] { batchSize });

        double expected = 0.0;
        for (int b = 0; b < batchSize; b++)
        {
            int off = b * numClasses;
            double maxVal = double.NegativeInfinity;
            for (int c = 0; c < numClasses; c++)
                if (logitsArr[off + c] > maxVal) maxVal = logitsArr[off + c];
            double sumExp = 0.0;
            for (int c = 0; c < numClasses; c++)
                sumExp += Math.Exp(logitsArr[off + c] - maxVal);
            double lse = maxVal + Math.Log(sumExp);
            expected += -(logitsArr[off + (int)sparseArr[b]] - lse);
        }
        expected /= batchSize;

        var actual = engine.TensorCrossEntropyLoss(logits, sparseTargets);
        Assert.True(Math.Abs(actual[0] - expected) < 1e-10,
            $"Double TensorCrossEntropyLoss mismatch: got {actual[0]}, expected {expected}");

        var grad = engine.CrossEntropyBackward(logits, sparseTargets);
        double invB = 1.0 / batchSize;
        for (int b = 0; b < batchSize; b++)
        {
            int off = b * numClasses;
            double maxVal = double.NegativeInfinity;
            for (int c = 0; c < numClasses; c++)
                if (logitsArr[off + c] > maxVal) maxVal = logitsArr[off + c];
            double sumExp = 0.0;
            for (int c = 0; c < numClasses; c++)
                sumExp += Math.Exp(logitsArr[off + c] - maxVal);
            int tc = (int)sparseArr[b];
            for (int c = 0; c < numClasses; c++)
            {
                double prob = Math.Exp(logitsArr[off + c] - maxVal) / sumExp;
                double expG = (prob - (c == tc ? 1.0 : 0.0)) * invB;
                Assert.True(Math.Abs(grad[b, c] - expG) < 1e-10,
                    $"Double CrossEntropyBackward mismatch at ({b},{c}): got {grad[b, c]}, expected {expG}");
            }
        }
    }

    [Theory]
    [InlineData(7)]
    [InlineData(31)]
    [InlineData(137)]
    [InlineData(4096)]
    [InlineData(131072)]
    public void Swish_FloatAndDouble_MatchesFp64Reference_IncludingInPlaceAlias(int length)
    {
        var engine = new CpuEngine();

        // Float
        var fData = CreateRandomFloats(length, seed: 505 + length, min: -25f, max: 25f);
        var fTensor = new Tensor<float>(fData, new[] { length });
        var fOut = engine.TensorSiLU(fTensor);
        for (int i = 0; i < length; i++)
        {
            double x = fData[i];
            double expected = x / (1.0 + Math.Exp(-x));
            double err = Math.Abs(fOut[i] - expected);
            double tol = Math.Max(1e-5, Math.Abs(expected) * 1e-5);
            Assert.True(err <= tol, $"Float Swish mismatch at {i}: x={x}, got={fOut[i]}, expected={expected}");
        }

        // Alias-safe SwishInto(t, t)
        var fAlias = new Tensor<float>((float[])fData.Clone(), new[] { length });
        engine.SwishInto(fAlias, fAlias);
        for (int i = 0; i < length; i++)
            Assert.Equal(fOut[i], fAlias[i]);

        // Double
        var dData = CreateRandomDoubles(length, seed: 606 + length, min: -25.0, max: 25.0);
        var dTensor = new Tensor<double>(dData, new[] { length });
        var dOut = engine.TensorSiLU(dTensor);
        for (int i = 0; i < length; i++)
        {
            double x = dData[i];
            double expected = x / (1.0 + Math.Exp(-x));
            double err = Math.Abs(dOut[i] - expected);
            double tol = Math.Max(1e-10, Math.Abs(expected) * 1e-10);
            Assert.True(err <= tol, $"Double Swish mismatch at {i}: x={x}, got={dOut[i]}, expected={expected}");
        }
    }

    [Theory]
    [InlineData(new[] { 16, 137 }, false)]
    [InlineData(new[] { 16, 137 }, true)]
    [InlineData(new[] { 4, 16, 257 }, false)]
    [InlineData(new[] { 4, 16, 257 }, true)]
    [InlineData(new[] { 2, 3, 5, 73 }, false)]
    public void LastAxisReductions_SumMeanMax_FloatAndDouble_MatchFp64Reference(int[] shape, bool keepDims)
    {
        var engine = new CpuEngine();
        int total = 1;
        for (int i = 0; i < shape.Length; i++) total *= shape[i];
        int lastDim = shape[shape.Length - 1];
        int outer = total / lastDim;
        int lastAxis = shape.Length - 1;

        // Float
        var fData = CreateRandomFloats(total, seed: 707 + total, min: -10f, max: 10f);
        var fTensor = new Tensor<float>(fData, shape);

        var fSum = engine.ReduceSum(fTensor, new[] { lastAxis }, keepDims);
        var fMean = engine.ReduceMean(fTensor, new[] { lastAxis }, keepDims);
        var fMax = engine.ReduceMax(fTensor, new[] { lastAxis }, keepDims);
        var fMaxIdxOut = engine.ReduceMax(fTensor, new[] { lastAxis }, keepDims, out int[] fMaxIndices);

        Assert.Equal(outer, fSum.Length);
        Assert.Equal(outer, fMean.Length);
        Assert.Equal(outer, fMax.Length);
        Assert.Equal(outer, fMaxIdxOut.Length);
        Assert.Equal(outer, fMaxIndices.Length);

        var fSumArr = fSum.GetDataArray();
        var fMeanArr = fMean.GetDataArray();
        var fMaxArr = fMax.GetDataArray();
        var fMaxIdxArr = fMaxIdxOut.GetDataArray();

        for (int o = 0; o < outer; o++)
        {
            double sumRef = 0.0;
            float maxRef = float.NegativeInfinity;
            int maxIdxRef = -1;
            int baseOff = o * lastDim;
            for (int c = 0; c < lastDim; c++)
            {
                float v = fData[baseOff + c];
                sumRef += v;
                if (v > maxRef) { maxRef = v; maxIdxRef = baseOff + c; }
            }
            double meanRef = sumRef / lastDim;

            Assert.True(Math.Abs(fSumArr[o] - sumRef) <= Math.Max(1e-4, Math.Abs(sumRef) * 1e-5),
                $"Float ReduceSum mismatch at row {o}: got {fSumArr[o]}, expected {sumRef}");
            Assert.True(Math.Abs(fMeanArr[o] - meanRef) <= 1e-5,
                $"Float ReduceMean mismatch at row {o}: got {fMeanArr[o]}, expected {meanRef}");
            Assert.Equal(maxRef, fMaxArr[o]);
            Assert.Equal(maxRef, fMaxIdxArr[o]);
            Assert.Equal(maxIdxRef, fMaxIndices[o]);
        }

        // Double
        var dData = CreateRandomDoubles(total, seed: 808 + total, min: -10.0, max: 10.0);
        var dTensor = new Tensor<double>(dData, shape);

        var dSum = engine.ReduceSum(dTensor, new[] { lastAxis }, keepDims);
        var dMean = engine.ReduceMean(dTensor, new[] { lastAxis }, keepDims);
        var dMax = engine.ReduceMax(dTensor, new[] { lastAxis }, keepDims, out int[] dMaxIndices);

        var dSumArr = dSum.GetDataArray();
        var dMeanArr = dMean.GetDataArray();
        var dMaxArr = dMax.GetDataArray();

        for (int o = 0; o < outer; o++)
        {
            double sumRef = 0.0;
            double maxRef = double.NegativeInfinity;
            int maxIdxRef = -1;
            int baseOff = o * lastDim;
            for (int c = 0; c < lastDim; c++)
            {
                double v = dData[baseOff + c];
                sumRef += v;
                if (v > maxRef) { maxRef = v; maxIdxRef = baseOff + c; }
            }
            double meanRef = sumRef / lastDim;

            Assert.True(Math.Abs(dSumArr[o] - sumRef) <= 1e-10,
                $"Double ReduceSum mismatch at row {o}: got {dSumArr[o]}, expected {sumRef}");
            Assert.True(Math.Abs(dMeanArr[o] - meanRef) <= 1e-10,
                $"Double ReduceMean mismatch at row {o}: got {dMeanArr[o]}, expected {meanRef}");
            Assert.Equal(maxRef, dMaxArr[o]);
            Assert.Equal(maxIdxRef, dMaxIndices[o]);
        }
    }

    [Fact]
    public void ReduceMax_LastAxis_PreservesNaNAndNegativeInfinitySemantics()
    {
        var engine = new CpuEngine();
        var fData = new float[4 * 73];
        for (int i = 0; i < fData.Length; i++) fData[i] = -100f + (i % 17);
        // Row 0: all -Infinity
        for (int c = 0; c < 73; c++) fData[c] = float.NegativeInfinity;
        // Row 1: NaN at index 19 and 55 (first NaN at 73 + 19 must win)
        fData[73 + 19] = float.NaN;
        fData[73 + 55] = float.NaN;
        // Row 2: tie at indices 5 and 40 (first index 2*73 + 5 must win)
        fData[2 * 73 + 5] = 999f;
        fData[2 * 73 + 40] = 999f;
        // Row 3: NaN in scalar tail (index 71)
        fData[3 * 73 + 71] = float.NaN;

        var tensor = new Tensor<float>(fData, new[] { 4, 73 });
        var maxWithIdx = engine.ReduceMax(tensor, new[] { 1 }, false, out int[] idx);
        var maxNoIdx = engine.ReduceMax(tensor, new[] { 1 }, false);

        Assert.Equal(float.NegativeInfinity, maxWithIdx[0]);
        Assert.Equal(-1, idx[0]);
        Assert.True(float.IsNaN(maxWithIdx[1]));
        Assert.Equal(73 + 19, idx[1]);
        Assert.Equal(999f, maxWithIdx[2]);
        Assert.Equal(2 * 73 + 5, idx[2]);
        Assert.True(float.IsNaN(maxWithIdx[3]));
        Assert.Equal(3 * 73 + 71, idx[3]);

        Assert.Equal(float.NegativeInfinity, maxNoIdx[0]);
        Assert.True(float.IsNaN(maxNoIdx[1]));
        Assert.Equal(999f, maxNoIdx[2]);
        Assert.True(float.IsNaN(maxNoIdx[3]));
    }

    [Fact]
    public void Benchmark_GeneralOps_LatencyAndAllocations()
    {
        int prevDop = CpuParallelSettings.MaxDegreeOfParallelism;
        CpuParallelSettings.MaxDegreeOfParallelism = 4;
        try
        {
            var engine = new CpuEngine();

            // 1. TensorCrossEntropyLoss & CrossEntropyBackward [64, 32000] float
            var ceLogits = new Tensor<float>(CreateRandomFloats(64 * 32000, 11), new[] { 64, 32000 });
            var ceSparseArr = new float[64];
            var rng = new Random(12);
            for (int b = 0; b < 64; b++) ceSparseArr[b] = rng.Next(0, 32000);
            var ceSparse = new Tensor<float>(ceSparseArr, new[] { 64 });

            Tensor<float>? ceLossT = null;
            float ceLossS = 0f;
            Tensor<float>? ceGrad = null;
            Measure("TensorCrossEntropyLoss_Float_64x32000_Sparse", () => ceLossT = engine.TensorCrossEntropyLoss(ceLogits, ceSparse));
            Measure("CrossEntropyLoss_Float_64x32000_Sparse", () => ceLossS = engine.CrossEntropyLoss(ceLogits, ceSparse));
            Measure("CrossEntropyBackward_Float_64x32000_Sparse", () => ceGrad = engine.CrossEntropyBackward(ceLogits, ceSparse));
            Assert.NotNull(ceLossT);
            Assert.NotNull(ceGrad);
            float tLoss = ceLossT.GetFlat(0);
            Assert.True(!float.IsNaN(tLoss) && tLoss > 0f);
            Assert.True(!float.IsNaN(ceLossS) && Math.Abs(tLoss - ceLossS) < 1e-3f);
            Assert.Equal(ceLogits.Length, ceGrad.Length);
            double row0GradSum = 0.0;
            for (int c = 0; c < 32000; c++) row0GradSum += ceGrad.GetFlat(c);
            Assert.True(Math.Abs(row0GradSum) < 1e-4, $"Expected row 0 gradient sum near 0, got {row0GradSum}");
            Assert.True(ceGrad.GetFlat((int)ceSparseArr[0]) < 0f);

            // 2. Swish / TensorSiLU [16, 512, 768] (6.29M floats)
            var swishF = new Tensor<float>(CreateRandomFloats(16 * 512 * 768, 21), new[] { 16, 512, 768 });
            var swishD = new Tensor<double>(CreateRandomDoubles(4 * 512 * 768, 22), new[] { 4, 512, 768 });
            Tensor<float>? swOutF = null;
            Tensor<double>? swOutD = null;
            Measure("Swish_Float_16x512x768", () => swOutF = engine.TensorSiLU(swishF));
            Measure("Swish_Double_4x512x768", () => swOutD = engine.TensorSiLU(swishD));
            Assert.NotNull(swOutF);
            Assert.NotNull(swOutD);
            Assert.Equal(swishF.Length, swOutF.Length);
            Assert.Equal(swishD.Length, swOutD.Length);
            Assert.True(!float.IsNaN(swOutF.GetFlat(0)) && !float.IsInfinity(swOutF.GetFlat(0)));
            Assert.True(!double.IsNaN(swOutD.GetFlat(0)) && !double.IsInfinity(swOutD.GetFlat(0)));

            // 3. Last-axis reductions [32, 128, 1024] (4.19M floats)
            var redF = new Tensor<float>(CreateRandomFloats(32 * 128 * 1024, 31), new[] { 32, 128, 1024 });
            var redD = new Tensor<double>(CreateRandomDoubles(16 * 128 * 1024, 32), new[] { 16, 128, 1024 });
            int[] lastAxis = new[] { 2 };
            Tensor<float>? meanF = null;
            Tensor<double>? meanD = null;
            Tensor<float>? sumF = null;
            Tensor<double>? sumD = null;
            Tensor<float>? maxNoIdx = null;
            Tensor<float>? maxWithIdx = null;
            Measure("ReduceMean_LastAxis_Float_32x128x1024", () => meanF = engine.ReduceMean(redF, lastAxis, false));
            Measure("ReduceMean_LastAxis_Double_16x128x1024", () => meanD = engine.ReduceMean(redD, lastAxis, false));
            Measure("ReduceSum_LastAxis_Float_32x128x1024", () => sumF = engine.ReduceSum(redF, lastAxis, false));
            Measure("ReduceSum_LastAxis_Double_16x128x1024", () => sumD = engine.ReduceSum(redD, lastAxis, false));
            Measure("ReduceMax_LastAxis_Float_32x128x1024_NoIdx", () => maxNoIdx = engine.ReduceMax(redF, lastAxis, false));
            Measure("ReduceMax_LastAxis_Float_32x128x1024_WithIdx", () => maxWithIdx = engine.ReduceMax(redF, lastAxis, false, out _));
            Assert.NotNull(meanF); Assert.NotNull(meanD); Assert.NotNull(sumF); Assert.NotNull(sumD);
            Assert.NotNull(maxNoIdx); Assert.NotNull(maxWithIdx);
            Assert.True(Math.Abs(sumF.GetFlat(0) / 1024f - meanF.GetFlat(0)) < 1e-4f);
            Assert.True(Math.Abs(sumD.GetFlat(0) / 1024.0 - meanD.GetFlat(0)) < 1e-10);
            Assert.Equal(maxWithIdx.GetFlat(0), maxNoIdx.GetFlat(0));
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = prevDop;
        }
    }

    private void Measure(string name, Action action, int warmup = 3, int iters = 11)
    {
        for (int i = 0; i < warmup; i++) action();
        var timesMs = new double[iters];
        bool trackAlloc = ManagedAllocationCounter.SupportsCurrentThread;
        long allocSum = 0;
        for (int i = 0; i < iters; i++)
        {
            long allocBefore = trackAlloc ? ManagedAllocationCounter.CurrentThread() : 0L;
            long t0 = Stopwatch.GetTimestamp();
            action();
            long t1 = Stopwatch.GetTimestamp();
            if (trackAlloc)
            {
                long allocAfter = ManagedAllocationCounter.CurrentThread();
                allocSum += Math.Max(0, allocAfter - allocBefore);
            }
            timesMs[i] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
        }
        Array.Sort(timesMs);
        double medianMs = timesMs[iters / 2];
        string allocText = trackAlloc ? $"{allocSum / iters,12:N0} B" : "         N/A";
        _output.WriteLine($"BENCH | {name,-46} | median={medianMs,8:F3} ms | alloc={allocText}");
    }
}
