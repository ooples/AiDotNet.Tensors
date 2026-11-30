using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Unit and autodiff parity tests for <see cref="CpuEngine.TensorGatherRowValues{T}"/>,
/// <see cref="CpuEngine.TopKWeightedRowMix{T}"/>, <see cref="CpuEngine.TensorCountIndices{T}"/>, and
/// readout-detached <see cref="CpuEngine.FusedLinearCrossEntropyWithLogits{T}(Tensor{T}, Tensor{T}, Tensor{T}, Tensor{int}, bool)"/>.
/// </summary>
public sealed class SparseRoutingTests
{
    private static Tensor<float> RandFloat(int[] shape, int seed)
    {
        var rng = new Random(seed);
        var t = new Tensor<float>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = (float)(rng.NextDouble() - 0.5);
        return t;
    }

    private static Tensor<double> RandDouble(int[] shape, int seed)
    {
        var rng = new Random(seed);
        var t = new Tensor<double>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = rng.NextDouble() - 0.5;
        return t;
    }

    private static Tensor<int> RandIndices(int[] shape, int numBins, int seed, bool includeOutOfBounds = false)
    {
        var rng = new Random(seed);
        var t = new Tensor<int>(shape);
        for (int i = 0; i < t.Length; i++)
        {
            if (includeOutOfBounds && i == t.Length - 1 && i % 11 != 0)
                t[i] = numBins + 3; // an index past the end in every shape, not only the long ones
            else if (includeOutOfBounds && i % 11 == 0)
                t[i] = (i % 2 == 0) ? -1 : numBins + 3;
            else
                t[i] = rng.Next(0, numBins);
        }
        return t;
    }

    private static void AssertClose(float[] expected, float[] actual, string name, double rel = 1e-5)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = Math.Max(expected.Select(v => (double)Math.Abs(v)).DefaultIfEmpty(0).Max(), 1e-6);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= rel * scale,
                $"{name}[{i}]: expected {expected[i]}, got {actual[i]} (scale {scale})");
    }

    private static void AssertCloseDouble(double[] expected, double[] actual, string name, double tol = 1e-11)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tol,
                $"{name}[{i}]: expected {expected[i]}, got {actual[i]}");
    }

    // Decomposed reference for TensorGatherRowValues: ReduceSum(OneHot(indices, G) * Unsqueeze(values, -2), -1).
    private static Tensor<float> DecomposedGatherRowValues(CpuEngine e, Tensor<float> values, Tensor<int> indices)
    {
        int g = values.Shape[^1], k = indices.Shape[^1];
        int rows = indices.Length / k;
        var oneHot = e.Reshape(e.TensorOneHot<float>(indices, g), [rows, k, g]);
        var val3 = e.Reshape(values, [rows, 1, g]);
        var gathered2d = e.ReduceSum(e.TensorBroadcastMultiply(oneHot, val3), [2], keepDims: false);
        return e.Reshape(gathered2d, indices.Shape.ToArray());
    }

    // Decomposed reference for TopKWeightedRowMix: (ReduceSum(OneHot(indices, G) * Unsqueeze(weights, -1), -2)) @ table.
    private static Tensor<float> DecomposedTopKMix(CpuEngine e, Tensor<float> table, Tensor<int> indices, Tensor<float> weights)
    {
        int g = table.Shape[0], c = table.Shape[1], k = indices.Shape[^1];
        int rows = indices.Length / k;
        var oneHot = e.Reshape(e.TensorOneHot<float>(indices, g), [rows, k, g]);
        var w3 = e.Reshape(weights, [rows, k, 1]);
        var gamma = e.ReduceSum(e.TensorBroadcastMultiply(oneHot, w3), [1], keepDims: false); // [rows, G]
        var mixed2d = e.TensorMatMul(gamma, table); // [rows, C]
        var outShape = indices.Shape.ToArray();
        outShape[^1] = c;
        return e.Reshape(mixed2d, outShape);
    }

    public static TheoryData<int[], int, int, int> RoutingShapes => new()
    {
        { new[] { 5 }, 16, 4, 8 },             // rank-1 single token
        { new[] { 7, 16 }, 16, 4, 37 },        // rank-2, scalar SIMD tail on channels
        { new[] { 2, 5, 32 }, 32, 6, 300 },    // rank-3, channels > SparseRoutingChannelBlock (256)
        { new[] { 4, 8 }, 8, 1, 13 },          // top-1 routing
    };

    [Theory]
    [MemberData(nameof(RoutingShapes))]
    public void GatherRowValues_TapeGradients_MatchOneHotComposition(int[] valShape, int g, int k, int unusedC)
    {
        _ = unusedC;
        var e = new CpuEngine();
        valShape = valShape.ToArray();
        valShape[^1] = g;
        var idxShape = valShape.ToArray();
        idxShape[^1] = k;

        var values = RandFloat(valShape, 10);
        var indices = RandIndices(idxShape, g, 11, includeOutOfBounds: true);
        var upstream = RandFloat(idxShape, 12);
        var axes = Enumerable.Range(0, idxShape.Length).ToArray();

        (float[] Y, float[] Dv) Run(bool fused)
        {
            using var tape = new GradientTape<float>();
            var y = fused ? e.TensorGatherRowValues(values, indices) : DecomposedGatherRowValues(e, values, indices);
            var loss = e.ReduceSum(e.TensorMultiply(y, upstream), axes, keepDims: false);
            var grads = tape.ComputeGradients(loss, [values]);
            return (y.ToArray(), grads[values].ToArray());
        }

        var refRun = Run(fused: false);
        var fusedRun = Run(fused: true);
        AssertClose(refRun.Y, fusedRun.Y, "gather_y");
        AssertClose(refRun.Dv, fusedRun.Dv, "gather_dv");
    }

    // Second order: both backwards record under create-graph, so differentiating the first-order gradients (here
    // contracted with fixed weights) again matches the one-hot composition built entirely from recorded ops. The
    // squared output makes every second derivative non-zero, including those through the upstream gradient.
    [Theory]
    [MemberData(nameof(RoutingShapes))]
    public void GatherRowValuesAndTopKMix_SecondOrderGradients_MatchOneHotComposition(int[] valShape, int g, int k, int c)
        => AssertSecondOrderMatchesOneHotComposition(valShape, g, k, c, includeOutOfBounds: false);

    // An out-of-range index contributes zero; under create-graph its slot must still differentiate to zero rather than
    // dropping the whole op's second-order gradients.
    [Theory]
    [MemberData(nameof(RoutingShapes))]
    public void GatherRowValuesAndTopKMix_SecondOrderGradients_WithOutOfRangeIndices_MatchOneHotComposition(
        int[] valShape, int g, int k, int c)
        => AssertSecondOrderMatchesOneHotComposition(valShape, g, k, c, includeOutOfBounds: true);

    private static void AssertSecondOrderMatchesOneHotComposition(
        int[] valShape, int g, int k, int c, bool includeOutOfBounds)
    {
        var e = new CpuEngine();
        var gShape = valShape.ToArray();
        gShape[^1] = g;
        var idxShape = valShape.ToArray();
        idxShape[^1] = k;
        var outShape = valShape.ToArray();
        outShape[^1] = c;
        var indices = RandIndices(idxShape, g, 31, includeOutOfBounds);
        var values = RandFloat(gShape, 32);
        var table = RandFloat([g, c], 33);
        var weights = RandFloat(idxShape, 34);
        var uGather = RandFloat(idxShape, 35);
        var uMix = RandFloat(outShape, 36);
        var vValues = RandFloat(gShape, 37);
        var vTable = RandFloat([g, c], 38);
        var vWeights = RandFloat(idxShape, 39);

        float[][] Run(bool fused)
        {
            using var tape = new GradientTape<float>();
            var yg = fused ? e.TensorGatherRowValues(values, indices) : DecomposedGatherRowValues(e, values, indices);
            var ym = fused ? e.TopKWeightedRowMix(table, indices, weights) : DecomposedTopKMix(e, table, indices, weights);
            var loss = e.TensorAdd(
                e.ReduceSum(e.TensorMultiply(e.TensorMultiply(yg, yg), uGather), null),
                e.ReduceSum(e.TensorMultiply(e.TensorMultiply(ym, ym), uMix), null));
            var first = tape.ComputeGradients(loss, [values, table, weights], createGraph: true);
            var h = e.TensorAdd(e.TensorAdd(
                e.ReduceSum(e.TensorMultiply(first[values], vValues), null),
                e.ReduceSum(e.TensorMultiply(first[table], vTable), null)),
                e.ReduceSum(e.TensorMultiply(first[weights], vWeights), null));
            var second = tape.ComputeGradients(h, [values, table, weights]);
            return [second[values].ToArray(), second[table].ToArray(), second[weights].ToArray()];
        }

        var reference = Run(fused: false);
        var fusedRun = Run(fused: true);
        AssertClose(reference[0], fusedRun[0], "gather_second_dvalues", rel: 1e-4);
        AssertClose(reference[1], fusedRun[1], "mix_second_dtable", rel: 1e-4);
        AssertClose(reference[2], fusedRun[2], "mix_second_dweights", rel: 1e-4);
    }

    // Third order through the mix, with out-of-range indices in the routing: the first gradient is for the table, the
    // second for the weights, and the third for both.
    [Theory]
    [MemberData(nameof(RoutingShapes))]
    public void TopKMix_ThirdOrderGradients_WithOutOfRangeIndices_MatchOneHotComposition(int[] valShape, int g, int k, int c)
    {
        var e = new CpuEngine();
        var idxShape = valShape.ToArray();
        idxShape[^1] = k;
        var outShape = valShape.ToArray();
        outShape[^1] = c;
        var indices = RandIndices(idxShape, g, 61, includeOutOfBounds: true);
        var table = RandFloat([g, c], 62);
        var weights = RandFloat(idxShape, 63);
        var u = RandFloat(outShape, 64);
        var vTable = RandFloat([g, c], 65);
        var vWeights = RandFloat(idxShape, 66);

        float[][] Run(bool fused)
        {
            using var tape = new GradientTape<float>();
            var y = fused ? e.TopKWeightedRowMix(table, indices, weights) : DecomposedTopKMix(e, table, indices, weights);
            var loss = e.ReduceSum(e.TensorMultiply(e.TensorMultiply(y, y), u), null);
            var first = tape.ComputeGradients(loss, [table], createGraph: true);
            var h = e.ReduceSum(e.TensorMultiply(first[table], vTable), null);
            var second = tape.ComputeGradients(h, [weights], createGraph: true);
            var h2 = e.ReduceSum(e.TensorMultiply(second[weights], vWeights), null);
            var third = tape.ComputeGradients(h2, [table, weights]);
            return [second[weights].ToArray(), third[table].ToArray(), third[weights].ToArray()];
        }

        var reference = Run(fused: false);
        var fusedRun = Run(fused: true);
        AssertClose(reference[0], fusedRun[0], "mix_second_dweights", rel: 1e-4);
        AssertClose(reference[1], fusedRun[1], "mix_third_dtable", rel: 1e-4);
        AssertClose(reference[2], fusedRun[2], "mix_third_dweights", rel: 1e-4);
    }

    [Theory]
    [MemberData(nameof(RoutingShapes))]
    public void TopKWeightedRowMix_TapeGradients_MatchOneHotMatMulComposition(int[] valShape, int g, int k, int c)
    {
        var e = new CpuEngine();
        var idxShape = valShape.ToArray();
        idxShape[^1] = k;
        var outShape = valShape.ToArray();
        outShape[^1] = c;

        var table = RandFloat([g, c], 20);
        var indices = RandIndices(idxShape, g, 21, includeOutOfBounds: true);
        var weights = RandFloat(idxShape, 22);
        var upstream = RandFloat(outShape, 23);
        var axes = Enumerable.Range(0, outShape.Length).ToArray();

        (float[] Y, float[] Dt, float[] Dw) Run(bool fused)
        {
            using var tape = new GradientTape<float>();
            var y = fused ? e.TopKWeightedRowMix(table, indices, weights) : DecomposedTopKMix(e, table, indices, weights);
            var loss = e.ReduceSum(e.TensorMultiply(y, upstream), axes, keepDims: false);
            var grads = tape.ComputeGradients(loss, [table, weights]);
            return (y.ToArray(), grads[table].ToArray(), grads[weights].ToArray());
        }

        var refRun = Run(fused: false);
        var fusedRun = Run(fused: true);
        AssertClose(refRun.Y, fusedRun.Y, "mix_y");
        AssertClose(refRun.Dt, fusedRun.Dt, "mix_dtable");
        AssertClose(refRun.Dw, fusedRun.Dw, "mix_dweights");
    }

    [Fact]
    public void DoublePath_MatchesExactDefinitions()
    {
        var e = new CpuEngine();
        int rows = 6, g = 11, k = 3, c = 29;
        var values = RandDouble([rows, g], 31);
        var indices = RandIndices([rows, k], g, 32);
        var gGather = RandDouble([rows, k], 33);
        var table = RandDouble([g, c], 34);
        var weights = RandDouble([rows, k], 35);
        var gMix = RandDouble([rows, c], 36);

        var yGather = e.TensorGatherRowValues(values, indices).ToArray();
        var dvGather = e.TensorGatherRowValuesBackward(gGather, indices, g).ToArray();
        var yMix = e.TopKWeightedRowMix(table, indices, weights).ToArray();
        var dwMix = e.TopKWeightedRowMixBackwardWeights(gMix, table, indices).ToArray();
        var dtMix = e.TopKWeightedRowMixBackwardTable(gMix, indices, weights, g).ToArray();

        var vArr = values.ToArray();
        var iArr = indices.ToArray();
        var ggArr = gGather.ToArray();
        var tArr = table.ToArray();
        var wArr = weights.ToArray();
        var gmArr = gMix.ToArray();

        var expectedYGather = new double[rows * k];
        var expectedDv = new double[rows * g];
        var expectedYMix = new double[rows * c];
        var expectedDw = new double[rows * k];
        var expectedDt = new double[g * c];

        for (int r = 0; r < rows; r++)
        {
            for (int j = 0; j < k; j++)
            {
                int col = iArr[r * k + j];
                expectedYGather[r * k + j] = vArr[r * g + col];
                expectedDv[r * g + col] += ggArr[r * k + j];
                double dot = 0.0;
                for (int ch = 0; ch < c; ch++)
                {
                    double wProd = wArr[r * k + j] * tArr[col * c + ch];
                    expectedYMix[r * c + ch] += wProd;
                    dot += gmArr[r * c + ch] * tArr[col * c + ch];
                    expectedDt[col * c + ch] += wArr[r * k + j] * gmArr[r * c + ch];
                }
                expectedDw[r * k + j] = dot;
            }
        }

        AssertCloseDouble(expectedYGather, yGather, "double_gather_y");
        AssertCloseDouble(expectedDv, dvGather, "double_gather_dv");
        AssertCloseDouble(expectedYMix, yMix, "double_mix_y");
        AssertCloseDouble(expectedDw, dwMix, "double_mix_dw");
        AssertCloseDouble(expectedDt, dtMix, "double_mix_dt");
    }

    [Fact]
    public void MutatingIndicesAfterForward_DoesNotCorruptBackward()
    {
        var e = new CpuEngine();
        var table = RandFloat([8, 12], 40);
        var indices = RandIndices([5, 3], 8, 41);
        var weights = RandFloat([5, 3], 42);

        float[] expectedDt, expectedDw;
        using (var tape1 = new GradientTape<float>())
        {
            var y1 = e.TopKWeightedRowMix(table, indices, weights);
            var loss1 = e.ReduceSum(y1, [0, 1], keepDims: false);
            var g1 = tape1.ComputeGradients(loss1, [table, weights]);
            expectedDt = g1[table].ToArray();
            expectedDw = g1[weights].ToArray();
        }

        using var tape2 = new GradientTape<float>();
        var y2 = e.TopKWeightedRowMix(table, indices, weights);
        for (int i = 0; i < indices.Length; i++) indices[i] = 0; // mutate caller tensor before backward
        var loss2 = e.ReduceSum(y2, [0, 1], keepDims: false);
        var g2 = tape2.ComputeGradients(loss2, [table, weights]);

        AssertClose(expectedDt, g2[table].ToArray(), "snapshot_dt");
        AssertClose(expectedDw, g2[weights].ToArray(), "snapshot_dw");
    }

    [Fact]
    public void TensorCountIndices_MatchesOneHotCounts()
    {
        IEngine e = new CpuEngine();
        int numBins = 16;
        var idx = RandIndices([3, 7, 4], numBins, 50, includeOutOfBounds: true);
        var counts = e.TensorCountIndices<float>(idx, numBins).ToArray();
        var intCounts = e.TensorCountIndices<int>(idx, numBins).ToArray();

        var expected = new float[numBins];
        foreach (int v in idx.ToArray())
            if (v >= 0 && v < numBins) expected[v] += 1f;

        AssertClose(expected, counts, "count_float", rel: 0);
        for (int b = 0; b < numBins; b++)
            Assert.Equal((int)expected[b], intCounts[b]);
    }

    [Fact]
    public void FusedLinearCrossEntropy_DetachedReadout_PreservesSharedReadoutGradients()
    {
        IEngine e = new CpuEngine();
        int n = 12, d = 16, vocab = 48;
        var hIntermediate = RandFloat([n, d], 60);
        var hFinal = RandFloat([n, d], 61);
        var sharedWeight = RandFloat([d, vocab], 62);
        var sharedBias = RandFloat([vocab], 63);
        var targets = RandIndices([n], vocab, 64);

        // Reference: compute intermediate loss with a cloned detached copy of sharedWeight/sharedBias, and final loss
        // with the live sharedWeight/sharedBias.
        float[] refDhInter, refDhFinal, refDw, refDb;
        float refLoss;
        using (var tapeRef = new GradientTape<float>())
        {
            var wDetached = new Tensor<float>((float[])sharedWeight.ToArray().Clone(), [d, vocab]);
            var bDetached = new Tensor<float>((float[])sharedBias.ToArray().Clone(), [vocab]);
            var lInter = e.FusedLinearCrossEntropyWithLogits(hIntermediate, wDetached, bDetached, targets);
            var lFinal = e.FusedLinearCrossEntropyWithLogits(hFinal, sharedWeight, sharedBias, targets);
            var total = e.TensorAdd(e.TensorMultiplyScalar(lInter, 0.25f), lFinal);
            refLoss = total[0];
            var grads = tapeRef.ComputeGradients(total, [hIntermediate, hFinal, sharedWeight, sharedBias]);
            refDhInter = grads[hIntermediate].ToArray();
            refDhFinal = grads[hFinal].ToArray();
            refDw = grads[sharedWeight].ToArray();
            refDb = grads[sharedBias].ToArray();
        }

        // Detached-readout overload: passes live sharedWeight/sharedBias directly with computeReadoutGrads: false on
        // the intermediate layer — zero clone, zero dWeight GEMM on the intermediate layer, exact same gradients!
        using var tape = new GradientTape<float>();
        var lossInter = e.FusedLinearCrossEntropyWithLogits(
            hIntermediate, sharedWeight, sharedBias, targets, computeReadoutGrads: false);
        var lossFinal = e.FusedLinearCrossEntropyWithLogits(
            hFinal, sharedWeight, sharedBias, targets, computeReadoutGrads: true);
        var totalLoss = e.TensorAdd(e.TensorMultiplyScalar(lossInter, 0.25f), lossFinal);
        var g = tape.ComputeGradients(totalLoss, [hIntermediate, hFinal, sharedWeight, sharedBias]);

        Assert.True(Math.Abs(refLoss - totalLoss[0]) <= 1e-6f, $"loss: expected {refLoss}, got {totalLoss[0]}");
        AssertClose(refDhInter, g[hIntermediate].ToArray(), "dh_inter");
        AssertClose(refDhFinal, g[hFinal].ToArray(), "dh_final");
        AssertClose(refDw, g[sharedWeight].ToArray(), "dw_shared");
        AssertClose(refDb, g[sharedBias].ToArray(), "db_shared");
    }

    [Fact]
    public void GraphMode_IntIndexProducer_ExecutesBeforeSparseRoutingAndRejectsMixedTypeLazyIndices()
    {
        var engine = new CpuEngine();
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {
            var valuesInt = new Tensor<int>(new[] { 10, 20, 30, 40, 50, 60 }, [2, 3]);
            var baseIdx = new Tensor<int>(new[] { 0, 1, 1, 0 }, [2, 2]);
            var shift = new Tensor<int>(new[] { 1, 1, 1, 1 }, [2, 2]);

            AiDotNet.Tensors.Engines.Compilation.ICompiledPlan<int> plan;
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Enable())
            {
                var dynamicIdx = engine.TensorAdd(baseIdx, shift);
                var gathered = engine.TensorGatherRowValues(valuesInt, dynamicIdx);
                var counts = engine.TensorCountIndices<int>(dynamicIdx, 3);
                var combined = engine.TensorAdd(engine.ReduceSum(gathered, null), engine.ReduceSum(counts, null));
                plan = scope.CompileInference<int>();
                _ = combined;
            }

            using (plan)
            {
                // baseIdx + shift = [[1, 2], [2, 1]] -> gathered = [[20, 30], [60, 50]] (sum 160), counts = [0, 2, 2] (sum 4) => 164.
                Assert.Equal(164, plan.Execute()[0]);
            }

            // Mixed-dtype lazy index producer under training GraphMode must be rejected rather than reading stale indices.
            var floatTable = RandFloat([4, 3], 71);
            var floatWeights = RandFloat([2, 2], 72);
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.EnableTraining(new[] { floatTable, floatWeights }))
            {
                var lazyIntIdx = engine.TensorAdd(baseIdx, shift);
                Assert.NotNull(lazyIntIdx.LazySource);
                Assert.ThrowsAny<NotSupportedException>(() =>
                    engine.TopKWeightedRowMix(floatTable, lazyIntIdx, floatWeights));
            }
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }
    }

    [Fact]
    public void GraphMode_EnableInference_SparseRoutingWithLeafAndAuxiliaryTopKIndices_MatchesEagerAcrossReplays()
    {
        var engine = new CpuEngine();
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {
            const int rows = 4, numEntries = 8, k = 3, channels = 5;
            var scores = RandFloat([rows, numEntries], 81);
            var values = RandFloat([rows, numEntries], 82);
            var table = RandFloat([numEntries, channels], 83);
            var leafIndices = RandIndices([rows, k], numEntries, 84);

            // Case 1: EnableInference with leaf Tensor<int> indices.
            AiDotNet.Tensors.Engines.Compilation.ICompiledPlan<float> leafPlan;
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.EnableInference())
            {
                var gathered = engine.TensorGatherRowValues(values, leafIndices);
                var weights = engine.Softmax(gathered, -1);
                var mixed = engine.TopKWeightedRowMix(table, leafIndices, weights);
                var counts = engine.TensorCountIndices<float>(leafIndices, numEntries);
                var sumOut = engine.TensorAdd(
                    engine.ReduceSum(mixed, [0, 1], keepDims: false),
                    engine.TensorMultiplyScalar(engine.ReduceSum(counts, [0], keepDims: false), 0.1f));
                leafPlan = scope.CompileInference<float>();
                _ = sumOut;
            }

            using (leafPlan)
            {
                for (int step = 0; step < 3; step++)
                {
                    if (step > 0)
                    {
                        var freshValues = RandFloat([rows, numEntries], 90 + step);
                        freshValues.AsSpan().CopyTo(values.AsWritableSpan());
                        values.IncrementVersion();
                    }

                    var eagerGathered = engine.TensorGatherRowValues(values, leafIndices);
                    var eagerWeights = engine.Softmax(eagerGathered, -1);
                    var eagerMixed = engine.TopKWeightedRowMix(table, leafIndices, eagerWeights);
                    var eagerCounts = engine.TensorCountIndices<float>(leafIndices, numEntries);
                    var eagerSum = engine.TensorAdd(
                        engine.ReduceSum(eagerMixed, [0, 1], keepDims: false),
                        engine.TensorMultiplyScalar(engine.ReduceSum(eagerCounts, [0], keepDims: false), 0.1f));

                    var actual = leafPlan.Execute();
                    AssertClose(eagerSum.ToArray(), actual.ToArray(), $"leaf_inference_step_{step}");
                }
            }

            // Case 2: EnableInference where TensorTopK's float output is unused (exercises DCE protection via DependOnProducer).
            AiDotNet.Tensors.Engines.Compilation.ICompiledPlan<float> topKPlan;
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.EnableInference())
            {
                _ = engine.TensorTopK(scores, k, -1, out var topIdx);
                var gathered = engine.TensorGatherRowValues(values, topIdx);
                var weights = engine.Softmax(gathered, -1);
                var mixed = engine.TopKWeightedRowMix(table, topIdx, weights);
                var counts = engine.TensorCountIndices<float>(topIdx, numEntries);
                var outTensor = engine.TensorAdd(
                    engine.ReduceSum(mixed, [0, 1], keepDims: false),
                    engine.TensorMultiplyScalar(engine.ReduceSum(counts, [0], keepDims: false), 0.05f));
                topKPlan = scope.CompileInference<float>();
                _ = outTensor;
            }

            using (topKPlan)
            {
                for (int step = 0; step < 3; step++)
                {
                    var stepScores = RandFloat([rows, numEntries], 110 + step);
                    _ = engine.TensorTopK(stepScores, k, -1, out var refIdx);
                    var refGathered = engine.TensorGatherRowValues(values, refIdx);
                    var refWeights = engine.Softmax(refGathered, -1);
                    var refMixed = engine.TopKWeightedRowMix(table, refIdx, refWeights);
                    var refCounts = engine.TensorCountIndices<float>(refIdx, numEntries);
                    var expected = engine.TensorAdd(
                        engine.ReduceSum(refMixed, [0, 1], keepDims: false),
                        engine.TensorMultiplyScalar(engine.ReduceSum(refCounts, [0], keepDims: false), 0.05f));

                    topKPlan.SetInputs(new[] { stepScores });
                    var actual = topKPlan.Execute();
                    AssertClose(expected.ToArray(), actual.ToArray(), $"topk_inference_step_{step}");
                }
            }
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }
    }

    [Fact]
    public void GraphMode_EnableTrainingAndProbe_AuxiliaryTopKSparseRouting_MatchesEagerTapeAcrossReplays()
    {
        var engine = new CpuEngine();
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {
            const int rows = 5, numEntries = 10, k = 3, channels = 6;
            var scores = RandFloat([rows, numEntries], 121);
            var values = RandFloat([rows, numEntries], 122);
            var table = RandFloat([numEntries, channels], 123);
            var upstream = RandFloat([rows, channels], 124);

            // Compile training plan with unused float TensorTopK return value, capture CompiledOpShapeCache,
            // and verify storage-free EnableProbe(shapes.Snapshot()) + forward/gradients across mutated steps.
            var shapes = new AiDotNet.Tensors.Engines.Compilation.CompiledOpShapeCache();
            AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlan<float> trainPlan;
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.EnableTraining(new[] { values, table }))
            {
                scope.CompiledOpShapes = shapes;
                _ = engine.TensorTopK(scores, k, -1, out var topIdx);
                var gathered = engine.TensorGatherRowValues(values, topIdx);
                var weights = engine.Softmax(gathered, -1);
                var mixed = engine.TopKWeightedRowMix(table, topIdx, weights);
                var loss = engine.ReduceSum(engine.TensorMultiply(mixed, upstream), [0, 1], keepDims: false);
                trainPlan = scope.CompileTraining(new[] { values, table });
                _ = loss;
            }

            using (var probe = AiDotNet.Tensors.Engines.Compilation.GraphMode.EnableProbe(shapes.Snapshot()))
            {
                _ = engine.TensorTopK(scores, k, -1, out var probeIdx);
                var probeGathered = engine.TensorGatherRowValues(values, probeIdx);
                var probeWeights = engine.Softmax(probeGathered, -1);
                var probeMixed = engine.TopKWeightedRowMix(table, probeIdx, probeWeights);
                var probeCounts = engine.TensorCountIndices<float>(probeIdx, numEntries);
                Assert.Equal([rows, channels], probeMixed._shape);
                Assert.Equal([numEntries], probeCounts._shape);
            }

            using (trainPlan)
            {
                for (int step = 0; step < 3; step++)
                {
                    var nextScores = RandFloat([rows, numEntries], 140 + step);
                    nextScores.AsSpan().CopyTo(scores.AsWritableSpan());
                    scores.IncrementVersion();

                    var lossActual = trainPlan.Step();
                    var dValuesActual = trainPlan.Gradients[0].ToArray();
                    var dTableActual = trainPlan.Gradients[1].ToArray();

                    using var tape = new GradientTape<float>();
                    _ = engine.TensorTopK(scores, k, -1, out var refIdx);
                    var refGathered = engine.TensorGatherRowValues(values, refIdx);
                    var refWeights = engine.Softmax(refGathered, -1);
                    var refMixed = engine.TopKWeightedRowMix(table, refIdx, refWeights);
                    var refLoss = engine.ReduceSum(engine.TensorMultiply(refMixed, upstream), [0, 1], keepDims: false);
                    var refGrads = tape.ComputeGradients(refLoss, [values, table]);

                    AssertClose(refLoss.ToArray(), lossActual.ToArray(), $"train_loss_step_{step}");
                    AssertClose(refGrads[values].ToArray(), dValuesActual, $"train_dValues_step_{step}");
                    AssertClose(refGrads[table].ToArray(), dTableActual, $"train_dTable_step_{step}");
                }
            }
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }
    }
}
