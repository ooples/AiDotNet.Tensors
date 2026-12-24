using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Data.Samplers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Aot;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Pure-CPU parity and regression tests for Wave 75 optimizations:
/// JointGraphPasses, Samplers, CpuEngine.RandomDraws, MixedPrecisionGraphBackward,
/// LogSoftmaxCrossEntropyFusionPattern, and BackwardFunctions.HigherOrder.Elementwise.
/// </summary>
public sealed class CpuGeneralAndServingWave75Tests
{
    [Fact]
    public void JointGraphPasses_MinCut_Partition_And_InPlace_MatchExpected()
    {
        var graph = new JointGraph();
        int x = graph.AppendForward("Input", Array.Empty<int>(), new[] { 4, 4 }, isLeaf: true);
        int h1 = graph.AppendForward("Relu", new[] { x }, new[] { 4, 4 });
        int h2 = graph.AppendForward("MatMul", new[] { h1 }, new[] { 64, 64 });
        int h3 = graph.AppendForward("Add", new[] { h2 }, new[] { 4, 4 });
        int b3 = graph.AppendBackward("AddBwd", new[] { h3 }, new[] { 4, 4 });
        int b2 = graph.AppendBackward("MatMulBwd", new[] { b3, h1, h2 }, new[] { 4, 4 });
        int b1 = graph.AppendBackward("ReluBwd", new[] { b2, h1 }, new[] { 4, 4 });

        var part = JointGraphPasses.PartitionActivations(graph, memoryBudgetElements: 100);
        Assert.True(part.IsRetained(h1));
        Assert.True(part.IsRetained(h3));
        Assert.False(part.IsRetained(h2)); // 4096 > 100

        var minCut = JointGraphPasses.MinCutPartitionActivations(
            graph,
            id => id == h1 ? 1000L : (id == h2 ? 10L : 500L));
        Assert.True(minCut.IsRetained(h1));
        Assert.False(minCut.IsRetained(h2));
        Assert.False(minCut.IsRetained(h3)); // h3 depends on h2 (∞ edge h3->h2), so recomputing h3 (500) beats retaining h2 (4096)
        Assert.Equal(16L, minCut.ElementsRetained);

        var retainedSet = new HashSet<int> { h1, h3 };
        var inPlace = JointGraphPasses.FindInPlaceCandidates(graph, retainedSet);
        Assert.DoesNotContain(x, inPlace); // leaf
        Assert.DoesNotContain(h1, inPlace); // retained
        Assert.DoesNotContain(h3, inPlace); // retained
        Assert.Contains(b3, inPlace); // single consumer (b2), non-leaf, not retained
        Assert.Contains(b2, inPlace); // single consumer (b1), non-leaf, not retained
        Assert.DoesNotContain(b1, inPlace); // 0 consumers
    }

    [Fact]
    public void Samplers_Random_Subset_And_Distributed_AreDeterministicAndValid()
    {
        // RandomSampler without replacement (pooled Fisher-Yates)
        var rs1 = new RandomSampler(32, seed: 42, replacement: false);
        var rs2 = new RandomSampler(32, seed: 42, replacement: false);
        var seq1 = new List<int>(rs1.GetIndices());
        var seq2 = new List<int>(rs2.GetIndices());
        Assert.Equal(seq1, seq2);
        Assert.Equal(32, new HashSet<int>(seq1).Count);

        // SubsetRandomSampler (pooled copy + Fisher-Yates)
        var subset = new[] { 10, 20, 30, 40, 50 };
        var srs = new SubsetRandomSampler(subset, seed: 7);
        var subOut = new List<int>(srs.GetIndices());
        Assert.Equal(5, subOut.Count);
        Assert.Equal(new HashSet<int>(subset), new HashSet<int>(subOut));

        // DistributedSampler unshuffled with cyclic padding (datasetCount=5, worldSize=3 -> totalSize=6)
        var dsUnshuf0 = new DistributedSampler(5, worldSize: 3, rank: 0, shuffle: false, dropLast: false);
        var dsUnshuf2 = new DistributedSampler(5, worldSize: 3, rank: 2, shuffle: false, dropLast: false);
        Assert.Equal(new[] { 0, 3 }, new List<int>(dsUnshuf0.GetIndices()));
        Assert.Equal(new[] { 2, 0 }, new List<int>(dsUnshuf2.GetIndices())); // index 5 wraps to 0

        // DistributedSampler shuffled with padding: union across ranks covers all elements deterministically
        var seen = new HashSet<int>();
        for (int r = 0; r < 3; r++)
        {
            var ds = new DistributedSampler(5, worldSize: 3, rank: r, shuffle: true, seed: 99, dropLast: false);
            var list = new List<int>(ds.GetIndices());
            Assert.Equal(2, list.Count);
            foreach (int idx in list) seen.Add(idx);
        }
        Assert.Equal(5, seen.Count);
    }

    [Fact]
    public void CpuEngine_RandomDraws_ExactStreamParityWithSeededRandom()
    {
        var engine = new CpuEngine();
        var variant = new BoxMullerVariant(
            BoxMullerFirstUniform.OneMinus,
            1e-12,
            BoxMullerSecondUniform.Raw,
            BoxMullerBranch.Cosine,
            BoxMullerScaleOrder.ScaleLast,
            exact: false);

        // TensorNormalFromRng float & double
        var r1 = new Random(123);
        var r2 = new Random(123);
        var normF = engine.TensorNormalFromRng<float>(r1, new[] { 4, 8 }, rng => rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < 32; i++)
            Assert.Equal((float)(r2.NextDouble() * 2.0 - 1.0), normF[i], 6);

        // TensorTruncatedNormalFromRng float matches DrawBoxMullerUniforms + TransformBoxMullerPairs
        var r3 = new Random(456);
        var r4 = new Random(456);
        var truncF = engine.TensorTruncatedNormalFromRng<float>(r3, new[] { 8, 8 }, variant, 0.5, 2.0, -1.5, 2.5);
        var refPairs = CpuEngine.DrawBoxMullerUniforms(r4, variant, 64);
        var refVals = CpuEngine.TransformBoxMullerPairs(refPairs, variant.Branch, variant.ScaleOrder, 0.5, 2.0, -1.5, 2.5);
        for (int i = 0; i < 64; i++)
            Assert.Equal((float)refVals[i], truncF[i], 6);

        // TensorBernoulliFromRng (scalar threshold & tensor probabilities) + Rademacher
        var r5 = new Random(789);
        var r6 = new Random(789);
        var bern = engine.TensorBernoulliFromRng<float>(r5, new[] { 32 }, 0.3, UniformDrawComparison.DrawBelowThreshold);
        for (int i = 0; i < 32; i++)
            Assert.Equal(r6.NextDouble() < 0.3 ? 1f : 0f, bern[i], 6);

        var probs = new Tensor<float>(new float[] { 0.1f, 0.9f, 0.5f, 0.0f, 1.0f, 0.25f }, new[] { 6 });
        var r7 = new Random(321);
        var r8 = new Random(321);
        var bernP = engine.TensorBernoulliFromRng(r7, probs, UniformDrawComparison.DrawBelowThreshold);
        for (int i = 0; i < 6; i++)
            Assert.Equal(r8.NextDouble() < probs[i] ? 1f : 0f, bernP[i], 6);

        var r9 = new Random(654);
        var r10 = new Random(654);
        var rad = engine.TensorRademacherFromRng<double>(r9, new[] { 16 }, RademacherRule.NegativeWhenDrawBelowHalf);
        for (int i = 0; i < 16; i++)
            Assert.Equal(r10.NextDouble() < 0.5 ? -1.0 : 1.0, rad[i], 12);
    }

    [Fact]
    public void MixedPrecisionGraphBackward_MatchesAnalyticalGradients()
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { 1f, -2f, 0.5f, 3f }, new[] { 2, 2 });
        var w = new Tensor<float>(new float[] { 2f, 0.5f, -1f, 1.5f }, new[] { 2, 2 });

        using (GraphMode.Enable())
        {
            var prod = engine.TensorMultiply(x, w);
            var sum = engine.TensorAdd(prod, x);
            var loss = engine.ReduceSum(sum, null, keepDims: false);
            var res = MixedPrecisionGraphBackward.Backward(loss, engine);

            Assert.True(res.Fp32.TryGetValue(x, out var gx));
            Assert.True(res.Fp32.TryGetValue(w, out var gw));
            var expectedGx = new[] { 3f, 1.5f, 0f, 2.5f };
            for (int i = 0; i < 4; i++)
            {
                Assert.True(Math.Abs(gx[i] - expectedGx[i]) < 1e-5f, $"gx[{i}]={gx[i]} expected={expectedGx[i]}");
                Assert.True(Math.Abs(gw[i] - x[i]) < 1e-5f, $"gw[{i}]={gw[i]} expected={x[i]}");
            }
        }
    }

    [Fact]
    public void LogSoftmaxCrossEntropyFusion_SimdTargetGradient_MatchesReference()
    {
        var engine = new CpuEngine();
        int rows = 4, cols = 24; // exercises both SIMD vector loop and scalar tail
        var logits = new Tensor<float>(new float[rows * cols], new[] { rows, cols });
        var target = new Tensor<float>(new float[rows * cols], new[] { rows, cols });
        for (int r = 0; r < rows; r++)
        {
            for (int c = 0; c < cols; c++)
            {
                logits[r * cols + c] = 0.1f * ((r + c) % 11 - 5);
                target[r * cols + c] = (c == (r * 3) % cols) ? 1f : 0f;
            }
        }

        // Reference via unfused ops
        var refLp = engine.TensorLogSoftmax(logits, 1);
        float refLoss = 0f;
        for (int i = 0; i < logits.Length; i++) refLoss += -target[i] * refLp[i];
        refLoss /= rows;

        // Compiled training plan triggers LogSoftmaxCrossEntropyFusionPattern
        var cache = new CompiledModelCache<float>();
        var plan = cache.GetOrCompileTraining(
            logits._shape,
            () =>
            {
                var lp = engine.TensorLogSoftmax(logits, -1);
                var prod = engine.TensorMultiply(target, lp);
                var rowSum = engine.ReduceSum(prod, new[] { 1 }, keepDims: false);
                var mean = engine.ReduceMean(rowSum, new[] { 0 }, keepDims: false);
                return engine.TensorNegate(mean);
            },
            new[] { logits, target });

        var loss = plan.Step();
        Assert.True(Math.Abs(loss[0] - refLoss) < 1e-4f, $"loss={loss[0]} ref={refLoss}");
        Assert.NotNull(target.Grad);
        var dT = target.Grad.ToArray();
        for (int i = 0; i < dT.Length; i++)
        {
            float expected = -refLp[i] / rows;
            Assert.True(Math.Abs(dT[i] - expected) < 1e-4f, $"dT[{i}]={dT[i]} expected={expected}");
        }
    }

    [Fact]
    public void BackwardFunctions_HigherOrderElementwise_HostMaskMapAndClampSelection_Parity()
    {
        var a = new Tensor<float>(new float[] { -2f, 0f, 1.5f, 4f, -0.5f, 2f }, new[] { 2, 3 });
        var b = new Tensor<float>(new float[] { -1f, 0f, 2.0f, 3f, 0.5f, 2f }, new[] { 2, 3 });

        var m1 = BackwardFunctions<float>.HostMask(a, v => v > 0.0);
        Assert.Equal(new[] { 0f, 0f, 1f, 1f, 0f, 1f }, m1.ToArray());

        var m2 = BackwardFunctions<float>.HostMask(a, b, (u, v) => u >= v);
        Assert.Equal(new[] { 0f, 1f, 0f, 1f, 0f, 1f }, m2.ToArray());

        var map1 = BackwardFunctions<float>.HostMap(a, v => v * 2.0 + 1.0);
        Assert.Equal(new[] { -3f, 1f, 4f, 9f, 0f, 5f }, map1.ToArray());

        var map2 = BackwardFunctions<float>.HostMap(a, b, (u, v) => u - v);
        Assert.Equal(new[] { -1f, 0f, -0.5f, 1f, -1f, 0f }, map2.ToArray());

        var minT = new Tensor<float>(new float[] { -1f, -1f, 0f, 0f, 0f, 0f }, new[] { 2, 3 });
        var maxT = new Tensor<float>(new float[] { 2f, 2f, 2f, 2f, 2f, 1f }, new[] { 2, 3 });
        var sel = BackwardFunctions<float>.ClampSelection(a, minT, maxT, null, null, new[] { 2, 3 });
        // a = [-2, 0, 1.5, 4, -0.5, 2], min = [-1, -1, 0, 0, 0, 0], max = [2, 2, 2, 2, 2, 1]
        // target: [1 (min), 0 (in), 0 (in), 2 (max), 1 (min), 2 (max)]
        Assert.Equal(new[] { 0.0, 1.0, 1.0, 0.0, 0.0, 0.0 }, sel[0]);
        Assert.Equal(new[] { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0 }, sel[1]);
        Assert.Equal(new[] { 0.0, 0.0, 0.0, 1.0, 0.0, 1.0 }, sel[2]);
    }
}
