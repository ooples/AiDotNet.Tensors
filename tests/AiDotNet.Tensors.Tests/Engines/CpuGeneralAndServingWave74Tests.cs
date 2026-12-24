using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Pure-CPU parity and regression tests for Wave 74 optimizations:
/// LazyGraphCompiler, OptimizationPasses.ReorderForLocality, MixedPrecisionTape,
/// CompiledTrainingPlan.WeightNormForwardSharing, CpuEngine.GroupedScaledMatMul,
/// and CompiledDelegateChain.
/// </summary>
public sealed class CpuGeneralAndServingWave74Tests
{
    [Fact]
    public void LazyGraphCompiler_Compile_PreservesAllNodesAndExactConsumerCounts()
    {
        var engine = new CpuEngine();
        var a = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });
        var b = new Tensor<float>(new float[] { 5f, 6f, 7f, 8f }, new[] { 2, 2 });

        using var scope = GraphMode.Enable();
        var sum = engine.TensorAdd(a, b);
        var prod1 = engine.TensorMultiply(sum, a);
        var prod2 = engine.TensorMultiply(sum, b);
        var combined = engine.TensorAdd(prod1, prod2);
        var leaf2 = engine.TensorSubtract(prod1, b);

        var compiler = new LazyGraphCompiler();
        var compiled = compiler.Compile(scope.Nodes);

        Assert.True(compiled.Count >= 4);
        for (int i = 0; i < compiled.Count; i++)
            Assert.Equal(i, compiled[i].TopologicalIndex);

        // Every compiled node's ConsumerCount must match the actual incoming edge count.
        var expectedConsumers = new Dictionary<ILazyNode, int>();
        for (int i = 0; i < compiled.Count; i++) expectedConsumers[compiled[i]] = 0;
        for (int i = 0; i < compiled.Count; i++)
        {
            foreach (var inp in compiled[i].GetInputNodes())
            {
                if (expectedConsumers.ContainsKey(inp))
                    expectedConsumers[inp]++;
            }
        }
        for (int i = 0; i < compiled.Count; i++)
            Assert.Equal(expectedConsumers[compiled[i]], compiled[i].ConsumerCount);

        GC.KeepAlive(combined);
        GC.KeepAlive(leaf2);
    }

    [Fact]
    public void OptimizationPasses_ReorderForLocality_ProducesValidTopologicalOrder()
    {
        var graph = new ComputationGraph();
        graph.BeginCapture();
        int x = graph.RecordInput(new[] { 4, 4 });
        int y = graph.RecordInput(new[] { 4, 4 });
        int z = graph.RecordInput(new[] { 4, 4 });

        int a = graph.RecordOp(ComputationGraph.OpType.Add, new[] { x, y }, new[] { 4, 4 });
        int b = graph.RecordOp(ComputationGraph.OpType.Multiply, new[] { x, y }, new[] { 4, 4 });
        int c = graph.RecordOp(ComputationGraph.OpType.Add, new[] { y, z }, new[] { 4, 4 });
        int d = graph.RecordOp(ComputationGraph.OpType.Add, new[] { a, b }, new[] { 4, 4 });
        int e = graph.RecordOp(ComputationGraph.OpType.Multiply, new[] { d, c }, new[] { 4, 4 });
        // Duplicate input id on the same node to verify deduplication.
        int f = graph.RecordOp(ComputationGraph.OpType.Multiply, new[] { e, e }, new[] { 4, 4 });
        graph.EndCapture();

        int[] order = OptimizationPasses.ReorderForLocality(graph);
        Assert.Equal(graph.NodeCount, order.Length);

        var pos = new int[graph.NodeCount];
        var seen = new HashSet<int>();
        for (int i = 0; i < order.Length; i++)
        {
            Assert.True(seen.Add(order[i]), $"Duplicate node {order[i]} in schedule.");
            pos[order[i]] = i;
        }
        for (int n = 0; n < graph.NodeCount; n++)
        {
            foreach (int dep in graph.Nodes[n].InputIds)
                Assert.True(pos[dep] < pos[n], $"Dependency {dep} must precede {n}.");
        }
        Assert.Equal(f, order[order.Length - 1]);
    }

    [Fact]
    public void MixedPrecisionTape_UnscaledAndScaledBackward_MatchesFp32Reference()
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[32], new[] { 4, 8 });
        var w = new Tensor<float>(new float[32], new[] { 4, 8 });
        for (int i = 0; i < 32; i++)
        {
            x[i] = 0.25f * ((i % 7) - 3);
            w[i] = 0.5f * ((i % 5) - 2);
        }

        using var tape = new MixedPrecisionTape(new GradientTapeOptions { Persistent = true });
        var x16 = tape.CastToFp16(x);
        var w16 = tape.CastToFp16(w);
        var prod16 = engine.TensorMultiply(x16, w16);
        var prod32 = tape.CastToFp32(prod16);
        var loss = engine.ReduceSum(prod32, null, keepDims: false);

        var grads = tape.ComputeGradients(loss);
        Assert.True(grads.Fp32.TryGetValue(x, out var gx));
        Assert.True(grads.Fp32.TryGetValue(w, out var gw));
        for (int i = 0; i < 32; i++)
        {
            Assert.True(Math.Abs(gx[i] - w[i]) < 1e-2f, $"gx[{i}]={gx[i]} expected={w[i]}");
            Assert.True(Math.Abs(gw[i] - x[i]) < 1e-2f, $"gw[{i}]={gw[i]} expected={x[i]}");
        }

        var scaler = new GradScaler(new MixedPrecisionConfig { LossScale = 64f });
        var scaled = tape.ComputeGradients(loss, scaler);
        Assert.False(scaled.FoundInfNan);
        Assert.True(scaled.Fp32.TryGetValue(x, out var sgx));
        Assert.True(scaled.Fp16Params.TryGetValue(x16, out var sx16));
        for (int i = 0; i < 32; i++)
        {
            Assert.True(Math.Abs(sgx[i] - w[i]) < 1e-2f, $"sgx[{i}]={sgx[i]} expected={w[i]}");
            Assert.True(Math.Abs(sx16[i] - w[i]) < 1e-2f, $"sx16[{i}]={sx16[i]} expected={w[i]}");
        }
    }

    [Fact]
    public void CompiledTrainingPlan_WeightNormForwardSharing_SharesDuplicateNormalizations()
    {
        var engine = new CpuEngine();
        var v = new Tensor<float>(new float[] { 3f, 4f, 0f, 5f }, new[] { 2, 2 });
        var g = new Tensor<float>(new float[] { 2f, 1f }, new[] { 2 });
        var x = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });

        var cache = new CompiledModelCache<float>();
        var plan = cache.GetOrCompileTraining(
            x._shape,
            () =>
            {
                var w1 = engine.TensorWeightNorm(v, g, epsilon: 1e-12);
                var w2 = engine.TensorWeightNorm(v, g, epsilon: 1e-12);
                var h1 = engine.TensorMatMul(x, w1);
                var h2 = engine.TensorMatMul(x, w2);
                var s = engine.TensorAdd(h1, h2);
                return engine.ReduceSum(s, null, keepDims: false);
            },
            new[] { v, g });

        var wRef = engine.TensorWeightNorm(v, g, epsilon: 1e-12);
        var hRef = engine.TensorMatMul(x, wRef);
        var refLoss = engine.ReduceSum(engine.TensorAdd(hRef, hRef), null, keepDims: false);

        var loss = plan.Step();
        Assert.True(!float.IsNaN(loss[0]) && !float.IsInfinity(loss[0]));
        Assert.Equal(refLoss[0], loss[0], precision: 4);
    }

    [Fact]
    public void CpuEngine_GroupedScaledMatMul_JaggedK_JaggedN_And_Swizzle32x4x4_Parity()
    {
        var engine = new CpuEngine();

        // 1. 2D x 2D jagged-K grouped matmul
        var a2 = new Tensor<float>(new float[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new[] { 2, 4 });
        var b2 = new Tensor<float>(new float[] { 1, 0, 0, 1, 2, 1, 1, 2 }, new[] { 4, 2 });
        var offsets = new Tensor<int>(new[] { 2, 4 }, new[] { 2 });
        var gmm = engine.TensorGroupedMatMul(a2, b2, offsets);
        Assert.Equal(new[] { 2, 2, 2 }, gmm.Shape.ToArray());
        // Group 0: [[1,2],[5,6]] @ [[1,0],[0,1]] = [[1,2],[5,6]]
        Assert.Equal(1f, gmm[0], 4);
        Assert.Equal(2f, gmm[1], 4);
        Assert.Equal(5f, gmm[2], 4);
        Assert.Equal(6f, gmm[3], 4);

        // 2. TensorScaledGroupedMatMul jagged-K with RowWise scales
        var scaleA = new Tensor<float>(new float[] { 2f, 3f, 0.5f, 1.5f }, new[] { 2, 2 });
        var scaleB = new Tensor<float>(new float[] { 1f, 2f, 2f, 1f }, new[] { 2, 2 });
        var sgmm = engine.TensorScaledGroupedMatMul(
            a2, b2, scaleA, ScalingRecipe.RowWise, scaleB, ScalingRecipe.RowWise, offsets: offsets);
        Assert.Equal(new[] { 2, 2, 2 }, sgmm.Shape.ToArray());
        // Group 0 scaled: (row0*2, row1*3) @ (col0*1, col1*2) = [[2, 8], [15, 36]]
        Assert.Equal(2f, sgmm[0], 4);
        Assert.Equal(8f, sgmm[1], 4);
        Assert.Equal(15f, sgmm[2], 4);
        Assert.Equal(36f, sgmm[3], 4);

        // 3. TensorScaledMatMul BlockWise1x16 with ScaleSwizzle.Swizzle32x4x4
        int m = 4, k = 32, n = 4;
        var am = new Tensor<float>(new float[m * k], new[] { m, k });
        var bm = new Tensor<float>(new float[k * n], new[] { k, n });
        for (int i = 0; i < am.Length; i++) am[i] = 1f;
        for (int i = 0; i < bm.Length; i++) bm[i] = 1f;

        // Logical scale matrix for A is [4, 2], for B is [4, 2]; padded 32x4x4 tile has 512 entries.
        var swizzledA = new float[512];
        var swizzledB = new float[512];
        for (int r = 0; r < 4; r++)
            for (int c = 0; c < 2; c++)
            {
                int idx = (r % 32) * 16 + (r / 32) * 4 + c;
                swizzledA[idx] = 2f;
                swizzledB[idx] = 3f;
            }
        var smm = engine.TensorScaledMatMul(
            am, bm,
            new Tensor<float>(swizzledA, new[] { 512 }), ScalingRecipe.BlockWise1x16,
            new Tensor<float>(swizzledB, new[] { 512 }), ScalingRecipe.BlockWise1x16,
            ScaleSwizzle.Swizzle32x4x4, ScaleSwizzle.Swizzle32x4x4);
        Assert.Equal(new[] { 4, 4 }, smm.Shape.ToArray());
        // Each output = sum_{j=0..31} (1*2) * (1*3) = 32 * 6 = 192
        for (int i = 0; i < smm.Length; i++)
            Assert.Equal(192f, smm[i], 3);
    }

    [Fact]
    public void CompiledDelegateChain_ExecuteWithSources_And_Clear_WorksOnCpu()
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });
        var w = new Tensor<float>(new float[] { 2f, -1f, 0.5f, 3f }, new[] { 2, 2 });
        var prod = engine.TensorMultiply(x, w);
        var loss = engine.ReduceSum(prod, null, keepDims: false);

        var steps = new AiDotNet.Tensors.Engines.Autodiff.BackwardStep<float>[]
        {
            new AiDotNet.Tensors.Engines.Autodiff.BackwardStep<float>
            {
                Output = loss,
                Inputs = new[] { prod },
                Backward = (gradOut, inputs, output, saved, eng, grads) =>
                {
                    var g = new float[inputs[0].Length];
                    g.AsSpan().Fill(gradOut[0]);
                    DifferentiableOps.AccumulateGrad(grads, inputs[0], new Tensor<float>(g, inputs[0]._shape), eng);
                },
                SavedState = null
            },
            new AiDotNet.Tensors.Engines.Autodiff.BackwardStep<float>
            {
                Output = prod,
                Inputs = new[] { x, w },
                Backward = (gradOut, inputs, output, saved, eng, grads) =>
                {
                    DifferentiableOps.AccumulateGrad(grads, inputs[0], eng.TensorMultiply(gradOut, inputs[1]), eng);
                    DifferentiableOps.AccumulateGrad(grads, inputs[1], eng.TensorMultiply(gradOut, inputs[0]), eng);
                },
                SavedState = null
            }
        };

        var chain = new CompiledDelegateChain<float>(steps);
        var grads = chain.Execute(loss, new[] { x, w }, engine, useScratch: false);
        Assert.Equal(2, grads.Count);
        Assert.Equal(w.ToArray(), grads[x].ToArray());
        Assert.Equal(x.ToArray(), grads[w].ToArray());

        chain.Clear();
        Assert.Null(chain.Steps[0].Output);
        Assert.Null(chain.Steps[1].Backward);
    }
}
