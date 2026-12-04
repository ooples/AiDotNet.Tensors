// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Ref = AiDotNet.Tensors.Tests.Engines.GroupedRowsMatMulTests;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// The jagged-rows grouped matmul with float offsets (IGroupedMatMulFloatOffsetsEngine): the same values and gradients
/// as the int-offsets op, offsets validated on the host, and - the reason it exists - a compiled training plan that
/// replays each step's offsets instead of the trace step's.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class GroupedMatMulFloatOffsetsTests
{
    private static IEngine? TryEngine(string name, out string skipReason)
    {
        skipReason = string.Empty;
        if (name == "cpu") return new CpuEngine();
        try
        {
            var gpu = new DirectGpuTensorEngine();
            if (gpu.IsGpuAvailable) return gpu;
            gpu.Dispose();
        }
        catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException or DllNotFoundException)
        {
            skipReason = $"No DirectGpu backend: {ex.Message}";
            return null;
        }
        skipReason = "No DirectGpu backend.";
        return null;
    }

    private static Tensor<float> Floats(int[] ends) => new(ends.Select(e => (float)e).ToArray(), new[] { ends.Length });

    [SkippableTheory]
    [InlineData("cpu")]
    [InlineData("gpu")]
    public void ValuesAndGradients_MatchTheReference(string engineName)
    {
        var engine = TryEngine(engineName, out var skip);
        Skip.If(engine is null, skip);
        try
        {
            int k = 10, n = 9, g = Ref.UnbalancedEnds.Length;
            var a = Ref.Random(5, Ref.UnbalancedRows, k);
            var b = Ref.Random(6, g, k, n);
            var w = Ref.Random(7, Ref.UnbalancedRows, n);
            var offsets = Floats(Ref.UnbalancedEnds);
            Tensor<float> y, ga, gb;
            using (var tape = new GradientTape<float>())
            {
                y = engine.TensorGroupedMatMulFromFloatOffsets(a, b, offsets);
                var loss = engine.ReduceSum(engine.TensorMultiply(y, w), null);
                var grads = tape.ComputeGradients(loss, new[] { a, b });
                ga = grads[a]; gb = grads[b];
            }
            Ref.AssertClose(Ref.Reference(a, b, Ref.UnbalancedEnds, false), y, 1e-4, "y");
            var (da, db) = Ref.ReferenceGrads(a, b, w, Ref.UnbalancedEnds, false);
            Ref.AssertClose(da, ga, 1e-4, "da");
            Ref.AssertClose(db, gb, 1e-4, "db");
            Assert.DoesNotContain(GpuLaunchProbe.Fallbacks, f => f.Contains("FloatOffsets"));
        }
        finally
        {
            if (engine is IDisposable d && engineName != "cpu") d.Dispose();
        }
    }

    [Theory]
    [InlineData(new[] { 0f, 3f, 2.5f })]  // not an integer
    [InlineData(new[] { 0f, 5f, 4f })]    // decreasing
    [InlineData(new[] { 0f, 3f, 99f })]   // past the rows of a
    public void Cpu_RejectsMalformedOffsets(float[] offsets)
    {
        var engine = new CpuEngine();
        var a = Ref.Random(1, 10, 4);
        var b = Ref.Random(2, 3, 4, 5);
        Assert.Throws<ArgumentException>(() => engine.TensorGroupedMatMulFromFloatOffsets(a, b, new Tensor<float>(offsets, new[] { 3 })));
    }

    // The offsets are a node input: each Step() of a compiled training plan reads the offsets tensor's current values,
    // so a routing that changes every step trains on that step's routing. (The int-offsets op cannot be traced; one
    // that baked its offsets into the plan would repeat the first routing's loss and gradient on every step.)
    [SkippableTheory]
    [InlineData("cpu")]
    [InlineData("gpu")]
    public void CompiledTrainingPlan_ReplaysEachStepsOffsets(string engineName)
    {
        var engine = TryEngine(engineName, out var skip);
        Skip.If(engine is null, skip);
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {
            const int m = 40, k = 6, n = 5, g = 4;
            var routings = new[] { new[] { 10, 20, 30, 40 }, new[] { 0, 33, 33, 37 }, new[] { 2, 3, 25, 31 } };
            var a = Ref.Random(11, m, k);
            var w = Ref.Random(12, g, k, n);
            var weights = Ref.Random(13, m, n);
            var offsets = Floats(routings[0]);
            Tensor<float> Loss()
            {
                var y = engine.TensorGroupedMatMulFromFloatOffsets(a, w, offsets);
                return engine.Reshape(engine.ReduceSum(engine.TensorMultiply(y, weights), null), new[] { 1 });
            }

            void Route(int[] ends)
            {
                var span = offsets.AsWritableSpan();
                for (int i = 0; i < g; i++) span[i] = ends[i];
                offsets.MarkModified();
            }

            (double Loss, float[] Grad) Eager(int[] ends)
            {
                Route(ends);
                using var tape = new GradientTape<float>();
                var loss = Loss();
                var grad = tape.ComputeGradients(loss, new[] { w })[w];
                return (loss[0], grad.ToArray());
            }

            var expected = routings.Select(Eager).ToArray();
            Assert.NotEqual(expected[0].Loss, expected[1].Loss);
            Assert.NotEqual(expected[1].Loss, expected[2].Loss);

            Route(routings[0]);
            using var cache = new CompiledModelCache<float>();
            var plan = cache.GetOrCompileTraining(new[] { m, k, n, g }, Loss, new[] { w });
            for (int step = 0; step < routings.Length; step++)
            {
                Route(routings[step]);
                double loss = plan.Step()[0];
                Assert.True(Math.Abs(loss - expected[step].Loss) <= 1e-3 * Math.Max(1, Math.Abs(expected[step].Loss)),
                    $"step {step}: plan loss {loss}, eager {expected[step].Loss}");
                var grad = plan.Gradients[0].ToArray();
                for (int i = 0; i < grad.Length; i++)
                    Assert.True(Math.Abs(grad[i] - expected[step].Grad[i]) <= 1e-3 * Math.Max(1, Math.Abs(expected[step].Grad[i])),
                        $"step {step}: dW[{i}] plan {grad[i]}, eager {expected[step].Grad[i]}");
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            if (engine is IDisposable d && engineName != "cpu") d.Dispose();
        }
    }
    // The MoE expert chain gather -> grouped matmul -> ReLU (-> grouped matmul): the training fusion pass replaces the
    // first three ops with one node, and the second grouped matmul (not followed by an activation) is left alone.
    [Fact]
    public void FusionPass_FusesGatherGroupedMatMulReLU()
    {
        var engine = new CpuEngine();
        var x = Ref.Random(21, 12, 6);
        var w1 = Ref.Random(22, 3, 6, 5);
        var w2 = Ref.Random(23, 3, 5, 4);
        var idx = new Tensor<float>(new float[] { 3, 0, 7, 7, 11, 2, 5, 9 }, new[] { 8 });
        var offsets = Floats(new[] { 3, 3, 8 });
        var parameters = new[] { w1, w2 };
        using var scope = GraphMode.EnableTraining(parameters);
        var h = engine.ReLU(engine.TensorGroupedMatMulFromFloatOffsets(engine.TensorEmbeddingLookupFromFloatIndices(x, idx), w1, offsets));
        engine.ReduceSum(engine.TensorGroupedMatMulFromFloatOffsets(h, w2, offsets), null);
        var fused = new CpuFusionPass(forTraining: true).Run(scope.Nodes.ToList());
        var names = fused.Select(n => n.OpName).ToList();
        Assert.Contains("GatherGroupedMatMulFloatOffsetsReLU", names);
        Assert.DoesNotContain("TensorEmbeddingLookupFromFloatIndices", names);
        Assert.Single(names, n => n == "GroupedMatMulFloatOffsets");
    }

    // The fused node trains like the unfused ops: a compiled plan over gather -> grouped matmul -> ReLU -> grouped
    // matmul matches eager loss and every gradient - the table's (scattered back through the gather), w1's (from the
    // gathered rows in place) and w2's - for three routings through one plan.
    [SkippableTheory]
    [InlineData("cpu")]
    [InlineData("gpu")]
    public void CompiledTrainingPlan_FusedGatherGroupedMatMulReLU_MatchesEager(string engineName)
    {
        var engine = TryEngine(engineName, out var skip);
        Skip.If(engine is null, skip);
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {
            const int rows = 24, d = 70, f = 66, g = 4, m = 48;
            var x = Ref.Random(31, rows, d);
            var w1 = Ref.Random(32, g, d, f);
            var w2 = Ref.Random(33, g, f, d);
            var idx = new Tensor<float>(new[] { m });
            var offsets = new Tensor<float>(new[] { g });
            var parameters = new[] { x, w1, w2 };
            var routings = new[] { new[] { 12, 24, 36, 48 }, new[] { 0, 40, 40, 44 }, new[] { 5, 6, 30, 47 } };
            void Route(int r)
            {
                var rng = new Random(100 + r);
                var span = idx.AsWritableSpan();
                for (int i = 0; i < m; i++) span[i] = rng.Next(rows);
                var o = offsets.AsWritableSpan();
                for (int i = 0; i < g; i++) o[i] = routings[r][i];
                idx.MarkModified(); offsets.MarkModified();
            }
            Tensor<float> Loss()
            {
                var h = engine.ReLU(engine.TensorGroupedMatMulFromFloatOffsets(engine.TensorEmbeddingLookupFromFloatIndices(x, idx), w1, offsets));
                var y = engine.TensorGroupedMatMulFromFloatOffsets(h, w2, offsets);
                return engine.Reshape(engine.ReduceSum(engine.TensorMultiply(y, y), null), new[] { 1 });
            }
            (double Loss, float[][] Grads) Eager(int r)
            {
                Route(r);
                using var tape = new GradientTape<float>();
                var loss = Loss();
                var grads = tape.ComputeGradients(loss, parameters);
                return (loss[0], parameters.Select(p => grads[p].ToArray()).ToArray());
            }
            var expected = Enumerable.Range(0, routings.Length).Select(Eager).ToArray();

            Route(0);
            using var cache = new CompiledModelCache<float>();
            var plan = cache.GetOrCompileTraining(new[] { rows, d, f, g, m }, Loss, parameters);
            for (int step = 0; step < routings.Length; step++)
            {
                Route(step);
                double loss = plan.Step()[0];
                Assert.True(Math.Abs(loss - expected[step].Loss) <= 1e-3 * Math.Max(1, Math.Abs(expected[step].Loss)),
                    $"step {step}: plan loss {loss}, eager {expected[step].Loss}");
                for (int p = 0; p < parameters.Length; p++)
                {
                    var grad = plan.Gradients[p].ToArray();
                    double scale = expected[step].Grads[p].Max(v => Math.Abs(v));
                    for (int i = 0; i < grad.Length; i++)
                        Assert.True(Math.Abs(grad[i] - expected[step].Grads[p][i]) <= 1e-3 * Math.Max(1, scale),
                            $"step {step}: grad {p}[{i}] plan {grad[i]}, eager {expected[step].Grads[p][i]}");
                }
            }
            Assert.DoesNotContain(GpuLaunchProbe.Fallbacks, fb => fb.Contains("GatherAct") || fb.Contains("GatherFloatOffsets"));
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            if (engine is IDisposable disposable && engineName != "cpu") disposable.Dispose();
        }
    }
}
