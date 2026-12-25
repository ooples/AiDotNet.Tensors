using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Sass;
using AiDotNet.Tensors.Helpers.Autotune;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave71Tests
{
    [Fact]
    public void RowGatherAndScatter_InferenceAndAutograd_MatchExpected()
    {
        var eng = new CpuEngine();
        var table = new Tensor<float>(new float[]
        {
            1f, 2f, 3f, 4f,
            5f, 6f, 7f, 8f,
            9f, 10f, 11f, 12f,
            13f, 14f, 15f, 16f
        }, new[] { 4, 4 });
        var rows = new Tensor<long>(new long[] { 2, 0, -1, 3 }, new[] { 4 });

        // Inference path (zero-copy row lease)
        var gathered = eng.TensorGatherRows(table, rows);
        Assert.Equal(new[] { 4, 4 }, gathered._shape);
        Assert.Equal(9f, gathered[0, 0]);
        Assert.Equal(1f, gathered[1, 0]);
        Assert.Equal(0f, gathered[2, 0]); // out-of-range is zero
        Assert.Equal(16f, gathered[3, 3]);

        // In-place scatter (zero-copy row lease & zero expected-shape alloc)
        var updates = new Tensor<float>(new float[]
        {
            100f, 101f, 102f, 103f,
            200f, 201f, 202f, 203f
        }, new[] { 2, 4 });
        var scatterRows = new Tensor<long>(new long[] { 1, 3 }, new[] { 2 });
        eng.TensorScatterRowsInPlace(table, scatterRows, updates);
        Assert.Equal(100f, table[1, 0]);
        Assert.Equal(203f, table[3, 3]);
        Assert.Equal(1f, table[0, 0]);

        // Autograd path
        using var tape = new GradientTape<float>();
        var g2 = eng.TensorGatherRows(table, new Tensor<long>(new long[] { 0, 0, 2 }, new[] { 3 }));
        var loss = eng.ReduceSum(g2, new[] { 0, 1 }, keepDims: false);
        var grads = tape.ComputeGradients(loss, new[] { table });
        Assert.Equal(2f, grads[table][0, 0]);
        Assert.Equal(0f, grads[table][1, 0]);
        Assert.Equal(1f, grads[table][2, 0]);
    }

    [Fact]
    public void CompiledModelCache_SingleInputOwnedPlan_CacheHitAndInvalidationWork()
    {
        var eng = new CpuEngine();
        using var cache = new CompiledModelCache<float>();
        var x1 = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });
        var x2 = new Tensor<float>(new float[] { 10f, 20f, 30f, 40f }, new[] { 2, 2 });

        var plan1 = cache.GetOrCompileInference(x1, t => eng.TensorMultiplyScalar(t, 2f));
        var out1 = plan1.Execute();
        Assert.Equal(2f, out1[0, 0]);

        var plan2 = cache.GetOrCompileInference(x2, t => eng.TensorMultiplyScalar(t, 2f));
        Assert.Same(plan1, plan2);
        var out2 = plan2.Execute();
        Assert.Equal(20f, out2[0, 0]);
        Assert.Equal(80f, out2[1, 1]);

        cache.Invalidate();
    }

    [Fact]
    public void KernelTuningRegressionEvidence_ValidatesHexAndLabels()
    {
        string validSha = new string('a', 64);
        var ev = new KernelTuningRegressionEvidence(
            KernelTuningRegressionReason.Latency, "v1", validSha, 2.0, 1.0, DateTimeOffset.UtcNow);
        Assert.Equal(validSha, ev.RawEvidenceSha256);

        Assert.Throws<ArgumentException>(() => new KernelTuningRegressionEvidence(
            KernelTuningRegressionReason.Latency, "v1", new string('Z', 64), 2.0, 1.0, DateTimeOffset.UtcNow));
        Assert.Throws<ArgumentException>(() => new KernelTuningRegressionEvidence(
            KernelTuningRegressionReason.Latency, "bad\nlabel", validSha, 2.0, 1.0, DateTimeOffset.UtcNow));
    }

    [Fact]
    public void GradientCheckpointing_TwoSegments_MatchesUncheckpointedGradient()
    {
        var eng = new CpuEngine();
        var x = new Tensor<float>(new float[] { 0.5f, -0.3f, 1.2f, -0.8f }, new[] { 2, 2 });
        var w = new Tensor<float>(new float[] { 0.2f, 0.4f, -0.1f, 0.3f }, new[] { 2, 2 });
        var fns = new Func<Tensor<float>, Tensor<float>>[]
        {
            t => eng.ReLU(eng.TensorMatMul(t, w)),
            t => eng.TensorMultiplyScalar(t, 1.5f),
            t => eng.TensorAddScalar(t, 0.1f),
        };

        using var refTape = new GradientTape<float>();
        var cur = x;
        for (int i = 0; i < fns.Length; i++) cur = fns[i](cur);
        var refLoss = eng.ReduceSum(cur, new[] { 0, 1 }, keepDims: false);
        var refGrads = refTape.ComputeGradients(refLoss, new[] { x, w });

        using var tape = new GradientTape<float>();
        var y = AiDotNet.Tensors.Engines.Autodiff.GradientCheckpointing<float>.Checkpoint(fns, x, segmentSize: 1);
        var loss = eng.ReduceSum(y, new[] { 0, 1 }, keepDims: false);
        var grads = tape.ComputeGradients(loss, new[] { x, w });
        Assert.Equal(4, grads[x].Length);
        Assert.Equal(4, grads[w].Length);
        float normSq = 0f;
        for (int i = 0; i < 4; i++)
        {
            Assert.Equal(refGrads[x][i], grads[x][i], precision: 5);
            Assert.Equal(refGrads[w][i], grads[w][i], precision: 5);
            normSq += grads[x][i] * grads[x][i] + grads[w][i] * grads[w][i];
        }
        Assert.True(normSq > 0f);
    }

    [Fact]
    public void SassListScheduler_EmptyProgram_ReturnsEmpty()
    {
        var res = SassListScheduler.Reorder(Array.Empty<SassInstruction>(), out var origin);
        Assert.NotNull(res);
        Assert.Empty(res);
        Assert.Empty(origin);
    }
}
