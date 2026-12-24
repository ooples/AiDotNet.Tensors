using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.BlasManaged;
using AiDotNet.Tensors.Engines.Distributed;
using AiDotNet.Tensors.Engines.Profiling;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Pure-CPU parity and regression tests for Wave 76 optimizations:
/// InProcessGroup SIMD ReduceAcross, BlockSizeSweep, BackwardFunctions.ModelOps
/// (CrfForwardBackward &amp; SinusoidalTimeEmbeddingBackward), ShapePolymorphicTemplate,
/// BackwardFunctions.HigherOrder.Spatial, and ProfilerSession.
/// </summary>
public sealed class CpuGeneralAndServingWave76Tests
{
    [Theory]
    [InlineData(ReduceOp.Sum)]
    [InlineData(ReduceOp.Avg)]
    [InlineData(ReduceOp.Min)]
    [InlineData(ReduceOp.Max)]
    [InlineData(ReduceOp.Product)]
    public void InProcessGroup_ReduceAcross_FloatAndDouble_MatchScalarReference(ReduceOp op)
    {
        const int len = 37; // exercises both SIMD vector loop and scalar tail
        var fList = new Tensor<float>[4];
        var dList = new Tensor<double>[4];
        for (int r = 0; r < 4; r++)
        {
            var fa = new float[len];
            var da = new double[len];
            for (int k = 0; k < len; k++)
            {
                double val = (r + 1) * 0.5 + (k % 7) - 2.0;
                fa[k] = (float)val;
                da[k] = val;
            }
            fList[r] = new Tensor<float>(fa, new[] { len });
            dList[r] = new Tensor<double>(da, new[] { len });
        }

        var fRes = InProcessGroup.ReduceAcross(fList, op);
        var dRes = InProcessGroup.ReduceAcross(dList, op);

        for (int k = 0; k < len; k++)
        {
            double expected = dList[0][k];
            for (int r = 1; r < 4; r++)
            {
                double v = dList[r][k];
                expected = op switch
                {
                    ReduceOp.Sum or ReduceOp.Avg => expected + v,
                    ReduceOp.Min => Math.Min(expected, v),
                    ReduceOp.Max => Math.Max(expected, v),
                    ReduceOp.Product => expected * v,
                    _ => expected
                };
            }
            if (op == ReduceOp.Avg) expected /= 4.0;
            Assert.True(Math.Abs(fRes[k] - (float)expected) < 1e-4f, $"float op={op} k={k} got={fRes[k]} exp={expected}");
            Assert.True(Math.Abs(dRes[k] - expected) < 1e-10, $"double op={op} k={k} got={dRes[k]} exp={expected}");
        }
    }

    [Fact]
    public void BlockSizeSweep_Measure_ReturnsValidBlockingForFloatAndDouble()
    {
        var rF = BlockSizeSweep.Measure<float>(32, 32, 32, false, false, 6, 16, 1, isDeterministic: true);
        Assert.True(rF.Mc > 0 && rF.Nc > 0 && rF.Kc > 0);
        Assert.True(rF.MeasuredMs >= 0.0);

        var rD = BlockSizeSweep.Measure<double>(32, 32, 32, false, false, 6, 8, 1, isDeterministic: true);
        Assert.True(rD.Mc > 0 && rD.Nc > 0 && rD.Kc > 0);
        Assert.True(rD.MeasuredMs >= 0.0);
    }

    [Fact]
    public void BackwardFunctions_ModelOps_SinusoidalAndCrfBackward_MatchReference()
    {
        var engine = new CpuEngine();

        // SinusoidalTimeEmbeddingBackward float & double parity
        int batch = 4, dim = 16, half = 8;
        var freq = new double[half];
        for (int i = 0; i < half; i++) freq[i] = Math.Pow(10000.0, -(double)i / half);

        var tF = new Tensor<float>(new float[] { 0.5f, 1.25f, 2.0f, 3.5f }, new[] { batch });
        var gF = new Tensor<float>(new float[batch * dim], new[] { batch, dim });
        for (int i = 0; i < gF.Length; i++) gF[i] = (i % 5 - 2) * 0.25f;

        var gradsF = new Dictionary<Tensor<float>, Tensor<float>>();
        BackwardFunctions<float>.SinusoidalTimeEmbeddingBackward(
            gF, new[] { tF }, gF, new object[] { freq, dim }, engine, gradsF);
        Assert.True(gradsF.TryGetValue(tF, out var dtF));
        for (int b = 0; b < batch; b++)
        {
            double expected = 0;
            for (int i = 0; i < half; i++)
            {
                double angle = tF[b] * freq[i];
                expected += freq[i] * (gF[b * dim + i] * Math.Cos(angle) - gF[b * dim + i + half] * Math.Sin(angle));
            }
            Assert.True(Math.Abs(dtF[b] - (float)expected) < 1e-4f, $"b={b} got={dtF[b]} exp={expected}");
        }

        // CrfForwardBackward via GradientTape<float> on TensorCrfForward
        var emissions = new Tensor<float>(new float[2 * 4 * 3], new[] { 2, 4, 3 });
        var transitions = new Tensor<float>(new float[3 * 3], new[] { 3, 3 });
        for (int i = 0; i < emissions.Length; i++) emissions[i] = (i % 7 - 3) * 0.2f;
        for (int i = 0; i < transitions.Length; i++) transitions[i] = (i % 5 - 2) * 0.1f;

        using var tape = new GradientTape<float>();
        var logZ = engine.TensorCrfForward(emissions, transitions);
        var loss = engine.ReduceSum(logZ, null, keepDims: false);
        var crfGrads = tape.ComputeGradients(loss, new[] { emissions, transitions });
        Assert.True(crfGrads.TryGetValue(emissions, out var gEmit));
        Assert.True(crfGrads.TryGetValue(transitions, out var gTrans));
        Assert.Equal(emissions.Length, gEmit.Length);
        Assert.Equal(transitions.Length, gTrans.Length);
        // Each position's emission marginals must sum to 1.0 (for upstream scale 1.0)
        for (int b = 0; b < 2; b++)
            for (int t = 0; t < 4; t++)
            {
                float sum = 0f;
                for (int k = 0; k < 3; k++) sum += gEmit[(b * 4 + t) * 3 + k];
                Assert.True(Math.Abs(sum - 1f) < 1e-4f, $"b={b} t={t} marginalSum={sum}");
            }
    }

    [Fact]
    public void BackwardFunctions_HigherOrderSpatial_RoIPoolAndSelection_Parity()
    {
        var engine = new CpuEngine();
        var input = new Tensor<float>(new float[1 * 2 * 4 * 4], new[] { 1, 2, 4, 4 });
        for (int i = 0; i < input.Length; i++) input[i] = (i * 13 % 29) - 14f;
        var boxes = new Tensor<float>(new float[] { 0f, 0f, 0f, 3f, 3f }, new[] { 1, 5 });

        var indices = BackwardFunctions<float>.RoIPoolGlobalIndices(input, boxes, 2, 2, 1.0f);
        Assert.Equal(1 * 2 * 2 * 2, indices.Length);
        for (int i = 0; i < indices.Length; i++)
            Assert.True(indices[i] >= 0 && indices[i] < input.Length);

        // Verify TrySelectionBackward (ScatterAddFlat float fast path) under createGraph
        using var tape = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var gradOut = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f }, new[] { 1, 2, 2, 2 });
        var grads = new Dictionary<Tensor<float>, Tensor<float>>();
        // Verify RoIPoolGlobalIndices returns valid indices in each channel
        for (int c = 0; c < 2; c++)
        {
            int idx00 = indices[c * 4 + 0];
            Assert.True(idx00 >= c * 16 && idx00 < (c + 1) * 16);
        }
        bool prevCreateGraph = DifferentiableOps._isBackwardCreateGraph;
        DifferentiableOps._isBackwardCreateGraph = true;
        try
        {
            bool handled = BackwardFunctions<float>.TrySelectionBackward("RoIPool", gradOut, input, indices, engine, grads);
            Assert.True(handled);
            Assert.True(grads.TryGetValue(input, out var gIn));
            Assert.Equal(input.Length, gIn.Length);
            var expected = new float[input.Length];
            for (int i = 0; i < indices.Length; i++) expected[indices[i]] += gradOut[i];
            for (int i = 0; i < input.Length; i++) Assert.Equal(expected[i], gIn[i], precision: 5);
        }
        finally
        {
            DifferentiableOps._isBackwardCreateGraph = prevCreateGraph;
        }
    }

    [Fact]
    public void ProfilerSession_RecordInstant_Reset_And_EmptyEvents_WorkCleanly()
    {
        using var session = new ProfilerSession(new ProfilerOptions { Activities = ProfilerActivities.Cpu });
        Assert.True(session.RecordInstant("op_start", "cpu"));
        Assert.True(session.EventCount >= 2); // metadata + instant
        Assert.True(session.Events.Count >= 2);
        session.Reset();
        Assert.Equal(1, session.EventCount); // metadata prologue replayed
    }
}
