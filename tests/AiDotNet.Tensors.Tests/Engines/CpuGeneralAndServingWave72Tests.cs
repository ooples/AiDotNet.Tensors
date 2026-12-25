using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public sealed class CpuGeneralAndServingWave72Tests
{
    [Fact]
    public void CpuEngine_InPlaceFastPaths_ZeroCopyAndFillDiagonalMatchExpected()
    {
        var eng = new CpuEngine();
        var t = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f }, new[] { 3, 3 });
        eng.TensorZeroInPlace(t);
        for (int i = 0; i < 9; i++) Assert.Equal(0f, t.AsSpan()[i]);

        var src = new Tensor<float>(new float[] { 10f, 20f, 30f, 40f, 50f, 60f, 70f, 80f, 90f }, new[] { 3, 3 });
        eng.TensorCopyInPlace(t, src);
        for (int i = 0; i < 9; i++) Assert.Equal((i + 1) * 10f, t.AsSpan()[i]);

        eng.TensorFillDiagonalInPlace(t, -1f);
        Assert.Equal(-1f, t[0, 0]);
        Assert.Equal(-1f, t[1, 1]);
        Assert.Equal(-1f, t[2, 2]);
        Assert.Equal(20f, t[0, 1]);

        // Also verify recorded tape path still works for TensorZeroInPlace
        using var tape = new GradientTape<float>(new GradientTapeOptions { RecordInPlace = true });
        var x = new Tensor<float>(new float[] { 2f, 3f }, new[] { 2 });
        var y = eng.TensorMultiplyScalar(x, 2f);
        eng.TensorZeroInPlace(y);
        Assert.Equal(0f, y.AsSpan()[0]);
    }

    [Fact]
    public void CompiledTrainingPlan_LossScalingOnHost_UnscalesAndDetectsNonFinite()
    {
        var eng = new CpuEngine();
        var w = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f, 10f }, new[] { 10 });
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.Enable())
        {
            var prod = eng.TensorMultiply(w, w);
            eng.ReduceSum(prod, new[] { 0 }, keepDims: false);
            plan = scope.CompileTraining(new[] { w });
        }

        using (plan)
        {
            var ls = (ICompiledTrainingPlanLossScaling)plan;
            ls.ConfigureLossScaling(new LossScalingOptions
            {
                InitialScale = 16f,
                Dynamic = true,
                GrowthInterval = 2,
                GrowthFactor = 2f,
                BackoffFactor = 0.5f,
                MinScale = 1f,
                MaxScale = 1024f,
            });
            plan.Step();
            var state = ls.ReadLossScaleState();
            Assert.NotNull(state);
            Assert.Equal(16f, state.Value.Scale);
            Assert.Equal(0, state.Value.OverflowSteps);
            // d/dw sum(w^2) = 2*w (unscaled)
            var gSpan = plan.Gradients[0].AsSpan();
            for (int i = 0; i < 10; i++)
                Assert.Equal(2f * (i + 1), gSpan[i], precision: 4);
        }
    }

    [Fact]
    public void LazyNode_GetInputNodes_FastPathReturnsExpectedPredecessors()
    {
        var a = new Tensor<float>(new[] { 4 });
        var b = new Tensor<float>(new[] { 4 });
        var c = new Tensor<float>(new[] { 4 });
        var n0 = new LazyNode<float>(LazyNodeType.ReLU, "ReLU", a, b, (_, _) => { });
        b.LazySource = n0;
        var n1 = new LazyNode<float>(LazyNodeType.Sigmoid, "Sigmoid", b, c, (_, _) => { });
        n0.RecordOrder = 1;
        n1.RecordOrder = 2;

        Assert.Empty(n0.GetInputNodes());
        var inputs = n1.GetInputNodes();
        Assert.Single(inputs);
        Assert.Same(n0, inputs[0]);
    }

    [Fact]
    public void OptimizerBase_SgdWithWeightDecay_MatchesExpectedUpdate()
    {
        var p = new float[] { 1f, 2f, 3f, 4f, 5f, 6f, 7f, 8f, 9f };
        var g = new float[] { 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f };
        var opt = new SgdOptimizer();
        var grp = opt.AddParamGroup(new Dictionary<string, double> { ["lr"] = 0.1, ["weight_decay"] = 0.01 });
        grp.AddParameter(p, g);
        opt.Step();
        // p_new = p - 0.1 * (0.5 + 0.01 * p)
        Assert.Equal(1f - 0.1f * (0.5f + 0.01f * 1f), p[0], precision: 5);
        Assert.Equal(9f - 0.1f * (0.5f + 0.01f * 9f), p[8], precision: 5);
    }
}
