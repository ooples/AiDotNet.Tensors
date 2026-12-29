using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// Issue #2004: element-wise gradient value clipping (<see cref="ICompiledTrainingPlan{T}.SetMaxGradValue"/>)
/// matching PyTorch's <c>torch.nn.utils.clip_grad_value_(params, clip_value)</c>.
/// </summary>
public class GradValueClipCompiledTests
{
    private const double Lr = 0.1;
    private const double ClipValue = 0.5;
    private const int Steps = 6;
    private static readonly double[] Init = { 3.0, -2.5, 0.1, -0.05, 1.4, -0.8, 0.2, -4.0, 0.25 };

    // f(w) = sum(w^2) => grad = 2*w. Element-wise clamp to [-clip, +clip], then SGD w -= lr * g.
    private static double[] ReferenceSgd(double clipValue)
    {
        var w = (double[])Init.Clone();
        for (int s = 0; s < Steps; s++)
        {
            for (int i = 0; i < w.Length; i++)
            {
                double g = 2.0 * w[i];
                if (clipValue > 0.0)
                {
                    if (g > clipValue) g = clipValue;
                    else if (g < -clipValue) g = -clipValue;
                }
                w[i] -= Lr * g;
            }
        }
        return w;
    }

    [Fact]
    public void Float_SetMaxGradValue_MatchesEagerElementWiseClip()
    {
        var engine = new CpuEngine();
        var initF = Array.ConvertAll(Init, x => (float)x);
        var weight = new Tensor<float>(initF, new[] { initF.Length });
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(weight, weight), null);
            plan = scope.CompileTraining(new[] { weight });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.SGD, (float)Lr);
            plan.SetMaxGradValue(ClipValue);
            for (int s = 0; s < Steps; s++) plan.Step();
        }

        var expected = ReferenceSgd(ClipValue);
        var actual = weight.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(actual[i] - expected[i]) < 1e-5, $"index {i}: expected {expected[i]}, actual {actual[i]}");
    }

    [Fact]
    public void Double_SetMaxGradValue_MatchesEagerElementWiseClip()
    {
        var engine = new CpuEngine();
        var weight = new Tensor<double>((double[])Init.Clone(), new[] { Init.Length });
        ICompiledTrainingPlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(weight, weight), null);
            plan = scope.CompileTraining(new[] { weight });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.SGD, Lr);
            plan.SetMaxGradValue(ClipValue);
            for (int s = 0; s < Steps; s++) plan.Step();
        }

        var expected = ReferenceSgd(ClipValue);
        var actual = weight.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(actual[i] - expected[i]) < 1e-13, $"index {i}: expected {expected[i]}, actual {actual[i]}");
    }

    [Fact]
    public void SetMaxGradValue_Zero_DisablesClipping()
    {
        var engine = new CpuEngine();
        var weight = new Tensor<double>((double[])Init.Clone(), new[] { Init.Length });
        ICompiledTrainingPlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(weight, weight), null);
            plan = scope.CompileTraining(new[] { weight });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.SGD, Lr);
            plan.SetMaxGradValue(ClipValue);
            plan.SetMaxGradValue(0.0);
            for (int s = 0; s < Steps; s++) plan.Step();
        }

        var expected = ReferenceSgd(0.0);
        var actual = weight.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(actual[i] - expected[i]) < 1e-13);
    }

    [Fact]
    public void CheckpointRoundtrip_And_ContinueOptimizerFrom_PreserveMaxGradValue()
    {
        var engine = new CpuEngine();
        var expected = ReferenceSgd(ClipValue);

        var weight = new Tensor<double>((double[])Init.Clone(), new[] { Init.Length });
        byte[]? exported;
        ICompiledTrainingPlan<double> planA;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(weight, weight), null);
            planA = scope.CompileTraining(new[] { weight });
        }
        using (planA)
        {
            planA.ConfigureOptimizer(OptimizerType.SGD, Lr);
            planA.SetMaxGradValue(ClipValue);
            for (int s = 0; s < 2; s++) planA.Step();

            // ContinueOptimizerFrom must carry _maxGradValue across shape switches.
            ICompiledTrainingPlan<double> planB;
            using (var scope = GraphMode.Enable())
            {
                engine.ReduceSum(engine.TensorMultiply(weight, weight), null);
                planB = scope.CompileTraining(new[] { weight });
            }
            using (planB)
            {
                planB.ContinueOptimizerFrom(planA);
                for (int s = 2; s < 4; s++) planB.Step();
                exported = planB.ExportOptimizerState();
            }
        }
        Assert.NotNull(exported);

        ICompiledTrainingPlan<double> planC;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(weight, weight), null);
            planC = scope.CompileTraining(new[] { weight });
        }
        using (planC)
        {
            if (exported is not null) planC.ImportOptimizerState(exported);
            for (int s = 4; s < Steps; s++) planC.Step();
        }

        var actual = weight.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(actual[i] - expected[i]) < 1e-13, $"index {i}: expected {expected[i]}, actual {actual[i]}");
    }

    [Theory]
    [InlineData(-0.1)]
    [InlineData(double.NaN)]
    [InlineData(double.PositiveInfinity)]
    [InlineData(double.NegativeInfinity)]
    public void SetMaxGradValue_RejectsInvalidThresholds(double badValue)
    {
        var engine = new CpuEngine();
        var weight = new Tensor<float>(new[] { 1f, 2f }, new[] { 2 });
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(weight, weight), null);
            plan = scope.CompileTraining(new[] { weight });
        }
        using (plan)
        {
            Assert.Throws<ArgumentOutOfRangeException>(() => plan.SetMaxGradValue(badValue));
        }
    }
}
