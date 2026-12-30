using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// Issue #2005: TensorFlow 1's <c>RMSPropOptimizer</c> in <see cref="CompiledTrainingPlan{T}"/> —
/// <see cref="FusedOptimizerExtras.InitialMeanSquare"/>, <see cref="FusedOptimizerExtras.EpsilonInsideRoot"/>,
/// and <see cref="FusedOptimizerExtras.Momentum"/> + <see cref="FusedOptimizerExtras.VelocityIncludesLearningRate"/>.
/// </summary>
public class TensorFlowRmspropCompiledTests
{
    private const float Decay = 0.9f;
    private const float Momentum = 0.9f;
    private const float Eps = 1e-3f;
    private const int Steps = 10;
    private static readonly float[] Init = { 0.9f, -0.4f, 1.7f, -2.3f, 0.05f, 0.6f, -1.1f, 0.3f, 2.2f, -0.7f, 0.45f };

    private static LrSchedule Schedule() => LrSchedule.Exponential(0.05, 0.85);

    // f(w) = sum(w^2) => grad = 2*w.
    private static double[] Reference(
        float initialMeanSquare,
        bool epsilonInsideRoot,
        float momentum,
        bool lrInVelocity,
        float weightDecay = 0f,
        double[]? start = null)
    {
        var schedule = Schedule();
        var w = start is not null ? (double[])start.Clone() : Array.ConvertAll(Init, x => (double)x);
        var v = new double[w.Length];
        var m = new double[w.Length];
        for (int i = 0; i < v.Length; i++) v[i] = initialMeanSquare;

        for (int k = 1; k <= Steps; k++)
        {
            double lr = schedule.GetLr(k);
            for (int i = 0; i < w.Length; i++)
            {
                double g = 2.0 * w[i] + weightDecay * w[i];
                v[i] = Decay * v[i] + (1.0 - Decay) * g * g;
                double denom = epsilonInsideRoot ? Math.Sqrt(v[i] + Eps) : (Math.Sqrt(v[i]) + Eps);
                if (momentum == 0f)
                {
                    w[i] -= lr * g / denom;
                }
                else if (lrInVelocity)
                {
                    m[i] = momentum * m[i] + (lr * g) / denom;
                    w[i] -= m[i];
                }
                else
                {
                    m[i] = momentum * m[i] + g / denom;
                    w[i] -= lr * m[i];
                }
            }
        }
        return w;
    }

    private static float[] RunFloat(FusedOptimizerExtras extras, float weightDecay = 0f)
    {
        var engine = new CpuEngine();
        var weight = new Tensor<float>((float[])Init.Clone(), new[] { Init.Length });
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(weight, weight), null);
            plan = scope.CompileTraining(new[] { weight });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.RMSprop, Schedule(), 0f, Decay, Eps, weightDecay, extras);
            for (int k = 0; k < Steps; k++) plan.Step();
        }
        return weight.ToArray();
    }

    private static double[] RunDouble(FusedOptimizerExtras extras, double weightDecay = 0.0)
    {
        var engine = new CpuEngine();
        var initD = Array.ConvertAll(Init, x => (double)x);
        var weight = new Tensor<double>(initD, new[] { initD.Length });
        ICompiledTrainingPlan<double> plan;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(weight, weight), null);
            plan = scope.CompileTraining(new[] { weight });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.RMSprop, Schedule(), 0.0, Decay, Eps, weightDecay, extras);
            for (int k = 0; k < Steps; k++) plan.Step();
        }
        return weight.ToArray();
    }

    private static double MaxAbs(float[] actual, double[] expected)
    {
        double max = 0.0;
        for (int i = 0; i < actual.Length; i++) max = Math.Max(max, Math.Abs(actual[i] - expected[i]));
        return max;
    }

    private static double MaxAbs(double[] actual, double[] expected)
    {
        double max = 0.0;
        for (int i = 0; i < actual.Length; i++) max = Math.Max(max, Math.Abs(actual[i] - expected[i]));
        return max;
    }

    [Fact]
    public void Float_TensorFlowRmsprop_MatchesReferenceFormula()
    {
        var extras = new FusedOptimizerExtras
        {
            InitialMeanSquare = 1f,
            EpsilonInsideRoot = true,
            Momentum = Momentum,
            VelocityIncludesLearningRate = true,
        };
        var actual = RunFloat(extras, weightDecay: 1e-4f);
        var expected = Reference(1f, true, Momentum, true, weightDecay: 1e-4f);
        double err = MaxAbs(actual, expected);
        Assert.True(err < 1e-5, $"TF RMSProp float max |diff| = {err:E3}");
    }

    [Fact]
    public void Double_TensorFlowRmsprop_MatchesReferenceBitTightly()
    {
        var extras = new FusedOptimizerExtras
        {
            InitialMeanSquare = 1f,
            EpsilonInsideRoot = true,
            Momentum = Momentum,
            VelocityIncludesLearningRate = true,
        };
        var actual = RunDouble(extras, weightDecay: 1e-4);
        var expected = Reference(1f, true, Momentum, true, weightDecay: 1e-4f);
        double err = MaxAbs(actual, expected);
        Assert.True(err < 1e-12, $"TF RMSProp double max |diff| = {err:E3}");
    }

    [Fact]
    public void PlainPyTorchRmspropDefaults_AreUnchanged()
    {
        var defaults = new FusedOptimizerExtras();
        Assert.Equal(0f, defaults.InitialMeanSquare);
        Assert.False(defaults.EpsilonInsideRoot);

        var actualFloat = RunFloat(defaults);
        var expected = Reference(0f, false, 0f, false);
        Assert.True(MaxAbs(actualFloat, expected) < 1e-5);

        var actualDouble = RunDouble(defaults);
        Assert.True(MaxAbs(actualDouble, expected) < 1e-12);
    }

    [Fact]
    public void PyTorchMomentumRmsprop_WithoutLrInVelocity_MatchesReference()
    {
        var extras = new FusedOptimizerExtras
        {
            InitialMeanSquare = 0f,
            EpsilonInsideRoot = false,
            Momentum = Momentum,
            VelocityIncludesLearningRate = false,
        };
        var actual = RunDouble(extras);
        var expected = Reference(0f, false, Momentum, false);
        Assert.True(MaxAbs(actual, expected) < 1e-12);
    }

    [Fact]
    public void TensorFlowRmsprop_DiffersMeaningfullyFromPlainPyTorchRmsprop()
    {
        var tf = Reference(1f, true, Momentum, true);
        var pt = Reference(0f, false, 0f, false);
        Assert.True(MaxAbs(tf, pt) > 0.1, "TF RMSProp and plain RMSProp must produce distinct trajectories.");
    }

    [Fact]
    public void CheckpointRoundtrip_PreservesTensorFlowRmspropExtrasAndVelocity()
    {
        var engine = new CpuEngine();
        var initD = Array.ConvertAll(Init, x => (double)x);
        var extras = new FusedOptimizerExtras
        {
            InitialMeanSquare = 1f,
            EpsilonInsideRoot = true,
            Momentum = Momentum,
            VelocityIncludesLearningRate = true,
        };

        var fullWeight = new Tensor<double>((double[])initD.Clone(), new[] { initD.Length });
        ICompiledTrainingPlan<double> fullPlan;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(fullWeight, fullWeight), null);
            fullPlan = scope.CompileTraining(new[] { fullWeight });
        }
        using (fullPlan)
        {
            fullPlan.ConfigureOptimizer(OptimizerType.RMSprop, Schedule(), 0.0, Decay, Eps, 0.0, extras);
            for (int k = 0; k < Steps; k++) fullPlan.Step();
        }

        var splitWeight = new Tensor<double>((double[])initD.Clone(), new[] { initD.Length });
        byte[]? exported;
        ICompiledTrainingPlan<double> firstHalf;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(splitWeight, splitWeight), null);
            firstHalf = scope.CompileTraining(new[] { splitWeight });
        }
        using (firstHalf)
        {
            firstHalf.ConfigureOptimizer(OptimizerType.RMSprop, Schedule(), 0.0, Decay, Eps, 0.0, extras);
            for (int k = 0; k < Steps / 2; k++) firstHalf.Step();
            exported = firstHalf.ExportOptimizerState();
        }
        Assert.NotNull(exported);

        ICompiledTrainingPlan<double> secondHalf;
        using (var scope = GraphMode.Enable())
        {
            engine.ReduceSum(engine.TensorMultiply(splitWeight, splitWeight), null);
            secondHalf = scope.CompileTraining(new[] { splitWeight });
        }
        using (secondHalf)
        {
            if (exported is not null) secondHalf.ImportOptimizerState(exported);
            for (int k = Steps / 2; k < Steps; k++) secondHalf.Step();
        }

        Assert.True(MaxAbs(splitWeight.ToArray(), fullWeight.ToArray()) < 1e-13);
    }

    [Theory]
    [InlineData(-0.1f)]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(float.NegativeInfinity)]
    public void Validate_RejectsInvalidInitialMeanSquare(float badValue)
    {
        var extras = new FusedOptimizerExtras { InitialMeanSquare = badValue };
        Assert.Throws<ArgumentOutOfRangeException>(() => extras.Validate());
    }

    [Theory]
    [InlineData(-0.1f)]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(float.NegativeInfinity)]
    public void Validate_RejectsInvalidMomentum(float badValue)
    {
        var extras = new FusedOptimizerExtras { Momentum = badValue };
        Assert.Throws<ArgumentOutOfRangeException>(() => extras.Validate());
    }

    [Fact]
    public void EffectiveRmspropMomentum_IsZeroWhenVelocityIncludesLrWithoutExplicitMomentum()
    {
        var legacyLike = new FusedOptimizerExtras { VelocityIncludesLearningRate = true };
        Assert.Equal(0f, legacyLike.EffectiveRmspropMomentum);

        var explicitMomentum = new FusedOptimizerExtras { VelocityIncludesLearningRate = true, Momentum = 0.9f };
        Assert.Equal(0.9f, explicitMomentum.EffectiveRmspropMomentum);
    }

    [Fact]
    public unsafe void RmspropUpdateSimd_LargeGradientDoesNotOverflowSimdVsScalar()
    {
        // 9 elements exercises both AVX2 8-wide lane and scalar tail with identical (1 - rho) * g * g ordering.
        const int n = 9;
        float[] param = new float[n];
        float[] grad = new float[n];
        float[] v = new float[n];
        float[] m = new float[n];
        for (int i = 0; i < n; i++)
        {
            param[i] = 1f;
            grad[i] = MathF.Pow(2f, 64f);
            v[i] = 1f;
        }

        fixed (float* pP = param, pG = grad, pV = v, pM = m)
        {
            FusedOptimizer.RMSpropUpdateSimd(
                pP, pG, pV, pM, n,
                lr: 1e-3f, rho: 0.5f, eps: 1e-8f, momentum: 0.9f,
                epsilonInsideRoot: true, velocityIncludesLearningRate: true);
        }

        Assert.False(float.IsInfinity(v[0]), "SIMD lane should not overflow (1 - rho) * g * g");
        Assert.Equal(v[8], v[0]);
        Assert.Equal(param[8], param[0]);
    }
}
