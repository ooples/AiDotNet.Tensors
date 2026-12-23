// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.IO;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Compilation.Serialization;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.Engines.DirectGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// The clip of each gradient on its own (<see cref="ICompiledTrainingPlanGradientClip"/>). The loss is the sum of
/// <c>w * c</c> over the weights, so each gradient is exactly its <c>c</c>, and one SGD step at rate 1 from zero leaves
/// every weight at minus its clipped gradient.
/// </summary>
[Collection("VulkanGlobalState")]
public sealed class CompiledPlanGradientClipTests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;

    public CompiledPlanGradientClipTests(DirectGpuTensorEngineTestFixture fixture) => _fixture = fixture;

    // Norms 5, 0, 0.5 and one past two 4096-element chunks. The last weight is used twice, so its gradient is the sum.
    private static double[][] Gradients() => new[]
    {
        new[] { 3.0, -4.0 },
        new[] { 0.0, 0.0, 0.0 },
        new[] { 0.3, 0.4 },
        Enumerable.Range(0, 9001).Select(i => Math.Sin(i) * 0.25).ToArray(),
        new[] { 6.0, -8.0, 0.5 },
    };

    private static double[][] Step<T>(IEngine engine, bool onGpu, double[][] gradients, GradientClipKind kind, double limit,
        double globalNorm = 0, Action<ICompiledTrainingPlan<T>>? afterStep = null,
        float lossScale = 0)
    {
        static T From(double v) => (T)Convert.ChangeType(v, typeof(T));
        static Tensor<T> Vector(IEnumerable<double> values) { var v = values.Select(From).ToArray(); return new Tensor<T>(new[] { v.Length }, new Vector<T>(v)); }
        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = engine;
        try
        {
            var weights = gradients.Select(g => Vector(g.Select(_ => 0.0))).ToArray();
            if (onGpu) foreach (var w in weights) w.Gpu();
            var factors = gradients.Select(Vector).ToArray();
            int shared = weights.Length - 1;
            var half = Vector(gradients[shared].Select(v => v / 2));
            ICompiledTrainingPlan<T> plan;
            using (var scope = GraphMode.Enable())
            {
                var loss = engine.ReduceSum(engine.TensorMultiply(weights[shared], half), null);
                loss = engine.TensorAdd(loss, engine.ReduceSum(engine.TensorMultiply(weights[shared], half), null));
                for (int i = 0; i < shared; i++)
                    loss = engine.TensorAdd(loss, engine.ReduceSum(engine.TensorMultiply(weights[i], factors[i]), null));
                plan = scope.CompileTraining(weights);
            }
            using (plan)
            {
                plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 1.0f);
                plan.SetMaxGradNorm(globalNorm);
                ((ICompiledTrainingPlanGradientClip)plan).SetGradientClip(kind, limit);
                if (lossScale > 0)
                    ((ICompiledTrainingPlanLossScaling)plan).ConfigureLossScaling(new LossScalingOptions { InitialScale = lossScale });
                plan.Step();
                var result = weights.Select(w => w.ToArray().Select(v => -Convert.ToDouble(v)).ToArray()).ToArray();
                afterStep?.Invoke(plan);
                return result;
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
        }
    }

    private static double[] Expected(double[] gradient, GradientClipKind kind, double limit) => kind switch
    {
        GradientClipKind.Value => gradient.Select(v => Math.Max(-limit, Math.Min(limit, v))).ToArray(),
        GradientClipKind.NormPerTensor => gradient.Select(v => v * limit / Math.Max(Math.Sqrt(gradient.Sum(x => x * x)), limit)).ToArray(),
        _ => gradient,
    };

    private static void AssertClose(double[][] expected, double[][] actual, double tolerance)
    {
        for (int p = 0; p < expected.Length; p++)
            for (int i = 0; i < expected[p].Length; i++)
                Assert.True(Math.Abs(expected[p][i] - actual[p][i]) <= tolerance * Math.Max(1, Math.Abs(expected[p][i])),
                    $"gradient {p}[{i}]: expected {expected[p][i]:R}, got {actual[p][i]:R}");
    }

    [SkippableTheory]
    [InlineData(false, GradientClipKind.NormPerTensor)]
    [InlineData(false, GradientClipKind.Value)]
    [InlineData(true, GradientClipKind.NormPerTensor)]
    [InlineData(true, GradientClipKind.Value)]
    public void EveryGradient_IsClippedOnItsOwn(bool onGpu, GradientClipKind kind)
    {
        Skip.If(onGpu && !_fixture.IsAvailable, "No GPU device.");
        IEngine engine = onGpu ? _fixture.Engine! : new CpuEngine();
        var gradients = Gradients();
        AssertClose(gradients.Select(g => Expected(g, kind, 1.0)).ToArray(), Step<float>(engine, onGpu, gradients, kind, 1.0), 2e-6);
    }

    [Theory]
    [InlineData(GradientClipKind.NormPerTensor)]
    [InlineData(GradientClipKind.Value)]
    public void DoubleGradients_AreClippedInDouble(GradientClipKind kind)
    {
        var gradients = Gradients();
        AssertClose(gradients.Select(g => Expected(g, kind, 1.0)).ToArray(), Step<double>(new CpuEngine(), false, gradients, kind, 1.0), 1e-14);
    }

    [Fact]
    public void ADoubleNorm_WhoseSquareOverflows_IsStillMeasured()
    {
        var gradients = new[] { new[] { 3e200, -4e200 }, new[] { 0.5 } };
        var clipped = Step<double>(new CpuEngine(), false, gradients, GradientClipKind.NormPerTensor, 1.0);
        AssertClose(new[] { new[] { 0.6, -0.8 }, new[] { 0.5 } }, clipped, 1e-14);
    }

    [SkippableTheory]
    [InlineData(false, GradientClipKind.NormPerTensor)]
    [InlineData(false, GradientClipKind.Value)]
    [InlineData(true, GradientClipKind.NormPerTensor)]
    [InlineData(true, GradientClipKind.Value)]
    public void ALimitThatIsNotReached_ChangesNoBit(bool onGpu, GradientClipKind kind)
    {
        Skip.If(onGpu && !_fixture.IsAvailable, "No GPU device.");
        IEngine engine = onGpu ? _fixture.Engine! : new CpuEngine();
        var plain = Step<float>(engine, onGpu, Gradients(), GradientClipKind.None, 0);
        Assert.Equal(plain, Step<float>(engine, onGpu, Gradients(), kind, 1000.0));
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheGlobalNormClip_RunsFirst(bool onGpu)
    {
        Skip.If(onGpu && !_fixture.IsAvailable, "No GPU device.");
        IEngine engine = onGpu ? _fixture.Engine! : new CpuEngine();
        var gradients = Gradients();
        double scale = 2.0 / (Math.Sqrt(gradients.Sum(g => g.Sum(v => v * v))) + 1e-6);
        var expected = gradients.Select(g => Expected(g.Select(v => v * scale).ToArray(), GradientClipKind.Value, 0.1)).ToArray();
        AssertClose(expected, Step<float>(engine, onGpu, gradients, GradientClipKind.Value, 0.1, globalNorm: 2.0), 2e-6);
    }

    [SkippableTheory]
    [InlineData(false, GradientClipKind.NormPerTensor, double.NaN)]
    [InlineData(false, GradientClipKind.Value, double.PositiveInfinity)]
    [InlineData(true, GradientClipKind.NormPerTensor, double.PositiveInfinity)]
    [InlineData(true, GradientClipKind.Value, double.PositiveInfinity)]
    [InlineData(true, GradientClipKind.Value, double.NaN)]
    public void ANonFiniteGradient_StillSkipsTheStep(bool onGpu, GradientClipKind kind, double bad)
    {
        Skip.If(onGpu && !_fixture.IsAvailable, "No GPU device.");
        IEngine engine = onGpu ? _fixture.Engine! : new CpuEngine();
        var gradients = Gradients();
        gradients[0][1] = bad;
        Assert.All(Step<float>(engine, onGpu, gradients, kind, 1.0), w => Assert.All(w, v => Assert.Equal(0.0, v)));
    }

    [SkippableTheory]
    [InlineData(false, GradientClipKind.NormPerTensor)]
    [InlineData(false, GradientClipKind.Value)]
    [InlineData(true, GradientClipKind.NormPerTensor)]
    [InlineData(true, GradientClipKind.Value)]
    public void WithLossScaling_TheUnscaledGradientsAreClipped_AndAnOverflowSkipsTheStep(bool onGpu, GradientClipKind kind)
    {
        Skip.If(onGpu && !_fixture.IsAvailable, "No GPU device.");
        IEngine engine = onGpu ? _fixture.Engine! : new CpuEngine();
        var gradients = Gradients();
        AssertClose(gradients.Select(g => Expected(g, kind, 1.0)).ToArray(),
            Step<float>(engine, onGpu, gradients, kind, 1.0, lossScale: 1024f), 2e-6);

        // 1e38 fits a float and 1024 times it does not: the scaled gradient is infinite, and clipping must not hide that.
        gradients[0][0] = 1e38;
        var overflowed = Step<float>(engine, onGpu, gradients, kind, 1.0, lossScale: 1024f, afterStep: plan =>
        {
            Assert.True(plan.LastStepSkippedNonFiniteGradients);
            Assert.True(((ICompiledTrainingPlanLossScaling)plan).ReadLossScaleState()?.Scale < 1024f, "the loss scale did not back off");
        });
        Assert.All(overflowed, w => Assert.All(w, v => Assert.Equal(0.0, v)));
    }

    [Theory]
    [InlineData(GradientClipKind.None, 0.0)]
    [InlineData(GradientClipKind.NormPerTensor, 0.25)]
    [InlineData(GradientClipKind.Value, 10.0)]
    public void AnOptimizerCheckpoint_KeepsTheClip(GradientClipKind kind, double limit)
    {
        Step<float>(new CpuEngine(), false, Gradients(), kind, limit, afterStep: plan =>
        {
            using var stream = new MemoryStream();
            using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
                FusedOptimizerCheckpointSerializer.Write(writer, ((CompiledTrainingPlan<float>)plan).CaptureFusedOptimizerCheckpoint());
            stream.Position = 0;
            using var reader = new BinaryReader(stream);
            var restored = FusedOptimizerCheckpointSerializer.Read(reader);
            Assert.NotNull(restored);
            Assert.Equal(kind, restored?.GradientClipKind);
            Assert.Equal(limit, restored?.GradientClipLimit);
            Assert.Equal(stream.Length, stream.Position);
        });
    }

    [Fact]
    public void AnInvalidClip_IsRefused()
    {
        Step<float>(new CpuEngine(), false, Gradients(), GradientClipKind.None, 0, afterStep: plan =>
        {
            var clip = (ICompiledTrainingPlanGradientClip)plan;
            foreach (double limit in new[] { 0.0, -1.0, double.NaN, double.PositiveInfinity })
                Assert.Throws<ArgumentOutOfRangeException>(() => clip.SetGradientClip(GradientClipKind.Value, limit));
            Assert.Throws<ArgumentOutOfRangeException>(() => clip.SetGradientClip((GradientClipKind)7, 1.0));
        });
    }
}
