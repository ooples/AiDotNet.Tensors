using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Diagnostics;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The in-place ops called through the CONCRETE <see cref="DirectGpuTensorEngine"/> type, which reaches its public
/// overrides rather than the explicit <c>IEngine</c> implementations: under a tape each must record its derivative,
/// d/dx sum(op_(2x)), exactly as the interface path does. Skipped where no GPU device is present.
/// </summary>
[Collection("VulkanGlobalState")]
public sealed class DirectGpuInPlaceRecordingTests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private static readonly float[] Xs = { -1.5f, -0.25f, 0.5f, 2f };
    private readonly DirectGpuTensorEngineTestFixture _fixture;

    public DirectGpuInPlaceRecordingTests(DirectGpuTensorEngineTestFixture fixture) => _fixture = fixture;

    private DirectGpuTensorEngine Gpu()
    {
        Skip.IfNot(_fixture.IsAvailable && _fixture.Engine is not null, "No GPU device.");
        return _fixture.Engine ?? throw new InvalidOperationException("The fixture reported a device but no engine.");
    }

    private static float[] Gradient(DirectGpuTensorEngine gpu, Action<Tensor<float>> inPlace)
    {
        var x = new Tensor<float>((float[])Xs.Clone(), new[] { Xs.Length });
        using var tape = new GradientTape<float>();
        var y = gpu.TensorMultiplyScalar(x, 2f);
        inPlace(y);
        return tape.ComputeGradients(gpu.ReduceSum(y, null), new[] { x })[x].ToArray();
    }

    private static void AssertGradient(Func<float, float> expected, float[] actual)
    {
        for (int i = 0; i < Xs.Length; i++)
            Assert.True(Math.Abs(expected(Xs[i]) - actual[i]) <= 1e-4f, $"x = {Xs[i]}: expected {expected(Xs[i])}, got {actual[i]}");
    }

    [SkippableFact]
    public void AddInPlace_ThroughTheConcreteEngine_Records()
    {
        var gpu = Gpu();
        AssertGradient(_ => 4f, Gradient(gpu, y => gpu.TensorAddInPlace(y, y)));   // y = 4x
    }

    [SkippableTheory]
    [InlineData("add")]
    [InlineData("self-add")]
    [InlineData("scale")]
    public void TapedInPlace_PreservesResidentHistory(string operation)
    {
        var gpu = Gpu();
        IEngine engine = gpu;
        var x = gpu.UploadToGpu(new Tensor<float>((float[])Xs.Clone(), new[] { Xs.Length }), GpuTensorRole.General);
        using var tape = new GradientTape<float>();
        var y = engine.TensorMultiplyScalar(x, 2f);
        var squareBeforeWrite = engine.TensorMultiply(y, y);

        GpuResidencyScope scope;
        using (scope = GpuResidencyScope.Begin(captureOperations: true))
        {
            switch (operation)
            {
                case "add": engine.TensorAddInPlace(y, x); break;
                case "self-add": gpu.TensorAddInPlace(y, y); break;
                case "scale": engine.TensorMultiplyScalarInPlace(y, 3f); break;
                default: throw new ArgumentOutOfRangeException(nameof(operation));
            }
        }

        // The old square and the mutated value both contribute to the gradient.
        var loss = engine.ReduceSum(engine.TensorAdd(squareBeforeWrite, y), null);
        var gradient = tape.ComputeGradients(loss, new[] { x })[x];
        float coefficient = operation switch { "add" => 3f, "self-add" => 4f, _ => 6f };
        Assert.Equal(Xs.Select(v => coefficient * v), y.ToArray());
        AssertGradient(v => 8f * v + coefficient, gradient.ToArray());
        Assert.True(scope.Uploads + scope.Downloads + scope.Synchronizations == 0,
            $"{operation}: {scope.Uploads} uploads, {scope.Downloads} downloads, {scope.Synchronizations} synchronizations. "
            + string.Join(", ", scope.Events.Select(e => $"{e.Kind} {e.Operation}")));
    }

    // An inner tape's in-place write under an outer tape: the outer tape's consumers read the pre-write snapshot, and
    // the inner backward's last-use release cannot see them, so it must not free that snapshot (review on #1917).
    [SkippableFact]
    public void NestedTapedScale_KeepsTheOuterTapesSnapshotReadable()
    {
        var gpu = Gpu();
        IEngine engine = gpu;
        var p = gpu.UploadToGpu(new Tensor<float>((float[])Xs.Clone(), new[] { Xs.Length }), GpuTensorRole.General);
        var lastUse = new GradientTapeOptions { Persistent = false, ReleaseDeviceActivationsAtLastUse = true };

        // A graph's first last-use backward is a probe that frees nothing. Run the inner graph once on its own first,
        // with the same read of its result afterwards, so the nested run below really frees at last use.
        var warm = engine.TensorMultiplyScalar(p, 2f);
        using (var probe = new GradientTape<float>(lastUse))
        {
            engine.TensorMultiplyScalarInPlace(warm, 3f);
            Assert.NotNull(probe.ComputeGradients(engine.ReduceSum(warm, null), new[] { p }));
        }
        Assert.Equal(Xs.Select(v => 6f * v), warm.ToArray());

        using var outer = new GradientTape<float>(new GradientTapeOptions { Persistent = true });
        var x = engine.TensorMultiplyScalar(p, 2f);
        var c = engine.TensorMultiply(x, x);
        using (var inner = new GradientTape<float>(lastUse))
        {
            engine.TensorMultiplyScalarInPlace(x, 3f);
            var innerGradient = inner.ComputeGradients(engine.ReduceSum(x, null), new[] { p });
            Assert.NotNull(innerGradient);
        }

        // c = (2p)^2 was recorded before the write, so dc/dp = 8p.
        var gradient = outer.ComputeGradients(engine.ReduceSum(c, null), new[] { p })[p];
        AssertGradient(v => 8f * v, gradient.ToArray());
        Assert.Equal(Xs.Select(v => 6f * v), x.ToArray());
    }

    [SkippableFact]
    public void TapedScale_OfHostTensor_PreservesCloneAndEarlierConsumer()
    {
        IEngine gpu = Gpu();
        var y = new Tensor<float>((float[])Xs.Clone(), new[] { Xs.Length });
        var clone = (Tensor<float>)y.Clone();
        var x = new Tensor<float>(new[] { 1f, 2f, 3f, 4f }, new[] { Xs.Length });
        using var tape = new GradientTape<float>();
        var before = gpu.TensorMultiply(y, x);
        gpu.TensorMultiplyScalarInPlace(y, 3f);
        var gradient = tape.ComputeGradients(gpu.ReduceSum(before, null), new[] { x })[x];
        Assert.Equal(Xs, gradient.ToArray());
        Assert.Equal(Xs, clone.ToArray());
        Assert.Equal(Xs.Select(v => v * 3f), y.ToArray());
    }

    [SkippableFact]
    public void MultiplyInPlace_ThroughTheConcreteEngine_Records()
    {
        var gpu = Gpu();
        AssertGradient(x => 8f * x, Gradient(gpu, y => gpu.TensorMultiplyInPlace(y, y)));   // y = 4x^2
    }

    [SkippableFact]
    public void SubtractInPlace_ThroughTheConcreteEngine_Records()
    {
        var gpu = Gpu();
        var ones = new Tensor<float>(new[] { 1f, 1f, 1f, 1f }, new[] { 4 });
        AssertGradient(_ => 2f, Gradient(gpu, y => gpu.TensorSubtractInPlace(y, ones)));   // y = 2x - 1
    }

    [SkippableFact]
    public void SigmoidInPlace_ThroughTheConcreteEngine_Records()
    {
        var gpu = Gpu();
        static float S(float v) => 1f / (1f + (float)Math.Exp(-v));
        AssertGradient(x => 2f * S(2f * x) * (1f - S(2f * x)), Gradient(gpu, y => gpu.SigmoidInPlace(y)));
    }

    [SkippableFact]
    public void ReLUInPlace_ThroughTheConcreteEngine_Records()
    {
        var gpu = Gpu();
        AssertGradient(x => x > 0 ? 2f : 0f, Gradient(gpu, y => gpu.ReLUInPlace(y)));
    }
}
