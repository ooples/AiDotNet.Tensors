// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// #1811 "training steps await the awaitable interface": on a device engine StepAsync runs the plan's forward and
/// backward through the async engine's operations, not only the update. The plan is tanh(x W + b) - y, squared and
/// summed: a matrix product, the add and tanh (which the compiler fuses into one FusedAddActivation step), a subtract
/// and a multiply, each routed with its gradient; the sum (the loss) and its backward stay on the CPU.
/// </summary>
public sealed class AsyncTrainingRoutingTests
{
    private static void AssertClose(float[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5f * (1f + Math.Abs(expected[i])),
                $"{what}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
    }

    [Fact]
    public void The_test_plan_is_routable()
    {
        var (w, b, x, y) = AsyncEngineParityTests.TrainingData();
        using var plan = (CompiledTrainingPlan<float>)AsyncEngineParityTests.CompileTraining(new CpuEngine(), w, b, x, y);
        Assert.Null(plan.RoutedStepBlocker);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_routed_training_step_matches_the_synchronous_step(bool adam)
    {
        var expected = AsyncEngineParityTests.TrainSynchronously(4, adam);
        var counting = new CountingAsyncEngine(new CpuEngine());
        var actual = await AsyncEngineParityTests.TrainAsync(counting, 4, adam);
        AssertClose(expected.Loss, actual.Loss, "loss");
        Assert.True(expected.Loss[3] < expected.Loss[0], "training did not reduce the loss");
        for (int i = 0; i < expected.Parameters.Length; i++) AssertClose(expected.Parameters[i], actual.Parameters[i], $"parameter {i}");
    }

    [Fact]
    public async Task Routed_division_preserves_representable_divisor_gradients()
    {
        var cpu = new CpuEngine();
        var numerator = new Tensor<float>(new[] { 1e-16f, 1e30f, 1e-30f, 13f }, new[] { 4 });
        var divisor = new Tensor<float>(new[] { 1e16f, 1e30f, 1e-20f, 3f }, new[] { 4 });
        float endpoint = BitConverter.ToSingle(BitConverter.GetBytes(0x7f313b13), 0);
        var upstream = new Tensor<float>(new[] { 1e28f, 1e30f, 1e20f, endpoint }, new[] { 4 });
        var parameters = new[] { divisor };
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            scope.BindEngineIfUnset(cpu);
            cpu.ReduceSum(cpu.TensorMultiply(cpu.TensorDivide(numerator, divisor), upstream));
            plan = scope.CompileTraining(parameters);
        }
        using (plan)
        {
            Assert.Null(((CompiledTrainingPlan<float>)plan).RoutedStepBlocker);
            await plan.StepAsync(new CountingAsyncEngine(cpu), new AsyncSgd<float>(0.0));
            var gradient = plan.Gradients[0].ToArray();
            // (a / b) / b underflows in the first lane; b * b overflows in the second.
            Assert.InRange(gradient[0], -1.001e-20f, -0.999e-20f);
            Assert.InRange(gradient[1], -1.001f, -0.999f);
            Assert.InRange(gradient[2], -1.001e30f, -0.999e30f);
            Assert.Equal(-float.MaxValue, gradient[3]);
        }
    }

    [Fact]
    public async Task Routed_double_division_balances_extreme_finite_factors()
    {
        var cpu = new CpuEngine();
        var a = new Tensor<double>(new[] { 1e-280, 1e190, 9d, 10d, 1d, 1d }, new[] { 6 });
        var b = new Tensor<double>(new[] { -1e-140, 1e-140, 3d, 3d, 2d, 2d }, new[] { 6 });
        var g = new Tensor<double>(new[] { 1e190, -1e-280, double.MaxValue, double.MaxValue, 2 * double.Epsilon, 6 * double.Epsilon }, new[] { 6 });
        var parameters = new[] { b };
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        ICompiledTrainingPlan<double> plan;
        using (var scope = GraphMode.EnableTraining(parameters))
        {
            scope.BindEngineIfUnset(cpu);
            cpu.ReduceSum(cpu.TensorMultiply(cpu.TensorDivide(a, b), g));
            plan = scope.CompileTraining(parameters);
        }
        using (plan)
        {
            await plan.StepAsync(new CountingAsyncEngine(cpu), new AsyncSgd<double>(0.0));
            var gradient = plan.Gradients[0].ToArray();
            Assert.InRange(gradient[0] / 1e190, -1.000000000001, -0.999999999999);
            Assert.InRange(gradient[1] / 1e190, 0.999999999999, 1.000000000001);
            Assert.Equal(-double.MaxValue, gradient[2]);
            Assert.Equal(double.NegativeInfinity, gradient[3]);
            Assert.Equal(0d, gradient[4]);
            Assert.Equal(-2 * double.Epsilon, gradient[5]);
        }
    }

    [Fact]
    public async Task The_forward_and_backward_run_on_the_async_engine_not_only_the_update()
    {
        var (w, b, x, y) = AsyncEngineParityTests.TrainingData();
        using var plan = AsyncEngineParityTests.CompileTraining(new CpuEngine(), w, b, x, y);

        // The update alone, on the same parameters.
        var updateOnly = new CountingAsyncEngine(new CpuEngine());
        await new AsyncSgd<float>(0.05).UpdateAsync(updateOnly, new[] { w.Clone(), b.Clone() }, new[] { w.Clone(), b.Clone() });

        var counting = new CountingAsyncEngine(new CpuEngine());
        await plan.StepAsync(counting, new AsyncSgd<float>(0.05));
        // Forward: matmul, add, tanh, subtract, multiply. Backward: d*d (two products), tanh (square, negate, add,
        // multiply), and the weight's matmul gradient (transpose, matmul); the add and subtract pass the gradient on.
        const int forward = 5, backward = 8;
        Assert.Equal(updateOnly.Calls + forward + backward, counting.Calls);
    }

    // (activation(x W + b) - y)^2 summed; the compiler fuses the add and the activation into one FusedAddActivation step.
    private static CompiledTrainingPlan<float> CompileWith(string activation, Tensor<float> w, Tensor<float> b,
        Tensor<float> x, Tensor<float> y)
    {
        var cpu = new CpuEngine();
        var parameters = new[] { w, b };
        var prior = AiDotNetEngine.Current;
        AiDotNetEngine.Current = cpu;
        try
        {
            using var scope = GraphMode.EnableTraining(parameters);
            scope.BindEngineIfUnset(cpu);
            var pre = cpu.TensorAdd(cpu.TensorMatMul(x, w), b);
            var act = activation switch
            {
                "ReLU" => cpu.ReLU(pre),
                "Sigmoid" => cpu.Sigmoid(pre),
                "Swish" => cpu.Swish(pre),
                _ => cpu.Tanh(pre),
            };
            var d = cpu.TensorSubtract(act, y);
            cpu.ReduceSum(cpu.TensorMultiply(d, d));
            return (CompiledTrainingPlan<float>)scope.CompileTraining(parameters);
        }
        finally
        {
            AiDotNetEngine.Current = prior;
        }
    }

    // Each activation's fused step runs forward (add, activation) and backward on the async engine, with the CPU
    // backward's gradients. Backward calls of the fused step: ReLU takes the sign of the output and a product; sigmoid
    // and tanh use the output (y(1-y), 1-y^2) and a product; swish recomputes a + b and its sigmoid.
    [Theory]
    [InlineData("ReLU", 2)]
    [InlineData("Sigmoid", 4)]
    [InlineData("Tanh", 4)]
    [InlineData("Swish", 8)]
    public async Task A_fused_add_activation_step_is_routed_with_its_gradient(string activation, int fusedBackward)
    {
        var (w, b, x, y) = AsyncEngineParityTests.TrainingData();
        using var reference = CompileWith(activation, w.Clone(), b.Clone(), x, y);
        reference.Step();
        var expected = reference.Gradients.Select(g => g.ToArray()).ToArray();

        using var plan = CompileWith(activation, w, b, x, y);
        Assert.Null(plan.RoutedStepBlocker);
        var updateOnly = new CountingAsyncEngine(new CpuEngine());
        await new AsyncSgd<float>(0.0).UpdateAsync(updateOnly, new[] { w.Clone(), b.Clone() }, new[] { w.Clone(), b.Clone() });
        var counting = new CountingAsyncEngine(new CpuEngine());
        await plan.StepAsync(counting, new AsyncSgd<float>(0.0));
        for (int i = 0; i < expected.Length; i++) AssertClose(expected[i], plan.Gradients[i].ToArray(), $"{activation} gradient {i}");
        // Forward: matmul, add, activation, subtract, multiply. Backward: d*d (two products), the fused step, and the
        // weight's matmul gradient (transpose, matmul).
        Assert.Equal(updateOnly.Calls + 5 + 2 + fusedBackward + 2, counting.Calls);
    }

    [Fact]
    public async Task On_the_host_awaitable_backend_the_routed_step_matches_and_launches_kernels()
    {
        var expected = AsyncEngineParityTests.TrainSynchronously(3, adam: true);
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var actual = await AsyncEngineParityTests.TrainAsync(engine, 3, adam: true);
        AssertClose(expected.Loss, actual.Loss, "loss");
        for (int i = 0; i < expected.Parameters.Length; i++) AssertClose(expected.Parameters[i], actual.Parameters[i], $"parameter {i}");
        Assert.True(backend.Kernels > 0);
        Assert.Equal(0, backend.LiveBuffers);
    }

    [Fact]
    public async Task The_plans_gradients_are_the_routed_steps()
    {
        var (w, b, x, y) = AsyncEngineParityTests.TrainingData();
        using var reference = AsyncEngineParityTests.CompileTraining(new CpuEngine(), w.Clone(), b.Clone(), x, y);
        reference.Step();
        var expected = reference.Gradients.Select(g => g.ToArray()).ToArray();

        using var plan = AsyncEngineParityTests.CompileTraining(new CpuEngine(), w, b, x, y);
        await plan.StepAsync(new CountingAsyncEngine(new CpuEngine()), new AsyncSgd<float>(0.0));
        var actual = plan.Gradients;
        for (int i = 0; i < expected.Length; i++) AssertClose(expected[i], actual[i].ToArray(), $"gradient {i}");
    }

    [Fact]
    public async Task Dispose_during_a_routed_step_defers_the_teardown_and_starts_no_further_step()
    {
        var (w, b, x, y) = AsyncEngineParityTests.TrainingData();
        var plan = (CompiledTrainingPlan<float>)AsyncEngineParityTests.CompileTraining(new CpuEngine(), w, b, x, y);
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var gate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        backend.Gate = gate.Task;
        var before = w.ToArray();
        var running = ((ICompiledTrainingPlan<float>)plan).StepAsync(engine, new AsyncSgd<float>(0.05)).AsTask();
        int launched;
        try
        {
            await HostAwaitableBackend.WaitUntil(() => backend.Kernels > 0, running);
            launched = backend.Kernels;
            plan.Dispose(); // returns at once
            Assert.False(running.IsCompleted);
        }
        finally
        {
            gate.TrySetResult(true);
        }
        await Assert.ThrowsAsync<ObjectDisposedException>(() => running);
        Assert.Equal(launched, backend.Kernels);
        Assert.Equal(before, w.ToArray()); // no update was applied
        await Assert.ThrowsAsync<ObjectDisposedException>(
            () => ((ICompiledTrainingPlan<float>)plan).StepAsync(engine, new AsyncSgd<float>(0.05)).AsTask());
    }
}
