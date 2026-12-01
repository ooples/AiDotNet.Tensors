using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// #1811: the async engine surface (operations, compiled-plan execution, optimizer steps) gives what the synchronous
/// engine gives. These run on the CPU engine everywhere; <see cref="AwaitableGpuParityTests"/> repeats them on WebGPU.
/// </summary>
public sealed class AsyncEngineParityTests
{
    internal static Tensor<float> Values(int seed, params int[] shape)
    {
        int n = shape.Aggregate(1, (x, y) => x * y);
        return new Tensor<float>(Enumerable.Range(0, n).Select(i => 0.25f + MathF.Abs(MathF.Sin(seed + 0.37f * i))).ToArray(), shape);
    }

    internal static Tensor<float> Signed(int seed, params int[] shape)
    {
        int n = shape.Aggregate(1, (x, y) => x * y);
        return new Tensor<float>(Enumerable.Range(0, n).Select(i => 2f * MathF.Sin(seed + 0.61f * i)).ToArray(), shape);
    }

    [Fact]
    public void The_added_operations_return_the_synchronous_result_already_complete()
    {
        IAsyncEngine engine = new CpuEngine();
        var cpu = new CpuEngine();
        var a = Signed(1, 3, 4);
        var b = Signed(2, 3, 4);
        var cases = new (ValueTask<Tensor<float>> Async, Tensor<float> Sync)[]
        {
            (engine.TensorMaxAsync(a, b), cpu.TensorMax(a, b)),
            (engine.TensorMinAsync(a, b), cpu.TensorMin(a, b)),
            (engine.TensorSquareAsync(a), cpu.TensorSquare(a)),
            (engine.SwishAsync(a), cpu.Swish(a)),
            (engine.LeakyReLUAsync<float>(a, 0.1f), cpu.LeakyReLU<float>(a, 0.1f)),
            (engine.TensorAddScalarAsync(a, 1.5f), cpu.TensorAddScalar(a, 1.5f)),
            (engine.TensorMultiplyScalarAsync(a, -0.5f), cpu.TensorMultiplyScalar(a, -0.5f)),
            (engine.TensorTransposeAsync(a), cpu.TensorTranspose(a)),
            (engine.SoftmaxAsync(a), cpu.Softmax(a)),
        };
        foreach (var (task, expected) in cases)
        {
            Assert.True(task.IsCompletedSuccessfully);
            Assert.Equal(expected.Shape.ToArray(), task.Result.Shape.ToArray());
            Assert.Equal(expected.ToArray(), task.Result.ToArray());
        }
        Assert.Equal(cpu.TensorSum(a), engine.TensorSumAsync(a).Result);
        Assert.Equal(cpu.TensorMaxValue(a), engine.TensorMaxValueAsync(a).Result);
        Assert.Equal(cpu.TensorMinValue(a), engine.TensorMinValueAsync(a).Result);
    }

    internal static CompiledInferencePlan<float> CompileChain(CpuEngine cpu, Tensor<float> x, Tensor<float> w, Tensor<float> c)
    {
        using var scope = GraphMode.EnableInference();
        scope.BindEngineIfUnset(cpu);
        var h = cpu.TensorMatMul(x, w);
        var t = cpu.Tanh(h);
        var d = cpu.TensorSubtract(t, c);
        var e = cpu.TensorMultiply(d, d);
        var y = cpu.Sigmoid(e);
        return scope.CompileInference(y, new[] { x });
    }

    [Fact]
    public async Task A_compiled_plan_run_through_an_async_engine_matches_execute_and_routes_its_plain_operations()
    {
        var cpu = new CpuEngine();
        var x = Signed(1, 6, 5);
        var w = Signed(2, 5, 7);
        var c = Signed(3, 6, 7);
        using var plan = CompileChain(cpu, x, w, c);
        var counting = new CountingAsyncEngine(new CpuEngine());
        for (int round = 0; round < 2; round++)
        {
            var input = Signed(10 + round, 6, 5);
            plan.SetInputs(new[] { input });
            var expected = plan.Execute();
            var expectedShape = expected.Shape.ToArray();
            var executed = expected.ToArray();
            plan.SetInputs(new[] { input });
            var routed = await ((ICompiledPlan<float>)plan).ExecuteAsync(counting);
            Assert.Equal(expectedShape, routed.Shape.ToArray());
            var actual = routed.ToArray();
            // A routed step computes the eager engine operation: the matrix product goes through TensorMatMul, while
            // the plan's own step is TensorMatMulInto, which on .NET Framework picks a GEMM kernel with another
            // accumulation order. The two runs therefore agree within a few ulp there (bit for bit on .NET 8+); the
            // CPU async engine itself runs the plan's steps (test above) and is exact everywhere.
            for (int i = 0; i < executed.Length; i++)
                Assert.True(MathF.Abs(executed[i] - actual[i]) <= 4e-7f * MathF.Max(1f, MathF.Abs(executed[i])),
                    $"element {i}: Execute gave {executed[i]:R}, ExecuteAsync {actual[i]:R}");
        }
        Assert.True(counting.Calls > 0, "no step of the plan went through the async engine");
    }

    [Fact]
    public async Task A_compiled_plan_run_through_the_cpu_async_engine_is_execute_bit_for_bit()
    {
        var cpu = new CpuEngine();
        using var plan = CompileChain(cpu, Signed(1, 6, 5), Signed(2, 5, 7), Signed(3, 6, 7));
        for (int round = 0; round < 2; round++)
        {
            var input = Signed(20 + round, 6, 5);
            plan.SetInputs(new[] { input });
            var executed = plan.Execute().ToArray();
            plan.SetInputs(new[] { input });
            var task = ((ICompiledPlan<float>)plan).ExecuteAsync(new CpuEngine());
            Assert.True(task.IsCompletedSuccessfully);
            Assert.Equal(executed, task.Result.ToArray());
        }
    }

    [Fact]
    public async Task Sgd_and_adam_steps_match_the_synchronous_update()
    {
        IAsyncEngine engine = new CpuEngine();
        var cpu = new CpuEngine();
        var parameter = Signed(1, 4, 6);
        var gradient = Signed(2, 4, 6);

        var sgdExpected = cpu.TensorSubtract(parameter, cpu.TensorMultiplyScalar(gradient, 0.1f)).ToArray();
        var sgd = parameter.Clone();
        await engine.SgdStepAsync(sgd, gradient, 0.1f);
        Assert.Equal(sgdExpected, sgd.ToArray());

        var (p, m, v) = AdamReference(cpu, parameter, gradient, steps: 3);
        var adam = parameter.Clone();
        var am = new Tensor<float>(parameter.Shape.ToArray());
        var av = new Tensor<float>(parameter.Shape.ToArray());
        for (int step = 1; step <= 3; step++)
            await engine.AdamStepAsync(adam, gradient, am, av, step, 0.01f, 0.9f, 0.999f, 1e-8f);
        Assert.Equal(p, adam.ToArray());
        Assert.Equal(m, am.ToArray());
        Assert.Equal(v, av.ToArray());
    }

    // loss = sum(tanh(x @ w + b) - y)^2) over a training plan compiled for the CPU engine, with no optimizer of its own.
    internal static ICompiledTrainingPlan<float> CompileTraining(CpuEngine cpu, Tensor<float> w, Tensor<float> b,
        Tensor<float> x, Tensor<float> y)
    {
        var parameters = new[] { w, b };
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        using var scope = GraphMode.EnableTraining(parameters);
        scope.BindEngineIfUnset(cpu);
        var d = cpu.TensorSubtract(cpu.Tanh(cpu.TensorAdd(cpu.TensorMatMul(x, w), b)), y);
        cpu.ReduceSum(cpu.TensorMultiply(d, d));
        return scope.CompileTraining(parameters);
    }

    internal static (Tensor<float> W, Tensor<float> B, Tensor<float> X, Tensor<float> Y) TrainingData()
        => (Signed(1, 5, 7), Signed(2, 6, 7), Signed(3, 6, 5), Signed(4, 6, 7));

    // The reference: the same plan's synchronous Step(), then the update as synchronous engine operations.
    internal static (float[] Loss, float[][] Parameters) TrainSynchronously(int steps, bool adam)
    {
        var cpu = new CpuEngine();
        var (w, b, x, y) = TrainingData();
        using var plan = CompileTraining(cpu, w, b, x, y);
        var parameters = new[] { w, b };
        var losses = new float[steps];
        var m = parameters.Select(p => new Tensor<float>(p.Shape.ToArray())).ToArray();
        var v = parameters.Select(p => new Tensor<float>(p.Shape.ToArray())).ToArray();
        var velocity = parameters.Select(p => new Tensor<float>(p.Shape.ToArray())).ToArray();
        for (int step = 1; step <= steps; step++)
        {
            losses[step - 1] = plan.Step().GetFlat(0);
            var gradients = plan.Gradients;
            for (int i = 0; i < parameters.Length; i++)
            {
                Tensor<float> updated;
                if (adam)
                {
                    m[i] = cpu.TensorAdd(cpu.TensorMultiplyScalar(m[i], 0.9f), cpu.TensorMultiplyScalar(gradients[i], (float)(1.0 - (double)0.9f)));
                    v[i] = cpu.TensorAdd(cpu.TensorMultiplyScalar(v[i], 0.999f),
                        cpu.TensorMultiplyScalar(cpu.TensorSquare(gradients[i]), (float)(1.0 - (double)0.999f)));
                    var mHat = cpu.TensorMultiplyScalar(m[i], (float)(1.0 / (1.0 - Math.Pow(0.9f, step))));
                    var vHat = cpu.TensorMultiplyScalar(v[i], (float)(1.0 / (1.0 - Math.Pow(0.999f, step))));
                    var direction = cpu.TensorDivide(mHat, cpu.TensorAddScalar(cpu.TensorSqrt(vHat), 1e-8f));
                    updated = cpu.TensorSubtract(parameters[i], cpu.TensorMultiplyScalar(direction, 0.01f));
                }
                else
                {
                    velocity[i] = cpu.TensorAdd(cpu.TensorMultiplyScalar(velocity[i], 0.9f), gradients[i]);
                    updated = cpu.TensorSubtract(parameters[i], cpu.TensorMultiplyScalar(velocity[i], 0.05f));
                }
                parameters[i].CopyFromArray(updated.ToArray());
            }
        }
        return (losses, parameters.Select(p => p.ToArray()).ToArray());
    }

    internal static async Task<(float[] Loss, float[][] Parameters)> TrainAsync(IAsyncEngine engine, int steps, bool adam)
    {
        var (w, b, x, y) = TrainingData();
        using var plan = CompileTraining(new CpuEngine(), w, b, x, y);
        AsyncOptimizer<float> optimizer = adam ? new AsyncAdam<float>(0.01) : new AsyncSgd<float>(0.05, momentum: 0.9);
        var losses = new float[steps];
        for (int step = 0; step < steps; step++)
            losses[step] = (await plan.StepAsync(engine, optimizer)).GetFlat(0);
        return (losses, new[] { w.ToArray(), b.ToArray() });
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task An_async_training_step_on_the_cpu_engine_is_the_synchronous_step_bit_for_bit(bool adam)
    {
        var expected = TrainSynchronously(3, adam);
        var actual = await TrainAsync(new CpuEngine(), 3, adam);
        Assert.Equal(expected.Loss, actual.Loss);
        Assert.True(expected.Loss[2] < expected.Loss[0], "training did not reduce the loss");
        for (int i = 0; i < expected.Parameters.Length; i++)
            Assert.Equal(expected.Parameters[i], actual.Parameters[i]);
    }

    [Fact]
    public async Task An_async_training_step_routes_its_update_through_the_async_engine_and_refuses_a_plan_with_its_own_optimizer()
    {
        var counting = new CountingAsyncEngine(new CpuEngine());
        var expected = TrainSynchronously(2, adam: true);
        var actual = await TrainAsync(counting, 2, adam: true);
        Assert.True(counting.Calls > 0);
        Assert.Equal(expected.Loss, actual.Loss);
        for (int i = 0; i < expected.Parameters.Length; i++)
            Assert.Equal(expected.Parameters[i], actual.Parameters[i]);

        var (w, b, x, y) = TrainingData();
        using var plan = CompileTraining(new CpuEngine(), w, b, x, y);
        plan.ConfigureOptimizer(OptimizerType.SGD, 0.1f);
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => plan.StepAsync(new CpuEngine(), new AsyncSgd<float>(0.1)).AsTask());
    }

    // The same sequence of synchronous engine operations AdamStepAsync awaits.
    internal static (float[] P, float[] M, float[] V) AdamReference(CpuEngine cpu, Tensor<float> parameter, Tensor<float> gradient, int steps)
    {
        var p = parameter.Clone();
        var m = new Tensor<float>(parameter.Shape.ToArray());
        var v = new Tensor<float>(parameter.Shape.ToArray());
        for (int step = 1; step <= steps; step++)
        {
            m = cpu.TensorAdd(cpu.TensorMultiplyScalar(m, 0.9f), cpu.TensorMultiplyScalar(gradient, (float)(1.0 - (double)0.9f)));
            v = cpu.TensorAdd(cpu.TensorMultiplyScalar(v, 0.999f), cpu.TensorMultiplyScalar(cpu.TensorSquare(gradient), (float)(1.0 - (double)0.999f)));
            var mHat = cpu.TensorMultiplyScalar(m, (float)(1.0 / (1.0 - Math.Pow(0.9f, step))));
            var vHat = cpu.TensorMultiplyScalar(v, (float)(1.0 / (1.0 - Math.Pow(0.999f, step))));
            var direction = cpu.TensorDivide(mHat, cpu.TensorAddScalar(cpu.TensorSqrt(vHat), 1e-8f));
            p = cpu.TensorSubtract(p, cpu.TensorMultiplyScalar(direction, 0.01f));
        }
        return (p.ToArray(), m.ToArray(), v.ToArray());
    }
}

/// <summary>An <see cref="IAsyncEngine"/> that counts its calls and answers through another.</summary>
internal sealed partial class CountingAsyncEngine : IAsyncEngine
{
    private readonly IAsyncEngine _inner;
    private int _calls;

    public CountingAsyncEngine(IAsyncEngine inner) => _inner = inner;

    public int Calls => Volatile.Read(ref _calls);

    private IAsyncEngine Next()
    {
        Interlocked.Increment(ref _calls);
        return _inner;
    }

    public ValueTask<Tensor<T>> TensorAddAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorAddAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorSubtractAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorSubtractAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorMultiplyAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorMultiplyAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorDivideAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorDivideAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorMatMulAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorMatMulAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorExpAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().TensorExpAsync(t, ct);
    public ValueTask<Tensor<T>> TensorLogAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().TensorLogAsync(t, ct);
    public ValueTask<Tensor<T>> TensorSqrtAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().TensorSqrtAsync(t, ct);
    public ValueTask<Tensor<T>> TensorAbsAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().TensorAbsAsync(t, ct);
    public ValueTask<Tensor<T>> TensorNegateAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().TensorNegateAsync(t, ct);
    public ValueTask<Tensor<T>> ReLUAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().ReLUAsync(t, ct);
    public ValueTask<Tensor<T>> SigmoidAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().SigmoidAsync(t, ct);
    public ValueTask<Tensor<T>> TanhAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().TanhAsync(t, ct);
    public ValueTask<Tensor<T>> TensorMaxAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorMaxAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorMinAsync<T>(Tensor<T> a, Tensor<T> b, CancellationToken ct = default) => Next().TensorMinAsync(a, b, ct);
    public ValueTask<Tensor<T>> TensorSquareAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().TensorSquareAsync(t, ct);
    public ValueTask<Tensor<T>> SwishAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().SwishAsync(t, ct);
    public ValueTask<Tensor<T>> LeakyReLUAsync<T>(Tensor<T> t, T alpha, CancellationToken ct = default) => Next().LeakyReLUAsync(t, alpha, ct);
    public ValueTask<Tensor<T>> TensorAddScalarAsync<T>(Tensor<T> t, T s, CancellationToken ct = default) => Next().TensorAddScalarAsync(t, s, ct);
    public ValueTask<Tensor<T>> TensorMultiplyScalarAsync<T>(Tensor<T> t, T s, CancellationToken ct = default) => Next().TensorMultiplyScalarAsync(t, s, ct);
    public ValueTask<Tensor<T>> TensorTransposeAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().TensorTransposeAsync(t, ct);
    public ValueTask<Tensor<T>> SoftmaxAsync<T>(Tensor<T> t, int axis = -1, CancellationToken ct = default) => Next().SoftmaxAsync(t, axis, ct);
    public ValueTask<T> TensorSumAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().TensorSumAsync(t, ct);
    public ValueTask<T> TensorMaxValueAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().TensorMaxValueAsync(t, ct);
    public ValueTask<T> TensorMinValueAsync<T>(Tensor<T> t, CancellationToken ct = default) => Next().TensorMinValueAsync(t, ct);
}

#if NET7_0_OR_GREATER
/// <summary>
/// The async surface on the real WebGPU backend (Dawn), against the CPU's synchronous answer, including the
/// double-precision kernels of #1807 through the awaitable path.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class AwaitableGpuParityTests
{
    private static async Task<(AwaitableGpuTensorEngine Engine, CountingAwaitableBackend Counter)> StartAsync()
    {
        DirectGpu.DawnHostedWebGpu.BackendOrSkip();
        var backend = new AiDotNet.Tensors.Engines.DirectGpu.WebGpu.WebGpuAwaitableBackend();
        Assert.True(await backend.InitializeAsync());
        var counter = new CountingAwaitableBackend(backend);
        return (new AwaitableGpuTensorEngine(counter, ownsBackend: true), counter);
    }

    private static void AssertClose(float[] expected, float[] actual, float relative, string name)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(MathF.Abs(expected[i] - actual[i]) <= relative * MathF.Max(1f, MathF.Abs(expected[i])),
                $"{name} element {i}: expected {expected[i]:R}, got {actual[i]:R}");
    }

    private static void AssertClose(double[] expected, double[] actual, double relative, string name)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= relative * Math.Max(1.0, Math.Abs(expected[i])),
                $"{name} element {i}: expected {expected[i]:R}, got {actual[i]:R}");
    }

    private static Tensor<double> Doubles(int seed, params int[] shape)
    {
        int n = shape.Aggregate(1, (x, y) => x * y);
        return new Tensor<double>(Enumerable.Range(0, n).Select(i => 2.0 * Math.Sin(seed + 0.61 * i) + 1e-3 * i).ToArray(), shape);
    }

    private static Tensor<double> PositiveDoubles(int seed, params int[] shape)
    {
        int n = shape.Aggregate(1, (x, y) => x * y);
        return new Tensor<double>(Enumerable.Range(0, n).Select(i => 0.25 + Math.Abs(Math.Sin(seed + 0.37 * i))).ToArray(), shape);
    }

    [SkippableFact]
    public async Task The_added_float_operations_run_on_the_device_and_match_the_cpu()
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        var cpu = new CpuEngine();
        // Ragged sizes: a tail past the 256-wide workgroups, and a softmax row count past one workgroup.
        var a = AsyncEngineParityTests.Signed(1, 7, 37);
        var b = AsyncEngineParityTests.Signed(2, 7, 37);
        var wide = AsyncEngineParityTests.Signed(3, 300, 19);
        var cases = new (string Name, Func<Task<Tensor<float>>> Async, Tensor<float> Expected, float Tolerance)[]
        {
            ("max", () => engine.TensorMaxAsync(a, b).AsTask(), cpu.TensorMax(a, b), 0f),
            ("min", () => engine.TensorMinAsync(a, b).AsTask(), cpu.TensorMin(a, b), 0f),
            ("square", () => engine.TensorSquareAsync(a).AsTask(), cpu.TensorSquare(a), 0f),
            ("swish", () => engine.SwishAsync(a).AsTask(), cpu.Swish(a), 2e-6f),
            ("leaky", () => engine.LeakyReLUAsync<float>(a, 0.1f).AsTask(), cpu.LeakyReLU<float>(a, 0.1f), 0f),
            ("addScalar", () => engine.TensorAddScalarAsync(a, 1.5f).AsTask(), cpu.TensorAddScalar(a, 1.5f), 0f),
            ("mulScalar", () => engine.TensorMultiplyScalarAsync(a, -0.5f).AsTask(), cpu.TensorMultiplyScalar(a, -0.5f), 0f),
            ("transpose", () => engine.TensorTransposeAsync(a).AsTask(), cpu.TensorTranspose(a), 0f),
            ("softmax", () => engine.SoftmaxAsync(wide).AsTask(), cpu.Softmax(wide), 2e-6f),
        };
        foreach (var (name, run, expected, tolerance) in cases)
        {
            int before = counter.Kernels;
            var actual = await run();
            Assert.True(counter.Kernels == before + 1, $"{name} did not run on the device");
            Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
            AssertClose(expected.ToArray(), actual.ToArray(), tolerance, name);
        }

        // Whole-tensor reductions over more than one workgroup: the sum adds in another order than the CPU.
        var many = AsyncEngineParityTests.Signed(4, 1000, 3);
        int beforeReductions = counter.Kernels;
        Assert.True(MathF.Abs(cpu.TensorSum(many) - await engine.TensorSumAsync(many)) <= 1e-3f);
        Assert.Equal(cpu.TensorMaxValue(many), await engine.TensorMaxValueAsync(many));
        Assert.Equal(cpu.TensorMinValue(many), await engine.TensorMinValueAsync(many));
        Assert.Equal(beforeReductions + 3, counter.Kernels);
    }

    [SkippableFact]
    public async Task Double_operations_run_on_the_awaitable_float64_kernels_and_match_the_cpu()
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        Assert.True(engine.Backend.SupportsFloat64);
        var cpu = new CpuEngine();
        var a = Doubles(1, 5, 13);
        var b = Doubles(2, 5, 13);
        var positive = PositiveDoubles(3, 5, 13);
        // Arithmetic and the square root are bit-exact (GpuSoftFloat64); exp, log, tanh and the logistic within a few ulp.
        var cases = new (string Name, Func<Task<Tensor<double>>> Async, Tensor<double> Expected, double Tolerance)[]
        {
            ("add", () => engine.TensorAddAsync(a, b).AsTask(), cpu.TensorAdd(a, b), 0),
            ("subtract", () => engine.TensorSubtractAsync(a, b).AsTask(), cpu.TensorSubtract(a, b), 0),
            ("multiply", () => engine.TensorMultiplyAsync(a, b).AsTask(), cpu.TensorMultiply(a, b), 0),
            ("divide", () => engine.TensorDivideAsync(a, b).AsTask(), cpu.TensorDivide(a, b), 0),
            ("sqrt", () => engine.TensorSqrtAsync(positive).AsTask(), cpu.TensorSqrt(positive), 0),
            ("abs", () => engine.TensorAbsAsync(a).AsTask(), cpu.TensorAbs(a), 0),
            ("negate", () => engine.TensorNegateAsync(a).AsTask(), cpu.TensorNegate(a), 0),
            ("relu", () => engine.ReLUAsync(a).AsTask(), cpu.ReLU(a), 0),
            ("square", () => engine.TensorSquareAsync(a).AsTask(), cpu.TensorSquare(a), 0),
            ("addScalar", () => engine.TensorAddScalarAsync(a, 0.1).AsTask(), cpu.TensorAddScalar(a, 0.1), 0),
            ("mulScalar", () => engine.TensorMultiplyScalarAsync(a, -3.7).AsTask(), cpu.TensorMultiplyScalar(a, -3.7), 0),
            ("exp", () => engine.TensorExpAsync(a).AsTask(), cpu.TensorExp(a), 1e-14),
            ("log", () => engine.TensorLogAsync(positive).AsTask(), cpu.TensorLog(positive), 1e-14),
            ("tanh", () => engine.TanhAsync(a).AsTask(), cpu.Tanh(a), 1e-14),
            ("sigmoid", () => engine.SigmoidAsync(a).AsTask(), cpu.Sigmoid(a), 1e-14),
        };
        foreach (var (name, run, expected, tolerance) in cases)
        {
            int before = counter.Kernels;
            var actual = await run();
            Assert.True(counter.Kernels == before + 1, $"{name} did not run on the device");
            Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
            AssertClose(expected.ToArray(), actual.ToArray(), tolerance, name);
        }

        int beforeMatMul = counter.Kernels;
        var left = Doubles(4, 9, 17);
        var right = Doubles(5, 17, 6);
        var product = await engine.TensorMatMulAsync(left, right);
        Assert.Equal(beforeMatMul + 1, counter.Kernels);
        AssertClose(cpu.TensorMatMul(left, right).ToArray(), product.ToArray(), 1e-13, "matmul");

        // Reductions across more than one 64-element block, so the multi-pass fold runs.
        var big = Doubles(6, 1000);
        int beforeSum = counter.Kernels;
        Assert.Equal(cpu.TensorSum(big), await engine.TensorSumAsync(big), 1e-11);
        Assert.True(counter.Kernels > beforeSum, "sum completed no device kernel");
        int beforeMax = counter.Kernels;
        Assert.Equal(cpu.TensorMaxValue(big), await engine.TensorMaxValueAsync(big));
        Assert.True(counter.Kernels > beforeMax, "max completed no device kernel");
        int beforeMin = counter.Kernels;
        Assert.Equal(cpu.TensorMinValue(big), await engine.TensorMinValueAsync(big));
        Assert.True(counter.Kernels > beforeMin, "min completed no device kernel");
    }

    [SkippableFact]
    public async Task A_compiled_plan_executes_through_the_awaitable_backend_and_matches_execute()
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        var cpu = new CpuEngine();
        var x = AsyncEngineParityTests.Signed(1, 6, 5);
        var w = AsyncEngineParityTests.Signed(2, 5, 7);
        var c = AsyncEngineParityTests.Signed(3, 6, 7);
        using var plan = AsyncEngineParityTests.CompileChain(cpu, x, w, c);
        var expected = plan.Execute().ToArray();
        var actual = await ((ICompiledPlan<float>)plan).ExecuteAsync(engine);
        Assert.True(counter.Kernels > 0, "no step of the plan ran on the device");
        AssertClose(expected, actual.ToArray(), 1e-5f, "plan");
    }

    [SkippableFact]
    public async Task An_adam_step_runs_on_the_device_and_matches_the_synchronous_update()
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        var parameter = AsyncEngineParityTests.Signed(1, 4, 33);
        var gradient = AsyncEngineParityTests.Signed(2, 4, 33);
        var (p, m, v) = AsyncEngineParityTests.AdamReference(new CpuEngine(), parameter, gradient, steps: 2);
        var adam = parameter.Clone();
        var am = new Tensor<float>(parameter.Shape.ToArray());
        var av = new Tensor<float>(parameter.Shape.ToArray());
        for (int step = 1; step <= 2; step++)
            await engine.AdamStepAsync(adam, gradient, am, av, step, 0.01f, 0.9f, 0.999f, 1e-8f);
        Assert.True(counter.Kernels > 0);
        AssertClose(m, am.ToArray(), 1e-6f, "m");
        AssertClose(v, av.ToArray(), 1e-6f, "v");
        AssertClose(p, adam.ToArray(), 1e-6f, "parameter");
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task An_async_training_step_updates_on_the_device_and_matches_the_synchronous_step(bool adam)
    {
        var (engine, counter) = await StartAsync();
        using var _ = engine;
        var expected = AsyncEngineParityTests.TrainSynchronously(3, adam);
        var actual = await AsyncEngineParityTests.TrainAsync(engine, 3, adam);
        Assert.True(counter.Kernels > 0, "no update ran on the device");
        // The first loss comes before any update, so it is the CPU forward bit for bit; later ones follow updates
        // whose device elementwise arithmetic (WGSL f32: correctly rounded +, -, *; sqrt and / within an ulp or two)
        // may differ from the CPU's in the last place.
        Assert.Equal(expected.Loss[0], actual.Loss[0]);
        AssertClose(expected.Loss, actual.Loss, 1e-5f, "loss");
        for (int i = 0; i < expected.Parameters.Length; i++)
            AssertClose(expected.Parameters[i], actual.Parameters[i], 1e-5f, "parameter " + i);
    }
}
#endif
