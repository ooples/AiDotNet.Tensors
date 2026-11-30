// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET7_0_OR_GREATER
using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// Review findings on the awaitable engine (#1892), each against the failure it describes: optimizer steps that are not
/// all or nothing, unvalidated hyperparameters, size arithmetic that overflows past its guard, a scatter that misses a
/// view or its write observer, device routes the CPU would refuse, reductions that skip the device, and a plan disposed
/// under a routed execution.
/// </summary>
public sealed class AwaitableReviewRegressionTests
{
    private static Tensor<float> Values(int seed, params int[] shape)
    {
        int n = shape.Aggregate(1, (x, y) => x * y);
        return new Tensor<float>(Enumerable.Range(0, n).Select(i => 0.25f + MathF.Abs(MathF.Sin(seed + 0.37f * i))).ToArray(), shape);
    }

    // Polls for a kernel launch, failing instead of hanging when it never comes (or the operation ends first).
    private static async Task WaitUntil(Func<bool> condition, Task operation)
    {
        var deadline = DateTime.UtcNow.AddSeconds(30);
        while (!condition())
        {
            if (operation.IsCompleted) { await operation; throw new Xunit.Sdk.XunitException("the operation ended before the condition held"); }
            if (DateTime.UtcNow > deadline) throw new TimeoutException("the condition never held");
            await Task.Delay(1);
        }
    }

    // ---- Optimizer steps ---------------------------------------------------------------------------------------

    [Fact]
    public async Task An_adam_step_cancelled_partway_changes_nothing_and_does_not_count()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var parameters = new[] { Values(1, 4), Values(2, 3) };
        var gradients = new[] { Values(3, 4), Values(4, 3) };
        var before = parameters.Select(p => p.ToArray()).ToArray();
        var adam = new AsyncAdam<float>(0.01);

        // Cancelled before it starts.
        using (var cancelled = new CancellationTokenSource())
        {
            cancelled.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(
                () => adam.UpdateAsync(engine, parameters, gradients, cancelled.Token).AsTask());
        }
        Assert.Equal(0, adam.StepCount);

        // Cancelled while a kernel of the first parameter is in flight.
        var gate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        backend.Gate = gate.Task;
        using (var cancellation = new CancellationTokenSource())
        {
            var step = adam.UpdateAsync(engine, parameters, gradients, cancellation.Token).AsTask();
            cancellation.Cancel();
            gate.SetResult(true);
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => step);
        }
        backend.Gate = null;
        Assert.Equal(0, adam.StepCount);
        for (int i = 0; i < parameters.Length; i++) Assert.Equal(before[i], parameters[i].ToArray());

        // The next step is the first: it equals a fresh optimizer's.
        var fresh = new[] { new Tensor<float>(before[0], new[] { 4 }), new Tensor<float>(before[1], new[] { 3 }) };
        await new AsyncAdam<float>(0.01).UpdateAsync(engine, fresh, gradients);
        await adam.UpdateAsync(engine, parameters, gradients);
        Assert.Equal(1, adam.StepCount);
        for (int i = 0; i < parameters.Length; i++) Assert.Equal(fresh[i].ToArray(), parameters[i].ToArray());
    }

    [Fact]
    public async Task A_cancellation_while_the_last_kernel_runs_stops_the_step_before_it_writes()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var parameter = Values(1, 4);
        var before = parameter.ToArray();
        // Plain SGD is two kernels (scale, subtract): each waits on its own gate, so the test can cancel while the
        // second one runs and then let it complete normally.
        var first = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var second = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        backend.Gate = first.Task;
        var sgd = new AsyncSgd<float>(0.1);
        using var cancellation = new CancellationTokenSource();
        var step = sgd.UpdateAsync(engine, new[] { parameter }, new[] { Values(2, 4) }, cancellation.Token).AsTask();
        await WaitUntil(() => backend.Kernels == 1, step);
        backend.Gate = second.Task;
        first.SetResult(true);
        await WaitUntil(() => backend.Kernels == 2, step);
        cancellation.Cancel();
        second.SetResult(true);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => step);
        Assert.Equal(before, parameter.ToArray());
        Assert.Equal(0, sgd.StepCount);
    }

    [Fact]
    public async Task An_update_started_while_another_runs_is_refused_before_it_reads_the_state()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var parameters = new[] { Values(1, 4) };
        var gradients = new[] { Values(2, 4) };
        var gate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        backend.Gate = gate.Task;
        var adam = new AsyncAdam<float>(0.01);
        var first = adam.UpdateAsync(engine, parameters, gradients).AsTask();
        await WaitUntil(() => backend.Kernels > 0, first);
        int launched = backend.Kernels;
        // Refused at once: a call that started would wait on the held kernel instead of completing.
        var second = adam.UpdateAsync(engine, parameters, gradients).AsTask();
        bool refusedAtOnce = second.IsFaulted;
        int launchedBySecond = backend.Kernels - launched;
        gate.SetResult(true);
        await first;
        Assert.True(refusedAtOnce, "a second update started while the first was running");
        await Assert.ThrowsAsync<InvalidOperationException>(() => second);
        Assert.Equal(0, launchedBySecond);
        backend.Gate = null;
        Assert.Equal(1, adam.StepCount);
        await adam.UpdateAsync(engine, parameters, gradients); // the guard is released
        Assert.Equal(2, adam.StepCount);
    }

    [Fact]
    public async Task A_destination_the_commit_cannot_write_is_refused_before_any_parameter_changes()
    {
        const int n = 4;
        var path = Path.Combine(Path.GetTempPath(), $"aidotnet-ro-{Guid.NewGuid():N}.bin");
        var bytes = new byte[n * sizeof(float)];
        Buffer.BlockCopy(new[] { 1f, 2f, 3f, 4f }, 0, bytes, 0, bytes.Length);
        File.WriteAllBytes(path, bytes);
        var manager = new MmapTensorMemoryManager<float>(path, 0, bytes.Length, n, writable: false);
        try
        {
            var readOnly = new Tensor<float>(new[] { n });
            readOnly.AliasStorageFromMmap(Vector<float>.WrapMemory(manager.Memory), manager, writable: false);
            var parameters = new[] { Values(1, 3), readOnly };
            var gradients = new[] { Values(2, 3), Values(3, n) };
            var first = parameters[0].ToArray();
            foreach (AsyncOptimizer<float> optimizer in new AsyncOptimizer<float>[]
                     { new AsyncSgd<float>(0.1), new AsyncSgd<float>(0.1, momentum: 0.9), new AsyncAdam<float>(0.01) })
            {
                await Assert.ThrowsAsync<ArgumentException>(() => optimizer.UpdateAsync(new CpuEngine(), parameters, gradients).AsTask());
                Assert.Equal(first, parameters[0].ToArray());
                Assert.Equal(0, optimizer.StepCount);
            }
        }
        finally
        {
            ((IDisposable)manager).Dispose();
            File.Delete(path);
        }
    }

    [Fact]
    public async Task Optimizer_state_that_aliases_its_parameter_or_the_other_moment_is_refused()
    {
        var engine = new CpuEngine();
        var parameter = Values(1, 4);
        var gradient = Values(2, 4);
        var before = parameter.ToArray();
        await Assert.ThrowsAsync<ArgumentException>(
            () => engine.SgdMomentumStepAsync(parameter, gradient, parameter, 0.25f, 0.5f).AsTask());
        var moment = new Tensor<float>(new[] { 4 });
        await Assert.ThrowsAsync<ArgumentException>(
            () => engine.AdamStepAsync(parameter, gradient, moment, moment, 1, 0.01f, 0.5f, 0.5f, 1e-8f).AsTask());
        await Assert.ThrowsAsync<ArgumentException>(
            () => engine.AdamStepAsync(parameter, gradient, parameter, moment, 1, 0.01f, 0.9f, 0.999f, 1e-8f).AsTask());
        Assert.Equal(before, parameter.ToArray());
        Assert.Equal(new float[4], moment.ToArray());
        // The same parameter twice in one update.
        await Assert.ThrowsAsync<ArgumentException>(
            () => new AsyncSgd<float>(0.1).UpdateAsync(engine, new[] { parameter, parameter }, new[] { gradient, gradient }).AsTask());
        Assert.Equal(before, parameter.ToArray());
    }

    [Fact]
    public async Task A_step_that_fails_on_a_later_parameter_leaves_the_earlier_ones_unchanged()
    {
        var engine = new CpuEngine();
        var parameters = new[] { Values(1, 4), Values(2, 3) };
        var gradients = new[] { Values(3, 4), Values(4, 5) }; // the second does not match its parameter
        var first = parameters[0].ToArray();
        var momentum = new AsyncSgd<float>(0.1, momentum: 0.9);
        await Assert.ThrowsAsync<ArgumentException>(() => momentum.UpdateAsync(engine, parameters, gradients).AsTask());
        Assert.Equal(first, parameters[0].ToArray());
        var adam = new AsyncAdam<float>(0.01);
        await Assert.ThrowsAsync<ArgumentException>(() => adam.UpdateAsync(engine, parameters, gradients).AsTask());
        Assert.Equal(first, parameters[0].ToArray());
        Assert.Equal(0, adam.StepCount);
    }

    [Theory]
    [InlineData(1.0, 0.999, 1e-8)]
    [InlineData(0.9, 1.0, 1e-8)]
    [InlineData(-0.1, 0.999, 1e-8)]
    [InlineData(double.NaN, 0.999, 1e-8)]
    [InlineData(0.9, 0.999, 0.0)]
    [InlineData(0.9, 0.999, double.PositiveInfinity)]
    public async Task Adam_rejects_hyperparameters_its_update_cannot_use(double beta1, double beta2, double epsilon)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new AsyncAdam<float>(0.01, beta1, beta2, epsilon));
        var p = Values(1, 3);
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => new CpuEngine().AdamStepAsync(p, Values(2, 3),
            new Tensor<float>(new[] { 3 }), new Tensor<float>(new[] { 3 }), 1, 0.01f, (float)beta1, (float)beta2, (float)epsilon).AsTask());
    }

    [Theory]
    [InlineData(double.NaN, 0.0)]
    [InlineData(-0.1, 0.0)]
    [InlineData(double.PositiveInfinity, 0.0)]
    [InlineData(0.1, -0.5)]
    [InlineData(0.1, double.NaN)]
    public async Task Sgd_rejects_a_learning_rate_or_momentum_its_update_cannot_use(double learningRate, double momentum)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new AsyncSgd<float>(learningRate, momentum));
        var p = Values(1, 3);
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => new CpuEngine().SgdMomentumStepAsync(p, Values(2, 3),
            new Tensor<float>(new[] { 3 }), (float)learningRate, (float)momentum).AsTask());
    }

    // ---- Size arithmetic -------------------------------------------------------------------------------------

    [Fact]
    public async Task A_gather_stride_near_int_max_takes_the_first_element()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var source = new Vector<float>(new[] { 4f, 9f });
        Assert.Equal(new[] { 4f }, new CpuEngine().StridedGather(source, 0, int.MaxValue).ToArray());
        Assert.Equal(new[] { 4f }, (await engine.StridedGatherAsync(source, 0, int.MaxValue)).ToArray());
    }

    [Fact]
    public async Task Outputs_past_int_max_do_not_reach_the_device()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var cpu = new CpuEngine();
        var column = Values(1, 2, 1);

        // A diagonal of side 2^31 and padded extents of 2^31 each: the products wrapped past the old guards.
        // Both engines must refuse (a call that returns would pass a bare type comparison), with the same exception.
        var diagonal = Record.Exception(() => cpu.TensorDiagEmbed(Values(1, 2, 1), int.MaxValue));
        var diagonalAsync = await Record.ExceptionAsync(() => engine.TensorDiagEmbedAsync(Values(1, 2, 1), int.MaxValue).AsTask());
        if (diagonal is null) throw new Xunit.Sdk.XunitException("the CPU engine accepted a diagonal of side 2^31");
        if (diagonalAsync is null) throw new Xunit.Sdk.XunitException("the async engine accepted a diagonal of side 2^31");
        Assert.Equal(diagonal.GetType(), diagonalAsync.GetType());

        var pad = Record.Exception(() => cpu.Pad(column, int.MaxValue, 0, int.MaxValue, 0, 0f));
        var padAsync = await Record.ExceptionAsync(() => engine.PadAsync(column, int.MaxValue, 0, int.MaxValue, 0, 0f).AsTask());
        if (pad is null) throw new Xunit.Sdk.XunitException("the CPU engine accepted padded extents of 2^31");
        if (padAsync is null) throw new Xunit.Sdk.XunitException("the async engine accepted padded extents of 2^31");
        Assert.Equal(pad.GetType(), padAsync.GetType());
        Assert.Equal(0, backend.Kernels);
    }

    // ---- Scatter ---------------------------------------------------------------------------------------------

    [Fact]
    public async Task A_scatter_writes_through_a_view_and_notifies_after_the_write()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var backing = Enumerable.Range(0, 20).Select(i => (float)i).ToArray();
        var view = Vector<float>.Wrap(backing, 5, 10);
        float seenAtNotice = float.NaN;
        view.SetWriteObserver(() => seenAtNotice = backing[5 + 7]);
        await engine.StridedScatterAsync(view, new Vector<float>(new[] { -1f, -2f }), 1, 6);
        Assert.Equal(1, backend.Kernels);
        Assert.Equal(-1f, backing[5 + 1]);
        Assert.Equal(-2f, backing[5 + 7]);
        Assert.Equal(-2f, view[7]);
        // The last notification saw the written value: a reader it triggers caches the new elements.
        Assert.Equal(-2f, seenAtNotice);
    }

    [Fact]
    public async Task A_scatter_into_an_unobserved_vector_invalidates_device_copies_of_its_array()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var backing = Enumerable.Range(0, 20).Select(i => (float)i).ToArray();
        // A tensor over the same array: a device copy of it is cached under this version.
        using var tensor = new Tensor<float>(backing, new[] { 20 });
        int version = tensor.GpuCacheVersion;
        var plain = Vector<float>.Wrap(backing, 0, 20); // no write observer
        await engine.StridedScatterAsync(plain, new Vector<float>(new[] { -1f, -2f }), 1, 6);
        Assert.Equal(-2f, backing[7]);
        Assert.NotEqual(version, tensor.GpuCacheVersion);
    }

    // ---- Routes the CPU would refuse -------------------------------------------------------------------------

    [Fact]
    public async Task Position_sensitive_roi_with_the_wrong_channel_count_is_refused_as_on_the_cpu()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var input = Values(1, 1, 1, 4, 4); // one channel; 2 x 2 bins of one output channel need four
        var boxes = new Tensor<float>(new[] { 0f, 0f, 0f, 3f, 3f }, new[] { 1, 5 });
        Assert.Throws<ArgumentException>(() => new CpuEngine().PsRoIPool(input, boxes, 2, 2, 1, 1f));
        await Assert.ThrowsAsync<ArgumentException>(() => engine.PsRoIPoolAsync(input, boxes, 2, 2, 1, 1f).AsTask());
        await Assert.ThrowsAsync<ArgumentException>(() => engine.PsRoIAlignAsync(input, boxes, 2, 2, 1, 1f, 2).AsTask());
        Assert.Equal(0, backend.Kernels);
    }

    [Fact]
    public async Task Mu_law_channel_counts_past_float_precision_are_encoded_on_the_cpu()
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var wave = new Tensor<float>(new[] { -1f, -0.3f, 0f, 0.42f, 1f, 0.999999f }, new[] { 6 });
        const int channels = 16_777_218;
        Assert.Equal(new CpuEngine().MuLawEncoding(wave, channels).ToArray(), (await engine.MuLawEncodingAsync(wave, channels)).ToArray());
        Assert.Equal(0, backend.Kernels);
    }

    // ---- Reductions through IAsyncEngine ---------------------------------------------------------------------

    private sealed class ExplicitReductionsEngine : CpuEngine, IEngine
    {
        public int Calls;
        T IEngine.TensorSum<T>(Tensor<T> tensor) { Calls++; return base.TensorSum(tensor); }
        T IEngine.TensorMaxValue<T>(Tensor<T> tensor) { Calls++; return base.TensorMaxValue(tensor); }
        T IEngine.TensorMinValue<T>(Tensor<T> tensor) { Calls++; return base.TensorMinValue(tensor); }
        Tensor<T> IEngine.TensorSquare<T>(Tensor<T> tensor) { Calls++; return base.TensorSquare(tensor); }
    }

    [Fact]
    public async Task Async_reductions_reach_an_engines_explicit_implementation()
    {
        // DirectGpuTensorEngine re-implements these IEngine members explicitly (its device path); the async twins it
        // inherits from CpuEngine must dispatch to them, not to the CPU's.
        var engine = new ExplicitReductionsEngine();
        IAsyncEngine asyncEngine = engine;
        var x = Values(1, 3, 4);
        await asyncEngine.TensorSumAsync(x);
        await asyncEngine.TensorMaxValueAsync(x);
        await asyncEngine.TensorMinValueAsync(x);
        await asyncEngine.TensorSquareAsync(x);
        Assert.Equal(4, engine.Calls);
    }

    // ---- Disposal under a routed execution -------------------------------------------------------------------

    [Fact]
    public async Task Dispose_during_a_routed_execution_keeps_its_buffers_and_starts_no_further_step()
    {
        var cpu = new CpuEngine();
        var x = Values(1, 6, 5);
        var w = Values(2, 5, 7);
        var c = Values(3, 6, 7);
        var plan = AsyncEngineParityTests.CompileChain(cpu, x, w, c);
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var gate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        backend.Gate = gate.Task;
        plan.SetInputs(new[] { x });
        var running = ((ICompiledPlan<float>)plan).ExecuteAsync(engine).AsTask();
        while (backend.Kernels == 0) await Task.Delay(1);
        int launched = backend.Kernels;

        plan.Dispose(); // returns at once: it does not wait for the execution
        Assert.False(running.IsCompleted);
        gate.SetResult(true);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => running);
        // The step in flight finished; none started after Dispose.
        Assert.Equal(launched, backend.Kernels);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => ((ICompiledPlan<float>)plan).ExecuteAsync(engine).AsTask());
    }
}
#endif
