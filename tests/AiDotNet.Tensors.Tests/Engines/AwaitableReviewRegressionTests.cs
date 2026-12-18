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
            try
            {
                await HostAwaitableBackend.WaitUntil(() => backend.Kernels > 0, step);
                cancellation.Cancel();
            }
            finally
            {
                gate.TrySetResult(true);
            }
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
        await HostAwaitableBackend.WaitUntil(() => backend.Kernels == 1, step);
        backend.Gate = second.Task;
        first.SetResult(true);
        await HostAwaitableBackend.WaitUntil(() => backend.Kernels == 2, step);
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
        await HostAwaitableBackend.WaitUntil(() => backend.Kernels > 0, first);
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
    public async Task Overlapping_parameter_slices_are_rejected_and_disjoint_siblings_can_update()
    {
        var backing = new[] { 1f, 2f, 3f, 4f };
        Tensor<float> Slice(int offset) => new(new[] { 2 }, Vector<float>.WrapMemory(backing.AsMemory(offset, 2)));
        var first = Slice(0);
        var gradient = new Tensor<float>(new[] { 1f, 1f }, new[] { 2 });
        var gradients = new[] { gradient, gradient };
        var optimizer = new AsyncSgd<float>(0.5);
        var cpu = new CpuEngine();
        await Assert.ThrowsAsync<ArgumentException>(() => optimizer.UpdateAsync(cpu, new[] { first, Slice(1) }, gradients).AsTask());
        Assert.Equal(new[] { 1f, 2f, 3f, 4f }, backing);
        Assert.Equal(0, optimizer.StepCount);
        await optimizer.UpdateAsync(cpu, new[] { first, Slice(2) }, gradients);
        Assert.Equal(new[] { 0.5f, 1.5f, 2.5f, 3.5f }, backing);
        Assert.Equal(1, optimizer.StepCount);
    }

    private sealed class MalformedUpdateEngine : CpuEngine
    {
        public bool MalformedMoment { get; set; }
        private int _subtractions;

        public override Tensor<T> TensorSubtract<T>(Tensor<T> a, Tensor<T> b)
        {
            // Emulate an engine that computes a result without touching the host parameter.
            var result = new Tensor<T>(a.Shape.ToArray());
            return !MalformedMoment && ++_subtractions == 2 ? result.Reshape(1, a.Length) : result;
        }

        public override Tensor<T> TensorAdd<T>(Tensor<T> a, Tensor<T> b)
        {
            var sum = base.TensorAdd(a, b);
            return MalformedMoment ? sum.Reshape(1, sum.Length) : sum;
        }
    }

    [Fact]
    public async Task A_wrong_shaped_second_update_or_moment_leaves_all_destinations_unchanged()
    {
        var parameters = new[] { Values(1, 3), Values(2, 3) };
        var gradients = new[] { Values(3, 3), Values(4, 3) };
        var original = parameters.Select(p => p.ToArray()).ToArray();
        var optimizer = new AsyncSgd<float>(0.25);
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => optimizer.UpdateAsync(new MalformedUpdateEngine(), parameters, gradients).AsTask());
        Assert.Equal(0, optimizer.StepCount);
        Assert.Equal(original[0], parameters[0].ToArray());
        Assert.Equal(original[1], parameters[1].ToArray());

        var engine = new MalformedUpdateEngine { MalformedMoment = true };
        var velocity = Values(5, 3);
        var before = velocity.ToArray();
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            engine.SgdMomentumStepAsync(parameters[0], gradients[0], velocity, 0.25f, 0.5f).AsTask());
        Assert.Equal(original[0], parameters[0].ToArray());
        Assert.Equal(before, velocity.ToArray());
    }

    [Fact]
    public async Task A_failing_destination_download_prevents_an_earlier_parameter_commit()
    {
        var first = Values(1, 3);
        var original = first.ToArray();
        var backing = new[] { 1f, 2f, 3f };
        var second = new Tensor<float>(backing, new[] { 3 });
        var failure = new IOException("destination download failed");
        AiDotNet.Tensors.Helpers.HostSync.Register(backing, _ => throw failure);
        try
        {
            var optimizer = new AsyncSgd<float>(0.25);
            var error = await Assert.ThrowsAsync<IOException>(() => optimizer.UpdateAsync(new MalformedUpdateEngine(),
                new[] { first, second }, new[] { Values(2, 3), Values(3, 3) }).AsTask());
            Assert.Same(failure, error);
            Assert.Equal(0, optimizer.StepCount);
            Assert.Equal(original, first.ToArray());
            Assert.Equal(new[] { 1f, 2f, 3f }, backing);
        }
        finally
        {
            AiDotNet.Tensors.Helpers.HostSync.Remove(backing);
        }
    }

    [Fact]
    public void Adam_rejects_hyperparameters_that_become_invalid_in_float()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new AsyncAdam<float>(0.01, beta1: 0.99999999));
        Assert.Throws<ArgumentOutOfRangeException>(() => new AsyncAdam<float>(0.01, epsilon: 1e-100));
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
    public async Task Scatter_fallback_uses_the_source_snapshot_from_before_the_await()
    {
        var gate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var backend = new HostAwaitableBackend { Gate = gate.Task, Unsupported = true };
        using var engine = new AwaitableGpuTensorEngine(backend);
        var source = new Vector<float>(new[] { 7f, 8f });
        var destination = new Vector<float>(new[] { 1f, 2f, 3f, 4f });
        var scatter = engine.StridedScatterAsync(destination, source, 1, 2).AsTask();
        try
        {
            await HostAwaitableBackend.WaitUntil(() => backend.Kernels == 1, scatter);
            source[0] = 70f;
            source[1] = 80f;
            destination[0] = 10f;
        }
        finally
        {
            gate.TrySetResult(true);
        }
        await scatter;
        Assert.Equal(new[] { 10f, 7f, 3f, 8f }, destination.ToArray());
        Assert.Equal(0, backend.LiveBuffers);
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

    [Theory]
    [InlineData(-1f)]
    [InlineData(1f)]
    public async Task All_roi_routes_reject_a_box_outside_the_batch_before_dispatch(float batch)
    {
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        var input = Values(1, 1, 4, 4, 4);
        var boxes = new Tensor<float>(new[] { batch, 0f, 0f, 3f, 3f }, new[] { 1, 5 });
        await Assert.ThrowsAsync<ArgumentException>(() => engine.RoIAlignAsync(input, boxes, 2, 2, 1f, 2, false).AsTask());
        await Assert.ThrowsAsync<ArgumentException>(() => engine.RoIPoolAsync(input, boxes, 2, 2, 1f).AsTask());
        await Assert.ThrowsAsync<ArgumentException>(() => engine.PsRoIAlignAsync(input, boxes, 2, 2, 1, 1f, 2).AsTask());
        await Assert.ThrowsAsync<ArgumentException>(() => engine.PsRoIPoolAsync(input, boxes, 2, 2, 1, 1f).AsTask());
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

    [Fact]
    public async Task A_cross_engine_stitch_executes_on_its_bound_engines()
    {
        var input = Values(1, 3, 2);
        using var prefix = AsyncEngineParityTests.CompileChain(new CpuEngine(), input, Values(2, 2, 4), Values(3, 3, 4));
        using var suffix = AsyncEngineParityTests.CompileChain(new CpuEngine(), Values(4, 3, 4), Values(5, 4, 2), Values(6, 3, 2));
        using var stitched = prefix.Stitch(suffix);
        stitched.SetInputs(new[] { input });
        var expected = stitched.Execute().ToArray();
        var routed = new CountingAsyncEngine(new CpuEngine());
        var actual = await stitched.ExecuteAsync(routed);
        Assert.Equal(expected, actual.ToArray());
        Assert.Equal(0, routed.Calls);
    }

    // ---- Disposal under a routed execution -------------------------------------------------------------------

    private sealed class StreamEngine : CpuEngine
    {
        public override bool SupportsGpu => true;
    }

    private sealed class DelayedStream : AiDotNet.Tensors.Engines.Execution.IExecutionStream<float>
    {
        internal readonly TaskCompletionSource<bool> Drain = new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal readonly TaskCompletionSource<bool> Disposed = new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal readonly TaskCompletionSource<bool> WaitingForDrain = new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal bool FailSubmission;
        internal int Submitted;
        public void Submit(CompiledStep<float> step, IEngine engine)
        {
            if (++Submitted == 2 && FailSubmission) throw new InvalidOperationException("submission failed");
        }
        public ValueTask SyncAsync(CancellationToken token = default)
        {
            WaitingForDrain.TrySetResult(true);
            return new ValueTask(Drain.Task.WaitAsync(token));
        }
        // A synchronous drain while the test still holds the gate closed fails instead of hanging the test.
        public void Sync()
        {
            if (!Drain.Task.Wait(Bound)) throw new TimeoutException("Sync() waited on a drain gate the test holds closed.");
        }
        public void Dispose() => Disposed.TrySetResult(true);
        public ValueTask DisposeAsync() { Dispose(); return default; }
    }

    private static readonly TimeSpan Bound = TimeSpan.FromSeconds(5);

    // The plan's cached execution stream, replaced with a gated fake so a test controls when the device drains.
    private static System.Reflection.FieldInfo CachedStreamField() =>
        typeof(CompiledInferencePlan<float>).GetField("_cachedStream",
            System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Instance)
        ?? throw new InvalidOperationException("CompiledInferencePlan<float> no longer has a _cachedStream field.");

    // Runs the synchronous part of a call (an execution's startup, or disposal) off the test's thread under a deadline,
    // so a call that blocks on a gate the test opens only in its finally fails instead of hanging the run.
    private static Task<TResult> Bounded<TResult>(Func<TResult> call) =>
        Task.Factory.StartNew(call, CancellationToken.None, TaskCreationOptions.DenyChildAttach, TaskScheduler.Default)
            .WaitAsync(Bound);

    private static Task Bounded(Action call) =>
        Task.Factory.StartNew(call, CancellationToken.None, TaskCreationOptions.DenyChildAttach, TaskScheduler.Default)
            .WaitAsync(Bound);

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public async Task Stitched_resources_survive_until_the_device_drains(bool cancel, bool failSubmission)
    {
        var engine = new StreamEngine();
        using var prefix = AsyncEngineParityTests.CompileChain(engine, Values(1, 3, 2), Values(2, 2, 4), Values(3, 3, 4));
        using var suffix = AsyncEngineParityTests.CompileChain(engine, Values(4, 3, 4), Values(5, 4, 2), Values(6, 3, 2));
        using var stitched = prefix.Stitch(suffix);
        var streamField = CachedStreamField();
        var work = new DelayedStream { FailSubmission = failSubmission };
        var source = new DelayedStream();
        streamField.SetValue(stitched, work);
        streamField.SetValue(prefix, source);
        using var cts = new CancellationTokenSource();
        Task<Tensor<float>> running;
        try
        {
            running = await Bounded(() => stitched.ExecuteAsync((IAsyncEngine)engine, cts.Token).AsTask());
            Assert.True(work.Submitted >= 2);
            if (cancel)
            {
                cts.Cancel();
                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => running.WaitAsync(Bound));
            }
            else Assert.False(running.IsCompleted);
            await Bounded(() =>
            {
                prefix.Dispose();
                stitched.Dispose();
            });
            Assert.False(source.Disposed.Task.IsCompleted);
            Assert.False(work.Disposed.Task.IsCompleted);
        }
        finally
        {
            work.Drain.TrySetResult(true);
            source.Drain.TrySetResult(true);
        }
        if (failSubmission) await Assert.ThrowsAsync<InvalidOperationException>(() => running.WaitAsync(Bound));
        await Task.WhenAll(source.Disposed.Task, work.Disposed.Task).WaitAsync(Bound);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Mixed_stitch_holds_its_leases_until_the_suffix_device_drains(bool cpuPrefix)
    {
        CpuEngine prefixEngine = cpuPrefix ? new CpuEngine() : new StreamEngine();
        var suffixEngine = new StreamEngine();
        using var prefix = AsyncEngineParityTests.CompileChain(prefixEngine, Values(1, 3, 2), Values(2, 2, 4), Values(3, 3, 4));
        using var suffix = AsyncEngineParityTests.CompileChain(suffixEngine, Values(4, 3, 4), Values(5, 4, 2), Values(6, 3, 2));
        using var stitched = prefix.Stitch(suffix);
        var streamField = CachedStreamField();
        var first = new DelayedStream();
        var last = new DelayedStream();
        streamField.SetValue(prefix, first);
        streamField.SetValue(suffix, last);

        using var cts = new CancellationTokenSource();
        var timeout = Bound;
        try
        {
            var running = await Bounded(() => stitched.ExecuteAsync((IAsyncEngine)suffixEngine, cts.Token).AsTask());
            if (!cpuPrefix)
            {
                await first.WaitingForDrain.Task.WaitAsync(timeout);
                Assert.False(last.WaitingForDrain.Task.IsCompleted);
                Assert.Equal(0, last.Submitted);
                first.Drain.SetResult(true);
            }
            await last.WaitingForDrain.Task.WaitAsync(timeout);
            Assert.True(last.Submitted > 0);
            Assert.False(running.IsCompleted);
            cts.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => running.WaitAsync(timeout));

            await Bounded(() =>
            {
                stitched.Dispose();
                suffix.Dispose();
                prefix.Dispose();
            });
            Assert.False(first.Disposed.Task.IsCompleted);
            Assert.False(last.Disposed.Task.IsCompleted);
        }
        finally
        {
            first.Drain.TrySetResult(true);
            last.Drain.TrySetResult(true);
        }
        await Task.WhenAll(first.Disposed.Task, last.Disposed.Task).WaitAsync(timeout);
    }

    [Fact]
    public async Task A_retry_after_a_cancelled_mixed_execution_waits_for_the_suffix_drain()
    {
        var suffixEngine = new StreamEngine();
        using var prefix = AsyncEngineParityTests.CompileChain(new CpuEngine(), Values(1, 3, 2), Values(2, 2, 4), Values(3, 3, 4));
        using var suffix = AsyncEngineParityTests.CompileChain(suffixEngine, Values(4, 3, 4), Values(5, 4, 2), Values(6, 3, 2));
        using var stitched = prefix.Stitch(suffix);
        var streamField = CachedStreamField();
        var last = new DelayedStream();
        streamField.SetValue(suffix, last);
        var boundary = prefix.FinalOutputBuffer;

        using var cts = new CancellationTokenSource();
        try
        {
            var cancelled = await Bounded(() => stitched.ExecuteAsync(cts.Token).AsTask());
            await last.WaitingForDrain.Task.WaitAsync(Bound);
            cts.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => cancelled.WaitAsync(Bound));
            var firstBoundary = boundary.ToArray();
            int submitted = last.Submitted;

            // The cancelled suffix still reads the boundary: the retry must not run the CPU prefix into it yet.
            stitched.SetInputs(new[] { Values(7, 3, 2) });
            var retry = await Bounded(() => stitched.ExecuteAsync().AsTask());
            Assert.False(retry.IsCompleted);
            Assert.Equal(firstBoundary, boundary.ToArray());
            Assert.Equal(submitted, last.Submitted);

            last.Drain.SetResult(true);
            await retry.WaitAsync(Bound);
            Assert.NotEqual(firstBoundary, boundary.ToArray());
            Assert.True(last.Submitted > submitted);
        }
        finally
        {
            last.Drain.TrySetResult(true);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task A_synchronous_execute_after_a_cancelled_mixed_execution_waits_or_refuses_in_a_browser(bool browser)
    {
        var suffixEngine = new StreamEngine();
        using var prefix = AsyncEngineParityTests.CompileChain(new CpuEngine(), Values(1, 3, 2), Values(2, 2, 4), Values(3, 3, 4));
        using var suffix = AsyncEngineParityTests.CompileChain(suffixEngine, Values(4, 3, 4), Values(5, 4, 2), Values(6, 3, 2));
        using var stitched = prefix.Stitch(suffix);
        var last = new DelayedStream();
        CachedStreamField().SetValue(suffix, last);
        var boundary = prefix.FinalOutputBuffer;

        using var cts = new CancellationTokenSource();
        try
        {
            var cancelled = await Bounded(() => stitched.ExecuteAsync(cts.Token).AsTask());
            await last.WaitingForDrain.Task.WaitAsync(Bound);
            cts.Cancel();
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => cancelled.WaitAsync(Bound));
            var firstBoundary = boundary.ToArray();
            stitched.SetInputs(new[] { Values(7, 3, 2) });

            if (browser)
            {
                // Waiting would block the event loop the drain completes on; the call must refuse, not hang.
                var refused = Task.Run(() =>
                {
                    using (AiDotNet.Tensors.Engines.DirectGpu.BrowserPlatform.OverrideForTests(true))
                        return Assert.Throws<InvalidOperationException>(() => stitched.Execute());
                });
                await refused.WaitAsync(Bound);
                Assert.Equal(firstBoundary, boundary.ToArray());
                last.Drain.SetResult(true);
                return;
            }

            // Off the browser the call blocks until the drain releases the shared boundary, then runs.
            var sync = Task.Run(() => stitched.Execute());
            await Task.Delay(100);
            Assert.False(sync.IsCompleted);
            Assert.Equal(firstBoundary, boundary.ToArray());
            last.Drain.SetResult(true);
            await sync.WaitAsync(Bound);
            Assert.NotEqual(firstBoundary, boundary.ToArray());
        }
        finally
        {
            last.Drain.TrySetResult(true);
        }
    }


    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Dispose_during_a_routed_execution_keeps_its_buffers_and_starts_no_further_step(bool disposeStitchedSource)
    {
        var cpu = new CpuEngine();
        var x = Values(1, 6, 5);
        using var prefix = AsyncEngineParityTests.CompileChain(cpu, x, Values(2, 5, 7), Values(3, 6, 7));
        using var suffix = disposeStitchedSource
            ? AsyncEngineParityTests.CompileChain(cpu, Values(4, 6, 7), Values(5, 7, 3), Values(6, 6, 3)) : null;
        using var plan = suffix is null ? (ICompiledPlan<float>)prefix : prefix.Stitch(suffix);
        var backend = new HostAwaitableBackend();
        using var engine = new AwaitableGpuTensorEngine(backend);
        // Opening the gate finishes the step in flight, and the execution's refusal of the next one, on this thread:
        // the plan adds no hop of its own, so the outcome must not wait for a thread pool the parallel suite saturates.
        var gate = new TaskCompletionSource<bool>();
        backend.Gate = gate.Task;
        plan.SetInputs(new[] { x });
        var running = plan.ExecuteAsync(engine).AsTask();
        int launched;
        try
        {
            await HostAwaitableBackend.WaitUntil(() => backend.Kernels > 0, running);
            launched = backend.Kernels;
            await Bounded(() => (suffix ?? prefix).Dispose());
            Assert.False(running.IsCompleted);
        }
        finally
        {
            gate.TrySetResult(true);
        }
        await Assert.ThrowsAsync<ObjectDisposedException>(() => running.WaitAsync(Bound));
        // The step in flight finished; none started after Dispose.
        Assert.Equal(launched, backend.Kernels);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => ((ICompiledPlan<float>)plan).ExecuteAsync(engine).AsTask());
    }
}
#endif
