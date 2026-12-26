// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// What a released engine or plan may free on a device other engines share, on a mock device: these run on every lane.
/// A freed buffer is overwritten, so a value read from one shows.
/// </summary>
public class SharedDeviceReleaseTests
{
    private const float Marker = -98765f;
    private static readonly float[] Values = { 1f, 2f, 3f, 4f, 5f, 6f };

    private sealed class DeviceBuffer : IGpuBuffer
    {
        internal DeviceBuffer(float[] data) => Data = data;
        internal float[] Data { get; }
        internal bool FailDispose { get; set; }
        internal int Disposals { get; private set; }
        public int Size => Data.Length;
        public long SizeInBytes => 4L * Data.Length;
        public GpuElementType ElementType => GpuElementType.Float32;
        public IntPtr Handle { get; } = new(1);

        public void Dispose()
        {
            Disposals++;
            for (int i = 0; i < Data.Length; i++) Data[i] = Marker;
            if (FailDispose) throw new InvalidOperationException("free failed");
        }
    }

    private sealed class Device : AiDotNet.Tensors.Engines.Gpu.DelegatingGpuBackend
    {
        internal Device() : base(MockDirectGpuBackend.Create(new MockBackendState())) { }
        internal int Downloads { get; private set; }

        public override float[] DownloadBuffer(IGpuBuffer buffer)
        {
            Downloads++;
            return (float[])((DeviceBuffer)buffer).Data.Clone();
        }
    }

    private static (Tensor<float> Result, DeviceBuffer Buffer) ResultOf(DirectGpuTensorEngine engine, IDirectGpuBackend device)
    {
        var buffer = new DeviceBuffer((float[])Values.Clone());
        var result = Tensor<float>.FromGpuBuffer(device, buffer, new[] { 2, 3 });
        engine.TrackOwnedResult(result, device);
        return (result, buffer);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Borrowers_keep_their_values_when_the_results_engine_is_released(bool lentByAnotherEngine)
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        using var peer = new DirectGpuTensorEngine(direct);
        var engine = new DirectGpuTensorEngine(direct);
        var (result, buffer) = ResultOf(engine, device);
        var borrower = (lentByAnotherEngine ? peer : engine).ReshapeGpu(result, new[] { 3, 2 });

        engine.Dispose();

        Assert.Equal(lentByAnotherEngine ? 0 : 1, buffer.Disposals);
        Assert.Equal(Values, borrower.ToArray());
        Assert.Equal(Values, result.ToArray());
    }

    [Fact]
    public void A_borrower_bound_to_something_else_no_longer_holds_the_buffer()
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        using var peer = new DirectGpuTensorEngine(direct);
        var engine = new DirectGpuTensorEngine(direct);
        var (result, buffer) = ResultOf(engine, device);
        var borrower = peer.ReshapeGpu(result, new[] { 3, 2 });
        Assert.True(BufferBorrowers.Any(buffer));
        borrower._gpuBuffer = null;
        Assert.False(BufferBorrowers.Any(buffer));
        engine.Dispose();
        Assert.Equal(1, buffer.Disposals);
        GC.KeepAlive(result);
    }

    // A step aliases the same buffers over and over.
    [Fact]
    public void Lending_the_same_buffer_repeatedly_keeps_counting_the_live_borrowers()
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        using var engine = new DirectGpuTensorEngine(direct);
        var (result, buffer) = ResultOf(engine, device);
        var kept = engine.ReshapeGpu(result, new[] { 6 });
        for (int i = 0; i < 100; i++) engine.ReshapeGpu(result, new[] { 3, 2 })._gpuBuffer = null;
        Assert.True(BufferBorrowers.Any(buffer));
        BufferBorrowers.MoveToHost(buffer, engine.LenderId);
        Assert.False(BufferBorrowers.Any(buffer));
        Assert.Equal(Values, kept.ToArray());
    }

    // An op of another engine picked the output's buffer up before the plan's release; it reads it once the release waits.
    [Fact]
    public void A_plans_buffers_are_freed_only_after_a_peers_running_op()
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        using var peer = new DirectGpuTensorEngine(direct);
        using var engine = new DirectGpuTensorEngine(direct);
        var slot = new DeviceBuffer((float[])Values.Clone());
        var gradient = new DeviceBuffer((float[])Values.Clone());
        var pool = engine.CreateScratchPool();
        pool.Slots[1] = slot;
        var output = Tensor<float>.FromGpuBuffer(device, slot, new[] { 6 });
        float[][]? read = null;
        bool released = false, waited = false;
        using var running = new ManualResetEventSlim();
        var op = new Thread(() =>
        {
            using (peer.EnterGpuOp())
            {
                running.Set();
                SpinWait.SpinUntil(() => peer.OpWaitersForTests > 0 || Volatile.Read(ref released), TimeSpan.FromSeconds(60));
                waited = !Volatile.Read(ref released);
                read = new[] { device.DownloadBuffer(slot), device.DownloadBuffer(gradient) };
            }
        });
        op.Start();
        running.Wait();
        StepScratchRelease.Run(engine, pool, new[] { gradient }, () => new[] { output }, TimeSpan.FromSeconds(60));
        Volatile.Write(ref released, true);
        op.Join();

        Assert.True(waited);
        Assert.All(read!, values => Assert.Equal(Values, values));
        Assert.Equal((1, 1), (slot.Disposals, gradient.Disposals));
        Assert.Equal(Values, output.ToArray());
    }

    // Reading one back costs a download per parameter whenever a plan retires, and a finished run seldom reads them.
    [Fact]
    public void Only_results_in_the_plans_memory_are_read_back()
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        using var engine = new DirectGpuTensorEngine(direct);
        var pooled = new DeviceBuffer((float[])Values.Clone());
        var own = new DeviceBuffer((float[])Values.Clone());
        var inPool = Tensor<float>.FromGpuBuffer(device, pooled, new[] { 6 });
        var kept = Tensor<float>.FromGpuBuffer(device, own, new[] { 6 });

        StepScratchRelease.Run(engine, null, new[] { pooled },
            () => new[] { inPool, kept }, TimeSpan.FromSeconds(60));

        Assert.Equal((1, 0), (pooled.Disposals, own.Disposals));
        Assert.Equal(1, device.Downloads);
        Assert.Same(own, kept._gpuBuffer);
        Assert.Equal(Values, inPool.ToArray());
        Assert.Equal(Values, kept.ToArray());
    }

    [Fact]
    public void A_plans_buffers_are_left_alone_when_an_op_does_not_end_in_time()
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        using var peer = new DirectGpuTensorEngine(direct);
        using var engine = new DirectGpuTensorEngine(direct);
        var slot = new DeviceBuffer((float[])Values.Clone());
        var gradient = new DeviceBuffer((float[])Values.Clone());
        var pool = engine.CreateScratchPool();
        pool.Slots[1] = slot;
        using var running = new ManualResetEventSlim();
        using var finish = new ManualResetEventSlim();
        var op = new Thread(() =>
        {
            using (peer.EnterGpuOp())
            {
                running.Set();
                finish.Wait();
            }
        });
        op.Start();
        running.Wait();
        StepScratchRelease.Run(engine, pool, new[] { gradient }, Enumerable.Empty<Tensor<float>>, TimeSpan.FromMilliseconds(20));
        finish.Set();
        op.Join();
        Assert.Equal((0, 0), (slot.Disposals, gradient.Disposals));
        Assert.Empty(pool.AllBuffers());
    }

    // Inside an op the release cannot wait for the others: it returns at once instead of running into the timeout.
    [Fact]
    public void A_plan_released_inside_an_op_does_not_wait()
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        using var engine = new DirectGpuTensorEngine(direct);
        var gradient = new DeviceBuffer((float[])Values.Clone());
        var clock = System.Diagnostics.Stopwatch.StartNew();
        using (engine.EnterGpuOp())
            StepScratchRelease.Run(engine, null, new[] { gradient }, Enumerable.Empty<Tensor<float>>, TimeSpan.FromMinutes(5));
        Assert.True(clock.Elapsed < TimeSpan.FromMinutes(1));
        Assert.Equal(0, gradient.Disposals);
    }

    // Runs body in an op of peer, released's owner being released meanwhile: middle is called once the release waits for it.
    private static void ReleaseDuringAnOp(DirectGpuTensorEngine peer, Action release, Action begin, Action middle)
    {
        Exception? failure = null;
        using var running = new ManualResetEventSlim();
        var op = new Thread(() =>
        {
            try
            {
                using (peer.EnterGpuOp())
                {
                    try { begin(); }
                    finally { running.Set(); }
                    Assert.True(SpinWait.SpinUntil(() => peer.OpWaitersForTests > 0, TimeSpan.FromSeconds(60)), "No release waited.");
                    middle();
                }
            }
            catch (Exception ex) { failure = ex; }
        }) { IsBackground = true };
        op.Start();
        Assert.True(running.Wait(TimeSpan.FromSeconds(60)));
        release();
        Assert.True(op.Join(TimeSpan.FromSeconds(120)));
        if (failure is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(failure).Throw();
    }

    // An op asks a tensor for its buffer at every use, so also after the release unbound it.
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_running_op_can_ask_again_for_a_buffer_that_is_being_released(bool planOutput)
    {
        var device = new Device();
        var other = new Device();
        using var direct = new DirectGpuEngine(device);
        using var otherDirect = new DirectGpuEngine(other);
        using var peer = new DirectGpuTensorEngine(direct);
        using var foreign = new DirectGpuTensorEngine(otherDirect);
        var engine = new DirectGpuTensorEngine(direct);
        var (result, buffer) = planOutput ? default : ResultOf(engine, device);
        var pool = engine.CreateScratchPool();
        if (planOutput)
        {
            buffer = new DeviceBuffer((float[])Values.Clone());
            pool.Slots[1] = buffer;
            result = Tensor<float>.FromGpuBuffer(device, buffer, new[] { 2, 3 });
        }
        IGpuBuffer? before = null, again = null;
        float[]? read = null;
        Exception? later = null, elsewhere = null;
        ReleaseDuringAnOp(peer,
            () =>
            {
                if (planOutput) StepScratchRelease.Run(engine, pool, null, () => new[] { result }, TimeSpan.FromSeconds(60));
                else engine.Dispose();
            },
            () => before = result.Buffer,
            () =>
            {
                again = result.Buffer;
                read = device.DownloadBuffer(again);
                // An op that began after the wait did is not waited for, and one on another device never is.
                later = OnAnotherThread(() => { using (peer.EnterGpuOp()) _ = result.Buffer; });
                elsewhere = OnAnotherThread(() => { using (foreign.EnterGpuOp()) _ = result.Buffer; });
            });

        Assert.Same(before, again);
        Assert.Equal(Values, read);
        Assert.IsType<InvalidOperationException>(later);
        Assert.IsType<InvalidOperationException>(elsewhere);
        Assert.Equal(1, buffer.Disposals);
        using (peer.EnterGpuOp()) Assert.Throws<InvalidOperationException>(() => result.Buffer);
        Assert.Equal(Values, result.ToArray());
        engine.Dispose();
    }

    private static Exception? OnAnotherThread(Action action)
    {
        Exception? failure = null;
        var thread = new Thread(() => { try { action(); } catch (Exception ex) { failure = ex; } });
        thread.Start();
        thread.Join();
        return failure;
    }

    // An optimizer step of another engine, for example.
    [Fact]
    public void A_write_in_place_during_the_release_is_kept()
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        using var peer = new DirectGpuTensorEngine(direct);
        var engine = new DirectGpuTensorEngine(direct);
        var (result, buffer) = ResultOf(engine, device);
        DeviceBuffer? target = null;
        ReleaseDuringAnOp(peer, engine.Dispose, () => target = (DeviceBuffer)result.Buffer, () =>
        {
            for (int i = 0; i < target!.Data.Length; i++) target.Data[i] *= 10f;
            result.MarkModified(syncPoint: null);
        });
        Assert.Equal(0, buffer.Disposals);
        Assert.Equal(Values.Select(v => v * 10f).ToArray(), result.ToArray());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void A_plans_buffer_stays_while_another_plans_tensor_is_bound_to_it(bool samePlan)
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        using var engine = new DirectGpuTensorEngine(direct);
        var slot = new DeviceBuffer((float[])Values.Clone());
        var pool = engine.CreateScratchPool();
        var otherPool = engine.CreateScratchPool();
        pool.Slots[1] = slot;
        var bound = Tensor<float>.FromGpuBuffer(device, new DeviceBuffer(new float[6]), new[] { 6 });
        bound._gpuBuffer = slot;
        bound.NoteBorrowedBuffer(engine.LenderId, samePlan ? pool : otherPool);

        StepScratchRelease.Run(engine, pool, null, Enumerable.Empty<Tensor<float>>, TimeSpan.FromSeconds(60));

        Assert.Equal(samePlan ? 1 : 0, slot.Disposals);
        GC.KeepAlive(bound);
        GC.KeepAlive(otherPool);
    }

    // A slice uploaded on its own holds only its elements: its vector has no device copy to bring home.
    [Fact]
    public void A_borrowing_slice_moves_to_the_host_with_its_own_elements()
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        using var engine = new DirectGpuTensorEngine(direct);
        var whole = new Tensor<float>(Enumerable.Repeat(7f, 12).ToArray(), new[] { 4, 3 });
        var slice = whole.Slice(0, 1, 3);
        Assert.False(slice.CoversWholeVector);
        var packed = new DeviceBuffer((float[])Values.Clone());
        slice._gpuBuffer = packed;
        slice._gpuBackend = device;
        slice._gpuBufferVersion = slice.GpuCacheVersion;
        slice.NoteBorrowedBuffer(engine.LenderId);
        Assert.True(BufferBorrowers.Any(packed));

        BufferBorrowers.MoveToHost(packed, engine.LenderId);

        Assert.False(BufferBorrowers.Any(packed));
        Assert.Equal(Values, slice.ToArray());
        Assert.Equal(new[] { 7f, 7f, 7f }.Concat(Values).Concat(new[] { 7f, 7f, 7f }).ToArray(), whole.ToArray());
    }

    // A closed engine that owns its device may be freeing that device right now.
    [Fact]
    public void A_plan_released_after_the_engine_that_owns_the_device_does_not_touch_it()
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        var engine = new DirectGpuTensorEngine(direct);
        engine.Dispose();
        typeof(DirectGpuTensorEngine).GetField("_ownsDirectGpu", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
            .SetValue(engine, true);
        var gradient = new DeviceBuffer((float[])Values.Clone());
        var bound = Tensor<float>.FromGpuBuffer(device, gradient, new[] { 6 });
        StepScratchRelease.Run(engine, null, new[] { gradient }, () => new[] { bound }, TimeSpan.FromSeconds(60));
        Assert.Equal((0, 0), (gradient.Disposals, device.Downloads));
        Assert.Same(gradient, bound._gpuBuffer);
    }

    [Fact]
    public void One_buffer_that_cannot_be_freed_does_not_keep_the_plans_others()
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        using var engine = new DirectGpuTensorEngine(direct);
        var buffers = Enumerable.Range(0, 4).Select(i => new DeviceBuffer((float[])Values.Clone()) { FailDispose = i % 2 == 0 }).ToArray();
        var pool = engine.CreateScratchPool();
        pool.Slots[1] = buffers[0];
        pool.Slots[2] = buffers[1];
        var lent = new DeviceBuffer((float[])Values.Clone());
        pool.Slots[3] = lent;
        var borrower = Tensor<float>.FromGpuBuffer(device, lent, new[] { 6 }, ownsBuffer: false);

        StepScratchRelease.Run(engine, pool, new[] { buffers[2], buffers[3] }, Enumerable.Empty<Tensor<float>>, TimeSpan.FromSeconds(60));

        Assert.All(buffers, buffer => Assert.Equal(1, buffer.Disposals));
        Assert.Equal(0, lent.Disposals);   // a tensor outside the plan reads it
        Assert.Equal(Values, borrower.ToArray());
    }

    [Fact]
    public void Two_engines_with_pending_results_can_be_released_at_the_same_time()
    {
        var device = new Device();
        using var direct = new DirectGpuEngine(device);
        for (int round = 0; round < 50; round++)
        {
            var engines = new[] { new DirectGpuTensorEngine(direct), new DirectGpuTensorEngine(direct) };
            var results = engines.Select(engine => ResultOf(engine, device)).ToArray();
            var released = new bool[2];
            using var together = new Barrier(2);
            var threads = Enumerable.Range(0, 2).Select(i => new Thread(() =>
            {
                together.SignalAndWait();
                released[i] = engines[i].TryCloseAndDispose(TimeSpan.FromSeconds(60));
            })).ToArray();
            foreach (var thread in threads) thread.Start();
            foreach (var thread in threads) Assert.True(thread.Join(TimeSpan.FromSeconds(50)), "The releases wait for each other.");
            Assert.All(released, Assert.True);
            Assert.All(results, result => Assert.Equal(1, result.Buffer.Disposals));
            Assert.All(results, result => Assert.Equal(Values, result.Result.ToArray()));
        }
    }
}
