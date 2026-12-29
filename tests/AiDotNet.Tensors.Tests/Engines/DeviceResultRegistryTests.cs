// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.DirectGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

/// <summary>
/// The weak registry a releasing GPU engine downloads its live results through: no device needed, so these run on
/// every lane.
/// </summary>
public class DeviceResultRegistryTests
{
    private sealed class FakeStorage : IDeviceResultStorage
    {
        internal readonly List<IDirectGpuBackend> EvacuatedFrom = new();
        internal bool Throw;

        internal IGpuBuffer? Buffer;

        public IGpuBuffer? EvacuateToHost(IDirectGpuBackend backend, BufferRetirement? retirement)
        {
            if (Throw) throw new InvalidOperationException("download failed");
            EvacuatedFrom.Add(backend);
            Bound = null;
            return Buffer;
        }

        internal IGpuBuffer? Bound;
        public bool IsBoundTo(IGpuBuffer buffer) => ReferenceEquals(Bound, buffer);
    }

    // Any backend object will do: the registry only hands it back.
    private static IDirectGpuBackend Backend() =>
#if NETFRAMEWORK
        // RuntimeHelpers.GetUninitializedObject is .NET 5+; the formatter one is the net471 equivalent.
        (IDirectGpuBackend)System.Runtime.Serialization.FormatterServices.GetUninitializedObject(typeof(AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend));
#else
        (IDirectGpuBackend)RuntimeHelpers.GetUninitializedObject(typeof(AiDotNet.Tensors.Engines.DirectGpu.CUDA.CudaBackend));
#endif

    [Fact]
    public void A_release_moves_every_live_result_from_the_backend_it_was_bound_on()
    {
        var registry = new DeviceResultRegistry();
        var first = Backend();
        var second = Backend();
        var a = new FakeStorage();
        var b = new FakeStorage();
        registry.Add(a, first);
        registry.Add(b, second);

        Assert.Equal(2, registry.EvacuateAll());
        Assert.Equal(new[] { first }, a.EvacuatedFrom);
        Assert.Equal(new[] { second }, b.EvacuatedFrom);
        Assert.Equal(0, registry.CountLive());
        GC.KeepAlive(a);
        GC.KeepAlive(b);
    }

    // Results registered on other threads (ops run in parallel) are moved too.
    [Fact]
    public void A_release_moves_results_registered_on_other_threads()
    {
        var registry = new DeviceResultRegistry();
        var backend = Backend();
        var storages = new FakeStorage[8];
        for (int i = 0; i < storages.Length; i++) storages[i] = new FakeStorage();
        Parallel.For(0, storages.Length, new ParallelOptions { MaxDegreeOfParallelism = 8 },
            i => registry.Add(storages[i], backend));

        Assert.Equal(storages.Length, registry.EvacuateAll());
        foreach (var storage in storages) Assert.Single(storage.EvacuatedFrom);
    }

    // A collected result costs only its slot until the next compaction: the registry stays proportional to the live
    // results however many were registered.
    [Fact]
    public void Collected_results_are_compacted_away()
    {
        var registry = new DeviceResultRegistry();
        var backend = Backend();
        var kept = new FakeStorage();
        registry.Add(kept, backend);
        AddDropped(registry, backend, 10_000);
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        // 10,001 slots put the next compaction at 16,384; crossing it frees the 10,000 collected ones.
        AddDropped(registry, backend, 7_000);

        Assert.True(registry.CountSlots() <= 7_001, $"{registry.CountSlots()} slots for at most 7,001 live results");
        Assert.Equal(1, CountEvacuated(registry, kept));
        GC.KeepAlive(kept);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void AddDropped(DeviceResultRegistry registry, IDirectGpuBackend backend, int count)
    {
        for (int i = 0; i < count; i++) registry.Add(new FakeStorage(), backend);
    }

    private static int CountEvacuated(DeviceResultRegistry registry, FakeStorage kept)
    {
        registry.EvacuateAll();
        return kept.EvacuatedFrom.Count;
    }

    // One result's failed download leaves its error for the read that needs it; the others still move.
    [Fact]
    public void A_failed_download_does_not_stop_the_others()
    {
        var registry = new DeviceResultRegistry();
        var backend = Backend();
        var failing = new FakeStorage { Throw = true };
        var fine = new FakeStorage();
        registry.Add(failing, backend);
        registry.Add(fine, backend);

        Assert.Equal(1, registry.EvacuateAll());
        Assert.Single(fine.EvacuatedFrom);
        GC.KeepAlive(failing);
    }

    private sealed class FakeBuffer : IGpuBuffer
    {
        internal int Disposals;
        internal bool Throw;
        public int Size => 1;
        public long SizeInBytes => 4;
        public GpuElementType ElementType => GpuElementType.Float32;
        public IntPtr Handle => new(1);
        public void Dispose()
        {
            Disposals++;
            if (Throw) throw new InvalidOperationException("free failed");
        }
    }

    // The others are unbound by then: nothing would free them before the garbage collector did.
    [Fact]
    public void A_failed_free_does_not_stop_the_others()
    {
        var registry = new DeviceResultRegistry();
        var backend = Backend();
        var storages = new[] { new FakeBuffer { Throw = true }, new FakeBuffer() }.Select(buffer => new FakeStorage { Buffer = buffer }).ToArray();
        foreach (var storage in storages) registry.Add(storage, backend);

        Assert.Equal(2, registry.EvacuateAll());
        Assert.All(storages, storage => Assert.Equal(1, ((FakeBuffer)storage.Buffer!).Disposals));
    }

    private sealed class RetiringStorage : IDeviceResultStorage, IDeviceBufferHolder
    {
        internal IGpuBuffer Buffer = new FakeBuffer();

        public IGpuBuffer? EvacuateToHost(IDirectGpuBackend backend, BufferRetirement? retirement)
        {
            var buffer = Buffer;
            retirement?.Add(this, buffer);
            Buffer = null!;
            return buffer;
        }

        public bool IsBoundTo(IGpuBuffer buffer) => ReferenceEquals(Buffer, buffer);
        public IGpuBuffer? HeldBuffer => Buffer;
    }

    // When the wait times out nothing is freed there, so each buffer goes with its own result: a result still in use
    // must not keep the others and their buffers.
    [Fact]
    public void After_a_wait_that_timed_out_a_result_keeps_only_its_own_buffer()
    {
        var registry = new DeviceResultRegistry();
        var backend = Backend();
        var kept = new RetiringStorage();
        registry.Add(kept, backend);
        var droppedBuffer = AddOneAndRelease(registry, backend);

        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        Assert.False(droppedBuffer.IsAlive);
        GC.KeepAlive(kept);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference AddOneAndRelease(DeviceResultRegistry registry, IDirectGpuBackend backend)
    {
        var dropped = new RetiringStorage();
        var buffer = new WeakReference(dropped.Buffer);
        registry.Add(dropped, backend);
        // The registry owns weak handles. Both results belong to the caller
        // until evacuation, even if the GC runs between Add and EvacuateAll.
        GC.Collect();
        Assert.Equal(2, registry.EvacuateAll(() => false));
        GC.KeepAlive(dropped);
        return buffer;
    }

    // On a shared backend the buffers are freed only once other engines' running ops are done, and that is asked after
    // the results were unbound; when it cannot be established they are left alone.
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void Buffers_are_freed_after_every_result_was_unbound_and_only_if_allowed(bool allowed)
    {
        var registry = new DeviceResultRegistry();
        var backend = Backend();
        var a = new FakeStorage { Buffer = new FakeBuffer() };
        var b = new FakeStorage { Buffer = new FakeBuffer() };
        registry.Add(a, backend);
        registry.Add(b, backend);
        int asked = 0;

        registry.EvacuateAll(() =>
        {
            asked++;
            Assert.Single(a.EvacuatedFrom);
            Assert.Single(b.EvacuatedFrom);
            Assert.Equal(0, ((FakeBuffer)a.Buffer!).Disposals + ((FakeBuffer)b.Buffer!).Disposals);
            return allowed;
        });

        Assert.Equal(1, asked);
        Assert.Equal(allowed ? 1 : 0, ((FakeBuffer)a.Buffer!).Disposals);
        Assert.Equal(allowed ? 1 : 0, ((FakeBuffer)b.Buffer!).Disposals);
    }

    // Another engine's op was writing one of the results in place and bound its buffer again as it ended: the buffer holds
    // the result's newest values, so freeing it would lose them.
    [Fact]
    public void A_buffer_bound_again_while_waiting_is_kept_and_the_others_go_through_their_backend()
    {
        var registry = new DeviceResultRegistry();
        var backend = Backend();
        var rewritten = new FakeStorage { Buffer = new FakeBuffer() };
        var idle = new FakeStorage { Buffer = new FakeBuffer() };
        registry.Add(rewritten, backend);
        registry.Add(idle, backend);
        var freed = new List<(IDirectGpuBackend, IGpuBuffer)>();

        registry.EvacuateAll(() =>
        {
            rewritten.Bound = rewritten.Buffer;
            return true;
        }, (owner, buffer) => freed.Add((owner, buffer)));

        Assert.Equal(new[] { (backend, idle.Buffer!) }, freed);
        Assert.Equal(0, ((FakeBuffer)rewritten.Buffer!).Disposals + ((FakeBuffer)idle.Buffer!).Disposals);
    }
}
