// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>Device-resident storage a releasing engine can move to the host before it frees the backend.</summary>
internal interface IDeviceResultStorage
{
    /// <summary>
    /// When this storage's device copy lives on <paramref name="backend"/>: downloads it if the host copy is stale, then
    /// unbinds the device buffer, so the host array is the only copy, and returns the buffer for the caller to free.
    /// Otherwise does nothing and returns null. <paramref name="retirement"/> keeps the buffer reachable for the ops the
    /// caller is about to wait for.
    /// </summary>
    IGpuBuffer? EvacuateToHost(IDirectGpuBackend backend, BufferRetirement? retirement = null);

    /// <summary>Whether <paramref name="buffer"/> holds this storage's device copy.</summary>
    bool IsBoundTo(IGpuBuffer buffer);
}

/// <summary>
/// The device results a GPU engine handed out (results whose tensors own their buffers), held weakly, so releasing the
/// engine can download every one still alive before it lets go of the backend: a result read after the release returns
/// its values, and no result keeps device memory past its engine. On a shared backend nothing else would free it before
/// the garbage collector happened to run. A collected result costs nothing here beyond its slot until the next
/// compaction.
/// </summary>
/// <remarks>
/// <para>Registration is on the result path of every op, so it touches only the calling thread's shard: an
/// uncontended lock and one weak GC handle, no shared cache line between threads running ops in parallel. Each shard
/// compacts (frees the handles of collected results) when it doubles past its live count, and already at half that
/// growth once a garbage collection has run since its last compaction (only a collection can have emptied a slot), so
/// it stays proportional to the results alive rather than to how many were alive at the last compaction, amortized
/// O(1) per registration.</para>
/// <para>The weak handles are freed by <see cref="EvacuateAll"/>, by compaction, or by the shard's finalizer when an
/// engine is dropped without being disposed.</para>
/// </remarks>
internal sealed class DeviceResultRegistry
{
    private const int MinCompactAt = 64;

    private sealed class Shard
    {
        internal GCHandle[] Handles = new GCHandle[MinCompactAt];
        internal IDirectGpuBackend?[] Backends = new IDirectGpuBackend?[MinCompactAt];
        internal int Count;
        internal int CompactAt = MinCompactAt;
        // From this count on, a garbage collection since the last compaction triggers the next one.
        internal int RecheckAt = MinCompactAt;
        internal int CollectionsAtCompact = GC.CollectionCount(0);

        ~Shard()
        {
            for (int i = 0; i < Count; i++)
                if (Handles[i].IsAllocated) Handles[i].Free();
        }
    }

    private readonly ThreadLocal<Shard> _shards = new(() => new Shard(), trackAllValues: true);

    [ThreadStatic] private static DeviceResultRegistry? t_lastRegistry;
    [ThreadStatic] private static Shard? t_lastShard;

    /// <summary>Records <paramref name="storage"/>, whose device copy was just bound on <paramref name="backend"/>.</summary>
    public void Add(IDeviceResultStorage storage, IDirectGpuBackend backend)
    {
        var shard = ReferenceEquals(t_lastRegistry, this) ? t_lastShard! : ShardForThisThread(this);
        lock (shard)
        {
            if (shard.Count == shard.CompactAt
                || (shard.Count >= shard.RecheckAt && GC.CollectionCount(0) != shard.CollectionsAtCompact))
                Compact(shard);
            if (shard.Count == shard.Handles.Length)
            {
                Array.Resize(ref shard.Handles, shard.Count * 2);
                Array.Resize(ref shard.Backends, shard.Count * 2);
            }
            shard.Handles[shard.Count] = GCHandle.Alloc(storage, GCHandleType.Weak);
            shard.Backends[shard.Count] = backend;
            shard.Count++;
        }
    }

    // Static: it fills the thread's one-entry cache, which is per thread rather than per registry.
    private static Shard ShardForThisThread(DeviceResultRegistry registry)
    {
        var shard = registry._shards.Value!;
        t_lastRegistry = registry;
        t_lastShard = shard;
        return shard;
    }

    private static void Compact(Shard shard)
    {
        int live = 0;
        for (int i = 0; i < shard.Count; i++)
        {
            if (shard.Handles[i].Target is null)
            {
                shard.Handles[i].Free();
                continue;
            }
            shard.Handles[live] = shard.Handles[i];
            shard.Backends[live] = shard.Backends[i];
            live++;
        }
        for (int i = live; i < shard.Count; i++)
        {
            shard.Handles[i] = default;
            shard.Backends[i] = null;
        }
        shard.Count = live;
        shard.CompactAt = Math.Max(MinCompactAt, live * 2);
        shard.RecheckAt = live + Math.Max(MinCompactAt, live / 2);
        shard.CollectionsAtCompact = GC.CollectionCount(0);
    }

    /// <summary>The live entries across every thread's shard (a diagnostic for tests).</summary>
    internal int CountLive()
    {
        int live = 0;
        foreach (var shard in _shards.Values)
            lock (shard)
                for (int i = 0; i < shard.Count; i++)
                    if (shard.Handles[i].Target is not null) live++;
        return live;
    }

    /// <summary>The slots in use, live or collected-but-not-yet-compacted (a diagnostic for tests).</summary>
    internal int CountSlots()
    {
        int slots = 0;
        foreach (var shard in _shards.Values)
            lock (shard)
                slots += shard.Count;
        return slots;
    }

    /// <summary>
    /// Moves every live result's device copy to the host (see <see cref="IDeviceResultStorage.EvacuateToHost"/>) and
    /// frees every handle. Called by the releasing engine after its ops have drained and before it frees the backend.
    /// A result whose download fails keeps its error for the read that would have needed it; the rest still move.
    /// <paramref name="mayFree"/> is asked once, after every result was unbound and before any buffer is freed; when it
    /// answers false the buffers, which nothing references any more, are left to their finalizers. Null frees at once.
    /// An op of another engine that was writing a result in place binds its buffer again as it ends: that result keeps
    /// the buffer, which holds its newest values. <paramref name="free"/> releases a buffer of the given backend once the
    /// work queued on it can no longer use it; null disposes the buffer. Tensors borrowing a result's buffer move to the
    /// host too: those lent by <paramref name="lender"/>, or all of them when it is null; a buffer another one is still
    /// bound to stays, and goes with that tensor.
    /// </summary>
    public int EvacuateAll(Func<bool>? mayFree = null, Action<IDirectGpuBackend, IGpuBuffer>? free = null, long? lender = null)
    {
        int moved = 0;
        // Without a wait no other engine runs ops here, and this one's have drained.
        var retirements = new System.Collections.Generic.Dictionary<IDirectGpuBackend, BufferRetirement>(
            Autodiff.ReferenceEqualityComparer<IDirectGpuBackend>.Instance);
        BufferRetirement? RetirementOn(IDirectGpuBackend backend)
        {
            if (mayFree is null) return null;
            if (!retirements.TryGetValue(backend, out var retirement)) retirements[backend] = retirement = new BufferRetirement(backend);
            return retirement;
        }
        var unbound = new System.Collections.Generic.List<(IDeviceResultStorage Storage, IDirectGpuBackend Backend, IGpuBuffer Buffer)>();
        foreach (var shard in _shards.Values)
        {
            lock (shard)
            {
                for (int i = 0; i < shard.Count; i++)
                {
                    if (shard.Handles[i].Target is IDeviceResultStorage storage && shard.Backends[i] is { } backend)
                    {
                        try
                        {
                            if (storage.EvacuateToHost(backend, RetirementOn(backend)) is { } buffer) unbound.Add((storage, backend, buffer));
                            moved++;
                        }
                        catch (Exception ex) when (ex is InvalidOperationException or ObjectDisposedException
                                                       or NotSupportedException)
                        {
                            Trace.TraceWarning($"[DirectGpu] A device result could not be downloaded before the " +
                                               $"engine was released: {ex.Message}");
                        }
                    }
                    shard.Handles[i].Free();
                    shard.Handles[i] = default;
                    shard.Backends[i] = null;
                }
                shard.Count = 0;
                shard.CompactAt = MinCompactAt;
                shard.RecheckAt = MinCompactAt;
            }
        }
        if (unbound.Count == 0) return moved;
        foreach (var (_, owner, buffer) in unbound) BufferBorrowers.MoveToHost(buffer, lender, RetirementOn(owner));
        foreach (var retirement in retirements.Values) retirement.BeginWait();
        if (mayFree is not null && !mayFree())
        {
            foreach (var retirement in retirements.Values) retirement.Abandon();
            return moved;
        }
        foreach (var retirement in retirements.Values) retirement.End();
        foreach (var (storage, backend, buffer) in unbound)
        {
            if (storage.IsBoundTo(buffer) || BufferBorrowers.Any(buffer)) continue;
            try
            {
                if (free is null) buffer.Dispose();
                else free(backend, buffer);
            }
            catch (Exception ex) when (ex is InvalidOperationException or ObjectDisposedException or NotSupportedException)
            {
                Trace.TraceWarning($"[DirectGpu] A device result's buffer could not be freed when the engine was released: {ex.Message}");
            }
        }
        return moved;
    }
}
