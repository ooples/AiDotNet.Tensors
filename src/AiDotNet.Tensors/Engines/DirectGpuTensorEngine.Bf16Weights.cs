// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.Gpu;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Weights stored in the streaming pool's bf16 encoding stay bf16 on the device. Without this, every op read a bf16
/// streaming weight through its fp32 host view: materialized on the host, uploaded at 4 bytes per element and cached
/// keyed on an array the pool replaces when it sheds the weight, so a model in bf16 needed its full fp32 size on the
/// device (a 6.9B-parameter mixture-of-experts model: 27.6 GB against a 24 GB card) and re-uploaded on every re-materialization. Here the weight's
/// bf16 bytes are uploaded once (2 bytes per element) and each op that reads it gets an fp32 temporary widened on the
/// device. Widening is exact, so the op sees exactly the values the CPU engine sees for the same weight.
/// <para>
/// <see cref="Bf16WeightDeviceBudgetBytes"/> bounds the device bytes these copies hold. Unbounded, a model whose bf16
/// weights exceed the card cannot run at all (the same model: 13.85 GB of bf16 weights against a 12 GB card). Bounded,
/// the least recently used copies are released to admit a new one, and an evicted weight is uploaded again from the
/// host store on its next use. Values are unchanged; only the upload traffic grows.
/// </para>
/// <para>
/// A forward reads its weights in the same order every pass, and least-recently-used eviction then keeps none of them
/// (each copy is evicted before its next use). <see cref="Bf16WeightResidencyPolicy"/> =
/// <see cref="Bf16WeightResidency.KeepAdmitted"/> keeps the copies admitted while the budget had room and streams the
/// rest on each use, so a budget of a fraction f of the weights saves f of the traffic. On a backend that streams
/// (<see cref="IBf16WeightStreamBackend"/>), a streamed weight is copied on a copy stream into a reused device slot while
/// the device computes, instead of a synchronous upload that waited for every queued kernel.
/// </para>
/// </summary>
public partial class DirectGpuTensorEngine
{
    internal sealed class Bf16DeviceWeight
    {
        internal IGpuBuffer Bits = null!;
        internal IDirectGpuBackend Backend = null!;
        internal long PoolHandle;
        internal int Length;
        internal long Bytes;
        internal bool Released;
        // Ops that read this copy and are not queued yet (a Bf16WeightBits lease, or a widen being launched). Eviction
        // skips the copy while positive, and any other release is deferred to the last unpin (RetirePending).
        internal int Pins;
        internal bool RetirePending;
        internal WeakReference<object> Key = null!;
        internal LinkedListNode<Bf16DeviceWeight>? Node;
    }

    // Replaced (not cleared: ConditionalWeakTable has no Clear on .NET Framework) when the engine is disposed.
    private ConditionalWeakTable<object, Bf16DeviceWeight> _bf16Weights = new();
    // Every device copy this engine made, most recently used first: the eviction order under a budget, and the list
    // Dispose frees. The list holds its copies strongly, so a copy whose weight has been collected is released by the
    // next upload (ReleaseCollectedBf16Copies), before any live copy is evicted, or by Dispose; until then its bytes
    // stay counted in Bf16WeightDeviceBytes.
    private readonly LinkedList<Bf16DeviceWeight> _bf16Lru = new();
    private readonly object _bf16WeightsLock = new();
    private long _bf16WeightBytesUploaded, _bf16WeightDeviceBytes, _bf16WeightEvictions, _bf16WeightDeviceBudget;
    private long _bf16WeightBytesStreamed;
    private int _bf16WeightResidency;
    // Uploads in flight outside the lock: their bytes are already counted in _bf16WeightDeviceBytes (reserved).
    private int _bf16UploadsInFlight;
    // The bytes of those uploads: admitted but not yet allocated, so the driver's free memory does not show them yet
    // (guarded by _bf16WeightsLock). The headroom check subtracts them, or concurrent misses could each see the same
    // free memory and together take the headroom.
    private long _bf16UploadingBytes;
    // Copies released while pinned: out of the eviction order, but their bytes stay counted until the last unpin.
    private int _bf16RetiredPinned;

    /// <summary>The bf16 device copy this engine holds for <paramref name="weight"/>, or null (diagnostics, tests).</summary>
    internal IGpuBuffer? Bf16DeviceCopyOf(object weight)
    {
        lock (_bf16WeightsLock)
            return _bf16Weights.TryGetValue(weight, out var entry) ? entry.Bits : null;
    }

    /// <summary>
    /// Device bytes the bf16 copies of streamed weights may hold; 0 (the default) means unbounded. A lowered budget takes
    /// effect at the next upload. What happens to a weight the budget has no room for depends on
    /// <see cref="Bf16WeightResidencyPolicy"/>:
    /// <list type="bullet">
    /// <item><see cref="Bf16WeightResidency.LeastRecentlyUsed"/>: the least recently used copies are released until the
    /// new one fits, and it is kept. A single weight larger than the budget is still kept, after every other unpinned
    /// copy is released.</item>
    /// <item><see cref="Bf16WeightResidency.KeepAdmitted"/>: the copies already admitted stay, and the weight is
    /// streamed for this use and not kept; nothing is evicted for it. A weight larger than the budget is always
    /// streamed.</item>
    /// </list>
    /// Under either policy, a use whose copies in flight (read by ops not yet queued) leave no room streams its weight.
    /// <para>
    /// The budget covers the kept copies only. A backend that streams weights on a copy stream also holds up to four
    /// device slots, each the size of the largest weight streamed through it and kept for reuse (reported by
    /// <see cref="Bf16WeightStreamSlotBytes"/>), and page-locked host staging allocated on demand in 16 MiB chunks, as
    /// many as the largest streamed weight needs and at most eight (128 MiB); leave room for them when the budget is
    /// sized to the device.
    /// </para>
    /// </summary>
    public long Bf16WeightDeviceBudgetBytes
    {
        get => Interlocked.Read(ref _bf16WeightDeviceBudget);
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), "The budget must be 0 (unbounded) or positive.");
            Interlocked.Exchange(ref _bf16WeightDeviceBudget, value);
        }
    }

    /// <summary>
    /// Device bytes that must stay free beyond the bf16 copies, for the forward's own allocations (activations, logits,
    /// widened fp32 temporaries, top-K scratch). Negative (the default): max(1 GiB, total / 8). Internal: the budget is
    /// a ceiling for the copies; this keeps them from pushing the card past its memory (WDDM pages instead of failing).
    /// </summary>
    internal long Bf16DeviceHeadroomBytes { get; set; } = -1;

    /// <summary>Free and total device bytes in place of the driver's (tests); null reads the backend.</summary>
    internal Func<(long Free, long Total)>? Bf16DeviceMemoryProbe { get; set; }

    /// <summary>
    /// Which bf16 copies stay on the device under <see cref="Bf16WeightDeviceBudgetBytes"/>: the least recently used are
    /// evicted (the default), or the copies admitted while the budget had room are kept and the other weights are
    /// streamed on each use (<see cref="Bf16WeightResidency.KeepAdmitted"/>). Takes effect at the next upload.
    /// </summary>
    public Bf16WeightResidency Bf16WeightResidencyPolicy
    {
        get => (Bf16WeightResidency)Volatile.Read(ref _bf16WeightResidency);
        set
        {
            if (value != Bf16WeightResidency.LeastRecentlyUsed && value != Bf16WeightResidency.KeepAdmitted)
                throw new ArgumentOutOfRangeException(nameof(value), value, "Unknown bf16 weight residency policy.");
            Volatile.Write(ref _bf16WeightResidency, (int)value);
        }
    }

    /// <summary>Bytes of bf16 weight data streamed (uploaded for one use, not kept): under
    /// <see cref="Bf16WeightResidency.KeepAdmitted"/>, or when the copies an op in flight reads leave the budget no room.</summary>
    public long Bf16WeightBytesStreamed => Interlocked.Read(ref _bf16WeightBytesStreamed);

    /// <summary>Device bytes currently held by bf16 copies of streamed weights.</summary>
    public long Bf16WeightDeviceBytes => Interlocked.Read(ref _bf16WeightDeviceBytes);

    /// <summary>
    /// Device bytes held by the backend's weight-streaming slots (outside <see cref="Bf16WeightDeviceBudgetBytes"/>):
    /// each slot keeps the size of the largest weight it has carried. 0 on a backend that does not stream.
    /// </summary>
    public long Bf16WeightStreamSlotBytes
        => QueryBackend is IBf16WeightStreamBackend streamer ? streamer.StreamSlotBytes : 0;

    /// <summary>bf16 weight copies released to stay within <see cref="Bf16WeightDeviceBudgetBytes"/>.</summary>
    public long Bf16WeightEvictions => Interlocked.Read(ref _bf16WeightEvictions);

    // Caller holds _bf16WeightsLock. The copy leaves the table and the eviction order at once, so no later use finds it.
    // A pinned copy is still to be read by an op that is not queued yet: its buffer goes at the last unpin
    // (UnpinBf16Copy). Otherwise any op that read it is queued, so the buffer is released in queue order. force (engine
    // teardown: the engine is closed to ops) releases a pinned copy too.
    private void ReleaseBf16Copy(Bf16DeviceWeight entry, bool queued, bool force = false)
    {
        if (entry.Node is not null) { _bf16Lru.Remove(entry.Node); entry.Node = null; }
        if (entry.Key.TryGetTarget(out var key) && _bf16Weights.TryGetValue(key, out var current) && ReferenceEquals(current, entry))
            _bf16Weights.Remove(key);
        if (entry.Released) return;
        if (entry.Pins > 0 && !force)
        {
            if (!entry.RetirePending) { entry.RetirePending = true; _bf16RetiredPinned++; }
            return;
        }
        if (entry.RetirePending) { entry.RetirePending = false; _bf16RetiredPinned--; }
        entry.Released = true;
        if (queued) DisposeBufferAfterQueuedUse(entry.Backend, entry.Bits);
        else entry.Bits.Dispose();
        Interlocked.Add(ref _bf16WeightDeviceBytes, -entry.Bytes);
    }

    // Caller holds _bf16WeightsLock. Releases the copies whose weight has been collected. Linear in the copies held; it
    // runs once per upload, and an upload copies the whole weight to the device.
    private void ReleaseCollectedBf16Copies()
    {
        for (var node = _bf16Lru.First; node is not null;)
        {
            var next = node.Next;
            if (!node.Value.Key.TryGetTarget(out _)) ReleaseBf16Copy(node.Value, queued: true);
            node = next;
        }
    }

    // Free and total device bytes (the probe, else the backend's driver query); false when neither can say.
    private bool TryBf16DeviceMemory(IDirectGpuBackend backend, out long free, out long total)
    {
        if (Bf16DeviceMemoryProbe is { } probe)
        {
            (free, total) = probe();
            return total > 0;
        }
        if (backend is DirectGpu.IDeviceMemoryPressure pressure && pressure.TryGetDeviceMemory(out ulong f, out ulong t) && t > 0)
        {
            free = (long)Math.Min(f, (ulong)long.MaxValue);
            total = (long)Math.Min(t, (ulong)long.MaxValue);
            return true;
        }
        free = total = 0;
        return false;
    }

    private long Bf16DeviceHeadroom(long total)
        => Bf16DeviceHeadroomBytes >= 0 ? Bf16DeviceHeadroomBytes : Math.Max(1L << 30, total / 8);

    // Called without _bf16WeightsLock, before an op resolves its copies. When the forward's own allocations have taken
    // the headroom, unpinned kept copies go, least recently used first, until it is free again: a released copy is
    // counted as freed at once (its memory returns in queue order).
    private void ShrinkBf16CopiesToHeadroom(IDirectGpuBackend backend)
    {
        lock (_bf16WeightsLock)
        {
            if (_bf16Lru.Last is null || !TryBf16DeviceMemory(backend, out long free, out long total)) return;
            ReleaseUnpinnedBf16CopiesForHeadroom(free, Bf16DeviceHeadroom(total));
        }
    }

    // Caller holds _bf16WeightsLock. Releases unpinned copies, least recently used first, while free is below need;
    // the free bytes once done.
    private long ReleaseUnpinnedBf16CopiesForHeadroom(long free, long need)
    {
        for (var node = _bf16Lru.Last; node is not null && free < need;)
        {
            var newer = node.Previous;
            if (node.Value.Pins == 0)
            {
                free += node.Value.Bytes;
                ReleaseBf16Copy(node.Value, queued: true);
                Interlocked.Increment(ref _bf16WeightEvictions);
            }
            node = newer;
        }
        return free;
    }

    // Caller holds _bf16WeightsLock. Whether admitting `size` more bytes leaves the headroom free; least-recently-used
    // residency first releases unpinned copies (not the ones the current op already resolved) to make room.
    private bool Bf16DeviceRoomFor(IDirectGpuBackend backend, long size)
    {
        if (!TryBf16DeviceMemory(backend, out long free, out long total)) return true;
        free -= _bf16UploadingBytes;
        long headroom = Bf16DeviceHeadroom(total);
        if (free - size >= headroom) return true;
        if (Bf16WeightResidencyPolicy == Bf16WeightResidency.KeepAdmitted) return false;
        return ReleaseUnpinnedBf16CopiesForHeadroom(free, headroom + size) - size >= headroom;
    }

    /// <summary>
    /// Frees every bf16 device copy. Engine teardown only: the engine is closed to ops, so no widen can read a copy
    /// after it is freed. Without this a copy outlived the engine until its weight was collected, holding device memory
    /// on a backend the engine shares with others.
    /// </summary>
    private void ReleaseBf16DeviceWeights()
    {
        lock (_bf16WeightsLock)
        {
            while (_bf16Lru.First is { } node) ReleaseBf16Copy(node.Value, queued: false, force: true);
            _bf16Weights = new ConditionalWeakTable<object, Bf16DeviceWeight>();
        }
    }

    // The weight's bf16 store uploaded as its raw bit pattern (the copy does not interpret the packed 32-bit words), or
    // null when the store is gone. An even element count streams straight from the pool's resident bytes through the
    // backend's pooled page-locked staging: no host array per upload. Each upload used to make two of the weight's size
    // (the store snapshot and a packed float[] of it), so under a device budget every eviction and re-upload left two
    // fresh large-object arrays behind, and host memory grew about two bytes per byte uploaded faster than the collector
    // reclaimed it. An odd count (a last half word), or a backend without async uploads, takes one packed array.
    // The weight's bf16 store read in place: its resident bytes pinned and page-locked once (the backend registers them;
    // the pool unregisters them before they go), then use copies straight from the address with no staging copy. False
    // when the bytes are not resident, the backend cannot page-lock them, or use declines; the caller stages then.
    private static bool TryUseBf16StoreInPlace<T>(IDirectGpuBackend backend, Tensor<T> t, Func<IBf16WeightStreamBackend, IntPtr, long, bool> use)
    {
        if (backend is not IBf16WeightStreamBackend streamer || !streamer.CanRegisterWeightHost) return false;
        bool done = false;
        WeightRegistry.TryReadBf16StorePinned(t, streamer, streamer.ReleaseWeightHost, (address, length) =>
        {
            if (streamer.TryRegisterWeightHost(address, length)) done = use(streamer, address, length);
        });
        return done;
    }

    private static IGpuBuffer? UploadBf16Store<T>(IDirectGpuBackend backend, Tensor<T> t, int words)
    {
        var bits = backend.AllocateBuffer(words);
        try
        {
            bool read;
            if (t.Length % 2 == 0
                && TryUseBf16StoreInPlace(backend, t, (streamer, address, length) => streamer.TryUploadFromWeightHost(address, length, bits)))
                read = true;
            else if (backend is IAsyncGpuBackend async && t.Length % 2 == 0)
            {
                read = WeightRegistry.TryReadBf16Store(t, bytes =>
                    async.UploadBufferAsync(MemoryMarshal.Cast<byte, float>(bytes), bits, async.DefaultStream));
            }
            else
            {
                var packed = new float[words];
                read = WeightRegistry.TryReadBf16Store(t, bytes => bytes.CopyTo(MemoryMarshal.AsBytes(packed.AsSpan())));
                if (read) backend.UploadBufferInPlace(packed, bits);
            }
            if (!read) { bits.Dispose(); return null; }
            return bits;
        }
        catch
        {
            bits.Dispose();
            throw;
        }
    }

    // Called without _bf16WeightsLock (the store read and the copy run outside it). A weight the budget has no room for
    // under KeepAdmitted: widened for this use from a streamed copy that is not kept. Through the backend's copy-stream slots when it has them; otherwise an upload into
    // a temporary released once the widen has read it.
    private bool TryStreamBf16Weight<T>(IDirectGpuBackend backend, IBf16WidenBackend widen, Tensor<T> t, int words,
        out OwnedBuffer buffer)
    {
        buffer = default;
        var fp32 = backend is IUninitializedGpuAllocation raw ? raw.AllocateBufferUninitialized(t.Length) : backend.AllocateBuffer(t.Length);
        try
        {
            bool done = false;
            if (backend is IBf16WeightStreamBackend streamer && streamer.CanStreamBf16Weights)
            {
                done = TryUseBf16StoreInPlace(backend, t,
                    (s, address, length) => s.TryStreamBf16WidenFromHost(address, length, fp32, t.Length));
                if (!done && !WeightRegistry.TryReadBf16Store(t, bytes => done = streamer.TryStreamBf16Widen(bytes, fp32, t.Length)))
                {
                    fp32.Dispose();
                    return false;
                }
            }
            if (!done)
            {
                var bits = UploadBf16Store(backend, t, words);
                if (bits is null) { fp32.Dispose(); return false; }
                // The temporary is released even when the widen throws (the catch below releases fp32).
                try { widen.WidenBf16ToFp32(bits, fp32, t.Length); }
                finally { DisposeBufferAfterQueuedUse(backend, bits); }
            }
            Interlocked.Add(ref _bf16WeightBytesStreamed, 2L * t.Length);
            Interlocked.Add(ref _bf16WeightBytesUploaded, 2L * t.Length);
            buffer = new OwnedBuffer(fp32, ownsBuffer: true);
            return true;
        }
        catch
        {
            fp32.Dispose();
            throw;
        }
    }

    /// <summary>Whether this engine keeps bf16 device copies of bf16-stored weights, so their ops need no fp32 host copy.
    /// A lease-free capability query: MaterializeForForward reads it before any operation lease is held.</summary>
    internal bool ServesBf16WeightCopies
    {
        get
        {
            if (IsDisposed || !IsGpuAvailable || QueryBackend is not IBf16WidenBackend { CanWidenBf16: true } backend)
                return false;
            // TryBf16StreamingWeight's own refusal: a stream capture cannot record the first upload. Answered from the
            // backend's managed capture state, so this query makes no driver call and pushes no context without a
            // lease. A capture that state misses (begun outside the library) is still refused by TryBf16StreamingWeight
            // under its op's lease; that op then pages the weight in, as any host read does.
            return backend is not IGpuGraphCapture capture || !capture.CaptureActiveOnThisThread;
        }
    }

    /// <summary>Bytes of bf16 weight data uploaded to the device by this engine (2 per element; diagnostics, tests).</summary>
    internal long Bf16WeightBytesUploaded => Interlocked.Read(ref _bf16WeightBytesUploaded);

    /// <summary>
    /// An fp32 temporary holding <paramref name="t"/>'s values, widened on the device from its bf16 device copy, when
    /// <paramref name="t"/> is a contiguous float weight whose streaming store is bf16; false for every other tensor.
    /// </summary>
    private bool TryBf16StreamingWeight<T>(IDirectGpuBackend backend, Tensor<T> t, out OwnedBuffer buffer)
    {
        buffer = default;
        if (Bf16DeviceCandidate(backend, t) is not { } widen) return false;
        ShrinkBf16CopiesToHeadroom(backend);
        var copy = ResolveBf16Copy(backend, t, out var entry, out int words);
        if (copy == Bf16Copy.Stream) return TryStreamBf16Weight(backend, widen, t, words, out buffer);
        if (entry is null) return false;
        // The copy is pinned until the widen that reads it is queued.
        IGpuBuffer? fp32 = null;
        try
        {
            fp32 = backend.AllocateBuffer(t.Length);
            widen.WidenBf16ToFp32(entry.Bits, fp32, t.Length);
            buffer = new OwnedBuffer(fp32, ownsBuffer: true);
            fp32 = null;
        }
        finally
        {
            fp32?.Dispose();
            lock (_bf16WeightsLock) UnpinBf16Copy(entry);
        }
        return true;
    }

    // A contiguous float weight whose streaming store is bf16, on a backend that widens bf16, outside a stream capture.
    // The widening backend for such a weight; null for any other tensor.
    private IBf16WidenBackend? Bf16DeviceCandidate<T>(IDirectGpuBackend backend, Tensor<T> t)
    {
        if (typeof(T) != typeof(float) || t.Lifetime != WeightLifetime.Streaming || t.StreamingPoolHandle < 0)
            return null;
        if (t.StreamingStoreEncoding != StreamingEncoding.Bf16)
        {
            // The store left bf16 (promoted to a writable encoding for training): a copy made before is dead, and
            // nothing would read it again, so its device memory goes now rather than when the weight is collected.
            lock (_bf16WeightsLock)
                if (_bf16Weights.TryGetValue(t, out var stale)) ReleaseBf16Copy(stale, queued: true);
            return null;
        }
        if (!t.IsContiguous || t._storageOffset != 0) return null;
        if (backend is not IBf16WidenBackend widen || !widen.CanWidenBf16) return null;
        // The first use uploads (a synchronous copy), which a stream capture cannot record.
        if (backend is IGpuGraphCapture capture && capture.IsStreamCapturing()) return null;
        return widen;
    }

    // Caller holds _bf16WeightsLock. Releases the least recently used copies until the copies hold at most limit bytes,
    // skipping the copies a lease pins (an op over several weights holds the earlier ones' buffers while it resolves
    // the later ones; releasing one would free memory the op is about to read).
    private void EvictUnpinnedBf16CopiesTo(long limit)
    {
        for (var node = _bf16Lru.Last; node is not null && Bf16WeightDeviceBytes > limit;)
        {
            var newer = node.Previous;
            if (node.Value.Pins == 0)
            {
                ReleaseBf16Copy(node.Value, queued: true);
                Interlocked.Increment(ref _bf16WeightEvictions);
            }
            node = newer;
        }
    }

    private enum Bf16Copy { None, Kept, Stream }

    // Caller holds _bf16WeightsLock. Drops the last pin of a copy; a copy released while pinned goes now, after the op
    // that read it was queued.
    private void UnpinBf16Copy(Bf16DeviceWeight entry)
    {
        if (entry.Pins > 0) entry.Pins--;
        if (entry.Pins == 0 && entry.RetirePending && !entry.Released) ReleaseBf16Copy(entry, queued: true);
    }

    // Caller holds _bf16WeightsLock. The kept copy of t made from the store registered as handle on backend, or null;
    // a copy of t that is stale (another registration or backend) is released.
    private Bf16DeviceWeight? CurrentBf16Copy<T>(IDirectGpuBackend backend, Tensor<T> t, long handle)
    {
        if (!_bf16Weights.TryGetValue(t, out var found)) return null;
        if (found.PoolHandle == handle && ReferenceEquals(found.Backend, backend) && found.Bits.Handle != IntPtr.Zero)
            return found;
        // The weight was re-registered (a new pool handle) or the backend changed: the old copy is dead, whether or not
        // the weight still has a bf16 store.
        ReleaseBf16Copy(found, queued: true);
        return null;
    }

    // Called without _bf16WeightsLock. The weight's kept device copy, pinned for the caller (UnpinBf16Copy after the op
    // that reads it is queued): found, or uploaded and admitted now if the policy admits it. Stream when KeepAdmitted
    // has no room for it or the copies pinned or in flight leave none, or None when its store is gone.
    // The store read and the upload run outside the lock, so other weights' ops are not held up behind them. The pool
    // handle is read once, before the read, and recorded with the copy: if the weight is re-registered in between, the
    // copy may hold the new store's bytes under the old handle (the next use re-uploads), never the old store's bytes
    // under the new handle.
    private Bf16Copy ResolveBf16Copy<T>(IDirectGpuBackend backend, Tensor<T> t, out Bf16DeviceWeight? entry, out int words)
    {
        words = checked((int)((2L * t.Length + 3) / 4));
        long handle = t.StreamingPoolHandle;
        long size = 4L * words;
        entry = null;
        lock (_bf16WeightsLock)
        {
            if (CurrentBf16Copy(backend, t, handle) is { } found)
            {
                if (found.Node is not null && !ReferenceEquals(_bf16Lru.First, found.Node))
                {
                    _bf16Lru.Remove(found.Node);
                    _bf16Lru.AddFirst(found.Node);
                }
                found.Pins++;
                entry = found;
                return Bf16Copy.Kept;
            }
            if (!WeightRegistry.HasBf16Store(t)) return Bf16Copy.None;
            // Copies of weights that have been collected go first: neither the budget nor an unbounded engine should
            // keep a dropped model's weights on the device while it uploads another's.
            ReleaseCollectedBf16Copies();
            long budget = Bf16WeightDeviceBudgetBytes;
            if (budget > 0)
            {
                // A budget lowered since the copies were admitted takes effect here, under either policy: KeepAdmitted
                // used to stream every later miss and keep the copies above the new budget for good.
                EvictUnpinnedBf16CopiesTo(budget);
                if (Bf16WeightDeviceBytes + size > budget && Bf16WeightResidencyPolicy == Bf16WeightResidency.KeepAdmitted)
                    return Bf16Copy.Stream;
                EvictUnpinnedBf16CopiesTo(budget - size);
                // Every copy left is pinned, in flight, or released but still pinned, and the budget still has no
                // room: this use streams a copy that is not kept.
                if (Bf16WeightDeviceBytes + size > budget
                    && (_bf16Lru.First is not null || _bf16UploadsInFlight > 0 || _bf16RetiredPinned > 0))
                    return Bf16Copy.Stream;
            }
            // The budget bounds the copies; the device's free memory bounds them too, so that the forward's own
            // allocations (activations, logits, widened temporaries) keep their headroom: without room the weight
            // streams for this use instead of being kept.
            if (!Bf16DeviceRoomFor(backend, size)) return Bf16Copy.Stream;
            // Reserve the bytes before the lock is left, so concurrent misses see them against the budget.
            Interlocked.Add(ref _bf16WeightDeviceBytes, size);
            _bf16UploadsInFlight++;
            _bf16UploadingBytes += size;
        }

        IGpuBuffer? bits = null;
        try
        {
            bits = UploadBf16Store(backend, t, words);
        }
        finally
        {
            if (bits is null)
                lock (_bf16WeightsLock)
                {
                    _bf16UploadsInFlight--;
                    _bf16UploadingBytes -= size;
                    Interlocked.Add(ref _bf16WeightDeviceBytes, -size);
                }
        }
        if (bits is null) return Bf16Copy.None;

        lock (_bf16WeightsLock)
        {
            _bf16UploadsInFlight--;
            _bf16UploadingBytes -= size;   // allocated now: the driver's free memory counts it
            // Another use of the same weight uploaded it meanwhile: keep that copy, drop this one.
            if (CurrentBf16Copy(backend, t, handle) is { } raced)
            {
                Interlocked.Add(ref _bf16WeightDeviceBytes, -size);
                DisposeBufferAfterQueuedUse(backend, bits);
                raced.Pins++;
                entry = raced;
                return Bf16Copy.Kept;
            }
            var admitted = new Bf16DeviceWeight
            {
                Bits = bits,
                Backend = backend,
                PoolHandle = handle,
                Length = t.Length,
                Bytes = size,
                Key = new WeakReference<object>(t),
                Pins = 1,
            };
            admitted.Node = _bf16Lru.AddFirst(admitted);
            _bf16Weights.Add(t, admitted);
            Interlocked.Add(ref _bf16WeightBytesUploaded, 2L * t.Length);
            entry = admitted;
            return Bf16Copy.Kept;
        }
    }

    /// <summary>
    /// The bf16 bits of streamed weights for one op that reads bf16 directly (two values per 32-bit word), with no
    /// fp32 temporary: each weight's kept device copy, or a copy streamed for this use. Dispose after the op is queued:
    /// it unpins the kept copies (a copy released meanwhile goes then) and releases the streamed copies in queue order.
    /// The lease holds no lock, so other ops run while it is out. Dispose is idempotent.
    /// </summary>
    internal sealed class Bf16WeightBits : IDisposable
    {
        private readonly DirectGpuTensorEngine _engine;
        private readonly IDirectGpuBackend _backend;
        private readonly System.Collections.Generic.List<IGpuBuffer> _slots = new();
        private readonly System.Collections.Generic.List<IGpuBuffer> _temps = new();
        private readonly System.Collections.Generic.List<Bf16DeviceWeight> _pinned = new();
        private bool _disposed;

        internal Bf16WeightBits(DirectGpuTensorEngine engine, IDirectGpuBackend backend)
        {
            _engine = engine;
            _backend = backend;
        }

        internal IGpuBuffer[] Buffers { get; set; } = Array.Empty<IGpuBuffer>();

        internal void AddSlot(IGpuBuffer slot) => _slots.Add(slot);

        internal void AddTemp(IGpuBuffer temp) => _temps.Add(temp);

        // A kept copy the op reads, already pinned by ResolveBf16Copy: not evicted or freed until Dispose.
        internal void Hold(Bf16DeviceWeight entry) => _pinned.Add(entry);

        // Every release is attempted, each once, even when an earlier one throws; the first failure is rethrown after.
        // A streamed slot whose release fails stays with the backend, which reclaims it only once reuse is safe.
        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            ExceptionDispatchInfo? first = null;
            lock (_engine._bf16WeightsLock)
            {
                foreach (var entry in _pinned)
                {
                    try { _engine.UnpinBf16Copy(entry); }
                    catch (Exception ex) { first ??= ExceptionDispatchInfo.Capture(ex); }
                }
            }
            _pinned.Clear();
            if (_backend is IBf16WeightStreamBackend streamer)
            {
                foreach (var slot in _slots)
                {
                    try { streamer.ReleaseStreamedBf16(slot); }
                    catch (Exception ex) { first ??= ExceptionDispatchInfo.Capture(ex); }
                }
            }
            _slots.Clear();
            foreach (var temp in _temps)
            {
                try { DisposeBufferAfterQueuedUse(_backend, temp); }
                catch (Exception ex) { first ??= ExceptionDispatchInfo.Capture(ex); }
            }
            _temps.Clear();
            first?.Throw();
        }
    }

    /// <summary>
    /// The bf16 bits of every one of <paramref name="weights"/> (see <see cref="Bf16WeightBits"/>), or null when any of
    /// them is not a bf16-streamed weight this engine can serve so. The caller launches its op, then disposes.
    /// </summary>
    internal Bf16WeightBits? TryBf16WeightBits<T>(IDirectGpuBackend backend, params Tensor<T>[] weights)
    {
        foreach (var w in weights)
            if (Bf16DeviceCandidate(backend, w) is null) return null;
        var lease = new Bf16WeightBits(this, backend);
        try
        {
            var buffers = new IGpuBuffer[weights.Length];
            ShrinkBf16CopiesToHeadroom(backend);
            for (int i = 0; i < weights.Length; i++)
            {
                var t = weights[i];
                var copy = ResolveBf16Copy(backend, t, out var entry, out int words);
                switch (copy)
                {
                    case Bf16Copy.Kept when entry is not null:
                        lease.Hold(entry);
                        buffers[i] = entry.Bits;
                        break;
                    case Bf16Copy.Stream:
                        IGpuBuffer? slot = null;
                        if (backend is IBf16WeightStreamBackend streamer && streamer.CanStreamBf16Weights)
                        {
                            TryUseBf16StoreInPlace(backend, t, (s, address, length) =>
                                (slot = s.TryStreamBf16BitsFromHost(address, length, words)) is not null);
                            if (slot is null)
                                WeightRegistry.TryReadBf16Store(t, bytes => slot = streamer.TryStreamBf16Bits(bytes, words));
                        }
                        if (slot is not null)
                        {
                            lease.AddSlot(slot);
                            buffers[i] = slot;
                        }
                        else
                        {
                            var temp = UploadBf16Store(backend, t, words);
                            if (temp is null) { lease.Dispose(); return null; }
                            lease.AddTemp(temp);
                            buffers[i] = temp;
                        }
                        Interlocked.Add(ref _bf16WeightBytesStreamed, 2L * t.Length);
                        Interlocked.Add(ref _bf16WeightBytesUploaded, 2L * t.Length);
                        break;
                    default:
                        lease.Dispose();
                        return null;
                }
            }
            lease.Buffers = buffers;
            return lease;
        }
        catch
        {
            lease.Dispose();
            throw;
        }
    }
}
