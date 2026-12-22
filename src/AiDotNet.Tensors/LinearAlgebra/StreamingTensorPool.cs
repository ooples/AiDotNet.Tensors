// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Buffers;
using System.Collections.Generic;
using System.IO;
using System.IO.MemoryMappedFiles;
using System.Threading;
using System.Runtime.InteropServices;
using K4os.Compression.LZ4;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Cross-backend streaming weight pool (issue #276 sub-feature 2). Tracks
/// resident weight tensors by last-access timestamp; when the pool's total
/// resident bytes exceeds <see cref="GpuOffloadOptions.StreamingPoolMaxResidentBytes"/>,
/// the LRU entry is paged out to a memory-mapped backing store and the
/// caller's reference is invalidated. Subsequent access through
/// <see cref="Rehydrate{T}"/> brings the tensor back into the resident set.
///
/// <para>Used by every direct-GPU backend (CUDA / HIP / Metal / OpenCL /
/// Vulkan / WebGPU): each backend's dispatch layer calls
/// <see cref="MarkAccessed"/> on the weight before kernel launch and
/// <see cref="Rehydrate{T}"/> if the weight has been evicted. Same shape
/// as DeepSpeed's ZeRO-Offload eviction policy.</para>
/// </summary>
public sealed class StreamingTensorPool : IDisposable
{
    private readonly object _lock = new();
    private readonly Dictionary<long, Entry> _entries = new();
    private readonly LinkedList<long> _lruOrder = new(); // most recent at head
    private readonly Dictionary<long, LinkedListNode<long>> _lruIndex = new();

    // Schedule-aware (Belady-optimal) paging. When the consumer supplies the
    // repeating per-step handle access order (a transformer's forward 0..N then
    // backward N..0 is fully deterministic), eviction picks the resident entry
    // whose NEXT scheduled use is furthest in the future — the provably minimal
    // page-fault policy — instead of LRU. Crucially, for a cyclic/scan pattern LRU
    // is near-PESSIMAL: it evicts the entry about to be reused next. _schedule is
    // the access order; _scheduleOccurrences maps handle → its sorted positions in
    // it; _schedulePos is the cursor into the current step. Null _schedule ⇒ LRU.
    private long[]? _schedule;
    private Dictionary<long, int[]>? _scheduleOccurrences;
    private int _schedulePos;
    private long _residentBytes;
    private long _residentBytesPeak;
    // Process-wide, not per pool: a device copy of a weight is validated by its handle, and a new pool (after a reset)
    // counting from 1 again would give a re-registered weight the handle its old copy was made under.
    private static long s_lastHandleId;
    // Pre-allocated headroom the pool has promised to outstanding
    // AllocateStreaming callers but that hasn't yet landed in
    // _residentBytes (the caller is still initializing the GC byte[]
    // before calling RegisterWeight). Eviction's free-bytes calculation
    // adds this to _residentBytes so a second concurrent
    // AllocateStreaming can't pass the same headroom-check the first
    // one did. Decremented on RegisterWeight (or on direct
    // ReleaseReservation when the caller bails before Register).
    // Always written under _lock.
    private long _reservedBytes;
    private readonly long _maxResidentBytes;
    private readonly string _backingDir;
    // Single contiguous backing file (append-only). Opened lazily on the first
    // page-out. All access is under _lock, so one shared FileStream + Seek is safe
    // and avoids a per-rehydrate file open/mmap/close.
    private FileStream? _backingFile;
    private long _backingLength;
    private readonly bool _enableCompression;
    private readonly bool _transparentAutoEviction;
    private bool _disposed;

    // Telemetry counters (#1222 PR-A task #181). All written under _lock.
    private long _diskReadCount;
    private long _diskReadBytes;
    private long _diskWriteBytes;
    private long _evictionCount;
    // Clean/dirty-eviction telemetry: evictions that skipped the disk
    // write+compress because the backing file already held the entry's
    // current bytes, and the on-disk bytes that re-write would have cost.
    private long _cleanEvictionCount;
    private long _cleanEvictionBytesSkipped;
    private long _compressedBytesTotal;
    private long _uncompressedBytesTotal;
    // Prefetch effectiveness — distinguishes background prefetch reads
    // (good — they overlapped with foreground compute) from on-demand
    // reads (bad — the prefetch window was too short or the LRU evicted
    // the entry before Materialize hit it).
    //
    // Hit/Miss counters are gated on a prefetch having been issued for
    // the handle. Without this gate, every register-then-materialize
    // pair would count as a "hit" (because the bytes are still resident
    // from register), making the hit rate misleading for tuning the
    // prefetch window. The _prefetchPending set tracks "I prefetched
    // this; the next foreground read either uses it (hit) or had to
    // re-read disk (miss)". Cleared on consumption so a stale prefetch
    // doesn't keep counting future reads as hits.
    private long _prefetchHitCount;     // Foreground Materialize after a prefetch found bytes resident
    private long _prefetchMissCount;    // Foreground Materialize after a prefetch still had to read disk
    private long _prefetchIssueCount;   // Total Rehydrate calls flagged as isPrefetch=true
    private readonly HashSet<long> _prefetchPending = new();

    // Transparent-streaming owner-drop notification (issue #430 follow-up).
    // When the pool pages an entry out to disk under budget pressure it frees
    // its OWN byte[] snapshot — but the owning Tensor's GC-heap `_data` (if it
    // was made resident by a prior Materialize) is invisible to the pool: this
    // class is type-erased (handles + byte[], no Tensor<T>). Transparent
    // auto-rehydrate (TensorBase.EnsureMaterialized) re-materialises a weight's
    // `_data` on access; without dropping that copy when the pool evicts the
    // entry, every accessed weight would stay GC-resident and the resident set
    // would grow unbounded — defeating the bound the pool enforces on its own
    // snapshots. So each paged-out handle is recorded here and WeightRegistry
    // drains it (dropping the owning tensor via a weak back-reference). A queue
    // rather than an immediate callback keeps the pool free of registry
    // knowledge AND avoids running arbitrary drop logic under _lock: the
    // registry drains lazily on its next Materialize, so evictions from any
    // source (Register, prefetch, Materialize) are reconciled there. Written
    // under _lock.
    //
    // A SET, not a queue: a handle is "pending owner-drop" while its bytes are
    // paged out and not yet reconciled. If the same handle is re-paged-in
    // (transparent auto-rehydrate on access) BEFORE the registry drains, its
    // resident _data is valid again and MUST NOT be dropped — Rehydrate removes
    // it from this set on page-in. Without that cancellation, a stale
    // register-time eviction would make the very next drain drop the weight the
    // caller just materialized, emptying its storage mid-read.
    private readonly HashSet<long> _pendingOwnerDrops = new();

    public StreamingTensorPool(GpuOffloadOptions? options = null)
    {
        var opts = options ?? new GpuOffloadOptions();
        _maxResidentBytes = opts.StreamingPoolMaxResidentBytes;
        _enableCompression = opts.EnableCompression;
        _transparentAutoEviction = opts.TransparentAutoEviction;
        // Always append a Guid sub-directory — even when the caller
        // supplies StreamingBackingStorePath. Two pools sharing the same
        // base path would otherwise collide on streaming-{id}.bin
        // filenames and either pool's Dispose() would delete the other's
        // live files (the recursive-delete is unconditional). The Guid
        // sub-dir makes Dispose safe to scope to this pool's lifetime.
        string baseDir = opts.StreamingBackingStorePath ?? Path.GetTempPath();
        _backingDir = Path.Combine(baseDir, BackingDirPrefix + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_backingDir);
        // BEFORE scheduling the sweep, not after: the sweep runs on another
        // thread and must never observe this directory as unowned, however
        // briefly.
        RegisterLivePool(_backingDir);
        // Reclaim what earlier runs stranded here. Once per base directory, off
        // the constructor's thread -- see SweepOrphanedBackingStores.
        ScheduleOrphanSweep(baseDir);
    }

    /// <summary>Total resident bytes — pool does not exceed
    /// <see cref="GpuOffloadOptions.StreamingPoolMaxResidentBytes"/> before
    /// triggering eviction.</summary>
    public long ResidentBytes => Interlocked.Read(ref _residentBytes);

    /// <summary>The configured resident-byte budget (<see cref="GpuOffloadOptions.StreamingPoolMaxResidentBytes"/>).
    /// Exposed so callers that hold their OWN resident copies of pool-registered weights (e.g. a
    /// parameter round-trip that materializes many weights at once, #1715) can bound their concurrent
    /// resident set against the same budget the pool uses for its byte[] snapshots.</summary>
    public long MaxResidentBytes => _maxResidentBytes;

    /// <summary>Number of entries currently resident in the working set.
    /// Excludes entries that have been paged out to the backing store.</summary>
    public int ResidentEntryCount
    {
        get
        {
            lock (_lock)
            {
                ThrowIfDisposed();
                int count = 0;
                foreach (var entry in _entries.Values)
                {
                    if (entry.Data is not null) count++;
                }
                return count;
            }
        }
    }

    /// <summary>Total registered entries (resident + paged out).</summary>
    public int RegisteredEntryCount
    {
        get { lock (_lock) { ThrowIfDisposed(); return _entries.Count; } }
    }

    /// <summary>
    /// Returns true when the entry's bytes are currently in the resident
    /// set (no disk read needed on next <see cref="Rehydrate"/>). Used by
    /// the LRU-bridge in <c>NeuralNetworkBase.Backpropagate</c> to skip
    /// unnecessary materialize calls when forward already left the bytes
    /// at LRU head.
    /// </summary>
    public bool IsResident(long handleId)
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            return IsResidentUnlocked(handleId);
        }
    }

    private bool IsResidentUnlocked(long handleId)
        => _entries.TryGetValue(handleId, out var entry) && entry.Data is not null;

    /// <summary>
    /// Schedule-driven prefetch targeting: returns up to <paramref name="lookahead"/>
    /// DISTINCT handles the access schedule says will be read soonest and that are
    /// NOT currently resident — exactly what to background-prefetch, with no guessing
    /// and no wasted prefetch of already-resident entries. Empty if no schedule is
    /// set (<see cref="SetAccessSchedule"/>). The consumer (or registry) feeds these
    /// to its background reader so the next layers' weights stream in while the
    /// current layer computes.
    /// </summary>
    public long[] GetScheduledPrefetchTargets(int lookahead)
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            if (_schedule is null || lookahead <= 0) return Array.Empty<long>();
            int len = _schedule.Length;
            var targets = new System.Collections.Generic.List<long>(lookahead);
            var seen = new System.Collections.Generic.HashSet<long>();
            for (int step = 0; step < len && targets.Count < lookahead; step++)
            {
                long h = _schedule[(_schedulePos + step) % len];
                if (!seen.Add(h)) continue;          // distinct only
                if (IsResidentUnlocked(h)) continue; // already in memory — don't prefetch
                targets.Add(h);
            }
            return targets.ToArray();
        }
    }

    /// <summary>Registers a weight buffer with the streaming pool. Returns a
    /// handle the caller stores on its <see cref="Tensor{T}"/> and uses for
    /// access through <see cref="MarkAccessed"/> / <see cref="Rehydrate{T}"/>.</summary>
    public long Register(byte[] data)
        => RegisterReserved(data, 0);

    // Transfer a lazy allocation's reservation atomically with registration. The tensor keeps
    // ownership of its reservation until the registry publishes the returned handle.
    internal long RegisterReserved(byte[] data, long reservedBytes)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        lock (_lock)
        {
            ThrowIfDisposed();
            if (reservedBytes < 0 || reservedBytes > _reservedBytes)
                throw new ArgumentOutOfRangeException(nameof(reservedBytes));

            long id = Interlocked.Increment(ref s_lastHandleId);
            var entry = new Entry { Data = data, DataLength = data.Length, ResidentBytes = data.Length };
            LinkedListNode<long>? node = null;
            bool entryAdded = false;
            bool residentBytesAdded = false;
            bool reservationTransferred = false;
            try
            {
                // Each bookkeeping operation can allocate. Track every successful mutation so an
                // allocation or eviction failure cannot leave an unreachable entry or LRU node.
                _entries.Add(id, entry);
                entryAdded = true;
                long current = Interlocked.Add(ref _residentBytes, data.Length);
                residentBytesAdded = true;
                node = _lruOrder.AddFirst(id);
                _lruIndex.Add(id, node);
                _reservedBytes -= reservedBytes;
                reservationTransferred = true;

                EvictIfOverBudget();

                long peak = Interlocked.Read(ref _residentBytesPeak);
                if (current > peak) Interlocked.Exchange(ref _residentBytesPeak, current);
                return id;
            }
            catch
            {
                _prefetchPending.Remove(id);
                _pendingOwnerDrops.Remove(id);
                _lruIndex.Remove(id);
                if (node is not null && node.List is not null)
                    _lruOrder.Remove(node);
                if (entryAdded)
                    _entries.Remove(id);
                if (residentBytesAdded)
                    Interlocked.Add(ref _residentBytes, -entry.ResidentBytes);
                if (reservationTransferred)
                    _reservedBytes += reservedBytes;
                throw;
            }
        }
    }

    /// <summary>Bumps the last-access timestamp for a weight so the LRU
    /// eviction policy keeps it resident. Surfaces use-after-dispose as
    /// <see cref="ObjectDisposedException"/> rather than silently
    /// no-op'ing so callers don't keep operating on a dead pool.</summary>
    public void MarkAccessed(long handleId)
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            AdvanceSchedule(handleId);
            if (!_lruIndex.TryGetValue(handleId, out var node)) return;
            _lruOrder.Remove(node);
            _lruOrder.AddFirst(node);
        }
    }

    /// <summary>
    /// Marks an entry's backing file STALE so the next eviction re-writes it.
    /// The pool's normal lifecycle never needs this — callers can't mutate the
    /// bytes returned by <see cref="Rehydrate(long)"/> (ReadOnlySpan) or
    /// <see cref="RehydrateInto"/> (copy), so a written backing file always
    /// matches <c>entry.Data</c>. It exists for any future path that replaces an
    /// entry's content in place under the SAME handle (rather than the normal
    /// Unregister + Register), so clean/dirty eviction stays correct. No-op for
    /// an unknown handle.
    /// </summary>
    public void MarkDirty(long handleId)
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            if (_entries.TryGetValue(handleId, out var entry))
                entry.BackingFileCurrent = false;
        }
    }

    /// <summary>
    /// Replaces an existing entry's bytes IN PLACE under the same handle and marks it
    /// dirty so the next eviction re-writes the new bytes to the backing file. Used by
    /// the write-back-on-owner-drop path (#1715): when a streaming weight's resident
    /// owner copy was MUTATED (e.g. a GetParameters round-trip or an optimizer step
    /// writes into the rehydrated tensor), the pool's snapshot + disk slice are stale.
    /// Calling this with the owner's current bytes makes the entry resident again with
    /// the fresh content, so dropping the owner's copy can't lose the mutation — a later
    /// <see cref="Rehydrate(long)"/> reads the written value back. Re-accounts resident
    /// bytes (the new buffer may differ in size from the old, e.g. variable-size lossless)
    /// and re-runs the budget check so the freshly-resident bytes get paged back to disk
    /// under pressure. No-op for an unknown handle.
    /// </summary>
    public void ReplaceEntryData(long handleId, byte[] newData)
        => ReplaceEntryData(handleId, newData, onInstalled: null);

    /// <summary>
    /// <see cref="ReplaceEntryData(long, byte[])"/>, running <paramref name="onInstalled"/> under the pool lock right
    /// after the new bytes are installed and before the budget check pages other entries out. A caller that changes
    /// how the entry's bytes are read (its encoding) publishes that change here, so it lands together with the bytes:
    /// if paging out then throws, the entry and its description still match. Not run for an unknown handle, where
    /// nothing is installed.
    /// </summary>
    internal void ReplaceEntryData(long handleId, byte[] newData, Action? onInstalled)
    {
        if (newData is null) throw new ArgumentNullException(nameof(newData));
        lock (_lock)
        {
            ThrowIfDisposed();
            if (!_entries.TryGetValue(handleId, out var entry)) return;
            InstallEntryDataUnlocked(handleId, entry, newData, newData.Length, onInstalled);
        }
    }

    /// <summary>
    /// <see cref="ReplaceEntryData(long, byte[])"/> straight from the stream a write-back encoded into, without the
    /// intermediate array (#2322). When the entry is resident and its buffer holds the new content with at most an
    /// eighth to spare, the buffer is refilled in place; otherwise a new one is allocated with a little headroom,
    /// so a lossless entry whose size drifts by a few bytes from step to step settles on one buffer. A buffer that
    /// <see cref="Rehydrate(long, bool)"/> has lent out as a span is never refilled; a new one is installed instead,
    /// so the caller's span keeps the bytes it was given. Every other reader copies out under this lock, and prefetch
    /// only warms the entry (<see cref="WarmForPrefetch"/>) without lending it.
    /// </summary>
    internal void ReplaceEntryData(long handleId, PooledChunkWriteStream source)
    {
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (source.Length > int.MaxValue)
            throw new InvalidOperationException($"Streaming pool: write-back of {source.Length} bytes exceeds one array.");
        int length = (int)source.Length;
        lock (_lock)
        {
            ThrowIfDisposed();
            if (!_entries.TryGetValue(handleId, out var entry)) return;
            var existing = entry.Data;
            byte[] buffer;
            if (existing is not null && !entry.DataLent && existing.Length >= length
                && existing.Length - length <= existing.Length / WriteBackInPlaceSlackDivisor)
            {
                buffer = existing;
                _writeBackInPlaceCount++;
            }
            else
            {
                // Widened before adding: a stream near int.MaxValue would overflow length + headroom and fail the
                // allocation before the updated weight was installed. Past one array's reach, no headroom.
                long withHeadroom = (long)length + length / WriteBackHeadroomDivisor;
                buffer = new byte[withHeadroom > int.MaxValue ? length : (int)withHeadroom];
            }
            source.CopyTo(buffer);
            InstallEntryDataUnlocked(handleId, entry, buffer, length);
        }
    }

    // A write-back refills the existing buffer while at most 1/8 of it would go unused; a new buffer gets 1/32 extra,
    // so an entry whose size drifts by a few bytes from step to step settles on one buffer.
    private const int WriteBackInPlaceSlackDivisor = 8;
    private const int WriteBackHeadroomDivisor = 32;

    private long _writeBackInPlaceCount;

    /// <summary>Write-backs that refilled the entry's existing buffer instead of allocating (diagnostics, tests).</summary>
    internal long WriteBackInPlaceCount { get { lock (_lock) return _writeBackInPlaceCount; } }

    /// <summary>Installs <paramref name="length"/> bytes of <paramref name="buffer"/> as the entry's content. Caller holds <see cref="_lock"/>.</summary>
    private void InstallEntryDataUnlocked(long handleId, Entry entry, byte[] buffer, int length, Action? onInstalled = null)
    {
        ReleasePinUnlocked(entry);
        long oldResident = entry.Data?.Length ?? 0;
        entry.Data = buffer;
        entry.DataLength = length;
        entry.DataLent = false;
        entry.ResidentBytes = buffer.Length;
        // The new bytes have NOT been written to the backing file, so force the
        // next eviction to (re-)write them rather than dropping the resident copy
        // as if the file already held it. Also reset the compressed/uncompressed
        // metadata: the caller supplies canonical native or lossless bytes, so a
        // prior compressed page-out's sizes no longer describe this content.
        entry.BackingFileCurrent = false;
        entry.IsCompressed = false;
        entry.UncompressedBytes = length;

        // Net resident delta: the new buffer replaces whatever was resident before
        // (which is 0 when the entry was paged out). Keep _residentBytes exact so
        // the budget check below — and every future one — stays correct.
        long delta = buffer.Length - oldResident;
        if (delta != 0)
        {
            Interlocked.Add(ref _residentBytes, delta);
            long peak = Interlocked.Read(ref _residentBytesPeak);
            long current = Interlocked.Read(ref _residentBytes);
            if (current > peak) Interlocked.Exchange(ref _residentBytesPeak, current);
        }

        // The entry is resident again — make sure it's in the LRU so eviction can
        // page it back to disk (carrying the new bytes) under budget pressure.
        if (!_lruIndex.TryGetValue(handleId, out var node))
        {
            node = _lruOrder.AddFirst(handleId);
            _lruIndex[handleId] = node;
        }
        else
        {
            _lruOrder.Remove(node);
            _lruOrder.AddFirst(node);
        }
        onInstalled?.Invoke();
        EvictIfOverBudget();
    }

    /// <summary>
    /// Supplies the repeating per-step handle access order so eviction can use
    /// Belady-optimal selection (evict the entry whose next use is furthest) instead
    /// of LRU. For a transformer this is forward layers 0..N then backward N..0 — a
    /// known static schedule. Crucially LRU is near-PESSIMAL on such cyclic patterns
    /// (it evicts the entry about to be reused); Belady is provably minimal-fault.
    /// Pass an empty span (or never call this) to keep LRU. The order may contain a
    /// handle multiple times (forward + backward uses); it's treated as one cycle.
    /// </summary>
    public void SetAccessSchedule(ReadOnlySpan<long> order)
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            if (order.Length == 0)
            {
                _schedule = null; _scheduleOccurrences = null; _schedulePos = 0;
                return;
            }
            // Validate every handle at the boundary. An unknown id would flow
            // through GetScheduledPrefetchTargets and surface as a
            // far-from-the-call-site InvalidOperationException inside
            // Rehydrate. Better to reject the bad schedule up front with the
            // offending position so the caller can identify which entry in
            // its layer ordering is stale.
            for (int i = 0; i < order.Length; i++)
            {
                if (!_entries.ContainsKey(order[i]))
                    throw new ArgumentException(
                        $"Access schedule contains unknown handle {order[i]} at index {i}. " +
                        "All handles must correspond to currently-registered tensors in this pool.",
                        nameof(order));
            }
            var sched = order.ToArray();
            var occ = new Dictionary<long, System.Collections.Generic.List<int>>();
            for (int i = 0; i < sched.Length; i++)
            {
                if (!occ.TryGetValue(sched[i], out var list)) { list = new System.Collections.Generic.List<int>(); occ[sched[i]] = list; }
                list.Add(i);
            }
            var occArr = new Dictionary<long, int[]>(occ.Count);
            foreach (var kv in occ) occArr[kv.Key] = kv.Value.ToArray(); // already sorted (ascending i)
            _schedule = sched;
            _scheduleOccurrences = occArr;
            _schedulePos = 0;
        }
    }

    /// <summary>
    /// Reads back a weight, bringing it back from the backing store if it
    /// has been evicted. Returned span aliases the pool's internal byte[];
    /// the array is rooted by the returned reference, so the bytes remain
    /// valid for the span's lifetime even if the entry is later evicted
    /// (eviction nulls <c>entry.Data</c> but the byte[] survives as long
    /// as the caller holds it).
    /// </summary>
    /// <remarks>
    /// Callers that need a stable independent copy should use
    /// <see cref="RehydrateInto"/> instead — that path copies under the
    /// pool lock, freeing the caller from coordinating with concurrent
    /// pool mutations.
    /// </remarks>
    public ReadOnlySpan<byte> Rehydrate(long handleId) => Rehydrate(handleId, isPrefetch: false);

    /// <summary>
    /// Rehydrate variant that flags whether the call originated from
    /// <see cref="WeightRegistry.PrefetchAsync{T}"/> (background) or from
    /// <see cref="WeightRegistry.Materialize{T}"/> (foreground). Used to
    /// derive prefetch effectiveness counters (hit / miss / issue) in
    /// <see cref="StreamingPoolReport"/>.
    /// </summary>
    public ReadOnlySpan<byte> Rehydrate(long handleId, bool isPrefetch) => RehydrateCore(handleId, isPrefetch, lend: true);

    /// <summary>
    /// The prefetch side of <see cref="Rehydrate(long, bool)"/>: pages the entry in and records the prefetch, without
    /// handing out a span. The buffer is not lent, so a later write-back may still refill it in place.
    /// </summary>
    internal void WarmForPrefetch(long handleId) => RehydrateCore(handleId, isPrefetch: true, lend: false);

    private ReadOnlySpan<byte> RehydrateCore(long handleId, bool isPrefetch, bool lend)
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            if (!_entries.TryGetValue(handleId, out var entry))
                throw new InvalidOperationException($"Streaming pool: handle {handleId} is unknown.");

            // A real (foreground) read advances the schedule cursor so Belady
            // eviction predicts the next use from the true access stream. Prefetch
            // is speculative — it must NOT move the cursor.
            if (!isPrefetch) AdvanceSchedule(handleId);

            if (isPrefetch)
            {
                // Mark this handle as "prefetch was issued"; the next
                // foreground read on this handle will resolve to either
                // hit or miss based on whether the bytes are still
                // resident at that point. Also bumps the issue counter.
                _prefetchIssueCount++;
                _prefetchPending.Add(handleId);
            }
            else
            {
                // Foreground read. Only count as hit/miss if a prefetch
                // was actually issued for this handle — i.e., we're
                // measuring prefetch effectiveness, not raw hot-cache
                // residency. Reads that never had a prefetch (e.g.,
                // register-then-immediately-materialize) don't enter
                // either counter.
                if (_prefetchPending.Remove(handleId))
                {
                    if (entry.Data is null)
                    {
                        // Prefetch was issued but the bytes aren't
                        // resident anymore — either the prefetch never
                        // completed in time, or LRU evicted the entry
                        // between the prefetch and this foreground read.
                        _prefetchMissCount++;
                    }
                    else
                    {
                        // Prefetch warmed the cache; foreground found the
                        // bytes resident → real prefetch effectiveness.
                        _prefetchHitCount++;
                    }
                }
            }

            if (entry.Data is null)
            {
                // Paged out — read from the entry's slice of the contiguous backing file.
                if (entry.FileOffset < 0)
                    throw new InvalidOperationException($"Streaming pool: handle {handleId} has no backing offset (never paged out).");

                int onDiskBytes = (int)entry.PagedOutBytes;
                var diskBuffer = ReadFromBacking(entry.FileOffset, onDiskBytes);
                _diskReadCount++;
                _diskReadBytes += onDiskBytes;

                byte[] buffer;
                if (entry.IsCompressed)
                {
                    // Decompress LZ4 block — UncompressedBytes was recorded
                    // during eviction. LZ4Codec.Decode returns the byte
                    // count actually written; mismatch means corrupt data.
                    buffer = new byte[entry.UncompressedBytes];
                    int decoded = LZ4Codec.Decode(diskBuffer, 0, onDiskBytes, buffer, 0, buffer.Length);
                    if (decoded != buffer.Length)
                        throw new InvalidOperationException(
                            $"Streaming pool: LZ4 decode produced {decoded} bytes, expected {buffer.Length} for handle {handleId}.");
                }
                else
                {
                    buffer = diskBuffer;
                }

                entry.Data = buffer;
                entry.DataLength = buffer.Length;
                entry.DataLent = false;
                // entry.Data now holds exactly what's in the backing file, which
                // is still on disk — so a subsequent eviction can drop this resident
                // copy without re-writing it. (Cleared only if the content is later
                // replaced out-of-band via MarkDirty.)
                entry.BackingFileCurrent = true;
                entry.ResidentBytes = buffer.Length;
                Interlocked.Add(ref _residentBytes, buffer.Length);
                long peak = Interlocked.Read(ref _residentBytesPeak);
                long current = Interlocked.Read(ref _residentBytes);
                if (current > peak) Interlocked.Exchange(ref _residentBytesPeak, current);
                // Re-add to LRU — the prior eviction removed it from
                // _lruIndex/_lruOrder, so MarkAccessed and future eviction
                // walks would silently skip the rehydrated entry.
                if (!_lruIndex.ContainsKey(handleId))
                {
                    var freshNode = _lruOrder.AddFirst(handleId);
                    _lruIndex[handleId] = freshNode;
                }
                // This entry is resident again — cancel any pending owner-drop
                // queued when it was previously evicted. Otherwise the next
                // registry drain would drop the owning tensor's _data right
                // after the caller materialised it (e.g. a register-time
                // eviction that was never reconciled), emptying storage mid-read.
                _pendingOwnerDrops.Remove(handleId);
                // Skip the just-rehydrated entry during eviction. If this
                // tensor alone exceeds the budget, evicting it here would
                // page it back out before Rehydrate returns and the caller
                // would see stale/empty bytes.
                EvictIfOverBudget(protectedHandleId: handleId);
            }

            // Refresh LRU on resident hit.
            if (_lruIndex.TryGetValue(handleId, out var node))
            {
                _lruOrder.Remove(node);
                _lruOrder.AddFirst(node);
            }
            var data = entry.Data ?? throw new InvalidOperationException(
                $"Streaming pool: handle {handleId} has no resident bytes after rehydrating.");
            // A span over the pool's own buffer: from now on a write-back installs a new one rather than refilling it
            // under the caller.
            if (lend) entry.DataLent = true;
            return new ReadOnlySpan<byte>(data, 0, entry.DataLength);
        }
    }

    /// <summary>Receives a weight's resident bytes, valid only for the duration of the call.</summary>
    internal delegate void ResidentBytesReader(ReadOnlySpan<byte> bytes);

    /// <summary>
    /// Hands a weight's bytes to <paramref name="reader"/> straight from the pool's resident buffer, under the pool
    /// lock, with no copy: for a caller that only streams them elsewhere (a device upload) and keeps nothing.
    /// </summary>
    internal void ReadResident(long handleId, ResidentBytesReader reader)
    {
        if (reader is null) throw new ArgumentNullException(nameof(reader));
        lock (_lock)
        {
            ThrowIfDisposed();
            if (!_entries.TryGetValue(handleId, out var entry))
                throw new InvalidOperationException($"Streaming pool: handle {handleId} is unknown.");
            if (entry.Data is not null)
            {
                // Not lent: the span does not outlive the lock, so a later write-back may still refill the buffer in place.
                reader(RehydrateCore(handleId, isPrefetch: false, lend: false));
                return;
            }

            // Paged out: read into the pool's reused scratch, not a resident buffer. Making it resident allocated a
            // weight-sized array per read (two for a compressed entry) and evicted others whose arrays became
            // garbage: a device budget smaller than the model re-reads every pass, and the host grew faster than the
            // collector reclaimed.
            if (entry.FileOffset < 0)
                throw new InvalidOperationException($"Streaming pool: handle {handleId} has no backing offset (never paged out).");
            AdvanceSchedule(handleId);
            if (_prefetchPending.Remove(handleId)) _prefetchMissCount++;
            int onDisk = (int)entry.PagedOutBytes;
            var read = _readScratch = ReadFromBackingInto(entry.FileOffset, onDisk, _readScratch);
            _diskReadCount++;
            _diskReadBytes += onDisk;
            if (!entry.IsCompressed)
            {
                reader(new ReadOnlySpan<byte>(read, 0, onDisk));
                return;
            }
            int length = (int)entry.UncompressedBytes;
            var decode = _decodeScratch is { } d && d.Length >= length ? d : _decodeScratch = new byte[length];
            int decoded = LZ4Codec.Decode(read, 0, onDisk, decode, 0, length);
            if (decoded != length)
                throw new InvalidOperationException(
                    $"Streaming pool: LZ4 decode produced {decoded} bytes, expected {length} for handle {handleId}.");
            reader(new ReadOnlySpan<byte>(decode, 0, length));
        }
    }

    /// <summary>Receives the address and length of a weight's resident bytes, pinned in place.</summary>
    internal delegate void PinnedBytesReader(IntPtr address, int length);

    /// <summary>
    /// Hands a weight's resident bytes to <paramref name="reader"/> by address, under the pool lock, pinned so the
    /// array does not move: for a device backend that page-locks the bytes once and copies straight from them on every
    /// later use, with no staging copy. The pin lasts until the bytes go or are replaced (an eviction, a write-back,
    /// unregistration, dispose); <paramref name="release"/> runs first then, once per <paramref name="owner"/>, under
    /// the pool lock, and must end every read of the address. False, and <paramref name="reader"/> not called, for an
    /// entry that is not resident (paged out).
    /// </summary>
    internal bool TryReadResidentPinned(long handleId, object owner, Action<IntPtr> release, PinnedBytesReader reader)
    {
        if (owner is null) throw new ArgumentNullException(nameof(owner));
        if (release is null) throw new ArgumentNullException(nameof(release));
        if (reader is null) throw new ArgumentNullException(nameof(reader));
        lock (_lock)
        {
            ThrowIfDisposed();
            if (!_entries.TryGetValue(handleId, out var entry))
                throw new InvalidOperationException($"Streaming pool: handle {handleId} is unknown.");
            if (entry.Data is null || entry.DataLength <= 0) return false;
            // A resident read's bookkeeping (LRU position, prefetch schedule), as ReadResident does.
            RehydrateCore(handleId, isPrefetch: false, lend: false);
            if (entry.Data is not { } data) return false;
            if (!entry.Pin.IsAllocated)
            {
                entry.Pin = GCHandle.Alloc(data, GCHandleType.Pinned);
                // A write-back must install a new buffer rather than refill one a device may still be reading.
                entry.DataLent = true;
            }
            var readers = entry.PinReaders ??= new List<KeyValuePair<object, Action<IntPtr>>>(1);
            bool known = false;
            foreach (var r in readers)
                if (ReferenceEquals(r.Key, owner)) { known = true; break; }
            if (!known) readers.Add(new KeyValuePair<object, Action<IntPtr>>(owner, release));
            reader(entry.Pin.AddrOfPinnedObject(), entry.DataLength);
            return true;
        }
    }

    // Caller holds _lock. Ends the device readers' use of the entry's pinned bytes, then unpins them: before the bytes
    // are dropped, replaced or moved. The pin is freed only once every reader has released: a reader that fails (a
    // device that may still be registered over the bytes, or reading them) keeps its place and the bytes stay pinned,
    // so the GC never moves memory a device can reach, and a later release retries it. The first failure is rethrown
    // after every reader has run, before the caller changes the entry.
    private static void ReleasePinUnlocked(Entry entry)
    {
        if (!entry.Pin.IsAllocated) return;
        Exception? first = null;
        var address = entry.Pin.AddrOfPinnedObject();
        if (entry.PinReaders is { } readers)
        {
            for (int i = readers.Count - 1; i >= 0; i--)
            {
                try
                {
                    readers[i].Value(address);
                    readers.RemoveAt(i);
                }
                catch (Exception ex) { first ??= ex; }
            }
        }
        if (first is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(first).Throw();
        entry.Pin.Free();
    }

    /// <summary>Test view: whether the entry's resident bytes are pinned for a device reader.</summary>
    internal bool IsResidentPinned(long handleId)
    {
        lock (_lock) return _entries.TryGetValue(handleId, out var e) && e.Pin.IsAllocated;
    }

    // ReadResident's buffers for paged-out entries, reused across reads and grown to the largest one (guarded by _lock).
    private byte[]? _readScratch;
    private byte[]? _decodeScratch;

    /// <summary>Test view: the bytes ReadResident's scratch buffers hold.</summary>
    internal long ReadScratchBytes { get { lock (_lock) return (_readScratch?.LongLength ?? 0) + (_decodeScratch?.LongLength ?? 0); } }

    private byte[] ReadFromBackingInto(long offset, int count, byte[]? reuse)
    {
        var buffer = reuse is not null && reuse.Length >= count ? reuse : new byte[count];
        var fs = BackingFile();
        fs.Seek(offset, SeekOrigin.Begin);
        int read = 0;
        while (read < count)
        {
            int r = fs.Read(buffer, read, count - read);
            if (r <= 0) break;
            read += r;
        }
        if (read != count)
            throw new InvalidOperationException(
                $"Streaming backing file: short read at offset {offset} ({read}/{count} bytes).");
        return buffer;
    }

    /// <summary>
    /// Reads a weight back into a freshly-allocated byte[] under the pool
    /// lock. Faster path for callers who'd otherwise call Rehydrate then
    /// copy out — this version avoids the second lock acquire and gives
    /// the caller a buffer that's independent of the pool's resident set.
    /// Used by <see cref="WeightRegistry.Materialize{T}"/> so the registry
    /// lock can be released before the deserialize-into-tensor memcpy.
    /// </summary>
    public byte[] RehydrateInto(long handleId)
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            // Reuse the rehydrate core to consolidate the resident-/paged-out
            // codepaths, then snapshot the bytes into a caller-owned
            // array before releasing the lock. Nothing outlives the lock, so the
            // entry is not lent and a later write-back may still refill it in place.
            var span = RehydrateCore(handleId, isPrefetch: false, lend: false);
            var copy = new byte[span.Length];
            span.CopyTo(copy);
            return copy;
        }
    }

    // Scratch for RehydrateIntoRented. A dedicated pool rather than ArrayPool.Shared: a streamed
    // model's weights are megabytes each, and the shared pool would keep a stack of them per core.
    // Two arrays per size class bound what it holds; a weight larger than the cap gets a plain array.
    private const int RentedSnapshotMaxBytes = 64 * 1024 * 1024;
    private static readonly ArrayPool<byte> RentedSnapshots = ArrayPool<byte>.Create(RentedSnapshotMaxBytes, 2);

    /// <summary>
    /// <see cref="RehydrateInto"/> for a caller that only decodes the bytes and lets them go: they
    /// land in a rented array, of which the first <paramref name="length"/> bytes are the weight's.
    /// The caller hands the array back through <see cref="ReturnRented"/> once it has decoded it.
    /// Re-materializing a streamed training weight happens several times a step, so the fresh
    /// array <see cref="RehydrateInto"/> makes each time was a large share of a step's garbage (#2322).
    /// </summary>
    internal byte[] RehydrateIntoRented(long handleId, out int length)
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            // Copied out under the lock, so not lent: this is the registry's ordinary restore path, and a lent
            // entry would make every later write-back allocate a fresh buffer instead of refilling this one.
            var span = RehydrateCore(handleId, isPrefetch: false, lend: false);
            var rented = RentedSnapshots.Rent(span.Length);
            span.CopyTo(rented);
            length = span.Length;
            return rented;
        }
    }

    /// <summary>
    /// Returns an array from <see cref="RehydrateIntoRented"/>, cleared so a weight's bytes don't
    /// outlive the pool that owned them in the static scratch pool.
    /// </summary>
    internal static void ReturnRented(byte[] rented) => RentedSnapshots.Return(rented, clearArray: true);

    /// <summary>Frees a weight + its backing-store file. Called at model
    /// dispose.</summary>
    public void Unregister(long handleId)
    {
        lock (_lock)
        {
            if (!_entries.TryGetValue(handleId, out var entry)) return;
            ReleasePinUnlocked(entry);
            Interlocked.Add(ref _residentBytes, -entry.ResidentBytes);
            _entries.Remove(handleId);
            if (_lruIndex.TryGetValue(handleId, out var node))
            {
                _lruOrder.Remove(node);
                _lruIndex.Remove(handleId);
            }
            // Drop any pending prefetch state — handle IDs are monotonic
            // so this is defensive, but it keeps the pending set bounded
            // by live entries even when callers register/unregister at
            // high churn.
            _prefetchPending.Remove(handleId);
            _pendingOwnerDrops.Remove(handleId);
            // The entry's slice of the contiguous backing file is left in place
            // (reclaimed when the whole file is deleted at Dispose). Weight handles
            // are register-once for a model, so per-unregister compaction would be
            // churn for no benefit; the file is bounded by total bytes paged out.
        }
    }

    internal void UnregisterAndRestoreReservation(long handleId, long reservedBytes)
    {
        lock (_lock)
        {
            Unregister(handleId);
            _reservedBytes += reservedBytes;
        }
    }

    /// <summary>
    /// Pages LRU entries to disk until either the requested
    /// <paramref name="byteCount"/> bytes of headroom are available
    /// under <see cref="_maxResidentBytes"/> OR the LRU is empty.
    /// Best-effort: returns whether the requested headroom was secured.
    /// Internal plumbing for <see cref="ReserveBytes"/> and direct
    /// test-coverage of the eviction loop; production callers should use
    /// <see cref="ReserveBytes"/> instead so the headroom they secured
    /// is held against concurrent allocators.
    /// </summary>
    /// <param name="byteCount">Bytes of headroom to make available.</param>
    /// <returns>True if the pool now has at least
    /// <paramref name="byteCount"/> bytes of free budget; false if it
    /// emptied its LRU and still doesn't (caller's allocation may push
    /// the pool past budget; <see cref="EvictIfOverBudget"/> on the
    /// next register will recover).</returns>
    /// <remarks>
    /// <para>byteCount &lt;= 0 is a no-op. The free-bytes calculation
    /// includes <see cref="_reservedBytes"/> so a concurrent
    /// AllocateStreaming (whose reservation hasn't yet been committed
    /// via Register) can't double-spend the same headroom.</para>
    /// </remarks>
    internal bool EvictUntilFreeBytes(long byteCount)
    {
        if (byteCount <= 0) return true;
        lock (_lock)
        {
            ThrowIfDisposed();
            return EvictUntilFreeBytesUnlocked(byteCount);
        }
    }

    /// <summary>Caller already holds <see cref="_lock"/>. Same contract as
    /// <see cref="EvictUntilFreeBytes"/>.</summary>
    private bool EvictUntilFreeBytesUnlocked(long byteCount)
    {
        // Oversize-request short-circuit: the caller is asking for more
        // headroom than the entire pool budget. Even draining every
        // resident entry to disk wouldn't satisfy them, so the loop
        // below would do a full LRU flush only to return false at the
        // end — flushing every warm weight for nothing and forcing a
        // round of foreground rehydrates afterward. Bail out before we
        // touch the LRU: the caller's allocation will overshoot budget
        // by (byteCount - max), and EvictIfOverBudget on the next
        // Register will catch up the same way it would have without
        // this call.
        if (byteCount > _maxResidentBytes) return false;

        // "Free bytes available" = budget - resident - reserved. We loop
        // until either we have at least byteCount free, OR the LRU is
        // empty. Including _reservedBytes is what closes the TOCTOU
        // race between concurrent AllocateStreaming calls — without
        // it, both callers would observe the same headroom and
        // overshoot.
        while (_maxResidentBytes - _residentBytes - _reservedBytes < byteCount && _lruOrder.Count > 0)
        {
            if (!EvictOneLruEntry(protectedHandleId: null)) break;
        }
        return _maxResidentBytes - _residentBytes - _reservedBytes >= byteCount;
    }

    /// <summary>
    /// Atomically pages out LRU entries to free at least
    /// <paramref name="byteCount"/> bytes of headroom AND records the
    /// reservation against <see cref="_reservedBytes"/> so a concurrent
    /// caller can't pass the same eviction gate. Internal plumbing for
    /// <see cref="WeightRegistry.AllocateStreaming{T}"/>; release happens
    /// through <see cref="WeightRegistry.RegisterWeight{T}"/> (commits
    /// reserved → resident) or <see cref="WeightRegistry.UnregisterWeight{T}"/>
    /// (returns headroom to the budget). External code should never
    /// call this directly: the byteCount-based release path takes no
    /// opaque token and so can't validate that the right amount is
    /// being released; routing all calls through WeightRegistry keeps
    /// the bookkeeping coherent.
    /// </summary>
    /// <param name="byteCount">Bytes of headroom to reserve. Non-positive
    /// is a no-op (returns true).</param>
    /// <returns>True if the reservation was secured under budget; false
    /// when the request exceeds the entire budget. False reservations
    /// are still recorded — the caller will cause a transient overshoot
    /// until the next Register's <see cref="EvictIfOverBudget"/> walk
    /// catches up.</returns>
    internal bool ReserveBytes(long byteCount)
    {
        if (byteCount <= 0) return true;
        lock (_lock)
        {
            ThrowIfDisposed();
            bool secured = EvictUntilFreeBytesUnlocked(byteCount);
            _reservedBytes += byteCount;
            return secured;
        }
    }

    /// <summary>
    /// Releases bytes previously reserved via <see cref="ReserveBytes"/>.
    /// Internal plumbing — called by
    /// <see cref="WeightRegistry.RegisterWeight{T}"/> just before the
    /// committed bytes land in <see cref="_residentBytes"/>, or by
    /// <see cref="WeightRegistry.UnregisterWeight{T}"/> when the caller
    /// bails before Register. External callers must go through
    /// UnregisterWeight rather than calling this directly: the raw
    /// byteCount API has no opaque token to prove the release amount
    /// matches the prior reservation, and a mismatch would silently
    /// floor at zero (see floor logic below).
    /// </summary>
    /// <param name="byteCount">Bytes to release. Non-positive is a no-op.</param>
    internal void ReleaseReservation(long byteCount)
    {
        if (byteCount <= 0) return;
        lock (_lock)
        {
            // No ThrowIfDisposed here: a tensor that was reserved against
            // an old pool but never registered may be released after a
            // Configure swap. The reservation accounting is best-effort
            // bookkeeping — it doesn't affect resident bytes once the
            // pool is disposed.
            if (_disposed) return;
            _reservedBytes -= byteCount;
            // Floor at zero — defensive against double-release. Bumping
            // a "release without reserve" exception would turn a
            // bookkeeping mistake into a tensor leak, which is worse.
            if (_reservedBytes < 0) _reservedBytes = 0;
        }
    }

    /// <summary>Bytes reserved by in-flight
    /// <see cref="WeightRegistry.AllocateStreaming{T}"/> calls: memory
    /// the pool has promised to tensors being streamed in but not yet
    /// counted as resident.</summary>
    public long ReservedBytes
    {
        get { lock (_lock) return _reservedBytes; }
    }

    /// <summary>
    /// Evicts a single LRU entry to disk. Returns true if an entry was
    /// evicted, false if the LRU is empty (or only contains the
    /// protected handle). Extracted so <see cref="EvictIfOverBudget"/>
    /// and <see cref="EvictUntilFreeBytes"/> share the same eviction
    /// machinery without duplicating the LZ4-encode + stream-write
    /// path.
    /// </summary>
    /// <remarks>Caller already holds <see cref="_lock"/>.</remarks>
    private bool EvictOneLruEntry(long? protectedHandleId)
    {
        // Caller already holds _lock.
        if (_lruOrder.Count == 0) return false;
        var victim = _schedule is null
            ? SelectLruVictim(protectedHandleId)
            : SelectBeladyVictim(protectedHandleId);
        if (victim is null) return false;
        return EvictNodeInternal(victim);
    }

    // LRU: the tail (least-recently-used), skipping the protected handle.
    private LinkedListNode<long>? SelectLruVictim(long? protectedHandleId)
    {
        var oldest = _lruOrder.Last;
        while (oldest is not null && protectedHandleId.HasValue && oldest.Value == protectedHandleId.Value)
            oldest = oldest.Previous;
        return oldest;
    }

    // Belady: among resident entries, the one whose NEXT scheduled access is
    // furthest in the future (or never) — provably the minimal-fault choice. O(R)
    // over the resident set (bounded by budget); ties resolved toward LRU tail.
    private LinkedListNode<long>? SelectBeladyVictim(long? protectedHandleId)
    {
        LinkedListNode<long>? best = null;
        long bestDist = long.MinValue;
        // Walk LRU tail→head so equal-distance ties pick the less-recently-used one.
        for (var node = _lruOrder.Last; node is not null; node = node.Previous)
        {
            long h = node.Value;
            if (protectedHandleId.HasValue && h == protectedHandleId.Value) continue;
            long dist = NextAccessDistance(h);
            if (dist > bestDist) { bestDist = dist; best = node; }
            if (dist == long.MaxValue) break; // never used again → evict immediately
        }
        // Fall back to LRU if the schedule somehow knows none of them (shouldn't happen).
        return best ?? SelectLruVictim(protectedHandleId);
    }

    // Distance (in accesses) from the current schedule cursor to handle h's next
    // occurrence, wrapping to the next cycle. long.MaxValue if h is not scheduled.
    private long NextAccessDistance(long handle)
    {
        if (_scheduleOccurrences is null || _schedule is null) return long.MaxValue;
        if (!_scheduleOccurrences.TryGetValue(handle, out var positions)) return long.MaxValue;
        // Smallest position >= _schedulePos via binary search.
        int lo = 0, hi = positions.Length;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (positions[mid] >= _schedulePos) hi = mid; else lo = mid + 1; }
        if (lo < positions.Length) return positions[lo] - _schedulePos;
        // Wrap: first occurrence in the next cycle.
        return (long)_schedule.Length - _schedulePos + positions[0];
    }

    // Advance the schedule cursor to just past handle h's next occurrence, so the
    // cursor tracks the real access stream even if it skips/reorders slightly.
    private void AdvanceSchedule(long handle)
    {
        if (_scheduleOccurrences is null || _schedule is null) return;
        if (!_scheduleOccurrences.TryGetValue(handle, out var positions)) return;
        int lo = 0, hi = positions.Length;
        while (lo < hi) { int mid = (lo + hi) >> 1; if (positions[mid] >= _schedulePos) hi = mid; else lo = mid + 1; }
        int next = lo < positions.Length ? positions[lo] : positions[0];
        _schedulePos = (next + 1) % _schedule.Length;
    }

    private void EvictIfOverBudget(long? protectedHandleId = null)
    {
        // Caller already holds _lock.
        while (_residentBytes > _maxResidentBytes && _lruOrder.Count > 0)
        {
            if (!EvictOneLruEntry(protectedHandleId)) break;
        }
    }

    /// <summary>
    /// Returns and clears the handles the pool has paged out to disk since the
    /// last drain, so <see cref="WeightRegistry"/> can drop the owning tensors'
    /// resident <c>_data</c> (see <c>_pendingOwnerDrops</c>). The pool frees
    /// only its own byte[] snapshot on eviction; the tensor's GC-heap copy —
    /// re-materialised by transparent auto-rehydrate — is freed by the registry
    /// after this drain, keeping the resident set bounded. Returns
    /// <see cref="Array.Empty{T}"/> when nothing was evicted. Snapshot is taken
    /// under <see cref="_lock"/> so it's internally consistent; the registry
    /// performs the actual drops (tensor-storage CAS only, no pool/registry
    /// lock) after this returns.
    /// </summary>
    internal long[] DrainEvictedHandles()
    {
        lock (_lock)
        {
            if (_pendingOwnerDrops.Count == 0) return Array.Empty<long>();
            long[] result = new long[_pendingOwnerDrops.Count];
            _pendingOwnerDrops.CopyTo(result);
            _pendingOwnerDrops.Clear();
            return result;
        }
    }

    /// <summary>
    /// Pages a single LRU entry to disk. Extracted from
    /// <see cref="EvictIfOverBudget"/> so
    /// <see cref="EvictUntilFreeBytes"/> can drive the same eviction
    /// machinery via a different stop condition (free bytes vs. budget).
    /// Returns true if an entry was evicted; false if the LRU is empty
    /// or contains only the protected handle.
    /// </summary>
    /// <remarks>Caller already holds <see cref="_lock"/>.</remarks>
    private bool EvictNodeInternal(LinkedListNode<long> oldest)
    {
        long id = oldest.Value;

        if (!_entries.TryGetValue(id, out var entry) || entry.Data is null)
        {
            // Stale LRU node (entry already evicted/unregistered) — drop.
            _lruOrder.Remove(oldest);
            _lruIndex.Remove(id);
            return true; // we did make progress — try the next iteration
        }

        // A device reading the bytes in place stops (and they are unpinned) before they are written out and dropped.
        ReleasePinUnlocked(entry);

        // Page out: write to backing store, drop resident reference,
        // remove from LRU index (Rehydrate re-adds it). When
        // EnableCompression is true, LZ4-compress before writing —
        // ~30-40% disk-footprint reduction on near-Gaussian fp32
        // weights. UncompressedBytes is the rehydration target size;
        // PagedOutBytes is what's actually on disk.
        //
        // Memory-peak optimisation: stream-write the encoded bytes
        // directly from the rented LZ4 buffer (no intermediate
        // `new byte[encoded]` copy) and null out entry.Data
        // immediately after the write. The previous code kept
        // entry.Data + encodeBuf + toWrite all live across the
        // disk write — for a 268 MB tensor that peaked at ~716 MB
        // resident during eviction, reintroducing OOMs on the
        // memory-bound models this feature is meant to help. After
        // this change peak is entry.Data + encodeBuf ≈ ~536 MB,
        // and entry.Data is freed BEFORE the write returns.
        int uncompressed = entry.DataLength;

        // Clean/dirty eviction. Once an entry's backing file has been written it
        // holds that entry's exact bytes for the rest of its life: callers can
        // never mutate entry.Data (Rehydrate hands out a ReadOnlySpan and
        // RehydrateInto returns a copy), so entry.Data is only ever (a) the bytes
        // passed to Register — dirty until first written — or (b) bytes just read
        // back from this same file by Rehydrate — clean. Re-writing and
        // re-LZ4-compressing a CLEAN entry on every subsequent eviction is pure
        // waste, and it is the dominant cost of a read-only forward/backward pass
        // (every layer's rehydrate evicts a clean peer). A clean entry is simply
        // dropped; its file, PagedOutBytes, UncompressedBytes and IsCompressed all
        // stay valid for the next Rehydrate. Only genuinely-new content (a freshly
        // Registered entry, or one explicitly marked dirty by MarkDirty) is written.
        if (entry.BackingFileCurrent)
        {
            entry.Data = null;
            _cleanEvictionCount++;
            _cleanEvictionBytesSkipped += entry.PagedOutBytes;
        }
        else
        {
            int paged;
            bool compressed = false;
            if (_enableCompression)
            {
                // LZ4 worst-case bound is uncompressed + (uncompressed/255) + 16.
                // Rent from ArrayPool to keep the encode buffer pooled
                // across evictions instead of allocating a fresh worst-
                // case buffer each time.
                int maxOut = LZ4Codec.MaximumOutputSize(uncompressed);
                byte[] encodeBuf = ArrayPool<byte>.Shared.Rent(maxOut);
                try
                {
                    int encoded = LZ4Codec.Encode(entry.Data, 0, uncompressed, encodeBuf, 0, maxOut);
                    if (encoded > 0 && encoded < uncompressed)
                    {
                        // Append the encoded slice to the single contiguous backing
                        // file (no intermediate byte[encoded] copy — the dominant
                        // peak-memory win is preserved).
                        entry.FileOffset = AppendToBacking(encodeBuf, encoded);
                        paged = encoded;
                        compressed = true;
                    }
                    else
                    {
                        // Compression didn't shrink the payload (entropy too
                        // high or below LZ4's break-even) — append entry.Data raw
                        // and flag IsCompressed=false so Rehydrate doesn't decode.
                        entry.FileOffset = AppendToBacking(entry.Data, uncompressed);
                        paged = uncompressed;
                        compressed = false;
                    }
                }
                finally
                {
                    // clearArray:true so the next renter doesn't observe the
                    // previous tenant's serialized weight bytes — these are
                    // model parameters, often proprietary, and a downstream
                    // consumer renting the same buffer would see them
                    // unzeroed. The clear cost is amortized against the
                    // disk write latency anyway.
                    ArrayPool<byte>.Shared.Return(encodeBuf, clearArray: true);
                }
            }
            else
            {
                entry.FileOffset = AppendToBacking(entry.Data, uncompressed);
                paged = uncompressed;
            }
            // Free entry.Data IMMEDIATELY now that the bytes are durably
            // on disk. Any further work (counter updates, LRU bookkeeping)
            // doesn't need the resident copy. Holding it alive across
            // the rest of this method (or worse, until the next eviction)
            // would defeat the whole eviction.
            entry.Data = null;
            entry.PagedOutBytes = paged;
            entry.UncompressedBytes = uncompressed;
            entry.IsCompressed = compressed;
            entry.BackingFileCurrent = true;
            _diskWriteBytes += paged;
            _compressedBytesTotal += paged;
            _uncompressedBytesTotal += uncompressed;
        }
        _evictionCount++;
        Interlocked.Add(ref _residentBytes, -entry.ResidentBytes);
        entry.ResidentBytes = 0;
        _lruOrder.Remove(oldest);
        _lruIndex.Remove(id);
        // Record the page-out so WeightRegistry can drop the owning tensor's
        // resident _data on its next drain — but ONLY in transparent mode.
        // With explicit orchestration the model owns residency (and a
        // concurrent reader could be mid-read on the very weight we'd drop),
        // so leave the owner copy alone and keep DrainEvictedHandles empty.
        // Only the real page-out path records — the stale-node branch above
        // (entry.Data already null) was paged out earlier and recorded then.
        if (_transparentAutoEviction)
            _pendingOwnerDrops.Add(id);
        return true;
    }

    // Backing files are flat raw bytes (or LZ4-compressed bytes when
    // EnableCompression is on). No magic header / version prefix —
    // backing files are tied to a single pool's lifetime (deleted on
    // Dispose), so cross-version compatibility doesn't apply. If the
    // pool is ever extended to support persistent state across process
    // restarts, add `[u32 magic][u32 version]` here and adjust Rehydrate
    // to validate before LZ4Codec.Decode.
    // Lazily opens the single contiguous backing file (read-write, exclusive).
    // Caller holds _lock.
    private FileStream BackingFile()
        => _backingFile ??= new FileStream(
            BackingFilePath,
            // FileShare.Read (not None) so a zero-copy reader can open a
            // read-only memory-mapping of the same file concurrently with the
            // pool's append handle. The pool stays the only WRITER (no other
            // handle is granted write), so the append-only contract is intact.
            FileMode.Create, FileAccess.ReadWrite, FileShare.Read,
            DefaultBufferSize,
            // DELETE-ON-CLOSE IS THE ONLY RECLAIM THAT SURVIVES A KILL.
            //
            // Dispose() deletes _backingDir, which is correct and which never
            // runs when the process dies first -- and a test host that OOMs or
            // is killed is the normal case here, not the exotic one. Measured on
            // a developer machine: 430 stranded pool directories accumulated in
            // eight days, 257 GB total, the largest single backing.bin 117 GB.
            // The disk hit zero and every build on the box started failing.
            //
            // With DeleteOnClose the kernel drops the file when the LAST handle
            // to it closes, including the handles it closes on our behalf when
            // the process dies abnormally. Nothing is left but an empty
            // directory, which SweepOrphanedBackingStores below reclaims.
            //
            // Safe against the zero-copy mmap path: MmapTensorMemoryManager
            // opens the same file with FileShare.Delete (a delete-pending file
            // is legal to map), and this handle still grants FileShare.Read, so
            // the reader's access is unchanged. The file's bytes stay live for
            // every existing mapping until the last one is released -- Windows
            // unlinks the name, not the data.
            //
            // On Unix the runtime emulates this by unlinking at close, so a
            // SIGKILL still strands the file there. That is exactly why the
            // sweep exists as well: belt and braces, and the sweep is the only
            // half that can clean up what previous builds already stranded.
            FileOptions.DeleteOnClose);

    // FileStream's own default. Named because the FileOptions overload has no
    // form that omits it, and a silently different buffer size here would be a
    // performance change smuggled in behind a lifetime fix.
    private const int DefaultBufferSize = 4096;

    // Absolute path of the single contiguous backing file. Stable for the
    // pool's lifetime; used by the zero-copy mmap path.
    private string BackingFilePath => Path.Combine(_backingDir, "backing.bin");

    /// <summary>
    /// For the zero-copy mmap path: if <paramref name="handleId"/> is currently
    /// paged out to a stable, uncompressed slice of the backing file whose bytes
    /// are the tensor's NATIVE element bytes, returns that slice (file + offset +
    /// length) so the caller can alias it read-only. Pure lookup — does NOT touch
    /// LRU heat, resident accounting, or eviction. Returns false when the entry is
    /// resident, compressed, or never paged out (no zero-copy is possible).
    /// </summary>
    public bool TryGetZeroCopyByteRange(long handleId, out string path, out long fileOffset, out int byteLength)
    {
        path = string.Empty;
        fileOffset = -1;
        byteLength = 0;
        lock (_lock)
        {
            ThrowIfDisposed();
            if (!_entries.TryGetValue(handleId, out var entry)) return false;
            // Must be paged out to a current, uncompressed file slice. Compressed
            // (LZ4) or bf16/int8/lossless-encoded bytes can't be aliased — they
            // require a decode pass, which is a copy by definition.
            if (entry.Data is not null) return false;            // resident — caller's fast path already avoids a copy
            if (entry.IsCompressed) return false;                // LZ4 needs decode
            if (!entry.BackingFileCurrent) return false;         // slice not guaranteed to hold current bytes
            if (entry.FileOffset < 0) return false;              // never paged out
            if (entry.PagedOutBytes <= 0 || entry.PagedOutBytes > int.MaxValue) return false;
            path = BackingFilePath;
            fileOffset = entry.FileOffset;
            byteLength = (int)entry.PagedOutBytes;
            return true;
        }
    }

    // Appends `count` bytes from `buf` to the backing file and returns the offset
    // the slice was written at. Append-only — entries land contiguously in
    // first-eviction order. Caller holds _lock.
    private long AppendToBacking(byte[] buf, int count)
    {
        var fs = BackingFile();
        long offset = _backingLength;
        fs.Seek(offset, SeekOrigin.Begin);
        fs.Write(buf, 0, count);
        fs.Flush();
        _backingLength += count;
        return offset;
    }

    // Reads exactly `count` bytes at `offset` from the backing file. Caller holds _lock.
    private byte[] ReadFromBacking(long offset, int count)
    {
        var fs = BackingFile();
        fs.Seek(offset, SeekOrigin.Begin);
        var buf = new byte[count];
        int read = 0;
        while (read < count)
        {
            int r = fs.Read(buf, read, count - read);
            if (r <= 0) break;
            read += r;
        }
        if (read != count)
            throw new InvalidOperationException(
                $"Streaming backing file: short read at offset {offset} ({read}/{count} bytes).");
        return buf;
    }

    /// <summary>Directory-name prefix for every pool's backing store.</summary>
    internal const string BackingDirPrefix = "aidotnet-streaming-pool-";

    /// <summary>
    /// A backing directory younger than this is never swept, however dead it
    /// looks. It is a coarse backstop only — <see cref="_liveBackingDirs"/> is
    /// what actually protects a live pool, at any age.
    /// </summary>
    internal static readonly TimeSpan OrphanMinimumAge = TimeSpan.FromHours(1);

    /// <summary>
    /// Path equality as the filesystem sees it. Getting this wrong in the
    /// permissive direction schedules a redundant sweep, which is harmless;
    /// getting it wrong in the strict direction fails to recognise a LIVE
    /// pool's directory and deletes it, which is not.
    /// </summary>
    private static readonly StringComparer PathComparer =
        Path.DirectorySeparatorChar == '\\' ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal;

    private static readonly object SweepState = new();

    /// <summary>
    /// Base directories already swept, BY PATH.
    ///
    /// <para>This was a single process-wide flag. With it, the first pool to be
    /// constructed swept its own base directory and every pool afterwards
    /// skipped — so a process that used the temp directory and then a custom
    /// <see cref="GpuOffloadOptions.StreamingBackingStorePath"/> swept only the
    /// first, and orphans under the second accumulated forever. One sweep per
    /// distinct base directory is the actual intent.</para>
    /// </summary>
    private static readonly HashSet<string> _sweptBaseDirs = new(PathComparer);

    /// <summary>
    /// Backing directories belonging to pools that are ALIVE right now.
    ///
    /// <para>The file lock cannot protect these on its own. A pool creates its
    /// directory in the constructor but only opens backing.bin on its FIRST
    /// page-out, so a pool that stays under budget has an empty directory and no
    /// handle to detect. Once that directory ages past
    /// <see cref="OrphanMinimumAge"/>, a later pool's sweep would delete it out
    /// from under its living owner, and the owner's next page-out would fail
    /// because <c>FileMode.Create</c> cannot create a file under a directory
    /// that is gone.</para>
    ///
    /// <para>Registered in the constructor, removed in <see cref="Dispose"/>.</para>
    /// </summary>
    private static readonly HashSet<string> _liveBackingDirs = new(PathComparer);

    /// <summary>Full path, with any trailing separator removed, for set comparison.</summary>
    private static string NormalizePath(string path)
    {
        try
        {
            return Path.GetFullPath(path)
                .TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
        }
        catch
        {
            // An unresolvable path cannot match a real directory either way.
            return path;
        }
    }

    private static void RegisterLivePool(string backingDir)
    {
        lock (SweepState) _liveBackingDirs.Add(NormalizePath(backingDir));
    }

    private static void UnregisterLivePool(string backingDir)
    {
        lock (SweepState) _liveBackingDirs.Remove(NormalizePath(backingDir));
    }

    private static bool IsLivePool(string dir)
    {
        lock (SweepState) return _liveBackingDirs.Contains(NormalizePath(dir));
    }

    private static void ScheduleOrphanSweep(string baseDir)
    {
        // TOKEN: an escape hatch for anyone debugging a stranded pool, who
        // needs the evidence to still be there when they look.
        if (!AiDotNet.Tensors.Helpers.TensorMemoryOptions.StreamingPoolSweep)
            return;

        // Per base directory, not per process. The lock is held only for a set
        // insert -- the directory walk happens on the background thread, so the
        // constructor's hot path still does not wait on I/O.
        lock (SweepState)
        {
            if (!_sweptBaseDirs.Add(NormalizePath(baseDir))) return;
        }

        // Background + IsBackground so a sweep of a large temp directory can
        // never delay process exit, and never delays pool construction.
        var thread = new Thread(() => { try { SweepOrphanedBackingStores(baseDir); } catch { /* best-effort */ } })
        {
            IsBackground = true,
            Name = "aidotnet-streaming-pool-sweep",
        };
        AiDotNet.Tensors.Helpers.DetachedContext.Start(thread);
    }

    /// <summary>
    /// Deletes backing directories left behind by pools whose process died.
    ///
    /// <para>WHY THIS IS NEEDED AT ALL: <see cref="Dispose"/> deletes the
    /// directory, and a killed process never reaches it. DeleteOnClose (see
    /// <c>BackingFile</c>) reclaims the BYTES on Windows, but the empty
    /// directory survives, and on Unix a SIGKILL strands the file too. Neither
    /// half can clean up what a previous build already stranded — only this
    /// can.</para>
    ///
    /// <para>AN ORPHAN MUST CLEAR FOUR GATES, because this method deletes
    /// recursively and a false positive destroys live data:</para>
    /// <list type="number">
    /// <item>The name is one WE mint — prefix plus a 32-digit "N" Guid. A
    /// directory that merely starts with the prefix, such as a person's
    /// <c>aidotnet-streaming-pool-backup</c>, is not ours to delete.</item>
    /// <item>It is not registered in <see cref="_liveBackingDirs"/>. This is
    /// what protects a living pool that has not paged out yet and therefore has
    /// no file to lock.</item>
    /// <item>It is older than <paramref name="minimumAge"/> — a backstop for
    /// pools belonging to OTHER processes, which we cannot see registered.</item>
    /// <item>Its backing.bin, if present, opens exclusively. A running pool
    /// holds that file with <see cref="FileShare.Read"/>, so the probe fails
    /// while its owner lives and succeeds once the owner is gone.</item>
    /// </list>
    ///
    /// <para>Every failure is swallowed. A machine that cannot delete a stale
    /// temp directory has a problem this method is not entitled to escalate.</para>
    /// </summary>
    /// <returns>Number of directories reclaimed.</returns>
    internal static int SweepOrphanedBackingStores(string baseDir, TimeSpan? minimumAge = null)
    {
        int reclaimed = 0;
        DateTime cutoff = DateTime.UtcNow - (minimumAge ?? OrphanMinimumAge);

        string[] candidates;
        try { candidates = Directory.GetDirectories(baseDir, BackingDirPrefix + "*"); }
        catch { return 0; }

        foreach (string dir in candidates)
        {
            try
            {
                // Gate 1 -- is this name one we could have created at all?
                if (!IsPoolDirectoryName(Path.GetFileName(dir))) continue;

                // Gate 2 -- a pool in THIS process that is still alive. Checked
                // before the age gate because it is authoritative at any age.
                if (IsLivePool(dir)) continue;

                // Gate 3 -- young enough that another process's pool may still
                // be starting up inside it.
                if (Directory.GetCreationTimeUtc(dir) > cutoff) continue;

                // Gate 4 -- somebody still holds the backing file.
                string backing = Path.Combine(dir, "backing.bin");
                if (File.Exists(backing) && !CanOpenExclusively(backing)) continue;

                Directory.Delete(dir, recursive: true);
                reclaimed++;
            }
            catch
            {
                // Raced with its owner, permissions, or a handle we cannot see.
                // Leaving it is always safe; the next process sweeps again.
            }
        }

        return reclaimed;
    }

    /// <summary>
    /// Is this directory name one the pool itself would have minted — the
    /// prefix followed by exactly a 32-digit hexadecimal Guid ("N" format)?
    ///
    /// <para>A prefix match alone is not ownership. <c>GetDirectories</c> with
    /// <c>prefix + "*"</c> happily returns <c>aidotnet-streaming-pool-backup</c>
    /// or <c>...-old</c>, and this method deletes recursively.</para>
    /// </summary>
    internal static bool IsPoolDirectoryName(string? name)
    {
        if (name is null || name.Length != BackingDirPrefix.Length + 32) return false;
        if (!name.StartsWith(BackingDirPrefix, StringComparison.Ordinal)) return false;
        for (int i = BackingDirPrefix.Length; i < name.Length; i++)
        {
            char c = name[i];
            bool hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
            if (!hex) return false;
        }
        return true;
    }

    /// <summary>
    /// True when nothing else holds the file — the signal that its owning pool
    /// is gone. Opening for READ with <see cref="FileShare.None"/> is refused
    /// while any other handle is open, which is precisely the question.
    /// </summary>
    private static bool CanOpenExclusively(string path)
    {
        try
        {
            using var probe = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None);
            return true;
        }
        catch (IOException) { return false; }
        catch (UnauthorizedAccessException) { return false; }
    }

    /// <summary>
    /// Closes the backing-file handle and NOTHING else — the directory, the
    /// entries and the pool's usability are left alone.
    ///
    /// <para>Exists so that delete-on-close can be tested for what it actually
    /// is. <see cref="Dispose"/> closes the handle and then deletes the whole
    /// directory, so "backing.bin is gone after Dispose" is true whether or not
    /// <c>FileOptions.DeleteOnClose</c> is set — a test asserting it proves
    /// nothing and would keep passing if the flag were dropped. Closing the
    /// handle in isolation is the only in-process way to observe the kernel
    /// reclaiming the file on its own.</para>
    ///
    /// <para>The next page-out reopens the file through <c>BackingFile()</c>
    /// with <c>FileMode.Create</c>, so calling this does not break the pool —
    /// it discards already-paged-out bytes, which is why it is not public.</para>
    /// </summary>
    internal void CloseBackingFileForTests()
    {
        lock (_lock)
        {
            try { _backingFile?.Dispose(); } catch { /* best-effort */ }
            _backingFile = null;
        }
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed) return;
            _disposed = true;
            // Device readers of pinned bytes stop before the bytes go; a failure is reported, not thrown from Dispose.
            int pinFailures = 0;
            string? firstPinFailure = null;
            foreach (var e in _entries.Values)
            {
                try { ReleasePinUnlocked(e); }
                catch (Exception ex) { pinFailures++; firstPinFailure ??= ex.Message; }
            }
            // Their bytes stay pinned (ReleasePinUnlocked). The warning goes to user-supplied trace listeners: one
            // that throws must not stop the cleanup below, which a second Dispose (already _disposed) cannot finish.
            if (pinFailures > 0)
            {
                try
                {
                    System.Diagnostics.Trace.TraceWarning(
                        $"Streaming pool dispose: {pinFailures} device reader(s) failed to release pinned bytes (they stay pinned): {firstPinFailure}");
                }
                catch (Exception)
                {
                    // A diagnostic failure must not interrupt the release of the remaining entries and the backing file.
                }
            }
            // Free resident byte[]s + LRU bookkeeping eagerly so Dispose
            // doesn't leave the dictionary populated until GC. Without this,
            // a long-lived host that swaps pools via Configure() would hold
            // every old pool's resident bytes in memory until the next GC.
            _entries.Clear();
            _lruOrder.Clear();
            _lruIndex.Clear();
            _pendingOwnerDrops.Clear();
            // Atomic write so the lock-free ResidentBytes property doesn't
            // see torn values on 32-bit hosts (net471 x86 still ships).
            Interlocked.Exchange(ref _residentBytes, 0);
            // Close the single backing-file handle before the directory delete.
            try { _backingFile?.Dispose(); } catch { /* best-effort */ }
            _backingFile = null;
        }
        // Backing-store deletion outside the lock — Directory.Delete on a
        // large pool can be slow, and there's no in-memory state to
        // protect anymore.
        try { if (Directory.Exists(_backingDir)) Directory.Delete(_backingDir, recursive: true); }
        catch { /* best-effort */ }
        // Deregister LAST. Until the directory is actually gone this pool still
        // owns it, and a concurrent sweep must not race the delete above.
        // Unconditional: if the delete failed, what remains is a genuine orphan
        // and the next sweep should be free to reclaim it.
        UnregisterLivePool(_backingDir);
    }

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(StreamingTensorPool));
    }

    private sealed class Entry
    {
        public byte[]? Data;
        // While a device backend reads Data in place (TryReadResidentPinned): Data's GC pin, and per reader the action
        // that ends its use of the address (run under the pool lock before the bytes go or move).
        public GCHandle Pin;
        public List<KeyValuePair<object, Action<IntPtr>>>? PinReaders;
        // Bytes of Data that are the entry's content. Data can be longer: a write-back refills the entry's existing
        // buffer when the new content fits (#2322), so a variable-size (lossless) entry keeps one buffer across steps
        // instead of allocating a fresh one each time. ResidentBytes accounts the whole buffer, which is what is held.
        public int DataLength;
        // Set once Rehydrate has handed out a span over Data. That span must keep reading the bytes it was given, so
        // a write-back then installs a new buffer instead of refilling this one. Cleared when Data is replaced.
        public bool DataLent;
        public long ResidentBytes;
        public long PagedOutBytes;
        // Set during eviction so Rehydrate knows the decompress target
        // size + whether to invoke LZ4Codec.Decode at all.
        public long UncompressedBytes;
        public bool IsCompressed;
        // True iff a backing file exists on disk holding this entry's CURRENT
        // bytes — so a subsequent eviction can drop the resident copy without
        // re-writing. Set after a page-out write and after a rehydrate-from-disk
        // (entry.Data then equals the file); cleared by Register (no file yet)
        // and MarkDirty (content replaced out-of-band). See EvictNodeInternal.
        public bool BackingFileCurrent;
        // Byte offset of this entry's PagedOutBytes in the single contiguous
        // backing file (-1 until first paged out). With clean/dirty eviction each
        // entry is written once, so the file is append-only and entries land
        // contiguously in first-eviction order → large sequential reads + one
        // persistent file handle instead of a file open/close per rehydrate.
        public long FileOffset = -1;
    }

    /// <summary>
    /// Snapshot of pool counters for telemetry. Read at end of inference /
    /// training pass; consumed by AiDotNet's
    /// <c>PredictionModelResult.StreamingReport</c>.
    /// </summary>
    public StreamingPoolReport GetReport()
    {
        lock (_lock)
        {
            ThrowIfDisposed();
            double ratio = _uncompressedBytesTotal > 0
                ? (double)_compressedBytesTotal / _uncompressedBytesTotal
                : 1.0;
            return new StreamingPoolReport
            {
                ResidentBytes = _residentBytes,
                ResidentBytesPeak = _residentBytesPeak,
                RegisteredEntryCount = _entries.Count,
                DiskReadCount = _diskReadCount,
                DiskReadBytes = _diskReadBytes,
                DiskWriteBytes = _diskWriteBytes,
                EvictionCount = _evictionCount,
                CleanEvictionCount = _cleanEvictionCount,
                CleanEvictionBytesSkipped = _cleanEvictionBytesSkipped,
                CompressionRatio = ratio,
                CompressionEnabled = _enableCompression,
                PrefetchHitCount = _prefetchHitCount,
                PrefetchMissCount = _prefetchMissCount,
                PrefetchIssueCount = _prefetchIssueCount,
            };
        }
    }
}

/// <summary>
/// Snapshot of streaming pool counters. Returned by
/// <see cref="StreamingTensorPool.GetReport"/> and surfaced in
/// AiDotNet's <c>PredictionModelResult.StreamingReport</c>.
///
/// <para><b>Default-instance contract:</b> <c>default(StreamingPoolReport)</c>
/// and <c>new StreamingPoolReport()</c> both report
/// <see cref="CompressionRatio"/> = <c>1.0</c> (the documented "no
/// compression has run" value), not the all-zero-struct's <c>0.0</c>.
/// This matters for consumers that surface telemetry before any
/// streaming registration has happened — a 0.0 ratio would imply
/// "perfect compression" which is misleading. The normalization is
/// implemented by storing the raw ratio in a private field and
/// returning <c>1.0</c> when it's <c>&lt;= 0</c>.</para>
/// </summary>
public readonly record struct StreamingPoolReport
{
    /// <summary>Currently resident bytes (uncompressed).</summary>
    public long ResidentBytes { get; init; }

    /// <summary>Peak resident bytes observed since the pool was
    /// created. Helpful for tuning
    /// <see cref="GpuOffloadOptions.StreamingPoolMaxResidentBytes"/>
    /// — set the budget just above the peak to avoid eviction churn.</summary>
    public long ResidentBytesPeak { get; init; }

    /// <summary>Total entries in the pool (resident + paged out).</summary>
    public int RegisteredEntryCount { get; init; }

    /// <summary>Number of times the backing store had to be read to
    /// rehydrate an entry. High values relative to entry count
    /// indicate the resident budget is too small / the prefetch
    /// window is too small relative to the access pattern.</summary>
    public long DiskReadCount { get; init; }

    /// <summary>Total bytes read from the backing store.</summary>
    public long DiskReadBytes { get; init; }

    /// <summary>Total bytes written to the backing store across all
    /// evictions (compressed size when compression is on).</summary>
    public long DiskWriteBytes { get; init; }

    /// <summary>Number of eviction events. Each event may page out
    /// one entry.</summary>
    public long EvictionCount { get; init; }

    /// <summary>Of <see cref="EvictionCount"/>, the evictions that skipped the
    /// disk write+compress because the backing file already held the entry's
    /// current bytes (clean/dirty eviction). High relative to EvictionCount on a
    /// read-heavy workload (forward/backward) is the expected, healthy case.</summary>
    public long CleanEvictionCount { get; init; }

    /// <summary>Total on-disk bytes NOT re-written thanks to clean-eviction
    /// skips — the write I/O (and LZ4 compression) saved versus re-persisting
    /// every eviction.</summary>
    public long CleanEvictionBytesSkipped { get; init; }

    // Backing field for CompressionRatio. The default value of zero
    // (from default(StreamingPoolReport)) is interpreted as "no
    // compression has run" and surfaced as 1.0 by the property's
    // getter. Real values from GetReport() are always > 0 (LZ4 never
    // emits zero-byte output for non-empty input).
    private readonly double _compressionRatioRaw;

    /// <summary>Average compressed/uncompressed ratio across all
    /// evictions, weighted by uncompressed byte count. <c>1.0</c> when
    /// no compression has run; lower is better. Typical for fp32
    /// weights: 0.6–0.7. Reading this on a default-constructed
    /// instance returns <c>1.0</c> (not <c>0.0</c>) so consumers that
    /// surface telemetry before any streaming registration don't
    /// report a misleading "perfect compression" ratio.</summary>
    public double CompressionRatio
    {
        get => _compressionRatioRaw <= 0.0 ? 1.0 : _compressionRatioRaw;
        init => _compressionRatioRaw = value;
    }

    /// <summary>Whether <see cref="GpuOffloadOptions.EnableCompression"/>
    /// was set when the pool was constructed.</summary>
    public bool CompressionEnabled { get; init; }

    /// <summary>Number of foreground
    /// <see cref="WeightRegistry.Materialize{T}"/> calls on a handle
    /// that had a prefetch in flight and found the bytes already
    /// resident — a prefetch (or LRU heat following one) saved a disk
    /// read. High hit rate = prefetch window is well-tuned. Reads on
    /// handles that never had a prefetch issued are NOT counted here
    /// — those are normal hot-cache reads, not prefetch hits.</summary>
    public long PrefetchHitCount { get; init; }

    /// <summary>Foreground Materialize calls that had a prefetch in
    /// flight but had to read from the backing store anyway. High
    /// miss rate = prefetch window is too short, or LRU evicted the
    /// entry before foreground reached it. Reads on handles that
    /// never had a prefetch issued are NOT counted here.</summary>
    public long PrefetchMissCount { get; init; }

    /// <summary>Total <see cref="WeightRegistry.PrefetchAsync{T}"/>
    /// calls that resulted in actual prefetch work. PrefetchIssueCount
    /// far exceeding PrefetchHitCount indicates wasted prefetch work
    /// (rehydrated entries got evicted before being read).</summary>
    public long PrefetchIssueCount { get; init; }
}
