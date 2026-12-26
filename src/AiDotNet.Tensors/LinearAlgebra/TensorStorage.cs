using System;
using System.Runtime.CompilerServices;
using System.Threading;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Shared storage for tensor data. Multiple tensors (views) can reference the same storage
/// with different shapes, strides, and offsets — enabling O(1) Transpose, Reshape, and Slice.
/// </summary>
/// <remarks>
/// <para>This follows the PyTorch Storage model where the actual data lives in a Storage object
/// and Tensor is a view into that storage with shape/stride metadata.</para>
/// <para>Thread-safe reference counting tracks how many tensors/views share this storage.
/// When a tensor is disposed, it calls Release() to decrement the count. When the count
/// reaches zero the storage is eligible for GC (future: pool return).</para>
/// </remarks>
/// <typeparam name="T">The numeric type of the stored elements.</typeparam>
internal sealed class TensorStorage<T> : Engines.DirectGpu.IDeviceResultStorage, CopyOnWriteGuard.IGuardedStorage
{
    private readonly Vector<T> _data;

    /// <summary>
    /// True for the flat storage of a <see cref="Engines.Autodiff.ParameterBuffer{T}"/>: every parameter of a model is
    /// a view into it at its own offset. A device cache keyed on the shared array must resolve such a view at its
    /// offset, never hand it the buffer cached for the whole array (that buffer starts at the FIRST parameter).
    /// </summary>
    internal bool IsParameterBuffer;
    private int _refCount;
    // CopyOnWriteGuard (test-only): set while shared with a copy-on-write clone, with the elements' hash at that time.
    private int _cowSealed;
    private ulong _cowSealHash;
    private int _gpuCacheVersion;
    private bool _trackGpuCacheVersion;
    private ExternalArrayGpuCacheEpoch? _externalArrayGpuCacheEpoch;

    // The shared array this storage wraps, kept until its epoch is resolved. Resolution is LAZY: the weak table is
    // only touched once GPU-cache tracking starts for some wrapper of the array. Eager registration put every
    // zero-copy wrapper -- including each small tensor the allocator hands out -- through a locked
    // ConditionalWeakTable insert plus a GC dependent handle at construction; profiling a small-model CPU fit
    // (AiDotNet DeepAR, Ooples) attributed ~8% of the critical path to that lock and more to the handle/GC work,
    // on a process that never used the GPU cache at all.
    private T[]? _externalArray;

    // Independently constructed zero-copy wrappers can share one array without sharing a
    // TensorStorage. Their GPU cache key is still that array, so they must share its epoch.
    // Keep the weak table off ordinary shape-owned allocation and mutation paths.
    private sealed class ExternalArrayGpuCacheEpoch
    {
        internal int Version;
        internal bool IsTracked;
    }

    private static class ExternalArrayGpuCacheEpochs
    {
        internal static readonly ConditionalWeakTable<T[], ExternalArrayGpuCacheEpoch> Table = new();

        // Set once any epoch has been created. Until then no wrapper can have a peer epoch to find, so storages
        // skip the table entirely (a CPU-only process never sets it).
        internal static volatile bool Any;
    }

    internal static bool HasTrackedExternalArrayEpochs => ExternalArrayGpuCacheEpochs.Any;

    /// <summary>
    /// The external-array epoch, resolved on demand. <paramref name="create"/> = true when this call starts GPU-cache
    /// tracking (the epoch must exist so peers share it); false on mutation paths, which only need an epoch a
    /// peer already created.
    /// </summary>
    private ExternalArrayGpuCacheEpoch? ExternalEpoch(bool create)
    {
        var epoch = _externalArrayGpuCacheEpoch;
        if (epoch is not null || _externalArray is not { } array) return epoch;
        if (create)
        {
            epoch = ExternalArrayGpuCacheEpochs.Table.GetValue(array, static _ => new ExternalArrayGpuCacheEpoch());
            ExternalArrayGpuCacheEpochs.Any = true;
        }
        else if (!ExternalArrayGpuCacheEpochs.Any || !ExternalArrayGpuCacheEpochs.Table.TryGetValue(array, out epoch))
        {
            return null;
        }
        _externalArrayGpuCacheEpoch = epoch;
        return epoch;
    }

    // Shared by ordinary tensor views, separate from the per-tensor autodiff version.
    // CPU-only tensors retain the inference fast path: no atomic counter on mutation.
    internal int GpuCacheVersion
    {
        get
        {
            if (ExternalEpoch(create: true) is { } external)
            {
                if (!Volatile.Read(ref external.IsTracked)) Volatile.Write(ref external.IsTracked, true);
                return Volatile.Read(ref external.Version);
            }
            if (!Volatile.Read(ref _trackGpuCacheVersion)) Volatile.Write(ref _trackGpuCacheVersion, true);
            return Volatile.Read(ref _gpuCacheVersion);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal void IncrementGpuCacheVersionIfTracked()
    {
        if (ExternalEpoch(create: false) is { } external)
        {
            if (Volatile.Read(ref external.IsTracked)) Interlocked.Increment(ref external.Version);
            return;
        }
        if (Volatile.Read(ref _trackGpuCacheVersion)) Interlocked.Increment(ref _gpuCacheVersion);
    }

    /// <summary>
    /// Advances the shared GPU-cache epoch of <paramref name="array"/>, if any wrapper started tracking one, so an
    /// upload cached under that array identity is not reused after the array is refilled with other contents (a
    /// recycled streaming restore array, #2322).
    /// </summary>
    internal static void InvalidateExternalArrayEpoch(T[] array)
    {
        if (array is null || !ExternalArrayGpuCacheEpochs.Any) return;
        if (ExternalArrayGpuCacheEpochs.Table.TryGetValue(array, out var epoch) && Volatile.Read(ref epoch.IsTracked))
            Interlocked.Increment(ref epoch.Version);
    }

    internal void CopyGpuCacheTrackingFrom(TensorStorage<T> source)
    {
        // COW replacement owns a different array. Copy the snapshot, never the external
        // epoch object, or writes to the detached clone would invalidate its former peers.
        if (source.ExternalEpoch(create: false) is { } external)
        {
            _gpuCacheVersion = Volatile.Read(ref external.Version);
            _trackGpuCacheVersion = Volatile.Read(ref external.IsTracked);
        }
        else
        {
            _gpuCacheVersion = Volatile.Read(ref source._gpuCacheVersion);
            _trackGpuCacheVersion = Volatile.Read(ref source._trackGpuCacheVersion);
        }
        _externalArrayGpuCacheEpoch = null;
        _externalArray = null;
    }

    // Streaming-pool zero-copy mmap alias (PR #604, CodeRabbit-Major): when
    // WeightRegistry.TryAliasZeroCopy installs an MmapTensorMemoryManager as
    // this storage's backing Vector, the mapping HAS to outlive every view /
    // RebindStorageFrom that shares the storage — those views can outlive the
    // tensor that installed the alias. So the owner lives at storage scope,
    // disposed exactly when the last ref releases (or an explicit
    // TryClaimExclusive succeeds). Also exposes IsReadOnlyMapped so the
    // write paths (AsWritableSpan / AsWritableMemory / GetDataArray) can
    // throw a clear error instead of faulting in the mapped pages.
    // Owner + writability are published together as one immutable object so a reader that observes a
    // non-null owner always sees the matching writability — and a failed AttachMmapOwner CAS can never
    // leave the existing mapping reporting a new writability (#1715 param-IO writable aliases).
    private sealed class MmapOwnerState : IDisposable
    {
        public MmapOwnerState(IDisposable owner, bool writable) { Owner = owner; Writable = writable; }
        public IDisposable Owner { get; }
        public bool Writable { get; }
        public void Dispose() => Owner.Dispose();
    }

    private MmapOwnerState? _mmapOwner;
    private IDisposable? _gpuBufferOwner;
    internal bool HasGpuBufferOwner => Volatile.Read(ref _gpuBufferOwner) is not null;
    internal bool OwnsGpuBuffer(object buffer) => ReferenceEquals(Volatile.Read(ref _gpuBufferOwner), buffer);
    // Only READ-ONLY aliases gate the write paths (AsWritableSpan / AsWritableMemory / GetDataArray) —
    // a writable alias (#1715) exists to be written, its mutations persist via MAP_SHARED.
    internal bool IsReadOnlyMapped => Volatile.Read(ref _mmapOwner) is { Writable: false };

    /// <summary>
    /// Pins a read-only memory mapping for an export flagged read-only (DLPack). The pages are mapped without write
    /// access, so the hardware keeps the consumer from writing them; storage that is not a read-only mapping throws.
    /// </summary>
    internal System.Buffers.MemoryHandle PinReadOnlyMapping()
    {
        if (Volatile.Read(ref _mmapOwner) is { Writable: false, Owner: System.Buffers.MemoryManager<T> mapping })
            return mapping.Pin();
        throw new InvalidOperationException("Only storage that aliases a read-only memory mapping can be pinned this way.");
    }

    /// <summary>True when this storage aliases a WRITABLE memory-mapped slice (#1715 param-IO): the
    /// mapped file is the weight's canonical storage (mutations persist via MAP_SHARED), so the registry
    /// must not re-materialize it from the pool (stale bytes) nor drop it on ReleaseToPool.</summary>
    internal bool IsWritableMmapped => Volatile.Read(ref _mmapOwner) is { Writable: true };

    /// <summary>
    /// Attaches an IDisposable that will be disposed when this storage's
    /// refcount finally reaches 0. Used by the streaming-pool zero-copy
    /// alias to tie the lifetime of the underlying memory-mapped file to
    /// the lifetime of the shared storage (not the lifetime of any single
    /// tensor that holds a ref). Must be called BEFORE the alias is exposed
    /// to other tensors. <paramref name="writable"/> (#1715) marks a
    /// read-WRITE mapping whose mutations persist — such aliases do NOT gate
    /// the write paths (read-only aliases do, so writes fail loud rather than
    /// faulting the mapped pages).
    /// </summary>
    internal void AttachMmapOwner(IDisposable owner, bool writable = false)
    {
        if (owner is null) throw new ArgumentNullException(nameof(owner));
        // Publish owner + writability atomically: the new state object is fully constructed before the
        // CAS, so a failed CAS (owner already present) leaves the existing state untouched.
        var newState = new MmapOwnerState(owner, writable);
        if (Interlocked.CompareExchange(ref _mmapOwner, newState, null) != null)
        {
            newState.Dispose();
            throw new InvalidOperationException(
                "TensorStorage already has an attached mmap owner; replacing it would leak the prior mapping.");
        }
    }

    /// <summary>
    /// Attaches an owned GPU buffer to this shared storage. Tensor views AddRef the
    /// storage, so the buffer remains valid until the last view is disposed.
    /// </summary>
    internal void AttachGpuBufferOwner(IDisposable owner)
    {
        if (owner is null) throw new ArgumentNullException(nameof(owner));
        if (Interlocked.CompareExchange(ref _gpuBufferOwner, owner, null) != null)
        {
            owner.Dispose();
            throw new InvalidOperationException(
                "TensorStorage already has an attached GPU buffer owner; replacing it would leak the prior buffer.");
        }
    }

    /// <summary>
    /// Atomically replaces any attached GPU buffer owner on this storage and returns the previous
    /// owner (if any) so the caller can release it after queued GPU work completes.
    /// </summary>
    internal IDisposable? ReplaceGpuBufferOwner(IDisposable owner)
    {
        if (owner is null) throw new ArgumentNullException(nameof(owner));
        return Interlocked.Exchange(ref _gpuBufferOwner, owner);
    }

    /// <summary>
    /// Moves the vector's device copy to the host (see <see cref="Engines.DirectGpu.IDeviceResultStorage"/>). When this
    /// storage owns the buffer the vector was bound to, the caller now frees it, so the ownership is dropped too: a later release or rebind then finds no owner and frees nothing twice.
    /// </summary>
    Engines.DirectGpu.IGpuBuffer? Engines.DirectGpu.IDeviceResultStorage.EvacuateToHost(Engines.DirectGpu.IDirectGpuBackend backend,
        Engines.DirectGpu.BufferRetirement? retirement)
    {
        var bound = _data._deviceState?.Buffer;
        var unbound = ((Engines.DirectGpu.IDeviceResultStorage)_data).EvacuateToHost(backend, retirement);
        if (bound is not null && !ReferenceEquals(_data._deviceState?.Buffer, bound))
            Interlocked.CompareExchange(ref _gpuBufferOwner, null, bound);
        return unbound;
    }

    bool Engines.DirectGpu.IDeviceResultStorage.IsBoundTo(Engines.DirectGpu.IGpuBuffer buffer)
        => ReferenceEquals(_data._deviceState?.Buffer, buffer);

    /// <summary>
    /// Creates a new storage wrapping an existing Vector (zero-copy).
    /// </summary>
    /// <exception cref="ArgumentNullException">Thrown when data is null.</exception>
    internal TensorStorage(Vector<T> data, bool shareExternalGpuCacheEpoch = false)
    {
        _data = data ?? throw new ArgumentNullException(nameof(data));
        _refCount = 1;
        // The first storage over a vector is the tensor that created it: an open TensorScope owns it (#1432). A further
        // storage over the same vector wraps an existing tensor's values, which stay their owner's.
        if (Interlocked.Increment(ref data.LiveStorages) == 1 && Engines.TensorScope.Current is not null)
            Engines.TensorScope.OnStorageCreated(data, data.GetBackingArrayIdentity());
        if (shareExternalGpuCacheEpoch
            && data.TryGetBackingArrayIdentity(out var externalArray, out _)   // identity: the epoch table key
            && externalArray is not null)
        {
            _externalArray = externalArray;
        }
        // GPU result arrays can be cached before their wrapping Tensor exists.
        // Tag that storage while its deferred download is still registered.
        if (Helpers.HostSync.HasPendingMaterializations)
        {
            _trackGpuCacheVersion = Helpers.HostSync.IsPending(data)
                || (data.GetBackingArrayIdentity() is { } array
                    && Helpers.HostSync.IsPending(array));
            if (_trackGpuCacheVersion && ExternalEpoch(create: true) is { } external)
                Volatile.Write(ref external.IsTracked, true);
        }
    }

    /// <summary>
    /// Creates a new storage with the specified size.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when size is not positive.</exception>
    internal TensorStorage(int size)
    {
        if (size < 0) throw new ArgumentOutOfRangeException(nameof(size), "Storage size must be non-negative.");
        _data = new Vector<T>(size);
        _refCount = 1;
        _data.LiveStorages = 1;
        if (Engines.TensorScope.Current is not null)
            Engines.TensorScope.OnStorageCreated(_data, _data.GetBackingArrayIdentity());
    }

    /// <summary>
    /// Gets the total number of elements in this storage.
    /// </summary>
    internal int Length => _data.Length;

    /// <summary>
    /// Gets the current reference count (number of tensor views sharing this storage).
    /// </summary>
    internal int RefCount => Volatile.Read(ref _refCount);

    /// <summary>
    /// Increments the reference count atomically. Called when a new view is created from this storage.
    /// Uses compare-and-swap loop to prevent TOCTOU race between disposal check and increment.
    /// </summary>
    /// <exception cref="ObjectDisposedException">Thrown when storage has been fully released.</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal void AddRef()
    {
        while (true)
        {
            int current = Volatile.Read(ref _refCount);
            if (current <= 0)
                throw new ObjectDisposedException(nameof(TensorStorage<T>),
                    "Cannot acquire reference to released storage.");
            if (Interlocked.CompareExchange(ref _refCount, current + 1, current) == current)
                return;
            // CAS failed — another thread modified refCount, retry
        }
    }

    /// <summary>
    /// Decrements the reference count. When it reaches zero, the storage is marked as disposed
    /// and the pooled array (if any) can be reclaimed by TensorAllocator.
    /// </summary>
    /// <returns>True when this call released the last reference.</returns>
    /// <exception cref="InvalidOperationException">Thrown on double-release (refCount already 0).</exception>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal bool Release()
    {
        int newCount = Interlocked.Decrement(ref _refCount);
        if (newCount < 0)
        {
            // Restore and throw — this is a bug in the caller.
            Interlocked.Increment(ref _refCount);
            throw new InvalidOperationException("TensorStorage released more times than it was acquired.");
        }
        if (Volatile.Read(ref _cowSealed) != 0)
        {
            // A dispose must not throw: record what the check finds for CopyOnWriteGuard.VerifyAll.
            try { VerifyCopyOnWriteSeal("when a sharer released it"); }
            catch (InvalidOperationException) { CopyOnWriteGuard.Record("when a sharer released it"); }
            if (newCount == 0) Volatile.Write(ref _cowSealed, 0);
        }
        if (newCount == 0)
        {
            // Last ref out — dispose the streaming-pool mmap owner (if any) so
            // the underlying mapping doesn't outlive its last viewer.
            // Interlocked.Exchange so a concurrent (broken) double-release
            // can't double-dispose.
            var owner = Interlocked.Exchange(ref _mmapOwner, null);
            owner?.Dispose();
            var gpuOwner = Interlocked.Exchange(ref _gpuBufferOwner, null);
            gpuOwner?.Dispose();
            Interlocked.Decrement(ref _data.LiveStorages);
            return true;
        }
        return false;
    }

    /// <summary>
    /// Atomically claims sole ownership of this storage. Returns <c>true</c>
    /// when the caller was the only ref-holder at the moment of the claim
    /// (refcount was exactly 1, now 0); <c>false</c> when one or more
    /// additional refs exist (refcount &gt; 1 stays unchanged).
    ///
    /// <para>After a successful claim the storage's refcount is 0 and any
    /// concurrent <see cref="AddRef"/> will throw <see cref="ObjectDisposedException"/>;
    /// the caller must NOT call <see cref="Release"/> on this storage
    /// (that would underflow). The expected pattern is
    /// <c>DropStorageForStreaming</c>: caller swaps in fresh storage and
    /// abandons this one for GC.</para>
    ///
    /// <para>This is the atomic version of "check refcount == 1 then
    /// swap". A naive read-then-swap is racy with <see cref="AddRef"/>
    /// from a sibling <c>RebindStorageFrom</c>: between the read and the
    /// swap, another thread could AddRef this storage, leaving the
    /// caller swapping out shared bytes — its rebound peer would observe
    /// the original storage and the two views would diverge. CAS-based
    /// claim closes that window.</para>
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal bool TryClaimExclusive()
    {
        // CAS 1 → 0. Succeeds only when no other ref exists.
        return Interlocked.CompareExchange(ref _refCount, 0, 1) == 1;
    }

    /// <summary>
    /// Frees the attached GPU buffer owner now, ahead of the last reference (a TensorScope ending). Later releases find
    /// no owner and free nothing twice.
    /// </summary>
    internal void DisposeGpuBufferOwner() => DisposeGpuBufferOwner(null);

    /// <summary>
    /// Detaches the owned GPU buffer and frees it through <paramref name="release"/> when given (a backend's release after
    /// its queued work), else disposes it.
    /// </summary>
    internal void DisposeGpuBufferOwner(Action<IDisposable>? release)
    {
        var owner = Interlocked.Exchange(ref _gpuBufferOwner, null);
        if (owner is null) return;
        if (release is null) owner.Dispose();
        else release(owner);
    }

    /// <summary>Releases resources only after the caller has installed replacement storage.</summary>
    internal void DisposeClaimedOwners()
    {
        var owner = Interlocked.Exchange(ref _mmapOwner, null);
        var gpuOwner = Interlocked.Exchange(ref _gpuBufferOwner, null);
        try { owner?.Dispose(); }
        finally { gpuOwner?.Dispose(); }
    }

    /// <summary>
    /// Gets the underlying data as a read-only span.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal ReadOnlySpan<T> AsSpan() => _data.AsSpan();

    /// <summary>
    /// Gets the underlying data as read-only memory without requesting a writable
    /// vector escape. This must remain separate from <see cref="AsMemory"/> so pure
    /// engine input reads do not trigger a copy-on-write detach.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal ReadOnlyMemory<T> AsReadOnlyMemory() => _data.AsMemory();

    /// <summary><see cref="AsReadOnlyMemory"/> without the escape mark; see <see cref="VectorBase{T}.AsWritableMemoryUnmarked"/>.</summary>
    internal ReadOnlyMemory<T> AsReadOnlyMemoryUnmarked() => _data.AsMemoryUnmarked();

    /// <summary>
    /// Gets the underlying data as a writable span.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal Span<T> AsWritableSpan()
    {
        ThrowIfReadOnlyMapped();
        return _data.AsWritableSpan();
    }

    /// <summary>Writes one element; the caller reports the write (see <see cref="VectorBase{T}.WriteElementUnreported"/>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal void WriteElementUnreported(int index, T value)
    {
        ThrowIfReadOnlyMapped();
        _data.WriteElementUnreported(index, value);
    }

    /// <summary><see cref="AsWritableSpan"/> without the escape mark, for leases (which keep the owner alive).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal Span<T> AsWritableSpanUnmarked()
    {
        ThrowIfReadOnlyMapped();
        return _data.AsWritableSpanUnmarked();
    }

    /// <summary>
    /// Gets the underlying data as Memory&lt;T&gt; for pinning/GPU transfer.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal Memory<T> AsMemory()
    {
        ThrowIfReadOnlyMapped();
        return _data.AsWritableMemory();
    }

    /// <summary><see cref="AsMemory"/> without the escape mark; see <see cref="VectorBase{T}.AsWritableMemoryUnmarked"/>.</summary>
    internal Memory<T> AsMemoryUnmarked()
    {
        ThrowIfReadOnlyMapped();
        return _data.AsWritableMemoryUnmarked();
    }

    /// <summary>Records the elements' hash when this storage becomes copy-on-write shared; see <see cref="CopyOnWriteGuard"/>.</summary>
    internal void SealForCopyOnWrite()
    {
        if (Interlocked.CompareExchange(ref _cowSealed, 1, 0) != 0) return;
        _cowSealHash = CopyOnWriteGuard.Hash(_data.ReadMemoryUnmarked().Span);
        CopyOnWriteGuard.Track(this);
    }

    /// <summary>Verifies the seal, then ends it: the storage is no longer shared.</summary>
    internal void UnsealForCopyOnWrite(string when)
    {
        VerifyCopyOnWriteSeal(when);
        Volatile.Write(ref _cowSealed, 0);
    }

    /// <inheritdoc/>
    public void VerifyCopyOnWriteSeal(string when)
    {
        if (Volatile.Read(ref _cowSealed) == 0) return;
        if (CopyOnWriteGuard.Hash(_data.ReadMemoryUnmarked().Span) != _cowSealHash)
        {
            Volatile.Write(ref _cowSealed, 0);   // report one corruption once
            throw new InvalidOperationException(CopyOnWriteGuard.Describe(when));
        }
    }

    /// <summary>
    /// The whole storage for reading, current on the host, without the copy-on-write write guard: the read side of
    /// <see cref="GetDataArray"/>. Index it with the owning tensor's storage offset.
    /// </summary>
    internal ReadOnlyMemory<T> ReadMemory() => _data.ReadMemory();

    /// <summary><see cref="ReadMemory"/> without the escape mark, for a caller holding the owner with a <see cref="KeepAliveScope"/>.</summary>
    internal ReadOnlyMemory<T> ReadMemoryUnmarked() => _data.ReadMemoryUnmarked();

    /// <summary>
    /// Gets the raw backing array. Use with care — bypasses safety checks.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal T[] GetDataArray()
    {
        ThrowIfReadOnlyMapped();
        return _data.GetDataArray();
    }

    /// <summary>
    /// The backing array for an operand the caller only READS (see <see cref="VectorBase{T}.GetReadOnlyDataArray"/>):
    /// a copy-on-write peer or a read-only mapped weight may be read without detaching or throwing. Never write through it.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal T[] GetReadOnlyDataArray() => _data.GetReadOnlyDataArray();

    /// <summary><see cref="GetReadOnlyDataArray"/> without the escape mark; see <see cref="VectorBase{T}.GetReadOnlyDataArrayUnmarked"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal T[] GetReadOnlyDataArrayUnmarked() => _data.GetReadOnlyDataArrayUnmarked();

    /// <summary><see cref="GetDataArray"/> without the escape mark; see <see cref="VectorBase{T}.GetDataArrayUnmarked"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal T[] GetDataArrayUnmarked()
    {
        ThrowIfReadOnlyMapped();
        return _data.GetDataArrayUnmarked();
    }

    /// <summary>
    /// Gets the actual managed backing array and the base offset of this
    /// storage without materializing a copy.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal bool TryGetBackingArraySegment(out T[]? array, out int offset)
        => _data.TryGetBackingArraySegment(out array, out offset);

    /// <summary>Read-only backing lookup that does not request a mutable vector escape.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal bool TryGetBackingArraySegmentForReadOnlyAccess(out T[]? array, out int offset)
        => _data.TryGetBackingArraySegmentForReadOnlyAccess(out array, out offset);

    /// <summary>Backing lookup as an IDENTITY only: does not mark the array escaped (see VectorBase.GetBackingArrayIdentity).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal bool TryGetBackingArrayIdentity(out T[]? array, out int offset)
        => _data.TryGetBackingArrayIdentity(out array, out offset);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ThrowIfReadOnlyMapped()
    {
        if (IsReadOnlyMapped)
            throw new InvalidOperationException(
                "Cannot obtain a writable view of TensorStorage: this storage aliases a read-only " +
                "memory-mapped weight (streaming-pool zero-copy materialization). Writing into the " +
                "mapped pages would fault. Call DropStorageForStreaming / Rebind into fresh storage " +
                "before mutating, or stage the write in a separate tensor.");
    }

    /// <summary>
    /// Gets the underlying Vector for compatibility with existing code.
    /// </summary>
    internal Vector<T> GetVector() => _data;
}
