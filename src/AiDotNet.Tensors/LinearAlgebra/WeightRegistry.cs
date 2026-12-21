// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Process-wide registry that ties <see cref="WeightLifetime"/> hints to
/// the matching backing infrastructure: streaming pool for
/// <see cref="WeightLifetime.Streaming"/>, GPU offload allocator for
/// <see cref="WeightLifetime.GpuOffload"/> / <see cref="WeightLifetime.GpuManaged"/>.
///
/// <para>Model authors call <see cref="RegisterWeight{T}"/> with their
/// chosen lifetime; the registry routes to the right backend without
/// the model code knowing which GPU runtime is loaded. Frameworks (DDP,
/// FSDP, the engine dispatcher) read <see cref="Tensor{T}.Lifetime"/>
/// to pick fast paths in their kernel hot path.</para>
/// </summary>
public static partial class WeightRegistry
{
    private static readonly object _lock = new();
    private static StreamingTensorPool? _streamingPool;
    private static IGpuOffloadAllocator? _offloadAllocator;
    private static GpuOffloadOptions _options = new();

    // Transparent-streaming owner map: streaming-pool handle → weak reference
    // to the owning tensor (typed as the non-generic IStreamingDroppable so
    // the registry stays element-type-agnostic, mirroring the pool). When the
    // pool pages a handle's bytes out, DrainOwnerDropsAfterEviction looks the
    // owner up here and drops its resident GC-heap _data — the symmetric half
    // of transparent auto-rehydrate (TensorBase.EnsureMaterialized) that keeps
    // the resident set bounded. WeakReference so a tensor GC'd without
    // UnregisterWeight doesn't leak the entry; dead targets are pruned on
    // drain. Written/read under _lock.
    private static readonly Dictionary<long, WeakReference<IStreamingDroppable>> _ownerByHandle = new();

    private sealed class OffloadRegistration
    {
        internal OffloadRegistration(
            IStreamingDroppable owner,
            IGpuOffloadAllocator allocator,
            GpuOffloadHandle handle)
        {
            Owner = new WeakReference<IStreamingDroppable>(owner);
            Allocator = allocator;
            Handle = handle;
        }

        internal WeakReference<IStreamingDroppable> Owner { get; }
        internal IGpuOffloadAllocator Allocator { get; }
        internal GpuOffloadHandle Handle { get; }
    }

    // Offload allocations must be freed through the allocator instance that created them. Keeping
    // that typed ownership in the registry also lets Configure reject an allocator swap while live
    // native handles exist. Weak owners are reclaimed opportunistically, like streaming handles.
    private static readonly Dictionary<long, OffloadRegistration> _offloadRegistrations = new();
    private static long _nextOffloadRegistrationHandle;

    // #1715: bound the set of streaming weights whose OWNER tensors hold resident _data at once.
    // Materialize hands each weight a private resident copy; the pool only accounts ITS OWN byte[]
    // snapshots, so without this a caller that materializes many weights and holds them (a
    // GetParameters round-trip / Clone over a foundation-scale model) accumulates unbounded owner
    // copies → OOM before the pool's snapshot-budget eviction ever fires. We track materialized
    // owners in an LRU and, once their bytes exceed the budget, shed the coldest: write its current
    // (possibly mutated) data back to the pool, then drop its resident copy. All under _lock.
    private static readonly LinkedList<long> _materializedLru = new();           // MRU at front
    private static readonly Dictionary<long, LinkedListNode<long>> _materializedNode = new();
    private static readonly Dictionary<long, long> _materializedBytes = new();   // handle → owner-resident bytes
    private static readonly Dictionary<long, int> _materializedActiveUses = new(); // handle → active MaterializeMany scopes
    private static long _materializedResidentBytes;

    /// <summary>Replaces the active options; must be called before any
    /// <see cref="WeightLifetime.Streaming"/> / GpuOffload registration.
    /// Throws <see cref="InvalidOperationException"/> when the existing pool
    /// has live registered handles — disposing it would orphan those
    /// handles and any subsequent Materialize would throw "handle unknown".
    /// Call <see cref="UnregisterWeight{T}"/> on all live tensors first,
    /// or <see cref="Reset"/> to forcibly drop them (test path).
    /// Throws <see cref="PlatformNotSupportedException"/> on big-endian
    /// hosts — the streaming pool's serialization mixes Buffer.BlockCopy
    /// (native endian) with hand-LE Half/BFloat16 codecs and is only
    /// well-defined on little-endian platforms (x86/x64/ARM-LE).</summary>
    public static void Configure(GpuOffloadOptions options, IGpuOffloadAllocator? offloadAllocator = null)
    {
        ConfigureAndRegisterBatch(options, Array.Empty<Tensor<float>>(), offloadAllocator);
    }

    /// <summary>The active streaming pool, lazily constructed.</summary>
    public static StreamingTensorPool StreamingPool
    {
        get
        {
            lock (_lock)
            {
                _streamingPool ??= new StreamingTensorPool(_options);
                return _streamingPool;
            }
        }
    }

    /// <summary>The active offload allocator, or null if not configured.
    /// The model dispatcher reads this and falls back to default allocation
    /// when null + a tensor's Lifetime is GpuOffload / GpuManaged.</summary>
    public static IGpuOffloadAllocator? OffloadAllocator
    {
        get { lock (_lock) return _offloadAllocator; }
    }

    /// <summary>The currently-active offload options. Lets a caller that wants
    /// to attach an offload allocator (e.g. GPU adoption auto-registering the
    /// CUDA allocator) re-Configure without clobbering options another caller
    /// already set.</summary>
    public static GpuOffloadOptions CurrentOptions
    {
        get { lock (_lock) return _options; }
    }

    /// <summary>The configured streaming pool, or <c>null</c> before first use; for diagnostics and tests.</summary>
    internal static StreamingTensorPool? CurrentStreamingPool => System.Threading.Volatile.Read(ref _streamingPool);

    /// <summary>
    /// The byte cap of the restore-array pool (<see cref="GpuOffloadOptions.StreamingRestoreBufferPoolBytes"/>).
    /// Lock-free: a reference read is atomic, and drops call this from inside and outside <c>_lock</c>.
    /// </summary>
    internal static long RestoreBufferPoolCapBytes() => System.Threading.Volatile.Read(ref _options).EffectiveStreamingRestoreBufferPoolBytes();

    /// <summary>Registers a weight tensor with the registry. Routes to
    /// the streaming pool / offload allocator based on the tensor's
    /// <see cref="Tensor{T}.Lifetime"/>.</summary>
    public static void RegisterWeight<T>(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        // Hold _lock across the whole register operation so a concurrent
        // Configure / Reset can't dispose the allocator or pool out from
        // under us mid-allocate. Lock order is always [_lock, then any
        // backend-internal lock] — no inverse pattern exists, so no
        // deadlock. The allocator's Allocate is atomic via its own
        // _lifecycleLock; we hold _lock just to keep the allocator
        // reference and StreamingPool field stable for the duration.
        lock (_lock)
        {
            // #714: amortized dead-owner sweep so a long run (many sequential streaming models)
            // reclaims orphaned entries incrementally as new weights register, instead of letting the
            // pool grow unbounded until an OOM or a later Configure throw. Throttled by
            // DeadOwnerSweepInterval so the O(n) scan is paid at most once per N registrations.
            if (++_registrationsSinceSweep >= DeadOwnerSweepInterval)
            {
                _registrationsSinceSweep = 0;
                PruneDeadOwnersUnlocked();
            }

            switch (weight.Lifetime)
            {
                case WeightLifetime.Default:
                    return;
                case WeightLifetime.Streaming:
                    RegisterBatch(new[] { weight }, WeightLifetime.Streaming);
                    TryFinalizeDeferredDrop(weight);
                    return;
                case WeightLifetime.GpuOffload:
                case WeightLifetime.GpuManaged:
                case WeightLifetime.GpuPinned:
                    {
                        var alloc = _offloadAllocator;
                        if (alloc is null || !alloc.IsAvailable)
                        {
                            // Backend not loadable on this host — fall through to default.
                            weight.Lifetime = WeightLifetime.Default;
                            return;
                        }
                        long offloadByteCountLong = (long)weight.Length * ElementSize<T>();
                        if (offloadByteCountLong > int.MaxValue)
                            throw new NotSupportedException(
                                $"GpuOffload registration requires per-tensor size <= {int.MaxValue} bytes " +
                                $"(stage byte[] limit). Tensor has {weight.Length} elements × {ElementSize<T>()} bytes = " +
                                $"{offloadByteCountLong} bytes. Chunk the tensor on the consumer side.");
                        int byteCount = (int)offloadByteCountLong;
                        // GpuPinned shares the pinned-host + DMA scheme with
                        // GpuOffload; GpuManaged uses unified/managed memory.
                        // The semantic difference (GpuPinned ⇒ "this lives on
                        // the GPU side of the train loop", GpuOffload ⇒ "may
                        // live on host for memory-constrained models") is
                        // visible to consumer code via the Lifetime tag but
                        // doesn't change the allocator path.
                        var scheme = weight.Lifetime == WeightLifetime.GpuManaged
                            ? OffloadScheme.Managed : OffloadScheme.Pinned;
                        // Serialize FIRST so a SerializeToBytes failure (e.g.,
                        // unsupported element type) doesn't leak a native
                        // allocation. Then allocate, copy, and only on success
                        // commit the metadata onto the tensor — wrap copy in
                        // try/catch to free the handle if Marshal.Copy throws.
                        var stageBytes = new byte[byteCount];
                        SerializeToBytes(weight, stageBytes);
                        var h = alloc.Allocate(byteCount, scheme);
                        try
                        {
                            System.Runtime.InteropServices.Marshal.Copy(stageBytes, 0, h.HostPointer, byteCount);
                            // Persist the full handle so UnregisterWeight can
                            // recreate it correctly. We track HostPointer
                            // separately because the allocator's _live dict
                            // keys by HostPointer; for Vulkan / OpenCL
                            // pinned, host != device, and reconstructing
                            // with device-as-host would silently leak.
                            weight.OffloadHostPointer = h.HostPointer;
                            weight.OffloadDevicePointer = h.DevicePointer;
                            weight.OffloadOpaqueHandle = h.BackendOpaque;
                            weight.OffloadByteCount = byteCount;
                            long registryHandle = _nextOffloadRegistrationHandle++;
                            _offloadRegistrations.Add(
                                registryHandle,
                                new OffloadRegistration(weight, alloc, h));
                            weight.OffloadRegistryHandle = registryHandle;
                        }
                        catch
                        {
                            alloc.Free(h);
                            throw;
                        }
                        return;
                    }
                default:
                    throw new ArgumentOutOfRangeException(nameof(weight.Lifetime));
            }
        }
    }

    /// <summary>
    /// Issue #430: retries the storage drop for a streaming weight whose
    /// registration was deferred because the storage refcount was &gt; 1 at
    /// <see cref="RegisterWeight{T}"/> time (typically the autodiff tape's
    /// input capture holding the second ref). Call this after the peer
    /// reference has released — for training loops, the natural call site
    /// is the end of each step's backward pass when the tape disposes its
    /// captures.
    /// <para>
    /// Idempotent and concurrent-safe: if <see cref="Tensor{T}.StreamingDropDeferred"/>
    /// is already <c>false</c> (already dropped, or never deferred) this
    /// returns <c>true</c> without touching the storage. When the refcount
    /// is still &gt; 1 it returns <c>false</c> and leaves the deferred flag
    /// set so callers can retry on the next opportunity.
    /// </para>
    /// </summary>
    /// <returns><c>true</c> if the drop succeeded (or was already done);
    /// <c>false</c> if peer refs still hold the storage.</returns>
    public static bool TryFinalizeDeferredDrop<T>(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        // Already finalised — either the original RegisterWeight succeeded
        // inline or a prior TryFinalizeDeferredDrop call cleared the flag.
        if (!weight.StreamingDropDeferred) return true;
        // No registry lock held: TryDropStorageForStreaming is internally
        // atomic via TryClaimExclusive's CAS. Pool bookkeeping was already
        // recorded by the deferring RegisterWeight call; the only state
        // mutated here is on the tensor itself.
        bool dropped = weight.TryDropStorageForStreaming(throwOnSharedRefcount: false);
        if (dropped)
        {
            weight.StreamingDropDeferred = false;
        }
        return dropped;
    }

    /// <summary>
    /// Allocates a tensor whose storage will be paged through the
    /// streaming pool, reserving budget headroom for it in advance.
    /// "Streaming" not "Registered" — the returned tensor is
    /// pre-reserved against the pool budget but NOT yet registered;
    /// callers must still invoke <see cref="RegisterWeight{T}"/> to
    /// commit it to the pool.
    ///
    /// <para>The pool evicts LRU resident entries to disk BEFORE this
    /// method allocates AND records a reservation so a concurrent
    /// allocator can't pass the same eviction gate. For a long sequence
    /// of large allocations the pool budget therefore bounds peak
    /// GC-heap occupancy. Without this, allocating 64 MHA layers' worth
    /// of weights at 2.1 GB each on the lazy materialization path peaks
    /// at 134 GB resident before any register runs — exactly the OOM
    /// mode #1222 / PaLM-E 562B exhibits.</para>
    /// </summary>
    /// <typeparam name="T">Numeric element type. Must be one of the
    /// streamable types (float, double, int, long, Half, BFloat16);
    /// other types throw <see cref="NotSupportedException"/> upfront so
    /// the pool's eviction loop doesn't churn the LRU on behalf of a
    /// tensor that <see cref="RegisterWeight{T}"/> would later refuse
    /// to serialize anyway.</typeparam>
    /// <param name="shape">Per-axis dimensions for the new tensor. Same
    /// contract as <see cref="Tensor{T}(int[])"/>.</param>
    /// <returns>A materialized tensor with zero-initialized storage and
    /// <see cref="WeightLifetime.Streaming"/> already set on the
    /// instance. Caller is expected to:
    ///   1. Initialize weights (Xavier / He / etc.).
    ///   2. Call <see cref="RegisterWeight{T}"/> to commit it to the
    ///      pool — that's when the reservation transitions to
    ///      resident bytes and
    ///      <see cref="Tensor{T}.StreamingPoolHandle"/> is assigned.
    /// If the caller bails between Allocate and Register (e.g. an
    /// exception during weight initialization, or the layer is torn
    /// down before its first forward), call
    /// <see cref="UnregisterWeight{T}"/> with the allocated tensor to
    /// release its reservation and return the headroom to the pool
    /// budget. <see cref="Tensor{T}.StreamingReservedBytes"/> is
    /// internal and not directly callable from external code —
    /// <see cref="UnregisterWeight{T}"/> is the public cancellation
    /// path.
    /// </returns>
    /// <remarks>
    /// <para>The eviction step is best-effort: the pool's reservation
    /// helper walks the LRU until either the requested headroom is
    /// available OR the LRU is empty (or the request exceeds the
    /// entire budget — short-circuit). In any of those cases the
    /// allocation still proceeds — the goal is to reduce the peak,
    /// not eliminate the possibility of OOM. Pool-budget tuning is
    /// the caller's responsibility.</para>
    /// <para>Locking: the registry-wide <c>_lock</c> is held only long
    /// enough to take a stable reference to the streaming pool and
    /// reserve budget. The actual <c>new Tensor&lt;T&gt;(shape)</c>
    /// runs OUTSIDE the lock so concurrent <see cref="RegisterWeight{T}"/>
    /// / <see cref="UnregisterWeight{T}"/> calls aren't blocked for the
    /// (potentially multi-hundred-MB) GC heap allocation. The pool's
    /// own lock guarantees the reservation is atomic; releasing it on
    /// allocation failure also goes through the pool's lock, not the
    /// registry's.</para>
    /// </remarks>
    public static Tensor<T> AllocateStreaming<T>(int[] shape)
    {
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        // Reject unsupported element types BEFORE we touch the pool.
        // Without this gate, AllocateStreaming<decimal>(...) would
        // happily evict resident weights to make room for a tensor
        // that RegisterWeight would later refuse with
        // NotSupportedException — turning the user's type mistake into
        // a pool-churn DoS that pages out warm weights for no reason.
        if (!IsStreamableType<T>())
            throw new NotSupportedException(
                $"WeightRegistry.AllocateStreaming: element type {typeof(T).Name} is not " +
                "supported by the streaming pool. Supported types: float, double, int, long, " +
                "Half, BFloat16. Use plain `new Tensor<T>(shape)` for non-streamable types.");
        // Compute byte count up-front so we can reserve the right amount
        // BEFORE the GC heap takes the hit. Check the int.MaxValue bound
        // INSIDE the loop instead of relying on `checked` overflow at
        // the end — `checked(int.MaxValue * int.MaxValue * 3)` would
        // throw OverflowException, masking the cleaner chunking-hint
        // error this method's contract promises. By short-circuiting on
        // each dim multiply we surface the oversize case as
        // NotSupportedException with the documented message regardless
        // of how pathologically large the shape is.
        long elements = 1L;
        for (int i = 0; i < shape.Length; i++)
        {
            int dim = shape[i];
            if (dim < 0)
                throw new ArgumentException($"shape[{i}] must be non-negative; got {dim}", nameof(shape));
            // Guard against int.MaxValue bound BEFORE the multiply so
            // `checked` doesn't fire first. elements * dim could exceed
            // int.MaxValue even when elements <= int.MaxValue (e.g.
            // elements=int.MaxValue, dim=2). Compare in long arithmetic.
            if (dim > 0 && elements > int.MaxValue / dim)
            {
                throw new NotSupportedException(
                    $"AllocateStreaming: per-tensor element count exceeds the " +
                    $"int.MaxValue ({int.MaxValue}) bound that the streaming pool's byte[] " +
                    "buffer can represent (overflow at shape[" + i + "]). Chunk the tensor " +
                    "into smaller pool entries on the consumer side.");
            }
            elements *= dim;
        }

        int byteCount = elements > 0 ? CheckedStreamingByteCount<T>((int)elements) : 0;

        // Phase 1: under registry lock, take a stable reference to the
        // streaming pool. The pool's own lock will then guard the
        // reservation atomically. We MUST NOT hold the registry lock
        // across the GC heap allocation below — for the multi-hundred-MB
        // tensors this API targets, that would block all unrelated
        // RegisterWeight / UnregisterWeight calls for the full
        // allocation duration (or the duration of an OOM throw).
        StreamingTensorPool? pool;
        lock (_lock)
        {
            // _options is field-initialized to `new GpuOffloadOptions()`
            // and never set to null (Configure rejects null; Reset
            // assigns a fresh default), so there is no "streaming not
            // configured" state to fall back from. Always-on contract.
            pool = byteCount > 0 ? StreamingPoolUnlocked() : null;
        }

        // Phase 2: reservation — atomic via the pool's own lock.
        // Concurrent AllocateStreaming calls each see each other's
        // reservation in EvictUntilFreeBytesUnlocked's free-bytes
        // calculation, so neither overshoots budget.
        pool?.ReserveBytes(byteCount);

        // ReserveBytes may have paged cold weights out under
        // TransparentAutoEviction to make room. Those evictions only freed the
        // POOL's byte[] snapshot; the OWNING tensors still hold their GC-heap
        // _data until DrainOwnerDropsAfterEviction drops it. On the
        // Materialize page-in path that drain runs automatically, but a fresh
        // first forward allocates each lazy weight straight through this method
        // and uses it in place — Materialize is never called, so without an
        // explicit drain here the owners' resident _data accumulates weight by
        // weight and a foundation-scale model OOMs mid-forward even though the
        // pool reported itself under budget. Draining now (before the new GC
        // allocation below) keeps the transparent-streaming resident set
        // bounded across a single lazy forward. No-op when nothing was evicted
        // or when transparent eviction is off (_pendingOwnerDrops stays empty).
        if (pool is not null) DrainOwnerDropsAfterEviction();

        // Phase 3: allocate OUTSIDE both locks. The tensor's storage
        // hits the GC heap here — there's no way to skip that without
        // a full storage-from-pool refactor — but the registry lock
        // is now free for unrelated registry traffic, and the pool's
        // budget invariant is enforced by the reservation we already
        // recorded.
        //
        // Roll back the reservation if the constructor or property
        // initializer throws (e.g. OOM on the GC byte[] allocation,
        // or a future ctor-arg validation rejecting the shape):
        // without this catch, the reserved headroom would leak and
        // the pool's _reservedBytes would drift up by byteCount on
        // every failed AllocateStreaming, eventually starving the
        // budget for legitimate allocators.
        try
        {
            return new Tensor<T>(shape)
            {
                Lifetime = WeightLifetime.Streaming,
                StreamingReservedBytes = byteCount,
            };
        }
        catch
        {
            pool?.ReleaseReservation(byteCount);
            throw;
        }
    }

    /// <summary>
    /// Unregisters and frees backing storage. Also serves as the public
    /// cancellation path for tensors that were produced by
    /// <see cref="AllocateStreaming{T}"/> but never went on to
    /// <see cref="RegisterWeight{T}"/>: callers in that "allocated but
    /// abandoned" state pass the tensor to UnregisterWeight to give the
    /// pool's reserved headroom back to the budget. Without this path,
    /// <see cref="Tensor{T}.StreamingReservedBytes"/> would be inaccessible
    /// to external callers (it is internal so external code can't
    /// desync the pool's bookkeeping by mutating it directly), so the
    /// reservation would stay stranded for the rest of the process's
    /// lifetime.
    /// </summary>
    public static void UnregisterWeight<T>(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        // Hold _lock for the same reason RegisterWeight does — Configure /
        // Reset must not dispose the allocator/pool while we're freeing
        // outstanding allocations.
        lock (_lock)
        {
            // Allocated-but-never-registered tensors carry a non-zero
            // StreamingReservedBytes and a -1 StreamingPoolHandle. Give
            // the reservation back to the pool. Tensors that DID go
            // through RegisterWeight already had their reservation
            // released there (and StreamingReservedBytes cleared to 0),
            // so this is a no-op for the normal path.
            long reserved = weight.StreamingReservedBytes;
            if (reserved > 0 && weight.StreamingPoolHandle < 0)
            {
                _streamingPool?.ReleaseReservation(reserved);
                weight.StreamingReservedBytes = 0;
            }
            if (weight.StreamingPoolHandle >= 0)
            {
                _streamingPool?.Unregister(weight.StreamingPoolHandle);
                _ownerByHandle.Remove(weight.StreamingPoolHandle);
                UntrackMaterializedOwner(weight.StreamingPoolHandle); // #1715
                weight.StreamingPoolHandle = -1;
            }
            if (weight.OffloadRegistryHandle >= 0
                && _offloadRegistrations.TryGetValue(
                    weight.OffloadRegistryHandle,
                    out OffloadRegistration? registration))
            {
                // Device results not yet read back live only in the pinned buffer about to be freed.
                ((IStreamingDroppable)weight).PreserveOffloadedResults();
                registration.Allocator.Free(registration.Handle);
                _offloadRegistrations.Remove(weight.OffloadRegistryHandle);
                weight.OffloadRegistryHandle = -1;
                ClearOffloadMetadata(weight);
            }
            else if (weight.OffloadDevicePointer != IntPtr.Zero || weight.OffloadHostPointer != IntPtr.Zero)
            {
                // Compatibility for tensors registered by an older assembly before allocator
                // ownership records existed. New registrations always take the branch above.
                IGpuOffloadAllocator? allocator = _offloadAllocator;
                ((IStreamingDroppable)weight).PreserveOffloadedResults();
                if (allocator is not null)
                    allocator.Free(CreateOffloadHandle(weight));
                weight.OffloadRegistryHandle = -1;
                ClearOffloadMetadata(weight);
            }
        }
    }

    private static GpuOffloadHandle CreateOffloadHandle<T>(Tensor<T> weight)
    {
        OffloadScheme scheme = weight.Lifetime == WeightLifetime.GpuManaged
            ? OffloadScheme.Managed
            : OffloadScheme.Pinned;
        IntPtr host = weight.OffloadHostPointer != IntPtr.Zero
            ? weight.OffloadHostPointer
            : weight.OffloadDevicePointer;
        return new GpuOffloadHandle(
            host,
            weight.OffloadDevicePointer,
            weight.OffloadByteCount,
            scheme,
            weight.OffloadOpaqueHandle);
    }

    private static void ClearOffloadMetadata<T>(Tensor<T> weight)
    {
                weight.OffloadHostPointer = IntPtr.Zero;
                weight.OffloadDevicePointer = IntPtr.Zero;
                weight.OffloadOpaqueHandle = null;
                weight.OffloadByteCount = 0;
    }

    private static void PruneDeadOffloadOwnersUnlocked()
    {
        if (_offloadRegistrations.Count == 0) return;

        var deadHandles = new List<long>();
        foreach (KeyValuePair<long, OffloadRegistration> pair in _offloadRegistrations)
        {
            if (pair.Value.Owner.TryGetTarget(out _)) continue;
            deadHandles.Add(pair.Key);
            try { pair.Value.Allocator.Free(pair.Value.Handle); }
            catch (Exception error)
            {
                TraceOffloadCleanupFailure(error);
            }
        }
        for (int i = 0; i < deadHandles.Count; i++)
            _offloadRegistrations.Remove(deadHandles[i]);
    }

    /// <summary>Caller must hold <see cref="_lock"/> — returns the lazy
    /// streaming pool without retaking the lock so RegisterWeight can hold
    /// it across the whole register operation.</summary>
    private static StreamingTensorPool StreamingPoolUnlocked()
    {
        _streamingPool ??= new StreamingTensorPool(_options);
        return _streamingPool;
    }

    /// <summary>
    /// Computes the byte count for a streaming-registered tensor of
    /// <paramref name="length"/> elements, throwing
    /// <see cref="NotSupportedException"/> with a chunking hint when
    /// the result would exceed <see cref="int.MaxValue"/> (the byte[]
    /// limit). Extracted as an internal helper so the overflow guard
    /// can be unit-tested directly against synthetic Length values
    /// without allocating a 2GB+ tensor in a test process.
    /// </summary>
    // Execution-mode hint for StreamingStoreDtype.Auto. The model's training-mode
    // toggle sets this so Auto stores bf16 in inference (read-only weights → a safe
    // one-time quantization) and full precision in training (preserve fp32/fp64
    // masters — small updates would be lost to bf16). null = unknown → safe (full).
    private static bool? _streamingTrainingMode;

    /// <summary>
    /// The hint last set by <see cref="SetStreamingExecutionTraining"/>: <c>true</c> training, <c>false</c> inference,
    /// <c>null</c> unknown (also after <see cref="Reset"/>). A caller that changes the hint for a scoped operation (a
    /// model load that may fail partway) reads it first so it can put it back.
    /// </summary>
    public static bool? StreamingExecutionTraining
    {
        get { lock (_lock) return _streamingTrainingMode; }
    }

    /// <summary>
    /// Hints whether streaming weights are currently used in TRAINING (<c>true</c>)
    /// or INFERENCE (<c>false</c>) so <see cref="StreamingStoreDtype.Auto"/> picks
    /// bf16 only where it's safe. <c>null</c> = unknown (treated as training → full
    /// precision). The model's <c>SetTrainingMode</c> forwards here.
    /// </summary>
    public static void SetStreamingExecutionTraining(bool? isTraining)
    {
        List<IStreamingDroppable>? ownersToPromote = null;
        lock (_lock)
        {
            _streamingTrainingMode = isTraining;
            if (isTraining == true && _ownerByHandle.Count > 0)
            {
                ownersToPromote = new List<IStreamingDroppable>(_ownerByHandle.Count);
                foreach (var weak in _ownerByHandle.Values)
                {
                    if (weak.TryGetTarget(out var owner) && owner.StreamingStoreIsReadOnly)
                        ownersToPromote.Add(owner);
                }
            }
        }

        // Do not hold the registry lock while decoding or replacing pool entries. Materialize
        // takes the pool lock and may drain owner state back through the registry; keeping the
        // outer lock here would invert that ordering. Promote one owner at a time so switching a
        // foundation model from Predict to Train never materializes the full parameter set.
        if (ownersToPromote is not null)
        {
            foreach (var owner in ownersToPromote)
                owner.PromoteStreamingStoreForTraining();
            DrainOwnerDropsAfterEviction();
        }
    }

    // Set on this thread while PromoteToWritableStore decodes one weight, so Materialize decodes it into a writable
    // floating-point owner whatever the process-wide training/inference hint says (another thread may be serving
    // inference with the no-upcast int8/int4 forms, so the global hint is not changed).
    [ThreadStatic]
    private static bool t_forceWritableDecode;

    /// <summary>
    /// Moves one registered weight out of a read-only reduced-precision inference encoding (bf16, int8 or int4) into
    /// the exact, writable lossless store, under the same pool handle and within the pool's resident budget.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The weight is decoded, re-encoded losslessly in place of its pool entry, and released back to the pool, so a
    /// caller that promotes a model's weights one at a time holds at most one decoded weight beyond the pool's budget:
    /// the full model never has to be resident. Later writes to the weight are accepted and survive eviction, and its
    /// values read back exactly as the reduced-precision encoding decoded them.
    /// </para>
    /// <para>
    /// A weight that is not streaming, not registered, or already stored natively or losslessly is left as it is.
    /// The process-wide <see cref="SetStreamingExecutionTraining"/> hint is not changed, and other weights are not
    /// touched.
    /// </para>
    /// </remarks>
    /// <param name="weight">The registered streaming weight to make writable.</param>
    /// <exception cref="ArgumentNullException"><paramref name="weight"/> is null.</exception>
    public static void PromoteToWritableStore<T>(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (weight.Lifetime != WeightLifetime.Streaming || weight.StreamingPoolHandle < 0) return;
        if (weight.StreamingStoreEncoding == StreamingEncoding.Native
            || weight.StreamingStoreEncoding == StreamingEncoding.Lossless) return;

        bool previous = t_forceWritableDecode;
        t_forceWritableDecode = true;
        try
        {
            PromoteStoreForTraining(weight);
        }
        finally
        {
            t_forceWritableDecode = previous;
        }

        DrainOwnerDropsAfterEviction();
    }

    /// <summary>
    /// Converts one already-registered quantized inference weight to the exact lossless training
    /// store under the same handle. The current execution mode must already be training so
    /// <see cref="Materialize{T}"/> decodes int8/int4 into a writable floating-point owner rather
    /// than attaching the no-upcast inference form.
    /// </summary>
    internal static void PromoteStoreForTraining<T>(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (weight.Lifetime != WeightLifetime.Streaming || weight.StreamingPoolHandle < 0) return;
        if (weight.StreamingStoreEncoding == StreamingEncoding.Native
            || weight.StreamingStoreEncoding == StreamingEncoding.Lossless) return;

        Materialize(weight);
        byte[] bytes = SerializeLossless(weight);
        StreamingTensorPool pool;
        lock (_lock) { pool = StreamingPoolUnlocked(); }
        // The encoding is published together with the bytes, before the pool pages other entries out to stay in
        // budget: if that paging throws, the entry already holds the lossless bytes and must be read as lossless,
        // or a later release would drop the owner without write-back and decode the lossless bytes as bf16/int8/int4.
        pool.ReplaceEntryData(weight.StreamingPoolHandle, bytes,
            () => weight.StreamingStoreEncoding = StreamingEncoding.Lossless);

        // The pool now owns the exact decoded snapshot. Drop this temporary owner before moving
        // to the next weight; a failed drop merely leaves one writable tensor resident and is
        // retried by the normal deferred-drop lifecycle.
        ReleaseToPool(weight);
    }

    /// <summary>
    /// Attempts to alias <paramref name="weight"/>'s storage onto a read-only memory-mapped
    /// slice of the backing file (zero-copy materialization). Returns false (caller falls
    /// back to the copy path) if the slice doesn't match the tensor's native element layout
    /// or the mapping can't be opened. Only valid for natively-stored, read-only weights —
    /// the caller gates on encoding + inference mode.
    /// </summary>
    private static bool TryAliasZeroCopy<T>(Tensor<T> weight, string path, long fileOffset, int byteLength)
    {
        int elemSize = NativeStreamingElementSize<T>();
        if (elemSize <= 0) return false;
        // The slice must hold exactly Length native elements — no scale prefix, no
        // compression. A mismatch means the entry isn't natively stored; don't alias.
        if ((long)weight.Length * elemSize != byteLength) return false;

        MmapTensorMemoryManager<T>? manager = null;
        try
        {
            manager = new MmapTensorMemoryManager<T>(path, fileOffset, byteLength, weight.Length);
            var aliased = Vector<T>.WrapMemory(manager.Memory);
            weight.AliasStorageFromMmap(aliased, manager); // tensor owns the mapping now
            return true;
        }
        catch
        {
            // Any failure (file locked, OOM mapping address space, etc.) → fall back to
            // the proven copy path. Dispose the half-built mapping so no handle leaks.
            // MemoryManager<T>.Dispose() is an explicit interface impl — cast to reach it.
            ((IDisposable?)manager)?.Dispose();
            return false;
        }
    }

    // #1715 param-IO writable mmap store: one growable memory-mapped file holding the writable slices
    // that training/param-IO weights alias instead of materializing resident copies. Lazily created;
    // disposed (file deleted) on Reset. Process-global like the streaming pool.
    private static MemoryMappedWeightStore? _paramIoStore;

    // Callers hold _lock. The backing file is delete-on-close (a killed process doesn't strand it on
    // Windows); the first creation per process also sweeps files earlier processes stranded (Unix SIGKILL,
    // or builds that predate delete-on-close).
    private static MemoryMappedWeightStore ParamIoStore()
    {
        if (_paramIoStore is not null) return _paramIoStore;
        string dir = System.IO.Path.GetTempPath();
        MemoryMappedWeightStore.ScheduleOrphanSweep(dir);
        // The name is minted here (prefix + Guid + extension), never rooted, so plain concatenation is the path.
        string name = MemoryMappedWeightStore.ParamIoFilePrefix + System.Guid.NewGuid().ToString("N")
            + MemoryMappedWeightStore.ScratchFileExtension;
        char last = dir.Length > 0 ? dir[dir.Length - 1] : System.IO.Path.DirectorySeparatorChar;
        bool separated = last == System.IO.Path.DirectorySeparatorChar || last == System.IO.Path.AltDirectorySeparatorChar;
        return _paramIoStore = new MemoryMappedWeightStore(separated ? dir + name : dir + System.IO.Path.DirectorySeparatorChar + name);
    }

    /// <summary>Test hook: creates the param-IO store if needed and returns its backing-file path.</summary>
    internal static string ParamIoStorePathForTests()
    {
        lock (_lock) return ParamIoStore().Path;
    }

    /// <summary>
    /// #1715 writable zero-copy: copy <paramref name="weight"/>'s current bytes once into the param-IO
    /// mmap store and alias its storage to that writable slice (MAP_SHARED) so mutations persist with no
    /// resident copy and the OS pages the slice. Returns false (caller falls back to the copy path) when
    /// the bytes aren't the tensor's native element layout or the mapping can't be opened. The store slice
    /// becomes the weight's canonical storage — <see cref="Materialize{T}"/> / <see cref="ReleaseToPool{T}"/>
    /// then no-op on it via <c>IsWritableMmapAliased</c>.
    /// </summary>
    private static bool TryAliasZeroCopyWritable<T>(Tensor<T> weight, StreamingTensorPool pool)
    {
        int elemSize = NativeStreamingElementSize<T>();
        if (elemSize <= 0) return false;
        long byteLen = (long)weight.Length * elemSize;
        if (byteLen <= 0 || byteLen > int.MaxValue) return false;

        MmapTensorMemoryManager<T>? manager = null;
        try
        {
            // Current bytes from the pool (native, uncompressed). A scale prefix / compression makes the
            // length mismatch — not aliasable, fall back to the copy path. RehydrateInto takes the pool's
            // own lock; keep it OUTSIDE _lock to preserve the pool-lock-then-registry-lock-free ordering.
            byte[] bytes = pool.RehydrateInto(weight.StreamingPoolHandle);
            if (bytes.Length != (int)byteLen) return false;

            // Create/allocate the param-IO store and install the alias under the registry lock so a
            // concurrent Reset (which disposes _paramIoStore under _lock) can't race store creation or
            // open a writable view of a just-disposed mapping. store.Allocate is itself internally locked.
            lock (_lock)
            {
                var store = ParamIoStore();
                long offset = store.Allocate(bytes);
                manager = new MmapTensorMemoryManager<T>(store.Path, offset, (int)byteLen, weight.Length, writable: true);
                var aliased = Vector<T>.WrapMemory(manager.Memory);
                weight.AliasStorageFromMmap(aliased, manager, writable: true); // tensor's storage owns the mapping
            }
            return true;
        }
        catch
        {
            // Any failure (length mismatch handled above; mapping open / address-space failure here) →
            // dispose the half-built mapping and fall back to the proven copy path.
            ((IDisposable?)manager)?.Dispose();
            return false;
        }
    }

    /// <summary>Byte size of one native element of <typeparamref name="T"/> for the
    /// zero-copy path, or 0 for unsupported types. Matches the native (encoding 0)
    /// branch of <c>SerializeToBytes</c>/<c>RestoreStorageFromBytes</c>.</summary>
    private static int NativeStreamingElementSize<T>()
    {
        if (typeof(T) == typeof(float)) return sizeof(float);
        if (typeof(T) == typeof(double)) return sizeof(double);
        if (typeof(T) == typeof(int)) return sizeof(int);
        if (typeof(T) == typeof(long)) return sizeof(long);
        return 0;
    }

    /// <summary>
    /// The minimum element count for <see cref="StreamingStoreDtype.Auto"/> to step a weight
    /// BELOW bf16 (to int8/int4) in the RAM-aware inference path. Small weights — 1-D biases,
    /// LayerNorm/RMSNorm gains, tiny projections — are both precision-sensitive AND a negligible
    /// share of the footprint, so quantizing them costs accuracy for ~no memory. Mirrors
    /// production weight-only quant (bitsandbytes/AWQ quantize the big Linear/conv weights and
    /// keep norms + biases in higher precision). Weights below this always stay bf16 in inference.
    /// </summary>
    private const int MinAutoQuantElements = 1 << 14; // 16,384 elements (64 KiB fp32)

    /// <summary>
    /// Resolves the streaming-store encoding (see <see cref="StreamingEncoding"/>) and rounding
    /// (stochastic) for <paramref name="weight"/> from <see cref="GpuOffloadOptions.StreamingStoreDtype"/>
    /// and the execution-mode hint. Only float/double can be narrowed; all other types always store
    /// native. Caller holds <see cref="_lock"/>.
    /// </summary>
    private static (byte encoding, bool stochastic) ResolveStoreEncoding<T>(Tensor<T> weight, GpuOffloadOptions? options = null)
    {
        if (typeof(T) != typeof(float) && typeof(T) != typeof(double)) return (StreamingEncoding.Native, false);
        options ??= _options;
        switch (options.StreamingStoreDtype)
        {
            case StreamingStoreDtype.FullPrecision: return (StreamingEncoding.Native, false);
            case StreamingStoreDtype.Bf16: return (StreamingEncoding.Bf16, false);
            case StreamingStoreDtype.Bf16Stochastic: return (StreamingEncoding.Bf16, true);
            case StreamingStoreDtype.Int8: return (StreamingEncoding.Int8, false); // explicit opt-in
            case StreamingStoreDtype.Int4: return (StreamingEncoding.Int4, false); // explicit opt-in
            case StreamingStoreDtype.Lossless: return (StreamingEncoding.Lossless, false); // exact, variable-size; explicit opt-in
            case StreamingStoreDtype.Auto:
            default:
                // Compress by DEFAULT whenever the execution mode is known — every model that
                // goes through SetTrainingMode is:
                //   • training → LOSSLESS (byte-shuffle + Deflate): bit-exact, so the fp32/fp64
                //     masters are preserved EXACTLY (no convergence risk) while still reclaiming
                //     ~1.18x. The quantized tiers are NEVER chosen here: their eviction write-back
                //     is unsupported (TryWriteBackResidentForStreaming), so a mutated quantized
                //     weight would silently lose its update. Inference weights are read-only, so
                //     the quantized tiers below are safe only in that mode.
                //   • inference → RAM-aware (ResolveAutoInferenceEncoding): bf16 by default, but
                //     stepping down to int8/int4 for the large weights when — and only when —
                //     the model's footprint would otherwise exceed the resident cap.
                //   • unknown (no declared mode — raw registry use) → full precision: don't guess.
                return _streamingTrainingMode switch
                {
                    false => (ResolveAutoInferenceEncoding(weight, options), false), // inference → RAM-aware
                    true => (StreamingEncoding.Lossless, false),            // training → lossless
                    _ => (StreamingEncoding.Native, false),                 // unknown → full precision
                };
        }
    }

    /// <summary>
    /// RAM-aware <see cref="StreamingStoreDtype.Auto"/> encoding for a read-only inference weight:
    /// the HIGHEST-fidelity store precision whose whole-model resident footprint still fits the
    /// pool's resident cap. bf16 (÷2) unless the model is too large for bf16 to fit, in which case
    /// the large weights step to int8 (÷4) or int4 (÷8) — enough to bring the resident set under
    /// the cap so an otherwise-too-large model runs on a constrained box. Small / 1-D weights
    /// (biases, norms) always stay bf16 (<see cref="MinAutoQuantElements"/>): they are
    /// precision-sensitive and a negligible share of the footprint. With no footprint hint the
    /// behaviour is unchanged (bf16).
    /// </summary>
    private static byte ResolveAutoInferenceEncoding<T>(Tensor<T> weight, GpuOffloadOptions options)
    {
        long footprint = options.ExpectedStreamingFootprintBytes;
        long cap = options.StreamingPoolMaxResidentBytes;
        // No footprint hint, or bf16 already fits, or a degenerate cap → keep bf16 (best fidelity,
        // unchanged default). footprint/2 is the whole-model resident cost at bf16.
        if (footprint <= 0 || cap <= 0 || footprint / 2 <= cap) return StreamingEncoding.Bf16;

        // bf16 does NOT fit — the large weights must step down. Keep small / 1-D weights at bf16:
        // they barely move the footprint and int8/int4 hurts their precision the most.
        if (weight.Length < MinAutoQuantElements || weight.Rank < 2) return StreamingEncoding.Bf16;

        // Pick the coarsest tier only as needed: int8 (÷4) if it fits, else int4 (÷8). int4 is the
        // most aggressive rung — if even it doesn't fit, still use it (best effort; the resident cap
        // then bounds the set by paging, which int4 minimizes the IO of).
        if (footprint / 4 <= cap) return StreamingEncoding.Int8;
        return StreamingEncoding.Int4;
    }

    /// <summary>bf16 byte count (2 per element) with the same int.MaxValue overflow
    /// guard as <see cref="CheckedStreamingByteCount{T}"/>.</summary>
    internal static int CheckedBf16ByteCount(int length)
    {
        if (length < 0) throw new ArgumentOutOfRangeException(nameof(length));
        long byteCountLong = (long)length * StreamingStoreCodec.Bf16ElementSize;
        if (byteCountLong > int.MaxValue)
            throw new NotSupportedException(
                $"Streaming bf16 registration requires per-tensor size <= {int.MaxValue} bytes. " +
                $"Tensor has {length} elements × 2 bytes = {byteCountLong} bytes. Chunk it.");
        return (int)byteCountLong;
    }

    /// <summary><see cref="SerializeLossless{T}"/> left in its pooled stream (see <see cref="StreamingStoreCodec.EncodeLosslessToStream"/>).</summary>
    private static PooledChunkWriteStream? SerializeLosslessToStream<T>(Tensor<T> tensor, out byte[]? rawShuffled)
    {
        if (typeof(T) == typeof(float))
        {
            return StreamingStoreCodec.EncodeLosslessToStream(System.Runtime.InteropServices.MemoryMarshal.AsBytes(
                ReadRealizedAs<T, float>(tensor)), sizeof(float), out rawShuffled);
        }
        if (typeof(T) == typeof(double))
        {
            return StreamingStoreCodec.EncodeLosslessToStream(System.Runtime.InteropServices.MemoryMarshal.AsBytes(
                ReadRealizedAs<T, double>(tensor)), sizeof(double), out rawShuffled);
        }
        throw new NotSupportedException(
            $"Lossless streaming store is only supported for float/double, not {typeof(T).Name}.");
    }

    /// <summary>
    /// The tensor's realized elements (<see cref="TensorBase{T}.ReadRealized"/>) as a read-only span of
    /// <typeparamref name="TElement"/>, which must be <typeparamref name="T"/> itself: the runtime type check at
    /// each call site names the element type the unconstrained <typeparamref name="T"/> cannot.
    /// </summary>
    private static ReadOnlySpan<TElement> ReadRealizedAs<T, TElement>(Tensor<T> tensor) =>
        ReadRealizedMemoryAs<T, TElement>(tensor).Span;

    /// <summary><see cref="ReadRealizedAs{T, TElement}"/> as memory, for an encoder that reads it across threads.</summary>
    private static ReadOnlyMemory<TElement> ReadRealizedMemoryAs<T, TElement>(Tensor<T> tensor)
    {
        if (typeof(TElement) != typeof(T))
            throw new InvalidOperationException($"Cannot read a {typeof(T).Name} tensor as {typeof(TElement).Name}.");
        var memory = tensor.ReadRealized();
        return System.Runtime.CompilerServices.Unsafe.As<ReadOnlyMemory<T>, ReadOnlyMemory<TElement>>(ref memory);
    }

    /// <summary>Lossless (byte-shuffle + LZ4) serialization — variable size.</summary>
    /// <remarks>
    /// <para>
    /// Reads the live backing array when there is one, instead of copying the tensor first. The
    /// encoders take a <see cref="ReadOnlySpan{T}"/>, so the copy bought nothing: it existed only
    /// because <c>T</c> is unconstrained here (this library uses <c>INumericOperations</c> rather
    /// than a <c>where T : unmanaged</c> constraint). <see cref="ReadRealizedAs{T, TElement}"/>
    /// reinterprets the tensor's read-only memory as the concrete element type with no allocation on
    /// a contiguous CPU-resident tensor, and still falls back to a snapshot for a strided view; a
    /// GPU-resident tensor's pending download completes first. It also materializes deferred data
    /// first, which a hand-rolled live-array read would skip, and unlike <c>GetDataArray</c> it does
    /// not privatize a
    /// copy-on-write clone, so inference on a cloned model never copies its shared weights.
    /// </para>
    /// <para>
    /// This matters most where it is cheapest to overlook. Training mode resolves EVERY streaming
    /// weight to <see cref="StreamingEncoding.Lossless"/>, so switching a model to training runs
    /// this path over the whole parameter set, and the encoder already holds the shuffle buffer and
    /// the compression buffer at once. Adding a third full-size copy on the way in is what made
    /// InternImage at its Huge size throw OutOfMemoryException from MemoryStream..ctor beneath this
    /// call — on the code path whose purpose is to make a large model FIT.
    /// </para>
    /// </remarks>
    private static byte[] SerializeLossless<T>(Tensor<T> tensor)
    {
        if (typeof(T) == typeof(float))
        {
            return StreamingStoreCodec.EncodeLosslessFloat(
                ReadRealizedAs<T, float>(tensor));
        }
        if (typeof(T) == typeof(double))
        {
            return StreamingStoreCodec.EncodeLosslessDouble(
                ReadRealizedAs<T, double>(tensor));
        }
        throw new NotSupportedException(
            $"Lossless streaming store is only supported for float/double, not {typeof(T).Name}.");
    }

    // Transpose a [r, c] row-major buffer to [c, r] row-major (used to store a Linear weight
    // [in, out] as [out, in] so the int8 store is per-output-channel + kernel-ready).
    private static float[] TransposeRowMajor(float[] src, int r, int c)
    {
        var dst = new float[src.Length];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                dst[j * r + i] = src[i * c + j];
        return dst;
    }
    private static double[] TransposeRowMajor(double[] src, int r, int c)
    {
        var dst = new double[src.Length];
        for (int i = 0; i < r; i++)
            for (int j = 0; j < c; j++)
                dst[j * r + i] = src[i * c + j];
        return dst;
    }

    /// <summary>int8 byte count (1 per element + 4-byte row-count header + 4 bytes per row
    /// scale) with overflow guard.</summary>
    internal static int CheckedInt8ByteCount(int length, int rows)
    {
        if (length < 0) throw new ArgumentOutOfRangeException(nameof(length));
        if (rows <= 0) throw new ArgumentOutOfRangeException(nameof(rows));
        long byteCountLong = 4L + 4L * rows + length; // [int32 rows][rows × fp32 scale][int8 data]
        if (byteCountLong > int.MaxValue)
            throw new NotSupportedException(
                $"Streaming int8 registration requires per-tensor size <= {int.MaxValue} bytes. " +
                $"Tensor has {length} elements + {4 + 4 * rows} header bytes = {byteCountLong} bytes. Chunk it.");
        return (int)byteCountLong;
    }

    /// <summary>int4 group-quant byte count (4 bits per element + 8-byte header + 4 bytes per
    /// group scale, at the default group size) with overflow guard.</summary>
    internal static int CheckedInt4ByteCount(int length)
    {
        if (length < 0) throw new ArgumentOutOfRangeException(nameof(length));
        int groupSize = StreamingStoreCodec.DefaultInt4GroupSize;
        long numGroups = (length + groupSize - 1L) / groupSize;
        long byteCountLong = 8L + 4L * numGroups + (length + 1L) / 2; // [count][groupSize][scales][nibbles]
        if (byteCountLong > int.MaxValue)
            throw new NotSupportedException(
                $"Streaming int4 registration requires per-tensor size <= {int.MaxValue} bytes. " +
                $"Tensor has {length} elements + {8 + 4 * numGroups} header bytes = {byteCountLong} bytes. Chunk it.");
        return (int)byteCountLong;
    }

    internal static int CheckedStreamingByteCount<T>(int length)
    {
        if (length < 0) throw new ArgumentOutOfRangeException(nameof(length));
        int elementSize = ElementSize<T>();
        long byteCountLong = (long)length * elementSize;
        if (byteCountLong > int.MaxValue)
            throw new NotSupportedException(
                $"Streaming registration requires per-tensor size <= {int.MaxValue} bytes " +
                $"(byte[] limit). Tensor has {length} elements × {elementSize} bytes = " +
                $"{byteCountLong} bytes. Chunk the tensor into smaller pool entries on the consumer side.");
        return (int)byteCountLong;
    }

    /// <summary>
    /// Single source of truth for the streamable-type table. Returns the
    /// per-element byte size when <typeparamref name="T"/> is one of
    /// the supported types; returns 0 when <typeparamref name="T"/> is
    /// not streamable. <see cref="IsStreamableType{T}"/>,
    /// <see cref="ElementSize{T}"/>, and <see cref="SerializeToBytes{T}"/>
    /// all derive from this helper so adding a new streamable type is
    /// a single-place change.
    /// </summary>
    /// <remarks>
    /// Marshal.SizeOf&lt;Half&gt;() is host-dependent (returns 2 on
    /// .NET 5+, 4 on net471 polyfills), so deferring to it would
    /// mismatch the byte layout SerializeToBytes / RestoreStorageFromBytes
    /// expect. The hand-coded sizes here agree with those codecs.
    /// </remarks>
    private static int StreamableTypeSize<T>()
    {
        if (typeof(T) == typeof(float)) return sizeof(float);
        if (typeof(T) == typeof(double)) return sizeof(double);
        if (typeof(T) == typeof(int)) return sizeof(int);
        if (typeof(T) == typeof(long)) return sizeof(long);
        if (typeof(T) == typeof(Half)) return 2;
        if (typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16)) return 2;
        return 0; // not streamable
    }

    /// <summary>
    /// True when <typeparamref name="T"/> can be losslessly serialized to
    /// the streaming pool's byte buffer. Derived from
    /// <see cref="StreamableTypeSize{T}"/> — extending the supported set
    /// requires adding to that one method. Used by
    /// <see cref="AllocateStreaming{T}"/> to fail fast before the pool's
    /// eviction loop churns the LRU and by <see cref="SerializeToBytes{T}"/>
    /// as the contract gate.
    /// </summary>
    internal static bool IsStreamableType<T>() => StreamableTypeSize<T>() > 0;

    private static int ElementSize<T>()
    {
        int sz = StreamableTypeSize<T>();
        if (sz > 0) return sz;
        // Anything else: fall through to Marshal.SizeOf — these types
        // can't actually be serialized (SerializeToBytes throws), but
        // ElementSize is also used for the GpuOffload byteCount which
        // applies to a wider set.
        return System.Runtime.InteropServices.Marshal.SizeOf<T>();
    }

    /// <summary>Serializes a tensor's elements to a raw byte buffer. We
    /// can't constrain T : unmanaged at the API level (Tensor&lt;T&gt; is
    /// generic over arbitrary numeric types including Complex / Multivector),
    /// so this dispatches via per-type fast paths. For unsupported element
    /// types (Complex, Multivector, etc.) we throw <see cref="NotSupportedException"/>
    /// at the bottom — there is intentionally no generic fallback because a
    /// byte-by-byte memcpy would silently lose data for non-blittable types.
    /// </summary>
    private static void SerializeToBytes<T>(Tensor<T> tensor, byte[] dst, byte encoding = StreamingEncoding.Native, bool stochastic = false)
    {
        // bf16 store (StreamingEncoding.Bf16): narrow float/double → 2-byte bf16. dst is
        // sized to Length*2 by the caller (CheckedBf16ByteCount).
        if (encoding == StreamingEncoding.Bf16)
        {
            if (typeof(T) == typeof(float))
            {
                var srcF = ReadRealizedAs<T, float>(tensor);
                StreamingStoreCodec.EncodeFloat(srcF, dst, stochastic);
                return;
            }
            if (typeof(T) == typeof(double))
            {
                var srcD = ReadRealizedAs<T, double>(tensor);
                StreamingStoreCodec.EncodeDouble(srcD, dst, stochastic);
                return;
            }
            throw new NotSupportedException(
                $"bf16 streaming store is only supported for float/double, not {typeof(T).Name}.");
        }
        // int8 store (StreamingEncoding.Int8): PER-OUTPUT-CHANNEL symmetric quantization. A 2-D
        // Linear weight [in,out] is TRANSPOSED to [out,in] first, so the per-row scales are
        // per-output and the stored int8 is exactly the [N,K] layout the int8 GEMM consumes
        // (no upcast). Higher-rank weights store per-leading-dim, untransposed. dst is sized to
        // Int8BufferBytes(Length, rows) by the caller (CheckedInt8ByteCount).
        if (encoding == StreamingEncoding.Int8)
        {
            int rows = tensor.Int8QuantRows;
            if (typeof(T) == typeof(float))
            {
                if (tensor.Int8StoreTransposed)
                    StreamingStoreCodec.EncodeInt8TransposedFloat(ReadRealizedMemoryAs<T, float>(tensor), dst, tensor._shape[0], tensor._shape[1]);
                else
                    StreamingStoreCodec.EncodeInt8Float(ReadRealizedAs<T, float>(tensor), dst, rows);
                return;
            }
            if (typeof(T) == typeof(double))
            {
                if (tensor.Int8StoreTransposed)
                    StreamingStoreCodec.EncodeInt8TransposedDouble(ReadRealizedMemoryAs<T, double>(tensor), dst, tensor._shape[0], tensor._shape[1]);
                else
                    StreamingStoreCodec.EncodeInt8Double(ReadRealizedAs<T, double>(tensor), dst, rows);
                return;
            }
            throw new NotSupportedException(
                $"int8 streaming store is only supported for float/double, not {typeof(T).Name}.");
        }
        // int4 store (StreamingEncoding.Int4): AWQ/GPTQ-style GROUP symmetric quantization (8x).
        // A 2-D Linear weight [in,out] is TRANSPOSED to [out,in] first (Int8StoreTransposed is
        // shape-derived: true iff rank 2), so the stored int4 is exactly the [N,K] layout the
        // int4 weight-only GEMM consumes (no upcast); the group scales then run over that flat
        // [out,in] order, so they must be quantized AFTER the transpose (transposing quantized
        // data would scramble group membership). Higher-rank / 1-D weights store untransposed.
        // dst is sized to Int4BufferBytes(Length, DefaultInt4GroupSize) by the caller. The fp
        // fallback (DequantizeStreamingInt4 / restore) transposes back to the logical [in,out].
        if (encoding == StreamingEncoding.Int4)
        {
            int gs = StreamingStoreCodec.DefaultInt4GroupSize;
            if (typeof(T) == typeof(float))
            {
                if (tensor.Int8StoreTransposed)
                    StreamingStoreCodec.EncodeInt4TransposedFloat(ReadRealizedMemoryAs<T, float>(tensor), dst, tensor._shape[0], tensor._shape[1], gs);
                else
                    StreamingStoreCodec.EncodeInt4Float(ReadRealizedAs<T, float>(tensor), dst, gs);
                return;
            }
            if (typeof(T) == typeof(double))
            {
                if (tensor.Int8StoreTransposed)
                    StreamingStoreCodec.EncodeInt4TransposedDouble(ReadRealizedMemoryAs<T, double>(tensor), dst, tensor._shape[0], tensor._shape[1], gs);
                else
                    StreamingStoreCodec.EncodeInt4Double(ReadRealizedAs<T, double>(tensor), dst, gs);
                return;
            }
            throw new NotSupportedException(
                $"int4 streaming store is only supported for float/double, not {typeof(T).Name}.");
        }
        if (typeof(T) == typeof(float))
        {
            var src = ReadRealizedAs<T, float>(tensor);
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(src).Slice(0, dst.Length).CopyTo(dst);
            return;
        }
        if (typeof(T) == typeof(double))
        {
            var src = ReadRealizedAs<T, double>(tensor);
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(src).Slice(0, dst.Length).CopyTo(dst);
            return;
        }
        if (typeof(T) == typeof(int))
        {
            var src = ReadRealizedAs<T, int>(tensor);
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(src).Slice(0, dst.Length).CopyTo(dst);
            return;
        }
        if (typeof(T) == typeof(long))
        {
            var src = ReadRealizedAs<T, long>(tensor);
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(src).Slice(0, dst.Length).CopyTo(dst);
            return;
        }
        if (typeof(T) == typeof(Half))
        {
            var arr = ReadRealizedAs<T, Half>(tensor);
            for (int i = 0; i < arr.Length; i++)
            {
                ushort raw = AiDotNet.Tensors.NumericOperations.HalfBits.GetBits(arr[i]);
                dst[i * 2 + 0] = (byte)(raw & 0xFF);
                dst[i * 2 + 1] = (byte)((raw >> 8) & 0xFF);
            }
            return;
        }
        if (typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16))
        {
            var arr = ReadRealizedAs<T, AiDotNet.Tensors.NumericOperations.BFloat16>(tensor);
            for (int i = 0; i < arr.Length; i++)
            {
                ushort raw = arr[i].RawValue;
                dst[i * 2 + 0] = (byte)(raw & 0xFF);
                dst[i * 2 + 1] = (byte)((raw >> 8) & 0xFF);
            }
            return;
        }
        // No exact serializer for T. Streaming pool / GPU offload would
        // silently lose data through a lossy round-trip; refuse instead so
        // the caller knows to convert to a supported element type first
        // (or extend this method with a new fast path).
        throw new NotSupportedException(
            $"WeightRegistry: no exact serializer for element type {typeof(T).Name}. " +
            "Supported types: float, double, int, long, Half, BFloat16. " +
            "For other types, convert weights to a supported representation before tagging Lifetime.");
    }

    /// <summary>
    /// Makes a streaming weight ready for the computation about to use it: a layer's residency boundary before its
    /// forward. Like <see cref="Materialize{T}"/>, except for a float weight with a bf16 store when the engine keeps a
    /// bf16 device copy of it (a GPU engine): its ops read the device copy and widen it on the device, so no fp32 host
    /// copy is restored. A host copy that already exists is left to the owner budget, and a host read or a view of the
    /// weight pages it back in.
    /// </summary>
    /// <remarks>
    /// The weight then lives on the device, beside its bf16 store, as a PyTorch module's weight on a device does. A
    /// layer forward that called <see cref="Materialize{T}"/> instead restored an fp32 host copy of every weight it
    /// reached and held it up to the materialized-owner budget (half the pool's): a mixture of experts on a GPU grew
    /// the host by two bytes per bf16 byte its forward reached, beside the bf16 device copies that served the ops.
    /// </remarks>
    /// <param name="weight">The weight; a tensor that is not a streaming weight is left as it is.</param>
    /// <param name="engine">The engine the computation runs on (a layer's own); null for the current engine.</param>
    public static void MaterializeForForward<T>(Tensor<T> weight, Engines.IEngine? engine = null)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        // The engine is resolved only for a weight the skip can apply to: Current may complete a deferred GPU
        // detection, which a weight Materialize would restore anyway must not cost. (A writable mmap alias has no
        // bf16 store, so HasBf16Store already refuses it; the check states Materialize's own early return.)
        if (weight.Lifetime == WeightLifetime.Streaming && weight.StreamingPoolHandle >= 0
            && !weight.IsWritableMmapAliased && CouldServeFromBf16DeviceCopy(weight)
            && ServedFromBf16DeviceCopy(weight, engine ?? Engines.AiDotNetEngine.Current))
        {
            // Not restored, but used: the bf16 store stays hot in the pool (a re-upload after a device eviction reads
            // it), and evictions elsewhere drop their owners as Materialize's resident path does.
            StreamingTensorPool? poolRef;
            lock (_lock) { poolRef = _streamingPool; }
            poolRef?.MarkAccessed(weight.StreamingPoolHandle);
            DrainOwnerDropsAfterEviction();
            // A host copy that is resident anyway (a host read, or a drop deferred at registration) counts against
            // the owner budget and is refreshed in its LRU, as Materialize's resident path does: otherwise a copy no
            // Materialize tracked stayed for good, and a tracked one was shed first while its forward used it.
            if (weight.DataVector.Length == weight.Length)
                NoteMaterializedAndShed(weight.StreamingPoolHandle, CheckedStreamingByteCount<T>(weight.Length));
            return;
        }
        Materialize(weight);
    }

    /// <summary>
    /// Restores a streaming weight's in-memory data from the pool. If the
    /// pool has already paged the bytes out to disk, the backing file is
    /// read first. No-op for tensors that aren't <see cref="WeightLifetime.Streaming"/>
    /// or whose data is already resident.
    /// </summary>
    /// <remarks>
    /// Used by <c>NeuralNetworkBase.Predict</c> and <c>Backpropagate</c>:
    /// before each layer's Forward / Backward, materialize that layer's
    /// trainable tensors via <see cref="MaterializeMany{T}"/> (which wraps
    /// this in a using-scope). After the layer finishes, call
    /// <see cref="ReleaseToPool{T}"/> to free the bytes again.
    /// </remarks>
    public static void Materialize<T>(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (weight.Lifetime != WeightLifetime.Streaming) return;
        if (weight.StreamingPoolHandle < 0) return;
        // #1715: a writable mmap alias is the weight's canonical storage (mutations persist through the
        // mapping). Re-materializing from the pool would read stale bytes, and the shed path would drop
        // the alias and lose the mutation — so the weight is already materialized. Nothing to do.
        if (weight.IsWritableMmapAliased) return;
        // A no-upcast int8/int4 weight is already materialized (as quantized + scales), even though
        // its fp _data is empty — treat it as resident so we don't re-fetch + re-attach each call.
        if (weight.DataVector.Length == weight.Length || weight.StreamingInt8 is not null || weight.StreamingInt4 is not null)
        {
            // Already resident — but still bump the pool's LRU heat so
            // this hot weight doesn't get evicted in favor of cold ones.
            // Without this, a frequently-accessed embedding that always
            // hits the early-out path would stay at LRU tail and evict
            // first under budget pressure.
            //
            // Capture-then-call: hold the registry lock just long enough
            // to snapshot the pool reference, not across MarkAccessed
            // itself. MarkAccessed acquires the pool's own lock, and a
            // pool that's mid-Configure-swap could have its LRU mutated
            // concurrently — but the captured reference is a single
            // object, so the call still operates on a consistent pool
            // (either the new pool or the old one, but not a torn view).
            StreamingTensorPool? poolRef;
            lock (_lock) { poolRef = _streamingPool; }
            poolRef?.MarkAccessed(weight.StreamingPoolHandle);
            // Reconcile any evictions that happened on a non-Materialize path
            // (a late RegisterWeight, or a background prefetch) since the last
            // drain, so their owners' resident _data doesn't linger.
            DrainOwnerDropsAfterEviction();
            // #1715: a still-resident owner re-accessed here is hot — refresh its position in the
            // materialized-owner LRU (and register it if a non-Materialize path made it resident) so
            // it isn't shed while in use. Skip no-upcast quant (its fp _data is empty, not a copy).
            if (weight.DataVector.Length == weight.Length)
                NoteMaterializedAndShed(weight.StreamingPoolHandle, CheckedStreamingByteCount<T>(weight.Length));
            return;
        }

        // Two-phase to avoid serializing the registry behind one slow
        // page-in:
        //   1. Capture the pool reference under the registry lock — short.
        //      This protects against a concurrent Configure/Reset
        //      disposing the pool while we're trying to use it. The
        //      reference itself is stable once captured.
        //   2. Drop the registry lock, then call RehydrateInto on the
        //      captured pool. RehydrateInto takes the POOL'S OWN lock
        //      (not the registry lock) for its disk read + decompress
        //      + allocation + copy. Concurrent Materialize calls on
        //      DIFFERENT weights now run side by side at the registry
        //      level; only the pool's internal serialization gates
        //      them, and that's the level the LRU/eviction state lives.
        //   3. RestoreStorageFromBytes runs entirely without the
        //      registry lock — it allocates and atomically swaps storage
        //      on this tensor. No other thread reads this tensor's
        //      storage between drop and swap (RebindStorageFrom is the
        //      only path that would, and that's what
        //      DropStorageForStreaming's TryClaimExclusive guards
        //      against).
        StreamingTensorPool pool;
        bool zeroCopyEnabled;
        bool inferenceMode;
        lock (_lock)
        {
            pool = StreamingPoolUnlocked();
            zeroCopyEnabled = _options.EnableZeroCopyMmapResidency;
            inferenceMode = _streamingTrainingMode == false && !t_forceWritableDecode;
        }

        // Zero-copy mmap fast path: alias the backing-file slice directly (no alloc, no
        // copy) for a read-only, natively-stored, uncompressed weight. Gated to inference
        // (the mapping is read-only — a weight update would fault) and native encoding (bf16/
        // int8/lossless need a decode, which copies by definition). The append-only backing
        // file never rewrites an entry's slice, so the offset stays valid for the alias's
        // lifetime even under concurrent pool activity. Falls through to the copy path if
        // the slice isn't aliasable or the mapping can't be opened.
        if (zeroCopyEnabled && inferenceMode && weight.StreamingStoreEncoding == StreamingEncoding.Native
            && pool.TryGetZeroCopyByteRange(weight.StreamingPoolHandle, out string zcPath, out long zcOffset, out int zcBytes)
            && TryAliasZeroCopy(weight, zcPath, zcOffset, zcBytes))
        {
            // The pool entry stays "paged out" (the OS page cache holds the bytes now), so
            // there are no new owner-drops to drain from this path.
            return;
        }

        // #1715 WRITABLE zero-copy fast path: in TRAINING / param-IO mode the read-only alias above can't
        // be used (a weight update would fault), so foundation models fall to the copy path below and
        // materialize the whole weight set as resident arrays → the GetParameters round-trip OOMs. Instead,
        // copy the weight's bytes once into the param-IO mmap store and alias its storage to that slice
        // WRITABLY: mutations persist (MAP_SHARED) and the OS pages the slice, so no resident copy is held.
        // Gated to native encoding (bf16/int8/lossless need a decode = copy). The store slice becomes the
        // weight's canonical storage, so the early IsWritableMmapAliased guard makes re-materialize a no-op
        // and ReleaseToPool leaves it intact.
        if (zeroCopyEnabled && !inferenceMode && weight.StreamingStoreEncoding == StreamingEncoding.Native
            && NativeStreamingElementSize<T>() > 0
            && TryAliasZeroCopyWritable(weight, pool))
        {
            return;
        }

        bool floatingPoint = typeof(T) == typeof(float) || typeof(T) == typeof(double);
        // No-upcast int8 fast path: keep an int8-stored weight as int8 + per-row scales in
        // inference so the matmul fast path feeds the int8 GEMM directly (no dequant to fp32).
        // The fp32 view is produced lazily by EnsureMaterialized only if a non-matmul path
        // reads it. Training/unknown still decode to fp32 (the optimizer writes the weight).
        if (inferenceMode && weight.StreamingStoreEncoding == StreamingEncoding.Int8 && floatingPoint)
        {
            weight.AttachStreamingInt8(pool.RehydrateInto(weight.StreamingPoolHandle));
        }
        // No-upcast int4 fast path: same as int8 but for the 8x int4 group-quant store — keep it
        // 4-bit + group scales so an int4-resident model holds its small footprint through the
        // matmul (the int4 weight-only GEMM consumes it directly).
        else if (inferenceMode && weight.StreamingStoreEncoding == StreamingEncoding.Int4 && floatingPoint)
        {
            weight.AttachStreamingInt4(pool.RehydrateInto(weight.StreamingPoolHandle));
        }
        else
        {
            // The quantized fast paths keep their snapshot; a restore decodes it into fresh storage
            // and is done with it, so the snapshot is rented rather than allocated.
            byte[] rented = pool.RehydrateIntoRented(weight.StreamingPoolHandle, out int length);
            try
            {
                weight.RestoreStorageFromBytes(new ReadOnlySpan<byte>(rented, 0, length));
            }
            finally
            {
                StreamingTensorPool.ReturnRented(rented);
            }
        }

        // RehydrateInto may have paged other weights out to stay under budget.
        // Drop those owners' resident _data now so the transparent-streaming
        // resident set stays bounded (the just-materialized weight is protected
        // from eviction by RehydrateInto, so it's never in the drained set).
        DrainOwnerDropsAfterEviction();

        // #1715: this weight now holds a resident owner copy. Track it and shed the coldest
        // materialized owners if the concurrently-held owner set exceeds the budget — bounding the
        // resident set for a caller (parameter round-trip / Clone) that materializes many weights and
        // holds them all, which would otherwise OOM (the pool only accounts its own snapshots).
        NoteMaterializedAndShed(weight.StreamingPoolHandle, CheckedStreamingByteCount<T>(weight.Length));
    }

    // Whether the current engine serves this weight from a bf16 device copy (DirectGpuTensorEngine.TryBf16StreamingWeight
    // takes the same contiguous float bf16-store weights).
    private static bool CouldServeFromBf16DeviceCopy<T>(Tensor<T> weight)
        => typeof(T) == typeof(float) && weight.StreamingStoreEncoding == StreamingEncoding.Bf16
            && weight.IsContiguous && weight._storageOffset == 0;

    private static bool ServedFromBf16DeviceCopy<T>(Tensor<T> weight, Engines.IEngine? engine)
        => engine.As<Engines.DirectGpuTensorEngine>() is { ServesBf16WeightCopies: true } && HasBf16Store(weight);

    /// <summary>
    /// Marks <paramref name="weight"/>'s resident copy in use until <see cref="EndOwnerUse"/>, so owner shedding and
    /// eviction drains leave it: for a caller that pages it in and then reads its storage (a view's construction).
    /// Returns the handle to end, or -1 for a tensor that is not a registered streaming weight.
    /// </summary>
    internal static long BeginOwnerUse<T>(Tensor<T> weight) => EnterMaterializedOwnerUse(weight);

    /// <summary>
    /// Ends a use <see cref="BeginOwnerUse{T}"/> began. <paramref name="shed"/> runs the owner-budget shed pass, for a
    /// use that paged a copy in; a use of a copy already resident added nothing to shed, and a pass per view (a bias
    /// reshaped every forward) would retry, under the registry lock, the write-back of a cold owner a live view pins.
    /// </summary>
    internal static void EndOwnerUse(long handle, bool shed) => ExitMaterializedOwnerUse(handle, shed);

    // Shed passes run on this thread (tests: a view of a resident weight runs none).
    [ThreadStatic] private static long t_ownerShedPasses;
    internal static long OwnerShedPassesOnThisThread => t_ownerShedPasses;

    /// <summary>
    /// Re-serializes a resident, writable streaming weight's CURRENT data into its pool entry
    /// under the same handle (#1715). Called by <see cref="Tensor{T}.TryWriteBackResidentForStreaming"/>
    /// before a mutated weight is dropped, so the mutation reaches disk and a later
    /// <see cref="Materialize{T}"/> rehydrates it rather than the stale register-time snapshot.
    /// </summary>
    internal static bool WriteBackResident<T>(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (weight.StreamingPoolHandle < 0) return false;
        if (weight.DataVector.Length != weight.Length) return false;
        byte[] bytes;
        if (weight.StreamingStoreEncoding == StreamingEncoding.Lossless)
        {
            // Training's Auto tier is lossless. Re-encode the current values exactly so an
            // optimizer update survives owner shedding and the variable-size entry remains valid.
            // The encoding goes from its pooled stream straight into the entry, refilling the entry's own buffer when
            // it is resident and the new size fits (#2322), instead of through a fresh exact-length array.
            // The caller holds the tensor's streaming gate, which the registry lock may already be waiting on (the
            // owner-budget shed takes it under _lock), so the pool is read without the registry lock. A registered
            // weight's pool exists; without one there is no entry to write to.
            StreamingTensorPool? losslessPool = System.Threading.Volatile.Read(ref _streamingPool);
            if (losslessPool is null) return false;
            var encoded = SerializeLosslessToStream(weight, out byte[]? rawShuffled);
            if (encoded is null)
            {
                losslessPool.ReplaceEntryData(weight.StreamingPoolHandle,
                    rawShuffled ?? throw new InvalidOperationException("Lossless encode produced neither a stream nor raw bytes."));
                return true;
            }
            using (encoded)
                losslessPool.ReplaceEntryData(weight.StreamingPoolHandle, encoded);
            return true;
        }
        else if (weight.StreamingStoreEncoding == StreamingEncoding.Native)
        {
            int byteCount = CheckedStreamingByteCount<T>(weight.Length);
            bytes = new byte[byteCount];
            SerializeToBytes(weight, bytes, StreamingEncoding.Native, stochastic: false);
        }
        else
        {
            return false;
        }
        StreamingTensorPool? pool = System.Threading.Volatile.Read(ref _streamingPool);
        if (pool is null) return false;
        pool.ReplaceEntryData(weight.StreamingPoolHandle, bytes);
        return true;
    }

    // #1715: budget for concurrently-materialized owner copies. Half the pool's resident cap so the
    // owner copies + the pool's own snapshot working set stay comfortably under the total budget the
    // streaming model was sized against. Zero/absent cap → no bounding (degrades to prior behavior).
    private static long MaterializedOwnerBudget()
    {
        lock (_lock) { return MaterializedOwnerBudgetUnlocked(); }
    }

    private static long MaterializedOwnerBudgetUnlocked()
    {
        long cap = _streamingPool?.MaxResidentBytes ?? _options.StreamingPoolMaxResidentBytes;
        return cap > 0 ? cap / 2 : long.MaxValue;
    }

    private static bool IsMaterializedOwnerActiveUnlocked(long handle)
        => _materializedActiveUses.TryGetValue(handle, out int activeUses) && activeUses > 0;

    private static LinkedListNode<long>? FindSheddableMaterializedOwnerUnlocked(long protectedHandle)
    {
        for (var node = _materializedLru.Last; node is not null; node = node.Previous)
        {
            long candidate = node.Value;
            if (candidate == protectedHandle) continue;
            if (IsMaterializedOwnerActiveUnlocked(candidate)) continue;
            return node;
        }

        return null;
    }

    private static void ShedMaterializedOwnersUnlocked(long budget, long protectedHandle)
    {
        t_ownerShedPasses++;
        // Shed the coldest materialized owners until back under budget. Skip active
        // MaterializeMany scopes; correctness beats the soft resident-byte cap while
        // a caller is explicitly reading those tensors.
        while (_materializedResidentBytes > budget && _materializedLru.Count > 1)
        {
            var victimNode = FindSheddableMaterializedOwnerUnlocked(protectedHandle);
            if (victimNode is null) break;
            long victim = victimNode.Value;
            _materializedBytes.TryGetValue(victim, out long victimBytes);

            // Persist + drop the coldest owner, but only UNTRACK it after both succeed. Quantized
            // inference owners are immutable, so their pool snapshot is already authoritative;
            // native/lossless owners must write back successfully first. A write-back failure or
            // shared refcount leaves the owner resident AND accounted so no mutation can be lost.
            // The write-back and drop run as one gated step, so a release of the same owner on another thread cannot
            // read its array mid-drop. _lock is held here, so the gate is only tried: a busy owner is being released
            // by someone else right now and is left for them.
            bool shed;
            if (_ownerByHandle.TryGetValue(victim, out var weak) && weak.TryGetTarget(out var owner))
            {
                StreamingReleaseOutcome outcome;
                try { outcome = owner.TryWriteBackAndDropForStreaming(wait: false); }
                catch { outcome = StreamingReleaseOutcome.Retained; /* leave resident + accounted */ }
                shed = outcome is StreamingReleaseOutcome.Released or StreamingReleaseOutcome.AlreadyReleased;
            }
            else
            {
                shed = true; // dead owner: no resident copy remains to account
            }

            // Coldest owner can't be shed yet (write-back failed, or shared ref) — stop. Bounding is
            // best-effort; never untrack/forget a still-resident owner.
            if (!shed) break;
            _materializedLru.Remove(victimNode);
            _materializedNode.Remove(victim);
            _materializedBytes.Remove(victim);
            _materializedResidentBytes -= victimBytes;
        }
    }

    private static void NoteMaterializedAndShed(long handle, long ownerBytes)
    {
        if (handle < 0 || ownerBytes <= 0) return;
        long budget = MaterializedOwnerBudget();

        lock (_lock)
        {
            // Add or move-to-front (MRU).
            if (_materializedNode.TryGetValue(handle, out var existing))
            {
                _materializedLru.Remove(existing);
                _materializedLru.AddFirst(existing);
            }
            else
            {
                var node = _materializedLru.AddFirst(handle);
                _materializedNode[handle] = node;
                _materializedBytes[handle] = ownerBytes;
                _materializedResidentBytes += ownerBytes;
            }

            // Keep at least the just-added MRU entry resident (the caller is using it right now).
            ShedMaterializedOwnersUnlocked(budget, protectedHandle: handle);
        }
    }

    private static long EnterMaterializedOwnerUse<T>(Tensor<T> weight)
    {
        if (weight.Lifetime != WeightLifetime.Streaming) return -1;
        long handle = weight.StreamingPoolHandle;
        if (handle < 0) return -1;

        lock (_lock)
        {
            // Re-read under the lock so a concurrent unregister/re-register cannot
            // pin a stale handle captured before the registry state changed.
            handle = weight.StreamingPoolHandle;
            if (handle < 0) return -1;
            _materializedActiveUses.TryGetValue(handle, out int activeUses);
            _materializedActiveUses[handle] = activeUses + 1;
            return handle;
        }
    }

    private static void ExitMaterializedOwnerUse(long handle, bool shed = true)
    {
        if (handle < 0) return;

        lock (_lock)
        {
            if (_materializedActiveUses.TryGetValue(handle, out int activeUses))
            {
                if (activeUses <= 1) _materializedActiveUses.Remove(handle);
                else _materializedActiveUses[handle] = activeUses - 1;
            }

            if (shed) ShedMaterializedOwnersUnlocked(MaterializedOwnerBudgetUnlocked(), protectedHandle: -1);
        }
    }

    // #1715: stop tracking a handle as a materialized owner (it was released / unregistered).
    private static void UntrackMaterializedOwner(long handle)
    {
        if (handle < 0) return;
        if (_materializedNode.TryGetValue(handle, out var node))
        {
            _materializedLru.Remove(node);
            _materializedNode.Remove(handle);
            _materializedBytes.TryGetValue(handle, out long bytes);
            _materializedBytes.Remove(handle);
            _materializedResidentBytes -= bytes;
        }
        // Active uses are NOT cleared here: each belongs to a holder (a view being built, a MaterializeMany scope, a
        // release's own claim) that removes it when it ends. Clearing them let one completed release erase every other
        // holder's use, so the next ReleaseToPool saw an idle owner and dropped the storage under a view still paging
        // it in. Handles are never reused, so a count left on an unregistered handle cannot pin another weight.
    }

    /// <summary>
    /// Drops a streaming weight's in-memory data, leaving the canonical
    /// copy with the streaming pool. The tensor's <see cref="Tensor{T}.Length"/>
    /// stays unchanged; subsequent reads must call <see cref="Materialize{T}"/>
    /// first. No-op if the weight isn't <see cref="WeightLifetime.Streaming"/>
    /// or hasn't been registered.
    /// </summary>
    public static void ReleaseToPool<T>(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (weight.Lifetime != WeightLifetime.Streaming) return;
        if (weight.StreamingPoolHandle < 0) return;
        // #1715: a writable mmap alias IS the offloaded form — its bytes live in the param-IO store
        // (OS-paged), not on the GC heap. Dropping the storage would discard the mapping (and the
        // mutated bytes) and a re-materialize would read stale pool bytes. Nothing to release.
        if (weight.IsWritableMmapAliased) return;
        if (weight.DataVector.Length == 0) return; // already released
        long claimed;
        lock (_lock)
        {
            if (IsMaterializedOwnerActiveUnlocked(weight.StreamingPoolHandle))
            {
                weight.StreamingDropDeferred = true;
                return;
            }
            if (weight.DataVector.Length == 0) return; // released by another thread since the check above

            // Claimed as an active use while it is written back and dropped below, outside the lock. A scope's
            // Dispose ends its own use before releasing, so without the claim a sibling thread's budget shedding
            // could write back and drop this same owner concurrently: one thread then serialized from the storage
            // the other had just emptied (StressTest_ConcurrentMaterialize_ProducesCorrectBytes). Shedding skips
            // active owners, and another release of this weight defers, as it would for any pinned owner.
            claimed = weight.StreamingPoolHandle;
            _materializedActiveUses.TryGetValue(claimed, out int uses);
            _materializedActiveUses[claimed] = uses + 1;
        }

        try
        {
            ReleaseClaimedOwnerToPool(weight);
        }
        finally
        {
            lock (_lock)
            {
                if (_materializedActiveUses.TryGetValue(claimed, out int uses))
                {
                    if (uses <= 1) _materializedActiveUses.Remove(claimed);
                    else _materializedActiveUses[claimed] = uses - 1;
                }
            }
        }
    }

    // The write-back and drop of ReleaseToPool, run while the caller holds the owner's claim.
    private static void ReleaseClaimedOwnerToPool<T>(Tensor<T> weight)
    {
        // Native and lossless stores are writable. Persist the CURRENT resident values before
        // dropping their owner; otherwise ReleaseToPool alone would resurrect the stale snapshot
        // captured at registration. Quantized inference stores are immutable and their original
        // pool snapshot remains authoritative. The claim keeps the shed and the eviction drain off this owner;
        // the write-back and drop still run as one gated step (TryWriteBackAndDropForStreaming) against the
        // paths that take no claim, such as a deferred-drop finalize.

        // Soft-defer drop — mirrors the RegisterWeight #430 fix. A streaming
        // weight's storage can be SHARED (refcount > 1) at release time when a
        // peer holds a second reference for the duration of the layer's Forward:
        //   - a copy-on-write clone (#624) taken inside the op (O(1) until write),
        //   - a RebindStorageFrom peer (CompiledInferencePlan / MemoryPlanning),
        //   - an int8/int4 quant-resident alias (#629),
        //   - an autodiff tape input capture (training).
        // The strict DropStorageForStreaming() throws "requires sole storage
        // ownership; refcount is 2" in that window, which the foundation-scale
        // streaming-inference path surfaces as the MaterializeScope.Dispose
        // AggregateException that breaks every paper-scale VLM forward (Phi3Vision,
        // SmolVLM, Whisper, …). DEFER instead: leave the bytes resident for the
        // peer and mark StreamingDropDeferred so TryFinalizeDeferredDrop retries
        // once the peer ref releases. A deferred (still-resident) weight is never
        // corrupt — only un-evicted — so this can only cost a little extra
        // residency, never correctness.
        StreamingReleaseOutcome outcome = weight.TryWriteBackAndDropForStreaming(wait: true);
        // A concurrent release already dropped it (and untracked it); nothing is left to defer.
        if (outcome == StreamingReleaseOutcome.AlreadyReleased) return;
        bool dropped = outcome == StreamingReleaseOutcome.Released;
        weight.StreamingDropDeferred = !dropped;
        // #1715: the owner copy is gone — stop counting it against the materialized-owner budget.
        if (dropped)
            lock (_lock) { UntrackMaterializedOwner(weight.StreamingPoolHandle); }
    }

    /// <summary>
    /// Returns an <see cref="IDisposable"/> scope that materializes
    /// <paramref name="weights"/> on construction and releases them on
    /// disposal. Use around a layer's Forward to guarantee the tensors
    /// are resident only for the duration of the call:
    /// <code>
    /// using (WeightRegistry.MaterializeMany(layer.GetParameterChunks()))
    /// {
    ///     output = layer.Forward(input);
    /// }
    /// </code>
    /// </summary>
    public static MaterializeScope<T> MaterializeMany<T>(IEnumerable<Tensor<T>> weights)
    {
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        return new MaterializeScope<T>(weights);
    }

    /// <summary>
    /// IDisposable scope returned by <see cref="MaterializeMany{T}"/>.
    /// Materializes its tensors on construction; on disposal releases
    /// ONLY the tensors this scope itself paged in.
    ///
    /// <para><b>Why "only what we materialized" matters:</b> a tensor
    /// that was already resident on entry is owned by an outer caller —
    /// either an enclosing <see cref="MaterializeScope{T}"/>, an
    /// independent <see cref="WeightRegistry.Materialize{T}"/> call
    /// keeping the weight warm for a downstream layer, or a sibling
    /// thread sharing the same model's weights. If this scope released
    /// such a tensor on dispose, the outer caller would observe its
    /// weight silently paged out mid-use. This scope therefore tracks,
    /// per tensor, whether the materialize call inside the constructor
    /// is what actually transitioned it from non-resident to resident,
    /// and only releases those transitions. Already-resident weights
    /// are still LRU-bumped by <see cref="Materialize{T}"/> (so this
    /// scope still keeps them warm) but are not paged out by us.</para>
    /// </summary>
    public sealed class MaterializeScope<T> : IDisposable
    {
        // Rented from the array pool to avoid per-scope allocation. Each
        // Predict layer instantiates a scope, so on a 64-decoder PaLME
        // forward pass we'd otherwise allocate 64 Tensor<T>[] arrays per
        // step — pooling is meaningful at that frequency.
        // Not readonly — the ctor's grow path replaces this when an
        // unbounded enumerable yields more weights than the initial
        // rental. After construction, the field is effectively immutable
        // (only Dispose reads it).
        private Tensor<T>[] _weights;
        private long[] _pinnedHandles;
        private readonly int _count;
        private readonly int _pinCount;
        private int _disposed; // 0 = live, 1 = disposed (Interlocked-guarded)

        internal MaterializeScope(IEnumerable<Tensor<T>> weights)
        {
            // Single-pass enumeration with manual list growth. Previously
            // we counted via a first foreach (wrong for lazy enumerables —
            // they may be consumed by counting, or yield a different
            // sequence on the second pass). Now we collect once and
            // materialize as we go; on partial failure we release only
            // the tensors WE materialized so we don't leak our own work
            // and don't page out tensors that were already resident.
            // Initial capacity 8 covers most layers (Q/K/V/O + MLP + LN)
            // without resize; larger layers grow geometrically.
            int capacity = 8;
            if (weights is ICollection<Tensor<T>> c && c.Count > 0)
                capacity = c.Count;
            _weights = System.Buffers.ArrayPool<Tensor<T>>.Shared.Rent(capacity);
            _pinnedHandles = System.Buffers.ArrayPool<long>.Shared.Rent(capacity);

            int idx = 0;
            int pinIdx = 0;
            try
            {
                foreach (var w in weights)
                {
                    if (w is null) continue;

                    // Only track tensors WE actually materialized — not
                    // those that were already resident on entry. An
                    // already-resident weight is owned by an outer
                    // caller; releasing it here would page it out from
                    // under that caller. WasNotResidentBefore is the
                    // narrow predicate for "this scope's Materialize
                    // call is the one that brought the bytes in".
                    bool needsRelease = WasNotResidentBefore(w);
                    if (needsRelease)
                    {
                        if (idx >= _weights.Length)
                        {
                            // Grow: rent a larger array, copy, return the old.
                            var grown = System.Buffers.ArrayPool<Tensor<T>>.Shared.Rent(_weights.Length * 2);
                            Array.Copy(_weights, 0, grown, 0, idx);
                            Array.Clear(_weights, 0, idx);
                            System.Buffers.ArrayPool<Tensor<T>>.Shared.Return(_weights);
                            _weights = grown;
                        }
                    }

                    long pinnedHandle = EnterMaterializedOwnerUse(w);
                    if (pinnedHandle >= 0)
                    {
                        if (pinIdx >= _pinnedHandles.Length)
                        {
                            var grownPins = System.Buffers.ArrayPool<long>.Shared.Rent(_pinnedHandles.Length * 2);
                            Array.Copy(_pinnedHandles, 0, grownPins, 0, pinIdx);
                            Array.Clear(_pinnedHandles, 0, pinIdx);
                            System.Buffers.ArrayPool<long>.Shared.Return(_pinnedHandles);
                            _pinnedHandles = grownPins;
                        }
                        _pinnedHandles[pinIdx++] = pinnedHandle;
                    }

                    Materialize(w);

                    if (needsRelease)
                    {
                        // Re-check: Materialize may have early-out'd
                        // (someone else materialized between our check
                        // and our call). Only track for release if our
                        // call is the one that brought it in. The
                        // double-check covers the narrow window where
                        // a sibling thread populated the tensor between
                        // WasNotResidentBefore and Materialize.
                        // We approximate "our call brought it in" by
                        // confirming WasNotResidentBefore was true AND
                        // the tensor is now resident — i.e., Materialize
                        // performed the transition. If a sibling did
                        // it first, we still track for release because
                        // Materialize was a no-op for us; the sibling's
                        // own scope (if any) would track separately,
                        // and harmless double-release is prevented by
                        // ReleaseToPool's `DataVector.Length == 0`
                        // early-out.
                        _weights[idx++] = w;
                    }
                }
                _count = idx;
                _pinCount = pinIdx;
            }
            catch
            {
                for (int i = pinIdx - 1; i >= 0; i--)
                {
                    try { ExitMaterializedOwnerUse(_pinnedHandles[i]); }
                    catch { /* best-effort; original exception is the real signal */ }
                }
                // Partial-failure cleanup: release the weights WE
                // materialized before this exception propagates.
                // Without this, the ctor exception path leaks every
                // successfully-materialized weight (no Dispose ever
                // runs because construction never completed). We do
                // NOT release weights that were already resident
                // before we ran — same ownership rule as Dispose.
                for (int i = 0; i < idx; i++)
                {
                    try { ReleaseToPool(_weights[i]); }
                    catch { /* best-effort; original exception is the real signal */ }
                }
                Array.Clear(_weights, 0, idx);
                Array.Clear(_pinnedHandles, 0, pinIdx);
                System.Buffers.ArrayPool<Tensor<T>>.Shared.Return(_weights);
                System.Buffers.ArrayPool<long>.Shared.Return(_pinnedHandles);
                throw;
            }
        }

        /// <summary>
        /// True when this weight needs streaming-style release on scope
        /// dispose — i.e., it's a registered streaming weight whose
        /// bytes were NOT already resident at the moment we checked.
        /// Non-streaming / unregistered weights never need release;
        /// already-resident streaming weights are owned by the outer
        /// caller and must not be paged out by us.
        /// </summary>
        private static bool WasNotResidentBefore(Tensor<T> w)
        {
            if (w.Lifetime != WeightLifetime.Streaming) return false;
            if (w.StreamingPoolHandle < 0) return false;
            // Length == w.Length means the backing Vector is fully
            // populated — i.e., resident. Length == 0 means the tensor
            // is in its post-DropStorageForStreaming state — i.e., not
            // resident in the tensor's own storage even though the pool
            // may still hold the bytes.
            return w.DataVector.Length != w.Length;
        }

        public void Dispose()
        {
            // Interlocked guard against double-Dispose from racing threads.
            // The standard `using` pattern is single-threaded but the
            // scope's reference can leak into other threads via DI etc.
            if (System.Threading.Interlocked.Exchange(ref _disposed, 1) != 0) return;
            // try/finally so a throwing ReleaseToPool doesn't leak the
            // rest of the materialized weights AND doesn't leak the
            // rented array. Collect throws into AggregateException so the
            // caller sees all failures, not just the first.
            List<Exception>? errors = null;
            try
            {
                for (int i = _pinCount - 1; i >= 0; i--)
                {
                    try { ExitMaterializedOwnerUse(_pinnedHandles[i]); }
                    catch (Exception ex)
                    {
                        (errors ??= new List<Exception>()).Add(ex);
                    }
                }

                for (int i = 0; i < _count; i++)
                {
                    try { ReleaseToPool(_weights[i]); }
                    catch (Exception ex)
                    {
                        (errors ??= new List<Exception>()).Add(ex);
                    }
                }
            }
            finally
            {
                Array.Clear(_weights, 0, _count);
                Array.Clear(_pinnedHandles, 0, _pinCount);
                System.Buffers.ArrayPool<Tensor<T>>.Shared.Return(_weights);
                System.Buffers.ArrayPool<long>.Shared.Return(_pinnedHandles);
            }
            if (errors is not null)
                throw new AggregateException(
                    "One or more ReleaseToPool calls failed during MaterializeScope.Dispose. " +
                    "Subsequent weights were still released; the rented buffer was returned to the pool.",
                    errors);
        }
    }

    /// <summary>
    /// Bumps this weight's last-access timestamp in the pool's LRU
    /// without doing a Rehydrate. Used to keep critical weights (token
    /// embeddings, KV cache, etc.) at LRU head when their reads bypass
    /// <see cref="Materialize{T}"/> (e.g., the tensor was already
    /// resident from a prior Materialize and the caller skipped the
    /// early-out path's automatic refresh).
    /// </summary>
    /// <remarks>
    /// Materialize already calls MarkAccessed on the early-out (already-
    /// resident) path. Use this only when reading a streaming tensor
    /// without going through Materialize at all — e.g., a debug printout
    /// that reads via <c>tensor.AsSpan()</c> on bytes that happen to be
    /// resident.
    /// </remarks>
    public static void MarkAccessed<T>(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (weight.Lifetime != WeightLifetime.Streaming) return;
        if (weight.StreamingPoolHandle < 0) return;
        lock (_lock)
        {
            _streamingPool?.MarkAccessed(weight.StreamingPoolHandle);
        }
    }

    /// <summary>
    /// Batched variant of <see cref="PrefetchAsync{T}"/>. Issues a single
    /// background worker that walks <paramref name="weights"/> sequentially.
    /// For a layer with 12 trainable tensors (Q/K/V/O × MHA + MLP
    /// weights + LayerNorm params), this is one worker instead of 12 —
    /// dramatically reduces ThreadPool / registry-lock contention
    /// against the foreground Forward thread. Skips weights that are
    /// already resident OR have an in-flight prefetch from a prior
    /// call so we don't double-queue.
    /// </summary>
    /// <remarks>
    /// Like <see cref="PrefetchAsync{T}"/>, this is best-effort and
    /// silently drops when the prefetch semaphore is full (default 8
    /// outstanding workers).
    /// </remarks>
    public static void PrefetchAsyncMany<T>(IEnumerable<Tensor<T>> weights)
    {
        if (weights is null) throw new ArgumentNullException(nameof(weights));

        // Two-stage filter: snapshot handles, then under the registry
        // lock skip already-resident or in-flight ones. Filtering at
        // dispatch time (vs. inside the worker) means we don't burn a
        // worker slot on a no-op. The per-handle in-flight set lives
        // under the registry lock — same as the pool reference — so
        // we capture+filter+enqueue atomically.
        var candidates = new List<long>();
        foreach (var w in weights)
        {
            if (w is null) continue;
            if (w.Lifetime != WeightLifetime.Streaming) continue;
            if (w.StreamingPoolHandle < 0) continue;
            candidates.Add(w.StreamingPoolHandle);
        }
        if (candidates.Count == 0) return;

        // Accumulate the handles we're going to actually fetch. Already-
        // resident or already-in-flight handles are skipped — the
        // existing prefetch (or the prior register that left the bytes
        // resident) is doing the work for us.
        long[] toFetch;
        StreamingTensorPool poolRef;
        lock (_lock)
        {
            poolRef = StreamingPoolUnlocked();
            var filtered = new List<long>(candidates.Count);
            for (int i = 0; i < candidates.Count; i++)
            {
                long h = candidates[i];
                if (poolRef.IsResident(h)) continue;
                if (!_inFlightPrefetches.Add(h)) continue; // already queued
                filtered.Add(h);
            }
            if (filtered.Count == 0) return;
            toFetch = filtered.ToArray();
        }

        if (!_prefetchSemaphore.Wait(0))
        {
            // Couldn't get a worker slot — undo the in-flight reservations
            // so a later call can re-issue. Without this the handles would
            // stay marked in-flight forever, suppressing all future
            // prefetches for them.
            lock (_lock)
            {
                for (int i = 0; i < toFetch.Length; i++)
                    _inFlightPrefetches.Remove(toFetch[i]);
            }
            return;
        }

        // Capture pool reference outside the worker so a concurrent
        // Configure swapping pools doesn't change which pool we operate
        // on mid-flight (handle would belong to the old pool).
        var capturedPool = poolRef;
        System.Threading.ThreadPool.UnsafeQueueUserWorkItem(_ =>
        {
            try
            {
                for (int i = 0; i < toFetch.Length; i++)
                {
                    try { capturedPool.WarmForPrefetch(toFetch[i]); }
                    catch (InvalidOperationException) { /* per-handle "unknown" — keep going */ }
                    catch (System.IO.IOException) { /* per-handle disk error */ }
                    catch (UnauthorizedAccessException) { /* per-handle permissions */ }
                }
            }
            catch (ObjectDisposedException) { /* pool disposed mid-batch */ }
            finally
            {
                lock (_lock)
                {
                    for (int i = 0; i < toFetch.Length; i++)
                        _inFlightPrefetches.Remove(toFetch[i]);
                }
                _prefetchSemaphore.Release();
            }
        }, state: null);
    }

    /// <summary>
    /// Returns true when this weight's bytes are currently resident in
    /// the streaming pool (no disk read needed on next
    /// <see cref="Materialize{T}"/>). Used by
    /// <c>NeuralNetworkBase.Backpropagate</c> to skip unnecessary
    /// materialize calls during the forward→backward LRU bridge — after
    /// forward, layers are at LRU head and backward starts there.
    /// Returns false for non-Streaming or unregistered tensors.
    /// </summary>
    public static bool IsResidentInPool<T>(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (weight.Lifetime != WeightLifetime.Streaming) return false;
        if (weight.StreamingPoolHandle < 0) return false;
        lock (_lock)
        {
            return _streamingPool?.IsResident(weight.StreamingPoolHandle) ?? false;
        }
    }

    /// <summary>
    /// The bf16 bytes (2 per element, little-endian, logical layout) of a weight whose streaming store is bf16, read from
    /// the pool without materializing its fp32 view; null for any other weight. A device that keeps the weight in bf16
    /// uploads these once.
    /// </summary>
    internal static byte[]? TryReadBf16Store<T>(Tensor<T> weight)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (weight.Lifetime != WeightLifetime.Streaming || weight.StreamingPoolHandle < 0
            || weight.StreamingStoreEncoding != StreamingEncoding.Bf16) return null;
        StreamingTensorPool? pool;
        lock (_lock) { pool = _streamingPool; }
        if (pool is null) return null;
        var bytes = pool.RehydrateInto(weight.StreamingPoolHandle);
        if (bytes.Length != 2L * weight.Length)
            throw new InvalidOperationException(
                $"The bf16 store entry of a {weight.Length}-element weight holds {bytes.Length} bytes, not {2L * weight.Length}.");
        return bytes;
    }

    /// <summary>
    /// <see cref="TryReadBf16Store{T}"/> without the copy: the bf16 bytes go to <paramref name="reader"/> straight from
    /// the pool's resident buffer, valid only during the call. False (and <paramref name="reader"/> not called) for a
    /// weight whose streaming store is not bf16.
    /// </summary>
    internal static bool HasBf16Store<T>(Tensor<T> weight)
    {
        if (weight is null || weight.Lifetime != WeightLifetime.Streaming || weight.StreamingPoolHandle < 0
            || weight.StreamingStoreEncoding != StreamingEncoding.Bf16) return false;
        lock (_lock) return _streamingPool is not null;
    }

    /// <summary>
    /// The weight's bf16 store bytes by address, pinned in place for a device reader that copies straight from them (see
    /// <see cref="StreamingTensorPool.TryReadResidentPinned"/>). False, and <paramref name="reader"/> not called, for a
    /// weight whose streaming store is not bf16 or whose bytes are not resident.
    /// </summary>
    internal static bool TryReadBf16StorePinned<T>(Tensor<T> weight, object owner, Action<IntPtr> release,
        StreamingTensorPool.PinnedBytesReader reader)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (weight.Lifetime != WeightLifetime.Streaming || weight.StreamingPoolHandle < 0
            || weight.StreamingStoreEncoding != StreamingEncoding.Bf16) return false;
        StreamingTensorPool? pool;
        lock (_lock) { pool = _streamingPool; }
        if (pool is null) return false;
        long expected = 2L * weight.Length;
        return pool.TryReadResidentPinned(weight.StreamingPoolHandle, owner, release, (address, length) =>
        {
            if (length != expected)
                throw new InvalidOperationException(
                    $"The bf16 store entry of a {weight.Length}-element weight holds {length} bytes, not {expected}.");
            reader(address, length);
        });
    }

    internal static bool TryReadBf16Store<T>(Tensor<T> weight, StreamingTensorPool.ResidentBytesReader reader)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (reader is null) throw new ArgumentNullException(nameof(reader));
        if (weight.Lifetime != WeightLifetime.Streaming || weight.StreamingPoolHandle < 0
            || weight.StreamingStoreEncoding != StreamingEncoding.Bf16) return false;
        StreamingTensorPool? pool;
        lock (_lock) { pool = _streamingPool; }
        if (pool is null) return false;
        long expected = 2L * weight.Length;
        pool.ReadResident(weight.StreamingPoolHandle, bytes =>
        {
            if (bytes.Length != expected)
                throw new InvalidOperationException(
                    $"The bf16 store entry of a {weight.Length}-element weight holds {bytes.Length} bytes, not {expected}.");
            reader(bytes);
        });
        return true;
    }

    /// <summary>
    /// Issues a background read of <paramref name="weight"/>'s bytes from
    /// the streaming pool's backing store into the resident set. Returns
    /// immediately; the next <see cref="Materialize{T}"/> call should hit
    /// the resident set.
    /// </summary>
    /// <remarks>
    /// Called by <c>NeuralNetworkBase.Predict</c> for layer N+W while
    /// layer N is computing — overlap of disk I/O with compute is the
    /// primary perf win vs. PyTorch FSDP's synchronous all-gather. No-op
    /// if the tensor isn't <see cref="WeightLifetime.Streaming"/>.
    /// </remarks>
    public static void PrefetchAsync<T>(Tensor<T> weight) =>
        PrefetchAsyncCore(weight, completionSignal: null);

    /// <summary>
    /// Internal Task-returning overload of <see cref="PrefetchAsync{T}"/>
    /// for tests that need a deterministic signal of when the worker
    /// finishes (instead of polling <see cref="IsResidentInPool{T}"/>
    /// with a wall-clock budget that's flaky on CI agents). Returns a
    /// <see cref="System.Threading.Tasks.Task"/> that completes when
    /// the prefetch worker finishes (or transitions to a no-op via the
    /// dedup path or full-semaphore drop). Production callers should
    /// continue using the public <see cref="PrefetchAsync{T}"/> —
    /// fire-and-forget is the right shape on the hot path.
    /// </summary>
    internal static System.Threading.Tasks.Task PrefetchAsyncForTesting<T>(Tensor<T> weight)
    {
        var tcs = new System.Threading.Tasks.TaskCompletionSource<bool>(
            System.Threading.Tasks.TaskCreationOptions.RunContinuationsAsynchronously);
        PrefetchAsyncCore(weight, tcs);
        return tcs.Task;
    }

    private static void PrefetchAsyncCore<T>(
        Tensor<T> weight,
        System.Threading.Tasks.TaskCompletionSource<bool>? completionSignal)
    {
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (weight.Lifetime != WeightLifetime.Streaming) { completionSignal?.TrySetResult(true); return; }
        if (weight.StreamingPoolHandle < 0) { completionSignal?.TrySetResult(true); return; }

        long handle = weight.StreamingPoolHandle;

        // Dedup: skip already-resident or in-flight handles. Resident
        // → no work to do. In-flight → another worker is already doing
        // the same Rehydrate, so this call would just contend on the
        // pool's lock for nothing. Both checks are under the registry
        // lock so capturing the pool ref + the in-flight set + the
        // resident check happens atomically against a concurrent
        // Configure / sibling PrefetchAsync.
        StreamingTensorPool poolRef;
        lock (_lock)
        {
            poolRef = StreamingPoolUnlocked();
            if (poolRef.IsResident(handle))
            {
                completionSignal?.TrySetResult(true);
                return;
            }
            if (!_inFlightPrefetches.Add(handle))
            {
                // Another worker is already fetching this handle.
                // Don't queue a second one. From the test/caller
                // perspective, the work IS happening — we just don't
                // own the completion signal for it. Best we can do is
                // signal completion immediately (the in-flight worker
                // will resolve its own signal independently).
                completionSignal?.TrySetResult(true);
                return;
            }
        }

        // Bound prefetch worker concurrency to PrefetchMaxConcurrency
        // outstanding workers (default 8). Unbounded queueing could fill
        // the ThreadPool with workers all blocked on the pool's lock if
        // a caller spams PrefetchAsync; the semaphore caps the queue
        // depth. Default 8 is well above the typical W=2 schedule so
        // legitimate use never sees Wait(0) fail; pathological callers
        // see the prefetch dropped (next Materialize does the disk read).
        if (!_prefetchSemaphore.Wait(0))
        {
            // Couldn't get a worker slot — undo the in-flight reservation
            // so a later call can re-issue. Without this the handle
            // would stay marked in-flight forever, suppressing all
            // future prefetches.
            lock (_lock) _inFlightPrefetches.Remove(handle);
            completionSignal?.TrySetResult(true);
            return;
        }

        // Fire-and-forget on the threadpool. The captured pool ref
        // protects against a concurrent Configure swapping pools mid-
        // flight (handle would belong to the old pool if we re-read
        // _streamingPool inside the worker).
        // UnsafeQueueUserWorkItem skips ExecutionContext capture — any
        // AsyncLocal<T> values in the calling context are NOT preserved
        // into this worker. That's an intentional perf optimization for
        // the prefetch hot path; if telemetry / logging needs context,
        // capture it explicitly via the closure.
        var capturedPool = poolRef;
        System.Threading.ThreadPool.UnsafeQueueUserWorkItem(_ =>
        {
            try
            {
                capturedPool.WarmForPrefetch(handle);
            }
            catch (System.IO.IOException) { /* disk error mid-prefetch */ }
            catch (ObjectDisposedException) { /* pool disposed mid-prefetch */ }
            catch (InvalidOperationException) { /* handle unknown after Configure */ }
            catch (UnauthorizedAccessException) { /* permissions changed */ }
            // Don't catch OOM, ThreadAbort, AccessViolation — those are
            // process-level signals that swallowing would hide. Let them
            // surface as TaskScheduler.UnobservedTaskException.
            finally
            {
                lock (_lock) _inFlightPrefetches.Remove(handle);
                _prefetchSemaphore.Release();
                completionSignal?.TrySetResult(true);
            }
        }, state: null);
    }

    // Tracks handles with a prefetch worker in-flight. Dedups concurrent
    // PrefetchAsync calls on the same handle and prevents wasting
    // worker slots / pool-lock contention on duplicate work. All
    // mutations happen under _lock.
    private static readonly HashSet<long> _inFlightPrefetches = new();

    // Caps in-flight prefetch workers. 8 is well above typical W=2 schedule
    // so the semaphore is invisible to legitimate callers but bounds queue
    // depth under pathological load. See PrefetchAsync for rationale.
    private const int PrefetchMaxConcurrency = 8;
    private static readonly System.Threading.SemaphoreSlim _prefetchSemaphore =
        new(initialCount: PrefetchMaxConcurrency, maxCount: PrefetchMaxConcurrency);

    /// <summary>
    /// Blocks until every in-flight background prefetch worker (queued by
    /// <see cref="PrefetchAsync{T}"/> / <see cref="PrefetchAsyncMany{T}"/>) has
    /// finished, or <paramref name="timeoutMs"/> elapses; returns true iff the
    /// subsystem fully quiesced.
    /// <para>
    /// Each worker holds exactly one <see cref="_prefetchSemaphore"/> permit for
    /// its lifetime — acquired (<c>Wait(0)</c>) before it is queued, released in
    /// its <c>finally</c>. Acquiring ALL <see cref="PrefetchMaxConcurrency"/>
    /// permits therefore can only succeed once NO worker still holds one, i.e.
    /// the prefetch subsystem is idle; we then release them so the pool is usable
    /// again.
    /// </para>
    /// <para>
    /// MUST be called WITHOUT holding <see cref="_lock"/>: a worker's <c>finally</c>
    /// takes <c>_lock</c> (to remove its handle from <see cref="_inFlightPrefetches"/>)
    /// BEFORE releasing its permit, so holding the lock here would deadlock the
    /// drain against the very workers it is waiting for.
    /// </para>
    /// <para>
    /// <see cref="Reset"/> / <see cref="Configure"/> call this before tearing the
    /// pool down: a fire-and-forget worker that outlived its issuing forward must
    /// not be left paging bytes against a pool we are about to dispose — or, worse,
    /// against a SUCCESSOR pool that has reused the same handle id (the handle
    /// counter restarts when the pool is recreated). Under ThreadPool starvation a
    /// worker may not get a thread to release its permit in time; the timeout is the
    /// safety valve, and the worker's own ObjectDisposedException / InvalidOperationException
    /// guards keep the timed-out case from corrupting anything.
    /// </para>
    /// </summary>
    internal static bool DrainInFlightPrefetches(int timeoutMs = 5000)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        int acquired = 0;
        try
        {
            for (int i = 0; i < PrefetchMaxConcurrency; i++)
            {
                int remaining = timeoutMs - (int)sw.ElapsedMilliseconds;
                if (remaining < 0) remaining = 0;
                if (!_prefetchSemaphore.Wait(remaining))
                    return false; // timed out with at least one worker still outstanding
                acquired++;
            }
            return true;
        }
        finally
        {
            if (acquired > 0) _prefetchSemaphore.Release(acquired);
        }
    }

    /// <summary>
    /// Returns a snapshot of streaming-pool telemetry counters. Caller
    /// typically reads this at end of inference / training pass and
    /// surfaces it in <c>PredictionModelResult.StreamingReport</c>.
    /// When no pool has been lazily-allocated yet (no streaming
    /// registration has happened), returns a zeroed report seeded with
    /// the configured <see cref="GpuOffloadOptions.EnableCompression"/>
    /// flag so consumers can distinguish "compression-on-but-no-traffic"
    /// from "compression-off".
    /// </summary>
    public static StreamingPoolReport GetStreamingReport()
    {
        lock (_lock)
        {
            if (_streamingPool is not null)
                return _streamingPool.GetReport();
            // Seed the CompressionEnabled flag from current options so a
            // user who set EnableCompression=true but hasn't registered
            // anything yet sees the right surface in the report.
            // CompressionRatio defaults to 1.0 by virtue of the record
            // struct's normalization (zero-init reads as 1.0); we
            // omit it explicitly so future callers who construct
            // a default instance get the same well-defined behaviour.
            return new StreamingPoolReport
            {
                ResidentBytes = 0,
                ResidentBytesPeak = 0,
                RegisteredEntryCount = 0,
                DiskReadCount = 0,
                DiskReadBytes = 0,
                DiskWriteBytes = 0,
                EvictionCount = 0,
                CompressionRatio = 1.0,
                CompressionEnabled = _options.EnableCompression,
                PrefetchHitCount = 0,
                PrefetchMissCount = 0,
                PrefetchIssueCount = 0,
            };
        }
    }

    /// <summary>
    /// Forcibly drops all configured backends + flushes pool, regardless
    /// of whether tensors are still registered. After Reset, any tensor
    /// with <see cref="Tensor{T}.StreamingPoolHandle"/> &gt;= 0 from the
    /// previous pool is orphaned — Materialize on those will throw.
    /// </summary>
    /// <remarks>
    /// Test path. Production callers should prefer <see cref="UnregisterWeight{T}"/>
    /// on each live tensor and let Configure handle the swap (which has
    /// a guard against the orphan-handle scenario). The doc on
    /// <see cref="Configure"/> spells out the difference.
    /// </remarks>
    public static void Reset()
    {
        // Quiesce background prefetch workers BEFORE taking _lock + disposing the
        // pool. A fire-and-forget worker still paging bytes would otherwise touch
        // the pool we are about to dispose AND race the NEXT pool's reused handle
        // ids (the handle counter restarts on pool re-creation), corrupting the
        // successor's resident set. Draining OUTSIDE the lock is mandatory — a
        // worker's finally takes _lock before releasing its permit, so draining
        // under _lock would deadlock. Best-effort: on ThreadPool starvation the
        // drain times out and we proceed; the worker's own disposed-pool guards
        // keep that safe.
        DrainInFlightPrefetches();
        lock (_lock)
        {
            foreach (OffloadRegistration registration in _offloadRegistrations.Values)
            {
                // A live owner keeps its values: pending device results come back to its array, and it forgets the
                // buffer so no later read touches freed memory.
                bool live = registration.Owner.TryGetTarget(out IStreamingDroppable? owner);
                if (live && owner is not null)
                {
                    // Reset frees every allocation regardless, so results that cannot be copied back are marked lost
                    // rather than left to read as current: a later host read of that tensor throws. Any other failure
                    // (a device sync error) still marks them before it propagates.
                    bool preserved = false;
                    try
                    {
                        owner.PreserveOffloadedResults();
                        preserved = true;
                    }
                    catch (InvalidOperationException error)
                    {
                        TraceOffloadCleanupFailure(error);
                    }
                    finally
                    {
                        if (!preserved) owner.ReleaseUnpreservedOffloadResults();
                    }
                }
                try { registration.Allocator.Free(registration.Handle); }
                catch (Exception error)
                {
                    TraceOffloadCleanupFailure(error);
                }
                if (live && owner is not null) owner.DetachOffload();
            }
            _offloadRegistrations.Clear();
            _nextOffloadRegistrationHandle = 0;
            _streamingPool?.Dispose();
            _streamingPool = null;
            // #1715: dispose the param-IO mmap store (deletes its backing file). Weights still aliasing
            // its slices keep their own MAP_SHARED view alive (the alias owns an independent mapping), so
            // disposing the store here only releases the registry's handle, not the live aliases' mappings.
            _paramIoStore?.Dispose();
            _paramIoStore = null;
            _offloadAllocator?.Dispose();
            _offloadAllocator = null;
            _ownerByHandle.Clear();
            // #1715: reset the materialized-owner tracker with the pool.
            _materializedLru.Clear();
            _materializedNode.Clear();
            _materializedBytes.Clear();
            _materializedActiveUses.Clear();
            _materializedResidentBytes = 0;
            // Drop any straggler in-flight markers (a worker that timed out the
            // drain above). Leaving them would suppress the NEXT pool's prefetch
            // of a reused handle id (dedup sees it as "already in-flight").
            _inFlightPrefetches.Clear();
            _options = new GpuOffloadOptions();
            StreamingRestoreBuffers.Clear();
            // CodeRabbit #604: clear the training-mode hint too. Otherwise a
            // prior `false` (set by the last model's SetTrainingMode) persists
            // process-wide and silently biases StreamingStoreDtype.Auto toward
            // bf16 on the next model that hasn't yet called SetTrainingMode —
            // the policy is documented as "training or unknown → full
            // precision", so the safe-unknown state has to mean null here.
            _streamingTrainingMode = null;
            _registrationsSinceSweep = 0;
        }
    }

    private static void TraceOffloadCleanupFailure(Exception error)
    {
        try
        {
            System.Diagnostics.Trace.TraceWarning($"Failed to release an offload allocation: {error.Message}");
        }
        catch (Exception)
        {
            // Trace listeners are user-supplied. A secondary diagnostic failure
            // must not interrupt reclamation of the remaining allocations.
        }
    }

    /// <summary>
    /// #714: number of Streaming registrations between opportunistic dead-owner sweeps in
    /// <see cref="RegisterWeight{T}"/>. Bounds orphaned-entry accumulation during a long run
    /// (sequential model creation) without paying an O(n) sweep on every single registration.
    /// </summary>
    private const int DeadOwnerSweepInterval = 128;
    private static int _registrationsSinceSweep;

    /// <summary>
    /// Reclaims streaming-pool entries whose owning tensor was garbage-collected WITHOUT an explicit
    /// <see cref="UnregisterWeight{T}"/> (#714). A GC'd owner otherwise leaves its serialized bytes
    /// pinned in the pool forever, so <see cref="StreamingTensorPool.RegisteredEntryCount"/> climbs
    /// across sequentially-created-then-dropped models (test shards, long training/inference loops)
    /// until a later <see cref="Configure"/> throws "existing streaming pool has N registered entries"
    /// or the host OOMs. Call this when owners are expected to have been collected — e.g. on a
    /// memory-pressure signal, between iterations of a long sequential-model loop, or between test
    /// cases. Reclamation is driven off the owners' weak references, so an entry is only released once
    /// the runtime has actually collected its owner; this method does NOT force a garbage collection,
    /// and callers generally should NOT either — forcing a full <c>GC.Collect()</c> is harmful to
    /// latency/throughput outside controlled scenarios such as tests. Note the common paths already
    /// self-heal without any explicit call: <see cref="RegisterWeight{T}"/> sweeps amortized and
    /// <see cref="Configure"/> sweeps before its guard. Only genuinely-dead owners (weak reference
    /// collected) are reclaimed; a live weight is never touched. Returns the number of entries reclaimed.
    /// </summary>
    public static int PruneDeadEntries()
    {
        lock (_lock)
        {
            return PruneDeadOwnersUnlocked();
        }
    }

    /// <summary>
    /// Sweeps <see cref="_ownerByHandle"/> for owners whose weak reference has been collected and
    /// releases each such handle's pool entry + materialized-tracking state — the exact cleanup
    /// <see cref="UnregisterWeight{T}"/> performs, but for tensors that were GC'd without calling it.
    /// MUST be called under <see cref="_lock"/>.
    /// <para>
    /// This is an O(n) scan over the owner map (n = registered-weight count), so it is invoked only on
    /// low-frequency / already-locked paths: <see cref="Configure"/> (per-model, rare) and an amortized
    /// 1-in-<see cref="DeadOwnerSweepInterval"/> tick inside <see cref="RegisterWeight{T}"/> (which
    /// already holds <see cref="_lock"/> for the whole registration). The scan body is a cheap weak
    /// <c>TryGetTarget</c>; the dead list is allocated lazily and only when dead owners exist (the
    /// steady-state case allocates nothing). The reclamation loop stays UNDER the lock deliberately —
    /// <see cref="Configure"/>/<see cref="Reset"/> can dispose or swap <see cref="_streamingPool"/>
    /// while holding <see cref="_lock"/>, so dropping the lock to call <c>Unregister</c> would race a
    /// pool swap and free handles against the wrong (or disposed) pool. Returns entries reclaimed.
    /// </para>
    /// </summary>
    private static int PruneDeadOwnersUnlocked()
    {
        if (_streamingPool is null || _ownerByHandle.Count == 0) return 0;

        List<long>? dead = null;
        foreach (var kvp in _ownerByHandle)
        {
            // A collected weak target means the owning tensor is gone and can never be Materialized or
            // Unregistered again, so its pool bytes are unreachable and safe to release.
            if (!kvp.Value.TryGetTarget(out _))
                (dead ??= new List<long>()).Add(kvp.Key);
        }
        if (dead is null) return 0;

        foreach (long handle in dead)
        {
            _streamingPool.Unregister(handle);
            _ownerByHandle.Remove(handle);
            UntrackMaterializedOwner(handle);
        }
        return dead.Count;
    }

    /// <summary>
    /// Drops the resident in-memory <c>_data</c> of every tensor the streaming
    /// pool has paged out since the last drain (see
    /// <see cref="StreamingTensorPool.DrainEvictedHandles"/>). This is the
    /// symmetric half of transparent auto-rehydrate
    /// (<c>TensorBase&lt;T&gt;.EnsureMaterialized</c>): the pool frees its own
    /// byte[] snapshot on eviction, and this frees the owning tensor's GC-heap
    /// copy, so a forward pass that touches weight after weight keeps only a
    /// bounded resident set (≈ budget) instead of accumulating every weight it
    /// has read. Called at the end of each <see cref="Materialize{T}"/> page-in;
    /// evictions from any source (Register, prefetch) are reconciled at the next
    /// Materialize.
    /// <para>
    /// Each owner is released under <see cref="_lock"/>: the check that no scope is using it and its
    /// <c>TryWriteBackAndDropForStreaming(wait: false)</c> run without the lock released in between. That call only
    /// tries the owner's streaming transition gate (<c>Monitor.TryEnter</c>), and may re-encode the resident data
    /// into the pool, which takes the pool lock and can evict, writing to the backing store. The lock order is
    /// therefore the registry's <see cref="_lock"/>, then the owner's gate, then the pool's lock: code holding an
    /// owner's gate must not take the registry lock, and the pool must not call back into the registry while it
    /// holds its own. A soft drop (<c>throwOnSharedRefcount: false</c>) still leaves a weight resident when its
    /// storage is shared, the training-tape case.
    /// </para>
    /// </summary>
    private static void DrainOwnerDropsAfterEviction()
    {
        StreamingTensorPool? pool;
        lock (_lock) { pool = _streamingPool; }
        if (pool is null) return;

        long[] evicted = pool.DrainEvictedHandles();
        if (evicted.Length == 0) return;

        foreach (long handle in evicted)
        {
            lock (_lock)
            {
                if (!_ownerByHandle.TryGetValue(handle, out var weak)) continue;
                if (!weak.TryGetTarget(out var owner))
                {
                    // Tensor was GC'd without UnregisterWeight — prune the dead
                    // entry; there's no resident copy left to drop.
                    _ownerByHandle.Remove(handle);
                    continue;
                }

                // Only drop if the owner still maps to THIS handle (a re-registered tensor could have a new handle),
                // and never while a MaterializeScope holds it: that caller is reading and may be updating the
                // resident copy, and a drop here would persist the values from before its update and then discard
                // the array holding the update. The scope's own release writes back and drops it instead. The
                // check and the drop happen under _lock, which is what a scope takes to enter, so none can start in
                // between; the owner's gate is therefore only tried, and a busy owner is already being released.
                if (owner.StreamingPoolHandle != handle || IsMaterializedOwnerActiveUnlocked(handle)) continue;

                // #1715: the pool just paged out this handle's snapshot taken at register time. If the
                // owner MUTATED its resident copy since (a GetParameters round-trip / optimizer step),
                // that snapshot is stale — write the owner's CURRENT bytes back BEFORE dropping so a
                // later Materialize rehydrates the mutation, not the stale value. A quantized owner is
                // immutable, so its registered snapshot remains authoritative. A native/lossless owner is
                // dropped only after exact write-back succeeds. Never convert a persistence failure into
                // silent parameter loss.
                StreamingReleaseOutcome outcome;
                try { outcome = owner.TryWriteBackAndDropForStreaming(wait: false); }
                catch { continue; /* write-back failed or not droppable (view/non-contiguous) — leave resident */ }
                if (outcome == StreamingReleaseOutcome.Released) UntrackMaterializedOwner(handle);
            }
        }
    }
}
