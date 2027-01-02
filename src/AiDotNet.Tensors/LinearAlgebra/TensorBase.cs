using System;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// Non-generic view of a streaming-registered weight tensor that lets
/// <see cref="WeightRegistry"/> drop a tensor's resident in-memory data
/// without knowing its element type <c>T</c>. The registry tracks the owning
/// tensor by streaming-pool handle (a weak reference to this interface) so it
/// can drop the GC-heap copy when the pool pages the handle's bytes out —
/// the symmetric half of transparent auto-rehydrate (see
/// <see cref="TensorBase{T}"/>'s EnsureMaterialized). Implemented by
/// <see cref="TensorBase{T}"/>.
/// </summary>
internal interface IStreamingDroppable
{
    /// <summary>The streaming-pool handle this tensor's bytes live under, or
    /// -1 when not registered.</summary>
    long StreamingPoolHandle { get; }

    /// <summary>Whether the pool encoding is an immutable quantized inference format whose
    /// registered snapshot remains authoritative without write-back.</summary>
    bool StreamingStoreIsReadOnly { get; }

    /// <summary>Drops this tensor's resident in-memory data (the streaming
    /// pool keeps the canonical copy). Returns <c>false</c> without dropping
    /// when the storage is still shared (refcount &gt; 1) — e.g. an autodiff
    /// tape capture during training — leaving the data resident for the peer.</summary>
    bool TryDropStorageForStreaming(bool throwOnSharedRefcount);

    /// <summary>Re-serializes this tensor's CURRENT resident data into its streaming-pool entry
    /// under the same handle, so a later drop + rehydrate returns the current (possibly mutated)
    /// values rather than the stale snapshot taken at register time (#1715). Returns <c>false</c>
    /// (no-op) when the weight isn't resident or its encoding is not writable. Native and lossless
    /// stores are writable; quantized inference stores are rejected before mutation. Call BEFORE
    /// dropping a mutated streaming weight so the mutation is not lost.</summary>
    bool TryWriteBackResidentForStreaming();

    /// <summary>Writes back (for a writable store) and drops this tensor's resident data as one step that no other
    /// write-back or drop of the same tensor can interleave with. <paramref name="wait"/> false returns
    /// <see cref="StreamingReleaseOutcome.Busy"/> instead of blocking, for callers holding the registry lock.</summary>
    StreamingReleaseOutcome TryWriteBackAndDropForStreaming(bool wait);

    /// <summary>Promotes a quantized inference snapshot to an exact writable streaming
    /// encoding before a model enters training. Implemented on the closed generic owner so
    /// the non-generic registry can migrate mixed element types one tensor at a time.</summary>
    void PromoteStreamingStoreForTraining();

    /// <summary>Copies device results still pending in this tensor's pinned offload buffer into its managed array, so
    /// freeing the buffer cannot lose them. Call before the offload allocation is freed.</summary>
    void PreserveOffloadedResults();

    /// <summary>Forgets this tensor's offload allocation after the registry freed it, so nothing reads the freed
    /// buffer: the managed array is the copy from then on.</summary>
    void DetachOffload();

    /// <summary>For a free that must go ahead although <see cref="PreserveOffloadedResults"/> could not copy the
    /// device results back: marks the host copy released, so a later host read throws instead of returning values
    /// older than the device's. Does nothing when no device results were pending.</summary>
    void ReleaseUnpreservedOffloadResults();
}

/// <summary>What <see cref="IStreamingDroppable.TryWriteBackAndDropForStreaming"/> did.</summary>
internal enum StreamingReleaseOutcome
{
    /// <summary>The current values were persisted (when writable) and the resident data dropped.</summary>
    Released,
    /// <summary>Another caller had already dropped the resident data; nothing remained to release.</summary>
    AlreadyReleased,
    /// <summary>The write-back failed or the storage is shared, so the data stays resident for a later retry.</summary>
    Retained,
    /// <summary>Another write-back or drop of this tensor was in progress and the caller chose not to wait.</summary>
    Busy
}

/// <summary>
/// Represents a base class for multi-dimensional arrays of numeric values used in machine learning and AI computations.
/// </summary>
/// <typeparam name="T">The numeric type of the tensor elements (e.g., float, double, int).</typeparam>
public abstract class TensorBase<T> : IDisposable, IStreamingDroppable, ITensorStorageLeaseSource, IBackingArraySource, ISignatureTensor,
    Engines.DirectGpu.IDeviceBufferView
{
    Type ISignatureTensor.ElementType => typeof(T);
    int[] ISignatureTensor.SignatureShape => _shape;
    int[] ISignatureTensor.SignatureStrides => _strides;
    int ISignatureTensor.SignatureOffset => _storageOffset;
    bool ISignatureTensor.SignatureIsContiguous => IsContiguous;
    object ISignatureTensor.SignatureStorageIdentity => _storage;

    void ISignatureTensor.CopyLeafFrom(ISignatureTensor source)
    {
        if (source is not TensorBase<T> typed)
            throw new ArgumentException($"A {typeof(T).Name} leaf cannot be rebound from a {source.ElementType.Name} tensor.", nameof(source));
        if (typed.Length != Length)
            throw new ArgumentException($"Leaf length {Length} cannot be rebound from a tensor of length {typed.Length}.", nameof(source));
        typed.AsSpan().CopyTo(AsWritableSpan());
        IncrementVersion();
    }

    private bool _disposed;

    /// <summary>
    /// Reports whether this wrapper has released its storage reference. Used by the tensor arena to
    /// avoid reissuing a disposed wrapper after a reset.
    /// </summary>
    internal bool IsDisposed => _disposed;
    // ================================================================
    // Core storage and metadata
    // ================================================================

    /// <summary>
    /// Shared storage for tensor data. Multiple views can reference the same storage.
    /// </summary>
    /// <remarks>
    /// Was <c>readonly</c> historically. The <see langword="readonly"/> was removed to
    /// support <see cref="RebindStorageFrom"/>, which is the ONLY path that should
    /// reassign this field. Under all other circumstances this field is effectively
    /// readonly — the rebind operation is narrow (plan stitching per issue #170 and
    /// memory-planning buffer reuse per issue #182) and intentionally bypasses the
    /// usual "views share storage, storage itself is immutable" invariant.
    /// </remarks>
    internal TensorStorage<T> _storage;

    /// <summary>
    /// Reference identity of the backing storage. Views expose the same identity even though
    /// they are distinct tensor objects, allowing lifetime planners to reason about aliases.
    /// </summary>
    internal object StorageIdentity => _storage;

    object ITensorStorageLeaseSource.StorageIdentity => _storage;

    TensorStorageLease ITensorStorageLeaseSource.AcquireStorageLease()
    {
        // RebindStorageFrom can replace _storage. Acquire the exact storage observed by this
        // attempt; if a concurrent rebind released it first, retry against the newly published
        // storage rather than retaining an obsolete, already-dead allocation.
        while (true)
        {
            var storage = _storage;
            try
            {
                return new TensorStorageLease<T>(storage);
            }
            catch (ObjectDisposedException) when (!ReferenceEquals(storage, _storage))
            {
            }
        }
    }

    // Registered with the engine as a weight, bias, normalization parameter or embedding: a backward pass that names no
    // sources tells trained tensors from constants by it.
    internal bool _isTrainedParameter;

    void ITensorStorageLeaseSource.SetTapePinned(bool pinned)
        => _pinnedByTape = pinned;

    /// <summary>
    /// Direct reference to underlying Vector for backward compatibility with existing engine code.
    /// All new code should prefer _storage methods.
    /// </summary>
    /// <remarks>
    /// Was <c>readonly</c> historically — see <see cref="_storage"/>'s remarks for why
    /// the modifier was dropped. Same narrow intent: only <see cref="RebindStorageFrom"/>
    /// should ever reassign this field.
    /// </remarks>
    protected Vector<T> _data;

    /// <summary>
    /// Internal accessor for the backing vector. Used by DirectGpuTensorEngine to check
    /// activation cache without triggering CPU materialization.
    /// </summary>
    /// <summary>
    /// True while this tensor's host array is not allocated yet (GPU-resident or deferred host storage): the first host
    /// access allocates it. Reads no data and realizes nothing.
    /// </summary>
    internal bool HasDeferredHostStorage => _data.IsLazyAllocated;

    internal Vector<T> DataVector
    {
        get
        {
            // DataVector is intentionally available to trusted engine code, but the returned
            // Vector is mutable. Attach the tensor owner's guard before exposing it so a direct
            // AsWritableSpan/indexer/in-place call cannot bypass streaming or COW safety.
            _data.SetBeforeWriteGuard(this);
            // A traced value not yet computed: the raw vector would be uninitialized memory. Realize it as every
            // other host read does (and, in an inference trace, record that the forward escaped the graph).
            RealizeHostRead();
            return _data;
        }
    }

    /// <summary>
    /// Returns the CPU backing array solely for cache identity and deferred-materialization state
    /// checks. Unlike <see cref="DataVector"/>, this owner-mediated path does not advertise mutable
    /// vector access; callers must treat the returned array as read-only.
    /// </summary>
    internal T[]? GetBackingArrayForCacheLookupUnsafe()
        => _data.GetBackingArrayIdentity();   // identity for cache lookups; does not escape the array

    bool IBackingArraySource.TryGetBackingArray(out Array? array)
    {
        array = null;
        if (LazySource is ILazyNode node && !node.IsRealized) return false;
        // Any offset: a slice of an arena slab is a use of the whole slab, and GetBackingArrayIdentity names only
        // arrays that start at the tensor's first element, so the recycler would hand back a slab a slice still reads.
        array = _data.TryGetBackingArrayIdentity(out var backing, out _) ? backing : null;
        return true;
    }

    /// <summary>
    /// Per-tensor state almost no tensor sets: the streaming and GPU-offload bookkeeping, a partial view's own device
    /// copy, and the uniform-fill marker. Allocated on the first non-default write, so an ordinary tensor carries one
    /// null reference instead of these fields. Every tensor an op returns pays its object size in allocation and GC
    /// work, so the size is on the hot path of every op.
    /// </summary>
    private sealed class ColdState
    {
        internal StreamingInt8Weight? StreamingInt8;
        internal StreamingInt4Weight? StreamingInt4;
        internal IDisposable? StreamingMmapOwner;
        internal object? StreamingTransitionGate;
        internal long StreamingPoolHandle = -1;
        internal long StreamingReservedBytes;
        internal bool StreamingDropDeferred;
        internal byte StreamingStoreEncoding;
        internal IntPtr OffloadDevicePointer;
        internal IntPtr OffloadHostPointer;
        internal object? OffloadOpaqueHandle;
        internal long OffloadByteCount;
        internal long OffloadRegistryHandle = -1;
        internal double? UniformFillValue;
        internal Engines.DirectGpu.IGpuBuffer? ViewGpuBuffer;
        // The view buffer is its parent storage's shared buffer (whole storage, storage order), not a copy of the view.
        internal bool ViewGpuBufferIsStorageOrder;
        internal Engines.DirectGpu.IDirectGpuBackend? ViewGpuBackend;
        internal int ViewGpuBufferVersion = -1;
        internal bool ViewGpuBufferIsSplitComplex;
        internal bool ViewGpuBufferContainsRawInt32;
        internal bool ViewGpuBufferContainsRawInt64;
    }

    private ColdState? _cold;

    /// <summary>The cold state, created on first use (racing creators agree on one instance).</summary>
    private ColdState Cold()
    {
        var cold = System.Threading.Volatile.Read(ref _cold);
        if (cold is not null) return cold;
        var created = new ColdState();
        return System.Threading.Interlocked.CompareExchange(ref _cold, created, null) ?? created;
    }

    /// <summary>
    /// The no-upcast resident form of a streaming int8 weight (int8 + per-row scales). Non-null
    /// only between materializing an int8-stored weight for inference and dropping it. The engine
    /// matmul fast path reads this directly (feeds the int8 GEMM, no dequant); any fp32 access
    /// lazily dequantizes it into <see cref="_data"/> via <see cref="EnsureMaterialized"/>. Null
    /// for every normal tensor → the matmul/ensure hooks are a single null-check for them.
    /// </summary>
    internal StreamingInt8Weight? StreamingInt8
    {
        get => _cold?.StreamingInt8;
        private set { if (value is null && _cold is null) return; Cold().StreamingInt8 = value; }
    }

    /// <summary>No-upcast int4 group-quant form, attached for int4-stored streaming weights in
    /// inference (see <see cref="AttachStreamingInt4"/>); null otherwise.</summary>
    internal StreamingInt4Weight? StreamingInt4
    {
        get => _cold?.StreamingInt4;
        private set { if (value is null && _cold is null) return; Cold().StreamingInt4 = value; }
    }

    /// <summary>
    /// Installs <paramref name="encoded"/> (a per-row int8 streaming buffer) as this tensor's
    /// no-upcast quantized form: parses the int8 weight + per-row scales and leaves
    /// <see cref="_data"/> empty (the fp32 view is produced lazily on first non-matmul access).
    /// Used by <c>WeightRegistry.Materialize</c> for int8-stored weights in inference.
    /// </summary>
    internal void AttachStreamingInt8(ReadOnlySpan<byte> encoded)
    {
        int rows = StreamingStoreCodec.Int8RowsOf(encoded);
        var scales = StreamingStoreCodec.Int8ScalesOf(encoded);
        var data = StreamingStoreCodec.Int8DataOf(encoded, Length);
        int k = rows > 0 ? Length / rows : Length;
        // For a 2-D Linear weight the stored int8 IS [out,in] = [rows,k] = Wᵀ (kernel-ready);
        // it's the transpose of the logical [in,out], which the fp32 fallback must undo.
        StreamingInt8 = new StreamingInt8Weight(data, scales, rows, k, transposedFromLogical: Int8StoreTransposed);
    }

    /// <summary>
    /// Returns this weight's no-upcast int8 form for the matmul fast path, materializing it as
    /// int8 (NOT fp32) if it's an eligible streaming int8 weight that's currently paged out.
    /// Returns null for every other tensor (non-streaming, non-int8, training, or already fp32) —
    /// so the engine's int8 routing hook is a single null check for the common case. Unlike
    /// <see cref="EnsureMaterialized"/>, this never dequantizes to fp32.
    /// </summary>
    internal StreamingInt8Weight? GetMaterializedStreamingInt8()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (StreamingInt8 is not null) return StreamingInt8;
        if (Lifetime == WeightLifetime.Streaming
            && StreamingPoolHandle >= 0
            && _data.Length != Length
            && StreamingStoreEncoding == StreamingEncoding.Int8
            && this is Tensor<T> w)
        {
            // Materialize attaches the int8 form in inference (leaves _data empty); in training
            // it decodes to fp32 instead and StreamingInt8 stays null → we return null below.
            WeightRegistry.Materialize(w);
            return StreamingInt8;
        }
        return null;
    }

    /// <summary>
    /// Lazily dequantizes the attached int8 weight into <see cref="_data"/> (fp32/fp64) — the
    /// fallback when a non-matmul path needs a materialized span/indexer on a no-upcast int8
    /// weight. Clears <see cref="StreamingInt8"/> afterwards (the fp32 copy is now canonical).
    /// </summary>
    [MethodImpl(Hot)]
    private void DequantizeStreamingInt8()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var q = StreamingInt8;
        if (q is null) return;
        Vector<T> fresh;
        if (typeof(T) == typeof(float))
        {
            var arr = new float[Length];
            for (int r = 0; r < q.Rows; r++)
            {
                float s = q.Scales[r];
                int baseI = r * q.K;
                for (int j = 0; j < q.K; j++) arr[baseI + j] = q.Data[baseI + j] * s;
            }
            // arr is [out,in]; transpose to the logical [in,out] if the store transposed it.
            if (q.TransposedFromLogical) arr = TransposeRowMajorBack(arr, _shape[0], _shape[1]);
            fresh = Vector<T>.WrapMemory((T[])(object)arr);
        }
        else if (typeof(T) == typeof(double))
        {
            var arr = new double[Length];
            for (int r = 0; r < q.Rows; r++)
            {
                double s = q.Scales[r];
                int baseI = r * q.K;
                for (int j = 0; j < q.K; j++) arr[baseI + j] = q.Data[baseI + j] * s;
            }
            if (q.TransposedFromLogical) arr = TransposeRowMajorBack(arr, _shape[0], _shape[1]);
            fresh = Vector<T>.WrapMemory((T[])(object)arr);
        }
        else
        {
            throw new NotSupportedException($"int8 streaming weight dequant supports float/double, not {typeof(T).Name}.");
        }
        StreamingInt8 = null;
        var old = _storage;
        _data = fresh;
        _storage = new TensorStorage<T>(_data);
        InvalidateGpuBindingAfterStorageReplacement();
        old.Release();
    }

    /// <summary>
    /// Attaches the int4 group-quant form (parses the encoded buffer into a
    /// <see cref="StreamingInt4Weight"/>, leaving <see cref="_data"/> empty). For a 2-D Linear
    /// weight the stored int4 IS [out,in] = [Rows,K] (kernel-ready, the transpose of the logical
    /// [in,out]). Used by <c>WeightRegistry.Materialize</c> for int4-stored weights in inference.
    /// </summary>
    internal void AttachStreamingInt4(ReadOnlySpan<byte> encoded)
    {
        int groupSize = StreamingStoreCodec.Int4GroupSizeOf(encoded);
        var scales = StreamingStoreCodec.Int4ScalesOf(encoded);
        var data = StreamingStoreCodec.Int4DataOf(encoded, Length);
        int rows = Int8QuantRows; // shape-derived (2-D → out channels); same convention as int8
        int k = rows > 0 ? Length / rows : Length;
        StreamingInt4 = new StreamingInt4Weight(data, scales, groupSize, rows, k, transposedFromLogical: Int8StoreTransposed);
    }

    /// <summary>
    /// Returns this weight's no-upcast int4 form for the matmul fast path, materializing it as
    /// int4 (NOT fp32) if it's an eligible streaming int4 weight that's currently paged out.
    /// Returns null for every other tensor — so the engine's int4 routing hook is a single null
    /// check. Unlike <see cref="EnsureMaterialized"/>, this never dequantizes to fp32.
    /// </summary>
    internal StreamingInt4Weight? GetMaterializedStreamingInt4()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (StreamingInt4 is not null) return StreamingInt4;
        if (Lifetime == WeightLifetime.Streaming
            && StreamingPoolHandle >= 0
            && _data.Length != Length
            && StreamingStoreEncoding == StreamingEncoding.Int4
            && this is Tensor<T> w)
        {
            WeightRegistry.Materialize(w);
            return StreamingInt4;
        }
        return null;
    }

    /// <summary>
    /// Lazily dequantizes the attached int4 weight into <see cref="_data"/> — the fallback when a
    /// non-matmul path needs a materialized span/indexer on a no-upcast int4 weight. Clears
    /// <see cref="StreamingInt4"/> afterwards (the fp copy is now canonical).
    /// </summary>
    [MethodImpl(Hot)]
    private void DequantizeStreamingInt4()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var q = StreamingInt4;
        if (q is null) return;
        Vector<T> fresh;
        if (typeof(T) == typeof(float))
        {
            var arr = new float[Length];
            for (int i = 0; i < Length; i++) arr[i] = q.Data[i] * q.GroupScales[i / q.GroupSize];
            if (q.TransposedFromLogical) arr = TransposeRowMajorBack(arr, _shape[0], _shape[1]);
            fresh = Vector<T>.WrapMemory((T[])(object)arr);
        }
        else if (typeof(T) == typeof(double))
        {
            var arr = new double[Length];
            for (int i = 0; i < Length; i++) arr[i] = q.Data[i] * (double)q.GroupScales[i / q.GroupSize];
            if (q.TransposedFromLogical) arr = TransposeRowMajorBack(arr, _shape[0], _shape[1]);
            fresh = Vector<T>.WrapMemory((T[])(object)arr);
        }
        else
        {
            throw new NotSupportedException($"int4 streaming weight dequant supports float/double, not {typeof(T).Name}.");
        }
        StreamingInt4 = null;
        var old = _storage;
        _data = fresh;
        _storage = new TensorStorage<T>(_data);
        InvalidateGpuBindingAfterStorageReplacement();
        old.Release();
    }

    // Inverse of the store transpose: takes the stored [cols, rows] (= [out, in]) buffer and
    // produces the logical [rows, cols] (= [in, out]). dst[i*cols+j] = src[j*rows+i].
    [MethodImpl(Hot)]
    private static float[] TransposeRowMajorBack(float[] storedTransposed, int rows, int cols)
    {
        var dst = new float[storedTransposed.Length];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                dst[i * cols + j] = storedTransposed[j * rows + i];
        return dst;
    }
    [MethodImpl(Hot)]
    private static double[] TransposeRowMajorBack(double[] storedTransposed, int rows, int cols)
    {
        var dst = new double[storedTransposed.Length];
        for (int i = 0; i < rows; i++)
            for (int j = 0; j < cols; j++)
                dst[i * cols + j] = storedTransposed[j * rows + i];
        return dst;
    }

    /// <summary>
    /// When this tensor's <see cref="_data"/> aliases a read-only memory-mapped slice of
    /// the streaming backing file (zero-copy materialization), this owns the mapping and
    /// must be disposed the instant the storage is replaced or dropped — otherwise the
    /// mapping (and its file handle) outlives the alias. Null for normal heap-backed
    /// storage. Disposed (and nulled) by <see cref="DisposeStreamingMmapOwner"/>, which
    /// every storage-swap path calls before installing the new <see cref="_data"/>.
    /// </summary>
    private IDisposable? _streamingMmapOwner
    {
        get => _cold?.StreamingMmapOwner;
        set { if (value is null && _cold is null) return; Cold().StreamingMmapOwner = value; }
    }

    /// <summary>
    /// Releases the zero-copy mmap mapping (if any) backing the current <see cref="_data"/>.
    /// Idempotent. MUST be called by any path that replaces or drops <see cref="_data"/>
    /// so a stale mapping never outlives the alias that read from it.
    /// </summary>
    private void DisposeStreamingMmapOwner()
    {
        var owner = _streamingMmapOwner;
        if (owner is null) return;
        _streamingMmapOwner = null;
        owner.Dispose();
    }

    /// <summary>
    /// Installs <paramref name="aliased"/> (which must wrap a read-only memory-mapped
    /// region owned by <paramref name="owner"/>) as this tensor's storage WITHOUT copying.
    /// Used by the streaming pool's zero-copy materialization path: instead of paging the
    /// weight's bytes into a fresh array, the tensor aliases the backing-file pages directly
    /// and the OS page cache manages residency. <paramref name="owner"/> is disposed when
    /// the storage is next dropped/replaced (see <see cref="DisposeStreamingMmapOwner"/>).
    ///
    /// <para>READ-ONLY: the mapping is read-only; the caller guarantees nothing writes to
    /// this tensor while aliased (inference / forward-read only). A write would fault.</para>
    /// </summary>
    internal void AliasStorageFromMmap(Vector<T> aliased, IDisposable owner, bool writable = false)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (aliased is null) throw new ArgumentNullException(nameof(aliased));
        if (owner is null) throw new ArgumentNullException(nameof(owner));
        if (!IsContiguous || _storageOffset != 0 || IsView)
            throw new InvalidOperationException(
                "Zero-copy streaming alias requires contiguous, non-view, zero-offset tensors.");

        // CodeRabbit PR #604: the mmap owner now lives at TensorStorage scope,
        // not on this individual tensor. That ties the mapping's lifetime to
        // the shared storage's refcount, so a view (Reshape / Transpose) or
        // a RebindStorageFrom target that outlives this tensor still keeps
        // the mapping alive until ITS release. The storage also gates write
        // paths (AsWritableSpan / AsMemory / GetDataArray) with a clear
        // InvalidOperationException instead of the write silently faulting
        // in the read-only mapped pages.
        DisposeStreamingMmapOwner(); // back-compat no-op once _streamingMmapOwner is null
        var oldStorage = _storage;
        _data = aliased;
        var newStorage = new TensorStorage<T>(_data);
        newStorage.AttachMmapOwner(owner, writable); // attach BEFORE making the storage visible to anyone else
        _storage = newStorage;
        InvalidateGpuBindingAfterStorageReplacement();
        oldStorage.Release();
    }

    /// <summary>True when this tensor's storage aliases a WRITABLE memory-mapped slice (#1715 param-IO):
    /// the mapped file is the canonical storage (mutations persist), so WeightRegistry must not
    /// re-materialize it from the pool nor drop it on ReleaseToPool.</summary>
    internal bool IsWritableMmapAliased => _storage.IsWritableMmapped;

    /// <summary>
    /// Physical memory layout of this tensor's data. Default
    /// <see cref="TensorLayout.Nchw"/> (standard row-major). The
    /// channel-packed variants (<see cref="TensorLayout.Nchwc8"/>,
    /// <see cref="TensorLayout.Nchwc16"/>) are produced by the engine's
    /// <c>ReorderToNchwc</c> primitive and consumed by the matching
    /// NCHWc op fast paths. The layout is advisory metadata — storage is
    /// still a flat <see cref="Vector{T}"/>; the layout field tells the
    /// dispatcher how to interpret the flat elements.
    /// </summary>
    public TensorLayout Layout { get; internal set; } = TensorLayout.Nchw;

    /// <summary>
    /// Rebinds this tensor's backing storage to alias <paramref name="source"/>'s storage.
    /// After a successful rebind, both tensors read from and write to the <i>same</i>
    /// underlying <see cref="Vector{T}"/> and <see cref="TensorStorage{T}"/> — no data
    /// copy, no new allocation. Narrow use cases:
    /// plan stitching (<see cref="AiDotNet.Tensors.Engines.Compilation.ICompiledPlan{T}.ThenAsync"/>
    /// needs the downstream plan's captured input to point at the upstream plan's
    /// captured output so execute-time operations see each other's results without
    /// going through a boundary memcpy), and memory-planning buffer reuse
    /// (issue #182 — intermediate activations whose live ranges don't overlap
    /// are aliased to a shared backing buffer to cut peak memory).
    /// </summary>
    /// <param name="source">The tensor whose storage this tensor should alias.</param>
    /// <exception cref="ArgumentNullException"><paramref name="source"/> is null.</exception>
    /// <exception cref="ArgumentException"><paramref name="source"/> has a different
    /// shape, is non-contiguous, or has a non-zero storage offset. Rebind is only
    /// well-defined when the two buffers are flat-equivalent.</exception>
    /// <remarks>
    /// <para>
    /// <b>Side effect — identity transfer.</b> After this call, mutating the data of
    /// either tensor is visible through the other. Callers who previously treated
    /// <c>this</c> as an independent buffer must stop writing to it (any writes now
    /// clobber <paramref name="source"/>'s contents as well).
    /// </para>
    /// <para>
    /// <b>View caveat.</b> <see cref="Tensor{T}.Reshape"/>, <see cref="Tensor{T}.Transpose"/>
    /// and other view-producing operations create new Tensor objects that capture the
    /// <b>current</b> <see cref="_data"/> reference at the time of creation. Views
    /// constructed before a rebind will continue to see the <i>old</i> storage; only
    /// direct operations on <c>this</c> (and views constructed <i>after</i> the rebind)
    /// see the new storage. This is intentional — the common stitching case passes the
    /// input tensor directly to its first op (no pre-rebind views), so views are rare
    /// in practice.
    /// </para>
    /// <para>
    /// <b>Refcount invariant.</b> Each <see cref="TensorBase{T}"/> instance holds
    /// exactly one reference on its <see cref="_storage"/> (released in Dispose).
    /// Rebinding must AddRef the new storage and Release the old one, in that order,
    /// so a concurrent dispose of <paramref name="source"/> cannot drop the new storage
    /// to zero between the two operations. Skipping refcount adjustment (as the earlier
    /// implementation did) left the old storage leaked and the new storage one ref short,
    /// leading to use-after-free when <paramref name="source"/> was disposed.
    /// </para>
    /// </remarks>
    internal bool SharesStorageWith(TensorBase<T> other)
        => other is not null && ReferenceEquals(_storage, other._storage);

    internal void RebindStorageFrom(TensorBase<T> source)
        => RebindStorageFromCore(source, graphOwnsStorage: false);

    /// <summary>
    /// Graph-planner rebind for a tensor whose public owner may already have disposed it.
    /// A disposed tensor no longer owns a storage reference, so the planner must update its
    /// metadata without releasing the graph lease as though it were still the tensor's ref.
    /// Both old and new storages are independently retained by the active graph scope.
    /// </summary>
    internal void RebindStorageFromGraph(TensorBase<T> source)
        => RebindStorageFromCore(source, graphOwnsStorage: true);

    [MethodImpl(Hot)]
    private void RebindStorageFromCore(TensorBase<T> source, bool graphOwnsStorage)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (source is null) throw new ArgumentNullException(nameof(source));

        // Shape equality: the user-facing `Length` of both tensors must match
        // element-for-element or the rebind would leave our `_shape`/`_strides`
        // out of sync with the new storage. We accept any shape permutation
        // the caller claims — strides/shape on `this` are untouched.
        if (source._shape.Length != _shape.Length)
            throw new ArgumentException(
                $"Rebind requires same rank. This tensor has rank {_shape.Length}, " +
                $"source has rank {source._shape.Length}.",
                nameof(source));
        for (int i = 0; i < _shape.Length; i++)
        {
            if (_shape[i] != source._shape[i])
                throw new ArgumentException(
                    $"Rebind requires same shape. This [{string.Join(", ", _shape)}] vs " +
                    $"source [{string.Join(", ", source._shape)}].",
                    nameof(source));
        }

        // Contiguity + zero-offset: the layout in `this` must describe a flat
        // element range over the new storage. View tensors (non-contiguous
        // strides, non-zero storage offset) would silently misread the aliased
        // buffer. Fail loud instead of corrupt-quiet.
        if (!IsContiguous || _storageOffset != 0)
            throw new ArgumentException(
                "Rebind target must be contiguous with zero storage offset; " +
                "views are not supported.", nameof(source));
        if (!source.IsContiguous || source._storageOffset != 0)
            throw new ArgumentException(
                "Rebind source must be contiguous with zero storage offset; " +
                "views are not supported.", nameof(source));

        // Fast path: already aliasing the same storage. Still refresh _data in
        // case the source's _data field was swapped to a different Vector view
        // (shouldn't happen with current code, but preserves source-of-truth).
        if (ReferenceEquals(_storage, source._storage))
        {
            _data = source._data;
            return;
        }

        if (graphOwnsStorage && _disposed)
        {
            // Dispose already released this Tensor object's reference. The scope lease owns the
            // old storage and the plan snapshot will acquire the new one after optimization;
            // changing either refcount here would steal or manufacture a tensor-owner reference.
            _storage = source._storage;
            _data = source._data;
            InvalidateGpuBindingAfterStorageReplacement();
            return;
        }

        // Acquire the new reference BEFORE releasing the old one. If we released
        // first and source was the only live referent of its storage, it could
        // be disposed concurrently and AddRef would throw ObjectDisposedException,
        // leaving us with neither storage. Both fields update together so an
        // intervening read couldn't observe a half-rebound state.
        source._storage.AddRef();
        var oldStorage = _storage;
        _storage = source._storage;
        _data = source._data;
        InvalidateGpuBindingAfterStorageReplacement();
        oldStorage.Release();
    }

    /// <summary>
    /// Drops this tensor's in-memory data, replacing it with an empty
    /// <see cref="Vector{T}"/> placeholder. Used by
    /// <c>WeightRegistry.ReleaseToPool</c> when streaming weights have
    /// been registered with <see cref="StreamingTensorPool"/> — the pool
    /// becomes the canonical owner of the bytes, and this tensor's
    /// resident memory is freed until <see cref="RestoreStorageFromBytes"/>
    /// is called.
    /// </summary>
    /// <remarks>
    /// Must only be called on contiguous, zero-offset, non-view tensors.
    /// Trainable weight tensors are exactly this — they're owned by one
    /// layer, never sliced into views, and their <see cref="Length"/>
    /// stays unchanged across drop/restore cycles.
    /// </remarks>
    internal void DropStorageForStreaming()
    {
        if (!TryDropStorageForStreaming(throwOnSharedRefcount: true))
        {
            // TryDropStorageForStreaming throws inside when refcount > 1
            // and throwOnSharedRefcount is true; this branch is unreachable
            // in the strict path. Kept as a defensive guard.
            throw new InvalidOperationException(
                $"Streaming drop requires sole storage ownership; storage refcount is {_storage.RefCount}. " +
                "Register the weight via WeightRegistry before any RebindStorageFrom / view operation that " +
                "shares its storage.");
        }
    }

    /// <summary>
    /// Tries to drop this tensor's in-memory data per <see cref="DropStorageForStreaming"/>
    /// semantics, but returns <c>false</c> instead of throwing when the storage
    /// refcount is &gt; 1 (a peer view — typically the autodiff tape — holds the
    /// other reference).
    /// <para>
    /// Issue #430: lazy weights allocated via <c>WeightRegistry.AllocateStreaming</c>
    /// in <c>OnFirstForward</c> have their storage referenced by the very next
    /// op's view (autodiff tape input capture), making the refcount 2 at the
    /// moment <c>RegisterWeight</c> is called. <c>RegisterWeight</c> uses this
    /// non-throwing variant to detect that case and defer the drop until the
    /// peer ref releases (typically end of training step).
    /// </para>
    /// </summary>
    /// <param name="throwOnSharedRefcount">When true, throws the same
    /// <see cref="InvalidOperationException"/> the strict
    /// <see cref="DropStorageForStreaming"/> raises. When false, returns
    /// <c>false</c> on shared refcount.</param>
    /// <returns><c>true</c> when the drop succeeded (refcount 1 → 0, storage
    /// replaced with empty); <c>false</c> when refcount &gt; 1 and the caller
    /// opted for the soft path, or when the soft path cannot allocate its empty replacement.
    /// A failed soft drop leaves the original storage untouched for a later retry.</returns>
    internal bool TryDropStorageForStreaming(bool throwOnSharedRefcount = false)
    {
        bool dropped;
        object? orphaned;
        lock (StreamingTransitionGate) dropped = TryDropStorageForStreamingGated(throwOnSharedRefcount, out orphaned);
        ReleaseDeviceCopiesOfOrphanedArray(orphaned);
        return dropped;
    }

    /// <summary>
    /// After a streaming drop, outside the transition gate: the array the drop orphaned (nothing else can read it: the
    /// same test the restore pool applies) may still have a device copy an engine cached under it, the fp32 weight
    /// buffer a GPU forward uploaded before the weight was streamed. Releasing it here keeps the engines' locks out of
    /// the gate; the caller may still hold the weight registry's lock, so the order is registry, then engine caches.
    /// </summary>
    /// <remarks>
    /// The array comes back from the drop as a local, not through state on the tensor: a second drop of the same
    /// tensor between the first one leaving the gate and getting here would otherwise overwrite it, and the first
    /// array would be neither released nor pooled.
    /// </remarks>
    private static void ReleaseDeviceCopiesOfOrphanedArray(object? orphaned)
    {
        if (orphaned is null) return;
        try { Helpers.PooledArrayRecycling.Notify(orphaned); }
        catch (Exception error) { System.Diagnostics.Trace.TraceWarning("Streaming drop: releasing device copies failed: {0}", error); }
        // Only now offered to the restore pool: a restore that rents it from there gets fresh cache entries, which a
        // notification arriving after the rent would evict under it.
        ParkDroppedRestoreArray(orphaned);
    }

    // Serializes this tensor's streaming write-back against its drop. Without it, a write-back reading the resident
    // array could race a drop on another thread (MaterializeScope release vs. the owner-budget shed): the reader
    // saw the emptied array, or, once dropped arrays are recycled (#2322), another tensor's restored values. Nothing
    // that holds this gate acquires the registry lock, so the registry may take it with Monitor.TryEnter while
    // holding its own lock.
    private object StreamingTransitionGate
    {
        get
        {
            // Allocated on first streaming use only; ordinary tensors never pay for it. Explicit CAS rather than
            // LazyInitializer, whose net471 signature carries no nullable annotations.
            var cold = Cold();
            object? gate = System.Threading.Volatile.Read(ref cold.StreamingTransitionGate);
            if (gate is not null) return gate;
            var created = new object();
            return System.Threading.Interlocked.CompareExchange(ref cold.StreamingTransitionGate, created, null) ?? created;
        }
    }

    /// <inheritdoc cref="IStreamingDroppable.TryWriteBackAndDropForStreaming"/>
    internal StreamingReleaseOutcome TryWriteBackAndDropForStreaming(bool wait)
    {
        object gate = StreamingTransitionGate;
        bool taken = false;
        object? orphaned = null;
        try
        {
            if (wait) System.Threading.Monitor.Enter(gate, ref taken);
            else System.Threading.Monitor.TryEnter(gate, ref taken);
            if (!taken) return StreamingReleaseOutcome.Busy;
            // An empty data vector is not released while a no-upcast int8/int4 form is attached: Materialize leaves the
            // fp32 view empty and keeps the quantized buffer, which only the drop below frees.
            if (DataVector.Length == 0 && StreamingInt8 is null && StreamingInt4 is null)
                return StreamingReleaseOutcome.AlreadyReleased;
            bool storeIsReadOnly = StreamingStoreEncoding != StreamingEncoding.Native
                && StreamingStoreEncoding != StreamingEncoding.Lossless;
            if (!storeIsReadOnly && !TryWriteBackResidentForStreaming()) return StreamingReleaseOutcome.Retained;
            return TryDropStorageForStreamingGated(throwOnSharedRefcount: false, out orphaned)
                ? StreamingReleaseOutcome.Released
                : StreamingReleaseOutcome.Retained;
        }
        finally
        {
            if (taken)
            {
                System.Threading.Monitor.Exit(gate);
                ReleaseDeviceCopiesOfOrphanedArray(orphaned);
            }
        }
    }

    private bool TryDropStorageForStreamingGated(bool throwOnSharedRefcount, out object? orphanedArray)
    {
        orphanedArray = null;
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (!IsContiguous || _storageOffset != 0 || IsView)
            throw new InvalidOperationException(
                "Streaming drop requires contiguous, non-view, zero-offset tensors. " +
                "Weight tensors satisfy this; views and sliced tensors do not.");

        // Atomically claim sole ownership of the current storage.
        // RebindStorageFrom (used by CompiledInferencePlan / MemoryPlanningPass)
        // creates peer tensors that share storage refcounts; dropping
        // shared storage would leak the bytes the rebound peer is still
        // reading. The previous implementation read RefCount then swapped,
        // which is racy: a sibling AddRef between the read and the swap
        // could leave us replacing storage that's been re-shared. CAS-based
        // TryClaimExclusive closes that window — it succeeds only when
        // refcount was exactly 1 at the moment of the claim, and after
        // success any concurrent AddRef throws ObjectDisposedException.
        Vector<T> replacementData;
        TensorStorage<T> replacementStorage;
        try
        {
            replacementData = Vector<T>.Empty();
            replacementStorage = new TensorStorage<T>(replacementData);
        }
        catch (OutOfMemoryException) when (!throwOnSharedRefcount)
        {
            // A deferred drop is post-commit reclamation. If even the empty replacement cannot
            // be allocated, leave the original storage and its ownership untouched and retry on
            // the next opportunity; an already committed registration must not report failure.
            return false;
        }
        var claimedStorage = _storage;
        replacementStorage.CopyGpuCacheTrackingFrom(claimedStorage);
        if (!claimedStorage.TryClaimExclusive())
        {
            replacementStorage.Release();
            if (throwOnSharedRefcount)
                throw new InvalidOperationException(
                    $"Streaming drop requires sole storage ownership; storage refcount is {_storage.RefCount}. " +
                    "Register the weight via WeightRegistry before any RebindStorageFrom / view operation that " +
                    "shares its storage.");
            return false;
        }

        // Successful claim drove refcount 1 → 0. The old storage is now
        // owned exclusively by this method and no other thread can take
        // a fresh reference (AddRef would observe refcount == 0 and
        // throw). Abandon it for GC and swap in fresh empty storage.
        // Note: do NOT call Release on the claimed storage — refcount
        // is already 0, Release would underflow.
        // If this tensor was aliasing a zero-copy mmap slice, the mapping is no
        // longer referenced once storage is dropped — release it now.
        // Drop any no-upcast quantized weight too — the pool holds the canonical bytes.
        StreamingInt8 = null;
        StreamingInt4 = null;
        var droppedData = _data;
        _data = replacementData;
        _storage = replacementStorage;
        InvalidateGpuBindingAfterStorageReplacement();
        // A device copy an engine cached under the dropped array (the fp32 weight buffer a GPU forward uploaded before
        // the weight was streamed, a layer's lazy-init forward for one) belongs to that array, not to the store: it is
        // released once the gate is (ReleaseDeviceCopiesOfOrphanedArray), or every streamed weight keeps its
        // full-precision device copy for the engine's life, outside any budget. Only an array nothing else can read:
        // checked before the restore pool can take it.
        orphanedArray = OrphanedArray(claimedStorage, droppedData);
        // The restore pool takes the array after that (ReleaseDeviceCopiesOfOrphanedArray), not here inside the gate.
        // Reclamation must not turn a successful storage swap into a failed transaction.
        try { claimedStorage.DisposeClaimedOwners(); }
        catch (Exception error) { System.Diagnostics.Trace.TraceWarning("Streaming storage cleanup failed: {0}", error); }
        try { DisposeStreamingMmapOwner(); }
        catch (Exception error) { System.Diagnostics.Trace.TraceWarning("Streaming mapping cleanup failed: {0}", error); }
        return true;
    }

    /// <summary>
    /// Offers a dropped weight's array back to the restore pool (#2322) when nothing else can still read it: the
    /// claimed storage was the only one wrapping it, it spans the whole array, and no GPU result is still due to be
    /// downloaded into it. The pool itself only takes arrays a restore created, and holds them back until no
    /// gradient tape is active.
    /// </summary>
    // The dropped array when nothing else can still read it: the claimed storage was the only one wrapping it, it spans
    // the whole array (not a segment of a larger, shared one), and no GPU result is still due to be downloaded into it.
    private T[]? OrphanedArray(TensorStorage<T> claimedStorage, Vector<T> droppedData)
    {
        try
        {
            if (System.Threading.Volatile.Read(ref droppedData.LiveStorages) != 1) return null;
            if (!claimedStorage.TryGetBackingArrayIdentity(out var array, out int offset) || array is null) return null;
            if (offset != 0 || array.Length != Length) return null;
            if (Helpers.HostSync.IsPending(array)) return null;
            return array;
        }
        catch (Exception error)
        {
            System.Diagnostics.Trace.TraceWarning("Streaming drop: ownership check failed: {0}", error);
            return null;
        }
    }

    private static void ParkDroppedRestoreArray(object orphaned)
    {
        try
        {
            if (!StreamingRestoreBuffers<T>.Supported || orphaned is not T[] array) return;
            StreamingRestoreBuffers<T>.Park(array);
        }
        catch (Exception error)
        {
            // Recycling is an optimization; a failure leaves the array to the garbage collector as before.
            System.Diagnostics.Trace.TraceWarning("Streaming restore-array recycling skipped: {0}", error);
        }
    }

    // Explicit IStreamingDroppable implementation — the underlying members are
    // internal (not public), so they can't implicitly satisfy the interface.
    // These forward to the internal members, letting WeightRegistry drop a
    // streaming tensor's resident data without a reference to the closed
    // generic Tensor<T>.
    bool IStreamingDroppable.TryDropStorageForStreaming(bool throwOnSharedRefcount)
        => TryDropStorageForStreaming(throwOnSharedRefcount);

    long IStreamingDroppable.StreamingPoolHandle => StreamingPoolHandle;

    bool IStreamingDroppable.StreamingStoreIsReadOnly
        => StreamingStoreEncoding != StreamingEncoding.Native
            && StreamingStoreEncoding != StreamingEncoding.Lossless;

    bool IStreamingDroppable.TryWriteBackResidentForStreaming() => TryWriteBackResidentForStreaming();

    StreamingReleaseOutcome IStreamingDroppable.TryWriteBackAndDropForStreaming(bool wait) => TryWriteBackAndDropForStreaming(wait);

    void IStreamingDroppable.PromoteStreamingStoreForTraining()
    {
        if (this is Tensor<T> tensor)
            WeightRegistry.PromoteStoreForTraining(tensor);
    }

    /// <summary>
    /// Re-serializes this tensor's current resident data into its streaming-pool entry (#1715).
    /// Native (full-precision) and lossless streaming weights only: a lossy store (bf16/int8/int4)
    /// is read-only and rejected by <see cref="EnsureOwnedForWrite"/> before mutation. A non-resident,
    /// view, or quantized tensor has nothing to write back. The new bytes overwrite the pool entry
    /// under the same handle (marked dirty), so the next eviction persists them to disk and a later
    /// <c>Materialize</c> rehydrates the mutation instead of the stale register-time snapshot.
    /// </summary>
    internal bool TryWriteBackResidentForStreaming()
    {
        lock (StreamingTransitionGate) return TryWriteBackResidentForStreamingGated();
    }

    private bool TryWriteBackResidentForStreamingGated()
    {
        if (StreamingPoolHandle < 0) return false;
        if (StreamingStoreEncoding != StreamingEncoding.Native
            && StreamingStoreEncoding != StreamingEncoding.Lossless) return false;
        if (DataVector.Length != Length) return false;            // already dropped / no-upcast quant
        if (!IsContiguous || _storageOffset != 0 || IsView) return false;
        // Streaming weights are concrete Tensor<T>; serialization needs the concrete type.
        return this is Tensor<T> concrete && WeightRegistry.WriteBackResident(concrete);
    }

    /// <summary>
    /// Restores this tensor's data from a serialized byte buffer (produced
    /// by <c>WeightRegistry</c>'s SerializeToBytes path). Used by
    /// <c>WeightRegistry.Materialize</c> after the streaming pool returned
    /// the bytes from its resident set or paged them in from the backing
    /// store. Buffer length must equal <see cref="Length"/> ×
    /// element size; mismatch indicates a serialization bug.
    /// </summary>
    /// <param name="bytes">Serialized element data in little-endian
    /// row-major order. Format must match <c>WeightRegistry</c>'s
    /// SerializeToBytes (float / double / int / long / Half / BFloat16
    /// fast paths).</param>
    internal void RestoreStorageFromBytes(ReadOnlySpan<byte> bytes)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (!IsContiguous || _storageOffset != 0 || IsView)
            throw new InvalidOperationException(
                "Streaming restore requires contiguous, non-view, zero-offset tensors.");

        Vector<T> fresh;
        // The float/double paths decode into an array from the restore pool (#2322); a recycled one needs its
        // identity-keyed caches invalidated once it is installed.
        bool recycled = false;
        T[]? restoredArray = null;
        // bf16-encoded store (StreamingEncoding.Bf16): the backing bytes are
        // 2-per-element bf16; widen them back to T (float/double) here. The pool is
        // byte-agnostic, so the 2x-smaller bytes flowed through register/evict/
        // rehydrate transparently — only this restore boundary knows to widen.
        if (StreamingStoreEncoding == StreamingEncoding.Bf16)
        {
            long expectedBf16 = (long)Length * StreamingStoreCodec.Bf16ElementSize;
            if (bytes.Length != expectedBf16)
                throw new ArgumentException(
                    $"Streaming restore (bf16): buffer length {bytes.Length} does not match " +
                    $"expected {expectedBf16} bytes (Length={Length} × 2).");
            if (typeof(T) == typeof(float))
            {
                var arr = StreamingRestoreBuffers<float>.Rent(Length, out recycled);
                StreamingStoreCodec.DecodeFloat(bytes, arr);
                restoredArray = (T[])(object)arr;
                fresh = Vector<T>.WrapMemory(restoredArray);
            }
            else if (typeof(T) == typeof(double))
            {
                var arr = StreamingRestoreBuffers<double>.Rent(Length, out recycled);
                StreamingStoreCodec.DecodeDouble(bytes, arr);
                restoredArray = (T[])(object)arr;
                fresh = Vector<T>.WrapMemory(restoredArray);
            }
            else
            {
                throw new NotSupportedException(
                    $"bf16 streaming store is only supported for float/double, not {typeof(T).Name}.");
            }
        }
        else if (StreamingStoreEncoding == StreamingEncoding.Int8)
        {
            // int8-encoded store: per-row [int32 rows][rows × fp32 scale][int8 data]; dequant back to T.
            long expectedInt8 = StreamingStoreCodec.Int8BufferBytes(Length, Int8QuantRows);
            if (bytes.Length != expectedInt8)
                throw new ArgumentException(
                    $"Streaming restore (int8): buffer length {bytes.Length} does not match " +
                    $"expected {expectedInt8} bytes (header {StreamingStoreCodec.Int8HeaderBytes(Int8QuantRows)} + Length={Length}).");
            // The decoders size their row loop from the header, and the AVX2 path loads without
            // bounds checks, so the header's row count must match the one the length was checked for.
            int encodedRows = StreamingStoreCodec.Int8RowsOf(bytes);
            if (encodedRows != Int8QuantRows)
                throw new ArgumentException(
                    $"Streaming restore (int8): header row count {encodedRows} does not match expected {Int8QuantRows}.");
            // For a 2-D weight the store is the TRANSPOSE [out,in]; dequant in stored order then
            // transpose back to the logical [in,out] so the fp32 view matches the tensor shape.
            bool transposed = Int8StoreTransposed;
            if (typeof(T) == typeof(float))
            {
                var arr = new float[Length];
                StreamingStoreCodec.DecodeInt8Float(bytes, arr);
                if (transposed) arr = TransposeRowMajorBack(arr, _shape[0], _shape[1]);
                fresh = Vector<T>.WrapMemory((T[])(object)arr);
            }
            else if (typeof(T) == typeof(double))
            {
                var arr = new double[Length];
                StreamingStoreCodec.DecodeInt8Double(bytes, arr);
                if (transposed) arr = TransposeRowMajorBack(arr, _shape[0], _shape[1]);
                fresh = Vector<T>.WrapMemory((T[])(object)arr);
            }
            else
            {
                throw new NotSupportedException(
                    $"int8 streaming store is only supported for float/double, not {typeof(T).Name}.");
            }
        }
        else if (StreamingStoreEncoding == StreamingEncoding.Int4)
        {
            // int4-encoded store: group-quant [int32 count][int32 groupSize][scales][packed nibbles];
            // dequant back to T in the native element order (encoder stored native order, no transpose).
            long expectedInt4 = StreamingStoreCodec.Int4BufferBytes(Length, StreamingStoreCodec.Int4GroupSizeOf(bytes));
            if (bytes.Length != expectedInt4)
                throw new ArgumentException(
                    $"Streaming restore (int4): buffer length {bytes.Length} does not match " +
                    $"expected {expectedInt4} bytes (Length={Length}, groupSize={StreamingStoreCodec.Int4GroupSizeOf(bytes)}).");
            // For a 2-D weight the store is the TRANSPOSE [out,in]; dequant in stored order then
            // transpose back to the logical [in,out] so the fp view matches the tensor shape.
            bool int4Transposed = Int8StoreTransposed;
            if (typeof(T) == typeof(float))
            {
                var arr = new float[Length];
                StreamingStoreCodec.DecodeInt4Float(bytes, arr);
                if (int4Transposed) arr = TransposeRowMajorBack(arr, _shape[0], _shape[1]);
                fresh = Vector<T>.WrapMemory((T[])(object)arr);
            }
            else if (typeof(T) == typeof(double))
            {
                var arr = new double[Length];
                StreamingStoreCodec.DecodeInt4Double(bytes, arr);
                if (int4Transposed) arr = TransposeRowMajorBack(arr, _shape[0], _shape[1]);
                fresh = Vector<T>.WrapMemory((T[])(object)arr);
            }
            else
            {
                throw new NotSupportedException(
                    $"int4 streaming store is only supported for float/double, not {typeof(T).Name}.");
            }
        }
        else if (StreamingStoreEncoding == StreamingEncoding.Lossless)
        {
            // Lossless (byte-shuffle + LZ4): variable-size payload → exact bytes for T.
            if (typeof(T) == typeof(float))
            {
                var arr = StreamingRestoreBuffers<float>.Rent(Length, out recycled);
                StreamingStoreCodec.DecodeLosslessFloat(bytes, arr);
                restoredArray = (T[])(object)arr;
                fresh = Vector<T>.WrapMemory(restoredArray);
            }
            else if (typeof(T) == typeof(double))
            {
                var arr = StreamingRestoreBuffers<double>.Rent(Length, out recycled);
                StreamingStoreCodec.DecodeLosslessDouble(bytes, arr);
                restoredArray = (T[])(object)arr;
                fresh = Vector<T>.WrapMemory(restoredArray);
            }
            else
            {
                throw new NotSupportedException(
                    $"Lossless streaming store is only supported for float/double, not {typeof(T).Name}.");
            }
        }
        else
        {
            // Use the typed-fast-path size table rather than Marshal.SizeOf<T>:
            // the latter throws ArgumentException for non-blittable types
            // (Complex, Multivector) with a confusing native-interop message.
            // ElementSizeForStreaming throws NotSupportedException with a
            // clear "use a supported element type" message instead, matching
            // WeightRegistry.SerializeToBytes' error contract.
            int elementSize = ElementSizeForStreaming();
            long expectedBytes = (long)Length * elementSize;
            if (bytes.Length != expectedBytes)
                throw new ArgumentException(
                    $"Streaming restore: buffer length {bytes.Length} does not match " +
                    $"expected {expectedBytes} bytes (Length={Length} × element size={elementSize}).");

            // Construct a typed backing array, deserialize bytes into it via
            // typed fast paths — same set WeightRegistry.SerializeToBytes
            // covers — then wrap it back into a Vector<T>. We can't use
            // MemoryMarshal.Cast on Span<T> directly because T isn't
            // constrained to struct on TensorBase, so we go through typed
            // arrays via the (T[])(object)typed[] cast that's safe at runtime
            // when typeof(T) matches.
            if (typeof(T) == typeof(float))
            {
                var arr = StreamingRestoreBuffers<float>.Rent(Length, out recycled);
                bytes.CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(arr.AsSpan()));
                restoredArray = (T[])(object)arr;
                fresh = Vector<T>.WrapMemory(restoredArray);
            }
            else if (typeof(T) == typeof(double))
            {
                var arr = StreamingRestoreBuffers<double>.Rent(Length, out recycled);
                bytes.CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(arr.AsSpan()));
                restoredArray = (T[])(object)arr;
                fresh = Vector<T>.WrapMemory(restoredArray);
            }
            else
            {
                fresh = DeserializeToVector(bytes, Length);
            }
        }

        // The decode above runs outside the transition gate; the publication runs under it. BuildViewOfResidentStorage
        // reads _data and _storage under the gate, so without it a view built while two restores of one dropped weight
        // overlap (Materialize tests residency without a lock and leaves the registry lock before decoding) could pair
        // the first restore's vector with the second's storage, and keep a storage whose array was then released.
        // Nothing below takes the weight registry's lock or an engine lock: the registry may hold its own while it
        // waits for this gate.
        bool discarded = false;
        TensorStorage<T>? replaced = null;
        lock (StreamingTransitionGate)
        {
            // A second decode of a streaming weight that another restore has already made resident is discarded, so
            // the weight keeps the storage views may already hold.
            if (Lifetime == WeightLifetime.Streaming && _data.Length == Length)
            {
                discarded = true;
            }
            else
            {
                // Re-materializing as a heap copy supersedes any zero-copy mmap alias;
                // release the mapping before swapping in the owned bytes.
                DisposeStreamingMmapOwner();
                replaced = _storage;
                _data = fresh;
                // A restore-pool array shares its array's GPU-cache epoch, as other wrappers of a caller-owned array do:
                // the GPU engine keys persistent buffers by the backing array, so a recycled array's storage with a fresh
                // local version would match an upload made for the weight it held before, and the epoch bump below would
                // not reach it.
                _storage = new TensorStorage<T>(_data, shareExternalGpuCacheEpoch: restoredArray is not null);
                InvalidateGpuBindingAfterStorageReplacement();
            }
        }
        // Outside the gate: releasing the last reference disposes the storage's GPU-buffer owner (a backend call), and
        // parking reads the registry's pool cap. A view built under the gate holds its own reference to the storage it
        // took, so releasing the replaced one here cannot free an array a view still uses.
        replaced?.Release();
        if (discarded)
        {
            if (restoredArray is not null) ParkUnpublishedRestoreArray(restoredArray);
            return;
        }

        // A recycled array (#2322) keeps the identity of the weight it last held, so every cache keyed by array
        // identity sees the refill as an in-place mutation: the CPU derived-weight caches and any GPU upload epoch.
        if (recycled && restoredArray is not null)
        {
            Engines.InferenceWeightCache.Invalidate(restoredArray);
            TensorStorage<T>.InvalidateExternalArrayEpoch(restoredArray);
        }
    }

    // Returns a restore-pool array that a discarded decode filled but never published: nothing else references it.
    private static void ParkUnpublishedRestoreArray(T[] array)
    {
        if (array is float[] floats) StreamingRestoreBuffers<float>.Park(floats);
        else if (array is double[] doubles) StreamingRestoreBuffers<double>.Park(doubles);
    }

    private static int ElementSizeForStreaming()
    {
        if (typeof(T) == typeof(float)) return sizeof(float);
        if (typeof(T) == typeof(double)) return sizeof(double);
        if (typeof(T) == typeof(int)) return sizeof(int);
        if (typeof(T) == typeof(long)) return sizeof(long);
        if (typeof(T) == typeof(Half)) return 2;
        if (typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16)) return 2;
        throw new NotSupportedException(
            $"Streaming requires element type T to be one of: float, double, int, long, Half, BFloat16. " +
            $"Got {typeof(T).Name}.");
    }

    [MethodImpl(Hot)]
    private static Vector<T> DeserializeToVector(ReadOnlySpan<byte> src, int length)
    {
        if (typeof(T) == typeof(float))
        {
            var arr = new float[length];
            src.CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(arr.AsSpan()));
            return Vector<T>.WrapMemory((T[])(object)arr);
        }
        if (typeof(T) == typeof(double))
        {
            var arr = new double[length];
            src.CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(arr.AsSpan()));
            return Vector<T>.WrapMemory((T[])(object)arr);
        }
        if (typeof(T) == typeof(int))
        {
            var arr = new int[length];
            src.CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(arr.AsSpan()));
            return Vector<T>.WrapMemory((T[])(object)arr);
        }
        if (typeof(T) == typeof(long))
        {
            var arr = new long[length];
            src.CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(arr.AsSpan()));
            return Vector<T>.WrapMemory((T[])(object)arr);
        }
        if (typeof(T) == typeof(Half))
        {
            var arr = new Half[length];
            for (int i = 0; i < length; i++)
            {
                ushort raw = (ushort)(src[i * 2] | (src[i * 2 + 1] << 8));
                arr[i] = AiDotNet.Tensors.NumericOperations.HalfBits.FromBits(raw);
            }
            return Vector<T>.WrapMemory((T[])(object)arr);
        }
        if (typeof(T) == typeof(AiDotNet.Tensors.NumericOperations.BFloat16))
        {
            var arr = new AiDotNet.Tensors.NumericOperations.BFloat16[length];
            for (int i = 0; i < length; i++)
            {
                ushort raw = (ushort)(src[i * 2] | (src[i * 2 + 1] << 8));
                arr[i] = AiDotNet.Tensors.NumericOperations.BFloat16.FromRawBits(raw);
            }
            return Vector<T>.WrapMemory((T[])(object)arr);
        }
        throw new NotSupportedException(
            $"Streaming restore: no exact deserializer for element type {typeof(T).Name}. " +
            "Supported: float, double, int, long, Half, BFloat16.");
    }

    /// <summary>
    /// Internal shape array. Direct access for same-assembly code (CpuEngine, etc.) — zero overhead.
    /// External consumers use the Shape property which returns an immutable TensorShape wrapper.
    /// </summary>
    internal int[] _shape;

    /// <summary>
    /// Pre-computed strides for each dimension, following PyTorch's stride convention.
    /// For row-major order: strides[i] = product of shape[i+1..end].
    /// For transposed views: strides are permuted without copying data.
    /// </summary>
    internal int[] _strides;

    /// <summary>
    /// Offset into the underlying storage where this tensor's data begins.
    /// Zero for non-view tensors. Non-zero for sliced views.
    /// </summary>
    internal int _storageOffset;

    /// <summary>
    /// The element offset of this tensor's first element in its underlying storage (<c>Tensor.storage_offset</c>):
    /// 0 for a tensor that owns its storage, the view's start for a slice or narrow.
    /// </summary>
    public int StorageOffset => _storageOffset;

    /// <summary>
    /// Tracks the device where this tensor's data currently resides.
    /// Set to GPU by DirectGpuTensorEngine when a GPU op defers its download.
    /// Reset to CPU when the data is materialized to the CPU-side array.
    /// </summary>
    internal TensorDevice _device = TensorDevice.CPU;

    /// <summary>
    /// Lazy computation graph node that will produce this tensor's data when realized.
    /// When non-null, this tensor's data is not yet computed — accessing it via AsSpan()
    /// or GetDataArray() will auto-materialize by calling Realize() on the lazy node.
    /// </summary>
    internal ILazyNode? LazySource;

    /// <summary>
    /// Index into the flat gradient array during backward pass. Assigned by the tape
    /// during recording, used by ComputeGradients for O(1) gradient lookup instead of
    /// O(1)-amortized dictionary hash. -1 means not assigned.
    /// </summary>
    internal int _gradIndex = -1;

    /// <summary>
    /// The compiled-step write generation (<see cref="Engines.Autodiff.DifferentiableOps.GradWriteGeneration"/>) in
    /// which this tensor, used as a pre-allocated gradient buffer, last received a contribution. A contribution in a
    /// newer generation is the step's first write and is copied in; later ones in the same generation add.
    /// </summary>
    internal int _gradWriteGeneration;

    /// <summary>
    /// Optional GPU buffer reference for GPU-resident tensors.
    /// When non-null, this tensor's authoritative data is on the GPU — the CPU-side
    /// _data array may be empty/stale until explicitly synchronized.
    /// This is the PyTorch-equivalent of tensor.data_ptr() on a CUDA tensor.
    /// </summary>
    /// <summary>
    /// The whole data vector's shared device buffer (what a whole-vector view's <c>_gpuBuffer</c> resolves to), or null.
    /// A strided or offset view keeps its own slot, so this is how it finds the device copy of the data it views.
    /// Plain float-encoded buffers only (not split-complex planes or raw int32).
    /// </summary>
    internal Engines.DirectGpu.IGpuBuffer? VectorDeviceBuffer
        => _data?._deviceState is { Buffer: { } buffer } state && !state.IsSplitComplex && !state.ContainsRawInt32 && !state.ContainsRawInt64 ? buffer : null;

    internal Engines.DirectGpu.IDirectGpuBackend? VectorDeviceBackend => _data?._deviceState?.Backend;

    /// <summary>Whether the data vector's shared device copy is current (no host write since it was produced).</summary>
    internal bool VectorDeviceValid => _data?._deviceState is { DeviceValid: true };

    internal Engines.DirectGpu.IGpuBuffer? _gpuBuffer
    {
        get
        {
            if (CoversWholeVector) return _data._deviceState?.Buffer;
            var view = _viewGpuBuffer;
            // A buffer the storage lent this view is the view's only while the storage still holds it. The owner frees
            // it when it migrates to another backend, is released or is uploaded afresh, and nothing else tells the
            // view: checked here, where every use of the binding starts, so no op reaches a freed handle through it.
            if (view is not null && _viewGpuBufferIsStorageOrder && !ReferenceEquals(view, _data?._deviceState?.Buffer)
                && !ReferenceEquals(view, Engines.DirectGpu.BufferRetirement.BufferForRunningOp(_data?._deviceState)))
            {
                DropLentViewBinding();
                return null;
            }
            return view;
        }
        set
        {
            if (CoversWholeVector) _data.DeviceState.Buffer = value;
            else
            {
                _viewGpuBuffer = value;
                // Any new binding is the view's own until the path that lent it says otherwise (ShareGpuStateWith).
                _viewGpuBufferIsStorageOrder = false;
            }
        }
    }

    // Only a partial view's own binding: a tensor covering its vector is held through the vector's shared state.
    Engines.DirectGpu.IGpuBuffer? Engines.DirectGpu.IDeviceBufferHolder.HeldBuffer => _viewGpuBuffer;

    void Engines.DirectGpu.IDeviceBufferView.EvacuateView(Engines.DirectGpu.IDirectGpuBackend backend,
        Engines.DirectGpu.BufferRetirement? retirement)
    {
        if (CoversWholeVector || _viewGpuBuffer is not { } bound || !ReferenceEquals(_viewGpuBackend, backend)) return;
        // Storage order: the whole storage's buffer, which its vector brings home. Otherwise this view's own elements.
        if (_viewGpuBufferIsStorageOrder) ((Engines.DirectGpu.IDeviceResultStorage)_data).EvacuateToHost(backend, retirement);
        else if (_viewGpuBufferVersion == GpuCacheVersion)
        {
            if (_viewGpuBufferIsSplitComplex || _viewGpuBufferContainsRawInt32 || _viewGpuBufferContainsRawInt64) return;
            BringBoundBufferHome();
        }
        retirement?.Add(this, bound);
        DropLentViewBinding();
    }

    /// <summary>Writes the current values of a partial view's own device copy into the host storage.</summary>
    private protected virtual void BringBoundBufferHome()
        => throw new NotSupportedException($"{GetType().Name} has no device download.");

    /// <summary>
    /// Records that this tensor's bound buffer belongs to someone else, so its owner does not free it under this tensor
    /// (<see cref="Engines.DirectGpu.BufferBorrowers"/>). Called after the binding is set. <paramref name="plan"/>: the
    /// scratch pool of the compiled plan this tensor belongs to, if any.
    /// </summary>
    internal void NoteBorrowedBuffer(long lender, object? plan = null)
    {
        if (_gpuBuffer is not { } buffer || _gpuBackend is not { } backend) return;
        Engines.DirectGpu.BufferBorrowers.Add(buffer,
            CoversWholeVector ? _data.DeviceState : (Engines.DirectGpu.IDeviceBufferHolder)this, _data, backend, lender, plan);
    }

    // Forgets a lent buffer the storage no longer holds. Never freed here: the view did not own it, and its owner
    // brought the data home (or replaced it) before letting the buffer go.
    private void DropLentViewBinding()
    {
        _viewGpuBuffer = null;
        _viewGpuBufferIsStorageOrder = false;
        _viewGpuBackend = null;
        _viewGpuBufferVersion = -1;
        _viewGpuBufferIsSplitComplex = false;
        _viewGpuBufferContainsRawInt32 = false;
        _viewGpuBufferContainsRawInt64 = false;
    }

    /// <summary>
    /// Whether this partial view's buffer was lent by the tensor it views: the WHOLE storage in storage order, not this
    /// view's elements in logical order. Provenance recorded when the buffer is lent, because nothing about the buffer
    /// itself tells the two apart (a transposed view uploaded on its own is as long as the storage).
    /// </summary>
    internal bool _viewGpuBufferIsStorageOrder
    {
        get => _cold?.ViewGpuBufferIsStorageOrder ?? false;
        set { if (!value && _cold is null) return; Cold().ViewGpuBufferIsStorageOrder = value; }
    }

    // A strided/offset view's own contiguous device copy. Such a view does not share the vector's layout, so its
    // device buffer can't be the shared one (see VectorDeviceState).
    // In the cold state: only a partial view bound to its own device copy sets these.
    private Engines.DirectGpu.IGpuBuffer? _viewGpuBuffer
    {
        get => _cold?.ViewGpuBuffer;
        set { if (value is null && _cold is null) return; Cold().ViewGpuBuffer = value; }
    }
    private Engines.DirectGpu.IDirectGpuBackend? _viewGpuBackend
    {
        get => _cold?.ViewGpuBackend;
        set { if (value is null && _cold is null) return; Cold().ViewGpuBackend = value; }
    }
    private int _viewGpuBufferVersion
    {
        get => _cold?.ViewGpuBufferVersion ?? -1;
        set { if (value == -1 && _cold is null) return; Cold().ViewGpuBufferVersion = value; }
    }
    private bool _viewGpuBufferIsSplitComplex
    {
        get => _cold?.ViewGpuBufferIsSplitComplex ?? false;
        set { if (!value && _cold is null) return; Cold().ViewGpuBufferIsSplitComplex = value; }
    }
    private bool _viewGpuBufferContainsRawInt32
    {
        get => _cold?.ViewGpuBufferContainsRawInt32 ?? false;
        set { if (!value && _cold is null) return; Cold().ViewGpuBufferContainsRawInt32 = value; }
    }
    private bool _viewGpuBufferContainsRawInt64
    {
        get => _cold?.ViewGpuBufferContainsRawInt64 ?? false;
        set { if (!value && _cold is null) return; Cold().ViewGpuBufferContainsRawInt64 = value; }
    }

    /// <summary>
    /// True when this tensor covers its whole data vector in the vector's own layout (contiguous, offset 0, same
    /// length), so its device copy IS the vector's shared one.
    /// </summary>
    internal bool CoversWholeVector => IsContiguous && _storageOffset == 0 && _data is not null && Length == _data.Length;

    /// <summary>A contiguous view at storage offset 0 covering only a prefix of its storage (a narrow keeping the leading elements).</summary>
    internal bool IsPrefixView => IsContiguous && _storageOffset == 0 && _data is not null && Length < _data.Length;

    // Planner identity probes must not use DataVector: its getter realizes lazy nodes. An output can be rebound
    // only before residency is established and while the tensor and the known trace lease are its sole owners.
    internal object GraphVectorIdentity => _data;
    internal bool CanShareUnboundGraphStorage(bool hasTraceLease) => !IsView && CoversWholeVector
        && _gpuBuffer is null && _data.LiveStorages == 1
        && _storage.RefCount == (_disposed ? 0 : 1) + (hasTraceLease ? 1 : 0)
        && (!_data.TryGetBackingArrayIdentity(out var array, out int offset) || offset == 0 && array!.Length == Length)
        && (_data.ResultOwner is null || (!_data.ResultOwner.State.Escaped && _data.ResultOwner.State.Wrappers == 1));

    internal Array? GraphBackingArrayIdentity => _data.TryGetBackingArrayIdentity(out var array, out _) ? array : null;

    /// <summary>
    /// True when <see cref="_gpuBuffer"/> stores a logical <c>Tensor&lt;Complex&lt;T&gt;&gt;</c>
    /// as two contiguous float32 planes: all real values followed by all imaginary
    /// values. The physical buffer therefore contains twice <see cref="Length"/>
    /// elements. Direct GPU complex operations use this marker to split the planes
    /// with device-to-device copies instead of materializing the tensor on the host.
    /// </summary>
    internal bool _gpuBufferIsSplitComplex
    {
        get => CoversWholeVector ? _data._deviceState?.IsSplitComplex ?? false : _viewGpuBufferIsSplitComplex;
        set
        {
            if (CoversWholeVector) _data.DeviceState.IsSplitComplex = value;
            else _viewGpuBufferIsSplitComplex = value;
        }
    }

    /// <summary>
    /// True when a logical <c>Tensor&lt;int&gt;</c> is backed by raw int32 device storage rather
    /// than the numeric-float index representation used by general index-producing kernels.
    /// Pooling kernels use raw int32 because their backward kernels consume the same buffer.
    /// </summary>
    internal bool _gpuBufferContainsRawInt32
    {
        get => CoversWholeVector ? _data._deviceState?.ContainsRawInt32 ?? false : _viewGpuBufferContainsRawInt32;
        set
        {
            if (CoversWholeVector) _data.DeviceState.ContainsRawInt32 = value;
            else _viewGpuBufferContainsRawInt32 = value;
        }
    }

    /// <summary>The device buffer holds raw int64 words (two per element), not floats (#1135).</summary>
    internal bool _gpuBufferContainsRawInt64
    {
        get => CoversWholeVector ? _data._deviceState?.ContainsRawInt64 ?? false : _viewGpuBufferContainsRawInt64;
        set
        {
            if (CoversWholeVector) _data.DeviceState.ContainsRawInt64 = value;
            else _viewGpuBufferContainsRawInt64 = value;
        }
    }

    /// <summary>
    /// Backend that owns the GPU buffer. Required for downloading data to CPU.
    /// </summary>
    internal Engines.DirectGpu.IDirectGpuBackend? _gpuBackend
    {
        get => CoversWholeVector ? _data._deviceState?.Backend : _viewGpuBackend;
        set
        {
            if (CoversWholeVector) _data.DeviceState.Backend = value;
            else _viewGpuBackend = value;
        }
    }

    /// <summary>
    /// Version counter at the time <see cref="_gpuBuffer"/> was last uploaded.
    /// Compared against current <see cref="Version"/> in GPU upload paths so
    /// in-place CPU-side mutation invalidates the cached GPU buffer. Without
    /// this, GetOrAllocateBuffer would return a stale GPU snapshot for any
    /// tensor that was mutated after the previous GPU op (numerical-gradient
    /// tests perturb input[i] in place, then re-call forward — the second
    /// call must see the mutated data).
    /// </summary>
    /// <remarks>
    /// Kept as a version number for the existing call sites, but the truth is <see cref="VectorDeviceState.DeviceValid"/>:
    /// reading gives <see cref="GpuCacheVersion"/> (the storage's GPU-cache epoch) while the shared device copy is
    /// current (else -1), and assigning the current <see cref="GpuCacheVersion"/> marks it current (anything else marks
    /// it stale). Views of one vector therefore agree on whether its device copy is current.
    /// </remarks>
    internal int _gpuBufferVersion
    {
        get => CoversWholeVector ? (_data._deviceState is { DeviceValid: true } ? GpuCacheVersion : -1) : _viewGpuBufferVersion;
        set
        {
            if (CoversWholeVector) _data.DeviceState.DeviceValid = value == GpuCacheVersion && value >= 0;
            else _viewGpuBufferVersion = value;
        }
    }

    /// <summary>
    /// Issue #338: reference count of active <see cref="Engines.Autodiff.GradientTape{T}"/>
    /// pins on this tensor. Each <see cref="Engines.Autodiff.DifferentiableOps"/> Record*
    /// call increments once per input it captures; each backward-cleanup site decrements
    /// once per visit. <see cref="Engines.Autodiff.TensorPool{T}"/>.Return refuses the
    /// tensor whenever this count is &gt; 0.
    /// </summary>
    internal int _pinnedByTapeCount;

    /// <summary>
    /// Issue #338: backward-compatible boolean façade over <see cref="_pinnedByTapeCount"/>.
    /// <para>
    /// PR #331 attempted "Pool-return for MatMul backward bT2/aT2" but
    /// broke <c>Hvp_MatchesHessianTimesVec</c> because the pooled scratch
    /// could be reissued under a Hvp / SumToScalarTensor alias before
    /// the tape's later backward op consumed it. The pin flag is the fix:
    /// <see cref="Engines.Autodiff.DifferentiableOps"/>'s RecordUnary /
    /// RecordBinary / RecordIfActive set it on every input that goes onto
    /// the tape, and the pool's Return refuses pinned tensors. Cleared by
    /// the tape's cleanup walk when the backward pass finishes.
    /// </para>
    /// <para>
    /// PR #347 review: a plain bool unconditionally cleared by every cleanup
    /// path lets one tape unpin tensors a concurrently-active outer tape
    /// still depends on (HVP / nested-tape pattern). Backing this with a
    /// ref-counted int — Increment on assign-true, safe Decrement (no
    /// underflow) on assign-false — keeps the &quot;set true / set false&quot;
    /// call-site API while making overlapping ownership correct: the
    /// tensor stays pinned until every recording tape has cleared its
    /// own pin. The Volatile.Read get + Interlocked.CompareExchange set
    /// keep the path thread-safe for the rare cross-thread tape pattern
    /// (one training thread, a separate inference thread sharing a
    /// parameter tensor).
    /// </para>
    /// </summary>
    internal bool _pinnedByTape
    {
        get => Volatile.Read(ref _pinnedByTapeCount) > 0;
        set
        {
            if (value)
            {
                Interlocked.Increment(ref _pinnedByTapeCount);
            }
            else
            {
                // Safe decrement: never underflow. Cleanup paths visit
                // both inputs (which Record* pinned) AND outputs (which
                // Record* did NOT pin) — and re-visit shared inputs once
                // per record. Each record-then-cleanup pair nets to 0;
                // any extra cleanup calls on an already-zero count are
                // silently absorbed so an unrelated tape's pin survives.
                int current;
                do
                {
                    current = Volatile.Read(ref _pinnedByTapeCount);
                    if (current <= 0) return;
                } while (Interlocked.CompareExchange(ref _pinnedByTapeCount, current - 1, current) != current);
            }
        }
    }

    /// <summary>
    /// The GPU memory management role for this tensor (weight, activation, gradient, etc.).
    /// Used by the GPU memory planner for allocation and eviction decisions.
    /// </summary>
    internal Engines.Gpu.GpuTensorRole _gpuRole;

    /// <summary>
    /// Whether this tensor owns the GPU buffer and should dispose it when the tensor is disposed.
    /// </summary>
    internal bool _ownsGpuBuffer;

    /// <summary>
    /// Sync point for the last GPU write operation on this tensor.
    /// Used by the GPU graph executor to enforce correct ordering.
    /// </summary>
    internal Engines.Gpu.GpuSyncPoint? _lastWriteSync;

    /// <summary>
    /// Cached deferred materializer callback for re-registration after GPU writes.
    /// Stored so MarkModified can invalidate CPU data and set up fresh download.
    /// </summary>
    internal Action<object>? _gpuMaterializerCallback;
    internal object? _gpuMaterializerKey;

    /// <summary>
    /// Gets the GPU buffer for this tensor.
    /// Throws if the tensor is CPU-resident — call <see cref="IsGpuResident"/> first to check,
    /// or use <see cref="Tensor{T}.Gpu()"/> / <see cref="Tensor{T}.To(DeviceInfo)"/> to move to GPU.
    /// </summary>
    public Engines.DirectGpu.IGpuBuffer Buffer =>
        _device != TensorDevice.CPU && _gpuBuffer is not null
            ? _gpuBuffer
            : RetiredBuffer ?? throw new InvalidOperationException("Tensor is not GPU-resident. Call .Gpu() or .To(device) first.");

    // The buffer a release took from this tensor, for an op that release waits for.
    private Engines.DirectGpu.IGpuBuffer? RetiredBuffer => Engines.DirectGpu.BufferRetirement.BufferForRunningOp(
        CoversWholeVector ? _data._deviceState : (Engines.DirectGpu.IDeviceBufferHolder)this);

    /// <summary>
    /// Issue #336: returns the GPU buffer backing this tensor, or null
    /// when the tensor isn't reachable from an active GPU backend. Unlike
    /// <see cref="Buffer"/>, this never throws — callers (cuBLAS-backed
    /// optimizer kernels, custom op dispatchers) get a clean null/non-null
    /// signal they can branch on without try/catch.
    /// <para>
    /// Path priority:
    /// 1. Direct GPU-resident buffer (set by previous GPU op on this tensor).
    /// 2. <see cref="WeightLifetime.GpuPinned"/> / <see cref="WeightLifetime.GpuOffload"/>
    ///    tensor with an <see cref="OffloadDevicePointer"/> — wrapped on
    ///    demand into an <see cref="Engines.DirectGpu.IGpuBuffer"/> by the
    ///    active backend.
    /// 3. CPU-resident with no GPU mapping — returns null.
    /// </para>
    /// </summary>
    /// <returns>The GPU buffer, or null when no GPU mapping exists.</returns>
    /// <summary>
    /// Clears PyTorch-style release marks on this tensor's storage keys. Called when an allocator re-issues the
    /// tensor (or its array) to a new owner: the arena and array pools recycle the objects a released step
    /// intermediate used, and the new owner's data must not inherit the old owner's "released" state.
    /// </summary>
    internal void ClearReleaseMarks()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var array = GetBackingArrayForCacheLookupUnsafe();
        if (array is not null) Helpers.HostSync.ClearReleased(array);
        Helpers.HostSync.ClearReleased(_data);
    }

    public Engines.DirectGpu.IGpuBuffer? TryGetGpuBuffer()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // A buffer another backend placed is not an address the running op's backend may dereference (an OpenCL
        // handle read as a CUDA pointer is a sticky illegal-address fault). Apply the cross-backend policy - the tensor
        // migrates (its foreign binding is dropped and, if it was resident, it is placed on the op's backend) or the op
        // throws - before the handle test below: a WebGPU buffer's native handle is always zero.
        // Foreign implies both an owner and a running op's backend; the patterns state it for the compiler.
        if (_gpuBuffer is not null && _gpuBackend is { } owner && Engines.CrossBackendTensors.IsForeign(owner)
            && Engines.DirectGpu.GpuOpGate.CurrentOpBackend is { } opBackend)
        {
            if (this is not Tensor<T> tensor)
                throw new InvalidOperationException(
                    "This tensor's GPU buffer belongs to a different backend than the running operation.");
            Engines.CrossBackendTensors.Resolve(tensor, owner, opBackend);
            if (_gpuBuffer is not null && Engines.CrossBackendTensors.IsForeign(_gpuBackend))
                throw new InvalidOperationException(
                    "A tensor's GPU buffer is still bound to another backend after the cross-backend migration.");
        }
        if (_gpuBuffer is not null && _gpuBuffer.Handle != IntPtr.Zero)
        {
            // A released step intermediate still names its old buffer object, which the pool may have re-rented to
            // another tensor: handing it out would read or overwrite someone else's data.
            var array = GetBackingArrayForCacheLookupUnsafe();
            if ((array is not null && Helpers.HostSync.IsReleased(array))
                || Helpers.HostSync.IsReleased(_data))
                throw new InvalidOperationException(Engines.DirectGpuTensorEngine.ReleasedIntermediateMessage);
            return _gpuBuffer;
        }
        // GpuPinned / GpuOffload tensors carry a device pointer set by
        // WeightRegistry.RegisterWeight. Wrap it on demand for caller use.
        if (OffloadDevicePointer != IntPtr.Zero
            && (Lifetime == WeightLifetime.GpuPinned
                || Lifetime == WeightLifetime.GpuOffload
                || Lifetime == WeightLifetime.GpuManaged))
        {
            var allocator = WeightRegistry.OffloadAllocator;
            // Only backends implementing IGpuDevicePointerWrapper can
            // produce an IGpuBuffer view onto an externally-owned device
            // pointer. CUDA ships this; other backends fall back to null
            // until they wire their own non-owning buffer types.
            if (allocator is Engines.DirectGpu.IGpuDevicePointerWrapper wrapper)
            {
                // The pointer is an address in the allocator's device context. An op on a backend that cannot
                // dereference it follows the cross-backend policy: refused, or served from the host copy (null here,
                // so the op uploads it to its own backend; the offload allocation itself stays where it is).
                if (Engines.DirectGpu.GpuOpGate.CurrentOpBackend is { } consumer
                    && allocator is Engines.DirectGpu.IGpuOffloadBackendAffinity affinity
                    && !affinity.PointersUsableBy(Engines.CrossBackendTensors.Unwrap(consumer)))
                {
                    if (Engines.AiDotNetEngine.CrossBackendPolicy == Engines.CrossBackendTensorPolicy.Throw)
                        throw Engines.CrossBackendTensors.Reject(
                            $"A {Lifetime} tensor's device memory belongs to {allocator.GetType().Name}, which the operation's "
                            + $"backend ({consumer.BackendName}) cannot address. Run it on the allocator's backend, or set "
                            + "AiDotNetEngine.CrossBackendPolicy to Migrate or MigrateWarn to serve it from the host copy.");
                    return null;
                }
                UploadHostToOffload();
                // By element type where the allocator takes one: the buffer then reports what the tensor holds
                // (double, int, ...) and a typed transfer of it is accepted.
                if (allocator is Engines.DirectGpu.IGpuTypedDevicePointerWrapper typed
                    && Engines.DirectGpu.GpuElementTypes.TryFromClrType<T>(out var elementType)
                    && Engines.DirectGpu.GpuElementTypes.SizeInBytes(elementType) == ElementByteSize())
                    return typed.WrapDevicePointerAsBuffer(OffloadDevicePointer, Length, elementType);
                return wrapper.WrapDevicePointerAsBuffer(
                    OffloadDevicePointer, Length, ElementByteSize());
            }
        }
        return null;
    }

    /// <summary>
    /// Alias for <see cref="TryGetGpuBuffer"/> matching the
    /// <c>AsGpuBuffer&lt;T&gt;()</c> name from issue #336's body. The
    /// behaviour is identical — returns the non-owning IGpuBuffer view
    /// when one exists, or <c>null</c>. Kept as a thin forwarder so
    /// callers can use either spelling.
    /// </summary>
    public Engines.DirectGpu.IGpuBuffer? AsGpuBuffer() => TryGetGpuBuffer();

    /// <summary>Element byte size for the tensor's T parameter — used by
    /// <see cref="TryGetGpuBuffer"/> when wrapping a device pointer for
    /// callers that need the byte count without round-tripping through
    /// <c>Unsafe.SizeOf&lt;T&gt;</c>.</summary>
    internal abstract int ElementByteSize();

    /// <summary>
    /// Gets the GPU memory management role for this tensor.
    /// </summary>
    public Engines.Gpu.GpuTensorRole Role => _gpuRole;

    /// <summary>
    /// Gets or sets the device where this tensor's data resides.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This tells you whether the tensor's data is on the CPU
    /// (regular computer memory) or on the GPU (graphics card memory). When a GPU operation
    /// produces a result, the tensor is marked as GPU-resident. Reading the data from CPU
    /// code triggers a lazy download, and the device changes back to CPU.</para>
    /// </remarks>
    public TensorDevice Device
    {
        get => _device;
        internal set => _device = value;
    }

    /// <summary>
    /// Returns true if this tensor's data is believed to reside on a GPU device.
    /// After CPU materialization (e.g., via AsSpan/GetDataArray), call Cpu()
    /// to update the device state. The tensor does not auto-detect materialization.
    /// </summary>
    public bool IsGpuResident => _device != TensorDevice.CPU;

    /// <summary>
    /// True when this tensor's data physically lives on a GPU right now — either because the device
    /// says so, or because its backing array is still waiting on a deferred download.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="IsGpuResident"/> alone is NOT a reliable answer to "where is my data", because the
    /// two GPU result paths disagree. <c>DeferTensorResult</c> builds its output with
    /// <c>CreateGpuResident</c>, so <see cref="Device"/> is correct there. <c>FinishGpuOp</c> instead
    /// returns a bare array with a deferred materializer registered — the GPU buffer stays resident and
    /// the download has not happened — and the caller wraps that array in a tensor whose device
    /// defaults to CPU. Such a tensor reports CPU while its data is on the device.
    /// </para>
    /// <para>
    /// Kept SEPARATE from <see cref="IsGpuResident"/> rather than folded into it: that property gates
    /// eviction, transfer and residency-assert paths throughout the engine, and widening it would
    /// change their behaviour for reasons unrelated to the question being asked here.
    /// </para>
    /// </remarks>
    public bool HasPendingGpuData
    {
        get
        {
            if (_device != TensorDevice.CPU) return true;
            var live = GetLiveBackingArrayOrNull();
            if (live is not null) return Helpers.HostSync.IsPending(live);
            // A view (offset into a larger array, e.g. a ParameterBuffer parameter) has no live backing array of its
            // own, but its data is the shared array's: when that array has a pending device download -- an optimizer
            // updated the flat parameter buffer on the device -- the view's authoritative copy is on the device too.
            // Reporting false here made callers treat such a parameter as host-current and invalidate it, which
            // dropped the device update for every parameter in the buffer.
            var identity = GetBackingArrayForCacheLookupUnsafe();
            if (identity is not null && Helpers.HostSync.IsPending(identity)) return true;
            return _data is not null && Helpers.HostSync.IsPending(_data);
        }
    }

    /// <summary>
    /// Gets the full device info including device index for multi-GPU scenarios.
    /// Equivalent to PyTorch's <c>tensor.device</c> which returns e.g. <c>device(type='cuda', index=0)</c>.
    /// </summary>
    public DeviceInfo DeviceInfo => new DeviceInfo(Device, _gpuDeviceIndex);

    /// <summary>
    /// The device index for multi-GPU scenarios (0 = first GPU, 1 = second, etc.).
    /// </summary>
    internal int _gpuDeviceIndex;

    /// <summary>
    /// Monotonically increasing version counter. Incremented by in-place mutation operations.
    /// Used by GradientTape to detect when a recorded tensor has been mutated after recording,
    /// which would produce incorrect gradients during the backward pass.
    /// </summary>
    internal int _version;

    /// <summary>
    /// Gets the current mutation version of this tensor.
    /// </summary>
    public int Version => _version;

    /// <summary>Storage-shared cache freshness, including writes made in inference mode.</summary>
    internal int GpuCacheVersion => _storage.GpuCacheVersion;

    /// <summary>
    /// Mutation epoch of the STORAGE this tensor views, shared by every view and alias of it. A cache derived
    /// from a tensor's data must key on this, not on <see cref="Version"/>: Version is per tensor object, so a
    /// write through another view of the same storage (TensorCopy into an alias, an optimizer updating a
    /// parameter through its view) leaves it unchanged, and inference-mode writes skip it. Every
    /// IncrementVersion bumps this epoch, so it misses nothing Version would have caught.
    /// </summary>
    internal int StorageMutationVersion => _storage.GpuCacheVersion;

    /// <summary>
    /// Makes this tensor take <paramref name="source"/>'s storage and layout (shape, strides, storage offset).
    /// </summary>
    /// <remarks>
    /// <para>The primitive behind torch's <c>set_</c>, and the metadata half of the in-place view ops
    /// (<c>squeeze_</c>, <c>t_</c>, <c>transpose_</c>, <c>as_strided_</c>, <c>resize_</c>): their out-of-place form
    /// returns a view of this tensor's storage, and adopting it changes only the layout. Other tensors that view the
    /// old storage keep it, as in torch.</para>
    /// <para>Host data is made current first: this tensor's device binding describes the old layout and is dropped,
    /// and data that lived only on the device would go with it. The next device op uploads the new layout.</para>
    /// </remarks>
    internal void AdoptFrom(TensorBase<T> source)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (source is null) throw new ArgumentNullException(nameof(source));
        if (ReferenceEquals(source, this)) return;
        if (IsSparse || source.IsSparse)
            throw new NotSupportedException("A sparse tensor cannot adopt or donate a dense layout.");

        // Deferred, lazy or paged-out storage first (the raw vector would be empty), then any pending device download
        // into the host array.
        EnsureMaterialized();
        source.EnsureMaterialized();
        _ = _data.AsSpan();
        _ = source._data.AsSpan();

        // Under the source's copy-on-write family lock (when it has one), so a first-write detach cannot swap its
        // storage between the snapshot below and this tensor joining the family that detach moves together.
        var family = source._cowFamily;
        if (family is null)
        {
            bool sameStorage = ReferenceEquals(_storage, source._storage);
            AdoptStorageAndLayout(source);
            // Left the old family only when it left that storage: a layout change over its own (still COW-shared)
            // storage must keep the pending detach.
            if (!sameStorage) _cowFamily = null;
        }
        else family.Adopt(source, this, () => AdoptStorageAndLayout(source));
        IncrementVersion();
    }

    private void AdoptStorageAndLayout(TensorBase<T> source)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        bool sameStorage = ReferenceEquals(_storage, source._storage);
        if (!sameStorage)
        {
            // Acquire before release, as in RebindStorageFrom: source may hold the only other reference.
            source._storage.AddRef();
            var oldStorage = _storage;
            _storage = source._storage;
            oldStorage.Release();
        }
        _data = source._data;
        _shape = (int[])source._shape.Clone();
        Shape = TensorShape.WrapUnsafe(_shape);
        _strides = (int[])source._strides.Clone();
        _rowMajorStridesCache = null;
        _storageOffset = source._storageOffset;
        Length = source.Length;
        IsContiguous = source.IsContiguous;
        // Sharing another tensor's storage makes this a view of it; a layout change over its own storage does not.
        IsView = sameStorage ? IsView || source.IsView : true;
        // Only this tensor's OWN binding goes. With the source's vector adopted, the whole-vector binding properties
        // (_gpuBuffer, _gpuBackend, ...) address the vector's shared device state, which describes the same bytes in the
        // same layout and belongs to the source too: clearing through them stripped the source's buffer.
        _viewGpuBuffer = null;
        _viewGpuBufferIsStorageOrder = false;
        _viewGpuBackend = null;
        _viewGpuBufferVersion = -1;
        _viewGpuBufferIsSplitComplex = false;
        _viewGpuBufferContainsRawInt32 = false;
        _ownsGpuBuffer = false;          // never the owner of a buffer it adopted
        _device = TensorDevice.CPU;      // the host data was made current above
    }

    private void InvalidateGpuBindingAfterStorageReplacement()
    {
        _gpuBuffer = null;
        _gpuBackend = null;
        _gpuBufferVersion = -1;
        // The split-complex flag describes the LAYOUT of the buffer just dropped
        // ([real plane][imaginary plane] rather than one element per slot), so it
        // must not outlive it: a later upload allocates an ordinary interleaved
        // buffer, and a stale marker would make GetOrAllocateSplitComplexBuffers
        // read its first half as real and its second as imaginary.
        _gpuBufferIsSplitComplex = false;
        // Same argument, same lifetime, different marker: this one says the buffer just dropped held
        // RAW int32 bits rather than the usual one-float-per-element encoding. Only
        // Tensor<int>.FromGpuBuffer ever sets it, and only GetOrAllocateInt32IndexBuffer reads it —
        // to hand the buffer to a raw-int32 consumer UNCONVERTED. A rebind leaves _device alone, so
        // the tensor stays GPU-resident with no buffer; the next GetOrAllocateBuffer uploads an
        // ordinary float-format one, and a marker that outlived its buffer would route those floats
        // to that consumer as though their bit patterns were indices.
        _gpuBufferContainsRawInt32 = false;
        _gpuBufferContainsRawInt64 = false;
    }

    /// <summary>
    /// Records that this tensor's data was written from outside the library, for example through the memory passed
    /// to <see cref="Tensor{T}.FromMemory(System.Memory{T}, int[])"/> or by an optimizer that updates raw parameter
    /// arrays.
    /// </summary>
    /// <remarks>
    /// The library keeps data derived from a tensor's contents (device copies of weights, packed or transposed
    /// kernels, the version autograd checks against in-place changes) and refreshes it when the tensor's own
    /// operations write. A write it did not make is invisible to it until this is called; without it the next
    /// operation can use the old values.
    /// </remarks>
    public void MarkModified() => IncrementVersion();

    /// <summary>
    /// Increments the version counter. Called by in-place operations to signal mutation.
    /// </summary>
    /// <remarks>
    /// When an <see cref="Engines.Autodiff.InferenceModeScope{T}"/> is
    /// active on the calling thread, the bump is skipped — mutation
    /// is legal in inference mode and skipping the bump avoids
    /// false-positive version-mismatch errors in code paths that
    /// captured the version before entering the scope. The
    /// type-erased <c>InferenceModeFlag.IsActive</c> check is a
    /// single boolean read so the cost on the non-inference hot
    /// path is one branch.
    /// </remarks>
    internal void IncrementVersion()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        _storage.IncrementGpuCacheVersionIfTracked();
        NoteDerivedCacheWrite();
        // A host-side mutation leaves the shared device copy stale, for every view of this vector. (Under inference
        // mode the version does not advance, which used to leave a stale device copy looking current.)
        // Every view writes into the SAME data vector, so a write through an offset or strided view leaves the shared
        // device copy stale too: invalidating only the view's own slot let the whole tensor and every other view keep
        // reading the pre-write device data. A partial view also drops its own contiguous copy.
        if (_data._deviceState is { } shared) shared.DeviceValid = false;
        if (!CoversWholeVector) _viewGpuBufferVersion = -1;
        if (Engines.Autodiff.InferenceModeFlag.IsActive)
        {
            // Inference mode: in-place mutation is legal and the
            // version counter must not advance, otherwise outer code
            // that recorded a Version snapshot before the scope
            // entered would observe a phantom mutation.
            UniformFillValue = null;
            return;
        }
        System.Threading.Interlocked.Increment(ref _version);
        UniformFillValue = null; // Invalidate: tensor data no longer uniform after mutation
    }

    /// <summary>
    /// Invalidates CPU caches of forms derived from this tensor's backing array (transposed convolution kernels, packed
    /// GEMM panels), which are keyed by the array's identity: a write in place must not leave them serving the old
    /// values. One volatile read while no such cache has seen any array.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void NoteDerivedCacheWrite()
    {
        // Any offset: a write through a view changes the whole array's contents as a cache key sees them.
        _data.NoteDerivedCacheWrite();
    }

    /// <summary>
    /// Gets the sync point for the last GPU write operation on this tensor.
    /// </summary>
    public Engines.Gpu.GpuSyncPoint? LastWriteSync => _lastWriteSync;

    /// <summary>
    /// Whether the GPU data has been modified since the last CPU synchronization.
    /// True when a GPU operation writes to this tensor; false after CPU data is downloaded.
    /// </summary>
    public bool IsDirty { get; internal set; }

    /// <summary>
    /// When non-null, indicates this tensor was created by a uniform Fill operation and
    /// every element has this value. Backward kernels can use the scalar directly instead
    /// of reading N identical elements from memory (saves bandwidth for fused backward paths).
    /// Reset to null by any non-fill mutation.
    /// </summary>
    internal double? UniformFillValue
    {
        get => _cold?.UniformFillValue;
        set { if (value is null && _cold is null) return; Cold().UniformFillValue = value; }
    }


    /// <summary>
    /// Waits for all pending GPU operations on this tensor to complete.
    /// Call this before reading GPU results to ensure correctness.
    /// </summary>
    public void Synchronize()
    {
        if (_lastWriteSync is { IsComplete: false })
            _lastWriteSync.Wait();
    }

    /// <summary>
    /// Marks this tensor as modified by a GPU operation.
    /// Increments the version counter, stores the sync point for the write fence,
    /// and sets IsDirty so the next CPU read triggers a fresh download.
    /// </summary>
    internal void MarkModified(Engines.Gpu.GpuSyncPoint? syncPoint)
    {
        // The op wrote into a buffer a release took from this tensor meanwhile: bound again, it keeps the newest values,
        // and the release leaves it alone.
        if (_data._deviceState is { Buffer: null } released && CoversWholeVector && RetiredBuffer is { } written)
        {
            released.Buffer = written;
            released.Backend = Engines.DirectGpu.GpuOpGate.CurrentOpBackend;
        }
        IncrementVersion();
        IsDirty = true;
        var previous = _lastWriteSync;
        _lastWriteSync = syncPoint;
        if (previous is not null && !ReferenceEquals(previous, syncPoint))
            previous.Dispose();

        // Re-register deferred materializer so next CPU read downloads fresh GPU data
        if (_gpuMaterializerCallback is not null && _gpuMaterializerKey is not null)
            Helpers.HostSync.Register(_gpuMaterializerKey, _gpuMaterializerCallback);
        else if (_gpuBuffer is null)
            ArmOffloadDownload();
    }

    // A GpuPinned / GpuOffload / GpuManaged tensor keeps its managed array beside the pinned (device-mapped) buffer the
    // kernels read and write through TryGetGpuBuffer. The two were never reconciled: a host write never reached the
    // kernel, and a kernel's result never reached a host read, so an optimizer moment read back as its initial zeros and a
    // loaded state was never seen by the device. The host array is the copy until a device write; from then the pinned
    // buffer is, until a host read downloads it.
    private bool _offloadDeviceAhead;

    // Raw-byte mirroring needs the pinned buffer to hold this tensor's elements in their own layout: a whole, unsliced
    // tensor registered in the native encoding (bf16 / int8 stores re-encode, and their byte count differs).
    private bool OffloadMirrorsHostArray(out T[]? array)
    {
        array = null;
        if (OffloadHostPointer == IntPtr.Zero || _storageOffset != 0 || !IsContiguous) return false;
        if (OffloadByteCount != (long)Length * ElementByteSize()) return false;
        array = GetBackingArrayForCacheLookupUnsafe();
        return array is not null && array.Length == Length;
    }

    /// <inheritdoc/>
    void IStreamingDroppable.DetachOffload()
    {
        OffloadHostPointer = IntPtr.Zero;
        OffloadDevicePointer = IntPtr.Zero;
        OffloadOpaqueHandle = null;
        OffloadByteCount = 0;
        OffloadRegistryHandle = -1;
        Volatile.Write(ref _offloadDeviceAhead, false);
    }

    /// <inheritdoc/>
    void IStreamingDroppable.PreserveOffloadedResults()
    {
        if (!Volatile.Read(ref _offloadDeviceAhead)) return;
        if (OffloadMirrorsHostArray(out var array) && array is not null)
        {
            // The armed HostSync callback then finds the buffer gone and does nothing.
            DownloadOffloadToHost(array);
            return;
        }

        // A device write was armed against a layout this tensor no longer mirrors: nothing safe to copy back, and a
        // host read would return values older than the device's. Fail that read instead of answering it stale.
        throw new InvalidOperationException(
            "A GPU-offloaded tensor holds device results that cannot be copied back to its host array, so freeing its " +
            "offload buffer would lose them. Read the tensor before unregistering it.");
    }

    /// <inheritdoc/>
    void IStreamingDroppable.ReleaseUnpreservedOffloadResults()
    {
        if (!Volatile.Read(ref _offloadDeviceAhead)) return;
        // The same two keys a released step intermediate marks (see DirectGpuTensorEngine): host reads reach the
        // data through either, and Release also drops the armed download so nothing reads the freed buffer.
        if (GetBackingArrayForCacheLookupUnsafe() is { } array) Helpers.HostSync.Release(array, OffloadResultsLostMessage);
        Helpers.HostSync.Release(_data, OffloadResultsLostMessage);
        Volatile.Write(ref _offloadDeviceAhead, false);
    }

    internal const string OffloadResultsLostMessage =
        "This GPU-offloaded tensor's device results were freed by WeightRegistry.Reset before they could be copied " +
        "back to its host array, so its host values are stale. Read the tensor before resetting the registry.";

    private unsafe void UploadHostToOffload()
    {
        if (Volatile.Read(ref _offloadDeviceAhead) || !OffloadMirrorsHostArray(out var array) || array is null) return;
        Unsafe.CopyBlockUnaligned(
            ref Unsafe.AsRef<byte>((void*)OffloadHostPointer),
            ref Unsafe.As<T, byte>(ref array[0]),
            checked((uint)OffloadByteCount));
    }

    private void ArmOffloadDownload()
    {
        if (!OffloadMirrorsHostArray(out var array) || array is null) return;
        Volatile.Write(ref _offloadDeviceAhead, true);
        var owner = new WeakReference<TensorBase<T>>(this);
        Helpers.HostSync.Register(array, key =>
        {
            if (owner.TryGetTarget(out var tensor)) tensor.DownloadOffloadToHost((T[])key);
        });
    }

    private unsafe void DownloadOffloadToHost(T[] array)
    {
        // The kernel that wrote the pinned buffer may still be running.
        Synchronize();
        if (OffloadHostPointer != IntPtr.Zero && array.Length == Length
            && OffloadByteCount == (long)Length * ElementByteSize())
        {
            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<T, byte>(ref array[0]),
                ref Unsafe.AsRef<byte>((void*)OffloadHostPointer),
                checked((uint)OffloadByteCount));
        }
        Volatile.Write(ref _offloadDeviceAhead, false);
    }

    /// <summary>
    /// Whether this tensor's data is contiguous in memory (row-major with no gaps).
    /// When true, raw span/array access is safe. When false, Contiguous() must be called
    /// before passing to BLAS/SIMD operations.
    /// </summary>
    public bool IsContiguous { get; private set; }

    /// <summary>
    /// Lifetime / placement hint for the issue-#276 large-model memory paths.
    /// <see cref="WeightLifetime.Default"/> ⇒ regular allocation, GC-bound;
    /// <see cref="WeightLifetime.Streaming"/> ⇒ register with the streaming pool;
    /// <see cref="WeightLifetime.GpuOffload"/> ⇒ allocate from pinned-host pool;
    /// <see cref="WeightLifetime.GpuManaged"/> ⇒ allocate from unified-memory pool.
    /// Default is <see cref="WeightLifetime.Default"/> — only weights tagged
    /// otherwise hit the offload / streaming dispatch.
    /// </summary>
    public WeightLifetime Lifetime { get; set; } = WeightLifetime.Default;

    /// <summary>
    /// Streaming-pool handle when <see cref="Lifetime"/> is
    /// <see cref="WeightLifetime.Streaming"/>. -1 means "not registered".
    /// Owned by <see cref="WeightRegistry"/>; user code reads but doesn't
    /// mutate (the setter is internal so external code can't unilaterally
    /// invalidate the pool's bookkeeping).
    /// </summary>
    public long StreamingPoolHandle
    {
        get => _cold?.StreamingPoolHandle ?? -1;
        internal set { if (value == -1 && _cold is null) return; Cold().StreamingPoolHandle = value; }
    }

    /// <summary>
    /// Bytes the streaming pool has pre-reserved against its budget on
    /// behalf of this tensor between <c>WeightRegistry.AllocateStreaming</c>
    /// and the matching <c>WeightRegistry.RegisterWeight</c>. Used to
    /// prevent a TOCTOU race where two concurrent allocate-then-register
    /// flows both pass the pre-allocate eviction gate but together push
    /// resident bytes past budget before either Register lands. Owned by
    /// <see cref="WeightRegistry"/>; setter is internal so external code
    /// can't desync the pool's <c>_reservedBytes</c> bookkeeping.
    /// </summary>
    internal long StreamingReservedBytes
    {
        get => _cold?.StreamingReservedBytes ?? 0;
        set { if (value == 0 && _cold is null) return; Cold().StreamingReservedBytes = value; }
    }

    /// <summary>
    /// Issue #430: indicates that <see cref="WeightRegistry.RegisterWeight{T}"/>
    /// registered this tensor with the streaming pool but the in-memory storage
    /// drop was deferred because the storage refcount was &gt; 1 at register
    /// time (a peer view, typically the autodiff tape's input capture, held
    /// the second reference). The GC-heap storage stays live so the peer's
    /// reads continue to see valid data; the pool also holds the serialized
    /// snapshot under <see cref="StreamingPoolHandle"/>. On the next call to
    /// <see cref="WeightRegistry.TryFinalizeDeferredDrop{T}"/> (typically at
    /// the end of the training step, after backward releases tape captures)
    /// the drop is retried and this flag clears on success.
    /// <para>
    /// Lifecycle:
    /// <list type="bullet">
    ///   <item><c>false</c> by default; remains <c>false</c> on normal
    ///     RegisterWeight (refcount == 1, drop succeeds inline).</item>
    ///   <item>set to <c>true</c> by <c>RegisterWeight</c> when refcount &gt; 1.</item>
    ///   <item>cleared by <c>TryFinalizeDeferredDrop</c> when the drop
    ///     finally succeeds.</item>
    /// </list>
    /// </para>
    /// </summary>
    internal bool StreamingDropDeferred
    {
        get => _cold?.StreamingDropDeferred ?? false;
        set { if (!value && _cold is null) return; Cold().StreamingDropDeferred = value; }
    }

    /// <summary>
    /// How this tensor's bytes are encoded in the streaming pool's backing store:
    /// 0 = native (fp32/fp64/etc. raw), 1 = bf16 (2x smaller, decoded back to T on
    /// restore). Set by <see cref="WeightRegistry.RegisterWeight{T}"/> from the
    /// resolved <see cref="StreamingStoreDtype"/> policy; read by
    /// <see cref="RestoreStorageFromBytes"/> so it knows whether to widen bf16 → T.
    /// </summary>
    internal byte StreamingStoreEncoding
    {
        get => _cold?.StreamingStoreEncoding ?? 0;
        set { if (value == 0 && _cold is null) return; Cold().StreamingStoreEncoding = value; }
    }

    /// <summary>
    /// GPU offload allocation handle when <see cref="Lifetime"/> is
    /// <see cref="WeightLifetime.GpuOffload"/> or
    /// <see cref="WeightLifetime.GpuManaged"/>. Owned by
    /// <see cref="WeightRegistry"/>; setter is internal.
    /// </summary>
    public IntPtr OffloadDevicePointer
    {
        get => _cold?.OffloadDevicePointer ?? IntPtr.Zero;
        internal set { if (value == IntPtr.Zero && _cold is null) return; Cold().OffloadDevicePointer = value; }
    }

    /// <summary>Host-visible pointer for the offload allocation. Some
    /// backends (CUDA pinned, HIP HostMalloc) return host==device while
    /// others (Vulkan, OpenCL pinned) return distinct host and device
    /// pointers. The allocator's <c>_live</c> dictionary keys by
    /// HostPointer, so we must persist it separately to reconstruct the
    /// full <see cref="Engines.DirectGpu.GpuOffloadHandle"/> at free time
    /// — using DevicePointer as the host arg silently fails the
    /// allocator's TryRemove and leaks the allocation.</summary>
    public IntPtr OffloadHostPointer
    {
        get => _cold?.OffloadHostPointer ?? IntPtr.Zero;
        internal set { if (value == IntPtr.Zero && _cold is null) return; Cold().OffloadHostPointer = value; }
    }

    /// <summary>Backend-specific opaque handle paired with
    /// <see cref="OffloadDevicePointer"/> (e.g. cl_mem for OpenCL,
    /// VkDeviceMemory for Vulkan). Owned by <see cref="WeightRegistry"/>.</summary>
    public object? OffloadOpaqueHandle
    {
        get => _cold?.OffloadOpaqueHandle;
        internal set { if (value is null && _cold is null) return; Cold().OffloadOpaqueHandle = value; }
    }

    /// <summary>Total bytes of the offload allocation. Used by
    /// <see cref="WeightRegistry.UnregisterWeight"/> when reconstructing
    /// the <see cref="Engines.DirectGpu.GpuOffloadHandle"/> for the free
    /// path — element-size × Length is unsafe when T is a managed type
    /// without a stable Marshal.SizeOf.</summary>
    public long OffloadByteCount
    {
        get => _cold?.OffloadByteCount ?? 0;
        internal set { if (value == 0 && _cold is null) return; Cold().OffloadByteCount = value; }
    }

    /// <summary>
    /// Registry-owned identity for the allocator/handle pair that created this tensor's offload
    /// allocation. The registry, rather than the current process-wide allocator, owns the free path.
    /// </summary>
    internal long OffloadRegistryHandle
    {
        get => _cold?.OffloadRegistryHandle ?? -1;
        set { if (value == -1 && _cold is null) return; Cold().OffloadRegistryHandle = value; }
    }

    /// <summary>
    /// Whether this tensor is a view into another tensor's storage.
    /// Views share memory — mutations through one view are visible in others.
    /// </summary>
    public bool IsView { get; private set; }

    /// <summary>
    /// Whether this tensor uses sparse storage (COO, CSR, or CSC format).
    /// When true, the backing data contains only non-zero values — its length
    /// is less than the logical element count (product of shape dimensions).
    /// Dense operations must check this flag and dispatch to sparse kernels.
    /// </summary>
    /// <remarks>
    /// <para>This follows the PyTorch model where <c>tensor.is_sparse</c> indicates
    /// the storage layout. Sparse tensors inherit the full Tensor interface but
    /// store data efficiently for matrices with many zero elements.</para>
    /// </remarks>
    public bool IsSparse { get; }

    // ================================================================
    // Cached derived values
    // ================================================================

    /// <summary>
    /// Pre-computed row-major strides for logical flat index decomposition.
    /// Cached to avoid recomputing in hot paths (FlatIndexToStorageIndex, ToArray, etc.).
    /// </summary>
    private int[]? _rowMajorStridesCache;
    internal int[] RowMajorStrides => _rowMajorStridesCache ??= ComputeRowMajorStrides(_shape);

    /// <summary>
    /// Provides numeric operations for the tensor's element type.
    /// </summary>
    protected static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets the global execution engine for vector operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    // ================================================================
    // Public properties
    // ================================================================

    /// <summary>
    /// Gets the shape (dimensions) of the tensor as an immutable wrapper.
    /// Use Shape[i] for element access, Shape.Span for zero-copy iteration.
    /// </summary>
    public TensorShape Shape { get; private set; }

    /// <summary>
    /// Gets the total number of logical elements in this tensor (product of all shape dimensions).
    /// For views, this is the view's element count, not the underlying storage size.
    /// </summary>
    public int Length { get; private set; }

    /// <summary>
    /// Gets the rank (number of dimensions) of the tensor.
    /// </summary>
    public int Rank => _shape.Length;

    /// <summary>
    /// Number of per-row scales in the int8 streaming store = output channels. A 2-D Linear
    /// weight is logically [in, out]; it's stored TRANSPOSED as [out, in] so it feeds the int8
    /// GEMM directly, so the row/scale count is the OUTPUT dim (<c>_shape[1]</c>). Higher-rank
    /// weights store per-leading-dim (no transpose); vectors quantize per-tensor (1 row). Both
    /// the encode (WeightRegistry) and decode (RestoreStorageFromBytes) sides read this from the
    /// same shape, so the scale layout is consistent.
    /// </summary>
    internal int Int8QuantRows => _shape.Length == 2 ? _shape[1] : (_shape.Length > 2 ? _shape[0] : 1);

    /// <summary>True when the int8 store transposes this weight (a 2-D Linear weight [in,out]
    /// stored as [out,in]); the decode/dequant paths must transpose back to the logical shape.</summary>
    internal bool Int8StoreTransposed => _shape.Length == 2;

    /// <summary>
    /// Gets the pre-computed strides for each dimension as a read-only span.
    /// </summary>
    public ReadOnlySpan<int> Strides => _strides;

    // ================================================================
    // Internal data access (same-assembly only)
    // ================================================================

    /// <summary>
    /// Gets the underlying data as a Memory&lt;T&gt; for GPU transfer and pinning.
    /// Throws for non-contiguous views — call Contiguous() first.
    /// </summary>
    internal Memory<T> Memory
    {
        get
        {
            // Same auto-materialization guard as AsSpan / AsWritableSpan: a lazy
            // node is realized and a paged-out streaming weight is rehydrated
            // before its backing storage is handed out. .Memory / .Data are the
            // accessors engine + layer code (e.g. SelfAttentionLayer.Forward) use
            // to reach the buffer, so without this gate a dropped streaming weight
            // would Slice empty storage and throw. See EnsureMaterialized.
            EnsureMaterialized(forWrite: true);
            // .Memory / .Data hand out a WRITABLE Memory<T> over the storage (engine + layer code
            // mutate through it), so privatize first if this is a shared COW clone. No-op otherwise.
            EnsureOwnedForWrite();

            if (!IsContiguous)
                throw new InvalidOperationException(
                    "Cannot get contiguous Memory from a non-contiguous tensor view. Call Contiguous() first.");
            if (_storageOffset == 0 && _storage.Length == Length)
                return _storage.AsMemory();
            return _storage.AsMemory().Slice(_storageOffset, Length);
        }
    }

    /// <summary>
    /// Shorthand alias for Memory — used by engine code.
    /// </summary>
    internal Memory<T> Data => Memory;

    /// <summary>
    /// <see cref="Data"/> without the escape mark: for engine code that keeps this tensor alive while it uses the memory
    /// (<see cref="KeepAliveScope"/>) and does not let the memory outlive that scope, so a large result stays
    /// recyclable once nothing references it.
    /// </summary>
    internal Memory<T> DataUnmarked
    {
        get
        {
            EnsureMaterialized(forWrite: true);
            EnsureOwnedForWrite();
            if (!IsContiguous)
                throw new InvalidOperationException(
                    "Cannot get contiguous Memory from a non-contiguous tensor view. Call Contiguous() first.");
            if (_storageOffset == 0 && _storage.Length == Length)
                return _storage.AsMemoryUnmarked();
            return _storage.AsMemoryUnmarked().Slice(_storageOffset, Length);
        }
    }

    /// <summary>
    /// COW Stage 2 (#624): a READ-ONLY <see cref="ReadOnlyMemory{T}"/> view of the backing store
    /// that does <b>not</b> privatize a copy-on-write clone — the <see cref="Memory"/>/<see cref="Data"/>
    /// counterpart for engine INPUT operands passed to read-only-typed parameters (e.g.
    /// <c>MatrixMultiplyHelper.TryGemm</c>'s <see cref="ReadOnlyMemory{T}"/> a/b). Same materialization
    /// guard as <see cref="Memory"/>; identical to it for every non-COW tensor. The caller contract is
    /// read-only — routing a write through this would corrupt a COW peer.
    /// </summary>
    internal ReadOnlyMemory<T> ReadOnlyData
    {
        get
        {
            EnsureMaterialized();
            if (!IsContiguous)
                throw new InvalidOperationException(
                    "Cannot get contiguous Memory from a non-contiguous tensor view. Call Contiguous() first.");
            if (_storageOffset == 0 && _storage.Length == Length)
                return _storage.AsReadOnlyMemory();
            return _storage.AsReadOnlyMemory().Slice(_storageOffset, Length);
        }
    }

    /// <summary>
    /// <see cref="ReadOnlyData"/> without the escape mark, under the same rule as <see cref="DataUnmarked"/>: the caller
    /// keeps this tensor alive while it uses the memory and does not let the memory outlive that scope.
    /// </summary>
    internal ReadOnlyMemory<T> ReadOnlyDataUnmarked
    {
        get
        {
            EnsureMaterialized();
            if (!IsContiguous)
                throw new InvalidOperationException(
                    "Cannot get contiguous Memory from a non-contiguous tensor view. Call Contiguous() first.");
            if (_storageOffset == 0 && _storage.Length == Length)
                return _storage.AsReadOnlyMemoryUnmarked();
            return _storage.AsReadOnlyMemoryUnmarked().Slice(_storageOffset, Length);
        }
    }

    // ================================================================
    // Constructors
    // ================================================================

    /// <summary>
    /// Initializes a new tensor with the specified shape (all elements zero-initialized).
    /// </summary>
    protected TensorBase(params int[] shape)
    {
        if (shape == null) throw new ArgumentNullException(nameof(shape));
        ValidateShape(shape);
        _shape = (int[])shape.Clone();
        Shape = TensorShape.WrapUnsafe(_shape);
        _strides = ComputeRowMajorStrides(shape);
        _storageOffset = 0;
        IsContiguous = true;
        IsView = false;
        int totalSize = ComputeProduct(shape);
        Length = totalSize;
        _data = new Vector<T>(totalSize);
        _storage = new TensorStorage<T>(_data);
    }

    /// <summary>
    /// Shape-only construction: metadata is set, storage is NOT allocated. The buffer appears, and
    /// <paramref name="initializer"/> runs, on the first access to the tensor's values.
    /// </summary>
    /// <param name="shape">Logical shape. <c>Length</c>, <c>Rank</c> and strides are exact immediately.</param>
    /// <param name="initializer">
    /// Fill to apply once, when storage is first created. Null leaves the buffer zeroed. Runs
    /// exactly once even under concurrent first access.
    /// </param>
    /// <param name="deferred">Discriminator; always <see langword="true"/> at the call site.</param>
    /// <remarks>
    /// Everything above the allocation is metadata, which is why this can exist: only
    /// <c>_data = new Vector&lt;T&gt;(totalSize)</c> costs memory. Keeping the initializer with the
    /// tensor rather than running it eagerly is what makes deferral useful — a layer's He/Xavier
    /// fill would otherwise touch the buffer immediately and allocate anyway.
    /// </remarks>
    private protected TensorBase(int[] shape, Action<TensorBase<T>>? initializer, bool deferred)
    {
        if (shape == null) throw new ArgumentNullException(nameof(shape));
        if (!deferred) throw new ArgumentException("Use the allocating constructor.", nameof(deferred));
        ValidateShape(shape);
        _shape = (int[])shape.Clone();
        Shape = TensorShape.WrapUnsafe(_shape);
        _strides = ComputeRowMajorStrides(shape);
        _storageOffset = 0;
        IsContiguous = true;
        IsView = false;
        Length = ComputeProduct(shape);

        // Empty storage is the signal. `_data.Length != Length` is already how this file tests
        // "not resident" for a paged-out streaming weight, so the deferred branch in
        // EnsureMaterialized reuses the existing condition rather than adding a parallel one.
        _data = Vector<T>.Empty();
        _storage = new TensorStorage<T>(_data);
        _deferredInitializer = initializer;
        _storageDeferred = true;
        // Lifetime is a mutable placement hint for the pool; set here for diagnostics
        // only. It is NOT the materialization discriminator — the immutable
        // _storageDeferred flag is, so a caller flipping Lifetime to Default/Streaming
        // cannot strand this tensor on empty, never-materialized storage.
        Lifetime = WeightLifetime.Deferred;
    }

    /// <summary>
    /// Gives a shape-only probe tensor the layout of a view (strides, offset): a reshape, narrow, transpose or other
    /// view of a probe value is itself a probe value with no storage, but downstream ops still see whether it is
    /// contiguous, exactly as they would in the trace the plan was compiled from.
    /// </summary>
    private protected void SetProbeViewLayout(int[] strides, int storageOffset)
    {
        _strides = (int[])strides.Clone();
        _storageOffset = storageOffset;
        IsView = true;
        IsContiguous = CheckContiguous(_shape, _strides);
        _probeView = true;
    }

    // A view of a probe value (SetProbeViewLayout): never materializable, whatever its LazySource.
    private bool _probeView;

    /// <summary>
    /// Marks a shape-only tensor as a probe value an op produced outside a recorded node (a side output such as
    /// LayerNorm's mean): reading it aborts the probe like reading any recorded probe value.
    /// </summary>
    private protected void MarkProbeStandIn() => _probeView = true;

    /// <summary>Whether this is a probe stand-in (<see cref="SetProbeViewLayout"/>, <see cref="MarkProbeStandIn"/>).</summary>
    private protected bool IsProbeView => _probeView;

    /// <summary>Fill to run when deferred storage is first created; cleared once applied.</summary>
    private Action<TensorBase<T>>? _deferredInitializer;

    /// <summary>
    /// Guards the one-time deferred allocation against concurrent first access. Created on first use: only deferred
    /// weights take it, and every tensor (each op result) would otherwise allocate one.
    /// </summary>
    private object? _deferredLock;

    /// <summary>
    /// Set only once the buffer exists AND the initializer has finished. Storage presence alone is
    /// not a safe ready signal: it is published before the fill runs, so a second thread that
    /// tested residency would skip the lock and read a half-initialized buffer.
    /// </summary>
    private volatile bool _deferredReady;

    /// <summary>
    /// Immutable discriminator: true iff this tensor was constructed with deferred storage.
    /// Set once in the deferred constructor and never cleared, so it cannot be defeated by a
    /// caller mutating the public <see cref="Lifetime"/> hint. Materialization gates on this,
    /// not on <c>Lifetime</c>.
    /// </summary>
    private readonly bool _storageDeferred;

    /// <summary>
    /// True only while the outermost deferred initializer is running. The fill writes through
    /// this tensor's own indexer, which re-enters <see cref="MaterializeDeferredStorage"/> on the
    /// same (lock-holding) thread; that nested call returns without publishing readiness, so a
    /// half-filled buffer is never observable as ready. Guarded by <see cref="_deferredLock"/>.
    /// </summary>
    private bool _deferredInProgress;

    /// <summary>
    /// Captured failure from a deferred initializer. Once set, every subsequent value access
    /// rethrows it rather than rerunning a partial fill or marking the buffer ready.
    /// Guarded by <see cref="_deferredLock"/>.
    /// </summary>
    private Exception? _deferredFailure;

    /// <summary>
    /// True while this tensor knows its shape but owns no storage. Reading <c>Length</c>,
    /// <c>Shape</c> or <c>Rank</c> keeps it that way; touching values does not.
    /// </summary>
    public bool IsStorageDeferred
        => _storageDeferred && !_deferredReady;

    /// <summary>
    /// Allocates deferred storage and applies the pending initializer, exactly once.
    /// </summary>
    private void MaterializeDeferredStorage()
    {
        // A probe output is a shape-only stand-in for a value the probe never computes. An op that reaches for
        // its storage directly (bypassing the lazy-realization check) would otherwise read zeros and execute
        // eagerly against them, so the probe aborts exactly as a realization would.
        if (GraphMode.IsProbe && LazySource is ILazyNode probeNode && !probeNode.IsRealized)
            throw new ObjectiveProbeAbortedException(probeNode.OpName);
        if (_probeView && GraphMode.IsProbe)
            throw new ObjectiveProbeAbortedException(LazySource?.OpName ?? "view");
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        lock (System.Threading.LazyInitializer.EnsureInitialized(ref _deferredLock)!)
        {
            // Re-check inside the lock: another thread may have finished while we waited.
            if (_deferredReady) return;

            // Re-entrant call from inside the initializer (same thread — the lock is reentrant).
            // Storage is installed below before the fill runs; the outermost call owns publishing
            // readiness, so return without touching _deferredReady. Without this guard the nested
            // call would mark the tensor ready while the outer fill is only partway done, letting
            // another thread read a half-initialized buffer.
            if (_deferredInProgress) return;

            // A previous initializer attempt threw. Do not rerun a partial fill or silently mark
            // the buffer ready — surface the original failure on every subsequent access.
            if (_deferredFailure is not null)
                throw new InvalidOperationException(
                    "Deferred tensor storage initialization failed on an earlier access; " +
                    "the buffer is only partially initialized.", _deferredFailure);

            if (_data.Length != Length)
            {
                var fresh = new Vector<T>(Length);
                var old = _storage;
                _data = fresh;
                _storage = new TensorStorage<T>(_data);
                old.Release();
            }

            // Cleared BEFORE running so the re-entrant nested call (the initializer writes through
            // this tensor's indexer) sees no pending fill; _deferredInProgress makes that nested
            // call a clean no-op that does not publish readiness.
            var init = _deferredInitializer;
            _deferredInitializer = null;

            if (init is not null)
            {
                _deferredInProgress = true;
                try
                {
                    init.Invoke(this);
                }
                catch (Exception ex)
                {
                    // Cache and rethrow: the buffer is only partially filled, so it must never
                    // become observable as ready, and later accesses must see this failure.
                    _deferredFailure = ex;
                    throw;
                }
                finally
                {
                    _deferredInProgress = false;
                }
            }

            // Published last, only from inside the lock and only after the outermost initializer
            // completed successfully, so no other thread observes the tensor as ready early.
            _deferredReady = true;
        }
    }

    /// <summary>
    /// Zero-copy, NON-tape-recording in-place reshape used ONLY by the
    /// <see cref="AiDotNet.Tensors.Helpers.TensorArena"/> reuse path (AiDotNet #1804).
    /// The arena's tensor ring buckets pooled buffers by element COUNT, so a buffer
    /// first handed out as e.g. [B,L] can be re-issued for an [L,B] request of the same
    /// count on the post-Reset reuse path; the caller fully overwrites the buffer, so only
    /// the shape / stride metadata must be swapped to the requested shape. Requires a
    /// contiguous, offset-0 buffer with a MATCHING element count (always true for arena
    /// scratch). Unlike the public <c>Reshape</c>, this does NOT allocate a new wrapper and
    /// does NOT record a Reshape node on the active gradient tape, so it is safe to call
    /// mid-forward without corrupting autodiff. Element count is asserted by the caller
    /// (same ring bucket) so no re-validation is done here.
    /// </summary>
    internal void ArenaReshapeInPlace(int[] newShape)
    {
        _shape = (int[])newShape.Clone();
        Shape = TensorShape.WrapUnsafe(_shape);
        _strides = ComputeRowMajorStrides(_shape);
        _rowMajorStridesCache = null;
        _storageOffset = 0;
        IsContiguous = true;
    }

    /// <summary>
    /// Initializes a new tensor with the specified data and shape.
    /// </summary>
    protected TensorBase(IEnumerable<T> data, params int[] shape)
    {
        if (shape == null) throw new ArgumentNullException(nameof(shape));
        ValidateShape(shape);
        _shape = (int[])shape.Clone();
        Shape = TensorShape.WrapUnsafe(_shape);
        _strides = ComputeRowMajorStrides(shape);
        _storageOffset = 0;
        IsContiguous = true;
        IsView = false;
        if (data is T[] array)
            _data = Vector<T>.WrapMemory(array);
        else
            _data = new Vector<T>(data);
        int expectedSize = ComputeProduct(shape);
        Length = expectedSize;
        if (_data.Length != expectedSize)
            throw new ArgumentException("The number of values does not match the specified shape.");
        _storage = new TensorStorage<T>(_data, shareExternalGpuCacheEpoch: data is T[]);
    }

    /// <summary>
    /// Initializes a new tensor with an existing Vector (zero-copy).
    /// </summary>
    protected TensorBase(Vector<T> data, int[] shape)
    {
        if (shape == null) throw new ArgumentNullException(nameof(shape));
        ValidateShape(shape);
        _shape = (int[])shape.Clone();
        Shape = TensorShape.WrapUnsafe(_shape);
        _strides = ComputeRowMajorStrides(shape);
        _storageOffset = 0;
        IsContiguous = true;
        IsView = false;
        _data = data;
        int expectedSize = ComputeProduct(shape);
        Length = expectedSize;
        if (_data.Length != expectedSize)
            throw new ArgumentException("The number of values does not match the specified shape.");
        _storage = new TensorStorage<T>(_data, shareExternalGpuCacheEpoch: true);
    }

    /// <summary>
    /// Creates a GPU-resident tensor with zero CPU memory allocation.
    /// The backing array is allocated lazily when CPU code first accesses the data.
    /// Used by DirectGpuTensorEngine for GPU-only intermediate results.
    /// </summary>
    internal TensorBase(int[] shape, TensorDevice gpuDevice)
    {
        if (shape == null) throw new ArgumentNullException(nameof(shape));
        ValidateShape(shape);
        _shape = (int[])shape.Clone();
        Shape = TensorShape.WrapUnsafe(_shape);
        _strides = ComputeRowMajorStrides(shape);
        _storageOffset = 0;
        IsContiguous = true;
        IsView = false;
        int expectedSize = ComputeProduct(shape);
        Length = expectedSize;
        _data = Vector<T>.CreateGpuResident(expectedSize);
        _storage = new TensorStorage<T>(_data);
        _device = gpuDevice;
    }

    /// <summary>
    /// Constructor for sparse tensors where the backing data contains only non-zero values.
    /// The logical shape may be larger than the data length (e.g., [1000, 1000] shape
    /// but only 500 non-zero values stored).
    /// </summary>
    /// <param name="values">The non-zero values vector.</param>
    /// <param name="logicalShape">The full logical shape (e.g., [rows, columns]).</param>
    /// <remarks>
    /// <para>This constructor skips the data.Length == product(shape) validation that
    /// the dense constructors enforce, since sparse tensors intentionally store fewer
    /// elements than the logical element count.</para>
    /// </remarks>
    internal TensorBase(Vector<T> values, int[] logicalShape, bool isSparse)
    {
        if (values is null) throw new ArgumentNullException(nameof(values));
        if (logicalShape is null) throw new ArgumentNullException(nameof(logicalShape));
        if (!isSparse) throw new ArgumentException("Use the dense constructor for non-sparse tensors.", nameof(isSparse));
        ValidateShape(logicalShape);

        _shape = (int[])logicalShape.Clone();
        Shape = TensorShape.WrapUnsafe(_shape);
        // Strides describe the logical dense layout for shape queries.
        // Sparse tensors must NOT use strides for data access — use sparse indices instead.
        _strides = ComputeRowMajorStrides(logicalShape);
        _storageOffset = 0;
        IsContiguous = false; // Sparse tensors are not contiguous in the dense sense
        IsView = false;
        IsSparse = true;
        // Length is the logical element count (product of shape), NOT _data.Length.
        // Dense APIs (indexers, GetFlat, AsSpan, etc.) check IsSparse and throw
        // if called on sparse tensors — use SparseTensor-specific APIs instead.
        Length = ComputeProduct(logicalShape);
        _data = values;
        _storage = new TensorStorage<T>(_data, shareExternalGpuCacheEpoch: true);
    }

    /// <summary>
    /// Changes a sparse tensor's logical shape in place and, when <paramref name="values"/> is given, its stored
    /// values (the in-place sparse resizes). The caller keeps the indices consistent with both.
    /// </summary>
    internal void ReplaceSparseLayout(int[] logicalShape, Vector<T>? values)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (!IsSparse) throw new InvalidOperationException("Only a sparse tensor's layout is replaced this way.");
        ValidateShape(logicalShape);
        _shape = (int[])logicalShape.Clone();
        Shape = TensorShape.WrapUnsafe(_shape);
        _strides = ComputeRowMajorStrides(_shape);
        _rowMajorStridesCache = null;
        Length = ComputeProduct(_shape);
        if (values is not null)
        {
            var oldStorage = _storage;
            _data = values;
            _storage = new TensorStorage<T>(_data, shareExternalGpuCacheEpoch: true);
            oldStorage.Release();
            InvalidateGpuBindingAfterStorageReplacement();
        }
        IncrementVersion();
    }

    /// <summary>
    /// Internal constructor for creating views with custom strides and offset.
    /// No data is copied — the view shares the same underlying storage via reference counting.
    /// </summary>
    protected TensorBase(Vector<T> data, int[] shape, int[] strides, int storageOffset, bool isView)
        : this(data, shape, strides, storageOffset, isView, null) { }

    /// <summary>
    /// View constructor that shares an existing TensorStorage (PyTorch model).
    /// When parentStorage is provided, it is shared via AddRef instead of creating a new one.
    /// </summary>
    [MethodImpl(Hot)]
    internal TensorBase(Vector<T> data, int[] shape, int[] strides, int storageOffset, bool isView, TensorStorage<T>? parentStorage)
    {
        if (shape == null) throw new ArgumentNullException(nameof(shape));
        if (strides == null) throw new ArgumentNullException(nameof(strides));
        if (strides.Length != shape.Length)
            throw new ArgumentException($"Strides length ({strides.Length}) must match shape length ({shape.Length}).");
        if (storageOffset < 0)
            throw new ArgumentOutOfRangeException(nameof(storageOffset), "Storage offset must be non-negative.");

        // Defensive copy of metadata
        var shapeCopy = new int[shape.Length];
        var stridesCopy = new int[strides.Length];
        Array.Copy(shape, shapeCopy, shape.Length);
        Array.Copy(strides, stridesCopy, strides.Length);

        int totalElements = ComputeProduct(shapeCopy);

        // Validate bounds with correct negative stride handling
        if (totalElements > 0)
        {
            int minIndex = storageOffset;
            int maxIndex = storageOffset;
            for (int i = 0; i < shapeCopy.Length; i++)
            {
                if (shapeCopy[i] > 1)
                {
                    int extent = (shapeCopy[i] - 1) * stridesCopy[i];
                    if (extent >= 0)
                        maxIndex += extent;
                    else
                        minIndex += extent;
                }
            }
            if (minIndex < 0 || maxIndex >= data.Length)
                throw new ArgumentException(
                    $"View exceeds storage bounds: index range [{minIndex}, {maxIndex}] outside storage [0, {data.Length - 1}].");
        }

        _shape = shapeCopy;
        Shape = TensorShape.WrapUnsafe(shapeCopy);
        _strides = stridesCopy;
        _storageOffset = storageOffset;
        IsView = isView;
        _data = data;

        // Share parent's storage if provided, otherwise create new
        if (parentStorage != null)
        {
            _storage = parentStorage;
            _storage.AddRef();
        }
        else
        {
            _storage = new TensorStorage<T>(_data, shareExternalGpuCacheEpoch: true);
        }

        Length = totalElements;
        IsContiguous = CheckContiguous(shapeCopy, stridesCopy);
    }

    // ================================================================
    // Sparse safety
    // ================================================================

    /// <summary>
    /// Throws if this tensor is sparse. Call at the top of any method that assumes
    /// dense storage layout (_data.Length == Length, stride-based indexing is valid).
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    protected void ThrowIfSparse(
        [System.Runtime.CompilerServices.CallerMemberName] string caller = "")
    {
        if (IsSparse)
            throw new InvalidOperationException(
                $"{caller} is not supported on sparse tensors. " +
                "Use SparseTensor-specific APIs or call ToDense() first.");
    }

    // ================================================================
    // Indexers
    // ================================================================

    /// <summary>
    /// Gets or sets the value at the specified multi-dimensional indices.
    /// </summary>
    public virtual T this[params int[] indices]
    {
        get
        {
            // Multi-dimensional indexing is a value read just like GetFlat / AsSpan. A
            // streaming weight may have retained its logical shape while its resident
            // storage was dropped, so rehydrate before indexing the backing vector.
            // Without this gate, t[i, j] reads an empty Vector even though t[i] works.
            EnsureMaterialized();
            ThrowIfSparse();
            ValidateIndices(indices);
            return _data[GetFlatIndex(indices)];
        }
        set
        {
            // Preserve every value other than the element being replaced when a streamed
            // tensor is currently paged out. EnsureOwnedForWrite handles COW ownership,
            // but it cannot restore the canonical bytes from the streaming pool.
            EnsureMaterialized(forWrite: true);
            ThrowIfSparse();
            ValidateIndices(indices);
            EnsureOwnedForWrite();
            // Route through _storage so a read-only mmap alias throws rather than faulting on write
            // (transparent for normal tensors — _storage wraps the same Vector as _data).
            using var keepStorage = new KeepAliveScope(_storage);
            _storage.WriteElementUnreported(GetFlatIndex(indices), value);
            // Element-level CPU mutation: bump the version counter so cached
            // GPU buffers (DirectGpuTensorEngine activation cache,
            // _gpuBufferVersion) detect the change and re-upload. Public
            // CPU-side mutation entry points that bump Version on the way
            // out: this indexer setter, the flat-index indexer, SetFlat,
            // and CopyFromArray.
            // CAVEAT: the internal raw-storage escape hatches
            // (AsWritableSpan, RawWritableStorageSpan) hand the caller a
            // writable span and DO NOT bump Version — they're an explicit
            // performance escape valve. Callers that mutate through those
            // spans (CpuEngine in-place kernels, codec writes) call
            // IncrementVersion themselves at the point of mutation.
            IncrementVersion();
        }
    }

    /// <summary>
    /// Gets or sets the value at the specified flat (logical) index.
    /// </summary>
    public virtual T this[int flatIndex]
    {
        get => GetFlat(flatIndex);
        set => SetFlat(flatIndex, value);
    }

    // ================================================================
    // Data access methods
    // ================================================================

    /// <summary>
    /// Creates a new array containing a copy of the tensor's elements in row-major order.
    /// </summary>
    [MethodImpl(Hot)]
    public virtual T[] ToArray()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        ThrowIfSparse();
        int length = Length;
        if (length == 0) return Array.Empty<T>();
        if (IsContiguous && _storageOffset == 0 && _storage.Length == length)
            return _data.ToArray();
        // Every one of the `length` elements is written below (the length is read once, so the allocation and the
        // copy agree), so the zero-fill of new T[n] is wasted work (a large result is an LOH array: the fill is a
        // full extra pass over memory).
#if NET5_0_OR_GREATER
        var result = GC.AllocateUninitializedArray<T>(length);
#else
        var result = new T[length];
#endif
        if (IsContiguous)
        {
            _data.AsSpan().Slice(_storageOffset, length).CopyTo(result);
        }
        else
        {
            var srcData = _data.AsSpan();
            for (int i = 0; i < length; i++)
                result[i] = srcData[FlatIndexToStorageIndex(i)];
        }
        return result;
    }

    /// <summary>
    /// Copies data from a source array into this tensor's storage.
    /// </summary>
    [MethodImpl(Hot)]
    public virtual void CopyFromArray(T[] source)
    {
        EnsureMaterialized(forWrite: true);
        ThrowIfSparse();
        if (source == null) throw new ArgumentNullException(nameof(source));
        if (source.Length != Length)
            throw new ArgumentException($"Source array length ({source.Length}) must match tensor length ({Length}).");
        if (Length == 0) return;
        EnsureOwnedForWrite();
        // Route through _storage so a read-only mmap alias throws (ThrowIfReadOnlyMapped) rather than
        // faulting the mapped pages; transparent for normal tensors (_storage wraps the same Vector).
        if (IsContiguous && _storageOffset == 0 && _storage.Length == Length)
        {
            source.AsSpan().CopyTo(_storage.AsWritableSpan());
        }
        else if (IsContiguous)
        {
            source.AsSpan().CopyTo(_storage.AsWritableSpan().Slice(_storageOffset, Length));
        }
        else
        {
            var dstData = _storage.AsWritableSpan();
            for (int i = 0; i < Length; i++)
                dstData[FlatIndexToStorageIndex(i)] = source[i];
        }
        // Bulk CPU-side mutation: bump the version counter so any cached
        // GPU snapshot tied to the pre-CopyFromArray state gets invalidated
        // by GetOrAllocateBuffer's version check (parity with SetFlat and
        // the indexer setter — every bulk-write path through the public
        // contiguous-array API now updates Version).
        IncrementVersion();
    }

    /// <summary>
    /// Gets the value at a flat (logical) index. Handles views correctly.
    /// </summary>
    public T GetFlat(int flatIndex)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        ThrowIfSparse();
        if (flatIndex < 0 || flatIndex >= Length)
            throw new ArgumentOutOfRangeException(nameof(flatIndex), "Flat index is out of range.");
        if (IsContiguous)
            return _data[flatIndex + _storageOffset];
        return _data[FlatIndexToStorageIndex(flatIndex)];
    }

    /// <summary>
    /// Sets the value at a flat (logical) index. Handles views correctly.
    /// </summary>
    /// <summary>
    /// Writes <paramref name="value"/> to every element of this (strided) view through the storage, with no per-element
    /// ownership check or version bump: the caller has already run <see cref="EnsureOwnedForWrite"/> and bumps the
    /// version once for the whole write.
    /// </summary>
    private protected void FillStridedElements(T value)
    {
        var writable = _storage.AsWritableSpan();   // a read-only mmap alias throws here, as in SetFlat
        for (int i = 0; i < Length; i++) writable[FlatIndexToStorageIndex(i)] = value;
    }

    public void SetFlat(int flatIndex, T value)
    {
        EnsureMaterialized(forWrite: true);
        ThrowIfSparse();
        if (flatIndex < 0 || flatIndex >= Length)
            throw new ArgumentOutOfRangeException(nameof(flatIndex), "Flat index is out of range.");
        EnsureOwnedForWrite();
        // Route through _storage so a read-only mmap alias throws rather than faulting on write
        // (transparent for normal tensors — _storage wraps the same Vector as _data).
        using var keepStorage = new KeepAliveScope(_storage);
        _storage.WriteElementUnreported(IsContiguous ? flatIndex + _storageOffset : FlatIndexToStorageIndex(flatIndex), value);
        // Element-level CPU mutation: bump the version counter so cached GPU
        // buffers (DirectGpuTensorEngine activation cache, _gpuBufferVersion)
        // detect the change and re-upload. Without this, the GPU snapshot is
        // pinned to whatever data was uploaded before the first per-element
        // SetFlat — numerical-gradient tests perturb input[i] in-place and
        // then re-call forward; the GPU sees the stale snapshot and the
        // perturbation effectively becomes a no-op, yielding numGrad == 0.
        IncrementVersion();
    }

    /// <summary>
    /// Ensures lazy tensor data has been materialized before access.
    /// Centralizes the auto-materialization guard so all data access paths use it.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Two independent deferral mechanisms converge here so that every data-access
    /// path (<see cref="AsSpan"/>, <see cref="AsWritableSpan"/>, the indexers,
    /// <see cref="ToArray"/>, and — via the <see cref="GetLiveBackingArrayOrNull"/>
    /// miss → <see cref="ToArray"/> fallback — <see cref="GetDataArray"/>) observes
    /// live data without the caller knowing which mechanism, if any, is in play:
    /// </para>
    /// <list type="number">
    ///   <item><b>Lazy graph realization</b> — a deferred (<see cref="LazySource"/>)
    ///     node whose op hasn't run yet is realized on first touch.</item>
    ///   <item><b>Weight streaming (issue #430, transparent path).</b> A weight tagged
    ///     <see cref="WeightLifetime.Streaming"/> and registered with the
    ///     <see cref="WeightRegistry"/> has its in-memory bytes paged out to the
    ///     streaming pool's backing store under memory pressure (its backing
    ///     <c>_data</c> dropped to <see cref="Vector{T}.Empty"/>). Auto-rehydrating
    ///     here — rather than requiring every model to call
    ///     <c>WeightRegistry.Materialize</c> before each Forward — is what makes
    ///     streaming <i>transparent</i>: any model whose weights are tagged Streaming
    ///     fits a bounded resident set without per-layer orchestration code, because
    ///     the read path itself pages the bytes back in on demand.</item>
    /// </list>
    /// <para>
    /// <b>Cost.</b> The streaming check is a single field compare
    /// (<c>Lifetime == Streaming</c>) that short-circuits for every
    /// <see cref="WeightLifetime.Default"/> tensor — i.e. all activations and all
    /// non-streamed models — so the common path pays one predictable branch.
    /// <c>Materialize</c> is only invoked when the weight is actually dropped
    /// (<c>_data.Length != Length</c>); a resident streaming weight skips it
    /// entirely. In a single-pass forward each weight is touched once, so the
    /// pool's LRU (which evicts the least-recently paged-in weight) naturally
    /// keeps the just-materialized weight — the most-recently-used — resident.
    /// </para>
    /// <para>
    /// <b>Recursion safety.</b> <c>Materialize</c> → <c>RehydrateInto</c> →
    /// <see cref="RestoreStorageFromBytes"/> swaps <c>_data</c>/<c>_storage</c>
    /// directly; it never re-enters <see cref="AsSpan"/>/<c>EnsureMaterialized</c>,
    /// and after it runs <c>_data.Length == Length</c> so a re-entrant call would
    /// short-circuit regardless.
    /// </para>
    /// <para>
    /// <b>Scope.</b> This is the read/inference page-in. Training write-back —
    /// where <see cref="AsWritableSpan"/> mutates the resident copy and the pool's
    /// snapshot goes stale — stays on the explicit <c>ReleaseToPool</c> /
    /// dirty-tracking flow; streaming is engaged for foundation-scale <i>inference</i>,
    /// which is read-only over weights.
    /// </para>
    /// </remarks>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private protected void EnsureMaterialized() => EnsureMaterialized(forWrite: false);

    // forWrite: the caller only writes the storage (or hands out writable memory), so the access is not a host read of
    // its values for the inference trace's input check (LazyTensorScope.NoteHostRead).
    private protected void EnsureMaterialized(bool forWrite)
    {
        RealizeLazySource();
        if (!forWrite) NoteHostRead();

        EnsureStorageResident();
    }

    // An inference trace records which storages the forward read on the host, so compiling can refuse a plan whose input
    // the forward read while tracing (whatever it computed from those values would replay the first call's input).
    private void NoteHostRead() => GraphMode.Current?.NoteHostRead(_storage);

    /// <summary>
    /// Computes this tensor's pending lazy node, if any, without touching where its storage lives (deferred, streamed
    /// or device-resident storage is left as it is). An inference trace records the read as a host escape.
    /// </summary>
    internal void RealizeLazySource()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        RealizeHostRead();
    }

    private void RealizeHostRead()
    {
        if (LazySource is ILazyNode node && !node.IsRealized)
        {
            // A host read of a traced value inside an inference trace: whatever the forward does with it next runs
            // outside the graph, and a plan would replay its trace-time result as a constant.
            if (GraphMode.IsInferenceTrace) GraphMode.Current?.MarkHostEscape(node);
            node.Realize(node.RecordingEngine);
        }
        // A write through a sibling changes the same bytes without changing
        // this wrapper's LazySource. During execution recording is suspended.
        GraphMode.Current?.RealizeAliasedWrite(_storage);
    }

    /// <summary>
    /// <see cref="EnsureStorageResident"/> for engine code that reads the storage directly (a view of it): a dropped
    /// streaming weight pages in, a no-upcast int8/int4 one dequantizes, as for any host read.
    /// </summary>
    internal void EnsureHostStorageResident() => EnsureStorageResident();

    /// <summary>
    /// <see cref="EnsureHostStorageResident()"/>, reporting whether a dropped streaming weight was paged in (a use that
    /// paged a copy in ends with the owner-budget shed pass; a use of a resident copy added nothing to shed).
    /// </summary>
    internal void EnsureHostStorageResident(out bool pagedIn)
    {
        pagedIn = Lifetime == WeightLifetime.Streaming && _data.Length != Length;
        EnsureStorageResident();
    }

    /// <summary>
    /// Builds a view of this tensor's raw storage once that storage is resident; <paramref name="pagedIn"/> reports
    /// whether this call paged it in. A streaming weight pages in outside its transition gate (the page-in takes the
    /// weight registry's lock) and <paramref name="build"/> then runs under the gate, which every streaming drop holds.
    /// A drop a release had already claimed therefore either landed first, so the residency check under the gate sees
    /// it and the page-in runs again, or runs after the view took its storage reference and, finding the storage
    /// shared, defers. Without the gate the view could wrap the emptied replacement storage with the full shape.
    /// </summary>
    /// <remarks>
    /// <paramref name="build"/> must take no weight-registry lock: the registry may hold its lock while it tries the
    /// gate. Constructing a view (an atomic storage AddRef) takes none.
    /// </remarks>
    internal TView BuildViewOfResidentStorage<TView>(Func<TView> build, out bool pagedIn)
    {
        pagedIn = false;
        if (Lifetime != WeightLifetime.Streaming) return build();
        for (int attempt = 1; ; attempt++)
        {
            if (_data.Length != Length)
            {
                EnsureStorageResident();
                pagedIn = true;
            }
            lock (StreamingTransitionGate)
            {
                // Past the retry bound the view is built as it stands: one that still does not fit fails the view
                // constructor's bounds check, as a weight that cannot page in always has, rather than spinning.
                if (_data.Length == Length || attempt >= MaxResidentViewAttempts) return build();
            }
        }
    }

    // Each retry means a release dropped the weight between this thread's page-in and its view; a handful covers any
    // real interleaving.
    private const int MaxResidentViewAttempts = 16;

    /// <summary>
    /// The storage half of <see cref="EnsureMaterialized"/>: creates a deferred buffer and pages a dropped
    /// streaming weight (fp32/bf16 snapshot, int8 or int4) back in. Does not realize a lazy node.
    /// </summary>
    private protected void EnsureStorageResident()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // Deferred storage: shape was known at construction, the buffer was not created. Gated on
        // the immutable _storageDeferred flag (NOT the mutable Lifetime hint, which a caller can
        // flip), so a normal tensor pays one predictable branch. This runs FIRST because a deferred
        // weight may also be streaming-tagged, and it has to exist before the pool can page it.
        if (_storageDeferred && !_deferredReady)
            MaterializeDeferredStorage();

        // Transparent weight-streaming page-in. Gated on the cheap Lifetime
        // field so non-streamed tensors (the overwhelming majority) pay only
        // one branch. Only a dropped weight (_data emptied by the pool) needs
        // the rehydrate; a resident one is left untouched to avoid the pool
        // lock on the hot path.
        if (Lifetime == WeightLifetime.Streaming
            && StreamingPoolHandle >= 0
            && _data.Length != Length
            && StreamingInt8 is null            // an already-attached int8 weight is handled below
            && StreamingInt4 is null            // ditto int4
            && this is Tensor<T> streamedWeight)
        {
            WeightRegistry.Materialize(streamedWeight);
        }
        // A no-upcast int8/int4 weight (just attached by Materialize, or earlier) has empty _data;
        // a span/indexer — NOT the GEMM fast path, which reads StreamingInt8/StreamingInt4
        // directly — is asking for an fp view, so dequantize it now.
        if (StreamingInt8 is not null && _data.Length != Length)
            DequantizeStreamingInt8();
        if (StreamingInt4 is not null && _data.Length != Length)
            DequantizeStreamingInt4();
    }

    /// <summary>
    /// Gets a read-only span over the tensor data. Throws for non-contiguous views.
    /// </summary>
    internal ReadOnlySpan<T> AsSpan()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();

        ThrowIfSparse();
        if (Length == 0) return ReadOnlySpan<T>.Empty;
        if (!IsContiguous)
            throw new InvalidOperationException(
                "Cannot get a contiguous span from a non-contiguous tensor view. Call Contiguous() first.");
        if (_storageOffset == 0 && _storage.Length == Length)
            return _data.AsSpan();
        return _data.AsSpan().Slice(_storageOffset, Length);
    }

    /// <summary><see cref="AsSpan"/> without the escape mark, for leases (which keep this tensor alive).</summary>
    internal ReadOnlySpan<T> AsSpanUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();

        ThrowIfSparse();
        if (Length == 0) return ReadOnlySpan<T>.Empty;
        if (!IsContiguous)
            throw new InvalidOperationException(
                "Cannot get a contiguous span from a non-contiguous tensor view. Call Contiguous() first.");
        if (_storageOffset == 0 && _storage.Length == Length)
            return _data.AsSpanUnmarked();
        return _data.AsSpanUnmarked().Slice(_storageOffset, Length);
    }

    /// <summary>
    /// A read-only view of this object's data that keeps the object alive until the lease is disposed. Use it instead
    /// of <see cref="AsSpan"/> whenever the object could otherwise become unreachable while the span is in use (a
    /// temporary result, or a local whose last use is the span); see <see cref="ReadLease{T}"/>.
    /// </summary>
    /// <remarks>
    /// A non-contiguous view (a transpose, a strided slice) has no contiguous span of its own, so it is leased as a
    /// logical-order copy: a reader sees the same row-major values either way. Contiguous tensors stay zero-copy.
    /// </remarks>
    internal ReadLease<T> Lease()
    {
        if (IsContiguous || Length == 0) return new(this, AsSpanUnmarked());
        EnsureMaterialized();
        ThrowIfSparse();
        var copy = new T[Length];
        CopyLogicalTo(copy);
        return new(copy, copy);
    }

    /// <summary>The writable form of <see cref="Lease"/>.</summary>
    internal WriteLease<T> LeaseWritable() => new(this, AsWritableSpanUnmarked());

    /// <summary>
    /// The backing array with this object kept alive until the lease is disposed; the lease form of GetDataArray, which
    /// marks the array escaped. See <see cref="ArrayLease{T}"/>.
    /// </summary>
    internal ArrayLease<T> LeaseArray() => new(this, GetDataArrayUnmarked());

    /// <summary>
    /// Gets a writable span over the tensor data. Throws for non-contiguous views.
    /// </summary>
    /// <remarks>
    /// Version-counter escape valve: this method DOES NOT bump
    /// <see cref="Version"/>. Callers that mutate through the returned
    /// span are responsible for calling <see cref="IncrementVersion"/>
    /// at the point of mutation if the tape-replay / GPU-cache-staleness
    /// contract matters for their op (every CpuEngine in-place kernel
    /// already does this). The public mutation entry points
    /// (indexer setters, <see cref="SetFlat"/>, <see cref="CopyFromArray"/>)
    /// bump Version unconditionally.
    /// </remarks>
    internal Span<T> AsWritableSpan()
    {
        EnsureMaterialized(forWrite: true);
        EnsureOwnedForWrite();
        NoteDerivedCacheWrite();

        if (Length == 0) return Span<T>.Empty;
        if (!IsContiguous)
            throw new InvalidOperationException(
                "Cannot get a contiguous writable span from a non-contiguous tensor view. Call Contiguous() first.");
        // Route through _storage (not _data) so a read-only mmap alias fails loud via
        // ThrowIfReadOnlyMapped instead of faulting the mapped pages on write. _storage wraps the same
        // Vector as _data, so this is transparent for normal tensors; a writable mmap alias is allowed.
        if (_storageOffset == 0 && _storage.Length == Length)
            return _storage.AsWritableSpan();
        return _storage.AsWritableSpan().Slice(_storageOffset, Length);
    }

    /// <summary><see cref="AsWritableSpan"/> without the escape mark, for leases (which keep this tensor alive).</summary>
    internal Span<T> AsWritableSpanUnmarked()
    {
        // Engine code overwriting a traced value it just recorded (an eager result copied into the recorded output,
        // as BatchNorm, GroupNorm and their statistics do) realizes that node as a write, not a host read by the
        // objective: realize it with recording suspended so the training trace does not note it as one
        // (LazyTensorScope.HostReadOp). The node realizes exactly as before; a probe still aborts on it.
        if (LazySource is ILazyNode { IsRealized: false } && GraphMode.Current is { IsProbe: false })
        {
            using (GraphMode.SuspendRecording())
                EnsureMaterialized(forWrite: true);
        }
        EnsureMaterialized(forWrite: true);
        EnsureOwnedForWrite();
        NoteDerivedCacheWrite();

        if (Length == 0) return Span<T>.Empty;
        if (!IsContiguous)
            throw new InvalidOperationException(
                "Cannot get a contiguous writable span from a non-contiguous tensor view. Call Contiguous() first.");
        // Route through _storage (not _data) so a read-only mmap alias fails loud via
        // ThrowIfReadOnlyMapped instead of faulting the mapped pages on write. _storage wraps the same
        // Vector as _data, so this is transparent for normal tensors; a writable mmap alias is allowed.
        if (_storageOffset == 0 && _storage.Length == Length)
            return _storage.AsWritableSpanUnmarked();
        return _storage.AsWritableSpanUnmarked().Slice(_storageOffset, Length);
    }

    /// <summary>
    /// Gets the underlying array for a full contiguous CPU layout, including a full-storage view.
    /// Offset/strided views and GPU-resident tensors return a fresh contiguous copy.
    /// NOTE: intentionally does NOT call EnsureMaterialized on the simple-
    /// layout path. Callers that pin this array for use at plan-replay time
    /// (specialization compile) must NOT force Realize at compile time —
    /// Realize with placeholder=0 inputs snapshots each upstream node with
    /// IsRealized=true, which then makes certain specializations' pinned
    /// array reads observe pre-user-fill data across subsequent executes
    /// (BERT-SQuAD × 100 sample bug). Callers that NEED live data read a
    /// copy (view case) — ToArray below still materializes in that path,
    /// which is correct because ToArray's very purpose is returning data.
    /// </summary>
    internal T[] GetDataArray()
    {
        // COW: GetDataArray hands back a live, writable backing array (specializations pin it and
        // expect later writes to land), so privatize first if this is a shared COW clone. No-op for
        // every normal tensor. Stage 1 conservatively treats this as a write-intent accessor; the
        // read/write split that avoids privatizing on engine reads is Stage 2.
        EnsureOwnedForWrite();
        // Eager simple-layout CPU tensors: hand back the backing array
        // directly. Specializations (TryBuildSpecializedForward) capture
        // this reference at compile time and need later writes — notably
        // user-supplied graph-input data landing in a placeholder — to
        // show up at replay. Returning a copy here was the missing piece
        // that produced "importer plan outputs all zeros" on ONNX graphs:
        // specializations pinned the placeholder's zero-initialized state
        // and never saw the user's Execute-time input.
        //
        // GPU-resident or non-full layouts still go through ToArray() so the
        // realized CPU snapshot is what the caller sees. That path
        // preserves the BERT-SQuAD × 100 fix: a lazy tensor whose
        // upstream hasn't run yet would have had its placeholder-filled
        // backing pinned, leaking stale/zero bytes into every replay.
        var live = GetLiveBackingArrayOrNull();
        if (live is not null)
        {
            // Force any PENDING GPU download before handing the array out.
            // DirectGpuTensorEngine.FinishGpuOp returns a GC.AllocateUninitializedArray and
            // registers a HostSync keyed on it, documenting that the data is
            // "populated lazily when code first accesses the data (via HostSync
            // triggered by GetDataArray/AsSpan/indexer)". VectorBase.GetDataArray does call
            // TryMaterialize; this accessor did NOT, so reading a deferred GPU result through the
            // TENSOR accessor returned UNINITIALISED memory. Fresh pages read as zero, which is why
            // 13 Parity210 GPU ops (Erfc, Lgamma, Erfinv, I0, Flip, Roll, CumSum, CumMax,
            // LogCumSumExp, LogAddExp, Hypot, DiagEmbed, NanToNum) each reported gpu=0 against
            // every CPU value. TryMaterialize is a no-op for arrays with nothing pending.
            Helpers.HostSync.TryMaterialize(live);
            return live;
        }
        return ToArray();
    }

    /// <summary>
    /// <see cref="GetDataArray"/> for a caller that writes the array: also invalidates the packed and transposed forms
    /// cached from it. <see cref="GetDataArray"/> itself does not, because inference reads a layer's weights through it
    /// on every call and would re-derive them each time.
    /// </summary>
    internal T[] GetDataArrayForWrite()
    {
        NoteDerivedCacheWrite();
        return GetDataArray();
    }

    /// <summary>
    /// <see cref="GetDataArray"/> without the escape mark, for an op that keeps this tensor alive while it uses the
    /// array (its own result, or an input held with a <see cref="KeepAliveScope"/>).
    /// </summary>
    internal T[] GetDataArrayUnmarked()
    {
        // COW: GetDataArray hands back a live, writable backing array (specializations pin it and
        // expect later writes to land), so privatize first if this is a shared COW clone. No-op for
        // every normal tensor. Stage 1 conservatively treats this as a write-intent accessor; the
        // read/write split that avoids privatizing on engine reads is Stage 2.
        EnsureOwnedForWrite();
        NoteDerivedCacheWrite();
        // Eager simple-layout CPU tensors: hand back the backing array
        // directly. Specializations (TryBuildSpecializedForward) capture
        // this reference at compile time and need later writes — notably
        // user-supplied graph-input data landing in a placeholder — to
        // show up at replay. Returning a copy here was the missing piece
        // that produced "importer plan outputs all zeros" on ONNX graphs:
        // specializations pinned the placeholder's zero-initialized state
        // and never saw the user's Execute-time input.
        //
        // GPU-resident or non-full layouts still go through ToArray() so the
        // realized CPU snapshot is what the caller sees. That path
        // preserves the BERT-SQuAD × 100 fix: a lazy tensor whose
        // upstream hasn't run yet would have had its placeholder-filled
        // backing pinned, leaking stale/zero bytes into every replay.
        // A deferred host buffer (a training-trace output whose storage is created on first host access) has no
        // backing array yet, so the fallback below would hand out a ToArray() copy and an op filling its output
        // through LeaseArray would write into that copy, leaving the output itself zero. Install the buffer first
        // (storage only: this does not realize a recorded node, which may be the one now writing it).
        if (_device == TensorDevice.CPU && IsContiguous && _storageOffset == 0 && _storage.GetVector().IsLazyAllocated)
            _ = _storage.GetVector().AsSpanUnmarked().Length;
        var live = GetLiveBackingArrayIdentityOrNull();
        if (live is not null)
        {
            // Force any PENDING GPU download before handing the array out.
            // DirectGpuTensorEngine.FinishGpuOp returns a GC.AllocateUninitializedArray and
            // registers a HostSync keyed on it, documenting that the data is
            // "populated lazily when code first accesses the data (via HostSync
            // triggered by GetDataArray/AsSpan/indexer)". VectorBase.GetDataArray does call
            // TryMaterialize; this accessor did NOT, so reading a deferred GPU result through the
            // TENSOR accessor returned UNINITIALISED memory. Fresh pages read as zero, which is why
            // 13 Parity210 GPU ops (Erfc, Lgamma, Erfinv, I0, Flip, Roll, CumSum, CumMax,
            // LogCumSumExp, LogAddExp, Hypot, DiagEmbed, NanToNum) each reported gpu=0 against
            // every CPU value. TryMaterialize is a no-op for arrays with nothing pending.
            Helpers.HostSync.TryMaterialize(live);
            return live;
        }
        return ToArray();
    }



    /// <summary>
    /// Gets the BACKING storage array without triggering lazy realization
    /// and without ever returning a copy. Returns <c>null</c> when the
    /// tensor's layout is not a simple contiguous-at-offset-0-whose-storage-
    /// length-matches-logical-length view of its backing storage — in which
    /// case callers that need a live pin must skip their specialization and
    /// fall back to the general AsSpan-based path. Live callers (the
    /// TryBuildSpecializedForward pinners) use this to avoid the Realize-
    /// triggered-during-compile cascade that bakes placeholder=0 data into
    /// every upstream IsRealized node (issue surfaced by BERT-SQuAD × 100
    /// sample replay: first execute correct, subsequent executes returned
    /// the first execute's output verbatim because some specialization
    /// pinned a ToArray snapshot taken during compile-time realize).
    /// </summary>
    internal T[]? GetLiveBackingArrayOrNull()
    {
        if (!IsContiguous || _storageOffset != 0 || _storage.Length != Length)
            return null;
        // GPU-resident tensors keep the authoritative data on-device; the
        // CPU backing array may hold stale/placeholder bytes that haven't
        // been copied back. Pinning that into a specialization would read
        // the wrong values at replay. Force these callers onto the AsSpan
        // path, which goes through EnsureMaterialized and copies GPU→CPU
        // before the caller touches the buffer.
        if (_device != TensorDevice.CPU)
            return null;
        return _storage.TryGetBackingArraySegmentForReadOnlyAccess(out var array, out int baseOffset)
            && baseOffset == 0
            ? array
            : null;
    }

    /// <summary><see cref="GetLiveBackingArrayOrNull"/> without the escape mark (for the unmarked accessors).</summary>
    internal T[]? GetLiveBackingArrayIdentityOrNull()
    {
        if (!IsContiguous || _storageOffset != 0 || _storage.Length != Length)
            return null;
        // GPU-resident tensors keep the authoritative data on-device; the
        // CPU backing array may hold stale/placeholder bytes that haven't
        // been copied back. Pinning that into a specialization would read
        // the wrong values at replay. Force these callers onto the AsSpan
        // path, which goes through EnsureMaterialized and copies GPU→CPU
        // before the caller touches the buffer.
        if (_device != TensorDevice.CPU)
            return null;
        return _storage.TryGetBackingArrayIdentity(out var array, out int baseOffset)
            && baseOffset == 0
            ? array
            : null;
    }

    /// <summary>
    /// Like <see cref="GetLiveBackingArrayOrNull"/> but tolerates a backing
    /// storage that is LONGER than <see cref="Length"/> — the common case
    /// when <c>Tensor&lt;T&gt;</c> was constructed via an ArrayPool-renting
    /// path that rounds up to the next power-of-two bucket. Callers
    /// MUST treat the returned array as having only the first
    /// <see cref="Length"/> elements as the logical tensor data and
    /// MUST NOT read or write past index <c>Length - 1</c> (the tail
    /// is pool padding and may alias another tensor's storage).
    ///
    /// <para>Returns <c>null</c> for views (non-contiguous or non-zero tensor
    /// offset), non-CPU tensors, non-array memory managers, and sliced
    /// <see cref="Memory{T}"/> instances whose underlying array begins at a
    /// non-zero base offset. In those cases a zero-offset array-only kernel
    /// cannot address the tensor correctly. For pooled-padded layouts whose
    /// underlying array begins at zero, the live backing IS
    /// well-defined as "first Length elements", which is what the fused
    /// optimizer's per-parameter <c>fixed (T* p = …)</c> + <c>length</c>
    /// pin contract has always relied on.</para>
    ///
    /// <para>This was added (issue #350) when <see cref="GetDataArray"/>
    /// silently returned a <em>copy</em> for ArrayPool-padded tensors
    /// (e.g. logical length 6 on a 16-slot bucket). The fused-Adam
    /// closure in <c>ConfigureOptimizerDouble</c> / <c>ConfigureOptimizerFloat</c>
    /// then pinned the COPY and wrote updates there, leaving the
    /// caller-registered parameter tensor unmutated — every
    /// <c>plan.Step()</c> returned success while training silently
    /// flat-lined.</para>
    /// </summary>
    internal T[]? GetLiveBackingArrayAllowingPaddingOrNull()
    {
        if (!IsContiguous || _storageOffset != 0)
            return null;
        if (_device != TensorDevice.CPU)
            return null;
        return _storage.TryGetBackingArraySegment(out var array, out int baseOffset)
            && baseOffset == 0
            ? array
            : null;
    }

    /// <summary>
    /// Read-only counterpart to <see cref="GetLiveBackingArrayAllowingPaddingOrNull"/>.
    /// It exposes the same zero-offset, possibly pool-padded managed storage without
    /// invoking the vector's before-write hook, so lookup and input-kernel paths do not
    /// privatize copy-on-write peers. The returned array must never be mutated.
    /// </summary>
    internal T[]? GetReadOnlyLiveBackingArrayAllowingPaddingOrNull()
    {
        if (!IsContiguous || _storageOffset != 0)
            return null;
        if (_device != TensorDevice.CPU)
            return null;
        return _storage.TryGetBackingArraySegmentForReadOnlyAccess(out var array, out int baseOffset)
            && baseOffset == 0
            ? array
            : null;
    }

    /// <summary>
    /// Reports whether logical optimizer storage is currently materialized
    /// without rehydrating a streaming weight. Unlike live-array accessors,
    /// this remains true for views and native/memory-mapped CPU storage.
    /// </summary>
    internal bool HasMaterializedOptimizerStorage => Length == 0 || _storage.Length != 0;

    /// <summary>Whether optimizer writes are prohibited by mapped storage.</summary>
    internal bool IsReadOnlyOptimizerStorage => _storage.IsReadOnlyMapped;

    /// <summary>
    /// Does now everything <see cref="CopyFromArray"/> can fail on (materializing, the sparse and read-only-mapped
    /// checks, detaching from a copy-on-write peer), so a caller writing several tensors can check all of them before
    /// the first write. A source of the tensor's length then cannot make the copy throw.
    /// </summary>
    internal void PrepareForCopyWrite()
    {
        EnsureMaterialized(forWrite: true);
        ThrowIfSparse(nameof(CopyFromArray));
        if (_storage.IsReadOnlyMapped)
            throw new InvalidOperationException("The tensor aliases a read-only memory-mapped weight.");
        EnsureOwnedForWrite();
        NoteDerivedCacheWrite();
        if (Length != 0)
            _ = _storage.AsWritableSpan(); // Drain pending host synchronization before any destination is committed.
    }

    /// <summary>
    /// Returns the raw CPU backing array together with this view's storage offset,
    /// so a stride-aware reader can index logical elements directly through
    /// <see cref="Strides"/> WITHOUT first materializing a contiguous copy. The
    /// returned array is the shared backing store: the caller MUST only read, and
    /// MUST honour <see cref="Strides"/> + <paramref name="storageOffset"/> when
    /// addressing elements (the view may be permuted/sliced). Returns <c>null</c>
    /// for GPU-resident tensors (no authoritative CPU array) and CPU storage
    /// not backed by a managed array — the caller should then fall back to
    /// <see cref="Contiguous"/>. The returned offset includes both the tensor
    /// view offset and any underlying <see cref="Memory{T}"/> slice offset.
    /// Triggers the same materialization
    /// guard as the span accessors so a lazy node is realized and a paged-out
    /// streaming weight rehydrated first. This is a READ-ONLY accessor (it does NOT
    /// privatize a copy-on-write clone): routing a write through the returned array
    /// would corrupt a COW peer.
    /// </summary>
    internal T[]? GetCpuBackingForStridedRead(out int storageOffset)
    {
        EnsureMaterialized();
        if (_device != TensorDevice.CPU || this is SparseTensor<T>)
        {
            storageOffset = 0;
            return null;
        }
        if (_storage.TryGetBackingArraySegmentForReadOnlyAccess(out var array, out int baseOffset))
        {
            // The caller reads the array directly: run a pending device download first (a no-op field read when
            // nothing is pending), as the read accessors do.
            _storage.GetVector().SyncHostFromDevice();
            storageOffset = checked(baseOffset + _storageOffset);
            return array;
        }

        storageOffset = 0;
        return null;
    }

    /// <summary>
    /// Scoped internal variant of <see cref="GetCpuBackingForStridedRead"/> that does not mark a pooled
    /// result buffer as escaped. Callers MUST keep this tensor alive (e.g. via <see cref="GC.KeepAlive"/>)
    /// for the entire lifetime of any reads from the returned array and MUST NOT expose the array outside
    /// the kernel call.
    /// </summary>
    internal T[]? GetCpuBackingForStridedReadUnmarked(out int storageOffset)
    {
        EnsureMaterialized();
        if (_device != TensorDevice.CPU || this is SparseTensor<T>)
        {
            storageOffset = 0;
            return null;
        }
        if (_storage.TryGetBackingArrayIdentity(out var array, out int baseOffset) && array is not null)
        {
            _storage.GetVector().SyncHostFromDevice();
            storageOffset = checked(baseOffset + _storageOffset);
            return array;
        }

        storageOffset = 0;
        return null;
    }

    /// <summary>
    /// Returns writable managed-array storage for a contiguous CPU tensor and
    /// the absolute offset of its first logical element. Unlike the legacy
    /// array-only live accessors, this preserves both tensor-view offsets and
    /// the base offset of sliced <see cref="Memory{T}"/> storage.
    /// </summary>
    /// <remarks>
    /// The accessor does not force streaming materialization. A dropped or
    /// unmaterialized parameter therefore continues to expose its current
    /// (possibly empty) storage and can retain the existing skip semantics.
    /// Copy-on-write peers are privatized before a writable alias escapes.
    /// </remarks>
    internal T[]? GetCpuBackingForContiguousWrite(out int storageOffset)
    {
        EnsureOwnedForWrite();
        NoteDerivedCacheWrite();
        if (_device != TensorDevice.CPU || !IsContiguous || _storage.IsReadOnlyMapped)
        {
            storageOffset = 0;
            return null;
        }

        if (_storage.TryGetBackingArraySegment(out var array, out int baseOffset))
        {
            // Make the host copy current before it escapes: an accumulating caller reads it, and a pending download
            // left behind an overwrite would later run and replace the caller's result with the stale device data.
            _storage.GetVector().SyncHostFromDevice();
            storageOffset = checked(baseOffset + _storageOffset);
            return array;
        }

        storageOffset = 0;
        return null;
    }

    /// <summary>
    /// Copies logical tensor elements into caller-owned contiguous storage
    /// without allocating. Supports non-contiguous views.
    /// </summary>
    [MethodImpl(Hot)]
    internal void CopyLogicalTo(Span<T> destination)
    {
        EnsureMaterialized();
        if (destination.Length != Length)
            throw new ArgumentException(
                $"Destination length ({destination.Length}) must match tensor length ({Length}).",
                nameof(destination));

        if (Length == 0)
            return;

        var source = _storage.AsSpan();
        if (IsContiguous)
        {
            source.Slice(_storageOffset, Length).CopyTo(destination);
            return;
        }

        CopyStridedToRowMajor(source, _storageOffset, _shape, _strides, destination);
    }

    /// <summary>
    /// Writes the strided view (<paramref name="offset"/>, <paramref name="shape"/>, <paramref name="strides"/>) of
    /// <paramref name="source"/> into <paramref name="destination"/> in row-major order. Size-1 axes are dropped and
    /// adjacent axes that are contiguous relative to each other are merged, then the innermost axis is copied as one
    /// run (a block copy when its stride is 1, a tight strided loop otherwise) under an odometer over the outer
    /// axes. The per-element index arithmetic this replaces (a div/mod per axis, or an odometer step, per element)
    /// was ~13% of a CPU Transformer training step, mostly transposed and permuted gradient views. Pure copies,
    /// so the result is identical to any element-order walk.
    /// </summary>
    // #653: below this many elements a strided materialization stays the single-threaded span walk.
    internal const int ParallelStridedCopyMinElements = 64 * 1024;
    private const int TransposeTile = 32;

    /// <summary>
    /// Array form of <see cref="CopyStridedToRowMajor(ReadOnlySpan{T}, int, int[], int[], Span{T})"/> for large views:
    /// the same axis coalescing, then either a cache-blocked tile copy (two coalesced axes -- a transpose or any 2-D
    /// permutation) or contiguous row chunks, split across threads. A pure copy, so the result is identical at any
    /// thread count. (#653: the span walk ran on one thread and, for a transpose, gathered one cache line per element;
    /// an [8192, 1024] float transpose + Contiguous took ~60 ms at DOP 1 through 64.)
    /// </summary>
    internal static void CopyStridedToRowMajorParallel(T[] source, int offset, int[] shape, int[] strides, T[] destination, int destOffset)
    {
        int rank = shape.Length;
        long totalL = 1;
        for (int d = 0; d < rank; d++) totalL *= shape[d];
        int total = (int)totalL;
        if (total == 0) return;
        var dims = new int[Math.Max(rank, 1)];
        var steps = new int[Math.Max(rank, 1)];
        int n = 0;
        for (int d = rank - 1; d >= 0; d--)
        {
            int extent = shape[d];
            if (extent == 1) continue;
            if (n > 0 && strides[d] == steps[n - 1] * dims[n - 1]) { dims[n - 1] *= extent; continue; }
            dims[n] = extent; steps[n] = strides[d]; n++;
        }
        if (n == 0) { destination[destOffset] = source[offset]; return; }

        int inner = dims[0], innerStep = steps[0];
        if (n == 2 && innerStep != 1)
        {
            // Two coalesced axes: dst[o * inner + i] = src[offset + o * steps[1] + i * innerStep]. Walk 32 x 32 tiles so
            // both the strided reads and the contiguous writes stay within a few cache lines per tile.
            int outer = dims[1], outerStep = steps[1];
            int oTiles = (outer + TransposeTile - 1) / TransposeTile, iTiles = (inner + TransposeTile - 1) / TransposeTile;
            // Work units are (outer tile row, group of inner tiles), about four per thread: splitting over the outer
            // tiles alone left a [32, 6144] view one unit and a [256, 8192] view eight.
            int wanted = Math.Max(1, CpuParallelSettings.MaxDegreeOfParallelism * 4);
            int iGroups = Math.Max(1, Math.Min(iTiles, (wanted + oTiles - 1) / oTiles));
            int tilesPerGroup = (iTiles + iGroups - 1) / iGroups;
            iGroups = (iTiles + tilesPerGroup - 1) / tilesPerGroup;
            CpuParallelSettings.ParallelForOrSerial(0, oTiles * iGroups, total, unit =>
            {
                int ot = unit / iGroups, ig = unit % iGroups;
                int o0 = ot * TransposeTile, o1 = Math.Min(outer, o0 + TransposeTile);
                int itEnd = Math.Min(iTiles, (ig + 1) * tilesPerGroup);
                for (int it = ig * tilesPerGroup; it < itEnd; it++)
                {
                    int i0 = it * TransposeTile, i1 = Math.Min(inner, i0 + TransposeTile);
                    for (int o = o0; o < o1; o++)
                    {
                        int s = offset + o * outerStep + i0 * innerStep, dRow = destOffset + o * inner;
                        for (int i = i0; i < i1; i++, s += innerStep) destination[dRow + i] = source[s];
                    }
                }
            }, deterministicSafe: true);
            return;
        }

        int rows = total / inner;
        int chunks = Math.Max(1, Math.Min(CpuParallelSettings.MaxDegreeOfParallelism * 4, rows));
        int rowsPerChunk = (rows + chunks - 1) / chunks;
        chunks = (rows + rowsPerChunk - 1) / rowsPerChunk;
        CpuParallelSettings.ParallelForOrSerial(0, chunks, total, c =>
        {
            int r0 = c * rowsPerChunk, r1 = Math.Min(rows, r0 + rowsPerChunk);
            // Decode r0 into the outer odometer (axes 1..n-1, axis 1 fastest) and its source offset.
            var counter = new int[n];
            int src = offset, rem = r0;
            for (int d = 1; d < n; d++) { counter[d] = rem % dims[d]; rem /= dims[d]; src += counter[d] * steps[d]; }
            int dst = destOffset + r0 * inner;
            if (innerStep == 1 && (typeof(T) == typeof(float) || typeof(T) == typeof(double) || typeof(T) == typeof(int) || typeof(T) == typeof(long) || typeof(T) == typeof(byte)))
            {
                int elemSize = System.Runtime.CompilerServices.Unsafe.SizeOf<T>();
                uint innerBytes = (uint)(inner * elemSize);
                ref byte srcBase = ref System.Runtime.CompilerServices.Unsafe.As<T, byte>(ref source[0]);
                ref byte dstBase = ref System.Runtime.CompilerServices.Unsafe.As<T, byte>(ref destination[0]);
                for (int row = r0; row < r1; row++)
                {
                    System.Runtime.CompilerServices.Unsafe.CopyBlockUnaligned(
                        ref System.Runtime.CompilerServices.Unsafe.Add(ref dstBase, (IntPtr)((long)dst * elemSize)),
                        ref System.Runtime.CompilerServices.Unsafe.Add(ref srcBase, (IntPtr)((long)src * elemSize)),
                        innerBytes);
                    dst += inner;
                    for (int d = 1; d < n; d++)
                    {
                        src += steps[d];
                        if (++counter[d] < dims[d]) break;
                        counter[d] = 0;
                        src -= steps[d] * dims[d];
                    }
                }
            }
            else
            {
                for (int row = r0; row < r1; row++)
                {
                    if (innerStep == 1) Array.Copy(source, src, destination, dst, inner);
                    else { int s = src; for (int i = 0; i < inner; i++, s += innerStep) destination[dst + i] = source[s]; }
                    dst += inner;
                    for (int d = 1; d < n; d++)
                    {
                        src += steps[d];
                        if (++counter[d] < dims[d]) break;
                        counter[d] = 0;
                        src -= steps[d] * dims[d];
                    }
                }
            }
        }, deterministicSafe: true);
    }

    internal static void CopyStridedToRowMajor(ReadOnlySpan<T> source, int offset, int[] shape, int[] strides, Span<T> destination)
    {
        int rank = shape.Length;
        int total = 1;
        for (int d = 0; d < rank; d++) total *= shape[d];
        if (total == 0) return;

        // Coalesce: drop extent-1 axes; merge axis d into the following kept axis when stride[d] equals that axis's
        // stride times its extent (they then walk one evenly strided run).
        Span<int> dims = stackalloc int[rank == 0 ? 1 : rank];
        Span<int> steps = stackalloc int[rank == 0 ? 1 : rank];
        int n = 0;
        for (int d = rank - 1; d >= 0; d--)
        {
            int extent = shape[d];
            if (extent == 1) continue;
            if (n > 0 && strides[d] == steps[n - 1] * dims[n - 1])
            {
                dims[n - 1] *= extent;
                continue;
            }
            dims[n] = extent;
            steps[n] = strides[d];
            n++;
        }
        // dims/steps now run innermost-first.
        if (n == 0) { destination[0] = source[offset]; return; }

        int innerLength = dims[0];
        int innerStride = steps[0];
        int outerCount = total / innerLength;
        Span<int> counter = stackalloc int[n];
        // Explicit: the odometer must start at zero, and stackalloc is only zeroed while the assembly keeps locals
        // init (a [SkipLocalsInit] would leave it holding stack garbage).
        counter.Clear();
        int src = offset;
        int dst = 0;
        for (int row = 0; row < outerCount; row++)
        {
            if (innerStride == 1)
            {
                source.Slice(src, innerLength).CopyTo(destination.Slice(dst, innerLength));
            }
            else
            {
                var dstRow = destination.Slice(dst, innerLength);
                int s = src;
                for (int i = 0; i < dstRow.Length; i++, s += innerStride)
                    dstRow[i] = source[s];
            }
            dst += innerLength;

            // Advance the odometer over the outer (coalesced) axes 1..n-1.
            for (int d = 1; d < n; d++)
            {
                src += steps[d];
                if (++counter[d] < dims[d]) break;
                counter[d] = 0;
                src -= steps[d] * dims[d];
            }
        }
    }

    /// <summary>
    /// Scales every logical element in place while preserving strided-view and
    /// copy-on-write semantics. This is the allocation-free fallback used when
    /// a caller cannot safely obtain a contiguous managed-array alias.
    /// </summary>
    internal void ScaleLogicalInPlace(T scale)
    {
        EnsureMaterialized();
        if (Length == 0)
            return;
        EnsureNonOverlappingWritableLayout();
        EnsureOwnedForWrite();

        var destination = _storage.AsWritableSpan();
        if (IsContiguous)
        {
            var logical = destination.Slice(_storageOffset, Length);
            for (int i = 0; i < logical.Length; i++)
                logical[i] = _numOps.Multiply(logical[i], scale);
        }
        else
        {
            for (int i = 0; i < Length; i++)
            {
                int storageIndex = FlatIndexToStorageIndex(i);
                destination[storageIndex] = _numOps.Multiply(destination[storageIndex], scale);
            }
        }

        IncrementVersion();
    }

    /// <summary>
    /// Replaces every logical element with <paramref name="map"/> of it, in place, preserving strided-view and
    /// copy-on-write semantics (the general form of <see cref="ScaleLogicalInPlace"/>).
    /// </summary>
    internal void MapLogicalInPlace(Func<T, T> map)
    {
        EnsureMaterialized();
        if (Length == 0)
            return;
        EnsureNonOverlappingWritableLayout();
        EnsureOwnedForWrite();

        var destination = _storage.AsWritableSpan();
        if (IsContiguous)
        {
            var logical = destination.Slice(_storageOffset, Length);
            for (int i = 0; i < logical.Length; i++)
                logical[i] = map(logical[i]);
        }
        else
        {
            for (int i = 0; i < Length; i++)
            {
                int storageIndex = FlatIndexToStorageIndex(i);
                destination[storageIndex] = map(destination[storageIndex]);
            }
        }

        IncrementVersion();
    }

    /// <summary>
    /// Clamps every logical element in place while preserving strided-view and
    /// copy-on-write semantics. The operation touches only the tensor's logical
    /// region; storage padding and unrelated elements surrounding a view are left
    /// unchanged.
    /// </summary>
    internal void ClampLogicalInPlace(T min, T max)
    {
        EnsureMaterialized();
        if (Length == 0)
            return;
        EnsureNonOverlappingWritableLayout();
        EnsureOwnedForWrite();

        var destination = _storage.AsWritableSpan();
        if (IsContiguous)
        {
            ClampSpan(destination.Slice(_storageOffset, Length), min, max);
        }
        else
        {
            for (int i = 0; i < Length; i++)
            {
                int storageIndex = FlatIndexToStorageIndex(i);
                T value = destination[storageIndex];
                destination[storageIndex] = _numOps.GreaterThan(value, max)
                    ? max
                    : _numOps.LessThan(value, min) ? min : value;
            }
        }

        IncrementVersion();
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    private void ClampSpan(Span<T> destination, T min, T max)
    {
        for (int i = 0; i < destination.Length; i++)
        {
            T value = destination[i];
            destination[i] = _numOps.GreaterThan(value, max)
                ? max
                : _numOps.LessThan(value, min) ? min : value;
        }
    }

    /// <summary>
    /// Rejects in-place logical operations on layouts where multiple logical
    /// coordinates address the same storage element. Applying a scale or clamp
    /// once per logical coordinate would otherwise mutate zero-stride/broadcast
    /// storage repeatedly and make the result traversal-order dependent.
    /// </summary>
    [MethodImpl(Hot)]
    internal void EnsureNonOverlappingWritableLayout()
    {
        if (IsContiguous || Length <= 1 || Rank == 0)
            return;

        Span<int> dimensions = Rank <= 16 ? stackalloc int[Rank] : new int[Rank];
        int dimensionCount = 0;
        for (int d = 0; d < Rank; d++)
        {
            if (_shape[d] <= 1)
                continue;
            if (_strides[d] == 0)
                throw new InvalidOperationException(
                    "In-place logical mutation is not defined for overlapping tensor views " +
                    "(a non-singleton dimension has stride zero). Materialize the view first.");
            dimensions[dimensionCount++] = d;
        }

        // Sort active dimensions by absolute stride. A dimension is safely
        // non-overlapping only when its stride begins at or beyond the complete
        // storage span covered by every faster-varying dimension.
        for (int i = 1; i < dimensionCount; i++)
        {
            int value = dimensions[i];
            long stride = Math.Abs((long)_strides[value]);
            int j = i - 1;
            while (j >= 0 && Math.Abs((long)_strides[dimensions[j]]) > stride)
            {
                dimensions[j + 1] = dimensions[j];
                j--;
            }
            dimensions[j + 1] = value;
        }

        long coveredSpan = 1;
        for (int i = 0; i < dimensionCount; i++)
        {
            int dimension = dimensions[i];
            long stride = Math.Abs((long)_strides[dimension]);
            if (stride < coveredSpan)
                throw new InvalidOperationException(
                    "In-place logical mutation is not defined for overlapping tensor views. " +
                    "Materialize the view first.");
            coveredSpan = checked(coveredSpan + ((long)_shape[dimension] - 1L) * stride);
        }
    }

    // ================================================================
    // Clone and Transform
    // ================================================================

    /// <summary>
    /// Returns a tensor with byte-canonical backing storage —
    /// a fresh, non-pooled <c>T[]</c> of exactly <see cref="Length"/>
    /// elements (no padding tail), holding this tensor's logical
    /// content. Two tensors with byte-equal logical content are
    /// guaranteed to have byte-equal backing arrays after both have
    /// been canonicalised, regardless of how each was originally
    /// constructed.
    ///
    /// <para>Why this exists (issue #318): a tensor produced by an
    /// engine op (e.g. <c>Engine.TensorSubtract</c> during a
    /// training step's <c>UpdateParameters</c>) lives in a pooled
    /// backing array whose length is the next ArrayPool bucket size
    /// (a power of two), so a <c>[392, 1024]</c> tensor (logical
    /// 401,408 elements) has a 524,288-element backing array with
    /// 122,880 elements of padding. A tensor produced by
    /// <c>new Tensor&lt;T&gt;(shape)</c> (the path
    /// <c>RBMLayer.SetParameters</c> uses for deserialization) has
    /// a backing array of EXACTLY 401,408 elements — no padding.
    /// Even with byte-equal logical content, downstream kernels
    /// that key on backing-array length / alignment can produce
    /// different SIMD reduction sequences and float64 non-
    /// associativity drives the divergence into the third or
    /// fourth significant digit, accumulating to several percent
    /// in a deep model's forward pass (the consumer's DBM Clone
    /// signature).</para>
    ///
    /// <para><b>Round-trip contract</b>: call this on the result of
    /// any engine-op-produced tensor before passing it back into
    /// the engine if you need <c>state_dict</c>-style determinism
    /// (Predict on a cloned model produces the exact same output
    /// as Predict on the original). This matches PyTorch's
    /// <c>.contiguous()</c> idiom.</para>
    ///
    /// <para><b>Cost</b>: one allocation of size <see cref="Length"/>
    /// plus a Span.CopyTo (vectorised on .NET 5+). On the hot
    /// training-loop path this is a real cost; the API is
    /// opt-in for callers that need the determinism guarantee
    /// rather than auto-applied.</para>
    /// </summary>
    /// <returns>A new tensor whose backing array is freshly
    /// allocated, exactly <see cref="Length"/> elements long, and
    /// holds the logical content of this tensor.</returns>
    public TensorBase<T> Canonicalize()
    {
        ThrowIfSparse();
        // ToArray() already returns a freshly-allocated T[] of exactly
        // Length elements with logical-order content (handles views,
        // non-contiguous storage, padded pooled buffers correctly).
        // No second allocation needed — wrap it directly.
        var freshData = ToArray();
        var result = CreateInstance(freshData, _shape);
        result.Layout = Layout;
        return result;
    }

    /// <summary>
    /// COW Stage 3 (issue #624): when <c>true</c> (the default), <see cref="Clone"/> routes through
    /// the copy-on-write <see cref="CloneShared"/> — O(1)-until-write storage sharing that privatizes
    /// on the first in-place write to either side, preserving exact deep-copy semantics. This makes
    /// every <c>Clone()</c> caller (notably AiDotNet model <c>DeepCopy</c>, which clones per-parameter)
    /// O(1) in memory for the inference-only clone case (ensembles, EMA snapshots, eval). Set to
    /// <c>false</c> to force the eager full-buffer deep copy everywhere — an escape hatch only needed
    /// if a caller writes to a clone through a path outside the Stage 1 write-gates (which would
    /// corrupt the peer); no such path is known. Per-call eager copies are always available via
    /// <see cref="CloneDeepCopy"/>.
    /// </summary>
    public static bool UseCopyOnWriteClone
    {
        // Set here, it applies to this element type only, as it always did; unset, the process-wide
        // TensorMemoryOptions.CopyOnWriteClone decides (the deprecated AIDOTNET_COW_CLONE=0 turns it off).
        get => s_useCopyOnWriteClone ?? AiDotNet.Tensors.Helpers.TensorMemoryOptions.CopyOnWriteClone;
        set => s_useCopyOnWriteClone = value;
    }

    private static bool? s_useCopyOnWriteClone;

    /// <summary>
    /// Creates a copy of this tensor (always contiguous, never a view). Routes through the
    /// copy-on-write share when <see cref="UseCopyOnWriteClone"/> is set (the default); the result is
    /// indistinguishable from an eager deep copy — the first write to either side privatizes.
    /// </summary>
    public virtual TensorBase<T> Clone()
    {
        // COW Stage 3: O(1)-until-write share by default; CloneShared falls back to CloneDeepCopy for
        // any layout it cannot share (views/sparse/mmap/GPU), so this never recurses.
        if (UseCopyOnWriteClone)
            return CloneShared();
        return CloneDeepCopy();
    }

    /// <summary>
    /// Eager full-buffer deep copy (always contiguous, never a view). The unconditional copy that
    /// <see cref="Clone"/> used before COW Stage 3 and that <see cref="CloneShared"/> falls back to.
    /// </summary>
    public virtual TensorBase<T> CloneDeepCopy()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // Reads element values, so deferred storage has to exist first. The gate is a no-op
        // for every non-deferred, non-streamed tensor.
        EnsureMaterialized();
        ThrowIfSparse();
        var result = CreateInstance(_shape);
        // Packed layouts (Nchwc8/Nchwc16) reinterpret the flat buffer via a
        // different stride pattern; a contiguous element-for-element copy
        // that leaves Layout at the default Nchw would send later ops down
        // the wrong dispatch branch. Propagate the source layout so the
        // copy stays semantically identical.
        result.Layout = Layout;
        if (Length == 0) return result;
        if (IsContiguous && _storageOffset == 0 && _storage.Length == Length)
        {
            _numOps.Copy(_data.AsSpan(), result._data.AsWritableSpan());
        }
        else if (IsContiguous)
        {
            // Contiguous, but either offset into its storage or backed by a pool block longer than
            // the logical length. Slice straight into the destination. This used to go through
            // ToArray(), which allocates a SECOND full-length array purely to copy out of it again,
            // so a deep clone cost 2x the tensor's own bytes. Pooled weights hit this path routinely
            // (CloneShared already refuses to share them for the same _storage.Length != Length
            // reason), which made it the common case rather than the exotic one.
            _data.AsSpan().Slice(_storageOffset, Length)
                 .CopyTo(result._data.AsWritableSpan().Slice(0, Length));
        }
        else
        {
            // Genuinely strided view: walk the mapping into the destination, still without
            // materialising an intermediate array.
            var srcData = _data.AsSpan();
            var dst = result._data.AsWritableSpan();
            for (int i = 0; i < Length; i++)
                dst[i] = srcData[FlatIndexToStorageIndex(i)];
        }
        return result;
    }

    // ================================================================
    // Copy-on-write clone (issue #624 — alias-family ownership + write gate)
    // ================================================================

    /// <summary>
    /// The alias family this tensor belongs to while its storage is shared with an independent
    /// copy-on-write peer. Metadata views join their creator's family so ordinary source/view
    /// aliasing survives the family-level detach. Normal tensors leave this null, keeping the
    /// write-path guard to one predictable branch.
    /// </summary>
    private CowAliasFamily? _cowFamily;

    /// <summary>Diagnostic: whether this tensor is currently a live COW storage sharer.</summary>
    internal bool IsCowShared => _cowFamily?.RequiresDetach == true;

    /// <summary>
    /// Starts an independent COW alias family for this tensor. The source and clone each receive
    /// their own family; views created from either side subsequently join that side's family.
    /// </summary>
    internal void MarkCowShared()
    {
        var family = new CowAliasFamily();
        family.Add(this);
        if (CopyOnWriteGuard.Enabled) _storage.SealForCopyOnWrite();
    }

    /// <summary>True when view construction must coordinate with a pending COW detach.</summary>
    protected bool HasCowAliasFamily => _cowFamily is not null;

    /// <summary>
    /// Constructs and registers a metadata view while holding this tensor's alias-family lock.
    /// This makes the creator's vector/storage pair an atomic snapshot relative to first-write
    /// detach. Callers should use their direct allocation path when <see cref="HasCowAliasFamily"/>
    /// is false so ordinary view construction does not allocate a delegate.
    /// </summary>
    protected TView CreateViewInCowAliasFamily<TView>(Func<TView> factory)
        where TView : TensorBase<T>
    {
        var family = _cowFamily;
        return family is null ? factory() : family.CreateView(this, factory);
    }

    /// <summary>
    /// Privatizes a complete copy-on-write alias family before an in-place write. No-op unless
    /// this tensor was produced by (or is the source of) a <see cref="CloneShared"/> and still
    /// shares storage with an independent family. Moving the whole family preserves the normal
    /// rule that writes through a source or any of its metadata views remain mutually visible.
    /// </summary>
    private void EnsureStreamingStoreWritable()
    {
        // bf16/int8/int4 are read-only inference encodings. Their pool entry is the canonical
        // quantized snapshot, and re-encoding an arbitrary mutation would compound quantization
        // error on every eviction. Failing at the common writable-storage gate covers indexers,
        // CopyFromArray, engine spans, retained backing arrays, and in-place kernels instead of
        // accepting an update that a later eviction would silently discard. Lossless is writable:
        // its exact re-encoder is used by TryWriteBackResidentForStreaming.
        if (StreamingPoolHandle >= 0
            && StreamingStoreEncoding != StreamingEncoding.Native
            && StreamingStoreEncoding != StreamingEncoding.Lossless)
        {
            throw new InvalidOperationException(
                "Cannot mutate a streaming tensor stored with a quantized inference encoding " +
                "(bf16, int8, or int4). Configure StreamingStoreDtype.FullPrecision or Lossless " +
                "before registering weights that will be updated.");
        }
    }

    /// <summary>Validates mutations attempted through the trusted backing-vector accessor.</summary>
    internal void EnsureDataVectorWriteAllowed()
    {
        EnsureStreamingStoreWritable();
        if (_cowFamily?.RequiresDetach == true)
        {
            throw new InvalidOperationException(
                "Cannot mutate a copy-on-write tensor through DataVector. Use the tensor writable " +
                "span or indexer so its alias family can detach before the write.");
        }
    }

    /// <summary>
    /// <see cref="EnsureOwnedForWrite"/> for a write that bypasses the host write paths: an optimizer updating the
    /// tensor's device buffer in place. A copy-on-write peer (a DeepCopy snapshot) shares the storage, its device
    /// copy and pending download, so without the detach the update reached the snapshot as well.
    /// </summary>
    internal void EnsureOwnedForDeviceWrite()
    {
        EnsureOwnedForWrite();
        NoteDerivedCacheWrite();
    }

    /// <summary>True while a copy-on-write peer still shares this tensor's storage (a write must detach first).</summary>
    internal bool HasPendingCopyOnWritePeer => _cowFamily?.RequiresDetach == true;

    protected void EnsureOwnedForWrite()
    {
        EnsureStreamingStoreWritable();

        var family = _cowFamily;
        if (family is null) return;
        family.DetachForWrite(this);
    }

    /// <summary>
    /// Tracks one logical alias family using weak members so discarded views do
    /// not stay alive. A family-level detach preserves ordinary source/view
    /// aliasing while isolating the independent family created for a COW peer.
    /// </summary>
    private sealed class CowAliasFamily
    {
        private readonly object _sync = new object();
        private readonly System.Collections.Generic.List<WeakReference<TensorBase<T>>> _members =
            new System.Collections.Generic.List<WeakReference<TensorBase<T>>>();
        private int _requiresDetach = 1;

        internal bool RequiresDetach => Volatile.Read(ref _requiresDetach) != 0;

        internal void Add(TensorBase<T> member)
        {
            lock (_sync)
            {
                if (_requiresDetach == 0)
                    return;
                member._cowFamily = this;
                _members.Add(new WeakReference<TensorBase<T>>(member));
            }
        }

        /// <summary>
        /// Atomically captures the creator's current vector/storage pair and attaches the new
        /// metadata view to this family when a detach is still pending.
        /// </summary>
        internal TView CreateView<TView>(TensorBase<T> creator, Func<TView> factory)
            where TView : TensorBase<T>
        {
            lock (_sync)
            {
                var view = factory();
                if (_requiresDetach != 0 && ReferenceEquals(creator._cowFamily, this))
                {
                    view._cowFamily = this;
                    _members.Add(new WeakReference<TensorBase<T>>(view));
                    return view;
                }
                return view;
            }
        }

        /// <summary>
        /// Runs <paramref name="adopt"/> (which gives <paramref name="target"/> the source's storage) under the family
        /// lock, then makes the target a member while a detach is pending, as <see cref="CreateView"/> does for a view.
        /// </summary>
        internal void Adopt(TensorBase<T> source, TensorBase<T> target, Action adopt)
        {
            lock (_sync)
            {
                adopt();
                if (_requiresDetach != 0 && ReferenceEquals(source._cowFamily, this))
                {
                    target._cowFamily = this;
                    _members.Add(new WeakReference<TensorBase<T>>(target));
                }
                else target._cowFamily = null;
            }
        }

        [MethodImpl(Hot)]
        internal void DetachForWrite(TensorBase<T> requester)
        {
            lock (_sync)
            {
                if (_requiresDetach == 0)
                {
                    requester._cowFamily = null;
                    return;
                }

                requester.EnsureMaterialized(forWrite: true);
                // Test-only: the shared elements must be exactly what they were when the sharing began.
                if (CopyOnWriteGuard.Enabled) requester._storage.VerifyCopyOnWriteSeal("at a detaching write");
                var liveMembers = new System.Collections.Generic.List<TensorBase<T>>(_members.Count);
                for (int i = 0; i < _members.Count; i++)
                {
                    if (_members[i].TryGetTarget(out var member)
                        && !member._disposed
                        && ReferenceEquals(member._cowFamily, this)
                        && ReferenceEquals(member._storage, requester._storage))
                    {
                        liveMembers.Add(member);
                    }
                }
                if (!liveMembers.Contains(requester))
                    liveMembers.Add(requester);

                // When every remaining storage reference belongs to this family,
                // no independent peer remains. Clear the pending COW state without
                // copying, matching the former sole-owner fast path.
                if (requester._storage.RefCount == liveMembers.Count)
                {
                    if (CopyOnWriteGuard.Enabled) requester._storage.UnsealForCopyOnWrite("at a detaching write");
                    for (int i = 0; i < liveMembers.Count; i++)
                        liveMembers[i]._cowFamily = null;
                    Volatile.Write(ref _requiresDetach, 0);
                    _members.Clear();
                    return;
                }

                // The shared storage's device copy may be the current one (a device-authoritative source whose
                // download is still pending): bring it to the host first, or the clone below copies stale host
                // values into both sides of the detach.
                if (requester.GetBackingArrayForCacheLookupUnsafe() is { } sharedArray)
                    Helpers.HostSync.TryMaterialize(sharedArray);
                var fresh = requester._data.Clone();
                var privateStorage = new TensorStorage<T>(fresh);
                privateStorage.CopyGpuCacheTrackingFrom(requester._storage);
                for (int i = 0; i < liveMembers.Count; i++)
                {
                    var member = liveMembers[i];
                    if (i > 0)
                        privateStorage.AddRef();
                    var oldStorage = member._storage;
                    member._data = fresh;
                    member._storage = privateStorage;
                    member._cowFamily = null;
                    // A device buffer bound to the shared storage is the peer's too: writing it (an in-place device
                    // update reads the binding first) would reach the copy this detach exists to protect.
                    member.InvalidateGpuBindingAfterStorageReplacement();
                    oldStorage.Release();
                    member.IncrementVersion();
                }

                Volatile.Write(ref _requiresDetach, 0);
                _members.Clear();
            }
        }
    }

    /// <summary>
    /// Declares that an internal subsystem will retain a writable reference to this tensor's
    /// backing storage. Copy-on-write tensors must be privatized before that reference is
    /// captured, because a later write through the retained reference cannot pass through the
    /// normal tensor write guards.
    /// </summary>
    internal void PrepareForInPlaceWrite()
    {
        EnsureOwnedForWrite();
        NoteDerivedCacheWrite();
    }

    /// <summary>
    /// Copy-on-write clone: shares the backing storage at O(1) for the plain dense case and
    /// privatizes on the first write to either side, preserving full deep-copy semantics. Falls
    /// back to an eager <see cref="Clone"/> for any layout that cannot be shared safely. The base
    /// implementation is the safe deep copy; <c>Tensor&lt;T&gt;</c> overrides it with the real share.
    /// </summary>
    public virtual TensorBase<T> CloneShared() => CloneDeepCopy();

    protected abstract TensorBase<T> CreateInstance(int[] shape);
    protected abstract TensorBase<T> CreateInstance(T[] data, int[] shape);
    protected abstract TensorBase<TResult> CreateInstance<TResult>(params int[] shape);

    /// <summary>
    /// Applies a function to each element. View-safe.
    /// </summary>
    [MethodImpl(Hot)]
    public TensorBase<TResult> Transform<TResult>(Func<T, TResult> func)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // Reads element values, so deferred storage has to exist first. The gate is a no-op
        // for every non-deferred, non-streamed tensor.
        EnsureMaterialized();
        ThrowIfSparse();
        var result = CreateInstance<TResult>(_shape);
        // Transform walks flat index i in source order. A packed source
        // with the default Nchw layout on the result would mislabel the
        // output; propagate so downstream dispatch stays correct.
        result.Layout = Layout;
        if (IsContiguous && _storageOffset == 0 && _storage.Length == Length)
        {
            var src = _data.AsSpan();
            for (int i = 0; i < Length; i++)
                result._data[i] = func(src[i]);
        }
        else
        {
            for (int i = 0; i < Length; i++)
                result._data[i] = func(GetFlat(i));
        }
        return result;
    }

    /// <summary>
    /// Applies a function to each element with indices. View-safe.
    /// </summary>
    [MethodImpl(Hot)]
    public TensorBase<TResult> Transform<TResult>(Func<T, int[], TResult> func)
    {
        // Reads element values, so deferred storage has to exist first. The gate is a no-op
        // for every non-deferred, non-streamed tensor.
        EnsureMaterialized();
        ThrowIfSparse();
        var result = CreateInstance<TResult>(_shape);
        result.Layout = Layout;
        var indices = new int[Rank];
        for (int i = 0; i < Length; i++)
        {
            GetIndices(i, indices);
            result._data[i] = func(GetFlat(i), indices);
        }
        return result;
    }

    // ================================================================
    // Index computation
    // ================================================================

    [MethodImpl(Hot)]
    protected void ValidateIndices(int[] indices)
    {
        if (indices.Length != _shape.Length)
            throw new ArgumentException("Number of indices must match the tensor's rank.");
        for (int i = 0; i < indices.Length; i++)
        {
            if (indices[i] < 0 || indices[i] >= _shape[i])
                throw new ArgumentOutOfRangeException(nameof(indices), $"Index {i} is out of range.");
        }
    }

    /// <summary>
    /// Converts multi-dimensional indices to a storage index using strides and offset.
    /// </summary>
    [MethodImpl(Hot)]
    protected int GetFlatIndex(int[] indices)
    {
        int flatIndex = _storageOffset;
        for (int i = 0; i < indices.Length; i++)
            flatIndex += indices[i] * _strides[i];
        return flatIndex;
    }

    /// <summary>
    /// Converts a logical flat index (row-major) to a storage index for views.
    /// O(Rank) per call using cached row-major strides.
    /// </summary>
    [MethodImpl(Hot)]
    private int FlatIndexToStorageIndex(int flatIndex)
    {
        int storageIndex = _storageOffset;
        int remaining = flatIndex;
        var rmStrides = RowMajorStrides;
        for (int d = 0; d < _shape.Length; d++)
        {
            int dimIndex = remaining / rmStrides[d];
            remaining -= dimIndex * rmStrides[d];
            storageIndex += dimIndex * _strides[d];
        }
        return storageIndex;
    }

    /// <summary>
    /// Converts a flat index to multi-dimensional indices using shape.
    /// </summary>
    [MethodImpl(Hot)]
    protected void GetIndices(int flatIndex, int[] indices)
    {
        int remainder = flatIndex;
        for (int i = _shape.Length - 1; i >= 0; i--)
        {
            indices[i] = remainder % _shape[i];
            remainder /= _shape[i];
        }
    }

    // ================================================================
    // Static helpers
    // ================================================================

    /// <summary>
    /// Computes row-major strides: strides[i] = product of shape[i+1..end].
    /// Example: shape [3,4,5] → strides [20, 5, 1].
    /// </summary>
    [MethodImpl(Hot)]
    protected static int[] ComputeRowMajorStrides(int[] shape)
    {
        var strides = new int[shape.Length];
        if (shape.Length == 0) return strides;
        strides[shape.Length - 1] = 1;
        for (int i = shape.Length - 2; i >= 0; i--)
            strides[i] = strides[i + 1] * shape[i + 1];
        return strides;
    }

    /// <summary>
    /// Checks whether shape+strides represent contiguous row-major layout.
    /// </summary>
    [MethodImpl(Hot)]
    private static bool CheckContiguous(int[] shape, int[] strides)
    {
        if (shape.Length == 0) return true;
        int expected = 1;
        for (int i = shape.Length - 1; i >= 0; i--)
        {
            if (shape[i] != 1 && strides[i] != expected)
                return false;
            expected *= shape[i];
        }
        return true;
    }

    /// <summary>
    /// Computes the product of all dimensions. Returns 0 for zero-size tensors.
    /// </summary>
    [MethodImpl(Hot)]
    private static int ComputeProduct(int[] shape)
    {
        if (shape.Length == 0) return 1; // Scalar
        long product = 1;
        for (int i = 0; i < shape.Length; i++)
        {
            product *= shape[i];
            if (product > int.MaxValue)
                throw new ArgumentException($"Shape product overflow: shape [{string.Join(", ", shape)}] exceeds int.MaxValue.");
        }
        return (int)product;
    }

    /// <summary>
    /// Compares two shape arrays for equality without LINQ allocation.
    /// Replaces SequenceEqual which allocates an enumerator per call.
    /// </summary>
    [MethodImpl(Hot)]
    internal static bool ShapeEquals(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
        {
            if (a[i] != b[i]) return false;
        }
        return true;
    }

    /// <summary>
    /// Validates that shape dimensions are non-negative.
    /// Zero-size dimensions are allowed (empty tensors for empty batches, masks, etc.).
    /// Negative dimensions are rejected.
    /// </summary>
    [MethodImpl(Hot)]
    private static void ValidateShape(int[] shape)
    {
        for (int i = 0; i < shape.Length; i++)
        {
            if (shape[i] < 0)
                throw new ArgumentException($"Shape dimension {i} must be non-negative, got {shape[i]}.");
        }
    }

    // ================================================================
    // Stride-aware helpers for CpuEngine
    // ================================================================

    /// <summary>
    /// Whether this tensor is a simple 2D transpose (swap of last two dims) of contiguous storage.
    /// When true, GEMM can use transA/transB flags instead of materializing.
    /// </summary>
    internal bool IsSimpleTranspose
    {
        get
        {
            if (IsContiguous || _shape.Length < 2) return false;
            // Check if the strides are a permutation of row-major strides
            // For a 2D transpose: shape=[M,N], strides=[1, M] instead of [N, 1]
            // For an ND transpose of last two dims: strides[rank-2] == 1 && strides[rank-1] == shape[rank-2]
            int rank = _shape.Length;
            var rmStrides = RowMajorStrides; // use cached, avoid allocation

            // Check if only the last two dimensions are swapped
            for (int i = 0; i < rank - 2; i++)
            {
                if (_strides[i] != rmStrides[i]) return false;
            }
            // Last two dims swapped: strides[rank-2] should be 1, strides[rank-1] should be shape[rank-2]
            return _strides[rank - 1] == _shape[rank - 2] && _strides[rank - 2] == 1;
        }
    }

    /// <summary>
    /// Gets the leading dimension (row stride) for BLAS-style operations.
    /// For row-major: lda = shape[rank-1] (number of columns).
    /// For transposed 2D: lda = shape[rank-2] (original number of rows).
    /// Only valid for contiguous or simple-transposed tensors.
    /// </summary>
    internal int LeadingDimension
    {
        get
        {
            if (_shape.Length < 2) return 1;
            // Leading dimension = the stride of the second-to-last dimension
            // For row-major [M,N] with strides [N,1]: ld = N = strides[rank-2] (but that's N, not stride)
            // Actually for BLAS: lda = the distance between consecutive rows in memory
            // For row-major: lda = N (columns)
            // For column-major (transposed): lda = M (rows of original)
            if (IsContiguous)
                return _shape[_shape.Length - 1];
            if (!IsSimpleTranspose)
                throw new InvalidOperationException("LeadingDimension is only valid for contiguous or simple-transposed tensors.");
            return Math.Max(_strides[_shape.Length - 2], _strides[_shape.Length - 1]);
        }
    }

    /// <summary>
    /// Returns true if the tensor's data can be accessed as a contiguous span
    /// (contiguous layout, possibly with a storage offset).
    /// Out parameter provides the span when true.
    /// </summary>
    internal bool TryGetContiguousSpan(out ReadOnlySpan<T> span)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        if (!IsContiguous)
        {
            span = default;
            return false;
        }
        if (_storageOffset == 0 && _storage.Length == Length)
            span = _data.AsSpan();
        else
            span = _data.AsSpan().Slice(_storageOffset, Length);
        return true;
    }

    /// <summary>
    /// Converts a logical flat index (row-major) to a storage index using strides.
    /// For contiguous tensors, this is offset + flatIndex.
    /// For strided views, decomposes into multi-dim indices then applies strides.
    /// </summary>
    internal int LogicalToStorageIndex(int flatIndex)
    {
        if (IsContiguous)
            return _storageOffset + flatIndex;
        return FlatIndexToStorageIndex(flatIndex);
    }

    /// <summary>
    /// Iterates over all logical elements applying an action with the storage index.
    /// Provides efficient stride-aware iteration for any view layout.
    /// For contiguous tensors, the callback receives sequential indices.
    /// For strided views, indices follow the stride pattern.
    /// </summary>
    [MethodImpl(Hot)]
    internal void ForEachStorageIndex(Action<int> action)
    {
        if (IsContiguous)
        {
            int start = _storageOffset;
            for (int i = 0; i < Length; i++)
                action(start + i);
        }
        else
        {
            for (int i = 0; i < Length; i++)
                action(FlatIndexToStorageIndex(i));
        }
    }

    /// <summary>
    /// The tensor's elements in row-major order, for reading: the read side of the raw-storage split.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Contiguous layouts (at any storage offset) are a zero-copy window on the live storage; a strided view is
    /// gathered into a new array. Unlike the writable accessors it never trips the copy-on-write guard:
    /// a model cloned with copy-on-write storage reads its shared weights without detaching or throwing, which is
    /// what keeps a clone O(1) until something actually writes. The read-only type makes a write through it a
    /// compile error, so a kernel cannot reach a peer's storage by accident.
    /// </para>
    /// <para>
    /// Paged-out streaming storage is brought back first and a pending device download completes, as for
    /// GetFlattenedData. A lazy node is not realized (compile-time specializations read placeholders).
    /// </para>
    /// </remarks>
    [MethodImpl(Hot)]
    internal ReadOnlyMemory<T> ReadFlattened()
    {
        // Raw access: nothing guarantees this tensor outlives the caller's use of the memory.
        _storage.GetVector().ResultOwner?.MarkEscaped();
        return ReadFlattenedUnmarked();
    }

    /// <summary>
    /// The read form of <see cref="LeaseArray"/>: <see cref="ReadFlattened"/> with this tensor kept alive until the lease
    /// is disposed. Hand <see cref="ReadMemoryLease{T}.Memory"/> to an array kernel with ReadOnlyKernelArray.Of.
    /// </summary>
    internal ReadMemoryLease<T> LeaseReadMemory() => new(this, ReadFlattenedUnmarked());

    /// <summary>
    /// <see cref="ReadFlattened"/> after computing a pending lazy node: the read for an eager op consuming a value. The
    /// plain read leaves a lazy node unrealized so a compile-time specialization can pin its placeholder storage.
    /// </summary>
    internal ReadOnlyMemory<T> ReadRealized()
    {
        RealizeLazySource();
        NoteHostRead();
        return ReadFlattened();
    }

    /// <summary><see cref="LeaseReadMemory"/> after computing a pending lazy node; see <see cref="ReadRealized"/>.</summary>
    internal ReadMemoryLease<T> LeaseReadRealized()
    {
        RealizeLazySource();
        NoteHostRead();
        return LeaseReadMemory();
    }

    /// <summary><see cref="ReadFlattened"/> without the escape mark, for a caller that keeps this tensor alive.</summary>
    [MethodImpl(Hot)]
    internal ReadOnlyMemory<T> ReadFlattenedUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureStorageResident();
        var data = _storage.GetVector().ReadMemoryUnmarked();
        if (IsContiguous)
            return _storageOffset == 0 && data.Length == Length ? data : data.Slice(_storageOffset, Length);

        var result = new T[Length];
        var src = data.Span;
        var indices = new int[Length];
        FillStorageIndices(indices);
        for (int i = 0; i < Length; i++)
            result[i] = src[indices[i]];
        return result;
    }

    /// <summary>
    /// Gets the raw underlying data span (full storage, no offset applied).
    /// Use with LogicalToStorageIndex for stride-aware element access.
    /// This never throws — returns the full backing storage.
    /// </summary>
    internal ReadOnlySpan<T> RawStorageSpan
    {
        get
        {
            // Compute paths (CpuEngine GEMM, op serialization) read real values through this, so a
            // deferred tensor must allocate first. Unlike DataVector -- which is deliberately
            // non-materializing because it only probes GPU cache residency -- this hands out the
            // actual bytes.
            EnsureMaterialized();
            return _data.AsSpan();
        }
    }

    /// <summary>
    /// Gets the raw underlying writable data span (full storage, no offset applied).
    /// Use with LogicalToStorageIndex for stride-aware element writes.
    /// </summary>
    /// <remarks>
    /// Same Version-counter caveat as <see cref="AsWritableSpan"/>: this
    /// escape valve DOES NOT bump <see cref="Version"/>. Callers writing
    /// through the returned span must call <see cref="IncrementVersion"/>
    /// at the point of mutation if tape-replay safety or GPU-cache
    /// staleness checks matter for the calling op.
    /// </remarks>
    internal Span<T> RawWritableStorageSpan
    {
        get
        {
            // Deferred storage must be allocated (and its initializer run) before we hand out a
            // writable view; EnsureOwnedForWrite alone does not materialize a plain deferred tensor.
            EnsureMaterialized();
            EnsureOwnedForWrite();
            // Route through _storage so a read-only mmap alias throws rather than faulting on write
            // (transparent for normal tensors — _storage wraps the same Vector as _data).
            return _storage.AsWritableSpan();
        }
    }

    /// <summary>
    /// Fills a pre-allocated array with storage indices for every logical element.
    /// For sequential iteration this is O(n) total — amortized O(1) per element via
    /// odometer-style coordinate increment (no division/modulo per element).
    /// </summary>
    [MethodImpl(Hot)]
    internal void FillStorageIndices(int[] indices)
    {
        int rank = _shape.Length;
        if (rank == 0) { if (indices.Length > 0) indices[0] = _storageOffset; return; }

        var coords = new int[rank];
        int storageIdx = _storageOffset;

        for (int i = 0; i < Length; i++)
        {
            indices[i] = storageIdx;

            // Odometer increment: advance last dimension, carry into earlier dimensions
            for (int d = rank - 1; d >= 0; d--)
            {
                coords[d]++;
                storageIdx += _strides[d];
                if (coords[d] < _shape[d])
                    break;
                // Carry: reset this dimension, subtract its full contribution
                storageIdx -= coords[d] * _strides[d];
                coords[d] = 0;
            }
        }
    }

    /// <summary>
    /// Computes the storage index for a reduction along a specific axis.
    /// Returns (outerSize, axisSize, innerSize) for the reduction loop structure.
    /// outerSize = product of dims before axis, axisSize = shape[axis], innerSize = product of dims after axis.
    /// </summary>
    internal (int outerSize, int axisSize, int innerSize) GetReductionDims(int axis)
    {
        int outerSize = 1, innerSize = 1;
        for (int d = 0; d < axis; d++) outerSize *= _shape[d];
        for (int d = axis + 1; d < _shape.Length; d++) innerSize *= _shape[d];
        return (outerSize, _shape[axis], innerSize);
    }

    /// <summary>
    /// Computes the storage index for element (outer, axisIdx, inner) in a reduction.
    /// Uses strides directly — no coordinate decomposition needed.
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining | Hot)]
    internal int ReductionStorageIndex(int outer, int axisIdx, int inner, int axis)
    {
        int idx = _storageOffset + axisIdx * _strides[axis];
        // Decompose outer into dims before axis
        int remaining = outer;
        for (int d = axis - 1; d >= 0; d--)
        {
            int dimIdx = remaining % _shape[d];
            remaining /= _shape[d];
            idx += dimIdx * _strides[d];
        }
        // Decompose inner into dims after axis
        remaining = inner;
        for (int d = _shape.Length - 1; d > axis; d--)
        {
            int dimIdx = remaining % _shape[d];
            remaining /= _shape[d];
            idx += dimIdx * _strides[d];
        }
        return idx;
    }

    public override string ToString()
    {
        return $"Tensor<{typeof(T).Name}> with shape {Shape}";
    }

    /// <summary>
    /// Releases the tensor's reference to shared storage.
    /// When the last tensor/view sharing this storage is disposed, the storage can be reclaimed.
    /// </summary>
    public virtual void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        // Wait for any in-flight GPU operations before releasing the buffer
        if (_lastWriteSync is not null)
        {
            if (!_lastWriteSync.IsComplete)
                _lastWriteSync.Wait();
            _lastWriteSync.Dispose();
            _lastWriteSync = null;
        }

        // Remove pending deferred materializer to prevent callback on disposed tensor
        if (_gpuMaterializerKey is not null && _storage.RefCount == 1)
        {
            Helpers.HostSync.Remove(_gpuMaterializerKey);
            _gpuMaterializerKey = null;
            _gpuMaterializerCallback = null;
        }

        // Release any zero-copy mmap mapping before tearing down storage.
        DisposeStreamingMmapOwner();
        StreamingInt8 = null;
        // A tensor covering its whole vector shares the vector's device state with every other view of it (a reshape
        // of this result, say). While another view still holds the storage, disposing this one must leave that state
        // alone: clearing it left the surviving view with no device buffer and a pending download, so its next device
        // use read the data back to the host and uploaded it again. The buffer is freed with the last reference.
        bool sharedDeviceStateOutlivesThis = CoversWholeVector && _storage.RefCount > 1;
        var storage = _storage;
        bool lastReference = storage.Release();
        if (!sharedDeviceStateOutlivesThis)
        {
            if (_ownsGpuBuffer && _gpuBuffer is IDisposable disposableBuffer)
            {
                disposableBuffer.Dispose();
            }
            _gpuBuffer = null;
        }
        if (lastReference) OnLastStorageReferenceReleased(storage);
        GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Runs when <see cref="Dispose"/> released the last reference to <paramref name="storage"/>: no view of this
    /// tensor remains. <see cref="Tensor{T}"/> returns its pooled array to the thread cache here when nothing else
    /// can still reach it.
    /// </summary>
    internal virtual void OnLastStorageReferenceReleased(TensorStorage<T> storage)
    {
    }
}
