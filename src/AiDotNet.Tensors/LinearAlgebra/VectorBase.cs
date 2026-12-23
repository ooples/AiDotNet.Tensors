using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Interfaces;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.LinearAlgebra;

/// <summary>
/// An abstract base class that represents a mathematical vector with elements of type T.
/// </summary>
/// <typeparam name="T">The type of elements in the vector (typically numeric types like double, float, etc.)</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> A vector is like a list of numbers that can be used in mathematical operations.
/// Think of it as a row or column of values that you can add, subtract, multiply, etc. Vectors are fundamental
/// building blocks in machine learning for representing data points and model parameters.</para>
/// </remarks>
public abstract class VectorBase<T> : Helpers.IHostSyncOwner, Engines.DirectGpu.IDeviceResultStorage, Engines.IScopeTrackableStorage
{
    int Engines.IScopeTrackableStorage.CreatedThreadId { get; set; }
    long Engines.IScopeTrackableStorage.CreatedScopeTick { get; set; }
    /// <summary>
    /// The internal memory that stores the vector's elements.
    /// May start as Memory&lt;T&gt;.Empty for GPU-resident vectors (lazy allocation).
    /// </summary>
    protected Memory<T> _memory;

    /// <summary>
    /// Cached direct reference to the backing array for SIMD fast paths.
    /// Eliminates Memory&lt;T&gt;.Span property overhead (~30ns per access).
    /// May be null if Memory&lt;T&gt; is not backed by a simple array or if GPU-resident (lazy).
    /// </summary>
    internal T[]? _cachedArray;

    // The array had no derived-cache version entry when this many existed (SimdGemm.VersionEntriesCreated), so a write
    // has nothing to invalidate while the count stays there. Back to 0 whenever the array changes.
    private long _noVersionEntryAsOf;

    // Built over memory without an array. Version entries and external epochs belong to arrays, so an element write only
    // has the notification to run. Read only while _cachedArray is null: an array installed later sets that.
    private readonly bool _overNativeMemory;

    /// <summary>
    /// The logical length of this vector. For GPU-resident vectors where _memory is empty,
    /// this stores the actual element count. For CPU-backed vectors, equals _memory.Length.
    /// </summary>
    private int _logicalLength;

    /// <summary>
    /// Optional owner-supplied guard invoked before this vector exposes mutable storage. Tensor
    /// owners use it to enforce streaming-store and copy-on-write invariants even when trusted
    /// engine code reaches the backing vector directly.
    /// </summary>
    private TensorBase<T>? _beforeWriteOwner;

    /// <summary>
    /// Optional notification that this vector's elements were written (or handed out writable), installed by an
    /// owner that caches a copy of the elements elsewhere -- a <see cref="Engines.Autodiff.ParameterBuffer{T}"/>
    /// advances its GPU-cache version with it, so a device copy uploaded before the write is not reused after it.
    /// Separate from <see cref="_beforeWriteOwner"/>, which a tensor sharing the vector replaces with its own guard.
    /// </summary>
    private System.Action? _onWrite;

    /// <summary>
    /// The device side of this data holder, shared by every tensor view of it; null until something binds a device
    /// copy. See <see cref="VectorDeviceState"/>.
    /// </summary>
    internal VectorDeviceState? _deviceState => SharesStorageDeviceState
        ? (_hostSync ?? ((Helpers.IHostSyncOwner)this).FindHostSync())?.Device
        : _ownDeviceState;

    /// <summary>The shared device state, created on first use.</summary>
    internal VectorDeviceState DeviceState => SharesStorageDeviceState
        ? ((Helpers.IHostSyncOwner)this).GetOrCreateHostSync().GetOrCreateDevice()
        : _ownDeviceState ??= new VectorDeviceState();

    // A vector that covers its WHOLE host array (or has none yet) keeps its device copy on the array's storage state,
    // so every vector over that array -- a result array later wrapped in a tensor, an alias -- finds the same device
    // copy. A segment of a larger array (a parameter inside a flat buffer, a pool-padded array) holds only part of
    // it, so it keeps a device copy of its own.
    private VectorDeviceState? _ownDeviceState;
    private bool SharesStorageDeviceState => _cachedArray is { } array ? array.Length == _logicalLength : _memory.Length == 0;

    /// <summary>
    /// Whether this storage's host array is current, shared with every alias of that array (see
    /// <see cref="Helpers.HostSync"/>); null until looked up or created.
    /// </summary>
    internal Helpers.HostSync? _hostSync;

    // The object host-sync state is keyed by: the host array (the WHOLE array for a segment view, so every segment
    // of a flat buffer shares one state), or this storage while it has no host array yet (GPU-resident lazy).
    private object HostSyncKey()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // An EMPTY backing (a GPU-resident storage before its host array exists) reports the shared
        // Array.Empty<T>() instance: keying by it would make every such storage share one state.
        if (_cachedArray is { Length: > 0 }) return _cachedArray;
        if (_memory.Length > 0 && MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)_memory, out var segment)
            && segment.Array is not null)
            return segment.Array;
        return this;
    }

    Helpers.HostSync Helpers.IHostSyncOwner.GetOrCreateHostSync()
    {
        if (_hostSync is { } cached) return cached;
        var key = HostSyncKey();
        // No host array yet (a GPU-resident result): nothing can alias this storage until its array appears and the
        // state is adopted into that array's entry, so the state lives on this object alone. No weak-table entry: that
        // dependent handle was the dominant cost of every GPU result (3.2 us on one thread, 45+ us at eight).
        if (ReferenceEquals(key, this))
        {
            var created = Helpers.HostSync.CreateUnshared();
            return System.Threading.Interlocked.CompareExchange(ref _hostSync, created, null) ?? created;
        }
        return _hostSync = Helpers.HostSync.ForArray(key);
    }

    Helpers.HostSync? Helpers.IHostSyncOwner.FindHostSync()
    {
        if (_hostSync is { } cached) return cached;
        var key = HostSyncKey();
        if (ReferenceEquals(key, this)) return null;   // an unshared state is always cached on its owner
        var found = Helpers.HostSync.FindForArray(key);
        if (found is not null) _hostSync = found;
        return found;
    }

    /// <summary>
    /// Makes this storage's host array current: runs its pending device download once (shared with every alias,
    /// including segment views of a larger array). A field read when nothing is pending.
    /// </summary>
    internal void SyncHostFromDevice()
    {
        if (!Helpers.HostSync.AnyExists) return;
        // A download rewrites the host elements: a form derived from the previous ones is stale.
        if (((Helpers.IHostSyncOwner)this).FindHostSync()?.MakeHostCurrent() == true) NoteDerivedCacheWrite();
    }

    /// <inheritdoc/>
    void Engines.DirectGpu.IDeviceResultStorage.EvacuateToHost(Engines.DirectGpu.IDirectGpuBackend backend)
    {
        if (_deviceState is not { Buffer: { } buffer } state || !ReferenceEquals(state.Backend, backend)) return;
        // The same download a host read runs; it throws when the result was released without a host copy, which
        // leaves the binding (and that error) for the read.
        SyncHostFromDevice();
        state.Buffer = null;
        state.Backend = null;
        state.DeviceValid = false;
        buffer.Dispose();
    }

    /// <summary>Installs the owner validation that must run before mutable storage is exposed.</summary>
    internal void SetBeforeWriteGuard(TensorBase<T>? owner)
    {
        _beforeWriteOwner = owner;
    }

    /// <summary>Installs the notification run on every write through this vector; see <see cref="_onWrite"/>.</summary>
    internal void SetWriteObserver(System.Action? onWrite)
    {
        _onWrite = onWrite;
    }
    /// <summary>Preserves write tracking when another vector aliases this vector's memory.</summary>
    private protected void ShareWriteObserver(VectorBase<T> alias) => alias._onWrite = _onWrite;


    /// <summary>
    /// Runs the write notification when disposed, so an in-place operation notifies after its write on every return
    /// path: notified before it, a reader between the two would cache the old elements under the new version.
    /// </summary>
    private protected readonly struct WriteNotice : IDisposable
    {
        private readonly VectorBase<T>? _vector;
        internal WriteNotice(VectorBase<T> vector) => _vector = vector;
        public void Dispose() => _vector?.NotifyWritten();
    }

    /// <summary>Runs the write notification, if any, after a write that bypasses this class's write paths.</summary>
    private protected void NotifyWritten()
    {
        NoteDerivedCacheWrite();
        if (_onWrite is not null)
        {
            _onWrite.Invoke();
            return;
        }
        if (TensorStorage<T>.HasTrackedExternalArrayEpochs
            && TryGetBackingArrayIdentity(out var array, out _)
            && array is not null)
        {
            TensorStorage<T>.InvalidateExternalArrayEpoch(array);
        }
    }

    /// <summary>
    /// Invalidates CPU caches of forms derived from the backing array (transposed convolution kernels, packed GEMM
    /// panels), which are keyed by its identity. Every accessor that hands the elements out writable calls it, so a
    /// write through a raw array, span or memory is seen like an in-place op. One read while no such cache exists.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal void NoteDerivedCacheWrite()
    {
#if !NET5_0_OR_GREATER && !NETFRAMEWORK
        System.Threading.Interlocked.MemoryBarrier();   // no process-wide barrier on the cache side here
#endif
        if (Engines.Simd.SimdGemm.VersionEntriesCreated != Volatile.Read(ref _noVersionEntryAsOf))
            NoteDerivedCacheWriteSlow();
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void NoteDerivedCacheWriteSlow()
    {
        // The count is read before the lookup: an entry published in between raises it past what is remembered.
        long count = Engines.Simd.SimdGemm.VersionEntriesCreated;
        // Entries belong to arrays, so native memory never has one. A vector without storage has none yet: the array it
        // gets later may have one, so nothing is remembered. Read before the lookup, or storage installed in between
        // would be taken for native memory.
        bool lazy = IsLazyAllocated;
        bool mayHaveEntry = TryGetBackingArrayIdentity(out var array, out _) && array is not null
            ? Engines.Simd.SimdGemm.TryNoteArrayWritten(array, count)
            : lazy;
        if (!mayHaveEntry) Volatile.Write(ref _noVersionEntryAsOf, count);
    }

    /// <summary>
    /// Writes one element for a tensor, which reports the write itself afterwards
    /// (<see cref="TensorBase{T}.IncrementVersion"/>). Hands out no reference to the array.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal void WriteElementUnreported(int index, T value)
    {
        _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
        EnsureMaterialized();
        StoreElement(index, value);
        _onWrite?.Invoke();
    }

    // _cachedArray, when set, is the memory's array from offset 0; indexing it skips Memory<T>.Span's type checks.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void StoreElement(int index, T value)
    {
        if (_cachedArray is { } array && (uint)index < (uint)_memory.Length) array[index] = value;
        else _memory.Span[index] = value;
    }

    /// <summary>
    /// Runs the write notification after a write through a span from <see cref="LeaseWritable"/>, whose acquisition
    /// notifies before the write: a reader between the two would cache the old elements under the new version.
    /// </summary>
    internal void NotifyWrittenThroughLease() => NotifyWritten();

    /// <summary>
    /// Optional memory owner for pooled memory management.
    /// When set, the vector's memory comes from a pool and should be returned when disposed.
    /// </summary>
    protected readonly IMemoryOwner<T>? _memoryOwner;

    /// <summary>
    /// If this vector was created from a pooled array, holds a reference to it for return.
    /// Null for non-pooled vectors.
    /// </summary>
    private T[]? _pooledArray;

    /// <summary>
    /// The owner of this vector's array when it is a tracked result buffer (see <see cref="Helpers.ResultBufferTracker"/>).
    /// Holding it keeps the array from being recycled while this vector exists; null otherwise.
    /// </summary>
    internal Helpers.ResultBufferOwner? ResultOwner;

    /// <summary>
    /// Tensor storages wrapping this vector that have not released their last reference. Views share one storage, but
    /// a tensor built over an existing vector gets a storage of its own, so one storage reaching zero does not mean
    /// no tensor still reads this vector.
    /// </summary>
    internal int LiveStorages;

    /// <summary>
    /// Gets the pooled array backing this vector, or null if not pooled.
    /// </summary>
    internal T[]? PooledArray => _pooledArray;

    /// <summary>Test hook: this vector's storage without the escape mark (identity checks in recycling tests).</summary>
    internal ReadOnlyMemory<T> AsMemoryUnmarkedForTests() => _memory;

    /// <summary>
    /// The backing array for code outside this type that reads it directly; marks the array escaped (never recycled),
    /// like every raw accessor. See <see cref="AsSpan"/>.
    /// </summary>
    internal T[]? CachedArrayEscaping
    {
        get
        {
            ResultOwner?.MarkEscaped();
            return _cachedArray;
        }
    }

    /// <summary>
    /// Detaches the pooled array reference so it can be safely returned to the pool.
    /// After calling this, the vector still works but the array won't be returned again.
    /// </summary>
    internal void DetachPooledArray()
    {
        _pooledArray = null;
    }

    /// <summary>
    /// Sets the pooled array reference for tracking. Used by allocator factories.
    /// </summary>
    internal void SetPooledArray(T[] pooledArray)
    {
        _pooledArray = pooledArray;
    }

    /// <summary>
    /// Provides operations for numeric types (addition, subtraction, etc.).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This helper allows the vector to work with different number types
    /// (like int, double, float) by providing a common way to perform math operations on them.</para>
    /// </remarks>
    protected static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets the global execution engine for vector operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Creates a new vector with the specified length, zero-initialized.
    /// </summary>
    /// <param name="length">The number of elements in the vector.</param>
    /// <exception cref="ArgumentException">Thrown when length is not positive.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector with a specific size.
    /// For example, creating a vector with length 3 gives you a vector with 3 elements.
    /// All elements are initialized to zero/default value.</para>
    /// </remarks>
    protected VectorBase(int length) : this(length, skipZeroInit: false)
    {
    }

    /// <summary>
    /// Creates a new vector with the specified length.
    /// </summary>
    /// <param name="length">The number of elements in the vector.</param>
    /// <param name="skipZeroInit">If true, skips zero-initialization for performance.
    /// Only set to true if you will immediately overwrite all elements.</param>
    protected VectorBase(int length, bool skipZeroInit)
    {
        if (length < 0)
            throw new ArgumentException("Length must be non-negative", nameof(length));

        T[] arr;
#if NET5_0_OR_GREATER
        if (skipZeroInit)
        {
            // Use uninitialized allocation for performance - avoids zeroing memory
            // that will be immediately overwritten. ~30-50% faster for large arrays.
            // Caller MUST initialize all elements before exposing to consumers.
            arr = GC.AllocateUninitializedArray<T>(length);
        }
        else
        {
            arr = new T[length];
        }
#else
        arr = new T[length];
#endif
        Helpers.CpuStorageAllocationDiagnostics.Record<T>("tensor.vector_new", length);
        _memory = arr;
        _cachedArray = arr;
        _logicalLength = length;
    }

    /// <summary>
    /// Creates a new vector from an existing Memory&lt;T&gt; backing store.
    /// </summary>
    /// <param name="memory">The memory to use as the vector's backing store.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector that uses existing memory without copying.
    /// This is useful for zero-copy operations and integration with memory pooling.</para>
    /// </remarks>
    protected VectorBase(Memory<T> memory)
    {
        _memory = memory;
        _logicalLength = memory.Length;
        // A zero-copy wrap of a tracked result's array (of any type, at any offset) shares that result's owner.
        ResultOwner = Helpers.ResultBufferTracker.Find((ReadOnlyMemory<T>)memory);
        if (MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)memory, out var segment) && segment.Array is not null)
        {
            if (segment.Offset == 0) _cachedArray = segment.Array;
        }
        else
        {
            _overNativeMemory = true;
        }
    }

    /// <summary>
    /// Creates a new vector from a pooled memory owner.
    /// </summary>
    /// <param name="memoryOwner">The memory owner providing the pooled memory.</param>
    /// <param name="length">The number of elements to use from the memory.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector that uses memory from a pool.
    /// Memory pooling reduces garbage collection overhead by reusing memory buffers.</para>
    /// <para><b>Issue #693:</b> Supports integration with TensorAllocator for efficient memory reuse.</para>
    /// </remarks>
    protected VectorBase(IMemoryOwner<T> memoryOwner, int length)
    {
        _memoryOwner = memoryOwner;
        _memory = memoryOwner.Memory.Slice(0, length);
        _logicalLength = length;
    }

    /// <summary>
    /// Creates a new vector from a collection of values.
    /// </summary>
    /// <param name="values">The values to initialize the vector with.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector using existing values.
    /// For example, you can create a vector from a list or array of numbers.</para>
    /// </remarks>
    protected VectorBase(IEnumerable<T> values)
    {
        if (values is null) throw new ArgumentNullException(nameof(values));
        T[] arr;
        if (values is T[] srcArr)
        {
            arr = new T[srcArr.Length];
            Array.Copy(srcArr, arr, srcArr.Length);
        }
        else if (values is ICollection<T> col)
        {
            arr = new T[col.Count];
            col.CopyTo(arr, 0);
        }
        else
        {
            arr = values.ToArray();
        }
        Helpers.CpuStorageAllocationDiagnostics.Record<T>("tensor.vector_copy", arr.Length);
        _memory = arr;
        _cachedArray = arr;
        _logicalLength = arr.Length;
    }

    /// <summary>
    /// Gets the number of elements in the vector.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This tells you how many numbers are in your vector.
    /// For example, the vector [1,2,3] has a Length of 3.</para>
    /// </remarks>

    /// <summary>
    /// Creates a GPU-resident vector with zero CPU allocation.
    /// The backing array is only allocated when CPU code first accesses the data.
    /// </summary>
    /// <param name="logicalLength">The number of elements this vector represents.</param>
    /// <param name="gpuDevice">The GPU device type for this vector.</param>
    internal VectorBase(int logicalLength, TensorDevice gpuDevice)
    {
        _memory = Memory<T>.Empty;
        _cachedArray = null;
        _logicalLength = logicalLength;
    }

    /// <summary>
    /// Materializes the CPU backing array for a GPU-resident vector.
    /// Called by GetDataArray/AsSpan when CPU code needs actual data.
    /// </summary>
    internal void MaterializeBacking(T[] data)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        _memory = data;
        _cachedArray = data;
        Volatile.Write(ref _noVersionEntryAsOf, 0);
        // A downloaded copy of device data, kept beside it (GpuMemoryStats host_shadow_bytes).
        AiDotNet.Tensors.Engines.DevicePrimitives.HostShadowMemory.Track(data);
        // _logicalLength stays the same
        // The state was keyed by this storage while it had no array; aliases of the new array must share it.
        if (_hostSync is { } sync) _hostSync = Helpers.HostSync.Adopt(data, sync);
    }

    /// <summary>
    /// Gives up this vector's host array, which its owner is recycling: the vector reverts to having no host storage and
    /// every later read or write throws <paramref name="message"/> instead of reaching an array a new result now owns.
    /// The state is this vector's own, not the array's, so the array's next owner cannot clear the mark.
    /// </summary>
    internal void ReleaseHostStorage(string message)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        _hostSync = Helpers.HostSync.CreateUnshared();
        _ownDeviceState = null;
        _memory = Memory<T>.Empty;
        _cachedArray = null;
        Volatile.Write(ref _noVersionEntryAsOf, 0);
        Helpers.HostSync.Release(this, message);
    }

    /// <summary>
    /// Returns true if this vector has no CPU backing (GPU-resident with lazy allocation).
    /// </summary>
    internal bool IsLazyAllocated => _memory.Length == 0 && _logicalLength > 0;

    public int Length => _logicalLength;

    /// <summary>
    /// Gets a value indicating whether the vector contains no elements.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This tells you if your vector is empty (has no elements).
    /// It returns true if the vector has no elements, and false if it has at least one element.</para>
    /// </remarks>
    public bool IsEmpty => Length == 0;

    /// <summary>
    /// Gets or sets the element at the specified index in the vector.
    /// </summary>
    /// <param name="index">The zero-based index of the element to get or set.</param>
    /// <returns>The element at the specified index.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when index is outside the valid range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This allows you to access or change individual elements in the vector.
    /// For example, if your vector is [10,20,30], then vector[1] would give you 20 (the second element,
    /// since counting starts at 0).</para>
    /// </remarks>
    public virtual T this[int index]
    {
        get
        {
            ValidateIndex(index);
            EnsureMaterialized();
            return _memory.Span[index];
        }
        set
        {
            ValidateIndex(index);
            _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
            EnsureMaterialized();
            if (_cachedArray is null && _overNativeMemory)
            {
                _memory.Span[index] = value;
                _onWrite?.Invoke();
                return;
            }
            StoreElement(index, value);
            NotifyWritten();
        }
    }

    /// <summary>
    /// Checks if the given index is valid for this vector.
    /// </summary>
    /// <param name="index">The index to validate.</param>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when the index is outside the valid range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is a helper method that makes sure you're not trying to access
    /// a position in the vector that doesn't exist. For example, trying to access the 5th element
    /// of a 3-element vector would cause an error.</para>
    /// </remarks>
    protected void ValidateIndex(int index)
    {
        if (index < 0 || index >= Length)
            throw new ArgumentOutOfRangeException(nameof(index));
    }

    /// <summary>
    /// Creates a new array containing a copy of the vector's elements.
    /// </summary>
    /// <returns>A new array containing the vector's elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a regular array from your vector.
    /// The array will contain all the same values as your vector, but it will be
    /// a separate copy, so changes to the array won't affect the original vector.</para>
    /// </remarks>
    public virtual T[] ToArray()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
#if NET5_0_OR_GREATER
        // Memory<T>.ToArray zero-fills new T[n] and then overwrites it; skip the fill.
        if (_memory.Length == 0) return Array.Empty<T>();
        var result = GC.AllocateUninitializedArray<T>(_memory.Length);
        _memory.Span.CopyTo(result);
        return result;
#else
        return _memory.ToArray();
#endif
    }

    /// <summary>
    /// Gets a read-only span view of the vector's data without copying.
    /// </summary>
    /// <returns>A read-only span over the vector's elements.</returns>
    /// <remarks>
    /// <para><b>Phase B: US-GPU-003 - Zero-Copy Operations</b></para>
    /// <para>
    /// This method provides direct memory access to the vector's internal storage
    /// without creating a copy. It's used by GPU operations to eliminate the overhead
    /// of array allocation and copying (2-5x speedup for large vectors).
    /// </para>
    /// <para><b>For Beginners:</b> This gives you a window into the vector's data
    /// without making a copy. Think of it like looking at the original data through
    /// a glass window instead of making a photocopy.</para>
    /// </remarks>
    internal ReadOnlySpan<T> AsSpan()
    {
        // Raw access: from here nothing guarantees this vector outlives the caller's use of the data, so its array
        // (if it is a tracked result buffer) is never recycled. Leases (Lease/LeaseWritable) keep the vector alive instead.
        ResultOwner?.MarkEscaped();
        return AsSpanUnmarked();
    }

    /// <summary>
    /// <see cref="AsSpan"/> without the escape mark, for callers that keep this vector alive for as long as they use
    /// the span (leases, and members of this type).
    /// </summary>
    internal ReadOnlySpan<T> AsSpanUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        return _memory.Span;
    }

    /// <summary>
    /// A read-only view of this object's data that keeps the object alive until the lease is disposed. Use it instead
    /// of <see cref="AsSpan"/> whenever the object could otherwise become unreachable while the span is in use (a
    /// temporary result, or a local whose last use is the span); see <see cref="ReadLease{T}"/>.
    /// </summary>
    internal ReadLease<T> Lease() => new(this, AsSpanUnmarked());

    /// <summary>The writable form of <see cref="Lease"/>.</summary>
    internal WriteLease<T> LeaseWritable() => new(this, AsWritableSpanUnmarked());

    /// <summary>
    /// The backing array with this object kept alive until the lease is disposed; the lease form of GetDataArray, which
    /// marks the array escaped. See <see cref="ArrayLease{T}"/>.
    /// </summary>
    internal ArrayLease<T> LeaseArray() => new(this, GetDataArrayUnmarked());

    /// <summary>
    /// Copies this vector's elements into <paramref name="destination"/>, which must hold at least as many elements.
    /// </summary>
    /// <remarks>
    /// The public way to read the data out. Direct views of the backing storage are internal: large results' storage
    /// is reused once the vector is collected, so a view that outlived it would read another result's data.
    /// </remarks>
    /// <exception cref="ArgumentException">Thrown when <paramref name="destination"/> is too short.</exception>
    public void CopyTo(Span<T> destination)
    {
        var source = AsSpanUnmarked();
        if (destination.Length < source.Length)
            throw new ArgumentException($"Destination holds {destination.Length} elements; {source.Length} are needed.", nameof(destination));
        source.CopyTo(destination);
    }

    /// <summary>
    /// Gets a writable span view of the vector's data without copying.
    /// </summary>
    /// <returns>A writable span over the vector's elements.</returns>
    /// <remarks>
    /// <para><b>Phase B: US-GPU-003 - Zero-Copy Operations</b></para>
    /// <para>
    /// This method provides direct writable access to the vector's internal storage.
    /// Used by GPU operations to write results directly without intermediate copies.
    /// </para>
    /// <para><b>Warning:</b> Use with caution - modifications affect the vector directly.</para>
    /// </remarks>
    internal Span<T> AsWritableSpan()
    {
        // Raw access: from here nothing guarantees this vector outlives the caller's use of the data, so its array
        // (if it is a tracked result buffer) is never recycled. Leases (Lease/LeaseWritable) keep the vector alive instead.
        ResultOwner?.MarkEscaped();
        return AsWritableSpanUnmarked();
    }

    /// <summary><see cref="AsWritableSpan"/> without the escape mark; see <see cref="AsSpanUnmarked"/>.</summary>
    internal Span<T> AsWritableSpanUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
        _onWrite?.Invoke();
        EnsureMaterialized();
        NoteDerivedCacheWrite();
        return _memory.Span;
    }

    /// <summary>
    /// Ensures the backing array is allocated and populated for CPU access.
    /// Call this at the top of any method that reads _memory directly.
    /// </summary>
    /// <remarks>
    /// A pending download is registered on the storage's one HostSync state, which the vector and its backing
    /// array share, and that state is checked on every read. Checking the vector only while it was still lazy
    /// meant a device write made after the first host read (a GPU optimizer step updating a weight the host
    /// had already read) was never downloaded, and every later host read returned the pre-update values.
    /// </remarks>
    private void EnsureMaterialized()
    {
        // GPU-resident lazy allocation: allocate backing array on first CPU access
        if (IsLazyAllocated)
        {
            // A released intermediate must fail BEFORE a backing array is installed: otherwise the throw leaves an
            // allocated (zero) array behind and every later read silently returns it.
            Helpers.HostSync.ThrowIfReleased(this);
            // A deferred device result can supply its own array. Finish its download before publishing
            // any fallback storage, so a failed read leaves the vector available for retry.
            SyncHostFromDevice();
            if (IsLazyAllocated) MaterializeBacking(new T[_logicalLength]);
            Helpers.CpuStorageAllocationDiagnostics.Record<T>("tensor.host_materialization", _logicalLength);
        }
        SyncHostFromDevice();
    }

    /// <summary>
    /// Gets the backing array reference WITHOUT triggering deferred GPU materialization.
    /// Used by DirectGpuTensorEngine to check activation cache before deciding whether
    /// to download — avoids wasteful GPU-to-CPU transfers for chained GPU operations.
    /// WARNING: The returned array may contain stale/empty data if a deferred download is pending.
    /// Only use this for cache key lookups, never for reading actual data.
    /// </summary>
    internal T[]? GetBackingArrayUnsafe()
    {
        ResultOwner?.MarkEscaped(); // raw access: see AsSpan
        _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
        return TryGetBackingArraySegmentForReadOnlyAccess(out var array, out int offset) && offset == 0
            ? array
            : null;
    }

    /// <summary>
    /// Gets the backing array for identity/cache lookup without granting mutation through a
    /// tensor's guarded <c>DataVector</c> surface. Callers must treat the result as read-only.
    /// </summary>
    internal T[]? GetBackingArrayForReadOnlyAccess()
    {
        ResultOwner?.MarkEscaped(); // raw access: see AsSpan
        return GetBackingArrayIdentity();
    }

    /// <summary>
    /// The backing array as an IDENTITY only (cache and epoch keys, release bookkeeping): does not mark the array
    /// escaped. Never read or write data through it; use a lease or a marking accessor for that.
    /// </summary>
    internal T[]? GetBackingArrayIdentity()
        => TryGetBackingArrayIdentity(out var array, out int offset) && offset == 0 ? array : null;

    /// <summary>
    /// Gets the actual managed backing array and the offset at which this
    /// vector's logical memory begins, without materializing or copying.
    /// </summary>
    /// <remarks>
    /// A <see cref="Memory{T}"/> may be a slice whose underlying
    /// <see cref="ArraySegment{T}.Offset"/> is nonzero. Returning only the
    /// array in that case loses essential addressing information and has
    /// historically caused compiled kernels to bind a copied snapshot.
    /// </remarks>
    internal bool TryGetBackingArraySegment(out T[]? array, out int offset)
    {
        ResultOwner?.MarkEscaped(); // raw access: see AsSpan
        _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
        NoteDerivedCacheWrite();
        return TryGetBackingArraySegmentForReadOnlyAccess(out array, out offset);
    }

    /// <summary>
    /// Read-only owner-mediated counterpart used by tensor cache and strided-read paths. The
    /// returned managed array must never be mutated by the caller.
    /// </summary>
    internal bool TryGetBackingArraySegmentForReadOnlyAccess(out T[]? array, out int offset)
    {
        ResultOwner?.MarkEscaped(); // raw access: see AsSpan
        return TryGetBackingArrayIdentity(out array, out offset);
    }

    /// <summary>
    /// <see cref="TryGetBackingArraySegmentForReadOnlyAccess"/> as an IDENTITY only (see <see cref="GetBackingArrayIdentity"/>).
    /// </summary>
    internal bool TryGetBackingArrayIdentity(out T[]? array, out int offset)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // Memory<T>.Empty is backed by the process-wide Array.Empty<T>() singleton. A
        // zero-allocation GPU vector therefore has an implementation array, but it does
        // not yet have a host backing store. Exposing that singleton as cache identity
        // aliases every lazy tensor of the same element type to one key and sends engine
        // code down the array-backed path before materialization. Preserve the semantic
        // contract: no host allocation means no backing-array identity.
        if (IsLazyAllocated)
        {
            array = null;
            offset = 0;
            return false;
        }

        if (_cachedArray is not null)
        {
            array = _cachedArray;
            offset = 0;
            return true;
        }

        if (MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)_memory, out var segment)
            && segment.Array is not null)
        {
            array = segment.Array;
            offset = segment.Offset;
            return true;
        }

        array = null;
        offset = 0;
        return false;
    }

    /// <summary>
    /// Gets a reference to the underlying array without copying.
    /// The returned array may be larger than <see cref="Length"/> when backed by ArrayPool.
    /// Callers MUST index by Length, not array.Length.
    /// </summary>
    internal T[] GetDataArray()
    {
        // Raw access: from here nothing guarantees this vector outlives the caller's use of the data, so its array
        // (if it is a tracked result buffer) is never recycled. Leases (Lease/LeaseWritable) keep the vector alive instead.
        ResultOwner?.MarkEscaped();
        return GetDataArrayUnmarked();
    }

    /// <summary>
    /// <see cref="GetDataArray"/> without the escape mark, for a caller that keeps this vector alive for as long as it
    /// uses the array: an op writing the result it returns, or reading an input it holds with a
    /// <see cref="KeepAliveScope"/>.
    /// </summary>
    internal T[] GetDataArrayUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
        EnsureMaterialized();

        // One sync for every shape of backing (whole array, offset-0 segment, or an offset segment copied below).
        SyncHostFromDevice();
        NoteDerivedCacheWrite();
        if (_cachedArray is not null)
            return _cachedArray;

        if (MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)_memory, out var segment) && segment.Array is not null)
        {
            if (segment.Offset == 0)
                return segment.Array;
        }

        return _memory.ToArray();
    }

    /// <summary>
    /// <see cref="GetDataArray"/> for a caller that only READS the array: the same array (or copy), without the
    /// <c>DataVector</c> write guard. A copy-on-write peer shares this storage, and reading it must not throw or detach;
    /// only a write has to. The caller must never write through, or retain, the returned array.
    /// </summary>
    internal T[] GetReadOnlyDataArray()
    {
        ResultOwner?.MarkEscaped(); // raw access: see GetDataArray
        return GetReadOnlyDataArrayUnmarked();
    }

    /// <summary><see cref="GetReadOnlyDataArray"/> without the escape mark, for a caller keeping this vector alive while it reads.</summary>
    internal T[] GetReadOnlyDataArrayUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        SyncHostFromDevice();
        if (_cachedArray is not null)
            return _cachedArray;

        if (MemoryMarshal.TryGetArray((ReadOnlyMemory<T>)_memory, out var segment) && segment.Array is not null
            && segment.Offset == 0)
        {
            return segment.Array;
        }

        return _memory.ToArray();
    }

    /// <summary>
    /// Gets a read-only memory view of the vector's data without copying.
    /// </summary>
    /// <returns>A read-only memory over the vector's elements.</returns>
    /// <remarks>
    /// <para><b>Issue #693: Memory&lt;T&gt; Migration</b></para>
    /// <para>
    /// This method provides access to the underlying Memory&lt;T&gt; backing store.
    /// Unlike Span&lt;T&gt;, Memory&lt;T&gt; can be stored in fields and passed across async boundaries.
    /// </para>
    /// <para><b>For Beginners:</b> This gives you access to the vector's data in a format
    /// that can be stored and passed around, unlike Span which must be used immediately.</para>
    /// </remarks>
    internal ReadOnlyMemory<T> AsMemory()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // Raw access: from here nothing guarantees this vector outlives the caller's use of the data, so its array
        // (if it is a tracked result buffer) is never recycled. Leases (Lease/LeaseWritable) keep the vector alive instead.
        ResultOwner?.MarkEscaped();
        EnsureMaterialized();
        return _memory;
    }

    /// <summary>
    /// The read side of raw storage access: the elements, current on the host, with no copy-on-write check.
    /// </summary>
    /// <remarks>
    /// <see cref="GetDataArrayUnmarked"/> hands out a writable <c>T[]</c>, so it must refuse while a copy-on-write peer
    /// shares the storage: a write through it would reach the peer. Reads cannot harm a peer, and the read-only type
    /// makes a write through this accessor a compile error rather than a convention. Like GetDataArrayUnmarked it
    /// materializes deferred storage and completes a pending device download first.
    /// </remarks>
    internal ReadOnlyMemory<T> ReadMemory()
    {
        // Raw access: nothing guarantees this vector outlives the caller's use of the memory, so a tracked result
        // buffer must not be recycled under it.
        ResultOwner?.MarkEscaped();
        return ReadMemoryUnmarked();
    }

    /// <summary><see cref="ReadMemory"/> without the escape mark, for a caller that keeps this vector alive (a lease).</summary>
    internal ReadOnlyMemory<T> ReadMemoryUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        SyncHostFromDevice();
        return _memory;
    }

    /// <summary>
    /// The read form of <see cref="LeaseArray"/>: the elements as read-only memory, with this vector kept alive until the
    /// lease is disposed. Never trips the copy-on-write guard; hand it to an array kernel with ReadOnlyKernelArray.Of.
    /// </summary>
    internal ReadMemoryLease<T> LeaseReadMemory() => new(this, ReadMemoryUnmarked());

    /// <summary><see cref="AsMemory"/> without the escape mark; see <see cref="AsWritableMemoryUnmarked"/>.</summary>
    internal ReadOnlyMemory<T> AsMemoryUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        return _memory;
    }

    /// <summary>
    /// Gets a writable memory view of the vector's data without copying.
    /// </summary>
    /// <returns>A writable memory over the vector's elements.</returns>
    /// <remarks>
    /// <para><b>Issue #693: Memory&lt;T&gt; Migration</b></para>
    /// <para>
    /// This method provides direct writable access to the underlying Memory&lt;T&gt; backing store.
    /// </para>
    /// <para><b>Warning:</b> Use with caution - modifications affect the vector directly.</para>
    /// </remarks>
    /// <summary>
    /// <see cref="AsWritableMemory"/> without the escape mark, for a caller that keeps this vector alive while it uses
    /// the memory (a <see cref="KeepAliveScope"/> on its owner) and does not let the memory outlive that scope.
    /// </summary>
    internal Memory<T> AsWritableMemoryUnmarked()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
        _onWrite?.Invoke();
        EnsureMaterialized();
        NoteDerivedCacheWrite();
        return _memory;
    }

    internal Memory<T> AsWritableMemory()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        // Raw access: from here nothing guarantees this vector outlives the caller's use of the data, so its array
        // (if it is a tracked result buffer) is never recycled. Leases (Lease/LeaseWritable) keep the vector alive instead.
        ResultOwner?.MarkEscaped();
        _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
        _onWrite?.Invoke();
        EnsureMaterialized();
        NoteDerivedCacheWrite();
        return _memory;
    }

    /// <summary>
    /// Creates a new vector that is a copy of this vector.
    /// </summary>
    /// <returns>A new vector containing the same elements as this vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a complete duplicate of your vector.
    /// The new vector will have the same values, but changes to one won't affect the other.</para>
    /// </remarks>
    public virtual VectorBase<T> Clone()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        return CreateInstance(_memory.ToArray());
    }

    /// <summary>
    /// Creates a new empty vector with zero elements.
    /// </summary>
    /// <returns>A new empty vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector with no elements.
    /// It's like an empty list or array.</para>
    /// </remarks>
    public static VectorBase<T> Empty()
    {
        return new Vector<T>(0);
    }

    /// <summary>
    /// Creates a new vector of the specified size with all elements set to zero.
    /// </summary>
    /// <param name="size">The size of the vector to create.</param>
    /// <returns>A new vector with all elements set to zero.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector filled with zeros.
    /// For example, Zeros(3) would create the vector [0,0,0].</para>
    /// </remarks>
    public virtual VectorBase<T> Zeros(int size)
    {
        var result = CreateInstance(size);
        // Use vectorized Fill for SIMD acceleration
        _numOps.Fill(result.AsWritableSpanUnmarked(), _numOps.Zero);

        return result;
    }

    /// <summary>
    /// Creates a new vector containing a portion of this vector.
    /// </summary>
    /// <param name="startIndex">The zero-based starting index of the subvector.</param>
    /// <param name="length">The number of elements in the subvector.</param>
    /// <returns>A new vector containing the specified portion of this vector.</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when startIndex is negative or greater than or equal to the vector's length,
    /// or when length is negative or would extend beyond the end of the vector.
    /// </exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This extracts a smaller part of your vector.
    /// For example, if your vector is [10,20,30,40,50], then GetSubVector(1,3) would
    /// give you [20,30,40] - starting at position 1 (the second element) and taking 3 elements.</para>
    /// </remarks>
    public VectorBase<T> GetSubVector(int startIndex, int length)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (startIndex < 0 || startIndex > this.Length)
            throw new ArgumentOutOfRangeException(nameof(startIndex), "Start index must be between 0 and the vector length (inclusive).");
        if (length < 0 || startIndex + length > this.Length)
            throw new ArgumentOutOfRangeException(nameof(length), "Length must be non-negative and the range must not exceed the vector bounds.");

        EnsureMaterialized();
        VectorBase<T> subVector = CreateInstance(length);
        _numOps.Copy(_memory.Span.Slice(startIndex, length), subVector.AsWritableSpan());

        return subVector;
    }

    /// <summary>
    /// Finds the index of the first occurrence of the specified value in the vector.
    /// </summary>
    /// <param name="item">The value to locate in the vector.</param>
    /// <returns>The zero-based index of the first occurrence of the value, or -1 if not found.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This searches for a specific value in your vector and tells you
    /// its position. For example, in the vector [5,10,15,10], IndexOf(10) would return 1
    /// because 10 first appears at position 1 (the second element). If the value isn't found,
    /// it returns -1.</para>
    /// </remarks>
    public virtual int IndexOf(T item)
    {
        for (int i = 0; i < Length; i++)
        {
            if (_numOps.Equals(this[i], item))
            {
                return i;
            }
        }

        return -1;
    }

    /// <summary>
    /// Creates a new vector that is a copy of this vector with one element changed.
    /// </summary>
    /// <param name="index">The zero-based index of the element to change.</param>
    /// <param name="value">The new value for the element.</param>
    /// <returns>A new vector with the specified element changed.</returns>
    /// <exception cref="ArgumentOutOfRangeException">Thrown when index is outside the valid range.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a copy of your vector but changes one specific value.
    /// For example, if your vector is [1,2,3] and you call SetValue(1, 9), you'll get a new vector [1,9,3]
    /// where the element at position 1 (the second element) has been changed to 9.</para>
    /// </remarks>
    public VectorBase<T> SetValue(int index, T value)
    {
        if (index < 0 || index >= this.Length)
            throw new ArgumentOutOfRangeException(nameof(index));

        VectorBase<T> newVector = this.Clone();
        newVector[index] = value;

        return newVector;
    }

    /// <summary>
    /// Creates a new vector with all elements set to the specified value.
    /// </summary>
    /// <param name="length">The length of the vector to create.</param>
    /// <param name="value">The value to assign to all elements.</param>
    /// <returns>A new vector with all elements set to the specified value.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector where every position contains the same value.
    /// For example, CreateDefault(3, 5) would create the vector [5,5,5] - a vector of length 3
    /// where each element is 5.</para>
    /// </remarks>
    public static Vector<T> CreateDefault(int length, T value)
    {
        Vector<T> vector = new(length);
        // Use vectorized Fill for SIMD acceleration
        _numOps.Fill(vector.AsWritableSpan(), value);

        return vector;
    }

    /// <summary>
    /// Calculates the arithmetic mean (average) of all elements in the vector.
    /// </summary>
    /// <returns>The mean value of the vector's elements.</returns>
    /// <exception cref="InvalidOperationException">Thrown when the vector is empty.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This calculates the average of all numbers in your vector.
    /// For example, the mean of [2,4,6] is (2+4+6)/3 = 4. This is a common operation in data analysis
    /// to find the "center" of your data.</para>
    /// </remarks>
    public virtual T Mean()
    {
        if (Length == 0) throw new InvalidOperationException("Cannot calculate mean of an empty vector.");
        return _numOps.Divide(this.Sum(), _numOps.FromDouble(Length));
    }

    /// <summary>
    /// Calculates the sum of all elements in the vector.
    /// </summary>
    /// <returns>The sum of all elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This adds up all the numbers in your vector.
    /// For example, the sum of [1,2,3] is 1+2+3 = 6. Summing is a basic operation
    /// used in many statistical calculations.</para>
    /// <para><b>Performance:</b> This method uses SIMD-accelerated operations for float/double types
    /// via TensorPrimitives, providing 8-12x speedup for large vectors.</para>
    /// </remarks>
    public virtual T Sum()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        return _numOps.Sum(_memory.Span);
    }

    /// <summary>
    /// Calculates the L2 norm (Euclidean norm) of the vector.
    /// </summary>
    /// <returns>The L2 norm of the vector.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The L2 norm is the "length" or "magnitude" of a vector in a mathematical sense.
    /// It's calculated by taking the square root of the sum of squares of all elements.
    /// For example, the L2 norm of [3,4] is sqrt(3^2 + 4^2) = sqrt(9 + 16) = sqrt(25) = 5.
    /// This is commonly used in machine learning to measure the "size" of vectors or the distance between points.</para>
    /// </remarks>
    public virtual T L2Norm()
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        var span = _memory.Span;
        T sumOfSquares = _numOps.Dot(span, span);

        return _numOps.Sqrt(sumOfSquares);
    }

    /// <summary>
    /// Creates a new vector by applying a function to each element of this vector.
    /// </summary>
    /// <typeparam name="TResult">The type of elements in the resulting vector.</typeparam>
    /// <param name="function">The function to apply to each element.</param>
    /// <returns>A new vector containing the transformed elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This lets you change every element in your vector using a formula.
    /// For example, if you have a vector [1,2,3] and you apply a function that doubles each number,
    /// you'll get [2,4,6]. This is useful for operations like scaling data or applying mathematical
    /// transformations to your values.</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public virtual VectorBase<TResult> Transform<TResult>(Func<T, TResult> function)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        var result = CreateInstance<TResult>(Length);
        var span = _memory.Span;
        for (int i = 0; i < Length; i++)
        {
            result[i] = function(span[i]);
        }

        return result;
    }

    /// <summary>
    /// Creates a new vector by applying a function to each element and its index in this vector.
    /// </summary>
    /// <typeparam name="TResult">The type of elements in the resulting vector.</typeparam>
    /// <param name="function">The function to apply to each element and its index.</param>
    /// <returns>A new vector containing the transformed elements.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Similar to the other Transform method, but this one also gives you
    /// the position (index) of each element as you transform it. This is useful when the transformation
    /// depends on where the element is located in the vector. For example, you might want to multiply
    /// each element by its position: [1,2,3] would become [1*0, 2*1, 3*2] = [0,2,6].</para>
    /// </remarks>
    [MethodImpl(Hot)]
    public virtual VectorBase<TResult> Transform<TResult>(Func<T, int, TResult> function)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        EnsureMaterialized();
        var result = CreateInstance<TResult>(Length);
        var span = _memory.Span;
        for (int i = 0; i < Length; i++)
        {
            result[i] = function(span[i], i);
        }

        return result;
    }

    /// <summary>
    /// Creates a new vector of the specified size with all elements set to one.
    /// </summary>
    /// <param name="size">The size of the vector to create.</param>
    /// <returns>A new vector with all elements set to one.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector filled with ones.
    /// For example, Ones(3) would create the vector [1,1,1]. Vectors of ones are often used
    /// in machine learning algorithms, particularly when working with bias terms in models.</para>
    /// </remarks>
    public virtual VectorBase<T> Ones(int size)
    {
        var result = CreateInstance(size);
        // Use vectorized Fill for SIMD acceleration
        _numOps.Fill(result.AsWritableSpanUnmarked(), _numOps.One);

        return result;
    }

    /// <summary>
    /// Creates a new vector of the specified size with all elements set to the default value.
    /// </summary>
    /// <param name="size">The size of the vector to create.</param>
    /// <param name="defaultValue">The value to assign to all elements.</param>
    /// <returns>A new vector with all elements set to the default value.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a vector where every position contains the same value.
    /// For example, Default(3, 5) would create the vector [5,5,5] - a vector of length 3
    /// where each element is 5. This is useful when you need a starting point for algorithms
    /// that require vectors with specific initial values.</para>
    /// </remarks>
    public virtual VectorBase<T> Default(int size, T defaultValue)
    {
        var result = CreateInstance(size);
        // Use vectorized Fill for SIMD acceleration
        _numOps.Fill(result.AsWritableSpanUnmarked(), defaultValue);

        return result;
    }

    /// <summary>
    /// Creates a new empty vector of the specified size.
    /// </summary>
    /// <param name="size">The size of the vector to create.</param>
    /// <returns>A new empty vector of the specified size.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is an internal method that creates a new vector of a specific size.
    /// Derived classes must implement this to create the correct type of vector.</para>
    /// </remarks>
    protected abstract VectorBase<T> CreateInstance(int size);

    /// <summary>
    /// Creates a new vector with the specified data.
    /// </summary>
    /// <param name="data">The data to initialize the vector with.</param>
    /// <returns>A new vector containing the specified data.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is an internal method that creates a new vector from existing data.
    /// Derived classes must implement this to create the correct type of vector.</para>
    /// </remarks>
    protected abstract VectorBase<T> CreateInstance(T[] data);

    /// <summary>
    /// Creates a new vector of a different type with the specified size.
    /// </summary>
    /// <typeparam name="TResult">The type of elements in the resulting vector.</typeparam>
    /// <param name="size">The size of the vector to create.</param>
    /// <returns>A new empty vector of the specified type and size.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is an internal method that creates a new vector with a different
    /// element type. This is used when transforming vectors from one type to another, such as
    /// converting a vector of integers to a vector of doubles.</para>
    /// </remarks>
    protected abstract VectorBase<TResult> CreateInstance<TResult>(int size);

    /// <summary>
    /// Adds another vector to this vector, element by element.
    /// </summary>
    /// <param name="other">The vector to add to this vector.</param>
    /// <returns>A new vector containing the sum of the two vectors.</returns>
    /// <exception cref="ArgumentException">Thrown when the vectors have different lengths.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This adds two vectors together by adding their corresponding elements.
    /// For example, [1,2,3] + [4,5,6] = [5,7,9]. Vector addition is a fundamental operation in
    /// linear algebra and is used extensively in machine learning algorithms.</para>
    /// <para><b>Performance:</b> This method uses SIMD-accelerated operations for float/double types
    /// via TensorPrimitives, providing 5-15x speedup for large vectors.</para>
    /// </remarks>
    public virtual VectorBase<T> Add(VectorBase<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (Length != other.Length)
            throw new ArgumentException("Vectors must have the same length");

        var result = CreateInstance(Length);
        EnsureMaterialized(); other.EnsureMaterialized();
        _numOps.Add(_memory.Span, other._memory.Span, result.AsWritableSpanUnmarked());
        return result;
    }

    /// <summary>
    /// Adds another vector to this vector in-place, modifying this vector.
    /// </summary>
    /// <param name="other">The vector to add to this vector.</param>
    /// <exception cref="ArgumentException">Thrown when the vectors have different lengths.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This adds another vector to this vector, modifying the current vector
    /// instead of creating a new one. This is more memory-efficient when you don't need to preserve
    /// the original vector.</para>
    /// <para><b>Performance:</b> This method performs zero allocations and uses SIMD-accelerated operations,
    /// making it significantly faster than the regular Add method for repeated operations.</para>
    /// </remarks>
    public virtual void AddInPlace(VectorBase<T> other)
    {
        using var written = new WriteNotice(this);
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
        if (Length != other.Length)
            throw new ArgumentException("Vectors must have the same length");

#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        var otherArr = other._cachedArray;
        if (arr is not null && otherArr is not null)
        {
            if (typeof(T) == typeof(double))
            {
                var dArr = Unsafe.As<T[], double[]>(ref arr);
                var dOther = Unsafe.As<T[], double[]>(ref otherArr);
                SimdKernels.VectorAdd((ReadOnlySpan<double>)dOther, (ReadOnlySpan<double>)dArr, dArr);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                var fArr = Unsafe.As<T[], float[]>(ref arr);
                var fOther = Unsafe.As<T[], float[]>(ref otherArr);
                SimdKernels.VectorAdd((ReadOnlySpan<float>)fOther, (ReadOnlySpan<float>)fArr, fArr);
                return;
            }
        }
#endif
        EnsureMaterialized(); other.EnsureMaterialized();
        _numOps.Add(_memory.Span, other._memory.Span, _memory.Span);
    }

    /// <summary>
    /// Adds another vector to this vector, storing the result in the destination span.
    /// </summary>
    /// <param name="other">The vector to add to this vector.</param>
    /// <param name="destination">The span to store the result in.</param>
    /// <exception cref="ArgumentException">Thrown when the vectors have different lengths or destination is too small.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This adds two vectors and stores the result in a pre-allocated buffer,
    /// avoiding any memory allocation. This is the fastest way to add vectors when you can reuse buffers.</para>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated addition - matches TensorPrimitives performance.</para>
    /// </remarks>
    public virtual void Add(VectorBase<T> other, Span<T> destination)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (Length != other.Length)
            throw new ArgumentException("Vectors must have the same length");
        if (destination.Length < Length)
            throw new ArgumentException("Destination span is too small", nameof(destination));

#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        var otherArr = other._cachedArray;
        if (arr is not null && otherArr is not null)
        {
            if (typeof(T) == typeof(double))
            {
                ref T sd = ref MemoryMarshal.GetReference(destination);
                SimdKernels.VectorAdd(
                    (ReadOnlySpan<double>)Unsafe.As<T[], double[]>(ref arr),
                    (ReadOnlySpan<double>)Unsafe.As<T[], double[]>(ref otherArr),
                    MemoryMarshal.CreateSpan(ref Unsafe.As<T, double>(ref sd), Length));
                return;
            }
            if (typeof(T) == typeof(float))
            {
                ref T sd = ref MemoryMarshal.GetReference(destination);
                SimdKernels.VectorAdd(
                    (ReadOnlySpan<float>)Unsafe.As<T[], float[]>(ref arr),
                    (ReadOnlySpan<float>)Unsafe.As<T[], float[]>(ref otherArr),
                    MemoryMarshal.CreateSpan(ref Unsafe.As<T, float>(ref sd), Length));
                return;
            }
        }
#endif
        EnsureMaterialized(); other.EnsureMaterialized();
        _numOps.Add(_memory.Span, other._memory.Span, destination);
    }

    /// <summary>
    /// Subtracts another vector from this vector, element by element.
    /// </summary>
    /// <param name="other">The vector to subtract from this vector.</param>
    /// <returns>A new vector containing the difference of the two vectors.</returns>
    /// <exception cref="ArgumentException">Thrown when the vectors have different lengths.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This subtracts one vector from another by subtracting their corresponding elements.
    /// For example, [5,7,9] - [1,2,3] = [4,5,6]. Vector subtraction is commonly used in machine learning
    /// to calculate differences between data points or to measure how far predictions are from actual values.</para>
    /// <para><b>Performance:</b> This method uses SIMD-accelerated operations for float/double types
    /// via TensorPrimitives, providing 5-15x speedup for large vectors.</para>
    /// </remarks>
    public virtual VectorBase<T> Subtract(VectorBase<T> other)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (Length != other.Length)
            throw new ArgumentException("Vectors must have the same length");

        var result = CreateInstance(Length);
        EnsureMaterialized(); other.EnsureMaterialized();
        _numOps.Subtract(_memory.Span, other._memory.Span, result.AsWritableSpanUnmarked());
        return result;
    }

    /// <summary>
    /// Subtracts another vector from this vector in-place, modifying this vector.
    /// </summary>
    /// <param name="other">The vector to subtract from this vector.</param>
    /// <exception cref="ArgumentException">Thrown when the vectors have different lengths.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> This subtracts another vector from this vector, modifying the current vector
    /// instead of creating a new one. This is more memory-efficient when you don't need to preserve
    /// the original vector.</para>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated subtraction.</para>
    /// </remarks>
    public virtual void SubtractInPlace(VectorBase<T> other)
    {
        using var written = new WriteNotice(this);
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
        if (Length != other.Length)
            throw new ArgumentException("Vectors must have the same length");

#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        var otherArr = other._cachedArray;
        if (arr is not null && otherArr is not null)
        {
            if (typeof(T) == typeof(double))
            {
                var dArr = Unsafe.As<T[], double[]>(ref arr);
                var dOther = Unsafe.As<T[], double[]>(ref otherArr);
                SimdKernels.VectorSubtract((ReadOnlySpan<double>)dArr, (ReadOnlySpan<double>)dOther, dArr);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                var fArr = Unsafe.As<T[], float[]>(ref arr);
                var fOther = Unsafe.As<T[], float[]>(ref otherArr);
                SimdKernels.VectorSubtract((ReadOnlySpan<float>)fArr, (ReadOnlySpan<float>)fOther, fArr);
                return;
            }
        }
#endif
        EnsureMaterialized(); other.EnsureMaterialized();
        _numOps.Subtract(_memory.Span, other._memory.Span, _memory.Span);
    }

    /// <summary>
    /// Subtracts another vector from this vector, storing the result in the destination span.
    /// </summary>
    /// <param name="other">The vector to subtract from this vector.</param>
    /// <param name="destination">The span to store the result in.</param>
    /// <exception cref="ArgumentException">Thrown when the vectors have different lengths or destination is too small.</exception>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated subtraction.</para>
    /// </remarks>
    public virtual void Subtract(VectorBase<T> other, Span<T> destination)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        using var keepOtherAlive = new KeepAliveScope(other); // reads other's storage directly below
        if (Length != other.Length)
            throw new ArgumentException("Vectors must have the same length");
        if (destination.Length < Length)
            throw new ArgumentException("Destination span is too small", nameof(destination));

#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        var otherArr = other._cachedArray;
        if (arr is not null && otherArr is not null)
        {
            if (typeof(T) == typeof(double))
            {
                ref T sd = ref MemoryMarshal.GetReference(destination);
                SimdKernels.VectorSubtract(
                    (ReadOnlySpan<double>)Unsafe.As<T[], double[]>(ref arr),
                    (ReadOnlySpan<double>)Unsafe.As<T[], double[]>(ref otherArr),
                    MemoryMarshal.CreateSpan(ref Unsafe.As<T, double>(ref sd), Length));
                return;
            }
            if (typeof(T) == typeof(float))
            {
                ref T sd = ref MemoryMarshal.GetReference(destination);
                SimdKernels.VectorSubtract(
                    (ReadOnlySpan<float>)Unsafe.As<T[], float[]>(ref arr),
                    (ReadOnlySpan<float>)Unsafe.As<T[], float[]>(ref otherArr),
                    MemoryMarshal.CreateSpan(ref Unsafe.As<T, float>(ref sd), Length));
                return;
            }
        }
#endif
        EnsureMaterialized(); other.EnsureMaterialized();
        _numOps.Subtract(_memory.Span, other._memory.Span, destination);
    }

    /// <summary>
    /// Multiplies each element of this vector by a scalar value.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply by.</param>
    /// <returns>A new vector with each element multiplied by the scalar.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This multiplies every element in your vector by the same number (scalar).
    /// For example, if you multiply [1,2,3] by 2, you get [2,4,6]. Scalar multiplication is used to
    /// scale vectors, which is useful in many AI algorithms like gradient descent where you need to
    /// adjust values by a learning rate.</para>
    /// <para><b>Performance:</b> Uses SIMD-accelerated operations (5-15x faster with AVX2).</para>
    /// </remarks>
    public virtual VectorBase<T> Multiply(T scalar)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var result = CreateInstance(Length);
        EnsureMaterialized();
        _numOps.MultiplyScalar(_memory.Span, scalar, result.AsWritableSpanUnmarked());
        return result;
    }

    /// <summary>
    /// Multiplies each element of this vector by a scalar value in-place.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply by.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> This multiplies every element in your vector by the same number,
    /// modifying the current vector instead of creating a new one.</para>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated multiplication.</para>
    /// </remarks>
    public virtual void MultiplyInPlace(T scalar)
    {
        using var written = new WriteNotice(this);
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        if (arr is not null)
        {
            if (typeof(T) == typeof(double))
            {
                var dArr = Unsafe.As<T[], double[]>(ref arr);
                SimdKernels.MultiplyScalar((ReadOnlySpan<double>)dArr, Unsafe.As<T, double>(ref scalar), dArr);
                return;
            }
            if (typeof(T) == typeof(float))
            {
                var fArr = Unsafe.As<T[], float[]>(ref arr);
                SimdKernels.MultiplyScalar((ReadOnlySpan<float>)fArr, Unsafe.As<T, float>(ref scalar), fArr);
                return;
            }
        }
#endif
        EnsureMaterialized();
        _numOps.MultiplyScalar(_memory.Span, scalar, _memory.Span);
    }

    /// <summary>
    /// Multiplies each element of this vector by a scalar value, storing the result in the destination span.
    /// </summary>
    /// <param name="scalar">The scalar value to multiply by.</param>
    /// <param name="destination">The span to store the result in.</param>
    /// <exception cref="ArgumentException">Thrown when destination is too small.</exception>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated multiplication.</para>
    /// </remarks>
    public virtual void Multiply(T scalar, Span<T> destination)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (destination.Length < Length)
            throw new ArgumentException("Destination span is too small", nameof(destination));

#if NET5_0_OR_GREATER
        var arr = _cachedArray;
        if (arr is not null)
        {
            if (typeof(T) == typeof(double))
            {
                var dArr = Unsafe.As<T[], double[]>(ref arr);
                ref T dstart = ref MemoryMarshal.GetReference(destination);
                SimdKernels.MultiplyScalar(
                    (ReadOnlySpan<double>)dArr,
                    Unsafe.As<T, double>(ref scalar),
                    MemoryMarshal.CreateSpan(ref Unsafe.As<T, double>(ref dstart), Length));
                return;
            }
            if (typeof(T) == typeof(float))
            {
                var fArr = Unsafe.As<T[], float[]>(ref arr);
                ref T dstart = ref MemoryMarshal.GetReference(destination);
                SimdKernels.MultiplyScalar(
                    (ReadOnlySpan<float>)fArr,
                    Unsafe.As<T, float>(ref scalar),
                    MemoryMarshal.CreateSpan(ref Unsafe.As<T, float>(ref dstart), Length));
                return;
            }
        }
#endif
        EnsureMaterialized();
        _numOps.MultiplyScalar(_memory.Span, scalar, destination);
    }

    /// <summary>
    /// Divides each element of this vector by a scalar value.
    /// </summary>
    /// <param name="scalar">The scalar value to divide by.</param>
    /// <returns>A new vector with each element divided by the scalar.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This divides every element in your vector by the same number (scalar).
    /// For example, if you divide [2,4,6] by 2, you get [1,2,3]. Division is often used in
    /// normalization, where you might divide by the sum or maximum value to scale your data
    /// to a specific range.</para>
    /// <para><b>Performance:</b> Uses SIMD-accelerated operations (5-15x faster with AVX2).</para>
    /// </remarks>
    public virtual VectorBase<T> Divide(T scalar)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        var result = CreateInstance(Length);
        EnsureMaterialized();
        _numOps.DivideScalar(_memory.Span, scalar, result.AsWritableSpanUnmarked());
        return result;
    }

    /// <summary>
    /// Divides each element of this vector by a scalar value in-place.
    /// </summary>
    /// <param name="scalar">The scalar value to divide by.</param>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated division.</para>
    /// </remarks>
    public virtual void DivideInPlace(T scalar)
    {
        using var written = new WriteNotice(this);
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        _beforeWriteOwner?.EnsureDataVectorWriteAllowed();
        EnsureMaterialized();
        _numOps.DivideScalar(_memory.Span, scalar, _memory.Span);
    }

    /// <summary>
    /// Divides each element of this vector by a scalar value, storing the result in the destination span.
    /// </summary>
    /// <param name="scalar">The scalar value to divide by.</param>
    /// <param name="destination">The span to store the result in.</param>
    /// <exception cref="ArgumentException">Thrown when destination is too small.</exception>
    /// <remarks>
    /// <para><b>Performance:</b> Zero-allocation SIMD-accelerated division.</para>
    /// </remarks>
    public virtual void Divide(T scalar, Span<T> destination)
    {
        using var keepThis = new KeepAliveScope(this);   // holds this while its storage is in use
        if (destination.Length < Length)
            throw new ArgumentException("Destination span is too small", nameof(destination));

        EnsureMaterialized();
        _numOps.DivideScalar(_memory.Span, scalar, destination);
    }

    /// <summary>
    /// Returns a string representation of the vector.
    /// </summary>
    /// <returns>A string showing the vector's elements in square brackets, separated by commas.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This converts your vector to a readable text format.
    /// For example, a vector containing the values 1, 2, and 3 would be displayed as "[1, 2, 3]".
    /// This is helpful for debugging or displaying results to users.</para>
    /// </remarks>
    public override string ToString()
    {
        EnsureMaterialized();
        using var keepThis = new KeepAliveScope(this);
        var span = _memory.Span;
        if (span.Length == 0) return "[]";
#if NET6_0_OR_GREATER
        var sb = new System.Text.StringBuilder(span.Length * 6 + 2);
        sb.Append('[');
        sb.Append($"{span[0]}");
        for (int i = 1; i < span.Length; i++)
        {
            sb.Append(", ");
            sb.Append($"{span[i]}");
        }
        sb.Append(']');
        return sb.ToString();
#else
        return $"[{string.Join(", ", _memory.ToArray())}]";
#endif
    }
}
