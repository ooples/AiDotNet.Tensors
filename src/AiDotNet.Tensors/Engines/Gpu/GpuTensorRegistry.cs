using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Gpu;

/// <summary>
/// Accounts for GPU buffer registrations. The storage shared by a tensor and its views owns
/// the buffer. A raw buffer registration is controlled by its returned handle.
/// </summary>
/// <remarks>
/// The registry never frees another owner's buffer. Only the owner knows when the data is no
/// longer required, including by a queued operation. Statistics describe registered allocations,
/// not all device memory or memory held by an allocator's pool.
/// </remarks>
public sealed class GpuTensorRegistry : IDisposable
{
    private readonly object _gate = new();
    private readonly Dictionary<int, TensorEntry> _tensors = new();
    private readonly bool _hasLimit;
    private int _nextId;
    private int _nextPrune = 64;
    private long _totalAllocatedBytes;
    private long _reservedBytes;
    private bool _disposed;

    /// <summary>Number of current registrations.</summary>
    public int TensorCount
    {
        get { lock (_gate) { PruneReleased(); return _tensors.Count; } }
    }

    /// <summary>Bytes held by registered allocations.</summary>
    public long TotalAllocatedBytes
    {
        get { lock (_gate) { PruneReleased(); return _totalAllocatedBytes; } }
    }

    /// <summary>Configured share of device capacity, in bytes. Zero also denotes an unknown capacity.</summary>
    public long MaxMemoryBytes { get; }

    /// <summary>
    /// Fraction of the allowance consumed. A positive allocation against a zero allowance has infinite
    /// usage. An unreported capacity has no measurable usage fraction.
    /// </summary>
    public double MemoryUsage => Usage(TotalAllocatedBytes);

    /// <summary>True when current registrations exceed the configured allowance.</summary>
    public bool IsUnderMemoryPressure => _hasLimit && TotalAllocatedBytes > MaxMemoryBytes;

    /// <summary>Creates a registry with a snapshot of the device's memory allowance.</summary>
    public GpuTensorRegistry(IDirectGpuBackend backend, GpuExecutionOptions? options = null)
    {
        if (backend is null) throw new ArgumentNullException(nameof(backend));
        double fraction = (options ?? new GpuExecutionOptions()).MaxMemoryUsage;
        if (double.IsNaN(fraction) || fraction < 0 || fraction > 1)
            throw new ArgumentOutOfRangeException(nameof(options), "MaxMemoryUsage must be between 0 and 1.");
        long capacity = Math.Max(0, backend.GlobalMemoryBytes);
        _hasLimit = capacity > 0 || fraction == 0;
        // A long.MaxValue device capacity rounds to 2^63 when converted to double.
        MaxMemoryBytes = fraction == 1 ? capacity : (long)(capacity * fraction);
    }

    private double Usage(long bytes) => MaxMemoryBytes > 0
        ? (double)bytes / MaxMemoryBytes
        : _hasLimit && bytes > 0 ? double.PositiveInfinity : 0;

    /// <summary>Tracks a GPU tensor, up to the lifetime of its storage or the returned registration.</summary>
    public TensorRegistration Register(Tensor<float> tensor)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        lock (_gate)
        {
            ThrowIfDisposed();
            if (tensor.IsDisposed) throw new ObjectDisposedException(nameof(tensor));
            return RegisterCore(tensor.Buffer, tensor.Role, tensor);
        }
    }

    /// <summary>
    /// Registers a raw allocation for observation, even if it already exceeds the allowance.
    /// Dispose the returned handle when the allocation is released. This does not dispose the buffer.
    /// </summary>
    public TensorRegistration RegisterBuffer(IGpuBuffer buffer, GpuTensorRole role)
    {
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        lock (_gate)
        {
            ThrowIfDisposed();
            return RegisterCore<float>(buffer, role, null);
        }
    }

    // Reserve before calling the backend. Avoid holding the registry lock while device work
    // is queued, and account for concurrent callers until their allocations are committed.
    internal Reservation Reserve(long bytes)
    {
        // A tensor nothing references stays registered until a collection clears it: collect before refusing.
        bool collect;
        lock (_gate)
        {
            ThrowIfDisposed();
            collect = _hasLimit && _tensors.Count > 0 && bytes <= MaxMemoryBytes && !Fits(bytes);
            if (collect)
            {
                PruneReleased();
                collect = !Fits(bytes);
            }
        }
        if (collect) DeviceMemoryReclaim.CollectUnreachable();
        lock (_gate)
        {
            ThrowIfDisposed();
            CheckAvailable(bytes, _reservedBytes);
            _reservedBytes = checked(_reservedBytes + bytes);
        }
        return t_reservation = new Reservation(this, bytes, t_reservation);
    }

    // The context allocation this thread is making. A backend that wants a larger block for it asks TryReservePadding.
    [ThreadStatic] private static Reservation? t_reservation;

    internal sealed class Reservation
    {
        internal Reservation(GpuTensorRegistry registry, long bytes, Reservation? outer)
        {
            Registry = registry;
            Requested = Bytes = bytes;
            Outer = outer;
        }

        internal GpuTensorRegistry Registry { get; }
        internal Reservation? Outer { get; }
        internal long Requested { get; }
        internal long Bytes { get; set; }   // with padding; guarded by the registry's _gate
    }

    /// <summary>See <see cref="ModelGpuMemory.TryReservePadding"/>.</summary>
    internal static bool TryReservePadding(long padding, ModelGpuMemory.Charge? charge)
    {
        if (t_reservation is not { } reservation) return charge?.TryReservePadding(padding) != false;
        var registry = reservation.Registry;
        lock (registry._gate)
        {
            long more = reservation.Requested + padding - reservation.Bytes;
            if (more > 0 && registry._hasLimit && !registry.Fits(more)) return false;
            // Asked under _gate, so that no other request sees padding here that the model then refuses.
            if (charge?.TryReservePadding(padding) == false) return false;
            if (more <= 0) return true;
            registry._reservedBytes += more;
            reservation.Bytes += more;
            return true;
        }
    }

    // Under _gate.
    private void EndReservation(Reservation reservation)
    {
        _reservedBytes -= reservation.Bytes;
        reservation.Bytes = 0;
        if (ReferenceEquals(t_reservation, reservation)) t_reservation = reservation.Outer;
    }

    private bool Fits(long bytes) => bytes <= MaxMemoryBytes - _totalAllocatedBytes - _reservedBytes;

    internal void CancelReservation(Reservation reservation)
    {
        lock (_gate) EndReservation(reservation);
    }

    private void CheckAvailable(long requested, long otherReservations)
    {
        if (!_hasLimit) return;
        if (requested <= MaxMemoryBytes - _totalAllocatedBytes - otherReservations) return;
        // Release only stale registrations. Even temporary tensors can still be needed by
        // a view or a queued kernel. A context allocation cannot replay that work on CPU.
        PruneReleased();
        long available = Math.Max(0, MaxMemoryBytes - _totalAllocatedBytes - otherReservations);
        if (requested > available)
            throw new OutOfMemoryException(
                $"GPU context memory budget exceeded: allocated={_totalAllocatedBytes} bytes, " +
                $"requested={requested} bytes, available={available} bytes, budget={MaxMemoryBytes} bytes, " +
                $"reserved={otherReservations} bytes.");
    }

    internal void TrackAllocation<T>(Tensor<T> tensor, IGpuBuffer buffer, GpuTensorRole role, Reservation reservation)
    {
        lock (_gate)
        {
            ThrowIfDisposed();
            // A backend may round allocations up. Validate the real allocation before publishing it.
            long actualBytes = PhysicalBytes(buffer);
            CheckAvailable(actualBytes, _reservedBytes - reservation.Bytes);
            RegisterCore(buffer, role, tensor, actualBytes);
            EndReservation(reservation);
        }
    }

    // SizeInBytes is what was asked for on CUDA, HIP and OpenCL; a pooled block can be larger. Capacity counts 32-bit words.
    private static long PhysicalBytes(IGpuBuffer buffer)
        => buffer is IPoolableGpuBuffer block && ReferenceEquals(GpuBufferViewRoot.Of(buffer), buffer)
            ? Math.Max(buffer.SizeInBytes, (long)block.Capacity * sizeof(float)) : buffer.SizeInBytes;

    private TensorRegistration RegisterCore<T>(IGpuBuffer buffer, GpuTensorRole role, Tensor<T>? tensor,
        long? contextAllocationBytes = null)
    {
        long size = contextAllocationBytes ?? buffer.SizeInBytes;
        if (size < 0) throw new ArgumentOutOfRangeException(nameof(buffer), "Buffer size cannot be negative.");
        // Bound stale registrations even on devices with unknown capacity, without scanning
        // every live allocation on every insertion.
        if (_tensors.Count >= _nextPrune) PruneReleased();
        long total = checked(_totalAllocatedBytes + size);
        int id = checked(++_nextId);
        var entry = new TensorEntry(buffer, role, size, contextAllocationBytes.HasValue);
        if (tensor is not null) entry.Observe(tensor);
        _tensors.Add(id, entry);
        _totalAllocatedBytes = total;
        return new TensorRegistration(this, id);
    }

    /// <summary>Tracks a resident tensor unless its buffer is already registered.</summary>
    public bool TryRegister(Tensor<float> tensor)
    {
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        lock (_gate)
        {
            if (_disposed || tensor.IsDisposed || !tensor.IsGpuResident || tensor._gpuBuffer is not { } buffer)
                return false;
            PruneReleased();
            IntPtr handle = buffer.Handle;
            foreach (var entry in _tensors.Values)
                if (entry.IsFor(buffer) || (handle != IntPtr.Zero && entry.Handle == handle))
                    return false;
            RegisterCore(buffer, tensor.Role, tensor);
            return true;
        }
    }

    /// <summary>Checks whether a registration still has an owner.</summary>
    public void Touch(int registrationId)
    {
        lock (_gate)
        {
            if (_tensors.TryGetValue(registrationId, out var entry) && entry.Released)
                Remove(registrationId, entry);
        }
    }

    /// <summary>Stops tracking a registration without changing buffer ownership.</summary>
    public void Unregister(int registrationId)
    {
        lock (_gate)
        {
            if (_tensors.TryGetValue(registrationId, out var entry) && !entry.ContextOwned)
                Remove(registrationId, entry);
        }
    }

    private void Remove(int id, TensorEntry entry)
    {
        _tensors.Remove(id);
        _totalAllocatedBytes -= entry.SizeInBytes;
    }

    /// <summary>
    /// Retires stale registrations. No live allocation has an eviction contract with the registry,
    /// so this method cannot reclaim device bytes and returns zero.
    /// </summary>
    public long TryEvict(long bytesNeeded)
    {
        lock (_gate)
        {
            ThrowIfDisposed();
            PruneReleased();
            return 0;
        }
    }

    private void PruneReleased()
    {
        List<int>? released = null;
        foreach (var pair in _tensors)
            if (pair.Value.Released)
                (released ??= new List<int>()).Add(pair.Key);
        if (released is not null)
            foreach (int id in released) Remove(id, _tensors[id]);
        _nextPrune = Math.Max(64, _tensors.Count * 2);
    }

    /// <summary>Returns the current counts and bytes by tensor role.</summary>
    public Dictionary<GpuTensorRole, (int Count, long Bytes)> GetStatistics() => Snapshot().TensorsByRole;

    internal GpuMemoryStats Snapshot()
    {
        lock (_gate)
        {
            PruneReleased();
            var stats = new Dictionary<GpuTensorRole, (int Count, long Bytes)>();
            foreach (GpuTensorRole role in Enum.GetValues(typeof(GpuTensorRole))) stats[role] = (0, 0);
            foreach (var entry in _tensors.Values)
            {
                stats.TryGetValue(entry.Role, out var current);
                stats[entry.Role] = (current.Count + 1, current.Bytes + entry.SizeInBytes);
            }
            return new GpuMemoryStats
            {
                TotalAllocatedBytes = _totalAllocatedBytes,
                MaxMemoryBytes = MaxMemoryBytes,
                TensorCount = _tensors.Count,
                MemoryUsage = Usage(_totalAllocatedBytes),
                IsUnderPressure = _hasLimit && _totalAllocatedBytes > MaxMemoryBytes,
                TensorsByRole = stats
            };
        }
    }

    /// <summary>Forgets manual registrations. Live context allocations remain charged to their storage.</summary>
    public void Clear()
    {
        lock (_gate)
        {
            foreach (int id in _tensors.Where(pair => !pair.Value.ContextOwned || pair.Value.Released)
                         .Select(pair => pair.Key).ToArray())
                Remove(id, _tensors[id]);
        }
    }

    private void ThrowIfDisposed()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(GpuTensorRegistry));
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        lock (_gate)
        {
            _disposed = true;
            _tensors.Clear();
            _totalAllocatedBytes = 0;
        }
    }

    private sealed class TensorEntry
    {
        // A tensor's buffer is not kept alive from here: it, and what its model is charged for it, go with the tensor.
        private readonly WeakReference<IGpuBuffer> _buffer;
        private IGpuBuffer? _rawBuffer;   // one registered without a tensor stays until its handle is disposed
        internal readonly IntPtr Handle;
        internal readonly GpuTensorRole Role;
        internal readonly long SizeInBytes;
        internal readonly bool ContextOwned;
        private Func<bool>? _released;
        internal bool Released => _released?.Invoke() == true;

        internal TensorEntry(IGpuBuffer buffer, GpuTensorRole role, long size, bool contextOwned)
        {
            _buffer = new WeakReference<IGpuBuffer>(buffer);
            _rawBuffer = buffer;
            Handle = buffer.Handle;
            Role = role;
            SizeInBytes = size;
            ContextOwned = contextOwned;
        }

        internal bool IsFor(IGpuBuffer buffer) => _buffer.TryGetTarget(out var own) && ReferenceEquals(own, buffer);

        internal void Observe<T>(Tensor<T> tensor)
        {
            bool owned = tensor._storage.OwnsGpuBuffer(_rawBuffer!);
            _rawBuffer = null;
            if (owned)
            {
                // The tensor may die before a reshape or another view. Check the shared storage,
                // without retaining it or calling a disposed native buffer.
                var owner = new WeakReference<TensorStorage<T>>(tensor._storage);
                _released = () => !owner.TryGetTarget(out var storage) || !_buffer.TryGetTarget(out var own) || !storage.OwnsGpuBuffer(own);
            }
            else
            {
                var view = new WeakReference<Tensor<T>>(tensor);
                _released = () => !view.TryGetTarget(out var current) || current.IsDisposed
                    || current._gpuBuffer is not { } bound || !IsFor(bound);
            }
        }
    }
}

/// <summary>
/// Handle for a tensor registration that automatically unregisters when disposed.
/// </summary>
public sealed class TensorRegistration : IDisposable
{
    private readonly GpuTensorRegistry _registry;
    private readonly int _id;
    private bool _disposed;

    /// <summary>
    /// Gets the registration ID.
    /// </summary>
    public int Id => _id;

    internal TensorRegistration(GpuTensorRegistry registry, int id)
    {
        _registry = registry;
        _id = id;
    }

    /// <summary>
    /// Marks the tensor as recently used.
    /// </summary>
    public void Touch()
    {
        if (!_disposed)
        {
            _registry.Touch(_id);
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _registry.Unregister(_id);
    }
}
