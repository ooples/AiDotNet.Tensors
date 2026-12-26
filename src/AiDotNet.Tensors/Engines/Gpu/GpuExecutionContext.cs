using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Gpu;

/// <summary>
/// Thread-local execution context for GPU operations.
/// Provides a facade for GPU-resident tensor management with auto-detection.
/// </summary>
/// <remarks>
/// <para>Uploads, empty tensors and zero-filled tensors reserve their device storage before
/// allocation. Exceeding the context's configured memory allowance throws
/// <see cref="OutOfMemoryException"/> without dropping live data. A backend that does not
/// report capacity uses best-effort accounting unless the configured fraction is zero.</para>
/// <para><b>Usage Pattern:</b></para>
/// <code>
/// // Create context for GPU-resident execution
/// using var ctx = GpuExecutionContext.Begin(engine, options);
///
/// // Operations within the context stay GPU-resident
/// var h1 = model.Layer1.Forward(input);
/// var h2 = model.Layer2.Forward(h1);
/// var output = model.Layer3.Forward(h2);
///
/// // GPU data auto-downloads on first CPU access (deferred materialization)
/// ctx.Synchronize();
/// var predictions = output.AsSpan(); // triggers GPU download if needed
/// </code>
/// </remarks>
public sealed class GpuExecutionContext : IDisposable
{
    [ThreadStatic]
    private static GpuExecutionContext? _current;

    private readonly IAsyncGpuBackend? _asyncBackend;
    private readonly IDirectGpuBackend _backend;
    private readonly GpuExecutionContext? _parent;
    private readonly DirectGpuTensorEngine? _owner;
    private int _disposed;

    /// <summary>
    /// Gets the current execution context for this thread, if any.
    /// </summary>
    public static GpuExecutionContext? Current
    {
        get
        {
            // A scope can be closed on another thread or before one of its children.
            while (_current is { } context && Volatile.Read(ref context._disposed) != 0)
                _current = context._parent;
            return _current;
        }
    }

    /// <summary>
    /// Gets the GPU backend associated with this context.
    /// </summary>
    public IDirectGpuBackend Backend => _backend;

    /// <summary>
    /// Gets the async GPU backend if available, otherwise null.
    /// </summary>
    public IAsyncGpuBackend? AsyncBackend => _asyncBackend;

    /// <summary>
    /// Gets the tensor registry for this context.
    /// </summary>
    public GpuTensorRegistry Registry { get; }

    /// <summary>
    /// Gets the stream pool for this context.
    /// </summary>
    public GpuStreamPool? StreamPool { get; }

    /// <summary>
    /// Gets the execution options for this context.
    /// </summary>
    public GpuExecutionOptions Options { get; }

    /// <summary>
    /// Gets whether this context supports async operations.
    /// </summary>
    public bool SupportsAsync => _asyncBackend != null;

    /// <summary>
    /// Gets whether GPU execution is available and should be used.
    /// </summary>
    public bool IsGpuAvailable => _backend.IsAvailable;

    /// <summary>
    /// Gets the effective execution mode based on backend capabilities.
    /// </summary>
    public GpuExecutionMode EffectiveExecutionMode { get; }

    /// <summary>
    /// Creates a new GPU execution context.
    /// </summary>
    /// <param name="backend">The GPU backend to use.</param>
    /// <param name="options">Execution options.</param>
    private GpuExecutionContext(IDirectGpuBackend backend, GpuExecutionOptions? options, DirectGpuTensorEngine? owner = null)
    {
        _owner = owner;
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        Options = options ?? GpuExecutionOptions.FromEnvironment();
        _parent = Current;

        // Try to get async backend
        _asyncBackend = backend as IAsyncGpuBackend;

        // Create registry and stream pool
        Registry = new GpuTensorRegistry(backend, Options);

        if (_asyncBackend != null && _asyncBackend.SupportsMultiStream)
        {
            StreamPool = new GpuStreamPool(_asyncBackend, Options);
        }

        // Determine effective execution mode
        EffectiveExecutionMode = DetermineExecutionMode();

        // Set as current context
        _current = this;
    }

    /// <summary>
    /// Begins a new GPU execution context.
    /// </summary>
    /// <param name="backend">The GPU backend to use.</param>
    /// <param name="options">Execution options.</param>
    /// <returns>The new execution context.</returns>
    public static GpuExecutionContext Begin(IDirectGpuBackend backend, GpuExecutionOptions? options = null)
    {
        return new GpuExecutionContext(backend, options);
    }

    internal static GpuExecutionContext BeginForEngine(DirectGpuTensorEngine owner, IDirectGpuBackend backend,
        GpuExecutionOptions options) => new GpuExecutionContext(backend, options, owner);

    // Even when two dispatchers borrow the same physical device, the owning dispatcher's context
    // is private. Explicit backend-only contexts remain usable through their original backend.
    internal bool IsFor(DirectGpuTensorEngine engine, IDirectGpuBackend backend)
        => _owner is not null ? ReferenceEquals(_owner, engine)
            : ReferenceEquals(CrossBackendTensors.Unwrap(_backend), CrossBackendTensors.Unwrap(backend));

    /// <summary>
    /// Determines whether GPU should be used for an operation of the given size.
    /// </summary>
    /// <param name="elementCount">The number of elements in the operation.</param>
    /// <returns>True if GPU should be used.</returns>
    public bool ShouldUseGpu(int elementCount)
    {
        ThrowIfDisposed();
        if (Options.ForceCpu)
        {
            return false;
        }

        if (Options.ForceGpu)
        {
            return _backend.IsAvailable;
        }

        return _backend.IsAvailable && elementCount >= Options.MinGpuElements;
    }

    /// <summary>
    /// Uploads a CPU tensor to GPU.
    /// </summary>
    /// <typeparam name="T">The element type.</typeparam>
    /// <param name="tensor">The CPU tensor to upload.</param>
    /// <param name="role">The role of this tensor.</param>
    /// <returns>A GPU-resident tensor.</returns>
    public Tensor<T> Upload<T>(Tensor<T> tensor, GpuTensorRole role = GpuTensorRole.General)
    {
        ThrowIfDisposed();
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (tensor.IsDisposed) throw new ObjectDisposedException(nameof(tensor));
        DirectGpuTensorEngine.ThrowIfDoubleHasNoCpuVersion<T>(nameof(Upload));
        var floatData = DirectGpu.DirectGpuEngine.ToFloatArray(tensor.GetDataArray());
        return Allocate<T>(tensor._shape, role, floatData, zero: false);
    }

    /// <summary>
    /// Uploads CPU data to GPU.
    /// </summary>
    public Tensor<T> Upload<T>(T[] data, int[] shape, GpuTensorRole role = GpuTensorRole.General)
    {
        ThrowIfDisposed();
        if (data is null) throw new ArgumentNullException(nameof(data));
        DirectGpuTensorEngine.ThrowIfDoubleHasNoCpuVersion<T>(nameof(Upload));
        var floatData = DirectGpu.DirectGpuEngine.ToFloatArray(data);
        return Allocate<T>(shape, role, floatData, zero: false);
    }

    /// <summary>
    /// Creates an empty GPU tensor.
    /// </summary>
    public Tensor<T> Empty<T>(int[] shape, GpuTensorRole role = GpuTensorRole.Intermediate)
    {
        ThrowIfDisposed();
        return Allocate<T>(shape, role, null, zero: false);
    }

    /// <summary>
    /// Creates a GPU tensor filled with zeros.
    /// </summary>
    public Tensor<T> Zeros<T>(int[] shape, GpuTensorRole role = GpuTensorRole.Intermediate)
    {
        ThrowIfDisposed();
        return Allocate<T>(shape, role, null, zero: true);
    }

    private Tensor<T> Allocate<T>(int[] shape, GpuTensorRole role, float[]? data, bool zero)
    {
        if (shape is null) throw new ArgumentNullException(nameof(shape));
        int size = 1;
        foreach (int dimension in shape)
        {
            if (dimension < 0 || (dimension != 0 && size > int.MaxValue / dimension))
                throw new ArgumentOutOfRangeException(nameof(shape), "Invalid or overflowing GPU tensor shape.");
            size *= dimension;
        }
        if (data is not null && data.Length != size)
            throw new ArgumentException("The data length must equal the shape's element count.", nameof(shape));

        IGpuBuffer? buffer = null;
        Tensor<T>? tensor = null;
        using var engineOp = _owner?.EnterGpuOp();
        if (engineOp is { Held: false }) throw new ObjectDisposedException(nameof(DirectGpuTensorEngine));
        // All four context allocation methods request float storage, independent of the host type.
        long requested = (long)size * sizeof(float);
        var reservation = Registry.Reserve(requested);
        try
        {
            if (zero) data = new float[size];
            buffer = data is null ? _backend.AllocateBuffer(size) : _backend.AllocateBuffer(data);
            tensor = Tensor<T>.FromGpuBuffer(_backend, buffer, shape, role);
            ThrowIfDisposed();
            Registry.TrackAllocation(tensor, buffer, role, reservation);
            return tensor;
        }
        catch
        {
            // Once wrapped, the tensor storage is the only owner, including for scoped buffers.
            try
            {
                if (tensor is null) buffer?.Dispose();
                else tensor.Dispose();
            }
            finally { Registry.CancelReservation(reservation); }
            throw;
        }
    }

    /// <summary>
    /// Synchronizes all pending GPU operations.
    /// </summary>
    public void Synchronize()
    {
        ThrowIfDisposed();
        SynchronizeCore();
    }

    private void SynchronizeCore()
    {
        if (StreamPool != null)
        {
            StreamPool.SynchronizeAll();
        }
        else
        {
            _backend.Synchronize();
        }
    }

    /// <summary>
    /// Gets memory statistics for the current context.
    /// </summary>
    /// <returns>Memory statistics.</returns>
    public GpuMemoryStats GetMemoryStats()
    {
        ThrowIfDisposed();
        return Registry.Snapshot();
    }

    private GpuExecutionMode DetermineExecutionMode()
    {
        if (Options.ExecutionMode != GpuExecutionMode.Auto)
        {
            return Options.ExecutionMode;
        }

        // Auto-detect based on backend capabilities
        if (_asyncBackend == null)
        {
            return GpuExecutionMode.Eager;
        }

        if (_asyncBackend.SupportsGraphCapture && Options.EnableGraphCompilation)
        {
            return GpuExecutionMode.Deferred;
        }

        if (_asyncBackend.SupportsMultiStream && _asyncBackend.SupportsEvents)
        {
            return GpuExecutionMode.ScopedDeferred;
        }

        return GpuExecutionMode.Eager;
    }

    private void ThrowIfDisposed()
    {
        if (Volatile.Read(ref _disposed) != 0)
        {
            throw new ObjectDisposedException(nameof(GpuExecutionContext));
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;

        // Synchronize before disposing
        try
        {
            SynchronizeCore();
        }
        catch
        {
            // Ignore synchronization errors during disposal
        }

        // Dispose managed resources
        try { StreamPool?.Dispose(); }
        finally
        {
            Registry.Dispose();
            if (ReferenceEquals(_current, this)) _current = _parent;
        }
    }
}

/// <summary>
/// GPU memory statistics.
/// </summary>
public sealed class GpuMemoryStats
{
    /// <summary>
    /// Total bytes currently allocated on GPU.
    /// </summary>
    public long TotalAllocatedBytes { get; init; }

    /// <summary>
    /// Maximum bytes allowed before eviction.
    /// </summary>
    public long MaxMemoryBytes { get; init; }

    /// <summary>
    /// Number of registered tensors.
    /// </summary>
    public int TensorCount { get; init; }

    /// <summary>
    /// Current memory usage as a fraction of max.
    /// </summary>
    public double MemoryUsage { get; init; }

    /// <summary>
    /// Whether memory pressure is high.
    /// </summary>
    public bool IsUnderPressure { get; init; }

    /// <summary>
    /// Breakdown of tensors by role.
    /// </summary>
    public Dictionary<GpuTensorRole, (int Count, long Bytes)> TensorsByRole { get; init; } = new();

    /// <inheritdoc/>
    public override string ToString()
    {
        return $"GPU Memory: {TotalAllocatedBytes / (1024.0 * 1024.0):F1} MB / " +
               $"{MaxMemoryBytes / (1024.0 * 1024.0):F1} MB ({MemoryUsage:P1}), " +
               $"{TensorCount} tensors" +
               (IsUnderPressure ? " [PRESSURE]" : "");
    }
}

/// <summary>
/// Extension methods for using GPU execution context.
/// </summary>
public static class GpuExecutionContextExtensions
{
    /// <summary>
    /// Executes an action within a GPU execution context.
    /// </summary>
    /// <param name="backend">The GPU backend.</param>
    /// <param name="action">The action to execute.</param>
    /// <param name="options">Execution options.</param>
    public static void WithGpuContext(this IDirectGpuBackend backend, Action<GpuExecutionContext> action, GpuExecutionOptions? options = null)
    {
        using var ctx = GpuExecutionContext.Begin(backend, options);
        action(ctx);
    }

    /// <summary>
    /// Executes a function within a GPU execution context.
    /// </summary>
    /// <typeparam name="T">The result type.</typeparam>
    /// <param name="backend">The GPU backend.</param>
    /// <param name="func">The function to execute.</param>
    /// <param name="options">Execution options.</param>
    /// <returns>The function result.</returns>
    public static T WithGpuContext<T>(this IDirectGpuBackend backend, Func<GpuExecutionContext, T> func, GpuExecutionOptions? options = null)
    {
        using var ctx = GpuExecutionContext.Begin(backend, options);
        return func(ctx);
    }
}
