using System.Diagnostics;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu.Graph;
using AiDotNet.Tensors.Engines.Gpu.Graph.Optimization;

namespace AiDotNet.Tensors.Engines.Gpu;

/// <summary>
/// Concrete implementation of IDeferredScope that records operations
/// and executes them as an optimized execution graph.
/// </summary>
public sealed class DeferredScope : IDeferredScope
{
    /// <summary>
    /// Thread-local current deferred scope for ambient context pattern.
    /// When a scope is active, GPU operations can use its RecordingBackend.
    /// </summary>
    [ThreadStatic]
    private static DeferredScope? _current;

    /// <summary>
    /// Gets the current deferred scope for this thread, if any.
    /// Use this to check if operations should record to a graph instead of executing immediately.
    /// </summary>
    public static DeferredScope? Current => _current;

    /// <summary>
    /// Sets the current deferred scope for this thread. Used by instance methods
    /// to modify the thread-local static field in a way that satisfies code analysis.
    /// </summary>
    private static void SetCurrentScope(DeferredScope? scope) => _current = scope;

    private readonly DirectGpuTensorEngine? _owner;
    private readonly IAsyncGpuBackend _backend;
    private readonly RecordingGpuBackend _recordingBackend;
    private readonly GpuStreamPool? _streamPool;
    private readonly long _totalStartTicks;
    private long _totalEndTicks;
    private readonly List<DeferredDownload> _deferredDownloads = new();
    private ExecutionGraph? _compiledGraph;
    private OptimizationStatistics? _compiledStatistics;
    private DeferredScopeStatistics? _statistics;
    private readonly DeferredScope? _parentScope;
    private bool _disposed;

    /// <inheritdoc/>
    public ExecutionGraphBuilder GraphBuilder { get; }

    /// <inheritdoc/>
    public IDirectGpuBackend RecordingBackend => _recordingBackend;

    /// <inheritdoc/>
    public bool IsRecording => _recordingBackend.IsRecording;

    /// <inheritdoc/>
    public GpuExecutionOptions Options { get; }

    /// <inheritdoc/>
    public bool IsExecuted { get; private set; }

    /// <inheritdoc/>
    public int OperationCount => GraphBuilder.NodeCount;

    // Backend-only scopes remain usable on their device. A dispatcher-owned scope also
    // requires the same dispatcher, even when multiple models borrow the same backend.
    internal bool IsFor(DirectGpuTensorEngine engine, IDirectGpuBackend backend)
        => (_owner is null || ReferenceEquals(_owner, engine))
            && CrossBackendTensors.SameAddressSpace(_recordingBackend, backend);

    internal DeferredScope(DirectGpuTensorEngine owner, IAsyncGpuBackend backend, GpuExecutionOptions options)
        : this(backend, options) => _owner = owner;

    /// <summary>
    /// Creates a new deferred scope.
    /// </summary>
    /// <param name="backend">The GPU backend for execution.</param>
    /// <param name="options">Execution options.</param>
    /// <param name="streamPool">Optional stream pool for multi-stream execution.</param>
    public DeferredScope(IAsyncGpuBackend backend, GpuExecutionOptions options, GpuStreamPool? streamPool = null)
    {
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        Options = options ?? throw new ArgumentNullException(nameof(options));
        _streamPool = streamPool;
        GraphBuilder = new ExecutionGraphBuilder();
        _totalStartTicks = Stopwatch.GetTimestamp();

        // Create the recording backend wrapper and start recording
        _recordingBackend = new RecordingGpuBackend(backend)
        {
            ExecuteWhileRecording = options.ExecuteEagerlyWhileRecording
        };
        if (options.ExecuteEagerlyWhileRecording) GraphBuilder.MarkWritesRunWhileRecording();
        _recordingBackend.BeginRecording(GraphBuilder);

        // #642: defer buffer releases for the lifetime of this scope. Ops allocate buffers
        // eagerly during recording but their compute is replayed at Execute(); without this the
        // engine's normal tensor lifetime frees those buffers mid-record, leaving the recorded
        // graph pointing at freed device memory. Flushed in Execute()/Dispose().
        // Trace-by-execution runs ops eagerly during recording, so buffers are consumed immediately
        // and there is nothing to keep alive for a later replay — deferring releases there only
        // perturbs the engine's buffer reuse vs. the eager path. Skip it in that mode.
        if (!_recordingBackend.ExecuteWhileRecording)
        {
            GpuBufferReleaseDeferral.Begin();
        }

        // Set this scope as current (save parent for restore on dispose)
        _parentScope = _current;
        SetCurrentScope(this);
    }

    /// <summary>
    /// Creates a deferred download that will execute during graph execution.
    /// </summary>
    /// <param name="buffer">The GPU buffer to download.</param>
    /// <param name="size">The number of elements to download.</param>
    /// <returns>A deferred download handle to retrieve the data after execution.</returns>
    /// <exception cref="InvalidOperationException">Thrown when called after execution.</exception>
    public DeferredDownload DownloadDeferred(IGpuBuffer buffer, int size)
    {
        ThrowIfDisposed();
        ThrowIfExecuted();

        var download = _recordingBackend.DownloadBufferDeferred(buffer, size);
        _deferredDownloads.Add(download);
        return download;
    }

    /// <summary>
    /// Creates a typed deferred download that will execute during graph execution.
    /// </summary>
    /// <typeparam name="T">The target element type for the downloaded data.</typeparam>
    /// <param name="buffer">The GPU buffer to download.</param>
    /// <param name="size">The number of elements to download.</param>
    /// <returns>A typed deferred download handle to retrieve the data after execution.</returns>
    /// <exception cref="InvalidOperationException">Thrown when called after execution.</exception>
    public DeferredDownload<T> DownloadDeferred<T>(IGpuBuffer buffer, int size)
    {
        var download = DownloadDeferred(buffer, size);
        return new DeferredDownload<T>(download);
    }

    /// <inheritdoc/>
    public void Execute()
    {
        ThrowIfDisposed();
        ThrowIfExecuted();

        try
        {
            // Stop recording before compiling and executing
            _recordingBackend.EndRecording();

            long compStart = Stopwatch.GetTimestamp();
            var graph = CompileInternal();
            long compElapsed = Stopwatch.GetTimestamp() - compStart;

            long execStart = Stopwatch.GetTimestamp();

            if (_recordingBackend.ExecuteWhileRecording)
            {
                // Trace-by-execution: every op already ran eagerly at record time. Replaying the graph
                // would execute each op a second time — harmless for pure functional kernels but wrong
                // for in-place / accumulate ops. The recorded graph remains available via Compile().
            }
            else if (_streamPool != null)
            {
                graph.Execute(_backend, _streamPool);
            }
            else
            {
                // Execute without stream pool - use default stream
                foreach (var node in graph.TopologicalOrder)
                {
                    node.Execute(_backend);
                }
            }

            long execEnd = Stopwatch.GetTimestamp();
            _totalEndTicks = execEnd;

            // Mark all deferred downloads as executed
            foreach (var download in _deferredDownloads)
            {
                download.MarkExecuted();
            }

            RecordStatistics(graph, TicksToTimeSpan(compElapsed), TicksToTimeSpan(execEnd - execStart));
            graph.Executed?.Invoke();
            IsExecuted = true;
        }
        finally
        {
            // #642: run the deferred buffer releases even if compile/execute THROWS or cancels —
            // otherwise the thread-local deferral gate stays active and leaks into later ops on this
            // thread. EndDeferralOnce balances the single Begin() from the ctor exactly once.
            EndDeferralOnce();
        }
    }

    /// <inheritdoc/>
    public async Task ExecuteAsync(CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();
        ThrowIfExecuted();

        try
        {
            // Stop recording before compiling and executing
            _recordingBackend.EndRecording();

            long compStart = Stopwatch.GetTimestamp();
            var graph = CompileInternal();
            long compElapsed = Stopwatch.GetTimestamp() - compStart;

            long execStart = Stopwatch.GetTimestamp();

            if (_recordingBackend.ExecuteWhileRecording)
            {
                // Trace-by-execution: ops already ran eagerly at record time (see Execute()).
            }
            else if (_streamPool != null)
            {
                await graph.ExecuteAsync(_backend, _streamPool, cancellationToken);
            }
            else
            {
                // Execute synchronously without stream pool
                await Task.Run(() =>
                {
                    foreach (var node in graph.TopologicalOrder)
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        node.Execute(_backend);
                    }
                }, cancellationToken);
            }

            long execEnd = Stopwatch.GetTimestamp();
            _totalEndTicks = execEnd;

            // Mark all deferred downloads as executed
            foreach (var download in _deferredDownloads)
            {
                download.MarkExecuted();
            }

            RecordStatistics(graph, TicksToTimeSpan(compElapsed), TicksToTimeSpan(execEnd - execStart));
            graph.Executed?.Invoke();
            IsExecuted = true;
        }
        finally
        {
            // #642: see Execute() — release deferred buffers even on throw/cancel.
            EndDeferralOnce();
        }
    }

    // #642: balances the single GpuBufferReleaseDeferral.Begin() from the ctor with exactly one
    // EndAndRelease(), so the nesting-depth counter stays correct when Execute() AND Dispose() both
    // try to end the scope (Dispose's call becomes a no-op once Execute already ended it).
    private bool _deferralEnded;
    private void EndDeferralOnce()
    {
        if (_deferralEnded) return;
        _deferralEnded = true;
        if (_recordingBackend.ExecuteWhileRecording) return; // no Begin() was issued in trace-by-execution mode
        GpuBufferReleaseDeferral.EndAndRelease();
    }

    /// <inheritdoc/>
    public ExecutionGraph Compile()
    {
        ThrowIfDisposed();
        // Stop recording before compiling to ensure all operations are captured
        if (_recordingBackend.IsRecording)
        {
            _recordingBackend.EndRecording();
        }
        return CompileInternal();
    }

    /// <inheritdoc/>
    public DeferredScopeStatistics? GetStatistics()
    {
        return _statistics;
    }

    private ExecutionGraph CompileInternal()
    {
        if (_compiledGraph != null)
        {
            return _compiledGraph;
        }

        var (graph, statistics) = GraphBuilder.BuildOptimizedWithStatistics(Options, _backend);
        _compiledGraph = graph;
        _compiledStatistics = statistics;
        return _compiledGraph;
    }

    private void RecordStatistics(ExecutionGraph graph, TimeSpan compilationTime, TimeSpan executionTime)
    {
        // Use the actual optimization statistics from compilation instead of creating a new empty context
        var stats = _compiledStatistics ?? new OptimizationStatistics();

        _statistics = new DeferredScopeStatistics
        {
            OperationsRecorded = GraphBuilder.NodeCount,
            NodesAfterCompilation = graph.TopologicalOrder.Count,
            FusedOperations = stats.NodesFused,
            EliminatedOperations = stats.NodesEliminated,
            CompilationTime = compilationTime,
            ExecutionTime = executionTime,
            TotalTime = TicksToTimeSpan((_totalEndTicks > 0 ? _totalEndTicks : Stopwatch.GetTimestamp()) - _totalStartTicks)
        };
    }

    private static TimeSpan TicksToTimeSpan(long elapsedTicks)
        => TimeSpan.FromTicks((long)(elapsedTicks * (10_000_000.0 / Stopwatch.Frequency)));

    private void ThrowIfDisposed()
    {
        if (_disposed)
        {
            throw new ObjectDisposedException(nameof(DeferredScope));
        }
    }

    private void ThrowIfExecuted()
    {
        if (IsExecuted)
        {
            throw new InvalidOperationException(
                "This deferred scope has already been executed. Create a new scope for additional operations.");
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

        // Restore parent scope (or null if no parent)
        SetCurrentScope(_parentScope);

        // If not executed, execute on dispose
        if (!IsExecuted && GraphBuilder.NodeCount > 0)
        {
            try
            {
                Execute();
            }
            catch
            {
                // Suppress exceptions during dispose
            }
        }

        // Safety: if the scope was disposed without ever executing (e.g. empty graph), the
        // deferral gate set in the ctor would otherwise leak into subsequent ops on this thread.
        // EndDeferralOnce is a no-op when Execute() already ended it (keeps the depth count balanced).
        EndDeferralOnce();

        GraphBuilder.Dispose();
    }
}

/// <summary>
/// Extension methods for creating deferred scopes.
/// </summary>
public static class DeferredScopeExtensions
{
    /// <summary>
    /// Begins a deferred execution scope for recording and optimizing GPU operations.
    /// </summary>
    /// <param name="backend">The async GPU backend.</param>
    /// <param name="options">Optional execution options (uses defaults if null).</param>
    /// <param name="streamPool">Optional stream pool for multi-stream execution.</param>
    /// <returns>A deferred scope for recording operations.</returns>
    /// <remarks>
    /// <para><b>Example:</b></para>
    /// <code>
    /// using (var scope = backend.BeginDeferredScope())
    /// {
    ///     // Record operations here...
    ///     scope.Execute();
    /// }
    /// </code>
    /// </remarks>
    public static IDeferredScope BeginDeferredScope(
        this IAsyncGpuBackend backend,
        GpuExecutionOptions? options = null,
        GpuStreamPool? streamPool = null)
    {
        var effectiveOptions = options ?? GpuExecutionOptions.FromEnvironment();
        return new DeferredScope(backend, effectiveOptions, streamPool);
    }

    /// <summary>
    /// Executes an action within a deferred scope and returns the result.
    /// </summary>
    /// <typeparam name="TResult">The result type.</typeparam>
    /// <param name="backend">The async GPU backend.</param>
    /// <param name="action">The action to execute within the scope.</param>
    /// <param name="options">Optional execution options.</param>
    /// <returns>The result of the action.</returns>
    public static TResult ExecuteDeferred<TResult>(
        this IAsyncGpuBackend backend,
        Func<IDeferredScope, TResult> action,
        GpuExecutionOptions? options = null)
    {
        using var scope = backend.BeginDeferredScope(options);
        var result = action(scope);
        scope.Execute();
        return result;
    }

    /// <summary>
    /// Executes an action within a deferred scope asynchronously.
    /// </summary>
    /// <typeparam name="TResult">The result type.</typeparam>
    /// <param name="backend">The async GPU backend.</param>
    /// <param name="action">The action to execute within the scope.</param>
    /// <param name="options">Optional execution options.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>A task representing the async operation with the result.</returns>
    public static async Task<TResult> ExecuteDeferredAsync<TResult>(
        this IAsyncGpuBackend backend,
        Func<IDeferredScope, TResult> action,
        GpuExecutionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        using var scope = backend.BeginDeferredScope(options);
        var result = action(scope);
        await scope.ExecuteAsync(cancellationToken);
        return result;
    }

    /// <summary>
    /// Executes a void action within a deferred scope.
    /// </summary>
    /// <param name="backend">The async GPU backend.</param>
    /// <param name="action">The action to execute within the scope.</param>
    /// <param name="options">Optional execution options.</param>
    public static void ExecuteDeferred(
        this IAsyncGpuBackend backend,
        Action<IDeferredScope> action,
        GpuExecutionOptions? options = null)
    {
        using var scope = backend.BeginDeferredScope(options);
        action(scope);
        scope.Execute();
    }

    /// <summary>
    /// Executes a void action within a deferred scope asynchronously.
    /// </summary>
    /// <param name="backend">The async GPU backend.</param>
    /// <param name="action">The action to execute within the scope.</param>
    /// <param name="options">Optional execution options.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    /// <returns>A task representing the async operation.</returns>
    public static async Task ExecuteDeferredAsync(
        this IAsyncGpuBackend backend,
        Action<IDeferredScope> action,
        GpuExecutionOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        using var scope = backend.BeginDeferredScope(options);
        action(scope);
        await scope.ExecuteAsync(cancellationToken);
    }
}
