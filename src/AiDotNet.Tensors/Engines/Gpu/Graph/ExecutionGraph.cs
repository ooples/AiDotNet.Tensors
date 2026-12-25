using AiDotNet.Tensors.Engines.DirectGpu;

namespace AiDotNet.Tensors.Engines.Gpu.Graph;

/// <summary>
/// Represents a compiled execution graph of GPU operations.
/// Provides topological execution with optional stream parallelism.
/// </summary>
public sealed class ExecutionGraph : IDisposable
{
    private readonly List<ExecutionNode> _nodes;
    private readonly List<ExecutionNode> _topologicalOrder;
    private readonly Dictionary<int, List<ExecutionNode>> _levelNodes;
    private readonly List<IGpuStream> _acquiredStreams = new();
    private readonly object _streamLock = new();
    // #642: a stream pool whose streams the compiler embedded into this graph's nodes
    // (AssignedStream / BarrierNode sync). Owned here so those streams stay valid for the
    // graph's whole lifetime and are freed exactly once, when the graph is disposed.
    private readonly GpuStreamPool? _ownedStreamPool;
    private bool _disposed;

    /// <summary>
    /// Gets all nodes in the graph.
    /// </summary>
    public IReadOnlyList<ExecutionNode> Nodes => _nodes;

    /// <summary>
    /// Gets nodes in topological execution order.
    /// </summary>
    public IReadOnlyList<ExecutionNode> TopologicalOrder => _topologicalOrder;

    /// <summary>
    /// Gets the number of execution levels (for parallel execution analysis).
    /// </summary>
    public int LevelCount => _levelNodes.Count;

    /// <summary>
    /// Gets the total estimated execution cost.
    /// </summary>
    public int TotalEstimatedCost { get; }

    /// <summary>
    /// Gets the critical path length (longest dependency chain).
    /// </summary>
    public int CriticalPathLength { get; }

    /// <summary>
    /// Gets the potential parallelism (max nodes at any level).
    /// </summary>
    public int MaxParallelism { get; }

    private readonly List<ExecutionNode>[] _orderedLevels;

    /// <summary>
    /// Creates a new execution graph from a list of nodes.
    /// </summary>
    /// <param name="nodes">The nodes in the graph.</param>
    internal ExecutionGraph(List<ExecutionNode> nodes)
    {
        _nodes = nodes ?? throw new ArgumentNullException(nameof(nodes));
        _topologicalOrder = ComputeTopologicalOrder();
        _levelNodes = ComputeLevels();

        int totalCost = 0;
        checked
        {
            for (int i = 0; i < _nodes.Count; i++) totalCost += _nodes[i].EstimatedCost;
        }
        TotalEstimatedCost = totalCost;
        CriticalPathLength = _levelNodes.Count;

        int maxPar = 0;
        if (_levelNodes.Count == 0)
        {
            _orderedLevels = Array.Empty<List<ExecutionNode>>();
        }
        else
        {
            var levelKeys = new int[_levelNodes.Count];
            int ki = 0;
            foreach (var kv in _levelNodes)
            {
                levelKeys[ki++] = kv.Key;
                if (kv.Value.Count > maxPar) maxPar = kv.Value.Count;
            }
            Array.Sort(levelKeys);
            _orderedLevels = new List<ExecutionNode>[levelKeys.Length];
            for (int i = 0; i < levelKeys.Length; i++)
                _orderedLevels[i] = _levelNodes[levelKeys[i]];
        }
        MaxParallelism = maxPar;
    }

    /// <summary>
    /// Creates an execution graph that takes ownership of <paramref name="ownedStreamPool"/> — the
    /// compiler's stream pool whose streams are embedded in the graph's nodes (#642). The pool is
    /// disposed together with this graph, so the embedded streams outlive compilation and stay valid
    /// throughout execution.
    /// </summary>
    internal ExecutionGraph(List<ExecutionNode> nodes, GpuStreamPool? ownedStreamPool)
        : this(nodes)
    {
        _ownedStreamPool = ownedStreamPool;
    }

    /// <summary>
    /// Run after a complete execution of this graph succeeded: its recorded outputs now hold their results. Set by
    /// the builder that recorded the nodes. A failed or cancelled run does not reach it, and neither does
    /// <see cref="ExecuteComputeKernelsNoSync"/>, which runs a subset and, under graph capture, runs nothing yet.
    /// </summary>
    internal Action? Executed { get; set; }

    /// <summary>
    /// Executes the graph synchronously on the default stream.
    /// </summary>
    /// <param name="backend">The GPU backend to use.</param>
    public void Execute(IDirectGpuBackend backend)
    {
        ThrowIfDisposed();

        if (backend == null)
        {
            throw new ArgumentNullException(nameof(backend));
        }

        // Execute in topological order
        foreach (var node in _topologicalOrder)
        {
            node.Execute(backend);
        }

        // Final synchronization
        backend.Synchronize();
        Executed?.Invoke();
    }

    /// <summary>
    /// Runs ONLY the compute kernels of the graph in topological order, on the backend's default
    /// stream, with NO final synchronize and NO host transfers/allocations — the capture-safe subset.
    /// Use this as the <c>forward</c> closure for a <see cref="Codegen.CudaGraph.GraphedInferenceStep"/>:
    /// CUDA-graph capture rejects <c>cuMemAlloc</c> (H2D <see cref="TransferNode"/>s allocate a temp
    /// buffer) and <c>cuStreamSynchronize</c> (the final <c>backend.Synchronize()</c>). The graph's
    /// buffers are allocated at RECORD time, so the kernel sequence here is alloc-free and replayable.
    /// Inputs must already be resident (run a full <see cref="Execute(IDirectGpuBackend)"/> once to warm
    /// + populate them, or copy fresh input into the captured input buffer before each replay). #642 P3.
    /// </summary>
    /// <param name="backend">The GPU backend to use.</param>
    public void ExecuteComputeKernelsNoSync(IDirectGpuBackend backend)
    {
        ThrowIfDisposed();
        if (backend == null)
        {
            throw new ArgumentNullException(nameof(backend));
        }

        foreach (var node in _topologicalOrder)
        {
            if (node is KernelNode || node is FusedKernelNode)
            {
                node.Execute(backend);
            }
        }
    }

    /// <summary>
    /// Executes the graph with multi-stream parallelism.
    /// </summary>
    /// <param name="backend">The GPU backend to use.</param>
    /// <param name="streamPool">Pool of streams for parallel execution.</param>
    public void Execute(IDirectGpuBackend backend, GpuStreamPool streamPool)
    {
        ThrowIfDisposed();

        if (backend == null)
        {
            throw new ArgumentNullException(nameof(backend));
        }

        if (streamPool == null)
        {
            throw new ArgumentNullException(nameof(streamPool));
        }

        try
        {
            // Execute level by level
            for (int li = 0; li < _orderedLevels.Length; li++)
            {
                var levelNodesList = _orderedLevels[li];

                // Execute nodes at this level - can be parallel across streams
                for (int ni = 0; ni < levelNodesList.Count; ni++)
                {
                    var node = levelNodesList[ni];
                    var stream = GetStreamForNode(node, streamPool);
                    node.ExecuteAsync(backend, stream);
                }
            }

            // Final synchronization
            streamPool.SynchronizeAll();
            Executed?.Invoke();
        }
        finally
        {
            // Release all acquired streams back to the pool
            ReleaseAcquiredStreams(streamPool);
        }
    }

    /// <summary>
    /// Executes the graph asynchronously using the async backend.
    /// </summary>
    /// <param name="backend">The async GPU backend to use.</param>
    /// <param name="streamPool">Pool of streams for parallel execution.</param>
    /// <param name="cancellationToken">Cancellation token.</param>
    public async Task ExecuteAsync(
        IAsyncGpuBackend backend,
        GpuStreamPool streamPool,
        CancellationToken cancellationToken = default)
    {
        ThrowIfDisposed();

        if (backend == null)
        {
            throw new ArgumentNullException(nameof(backend));
        }

        if (streamPool == null)
        {
            throw new ArgumentNullException(nameof(streamPool));
        }

        try
        {
            // Execute level by level with async yielding for cancellation checks
            for (int li = 0; li < _orderedLevels.Length; li++)
            {
                cancellationToken.ThrowIfCancellationRequested();

                var levelNodesList = _orderedLevels[li];

                // Launch all nodes at this level
                for (int ni = 0; ni < levelNodesList.Count; ni++)
                {
                    var node = levelNodesList[ni];
                    var stream = GetStreamForNode(node, streamPool);
                    node.ExecuteAsync(backend, stream);
                }

                // Yield to allow other work
                await Task.Yield();
            }

            // Final synchronization
            streamPool.SynchronizeAll();
            Executed?.Invoke();
        }
        finally
        {
            // Release all acquired streams back to the pool
            ReleaseAcquiredStreams(streamPool);
        }
    }

    /// <summary>
    /// Gets nodes that can execute at a specific level.
    /// </summary>
    /// <param name="level">The execution level (0-based).</param>
    /// <returns>Nodes at the specified level.</returns>
    public IReadOnlyList<ExecutionNode> GetNodesAtLevel(int level)
    {
        if (_levelNodes.TryGetValue(level, out var nodes))
        {
            return nodes;
        }
        return Array.Empty<ExecutionNode>();
    }

    /// <summary>
    /// Gets the stream assignment for optimal execution.
    /// </summary>
    public Dictionary<ExecutionNode, GpuStreamType> GetStreamAssignments()
    {
        var assignments = new Dictionary<ExecutionNode, GpuStreamType>();

        foreach (var node in _nodes)
        {
            var streamType = DetermineOptimalStreamType(node);
            assignments[node] = streamType;
        }

        return assignments;
    }

    /// <summary>
    /// Creates a sub-graph containing only the specified nodes and their dependencies.
    /// </summary>
    public ExecutionGraph CreateSubGraph(IEnumerable<ExecutionNode> nodes)
    {
        var nodeSet = new HashSet<ExecutionNode>(nodes);
        var subGraphNodes = new List<ExecutionNode>();

        // Include all dependencies
        var visited = new HashSet<int>();
        void CollectDependencies(ExecutionNode node)
        {
            if (!visited.Add(node.NodeId))
            {
                return;
            }

            foreach (var dep in node.Dependencies)
            {
                CollectDependencies(dep);
            }

            subGraphNodes.Add(node);
        }

        foreach (var node in nodeSet)
        {
            CollectDependencies(node);
        }

        return new ExecutionGraph(subGraphNodes);
    }

    private List<ExecutionNode> ComputeTopologicalOrder()
    {
        var result = new List<ExecutionNode>();
        var visited = new HashSet<int>();
        var inProgress = new HashSet<int>();

        void Visit(ExecutionNode node)
        {
            if (visited.Contains(node.NodeId))
            {
                return;
            }

            if (inProgress.Contains(node.NodeId))
            {
                throw new InvalidOperationException(
                    $"Circular dependency detected at node {node.Name}");
            }

            inProgress.Add(node.NodeId);

            foreach (var dep in node.Dependencies)
            {
                Visit(dep);
            }

            inProgress.Remove(node.NodeId);
            visited.Add(node.NodeId);
            result.Add(node);
        }

        foreach (var node in _nodes)
        {
            Visit(node);
        }

        return result;
    }

    private Dictionary<int, List<ExecutionNode>> ComputeLevels()
    {
        var levels = new Dictionary<int, List<ExecutionNode>>();
        var nodeLevel = new Dictionary<int, int>();

        // Compute level for each node (max level of dependencies + 1)
        foreach (var node in _topologicalOrder)
        {
            int level = 0;
            foreach (var dep in node.Dependencies)
            {
                if (nodeLevel.TryGetValue(dep.NodeId, out var depLevel))
                {
                    level = Math.Max(level, depLevel + 1);
                }
            }

            nodeLevel[node.NodeId] = level;

            if (!levels.TryGetValue(level, out var levelList))
            {
                levelList = new List<ExecutionNode>();
                levels[level] = levelList;
            }
            levelList.Add(node);
        }

        return levels;
    }

    private IGpuStream GetStreamForNode(ExecutionNode node, GpuStreamPool pool)
    {
        // Use assigned stream if available
        if (node.AssignedStream != null)
        {
            return node.AssignedStream;
        }

        // Determine stream type based on node type
        var streamType = DetermineOptimalStreamType(node);

        // For transfer operations, use the default transfer streams (no acquire needed)
        if (streamType == GpuStreamType.HostToDevice)
        {
            return pool.DefaultH2DStream;
        }

        if (streamType == GpuStreamType.DeviceToHost)
        {
            return pool.DefaultD2HStream;
        }

        // For compute operations, acquire a stream from the pool for multi-stream execution
        // Track the acquired stream so it can be released after execution
        try
        {
            var stream = pool.AcquireStream(GpuStreamType.Compute);
            lock (_streamLock)
            {
                _acquiredStreams.Add(stream);
            }
            return stream;
        }
        catch (InvalidOperationException)
        {
            // Pool exhausted, fall back to default stream
            return pool.DefaultComputeStream;
        }
    }

    /// <summary>
    /// Releases all acquired streams back to the pool.
    /// </summary>
    private void ReleaseAcquiredStreams(GpuStreamPool pool)
    {
        lock (_streamLock)
        {
            foreach (var stream in _acquiredStreams)
            {
                pool.ReleaseStream(stream);
            }
            _acquiredStreams.Clear();
        }
    }

    private static GpuStreamType DetermineOptimalStreamType(ExecutionNode node)
    {
        return node.NodeType switch
        {
            ExecutionNodeType.TransferH2D => GpuStreamType.HostToDevice,
            ExecutionNodeType.TransferD2H => GpuStreamType.DeviceToHost,
            ExecutionNodeType.Copy => GpuStreamType.DeviceToDevice,
            _ => GpuStreamType.Compute
        };
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
        {
            throw new ObjectDisposedException(nameof(ExecutionGraph));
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

        // Dispose any sync points
        foreach (var node in _nodes)
        {
            node.CompletionSync?.Dispose();
        }

        // #642: free the compiler's embedded stream pool now that no node will touch its streams.
        _ownedStreamPool?.Dispose();
    }

    /// <inheritdoc/>
    public override string ToString()
    {
        return $"ExecutionGraph(Nodes: {_nodes.Count}, Levels: {LevelCount}, " +
               $"MaxParallelism: {MaxParallelism}, Cost: {TotalEstimatedCost})";
    }
}

/// <summary>
/// Statistics about graph execution.
/// </summary>
public sealed class GraphExecutionStats
{
    /// <summary>
    /// Total execution time in milliseconds.
    /// </summary>
    public double TotalTimeMs { get; init; }

    /// <summary>
    /// Time spent in compute operations.
    /// </summary>
    public double ComputeTimeMs { get; init; }

    /// <summary>
    /// Time spent in memory transfers.
    /// </summary>
    public double TransferTimeMs { get; init; }

    /// <summary>
    /// Time spent waiting for synchronization.
    /// </summary>
    public double SyncTimeMs { get; init; }

    /// <summary>
    /// Number of nodes executed.
    /// </summary>
    public int NodesExecuted { get; init; }

    /// <summary>
    /// Number of streams used.
    /// </summary>
    public int StreamsUsed { get; init; }

    /// <summary>
    /// Peak memory usage during execution.
    /// </summary>
    public long PeakMemoryBytes { get; init; }

    /// <summary>
    /// Achieved parallelism (average concurrent nodes).
    /// </summary>
    public double AchievedParallelism { get; init; }

    /// <inheritdoc/>
    public override string ToString()
    {
        return $"Execution: {TotalTimeMs:F2}ms (Compute: {ComputeTimeMs:F2}ms, " +
               $"Transfer: {TransferTimeMs:F2}ms, Sync: {SyncTimeMs:F2}ms), " +
               $"Nodes: {NodesExecuted}, Streams: {StreamsUsed}, " +
               $"Parallelism: {AchievedParallelism:F1}";
    }
}
