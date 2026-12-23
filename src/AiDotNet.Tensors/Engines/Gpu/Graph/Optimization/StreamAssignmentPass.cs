namespace AiDotNet.Tensors.Engines.Gpu.Graph.Optimization;

/// <summary>
/// Optimization pass that assigns nodes to GPU streams for parallel execution.
/// Aims to maximize compute/transfer overlap and multi-stream parallelism.
/// </summary>
public sealed class StreamAssignmentPass : IGraphOptimizationPass
{
    /// <inheritdoc/>
    public string Name => "StreamAssignment";

    /// <inheritdoc/>
    public int Priority => 300; // Run after fusion

    /// <inheritdoc/>
    public bool IsEnabled { get; set; } = true;

    /// <inheritdoc/>
    public List<ExecutionNode> Apply(List<ExecutionNode> nodes, OptimizationContext context)
    {
        if (!IsEnabled || !context.Options.EnableComputeTransferOverlap)
        {
            // Assign all to default stream
            foreach (var node in nodes)
            {
                node.AssignedStream = context.StreamPool?.DefaultComputeStream;
            }
            return nodes;
        }

        // Compute levels for parallel execution analysis
        var nodeLevels = ComputeNodeLevels(nodes);
        var maxComputeStreams = context.Options.MaxComputeStreams;
        int assignmentCount = 0;

        // Assign streams based on node type and level
        foreach (var node in nodes)
        {
            var streamType = GetOptimalStreamType(node);
            node.AssignedStream = streamType switch
            {
                GpuStreamType.HostToDevice => context.StreamPool?.DefaultH2DStream,
                GpuStreamType.DeviceToHost => context.StreamPool?.DefaultD2HStream,
                _ => AssignComputeStream(node, nodeLevels, context.StreamPool, maxComputeStreams)
            };
            assignmentCount++;
        }

        // Add synchronization nodes where needed
        var result = InsertSynchronizationNodes(nodes, nodeLevels);

        // Update statistics
        if (context.Statistics.PassStats.TryGetValue(Name, out var stats))
        {
            stats.TransformationsApplied = assignmentCount;
        }

        return result;
    }

    private static Dictionary<int, int> ComputeNodeLevels(List<ExecutionNode> nodes)
    {
        int n = nodes.Count;
        var levels = new Dictionary<int, int>(n);
        var visiting = new HashSet<int>();
        var visited = new HashSet<int>();
        var order = new List<ExecutionNode>(n);

        bool Visit(ExecutionNode node)
        {
            if (visited.Contains(node.NodeId))
            {
                return true; // Already processed, no cycle here
            }

            if (visiting.Contains(node.NodeId))
            {
                // Node is on the current recursion stack - cycle detected!
                throw new InvalidOperationException(
                    $"Circular dependency detected involving node {node.Name} (NodeId: {node.NodeId}). " +
                    "Cannot compute topological order for stream assignment.");
            }

            visiting.Add(node.NodeId);

            foreach (var dep in node.Dependencies)
            {
                if (!Visit(dep))
                {
                    return false;
                }
            }

            visiting.Remove(node.NodeId);
            visited.Add(node.NodeId);
            order.Add(node);
            return true;
        }

        foreach (var node in nodes)
        {
            if (!visited.Contains(node.NodeId))
            {
                Visit(node);
            }
        }

        // Compute levels based on topological order
        foreach (var node in order)
        {
            int level = 0;
            foreach (var dep in node.Dependencies)
            {
                if (levels.TryGetValue(dep.NodeId, out var depLevel))
                {
                    level = Math.Max(level, depLevel + 1);
                }
            }
            levels[node.NodeId] = level;
        }

        return levels;
    }

    private static GpuStreamType GetOptimalStreamType(ExecutionNode node)
    {
        return node.NodeType switch
        {
            ExecutionNodeType.TransferH2D => GpuStreamType.HostToDevice,
            ExecutionNodeType.TransferD2H => GpuStreamType.DeviceToHost,
            ExecutionNodeType.Copy => GpuStreamType.DeviceToDevice,
            _ => GpuStreamType.Compute
        };
    }

    private static IGpuStream? AssignComputeStream(
        ExecutionNode node,
        Dictionary<int, int> nodeLevels,
        GpuStreamPool? pool,
        int maxStreams)
    {
        if (pool == null)
        {
            return null;
        }

        // Assign the default compute stream for all compute operations.
        // This ensures InsertSynchronizationNodes can properly insert barriers
        // for cross-stream dependencies between compute and transfer operations.
        //
        // Note: We assign streams during optimization (not runtime) because:
        // 1. It enables proper barrier insertion for cross-stream synchronization
        // 2. Transfer streams (H2D, D2H) run on separate default streams, enabling
        //    compute/transfer overlap which is the primary performance benefit
        // 3. Fine-grained multi-stream compute parallelism can be added later if needed
        //
        // The primary optimization goal is compute/transfer overlap, which is achieved
        // by having compute on DefaultComputeStream and transfers on DefaultH2DStream
        // and DefaultD2HStream. This configuration allows uploads, compute, and downloads
        // to overlap in the GPU pipeline.

        return pool.DefaultComputeStream;
    }

    private List<ExecutionNode> InsertSynchronizationNodes(
        List<ExecutionNode> nodes,
        Dictionary<int, int> nodeLevels)
    {
        // Fast check: if <= 1 distinct non-null stream, no explicit sync needed
        IGpuStream? firstStream = null;
        bool hasMultipleStreams = false;
        for (int i = 0; i < nodes.Count; i++)
        {
            var s = nodes[i].AssignedStream;
            if (s == null) continue;
            if (firstStream == null) firstStream = s;
            else if (!ReferenceEquals(firstStream, s) && !firstStream.Equals(s))
            {
                hasMultipleStreams = true;
                break;
            }
        }

        if (!hasMultipleStreams)
        {
            return nodes;
        }

        int maxLevel = 0;
        for (int i = 0; i < nodes.Count; i++)
        {
            if (nodeLevels.TryGetValue(nodes[i].NodeId, out var l) && l > maxLevel)
                maxLevel = l;
        }

        var buckets = new List<ExecutionNode>?[maxLevel + 1];
        for (int i = 0; i < nodes.Count; i++)
        {
            var node = nodes[i];
            int l = nodeLevels.TryGetValue(node.NodeId, out var lv) ? lv : 0;
            var bucket = buckets[l];
            if (bucket == null)
            {
                bucket = new List<ExecutionNode>();
                buckets[l] = bucket;
            }
            bucket.Add(node);
        }

        var result = new List<ExecutionNode>(nodes.Count + 8);
        var lastNodeOnStream = new Dictionary<IGpuStream, ExecutionNode>();
        var crossStreamSyncNeeded = new Dictionary<IGpuStream, HashSet<IGpuStream>>();

        for (int level = 0; level <= maxLevel; level++)
        {
            var levelNodes = buckets[level];
            if (levelNodes == null || levelNodes.Count == 0) continue;

            crossStreamSyncNeeded.Clear();

            for (int i = 0; i < levelNodes.Count; i++)
            {
                var node = levelNodes[i];
                var nodeStream = node.AssignedStream;
                if (nodeStream == null) continue;

                var deps = node.Dependencies;
                for (int d = 0; d < deps.Count; d++)
                {
                    var depStream = deps[d].AssignedStream;
                    if (depStream != null && !depStream.Equals(nodeStream))
                    {
                        if (!crossStreamSyncNeeded.TryGetValue(nodeStream, out var waitForStreams))
                        {
                            waitForStreams = new HashSet<IGpuStream>();
                            crossStreamSyncNeeded[nodeStream] = waitForStreams;
                        }
                        waitForStreams.Add(depStream);
                    }
                }
            }

            foreach (var kvp in crossStreamSyncNeeded)
            {
                IGpuStream targetStream = kvp.Key;
                var streamsSet = kvp.Value;
                if (streamsSet.Count == 0) continue;

                var streamsToWaitFor = new List<IGpuStream>(streamsSet.Count);
                foreach (var s in streamsSet) streamsToWaitFor.Add(s);

                var barrier = new BarrierNode(streamsToWaitFor);
                barrier.AssignedStream = targetStream;

                for (int sIdx = 0; sIdx < streamsToWaitFor.Count; sIdx++)
                {
                    if (lastNodeOnStream.TryGetValue(streamsToWaitFor[sIdx], out var lastNode))
                    {
                        barrier.AddDependency(lastNode);
                    }
                }

                result.Add(barrier);
                lastNodeOnStream[targetStream] = barrier;

                for (int i = 0; i < levelNodes.Count; i++)
                {
                    var node = levelNodes[i];
                    if (node.AssignedStream != null && node.AssignedStream.Equals(targetStream))
                    {
                        node.AddDependency(barrier);
                    }
                }
            }

            for (int i = 0; i < levelNodes.Count; i++)
            {
                var node = levelNodes[i];
                result.Add(node);
                if (node.AssignedStream != null)
                {
                    lastNodeOnStream[node.AssignedStream] = node;
                }
            }
        }

        return result;
    }
}
