namespace AiDotNet.Tensors.Engines.Gpu.Graph.Optimization;

/// <summary>
/// Optimization pass that reorders operations to maximize parallelism.
/// </summary>
public sealed class OperationReorderingPass : IGraphOptimizationPass
{
    /// <inheritdoc/>
    public string Name => "OperationReordering";

    /// <inheritdoc/>
    public int Priority => 200; // Run after fusion, before stream assignment

    /// <inheritdoc/>
    public bool IsEnabled { get; set; } = true;

    /// <inheritdoc/>
    public List<ExecutionNode> Apply(List<ExecutionNode> nodes, OptimizationContext context)
    {
        if (!IsEnabled)
        {
            return nodes;
        }

        // Compute critical path
        var criticalPath = ComputeCriticalPath(nodes);

        // Prioritize critical path nodes
        var result = ReorderForCriticalPath(nodes, criticalPath);

        // Move transfers to maximize overlap
        result = OptimizeTransferOrder(result);

        // Update statistics
        if (context.Statistics.PassStats.TryGetValue(Name, out var stats))
        {
            stats.TransformationsApplied = nodes.Count; // Processed all nodes
        }

        return result;
    }

    private static HashSet<int> ComputeCriticalPath(List<ExecutionNode> nodes)
    {
        var criticalPath = new HashSet<int>();
        var nodeCosts = new Dictionary<int, int>(nodes.Count);

        void ComputeCostToEnd(ExecutionNode node)
        {
            if (nodeCosts.ContainsKey(node.NodeId))
            {
                return;
            }

            int maxDepCost = 0;
            var dependents = node.Dependents;
            for (int i = 0; i < dependents.Count; i++)
            {
                var dep = dependents[i];
                ComputeCostToEnd(dep);
                if (nodeCosts.TryGetValue(dep.NodeId, out var c) && c > maxDepCost)
                {
                    maxDepCost = c;
                }
            }

            nodeCosts[node.NodeId] = node.EstimatedCost + maxDepCost;
        }

        for (int i = 0; i < nodes.Count; i++)
        {
            ComputeCostToEnd(nodes[i]);
        }

        if (nodes.Count > 0)
        {
            int maxCost = int.MinValue;
            foreach (var c in nodeCosts.Values)
            {
                if (c > maxCost) maxCost = c;
            }

            void TracePath(ExecutionNode node)
            {
                criticalPath.Add(node.NodeId);
                var dependents = node.Dependents;
                if (dependents.Count > 0)
                {
                    ExecutionNode best = dependents[0];
                    int bestCost = nodeCosts.TryGetValue(best.NodeId, out var bc) ? bc : 0;
                    for (int i = 1; i < dependents.Count; i++)
                    {
                        var d = dependents[i];
                        int dc = nodeCosts.TryGetValue(d.NodeId, out var c) ? c : 0;
                        if (dc > bestCost)
                        {
                            bestCost = dc;
                            best = d;
                        }
                    }
                    TracePath(best);
                }
            }

            for (int i = 0; i < nodes.Count; i++)
            {
                var n = nodes[i];
                if (nodeCosts.TryGetValue(n.NodeId, out var c) && c == maxCost)
                {
                    TracePath(n);
                }
            }
        }

        return criticalPath;
    }

    private static List<ExecutionNode> ReorderForCriticalPath(
        List<ExecutionNode> nodes,
        HashSet<int> criticalPath)
    {
        var visited = new HashSet<int>();
        var result = new List<ExecutionNode>(nodes.Count);

        void Visit(ExecutionNode node)
        {
            if (!visited.Add(node.NodeId))
            {
                return;
            }

            var nodeDeps = node.Dependencies;
            int depCount = nodeDeps.Count;
            if (depCount == 1)
            {
                Visit(nodeDeps[0]);
            }
            else if (depCount > 1)
            {
                var deps = new List<ExecutionNode>(depCount);
                for (int i = 0; i < depCount; i++) deps.Add(nodeDeps[i]);
                deps.Sort((a, b) =>
                {
                    int ca = criticalPath.Contains(a.NodeId) ? 1 : 0;
                    int cb = criticalPath.Contains(b.NodeId) ? 1 : 0;
                    int cmp = ca.CompareTo(cb);
                    return cmp != 0 ? cmp : a.EstimatedCost.CompareTo(b.EstimatedCost);
                });
                for (int i = 0; i < deps.Count; i++) Visit(deps[i]);
            }

            result.Add(node);
        }

        var sortedNodes = new List<ExecutionNode>(nodes);
        sortedNodes.Sort((a, b) =>
        {
            int ca = criticalPath.Contains(a.NodeId) ? 1 : 0;
            int cb = criticalPath.Contains(b.NodeId) ? 1 : 0;
            int cmp = cb.CompareTo(ca);
            return cmp != 0 ? cmp : b.EstimatedCost.CompareTo(a.EstimatedCost);
        });

        for (int i = 0; i < sortedNodes.Count; i++)
        {
            Visit(sortedNodes[i]);
        }

        return result;
    }

    private static List<ExecutionNode> OptimizeTransferOrder(List<ExecutionNode> nodes)
    {
        if (nodes.Count < 2)
        {
            return nodes;
        }

        List<ExecutionNode>? h2dNodes = null;
        List<ExecutionNode>? d2hNodes = null;
        for (int i = 0; i < nodes.Count; i++)
        {
            var n = nodes[i];
            if (n.NodeType == ExecutionNodeType.TransferH2D)
            {
                h2dNodes ??= new List<ExecutionNode>();
                h2dNodes.Add(n);
            }
            else if (n.NodeType == ExecutionNodeType.TransferD2H)
            {
                d2hNodes ??= new List<ExecutionNode>();
                d2hNodes.Add(n);
            }
        }

        if (h2dNodes == null && d2hNodes == null)
        {
            return nodes;
        }

        var result = new List<ExecutionNode>(nodes);
        var nodePositions = BuildPositionMap(result);

        if (h2dNodes != null)
        {
            for (int i = 0; i < h2dNodes.Count; i++)
            {
                var h2d = h2dNodes[i];
                int currentPos = nodePositions[h2d.NodeId];
                int earliestPos = ComputeEarliestValidPosition(h2d, nodePositions);
                if (earliestPos < currentPos)
                {
                    MoveNode(result, nodePositions, currentPos, earliestPos);
                }
            }
        }

        if (d2hNodes != null)
        {
            for (int i = 0; i < d2hNodes.Count; i++)
            {
                var d2h = d2hNodes[i];
                int currentPos = nodePositions[d2h.NodeId];
                int latestPos = ComputeLatestValidPosition(d2h, nodePositions, result.Count);
                if (latestPos > currentPos)
                {
                    MoveNode(result, nodePositions, currentPos, latestPos);
                }
            }
        }

        return result;
    }

    private static Dictionary<int, int> BuildPositionMap(List<ExecutionNode> nodes)
    {
        var positions = new Dictionary<int, int>(nodes.Count);
        for (int i = 0; i < nodes.Count; i++)
        {
            positions[nodes[i].NodeId] = i;
        }
        return positions;
    }

    private static int ComputeEarliestValidPosition(ExecutionNode node, Dictionary<int, int> positions)
    {
        if (node.Dependencies.Count == 0)
        {
            return 0;
        }

        int earliestPos = 0;
        foreach (var dep in node.Dependencies)
        {
            if (positions.TryGetValue(dep.NodeId, out int depPos))
            {
                earliestPos = Math.Max(earliestPos, depPos + 1);
            }
        }

        return earliestPos;
    }

    private static int ComputeLatestValidPosition(ExecutionNode node, Dictionary<int, int> positions, int maxPos)
    {
        if (node.Dependents.Count == 0)
        {
            return maxPos - 1;
        }

        int latestPos = maxPos - 1;
        foreach (var dependent in node.Dependents)
        {
            if (positions.TryGetValue(dependent.NodeId, out int depPos))
            {
                latestPos = Math.Min(latestPos, depPos - 1);
            }
        }

        return Math.Max(0, latestPos);
    }

    private static void MoveNode(
        List<ExecutionNode> nodes,
        Dictionary<int, int> positions,
        int fromIndex,
        int toIndex)
    {
        if (fromIndex == toIndex || fromIndex < 0 || toIndex < 0 ||
            fromIndex >= nodes.Count || toIndex >= nodes.Count)
        {
            return;
        }

        var node = nodes[fromIndex];
        nodes.RemoveAt(fromIndex);
        nodes.Insert(toIndex, node);

        // Update position map for affected nodes
        if (fromIndex < toIndex)
        {
            for (int i = fromIndex; i <= toIndex; i++)
            {
                positions[nodes[i].NodeId] = i;
            }
        }
        else
        {
            for (int i = toIndex; i <= fromIndex; i++)
            {
                positions[nodes[i].NodeId] = i;
            }
        }
    }
}
