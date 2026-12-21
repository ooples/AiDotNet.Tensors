using System.Diagnostics;
using AiDotNet.Tensors.Engines.Gpu.Graph.Optimization;

namespace AiDotNet.Tensors.Engines.Gpu.Graph;

/// <summary>
/// Compiles and optimizes execution graphs for efficient GPU execution.
/// Orchestrates multiple optimization passes and produces optimized graphs.
/// </summary>
public sealed class GraphCompiler
{
    private readonly GpuExecutionOptions _options;
    private readonly List<IGraphOptimizationPass> _passes;

    /// <summary>
    /// Gets the optimization passes registered with this compiler.
    /// </summary>
    public IReadOnlyList<IGraphOptimizationPass> Passes => _passes;

    /// <summary>
    /// Creates a new graph compiler with default optimization passes.
    /// </summary>
    /// <param name="options">Execution options controlling optimization behavior.</param>
    public GraphCompiler(GpuExecutionOptions options)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _passes = CreateDefaultPasses(options);
    }

    /// <summary>
    /// Creates a graph compiler with custom optimization passes.
    /// </summary>
    /// <param name="options">Execution options.</param>
    /// <param name="passes">Custom passes to use.</param>
    public GraphCompiler(GpuExecutionOptions options, IEnumerable<IGraphOptimizationPass> passes)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        if (passes != null)
        {
            _passes = new List<IGraphOptimizationPass>(passes);
            _passes.Sort(static (a, b) => a.Priority.CompareTo(b.Priority));
        }
        else
        {
            _passes = new List<IGraphOptimizationPass>();
        }
    }

    /// <summary>
    /// Compiles and optimizes a list of execution nodes into an optimized graph.
    /// </summary>
    /// <param name="nodes">The nodes to compile.</param>
    /// <param name="backend">The async GPU backend.</param>
    /// <returns>An optimized execution graph.</returns>
    public ExecutionGraph Compile(List<ExecutionNode> nodes, IAsyncGpuBackend backend)
    {
        var (graph, _) = CompileWithStatistics(nodes, backend);
        return graph;
    }

    /// <summary>
    /// Compiles and optimizes a list of execution nodes, returning both the graph and optimization statistics.
    /// </summary>
    /// <param name="nodes">The nodes to compile.</param>
    /// <param name="backend">The async GPU backend.</param>
    /// <returns>A tuple containing the optimized execution graph and optimization statistics.</returns>
    public (ExecutionGraph Graph, OptimizationStatistics Statistics) CompileWithStatistics(List<ExecutionNode> nodes, IAsyncGpuBackend backend)
    {
        if (nodes == null)
        {
            throw new ArgumentNullException(nameof(nodes));
        }

        if (backend == null)
        {
            throw new ArgumentNullException(nameof(backend));
        }

        var context = new OptimizationContext(_options, backend);
        context.Statistics.OriginalNodeCount = nodes.Count;

        long startTicks = Stopwatch.GetTimestamp();

        GpuStreamPool? streamPool = null;
        try
        {
            // Create stream pool if needed
            if (_options.EnableComputeTransferOverlap)
            {
                streamPool = new GpuStreamPool(backend, _options);
                context.StreamPool = streamPool;
            }

            // Initialize pass statistics
            for (int i = 0; i < _passes.Count; i++)
            {
                var pass = _passes[i];
                context.Statistics.PassStats[pass.Name] = new PassStatistics { PassName = pass.Name };
            }

            // Run optimization passes
            var optimizedNodes = nodes;
            for (int i = 0; i < _passes.Count; i++)
            {
                var pass = _passes[i];
                if (!pass.IsEnabled)
                {
                    continue;
                }

                long passStart = Stopwatch.GetTimestamp();
                int beforeCount = optimizedNodes.Count;

                optimizedNodes = pass.Apply(optimizedNodes, context);

                long passElapsedTicks = Stopwatch.GetTimestamp() - passStart;

                if (context.Statistics.PassStats.TryGetValue(pass.Name, out var stats))
                {
                    stats.Duration = TimeSpan.FromTicks((long)(passElapsedTicks * (10_000_000.0 / Stopwatch.Frequency)));
                    if (stats.NodeCountDelta == 0)
                    {
                        stats.NodeCountDelta = optimizedNodes.Count - beforeCount;
                    }
                }
            }

            long totalElapsedTicks = Stopwatch.GetTimestamp() - startTicks;

            // Compute final statistics
            context.Statistics.OptimizedNodeCount = optimizedNodes.Count;
            context.Statistics.OptimizationTime = TimeSpan.FromTicks((long)(totalElapsedTicks * (10_000_000.0 / Stopwatch.Frequency)));

            int originalCost = 0;
            for (int i = 0; i < nodes.Count; i++) originalCost += nodes[i].EstimatedCost;
            int optimizedCost = 0;
            for (int i = 0; i < optimizedNodes.Count; i++) optimizedCost += optimizedNodes[i].EstimatedCost;
            context.Statistics.EstimatedCostReduction = originalCost > 0
                ? (double)(originalCost - optimizedCost) / originalCost
                : 0;

            // #642: the optimization passes may embed streams from `streamPool` into the graph
            // (node.AssignedStream, BarrierNode cross-stream sync). Those references must stay valid
            // through execution, so HAND OWNERSHIP of the pool to the graph (it disposes the pool when
            // it is disposed) instead of disposing it in the finally below — which previously left the
            // executed graph pointing at disposed CudaStreams (ObjectDisposedException at RecordEvent).
            var resultGraph = new ExecutionGraph(optimizedNodes, streamPool);
            streamPool = null; // ownership transferred — don't dispose in finally
            return (resultGraph, context.Statistics);
        }
        finally
        {
            // Dispose the stream pool after compilation
            streamPool?.Dispose();
        }
    }

    /// <summary>
    /// Compiles a graph builder's recorded operations.
    /// </summary>
    /// <param name="builder">The graph builder with recorded operations.</param>
    /// <param name="backend">The async GPU backend.</param>
    /// <returns>An optimized execution graph.</returns>
    public ExecutionGraph Compile(ExecutionGraphBuilder builder, IAsyncGpuBackend backend)
    {
        if (builder == null)
        {
            throw new ArgumentNullException(nameof(builder));
        }

        return Compile(builder.Nodes.ToList(), backend);
    }

    /// <summary>
    /// Adds a custom optimization pass.
    /// </summary>
    /// <param name="pass">The pass to add.</param>
    public void AddPass(IGraphOptimizationPass pass)
    {
        if (pass == null)
        {
            throw new ArgumentNullException(nameof(pass));
        }

        _passes.Add(pass);
        _passes.Sort((a, b) => a.Priority.CompareTo(b.Priority));
    }

    /// <summary>
    /// Removes an optimization pass by name.
    /// </summary>
    /// <param name="passName">The name of the pass to remove.</param>
    /// <returns>True if a pass was removed.</returns>
    public bool RemovePass(string passName)
    {
        return _passes.RemoveAll(p => p.Name == passName) > 0;
    }

    /// <summary>
    /// Enables or disables a pass by name.
    /// </summary>
    /// <param name="passName">The name of the pass.</param>
    /// <param name="enabled">Whether to enable the pass.</param>
    public void SetPassEnabled(string passName, bool enabled)
    {
        for (int i = 0; i < _passes.Count; i++)
        {
            if (_passes[i].Name == passName)
            {
                _passes[i].IsEnabled = enabled;
                return;
            }
        }
    }

    private static List<IGraphOptimizationPass> CreateDefaultPasses(GpuExecutionOptions options)
    {
        var passes = new List<IGraphOptimizationPass>(6)
        {
            new DeadCodeEliminationPass { IsEnabled = true },
            new KernelFusionPass { IsEnabled = options.EnableAutoFusion },
            new OperationReorderingPass { IsEnabled = true },
            new StreamAssignmentPass { IsEnabled = options.EnableComputeTransferOverlap },
            new MemoryPlanningPass { IsEnabled = true },
            new PrefetchPass { IsEnabled = options.EnablePrefetch }
        };

        passes.Sort(static (a, b) => a.Priority.CompareTo(b.Priority));
        return passes;
    }
}
