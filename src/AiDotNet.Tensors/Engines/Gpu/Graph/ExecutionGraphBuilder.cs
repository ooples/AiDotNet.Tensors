using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Engines.DirectGpu;

namespace AiDotNet.Tensors.Engines.Gpu.Graph;

/// <summary>
/// Builder for constructing execution graphs from recorded operations.
/// Tracks dependencies and provides fluent API for building graphs.
/// </summary>
public sealed class ExecutionGraphBuilder : IDisposable
{
    private readonly List<ExecutionNode> _nodes = new();
    private readonly Dictionary<IGpuBuffer, ExecutionNode> _lastWriteNode = new();
    private readonly Dictionary<IGpuBuffer, List<ExecutionNode>> _bufferDependents = new();
    private readonly List<string> _validationWarnings = new();
    private bool _isBuilt;
    private bool _disposed;

    /// <summary>
    /// Gets any validation warnings generated during the last Build() call.
    /// These indicate potential issues that don't prevent execution but may
    /// indicate unintended graph structure (e.g., orphaned nodes with no dependencies).
    /// </summary>
    public IReadOnlyList<string> ValidationWarnings => _validationWarnings;

    /// <summary>
    /// Gets the current number of nodes in the graph.
    /// </summary>
    public int NodeCount => _nodes.Count;

    /// <summary>
    /// Gets all nodes added to the builder.
    /// </summary>
    public IReadOnlyList<ExecutionNode> Nodes => _nodes;

    /// <summary>
    /// Gets whether the graph has been built.
    /// </summary>
    public bool IsBuilt => _isBuilt;

    /// <summary>
    /// Adds a node to the graph with automatic dependency tracking.
    /// </summary>
    /// <param name="node">The node to add.</param>
    /// <returns>The builder for chaining.</returns>
    public ExecutionGraphBuilder AddNode(ExecutionNode node)
    {
        ThrowIfBuilt();

        if (node == null)
        {
            throw new ArgumentNullException(nameof(node));
        }

        // Automatically add dependencies based on buffer usage
        TrackBufferDependencies(node);

        _nodes.Add(node);
        return this;
    }

    /// <summary>
    /// Adds a kernel node for GEMM operation.
    /// </summary>
    public ExecutionGraphBuilder AddGemm(
        Tensor<float> a, Tensor<float> b, Tensor<float> c,
        int m, int n, int k, float alpha, float beta,
        Action<IDirectGpuBackend, IGpuStream?> action)
    {
        var node = KernelNode.CreateGemm(a, b, c, m, n, k, alpha, beta, action);
        return AddNode(node);
    }

    /// <summary>
    /// Adds a kernel node for activation function.
    /// </summary>
    public ExecutionGraphBuilder AddActivation(
        Tensor<float> input, Tensor<float> output,
        FusedActivationType activation,
        Action<IDirectGpuBackend, IGpuStream?> action)
    {
        var node = KernelNode.CreateActivation(input, output, activation, action);
        return AddNode(node);
    }

    /// <summary>
    /// Adds an element-wise operation kernel node.
    /// </summary>
    public ExecutionGraphBuilder AddElementWise(
        Tensor<float>[] inputs, Tensor<float> output,
        ElementWiseOp operation,
        Action<IDirectGpuBackend, IGpuStream?> action)
    {
        var node = KernelNode.CreateElementWise(inputs, output, operation, action);
        return AddNode(node);
    }

    /// <summary>
    /// Adds a custom kernel node.
    /// </summary>
    public ExecutionGraphBuilder AddKernel(
        KernelType kernelType,
        Tensor<float>[] inputs,
        Tensor<float>[] outputs,
        Action<IDirectGpuBackend, IGpuStream?> action,
        Dictionary<string, object>? parameters = null)
    {
        var node = new KernelNode(kernelType, inputs, outputs, action, parameters);
        return AddNode(node);
    }

    /// <summary>
    /// Adds a host-to-device transfer.
    /// </summary>
    public ExecutionGraphBuilder AddUpload([ReadOnlyOperand] float[] sourceData, IGpuBuffer destinationBuffer)
    {
        var node = TransferNode.CreateH2D(sourceData, destinationBuffer);
        return AddNode(node);
    }

    /// <summary>
    /// Adds a device-to-host transfer.
    /// </summary>
    public ExecutionGraphBuilder AddDownload(IGpuBuffer sourceBuffer, int size)
    {
        var node = TransferNode.CreateD2H(sourceBuffer, size);
        AddNode(node);
        return this;
    }

    /// <summary>
    /// Adds a device-to-host transfer and returns the transfer node for deferred access.
    /// </summary>
    /// <param name="sourceBuffer">The source GPU buffer to download.</param>
    /// <param name="size">The number of elements to download.</param>
    /// <returns>The transfer node that will contain the downloaded data after execution.</returns>
    public TransferNode AddDownloadWithHandle(IGpuBuffer sourceBuffer, int size)
    {
        var node = TransferNode.CreateD2H(sourceBuffer, size);
        AddNode(node);
        return node;
    }

    /// <summary>
    /// Adds a device-to-device copy.
    /// </summary>
    public ExecutionGraphBuilder AddCopy(IGpuBuffer source, IGpuBuffer destination, int size)
    {
        var node = TransferNode.CreateD2D(source, destination, size);
        return AddNode(node);
    }

    /// <summary>
    /// Adds a buffer allocation.
    /// </summary>
    public ExecutionGraphBuilder AddAllocate(int size, GpuTensorRole role = GpuTensorRole.Intermediate)
    {
        var node = AllocationNode.CreateAllocate(size, role);
        return AddNode(node);
    }

    /// <summary>
    /// Adds a buffer deallocation.
    /// </summary>
    public ExecutionGraphBuilder AddDeallocate(IGpuBuffer buffer)
    {
        var node = AllocationNode.CreateDeallocate(buffer);
        return AddNode(node);
    }

    /// <summary>
    /// Adds a barrier that synchronizes all preceding operations.
    /// </summary>
    public ExecutionGraphBuilder AddBarrier()
    {
        var node = new BarrierNode();

        // Add dependencies on all nodes without dependents
        foreach (var existingNode in _nodes)
        {
            if (existingNode.Dependents.Count == 0)
            {
                node.AddDependency(existingNode);
            }
        }

        return AddNode(node);
    }

    /// <summary>
    /// Adds a barrier for specific streams.
    /// </summary>
    public ExecutionGraphBuilder AddBarrier(IEnumerable<IGpuStream> streams)
    {
        var node = new BarrierNode(streams);
        return AddNode(node);
    }

    /// <summary>
    /// Adds an explicit dependency between two nodes.
    /// </summary>
    public ExecutionGraphBuilder AddDependency(ExecutionNode from, ExecutionNode to)
    {
        ThrowIfBuilt();
        to.AddDependency(from);
        return this;
    }

    /// <summary>
    /// Makes a node depend on the last write to a buffer.
    /// </summary>
    public ExecutionGraphBuilder DependOnBuffer(ExecutionNode node, IGpuBuffer buffer)
    {
        ThrowIfBuilt();

        if (_lastWriteNode.TryGetValue(buffer, out var lastWriter))
        {
            node.AddDependency(lastWriter);
        }

        return this;
    }

    /// <summary>
    /// Builds the execution graph.
    /// </summary>
    /// <returns>The built execution graph.</returns>
    public ExecutionGraph Build()
    {
        ThrowIfBuilt();

        // Validate the graph
        ValidateGraph();

        _isBuilt = true;
        var writes = _writes;
        return new ExecutionGraph(_nodes.ToList()) { Executed = () => writes.Ran = true };
    }

    /// <summary>
    /// Builds and optimizes the execution graph with the specified options.
    /// </summary>
    /// <param name="options">Optimization options.</param>
    /// <param name="backend">Backend for optimization passes.</param>
    /// <returns>The optimized execution graph.</returns>
    public ExecutionGraph BuildOptimized(GpuExecutionOptions options, IAsyncGpuBackend backend)
    {
        var (graph, _) = BuildOptimizedWithStatistics(options, backend);
        return graph;
    }

    /// <summary>
    /// Builds and optimizes the execution graph, returning both the graph and optimization statistics.
    /// </summary>
    /// <param name="options">Optimization options.</param>
    /// <param name="backend">Backend for optimization passes.</param>
    /// <returns>A tuple containing the optimized execution graph and optimization statistics.</returns>
    public (ExecutionGraph Graph, Optimization.OptimizationStatistics Statistics) BuildOptimizedWithStatistics(
        GpuExecutionOptions options, IAsyncGpuBackend backend)
    {
        ThrowIfBuilt();
        ThrowIfDisposed();

        // Validate first
        ValidateGraph();

        var compiler = new GraphCompiler(options);
        var (optimizedGraph, statistics) = compiler.CompileWithStatistics(_nodes.ToList(), backend);

        _isBuilt = true;
        // The graph marks the writes of the generation it was built from, however it is run (the scope's Execute or a
        // caller's own Execute on the graph Compile returned).
        var writes = _writes;
        if (!_runsWhileRecording) SetAsideWritesTheGraphDropped(optimizedGraph, writes);
        optimizedGraph.Executed = () => writes.Ran = true;
        return (optimizedGraph, statistics);
    }

    // The optimizer may drop a recorded node (dead-code elimination removes one nothing in the graph reads, fusion
    // folds an intermediate away): no surviving node writes that node's output, so running the graph leaves the
    // buffer unwritten. Those buffers move to a state of their own that never runs, and the graph's completion
    // certifies only what its nodes write.
    private void SetAsideWritesTheGraphDropped(ExecutionGraph graph, WriteState writes)
    {
        var written = new HashSet<IGpuBuffer>();
        foreach (var node in graph.TopologicalOrder)
        {
            foreach (var output in node.OutputTensors) written.Add(output.Buffer);
            if (node is TransferNode { DestinationBuffer: { } destination }) written.Add(destination);
        }
        var dropped = _lastWriteNode.Keys
            .Where(buffer => !written.Contains(buffer)
                             && s_recordedWrites.TryGetValue(buffer, out var state) && ReferenceEquals(state, writes))
            .ToList();
        if (dropped.Count == 0) return;
        var neverRuns = new WriteState();
        foreach (var buffer in dropped)
        {
            s_recordedWrites.Remove(buffer);
            s_recordedWrites.Add(buffer, neverRuns);
        }
    }

    /// <summary>
    /// Clears the builder for reuse.
    /// </summary>
    public void Clear()
    {
        _nodes.Clear();
        _lastWriteNode.Clear();
        _bufferDependents.Clear();
        _isBuilt = false;
        // A new recording generation: the nodes just discarded will never run, so the buffers they wrote keep the old
        // state (unexecuted for good) while what is recorded from here on is marked by the next graph alone.
        _writes = new WriteState { Ran = _runsWhileRecording };
    }

    private void TrackBufferDependencies(ExecutionNode node)
    {
        // Read-after-write (RAW): a read depends on the last write to that buffer. We also record
        // this node as a READER of the buffer so a later write to the same buffer can order itself
        // after it (write-after-read, below).
        foreach (var input in node.InputTensors)
        {
            AddRawAndRecordReader(node, input.Buffer);
        }

        // For every output buffer, add the write-after-write (WAW) and write-after-read (WAR)
        // hazard edges that RAW tracking alone misses:
        //   * WAW — order this write after the PREVIOUS writer of the same buffer. Critical for a
        //     buffer with MULTIPLE writers: e.g. TensorConcatenate composes from one offset Copy per
        //     input slice, all writing the SAME destination. A later reader depends only on the LAST
        //     writer, so without serializing the writers the earlier slice-copies race the reader
        //     under multi-stream execution and it sees a partially-written buffer (the deferred-graph
        //     long-lived-skip-into-concat corruption, AiDotNet #1650).
        //   * WAR — order this write after every READER recorded since the last write, so reusing /
        //     overwriting a buffer can't clobber data a still-pending reader needs.
        foreach (var output in node.OutputTensors)
        {
            AddWawWarAndRecordWrite(node, output.Buffer);
        }

        // Transfer nodes carry their source/destination outside InputTensors/OutputTensors.
        if (node is TransferNode transfer)
        {
            if (transfer.SourceBuffer != null)
            {
                AddRawAndRecordReader(node, transfer.SourceBuffer);
            }

            if (transfer.DestinationBuffer != null)
            {
                AddWawWarAndRecordWrite(node, transfer.DestinationBuffer);
            }
        }
    }

    // Whether this builder's recorded writes have run: set once its scope executed successfully, or from the start
    // when the recorder also executes each op as it records it. Shared with the per-buffer markers below.
    private sealed class WriteState
    {
        internal volatile bool Ran;
    }

    private WriteState _writes = new();
    private bool _runsWhileRecording;

    // Buffers a recorded, not yet executed node writes, for every builder in the process: weak on the buffer, so an
    // entry lives exactly as long as the buffer whose contents it describes.
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<IGpuBuffer, WriteState> s_recordedWrites = new();

    /// <summary>The recorder runs each op as it records it (trace by execution): recorded outputs hold real data.</summary>
    internal void MarkWritesRunWhileRecording()
    {
        _runsWhileRecording = true;
        _writes.Ran = true;
    }

    /// <summary>
    /// Whether <paramref name="buffer"/> is the output of a node some deferred scope recorded and has not run: its
    /// contents are not the recorded result. True for any scope, current or enclosing, and it stays true when the
    /// scope's execution failed or never happened - only a successful execution writes the buffer. An upload does
    /// not count: the recording backend uploads the data when it allocates the buffer.
    /// </summary>
    internal static bool IsUnexecutedWrite(IGpuBuffer buffer)
        => s_recordedWrites.TryGetValue(buffer, out var state) && !state.Ran;

    // RAW: depend on the buffer's last writer; record this node as a reader (for later WAR edges).
    private void AddRawAndRecordReader(ExecutionNode node, IGpuBuffer buffer)
    {
        if (_lastWriteNode.TryGetValue(buffer, out var lastWriter) && lastWriter != node)
        {
            node.AddDependency(lastWriter);
        }

        if (!_bufferDependents.TryGetValue(buffer, out var readers))
        {
            readers = new List<ExecutionNode>();
            _bufferDependents[buffer] = readers;
        }
        readers.Add(node);
    }

    // WAW + WAR: depend on the previous writer and on every reader since that write, then become the
    // buffer's last writer and reset its pending-reader set.
    private void AddWawWarAndRecordWrite(ExecutionNode node, IGpuBuffer buffer)
    {
        if (_lastWriteNode.TryGetValue(buffer, out var prevWriter) && prevWriter != node)
        {
            node.AddDependency(prevWriter); // WAW
        }

        if (_bufferDependents.TryGetValue(buffer, out var readers))
        {
            foreach (var reader in readers)
            {
                if (reader != node)
                {
                    node.AddDependency(reader); // WAR
                }
            }
            // Reads before this write are now ordered; subsequent reads accumulate fresh.
            readers.Clear();
        }

        _lastWriteNode[buffer] = node;
        if (node is TransferNode { TransferType: TransferDirection.HostToDevice }) return;
        s_recordedWrites.Remove(buffer);   // a later scope's write supersedes an earlier scope's marker
        s_recordedWrites.Add(buffer, _writes);
    }

    private void ValidateGraph()
    {
        _validationWarnings.Clear();

        // Check for circular dependencies
        foreach (var node in _nodes)
        {
            if (!node.Validate())
            {
                throw new InvalidOperationException(
                    $"Circular dependency detected involving node {node.Name}");
            }
        }

        // Identify orphaned nodes (no dependencies, not first, not special types)
        // These may indicate unintended graph structure but are not errors
        var orphanedNodes = _nodes.Where(n =>
            n.Dependencies.Count == 0 &&
            _nodes.IndexOf(n) > 0 &&
            !(n is AllocationNode) &&
            !(n is BarrierNode)).ToList();

        foreach (var orphan in orphanedNodes)
        {
            _validationWarnings.Add(
                $"Node '{orphan.Name}' (type: {orphan.NodeType}) has no dependencies " +
                $"but is not at graph start. This may indicate missing dependency links.");
        }

        // Check for nodes with no dependents that aren't terminal operations
        var deadEndNodes = _nodes.Where(n =>
            n.Dependents.Count == 0 &&
            n.NodeType != ExecutionNodeType.TransferD2H &&
            n.NodeType != ExecutionNodeType.Deallocate &&
            n.NodeType != ExecutionNodeType.Barrier &&
            _nodes.IndexOf(n) < _nodes.Count - 1).ToList();

        foreach (var deadEnd in deadEndNodes)
        {
            _validationWarnings.Add(
                $"Node '{deadEnd.Name}' (type: {deadEnd.NodeType}) has no dependents. " +
                $"Its output may be unused (dead code).");
        }
    }

    private void ThrowIfBuilt()
    {
        // Also check disposed state since all public methods should verify both
        ThrowIfDisposed();

        if (_isBuilt)
        {
            throw new InvalidOperationException(
                "Graph has already been built. Call Clear() to reuse the builder.");
        }
    }

    private void ThrowIfDisposed()
    {
        if (_disposed)
        {
            throw new ObjectDisposedException(nameof(ExecutionGraphBuilder));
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
        Clear();
    }
}

/// <summary>
/// Extension methods for building common graph patterns.
/// </summary>
public static class ExecutionGraphBuilderExtensions
{
    /// <summary>
    /// Adds a linear layer (GEMM + bias + optional activation).
    /// </summary>
    public static ExecutionGraphBuilder AddLinearLayer(
        this ExecutionGraphBuilder builder,
        Tensor<float> input, Tensor<float> weights, Tensor<float> bias, Tensor<float> output,
        int batchSize, int inputFeatures, int outputFeatures,
        FusedActivationType? activation,
        IDirectGpuBackend backend)
    {
        if (activation.HasValue && backend is IAsyncGpuBackend asyncBackend)
        {
            // Use fused kernel
            Action<IDirectGpuBackend, IGpuStream?> fusedAction = (b, stream) =>
            {
                if (b is IAsyncGpuBackend ab && stream != null)
                {
                    ab.FusedGemmBiasActivationAsync(
                        input.Buffer, weights.Buffer, bias.Buffer, output.Buffer,
                        batchSize, outputFeatures, inputFeatures,
                        activation.Value, stream);
                }
            };

            var fusedNode = FusedKernelNode.CreateGemmBiasActivation(
                input, weights, bias, output,
                batchSize, outputFeatures, inputFeatures,
                activation.Value, fusedAction);

            return builder.AddNode(fusedNode);
        }
        else
        {
            // Add separate nodes
            builder.AddGemm(input, weights, output, batchSize, outputFeatures, inputFeatures, 1f, 0f,
                (b, s) => b.Gemm(input.Buffer, weights.Buffer, output.Buffer,
                    batchSize, outputFeatures, inputFeatures, 1f, 0f));

            builder.AddElementWise(new[] { output, bias }, output, ElementWiseOp.Add,
                (b, s) => b.Add(output.Buffer, bias.Buffer, output.Buffer, output.Buffer.Size));

            if (activation.HasValue && activation.Value != FusedActivationType.None)
            {
                builder.AddActivation(output, output, activation.Value,
                    (b, s) => ApplyActivation(b, output.Buffer, output.Buffer, activation.Value, rows: batchSize, features: outputFeatures));
            }

            return builder;
        }
    }

    /// <summary>
    /// Adds a batch of operations that can execute in parallel.
    /// </summary>
    public static ExecutionGraphBuilder AddParallelBatch(
        this ExecutionGraphBuilder builder,
        Action<ExecutionGraphBuilder>[] batchOperations)
    {
        if (batchOperations == null || batchOperations.Length == 0)
        {
            return builder;
        }

        // Record start position
        int startIdx = builder.NodeCount;

        // Add all operations
        foreach (var op in batchOperations)
        {
            op(builder);
        }

        // All nodes added in the batch don't depend on each other unless
        // they share buffers (which is handled automatically)

        return builder;
    }

    internal static void ApplyActivation(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, FusedActivationType activation, int rows, int features)
    {
        int size = rows * features;
        switch (activation)
        {
            case FusedActivationType.None:
                // Identity - copy input to output if they're different buffers
                if (input != output)
                {
                    backend.Copy(input, output, size);
                }
                break;
            case FusedActivationType.ReLU:
                backend.Relu(input, output, size);
                break;
            case FusedActivationType.Sigmoid:
                backend.Sigmoid(input, output, size);
                break;
            case FusedActivationType.Tanh:
                backend.Tanh(input, output, size);
                break;
            case FusedActivationType.GELU:
                backend.Gelu(input, output, size);
                break;
            case FusedActivationType.LeakyReLU:
                // Default alpha for LeakyReLU is 0.01
                backend.LeakyRelu(input, output, 0.01f, size);
                break;
            case FusedActivationType.Swish:
                backend.Swish(input, output, size);
                break;
            case FusedActivationType.Softmax:
                SoftmaxRows(backend, input, output, rows, features);
                break;
        }
    }

    /// <summary>
    /// Softmax over each of <paramref name="rows"/> rows of <paramref name="features"/> elements. The kernel reads a
    /// whole row (its max and sum) before writing it, and WebGPU cannot bind one storage buffer as both read and
    /// read_write, so an in-place call (the linear layer's separate-node path) normalizes into scratch first.
    /// </summary>
    private static void SoftmaxRows(IDirectGpuBackend backend, IGpuBuffer input, IGpuBuffer output, int rows, int features)
    {
        if (!ReferenceEquals(input, output))
        {
            backend.Softmax(input, output, rows, features);
            return;
        }
        using var normalized = backend.AllocateBuffer(rows * features);
        backend.Softmax(input, normalized, rows, features);
        backend.Copy(normalized, output, rows * features);
    }
}
