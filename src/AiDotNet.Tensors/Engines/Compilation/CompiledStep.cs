using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// A single step in a compiled execution plan. Pre-resolved: no graph traversal,
/// no dictionary lookups, no shape validation at execution time.
/// Straight-line delegate invocations for zero-overhead replay.
/// </summary>
internal sealed class CompiledStep<T>
{
    /// <summary>The execute delegate — writes result into OutputBuffer.</summary>
    internal readonly Action<IEngine, Tensor<T>> Execute;

    /// <summary>Pre-allocated output buffer. Reused across replays.</summary>
    internal readonly Tensor<T> OutputBuffer;

    /// <summary>Backward function for gradient computation (null for inference-only).</summary>
    internal readonly BackwardFunction<T>? BackwardFn;

    /// <summary>Input tensors for backward pass.</summary>
    internal readonly Tensor<T>[] Inputs;

    /// <summary>Saved state for backward (activation type, indices, etc.).</summary>
    internal readonly object[]? SavedState;

    /// <summary>Operation name for diagnostics.</summary>
    internal readonly string OpName;

    /// <summary>
    /// True when <see cref="Execute"/> updates host state of its own on every replay (an unseeded random op drawing
    /// its step's seed), which a captured CUDA graph would freeze at its capture-time value.
    /// </summary>
    internal bool ReplaysHostState { get; init; }

    /// <summary>Preserves an explicit no-grad boundary when this forward is serialized and traced again.</summary>
    internal bool RecordedUnderNoGrad { get; init; }

    /// <summary>
    /// The activation-checkpoint segment the node was recorded in (GraphMode.BeginCheckpointSegment), or -1.
    /// </summary>
    internal int CheckpointSegment { get; init; } = -1;

    private int[]? _differentiableInputIndices;

    /// <summary>Null means every input; otherwise the sorted, distinct derivative-bearing input indices.</summary>
    internal int[]? DifferentiableInputIndices
    {
        get => _differentiableInputIndices is null ? null : (int[])_differentiableInputIndices.Clone();
        init
        {
            if (value is null) return;
            int previous = -1;
            foreach (int index in value)
            {
                if (index <= previous || index >= Inputs.Length)
                    throw new ArgumentException("Differentiable input indices must be sorted, distinct and in range.", nameof(value));
                previous = index;
            }
            _differentiableInputIndices = (int[])value.Clone();
        }
    }

    /// <summary>Type-safe operation type for compiled plan dispatch (avoids string comparisons).</summary>
    internal readonly OpType OpType;

    /// <summary>
    /// Optional L1/L2-optimal tile size computed by <see cref="Optimization.TileSchedulingPass"/>.
    /// <c>null</c> means the pass hasn't run or the op isn't tileable. Consumers that implement
    /// tiled execution (custom GEMM/Conv closures) may read this to size inner loop nests; the
    /// default SimdGemm path uses its own internal tiling and ignores this annotation.
    /// </summary>
    internal int? TileSize { get; set; }

    internal CompiledStep(
        string opName,
        Action<IEngine, Tensor<T>> execute,
        Tensor<T> outputBuffer,
        Tensor<T>[] inputs,
        BackwardFunction<T>? backwardFn = null,
        object[]? savedState = null)
    {
        OpName = opName;
        OpType = OpTypeParser.Parse(opName);
        Execute = execute;
        OutputBuffer = outputBuffer;
        Inputs = inputs;
        BackwardFn = backwardFn;
        SavedState = savedState;
    }

    /// <summary>
    /// Tells the derived-weight caches that a plan rewrites <paramref name="buffer"/> on every execution. A replay
    /// closure captures its array when the plan is built and writes it directly, so a computed kernel or matrix
    /// operand would otherwise keep the packed or transposed form of the previous execution. A buffer with no array
    /// yet cannot have been captured; it is written through the tensor accessors, which report each write themselves.
    /// </summary>
    internal static void MarkRewrittenEveryExecution(Tensor<T> buffer)
    {
        if (buffer.GetBackingArrayForCacheLookupUnsafe() is { } array)
            Simd.SimdGemm.MarkRewrittenInPlace(array);
    }
}

/// <summary>
/// The tensors a compiled step computed something from ahead of time: a packed matrix, a weight merged with its batch
/// normalization, a sparse or factored form. The step asks <see cref="Changed"/> before each use and computes it again
/// when a source was written or given other storage. That costs one version comparison per source.
/// </summary>
internal sealed class CompileTimeSources<T>
{
    private readonly Tensor<T>[] _tensors;
    private readonly object[] _storages;
    private readonly Simd.SimdGemm.WeightArrayVersion?[] _entries;
    private readonly long[] _versions;

    /// <summary>Records the sources as they are now. Construct it before reading their contents.</summary>
    internal CompileTimeSources(params Tensor<T>[] tensors)
    {
        _tensors = tensors;
        _storages = new object[tensors.Length];
        _entries = new Simd.SimdGemm.WeightArrayVersion?[tensors.Length];
        _versions = new long[tensors.Length];
        Record();
    }

    /// <summary>
    /// A source is written without notice (a training plan's captured array, an exported address), so nothing computed
    /// from it can be kept: <see cref="Changed"/> stays true.
    /// </summary>
    internal bool RewrittenWithoutNotice
    {
        get
        {
            foreach (var entry in _entries)
                if (entry is { RewrittenInPlace: true }) return true;
            return false;
        }
    }

    /// <summary>Whether a source was written or given other storage since the last <see cref="Record"/>.</summary>
    internal bool Changed()
    {
        for (int i = 0; i < _tensors.Length; i++)
        {
            if (!ReferenceEquals(_tensors[i].StorageIdentity, _storages[i])) return true;
            var entry = _entries[i];
            // A tensor with no managed array (memory-mapped weights) has only its own version.
            if (entry is null ? _tensors[i].Version != _versions[i]
                : entry.RewrittenInPlace || Volatile.Read(ref entry.Version) != _versions[i]) return true;
        }
        return false;
    }

    /// <summary>Takes the sources' present state as the known one. Call it before reading their contents again.</summary>
    internal void Record()
    {
        for (int i = 0; i < _tensors.Length; i++)
        {
            _storages[i] = _tensors[i].StorageIdentity;
            _entries[i] = _tensors[i].GetBackingArrayForCacheLookupUnsafe() is { } array
                ? Simd.SimdGemm.VersionEntryForCaching(array) : null;
            _versions[i] = _entries[i] is { } entry ? Volatile.Read(ref entry.Version) : _tensors[i].Version;
        }
    }
}
