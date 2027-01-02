using System.Diagnostics;
using System.IO;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.Engines.Compilation.Serialization;
using AiDotNet.Tensors.Engines.Execution;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers.Autotune;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// A compiled inference plan â€” a flat array of pre-resolved execution steps.
/// Zero overhead per-operation: no graph traversal, no shape validation, no allocation.
/// All buffers are pre-allocated at compile time and reused across replays.
///
/// Implements ICompiledPlan for public API access and IDisposable for GCHandle cleanup.
/// </summary>
internal sealed class CompiledInferencePlan<T> : ICompiledPlan<T>
{
    private readonly CompiledStep<T>[] _steps;
    private readonly Tensor<T> _finalOutput;
    private readonly IEngine _engine;
    private readonly int[] _compiledInputShape;
    // Tensors the plan was traced against â€” the array is the primary storage
    // so SetInputs generalizes cleanly to multi-input graphs. Today Compile()
    // captures exactly one entry (steps[0].Inputs[0]); discovering all leaf
    // inputs of a LazyTensorScope for true multi-input plans is a future
    // Compile() refactor. After a ThenAsync rebind, the first entry's storage
    // is aliased to the upstream plan's final output so downstream steps read
    // data written by the upstream steps without a boundary copy. First entry
    // is also serialized so a deserialized plan can be re-stitched or re-bound.
    // Array is never null but may be empty (degenerate empty-plan case).
    private readonly Tensor<T>[] _compiledInputTensors;
    // Stateful plans (CompileInference with state updates): the leaves the plan writes back at the end of every
    // execution. A captured graph writes them on the device; after each launch they are re-marked device-resident.
    private Tensor<T>[] _stateTensors = Array.Empty<Tensor<T>>();
    // The device buffers a capture recorded the states at (the replays write there).
    private Engines.DirectGpu.IGpuBuffer[] _capturedStateBuffers = Array.Empty<Engines.DirectGpu.IGpuBuffer>();
    // Leaves the steps write in place (a static decode cache updated by an in-place op, no declared state, no input
    // slot) and their captured device buffers.
    private Tensor<T>[] _inPlaceLeaves = Array.Empty<Tensor<T>>();
    private Engines.DirectGpu.IGpuBuffer[] _capturedInPlaceBuffers = Array.Empty<Engines.DirectGpu.IGpuBuffer>();
    // Every tensor a captured graph writes: the in-place leaves, the input slots an in-place step writes (a KV cache fed
    // as an input), and the states. Each keeps the device buffer the capture recorded it at and the version the last
    // launch left it at; a replay first re-uploads any the caller changed in between (a cache reset between sequences).
    private Tensor<T>[] _writtenTargets = Array.Empty<Tensor<T>>();
    // Every other leaf the captured graph reads (weights, constants), the device buffer the capture recorded it at and
    // its version after the last launch. The capture froze each step's view of them (its kernel choice, the buffer it
    // reads), so one the caller rewrote since (a checkpoint loaded into a traced weight) is not replayed: the graph is
    // dropped, that call runs eagerly and the plan captures again after its warmup.
    private Tensor<T>[] _readLeaves = Array.Empty<Tensor<T>>();
    private Engines.DirectGpu.IGpuBuffer?[] _readLeafBuffers = Array.Empty<Engines.DirectGpu.IGpuBuffer?>();
    private int[] _readLeafVersions = Array.Empty<int>();
    private Engines.DirectGpu.IGpuBuffer[] _writtenTargetBuffers = Array.Empty<Engines.DirectGpu.IGpuBuffer>();
    private int[] _writtenTargetVersions = Array.Empty<int>();
    // Per input slot: an in-place step writes it, so the graph, not the caller's host copy, holds its current value.
    private bool[] _inPlaceInputs = Array.Empty<bool>();
    // The host data each captured-graph input buffer last received (bitwise), the buffer it went to and the input's
    // cache version then: a replay whose input still matches all three skips the upload (a decode step re-feeding
    // the same id, a constant flag input).
    private float[]?[] _uploadedInputs = Array.Empty<float[]?>();
    private IntPtr[] _uploadedInputHandles = Array.Empty<IntPtr>();
    private int[] _uploadedInputVersions = Array.Empty<int>();
    private bool[] _slotVerifiedUnchanged = Array.Empty<bool>();
    private bool[] _slotDefinitelyChanged = Array.Empty<bool>();
    private bool[] _slotDeviceAuthoritative = Array.Empty<bool>();
    private Tensor<T>?[] _lastExternalInputTensors = Array.Empty<Tensor<T>?>();
    private object?[] _lastExternalInputStorages = Array.Empty<object?>();
    private object?[] _lastExternalInputBackings = Array.Empty<object?>();
    private int[] _lastExternalInputVersions = Array.Empty<int>();
    private int[] _lastExternalInputStorageVersions = Array.Empty<int>();
    private int[] _lastExternalInputGpuVersions = Array.Empty<int>();
    private IntPtr[] _lastDeviceCopiedSrcHandles = Array.Empty<IntPtr>();
    private IntPtr[] _lastDeviceCopiedDstHandles = Array.Empty<IntPtr>();
    private int[] _lastDeviceCopiedSrcVersions = Array.Empty<int>();
    private int[] _lastDeviceCopiedDstVersions = Array.Empty<int>();
    private long _inputUploadsSkipped;
    /// <summary>Captured-graph input uploads skipped because the input was unchanged (for tests).</summary>
    internal long InputUploadsSkipped => Interlocked.Read(ref _inputUploadsSkipped);
    private long _writtenTargetCompares;
    private long _writtenTargetUploads;
    /// <summary>Pre-replay host/device compares of written targets (each one device download), for tests.</summary>
    internal long WrittenTargetCompares => Interlocked.Read(ref _writtenTargetCompares);
    /// <summary>Pre-replay uploads of written targets the caller changed, for tests.</summary>
    internal long WrittenTargetUploads => Interlocked.Read(ref _writtenTargetUploads);
    private long _leafRewriteRecaptures;
    /// <summary>Captured graphs dropped because a leaf they read was rewritten after capture, for tests.</summary>
    internal long LeafRewriteRecaptures => Interlocked.Read(ref _leafRewriteRecaptures);
    private long _mathPolicyRecaptures;
    // Graphs dropped because they recorded TF32 GEMMs and the policy turned strict FP32 since (captured again).
    internal long MathPolicyRecaptures => Interlocked.Read(ref _mathPolicyRecaptures);
    // The stable buffers the pre-residency pass and the capture draw each step's outputs and temporaries from, keyed by
    // step (see Engines.StepScratchPool): a capture may not allocate, so an op needing scratch (a two-sided broadcast,
    // say) otherwise declined to the CPU engine and abandoned the capture. Lives as long as the captured graph.
    private Engines.StepScratchPool? _captureScratchPool;
    // The buffer the captured graph writes the output into, recorded at capture: every replay downloads from it. The
    // output tensor's own binding does not survive the call (its host refresh makes it stale, and a host read or an
    // engine op over it can drop it), which failed the next replay's download.
    private Engines.DirectGpu.IGpuBuffer? _capturedOutputBuffer;
    // Tensors the forward kept or detached (read after Execute like the output) and the buffers a captured graph writes
    // them at. A replay runs no binding delegate, so RearmStates re-arms each one's host download from its buffer;
    // otherwise a host read after a replay returned the previous execution's values.
    private Tensor<T>[] _retainedOutputs = Array.Empty<Tensor<T>>();
    private Engines.DirectGpu.IGpuBuffer?[] _capturedRetainedBuffers = Array.Empty<Engines.DirectGpu.IGpuBuffer?>();
    private readonly CompiledTrainingPlan<T>.SpecializedForwards? _specialized;
    private TensorStorageLeaseSet? _storageLeases;
    // The nodes of element types other than T that cross-type steps replay (HeterogeneousInferenceRegions). Their
    // buffers are the plan's too, so the plan leases their storage with its own.
    private ILazyNode[] _crossTypeNodes = Array.Empty<ILazyNode>();

    // Source plans that were stitched to form this plan â€” empty for plans
    // constructed from a scope compile, length 2 for each ThenAsync result.
    // Held for two reasons:
    //   1. Keep A and B GC-reachable through the stitched plan's lifetime,
    //      matching the xmldoc's "caller retains ownership" contract â€” the
    //      caller cannot accidentally let the sources be collected while
    //      the stitched plan is alive and in use.
    //   2. Let Execute() detect the "caller disposed a source prematurely"
    //      bug and throw a crisp ObjectDisposedException instead of running
    //      over freed GC-handle memory.
    // Initialized to an empty array (not null) so the Execute loop can
    // unconditionally iterate.
    private readonly CompiledInferencePlan<T>[] _sourcePlans;

    private bool _disposed;

    // #91/#1650 â€” inference CUDA-graph capture (the inference analog of #638's training-step capture).
    // The plan executes into PRE-ALLOCATED, stable buffers with zero allocation during execution (see
    // Execute), so the kernel-launch sequence AND device addresses are stable across Execute() calls â€”
    // exactly the precondition cuStreamBeginCapture needs. After a short warmup we capture the whole
    // step's launches once and replay it as a single cuGraphLaunch, refreshing the input buffer CONTENTS
    // in place (same pointers) each call. This collapses hundreds of per-kernel launches into one â€” the
    // TensorRT-LLM / vLLM decode-graph lever â€” which dominates latency at the low batch a diffusion
    // denoising step runs. Opt-in via AIDOTNET_INFERENCE_CUDA_GRAPH=1; disabled automatically (eager
    // fallback) if any op issues a non-capturable sync alloc/copy during capture.
    private IntPtr _graphExec = IntPtr.Zero;
    private Engines.DirectGpu.IGpuGraphCapture? _graphBackend;
    private DirectGpuTensorEngine? _graphEngine;
    private int _graphWarmupCalls;
    private bool _graphCaptureDisabled;
    // Replays that failed and dropped their graph. A failed replay recaptures on the next call; only after this many
    // does the plan stay eager (a fault that recurs on every capture).
    private int _graphReplayFailures;
    private const int MaxGraphReplayFailures = 3;
    // Eviction is suspended for the captured graph's LIFETIME (resumed in Dispose): the captured kernels
    // reference resident intermediate buffers in the activation cache that must not be freed before replay.
    private bool _graphEvictionSuspended;
    // Structural flag: this plan contains steps that run on a DIFFERENT engine than _engine (a cross-engine
    // stitch â€” see ThenAsync). Capturing only _engine's backend would record the CUDA work but run the
    // CPU/other-backend steps once at capture and skip them on replay, leaving stale downstream outputs.
    // So graph capture is refused for such plans (TryGetGraphBackend returns false).
    private readonly bool _containsCrossEngineSteps;
    private bool _containsStitchedState;
    /// <summary>Tests: overrides AIDOTNET_INFERENCE_CUDA_GRAPH for this process (null = the environment).</summary>
    internal static bool? InferenceCudaGraphOverride;
    private static bool InferenceCudaGraphEnabled => ModelCompilationPolicy.GraphEnabled(
        CompiledTrainingOptions.InferenceCudaGraphOption, InferenceCudaGraphOverride);
    // Eager calls before capture, so lazy uploads / kernel autotune settle into the steady-state
    // launch sequence the graph records.
    private const int InferenceGraphWarmup = 2;

    // Lazy-initialized execution stream cached across ExecuteAsync /
    // ChainAsync calls. The first call constructs the stream (Channel +
    // long-lived worker on CPU; lightweight wrapper on GPU); every
    // subsequent call reuses it â€” zero per-call allocation for the
    // submission infrastructure. This is what lets ChainAsync hit
    // criterion #6 of issue #296 ("0-byte boundary handoff") in steady
    // state: the previous design allocated a fresh stream + worker per
    // call, which dwarfed the boundary-tensor savings. Initialized
    // under the lock so concurrent ExecuteAsync calls see one stream;
    // null when no async call has been made yet (sync Execute path
    // doesn't need a stream).
    private IExecutionStream<T>? _cachedStream;
    private readonly object _streamLock = new();

    // Routed ExecuteAsync(IAsyncEngine) calls still running, and whether Dispose deferred releasing the pinned buffers
    // and storage leases to the last of them: Dispose cannot wait for one (in a browser that wait would block the
    // event loop the execution needs), so the execution that finishes last releases them. Guarded by _routedLock.
    private readonly object _routedLock = new();
    private int _routedInFlight;
    private bool _releaseDeferred;

    // The latest cross-engine execution of a stitched plan. A cancelled ExecuteAsync returns while its device suffix
    // still drains and reads the shared boundary buffers, so the next execution starts only after it ends; otherwise
    // a retry could rerun the CPU prefix into storage the earlier suffix is still reading. Guarded by _routedLock.
    private Task? _crossEngineTail;

    /// <summary>
    /// Upstream final-output tensor that this plan was last stitched onto,
    /// or <c>null</c> if this plan has never been a stitch target.
    /// <see cref="ThenAsync"/> rebinds this plan's captured input to the
    /// upstream's output, so a second stitch targeting this plan must
    /// either reuse the same upstream tensor (idempotent; fine â€” the
    /// associativity case <c>(A.Then B).Then C</c> vs <c>A.Then(B.Then C)</c>
    /// rebinds every intermediate to the same target) or go through a fresh
    /// compiled plan. Pointing the rebind at a different upstream would
    /// silently rewire any earlier stitched pipeline â€” the bug we're
    /// guarding against.
    /// </summary>
    private Tensor<T>? _lastStitchUpstream;

    /// <summary>
    /// Whether this plan has been disposed. Internal because
    /// <see cref="ThenAsync"/>'s stitched-plan Execute uses it to detect
    /// a caller who disposed a source plan while the stitched plan is
    /// still alive.
    /// </summary>
    internal bool IsDisposed => _disposed;

    /// <summary>
    /// The output buffer produced by this plan's last step. Internal because
    /// <see cref="ICompiledPlan{T}.ThenAsync"/>'s stitching machinery needs to
    /// route data from this buffer into the next plan's captured input.
    /// </summary>
    internal Tensor<T> FinalOutputBuffer => _finalOutput;

    /// <summary>
    /// The captured-at-trace-time input tensor of this plan (first entry of
    /// <c>_compiledInputTensors</c>). Internal for the same reason as
    /// <see cref="FinalOutputBuffer"/>: stitching needs to rebind the
    /// downstream plan's storage to point at the upstream plan's output.
    /// Null for empty plans (no steps to consume an input). Multi-input
    /// plans â€” when Compile() eventually supports them â€” expose additional
    /// captured tensors through <see cref="SetInputs"/>; stitching remains
    /// a single-input operation since rebinding "the" input is ambiguous
    /// for N>1.
    /// </summary>
    internal Tensor<T>? CompiledInputTensor =>
        _compiledInputTensors.Length > 0 ? _compiledInputTensors[0] : null;

    private CompiledInferencePlan(
        CompiledStep<T>[] steps,
        Tensor<T> finalOutput,
        IEngine engine,
        int[] inputShape,
        Tensor<T>? compiledInputTensor,
        CompiledTrainingPlan<T>.SpecializedForwards? specialized = null,
        CompiledInferencePlan<T>[]? sourcePlans = null,
        Tensor<T>[]? compiledInputTensors = null,
        bool containsCrossEngineSteps = false,
        TensorStorageLeaseSet? storageLeases = null)
    {
        _steps = steps;
        _finalOutput = finalOutput;
        _engine = engine;
        _compiledInputShape = (int[])inputShape.Clone();
        _containsCrossEngineSteps = containsCrossEngineSteps;
        _compiledInputTensors = compiledInputTensors is not null
            ? (Tensor<T>[])compiledInputTensors.Clone()
            : compiledInputTensor is null
            ? Array.Empty<Tensor<T>>()
            : new[] { compiledInputTensor };
        _sourcePlans = sourcePlans ?? Array.Empty<CompiledInferencePlan<T>>();
        _storageLeases = storageLeases;
        _specialized = specialized;
        if (specialized is not null) specialized.Rebuilt = RefreshStorageLeasesAfterRebind;
        foreach (var step in steps) CompiledStep<T>.MarkRewrittenEveryExecution(step.OutputBuffer);
    }

    /// <summary>Number of compiled steps.</summary>
    public int StepCount => _steps.Length;

    /// <summary>Checks whether this plan was compiled for the given input shape.</summary>
    public bool IsValid(int[] inputShape)
    {
        if (inputShape.Length != _compiledInputShape.Length) return false;
        for (int i = 0; i < inputShape.Length; i++)
            if (inputShape[i] != _compiledInputShape[i]) return false;
        return true;
    }

    /// <inheritdoc/>
    public Task SaveAsync(Stream stream, CancellationToken cancellationToken = default)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));
        cancellationToken.ThrowIfCancellationRequested();

        InferencePlanWriter.Write(
            stream, _steps, _finalOutput, _compiledInputShape, _compiledInputTensors);
        return Task.CompletedTask;
    }

    /// <summary>
    /// Saves the plan with every tensor in <paramref name="externals"/> written as a reference to its index rather than
    /// its data. Loading it (InferencePlanReader with the same list) binds those tensors to the caller's, so a saved plan
    /// runs on live weights and stores none of them.
    /// </summary>
    internal void Save(Stream stream, IReadOnlyList<Tensor<T>?> externals)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));
        InferencePlanWriter.Write(stream, _steps, _finalOutput, _compiledInputShape, _compiledInputTensors, externals);
    }

    /// <inheritdoc/>
    public bool IsCompatibleWith(PlanCompatibilityInfo info)
    {
        return info.GetIncompatibilityReason<T>() is null;
    }

    /// <summary>
    /// Internal factory for the deserialization path â€” constructs a plan from
    /// pre-built steps without running the compiler or optimization passes.
    /// The steps' closures were reconstructed by the op registry; the tensor
    /// buffers were reconstituted from the tensor table. This is the "zero
    /// warmup" entry point: load from disk â†’ ready to Execute() immediately.
    /// </summary>
    internal static CompiledInferencePlan<T> CreateFromDeserialized(
        CompiledStep<T>[] steps,
        Tensor<T> finalOutput,
        IEngine engine,
        int[] inputShape,
        Tensor<T>[] compiledInputTensors)
    {
        // Run TryBuildSpecializedForward on the deserialized steps so the
        // loaded plan uses the same SIMD-tuned kernels as the original.
        // Without this, the loaded plan's generic engine-method closures
        // produce slightly different floating-point results due to
        // accumulation-order differences (6th decimal place on MatMul).
        // Graph-level optimization passes are NOT re-run â€” the saved plan
        // was already optimized before serialization.
        //
        // Carry the same mutable-B guard the freshly-compiled path uses
        // (Compile() at line 1049). Without this, a saved/reloaded plan
        // whose mutable input is `step.Inputs[1]` (i.e. the second matmul
        // operand) silently regresses to stale-packed-B after SetInputs(),
        // undoing the correctness fix this PR ships.
        var specializedForwards = new CompiledTrainingPlan<T>.SpecializedForwards();
        TensorStorageLeaseSet? storageLeases = null;
        try
        {
            var specialized = new CompiledStep<T>[steps.Length];
            var producedStorages = ProducedStorages(steps);
            for (int i = 0; i < steps.Length; i++)
            {
                var step = steps[i];
                bool allowCachedB = !IsMutableSecondMatMulInput(step, compiledInputTensors, producedStorages);
                var spec = specializedForwards.TryBuild(step, allowCachedB);
                if (spec != null)
                {
                    var output = step.OutputBuffer;
                    specialized[i] = new CompiledStep<T>(
                        step.OpName,
                        (eng, o) => spec(eng),
                        output,
                        step.Inputs,
                        step.BackwardFn,
                        step.SavedState);
                }
                else
                {
                    specialized[i] = step;
                }
            }

            // Clear LazySource on output tensors (same as Compile does).
            foreach (var step in specialized)
                step.OutputBuffer.LazySource = null;

            storageLeases = CaptureStorageLeases(specialized, finalOutput, compiledInputTensors);
            var plan = new CompiledInferencePlan<T>(
                specialized, finalOutput, engine, inputShape,
                specialized: specializedForwards,
                compiledInputTensor: compiledInputTensors.Length > 0 ? compiledInputTensors[0] : null,
                compiledInputTensors: compiledInputTensors,
                storageLeases: storageLeases);
            storageLeases = null;
            return plan;
        }
        catch
        {
            storageLeases?.Dispose();
            specializedForwards.Dispose();
            throw;
        }
    }

    // â”€â”€ Internal accessors for serialization â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    // Note: CompiledInputTensor is already defined above for ThenAsync stitching.
    internal CompiledStep<T>[] Steps => _steps;

    // The steps as the graph recorded them, before the CPU fusion passes (ConvBn folding, pointwise and attention
    // fusion, batched GEMM, constant folding) replaced some of them with fused kernels whose saved state no longer
    // names the original operations. Exporters (AiDotNet.Tensors.Onnx's OnnxExporter) read these: every step is one
    // recorded engine operation with its own inputs and saved state. Null when the plan was built without them
    // (deserialized or stitched plans), in which case the executed steps are the only record.
    private CompiledStep<T>[]? _exportSteps;

    /// <summary>The per-operation steps an exporter translates; see <see cref="_exportSteps"/>.</summary>
    internal CompiledStep<T>[] ExportSteps => _exportSteps ?? _steps;

    /// <summary>Every tensor the plan was traced against as a per-call input, in slot order.</summary>
    internal Tensor<T>[] CompiledInputTensors => _compiledInputTensors;
    internal int[] CompiledInputShape => (int[])_compiledInputShape.Clone();

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Implementation: we rebind <paramref name="next"/>'s captured input
    /// tensor to share backing storage with <c>this.FinalOutputBuffer</c>
    /// (via <see cref="TensorBase{T}.RebindStorageFrom"/>), then splice the
    /// two plans' step arrays into one flat array â€”
    /// <c>[this.steps, next.steps]</c>. No boundary step. The upstream plan's
    /// last step writes into the same <see cref="Vector{T}"/> the downstream
    /// plan's first step reads from, so data flows through without any
    /// per-execute copy. Satisfies the issue's "same object reference,
    /// no copy" semantic to the strongest degree possible given the existing
    /// Tensor contract (Tensor OBJECT identity is not restored â€” the source
    /// and target Tensor instances stay distinct â€” but they share a single
    /// backing Vector and TensorStorage after rebind).
    /// </para>
    /// <para>
    /// <b>Side effect on <paramref name="next"/>:</b> after this call,
    /// <paramref name="next"/>'s captured input tensor is aliased to
    /// <c>this.FinalOutputBuffer</c>. Running <paramref name="next"/>
    /// standalone afterwards will read data produced by <c>this</c>'s last
    /// execution, not whatever the caller might write into
    /// <paramref name="next"/>'s input slot. The documented contract is:
    /// once you stitch a plan into a pipeline, prefer to drive it through
    /// the stitched plan's <see cref="Execute"/>.
    /// </para>
    /// </remarks>
    /// <inheritdoc/>
    public ICompiledPlan<T> Stitch(ICompiledPlan<T> next)
    {
#pragma warning disable CS0618 // Stitch IS the new name; the obsolete forwarding is intentional.
        return ThenAsync(next);
#pragma warning restore CS0618
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> ExecuteAsync(CancellationToken cancellationToken = default)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));

        cancellationToken.ThrowIfCancellationRequested();
        bool cpu = IsCpuEngine(_engine);
        if (cpu && _sourcePlans.Length == 0) return new ValueTask<Tensor<T>>(ExecuteCpuSteps());

        ValueTask<Tensor<T>> work;
        if (_containsCrossEngineSteps)
        {
            Task? predecessor;
            var finished = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            lock (_routedLock)
            {
                if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));
                _routedInFlight++;
                predecessor = _crossEngineTail is { IsCompleted: false } pending ? pending : null;
                _crossEngineTail = finished.Task;
            }
            work = ExecuteCrossEngineAsync(predecessor, cpu, cancellationToken, finished);
        }
        else
        {
            AcquireRoutedLease();
            work = ExecuteStepsAsync(null, cpu, cancellationToken);
        }
        if (work.IsCompleted || !cancellationToken.CanBeCanceled) return work;
        return new ValueTask<Tensor<T>>(ObserveStreamAsync(work.AsTask(), cancellationToken));
    }

    private async ValueTask<Tensor<T>> ExecuteCrossEngineAsync(Task? predecessor, bool cpu,
        CancellationToken cancellationToken, TaskCompletionSource<bool> finished)
    {
        try
        {
            return await ExecuteStepsAsync(null, cpu, cancellationToken, predecessor).ConfigureAwait(false);
        }
        finally
        {
            finished.TrySetResult(true);
        }
    }

    // A synchronous execution of a stitched cross-engine plan waits, as ExecuteAsync does, for an earlier execution
    // whose caller stopped observing it on cancellation but whose device suffix still reads the shared buffers.
    private void WaitForCrossEngineTail()
    {
        Task? pending;
        lock (_routedLock) pending = _crossEngineTail;
        if (pending is null || pending.IsCompleted) return;
        // In a browser the earlier execution's device suffix completes on the page's event loop, the thread this call
        // would block, so waiting here never returns: refuse instead of hanging the page.
        if (DirectGpu.BrowserPlatform.IsBrowser)
            throw new InvalidOperationException(
                "An earlier cancelled execution of this stitched plan is still draining its device work. " +
                "In a browser a synchronous Execute cannot wait for it; use ExecuteAsync.");
        // The tail never faults: it completes when the earlier execution has released the shared buffers.
        ((IAsyncResult)pending).AsyncWaitHandle.WaitOne();
    }

    private Tensor<T> ExecuteCpuSteps()
    {
        using var recordingSuspension = GraphMode.SuspendRecording();
        foreach (var step in _steps) step.Execute(_engine, step.OutputBuffer);
        return _finalOutput;
    }

    /// <summary>
    /// Runs the plan with every step that is one plain engine operation awaited on <paramref name="asyncEngine"/>, so a
    /// device that completes work through an event loop (WebGPU in a browser) is never waited on synchronously (#1811).
    /// </summary>
    /// <remarks>
    /// <para>
    /// A step routed to <paramref name="asyncEngine"/> (elementwise arithmetic, the unary activations, transpose and
    /// matrix product with their async twins on <see cref="IAsyncEngine"/>) is awaited and its result written into the
    /// step's buffer. Every other step (fused, parameterized, in place) runs through the engine the plan was compiled
    /// with, which in a browser is the CPU engine. The result is the same tensor <see cref="Execute"/> returns.
    /// </para>
    /// <para>
    /// A plan compiled for a GPU engine keeps its device-resident buffers and runs as
    /// <see cref="ExecuteAsync(CancellationToken)"/> does: each step is submitted to the stream in turn, not replayed from
    /// a captured graph. A CPU <paramref name="asyncEngine"/> gains nothing from routing and runs the plan's own steps,
    /// so the result is <see cref="Execute"/>'s bit for bit. A device engine's kernels round as the device does (WebGPU
    /// float transcendentals and GEMM accumulation differ from the CPU's in the last bits). Calls to one plan must not
    /// overlap.
    /// </para>
    /// </remarks>
    /// <param name="asyncEngine">The engine that runs the routed steps.</param>
    /// <param name="cancellationToken">Checked before each step; a step already started runs to completion.</param>
    public ValueTask<Tensor<T>> ExecuteAsync(IAsyncEngine asyncEngine, CancellationToken cancellationToken = default)
    {
        if (asyncEngine is null) throw new ArgumentNullException(nameof(asyncEngine));
        // A CPU async engine computes on the calling thread, as the plan's own steps do: run those steps, so the result
        // is Execute()'s bit for bit. Routing a step to the eager CPU operation instead could round differently (the
        // plan's matrix-product step is TensorMatMulInto, whose kernel choice differs from TensorMatMul's on .NET
        // Framework). A GPU plan submits its existing steps to the stream.
        if (_containsCrossEngineSteps || !IsCpuEngine(_engine) || (asyncEngine is IEngine syncTwin && IsCpuEngine(syncTwin)))
            return ExecuteAsync(cancellationToken);

        cancellationToken.ThrowIfCancellationRequested();
        AcquireRoutedLease();
        return ExecuteStepsAsync(asyncEngine, false, cancellationToken);
    }

    private void AcquireRoutedLease()
    {
        lock (_routedLock)
        {
            if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));
            _routedInFlight++;
        }
    }

    private void ReleaseRoutedLease()
    {
        bool release;
        lock (_routedLock)
        {
            release = --_routedInFlight == 0 && _releaseDeferred;
            if (release) _releaseDeferred = false;
        }
        if (release) BestEffortTeardown(ReleaseResources, "release deferred inference resources");
    }

    private async ValueTask<Tensor<T>> ExecuteStepsAsync(IAsyncEngine? asyncEngine, bool cpu, CancellationToken cancellationToken,
        Task? predecessor = null)
    {
        int held = 0;
        try
        {
            if (predecessor is not null)
            {
                // Completes (never faults) once the earlier execution has released the shared buffers.
                await predecessor.ConfigureAwait(false);
                cancellationToken.ThrowIfCancellationRequested();
            }
            for (; held < _sourcePlans.Length; held++) _sourcePlans[held].AcquireRoutedLease();
            if (asyncEngine != null)
                return await ExecuteRoutedStepsAsync(asyncEngine, cancellationToken).ConfigureAwait(false);
            if (_containsCrossEngineSteps)
            {
                // Each leaf owns the stream its steps actually submit to. Drain it before the
                // next engine consumes its output, keeping every source lease through the last drain.
                foreach (var source in _sourcePlans)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (Volatile.Read(ref _disposed) || Volatile.Read(ref source._disposed))
                        throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));
                    if (IsCpuEngine(source._engine)) source.ExecuteCpuSteps();
                    else await source.ExecuteAsyncStreamed().ConfigureAwait(false);
                }
                return _finalOutput;
            }
            if (cpu) return ExecuteCpuSteps();
            return await ExecuteAsyncStreamed().ConfigureAwait(false);
        }
        finally
        {
            while (held > 0) _sourcePlans[--held].ReleaseRoutedLease();
            ReleaseRoutedLease();
        }
    }

    private async ValueTask<Tensor<T>> ExecuteRoutedStepsAsync(IAsyncEngine asyncEngine, CancellationToken cancellationToken)
    {
        var steps = _steps;
        for (int i = 0; i < steps.Length; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            // No step starts once Dispose has begun; the buffers stay valid until this execution ends.
            if (Volatile.Read(ref _disposed)) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));
            foreach (var source in _sourcePlans)
                if (Volatile.Read(ref source._disposed))
                    throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>), "A stitched source was disposed.");
            var step = steps[i];
            // Recording is suspended around each synchronous part only: the suspension is thread-local, and the
            // continuation after an await may run on another thread.
            ValueTask<Tensor<T>>? routed;
            using (GraphMode.SuspendRecording())
                routed = AsyncStepRouting.TryStart(asyncEngine, step, cancellationToken);
            if (routed is { } pending)
            {
                var result = await pending.ConfigureAwait(false);
                if (AsyncStepRouting.TryWrite(result, step.OutputBuffer)) continue;
            }
            using (GraphMode.SuspendRecording())
                step.Execute(_engine, step.OutputBuffer);
        }
        return _finalOutput;
    }

    private async ValueTask<Tensor<T>> ExecuteAsyncStreamed()
    {
        var stream = GetOrCreateStream();
        try
        {
            using var suspension = GraphMode.SuspendRecording();
            foreach (var step in _steps) stream.Submit(step, _engine);
        }
        catch (Exception submissionError)
        {
            // A failed submission can leave earlier steps in flight. Preserve both faults if the drain fails too.
            try
            {
                await stream.SyncAsync(CancellationToken.None).ConfigureAwait(false);
            }
            catch (Exception drainError)
            {
                throw new AggregateException(submissionError, drainError);
            }
            throw;
        }
        await stream.SyncAsync(CancellationToken.None).ConfigureAwait(false);
        return _finalOutput;
    }

    private static async Task<Tensor<T>> ObserveStreamAsync(Task<Tensor<T>> work, CancellationToken token)
    {
        var cancelled = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var registration = token.Register(() => cancelled.TrySetResult(true));
        if (await Task.WhenAny(work, cancelled.Task).ConfigureAwait(false) != work)
        {
            _ = work.ContinueWith(t =>
                {
                    if (t.Exception is { } fault) TraceGraphTeardownFailure("drain cancelled inference", fault);
                },
                CancellationToken.None, TaskContinuationOptions.OnlyOnFaulted | TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
            token.ThrowIfCancellationRequested();
        }
        return await work.ConfigureAwait(false);
    }

    /// <summary>
    /// Whether the engine runs steps on CPU (no native device backend
    /// to overlap host work with). When true, <see cref="ExecuteAsync"/>
    /// and <see cref="ChainAsync(ICompiledPlan{T}, int, CancellationToken)"/>
    /// take a fast path that inlines the steps on the calling thread â€”
    /// going through the Channel-backed worker is pure overhead when
    /// there's no opportunity for host/device overlap.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Capability-based: an engine counts as CPU if it doesn't expose a
    /// usable DirectGPU backend AND doesn't claim GPU support. This
    /// catches both the canonical <c>CpuEngine</c> ("CPU Engine") AND
    /// CPU-fallback variants like
    /// <c>DirectGpuTensorEngine</c> when GPU initialization fails â€” that
    /// path reports <c>"CPU Engine (DirectGpu unavailable)"</c> from
    /// its Name and would have missed an exact-name match. Reviewer
    /// feedback on PR #298 (review-comment 7tW0).
    /// </para>
    /// </remarks>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool IsCpuEngine(IEngine engine)
    {
        // Two-pronged check: SupportsGpu must be false (so DirectGpuEngine
        // and similar that claim GPU don't take this fast path) AND the
        // DirectGpu surface must not expose a live backend (catches
        // engines that report SupportsGpu=true but whose initialization
        // failed, leaving them in a CPU-fallback state). When both are
        // false the engine is provably CPU-bound and inlining the step
        // loop on the calling thread is strictly better than queueing
        // through a Channel-backed worker.
        if (engine.SupportsGpu) return false;
        var directGpu = engine.DirectGpu;
        if (directGpu is not null && directGpu.IsAvailable) return false;
        return true;
    }

    /// <summary>
    /// Lazy-initializes <see cref="_cachedStream"/> on first async call
    /// and returns it on every subsequent call. Double-checked locking
    /// keeps construction cost off the hot path. Disposal is centralized
    /// in <see cref="Dispose"/> â€” the plan owns the stream's lifetime.
    /// </summary>
    private IExecutionStream<T> GetOrCreateStream()
    {
        var existing = Volatile.Read(ref _cachedStream);
        if (existing is not null) return existing;
        lock (_streamLock)
        {
            existing = _cachedStream;
            if (existing is not null) return existing;
            _cachedStream = ExecutionStreamFactory.CreateForEngine<T>(_engine);
            return _cachedStream;
        }
    }

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> ChainAsync(
        ICompiledPlan<T> next,
        CancellationToken cancellationToken = default)
        => ChainAsync(next, nextInputSlot: 0, cancellationToken);

    /// <inheritdoc/>
    public ValueTask<Tensor<T>> ChainAsync(
        ICompiledPlan<T> next,
        int nextInputSlot,
        CancellationToken cancellationToken = default)
    {
        if (next is null) throw new ArgumentNullException(nameof(next));
        if (next is not CompiledInferencePlan<T> nextPlan)
            throw new NotSupportedException(
                $"{nameof(ChainAsync)} requires the next plan to be a built-in " +
                $"CompiledInferencePlan<T>. Got {next.GetType().FullName}.");

        if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>),
            "Cannot chain from a disposed plan.");
        if (nextPlan._disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>),
            "Cannot chain into a disposed plan.");

        if (_steps.Length == 0)
            throw new ArgumentException(
                "Cannot chain from an empty plan (no steps to feed into next).", nameof(next));
        if (nextPlan._steps.Length == 0)
            throw new ArgumentException(
                "Cannot chain into an empty plan (no steps to consume the upstream output).", nameof(next));

        // Slot validation. The single-input case (overload above) passes
        // slot=0; the multi-input case (text-encoder â†’ cross-attention)
        // passes the explicit slot the caller wants to feed.
        if (nextPlan._compiledInputTensors.Length == 0)
            throw new ArgumentException(
                "Next plan has no captured input tensors â€” it cannot be chained onto.", nameof(next));
        if ((uint)nextInputSlot >= (uint)nextPlan._compiledInputTensors.Length)
            throw new ArgumentOutOfRangeException(
                nameof(nextInputSlot), nextInputSlot,
                $"Slot must be in [0, {nextPlan._compiledInputTensors.Length}); next plan has " +
                $"{nextPlan._compiledInputTensors.Length} captured input(s).");

        var nextPlanInput = nextPlan._compiledInputTensors[nextInputSlot];

        // Same shape-equality check Stitch performs â€” fail at chain time,
        // not partway through the stream.
        var thisOut = _finalOutput._shape;
        var nextIn = nextPlanInput._shape;
        if (thisOut.Length != nextIn.Length || !ShapesEqual(thisOut, nextIn))
            throw new ArgumentException(
                $"Cannot chain: this plan's output shape [{string.Join(", ", thisOut)}] " +
                $"does not match next plan's input slot {nextInputSlot} shape [{string.Join(", ", nextIn)}]. " +
                "Chaining requires shape-equal boundary tensors.",
                nameof(next));

        // Cancellation check happens BEFORE any persistent state
        // mutation. If the caller already canceled the token, we throw
        // OperationCanceledException without rewiring next-plan's input
        // storage â€” keeping cancellation side-effect-free as a contract.
        // Previously the rebind ran first, so a canceled ChainAsync
        // call still permanently aliased the boundary tensor; subsequent
        // standalone next.Execute calls would then silently read this
        // plan's stale output instead of the caller-provided input.
        cancellationToken.ThrowIfCancellationRequested();

        // Boundary rebind â€” zero-byte handoff of the intermediate buffer
        // (criterion #6 of issue #296). The rebind is persistent (same
        // semantics as Stitch) so subsequent ChainAsync / Execute calls
        // on `next` keep reading from this plan's output. Idempotent
        // re-chain to the same upstream is allowed; pointing at a
        // different upstream is rejected to prevent silent rewiring.
        if (nextPlan._lastStitchUpstream is not null &&
            !ReferenceEquals(nextPlan._lastStitchUpstream, _finalOutput))
        {
            throw new InvalidOperationException(
                "This plan has already been chained/stitched onto a different upstream. " +
                "Reusing it with a new upstream would rebind its input storage and " +
                "silently invalidate the earlier pipeline.");
        }
        if (!nextPlanInput.SharesStorageWith(_finalOutput))
        {
            nextPlanInput.RebindStorageFrom(_finalOutput);
            nextPlan.RefreshStorageLeasesAfterRebind();
        }
        nextPlan._lastStitchUpstream = _finalOutput;

        // CPU fast path â€” same rationale as ExecuteAsync. Inline both
        // plans' steps on the calling thread, no Channel queueing.
        // Closes the gap between ChainAsync and the existing
        // Stitch+Execute path on CPU.
        bool crossEngine = !ReferenceEquals(_engine, nextPlan._engine);
        if (IsCpuEngine(_engine) && IsCpuEngine(nextPlan._engine))
        {
            using var recordingSuspension = GraphMode.SuspendRecording();
            var thisSteps = _steps;
            for (int i = 0; i < thisSteps.Length; i++)
                thisSteps[i].Execute(_engine, thisSteps[i].OutputBuffer);

            var nextSteps2 = nextPlan._steps;
            var nextEngine2 = nextPlan._engine;
            for (int i = 0; i < nextSteps2.Length; i++)
            {
                var step = nextSteps2[i];
                step.Execute(crossEngine ? nextEngine2 : _engine, step.OutputBuffer);
            }
            return new ValueTask<Tensor<T>>(nextPlan._finalOutput);
        }

        return ChainAsyncStreamed(nextPlan, crossEngine, cancellationToken);
    }

    private async ValueTask<Tensor<T>> ChainAsyncStreamed(
        CompiledInferencePlan<T> nextPlan, bool crossEngine, CancellationToken cancellationToken)
    {
        // GPU/streaming path. Reuse the upstream plan's cached stream â€”
        // same one ExecuteAsync uses, so the worker thread is amortized
        // across every async call. A single stream preserves FIFO ordering
        // (next's first step starts only after this plan's last step
        // completes); on GPU it gives the driver full latitude to overlap
        // the queued kernels however the hardware allows.
        var stream = GetOrCreateStream();
        var thisSteps = _steps;
        using (GraphMode.SuspendRecording())
        {
            for (int i = 0; i < thisSteps.Length; i++)
                stream.Submit(thisSteps[i], _engine);
        }

        var nextSteps = nextPlan._steps;
        var nextEngine = nextPlan._engine;

        if (crossEngine)
        {
            // Cross-engine GPU chain: the upstream stream only sees the
            // engine it was created against. If we keep submitting next's
            // steps to the upstream stream while running them on a
            // DIFFERENT GPU engine, those kernels enqueue on a stream the
            // upstream backend doesn't know about â€” so SyncAsync on the
            // upstream stream returns BEFORE next's kernels finish, and
            // ChainAsync's await would resume against a still-pending
            // GPU output. Sync the upstream first to flush this plan's
        // work, then run next's steps on its OWN cached stream and
            // sync that one. On CPU this is the same fast-path the
            // single-engine case takes (just with two streams instead
            // of one); on GPU it's correctness, not just perf.
            // Closes review-comment #298.8R6W.
            await stream.SyncAsync(cancellationToken).ConfigureAwait(false);

            var nextStream = nextPlan.GetOrCreateStream();
            using (GraphMode.SuspendRecording())
            {
                for (int i = 0; i < nextSteps.Length; i++)
                    nextStream.Submit(nextSteps[i], nextEngine);
            }
            await nextStream.SyncAsync(cancellationToken).ConfigureAwait(false);
            return nextPlan._finalOutput;
        }

        // Same-engine fast path: queue everything on the upstream
        // stream and sync once.
        using (GraphMode.SuspendRecording())
        {
            for (int i = 0; i < nextSteps.Length; i++)
                stream.Submit(nextSteps[i], _engine);
        }

        await stream.SyncAsync(cancellationToken).ConfigureAwait(false);
        return nextPlan._finalOutput;
    }

    public ICompiledPlan<T> ThenAsync(ICompiledPlan<T> next)
    {
        if (next is null) throw new ArgumentNullException(nameof(next));

        // Stitching needs to splice each plan's step array â€” that's a
        // concrete-type concern, not interface-level. Reject foreign
        // implementations cleanly rather than guessing.
        if (next is not CompiledInferencePlan<T> nextPlan)
            throw new NotSupportedException(
                $"{nameof(ThenAsync)} requires the next plan to be a built-in CompiledInferencePlan<T>. " +
                $"Got {next.GetType().FullName}. Third-party implementers can opt in by " +
                "providing their own concrete-type stitcher.");

        // Both sources must still be alive; stitching a disposed plan would
        // splice references to freed GCHandles.
        if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>),
            "Cannot stitch from a disposed plan.");
        if (nextPlan._disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>),
            "Cannot stitch onto a disposed plan.");

        if (_steps.Length == 0)
            throw new ArgumentException(
                "Cannot stitch from an empty plan (no steps to feed into next).", nameof(next));
        if (nextPlan._steps.Length == 0)
            throw new ArgumentException(
                "Cannot stitch into an empty plan (no steps to consume the upstream output).", nameof(next));
        // Stitching is a single-input operation; multi-input downstream plans
        // would need to pick which input to rebind and that's ambiguous. Today
        // Compile() only produces 1-input plans so the first clause always
        // holds, but the explicit length check keeps the contract honest when
        // multi-input Compile lands later.
        if (nextPlan._compiledInputTensors.Length == 0)
            throw new ArgumentException(
                "Next plan has no captured input tensor â€” it cannot be stitched onto.", nameof(next));
        if (nextPlan._compiledInputTensors.Length > 1)
            throw new NotSupportedException(
                "ThenAsync stitching is only supported for single-input plans. " +
                $"Next plan has {nextPlan._compiledInputTensors.Length} captured inputs.");
        var nextPlanInput = nextPlan._compiledInputTensors[0];

        // Reject fan-out reuse from a DIFFERENT upstream. Stitching rebinds
        // nextPlan's input storage to this plan's output; calling Then again
        // on the same nextPlan from a different upstream would silently
        // rewire any earlier stitched pipeline because nextPlan is shared by
        // reference. Idempotent re-stitch to the same upstream is allowed â€”
        // the associativity case (A.Then B).Then C vs A.Then(B.Then C) ends
        // up rebinding every intermediate to the same target tensor.
        if (nextPlan._lastStitchUpstream is not null &&
            !ReferenceEquals(nextPlan._lastStitchUpstream, _finalOutput))
        {
            throw new InvalidOperationException(
                "This plan has already been stitched onto a different upstream. " +
                "Reusing it as a stitch target with a new upstream would rebind " +
                "its input storage and silently invalidate the earlier pipeline. " +
                "Recompile the downstream plan to get a fresh instance for each " +
                "distinct upstream.");
        }

        // Validate at stitch time, not at execute time, per acceptance
        // criterion #3. Compare _shape arrays element-wise so the error
        // message can name the mismatching dim.
        var thisOut  = _finalOutput._shape;
        var nextIn   = nextPlanInput._shape;
        if (thisOut.Length != nextIn.Length || !ShapesEqual(thisOut, nextIn))
            throw new ArgumentException(
                $"Cannot stitch: this plan's output shape [{string.Join(", ", thisOut)}] " +
                $"does not match next plan's input shape [{string.Join(", ", nextIn)}]. " +
                "Stitching requires shape-equal boundary tensors.",
                nameof(next));

        // Rebind nextPlan's captured input to share storage with this plan's
        // final output. After this point, writes to _finalOutput are
        // immediately visible to nextPlan's first step's closure reads â€” no
        // boundary memcpy, no intermediate materialization. RebindStorageFrom
        // validates shape/contiguity/offset-zero and throws descriptively
        // if the invariants don't hold (pre-filtered above, so in practice
        // this is a belt-and-suspenders check).
        if (!nextPlanInput.SharesStorageWith(_finalOutput))
        {
            nextPlanInput.RebindStorageFrom(_finalOutput);
            nextPlan.RefreshStorageLeasesAfterRebind();
        }
        nextPlan._lastStitchUpstream = _finalOutput;

        // Splice: [thisSteps..., nextSteps...]. No boundary step â€” the
        // rebind above is a one-shot stitch-time operation, not a
        // per-execute copy.
        //
        // Cross-engine handling: if the two plans were compiled against
        // different engines (e.g. plan A with CpuEngine, plan B with
        // DirectGpuEngine), running B's steps with A's engine produces
        // wrong results â€” each op is dispatched to the wrong kernel set.
        // The previous implementation handed the stitched plan's single
        // _engine to every step's Execute, so cross-engine stitches silently
        // computed garbage. Wrap each of nextPlan's steps in a shim that
        // substitutes its original engine. Plan A's steps keep their
        // engine binding via the outer loop.
        var combined = new CompiledStep<T>[_steps.Length + nextPlan._steps.Length];
        Array.Copy(_steps, 0, combined, 0, _steps.Length);
        bool crossEngine = !ReferenceEquals(_engine, nextPlan._engine);
        if (crossEngine)
        {
            Trace.WriteLine(
                $"[CompiledInferencePlan] Stitching across engines: " +
                $"{_engine.GetType().Name} â†’ {nextPlan._engine.GetType().Name}. " +
                "Next plan's steps will run against their original engine; " +
                "the boundary tensor is aliased via RebindStorageFrom, so the " +
                "device-transfer cost is paid by the first cross-engine read.");
            var nextEngine = nextPlan._engine;
            for (int i = 0; i < nextPlan._steps.Length; i++)
            {
                var original = nextPlan._steps[i];
                var originalExecute = original.Execute;
                // The outer loop passes _engine (plan A's) to this delegate;
                // we ignore it and route to nextEngine (plan B's original).
                Action<IEngine, Tensor<T>> rewrapped = (_, output) => originalExecute(nextEngine, output);
                combined[_steps.Length + i] = new CompiledStep<T>(
                    original.OpName,
                    rewrapped,
                    original.OutputBuffer,
                    original.Inputs,
                    original.BackwardFn,
                    original.SavedState);
            }
        }
        else
        {
            Array.Copy(nextPlan._steps, 0, combined, _steps.Length, nextPlan._steps.Length);
        }

        // The stitched plan inherits this plan's input shape (callers re-use
        // their existing IsValid checks) but reports next plan's final
        // output as its result. Pinned handles stay with the originals â€”
        // the stitched plan owns no new pins, so its Dispose is a no-op
        // for handles. The sourcePlans array holds strong references to
        // every LEAF plan (not just the immediate operands): if this or
        // nextPlan is itself a previously-stitched result, we flatten its
        // leaves into the new array so the Execute disposed-source check
        // sees every backing plan. Without this, A.Then(B).Then(C) would
        // store only [stitchedAB, C] and disposing A silently leaves the
        // outer pipeline running against freed GCHandles.
        var leftSources = _sourcePlans.Length == 0
            ? new[] { this }
            : _sourcePlans;
        var rightSources = nextPlan._sourcePlans.Length == 0
            ? new[] { nextPlan }
            : nextPlan._sourcePlans;
        var stitchedSources = new CompiledInferencePlan<T>[leftSources.Length + rightSources.Length];
        Array.Copy(leftSources, 0, stitchedSources, 0, leftSources.Length);
        Array.Copy(rightSources, 0, stitchedSources, leftSources.Length, rightSources.Length);

        return new CompiledInferencePlan<T>(
            steps: combined,
            finalOutput: nextPlan._finalOutput,
            engine: _engine,
            inputShape: (int[])_compiledInputShape.Clone(),
            compiledInputTensor: _compiledInputTensors.Length > 0 ? _compiledInputTensors[0] : null,
            specialized: null,
            sourcePlans: stitchedSources,
            // A stitched plan contains cross-engine steps if THIS stitch crosses engines or either operand
            // already did â€” so graph capture stays disabled for the whole chain, not just the first hop.
            containsCrossEngineSteps: crossEngine || _containsCrossEngineSteps || nextPlan._containsCrossEngineSteps)
        {
            _containsStitchedState = _containsStitchedState || nextPlan._containsStitchedState
                || _stateTensors.Length != 0 || nextPlan._stateTensors.Length != 0,
            _graphCaptureDisabled = _graphCaptureDisabled || nextPlan._graphCaptureDisabled
        };
    }

    private static bool ShapesEqual(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
            if (a[i] != b[i]) return false;
        return true;
    }

    /// <summary>
    /// Executes the compiled plan. Runs each step's delegate in order.
    /// All buffers are pre-allocated - zero allocation during execution.
    /// Throws ObjectDisposedException if the plan has been disposed
    /// OR if any stitched source plan has been disposed (stitched plans
    /// share step references with their sources; running over a disposed
    /// source's freed GCHandles would be undefined behaviour).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Tensor<T> Execute()
    {
        if (_containsCrossEngineSteps) WaitForCrossEngineTail();
        // The plan drives the engine's backend directly (graph capture and replay): lease it so a concurrent Dispose
        // waits.
        using var __gpuOp = (_engine.As<DirectGpuTensorEngine>())?.EnterGpuOp() ?? default;
        if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));
        using var recordingSuspension = GraphMode.SuspendRecording();

        // Stitched-plan guard: the steps array holds references into each
        // source plan's pre-allocated buffers. If the caller disposed A or
        // B while the stitched plan is still alive, their pinned GCHandles
        // are freed and running over them silently corrupts memory. Raise
        // a clean error instead. Iteration is zero-cost for the common
        // non-stitched case because _sourcePlans is the sentinel empty array.
        for (int i = 0; i < _sourcePlans.Length; i++)
        {
            if (_sourcePlans[i]._disposed)
                throw new ObjectDisposedException(
                    nameof(CompiledInferencePlan<T>),
                    $"Stitched plan's source at index {i} has been disposed. " +
                    "The caller must keep all plans passed to ThenAsync alive " +
                    "for the lifetime of the stitched result.");
        }

        var steps = _steps;
        var engine = _engine;

        if (InferenceCudaGraphEnabled && CompiledTrainingDiagnostics.TraceInferenceGraph)
        {
            try
            {
                File.AppendAllText(Path.Combine(Path.GetTempPath(), "aidotnet_infgraph_diag.txt"),
                    $"Execute: enabled={InferenceCudaGraphEnabled} disabled={_graphCaptureDisabled} backendOk={GraphBackendOrNull() is not null} warmup={_graphWarmupCalls} hasGraph={_graphExec != IntPtr.Zero} steps={steps.Length} engine={_engine.GetType().Name}\n");
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Security.SecurityException)
            {
                TraceGraphTeardownFailure("write the inference graph diagnostic", ex);
            }
        }

        if (InferenceCudaGraphEnabled && !_graphCaptureDisabled && GraphBackendOrNull() is { } cb)
        {
            // REPLAY: refresh the input buffer contents in place (stable pointers) â€” the caller's
            // SetInputs already copied this call's data into the captured input tensor's host array â€”
            // then run the whole forward as one cuGraphLaunch.
            if (_graphExec != IntPtr.Zero)
            {
                bool replayed = false;
                bool stateLaunchAttempted = false;
                bool leafRewritten = ReadLeafRewritten();
                // A graph that recorded TF32 GEMMs keeps running them: once the policy is strict FP32 (AllowTF32 turned
                // off, or determinism on) it is dropped and the steps are captured again as they now run.
                bool mathPolicyRetired = !leafRewritten
                    && Engines.DirectGpu.CUDA.CudaBackend.GraphRunsRetiredTf32(cb, _graphExec);
                bool recapture = leafRewritten || mathPolicyRetired;
                InvalidOperationException? replayError = null;
                if (!recapture)
                {
                    try
                    {
                        // A state, cache or position the caller changed since the last launch (a reset between sequences,
                        // by an engine op or a host write) goes into the buffer the graph reads before it runs.
                        RefreshWrittenTargets(cb);
                        RefreshInferenceInputsInPlace(cb);
                        stateLaunchAttempted = _writtenTargets.Length != 0;
                        cb.LaunchCapturedGraph(_graphExec);
                        RearmStates();
                        RecordReadLeafVersions();
                        replayed = RefreshFinalOutputFromResident(); // fresh DtoH into _finalOutput's host storage
                    }
                    catch (InvalidOperationException ex) { replayError = ex; }
                }
                if (replayed)
                {
                    // A captured cache append that met a bad position wrote nothing and left a fault record; raised
                    // here as the eager append raises it. The graph stays: the replay itself succeeded.
                    ThrowIfAppendFaulted(cb);
                    return _finalOutput;
                }

                // Fail closed: an input could not be refreshed in place, or the output could not be downloaded
                // â€” discard the captured graph and run this call eagerly so we never serve a result computed
                // from stale device inputs or read from a stale host buffer. The next call captures again; only a
                // replay that keeps failing leaves the plan eager for good.
                // A rewritten leaf is no failure: the graph is dropped the same way, but the plan warms up again and
                // captures the steps as they now run.
                if (leafRewritten)
                    Interlocked.Increment(ref _leafRewriteRecaptures);
                else if (mathPolicyRetired)
                    Interlocked.Increment(ref _mathPolicyRecaptures);
                else if (replayError is not null)
                    TraceGraphTeardownFailure(++_graphReplayFailures >= MaxGraphReplayFailures
                        ? "replay the captured inference graph; this plan now runs eagerly"
                        : "replay the captured inference graph; it is captured again on the next call", replayError);
                else
                    ++_graphReplayFailures;
                if (_graphExec != IntPtr.Zero) { var failedExec = _graphExec; BestEffortTeardown(() => cb.DestroyCapturedGraph(failedExec), "destroy the captured graph after a failed replay"); _graphExec = IntPtr.Zero; }
                _graphBackend = null;
                if (recapture) _graphWarmupCalls = 0;
                else if (_graphReplayFailures >= MaxGraphReplayFailures) _graphCaptureDisabled = true;
                else _graphWarmupCalls = InferenceGraphWarmup - 1;
                if (_graphEngine is { } failedEngine)
                {
                    // The slots go back to the ordinary upload path until the recapture pins them again.
                    if (!stateLaunchAttempted)
                        BestEffortTeardown(() => UnpinInputs(failedEngine), "return the input slots to the upload path after a failed replay");
                    if (_graphEvictionSuspended)
                    {
                        BestEffortTeardown(() => failedEngine.EndGraphLifetime(), "end the graph lifetime after a failed replay");
                        _graphEvictionSuspended = false;
                    }
                }
                _graphEngine = null;
                if (stateLaunchAttempted)
                    throw new InvalidOperationException("State may have advanced. The failed graph replay cannot be repeated eagerly.", replayError);
                for (int i = 0; i < steps.Length; i++)
                    steps[i].Execute(engine, steps[i].OutputBuffer);
                return _finalOutput;
            }

            _graphWarmupCalls++;
            if (_graphWarmupCalls >= InferenceGraphWarmup && _engine.TryGet<DirectGpuTensorEngine>(out var gte))
            {
                // Enter the resident capture path. ResidentStepActive (capture-path depth + eviction
                // suspended) flips the engine's GPU ops to stable resident buffers â€” no host round-trips â€”
                // and BeginInferenceCapture lets the resident in-place ops engage for inference. Eviction
                // stays suspended for the plan's LIFETIME (resumed in Dispose) so the resident intermediate
                // buffers the captured graph references aren't evicted/freed before replay.
                bool stateLaunchAttempted = false;
                try
                {
                    if (!_graphEvictionSuspended) { gte.BeginGraphLifetime(); _graphEvictionSuspended = true; }
                    gte.BeginInferenceCapture();
                    try
                    {
                        using (gte.EnterCompiledCapturePath())
                        {
                            // Pre-residency pass: run the body once under ResidentStepActive so every op
                            // binds its STABLE resident buffer; the capture below then records reads/writes
                            // against those exact addresses. (Sync uploads here are fine â€” not capturing yet.)
                            // Every input slot gets its own persistent device buffer first: the replay refreshes
                            // inputs in place, so each must have a bound address (an input read only through the
                            // engine's transient upload path would otherwise have none).
                            var inputBuffers = new Engines.DirectGpu.IGpuBuffer?[_compiledInputTensors.Length];
                            for (int i = 0; i < inputBuffers.Length; i++)
                                if (_compiledInputTensors[i] is { } input)
                                    inputBuffers[i] = gte.PinInputResident(input);
                            // And every other leaf the steps read (constants, weights): read through the transient
                            // upload path they would be re-uploaded inside the capture.
                            var producedHere = new HashSet<Tensor<T>>(steps.Select(step => step.OutputBuffer),
                                ReferenceEqualityComparer<Tensor<T>>.Instance);
                            // A leaf an in-place step writes (its output is one of its inputs) and no other step
                            // produces: persistent state the plan advances every execution (a static decode cache).
                            var producedOutOfPlace = new HashSet<Tensor<T>>(steps.Where(step => !IsInPlaceStep(step)).Select(step => step.OutputBuffer),
                                ReferenceEqualityComparer<Tensor<T>>.Instance);
                            // Everything an in-place step writes, input slots and states included: the pre-residency pass
                            // below advances each of them, so each is snapshotted around it.
                            var writtenInPlace = steps.Where(IsInPlaceStep).Select(step => step.OutputBuffer)
                                .Where(t => !producedOutOfPlace.Contains(t))
                                .Distinct(ReferenceEqualityComparer<Tensor<T>>.Instance).ToArray();
                            _inPlaceLeaves = writtenInPlace
                                .Where(t => Array.IndexOf(_compiledInputTensors, t) < 0 && Array.IndexOf(_stateTensors, t) < 0)
                                .ToArray();
                            _inPlaceInputs = _compiledInputTensors.Select(input => input is not null && Array.IndexOf(writtenInPlace, input) >= 0).ToArray();
                            _capturedInPlaceBuffers = _inPlaceLeaves.Select(t => gte.PinInputResident(t)
                                ?? throw new InvalidOperationException("A tensor written in place could not be made device-resident.")).ToArray();
                            var readLeaves = steps.SelectMany(step => step.Inputs).Where(leaf => !producedHere.Contains(leaf)
                                    && Array.IndexOf(_compiledInputTensors, leaf) < 0 && Array.IndexOf(_stateTensors, leaf) < 0)
                                .Distinct(ReferenceEqualityComparer<Tensor<T>>.Instance).ToArray();
                            var readLeafBuffers = new Engines.DirectGpu.IGpuBuffer?[readLeaves.Length];
                            for (int i = 0; i < readLeaves.Length; i++)
                                readLeafBuffers[i] = gte.PinLeafResident(readLeaves[i]);
                            // The leaves the graph only reads; one it writes in place is refreshed as a written target.
                            var keep = Enumerable.Range(0, readLeaves.Length)
                                .Where(i => Array.IndexOf(writtenInPlace, readLeaves[i]) < 0).ToArray();
                            _readLeaves = keep.Select(i => readLeaves[i]).ToArray();
                            _readLeafBuffers = keep.Select(i => readLeafBuffers[i]).ToArray();
                            _readLeafVersions = new int[_readLeaves.Length];
                            // Each state too (a host read since the last eager write may have moved its binding):
                            // the capture records its state write into exactly this buffer.
                            var stateBuffers = new Engines.DirectGpu.IGpuBuffer[_stateTensors.Length];
                            for (int i = 0; i < stateBuffers.Length; i++)
                                stateBuffers[i] = gte.PinInputResident(_stateTensors[i])
                                    ?? throw new InvalidOperationException("A plan state could not be made device-resident.");
                            _capturedStateBuffers = stateBuffers;
                            // Every tensor the graph writes, with the buffer the capture records it at.
                            var targets = new List<Tensor<T>>(_inPlaceLeaves);
                            var targetBuffers = new List<Engines.DirectGpu.IGpuBuffer>(_capturedInPlaceBuffers);
                            for (int i = 0; i < _compiledInputTensors.Length; i++)
                            {
                                if (!_inPlaceInputs[i]) continue;
                                targets.Add(_compiledInputTensors[i]);
                                targetBuffers.Add(inputBuffers[i]
                                    ?? throw new InvalidOperationException("An input slot written in place could not be made device-resident."));
                            }
                            targets.AddRange(_stateTensors);
                            targetBuffers.AddRange(stateBuffers);
                            _writtenTargets = targets.ToArray();
                            _writtenTargetBuffers = targetBuffers.ToArray();
                            _writtenTargetVersions = new int[_writtenTargets.Length];
                            // A stateful plan's trailing state writes are left out: the launch below performs
                            // this call's one state advance, and the state buffers already exist (the eager
                            // warmup calls wrote them).
                            // The pre-residency pass would advance every tensor an in-place step writes (a leaf, an
                            // input slot or a state) once more than this call does (the launch below is this call's
                            // advance): snapshot them on the device and restore after.
                            var snapshots = new Engines.DirectGpu.IGpuBuffer?[_writtenTargets.Length];
                            try
                            {
                                for (int i = 0; i < snapshots.Length; i++)
                                    if (Array.IndexOf(writtenInPlace, _writtenTargets[i]) >= 0)
                                        snapshots[i] = gte.TakeDeviceSnapshot(_writtenTargetBuffers[i], _writtenTargets[i].Length);
                                RunStepsPooled(gte, engine, steps, steps.Length - _stateTensors.Length);
                            }
                            catch
                            {
                                // A step that threw may follow one that already advanced a target. The eager fallback
                                // advances every target once itself, so the targets go back to their snapshots first; if
                                // that cannot be done the call fails instead of running the plan on advanced state.
                                try
                                {
                                    RestoreInPlaceLeaves(gte, snapshots);
                                }
                                catch
                                {
                                    stateLaunchAttempted = true;
                                    throw;
                                }
                                throw;
                            }
                            try
                            {
                                RestoreInPlaceLeaves(gte, snapshots);
                            }
                            catch
                            {
                                // The targets hold this pass's extra advance and cannot be put back.
                                stateLaunchAttempted = true;
                                throw;
                            }

                            // A recapture after a failed replay starts the upload bookkeeping afresh.
                            _uploadedInputs = Array.Empty<float[]?>();
                            _slotVerifiedUnchanged = Array.Empty<bool>();
                            _slotDefinitelyChanged = Array.Empty<bool>();
                            _slotDeviceAuthoritative = Array.Empty<bool>();
                            _lastExternalInputTensors = Array.Empty<Tensor<T>?>();
                            _lastDeviceCopiedSrcHandles = Array.Empty<IntPtr>();
                            // Refresh inputs in place OUTSIDE the captured region (an HtoD upload inside
                            // capture is non-capturable), then record the step launches. Capture RECORDS
                            // but does not execute, so launch once afterwards to produce this call's output.
                            RefreshInferenceInputsInPlace(cb);
                            var exec = cb.CaptureGraph(() => RunStepsPooled(gte, engine, steps, steps.Length));
                            if (exec != IntPtr.Zero)
                            {
                                _graphExec = exec;
                                _graphBackend = cb;
                                _graphEngine = gte;
                                _capturedOutputBuffer = _finalOutput._gpuBuffer;
                                var retainedBuffers = new Engines.DirectGpu.IGpuBuffer?[_retainedOutputs.Length];
                                for (int i = 0; i < retainedBuffers.Length; i++)
                                {
                                    retainedBuffers[i] = _retainedOutputs[i]._gpuBuffer;
                                    // A kept tensor the graph does not write on the device would keep its capture-time
                                    // host values on every replay: run eagerly instead.
                                    if (retainedBuffers[i] is null)
                                        throw new InvalidOperationException(
                                            "A retained tensor is not device-resident after capture; abandoning capture.");
                                }
                                _capturedRetainedBuffers = retainedBuffers;
                                stateLaunchAttempted = _writtenTargets.Length != 0;
                                cb.LaunchCapturedGraph(exec);
                                RearmStates();
                                RecordReadLeafVersions();
                                // Force a fresh DtoH into _finalOutput's host storage (else the returned tensor
                                // exposes capture-time host data). If the output is not resident-downloadable,
                                // treat capture as failed â€” the outer catch disables it and falls back to eager.
                                if (!RefreshFinalOutputFromResident())
                                    throw new InvalidOperationException(
                                        "Captured-graph output is not resident-downloadable; abandoning capture.");
                                ThrowIfAppendFaulted(cb);
                                return _finalOutput;
                            }
                        }
                        // Capture failed (a non-capturable op remains) â€” disable + resume eviction.
                        _graphCaptureDisabled = true;
                        UnpinInputs(gte);
                        if (_graphEvictionSuspended)
                        {
                            // Best-effort, so the eager fallback below still runs this call.
                            BestEffortTeardown(gte.EndGraphLifetime, "end the graph lifetime after a failed capture");
                            _graphEvictionSuspended = false;
                        }
                    }
                    finally
                    {
                        gte.EndInferenceCapture();
                    }
                }
                catch (Exception ex)
                {
                    TraceGraphTeardownFailure("capture the inference graph; this plan now runs eagerly", ex);
                    _graphCaptureDisabled = true;
                    UnpinInputs(gte);
                    // A throw after _graphExec was assigned (the first LaunchCapturedGraph or the output
                    // download above) leaves the graph executable allocated â€” destroy it so it isn't leaked
                    // until Dispose, and HasGraph-style state reflects that capture was abandoned.
                    if (_graphExec != IntPtr.Zero)
                    {
                        var abandonedExec = _graphExec; BestEffortTeardown(() => cb.DestroyCapturedGraph(abandonedExec), "destroy a graph abandoned mid-capture");
                        _graphExec = IntPtr.Zero;
                        _graphBackend = null;
                        _graphEngine = null;
                    }
                    if (_graphEvictionSuspended)
                    {
                        // Best-effort, so the eager fallback below still runs this call.
                        BestEffortTeardown(gte.EndGraphLifetime, "end the graph lifetime after a failed capture");
                        _graphEvictionSuspended = false;
                    }
                    if (stateLaunchAttempted) throw;
                }
            }

            // Warmup call (or capture just failed): run eagerly.
            for (int i = 0; i < steps.Length; i++)
                steps[i].Execute(engine, steps[i].OutputBuffer);
            return _finalOutput;
        }

        for (int i = 0; i < steps.Length; i++)
        {
            steps[i].Execute(engine, steps[i].OutputBuffer);
        }
        return _finalOutput;
    }

    // Writes each acquired pre-residency snapshot back into its written target and releases it. On any failure the
    // snapshots not yet released are disposed before the error propagates, so none outlives the call.
    private void RestoreInPlaceLeaves(DirectGpuTensorEngine gte, Engines.DirectGpu.IGpuBuffer?[] snapshots)
    {
        try
        {
            for (int i = 0; i < snapshots.Length; i++)
            {
                if (snapshots[i] is not { } snapshot) continue;
                if (!ReferenceEquals(_writtenTargets[i]._gpuBuffer, _writtenTargetBuffers[i]))
                    throw new InvalidOperationException("An in-place write moved its tensor to another device buffer; the graph cannot replay it.");
                snapshots[i] = null;
                gte.RestoreDeviceSnapshot(snapshot, _writtenTargetBuffers[i], _writtenTargets[i].Length);
            }
        }
        finally
        {
            for (int i = 0; i < snapshots.Length; i++)
            {
                if (snapshots[i] is not { } leftover) continue;
                snapshots[i] = null;
                leftover.Dispose();
            }
        }
    }

    // An abandoned capture leaves the plan eager: its input slots, pinned to buffers only a graph replay refreshes,
    // must go back to the engine's ordinary upload path (SetInputs writes the host copy only).
    // An in-place step writes the tensor it also reads (see CompiledTrainingPlan.IsInPlaceState).
    private static void ThrowIfAppendFaulted(Engines.DirectGpu.IGpuGraphCapture cb)
    {
        if (cb is Engines.DirectGpu.IKvCacheAppendBackend append) append.ThrowIfAppendFaulted();
    }

    private static bool IsInPlaceStep(CompiledStep<T> step)
    {
        foreach (var input in step.Inputs)
            if (ReferenceEquals(input, step.OutputBuffer)) return true;
        return false;
    }

    private void UnpinInputs(DirectGpuTensorEngine gte)
    {
        for (int i = 0; i < _compiledInputTensors.Length; i++)
        {
            if (_compiledInputTensors[i] is not { } input) continue;
            // A slot an in-place step writes holds its current value on the device only: bring it to the host before
            // its binding is dropped, or the eager path would read the stale host copy.
            if (i < _inPlaceInputs.Length && _inPlaceInputs[i]) _ = input.ReadRealized();
            gte.UnpinInput(input);
        }
    }

    // Runs the first count steps with this plan's scratch pool current, each step its own pool action, so a step's
    // outputs and temporaries come back at the same addresses on every pooled run (the capture records the
    // pre-residency pass's buffers).
    private void RunStepsPooled(DirectGpuTensorEngine gte, IEngine engine, CompiledStep<T>[] steps, int count)
    {
        var outer = DirectGpuTensorEngine.EnterScratchPool(_captureScratchPool ??= gte.CreateScratchPool());
        try
        {
            // A full run of a plan with several states writes them together: one copy launch (one captured graph node)
            // instead of one copy per state. ValidateStateStepsSurvived guarantees the state writes are the last steps.
            int states = count == steps.Length && _stateTensors.Length >= 2 ? _stateTensors.Length : 0;
            for (int i = 0; i < count - states; i++)
            {
                gte.SetCurrentScratchAction(i);
                steps[i].Execute(engine, steps[i].OutputBuffer);
            }
            if (states > 0)
            {
                gte.SetCurrentScratchAction(count - states);
                var targets = new Tensor<T>[states];
                var nexts = new Tensor<T>[states];
                for (int k = 0; k < states; k++)
                {
                    var step = steps[count - states + k];
                    targets[k] = step.OutputBuffer;
                    nexts[k] = step.Inputs[0];
                }
                gte.AssignStatesInPlace(targets, nexts);
            }
        }
        finally
        {
            gte.SetCurrentScratchAction(-1);
            DirectGpuTensorEngine.RestoreScratchPool(outer);
        }
    }

    // A replayed graph wrote the states on the device without host bookkeeping: re-mark each device-resident so a
    // host read downloads this execution's value.
    private void RearmStates()
    {
        if (_graphEngine is not { } gte) return;
        for (int i = 0; i < _writtenTargets.Length; i++)
        {
            gte.RearmStateAfterReplay(_writtenTargets[i], _writtenTargetBuffers[i]);
            _writtenTargetVersions[i] = _writtenTargets[i].GpuCacheVersion;
        }
        for (int i = 0; i < _capturedRetainedBuffers.Length; i++)
            if (_capturedRetainedBuffers[i] is { } retainedBuffer)
                gte.RearmStateAfterReplay(_retainedOutputs[i], retainedBuffer);
    }

    // After a launch: the version and binding each read-only leaf had when the graph last read it.
    private void RecordReadLeafVersions()
    {
        for (int i = 0; i < _readLeaves.Length; i++)
            _readLeafVersions[i] = _readLeaves[i].GpuCacheVersion;
    }

    // Before a replay: a read-only leaf whose version moved (a host write such as CopyFromArray, an engine op) or whose
    // binding left the buffer the capture recorded no longer matches what the graph reads.
    private bool ReadLeafRewritten()
    {
        for (int i = 0; i < _readLeaves.Length; i++)
        {
            var leaf = _readLeaves[i];
            if (leaf.GpuCacheVersion != _readLeafVersions[i]) return true;
            if (_readLeafBuffers[i] is { } captured && !ReferenceEquals(leaf._gpuBuffer, captured)) return true;
        }
        return false;
    }

    // Before a replay: each tensor the graph writes holds the last launch's value in its captured buffer. One the caller
    // changed since (its version moved or its binding left that buffer: an engine op or a host write reset it between
    // sequences) is uploaded there first. One whose host copy was made current since the launch may have been written
    // through a path that does not advance the version, so its host data is compared with the device's and uploaded
    // when they differ; one whose download is still pending cannot have been touched on the host.
    private void RefreshWrittenTargets(Engines.DirectGpu.IGpuGraphCapture cb)
    {
        if (_writtenTargets.Length == 0) return;
        var gte = _graphEngine ?? throw new InvalidOperationException("The captured graph has no engine.");
        for (int i = 0; i < _writtenTargets.Length; i++)
        {
            var target = _writtenTargets[i];
            var buffer = _writtenTargetBuffers[i];
            bool changed = target.GpuCacheVersion != _writtenTargetVersions[i] || !ReferenceEquals(target._gpuBuffer, buffer);
            if (!changed && !DirectGpuTensorEngine.HostMayDifferFromDevice(target)) continue;
            if (ReadOnlyKernelArray.Of(target.ReadRealized()) is not float[] host || host.Length != target.Length || buffer.Size < host.Length)
                throw new InvalidOperationException("A tensor the captured graph writes cannot be refreshed in place.");
            if (!changed) Interlocked.Increment(ref _writtenTargetCompares);
            if (!changed && gte.DownloadCapturedBuffer(buffer, host.Length) is { } device
                && System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(new ReadOnlySpan<float>(host))
                    .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(device.AsSpan())))
                continue;
            Interlocked.Increment(ref _writtenTargetUploads);
            cb.UploadBufferInPlace(host, buffer);
            gte.RearmStateAfterReplay(target, buffer);
            _writtenTargetVersions[i] = target.GpuCacheVersion;
        }
    }

    /// <summary>
    /// Appends one step per state update that writes the next state into the state's own storage, after every other
    /// step. Validates that each state is a traced leaf no step produces and not an input slot, that each next state
    /// is a step's output of the same length, and that no state is declared twice.
    /// </summary>
    private static Tensor<T>[] AppendStateAssignSteps(List<CompiledStep<T>> steps,
        IReadOnlyList<(Tensor<T> State, Tensor<T> Next)> updates, Tensor<T>[] inputs)
    {
        var produced = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        var read = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        foreach (var step in steps)
        {
            produced.Add(step.OutputBuffer);
            foreach (var input in step.Inputs) read.Add(input);
        }
        var states = new Tensor<T>[updates.Count];
        var seen = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        for (int i = 0; i < updates.Count; i++)
        {
            var (state, next) = updates[i];
            if (state is null || next is null) throw new ArgumentNullException(nameof(updates), $"State update {i} is null.");
            if (!state.IsContiguous || DirectGpuTensorEngine.IsPartialView(state))
                throw new ArgumentException($"State {i} must be a whole contiguous tensor.", nameof(updates));
            if (!seen.Add(state)) throw new ArgumentException($"State {i} is declared twice.", nameof(updates));
            if (produced.Contains(state))
                throw new ArgumentException($"State {i} is computed by the graph; a state must be a traced leaf.", nameof(updates));
            if (Array.Exists(inputs, x => ReferenceEquals(x, state)))
                throw new ArgumentException($"State {i} is also an input slot.", nameof(updates));
            if (!produced.Contains(next))
                throw new GraphCaptureNotSupportedException(nameof(Compile), GraphCaptureLimitation.UnrootedOutput,
                    $"The next value of state {i} is not computed by the captured graph.");
            if (next.Length != state.Length)
                throw new ArgumentException($"State {i} has {state.Length} elements but its next value has {next.Length}.", nameof(updates));
            if (!read.Contains(state))
                throw new ArgumentException($"State {i} is never read by the graph.", nameof(updates));
            // Written in place every execution while specialized steps hold its storage: privatize it now, before
            // specialization captures that storage (the input slots' contract, PrepareForInPlaceWrite).
            state.PrepareForInPlaceWrite();
            var capturedState = state;
            var capturedNext = next;
            steps.Add(new CompiledStep<T>(
                "StateAssign",
                (eng, o) =>
                {
                    if (eng.TryGet<DirectGpuTensorEngine>(out var gpu)) gpu.AssignStateInPlace(capturedState, capturedNext);
                    else ((ISignatureTensor)capturedState).CopyLeafFrom(capturedNext);
                },
                capturedState,
                new[] { capturedNext },
                null,
                null));
            states[i] = state;
        }
        return states;
    }

    // An optimization pass that dropped or moved a state write would silently freeze or reorder the state.
    private static void ValidateStateStepsSurvived(CompiledStep<T>[] steps, Tensor<T>[] states)
    {
        int first = steps.Length - states.Length;
        bool ok = first >= 0;
        for (int i = 0; ok && i < states.Length; i++)
            ok = steps[first + i].OpName == "StateAssign" && ReferenceEquals(steps[first + i].OutputBuffer, states[i]);
        if (!ok)
            throw new InvalidOperationException("The state writes of a stateful plan did not survive compilation as its last steps.");
    }

    /// <summary>The capturing backend when this plan is float + running on a CUDA backend that can capture graphs, else null.</summary>
    private Engines.DirectGpu.IGpuGraphCapture? GraphBackendOrNull()
    {
        // A cross-engine stitched plan runs some steps on a non-_engine backend; capturing only _engine's
        // CUDA work would skip those steps on replay and serve stale downstream outputs. Refuse capture.
        if (_containsCrossEngineSteps || _containsStitchedState) return null;
        if (typeof(T) != typeof(float)) return null;
        if (!_engine.TryGet<DirectGpuTensorEngine>(out var gte)) return null;
        return gte.ResidentGraphBackend;
    }

    /// <summary>
    /// Uploads each captured input tensor's current host data into its EXISTING resident GPU buffer
    /// in place (stable pointer), so a replayed graph â€” which reads the address captured at record
    /// time â€” sees fresh per-call data. Mirrors CompiledTrainingPlan.RefreshGraphInputInPlace.
    /// </summary>
    private void RefreshInferenceInputsInPlace(Engines.DirectGpu.IGpuGraphCapture cb)
    {
        var inputs = _compiledInputTensors;
        for (int i = 0; i < inputs.Length; i++)
        {
            var inT = inputs[i];
            if (inT is null) continue;
            // A slot an in-place step writes is one of the written targets (RefreshWrittenTargets): its device value is
            // the current one, and its host copy is not re-uploaded over it.
            if (i < _inPlaceInputs.Length && _inPlaceInputs[i]) continue;
            // Fail closed (the captured graph reads fixed resident input addresses): if a buffer is missing,
            // belongs to another backend, or is too small, refreshing in place is impossible, so the replay
            // would consume this call's inputs from STALE device memory. Throw so the caller abandons the
            // graph and falls back to eager rather than silently producing a wrong result.
            if (inT._gpuBuffer is not { } buf || !ReferenceEquals(inT._gpuBackend, cb))
                throw new InvalidOperationException(
                    $"Captured-graph input {i} has no resident buffer on the capture backend; cannot refresh in place.");
            if (i < _slotDeviceAuthoritative.Length && _slotDeviceAuthoritative[i] && !DirectGpuTensorEngine.HostMayDifferFromDevice(inT))
            {
                if (_uploadedInputs.Length != inputs.Length)
                {
                    _uploadedInputs = new float[]?[inputs.Length];
                    _uploadedInputHandles = new IntPtr[inputs.Length];
                    _uploadedInputVersions = new int[inputs.Length];
                }
                _uploadedInputs[i] = null;
                _uploadedInputHandles[i] = buf.Handle;
                _uploadedInputVersions[i] = inT.GpuCacheVersion;
                continue;
            }
            var data = ReadOnlyKernelArray.Of(inT.ReadRealized());
            if (buf.Size < data.Length)
                throw new InvalidOperationException(
                    $"Captured-graph input {i} resident buffer (size {buf.Size}) is smaller than its host data " +
                    $"({data.Length}); cannot refresh in place.");
            if (data is not float[] host)
                throw new InvalidOperationException($"Captured-graph input {i} is not a float tensor; cannot refresh in place.");
            if (_uploadedInputs.Length != inputs.Length)
            {
                _uploadedInputs = new float[]?[inputs.Length];
                _uploadedInputHandles = new IntPtr[inputs.Length];
                _uploadedInputVersions = new int[inputs.Length];
            }
            int version = inT.GpuCacheVersion;
            if (i < _slotVerifiedUnchanged.Length && _slotVerifiedUnchanged[i])
            {
                _slotVerifiedUnchanged[i] = false;
                if (_uploadedInputs[i] is not null && _uploadedInputHandles[i] == buf.Handle && _uploadedInputVersions[i] == version)
                {
                    Interlocked.Increment(ref _inputUploadsSkipped);
                    continue;
                }
            }
            bool knownDifferent = i < _slotDefinitelyChanged.Length && _slotDefinitelyChanged[i];
            if (knownDifferent)
            {
                _slotDefinitelyChanged[i] = false;
            }
            else if (_uploadedInputs[i] is { } last && _uploadedInputHandles[i] == buf.Handle && _uploadedInputVersions[i] == version
                && System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(new ReadOnlySpan<float>(host))
                    .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(last.AsSpan())))
            {
                Interlocked.Increment(ref _inputUploadsSkipped);
                continue;
            }
            cb.UploadBufferInPlace(host, buf);
            inT._gpuBufferVersion = version;
            if (_uploadedInputs[i] is not { } copy || copy.Length != host.Length) _uploadedInputs[i] = copy = new float[host.Length];
            new ReadOnlySpan<float>(host).CopyTo(copy);
            _uploadedInputHandles[i] = buf.Handle;
            _uploadedInputVersions[i] = version;
        }
    }

    /// <summary>
    /// After a captured-graph launch the result lives in <c>_finalOutput</c>'s resident GPU buffer; force a
    /// fresh deviceâ†’host download into its host storage so a CPU read of the returned tensor observes THIS
    /// call's output, not the capture-time host data. Mirrors <see cref="ResidentInferenceGraph"/>'s explicit
    /// output-download contract. Returns false when no resident buffer is available to download (the caller
    /// then fails closed and falls back to eager). float only.
    /// </summary>
    private bool RefreshFinalOutputFromResident()
    {
        var eng = _graphEngine ?? _engine.As<DirectGpuTensorEngine>();
        if (eng is null) return false;
        if (_capturedOutputBuffer is { } captured && DirectGpuTensorEngine.IsLiveDeviceBuffer(captured))
        {
            eng.RearmStateAfterReplay(_finalOutput, captured);
            return true;
        }
        var data = eng.DownloadResidentBuffer(_finalOutput);
        if (data is null) return false;
        var src = (T[])(object)data;
        using var dstLease = _finalOutput.LeaseWritable();
        var dst = dstLease.Span;
        if (src.Length < dst.Length) return false;
        src.AsSpan(0, dst.Length).CopyTo(dst);
        return true;
    }

    /// <inheritdoc/>
    public void ExecuteInto(Tensor<T> output)
    {
        if (output is null) throw new ArgumentNullException(nameof(output));
        if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));

        // Validate shape up front so we throw before any step runs. Same
        // shape guards RebindStorageFrom would raise, but surfaced here so
        // the exception trace points at the user's call site.
        ValidateShapesMatch(_finalOutput, output, nameof(output));

        // Run the plan into its internal buffer, then copy the final tensor's
        // data into the caller's buffer. Copy (not rebind) because many
        // specialized kernel paths capture array references at compile time
        // via GetDataArray() closure â€” a post-compile storage rebind would
        // not reach those closures, leaving the caller's buffer untouched.
        // The extra copy is one memcpy of the output-tensor size per call;
        // under CUDA graph capture it's recorded as a device memcpy node and
        // replays correctly every iteration.
        Execute();
        using var finalOutputKeep1 = new KeepAliveScope(_finalOutput);
        using var outputKeep1 = new KeepAliveScope(output);
        _finalOutput.AsSpanUnmarked().CopyTo(output.AsWritableSpanUnmarked());
    }

    /// <inheritdoc/>
    public void SetInputs(Tensor<T>[] inputs)
    {
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));
        // The uniform length-match check below handles every case: zero-input
        // plans accept SetInputs(Array.Empty<Tensor<T>>()) as a no-op, N-input
        // plans require exactly N, and the error names the expected count.
        // No special case for empty plans â€” callers get one consistent
        // contract across 0-, 1-, and future N-input graphs.
        if (inputs.Length != _compiledInputTensors.Length)
            throw new ArgumentException(
                $"This plan was compiled with {_compiledInputTensors.Length} captured input(s); " +
                $"got {inputs.Length}.",
                nameof(inputs));

        // Copy (not rebind): the specialized kernels capture each input's
        // array reference at compile time (see
        // CompiledTrainingPlan.TryBuildSpecializedForward), so a storage
        // rebind after compile is invisible to them. Copying refreshes the
        // captured buffer in-place â€” the kernels read the new data next
        // Execute and stay graph-capture-safe.
        for (int i = 0; i < inputs.Length; i++)
        {
            var src = inputs[i] ?? throw new ArgumentException(
                $"inputs[{i}] is null.", nameof(inputs));
            ValidateShapesMatch(_compiledInputTensors[i], src, $"inputs[{i}]");
            CopyIntoSlot(_compiledInputTensors[i], src, i);
        }
    }

    internal void SetInput(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));
        if (_compiledInputTensors.Length != 1)
            throw new InvalidOperationException(
                $"This plan was compiled with {_compiledInputTensors.Length} captured input(s); " +
                $"{nameof(SetInput)} requires exactly one.");

        ValidateShapesMatch(_compiledInputTensors[0], input, nameof(input));
        CopyIntoSlot(_compiledInputTensors[0], input, 0);
    }

    /// <summary>
    /// Copies a caller's input into a captured input slot, in place. The specialized kernels read the slot's backing
    /// array as it was when the plan was built, so the write must land in that same array: a slot that shares its
    /// storage copy-on-write (the caller cloned it after compiling) would detach on this write and leave the kernels
    /// reading the old array, so every later call would return the result for the input the plan was traced on.
    /// That is refused rather than served stale; callers that own the plan recompile.
    /// </summary>
    private void CopyIntoSlot(Tensor<T> slot, Tensor<T> src, int index)
    {
        if (ReferenceEquals(slot, src))
        {
            if (index < _slotVerifiedUnchanged.Length) _slotVerifiedUnchanged[index] = false;
            if (index < _slotDefinitelyChanged.Length) _slotDefinitelyChanged[index] = false;
            if (index < _slotDeviceAuthoritative.Length) _slotDeviceAuthoritative[index] = false;
            if (index < _lastDeviceCopiedSrcHandles.Length) _lastDeviceCopiedSrcHandles[index] = IntPtr.Zero;
            return; // the caller refilled the slot itself
        }
        if (slot.IsCowShared)
            throw new InvalidOperationException(
                $"Input slot {index} of this compiled plan now shares its storage copy-on-write with another tensor " +
                "(it was cloned after the plan was compiled), so the plan can no longer be fed through it. Recompile the plan.");

        if (_graphExec != IntPtr.Zero && !(index < _inPlaceInputs.Length && _inPlaceInputs[index]))
        {
            if (!DirectGpuTensorEngine.HostMayDifferFromDevice(src)
                && _graphEngine is { } gte
                && _graphBackend is Engines.DirectGpu.IDirectGpuBackend backend
                && slot._gpuBuffer is { } dstBuf && ReferenceEquals(slot._gpuBackend, backend)
                && src._gpuBuffer is { } srcBuf && ReferenceEquals(src._gpuBackend, backend)
                && srcBuf.Handle != IntPtr.Zero && srcBuf.Size >= slot.Length && dstBuf.Size >= slot.Length)
            {
                int devSlotCount = _compiledInputTensors.Length;
                if (_slotDeviceAuthoritative.Length != devSlotCount)
                    _slotDeviceAuthoritative = new bool[devSlotCount];
                if (!DirectGpuTensorEngine.HostMayDifferFromDevice(slot)
                    && dstBuf.Handle != IntPtr.Zero
                    && index < _lastDeviceCopiedSrcHandles.Length
                    && _lastDeviceCopiedSrcHandles[index] == srcBuf.Handle
                    && _lastDeviceCopiedDstHandles[index] == dstBuf.Handle
                    && _lastDeviceCopiedSrcVersions[index] == src.GpuCacheVersion
                    && _lastDeviceCopiedDstVersions[index] == slot.GpuCacheVersion)
                {
                    Interlocked.Increment(ref _inputUploadsSkipped);
                    _slotDeviceAuthoritative[index] = true;
                    if (index < _slotVerifiedUnchanged.Length) _slotVerifiedUnchanged[index] = false;
                    if (index < _slotDefinitelyChanged.Length) _slotDefinitelyChanged[index] = false;
                    return;
                }

                backend.Copy(srcBuf, 0, dstBuf, 0, slot.Length);
                gte.RearmStateAfterReplay(slot, dstBuf);
                if (_lastDeviceCopiedSrcHandles.Length != devSlotCount)
                {
                    _lastDeviceCopiedSrcHandles = new IntPtr[devSlotCount];
                    _lastDeviceCopiedDstHandles = new IntPtr[devSlotCount];
                    _lastDeviceCopiedSrcVersions = new int[devSlotCount];
                    _lastDeviceCopiedDstVersions = new int[devSlotCount];
                }
                _lastDeviceCopiedSrcHandles[index] = srcBuf.Handle;
                _lastDeviceCopiedDstHandles[index] = dstBuf.Handle;
                _lastDeviceCopiedSrcVersions[index] = src.GpuCacheVersion;
                _lastDeviceCopiedDstVersions[index] = slot.GpuCacheVersion;
                _slotDeviceAuthoritative[index] = true;
                if (index < _slotVerifiedUnchanged.Length) _slotVerifiedUnchanged[index] = false;
                if (index < _slotDefinitelyChanged.Length) _slotDefinitelyChanged[index] = false;
                return;
            }

            if (index < _slotDeviceAuthoritative.Length)
                _slotDeviceAuthoritative[index] = false;
            if (index < _lastDeviceCopiedSrcHandles.Length)
                _lastDeviceCopiedSrcHandles[index] = IntPtr.Zero;
            if (src is Tensor<float> srcFloat
                && !(index < _slotDefinitelyChanged.Length && _slotDefinitelyChanged[index])
                && index < _uploadedInputs.Length && _uploadedInputs[index] is { } lastUploaded
                && slot._gpuBuffer is { } slotBuf
                && _uploadedInputHandles[index] == slotBuf.Handle
                && _uploadedInputVersions[index] == slot.GpuCacheVersion
                && lastUploaded.Length == slot.Length)
            {
                int slotCount = _compiledInputTensors.Length;
                if (_slotVerifiedUnchanged.Length != slotCount)
                    _slotVerifiedUnchanged = new bool[slotCount];
                if (_slotDefinitelyChanged.Length != slotCount)
                    _slotDefinitelyChanged = new bool[slotCount];
                if (_lastExternalInputTensors.Length != slotCount)
                {
                    _lastExternalInputTensors = new Tensor<T>?[slotCount];
                    _lastExternalInputStorages = new object?[slotCount];
                    _lastExternalInputBackings = new object?[slotCount];
                    _lastExternalInputVersions = new int[slotCount];
                    _lastExternalInputStorageVersions = new int[slotCount];
                    _lastExternalInputGpuVersions = new int[slotCount];
                }

                object? srcStorage = src.StorageIdentity;
                object? srcBacking = src.GetLiveBackingArrayIdentityOrNull();
                if (srcFloat.Length > 4096
                    && ReferenceEquals(_lastExternalInputTensors[index], src)
                    && ReferenceEquals(_lastExternalInputStorages[index], srcStorage)
                    && ReferenceEquals(_lastExternalInputBackings[index], srcBacking)
                    && _lastExternalInputVersions[index] == src.Version
                    && _lastExternalInputStorageVersions[index] == src.StorageMutationVersion
                    && _lastExternalInputGpuVersions[index] == src.GpuCacheVersion)
                {
                    _slotVerifiedUnchanged[index] = true;
                    _slotDefinitelyChanged[index] = false;
                    return;
                }

                using var srcKeep0 = new KeepAliveScope(src);
                var srcInts = System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(srcFloat.AsSpanUnmarked());
                var lastInts = System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(lastUploaded.AsSpan());
                if (srcInts.SequenceEqual(lastInts))
                {
                    _slotVerifiedUnchanged[index] = true;
                    _slotDefinitelyChanged[index] = false;
                    _lastExternalInputTensors[index] = src;
                    _lastExternalInputStorages[index] = srcStorage;
                    _lastExternalInputBackings[index] = srcBacking;
                    _lastExternalInputVersions[index] = src.Version;
                    _lastExternalInputStorageVersions[index] = src.StorageMutationVersion;
                    _lastExternalInputGpuVersions[index] = src.GpuCacheVersion;
                    return;
                }
                _slotVerifiedUnchanged[index] = false;
                _slotDefinitelyChanged[index] = true;
                _lastExternalInputTensors[index] = src;
                _lastExternalInputStorages[index] = srcStorage;
                _lastExternalInputBackings[index] = srcBacking;
                _lastExternalInputVersions[index] = src.Version;
                _lastExternalInputStorageVersions[index] = src.StorageMutationVersion;
                _lastExternalInputGpuVersions[index] = src.GpuCacheVersion;
            }
            else
            {
                if (index < _slotVerifiedUnchanged.Length) _slotVerifiedUnchanged[index] = false;
                if (index < _lastExternalInputTensors.Length) _lastExternalInputTensors[index] = null;
            }
        }
        else
        {
            if (index < _slotDeviceAuthoritative.Length)
                _slotDeviceAuthoritative[index] = false;
            if (index < _lastExternalInputTensors.Length)
                _lastExternalInputTensors[index] = null;
            if (index < _lastDeviceCopiedSrcHandles.Length)
                _lastDeviceCopiedSrcHandles[index] = IntPtr.Zero;
        }

        var storageBefore = slot.StorageIdentity;
        var before = slot.GetLiveBackingArrayIdentityOrNull();
        using var srcKeep1 = new KeepAliveScope(src);
        src.AsSpanUnmarked().CopyTo(slot.AsWritableSpan());
        if (!ReferenceEquals(storageBefore, slot.StorageIdentity) || !ReferenceEquals(before, slot.GetLiveBackingArrayIdentityOrNull()))
            throw new InvalidOperationException(
                $"Writing input slot {index} replaced its storage, so the compiled kernels would not see the new input. Recompile the plan.");
    }

    private static void ValidateShapesMatch(Tensor<T> expected, Tensor<T> actual, string paramName)
    {
        if (expected._shape.Length != actual._shape.Length)
            throw new ArgumentException(
                $"{paramName} rank {actual._shape.Length} != plan rank {expected._shape.Length}.",
                paramName);
        for (int i = 0; i < expected._shape.Length; i++)
        {
            if (expected._shape[i] != actual._shape[i])
                throw new ArgumentException(
                    $"{paramName} shape [{string.Join(", ", actual._shape)}] " +
                    $"!= plan shape [{string.Join(", ", expected._shape)}].",
                    paramName);
        }
    }

    // A plan dropped without Dispose still releases its captured graph and the memory the graph pins.
    ~CompiledInferencePlan()
    {
        Engines.DirectGpu.CUDA.CudaBackend.DestroyCapturedGraphFromFinalizer(_graphExec);
    }

    // Graph teardown stays best-effort, but a failure is recorded: an EndGraphLifetime that throws leaves the engine's
    // buffer eviction suspended for the rest of the process, and nothing else would say why (#1558).
    private static void TraceGraphTeardownFailure(string action, Exception ex)
    {
        try
        {
            Trace.TraceWarning("[CompiledInferencePlan] could not " + action + ": " + ex);
        }
        catch (Exception listenerFailure)
        {
            // A trace listener that throws must not stop teardown: the next step still has to run, and a failed
            // replay still has to reach its eager fallback. The lost warning is counted and its listener's exception
            // kept instead (UnreportedTeardownFailures, LastUnreportedTeardownFailure), since tracing it would call
            // the same listeners again.
            System.Threading.Interlocked.Increment(ref _unreportedTeardownFailures);
            System.Threading.Volatile.Write(ref _lastUnreportedTeardownFailure, listenerFailure);
        }
    }

    private static int _unreportedTeardownFailures;
    private static Exception? _lastUnreportedTeardownFailure;

    /// <summary>Teardown failures whose warning could not be traced because a trace listener threw.</summary>
    internal static int UnreportedTeardownFailures => System.Threading.Volatile.Read(ref _unreportedTeardownFailures);

    /// <summary>The exception the trace listener threw for the latest such failure; null when there has been none.</summary>
    internal static Exception? LastUnreportedTeardownFailure => System.Threading.Volatile.Read(ref _lastUnreportedTeardownFailure);

    /// <summary>Runs one graph-teardown step; a failure is traced and teardown carries on.</summary>
    internal static void BestEffortTeardown(Action step, string action)
    {
        try
        {
            step();
        }
        catch (Exception ex)
        {
            TraceGraphTeardownFailure(action, ex);
        }
    }
    public void Dispose()
    {
        lock (_routedLock)
        {
            if (_disposed) return;
            _disposed = true;
            GC.SuppressFinalize(this);
            if (_routedInFlight > 0)
            {
                _releaseDeferred = true;
                return;
            }
        }
        ReleaseResources();
    }

    private void ReleaseResources()
    {

        // Free the captured CUDA graph (if any) before the buffers it references are torn down,
        // then resume the eviction we suspended for the graph's lifetime.
        if (_graphExec != IntPtr.Zero && _graphBackend is not null)
        {
            var disposedExec = _graphExec; var disposedBackend = _graphBackend; BestEffortTeardown(() => disposedBackend.DestroyCapturedGraph(disposedExec), "destroy the captured graph on dispose");
            _graphExec = IntPtr.Zero;
        }
        if (_graphEvictionSuspended && _graphEngine is not null)
        {
            var disposedEngine = _graphEngine; BestEffortTeardown(() => disposedEngine.EndGraphLifetime(), "end the graph lifetime on dispose");
            _graphEvictionSuspended = false;
        }
        if (_captureScratchPool is { } capturePool)
        {
            BestEffortTeardown(() => capturePool.Release(), "free the capture scratch pool on dispose");
            _captureScratchPool = null;
        }

        // Tear down the cached execution stream BEFORE freeing pinned
        // handles â€” the stream's worker thread might still be draining
        // a final ExecuteAsync that races against Dispose, and the
        // step delegates it's running reference the pinned buffers.
        // Letting the worker finish (synchronous Dispose blocks for it
        // via GetAwaiter().GetResult on the underlying DisposeAsync)
        // ensures no use-after-free on the unpinned handles.
        IExecutionStream<T>? streamToDispose;
        lock (_streamLock)
        {
            streamToDispose = _cachedStream;
            _cachedStream = null;
        }
        streamToDispose?.Dispose();

        ReleasePinnedStorage();
    }

    private void ReleasePinnedStorage()
    {
        _specialized?.Dispose();
        _storageLeases?.Dispose();
        _storageLeases = null;
    }

    /// <summary>
    /// Per-step timing instrumentation for systematic-debugging Phase 1
    /// (identify which compiled steps dominate plan cost). Runs the same
    /// step-loop as <see cref="Execute"/> but times each step individually
    /// with Stopwatch and accumulates per-step ticks across <paramref name="iters"/>
    /// measurement iterations. Warms up for <paramref name="warmup"/> full
    /// plan runs first so JIT / cache effects are amortised.
    ///
    /// <para>Internal because this is a diagnostic tool â€” not part of the
    /// public ICompiledPlan contract. The bookkeeping per-step (~20 ns for
    /// two Stopwatch.GetTimestamp calls) would be visible on workloads with
    /// sub-Âµs steps, so we DON'T fold this into the production Execute path.</para>
    ///
    /// <para>Returns a tuple per step: the OpName of the underlying lazy op
    /// (same string the LazyNode carried), and the average wall-clock ms
    /// that step took across the measurement iterations.</para>
    /// </summary>
    internal (string OpName, double AvgMs)[] ProfilePerStep(int warmup, int iters)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(CompiledInferencePlan<T>));
        using var recordingSuspension = GraphMode.SuspendRecording();
        if (warmup < 0) throw new ArgumentOutOfRangeException(nameof(warmup));
        if (iters <= 0) throw new ArgumentOutOfRangeException(nameof(iters));

        var steps = _steps;
        var engine = _engine;

        // Warm up â€” run the full plan N times so JIT / CPU cache / branch
        // predictor / allocator state matches steady-state conditions.
        // Guard stitched sources before EACH warmup iteration (same contract
        // as the measurement loop below): profiling a stitched plan whose
        // source was disposed during warmup used to crash reading freed
        // GCHandles instead of throwing the clean ObjectDisposedException.
        for (int w = 0; w < warmup; w++)
        {
            for (int s = 0; s < _sourcePlans.Length; s++)
            {
                if (_sourcePlans[s]._disposed)
                    throw new ObjectDisposedException(
                        nameof(CompiledInferencePlan<T>),
                        $"Stitched plan's source at index {s} has been disposed during warmup.");
            }
            for (int i = 0; i < steps.Length; i++)
                steps[i].Execute(engine, steps[i].OutputBuffer);
        }

        var tickSums = new long[steps.Length];
        for (int it = 0; it < iters; it++)
        {
            // Match Execute's stitched-disposal safety even in the profiling
            // path â€” a caller profiling a stitched plan whose source was
            // disposed mid-run should see the same crisp error, not a crash.
            for (int s = 0; s < _sourcePlans.Length; s++)
            {
                if (_sourcePlans[s]._disposed)
                    throw new ObjectDisposedException(
                        nameof(CompiledInferencePlan<T>),
                        $"Stitched plan's source at index {s} has been disposed during profiling.");
            }

            for (int k = 0; k < steps.Length; k++)
            {
                long t0 = Stopwatch.GetTimestamp();
                steps[k].Execute(engine, steps[k].OutputBuffer);
                long t1 = Stopwatch.GetTimestamp();
                tickSums[k] += (t1 - t0);
            }
        }

        double tickToMs = 1000.0 / Stopwatch.Frequency;
        var result = new (string, double)[steps.Length];
        for (int k = 0; k < steps.Length; k++)
            result[k] = (steps[k].OpName, tickSums[k] * tickToMs / iters);
        return result;
    }

    /// <summary>
    /// Compiles a lazy tensor scope into an inference plan.
    /// Runs optimization passes, pre-allocates all buffers, and builds step array.
    /// </summary>
    /// <param name="scope">The traced lazy graph.</param>
    /// <param name="engine">Execution engine.</param>
    /// <param name="explicitOutput">
    /// The tensor the caller's forward lambda returned, or <c>null</c> to
    /// fall back to the last-optimized-step heuristic. Passing the caller's
    /// actual output tensor is what fixes issue #228: a forward that ends in
    /// a pure-view op (<c>Reshape</c> on contiguous data, <c>Squeeze</c>, ...)
    /// or has host-side control flow that conditionally appends such a view
    /// no longer leaks the wrong tensor through <c>Execute()</c>.
    /// </param>
    internal static CompiledInferencePlan<T> Compile(
        LazyTensorScope scope, IEngine engine, Tensor<T>? explicitOutput)
        => Compile(scope, engine, explicitOutput, explicitInput: null, requestedInputShape: null);

    internal static CompiledInferencePlan<T> Compile(
        LazyTensorScope scope, IEngine engine, Tensor<T>? explicitOutput, Tensor<T> explicitInput)
        => Compile(scope, engine, explicitOutput, explicitInput, explicitInput._shape);

    internal static CompiledInferencePlan<T> Compile(
        LazyTensorScope scope, IEngine engine, Tensor<T>? explicitOutput, int[] requestedInputShape)
        => Compile(scope, engine, explicitOutput, explicitInput: null, requestedInputShape);

    /// <summary>
    /// Multi-input compile: every tensor in <paramref name="explicitInputs"/> is marked as
    /// a mutable input slot that <c>SetInputs</c> re-binds on each <c>Execute</c>; all other
    /// traced leaves (weights, true constants) stay frozen. This is what lets a forward with
    /// more than one per-call-varying input â€” e.g. a diffusion denoiser reading both the noisy
    /// sample AND a per-step timestep embedding â€” replay correctly instead of baking all but the
    /// first input as constants. Each supplied tensor must be a traced leaf the graph reads
    /// directly (see <see cref="ValidateExplicitInputsAreLeaves"/>).
    /// </summary>
    internal static CompiledInferencePlan<T> Compile(
        LazyTensorScope scope, IEngine engine, Tensor<T>? explicitOutput, Tensor<T>[] explicitInputs)
        => Compile(scope, engine, explicitOutput, explicitInput: null, requestedInputShape: null, explicitInputs);

    /// <summary>
    /// Stateful compile: as the multi-input compile, plus <paramref name="stateUpdates"/>, pairs of a traced leaf
    /// (the state) and a value the graph computes from it (the next state). Every execution ends by writing each next
    /// state into its state's own storage, in declaration order, after every other step; so the next execution reads
    /// the advanced state, and a captured CUDA graph advances it on the device with no host work. This is what lets a
    /// recurrent or KV-cached decode step (state, conv history, position, the fed-back token) replay as one graph.
    /// </summary>
    internal static CompiledInferencePlan<T> Compile(
        LazyTensorScope scope, IEngine engine, Tensor<T> explicitOutput, Tensor<T>[] explicitInputs,
        IReadOnlyList<(Tensor<T> State, Tensor<T> Next)> stateUpdates)
        => Compile(scope, engine, explicitOutput, explicitInput: null, requestedInputShape: null, explicitInputs, stateUpdates);

    private static CompiledInferencePlan<T> Compile(
        LazyTensorScope scope,
        IEngine engine,
        Tensor<T>? explicitOutput,
        Tensor<T>? explicitInput,
        int[]? requestedInputShape,
        Tensor<T>[]? explicitInputs = null,
        IReadOnlyList<(Tensor<T> State, Tensor<T> Next)>? stateUpdates = null)
    {
        var forwardHostReads = scope.CloseHostReads();
        if (scope.HostEscape is { } escaped)
            throw new GraphCaptureNotSupportedException(
                nameof(Compile),
                GraphCaptureLimitation.HostBoundary,
                $"The forward read {escaped} on the host while tracing, so " +
                "whatever it computed from that value ran outside the graph and would replay as a stale constant. " +
                "Express that computation with engine operations to make the forward compilable.");

        if (explicitOutput is null && scope.Nodes.LastOrDefault() is LazyNode<T> last)
        {
            if (last.PrimaryOutput is not null) explicitOutput = last.PrimaryOutput;
            else if (last.OpName is "LayerNormMean" or "LayerNormVariance" or "BatchNormBatchMean" or "BatchNormBatchVariance" or "RMSNormRms")
                explicitOutput = last.GetInputsArray()[0];
        }

        // A stateful plan reads each next state once more, in its trailing state write (appended after compilation):
        // fusion must keep those values observable rather than fold them into a consumer.
        HashSet<ILazyNode>? observableNodes = null;
        if (stateUpdates is { Count: > 0 })
        {
            observableNodes = new HashSet<ILazyNode>(stateUpdates.Select(update => update.Next?.LazySource).OfType<ILazyNode>());
        }
        if (explicitOutput?.LazySource is ILazyNode primaryNode)
            (observableNodes ??= new HashSet<ILazyNode>()).Add(primaryNode);
        // A tensor the forward kept or detached is read after the plan runs too; fused into a consumer, replays would
        // stop writing it and it would keep the first execution's values.
        if (scope.RetainedNodes is { Count: > 0 } retained)
            (observableNodes ??= new HashSet<ILazyNode>()).UnionWith(retained);
        var compiler = new LazyGraphCompiler(observableOutputs: observableNodes);
        List<ILazyNode> optimized;
        var priorDynamic = SparseLinearFusionPattern.t_dynamicLeaves;
        if (explicitInput is not null || explicitInputs is not null || stateUpdates is { Count: > 0 })
        {
            var dynamicLeaves = new HashSet<object>(ReferenceEqualityComparer<object>.Instance);
            if (priorDynamic is not null) dynamicLeaves.UnionWith(priorDynamic);
            if (explicitInput is not null) dynamicLeaves.Add(explicitInput);
            if (explicitInputs is not null) dynamicLeaves.UnionWith(explicitInputs);
            if (stateUpdates is not null) dynamicLeaves.UnionWith(stateUpdates.Select(update => update.State).Where(state => state is not null));
            SparseLinearFusionPattern.t_dynamicLeaves = dynamicLeaves;
        }
        try { optimized = compiler.Compile(scope.Nodes); }
        finally { SparseLinearFusionPattern.t_dynamicLeaves = priorDynamic; }

        // A compiled inference plan is homogeneous in T. Cross-type nodes cannot be represented
        // by CompiledStep<T>, and silently ignoring them used to produce partial plans whose
        // outputs were stale or uninitialized. Reject the graph until heterogeneous mutable-input
        // rebinding and type-erased compiled steps are implemented as one coherent feature.
        if (optimized.Count == 0)
            throw new GraphCaptureNotSupportedException(
                nameof(Compile),
                GraphCaptureLimitation.NoCompilableOperations,
                "The captured inference graph contains no compilable tensor operations.");

        // A step computed in another element type (a cast out of T, ops on that type, the cast back) replays as one
        // step per cast back to T; a value that never returns to T is refused here.
        var crossTypeRegions = HeterogeneousInferenceRegions<T>.Build(optimized);

        if (explicitOutput is not null)
        {
            if (explicitOutput.LazySource is not ILazyNode outputNode || !optimized.Contains(outputNode))
                throw new GraphCaptureNotSupportedException(
                    nameof(Compile),
                    GraphCaptureLimitation.UnrootedOutput,
                    "The requested inference output is not rooted in the captured graph. " +
                    "An eager operation escaped graph capture, so compiling would freeze stale data.");
        }

        var consumedOutputs = new HashSet<Tensor<T>>(Autodiff.ReferenceEqualityComparer<Tensor<T>>.Instance);
        foreach (var node in optimized)
        {
            if (node is LazyNode<T> consumer)
            {
                foreach (var inp in consumer.GetInputsArray())
                    consumedOutputs.Add(inp);
            }
        }

        var steps = new List<CompiledStep<T>>();
        foreach (var node in optimized)
        {
            if (node is LazyNode<T> typed)
            {
                if (typed.OpName is "RMSNormRms" or "LayerNormMean" or "LayerNormVariance" or "BatchNormBatchMean" or "BatchNormBatchVariance"
                    && !consumedOutputs.Contains(typed.Output)
                    && (observableNodes is null || !observableNodes.Contains(typed))
                    && !ReferenceEquals(typed.Output, explicitOutput))
                {
                    typed.IsRealized = true;
                    typed.ClearOutputLazySource();
                    continue;
                }

                steps.Add(new CompiledStep<T>(
                    typed.OpName,
                    typed.Execute,
                    typed.Output,
                    typed.GetInputsArray(),
                    typed.BackwardFn,
                    typed.SavedState));
                // Same fix as CompiledTrainingPlan.cs (issue #350): the
                // plan's Execute() method runs the lazy executes through
                // its captured engine; clearing IsRealized + LazySource
                // here prevents downstream tensor[i] / GetFlat / AsSpan
                // reads from re-running Execute on the GPU's
                // RecordingEngine and silently truncating to float
                // precision. The plan owns materialization from now on.
                typed.IsRealized = true;
                typed.ClearOutputLazySource();
            }
            else if (crossTypeRegions.TryGetStep(node, out var regionStep))
            {
                steps.Add(regionStep);
            }
        }
        foreach (var foreignNode in crossTypeRegions.ForeignNodes)
        {
            foreignNode.IsRealized = true;
            foreignNode.ClearOutputLazySource();
        }

        // Owns the pinned arrays of the specialized steps until the plan is disposed
        var specializedForwards = new CompiledTrainingPlan<T>.SpecializedForwards();

        // Determine the mutable plan input from the caller's existing API
        // contract. If the Tensor<T> cache overload supplied an explicit
        // tensor, that exact tensor is the input slot. If the shape overload
        // supplied only a shape, use the first traced leaf tensor with that
        // shape and treat all other leaves as frozen constants. This fixes
        // #304's weights.MatrixMultiply(query) case where the first op input
        // is a frozen weight matrix, not the variable query.
        Tensor<T>? inputTensor;
        Tensor<T>[]? compiledInputTensors;
        int[] inputShape;
        if (explicitInputs is not null)
        {
            // Multi-input plan: every supplied tensor is a mutable input slot. Validate each
            // is a traced leaf so a caller can never pass a tensor the graph doesn't read and
            // silently get it baked (the exact failure this path exists to prevent). The first
            // input is the primary shape used for IsValid()/cache identity, matching the
            // single-input contract where the noisy-sample shape keys the plan.
            ValidateExplicitInputsAreLeaves(steps, explicitInputs);
            inputTensor = null;
            compiledInputTensors = explicitInputs;
            inputShape = explicitInputs.Length > 0
                ? (int[])explicitInputs[0]._shape.Clone()
                : Array.Empty<int>();
        }
        else
        {
            inputTensor = SelectCompiledInputTensor(steps, explicitInput, requestedInputShape);
            compiledInputTensors = null;
            inputShape = requestedInputShape is not null
                ? (int[])requestedInputShape.Clone()
                : inputTensor is not null
                    ? (int[])inputTensor._shape.Clone()
                    : Array.Empty<int>();
        }

        // The mutable input slots are written in place by SetInputs on every call, while specialization below
        // captures each slot's backing array once. A slot that shares its storage copy-on-write (a caller that
        // cloned its input before tracing, which Clone() does by default) would detach on that first write and leave
        // the kernels reading the trace-time array: every later call returned the first input's result. Privatize the
        // slots now, before anything captures their arrays (the contract PrepareForInPlaceWrite documents).
        ThrowIfInputReadOnHost(compiledInputTensors ?? (inputTensor is null ? Array.Empty<Tensor<T>>() : new[] { inputTensor }),
            forwardHostReads);
        foreach (var slot in compiledInputTensors ?? (inputTensor is null ? Array.Empty<Tensor<T>>() : new[] { inputTensor }))
            slot.PrepareForInPlaceWrite();

        // Run step-mutating optimization passes BEFORE specialization.
        // Specialization pins raw pointers into each input/output buffer
        // at compile time; any pass that reorders steps or rebinds a
        // tensor's storage afterward would leave those pinned pointers
        // targeting the wrong memory. In particular:
        //   * OperatorReorderingPass changes the observed lifetime of each
        //     tensor (lastUse shifts when a consumer is pulled earlier).
        //   * MemoryPlanningPass then rebinds tensors to share storage
        //     with donors that died at the NEW position.
        // Running them before specialization means the specializer pins
        // the correct post-rebind, post-reorder tensors. Fixes the "final
        // TensorAdd writes to the wrong buffer" failure that surfaced as
        // ONNX Erf / Gelu / MNIST returning an upstream intermediate's
        // value instead of the declared output.
        // The state writes are appended after the passes (no pass may move or drop them), so the passes must keep
        // each next value's storage live to the end: memory planning would otherwise donate it after its last
        // original reader, and the state write would copy whatever the later step wrote there.
        var protectedOutputs = new List<Tensor<T>>();
        if (explicitOutput is not null) protectedOutputs.Add(explicitOutput);
        if (stateUpdates is not null)
            protectedOutputs.AddRange(stateUpdates.Select(update => update.Next).Where(next => next is not null));
        // A tensor the forward kept or detached (LazyTensorScope.RetainedNodes) is read after Execute like the output.
        // Memory planning must not count it dead after its last reader in the plan and hand its storage to a later
        // result: the caller's reference would then show that result's values.
        var retainedOutputs = new List<Tensor<T>>();
        if (scope.RetainedNodes is { Count: > 0 } retainedNodes)
        {
            foreach (var kept in retainedNodes.OfType<LazyNode<T>>().Select(node => node.Output).Where(kept => kept is not null))
            {
                if (!protectedOutputs.Contains(kept)) protectedOutputs.Add(kept);
                if (!ReferenceEquals(kept, explicitOutput) && !retainedOutputs.Contains(kept)) retainedOutputs.Add(kept);
            }
        }
        steps = RunStepMutatingPasses(steps, engine, protectedOutputs);
        if (scope.DeferredProgramOutputs)
        {
            // Materialize only the storages that survived planning. CPU kernels
            // can bind backing arrays during specialization. A missing buffer
            // then would leave the plan reading a different array at replay.
            // Read the storage directly so no recorded operation runs here.
            for (int i = 0; i < steps.Count; i++)
            {
                var buffer = steps[i].OutputBuffer;
                if (buffer.HasDeferredHostStorage)
                    _ = buffer._storage.GetVector().AsSpanUnmarked().Length;
            }
        }
        Tensor<T>[] stateTensors = Array.Empty<Tensor<T>>();
        if (stateUpdates is { Count: > 0 })
        {
            if (explicitOutput is null)
                throw new ArgumentException("A stateful plan needs an explicit output.", nameof(explicitOutput));
            stateTensors = AppendStateAssignSteps(steps, stateUpdates, compiledInputTensors ?? Array.Empty<Tensor<T>>());
        }

        // Build specialized forward actions (same optimization as CompiledTrainingPlan)
        var specializedSteps = new CompiledStep<T>[steps.Count];
        var mutableInputs = compiledInputTensors ??
            (inputTensor is null ? Array.Empty<Tensor<T>>() : new[] { inputTensor });
        var producedStorages = ProducedStorages(steps);
        // The specializations below are host kernels over pinned host arrays. A GPU engine's plan keeps its steps on
        // the engine: specialized, they ran on the CPU (each consumer re-uploaded the result) and could not be
        // recorded by an inference graph capture.
        bool hostSpecialize = !engine.TryGet<DirectGpuTensorEngine>(out _);
        for (int i = 0; i < steps.Count; i++)
        {
            var step = steps[i];
            if (!hostSpecialize)
            {
                specializedSteps[i] = step;
                continue;
            }

            // Transpose optimization: operate on exact logical spans so ArrayPool
            // padding, Memory<T> base offsets, and COW output storage are respected.
            // Non-contiguous views retain the stride-aware engine fallback.
            if (step.OpType == OpType.TensorTranspose && step.Inputs.Length == 1 && step.Inputs[0].Rank == 2)
            {
                var capturedInput = step.Inputs[0];
                var capturedOutput = step.OutputBuffer;
                bool canUseFastPath = capturedInput.IsContiguous && capturedOutput.IsContiguous;

                if (canUseFastPath)
                {
                    // Fast path: exact logical span access (contiguous tensors may
                    // have non-zero offsets or pool-padded backing storage).
                    int rows = capturedInput._shape[0];
                    int cols = capturedInput._shape[1];
                    specializedSteps[i] = new CompiledStep<T>(
                        step.OpName,
                        (eng, o) =>
                        {
                            using var srcLease = capturedInput.Lease();
                            var src = srcLease.Span;
                            using var dstLease = capturedOutput.LeaseWritable();
                            var dst = dstLease.Span;
                            for (int r = 0; r < rows; r++)
                                for (int c = 0; c < cols; c++)
                                    dst[c * rows + r] = src[r * cols + c];
                            capturedOutput.IncrementVersion();
                        },
                        step.OutputBuffer,
                        step.Inputs,
                        step.BackwardFn,
                        step.SavedState);
                }
                else
                {
                    // Safe path: use engine transpose for views/slices with offset
                    specializedSteps[i] = new CompiledStep<T>(
                        step.OpName,
                        (eng, o) =>
                        {
                            var transposed = eng.TensorTranspose(capturedInput);
                            using var transposedKeep1 = new KeepAliveScope(transposed);
                            using var capturedOutputKeep1 = new KeepAliveScope(capturedOutput);
                            transposed.AsSpanUnmarked().CopyTo(capturedOutput.AsWritableSpanUnmarked());
                        },
                        step.OutputBuffer,
                        step.Inputs,
                        step.BackwardFn,
                        step.SavedState);
                }
                continue;
            }

            bool allowCachedB = !IsMutableSecondMatMulInput(step, mutableInputs, producedStorages);
            var specialized = specializedForwards.TryBuild(step, allowCachedB);
            if (specialized != null)
            {
                // Wrap the specialized action as a CompiledStep with the optimized execute
                var output = step.OutputBuffer;
                var action = specialized;
                specializedSteps[i] = new CompiledStep<T>(
                    step.OpName,
                    (eng, o) => action(eng),
                    output,
                    step.Inputs,
                    step.BackwardFn,
                    step.SavedState);
            }
            else
            {
                specializedSteps[i] = step;
            }
        }

        // Run CPU-level optimization passes (spectral decomposition, dataflow fusion)
        var optimizedSteps = hostSpecialize ? RunCpuOptimizationPasses(specializedSteps, engine, protectedOutputs, mutableInputs) : specializedSteps;

        // Clear LazySource on all compiled output tensors to prevent auto-materialization
        // from re-triggering lazy graph execution after compilation
        foreach (var step in optimizedSteps)
            step.OutputBuffer.LazySource = null;

        // Prefer the caller's returned tensor (#228). When the forward ends in
        // a pure-view op, explicitOutput shares storage with one of the step
        // output buffers â€” writes to the producer buffer flow through the view
        // at Execute() time. When the forward returns a regular lazy-node
        // output, explicitOutput is that node's output buffer itself.
        //
        // Legacy no-explicit-output path still uses the last-step heuristic so
        // internal callers (AutoTracer, tests constructing scopes directly)
        // keep working unchanged.
        Tensor<T> finalOutput;
        if (explicitOutput is not null)
        {
            // Issue #238 partial mitigation: if the plan captured zero steps
            // (e.g., a pure cross-type chain where every node is a
            // CrossTypeLazyNode or a LazyNode<OtherT> â€” neither of which
            // Compile currently admits into steps), the lazy source chain
            // is the ONLY way the output ever gets populated. Clearing
            // LazySource here would strand the output at its uninitialised
            // rent value. When optimizedSteps IS non-empty, the output
            // already shares storage with a compiled-step buffer (or the
            // forward ended in a view op whose producer IS in steps), so
            // clearing is safe.
            if (optimizedSteps.Length > 0)
                explicitOutput.LazySource = null;
            finalOutput = explicitOutput;
        }
        else
        {
            finalOutput = optimizedSteps.Length > 0
                ? optimizedSteps[optimizedSteps.Length - 1].OutputBuffer
                : new Tensor<T>(new int[] { 0 });
        }
        TensorStorageLeaseSet? storageLeases = CaptureStorageLeases(
            optimizedSteps,
            finalOutput,
            compiledInputTensors ?? (inputTensor is null ? Array.Empty<Tensor<T>>() : new[] { inputTensor }),
            crossTypeRegions.ForeignNodes);
        try
        {
            var plan = new CompiledInferencePlan<T>(
                optimizedSteps, finalOutput, engine, inputShape, inputTensor, specializedForwards,
                compiledInputTensors: compiledInputTensors,
                storageLeases: storageLeases);
            plan._stateTensors = stateTensors;
            plan._crossTypeNodes = crossTypeRegions.ForeignNodes;
            // A cross-type step runs host conversions between element types, which a captured CUDA graph cannot replay.
            if (!crossTypeRegions.IsEmpty) plan._graphCaptureDisabled = true;
            plan._retainedOutputs = retainedOutputs.Where(kept => !ReferenceEquals(kept, finalOutput)).ToArray();
            if (stateTensors.Length > 0) ValidateStateStepsSurvived(optimizedSteps, stateTensors);
            // Only when a pass replaced steps: otherwise the executed steps already are the recorded ones.
            if (!ReferenceEquals(optimizedSteps, specializedSteps)) plan._exportSteps = specializedSteps;
            storageLeases = null;
            scope.ReleaseStorageLeases();
            return plan;
        }
        finally
        {
            storageLeases?.Dispose();
        }
    }

    // A forward that read a plan input on the host (its values, through an indexer, ToArray or AsSpan) while tracing
    // computed something outside the graph from that call's input. The plan would replay it with the first call's
    // values for every later input, so the trace is refused as any other host read is.
    private static void ThrowIfInputReadOnHost(Tensor<T>[] slots, IReadOnlyCollection<object> hostReads)
    {
        if (hostReads.Count == 0) return;
        var read = hostReads as ICollection<object> ?? hostReads.ToList();
        for (int i = 0; i < slots.Length; i++)
        {
            if (!read.Contains(slots[i].StorageIdentity)) continue;
            throw new GraphCaptureNotSupportedException(
                nameof(Compile),
                GraphCaptureLimitation.HostBoundary,
                $"The forward read the values of its input{(slots.Length > 1 ? $" {i}" : "")} on the host while tracing, so " +
                "whatever it computed from them ran outside the graph and would replay the first call's input as a " +
                "stale constant. Express that computation with engine operations to make the forward compilable.");
        }
    }

    private static TensorStorageLeaseSet CaptureStorageLeases(
        CompiledStep<T>[] steps,
        Tensor<T> finalOutput,
        Tensor<T>[] compiledInputs,
        ILazyNode[]? crossTypeNodes = null)
    {
        var leases = new TensorStorageLeaseSet();
        try
        {
            for (int i = 0; i < steps.Length; i++) leases.Add(steps[i]);
            leases.Add(finalOutput);
            for (int i = 0; i < compiledInputs.Length; i++) leases.Add(compiledInputs[i]);
            if (crossTypeNodes is not null)
                for (int i = 0; i < crossTypeNodes.Length; i++) crossTypeNodes[i].AddStorageLeases(leases);
            return leases;
        }
        catch
        {
            leases.Dispose();
            throw;
        }
    }

    private void RefreshStorageLeasesAfterRebind()
    {
        var replacement = CaptureStorageLeases(_steps, _finalOutput, _compiledInputTensors, _crossTypeNodes);
        var previous = _storageLeases;
        _storageLeases = replacement;
        previous?.Dispose();
    }

    /// <summary>
    /// Verifies every tensor the caller declared as a mutable input is actually a traced leaf
    /// (a tensor the graph consumes but no step produces). A tensor that fails this check is one
    /// the forward never reads directly â€” re-binding it via <c>SetInputs</c> would have no effect
    /// and the value the graph actually uses would stay frozen at its trace-time content. Fail
    /// closed with a clear message so the caller falls back to eager rather than replaying stale data.
    /// </summary>
    private static void ValidateExplicitInputsAreLeaves(List<CompiledStep<T>> steps, Tensor<T>[] explicitInputs)
    {
        var leaves = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        foreach (var leaf in EnumerateLeafInputs(steps))
            leaves.Add(leaf);
        // A persistent tensor an in-place step writes (a KV cache a decode op appends to) is read by the graph directly
        // too: the step that writes it reads it first. Its only producers are those in-place writes, so it is a slot
        // whose value the caller supplies and every execution advances, not a computed intermediate.
        var producedOutOfPlace = new HashSet<Tensor<T>>(steps.Where(step => !IsInPlaceStep(step)).Select(step => step.OutputBuffer),
            ReferenceEqualityComparer<Tensor<T>>.Instance);
        foreach (var step in steps.Where(step => IsInPlaceStep(step) && !producedOutOfPlace.Contains(step.OutputBuffer)))
            leaves.Add(step.OutputBuffer);

        for (int i = 0; i < explicitInputs.Length; i++)
        {
            var inp = explicitInputs[i]
                ?? throw new ArgumentException($"explicitInputs[{i}] is null.", nameof(explicitInputs));
            if (!leaves.Contains(inp))
                throw new InvalidOperationException(
                    $"explicitInputs[{i}] (shape [{string.Join(",", inp._shape)}]) is not a traced leaf of " +
                    "the captured graph â€” the forward never reads it directly, so it cannot be a mutable " +
                    "input slot. Pass the exact tensor object the graph consumes, with no reshape/clone " +
                    "between capture and first use.");
        }
    }

    private static Tensor<T>? SelectCompiledInputTensor(
        List<CompiledStep<T>> steps,
        Tensor<T>? explicitInput,
        int[]? requestedInputShape)
    {
        if (explicitInput is not null)
            return explicitInput;

        if (steps.Count == 0)
            return null;

        if (requestedInputShape is not null)
        {
            // When the caller pinned a specific input shape, it must
            // resolve to EXACTLY ONE traced leaf. Silent fallbacks were:
            //   - 0 matches â†’ return steps[0].Inputs[0] (compiles a
            //     constant as the input slot â€” silent wrong-result bug)
            //   - 2+ matches â†’ return the first match (graphs with
            //     repeated shapes silently bind the wrong leaf)
            // Fail closed in both cases so SetInputs(...) at run time can
            // never flow into a compiled-as-constant slot.
            Tensor<T>? matched = null;
            int matchCount = 0;
            foreach (var leaf in EnumerateLeafInputs(steps))
            {
                if (ShapesEqual(leaf._shape, requestedInputShape))
                {
                    matched = leaf;
                    matchCount++;
                    if (matchCount > 1) break; // already enough to fail
                }
            }
            if (matchCount == 0)
                throw new InvalidOperationException(
                    $"Compile(explicitInputShape=[{string.Join(",", requestedInputShape)}]) " +
                    "could not resolve any traced leaf with that shape. The forward " +
                    "trace did not consume an input matching that shape â€” verify the " +
                    "shape and that the input is actually read by the captured graph.");
            if (matchCount > 1)
                throw new InvalidOperationException(
                    $"Compile(explicitInputShape=[{string.Join(",", requestedInputShape)}]) " +
                    "is ambiguous â€” the forward trace contains multiple distinct leaves " +
                    "with that shape. Pass the input tensor explicitly via " +
                    "Compile(explicitInput, ...) so the compiler knows which leaf is " +
                    "the mutable input slot.");
            return matched;
        }

        return steps[0].Inputs.Length > 0 ? steps[0].Inputs[0] : null;
    }

    private static IEnumerable<Tensor<T>> EnumerateLeafInputs(List<CompiledStep<T>> steps)
    {
        var produced = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        for (int i = 0; i < steps.Count; i++)
            produced.Add(steps[i].OutputBuffer);

        var seen = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        for (int i = 0; i < steps.Count; i++)
        {
            var inputs = steps[i].Inputs;
            for (int j = 0; j < inputs.Length; j++)
            {
                var input = inputs[j];
                if (produced.Contains(input))
                    continue;
                if (seen.Add(input))
                    yield return input;
            }
        }
    }

    private sealed class ReferenceEqualityComparer<TItem> : IEqualityComparer<TItem> where TItem : class
    {
        public static readonly ReferenceEqualityComparer<TItem> Instance = new();
        public bool Equals(TItem? x, TItem? y) => ReferenceEquals(x, y);
        public int GetHashCode(TItem obj) => RuntimeHelpers.GetHashCode(obj);
    }

    /// <summary>The storages the plan's steps write: none of them is a frozen constant.</summary>
    private static HashSet<object> ProducedStorages(IEnumerable<CompiledStep<T>> steps)
    {
        var produced = new HashSet<object>(Autodiff.ReferenceEqualityComparer<object>.Instance);
        foreach (var step in steps) produced.Add(step.OutputBuffer.StorageIdentity);
        return produced;
    }

    private static bool IsMutableSecondMatMulInput(
        CompiledStep<T> step, Tensor<T>[] mutableInputs, HashSet<object> producedStorages)
    {
        if (step.OpType != OpType.TensorMatMul || step.Inputs.Length < 2)
            return false;

        // B computed by the plan itself (a traced transpose of the weight, say) is rewritten on every replay and
        // holds nothing yet at compile time: caching or registering it as a frozen weight packed that empty buffer
        // once and replayed it forever. Storage, not tensor identity: a view of a step's output is just as live.
        if (producedStorages.Contains(step.Inputs[1].StorageIdentity))
            return true;

        for (int i = 0; i < mutableInputs.Length; i++)
        {
            if (ReferenceEquals(step.Inputs[1], mutableInputs[i])
                || ReferenceEquals(step.Inputs[1].StorageIdentity, mutableInputs[i].StorageIdentity))
                return true;
        }

        return false;
    }

    /// <summary>
    /// Pre-specialization passes: all passes that mutate the step list
    /// (reorder, fuse, eliminate, rebind) must run before specialization
    /// pins raw pointers. Mirrors the same enable flags used by the
    /// post-specialization <see cref="RunCpuOptimizationPasses"/> path,
    /// but skips passes that wrap Execute delegates (PointwiseFusion,
    /// DataflowFusion) to keep the specialization layer free of
    /// pre-fused opaque closures that would defeat subsequent pins.
    /// </summary>
    private static List<CompiledStep<T>> RunStepMutatingPasses(
        List<CompiledStep<T>> steps,
        IEngine engine,
        IReadOnlyList<Tensor<T>> protectedOutputs)
    {
        if (steps.Count < 4) return steps;

        // OperatorReorderingPass and MemoryPlanningPass run here, pre-specialization, so the
        // specializer pins the correct post-reorder/post-rebind tensors. These passes are now
        // correct for the attention fan-out topology (one shared input feeding q/k/v through
        // matmul->reshape->permute, joined at scaled-dot-product attention). The historical
        // miscompile (#1624) was NOT in these passes: MemoryPlanningPass legally donates a
        // buffer that dies at its original last-use, but the later BlasBatchPass HOISTS grouped
        // matmuls to a single position and could move an aliased matmul write ahead of the
        // donor buffer's last consumer. The fix lives in BlasBatchPass (it now refuses to batch
        // matmuls whose output buffer was aliased by MemoryPlanning) â€” see BlasBatchPass.HasAliasedOutput.
        // Verified eager-parity across the full attention/SDPA fan-out suite (MultiInputReplayAliasingTests).
        var arr = steps.ToArray();
        var reordering = new AiDotNet.Tensors.Engines.Optimization.OperatorReorderingPass();
        if (reordering.IsEnabled && reordering.TryOptimize(arr, engine) is { } reordered)
            arr = reordered;

        // Memory planning shares host storage between tensors whose lifetimes do not overlap. On the GPU engine that
        // saves host memory only, and the engine caches device buffers per host backing array, so tenants of one array
        // can share device state. Measured: with it, a stacked recurrent decode's later layers read an earlier layer's
        // values (wrong next states); without it, they match the CPU engine. GPU plans skip it.
        var memoryPlanning = new AiDotNet.Tensors.Engines.Optimization.MemoryPlanningPass();
        if (memoryPlanning.IsEnabled && !engine.TryGet<DirectGpuTensorEngine>(out _) &&
            memoryPlanning.TryOptimize(arr, engine, protectedOutputs) is { } memoryPlanned)
            arr = memoryPlanned;

        return new List<CompiledStep<T>>(arr);
    }

    /// <summary>
    /// Runs CPU-level optimization passes on the compiled steps.
    /// Currently: spectral decomposition (Phase A) and dataflow fusion (Phase B).
    /// Each pass is independently toggleable via TensorCodecOptions.
    /// </summary>
    private static CompiledStep<T>[] RunCpuOptimizationPasses(CompiledStep<T>[] steps, IEngine engine, List<Tensor<T>> protectedOutputs,
        Tensor<T>[] mutableInputs)
    {
        // A/B testing showed that optimization passes have net NEGATIVE value for small-to-medium
        // inference plans. The raw compiled plan (direct BLAS/SIMD dispatch) is already 300-4500x
        // faster than eager. Passes add compile-time overhead that doesn't pay off at runtime.
        //
        // Only run passes for large plans (20+ steps) where fusion can amortize the overhead,
        // or for plans of at least eight steps with a convolution, batch normalization, or matrix multiply.
        const int MinStepsForPasses = 20;
        bool hasConvOrAttention = false;
        for (int i = 0; i < steps.Length && !hasConvOrAttention; i++)
        {
            bool isHeavyOp = steps[i].OpType is OpType.Conv2D or OpType.DepthwiseConv2D
                or OpType.BatchNorm or OpType.TensorMatMul;
            if (isHeavyOp && steps.Length >= 8)
                hasConvOrAttention = true;
        }

        if (steps.Length < MinStepsForPasses && !hasConvOrAttention)
            return steps;

        // Reordering + memory planning already ran pre-specialization in
        // Compile(); re-running them here would reorder steps whose inputs
        // are pinned to specific memory (spec stage pinned GCHandles), and
        // would rebind storage that spec has already captured as raw
        // pointers. Either produces silently-wrong output.
        ICpuOptimizationPass[] passes =
        {
            new ConstantFoldingPass(),
            new ForwardCSEPass(),
            new ConvBnFusionPass(),
            new DiffusionFusionPass(), // Patterns 11-14: GroupNorm+SiLU, Conv+Bias+SiLU, Add+GroupNorm (#181)
            new PointwiseFusionPass(),
            new AttentionFusionPass(),
            new BlasBatchPass(),
            new SpectralDecompositionPass(),
            new DataflowFusionPass(),
            new MixedPrecisionPass(),
            new TileSchedulingPass(),     // L1/L2 tile sizing for GEMM/Conv (#182)
        };

        // The fusion passes build host kernels over the steps' host arrays: in a GPU engine's plan those arrays are not
        // authoritative (a device-resident value, a state the plan writes on the device), so only the device-agnostic
        // passes, which keep the engine's own steps, run there.
        bool gpuPlan = engine.TryGet<DirectGpuTensorEngine>(out _);
        var current = steps;
        foreach (var pass in passes)
        {
            if (!pass.IsEnabled) continue;
            if (gpuPlan && pass is not (ConstantFoldingPass or ForwardCSEPass)) continue;
            var optimized = pass is PointwiseFusionPass pointwise
                ? pointwise.TryOptimize(current, engine, protectedOutputs) : pass.TryOptimize(current, engine);
            // These two compute new weights from the traced ones while the plan is compiled. The other passes read the
            // tensors when a step runs.
            if (optimized is not null && pass is ConvBnFusionPass or SpectralDecompositionPass)
                optimized = KeepComputedWeightsCurrent(current, optimized, pass, engine, mutableInputs);
            if (optimized != null && protectedOutputs.All(output =>
                    !current.Any(step => ReferenceEquals(step.OutputBuffer, output))
                    || optimized.Any(step => ReferenceEquals(step.OutputBuffer, output))))
                current = optimized;
        }
        return current;
    }

    /// <summary>
    /// Registers the sources of every step <paramref name="pass"/> computed weights for, so that the step is computed
    /// again when one of them was written since: by an optimizer, by the caller or by loading a checkpoint. A step whose
    /// sources the plan itself produces, or gets as an input, has no fixed weights to compute from and stays as it was.
    /// </summary>
    private static CompiledStep<T>[] KeepComputedWeightsCurrent(CompiledStep<T>[] before, CompiledStep<T>[] after,
        ICpuOptimizationPass pass, IEngine engine, Tensor<T>[] mutableInputs)
    {
        var changing = ProducedStorages(before);
        foreach (var input in mutableInputs) changing.Add(input.StorageIdentity);
        var unchanged = new HashSet<CompiledStep<T>>(before, ReferenceEqualityComparer<CompiledStep<T>>.Instance);
        var result = new List<CompiledStep<T>>(after.Length);
        int next = 0;
        foreach (var step in after)
        {
            // Both passes replace a run of steps by one that writes the output of the run's last step.
            int last = next;
            while (last < before.Length && !ReferenceEquals(before[last].OutputBuffer, step.OutputBuffer)) last++;
            if (last == before.Length)
                throw new InvalidOperationException($"{pass.Name} returned a step whose output none of its source steps writes.");
            var group = before.Skip(next).Take(last - next + 1).ToArray();
            next = last + 1;
            if (unchanged.Contains(step))
            {
                result.AddRange(group);
                continue;
            }

            var data = group[0].Inputs[0];
            var sources = group.SelectMany(source => source.Inputs)
                .Where(input => !ReferenceEquals(input, data) && !group.Any(source => ReferenceEquals(source.OutputBuffer, input)))
                .Distinct(ReferenceEqualityComparer<Tensor<T>>.Instance).ToArray();
            if (sources.Any(source => changing.Contains(source.StorageIdentity))) result.AddRange(group);
            else result.Add(RecomputedWhenChanged(step, group, sources, pass, engine));
        }
        return result.ToArray();
    }

    private static CompiledStep<T> RecomputedWhenChanged(CompiledStep<T> step, CompiledStep<T>[] group, Tensor<T>[] sources,
        ICpuOptimizationPass pass, IEngine engine)
    {
        var computedFrom = new CompileTimeSources<T>(sources);
        CompiledStep<T>? current = step;
        return new CompiledStep<T>(
            step.OpName,
            (eng, output) =>
            {
                if (computedFrom.Changed())
                {
                    computedFrom.Record();
                    // Null when the new values no longer allow it: the steps it replaced run instead.
                    current = !computedFrom.RewrittenWithoutNotice
                        && pass.TryOptimize(group, engine) is { Length: 1 } again ? again[0] : null;
                }
                if (current is not null) current.Execute(eng, output);
                else foreach (var source in group) source.Execute(eng, source.OutputBuffer);
            },
            step.OutputBuffer,
            step.Inputs,
            step.BackwardFn,
            step.SavedState);
    }
}
