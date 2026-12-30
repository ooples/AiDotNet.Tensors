using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Records tensor operations for reverse-mode automatic differentiation.
/// When a GradientTape is active (via <c>using</c>), engine operations automatically
/// record their forward computation and backward functions, enabling gradient computation.
/// </summary>
/// <typeparam name="T">The numeric type of tensor elements.</typeparam>
/// <remarks>
/// <para>Follows the ambient context pattern (like PyTorch's autograd). Operations check
/// <see cref="Current"/> and record only when a tape is active — zero overhead otherwise.</para>
/// <para>Supports nesting: inner tapes record independently and restore the parent on dispose.</para>
/// <para><b>Usage:</b></para>
/// <code>
/// using (var tape = new GradientTape&lt;float&gt;())
/// {
///     var z = engine.TensorMatMul(x, w);    // Recorded
///     var y = engine.ReLU(z);                // Recorded
///     var grads = tape.ComputeGradients(y, sources: new[] { w });
///     var dW = grads[w];
/// }
/// </code>
/// </remarks>
public sealed class GradientTape<T> : IDisposable
{
    /// <summary>
    /// Thread-local current gradient tape for ambient context pattern.
    /// When a tape is active, engine operations record to it automatically.
    /// </summary>
    [ThreadStatic]
    private static GradientTape<T>? _current;

    /// <summary>
    /// Gets the current gradient tape for this thread, if any.
    /// Engine operations check this to decide whether to record.
    /// </summary>
    public static GradientTape<T>? Current => _current;

    /// <summary>
    /// Sets the current tape for this thread. Used by instance methods
    /// to modify the thread-local static field.
    /// </summary>
    private static void SetCurrentTape(GradientTape<T>? tape) => _current = tape;

    /// <summary>
    /// Test-isolation hook: clears this thread's current-tape reference for
    /// <typeparamref name="T"/>. An undisposed tape pins <see cref="_current"/>
    /// (a ThreadStatic strong ref the finalizer cannot reach), so the harness
    /// clears it between tests. Not part of the public API.
    /// </summary>
    internal static void ResetCurrentForTests() => _current = null;

    /// <summary>
    /// Makes <paramref name="tape"/> this thread's recording tape until the returned scope is disposed, then restores
    /// the tape that was current before. For a backward that runs work under a nested tape but must record its result
    /// on the enclosing one.
    /// </summary>
    internal static CurrentTapeScope RecordOn(GradientTape<T>? tape)
    {
        var previous = _current;
        SetCurrentTape(tape);
        return new CurrentTapeScope(previous);
    }

    /// <summary>Restores the previously current tape on dispose (see <see cref="RecordOn"/>).</summary>
    internal readonly struct CurrentTapeScope : IDisposable
    {
        private readonly GradientTape<T>? _previous;

        internal CurrentTapeScope(GradientTape<T>? previous) => _previous = previous;

        public void Dispose() => SetCurrentTape(_previous);
    }

    private readonly GradientTape<T>? _parent;
    private readonly TapeEntryArena<T> _entries;
    private readonly GradientTapeOptions _options;
    private readonly bool _releaseStreamingActivations;
    private bool _lifecycleCounterRegistered;
    private IEngine _engine;
    private bool _engineExplicitlyBound;

    // ResolveEngineFromData can redirect a tape created while the process default is a GPU
    // engine back to CPU. CpuEngine is safe to share (AiDotNetEngine.Current does the same),
    // so retain one fallback per closed GradientTape<T> instead of allocating per tape/backward.
    private static readonly CpuEngine CpuFallbackEngine = new();

    /// <summary>
    /// Set when any tensor recorded onto this tape had its data on a GPU at record time.
    /// </summary>
    /// <remarks>
    /// This is what makes the backward FOLLOW THE DATA instead of guessing. Only 36 of the ~365
    /// differentiable CpuEngine ops call <see cref="BindEngineIfUnset"/>, so roughly nine in ten tapes
    /// were left on the constructor default of <c>AiDotNetEngine.Current</c> — the DirectGpu engine on
    /// any auto-detect host. A caller explicitly holding a <c>CpuEngine</c> and working in
    /// <c>double</c> therefore got its backward run on the GPU in fp32. Adding the missing 329 binding
    /// calls would fix it once and rot immediately, since every new op would have to remember.
    /// </remarks>
    private bool _sawGpuResidentData;
    private readonly bool _savedReplayMode; // Saved ReplayMode from outer scope for nested tapes
    private bool _disposed;
    // Set true once a streaming backward (ComputeGradientsStreaming) has
    // destructively released a PERSISTENT tape's activation arena + GradFn graph.
    // A persistent tape is normally reusable, but after the streaming release its
    // _entries slots and node Output/Backward/Inputs are defaulted, so a later
    // Record / ComputeGradients would walk a corrupt graph. We fail fast with a
    // clear error instead of silently corrupting. Non-persistent tapes Reset()
    // their arena in the finally and are safe to re-record, so this is only armed
    // for persistent tapes.
    private bool _streamingActivationsReleased;
    // Deterministic per-step activation lifetime (GPU): the DirectGpu activation
    // cache that an outermost tape's forward populates is released wholesale on
    // Dispose via EvictActivationsCreatedAfter(_activationSnapshot), giving ~one-step
    // steady-state memory (PyTorch/JAX semantics) instead of leaning on the LRU byte
    // cap to drain a backlog. Only the engine instance captured at construction is
    // touched, and only entries newer than the snapshot — pre-existing cross-tape
    // intermediates are preserved. Null engine / non-GPU / nested tape => no-op.
    private readonly Engines.DirectGpuTensorEngine? _snapshotEngine;
    private readonly long _activationSnapshot;

    // GLOBAL tape-owned arena (extends #734). A top-level GradientTape with no
    // arena already active (i.e. not created through a model base or Optimize()
    // call site that opens its own TensorArena) CREATES and OWNS one for the
    // duration of the tape. This gives EVERY backprop path — including custom
    // training loops that go through none of those wrappers — zero-alloc training
    // after warmup with no per-path wiring. On Dispose the owned arena is
    // Dispose()d (pooling its large buffers to the cross-arena persistent pool and
    // restoring the previous arena); an externally-owned long-lived arena is left
    // to its owner and only Reset() per step (the pre-existing #1804 behaviour).
    private bool _ownsArena;
    private Helpers.TensorArena? _ownedArena;

    // The forward's rentals, recorded for GradientTapeOptions.ReleaseActivationsDuringBackward; the backward takes it.
    private Helpers.TensorArena.ForwardActivationLog? _activationLog;
    private Helpers.TensorArena? _activationLogArena;

    // Default ON (AIDOTNET_TAPE_OWNED_ARENA=0 turns it off). A TOP-LEVEL tape with no arena already active creates and
    // owns one for its lifetime, so a hand-rolled training loop - one that goes through no model base or Optimize()
    // call site, which open their own arena - recycles its step's buffers too. Without it every activation between
    // 85 KB and 1 MB was a fresh large-object-heap allocation whose churn forced gen-2 collections: a [128, 512]
    // ReLU cost ~300 us against ~67 us with the arena, a broadcast add ~298 us against ~17 us.
    // It was opt-in because the arena holds every activation it issues until the tape is disposed, which defeated
    // ComputeGradientsStreaming's activation release; a streaming backward now makes the arena give them up first
    // (TensorArena.DisownIssued). Gradient checkpointing replays each segment under its own nested arena.
    internal static bool EnableTapeOwnedArena
    {
        get => AutodiffOptions.TapeOwnedArena;
        set => AutodiffOptions.TapeOwnedArenaOption.SetOrClear(value);
    }


    /// <summary>
    /// Gets the number of operations recorded on this tape.
    /// </summary>
    public int EntryCount => _entries.Count;

    /// <summary>Internal access to tape entries for compiled backward hash validation.</summary>
    internal TapeEntryArena<T> Entries => _entries;

    // How many records a bounded tape (MaxEntries) has dropped since it was created. A caller that walks a span of
    // entries it just recorded (BackwardFunctions.TryCompositeBackward) compares it before and after: a drop means the
    // span is missing ops, and walking it would leave some inputs without a gradient.
    private long _droppedEntryCount;

    /// <summary>How many records this bounded tape has dropped at capacity (see <see cref="GradientTapeOptions.MaxEntries"/>).</summary>
    internal long DroppedEntryCount => _droppedEntryCount;

    /// <summary>True when a bounded tape has no room for another entry.</summary>
    internal bool IsAtCapacity => _options.MaxEntries > 0 && _entries.Count >= _options.MaxEntries;

    /// <summary>
    /// Builds requested-source reachability from this tape's own entries instead of the loss's GradFn graph. Set by a
    /// nested tape that recorded every op between its sources and its loss (a composite backward's private tape): the
    /// GradFn walk would cross into, and topologically sort, the entire outer graph behind the sources on every call.
    /// </summary>
    internal bool RelevanceFromOwnEntries { get; set; }

    /// <summary>
    /// Removes the last entry from the tape. Used by fused operations to replace
    /// individual entries with a single fused entry.
    /// </summary>
    internal void RemoveLastEntry()
    {
        if (_disposed) throw new ObjectDisposedException(nameof(GradientTape<T>));
        if (_entries.Count > 0)
        {
            ref var removed = ref _entries[_entries.Count - 1];
            DifferentiableOps.UnpinSavedStateTensors<T>(ref removed);
        }
        _entries.RemoveLast();
    }

    /// <summary>
    /// Releases saved-state pins owned by the first <paramref name="entryCount"/> entries.
    /// The per-entry ownership bit makes this safe when cleanup routes overlap or a persistent
    /// tape is replayed. Entries appended by createGraph backward remain pinned for their own
    /// later backward pass.
    /// </summary>
    private struct OwnedSavedStateReleaser : LinearAlgebra.ISavedStateOwnedTensorVisitor
    {
        private readonly Engines.DirectGpuTensorEngine _engine;
        internal OwnedSavedStateReleaser(Engines.DirectGpuTensorEngine engine) => _engine = engine;
        public void Visit(LinearAlgebra.ITensorStorageLeaseSource tensor) { }
        public void VisitOwned(LinearAlgebra.ITensorStorageLeaseSource tensor)
        {
            if (tensor is Tensor<T> typed)
                _engine.ReleaseDeadDeviceStorage(typed, afterQueuedWork: true);
        }
    }

    /// <summary>
    /// The storages of the tape's leaves (inputs no recorded op produced). A recorded view op (a reshape, a slice) can
    /// output a tensor that shares its leaf input's storage, so releasing that output at tape end would free the
    /// caller's leaf.
    /// </summary>
    private HashSet<object> LeafStorages(int limit)
    {
        var outputs = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        for (int i = 0; i < limit; i++)
            if (_entries[i].Output is { } output) outputs.Add(output);
        var leaves = new HashSet<object>(ReferenceEqualityComparer<object>.Instance);
        // The entry's input fields directly: GetInputsArray allocates for entries of up to three inputs.
        for (int i = 0; i < limit; i++)
        {
            ref var entry = ref _entries[i];
            if (entry.InputsOverflow is { } overflow)
            {
                for (int j = 0; j < overflow.Length; j++) AddLeaf(overflow[j]);
                continue;
            }
            AddLeaf(entry.Input0);
            if (entry.InputCount >= 2) AddLeaf(entry.Input1);
            if (entry.InputCount >= 3) AddLeaf(entry.Input2);
        }
        return leaves;

        void AddLeaf(Tensor<T>? input)
        {
            if (input is null || outputs.Contains(input)) return;
            leaves.Add(input.StorageIdentity);
            leaves.Add(input.DataVector);
        }
    }

    // Tensors an in-place op wrote: the caller's own, recorded as an entry's output (snapshot -> target), so the leaf
    // scan above cannot see them. Weak, so a persistent tape holds no target alive and needs no clearing at each reset.
    private System.Runtime.CompilerServices.ConditionalWeakTable<Tensor<T>, object>? _inPlaceTargets;
    private static readonly object InPlaceTargetMark = new();

    private bool IsInPlaceTarget(Tensor<T> tensor) => _inPlaceTargets is { } targets && targets.TryGetValue(tensor, out _);

    private void ReleaseSavedStatePins(int entryCount, bool releaseOwnedDeviceState = false)
    {
        var gpuEngine = releaseOwnedDeviceState
            ? (_engine.As<Engines.DirectGpuTensorEngine>() ?? _snapshotEngine)
            : null;
        bool releasePersistentOutputs = releaseOwnedDeviceState
            && _options.Persistent
            && _options.ReleaseDeviceActivationsAtLastUse;
        int limit = Math.Min(entryCount, _entries.Count);
        var leafStorages = releasePersistentOutputs ? LeafStorages(limit) : null;
        for (int i = 0; i < limit; i++)
        {
            ref var entry = ref _entries[i];
            if (gpuEngine is not null)
            {
                if (entry.SavedState is { Length: > 0 } saved)
                {
                    var releaser = new OwnedSavedStateReleaser(gpuEngine);
                    LinearAlgebra.SavedStateTensorTraversal.VisitWithOwnership(saved, ref releaser);
                }
                if (releasePersistentOutputs
                    && entry.Output is { } outTensor
                    && !gpuEngine.IsRegisteredPersistentOrParameter(outTensor)
                    && !leafStorages!.Contains(outTensor.StorageIdentity)
                    && !leafStorages.Contains(outTensor.DataVector)
                    && !IsInPlaceTarget(outTensor)
                    && (_retainGrad is null || !_retainGrad.Contains(outTensor))
                    && (_keptKeys is null || !_keptKeys.Contains(outTensor.DataVector))
                    && !Helpers.HostSync.IsRetained(outTensor.DataVector)
                    && (outTensor.GetBackingArrayForCacheLookupUnsafe() is not { } outArr || !Helpers.HostSync.IsRetained(outArr)))
                {
                    gpuEngine.ReleaseDeadActivation(outTensor);
                }
            }
            DifferentiableOps.UnpinSavedStateTensors<T>(ref entry);
        }
    }

    /// <summary>
    /// Gets the options for this tape.
    /// </summary>
    public GradientTapeOptions Options => _options;

    /// <summary>
    /// Gets the engine captured at tape construction time.
    /// This ensures backward passes use the same engine as the forward pass.
    /// </summary>
    public IEngine Engine => _engine;

    /// <summary>
    /// Records where a tensor's data lived when it was taped, so the backward can be dispatched to the
    /// device that actually holds it.
    /// </summary>
    /// <remarks>
    /// Called from the three <c>DifferentiableOps.Record*</c> entry points, which every differentiable
    /// op funnels through — one place instead of a binding call per op. An engine that binds itself
    /// explicitly always wins; this only decides the case where nothing did.
    /// </remarks>
    internal void NoteDataDevice(Tensor<T>? tensor)
    {
        if (_engineExplicitlyBound || tensor is null) return;
        if (_sawGpuResidentData && ReferenceEquals(tensor._gpuBackend, _dataBackend)) return;
        if (!tensor.HasPendingGpuData) return;
        // Only the backend is kept; the engine is resolved when the backward runs (ResolveEngineFromData). A persistent
        // tape records again after a backward, and by then the engine seen first may be disposed or the new entries may
        // live on another backend - the newest such backend wins.
        _sawGpuResidentData = true;
        _dataBackend = tensor._gpuBackend;
    }

    private Engines.DirectGpu.IDirectGpuBackend? _dataBackend;
    private IEngine _defaultEngine = null!;

    /// <summary>
    /// Picks the backward engine from where the taped data lives, unless an engine bound itself.
    /// </summary>
    /// <remarks>
    /// Deliberately NOT <c>AiDotNetEngine.Current</c> as a blanket default. Current reflects what the
    /// process auto-detected, not what this computation used, and defaulting to it silently moved
    /// CPU-resident double workloads onto a fp32 GPU backward. When GPU-resident data WAS taped,
    /// Current is the engine that produced it and staying there avoids a round trip.
    /// </remarks>
    private void ResolveEngineFromData()
    {
        if (_engineExplicitlyBound) return;
        if (_sawGpuResidentData)
        {
            // The engine that PRODUCED the data, not whatever engine was global when the tape was created: measured,
            // a tape over data from a test fixture's GPU engine ran its backward on the host whenever an earlier test
            // had left AiDotNetEngine.Current as a CpuEngine ("dA was computed on the host"). Prefer the tape's own
            // default when it drives that backend (several engines can share one); otherwise the registry's newest
            // live owner. Never a disposed engine.
            var engine = _defaultEngine.TryGet<DirectGpuTensorEngine>(out var own) && !own.IsDisposed
                         && ReferenceEquals(own.QueryBackend, _dataBackend)
                ? own
                : DirectGpuTensorEngine.EngineOwning(_dataBackend);
            if (engine is not null) _engine = engine;
            else if (_engine.As<DirectGpuTensorEngine>() is { IsDisposed: true }) _engine = CpuFallbackEngine;
            return;
        }
        if (_engine.Is<DirectGpuTensorEngine>()) _engine = CpuFallbackEngine;
    }

    /// <summary>
    /// Binds this tape to <paramref name="engine"/> if no engine has yet been
    /// explicitly bound. Idempotent — once bound, subsequent calls are
    /// no-ops. Engine recording paths (e.g. <see cref="CpuEngine.BatchNorm{T}"/>)
    /// call this with <c>this</c> so the backward walk dispatches to the same
    /// engine instance the user invoked the forward op on. Closes #350.
    /// </summary>
    public void BindEngineIfUnset(IEngine engine)
    {
        if (_engineExplicitlyBound) return;
        if (engine is null) return;
        _engine = engine;
        _engineExplicitlyBound = true;
    }

    /// <summary>
    /// Gets whether this tape has been disposed.
    /// </summary>
    public bool IsDisposed => _disposed;

    /// <summary>
    /// Creates a new gradient tape and sets it as the current tape for this thread.
    /// The previous tape (if any) is saved and restored when this tape is disposed.
    /// </summary>
    /// <param name="options">Optional configuration. Uses <see cref="GradientTapeOptions.Default"/> if null.</param>
    // Thread-local arena cache — reused across training steps to avoid per-step allocation.
    // The arena's backing array grows once during warmup, then reuses indefinitely.
    [ThreadStatic]
    private static TapeEntryArena<T>? _cachedArena;

    // Cached scalar seed gradient (ones tensor of shape [1]) — reused across training steps
    [ThreadStatic]
    private static Tensor<T>? _cachedScalarSeed;

    public GradientTape(GradientTapeOptions? options = null)
    {
        _options = options ?? GradientTapeOptions.Default;
        _releaseStreamingActivations = _options.StreamingGraphRetention switch
        {
            StreamingGraphRetentionMode.ReleaseAfterBackward => true,
            StreamingGraphRetentionMode.RetainUntilTapeDisposal => false,
            _ => throw new ArgumentOutOfRangeException(
                nameof(options),
                _options.StreamingGraphRetention,
                "Unknown streaming graph retention mode."),
        };
        if (!_options.Persistent && !_releaseStreamingActivations)
        {
            throw new ArgumentException(
                "Retaining a streaming graph requires a persistent gradient tape.",
                nameof(options));
        }
        // Reuse cached arena if available, otherwise create new one
        _entries = _cachedArena ?? new TapeEntryArena<T>();
        _cachedArena = null; // Take ownership — will return on Dispose
        _entries.Reset();
        // Default to AiDotNetEngine.Current; the first op recorded onto the
        // tape rebinds via BindEngineIfUnset to the engine instance the user
        // actually invoked the op on. Same rationale as LazyTensorScope's
        // engine binding (see issue #350): on auto-detect-GPU systems
        // AiDotNetEngine.Current is DirectGpuTensorEngine, but tests or
        // production code that explicitly creates a new CpuEngine() and
        // calls operations on it expects backward to also run on CPU. Without
        // this rebind the eager-tape backward and compiled backward dispatch
        // to different engines, producing per-element double-precision
        // divergences in the 1e-7 range that look like FMA noise but are
        // actually two distinct backward kernels racing on different devices.
        _engine = AiDotNetEngine.Current;
        _defaultEngine = _engine;
        _engineExplicitlyBound = false;
        _parent = _current;

        // GLOBAL tape-owned arena: a TOP-LEVEL tape (_parent is null) with NO arena
        // already active on this thread opens one it owns. When an arena is already
        // active (a model base / Optimize() call site opened it), we do NOT create
        // our own — that arena stays externally owned and is only Reset() per step in
        // Dispose (existing #1804 behaviour). Nested tapes (Hvp/Hessian) never own an
        // arena. This is what extends zero-alloc training to backprop paths that go
        // through none of the model bases or Optimize() call sites.
        if (EnableTapeOwnedArena && _parent is null && !_options.SuppressArenaScope
            && Helpers.TensorArena.Current is null)
        {
            _ownedArena = Helpers.TensorArena.Create();
            _ownedArena.OwnedByTape = true;
            _ownsArena = true;
        }

        // Record what the forward rents, so the backward can hand each activation back after its last use. Not gated on
        // this tape's engine: that is the process default until the first op binds the engine the ops really run on
        // (BindEngineIfUnset), so a CPU model on a machine whose default is a GPU engine never recorded its forward.
        // The recycler declines a GPU backward itself, and the backward and Dispose take the log back either way.
        if (_options.ReleaseActivationsDuringBackward && _parent is null && !_options.SuppressArenaScope
            && Helpers.TensorArena.Current is { } activationArena)
        {
            _activationLog = new Helpers.TensorArena.ForwardActivationLog();
            _activationLogArena = activationArena;
            activationArena.OpenForwardActivationLog(_activationLog);
        }

        _savedReplayMode = Compilation.AutoTrainingCompiler.ReplayMode;

        // Capture the activation-cache baseline for the OUTERMOST tape on a GPU engine.
        // On Dispose, every activation cached at a higher timestamp (i.e. produced by
        // this forward+backward) is released deterministically — see _snapshotEngine.
        // Captured from the construction-time engine; only used at Dispose if the tape
        // still bound to that same instance (guards the rare CPU<->GPU rebind, #350).
        if (_parent is null && _engine.TryGet<Engines.DirectGpuTensorEngine>(out var snapEngine))
        {
            _snapshotEngine = snapEngine;
            _activationSnapshot = snapEngine.ActivationCacheTimestampSnapshot();

            // Atomic-step semantics for EAGER training (PR #586 follow-up). The
            // compiled-plan StepEager already brackets its forward+backward with
            // SuspendActivationEviction so the byte-cap eviction path can't run
            // mid-step and free buffers a still-queued kernel will reference
            // (#226-class CUDA error 700). Eager training under a tape needs the
            // same atomicity: the OUTERMOST tape on a GPU engine matches the
            // compiled plan's "one step" granularity — every activation it caches
            // is consumed by its own backward, and freeing them mid-step is the
            // race the PR body documents (4 GB cap exposes it; 6 GB workaround
            // hides it). The deterministic per-step eviction
            // (EvictActivationsCreatedAfter, above-Dispose) takes over the
            // memory-bounding role that mid-step eviction was trying to play.
            snapEngine.SuspendActivationEviction();
        }

        if (_options.EnableHooks)
        {
            _hooks = new Dictionary<Tensor<T>, List<Func<Tensor<T>, Tensor<T>>>>(
                ReferenceEqualityComparer<Tensor<T>>.Instance);
            _retainGrad = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        }

        // An outermost tape is a training step: a backend's step arena records one and replays the rest.
        // Guard against TrainingStep.InStep so a nested tape opened during backward (where _current is null)
        // never splits or ends the enclosing training step.
        _beganTrainingStep = _parent is null && !_options.SuppressArenaScope && !Engines.DirectGpu.TrainingStep.InStep;
        if (_beganTrainingStep) Engines.DirectGpu.TrainingStep.Begin();

        SetCurrentTape(this);
        _lifecycleCounterRegistered = true;
        System.Threading.Interlocked.Increment(ref DifferentiableOps._anyTapeActive);
        // Per-thread counter — used to suppress AutoTracer for THIS thread's
        // tape lifecycle without affecting unrelated inference threads. The
        // ThreadStatic field is incremented before backward starts and stays
        // > 0 until Dispose, including the backward walk where _current
        // is temporarily null. See DifferentiableOps._threadTapeDepth.
        DifferentiableOps._threadTapeDepth++;
    }

    /// <summary>
    /// Records a forward operation to the tape. Called by engine operations
    /// via <see cref="DifferentiableOps.RecordIfActive{T}"/>.
    /// </summary>
    /// <param name="entry">The tape entry describing the operation and its backward function.</param>
    /// <exception cref="ObjectDisposedException">Thrown if the tape has been disposed.</exception>
    /// <summary>
    /// Throws if this tape's activations were already released by a streaming
    /// backward — the persistent graph it left behind is no longer valid to
    /// record onto or differentiate again. Keeps the perf benefit of the
    /// destructive release while turning silent corruption into a clear error.
    /// </summary>
    // A backward that freed GPU intermediates at their last use (finished or failed part-way) leaves nothing a second
    // walk of the same graph may read.
    private void ThrowIfFreedAtLastUse()
    {
        if (_freedDeviceActivationsAtLastUse)
            throw new InvalidOperationException(
                "This tape's backward freed its GPU intermediates at their last use "
                + "(GradientTapeOptions.ReleaseDeviceActivationsAtLastUse), so it cannot run another backward over them. "
                + "Set StreamingGraphRetention = StreamingGraphRetentionMode.RetainUntilTapeDisposal to keep the graph "
                + "for another backward, as PyTorch's retain_graph=True keeps its saved tensors.");
    }

    private void ThrowIfStreamingReleased()
    {
        if (_streamingActivationsReleased)
        {
            throw new InvalidOperationException(
                "This persistent GradientTape's activations were released by a prior " +
                "ComputeGradientsStreaming call, so its recorded graph can no longer be " +
                "reused. Record a fresh tape for the next step, or construct the tape with " +
                "StreamingGraphRetentionMode.RetainUntilTapeDisposal when the algorithm " +
                "requires deterministic replay.");
        }
    }

    public void Record(TapeEntry<T> entry)
    {
        if (_disposed)
        {
            throw new ObjectDisposedException(nameof(GradientTape<T>));
        }
        ThrowIfStreamingReleased();

        // MaxEntries: drops new entries when at capacity (not evict-oldest).
        // Arena-based storage doesn't support efficient front-eviction (would require O(n) shift).
        // For bounded tapes used in gradient checkpointing, this is acceptable since
        // the checkpoint segments are replayed with fresh tapes.
        if (_options.MaxEntries > 0 && _entries.Count >= _options.MaxEntries)
        {
            _droppedEntryCount++;
            return; // Drop new entries when at capacity
        }

        DifferentiableOps.PinSavedStateTensors<T>(ref entry);
        _entries.Add(entry);

        // Graph-path visibility for MANUAL backward nodes. This public Record(entry) API is the
        // manual-backward entry point (e.g. the neural-network layer library's
        // RegisterManualBackwardNode, used for Conv im2col → col2im input-gradient wiring). Engine
        // ops record via RecordSlot and additionally set output.GradFn so the graph-based backward
        // fast path (ComputeGradientsViaGraph) — which traverses per-tensor GradFn links and does NOT
        // walk the tape entry list — can reach them. A manual node that only appended a tape entry set
        // NO GradFn, so the fast path treated its output as a leaf and silently DROPPED the node's
        // input gradient (every Conv3D layer but the last was frozen during training). Mirror the
        // RecordUnary GradFn wiring here so manual nodes are seen by BOTH backward paths. Only wire
        // when the output has no GradFn yet (a fresh materialized tensor, e.g. im2col output) and the
        // node actually has a backward to run.
        var manualOutput = entry.Output;
        if (manualOutput is not null && entry.Backward is not null && manualOutput.GradFn is null)
        {
            var node = GradNodePool<T>.Rent();
            node.OwningTape = this;
            node.Backward = entry.Backward;
            node.Output = manualOutput;
            node.Input0 = entry.Input0;
            node.Input1 = entry.Input1;
            node.Input2 = entry.Input2;
            node.InputCount = entry.InputCount;
            node.InputsOverflow = entry.InputsOverflow;
            node.SavedState = entry.SavedState;
            manualOutput.GradFn = node;
        }
    }

    /// <summary>
    /// Returns a ref to the next arena slot for direct field writes.
    /// This eliminates the 80-byte struct copy that Record(entry) requires,
    /// reducing per-op recording overhead by ~50ns.
    /// </summary>
    // Sentinel slot used when MaxEntries is reached — writes are discarded
    private TapeEntry<T> _discardSlot;

    /// <summary>
    /// Moves every entry this (nested) tape recorded onto <paramref name="target"/>, in order, handing it their
    /// gradient nodes and saved-state pins, and leaves this tape empty.
    /// </summary>
    /// <remarks>
    /// A create-graph backward that differentiates a composite under a nested tape
    /// (<see cref="BackwardFunctions{T}.TryCompositeBackward"/>) records the composite's forward and its backward on
    /// the nested tape. The gradient's graph reaches the outer tape's tensors through those nodes, but a later
    /// create-graph backward on the outer tape walks only the OUTER tape's entries, so it lost every path through the
    /// composite: a third derivative (or a second one taken with create-graph) through LayerNorm, GLU, a fused
    /// convolution's batch norm, came out zero. Moved here, they are walked like any other recorded op.
    /// </remarks>
    internal void TransferEntriesTo(GradientTape<T> target)
    {
        if (target is null) throw new ArgumentNullException(nameof(target));
        if (ReferenceEquals(target, this)) return;
        for (int i = 0; i < _entries.Count; i++)
        {
            ref var source = ref _entries[i];
            if (source.Output is null) continue;
            ref var slot = ref target.RecordSlot(out bool accepted);
            if (!accepted)
            {
                // A bounded target drops it, as it would have dropped the op had it recorded there; its pins go.
                DifferentiableOps.UnpinSavedStateTensors<T>(ref source);
                continue;
            }
            slot = source;
            if (source.Output.GradFn is { } node && ReferenceEquals(node.OwningTape, this)) node.OwningTape = target;
        }
        // The entries (and their pins) now belong to the target: clear without releasing anything.
        _entries.Reset();
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    internal ref TapeEntry<T> RecordSlot(out bool accepted)
    {
        // Same consumed-guard as Record(): RecordSlot is the alternate (direct arena-slot) recording
        // entry point, so a streaming-released persistent tape must reject it too — otherwise a caller
        // could record onto the destructively-released graph and hit the silent corruption the guard prevents.
        ThrowIfStreamingReleased();

        // Drop new entries when at capacity (bounded tape)
        if (_options.MaxEntries > 0 && _entries.Count >= _options.MaxEntries)
        {
            _droppedEntryCount++;
            accepted = false;
            _discardSlot = default;
            return ref _discardSlot;
        }
        accepted = true;
        return ref _entries.AllocateSlot();
    }

    /// <summary>
    /// Computes gradients of <paramref name="loss"/> with respect to <paramref name="sources"/>
    /// by walking the tape in reverse order (reverse-mode automatic differentiation).
    /// </summary>
    /// <param name="loss">The scalar loss tensor to differentiate. Should have a single element.</param>
    /// <remarks>Hot path — uses AggressiveOptimization to skip tiered JIT compilation.</remarks>
    /// <param name="sources">Optional set of tensors to compute gradients for.
    /// If null, computes gradients for all input tensors on the tape.</param>
    /// <param name="createGraph">If true, keeps the tape recording during backward so gradient
    /// ops are recorded for higher-order differentiation (gradient of gradient).
    /// Required for WGAN-GP gradient penalty, MAML, Hessian computation.</param>
    /// <returns>A dictionary mapping each source tensor to its gradient tensor.</returns>
    /// <exception cref="ObjectDisposedException">Thrown if the tape has been disposed.</exception>
    /// <exception cref="InvalidOperationException">Thrown if the tape has no entries.</exception>
#if NETCOREAPP
    [System.Runtime.CompilerServices.MethodImpl(AiDotNet.Tensors.Compatibility.MethodImplHelper.Hot)]
#endif
    /// <summary>
    /// Identical to <see cref="ComputeGradients"/> but returns the
    /// gradient dictionary wrapped in a <see cref="GradientsScope{T}"/>
    /// disposable. When the caller disposes the scope (typically at
    /// the end of a training step), every gradient tensor is returned
    /// to <see cref="AutoTensorCache"/> so the next iteration's
    /// backward can reuse the buffers instead of allocating fresh.
    /// Closes the per-step gradient-tensor allocation cost reported
    /// in issue #327.
    /// </summary>
    /// <param name="loss">The scalar loss tensor to differentiate.</param>
    /// <param name="sources">Optional source tensors whose gradients
    /// the caller will read. Required for safe pooling — the scope's
    /// dispose path pools every dictionary value, so unfiltered
    /// callers would observe corrupted tensors on the next iter.</param>
    /// <param name="createGraph">Same semantics as
    /// <see cref="ComputeGradients"/>. createGraph=true is unusual
    /// here; consumers using higher-order AD should hold the
    /// gradient dict themselves rather than scope-pool it.</param>
    public GradientsScope<T> ComputeGradientsScope(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>> sources,
        bool createGraph = false)
    {
        if (sources is null) throw new ArgumentNullException(nameof(sources));
        var grads = ComputeGradients(loss, sources, createGraph);
        return new GradientsScope<T>(grads);
    }

    /// <summary>
    /// Memory-bounded streaming backward. Computes the gradient of
    /// <paramref name="loss"/> w.r.t. each tensor in <paramref name="sources"/>
    /// (the model parameters) and hands each one to
    /// <paramref name="onSourceGradient"/> at the exact backward step where its
    /// last contribution lands — its provably-earliest safe release point — then
    /// drops the reference so the gradient set is reclaimed incrementally. The
    /// full parameter-gradient set is therefore NEVER resident at once, which is
    /// what lets a model whose gradients exceed RAM still take a training step
    /// (the per-parameter optimizer update happens inside the callback).
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is the single-process, deterministic analogue of PyTorch's
    /// optimizer-in-backward (<c>_apply_optimizer_in_backward</c>) / FSDP
    /// CPU-offload, but it frees each gradient at its topological last-use rather
    /// than at parameter-registration granularity, minimizing the peak resident
    /// gradient set. Gradients are accumulated in the same reverse-topological
    /// order the standard <see cref="ComputeGradients"/> path uses, so the values
    /// handed to the callback are bit-identical to the non-streaming result.
    /// </para>
    /// <para>
    /// The callback MUST consume its gradient synchronously (apply the optimizer
    /// step) and must NOT retain the reference — the gradient buffer is released
    /// for collection as soon as the callback returns. A source that receives no
    /// gradient contribution gets no callback (mirrors <see cref="ComputeGradients"/>
    /// omitting it from the returned dictionary).
    /// </para>
    /// <para>
    /// Embedding-table gradients reach the callback dense, and no sparse rows are recorded while this backward runs:
    /// <see cref="DifferentiableOps.IsCollectingSparseEmbeddingGrads"/> is <c>false</c> and
    /// <see cref="DifferentiableOps.GetSparseEmbeddingGradsFor{TElement}"/> returns <c>null</c> inside the callback.
    /// A consumer that needs only the accessed rows uses <see cref="ComputeGradientsStreamingTyped"/>.
    /// </para>
    /// </remarks>
    /// <param name="loss">The scalar loss tensor to differentiate. Must be
    /// tape-connected (non-null <c>GradFn</c>).</param>
    /// <param name="sources">Leaf parameter tensors whose gradients to stream. Each is emitted
    /// exactly once, when complete. Intermediate graph outputs are rejected because releasing their
    /// gradient before their own producer runs would sever propagation to earlier ancestors.</param>
    /// <param name="onSourceGradient">Invoked as <c>(source, gradient)</c> the
    /// moment <paramref name="loss"/>'s gradient w.r.t. that source is final.</param>
    public void ComputeGradientsStreaming(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>> sources,
        Action<Tensor<T>, Tensor<T>> onSourceGradient)
    {
        if (onSourceGradient is null) throw new ArgumentNullException(nameof(onSourceGradient));
        ComputeGradientsStreamingCore(
            loss,
            sources,
            (source, gradient) => onSourceGradient(source, MaterializeStreamingGradient(gradient)),
            collectSparseEmbeddingGrads: false);
    }

    /// <summary>
    /// Memory-bounded streaming backward that preserves indexed sparse embedding gradients instead
    /// of forcing them through a full vocabulary-sized dense tensor.
    /// </summary>
    /// <param name="loss">The scalar tape-connected loss.</param>
    /// <param name="sources">Leaf source tensors whose completed gradients should be emitted.</param>
    /// <param name="onSourceGradient">
    /// Synchronous consumer for a typed dense, sparse, or composite gradient payload.
    /// </param>
    public void ComputeGradientsStreamingTyped(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>> sources,
        Action<Tensor<T>, StreamingSourceGradient<T>> onSourceGradient)
        => ComputeGradientsStreamingCore(loss, sources, onSourceGradient, collectSparseEmbeddingGrads: true);

    private void ComputeGradientsStreamingCore(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>> sources,
        Action<Tensor<T>, StreamingSourceGradient<T>> onSourceGradient,
        bool collectSparseEmbeddingGrads)
    {
        using var accumulationPrecisionScope = new GradientAccumulationPrecisionScope(
            _options.GradientAccumulationPrecision);
        if (_disposed) throw new ObjectDisposedException(nameof(GradientTape<T>));
        ThrowIfStreamingReleased();
        ThrowIfFreedAtLastUse();
        ResolveEngineFromData();
        if (sources is null) throw new ArgumentNullException(nameof(sources));
        if (onSourceGradient is null) throw new ArgumentNullException(nameof(onSourceGradient));
        if (_postAccumulateHooks is { Count: > 0 })
        {
            // A post-accumulate hook sees each source's gradient the moment it is final, before the consumer.
            var consumer = onSourceGradient;
            onSourceGradient = (source, gradient) =>
            {
                if (_postAccumulateHooks.TryGetValue(source, out var hooks) && hooks.Count > 0)
                    FirePostAccumulateHooks(source, MaterializeStreamingGradient(gradient));
                consumer(source, gradient);
            };
        }
        if (_entries.Count == 0)
            throw new InvalidOperationException("Cannot compute gradients: the tape has no recorded operations.");
        GradNode<T> lossGradFn = loss.GradFn ?? throw new InvalidOperationException(
            "Streaming backward requires a tape-connected loss (loss.GradFn is null).");
        for (int sourceIndex = 0; sourceIndex < sources.Count; sourceIndex++)
        {
            Tensor<T>? source = sources[sourceIndex];
            if (source is not null && source.GradFn is not null)
            {
                throw new ArgumentException(
                    "Streaming backward sources must be leaf tensors. Use ComputeGradients when " +
                    "requesting an intermediate graph output and one of its ancestors.",
                    nameof(sources));
            }
        }

        int recordedEntryCount = _entries.Count;

        var engine = _engine;
        var numOps = Helpers.MathHelper.GetNumericOperations<T>();

        // Suspend recording so the backward ops invoked below don't append fresh
        // tape entries (parity with the non-streaming graph path, which also
        // suspends — see ComputeGradients line ~306).
        var savedCurrent = _current;
        Dictionary<Tensor<T>, Tensor<T>>? streamingGrads = null;
        var indexedTensors = new List<Tensor<T>>();
        BackwardStep<T>[] steps = Array.Empty<BackwardStep<T>>();
        GradNode<T>[] nodes = Array.Empty<GradNode<T>>();
        SetCurrentTape(null);
        try
        {
            // Forward topological order; reverse is the backward execution order.
            var visited = new HashSet<GradNode<T>>();
            var topoOrder = new List<GradNode<T>>();
            TopologicalSort(lossGradFn, visited, topoOrder);
            int stepCount = topoOrder.Count;

            steps = new BackwardStep<T>[stepCount];
            // #1624: parallel node handles so each step's backward can release its
            // activation references the moment they are consumed (see below).
            nodes = new GradNode<T>[stepCount];
            for (int i = 0; i < stepCount; i++)
            {
                var node = topoOrder[stepCount - 1 - i]; // reverse for backward
                nodes[i] = node;
                var nodeOutput = node.Output ?? throw new InvalidOperationException(
                    "Streaming backward: GradNode.Output was null during plan setup (node already released).");
                var nodeBackward = node.Backward ?? throw new InvalidOperationException(
                    "Streaming backward: GradNode.Backward was null during plan setup (node already released).");
                steps[i] = new BackwardStep<T>
                {
                    Output = nodeOutput,
                    Inputs = node.GetInputsArray(),
                    Backward = nodeBackward,
                    SavedState = node.SavedState,
                };
            }

            // Map each op-output tensor to its slot in the tape's entry arena. The arena (_entries)
            // strongly references every recorded op's Output + Inputs for the tape's lifetime — so on a
            // PERSISTENT tape (the default) it pins the entire activation set independently of the GradFn
            // node graph. Releasing only the node graph therefore frees nothing; we must also clear the
            // arena slot for each activation as the reverse walk consumes it. The streaming backward walks
            // the GradFn graph (not _entries), so clearing arena slots never affects the backward itself.
            Dictionary<Tensor<T>, int>? entrySlotOfOutput = null;
            // A tape-created arena (this tape's, or an enclosing tape's) holds every activation it issued, wrapper and
            // buffer, until the tape is disposed, so nothing the release below lets go of could be freed during this
            // backward. That arena gives them up first, losing only this step's reuse. An arena a model base opened
            // for the step is left alone: it recycles the step's buffers across steps by design, and its owner resets it.
            if (_releaseStreamingActivations && Helpers.TensorArena.Current is { OwnedByTape: true } tapeArena)
                tapeArena.DisownIssued();
            if (_releaseStreamingActivations)
            {
                int entryCount = _entries.Count;
                entrySlotOfOutput = new Dictionary<Tensor<T>, int>(
                    entryCount, ReferenceEqualityComparer<Tensor<T>>.Instance);
                for (int e = 0; e < entryCount; e++)
                {
                    var outT = _entries[e].Output;
                    if (outT is not null) entrySlotOfOutput[outT] = e; // last writer wins (fused-op replacement)
                }
            }

            // Last backward step that contributes to each source's gradient.
            // A source is a leaf parameter: it only ever appears as an op INPUT,
            // so its gradient is only written (accumulated), never read as a
            // step output — making the last write its safe release point.
            var lastUse = new Dictionary<Tensor<T>, int>(
                ReferenceEqualityComparer<Tensor<T>>.Instance);
            foreach (var s in sources)
                if (s is not null && !lastUse.ContainsKey(s)) lastUse[s] = -1;
            for (int i = 0; i < stepCount; i++)
            {
                var inputs = steps[i].Inputs;
                if (inputs is null) continue;
                for (int j = 0; j < inputs.Length; j++)
                {
                    var inp = inputs[j];
                    if (inp is not null && lastUse.ContainsKey(inp))
                        lastUse[inp] = i; // later step overwrites → keeps the last
                }
            }
            // stepIndex -> sources to emit+release right after that step runs.
            var emitAt = new Dictionary<int, List<Tensor<T>>>();
            foreach (var kv in lastUse)
            {
                if (kv.Value < 0) continue; // source never used → no gradient
                if (!emitAt.TryGetValue(kv.Value, out var list))
                    emitAt[kv.Value] = list = new List<Tensor<T>>();
                list.Add(kv.Key);
            }

            // Use the same indexed dense + sparse accumulator contract as the ordinary backward.
            // Without this wiring, embedding backwards assume there is no sparse consumer and
            // allocate a full [vocabulary, dimension] dense gradient before the callback can run.
            int gradIndexCount = 0;
            for (int e = 0; e < _entries.Count; e++)
            {
                ref var entry = ref _entries[e];
                AssignStreamingGradientIndex(entry.Output, indexedTensors, ref gradIndexCount);
                AssignStreamingGradientIndex(entry.Input0, indexedTensors, ref gradIndexCount);
                if (entry.InputCount >= 2)
                    AssignStreamingGradientIndex(entry.Input1, indexedTensors, ref gradIndexCount);
                if (entry.InputCount >= 3)
                    AssignStreamingGradientIndex(entry.Input2, indexedTensors, ref gradIndexCount);
                if (entry.InputsOverflow is not null)
                {
                    foreach (Tensor<T> input in entry.InputsOverflow)
                        AssignStreamingGradientIndex(input, indexedTensors, ref gradIndexCount);
                }
            }
            var indexedGrads = new object?[gradIndexCount];
            var indexedSparseGrads = collectSparseEmbeddingGrads ? new object?[gradIndexCount] : null;
            DifferentiableOps.SetIndexedGrads(indexedGrads);
            DifferentiableOps.SetIndexedSparseGrads(indexedSparseGrads);

            streamingGrads = new Dictionary<Tensor<T>, Tensor<T>>(
                stepCount + 1, ReferenceEqualityComparer<Tensor<T>>.Instance);
            var grads = streamingGrads;

            // Seed gradient (dL/dL = 1), same construction as ComputeGradients:
            // use the loss's ACTUAL shape (which may be [] for a 0-dim scalar or
            // [1]), not a hardcoded [1] — a hardcoded rank-1 seed mismatches a
            // 0-dim scalar loss and can break shape-checked backward ops.
            Tensor<T> seedGrad;
            if (DeviceLossSeed.TryCreate(engine, loss, out var deviceSeed))
            {
                // A device-resident loss gets a device-filled seed: a host one crosses the boundary every step.
                seedGrad = deviceSeed;
            }
            else if (loss.Length == 1)
            {
                seedGrad = new Tensor<T>(new[] { numOps.One }, (int[])loss._shape.Clone());
            }
            else
            {
                var onesData = new T[loss.Length];
                var one = numOps.One;
                for (int j = 0; j < onesData.Length; j++) onesData[j] = one;
                seedGrad = new Tensor<T>(onesData, loss._shape);
            }
            grads[loss] = seedGrad;

            for (int i = 0; i < stepCount; i++)
            {
                ref var step = ref steps[i];
                if (grads.TryGetValue(step.Output, out var gradOutput))
                {
                    // Weight-streaming integration: rehydrate any paged-out input
                    // weights before the backward reads them. The forward path does
                    // this through StreamingAutogradHook.OnInputAccessed; the plain
                    // streaming-backward walk bypasses that hook, so materialize
                    // explicitly here. Materialize is a no-op for tensors that are
                    // resident or not registered with the streaming pool, so this is
                    // free when weight streaming is off. The pool evicts other LRU
                    // weights to stay under its resident cap, keeping peak bounded —
                    // and the just-materialized weight is resident when its gradient
                    // completes (its last use), so the optimizer epilogue can update
                    // it in place; eviction later writes the update back to disk.
                    var stepInputs = step.Inputs;
                    if (stepInputs is not null)
                    {
                        for (int j = 0; j < stepInputs.Length; j++)
                        {
                            var inp = stepInputs[j];
                            if (inp is not null) WeightRegistry.Materialize(inp);
                        }
                    }

                    var previousAccumulatorOwners = DifferentiableOps.BeginBackwardStep<T>();
                    try
                    {
                        step.Backward(gradOutput, step.Inputs, step.Output,
                            step.SavedState ?? Array.Empty<object>(), engine, grads);
                    }
                    finally
                    {
                        DifferentiableOps.EndBackwardStep(previousAccumulatorOwners);
                    }

                    // Release this node-output's gradient now that its backward has
                    // consumed it. In the reverse topo walk every consumer of this
                    // output ran earlier, so its gradient is fully accumulated and is
                    // never read again. Leaving it in `grads` ROOTS it for the rest of
                    // the walk — and with every intermediate kept, the dict pins the
                    // FULL backward's worth of gradient tensors at once, so GC can't
                    // reclaim any of them and a deep net (ResNet50) OOMs. Dropping the
                    // reference here unroots it so GC bounds the streaming peak to the
                    // live frontier. Sources are leaves (never a step Output) and are
                    // emitted + released separately below; the lastUse guard keeps this
                    // from touching them.
                    if (step.Output is not null && !lastUse.ContainsKey(step.Output))
                    {
                        grads.Remove(step.Output);
                        step.Output.Grad = null;
                    }
                }

                // Emit + release every source whose gradient just completed.
                if (emitAt.TryGetValue(i, out var ready))
                {
                    for (int k = 0; k < ready.Count; k++)
                    {
                        var src = ready[k];
                        grads.TryGetValue(src, out Tensor<T>? denseGradient);
                        IReadOnlyList<SparseEmbeddingGradient<T>>? sparseGradient =
                            DifferentiableOps.GetSparseEmbeddingGradsFor(src);
                        if (denseGradient is not null || sparseGradient is { Count: > 0 })
                        {
                            try
                            {
                                onSourceGradient(
                                    src,
                                    StreamingSourceGradient<T>.Create(denseGradient, sparseGradient));
                            }
                            finally
                            {
                                // A journal, validation, or optimizer callback may throw. The
                                // gradient is unpublished and must never remain rooted on the
                                // trainable source after that failure.
                                grads.Remove(src);
                                src.Grad = null;
                                int gradientIndex = src._gradIndex;
                                if (gradientIndex >= 0 && gradientIndex < indexedGrads.Length)
                                {
                                    indexedGrads[gradientIndex] = null;
                                    if (indexedSparseGrads is not null)
                                        indexedSparseGrads[gradientIndex] = null;
                                }
                            }
                        }
                    }
                }

                // Free this step's ACTIVATION references now that its backward has
                // consumed them — the standard autograd discipline (PyTorch frees
                // each node's saved tensors as its backward completes). The forward
                // builds the FULL activation set; without this the node graph keeps
                // every activation resident for the whole backward, so the backward's
                // own buffer allocations (AutoTensorCache) pile on top and OOM a deep
                // model (the SimCSE #1624 failure throws here). This bounds the
                // live set to the backward frontier on its own — every activation the
                // TAPE holds is released here, independent of any consumer-side cache.
                // (A consumer that ALSO pins the same activation via its own layer
                // cache must additionally drop its reference for the end-to-end peak
                // to fall; that is the consumer's concern, not a limitation of this
                // release.) In reverse-topological order an output's consumers have
                // all already run by the time its producer's backward runs, and the
                // node Output is never a source (sources are leaves, emitted + released
                // above), so this never drops a tensor a later step or the optimizer needs.
                if (_releaseStreamingActivations)
                {
                    var n = nodes[i];
                    if (n is not null)
                    {
                        var nodeOutput = n.Output;
                        if (nodeOutput is not null && !lastUse.ContainsKey(nodeOutput))
                        {
                            n.Output = null;
                            n.SavedState = null;
                            n.Backward = null;
                            // Also drop the tape entry-arena's strong refs to this activation (Output +
                            // that entry's inputs). On a persistent tape the arena — not the node graph —
                            // is what otherwise pins the whole activation set for the backward's duration.
                            if (entrySlotOfOutput is not null
                                && entrySlotOfOutput.TryGetValue(nodeOutput, out int slot))
                            {
                                ref var releasedEntry = ref _entries[slot];
                                DifferentiableOps.UnpinSavedStateTensors<T>(ref releasedEntry);
                                _entries[slot] = default;
                            }
                        }
                        // This node's backward has already run, so it no longer needs its INPUTS.
                        // Drop the node's references to them: an activation is the output of one node and
                        // the input of its consumers; nulling Output alone leaves it pinned by every
                        // consumer node's Input field for the WHOLE backward (the persistent node graph is
                        // kept), so the activation chain — the bulk of the memory — never frees mid-backward.
                        // Dropping this node's input refs lets an activation be collected once its producer
                        // (Output nulled above) and all consumers (input refs nulled here) have released it.
                        // Safe: only THIS node's references are dropped — a tensor still held elsewhere
                        // (a source/param in `sources`, or another consumer not yet processed) stays alive;
                        // later backward steps read grad(tensor), never these node-held input values.
                        n.Input0 = null;
                        n.Input1 = null;
                        n.Input2 = null;
                        n.InputsOverflow = null;
                    }
                    // Reset the whole struct slot (Output/Inputs/Backward/SavedState)
                    // in one assignment — releases every reference without a
                    // null-forgiving cast. Safe: this is the end of the iteration and
                    // steps[i] is never read again.
                    step = default;
                }
            }

            // Clear .Grad on forward intermediates (parity with the non-persistent
            // cleanup in ComputeGradientsViaGraphCore) so they don't pin a full
            // backward's worth of gradient tensors after we return.
            foreach (var node in topoOrder)
            {
                var outp = node.Output;
                if (outp is not null && !lastUse.ContainsKey(outp))
                    outp.Grad = null;
            }
        }
        finally
        {
            SetCurrentTape(savedCurrent);
            // Clear every source, including ones whose callback was still pending when an earlier
            // callback failed. Preserve the original exception by keeping cleanup non-throwing.
            foreach (Tensor<T> source in sources)
            {
                if (source is null) continue;
                streamingGrads?.Remove(source);
                source.Grad = null;
            }
            DifferentiableOps.ClearIndexedGrads();
            DifferentiableOps.ClearIndexedSparseGrads();
            foreach (Tensor<T> indexedTensor in indexedTensors)
                indexedTensor._gradIndex = -1;
            // Release every entry recorded before streaming began, including dead
            // entries that were absent from the GradFn traversal. Entries already
            // released while dropping activations are guarded by their ownership bit.
            // A retained persistent graph must keep the entry-owned saved-state pins as well as
            // its node references. Releasing those pins here lets the arena recycle RMSNorm,
            // LayerNorm, attention, and dropout state before the next replay, corrupting a graph
            // that the typed retention mode promises remains valid. Reset/Dispose owns their
            // eventual release. Destructive streaming and non-persistent tapes still release now.
            if (_releaseStreamingActivations)
            {
                ReleaseSavedStatePins(recordedEntryCount, releaseOwnedDeviceState: true);
                // The destructive mode owns the complete graph cleanup even when a backward or
                // callback fails before the reverse walk reaches every node. Leaving unprocessed
                // nodes populated makes the permanently-consumed tape retain the activation graph.
                for (int nodeIndex = 0; nodeIndex < nodes.Length; nodeIndex++)
                {
                    GradNode<T>? node = nodes[nodeIndex];
                    if (node is null) continue;
                    node.Output = null;
                    node.SavedState = null;
                    node.Backward = null;
                    node.Input0 = null;
                    node.Input1 = null;
                    node.Input2 = null;
                    node.InputsOverflow = null;
                }
                Array.Clear(steps, 0, steps.Length);
                _entries.Reset();
                _recordingEpoch++;
            }
            if (_options.Persistent && _releaseStreamingActivations)
            {
                // Persistent tape whose arena/graph we just destructively released:
                // arm the consumed-guard so any later Record/ComputeGradients fails
                // fast instead of walking the now-defaulted graph.
                _streamingActivationsReleased = true;
            }
        }
    }

    private static void AssignStreamingGradientIndex(
        Tensor<T>? tensor,
        List<Tensor<T>> indexedTensors,
        ref int nextIndex)
    {
        if (tensor is null || tensor._gradIndex >= 0) return;
        tensor._gradIndex = nextIndex++;
        indexedTensors.Add(tensor);
    }

    private Tensor<T> MaterializeStreamingGradient(StreamingSourceGradient<T> gradient)
    {
        Tensor<T>? dense = gradient.HasDense ? gradient.Dense : null;
        if (gradient.HasSparseEmbedding)
        {
            IReadOnlyList<SparseEmbeddingGradient<T>> sparse = gradient.SparseEmbedding;
            for (int i = 0; i < sparse.Count; i++)
            {
                Tensor<T> contribution = sparse[i].ToDense(_engine);
                if (dense is null)
                {
                    dense = contribution;
                }
                else
                {
                    using var accumulationScope =
                        GradientAccumulationPrecisionScope.EnterFloat32AutocastForAddition();
                    dense = _engine.TensorAdd(dense, contribution);
                }
            }
        }

        return dense ?? throw new InvalidOperationException(
            "The streaming gradient did not contain a materializable contribution.");
    }

    public Dictionary<Tensor<T>, Tensor<T>> ComputeGradients(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources = null,
        bool createGraph = false)
        => ComputeGradients(loss, sources, createGraph, seedOverride: null);

    /// <summary>
    /// Backward with an optional custom gradient seed. When <paramref name="seedOverride"/>
    /// is null this is byte-identical to the public <see cref="ComputeGradients(Tensor{T},IReadOnlyList{Tensor{T}},bool)"/>
    /// (ones-at-loss seeding, compiled/graph fast paths eligible). When it is supplied, the
    /// listed (tensor, grad) pairs are seeded into the backward instead of ones-at-loss, and
    /// the slow tape walk is forced (the compiled/graph fast paths assume a single ones seed at
    /// <paramref name="loss"/>). This is the mixed-precision bridge entry point: the FP16 sub-tape's
    /// backward is seeded with the FP32 grad cast down at each up-cast boundary (see
    /// <see cref="MixedPrecisionTape"/>). Not public — mixed-dtype autograd is the only caller.
    /// </summary>
    internal Dictionary<Tensor<T>, Tensor<T>> ComputeGradients(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources,
        bool createGraph,
        IReadOnlyList<KeyValuePair<Tensor<T>, Tensor<T>>>? seedOverride)
    {
        if (_activationLog is { Released: true })
            throw new InvalidOperationException(
                "This tape's first backward handed its forward activations back to the arena "
                + "(GradientTapeOptions.ReleaseActivationsDuringBackward), so it cannot run another backward.");
        ThrowIfFreedAtLastUse();
        Dictionary<Tensor<T>, Tensor<T>> grads;
        // The engine the backward will run on, before deciding whether it consumes the graph: a CPU-resident tape made
        // while the process default is a GPU engine runs on the CPU fallback and frees nothing.
        ResolveEngineFromData();
        // A tape that keeps its graph for another backward (RetainUntilTapeDisposal) must keep the activations that graph
        // reads: freeing at last use, or closing a probe window between two walks of the same graph, would free storages
        // the next walk still reads.
        bool freeAtLastUse = _options.ReleaseDeviceActivationsAtLastUse && _releaseStreamingActivations;
        // A create-graph backward frees nothing (BackwardStorageReleasePlan skips it), so the tape stays usable.
        bool consumesGraph = freeAtLastUse && !createGraph && !DifferentiableOps._isBackwardCreateGraph
            && _engine.Is<DirectGpuTensorEngine>();
        // Asked for every gradient (no sources), the caller is handed the non-leaf ones too (see below). What tells them
        // apart is read now: a non-persistent tape's core clears its entries before it returns.
        var nonLeaf = _options.ReleaseDeviceActivationsAtLastUse && sources is null && !createGraph && seedOverride is null
            && _engine.Is<DirectGpuTensorEngine>() && !DifferentiableOps._isBackwardCreateGraph ? EntryOutputs() : null;
        HashSet<object>? forwardKept = null;
        if (nonLeaf is not null)
        {
            forwardKept = ForwardStorageOfEntries();
            foreach (var tensor in EntryTensors()) forwardKept.Add(tensor.StorageIdentity);
        }
        bool outerReleaseScope = ReleaseScope.Enter(freeAtLastUse);
        // The backward's temporaries never reach the caller, so the owned arena's escape quarantine skips them
        // (TensorArena: a forward output kept past the tape must not be pooled while the caller still reads it).
        var watchArena = _ownedArena;
        watchArena?.SuspendEscapeWatch();
        try
        {
            grads = ComputeGradientsCore(loss, sources, createGraph, seedOverride);
        }
        finally
        {
            // Consumed whether the walk finished or threw: steps before a failing one may already have freed what a
            // retry would read.
            if (consumesGraph) _freedDeviceActivationsAtLastUse = true;
            watchArena?.ResumeEscapeWatch();
            ReleaseScope.Exit(outerReleaseScope);
            // Whether or not this backward used it, the forward is over: stop recording rentals into it.
            _activationLogArena?.TakeForwardActivationLog();
        }
        if (_postAccumulateHooks is { Count: > 0 })
            foreach (var pair in grads)
                if (pair.Value is not null) FirePostAccumulateHooks(pair.Key, pair.Value);
        // What backward hands back belongs to the caller: the gradients (produced on the device during backward,
        // so inside the release window) and the loss outlive the tape, for as long as the caller holds them.
        KeepAfterTape(loss);
        HoldOverStepBoundary(loss);
        // Asked for every gradient (no sources), the caller is handed the non-leaf ones too. On a tape that opted in to
        // freeing device memory early (ReleaseDeviceActivationsAtLastUse), and as PyTorch keeps no .grad on a non-leaf
        // tensor it was not told to retain, those are freed when this tape is disposed, on the device and in stream
        // order, instead of waiting for the GC; leaf gradients (parameters, inputs) and retained ones stay. A default
        // tape never invalidates a tensor its caller holds, so it keeps them all.
        HashSet<object>? keptStorage = null;
        List<Tensor<T>>? toRelease = null;
        foreach (var pair in grads)
        {
            var gradient = pair.Value;
            if (gradient is null) continue;
            if (nonLeaf is not null && nonLeaf.Contains(pair.Key) && _retainGrad?.Contains(pair.Key) != true)
            {
                (toRelease ??= new List<Tensor<T>>()).Add(gradient);
                continue;
            }
            KeepAfterTape(gradient);
            HoldOverStepBoundary(gradient);
            if (nonLeaf is not null)
            {
                keptStorage ??= new HashSet<object>(ReferenceEqualityComparer<object>.Instance);
                keptStorage.Add(gradient.StorageIdentity);
                keptStorage.Add(gradient.DataVector);
            }
        }
        if (toRelease is not null && forwardKept is not null)
        {
            // A non-leaf gradient sharing storage with something that stays (a leaf's gradient, the loss, a forward
            // value: views and pass-through backwards alias) is not freed.
            var kept = forwardKept;
            if (keptStorage is not null) kept.UnionWith(keptStorage);
            kept.Add(loss.StorageIdentity);
            kept.Add(loss.DataVector);
            foreach (var gradient in toRelease)
            {
                if (kept.Contains(gradient.StorageIdentity) || kept.Contains(gradient.DataVector)) continue;
                kept.Add(gradient.StorageIdentity);   // once per storage
                (_nonLeafGradients ??= new List<Tensor<T>>()).Add(gradient);
            }
        }

        return grads;
    }

    // Non-leaf gradients handed back by a backward with no sources: freed at this tape's dispose.
    private List<Tensor<T>>? _nonLeafGradients;

    // Set once a backward on a GPU engine freed (or quarantined, on a probe run) intermediates at their last use: the
    // graph's activations are gone, so another backward over it would fail part-way through.
    private bool _freedDeviceActivationsAtLastUse;

    private HashSet<Tensor<T>> EntryOutputs()
    {
        var outputs = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        for (int i = 0; i < _entries.Count; i++)
            if (_entries[i].Output is { } o) outputs.Add(o);
        return outputs;
    }

    private IEnumerable<Tensor<T>> EntryTensors()
    {
        for (int i = 0; i < _entries.Count; i++)
        {
            var entry = _entries[i];
            if (entry.Output is { } o) yield return o;
            if (entry.Input0 is { } a) yield return a;
            if (entry.InputCount >= 2 && entry.Input1 is { } b) yield return b;
            if (entry.InputCount >= 3 && entry.Input2 is { } c) yield return c;
            if (entry.InputsOverflow is not null)
                foreach (var inp in entry.InputsOverflow)
                    if (inp is not null) yield return inp;
        }
    }

    // What the caller was handed (the loss and the returned gradients), as tensor wrappers and backing arrays, owned
    // by the OUTERMOST tape. At its dispose the active arena keeps them out of reuse for one more step; see
    // TensorArena.ResetKeeping.
    private HashSet<object>? _handedToCaller;

    private void HoldOverStepBoundary(Tensor<T> tensor)
    {
        var root = this;
        while (root._parent is not null) root = root._parent;
        var held = root._handedToCaller ??= new HashSet<object>(ReferenceEqualityComparer<object>.Instance);
        held.Add(tensor);
        var array = tensor.GetBackingArrayForCacheLookupUnsafe();
        if (array is not null)
        {
            held.Add(array);
            // A tape-owned arena keeps this buffer out of its pool until the caller drops the result, not just for
            // one step: a gradient or loss kept across later tapes must keep its values (TensorArena's quarantine).
            if (!root._options.ReleaseResultsAtDispose) root._ownedArena?.WatchIssued(array, tensor, tensor._storage);
        }
    }

    // Activation keys of what the caller keeps past the tape (loss, returned gradients, Retain), owned by the
    // OUTERMOST tape, which releases everything else at dispose.
    private HashSet<object>? _keptKeys;

    /// <summary>
    /// Exempts <paramref name="tensor"/> from the step-end and last-use releases; at dispose its device memory is
    /// handed to the tensor's own lifetime (see DirectGpuTensorEngine.DetachToTensorLifetime).
    /// </summary>
    private void KeepAfterTape(Tensor<T> tensor)
    {
        var root = this;
        while (root._parent is not null) root = root._parent;
        var array = tensor.GetBackingArrayForCacheLookupUnsafe();
        if (root._snapshotEngine is null && tensor._gpuBackend is null)
        {
            // Nothing is released without a GPU snapshot, and a host-only result has no device memory to release. Only
            // a state that already exists (the storage was on a device before) takes the mark: creating one entered
            // every loss and gradient of a CPU tape in HostSync's weak table, a dependent GC handle per array that the
            // collector freed only with the table's old containers, at a gen-2 collection. A per-sample CPU training
            // loop piled up hundreds of thousands of them, and every gen-0 collection scanned them all.
            if (array is not null) Helpers.HostSync.MarkRetainedIfTracked(array);
            Helpers.HostSync.MarkRetainedIfTracked(tensor.DataVector);
            return;
        }
        if (array is not null) Helpers.HostSync.MarkRetained(array);
        Helpers.HostSync.MarkRetained(tensor.DataVector);
        if (root._snapshotEngine is null) return;   // nothing is released without a GPU snapshot
        var keys = root._keptKeys ??= new HashSet<object>(ReferenceEqualityComparer<object>.Instance);
        if (array is not null) keys.Add(array);
        keys.Add(tensor.DataVector);
    }

    private Dictionary<Tensor<T>, Tensor<T>> ComputeGradientsCore(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources,
        bool createGraph,
        IReadOnlyList<KeyValuePair<Tensor<T>, Tensor<T>>>? seedOverride)
    {
        using var accumulationPrecisionScope = new GradientAccumulationPrecisionScope(
            _options.GradientAccumulationPrecision);
        if (_disposed)
        {
            throw new ObjectDisposedException(nameof(GradientTape<T>));
        }
        ThrowIfStreamingReleased();
        ResolveEngineFromData();

        if (_entries.Count == 0)
        {
            throw new InvalidOperationException("Cannot compute gradients: the tape has no recorded operations.");
        }
        int recordedEntryCount = _entries.Count;

        // Build requested-source reachability once and keep it active across every backward
        // implementation. Previously only the large-tape interpreter skipped irrelevant nodes;
        // the normal GradFn/compiled-chain path still computed gradients for frozen parameters
        // and discarded them at the end. This scope lets heavyweight backward functions skip
        // individual irrelevant inputs and makes AccumulateGrad stop upstream traversal at a
        // frozen boundary.
        //
        // Create-graph passes filter too (issue #1855): the filter only decides which gradients this pass computes and
        // accumulates, never what the backward ops record, so every gradient a requested source receives keeps its full
        // recorded graph — including its dependence on unrequested tensors (a frozen weight), which a later order can
        // still differentiate through. The sets describe this pass's forward graph only: a backward that records new
        // intermediates and walks them itself (BackwardFunctions.TryCompositeBackward) installs its own scope for them.
        var relevance = BuildGradientRelevance(loss, sources, createGraph);
        using var gradientRelevance = DifferentiableOps.PushGradientRelevance(relevance);
        // A small tape skips the reachability walk; the walk-free leaf filter still drops the input gradients of
        // leaves nobody asked for (a CNN's first convolution computed a [batch, 1, 28, 28] gradient for the batch).
        using var gradientLeaves = DifferentiableOps.PushGradientLeafSources(
            relevance is null && sources is { Count: > 0 } ? BuildGradientLeafSources(sources) : null);

        // Auto-training compiler: highest priority — use compiled backward if available.
        // Must be checked BEFORE the graph path because DifferentiableOps always records
        // (GradFn is always set), so the graph path would always win otherwise.
        // Tensor- or node-level hooks both rewrite gradients during the
        // tape walk; either kind forces the slower tape path because
        // ComputeGradientsViaGraph (the fast path below) doesn't visit
        // tape entries and would silently bypass our hook calls.
        bool hasHooksRegistered = (_hooks is not null && _hooks.Count > 0)
            || (_nodeHooks is not null && _nodeHooks.Count > 0)
            || (_nodePredicateHooks is not null && _nodePredicateHooks.Count > 0);
        if (_options.Persistent && seedOverride is null)
        {
            var compiledBwd = Compilation.AutoTrainingCompiler.TryGetCompiledBackward(this, loss, sources?.ToArray());
            if (compiledBwd is not null)
            {
                // Issue #283 / higher-order AD: the compiled backward normally
                // suspends the tape during replay so BackwardFunctions' engine
                // ops don't record fresh entries that pin forward intermediates
                // (the leak the non-compiled path already handles). When
                // createGraph=true we DO want the backward ops recorded on the
                // outer tape so higher-order AD (Hvp / WGAN-GP gradient penalty)
                // can differentiate them — so we keep the tape active and set
                // _isBackwardCreateGraph so AccumulateGrad uses out-of-place
                // TensorAdd (keeps the double-backward graph intact).
                var savedCompiledReplayCurrent = _current;
                var savedCompiledCg = DifferentiableOps._isBackwardCreateGraph;
                if (createGraph)
                {
                    DifferentiableOps._isBackwardCreateGraph = true;
                    // Keep the tape active — backward ops MUST record so the
                    // outer tape's next backward can traverse them.
                }
                else
                {
                    SetCurrentTape(null);
                }
                try
                {
                    return compiledBwd.Execute(loss);
                }
                finally
                {
                    if (createGraph)
                        DifferentiableOps._isBackwardCreateGraph = savedCompiledCg;
                    else
                        SetCurrentTape(savedCompiledReplayCurrent);
                }
            }
        }

        // Graph-based backward: walk GradFn pointers instead of tape.
        // This is faster because it skips tape traversal, dict lookups, and relevance checks.
        // Skip graph path when anomaly detection or hooks are enabled — the tape path handles those.
        // The graph path bypasses the NaN/Inf check — force the slower
        // tape path whenever anomaly detection is on, either via the
        // per-tape flag or an ambient AnomalyModeScope. Same reasoning
        // that exists for DetectAnomaly extends to the scope.
        if (loss.GradFn is not null && !createGraph && !DetectAnomaly && !AnomalyModeScope.IsActive && !hasHooksRegistered && seedOverride is null)
        {
            // Record step pattern BEFORE backward — backward ops get recorded on the tape
            // (since DifferentiableOps always records), which would make the hash nondeterministic.
            // The pattern hash should only reflect the forward pass ops.
            int forwardEntryCount = _entries.Count;
            if (_options.Persistent)
            {
                Compilation.AutoTrainingCompiler.RecordStep(_entries, forwardEntryCount, loss);
            }

            var result = ComputeGradientsViaGraph(loss, sources);

            // Try to compile AFTER backward (needs tape entries for CompileBackward)
            if (_options.Persistent)
            {
                Compilation.AutoTrainingCompiler.TryCompileBackward(this, loss, sources?.ToArray());
            }

            if (!_options.Persistent)
            {
                _entries.Reset();
                _recordingEpoch++;
            }
            return result;
        }

        var engine = _engine;
        var numOps = MathHelper.GetNumericOperations<T>();

        // A walk nested inside another pass's backward (a backward differentiating a composite of recorded ops under a
        // nested tape, as create-graph backwards do) shares tensors with the outer pass, which has already indexed them
        // into ITS array. Those indices mean nothing here - read as this walk's slots they alias other tensors (a
        // gradient was added to one of a different shape) - so they are set aside for this walk and restored after it,
        // along with the outer pass's arrays.
        var outerIndexedGrads = DifferentiableOps._indexedGrads;
        var outerIndexedSparseGrads = DifferentiableOps._indexedSparseGrads;
        List<KeyValuePair<Tensor<T>, int>>? displacedGradIndices = null;
        if (outerIndexedGrads is not null)
        {
            displacedGradIndices = new List<KeyValuePair<Tensor<T>, int>>();
            void Displace(Tensor<T>? t)
            {
                if (t is null || t._gradIndex < 0) return;
                displacedGradIndices.Add(new KeyValuePair<Tensor<T>, int>(t, t._gradIndex));
                t._gradIndex = -1;
            }
            for (int i = 0; i < _entries.Count; i++)
            {
                ref var e = ref _entries[i];
                Displace(e.Output);
                Displace(e.Input0);
                if (e.InputCount >= 2) Displace(e.Input1);
                if (e.InputCount >= 3) Displace(e.Input2);
                if (e.InputsOverflow != null)
                    foreach (var inp in e.InputsOverflow) Displace(inp);
            }
        }

        // Assign gradient indices to all tensors that appear in the tape.
        // This enables O(1) array access in AccumulateGrad instead of dictionary hash lookup.
        int gradIndexCount = 0;
        for (int i = 0; i < _entries.Count; i++)
        {
            ref var e = ref _entries[i];
            if (e.Output._gradIndex < 0) e.Output._gradIndex = gradIndexCount++;
            if (e.Input0 != null && e.Input0._gradIndex < 0) e.Input0._gradIndex = gradIndexCount++;
            if (e.InputCount >= 2 && e.Input1 != null && e.Input1._gradIndex < 0) e.Input1._gradIndex = gradIndexCount++;
            if (e.InputCount >= 3 && e.Input2 != null && e.Input2._gradIndex < 0) e.Input2._gradIndex = gradIndexCount++;
            if (e.InputsOverflow != null)
                foreach (var inp in e.InputsOverflow)
                    if (inp._gradIndex < 0) inp._gradIndex = gradIndexCount++;
        }

        // Flat gradient array: indexed by _gradIndex for O(1) access.
        var indexedGrads = new object?[gradIndexCount];
        DifferentiableOps.SetIndexedGrads(indexedGrads);

        // Parallel sparse-gradient array for embedding-table parameters. Same _gradIndex
        // basis as indexedGrads; each slot holds a List<SparseEmbeddingGradient<T>>.
        // Sparse-aware optimizers (Adam/AdamW with the sparse-scatter step) check this
        // first to skip the dense [vocab, dim] gradient that dominates per-step alloc
        // on token-embedding-bearing models — LayoutXLM 768 MB, Amphion 1045 MB,
        // AVHuBERT 900 MB, AST 877 MB, AudioFlamingo2 610 MB per backward without it.
        var indexedSparseGrads = new object?[gradIndexCount];
        DifferentiableOps.SetIndexedSparseGrads(indexedSparseGrads);

        // Dictionary facade: backward functions still receive Dictionary<Tensor<T>, Tensor<T>>.
        // AccumulateGrad writes to both the array and dictionary.
        var grads = new Dictionary<Tensor<T>, Tensor<T>>(
            Math.Min(gradIndexCount + 1, 1024),
            ReferenceEqualityComparer<Tensor<T>>.Instance);

        if (seedOverride is not null)
        {
            // Mixed-precision bridge: seed the supplied (tensor, grad) pairs directly instead
            // of ones-at-loss. Each tensor is an interior node of this (sub-)tape that received
            // its gradient from the other-dtype tape across a differentiable cast boundary.
            for (int s = 0; s < seedOverride.Count; s++)
            {
                var t = seedOverride[s].Key;
                var g = seedOverride[s].Value;
                if (grads.TryGetValue(t, out var existing))
                {
                    grads[t] = engine.TensorAdd(existing, g);
                }
                else
                {
                    grads[t] = g;
                }
                if (t._gradIndex >= 0 && t._gradIndex < indexedGrads.Length)
                    indexedGrads[t._gradIndex] = grads[t];
            }
        }
        else
        {
            // Seed: gradient of loss w.r.t. itself is ones with the same shape.
            // Fast path for scalar loss (the overwhelmingly common case in training).
            // Reuse cached scalar seed across training steps to avoid per-backward allocation.
            Tensor<T> seedGrad;
            if (DeviceLossSeed.TryCreate(engine, loss, out var deviceSeed))
            {
                // A device-resident loss gets a device-filled seed. The cached host seed below crossed the boundary
                // on every step: step-end release frees the device copy the backward makes of it.
                seedGrad = deviceSeed;
            }
            else if (loss.Length == 1)
            {
                // Use loss's actual shape (could be [1] or [] for 0-dim scalar)
                seedGrad = _cachedScalarSeed ??= new Tensor<T>(new[] { numOps.One }, (int[])loss._shape.Clone());
            }
            else
            {
                var onesData = new T[loss.Length];
                var one = numOps.One;
                for (int j = 0; j < onesData.Length; j++)
                    onesData[j] = one;
                seedGrad = new Tensor<T>(onesData, loss._shape);
            }
            grads[loss] = seedGrad;
            if (loss._gradIndex >= 0 && loss._gradIndex < indexedGrads.Length)
                indexedGrads[loss._gradIndex] = seedGrad;
        }

        // When createGraph=false (default): suspend recording so backward engine calls
        // don't append to this tape — they'd corrupt persistent tapes and shift bounded tapes.
        // When createGraph=true: KEEP recording so backward ops are on the tape for
        // higher-order differentiation (gradient of gradient).
        var savedCurrent = _current;
        if (!createGraph)
        {
            SetCurrentTape(null);
        }
        // Signal AccumulateGrad to use out-of-place TensorAdd so the
        // second backward pass sees a connected graph (see the field
        // doc on DifferentiableOps._isBackwardCreateGraph).
        var savedBackwardCreateGraph = DifferentiableOps._isBackwardCreateGraph;
        if (createGraph)
        {
            DifferentiableOps._isBackwardCreateGraph = true;
        }

        try
        {
            // Pre-compute boolean guards to skip expensive checks in the hot loop.
            // These avoid dictionary lookups and iteration when features are not used.
            bool hasHooks = _hooks is not null && _hooks.Count > 0;
            bool hasRetainGrad = _retainGrad is not null && _retainGrad.Count > 0;
            bool profileEnabled = ProfileBackward;

            // Walk tape in reverse (reverse-mode AD)
            // Anomaly detection fires when EITHER the per-tape flag is set
            // (local opt-in) OR an AnomalyModeScope is active on this thread
            // (process-wide opt-in, mirroring torch.autograd.set_detect_anomaly).
            bool anomalyActive = DetectAnomaly || AnomalyModeScope.IsActive;
            var numOpsForAnomaly = anomalyActive ? MathHelper.GetNumericOperations<T>() : null;

            for (int i = _entries.Count - 1; i >= 0; i--)
            {
                ref var entry = ref _entries[i];

                // Skip if we don't have a gradient for this entry's output
                if (!grads.TryGetValue(entry.Output, out var gradOutput))
                {
                    continue;
                }

                // Requested-source pruning is built once before dispatch and shared by tape,
                // graph, and compiled execution. Avoid rebuilding the same set in this loop.
                if (!DifferentiableOps.IsGradientRequired(entry.Output))
                {
                    continue;
                }

                // Construct input array once for this entry's backward pass
                var inputsArray = entry.GetInputsArray();

                // Issue #276 streaming-pool prefetch: rehydrate any input
                // that's tagged WeightLifetime.Streaming before the kernel
                // reads it. No-op for default-lifetime tensors (the hot
                // path), so the indexed-grad fast loop pays only one
                // branch per input.
                StreamingAutogradHook.OnForwardRecorded(inputsArray);

                // Apply tensor hooks (skip dictionary lookup entirely when no hooks registered)
                if (hasHooks && _hooks!.TryGetValue(entry.Output, out var hookList))
                {
                    foreach (var hook in hookList)
                        gradOutput = hook(gradOutput);
                    grads[entry.Output] = gradOutput;
                }

                // Apply graph-node hooks: name-keyed and predicate-based.
                // These fire after tensor hooks so a user can chain
                // tensor → node modifications. Each set is lazily
                // populated; the null checks below short-circuit the
                // common no-hook case at the cost of one branch.
                if (_nodeHooks is not null
                    && _nodeHooks.TryGetValue(entry.OperationName, out var nodeHookList))
                {
                    foreach (var hook in nodeHookList)
                        gradOutput = hook(gradOutput);
                    grads[entry.Output] = gradOutput;
                }
                if (_nodePredicateHooks is not null)
                {
                    foreach (var (match, hook) in _nodePredicateHooks)
                    {
                        if (match(entry))
                            gradOutput = hook(gradOutput);
                    }
                    grads[entry.Output] = gradOutput;
                }

                // Validate that no input tensor was mutated after recording
                entry.ValidateInputVersions();

                // Invoke the backward function. Phase A (#338) timing
                // wrapper records per-op ticks when AIDOTNET_BWD_TIMING=1.
                long _bwdStart = BackwardTiming.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                var previousAccumulatorOwners = DifferentiableOps.BeginBackwardStep<T>();
                try
                {
                    entry.Backward(gradOutput, inputsArray, entry.Output, entry.SavedState ?? Array.Empty<object>(), engine, grads);
                }
                finally
                {
                    DifferentiableOps.EndBackwardStep(previousAccumulatorOwners);
                }
                if (BackwardTiming.Enabled)
                    BackwardTiming.Record(entry.Backward.Method.Name, System.Diagnostics.Stopwatch.GetTimestamp() - _bwdStart);

                // Performance profiling (only when explicitly enabled)
                // Timing wraps the backward call above — the Stopwatch overhead
                // is negligible relative to backward computation cost.
                if (profileEnabled)
                {
                    System.Console.WriteLine($"  backward[{entry.OperationName}]");
                }

                // Anomaly detection (only when explicitly enabled — either
                // tape.DetectAnomaly or an AnomalyModeScope). Throws the
                // dedicated AnomalyDetectedException so callers can catch
                // autograd anomalies without a broader ArithmeticException
                // match.
                if (numOpsForAnomaly is not null)
                {
                    foreach (var input in inputsArray)
                    {
                        if (grads.TryGetValue(input, out var inputGrad))
                        {
                            for (int k = 0; k < inputGrad.Length; k++)
                            {
                                double val = numOpsForAnomaly.ToDouble(inputGrad[k]);
                                if (double.IsNaN(val) || double.IsInfinity(val))
                                {
                                    // Emit an instant marker on the active profiler
                                    // so a chrome-trace export pinpoints the failing
                                    // op visually. The marker carries the op name
                                    // and the input index so users can localize the
                                    // NaN to the exact backward edge — #220 anomaly
                                    // localization scope.
                                    Profiling.Profiler.RecordInstant(
                                        $"anomaly:{entry.OperationName}",
                                        category: "autograd",
                                        args: new System.Collections.Generic.Dictionary<string, string>
                                        {
                                            ["op"] = entry.OperationName,
                                            ["element"] = k.ToString(System.Globalization.CultureInfo.InvariantCulture),
                                            ["value"] = val.ToString(System.Globalization.CultureInfo.InvariantCulture),
                                        });
                                    throw new AnomalyDetectedException(entry.OperationName);
                                }
                            }
                        }
                    }
                }

                // Retain gradient (skip entirely when not requested — common case)
                if (hasRetainGrad)
                {
                    foreach (var input in inputsArray)
                    {
                        if (_retainGrad!.Contains(input) && grads.TryGetValue(input, out var retained))
                        {
                            // Hook into input tensors that requested gradient retention
                            if (_hooks is not null && _hooks.TryGetValue(input, out var inputHooks))
                            {
                                foreach (var hook in inputHooks)
                                    grads[input] = hook(grads[input]);
                            }
                        }
                    }
                }
            }
        }
        finally
        {
            if (!createGraph)
            {
                SetCurrentTape(savedCurrent);
            }
            DifferentiableOps._isBackwardCreateGraph = savedBackwardCreateGraph;
            // Clear indexed gradient array and reset tensor grad indices
            DifferentiableOps.ClearIndexedGrads();
            DifferentiableOps.ClearIndexedSparseGrads();
            for (int i = 0; i < _entries.Count; i++)
            {
                ref var e = ref _entries[i];
                e.Output._gradIndex = -1;
                if (e.Input0 != null) e.Input0._gradIndex = -1;
                if (e.InputCount >= 2 && e.Input1 != null) e.Input1._gradIndex = -1;
                if (e.InputCount >= 3 && e.Input2 != null) e.Input2._gradIndex = -1;
                if (e.InputsOverflow != null)
                    foreach (var inp in e.InputsOverflow) inp._gradIndex = -1;
            }
            // A nested walk hands the outer pass back its arrays and indices (see where they were set aside).
            if (outerIndexedGrads is not null)
            {
                DifferentiableOps.SetIndexedGrads(outerIndexedGrads);
                if (outerIndexedSparseGrads is not null) DifferentiableOps.SetIndexedSparseGrads(outerIndexedSparseGrads);
                foreach (var displaced in displacedGradIndices!) displaced.Key._gradIndex = displaced.Value;
            }
            // The slow tape walk may skip pruned or gradient-dead entries, but all
            // entries acquired saved-state pins at record time. Release the original
            // forward range exactly once; createGraph entries appended by backward
            // belong to the next higher-order pass and remain pinned.
            ReleaseSavedStatePins(recordedEntryCount, releaseOwnedDeviceState: !_options.Persistent);
        }

        // Tape-walk parity for the .Grad / .GradFn cleanup that ComputeGradientsViaGraph does.
        // AccumulateGrad sets `tensor.Grad = stored` for every tensor that receives a
        // gradient contribution — including forward intermediates — and each tensor's
        // GradFn pointer chains back through the entire forward graph via captured
        // BackwardFunction closures. Without explicit cleanup, any external code that
        // retains even ONE forward intermediate (e.g. a layer's `_lastInput` cache)
        // keeps the whole graph alive across Train calls, surviving Gen2 GC.
        //
        // The previous guard `sources is not null` skipped cleanup whenever the caller
        // didn't specify a source filter. In practice every long-running training loop
        // calls ComputeGradients(loss, sources: null) — including AiDotNet's
        // NeuralNetworkBase.TrainWithTape (passes null and consumes the returned Dictionary
        // directly) — so the cleanup never ran and the heap grew linearly at the per-call
        // saved-for-backward footprint. ooples/AiDotNet#1227 documented this at ~1.5 MB/call
        // on a 4-encoder-layer Transformer; the same model on the equivalent raw-tape
        // probe in this repo measured 0 B/call because the test always passed explicit
        // sources.
        //
        // Fix: run the cleanup whether or not `sources` was provided. When sources is
        // null we still clear .GradFn on every tape-recorded tensor (breaks the graph
        // back-pointer chain) and clear .Grad on tensors that aren't pinned via
        // RetainGrad. The returned `grads` Dictionary already holds the gradient
        // references the caller needs — clearing the per-tensor .Grad field doesn't
        // drop any data the caller can still access through the dictionary.
        //
        // SKIP cleanup when createGraph=true: the outer caller is computing higher-
        // order derivatives (Hvp / Hessian / double-backward), and forward
        // intermediates' .Grad / .GradFn fields are part of the higher-order graph
        // that the next backward pass needs to walk.
        if (!_options.Persistent && !createGraph)
        {
            HashSet<Tensor<T>>? sourceSet = null;
            if (sources is not null)
            {
                sourceSet = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
                foreach (var s in sources) sourceSet.Add(s);
            }

            // Pre-collect every output tensor in the arena: these are the
            // intermediates produced by tape-recorded ops. Graph leaves
            // (parameters / user-supplied roots) never appear as Output in
            // an entry. We need this distinction so the BC contract
            // "param.Grad stays populated after a sources=null backward"
            // holds in the tape-walk path the same way it holds in
            // ComputeGradientsViaGraphCore (line 776+). Without this,
            // calling CleanupTapeEntryGrad on a leaf input would null
            // param.Grad and silently break any consumer reading it.
            var intermediates = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
            for (int i = 0; i < _entries.Count; i++)
            {
                intermediates.Add(_entries[i].Output);
            }

            for (int i = 0; i < _entries.Count; i++)
            {
                ref var e = ref _entries[i];
                CleanupTapeEntryGrad(e.Output, sourceSet, intermediates);
                if (e.Input0 != null) CleanupTapeEntryGrad(e.Input0, sourceSet, intermediates);
                if (e.InputCount >= 2 && e.Input1 != null) CleanupTapeEntryGrad(e.Input1, sourceSet, intermediates);
                if (e.InputCount >= 3 && e.Input2 != null) CleanupTapeEntryGrad(e.Input2, sourceSet, intermediates);
                if (e.InputsOverflow != null)
                {
                    foreach (var inp in e.InputsOverflow)
                    {
                        if (inp != null) CleanupTapeEntryGrad(inp, sourceSet, intermediates);
                    }
                }
            }
        }

        // If sources specified, filter to only those
        if (sources is not null)
        {
            var filtered = new Dictionary<Tensor<T>, Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
            foreach (var source in sources)
            {
                if (grads.TryGetValue(source, out var grad))
                {
                    filtered[source] = grad;
                }
            }

            // Auto-training compiler: record step pattern for both filtered and unfiltered paths
            if (_options.Persistent)
            {
                Compilation.AutoTrainingCompiler.RecordStep(_entries, _entries.Count, loss);
                Compilation.AutoTrainingCompiler.TryCompileBackward(this, loss, sources?.ToArray());
            }

            // The gradients the filter dropped reach no caller: return their device buffers to the pool now (the
            // loss's seed included, which is made fresh each backward). Not under create-graph, where they are part
            // of the higher-order graph.
            if (!createGraph && _engine.Is<DirectGpuTensorEngine>())
            {
                var dropped = new List<Tensor<T>>();
                foreach (var pair in grads)
                    if (!filtered.ContainsKey(pair.Key) && pair.Value is not null) dropped.Add(pair.Value);
                // A seed gradient belongs to the CALLER (a replayed op's upstream gradient, a plan's gradient buffer), not
                // to this tape: never free it. Freeing it released the compiled CNN's MaxPool-output gradient buffer, which
                // the plan writes again the next step (inside a CUDA graph capture that aborted every CNN step's capture).
                var keepForward = ForwardStorageOfEntries();
                if (seedOverride is not null)
                    foreach (var seed in seedOverride)
                        if (seed.Value is not null) keepForward.Add(seed.Value.DataVector);
                ReleaseDroppedGradients(dropped, keepForward, filtered, loss);
            }

            if (!_options.Persistent)
            {
                _entries.Reset();
                _recordingEpoch++;
            }

            return filtered;
        }

        // Auto-training compiler for unfiltered path (no sources specified)
        if (_options.Persistent)
        {
            Compilation.AutoTrainingCompiler.RecordStep(_entries, _entries.Count, loss);
            Compilation.AutoTrainingCompiler.TryCompileBackward(this, loss, sources?.ToArray());
        }

        if (!_options.Persistent)
        {
            _entries.Reset();
            _recordingEpoch++;
        }

        return grads;
    }

    private Tensor<T>? _cachedGradientRelevanceLoss;
    private Tensor<T>[]? _cachedGradientRelevanceSources;
    private int _cachedGradientRelevanceEntryCount = -1;
    private HashSet<Tensor<T>>? _cachedGradientRelevance;

    private Tensor<T>[]? _cachedGradientLeafSourcesKey;
    private int _cachedGradientLeafSourcesEntryCount = -1;
    private Tensor<T>? _cachedGradientLeafSourcesFirstOutput;
    private Tensor<T>? _cachedGradientLeafSourcesLastOutput;
    private HashSet<Tensor<T>>? _cachedGradientLeafSources;

    private void ClearGradientCaches()
    {
        _cachedGradientRelevanceLoss = null;
        _cachedGradientRelevanceSources = null;
        _cachedGradientRelevanceEntryCount = -1;
        _cachedGradientRelevance = null;
        _cachedGradientLeafSourcesKey = null;
        _cachedGradientLeafSourcesEntryCount = -1;
        _cachedGradientLeafSourcesFirstOutput = null;
        _cachedGradientLeafSourcesLastOutput = null;
        _cachedGradientLeafSources = null;
    }

    private HashSet<Tensor<T>> BuildGradientLeafSources(IReadOnlyList<Tensor<T>> sources)
    {
        // A persistent tape re-run with the same sources over the same entries gets the same set; retained and
        // hooked tensors can change between calls, so (as for the relevance cache) those tapes always rebuild.
        bool canCache = _options.Persistent
            && (_retainGrad is null || _retainGrad.Count == 0)
            && (_hooks is null || _hooks.Count == 0);
        if (canCache && _cachedGradientLeafSources is not null
            && _cachedGradientLeafSourcesEntryCount == _entries.Count
            && ReferenceEquals(_cachedGradientLeafSourcesFirstOutput, _entries[0].Output)
            && ReferenceEquals(_cachedGradientLeafSourcesLastOutput, _entries[_entries.Count - 1].Output)
            && SourcesMatch(_cachedGradientLeafSourcesKey, sources))
        {
            return _cachedGradientLeafSources;
        }

        var leaves = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        foreach (var source in sources) leaves.Add(source);
        if (_retainGrad is not null)
            foreach (var retained in _retainGrad) leaves.Add(retained);
        if (_hooks is not null)
            foreach (var hooked in _hooks.Keys) leaves.Add(hooked);
        // This tape's recorded outputs too: a persistent tape's cleanup releases their GradFn, so on a replayed
        // pass they would otherwise look like leaves. Outputs of other tapes keep their GradFn.
        for (int e = 0; e < _entries.Count; e++)
            if (_entries[e].Output is { } output) leaves.Add(output);
        if (canCache)
        {
            _cachedGradientLeafSourcesKey = sources.ToArray();
            _cachedGradientLeafSourcesEntryCount = _entries.Count;
            _cachedGradientLeafSourcesFirstOutput = _entries.Count > 0 ? _entries[0].Output : null;
            _cachedGradientLeafSourcesLastOutput = _entries.Count > 0 ? _entries[_entries.Count - 1].Output : null;
            _cachedGradientLeafSources = leaves;
        }
        return leaves;
    }

    private HashSet<Tensor<T>>? BuildGradientRelevance(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources,
        bool createGraph = false)
    {
        if (sources is null) return null;

        // Every tape walks, whatever its length. The walk-free leaf filter keeps every tensor with a GradFn, so on a short
        // tape a recorded view of a constant (a reshaped teacher target) was "required": a loss then computed a gradient,
        // and its temporaries, for it that a longer tape skipped, and whether a backward ran its cheap or its expensive
        // path depended on the tape's length. The same held for a frozen weight seen through a reshape or transpose on
        // create-graph passes (issue #1855). Explicitly empty sources still install an empty set and produce no gradients.

        bool canCache = _options.Persistent
            && (_retainGrad is null || _retainGrad.Count == 0)
            && (_hooks is null || _hooks.Count == 0);
        if (canCache
            && ReferenceEquals(_cachedGradientRelevanceLoss, loss)
            && _cachedGradientRelevanceEntryCount == _entries.Count
            && SourcesMatch(_cachedGradientRelevanceSources, sources))
        {
            return _cachedGradientRelevance;
        }

        var relevant = new HashSet<Tensor<T>>(
            ReferenceEqualityComparer<Tensor<T>>.Instance);
        foreach (var source in sources) relevant.Add(source);
        if (_retainGrad is not null)
            foreach (var retained in _retainGrad) relevant.Add(retained);
        if (_hooks is not null)
            foreach (var hooked in _hooks.Keys) relevant.Add(hooked);
        // An opaque entry's backward reaches leaves it never recorded as inputs, so no walk over recorded inputs can
        // tell whether it depends on a source: keep it. Only when something was requested: an explicitly empty request
        // (no sources, retained or hooked tensors) must stay empty, or an unfiltered checkpoint's recompute would run
        // and hand every touched leaf to its gradient consumer.
        if (_opaqueOutputs is not null && relevant.Count > 0)
            foreach (var opaque in _opaqueOutputs) relevant.Add(opaque);

        // Prefer the GradFn graph because it can cross tape boundaries. Higher-order
        // differentiation intentionally returns a gradient whose producer nodes belong to an
        // inner tape; the outer tape records only the operations that consume that gradient.
        // Building reachability from this tape's entries alone therefore misses the entire
        // differentiable-gradient chain and incorrectly prunes HVP/Hessian contributions.
        if (loss.GradFn is not null && !RelevanceFromOwnEntries)
        {
            var visited = new HashSet<GradNode<T>>();
            var topoOrder = new List<GradNode<T>>();
            TopologicalSort(loss.GradFn, visited, topoOrder);

            // TopologicalSort returns producers before consumers, so source reachability can be
            // propagated in one forward pass across both current- and cross-tape nodes.
            foreach (var node in topoOrder)
            {
                bool inputRelevant = false;
                if (node.InputsOverflow is not null)
                {
                    foreach (var input in node.InputsOverflow)
                    {
                        if (relevant.Contains(input))
                        {
                            inputRelevant = true;
                            break;
                        }
                    }
                }
                else
                {
                    inputRelevant = node.Input0 is not null && relevant.Contains(node.Input0)
                        || node.InputCount >= 2 && node.Input1 is not null && relevant.Contains(node.Input1)
                        || node.InputCount >= 3 && node.Input2 is not null && relevant.Contains(node.Input2);
                }

                if (inputRelevant && node.Output is not null) relevant.Add(node.Output);
            }

            return CacheGradientRelevance(loss, sources, relevant, canCache);
        }

        // Tape entries are recorded in forward topological order. An output can contribute to a
        // requested source exactly when at least one of its inputs is already source-relevant.
        for (int i = 0; i < _entries.Count; i++)
        {
            ref var entry = ref _entries[i];
            bool inputRelevant = false;
            if (entry.InputsOverflow is not null)
            {
                foreach (var input in entry.InputsOverflow)
                {
                    if (relevant.Contains(input))
                    {
                        inputRelevant = true;
                        break;
                    }
                }
            }
            else
            {
                inputRelevant = relevant.Contains(entry.Input0)
                    || entry.InputCount >= 2 && entry.Input1 is not null && relevant.Contains(entry.Input1)
                    || entry.InputCount >= 3 && entry.Input2 is not null && relevant.Contains(entry.Input2);
            }

            if (inputRelevant) relevant.Add(entry.Output);
        }

        return CacheGradientRelevance(loss, sources, relevant, canCache);
    }

    private static bool SourcesMatch(
        Tensor<T>[]? cached,
        IReadOnlyList<Tensor<T>> sources)
    {
        if (cached is null || cached.Length != sources.Count) return false;
        for (int i = 0; i < cached.Length; i++)
            if (!ReferenceEquals(cached[i], sources[i])) return false;
        return true;
    }

    private HashSet<Tensor<T>> CacheGradientRelevance(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>> sources,
        HashSet<Tensor<T>> relevant,
        bool canCache)
    {
        if (canCache)
        {
            _cachedGradientRelevanceLoss = loss;
            _cachedGradientRelevanceSources = sources.ToArray();
            _cachedGradientRelevanceEntryCount = _entries.Count;
            _cachedGradientRelevance = relevant;
        }
        return relevant;
    }

    private void CleanupTapeEntryGrad(Tensor<T> t, HashSet<Tensor<T>>? sourceSet, HashSet<Tensor<T>> intermediates)
    {
        // Only null GradFn on tensors THIS tape owns. A tensor whose GradFn
        // doesn't belong to this tape's graph (e.g. an output of an outer
        // tape, fed in as input to this tape's ops) must keep its back-
        // pointer intact — otherwise the outer tape's later backward
        // would see a severed graph and either crash or silently drop
        // gradients. The ownership signal is membership in `intermediates`,
        // which holds every Output produced by this tape's entries.
        bool ownedByThisTape = intermediates.Contains(t);
        if (ownedByThisTape)
        {
            t.GradFn = null;
        }
        // Issue #338: clear the tape-pinning flag set by
        // DifferentiableOps.Record* — the backward walk has completed and
        // the tensor is safe to pool again. Cleared regardless of source /
        // RetainGrad status because the pin guards against pool reuse, not
        // .Grad lifecycle.
        t._pinnedByTape = false;
        // Preserve .Grad when the caller explicitly listed this tensor as a source
        // (they're going to read `tensor.Grad` rather than the returned Dictionary).
        if (sourceSet?.Contains(t) == true) return;
        // Preserve .Grad on tensors the user explicitly marked with RetainGrad().
        if (_retainGrad is not null && _retainGrad.Contains(t)) return;
        // Distinguish intermediate vs leaf when sources is null:
        //   sourceSet != null + non-source: caller's explicit filter said
        //     "only keep what I listed" — clear regardless of ownership.
        //     Foreign-leaf .Grad wasn't populated by this backward pass
        //     anyway (this tape only accumulates to its own reachable
        //     graph), so clearing it is effectively a no-op on the typical
        //     nested-tape case.
        //   sourceSet == null + this-tape intermediate: clear (returned
        //     dict still holds the gradient; .Grad is only the per-tensor
        //     mirror).
        //   sourceSet == null + leaf or foreign tensor:
        //     preserve .Grad — for true leaves (params), the BC contract
        //     that AiDotNet.NeuralNetworkBase.TrainWithTape and the graph-
        //     walk path (ComputeGradientsViaGraphCore line 776+) honor;
        //     for foreign tensors, their .Grad belongs to the outer tape
        //     and we must not touch it.
        if (sourceSet is not null || ownedByThisTape)
        {
            t.Grad = null;
        }
    }

    /// <summary>
    /// Graph-based backward: walks GradFn pointers on tensors instead of the tape.
    /// Eliminates tape traversal, dictionary lookups, and relevance checks.
    /// </summary>
    // Cached delegate chain for persistent tapes — avoids topological sort on repeat backward
    private CompiledDelegateChain<T>? _cachedDelegateChain;

    private static bool ChainRootedAt(CompiledDelegateChain<T> chain, Tensor<T> loss)
    {
        var steps = chain.Steps;
        for (int i = 0; i < steps.Length; i++)
            if (ReferenceEquals(steps[i].Output, loss)) return true;
        return false;
    }

    /// <summary>
    /// Returns the device buffers of the gradients a backward pass dropped (intermediate tensors' gradients, which
    /// no caller receives) to the GPU engine's pool. The GC would free them eventually; freeing them here keeps a
    /// training loop's device memory near its working set, as PyTorch frees its graph after backward. A dropped
    /// gradient is skipped when its storage is shared with anything that outlives backward: a returned gradient (a
    /// reshape's gradient is a view of its output's), the loss, or a forward tensor.
    /// </summary>
    private void ReleaseDroppedGradients(List<Tensor<T>> dropped, HashSet<object> forwardStorage,
        Dictionary<Tensor<T>, Tensor<T>> result, Tensor<T> loss)
    {
                if (dropped.Count == 0 || !_engine.TryGet<DirectGpuTensorEngine>(out var gpu)) return;
        var kept = forwardStorage;
        kept.Add(loss.DataVector);
        foreach (var gradient in result.Values)
            if (gradient is not null) kept.Add(gradient.DataVector);
        if (_retainGrad is not null)
            foreach (var t in _retainGrad)
                if (t.Grad is { } g) kept.Add(g.DataVector);
        bool rentedReleased = !s_inReleaseDroppedGradients;
        if (rentedReleased) s_inReleaseDroppedGradients = true; // lgtm[cs/static-field-written-by-instance] thread-static scratch, rented under the reentrancy flag
        var released = rentedReleased
            ? (s_scratchReleasedStorages ??= new HashSet<object>(ReferenceEqualityComparer<object>.Instance)) // lgtm[cs/static-field-written-by-instance] thread-static scratch, rented under the reentrancy flag
            : new HashSet<object>(ReferenceEqualityComparer<object>.Instance);
        try
        {
            foreach (var gradient in dropped)
            {
                var storage = gradient.DataVector;
                if (kept.Contains(storage)) continue;
                if (!released.Add(storage)) continue;
                gpu.ReleaseDeadDeviceStorage(gradient);
            }
        }
        finally
        {
            if (rentedReleased)
            {
                released.Clear();
                s_inReleaseDroppedGradients = false; // lgtm[cs/static-field-written-by-instance] thread-static scratch, rented under the reentrancy flag
            }
        }
    }

    [ThreadStatic] private static bool s_inReleaseDroppedGradients;
    [ThreadStatic] private static HashSet<object>? s_scratchReleasedStorages;
    [ThreadStatic] private static bool s_inCleanupCachedReplay;
    [ThreadStatic] private static HashSet<Tensor<T>>? s_scratchReplaySources;
    [ThreadStatic] private static HashSet<Tensor<T>>? s_scratchReplayIntermediates;
    [ThreadStatic] private static List<Tensor<T>>? s_scratchReplayDropped;
    [ThreadStatic] private static HashSet<object>? s_scratchReplayForwardStorage;

    private Dictionary<Tensor<T>, Tensor<T>> ComputeGradientsViaGraph(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources)
    {
        int recordedEntryCount = _entries.Count;
        // Suspend recording while backward runs so engine ops invoked from
        // backward funcs don't append to *this* tape (would shift bounded
        // tapes / corrupt persistent ones), and so backward fast paths that
        // gate on `Current is null` (parallel SimdGemm in MatMulBackward et
        // al.) are actually reachable on the graph path. The tape-walk path
        // does the same just before its main loop; this is the parity fix
        // for the graph path, which is the common case (createGraph=false,
        // no anomaly detection, no hooks).
        //
        // We DON'T suspend when this graph backward is itself running inside
        // an outer createGraph=true backward (DifferentiableOps._isBackwardCreateGraph
        // signals that), because the outer tape wants to keep recording so
        // each gradient computation lands in the higher-order graph for Hvp.
        var savedCurrent = _current;
        bool suspendTape = !DifferentiableOps._isBackwardCreateGraph;
        if (suspendTape)
        {
            SetCurrentTape(null);
        }

        try
        {
            return ComputeGradientsViaGraphCore(loss, sources);
        }
        finally
        {
            // Graph traversal reaches only loss-connected nodes. Pin acquisition is
            // per tape entry, so release the complete pre-backward entry range here;
            // this also covers dead entries and cached-replay early returns.
            ReleaseSavedStatePins(recordedEntryCount, releaseOwnedDeviceState: !_options.Persistent);
            if (suspendTape)
            {
                SetCurrentTape(savedCurrent);
            }
        }
    }

    private Dictionary<Tensor<T>, Tensor<T>> ComputeGradientsViaGraphCore(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources)
    {
        // Rebindable plan cache: fresh-tape repeat-pattern fast path.
        if (!_options.Persistent
            && !DifferentiableOps._isBackwardCreateGraph
            && _entries.Count > 0)
        {
            long lookupHash = AutoTrainingCompiler.ComputeStructureHash(_entries, _entries.Count);
            // Quick signature check first — empty cache or hash mismatch
            // both return false at the cost of three thread-static field
            // reads, much cheaper than the full TryExecute call.
            if (RebindablePlanCache<T>.TrySignature(lookupHash, _entries.Count))
            {
                var savedCurrent = _current;
                SetCurrentTape(null);
                try
                {
                    // Issue #338 Item 3: compiled-IL backward walker. When
                    // AIDOTNET_COMPILED_BACKWARD is enabled, route through
                    // the pattern-keyed walker cache. The walker today is
                    // a passthrough (same dispatch logic, just hoisted out
                    // of the cache module); future commits replace each
                    // walker with a DynamicMethod whose IL bakes in the
                    // index sequence + backward delegate signatures.
                    if (CompiledBackwardWalk<T>.Enabled)
                    {
                        var walker = CompiledBackwardWalk<T>.TryGetWalker(lookupHash);
                        if (walker is not null)
                        {
                            var compiledResult = walker(_entries, loss, sources, _engine);
                            if (compiledResult is not null)
                            {
                                CleanupAfterCachedReplay(compiledResult, sources, loss);
                                return compiledResult;
                            }
                        }
                    }

                    var cached = RebindablePlanCache<T>.TryExecute(lookupHash, _entries, loss, sources, _engine, _retainGrad);
                    if (cached is not null)
                    {
                        // Per-call cleanup parity with the fresh-walk path
                        // below — clear GradFn / .Grad on intermediates so
                        // they don't pin one full backward's worth of
                        // gradient tensors across successive calls.
                        CleanupAfterCachedReplay(cached, sources, loss);
                        return cached;
                    }
                }
                finally { SetCurrentTape(savedCurrent); }
            }
        }

        // Issue #319 Phase 1: thread-local scratch buffers for the
        // backward dispatch path. Acquire once at the top of the call;
        // nested backwards (createGraph=true Hessian path) fall back to
        // fresh allocation everywhere — the inner call would otherwise
        // clobber the outer call's buffers.
        bool acquiredScratch = BackwardScratch<T>.TryAcquire();
        try
        {
            // If we have a cached delegate chain from a previous
            // backward, replay it directly. The chain itself is
            // immutable; only the grads dict + seed gradient are
            // rented, both inside chain.Execute. Apply the same
            // per-intermediate .Grad cleanup the fresh-walk path does
            // (the persistent-tape replay would otherwise pin one full
            // backward's worth of gradient tensors on every
            // intermediate between Execute calls — reopened-#1227 with
            // the consumer-side cache pattern). We CANNOT clear GradFn
            // here: the chain reuses each step's Output.GradFn on the
            // next Execute, so it has to stay live. .Grad gets re-set
            // by AccumulateGrad on the next forward+backward anyway,
            // so clearing here only severs the per-tensor mirror — the
            // returned grads dict carries the data either way.
            // Only a chain built for THIS loss: its steps address the tensors of the recording it was built from, so
            // replaying it for another recording's loss seeds a gradient nothing reads and returns no gradients.
            if (_cachedDelegateChain is not null && !ChainRootedAt(_cachedDelegateChain, loss))
            {
                _cachedDelegateChain.Clear();
                _cachedDelegateChain = null;
            }
            if (_cachedDelegateChain is not null)
            {
                var cachedResult = _cachedDelegateChain.Execute(
                    loss, sources, _engine, useScratch: acquiredScratch, retainedTensors: _retainGrad);
                HashSet<Tensor<T>>? cachedSourceSet = null;
                if (sources is not null)
                {
                    cachedSourceSet = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
                    foreach (var s in sources) cachedSourceSet.Add(s);
                }
                var cachedSteps = _cachedDelegateChain.Steps;
                for (int i = 0; i < cachedSteps.Length; i++)
                {
                    ref var step = ref cachedSteps[i];
                    if (cachedSourceSet?.Contains(step.Output) == true) continue;
                    if (_retainGrad is not null && _retainGrad.Contains(step.Output)) continue;
                    step.Output.Grad = null;
                }
                return cachedResult;
            }

            var engine = _engine;
            HashSet<GradNode<T>> visited;
            List<GradNode<T>> topoOrder;
            if (acquiredScratch)
            {
                visited = BackwardScratch<T>.RentVisited();
                topoOrder = BackwardScratch<T>.RentTopoOrder();
            }
            else
            {
                visited = new HashSet<GradNode<T>>();
                topoOrder = new List<GradNode<T>>();
            }

            // Topological sort via DFS from loss.GradFn — build the execution order.
            // The walk CAN cross tape boundaries — that's how higher-order AD
            // (createGraph=true → Hvp) reaches recorded backward ops from a
            // prior tape. Cross-tape cleanup is gated below by OwningTape
            // identity instead of restricting the walk itself.
            TopologicalSort(loss.GradFn!, visited, topoOrder);

            // Build delegate chain from topological order (capture for replay).
            // Persistent tapes need a private array — the chain is cached on the
            // tape and re-executed on later backwards, so we can't share the
            // scratch buffer with the next call. Non-persistent tapes rent
            // from the scratch pool and clear on release.
            int stepCount = topoOrder.Count;
            BackwardStep<T>[] steps;
            if (_options.Persistent || !acquiredScratch)
            {
                steps = new BackwardStep<T>[stepCount];
            }
            else
            {
                steps = BackwardScratch<T>.RentSteps(stepCount);
            }
            for (int i = 0; i < stepCount; i++)
            {
                var node = topoOrder[stepCount - 1 - i]; // reverse for backward order
                var nodeOutput = node.Output ?? throw new InvalidOperationException(
                    "Backward: GradNode.Output was null during delegate-chain build (node already released).");
                var nodeBackward = node.Backward ?? throw new InvalidOperationException(
                    "Backward: GradNode.Backward was null during delegate-chain build (node already released).");
                steps[i] = new BackwardStep<T>
                {
                    Output = nodeOutput,
                    Inputs = node.GetInputsArray(),
                    Backward = nodeBackward,
                    SavedState = node.SavedState
                };
            }

            var chain = new CompiledDelegateChain<T>(steps, stepCount);

            // Cache for persistent tapes (same network structure every step)
            if (_options.Persistent)
                _cachedDelegateChain = chain;

            // Execute the chain
            var result = chain.Execute(
                loss, sources, engine, useScratch: acquiredScratch, retainedTensors: _retainGrad);
            // The chain returned only the requested gradients; the others it computed go back to the pool below, once
            // the cleanup has proven them unshared (ReleaseDroppedGradients).
            var droppedByChain = DifferentiableOps._isBackwardCreateGraph ? null : DroppedGradients<T>.Take();
            if (DifferentiableOps._isBackwardCreateGraph) DroppedGradients<T>.Take();
            HashSet<object>? forwardStorage = null;

            // Build rebindable plan for fresh-tape callers (closes the
            // consumer fresh-tape gap from issue #327). MUST run AFTER
            // chain.Execute — building the plan before Execute mutated
            // state that broke higher-order AD (Hvp/Hessian); see the
            // bisection comment in RebindablePlanCache for details.
            //
            // After Execute, we know:
            //   * The backward pass completed and produced `result`.
            //   * tape entries are stable (recording suspended during
            //     non-createGraph backward; for createGraph, rebindEligible
            //     is false).
            // Building + storing the plan here lets the NEXT fresh tape
            // with the same forward pattern hit the cache at the top of
            // this method (TryGet) and skip DFS + step-build entirely.
            if (!_options.Persistent
                && !DifferentiableOps._isBackwardCreateGraph
                && _entries.Count > 0)
            {
                // Detect cross-tape walks (Hvp / higher-order AD nests tapes;
                // the topoOrder crosses into the inner tape's nodes). The
                // cache only knows about THIS tape's entries — a cached plan
                // would silently skip the inner tape's gradient contributions
                // and produce wrong gradients on every replay. Punt to the
                // DFS path on every call when any cross-tape node appears.
                bool crossTape = false;
                for (int i = 0; i < stepCount; i++)
                {
                    if (!ReferenceEquals(topoOrder[i].OwningTape, this))
                    {
                        crossTape = true;
                        break;
                    }
                }

                if (!crossTape)
                {
                    long patternHash = AutoTrainingCompiler.ComputeStructureHash(_entries, _entries.Count);

                    // Map each GradNode in topoOrder to its tape entry index.
                    // Tape entries are recorded in forward (topological) order;
                    // entry.Output.GradFn IS the GradNode for that op. One O(N)
                    // walk gives us the map for the per-node lookup below.
                    var nodeToEntryIndex = new Dictionary<GradNode<T>, int>(_entries.Count);
                    for (int e = 0; e < _entries.Count; e++)
                    {
                        ref var rec = ref _entries[e];
                        var fn = rec.Output?.GradFn;
                        if (fn is not null && !nodeToEntryIndex.ContainsKey(fn))
                            nodeToEntryIndex[fn] = e;
                    }

                    // reverseTopoIndices[i] = entry index of the i-th step
                    // we'd dispatch in backward (topoOrder traversed in reverse).
                    var reverseTopoIndices = new int[stepCount];
                    int writeIdx = 0;
                    for (int i = stepCount - 1; i >= 0; i--)
                    {
                        var node = topoOrder[i];
                        if (nodeToEntryIndex.TryGetValue(node, out int entryIdx))
                            reverseTopoIndices[writeIdx++] = entryIdx;
                    }
                    // A rebindable plan is correct only when EVERY graph node has a matching
                    // current-tape entry. Graph-only nodes cannot be represented by an entry-index
                    // replay. Never cache a partial walk: falling back to DFS costs time; replaying
                    // a partial walk silently loses gradients.
                    if (writeIdx == reverseTopoIndices.Length)
                    {
                        RebindablePlanCache<T>.Store(
                            patternHash, _entries.Count, reverseTopoIndices, _entries);
                    }
                }
            }

        // Clear GradFn to release graph memory (non-persistent tapes
        // get new graphs each step). Walk inputs inline rather than
        // via GetInputsArray() — that helper allocates a fresh
        // Tensor<T>[] every call and we'd burn one allocation per
        // node solely to traverse refs we already have direct field
        // access to. Issue #279: the per-train allocation bloat
        // compounds the leak signature.
        //
        // ALSO clear .Grad on intermediate tensors. AccumulateGrad
        // sets `tensor.Grad = stored` for every tensor that receives
        // a gradient contribution, including forward intermediates
        // (Q, K, V, attention scores, layernorm outputs, …). Those
        // intermediates have no caller-visible reason to keep .Grad
        // populated after backward returns — only the `sources`
        // (model parameters) are read by the optimizer. Leaving
        // .Grad set chains the gradient tensor's lifetime to the
        // intermediate's lifetime; when ANY external reference holds
        // the intermediate (a pooled output buffer, a weak-ref
        // tracker, debugging hook, …) the gradient stays live too.
        // Source tensors keep .Grad — that's the optimizer's input.
        // Tensors registered via RetainGrad() also keep .Grad — that's the
        // user's explicit request to retain gradients on a non-leaf tensor.
            if (!_options.Persistent)
            {
                // Build a set of source tensors for O(1) sourcehood check.
                //   sources != null (even if empty): caller specified the
                //     protected set explicitly — keep .Grad on listed
                //     sources, clear on everything else (including the
                //     empty-set case).
                //   sources == null: caller is consuming gradients via
                //     the returned dictionary (the standard pattern in
                //     AiDotNet.NeuralNetworkBase.TrainWithTape). We MUST
                //     still clear .Grad on forward intermediates — a
                //     consumer-side cache that retains a single
                //     intermediate (a layer's `_lastInput`, a streaming
                //     pool retention, …) would otherwise pin one full
                //     backward's worth of gradient tensors across every
                //     successive Train call (reopened-#1227 measured this
                //     at ~1.5 MB/call on a 4-encoder-layer Transformer).
                //     The dict returned to the caller keeps the gradient
                //     references by value — clearing per-tensor .Grad
                //     just severs the back-pointer from intermediates,
                //     not the dict's mapping.
                HashSet<Tensor<T>>? sourceSet = null;
                if (sources is not null)
                {
                    // Reuse the thread-local source set when we own the scratch.
                    sourceSet = acquiredScratch
                        ? BackwardScratch<T>.RentSourceSet()
                        : new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
                    foreach (var s in sources) sourceSet.Add(s);
                }
                // Local helper: should this tensor keep its .Grad?
                //   - Explicit source (caller asked for its grad by reference): yes
                //   - RetainGrad-marked non-leaf: yes
                //   - Otherwise: no — even when sources was null, because the
                //     gradient is preserved in the returned dictionary
                //     regardless of whether .Grad stays set on the tensor.
                //     (See the long comment above for why this is required
                //     to close reopened-#1227.)
                bool ShouldKeepGrad(Tensor<T> t)
                {
                    if (sourceSet?.Contains(t) == true) return true;
                    if (_retainGrad is not null && _retainGrad.Contains(t)) return true;
                    return false;
                }
                // Per-tensor ownership guard (PR #322 review #1): the node-level
                // OwningTape check below ensures we don't process a foreign
                // tape's NODE, but a this-tape node can still have a foreign
                // tape's tensor as INPUT (e.g. checkpoint outputs flowing
                // into the inner tape). Cleaning .GradFn / .Grad on those
                // inputs would corrupt the outer tape's state. Gate per-input
                // cleanup on whether the input's GradFn (its producer)
                // belongs to this tape.
                bool InputOwnedByThisTape(Tensor<T> t)
                {
                    var fn = t.GradFn;
                    if (fn is null) return false;  // leaf — leave it alone
                    return ReferenceEquals(fn.OwningTape, this);
                }
                // Issue #319 Phase 3: while clearing GradFn references on
                // tape tensors, also return the GradNode itself to the
                // pool. Safe only when:
                //   - this isn't a createGraph=true backward (the
                //     higher-order recorder added new ops that
                //     reference these same nodes)
                //   - the tape isn't persistent (the chain is cached
                //     and may be re-executed on the next backward)
                bool canPoolNodes = !DifferentiableOps._isBackwardCreateGraph;

                // Gradients this cleanup drops belong to no caller: once backward is done they are dead, and their device
                // buffers go back to the pool now rather than when the GC finds them (see ReleaseDroppedGradients).
                List<Tensor<T>>? droppedGrads = _engine.Is<DirectGpuTensorEngine>() && !DifferentiableOps._isBackwardCreateGraph
                    ? (droppedByChain ??= new List<Tensor<T>>()) : null;
                if (droppedGrads is not null) forwardStorage = new HashSet<object>(ReferenceEqualityComparer<object>.Instance);
                void DropGrad(Tensor<T> t)
                {
                    if (droppedGrads is not null && t.Grad is { } dropped) droppedGrads.Add(dropped);
                    t.Grad = null;
                }
                void NoteForward(Tensor<T>? t)
                {
                    if (forwardStorage is not null && t is not null) forwardStorage.Add(t.DataVector);
                }
                bool canPoolIntermediates = canPoolNodes;
                foreach (var node in topoOrder)
                {
                    // Cross-tape guard (PR #322 review #17): the topo
                    // sort follows GradFn pointers across tape boundaries
                    // when a shared tensor's GradFn points back to an
                    // outer tape's node (GradientCheckpointing pattern).
                    // We must NOT null GradFn/Grad on those outer-owned
                    // tensors — the outer's cleanup still depends on
                    // them. The graph walk itself is allowed to cross
                    // tape boundaries (higher-order AD / Hvp needs that);
                    // only the destructive cleanup is restricted.
                    bool nodeOwnedByThisTape = ReferenceEquals(node.OwningTape, this);
                    if (!nodeOwnedByThisTape) continue;

                    // node.Output is owned by this tape (verified above). It may
                    // already be null when the streaming backward released it after
                    // consuming it — nothing left to clean in that case.
                    var nodeOutput = node.Output;
                    NoteForward(nodeOutput);
                    NoteForward(node.Input0);
                    NoteForward(node.Input1);
                    NoteForward(node.Input2);
                    if (node.InputsOverflow is not null)
                        foreach (var inp in node.InputsOverflow) NoteForward(inp);
                    if (nodeOutput is not null)
                    {
                        nodeOutput.GradFn = null;
                        // Issue #338: clear the tape-pinning flag on every
                        // tape-owned tensor we touch — the backward walk has
                        // consumed it and pooling is safe again.
                        nodeOutput._pinnedByTape = false;
                        if (!ShouldKeepGrad(nodeOutput))
                            DropGrad(nodeOutput);
                    }
                    if (node.Input0 is not null) node.Input0._pinnedByTape = false;
                    if (node.Input1 is not null) node.Input1._pinnedByTape = false;
                    if (node.Input2 is not null) node.Input2._pinnedByTape = false;
                    if (node.InputsOverflow is not null)
                        foreach (var inp in node.InputsOverflow)
                            inp._pinnedByTape = false;
                    // Input0 CAN be a leaf (no GradFn) or a foreign-tape intermediate
                    // (GradFn.OwningTape != this), or null when the streaming backward
                    // already released this node's inputs.
                    //   null: already released — nothing to clean.
                    //   leaf: preserve .Grad — that's the BC contract for
                    //     param.Grad-reading consumers.
                    //   foreign: preserve both .GradFn and .Grad — those
                    //     belong to the outer tape.
                    //   this-tape intermediate: clear both, gated by
                    //     ShouldKeepGrad for the source / RetainGrad cases.
                    var in0 = node.Input0;
                    if (in0 is not null && InputOwnedByThisTape(in0))
                    {
                        in0.GradFn = null;
                        if (!ShouldKeepGrad(in0))
                            DropGrad(in0);
                    }
                    else if (in0 is not null && sourceSet is not null && !ShouldKeepGrad(in0))
                    {
                        // Caller's explicit "keep what I listed" contract:
                        // foreign-leaf .Grad wasn't populated by this
                        // backward anyway, so clearing here is a no-op for
                        // nested-tape inputs — but matches the behavior of
                        // the non-Persistent leak-fix path.
                        DropGrad(in0);
                    }

                    if (node.Input1 is not null)
                    {
                        if (InputOwnedByThisTape(node.Input1))
                        {
                            node.Input1.GradFn = null;
                            if (!ShouldKeepGrad(node.Input1))
                                DropGrad(node.Input1);
                        }
                        else if (sourceSet is not null && !ShouldKeepGrad(node.Input1))
                        {
                            DropGrad(node.Input1);
                        }
                    }
                    if (node.Input2 is not null)
                    {
                        if (InputOwnedByThisTape(node.Input2))
                        {
                            node.Input2.GradFn = null;
                            if (!ShouldKeepGrad(node.Input2))
                                DropGrad(node.Input2);
                        }
                        else if (sourceSet is not null && !ShouldKeepGrad(node.Input2))
                        {
                            DropGrad(node.Input2);
                        }
                    }
                    if (node.InputsOverflow is not null)
                    {
                        foreach (var inp in node.InputsOverflow)
                        {
                            if (inp is null) continue;
                            if (InputOwnedByThisTape(inp))
                            {
                                inp.GradFn = null;
                                if (!ShouldKeepGrad(inp))
                                    DropGrad(inp);
                            }
                            else if (sourceSet is not null && !ShouldKeepGrad(inp))
                            {
                                DropGrad(inp);
                            }
                        }
                    }

                    // Pool return is also gated on createGraph mode —
                    // higher-order AD keeps the recorded ops alive past
                    // this cleanup. Already-gated by OwningTape above.
                    if (canPoolNodes)
                    {
                        GradNodePool<T>.Return(node);
                    }

                    // node.Output is intentionally NOT pooled — user code
                    // may still hold it (loss, logged intermediates). Safe
                    // forward-intermediate pooling needs an opt-in API or
                    // Tensor-side liveness tracking.
                }
            }
            else
            {
                // Issue #283 / #338: persistent-tape path. Pre-fix this branch
                // only cleared _pinnedByTape flags; .GradFn / .Grad were left
                // set, so any consumer holding an intermediate tensor (the
                // layer-cache pattern: MultiHeadAttentionLayer's _lastInput
                // etc.) pinned the entire backward graph through that
                // intermediate's GradFn pointer. The chain.Execute uses
                // BackwardStep[] which stores Output / Inputs directly — it
                // does NOT follow tensor.GradFn at execute time — so nulling
                // GradFn here is safe even though the chain is cached for
                // replay. The next forward will re-set GradFn on every
                // intermediate before the next backward runs.
                //
                // sourceSet collection mirrors the !Persistent branch above
                // so the keepGrad rule (explicit sources / RetainGrad)
                // applies consistently.
                HashSet<Tensor<T>>? persistentSourceSet = null;
                if (sources is not null)
                {
                    persistentSourceSet = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
                    foreach (var s in sources) persistentSourceSet.Add(s);
                }
                bool PersistentShouldKeepGrad(Tensor<T> t)
                {
                    if (persistentSourceSet?.Contains(t) == true) return true;
                    if (_retainGrad is not null && _retainGrad.Contains(t)) return true;
                    return false;
                }

                foreach (var node in topoOrder)
                {
                    if (!ReferenceEquals(node.OwningTape, this)) continue;
                    // node.Output may already be null when the streaming backward
                    // released it after consuming it — skip its cleanup in that case.
                    var nodeOutput = node.Output;
                    if (nodeOutput is not null) nodeOutput._pinnedByTape = false;
                    if (node.Input0 is not null) node.Input0._pinnedByTape = false;
                    if (node.Input1 is not null) node.Input1._pinnedByTape = false;
                    if (node.Input2 is not null) node.Input2._pinnedByTape = false;
                    if (node.InputsOverflow is not null)
                        foreach (var inp in node.InputsOverflow)
                            inp._pinnedByTape = false;
                    // Issue #283 fix: destructive cleanup on Output AND on
                    // intermediate Inputs. Output is always an intermediate
                    // (leaves never appear as Output of an entry). Inputs
                    // may be leaves (params / raw inputs) — preserve their
                    // .Grad and don't touch their .GradFn (leaves have
                    // GradFn=null anyway, or it belongs to an outer tape).
                    if (nodeOutput is not null)
                    {
                        nodeOutput.GradFn = null;
                        if (!PersistentShouldKeepGrad(nodeOutput))
                            nodeOutput.Grad = null;
                    }

                    static void ClearIfIntermediate(Tensor<T>? t, GradientTape<T> self,
                        Func<Tensor<T>, bool> shouldKeep, bool canPool)
                    {
                        if (t is null) return;
                        var fn = t.GradFn;
                        if (fn is null) return;
                        if (!ReferenceEquals(fn.OwningTape, self)) return;
                        t.GradFn = null;
                        if (!shouldKeep(t)) t.Grad = null;
                        if (canPool) GradNodePool<T>.Return(fn);
                    }
                    bool canPoolPersist = !DifferentiableOps._isBackwardCreateGraph;
                    ClearIfIntermediate(node.Input0, this, PersistentShouldKeepGrad, canPoolPersist);
                    if (node.InputCount >= 2) ClearIfIntermediate(node.Input1, this, PersistentShouldKeepGrad, canPoolPersist);
                    if (node.InputCount >= 3) ClearIfIntermediate(node.Input2, this, PersistentShouldKeepGrad, canPoolPersist);
                    if (node.InputsOverflow is not null)
                    {
                        foreach (var inp in node.InputsOverflow)
                            ClearIfIntermediate(inp, this, PersistentShouldKeepGrad, canPoolPersist);
                    }

                    // Pool-return this node too (already nulled GradFn on output above).
                    if (canPoolPersist) GradNodePool<T>.Return(node);
                }
            }

            // Drop captured refs in the steps array's live range so they
            // don't extend tensor lifetimes through the scratch pool.
            // Skip for persistent tapes — the chain caches `steps` for
            // re-execution on the next backward call.
            if (!_options.Persistent && acquiredScratch)
            {
                BackwardScratch<T>.ClearStepsRange(stepCount);
            }

            if (droppedByChain is { Count: > 0 } && _engine.Is<DirectGpuTensorEngine>())
            {
                var keptForward = ForwardStorageOfEntries();
                if (forwardStorage is not null) keptForward.UnionWith(forwardStorage);
                ReleaseDroppedGradients(droppedByChain, keptForward, result, loss);
            }

            return result;
        }
        finally
        {
            if (acquiredScratch)
            {
                BackwardScratch<T>.Release();
            }
        }
    }


    // Per-call cleanup invoked when the rebindable plan cache hit fires.
    // Walks tape entries, clears GradFn / .Grad on intermediates the
    // caller didn't ask to keep, and returns GradNodes to the pool.
    // Mirrors BOTH the tape-walk path's input cleanup (lines 611-625)
    // AND the graph-walk path's pool-return (lines 1047-1148) — without
    // this, every cache hit pins one backward's worth of gradient
    // tensors AND leaves intermediate inputs' .Grad / .GradFn pointing
    // at recycled GradNodes, which on Linux Server GC manifests as
    // 7-of-14 forward intermediates surviving Gen2 GC (issue #283
    // CI repro: xNorm, q, k, attn-softmax, ctx, residual, h2-relu).
    private void CleanupAfterCachedReplay(
        Dictionary<Tensor<T>, Tensor<T>> result,
        IReadOnlyList<Tensor<T>>? sources,
        Tensor<T> loss)
    {
        if (DifferentiableOps._isBackwardCreateGraph)
        {
            DroppedGradients<T>.Take();   // nothing is freed under create-graph; just empty the slot
            return;
        }

        bool rentedScratch = !s_inCleanupCachedReplay;
        if (rentedScratch) s_inCleanupCachedReplay = true; // lgtm[cs/static-field-written-by-instance] thread-static scratch, rented under the reentrancy flag

        HashSet<Tensor<T>>? sourceSet = null;
        HashSet<Tensor<T>> intermediates = rentedScratch
            ? (s_scratchReplayIntermediates ??= new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance)) // lgtm[cs/static-field-written-by-instance] thread-static scratch, rented under the reentrancy flag
            : new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        List<Tensor<T>>? replayDropped = null;
        HashSet<object>? forwardStorage = null;

        try
        {
            if (sources is not null)
            {
                sourceSet = rentedScratch
                    ? (s_scratchReplaySources ??= new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance)) // lgtm[cs/static-field-written-by-instance] thread-static scratch, rented under the reentrancy flag
                    : new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
                foreach (var s in sources) sourceSet.Add(s);
            }

            for (int i = 0; i < _entries.Count; i++)
            {
                var o = _entries[i].Output;
                if (o is not null) intermediates.Add(o);
            }

            var fromReplay = DroppedGradients<T>.Take();
            if (_engine.Is<DirectGpuTensorEngine>())
            {
                replayDropped = fromReplay
                    ?? (rentedScratch
                        ? (s_scratchReplayDropped ??= new List<Tensor<T>>(256)) // lgtm[cs/static-field-written-by-instance] thread-static scratch, rented under the reentrancy flag
                        : new List<Tensor<T>>());
            }

            for (int i = 0; i < _entries.Count; i++)
            {
                ref var entry = ref _entries[i];
                var output = entry.Output;
                if (output is null) continue;
                var fn = output.GradFn;
                if (fn is not null && ReferenceEquals(fn.OwningTape, this))
                {
                    output.GradFn = null;
                    output._pinnedByTape = false;
                    bool keepGrad = sourceSet?.Contains(output) == true
                        || (_retainGrad is not null && _retainGrad.Contains(output));
                    if (!keepGrad)
                    {
                        if (replayDropped is not null && output.Grad is { } dropped) replayDropped.Add(dropped);
                        output.Grad = null;
                    }
                    GradNodePool<T>.Return(fn);
                }

                CleanupCachedReplayInput(entry.Input0, sourceSet, intermediates);
                if (entry.InputCount >= 2) CleanupCachedReplayInput(entry.Input1, sourceSet, intermediates);
                if (entry.InputCount >= 3) CleanupCachedReplayInput(entry.Input2, sourceSet, intermediates);
                if (entry.InputsOverflow is not null)
                {
                    foreach (var inp in entry.InputsOverflow)
                        CleanupCachedReplayInput(inp, sourceSet, intermediates);
                }
            }

            if (replayDropped is not null && replayDropped.Count > 0)
            {
                forwardStorage = rentedScratch
                    ? (s_scratchReplayForwardStorage ??= new HashSet<object>(ReferenceEqualityComparer<object>.Instance)) // lgtm[cs/static-field-written-by-instance] thread-static scratch, rented under the reentrancy flag
                    : new HashSet<object>(ReferenceEqualityComparer<object>.Instance);
                PopulateForwardStorageOfEntries(forwardStorage);
                ReleaseDroppedGradients(replayDropped, forwardStorage, result, loss);
            }
        }
        finally
        {
            if (rentedScratch)
            {
                sourceSet?.Clear();
                intermediates.Clear();
                if (ReferenceEquals(replayDropped, s_scratchReplayDropped))
                    replayDropped?.Clear();
                forwardStorage?.Clear();
                s_inCleanupCachedReplay = false; // lgtm[cs/static-field-written-by-instance] thread-static scratch, rented under the reentrancy flag
            }
        }
    }

    /// <summary>The storage of every tensor the recorded forward read or wrote: none of it may be freed as a gradient.</summary>
    private HashSet<object> ForwardStorageOfEntries()
    {
        var forwardStorage = new HashSet<object>(ReferenceEqualityComparer<object>.Instance);
        PopulateForwardStorageOfEntries(forwardStorage);
        return forwardStorage;
    }

    private void PopulateForwardStorageOfEntries(HashSet<object> forwardStorage)
    {
        for (int i = 0; i < _entries.Count; i++)
        {
            ref var entry = ref _entries[i];
            if (entry.Output is { } o) forwardStorage.Add(o.DataVector);
            if (entry.Input0 is { } a) forwardStorage.Add(a.DataVector);
            if (entry.InputCount >= 2 && entry.Input1 is { } b) forwardStorage.Add(b.DataVector);
            if (entry.InputCount >= 3 && entry.Input2 is { } c) forwardStorage.Add(c.DataVector);
            if (entry.InputsOverflow is not null)
                foreach (var inp in entry.InputsOverflow)
                    if (inp is not null) forwardStorage.Add(inp.DataVector);
        }
    }

    private void CleanupCachedReplayInput(
        Tensor<T>? t, HashSet<Tensor<T>>? sourceSet, HashSet<Tensor<T>> intermediates)
    {
        if (t is null) return;
        // Issue #338: clear the tape-pinning flag set by DifferentiableOps.Record*
        // — backward replay has consumed this tensor and pooling is safe again.
        t._pinnedByTape = false;
        bool ownedByThisTape = intermediates.Contains(t);
        if (ownedByThisTape)
        {
            // Idempotent — the Output-loop already cleared this for entries
            // visited earlier in the walk. Cheap to repeat; cheap to skip.
            t.GradFn = null;
        }
        if (sourceSet?.Contains(t) == true) return;
        if (_retainGrad is not null && _retainGrad.Contains(t)) return;
        // Same gating as CleanupTapeEntryGrad: clear .Grad only when
        // the caller explicitly filtered (sourceSet != null) OR the
        // tensor is one of this tape's intermediates. Leaves with no
        // source filter keep their .Grad — that's the optimizer-step
        // BC contract.
        if (sourceSet is not null || ownedByThisTape)
        {
            t.Grad = null;
        }
    }

    private static void TopologicalSort(GradNode<T> node, HashSet<GradNode<T>> visited, List<GradNode<T>> result)
    {
        if (!visited.Add(node)) return;

        // Visit children first (inputs)
        if (node.Input0?.GradFn is not null) TopologicalSort(node.Input0.GradFn, visited, result);
        if (node.Input1?.GradFn is not null) TopologicalSort(node.Input1.GradFn, visited, result);
        if (node.Input2?.GradFn is not null) TopologicalSort(node.Input2.GradFn, visited, result);
        if (node.InputsOverflow is not null)
            foreach (var inp in node.InputsOverflow)
                if (inp.GradFn is not null) TopologicalSort(inp.GradFn, visited, result);

        // Add after children (reverse post-order)
        result.Add(node);
    }

    /// <summary>
    /// Clears all recorded entries from the tape without disposing it.
    /// </summary>
    /// <summary>
    /// Marks a recorded output whose backward produces gradients for leaves it did not record as inputs (an unfiltered
    /// gradient checkpoint differentiates every leaf its recomputed forward touches). Requested-source pruning follows
    /// recorded inputs only, so it always keeps such an entry.
    /// </summary>
    internal void MarkOpaqueOutput(Tensor<T> output)
    {
        (_opaqueOutputs ??= new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance)).Add(output);
    }

    private HashSet<Tensor<T>>? _opaqueOutputs;
    private long _recordingEpoch;
    internal long RecordingEpoch => _recordingEpoch;

    public void Reset()
    {
        if (_disposed)
        {
            throw new ObjectDisposedException(nameof(GradientTape<T>));
        }
        if (_parent is null && _snapshotEngine is not null)
        {
            _snapshotEngine.ResumeActivationEviction();
            try
            {
                _snapshotEngine.EvictActivationsCreatedAfter(_activationSnapshot, _keptKeys,
                    Engines.ActivationReleaseMode.Release);
                if (_keptKeys is not null)
                {
                    _snapshotEngine.DetachToTensorLifetime(_keptKeys);
                    _keptKeys.Clear();
                }
                _snapshotEngine.ReclaimDetachedResultsOverBudget();
            }
            finally
            {
                _snapshotEngine.SuspendActivationEviction();
            }
        }
        ReleaseSavedStatePins(_entries.Count, releaseOwnedDeviceState: true);
        _entries.Reset();
        _recordingEpoch++;
        RetainedOutputCapture<T>.DiscardEagerRecording(this);
        _opaqueOutputs = null;
        // Cached relevance/leaf sets key on the entry count, which a re-recording after Reset can reach again
        // with different entries; they describe the dropped graph.
        ClearGradientCaches();
        // The cached backward chain addresses the entries just dropped.
        _cachedDelegateChain?.Clear();
        _cachedDelegateChain = null;
        // A fresh graph: the one whose intermediates were freed at their last use is gone with the entries.
        _freedDeviceActivationsAtLastUse = false;
        // The next recording decides its own device: a persistent tape reused across steps must not keep the engine
        // the previous step's data resolved to.
        _sawGpuResidentData = false;
        _dataBackend = null;
        if (!_engineExplicitlyBound) _engine = _defaultEngine;
    }

    /// <summary>
    /// Gets or sets whether anomaly detection is enabled.
    /// When true, each backward function's output is checked for NaN/Inf.
    /// </summary>
    public bool DetectAnomaly { get; set; }

    /// <summary>
    /// When true, logs per-backward-function timing to Console for performance profiling.
    /// </summary>
    public bool ProfileBackward { get; set; }

    /// <summary>
    /// Tensor-specific backward hooks. When a tensor's gradient is computed during backward,
    /// all registered hooks for that tensor are called with the gradient.
    /// Like PyTorch's tensor.register_hook().
    /// </summary>
    private readonly Dictionary<Tensor<T>, List<Func<Tensor<T>, Tensor<T>>>>? _hooks;

    /// <summary>
    /// Set of tensors that should retain their gradients even if they are non-leaf tensors.
    /// Like PyTorch's tensor.retain_grad().
    /// </summary>
    private readonly HashSet<Tensor<T>>? _retainGrad;

    /// <summary>
    /// Hooks keyed by op name — fired during backward for every tape
    /// entry whose OperationName matches. Lazily allocated on first
    /// RegisterNodeHook call so tapes that don't use node hooks pay
    /// nothing.
    /// </summary>
    private Dictionary<string, List<Func<Tensor<T>, Tensor<T>>>>? _nodeHooks;

    /// <summary>
    /// Predicate-based node hooks. Each (match, hook) pair fires for
    /// every entry where match returns true. Linear scan during
    /// backward — keep predicates cheap.
    /// </summary>
    private List<(Func<TapeEntry<T>, bool> Match, Func<Tensor<T>, Tensor<T>> Hook)>? _nodePredicateHooks;

    /// <summary>
    /// Registers a hook on a tensor that will be called with its gradient during backward.
    /// The hook can modify the gradient by returning a new tensor.
    /// </summary>
    /// <param name="tensor">The tensor to hook.</param>
    /// <param name="hook">Function receiving gradient, returning (possibly modified) gradient.</param>
    /// <summary>
    /// Registers <paramref name="hook"/> to run once <paramref name="tensor"/>'s gradient for a backward is complete
    /// (torch <c>Tensor.register_post_accumulate_grad_hook</c>), as <c>(tensor, gradient)</c>: after
    /// <see cref="ComputeGradients(Tensor{T}, IReadOnlyList{Tensor{T}}?, bool)"/> has accumulated every contribution,
    /// or the moment <see cref="ComputeGradientsStreaming"/> emits it. The usual use is an optimizer step fused into
    /// the backward. Disposing the returned handle removes the hook. Independent of
    /// <see cref="GradientTapeOptions.EnableHooks"/>, since it never alters a gradient.
    /// </summary>
    public IDisposable RegisterPostAccumulateGradHook(Tensor<T> tensor, Action<Tensor<T>, Tensor<T>> hook)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(GradientTape<T>));
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        if (hook is null) throw new ArgumentNullException(nameof(hook));
        _postAccumulateHooks ??= new Dictionary<Tensor<T>, List<Action<Tensor<T>, Tensor<T>>>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        if (!_postAccumulateHooks.TryGetValue(tensor, out var list))
        {
            list = new List<Action<Tensor<T>, Tensor<T>>>();
            _postAccumulateHooks[tensor] = list;
        }
        list.Add(hook);
        return new PostAccumulateHookHandle(list, hook);
    }

    private Dictionary<Tensor<T>, List<Action<Tensor<T>, Tensor<T>>>>? _postAccumulateHooks;

    /// <summary>
    /// Moves <paramref name="target"/>'s autograd history to a snapshot of its current value, before an in-place
    /// write, and returns the snapshot.
    /// </summary>
    /// <remarks>
    /// <para>Gradients are keyed by tensor object and the graph walk follows <c>GradFn</c>, so a tensor overwritten in
    /// place would otherwise be both the output of its producer and of the in-place op: the producer would read the
    /// gradient of the NEW value (the graph walk never even reached it once the in-place op took over
    /// <c>GradFn</c>). Here the snapshot takes the producer's node and the target's place in every entry recorded
    /// since that producer (as output or input, with its version), so the old value keeps its history and its
    /// consumers' gradients, and the caller records the write as old -> target. Unlike torch, consumers of the old
    /// value still differentiate correctly instead of failing a version check: they now read the snapshot.</para>
    /// <para>The scan runs from the newest entry back to the target's producer (every consumer of the old value was
    /// recorded after it), so its cost is the ops since the producer, not the tape length.</para>
    /// </remarks>
    internal Tensor<T> RebaseForInPlace(Tensor<T> target, DirectGpuTensorEngine? snapshotEngine)
    {
        if (target is null) throw new ArgumentNullException(nameof(target));
        // Keep the pre-write value in independent device storage when the executing engine owns it.
        // Other storage and custom tensor implementations retain their normal Clone semantics. Not under an outer
        // tape: its entries are repointed to the snapshot below, but this tape's backward cannot see them, so its
        // last-use release could free a device-only snapshot the outer backward still reads.
        var old = snapshotEngine is not null && _parent is null
            && target.GetType() == typeof(Tensor<T>) && !target.IsSparse && !target.IsView
            && !Compilation.GraphMode.IsActive && target._gpuBackend is { } owner && ReferenceEquals(owner, snapshotEngine.PlacementBackend)
            ? snapshotEngine.TryCloneOwnedOnDevice(target)
            : null;
        if (old is null)
            old = target.Clone();
        else
            old.Layout = target.Layout;
        // The target stays the caller's: a release of recorded outputs at tape end must not free it.
        (_inPlaceTargets ??= new System.Runtime.CompilerServices.ConditionalWeakTable<Tensor<T>, object>())
            .GetValue(target, _ => InPlaceTargetMark);
        var node = target.GradFn;
        old.GradFn = node;
        if (node is not null && ReferenceEquals(node.Output, target)) node.Output = old;
        target.GradFn = null;
        old._pinnedByTape = target._pinnedByTape;
        // Every ACTIVE tape, innermost out: an outer tape still recording around this one can hold the old value's
        // consumers (and its producer), and repointing only the current tape left those reading the overwritten tensor.
        for (var tape = this; tape is not null; tape = tape._parent)
            if (tape.RepointToSnapshot(target, old, node)) break;
        return old;
    }

    // Repoints this tape's entries from target to its snapshot, newest first; true once it reached the producer (every
    // consumer of the old value was recorded after it, here or in an inner tape).
    private bool RepointToSnapshot(Tensor<T> target, Tensor<T> old, GradNode<T>? node)
    {
        for (int i = _entries.Count - 1; i >= 0; i--)
        {
            ref var e = ref _entries[i];
            if (e.Output is null) continue;
            bool producer = ReferenceEquals(e.Output, target);
            if (producer)
            {
                e.Output = old;
                // The opaque mark belongs to the producer's entry, which now outputs the snapshot. The mark on target
                // stays for any other holder; the added mark changes no entry count, so drop the cached relevance.
                if (_opaqueOutputs is not null && _opaqueOutputs.Contains(target))
                {
                    _opaqueOutputs.Add(old);
                    _cachedGradientRelevance = null;
                    _cachedGradientRelevanceLoss = null;
                    _cachedGradientRelevanceSources = null;
                    _cachedGradientRelevanceEntryCount = -1;
                }
            }
            if (ReferenceEquals(e.Input0, target)) { e.Input0 = old; e.Version0 = old.Version; }
            if (ReferenceEquals(e.Input1, target)) { e.Input1 = old; e.Version1 = old.Version; }
            if (ReferenceEquals(e.Input2, target)) { e.Input2 = old; e.Version2 = old.Version; }
            if (e.InputsOverflow is { } overflow)
                for (int k = 0; k < overflow.Length; k++)
                    if (ReferenceEquals(overflow[k], target))
                    {
                        overflow[k] = old;
                        if (e.InputVersionsOverflow is { } versions && k < versions.Length) versions[k] = old.Version;
                    }
            // A backward may keep the value in its saved state instead of (or as well as) its inputs.
            if (e.SavedState is { } saved)
            {
                for (int k = 0; k < saved.Length; k++)
                {
                    if (ReferenceEquals(saved[k], target)) saved[k] = old;
                    else if (saved[k] is CpuEngine.ReadoutMutationGuard<T> guard) guard.Rebase(target, old);
                }
            }
            if (e.Output.GradFn is { } consumer && !ReferenceEquals(consumer, node))
            {
                RepointNodeInputs(consumer, target, old);
                if (consumer.SavedState is { } nodeSaved && !ReferenceEquals(nodeSaved, e.SavedState))
                {
                    for (int k = 0; k < nodeSaved.Length; k++)
                    {
                        if (ReferenceEquals(nodeSaved[k], target)) nodeSaved[k] = old;
                        else if (nodeSaved[k] is CpuEngine.ReadoutMutationGuard<T> guard) guard.Rebase(target, old);
                    }
                }
            }
            if (producer) return true;
        }
        return false;
    }

    private static void RepointNodeInputs(GradNode<T> n, Tensor<T> from, Tensor<T> to)
    {
        if (ReferenceEquals(n.Input0, from)) n.Input0 = to;
        if (ReferenceEquals(n.Input1, from)) n.Input1 = to;
        if (ReferenceEquals(n.Input2, from)) n.Input2 = to;
        if (n.InputsOverflow is { } overflow)
            for (int k = 0; k < overflow.Length; k++)
                if (ReferenceEquals(overflow[k], from)) overflow[k] = to;
    }

    private sealed class PostAccumulateHookHandle : IDisposable
    {
        private List<Action<Tensor<T>, Tensor<T>>>? _list;
        private readonly Action<Tensor<T>, Tensor<T>> _hook;
        internal PostAccumulateHookHandle(List<Action<Tensor<T>, Tensor<T>>> list, Action<Tensor<T>, Tensor<T>> hook) { _list = list; _hook = hook; }
        public void Dispose() { _list?.Remove(_hook); _list = null; }
    }

    private void FirePostAccumulateHooks(Tensor<T> tensor, Tensor<T> gradient)
    {
        if (_postAccumulateHooks is null || !_postAccumulateHooks.TryGetValue(tensor, out var list) || list.Count == 0) return;
        foreach (var hook in list.ToArray()) hook(tensor, gradient);
    }

    public void RegisterHook(Tensor<T> tensor, Func<Tensor<T>, Tensor<T>> hook)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(GradientTape<T>));
        var hooks = _hooks ?? throw new InvalidOperationException(
            "Hooks require GradientTapeOptions with EnableHooks=true");
        if (!hooks.TryGetValue(tensor, out var list))
        {
            list = new List<Func<Tensor<T>, Tensor<T>>>();
            hooks[tensor] = list;
        }
        list.Add(hook);
    }

    /// <summary>
    /// Registers a hook against a graph node identified by the
    /// recorded operation name. Fires during backward for every tape
    /// entry whose <see cref="TapeEntry{T}.OperationName"/> matches
    /// <paramref name="opName"/>, with the gradient flowing into that
    /// entry's output. Matches the spirit of
    /// <c>torch.autograd.graph.Node.register_hook</c> and survives
    /// fusion better than tensor-keyed hooks because the user
    /// registers against the op identity, not a specific
    /// <see cref="Tensor{T}"/> reference that may be eliminated by
    /// graph rewrites.
    /// </summary>
    /// <param name="opName">The operation name to match (case
    /// sensitive) — typically the value passed to
    /// <see cref="DifferentiableOps.RecordIfActive"/>.</param>
    /// <param name="hook">Function receiving the gradient flowing
    /// into the node's output, returning a (possibly modified) one.</param>
    /// <exception cref="ObjectDisposedException">Tape was disposed.</exception>
    /// <exception cref="InvalidOperationException">Hooks are not
    /// enabled on the tape options.</exception>
    /// <exception cref="ArgumentNullException">Either argument is null.</exception>
    public void RegisterNodeHook(string opName, Func<Tensor<T>, Tensor<T>> hook)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(GradientTape<T>));
        if (opName is null) throw new ArgumentNullException(nameof(opName));
        if (hook is null) throw new ArgumentNullException(nameof(hook));
        if (_hooks is null) throw new InvalidOperationException(
            "Hooks require GradientTapeOptions with EnableHooks=true");
        _nodeHooks ??= new Dictionary<string, List<Func<Tensor<T>, Tensor<T>>>>(StringComparer.Ordinal);
        if (!_nodeHooks.TryGetValue(opName, out var list))
        {
            list = new List<Func<Tensor<T>, Tensor<T>>>();
            _nodeHooks[opName] = list;
        }
        list.Add(hook);
    }

    /// <summary>
    /// Predicate-based variant of <see cref="RegisterNodeHook(string, Func{Tensor{T}, Tensor{T}})"/>.
    /// Fires for every entry where <paramref name="match"/> returns
    /// <c>true</c>. Lets callers attach to fused replacements whose
    /// op name they don't know up front (e.g. "any entry whose
    /// inputs include this Linear weight").
    /// </summary>
    public void RegisterNodeHook(
        Func<TapeEntry<T>, bool> match,
        Func<Tensor<T>, Tensor<T>> hook)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(GradientTape<T>));
        if (match is null) throw new ArgumentNullException(nameof(match));
        if (hook is null) throw new ArgumentNullException(nameof(hook));
        if (_hooks is null) throw new InvalidOperationException(
            "Hooks require GradientTapeOptions with EnableHooks=true");
        _nodePredicateHooks ??= new List<(Func<TapeEntry<T>, bool>, Func<Tensor<T>, Tensor<T>>)>();
        _nodePredicateHooks.Add((match, hook));
    }

    /// <summary>
    /// Keeps <paramref name="tensor"/> readable after this tape ends.
    /// </summary>
    /// <remarks>
    /// On a GPU engine a tape frees the device memory of the step's intermediates when it is disposed, and after
    /// their last backward use, without copying them to the host (as PyTorch frees an unreferenced CUDA tensor).
    /// Reading such a tensor afterwards throws. Call this for an intermediate you need after the step (a metric,
    /// a prediction to log, state carried to the next step). Inputs, parameters, the loss and gradients are not
    /// affected: only tensors the step itself produced on the device are released.
    /// </remarks>
    public void Retain(Tensor<T> tensor)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(GradientTape<T>));
        if (tensor is null) throw new ArgumentNullException(nameof(tensor));
        KeepAfterTape(tensor);
    }

    /// <summary>Hands a named output to a consumer that outlives both this tape and its caller's arena.</summary>
    internal void RetainOutputForCaller(Tensor<T> tensor)
    {
        Retain(tensor);
        HoldOverStepBoundary(tensor);
        Helpers.TensorArena.TransferOutputOwnership(tensor);
    }

    /// <summary>
    /// Marks a tensor to retain its gradient after backward, even if it's a non-leaf tensor.
    /// Like PyTorch's tensor.retain_grad().
    /// </summary>
    public void RetainGrad(Tensor<T> tensor)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(GradientTape<T>));
        var retain = _retainGrad ?? throw new InvalidOperationException(
            "RetainGrad requires GradientTapeOptions with EnableHooks=true");
        retain.Add(tensor);
    }

    /// <summary>
    /// Compiles the backward graph for repeated execution on persistent tapes.
    /// Dead node elimination removes entries not reachable from the loss tensor.
    /// </summary>
    /// <param name="loss">The loss tensor to differentiate.</param>
    /// <param name="sources">Optional tensors to compute gradients for.</param>
    /// <returns>A compiled backward graph that can be executed multiple times efficiently.</returns>
    public CompiledBackwardGraph<T> CompileBackward(Tensor<T> loss, Tensor<T>[]? sources = null)
    {
        if (_disposed) throw new ObjectDisposedException(nameof(GradientTape<T>));
        if (!_options.Persistent)
            throw new InvalidOperationException("CompileBackward requires a persistent tape.");
        if (_entries.Count == 0)
            throw new InvalidOperationException("Cannot compile: the tape has no recorded operations.");
        if (loss.Length != 1)
            throw new ArgumentException($"CompileBackward requires a scalar loss tensor (length 1), got length {loss.Length}.", nameof(loss));

        // A caller that compiles directly never goes through ComputeGradients, so without this the
        // compiled graph captures the constructor default instead of the data-derived engine.
        ResolveEngineFromData();
        return new CompiledBackwardGraph<T>(
            _entries, loss, sources, _engine, _retainGrad, _options.GradientAccumulationPrecision);
    }

    /// <summary>
    /// Computes gradients and applies them in a single pass.
    /// Avoids the overhead of building a gradient dictionary then iterating it.
    /// </summary>
    /// <param name="loss">The loss tensor.</param>
    /// <param name="parameters">Parameter tensors to update.</param>
    /// <param name="learningRate">SGD learning rate.</param>
    public void GradientAndUpdate(Tensor<T> loss, Tensor<T>[] parameters, T learningRate)
    {
        var grads = ComputeGradients(loss, sources: parameters);
        var numOps = Helpers.MathHelper.GetNumericOperations<T>();

        foreach (var param in parameters)
        {
            if (grads.TryGetValue(param, out var grad))
            {
                if (param.Length != grad.Length)
                    throw new InvalidOperationException(
                        $"Gradient length ({grad.Length}) does not match parameter length ({param.Length}). " +
                        "This indicates a shape mismatch in the backward pass.");
                // In-place SGD: param -= lr * grad
                for (int i = 0; i < param.Length; i++)
                    param[i] = numOps.Subtract(param[i], numOps.Multiply(learningRate, grad[i]));
            }
        }

        // Note: ComputeGradients() already handles auto-compilation recording
        // (RecordStep + TryCompileBackward) — no need to duplicate here.
    }

    /// <summary>
    /// Finalizer backstop for the process-wide
    /// <see cref="DifferentiableOps._anyTapeActive"/> counter, which the ctor
    /// increments and only <see cref="Dispose"/> decrements. A stuck-positive
    /// count forces every op on every thread down the tape-recording slow path
    /// and can flip tape-gated dispatch (e.g. the BlasManaged GEMM packed path
    /// keys on <see cref="Current"/> being null), so we decrement the global on
    /// GC. Only the Interlocked global is touched: the ThreadStatic
    /// <c>_current</c> / <c>_threadTapeDepth</c> belong to the originating thread
    /// and must never be poked from the finalizer thread.
    ///
    /// <para><b>Scope of this backstop.</b> A tape is only eligible for GC (and
    /// hence finalization) once nothing roots it — and an undisposed tape stays
    /// rooted by this thread's <c>[ThreadStatic] _current</c> slot until that
    /// thread either clears <c>_current</c> or exits. So this finalizer heals
    /// the realistic production leak: an undisposed tape on a <i>transient</i>
    /// worker/request thread, whose TLS is released when the thread ends,
    /// letting the tape collect and the global count self-correct. It does
    /// <i>not</i> rescue an undisposed tape pinned by a <i>long-lived</i>
    /// thread's <c>_current</c> — there the global stays elevated until that
    /// thread is reused (each <see cref="GradientTape{T}"/> ctor overwrites
    /// <c>_current</c> with the new tape) or exits. The real fix for that case
    /// is disposal: always wrap tape usage in <c>using</c>/try-finally. In the
    /// test harness, <c>TapeIsolationGuard</c> clears <c>_current</c> after every
    /// test, which both unroots any leaked tape (so this finalizer can run) and
    /// prevents same-thread cross-test contamination.</para>
    /// </summary>
    ~GradientTape()
    {
        // A constructor can reject invalid typed options before this instance registers in the
        // process-wide counter. Finalizable objects whose constructor throws are still finalized;
        // decrementing for an instance that never incremented corrupts the gate for unrelated
        // live tapes and makes their operations silently skip recording.
        if (!_disposed && _lifecycleCounterRegistered)
            System.Threading.Interlocked.Decrement(ref DifferentiableOps._anyTapeActive);
    }

    /// <summary>
    /// Disposes the tape and restores the parent tape (if any) as the current tape.
    /// </summary>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        GC.SuppressFinalize(this);
        // Restore the previous ReplayMode instead of hard-resetting.
        // This is critical for nested tapes: an inner tape disposing must not
        // clear replay suppression that an outer tape still needs.
        Compilation.AutoTrainingCompiler.ReplayMode = _savedReplayMode;
        if (_lifecycleCounterRegistered)
        {
            System.Threading.Interlocked.Decrement(ref DifferentiableOps._anyTapeActive);
            _lifecycleCounterRegistered = false;
        }
        DifferentiableOps._threadTapeDepth--;
        SetCurrentTape(_parent);
        // The step boundary for recycled streaming restore arrays (#2322): once no tape is active anywhere, no
        // closure recorded on one can still read an array a dropped weight released, so the parked ones may be reused.
        if (_parent is null && !DifferentiableOps.AnyTapeActive())
            LinearAlgebra.StreamingRestoreBuffers.ReleaseParked();
        // AiDotNet#1340: explicitly clear the cached delegate chain's
        // per-step references (Output / Inputs / SavedState / Backward)
        // BEFORE nulling the chain pointer. Without this, if any external
        // reference path retains the chain instance (finalizer ordering,
        // async continuations, BackwardScratch pool entries), the
        // `_steps[]` array continues to pin 30+ tensor references per
        // backward step — measured at ~79 KB/call retention on a 164k-param
        // Transformer L=2 chain, projecting to ~3.8 GB at 50k Train calls.
        // The Clear() walk zeros each BackwardStep<T> in-place; the chain
        // becomes safe-to-not-execute (no-op) once cleared.
        _cachedDelegateChain?.Clear();
        _cachedDelegateChain = null;
        if (_nonLeafGradients is { } nonLeafGradients && _engine.TryGet<DirectGpuTensorEngine>(out var nonLeafEngine))
        {
            _nonLeafGradients = null;
            foreach (var gradient in nonLeafGradients)
            {
                // Retain(gradient) after backward keeps it readable, as it does any tensor: spare it here, and hold it out
                // of the arena's reuse like the other results handed to the caller.
                var array = gradient.GetBackingArrayForCacheLookupUnsafe();
                if (Helpers.HostSync.IsRetained(gradient.DataVector) || (array is not null && Helpers.HostSync.IsRetained(array)))
                {
                    HoldOverStepBoundary(gradient);
                    continue;
                }
                nonLeafEngine.ReleaseDeadDeviceStorage(gradient, afterQueuedWork: true);
            }
        }

        // Issue #283 fix: invalidate ONLY this tape's forward-recorded
        // outputs from the GPU activation cache BEFORE resetting the
        // entries (reset zeros Output refs, leaving nothing to walk).
        // The cache is designed for inference-side layer chaining, but
        // during TRAINING each forward op registers a deferred-download
        // materializer keyed on its result array. Those registrations
        // strong-ref the result arrays — and once user code holds an
        // intermediate externally (the layer-cache pattern: AiDotNet's
        // MultiHeadAttentionLayer _lastQueryInput etc.), the array →
        // cache-entry → GPU-buffer chain pins ~16-32 KB per cached
        // activation for the rest of the process. Measured 547 KB/call
        // retention on the 4L Transformer NullSources probe; this fix
        // drops it to 0 B/call.
        //
        // Why per-tape-entry instead of ClearActivationCache: a tape's
        // forward might run AFTER a separate inference-chain that
        // populated the cache with entries the outer scope still wants
        // (e.g. cached weights/biases the next inference reuses).
        // Wholesale clearing breaks ~64 unrelated test scenarios that
        // share the cache across tape boundaries. Walking _entries
        // touches only the recorded outputs of THIS tape — exactly
        // what's at risk of being pinned across our Dispose.
        //
        // Only the OUTERMOST tape invalidates — nested tapes
        // (Hvp/Hessian) must not clear their parent's pending
        // materializers mid-backward. Detect outermost via
        // _parent == null.
        //
        // 2026-06-05: this used to walk _entries and invalidate only each recorded
        // op's `entry.Output`. That was INCOMPLETE — activations cached under keys
        // that were never a recorded tape Output (e.g. the [B,H,ctx,ctx] attention
        // scores re-uploaded during backward) leaked: gcroot traced 36GB+ of live
        // float[] back to DirectGpuTensorEngine._activationCache surviving across
        // training steps. The deterministic fix releases EVERY activation this
        // forward+backward produced (timestamp > the snapshot captured at ctor),
        // which is a strict superset of the old per-Output walk and bounds memory
        // to ~one step. Entries created before the tape are preserved, so the
        // cross-tape inference-reuse scenarios the old walk protected still hold.
        // Pair against the constructor-captured engine, independently of the dispatch engine.
        // ResolveEngineFromData may intentionally redirect a CPU-resident tape's backward to
        // CpuFallbackEngine, but that must not strand the suspend taken from _snapshotEngine.
        //
        // This used to require ReferenceEquals(_snapshotEngine, _engine), which was ALREADY latently
        // wrong before ResolveEngineFromData existed: the ctor suspends UNCONDITIONALLY, so any tape
        // whose dispatch engine later differed — a BindEngineIfUnset rebind just as much as a CPU
        // redirect — skipped the resume and left the suspend depth permanently raised, disabling
        // byte-cap eviction on that GPU engine for the rest of the process. One leak per tape, silent.
        //
        // Evicting is still right when the backward dispatched to CPU: the activations created after
        // the snapshot are this step's GPU intermediates either way, so they are garbage once the tape
        // ends.
        if (_parent is null && _snapshotEngine is not null)
        {
            // Pair the SuspendActivationEviction taken in the ctor BEFORE the
            // deterministic eviction below. ResumeActivationEviction first so
            // EvictActivationsCreatedAfter (which respects the suspend flag)
            // actually runs — otherwise the step's activations would linger
            // until the next non-suspended insert and the steady-state memory
            // bound (~one step) would not hold for back-to-back tape scopes.
            _snapshotEngine.ResumeActivationEviction();
            // PyTorch-style release: the step's intermediates are dead once the tape ends, so their device memory is
            // freed WITHOUT a host copy (materializing every intermediate used to move ~2.4 GB device-to-host per
            // step on a 26.8M-parameter LM). Reading one afterwards throws a clear error; Retain(tensor) keeps one.
            _snapshotEngine.EvictActivationsCreatedAfter(_activationSnapshot, _keptKeys,
                Engines.ActivationReleaseMode.Release);
            // What the caller keeps (loss, gradients, retained tensors) now lives as long as its tensor; earlier
            // steps' kept results that are no longer referenced are reclaimed once they add up (see the engine).
            if (_keptKeys is not null) _snapshotEngine.DetachToTensorLifetime(_keptKeys);
            _snapshotEngine.ReclaimDetachedResultsOverBudget();
        }
        // A tape may be disposed before backward, or after a cleanup path that
        // visited only reachable nodes. Release any entry-owned saved-state pins
        // before the arena drops those references; already-cleaned entries no-op.
        ReleaseSavedStatePins(_entries.Count, releaseOwnedDeviceState: true);

        // Return arena to thread-local cache for reuse by next GradientTape
        _entries.Reset();
        _recordingEpoch++;
        RetainedOutputCapture<T>.DiscardEagerRecording(this);
        _cachedArena = _entries;
        // A persistent tape's gradient caches hold this step's recorded outputs (and through them their device
        // buffers); a disposed tape that its owner keeps referencing must not pin them past the step boundary.
        ClearGradientCaches();

        // Transparent per-step TensorArena recycling (AiDotNet #1804). When the
        // OUTERMOST tape on this thread disposes, one training/compute step has
        // completed — rewind the active TensorArena's scratch cursors so the
        // next step reuses those backing arrays instead of GC-allocating fresh
        // (this is the PyTorch caching-allocator parity that closes the ~25%
        // per-op allocation gap on deep-model training). Any code that runs one
        // GradientTape per step inside a TensorArena scope (e.g. the model
        // training bases) gets zero-alloc training after warmup with NO
        // per-model wiring. Guarded to the top-level tape (_parent is null) so
        // nested / higher-order (Hvp/Hessian) tapes never reset mid-step.
        // No-op when no arena is active (inference, non-arena callers).
        // Contract: the optimizer step must run within the tape's scope so the
        // gradient tensors (arena-backed) are consumed before this reset — the
        // standard one-tape-per-step loop satisfies this; model weights and
        // optimizer moments are plain-heap Tensors and are unaffected.
        //
        // GLOBAL tape-owned arena: if THIS tape created the arena (no arena was
        // active at ctor and this is a top-level tape), Dispose it — that pools its
        // large backing buffers to the cross-arena persistent pool and restores the
        // previous arena, so the NEXT top-level tape reuses them (zero-alloc after
        // warmup). Otherwise, if this is the top-level tape over an externally-owned
        // long-lived arena, Reset() it per step (the pre-existing #1804 behaviour).
        // The gradients and loss handed to the caller are arena memory; the step boundary must not hand them out
        // again while the caller still uses them (an optimizer step or weight clip after this scope, issue #1031).
        var handedToCaller = _options.ReleaseResultsAtDispose ? null : _handedToCaller;
        _handedToCaller = null;
        _activationLogArena?.TakeForwardActivationLog();
        _activationLogArena = null;
        if (_ownsArena)
        {
            _ownedArena?.DisposeKeeping(handedToCaller);
        }
        else if (_parent is null && !_options.SuppressArenaScope
            && Helpers.TensorArena.Current is { OwnedByTape: false } externalArena)
        {
            // #734: a transient INNER tape (the GradientCheckpointing recompute tape) is
            // created mid-backward when the outer tape has nulled the thread-current tape,
            // so it also sees _parent == null. It must NOT Reset() the arena here — that
            // rewinds the OUTER tape's arena ring cursors mid-backward and the outer walk
            // then reuses buffers still holding live gradients, corrupting them. Inner tapes
            // set SuppressArenaScope so only the genuine step-boundary tape resets per step.
            // Likewise, a tape of another element type (e.g. GradientTape<double> nested inside
            // GradientTape<float>) sees _parent == null and _ownsArena == false; never reset an
            // arena owned by an enclosing tape (OwnedByTape == true).
            externalArena.ResetKeeping(handedToCaller);
        }
        // Run the step-boundary device collection AFTER _entries.Reset(), saved-state unpinning, and arena disposal
        // have dropped every reference to this step's dead intermediates (running earlier promoted live _entries
        // tensors out of gen-0 instead of reclaiming them). Not for a SuppressArenaScope tape (the GradientCheckpointing
        // recompute tape): it is disposed mid-backward of the outer step, where a blocking collection would stall it.
        if (_parent is null && !_options.SuppressArenaScope)
        {
            Engines.DirectGpu.DeviceMemoryReclaim.CollectIfDueAtStepBoundary();
        }
        if (_beganTrainingStep) Engines.DirectGpu.TrainingStep.End();
    }

    private readonly bool _beganTrainingStep;

    // ──────────────────────────────────────────────────────────────
    // NoGradScope: suppress tape recording during inference
    // ──────────────────────────────────────────────────────────────

    /// <summary>
    /// Suppresses gradient tape recording within its scope.
    /// Like PyTorch's torch.no_grad() — zero overhead for inference.
    /// </summary>
    /// <example>
    /// using (GradientTape&lt;float&gt;.NoGrad())
    /// {
    ///     var output = engine.TensorMatMul(x, w); // NOT recorded
    /// }
    /// </example>
    public static NoGradScope<T> NoGrad() => new();

    /// <summary>
    /// Enters an <see cref="InferenceModeScope{T}"/> — strictly stronger than
    /// <see cref="NoGrad"/>. Inference mode suppresses tape recording AND
    /// tells the engine that tensor version counters will not be consulted,
    /// so in-place ops that would normally be blocked by autograd's
    /// version-check invariant become legal. PyTorch distinguishes
    /// <c>no_grad</c> from <c>inference_mode</c> for the same reason.
    /// </summary>
    /// <example>
    /// using (GradientTape&lt;float&gt;.InferenceMode())
    /// {
    ///     var y = engine.TensorMatMul(x, w);     // NOT recorded
    ///     engine.TensorAddInPlace(y, bias);      // in-place allowed
    /// }
    /// </example>
    public static InferenceModeScope<T> InferenceMode() => new();
}

/// <summary>
/// Suppresses gradient tape recording. Operations performed while this scope
/// is active will not be recorded to any GradientTape, enabling zero-overhead inference.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
public sealed class NoGradScope<T> : IDisposable
{
    [ThreadStatic]
    private static int _suppressionCount;

    private bool _disposed;

    /// <summary>
    /// Gets whether tape recording is currently suppressed on this thread.
    /// Checked by DifferentiableOps.RecordIfActive.
    /// </summary>
    public static bool IsSuppressed => _suppressionCount > 0;

    /// <summary>
    /// Test-isolation hook: clears this thread's suppression count. A test that
    /// enters a <see cref="NoGradScope{T}"/> and never disposes it (exception
    /// path) otherwise leaves recording suppressed for every later test on the
    /// thread, silently zeroing their gradients. Not part of the public API.
    /// </summary>
    internal static void ResetForTests() => _suppressionCount = 0;

    /// <summary>
    /// Creates a new NoGradScope, incrementing the suppression counter.
    /// Supports nesting: multiple scopes can be active simultaneously.
    /// </summary>
    public NoGradScope()
    {
        _suppressionCount++;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _suppressionCount--;
    }

    /// <summary>
    /// Increments the suppression counter without allocating a scope.
    /// Used by <see cref="InferenceModeScope{T}"/> so entering inference
    /// mode also counts as entering no-grad (since inference mode is
    /// strictly stronger). Matched exactly once by
    /// <see cref="DecrementSuppressionCount"/>.
    /// </summary>
    internal static void IncrementSuppressionCount() => _suppressionCount++;

    /// <summary>
    /// Temporarily lifts no-grad suppression on this thread and returns the previous count for
    /// <see cref="RestoreSuppression"/>. Used where code that legitimately needs a tape runs inside a no-grad
    /// region: the optimizer update runs under <see cref="NoGradScope{T}"/> (its arithmetic must not be recorded),
    /// but a second-order / line-search optimizer re-evaluates the loss and gradients through
    /// <see cref="TapeStepContext{T}.Reevaluate"/>, which must record normally.
    /// </summary>
    internal static int SuspendSuppression()
    {
        int saved = _suppressionCount;
        _suppressionCount = 0;
        return saved;
    }

    /// <summary>Restores the count saved by <see cref="SuspendSuppression"/>.</summary>
    internal static void RestoreSuppression(int saved) => _suppressionCount = saved;

    /// <summary>
    /// Pair to <see cref="IncrementSuppressionCount"/>. Must not be
    /// called without a matching increment or the counter will go
    /// negative and <see cref="IsSuppressed"/> will report the wrong
    /// value.
    /// </summary>
    internal static void DecrementSuppressionCount() => _suppressionCount--;
}

/// <summary>
/// Strictly stronger than <see cref="NoGradScope{T}"/>: suppresses tape
/// recording AND marks that tensor version counters will not be consulted
/// while the scope is active, so in-place ops are legal. Matches PyTorch's
/// <c>torch.inference_mode()</c>.
/// </summary>
/// <remarks>
/// <para><b>Relationship to <see cref="NoGradScope{T}"/>:</b></para>
/// <para>
/// An active inference mode scope counts as "no-grad suppression" for
/// <see cref="DifferentiableOps.IsRecording{T}"/> so the hot path fast-exits
/// identically. On top of that, <see cref="IsActive"/> lets engine code
/// (or in-place op implementations) skip the version-counter bump that
/// would otherwise fire for tensor mutation, which is the feature that
/// unlocks in-place arithmetic on inference inputs.
/// </para>
/// <para><b>Nesting:</b> multiple scopes may be open simultaneously;
/// the deepest scope wins and all enclosing scopes remain effective.</para>
/// <para><b>Thread-local:</b> the flag is <see cref="ThreadStaticAttribute"/>
/// so one thread entering inference mode does not affect other threads.</para>
/// </remarks>
/// <typeparam name="T">The numeric type the tape is generic over.</typeparam>
public sealed class InferenceModeScope<T> : IDisposable
{
    [ThreadStatic]
    private static int _activeCount;

    private bool _disposed;

    /// <summary>
    /// Gets whether an inference-mode scope is active on this thread.
    /// Checked by in-place op implementations to skip version-counter
    /// bumping and any related autograd bookkeeping.
    /// </summary>
    public static bool IsActive => _activeCount > 0;

    /// <summary>
    /// Test-isolation hook: clears this thread's inference-scope count. A test
    /// that enters an <see cref="InferenceModeScope{T}"/> and never disposes it
    /// (exception path) otherwise leaves in-place mutation legal and recording
    /// suppressed for every later test on the thread. Not part of the public API.
    /// </summary>
    internal static void ResetForTests() => _activeCount = 0;

    /// <summary>
    /// Creates a new scope. Increments three counters: the NoGrad
    /// suppression counter (InferenceMode is strictly stronger so
    /// <see cref="NoGradScope{T}.IsSuppressed"/> reports true while
    /// active), the typed inference-mode counter (so
    /// <see cref="IsActive"/> reports true), and the type-erased
    /// counter consulted by non-generic <see cref="LinearAlgebra.TensorBase"/>
    /// in-place mutators that don't know <typeparamref name="T"/> at
    /// the call site.
    /// </summary>
    public InferenceModeScope()
    {
        NoGradScope<T>.IncrementSuppressionCount();
        _activeCount++;
        InferenceModeFlag.Enter();
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _activeCount--;
        InferenceModeFlag.Exit();
        NoGradScope<T>.DecrementSuppressionCount();
        // Leaving the outermost inference scope ends an inference call, as disposing the outermost tape ends a training
        // step: its intermediates are dead, so run the young collection a GPU backend asked for here, while they are
        // still young, instead of inside a later call's allocation (#1432: one blocking collection per ResNet-50
        // predict). Not inside a tape: the step's own boundary runs it there.
        if (!InferenceModeFlag.IsActive && !Engines.DirectGpu.DeviceMemoryReclaim.TapeOpen())
            Engines.DirectGpu.DeviceMemoryReclaim.CollectIfDueAtStepBoundary();
    }
}

/// <summary>
/// Type-erased thread-local counter shared by every
/// <see cref="InferenceModeScope{T}"/>, regardless of <c>T</c>.
/// Read by non-generic in-place op implementations
/// (<see cref="LinearAlgebra.TensorBase.IncrementVersion"/>,
/// <see cref="TapeEntry{T}.ValidateInputVersions"/>) that need to
/// know whether <i>any</i> inference scope is active without
/// knowing the element type at the call site.
/// </summary>
/// <remarks>
/// Maintained as a sibling to <see cref="InferenceModeScope{T}"/>
/// rather than replacing the typed counter — typed callers can
/// still query the <c>T</c>-specific scope when they need to
/// distinguish (e.g. to apply a dtype-specific optimisation) and
/// the type-erased flag covers the cross-cutting in-place-mutation
/// hot path.
/// </remarks>
public static class InferenceModeFlag
{
    [ThreadStatic]
    private static int _activeCount;

    /// <summary>
    /// True when at least one <see cref="InferenceModeScope{T}"/> is
    /// active on the calling thread for any <c>T</c>. Read by
    /// in-place tensor mutation paths to skip version-counter bumps
    /// (mutation is legal under inference mode) and tape-entry
    /// version validation (no autograd recording took place, so
    /// nothing to validate).
    /// </summary>
    public static bool IsActive => _activeCount > 0;

    internal static void Enter() => _activeCount++;

    internal static void Exit() => _activeCount--;

    /// <summary>
    /// Test-isolation hook: clears the type-erased inference-mode count for
    /// this thread. Paired with <see cref="InferenceModeScope{T}.ResetForTests"/>
    /// so a leaked inference scope cannot contaminate later tests. Not public.
    /// </summary>
    internal static void ResetForTests() => _activeCount = 0;
}

/// <summary>
/// Typed reference equality comparer for gradient dictionaries.
/// Ensures tensor identity (not value equality) is used for gradient mapping.
/// </summary>
internal sealed class ReferenceEqualityComparer<TItem> : IEqualityComparer<TItem> where TItem : class
{
    public static readonly ReferenceEqualityComparer<TItem> Instance = new();

    private ReferenceEqualityComparer() { }

    public bool Equals(TItem? x, TItem? y) => ReferenceEquals(x, y);

    public int GetHashCode(TItem obj) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(obj);
}
