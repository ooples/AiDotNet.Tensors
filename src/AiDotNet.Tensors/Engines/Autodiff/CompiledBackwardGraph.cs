using System.Buffers;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Pre-compiled backward execution plan for persistent gradient tapes.
/// Caches the tape traversal order and reachability analysis to avoid
/// recomputing it on every backward pass.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
public sealed class CompiledBackwardGraph<T>
{
    /// <summary>
    /// Indices of tape entries that are reachable from the loss tensor,
    /// in reverse order (ready for backward traversal).
    /// </summary>
    private readonly int[] _reachableEntryIndices;

    /// <summary>
    /// The loss tensor this graph was compiled for. Nullable because
    /// long-lived holders of the plan (e.g. the thread-static
    /// <c>AutoTrainingState</c> cache) can call
    /// <see cref="ReleaseCompilationTimeLoss"/> to drop this reference once
    /// they're committed to always passing a current-step loss into
    /// <see cref="Execute(Tensor{T})"/>. Strong references here pin the
    /// compilation-time forward chain (loss.GradFn → upstream
    /// intermediates) for the whole plan lifetime, which (combined with
    /// tensor-arena pool reuse of <see cref="Tensor{T}"/> instances across
    /// training iterations) causes every later step's intermediates to
    /// appear leaked under <see cref="GradientTapeLeakTests"/> /
    /// Issue #283. Production replay always feeds in the current-step
    /// loss; this field exists only for the parameterless
    /// <see cref="Execute()"/> overload used by tests that call
    /// <c>tape.CompileBackward(loss)</c> + <c>compiled.Execute()</c>
    /// inline (where the original loss is still in caller scope).
    /// </summary>
    private Tensor<T>? _loss;

    /// <summary>
    /// Optional source filter — if non-null, only these tensors get gradients.
    /// </summary>
    private readonly Tensor<T>[]? _sources;

    /// <summary>
    /// Precomputed reference-equality set of <see cref="_sources"/> so Execute
    /// does not rebuild a HashSet on every backward pass.
    /// </summary>
    private readonly HashSet<Tensor<T>>? _sourceSet;

    /// <summary>
    /// Reusable scratch set for intermediate cleanup in Execute; always cleared
    /// before Execute returns so it never pins tensors across iterations.
    /// </summary>
    private readonly HashSet<Tensor<T>> _intermediatesScratch;

    /// <summary>
    /// The tape entries this graph operates on.
    /// </summary>
    private readonly TapeEntryArena<T> _entries;

    /// <summary>
    /// Number of entries owned by this compiled plan at construction time. The
    /// shared arena can later grow during higher-order recording; those newer
    /// entries own separate pins and must not be released by this plan.
    /// </summary>
    private readonly int _entryCount;

    private readonly IEngine _engine;
    private readonly GradientAccumulationPrecision _accumulationPrecision;

    /// <summary>
    /// Optional reference to the owning tape's RetainGrad set. When non-null,
    /// the cleanup phase of <see cref="Execute"/> preserves <c>.Grad</c> on any
    /// tensor the user has explicitly marked with
    /// <see cref="GradientTape{T}.RetainGrad"/>, matching the behavior of
    /// <see cref="GradientTape{T}.CleanupTapeEntryGrad"/> and
    /// <see cref="GradientTape{T}.ComputeGradientsViaGraphCore"/>.
    /// </summary>
    private readonly HashSet<Tensor<T>>? _retainGrad;

    /// <summary>
    /// Compiles a backward graph by analyzing which tape entries are reachable
    /// from the loss tensor. Dead entries are eliminated from the execution plan.
    /// </summary>
    internal CompiledBackwardGraph(
        TapeEntryArena<T> entries,
        Tensor<T> loss,
        Tensor<T>[]? sources,
        IEngine engine,
        HashSet<Tensor<T>>? retainGrad = null,
        GradientAccumulationPrecision accumulationPrecision = GradientAccumulationPrecision.Float32)
    {
        // Arena reference is shared with the owning tape. Safe because:
        // 1. CompiledBackwardGraph is created inside ComputeGradients which holds the tape
        // 2. The tape's arena is not Reset() until tape.Dispose() which is after Execute()
        // 3. For persistent tapes, the arena is not cleared between ComputeGradients calls
        _entries = entries;
        _entryCount = entries.Count;
        _loss = loss;
        _sources = sources is not null ? (Tensor<T>[])sources.Clone() : null;
        if (_sources is not null)
        {
            _sourceSet = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
            for (int s = 0; s < _sources.Length; s++)
                _sourceSet.Add(_sources[s]);
        }
        _intermediatesScratch = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        _engine = engine;
        _accumulationPrecision = accumulationPrecision;
        _retainGrad = retainGrad;

        // Dead node elimination: find which entries are reachable from loss
        var reachable = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        reachable.Add(loss);

        var indices = new List<int>(entries.Count);
        for (int i = entries.Count - 1; i >= 0; i--)
        {
            ref var e = ref entries[i];
            if (reachable.Contains(e.Output))
            {
                indices.Add(i);
                if (e.InputsOverflow is not null)
                {
                    var overflow = e.InputsOverflow;
                    for (int k = 0; k < overflow.Length; k++) reachable.Add(overflow[k]);
                }
                else
                {
                    reachable.Add(e.Input0);
                    if (e.InputCount >= 2 && e.Input1 is not null) reachable.Add(e.Input1);
                    if (e.InputCount >= 3 && e.Input2 is not null) reachable.Add(e.Input2);
                }
            }
        }

        _reachableEntryIndices = indices.ToArray();
    }

    /// <summary>
    /// Executes the compiled backward graph. Faster than uncompiled because
    /// dead entries are skipped and the traversal order is pre-computed.
    /// When TensorCodec algebraic optimization is enabled and beneficial,
    /// delegates to OptimizedBackwardPlan for CSE + transposed BLAS.
    /// </summary>
    public Dictionary<Tensor<T>, Tensor<T>> Execute() => Execute(null);

    /// <summary>
    /// Executes the compiled backward graph with an optional current loss tensor.
    /// When currentLoss is provided, it replaces the compilation-time loss for gradient
    /// seeding. This is necessary because persistent tapes create new loss tensors each
    /// forward pass (via Reset + re-record), but the compiled graph's reachability indices
    /// were computed at compilation time.
    /// </summary>
    internal Dictionary<Tensor<T>, Tensor<T>> Execute(Tensor<T>? currentLoss)
    {
        using var accumulationScope = new GradientAccumulationPrecisionScope(_accumulationPrecision);
        var loss = currentLoss ?? _loss;
        if (loss is null)
            throw new InvalidOperationException(
                "CompiledBackwardGraph.Execute requires a current-step loss. " +
                "The compilation-time loss was released — call Execute(loss) " +
                "with the current step's loss tensor (this is the production " +
                "replay path; only the inline-test usage relies on the cached " +
                "compilation-time loss, which is still present at that call site).");

        Helpers.HostSync.MarkRetained(loss.DataVector);
        if (loss.GetBackingArrayForCacheLookupUnsafe() is { } lossArr)
            Helpers.HostSync.MarkRetained(lossArr);

        // Phase C: try optimized backward with CSE + algebraic simplification.
        // OptimizedBackwardPlan applies the same RetainGrad-aware intermediate
        // .Grad cleanup as the non-optimized path below, so taking this branch
        // does not bypass the leak fix.
        if (Optimization.TensorCodecOptions.Current.EnableAlgebraicBackward)
        {
            var optimized = OptimizedBackwardPlan<T>.TryCreate(
                _entries, _reachableEntryIndices, loss, _sources, _engine, _retainGrad, _accumulationPrecision);
            if (optimized is not null)
                return optimized.Execute();
        }

        var numOps = MathHelper.GetNumericOperations<T>();

        // Assign grad indices for O(1) lookup (same as GradientTape.ComputeGradients)
        int gradIndexCount = 0;
        var reachableIndices = _reachableEntryIndices;
        for (int ri = 0; ri < reachableIndices.Length; ri++)
        {
            ref var e = ref _entries[reachableIndices[ri]];
            if (e.Output._gradIndex < 0) e.Output._gradIndex = gradIndexCount++;
            if (e.Input0 != null && e.Input0._gradIndex < 0) e.Input0._gradIndex = gradIndexCount++;
            if (e.InputCount >= 2 && e.Input1 != null && e.Input1._gradIndex < 0) e.Input1._gradIndex = gradIndexCount++;
            if (e.InputCount >= 3 && e.Input2 != null && e.Input2._gradIndex < 0) e.Input2._gradIndex = gradIndexCount++;
            if (e.InputsOverflow != null)
            {
                var overflow = e.InputsOverflow;
                for (int k = 0; k < overflow.Length; k++)
                    if (overflow[k]._gradIndex < 0) overflow[k]._gradIndex = gradIndexCount++;
            }
        }

        object?[]? rentedIndexedGrads = gradIndexCount > 0
            ? ArrayPool<object?>.Shared.Rent(gradIndexCount)
            : null;
        if (rentedIndexedGrads is not null)
            Array.Clear(rentedIndexedGrads, 0, gradIndexCount);
        var indexedGrads = rentedIndexedGrads ?? Array.Empty<object?>();
        DifferentiableOps.SetIndexedGrads(indexedGrads);

        var grads = new Dictionary<Tensor<T>, Tensor<T>>(
            Math.Min(gradIndexCount + 1, 1024),
            ReferenceEqualityComparer<Tensor<T>>.Instance);

        // Seed gradient — use current loss (may differ from compilation-time _loss
        // when persistent tapes Reset + re-record between steps)
        Tensor<T> seedGrad;
        if (DeviceLossSeed.TryCreate(_engine, loss, out var deviceSeed))
        {
            seedGrad = deviceSeed;
        }
        else if (loss.Length == 1)
        {
            seedGrad = new Tensor<T>(new[] { numOps.One }, (int[])loss._shape.Clone());
        }
        else
        {
            var onesData = new T[loss.Length];
            onesData.AsSpan().Fill(numOps.One);
            seedGrad = new Tensor<T>(onesData, loss._shape);
        }
        grads[loss] = seedGrad;
        if (loss._gradIndex >= 0) indexedGrads[loss._gradIndex] = seedGrad;

        var gpuRelease = GpuBackwardRelease<T>.BeginEntries(
            _engine, plan: null, _entries, _reachableEntryIndices, loss, _sources, _retainGrad, persistentTape: true);
        var stepWrites = gpuRelease is not null ? new System.Collections.Generic.List<Tensor<T>>() : null;

        try
        {
            // Execute only reachable entries (dead node elimination applied).
            //
            // Issue #433 phase-2: use GetInputsArrayInto with thread-local
            // size-1/2/3 buffers instead of GetInputsArray's per-call array
            // allocation. SenseVoice's ~600 tape entries × N backward passes
            // per training step previously allocated a fresh Tensor<T>[]
            // per entry — switching to the buffer-into variant eliminates
            // ~600 allocations per step. The buffers are CALL-LIFETIME ONLY
            // and never escape this method, so a thread-local pair is safe.
            var inputsBuf1 = BackwardInputBuffers<T>.Get1();
            var inputsBuf2 = BackwardInputBuffers<T>.Get2();
            var inputsBuf3 = BackwardInputBuffers<T>.Get3();
            for (int stepIdx = 0; stepIdx < _reachableEntryIndices.Length; stepIdx++)
            {
                int i = _reachableEntryIndices[stepIdx];
                ref var entry = ref _entries[i];

                if (!DifferentiableOps.IsGradientRequired(entry.Output))
                {
                    gpuRelease?.ReleaseAfterStep(stepIdx);
                    continue;
                }
                if (!grads.TryGetValue(entry.Output, out var gradOutput))
                {
                    gpuRelease?.ReleaseAfterStep(stepIdx);
                    continue;
                }

                entry.ValidateInputVersions();
                var inputsArray = entry.GetInputsArrayInto(inputsBuf1, inputsBuf2, inputsBuf3);
                bool opaque = entry.Backward.Method.DeclaringType != typeof(BackwardFunctions<T>);
                long _bwdStart = BackwardTiming.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                var stepScope = gpuRelease?.BeginStepScope();
                var outerWrites = stepWrites is not null
                    ? DifferentiableOps.BackwardStepGradientWrites<T>.Swap(stepWrites)
                    : null;
                var previousAccumulatorOwners = DifferentiableOps.BeginBackwardStep<T>();
                try
                {
                    entry.Backward(gradOutput, inputsArray, entry.Output,
                        entry.SavedState ?? System.Array.Empty<object>(), _engine, grads);
                }
                finally
                {
                    DifferentiableOps.EndBackwardStep(previousAccumulatorOwners);
                    if (stepScope is not null)
                        GpuBackwardRelease<T>.FinishStepScope(stepScope, grads, ref entry, opaque, outerWrites, stepWrites);
                }
                if (BackwardTiming.Enabled)
                    BackwardTiming.Record(entry.Backward.Method.Name, System.Diagnostics.Stopwatch.GetTimestamp() - _bwdStart);
                gpuRelease?.AfterCompletedEntry(grads, ref entry, stepIdx, opaque);
            }
        }
        finally
        {
            DifferentiableOps.ClearIndexedGrads();
            if (rentedIndexedGrads is not null)
            {
                Array.Clear(rentedIndexedGrads, 0, gradIndexCount);
                ArrayPool<object?>.Shared.Return(rentedIndexedGrads, clearArray: false);
            }
            // Issue #433 phase-2: clear the thread-local input buffers — they
            // hold strong references to the LAST entry's inputs and would
            // otherwise pin those tensors (forward intermediates) across the
            // call boundary, defeating the GradFn cleanup the rest of this
            // finally block performs. GradientTapeLeakTests catches this.
            BackwardInputBuffers<T>.Clear();

            // Pin acquisition is per recorded entry, while this plan executes only
            // loss-reachable entries. Release the full construction-time range so
            // eliminated/dead entries are balanced too. The entry-owned bit makes
            // persistent replay and overlapping cleanup routes exactly-once.
            int releaseCount = Math.Min(_entryCount, _entries.Count);
            for (int i = 0; i < releaseCount; i++)
            {
                ref var entry = ref _entries[i];
                DifferentiableOps.UnpinSavedStateTensors<T>(ref entry);
            }

            // Persistent-tape parity with the GradientTape.ComputeGradientsViaGraphCore
            // cleanup: clear .GradFn AND .Grad on forward intermediates so they don't
            // get pinned across iterations. CompiledBackwardGraph walks the tape via
            // the arena's entry array (`_entries[i]` for `i in _reachableEntryIndices`)
            // — it does NOT follow GradFn pointers — so nulling GradFn here doesn't
            // break the next Execute call's traversal. The next forward will re-set
            // GradFn on every intermediate before the next backward runs, restoring
            // any back-pointers a consumer of the public `tensor.GradFn` API might
            // expect. Leaving GradFn live across Execute calls is what previously
            // made every step's intermediates appear leaked under
            // GradientTapeLeakTests — the GradFn back-chain kept compilation-step
            // intermediates (which are the same Tensor instances as later iters'
            // intermediates after tensor-arena pool reuse) reachable from any
            // consumer that holds even one downstream tensor.
            var sourceSet = _sourceSet;

            // Pool-return gating: createGraph=true keeps the recorded backward
            // ops alive past this cleanup; skipping pool-return on that path
            // matches ComputeGradientsViaGraphCore's behaviour (line 1050).
            bool canPoolNodes = !DifferentiableOps._isBackwardCreateGraph;

            // Issue #283 parity: pre-collect the set of intermediate tensors
            // owned by this plan's entries. An INPUT to an entry that is ALSO
            // an Output of another entry is an intermediate — its .GradFn /
            // .Grad must be cleared to break the back-pointer chain that
            // pinned forward intermediates across iterations (the leak source
            // when a consumer cached one of these intermediates externally).
            // Inputs that are NOT in this set are leaves (parameters, raw
            // inputs) and the consumer relies on their .Grad being populated.
            var intermediates = _intermediatesScratch;
            intermediates.Clear();
            try
            {
                for (int ri = 0; ri < reachableIndices.Length; ri++)
                {
                    var o = _entries[reachableIndices[ri]].Output;
                    if (o is not null) intermediates.Add(o);
                }

                for (int ri = 0; ri < reachableIndices.Length; ri++)
                {
                    ref var e = ref _entries[reachableIndices[ri]];
                    e.Output._gradIndex = -1;
                    e.Output._pinnedByTape = false;
                    if (e.Input0 != null)
                    {
                        e.Input0._gradIndex = -1;
                        e.Input0._pinnedByTape = false;
                    }
                    if (e.InputCount >= 2 && e.Input1 != null)
                    {
                        e.Input1._gradIndex = -1;
                        e.Input1._pinnedByTape = false;
                    }
                    if (e.InputCount >= 3 && e.Input2 != null)
                    {
                        e.Input2._gradIndex = -1;
                        e.Input2._pinnedByTape = false;
                    }
                    if (e.InputsOverflow != null)
                    {
                        var overflow = e.InputsOverflow;
                        for (int k = 0; k < overflow.Length; k++)
                        {
                            overflow[k]._gradIndex = -1;
                            overflow[k]._pinnedByTape = false;
                        }
                    }
                    // .GradFn / .Grad cleanup on this entry's output (every output is an
                    // intermediate — graph leaves never appear as outputs in the entries
                    // array). Inputs are NOT cleared because they may be graph leaves
                    // (parameters), and the consumer relies on `param.Grad` being
                    // populated after a sources=null Execute.
                    //
                    // Matches the parity rule used by
                    // GradientTape.CleanupTapeEntryGrad (line 635) and
                    // ComputeGradientsViaGraphCore (line 719): a tensor explicitly
                    // marked with RetainGrad() must keep its .Grad even though it
                    // is a graph intermediate.
                    bool keepGrad =
                        (sourceSet is not null && sourceSet.Contains(e.Output))
                        || (_retainGrad is not null && _retainGrad.Contains(e.Output));
                    // Issue #283: capture the GradNode before nulling so it can
                    // be pool-returned. Parity with ComputeGradientsViaGraphCore's
                    // GradNodePool<T>.Return call at line 1157 — the recording-
                    // path returns GradNodes after backward; the compiled-replay
                    // path was dropping them, which accumulated ~13 fresh
                    // allocations per iter (the cost of NOT pooling 96-byte
                    // structs over 200 iters is the bulk of the heap delta the
                    // leak test sees).
                    var node = e.Output.GradFn;
                    e.Output.GradFn = null;
                    if (!keepGrad) e.Output.Grad = null;
                    if (canPoolNodes && node is not null)
                    {
                        GradNodePool<T>.Return(node);
                    }

                    // Issue #283 parity: clear .GradFn/.Grad on EVERY input that
                    // is an intermediate owned by this plan. Without this, the
                    // back-pointer chain (xNorm → q-MatMul-node → xNorm) would
                    // pin forward intermediates whenever a consumer holds onto
                    // even one downstream tensor — the reopened-AiDotNet#1227
                    // pattern. The non-compiled path does this at line 1094-1133
                    // of ComputeGradientsViaGraphCore; pre-fix the compiled-replay
                    // path skipped it entirely.
                    CleanupInput(e.Input0, intermediates, sourceSet, canPoolNodes);
                    if (e.InputCount >= 2) CleanupInput(e.Input1, intermediates, sourceSet, canPoolNodes);
                    if (e.InputCount >= 3) CleanupInput(e.Input2, intermediates, sourceSet, canPoolNodes);
                    if (e.InputsOverflow is not null)
                    {
                        var overflow = e.InputsOverflow;
                        for (int k = 0; k < overflow.Length; k++)
                            CleanupInput(overflow[k], intermediates, sourceSet, canPoolNodes);
                    }
                }
            }
            finally
            {
                intermediates.Clear();
            }
        }

        if (_sources is not null)
        {
            var filtered = new Dictionary<Tensor<T>, Tensor<T>>(_sources.Length, ReferenceEqualityComparer<Tensor<T>>.Instance);
            for (int s = 0; s < _sources.Length; s++)
            {
                var source = _sources[s];
                if (grads.TryGetValue(source, out var grad))
                    filtered[source] = grad;
            }
            GpuBackwardRelease<T>.ReleaseDroppedGradientsFromEntries(
                _engine, _entries, _entryCount, grads, filtered, loss, _retainGrad);
            return filtered;
        }

        return grads;
    }

    private void CleanupInput(
        Tensor<T>? t,
        HashSet<Tensor<T>> intermediates,
        HashSet<Tensor<T>>? sourceSet,
        bool canPoolNodes)
    {
        if (t is null) return;
        bool ownedByThisPlan = intermediates.Contains(t);
        if (ownedByThisPlan)
        {
            var inNode = t.GradFn;
            t.GradFn = null;
            if (canPoolNodes && inNode is not null) GradNodePool<T>.Return(inNode);
        }
        if (!ownedByThisPlan) return;
        bool keep = (sourceSet?.Contains(t) == true)
                    || (_retainGrad is not null && _retainGrad.Contains(t));
        if (!keep) t.Grad = null;
    }

    /// <summary>
    /// Drops the strong reference to the compilation-time loss tensor.
    /// Long-lived plan holders (the thread-static
    /// <c>AutoTrainingCompiler</c> cache) call this immediately after
    /// storing the plan so the compilation-time forward chain can be GCed
    /// once user code drops it. Subsequent <see cref="Execute(Tensor{T})"/>
    /// calls must pass a current-step loss — production replay always does.
    /// The parameterless <see cref="Execute()"/> overload throws after this
    /// is called, which is fine: production never uses it.
    /// </summary>
    internal void ReleaseCompilationTimeLoss() => _loss = null;

    /// <summary>
    /// Gets the number of entries that will be executed (after dead node elimination).
    /// </summary>
    public int ReachableEntryCount => _reachableEntryIndices.Length;

    /// <summary>
    /// Gets the number of entries that were eliminated (not reachable from loss).
    /// </summary>
    public int EliminatedEntryCount => _entries.Count - _reachableEntryIndices.Length;
}

/// <summary>
/// Issue #433 phase-2: thread-local scratch buffers used by
/// <see cref="CompiledBackwardGraph{T}.Execute(Tensor{T})"/> and
/// <see cref="OptimizedBackwardPlan{T}.Execute"/> to avoid per-entry array
/// allocations from <see cref="TapeEntry{T}.GetInputsArray"/>. The three
/// fixed-size buffers (length 1, 2, 3) cover the InputCount cases the
/// microkernel branches over; the overflow (InputCount > 3) case still
/// allocates from <c>InputsOverflow</c> which is itself a permanent
/// tape-entry-owned array. Buffers never escape the Execute call so
/// thread-local reuse is safe.
/// </summary>
internal static class BackwardInputBuffers<T>
{
    [System.ThreadStatic] private static Tensor<T>[]? _buf1;
    [System.ThreadStatic] private static Tensor<T>[]? _buf2;
    [System.ThreadStatic] private static Tensor<T>[]? _buf3;

    internal static Tensor<T>[] Get1() => _buf1 ??= new Tensor<T>[1];
    internal static Tensor<T>[] Get2() => _buf2 ??= new Tensor<T>[2];
    internal static Tensor<T>[] Get3() => _buf3 ??= new Tensor<T>[3];

    /// <summary>
    /// Clears the buffers' slots so they don't pin tensors across the
    /// Execute call boundary. Must be invoked in the Execute finally block;
    /// the GradientTapeLeakTests at issue #283 scale catch any caller that
    /// forgets this and re-introduces the cross-iteration intermediate pin.
    /// </summary>
    internal static void Clear()
    {
        if (_buf1 is not null) Array.Clear(_buf1, 0, _buf1.Length);
        if (_buf2 is not null) Array.Clear(_buf2, 0, _buf2.Length);
        if (_buf3 is not null) Array.Clear(_buf3, 0, _buf3.Length);
    }
}
