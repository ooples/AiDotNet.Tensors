using System.Diagnostics;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Thread-local cache of forward-pattern → reverse-topo entry-index
/// arrays. Closes the fresh-tape backward-walk gap surfaced by issue
/// #327: when a consumer's training loop creates a new
/// <see cref="GradientTape{T}"/> on every step and runs the same forward
/// pattern each time, the first call computes the topological backward
/// order via DFS and stores it here; subsequent calls hit the cache,
/// skip DFS + step-build, and replay by walking the current tape's
/// entries by index.
///
/// <para>The cached data is purely structural — <c>int[]</c> of entry
/// indices in reverse-execution order — and contains no tensor
/// references. Every tensor used during replay comes from the live tape
/// arena, so disposing the original tape doesn't invalidate the cached
/// plan. Pattern hash + recorded entry count form the cache key; either
/// mismatch falls back to the full DFS path.</para>
///
/// <para><b>Critical sequencing</b>: the cache must be populated AFTER
/// <see cref="CompiledDelegateChain{T}.Execute"/> completes — building it
/// before Execute mutates state that breaks higher-order AD
/// (Hvp / Hessian / vmap). See the bisection notes in
/// <see cref="GradientTape{T}.ComputeGradientsViaGraphCore"/>.</para>
/// </summary>
internal static class RebindablePlanCache<T>
{
    private const int CacheCapacity = 32;

    private struct PlanSlot
    {
        public long PatternHash;
        public int RecordedEntryCount;
        public int[]? ReverseTopoIndices;
    }

    [ThreadStatic]
    private static long _cachedPatternHash;

    [ThreadStatic]
    private static int _cachedRecordedEntryCount;

    [ThreadStatic]
    private static int[]? _cachedReverseTopoIndices;

    [ThreadStatic]
    private static PlanSlot[]? s_slots;

    [ThreadStatic]
    private static int s_nextEvictSlot;

    /// <summary>
    /// Thread-local per-arity inputs buffers (length 1 / 2 / 3) reused
    /// across every entry in a single <see cref="TryExecute"/> walk.
    /// <see cref="TapeEntry{T}.GetInputsArrayInto"/> returns the buffer
    /// whose <c>.Length</c> matches the entry's <c>InputCount</c>, or
    /// the entry's <see cref="TapeEntry{T}.InputsOverflow"/> array for
    /// ≥4 inputs. The arity-matched length preserves the existing
    /// <c>BackwardFunction&lt;T&gt;</c> contract that <c>inputs.Length
    /// == InputCount</c> (many backward functions branch on
    /// <c>inputs.Length</c>). Allocated lazily on first call per thread.
    /// </summary>
    [ThreadStatic] private static Tensor<T>[]? s_inputsBuffer1;
    [ThreadStatic] private static Tensor<T>[]? s_inputsBuffer2;
    [ThreadStatic] private static Tensor<T>[]? s_inputsBuffer3;

    /// <summary>Quick-check for cache presence without a full lookup.</summary>
    internal static bool IsEmpty => _cachedReverseTopoIndices is null;

    /// <summary>Validates the cached signature against the caller's pattern, promoting multi-slot hits to MRU.</summary>
    internal static bool TrySignature(long patternHash, int currentEntryCount)
    {
        if (_cachedReverseTopoIndices is not null
            && _cachedPatternHash == patternHash
            && _cachedRecordedEntryCount == currentEntryCount)
        {
            return true;
        }

        var slots = s_slots;
        if (slots is null) return false;
        for (int i = 0; i < slots.Length; i++)
        {
            var indices = slots[i].ReverseTopoIndices;
            if (indices is not null
                && slots[i].PatternHash == patternHash
                && slots[i].RecordedEntryCount == currentEntryCount)
            {
                _cachedPatternHash = patternHash;
                _cachedRecordedEntryCount = currentEntryCount;
                _cachedReverseTopoIndices = indices;
                return true;
            }
        }
        return false;
    }

    /// <summary>
    /// Stores the reverse-topo entry-index sequence for the most recent
    /// forward pattern on this thread in the 32-slot thread-local cache.
    /// <para>
    /// When <see cref="CompiledBackwardWalk{T}.Enabled"/> is true, also
    /// captures each entry's static backward <see cref="System.Reflection.MethodInfo"/>
    /// from <paramref name="entries"/> and registers a per-op-specialised
    /// IL walker for the pattern (issue #338 Item 3). The captured methods
    /// are baked into the walker's emitted IL as direct <c>call</c> targets
    /// — no <c>BackwardFunction&lt;T&gt;.Invoke</c> dispatch indirection
    /// at replay time.
    /// </para>
    /// </summary>
    internal static void Store(long patternHash, int recordedEntryCount, int[] reverseTopoIndices, TapeEntryArena<T>? entries = null)
    {
        _cachedPatternHash = patternHash;
        _cachedRecordedEntryCount = recordedEntryCount;
        _cachedReverseTopoIndices = reverseTopoIndices;

        var slots = s_slots ??= new PlanSlot[CacheCapacity];
        int targetSlot = -1;
        for (int i = 0; i < slots.Length; i++)
        {
            if (slots[i].ReverseTopoIndices is null
                || (slots[i].PatternHash == patternHash && slots[i].RecordedEntryCount == recordedEntryCount))
            {
                targetSlot = i;
                break;
            }
        }
        if (targetSlot < 0)
        {
            targetSlot = s_nextEvictSlot;
            s_nextEvictSlot = (s_nextEvictSlot + 1) & (CacheCapacity - 1);
        }
        slots[targetSlot] = new PlanSlot
        {
            PatternHash = patternHash,
            RecordedEntryCount = recordedEntryCount,
            ReverseTopoIndices = reverseTopoIndices,
        };

        // Issue #338 Item 3: also register a compiled-backward walker
        // keyed by the same pattern hash so the
        // GradientTape.ComputeGradientsViaGraphCore IL-walker fast path
        // (gated on AIDOTNET_COMPILED_BACKWARD) finds it.
        if (CompiledBackwardWalk<T>.Enabled)
        {
            System.Reflection.MethodInfo[]? methods = null;
            if (entries is not null)
                methods = ExtractBackwardMethods(entries, reverseTopoIndices);

            CompiledBackwardWalk<T>.Register(
                patternHash,
                CompiledBackwardWalk<T>.Compile(reverseTopoIndices, methods));
        }
    }

    /// <summary>
    /// Walks the entry arena along the reverse-topo index sequence and
    /// extracts each entry's backward <see cref="System.Reflection.MethodInfo"/>
    /// (from its <c>Backward</c> delegate's <see cref="System.Delegate.Method"/>).
    /// Returns null when ANY entry's backward delegate is non-static —
    /// the IL specialisation path requires static methods, and a null
    /// return tells <see cref="CompiledBackwardWalk{T}.Compile(int[], System.Reflection.MethodInfo[])"/>
    /// to take the non-specialised helper-dispatch path.
    /// </summary>
    private static System.Reflection.MethodInfo[]? ExtractBackwardMethods(
        TapeEntryArena<T> entries, int[] reverseTopoIndices)
    {
        var methods = new System.Reflection.MethodInfo[reverseTopoIndices.Length];
        for (int i = 0; i < reverseTopoIndices.Length; i++)
        {
            int idx = reverseTopoIndices[i];
            if ((uint)idx >= (uint)entries.Count) return null;
            ref var entry = ref entries[idx];
            if (entry.Backward is null) return null;
            var m = entry.Backward.Method;
            if (!m.IsStatic) return null;
            // A null Target on a static-method delegate means no captured
            // closure object. Lambdas with captures synthesize a static
            // method whose first arg is the closure; .Target holds that
            // closure. Direct `call` IL would skip the closure arg and
            // crash. Refuse those — fallback path handles them safely.
            if (entry.Backward.Target is not null) return null;
            methods[i] = m;
        }
        return methods;
    }

    /// <summary>
    /// Replays the cached backward order on the given tape's live entry
    /// arena. Returns the gradient dictionary (filtered to
    /// <paramref name="sources"/> when non-null), or <c>null</c> when
    /// the cache miss-signature does not match.
    /// </summary>
    internal static Dictionary<Tensor<T>, Tensor<T>>? TryExecute(
        long patternHash,
        TapeEntryArena<T> currentEntries,
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources,
        IEngine engine,
        IReadOnlyCollection<Tensor<T>>? retainedTensors = null)
    {
        if (!TrySignature(patternHash, currentEntries.Count) || _cachedReverseTopoIndices is not { } indices)
            return null;

        var numOps = MathHelper.GetNumericOperations<T>();

        var grads = new Dictionary<Tensor<T>, Tensor<T>>(
            indices.Length + 1,
            ReferenceEqualityComparer<Tensor<T>>.Instance);

        // Seed gradient — fresh per call, sized to the current iteration's
        // loss shape. Prefer a device-resident seed when running on DirectGpu.
        Tensor<T> seedGrad;
        if (DeviceLossSeed.TryCreate(engine, loss, out var deviceSeed))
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
            var one = numOps.One;
            for (int j = 0; j < onesData.Length; j++) onesData[j] = one;
            seedGrad = new Tensor<T>(onesData, loss._shape);
        }
        grads[loss] = seedGrad;

        for (int i = 0; i < indices.Length; i++)
        {
            int checkIdx = indices[i];
            if ((uint)checkIdx >= (uint)currentEntries.Count)
                return null;
        }

        // Progressive GPU activation release for rebound replay (e.g., GradientCheckpointing segment recompute):
        // BackwardRecycler<T>.Begin returns null when engine.SupportsGpu is true, so without a storage release
        // plan every recomputed forward activation across all layers in the segment stays pinned until tape dispose.
        var gpuRelease = GpuBackwardRelease<T>.BeginRebound(
            engine, currentEntries, indices, loss, sources, retainedTensors);
        var stepWrites = gpuRelease is not null ? new List<Tensor<T>>() : null;

        // Walk the cached reverse-topo indices, reading entries from the
        // CURRENT arena. entry.Output is this iteration's tensor, not the
        // recording-time tensor — that's the rebinding semantics.
        //
        // Reuse a single per-walk Tensor<T>[3] for the inputs argument so
        // the steady-state replay doesn't allocate a fresh 1-3 element
        // Tensor<T>[] per op (entry.GetInputsArray() does that, and on a
        // 100-op tape that's 100 small-array allocs per Train step —
        // exactly the GC churn that motivated the cached-replay path in
        // the first place). Safe because (a) this replay path is only
        // reached when !_isBackwardCreateGraph (no re-entrant backward
        // can clobber the buffer mid-walk) and (b) `Backward` consumes
        // inputs synchronously — no backward function in the codebase
        // retains the inputs[] reference past its own return.
        var inputsBuffer1 = s_inputsBuffer1 ??= new Tensor<T>[1];
        var inputsBuffer2 = s_inputsBuffer2 ??= new Tensor<T>[2];
        var inputsBuffer3 = s_inputsBuffer3 ??= new Tensor<T>[3];
        bool timing = BackwardTiming.Enabled;
        // On the CPU, the buffers backward rents go back to the step's arena once no gradient references them.
        var recycler = BackwardRecycler<T>.Begin(engine, loss, sources, retainedTensors);
        try
        {
            // Inside the try, so End runs (and the thread's recycler guard and arena issue log close) if this throws.
            if (recycler is not null)
                for (int i = 0; i < indices.Length; i++)
                {
                    int noted = indices[i];
                    if (noted < 0 || noted >= currentEntries.Count) continue;
                    ref var entry = ref currentEntries[noted];
                    recycler.NoteOutput(entry.Output);
                    if (recycler.TracksForward)
                        recycler.NoteStep(i, entry.Output, entry.Input0, entry.Input1, entry.Input2,
                            entry.InputsOverflow, entry.SavedState, entry.Backward);
                }
            for (int i = 0; i < indices.Length; i++)
            {
                int idx = indices[i];
                ref var entry = ref currentEntries[idx];

                if (!DifferentiableOps.IsGradientRequired(entry.Output))
                {
                    recycler?.AfterStep(grads, entry.Output, i);
                    gpuRelease?.ReleaseAfterStep(i);
                    continue;
                }
                if (!grads.TryGetValue(entry.Output, out var gradOutput))
                {
                    recycler?.AfterStep(grads, entry.Output, i);
                    gpuRelease?.ReleaseAfterStep(i);
                    continue;
                }

                bool opaque = entry.Backward.Method.DeclaringType != typeof(BackwardFunctions<T>);
                long start = timing ? Stopwatch.GetTimestamp() : 0;
                var stepScope = gpuRelease?.BeginStepScope();
                var outerWrites = stepWrites is not null
                    ? DifferentiableOps.BackwardStepGradientWrites<T>.Swap(stepWrites)
                    : null;
                var previousAccumulatorOwners = DifferentiableOps.BeginBackwardStep<T>();
                try
                {
                    entry.Backward(
                        gradOutput,
                        entry.GetInputsArrayInto(inputsBuffer1, inputsBuffer2, inputsBuffer3),
                        entry.Output,
                        entry.SavedState ?? Array.Empty<object>(),
                        engine,
                        grads);
                }
                finally
                {
                    DifferentiableOps.EndBackwardStep(previousAccumulatorOwners);
                    if (stepScope is not null && stepWrites is not null)
                        GpuBackwardRelease<T>.FinishStepScope(stepScope, grads, ref entry, opaque, outerWrites, stepWrites);
                }
                if (timing)
                {
                    long ticks = Stopwatch.GetTimestamp() - start;
                    BackwardTiming.Record(entry.Backward.Method.Name, ticks);
                }
                recycler?.AfterStep(grads, entry.Output, i);
                gpuRelease?.AfterCompletedEntry(grads, ref entry, i, opaque);
            }
        }
        finally
        {
            recycler?.End();
            // Clear every per-arity buffer's references so a forward
            // intermediate that just rode through here (as an Input
            // field of some entry) doesn't get pinned in the thread-
            // static buffer for the rest of the worker thread's
            // lifetime. The GradientTapeLeakTests gradient-cleanup
            // assertions catch exactly this kind of cross-call retention.
            inputsBuffer1[0] = null!;
            inputsBuffer2[0] = null!;
            inputsBuffer2[1] = null!;
            inputsBuffer3[0] = null!;
            inputsBuffer3[1] = null!;
            inputsBuffer3[2] = null!;
        }

        // Source filter — same semantics as CompiledDelegateChain.Execute.
        if (sources is not null)
        {
            var filtered = new Dictionary<Tensor<T>, Tensor<T>>(
                sources.Count, ReferenceEqualityComparer<Tensor<T>>.Instance);
            foreach (var source in sources)
                if (grads.TryGetValue(source, out var grad))
                    filtered[source] = grad;
            DroppedGradients<T>.Stash(grads, filtered);
            return filtered;
        }

        return grads;
    }

    /// <summary>Clears the thread-local cache (test isolation).</summary>
    internal static void ResetForTests()
    {
        _cachedPatternHash = 0;
        _cachedRecordedEntryCount = 0;
        _cachedReverseTopoIndices = null;
        s_slots = null;
        s_nextEvictSlot = 0;
    }
}
