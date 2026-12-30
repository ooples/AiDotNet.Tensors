using System.Diagnostics;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Per-op backward timing aggregator. Enabled when env var
/// AIDOTNET_BWD_TIMING=1. Aggregates wall ticks by backward delegate
/// method name across a backward pass and prints a summary on demand.
/// Used to diagnose which backward function dominates the
/// chain.Execute wall time (issue #327 investigation).
/// </summary>
internal static class BackwardTiming
{
    private static bool _enabled => AutodiffOptions.TimeBackward;
    [ThreadStatic]
    private static Dictionary<string, (long ticks, int calls)>? _aggregator;

    internal static bool Enabled => _enabled;

    internal static void Record(string op, long ticks)
    {
        if (!_enabled) return;
        _aggregator ??= new Dictionary<string, (long, int)>();
        var key = op ?? "(null)";
        if (_aggregator.TryGetValue(key, out var prior))
            _aggregator[key] = (prior.ticks + ticks, prior.calls + 1);
        else
            _aggregator[key] = (ticks, 1);
    }

    internal static void DumpAndReset()
    {
        DumpAndReset(Console.WriteLine);
    }

    /// <summary>
    /// Phase A profiling (#338): emits the per-op breakdown via the
    /// caller-supplied writer in table format. Default Console writer
    /// preserves the legacy behaviour; tests can pass an xUnit
    /// <c>ITestOutputHelper.WriteLine</c>-style delegate.
    /// </summary>
    internal static void DumpAndReset(Action<string> writer)
    {
        if (!_enabled || _aggregator is null) return;
        writer(string.Empty);
        writer($"{"Backward op",-40}{"calls",10}{"total ms",14}{"avg µs",14}");
        long totalTicks = 0;
        int totalCalls = 0;
        foreach (var kv in _aggregator) { totalTicks += kv.Value.ticks; totalCalls += kv.Value.calls; }
        var sorted = new List<(string op, long ticks, int calls)>(_aggregator.Count);
        foreach (var kv in _aggregator) sorted.Add((kv.Key, kv.Value.ticks, kv.Value.calls));
        sorted.Sort((a, b) => b.ticks.CompareTo(a.ticks));
        foreach (var (op, ticks, calls) in sorted)
        {
            double ms = ticks * 1000.0 / Stopwatch.Frequency;
            double us = ticks * 1_000_000.0 / Stopwatch.Frequency / calls;
            writer($"{op,-40}{calls,10}{ms,14:F3}{us,14:F1}");
        }
        writer($"{"TOTAL",-40}{totalCalls,10}{totalTicks * 1000.0 / Stopwatch.Frequency,14:F3}");
        _aggregator.Clear();
    }

    /// <summary>
    /// Phase A profiling (#338): emits the per-op breakdown as CSV
    /// rows. Format: <c>function,calls,total_ticks,total_ms,pct_of_total</c>.
    /// Sorted by total_ticks descending. The aggregator is RESET after
    /// emission (consistent with <see cref="DumpAndReset()"/>).
    /// </summary>
    internal static void DumpAndResetCsv(Action<string> writer)
    {
        if (!_enabled || _aggregator is null) return;
        long totalTicks = 0;
        foreach (var kv in _aggregator) totalTicks += kv.Value.ticks;
        writer("function,calls,total_ticks,total_ms,pct_of_total");
        var sorted = new List<(string op, long ticks, int calls)>(_aggregator.Count);
        foreach (var kv in _aggregator) sorted.Add((kv.Key, kv.Value.ticks, kv.Value.calls));
        sorted.Sort((a, b) => b.ticks.CompareTo(a.ticks));
        double freqMs = 1000.0 / Stopwatch.Frequency;
        foreach (var (op, ticks, calls) in sorted)
        {
            double ms = ticks * freqMs;
            double pct = totalTicks > 0 ? 100.0 * ticks / totalTicks : 0.0;
            writer($"{op},{calls},{ticks},{ms:F3},{pct:F2}");
        }
        _aggregator.Clear();
    }
}

/// <summary>
/// Pre-compiled delegate chain for backward execution. Captures the exact
/// sequence of backward function calls from the first backward pass and
/// replays them on subsequent passes — no tape walking, no graph traversal,
/// no dictionary lookups. Just straight-line delegate invocations.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class CompiledDelegateChain<T>
{
    private readonly BackwardStep<T>[] _steps;
    // Logical step count. The backing array may be larger when rented
    // from BackwardScratch<T> — only indices [0, _count) hold live data.
    private readonly int _count;
    private BackwardStorageReleasePlan<T>? _storageReleasePlan;

    internal CompiledDelegateChain(BackwardStep<T>[] steps)
        : this(steps, steps.Length)
    {
    }

    internal CompiledDelegateChain(BackwardStep<T>[] steps, int count)
    {
        _steps = steps;
        _count = count;
    }

    /// <summary>
    /// Exposes the underlying step array so callers (the persistent-tape cleanup
    /// in <c>ComputeGradientsViaGraphCore</c>) can walk it to release per-step
    /// gradient retentions without re-doing the topological traversal that
    /// produced the chain.
    /// </summary>
    internal BackwardStep<T>[] Steps => _steps;

    /// <summary>
    /// Releases the saved-for-backward references held by every step in this
    /// chain — drops `Output`, `Inputs`, `SavedState`, and `Backward` to
    /// `null`/`default`, so the chain no longer pins forward-pass
    /// intermediates after disposal. AiDotNet#1340 / AiDotNet.Tensors#1340
    /// follow-up: under <c>GradientTapeOptions.Persistent = true</c> (the
    /// default), each <c>Train()</c> call cached its `CompiledDelegateChain`
    /// onto the tape. When the tape was disposed, `_cachedDelegateChain` was
    /// nulled — but if any reference path retained the chain instance (which
    /// can happen via finalizer ordering, async continuations, or pooled
    /// references in <see cref="BackwardScratch{T}"/>), the chain's
    /// `_steps[]` array still held 30+ tensor references per step group,
    /// preventing the runtime from collecting the forward intermediates.
    /// Measured: ~79 KB/call retention on a 164k-param Transformer (L=2,
    /// dModel=128) at 500 calls, projecting to 3.8 GB at 50k calls.
    /// Explicitly clearing the step references at tape Dispose drops the
    /// retention rate to near zero. Each cleared step becomes
    /// `default(BackwardStep&lt;T&gt;)` so a subsequent `Execute()` call
    /// would no-op safely — but persistent tape reuse requires the chain
    /// for replay, so this MUST be called only on the path that's about
    /// to discard the tape (i.e. <c>GradientTape&lt;T&gt;.Dispose()</c>).
    /// </summary>
    internal void Clear()
    {
        if (_count > 0)
            Array.Clear(_steps, 0, _count);
        _storageReleasePlan = null;
    }

    /// <summary>
    /// Executes the pre-compiled backward chain. Each step is a captured closure
    /// that calls the backward function with the right inputs and accumulates gradients.
    /// </summary>
    /// <param name="useScratch">
    /// True when the caller has already acquired
    /// <see cref="BackwardScratch{T}"/> and grants permission to rent
    /// pooled grads/seed buffers. False forces fresh allocation
    /// (used by nested backward calls and standalone callers).
    /// </param>
    internal Dictionary<Tensor<T>, Tensor<T>> Execute(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources,
        IEngine engine,
        bool useScratch = false,
        IReadOnlyCollection<Tensor<T>>? retainedTensors = null)
    {
        Dictionary<Tensor<T>, Tensor<T>> grads = useScratch
            ? BackwardScratch<T>.RentGrads(_count + 1)
            : new Dictionary<Tensor<T>, Tensor<T>>(
                _count + 1,
                ReferenceEqualityComparer<Tensor<T>>.Instance);

        // Seed gradient — cached per-thread by length so the ones-tensor
        // allocation doesn't repeat for fixed-shape losses (the typical
        // training-loop pattern).
        Tensor<T> seedGrad;
        if (DeviceLossSeed.TryCreate(engine, loss, out var deviceSeed))
        {
            seedGrad = deviceSeed;
        }
        else if (loss.Length == 1)
        {
            // Tiny: just allocate. Caching a 1-element tensor doesn't pay. The seed has the loss's own shape, as the
            // tape's backward seeds it: a [1] seed for a rank-0 loss reached ops whose inputs are rank 0 as [1]
            // gradients, which could not be accumulated with the [] gradients other paths produced.
            var numOps = Helpers.MathHelper.GetNumericOperations<T>();
            seedGrad = new Tensor<T>(new[] { numOps.One }, (int[])loss._shape.Clone());
        }
        else if (useScratch)
        {
            seedGrad = BackwardScratch<T>.RentSeedGradient(loss._shape);
        }
        else
        {
            var numOps = Helpers.MathHelper.GetNumericOperations<T>();
            var onesData = new T[loss.Length];
            onesData.AsSpan().Fill(numOps.One);
            seedGrad = new Tensor<T>(onesData, loss._shape);
        }
        grads[loss] = seedGrad;

        // Replay chain — straight-line delegate calls, no traversal.
        // Iterate only over the live range [0, _count).
        bool timing = BackwardTiming.Enabled;

        // Free graph-owned activation storages on their final declared backward use. This is storage-aware rather
        // than tensor-object-aware because metadata views can alias a saved tensor needed by a later step. The
        // release schedule is precomputed with the chain, preserving progressive reclamation without adding a
        // per-replay graph scan. Loss/source/retain-grad storages remain caller-owned after backward.
        // On the CPU, the buffers backward rents go back to the step's arena once no gradient references them.
        var recycler = BackwardRecycler<T>.Begin(engine, loss, sources, retainedTensors);
        // On the GPU, bundle protected storages, last-use activation release, and dead intermediate-gradient release.
        // Lazily build _storageReleasePlan only on GPU engines so CPU backwards avoid per-step plan/dictionary/note allocations.
        var gpuRelease = engine.Is<DirectGpuTensorEngine>()
            ? GpuBackwardRelease<T>.BeginChain(
                engine,
                _storageReleasePlan ??= BackwardStorageReleasePlan<T>.Create(_steps, _count),
                _steps, _count, loss, sources, retainedTensors)
            : null;
        // Every gradient key a step writes, so its step scope keeps each one: an opaque backward (a checkpoint segment)
        // writes the gradients of leaves that are not among the step's inputs, and releasing those left freed device
        // buffers in grads. Only allocate on GPU release paths; CPU backward never opens a stepScope.
        List<Tensor<T>>? stepWrites = gpuRelease is not null ? new List<Tensor<T>>() : null;
        try
        {
            // Inside the try, so End runs (and the thread's recycler guard and arena issue log close) if this throws.
            if (recycler is not null)
                for (int i = 0; i < _count; i++)
                {
                    ref var noted = ref _steps[i];
                    recycler.NoteOutput(noted.Output);
                    if (recycler.TracksForward)
                        recycler.NoteStep(i, noted.Output, null, null, null, noted.Inputs, noted.SavedState, noted.Backward);
                }
            for (int i = 0; i < _count; i++)
            {
                ref var step = ref _steps[i];
                if (!DifferentiableOps.IsGradientRequired(step.Output))
                {
                    recycler?.AfterStep(grads, step.Output, i);
                    gpuRelease?.ReleaseAfterStep(i);
                    continue;
                }
                if (!grads.TryGetValue(step.Output, out var gradOutput))
                {
                    recycler?.AfterStep(grads, step.Output, i);
                    gpuRelease?.ReleaseAfterStep(i);
                    continue;
                }

                long start = timing ? Stopwatch.GetTimestamp() : 0;
                var previousAccumulatorOwners = DifferentiableOps.BeginBackwardStep<T>();
                // The device results this step's backward creates and does not leave in grads (its temporaries, and the
                // contributions it summed into an input's gradient) are dead once it returns: free them now, stream
                // ordered, as PyTorch's refcount frees them, instead of leaving them to the GC.
                var stepScope = gpuRelease?.BeginStepScope();
                List<Tensor<T>>? outerWrites = null;
                if (stepScope is not null && stepWrites is not null)
                {
                    stepWrites.Clear();
                    outerWrites = DifferentiableOps.BackwardStepGradientWrites<T>.Swap(stepWrites);
                }
                try
                {
                    step.Backward(gradOutput, step.Inputs, step.Output,
                        step.SavedState ?? Array.Empty<object>(), engine, grads);
                }
                finally
                {
                    DifferentiableOps.EndBackwardStep(previousAccumulatorOwners);
                    if (stepScope is not null)
                    {
                        if (step.Backward.Method.DeclaringType != typeof(BackwardFunctions<T>))
                            foreach (var published in grads.Values)
                                if (published is not null) stepScope.Keep(published);
                        for (int k = 0; k < step.Inputs.Length; k++)
                        {
                            var input = step.Inputs[k];
                            if (input is not null && grads.TryGetValue(input, out var inputGrad) && inputGrad is not null)
                                stepScope.Keep(inputGrad);
                        }
                        // This step's list comes back from the swap: a nested walk restores the one it found before returning.
                        if (stepWrites is not null)
                        {
                            var written = DifferentiableOps.BackwardStepGradientWrites<T>.Swap(outerWrites) ?? stepWrites;
                            for (int k = 0; k < written.Count; k++)
                                if (grads.TryGetValue(written[k], out var writtenGrad) && writtenGrad is not null)
                                    stepScope.Keep(writtenGrad);
                            stepWrites.Clear();
                        }
                        stepScope.Dispose();
                    }
                }
                if (timing)
                {
                    long ticks = Stopwatch.GetTimestamp() - start;
                    BackwardTiming.Record(step.Backward.Method.Name, ticks);
                }

                recycler?.AfterStep(grads, step.Output, i);
                gpuRelease?.AfterCompletedStep(grads, step.Output, i, step.Inputs,
                    step.Backward.Method.DeclaringType != typeof(BackwardFunctions<T>));
            }
        }
        finally
        {
            recycler?.End();
        }

        if (sources is not null)
        {
            int sourceCount = sources.Count;
            var filtered = new Dictionary<Tensor<T>, Tensor<T>>(
                sourceCount, ReferenceEqualityComparer<Tensor<T>>.Instance);
            for (int i = 0; i < sourceCount; i++)
            {
                var source = sources[i];
                if (grads.TryGetValue(source, out var grad))
                    filtered[source] = grad;
            }
            DroppedGradients<T>.Stash(grads, filtered);
            return filtered;
        }

        if (useScratch)
        {
            // Caller wants the full grads dict — return a copy so the
            // pooled dictionary can be reused on the next backward
            // without surprising the caller with mutating state.
            return new Dictionary<Tensor<T>, Tensor<T>>(
                grads, ReferenceEqualityComparer<Tensor<T>>.Instance);
        }

        return grads;
    }
}

/// <summary>
/// Frees an intermediate's device gradient right after the backward step that consumes it, unless something else still
/// holds its storage: another gradient (pass-through backwards and views alias), a forward value any step reads, the
/// loss, a source or a retained tensor.
/// </summary>
internal sealed class DeviceGradientReleaser<T>
{
    private readonly HashSet<object> _kept;
    private readonly HashSet<Tensor<T>> _repeated = new(ReferenceEqualityComparer<Tensor<T>>.Instance);
    private readonly Dictionary<object, int> _aliases = new(ReferenceEqualityComparer<object>.Instance);
    private readonly Dictionary<Tensor<T>, object> _entries = new(ReferenceEqualityComparer<Tensor<T>>.Instance);
    private bool _initialized;
    private readonly HashSet<Tensor<T>> _keepKeys = new(ReferenceEqualityComparer<Tensor<T>>.Instance);

    internal DeviceGradientReleaser(BackwardStep<T>[] steps, int count, HashSet<object> protectedStorages, Tensor<T> loss,
        IReadOnlyList<Tensor<T>> sources, IReadOnlyCollection<Tensor<T>>? retained)
    {
        _kept = new HashSet<object>(protectedStorages, ReferenceEqualityComparer<object>.Instance);
        _keepKeys.Add(loss);
        for (int i = 0; i < sources.Count; i++)
            if (sources[i] is { } source) _keepKeys.Add(source);
        if (retained is not null) foreach (var tensor in retained) _keepKeys.Add(tensor);
        var seen = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
        for (int i = 0; i < count; i++)
        {
            ref var step = ref steps[i];
            if (step.Output is { } output)
            {
                _kept.Add(output.StorageIdentity);
                if (!seen.Add(output)) _repeated.Add(output);   // an in-place op recorded twice: an earlier step needs it
            }
            if (step.Inputs is { } inputs)
                foreach (var input in inputs)
                    if (input is not null) _kept.Add(input.StorageIdentity);
            var visitor = new SavedStorageVisitor(_kept);
            SavedStateTensorTraversal.Visit(step.SavedState, ref visitor);
        }
    }

    internal DeviceGradientReleaser(
        TapeEntryArena<T> entries,
        int[] executionOrder,
        HashSet<object> protectedStorages,
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>> sources,
        IReadOnlyCollection<Tensor<T>>? retained)
    {
        _kept = new HashSet<object>(protectedStorages, ReferenceEqualityComparer<object>.Instance);
        _keepKeys.Add(loss);
        for (int i = 0; i < sources.Count; i++)
            if (sources[i] is { } source) _keepKeys.Add(source);
        if (retained is not null) foreach (var tensor in retained) _keepKeys.Add(tensor);
        var seen = new HashSet<Tensor<T>>(ReferenceEqualityComparer<object>.Instance is { } ? ReferenceEqualityComparer<Tensor<T>>.Instance : null);
        for (int i = 0; i < executionOrder.Length; i++)
        {
            int idx = executionOrder[i];
            if ((uint)idx >= (uint)entries.Count) continue;
            ref var entry = ref entries[idx];
            if (entry.Output is { } output)
            {
                _kept.Add(output.StorageIdentity);
                if (!seen.Add(output)) _repeated.Add(output);
            }
            if (entry.InputsOverflow is { } overflow)
            {
                foreach (var input in overflow)
                    if (input is not null) _kept.Add(input.StorageIdentity);
            }
            else
            {
                if (entry.Input0 is not null) _kept.Add(entry.Input0.StorageIdentity);
                if (entry.InputCount >= 2 && entry.Input1 is not null) _kept.Add(entry.Input1.StorageIdentity);
                if (entry.InputCount >= 3 && entry.Input2 is not null) _kept.Add(entry.Input2.StorageIdentity);
            }
            var visitor = new SavedStorageVisitor(_kept);
            SavedStateTensorTraversal.Visit(entry.SavedState, ref visitor);
        }
    }

    private struct SavedStorageVisitor : ISavedStateTensorVisitor
    {
        private readonly HashSet<object> _storages;
        internal SavedStorageVisitor(HashSet<object> storages) => _storages = storages;
        public void Visit(ITensorStorageLeaseSource tensor)
        {
            if (tensor is Tensor<T> typed) _storages.Add(typed.StorageIdentity);
        }
    }

    private void Update(Tensor<T> key, Tensor<T>? value)
    {
        if (_entries.TryGetValue(key, out var previous))
        {
            if (value is not null && ReferenceEquals(previous, value.StorageIdentity)) return;
            if (--_aliases[previous] == 0) _aliases.Remove(previous);
            _entries.Remove(key);
        }
        if (value is null) return;
        object storage = value.StorageIdentity;
        _entries[key] = storage;
        _aliases.TryGetValue(storage, out int count);
        _aliases[storage] = count + 1;
    }

    internal void Observe(Dictionary<Tensor<T>, Tensor<T>> grads, Tensor<T>[] inputs, bool opaque)
    {
        // Built-in backwards publish only input gradients. Custom/checkpoint delegates receive a plain
        // Dictionary and can mutate arbitrary keys, so reconcile those conservatively.
        if (!_initialized || opaque)
        {
            _entries.Clear();
            _aliases.Clear();
            foreach (var pair in grads) Update(pair.Key, pair.Value);
            _initialized = true;
        }
        else
            foreach (var input in inputs)
                if (input is not null) Update(input, grads.TryGetValue(input, out var value) ? value : null);
    }

    internal void ObserveEntry(Dictionary<Tensor<T>, Tensor<T>> grads, ref TapeEntry<T> entry, bool opaque)
    {
        if (!_initialized || opaque)
        {
            _entries.Clear();
            _aliases.Clear();
            foreach (var pair in grads) Update(pair.Key, pair.Value);
            _initialized = true;
        }
        else if (entry.InputsOverflow is { } overflow)
        {
            foreach (var input in overflow)
                if (input is not null) Update(input, grads.TryGetValue(input, out var value) ? value : null);
        }
        else
        {
            if (entry.Input0 is not null)
                Update(entry.Input0, grads.TryGetValue(entry.Input0, out var v0) ? v0 : null);
            if (entry.InputCount >= 2 && entry.Input1 is not null)
                Update(entry.Input1, grads.TryGetValue(entry.Input1, out var v1) ? v1 : null);
            if (entry.InputCount >= 3 && entry.Input2 is not null)
                Update(entry.Input2, grads.TryGetValue(entry.Input2, out var v2) ? v2 : null);
        }
    }


    internal void AfterStep(Dictionary<Tensor<T>, Tensor<T>> grads, Tensor<T> consumed, DirectGpuTensorEngine engine)
    {
        if (_keepKeys.Contains(consumed) || _repeated.Contains(consumed) || !grads.TryGetValue(consumed, out var gradient) || gradient is null) return;
        if (gradient.LazySource is not null || _kept.Contains(gradient.StorageIdentity)) return;
        if (_aliases.TryGetValue(gradient.StorageIdentity, out int aliases) && aliases > 1) return;
        grads.Remove(consumed);
        Update(consumed, null);
        engine.ReleaseDeadDeviceStorage(gradient, afterQueuedWork: true);
    }
}

/// <summary>A single step in the compiled backward chain.</summary>
internal struct BackwardStep<T>
{
    public Tensor<T> Output;
    public Tensor<T>[] Inputs;
    public BackwardFunction<T> Backward;
    public object[]? SavedState;
}
