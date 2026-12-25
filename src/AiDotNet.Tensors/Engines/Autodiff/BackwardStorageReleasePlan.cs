using System.Buffers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// The error a read of a tensor freed at its last backward use throws: which forward op made it, which backward step
/// freed it, and how to keep it. Built once per plan candidate and formatted only if something reads the tensor.
/// </summary>
internal sealed class LastUseReleaseNote : Helpers.ReleaseNote
{
    private readonly int[] _shape;
    private readonly System.Reflection.MethodInfo? _producer;
    private readonly int _producerStep;
    private readonly System.Reflection.MethodInfo? _freer;
    private readonly int _freeingStep;
    private readonly ProducerKey _key;

    internal LastUseReleaseNote(int[] shape, System.Reflection.MethodInfo? producer, int producerStep,
        System.Reflection.MethodInfo? freer, int freeingStep, ProducerKey key)
    {
        _key = key;
        _shape = shape;   // a tensor's shape array is never mutated in place
        _producer = producer;
        _producerStep = producerStep;
        _freer = freer;
        _freeingStep = freeingStep;
    }

    // "MatMulBackward" -> "MatMul": the forward op a backward function belongs to.
    internal static string OpName(System.Reflection.MethodInfo? method)
    {
        string name = method?.Name ?? "?";
        int lambda = name.IndexOf('>');   // a lambda's compiler name: <Outer>b__12_0
        if (name.StartsWith("<", StringComparison.Ordinal) && lambda > 1) name = name.Substring(1, lambda - 1);
        return name.EndsWith("Backward", StringComparison.Ordinal) ? name.Substring(0, name.Length - "Backward".Length) : name;
    }

    // A failed read still teaches the probe: the next run of this graph keeps this output.
    internal override void OnRead() => AutoRetainProbe.Retain(_key);

    internal override string Describe() =>
        $"This tensor [{string.Join(", ", _shape)}] is the output of forward op '{OpName(_producer)}' (backward step " +
        $"#{_producerStep}). Its GPU memory was freed, without a host copy, right after backward step #{_freeingStep} " +
        $"('{OpName(_freer)}'), its last use in the backward graph, as PyTorch frees a graph's saved tensors during backward. " +
        "To read it after backward, call GradientTape.Retain(tensor) on it before backward runs " +
        "(or TensorScope.Keep(tensor) inside a TensorScope). This read was recorded: later backward runs of this graph " +
        "keep this op's output (AutoRetainProbe), as they keep anything read within one step of the graph's first run.";
}

/// <summary>
/// Order-sensitive 32-bit hash combine (FNV-1a's offset basis and prime, applied per 32-bit word). It only buckets:
/// <see cref="ProducerKey"/> and <see cref="GraphSignature"/> decide equality on their full structure.
/// </summary>
internal static class StructuralHash
{
    /// <summary>FNV-1a 32-bit offset basis.</summary>
    internal const int Seed = unchecked((int)2166136261);

    /// <summary>FNV-1a 32-bit prime.</summary>
    private const int Prime = 16777619;

    internal static int Add(int hash, int value) => unchecked((hash ^ value) * Prime);
}

/// <summary>
/// A release candidate's producer by structure: the backward function (module and metadata token), the output shape,
/// and the ordinal among outputs with the same function and shape. Stable across the per-step rebuilds of one graph,
/// and compared by value, so two different producers never share a key the way a folded hash could
/// ([1, 32] and [2, 1] hashed alike).
/// </summary>
internal sealed class ProducerKey : IEquatable<ProducerKey>
{
    private readonly System.Reflection.Module? _module;
    private readonly int _metadataToken;
    private readonly int[] _shape;
    private readonly int _ordinal;
    private readonly int _hash;

    internal ProducerKey(System.Reflection.MethodInfo? producer, int[] shape)
        : this(producer?.Module, producer?.MetadataToken ?? 0, shape, ordinal: 0)
    {
    }

    private ProducerKey(System.Reflection.Module? module, int metadataToken, int[] shape, int ordinal)
    {
        _module = module;
        _metadataToken = metadataToken;
        _shape = shape;
        _ordinal = ordinal;
        int hash = StructuralHash.Add(StructuralHash.Seed, module?.GetHashCode() ?? 0);
        hash = StructuralHash.Add(hash, metadataToken);
        hash = StructuralHash.Add(hash, shape.Length);
        foreach (int d in shape) hash = StructuralHash.Add(hash, d);
        _hash = StructuralHash.Add(hash, ordinal);
    }

    /// <summary>The same producer and shape at another ordinal.</summary>
    internal ProducerKey WithOrdinal(int ordinal) => new(_module, _metadataToken, _shape, ordinal);

    public bool Equals(ProducerKey? other)
    {
        if (other is null) return false;
        if (ReferenceEquals(this, other)) return true;
        if (_hash != other._hash || _metadataToken != other._metadataToken || _ordinal != other._ordinal
            || !ReferenceEquals(_module, other._module) || _shape.Length != other._shape.Length)
            return false;
        for (int i = 0; i < _shape.Length; i++)
            if (_shape[i] != other._shape[i]) return false;
        return true;
    }

    public override bool Equals(object? obj) => obj is ProducerKey other && Equals(other);

    public override int GetHashCode() => _hash;
}

/// <summary>
/// A backward graph's identity for <see cref="AutoRetainProbe"/>: its step count and the ordered producer keys of its
/// release candidates, compared by value. A graph whose structure differs in any candidate is a different graph.
/// </summary>
internal sealed class GraphSignature : IEquatable<GraphSignature>
{
    private readonly int _stepCount;
    private readonly ProducerKey[] _keys;
    private readonly int _hash;

    internal GraphSignature(int stepCount, ProducerKey[] keys)
    {
        _stepCount = stepCount;
        _keys = keys;
        int hash = StructuralHash.Add(StructuralHash.Seed, stepCount);
        foreach (var key in keys) hash = StructuralHash.Add(hash, key.GetHashCode());
        _hash = hash;
    }

    public bool Equals(GraphSignature? other)
    {
        if (other is null) return false;
        if (ReferenceEquals(this, other)) return true;
        if (_hash != other._hash || _stepCount != other._stepCount || _keys.Length != other._keys.Length) return false;
        for (int i = 0; i < _keys.Length; i++)
            if (!_keys[i].Equals(other._keys[i])) return false;
        return true;
    }

    public override bool Equals(object? obj) => obj is GraphSignature other && Equals(other);

    public override int GetHashCode() => _hash;
}

/// <summary>
/// Whether the backward running on this thread frees device intermediates at their last use: the running tape's
/// <see cref="GradientTapeOptions.ReleaseDeviceActivationsAtLastUse"/>. Thread scoped, because the backward runners
/// (eager walk, cached delegate chain, rebindable plan) are shared across tapes; an inner tape (a checkpoint
/// recompute) sets its own and restores the outer one.
/// </summary>
internal static class ReleaseScope
{
    [ThreadStatic] private static bool t_freeDeviceActivations;

    internal static bool FreeDeviceActivations => t_freeDeviceActivations;

    /// <summary>Sets the flag for this thread's backward and returns the previous value, to pass to <see cref="Exit"/>.</summary>
    internal static bool Enter(bool freeDeviceActivations)
    {
        bool previous = t_freeDeviceActivations;
        t_freeDeviceActivations = freeDeviceActivations;
        return previous;
    }

    internal static void Exit(bool previous) => t_freeDeviceActivations = previous;
}

/// <summary>
/// Precomputed, storage-aware release schedule for progressive GPU activation reclamation.
/// Tensor objects are not allocation identities: reshape/transpose/slice views can all share
/// one storage, and a saved tensor can outlive an earlier alias's backward step. The schedule
/// therefore releases an output storage only after its final declared backward use.
/// </summary>
internal sealed class BackwardStorageReleasePlan<T>
{
    private static readonly GraphSignature s_emptySignature = new(0, Array.Empty<ProducerKey>());

    private readonly struct ReleaseCandidate
    {
        internal readonly object StorageIdentity;
        internal readonly Tensor<T> Tensor;
        internal readonly LastUseReleaseNote? Note;
        internal readonly ProducerKey? Key;   // the producer's structural identity (AutoRetainProbe)
        internal readonly bool OwnedByOp;

        internal ReleaseCandidate(object storageIdentity, Tensor<T> tensor, LastUseReleaseNote? note, ProducerKey? key,
            bool ownedByOp = false)
        {
            StorageIdentity = storageIdentity;
            Tensor = tensor;
            Note = note;
            Key = key;
            OwnedByOp = ownedByOp;
        }
    }

    private sealed class StorageUsage
    {
        internal readonly object Identity;
        internal Tensor<T>? ReleaseCandidate;
        internal int ProducerStep = -1;
        internal int LastUse;
        internal bool OwnedByOp;

        internal StorageUsage(object identity, int lastUse)
        {
            Identity = identity;
            LastUse = lastUse;
        }
    }

    private sealed class Builder
    {
        private readonly Dictionary<object, StorageUsage> _usage;

        // Tensor objects some step produced, and the tensors steps take as inputs. An input no step produced is a
        // leaf (a parameter, a caller's input); a recorded op's output can alias its storage (a reshape view of a
        // weight), and that storage belongs to the leaf, never to the graph, so it is never released. Saved state is
        // not an input: a forward op may save its own intermediate's base tensor next to a view it outputs.
        private readonly HashSet<Tensor<T>> _outputs;
        private readonly List<Tensor<T>> _reads;

        internal Builder(int stepCount)
        {
            int cap = stepCount > 0 ? stepCount : 4;
            _usage = new Dictionary<object, StorageUsage>(cap, ReferenceEqualityComparer<object>.Instance);
            _outputs = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
            _reads = new List<Tensor<T>>(cap * 2);
        }

        internal void Observe(Tensor<T>? tensor, int step, bool canRelease, bool savedState = false, bool ownedByOp = false)
        {
            if (tensor is null) return;
            if (canRelease) _outputs.Add(tensor); else if (!savedState) _reads.Add(tensor);
            object identity = tensor.StorageIdentity;
            if (!_usage.TryGetValue(identity, out var usage))
            {
                usage = new StorageUsage(identity, step);
                _usage.Add(identity, usage);
            }
            else if (step > usage.LastUse)
            {
                usage.LastUse = step;
            }

            // Only graph-produced outputs (or private op-owned saved-state containers such as MoeSaved) are owned by
            // progressive activation reclamation. Inputs that are leaves must never become releasable merely because
            // they were read.
            if (canRelease && usage.ReleaseCandidate is null)
            {
                usage.ReleaseCandidate = tensor;
                usage.ProducerStep = step;
                usage.OwnedByOp = ownedByOp;
            }
        }

        internal BackwardStorageReleasePlan<T> Build(
            int stepCount,
            Func<int, System.Reflection.MethodInfo?>? method,
            bool includeMetadata = true)
        {
            for (int i = 0; i < _reads.Count; i++)
            {
                var read = _reads[i];
                if (!_outputs.Contains(read) && _usage.TryGetValue(read.StorageIdentity, out var leafOwned))
                    leafOwned.ReleaseCandidate = null;
            }

            if (stepCount == 0)
                return new BackwardStorageReleasePlan<T>(Array.Empty<ReleaseCandidate[]?>(), s_emptySignature);

            var counts = ArrayPool<int>.Shared.Rent(stepCount);
            Array.Clear(counts, 0, stepCount);
            try
            {
                int totalCandidates = 0;
                foreach (var usage in _usage.Values)
                {
                    if (usage.ReleaseCandidate is not null)
                    {
                        counts[usage.LastUse]++;
                        totalCandidates++;
                    }
                }

                var releases = new ReleaseCandidate[]?[stepCount];
                if (totalCandidates == 0)
                    return new BackwardStorageReleasePlan<T>(releases, s_emptySignature);

                for (int i = 0; i < stepCount; i++)
                {
                    if (counts[i] != 0)
                        releases[i] = new ReleaseCandidate[counts[i]];
                }

                Array.Clear(counts, 0, stepCount);
                if (!includeMetadata || method is null)
                {
                    foreach (var usage in _usage.Values)
                    {
                        if (usage.ReleaseCandidate is null) continue;
                        int step = usage.LastUse;
                        if (releases[step] is { } slot)
                            slot[counts[step]++] = new ReleaseCandidate(usage.Identity, usage.ReleaseCandidate,
                                note: null, key: null, ownedByOp: usage.OwnedByOp);
                    }
                    return new BackwardStorageReleasePlan<T>(releases, s_emptySignature);
                }

                // A producer's structural key: its backward function, output shape and ordinal among same-keyed outputs,
                // stable across the per-step rebuilds of the same graph. The graph signature combines them all.
                var ordinals = new Dictionary<ProducerKey, int>(totalCandidates);
                var keys = new ProducerKey[totalCandidates];
                int keyIndex = 0;
                foreach (var usage in _usage.Values)
                {
                    if (usage.ReleaseCandidate is null) continue;
                    int step = usage.LastUse;
                    var producer = method(usage.ProducerStep);
                    var baseKey = new ProducerKey(producer, usage.ReleaseCandidate._shape);
                    ordinals.TryGetValue(baseKey, out int ordinal);
                    ordinals[baseKey] = ordinal + 1;
                    var key = ordinal == 0 ? baseKey : baseKey.WithOrdinal(ordinal);
                    keys[keyIndex++] = key;
                    if (releases[step] is { } slot)
                        slot[counts[step]++] = new ReleaseCandidate(usage.Identity, usage.ReleaseCandidate,
                            new LastUseReleaseNote(usage.ReleaseCandidate._shape, producer, usage.ProducerStep, method(step), step, key),
                            key, ownedByOp: usage.OwnedByOp);
                }

                return new BackwardStorageReleasePlan<T>(releases, new GraphSignature(stepCount, keys));
            }
            finally
            {
                ArrayPool<int>.Shared.Return(counts);
            }
        }
    }

    private struct SavedUseVisitor : ISavedStateOwnedTensorVisitor
    {
        private readonly Builder _builder;
        private readonly int _step;

        internal SavedUseVisitor(Builder builder, int step)
        {
            _builder = builder;
            _step = step;
        }

        public void Visit(ITensorStorageLeaseSource tensor)
        {
            if (tensor is Tensor<T> typed)
                _builder.Observe(typed, _step, canRelease: false, savedState: true);
        }

        public void VisitOwned(ITensorStorageLeaseSource tensor)
        {
            if (tensor is Tensor<T> typed)
                _builder.Observe(typed, _step, canRelease: true, savedState: true, ownedByOp: true);
        }
    }

    private readonly ReleaseCandidate[]?[] _releasesAfterStep;
    private readonly GraphSignature _signature;
    private int _lastStep = int.MaxValue;   // a step index not above the last one starts a new backward run
    private bool _probing;

    private BackwardStorageReleasePlan(ReleaseCandidate[]?[] releasesAfterStep, GraphSignature signature)
    {
        _releasesAfterStep = releasesAfterStep;
        _signature = signature;
    }

    internal static BackwardStorageReleasePlan<T> Create(BackwardStep<T>[] steps, int count)
    {
        var builder = new Builder(count);
        for (int i = 0; i < count; i++)
        {
            ref var step = ref steps[i];
            builder.Observe(step.Output, i, canRelease: true);
            if (step.Inputs is not null)
            {
                for (int j = 0; j < step.Inputs.Length; j++)
                    builder.Observe(step.Inputs[j], i, canRelease: false);
            }

            var visitor = new SavedUseVisitor(builder, i);
            SavedStateTensorTraversal.VisitWithOwnership(step.SavedState, ref visitor);
        }
        return builder.Build(count, i => steps[i].Backward?.Method);
    }

    internal static BackwardStorageReleasePlan<T> Create(
        TapeEntryArena<T> entries,
        int[] executionOrder)
    {
        var builder = new Builder(executionOrder.Length);
        for (int step = 0; step < executionOrder.Length; step++)
        {
            ref var entry = ref entries[executionOrder[step]];
            builder.Observe(entry.Output, step, canRelease: true);
            if (entry.InputsOverflow is not null)
            {
                for (int j = 0; j < entry.InputsOverflow.Length; j++)
                    builder.Observe(entry.InputsOverflow[j], step, canRelease: false);
            }
            else
            {
                builder.Observe(entry.Input0, step, canRelease: false);
                if (entry.InputCount >= 2)
                    builder.Observe(entry.Input1, step, canRelease: false);
                if (entry.InputCount >= 3)
                    builder.Observe(entry.Input2, step, canRelease: false);
            }

            var visitor = new SavedUseVisitor(builder, step);
            SavedStateTensorTraversal.VisitWithOwnership(entry.SavedState, ref visitor);
        }
        bool includeMetadata = ReleaseScope.FreeDeviceActivations;
        return builder.Build(
            executionOrder.Length,
            includeMetadata ? i => entries[executionOrder[i]].Backward?.Method : null,
            includeMetadata);
    }

    /// <summary>
    /// Invalidates storages whose final backward use is the completed step. A changed storage
    /// identity means replay rebinding invalidated the precomputed proof; fail closed by retaining
    /// that activation rather than risking premature release.
    /// </summary>
    internal void ReleaseAfterStep(
        int step,
        DirectGpuTensorEngine engine,
        HashSet<object> protectedStorages,
        bool persistentTape = false)
    {
        // Higher-order AD (createGraph: true) records new differentiable ops during backward whose own backward pass
        // may read forward activations saved by this first backward; keep them intact until the outer tape finishes.
        if (DifferentiableOps._isBackwardCreateGraph) return;
        var candidates = _releasesAfterStep[step];
        if (!ReleaseScope.FreeDeviceActivations)
        {
            // The tape did not opt in (GradientTapeOptions.ReleaseDeviceActivationsAtLastUse): a device-only
            // intermediate stays readable while it is held, as PyTorch keeps a tensor Python still references, and goes
            // back to the collector's reclaim; one with a host copy is only uncached. Private op-owned saved tensors
            // (e.g. MoeSaved's 8 internal device intermediates) are never held by any caller and are freed immediately
            // on non-persistent tapes where no second backward can run.
            if (candidates is null) return;
            for (int i = 0; i < candidates.Length; i++)
            {
                var candidate = candidates[i];
                if (protectedStorages.Contains(candidate.StorageIdentity)) continue;
                if (!ReferenceEquals(candidate.Tensor.StorageIdentity, candidate.StorageIdentity)) continue;
                engine.ReleaseDeadActivation(candidate.Tensor, candidate.Note,
                    freeDeviceStorage: candidate.OwnedByOp && !persistentTape);
            }
            return;
        }
        if (step <= _lastStep)
        {
            // A nested opted-in backward walk (e.g. a custom recompute inside an outer step's Backward delegate)
            // frees its private recomputed activations immediately rather than opening a quarantine window.
            _probing = DifferentiableOps.IsInsideBackwardStep ? false : AutoRetainProbe.BeginRun(_signature);
        }
        _lastStep = step;
        if (candidates is null) return;
        for (int i = 0; i < candidates.Length; i++)
        {
            var candidate = candidates[i];
            if (protectedStorages.Contains(candidate.StorageIdentity)) continue;
            if (!ReferenceEquals(candidate.Tensor.StorageIdentity, candidate.StorageIdentity)) continue;
            if (!candidate.OwnedByOp && candidate.Key is { } candidateKey && AutoRetainProbe.IsRetained(candidateKey)) continue;   // read after backward on a probe run: kept
            // Dead after this step: never download it (materializing moved ~0.6 GB device-to-host per training step
            // on a 26.8M-parameter LM). Private op-owned saved tensors (OwnedByOp) cannot be read by external callers,
            // so skip the probe quarantine window and reclaim immediately on the first run too.
            if (!candidate.OwnedByOp && _probing && candidate.Key is { } probeKey)
            {
                var tensor = candidate.Tensor;
                var note = candidate.Note;
                var weak = new WeakReference<Tensor<T>>(tensor);   // the quarantine must not keep it alive
                // The value quarantined, not whatever the tensor holds when the window closes: a write after backward
                // (IEngine.TensorCopy into it) reports no read, yet the tensor then holds the caller's new value, which
                // the old entry must not free.
                // Weakly too: a dropped tensor's storage (and its device buffer) must not live until the window closes.
                // A live tensor keeps its storage alive, so a rebind is still told apart.
                var storage = new WeakReference<object>(tensor.StorageIdentity);
                int version = tensor.Version, deviceVersion = tensor.GpuCacheVersion;
                AutoRetainProbe.Quarantine(_signature, tensor.DataVector, tensor.GetBackingArrayForCacheLookupUnsafe(),
                    probeKey, () =>
                    {
                        if (!weak.TryGetTarget(out var held)) return;
                        if (!storage.TryGetTarget(out var quarantinedStorage)
                            || !ReferenceEquals(held.StorageIdentity, quarantinedStorage) || held.Version != version
                            || held.GpuCacheVersion != deviceVersion)
                            return;
                        // Retained after its backward (GradientTape.Retain): the tape's dispose kept it, so must this.
                        if (Helpers.HostSync.IsRetained(held.DataVector)
                            || (held.GetBackingArrayForCacheLookupUnsafe() is { } heldArray && Helpers.HostSync.IsRetained(heldArray)))
                            return;
                        engine.ReleaseDeadActivation(held, note);
                    });
                continue;
            }
            engine.ReleaseDeadActivation(candidate.Tensor, candidate.Note);
        }
    }

    internal bool IsStorageScheduledAfterStep(Tensor<T> tensor, int step)
    {
        var candidates = _releasesAfterStep[step];
        if (candidates is null) return false;
        object identity = tensor.StorageIdentity;
        for (int i = 0; i < candidates.Length; i++)
        {
            if (ReferenceEquals(candidates[i].StorageIdentity, identity)) return true;
        }
        return false;
    }
}

/// <summary>
/// Per-backward-walk GPU activation and intermediate-gradient release state, bundled into a single optional handle
/// (mirroring <see cref="BackwardRecycler{T}"/> on CPU) so backward runners avoid correlated null checks across steps.
/// </summary>
internal sealed class GpuBackwardRelease<T>
{
    private readonly DirectGpuTensorEngine _engine;
    private readonly HashSet<object> _protectedStorages;
    private readonly BackwardStorageReleasePlan<T>? _plan;
    private readonly DeviceGradientReleaser<T>? _gradientReleaser;
    private readonly bool _persistentTape;

    private GpuBackwardRelease(
        DirectGpuTensorEngine engine,
        HashSet<object> protectedStorages,
        BackwardStorageReleasePlan<T>? plan,
        DeviceGradientReleaser<T>? gradientReleaser,
        bool persistentTape = false)
    {
        _engine = engine;
        _protectedStorages = protectedStorages;
        _plan = plan;
        _gradientReleaser = gradientReleaser;
        _persistentTape = persistentTape;
    }

    internal static GpuBackwardRelease<T>? Begin(
        IEngine engine,
        BackwardStorageReleasePlan<T>? plan,
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources,
        IReadOnlyCollection<Tensor<T>>? retainedTensors,
        bool persistentTape = false)
    {
        var gpuEngine = engine.As<DirectGpuTensorEngine>();
        if (gpuEngine is null) return null;
        var protectedStorages = BuildProtectedStorages(loss, sources, retainedTensors);
        return new GpuBackwardRelease<T>(gpuEngine, protectedStorages, plan, gradientReleaser: null, persistentTape);
    }

    internal static GpuBackwardRelease<T>? BeginChain(
        IEngine engine,
        BackwardStorageReleasePlan<T>? plan,
        BackwardStep<T>[] steps,
        int stepCount,
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources,
        IReadOnlyCollection<Tensor<T>>? retainedTensors,
        bool persistentTape = false)
    {
        var gpuEngine = engine.As<DirectGpuTensorEngine>();
        if (gpuEngine is null) return null;
        var protectedStorages = BuildProtectedStorages(loss, sources, retainedTensors);
        var gradientReleaser = sources is not null && !DifferentiableOps._isBackwardCreateGraph
            ? new DeviceGradientReleaser<T>(steps, stepCount, protectedStorages, loss, sources, retainedTensors)
            : null;
        return new GpuBackwardRelease<T>(gpuEngine, protectedStorages, plan, gradientReleaser, persistentTape);
    }

    internal static GpuBackwardRelease<T>? BeginEntries(
        IEngine engine,
        BackwardStorageReleasePlan<T>? plan,
        TapeEntryArena<T> entries,
        int[] executionOrder,
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources,
        IReadOnlyCollection<Tensor<T>>? retainedTensors,
        bool persistentTape = false)
    {
        var gpuEngine = engine.As<DirectGpuTensorEngine>();
        if (gpuEngine is null) return null;
        var effectivePlan = plan ?? BackwardStorageReleasePlan<T>.Create(entries, executionOrder);
        var protectedStorages = BuildProtectedStorages(loss, sources, retainedTensors);
        var gradientReleaser = sources is not null && !DifferentiableOps._isBackwardCreateGraph
            ? new DeviceGradientReleaser<T>(entries, executionOrder, protectedStorages, loss, sources, retainedTensors)
            : null;
        return new GpuBackwardRelease<T>(gpuEngine, protectedStorages, effectivePlan, gradientReleaser, persistentTape);
    }

    internal static GpuBackwardRelease<T>? BeginRebound(
        IEngine engine,
        TapeEntryArena<T> currentEntries,
        int[] indices,
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources,
        IReadOnlyCollection<Tensor<T>>? retainedTensors)
        => BeginEntries(engine, plan: null, currentEntries, indices, loss, sources, retainedTensors, persistentTape: false);

    internal TensorScope? BeginStepScope()
        => DifferentiableOps._isBackwardCreateGraph ? null : TensorScope.Begin();

    internal static void FinishStepScope(
        TensorScope stepScope,
        Dictionary<Tensor<T>, Tensor<T>> grads,
        ref TapeEntry<T> entry,
        bool opaque,
        List<Tensor<T>>? outerWrites,
        List<Tensor<T>>? stepWrites)
    {
        if (opaque)
        {
            foreach (var published in grads.Values)
                if (published is not null) stepScope.Keep(published);
        }
        if (entry.InputsOverflow is { } overflow)
        {
            foreach (var input in overflow)
                if (input is not null && grads.TryGetValue(input, out var inputGrad) && inputGrad is not null)
                    stepScope.Keep(inputGrad);
        }
        else
        {
            if (entry.Input0 is not null && grads.TryGetValue(entry.Input0, out var g0) && g0 is not null)
                stepScope.Keep(g0);
            if (entry.InputCount >= 2 && entry.Input1 is not null && grads.TryGetValue(entry.Input1, out var g1) && g1 is not null)
                stepScope.Keep(g1);
            if (entry.InputCount >= 3 && entry.Input2 is not null && grads.TryGetValue(entry.Input2, out var g2) && g2 is not null)
                stepScope.Keep(g2);
        }
        var written = DifferentiableOps.BackwardStepGradientWrites<T>.Swap(outerWrites) ?? stepWrites;
        if (written is not null)
        {
            foreach (var key in written)
                if (grads.TryGetValue(key, out var writtenGrad) && writtenGrad is not null)
                    stepScope.Keep(writtenGrad);
        }
        stepWrites?.Clear();
        stepScope.Dispose();
    }

    internal void ReleaseAfterStep(int step)
        => _plan?.ReleaseAfterStep(step, _engine, _protectedStorages, _persistentTape);

    internal void AfterCompletedStep(Dictionary<Tensor<T>, Tensor<T>> grads, Tensor<T> stepOutput, int step,
        Tensor<T>[] inputs, bool opaque)
    {
        _gradientReleaser?.Observe(grads, inputs, opaque);
        _gradientReleaser?.AfterStep(grads, stepOutput, _engine);
        _plan?.ReleaseAfterStep(step, _engine, _protectedStorages, _persistentTape);
    }

    internal void AfterCompletedEntry(Dictionary<Tensor<T>, Tensor<T>> grads, ref TapeEntry<T> entry, int step, bool opaque)
    {
        _gradientReleaser?.ObserveEntry(grads, ref entry, opaque);
        _gradientReleaser?.AfterStep(grads, entry.Output, _engine);
        _plan?.ReleaseAfterStep(step, _engine, _protectedStorages, _persistentTape);
    }

    private struct ForwardDataVectorVisitor : ISavedStateTensorVisitor
    {
        private readonly HashSet<object> _kept;
        internal ForwardDataVectorVisitor(HashSet<object> kept) => _kept = kept;
        public void Visit(ITensorStorageLeaseSource tensor)
        {
            if (tensor is Tensor<T> typed) _kept.Add(typed.DataVector);
        }
    }

    internal static void ReleaseDroppedGradientsFromEntries(
        IEngine engine,
        TapeEntryArena<T> entries,
        int entryCount,
        Dictionary<Tensor<T>, Tensor<T>> grads,
        Dictionary<Tensor<T>, Tensor<T>> filtered,
        Tensor<T> loss,
        IReadOnlyCollection<Tensor<T>>? retainGrad)
    {
        if (DifferentiableOps._isBackwardCreateGraph || !engine.TryGet<DirectGpuTensorEngine>(out var gpu))
            return;

        List<Tensor<T>>? dropped = null;
        foreach (var pair in grads)
        {
            if (!filtered.ContainsKey(pair.Key) && pair.Value is not null)
                (dropped ??= new List<Tensor<T>>()).Add(pair.Value);
        }
        if (dropped is null || dropped.Count == 0) return;

        var kept = new HashSet<object>(ReferenceEqualityComparer<object>.Instance)
        {
            loss.DataVector
        };
        int count = Math.Min(entryCount, entries.Count);
        for (int i = 0; i < count; i++)
        {
            ref var entry = ref entries[i];
            if (entry.Output is { } o) kept.Add(o.DataVector);
            if (entry.InputsOverflow is { } overflow)
            {
                foreach (var inp in overflow)
                    if (inp is not null) kept.Add(inp.DataVector);
            }
            else
            {
                if (entry.Input0 is { } a) kept.Add(a.DataVector);
                if (entry.InputCount >= 2 && entry.Input1 is { } b) kept.Add(b.DataVector);
                if (entry.InputCount >= 3 && entry.Input2 is { } c) kept.Add(c.DataVector);
            }
            var visitor = new ForwardDataVectorVisitor(kept);
            SavedStateTensorTraversal.Visit(entry.SavedState, ref visitor);
        }
        foreach (var gradient in filtered.Values)
            if (gradient is not null) kept.Add(gradient.DataVector);
        if (retainGrad is not null)
        {
            foreach (var t in retainGrad)
                if (t.Grad is { } g) kept.Add(g.DataVector);
        }

        var released = new HashSet<object>(ReferenceEqualityComparer<object>.Instance);
        foreach (var gradient in dropped)
        {
            var storage = gradient.DataVector;
            if (kept.Contains(storage) || !released.Add(storage)) continue;
            gpu.ReleaseDeadDeviceStorage(gradient, afterQueuedWork: true);
        }
    }

    private static HashSet<object> BuildProtectedStorages(
        Tensor<T> loss,
        IReadOnlyList<Tensor<T>>? sources,
        IReadOnlyCollection<Tensor<T>>? retainedTensors)
    {
        var protectedStorages = new HashSet<object>(ReferenceEqualityComparer<object>.Instance)
        {
            loss.StorageIdentity
        };
        if (sources is not null)
            foreach (var source in sources) protectedStorages.Add(source.StorageIdentity);
        if (retainedTensors is not null)
            foreach (var retained in retainedTensors) protectedStorages.Add(retained.StorageIdentity);
        return protectedStorages;
    }
}
