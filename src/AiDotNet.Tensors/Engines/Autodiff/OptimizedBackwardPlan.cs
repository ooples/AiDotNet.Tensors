using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Optimized backward execution plan that applies CSE and algebraic simplifications.
/// Replaces CompiledBackwardGraph.Execute() when optimizations are beneficial.
///
/// Key optimizations:
/// 1. BackwardCSEPass caches transposes across layers (eliminates redundant A^T computations)
/// 2. Transposed BLAS GEMM via TryGemmEx (eliminates transpose tensor allocation)
/// 3. Inline bias gradient reduction (eliminates ReduceSum engine call overhead)
/// 4. Pre-analyzed graph structure determines which optimizations to apply
/// </summary>
internal sealed class OptimizedBackwardPlan<T>
{
    private readonly TapeEntryArena<T> _entries;
    private readonly int _entryCount;
    private readonly int[] _reachableIndices;
    private readonly Tensor<T> _loss;
    private readonly Tensor<T>[]? _sources;
    private readonly IEngine _engine;
    private readonly GradientAccumulationPrecision _accumulationPrecision;
    private BackwardStorageReleasePlan<T>? _storageReleasePlan;

    /// <summary>
    /// Optional reference to the owning tape's RetainGrad set. Same parity rule
    /// as <see cref="CompiledBackwardGraph{T}"/> — when a user marks a tensor
    /// with <see cref="GradientTape{T}.RetainGrad"/>, its <c>.Grad</c> must
    /// survive the cleanup phase below.
    /// </summary>
    private readonly HashSet<Tensor<T>>? _retainGrad;

    // Issue #433 phase-2: scratch buffers for GetInputsArrayInto, populated
    // at the top of Execute() and reused across all entries in the inner loop.
    private Tensor<T>[]? _inputsBuf1;
    private Tensor<T>[]? _inputsBuf2;
    private Tensor<T>[]? _inputsBuf3;

    internal OptimizedBackwardPlan(
        TapeEntryArena<T> entries,
        int[] reachableIndices,
        Tensor<T> loss,
        Tensor<T>[]? sources,
        IEngine engine,
        BackwardAnalysis analysis,
        HashSet<Tensor<T>>? retainGrad = null,
        GradientAccumulationPrecision accumulationPrecision = GradientAccumulationPrecision.Float32)
    {
        _entries = entries;
        _entryCount = entries.Count;
        _reachableIndices = reachableIndices;
        _loss = loss;
        _sources = sources;
        _engine = engine;
        _accumulationPrecision = accumulationPrecision;
        _retainGrad = retainGrad;
        _ = analysis; // Retained for future backward optimization passes
    }

    /// <summary>
    /// Executes the optimized backward. Uses CSE to cache transposes and
    /// transposed BLAS GEMM for MatMul backward operations.
    /// </summary>
    internal Dictionary<Tensor<T>, Tensor<T>> Execute()
    {
        using var accumulationScope = new GradientAccumulationPrecisionScope(_accumulationPrecision);
        var numOps = MathHelper.GetNumericOperations<T>();
        var cse = new BackwardCSEPass<T>(_engine);

        // Assign grad indices
        int gradIndexCount = 0;
        foreach (int i in _reachableIndices)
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

        var indexedGrads = new object?[gradIndexCount];
        DifferentiableOps.SetIndexedGrads(indexedGrads);

        var grads = new Dictionary<Tensor<T>, Tensor<T>>(
            Math.Min(gradIndexCount + 1, 1024),
            ReferenceEqualityComparer<Tensor<T>>.Instance);

        // Seed
        Tensor<T> seedGrad;
        if (DeviceLossSeed.TryCreate(_engine, _loss, out var deviceSeed))
            seedGrad = deviceSeed;
        else if (_loss.Length == 1)
            seedGrad = new Tensor<T>(new[] { numOps.One }, (int[])_loss._shape.Clone());
        else
        {
            var onesData = new T[_loss.Length];
            for (int j = 0; j < onesData.Length; j++) onesData[j] = numOps.One;
            seedGrad = new Tensor<T>(onesData, _loss._shape);
        }
        grads[_loss] = seedGrad;
        if (_loss._gradIndex >= 0) indexedGrads[_loss._gradIndex] = seedGrad;

        // Thread-local scratch buffers for GetInputsArrayInto (issue #433
        // phase-2). Acquired once outside the entry loop; reused across all
        // ~600 entries on SenseVoice. Same buffers CompiledBackwardGraph
        // uses — they're per-T thread-local so the two execute paths share
        // them safely (the buffers don't carry state across calls).
        var inputsBuf1 = BackwardInputBuffers<T>.Get1();
        var inputsBuf2 = BackwardInputBuffers<T>.Get2();
        var inputsBuf3 = BackwardInputBuffers<T>.Get3();
        _inputsBuf1 = inputsBuf1;
        _inputsBuf2 = inputsBuf2;
        _inputsBuf3 = inputsBuf3;

        // Reclaim graph-owned activation storages and intermediate/dead dw gradients progressively
        // after their final declared backward use. Loss/source/retain-grad storages remain protected.
        // Lazily build _storageReleasePlan only on GPU engines so CPU backwards avoid per-step plan/dictionary/note allocations.
        var gpuRelease = _engine.Is<DirectGpuTensorEngine>()
            ? GpuBackwardRelease<T>.BeginEntries(
                _engine,
                _storageReleasePlan ??= BackwardStorageReleasePlan<T>.Create(_entries, _reachableIndices),
                _entries, _reachableIndices, _loss, _sources, _retainGrad, persistentTape: true)
            : null;
        var stepWrites = gpuRelease is not null ? new List<Tensor<T>>() : null;

        try
        {
            for (int executionStep = 0; executionStep < _reachableIndices.Length; executionStep++)
            {
                int i = _reachableIndices[executionStep];
                ref var entry = ref _entries[i];

                if (!DifferentiableOps.IsGradientRequired(entry.Output))
                {
                    gpuRelease?.ReleaseAfterStep(executionStep);
                    continue;
                }
                if (!grads.TryGetValue(entry.Output, out var gradOutput))
                {
                    gpuRelease?.ReleaseAfterStep(executionStep);
                    continue;
                }

                entry.ValidateInputVersions();

                bool opaque = entry.Backward.Method.DeclaringType != typeof(BackwardFunctions<T>);
                var stepScope = gpuRelease?.BeginStepScope();
                var outerWrites = stepWrites is not null
                    ? DifferentiableOps.BackwardStepGradientWrites<T>.Swap(stepWrites)
                    : null;
                var previousAccumulatorOwners = DifferentiableOps.BeginBackwardStep<T>();
                try
                {
                    // Try optimized path for MatMul operations; otherwise run the original backward function.
                    if (!TryOptimizedMatMulBackward(ref entry, gradOutput, cse, grads))
                    {
                        // Phase A (#338) timing wrapper records per-op ticks when
                        // AIDOTNET_BWD_TIMING=1.
                        //
                        // Issue #433 phase-2: GetInputsArrayInto with thread-local
                        // scratch buffers eliminates the per-entry array allocation
                        // GetInputsArray() previously paid. Buffers acquired once
                        // before the loop, reused across all entries; same buffers
                        // CompiledBackwardGraph.Execute uses.
                        var inputsArray = entry.GetInputsArrayInto(inputsBuf1, inputsBuf2, inputsBuf3);
                        long _bwdStart = BackwardTiming.Enabled ? System.Diagnostics.Stopwatch.GetTimestamp() : 0;
                        entry.Backward(gradOutput, inputsArray, entry.Output,
                            entry.SavedState ?? Array.Empty<object>(), _engine, grads);
                        if (BackwardTiming.Enabled)
                            BackwardTiming.Record(entry.Backward.Method.Name, System.Diagnostics.Stopwatch.GetTimestamp() - _bwdStart);
                    }
                }
                finally
                {
                    DifferentiableOps.EndBackwardStep(previousAccumulatorOwners);
                    if (stepScope is not null)
                        GpuBackwardRelease<T>.FinishStepScope(stepScope, grads, ref entry, opaque, outerWrites, stepWrites);
                }

                gpuRelease?.AfterCompletedEntry(grads, ref entry, executionStep, opaque);
            }
        }
        finally
        {
            cse.Clear();
            DifferentiableOps.ClearIndexedGrads();
            // Issue #433 phase-2: clear thread-local input buffers (see
            // CompiledBackwardGraph.Execute for the leak-test rationale).
            BackwardInputBuffers<T>.Clear();

            // The optimized walk intentionally skips eliminated entries, but those
            // entries acquired saved-state pins when recorded. Balance the complete
            // construction-time range; the per-entry ownership bit prevents replay
            // or an outer compiled cleanup from releasing the same pin twice.
            int releaseCount = Math.Min(_entryCount, _entries.Count);
            for (int i = 0; i < releaseCount; i++)
            {
                ref var entry = ref _entries[i];
                DifferentiableOps.UnpinSavedStateTensors<T>(ref entry);
            }

            // Parity with CompiledBackwardGraph.Execute's finally block:
            // a consumer-side cache that retains a forward intermediate
            // (e.g. a layer's `_lastInput`) would otherwise pin one full
            // backward's worth of gradient tensors across successive
            // Execute calls when this optimized path is taken (the default
            // when TensorCodecOptions.EnableAlgebraicBackward is on).
            // Same RetainGrad / sourceSet preservation rule used by the
            // non-optimized path so behavior is consistent.
            HashSet<Tensor<T>>? sourceSet = null;
            if (_sources is not null)
            {
                sourceSet = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
                foreach (var s in _sources) sourceSet.Add(s);
            }

            // Pool-return gating: createGraph=true keeps the recorded backward
            // ops alive past this cleanup; skipping pool-return on that path
            // matches ComputeGradientsViaGraphCore's behaviour.
            bool canPoolNodes = !DifferentiableOps._isBackwardCreateGraph;

            // Issue #283 parity: pre-collect intermediates owned by this plan.
            // Used by CleanupInput below to decide whether an input is an
            // intermediate (clear GradFn/Grad) or a leaf (preserve .Grad).
            var intermediates = new HashSet<Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
            foreach (int j in _reachableIndices)
            {
                var o = _entries[j].Output;
                if (o is not null) intermediates.Add(o);
            }

            foreach (int i in _reachableIndices)
            {
                ref var e = ref _entries[i];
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
                    foreach (var inp in e.InputsOverflow)
                    {
                        inp._gradIndex = -1;
                        inp._pinnedByTape = false;
                    }
                }
                // e.Output is always a graph intermediate; inputs may be
                // leaves (parameters) so we don't touch their .Grad here.
                // GradFn cleanup parity with the recording path — see the
                // matching comment in CompiledBackwardGraph.Execute.
                bool keepGrad =
                    (sourceSet?.Contains(e.Output) == true)
                    || (_retainGrad is not null && _retainGrad.Contains(e.Output));
                // Issue #283: capture the GradNode before nulling so it can
                // be pool-returned. Parity with ComputeGradientsViaGraphCore's
                // GradNodePool<T>.Return call.
                var node = e.Output.GradFn;
                e.Output.GradFn = null;
                if (!keepGrad) e.Output.Grad = null;
                if (canPoolNodes && node is not null)
                {
                    GradNodePool<T>.Return(node);
                }

                // Issue #283 parity: clear input-side back-pointers too.
                CleanupInput(e.Input0, intermediates, sourceSet, canPoolNodes);
                if (e.InputCount >= 2) CleanupInput(e.Input1, intermediates, sourceSet, canPoolNodes);
                if (e.InputCount >= 3) CleanupInput(e.Input2, intermediates, sourceSet, canPoolNodes);
                if (e.InputsOverflow is not null)
                {
                    foreach (var inp in e.InputsOverflow)
                        CleanupInput(inp, intermediates, sourceSet, canPoolNodes);
                }
            }
        }

        if (_sources is not null)
        {
            var filtered = new Dictionary<Tensor<T>, Tensor<T>>(ReferenceEqualityComparer<Tensor<T>>.Instance);
            foreach (var source in _sources)
            {
                if (grads.TryGetValue(source, out var grad))
                    filtered[source] = grad;
            }
            GpuBackwardRelease<T>.ReleaseDroppedGradientsFromEntries(
                _engine, _entries, _entryCount, grads, filtered, _loss, _retainGrad);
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
        if (!intermediates.Contains(t)) return;
        var inNode = t.GradFn;
        t.GradFn = null;
        if (canPoolNodes && inNode is not null) GradNodePool<T>.Return(inNode);
        bool keep = (sourceSet?.Contains(t) == true)
                    || (_retainGrad is not null && _retainGrad.Contains(t));
        if (!keep) t.Grad = null;
    }

    /// <summary>
    /// Tries to handle MatMul backward using CSE-cached transposed BLAS.
    /// Returns true if handled, false to fall through to default.
    /// </summary>
    private bool TryOptimizedMatMulBackward(
        ref TapeEntry<T> entry,
        Tensor<T> gradOutput,
        BackwardCSEPass<T> cse,
        Dictionary<Tensor<T>, Tensor<T>> grads)
    {
        if (entry.OperationName != "TensorMatMul")
            return false;

        if (entry.Input0 == null || entry.InputCount < 2 || entry.Input1 == null)
            return false;

        if (entry.Input0.Rank != 2 || entry.Input1.Rank != 2)
            return false;

        // dL/dA = gradOutput @ B^T (CSE-cached transposed BLAS)
        var gradA = cse.MatMulTransposeRight(gradOutput, entry.Input1);
        DifferentiableOps.AccumulateGrad(grads, entry.Input0, gradA, _engine);

        // dL/dB = A^T @ gradOutput (CSE-cached transposed BLAS)
        var gradB = cse.MatMulTransposeLeft(entry.Input0, gradOutput);
        DifferentiableOps.AccumulateGrad(grads, entry.Input1, gradB, _engine);

        return true;
    }

    /// <summary>
    /// Creates an OptimizedBackwardPlan if the analysis shows optimization potential.
    /// Returns null if the standard path would be equivalent or faster.
    /// </summary>
    internal static OptimizedBackwardPlan<T>? TryCreate(
        TapeEntryArena<T> entries,
        int[] reachableIndices,
        Tensor<T> loss,
        Tensor<T>[]? sources,
        IEngine engine,
        HashSet<Tensor<T>>? retainGrad = null,
        GradientAccumulationPrecision accumulationPrecision = GradientAccumulationPrecision.Float32)
    {
        var analysis = SymbolicBackwardGraphBuilder.Analyze(entries, reachableIndices);

        if (!analysis.CanBenefit)
            return null;

        return new OptimizedBackwardPlan<T>(
            entries, reachableIndices, loss, sources, engine, analysis, retainGrad, accumulationPrecision);
    }
}
