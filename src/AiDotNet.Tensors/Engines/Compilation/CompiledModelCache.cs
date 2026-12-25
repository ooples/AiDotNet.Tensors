using System.Collections.Concurrent;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Caches compiled inference and training plans keyed by input shape and CPU product precision.
/// Automatically recompiles when input dimensions change.
///
/// Thread-safe: uses ConcurrentDictionary and locking for safe concurrent access.
/// GraphMode/AutoTracer are thread-local, but this cache may be shared across threads.
///
/// Usage:
///   var cache = new CompiledModelCache&lt;float&gt;();
///   var output = cache.GetOrCompileInference(input._shape, () => model.Forward(input));
/// </summary>
public sealed class CompiledModelCache<T> : IDisposable
{
    // A cache's forward can call a CpuEngine other than the ambient one. The trace identifies
    // the engine, so match each cached variant against that engine's current precision scope.
    private sealed class PrecisionCache<TValue> where TValue : class
    {
        private readonly ConcurrentDictionary<(long Shape, int Precision), (IEngine Engine, TValue Value)> _entries = new();

        // 0: FP32 products; 1 + format: a BF16 or FP16 CPU autocast scope.
        private static int PrecisionOf(IEngine engine) =>
            typeof(T) == typeof(float) && engine.TryGet<CpuEngine>(out var cpu) && cpu.CpuReducedProductFormat<T>() is { } format
                ? 1 + (int)format : 0;

        internal bool TryGetValue(long shape, out TValue value) => TryGetValue(shape, out value, out _);

        internal bool TryGetValue(long shape, out TValue value, out IEngine engine)
        {
            for (int precision = 0; precision <= 2; precision++)
            {
                if (_entries.TryGetValue((shape, precision), out var entry) && PrecisionOf(entry.Engine) == precision)
                {
                    value = entry.Value;
                    engine = entry.Engine;
                    return true;
                }
            }
            value = null!;
            engine = null!;
            return false;
        }

        // Writes and invalidation are serialized by the owning cache's compile lock.
        internal TValue? Set(long shape, IEngine engine, TValue value)
        {
            var key = (shape, PrecisionOf(engine));
            _entries.TryGetValue(key, out var previous);
            _entries[key] = (engine, value);
            return previous.Value;
        }

        internal IEnumerable<TValue> Values
        {
            get
            {
                var list = new List<TValue>(_entries.Count);
                foreach (var kv in _entries)
                    list.Add(kv.Value.Value);
                return list;
            }
        }
        // Public on this private type (no API surface): diagnostics and consumers' tests count the cached plans
        // through reflection by the plain property name, as they did when the caches were ConcurrentDictionary fields.
        public int Count => _entries.Count;
        internal void Clear() => _entries.Clear();
    }

    private readonly PrecisionCache<ICompiledPlan<T>> _inferencePlans = new();
    private readonly PrecisionCache<ICompiledPlan<T>> _ownedInputPlans = new();
    private readonly PrecisionCache<ICompiledTrainingPlan<T>> _trainingPlans = new();
    private readonly object _compileLock = new();
    private bool _disposed;

    /// <summary>
    /// Gets a cached inference plan for the given input shape, or compiles a new one.
    /// The forward function is traced once on cache miss and compiled into an optimized plan.
    /// </summary>
    /// <param name="inputShape">Shape of the input tensor (used as cache key).</param>
    /// <param name="forward">
    /// The forward pass to trace. Must return the tensor the caller intends as
    /// the model's output. The returned tensor is what <c>plan.Execute()</c>
    /// will yield on every replay — the compile step uses it as the explicit
    /// final output, so a forward ending in a pure-view op
    /// (<c>Reshape</c> on contiguous data, <c>Squeeze</c>, ...) or with
    /// host-side control flow behaves correctly (issue #228).
    /// </param>
    /// <returns>The compiled inference plan.</returns>
    public ICompiledPlan<T> GetOrCompileInference(int[] inputShape, Func<Tensor<T>> forward)
    {
        long key = ComputeShapeKey(inputShape);
        if (_inferencePlans.TryGetValue(key, out var cached) && cached.IsValid(inputShape))
            return cached;

        lock (_compileLock)
        {
            // Double-check after acquiring lock
            if (_inferencePlans.TryGetValue(key, out cached) && cached.IsValid(inputShape))
                return cached;

            // Trace the forward pass under GraphMode and compile.
            // The forward function is called once to trace the graph — on subsequent calls
            // the caller must invoke plan.Execute() with current data in the input tensors.
            using var scope = GraphMode.EnableInference();
            var explicitOutput = forward();
            ThrowIfForwardRecordedNothing(scope, explicitOutput);
            var plan = scope.CompileInference<T>(explicitOutput, inputShape);

            _inferencePlans.Set(key, scope.Engine, plan)?.Dispose();
            return plan;
        }
    }

    // Feeds a cached plan this call's inputs. A plan whose input slot can no longer be written in place (the caller
    // cloned the slot tensor after compiling, so it now shares storage copy-on-write) refuses rather than replaying the
    // first input's data; the caller then recompiles on the miss path, which replaces the cached plan.
    private static bool TryRebind(ICompiledPlan<T> plan, Tensor<T>[] inputs)
    {
        try
        {
            plan.SetInputs(inputs);
            return true;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    /// <summary>
    /// Gets a cached inference plan, rebinding the input tensor on cache hit.
    /// On cache miss, the forward function is traced and the input tensor is captured.
    /// On cache hit, the new input's data is copied into the plan's captured input
    /// tensor so the compiled plan sees the current batch.
    /// </summary>
    /// <param name="input">The input tensor. Its data is copied into the plan on cache hit.</param>
    /// <param name="forward">
    /// The forward pass to trace (called once on cache miss). Must return the
    /// tensor the caller intends as the model's output — see the other
    /// overload for details on issue #228.
    /// </param>
    /// <returns>The compiled inference plan.</returns>
    public ICompiledPlan<T> GetOrCompileInference(Tensor<T> input, Func<Tensor<T>> forward)
    {
        long key = ComputeShapeKey(input._shape);
        if (_inferencePlans.TryGetValue(key, out var cached) && cached.IsValid(input._shape) && TryRebind(cached, new[] { input }))
            return cached;

        lock (_compileLock)
        {
            // Double-check after acquiring lock
            if (_inferencePlans.TryGetValue(key, out cached) && cached.IsValid(input._shape) && TryRebind(cached, new[] { input }))
                return cached;

            using var scope = GraphMode.EnableInference();
            var explicitOutput = forward();
            ThrowIfForwardRecordedNothing(scope, explicitOutput);
            var plan = scope.CompileInference<T>(explicitOutput, input);

            _inferencePlans.Set(key, scope.Engine, plan)?.Dispose();
            return plan;
        }
    }

    /// <summary>
    /// Returns the plan compiled for <paramref name="input"/>'s shape, fed with <paramref name="input"/>'s data, tracing
    /// <paramref name="forward"/> on a plan-owned copy of the input the first time the shape is seen.
    /// </summary>
    /// <remarks>
    /// The overloads taking a <c>Func&lt;Tensor&lt;T&gt;&gt;</c> trace on the caller's own tensor, so that tensor becomes the
    /// plan's input slot: every later call with a different tensor copies its data INTO the caller's first tensor,
    /// and passing that first tensor again then replays whatever was copied in last. Here the forward receives the
    /// tensor to read, and the plan owns it, so the caller's tensors are only ever read.
    /// </remarks>
    /// <param name="input">This call's input. Read, never written.</param>
    /// <param name="forward">The forward pass, applied to the tensor it is given. It must read its input from that
    /// argument; a forward that reads anything else as its input fails to compile (the plan would replay stale data).</param>
    [ThreadStatic] private static Tensor<T>[]? s_singleInputScratch;

    private static bool TryRebindSingle(ICompiledPlan<T> plan, Tensor<T> input)
    {
        var arr = s_singleInputScratch ??= new Tensor<T>[1];
        arr[0] = input;
        try
        {
            return TryRebind(plan, arr);
        }
        finally
        {
            Array.Clear(arr, 0, 1);
        }
    }

    private static long ComputeSingleInputShapeKey(int[] shape)
    {
        long hash = unchecked((long)0xcbf29ce484222325L);
        hash ^= typeof(T).GetHashCode();
        hash *= unchecked((long)0x100000001b3L);
        hash ^= unchecked((long)0x9E3779B97F4A7C15L);
        hash *= unchecked((long)0x100000001b3L);
        for (int i = 0; i < shape.Length; i++)
        {
            hash ^= shape[i];
            hash *= unchecked((long)0x100000001b3L);
        }
        return hash;
    }

    public ICompiledPlan<T> GetOrCompileInference(Tensor<T> input, Func<Tensor<T>, Tensor<T>> forward)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (forward is null) throw new ArgumentNullException(nameof(forward));
        long key = ComputeSingleInputShapeKey(input._shape);
        if (_ownedInputPlans.TryGetValue(key, out var cached) && cached.IsValid(input._shape) && TryRebindSingle(cached, input))
            return cached;
        return GetOrCompileInference(new[] { input }, inputs => forward(inputs[0]));
    }

    /// <summary>
    /// Multi-input form of <see cref="GetOrCompileInference(Tensor{T}, Func{Tensor{T}, Tensor{T}})"/>: traces
    /// <paramref name="forward"/> on plan-owned copies of <paramref name="inputs"/>, so the caller's tensors are only
    /// ever read.
    /// </summary>
    /// <param name="inputs">This call's inputs, in the order <paramref name="forward"/> takes them. Read, never written.</param>
    /// <param name="forward">The forward pass, applied to the tensors it is given.</param>
    public ICompiledPlan<T> GetOrCompileInference(Tensor<T>[] inputs, Func<Tensor<T>[], Tensor<T>> forward)
    {
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (forward is null) throw new ArgumentNullException(nameof(forward));
        if (inputs.Length == 0)
            throw new ArgumentException("At least one input is required.", nameof(inputs));

        long key = ComputeShapeKey(inputs);
        var primaryShape = inputs[0]._shape;
        if (_ownedInputPlans.TryGetValue(key, out var cached) && cached.IsValid(primaryShape) && TryRebind(cached, inputs))
            return cached;

        lock (_compileLock)
        {
            if (_ownedInputPlans.TryGetValue(key, out cached) && cached.IsValid(primaryShape) && TryRebind(cached, inputs))
                return cached;

            // The slots are copies of this call's data, so the new plan already reflects this call.
            var slots = new Tensor<T>[inputs.Length];
            for (int i = 0; i < inputs.Length; i++)
                slots[i] = (Tensor<T>)(inputs[i] ?? throw new ArgumentException($"inputs[{i}] is null.", nameof(inputs))).CloneDeepCopy();
            using var scope = GraphMode.EnableInference();
            var explicitOutput = forward(slots);
            ThrowIfForwardRecordedNothing(scope, explicitOutput);
            var plan = scope.CompileInference<T>(explicitOutput, slots);

            _ownedInputPlans.Set(key, scope.Engine, plan)?.Dispose();
            return plan;
        }
    }

    /// <summary>
    /// Multi-input variant: traces the forward once and marks EVERY tensor in
    /// <paramref name="inputs"/> as a mutable input slot the plan re-binds on each replay.
    /// On cache hit, every input's data is copied into the plan's captured buffers, so a forward
    /// whose result depends on more than one per-call-varying tensor — e.g. a diffusion denoiser
    /// reading both the noisy sample AND a per-step timestep embedding — replays correctly instead
    /// of baking all-but-the-first input as constants. Each input must be a traced leaf the forward
    /// reads directly; otherwise compilation throws and the caller should fall back to eager.
    /// </summary>
    /// <param name="inputs">
    /// The mutable input tensors, in a stable order. Their data is copied into the plan on cache
    /// hit; the combined shape sequence keys the plan so distinct secondary shapes don't collide.
    /// </param>
    /// <param name="forward">The forward pass to trace (called once on cache miss).</param>
    public ICompiledPlan<T> GetOrCompileInference(Tensor<T>[] inputs, Func<Tensor<T>> forward)
    {
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (inputs.Length == 0)
            throw new ArgumentException("At least one input is required.", nameof(inputs));

        long key = ComputeShapeKey(inputs);
        var primaryShape = inputs[0]._shape;
        if (_inferencePlans.TryGetValue(key, out var cached) && cached.IsValid(primaryShape) && TryRebind(cached, inputs))
            return cached;

        lock (_compileLock)
        {
            if (_inferencePlans.TryGetValue(key, out cached) && cached.IsValid(primaryShape) && TryRebind(cached, inputs))
                return cached;

            // The trace runs the forward against the CURRENT input data, so the freshly
            // compiled plan already reflects this call — no SetInputs needed on the miss path
            // (mirrors the single-input Tensor<T> overload above).
            using var scope = GraphMode.EnableInference();
            var explicitOutput = forward();
            ThrowIfForwardRecordedNothing(scope, explicitOutput);
            var plan = scope.CompileInference<T>(explicitOutput, inputs);

            _inferencePlans.Set(key, scope.Engine, plan)?.Dispose();
            return plan;
        }
    }

    /// <summary>
    /// Compiles a STATEFUL inference plan, uncached (each call is a new plan the caller owns and disposes). The traced
    /// forward returns its output and its state updates: pairs of a leaf it reads (the state, for example a recurrent
    /// scan state, a conv history or a one-hot position) and the value it computes to replace it. Every
    /// <see cref="ICompiledPlan{T}.Execute"/> ends by writing each new value into its state's own storage, in the
    /// declared order, so the next execution reads the advanced state; with inference CUDA graphs on, a whole
    /// recurrent decode step replays as one graph launch with the state advanced on the device.
    /// </summary>
    /// <param name="inputs">The per-call input slots (refreshed with <see cref="ICompiledPlan{T}.SetInputs"/>).</param>
    /// <param name="forward">The step to trace, called once. A state must be a leaf the step reads, not an input slot;
    /// its next value must be computed by the step and have the state's length.</param>
    public ICompiledPlan<T> CompileStatefulInference(Tensor<T>[] inputs,
        Func<(Tensor<T> Output, IReadOnlyList<(Tensor<T> State, Tensor<T> Next)> StateUpdates)> forward)
    {
        if (inputs is null) throw new ArgumentNullException(nameof(inputs));
        if (forward is null) throw new ArgumentNullException(nameof(forward));
        lock (_compileLock)
        {
            using var scope = GraphMode.EnableInference();
            var (output, updates) = forward();
            ThrowIfForwardRecordedNothing(scope, output);
            return scope.CompileInference<T>(output, inputs, updates ?? Array.Empty<(Tensor<T>, Tensor<T>)>());
        }
    }

    /// <summary>
    /// Gets a cached training plan for the given input shape, or compiles a new one.
    /// The forward + loss computation is traced once and compiled with backward pass.
    /// </summary>
    /// <param name="inputShape">Shape of the input tensor (used as cache key).</param>
    /// <param name="forwardAndLoss">
    /// The forward + loss computation to trace. Must return the loss tensor
    /// that backward will be seeded with — the plan uses it as the explicit
    /// loss output, so a loss computation ending in a view op (<c>Reshape</c>
    /// to scalarize, <c>Squeeze</c>) behaves correctly (issue #228).
    /// </param>
    /// <param name="parameters">Trainable parameters for gradient computation.</param>
    /// <returns>The compiled training plan.</returns>
    public ICompiledTrainingPlan<T> GetOrCompileTraining(
        int[] inputShape, Func<Tensor<T>> forwardAndLoss, Tensor<T>[] parameters)
    {
        long key = ComputeShapeKey(inputShape);
        if (_trainingPlans.TryGetValue(key, out var cached))
            return cached;

        lock (_compileLock)
        {
            // Double-check after acquiring lock
            if (_trainingPlans.TryGetValue(key, out cached))
                return cached;

            // Trace forward + loss under GraphMode and compile with backward.
            // Suspend any transient per-step arena for the duration of the trace+compile so the
            // plan's forward-activation and gradient buffers are allocated as LONG-LIVED plan state,
            // not per-iteration scratch. Otherwise those buffers are returned to the shared pool when
            // the caller's step arena disposes and a later step's backward temporary can re-rent a
            // live forward activation and corrupt it on replay (silent zero-gradient / frozen training
            // at large activation sizes). See TensorArena.Suspend.
            using var arenaSuspend = Helpers.TensorArena.Suspend();
            using var scope = GraphMode.EnableTraining(parameters);
            var explicitLoss = forwardAndLoss();
            ThrowIfForwardRecordedNothing(scope, explicitLoss);
            var plan = scope.CompileTraining(parameters, explicitLoss);

            _trainingPlans.Set(key, scope.Engine, plan)?.Dispose();
            return plan;
        }
    }

    /// <summary>
    /// Invalidates all cached plans. Call when model structure changes
    /// (e.g., adding/removing layers, changing activation functions).
    /// </summary>
    public void Invalidate()
    {
        lock (_compileLock)
        {
            foreach (var plan in _inferencePlans.Values) plan.Dispose();
            foreach (var plan in _trainingPlans.Values) plan.Dispose();
            foreach (var plan in _ownedInputPlans.Values) plan.Dispose();
            _ownedInputPlans.Clear();
            _inferencePlans.Clear();
            _trainingPlans.Clear();
            _templates.Clear();
        }
    }

    /// <summary>Number of cached inference plans.</summary>
    public int InferencePlanCount => _inferencePlans.Count + _ownedInputPlans.Count;

    /// <summary>Number of cached training plans.</summary>
    public int TrainingPlanCount => _trainingPlans.Count;

    /// <summary>
    /// Gets a cached inference plan using symbolic shape matching.
    /// Plans compiled with one batch size can be reused for different batch sizes
    /// if the symbolic dimensions match.
    /// </summary>
    /// <param name="inputShape">Actual input shape.</param>
    /// <param name="forward">Forward pass to trace on cache miss.</param>
    /// <param name="symbolicShape">Symbolic shape with dynamic dimensions marked.</param>
    /// <returns>Compiled inference plan.</returns>
    public ICompiledPlan<T> GetOrCompileInference(int[] inputShape, Func<Tensor<T>> forward, SymbolicShape symbolicShape)
    {
        if (forward is null) throw new ArgumentNullException(nameof(forward));
        return GetOrCompileInferenceSymbolic(inputShape, () => (forward(), null), symbolicShape);
    }

    /// <summary>
    /// <see cref="GetOrCompileInference(int[], Func{Tensor{T}}, SymbolicShape)"/> for a forward that takes its input:
    /// a trace runs on a plan-owned copy of <paramref name="input"/>, so the caller's tensors are only ever read (see
    /// <see cref="GetOrCompileInference(Tensor{T}, Func{Tensor{T}, Tensor{T}})"/>). The returned plan has not been fed
    /// <paramref name="input"/> unless it was traced on it; call <c>SetInputs</c> before executing it.
    /// </summary>
    /// <param name="input">This call's input. Read, never written.</param>
    /// <param name="forward">The forward pass, applied to the tensor it is given.</param>
    /// <param name="symbolicShape">Symbolic shape with dynamic dimensions marked.</param>
    /// <returns>Compiled inference plan.</returns>
    public ICompiledPlan<T> GetOrCompileInference(Tensor<T> input, Func<Tensor<T>, Tensor<T>> forward, SymbolicShape symbolicShape)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (forward is null) throw new ArgumentNullException(nameof(forward));
        return GetOrCompileInferenceSymbolic(input._shape, () =>
        {
            var slot = (Tensor<T>)input.CloneDeepCopy();
            return (forward(slot), slot);
        }, symbolicShape);
    }

    // trace runs the forward under the caller's GraphMode scope and returns its output and, when the forward was
    // traced on a plan-owned input, that input (the plan's slot); null means the input is whichever traced leaf has
    // the input's shape.
    private ICompiledPlan<T> GetOrCompileInferenceSymbolic(
        int[] inputShape, Func<(Tensor<T> Output, Tensor<T>? Slot)> trace, SymbolicShape symbolicShape)
    {
        if (symbolicShape is null) throw new ArgumentNullException(nameof(symbolicShape));
        // A plan executes exactly the shape it was built for, so plans stay keyed by the concrete shape;
        // the symbolic key names the family whose batch-polymorphic template builds the others.
        long key = ComputeShapeKey(inputShape);
        if (_inferencePlans.TryGetValue(key, out var cached) && cached.IsValid(inputShape))
            return cached;

        lock (_compileLock)
        {
            if (_inferencePlans.TryGetValue(key, out cached) && cached.IsValid(inputShape))
                return cached;

            ICompiledPlan<T>? plan = null;
            var symbolDims = symbolicShape.SymbolicDimensions;
            long familyKey = symbolicShape.ComputeKey();
            _templates.TryGetValue(familyKey, out var template, out var engine);
            if (template is not null && template.CanServe(inputShape))
            {
                // No trace: the template rebuilds the recorded graph at this shape.
                try
                {
                    plan = template.Instantiate(inputShape);
                    InstantiatedPlanCount++;
                }
                catch (Exception ex) when (ex is ArithmeticException or InvalidOperationException or ArgumentException)
                {
                    // Not reachable after all (a rescaled value that does not divide evenly, or a graph the
                    // compiler rejects at this shape): trace it like any other shape.
                    System.Diagnostics.Trace.TraceWarning(
                        $"CompiledModelCache: building [{string.Join(",", inputShape)}] from its template failed, tracing it: {ex.Message}");
                }
            }
            if (plan is null)
            {
                using var scope = GraphMode.EnableInference();
                var (explicitOutput, slot) = trace();
                engine = scope.Engine;
                ThrowIfForwardRecordedNothing(scope, explicitOutput);
                // Recorded before compiling: compilation clears the lazy links the recipe numbers.
                // A size-1 symbolic dim is specialized: that trace teaches the template nothing.
                var recipe = symbolDims.Length > 0 && ShapePolymorphicTemplate<T>.IsGeneric(inputShape, symbolDims)
                    ? InferenceTraceRecipe<T>.Capture(scope, explicitOutput, inputShape)
                    : null;
                plan = slot is null
                    ? scope.CompileInference<T>(explicitOutput, inputShape)
                    : scope.CompileInference<T>(explicitOutput, new[] { slot });
                if (recipe is not null)
                {
                    if (template is null) _templates.Set(familyKey, engine, new ShapePolymorphicTemplate<T>(recipe, symbolDims));
                    else template.Observe(recipe);
                }
            }

            _inferencePlans.Set(key, engine, plan)?.Dispose();
            return plan;
        }
    }

    /// <summary>
    /// Plans built from a batch-polymorphic template rather than a trace. Diagnostic: with a batch-polymorphic
    /// forward, every batch after the first two lands here.
    /// </summary>
    internal int InstantiatedPlanCount { get; private set; }

    /// <summary>Why the symbolic family of <paramref name="symbolicShape"/> is not batch-polymorphic, or null.</summary>
    internal string? GetBatchPolymorphismFailure(SymbolicShape symbolicShape)
        => _templates.TryGetValue(symbolicShape.ComputeKey(), out var t) ? t.Failure : null;

    // Per symbolic family: its first trace, and what later traces showed scales with each symbolic dim.
    private readonly PrecisionCache<ShapePolymorphicTemplate<T>> _templates = new();

    /// <summary>
    /// Issue #239 guard: surface a clear, actionable error when the traced
    /// forward lambda doesn't record any tensor operations. A zero-op plan
    /// with zero captured inputs is always a mistake — <see cref="ICompiledPlan{T}.SetInputs"/>
    /// cannot wire user data into a graph that has no nodes, and the
    /// resulting input-binding exception ("This plan was compiled with 0
    /// captured input(s)") gives the user no hint about WHY the plan is
    /// empty. The most common cause: the forward body allocates a fresh
    /// tensor with <c>new Tensor&lt;T&gt;(...)</c> and fills it via indexer
    /// writes, both of which bypass the lazy-graph tracer entirely.
    /// </summary>
    private static void ThrowIfForwardRecordedNothing<TElem>(LazyTensorScope scope, Tensor<TElem>? explicitOutput)
    {
        if (scope.NodeCount > 0)
            return;
        // Allow a truly trivial "return constant" forward only when the
        // caller explicitly returned null — in practice no caller does, but
        // we match the existing CompileInference contract.
        if (explicitOutput is null)
            return;
        throw new GraphCaptureNotSupportedException(
            "forward",
            GraphCaptureLimitation.NoCompilableOperations,
            "The forward lambda did not record any tensor operations, so the compiled plan " +
            "has zero steps and cannot accept inputs. This typically happens when the forward " +
            "uses `new Tensor<T>(...)` and writes values through the indexer — both bypass the " +
            "lazy-graph tracer. Use engine operations on the input tensor (TensorAdd, " +
            "TensorMultiply, MatMul, activation methods, etc.) so the tracer captures the " +
            "computation graph. See issue #239.");
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Invalidate();
    }

    private static long ComputeShapeKey(int[] shape)
    {
        long hash = unchecked((long)0xcbf29ce484222325L);
        hash ^= typeof(T).GetHashCode();
        hash *= unchecked((long)0x100000001b3L);
        for (int i = 0; i < shape.Length; i++)
        {
            hash ^= shape[i];
            hash *= unchecked((long)0x100000001b3L);
        }

        // AiDotNet#1395 fix: do NOT mix BlasProvider.IsDeterministicMode into the
        // cache key. The previous mix-in (added in #164) was forward-compat for
        // potential determinism-divergent backends, but it has a real cross-test
        // failure mode under xUnit parallel runs:
        //   - VGG.Train step 1: thread-local determinism override = X → cache key K_X.
        //     Compile + commit fused. _fusedTrainingCommitted=true.
        //   - Sibling test on the same pool thread sets the override to Y
        //     (TensorCodecOptions.SetCurrent → BlasProvider.SetThreadLocalDeterministicMode).
        //   - VGG.Train step 2: same shape but determinism override = Y → cache key K_Y ≠ K_X.
        //     Cache miss → new plan compiled → ReferenceEquals(_configuredPlan, new) = false
        //     → TryStepWithFusedOptimizer returns false → throws because fused has committed.
        // No backend today actually branches on IsDeterministicMode in a way that
        // makes compiled plans non-portable; managed SimdGemm is deterministic
        // regardless. When a future backend reintroduces a divergent path, the
        // correct fix is per-plan instruction selection, not cache-key segregation.

        return hash;
    }

    /// <summary>
    /// Combined key over an ordered set of input shapes for multi-input plans. Folds each
    /// input's shape into one FNV-1a hash with a per-tensor separator so that, e.g.,
    /// ([2,3],[4]) and ([2],[3,4]) map to different keys and a plan compiled for one set of
    /// secondary shapes is never replayed for another.
    /// </summary>
    private static long ComputeShapeKey(Tensor<T>[] inputs)
    {
        long hash = unchecked((long)0xcbf29ce484222325L);
        hash ^= typeof(T).GetHashCode();
        hash *= unchecked((long)0x100000001b3L);
        for (int t = 0; t < inputs.Length; t++)
        {
            // Per-tensor separator so shape boundaries are significant.
            hash ^= unchecked((long)0x9E3779B97F4A7C15L);
            hash *= unchecked((long)0x100000001b3L);
            var shape = inputs[t]._shape;
            for (int i = 0; i < shape.Length; i++)
            {
                hash ^= shape[i];
                hash *= unchecked((long)0x100000001b3L);
            }
        }
        return hash;
    }
}
