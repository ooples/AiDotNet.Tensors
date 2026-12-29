using System.IO;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.Compilation.Serialization;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>
/// Where a compiled training step adds the L2 term (<c>strength * parameter</c>) relative to global-norm gradient
/// clipping.
/// </summary>
public enum GradientRegularizationOrder
{
    /// <summary>
    /// Adds the L2 term, then clips the regularized gradient: the order of an L2 penalty written into the loss, as
    /// TensorFlow/Keras train with a kernel regularizer and <c>clipnorm</c>. The clip bounds the decay too.
    /// </summary>
    RegularizeThenClip,

    /// <summary>
    /// Clips the loss gradient, then adds the L2 term: PyTorch's order, where <c>clip_grad_norm_</c> runs before
    /// <c>optimizer.step()</c> folds <c>weight_decay * parameter</c> into the gradient. The decay is never scaled by
    /// the clip.
    /// </summary>
    ClipThenRegularize,
}

/// <summary>
/// Reduced optimizer-state storage modes supported by fused compiled training.
/// Parameters and gradients remain fp32; this controls only Adam-family moment
/// buffers owned by the compiled optimizer closure.
/// </summary>
public enum FusedMomentStorageMode
{
    /// <summary>Store optimizer moments as fp32 arrays/buffers.</summary>
    Float32 = 0,

    /// <summary>Store Adam/AdamW moments as bfloat16 while computing updates in fp32.</summary>
    BFloat16 = 1,

    /// <summary>Store Adam moments as block-quantized int8 values with per-block scales.</summary>
    Int8BlockQuantized = 2
}

/// <summary>
/// A compiled inference plan that replays a pre-optimized computation graph.
/// Compile once from a traced forward pass, replay forever with zero allocation.
///
/// Plans are cached by input shape — recompilation occurs automatically
/// when input dimensions change.
/// </summary>
/// <typeparam name="T">The tensor element type.</typeparam>
public interface ICompiledPlan<T> : IDisposable
{
    /// <summary>Executes the compiled plan and returns the output tensor.</summary>
    Tensor<T> Execute();

    /// <summary>
    /// Executes the compiled plan with the final output written into
    /// <paramref name="output"/>. Runs every step, then memcpy's the plan's
    /// internal final-output buffer into <paramref name="output"/>'s
    /// storage — one fixed memcpy per call, no per-call allocation of the
    /// output tensor. This is the primitive that makes
    /// <see cref="ICompiledPlan{T}"/> safely composable with CUDA Graph
    /// capture: the captured graph records both the step kernels and the
    /// final memcpy node; each Replay writes into
    /// <paramref name="output"/>'s backing pointer the same way.
    /// </summary>
    /// <param name="output">A caller-owned tensor whose shape equals this plan's
    /// final output shape. Must be contiguous with zero storage offset.</param>
    /// <exception cref="ArgumentNullException"><paramref name="output"/> is null.</exception>
    /// <exception cref="ArgumentException">Shape of <paramref name="output"/>
    /// does not match this plan's final output shape.</exception>
    /// <exception cref="ObjectDisposedException">This plan has been disposed.</exception>
    /// <remarks>
    /// <para>
    /// <b>Usage pattern — CUDA graph capture:</b> the caller owns the output
    /// buffer, so allocate it with a shape you already know (the graph's
    /// output shape is fixed at trace time). If you don't have the shape
    /// in hand, call <see cref="Execute"/> once first — its returned tensor
    /// carries the final shape and you can allocate a matching buffer from
    /// it for subsequent <c>ExecuteInto</c> calls.
    /// <code>
    /// var plan = cache.GetOrCompileInference(shape, trace);
    /// // Derive the output shape from one warm-up Execute, or pass a
    /// // caller-known shape directly.
    /// var first = plan.Execute();
    /// var outputBuf = engine.AllocateTensor&lt;float&gt;(first.Shape.ToArray());
    /// // A second warm-up run outside capture (stream-sync hygiene)
    /// plan.ExecuteInto(outputBuf);
    /// using var scope = new CudaGraphScope(backend, streamHandle);
    /// scope.BeginCapture();
    /// plan.ExecuteInto(outputBuf);
    /// scope.EndCapture();
    /// foreach (var batch in batches)
    /// {
    ///     plan.SetInputs(new[] { inputBuf.CopyFrom(batch) });
    ///     scope.Replay();                      // zero dispatch, zero alloc
    ///     outputBuf.CopyTo(results);
    /// }
    /// </code>
    /// </para>
    /// <para>
    /// <b>BINARY/SOURCE-BREAKING CHANGE (issue #199):</b> same rationale as
    /// <see cref="ThenAsync"/> / <see cref="SaveAsync"/> — adding a member to
    /// a public interface is breaking for external implementers, no DIM
    /// polyfill on net471. Built-in <c>CompiledInferencePlan&lt;T&gt;</c> is
    /// updated in the same PR.
    /// </para>
    /// </remarks>
    void ExecuteInto(Tensor<T> output);

    /// <summary>
    /// Copies the caller's input data into this plan's captured input
    /// buffers. After this call subsequent <see cref="Execute"/> /
    /// <see cref="ExecuteInto"/> read the updated data — one fixed memcpy
    /// per call, no per-call allocation of the captured input tensor.
    /// Implementation uses copy rather than storage rebind so the specialized
    /// kernel paths (which capture array references at compile time) pick
    /// up the new data correctly. Under CUDA Graph capture the copy is
    /// recorded as a device memcpy node and replays deterministically.
    /// </summary>
    /// <param name="inputs">Array of input tensors in graph-input order. For
    /// a single-input plan (the common inference case), pass
    /// <c>new[] { myInput }</c>. Each input must have the same rank, shape,
    /// and contiguity as the corresponding captured input.</param>
    /// <exception cref="ArgumentNullException"><paramref name="inputs"/> is
    /// null.</exception>
    /// <exception cref="ArgumentException"><paramref name="inputs"/> length
    /// doesn't match the plan's captured-input count, or any input's shape
    /// doesn't match the captured input. A zero-input plan accepts
    /// <c>Array.Empty&lt;Tensor&lt;T&gt;&gt;()</c> as a no-op — the length
    /// check still applies, so any other length throws.</exception>
    /// <exception cref="ObjectDisposedException">This plan has been disposed.</exception>
    /// <remarks>
    /// <para>
    /// <b>BINARY/SOURCE-BREAKING CHANGE (issue #199):</b> see
    /// <see cref="ExecuteInto"/>.
    /// </para>
    /// </remarks>
    void SetInputs(Tensor<T>[] inputs);

    /// <summary>Checks whether this plan is valid for the given input shape.</summary>
    bool IsValid(int[] inputShape);

    /// <summary>Number of compiled execution steps.</summary>
    int StepCount { get; }

    /// <summary>
    /// <b>Synchronous</b> two-plan composition: produces a long-lived
    /// stitched plan whose <see cref="Execute"/> runs <i>this</i>'s
    /// steps followed by <i>next</i>'s steps as one flat delegate array.
    /// The intermediate tensor (this plan's final output) shares backing
    /// storage with next's captured input after the call, so data flows
    /// through without any new <see cref="Tensor{T}"/> materialization or
    /// per-execute copy. Production pipelines like
    /// <c>tokenizer → encoder → transformer → classifier</c> become one
    /// compiled plan with no inter-plan materialization overhead.
    /// </summary>
    /// <remarks>
    /// <para>Same semantics as the obsolete <see cref="ThenAsync"/>; the
    /// rename drops the misleading "Async" suffix per issue #296. Use
    /// <see cref="ChainAsync(ICompiledPlan{T}, System.Threading.CancellationToken)"/>
    /// when you want one-shot async pipelining instead of a long-lived
    /// stitched plan.</para>
    /// </remarks>
    /// <inheritdoc cref="ThenAsync(ICompiledPlan{T})"/>
    ICompiledPlan<T> Stitch(ICompiledPlan<T> next);

    /// <summary>
    /// Asynchronously executes this plan on a backend-appropriate
    /// execution stream and returns the final output tensor when the
    /// pipeline finishes.
    /// </summary>
    /// <param name="cancellationToken">Cancellation. Observed before
    /// the await resumes; in-flight kernels run to completion regardless.</param>
    /// <returns>A <see cref="ValueTask{T}"/> resolving to the plan's
    /// final output tensor. Same buffer that
    /// <see cref="Execute"/> would return — caller must read before the
    /// next async call mutates it.</returns>
    /// <remarks>
    /// <para>
    /// CPU backends take a fast path that inlines the step loop on the
    /// calling thread and returns a completed <see cref="ValueTask{TResult}"/>
    /// — there's no native device-stream concept on CPU, so going
    /// through a worker / channel would just add queueing overhead with
    /// no host/device overlap to amortize it against. GPU backends
    /// submit kernels to a native <c>cudaStream_t</c> and poll
    /// <c>cuStreamQuery</c> + <see cref="System.Threading.Tasks.Task.Yield"/>
    /// until the stream drains, so the host thread yields rather than
    /// blocking while the GPU works. Acceptance criterion #9 of issue
    /// #296 forbids <see cref="System.Threading.Tasks.Task.Run"/> on the
    /// per-step hot path: the CPU fast path is fully synchronous (no
    /// Tasks created); the GPU path uses one long-lived worker pool
    /// behind <c>CpuExecutionStream</c> for plans that DO benefit from
    /// host/device overlap. Closes review-comment #298.8R6v (the prior
    /// docs said CPU drains through a worker, which only describes the
    /// pre-fast-path pre-#298 design).
    /// </para>
    /// </remarks>
    ValueTask<Tensor<T>> ExecuteAsync(CancellationToken cancellationToken = default);

    /// <summary>
    /// One-shot async pipeline: queues this plan's steps and
    /// <paramref name="next"/>'s steps onto the same execution stream,
    /// rebinds the boundary tensor (this plan's output → next's
    /// captured input) so no inter-stage copy is paid, and resolves to
    /// <paramref name="next"/>'s final output once the whole pipeline
    /// completes. Replaces the obsolete <see cref="ThenAsync"/> for
    /// callers who want true async chaining rather than a long-lived
    /// stitched plan.
    /// </summary>
    /// <param name="next">The downstream plan. Must be the built-in
    /// <c>CompiledInferencePlan&lt;T&gt;</c> — third-party
    /// implementers cannot be chained because the rebind needs concrete
    /// access to the input-tensor storage.</param>
    /// <param name="cancellationToken">Cancellation token; observed
    /// between the host queue-up and the final stream sync.</param>
    /// <returns>A <see cref="ValueTask{T}"/> resolving to
    /// <paramref name="next"/>'s final output tensor when the full
    /// pipeline drains.</returns>
    /// <remarks>
    /// <para>For chains where <paramref name="next"/> has multiple
    /// captured inputs, use the slot overload
    /// <see cref="ChainAsync(ICompiledPlan{T}, int, System.Threading.CancellationToken)"/>
    /// to identify which input to feed.</para>
    /// </remarks>
    ValueTask<Tensor<T>> ChainAsync(
        ICompiledPlan<T> next,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Multi-input variant of <see cref="ChainAsync(ICompiledPlan{T}, System.Threading.CancellationToken)"/>:
    /// the boundary rebind targets the captured input of
    /// <paramref name="next"/> at index <paramref name="nextInputSlot"/>.
    /// The other slots keep whatever data <see cref="SetInputs"/>
    /// loaded into them prior to the call (the canonical pattern for
    /// text-encoder → cross-attention noise-predictor: <c>SetInputs</c>
    /// the time-step / noise tensors first, then
    /// <c>ChainAsync(next, slotForCondition)</c> to feed the conditioner
    /// output in).
    /// </summary>
    /// <param name="next">The downstream plan.</param>
    /// <param name="nextInputSlot">Zero-based index into
    /// <paramref name="next"/>'s captured-input array identifying which
    /// input to rebind to this plan's output.</param>
    /// <param name="cancellationToken">Cancellation.</param>
    /// <returns>The same <see cref="ValueTask{T}"/> contract as the
    /// single-input overload.</returns>
    /// <exception cref="ArgumentOutOfRangeException">
    /// <paramref name="nextInputSlot"/> is not a valid index into
    /// <paramref name="next"/>'s captured inputs.</exception>
    ValueTask<Tensor<T>> ChainAsync(
        ICompiledPlan<T> next,
        int nextInputSlot,
        CancellationToken cancellationToken = default);

    /// <summary>
    /// Composes this plan with <paramref name="next"/> into a single stitched
    /// plan whose <see cref="Execute"/> runs <i>this</i>'s steps followed by
    /// <i>next</i>'s steps as one flat delegate array. The intermediate
    /// tensor (this plan's final output) shares backing storage with next's
    /// captured input after the call, so data flows through without any new
    /// <see cref="Tensor{T}"/> materialization or per-execute copy.
    /// Production pipelines like
    /// <c>tokenizer → encoder → transformer → classifier</c> become one
    /// compiled kernel with no inter-plan materialization overhead.
    /// </summary>
    /// <param name="next">The plan to run after this one. Its captured input
    /// shape must equal this plan's final output shape — validated at stitch
    /// time, not at execute time.</param>
    /// <returns>A new <see cref="ICompiledPlan{T}"/> whose
    /// <see cref="Execute"/> is the composed pipeline. The stitched result
    /// holds strong references to <c>this</c> and <paramref name="next"/>
    /// (keeping them GC-reachable for the stitched plan's lifetime), but
    /// does <b>not</b> take disposal ownership — disposing the stitched
    /// plan releases its own resources and leaves the originals operable.
    /// This lets a single plan participate in multiple stitched pipelines.
    /// Disposing the originals <i>before</i> the stitched plan, however, is
    /// a contract violation and will cause the stitched plan's
    /// <see cref="Execute"/> to throw <see cref="ObjectDisposedException"/>
    /// (rather than silently corrupt through freed GCHandles).</returns>
    /// <exception cref="ArgumentNullException"><paramref name="next"/> is null.</exception>
    /// <exception cref="ObjectDisposedException"><c>this</c> or
    /// <paramref name="next"/> has already been disposed.</exception>
    /// <exception cref="ArgumentException">The output shape of this plan
    /// does not match the input shape of <paramref name="next"/>; or either
    /// plan has no steps to compose.</exception>
    /// <exception cref="NotSupportedException"><paramref name="next"/> is not
    /// the built-in <c>CompiledInferencePlan&lt;T&gt;</c>. Stitching is
    /// implementation-specific because it needs to splice each plan's
    /// internal step array; third-party implementers can opt in by
    /// providing their own <c>ThenAsync</c> on a concrete subtype.</exception>
    /// <remarks>
    /// <para>
    /// <b>Naming — why <c>ThenAsync</c> without <see cref="System.Threading.Tasks.Task"/>?</b>
    /// The name follows the issue #170 spec verbatim. The return type is
    /// synchronous because stitch-time work (shape validation, storage
    /// rebind, step-array splice) is trivial and there's no IO or long-
    /// running compute to yield on. Runtime analyzers that flag the Async
    /// suffix without a Task return (e.g. VSTHRD200) should be suppressed
    /// at call sites if they're noisy.
    /// </para>
    /// <para>
    /// <b>Semantics:</b> stitching is associative —
    /// <c>(a.ThenAsync(b)).ThenAsync(c)</c> is structurally equivalent to
    /// <c>a.ThenAsync(b.ThenAsync(c))</c> (same flat step sequence in the
    /// same order) — and re-entrant: a stitched plan can be the operand of
    /// another <c>ThenAsync</c> call. Each call validates shapes immediately
    /// and throws at composition time rather than failing late at execute.
    /// </para>
    /// <para>
    /// <b>Side effect on <paramref name="next"/>:</b> after this call,
    /// <paramref name="next"/>'s captured input tensor shares backing
    /// storage with <c>this</c>'s final output. Running
    /// <paramref name="next"/> standalone afterwards will read data
    /// produced by <c>this</c>'s most recent execution, not whatever the
    /// caller writes into next's input. The documented pattern is: once a
    /// plan is stitched into a pipeline, drive it through the stitched
    /// plan's <see cref="Execute"/>.
    /// </para>
    /// <para>
    /// <b>BINARY/SOURCE-BREAKING CHANGE WARNING (issue #170):</b> adding
    /// this member to <see cref="ICompiledPlan{T}"/> is both a
    /// source-breaking change for any downstream consumer that implements
    /// this interface directly (not just uses it) <b>and</b> a
    /// binary-breaking change for already-compiled external implementers
    /// at runtime. The built-in <c>CompiledInferencePlan&lt;T&gt;</c> in
    /// this assembly is updated alongside this interface addition, so
    /// internal consumers are unaffected — but third-party implementers
    /// must recompile against this assembly and add a corresponding method.
    /// No default-interface-member polyfill is provided because .NET
    /// Framework 4.7.1 (one of this library's target frameworks) does not
    /// support default interface members.
    /// </para>
    /// <para>
    /// <b>Obsolete (issue #296):</b> the "Async" suffix is misleading —
    /// this method is synchronous. Prefer <see cref="Stitch"/> for the
    /// long-lived stitched-plan use case, or
    /// <see cref="ChainAsync(ICompiledPlan{T}, System.Threading.CancellationToken)"/>
    /// for one-shot async pipelining over an execution stream. This
    /// member ships <c>[Obsolete]</c> for one minor version, then is
    /// removed.
    /// </para>
    /// </remarks>
    [Obsolete("Use Stitch for sync plan composition or ChainAsync for true async pipelining. Closes #296.", error: false)]
    ICompiledPlan<T> ThenAsync(ICompiledPlan<T> next);

    /// <summary>
    /// Serializes this plan to <paramref name="stream"/>. The output includes
    /// the full operation graph, pre-allocated buffer shapes, model weights,
    /// and a version stamp (format version + tensor-codec version + hardware
    /// fingerprint). Load the result with
    /// <see cref="CompiledPlanLoader.LoadInferenceAsync{T}"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>BINARY/SOURCE-BREAKING CHANGE WARNING (issue #166):</b> adding this
    /// member to <see cref="ICompiledPlan{T}"/> is both a source-breaking and
    /// binary-breaking change for external implementers. Same rationale as
    /// EnableCheckpointing (#165) — no DIM polyfill on net471.
    /// </para>
    /// </remarks>
    Task SaveAsync(Stream stream, CancellationToken cancellationToken = default);

    /// <summary>
    /// Returns true when this plan's on-disk format, tensor-codec version,
    /// element type, and hardware fingerprint all match the current runtime.
    /// </summary>
    bool IsCompatibleWith(PlanCompatibilityInfo info);
}

/// <summary>
/// A compiled training plan that replays forward + backward passes
/// with pre-allocated gradient buffers. Compile once, train forever.
///
/// Call Step() each training iteration. Gradients are available via
/// the Gradients property after each Step().
/// </summary>
/// <typeparam name="T">The tensor element type.</typeparam>
public interface ICompiledTrainingPlan<T> : IDisposable
{
    /// <summary>
    /// Executes one training step: forward pass, gradient computation, backward pass.
    /// Returns the loss tensor.
    /// </summary>
    Tensor<T> Step();

    /// <summary>
    /// How many optimizer updates have been discarded because that step's gradients were not
    /// finite. Zero on a healthy run.
    /// </summary>
    /// <remarks>
    /// The fused kernels read a gradient and write its parameter in the same pass, so applying a
    /// non-finite gradient is unrecoverable — it lands in the weights and every later step reads it
    /// back. Steps whose gradients fail the finiteness check are therefore skipped outright,
    /// matching <c>torch.amp.GradScaler</c>, which does the same on an inf/NaN overflow.
    /// </remarks>
    int NonFiniteStepsSkipped { get; }

    /// <summary>
    /// True when the most recent <see cref="Step"/> discarded its optimizer update because the
    /// gradients were not finite. The parameters are unchanged in that case.
    /// </summary>
    /// <remarks>
    /// Worth surfacing rather than silently skipping: from the loss alone, "the model is not
    /// learning" and "the model is diverging and its updates are being discarded" look identical.
    /// </remarks>
    bool LastStepSkippedNonFiniteGradients { get; }

    /// <summary>
    /// CUDA-Graph-capture-safe counterpart to <see cref="Step"/>: runs forward +
    /// backward, writes the final loss into <paramref name="lossOutput"/>, and
    /// leaves gradients in <see cref="Gradients"/>. No per-call allocation of the
    /// loss tensor — the captured graph records a memcpy node that lands in
    /// <paramref name="lossOutput"/>'s backing memory on every replay.
    /// </summary>
    /// <param name="lossOutput">Caller-owned tensor whose shape equals the
    /// plan's loss-tensor shape.</param>
    /// <exception cref="ArgumentNullException"><paramref name="lossOutput"/> is null.</exception>
    /// <exception cref="ArgumentException">Shape mismatch against the plan's loss output.</exception>
    /// <exception cref="ObjectDisposedException">Plan has been disposed.</exception>
    void StepInto(Tensor<T> lossOutput);

    /// <summary>
    /// Copies caller input data into this plan's captured input buffer(s).
    /// Same semantics as <see cref="ICompiledPlan{T}.SetInputs"/> — one
    /// memcpy per call, kernels see the new data next <see cref="Step"/>.
    /// Enables CUDA Graph capture of training loops where the input buffer
    /// is refilled between replays.
    /// </summary>
    /// <param name="inputs">Inputs in captured order.</param>
    /// <exception cref="ArgumentNullException"><paramref name="inputs"/> is null.</exception>
    /// <exception cref="ArgumentException">Length doesn't match the plan's
    /// captured-input count or any input's shape doesn't match.</exception>
    /// <exception cref="ObjectDisposedException">Plan has been disposed.</exception>
    void SetInputs(Tensor<T>[] inputs);

    /// <summary>
    /// Gradient tensors for each parameter, in the same order as the parameters
    /// passed to compilation. Updated after each Step() call.
    /// </summary>
    /// <remarks>Tensors read here keep the last step's values after the plan is disposed. A GPU plan disposed before its
    /// gradients were ever read frees them, and reading them then throws.</remarks>
    /// <exception cref="ObjectDisposedException">A GPU plan was disposed before its gradients were first read.</exception>
    Tensor<T>[] Gradients { get; }

    /// <summary>Number of forward execution steps.</summary>
    int ForwardStepCount { get; }

    /// <summary>Number of backward execution steps.</summary>
    int BackwardStepCount { get; }

    /// <summary>
    /// Configures fused optimizer updates that run after each Step().
    /// Once configured, Step() will automatically update parameters using
    /// the specified optimizer — no manual gradient application needed.
    /// </summary>
    /// <param name="optimizerType">The optimizer algorithm (SGD, Adam, etc.).</param>
    /// <param name="learningRate">Learning rate.</param>
    /// <param name="beta1">First moment decay (Adam/AdamW). Default: 0.9.</param>
    /// <param name="beta2">Second moment decay (Adam/AdamW). Default: 0.999.</param>
    /// <param name="eps">Epsilon for numerical stability. Default: 1e-8.</param>
    /// <param name="weightDecay">Weight decay (AdamW/LAMB). Default: 0.</param>
    void ConfigureOptimizer(
        OptimizerType optimizerType,
        double learningRate,
        double beta1 = 0.9,
        double beta2 = 0.999,
        double eps = 1e-8,
        double weightDecay = 0,
        FusedOptimizerExtras? extras = null);

    /// <summary>
    /// Configures global gradient L2-norm clipping for the fused training
    /// path. The clip is applied across all trainable-parameter gradients
    /// collectively (one global norm), not per-tensor — matching PyTorch's
    /// <c>torch.nn.utils.clip_grad_norm_(params, max_norm)</c>. Pass
    /// <c>0</c> (the default when this method is never called) to disable.
    /// </summary>
    void SetMaxGradNorm(double maxNorm);

    /// <summary>
    /// Configures element-wise gradient value clipping for the fused training
    /// path, clamping every trainable-parameter gradient element to
    /// <c>[-maxValue, +maxValue]</c> before the optimizer update — matching
    /// PyTorch's <c>torch.nn.utils.clip_grad_value_(params, clip_value)</c>.
    /// Pass <c>0</c> (the default when this method is never called) to disable.
    /// </summary>
    void SetMaxGradValue(double maxValue);

    /// <summary>
    /// Adds <c>strength * parameter</c> to every parameter gradient each step, BEFORE gradient clipping and the
    /// optimizer update (<see cref="GradientRegularizationOrder.RegularizeThenClip"/>). 0 disables it.
    /// </summary>
    void SetL2Regularization(double strength);

    /// <summary>
    /// Continues <paramref name="previous"/>'s optimizer in this plan: its configuration, step count, LR schedule
    /// position, gradient clip, L2 strength and every per-parameter moment. Both plans must train the same parameter
    /// tensors in the same order. A training loop recompiles when the batch shape changes - most commonly the smaller
    /// last batch of an epoch - and a freshly configured plan would otherwise restart the optimizer from zero moments
    /// and step 1, so the run silently trains a different trajectory from the eager optimizer it stands in for.
    /// </summary>
    /// <remarks>
    /// <para>When the two plans lay the optimizer state out the same way (same optimizer, same host/device placement
    /// per parameter, not grouped, not L-BFGS) they <b>share</b> the per-parameter moment storage instead of copying it;
    /// otherwise the state is copied. Either way the step count and optimizer scalars are copied at the time of the
    /// call, and each plan then advances its own. So call this on <b>every</b> switch between plans - before stepping
    /// <c>full</c> again after <c>tail</c>, call <c>full.ContinueOptimizerFrom(tail)</c> - or the plan you switch back
    /// to applies the shared moments with a stale step count (wrong bias correction).</para>
    /// <para>Disposing or reconfiguring one plan leaves the other's state valid: shared moments are reference-counted
    /// and the last plan to let go releases them.</para>
    /// <para><b>BINARY/SOURCE-BREAKING CHANGE WARNING:</b> adding this member to
    /// <see cref="ICompiledTrainingPlan{T}"/> is source-breaking for any downstream type that implements the interface
    /// directly and binary-breaking for already-compiled external implementers. The built-in
    /// <c>CompiledTrainingPlan&lt;T&gt;</c> is updated alongside it, so consumers that only use the interface are
    /// unaffected; third-party implementers must recompile and add the method.</para>
    /// </remarks>
    /// <exception cref="ArgumentException">The plans train different parameters, or <paramref name="previous"/>
    /// is not a plan this library compiled.</exception>
    /// <exception cref="InvalidOperationException"><paramref name="previous"/> has no configured optimizer.</exception>
    void ContinueOptimizerFrom(ICompiledTrainingPlan<T> previous);

    /// <summary>
    /// Requests bfloat16 storage for the Adam/AdamW moment state (m, v) on the
    /// float fused path (#1745). Halves resident optimizer-state memory while
    /// keeping the fp32 update math, so large models can stay on the fused fast
    /// path instead of dropping to the eager tape for memory. Call before
    /// <see cref="ConfigureOptimizer(OptimizerType, float, float, float, float, float, FusedOptimizerExtras?)"/>;
    /// honored for float Adam/AdamW on CPU and direct GPU backends that implement
    /// compressed optimizer moments.
    /// </summary>
    void RequestBf16MomentStorage(bool enabled);

    /// <summary>
    /// Requests true block-quantized int8 storage for Adam moment state (m, v) on
    /// the float fused path. This mirrors the deterministic 8-bit Adam mode:
    /// one byte per moment element plus a per-block scale, with fp32 math during
    /// the update. Call before <see cref="ConfigureOptimizer(OptimizerType, float, float, float, float, float, FusedOptimizerExtras?)"/>.
    /// This mode is supported only for Adam without weight decay; unsupported
    /// combinations fail fast during optimizer configuration.
    /// </summary>
    /// <param name="enabled">True to request int8 moment storage; false to return to fp32 moments.</param>
    /// <param name="blockSize">Number of elements per quantization block. Must be positive when enabled.</param>
    /// <param name="minQuantizedLength">Parameters with fewer elements keep fp32 moments (bitsandbytes'
    /// <c>min_8bit_size</c>, default 4096); 0 quantizes every parameter.</param>
    void RequestInt8MomentStorage(bool enabled, int blockSize = 2048, int minQuantizedLength = 4096);

    /// <summary>
    /// Configures fused optimizer updates with a per-step
    /// <see cref="LrSchedule"/>. Equivalent to
    /// <see cref="ConfigureOptimizer(OptimizerType, float, float, float, float, float)"/>
    /// but the schedule is evaluated inline inside the kernel-call wrapper
    /// each <see cref="Step"/>, removing the managed-code dispatch cost
    /// of PyTorch's eager <c>LRScheduler.step()</c>. Issue #348.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>BINARY/SOURCE-BREAKING CHANGE WARNING (issue #348):</b> same
    /// rationale as <see cref="EnableCheckpointing"/> — adding to this
    /// interface breaks third-party implementers, but no default-interface
    /// polyfill is possible on net471.
    /// </para>
    /// </remarks>
    void ConfigureOptimizer(
        OptimizerType optimizerType,
        LrSchedule schedule,
        double beta1 = 0.9,
        double beta2 = 0.999,
        double eps = 1e-8,
        double weightDecay = 0,
        FusedOptimizerExtras? extras = null);

    /// <summary>
    /// Configures fused optimizer updates with a per-parameter-group
    /// <see cref="LrSchedule"/>. Each parameter is mapped to a schedule
    /// slot via <paramref name="paramToGroup"/> (parallel to the
    /// compiled parameter array). Single launch, no per-group bookkeeping
    /// in the hot path — schedules are resolved once per group per step,
    /// not once per parameter. PyTorch's <c>param_groups</c> mechanism
    /// dispatches a separate optimizer call per group. Issue #348.
    /// </summary>
    /// <param name="groupSchedules">Per-group learning-rate schedule.
    /// <c>groupSchedules.Count</c> = number of distinct groups.</param>
    /// <param name="paramToGroup">For each compiled parameter (parallel
    /// order), an index into <paramref name="groupSchedules"/>.</param>
    /// <remarks>
    /// <para>
    /// <b>BINARY/SOURCE-BREAKING CHANGE WARNING (issue #348):</b> same
    /// rationale as <see cref="EnableCheckpointing"/>.
    /// </para>
    /// </remarks>
    void ConfigureOptimizerGrouped(
        OptimizerType optimizerType,
        System.Collections.Generic.IReadOnlyList<LrSchedule> groupSchedules,
        System.Collections.Generic.IReadOnlyList<int> paramToGroup,
        double beta1 = 0.9,
        double beta2 = 0.999,
        double eps = 1e-8,
        double weightDecay = 0,
        FusedOptimizerExtras? extras = null);

    /// <summary>
    /// Configures fused optimizer updates where each parameter group may run a DIFFERENT optimizer, not just a
    /// different learning-rate schedule.
    /// </summary>
    /// <param name="optimizerType">The optimizer for every group when <paramref name="groupOptimizerTypes"/> is
    /// null, and the fallback recorded in checkpoints otherwise.</param>
    /// <param name="groupOptimizerTypes">Per-group optimizer, parallel to <paramref name="groupSchedules"/>, or
    /// null for "every group runs <paramref name="optimizerType"/>".</param>
    /// <param name="groupSchedules">Per-group learning-rate schedule.
    /// <c>groupSchedules.Count</c> = number of distinct groups.</param>
    /// <param name="paramToGroup">For each compiled parameter (parallel order), an index into
    /// <paramref name="groupSchedules"/>.</param>
    /// <param name="groupWeightDecays">Per-group weight decay, parallel to <paramref name="groupSchedules"/>, or
    /// null to apply <paramref name="weightDecay"/> everywhere.</param>
    /// <remarks>
    /// <para>
    /// This exists because several published recipes are not expressible with a single optimizer per plan. The
    /// motivating one is LARS, whose papers exclude biases and normalization parameters from the layer-wise
    /// trust ratio AND from weight decay — so those tensors must run plain SGD or SGD-with-momentum at zero
    /// decay while the weight tensors run LARS. With one optimizer per plan the only options were to apply LARS
    /// to biases (wrong) or to refuse to fuse at all (useless).
    /// </para>
    /// <para>
    /// Everything else stays plan-wide: beta1/beta2/eps and <see cref="FusedOptimizerExtras"/> are shared across
    /// groups. Those are per-algorithm constants the recipes above do not vary, and keeping them global holds
    /// the per-step hot path to one array index per parameter.
    /// </para>
    /// <para>
    /// Requires <c>Float32</c> moment storage: bf16/int8 fused moments are an Adam-specific layout chosen once
    /// for the whole plan, and would otherwise silently store one group's moments in a format its kernel does
    /// not read.
    /// </para>
    /// </remarks>
    void ConfigureOptimizerGrouped(
        OptimizerType optimizerType,
        System.Collections.Generic.IReadOnlyList<OptimizerType>? groupOptimizerTypes,
        System.Collections.Generic.IReadOnlyList<LrSchedule> groupSchedules,
        System.Collections.Generic.IReadOnlyList<int> paramToGroup,
        double beta1 = 0.9,
        double beta2 = 0.999,
        double eps = 1e-8,
        double weightDecay = 0,
        System.Collections.Generic.IReadOnlyList<double>? groupWeightDecays = null,
        FusedOptimizerExtras? extras = null);

    /// <summary>
    /// Issue #338 Phase G.4: Enables pre-packed-B caching on the forward
    /// MatMul fast paths. The compiled training plan defaults to
    /// <c>allowCachedB=false</c> (PackB on every call) because the
    /// standard training loop mutates weights in-place between
    /// <see cref="Step"/> calls and a cached pre-pack would serve stale
    /// data. Callers that hold weights frozen (evaluation passes, inference
    /// loops, fine-tuning that freezes a subset of parameters, benchmark
    /// rigs) can opt into the pre-pack cache to amortise PackB cost across
    /// replays.
    /// <para>
    /// MUST be called BEFORE the first <see cref="Step"/> on a fresh plan.
    /// After this is set, <b>any in-place weight mutation invalidates the
    /// cached pack and produces wrong forward outputs</b> — opt-in is
    /// purely an unsafe contract with the caller.
    /// </para>
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>BINARY/SOURCE-BREAKING CHANGE WARNING (issue #338):</b> same
    /// rationale as <see cref="EnableCheckpointing"/>.
    /// </para>
    /// </remarks>
    void EnableFrozenWeightOptimizations();

    /// <summary>
    /// Enables gradient checkpointing for this plan, reducing activation memory from
    /// O(N) to O(sqrt(N)) at the cost of ~33% more compute (each segment's forward
    /// runs twice during backward). Call once after compilation, before the training loop.
    /// </summary>
    /// <param name="segmentSize">Steps per checkpoint segment. 0 = auto (sqrt(N)).</param>
    /// <remarks>
    /// <para>
    /// This setting is reconfigurable per plan: if called multiple times, the most
    /// recent call determines the active checkpointing configuration (previous
    /// segment-size choices are overwritten rather than merged). The checkpointing
    /// system wraps the forward actions; gradients remain numerically equivalent
    /// to the non-checkpointed path within floating-point tolerance.
    /// </para>
    /// <para>
    /// <b>BINARY/SOURCE-BREAKING CHANGE WARNING (issue #165):</b> adding this member to
    /// <see cref="ICompiledTrainingPlan{T}"/> is both a source-breaking change for any
    /// downstream consumer that implements this interface directly (not just uses it)
    /// <b>and</b> a binary-breaking change for already-compiled external implementers
    /// at runtime. The built-in <c>CompiledTrainingPlan&lt;T&gt;</c> in this assembly
    /// is updated alongside this interface addition, so internal consumers are
    /// unaffected — but third-party implementers must recompile against this assembly
    /// and add a corresponding method. No default-interface-member polyfill is
    /// provided because .NET Framework 4.7.1 (one of this library's target frameworks)
    /// does not support default interface members. Added per Issue #165 where the
    /// downstream consumer needed interface-level access (not a concrete-class cast)
    /// to route checkpointing through <see cref="CompiledModelCache{T}"/>.
    /// </para>
    /// </remarks>
    void EnableCheckpointing(int segmentSize = 0);

    /// <summary>
    /// Serializes this training plan to <paramref name="stream"/>. Includes
    /// forward steps, backward functions, gradient buffer shapes, parameter
    /// tensor data, and optimizer state (if configured). Load the result with
    /// <see cref="CompiledPlanLoader.LoadTrainingAsync{T}"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>BINARY/SOURCE-BREAKING CHANGE WARNING (issue #166):</b> same
    /// rationale as <see cref="ICompiledPlan{T}.SaveAsync"/> — no DIM
    /// polyfill on net471.
    /// </para>
    /// </remarks>
    Task SaveAsync(Stream stream, CancellationToken cancellationToken = default);

    /// <summary>
    /// Exports the state of the fused optimizer configured on this plan: per-parameter moments, the
    /// optimizer step (Adam's bias-correction step), LR schedule position, scalar accumulators, moment
    /// storage mode and hyperparameters. Returns <c>null</c> when no optimizer is configured.
    /// </summary>
    /// <returns>An opaque payload for <see cref="ImportOptimizerState(byte[])"/>, or <c>null</c>.</returns>
    /// <remarks>
    /// <para>
    /// A fused optimizer keeps its state inside the plan, not in the caller's optimizer object, so a
    /// caller that checkpoints training must export it here; saving only the optimizer object records
    /// an empty state and a resumed run restarts the optimizer. The payload uses the same format as the
    /// optimizer section of <see cref="SaveAsync"/>, without the traced graph or parameter data, so it
    /// is small and does not depend on the plan's shapes beyond the parameter count.
    /// </para>
    /// <para>
    /// <b>BINARY/SOURCE-BREAKING CHANGE WARNING:</b> same rationale as <see cref="SaveAsync"/> — no DIM
    /// polyfill on net471.
    /// </para>
    /// </remarks>
    byte[]? ExportOptimizerState();

    /// <summary>
    /// Restores fused optimizer state produced by <see cref="ExportOptimizerState()"/>, reconfiguring the
    /// plan's optimizer from it. The next <see cref="Step"/> continues the exported trajectory exactly.
    /// </summary>
    /// <param name="state">A payload from <see cref="ExportOptimizerState()"/>.</param>
    /// <exception cref="ArgumentNullException"><paramref name="state"/> is <c>null</c>.</exception>
    /// <exception cref="InvalidDataException">The payload is corrupt, empty, or was exported from a plan
    /// with a different parameter count or per-parameter state size.</exception>
    void ImportOptimizerState(byte[] state);

    /// <summary>
    /// Returns true when this plan's on-disk format, tensor-codec version,
    /// element type, and hardware fingerprint all match the current runtime.
    /// </summary>
    bool IsCompatibleWith(PlanCompatibilityInfo info);
}

/// <summary>
/// Read-only facts about a compiled training plan that a caller needs to reason about a step it just ran.
/// </summary>
/// <remarks>
/// <para>
/// Separate from <see cref="ICompiledTrainingPlan{T}"/> so adding it breaks no existing implementer of that interface
/// (default interface members are unavailable on .NET Framework). The built-in plan implements both; test for it with
/// <c>plan is ICompiledTrainingPlanIntrospection&lt;T&gt; introspection</c>.
/// </para>
/// <para>
/// A caller uses these to tell apart the two reasons a step can leave every parameter unchanged. Either the update was
/// legitimately zero (a learning rate of 0 at this <see cref="OptimizerStep"/>), or the plan no longer writes the
/// tensors the model reads, which <see cref="OptimizedParameters"/> shows by reference identity.
/// </para>
/// </remarks>
/// <typeparam name="T">The tensor element type.</typeparam>
public interface ICompiledTrainingPlanIntrospection<T>
{
    /// <summary>
    /// The optimizer step the plan applied most recently: the index its learning-rate schedule was evaluated at,
    /// 1 after its first update and 0 before any. <c>ImportOptimizerState</c> sets it to the imported step.
    /// </summary>
    int OptimizerStep { get; }

    /// <summary>
    /// The parameter tensors the plan's optimizer update writes, in the order the plan was compiled with. A plan is
    /// still attached to a model exactly when these are the model's live parameter tensors (reference identity).
    /// </summary>
    IReadOnlyList<Tensor<T>> OptimizedParameters { get; }

    /// <summary>
    /// The learning-rate schedules the optimizer update evaluates - one per parameter group, or one for an ungrouped
    /// plan - and empty before an optimizer is configured. These are the live instances, so after
    /// <c>ImportOptimizerState</c> a caller driving an <see cref="ExternalLrSchedule"/> gets the one the restored plan
    /// reads.
    /// </summary>
    IReadOnlyList<LrSchedule> LearningRateSchedules { get; }
}

/// <summary>
/// The global gradient norm a compiled training plan's global-norm clip computes each step, for a reader (a training
/// monitor) that would otherwise have to reduce every gradient again.
/// </summary>
/// <remarks>
/// Separate from <see cref="ICompiledTrainingPlan{T}"/> so adding it breaks no existing implementer of that interface.
/// The built-in plan implements both; test for it with <c>plan is ICompiledTrainingPlanGradientNorm norms</c>.
/// </remarks>
public interface ICompiledTrainingPlanGradientNorm
{
    /// <summary>
    /// How many steps of this plan computed the global gradient norm, which its global-norm clip
    /// (<see cref="ICompiledTrainingPlan{T}.SetMaxGradNorm"/>) does on every step it is on: eager, device-resident and
    /// captured steps alike. Compare it with the value seen last to tell whether <see cref="TryGetLastGradientNorm"/>
    /// holds a new step's norm.
    /// </summary>
    long GradientNormSteps { get; }

    /// <summary>
    /// The global L2 norm of the parameter gradients before the clip scaled them, from the last step that clipped (what
    /// <c>torch.nn.utils.clip_grad_norm_</c> returns); NaN or infinity when a gradient was. False when no step has
    /// computed one (clipping is off). On a device the norm stays in device memory until this reads it: one download
    /// of a 16-word record, which waits for the step's work to finish.
    /// </summary>
    bool TryGetLastGradientNorm(out double norm);
}

/// <summary>
/// Chooses which side of global-norm gradient clipping a compiled training plan adds its L2 term on.
/// </summary>
/// <remarks>
/// Separate from <see cref="ICompiledTrainingPlan{T}"/> so adding it breaks no existing implementer of that interface
/// (default interface members are unavailable on .NET Framework). The built-in plan implements both; test for it with
/// <c>plan is ICompiledTrainingPlanRegularizationOrder ordered</c>.
/// </remarks>
public interface ICompiledTrainingPlanRegularizationOrder
{
    /// <summary>
    /// Adds <c>strength * parameter</c> to every parameter gradient each step, on the side of gradient clipping that
    /// <paramref name="order"/> names, before the optimizer update. 0 disables it. Replaces any earlier
    /// <see cref="ICompiledTrainingPlan{T}.SetL2Regularization(double)"/> call.
    /// </summary>
    void SetL2Regularization(double strength, GradientRegularizationOrder order);
}

/// <summary>
/// Streams a compiled training plan's fused optimizer state to and from a <see cref="Stream"/>, so a checkpoint of
/// any size is written and read without one in-memory copy of the payload.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="ICompiledTrainingPlan{T}.ExportOptimizerState()"/> returns an array, which caps the payload at 2 GB: the
/// moments of a few hundred million parameters exceed it. The payload format is identical, so an array written by one
/// imports through the other.
/// </para>
/// <para>
/// Separate from <see cref="ICompiledTrainingPlan{T}"/> so adding it breaks no existing implementer of that interface
/// (default interface members are unavailable on .NET Framework). The built-in plan implements both; test for it with
/// <c>plan is ICompiledTrainingPlanStreamedState streamed</c>.
/// </para>
/// </remarks>
public interface ICompiledTrainingPlanStreamedState
{
    /// <summary>
    /// Writes the same payload as <see cref="ICompiledTrainingPlan{T}.ExportOptimizerState()"/> straight to <paramref name="destination"/>,
    /// without building it in memory first. Use it for large models: the array overload is capped at 2 GB (an array's
    /// maximum length), which the moments of a few hundred million parameters already exceed.
    /// </summary>
    /// <param name="destination">A writable stream; it is left open, positioned after the payload.</param>
    /// <returns><c>true</c> when state was written; <c>false</c> (nothing written) when no optimizer is configured.</returns>
    /// <exception cref="ArgumentNullException"><paramref name="destination"/> is <c>null</c>.</exception>
    /// <exception cref="ArgumentException"><paramref name="destination"/> is not writable.</exception>
    bool ExportOptimizerState(Stream destination);

    /// <summary>
    /// Restores fused optimizer state written by <see cref="ExportOptimizerState(Stream)"/> or
    /// <see cref="ICompiledTrainingPlan{T}.ExportOptimizerState()"/>, reading it from <paramref name="source"/> without loading the payload
    /// into one array. The payload is read and validated completely before the plan changes.
    /// </summary>
    /// <param name="source">A readable stream positioned at the payload; it is left open, positioned after it.</param>
    /// <exception cref="ArgumentNullException"><paramref name="source"/> is <c>null</c>.</exception>
    /// <exception cref="ArgumentException"><paramref name="source"/> is not readable.</exception>
    /// <exception cref="InvalidDataException">The payload is corrupt or truncated, or does not match this plan.</exception>
    void ImportOptimizerState(Stream source);
}
