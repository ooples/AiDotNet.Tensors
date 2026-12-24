using System.Threading;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Global configuration for the AiDotNet execution engine.
/// </summary>
/// <remarks>
/// <para>
/// AiDotNetEngine provides a singleton pattern for managing the active execution engine.
/// By default, operations run on the CPU. Users can switch to GPU or other accelerators
/// by setting the Current property.
/// </para>
/// <para><b>For Beginners:</b> This is like a settings panel for your calculations.
///
/// Example usage:
/// <code>
/// // Default: Use CPU
/// var result = vector1.Add(vector2);  // Runs on CPU
///
/// // Switch to GPU
/// AiDotNetEngine.Current = new GpuEngine();
/// var result2 = vector1.Add(vector2);  // Now runs on GPU!
///
/// // Auto-detect best hardware
/// AiDotNetEngine.AutoDetectAndConfigureGpu();
/// </code>
/// </para>
/// </remarks>
public static class AiDotNetEngine
{
    // The current engine and whether the caller assigned it, as ONE immutable reference published with release/acquire
    // semantics. Every writer replaces the pair at once (the setter and detection under their locks, the circuit-breaker
    // trip with a compare-and-swap, since it takes no lock), so no reader or writer ever sees an engine with another
    // writer's flag. Readers need only the latest pair, so the hot read path takes no lock.
    private sealed class EngineSlot
    {
        internal EngineSlot(IEngine engine, bool callerAssigned)
        {
            Engine = engine;
            CallerAssigned = callerAssigned;
        }

        internal IEngine Engine { get; }

        internal bool CallerAssigned { get; }
    }

    private static EngineSlot _slot = new EngineSlot(new CpuEngine(), callerAssigned: false);

    private static IEngine ReadCurrent() => Volatile.Read(ref _slot).Engine;

    /// <summary>
    /// The engine <see cref="Current"/> would return, without completing a deferred GPU detection: for code that only
    /// asks what is configured (a backend deciding whether to prewarm a library) and must not run the detection -
    /// its device probe and readback - from inside an unrelated op.
    /// </summary>
    internal static IEngine PeekCurrent()
        => Volatile.Read(ref _threadOverrides) != 0 && _threadEngine.Value is { } local ? local : ReadCurrent();

    internal static DirectGpu.ModelGpuMemory? ContextModelMemory =>
        Volatile.Read(ref _threadOverrides) != 0 && _threadEngine.Value is { } local
            && local.TryGet<DirectGpuTensorEngine>(out var engine)
            ? engine.ModelMemory : null;

    private static void PublishCurrent(IEngine engine, bool callerAssigned)
        => Volatile.Write(ref _slot, new EngineSlot(engine, callerAssigned));

    // Replaces a published GPU engine with a library CPU engine, by compare-and-swap so a pair published meanwhile by
    // another writer is never overwritten with a stale one. Takes no lock (the circuit-breaker trip uses it).
    private static void DemoteGpuToCpu()
    {
        var observed = Volatile.Read(ref _slot);
        while (observed.Engine.Is<DirectGpuTensorEngine>())
        {
            var seen = Interlocked.CompareExchange(ref _slot, new EngineSlot(new CpuEngine(), callerAssigned: false), observed);
            if (ReferenceEquals(seen, observed)) return;
            observed = seen;
        }
    }

    // Publishes a GPU engine detection adopted, under _adoptionLock, unless the circuit breaker has tripped. The trip
    // takes no lock, so both sides fence: the trip sets the flag, fences and then demotes; this publishes, fences and
    // then re-reads the flag. At least one of them sees the other, so a GPU engine is never left current after a trip.
    private static bool TryPublishAdoptedGpu(DirectGpuTensorEngine engine)
    {
        if (_gpuCircuitBroken) return false;
        PublishCurrent(engine, callerAssigned: false);
        Interlocked.MemoryBarrier();
        if (!_gpuCircuitBroken) return true;
        DemoteGpuToCpu();
        return false;
    }

    // The GPU engine AutoDetectAndConfigureGpu created. It is never disposed by a demotion: an op that read Current
    // before the swap still holds the engine (each of its GPU paths borrows the backend through TryGetBackend with no
    // release point), so disposing it under that op frees native handles mid-kernel (a cudnnSetStream access
    // violation on the CUDA lane). A demotion parks it instead and the next adoption reinstalls the same engine, so
    // repeated reset/adopt cycles reuse one CUDA context rather than leaking one per cycle. An engine a caller
    // assigned to Current is the caller's and is never touched. Guarded by _adoptionLock with every write of Current.
    private static DirectGpuTensorEngine? _adoptedGpu;
    private static readonly object _adoptionLock = new object();

    // An AsyncLocal, not a thread-static: the override flows into work the calling code starts (Task.Run, Parallel.For
    // workers, awaits), so a program trace sees engine calls made on worker threads instead of silently missing them.
    private static readonly AsyncLocal<IEngine?> _threadEngine = new();
    private static int _threadOverrides;

    // The module initializer's GPU detection, owed until something first asks for the engine. Detecting at assembly
    // load made every consumer pay for it (an OpenCL/CUDA probe, about two seconds and a page of driver log), also
    // the ones that only call the SIMD kernels or the helpers and never touch an engine. 1 while it is still owed.
#if NET6_0_OR_GREATER
    private static int _deferredDetection;
#else
    // These targets have no module initializer to record the owed detection, so it is owed from the start: the first
    // read of Current then honors the opt-ins (and refuses an unmet required backend) exactly as on .NET 6+.
    private static int _deferredDetection = 1;
#endif
    // The verbosity the owed detection runs with; null until something records it (the module initializer, or an
    // opt-in), when the detection reads DirectGpuEngineOptions.VerboseInitialization itself.
    private static bool? _deferredVerbose;
    private static readonly object _deferredLock = new object();

    // Set on the thread that is running the owed detection, whose own reads of Current must not start it again.
    [ThreadStatic] private static bool t_completingDeferred;

    /// <summary>
    /// Runs the calling execution context (the calling thread and the work it starts) on <paramref name="engine"/> until
    /// the returned scope is disposed, while every other thread keeps the process-wide <see cref="Current"/>. For two
    /// models on two devices in one process: a frozen teacher too large for the GPU served by the CPU engine from a
    /// data-loader worker while the student trains on the GPU engine. Scopes nest; dispose them in reverse order.
    /// </summary>
    /// <param name="engine">The engine <see cref="Current"/> returns inside the scope.</param>
    /// <returns>The scope; disposing it restores the engine the context saw before.</returns>
    public static System.IDisposable UseInCurrentContext(IEngine engine) => PushThreadEngine(engine);

    /// <summary>
    /// Makes <see cref="Current"/> return <paramref name="engine"/> in the calling execution context (the calling thread
    /// and work it starts), until the returned scope is disposed. Other threads keep seeing the process-wide engine. Scopes nest.
    /// </summary>
    internal static System.IDisposable PushThreadEngine(IEngine engine)
    {
        if (engine is null) throw new System.ArgumentNullException(nameof(engine));
        var previous = _threadEngine.Value;
        _threadEngine.Value = engine;
        Interlocked.Increment(ref _threadOverrides);
        return new ThreadEngineScope(previous);
    }

    private sealed class ThreadEngineScope : System.IDisposable
    {
        private readonly IEngine? _previous;
        private int _disposed;
        public ThreadEngineScope(IEngine? previous) => _previous = previous;
        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            _threadEngine.Value = _previous;
            Interlocked.Decrement(ref _threadOverrides);
        }
    }

    // True while Current holds an engine the caller assigned through the setter, as opposed to the startup CPU engine,
    // one auto-detection adopted, or one a reset/release installed. Part of the published pair (EngineSlot).
    private static bool CallerAssignedNow => Volatile.Read(ref _slot).CallerAssigned;

    /// <summary>
    /// Records that the module initializer's GPU detection is owed. It runs on the first read of
    /// <see cref="Current"/>, so an engine is detected exactly when one is first needed and a process that
    /// never needs one never probes for a GPU.
    /// </summary>
    internal static void DeferGpuAutoDetection(bool verbose)
    {
        _deferredVerbose = verbose;
        Volatile.Write(ref _deferredDetection, 1);
    }

    /// <summary>
    /// A backend became required (<see cref="DirectGpu.GpuBackendOptions.RequiredBackend"/>): owes the detection again,
    /// so the next read of <see cref="Current"/> enforces the requirement even when an earlier read, made before any
    /// opt-in, already settled on the CPU engine. An engine the caller assigned stands.
    /// </summary>
    internal static void OweDetectionForRequiredBackend()
    {
        lock (_deferredLock)
        {
            if (CallerAssignedNow) return;
            Volatile.Write(ref _deferredDetection, 1);
        }
    }

    /// <summary>
    /// Withdraws a detection that is owed and has not run, unless a required backend still has to be checked. A GPU
    /// engine already adopted stays.
    /// </summary>
    internal static void CancelDeferredGpuAutoDetection()
    {
        lock (_deferredLock)
        {
            if (global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend != GpuBackendType.None) return;
            Volatile.Write(ref _deferredDetection, 0);
        }
    }

    /// <summary>Whether the module initializer's GPU detection has been requested and has not run yet.</summary>
    internal static bool IsGpuAutoDetectionDeferred => Volatile.Read(ref _deferredDetection) != 0;

    // A required backend's failed detection, with the requirement it failed under: rethrown by every later read of
    // Current without probing again, until an engine is assigned or the requirement changes.
    private static (System.Runtime.ExceptionServices.ExceptionDispatchInfo Failure, GpuBackendType Required)? _requiredDetectionFailure;

    // Other threads that read Current while the detection runs wait here, so no thread starts work on the CPU
    // engine a moment before the GPU engine is adopted. Detection does not throw into the property getter, except
    // when GpuBackendOptions.RequiredBackend is set and cannot be met: then handing out the CPU engine would be the
    // silent substitution the requirement forbids.
    private static void CompleteDeferredGpuDetection()
    {
        lock (_deferredLock)
        {
            if (Volatile.Read(ref _deferredDetection) == 0) return;
            // A sticky device fault makes any required backend unusable, even if detection is also
            // disabled or a previous probe failed. Preserve the fault before replaying either error.
            if (_gpuCircuitBroken) ThrowIfTrippedUnderRequirement();
            if (_requiredDetectionFailure is { } failed && failed.Required == global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend)
                failed.Failure.Throw();
            // The GPU is an opt-in (EngineOptions.AutoDetectGpu, or a required backend, which names the GPU the caller
            // wants). Without one the process stays on the CPU engine and loads no GPU runtime: picking whichever
            // backend a machine happens to have changed results from one machine to the next.
            if (!EngineOptions.AutoDetectGpu
                && global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend == GpuBackendType.None)
            {
                Volatile.Write(ref _deferredDetection, 0);
                return;
            }
            t_completingDeferred = true;
            try
            {
                // Before the engine loads the OpenCL runtime, which reads these once; not in a process that disabled
                // the GPU, which loads no runtime (and whose child processes would inherit them).
                if (!EngineOptions.DisableGpu)
                    DirectGpu.OpenCL.OpenClRuntimeDefaults.Apply();
                AutoDetectAndConfigureGpu(
                    _deferredVerbose ?? DirectGpu.DirectGpuEngineOptions.VerboseInitialization);
            }
#pragma warning disable CA1031 // A failed probe leaves the CPU engine in place, as it did at module load.
            catch (Exception) when (global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend == GpuBackendType.None)
#pragma warning restore CA1031
            {
                // AutoDetectAndConfigureGpu already falls back to CPU on its own failures; this guards the rest.
            }
            catch (Exception failure)
            {
                // A required backend failed. The detection stays owed, so every later read of Current throws this
                // failure again (without probing again) instead of handing out the CPU engine the caller ruled out.
                // Assigning an engine explicitly clears it.
                t_completingDeferred = false;
                _requiredDetectionFailure = (System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(failure),
                    global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend);
                throw;
            }
            t_completingDeferred = false;
            Volatile.Write(ref _deferredDetection, 0);
        }
    }

    /// <summary>
    /// What an engine op does with a tensor whose GPU buffer belongs to another backend (placed while a different
    /// engine was <see cref="Current"/>). Default <see cref="CrossBackendTensorPolicy.MigrateWarn"/>: the tensor moves
    /// to the op's backend once and one line is logged; <see cref="CrossBackendTensorPolicy.Throw"/> gives PyTorch's
    /// "Expected all tensors to be on the same device" behaviour.
    /// </summary>
    public static CrossBackendTensorPolicy CrossBackendPolicy
    {
        get => (CrossBackendTensorPolicy)Volatile.Read(ref _crossBackendPolicy);
        set
        {
            if (value is not (CrossBackendTensorPolicy.MigrateWarn or CrossBackendTensorPolicy.Migrate
                or CrossBackendTensorPolicy.Throw))
                throw new ArgumentOutOfRangeException(nameof(value), value, "Unknown cross-backend policy.");
            Volatile.Write(ref _crossBackendPolicy, (int)value);
        }
    }
    private static int _crossBackendPolicy = (int)CrossBackendTensorPolicy.MigrateWarn;

    /// <summary>
    /// Gets or sets the current execution engine.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Changing the engine affects all subsequent operations. The change is global
    /// and thread-safe. Uses lock-free Volatile.Read/Write for optimal performance
    /// on the hot read path.
    /// </para>
    /// <para><b>For Beginners:</b> This is like choosing between CPU and GPU mode.
    ///
    /// Common patterns:
    /// <code>
    /// // Use CPU (default, works for all types)
    /// AiDotNetEngine.Current = new CpuEngine();
    ///
    /// // Use GPU (faster for float, fallback to CPU for other types)
    /// AiDotNetEngine.Current = new GpuEngine();
    ///
    /// // Auto-detect now
    /// AiDotNetEngine.AutoDetectAndConfigureGpu();
    ///
    /// // Or opt in once at startup: the first read of Current then detects the GPU
    /// EngineOptions.AutoDetectGpu = true;
    /// </code>
    /// The default is the CPU engine on every machine; a GPU is used only after one of the opt-ins above.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when attempting to set to null.</exception>
    public static IEngine Current
    {
        get
        {
            // A thread override (a program trace) is visible only to the thread that installed it. The counter keeps
            // the thread-static read off the hot path while no override exists anywhere.
            if (Volatile.Read(ref _threadOverrides) != 0 && _threadEngine.Value is { } local) return local;
            if (Volatile.Read(ref _deferredDetection) != 0 && !t_completingDeferred) CompleteDeferredGpuDetection();
            if (_gpuCircuitBroken) ThrowIfTrippedUnderRequirement();
            return ReadCurrent();
        }
        set
        {
            if (value == null)
            {
                throw new ArgumentNullException(nameof(value), "Engine cannot be null");
            }

            AssignCurrent(value);
        }
    }

    // The locks order this assignment against deferred detection and adoption, which also publish an engine. They do
    // not guard reads: Current's getter is lock-free by design and sees the reference through its volatile publication.
    private static void AssignCurrent(IEngine value)
    {
        // An engine the caller chose before anything asked for one stands; the owed detection must not replace it.
        lock (_deferredLock)
        lock (_adoptionLock)
        {
            Volatile.Write(ref _deferredDetection, 0);
            _requiredDetectionFailure = null;
            // Handing back the engine auto-detection adopted (a test restoring a saved engine) is not a choice.
            PublishCurrent(value, callerAssigned: !ReferenceEquals(value, _adoptedGpu));
        }
    }

    /// <summary>
    /// Gets whether <see cref="Current"/> holds an engine the caller assigned through its setter, rather than the
    /// startup CPU engine, an engine <see cref="AutoDetectAndConfigureGpu(bool)"/> adopted, or the CPU engine
    /// <see cref="ResetToCpu"/> installed.
    /// </summary>
    /// <remarks>
    /// A caller-assigned engine is an explicit choice. Code that auto-detects hardware only as a default (for example a
    /// model builder with no GPU configuration) should leave it in place instead of calling
    /// <see cref="AutoDetectAndConfigureGpu(bool)"/>, which adopts the GPU whenever one passes its probe. An explicit
    /// call to <see cref="AutoDetectAndConfigureGpu(bool)"/> that installs an engine (a new or previously adopted GPU
    /// engine, or the CPU engine once the circuit breaker has tripped) clears this flag. When <see cref="Current"/>
    /// already is a GPU-capable <see cref="DirectGpuTensorEngine"/>, the call keeps that engine and leaves the flag as it
    /// was, so a GPU engine the caller assigned stays caller-assigned. The flag is also cleared when the GPU circuit
    /// breaker replaces a GPU engine with the CPU engine.
    /// </remarks>
    public static bool IsCallerAssigned => CallerAssignedNow;

    /// <summary>
    /// User-configurable log sink for engine-level events (GPU auto-detect status,
    /// engine resets, etc.). When non-null, replaces the default Console.WriteLine
    /// destination — wire to your own logger (Microsoft.Extensions.Logging, Serilog,
    /// xUnit ITestOutputHelper, structured-event bus, etc.). Defaults to null
    /// (Console output preserved for backwards-compat) but settable at any time;
    /// changes take effect on the next event emission.
    /// </summary>
    /// <example>
    /// <code>
    /// // Route engine events to ILogger:
    /// AiDotNetEngine.Logger = msg =&gt; logger.LogInformation(msg);
    ///
    /// // Suppress all engine output:
    /// AiDotNetEngine.Logger = _ =&gt; { };
    ///
    /// // Restore default Console output:
    /// AiDotNetEngine.Logger = null;
    /// </code>
    /// </example>
    public static Action<string>? Logger { get; set; }

    /// <summary>
    /// Emits an opt-in diagnostic line (the caller checked its own switch) through the same sink as the engine's
    /// status lines: <see cref="Logger"/> when set, else the console, silenced by <c>AIDOTNET_QUIET</c>.
    /// </summary>
    internal static void LogDiagnostic(string message) => EmitLog(message, verbose: true);

    /// <summary>
    /// Emits an engine log line. Honors (in order) the explicit <paramref name="verbose"/>
    /// flag passed by the caller, the <c>AIDOTNET_QUIET</c> env var (forces silence), and
    /// the <see cref="Logger"/> callback (overrides Console destination).
    /// </summary>
    private static void EmitLog(string message, bool verbose)
    {
        if (!verbose) return;
        // AIDOTNET_QUIET forces silence regardless of caller's verbose flag.
        // Lets users globally silence engine chatter from a single env var
        // without threading the flag through every caller.
        if (EngineOptions.Quiet)
            return;

        // Guard sink invocation — a user-supplied Logger callback that
        // throws (broken ILogger pipeline, disposed sink, malformed format
        // string) must NOT break engine startup or ResetToCpu. Same logic
        // for Console.WriteLine: a redirected/closed stdout (Windows
        // service contexts, build hosts piping logs through a fragile
        // wrapper) can throw IOException, and the engine has no business
        // failing because the host's log transport is misconfigured.
        var sink = Logger;
        if (sink is not null)
        {
            try { sink(message); return; }
            catch { /* sink errors are non-fatal — fall through to Console */ }
        }
        try { Console.WriteLine(message); }
        catch { /* stdout transport errors are non-fatal */ }
    }

    /// <summary>
    /// Automatically detects and configures GPU acceleration if available.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Attempts to initialize DirectGpu acceleration. If successful, the <see cref="Current"/>
    /// engine is switched to <c>DirectGpuTensorEngine</c>. If GPU is not available or
    /// initialization fails, the engine remains on <c>CpuEngine</c>.
    /// </para>
    /// <para><b>For Beginners:</b> Call this once at application startup for automatic optimization.
    /// <code>
    /// // In your Program.cs or Main():
    /// AiDotNetEngine.AutoDetectAndConfigureGpu();
    ///
    /// // Now all operations will automatically use GPU if available!
    /// </code>
    /// Safe to call even without a GPU — falls back to CPU silently.</para>
    /// <para>
    /// Original parameterless overload. Preserved as a distinct method (not collapsed
    /// into a <c>verbose = true</c> default on the verbose-aware overload below) so
    /// previously-compiled consumers that took a binary reference to
    /// <c>AutoDetectAndConfigureGpu()</c> keep linking against the same metadata signature.
    /// Forwards to <see cref="AutoDetectAndConfigureGpu(bool)"/> with verbose enabled.</para>
    /// </remarks>
    /// <returns>True if GPU was successfully configured, false otherwise.</returns>
    public static bool AutoDetectAndConfigureGpu()
        => AutoDetectAndConfigureGpu(verbose: true);

    /// <summary>
    /// Verbose-aware overload of <see cref="AutoDetectAndConfigureGpu()"/>. Same GPU
    /// detection / fallback behavior; the <paramref name="verbose"/> flag gates whether
    /// the status banner is emitted through the configured log sink.
    /// </summary>
    /// <param name="verbose">When true, emits status via <see cref="Logger"/>
    /// if set, otherwise Console.WriteLine. Pass false for module-init or library-internal
    /// use where polluting stdout is undesirable (test runners, hosted services, anything
    /// parsing stdout). Override globally via the <c>AIDOTNET_QUIET</c> env var — when
    /// set to any non-empty value, suppresses output regardless of this parameter.
    /// Plug your own log sink via the <see cref="Logger"/> property.</param>
    /// <returns>True if GPU was successfully configured, false otherwise.</returns>
    public static bool AutoDetectAndConfigureGpu(bool verbose)
    {
        // An explicit call is the detection; nothing is owed after it. Cleared only on the paths that complete: one that
        // refuses (a required backend the opt-out or the breaker rules out) leaves it owed, so Current refuses too.
        void Detected() { if (!t_completingDeferred) Volatile.Write(ref _deferredDetection, 0); }

        // Honor the AIDOTNET_DISABLE_GPU opt-out HERE, not only at module-init. Callers such as the
        // AiModelBuilder facade re-enter this method on every BuildAsync (its default, no-GPU-config
        // path auto-detects), so a process that disabled GPU must stay on CPU instead of repeatedly
        // re-adopting the GPU engine (the "GPU acceleration enabled" churn seen in CPU-only runs).
        if (EngineOptions.DisableGpu)
        {
            if (global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend is var requiredWhileDisabled && requiredWhileDisabled != GpuBackendType.None)
                throw new InvalidOperationException(
                    $"{nameof(global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions)}.{nameof(global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend)} is {requiredWhileDisabled}, "
                    + "but AIDOTNET_DISABLE_GPU disables GPU detection; unset one of them.");
            Detected();
            if (Current.Is<DirectGpuTensorEngine>())
            {
                SwitchToCpuEngine();
            }

            return false;
        }

        // Once the GPU circuit breaker has tripped (a sticky CUDA fault corrupted the context),
        // never re-adopt the GPU for the rest of the process — re-engaging would immediately fault
        // again on the dead context. Stay on CPU.
        if (_gpuCircuitBroken)
        {
            // Superseded engines of other backends are still released here: a CUDA fault does not affect them, and every
            // later detection returns at this point, so it is the only place a detection can release them.
            ReleaseSupersededGpu(null);
            if (global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend is var requiredWhileBroken && requiredWhileBroken != GpuBackendType.None)
                throw new InvalidOperationException(
                    $"{nameof(global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions)}.{nameof(global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend)} is {requiredWhileBroken}, "
                    + "but the GPU circuit breaker has tripped (a sticky device fault): the GPU cannot be used again in this process.");
            Detected();
            SwitchToCpuEngine();
            return false;
        }
        Detected();
        ReleaseSupersededGpu(null);   // superseded engines whose ops have finished since the last adoption

        // Reuse the already-adopted, working GPU engine instead of reconstructing the CUDA context,
        // cuBLAS handle, and ~47 kernel modules on every call. The AiModelBuilder facade re-enters this
        // method on every BuildAsync (its default, no-GPU-config path auto-detects), so without this
        // guard each model build paid a full GPU re-init — and leaked the previous engine, since the
        // success path below overwrites Current without disposing it. A whole tournament of small models
        // therefore spent most of its time rebuilding (and leaking) GPU contexts. The circuit-breaker and
        // disable checks above already cover the cases where the current engine must NOT be reused.
        if (Current.TryGet<DirectGpuTensorEngine>(out var adopted) && adopted.SupportsGpu && SatisfiesRequiredBackend(adopted))
        {
            return true;
        }

        // A demotion parked the engine this class adopted earlier: reinstall it rather than build a second context.
        lock (_adoptionLock)
        {
            var parked = _adoptedGpu;
            if (parked is not null && !parked.IsDisposed && parked.SupportsGpu && SatisfiesRequiredBackend(parked))
                return TryPublishAdoptedGpu(parked) || AbandonAfterTrip(null, null);
        }

        DirectGpuTensorEngine? superseded = null;
        try
        {
            var gpuEngine = new DirectGpuTensorEngine();
            bool supportsGpu = gpuEngine.SupportsGpu;
            bool lostRace = false;
            bool published = false;

            if (supportsGpu && GpuPassesCorrectnessProbe(gpuEngine))
            {
                lock (_adoptionLock)
                {
                    // Another thread adopted while this one probed: keep its engine. This one was never published,
                    // so no other thread can hold it and disposing it (below, after the lock) is safe.
                    if (_adoptedGpu is { IsDisposed: false } winner && winner.SupportsGpu && SatisfiesRequiredBackend(winner))
                    {
                        lostRace = true;
                        published = TryPublishAdoptedGpu(winner);
                    }
                    else if (!_gpuCircuitBroken)
                    {
                        // An engine parked earlier on a backend the requirement now rules out is superseded: released
                        // below (after its ops drain), not left holding its context for the life of the process.
                        superseded = _adoptedGpu is { IsDisposed: false } old && !ReferenceEquals(old, gpuEngine) ? old : null;
                        _adoptedGpu = gpuEngine;
                        published = TryPublishAdoptedGpu(gpuEngine);
                    }
                }
                // Disposed outside the adoption lock: a dispose takes the backend's context lock, which CUDA error paths
                // hold while they trip the breaker, so disposing under the adoption lock inverted the order.
                // A trip during the probe: the context this engine shares is corrupted, so it is neither published nor
                // torn down (the process exit reclaims it), and the CPU engine stays.
                if (_gpuCircuitBroken) return AbandonAfterTrip(gpuEngine, superseded);
                if (lostRace)
                {
                    try { gpuEngine.Dispose(); }
                    catch (Exception ex) when (ex is not OutOfMemoryException)
                    {
                        // The winner is published either way: a failed dispose of the unused engine must not undo that.
                        EmitLog($"[AiDotNet] Disposing an unused GPU engine failed: {ex.Message}", verbose);
                    }
                    return published;
                }
                if (superseded is not null) ReleaseSupersededGpu(superseded);
                TryRegisterGpuOffloadAllocator(gpuEngine, verbose);
                EmitLog($"[AiDotNet] GPU acceleration enabled: {gpuEngine.Name}", verbose);
                return true;
            }

            // SupportsGpu only reports that a device exists and the engine
            // constructed — NOT that it computes correctly. Some drivers/devices
            // (and misconfigured OpenCL stacks) construct fine but then throw or
            // return garbage at runtime; adopting such a backend makes EVERY
            // downstream op crash or silently produce wrong results. The probe
            // above runs a tiny known-answer op and only adopts the GPU when it
            // returns the right values, else we dispose it and stay on CPU. This
            // is a self-validation gate, not a CPU force — a working GPU is still
            // adopted.
            // A probe that faulted the device trips the breaker and reports a failed check: that engine shares the
            // corrupted context, so it is kept, not torn down, and the trip is what is reported.
            if (_gpuCircuitBroken) return AbandonAfterTrip(gpuEngine, null);
            gpuEngine.Dispose();
            string why = supportsGpu
                ? "GPU detected but failed its correctness self-check"
                : "GPU not available";
            if (global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend is var required && required != GpuBackendType.None)
                throw new InvalidOperationException(
                    $"{nameof(global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions)}.{nameof(global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend)} is {required}: " +
                    $"{why}; refusing to fall back to the CPU.");
            EmitLog($"[AiDotNet] {why}, using CPU", verbose);
            return false;
        }
        catch (Exception ex) when (global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend == GpuBackendType.None
            && !global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.IsConfigurationError(ex))
        {
            EmitLog($"[AiDotNet] Failed to initialize DirectGpu: {ex.Message}", verbose);
            EmitLog("[AiDotNet] Falling back to CPU", verbose);
            return false;
        }
    }

    /// <summary>
    /// Runs a tiny known-answer workload on <paramref name="gpuEngine"/> and verifies the
    /// result, so a device that is present but computes incorrectly (driver/runtime issues,
    /// misconfigured OpenCL stacks) is rejected before it becomes <see cref="Current"/>.
    /// </summary>
    /// <remarks>
    /// Validates the full compute + host-readback path — the same path that otherwise
    /// surfaces as a runtime crash or all-zero results downstream. A 2×2 matmul has a unique
    /// exact integer answer in FP32, so a correct backend matches it bit-for-bit; any throw,
    /// NaN, or wrong value fails the probe. Returns false (never throws) so module-init
    /// auto-detection always degrades gracefully to CPU.
    /// </remarks>
    private static bool GpuPassesCorrectnessProbe(DirectGpuTensorEngine gpuEngine)
    {
        // Detection runs from whichever op first resolves Current: its transfers are the detection's, not that op's.
        using var detection = DirectGpu.GpuLaunchProbe.DetectionScope();
        try
        {
            // [[1,2],[3,4]] @ [[5,6],[7,8]] == [[19,22],[43,50]]
            var a = new LinearAlgebra.Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });
            var b = new LinearAlgebra.Tensor<float>(new float[] { 5f, 6f, 7f, 8f }, new[] { 2, 2 });
            var result = ((IEngine)gpuEngine).TensorMatMul(a, b);

            if (result == null || result.Length != 4)
                return false;

            ReadOnlySpan<float> expected = stackalloc float[] { 19f, 22f, 43f, 50f };
            for (int i = 0; i < 4; i++)
            {
                float v = result.GetFlatIndexValue(i);
                if (float.IsNaN(v) || Math.Abs(v - expected[i]) > 1e-3f)
                    return false;
            }

            return true;
        }
        catch
        {
            // Any failure (kernel build, allocation, readback, dispatch) means the
            // device can't be trusted for real work — reject it and fall back to CPU.
            return false;
        }
    }

    /// <summary>
    /// Registers the GPU offload allocator for <paramref name="gpuEngine"/> when the registry has none. Adoption does this
    /// once; <c>WeightRegistry.Reset</c> or a <c>Configure</c> without an allocator removes it for the rest of the
    /// process, after which pinned tensors silently stay on the host. A caller that needs device-resident weights again
    /// asks for it here. A usable allocator that is already registered is left alone; one whose context has gone away
    /// (it shared the context of an engine that was since disposed) is replaced, since it can serve nothing.
    /// </summary>
    internal static void EnsureGpuOffloadAllocator(DirectGpuTensorEngine gpuEngine)
    {
        if (gpuEngine is null) throw new ArgumentNullException(nameof(gpuEngine));
        TryRegisterGpuOffloadAllocator(gpuEngine, verbose: false, replaceUnusable: true);
    }

    /// <summary>
    /// Why a tensor rented with <c>RentPinnedOnGpu</c> would not be device-resident right now, or "usable". The offload
    /// allocator is process-wide state with several ways to be out of service; a caller that only sees the CPU fallback
    /// cannot tell which.
    /// </summary>
    internal static string DescribeGpuOffloadAllocatorState()
    {
        var allocator = LinearAlgebra.WeightRegistry.OffloadAllocator;
        if (allocator is null) return "no offload allocator is registered";
        if (GpuCircuitBroken) return "the GPU circuit breaker is open";
        string kind = allocator.GetType().Name;
        if (allocator is not DirectGpu.IGpuDevicePointerWrapper) return kind + " cannot wrap a device pointer";
        return allocator.IsAvailable ? "usable (" + kind + ")" : kind + " reports unavailable (disposed, or its context is no longer live)";
    }

    /// <summary>
    /// Auto-registers the GPU offload allocator that matches the adopted backend
    /// so weights/optimizer-moments tagged <see cref="LinearAlgebra.WeightLifetime.GpuPinned"/>
    /// (via <c>TensorAllocator.RentPinnedOnGpu</c>) actually become GPU-resident.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Without this, <see cref="LinearAlgebra.WeightRegistry.OffloadAllocator"/> stays
    /// null after GPU adoption, <c>RentPinnedOnGpu</c> silently falls back to CPU-pinned
    /// memory, <c>Tensor.TryGetGpuBuffer()</c> returns null for those tensors, and the
    /// GPU-resident optimizer step (<c>GpuOptimizer.TryXStep</c> → <c>backend.XUpdate</c>)
    /// can never fire — every optimizer silently runs the CPU weight update. This was the
    /// missing keystone behind the GPU-resident-optimizer path never executing on GPU.
    /// </para>
    /// <para>
    /// Only CUDA ships an offload allocator that is also an
    /// <c>IGpuDevicePointerWrapper</c> (the contract <c>TryGetGpuBuffer</c> needs to wrap
    /// an externally-owned device pointer), so GPU-resident weights are CUDA-only today;
    /// other backends keep CPU-resident moments and the optimizer falls back to CPU there.
    /// Best-effort: any failure leaves the registry unconfigured and GPU compute still works.
    /// </para>
    /// </remarks>
    private static void TryRegisterGpuOffloadAllocator(DirectGpuTensorEngine gpuEngine, bool verbose, bool replaceUnusable = false)
    {
        try
        {
            // Respect an allocator a caller already configured — don't stomp it. A dead one is only replaced on request.
            if (LinearAlgebra.WeightRegistry.OffloadAllocator is { } existing && (!replaceUnusable || existing.IsAvailable))
                return;

            var directGpu = ((IEngine)gpuEngine).DirectGpu;
            var backendName = directGpu?.BackendName?.ToUpperInvariant();
            DirectGpu.IGpuOffloadAllocator? allocator = backendName switch
            {
                // Share the compute backend's CUDA context so pinned moment/weight
                // buffers live in the SAME context as the optimizer kernels that
                // read them — no cross-context access (which made the GPU-resident
                // optimizer's host-readback sync flaky).
                "CUDA" or "NVIDIA" => new DirectGpu.CUDA.CudaOffloadAllocator(
                    directGpu?.Backend is DirectGpu.IThreadContextBackend context ? context.NativeContextHandle : IntPtr.Zero),
                // Hip/Metal/OpenCl/Vulkan/WebGpu offload allocators exist but are
                // not IGpuDevicePointerWrapper yet, so they cannot back a
                // GPU-resident weight buffer. Leave the registry unconfigured for
                // them (CPU-resident moments, CPU optimizer fallback).
                _ => null,
            };

            if (allocator is null)
                return;

            if (!allocator.IsAvailable)
            {
                allocator.Dispose();
                return;
            }

            LinearAlgebra.WeightRegistry.Configure(LinearAlgebra.WeightRegistry.CurrentOptions, allocator);
            EmitLog($"[AiDotNet] GPU offload allocator registered ({backendName}) — weights/optimizer moments can be GPU-resident", verbose);
        }
        catch (Exception ex)
        {
            // Non-fatal: GPU compute works without GPU-resident weights; the
            // optimizer simply keeps its CPU fallback.
            EmitLog($"[AiDotNet] GPU offload allocator registration skipped: {ex.Message}", verbose);
        }
    }

    /// <summary>
    /// Swaps <see cref="Current"/> to a fresh <see cref="CpuEngine"/> when forcing CPU (the AIDOTNET_DISABLE_GPU
    /// opt-out, the circuit-breaker check, or an explicit reset). The engine this class adopted is parked, not
    /// disposed, and the next adoption reinstalls it, so a reset/adopt cycle neither leaks a CUDA context nor frees
    /// one under an op still running on it.
    /// </summary>
    /// <remarks>
    /// A plain <see cref="CpuEngine"/> that is already current is kept. <see cref="Current"/> is process-wide and read
    /// on every operation, so replacing it swaps the engine under work running on other threads; a training step that
    /// straddled the swap lost its update (measured in AiDotNet: 3 of 20 steps while another thread reset to CPU). A
    /// CPU engine carries no state a reset would clear, so the swap bought nothing. The swap runs under the same lock
    /// as adoption, so a demotion and an adoption cannot interleave and two concurrent resets install one CPU engine.
    /// A demoted GPU engine is not disposed: an op on another thread may still be running on it. The engine this class
    /// adopted is parked for the next adoption; one a caller assigned stays the caller's.
    /// </remarks>
    private static void SwitchToCpuEngine()
    {
        // A caller that asked for the CPU engine before anything read Current must not get the GPU on that read.
        DirectGpuTensorEngine? parked = null;
        lock (_deferredLock)
        lock (_adoptionLock)
        {
            if (!t_completingDeferred) Volatile.Write(ref _deferredDetection, 0);
            var observed = ReadCurrent();
            // A reset hands the choice back to the library either way, also when it keeps a plain CPU engine.
            if (observed is not null && observed.Unwrap().GetType() == typeof(CpuEngine))
            {
                PublishCurrent(observed, callerAssigned: false);
                return;
            }
            PublishCurrent(new CpuEngine(), callerAssigned: false);
            if (observed.TryGet<DirectGpuTensorEngine>(out var gpu) && ReferenceEquals(gpu, _adoptedGpu)) parked = gpu;
        }

        // The parked engine keeps its context for the next adoption, but not memory nothing uses: free the device
        // buffers only unreachable objects hold and the pool's retained ones (torch.cuda.empty_cache). Never on a
        // context the circuit breaker found corrupted, where any native call can fault.
        if (parked is not null && !_gpuCircuitBroken)
        {
            try { parked.ReleaseUnusedDeviceMemory(); }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                // Best effort: memory not freed here is freed with the engine, so a native failure only costs the trim.
                EmitLog($"[AiDotNet] Releasing unused GPU memory on reset failed: {ex.Message}", verbose: true);
            }
        }
    }

    /// <summary>
    /// Drops the arrays of large CPU results that are kept for reuse after their results were collected or released,
    /// and the calling thread's cached float and double buffers, so the GC can reclaim them (and return the memory to
    /// the OS once it compacts). Arrays of results that are still alive are never touched.
    /// </summary>
    /// <remarks>
    /// Large results (at least the large-object threshold) reuse the arrays of earlier results nobody needs any more,
    /// which skips the page faults and zeroing of a fresh large allocation. Up to
    /// <see cref="TensorMemoryOptions.ResultRecycleFreeCapBytes"/> of such arrays (64 MiB by default) stay held between
    /// calls, also after a full collection. Call this
    /// when a job ends and the process will sit idle, to give that memory back too; call it on each worker thread to
    /// clear that thread's buffer cache as well. The next large results then allocate fresh arrays again. Safe to call
    /// from any thread at any time; on .NET Framework, where large results are not recycled, it only clears the
    /// thread's cache.
    /// </remarks>
    /// <returns>The bytes of tracked result arrays released (the thread cache's buffers are not counted).</returns>
    public static long ReleaseCachedResults()
    {
        // First, so the arrays the cache held for disposed results (parked in the tracker) become free and go too.
        ThreadLocalTensorCache<float>.Clear();
        ThreadLocalTensorCache<double>.Clear();
        return ResultBufferTracker.ReleaseFree();
    }

    /// <summary>
    /// Frees the GPU engine <see cref="AutoDetectAndConfigureGpu()"/> adopted, whether it is current or parked by
    /// <see cref="ResetToCpu"/>: its CUDA (or other backend) context, kernel modules and device memory. Ops other
    /// threads are running on it finish first; new ops take their CPU paths. Every pending device result is downloaded
    /// before its buffer is freed, so no tensor loses its data. The next auto-detection builds a new engine.
    /// </summary>
    /// <remarks>
    /// A reset alone keeps the engine (and frees only the memory nothing uses) because rebuilding a context costs
    /// seconds; release when the process is done with the GPU. An engine a caller assigned to <see cref="Current"/> is
    /// the caller's to dispose and is not touched. Waits up to 30 seconds; see <see cref="ReleaseGpu(TimeSpan)"/>.
    /// </remarks>
    /// <returns>True when an adopted engine was released; false when there was none.</returns>
    public static bool ReleaseGpu() => ReleaseGpu(DirectGpuTensorEngine.DisposeDrainTimeout);

    /// <summary>
    /// <see cref="ReleaseGpu()"/>, waiting up to <paramref name="drainTimeout"/> for ops other threads are running on
    /// the engine.
    /// </summary>
    /// <exception cref="TimeoutException">Ops were still running after <paramref name="drainTimeout"/>. Nothing was
    /// freed and the engine is parked again (usable, and releasable later).</exception>
    /// <exception cref="InvalidOperationException">Called from inside an op on the engine.</exception>
    public static bool ReleaseGpu(TimeSpan drainTimeout)
    {
        ReleaseSupersededGpu(null);   // superseded engines whose ops have finished since
        DirectGpuTensorEngine? engine;
        lock (_adoptionLock)
        {
            engine = _adoptedGpu;
            if (engine is null) return false;
            _adoptedGpu = null;
            if (ReferenceEquals(ReadCurrent(), engine))
            {
                PublishCurrent(new CpuEngine(), callerAssigned: false);
            }
        }

        // A context the circuit breaker found corrupted is never torn down (a teardown on it can fault the process);
        // the OS reclaims it at exit, as the breaker itself does.
        if (_gpuCircuitBroken) return true;

        bool released;
        try
        {
            released = engine.TryCloseAndDispose(drainTimeout);
        }
        catch
        {
            Repark(engine);
            throw;
        }
        if (!released)
        {
            engine.ReopenAfterTimedOutClose();
            Repark(engine);
            throw new TimeoutException(
                $"GPU ops were still running after {drainTimeout.TotalSeconds:0.#} s, so the engine was not released " +
                "(nothing was freed under them). It is parked again; release it when they finish.");
        }
        EmitLog("[AiDotNet] GPU engine released", verbose: true);
        return true;
    }

    // Parked engines another adoption replaced that still had ops running: retried by every later adoption and by
    // ReleaseGpu, so none is dropped with its context open.
    private static readonly System.Collections.Generic.List<DirectGpuTensorEngine> _supersededGpus = new();

    // A parked engine another adoption replaced (its backend no longer meets RequiredBackend): nothing publishes it, so
    // it is closed now when no op is using it. It does not wait (the caller may hold the detection lock): one with ops
    // still running is kept in _supersededGpus and released by a later adoption or ReleaseGpu.
    private static void ReleaseSupersededGpu(DirectGpuTensorEngine? engine)
    {
        // Taken out of the list while they are tried, so two callers never close and reopen the same engine.
        System.Collections.Generic.List<DirectGpuTensorEngine> pending;
        lock (_adoptionLock)
        {
            if (engine is not null && !_supersededGpus.Contains(engine)) _supersededGpus.Add(engine);
            if (_supersededGpus.Count == 0) return;
            // After a trip a CUDA engine stays listed and open: CUDA engines share the device's primary context,
            // which the breaker found corrupted, and a teardown on it can fault the process. Other backends are
            // unaffected by a CUDA fault and are released as usual. Classified before the list changes, so an
            // exception escaping the classification leaves every engine listed.
            var keep = new bool[_supersededGpus.Count];
            if (_gpuCircuitBroken)
                for (int i = 0; i < keep.Length; i++) keep[i] = IsCudaEngine(_supersededGpus[i]);
            pending = new System.Collections.Generic.List<DirectGpuTensorEngine>();
            for (int i = _supersededGpus.Count - 1; i >= 0; i--)
            {
                if (keep[i]) continue;
                pending.Add(_supersededGpus[i]);
                _supersededGpus.RemoveAt(i);
            }
            if (pending.Count == 0) return;
        }
        try
        {
            foreach (var candidate in pending)
            {
                try
                {
                    if (!candidate.IsDisposed && !candidate.TryCloseAndDispose(TimeSpan.Zero))
                        candidate.ReopenAfterTimedOutClose();
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    // Never escapes: this runs at the top of every detection, which does not throw for an unrelated engine.
                    System.Diagnostics.Trace.TraceWarning($"[AiDotNet] A superseded GPU engine could not be released: {ex.Message}");
                }
            }
        }
        finally
        {
            // Every engine not released goes back, also any a failure that did escape left untried, so none is dropped
            // with its context open.
            lock (_adoptionLock)
            {
                foreach (var candidate in pending)
                {
                    if (!candidate.IsDisposed && !_supersededGpus.Contains(candidate)) _supersededGpus.Add(candidate);
                }
            }
        }
    }

    // Whether an engine runs on CUDA, the backend a tripped breaker leaves corrupted. A disposed engine is not (it has
    // nothing left to release); one whose backend cannot be read counts as CUDA, which only keeps it listed.
    private static bool IsCudaEngine(DirectGpuTensorEngine engine)
    {
        try { return !engine.IsDisposed && IsCudaBackendName(((IEngine)engine).DirectGpu?.BackendName); }
        catch (Exception ex) when (ex is not OutOfMemoryException) { return true; }
    }

    /// <summary>Whether a backend name is the CUDA backend's (exactly "CUDA"; HIP and the others are not).</summary>
    internal static bool IsCudaBackendName(string? name) => string.Equals(name, "CUDA", StringComparison.OrdinalIgnoreCase);

    // Detection after the circuit breaker tripped mid-way: engines it would publish or release share the corrupted
    // context, so they are kept in the superseded list (reachable, never finalized into a teardown, and not released
    // while the breaker is open). Throws the trip while a backend is required, as detection does when it starts
    // already tripped; otherwise returns false (the CPU engine stays).
    private static bool AbandonAfterTrip(DirectGpuTensorEngine? engine, DirectGpuTensorEngine? superseded)
    {
        lock (_adoptionLock)
        {
            foreach (var kept in new[] { engine, superseded })
                if (kept is not null && !ReferenceEquals(kept, _adoptedGpu) && !_supersededGpus.Contains(kept)) _supersededGpus.Add(kept);
        }
        if (global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend is var required && required != GpuBackendType.None)
            throw new InvalidOperationException(
                $"{nameof(global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions)}.{nameof(global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend)} is {required}, "
                + $"but the GPU circuit breaker tripped on {_tripDescription ?? "a device fault"}: the GPU cannot be used again in this process.");
        return false;
    }

    /// <summary>Superseded engines not yet released because ops were still running on them (tests).</summary>
    internal static int SupersededGpusPendingForTests { get { lock (_adoptionLock) return _supersededGpus.Count; } }

    // Puts an engine whose release did not happen back in the parked slot, unless another adoption took it meanwhile.
    private static void Repark(DirectGpuTensorEngine engine)
    {
        lock (_adoptionLock)
        {
            if (_adoptedGpu is null) _adoptedGpu = engine;
        }
    }

    /// <summary>
    /// Resets the engine to the default CPU engine.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This is useful for testing or when you explicitly want to disable GPU acceleration.
    /// </para>
    /// <para>
    /// When the current engine already is a plain <see cref="CpuEngine"/> it is kept rather than replaced, so a reset
    /// never swaps the engine under work running on another thread.
    /// </para>
    /// <para>
    /// After the GPU circuit breaker has tripped, a reset does not lift the refusal: while
    /// <see cref="DirectGpu.GpuBackendOptions.RequiredBackend"/> names a backend, reading <see cref="Current"/> keeps
    /// throwing, since the CPU engine installed here is the library's, not a caller's choice. Clear the requirement, or
    /// assign an engine of your own to <see cref="Current"/>, to run on the CPU. <see cref="ReleaseGpu()"/> behaves the
    /// same way.
    /// </para>
    /// </remarks>
    public static void ResetToCpu()
    {
        SwitchToCpuEngine();
        EmitLog("[AiDotNet] Reset to CPU engine", verbose: true);
    }

    private static volatile bool _gpuCircuitBroken;
    private static volatile string? _tripDescription;

    // Current, once the breaker has tripped: the CPU engine the trip published is not handed out while a backend is
    // required, unless the caller installed an engine of its own since. Lock-free (two volatile reads), so it holds
    // however the requirement, the trip and any detection call are ordered.
    private static void ThrowIfTrippedUnderRequirement()
    {
        var required = global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend;
        if (required == GpuBackendType.None || CallerAssignedNow) return;
        throw new InvalidOperationException(
            $"{nameof(global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions)}.{nameof(global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend)} is {required}, but the GPU circuit breaker "
            + $"tripped on {_tripDescription ?? "a device fault"}: the GPU cannot be used again in this process.");
    }

    /// <summary>Re-arms the circuit breaker so a test can trip it without leaving the process on the CPU.</summary>
    internal static void ResetGpuCircuitBreakerForTests() => _gpuCircuitBroken = false;

    /// <summary>The current engine with its caller-assigned flag, for a test to restore exactly (tests).</summary>
    internal static (IEngine Engine, bool CallerAssigned) SnapshotCurrentForTests()
    {
        var slot = Volatile.Read(ref _slot);
        return (slot.Engine, slot.CallerAssigned);
    }

    /// <summary>
    /// Restores a <see cref="SnapshotCurrentForTests"/> pair, flag included, and clears a recorded required-backend
    /// detection failure as assigning <see cref="Current"/> does (tests). Only the slot is restored: the adopted engine,
    /// the superseded list and the owed detection are left as the test left them.
    /// </summary>
    internal static void RestoreCurrentForTests((IEngine Engine, bool CallerAssigned) snapshot)
    {
        lock (_deferredLock)
        lock (_adoptionLock)
        {
            _requiredDetectionFailure = null;
            PublishCurrent(snapshot.Engine, snapshot.CallerAssigned);
        }
    }

    /// <summary>Parks <paramref name="engine"/> in the superseded list and runs a release pass over it (tests).</summary>
    internal static void ReleaseSupersededGpuForTests(DirectGpuTensorEngine engine) => ReleaseSupersededGpu(engine);

    /// <summary>Adds <paramref name="engine"/> to the superseded list without a release pass (tests).</summary>
    internal static void ParkSupersededForTests(DirectGpuTensorEngine engine)
    {
        lock (_adoptionLock) if (!_supersededGpus.Contains(engine)) _supersededGpus.Add(engine);
    }

    /// <summary>Whether <paramref name="engine"/> is still in the superseded list (tests).</summary>
    internal static bool IsSupersededForTests(DirectGpuTensorEngine engine)
    {
        lock (_adoptionLock) return _supersededGpus.Contains(engine);
    }

    /// <summary>Removes <paramref name="engine"/> from the superseded list (tests).</summary>
    internal static void ForgetSupersededForTests(DirectGpuTensorEngine engine)
    {
        lock (_adoptionLock) _supersededGpus.Remove(engine);
    }

    /// <summary>Runs <paramref name="action"/> while holding the adoption lock, as an adoption disposing an engine does (tests).</summary>
    internal static void RunUnderAdoptionLockForTests(Action action)
    {
        lock (_adoptionLock) action();
    }

    /// <summary>Opens the circuit breaker without the demotion a device fault performs (tests).</summary>
    internal static void OpenGpuCircuitBreakerForTests() => _gpuCircuitBroken = true;

    /// <summary>Parks <paramref name="engine"/> as the engine an earlier adoption left (tests).</summary>
    internal static DirectGpuTensorEngine? ParkGpuForTests(DirectGpuTensorEngine? engine)
    {
        lock (_adoptionLock)
        {
            var previous = _adoptedGpu;
            _adoptedGpu = engine;
            return previous;
        }
    }

    // An engine detection would reuse (the current one, a parked one, or another thread's) runs on the required backend,
    // if one is required: reusing a CUDA engine while HIP is required is the silent substitution the option forbids.
    private static bool SatisfiesRequiredBackend(DirectGpuTensorEngine engine)
    {
        var required = global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.RequiredBackend;
        return required == GpuBackendType.None
            || (((IEngine)engine).DirectGpu?.BackendName is { } name
                && name.StartsWith(global::AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.NameOf(required), System.StringComparison.OrdinalIgnoreCase));
    }

    /// <summary>True once a sticky CUDA fault has forced a permanent CPU fallback for this process.</summary>
    public static bool GpuCircuitBroken => _gpuCircuitBroken;

    /// <summary>
    /// Trips the process-wide GPU circuit breaker after a sticky/context-corrupting CUDA fault
    /// (illegal address 700, context destroyed 709, launch failed 719). Switches the engine to CPU
    /// and blocks any further GPU adoption, so a single GPU fault degrades to CPU instead of
    /// cascading the same failure across every subsequent op. Safe to call from inside a CUDA error
    /// path — it never throws.
    /// </summary>
    public static void TripGpuCircuitBreaker(string operation, int cudaErrorCode)
    {
        if (_gpuCircuitBroken)
        {
            return;
        }

        // Read by Current while a backend is required (ThrowIfTrippedUnderRequirement): written before the flag. No lock
        // is taken anywhere in the trip: it runs inside CUDA error paths that may hold a context lock, while an engine
        // dispose (which takes that context lock) can run under the adoption lock, so taking it here could deadlock.
        _tripDescription = $"{operation} (CUDA error {cudaErrorCode})";
        _gpuCircuitBroken = true;
        // Paired with the fence in TryPublishAdoptedGpu: an adoption publishing concurrently either sees the flag or
        // has published before the demotion below reads the engine.
        Interlocked.MemoryBarrier();
        try
        {
            // The engine and its caller-assigned flag are replaced together, by compare-and-swap, so the CPU engine
            // replaces only the GPU engine observed here and the library's CPU engine is never published with a
            // caller's flag (or a caller's engine with the library's). Deliberately NOT Dispose() the demoted engine
            // (unlike SwitchToCpuEngine): this runs from inside a CUDA fault handler on an already-corrupted context,
            // where cuCtxDestroy/cuMemFree can raise an uncatchable native 0xC0000005, crashing the very process the
            // breaker is trying to keep alive on CPU. The breaker trips at most once per process, so leaking this one
            // context until process exit (the OS reclaims it) is the strictly safer trade.
            DemoteGpuToCpu();
        }
        catch
        {
            // The breaker must never throw — it runs from within a CUDA error handler.
        }

        EmitLog($"[AiDotNet] GPU circuit breaker tripped by '{operation}' (CUDA error {cudaErrorCode}); " +
            "falling back to CPU for the rest of the process.", verbose: true);
    }

    /// <summary>
    /// Begins a GPU execution context for the current engine, if supported.
    /// </summary>
    /// <param name="options">Optional execution options.</param>
    /// <returns>A GPU execution context, or null if GPU is not available.</returns>
    public static GpuExecutionContext? BeginGpuContext(GpuExecutionOptions? options = null)
    {
        if (Current.TryGet<DirectGpuTensorEngine>(out var gpuEngine))
        {
            return gpuEngine.BeginGpuContext(options);
        }

        return null;
    }

    /// <summary>
    /// Executes an action within a GPU execution context for the current engine.
    /// </summary>
    /// <param name="action">The action to execute.</param>
    /// <param name="options">Optional execution options.</param>
    /// <returns>True if executed on GPU, false if GPU is not available.</returns>
    public static bool WithGpuContext(Action<GpuExecutionContext> action, GpuExecutionOptions? options = null)
    {
        if (action == null) throw new ArgumentNullException(nameof(action));

        if (Current.TryGet<DirectGpuTensorEngine>(out var gpuEngine))
        {
            return gpuEngine.WithGpuContext(action, options);
        }

        return false;
    }

    /// <summary>
    /// Executes a function within a GPU execution context for the current engine.
    /// </summary>
    /// <typeparam name="TResult">The result type.</typeparam>
    /// <param name="func">The function to execute.</param>
    /// <param name="fallback">Fallback function if GPU is not available.</param>
    /// <param name="options">Optional execution options.</param>
    /// <returns>The function result.</returns>
    public static TResult WithGpuContext<TResult>(Func<GpuExecutionContext, TResult> func, Func<TResult> fallback, GpuExecutionOptions? options = null)
    {
        if (func is null)
            throw new ArgumentNullException(nameof(func));
        if (fallback is null)
            throw new ArgumentNullException(nameof(fallback));

        if (Current.TryGet<DirectGpuTensorEngine>(out var gpuEngine))
        {
            return gpuEngine.WithGpuContext(func, fallback, options);
        }

        return fallback();
    }

    /// <summary>
    /// Gets information about the current engine configuration.
    /// </summary>
    /// <returns>A string describing the current engine.</returns>
    public static string GetEngineInfo()
    {
        var engine = Current;
        return $"Engine: {engine.Name}, GPU Support: {engine.SupportsGpu}";
    }

    /// <summary>
    /// Gets whether deterministic reduction mode is currently enabled.
    /// When true, floating-point reductions (matmul, softmax, sums) produce
    /// bit-identical results across runs on the same hardware.
    /// </summary>
    public static bool DeterministicMode => BlasProvider.IsDeterministicMode;

    /// <summary>
    /// Enables or disables deterministic reduction mode for CPU tensor operations.
    /// </summary>
    /// <param name="deterministic">True to enable deterministic mode; false to use the default high-throughput mode.</param>
    /// <remarks>
    /// <para>
    /// Multi-threaded BLAS (MKL.NET) can produce slightly different floating-point results across
    /// runs of the same inputs because parallel reduction order is not stable — floating-point
    /// addition is non-associative, so any variation in accumulation order produces a slightly
    /// different final value. In long training runs, small per-step drift can compound into
    /// observable trajectory divergence (e.g. final val-loss differences between otherwise-identical
    /// seeded runs).
    /// </para>
    /// <para>
    /// Enabling deterministic mode:
    /// <list type="bullet">
    ///   <item>Has <c>BlasProvider.Gemm</c> and <c>IsMklVerified</c> short-circuit at the top,
    ///         bypassing both MKL.NET managed GEMM and any native BLAS GEMM paths entirely.</item>
    ///   <item>Routes matmul through the blocked C# fallback (<c>MatrixMultiplyHelper.MultiplyBlocked</c>
    ///         for matrices, <c>CpuEngine.TensorMatMul2D</c>'s <c>Parallel.For</c> path for tensors),
    ///         which writes disjoint output rows per thread with a fixed inner accumulation order —
    ///         bit-exact regardless of thread count.</item>
    ///   <item>Leaves native BLAS thread-control functions alone. Deterministic mode does <b>not</b>
    ///         invoke <c>mkl_set_num_threads</c> or <c>mkl_set_dynamic</c>; those are only touched
    ///         when <c>AIDOTNET_BLAS_THREADS</c> is explicitly set via env var.</item>
    ///   <item>Leaves all other tensor reductions alone — <c>TensorSum</c>, <c>TensorSumOfSquares</c>,
    ///         <c>TensorMean</c>, and <c>TensorLogSoftmax</c> are already deterministic in this engine.</item>
    /// </list>
    /// </para>
    /// <para>
    /// <b>Performance trade-off:</b> deterministic mode skips MKL's multi-threaded GEMM, which can
    /// reduce matmul throughput for large matrices. Only enable when reproducibility is required
    /// (tests, scientific reproducibility, paper experiments). Safe to call at any time; takes
    /// effect on the next BLAS call.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> Turn this on if you need two identical training runs to produce
    /// identical numerical results — useful for debugging, test assertions, and research
    /// reproducibility. Leave it off for production training where raw speed matters more than
    /// bit-for-bit reproducibility.
    /// </para>
    /// </remarks>
    public static void SetDeterministicMode(bool deterministic)
    {
        BlasProvider.SetDeterministicMode(deterministic);
    }
}
