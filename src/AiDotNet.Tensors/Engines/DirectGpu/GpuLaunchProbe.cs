using AiDotNet.Tensors.Helpers;
using System.Diagnostics;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Process-wide GPU work counter. Its only purpose is to let the op-parity backend-completeness
/// guard EMPIRICALLY tell which ops actually execute on the GPU from those that silently fall back
/// to the CPU: every real GPU dispatch — a compute kernel OR a device-to-device buffer copy (the
/// resident data movement behind concat/narrow/gather) — calls <see cref="OnLaunch"/>. Host I/O
/// (write/read buffer) is deliberately NOT counted, since a CPU fallback op that never touches the
/// device makes zero of ALL these calls. A test can <see cref="Reset"/> the counter, run one op on
/// the GPU engine, and read <see cref="Count"/> back — an op that does ZERO GPU work ran entirely on
/// the host, a genuine coverage gap no amount of reflection guesswork can hide.
/// </summary>
/// <remarks>
/// Deliberately backend-agnostic: each GPU backend increments it at its single kernel-dispatch choke
/// point (OpenCL: <c>DirectOpenClKernel.Execute*</c>). The cost is one interlocked add per launch,
/// dwarfed by the launch itself, and the counter is inert unless a test reads it. It is NOT a
/// correctness or scheduling signal — do not gate kernel behaviour on it.
/// </remarks>
internal static class GpuLaunchProbe
{
    private static long _count;
    private static long _totalEver;   // DIAGNOSTIC: never reset, distinguishes "no launch" from "count zeroed"
    private static long _kernelMisses;
    private static long _readbacks;
    private static long _readbackBytes;
    private static long _uploads;
    private static long _uploadBytes;
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, int> _uploadSites = new();
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, long> _uploadSiteBytes = new();
    private static int _captureReadbackSites;
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, byte> _missedNames = new();
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, int> _readbackSites = new();
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, long> _readbackSiteBytes = new();
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, int> _fallbacks = new();

    /// <summary>Total kernel launches observed since the last <see cref="Reset"/> (lock-free read).</summary>
    public static long Count => Interlocked.Read(ref _count);

    /// <summary>Called once per GPU kernel dispatch. Cheap; safe to call from any thread.</summary>
    public static void OnLaunch()
    {
        if (_detectionDepth > 0) return;   // GPU detection's own probe (see DetectionScope), not the op's
        Interlocked.Increment(ref _count);
        Interlocked.Increment(ref _totalEver);
    }

    /// <summary>DIAGNOSTIC: launches since process start; <see cref="Reset"/> does NOT clear it.</summary>
    public static long TotalEver => Interlocked.Read(ref _totalEver);

    private static long _adamWDispatches;
    /// <summary>Successful eager AdamW device dispatches since process start; general GPU work does not count.</summary>
    public static long AdamWDispatches => Interlocked.Read(ref _adamWDispatches);
    internal static void OnAdamWDispatch() => Interlocked.Increment(ref _adamWDispatches);

    /// <summary>Device-to-host transfers observed since the last <see cref="Reset"/>.</summary>
    public static long Readbacks => Interlocked.Read(ref _readbacks);

    /// <summary>Total bytes transferred device-to-host since the last <see cref="Reset"/>.</summary>
    public static long ReadbackBytes => Interlocked.Read(ref _readbackBytes);

    /// <summary>Enables call-site collection for residency diagnostics. Disabled outside targeted tests.</summary>
    public static bool CaptureReadbackSites
    {
        get => Volatile.Read(ref _captureReadbackSites) != 0;
        set => Volatile.Write(ref _captureReadbackSites, value ? 1 : 0);
    }

    /// <summary>Distinct readback call sites and their invocation counts since the last reset.</summary>
    public static string[] ReadbackSites => FormatSiteCounts(_readbackSites, _readbackSiteBytes);

    private static string[] FormatSiteCounts(
        System.Collections.Concurrent.ConcurrentDictionary<string, int> sites,
        System.Collections.Concurrent.ConcurrentDictionary<string, long> siteBytes)
    {
        var arr = sites.ToArray();
        if (arr.Length == 0) return System.Array.Empty<string>();
        System.Array.Sort(arr, static (a, b) => string.Compare(a.Key, b.Key, System.StringComparison.CurrentCulture));
        var result = new string[arr.Length];
        for (int i = 0; i < arr.Length; i++)
        {
            var entry = arr[i];
            long b = siteBytes.TryGetValue(entry.Key, out long bytes) ? bytes : 0;
            result[i] = $"{entry.Value}x {b:N0} B {entry.Key}";
        }
        return result;
    }

    private static long _readbackSyncTicks;
    private static long _readbackCopyTicks;

    /// <summary>Stopwatch ticks the (site-capturing) readbacks spent waiting for the stream, then copying.</summary>
    public static (double SyncSeconds, double CopySeconds) ReadbackSeconds =>
        (Interlocked.Read(ref _readbackSyncTicks) / (double)Stopwatch.Frequency,
         Interlocked.Read(ref _readbackCopyTicks) / (double)Stopwatch.Frequency);

    /// <summary>Accumulates a readback's stream-wait and copy time (only measured while sites are captured).</summary>
    public static void OnReadbackTiming(long syncTicks, long copyTicks)
    {
        Interlocked.Add(ref _readbackSyncTicks, syncTicks);
        Interlocked.Add(ref _readbackCopyTicks, copyTicks);
    }

    /// <summary>Records one device-to-host transfer at a backend download choke point.</summary>
    // ---------------------------------------------------------------------------------------------
    // Scoped residency accounting (issue #1058). The process-wide counters above say THAT data left the
    // device; a GpuResidencyScope says which transfers happened inside one piece of work, in which direction,
    // how many bytes, and (when asked) which engine operation caused each. Every backend's transfer primitives
    // report here, so the count holds whichever of the engine's call sites triggered the crossing.
    // ---------------------------------------------------------------------------------------------

    private static int _activeScopes;
    private static readonly object _processScopeGate = new();
    private static readonly System.Collections.Generic.List<Diagnostics.GpuResidencyScope> _processScopes = new();

    [System.ThreadStatic]
    private static Diagnostics.GpuResidencyScope? _threadScope;

    internal static void EnterScope(Diagnostics.GpuResidencyScope scope)
    {
        if (scope.ProcessWide)
        {
            lock (_processScopeGate) _processScopes.Add(scope);
        }
        else
        {
            scope.Previous = _threadScope;
            _threadScope = scope;
        }

        Interlocked.Increment(ref _activeScopes);
    }

    /// <summary>Whether <paramref name="scope"/> is the scope opened most recently on this thread.</summary>
    internal static bool IsInnermostThreadScope(Diagnostics.GpuResidencyScope scope) => ReferenceEquals(_threadScope, scope);

    internal static void ExitScope(Diagnostics.GpuResidencyScope scope)
    {
        if (scope.ProcessWide)
        {
            lock (_processScopeGate) _processScopes.Remove(scope);
        }
        else if (ReferenceEquals(_threadScope, scope))
        {
            _threadScope = scope.Previous;
        }

        Interlocked.Decrement(ref _activeScopes);
    }

    /// <summary>A host-to-device copy of <paramref name="byteCount"/> bytes.</summary>
    public static void OnUpload(long byteCount, GpuBackendType backend)
    {
        // An empty upload moves nothing across the boundary (several backends return before copying).
        if (byteCount == 0 || _harnessDepth > 0) return;
        if (_tuningDepth > 0) { Interlocked.Increment(ref _tuningUploads); return; }
        RecordScoped(Diagnostics.GpuTransferKind.HostToDevice, byteCount, backend);
    }

    /// <summary>A host-to-device copy of <paramref name="data"/>. Takes the array rather than its length so a
    /// caller's null check after this call still sees the parameter as non-null.</summary>
    public static void OnUpload([ReadOnlyOperand] System.Array? data, int elementSize, GpuBackendType backend)
        => OnUpload(data is null ? 0 : (long)data.Length * elementSize, backend);

    /// <summary>The host blocked until the device drained its queue.</summary>
    public static void OnSynchronize(GpuBackendType backend)
    {
        if (_tuningDepth > 0 || _harnessDepth > 0) return;
        RecordScoped(Diagnostics.GpuTransferKind.Synchronize, 0, backend);
    }

    /// <summary>Residency scopes open anywhere in the process; with none, every transfer hook is one volatile read.</summary>
    internal static int ActiveScopes => Volatile.Read(ref _activeScopes);

    private static void RecordScoped(Diagnostics.GpuTransferKind kind, long bytes, GpuBackendType backend)
    {
        if (Volatile.Read(ref _activeScopes) == 0) return;

        string? operation = null;
        bool resolved = false;
        for (var scope = _threadScope; scope is not null; scope = scope.Previous)
        {
            if (scope.CaptureOperations && !resolved) { operation = FindEngineOperation(); resolved = true; }
            scope.Add(new Diagnostics.GpuTransferEvent(kind, bytes, backend, scope.CaptureOperations ? operation : null));
        }

        Diagnostics.GpuResidencyScope[] processScopes;
        lock (_processScopeGate)
        {
            if (_processScopes.Count == 0) return;
            processScopes = _processScopes.ToArray();
        }

        foreach (var scope in processScopes)
        {
            if (scope.CaptureOperations && !resolved) { operation = FindEngineOperation(); resolved = true; }
            scope.Add(new Diagnostics.GpuTransferEvent(kind, bytes, backend, scope.CaptureOperations ? operation : null));
        }
    }

    /// <summary>The outermost engine method on the stack: the operation the caller actually asked for.</summary>
    private static string? FindEngineOperation()
    {
        string? outermost = null;
        foreach (var frame in new StackTrace(2, false).GetFrames() ?? System.Array.Empty<StackFrame>())
        {
            var method = frame.GetMethod();
            var type = method?.DeclaringType;
            if (type is null || method is null) continue;
            string name = type.Name;
            int tick = name.IndexOf('`');
            if (tick >= 0) name = name.Substring(0, tick);
            if (name is "DirectGpuTensorEngine" or "CpuEngine" or "DirectGpuEngine")
                outermost = $"{name}.{method.Name}";
        }

        return outermost;
    }

    /// <summary>A device-to-host copy of <paramref name="byteCount"/> bytes.</summary>
    // Transfers the tuned-kernel registry makes while it gathers evidence (snapshotting candidate outputs for the
    // correctness gate) are the registry's own one-time cost per shape class, not the op's: inside a tuning scope they
    // count toward TuningReadbacks / TuningUploads instead of the op's Readbacks / Uploads and residency scopes.
    [System.ThreadStatic] private static int _tuningDepth;
    private static long _tuningReadbacks, _tuningUploads;

    /// <summary>Readbacks the tuned-kernel registry made while measuring (not attributed to any op).</summary>
    public static long TuningReadbacks => Interlocked.Read(ref _tuningReadbacks);

    /// <summary>Uploads the tuned-kernel registry made while measuring (not attributed to any op).</summary>
    public static long TuningUploads => Interlocked.Read(ref _tuningUploads);

    /// <summary>Attributes this thread's transfers to registry tuning until disposed.</summary>
    internal static TuningAttribution TuningScope()
    {
        _tuningDepth++;
        return default;
    }

    internal readonly struct TuningAttribution : System.IDisposable
    {
        public void Dispose() => _tuningDepth--;
    }

    // GPU auto-detection runs once per process from whichever op first resolves AiDotNetEngine.Current, and its
    // known-answer probe (a small matmul read back) is the detection's, not that op's: inside a detection scope its
    // launches are not counted and its transfers count as one-time evidence, as a tuning scope's do.
    [System.ThreadStatic] private static int _detectionDepth;

    /// <summary>Attributes this thread's launches and transfers to GPU detection until disposed.</summary>
    internal static DetectionAttribution DetectionScope()
    {
        _detectionDepth++;
        _tuningDepth++;
        return default;
    }

    internal readonly struct DetectionAttribution : System.IDisposable
    {
        public void Dispose()
        {
            _tuningDepth--;
            _detectionDepth--;
        }
    }

    // Transfers a test harness makes to run a kernel on another device (the Dawn parity launcher moves each operand from
    // its host backend to Dawn and back): a real backend of that device makes none, so they are not the op's and count
    // nowhere.
    [System.ThreadStatic] private static int _harnessDepth;

    /// <summary>Leaves this thread's transfers uncounted until disposed (an emulating test harness's operand moves).</summary>
    internal static HarnessAttribution HarnessScope()
    {
        _harnessDepth++;
        return default;
    }

    internal readonly struct HarnessAttribution : System.IDisposable
    {
        public void Dispose() => _harnessDepth--;
    }

    public static void OnReadback(long byteCount, GpuBackendType backend)
    {
        if (byteCount < 0)
            throw new System.ArgumentOutOfRangeException(nameof(byteCount), "A readback cannot move a negative number of bytes.");
        // An empty readback moves nothing (the byte-download paths return an empty array without a copy).
        if (byteCount == 0 || _harnessDepth > 0) return;
        if (_tuningDepth > 0) { Interlocked.Increment(ref _tuningReadbacks); return; }
        RecordScoped(Diagnostics.GpuTransferKind.DeviceToHost, byteCount, backend);
        OnReadback(byteCount);
    }

    public static void OnReadback(long byteCount)
    {
        if (_harnessDepth > 0) return;
        if (_tuningDepth > 0) { Interlocked.Increment(ref _tuningReadbacks); return; }
        Interlocked.Increment(ref _readbacks);
        Interlocked.Add(ref _readbackBytes, byteCount);
        if (CaptureReadbackSites)
        {
            var site = CallSite();
            _readbackSites.AddOrUpdate(site, 1, static (_, count) => count + 1);
            _readbackSiteBytes.AddOrUpdate(site, byteCount, (_, total) => total + byteCount);
        }
    }

    /// <summary>The engine/backend frame that issued a transfer, plus the first caller outside this assembly.</summary>
    private static string CallSite()
    {
        var frames = new StackTrace(2, true).GetFrames();
        var frame = frames is null ? null : System.Linq.Enumerable.FirstOrDefault(frames, candidate =>
        {
            var method = candidate.GetMethod();
            if (method is null) return false;
            // The probe's own frames: OnReadback(bytes, backend) forwards to OnReadback(bytes), so a fixed skip count
            // landed on the probe and every site read "GpuLaunchProbe.OnReadback".
            if (method.DeclaringType == typeof(GpuLaunchProbe)) return false;
            // The counted driver-copy wrappers are the transfer itself, not who issued it.
            if (method.Name.StartsWith("cuMemcpy", System.StringComparison.Ordinal)) return false;
            var declaringType = method.DeclaringType;
            // The probe's own overloads (the backend-typed OnReadback forwards here) are not the issuer either.
            if (declaringType == typeof(GpuLaunchProbe)) return false;
            if (declaringType == typeof(DirectGpuTensorEngine))
            {
                return method.Name is not "DeferTensorResult" and not "FinishGpuOp"
                and not "GetOrAllocateBuffer" and not "UploadTensorRaw"
                and not "MaterializeIfDeferred";
            }
            string? typeName = declaringType?.FullName;
            return typeName is not null
                && typeName.StartsWith("AiDotNet.Tensors.Engines.DirectGpu.", System.StringComparison.Ordinal)
                && method.Name != "DownloadBuffer";
        });
        var method = frame?.GetMethod();
        var site = frame is null || method is null
            ? "unknown"
            : $"{method.DeclaringType?.FullName}.{method.Name}:{frame.GetFileLineNumber()}";
        // A deferred download is triggered by whoever first reads the host array, often far from the op that
        // produced the tensor (the engine frame is then just the materializer callback). Name the first caller
        // outside this assembly too, so a site says both which op's result and which consumer forced it.
        var external = frames is null ? null : System.Linq.Enumerable.FirstOrDefault(frames, candidate =>
            candidate.GetMethod()?.DeclaringType?.Assembly is { } asm && asm != typeof(GpuLaunchProbe).Assembly
            && asm != typeof(object).Assembly);
        var externalMethod = external?.GetMethod();
        if (externalMethod is not null)
            site += $" <- {externalMethod.DeclaringType?.Name}.{externalMethod.Name}";
        return site;
    }

    /// <summary>Host-to-device transfers observed since the last <see cref="Reset"/>.</summary>
    public static long Uploads => Interlocked.Read(ref _uploads);

    /// <summary>Total bytes transferred host-to-device since the last <see cref="Reset"/>.</summary>
    public static long UploadBytes => Interlocked.Read(ref _uploadBytes);

    /// <summary>Distinct upload call sites, formatted like <see cref="ReadbackSites"/>.</summary>
    public static string[] UploadSites => FormatSiteCounts(_uploadSites, _uploadSiteBytes);

    /// <summary>Records one host-to-device transfer at a driver copy (every cuMemcpyHtoD / HtoDAsync).</summary>
    public static void OnUpload(long byteCount)
    {
        if (_harnessDepth > 0) return;
        if (_tuningDepth > 0) { Interlocked.Increment(ref _tuningUploads); return; }
        Interlocked.Increment(ref _uploads);
        Interlocked.Add(ref _uploadBytes, byteCount);
        if (CaptureReadbackSites)
        {
            var site = CallSite();
            _uploadSites.AddOrUpdate(site, 1, static (_, count) => count + 1);
            _uploadSiteBytes.AddOrUpdate(site, byteCount, (_, total) => total + byteCount);
        }
    }

    /// <summary>Kernel-not-found lookups (throwing indexer) since the last <see cref="Reset"/>. A op that
    /// does ZERO launches but has a miss recorded is a HOLLOW override: it asked for an unregistered kernel
    /// and its caller silently fell back to the CPU. (Checked TryGetValue misses are NOT counted here.)</summary>
    public static long KernelMisses => Interlocked.Read(ref _kernelMisses);

    /// <summary>Distinct kernel names that were looked up and missing since the last <see cref="Reset"/>.</summary>
    public static string[] MissedKernelNames
    {
        get
        {
            var snapshot = _missedNames.ToArray();
            if (snapshot.Length == 0) return System.Array.Empty<string>();
            var names = new string[snapshot.Length];
            for (int i = 0; i < snapshot.Length; i++) names[i] = snapshot[i].Key;
            return names;
        }
    }

    /// <summary>Records a throwing kernel-cache miss (called from the kernel cache indexer only).</summary>
    public static void OnKernelMiss(string name)
    {
        Interlocked.Increment(ref _kernelMisses);
        if (name is not null) _missedNames.TryAdd(name, 0);
    }

    /// <summary>Reasons GPU overrides silently routed to the CPU since the last <see cref="Reset"/>.</summary>
    /// <remarks>
    /// The launch counter tells you an op did zero GPU work; it cannot tell you WHY. Most overrides in
    /// <c>DirectGpuTensorEngine</c> wrap their device path in <c>catch (Exception) { return base.Op(...); }</c>,
    /// which turns a genuine kernel defect into a silent, correct-looking CPU result — invisible to both
    /// parity (the CPU answer is right) and the hollow-override check (no kernel-cache miss is recorded).
    /// This channel makes that class observable: a fallback records the op and the exception that caused it.
    /// </remarks>
    public static string[] Fallbacks => FormatFallbacks(_fallbacks);

    // ConcurrentDictionary.ToArray takes one consistent snapshot. LINQ over the live dictionary sized its buffer from
    // Count and then copied, so an entry recorded on another thread in between threw (ArgumentException or
    // IndexOutOfRangeException). The readback and upload site reports take the same snapshot.
    internal static string[] FormatFallbacks(System.Collections.Concurrent.ConcurrentDictionary<string, int> fallbacks)
    {
        var arr = fallbacks.ToArray();
        if (arr.Length == 0) return System.Array.Empty<string>();
        System.Array.Sort(arr, static (a, b) => string.Compare(a.Key, b.Key, System.StringComparison.CurrentCulture));
        var result = new string[arr.Length];
        for (int i = 0; i < arr.Length; i++)
        {
            var entry = arr[i];
            result[i] = $"{entry.Value}x {entry.Key}";
        }
        return result;
    }

    /// <summary>Records one silent GPU-to-CPU fallback. <paramref name="reason"/> is the caught exception, or
    /// null when a guard or route declined the device path before attempting it.</summary>
    public static void OnFallback(string op, System.Exception? reason)
    {
        // Diagnostic keys must have bounded cardinality. Callers may append tensor shapes or route details
        // after a colon, and exception messages often contain input-specific values; retaining either in the
        // process-wide dictionary would allow a long-running workload to create an unbounded number of keys.
        int detailSeparator = op.IndexOf(':');
        string operation = detailSeparator >= 0 ? op.Substring(0, detailSeparator) : op;
        string key = reason is null
            ? $"{operation}: guard or route declined"
            : $"{operation}: {reason.GetType().Name}";
        _fallbacks.AddOrUpdate(key, 1, static (_, count) => count + 1);
        if (s_fallbackLogPath is not null && reason is not null)
            AppendFallbackLog(operation, reason);
    }

    // AIDOTNET_GPU_FALLBACK_LOG=<file>: append "operation <TAB> exception type <TAB> first message line" for every
    // recorded fallback, so a whole test suite or workload yields the list of capability gaps it hit (#1165).
    // Diagnostic only and best effort: a failed write never affects the operation.
    private static string? s_fallbackLogPath =>
        AiDotNet.Tensors.Engines.DirectGpu.DirectGpuEngineOptions.FallbackLogFile is { Length: > 0 } logPath ? logPath : null;
    private static readonly object s_fallbackLogLock = new();

    private static void AppendFallbackLog(string operation, System.Exception reason)
    {
        try
        {
            string message = reason.Message ?? string.Empty;
            int newline = message.IndexOfAny(new[] { (char)13, (char)10 });
            if (newline >= 0) message = message.Substring(0, newline);
            if (message.Length > 240) message = message.Substring(0, 240);
            string line = operation + (char)9 + reason.GetType().Name + (char)9 + message + System.Environment.NewLine;
            lock (s_fallbackLogLock)
                System.IO.File.AppendAllText(s_fallbackLogPath!, line);
        }
        catch (System.IO.IOException) { }
        catch (System.UnauthorizedAccessException) { }
    }

    /// <summary>Zeroes launches AND misses before a measured region. Returns the pre-reset launch count.</summary>
    public static long Reset()
    {
        Interlocked.Exchange(ref _kernelMisses, 0);
        Interlocked.Exchange(ref _readbacks, 0);
        Interlocked.Exchange(ref _readbackBytes, 0);
        Interlocked.Exchange(ref _uploads, 0);
        Interlocked.Exchange(ref _uploadBytes, 0);
        Interlocked.Exchange(ref _tuningReadbacks, 0);
        Interlocked.Exchange(ref _tuningUploads, 0);
        _uploadSites.Clear();
        _uploadSiteBytes.Clear();
        _missedNames.Clear();
        _readbackSites.Clear();
        _readbackSiteBytes.Clear();
        Interlocked.Exchange(ref _readbackSyncTicks, 0);
        Interlocked.Exchange(ref _readbackCopyTicks, 0);
        _fallbacks.Clear();
        return Interlocked.Exchange(ref _count, 0);
    }
}
