using System;
using System.Linq;
using System.Threading;
using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

/// <summary>
/// CUDA-graph capture/replay (training-step Phase 3). Collapses a repeated,
/// pure-GPU kernel sequence into a single <c>cuGraphLaunch</c>, removing the
/// per-kernel CPU launch overhead that dominates small-model GPU training
/// (the Phase-0 probe measured ~5.5× launch-overhead removal on this stream).
/// </summary>
/// <remarks>
/// Contract for a capturable region (CUDA forbids host interaction during capture):
/// <list type="bullet">
/// <item>PURE GPU — no host reads / <c>cuMemcpyDtoH</c> / synchronizes inside the captured action.</item>
/// <item>STABLE device buffers — the captured kernels' pointer args are frozen at
/// capture time; replay re-runs the same kernels on the same buffers. To feed new
/// data each step, overwrite the SAME input buffer's CONTENTS (<c>cuMemcpyHtoD</c>
/// into the stable pointer) before <see cref="LaunchCapturedGraph"/>; the pointer is
/// unchanged so the graph stays valid.</item>
/// <item>Scalar-by-value kernel args are also frozen at capture (e.g. Adam's bias-
/// correction <c>step</c>). Sequences whose scalar args change every step
/// (Adam/AdamW/AdaMax/Nadam/LAMB/AMSGrad) need re-capture or <c>cuGraphExecUpdate</c>;
/// the step-free optimizers (SGD/Momentum/NAG/LARS/RMSprop/Adagrad/AdaDelta/Lion/FTRL)
/// replay bit-exact.</item>
/// </list>
/// The GPU-resident optimizer (in-place weight + moment update, no gradient download)
/// is what makes the optimizer portion of a step host-read-free and thus capturable.
/// </remarks>
public sealed partial class CudaBackend
{
    // CaptureGraph/TryUpdateCapturedGraph use THREAD_LOCAL capture and invoke
    // their actions synchronously. Direct resident dispatch can therefore
    // recognize the supported capture path without polling the driver on
    // every already-resident eager launch.
    // Per THREAD: capture now runs on a side stream entered only by the capturing thread, so other threads using
    // this backend are not capturing and must not take capture-only paths.
    [ThreadStatic] private static CudaBackend? t_captureActiveBackend;
    private bool _backendStreamCaptureActive
    {
        get => ReferenceEquals(t_captureActiveBackend, this);
        set => t_captureActiveBackend = value ? this : (ReferenceEquals(t_captureActiveBackend, this) ? null : t_captureActiveBackend);
    }

    /// <summary>
    /// This backend's CUDA context handle. Exposed so the GPU offload allocator
    /// can SHARE it (allocate pinned moment/weight buffers in the same context
    /// as the compute kernels), avoiding cross-context access in the
    /// GPU-resident optimizer step.
    /// </summary>
    internal IntPtr CudaContextHandle => _cudaContext;

    /// <summary>
    /// Records the GPU kernel launches issued by <paramref name="launch"/> on this
    /// backend's stream into a CUDA graph and returns an instantiated, replayable
    /// graph-exec handle (or <see cref="IntPtr.Zero"/> on failure / unavailable GPU).
    /// The caller owns the handle and must free it with
    /// <see cref="DestroyCapturedGraph"/>.
    /// </summary>
    private static void GcDiag(string s)
    {
        if (!AiDotNet.Tensors.Engines.Compilation.CompiledTrainingDiagnostics.TraceGraphCapture) return;
        try { System.IO.File.AppendAllText(System.IO.Path.Combine(System.IO.Path.GetTempPath(),
            "aidotnet_graphcapture_diag.txt"), "[GRAPH-CAPTURE] " + s + System.Environment.NewLine); } catch { }
    }

    // Releases of device memory that existed BEFORE a stream capture began must not run while it is open: a
    // cuMemFreeAsync issued on the capturing stream is RECORDED as a free node - the graph then frees that pointer on
    // every launch - and an event recorded on it (FreeBufferDeferred) becomes a captured event that cuEventQuery later
    // rejects ("invalid value"), poisoning the backend's deferred-free queue for every later caller. Both happen when
    // an op inside the capture drains frees queued by GC finalizers, which is why a captured training step replayed
    // garbage only in a long test process full of dead GPU results. Frees of memory allocated INSIDE the capture stay
    // captured: those are the graph's own allocations. Thread-scoped because capture is THREAD_LOCAL.
    [ThreadStatic] private static int t_captureDepth;
    [ThreadStatic] private static List<Action>? t_postCaptureReleases;

    /// <summary>True while this thread has a stream capture open on a CUDA backend.</summary>
    internal static bool IsCapturingOnThisThread => t_captureDepth > 0;

    /// <summary>
    /// Queues <paramref name="release"/> until this thread's capture ends, when it releases memory allocated before the
    /// capture began. Returns false (caller releases now) outside a capture or for memory the capture allocated.
    /// </summary>
    internal static bool TryDeferReleaseUntilCaptureEnds(bool allocatedDuringCapture, Action release)
    {
        if (t_captureDepth == 0 || allocatedDuringCapture) return false;
        (t_postCaptureReleases ??= new List<Action>()).Add(release);
        return true;
    }

    // A capture runs on this backend's PRIVATE stream. The compute stream is shared by every thread using the
    // backend, and a stream capture records whatever is enqueued on the stream - whichever thread enqueues it. On the
    // shared stream another thread's kernels were recorded into this thread's step graph (replayed every step, never
    // run for that thread), its synchronous calls invalidated the capture (CUDA 901), and events it recorded became
    // captured events its later cuEventQuery rejected. Measured in the full test suite as captured training losses of
    // 0 / -176 and dozens of unrelated tests failing "cuEventQuery failed: Invalid value". On the capturing thread,
    // _stream resolves to the capture stream (ordered after the compute stream's prior work); every other thread keeps
    // the compute stream. Replays still launch on the compute stream.
    // Captures on one context are serialized, and a context-wide synchronize waits for an open capture instead of
    // failing (CUDA 900 "operation not permitted when stream is capturing" - cuCtxSynchronize would have to wait on the
    // capturing stream). Keyed by context: the standalone Direct-PTX runtime shares the backend's context.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<IntPtr, object> s_captureGates = new();
    internal static object CaptureGateFor(IntPtr context) => s_captureGates.GetOrAdd(context, _ => new object());

    /// <summary>cuCtxSynchronize that waits for any capture open on <paramref name="context"/> to end first.</summary>
    internal static CudaResult SynchronizeContextOutsideCapture(IntPtr context)
    {
        lock (CaptureGateFor(context))
            return CudaNativeBindings.cuCtxSynchronize();
    }

    [ThreadStatic] private static IntPtr t_captureMainStream;
    [ThreadStatic] private static IntPtr t_captureStream;
    // The ambient stream (CudaCurrentStream) this thread had before its capture opened, restored when it closes.
    [ThreadStatic] private static (IntPtr Stream, IntPtr Context) t_ambientBeforeCapture;
    private IntPtr _captureStream;
    private IntPtr _captureOrderEvent;
    private CudaStream? _captureStreamWrapper;

    /// <summary>The stream this thread must enqueue on for work bound to <paramref name="mainStream"/>.</summary>
    internal static IntPtr ResolveCaptureStream(IntPtr mainStream)
        => mainStream != IntPtr.Zero && mainStream == t_captureMainStream ? t_captureStream : mainStream;

    private bool IsCapturingOnThisBackend => t_captureMainStream != IntPtr.Zero && t_captureMainStream == _mainStream;

    /// <summary>Opens a capture scope: redirects this thread to the private capture stream. Before cuStreamBeginCapture.</summary>
    private void EnterCapture()
    {
        if (t_captureDepth++ > 0) return;
        var gate = CaptureGateFor(_cudaContext);
        System.Threading.Monitor.Enter(gate);
        try
        {
            if (_captureStream == IntPtr.Zero) CreateCaptureStream();
            PrepareGemmLibrariesForCapture();
            // cuDNN gets a handle of its own for the capture stream (cudnnCreate is not capture-safe, so before the
            // capture begins): sharing one handle between it and the compute stream made every rebind record onto the
            // other stream (see CuDnnContext.BindStream).
            if (_cudnnContext is { } cudnn)
            {
                using var _ = PushContext();
                cudnn.PrepareStream(_captureStream);
            }
            TestHookCaptureSetup?.Invoke();
            PrepareRealFftStream(_captureStream);
            // Everything this thread already enqueued on the compute stream happens before the captured work.
            CuBlasNative.CheckCudaResult(CudaNativeBindings.cuEventRecord(_captureOrderEvent, _mainStream), "cuEventRecord(capture order)");
            CuBlasNative.CheckCudaResult(CudaNativeBindings.cuStreamWaitEvent(_captureStream, _captureOrderEvent, 0), "cuStreamWaitEvent(capture order)");
            t_captureMainStream = _mainStream;
            t_captureStream = _captureStream;
            // Copies and memsets issued through the CuBlasNative/CudaNativeBindings stream wrappers read the ambient
            // stream, not _stream, so point it at the capture stream too; otherwise they would run outside the capture.
            t_ambientBeforeCapture = CudaCurrentStream.Enter(_captureStream, _cudaContext);
            // Inside the try: on net471 this call used to throw DllNotFoundException (no cuBLAS resolver), and from
            // after the try it left the gate held and the depth raised, so the next capture on any other thread
            // waited on the gate forever - the full net471 test run hung in DirectPtxGatherTests for hours.
            if (IsCublasAvailable) _ = _cublasHandle;   // follows this thread onto the capture stream, with the captures' workspace
        }
        catch
        {
            // The scope never opened: leaving the depth raised would make this thread treat every later capture as
            // nested (and defer its frees forever), and a held gate blocks every other capture and context sync.
            if (t_captureMainStream != IntPtr.Zero)
            {
                CudaCurrentStream.Restore(t_ambientBeforeCapture);
                t_ambientBeforeCapture = default;
                t_captureMainStream = IntPtr.Zero;
                t_captureStream = IntPtr.Zero;
            }
            t_captureDepth--;
            System.Threading.Monitor.Exit(gate);
            throw;
        }
    }

    /// <summary>
    /// Creates, before a capture begins, the cuBLAS state a GEMM inside it would otherwise create lazily: this thread's
    /// handle (cublasCreate, its workspace and counters are allocations, which a capture forbids: the first GEMM of a
    /// thread inside a capture failed with an internal cuBLAS error and invalidated the capture) and the cuBLASLt
    /// handle. The math mode needs nothing here: TF32 and strict FP32 differ only in host-side settings
    /// (cublasSetMathMode, the cuBLASLt compute type), which are applied per call and allowed during a capture.
    /// A no-op once the state exists, without cuBLAS, or while the stream already captures (nothing can be created
    /// then; the GEMM keeps its existing fallbacks).
    /// </summary>
    private void PrepareGemmLibrariesForCapture()
    {
        if (!IsCublasAvailable || IsStreamCapturing()) return;
        try
        {
            using var context = PushContext();
            _ = _cublasHandle;
            PrepareCaptureCublasScratch();
            if (UsesCublas) _ = TryGetCuBlasLt();
        }
        catch (Exception ex) when (ex is InvalidOperationException or DllNotFoundException or EntryPointNotFoundException)
        {
            // A capture without GEMMs must not fail on cuBLAS; one with GEMMs meets the same error inside it, as before.
            System.Diagnostics.Trace.TraceWarning($"[CUDA] cuBLAS could not be prepared before a capture: {ex.Message}");
        }
    }

    /// <summary>
    /// <see cref="PrepareGemmLibrariesForCapture"/> for a capture begun outside this backend's capture scope (a
    /// <see cref="AiDotNet.Tensors.Engines.Gpu.CudaGraphScope"/> on the backend's stream). Any non-CUDA backend: nothing.
    /// </summary>
    internal static void PrepareForExternalCapture(IDirectGpuBackend backend)
    {
        if (backend is not CudaBackend { IsAvailable: true } cuda) return;
        cuda.PrepareGemmLibrariesForCapture();
        // Recorded on the main stream through the workspace this thread holds, which the graph then replays into.
        if (cuda._threadCublas is { IsValueCreated: true } local && local.Value is { Scratch: not null } tc) tc.KeepsScratch = true;
    }

    /// <summary>
    /// The gate a capture begun outside this backend's capture scope must hold until it ends, as <see cref="EnterCapture"/>
    /// does; null for a non-CUDA backend. Without it, work that synchronizes the device from another thread (the cuBLAS
    /// handle the first upload of a new backend creates in the background) ran inside the capture and invalidated it (901).
    /// </summary>
    internal static object? ExternalCaptureGate(IDirectGpuBackend backend)
        => backend is CudaBackend cuda && cuda.IsAvailable ? CaptureGateFor(cuda._cudaContext) : null;

    // All or nothing: a stream without its order event would pass the `_captureStream == 0` check next time and record on
    // a null event.
    private void CreateCaptureStream()
    {
        CuBlasNative.CheckCudaResult(CudaNativeBindings.cuStreamCreate(out var stream, 1 /* CU_STREAM_NON_BLOCKING */),
            "cuStreamCreate(capture)");
        var eventResult = CudaNativeBindings.cuEventCreate(out var orderEvent, 2 /* CU_EVENT_DISABLE_TIMING */);
        if (eventResult != CudaResult.Success)
        {
            CudaNativeBindings.cuStreamDestroy(stream);
            CuBlasNative.CheckCudaResult(eventResult, "cuEventCreate(capture order)");
        }
        _captureStream = stream;
        _captureOrderEvent = orderEvent;
        LiveStreams.TryAdd(_captureStream, 0);
        _captureStreamWrapper = new CudaStream(this, _captureStream, AiDotNet.Tensors.Engines.Gpu.GpuStreamType.Default, ownsHandle: false);
    }

    private static long _failedDeferredReleases;

    /// <summary>Releases deferred until a capture ended that then threw (process-wide). Each one leaked its buffer.</summary>
    internal static long FailedDeferredReleases => Interlocked.Read(ref _failedDeferredReleases);

    /// <summary>Memory-free nodes in the most recent step capture: a free of memory the graph did not allocate shows
    /// up here as an extra node (see TryDeferReleaseUntilCaptureEnds).</summary>
    internal int LastCaptureFreeNodeCount { get; private set; }

    /// <summary>Kernel nodes in the most recent step capture: work another thread enqueued would show up here.</summary>
    internal int LastCaptureKernelNodeCount { get; private set; }

    /// <summary>Memset nodes in the most recent step capture: each is a zero-fill replayed every step.</summary>
    internal int LastCaptureMemsetNodeCount { get; private set; }

    /// <summary>Memcpy nodes in the most recent step capture: each is a device copy replayed every step.</summary>
    internal int LastCaptureMemcpyNodeCount { get; private set; }

    // CUgraphNodeType values (cuda.h) this file reads.
    private enum GraphNodeType
    {
        Kernel = 0,     // CU_GRAPH_NODE_TYPE_KERNEL
        Memcpy = 1,     // CU_GRAPH_NODE_TYPE_MEMCPY
        Memset = 2,     // CU_GRAPH_NODE_TYPE_MEMSET
        MemAlloc = 10,  // CU_GRAPH_NODE_TYPE_MEM_ALLOC
        MemFree = 11,   // CU_GRAPH_NODE_TYPE_MEM_FREE
    }

    // The node-type histogram of the capture-debug trace covers types 0 .. NodeTypeHistogramSize - 1.
    private const int NodeTypeHistogramSize = 16;

    // CUDA_MEMSET_NODE_PARAMS (cuda.h, 64-bit): CUdeviceptr dst; size_t pitch; unsigned int value;
    // unsigned int elementSize; size_t width; size_t height.
    private const int MemsetParamsElementSizeOffset = 8 + 8 + 4;                    // after dst, pitch, value
    private const int MemsetParamsWidthOffset = MemsetParamsElementSizeOffset + 4;  // after elementSize
    private const int MemsetParamsHeightOffset = MemsetParamsWidthOffset + 8;       // after width

    // CUDA_KERNEL_NODE_PARAMS starts with its CUfunction.
    private const int KernelParamsFunctionOffset = 0;

    // One host buffer receives either parameter block from the driver (the memset block is 40 bytes): room for the
    // larger, with headroom for the kernel block's later versions (v2 adds a kernel and a context handle to v1).
    private const int NodeParamsScratchBytes = 256;

    private static int CountNodes(IntPtr graph, GraphNodeType nodeType)
    {
        ulong count = 0;
        if (CudaNativeBindings.cuGraphGetNodes(graph, IntPtr.Zero, ref count) != CudaResult.Success || count == 0) return 0;
        var nodes = new IntPtr[count];
        if (CudaNativeBindings.cuGraphGetNodesArray(graph, nodes, ref count) != CudaResult.Success) return 0;
        int matches = 0;
        for (ulong i = 0; i < count; i++)
            if (CudaNativeBindings.cuGraphNodeGetType(nodes[i], out int t) == CudaResult.Success && t == (int)nodeType) matches++;
        return matches;
    }

    /// <summary>
    /// "bytes -> kernel" for every memset node of <paramref name="graph"/>: the kernel that depends on the zero-fill (an
    /// accumulating GEMM, a split-K reduction, our own scratch consumer), or "after kernel" when nothing depends on it.
    /// Diagnostics only; an introspection call that fails leaves that part of the entry as "?".
    /// </summary>
    private static string? DescribeMemsetNodes(IntPtr graph)
    {
        ulong count = 0;
        if (CudaNativeBindings.cuGraphGetNodes(graph, IntPtr.Zero, ref count) != CudaResult.Success || count == 0) return null;
        var nodes = new IntPtr[count];
        if (CudaNativeBindings.cuGraphGetNodesArray(graph, nodes, ref count) != CudaResult.Success) return null;
        var parts = new System.Collections.Generic.List<string>();
        IntPtr scratch = System.Runtime.InteropServices.Marshal.AllocHGlobal(NodeParamsScratchBytes);
        try
        {
            for (ulong i = 0; i < count; i++)
            {
                if (CudaNativeBindings.cuGraphNodeGetType(nodes[i], out int t) != CudaResult.Success || t != (int)GraphNodeType.Memset) continue;
                string bytes = "?";
                if (CudaNativeBindings.cuGraphMemsetNodeGetParams(nodes[i], scratch) == CudaResult.Success)
                {
                    long elementSize = System.Runtime.InteropServices.Marshal.ReadInt32(scratch, MemsetParamsElementSizeOffset);
                    long width = System.Runtime.InteropServices.Marshal.ReadInt64(scratch, MemsetParamsWidthOffset);
                    long height = System.Runtime.InteropServices.Marshal.ReadInt64(scratch, MemsetParamsHeightOffset);
                    bytes = (elementSize * width * Math.Max(1, height)).ToString(System.Globalization.CultureInfo.InvariantCulture) + "B";
                }

                string? consumer = NeighbourKernelName(nodes[i], scratch, dependents: true);
                parts.Add(consumer is not null
                    ? bytes + " -> " + consumer
                    : bytes + " after " + (NeighbourKernelName(nodes[i], scratch, dependents: false) ?? "?"));
            }
        }
        finally
        {
            System.Runtime.InteropServices.Marshal.FreeHGlobal(scratch);
        }

        return parts.Count == 0 ? null : string.Join("; ", parts);
    }

    /// <summary>The name of the first kernel node among <paramref name="node"/>'s dependents (or dependencies).</summary>
    private static string? NeighbourKernelName(IntPtr node, IntPtr scratch, bool dependents)
    {
        try
        {
            ulong n = 0;
            var rc = dependents
                ? CudaNativeBindings.cuGraphNodeGetDependentNodes(node, null, ref n)
                : CudaNativeBindings.cuGraphNodeGetDependencies(node, null, ref n);
            if (rc != CudaResult.Success || n == 0) return null;
            var neighbours = new IntPtr[n];
            rc = dependents
                ? CudaNativeBindings.cuGraphNodeGetDependentNodes(node, neighbours, ref n)
                : CudaNativeBindings.cuGraphNodeGetDependencies(node, neighbours, ref n);
            if (rc != CudaResult.Success) return null;
            for (ulong j = 0; j < n; j++)
            {
                if (CudaNativeBindings.cuGraphNodeGetType(neighbours[j], out int t) != CudaResult.Success || t != (int)GraphNodeType.Kernel) continue;
                if (CudaNativeBindings.cuGraphKernelNodeGetParams(neighbours[j], scratch) != CudaResult.Success) return "kernel";
                IntPtr func = System.Runtime.InteropServices.Marshal.ReadIntPtr(scratch, KernelParamsFunctionOffset);
                try
                {
                    return CudaNativeBindings.cuFuncGetName(out var name, func) == CudaResult.Success && name != IntPtr.Zero
                        ? System.Runtime.InteropServices.Marshal.PtrToStringAnsi(name) ?? "kernel"
                        : "kernel";
                }
                catch (EntryPointNotFoundException)
                {
                    return "kernel";
                }
            }
            return null;
        }
        catch (EntryPointNotFoundException)
        {
            return null;
        }
    }

    /// <summary>Test hook: runs inside EnterCapture's setup, where a CUDA setup call can fail.</summary>
    internal static Action? TestHookCaptureSetup;

    /// <summary>Test hook: runs on the capturing thread right after the step capture opens.</summary>
    internal static Action? TestHookInsideCapture;
    internal static Action<string>? TestHookCapturedCopy;

    /// <summary>
    /// Test hook: runs on the capturing thread after the gate is released and the graph's nodes are counted, before the
    /// counts are described: where another thread's capture can overwrite the LastCapture* telemetry.
    /// </summary>
    internal static Action? TestHookAfterCaptureCounted;

    // The gate protects the stream capture and its module-pin collector together. Once recording ends, the
    // collector belongs only to the graph being finalized; another thread may start a new capture immediately.
    private void ExitCapture(DirectPtxCapturePinSet pins)
    {
        try { DetachDirectPtxCapturePinTracking(pins); }
        finally { ExitCapture(); }
    }

    /// <summary>Call right after cuStreamEndCapture, so the queued releases are not captured.</summary>
    private void ExitCapture()
    {
        if (t_captureDepth == 0 || --t_captureDepth > 0) return;
        try
        {
            CudaCurrentStream.Restore(t_ambientBeforeCapture);
            t_ambientBeforeCapture = default;
            t_captureMainStream = IntPtr.Zero;
            t_captureStream = IntPtr.Zero;
            if (IsCublasAvailable) _ = _cublasHandle;   // back on the compute stream
        }
        finally
        {
            // Released whatever happened above: a gate left held blocks every later capture and context sync.
            System.Threading.Monitor.Exit(CaptureGateFor(_cudaContext));
        }
        var releases = t_postCaptureReleases;
        if (releases is null || releases.Count == 0) return;
        t_postCaptureReleases = null;
        foreach (var release in releases)
        {
            try { release(); }
            catch (Exception ex)
            {
                // One buffer's release must not strand the rest, but a failed free is a leak: count it and say why.
                Interlocked.Increment(ref _failedDeferredReleases);
                GcDiag($"deferred release FAILED: {ex.GetType().Name}: {ex.Message}");
            }
        }
    }

    public IntPtr CaptureGraph(Action launch)
    {
        // Every zero return reports no graph: the diagnostics must not still describe a previous capture's.
        t_lastCaptureNodeCounts = null;
        if (!IsAvailable || launch is null)
        {
            t_lastCaptureFailure = !IsAvailable ? "the CUDA backend is not available" : "no capture body was given";
            return IntPtr.Zero;
        }
        using var _ = PushContext();

        // Capture on this backend's side stream, entered only by this thread: other threads keep submitting to the
        // compute stream untouched (see _captureStream). The side stream first waits for everything already queued
        // on the compute stream, so captured work sees prior results; replays launch on the compute stream.
        return CaptureWithPrivateMemory(() => CaptureGraphOnCurrentStream(launch), graphExec => graphExec);
    }

    // Per thread: captures are thread-local (CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), and the reader is the thread that
    // just called CaptureGraph / TryUpdateCapturedGraph.
    // Graphs recorded while fp32 GEMMs ran TF32 (cuBLAS in its TF32 math mode, a TF32 GEMM route). A graph replays the
    // kernels it recorded, so one replayed after AllowTF32 was turned off (or determinism on) would keep running TF32:
    // its owner asks CapturedGraphRunsRetiredTf32 before a replay and records the step again under the live policy.
    private readonly System.Collections.Concurrent.ConcurrentDictionary<IntPtr, byte> _tf32CapturedGraphs = new();

    // Set or clear on every capture: the driver may hand a destroyed graph's handle to a later one.
    private void RecordGraphMathPolicy(IntPtr graphExec, bool tf32)
    {
        if (tf32) _tf32CapturedGraphs[graphExec] = 0;
        else _tf32CapturedGraphs.TryRemove(graphExec, out _);
    }

    /// <summary>
    /// True when <paramref name="graphExec"/> (from <see cref="CaptureGraph"/>) recorded TF32 GEMMs and the live policy
    /// on the calling thread is now strict FP32, so replaying it would run math the policy no longer allows.
    /// </summary>
    internal bool CapturedGraphRunsRetiredTf32(IntPtr graphExec) =>
        graphExec != IntPtr.Zero && !_tf32CapturedGraphs.IsEmpty && _tf32CapturedGraphs.ContainsKey(graphExec)
        && !GemmMathPolicyIsTf32;

    /// <summary>
    /// <see cref="CapturedGraphRunsRetiredTf32(IntPtr)"/> for any graph-capturing backend: false for one that is not
    /// CUDA (no TF32 policy) and for zero handles.
    /// </summary>
    internal static bool GraphRunsRetiredTf32(IGpuGraphCapture backend, IntPtr graphExec) =>
        backend is CudaBackend cuda && cuda.CapturedGraphRunsRetiredTf32(graphExec);

    /// <summary>The live fp32 GEMM math policy on the calling thread for any backend: TF32 only on a CUDA backend.</summary>
    internal static bool GemmMathPolicyIsTf32On(IDirectGpuBackend backend) =>
        backend is CudaBackend cuda && cuda.GemmMathPolicyIsTf32;

    [ThreadStatic] private static string? t_lastCaptureFailure;

    /// <inheritdoc cref="IGpuGraphCapture.LastCaptureFailure"/>
    string? IGpuGraphCapture.LastCaptureFailure => t_lastCaptureFailure;

    [ThreadStatic] private static GraphNodeCounts? t_lastCaptureNodeCounts;

    /// <inheritdoc cref="IGpuGraphCapture.LastCaptureNodeCounts"/>
    GraphNodeCounts? IGpuGraphCapture.LastCaptureNodeCounts => t_lastCaptureNodeCounts;

    private static string DescribeCaptureException(Exception ex)
    {
        var inner = ex;
        while (inner is AggregateException { InnerException: { } aggInner }) inner = aggInner;
        while (inner is System.Reflection.TargetInvocationException { InnerException: { } tieInner }) inner = tieInner;
        string description = "the captured step body threw " + inner.GetType().Name + ": " + inner.Message;
        // The plan's diagnostics promise that AIDOTNET_GRAPH_CAPTURE_DEBUG=1 names the op: the throwing frames do.
        if (s_captureDebug && inner.StackTrace is { } stack)
            description += " at " + string.Join(" <- ", stack.Split('\n')
                .Select(frame => frame.Trim()).Where(frame => frame.StartsWith("at AiDotNet", StringComparison.Ordinal))
                .Take(12).Select(frame => frame.Substring(3).Split(new[] { " in " }, StringSplitOptions.None)[0]));
        return description;
    }


    private IntPtr CaptureGraphOnCurrentStream(Action launch)
    {
        bool capturedTf32 = false;
        t_lastCaptureFailure = null;
        t_lastCaptureNodeCounts = null;
        EnterCapture();
        DirectPtxCapturePinSet directPtxPins;
        try { directPtxPins = BeginDirectPtxCapturePinTracking(); }
        catch
        {
            ExitCapture();
            throw;
        }
        var rc = CudaNativeBindings.cuStreamBeginCapture(_stream, CudaNativeBindings.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
        if (rc != CudaResult.Success)
        {
            ExitCapture(directPtxPins);
            AbortDirectPtxCapturePinTracking(directPtxPins);
            GcDiag($"beginCapture FAILED rc={rc}");
            t_lastCaptureFailure = "cuStreamBeginCapture failed: " + rc;
            return IntPtr.Zero;
        }

        // If the action throws, abort the capture so the stream is not left in
        // capturing state (which would break every subsequent op on it).
        try
        {
            _backendStreamCaptureActive = true;
            System.Threading.Interlocked.Increment(ref _captureGeneration);
            System.Threading.Interlocked.Increment(ref s_captureEpoch);
            capturedTf32 = GemmMathPolicyIsTf32;
            TestHookInsideCapture?.Invoke();
            launch();
            capturedTf32 |= GemmMathPolicyIsTf32;
        }
        catch (Exception ex)
        {
            { var st = ex.StackTrace?.Replace("\r", "").Replace("\n", " >> ") ?? ""; GcDiag($"launch() THREW {ex.GetType().Name}: {ex.Message} | {st.Substring(0, System.Math.Min(2500, st.Length))}"); }
            t_lastCaptureFailure = DescribeCaptureException(ex);
            CudaNativeBindings.cuStreamEndCapture(_stream, out var abortedGraph);
            ExitCapture(directPtxPins);
            if (abortedGraph != IntPtr.Zero) CudaNativeBindings.cuGraphDestroy(abortedGraph);
            AbortDirectPtxCapturePinTracking(directPtxPins);
            return IntPtr.Zero;
        }
        finally
        {
            _backendStreamCaptureActive = false;
            // Bumped again as the capture ends, so a buffer allocated inside it (a workspace or scratch grown while the
            // captured work ran) is older than the current value and so is retired, never freed, when replaced.
            System.Threading.Interlocked.Increment(ref _captureGeneration);
            System.Threading.Interlocked.Increment(ref s_captureEpoch);
        }

        rc = CudaNativeBindings.cuStreamEndCapture(_stream, out var graph);
        ExitCapture(directPtxPins);
        if (rc != CudaResult.Success || graph == IntPtr.Zero)
        {
            AbortDirectPtxCapturePinTracking(directPtxPins);
            GcDiag($"endCapture FAILED rc={rc} graph={(graph != IntPtr.Zero)} (a non-capturable op — sync HtoD/DtoH or cuMemAlloc — was issued during launch)");
            t_lastCaptureFailure = "cuStreamEndCapture returned " + rc + (graph == IntPtr.Zero ? " with no graph" : "")
                + " (the capture was invalidated by a non-capturable call in the step body: a host read, a synchronous "
                + "copy or an allocation)";
            return IntPtr.Zero;
        }

        // Diagnostic: how many kernel/memory nodes did the capture actually record? A near-empty graph means
        // the forward's ops were short-circuited (e.g. served from the activation cache) during capture, so
        // replay reproduces a frozen output that ignores refreshed inputs.
        // Counted into locals: another thread can capture on this backend once ExitCapture released the gate, and it
        // overwrites the LastCapture* telemetry; this graph's description and node counts must come from this graph.
        int freeNodes = CountNodes(graph, GraphNodeType.MemFree);
        int kernelNodes = CountNodes(graph, GraphNodeType.Kernel);
        int memcpyNodes = CountNodes(graph, GraphNodeType.Memcpy);
        int memsetNodes = CountNodes(graph, GraphNodeType.Memset);
        LastCaptureFreeNodeCount = freeNodes;
        LastCaptureKernelNodeCount = kernelNodes;
        LastCaptureMemcpyNodeCount = memcpyNodes;
        LastCaptureMemsetNodeCount = memsetNodes;
        TestHookAfterCaptureCounted?.Invoke();
        string? lastMemsetSources = memsetNodes > 0 ? DescribeMemsetNodes(graph) : null;
        { ulong nodeCount = 0; var gn = CudaNativeBindings.cuGraphGetNodes(graph, IntPtr.Zero, ref nodeCount); GcDiag($"captured graph node count = {nodeCount} (rc={gn})");
          // Node-type breakdown (KERNEL/MEMCPY/MEMSET/MEM_ALLOC/MEM_FREE/…) — tells us how much of the chain is
          // fusable kernels vs memcpy/alloc overhead. Only when capture-debug is on.
          if (AiDotNet.Tensors.Engines.Compilation.CompiledTrainingDiagnostics.TraceGraphCapture && nodeCount > 0 && gn == CudaResult.Success)
          {
              var nodes = new IntPtr[nodeCount]; ulong n2 = nodeCount;
              if (CudaNativeBindings.cuGraphGetNodesArray(graph, nodes, ref n2) == CudaResult.Success)
              {
                  var counts = new int[NodeTypeHistogramSize];
                  for (ulong i = 0; i < nodeCount; i++)
                      if (CudaNativeBindings.cuGraphNodeGetType(nodes[i], out int t) == CudaResult.Success && t >= 0 && t < NodeTypeHistogramSize) counts[t]++;
                  int kernel = counts[(int)GraphNodeType.Kernel], memcpy = counts[(int)GraphNodeType.Memcpy];
                  int memset = counts[(int)GraphNodeType.Memset], alloc = counts[(int)GraphNodeType.MemAlloc];
                  int free = counts[(int)GraphNodeType.MemFree];
                  GcDiag($"node types: KERNEL={kernel} MEMCPY={memcpy} MEMSET={memset} MEM_ALLOC={alloc} MEM_FREE={free} (other={nodeCount - (ulong)(kernel + memcpy + memset + alloc + free)})");
              }
          }
        }

        // PR #638 Phase B: the captured whole-step graph contains cuMemAllocAsync MEMORY NODES (the resident-into
        // backward ops allocate per-call scratch from the async pool during capture). A graph with allocation nodes
        // can only be relaunched if its allocations are freed between launches — otherwise the SECOND cuGraphLaunch
        // returns CUDA_ERROR_INVALID_VALUE (the eager-fallback trigger we saw). CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_
        // ON_LAUNCH (=1) makes the graph auto-free its own allocations at the start of each launch, so it replays
        // every step. (The freed memory returns to the async pool for the next launch's alloc nodes.)
        const ulong CU_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH = 1UL;
        rc = CudaNativeBindings.cuGraphInstantiate(out var graphExec, graph, CU_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
        CudaNativeBindings.cuGraphDestroy(graph); // exec holds its own copy; the template graph is no longer needed
        if (rc != CudaResult.Success)
        {
            GcDiag($"instantiate FAILED rc={rc}");
            t_lastCaptureFailure = "cuGraphInstantiate failed: " + rc;
            AbortDirectPtxCapturePinTracking(directPtxPins);
            return IntPtr.Zero;
        }

        CompleteDirectPtxCapturePinTracking(directPtxPins, graphExec);
        RecordGraphMathPolicy(graphExec, capturedTf32);
        GcDiag("capture+instantiate SUCCEEDED");
        t_lastCaptureNodeCounts = new GraphNodeCounts(kernelNodes, memcpyNodes, memsetNodes, lastMemsetSources);
        return graphExec;
    }

    /// <summary>
    /// Enqueues a previously <see cref="CaptureGraph"/>'d sequence on this
    /// backend's stream without synchronizing the host. The caller must preserve
    /// every captured buffer until the stream completes and must explicitly
    /// synchronize before reading results on the host.
    /// </summary>
    public void EnqueueCapturedGraph(IntPtr graphExec)
    {
        if (graphExec == IntPtr.Zero) return;
        using var _ = PushContext();
        EnqueueCapturedGraphCurrentContext(graphExec);
    }

    /// <summary>Enqueues a graph after the caller has validated this backend's context.</summary>
    private void EnqueueCapturedGraphCurrentContext(IntPtr graphExec)
    {
        CuBlasNative.CheckCudaResult(
            CudaNativeBindings.cuGraphLaunch(graphExec, _stream), "cuGraphLaunch");
    }

    /// <summary>Destroys a graph after the caller has validated this backend's context.</summary>
    private static void DestroyCapturedGraphCurrentContext(IntPtr graphExec)
    {
        if (graphExec == IntPtr.Zero) return;
        CudaNativeBindings.cuGraphExecDestroy(graphExec);
        RetireGraphMemoryPool(graphExec);
    }

    /// <summary>
    /// Replays a previously <see cref="CaptureGraph"/>'d sequence with a single
    /// <c>cuGraphLaunch</c> on this backend's stream. Refresh any input-buffer
    /// CONTENTS (same pointers) before calling to feed new per-step data.
    /// </summary>
    public void LaunchCapturedGraph(IntPtr graphExec)
    {
        if (graphExec == IntPtr.Zero) return;
        using var _ = PushContext();
        CuBlasNative.CheckCudaResult(
            CudaNativeBindings.cuGraphLaunch(graphExec, _stream), "cuGraphLaunch");
        // DEVICE-WIDE barrier so the WHOLE captured step completes before the caller's EAGER grad-clip /
        // optimizer read the gradients. The captured backward writes some grads on BLAS LEASE streams (not
        // _stream), so a stream-only sync — or no sync — lets the eager optimizer race the still-in-flight
        // grad writes and read partially-written (intermittently ZERO) gradients → non-deterministic grad
        // oscillation and a training plateau (the embedding grad flickered 0.11↔0 step-to-step). The capture
        // win is launch-overhead collapse, NOT cross-step async overlap, and a training step must finish
        // before the next anyway, so this per-step barrier costs ~nothing while making grads deterministic.
        // Every backend shares the device's primary context, so a context-wide sync would also wait on streams
        // another engine is capturing (CUDA 900). Wait on this backend's own streams instead.
        SynchronizeOwnStreams("stream sync (post-capture-launch grad barrier)");
        // main (#1065) synchronized only _stream here, on the grounds that lease-stream branches rejoin it before capture
        // ends; SynchronizeOwnStreams covers that stream and every stream this backend created, so it is the superset.
    }

    /// <summary>
    /// Re-records <paramref name="relaunch"/> into a fresh graph and updates the
    /// EXISTING <paramref name="graphExec"/> in place (cuGraphExecUpdate) instead of
    /// re-instantiating. This extends graph replay to optimizers whose kernel SCALAR
    /// args change every step — notably the Adam family's bias-correction <c>step</c>
    /// (and AdaMax/Nadam/AMSGrad): topology is identical step-to-step, only the
    /// scalar differs, so the update is cheap and the handle stays valid for
    /// <see cref="LaunchCapturedGraph"/>. Returns true when the in-place update
    /// succeeded; false means the topology diverged and the caller must re-capture
    /// via <see cref="CaptureGraph"/> + <see cref="DestroyCapturedGraph"/>.
    /// </summary>
    public bool TryUpdateCapturedGraph(IntPtr graphExec, Action relaunch)
    {
        if (graphExec == IntPtr.Zero || relaunch is null || !IsAvailable) return false;
        using var _ = PushContext();
        return CaptureWithPrivateMemory(
            () => TryUpdateCapturedGraphOnCurrentStream(graphExec, relaunch),
            updated => updated ? graphExec : IntPtr.Zero);
    }

    private bool TryUpdateCapturedGraphOnCurrentStream(IntPtr graphExec, Action relaunch)
    {
        bool capturedTf32 = false;
        t_lastCaptureFailure = null;
        EnterCapture();
        DirectPtxCapturePinSet directPtxPins;
        try { directPtxPins = BeginDirectPtxCapturePinTracking(); }
        catch
        {
            ExitCapture();
            throw;
        }
        var beginRc = CudaNativeBindings.cuStreamBeginCapture(_stream, CudaNativeBindings.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
        if (beginRc != CudaResult.Success)
        {
            ExitCapture(directPtxPins);
            AbortDirectPtxCapturePinTracking(directPtxPins);
            t_lastCaptureFailure = "cuStreamBeginCapture failed: " + beginRc;
            return false;
        }
        try
        {
            _backendStreamCaptureActive = true;
            System.Threading.Interlocked.Increment(ref _captureGeneration);
            System.Threading.Interlocked.Increment(ref s_captureEpoch);
            capturedTf32 = GemmMathPolicyIsTf32;
            relaunch();
            capturedTf32 |= GemmMathPolicyIsTf32;
        }
        catch (Exception ex)
        {
            t_lastCaptureFailure = DescribeCaptureException(ex);
            GcDiag("graph update relaunch() THREW " + ex.GetType().Name + ": " + ex.Message);
            CudaNativeBindings.cuStreamEndCapture(_stream, out var g);
            ExitCapture(directPtxPins);
            if (g != IntPtr.Zero) CudaNativeBindings.cuGraphDestroy(g);
            AbortDirectPtxCapturePinTracking(directPtxPins);
            return false;
        }
        finally
        {
            _backendStreamCaptureActive = false;
            // Bumped again as the capture ends, so a buffer allocated inside it (a workspace or scratch grown while the
            // captured work ran) is older than the current value and so is retired, never freed, when replaced.
            System.Threading.Interlocked.Increment(ref _captureGeneration);
            System.Threading.Interlocked.Increment(ref s_captureEpoch);
        }

        var endRc = CudaNativeBindings.cuStreamEndCapture(_stream, out var newGraph);
        ExitCapture(directPtxPins);
        if (endRc != CudaResult.Success || newGraph == IntPtr.Zero)
        {
            AbortDirectPtxCapturePinTracking(directPtxPins);
            t_lastCaptureFailure = "cuStreamEndCapture returned " + endRc + (newGraph == IntPtr.Zero ? " with no graph" : "")
                + " (the capture was invalidated by a non-capturable call in the step body: a host read, a synchronous "
                + "copy or an allocation)";
            return false;
        }

        var info = default(CudaNativeBindings.CUgraphExecUpdateResultInfo);
        var rc = CudaNativeBindings.cuGraphExecUpdate(graphExec, newGraph, ref info);
        CudaNativeBindings.cuGraphDestroy(newGraph);
        bool updated = rc == CudaResult.Success && info.result == 0; // info.result 0 == CU_GRAPH_EXEC_UPDATE_SUCCESS
        if (updated)
        {
            ReplaceDirectPtxGraphPins(graphExec, directPtxPins);
            RecordGraphMathPolicy(graphExec, capturedTf32);
        }
        else
        {
            AbortDirectPtxCapturePinTracking(directPtxPins);
            t_lastCaptureFailure = "cuGraphExecUpdate could not update the graph in place (result " + rc
                + ", update result " + info.result + ")";
        }
        return updated;
    }

    /// <summary>Frees a captured graph-exec handle. Safe to call with <see cref="IntPtr.Zero"/>.</summary>
    /// <remarks>
    /// This synchronizes the owning stream and validates both driver calls through
    /// <c>CheckCudaResult</c>, so it can throw. Callers that invoke it from a
    /// <c>finally</c> block should note that a throw here replaces the primary
    /// exception, and guard the call when that must be preserved.
    /// </remarks>
    public void DestroyCapturedGraph(IntPtr graphExec)
    {
        if (graphExec == IntPtr.Zero) return;
        _tf32CapturedGraphs.TryRemove(graphExec, out _);
        // The graph's direct-PTX pins are released only after the lifecycle lock is let go: _directPtxLock is held while
        // a program builds, and a build allocates, which drains finalized frees under ContextLifecycleLock. Taking
        // _directPtxLock while still holding the lifecycle lock inverted that order and deadlocked an autotune's
        // timing-graph destroy against a concurrent declared-program build.
        bool releasePins = false;
        try
        {
            DestroyCapturedGraphUnderLifecycleLock(graphExec, ref releasePins);
        }
        finally
        {
            if (releasePins) ReleaseDirectPtxGraphPins(graphExec);
        }
    }

    // Everything of DestroyCapturedGraph but the pin release, which it reports through releasePins.
    private void DestroyCapturedGraphUnderLifecycleLock(IntPtr graphExec, ref bool releasePins)
    {
        // A plan can outlive the engine it captured on (a thread-cached compiled training step disposed after its
        // model's engine was): cuCtxDestroy already reclaimed the graph with the context, and touching the dead
        // context threw "cuStreamSynchronize (graph destroy) failed: Invalid context" out of plan disposal.
        // Checked under the lifecycle lock so a concurrent context destroy cannot land between check and use.
        lock (ContextLifecycleLock)
        {
            if (!IsLiveContext(_cudaContext, _contextGeneration))
            {
                releasePins = true;
                return;
            }
            // A context the circuit breaker found corrupted is not called into at all, not even to wait: only the
            // tracking goes (see below), and the context's memory goes with the process.
            if (AiDotNetEngine.GpuCircuitBroken)
            {
                ForgetCapturedGraph(graphExec);
                return;
            }
            using var _ = PushContext();
            System.Runtime.ExceptionServices.ExceptionDispatchInfo? waitFailure = null;
            try
            {
                CuBlasNative.CheckCudaResult(
                    CudaNativeBindings.cuStreamSynchronize(_stream),
                    "cuStreamSynchronize (graph destroy)");
            }
            catch (Exception ex)
            {
                waitFailure = System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(ex);
            }

            // Destroyed and unpinned even when the wait failed: the caller has already let go of the handle, so
            // nothing else would ever destroy this graph or release what it pins. Not on a context the circuit
            // breaker found corrupted, where any native call can fault: only the tracking goes, and the context's
            // memory goes with the process, as the breaker itself leaves it.
            if (AiDotNetEngine.GpuCircuitBroken)
            {
                ForgetCapturedGraph(graphExec);
            }
            else
            {
                try
                {
                    var destroyed = CudaNativeBindings.cuGraphExecDestroy(graphExec);
                    // The failed wait is the error reported; a destroy failing after it is only traced.
                    if (waitFailure is null) CuBlasNative.CheckCudaResult(destroyed, "cuGraphExecDestroy");
                    else if (destroyed != CudaResult.Success)
                        System.Diagnostics.Trace.TraceWarning("cuGraphExecDestroy returned " + destroyed + " after a failed wait.");
                }
                finally
                {
                    releasePins = true;
                    RetireGraphMemoryPool(graphExec);
                }
            }

            waitFailure?.Throw();
        }
    }

    /// <summary>
    /// Host→device copy of raw bytes into a byte/blob GPU buffer (e.g. the int8
    /// quantized moments and double per-block scales of the 8-bit optimizer).
    /// </summary>
    public unsafe void UploadBytes(IGpuBuffer buffer, byte[] data)
    {
        CountHostTransferIfCapturing();
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (data is null) throw new ArgumentNullException(nameof(data));
        using var _ = PushContext();
        fixed (byte* src = data)
        {
            CuBlasNative.CheckCudaResult(
                CuBlasNative.cuMemcpyHtoD(buffer.Handle, (IntPtr)src, (ulong)data.Length), "cuMemcpyHtoD(bytes)");
        }
    }

    /// <summary>Device→host copy of raw bytes (synchronizes the compute stream first).</summary>
    public unsafe byte[] DownloadBytes(IGpuBuffer buffer, int byteCount)
    {
        CountHostTransferIfCapturing();
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        using var _ = PushContext();
        CuBlasNative.CheckCudaResult(CudaNativeBindings.cuStreamSynchronize(_stream), "cuStreamSynchronize(downloadBytes)");
        var dst = new byte[byteCount];
        fixed (byte* d = dst)
        {
            CuBlasNative.CheckCudaResult(
                CuBlasNative.cuMemcpyDtoH((IntPtr)d, buffer.Handle, (ulong)byteCount), "cuMemcpyDtoH(bytes)");
        }
        return dst;
    }

    /// <summary>
    /// Sets <paramref name="byteCount"/> bytes of <paramref name="buffer"/> to
    /// <paramref name="value"/> on the compute stream (cuMemsetD8Async). Used by the
    /// compiled-training-step graph capture to zero accumulating gradient buffers AS
    /// A GPU OP inside the captured sequence — a host-side Array.Clear would not be
    /// replayed by cuGraphLaunch, so the grads would accumulate across replays.
    /// </summary>
    public void MemsetBuffer(IGpuBuffer buffer, byte value, long byteCount)
    {
        if (buffer is null || byteCount <= 0) return;
        using var _ = PushContext();
        CuBlasNative.CheckCudaResult(
            CudaNativeBindings.cuMemsetD8Async(buffer.Handle, value, (ulong)byteCount, _stream), "cuMemsetD8Async");
    }

    /// <summary>
    /// Async device→device copy on the compute stream (cuMemcpyDtoDAsync). The
    /// synchronous CopyBuffer/cuMemcpyDtoD would abort stream capture, so the
    /// graph-captured step re-seeds the loss gradient through this instead.
    /// </summary>
    public void CopyBufferDtoD(IGpuBuffer source, IGpuBuffer destination, long byteCount)
    {
        if (source is null || destination is null || byteCount <= 0) return;
        if (TestHookCapturedCopy is { } trace && IsCapturingOnThisThread) trace($"CopyBufferDtoD bytes={byteCount}");
        using var _ = PushContext();
        CuBlasNative.CheckCudaResult(
            CudaNativeBindings.cuMemcpyDtoDAsync(destination.Handle, source.Handle, (ulong)byteCount, _stream), "cuMemcpyDtoDAsync(graph)");
    }

    // This backend's side-stream capture, or any capture scope on this thread: managed state only.
    bool IGpuGraphCapture.CaptureActiveOnThisThread => _backendStreamCaptureActive || IsCapturingOnThisThread;

    /// <summary>True while this backend's stream is mid-capture (diagnostics).</summary>
    public bool IsStreamCapturing()
    {
        if (!IsAvailable) return false;
        using var _ = PushContext();
        return IsStreamCapturingCurrentContext();
    }

    /// <summary>
    /// Capture query for dispatchers that have already established this
    /// backend's context on the calling thread. Keeping this separate from the
    /// public diagnostic avoids a redundant push/pop pair in resident-kernel
    /// hot paths while preserving the external-capture safety check.
    /// </summary>
    private bool IsStreamCapturingCurrentContext()
    {
        if (CudaNativeBindings.cuStreamIsCapturing(_stream, out int status) != CudaResult.Success)
            return false;
        return status != 0;
    }

    /// <summary>Raw capture status (0=NONE, 1=ACTIVE, 2=INVALIDATED, -1=unknown). Used to pinpoint the FIRST
    /// op that issues a non-capturable operation (which silently invalidates the whole capture).</summary>
    public int StreamCaptureStatusRaw()
    {
        if (!IsAvailable) return -1;
        using var _ = PushContext();
        if (CudaNativeBindings.cuStreamIsCapturing(_stream, out int status) != CudaResult.Success)
            return -1;
        return status;
    }
}
