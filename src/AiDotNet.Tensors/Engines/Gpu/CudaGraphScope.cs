using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;

namespace AiDotNet.Tensors.Engines.Gpu;

/// <summary>
/// Records a sequence of GPU operations as a CUDA graph, then replays it
/// with zero kernel launch overhead. Equivalent to PyTorch's
/// <c>torch.cuda.CUDAGraph</c> with <c>torch.cuda.graph()</c>.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Every time you run a GPU operation, there's a small
/// overhead for the CPU to tell the GPU what to do (kernel launch). For training loops
/// that repeat the same operations millions of times, this overhead adds up.
/// CUDA graphs record the entire sequence of GPU operations once, then replay
/// it as a single pre-compiled command — eliminating launch overhead entirely.</para>
///
/// <para><b>Usage:</b></para>
/// <code>
/// // Warmup run (required by CUDA graphs)
/// var output = model.Forward(input);
///
/// // Create a user CUDA stream for capture. The default/null stream
/// // (IntPtr.Zero) is rejected by cuStreamBeginCapture, so a user-created
/// // stream is required. IDirectGpuBackend does NOT define a CreateStream
/// // API today — use the CUDA driver binding directly, and dispose via
/// // cuStreamDestroy when finished. The scope does not take ownership of
/// // the stream; the caller is responsible for its lifetime.
/// CudaNativeBindings.cuStreamCreate(out IntPtr stream, flags: 0);
/// try
/// {
///     // Record the graph on that stream
///     using var graph = new CudaGraphScope(backend, stream);
///     graph.BeginCapture();
///     var recorded = model.Forward(input);  // Operations are recorded while being dispatched on `stream`
///     graph.EndCapture();
///
///     // Replay with zero launch overhead
///     for (int epoch = 0; epoch &lt; 1000; epoch++)
///     {
///         graph.Replay();  // Instant replay of all recorded operations
///     }
/// }
/// finally
/// {
///     CudaNativeBindings.cuStreamDestroy(stream);
/// }
/// </code>
/// </remarks>
public sealed class CudaGraphScope : IDisposable
{
    // Backend retained for future graph replay integration (batch execution,
    // resource lifetime, device-memory validation). Capture/replay itself only
    // uses _stream — the backend reference is carried for future enhancements
    // and to tie the scope's lifetime to a specific GPU context.
    internal readonly IDirectGpuBackend Backend;
    private readonly IntPtr _stream;
    private IntPtr _graph;
    private IntPtr _graphExec;
    private bool _isCapturing;
    private bool _hasGraph;
    private bool _capturedTf32;
    private bool _disposed;
    // Held from BeginCapture to EndCapture (see CudaBackend.ExternalCaptureGate).
    private object? _captureGate;
    private int _captureThread;

    /// <summary>
    /// Gets whether the backend supports graph capture (requires CUDA backend).
    /// </summary>
    public bool IsSupported { get; }

    /// <summary>
    /// Gets whether a graph is currently being captured.
    /// </summary>
    public bool IsCapturing => _isCapturing;

    /// <summary>
    /// Gets whether a graph has been captured and is ready for replay.
    /// </summary>
    public bool HasGraph => _hasGraph;

    /// <summary>
    /// True when the graph recorded fp32 GEMMs that ran TF32 and the live policy (<see cref="CudaDispatchPolicy.AllowTF32"/>,
    /// determinism) is strict FP32 now: a replay would keep running the TF32 kernels, so the graph must be captured
    /// again. <see cref="Replay"/> refuses it; GraphedInferenceStep and GraphedTrainingStep recapture.
    /// </summary>
    internal bool MathPolicyRetired => _hasGraph && _capturedTf32 && !LivePolicyIsTf32();

    // The fp32 GEMM math policy on the calling thread, as the CUDA backend resolves it (TF32 only on a CUDA backend).
    private bool LivePolicyIsTf32() => CudaBackend.GemmMathPolicyIsTf32On(Backend);

    /// <summary>
    /// Creates a new CUDA graph scope.
    /// </summary>
    /// <param name="backend">
    /// The direct GPU backend to associate with this scope (typically a
    /// <c>CudaBackend</c>). Any <see cref="IDirectGpuBackend"/> is accepted;
    /// graph capture only uses the supplied CUDA <paramref name="stream"/>,
    /// but the backend reference is retained for lifecycle management and
    /// future batch-execution integration.
    /// </param>
    /// <param name="stream">The CUDA stream to capture on. Must be a user-created stream, not the default/null stream (CUDA requires this for graph capture).</param>
    public CudaGraphScope(IDirectGpuBackend backend, IntPtr stream)
    {
        Backend = backend ?? throw new ArgumentNullException(nameof(backend));
        if (stream == IntPtr.Zero)
            throw new ArgumentException("CUDA graph capture requires a user-created stream, not the default stream (IntPtr.Zero). Create a stream via cuStreamCreate first.", nameof(stream));
        _stream = stream;

        // Check if this is actually a CUDA backend that supports graph capture (CUDA 10.0+)
        IsSupported = CudaNativeBindings.IsAvailable && CudaNativeBindings.SupportsGraphCapture;
    }

    /// <summary>
    /// Begins capturing GPU operations into a graph.
    /// All subsequent GPU operations on this stream will be recorded instead of executed.
    /// </summary>
    public void BeginCapture()
    {
        if (_isCapturing)
            throw new InvalidOperationException("Graph capture is already in progress.");

        if (!IsSupported)
            throw new NotSupportedException("CUDA graph capture requires a CUDA-capable GPU.");

        // Clean up any previous graph
        CleanupGraph();

        object? gate = CudaBackend.ExternalCaptureGate(Backend);
        if (gate is not null) System.Threading.Monitor.Enter(gate);
        _captureGate = gate;

        try
        {
            // Library state a captured GEMM would otherwise create lazily (an allocation, which invalidates the capture).
            // Under the gate, as a capture of the backend's own prepares it: two at once would each create the scratch.
            CudaBackend.PrepareForExternalCapture(Backend);
        }
        catch
        {
            ReleaseCaptureGate();
            throw;
        }

        var result = CudaNativeBindings.cuStreamBeginCapture(
            // Thread-local: other threads' engines share the device context and must keep working during capture.
            _stream, CudaNativeBindings.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);

        if (result != CudaResult.Success)
        {
            ReleaseCaptureGate();
            throw new InvalidOperationException($"cuStreamBeginCapture failed: {result}");
        }

        _isCapturing = true;
        _captureThread = Environment.CurrentManagedThreadId;
        _capturedTf32 = LivePolicyIsTf32();
    }

    /// <summary>
    /// Ends the graph capture. The recorded operations can be replayed via <see cref="Replay"/>.
    /// </summary>
    /// <exception cref="InvalidOperationException">No capture is in progress, another thread began it (it stays in
    /// progress then), or CUDA refused the graph.</exception>
    public void EndCapture()
    {
        if (!_isCapturing)
            throw new InvalidOperationException("No graph capture in progress.");
        ThrowIfOtherThreadCaptures();

        var result = CudaNativeBindings.cuStreamEndCapture(_stream, out _graph);
        _isCapturing = false;
        ReleaseCaptureGate();
        _capturedTf32 |= LivePolicyIsTf32();   // the policy may have changed while the work was recorded

        if (result != CudaResult.Success)
            throw new InvalidOperationException($"cuStreamEndCapture failed: {result}");

        // Instantiate the graph for execution
        result = CudaNativeBindings.cuGraphInstantiate(
            out _graphExec, _graph, 0);

        if (result != CudaResult.Success)
        {
            CudaNativeBindings.cuGraphDestroy(_graph);
            _graph = IntPtr.Zero;
            throw new InvalidOperationException($"cuGraphInstantiate failed: {result}");
        }

        _hasGraph = true;
    }

    /// <summary>
    /// Replays the captured graph with zero kernel launch overhead.
    /// </summary>
    /// <exception cref="InvalidOperationException">No graph was captured, or the graph recorded TF32 GEMMs and the TF32
    /// policy (or deterministic mode) has since made fp32 GEMMs strict: capture it again (BeginCapture/EndCapture) so
    /// the replay runs the math the live policy allows.</exception>
    public void Replay()
    {
        if (!_hasGraph)
            throw new InvalidOperationException("No graph has been captured. Call BeginCapture/EndCapture first.");
        if (MathPolicyRetired)
            throw new InvalidOperationException(
                "The graph was captured while fp32 GEMMs ran TF32, and the policy is strict FP32 now (AllowTF32 was " +
                "turned off or deterministic mode on). Capture it again so the replay follows the live policy.");

        var result = CudaNativeBindings.cuGraphLaunch(_graphExec, _stream);
        if (result != CudaResult.Success)
            throw new InvalidOperationException($"cuGraphLaunch failed: {result}");

        // Synchronize the stream to ensure the graph execution completes
        CudaNativeBindings.cuStreamSynchronize(_stream);
    }

    // Only the thread that began a thread-local capture can end it and release the gate. Another one must leave the state
    // as it is, or the gate would stay locked for good.
    private void ThrowIfOtherThreadCaptures()
    {
        if (_isCapturing && _captureThread != Environment.CurrentManagedThreadId)
            throw new InvalidOperationException(
                $"Thread {_captureThread} began this graph capture and has to end it; this is thread {Environment.CurrentManagedThreadId}. " +
                "Call EndCapture or Dispose on the thread that called BeginCapture.");
    }

    private void ReleaseCaptureGate()
    {
        object? gate = _captureGate;
        _captureGate = null;
        if (gate is not null) System.Threading.Monitor.Exit(gate);
    }

    private void CleanupGraph()
    {
        if (_graphExec != IntPtr.Zero)
        {
            CudaNativeBindings.cuGraphExecDestroy(_graphExec);
            _graphExec = IntPtr.Zero;
        }
        if (_graph != IntPtr.Zero)
        {
            CudaNativeBindings.cuGraphDestroy(_graph);
            _graph = IntPtr.Zero;
        }
        _hasGraph = false;
    }

    /// <summary>Destroys the graph, and cancels a capture in progress.</summary>
    /// <exception cref="InvalidOperationException">Another thread began the capture that is in progress. Nothing changes then.</exception>
    public void Dispose()
    {
        if (_disposed) return;
        ThrowIfOtherThreadCaptures();
        _disposed = true;

        if (_isCapturing)
        {
            // Cancel the capture and destroy the leaked graph handle
            try
            {
                var result = CudaNativeBindings.cuStreamEndCapture(_stream, out var discardGraph);
                if (result == CudaResult.Success && discardGraph != IntPtr.Zero)
                    CudaNativeBindings.cuGraphDestroy(discardGraph);
            }
            catch { }
            _isCapturing = false;
            ReleaseCaptureGate();
        }

        CleanupGraph();
    }
}

/// <summary>
/// Configuration for pinned (page-locked) memory allocation.
/// Pinned memory enables faster CPU-GPU transfers by avoiding OS page faults.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Normal memory can be moved around by the operating system
/// (paged to disk, relocated, etc.). Pinned memory is locked in place, which means the GPU
/// can transfer data directly without waiting for the OS. This can make CPU-GPU transfers
/// 2-3x faster, but uses more memory.</para>
/// </remarks>
public static class PinnedMemoryConfig
{
    /// <summary>
    /// Gets or sets whether to use pinned memory for GPU uploads by default.
    /// When enabled, AllocateBuffer uses page-locked memory for faster DMA transfers.
    /// Default is false — enable for training workloads with frequent CPU-GPU transfers.
    /// </summary>
    public static bool UsePinnedMemoryByDefault { get; set; }

    /// <summary>
    /// Gets or sets the minimum tensor size (in elements) to use pinned memory.
    /// Tensors smaller than this threshold use regular memory (pinning overhead not worth it).
    /// Default is 4096 elements.
    /// </summary>
    public static int PinnedMemoryThreshold { get; set; } = 4096;
}
