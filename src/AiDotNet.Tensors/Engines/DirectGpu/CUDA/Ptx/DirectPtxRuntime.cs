using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Globalization;
using System.Text;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx;

/// <summary>
/// Minimal CUDA Driver-API runtime for loading and launching hand-emitted PTX.
/// It deliberately has no dependency on cudart, NVRTC, cuBLAS, or cuDNN.
/// </summary>
internal sealed class DirectPtxRuntime : IDisposable
{
    [ThreadStatic] private static IntPtr s_scopedContext;
    [ThreadStatic] private static int s_scopeDepth;
    private IntPtr _context;
    private IntPtr _ownStream;
    // Borrowed mode follows the owner's CURRENT stream (a backend's capture side stream while its thread captures,
    // else its compute stream) instead of freezing whichever stream was current when the runtime was created.
    private readonly Func<IntPtr>? _borrowedStream;
    private IntPtr _stream => _borrowedStream is null ? _ownStream : _borrowedStream();
    private readonly bool _ownsContext;
    // The device whose primary context a standalone runtime retained (released on Dispose), or -1 when borrowed.
    private readonly int _retainedPrimaryDevice = -1;
    // A standalone runtime's live buffers and modules. Its private context used to free whatever a caller never
    // disposed; the shared primary context it now retains outlives it, so Dispose frees the leftovers itself.
    private readonly System.Collections.Concurrent.ConcurrentDictionary<IDisposable, byte> _live =
        new System.Collections.Concurrent.ConcurrentDictionary<IDisposable, byte>();

    internal void TrackResource(IDisposable resource)
    {
        if (_retainedPrimaryDevice >= 0) _live.TryAdd(resource, 0);
    }

    internal void UntrackResource(IDisposable resource) => _live.TryRemove(resource, out _);
    private readonly bool _ownsStream;
    private bool _disposed;

    internal int DeviceOrdinal { get; }
    internal string DeviceName { get; }
    internal int ComputeCapabilityMajor { get; }
    internal int ComputeCapabilityMinor { get; }
    internal int MaxThreadsPerMultiprocessor { get; }
    internal int MaxRegistersPerMultiprocessor { get; }
    internal int MaxRegistersPerBlock { get; }
    internal DirectPtxArchitectureFamily ArchitectureFamily { get; }
    internal string DeviceUuid { get; }
    internal int DriverVersion { get; }
    internal string DeviceFingerprint { get; }
    internal Helpers.Autotune.GpuDeviceFingerprint Fingerprint { get; }
    // Resolved through the capture state: the capturing thread's launches go to the capture side stream.
    internal IntPtr Stream => CudaBackend.ResolveCaptureStream(_stream);
    internal IntPtr Context => _context;

    /// <summary>
    /// True only for a runtime with a private context. Every runtime now shares the device's primary context (a
    /// standalone one retains it, a borrowed one uses its backend's), where a context-wide synchronize would wait on --
    /// and invalidate -- another thread's capture.
    /// </summary>
    internal bool OwnsContext => _ownsContext;
    internal uint StreamFlags
    {
        get
        {
            using var _ = Enter();
            Check(CudaNativeBindings.cuStreamGetFlags(_stream, out uint flags),
                "cuStreamGetFlags");
            return flags;
        }
    }

    internal static bool IsAvailable => CudaNativeBindings.IsAvailable;

    internal DirectPtxRuntime(int deviceOrdinal = 0)
    {
        uint contextScheduling = CudaContextScheduling.ResolveContextFlags();
        Check(CuBlasNative.cuInit(0), "cuInit");
        Check(CuBlasNative.cuDeviceGet(out int device, deviceOrdinal), "cuDeviceGet");

        var name = new StringBuilder(256);
        Check(CuBlasNative.cuDeviceGetName(name, name.Capacity, device), "cuDeviceGetName");
        Check(CuBlasNative.cuDeviceGetAttribute(
            out int major, (int)CudaDeviceAttribute.ComputeCapabilityMajor, device),
            "cuDeviceGetAttribute(ComputeCapabilityMajor)");
        Check(CuBlasNative.cuDeviceGetAttribute(
            out int minor, (int)CudaDeviceAttribute.ComputeCapabilityMinor, device),
            "cuDeviceGetAttribute(ComputeCapabilityMinor)");
        Check(CuBlasNative.cuDeviceGetAttribute(
            out int maxThreadsPerMultiprocessor,
            (int)CudaDeviceAttribute.MaxThreadsPerMultiprocessor, device),
            "cuDeviceGetAttribute(MaxThreadsPerMultiprocessor)");
        int maxRegistersPerMultiprocessor = QueryRegisterCapacity(
            device, CudaDeviceAttribute.MaxRegistersPerMultiprocessor);
        int maxRegistersPerBlock = QueryRegisterCapacity(
            device, CudaDeviceAttribute.MaxRegistersPerBlock);

        // The device's primary context, retained as every backend retains it (and as PyTorch does), not a private one.
        // A private context per runtime cost a context's device memory each and a cuCtxDestroy on Dispose; tests build
        // and dispose one per case while other test threads run, and on the RTX 3090 runner a cuCtxDestroy stalled
        // every other thread's cuMemAllocHost and cublasCreate until the 15-minute hang blame killed the host (run
        // 43363422022). Releasing a retained primary context destroys nothing while any backend or runtime holds it.
        // Same scheduling flags as CudaBackend, so whichever creates the primary context first creates it alike.
        _ = CuBlasNative.cuDevicePrimaryCtxSetFlags(device, contextScheduling);
        Check(CuBlasNative.cuDevicePrimaryCtxRetain(out _context, device), "cuDevicePrimaryCtxRetain");
        _retainedPrimaryDevice = device;
        // Every step after the retain is covered: a constructor that throws returns nothing a caller could dispose, so
        // the stream it created, the context it pushed and the reference it retained are all given back here.
        bool pushed = false;
        try
        {
            Check(CuBlasNative.cuCtxPushCurrent(_context), "cuCtxPushCurrent(primary)");
            pushed = true;
            // Standalone buffers use the synchronous Driver-API copy calls, which execute
            // in the legacy default-stream ordering domain. A blocking stream preserves
            // copy-before-launch ordering; CU_STREAM_NON_BLOCKING would be independent
            // and can let a freshly launched block observe pre-upload allocation contents.
            Check(CudaNativeBindings.cuStreamCreate(out _ownStream, CudaNativeBindings.CU_STREAM_DEFAULT),
                "cuStreamCreate(blocking)");
            _ownsStream = true;
            Check(CuBlasNative.cuCtxPopCurrent(out IntPtr popped), "cuCtxPopCurrent");
            pushed = false;
            if (popped != _context)
                throw new InvalidOperationException("CUDA returned a different context from cuCtxPopCurrent.");
        }
        catch
        {
            ReleaseFailedConstruction(device, pushed);
            throw;
        }

        _ownsContext = false;
        DeviceOrdinal = deviceOrdinal;
        DeviceName = name.ToString();
        ComputeCapabilityMajor = major;
        ComputeCapabilityMinor = minor;
        MaxThreadsPerMultiprocessor = maxThreadsPerMultiprocessor;
        MaxRegistersPerMultiprocessor = maxRegistersPerMultiprocessor;
        MaxRegistersPerBlock = maxRegistersPerBlock;
        ArchitectureFamily = DirectPtxArchitecture.Classify(major, minor);
        DeviceUuid = QueryDeviceUuid(device);
        DriverVersion = CudaNativeBindings.DriverVersion;
        Fingerprint = Helpers.Autotune.GpuDeviceFingerprint.FromCuda(
            DeviceName, DeviceUuid, major, minor, DriverVersion);
        // Byte-identical to the legacy fingerprint string, so existing on-disk
        // autotune caches keyed by DeviceFingerprint remain valid.
        DeviceFingerprint = Fingerprint.ToCacheToken();
    }

    // Undoes a standalone constructor that failed after retaining the primary context: destroys the stream (with the
    // context current), pops the context if it is still pushed, and releases the retained reference exactly once.
    private void ReleaseFailedConstruction(int device, bool pushed)
    {
        if (_ownStream != IntPtr.Zero)
        {
            bool current = pushed || CuBlasNative.cuCtxPushCurrent(_context) == CudaResult.Success;
            CudaNativeBindings.cuStreamDestroy(_ownStream);
            _ownStream = IntPtr.Zero;
            if (current) CuBlasNative.cuCtxPopCurrent(out _);
        }
        else if (pushed)
        {
            CuBlasNative.cuCtxPopCurrent(out _);
        }
        CuBlasNative.cuDevicePrimaryCtxRelease(device);
        _context = IntPtr.Zero;
    }

    /// <summary>
    /// Creates a non-owning PTX runtime over an existing CUDA context and
    /// stream. Production kernels use this path so resident AiDotNet buffers,
    /// generated modules, events, and launches all share one ordering domain.
    /// </summary>
    internal DirectPtxRuntime(IntPtr borrowedContext, IntPtr borrowedStream)
        : this(borrowedContext, () => borrowedStream)
    {
    }

    /// <summary>Non-owning runtime whose launches go to <paramref name="currentStream"/>'s value at each launch.</summary>
    internal DirectPtxRuntime(IntPtr borrowedContext, Func<IntPtr> currentStream)
    {
        if (borrowedContext == IntPtr.Zero)
            throw new ArgumentException("A borrowed CUDA context cannot be null.", nameof(borrowedContext));

        _context = borrowedContext;
        _borrowedStream = currentStream ?? throw new ArgumentNullException(nameof(currentStream));
        _ownsContext = false;
        _ownsStream = false;

        using var _ = Enter();
        Check(CudaNativeBindings.cuCtxGetDevice(out int device), "cuCtxGetDevice");
        var name = new StringBuilder(256);
        Check(CuBlasNative.cuDeviceGetName(name, name.Capacity, device), "cuDeviceGetName");
        Check(CuBlasNative.cuDeviceGetAttribute(
            out int major, (int)CudaDeviceAttribute.ComputeCapabilityMajor, device),
            "cuDeviceGetAttribute(ComputeCapabilityMajor)");
        Check(CuBlasNative.cuDeviceGetAttribute(
            out int minor, (int)CudaDeviceAttribute.ComputeCapabilityMinor, device),
            "cuDeviceGetAttribute(ComputeCapabilityMinor)");
        Check(CuBlasNative.cuDeviceGetAttribute(
            out int maxThreadsPerMultiprocessor,
            (int)CudaDeviceAttribute.MaxThreadsPerMultiprocessor, device),
            "cuDeviceGetAttribute(MaxThreadsPerMultiprocessor)");
        int maxRegistersPerMultiprocessor = QueryRegisterCapacity(
            device, CudaDeviceAttribute.MaxRegistersPerMultiprocessor);
        int maxRegistersPerBlock = QueryRegisterCapacity(
            device, CudaDeviceAttribute.MaxRegistersPerBlock);

        DeviceOrdinal = device;
        DeviceName = name.ToString();
        ComputeCapabilityMajor = major;
        ComputeCapabilityMinor = minor;
        MaxThreadsPerMultiprocessor = maxThreadsPerMultiprocessor;
        MaxRegistersPerMultiprocessor = maxRegistersPerMultiprocessor;
        MaxRegistersPerBlock = maxRegistersPerBlock;
        ArchitectureFamily = DirectPtxArchitecture.Classify(major, minor);
        DeviceUuid = QueryDeviceUuid(device);
        DriverVersion = CudaNativeBindings.DriverVersion;
        Fingerprint = Helpers.Autotune.GpuDeviceFingerprint.FromCuda(
            DeviceName, DeviceUuid, major, minor, DriverVersion);
        // Byte-identical to the legacy fingerprint string, so existing on-disk
        // autotune caches keyed by DeviceFingerprint remain valid.
        DeviceFingerprint = Fingerprint.ToCacheToken();
    }

    /// <summary>
    /// Reads a device register-file capacity attribute, returning 0 when the driver
    /// cannot report it. Non-fatal by design: the register ceiling it feeds degrades
    /// to "unbounded" rather than failing kernel construction on an older driver.
    /// </summary>
    private static int QueryRegisterCapacity(int device, CudaDeviceAttribute attribute)
    {
        if (CuBlasNative.cuDeviceGetAttribute(out int value, (int)attribute, device)
                != CudaResult.Success)
            return 0;
        return value > 0 ? value : 0;
    }

    private static unsafe string QueryDeviceUuid(int device)
    {
        try
        {
            if (CudaNativeBindings.cuDeviceGetUuidV2(out CudaDeviceUuid uuid, device) != CudaResult.Success)
                return $"ordinal-{device}";
            byte[] bytes = new byte[16];
            for (int i = 0; i < bytes.Length; i++) bytes[i] = uuid.Bytes[i];
            return PtxCompat.ToHexString(bytes).ToLowerInvariant();
        }
        catch (EntryPointNotFoundException)
        {
            return $"ordinal-{device}";
        }
    }


    internal ContextScope Enter()
    {
        PtxCompat.ThrowIfDisposed(_disposed, this);
        return new ContextScope(_context);
    }

    // Per thread, like CudaBackend's capture depth: both captures are CU_STREAM_CAPTURE_MODE_THREAD_LOCAL.
    [ThreadStatic] private static int t_captureDepth;

    /// <summary>True while this thread has a Direct-PTX runtime stream capture open.</summary>
    internal static bool IsCapturingOnThisThread => t_captureDepth > 0;

    private long _hostTransfersDuringCapture;

    /// <summary>Host transfers and synchronous allocations this runtime was asked for while the thread was capturing
    /// (see <see cref="CudaBackend.HostTransfersDuringCapture"/>, which includes a backend's own runtime; for tests).</summary>
    internal long HostTransfersDuringCapture => System.Threading.Interlocked.Read(ref _hostTransfersDuringCapture);

    internal void CountHostTransferIfCapturing()
        => CudaBackend.CountHostTransferIfCapturing(ref _hostTransfersDuringCapture, ownCaptureActive: false);

    internal DirectPtxBuffer AllocateBytes(nuint bytes)
    {
        if (bytes == 0) throw new ArgumentOutOfRangeException(nameof(bytes));
        CountHostTransferIfCapturing();   // a synchronous cuMemAlloc
        using var _ = Enter();
        Check(CudaAccountedMemory.Alloc(out IntPtr pointer, checked((ulong)bytes)), "cuMemAlloc");
        return new DirectPtxBuffer(this, pointer, bytes);
    }

    internal DirectPtxModule LoadModule(string ptx, bool allowExperimentalJitFallback = false)
    {
        if (string.IsNullOrWhiteSpace(ptx)) throw new ArgumentException("PTX cannot be empty.", nameof(ptx));
        using var _ = Enter();
        DirectPtxCubinArtifact artifact;
        try
        {
            artifact = DirectPtxCubinArtifactCache.Resolve(this, ptx);
        }
        catch (EntryPointNotFoundException) when (allowExperimentalJitFallback)
        {
            return LoadJitModule(ptx);
        }
        IntPtr image = Marshal.AllocHGlobal(artifact.Image.Length);
        try
        {
            Marshal.Copy(artifact.Image, 0, image, artifact.Image.Length);
            Check(CudaNativeBindings.cuModuleLoadData(out IntPtr module, image),
                "cuModuleLoadData(compiled direct-PTX cubin)");
            return new DirectPtxModule(this, module, artifact);
        }
        finally
        {
            Marshal.FreeHGlobal(image);
        }
    }

    /// <summary>
    /// Compiles <paramref name="ptx"/> to the driver linker's cubin, passes the image through
    /// <paramref name="rewrite"/> (the own SASS backend's passes, #1442), and loads the result. The artifact keeps the
    /// rewritten image, so validation disassembles exactly what runs.
    /// </summary>
    internal DirectPtxModule LoadRewrittenModule(string ptx, Func<byte[], byte[]> rewrite, string rewriteLabel)
    {
        if (string.IsNullOrWhiteSpace(ptx)) throw new ArgumentException("PTX cannot be empty.", nameof(ptx));
        PtxCompat.ThrowIfNull(rewrite, nameof(rewrite));
        using var _ = Enter();
        var compiled = DirectPtxCubinArtifactCache.Resolve(this, ptx);
        // The rewrite is a caller's delegate: check what it returned before hashing and loading it, as every other
        // image path does. Without this, null faults inside the hash without naming the delegate, and an empty or
        // non-ELF array reaches cuModuleLoadData as an opaque driver status.
        byte[] image = rewrite(compiled.Image)
            ?? throw new InvalidDataException("The " + rewriteLabel + " rewrite of the direct-PTX cubin returned null.");
        DirectPtxCubinArtifactCache.ValidateCubin(image, rewriteLabel + " rewrite of " + compiled.SourceKey);
        // Not DriverLinkedCubin: an audit records the image kind, and this image is the rewrite's output, not the
        // linker's.
        var artifact = new DirectPtxCubinArtifact(image, compiled.SourceKey + "+" + rewriteLabel,
            DirectPtxCubinArtifactCache.ComputeImageSha256(image), DirectPtxModuleImageKind.RewrittenCubin, null,
            compiled.CompilerLog);
        IntPtr native = Marshal.AllocHGlobal(image.Length);
        try
        {
            Marshal.Copy(image, 0, native, image.Length);
            Check(CudaNativeBindings.cuModuleLoadData(out IntPtr module, native), "cuModuleLoadData(rewritten SASS cubin)");
            return new DirectPtxModule(this, module, artifact);
        }
        finally
        {
            Marshal.FreeHGlobal(native);
        }
    }

    /// <summary>
    /// Links <paramref name="ptx"/> with relocatable device <paramref name="objects"/> (NVRTC -rdc cubins) through the
    /// driver linker and loads the result: how a declared kernel that calls a math-library function gets its body.
    /// </summary>
    internal unsafe DirectPtxModule LoadLinkedModule(string ptx, IReadOnlyList<byte[]> objects)
    {
        if (string.IsNullOrWhiteSpace(ptx)) throw new ArgumentException("PTX cannot be empty.", nameof(ptx));
        if (objects is null) throw new ArgumentNullException(nameof(objects));
        using var _ = Enter();
        const int logBytes = 16 * 1024;
        IntPtr errorLog = Marshal.AllocHGlobal(logBytes);
        IntPtr infoLog = Marshal.AllocHGlobal(logBytes);
        IntPtr state = IntPtr.Zero;
        try
        {
            new Span<byte>((void*)errorLog, logBytes).Clear();
            new Span<byte>((void*)infoLog, logBytes).Clear();
            // Stack-allocated: the link state writes the log sizes back into values until cuLinkDestroy (see cuLinkCreate).
            // The sized initializers make the compiler reject an option added without its count.
            const int LinkOptionCount = 4;
            int* options = stackalloc int[LinkOptionCount] { 3, 4, 5, 6 };
            IntPtr* values = stackalloc IntPtr[LinkOptionCount] { infoLog, (IntPtr)logBytes, errorLog, (IntPtr)logBytes };
            Check(CudaNativeBindings.cuLinkCreate(LinkOptionCount, options, values, out state), "cuLinkCreate");
            void Add(int inputType, byte[] data, string name)
            {
                fixed (byte* bytes = data)
                {
                    CudaResult result = CudaNativeBindings.cuLinkAddData(state, inputType, (IntPtr)bytes, (UIntPtr)data.Length,
                        name, 0, IntPtr.Zero, IntPtr.Zero);
                    if (result != CudaResult.Success)
                        throw new InvalidOperationException("cuLinkAddData(" + name + ") failed with CUDA driver status " +
                            (int)result + " (" + result + ").\nLinker error log:\n" + (Marshal.PtrToStringAnsi(errorLog) ?? ""));
                }
            }
            const int InputCubin = 0, InputPtx = 1;
            Add(InputPtx, System.Text.Encoding.ASCII.GetBytes(ptx + "\0"), "declared_kernel.ptx");
            for (int i = 0; i < objects.Count; i++) Add(InputCubin, objects[i], "math_library_" + i + ".cubin");
            CudaResult linked = CudaNativeBindings.cuLinkComplete(state, out IntPtr cubin, out UIntPtr cubinBytes);
            if (linked != CudaResult.Success)
                throw new InvalidOperationException("cuLinkComplete failed with CUDA driver status " + (int)linked + " (" + linked +
                    ").\nLinker error log:\n" + (Marshal.PtrToStringAnsi(errorLog) ?? ""));
            // The image (cubinBytes long) belongs to the link state: load it before the state is destroyed.
            Check(CudaNativeBindings.cuModuleLoadData(out IntPtr module, cubin), "cuModuleLoadData(linked declared kernel)");
            return new DirectPtxModule(this, module, Marshal.PtrToStringAnsi(infoLog) ?? string.Empty) { AllowsLocalMemory = true };
        }
        finally
        {
            if (state != IntPtr.Zero) CudaNativeBindings.cuLinkDestroy(state);
            Marshal.FreeHGlobal(errorLog);
            Marshal.FreeHGlobal(infoLog);
        }
    }
    private unsafe DirectPtxModule LoadJitModule(string ptx)
    {
        ptx = DirectPtxPtxText.EnsureIsaCoversTarget(ptx);
        IntPtr text = Marshal.StringToHGlobalAnsi(ptx);
        const int logBytes = 16 * 1024;
        IntPtr errorLog = Marshal.AllocHGlobal(logBytes);
        IntPtr infoLog = Marshal.AllocHGlobal(logBytes);
        try
        {
            new Span<byte>((void*)errorLog, logBytes).Clear();
            new Span<byte>((void*)infoLog, logBytes).Clear();
            int[] options = [3, 4, 5, 6];
            IntPtr[] values = [infoLog, (IntPtr)logBytes, errorLog, (IntPtr)logBytes];
            CudaResult result = CudaNativeBindings.cuModuleLoadDataEx(
                out IntPtr module, text, (uint)options.Length, options, values);
            if (result != CudaResult.Success)
            {
                string error = Marshal.PtrToStringAnsi(errorLog) ?? string.Empty;
                string info = Marshal.PtrToStringAnsi(infoLog) ?? string.Empty;
                throw new InvalidOperationException(
                    $"Experimental cuModuleLoadDataEx(PTX) fallback failed with CUDA driver status " +
                    $"{(int)result} ({result}).\nJIT error log:\n{error}\nJIT info log:\n{info}");
            }
            return new DirectPtxModule(
                this, module, Marshal.PtrToStringAnsi(infoLog) ?? string.Empty);
        }
        finally
        {
            Marshal.FreeHGlobal(errorLog);
            Marshal.FreeHGlobal(infoLog);
            Marshal.FreeHGlobal(text);
        }
    }

    internal void Synchronize()
    {
        using var _ = Enter();
        Check(CudaNativeBindings.cuStreamSynchronize(_stream), "cuStreamSynchronize");
    }

    internal DirectPtxGraph CaptureGraph(Action launch)
    {
        PtxCompat.ThrowIfNull(launch, nameof(launch));
        if (_stream == IntPtr.Zero)
            throw new NotSupportedException(
                "CUDA graph capture requires an explicit non-default stream.");

        using var _ = Enter();
        // Same gate as CudaBackend's captures: a cuCtxSynchronize from another thread (SynchronizeContextOutsideCapture
        // in Upload/Download) while this capture is open would be rejected by the driver.
        var gate = CudaBackend.CaptureGateFor(_context);
        System.Threading.Monitor.Enter(gate);
        bool gateHeld = true;
        IntPtr graph = IntPtr.Zero;
        bool endCaptureCalled = false;
        try
        {
            Check(CudaNativeBindings.cuStreamBeginCapture(
                _stream, CudaNativeBindings.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                "cuStreamBeginCapture");
        }
        catch
        {
            System.Threading.Monitor.Exit(gate);
            throw;
        }
        try
        {
            t_captureDepth++;
            try { launch(); }
            finally { t_captureDepth--; }
            // EndCapture terminates the capture even when it reports an error. Mark
            // the attempt first so no failure below can issue a second EndCapture.
            endCaptureCalled = true;
            CudaResult endResult = CudaNativeBindings.cuStreamEndCapture(_stream, out graph);
            System.Threading.Monitor.Exit(gate);
            gateHeld = false;
            Check(endResult, "cuStreamEndCapture");
            Check(CudaNativeBindings.cuGraphInstantiate(
                out IntPtr graphExec, graph, 0), "cuGraphInstantiate");
            return new DirectPtxGraph(this, graphExec);
        }
        catch
        {
            if (!endCaptureCalled &&
                CudaNativeBindings.cuStreamEndCapture(_stream, out IntPtr aborted) ==
                    CudaResult.Success &&
                aborted != IntPtr.Zero)
                CudaNativeBindings.cuGraphDestroy(aborted);
            throw;
        }
        finally
        {
            if (gateHeld) System.Threading.Monitor.Exit(gate);
            if (graph != IntPtr.Zero) CudaNativeBindings.cuGraphDestroy(graph);
        }
    }

    internal void LaunchGraph(IntPtr graphExec)
    {
        using var _ = Enter();
        Check(CudaNativeBindings.cuGraphLaunch(graphExec, Stream), "cuGraphLaunch");
    }

    internal void DestroyGraph(IntPtr graphExec)
    {
        if (graphExec == IntPtr.Zero || _context == IntPtr.Zero) return;
        using var _ = Enter();
        CudaNativeBindings.cuGraphExecDestroy(graphExec);
    }

    internal float MeasureKernelMilliseconds(Action launch, int warmup, int iterations)
    {
        PtxCompat.ThrowIfNull(launch, nameof(launch));
        if (warmup < 0) throw new ArgumentOutOfRangeException(nameof(warmup));
        if (iterations <= 0) throw new ArgumentOutOfRangeException(nameof(iterations));

        for (int i = 0; i < warmup; i++) launch();
        Synchronize();

        using var _ = Enter();
        Check(CudaNativeBindings.cuEventCreate(out IntPtr start, CudaNativeBindings.CU_EVENT_DEFAULT), "cuEventCreate(start)");
        Check(CudaNativeBindings.cuEventCreate(out IntPtr stop, CudaNativeBindings.CU_EVENT_DEFAULT), "cuEventCreate(stop)");
        try
        {
            Check(CudaNativeBindings.cuEventRecord(start, _stream), "cuEventRecord(start)");
            for (int i = 0; i < iterations; i++) launch();
            Check(CudaNativeBindings.cuEventRecord(stop, _stream), "cuEventRecord(stop)");
            Check(CudaNativeBindings.cuEventSynchronize(stop), "cuEventSynchronize(stop)");
            Check(CudaNativeBindings.cuEventElapsedTime(out float elapsed, start, stop), "cuEventElapsedTime");
            return elapsed / iterations;
        }
        finally
        {
            CudaNativeBindings.cuEventDestroy(start);
            CudaNativeBindings.cuEventDestroy(stop);
        }
    }

    /// <summary>
    /// Returns a distribution of CUDA-event device times. Each sample is an
    /// average of a small back-to-back launch group, which keeps event-record
    /// overhead from dominating kernels in the 10-microsecond range while
    /// still exposing run-to-run p95/p99 variation.
    /// </summary>
    internal float[] MeasureKernelSamples(
        Action launch, int warmup, int samples, int launchesPerSample)
    {
        PtxCompat.ThrowIfNull(launch, nameof(launch));
        if (warmup < 0) throw new ArgumentOutOfRangeException(nameof(warmup));
        if (samples <= 0) throw new ArgumentOutOfRangeException(nameof(samples));
        if (launchesPerSample <= 0) throw new ArgumentOutOfRangeException(nameof(launchesPerSample));

        for (int i = 0; i < warmup; i++) launch();
        Synchronize();

        var starts = new IntPtr[samples];
        var stops = new IntPtr[samples];
        var result = new float[samples];
        using var _ = Enter();
        try
        {
            for (int i = 0; i < samples; i++)
            {
                Check(CudaNativeBindings.cuEventCreate(out starts[i], CudaNativeBindings.CU_EVENT_DEFAULT),
                    "cuEventCreate(sample start)");
                Check(CudaNativeBindings.cuEventCreate(out stops[i], CudaNativeBindings.CU_EVENT_DEFAULT),
                    "cuEventCreate(sample stop)");
            }

            for (int sample = 0; sample < samples; sample++)
            {
                Check(CudaNativeBindings.cuEventRecord(starts[sample], _stream), "cuEventRecord(sample start)");
                for (int launchIndex = 0; launchIndex < launchesPerSample; launchIndex++) launch();
                Check(CudaNativeBindings.cuEventRecord(stops[sample], _stream), "cuEventRecord(sample stop)");
            }

            Check(CudaNativeBindings.cuEventSynchronize(stops[^1]), "cuEventSynchronize(samples)");
            for (int sample = 0; sample < samples; sample++)
            {
                Check(CudaNativeBindings.cuEventElapsedTime(
                    out float elapsed, starts[sample], stops[sample]), "cuEventElapsedTime(sample)");
                result[sample] = elapsed / launchesPerSample;
            }
            return result;
        }
        finally
        {
            for (int i = 0; i < samples; i++)
            {
                if (starts[i] != IntPtr.Zero) CudaNativeBindings.cuEventDestroy(starts[i]);
                if (stops[i] != IntPtr.Zero) CudaNativeBindings.cuEventDestroy(stops[i]);
            }
        }
    }

    /// <summary>
    /// Measures a microkernel geometry from a captured multi-launch graph so
    /// host submission gaps cannot dominate the tuner. The returned values are
    /// per-kernel milliseconds, matching <see cref="MeasureKernelSamples"/>.
    /// </summary>
    internal float[] MeasureCapturedKernelSamples(
        Action launch, int warmup, int samples, int launchesPerSample)
    {
        PtxCompat.ThrowIfNull(launch, nameof(launch));
        if (warmup < 0) throw new ArgumentOutOfRangeException(nameof(warmup));
        if (samples <= 0) throw new ArgumentOutOfRangeException(nameof(samples));
        if (launchesPerSample <= 0) throw new ArgumentOutOfRangeException(nameof(launchesPerSample));

        using var _ = Enter();
        IntPtr graph = IntPtr.Zero;
        IntPtr graphExec = IntPtr.Zero;
        IntPtr start = IntPtr.Zero;
        IntPtr stop = IntPtr.Zero;
        bool captureActive = false;
        var gate = CudaBackend.CaptureGateFor(_context);   // see CaptureGraph
        bool gateHeld = false;
        try
        {
            Check(CudaNativeBindings.cuEventCreate(out start, CudaNativeBindings.CU_EVENT_DEFAULT),
                "cuEventCreate(tuner start)");
            Check(CudaNativeBindings.cuEventCreate(out stop, CudaNativeBindings.CU_EVENT_DEFAULT),
                "cuEventCreate(tuner stop)");
            System.Threading.Monitor.Enter(gate);
            gateHeld = true;
            Check(CudaNativeBindings.cuStreamBeginCapture(
                _stream, CudaNativeBindings.CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
                "cuStreamBeginCapture(tuner)");
            captureActive = true;
            Check(CudaNativeBindings.cuEventRecordWithFlags(
                start, _stream, CudaNativeBindings.CU_EVENT_RECORD_EXTERNAL),
                "cuEventRecordWithFlags(tuner start)");
            t_captureDepth++;
            try { for (int i = 0; i < launchesPerSample; i++) launch(); }
            finally { t_captureDepth--; }
            Check(CudaNativeBindings.cuEventRecordWithFlags(
                stop, _stream, CudaNativeBindings.CU_EVENT_RECORD_EXTERNAL),
                "cuEventRecordWithFlags(tuner stop)");
            CudaResult endResult = CudaNativeBindings.cuStreamEndCapture(_stream, out graph);
            captureActive = false;
            System.Threading.Monitor.Exit(gate);   // the timed launches below are not a capture
            gateHeld = false;
            Check(endResult, "cuStreamEndCapture(tuner)");
            if (graph == IntPtr.Zero)
                throw new InvalidOperationException("CUDA tuner capture returned a null graph.");
            Check(CudaNativeBindings.cuGraphInstantiate(out graphExec, graph, 0),
                "cuGraphInstantiate(tuner)");
            CudaNativeBindings.cuGraphDestroy(graph);
            graph = IntPtr.Zero;

            for (int i = 0; i < warmup; i++)
                Check(CudaNativeBindings.cuGraphLaunch(graphExec, _stream), "cuGraphLaunch(tuner warmup)");
            Synchronize();

            var result = new float[samples];
            for (int sample = 0; sample < samples; sample++)
            {
                Check(CudaNativeBindings.cuGraphLaunch(graphExec, _stream), "cuGraphLaunch(tuner sample)");
                Check(CudaNativeBindings.cuEventSynchronize(stop), "cuEventSynchronize(tuner stop)");
                Check(CudaNativeBindings.cuEventElapsedTime(out float elapsed, start, stop),
                    "cuEventElapsedTime(tuner)");
                result[sample] = elapsed / launchesPerSample;
            }
            return result;
        }
        finally
        {
            if (captureActive)
            {
                CudaNativeBindings.cuStreamEndCapture(_stream, out IntPtr aborted);
                if (aborted != IntPtr.Zero) CudaNativeBindings.cuGraphDestroy(aborted);
            }
            if (gateHeld) System.Threading.Monitor.Exit(gate);
            if (start != IntPtr.Zero) CudaNativeBindings.cuEventDestroy(start);
            if (stop != IntPtr.Zero) CudaNativeBindings.cuEventDestroy(stop);
            if (graphExec != IntPtr.Zero) CudaNativeBindings.cuGraphExecDestroy(graphExec);
            if (graph != IntPtr.Zero) CudaNativeBindings.cuGraphDestroy(graph);
        }
    }

    internal static void Check(CudaResult result, string operation)
    {
        if (result != CudaResult.Success)
            throw new InvalidOperationException($"{operation} failed with CUDA driver status {(int)result} ({result}).");
    }

    public void Dispose()
    {
        if (_disposed) return;
        if (_retainedPrimaryDevice >= 0 && _context != IntPtr.Zero)
        {
            // Executable graphs first: they launch kernels from the modules and read the buffers released after them.
            var leftovers = new List<IDisposable>(_live.Keys);
            leftovers.Sort((a, b) => (b is DirectPtxGraph).CompareTo(a is DirectPtxGraph));
            foreach (var resource in leftovers)
            {
                try
                {
                    resource.Dispose();
                }
                catch (InvalidOperationException ex)
                {
                    System.Diagnostics.Trace.TraceWarning(
                        $"DirectPtxRuntime: releasing an undisposed {resource.GetType().Name} failed: {ex.Message}");
                }
            }
            _live.Clear();
        }
        if (_ownsStream && _stream != IntPtr.Zero && _context != IntPtr.Zero)
        {
            using var _ = Enter();
            CudaNativeBindings.cuStreamDestroy(_stream);
        }
        if (_ownsContext && _context != IntPtr.Zero)
        {
            CuBlasNative.cuCtxDestroy(_context);
        }
        else if (_retainedPrimaryDevice >= 0 && _context != IntPtr.Zero)
        {
            CuBlasNative.cuDevicePrimaryCtxRelease(_retainedPrimaryDevice);
        }
        _context = IntPtr.Zero;
        _disposed = true;
    }

    internal readonly struct ContextScope : IDisposable
    {
        private readonly bool _pushed;
        private readonly bool _enteredNewContext;
        private readonly IntPtr _previousTrackedContext;
        private readonly int _previousTrackedDepth;

        internal ContextScope(IntPtr context)
        {
            _previousTrackedContext = s_scopedContext;
            _previousTrackedDepth = s_scopeDepth;
            if (s_scopedContext == context && s_scopeDepth > 0)
            {
                s_scopeDepth++;
                _pushed = false;
                _enteredNewContext = false;
                return;
            }

            Check(CudaNativeBindings.cuCtxGetCurrent(out IntPtr current), "cuCtxGetCurrent");
            if (current == context)
            {
                _pushed = false;
            }
            else
            {
                Check(CuBlasNative.cuCtxPushCurrent(context), "cuCtxPushCurrent");
                _pushed = true;
            }
            s_scopedContext = context;
            s_scopeDepth = 1;
            _enteredNewContext = true;
        }

        public void Dispose()
        {
            if (!_enteredNewContext)
            {
                s_scopeDepth--;
                return;
            }

            s_scopedContext = _previousTrackedContext;
            s_scopeDepth = _previousTrackedDepth;
            if (_pushed)
                Check(CuBlasNative.cuCtxPopCurrent(out _), "cuCtxPopCurrent");
        }
    }
}

internal sealed class DirectPtxGraph : IDisposable
{
    private readonly DirectPtxRuntime _runtime;
    private IntPtr _graphExec;

    internal DirectPtxGraph(DirectPtxRuntime runtime, IntPtr graphExec)
    {
        _runtime = runtime;
        _graphExec = graphExec;
        runtime.TrackResource(this);
    }

    internal void Launch()
    {
        if (_graphExec == IntPtr.Zero)
            throw new ObjectDisposedException(nameof(DirectPtxGraph));
        _runtime.LaunchGraph(_graphExec);
    }

    public void Dispose()
    {
        if (_graphExec == IntPtr.Zero) return;
        _runtime.DestroyGraph(_graphExec);
        _graphExec = IntPtr.Zero;
        _runtime.UntrackResource(this);
    }
}

internal sealed class DirectPtxBuffer : IDisposable
{
    private readonly DirectPtxRuntime _runtime;
    private IntPtr _pointer;

    internal IntPtr Pointer => _pointer;
    internal nuint ByteLength { get; }

    internal DirectPtxBuffer(DirectPtxRuntime runtime, IntPtr pointer, nuint byteLength)
    {
        _runtime = runtime;
        _pointer = pointer;
        ByteLength = byteLength;
        runtime.TrackResource(this);
    }

    internal unsafe void Upload<T>(ReadOnlySpan<T> source) where T : unmanaged
    {
        nuint bytes = checked((nuint)source.Length * (nuint)sizeof(T));
        if (bytes > ByteLength) throw new ArgumentException("Source is larger than the device buffer.", nameof(source));
        _runtime.CountHostTransferIfCapturing();
        using var _ = _runtime.Enter();
        // Do not let a host write race earlier work on this runtime's stream.
        // A stream-local barrier preserves ordering without stalling unrelated
        // streams or other contexts on the device.
        _runtime.Synchronize();
        // The copy and the null-stream synchronize below use the legacy default stream, which CUDA forbids while any
        // blocking stream of the same context is capturing. The primary context is shared with every backend and
        // standalone runtime on the device, so the whole transfer waits for an open capture to end.
        lock (CudaBackend.CaptureGateFor(_runtime.Context))
        fixed (T* pSource = source)
        {
            DirectPtxRuntime.Check(
                CudaNativeBindings.cuMemcpyHtoD(_pointer, (IntPtr)pSource, checked((ulong)bytes)),
                "cuMemcpyHtoD");
            // Standalone runtimes launch on a CU_STREAM_NON_BLOCKING stream.
            // A synchronous pageable-host copy is issued in the null-stream
            // ordering domain and therefore does not establish an edge to that
            // stream. Complete the transfer before the caller can enqueue a
            // kernel, or concurrent contexts can observe an incompletely staged
            // input and leave apparently random output blocks at zero.
            // Context-wide only on a standalone runtime's own context (see OwnsContext), and then through the capture gate;
            // on the shared primary context the null-stream synchronize below completes the copy without touching other
            // threads' streams.
            if (_runtime.OwnsContext)
                DirectPtxRuntime.Check(
                    CudaBackend.SynchronizeContextOutsideCapture(_runtime.Context), "cuCtxSynchronize(upload)");
            // The synchronous pageable-host copy stages through the default
            // stream. Complete that stream before a caller can enqueue new work
            // on the runtime's CU_STREAM_NON_BLOCKING stream.
            DirectPtxRuntime.Check(
                CudaNativeBindings.cuStreamSynchronize(IntPtr.Zero),
                "cuStreamSynchronize(upload staging)");
        }
    }

    internal unsafe void Download<T>(Span<T> destination) where T : unmanaged
    {
        nuint bytes = checked((nuint)destination.Length * (nuint)sizeof(T));
        if (bytes > ByteLength) throw new ArgumentException("Destination is larger than the device buffer.", nameof(destination));
        _runtime.CountHostTransferIfCapturing();
        using var _ = _runtime.Enter();
        // The null-stream DtoH copy does not wait for work in the runtime's
        // non-blocking stream. Make Download independently correct even when a
        // caller omits an explicit Synchronize before reading the result.
        // Context-wide only on a standalone runtime's own context (see OwnsContext), and then through the capture gate; the
        // runtime-stream synchronize below is the barrier that matters on the shared primary context.
        if (_runtime.OwnsContext)
            DirectPtxRuntime.Check(
                CudaBackend.SynchronizeContextOutsideCapture(_runtime.Context), "cuCtxSynchronize(download)");
        // Make Download independently correct when the caller omits an explicit
        // barrier, while waiting only for the stream that produces this buffer.
        _runtime.Synchronize();
        // A legacy default-stream copy, so it waits for an open capture on the shared context to end (see Upload).
        lock (CudaBackend.CaptureGateFor(_runtime.Context))
        fixed (T* pDestination = destination)
            DirectPtxRuntime.Check(
                CudaNativeBindings.cuMemcpyDtoH((IntPtr)pDestination, _pointer, checked((ulong)bytes)),
                "cuMemcpyDtoH");
    }

    public void Dispose()
    {
        if (_pointer == IntPtr.Zero) return;
        using var _ = _runtime.Enter();
        DirectPtxRuntime.Check(CudaAccountedMemory.Free(_pointer), "cuMemFree");
        _pointer = IntPtr.Zero;
        _runtime.UntrackResource(this);
    }
}

internal sealed class DirectPtxModule : IDisposable
{
    /// <summary>
    /// True for a module linked with the math library (LoadLinkedModule): its functions call library routines whose
    /// call stack and local arrays (precise sinf's argument reduction) are the hand-written kernels' own, so the
    /// direct-kernel zero-local-memory contract -- written for hand-written PTX -- does not apply to them.
    /// </summary>
    internal bool AllowsLocalMemory { get; init; }

    /// <summary>
    /// The ceiling on local bytes/thread while <see cref="AllowsLocalMemory"/> is set, in the spirit of a
    /// blueprint's MaxLocalBytesPerThread. The flag applies to the whole linked module, library routines and the
    /// emitted entry alike, so without a bound GetFunction would never reject a linked declared kernel and a
    /// spilling emitted body would run with no diagnostic. This is headroom for the library's call stack and
    /// argument-reduction arrays, not a measured ceiling: the rejection prints the observed value, and
    /// <see cref="LocalBytesObserved"/> carries it for the kernels that stay under the budget.
    /// </summary>
    internal int LocalMemoryBudgetBytes { get; init; } = 512;

    /// <summary>The largest local bytes/thread seen in this module, 0 when no function spilled.</summary>
    internal int LocalBytesObserved { get; private set; }

    private const uint DefaultDynamicSharedMemoryLimitBytes = 48 * 1024;
    private readonly DirectPtxRuntime _runtime;
    private readonly object _dynamicSharedMemoryLock = new();
    private readonly Dictionary<IntPtr, int> _dynamicSharedMemoryLimits = new();
    private readonly HashSet<IntPtr> _registeredFunctions = new();
    private IntPtr _module;
    internal string JitInfoLog { get; }
    internal DirectPtxModuleImageKind ImageKind { get; }
    internal string CubinSha256 { get; }
    internal string CubinSourceKey { get; }
    internal string? CubinPath { get; }

    internal DirectPtxModule(
        DirectPtxRuntime runtime, IntPtr module, DirectPtxCubinArtifact artifact)
    {
        _runtime = runtime;
        _module = module;
        JitInfoLog = artifact.CompilerLog;
        ImageKind = artifact.ImageKind;
        CubinSha256 = artifact.CubinSha256;
        CubinSourceKey = artifact.SourceKey;
        CubinPath = artifact.Path;
        runtime.TrackResource(this);
    }

    internal DirectPtxModule(
        DirectPtxRuntime runtime, IntPtr module, string experimentalJitInfoLog)
    {
        _runtime = runtime;
        _module = module;
        JitInfoLog = experimentalJitInfoLog;
        ImageKind = DirectPtxModuleImageKind.DriverJitPtx;
        CubinSha256 = string.Empty;
        CubinSourceKey = string.Empty;
        CubinPath = null;
        runtime.TrackResource(this);
    }

    internal IntPtr GetFunction(string name)
        => GetFunction(name, out _);

    internal IntPtr GetFunction(string name, out DirectPtxFunctionInfo info)
    {
        // Keep one lock order everywhere this module needs both locks:
        // module metadata -> runtime context. SetMaxDynamicSharedMemory already uses this
        // order; taking runtime -> metadata here would deadlock with it under concurrent
        // first-use dispatch.
        lock (_dynamicSharedMemoryLock)
        {
            PtxCompat.ThrowIfDisposed(_module == IntPtr.Zero, this);
            using var _ = _runtime.Enter();
            DirectPtxRuntime.Check(
                CudaNativeBindings.cuModuleGetFunction(out IntPtr function, _module, name),
                $"cuModuleGetFunction({name})");
            // Carry this device's register-file capacity alongside the per-function JIT
            // attributes so the resource budget can scale its register ceiling to the real
            // GPU instead of a hardcoded literal.
            info = DirectPtxFunctionInfo.Query(function) with
            {
                MaxRegistersPerMultiprocessor = _runtime.MaxRegistersPerMultiprocessor,
                MaxRegistersPerBlock = _runtime.MaxRegistersPerBlock
            };
            if (info.LocalBytesPerThread != 0 && !AllowsLocalMemory)
                throw new InvalidOperationException(
                    $"Direct PTX kernel '{name}' was rejected: CUDA JIT allocated " +
                    $"{info.LocalBytesPerThread} local bytes/thread (register spill or local stack). " +
                    "The direct-kernel contract requires zero local memory.");
            // Recorded for every function, not only the ones that exceed the budget: the rejection message prints
            // the offending figure, but calibrating the budget needs the largest value that was ACCEPTED.
            if (info.LocalBytesPerThread > LocalBytesObserved) LocalBytesObserved = info.LocalBytesPerThread;
            GpuKernelDiagnostics.RecordLocalBytesPerThread(info.LocalBytesPerThread);
            if (info.LocalBytesPerThread > LocalMemoryBudgetBytes)
                throw new InvalidOperationException(
                    $"Direct PTX kernel '{name}' was rejected: CUDA JIT allocated " +
                    $"{info.LocalBytesPerThread} local bytes/thread, over the {LocalMemoryBudgetBytes}-byte budget a " +
                    "module linked with the math library is allowed for the library's own call stack. The excess is a " +
                    "register spill in the kernel's own code, which the direct-kernel contract forbids.");
            if (_registeredFunctions.Add(function))
                GpuKernelDiagnostics.RegisterKernelName(function, name);
            return function;
        }
    }

    internal unsafe void Launch(
        IntPtr function,
        uint gridX, uint gridY, uint gridZ,
        uint blockX, uint blockY, uint blockZ,
        uint sharedMemoryBytes,
        void** arguments,
        IntPtr stream = default)
    {
        // CUDA requires a per-function opt-in above the portable 48 KiB default.
        // Keep this at the common launch boundary so an emitter cannot expose a
        // correct byte count while a caller accidentally omits the matching attribute.
        if (sharedMemoryBytes > DefaultDynamicSharedMemoryLimitBytes)
            SetMaxDynamicSharedMemory(function, checked((int)sharedMemoryBytes));

        using var _ = _runtime.Enter();
        LaunchCurrentContext(
            function, gridX, gridY, gridZ, blockX, blockY, blockZ,
            sharedMemoryBytes, arguments, stream);
    }

    /// <summary>
    /// Launches after the owning backend has established the CUDA context on
    /// the calling thread. Driver-only callers use <see cref="Launch"/>; this
    /// entry point lets validated resident dispatch avoid a second
    /// cuCtxGetCurrent call for every kernel submission.
    /// </summary>
    internal unsafe void LaunchCurrentContext(
        IntPtr function,
        uint gridX, uint gridY, uint gridZ,
        uint blockX, uint blockY, uint blockZ,
        uint sharedMemoryBytes,
        void** arguments,
        IntPtr stream = default)
    {
        PtxCompat.ThrowIfDisposed(_module == IntPtr.Zero, this);
        DirectPtxRuntime.Check(
            CudaNativeBindings.cuLaunchKernel(
                function,
                gridX, gridY, gridZ,
                blockX, blockY, blockZ,
                sharedMemoryBytes,
                // Zero: the runtime's stream (the backend's compute or capture stream); else the caller's stream.
                stream == IntPtr.Zero ? _runtime.Stream : stream,
                (IntPtr)arguments,
                IntPtr.Zero),
            "cuLaunchKernel(PTX)");
        // GPU-DISPATCH INSTRUMENTATION (see GpuLaunchProbe): this is the choke point of every direct-PTX kernel and
        // every declared program. Uncounted, an op served by one looked like a CPU fallback to the residency probe:
        // once #890's declared programs took over the norms and elementwise ops, eight tape-residency tests reported
        // "launched no GPU kernel" for work that ran on the device.
        GpuLaunchProbe.OnLaunch();
    }

    internal void SetMaxDynamicSharedMemory(IntPtr function, int bytes)
    {
        if (bytes < 0) throw new ArgumentOutOfRangeException(nameof(bytes));
        lock (_dynamicSharedMemoryLock)
        {
            if (_dynamicSharedMemoryLimits.TryGetValue(function, out int configured) &&
                configured >= bytes)
                return;

            using var _ = _runtime.Enter();
            DirectPtxRuntime.Check(
                CudaNativeBindings.cuFuncSetAttribute(
                    function, CudaFunctionAttribute.MaxDynamicSharedSizeBytes, bytes),
                "cuFuncSetAttribute(MaxDynamicSharedSizeBytes)");
            _dynamicSharedMemoryLimits[function] = bytes;
        }
    }

    internal int GetActiveBlocksPerMultiprocessor(
        IntPtr function,
        int blockThreads,
        nuint dynamicSharedBytes = 0)
    {
        using var _ = _runtime.Enter();
        DirectPtxRuntime.Check(
            CudaNativeBindings.cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
                out int blocks, function, blockThreads, checked((nint)dynamicSharedBytes), 0),
            "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags");
        return blocks;
    }

    public void Dispose()
    {
        lock (_dynamicSharedMemoryLock)
        {
            if (_module == IntPtr.Zero) return;
            using var _ = _runtime.Enter();
            // Remove diagnostics before unload: CUDA may reuse an invalidated function-handle
            // address for a newly loaded module in another context, and unregistering afterward
            // could erase that successor's correct name.
            foreach (IntPtr function in _registeredFunctions)
                GpuKernelDiagnostics.UnregisterKernelName(function);
            _registeredFunctions.Clear();
            DirectPtxRuntime.Check(CudaNativeBindings.cuModuleUnload(_module), "cuModuleUnload");
            _module = IntPtr.Zero;
            _runtime.UntrackResource(this);
        }
    }
}

internal readonly record struct DirectPtxFunctionInfo(
    int MaxThreadsPerBlock,
    int StaticSharedBytes,
    int ConstBytes,
    int LocalBytesPerThread,
    int RegistersPerThread,
    int PtxVersion,
    int BinaryVersion,
    // Device register-file capacity carried alongside the per-function JIT
    // attributes so the resource budget can derive an occupancy-scaled register
    // ceiling for this exact GPU. Populated by DirectPtxModule.GetFunction from
    // the runtime; 0 when the driver cannot report it. Defaulted so every
    // existing construction site stays valid.
    int MaxRegistersPerMultiprocessor = 0,
    int MaxRegistersPerBlock = 0)
{
    internal static DirectPtxFunctionInfo Query(IntPtr function)
    {
        static int Get(IntPtr f, CudaFunctionAttribute attribute)
        {
            DirectPtxRuntime.Check(
                CudaNativeBindings.cuFuncGetAttribute(out int value, attribute, f),
                $"cuFuncGetAttribute({attribute})");
            return value;
        }

        return new DirectPtxFunctionInfo(
            Get(function, CudaFunctionAttribute.MaxThreadsPerBlock),
            Get(function, CudaFunctionAttribute.SharedSizeBytes),
            Get(function, CudaFunctionAttribute.ConstSizeBytes),
            Get(function, CudaFunctionAttribute.LocalSizeBytes),
            Get(function, CudaFunctionAttribute.NumRegisters),
            Get(function, CudaFunctionAttribute.PtxVersion),
            Get(function, CudaFunctionAttribute.BinaryVersion));
    }
}
