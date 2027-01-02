// Copyright (c) CrowdTrainer LLC. All rights reserved.
// HIP backend for AMD GPU with real MFMA (Matrix Fused Multiply-Add) support.
// Target: 25,000+ GFLOPS on MI200, 15,000+ GFLOPS on RX 7900.

using AiDotNet.Tensors.Helpers;
using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;
using AiDotNet.Tensors.Engines.Compilation.Codegen;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;
using AiDotNet.Tensors.Engines.DirectGpu.Sparsity;
using AiDotNet.Tensors.Engines.Gpu;
using FusedActivationType = AiDotNet.Tensors.Engines.FusedActivationType;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

/// <summary>
/// HIP backend for AMD GPUs with real MFMA (Matrix Core) acceleration.
/// Automatically selects the optimal kernel based on GPU architecture:
/// - CDNA (MI100/200/300): Full MFMA with wave64
/// - RDNA3 (RX 7000): WMMA with wave32
/// - RDNA2 (RX 6000): Optimized scalar with wave32
/// </summary>
/// <remarks>
/// <para><b>Performance Targets:</b></para>
/// <list type="bullet">
/// <item>MI200: 25,000+ GFLOPS (full MFMA)</item>
/// <item>MI100: 20,000+ GFLOPS (MFMA)</item>
/// <item>RX 7900 XTX: 15,000+ GFLOPS (WMMA)</item>
/// <item>RX 6800 XT: 8,000+ GFLOPS (optimized scalar)</item>
/// </list>
/// </remarks>
public sealed partial class HipBackend : IAsyncGpuBackend, IFusedAdvancedKernels, ICompressedMomentGpuOptimizerBackend, IAdam8BitWeightDecayBackend, IPixelShuffleBackend, INativeGpuCodegenExecutor, IFusedRowKernelBackend, IDevicePredicatedMaskBackend, IBiasActivationBackend, IDeviceMemoryAccounted
{
    /// <summary>
    /// HIP has no cuDNN-equivalent half/bfloat16 conv path yet — returns
    /// null so IDirectGpuBackend's mixed-precision discovery surface
    /// (Issue #337) correctly reports the capability as absent.
    /// </summary>

    private IntPtr _stream;
    private HipStream? _defaultStream;
    private IntPtr _mfmaModule;
    private IntPtr _gemmPortableModule;
    private IntPtr _mfmaGemmF32;
    private IntPtr _mfmaGemmF16;
    private IntPtr _scalarGemmF32;
    private IntPtr _rdnaGemmWave32;
    private readonly Dictionary<string, IntPtr> _kernelCache;

    /// <summary>
    /// Whether a compiled module registered this kernel name (KernelLookupIntegrityTests). The CLBlast GEMM modules compile on first use rather than at
    /// startup, so a name of theirs is built before it is judged; an unbuildable one is reported missing like any other.
    /// </summary>
    internal bool HasCompiledKernel(string name) =>
        _kernelCache.ContainsKey(name) ||
        (HipClBlastGemmKernels.IsLazyKernel(name) && EnsureClBlastIndirectGemm() && _kernelCache.ContainsKey(name));
    private readonly List<HipKernelCompilationException> _kernelCompilationFailures = new();
    private AmdGpuArchitecture _architecture;
    private string _architectureTarget = string.Empty;
    private bool _disposed;
    // A caching allocator bounded by bytes (a quarter of device memory, set once the device is known), not by a count
    // per size: see the OpenCL backend, where four per size sent every extra buffer of a training step back to the
    // driver. An allocation that runs out of memory drains the pool and retries (HipMallocReclaiming).
    private const int MaxPooledBufferElements = int.MaxValue;
    private const int MaxPooledBuffersPerSize = 4096;
    private const int PooledMemoryDivisor = 4;
    private readonly GpuBufferPool<HipGpuBuffer> _bufferPool =
        new GpuBufferPool<HipGpuBuffer>(MaxPooledBuffersPerSize, MaxPooledBufferElements);
    private readonly HipPinnedBufferPool _pinnedPool = new();
    private HipDeviceProperties _deviceProps;
    private bool _supportsCooperativeLaunch;

    // Additional kernel modules
    private IntPtr _activationModule;
    private IntPtr _neuralNetModule;
    private IntPtr _categoricalModule;
    private IntPtr _convolutionModule;
    private IntPtr _fusedConvolutionModule;
    private IntPtr _poolingModule;
    private IntPtr _normalizationModule;
    private IntPtr _fusedModule;
    private IntPtr _quantGemmModule; // P0: weight-only fused dequant-GEMM (int8/int4/fp8)
    private IntPtr _pagedAttnModule; // P1: paged-attention decode
    private IntPtr _flashDecodeModule; // P2: fused decode attention (FlashDecoding)
    private IntPtr _attentionModule;
    private IntPtr _fftModule;
    private IntPtr _spectralPerfModule;
    private IntPtr _missingLookupModule;
    private IntPtr _integerModule;
    private IntPtr _octonionModule;
    private IntPtr _sparseModule;
    private IntPtr _locallyConnectedModule;
    private IntPtr _deformableConvModule;
    private IntPtr _optimizerModule;
    private IntPtr _specializedModule;
    private IntPtr _fp16Module;
    private IntPtr _spatialTransformerModule;
    private IntPtr _lstmModule;
    private IntPtr _gruModule;
    private IntPtr _capsuleModule;
    private IntPtr _snnModule;
    private IntPtr _dotProductModule;
    private IntPtr _reductionModule2;
    private IntPtr _broadcastModule;
    private IntPtr _gatedModule;
    private IntPtr _shapeModule;
    private IntPtr _lossModule;
    private IntPtr _softmaxVarModule;
    private IntPtr _fusedLinearModule;
    private IntPtr _fusedAdvancedModule;
    // Fused recurrence kernels (#1464): GLA / xLSTM / GatedDeltaNet / RgLRU /
    // RWKV-4 WKV / Mamba / Mamba-2 SSD / fused-linear-cross-entropy scans.
    private IntPtr _glaModule;
    private IntPtr _xlstmModule;
    private IntPtr _gatedDeltaNetModule;
    private IntPtr _rgLruModule;
    private IntPtr _rwkv4Module;
    private IntPtr _mambaModule;
    private IntPtr _mamba2Module;
    private IntPtr _fusedCeModule;
    // True iff the fused-advanced kernel module compiled and registered
    // successfully on this device. Public surface methods gate on this so a
    // partial / failed compile surfaces a clear NotSupportedException at the
    // call site instead of an opaque "kernel not found" deep in dispatch.
    private bool _fusedAdvancedKernelsAvailable;
    private IntPtr _iouModule;
    private IntPtr _complexModule;
    private IntPtr _parity210Module;
    private IntPtr _linalgModule;
    private IntPtr _detectionModule;
    private IntPtr _geometryModule;
    private IntPtr _roiModule;
    private IntPtr _audioModule;
    private IntPtr _hipblasHandle;
    private bool _hipblasAvailable;
    // 0 = not tried, 1 = loading, 2 = settled. An int rather than a lock object: tests build capability-only backends
    // with GetUninitializedObject, where field initializers never run.
    private int _hipblasInitState;

    private const int DefaultBlockSize = 256;
    private const int MaxRnnBlockSize = 1024;

    private bool _isAvailable;

    /// <summary>
    /// Whether this backend can serve work. FALSE ONCE DISPOSED, which is load-bearing:
    /// DirectGpuBackendFactory caches one backend per process and hands the cached instance back
    /// while it reports available. Dispose() clears the kernel cache, so a disposed-but-still-cached
    /// backend answers every later kernel lookup with KeyNotFoundException ("add_vectors") on a
    /// completely unrelated caller. Reporting unavailable makes the factory build a fresh backend
    /// instead. VulkanBackend and MetalBackend already did this; these three did not.
    /// </summary>
    public bool IsAvailable
    {
        get => _isAvailable && !_disposed;
        private set => _isAvailable = value;
    }
    /// <summary>Gets the outcome of this backend's initialization attempt.</summary>
    public GpuBackendInitializationState InitializationState { get; private set; }

    /// <summary>Gets the typed failure captured when <see cref="InitializationState"/> is failed.</summary>
    public Exception? InitializationException { get; private set; }

    /// <summary>Gets typed diagnostics for optional HIP kernel modules that could not be compiled.</summary>
    public IReadOnlyList<HipKernelCompilationException> KernelCompilationFailures => _kernelCompilationFailures;

    public string BackendName => $"HIP ({GetKernelTypeName()})";
    public TensorDevice DeviceType => TensorDevice.HIP;
    public string DeviceName { get; }

    private string GetKernelTypeName()
    {
        return _architecture switch
        {
            AmdGpuArchitecture.MI100 or AmdGpuArchitecture.MI200 or AmdGpuArchitecture.MI300
                or AmdGpuArchitecture.MI350 => "MFMA",
            AmdGpuArchitecture.RDNA4 => "RDNA4",
            AmdGpuArchitecture.RDNA3 => "RDNA3",
            AmdGpuArchitecture.RDNA2 => "RDNA2",
            AmdGpuArchitecture.RDNA => "RDNA",
            _ => "Scalar"
        };
    }
    public string DeviceVendor => "AMD";
    public int ComputeUnits { get; }
    public long GlobalMemoryBytes { get; }
    public long LocalMemoryBytes { get; }
    /// <summary>
    /// HIP / ROCm exposes no formal per-allocation cap — same story as CUDA.
    /// We use total VRAM as the upper bound and let the chunker handle
    /// hipErrorOutOfMemory on a per-call basis. Issue #285.
    /// </summary>
    public long MaxBufferAllocBytes { get; }
    public double TheoreticalGflops { get; }

    private void ReturnBufferToPool(HipGpuBuffer buffer)
    {
        if (_disposed)
        {
            buffer.Release();
            return;
        }

        _bufferPool.Return(buffer);
    }

    /// <summary>
    /// Gets the detected AMD GPU architecture.
    /// </summary>
    public AmdGpuArchitecture Architecture => _architecture;

    /// <summary>
    /// Gets whether HIP is available on this system.
    /// </summary>
    public static bool IsHipAvailable => HipNativeBindings.IsAvailable;

    /// <summary>
    /// Enables or disables diagnostic logging for HIP operations.
    /// </summary>
    public static bool EnableDiagnostics
    {
        get => HipNativeBindings.EnableDiagnostics;
        set => HipNativeBindings.EnableDiagnostics = value;
    }

    /// <summary>
    /// Gets whether elementwise operations are GPU-accelerated.
    /// Returns true for HipBackend as all elementwise operations use GPU kernels.
    /// </summary>
    public bool SupportsElementwiseGpu => true;

    #region IAsyncGpuBackend Properties

    /// <inheritdoc/>
    public bool SupportsMultiStream => true;

    /// <inheritdoc/>
    public bool SupportsEvents => true;

    /// <inheritdoc/>
    public bool SupportsAsyncTransfer => true;

    /// <inheritdoc/>
    public bool SupportsGraphCapture => false; // HIP graph capture is more limited

    /// <inheritdoc/>
    public int MaxConcurrentStreams => 16;

    /// <inheritdoc/>
    public IGpuStream DefaultStream
    {
        get
        {
            if (_defaultStream == null && IsAvailable)
            {
                var newStream = new HipStream(this, _stream, GpuStreamType.Default, true);
                System.Threading.Interlocked.CompareExchange(ref _defaultStream, newStream, null);
                // If another thread won the race, dispose our unused stream
                if (_defaultStream != newStream)
                {
                    newStream.Dispose();
                }
            }
            return _defaultStream ?? throw new GpuCapabilityUnavailableException("Backend not available");
        }
    }

    #endregion

    public HipBackend() : this(0)
    {
    }

    // The device this backend runs on; IThreadContextBackend binds it to each thread that issues work.
    private readonly int _hipDeviceIndex;

    // This device's memory counters (GpuMemoryStats): every owning buffer charges them.
    private readonly DeviceMemoryAccount _memoryAccount;
    DeviceMemoryAccount IDeviceMemoryAccounted.MemoryAccount => _memoryAccount;

    // A backend collected without Dispose: its modules, hipBLAS handle, stream and pinned host blocks were never released
    // (there was no finalizer), so every abandoned backend kept them for the life of the process. It is queued for
    // DrainPendingAbandonedBackends, which runs on an ordinary thread (the next allocation, after that allocation's
    // buffer frees, or the next HipBackend constructor) and never concurrently with a release of one of its own buffers
    // - the pattern the OpenCL backend's context and CudaBackend.DrainPendingAbandonedBackends follow. The deferred
    // teardown binds this backend's device and restores the draining thread's device (TryDisposeAbandoned).
    ~HipBackend()
    {
        if (_disposed || !IsAvailable || DeviceMemoryReclaim.ProcessExiting || RuntimeShutdown.IsTearingDown) return;
        PendingAbandonedBackends.Enqueue(this);
    }

    // Every module this backend loaded and has not unloaded: unloads claim theirs (UnloadModule), and Dispose unloads
    // the rest, so a module no field kept (replaced, or built lazily without its own unload) is not left loaded.
    private readonly System.Collections.Concurrent.ConcurrentDictionary<IntPtr, byte> _loadedModules = new();

    private HipError UnloadModule(IntPtr module)
    {
        if (module == IntPtr.Zero) return HipError.Success;
        _loadedModules.TryRemove(module, out _);
        return HipNativeBindings.hipModuleUnload(module);
    }

    private void UnloadRemainingModules()
    {
        foreach (var module in _loadedModules.Keys)
            if (_loadedModules.TryRemove(module, out _))
                HipNativeBindings.hipModuleUnload(module);
    }

    public HipBackend(int deviceIndex)
    {
        // Backends collected without Dispose release their resources before this one takes more.
        if (!HipGpuBuffer.PendingFrees.IsEmpty) HipGpuBuffer.PendingFrees.Drain();
        DrainPendingAbandonedBackends();
        _memoryAccount = DeviceMemoryAccount.For("hip", deviceIndex);
        _kernelCache = new Dictionary<string, IntPtr>();
        DeviceName = "None";
        InitializationState = GpuBackendInitializationState.Unavailable;

        if (!HipNativeBindings.IsAvailable)
        {
            IsAvailable = false;
            return;
        }

        try
        {
            // Initialize HIP and get device info
            _hipDeviceIndex = deviceIndex;
            var result = HipNativeBindings.hipSetDevice(deviceIndex);
            if (result != HipError.Success)
            {
                RecordInitializationFailure(new HipException(
                    "hipSetDevice failed during HIP backend initialization.", result));
                return;
            }

            // Get device properties
            _deviceProps = new HipDeviceProperties();
            result = HipNativeBindings.hipGetDeviceProperties(ref _deviceProps, deviceIndex);
            if (result != HipError.Success)
            {
                RecordInitializationFailure(new HipException(
                    "hipGetDeviceProperties failed during HIP backend initialization.", result));
                return;
            }

            DeviceName = _deviceProps.Name?.Trim() ?? "Unknown AMD GPU";
            ComputeUnits = _deviceProps.MultiProcessorCount;
            GlobalMemoryBytes = (long)(ulong)_deviceProps.TotalGlobalMem;
            _memoryAccount.DeviceTotalBytes = GlobalMemoryBytes;   // what a GpuMemoryBudget fraction is of
            _bufferPool.MaxPooledElements = GlobalMemoryBytes / PooledMemoryDivisor / sizeof(float);
            LocalMemoryBytes = (long)(ulong)_deviceProps.SharedMemPerBlock;
            // Issue #285: same approach as CUDA — total VRAM as conservative
            // upper bound. The guard only catches requests > total VRAM;
            // mid-size allocations that fail due to fragmentation surface
            // as a generic HIP error via CheckError, NOT as
            // GpuBufferTooLargeException. Translating hipErrorOutOfMemory
            // into the typed exception is tracked as follow-up work.
            MaxBufferAllocBytes = (long)(ulong)_deviceProps.TotalGlobalMem;

            // The exact target matters: a module compiled for even a nearby gfx family can compile
            // successfully and then fail to load with ErrorNoBinaryForGpu. Keep the coarse enum only
            // for dispatch selection and use the runtime-reported target for hipRTC.
            if (!TryParseArchitectureTarget(_deviceProps.GcnArchName, out _architectureTarget, out _architecture))
            {
                RecordInitializationFailure(new InvalidOperationException(
                    "HIP returned an invalid or empty gcnArchName for the selected device."));
                return;
            }

            // Check cooperative launch support
            _supportsCooperativeLaunch = _deviceProps.CooperativeLaunch != 0;

            // Create compute stream
            result = HipNativeBindings.hipStreamCreate(ref _stream);
            if (result != HipError.Success)
            {
                RecordInitializationFailure(new HipException(
                    "hipStreamCreate failed during HIP backend initialization.", result));
                return;
            }

            // hipBLAS loads on the first call that wants it (HipBlasReady), not here: rocBLAS's Tensile libraries cost
            // startup time and memory that a process whose GEMMs never reach the vendor path should not pay (#1266).

            // Compile MFMA kernels
            CompileKernels();

            // Verify at least one GEMM kernel compiled successfully
            bool hasGemmKernel = _kernelCache.ContainsKey("scalar_gemm_f32") ||
                                 _kernelCache.ContainsKey("mfma_gemm_f32") ||
                                 _kernelCache.ContainsKey("rdna_gemm_wave32");

            if (!hasGemmKernel)
            {
                Console.WriteLine("[HipBackend] No GEMM kernels compiled - backend not available");
                RecordInitializationFailure(new InvalidOperationException(
                    "HIP backend initialization produced no usable GEMM kernel."));
                return;
            }

            IsAvailable = true;
            InitializationState = GpuBackendInitializationState.Succeeded;
        }
        catch (Exception ex)
        {
            RecordInitializationFailure(ex);
        }
    }

    private void RecordInitializationFailure(Exception exception)
    {
        InitializationState = GpuBackendInitializationState.Failed;
        InitializationException = exception;
        IsAvailable = false;
        System.Diagnostics.Debug.WriteLine($"HipBackend initialization failed: {exception.Message}");

        try
        {
            Dispose();
        }
        catch (Exception cleanupException)
        {
            InitializationException = new AggregateException(
                "HIP backend initialization and cleanup both failed.", exception, cleanupException);
        }
    }

    internal static bool TryParseArchitectureTarget(
        string? gcnArchName,
        out string target,
        out AmdGpuArchitecture architecture)
    {
        target = string.Empty;
        architecture = AmdGpuArchitecture.Unknown;
        if (gcnArchName is null || gcnArchName.Trim().Length == 0)
        {
            return false;
        }

        string reportedTarget = gcnArchName.Trim();
        int featureSeparator = reportedTarget.IndexOf(':');
        target = (featureSeparator >= 0 ? reportedTarget.Substring(0, featureSeparator) : reportedTarget)
            .ToLowerInvariant();

        if (target.Length < 4 || !target.StartsWith("gfx", StringComparison.Ordinal))
        {
            target = string.Empty;
            return false;
        }

        for (int i = 3; i < target.Length; i++)
        {
            char c = target[i];
            bool isAsciiDigit = c >= '0' && c <= '9';
            bool isAsciiLetter = c >= 'a' && c <= 'z';
            if (!isAsciiDigit && !isAsciiLetter)
            {
                target = string.Empty;
                return false;
            }
        }

        architecture = target switch
        {
            "gfx950" => AmdGpuArchitecture.MI350,
            "gfx940" or "gfx941" or "gfx942" => AmdGpuArchitecture.MI300,
            "gfx90a" => AmdGpuArchitecture.MI200,
            "gfx908" => AmdGpuArchitecture.MI100,
            "gfx1200" or "gfx1201" => AmdGpuArchitecture.RDNA4,
            "gfx1100" or "gfx1101" or "gfx1102" or "gfx1103" or "gfx1150" or "gfx1151" => AmdGpuArchitecture.RDNA3,
            "gfx1030" or "gfx1031" or "gfx1032" => AmdGpuArchitecture.RDNA2,
            "gfx1010" or "gfx1011" or "gfx1012" => AmdGpuArchitecture.RDNA,
            _ => AmdGpuArchitecture.GCN
        };
        return true;
    }

    /// <summary>Whether the vendor BLAS is usable, loading it on the first ask.</summary>
    private bool HipBlasReady
    {
        get
        {
            if (Volatile.Read(ref _hipblasInitState) != 2) SettleHipBlas(load: true);
            return _hipblasAvailable && _hipblasHandle != IntPtr.Zero;
        }
    }

    /// <summary>Whether this backend has tried to load hipBLAS yet (lets tests prove the load is lazy).</summary>
    internal bool HipBlasInitializationAttempted => Volatile.Read(ref _hipblasInitState) != 0;

    /// <summary>
    /// Moves hipBLAS to settled exactly once: the first caller loads it (or, from Dispose, rules it out) and any caller
    /// that arrives while it loads waits for the result.
    /// </summary>
    private void SettleHipBlas(bool load)
    {
        if (Interlocked.CompareExchange(ref _hipblasInitState, 1, 0) == 0)
        {
            try
            {
                if (load && IsAvailable && !_disposed) TryInitializeHipBlas();
            }
            finally
            {
                Volatile.Write(ref _hipblasInitState, 2);
            }
            return;
        }
        var spin = new SpinWait();
        while (Volatile.Read(ref _hipblasInitState) != 2) spin.SpinOnce();
    }

    /// <summary>Creates the hipBLAS handle on this backend's stream, leaving hipBLAS unavailable on any failure.</summary>
    private void TryInitializeHipBlas()
    {
        // rocBLAS aborts the process (rather than returning a status) when its Tensile package has
        // no code object for the selected GPU. Preflight the installed architecture data so an
        // unsupported vendor path safely uses the direct HIP-kernel fallback instead.
        if (!HipBlasNative.TryConfigureForArchitecture(_architectureTarget))
        {
            return;
        }

        if (!HipBlasNative.IsAvailable)
        {
            return;
        }

        try
        {
            var status = HipBlasNative.hipblasCreate(ref _hipblasHandle); // lgtm[cs/call-to-unmanaged-code] HIP BLAS uses native bindings.
            if (status != HipBlasNative.HipBlasStatus.Success)
            {
                _hipblasHandle = IntPtr.Zero;
                return;
            }

            status = HipBlasNative.hipblasSetStream(_hipblasHandle, _stream); // lgtm[cs/call-to-unmanaged-code] HIP BLAS uses native bindings.
            if (status != HipBlasNative.HipBlasStatus.Success)
            {
                HipBlasNative.hipblasDestroy(_hipblasHandle); // lgtm[cs/call-to-unmanaged-code] HIP BLAS uses native bindings.
                _hipblasHandle = IntPtr.Zero;
                return;
            }

            _hipblasAvailable = true;
        }
        catch (DllNotFoundException)
        {
            _hipblasHandle = IntPtr.Zero;
            _hipblasAvailable = false;
        }
        catch (EntryPointNotFoundException)
        {
            _hipblasHandle = IntPtr.Zero;
            _hipblasAvailable = false;
        }
        catch (BadImageFormatException)
        {
            _hipblasHandle = IntPtr.Zero;
            _hipblasAvailable = false;
        }
        catch (SEHException)
        {
            _hipblasHandle = IntPtr.Zero;
            _hipblasAvailable = false;
        }
    }

    private static bool ShouldUseVendorGemm(int m, int n, int k)
    {
        GpuGemmImplementation mode = GpuGemmOptions.Implementation;
        if (mode == GpuGemmImplementation.BuiltIn)
        {
            return false;
        }

        if (mode == GpuGemmImplementation.Vendor)
        {
            return true;
        }

        if (m <= 0 || n <= 0 || k <= 0)
        {
            return false;
        }

        ulong work = (ulong)m * (ulong)n * (ulong)k;
        ulong threshold = (ulong)GpuGemmOptions.VendorGemmThreshold;
        return work >= threshold;
    }

    private void CompileKernels()
    {
        string compileFlags = HipMfmaKernel.GetCompileFlags(_architectureTarget);

        Console.WriteLine($"[HipBackend] Compiling kernels for {_architecture} with flags: {compileFlags}");

        try
        {
            // The portable GEMM kernels compile on every AMD target. The MFMA kernels are a separate module so a
            // failure there (an intrinsic a compiler or target lacks) leaves the backend running on the portable ones.
            HipKernelCompilationException? gemmCompilationFailure = CompileKernelModule(
                HipMfmaKernel.GetPortableSource(), "gemm_portable", ref _gemmPortableModule,
                HipMfmaKernel.GetPortableKernelNames());
            if (HipMfmaKernel.SupportsMfma(_architecture))
            {
                HipKernelCompilationException? mfmaFailure = CompileKernelModule(
                    HipMfmaKernel.GetMfmaSource(), "mfma_gemm", ref _mfmaModule, HipMfmaKernel.GetMfmaKernelNames());
                if (mfmaFailure is not null)
                {
                    // CompileKernelModule already recorded the failure (KernelCompilationFailures); this only notes
                    // the fallback, through the same Debug trace the other optional modules use.
                    System.Diagnostics.Debug.WriteLine(
                        $"[HipBackend] MFMA GEMM module failed to compile; using portable GEMM: {mfmaFailure.Message}");
                }
            }

            bool hasRequiredGemmKernel = _kernelCache.ContainsKey("scalar_gemm_f32") ||
                                         _kernelCache.ContainsKey("mfma_gemm_f32") ||
                                         _kernelCache.ContainsKey("rdna_gemm_wave32");
            if (!hasRequiredGemmKernel)
            {
                throw gemmCompilationFailure ?? new HipKernelCompilationException(
                    "gemm_portable",
                    HipKernelCompilationStage.FunctionLookup,
                    "The HIP GEMM module did not expose a usable FP32 kernel.");
            }

            // Store GEMM kernel handles for quick lookup
            if (_kernelCache.TryGetValue("mfma_gemm_f32", out var mfmaF32))
                _mfmaGemmF32 = mfmaF32;
            if (_kernelCache.TryGetValue("mfma_gemm_f16", out var mfmaF16))
                _mfmaGemmF16 = mfmaF16;
            if (_kernelCache.TryGetValue("scalar_gemm_f32", out var scalarF32))
                _scalarGemmF32 = scalarF32;
            if (_kernelCache.TryGetValue("rdna_gemm_wave32", out var rdnaWave32))
                _rdnaGemmWave32 = rdnaWave32;

            // Compile Activation kernels. Not fast-math: -ffast-math lets the compiler assume no NaN or infinity, so
            // powf of a negative base with a fractional exponent returned powf(|x|, e) and atanhf past |x| = 1 a finite
            // value where the CPU (and IEEE) give NaN. These kernels are memory-bound, so precise math costs little.
            CompileKernelModule(HipActivationKernels.GetSource(), "activation", ref _activationModule,
                HipActivationKernels.GetKernelNames(), useFastMath: false);

            // Compile Neural Net kernels
            CompileKernelModule(HipNeuralNetKernels.GetSource(), "neural_net", ref _neuralNetModule,
                HipNeuralNetKernels.GetKernelNames());

            // IGpuBatchExecution (#1142): precise math, so min |x| can start at INFINITY.
            CompileKernelModule(BatchExecutionCudaKernels.GetSource(), "batch_execution", ref _batchExecutionModule,
                BatchExecutionCudaKernels.GetKernelNames(), useFastMath: false);

            // The PyTorch-parity kernels (#1124) compute in double and test NaN/infinity bits: never fast-math.
            // hipRTC does not predefine NAN / INFINITY (HipMathMacros, HipBackend.KernelSourceCatalog).
            CompileKernelModule(HipMathMacros + CUDA.Kernels.CudaTorchParityElementwiseKernels.GetSource(), "torch_parity", ref _torchParityModule,
                CUDA.Kernels.CudaTorchParityElementwiseKernels.GetKernelNames(), useFastMath: false);

            // Model-level ops (CpuEngine.TorchModelOps): the shared dialect source, precise math.
            CompileKernelModule(TorchModelOpsKernels.CudaPrelude + TorchModelOpsKernels.Source, "torch_model_ops", ref _torchModelOpsModule,
                TorchModelOpsKernels.KernelNames, useFastMath: false);

            // Categorical sampling: its own module, and NOT fast-math. Sharing the neural-net
            // module would make every kernel in it hostage to this one compiling, and fast math
            // permits reassociating the ordered double accumulation this kernel needs to reproduce
            // the CPU sampler exactly. A failure here leaves the engine on its CPU reference instead
            // of taking generate_random_uniform and the rest down with it.
            try
            {
                CompileKernelModule(HipCategoricalKernels.GetSource(), "categorical",
                    ref _categoricalModule, HipCategoricalKernels.GetKernelNames(), useFastMath: false);
            }
            catch (OutOfMemoryException)
            {
                // Process-level resource problem; do NOT silently downgrade. Matches the
                // fused-advanced compilation path: a failed allocation is not a statement about
                // this device's capability, and turning it into a quiet CPU fallback hides a
                // condition the caller has to know about.
                throw;
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine(
                    $"[HipBackend] Categorical kernel compile failed: {ex.GetType().Name}: {ex.Message}. "
                    + "Falling back to the managed categorical sampler.");
                _categoricalModule = IntPtr.Zero;
            }

            // Compile Convolution kernels
            CompileKernelModule(HipConvolutionKernels.GetSource(), "convolution", ref _convolutionModule,
                HipConvolutionKernels.GetKernelNames());

            // Compile Fused Convolution kernels (Conv2D + Bias/BatchNorm + Activation)
            CompileKernelModule(HipFusedConvolutionKernels.GetSource(), "fused_convolution", ref _fusedConvolutionModule,
                HipFusedConvolutionKernels.GetKernelNames());

            // Compile Pooling kernels
            CompileKernelModule(HipPoolingKernels.GetSource(), "pooling", ref _poolingModule,
                HipPoolingKernels.GetKernelNames());

            // Compile Normalization kernels
            CompileKernelModule(HipNormalizationKernels.GetSource(), "normalization", ref _normalizationModule,
                HipNormalizationKernels.GetKernelNames());

            // Compile Fused kernels (GEMM + Bias + Activation in single pass)
            CompileKernelModule(HipFusedKernels.GetSource(), "fused", ref _fusedModule,
                HipFusedKernels.GetKernelNames());

            CompileKernelModule(Kernels.HipQuantGemmKernels.GetSource(), "quant_gemm", ref _quantGemmModule,
                Kernels.HipQuantGemmKernels.GetKernelNames());

            CompileKernelModule(Kernels.HipPagedAttentionKernels.GetSource(), "paged_attention", ref _pagedAttnModule,
                Kernels.HipPagedAttentionKernels.GetKernelNames());

            CompileKernelModule(Kernels.HipFlashDecodeKernels.GetSource(), "flash_decode", ref _flashDecodeModule,
                Kernels.HipFlashDecodeKernels.GetKernelNames());

            CompileServingDecodeModule();
            CompileQuantizedGemvModule();

            // Compile Attention kernels (FlashAttention, GQA, ScaledDotProduct). Without fast math: the online softmax
            // starts its running max at -INFINITY and masks with it, which -ffast-math (finite-math-only) makes
            // undefined, as OpenCL builds its attention kernels with NaN/Inf-preserving flags.
            CompileKernelModule(HipAttentionKernels.GetSource(), "attention", ref _attentionModule,
                HipAttentionKernels.GetKernelNames(), useFastMath: false);

            // Compile FFT kernels (Cooley-Tukey radix-2 FFT, STFT, Mel spectrogram)
            CompileKernelModule(HipFFTKernels.GetSource(), "fft", ref _fftModule,
                HipFFTKernels.GetKernelNames());
            CompileKernelModule(Kernels.HipSpectralPerfKernels.GetSource(), "spectral_perf", ref _spectralPerfModule,
                Kernels.HipSpectralPerfKernels.GetKernelNames());

            // Kernels HipBackend looked up that no compiled HIP module provided, so each op threw
            // GpuCapabilityUnavailableException and ran on the CPU. Only the names missing here are loaded:
            // squash / squash_backward and octonion_linear_forward already come from other modules.
            CompileKernelModule(CUDA.Kernels.CudaMissingLookupKernels.GetSource(), "missing_lookup", ref _missingLookupModule,
                new[] { "copy_2d_strided", "var_axis", "csr_segmented_max", "csr_segmented_min", "csr_segmented_stddev" });
            // Integer and bool element-wise ops and sums, in the buffers' own element type (IGpuIntegerElementwise).
            CompileKernelModule(GpuIntegerKernelSource.Build(GpuIntegerKernelDialect.Cuda), "integer", ref _integerModule,
                GpuIntegerKernelSource.KernelNames.ToArray(), useFastMath: false);
            CompileKernelModule(Kernels.HipOctonionKernels.GetSource(), "octonion", ref _octonionModule,
                Kernels.HipOctonionKernels.GetKernelNames().Where(name => name != "octonion_linear_forward").ToArray());
            CompileKernelModule(Kernels.HipDotProductKernels.GetSource(), "dot_product", ref _dotProductModule,
                Kernels.HipDotProductKernels.GetKernelNames());

            // Compile Sparse kernels (CSR SpMM, GNN message passing)
            CompileKernelModule(HipSparseKernels.GetSource(), "sparse", ref _sparseModule,
                HipSparseKernels.GetKernelNames());

            // Compile Locally Connected kernels (unique weights per spatial position)
            CompileKernelModule(HipLocallyConnectedKernels.GetSource(), "locally_connected", ref _locallyConnectedModule,
                HipLocallyConnectedKernels.GetKernelNames());

            // Compile Deformable Convolution kernels (DCNv2 with learnable offsets and masks)
            CompileKernelModule(HipDeformableConvolutionKernels.GetSource(), "deformable_conv", ref _deformableConvModule,
                HipDeformableConvolutionKernels.GetKernelNames());

            // Compile Optimizer kernels (SGD, Adam, AdamW, RMSprop, etc.)
            // Optimizer kernels need precise math for bias correction (1 - beta^t divisions)
            CompileKernelModule(HipOptimizerKernels.GetSource(), "optimizer", ref _optimizerModule,
                HipOptimizerKernels.GetKernelNames(), useFastMath: false);

            // Compile Specialized kernels (hyperbolic geometry, octonion algebra, quantum computing)
            CompileKernelModule(Kernels.HipSpecializedKernels.GetSource(), "specialized", ref _specializedModule,
                Kernels.HipSpecializedKernels.GetKernelNames());

            // Compile FP16 conversion kernels (half-precision float conversion)
            CompileKernelModule(HipFp16Kernels.GetSource(), "fp16", ref _fp16Module,
                HipFp16Kernels.GetKernelNames());

            // Compile Spatial Transformer kernels (TopK, AffineGrid, GridSample)
            CompileKernelModule(Kernels.HipSpatialTransformerKernels.GetSource(), "spatial_transformer", ref _spatialTransformerModule,
                Kernels.HipSpatialTransformerKernels.GetKernelNames());

            // Compile LSTM sequence kernels (forward/backward for BPTT training)
            CompileKernelModule(HipLstmKernels.GetSource(), "lstm", ref _lstmModule,
                HipLstmKernels.GetKernelNames());

            // Compile fused GLA (Gated Linear Attention) scan kernels (#1464)
            CompileKernelModule(Kernels.HipGlaKernels.GetSource(), "gla", ref _glaModule,
                Kernels.HipGlaKernels.GetKernelNames());

            // Compile fused xLSTM (mLSTM) scan kernels (#1464)
            CompileKernelModule(Kernels.HipXLstmKernels.GetSource(), "xlstm", ref _xlstmModule,
                Kernels.HipXLstmKernels.GetKernelNames());

            // Compile fused Gated DeltaNet scan kernels (#1464)
            CompileKernelModule(Kernels.HipGatedDeltaNetKernels.GetSource(), "gated_delta_net", ref _gatedDeltaNetModule,
                Kernels.HipGatedDeltaNetKernels.GetKernelNames());

            // Compile fused RG-LRU scan kernels (#1464)
            CompileKernelModule(Kernels.HipRgLruKernels.GetSource(), "rglru", ref _rgLruModule,
                Kernels.HipRgLruKernels.GetKernelNames());

            // Compile fused RWKV-4 WKV scan kernels (#1464)
            CompileKernelModule(Kernels.HipRwkv4Kernels.GetSource(), "rwkv4", ref _rwkv4Module,
                Kernels.HipRwkv4Kernels.GetKernelNames());

            // Compile fused Mamba selective scan kernels (#1464)
            CompileKernelModule(Kernels.HipMambaKernels.GetSource(), "mamba", ref _mambaModule,
                Kernels.HipMambaKernels.GetKernelNames());

            // Compile fused Mamba-2 SSD scan kernels (#1464)
            CompileKernelModule(Kernels.HipMamba2Kernels.GetSource(), "mamba2", ref _mamba2Module,
                Kernels.HipMamba2Kernels.GetKernelNames());

            // Compile fused linear + cross-entropy kernels (#1464)
            CompileKernelModule(Kernels.HipFusedLinearCeKernels.GetSource(), "fused_ce", ref _fusedCeModule,
                Kernels.HipFusedLinearCeKernels.GetKernelNames());

            // Compile Fused Linear + Activation kernels
            CompileKernelModule(Kernels.HipFusedLinearKernels.GetSource(), "fused_linear", ref _fusedLinearModule,
                Kernels.HipFusedLinearKernels.GetKernelNames());

            // Fused-advanced kernels (LoRA, DDIM, sparse-linear) are an
            // OPTIONAL capability — older HIP runtimes / ROCm builds may
            // reject the dynamic-shared-mem patterns the kernels use. If
            // compilation fails we still want the rest of the backend to
            // come up; we just refuse FusedLoRAForward / FusedDDIMStep /
            // FusedSparseLinear at dispatch time via the availability flag.
            try
            {
                CompileKernelModule(Kernels.HipFusedAdvancedKernels.GetSource(), "fused_advanced", ref _fusedAdvancedModule,
                    Kernels.HipFusedAdvancedKernels.GetKernelNames());
                _fusedAdvancedKernelsAvailable = _fusedAdvancedModule != IntPtr.Zero;
            }
            catch (OutOfMemoryException)
            {
                // Process-level resource problem; do NOT silently downgrade.
                throw;
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine(
                    $"[HipBackend] Fused-advanced kernel compile failed: {ex.GetType().Name}: {ex.Message}. " +
                    "Backend will reject FusedLoRAForward/FusedDDIMStep/FusedSparseLinear.");
                _fusedAdvancedKernelsAvailable = false;
            }

            // Compile IoU loss kernels
            CompileKernelModule(Kernels.HipIoUKernels.GetSource(), "iou", ref _iouModule,
                Kernels.HipIoUKernels.GetKernelNames());

            // Compile GRU sequence kernels (forward/backward for BPTT training)
            CompileKernelModule(HipGruKernels.GetSource(), "gru", ref _gruModule,
                HipGruKernels.GetKernelNames());

            // Compile Capsule Network kernels
            CompileKernelModule(Kernels.HipCapsuleKernels.GetSource(), "capsule", ref _capsuleModule,
                Kernels.HipCapsuleKernels.GetKernelNames());

            // Compile SNN kernels (STDP, spike traces, RBF, PRNG, 2:4 structured sparsity)
            CompileKernelModule(Kernels.HipSnnKernels.GetSource(), "snn", ref _snnModule,
                Kernels.HipSnnKernels.GetKernelNames());

            // Compile reduction, broadcast, gated activation, shape, loss, softmax variant kernels
            // Module handles stored in fields for proper Dispose cleanup
            CompileKernelModule(Kernels.HipReductionKernels.GetSource(), "reduction", ref _reductionModule2, Kernels.HipReductionKernels.GetKernelNames());
            CompileKernelModule(Kernels.HipBroadcastKernels.GetSource(), "broadcast", ref _broadcastModule, Kernels.HipBroadcastKernels.GetKernelNames());
            CompileKernelModule(Kernels.HipGatedActivationKernels.GetSource(), "gated_activation", ref _gatedModule, Kernels.HipGatedActivationKernels.GetKernelNames());
            CompileKernelModule(Kernels.HipShapeKernels.GetSource(), "shape", ref _shapeModule, Kernels.HipShapeKernels.GetKernelNames());
            CompileKernelModule(Kernels.HipLossForwardKernels.GetSource(), "loss_forward", ref _lossModule, Kernels.HipLossForwardKernels.GetKernelNames());
            CompileKernelModule(HipMathMacros + Kernels.HipSoftmaxVariantKernels.GetSource(), "softmax_variant", ref _softmaxVarModule, Kernels.HipSoftmaxVariantKernels.GetKernelNames(), useFastMath: false);
            CompileTunedRowKernels();
            CompileWinogradKernels();
            CompileBatchNormRegisterKernels();
            CompileFiniteGuardKernels();

            // Compile split-buffer complex kernels for native Tensor<Complex<T>> operations
            CompileKernelModule(Kernels.HipComplexKernels.GetSource(), "complex", ref _complexModule, Kernels.HipComplexKernels.GetKernelNames());

            // Parity-210 hot-path kernels. Same surface as CUDA's parity210_* set.
            try
            {
                CompileKernelModule(Kernels.HipParity210Kernels.GetSource(), "parity210",
                    ref _parity210Module, Kernels.HipParity210Kernels.GetKernelNames(), useFastMath: false);
            }
            catch
            {
                _parity210Module = IntPtr.Zero;
            }

            // Linalg decomposition kernels (#211 moat #2).
            try
            {
                CompileKernelModule(Kernels.HipLinalgKernels.GetSource(), "linalg",
                    ref _linalgModule, Kernels.HipLinalgKernels.GetKernelNames());
            }
            catch
            {
                _linalgModule = IntPtr.Zero;
            }

            // Vision detection kernels (#217). IDetectionBackend dispatch.
            try
            {
                CompileKernelModule(Kernels.HipDetectionKernels.GetSource(), "detection",
                    ref _detectionModule, Kernels.HipDetectionKernels.GetKernelNames());
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"HIP detection kernel compilation failed: {ex.Message}");
                _detectionModule = IntPtr.Zero;
            }

            // Geometry / sampling kernels (#217). IGeometryBackend dispatch.
            try
            {
                CompileKernelModule(Kernels.HipGeometryKernels.GetSource(), "geometry",
                    ref _geometryModule, Kernels.HipGeometryKernels.GetKernelNames());
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"HIP geometry kernel compilation failed: {ex.Message}");
                _geometryModule = IntPtr.Zero;
            }

            // RoI family (#217 tail). IRoiBackend dispatch.
            try
            {
                CompileKernelModule(Kernels.HipRoiKernels.GetSource(), "roi",
                    ref _roiModule, Kernels.HipRoiKernels.GetKernelNames());
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"HIP RoI kernel compilation failed: {ex.Message}");
                _roiModule = IntPtr.Zero;
            }

            // Audio primitives (#217 tail). IAudioBackend dispatch.
            try
            {
                CompileKernelModule(Kernels.HipAudioKernels.GetSource(), "audio",
                    ref _audioModule, Kernels.HipAudioKernels.GetKernelNames());
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"HIP audio kernel compilation failed: {ex.Message}");
                _audioModule = IntPtr.Zero;
            }

            // Fused ANN kernels (IAnnBackend). Supply-chain-clean replacement for FaissNet/MKL.
            try
            {
                CompileKernelModule(Kernels.HipAnnKernels.GetSource(), "ann",
                    ref _annModule, Kernels.HipAnnKernels.GetKernelNames());
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"HIP ANN kernel compilation failed: {ex.Message}");
                _annModule = IntPtr.Zero;
            }

            Console.WriteLine($"[HipBackend] Kernel compilation complete. Available kernels: {_kernelCache.Count}");
            System.Diagnostics.Debug.WriteLine($"HIP kernels compiled successfully for {_architecture}. Total: {_kernelCache.Count}");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[HipBackend] Kernel compilation EXCEPTION: {ex.GetType().Name}: {ex.Message}");
            System.Diagnostics.Debug.WriteLine($"HIP kernel compilation failed: {ex.Message}");
            throw;
        }
    }

    private HipKernelCompilationException? CompileKernelModule(
        string source,
        string moduleName,
        ref IntPtr module,
        string[] kernelNames)
    {
        return CompileKernelModule(source, moduleName, ref module, kernelNames, useFastMath: true);
    }

    private HipKernelCompilationException? CompileKernelModule(
        string source,
        string moduleName,
        ref IntPtr module,
        string[] kernelNames,
        bool useFastMath)
    {
        source = HipKernelSourceCompatibility.Prepare(source);
        string compileFlags = HipMfmaKernel.GetCompileFlags(_architectureTarget);

        IntPtr prog = IntPtr.Zero;
        var rtcResult = HipNativeBindings.hiprtcCreateProgram(
            ref prog, source, moduleName, 0, IntPtr.Zero, IntPtr.Zero);

        if (rtcResult != HipRtcResult.Success)
        {
            return RecordKernelCompilationFailure(new HipKernelCompilationException(
                moduleName,
                HipKernelCompilationStage.ProgramCreation,
                $"hiprtcCreateProgram failed with {rtcResult}.",
                rtcResult));
        }

        var options = new List<string>(compileFlags.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries))
        {
            "-O3"
        };
        if (useFastMath)
        {
            options.Add("-ffast-math");
        }
        rtcResult = HipNativeBindings.hiprtcCompileProgram(prog, options.Count, options.ToArray());

        if (rtcResult != HipRtcResult.Success)
        {
            string log = string.Empty;
            UIntPtr logSize = UIntPtr.Zero;
            HipNativeBindings.hiprtcGetProgramLogSize(prog, ref logSize);
            if ((ulong)logSize > 0)
            {
                IntPtr logPtr = Marshal.AllocHGlobal((int)(ulong)logSize);
                HipNativeBindings.hiprtcGetProgramLog(prog, logPtr);
                log = Marshal.PtrToStringAnsi(logPtr) ?? string.Empty;
                Marshal.FreeHGlobal(logPtr);
            }
            HipNativeBindings.hiprtcDestroyProgram(ref prog);
            return RecordKernelCompilationFailure(new HipKernelCompilationException(
                moduleName,
                HipKernelCompilationStage.Compilation,
                string.IsNullOrWhiteSpace(log)
                    ? $"hiprtcCompileProgram failed with {rtcResult}."
                    : log.TrimEnd('\0', '\r', '\n'),
                rtcResult));
        }

        UIntPtr codeSize = UIntPtr.Zero;
        rtcResult = HipNativeBindings.hiprtcGetCodeSize(prog, ref codeSize);
        if (rtcResult != HipRtcResult.Success || (ulong)codeSize == 0)
        {
            HipNativeBindings.hiprtcDestroyProgram(ref prog);
            return RecordKernelCompilationFailure(new HipKernelCompilationException(
                moduleName,
                HipKernelCompilationStage.CodeSize,
                $"hiprtcGetCodeSize returned {rtcResult} with {codeSize} bytes.",
                rtcResult));
        }

        IntPtr code = Marshal.AllocHGlobal((int)(ulong)codeSize);
        rtcResult = HipNativeBindings.hiprtcGetCode(prog, code);
        HipNativeBindings.hiprtcDestroyProgram(ref prog);

        if (rtcResult != HipRtcResult.Success)
        {
            Marshal.FreeHGlobal(code);
            return RecordKernelCompilationFailure(new HipKernelCompilationException(
                moduleName,
                HipKernelCompilationStage.CodeRetrieval,
                $"hiprtcGetCode failed with {rtcResult}.",
                rtcResult));
        }

        var hipResult = HipNativeBindings.hipModuleLoadData(ref module, code);
        Marshal.FreeHGlobal(code);

        if (hipResult != HipError.Success)
        {
            // HIP writes the handle only on success; clear it anyway so a failed load never leaves a value here that
            // Dispose would go on to unload.
            module = IntPtr.Zero;
            return RecordKernelCompilationFailure(new HipKernelCompilationException(
                moduleName,
                HipKernelCompilationStage.ModuleLoad,
                $"hipModuleLoadData failed with {hipResult}.",
                hipError: hipResult));
        }
        _loadedModules[module] = 0;

        // Load all kernel functions
        int loadedKernelCount = 0;
        var resolved = new List<(string Name, IntPtr Function)>(kernelNames.Length);
        HipError lastLookupError = HipError.Success;
        foreach (var kernelName in kernelNames)
        {
            IntPtr func = IntPtr.Zero;
            hipResult = HipNativeBindings.hipModuleGetFunction(ref func, module, kernelName);
            if (hipResult == HipError.Success)
            {
                loadedKernelCount++;
                _kernelCache[kernelName] = func;
                resolved.Add((kernelName, func));
                // Lets the native-launch choke point journal this kernel BY NAME (Issue #996).
                // INSIDE the guard: registering on a failed lookup would map IntPtr.Zero to this
                // name and misattribute a later fault to a kernel that never resolved.
                GpuKernelDiagnostics.RegisterKernelName(func, kernelName);
            }
            else
            {
                lastLookupError = hipResult;
            }
        }

        if (loadedKernelCount != kernelNames.Length)
        {
            // A module whose lookups did not all resolve is not usable, and leaving the ones that did in
            // _kernelCache would hand out functions from a module that never finished initialising - a caller
            // gating on HasTunedKernel(oneName) would then launch into it. Undo the partial load: unregister the
            // diagnostics names, drop the cache entries this call added, and unload the module instead of leaving
            // it resident until Dispose.
            foreach (var (name, function) in resolved)
            {
                GpuKernelDiagnostics.UnregisterKernelName(function);
                if (_kernelCache.TryGetValue(name, out var cached) && cached == function) _kernelCache.Remove(name);
            }
            if (module != IntPtr.Zero)
            {
                var unload = UnloadModule(module);
                if (unload != HipError.Success)
                    System.Diagnostics.Debug.WriteLine($"HIP module {moduleName}: hipModuleUnload after a partial load returned {unload}.");
                module = IntPtr.Zero;
            }
            return RecordKernelCompilationFailure(new HipKernelCompilationException(
                moduleName,
                HipKernelCompilationStage.FunctionLookup,
                $"Resolved {loadedKernelCount} of {kernelNames.Length} kernel functions.",
                hipError: lastLookupError));
        }

        return null;
    }

    private HipKernelCompilationException RecordKernelCompilationFailure(
        HipKernelCompilationException exception)
    {
        _kernelCompilationFailures.Add(exception);
        Console.WriteLine($"[HipBackend] {exception.Message}");
        System.Diagnostics.Debug.WriteLine($"[HipBackend] {exception}");
        return exception;
    }

    private unsafe void LaunchKernel(IntPtr kernel, uint gridX, uint blockSize, IntPtr[] args, uint sharedMem = 0)
    {
        LaunchKernelOnStream(kernel, gridX, blockSize, args, _stream, sharedMem);
    }

    /// <summary>
    /// Launch kernel with stackalloc void** args (zero GCHandle allocation overhead).
    /// </summary>
    private unsafe void LaunchKernel(IntPtr kernel, uint gridX, uint blockSize, void** args, uint sharedMem = 0)
    {
        GpuLaunchProbe.OnLaunch();
        var result = HipNativeBindings.hipModuleLaunchKernel(
            kernel, gridX, 1, 1, blockSize, 1, 1,
            sharedMem, _stream, (IntPtr)args, IntPtr.Zero);
        HipNativeBindings.CheckError(result, "hipModuleLaunchKernel");
    }

    /// <summary>Paged-attention decode (P1): out[heads*headDim] = softmax(scale·Q·K)·V over the
    /// sequence, reading K/V from the physical block pool [maxBlocks, blockSize, heads, headDim] via
    /// <paramref name="blockTable"/> (an int buffer of physical block ids). headDim &lt;= 256.
    /// Matches a standard-attention CPU oracle.</summary>
    public unsafe IGpuBuffer PagedAttentionDecode(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int headDim, int blockSize, int seqLen, float scale)
    {
        GpuKernelGuards.Attention(heads, headDim, blockSize, seqLen, nameof(PagedAttentionDecode));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, heads, headDim, blockSize, seqLen, 1, nameof(PagedAttentionDecode));
        if (!_kernelCache.TryGetValue("paged_attention_decode", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: paged_attention_decode");
        var output = AllocateBuffer(heads * headDim);
        uint grid = (uint)(((long)heads + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr qPtr = q.Handle, kPtr = kcache.Handle, vPtr = vcache.Handle, btPtr = blockTable.Handle, oPtr = output.Handle;
        int hh = heads, hd = headDim, bs = blockSize, sl = seqLen; float sc = scale;
        void** args = stackalloc void*[10];
        args[0] = &qPtr; args[1] = &kPtr; args[2] = &vPtr; args[3] = &btPtr; args[4] = &oPtr;
        args[5] = &hh; args[6] = &hd; args[7] = &bs; args[8] = &sl; args[9] = &sc;
        LaunchKernel(kernel, grid, (uint)DefaultBlockSize, args);
        return output;
    }

    /// <summary>Prefill / multi-query paged attention (P1, causal): out[numQueries,heads,headDim];
    /// query qi (logical position startPos+qi) attends to key positions 0..(startPos+qi). headDim &lt;= 256.</summary>
    public unsafe IGpuBuffer PagedAttentionPrefill(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int headDim, int blockSize, int numQueries, int startPos, float scale)
    {
        GpuKernelGuards.Attention(heads, headDim, blockSize, numQueries, nameof(PagedAttentionPrefill));
        if (startPos < 0) throw new ArgumentOutOfRangeException(nameof(startPos));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, heads, headDim, blockSize, checked(startPos + numQueries), numQueries, nameof(PagedAttentionPrefill));
        if (!_kernelCache.TryGetValue("paged_attention_prefill", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: paged_attention_prefill");
        var output = AllocateBuffer(numQueries * heads * headDim);
        int totalItems = numQueries * heads;
        uint grid = (uint)(((long)totalItems + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr qPtr = q.Handle, kPtr = kcache.Handle, vPtr = vcache.Handle, btPtr = blockTable.Handle, oPtr = output.Handle;
        int hh = heads, hd = headDim, bs = blockSize, nq = numQueries, sp = startPos; float sc = scale;
        void** args = stackalloc void*[11];
        args[0] = &qPtr; args[1] = &kPtr; args[2] = &vPtr; args[3] = &btPtr; args[4] = &oPtr;
        args[5] = &hh; args[6] = &hd; args[7] = &bs; args[8] = &nq; args[9] = &sp; args[10] = &sc;
        LaunchKernel(kernel, grid, (uint)DefaultBlockSize, args);
        return output;
    }

    /// <summary>GQA decode (P1): like <see cref="PagedAttentionDecode"/> but query head h shares KV head
    /// h/(heads/kvHeads); K/V pool is [maxBlocks, blockSize, kvHeads, headDim]. headDim &lt;= 256.</summary>
    public unsafe IGpuBuffer PagedAttentionDecodeGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int kvHeads, int headDim, int blockSize, int seqLen, float scale)
    {
        GpuKernelGuards.Attention(heads, headDim, blockSize, seqLen, nameof(PagedAttentionDecodeGqa));
        GpuKernelGuards.Gqa(heads, kvHeads, nameof(PagedAttentionDecodeGqa));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, kvHeads, headDim, blockSize, seqLen, 1, nameof(PagedAttentionDecodeGqa));
        if (!_kernelCache.TryGetValue("paged_attention_decode_gqa", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: paged_attention_decode_gqa");
        var output = AllocateBuffer(heads * headDim);
        uint grid = (uint)(((long)heads + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr qPtr = q.Handle, kPtr = kcache.Handle, vPtr = vcache.Handle, btPtr = blockTable.Handle, oPtr = output.Handle;
        int hh = heads, kv = kvHeads, hd = headDim, bs = blockSize, sl = seqLen; float sc = scale;
        void** args = stackalloc void*[11];
        args[0] = &qPtr; args[1] = &kPtr; args[2] = &vPtr; args[3] = &btPtr; args[4] = &oPtr;
        args[5] = &hh; args[6] = &kv; args[7] = &hd; args[8] = &bs; args[9] = &sl; args[10] = &sc;
        LaunchKernel(kernel, grid, (uint)DefaultBlockSize, args);
        return output;
    }

    /// <summary>GQA prefill (P1, causal): like <see cref="PagedAttentionPrefill"/> but query head h shares
    /// KV head h/(heads/kvHeads); K/V pool is [maxBlocks, blockSize, kvHeads, headDim]. headDim &lt;= 256.</summary>
    public unsafe IGpuBuffer PagedAttentionPrefillGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
        int heads, int kvHeads, int headDim, int blockSize, int numQueries, int startPos, float scale)
    {
        GpuKernelGuards.Attention(heads, headDim, blockSize, numQueries, nameof(PagedAttentionPrefillGqa));
        GpuKernelGuards.Gqa(heads, kvHeads, nameof(PagedAttentionPrefillGqa));
        if (startPos < 0) throw new ArgumentOutOfRangeException(nameof(startPos));
        GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, kvHeads, headDim, blockSize, checked(startPos + numQueries), numQueries, nameof(PagedAttentionPrefillGqa));
        if (!_kernelCache.TryGetValue("paged_attention_prefill_gqa", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: paged_attention_prefill_gqa");
        var output = AllocateBuffer(numQueries * heads * headDim);
        int totalItems = numQueries * heads;
        uint grid = (uint)(((long)totalItems + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr qPtr = q.Handle, kPtr = kcache.Handle, vPtr = vcache.Handle, btPtr = blockTable.Handle, oPtr = output.Handle;
        int hh = heads, kv = kvHeads, hd = headDim, bs = blockSize, nq = numQueries, sp = startPos; float sc = scale;
        void** args = stackalloc void*[12];
        args[0] = &qPtr; args[1] = &kPtr; args[2] = &vPtr; args[3] = &btPtr; args[4] = &oPtr;
        args[5] = &hh; args[6] = &kv; args[7] = &hd; args[8] = &bs; args[9] = &nq; args[10] = &sp; args[11] = &sc;
        LaunchKernel(kernel, grid, (uint)DefaultBlockSize, args);
        return output;
    }

    /// <summary>Fused decode attention (P2, FlashDecoding): single-query attention over contiguous K/V
    /// [seqLen,kvHeads,headDim], split across threads and merged by an online-softmax reduction. GQA via
    /// kvHead=h/(heads/kvHeads); pass kvHeads==heads for MHA. headDim &lt;= 256.</summary>
    public unsafe IGpuBuffer FlashDecode(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v,
        int heads, int kvHeads, int headDim, int seqLen, float scale, int splits = 0)
    {
        if (!_kernelCache.TryGetValue("flash_decode_partial", out var partKernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: flash_decode_partial");
        if (!_kernelCache.TryGetValue("flash_decode_reduce", out var reduceKernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: flash_decode_reduce");
        GpuKernelGuards.FlashDecode(heads, kvHeads, headDim, seqLen, nameof(FlashDecode));
        GpuKernelGuards.Capacity(q, (long)heads * headDim, nameof(q), nameof(FlashDecode));
        GpuKernelGuards.Capacity(k, (long)seqLen * kvHeads * headDim, nameof(k), nameof(FlashDecode));
        GpuKernelGuards.Capacity(v, (long)seqLen * kvHeads * headDim, nameof(v), nameof(FlashDecode));
        if (seqLen <= 0) throw new ArgumentOutOfRangeException(nameof(seqLen));
        int effSplits = splits > 0 ? splits : System.Math.Min(seqLen, 8);
        if (effSplits > seqLen) effSplits = seqLen;
        int splitLen = (seqLen + effSplits - 1) / effSplits;

        var output = AllocateBuffer(heads * headDim);
        var partialM = AllocateBuffer(heads * effSplits);
        var partialL = AllocateBuffer(heads * effSplits);
        var partialAcc = AllocateBuffer(heads * effSplits * headDim);
        try
        {
            IntPtr qPtr = q.Handle, kPtr = k.Handle, vPtr = v.Handle;
            IntPtr pmPtr = partialM.Handle, plPtr = partialL.Handle, paPtr = partialAcc.Handle, oPtr = output.Handle;
            int hh = heads, kv = kvHeads, hd = headDim, sl = seqLen, sp = effSplits, slen = splitLen; float sc = scale;

            int totalItems = heads * effSplits;
            uint gridP = (uint)(((long)totalItems + DefaultBlockSize - 1) / DefaultBlockSize);
            void** argsP = stackalloc void*[13];
            argsP[0] = &qPtr; argsP[1] = &kPtr; argsP[2] = &vPtr;
            argsP[3] = &pmPtr; argsP[4] = &plPtr; argsP[5] = &paPtr;
            argsP[6] = &hh; argsP[7] = &kv; argsP[8] = &hd; argsP[9] = &sl; argsP[10] = &sp; argsP[11] = &slen; argsP[12] = &sc;
            LaunchKernel(partKernel, gridP, (uint)DefaultBlockSize, argsP);

            uint gridR = (uint)(((long)heads + DefaultBlockSize - 1) / DefaultBlockSize);
            void** argsR = stackalloc void*[7];
            argsR[0] = &pmPtr; argsR[1] = &plPtr; argsR[2] = &paPtr; argsR[3] = &oPtr;
            argsR[4] = &hh; argsR[5] = &hd; argsR[6] = &sp;
            LaunchKernel(reduceKernel, gridR, (uint)DefaultBlockSize, argsR);
            return output;
        }
        catch { output.Dispose(); throw; }
        finally { partialM.Dispose(); partialL.Dispose(); partialAcc.Dispose(); }
    }

    /// <summary>Weight-only fused dequant-GEMM (int8), symmetric per-tensor/per-group; weights are a
    /// byte buffer of the int8 payload. Matches FusedDequantMatmulKernels.Q8MatMul.</summary>
    public IGpuBuffer DequantGemmInt8(IGpuBuffer activations, IGpuBuffer weightsInt8, IGpuBuffer scales,
        int M, int K, int N, int groupSize, int scaleCount)
    {
        GpuKernelGuards.DequantGemm(M, K, N, groupSize, scaleCount, nameof(DequantGemmInt8));
        GpuKernelGuards.Capacity(activations, (long)M * K, nameof(activations), nameof(DequantGemmInt8));
        GpuKernelGuards.Capacity(weightsInt8, (long)K * N, nameof(weightsInt8), nameof(DequantGemmInt8));
        GpuKernelGuards.Capacity(scales, scaleCount, nameof(scales), nameof(DequantGemmInt8));
        if (QuantizedGemvKernelsEnabled && _quantizedGemvModule != IntPtr.Zero
            && M >= 1 && M <= QuantizedGemvMaxM && K >= QuantizedGemvMinKForNN)
        {
            var fastOutput = AllocateBuffer(M * N);
            try
            {
                if (TryDequantGemvInt8NN(activations, weightsInt8, scales, fastOutput, M, K, N, groupSize, scaleCount))
                    return fastOutput;
                fastOutput.Dispose();
            }
            catch
            {
                fastOutput.Dispose();
                throw;
            }
        }
        return LaunchDequantGemm("dequant_gemm_int8", activations, weightsInt8, scales, M, K, N, groupSize, scaleCount);
    }

    /// <summary>Weight-only fused dequant-GEMM (int4, 2 signed nibbles/byte). Weights are a byte buffer
    /// of length ceil(K*N/2). Matches FusedDequantMatmulKernels.Q4MatMul.</summary>
    public IGpuBuffer DequantGemmInt4(IGpuBuffer activations, IGpuBuffer weightsInt4Packed, IGpuBuffer scales,
        int M, int K, int N, int groupSize, int scaleCount)
    {
        GpuKernelGuards.DequantGemm(M, K, N, groupSize, scaleCount, nameof(DequantGemmInt4));
        GpuKernelGuards.Capacity(activations, (long)M * K, nameof(activations), nameof(DequantGemmInt4));
        GpuKernelGuards.Capacity(weightsInt4Packed, ((long)K * N + 1) / 2, nameof(weightsInt4Packed), nameof(DequantGemmInt4));
        GpuKernelGuards.Capacity(scales, scaleCount, nameof(scales), nameof(DequantGemmInt4));
        if (QuantizedGemvKernelsEnabled && _quantizedGemvModule != IntPtr.Zero
            && M >= 1 && M <= QuantizedGemvMaxM && K >= QuantizedGemvMinKForNN)
        {
            var fastOutput = AllocateBuffer(M * N);
            try
            {
                if (TryDequantGemvInt4NN(activations, weightsInt4Packed, scales, fastOutput, M, K, N, groupSize, scaleCount))
                    return fastOutput;
                fastOutput.Dispose();
            }
            catch
            {
                fastOutput.Dispose();
                throw;
            }
        }
        return LaunchDequantGemm("dequant_gemm_int4", activations, weightsInt4Packed, scales, M, K, N, groupSize, scaleCount);
    }

    /// <summary>Weight-only fused dequant-GEMM (OCP FP8 E4M3). Weights are a byte buffer of raw e4m3
    /// bytes; in-kernel decode matches Float8E4M3.ToFloat.</summary>
    public IGpuBuffer DequantGemmFp8E4M3(IGpuBuffer activations, IGpuBuffer weightsFp8, IGpuBuffer scales,
        int M, int K, int N, int groupSize, int scaleCount)
    {
        GpuKernelGuards.DequantGemm(M, K, N, groupSize, scaleCount, nameof(DequantGemmFp8E4M3));
        GpuKernelGuards.Capacity(activations, (long)M * K, nameof(activations), nameof(DequantGemmFp8E4M3));
        GpuKernelGuards.Capacity(weightsFp8, (long)K * N, nameof(weightsFp8), nameof(DequantGemmFp8E4M3));
        GpuKernelGuards.Capacity(scales, scaleCount, nameof(scales), nameof(DequantGemmFp8E4M3));
        return LaunchDequantGemm("dequant_gemm_fp8_e4m3", activations, weightsFp8, scales, M, K, N, groupSize, scaleCount);
    }

    private unsafe IGpuBuffer LaunchDequantGemm(string kernelName, IGpuBuffer act, IGpuBuffer weights, IGpuBuffer scales,
        int M, int K, int N, int groupSize, int scaleCount)
    {
        if (!_kernelCache.TryGetValue(kernelName, out var kernel))
            throw new GpuCapabilityUnavailableException($"HIP kernel not found: {kernelName}");
        var output = AllocateBuffer(M * N);
        uint grid = (uint)(((long)M * N + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr aPtr = act.Handle, wPtr = weights.Handle, sPtr = scales.Handle, oPtr = output.Handle;
        int m = M, k = K, n = N, gs = groupSize, sc = scaleCount;
        void** args = stackalloc void*[9];
        args[0] = &aPtr; args[1] = &wPtr; args[2] = &sPtr; args[3] = &oPtr;
        args[4] = &m; args[5] = &k; args[6] = &n; args[7] = &gs; args[8] = &sc;
        LaunchKernel(kernel, grid, (uint)DefaultBlockSize, args);
        return output;
    }

    /// <summary>
    /// Launch 2D kernel with stackalloc void** args (zero GCHandle allocation overhead).
    /// </summary>
    private unsafe void LaunchKernel2D(IntPtr kernel, uint gridX, uint gridY, uint blockX, uint blockY, void** args, uint sharedMem = 0)
    {
        EnsureLaunchableGrid(gridY, 1, "hipModuleLaunchKernel (2D)");
        GpuLaunchProbe.OnLaunch();
        var result = HipNativeBindings.hipModuleLaunchKernel(
            kernel, gridX, gridY, 1, blockX, blockY, 1,
            sharedMem, _stream, (IntPtr)args, IntPtr.Zero);
        HipNativeBindings.CheckError(result, "hipModuleLaunchKernel");
    }

    private unsafe void LaunchKernelWithSharedMem(IntPtr kernel, uint gridX, uint blockSize, uint sharedMemBytes, IntPtr[] args)
    {
        LaunchKernelOnStream(kernel, gridX, blockSize, args, _stream, sharedMemBytes);
    }

    private unsafe void LaunchKernelWithSharedMem(IntPtr kernel, uint gridX, uint blockSize, uint sharedMemBytes, void** args)
    {
        GpuLaunchProbe.OnLaunch();
        var result = HipNativeBindings.hipModuleLaunchKernel(
            kernel, gridX, 1, 1, blockSize, 1, 1,
            sharedMemBytes, _stream, (IntPtr)args, IntPtr.Zero);
        HipNativeBindings.CheckError(result, "hipModuleLaunchKernel");
    }

    private unsafe void LaunchKernelOnStream(IntPtr kernel, uint gridX, uint blockSize, IntPtr[] args, IntPtr stream, uint sharedMem = 0)
    {
        fixed (IntPtr* argsPtr = args)
        {
            GpuLaunchProbe.OnLaunch();
            var result = HipNativeBindings.hipModuleLaunchKernel(
                kernel, gridX, 1, 1, blockSize, 1, 1,
                sharedMem, stream, (IntPtr)argsPtr, IntPtr.Zero);
            HipNativeBindings.CheckError(result, "hipModuleLaunchKernel");
        }
    }

    /// <summary>
    /// Launch a cooperative kernel that supports grid-level synchronization via cooperative_groups.
    /// Cooperative kernels can use grid.sync() for cross-block synchronization.
    /// Throws if device doesn't support cooperative launch or grid exceeds limits.
    /// </summary>
    private unsafe void LaunchCooperativeKernel(IntPtr kernel, uint gridX, uint blockSize, uint sharedMemBytes, IntPtr[] args)
    {
        // Check cooperative launch support
        if (!_supportsCooperativeLaunch)
        {
            throw new InvalidOperationException(
                "Cooperative kernel launch is not supported on this HIP device. " +
                "Cooperative launch is required for kernels using grid.sync() for cross-block synchronization. " +
                "Use cell-level operations instead of sequence-level operations, or use a device with " +
                "cooperative launch capability.");
        }

        // Check grid size limits for cooperative launch
        var occResult = HipNativeBindings.hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
            out int maxBlocksPerSm, kernel, (int)blockSize, (nuint)sharedMemBytes, 0);
        if (occResult != HipError.Success)
        {
            throw new InvalidOperationException(
                $"Failed to query occupancy for cooperative kernel: {occResult}. " +
                "Use cell-level operations instead of sequence-level operations.");
        }

        int maxCooperativeBlocks = maxBlocksPerSm * _deviceProps.MultiProcessorCount;
        if (gridX > maxCooperativeBlocks)
        {
            throw new InvalidOperationException(
                $"Grid size ({gridX}) exceeds cooperative launch limit ({maxCooperativeBlocks}) " +
                $"for this device ({maxBlocksPerSm} blocks/SM × {_deviceProps.MultiProcessorCount} SMs). " +
                "Reduce batch size or use cell-level operations.");
        }

        fixed (IntPtr* argsPtr = args)
        {
            // Use hipModuleLaunchCooperativeKernel for module-obtained kernels (via hipModuleGetFunction)
            var result = HipNativeBindings.hipModuleLaunchCooperativeKernel(
                kernel, gridX, 1, 1, blockSize, 1, 1,
                sharedMemBytes, _stream, (IntPtr)argsPtr);
            HipNativeBindings.CheckError(result, "hipModuleLaunchCooperativeKernel");
            GpuLaunchProbe.OnLaunch();
        }
    }

    private unsafe void LaunchCooperativeKernel(IntPtr kernel, uint gridX, uint blockSize, uint sharedMemBytes, void** args)
    {
        if (!_supportsCooperativeLaunch)
        {
            throw new InvalidOperationException(
                "Cooperative kernel launch is not supported on this HIP device.");
        }

        var occResult = HipNativeBindings.hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
            out int maxBlocksPerSm, kernel, (int)blockSize, (nuint)sharedMemBytes, 0);
        if (occResult != HipError.Success)
        {
            throw new InvalidOperationException(
                $"Failed to query occupancy for cooperative kernel: {occResult}.");
        }

        int maxCooperativeBlocks = maxBlocksPerSm * _deviceProps.MultiProcessorCount;
        if (gridX > maxCooperativeBlocks)
        {
            throw new InvalidOperationException(
                $"Grid size ({gridX}) exceeds cooperative launch limit ({maxCooperativeBlocks}).");
        }

        var result = HipNativeBindings.hipModuleLaunchCooperativeKernel(
            kernel, gridX, 1, 1, blockSize, 1, 1,
            sharedMemBytes, _stream, (IntPtr)args);
        HipNativeBindings.CheckError(result, "hipModuleLaunchCooperativeKernel");
        GpuLaunchProbe.OnLaunch();
    }

    private unsafe void LaunchKernel2D(IntPtr kernel, uint gridX, uint gridY, uint blockX, uint blockY, IntPtr[] args, uint sharedMem = 0)
    {
        LaunchKernel2DOnStream(kernel, gridX, gridY, blockX, blockY, args, _stream, sharedMem);
    }

    private unsafe void LaunchKernel2DOnStream(IntPtr kernel, uint gridX, uint gridY, uint blockX, uint blockY, IntPtr[] args, IntPtr stream, uint sharedMem = 0)
    {
        EnsureLaunchableGrid(gridY, 1, "hipModuleLaunchKernel (2D)");
        fixed (IntPtr* argsPtr = args)
        {
            // HIP driver API calls are required for kernel dispatch.
            GpuLaunchProbe.OnLaunch();
            var result = HipNativeBindings.hipModuleLaunchKernel(
                kernel, gridX, gridY, 1, blockX, blockY, 1,
                sharedMem, stream, (IntPtr)argsPtr, IntPtr.Zero);
            HipNativeBindings.CheckError(result, "hipModuleLaunchKernel");
        }
    }

    /// <summary>The hardware limit on gridDim.y and gridDim.z; gridDim.x allows 2^31 - 1.</summary>
    private const long MaxGridDimY = 65535;

    /// <summary>Refuses a grid the hardware cannot launch, naming the dimensions; the runtime reports only an invalid value.</summary>
    private static void EnsureLaunchableGrid(uint gridY, uint gridZ, string launch)
    {
        if (gridY > MaxGridDimY || gridZ > MaxGridDimY)
            throw new ArgumentOutOfRangeException(nameof(gridY),
                $"{launch}: grid ({gridY} on y, {gridZ} on z) exceeds the hardware limit of {MaxGridDimY} on gridDim.y and " +
                "gridDim.z. The launch site must clamp the axis and the kernel must grid-stride over the remainder.");
    }

    private unsafe void LaunchKernel3D(IntPtr kernel, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, IntPtr[] args, uint sharedMem = 0)
    {
        LaunchKernel3DOnStream(kernel, gridX, gridY, gridZ, blockX, blockY, blockZ, args, _stream, sharedMem);
    }

    private unsafe void LaunchKernel3D(IntPtr kernel, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, void** args, uint sharedMem = 0)
    {
        EnsureLaunchableGrid(gridY, gridZ, "hipModuleLaunchKernel (3D)");
        GpuLaunchProbe.OnLaunch();
        var result = HipNativeBindings.hipModuleLaunchKernel(
            kernel, gridX, gridY, gridZ, blockX, blockY, blockZ,
            sharedMem, _stream, (IntPtr)args, IntPtr.Zero);
        HipNativeBindings.CheckError(result, "hipModuleLaunchKernel");
    }

    private unsafe void LaunchKernel3DOnStream(IntPtr kernel, uint gridX, uint gridY, uint gridZ, uint blockX, uint blockY, uint blockZ, IntPtr[] args, IntPtr stream, uint sharedMem = 0)
    {
        EnsureLaunchableGrid(gridY, gridZ, "hipModuleLaunchKernel (3D)");
        fixed (IntPtr* argsPtr = args)
        {
            // HIP driver API calls are required for kernel dispatch.
            GpuLaunchProbe.OnLaunch();
            var result = HipNativeBindings.hipModuleLaunchKernel(
                kernel, gridX, gridY, gridZ, blockX, blockY, blockZ,
                sharedMem, stream, (IntPtr)argsPtr, IntPtr.Zero);
            HipNativeBindings.CheckError(result, "hipModuleLaunchKernel");
        }
    }

    private unsafe void ExecuteFusedGemm(string kernelName, IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, IGpuBuffer output, int M, int N, int K)
    {
        ExecuteFusedGemmOnStream(kernelName, A, B, bias, output, M, N, K, _stream, synchronize: true);
    }

    private unsafe void ExecuteFusedGemmOnStream(string kernelName, IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, IGpuBuffer output, int M, int N, int K, IntPtr stream, bool synchronize)
    {
        if (!_kernelCache.TryGetValue(kernelName, out var kernel))
            throw new GpuCapabilityUnavailableException($"HIP fused kernel not found: {kernelName}");

        // 128x128 CTA tile with 16x16 thread block (8x8 register blocking per thread)
        const int BM = 128;
        const int BN = 128;
        const int BLOCK_DIM = 16;
        uint gridX = (uint)((N + BN - 1) / BN);
        uint gridY = (uint)((M + BM - 1) / BM);

        IntPtr aHandle = A.Handle, bHandle = B.Handle, biasHandle = bias.Handle, outHandle = output.Handle;
        var args = new IntPtr[]
        {
            (IntPtr)(&aHandle),
            (IntPtr)(&bHandle),
            (IntPtr)(&biasHandle),
            (IntPtr)(&outHandle),
            (IntPtr)(&M),
            (IntPtr)(&N),
            (IntPtr)(&K)
        };

        // HIP kernel launch uses unmanaged interop with the driver API.
        LaunchKernel2DOnStream(kernel, gridX, gridY, BLOCK_DIM, BLOCK_DIM, args, stream);
        if (synchronize)
        {
            // HIP stream synchronization requires unmanaged interop.
            var syncResult = HipNativeBindings.hipStreamSynchronize(stream);
            HipNativeBindings.CheckError(syncResult, "hipStreamSynchronize");
        }
    }

    #region Memory Management

    internal int ResolvePooledAllocationCapacity(int requestedSize, int elementSizeBytes)
    {
        if (requestedSize <= 0 || _bufferPool is null || (_memoryAccount is not null && _memoryAccount.LimitBytes is not null))
        {
            return requestedSize;
        }

        int rounded = _bufferPool.RoundUpToBucketCapacity(requestedSize);
        if (rounded <= requestedSize)
        {
            return requestedSize;
        }

        long roundedBytes = (long)rounded * elementSizeBytes;
        if (roundedBytes <= 0 || roundedBytes > MaxBufferAllocBytes)
        {
            return requestedSize;
        }

        // Last, since it reserves the padding.
        return ModelGpuMemory.TryReservePadding((long)(rounded - requestedSize) * elementSizeBytes) ? rounded : requestedSize;
    }

    public unsafe IGpuBuffer AllocateBuffer([ReadOnlyOperand] float[] data)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
        {
            using var admission = modelMemory.Begin(BufferAllocationDiagnostics.Primitive32Bytes(data));
            return admission.Complete(AllocateBuffer(data));
        }
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
        {
            using var request = BufferAllocationDiagnostics.Begin("HIP", BufferAllocationDiagnostics.Primitive32Bytes(data));
            return request.Complete(AllocateBuffer(data));
        }
        IntPtr devicePtr = IntPtr.Zero;
        var size = (UIntPtr)((ulong)data.Length * sizeof(float));
        // Issue #285: per-allocation cap check before hipMalloc.
        GpuBufferSizeGuard.EnsureFits("HIP", (long)data.Length * sizeof(float), MaxBufferAllocBytes, DeviceName);
        InferenceWorkspaceDemandScope.BeforeAllocation(this, data.Length);

        GpuLaunchProbe.OnUpload(data, sizeof(float), GpuBackendType.Hip);

        DrainCollectedBuffers();
        if (_bufferPool.TryRentForBackend(data.Length, this, out var pooled) && pooled != null)
        {
            pooled.ReclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)data.Length * sizeof(float));
            fixed (float* dataPtr = data)
            {
                var result = HipNativeBindings.hipMemcpy(
                    pooled.Handle,
                    (IntPtr)dataPtr,
                    size,
                    HipMemcpyKind.HostToDevice); // lgtm[cs/call-to-unmanaged-code] HIP interop requires native driver calls.
                HipNativeBindings.CheckError(result, "hipMemcpy H2D");
            }

            return pooled;
        }

        int physicalCapacity = ResolvePooledAllocationCapacity(data.Length, sizeof(float));
        var allocSize = (UIntPtr)((ulong)physicalCapacity * sizeof(float));
        var allocResult = HipMallocReclaiming(ref devicePtr, allocSize, out long reclaimEpoch); // lgtm[cs/call-to-unmanaged-code] HIP interop requires native driver calls.
        if (allocResult == HipError.ErrorOutOfMemory && physicalCapacity > data.Length)
        {
            physicalCapacity = data.Length;
            allocSize = size;
            allocResult = HipMallocReclaiming(ref devicePtr, allocSize, out reclaimEpoch);
        }
        HipNativeBindings.CheckError(allocResult, "hipMalloc");

        // Copy data to device
        try
        {
            fixed (float* dataPtr = data)
            {
                var copyResult = HipNativeBindings.hipMemcpy(
                    devicePtr,
                    (IntPtr)dataPtr,
                    size,
                    HipMemcpyKind.HostToDevice); // lgtm[cs/call-to-unmanaged-code] HIP interop requires native driver calls.
                HipNativeBindings.CheckError(copyResult, "hipMemcpy H2D");
            }
        }
        catch
        {
            HipNativeBindings.hipFree(devicePtr);
            DeviceMemoryAccount.SettleAdmission();
            DeviceMemoryReclaim.OnDeviceRelease((long)(ulong)allocSize, reclaimEpoch);
            throw;
        }

        return new HipGpuBuffer(devicePtr, data.Length, this, ReturnBufferToPool, _memoryAccount, capacity: physicalCapacity) { ReclaimEpoch = reclaimEpoch };
    }

    /// <summary>
    /// hipMalloc that first runs the frees queued by collected buffers, and on out-of-memory collects unreachable
    /// buffers, runs their frees, drains the pool and retries once (see <see cref="DeviceMemoryReclaim"/>).
    /// </summary>
    // Returns the buffers the GC collected to the pool before renting, so a steady loop reuses them at once instead of
    // only when a pool miss drains the queue.
    private static void DrainCollectedBuffers()
    {
        // Imported DLPack memory whose tensor was finalized: the producer gets it back behind our queued work.
        if (!PendingExternalReleases.IsEmpty) DrainPendingExternalReleases();
        if (!HipGpuBuffer.PendingFrees.IsEmpty)
        {
            // A collected buffer re-enters the pool without the implicit device synchronization hipFree performed. On
            // one in-order stream the next use is ordered after every earlier one; once a caller has its own streams,
            // queued work there may still be reading it, so wait for the device before anything can rent it again.
            if (HipGpuBuffer.SecondaryStreamsInUse)
                HipNativeBindings.CheckError(HipNativeBindings.hipDeviceSynchronize(), "hipDeviceSynchronize");
            HipGpuBuffer.PendingFrees.Drain();
        }
        // After the buffer frees, so an abandoned backend's own buffers are back before its pool is torn down.
        DrainPendingAbandonedBackends();
    }

    // reclaimEpoch: the epoch the allocation's charge is counted in (DeviceMemoryReclaim.OnDeviceRelease).
    private HipError HipMallocReclaiming(ref IntPtr devicePtr, UIntPtr sizeBytes, out long reclaimEpoch)
    {
        reclaimEpoch = -1;
        DrainCollectedBuffers();
        // Past this process's GpuMemoryBudget, after releasing what the driver-OOM path below releases: the driver's
        // own out-of-memory result, so every caller handles it as one.
        if (!_memoryAccount.TryAdmit((long)(ulong)sizeBytes, () =>
            {
                DeviceMemoryReclaim.CollectUnreachable();
                DrainCollectedBuffers();
                _bufferPool.DrainAll();
            }, out _))
            return HipError.ErrorOutOfMemory;
        var result = HipNativeBindings.hipMalloc(ref devicePtr, sizeBytes); // lgtm[cs/call-to-unmanaged-code] HIP interop requires native driver calls.
        if (result == HipError.Success) reclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)(ulong)sizeBytes);
        if (result != HipError.ErrorOutOfMemory)
        {
            if (result != HipError.Success) DeviceMemoryAccount.SettleAdmission();   // admitted, not allocated
            return result;
        }
        DeviceMemoryReclaim.CollectUnreachable();
        DrainCollectedBuffers();
        _bufferPool.DrainAll();
        result = HipNativeBindings.hipMalloc(ref devicePtr, sizeBytes); // lgtm[cs/call-to-unmanaged-code] HIP interop requires native driver calls.
        // Charged like a first-try success: its dispose credits the same bytes back.
        if (result == HipError.Success) reclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)(ulong)sizeBytes);
        else DeviceMemoryAccount.SettleAdmission();   // admitted, not allocated
        return result;
    }

    /// <inheritdoc/>
    // Every element type has a device representation here: HIP C has all of them natively.
    public bool SupportsElementType(GpuElementType type)
        => type != GpuElementType.Unspecified && Enum.IsDefined(typeof(GpuElementType), type);

    /// <inheritdoc/>
    public IGpuBuffer AllocateBuffer(int size, GpuElementType type) => GpuTypedAllocation.Allocate(this, size, type);

    public IGpuBuffer AllocateBuffer(int size)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateBuffer(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("HIP", (long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateBuffer(state.Item2));
        IntPtr devicePtr = IntPtr.Zero;
        var sizeBytes = (UIntPtr)((ulong)size * sizeof(float));
        // Issue #285: per-allocation cap check before hipMalloc.
        GpuBufferSizeGuard.EnsureFits("HIP", (long)size * sizeof(float), MaxBufferAllocBytes, DeviceName);
        InferenceWorkspaceDemandScope.BeforeAllocation(this, size);


        DrainCollectedBuffers();
        if (_bufferPool.TryRentForBackend(size, this, out var pooled) && pooled != null)
        {
            pooled.ReclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)size * sizeof(float));
            var zeroResult = HipNativeBindings.hipMemset(pooled.Handle, 0, sizeBytes); // lgtm[cs/call-to-unmanaged-code] HIP interop requires native driver calls.
            HipNativeBindings.CheckError(zeroResult, "hipMemset");
            return pooled;
        }

        int physicalCapacity = ResolvePooledAllocationCapacity(size, sizeof(float));
        var allocBytes = (UIntPtr)((ulong)physicalCapacity * sizeof(float));
        var allocResult = HipMallocReclaiming(ref devicePtr, allocBytes, out long reclaimEpoch); // lgtm[cs/call-to-unmanaged-code] HIP interop requires native driver calls.
        if (allocResult == HipError.ErrorOutOfMemory && physicalCapacity > size)
        {
            physicalCapacity = size;
            allocBytes = sizeBytes;
            allocResult = HipMallocReclaiming(ref devicePtr, allocBytes, out reclaimEpoch);
        }
        HipNativeBindings.CheckError(allocResult, "hipMalloc");

        // Zero-initialize
        try
        {
            var memsetResult = HipNativeBindings.hipMemset(devicePtr, 0, sizeBytes); // lgtm[cs/call-to-unmanaged-code] HIP interop requires native driver calls.
            HipNativeBindings.CheckError(memsetResult, "hipMemset");
        }
        catch
        {
            HipNativeBindings.hipFree(devicePtr);
            DeviceMemoryAccount.SettleAdmission();
            DeviceMemoryReclaim.OnDeviceRelease((long)(ulong)allocBytes, reclaimEpoch);
            throw;
        }

        return new HipGpuBuffer(devicePtr, size, this, ReturnBufferToPool, _memoryAccount, capacity: physicalCapacity) { ReclaimEpoch = reclaimEpoch };
    }

    /// <summary>
    /// Allocates an uninitialized device buffer for kernels that overwrite every element.
    /// </summary>
    public IGpuBuffer AllocateBufferUninitialized(int size)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateBufferUninitialized(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("HIP", (long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateBufferUninitialized(state.Item2));
        IntPtr devicePtr = IntPtr.Zero;
        long sizeInBytes = (long)size * sizeof(float);
        GpuBufferSizeGuard.EnsureFits("HIP", sizeInBytes, MaxBufferAllocBytes, DeviceName);
        InferenceWorkspaceDemandScope.BeforeAllocation(this, size);

        var sizeBytes = (UIntPtr)sizeInBytes;

        DrainCollectedBuffers();
        if (_bufferPool.TryRentForBackend(size, this, out var pooled) && pooled != null)
        {
            pooled.ReclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation(sizeInBytes);
            return pooled;
        }

        int physicalCapacity = ResolvePooledAllocationCapacity(size, sizeof(float));
        var allocBytes = (UIntPtr)((ulong)physicalCapacity * sizeof(float));
        var allocResult = HipMallocReclaiming(ref devicePtr, allocBytes, out long reclaimEpoch); // lgtm[cs/call-to-unmanaged-code] HIP interop requires native driver calls.
        if (allocResult == HipError.ErrorOutOfMemory && physicalCapacity > size)
        {
            physicalCapacity = size;
            allocBytes = sizeBytes;
            allocResult = HipMallocReclaiming(ref devicePtr, allocBytes, out reclaimEpoch);
        }
        HipNativeBindings.CheckError(allocResult, "hipMalloc");
        return new HipGpuBuffer(devicePtr, size, this, ReturnBufferToPool, _memoryAccount, capacity: physicalCapacity) { ReclaimEpoch = reclaimEpoch };
    }

    public float[] DownloadBuffer(IGpuBuffer buffer)
    {
        GpuFloatLayout.Require(buffer, nameof(DownloadBuffer));
        var hipBuffer = (HipGpuBuffer)buffer;
        float[] result = new float[hipBuffer.Size];
        DownloadBuffer(buffer, result);
        return result;
    }

    public unsafe void DownloadBuffer(IGpuBuffer buffer, float[] destination)
    {
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (destination is null) throw new ArgumentNullException(nameof(destination));
        GpuFloatLayout.Require(buffer, nameof(DownloadBuffer));
        var hipBuffer = (HipGpuBuffer)buffer;
        if (hipBuffer.Handle == IntPtr.Zero)
            throw new ObjectDisposedException(nameof(buffer), "GPU buffer was released before its download.");
        if (destination.Length < hipBuffer.Size)
            throw new ArgumentException("Destination array is too small.", nameof(destination));
        if (hipBuffer.Size == 0) return;
        GpuLaunchProbe.OnReadback((long)buffer.Size * sizeof(float), GpuBackendType.Hip);
        var size = (UIntPtr)((ulong)hipBuffer.Size * sizeof(float));

        fixed (float* destPtr = destination)
        {
            var result = HipNativeBindings.hipMemcpy(
                (IntPtr)destPtr,
                hipBuffer.Handle,
                size,
                HipMemcpyKind.DeviceToHost);
            HipNativeBindings.CheckError(result, "hipMemcpy D2H");
        }
    }

    public unsafe byte[] DownloadByteBuffer(IGpuBuffer buffer, int byteCount)
    {
        if (buffer is null)
            throw new ArgumentNullException(nameof(buffer));
        if (byteCount < 0)
            throw new ArgumentOutOfRangeException(nameof(byteCount), "Byte count must be non-negative.");
        if (byteCount > buffer.SizeInBytes)
            throw new ArgumentException($"Requested byte count ({byteCount}) exceeds buffer capacity ({buffer.SizeInBytes}).", nameof(byteCount));
        GpuLaunchProbe.OnReadback(byteCount, GpuBackendType.Hip);

        var resultBytes = new byte[byteCount];
        if (byteCount == 0)
            return resultBytes;

        fixed (byte* destPtr = resultBytes)
        {
            var result = HipNativeBindings.hipMemcpy(
                (IntPtr)destPtr,
                buffer.Handle,
                (UIntPtr)byteCount,
                HipMemcpyKind.DeviceToHost);
            HipNativeBindings.CheckError(result, "hipMemcpy D2H (byte buffer)");
        }

        return resultBytes;
    }

    public unsafe void UploadByteBuffer(IGpuBuffer buffer, byte[] data)
    {
        if (buffer is null)
            throw new ArgumentNullException(nameof(buffer));
        if (data is null)
            throw new ArgumentNullException(nameof(data));
        if (data.LongLength > buffer.SizeInBytes)
            throw new ArgumentException($"Host data ({data.Length} bytes) exceeds buffer capacity ({buffer.SizeInBytes} bytes).", nameof(data));
        if (data.Length == 0)
            return;
        GpuLaunchProbe.OnUpload(data, sizeof(byte), GpuBackendType.Hip);

        fixed (byte* srcPtr = data)
        {
            var result = HipNativeBindings.hipMemcpy(
                buffer.Handle,
                (IntPtr)srcPtr,
                (UIntPtr)data.Length,
                HipMemcpyKind.HostToDevice);
            HipNativeBindings.CheckError(result, "hipMemcpy H2D (byte buffer)");
        }
    }

    #endregion

    #region GEMM Operations

    public unsafe void Gemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
        if (TryServingDecodeGemv(A, B, C, M, N, K, transB: false, alpha, beta))
            return;
        if (TryExecuteHipBlasGemm(A, B, C, M, N, K, alpha, beta))
        {
            return;
        }

        // CLBlast's indirect GEMM, the kernel OpenCL runs on this GPU: up to 8x the kernels below on the shapes it takes (#1266).
        if (ShouldUseClBlastIndirectGemm(M, N, K) && TryExecuteClBlastIndirectGemm(A, B, C, M, N, K, alpha, beta))
        {
            HipNativeBindings.CheckError(HipNativeBindings.hipStreamSynchronize(_stream), "hipStreamSynchronize");
            return;
        }

        var bufferA = (HipGpuBuffer)A;
        var bufferB = (HipGpuBuffer)B;
        var bufferC = (HipGpuBuffer)C;

        // CDNA: the tuned MFMA GEMM (shape tiers, fixed-order split-K, XCD swizzle; #1747 step D).
        if (TryTunedMfmaGemm(MatrixCoreGemmInput.Float32, A, B, C, M, N, K, alpha, beta, _stream, synchronize: true))
            return;

        // Select kernel based on architecture and matrix size
        IntPtr kernel = SelectGemmKernel(M, N, K);

        if (kernel == IntPtr.Zero)
        {
            // Fallback to CPU (should not happen if initialized properly)
            throw new InvalidOperationException("No suitable GEMM kernel available");
        }

        // Calculate grid/block dimensions based on kernel type
        GemmKernelType kernelType = GetKernelType(kernel);

        int tileM, tileN, blockSize;
        switch (kernelType)
        {
            case GemmKernelType.Mfma:
                // MFMA: 64x64 workgroup tiles, 256 threads (2 x 2 waves of 64, one 32x32 tile each)
                tileM = HipMfmaKernel.MfmaTile;
                tileN = HipMfmaKernel.MfmaTile;
                blockSize = 256;
                break;
            case GemmKernelType.RdnaWave32:
                // RDNA wave32: 32x32 tiles, 256 threads
                tileM = 32;
                tileN = 32;
                blockSize = 256;
                break;
            case GemmKernelType.Scalar:
            default:
                // Scalar: 16x16 tiles, 256 threads
                tileM = 16;
                tileN = 16;
                blockSize = 256;
                break;
        }

        uint gridDimX = (uint)((M + tileM - 1) / tileM);
        uint gridDimY = (uint)((N + tileN - 1) / tileN);

        // Prepare kernel arguments using stackalloc (zero GCHandle overhead)
        var argA = bufferA.Handle;
        var argB = bufferB.Handle;
        var argC = bufferC.Handle;

        void** args = stackalloc void*[8];
        args[0] = &argA;
        args[1] = &argB;
        args[2] = &argC;
        args[3] = &M;
        args[4] = &N;
        args[5] = &K;
        args[6] = &alpha;
        args[7] = &beta;

        GpuLaunchProbe.OnLaunch();
        var result = HipNativeBindings.hipModuleLaunchKernel(
            kernel,
            gridDimX, gridDimY, 1,
            (uint)blockSize, 1, 1,
            0, _stream,
            (IntPtr)args,
            IntPtr.Zero);
        HipNativeBindings.CheckError(result, "hipModuleLaunchKernel");

        // Synchronize
        var syncResult = HipNativeBindings.hipStreamSynchronize(_stream);
        HipNativeBindings.CheckError(syncResult, "hipStreamSynchronize");
    }

    /// <inheritdoc/>
    public unsafe void MatMulTransposed(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
        if (TryServingDecodeGemv(A, B, C, M, N, K, transB: true, alpha, beta))
            return;
        if (!HipBlasReady)
        {
            // No vendor BLAS: route through Gemm with a materialized
            // transpose (slower fallback; the win exists when hipBLAS is
            // present which is the common case on supported AMD GPUs).
            using var bT = TransposeBufferRowMajor(B, N, K);
            Gemm(A, bT, C, M, N, K, alpha, beta);
            return;
        }

        var bufferA = (HipGpuBuffer)A;
        var bufferB = (HipGpuBuffer)B;
        var bufferC = (HipGpuBuffer)C;
        float alphaVal = alpha;
        float betaVal = beta;

        // Row-major C[M,N] = A[M,K] · Bᵀ. Same column-major derivation
        // as the CUDA path: cuBLAS/rocBLAS compute C_col[N,M] = B_col[K,N]ᵀ
        // · A_col[K,M] where the row-major buffers reinterpret as the
        // column-major matrices noted in the comments. Earlier version
        // had transA/transB swapped — swap restored.
        var status = HipBlasNative.hipblasSgemm(
            _hipblasHandle,
            HipBlasNative.HipBlasOperation.Transpose,   // op(my B) → N×K
            HipBlasNative.HipBlasOperation.None,        // op(my A) → K×M
            N, M, K,
            ref alphaVal,
            bufferB.Handle, K,                          // lda = K
            bufferA.Handle, K,                          // ldb = K
            ref betaVal,
            bufferC.Handle, N);                         // ldc = N
        if (status != HipBlasNative.HipBlasStatus.Success)
            throw new InvalidOperationException($"hipblasSgemm(MatMulTransposed) failed: {status}");

        // Match Gemm's synchronous contract: callers expect C ready on
        // return, not in-flight on the stream.
        var syncResult = HipNativeBindings.hipStreamSynchronize(_stream);
        HipNativeBindings.CheckError(syncResult, "hipStreamSynchronize (hipBLAS MatMulTransposed)");
    }

    /// <summary>Materialize a row-major [N, K] buffer as a transposed
    /// row-major [K, N] copy via the existing Gemm fallback. Slow path
    /// used only when hipBLAS isn't available.</summary>
    private IGpuBuffer TransposeBufferRowMajor(IGpuBuffer src, int rows, int cols)
    {
        var dst = AllocateBuffer(rows * cols);
        Transpose(src, dst, rows, cols);
        return dst;
    }

    private bool TryExecuteHipBlasGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha, float beta)
    {
        if (!HipBlasReady)
        {
            return false;
        }

        if (!ShouldUseVendorGemm(M, N, K))
        {
            return false;
        }

        var bufferA = (HipGpuBuffer)A;
        var bufferB = (HipGpuBuffer)B;
        var bufferC = (HipGpuBuffer)C;

        float alphaVal = alpha;
        float betaVal = beta;

        // hipBLAS uses column-major; swap A/B and M/N so C^T = B^T * A^T for row-major inputs.
        var status = HipBlasNative.hipblasSgemm(
            _hipblasHandle,
            HipBlasNative.HipBlasOperation.None,
            HipBlasNative.HipBlasOperation.None,
            N, M, K,
            ref alphaVal,
            bufferB.Handle, N,
            bufferA.Handle, K,
            ref betaVal,
            bufferC.Handle, N); // lgtm[cs/call-to-unmanaged-code] HIP BLAS uses native bindings.

        if (status != HipBlasNative.HipBlasStatus.Success)
        {
            if (EnableDiagnostics)
            {
                Console.WriteLine($"hipBLAS SGEMM failed with status: {status}");
            }
            return false;
        }

        var syncResult = HipNativeBindings.hipStreamSynchronize(_stream); // lgtm[cs/call-to-unmanaged-code] HIP interop requires native driver calls.
        HipNativeBindings.CheckError(syncResult, "hipStreamSynchronize (hipBLAS)");
        return true;
    }

    private IntPtr SelectGemmKernel(int M, int N, int K)
    {
        // Select kernel based on architecture - use the recommended kernel from HipMfmaKernel
        string recommendedKernel = HipMfmaKernel.GetRecommendedKernel(_architecture);

        if (_kernelCache.TryGetValue(recommendedKernel, out var kernel))
            return kernel;

        // Fallback order: try scalar first (works everywhere), then RDNA wave32, then MFMA
        if (_kernelCache.TryGetValue("scalar_gemm_f32", out var scalarKernel))
            return scalarKernel;

        if (_kernelCache.TryGetValue("rdna_gemm_wave32", out var rdnaKernel))
            return rdnaKernel;

        if (_kernelCache.TryGetValue("mfma_gemm_f32", out var mfmaKernel))
            return mfmaKernel;

        return IntPtr.Zero;
    }

    /// <summary>
    /// Gets the kernel type for the currently selected kernel.
    /// </summary>
    private GemmKernelType GetKernelType(IntPtr kernel)
    {
        if (_kernelCache.TryGetValue("mfma_gemm_f32", out var mfmaKernel) && kernel == mfmaKernel)
            return GemmKernelType.Mfma;
        if (_kernelCache.TryGetValue("mfma_gemm_f16", out var mfmaF16Kernel) && kernel == mfmaF16Kernel)
            return GemmKernelType.Mfma;
        if (_kernelCache.TryGetValue("rdna_gemm_wave32", out var rdnaKernel) && kernel == rdnaKernel)
            return GemmKernelType.RdnaWave32;
        if (_kernelCache.TryGetValue("scalar_gemm_f32", out var scalarKernel) && kernel == scalarKernel)
            return GemmKernelType.Scalar;

        return GemmKernelType.Scalar;  // Default to scalar dimensions
    }

    private enum GemmKernelType
    {
        Mfma,       // 64x64 workgroup tiles, 256 threads
        RdnaWave32, // 32x32 tiles, 256 threads
        Scalar      // 16x16 tiles, 256 threads
    }

    public IGpuBuffer MatMul(IGpuBuffer A, IGpuBuffer B, int M, int N, int K)
    {
        var C = AllocateBuffer(M * N);
        Gemm(A, B, C, M, N, K, 1.0f, 0.0f);
        return C;
    }

    public unsafe void BatchedGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, int batchCount, float alpha = 1.0f, float beta = 0.0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)batchCount * M * K, ref B, (long)batchCount * K * N);
        if (batchCount <= 0)
            throw new ArgumentException("Batch count must be positive", nameof(batchCount));

        if (!_kernelCache.TryGetValue("batched_gemm", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: batched_gemm");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            IntPtr _p2 = C.Handle;
            void** args = stackalloc void*[9];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &M;
            args[4] = &N;
            args[5] = &K;
            args[6] = &batchCount;
            args[7] = &alpha;
            args[8] = &beta;


            // 3D grid: (N tiles, M tiles, batches) — must match BATCHED_TILE_SIZE in kernel
            const int tileSize = 16;
            uint gridX = (uint)((N + tileSize - 1) / tileSize);
            uint gridY = (uint)((M + tileSize - 1) / tileSize);
            uint gridZ = (uint)Math.Min((long)batchCount, MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, (uint)tileSize, (uint)tileSize, 1, args);
            Synchronize();
            }
    }

    #endregion

    #region Fused Operations

    public IGpuBuffer GemmBiasRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
    {
        IGpuBuffer? temp = null;
        IGpuBuffer? output = null;
        try
        {
            temp = GemmBias(A, B, bias, M, N, K);
            output = AllocateBuffer(M * N);
            Relu(temp, output, M * N);
            Synchronize(); // Ensure stream completes before returning buffer
            temp.Dispose();
            return output;
        }
        catch
        {
            output?.Dispose();
            temp?.Dispose();
            throw;
        }
    }

    public IGpuBuffer GemmBiasGelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
    {
        IGpuBuffer? temp = null;
        IGpuBuffer? output = null;
        try
        {
            temp = GemmBias(A, B, bias, M, N, K);
            output = AllocateBuffer(M * N);
            Gelu(temp, output, M * N);
            Synchronize();
            temp.Dispose();
            return output;
        }
        catch
        {
            output?.Dispose();
            temp?.Dispose();
            throw;
        }
    }

    public IGpuBuffer GemmBiasSigmoid(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
    {
        IGpuBuffer? temp = null;
        IGpuBuffer? output = null;
        try
        {
            temp = GemmBias(A, B, bias, M, N, K);
            output = AllocateBuffer(M * N);
            Sigmoid(temp, output, M * N);
            Synchronize();
            temp.Dispose();
            return output;
        }
        catch
        {
            output?.Dispose();
            temp?.Dispose();
            throw;
        }
    }

    public IGpuBuffer GemmBiasTanh(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
    {
        IGpuBuffer? temp = null;
        IGpuBuffer? output = null;
        try
        {
            temp = GemmBias(A, B, bias, M, N, K);
            output = AllocateBuffer(M * N);
            Tanh(temp, output, M * N);
            Synchronize();
            temp.Dispose();
            return output;
        }
        catch
        {
            output?.Dispose();
            temp?.Dispose();
            throw;
        }
    }

    public IGpuBuffer GemmBias(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
    {
        // Use optimized GEMM (hipBLAS/tiled) + in-place bias add (no self-copy since A==C is handled)
        var output = MatMul(A, B, M, N, K);
        BiasAddInPlace(output, bias, M, N);
        return output;
    }

    public IGpuBuffer GemmBiasSwish(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
    {
        IGpuBuffer? temp = null;
        IGpuBuffer? output = null;
        try
        {
            temp = GemmBias(A, B, bias, M, N, K);
            output = AllocateBuffer(M * N);
            Silu(temp, output, M * N);
            Synchronize();
            temp.Dispose();
            return output;
        }
        catch
        {
            output?.Dispose();
            temp?.Dispose();
            throw;
        }
    }

    public unsafe IGpuBuffer GemmBiasLeakyRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K, float alpha = 0.01f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
        var output = AllocateBuffer(M * N);

        if (!_kernelCache.TryGetValue("gemm_bias_leaky_relu", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: gemm_bias_leaky_relu");

        const int BM = 128;
        const int BN = 128;
        uint gridX = (uint)((N + BN - 1) / BN);
        uint gridY = (uint)((M + BM - 1) / BM);

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            IntPtr _p2 = bias.Handle;
            IntPtr _p3 = output.Handle;
            void** args = stackalloc void*[8];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &M;
            args[5] = &N;
            args[6] = &K;
            args[7] = &alpha;


            LaunchKernel2D(krnl, gridX, gridY, 16, 16, args);
            Synchronize();
            }

        return output;
    }

    /// <summary>
    /// In-place bias add — skips the D2D copy when the output buffer already contains the data.
    /// </summary>
    private unsafe void BiasAddInPlace(IGpuBuffer output, IGpuBuffer bias, int M, int N)
    {
        if (!_kernelCache.TryGetValue("bias_add", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: bias_add");

            {
            IntPtr _p0 = output.Handle;
            IntPtr _p1 = bias.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &M;
            args[3] = &N;


            // 2D grid: gridX covers columns, gridY covers rows
            // Eliminates ~20-cycle integer division from idx % cols in the kernel
            uint gridX = (uint)(N + DefaultBlockSize - 1) / DefaultBlockSize;
            uint gridY = (uint)M;
            LaunchKernel2D(krnl, gridX, gridY, DefaultBlockSize, 1, args);
            Synchronize();
            }
    }

    public unsafe void BiasAdd(IGpuBuffer A, IGpuBuffer bias, IGpuBuffer C, int M, int N)
    {
        if (!_kernelCache.TryGetValue("bias_add", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: bias_add");

        // Copy A to C only when they are different buffers (bias_add is in-place)
        if (A.Handle != C.Handle)
        {
            var size = (UIntPtr)(M * N * sizeof(float));
            var result = HipNativeBindings.hipMemcpy(C.Handle, A.Handle, size, HipMemcpyKind.DeviceToDevice);
            HipNativeBindings.CheckError(result, "hipMemcpy D2D");
            GpuLaunchProbe.OnLaunch();   // a device-to-device copy is GPU work
        }

            {
            IntPtr _p0 = C.Handle;
            IntPtr _p1 = bias.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &M;
            args[3] = &N;


            // 2D grid: gridX covers columns, gridY covers rows
            uint gridX = (uint)(N + DefaultBlockSize - 1) / DefaultBlockSize;
            uint gridY = (uint)M;
            LaunchKernel2D(krnl, gridX, gridY, DefaultBlockSize, 1, args);
            Synchronize();
            }
    }

    /// <summary>
    /// Adds bias to Conv2D output in NCHW format.
    /// Operation: output[b, c, h, w] += bias[c]
    /// </summary>
    public unsafe void Conv2DBiasAdd(IGpuBuffer output, IGpuBuffer bias, int batch, int channels, int spatialSize)
    {
        if (!_kernelCache.TryGetValue("conv2d_bias_add", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: conv2d_bias_add");

            {
            IntPtr _p0 = output.Handle;
            IntPtr _p1 = bias.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batch;
            args[3] = &channels;
            args[4] = &spatialSize;


            // 2D grid: x=spatial, y=batch*channels rows, clamped to the hardware's 65535; the kernel strides over the rest.
            uint gridX = (uint)((spatialSize + DefaultBlockSize - 1) / DefaultBlockSize);
            uint gridY = (uint)Math.Min((long)batch * channels, MaxGridDimY);
            LaunchKernel2D(krnl, gridX, gridY, DefaultBlockSize, 1, args);
            Synchronize();
            }
    }

    #endregion

    #region Element-wise Operations

    public void Add(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        LaunchBinaryOpAutoVec4("add_vectors", A, B, C, size);
    }
    public void AddRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => LaunchBinaryOpAutoVec4("add_relu", A, B, C, size);
    public void AddSigmoid(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => LaunchBinaryOpAutoVec4("add_sigmoid", A, B, C, size);
    public void AddGelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size) => LaunchBinaryOpAutoVec4("add_gelu", A, B, C, size);

    public void Subtract(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        LaunchBinaryOpAutoVec4("subtract_vectors", A, B, C, size);
    }

    public void Multiply(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        LaunchBinaryOpAutoVec4("multiply_vectors", A, B, C, size);
    }

    public void Divide(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        LaunchBinaryOpAutoVec4("divide_vectors", A, B, C, size);
    }

    public void Min(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        LaunchBinaryOpAutoVec4("min_vectors", A, B, C, size);
    }

    public void Max(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        LaunchBinaryOpAutoVec4("max_vectors", A, B, C, size);
    }

    public unsafe void Scale(IGpuBuffer A, IGpuBuffer B, float scalar, int size)
    {
        if (size % 4 == 0 && _kernelCache.TryGetValue("scale_vector_vec4", out var vec4Krnl))
        {
            int size4 = size / 4;
                {
                IntPtr _p0 = A.Handle;
                IntPtr _p1 = B.Handle;
                void** args = stackalloc void*[4];
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &scalar;
                args[3] = &size4;


                uint grid = (uint)((size4 + DefaultBlockSize - 1) / DefaultBlockSize);
                LaunchKernel(vec4Krnl, grid, DefaultBlockSize, args);
                Synchronize();
                }
            return;
        }

        if (!_kernelCache.TryGetValue("scale_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: scale_vector");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &scalar;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <summary>In-place multiply of every element of <paramref name="buffer"/> by the device-resident
    /// scalar at <paramref name="scalar"/>[0]. HIP counterpart of the CUDA scale_by_device_scalar.</summary>
    public unsafe void ScaleByDeviceScalar(IGpuBuffer buffer, IGpuBuffer scalar, int size)
    {
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (scalar is null) throw new ArgumentNullException(nameof(scalar));
        if (size <= 0) return;
        long requiredBytes = (long)size * sizeof(float);
        if (buffer.SizeInBytes < requiredBytes)
            throw new ArgumentException(
                $"ScaleByDeviceScalar requires {requiredBytes} bytes but buffer has {buffer.SizeInBytes}.", nameof(buffer));
        if (scalar.SizeInBytes < sizeof(float))
            throw new ArgumentException(
                $"ScaleByDeviceScalar requires a scalar buffer with at least {sizeof(float)} bytes.", nameof(scalar));
        if (!_kernelCache.TryGetValue("scale_by_device_scalar", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: scale_by_device_scalar");
        IntPtr bufPtr = buffer.Handle;
        IntPtr scalarPtr = scalar.Handle;
        int n = size;
        void** args = stackalloc void*[3];
        args[0] = &bufPtr;
        args[1] = &scalarPtr;
        args[2] = &n;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(kernel, grid, DefaultBlockSize, args);
        // Preserve the synchronous lifetime contract: the caller may free/reuse the device scalar
        // immediately after this returns, so the launch must complete before we return (matches ScaleVector).
        Synchronize();
    }

    public unsafe void StridedGather(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
    {
        if (count <= 0) return;
        if (offset < 0) throw new ArgumentOutOfRangeException(nameof(offset));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (offset + (count - 1) * stride >= src.Size) throw new ArgumentOutOfRangeException(nameof(count));
        if (count > dst.Size) throw new ArgumentOutOfRangeException(nameof(count));

        if (!_kernelCache.TryGetValue("strided_gather", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: strided_gather");

        IntPtr srcPtr = src.Handle;
        IntPtr dstPtr = dst.Handle;
        int off = offset, str = stride, cnt = count;
        void** args = stackalloc void*[5];
        args[0] = &srcPtr; args[1] = &dstPtr; args[2] = &off; args[3] = &str; args[4] = &cnt;
        uint grid = (uint)((count + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args);
        Synchronize();
    }

    public unsafe void StridedScatter(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
    {
        if (count <= 0) return;
        if (offset < 0) throw new ArgumentOutOfRangeException(nameof(offset));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (offset + (count - 1) * stride >= dst.Size) throw new ArgumentOutOfRangeException(nameof(count));
        if (count > src.Size) throw new ArgumentOutOfRangeException(nameof(count));

        if (!_kernelCache.TryGetValue("strided_scatter", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: strided_scatter");

        IntPtr srcPtr = src.Handle;
        IntPtr dstPtr = dst.Handle;
        int off = offset, str = stride, cnt = count;
        void** args = stackalloc void*[5];
        args[0] = &srcPtr; args[1] = &dstPtr; args[2] = &off; args[3] = &str; args[4] = &cnt;
        uint grid = (uint)((count + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args);
        Synchronize();
    }

    public void Power(IGpuBuffer A, IGpuBuffer B, float exponent, int size)
    {
        // Power uses same pattern as Scale
        if (!_kernelCache.TryGetValue("power_scalar", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: power_scalar");

        LaunchScalarOp(krnl, A, B, exponent, size);
    }

    private unsafe void LaunchScalarOp(IntPtr krnl, IGpuBuffer A, IGpuBuffer B, float scalar, int size)
    {
            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &scalar;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public void Abs(IGpuBuffer A, IGpuBuffer B, int size)
    {
        LaunchUnaryOpAutoVec4("abs_vector", A, B, size);
    }

    public void Exp(IGpuBuffer A, IGpuBuffer B, int size)
    {
        LaunchUnaryOpAutoVec4("exp_vector", A, B, size);
    }

    public void Exp2(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("exp2_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: exp2_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Exp10(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("exp10_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: exp10_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void ExpM1(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("expm1_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: expm1_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Log(IGpuBuffer A, IGpuBuffer B, int size)
    {
        LaunchUnaryOpAutoVec4("log_vector", A, B, size);
    }

    public void Log2(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("log2_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: log2_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Log1P(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("log1p_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: log1p_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Sqrt(IGpuBuffer A, IGpuBuffer B, int size)
    {
        LaunchUnaryOpAutoVec4("sqrt_vector", A, B, size);
    }

    public void Sign(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("sign_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: sign_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Relu(IGpuBuffer A, IGpuBuffer B, int size)
    {
        LaunchUnaryOpAutoVec4("relu", A, B, size);
    }

    public void Sigmoid(IGpuBuffer A, IGpuBuffer B, int size)
    {
        LaunchUnaryOpAutoVec4("sigmoid", A, B, size);
    }

    private unsafe void LaunchUnaryOp(IntPtr krnl, IGpuBuffer A, IGpuBuffer B, int size)
    {
            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[3];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <summary>
    /// Launches a unary op with automatic vec4 selection when size is divisible by 4.
    /// </summary>
    private unsafe void LaunchUnaryOpAutoVec4(string kernelName, IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (size % 4 == 0 && _kernelCache.TryGetValue(kernelName + "_vec4", out var vec4Krnl))
        {
            int size4 = size / 4;
                {
                IntPtr _p0 = A.Handle;
                IntPtr _p1 = B.Handle;
                void** args = stackalloc void*[3];
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &size4;
                uint grid = (uint)((size4 + DefaultBlockSize - 1) / DefaultBlockSize);
                LaunchKernel(vec4Krnl, grid, DefaultBlockSize, args);
                Synchronize();
                }
            return;
        }

        if (!_kernelCache.TryGetValue(kernelName, out var krnl))
            throw new GpuCapabilityUnavailableException($"HIP kernel not found: {kernelName}");
        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Tanh(IGpuBuffer A, IGpuBuffer B, int size)
    {
        LaunchUnaryOpAutoVec4("tanh_activation", A, B, size);
    }

    public void Gelu(IGpuBuffer A, IGpuBuffer B, int size)
    {
        LaunchUnaryOpAutoVec4("gelu", A, B, size);
    }

    public unsafe void LeakyRelu(IGpuBuffer A, IGpuBuffer B, float alpha, int size)
    {
        if (!_kernelCache.TryGetValue("leaky_relu", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: leaky_relu");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &alpha;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void LeakyReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float alpha, int size)
    {
        if (!_kernelCache.TryGetValue("leaky_relu_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: leaky_relu_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &alpha;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void Elu(IGpuBuffer A, IGpuBuffer B, float alpha, int size)
    {
        if (!_kernelCache.TryGetValue("elu", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: elu");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &alpha;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void EluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer output, IGpuBuffer gradInput, float alpha, int size)
    {
        if (!_kernelCache.TryGetValue("elu_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: elu_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = output.Handle;
            IntPtr _p3 = gradInput.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &alpha;
            args[5] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public void Swish(IGpuBuffer A, IGpuBuffer B, int size)
    {
        LaunchUnaryOpAutoVec4("swish", A, B, size);
    }

    public unsafe void SwishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("swish_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: swish_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public void Silu(IGpuBuffer A, IGpuBuffer B, int size)
    {
        // SiLU is the same as Swish
        Swish(A, B, size);
    }

    public void Mish(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("mish_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: mish_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Softplus(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("softplus_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: softplus_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Hardswish(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("hardswish_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hardswish_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public unsafe void Selu(IGpuBuffer A, IGpuBuffer B, float alpha, float scale, int size)
    {
        if (!_kernelCache.TryGetValue("selu_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: selu_vector");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &alpha;
            args[3] = &scale;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public void Hardsigmoid(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("hardsigmoid_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hardsigmoid_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public unsafe void Hardtanh(IGpuBuffer A, IGpuBuffer B, float minVal, float maxVal, int size)
    {
        if (!_kernelCache.TryGetValue("hardtanh_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hardtanh_vector");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &minVal;
            args[3] = &maxVal;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // SiLU backward uses SwishBackward since they're mathematically equivalent
    public void SiluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
    {
        SwishBackward(gradOutput, input, gradInput, size);
    }

    public unsafe void MishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("mish_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: mish_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void SoftplusBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("softplus_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: softplus_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void HardswishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("hardswish_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hardswish_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void SeluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float alpha, float scale, int size)
    {
        if (!_kernelCache.TryGetValue("selu_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: selu_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &alpha;
            args[4] = &scale;
            args[5] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void HardsigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("hardsigmoid_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hardsigmoid_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void HardtanhBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float minVal, float maxVal, int size)
    {
        if (!_kernelCache.TryGetValue("hardtanh_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hardtanh_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &minVal;
            args[4] = &maxVal;
            args[5] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void Relu6(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("relu6", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: relu6");
        IntPtr _p0 = A.Handle; IntPtr _p1 = B.Handle;
        void** args = stackalloc void*[3]; args[0] = &_p0; args[1] = &_p1; args[2] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void Relu6Backward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("relu6_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: relu6_backward");
        IntPtr _p0 = gradOutput.Handle; IntPtr _p1 = input.Handle; IntPtr _p2 = gradInput.Handle;
        void** args = stackalloc void*[4]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void PRelu(IGpuBuffer input, IGpuBuffer alpha, IGpuBuffer output, int size, int alphaSize)
    {
        if (!_kernelCache.TryGetValue("prelu", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: prelu");
        IntPtr _p0 = input.Handle; IntPtr _p1 = alpha.Handle; IntPtr _p2 = output.Handle;
        void** args = stackalloc void*[5]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &size; args[4] = &alphaSize;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void PReluBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer alpha, IGpuBuffer gradInput, int size, int alphaSize)
    {
        if (!_kernelCache.TryGetValue("prelu_backward_input", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: prelu_backward_input");
        IntPtr _p0 = gradOutput.Handle; IntPtr _p1 = input.Handle; IntPtr _p2 = alpha.Handle; IntPtr _p3 = gradInput.Handle;
        void** args = stackalloc void*[6]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3; args[4] = &size; args[5] = &alphaSize;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void PReluBackwardAlpha(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradAlpha, int size, int alphaSize)
    {
        IntPtr _p0 = gradOutput.Handle; IntPtr _p1 = input.Handle; IntPtr _p2 = gradAlpha.Handle;
        void** args = stackalloc void*[5]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &size; args[4] = &alphaSize;

        if (GpuDeterminism.IsActive)
        {
            // Issue #382: per-alpha-channel thread scans size in strided order.
            if (!_kernelCache.TryGetValue("prelu_backward_alpha_deterministic", out var krnlD))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: prelu_backward_alpha_deterministic");
            uint gridD = (uint)((alphaSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnlD, gridD, DefaultBlockSize, args); Synchronize();
            return;
        }

        if (!_kernelCache.TryGetValue("prelu_backward_alpha", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: prelu_backward_alpha");
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void RRelu(IGpuBuffer input, IGpuBuffer noise, IGpuBuffer output, int size)
    {
        if (!_kernelCache.TryGetValue("rrelu", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: rrelu");
        IntPtr _p0 = input.Handle; IntPtr _p1 = noise.Handle; IntPtr _p2 = output.Handle;
        void** args = stackalloc void*[4]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void RReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer noise, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("rrelu_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: rrelu_backward");
        IntPtr _p0 = gradOutput.Handle; IntPtr _p1 = input.Handle; IntPtr _p2 = noise.Handle; IntPtr _p3 = gradInput.Handle;
        void** args = stackalloc void*[5]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3; args[4] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void Threshold(IGpuBuffer input, IGpuBuffer output, float threshold, float value, int size)
    {
        if (!_kernelCache.TryGetValue("threshold_forward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: threshold_forward");
        IntPtr _p0 = input.Handle; IntPtr _p1 = output.Handle;
        void** args = stackalloc void*[5]; args[0] = &_p0; args[1] = &_p1; args[2] = &threshold; args[3] = &value; args[4] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void SoftShrink(IGpuBuffer input, IGpuBuffer output, float lambda, int size)
    {
        if (!_kernelCache.TryGetValue("soft_shrink_forward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: soft_shrink_forward");
        IntPtr _p0 = input.Handle; IntPtr _p1 = output.Handle;
        void** args = stackalloc void*[4]; args[0] = &_p0; args[1] = &_p1; args[2] = &lambda; args[3] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void ThresholdBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float threshold, int size)
    {
        if (!_kernelCache.TryGetValue("threshold_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: threshold_backward");
        IntPtr _p0 = gradOutput.Handle; IntPtr _p1 = input.Handle; IntPtr _p2 = gradInput.Handle;
        void** args = stackalloc void*[5]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &threshold; args[4] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void ReciprocalBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("reciprocal_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: reciprocal_backward");
        IntPtr _p0 = gradOutput.Handle; IntPtr _p1 = input.Handle; IntPtr _p2 = gradInput.Handle;
        void** args = stackalloc void*[4]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void VarBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer mean, IGpuBuffer gradInput, int outerSize, int reduceSize)
    {
        if (!_kernelCache.TryGetValue("var_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: var_backward");
        int total = outerSize * reduceSize;
        IntPtr _p0 = gradOutput.Handle, _p1 = input.Handle, _p2 = mean.Handle, _p3 = gradInput.Handle;
        void** args = stackalloc void*[6]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3; args[4] = &outerSize; args[5] = &reduceSize;
        uint grid = (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void StdBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer mean, IGpuBuffer std, IGpuBuffer gradInput, int outerSize, int reduceSize)
    {
        if (!_kernelCache.TryGetValue("std_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: std_backward");
        int total = outerSize * reduceSize;
        IntPtr _p0 = gradOutput.Handle, _p1 = input.Handle, _p2 = mean.Handle, _p3 = std.Handle, _p4 = gradInput.Handle;
        void** args = stackalloc void*[7]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3; args[4] = &_p4; args[5] = &outerSize; args[6] = &reduceSize;
        uint grid = (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void MaskedFillBackward(IGpuBuffer gradOutput, IGpuBuffer mask, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("masked_fill_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: masked_fill_backward");
        IntPtr _p0 = gradOutput.Handle, _p1 = mask.Handle, _p2 = gradInput.Handle;
        void** args = stackalloc void*[4]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void WhereBackward(IGpuBuffer gradOutput, IGpuBuffer condition, IGpuBuffer gradX, IGpuBuffer gradY, int size)
    {
        if (!_kernelCache.TryGetValue("where_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: where_backward");
        IntPtr _p0 = gradOutput.Handle, _p1 = condition.Handle, _p2 = gradX.Handle, _p3 = gradY.Handle;
        void** args = stackalloc void*[5]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3; args[4] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void NormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer norm, IGpuBuffer gradInput, int outerSize, int reduceSize)
    {
        if (!_kernelCache.TryGetValue("norm_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: norm_backward");
        int total = outerSize * reduceSize;
        IntPtr _p0 = gradOutput.Handle, _p1 = input.Handle, _p2 = norm.Handle, _p3 = gradInput.Handle;
        void** args = stackalloc void*[6]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3; args[4] = &outerSize; args[5] = &reduceSize;
        uint grid = (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void LogSumExpBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer lse, IGpuBuffer gradInput, int outerSize, int reduceSize)
    {
        if (!_kernelCache.TryGetValue("logsumexp_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: logsumexp_backward");
        int total = outerSize * reduceSize;
        IntPtr _p0 = gradOutput.Handle, _p1 = input.Handle, _p2 = lse.Handle, _p3 = gradInput.Handle;
        void** args = stackalloc void*[6]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3; args[4] = &outerSize; args[5] = &reduceSize;
        uint grid = (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void AvgPool1D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride)
    {
        if (!_kernelCache.TryGetValue("avg_pool1d", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: avg_pool1d");
        int total = checked((int)((long)batch * channels * outLength));
        IntPtr _p0 = input.Handle, _p1 = output.Handle;
        void** args = stackalloc void*[8]; args[0] = &_p0; args[1] = &_p1; args[2] = &batch; args[3] = &channels; args[4] = &inLength; args[5] = &outLength; args[6] = &kernelSize; args[7] = &stride;
        uint grid = (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void MaxPool1D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride)
    {
        if (!_kernelCache.TryGetValue("max_pool1d", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: max_pool1d");
        int total = checked((int)((long)batch * channels * outLength));
        IntPtr _p0 = input.Handle, _p1 = output.Handle;
        void** args = stackalloc void*[8]; args[0] = &_p0; args[1] = &_p1; args[2] = &batch; args[3] = &channels; args[4] = &inLength; args[5] = &outLength; args[6] = &kernelSize; args[7] = &stride;
        uint grid = (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void BilinearUpsample2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inH, int inW, int outH, int outW)
    {
        if (!_kernelCache.TryGetValue("bilinear_upsample2d", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: bilinear_upsample2d");
        int total = checked((int)((long)batch * channels * outH * outW));
        IntPtr _p0 = input.Handle, _p1 = output.Handle;
        void** args = stackalloc void*[8]; args[0] = &_p0; args[1] = &_p1; args[2] = &batch; args[3] = &channels; args[4] = &inH; args[5] = &inW; args[6] = &outH; args[7] = &outW;
        uint grid = (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void ScatterMean(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output, IGpuBuffer counts, int sourceSize, int outputSize, int featureSize)
    {
        Fill(output, 0f, outputSize * featureSize);
        Fill(counts, 0f, outputSize);
        IntPtr sPtr = source.Handle, idxPtr = indices.Handle, oPtr = output.Handle, cPtr = counts.Handle;

        if (GpuDeterminism.IsActive)
        {
            // Issue #382: per (dstRow, col) output cell deterministic variant.
            if (!_kernelCache.TryGetValue("scatter_mean_activation_deterministic", out var k1d))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: scatter_mean_activation_deterministic");
            void** a1d = stackalloc void*[7];
            a1d[0] = &sPtr; a1d[1] = &idxPtr; a1d[2] = &oPtr; a1d[3] = &cPtr;
            a1d[4] = &sourceSize; a1d[5] = &outputSize; a1d[6] = &featureSize;
            const int blockSize = 16;
            uint gridDX = (uint)((featureSize + blockSize - 1) / blockSize);
            uint gridDY = (uint)((outputSize + blockSize - 1) / blockSize);
            LaunchKernel2D(k1d, gridDX, gridDY, (uint)blockSize, (uint)blockSize, a1d);
        }
        else
        {
            if (!_kernelCache.TryGetValue("scatter_mean", out var k1)) throw new GpuCapabilityUnavailableException("HIP kernel not found: scatter_mean");
            void** a1 = stackalloc void*[7]; a1[0] = &sPtr; a1[1] = &idxPtr; a1[2] = &oPtr; a1[3] = &cPtr; a1[4] = &sourceSize; a1[5] = &featureSize; a1[6] = &outputSize;
            LaunchKernel(k1, (uint)((sourceSize + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, a1);
        }

        if (!_kernelCache.TryGetValue("scatter_mean_divide", out var k2)) throw new GpuCapabilityUnavailableException("HIP kernel not found: scatter_mean_divide");
        // scatter_mean_divide expects flat output element count (kernel guards
        // `idx < outputSize` and indexes `output[idx]`), so pass outputSize *
        // featureSize as the flat element count. Pre-existing bug surfaced by
        // PR #390 review: prior code passed row count and dispatched only
        // `outputSize` work-items, normalizing just the first row.
        int outputFlat = outputSize * featureSize;
        void** a2 = stackalloc void*[4]; a2[0] = &oPtr; a2[1] = &cPtr; a2[2] = &outputFlat; a2[3] = &featureSize;
        LaunchKernel(k2, (uint)((outputFlat + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, a2); Synchronize();
    }

    public unsafe void L1Loss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numFeatures)
    {
        if (!_kernelCache.TryGetValue("l1_loss", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: l1_loss");
        IntPtr _p0 = predictions.Handle; IntPtr _p1 = targets.Handle; IntPtr _p2 = loss.Handle;
        void** args = stackalloc void*[5]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &batchSize; args[4] = &numFeatures;
        uint grid = (uint)((batchSize + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void HuberLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numFeatures, float delta)
    {
        if (batchSize <= 0 || numFeatures <= 0) return;
        if (!_kernelCache.TryGetValue("huber_loss", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: huber_loss");
        IntPtr _p0 = predictions.Handle; IntPtr _p1 = targets.Handle; IntPtr _p2 = loss.Handle;
        void** args = stackalloc void*[6]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &batchSize; args[4] = &numFeatures; args[5] = &delta;
        LaunchKernel(krnl, (uint)batchSize, 256u, args); Synchronize();
    }

    public unsafe void BceWithLogitsLoss(IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer loss, int size)
    {
        if (!_kernelCache.TryGetValue("bce_with_logits_loss", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: bce_with_logits_loss");
        IntPtr _p0 = logits.Handle; IntPtr _p1 = targets.Handle; IntPtr _p2 = loss.Handle;
        void** args = stackalloc void*[4]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void NllLoss(IGpuBuffer logProbs, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numClasses)
    {
        if (!_kernelCache.TryGetValue("nll_loss", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: nll_loss");
        IntPtr _p0 = logProbs.Handle; IntPtr _p1 = targets.Handle; IntPtr _p2 = loss.Handle;
        void** args = stackalloc void*[5]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &batchSize; args[4] = &numClasses;
        uint grid = (uint)((batchSize + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void KlDivLoss(IGpuBuffer input, IGpuBuffer target, IGpuBuffer loss, int size)
    {
        if (!_kernelCache.TryGetValue("kl_div_loss", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: kl_div_loss");
        IntPtr _p0 = input.Handle; IntPtr _p1 = target.Handle; IntPtr _p2 = loss.Handle;
        void** args = stackalloc void*[4]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void MseLossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN)
    {
        if (!_kernelCache.TryGetValue("mse_loss_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: mse_loss_backward");
        IntPtr _p0 = gradOutput.Handle; IntPtr _p1 = predictions.Handle; IntPtr _p2 = targets.Handle; IntPtr _p3 = gradInput.Handle;
        void** args = stackalloc void*[6]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3; args[4] = &size; args[5] = &invN;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void L1LossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN)
    {
        if (!_kernelCache.TryGetValue("l1_loss_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: l1_loss_backward");
        IntPtr _p0 = gradOutput.Handle; IntPtr _p1 = predictions.Handle; IntPtr _p2 = targets.Handle; IntPtr _p3 = gradInput.Handle;
        void** args = stackalloc void*[6]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3; args[4] = &size; args[5] = &invN;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void HuberLossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN, float delta)
    {
        if (!_kernelCache.TryGetValue("huber_loss_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: huber_loss_backward");
        IntPtr _p0 = gradOutput.Handle; IntPtr _p1 = predictions.Handle; IntPtr _p2 = targets.Handle; IntPtr _p3 = gradInput.Handle;
        void** args = stackalloc void*[7]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3; args[4] = &size; args[5] = &invN; args[6] = &delta;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    public unsafe void BceWithLogitsBackward(IGpuBuffer gradOutput, IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN)
    {
        if (!_kernelCache.TryGetValue("bce_with_logits_backward", out var krnl)) throw new GpuCapabilityUnavailableException("HIP kernel not found: bce_with_logits_backward");
        IntPtr _p0 = gradOutput.Handle; IntPtr _p1 = logits.Handle; IntPtr _p2 = targets.Handle; IntPtr _p3 = gradInput.Handle;
        void** args = stackalloc void*[6]; args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3; args[4] = &size; args[5] = &invN;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args); Synchronize();
    }

    #region StopGradient, Fused Linear, and IoU Operations

    public void CopyBuffer(IGpuBuffer source, IGpuBuffer destination, int size)
    {
        if (size < 0)
            throw new ArgumentOutOfRangeException(nameof(size), size, $"{nameof(CopyBuffer)}: the element count must be non-negative.");
        if (size == 0) return;
        var result = HipNativeBindings.hipMemcpy(destination.Handle, source.Handle,
            (nuint)((ulong)size * (ulong)GpuCopyLayout.CheckedElementBytes(source, 0, destination, 0, size, nameof(CopyBuffer))), HipMemcpyKind.DeviceToDevice);
        HipNativeBindings.CheckError(result, "hipMemcpy CopyBuffer");
        GpuLaunchProbe.OnLaunch();   // a device-to-device copy is GPU work
    }

    public unsafe void FusedLinearReLU(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinear("fused_linear_relu", input, weight, bias, output, batchSize, inFeatures, outFeatures); }
    public unsafe void FusedLinearSigmoid(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinear("fused_linear_sigmoid", input, weight, bias, output, batchSize, inFeatures, outFeatures); }
    public unsafe void FusedLinearTanh(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinear("fused_linear_tanh", input, weight, bias, output, batchSize, inFeatures, outFeatures); }
    public unsafe void FusedLinearGELU(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinear("fused_linear_gelu", input, weight, bias, output, batchSize, inFeatures, outFeatures); }
    public unsafe void FusedLinearSwish(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinear("fused_linear_swish", input, weight, bias, output, batchSize, inFeatures, outFeatures); }
    public unsafe void FusedLinearReLUBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearBackwardHip("fused_linear_relu_backward_grad_input", gradOutput, input, weight, preActivation, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures, 0); }
    public unsafe void FusedLinearSigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer output, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearBackwardHip("fused_linear_sigmoid_backward_grad_input", gradOutput, input, weight, output, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures, 1); }
    public unsafe void FusedLinearTanhBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer output, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearBackwardHip("fused_linear_tanh_backward_grad_input", gradOutput, input, weight, output, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures, 2); }
    public unsafe void FusedLinearGELUBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearBackwardHip("fused_linear_gelu_backward_grad_input", gradOutput, input, weight, preActivation, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures, 3); }
    public unsafe void FusedLinearSwishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearBackwardHip("fused_linear_swish_backward_grad_input", gradOutput, input, weight, preActivation, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures, 4); }
    public unsafe void IoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) { LaunchIoU("iou_loss", predicted, target, loss, numBoxes); }
    public unsafe void GIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) { LaunchIoU("giou_loss", predicted, target, loss, numBoxes); }
    public unsafe void DIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) { LaunchIoU("diou_loss", predicted, target, loss, numBoxes); }
    public unsafe void CIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) { LaunchIoU("ciou_loss", predicted, target, loss, numBoxes); }
    public unsafe void IoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) { LaunchIoUBackward("iou_loss_backward", gradOutput, predicted, target, gradPredicted, numBoxes); }
    public unsafe void GIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) { LaunchIoUBackward("giou_loss_backward", gradOutput, predicted, target, gradPredicted, numBoxes); }
    public unsafe void DIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) { LaunchIoUBackward("diou_loss_backward", gradOutput, predicted, target, gradPredicted, numBoxes); }
    public unsafe void CIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) { LaunchIoUBackward("ciou_loss_backward", gradOutput, predicted, target, gradPredicted, numBoxes); }

    private unsafe void LaunchFusedLinear(string kernelName, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures)
    {
        if (!_kernelCache.TryGetValue(kernelName, out var krnl)) throw new GpuCapabilityUnavailableException($"HIP kernel not found: {kernelName}");
        int total = batchSize * outFeatures;
        IntPtr iPtr = input.Handle, wPtr = weight.Handle, bPtr = bias.Handle, oPtr = output.Handle;
        void** args = stackalloc void*[7]; args[0] = &iPtr; args[1] = &wPtr; args[2] = &bPtr; args[3] = &oPtr;
        args[4] = &batchSize; args[5] = &inFeatures; args[6] = &outFeatures;
        LaunchKernel(krnl, (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args); Synchronize();
    }

    private unsafe void LaunchIoU(string kernelName, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes)
    {
        if (!_kernelCache.TryGetValue(kernelName, out var krnl)) throw new GpuCapabilityUnavailableException($"HIP kernel not found: {kernelName}");
        IntPtr pPtr = predicted.Handle, tPtr = target.Handle, lPtr = loss.Handle;
        void** args = stackalloc void*[4]; args[0] = &pPtr; args[1] = &tPtr; args[2] = &lPtr; args[3] = &numBoxes;
        LaunchKernel(krnl, (uint)((numBoxes + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args); Synchronize();
    }

    private unsafe void LaunchIoUBackward(string kernelName, IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes)
    {
        if (!_kernelCache.TryGetValue(kernelName, out var krnl)) throw new GpuCapabilityUnavailableException($"HIP kernel not found: {kernelName}");
        IntPtr goPtr = gradOutput.Handle, pPtr = predicted.Handle, tPtr = target.Handle, gpPtr = gradPredicted.Handle;
        void** args = stackalloc void*[5]; args[0] = &goPtr; args[1] = &pPtr; args[2] = &tPtr; args[3] = &gpPtr; args[4] = &numBoxes;
        LaunchKernel(krnl, (uint)((numBoxes + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args); Synchronize();
    }

    private unsafe void LaunchFusedLinearBackwardHip(string gradInputKernel, IGpuBuffer gradOutput, IGpuBuffer input,
        IGpuBuffer weight, IGpuBuffer saved, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias,
        int batchSize, int inFeatures, int outFeatures, int activationType)
    {
        // Kernel 1: grad_input
        if (!_kernelCache.TryGetValue(gradInputKernel, out var giKernel))
            throw new GpuCapabilityUnavailableException($"HIP kernel not found: {gradInputKernel}");
        int totalIn = batchSize * inFeatures;
        IntPtr goPtr = gradOutput.Handle, wPtr = weight.Handle, sPtr = saved.Handle, giPtr = gradInput.Handle;
        void** argsGI = stackalloc void*[7];
        argsGI[0] = &goPtr; argsGI[1] = &wPtr; argsGI[2] = &sPtr; argsGI[3] = &giPtr;
        argsGI[4] = &batchSize; argsGI[5] = &inFeatures; argsGI[6] = &outFeatures;
        LaunchKernel(giKernel, (uint)((totalIn + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, argsGI);

        // Kernel 2: weight gradient
        if (!_kernelCache.TryGetValue("fused_linear_weight_grad", out var wgKernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: fused_linear_weight_grad");
        int totalW = inFeatures * outFeatures;
        IntPtr iPtr = input.Handle, gwPtr = gradWeight.Handle;
        void** argsWG = stackalloc void*[8];
        argsWG[0] = &goPtr; argsWG[1] = &iPtr; argsWG[2] = &sPtr; argsWG[3] = &gwPtr;
        argsWG[4] = &batchSize; argsWG[5] = &inFeatures; argsWG[6] = &outFeatures; argsWG[7] = &activationType;
        LaunchKernel(wgKernel, (uint)((totalW + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, argsWG);

        // Kernel 3: bias gradient
        if (!_kernelCache.TryGetValue("fused_linear_bias_grad", out var bgKernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: fused_linear_bias_grad");
        IntPtr gbPtr = gradBias.Handle;
        void** argsBG = stackalloc void*[6];
        argsBG[0] = &goPtr; argsBG[1] = &sPtr; argsBG[2] = &gbPtr;
        argsBG[3] = &batchSize; argsBG[4] = &outFeatures; argsBG[5] = &activationType;
        LaunchKernel(bgKernel, (uint)((outFeatures + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, argsBG);
        Synchronize();
    }

    #endregion

    #region Trigonometric Operations

    public void Sin(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("sin_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: sin_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Cos(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("cos_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: cos_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Tan(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("tan_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: tan_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Asin(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("asin_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: asin_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Acos(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("acos_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: acos_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Atan(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("atan_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: atan_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    #endregion

    #region Hyperbolic Operations

    public void Sinh(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("sinh_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: sinh_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Cosh(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("cosh_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: cosh_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Asinh(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("asinh_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: asinh_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Acosh(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("acosh_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: acosh_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Atanh(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("atanh_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: atanh_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    #endregion

    #region Additional Unary Operations

    public void Reciprocal(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("reciprocal_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: reciprocal_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Cbrt(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("cbrt_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: cbrt_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Log10(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("log10_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: log10_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Negate(IGpuBuffer A, IGpuBuffer B, int size)
    {
        LaunchUnaryOpAutoVec4("negate_vector", A, B, size);
    }

    public void Floor(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("floor_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: floor_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Ceiling(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("ceil_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: ceil_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Round(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("round_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: round_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    public void Truncate(IGpuBuffer A, IGpuBuffer B, int size)
    {
        if (!_kernelCache.TryGetValue("trunc_vector", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: trunc_vector");

        LaunchUnaryOp(krnl, A, B, size);
    }

    #endregion

    public unsafe void Softmax(IGpuBuffer A, IGpuBuffer B, int batchSize, int features)
    {
        // #1113: the tuned-kernel registry picks the established kernel or an L-lanes-per-row variant per shape class.
        if (!(batchSize > 0 && features > 0
              && SoftmaxSlot.TryExecute(RowShape(batchSize, features), new TunedSoftmaxArgs(A, B, batchSize, features))))
            SoftmaxReference(A, B, batchSize, features);
        Synchronize();
    }


    public unsafe void Squash(IGpuBuffer input, IGpuBuffer output, int numCapsules, int capsuleDim, float epsilon)
    {
        if (!_kernelCache.TryGetValue("squash", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: squash");

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &numCapsules;
            args[3] = &capsuleDim;
            args[4] = &epsilon;


            uint grid = (uint)((numCapsules + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void SquashBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int numCapsules, int capsuleDim, float epsilon)
    {
        if (!_kernelCache.TryGetValue("squash_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: squash_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &numCapsules;
            args[4] = &capsuleDim;
            args[5] = &epsilon;


            uint grid = (uint)((numCapsules + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void CapsulePredictions(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
        int batchSize, int inputCapsules, int inputDim, int outputCapsules, int outputDim)
    {
        if (!_kernelCache.TryGetValue("capsule_predictions", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: capsule_predictions");

        IntPtr inPtr = input.Handle, wPtr = weights.Handle, outPtr = output.Handle;
        void** args = stackalloc void*[8];
        args[0] = &inPtr; args[1] = &wPtr; args[2] = &outPtr;
        args[3] = &batchSize; args[4] = &inputCapsules; args[5] = &inputDim;
        args[6] = &outputCapsules; args[7] = &outputDim;
        uint total = (uint)(batchSize * inputCapsules * outputCapsules * outputDim);
        LaunchKernel(kernel, (total + DefaultBlockSize - 1) / DefaultBlockSize, DefaultBlockSize, args);
    }

    public unsafe void CapsuleTransform(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
        int batchSize, int inputCapsules, int inputDim, int numCapsules, int capsuleDim)
    {
        if (!_kernelCache.TryGetValue("capsule_transform", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: capsule_transform");

        IntPtr inPtr = input.Handle, wPtr = weights.Handle, outPtr = output.Handle;
        void** args = stackalloc void*[8];
        args[0] = &inPtr; args[1] = &wPtr; args[2] = &outPtr;
        args[3] = &batchSize; args[4] = &inputCapsules; args[5] = &inputDim;
        args[6] = &numCapsules; args[7] = &capsuleDim;
        uint total = (uint)(batchSize * inputCapsules * numCapsules * capsuleDim);
        LaunchKernel(kernel, (total + DefaultBlockSize - 1) / DefaultBlockSize, DefaultBlockSize, args);
    }

    public unsafe void CapsuleWeightedSum(IGpuBuffer coupling, IGpuBuffer predictions, IGpuBuffer output,
        int batchSize, int inputCapsules, int outputCapsules, int capsuleDim)
    {
        if (!_kernelCache.TryGetValue("capsule_weighted_sum", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: capsule_weighted_sum");

        IntPtr cPtr = coupling.Handle, pPtr = predictions.Handle, outPtr = output.Handle;
        void** args = stackalloc void*[7];
        args[0] = &cPtr; args[1] = &pPtr; args[2] = &outPtr;
        args[3] = &batchSize; args[4] = &inputCapsules; args[5] = &outputCapsules; args[6] = &capsuleDim;
        uint total = (uint)(batchSize * outputCapsules * capsuleDim);
        LaunchKernel(kernel, (total + DefaultBlockSize - 1) / DefaultBlockSize, DefaultBlockSize, args);
    }

    public unsafe void CapsuleAgreement(IGpuBuffer predictions, IGpuBuffer output, IGpuBuffer agreement,
        int batchSize, int inputCapsules, int outputCapsules, int capsuleDim)
    {
        if (!_kernelCache.TryGetValue("capsule_agreement", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: capsule_agreement");

        IntPtr pPtr = predictions.Handle, outPtr = output.Handle, agPtr = agreement.Handle;
        void** args = stackalloc void*[7];
        args[0] = &pPtr; args[1] = &outPtr; args[2] = &agPtr;
        args[3] = &batchSize; args[4] = &inputCapsules; args[5] = &outputCapsules; args[6] = &capsuleDim;
        uint total = (uint)(batchSize * inputCapsules * outputCapsules);
        LaunchKernel(kernel, (total + DefaultBlockSize - 1) / DefaultBlockSize, DefaultBlockSize, args);
    }

    public void TileBatch(IGpuBuffer input, IGpuBuffer output, int repeats, int innerSize)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (output is null) throw new ArgumentNullException(nameof(output));
        if (repeats <= 0) throw new ArgumentOutOfRangeException(nameof(repeats), repeats, "repeats must be positive.");
        if (innerSize <= 0) throw new ArgumentOutOfRangeException(nameof(innerSize), innerSize, "innerSize must be positive.");
        long requiredOutput = checked((long)innerSize * repeats);
        if (input.Size < innerSize)
            throw new ArgumentException(
                $"input buffer too small: expected at least {innerSize} elements, got {input.Size}.",
                nameof(input));
        if (output.Size < requiredOutput)
            throw new ArgumentException(
                $"output buffer too small: expected at least {requiredOutput} elements, got {output.Size}.",
                nameof(output));

        // out[i * repeats + r] = in[i], total innerSize * repeats. This looked up "tile_batch", which no HIP source
        // defines; bx_repeat_elements launched as (outerSize: innerSize, innerSize: 1, repeats) computes
        // output[idx] = input[idx / repeats], which is this contract (CudaBackend.TileBatch does the same).
        RepeatElements(input, output, innerSize, 1, repeats);
    }

    public unsafe void TileAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize, int repeats)
    {
        if (!_kernelCache.TryGetValue("tile_axis", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: tile_axis");

        int totalSize = outerSize * axisSize * repeats * innerSize;
            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &outerSize;
            args[3] = &axisSize;
            args[4] = &innerSize;
            args[5] = &repeats;


            uint grid = (uint)((totalSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void PixelShuffle(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int inH, int inW, int scale)
    {
        if (!_kernelCache.TryGetValue("pixel_shuffle", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: pixel_shuffle");
        IntPtr inputPtr = input.Handle, outputPtr = output.Handle;
        void** args = stackalloc void*[7];
        args[0] = &inputPtr; args[1] = &outputPtr; args[2] = &batch; args[3] = &channels;
        args[4] = &inH; args[5] = &inW; args[6] = &scale;
        uint total = (uint)checked(batch * channels * inH * scale * inW * scale);
        LaunchKernel(kernel, (total + DefaultBlockSize - 1) / DefaultBlockSize, DefaultBlockSize, args);
        Synchronize();
    }

    public unsafe void PixelShuffleBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
        int batch, int channels, int inH, int inW, int scale)
    {
        if (!_kernelCache.TryGetValue("pixel_shuffle_backward", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: pixel_shuffle_backward");
        IntPtr outputPtr = gradOutput.Handle, inputPtr = gradInput.Handle;
        void** args = stackalloc void*[7];
        args[0] = &outputPtr; args[1] = &inputPtr; args[2] = &batch; args[3] = &channels;
        args[4] = &inH; args[5] = &inW; args[6] = &scale;
        uint total = (uint)checked(batch * channels * scale * scale * inH * inW);
        LaunchKernel(kernel, (total + DefaultBlockSize - 1) / DefaultBlockSize, DefaultBlockSize, args);
        Synchronize();
    }

    private void UploadToBuffer(IGpuBuffer buffer, [ReadOnlyOperand] float[] data)
    {
        var hipBuffer = (HipGpuBuffer)buffer;
        var size = (UIntPtr)(data.Length * sizeof(float));

        GCHandle handle = GCHandle.Alloc(data, GCHandleType.Pinned);
        try
        {
            var result = HipNativeBindings.hipMemcpy(
                hipBuffer.Handle,
                handle.AddrOfPinnedObject(),
                size,
                HipMemcpyKind.HostToDevice);
            HipNativeBindings.CheckError(result, "hipMemcpy H2D");
        }
        finally
        {
            handle.Free();
        }
    }

    #endregion

    #region Sparse Operations (2:4 Structured Sparsity)

    public IGpuBuffer AllocateByteBuffer(int size)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)size * sizeof(byte), (this, size),
                static state => state.Item1.AllocateByteBuffer(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("HIP", (long)size * sizeof(byte), (this, size),
                static state => state.Item1.AllocateByteBuffer(state.Item2));
        IntPtr devicePtr = IntPtr.Zero;
        var sizeBytes = (UIntPtr)size;
        // Issue #285: per-allocation cap check before hipMalloc.
        GpuBufferSizeGuard.EnsureFits("HIP", size, MaxBufferAllocBytes, DeviceName);

        var result = HipMallocReclaiming(ref devicePtr, sizeBytes, out long reclaimEpoch);
        HipNativeBindings.CheckError(result, "hipMalloc (byte buffer)");

        // Zero-initialize
        result = HipNativeBindings.hipMemset(devicePtr, 0, sizeBytes);
        HipNativeBindings.CheckError(result, "hipMemset (byte buffer)");

        return new HipGpuByteBuffer(devicePtr, size, _memoryAccount) { ReclaimEpoch = reclaimEpoch };
    }

    public unsafe void Enforce2x4Sparsity(IGpuBuffer denseInput, IGpuBuffer sparseValues, IGpuBuffer sparseIndices, int M, int K)
    {
        if (K % 4 != 0)
            throw new ArgumentException("K must be divisible by 4 for 2:4 sparsity", nameof(K));

        if (!_kernelCache.TryGetValue("enforce_2x4_sparsity", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: enforce_2x4_sparsity");
        int totalGroups = checked(M * (K / 4));
        IntPtr dense = denseInput.Handle, values = sparseValues.Handle, indices = sparseIndices.Handle;
        void** args = stackalloc void*[5];
        args[0] = &dense; args[1] = &values; args[2] = &indices; args[3] = &M; args[4] = &K;
        LaunchKernel(kernel, (uint)((totalGroups + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
    }

    public unsafe void Decompress2x4Sparse(IGpuBuffer sparseValues, IGpuBuffer sparseIndices, IGpuBuffer denseOutput, int M, int K)
    {
        if (K % 4 != 0)
            throw new ArgumentException("K must be divisible by 4 for 2:4 sparsity", nameof(K));

        if (!_kernelCache.TryGetValue("decompress_2x4_sparse", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: decompress_2x4_sparse");
        int totalGroups = checked(M * (K / 4));
        IntPtr values = sparseValues.Handle, indices = sparseIndices.Handle, dense = denseOutput.Handle;
        void** args = stackalloc void*[5];
        args[0] = &values; args[1] = &indices; args[2] = &dense; args[3] = &M; args[4] = &K;
        LaunchKernel(kernel, (uint)((totalGroups + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
    }

    public unsafe void SparseGemm(
        IGpuBuffer sparseAValues, IGpuBuffer sparseAIndices,
        IGpuBuffer B, IGpuBuffer C,
        int M, int N, int K,
        float alpha = 1.0f, float beta = 0.0f)
    {
        if (K % 4 != 0)
            throw new ArgumentException("K must be divisible by 4 for 2:4 sparsity", nameof(K));

        if (!_kernelCache.TryGetValue("sparse_gemm_2x4", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: sparse_gemm_2x4");
        IntPtr values = sparseAValues.Handle, indices = sparseAIndices.Handle, b = B.Handle, c = C.Handle;
        void** args = stackalloc void*[9];
        args[0] = &values; args[1] = &indices; args[2] = &b; args[3] = &c;
        args[4] = &M; args[5] = &N; args[6] = &K; args[7] = &alpha; args[8] = &beta;
        const int tile = 16;
        LaunchKernel2D(kernel, (uint)((N + tile - 1) / tile), (uint)((M + tile - 1) / tile), tile, tile, args);
    }

    public unsafe IGpuBuffer SparseGemmBiasRelu(
        IGpuBuffer sparseAValues, IGpuBuffer sparseAIndices,
        IGpuBuffer B, IGpuBuffer bias,
        int M, int N, int K)
    {
        if (K % 4 != 0)
            throw new ArgumentException("K must be divisible by 4 for 2:4 sparsity", nameof(K));

        if (!_kernelCache.TryGetValue("sparse_gemm_bias_relu", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: sparse_gemm_bias_relu");
        var output = AllocateBuffer(checked(M * N));
        IntPtr values = sparseAValues.Handle, indices = sparseAIndices.Handle, b = B.Handle, biasPointer = bias.Handle, c = output.Handle;
        void** args = stackalloc void*[8];
        args[0] = &values; args[1] = &indices; args[2] = &b; args[3] = &biasPointer; args[4] = &c;
        args[5] = &M; args[6] = &N; args[7] = &K;
        const int tile = 16;
        LaunchKernel2D(kernel, (uint)((N + tile - 1) / tile), (uint)((M + tile - 1) / tile), tile, tile, args);
        return output;
    }

    #region CSR Sparse Operations (General Sparsity)

    /// <inheritdoc/>
    public void CsrSpMM(
        IGpuBuffer csrValues,
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer denseB,
        IGpuBuffer output,
        int M, int K, int N, int nnz)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_kernelCache.TryGetValue("csr_spmm", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: csr_spmm");

        // Launch configuration: rows x ceil(N/blockSize) grid
        int gridX = M;
        int gridY = (N + DefaultBlockSize - 1) / DefaultBlockSize;

        var valuesHandle = csrValues.Handle;
        var colIndicesHandle = csrColIndices.Handle;
        var rowPointersHandle = csrRowPointers.Handle;
        var denseBHandle = denseB.Handle;
        var outputHandle = output.Handle;

        LaunchKernel2D(kernel, gridX, gridY, DefaultBlockSize, 1,
            valuesHandle, colIndicesHandle, rowPointersHandle, denseBHandle, outputHandle,
            M, K, N, nnz);
    }

    /// <summary>
    /// SDDMM: output[p] = sum_k x[rowIndices[p], k] * y[colIndices[p], k], one thread per pattern
    /// non-zero. CUDA mirror: <see cref="CUDA.CudaBackend.CsrSddmm"/>.
    /// </summary>
    public unsafe void CsrSddmm(
        IGpuBuffer rowIndices,
        IGpuBuffer colIndices,
        IGpuBuffer x,
        IGpuBuffer y,
        IGpuBuffer output,
        int nnz, int innerK)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");
        if (nnz == 0) return;

        if (!_kernelCache.TryGetValue("sddmm", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: sddmm");

        int gridX = (nnz + DefaultBlockSize - 1) / DefaultBlockSize;

        IntPtr rowHandle = rowIndices.Handle;
        IntPtr colHandle = colIndices.Handle;
        IntPtr xHandle = x.Handle;
        IntPtr yHandle = y.Handle;
        IntPtr outputHandle = output.Handle;

        void*[] args = new void*[7];
        fixed (void** argsPtr = args)
        {
            IntPtr[] handles = [rowHandle, colHandle, xHandle, yHandle, outputHandle];
            int[] ints = [nnz, innerK];

            fixed (IntPtr* h = handles)
            fixed (int* i = ints)
            {
                argsPtr[0] = &h[0];
                argsPtr[1] = &h[1];
                argsPtr[2] = &h[2];
                argsPtr[3] = &h[3];
                argsPtr[4] = &h[4];
                argsPtr[5] = &i[0];
                argsPtr[6] = &i[1];

                GpuLaunchProbe.OnLaunch();
                var result = HipNativeBindings.hipModuleLaunchKernel(
                    kernel,
                    (uint)gridX, 1, 1,
                    (uint)DefaultBlockSize, 1, 1,
                    0, _stream, (IntPtr)argsPtr, IntPtr.Zero);
                HipNativeBindings.CheckError(result, "hipModuleLaunchKernel (sddmm)");
            }
        }
    }

    /// <summary>Warp-per-row CSR SpMM (issue #515): launches <c>csr_spmm_warp</c>
    /// (one warp per output row). The kernel uses only blockIdx.x/threadIdx.x, so it
    /// runs on the shared 2-D launcher with gridY=1. Same numerics as
    /// <see cref="CsrSpMM"/>. CUDA mirror: <see cref="CUDA.CudaBackend.CsrSpMMWarp"/>.</summary>
    public void CsrSpMMWarp(
        IGpuBuffer csrValues,
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer denseB,
        IGpuBuffer output,
        int M, int K, int N, int nnz)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_kernelCache.TryGetValue("csr_spmm_warp", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: csr_spmm_warp");

        // CSR_SPMM_ROW_LANES (32) threads per row, as the kernel indexes them; DefaultBlockSize threads/block => 8 rows/block.
        int gridX = (M * 32 + DefaultBlockSize - 1) / DefaultBlockSize;
        int gridY = 1;

        var valuesHandle = csrValues.Handle;
        var colIndicesHandle = csrColIndices.Handle;
        var rowPointersHandle = csrRowPointers.Handle;
        var denseBHandle = denseB.Handle;
        var outputHandle = output.Handle;

        LaunchKernel2D(kernel, gridX, gridY, DefaultBlockSize, 1,
            valuesHandle, colIndicesHandle, rowPointersHandle, denseBHandle, outputHandle,
            M, K, N, nnz);
    }

    /// <summary>CSR SpMM with 128-bit vectorized dense loads (issue #515): launches <c>csr_spmm_vec4</c>, one thread per
    /// four adjacent output columns. Requires <paramref name="N"/> % 4 == 0. Same per-output reduction order as
    /// <see cref="CsrSpMM"/>. CUDA mirror: <see cref="CUDA.CudaBackend.CsrSpMMVec4"/>.</summary>
    public void CsrSpMMVec4(
        IGpuBuffer csrValues,
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer denseB,
        IGpuBuffer output,
        int M, int K, int N, int nnz)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");
        if (N % 4 != 0)
            throw new ArgumentException(
                $"CsrSpMMVec4 requires N divisible by 4 (got {N}); route other widths to CsrSpMM or CsrSpMMWarp.", nameof(N));

        if (!_kernelCache.TryGetValue("csr_spmm_vec4", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: csr_spmm_vec4");

        // Each thread owns 4 columns, so the y-grid spans N/4 thread-columns.
        int gridX = M;
        int gridY = (N / 4 + DefaultBlockSize - 1) / DefaultBlockSize;

        var valuesHandle = csrValues.Handle;
        var colIndicesHandle = csrColIndices.Handle;
        var rowPointersHandle = csrRowPointers.Handle;
        var denseBHandle = denseB.Handle;
        var outputHandle = output.Handle;

        LaunchKernel2D(kernel, gridX, gridY, DefaultBlockSize, 1,
            valuesHandle, colIndicesHandle, rowPointersHandle, denseBHandle, outputHandle,
            M, K, N, nnz);
    }
    /// <summary>FP64 CSR SpMM (issue #515): launches <c>csr_spmm_double</c>. The
    /// value / dense / output buffers carry <c>double</c> payloads (byte buffers); the
    /// int CSR index buffers are unchanged. CUDA mirror:
    /// <see cref="CUDA.CudaBackend.CsrSpMMDouble"/>.</summary>
    public void CsrSpMMDouble(
        IGpuBuffer csrValues,
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer denseB,
        IGpuBuffer output,
        int M, int K, int N, int nnz)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_kernelCache.TryGetValue("csr_spmm_double", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: csr_spmm_double");

        int gridX = M;
        int gridY = (N + DefaultBlockSize - 1) / DefaultBlockSize;

        var valuesHandle = csrValues.Handle;
        var colIndicesHandle = csrColIndices.Handle;
        var rowPointersHandle = csrRowPointers.Handle;
        var denseBHandle = denseB.Handle;
        var outputHandle = output.Handle;

        LaunchKernel2D(kernel, gridX, gridY, DefaultBlockSize, 1,
            valuesHandle, colIndicesHandle, rowPointersHandle, denseBHandle, outputHandle,
            M, K, N, nnz);
    }

    /// <inheritdoc/>
    public void CsrSpMMBias(
        IGpuBuffer csrValues,
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer denseB,
        IGpuBuffer bias,
        IGpuBuffer output,
        int M, int K, int N, int nnz)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_kernelCache.TryGetValue("csr_spmm_bias", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: csr_spmm_bias");

        int gridX = M;
        int gridY = (N + DefaultBlockSize - 1) / DefaultBlockSize;

        var valuesHandle = csrValues.Handle;
        var colIndicesHandle = csrColIndices.Handle;
        var rowPointersHandle = csrRowPointers.Handle;
        var denseBHandle = denseB.Handle;
        var biasHandle = bias.Handle;
        var outputHandle = output.Handle;

        LaunchKernel2DBias(kernel, gridX, gridY, DefaultBlockSize, 1,
            valuesHandle, colIndicesHandle, rowPointersHandle, denseBHandle, biasHandle, outputHandle,
            M, K, N, nnz);
    }

    /// <inheritdoc/>
    public void ScatterAddEdges(
        IGpuBuffer input,
        IGpuBuffer sourceIndices,
        IGpuBuffer targetIndices,
        IGpuBuffer? edgeValues,
        IGpuBuffer output,
        int numNodes, int numEdges, int features)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_kernelCache.TryGetValue("zero_buffer", out var zeroKernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: zero_buffer");

        // First zero the output buffer
        int outputSize = numNodes * features;
        int zeroGrid = (outputSize + DefaultBlockSize - 1) / DefaultBlockSize;
        var outputHandle = output.Handle;
        LaunchKernel1D(zeroKernel, zeroGrid, DefaultBlockSize, outputHandle, outputSize);
        Synchronize();

        var inputHandle = input.Handle;
        var sourceHandle = sourceIndices.Handle;
        var targetHandle = targetIndices.Handle;
        var edgeValuesHandle = edgeValues is not null ? edgeValues.Handle : IntPtr.Zero;
        int hasEdgeValues = edgeValues is not null ? 1 : 0;

        // Issue #382: route to atomic-free variant — per-target-node thread scans edges.
        string kernelName = GpuDeterminism.IsActive
            ? "scatter_add_edges_deterministic"
            : "scatter_add_edges";
        if (!_kernelCache.TryGetValue(kernelName, out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: " + kernelName);

        // Deterministic variant: gridX = numNodes (one thread per target node).
        // Atomic variant: gridX = numEdges (one thread per edge).
        int gridX = GpuDeterminism.IsActive ? numNodes : numEdges;
        int gridY = (features + DefaultBlockSize - 1) / DefaultBlockSize;

        LaunchScatterAddKernel(kernel, gridX, gridY, DefaultBlockSize, 1,
            inputHandle, sourceHandle, targetHandle, edgeValuesHandle, outputHandle,
            numNodes, numEdges, features, hasEdgeValues);
    }

    /// <inheritdoc/>
    public void CsrSegmentedMax(
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer input,
        IGpuBuffer output,
        int M, int K, int N)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_kernelCache.TryGetValue("csr_segmented_max", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: csr_segmented_max");

        int gridX = M;
        int gridY = (N + DefaultBlockSize - 1) / DefaultBlockSize;

        var colIndicesHandle = csrColIndices.Handle;
        var rowPointersHandle = csrRowPointers.Handle;
        var inputHandle = input.Handle;
        var outputHandle = output.Handle;

        LaunchCsrSegmentedKernel(kernel, gridX, gridY, DefaultBlockSize, 1,
            colIndicesHandle, rowPointersHandle, inputHandle, outputHandle, M, K, N);
    }

    /// <inheritdoc/>
    public void CsrSegmentedMin(
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer input,
        IGpuBuffer output,
        int M, int K, int N)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_kernelCache.TryGetValue("csr_segmented_min", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: csr_segmented_min");

        int gridX = M;
        int gridY = (N + DefaultBlockSize - 1) / DefaultBlockSize;

        var colIndicesHandle = csrColIndices.Handle;
        var rowPointersHandle = csrRowPointers.Handle;
        var inputHandle = input.Handle;
        var outputHandle = output.Handle;

        LaunchCsrSegmentedKernel(kernel, gridX, gridY, DefaultBlockSize, 1,
            colIndicesHandle, rowPointersHandle, inputHandle, outputHandle, M, K, N);
    }

    /// <inheritdoc/>
    public void CsrSegmentedStdDev(
        IGpuBuffer csrColIndices,
        IGpuBuffer csrRowPointers,
        IGpuBuffer input,
        IGpuBuffer output,
        int M, int K, int N,
        float epsilon = 1e-8f)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_kernelCache.TryGetValue("csr_segmented_stddev", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: csr_segmented_stddev");

        int gridX = M;
        int gridY = (N + DefaultBlockSize - 1) / DefaultBlockSize;

        var colIndicesHandle = csrColIndices.Handle;
        var rowPointersHandle = csrRowPointers.Handle;
        var inputHandle = input.Handle;
        var outputHandle = output.Handle;

        LaunchCsrSegmentedStdDevKernel(kernel, gridX, gridY, DefaultBlockSize, 1,
            colIndicesHandle, rowPointersHandle, inputHandle, outputHandle, M, K, N, epsilon);
    }

    private unsafe void LaunchCsrSegmentedKernel(IntPtr kernel, int gridX, int gridY, int blockX, int blockY,
        IntPtr colIndices, IntPtr rowPointers, IntPtr input, IntPtr output, int M, int K, int N)
    {
        void*[] args = new void*[7];
        fixed (void** argsPtr = args)
        {
            IntPtr[] handles = [colIndices, rowPointers, input, output];
            int[] ints = [M, K, N];

            fixed (IntPtr* h = handles)
            fixed (int* i = ints)
            {
                argsPtr[0] = &h[0];
                argsPtr[1] = &h[1];
                argsPtr[2] = &h[2];
                argsPtr[3] = &h[3];
                argsPtr[4] = &i[0];
                argsPtr[5] = &i[1];
                argsPtr[6] = &i[2];

                GpuLaunchProbe.OnLaunch();
                var result = HipNativeBindings.hipModuleLaunchKernel(
                    kernel,
                    (uint)gridX, (uint)gridY, 1,
                    (uint)blockX, (uint)blockY, 1,
                    0, _stream, (IntPtr)argsPtr, IntPtr.Zero);
                HipNativeBindings.CheckError(result, "hipModuleLaunchKernel (csr_segmented)");
            }
        }
    }

    private unsafe void LaunchCsrSegmentedStdDevKernel(IntPtr kernel, int gridX, int gridY, int blockX, int blockY,
        IntPtr colIndices, IntPtr rowPointers, IntPtr input, IntPtr output, int M, int K, int N, float epsilon)
    {
        void*[] args = new void*[8];
        fixed (void** argsPtr = args)
        {
            IntPtr[] handles = [colIndices, rowPointers, input, output];
            int[] ints = [M, K, N];
            float epsCopy = epsilon;

            fixed (IntPtr* h = handles)
            fixed (int* i = ints)
            {
                argsPtr[0] = &h[0];
                argsPtr[1] = &h[1];
                argsPtr[2] = &h[2];
                argsPtr[3] = &h[3];
                argsPtr[4] = &i[0];
                argsPtr[5] = &i[1];
                argsPtr[6] = &i[2];
                argsPtr[7] = &epsCopy;

                GpuLaunchProbe.OnLaunch();
                var result = HipNativeBindings.hipModuleLaunchKernel(
                    kernel,
                    (uint)gridX, (uint)gridY, 1,
                    (uint)blockX, (uint)blockY, 1,
                    0, _stream, (IntPtr)argsPtr, IntPtr.Zero);
                HipNativeBindings.CheckError(result, "hipModuleLaunchKernel (csr_segmented_stddev)");
            }
        }
    }

    private unsafe void LaunchKernel2D(IntPtr kernel, int gridX, int gridY, int blockX, int blockY,
        IntPtr values, IntPtr colIndices, IntPtr rowPointers, IntPtr denseB, IntPtr output,
        int M, int K, int N, int nnz)
    {
        void*[] args = new void*[9];
        fixed (void** argsPtr = args)
        {
            IntPtr[] handles = [values, colIndices, rowPointers, denseB, output];
            int[] ints = [M, K, N, nnz];

            fixed (IntPtr* h = handles)
            fixed (int* i = ints)
            {
                argsPtr[0] = &h[0];
                argsPtr[1] = &h[1];
                argsPtr[2] = &h[2];
                argsPtr[3] = &h[3];
                argsPtr[4] = &h[4];
                argsPtr[5] = &i[0];
                argsPtr[6] = &i[1];
                argsPtr[7] = &i[2];
                argsPtr[8] = &i[3];

                GpuLaunchProbe.OnLaunch();
                var result = HipNativeBindings.hipModuleLaunchKernel(
                    kernel,
                    (uint)gridX, (uint)gridY, 1,
                    (uint)blockX, (uint)blockY, 1,
                    0, _stream, (IntPtr)argsPtr, IntPtr.Zero);
                HipNativeBindings.CheckError(result, "hipModuleLaunchKernel (csr_spmm)");
            }
        }
    }

    private unsafe void LaunchKernel2DBias(IntPtr kernel, int gridX, int gridY, int blockX, int blockY,
        IntPtr values, IntPtr colIndices, IntPtr rowPointers, IntPtr denseB, IntPtr bias, IntPtr output,
        int M, int K, int N, int nnz)
    {
        void*[] args = new void*[10];
        fixed (void** argsPtr = args)
        {
            IntPtr[] handles = [values, colIndices, rowPointers, denseB, bias, output];
            int[] ints = [M, K, N, nnz];

            fixed (IntPtr* h = handles)
            fixed (int* i = ints)
            {
                argsPtr[0] = &h[0];
                argsPtr[1] = &h[1];
                argsPtr[2] = &h[2];
                argsPtr[3] = &h[3];
                argsPtr[4] = &h[4];
                argsPtr[5] = &h[5];
                argsPtr[6] = &i[0];
                argsPtr[7] = &i[1];
                argsPtr[8] = &i[2];
                argsPtr[9] = &i[3];

                GpuLaunchProbe.OnLaunch();
                var result = HipNativeBindings.hipModuleLaunchKernel(
                    kernel,
                    (uint)gridX, (uint)gridY, 1,
                    (uint)blockX, (uint)blockY, 1,
                    0, _stream, (IntPtr)argsPtr, IntPtr.Zero);
                HipNativeBindings.CheckError(result, "hipModuleLaunchKernel (csr_spmm_bias)");
            }
        }
    }

    private unsafe void LaunchKernel1D(IntPtr kernel, int grid, int block, IntPtr buffer, int size)
    {
        void*[] args = new void*[2];
        fixed (void** argsPtr = args)
        {
            IntPtr bufferCopy = buffer;
            int sizeCopy = size;
            argsPtr[0] = &bufferCopy;
            argsPtr[1] = &sizeCopy;

            GpuLaunchProbe.OnLaunch();
            var result = HipNativeBindings.hipModuleLaunchKernel(
                kernel,
                (uint)grid, 1, 1,
                (uint)block, 1, 1,
                0, _stream, (IntPtr)argsPtr, IntPtr.Zero);
            HipNativeBindings.CheckError(result, "hipModuleLaunchKernel (zero_buffer)");
        }
    }

    private unsafe void LaunchScatterAddKernel(IntPtr kernel, int gridX, int gridY, int blockX, int blockY,
        IntPtr input, IntPtr source, IntPtr target, IntPtr edgeValues, IntPtr output,
        int numNodes, int numEdges, int features, int hasEdgeValues)
    {
        void*[] args = new void*[9];
        fixed (void** argsPtr = args)
        {
            IntPtr[] handles = [input, source, target, edgeValues, output];
            int[] ints = [numNodes, numEdges, features, hasEdgeValues];

            fixed (IntPtr* h = handles)
            fixed (int* i = ints)
            {
                argsPtr[0] = &h[0];
                argsPtr[1] = &h[1];
                argsPtr[2] = &h[2];
                argsPtr[3] = &h[3];
                argsPtr[4] = &h[4];
                argsPtr[5] = &i[0];
                argsPtr[6] = &i[1];
                argsPtr[7] = &i[2];
                argsPtr[8] = &i[3];

                GpuLaunchProbe.OnLaunch();
                var result = HipNativeBindings.hipModuleLaunchKernel(
                    kernel,
                    (uint)gridX, (uint)gridY, 1,
                    (uint)blockX, (uint)blockY, 1,
                    0, _stream, (IntPtr)argsPtr, IntPtr.Zero);
                HipNativeBindings.CheckError(result, "hipModuleLaunchKernel (scatter_add_edges)");
            }
        }
    }

    #endregion

    #endregion

    #region Reduction Operations

    public float Sum(IGpuBuffer A, int size)
    {
        if (!_kernelCache.TryGetValue("reduce_sum", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: reduce_sum");

        return ReduceToScalar(krnl, A, size);
    }

    // A NaN maximum or minimum is float.NaN's bit pattern, as on the CPU, also for a single element, which a
    // reduction with nothing to merge can hand back as it is, payload included.
    private static float CanonicalNaN(float value) => float.IsNaN(value) ? float.NaN : value;

    public float Max(IGpuBuffer A, int size)
    {
        if (!_kernelCache.TryGetValue("reduce_max", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: reduce_max");

        return CanonicalNaN(ReduceToScalar(krnl, A, size));
    }

    public float Min(IGpuBuffer A, int size)
    {
        if (!_kernelCache.TryGetValue("reduce_min", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: reduce_min");

        return CanonicalNaN(ReduceToScalar(krnl, A, size));
    }

    private unsafe float ReduceToScalar(IntPtr kernel, IGpuBuffer input, int size)
    {
        const int blockSize = 256;
        int currentSize = size;
        IGpuBuffer currentInput = input;
        IGpuBuffer? tempBuffer1 = null;
        IGpuBuffer? tempBuffer2 = null;

        try
        {
            while (currentSize > 1)
            {
                int gridSize = (currentSize + blockSize - 1) / blockSize;
                int sharedMemSize = blockSize * sizeof(float);

                // Allocate output buffer for partial results
                IGpuBuffer output;
                if (tempBuffer1 is null)
                {
                    tempBuffer1 = AllocateBuffer(gridSize);
                    output = tempBuffer1;
                }
                else if (currentInput == tempBuffer1)
                {
                    if (tempBuffer2 is null || ((HipGpuBuffer)tempBuffer2).Size < gridSize)
                    {
                        tempBuffer2?.Dispose();
                        tempBuffer2 = AllocateBuffer(gridSize);
                    }
                    output = tempBuffer2;
                }
                else
                {
                    output = tempBuffer1;
                }

                    IntPtr reduceInputPtr = currentInput.Handle;
                    IntPtr reduceOutputPtr = output.Handle;
#pragma warning disable CA2014
                    void** reduceArgs = stackalloc void*[3];
#pragma warning restore CA2014
                    reduceArgs[0] = &reduceInputPtr;
                    reduceArgs[1] = &reduceOutputPtr;
                    reduceArgs[2] = &currentSize;

                    LaunchKernel(kernel, (uint)gridSize, (uint)blockSize, reduceArgs, (uint)sharedMemSize);
                    Synchronize();

                currentInput = output;
                currentSize = gridSize;
            }

            // Download the single result
            var result = new float[1];
            var hipResult = (HipGpuBuffer)currentInput;
            GCHandle handle = GCHandle.Alloc(result, GCHandleType.Pinned);
            try
            {
                var res = HipNativeBindings.hipMemcpy(
                    handle.AddrOfPinnedObject(),
                    hipResult.Handle,
                    (UIntPtr)sizeof(float),
                    HipMemcpyKind.DeviceToHost);
                HipNativeBindings.CheckError(res, "hipMemcpy D2H");
            }
            finally
            {
                handle.Free();
            }

            return result[0];
        }
        finally
        {
            tempBuffer1?.Dispose();
            tempBuffer2?.Dispose();
        }
    }

    // SumAxis thresholds, as on CUDA and OpenCL (#1150 / #1157).
    internal const int SumAxisRowsMinReduce = 32;
    internal const int SumAxisSplitMinReduce = 64 * 1024;
    internal const int SumAxisSplitChunkMin = 8 * 1024;

    public unsafe void SumAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
    {
        if (outerSize <= 0 || reduceSize <= 0)
            throw new ArgumentException("outerSize and reduceSize must be positive.");

        // #1157 (the CUDA #1150 split): few long rows -- a full reduction is one -- would leave all but a handful of
        // compute units idle with a block per row. Split each row into chunks of about 4 blocks per compute unit,
        // sum them into partials, then reduce the partials with this same method. Fixed partition and order.
        if (reduceSize >= SumAxisSplitMinReduce && outerSize < 2 * Math.Max(1, ComputeUnits)
            && _kernelCache.TryGetValue("sum_axis_rows_split", out var splitKernel))
        {
            int chunks = (int)Math.Max(2, Math.Min(((long)reduceSize + SumAxisSplitChunkMin - 1) / SumAxisSplitChunkMin,
                4L * Math.Max(1, ComputeUnits) / outerSize));
            int chunkLen = (int)(((long)reduceSize + chunks - 1) / chunks);
            chunks = (int)(((long)reduceSize + chunkLen - 1) / chunkLen);
            using var partial = AllocateBuffer(outerSize * chunks);
            IntPtr inPtr = A.Handle, partialPtr = partial.Handle;
            int reduceArg = reduceSize, chunksArg = chunks, lenArg = chunkLen;
            void** splitArgs = stackalloc void*[5];
            splitArgs[0] = &inPtr; splitArgs[1] = &partialPtr; splitArgs[2] = &reduceArg;
            splitArgs[3] = &chunksArg; splitArgs[4] = &lenArg;
            LaunchKernel2D(splitKernel, (uint)chunks, (uint)outerSize, 256u, 1u, splitArgs);
            SumAxis(partial, B, outerSize, chunks);
            return;
        }

        // Rows of at least SumAxisRowsMinReduce elements: a block per row (coalesced reads, parallel in-row tree).
        if (reduceSize >= SumAxisRowsMinReduce && _kernelCache.TryGetValue("sum_axis_rows", out var rowsKernel))
        {
            IntPtr inPtr = A.Handle, outPtr = B.Handle;
            int outerArg = outerSize, reduceArg = reduceSize;
            void** rowArgs = stackalloc void*[4];
            rowArgs[0] = &inPtr; rowArgs[1] = &outPtr; rowArgs[2] = &outerArg; rowArgs[3] = &reduceArg;
            LaunchKernel(rowsKernel, (uint)outerSize, 256u, rowArgs);
            Synchronize();
            return;
        }

        if (!_kernelCache.TryGetValue("sum_axis", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: sum_axis");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &outerSize;
            args[3] = &reduceSize;


            uint grid = (uint)((outerSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    #endregion

    #region Convolution Operations

    public unsafe void Conv2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW)
    {
        // #1113: the tuned-kernel registry picks Winograd, tiled, direct or im2col + GEMM per shape class; the reference
        // (Conv2DGeneric) is the dispatch this method ran before.
        var args = new TunedConv2DArgs(input, kernel, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight, outWidth,
            kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);
        if (!(args.OutputCount > 0 && Conv2DForwardSlot.TryExecute(args.Shape(), args)))
            Conv2DGeneric(args);
        Synchronize();
    }

    public void Conv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW)
    {
        // Registry dispatch (#1368): the direct kernel or Winograd F(2x2,3x3), chosen per shape class.
        var args = new TunedConv2DBackwardArgs(gradOutput, kernel, gradInput, false, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);
        if (!(batch > 0 && outHeight > 0 && outWidth > 0 && Conv2DBackwardDataSlot.TryExecute(args.Shape(), args)))
            LaunchDxDirect(args);
        Synchronize();
    }

    public void Conv2DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW)
    {
        // Registry dispatch (#1368): the direct kernel or Winograd F(3x3,2x2), chosen per shape class.
        var args = new TunedConv2DBackwardArgs(input, gradOutput, gradKernel, true, batch, inChannels, inHeight, inWidth,
            outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);
        if (!(batch > 0 && outHeight > 0 && outWidth > 0 && Conv2DBackwardFilterSlot.TryExecute(args.Shape(), args)))
            LaunchDwDirect(args);
        Synchronize();
    }
    public unsafe void Conv1D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inLength,
        int outChannels, int outLength, int kernelLength,
        int stride, int padding, int dilation)
    {
        Conv2D(input, kernel, output, batch, inChannels, 1, inLength,
            outChannels, 1, outLength, 1, kernelLength, 1, stride, 0, padding, 1, dilation);
    }

    public unsafe void Conv1DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
        int batch, int inChannels, int inLength,
        int outChannels, int outLength, int kernelLength,
        int stride, int padding, int dilation)
    {
        Conv2DBackwardInput(gradOutput, kernel, gradInput, batch, inChannels, 1, inLength,
            outChannels, 1, outLength, 1, kernelLength, 1, stride, 0, padding, 1, dilation);
    }

    public unsafe void Conv1DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
        int batch, int inChannels, int inLength,
        int outChannels, int outLength, int kernelLength,
        int stride, int padding, int dilation)
    {
        Conv2DBackwardKernel(input, gradOutput, gradKernel, batch, inChannels, 1, inLength,
            outChannels, 1, outLength, 1, kernelLength, 1, stride, 0, padding, 1, dilation);
    }

    public unsafe void Unfold(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int height, int width,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW)
    {
        if (strideH <= 0 || strideW <= 0) throw new ArgumentException("Stride must be positive.");
        int unfoldOutH = (height + 2 * padH - kernelH) / strideH + 1;
        int unfoldOutW = (width + 2 * padW - kernelW) / strideW + 1;
        if (unfoldOutH <= 0 || unfoldOutW <= 0) throw new ArgumentException($"Invalid Unfold output dimensions {unfoldOutH}x{unfoldOutW}.");

        if (!_kernelCache.TryGetValue("im2col", out var im2colKernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: im2col");

        IntPtr inputPtr = input.Handle;
        IntPtr outputPtr = output.Handle;
        int outH = (height + 2 * padH - kernelH) / strideH + 1;
        int outW = (width + 2 * padW - kernelW) / strideW + 1;
        int totalPatches = batch * outH * outW;
        int dilationH = 1, dilationW = 1;

        void** args = stackalloc void*[16];
        args[0] = &inputPtr; args[1] = &outputPtr;
        args[2] = &batch; args[3] = &channels; args[4] = &height; args[5] = &width;
        args[6] = &kernelH; args[7] = &kernelW; args[8] = &strideH; args[9] = &strideW;
        args[10] = &padH; args[11] = &padW; args[12] = &dilationH; args[13] = &dilationW;
        args[14] = &outH; args[15] = &outW; // the kernel reads outW as its 16th parameter

        uint gridX = (uint)((totalPatches + 255) / 256);
        LaunchKernel(im2colKernel, gridX, 256, args);
        Synchronize();
    }

    public unsafe void Fold(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int outputH, int outputW,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW)
    {
        if (strideH <= 0 || strideW <= 0) throw new ArgumentException("Stride must be positive.");

        if (!_kernelCache.TryGetValue("col2im", out var col2imKernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: col2im");

        IntPtr inputPtr = input.Handle;
        IntPtr outputPtr = output.Handle;
        int outH = (outputH + 2 * padH - kernelH) / strideH + 1;
        int outW = (outputW + 2 * padW - kernelW) / strideW + 1;
        int totalSize = batch * channels * outputH * outputW;
        int dilationH = 1, dilationW = 1;

        // Zero output buffer for accumulation
        var memsetResult = HipNativeBindings.hipMemset(output.Handle, 0, (nuint)(totalSize * sizeof(float)));
        HipNativeBindings.CheckError(memsetResult, "hipMemset");

        void** args = stackalloc void*[16];
        args[0] = &inputPtr; args[1] = &outputPtr;
        args[2] = &batch; args[3] = &channels; args[4] = &outputH; args[5] = &outputW;
        args[6] = &kernelH; args[7] = &kernelW; args[8] = &strideH; args[9] = &strideW;
        args[10] = &padH; args[11] = &padW; args[12] = &dilationH; args[13] = &dilationW;
        args[14] = &outH; args[15] = &outW; // the kernel reads outW as its 16th parameter

        uint gridX = (uint)((totalSize + 255) / 256);
        LaunchKernel(col2imKernel, gridX, 256, args);
        Synchronize();
    }

    public unsafe void Conv3D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inDepth, int inHeight, int inWidth,
        int outChannels, int outDepth, int outHeight, int outWidth,
        int kernelD, int kernelH, int kernelW,
        int strideD, int strideH, int strideW,
        int padD, int padH, int padW,
        int dilationD, int dilationH, int dilationW)
    {
        if (!_kernelCache.TryGetValue("conv3d_direct", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: conv3d_direct");

            {
            var pInput = input.Handle;
            var pKernel = kernel.Handle;
            var pOutput = output.Handle;
            void** args = stackalloc void*[25];
            args[0] = &pInput;
            args[1] = &pKernel;
            args[2] = &pOutput;
            args[3] = &batch;
            args[4] = &inChannels;
            args[5] = &inDepth;
            args[6] = &inHeight;
            args[7] = &inWidth;
            args[8] = &outChannels;
            args[9] = &outDepth;
            args[10] = &outHeight;
            args[11] = &outWidth;
            args[12] = &kernelD;
            args[13] = &kernelH;
            args[14] = &kernelW;
            args[15] = &strideD;
            args[16] = &strideH;
            args[17] = &strideW;
            args[18] = &padD;
            args[19] = &padH;
            args[20] = &padW;
            args[21] = &dilationD;
            args[22] = &dilationH;
            args[23] = &dilationW;



            uint gridX = (uint)((outWidth + 7) / 8);
            uint gridY = (uint)((outHeight + 7) / 8);
            uint gridZ = (uint)Math.Min((long)(batch * outChannels * outDepth), MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 8, 8, 1, args);
            Synchronize();

            }
    }

    public unsafe void DepthwiseConv2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW)
    {
        if (!_kernelCache.TryGetValue("depthwise_conv2d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: depthwise_conv2d");

            {
            var pInput = input.Handle;
            var pKernel = kernel.Handle;
            var pOutput = output.Handle;
            void** args = stackalloc void*[15];
            args[0] = &pInput;
            args[1] = &pKernel;
            args[2] = &pOutput;
            args[3] = &batch;
            args[4] = &channels;
            args[5] = &inHeight;
            args[6] = &inWidth;
            args[7] = &outHeight;
            args[8] = &outWidth;
            args[9] = &kernelH;
            args[10] = &kernelW;
            args[11] = &strideH;
            args[12] = &strideW;
            args[13] = &padH;
            args[14] = &padW;


            uint gridX = (uint)((outWidth + 15) / 16);
            uint gridY = (uint)((outHeight + 15) / 16);
            uint gridZ = (uint)Math.Min((long)(batch * channels), MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
            Synchronize();

            }
    }

    public unsafe void ConvTranspose2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int outputPadH, int outputPadW)
    {
        // One GEMM per batch chunk and an overlap-add (PortableConvTransposeGemm) where the kernels built; the
        // one-thread-per-output conv_transpose2d kernel below re-reads every input channel and tap per output.
        if (TryConvTranspose2DGemm(input, kernel, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight,
                outWidth, kernelH, kernelW, strideH, strideW, padH, padW))
        {
            Synchronize();
            return;
        }
        if (!_kernelCache.TryGetValue("conv_transpose2d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: conv_transpose2d");

            {
            var pInput = input.Handle;
            var pKernel = kernel.Handle;
            var pOutput = output.Handle;
            void** args = stackalloc void*[18];
            args[0] = &pInput;
            args[1] = &pKernel;
            args[2] = &pOutput;
            args[3] = &batch;
            args[4] = &inChannels;
            args[5] = &inHeight;
            args[6] = &inWidth;
            args[7] = &outChannels;
            args[8] = &outHeight;
            args[9] = &outWidth;
            args[10] = &kernelH;
            args[11] = &kernelW;
            args[12] = &strideH;
            args[13] = &strideW;
            args[14] = &padH;
            args[15] = &padW;
            args[16] = &outputPadH;
            args[17] = &outputPadW;


            uint gridX = (uint)((outWidth + 15) / 16);
            uint gridY = (uint)((outHeight + 15) / 16);
            uint gridZ = (uint)Math.Min((long)(batch * outChannels), MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
            Synchronize();
            }
    }

    public unsafe void ConvTranspose2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int outputPadH, int outputPadW)
    {
        if (!_kernelCache.TryGetValue("conv_transpose2d_backward_input", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: conv_transpose2d_backward_input");

        int totalInput = batch * inChannels * inHeight * inWidth;
            {
            var pGradOutput = gradOutput.Handle;
            var pKernel = kernel.Handle;
            var pGradInput = gradInput.Handle;
            void** args = stackalloc void*[19];
            args[0] = &pGradOutput;
            args[1] = &pKernel;
            args[2] = &pGradInput;
            args[3] = &batch;
            args[4] = &inChannels;
            args[5] = &inHeight;
            args[6] = &inWidth;
            args[7] = &outChannels;
            args[8] = &outHeight;
            args[9] = &outWidth;
            args[10] = &kernelH;
            args[11] = &kernelW;
            args[12] = &strideH;
            args[13] = &strideW;
            args[14] = &padH;
            args[15] = &padW;
            args[16] = &outputPadH;
            args[17] = &outputPadW;
            args[18] = &totalInput;


            uint grid = (uint)((totalInput + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void ConvTranspose2DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int outputPadH, int outputPadW)
    {
        if (!_kernelCache.TryGetValue("conv_transpose2d_backward_kernel", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: conv_transpose2d_backward_kernel");

        int totalKernel = inChannels * outChannels * kernelH * kernelW;
            {
            var pInput = input.Handle;
            var pGradOutput = gradOutput.Handle;
            var pGradKernel = gradKernel.Handle;
            void** args = stackalloc void*[19];
            args[0] = &pInput;
            args[1] = &pGradOutput;
            args[2] = &pGradKernel;
            args[3] = &batch;
            args[4] = &inChannels;
            args[5] = &inHeight;
            args[6] = &inWidth;
            args[7] = &outChannels;
            args[8] = &outHeight;
            args[9] = &outWidth;
            args[10] = &kernelH;
            args[11] = &kernelW;
            args[12] = &strideH;
            args[13] = &strideW;
            args[14] = &padH;
            args[15] = &padW;
            args[16] = &outputPadH;
            args[17] = &outputPadW;
            args[18] = &totalKernel;


            uint grid = (uint)((totalKernel + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    #endregion

    #region Pooling Operations

    public unsafe void MaxPool2D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer? indices,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW)
    {
        if (kernelH == 2 && kernelW == 2 && strideH == 2 && strideW == 2 && padH == 0 && padW == 0
            && inHeight >= outHeight * 2 && inWidth >= outWidth * 2
            && _kernelCache.TryGetValue("maxpool2d_2x2s2", out var krnl2))
        {
            int planes = batch * channels;
            int total = checked(planes * outHeight * outWidth);
            if (total <= 0) return;
            var pInput2 = input.Handle;
            var pOutput2 = output.Handle;
            var pIndices2 = indices?.Handle ?? IntPtr.Zero;
            int saveIndices2 = indices is not null ? 1 : 0;
            void** args2 = stackalloc void*[9];
            args2[0] = &pInput2;
            args2[1] = &pOutput2;
            args2[2] = &pIndices2;
            args2[3] = &planes;
            args2[4] = &inHeight;
            args2[5] = &inWidth;
            args2[6] = &outHeight;
            args2[7] = &outWidth;
            args2[8] = &saveIndices2;
            uint grid2 = (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl2, grid2, DefaultBlockSize, args2);
            Synchronize();
            return;
        }
        if (!_kernelCache.TryGetValue("maxpool2d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: maxpool2d");

            {
            var pInput = input.Handle;
            var pOutput = output.Handle;
            var pIndices = indices?.Handle ?? IntPtr.Zero;
            int saveIndices = indices is not null ? 1 : 0;
            void** args = stackalloc void*[16];
            args[0] = &pInput;
            args[1] = &pOutput;
            args[2] = &pIndices;
            args[3] = &batch;
            args[4] = &channels;
            args[5] = &inHeight;
            args[6] = &inWidth;
            args[7] = &outHeight;
            args[8] = &outWidth;
            args[9] = &kernelH;
            args[10] = &kernelW;
            args[11] = &strideH;
            args[12] = &strideW;
            args[13] = &padH;
            args[14] = &padW;
            args[15] = &saveIndices;


            uint gridX = (uint)((outWidth + 15) / 16);
            uint gridY = (uint)((outHeight + 15) / 16);
            uint gridZ = (uint)Math.Min((long)(batch * channels), MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
            Synchronize();

            }
    }

    public unsafe void MaxPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW)
    {
        IntPtr _p0 = gradOutput.Handle;
        IntPtr _p1 = indices.Handle;
        IntPtr _p2 = gradInput.Handle;
        void** args = stackalloc void*[9];
        args[0] = &_p0; args[1] = &_p1; args[2] = &_p2;
        args[3] = &batch; args[4] = &channels;
        args[5] = &inHeight; args[6] = &inWidth;
        args[7] = &outHeight; args[8] = &outWidth;

        if (GpuDeterminism.IsActive)
        {
            // Issue #382: deterministic per-input-cell parallelization.
            if (!_kernelCache.TryGetValue("maxpool2d_backward_deterministic", out var krnlD))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: maxpool2d_backward_deterministic");
            uint gDX = (uint)((inWidth + 15) / 16);
            uint gDY = (uint)((inHeight + 15) / 16);
            uint gDZ = (uint)Math.Min((long)(batch * channels), MaxGridDimY);
            LaunchKernel3D(krnlD, gDX, gDY, gDZ, 16, 16, 1, args);
            Synchronize();
            return;
        }

        if (!_kernelCache.TryGetValue("maxpool2d_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: maxpool2d_backward");
        uint gridX = (uint)((outWidth + 15) / 16);
        uint gridY = (uint)((outHeight + 15) / 16);
        uint gridZ = (uint)Math.Min((long)(batch * channels), MaxGridDimY);
        LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
        Synchronize();
    }

    public unsafe void AvgPool2D(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        bool countIncludePad)
    {
        if (kernelH == 2 && kernelW == 2 && strideH == 2 && strideW == 2 && padH == 0 && padW == 0
            && inHeight >= outHeight * 2 && inWidth >= outWidth * 2
            && _kernelCache.TryGetValue("avgpool2d_2x2s2", out var krnl2))
        {
            int planes = batch * channels;
            int total = checked(planes * outHeight * outWidth);
            if (total <= 0) return;
            IntPtr pIn2 = input.Handle;
            IntPtr pOut2 = output.Handle;
            void** args2 = stackalloc void*[7];
            args2[0] = &pIn2;
            args2[1] = &pOut2;
            args2[2] = &planes;
            args2[3] = &inHeight;
            args2[4] = &inWidth;
            args2[5] = &outHeight;
            args2[6] = &outWidth;
            uint grid2 = (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl2, grid2, DefaultBlockSize, args2);
            Synchronize();
            return;
        }
        if (!_kernelCache.TryGetValue("avgpool2d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: avgpool2d");

            {
            int countPadInt = countIncludePad ? 1 : 0;
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[15];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batch;
            args[3] = &channels;
            args[4] = &inHeight;
            args[5] = &inWidth;
            args[6] = &outHeight;
            args[7] = &outWidth;
            args[8] = &kernelH;
            args[9] = &kernelW;
            args[10] = &strideH;
            args[11] = &strideW;
            args[12] = &padH;
            args[13] = &padW;
            args[14] = &countPadInt;


            uint gridX = (uint)((outWidth + 15) / 16);
            uint gridY = (uint)((outHeight + 15) / 16);
            uint gridZ = (uint)Math.Min((long)(batch * channels), MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
            Synchronize();

            }
    }

    public unsafe void AvgPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
        int batch, int channels, int inHeight, int inWidth,
        int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        bool countIncludePad)
    {
        if (!_kernelCache.TryGetValue("avgpool2d_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: avgpool2d_backward");

            {
            int countPadInt = countIncludePad ? 1 : 0;
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = gradInput.Handle;
            void** args = stackalloc void*[15];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batch;
            args[3] = &channels;
            args[4] = &inHeight;
            args[5] = &inWidth;
            args[6] = &outHeight;
            args[7] = &outWidth;
            args[8] = &kernelH;
            args[9] = &kernelW;
            args[10] = &strideH;
            args[11] = &strideW;
            args[12] = &padH;
            args[13] = &padW;
            args[14] = &countPadInt;


            uint gridX = (uint)((inWidth + 15) / 16);
            uint gridY = (uint)((inHeight + 15) / 16);
            uint gridZ = (uint)Math.Min((long)(batch * channels), MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
            Synchronize();

            }
    }

    public unsafe void GlobalAvgPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int height, int width)
    {
        int planes = batch * channels;
        if (planes <= 0) return;
        if (!_kernelCache.TryGetValue("global_avgpool2d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: global_avgpool2d");

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batch;
            args[3] = &channels;
            args[4] = &height;
            args[5] = &width;

            // One 256-thread workgroup per (b, c) plane for shared-memory parallel reduction.
            LaunchKernel(krnl, (uint)planes, 256u, args);
            Synchronize();
            }
    }

    public unsafe void GlobalMaxPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int height, int width)
    {
        // Overload without indices - call main implementation with null indices
        GlobalMaxPool2D(input, output, (IGpuBuffer?)null, batch, channels, height, width);
    }

    // Interface implementation for non-nullable indices (required for backward pass)
    void IDirectGpuBackend.GlobalMaxPool2D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer indices, int batch, int channels, int height, int width)
        => GlobalMaxPool2D(input, output, (IGpuBuffer?)indices, batch, channels, height, width);

    public unsafe void GlobalMaxPool2D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer? indices, int batch, int channels, int height, int width)
    {
        if (!_kernelCache.TryGetValue("global_maxpool2d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: global_maxpool2d");

        int saveIndices = indices is not null ? 1 : 0;
        IntPtr indicesPtr = indices?.Handle ?? IntPtr.Zero;

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[8];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &indicesPtr;
            args[3] = &batch;
            args[4] = &channels;
            args[5] = &height;
            args[6] = &width;
            args[7] = &saveIndices;


            uint grid = (uint)((batch * channels + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void GlobalAvgPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batch, int channels, int height, int width)
    {
        if (!_kernelCache.TryGetValue("global_avgpool2d_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: global_avgpool2d_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = gradInput.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batch;
            args[3] = &channels;
            args[4] = &height;
            args[5] = &width;


            int totalElements = batch * channels * height * width;
            uint grid = (uint)((totalElements + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void GlobalMaxPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput, int batch, int channels, int height, int width)
    {
        Fill(gradInput, 0f, batch * channels * height * width);

        int totalOutputs = batch * channels;
        uint grid = (uint)((totalOutputs + DefaultBlockSize - 1) / DefaultBlockSize);

        IntPtr _p0 = gradOutput.Handle;
        IntPtr _p1 = indices.Handle;
        IntPtr _p2 = gradInput.Handle;
        void** args = stackalloc void*[7];
        args[0] = &_p0; args[1] = &_p1; args[2] = &_p2;
        args[3] = &batch; args[4] = &channels;
        args[5] = &height; args[6] = &width;

        string kernelName = GpuDeterminism.IsActive
            ? "global_maxpool2d_backward_deterministic"
            : "global_maxpool2d_backward";
        if (!_kernelCache.TryGetValue(kernelName, out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: " + kernelName);

        LaunchKernel(krnl, grid, DefaultBlockSize, args);
        Synchronize();
    }

    public unsafe void AdaptiveAvgPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth)
    {
        if (outHeight == 1 && outWidth == 1)
        {
            GlobalAvgPool2D(input, output, batch, channels, inHeight, inWidth);
            return;
        }
        if (!_kernelCache.TryGetValue("adaptive_avgpool2d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: adaptive_avgpool2d");

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[8];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batch;
            args[3] = &channels;
            args[4] = &inHeight;
            args[5] = &inWidth;
            args[6] = &outHeight;
            args[7] = &outWidth;


            uint gridX = (uint)((outWidth + 15) / 16);
            uint gridY = (uint)((outHeight + 15) / 16);
            uint gridZ = (uint)Math.Min((long)(batch * channels), MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
            Synchronize();
            }
    }

    public unsafe void MaxPool3D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer? indices,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int outDepth, int outHeight, int outWidth,
        int kernelD, int kernelH, int kernelW,
        int strideD, int strideH, int strideW)
    {
        if (!_kernelCache.TryGetValue("maxpool3d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: maxpool3d");

        int saveIndices = indices is not null ? 1 : 0;
        IntPtr indicesPtr = indices?.Handle ?? IntPtr.Zero;

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[18];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &indicesPtr;
            args[3] = &batch;
            args[4] = &channels;
            args[5] = &inDepth;
            args[6] = &inHeight;
            args[7] = &inWidth;
            args[8] = &outDepth;
            args[9] = &outHeight;
            args[10] = &outWidth;
            args[11] = &kernelD;
            args[12] = &kernelH;
            args[13] = &kernelW;
            args[14] = &strideD;
            args[15] = &strideH;
            args[16] = &strideW;
            args[17] = &saveIndices;


            uint gridX = (uint)((outWidth + 7) / 8);
            uint gridY = (uint)((outHeight + 7) / 8);
            uint gridZ = (uint)Math.Min((long)(batch * channels * outDepth), MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 8, 8, 1, args);
            Synchronize();
            }
    }

    public unsafe void MaxPool3DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int outDepth, int outHeight, int outWidth)
    {
        IntPtr _p0 = gradOutput.Handle;
        IntPtr _p1 = indices.Handle;
        IntPtr _p2 = gradInput.Handle;
        void** args = stackalloc void*[11];
        args[0] = &_p0; args[1] = &_p1; args[2] = &_p2;
        args[3] = &batch; args[4] = &channels;
        args[5] = &inDepth; args[6] = &inHeight; args[7] = &inWidth;
        args[8] = &outDepth; args[9] = &outHeight; args[10] = &outWidth;

        if (GpuDeterminism.IsActive)
        {
            // Issue #382: per-input-cell parallelization.
            if (!_kernelCache.TryGetValue("maxpool3d_backward_deterministic", out var krnlD))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: maxpool3d_backward_deterministic");
            uint gDX = (uint)((inWidth + 7) / 8);
            uint gDY = (uint)((inHeight + 7) / 8);
            uint gDZ = (uint)Math.Min((long)(batch * channels * inDepth), MaxGridDimY);
            LaunchKernel3D(krnlD, gDX, gDY, gDZ, 8, 8, 1, args);
            Synchronize();
            return;
        }

        if (!_kernelCache.TryGetValue("maxpool3d_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: maxpool3d_backward");
        uint gridX = (uint)((outWidth + 7) / 8);
        uint gridY = (uint)((outHeight + 7) / 8);
        uint gridZ = (uint)Math.Min((long)(batch * channels * outDepth), MaxGridDimY);
        LaunchKernel3D(krnl, gridX, gridY, gridZ, 8, 8, 1, args);
        Synchronize();
    }

    public unsafe void NearestNeighborUpsample3D(IGpuBuffer input, IGpuBuffer output,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int scaleD, int scaleH, int scaleW)
    {
        if (!_kernelCache.TryGetValue("nearest_upsample3d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: nearest_upsample3d");

        int outDepth = inDepth * scaleD;
        int outHeight = inHeight * scaleH;
        int outWidth = inWidth * scaleW;

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[10];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batch;
            args[3] = &channels;
            args[4] = &inDepth;
            args[5] = &inHeight;
            args[6] = &inWidth;
            args[7] = &scaleD;
            args[8] = &scaleH;
            args[9] = &scaleW;


            uint gridX = (uint)((outWidth + 7) / 8);
            uint gridY = (uint)((outHeight + 7) / 8);
            uint gridZ = (uint)Math.Min((long)(batch * channels * outDepth), MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 8, 8, 1, args);
            Synchronize();
            }
    }

    public unsafe void NearestNeighborUpsample3DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
        int batch, int channels,
        int inDepth, int inHeight, int inWidth,
        int scaleD, int scaleH, int scaleW)
    {
        IntPtr _p0 = gradOutput.Handle;
        IntPtr _p1 = gradInput.Handle;
        void** args = stackalloc void*[10];
        args[0] = &_p0; args[1] = &_p1;
        args[2] = &batch; args[3] = &channels;
        args[4] = &inDepth; args[5] = &inHeight; args[6] = &inWidth;
        args[7] = &scaleD; args[8] = &scaleH; args[9] = &scaleW;

        if (GpuDeterminism.IsActive)
        {
            // Issue #382: per-input-cell scan of scale-cube output cells.
            if (!_kernelCache.TryGetValue("nearest_upsample3d_backward_deterministic", out var krnlD))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: nearest_upsample3d_backward_deterministic");
            uint gDX = (uint)((inWidth + 7) / 8);
            uint gDY = (uint)((inHeight + 7) / 8);
            uint gDZ = (uint)Math.Min((long)(batch * channels * inDepth), MaxGridDimY);
            LaunchKernel3D(krnlD, gDX, gDY, gDZ, 8, 8, 1, args);
            Synchronize();
            return;
        }

        if (!_kernelCache.TryGetValue("nearest_upsample3d_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: nearest_upsample3d_backward");
        int outDepth = inDepth * scaleD;
        int outHeight = inHeight * scaleH;
        int outWidth = inWidth * scaleW;
        uint gridX = (uint)((outWidth + 7) / 8);
        uint gridY = (uint)((outHeight + 7) / 8);
        uint gridZ = (uint)Math.Min((long)(batch * channels * outDepth), MaxGridDimY);
        LaunchKernel3D(krnl, gridX, gridY, gridZ, 8, 8, 1, args);
        Synchronize();
    }

    #endregion

    #region Normalization Operations

    public unsafe void BatchNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer runningMean, IGpuBuffer runningVar, IGpuBuffer saveMean, IGpuBuffer saveInvVar,
        int batch, int channels, int spatialSize, float epsilon, float momentum, bool training)
    {
        if (!_kernelCache.TryGetValue("batchnorm_forward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: batchnorm_forward");

            {
            int trainingInt = training ? 1 : 0;
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            IntPtr _p2 = gamma.Handle;
            IntPtr _p3 = beta.Handle;
            IntPtr _p4 = runningMean.Handle;
            IntPtr _p5 = runningVar.Handle;
            IntPtr _p6 = saveMean.Handle;
            IntPtr _p7 = saveInvVar.Handle;
            void** args = stackalloc void*[14];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &_p6;
            args[7] = &_p7;
            args[8] = &batch;
            args[9] = &channels;
            args[10] = &spatialSize;
            args[11] = &epsilon;
            args[12] = &momentum;
            args[13] = &trainingInt;


            uint grid = (uint)((channels + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe bool TryFusedBatchNormActivation(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer runningMean, IGpuBuffer runningVar, IGpuBuffer saveMean, IGpuBuffer saveInvVar,
        int batch, int channels, int spatialSize, float epsilon, float momentum, bool training,
        FusedActivationType activation)
    {
        if (training || activation == FusedActivationType.None)
            return false;

        string kernelName = activation switch
        {
            FusedActivationType.ReLU => "batchnorm_relu",
            FusedActivationType.GELU => "batchnorm_gelu",
            FusedActivationType.Sigmoid => "batchnorm_sigmoid",
            FusedActivationType.Tanh => "batchnorm_tanh",
            _ => ""
        };

        if (string.IsNullOrEmpty(kernelName) || !_kernelCache.TryGetValue(kernelName, out var krnl))
            return false;

        int totalSize = batch * channels * spatialSize;
        uint grid = (uint)((totalSize + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr _p0 = input.Handle;
        IntPtr _p1 = output.Handle;
        IntPtr _p2 = gamma.Handle;
        IntPtr _p3 = beta.Handle;
        IntPtr _p4 = runningMean.Handle;
        IntPtr _p5 = runningVar.Handle;
        void** args = stackalloc void*[10];
        args[0] = &_p0;
        args[1] = &_p1;
        args[2] = &_p2;
        args[3] = &_p3;
        args[4] = &_p4;
        args[5] = &_p5;
        args[6] = &batch;
        args[7] = &channels;
        args[8] = &spatialSize;
        args[9] = &epsilon;
        LaunchKernel(krnl, grid, DefaultBlockSize, args);
        Synchronize();
        return true;
    }

    public unsafe void BatchNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
        int batch, int channels, int spatialSize, float epsilon)
    {
        if (!_kernelCache.TryGetValue("batchnorm_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: batchnorm_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gamma.Handle;
            IntPtr _p3 = saveMean.Handle;
            IntPtr _p4 = saveInvVar.Handle;
            IntPtr _p5 = gradInput.Handle;
            IntPtr _p6 = gradGamma.Handle;
            IntPtr _p7 = gradBeta.Handle;
            void** args = stackalloc void*[12];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &_p6;
            args[7] = &_p7;
            args[8] = &batch;
            args[9] = &channels;
            args[10] = &spatialSize;
            args[11] = &epsilon;


            uint grid = (uint)((channels + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void LayerNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batchSize, int normalizedSize, float epsilon)
    {
        var args = new TunedLayerNormArgs(input, output, gamma, beta, saveMean, saveInvVar, batchSize, normalizedSize, epsilon);
        if (!(batchSize > 0 && normalizedSize > 0 && LayerNormSlot.TryExecute(RowShape(batchSize, normalizedSize), args)))
            LayerNormReference(args);
        Synchronize();
    }


    public unsafe void LayerNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
        int batchSize, int normalizedSize, float epsilon)
    {
        bool rowsValid = batchSize > 0 && normalizedSize > 0;
        var inputGradArgs = new TunedNormBackwardArgs(gradOutput, input, gamma, saveMean, saveInvVar, gradInput, null,
            batchSize, normalizedSize);
        if (!(rowsValid && LayerNormBackwardSlot.TryExecute(RowShape(batchSize, normalizedSize), inputGradArgs)))
            LayerNormBackwardInputReference(inputGradArgs);
        var paramArgs = new TunedNormBackwardArgs(gradOutput, input, null, saveMean, saveInvVar, gradGamma, gradBeta,
            batchSize, normalizedSize);
        if (!(rowsValid && LayerNormGradParametersSlot.TryExecute(RowShape(batchSize, normalizedSize), paramArgs)))
            ColumnGradReference(rms: false, paramArgs);
        Synchronize();
    }


    public unsafe void GroupNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batch, int numGroups, int channels, int spatialSize, float epsilon)
    {
        if (!_kernelCache.TryGetValue("groupnorm_forward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: groupnorm_forward");

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            IntPtr _p2 = gamma.Handle;
            IntPtr _p3 = beta.Handle;
            IntPtr _p4 = saveMean.Handle;
            IntPtr _p5 = saveInvVar.Handle;
            void** args = stackalloc void*[11];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &batch;
            args[7] = &numGroups;
            args[8] = &channels;
            args[9] = &spatialSize;
            args[10] = &epsilon;


            uint grid = (uint)((batch * numGroups + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void InstanceNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batch, int channels, int spatialSize, float epsilon)
    {
        if (!_kernelCache.TryGetValue("instancenorm_forward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: instancenorm_forward");

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            IntPtr _p2 = gamma.Handle;
            IntPtr _p3 = beta.Handle;
            IntPtr _p4 = saveMean.Handle;
            IntPtr _p5 = saveInvVar.Handle;
            void** args = stackalloc void*[10];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &batch;
            args[7] = &channels;
            args[8] = &spatialSize;
            args[9] = &epsilon;


            uint grid = (uint)((batch * channels + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void InstanceNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
        IGpuBuffer saveMean, IGpuBuffer saveInvVar,
        IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
        int batch, int channels, int spatialSize, float epsilon)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        // Validate input dimensions
        long expectedInputSize = (long)batch * channels * spatialSize;
        if (expectedInputSize > int.MaxValue)
            throw new ArgumentException($"InstanceNormBackward: Total size {expectedInputSize} exceeds int.MaxValue.");

        int totalSize = (int)expectedInputSize;
        int statsSize = batch * channels;

        if (gradOutput.Size < totalSize)
            throw new ArgumentException($"InstanceNormBackward: gradOutput size {gradOutput.Size} is less than expected {totalSize}.");
        if (input.Size < totalSize)
            throw new ArgumentException($"InstanceNormBackward: input size {input.Size} is less than expected {totalSize}.");
        if (gamma.Size < channels)
            throw new ArgumentException($"InstanceNormBackward: gamma size {gamma.Size} is less than channels {channels}.");
        if (saveMean.Size < statsSize)
            throw new ArgumentException($"InstanceNormBackward: saveMean size {saveMean.Size} is less than expected {statsSize}.");
        if (saveInvVar.Size < statsSize)
            throw new ArgumentException($"InstanceNormBackward: saveInvVar size {saveInvVar.Size} is less than expected {statsSize}.");
        if (gradInput.Size < totalSize)
            throw new ArgumentException($"InstanceNormBackward: gradInput size {gradInput.Size} is less than expected {totalSize}.");
        if (gradGamma.Size < channels)
            throw new ArgumentException($"InstanceNormBackward: gradGamma size {gradGamma.Size} is less than channels {channels}.");
        if (gradBeta.Size < channels)
            throw new ArgumentException($"InstanceNormBackward: gradBeta size {gradBeta.Size} is less than channels {channels}.");

        if (!_kernelCache.TryGetValue("instancenorm_backward_sums", out var sumsKernel) ||
            !_kernelCache.TryGetValue("instancenorm_backward", out var backwardKernel))
            throw new GpuCapabilityUnavailableException("HIP InstanceNormBackward kernels are unavailable.");

        {
            // Allocate temporary buffers for intermediate sums
            using var sumDy = AllocateBuffer(statsSize);
            using var sumDyXhat = AllocateBuffer(statsSize);

            // Zero out accumulated buffers (gradGamma, gradBeta use atomicAdd)
            Fill(gradGamma, 0f, channels);
            Fill(gradBeta, 0f, channels);
            Fill(sumDy, 0f, statsSize);
            Fill(sumDyXhat, 0f, statsSize);

            // Kernel expects N, C, H, W; we have batch, channels, spatialSize
            // Set H=spatialSize, W=1 to match the expected layout
            int N = batch;
            int C = channels;
            int H = spatialSize;
            int W = 1;

            uint grid = (uint)((totalSize + DefaultBlockSize - 1) / DefaultBlockSize);

            // Pass 1: Compute sums.
            // Issue #382: under DeterministicMode, dispatch to the per-output-cell
            // split kernels (per-channel for gradGamma/gradBeta, per-instance for
            // sumDy/sumDyXhat). Each owns one output cell — no atomics.
            // CodeRabbit (#390): fail closed when the deterministic kernels are
            // unavailable. Silently falling through to instancenorm_backward_sums
            // reintroduces atomic accumulation while GpuDeterminism.IsActive is
            // still true, breaking the deterministic-mode contract.
            if (GpuDeterminism.IsActive)
            {
                if (!_kernelCache.TryGetValue("instancenorm_backward_sums_per_channel_deterministic", out var sumsPerChannelD)
                    || !_kernelCache.TryGetValue("instancenorm_backward_sums_per_instance_deterministic", out var sumsPerInstanceD))
                {
                    throw new InvalidOperationException(
                        "Deterministic InstanceNormBackward kernels are unavailable on this HIP backend. " +
                        "GpuDeterminism.IsActive is true but " +
                        "'instancenorm_backward_sums_per_channel_deterministic' and/or " +
                        "'instancenorm_backward_sums_per_instance_deterministic' are missing from the kernel cache. " +
                        "Disable GpuDeterminism or route to the CPU fallback for this op.");
                }

                IntPtr _p0 = gradOutput.Handle;
                IntPtr _p1 = input.Handle;
                IntPtr _p2 = saveMean.Handle;
                IntPtr _p3 = saveInvVar.Handle;
                IntPtr _p4 = gradGamma.Handle;
                IntPtr _p5 = gradBeta.Handle;
                void** argsPc = stackalloc void*[10];
                argsPc[0] = &_p0; argsPc[1] = &_p1; argsPc[2] = &_p2; argsPc[3] = &_p3;
                argsPc[4] = &_p4; argsPc[5] = &_p5;
                argsPc[6] = &N; argsPc[7] = &C; argsPc[8] = &H; argsPc[9] = &W;
                uint gridPc = (uint)((C + DefaultBlockSize - 1) / DefaultBlockSize);
                LaunchKernel(sumsPerChannelD, gridPc, DefaultBlockSize, argsPc);

                IntPtr _gPtr = gamma.Handle;
                IntPtr _sdyPtr = sumDy.Handle;
                IntPtr _sdyxhatPtr = sumDyXhat.Handle;
                void** argsPi = stackalloc void*[11];
                argsPi[0] = &_p0; argsPi[1] = &_p1; argsPi[2] = &_p2; argsPi[3] = &_p3;
                argsPi[4] = &_gPtr; argsPi[5] = &_sdyPtr; argsPi[6] = &_sdyxhatPtr;
                argsPi[7] = &N; argsPi[8] = &C; argsPi[9] = &H; argsPi[10] = &W;
                int nc = N * C;
                uint gridPi = (uint)((nc + DefaultBlockSize - 1) / DefaultBlockSize);
                LaunchKernel(sumsPerInstanceD, gridPi, DefaultBlockSize, argsPi);
                Synchronize();
            }
            else
            {
                IntPtr _p0 = gradOutput.Handle;
                IntPtr _p1 = input.Handle;
                IntPtr _p2 = saveMean.Handle;
                IntPtr _p3 = saveInvVar.Handle;
                IntPtr _p4 = gamma.Handle;
                IntPtr _p5 = sumDy.Handle;
                IntPtr _p6 = sumDyXhat.Handle;
                IntPtr _p7 = gradGamma.Handle;
                IntPtr _p8 = gradBeta.Handle;
                void** args1 = stackalloc void*[13];
                args1[0] = &_p0;
                args1[1] = &_p1;
                args1[2] = &_p2;
                args1[3] = &_p3;
                args1[4] = &_p4;
                args1[5] = &_p5;
                args1[6] = &_p6;
                args1[7] = &_p7;
                args1[8] = &_p8;
                args1[9] = &N;
                args1[10] = &C;
                args1[11] = &H;
                args1[12] = &W;


                LaunchKernel(sumsKernel, grid, DefaultBlockSize, args1);
                Synchronize();
            }

            // Pass 2: Compute final input gradients
                {
                IntPtr _p0 = gradOutput.Handle;
                IntPtr _p1 = input.Handle;
                IntPtr _p2 = saveMean.Handle;
                IntPtr _p3 = saveInvVar.Handle;
                IntPtr _p4 = gamma.Handle;
                IntPtr _p5 = sumDy.Handle;
                IntPtr _p6 = sumDyXhat.Handle;
                IntPtr _p7 = gradInput.Handle;
                void** args2 = stackalloc void*[12];
                args2[0] = &_p0;
                args2[1] = &_p1;
                args2[2] = &_p2;
                args2[3] = &_p3;
                args2[4] = &_p4;
                args2[5] = &_p5;
                args2[6] = &_p6;
                args2[7] = &_p7;
                args2[8] = &N;
                args2[9] = &C;
                args2[10] = &H;
                args2[11] = &W;


                LaunchKernel(backwardKernel, grid, DefaultBlockSize, args2);
                Synchronize();
                }

            return;
        }

    }

    public unsafe void RmsNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer saveRms,
        int batchSize, int normalizedSize, float epsilon)
    {
        if (!_kernelCache.TryGetValue("rmsnorm_forward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: rmsnorm_forward");

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            IntPtr _p2 = gamma.Handle;
            IntPtr _p3 = saveRms.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &batchSize;
            args[5] = &normalizedSize;
            args[6] = &epsilon;


            uint grid = (uint)((batchSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void RmsNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma, IGpuBuffer saveRms,
        IGpuBuffer gradInput, IGpuBuffer gradGamma, int batchSize, int normalizedSize, float epsilon)
    {
        if (!_kernelCache.TryGetValue("rmsnorm_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: rmsnorm_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gamma.Handle;
            IntPtr _p3 = saveRms.Handle;
            IntPtr _p4 = gradInput.Handle;
            IntPtr _p5 = gradGamma.Handle;
            void** args = stackalloc void*[9];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &batchSize;
            args[7] = &normalizedSize;
            args[8] = &epsilon;


            uint grid = (uint)batchSize;
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        // Compute gradGamma
        var gammaArgs = new TunedNormBackwardArgs(gradOutput, input, null, saveRms, null, gradGamma, null, batchSize, normalizedSize);
        if (!(batchSize > 0 && normalizedSize > 0
              && RmsNormGradGammaSlot.TryExecute(RowShape(batchSize, normalizedSize), gammaArgs)))
            ColumnGradReference(rms: true, gammaArgs);
        Synchronize();
    }

    #endregion

    #region Dropout Operations

    public unsafe void Dropout(IGpuBuffer input, IGpuBuffer output, IGpuBuffer mask, int size, float dropoutRate, ulong seed, bool training)
    {
        if (size <= 0) return;
        if (!_kernelCache.TryGetValue("dropout_dotnet_random_serial", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: dropout_dotnet_random_serial");
        bool sharedOutputs = ReferenceEquals(output, mask);
        bool maskAliasesInput = ReferenceEquals(mask, input);
        using var outputTemporary = sharedOutputs ? AllocateBuffer(size) : null;
        using var maskTemporary = sharedOutputs || maskAliasesInput ? AllocateBuffer(size) : null;
        IGpuBuffer outputTarget = outputTemporary ?? output, maskTarget = maskTemporary ?? mask;
        IntPtr inputPointer = input.Handle, outputPointer = outputTarget.Handle, maskPointer = maskTarget.Handle;
        int seedValue = (int)(seed % int.MaxValue), trainingValue = training ? 1 : 0;
        void** args = stackalloc void*[7];
        args[0] = &inputPointer; args[1] = &outputPointer; args[2] = &maskPointer; args[3] = &size;
        args[4] = &dropoutRate; args[5] = &seedValue; args[6] = &trainingValue;
        LaunchKernel(kernel, 1, 1, args);
        Synchronize();
        if (outputTemporary is not null) Copy(outputTemporary, output, size);
        if (maskTemporary is not null) Copy(maskTemporary, mask, size);
    }

    public unsafe void DropoutBackward(IGpuBuffer gradOutput, IGpuBuffer mask, IGpuBuffer gradInput, int size, float dropoutRate)
    {
        if (!_kernelCache.TryGetValue("dropout_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: dropout_backward");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = mask.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe bool TryFusedBiasDropout(IGpuBuffer input, IGpuBuffer output, IGpuBuffer bias, IGpuBuffer mask,
        int rows, int cols, float dropoutRate, float scale)
    {
        if (!_kernelCache.TryGetValue("bias_dropout", out var kernel))
            return false;

        uint gridX = (uint)((cols + DefaultBlockSize - 1) / DefaultBlockSize);
        uint gridY = (uint)Math.Min((long)rows, MaxGridDimY);
        IntPtr inputPtr = input.Handle;
        IntPtr outputPtr = output.Handle;
        IntPtr biasPtr = bias.Handle;
        IntPtr maskPtr = mask.Handle;
        void** args = stackalloc void*[8];
        args[0] = &inputPtr;
        args[1] = &outputPtr;
        args[2] = &biasPtr;
        args[3] = &maskPtr;
        args[4] = &rows;
        args[5] = &cols;
        args[6] = &dropoutRate;
        args[7] = &scale;

        LaunchKernel2D(kernel, gridX, gridY, (uint)DefaultBlockSize, 1, args);
        Synchronize();
        return true;
    }

    #endregion

    #region Embedding Operations

    public unsafe void Embedding(IGpuBuffer indices, IGpuBuffer embeddingTable, IGpuBuffer output, int numIndices, int embeddingDim)
    {
        if (!_kernelCache.TryGetValue("embedding_forward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: embedding_forward");

            {
            IntPtr _p0 = indices.Handle;
            IntPtr _p1 = embeddingTable.Handle;
            IntPtr _p2 = output.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &numIndices;
            args[4] = &embeddingDim;


            uint grid = (uint)((numIndices + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void EmbeddingBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradEmbedding, int numIndices, int embeddingDim, int vocabSize)
    {
        IntPtr _p0 = gradOutput.Handle;
        IntPtr _p1 = indices.Handle;
        IntPtr _p2 = gradEmbedding.Handle;

        if (GpuDeterminism.IsActive)
        {
            // Issue #382: atomicAdd in embedding_backward is FP-non-deterministic
            // across runs. Route to the atomic-free variant — one thread per (v, d).
            if (!_kernelCache.TryGetValue("embedding_backward_deterministic", out var krnlD))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: embedding_backward_deterministic");

            void** argsD = stackalloc void*[6];
            argsD[0] = &_p0;
            argsD[1] = &_p1;
            argsD[2] = &_p2;
            argsD[3] = &numIndices;
            argsD[4] = &embeddingDim;
            argsD[5] = &vocabSize;

            uint gridX = (uint)((embeddingDim + 15) / 16);
            uint gridY = (uint)((vocabSize + 15) / 16);
            LaunchKernel2D(krnlD, gridX, gridY, 16, 16, argsD);
            Synchronize();
            return;
        }

        if (!_kernelCache.TryGetValue("embedding_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: embedding_backward");

        void** args = stackalloc void*[6];
        args[0] = &_p0;
        args[1] = &_p1;
        args[2] = &_p2;
        args[3] = &numIndices;
        args[4] = &embeddingDim;
        args[5] = &vocabSize;

        uint grid = (uint)((numIndices + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(krnl, grid, DefaultBlockSize, args);
        Synchronize();
    }

    // Int buffers share the float allocation paths (same width); the tag is what tells a reader the bits are int32.
    public IGpuBuffer AllocateIntBuffer(int size) => GpuBufferTyping.Tag(AllocateIntBufferCore(size), GpuElementType.Int32);

    private IGpuBuffer AllocateIntBufferCore(int size) => AllocateBuffer(size);

    /// <inheritdoc/>
    public void UploadIntBufferInPlace(int[] data, IGpuBuffer buffer)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (data.Length > buffer.Size)
            throw new ArgumentException($"Host data ({data.Length}) exceeds buffer capacity ({buffer.Size}).", nameof(data));
        if (data.Length == 0) return;
        if (buffer.Handle == IntPtr.Zero)
            throw new ObjectDisposedException(nameof(buffer));
        GpuLaunchProbe.OnUpload(data, sizeof(int), GpuBackendType.Hip);

        GCHandle handle = GCHandle.Alloc(data, GCHandleType.Pinned);
        try
        {
            var result = HipNativeBindings.hipMemcpy(
                buffer.Handle,
                handle.AddrOfPinnedObject(),
                (UIntPtr)(data.Length * sizeof(int)),
                HipMemcpyKind.HostToDevice);
            HipNativeBindings.CheckError(result, "hipMemcpy H2D (in-place int upload)");
        }
        finally
        {
            handle.Free();
        }
    }

    /// <inheritdoc/>
    public unsafe void UploadBufferInPlace([ReadOnlyOperand] float[] data, IGpuBuffer buffer)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (data.Length > buffer.Size)
            throw new ArgumentException($"Host data ({data.Length}) exceeds buffer capacity ({buffer.Size}).", nameof(data));
        if (buffer.Handle == IntPtr.Zero)
            throw new ObjectDisposedException(nameof(buffer));
        if (data.Length == 0) return;
        GpuLaunchProbe.OnUpload(data, sizeof(float), GpuBackendType.Hip);

        fixed (float* dataPtr = data)
        {
            var result = HipNativeBindings.hipMemcpy(
                buffer.Handle,
                (IntPtr)dataPtr,
                (UIntPtr)((ulong)data.Length * sizeof(float)),
                HipMemcpyKind.HostToDevice);
            HipNativeBindings.CheckError(result, "hipMemcpy H2D (in-place float upload)");
        }
    }

    // Int buffers share the float allocation paths (same width); the tag is what tells a reader the bits are int32.
    public IGpuBuffer AllocateIntBuffer(int[] data) => GpuBufferTyping.Tag(AllocateIntBufferCore(data), GpuElementType.Int32);

    private unsafe IGpuBuffer AllocateIntBufferCore(int[] data)
    {
        if (data is not null && ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)data.Length * sizeof(float), (this, data),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest && data is not null)
            return BufferAllocationDiagnostics.Observe("HIP", (long)data.Length * sizeof(float), (this, data),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        if (data is null) throw new ArgumentNullException(nameof(data));
        IntPtr devicePtr = IntPtr.Zero;
        var size = data.Length;
        long sizeInBytes = (long)size * sizeof(int);
        var sizeBytes = (UIntPtr)((ulong)sizeInBytes);
        // Issue #285: per-allocation cap check before hipMalloc.
        GpuBufferSizeGuard.EnsureFits("HIP", sizeInBytes, MaxBufferAllocBytes, DeviceName);
        GpuLaunchProbe.OnUpload(data, sizeof(int), GpuBackendType.Hip);

        DrainCollectedBuffers();
        if (_bufferPool.TryRentForBackend(size, this, out var pooled) && pooled != null)
        {
            pooled.ReclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation(sizeInBytes);
            fixed (int* dataPtr = data)
            {
                var copyPooled = HipNativeBindings.hipMemcpy(
                    pooled.Handle,
                    (IntPtr)dataPtr,
                    sizeBytes,
                    HipMemcpyKind.HostToDevice);
                HipNativeBindings.CheckError(copyPooled, "hipMemcpy H2D (int)");
            }
            return pooled;
        }

        int physicalCapacity = ResolvePooledAllocationCapacity(size, sizeof(int));
        var allocBytes = (UIntPtr)((ulong)physicalCapacity * sizeof(int));
        var result = HipMallocReclaiming(ref devicePtr, allocBytes, out long reclaimEpoch);
        if (result == HipError.ErrorOutOfMemory && physicalCapacity > size)
        {
            physicalCapacity = size;
            allocBytes = sizeBytes;
            result = HipMallocReclaiming(ref devicePtr, allocBytes, out reclaimEpoch);
        }
        HipNativeBindings.CheckError(result, "hipMalloc(int)");

        try
        {
            fixed (int* dataPtr = data)
            {
                result = HipNativeBindings.hipMemcpy(
                    devicePtr,
                    (IntPtr)dataPtr,
                    sizeBytes,
                    HipMemcpyKind.HostToDevice);
                HipNativeBindings.CheckError(result, "hipMemcpy H2D (int)");
            }
        }
        catch
        {
            HipNativeBindings.hipFree(devicePtr);
            DeviceMemoryAccount.SettleAdmission();
            DeviceMemoryReclaim.OnDeviceRelease((long)(ulong)allocBytes, reclaimEpoch);
            throw;
        }

        return new HipGpuBuffer(devicePtr, size, this, ReturnBufferToPool, _memoryAccount, capacity: physicalCapacity) { ReclaimEpoch = reclaimEpoch };
    }

    #region Locally Connected Convolution Operations

    public unsafe void LocallyConnectedConv2D(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer? bias, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW)
    {
        if (!_kernelCache.TryGetValue("locally_connected_conv2d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: locally_connected_conv2d");

            {
            var pInput = input.Handle;
            var pWeights = weights.Handle;
            var pBias = bias?.Handle ?? IntPtr.Zero;
            var pOutput = output.Handle;
            int hasBias = bias != null ? 1 : 0;
            void** args = stackalloc void*[16];
            args[0] = &pInput;
            args[1] = &pWeights;
            args[2] = &pBias;
            args[3] = &pOutput;
            args[4] = &batch;
            args[5] = &inChannels;
            args[6] = &inHeight;
            args[7] = &inWidth;
            args[8] = &outChannels;
            args[9] = &outHeight;
            args[10] = &outWidth;
            args[11] = &kernelH;
            args[12] = &kernelW;
            args[13] = &strideH;
            // The kernel declares strideW and hasBias as its last two parameters; without them it read both from past
            // the end of this array.
            args[14] = &strideW;
            args[15] = &hasBias;



            // Grid dimensions: outWidth x outHeight x (batch * outChannels)
            uint gridX = (uint)((outWidth + 15) / 16);
            uint gridY = (uint)((outHeight + 15) / 16);
            uint gridZ = (uint)Math.Min((long)(batch * outChannels), MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
            Synchronize();

            }
    }

    public unsafe void LocallyConnectedConv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer weights, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW)
    {
        if (!_kernelCache.TryGetValue("locally_connected_conv2d_backward_input", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: locally_connected_conv2d_backward_input");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = weights.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[14];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batch;
            args[4] = &inChannels;
            args[5] = &inHeight;
            args[6] = &inWidth;
            args[7] = &outChannels;
            args[8] = &outHeight;
            args[9] = &outWidth;
            args[10] = &kernelH;
            args[11] = &kernelW;
            args[12] = &strideH;
            args[13] = &strideW;


            int totalSize = batch * inChannels * inHeight * inWidth;
            uint grid = (uint)((totalSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void LocallyConnectedConv2DBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW)
    {
        if (!_kernelCache.TryGetValue("locally_connected_conv2d_backward_weights", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: locally_connected_conv2d_backward_weights");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradWeights.Handle;
            void** args = stackalloc void*[14];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batch;
            args[4] = &inChannels;
            args[5] = &inHeight;
            args[6] = &inWidth;
            args[7] = &outChannels;
            args[8] = &outHeight;
            args[9] = &outWidth;
            args[10] = &kernelH;
            args[11] = &kernelW;
            args[12] = &strideH;
            args[13] = &strideW;


            int totalWeights = outHeight * outWidth * outChannels * inChannels * kernelH * kernelW;
            uint grid = (uint)((totalWeights + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void LocallyConnectedConv2DBackwardBias(IGpuBuffer gradOutput, IGpuBuffer gradBias,
        int batch, int outChannels, int outHeight, int outWidth)
    {
        if (!_kernelCache.TryGetValue("locally_connected_conv2d_backward_bias", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: locally_connected_conv2d_backward_bias");

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = gradBias.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batch;
            args[3] = &outChannels;
            args[4] = &outHeight;
            args[5] = &outWidth;


            uint grid = (uint)((outChannels + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    #endregion

    #region Deformable Convolution Operations

    public unsafe void DeformableConv2D(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
    {
        if (!_kernelCache.TryGetValue("deformable_conv2d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: deformable_conv2d");

            {
            var pInput = input.Handle;
            var pWeights = weights.Handle;
            var pOffsets = offsets.Handle;
            var pMask = mask?.Handle ?? IntPtr.Zero;
            var pOutput = output.Handle;
            int hasMask = mask != null ? 1 : 0;
            void** args = stackalloc void*[23];
            args[0] = &pInput;
            args[1] = &pWeights;
            args[2] = &pOffsets;
            args[3] = &pMask;
            args[4] = &pOutput;
            args[5] = &batch;
            args[6] = &inChannels;
            args[7] = &inHeight;
            args[8] = &inWidth;
            args[9] = &outChannels;
            args[10] = &outHeight;
            args[11] = &outWidth;
            args[12] = &kernelH;
            args[13] = &kernelW;
            args[14] = &strideH;
            args[15] = &strideW;
            args[16] = &padH;
            args[17] = &padW;
            args[18] = &dilationH;
            args[19] = &dilationW;
            args[20] = &groups;
            args[21] = &deformGroups;

            args[22] = &hasMask;

            // Grid dimensions: outWidth x outHeight x (batch * outChannels)
            uint gridX = (uint)((outWidth + 15) / 16);
            uint gridY = (uint)((outHeight + 15) / 16);
            uint gridZ = (uint)Math.Min((long)(batch * outChannels), MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
            Synchronize();

            }
    }

    public unsafe void DeformableConv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradInput,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
    {
        if (!_kernelCache.TryGetValue("deformable_conv2d_backward_input", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: deformable_conv2d_backward_input");

            {
            var pGradOutput = gradOutput.Handle;
            var pWeights = weights.Handle;
            var pOffsets = offsets.Handle;
            var pMask = mask?.Handle ?? IntPtr.Zero;
            var pGradInput = gradInput.Handle;
            int hasMask = mask != null ? 1 : 0;
            void** args = stackalloc void*[23];
            args[0] = &pGradOutput;
            args[1] = &pWeights;
            args[2] = &pOffsets;
            args[3] = &pMask;
            args[4] = &pGradInput;
            args[5] = &batch;
            args[6] = &inChannels;
            args[7] = &inHeight;
            args[8] = &inWidth;
            args[9] = &outChannels;
            args[10] = &outHeight;
            args[11] = &outWidth;
            args[12] = &kernelH;
            args[13] = &kernelW;
            args[14] = &strideH;
            args[15] = &strideW;
            args[16] = &padH;
            args[17] = &padW;
            args[18] = &dilationH;
            args[19] = &dilationW;
            args[20] = &groups;
            args[21] = &deformGroups;

            args[22] = &hasMask;

            int totalInputSize = batch * inChannels * inHeight * inWidth;
            uint grid = (uint)((totalInputSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();

            }
    }

    // IDirectGpuBackend declares gradOutput first; this class's public method keeps its shipped parameter order, so
    // a positional caller of the concrete class still binds as before. Both bind the kernel's buffers by name.
    void IDirectGpuBackend.DeformableConv2DBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradWeights,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
        => DeformableConv2DBackwardWeights(input, gradOutput, offsets, mask, gradWeights,
            batch, inChannels, inHeight, inWidth, outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, groups, deformGroups);

    public unsafe void DeformableConv2DBackwardWeights(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradWeights,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
    {
        if (!_kernelCache.TryGetValue("deformable_conv2d_backward_weights", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: deformable_conv2d_backward_weights");

            {
            var pGradOutput = gradOutput.Handle;
            var pInput = input.Handle;
            var pOffsets = offsets.Handle;
            var pMask = mask?.Handle ?? IntPtr.Zero;
            var pGradWeights = gradWeights.Handle;
            int hasMask = mask != null ? 1 : 0;
            void** args = stackalloc void*[23];
            args[0] = &pInput;
            args[1] = &pGradOutput;
            args[2] = &pOffsets;
            args[3] = &pMask;
            args[4] = &pGradWeights;
            args[5] = &batch;
            args[6] = &inChannels;
            args[7] = &inHeight;
            args[8] = &inWidth;
            args[9] = &outChannels;
            args[10] = &outHeight;
            args[11] = &outWidth;
            args[12] = &kernelH;
            args[13] = &kernelW;
            args[14] = &strideH;
            args[15] = &strideW;
            args[16] = &padH;
            args[17] = &padW;
            args[18] = &dilationH;
            args[19] = &dilationW;
            args[20] = &groups;
            args[21] = &deformGroups;

            args[22] = &hasMask;

            int inChannelsPerGroup = inChannels / groups;
            int totalWeights = outChannels * inChannelsPerGroup * kernelH * kernelW;
            uint grid = (uint)((totalWeights + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();

            }
    }

    // IDirectGpuBackend declares gradOutput first; this class's public method keeps its shipped parameter order, so
    // a positional caller of the concrete class still binds as before. Both bind the kernel's buffers by name.
    void IDirectGpuBackend.DeformableConv2DBackwardOffset(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradOffsets,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
        => DeformableConv2DBackwardOffset(input, weights, gradOutput, offsets, mask, gradOffsets,
            batch, inChannels, inHeight, inWidth, outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, groups, deformGroups);

    public unsafe void DeformableConv2DBackwardOffset(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradOutput, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradOffsets,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
    {
        if (!_kernelCache.TryGetValue("deformable_conv2d_backward_offset", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: deformable_conv2d_backward_offset");

            {
            var pGradOutput = gradOutput.Handle;
            var pInput = input.Handle;
            var pWeights = weights.Handle;
            var pOffsets = offsets.Handle;
            var pMask = mask?.Handle ?? IntPtr.Zero;
            var pGradOffsets = gradOffsets.Handle;
            int hasMask = mask != null ? 1 : 0;
            void** args = stackalloc void*[24];
            args[0] = &pInput;
            args[1] = &pWeights;
            args[2] = &pGradOutput;
            args[3] = &pOffsets;
            args[4] = &pMask;
            args[5] = &pGradOffsets;
            args[6] = &batch;
            args[7] = &inChannels;
            args[8] = &inHeight;
            args[9] = &inWidth;
            args[10] = &outChannels;
            args[11] = &outHeight;
            args[12] = &outWidth;
            args[13] = &kernelH;
            args[14] = &kernelW;
            args[15] = &strideH;
            args[16] = &strideW;
            args[17] = &padH;
            args[18] = &padW;
            args[19] = &dilationH;
            args[20] = &dilationW;
            args[21] = &groups;
            args[22] = &deformGroups;
            args[23] = &hasMask;


            // Grid for offset gradients: outWidth x outHeight x (batch * 2*kH*kW*deformGroups)
            // The kernel indexes one thread per offset element in 1D, so the launch is 1D too.
            int totalOffsets = batch * deformGroups * 2 * kernelH * kernelW * outHeight * outWidth;
            uint grid = (uint)((totalOffsets + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // IDirectGpuBackend declares gradOutput first; this class's public method keeps its shipped parameter order, so
    // a positional caller of the concrete class still binds as before. Both bind the kernel's buffers by name.
    void IDirectGpuBackend.DeformableConv2DBackwardMask(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer gradMask,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
        => DeformableConv2DBackwardMask(input, weights, gradOutput, offsets, gradMask,
            batch, inChannels, inHeight, inWidth, outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, groups, deformGroups);

    public unsafe void DeformableConv2DBackwardMask(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradOutput, IGpuBuffer offsets, IGpuBuffer gradMask,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW,
        int groups, int deformGroups)
    {
        if (!_kernelCache.TryGetValue("deformable_conv2d_backward_mask", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: deformable_conv2d_backward_mask");

            {
            var pGradOutput = gradOutput.Handle;
            var pInput = input.Handle;
            var pWeights = weights.Handle;
            var pOffsets = offsets.Handle;
            var pGradMask = gradMask.Handle;
            void** args = stackalloc void*[22];
            args[0] = &pInput;
            args[1] = &pWeights;
            args[2] = &pGradOutput;
            args[3] = &pOffsets;
            args[4] = &pGradMask;
            args[5] = &batch;
            args[6] = &inChannels;
            args[7] = &inHeight;
            args[8] = &inWidth;
            args[9] = &outChannels;
            args[10] = &outHeight;
            args[11] = &outWidth;
            args[12] = &kernelH;
            args[13] = &kernelW;
            args[14] = &strideH;
            args[15] = &strideW;
            args[16] = &padH;
            args[17] = &padW;
            args[18] = &dilationH;
            args[19] = &dilationW;
            args[20] = &groups;
            args[21] = &deformGroups;


            // Grid for mask gradients: outWidth x outHeight x (batch * kH*kW*deformGroups)
            // The kernel indexes one thread per mask element in 1D, so the launch is 1D too.
            int totalMask = batch * deformGroups * kernelH * kernelW * outHeight * outWidth;
            uint grid = (uint)((totalMask + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    #endregion

    #endregion

    #region Attention Operations

    public unsafe void ScaledDotProductAttention(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer? attentionWeights, IGpuBuffer? mask,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal, float softcap = 0.0f,
        int numKVHeads = 0)
    {
        if (batch <= 0 || numHeads <= 0 || seqQ <= 0 || seqK <= 0 || headDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(batch), "Attention dimensions must be positive.");
        if (!_kernelCache.TryGetValue("scaled_dot_product_attention", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: scaled_dot_product_attention");

        // numKVHeads <= 0 means MHA (K/V have numHeads); >0 enables Grouped-Query Attention where each KV head is
        // shared by numHeads/numKVHeads query heads and the K/V buffers are sized [batch * numKVHeads * seqK * headDim].
        int kvHeads = numKVHeads > 0 ? numKVHeads : numHeads;
        if (numHeads % kvHeads != 0)
            throw new ArgumentException("numHeads must be an integer multiple of numKVHeads.", nameof(numKVHeads));
        int querySize = checked(batch * numHeads * seqQ * headDim);
        int keyValueSize = checked(batch * kvHeads * seqK * headDim);
        int weightsSize = checked(batch * numHeads * seqQ * seqK);
        if (query.Size < querySize || key.Size < keyValueSize || value.Size < keyValueSize || output.Size < querySize)
            throw new ArgumentException("Attention tensor buffers are smaller than the requested dimensions.");
        if (attentionWeights is not null && attentionWeights.Size < weightsSize)
            throw new ArgumentException("The attention-weights buffer is too small.", nameof(attentionWeights));
        if (mask is not null && mask.Size < seqQ * seqK)
            throw new ArgumentException("The attention mask must contain at least seqQ * seqK elements.", nameof(mask));

        if (seqQ == 1 && attentionWeights is null && mask is null &&
            TryFlashDecodeGqa(query, key, value, output, batch, numHeads, kvHeads, seqK, headDim, scale, softcap))
            return;

        IntPtr queryPtr = query.Handle;
        IntPtr keyPtr = key.Handle;
        IntPtr valuePtr = value.Handle;
        IntPtr outputPtr = output.Handle;
        IntPtr weightsPtr = attentionWeights?.Handle ?? IntPtr.Zero;
        IntPtr maskPtr = mask?.Handle ?? IntPtr.Zero;
        int causalFlag = isCausal ? 1 : 0;
        int maskMode = mask is null ? 0 : mask.Size >= weightsSize ? 2 : 1;
        int storeWeights = attentionWeights is null ? 0 : 1;
        void** args = stackalloc void*[17];
        args[0] = &queryPtr;
        args[1] = &keyPtr;
        args[2] = &valuePtr;
        args[3] = &outputPtr;
        args[4] = &weightsPtr;
        args[5] = &maskPtr;
        args[6] = &batch;
        args[7] = &numHeads;
        args[8] = &seqQ;
        args[9] = &seqK;
        args[10] = &headDim;
        args[11] = &scale;
        args[12] = &causalFlag;
        args[13] = &maskMode;
        args[14] = &storeWeights;
        args[15] = &softcap;
        args[16] = &kvHeads;

        int rows = checked(batch * numHeads * seqQ);
        uint grid = (uint)((rows + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(kernel, grid, DefaultBlockSize, args);
        Synchronize();
    }

    public unsafe void RopeInterleaved(IGpuBuffer input, IGpuBuffer cos, IGpuBuffer sin, IGpuBuffer output,
        int rows, int headDim, int seqLen, int startPosition)
    {
        if (rows <= 0 || headDim <= 0 || seqLen <= 0)
            throw new ArgumentOutOfRangeException(nameof(rows), "RoPE dimensions must be positive.");
        if ((headDim & 1) != 0)
            throw new ArgumentException("RoPE requires an even head dimension.", nameof(headDim));
        if (!_kernelCache.TryGetValue("rope_interleaved", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: rope_interleaved");
        int total = checked(rows * headDim);
        if (input.Size < total || output.Size < total)
            throw new ArgumentException("RoPE input/output buffers are smaller than rows * headDim.");

        IntPtr inputPtr = input.Handle;
        IntPtr cosPtr = cos.Handle;
        IntPtr sinPtr = sin.Handle;
        IntPtr outputPtr = output.Handle;
        void** args = stackalloc void*[8];
        args[0] = &inputPtr;
        args[1] = &cosPtr;
        args[2] = &sinPtr;
        args[3] = &outputPtr;
        args[4] = &rows;
        args[5] = &headDim;
        args[6] = &seqLen;
        args[7] = &startPosition;

        int pairs = checked(rows * (headDim / 2));
        uint grid = (uint)((pairs + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(kernel, grid, DefaultBlockSize, args);
        Synchronize();
    }

    /// <summary>MAX_HEAD_DIM of HipAttentionKernels: the widest head the attention kernels hold in registers.</summary>
    private const int AttentionKernelMaxHeadDim = 128;

    public void ScaledDotProductAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer attentionWeights, IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal)
    {
        if (batch <= 0 || numHeads <= 0 || seqQ <= 0 || seqK <= 0 || headDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(batch), "Attention dimensions must be positive.");

        int batchHeads = checked(batch * numHeads);
        int matrixSize = checked(seqQ * seqK);
        int querySize = checked(batchHeads * seqQ * headDim);
        int keySize = checked(batchHeads * seqK * headDim);
        int weightsSize = checked(batchHeads * matrixSize);
        if (gradOutput.Size < querySize || query.Size < querySize || key.Size < keySize || value.Size < keySize ||
            gradQuery.Size < querySize || gradKey.Size < keySize || gradValue.Size < keySize ||
            attentionWeights.Size < weightsSize)
            throw new ArgumentException("Attention backward buffers are smaller than the requested dimensions.");

        // Multi-head attention is grouped-query attention with one query head per KV head: up to the kernels' head-dim
        // limit its backward kernels compute the value, score and query/key gradients directly (as OpenCL routes it).
        if (headDim <= AttentionKernelMaxHeadDim)
        {
            GroupedQueryAttentionBackward(gradOutput, query, key, value, attentionWeights, gradQuery, gradKey, gradValue,
                batch, numHeads, numHeads, seqQ, seqK, headDim, scale, numQueriesPerKV: 1);
            return;
        }

        // Wider heads: four batched GEMMs, three transposes, a softmax backward and a scale (all five scratch buffers are fully overwritten before read).
        using var gradScores = AllocateBufferUninitialized(weightsSize);
        using var softmaxGrad = AllocateBufferUninitialized(weightsSize);
        using var attentionTransposed = AllocateBufferUninitialized(weightsSize);
        using var valueTransposed = AllocateBufferUninitialized(keySize);
        using var gradScoresTransposed = AllocateBufferUninitialized(weightsSize);

        BatchedTranspose(attentionWeights, attentionTransposed, batchHeads, seqQ, seqK);
        BatchedGemm(attentionTransposed, gradOutput, gradValue, seqK, headDim, seqQ, batchHeads);
        BatchedTranspose(value, valueTransposed, batchHeads, seqK, headDim);
        BatchedGemm(gradOutput, valueTransposed, gradScores, seqQ, seqK, headDim, batchHeads);
        SoftmaxBackward(gradScores, attentionWeights, softmaxGrad, batchHeads * seqQ, seqK);
        Scale(softmaxGrad, gradScores, scale, weightsSize);
        BatchedGemm(gradScores, key, gradQuery, seqQ, headDim, seqK, batchHeads);
        BatchedTranspose(gradScores, gradScoresTransposed, batchHeads, seqQ, seqK);
        BatchedGemm(gradScoresTransposed, query, gradKey, seqK, headDim, seqQ, batchHeads);
    }

    public void FlashAttention(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer? mask, int batch, int numHeads, int seqLen, int headDim, float scale, bool isCausal)
    {
        if (mask is not null)
        {
            ScaledDotProductAttention(query, key, value, output, null, mask,
                batch, numHeads, seqLen, seqLen, headDim, scale, isCausal);
            return;
        }

        // Allocate temporary buffer for softmax stats (not returned but required by FlashAttentionV2)
        using var softmaxStats = AllocateBuffer(batch * numHeads * seqLen);

        // Use FlashAttentionV2 which is the proper GPU-accelerated implementation
        FlashAttentionV2(query, key, value, output, softmaxStats, batch, numHeads, seqLen, seqLen, headDim, scale, isCausal);
    }

    public unsafe void FlashAttentionV2(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer softmaxStats,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal,
        IGpuBuffer? attentionBias = null, int biasBatchStride = 0, double dropoutRate = 0.0, ulong dropoutSeed = 0)
    {
        if (biasBatchStride < 0) throw new ArgumentOutOfRangeException(nameof(biasBatchStride), "The bias batch stride is 0 (one bias broadcast across the batch) or a positive element stride.");
        if (!_kernelCache.TryGetValue("flash_attention_v2", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: flash_attention_v2");

        int causalFlag = isCausal ? 1 : 0;
        int hasBias = attentionBias is not null ? 1 : 0;
        IntPtr biasPtr = attentionBias is not null ? attentionBias.Handle : IntPtr.Zero;
        var dropout = new Autodiff.AttentionDropout(dropoutRate, dropoutSeed);
        uint dropThreshold = dropout.Threshold, dropSeedLo = dropout.SeedLo, dropSeedHi = dropout.SeedHi;
        float dropKeepScale = (float)dropout.KeepScale;
            {
            IntPtr _p0 = query.Handle;
            IntPtr _p1 = key.Handle;
            IntPtr _p2 = value.Handle;
            IntPtr _p3 = output.Handle;
            IntPtr _p4 = softmaxStats.Handle;
            void** args = stackalloc void*[19];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &batch;
            args[6] = &numHeads;
            args[7] = &seqQ;
            args[8] = &seqK;
            args[9] = &headDim;
            args[10] = &scale;
            args[11] = &causalFlag;
            args[12] = &biasPtr;
            args[13] = &hasBias;
            args[14] = &biasBatchStride;
            args[15] = &dropThreshold;
            args[16] = &dropSeedLo;
            args[17] = &dropSeedHi;
            args[18] = &dropKeepScale;

            uint gridX = (uint)((seqQ + 31) / 32);
            uint gridY = (uint)Math.Min((long)(batch * numHeads), MaxGridDimY);
            uint sharedBytes = (uint)(2 * 32 * headDim * sizeof(float));
            LaunchKernel2D(krnl, gridX, gridY, 32, 1, args, sharedBytes);
            Synchronize();
            }
    }

    public unsafe void FlashAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer softmaxStats,
        IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
        int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal,
        IGpuBuffer? attentionBias = null, int biasBatchStride = 0, double dropoutRate = 0.0, ulong dropoutSeed = 0)
    {
        if (biasBatchStride < 0) throw new ArgumentOutOfRangeException(nameof(biasBatchStride), "The bias batch stride is 0 (one bias broadcast across the batch) or a positive element stride.");
        int causalFlag = isCausal ? 1 : 0;
        int hasBias = attentionBias is not null ? 1 : 0;
        IntPtr biasPtr = attentionBias is not null ? attentionBias.Handle : IntPtr.Zero;
        var dropout = new Autodiff.AttentionDropout(dropoutRate, dropoutSeed);
        uint dropThreshold = dropout.Threshold, dropSeedLo = dropout.SeedLo, dropSeedHi = dropout.SeedHi;
        float dropKeepScale = (float)dropout.KeepScale;

        IntPtr _p0 = gradOutput.Handle;
        IntPtr _p1 = query.Handle;
        IntPtr _p2 = key.Handle;
        IntPtr _p3 = value.Handle;
        IntPtr _p4 = output.Handle;
        IntPtr _p5 = softmaxStats.Handle;
        IntPtr _p6 = gradQuery.Handle;
        IntPtr _p7 = gradKey.Handle;
        IntPtr _p8 = gradValue.Handle;

        if (GpuDeterminism.IsActive)
        {
            // Issue #382: split into atomic-free gradq + gradkv kernels.
            if (!_kernelCache.TryGetValue("flash_attention_backward_gradq_deterministic", out var krnlQ))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: flash_attention_backward_gradq_deterministic");
            void** argsQ = stackalloc void*[21];
            argsQ[0] = &_p0;
            argsQ[1] = &_p1;
            argsQ[2] = &_p2;
            argsQ[3] = &_p3;
            argsQ[4] = &_p4;
            argsQ[5] = &_p5;
            argsQ[6] = &_p6;
            argsQ[7] = &batch;
            argsQ[8] = &numHeads;
            argsQ[9] = &seqQ;
            argsQ[10] = &seqK;
            argsQ[11] = &headDim;
            argsQ[12] = &scale;
            argsQ[13] = &causalFlag;
            argsQ[14] = &biasPtr;
            argsQ[15] = &hasBias;
            argsQ[16] = &biasBatchStride;
            argsQ[17] = &dropThreshold;
            argsQ[18] = &dropSeedLo;
            argsQ[19] = &dropSeedHi;
            argsQ[20] = &dropKeepScale;

            uint gQX = (uint)((seqQ + 63) / 64);
            uint gQY = (uint)Math.Min((long)(batch * numHeads), MaxGridDimY);
            LaunchKernel2D(krnlQ, gQX, gQY, 64, 1, argsQ);

            if (!_kernelCache.TryGetValue("flash_attention_backward_gradkv_deterministic", out var krnlKV))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: flash_attention_backward_gradkv_deterministic");
            void** argsKV = stackalloc void*[22];
            argsKV[0] = &_p0;
            argsKV[1] = &_p1;
            argsKV[2] = &_p2;
            argsKV[3] = &_p3;
            argsKV[4] = &_p4;
            argsKV[5] = &_p5;
            argsKV[6] = &_p7;
            argsKV[7] = &_p8;
            argsKV[8] = &batch;
            argsKV[9] = &numHeads;
            argsKV[10] = &seqQ;
            argsKV[11] = &seqK;
            argsKV[12] = &headDim;
            argsKV[13] = &scale;
            argsKV[14] = &causalFlag;
            argsKV[15] = &biasPtr;
            argsKV[16] = &hasBias;
            argsKV[17] = &biasBatchStride;
            argsKV[18] = &dropThreshold;
            argsKV[19] = &dropSeedLo;
            argsKV[20] = &dropSeedHi;
            argsKV[21] = &dropKeepScale;

            uint gKVX = (uint)((headDim + 15) / 16);
            uint gKVY = (uint)((seqK + 3) / 4);
            uint gKVZ = (uint)Math.Min((long)(batch * numHeads), MaxGridDimY);
            LaunchKernel3D(krnlKV, gKVX, gKVY, gKVZ, 16, 4, 1, argsKV);
            Synchronize();
            return;
        }

        if (!_kernelCache.TryGetValue("flash_attention_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: flash_attention_backward");

        void** args = stackalloc void*[23];
        args[0] = &_p0;
        args[1] = &_p1;
        args[2] = &_p2;
        args[3] = &_p3;
        args[4] = &_p4;
        args[5] = &_p5;
        args[6] = &_p6;
        args[7] = &_p7;
        args[8] = &_p8;
        args[9] = &batch;
        args[10] = &numHeads;
        args[11] = &seqQ;
        args[12] = &seqK;
        args[13] = &headDim;
        args[14] = &scale;
        args[15] = &causalFlag;
        args[16] = &biasPtr;
        args[17] = &hasBias;
        args[18] = &biasBatchStride;
        args[19] = &dropThreshold;
        args[20] = &dropSeedLo;
        args[21] = &dropSeedHi;
        args[22] = &dropKeepScale;

        uint gridX = (uint)((seqQ + 31) / 32);
        uint gridY = (uint)Math.Min((long)(batch * numHeads), MaxGridDimY);
        uint sharedBytes = (uint)(2 * 32 * headDim * sizeof(float));
        LaunchKernel2D(krnl, gridX, gridY, 32, 1, args, sharedBytes);
        Synchronize();
    }

    public unsafe void GroupedQueryAttention(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer output, IGpuBuffer? attentionWeights,
        int batch, int numQHeads, int numKVHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal)
    {
        if (seqQ == 1 && attentionWeights is null &&
            TryFlashDecodeGqa(query, key, value, output, batch, numQHeads, numKVHeads, seqK, headDim, scale, 0.0f))
            return;
        if (!_kernelCache.TryGetValue("grouped_query_attention", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: grouped_query_attention");

        int queriesPerKV = numQHeads / numKVHeads;
        int causalFlag = isCausal ? 1 : 0;
        int storeWeights = attentionWeights != null ? 1 : 0;
        IntPtr wPtr = attentionWeights?.Handle ?? IntPtr.Zero;

            {
            IntPtr _p0 = query.Handle;
            IntPtr _p1 = key.Handle;
            IntPtr _p2 = value.Handle;
            IntPtr _p3 = output.Handle;
            void** args = stackalloc void*[15];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &wPtr;
            args[5] = &batch;
            args[6] = &numQHeads;
            args[7] = &numKVHeads;
            args[8] = &queriesPerKV;
            args[9] = &seqQ;
            args[10] = &seqK;
            args[11] = &headDim;
            args[12] = &scale;
            args[13] = &causalFlag;
            args[14] = &storeWeights;


            uint gridX = (uint)((seqQ + 31) / 32);
            uint gridY = (uint)Math.Min((long)(batch * numQHeads), MaxGridDimY);
            uint sharedBytes = (uint)(2 * 32 * headDim * sizeof(float));
            LaunchKernel2D(krnl, gridX, gridY, 32, 1, args, sharedBytes);
            Synchronize();
            }
    }

    public unsafe void GroupedQueryAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
        IGpuBuffer attentionWeights,
        IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
        int batch, int numQHeads, int numKVHeads, int seqQ, int seqK, int headDim, float scale,
        int numQueriesPerKV)
    {
        // Validate the external head-mapping parameter before any kernel launch: the kernels compute
        // kvh = qh / numQueriesPerKV, so a non-positive value divides by zero on-device, and a value that
        // maps a query head past numKVHeads reads/writes KV gradients out of bounds.
        if (numQueriesPerKV <= 0)
            throw new ArgumentOutOfRangeException(nameof(numQueriesPerKV), numQueriesPerKV,
                "numQueriesPerKV must be positive.");
        long mappedKvHeads = ((long)numQHeads + numQueriesPerKV - 1) / numQueriesPerKV;
        if (mappedKvHeads > numKVHeads)
            throw new ArgumentException(
                $"numQueriesPerKV={numQueriesPerKV} maps {numQHeads} query heads across {mappedKvHeads} KV heads, " +
                $"but only {numKVHeads} KV heads were provided.", nameof(numQueriesPerKV));

        // The kernels hold a head in registers and return without writing above MAX_HEAD_DIM: refuse rather than leave the
        // gradients untouched.
        if (headDim > AttentionKernelMaxHeadDim)
            throw new GpuCapabilityUnavailableException(
                $"HIP grouped-query attention backward supports head dims up to {AttentionKernelMaxHeadDim}, not {headDim}.");

        // #628: honor the explicit numQueriesPerKV (matches the CPU's kvh = qh / numQueriesPerKV).
        int queriesPerKV = numQueriesPerKV;

        IntPtr _p0 = gradOutput.Handle;
        IntPtr _p1 = query.Handle;
        IntPtr _p2 = key.Handle;
        IntPtr _p3 = value.Handle;
        IntPtr _p4 = attentionWeights.Handle;
        IntPtr _p5 = gradQuery.Handle;
        IntPtr _p6 = gradKey.Handle;
        IntPtr _p7 = gradValue.Handle;

        if (GpuDeterminism.IsActive)
        {
            // Issue #382: split into atomic-free gradq + gradkv kernels.
            if (!_kernelCache.TryGetValue("grouped_query_attention_backward_gradq_deterministic", out var kQg))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: grouped_query_attention_backward_gradq_deterministic");
            void** argsQg = stackalloc void*[14];
            argsQg[0] = &_p0;
            argsQg[1] = &_p1;
            argsQg[2] = &_p2;
            argsQg[3] = &_p3;
            argsQg[4] = &_p4;
            argsQg[5] = &_p5;
            argsQg[6] = &batch;
            argsQg[7] = &numQHeads;
            argsQg[8] = &numKVHeads;
            argsQg[9] = &queriesPerKV;
            argsQg[10] = &seqQ;
            argsQg[11] = &seqK;
            argsQg[12] = &headDim;
            argsQg[13] = &scale;
            uint gqX = (uint)((seqQ + 63) / 64);
            uint gqY = (uint)Math.Min((long)(batch * numQHeads), MaxGridDimY);
            LaunchKernel2D(kQg, gqX, gqY, 64, 1, argsQg);

            if (!_kernelCache.TryGetValue("grouped_query_attention_backward_gradkv_deterministic", out var kKVg))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: grouped_query_attention_backward_gradkv_deterministic");
            void** argsKVg = stackalloc void*[15];
            argsKVg[0] = &_p0;
            argsKVg[1] = &_p1;
            argsKVg[2] = &_p2;
            argsKVg[3] = &_p3;
            argsKVg[4] = &_p4;
            argsKVg[5] = &_p6;
            argsKVg[6] = &_p7;
            argsKVg[7] = &batch;
            argsKVg[8] = &numQHeads;
            argsKVg[9] = &numKVHeads;
            argsKVg[10] = &queriesPerKV;
            argsKVg[11] = &seqQ;
            argsKVg[12] = &seqK;
            argsKVg[13] = &headDim;
            argsKVg[14] = &scale;
            uint gkvX = (uint)((headDim + 15) / 16);
            uint gkvY = (uint)((seqK + 3) / 4);
            uint gkvZ = (uint)Math.Min((long)(batch * numKVHeads), MaxGridDimY);
            LaunchKernel3D(kKVg, gkvX, gkvY, gkvZ, 16, 4, 1, argsKVg);
            Synchronize();
            return;
        }

        if (!_kernelCache.TryGetValue("grouped_query_attention_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: grouped_query_attention_backward");

        // This kernel adds into gradQuery (+=) and gradKey / gradValue (atomicAdd): start them at zero, as OpenCL does, or
        // a reused or uninitialized destination keeps its old contents under the new gradient.
        Fill(gradQuery, 0f, checked(batch * numQHeads * seqQ * headDim));
        Fill(gradKey, 0f, checked(batch * numKVHeads * seqK * headDim));
        Fill(gradValue, 0f, checked(batch * numKVHeads * seqK * headDim));

        void** args = stackalloc void*[16];
        args[0] = &_p0;
        args[1] = &_p1;
        args[2] = &_p2;
        args[3] = &_p3;
        args[4] = &_p4;
        args[5] = &_p5;
        args[6] = &_p6;
        args[7] = &_p7;
        args[8] = &batch;
        args[9] = &numQHeads;
        args[10] = &numKVHeads;
        args[11] = &queriesPerKV;
        args[12] = &seqQ;
        args[13] = &seqK;
        args[14] = &headDim;
        args[15] = &scale;

        uint gridX = (uint)((seqQ + 31) / 32);
        uint gridY = (uint)Math.Min((long)(batch * numQHeads), MaxGridDimY);
        uint sharedBytes = (uint)(2 * 32 * headDim * sizeof(float));
        LaunchKernel2D(krnl, gridX, gridY, 32, 1, args, sharedBytes);
        Synchronize();
    }

    #endregion

    #region Transpose and Reshape Operations

    public unsafe void Transpose(IGpuBuffer A, IGpuBuffer B, int rows, int cols)
    {
        if (!_kernelCache.TryGetValue("transpose_2d", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: transpose_2d");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &rows;
            args[3] = &cols;


            uint gridX = (uint)((cols + 15) / 16);
            uint gridY = (uint)((rows + 15) / 16);
            LaunchKernel2D(krnl, gridX, gridY, 16, 16, args);
            Synchronize();
            }
    }

    public unsafe void BatchedTranspose(IGpuBuffer A, IGpuBuffer B, int batch, int rows, int cols)
    {
        if (!_kernelCache.TryGetValue("batched_transpose", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: batched_transpose");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batch;
            args[3] = &rows;
            args[4] = &cols;


            uint gridX = (uint)((cols + 15) / 16);
            uint gridY = (uint)((rows + 15) / 16);
            uint gridZ = (uint)Math.Min((long)batch, MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
            Synchronize();
            }
    }

    public unsafe void Permute(IGpuBuffer input, IGpuBuffer output, int[] shape, int[] permutation)
    {
        int ndims = shape.Length;
        if (ndims == 2 && permutation[0] == 1 && permutation[1] == 0)
        {
            Transpose(input, output, shape[0], shape[1]);
            return;
        }

        if (!_kernelCache.TryGetValue("permute_general", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: permute_general");

        int totalSize = 1;
        for (int i = 0; i < ndims; i++) totalSize *= shape[i];

        int[] inputStrides = new int[ndims];
        inputStrides[ndims - 1] = 1;
        for (int i = ndims - 2; i >= 0; i--)
            inputStrides[i] = inputStrides[i + 1] * shape[i + 1];

        int[] outputShape = new int[ndims];
        for (int i = 0; i < ndims; i++)
            outputShape[i] = shape[permutation[i]];

        int[] outputStrides = new int[ndims];
        outputStrides[ndims - 1] = 1;
        for (int i = ndims - 2; i >= 0; i--)
            outputStrides[i] = outputStrides[i + 1] * outputShape[i + 1];

        using var inputStridesBuffer = AllocateIntBuffer(inputStrides);
        using var outputStridesBuffer = AllocateIntBuffer(outputStrides);
        using var permutationBuffer = AllocateIntBuffer(permutation);

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            IntPtr _p2 = inputStridesBuffer.Handle;
            IntPtr _p3 = outputStridesBuffer.Handle;
            IntPtr _p4 = permutationBuffer.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &ndims;
            args[6] = &totalSize;


            uint grid = (uint)((totalSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public void Copy(IGpuBuffer source, IGpuBuffer destination, int size)
    {
        var sizeBytes = (UIntPtr)((ulong)size * (ulong)GpuCopyLayout.CheckedElementBytes(source, 0, destination, 0, size, nameof(Copy)));
        var result = HipNativeBindings.hipMemcpy(
            destination.Handle,
            source.Handle,
            sizeBytes,
            HipMemcpyKind.DeviceToDevice);
        HipNativeBindings.CheckError(result, "hipMemcpy D2D");
        GpuLaunchProbe.OnLaunch();   // a device-to-device copy is GPU work
    }

    public unsafe void Fill(IGpuBuffer buffer, float value, int size)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        // +0 is all-zero bytes, so hipMemset serves; -0 compares equal to 0 but is not, so it takes the kernel.
        if (BitConverter.ToInt32(BitConverter.GetBytes(value), 0) == 0)
        {
            var sizeBytes = (UIntPtr)((ulong)size * sizeof(float));
            var result = HipNativeBindings.hipMemset(buffer.Handle, 0, sizeBytes);
            HipNativeBindings.CheckError(result, "hipMemset (Fill zero)");
            GpuLaunchProbe.OnLaunch();   // a device-side memset is GPU work, as CUDA's Fill counts it
            Synchronize();
            return;
        }

        // For non-zero values, use the fill_buffer kernel
        if (!_kernelCache.TryGetValue("fill_buffer", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: fill_buffer");

        int grid = (size + DefaultBlockSize - 1) / DefaultBlockSize;
        var dstHandle = ((HipGpuBuffer)buffer).Handle;

        void*[] args = new void*[3];
        fixed (void** argsPtr = args)
        {
            IntPtr[] handles = [dstHandle];
            float[] floats = [value];
            int[] ints = [size];

            fixed (IntPtr* h = handles)
            fixed (float* f = floats)
            fixed (int* i = ints)
            {
                argsPtr[0] = &h[0];
                argsPtr[1] = &f[0];
                argsPtr[2] = &i[0];

                GpuLaunchProbe.OnLaunch();
                var result = HipNativeBindings.hipModuleLaunchKernel(
                    kernel,
                    (uint)grid, 1, 1,
                    (uint)DefaultBlockSize, 1, 1,
                    0, _stream, (IntPtr)argsPtr, IntPtr.Zero);
                HipNativeBindings.CheckError(result, "hipModuleLaunchKernel (fill_buffer)");
            }
        }
        Synchronize();
    }

    /// <inheritdoc/>
    public unsafe void Copy2DStrided(IGpuBuffer source, IGpuBuffer destination, int numRows, int srcCols, int destTotalCols, int destColOffset)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_kernelCache.TryGetValue("copy_2d_strided", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: copy_2d_strided");

        if (numRows <= 0 || srcCols <= 0) return;   // an empty grid is an invalid launch, and there is nothing to copy

        // srcCols x numRows grid, rows in chunks of at most 65535 (the portable gridY limit), each chunk addressed by
        // offsetting both base pointers to its first row -- as CudaBackend.Copy2DStrided does.
        const int MaxGridY = 65535;
        uint gridX = (uint)((srcCols + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr srcBase = source.Handle;
        IntPtr dstBase = destination.Handle;

        void** args = stackalloc void*[6];
        for (int rowStart = 0; rowStart < numRows; rowStart += MaxGridY)
        {
            int rows = Math.Min(MaxGridY, numRows - rowStart);
            IntPtr srcPtr = (IntPtr)((long)srcBase + (long)rowStart * srcCols * sizeof(float));
            IntPtr dstPtr = (IntPtr)((long)dstBase + (long)rowStart * destTotalCols * sizeof(float));
            args[0] = &srcPtr;
            args[1] = &dstPtr;
            args[2] = &rows;
            args[3] = &srcCols;
            args[4] = &destTotalCols;
            args[5] = &destColOffset;

            GpuLaunchProbe.OnLaunch();
            var result = HipNativeBindings.hipModuleLaunchKernel(
                kernel,
                gridX, (uint)rows, 1,
                (uint)DefaultBlockSize, 1, 1,
                0, _stream, (IntPtr)args, IntPtr.Zero);
            HipNativeBindings.CheckError(result, "hipModuleLaunchKernel (copy_2d_strided)");
        }
    }

    /// <inheritdoc/>
    public unsafe void NearestNeighborUpsample(IGpuBuffer input, IGpuBuffer output, int batchChannels, int height, int width, int scaleFactor)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_kernelCache.TryGetValue("nearest_neighbor_upsample", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: nearest_neighbor_upsample");

        int outHeight = height * scaleFactor;
        int outWidth = width * scaleFactor;
        int outputSize = batchChannels * outHeight * outWidth;

        int grid = (outputSize + DefaultBlockSize - 1) / DefaultBlockSize;

        var srcHandle = ((HipGpuBuffer)input).Handle;
        var dstHandle = ((HipGpuBuffer)output).Handle;

        void*[] args = new void*[7];
        fixed (void** argsPtr = args)
        {
            IntPtr[] handles = [srcHandle, dstHandle];
            int[] ints = [batchChannels, height, width, scaleFactor, outputSize];

            fixed (IntPtr* h = handles)
            fixed (int* i = ints)
            {
                argsPtr[0] = &h[0];
                argsPtr[1] = &h[1];
                argsPtr[2] = &i[0];
                argsPtr[3] = &i[1];
                argsPtr[4] = &i[2];
                argsPtr[5] = &i[3];
                argsPtr[6] = &i[4];

                GpuLaunchProbe.OnLaunch();
                var result = HipNativeBindings.hipModuleLaunchKernel(
                    kernel,
                    (uint)grid, 1, 1,
                    (uint)DefaultBlockSize, 1, 1,
                    0, _stream, (IntPtr)argsPtr, IntPtr.Zero);
                HipNativeBindings.CheckError(result, "hipModuleLaunchKernel (nearest_neighbor_upsample)");
            }
        }
    }

    /// <inheritdoc/>
    public unsafe void NearestNeighborUpsampleBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batchChannels, int height, int width, int scaleFactor)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        // Calculate input size - kernel iterates over input elements, not output elements
        // This avoids race conditions by having each thread write to a unique input location
        int inputSize = batchChannels * height * width;

        if (!_kernelCache.TryGetValue("nearest_neighbor_upsample_backward", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: nearest_neighbor_upsample_backward");

        // Grid size based on input elements (each thread handles one input element)
        int grid = (inputSize + DefaultBlockSize - 1) / DefaultBlockSize;

        var gradOutHandle = ((HipGpuBuffer)gradOutput).Handle;
        var gradInHandle = ((HipGpuBuffer)gradInput).Handle;

        void*[] args = new void*[7];
        fixed (void** argsPtr = args)
        {
            IntPtr[] handles = [gradOutHandle, gradInHandle];
            int[] ints = [batchChannels, height, width, scaleFactor, inputSize];

            fixed (IntPtr* h = handles)
            fixed (int* i = ints)
            {
                argsPtr[0] = &h[0];
                argsPtr[1] = &h[1];
                argsPtr[2] = &i[0];
                argsPtr[3] = &i[1];
                argsPtr[4] = &i[2];
                argsPtr[5] = &i[3];
                argsPtr[6] = &i[4];

                GpuLaunchProbe.OnLaunch();
                var result = HipNativeBindings.hipModuleLaunchKernel(
                    kernel,
                    (uint)grid, 1, 1,
                    (uint)DefaultBlockSize, 1, 1,
                    0, _stream, (IntPtr)argsPtr, IntPtr.Zero);
                HipNativeBindings.CheckError(result, "hipModuleLaunchKernel (nearest_neighbor_upsample_backward)");
            }
        }
    }

    #endregion

    #region Activation Gradient Operations

    public unsafe void ReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("relu_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: relu_backward");

        LaunchUnaryOp(krnl, gradOutput.Handle, input.Handle, gradInput.Handle, size);
    }

    public unsafe void SigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("sigmoid_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: sigmoid_backward");

        LaunchUnaryOp(krnl, gradOutput.Handle, output.Handle, gradInput.Handle, size);
    }

    public unsafe void TanhBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("tanh_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: tanh_backward");

        LaunchUnaryOp(krnl, gradOutput.Handle, output.Handle, gradInput.Handle, size);
    }

    public unsafe void GeluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("gelu_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: gelu_backward");

        LaunchUnaryOp(krnl, gradOutput.Handle, input.Handle, gradInput.Handle, size);
    }

    public unsafe void SoftmaxBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int batchSize, int features)
    {
        if (!(batchSize > 0 && features > 0
              && SoftmaxBackwardSlot.TryExecute(RowShape(batchSize, features),
                  new TunedSoftmaxBackwardArgs(gradOutput, output, gradInput, batchSize, features))))
            SoftmaxBackwardReference(gradOutput, output, gradInput, batchSize, features);
        Synchronize();
    }


    #endregion

    #region Helper Methods

    private unsafe void LaunchElementwiseOp(IntPtr krnl, IntPtr input, IntPtr output, int size)
    {
            {
            void** args = stackalloc void*[3];
            args[0] = &input;
            args[1] = &output;
            args[2] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    private unsafe void LaunchUnaryOp(IntPtr krnl, IntPtr a, IntPtr b, IntPtr c, int size)
    {
            {
            void** args = stackalloc void*[4];
            args[0] = &a;
            args[1] = &b;
            args[2] = &c;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    #endregion

    #region Loss Function Operations

    public unsafe float CrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int batchSize, int numClasses)
    {
        if (!_kernelCache.TryGetValue("cross_entropy_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: cross_entropy_loss");

        using var lossBuffer = AllocateBuffer(batchSize);

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = lossBuffer.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batchSize;
            args[4] = &numClasses;


            uint grid = (uint)((batchSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(lossBuffer, batchSize) / batchSize;
    }

    public unsafe void CrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int batchSize, int numClasses)
    {
        if (batchSize <= 0 || numClasses <= 0) return;
        if (!_kernelCache.TryGetValue("cross_entropy_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: cross_entropy_backward");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batchSize;
            args[4] = &numClasses;

            LaunchKernel(krnl, (uint)batchSize, 256u, args);
            Synchronize();
            }
    }

    public unsafe float BinaryCrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
    {
        if (!_kernelCache.TryGetValue("bce_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: bce_loss");

        using var lossBuffer = AllocateBuffer(size);

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = lossBuffer.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(lossBuffer, size) / size;
    }

    public unsafe void BinaryCrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("bce_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: bce_backward");

        LaunchUnaryOp(krnl, predictions.Handle, targets.Handle, gradInput.Handle, size);
    }

    public unsafe float MseLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
    {
        if (!_kernelCache.TryGetValue("mse_loss_elementwise", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: mse_loss");

        using var lossBuffer = AllocateBuffer(size);

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = lossBuffer.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(lossBuffer, size) / size;
    }

    public unsafe void MseBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
    {
        if (!_kernelCache.TryGetValue("mse_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: mse_backward");

        LaunchUnaryOp(krnl, predictions.Handle, targets.Handle, gradInput.Handle, size);
    }

    public unsafe float SmoothL1Loss(IGpuBuffer predictions, IGpuBuffer targets, int size, float beta)
    {
        if (!_kernelCache.TryGetValue("smooth_l1_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: smooth_l1_loss");

        using var lossBuffer = AllocateBuffer(size);

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = lossBuffer.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;
            args[4] = &beta;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(lossBuffer, size) / size;
    }

    public unsafe void SmoothL1Backward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float beta)
    {
        if (!_kernelCache.TryGetValue("smooth_l1_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: smooth_l1_backward");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;
            args[4] = &beta;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe float TripletLoss(IGpuBuffer anchor, IGpuBuffer positive, IGpuBuffer negative, int batchSize, int embeddingDim, float margin)
    {
        if (anchor is null) throw new ArgumentNullException(nameof(anchor));
        if (positive is null) throw new ArgumentNullException(nameof(positive));
        if (negative is null) throw new ArgumentNullException(nameof(negative));
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize), "Batch size must be positive.");
        if (embeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDim), "Embedding dimension must be positive.");

        if (!_kernelCache.TryGetValue("triplet_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: triplet_loss");

        using var lossBuffer = AllocateBuffer(batchSize);
            {
            IntPtr _p0 = anchor.Handle;
            IntPtr _p1 = positive.Handle;
            IntPtr _p2 = negative.Handle;
            IntPtr _p3 = lossBuffer.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &batchSize;
            args[5] = &embeddingDim;
            args[6] = &margin;


            uint grid = (uint)((batchSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(lossBuffer, batchSize) / batchSize;
    }

    public unsafe void TripletLossBackward(IGpuBuffer anchor, IGpuBuffer positive, IGpuBuffer negative,
        IGpuBuffer gradAnchor, IGpuBuffer gradPositive, IGpuBuffer gradNegative,
        int batchSize, int embeddingDim, float margin)
    {
        if (anchor is null) throw new ArgumentNullException(nameof(anchor));
        if (positive is null) throw new ArgumentNullException(nameof(positive));
        if (negative is null) throw new ArgumentNullException(nameof(negative));
        if (gradAnchor is null) throw new ArgumentNullException(nameof(gradAnchor));
        if (gradPositive is null) throw new ArgumentNullException(nameof(gradPositive));
        if (gradNegative is null) throw new ArgumentNullException(nameof(gradNegative));
        if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize), "Batch size must be positive.");
        if (embeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDim), "Embedding dimension must be positive.");

        if (!_kernelCache.TryGetValue("triplet_loss_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: triplet_loss_backward");

            {
            IntPtr _p0 = anchor.Handle;
            IntPtr _p1 = positive.Handle;
            IntPtr _p2 = negative.Handle;
            IntPtr _p3 = gradAnchor.Handle;
            IntPtr _p4 = gradPositive.Handle;
            IntPtr _p5 = gradNegative.Handle;
            void** args = stackalloc void*[9];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &batchSize;
            args[7] = &embeddingDim;
            args[8] = &margin;


            // Launch with batchSize blocks, embeddingDim threads per block
            uint blockSize = (uint)Math.Min(embeddingDim, 1024);
            LaunchKernel(krnl, (uint)batchSize, blockSize, args);
            Synchronize();
            }
    }

    // Huber Loss
    public unsafe float HuberLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float delta)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("huber_loss_elementwise", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: huber_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &delta;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void HuberBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float delta)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("huber_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: huber_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &delta;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Focal Loss
    public unsafe float FocalLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float alpha, float gamma)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("focal_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: focal_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &alpha;
            args[4] = &gamma;
            float epsilon = 1e-7f; // the kernel takes (…, epsilon, size); without it `size` landed in the float slot
            args[5] = &epsilon;
            args[6] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void FocalBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float alpha, float gamma)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("focal_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: focal_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &alpha;
            args[4] = &gamma;
            float epsilon = 1e-7f; // the kernel takes (…, epsilon, size); without it `size` landed in the float slot
            args[5] = &epsilon;
            args[6] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // MAE Loss
    public unsafe float MaeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("mae_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: mae_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void MaeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("mae_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: mae_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Log-Cosh Loss
    public unsafe float LogCoshLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("log_cosh_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: log_cosh_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void LogCoshBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("log_cosh_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: log_cosh_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Quantile Loss
    public unsafe float QuantileLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float quantile)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("quantile_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: quantile_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &quantile;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void QuantileBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float quantile)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("quantile_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: quantile_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &quantile;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Hinge Loss
    public unsafe float HingeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("hinge_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hinge_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void HingeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("hinge_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hinge_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Squared Hinge Loss
    public unsafe float SquaredHingeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("squared_hinge_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: squared_hinge_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void SquaredHingeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("squared_hinge_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: squared_hinge_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Poisson Loss
    public unsafe float PoissonLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("poisson_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: poisson_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            float epsilon = 1e-7f; // the kernel takes (…, epsilon, size); without it `size` landed in the float slot
            args[3] = &epsilon;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void PoissonBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("poisson_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: poisson_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            float epsilon = 1e-7f; // the kernel takes (…, epsilon, size); without it `size` landed in the float slot
            args[3] = &epsilon;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Exponential Loss
    public unsafe float ExponentialLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("exponential_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: exponential_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void ExponentialBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("exponential_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: exponential_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Modified Huber Loss
    public unsafe float ModifiedHuberLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("modified_huber_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: modified_huber_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void ModifiedHuberBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("modified_huber_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: modified_huber_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Categorical Cross-Entropy Loss
    public unsafe float CategoricalCrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("categorical_cross_entropy_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: categorical_cross_entropy_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            float epsilon = 1e-7f; // the kernel takes (…, epsilon, size); without it `size` landed in the float slot
            args[3] = &epsilon;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void CategoricalCrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("categorical_cross_entropy_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: categorical_cross_entropy_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            float epsilon = 1e-7f; // the kernel takes (…, epsilon, size); without it `size` landed in the float slot
            args[3] = &epsilon;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Charbonnier Loss
    public unsafe float CharbonnierLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float epsilon)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("charbonnier_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: charbonnier_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &epsilon;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void CharbonnierBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float epsilon)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("charbonnier_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: charbonnier_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &epsilon;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Elastic Net Loss
    public unsafe float ElasticNetLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float l1Weight, float l2Weight)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (!_kernelCache.TryGetValue("elastic_net_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: elastic_net_loss");

        using var outputBuffer = AllocateBuffer(size);
            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = outputBuffer.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &l1Weight;
            args[4] = &l2Weight;
            args[5] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, size) / size;
    }

    public unsafe void ElasticNetBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float l1Weight, float l2Weight)
    {
        if (predictions is null) throw new ArgumentNullException(nameof(predictions));
        if (targets is null) throw new ArgumentNullException(nameof(targets));
        if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));
        if (!_kernelCache.TryGetValue("elastic_net_gradient", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: elastic_net_gradient");

            {
            IntPtr _p0 = predictions.Handle;
            IntPtr _p1 = targets.Handle;
            IntPtr _p2 = gradInput.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &l1Weight;
            args[4] = &l2Weight;
            args[5] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Contrastive Loss
    public unsafe float ContrastiveLoss(IGpuBuffer anchor, IGpuBuffer other, IGpuBuffer labels, int batchSize, int embeddingDim, float margin)
    {
        if (anchor is null) throw new ArgumentNullException(nameof(anchor));
        if (other is null) throw new ArgumentNullException(nameof(other));
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (!_kernelCache.TryGetValue("contrastive_loss", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: contrastive_loss");

        using var outputBuffer = AllocateBuffer(batchSize);
            {
            IntPtr _p0 = anchor.Handle;
            IntPtr _p1 = other.Handle;
            IntPtr _p2 = labels.Handle;
            IntPtr _p3 = outputBuffer.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &batchSize;
            args[5] = &embeddingDim;
            args[6] = &margin;


            uint grid = (uint)((batchSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        return Sum(outputBuffer, batchSize) / batchSize;
    }

    public unsafe void ContrastiveBackward(IGpuBuffer anchor, IGpuBuffer other, IGpuBuffer labels,
        IGpuBuffer gradAnchor, IGpuBuffer gradOther,
        int batchSize, int embeddingDim, float margin)
    {
        if (anchor is null) throw new ArgumentNullException(nameof(anchor));
        if (other is null) throw new ArgumentNullException(nameof(other));
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        if (gradAnchor is null) throw new ArgumentNullException(nameof(gradAnchor));
        if (gradOther is null) throw new ArgumentNullException(nameof(gradOther));
        if (!_kernelCache.TryGetValue("contrastive_loss_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: contrastive_loss_backward");

        int totalSize = batchSize * embeddingDim;
            {
            IntPtr _p0 = anchor.Handle;
            IntPtr _p1 = other.Handle;
            IntPtr _p2 = labels.Handle;
            IntPtr _p3 = gradAnchor.Handle;
            IntPtr _p4 = gradOther.Handle;
            void** args = stackalloc void*[8];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &batchSize;
            args[6] = &embeddingDim;
            args[7] = &margin;


            uint grid = (uint)((batchSize + DefaultBlockSize - 1) / DefaultBlockSize); // one thread per sample
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    #endregion

    #region Utility Operations

    public unsafe void Clamp(IGpuBuffer A, IGpuBuffer B, float min, float max, int size)
    {
        if (!_kernelCache.TryGetValue("clamp", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: clamp");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &min;
            args[3] = &max;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe float L2Norm(IGpuBuffer A, int size)
    {
        if (!_kernelCache.TryGetValue("l2_norm_squared", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: l2_norm_squared");

        using var squaredBuffer = AllocateBuffer(size);
        LaunchElementwiseOp(krnl, A.Handle, squaredBuffer.Handle, size);

        return MathF.Sqrt(Math.Max(0.0f, Sum(squaredBuffer, size)));
    }

    public void ClipByValue(IGpuBuffer A, IGpuBuffer B, float clipValue, int size)
    {
        Clamp(A, B, -clipValue, clipValue, size);
    }

    public unsafe void ClipByNorm(IGpuBuffer A, IGpuBuffer B, float maxNorm, int size)
    {
        if (!_kernelCache.TryGetValue("l2_norm_squared", out var squareKernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: l2_norm_squared");
        if (!_kernelCache.TryGetValue("clip_by_norm_from_squared_sum", out var clipKernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: clip_by_norm_from_squared_sum");
        using var squared = AllocateBuffer(size);
        using var squaredSum = AllocateBuffer(1);
        LaunchElementwiseOp(squareKernel, A.Handle, squared.Handle, size);
        SumAxis(squared, squaredSum, 1, size);
        IntPtr inputPointer = A.Handle, sumPointer = squaredSum.Handle, outputPointer = B.Handle;
        void** args = stackalloc void*[5];
        args[0] = &inputPointer; args[1] = &sumPointer; args[2] = &outputPointer; args[3] = &maxNorm; args[4] = &size;
        LaunchKernel(clipKernel, (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
        Synchronize();
    }

    public unsafe void Fma(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, IGpuBuffer D, int size)
    {
        // D = fma(A, B, C) in one kernel; D may alias C.
        if (size <= 0) return;
        if (!_kernelCache.TryGetValue("fma_vectors", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: fma_vectors");
        IntPtr pa = A.Handle, pb = B.Handle, pc = C.Handle, pd = D.Handle;
        int n = size;
        void** args = stackalloc void*[5];
        args[0] = &pa; args[1] = &pb; args[2] = &pc; args[3] = &pd; args[4] = &n;
        LaunchKernel(kernel, (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
        Synchronize();
    }

    public unsafe void Lerp(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, float t, int size)
    {
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), size, "Size must be positive.");
        if (a.Size < size)
            throw new ArgumentException($"Buffer 'a' capacity ({a.Size}) is less than size ({size}).", nameof(a));
        if (b.Size < size)
            throw new ArgumentException($"Buffer 'b' capacity ({b.Size}) is less than size ({size}).", nameof(b));
        if (output.Size < size)
            throw new ArgumentException($"Buffer 'output' capacity ({output.Size}) is less than size ({size}).", nameof(output));

        if (!_kernelCache.TryGetValue("lerp_fused", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: lerp_fused");

            {
            IntPtr _p0 = a.Handle;
            IntPtr _p1 = b.Handle;
            IntPtr _p2 = output.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &t;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void AddScaled(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, float scaleA, float scaleB, int size)
    {
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), size, "Size must be positive.");
        if (a.Size < size)
            throw new ArgumentException($"Buffer 'a' capacity ({a.Size}) is less than size ({size}).", nameof(a));
        if (b.Size < size)
            throw new ArgumentException($"Buffer 'b' capacity ({b.Size}) is less than size ({size}).", nameof(b));
        if (output.Size < size)
            throw new ArgumentException($"Buffer 'output' capacity ({output.Size}) is less than size ({size}).", nameof(output));

        if (!_kernelCache.TryGetValue("add_scaled", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: add_scaled");

            {
            IntPtr _p0 = a.Handle;
            IntPtr _p1 = b.Handle;
            IntPtr _p2 = output.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &scaleA;
            args[4] = &scaleB;
            args[5] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe float StdDev(IGpuBuffer input, int size)
    {
        if (size <= 0)
            throw new ArgumentOutOfRangeException(nameof(size), size, "Size must be positive.");
        if (input.Size < size)
            throw new ArgumentException($"Buffer 'input' capacity ({input.Size}) is less than size ({size}).", nameof(input));
        if (size <= 1) return 0.0f;

        using var mean = AllocateBuffer(1);
        using var squaredDeviations = AllocateBuffer(size);
        SumAxis(input, mean, 1, size);
        Scale(mean, mean, 1.0f / size, 1);
        if (!_kernelCache.TryGetValue("squared_deviation_from_mean", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: squared_deviation_from_mean");
        IntPtr inputPointer = input.Handle, meanPointer = mean.Handle, outputPointer = squaredDeviations.Handle;
        void** args = stackalloc void*[4];
        args[0] = &inputPointer; args[1] = &meanPointer; args[2] = &outputPointer; args[3] = &size;
        LaunchKernel(kernel, (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
        Synchronize();
        float variance = Sum(squaredDeviations, size) / size;
        return MathF.Sqrt(Math.Max(0.0f, variance));
    }

    public unsafe void ScatterAdd(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer destination, int sourceSize, int destSize)
    {
        if (!_kernelCache.TryGetValue("scatter_add_accumulate_deterministic", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: scatter_add_accumulate_deterministic");
        IntPtr sourcePointer = source.Handle, indexPointer = indices.Handle, destinationPointer = destination.Handle;
        void** args = stackalloc void*[5];
        args[0] = &sourcePointer; args[1] = &indexPointer; args[2] = &destinationPointer;
        args[3] = &sourceSize; args[4] = &destSize;
        LaunchKernel(kernel, (uint)((destSize + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
        Synchronize();
    }

    public unsafe void ScatterAddBackward(IGpuBuffer gradDestination, IGpuBuffer indices, IGpuBuffer gradSource,
        int numIndices, int featureSize)
    {
        // ScatterAddBackward is essentially a Gather operation
        // Uses the embedding forward kernel since it's equivalent
        Embedding(indices, gradDestination, gradSource, numIndices, featureSize);
    }

    public unsafe void Gather(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output, int numIndices, int featureSize)
    {
        // Uses the embedding forward kernel since it's equivalent
        Embedding(indices, source, output, numIndices, featureSize);
    }

    #endregion

    #region Comparison Operations

    public unsafe void GreaterThan(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        if (!_kernelCache.TryGetValue("greater_than", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: greater_than");

        LaunchBinaryOp(krnl, A, B, C, size);
    }

    public unsafe void LessThan(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        if (!_kernelCache.TryGetValue("less_than", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: less_than");

        LaunchBinaryOp(krnl, A, B, C, size);
    }

    // IEEE classify (isnan/isinf/isfinite): a real HIP kernel (bit-pattern, like the OpenCL
    // classify_float) is a HW-validation follow-up; the engine catches this and falls back to the
    // correct CPU path until then.
    public unsafe void ClassifyFloat(IGpuBuffer A, IGpuBuffer C, int mode, int size)
    {
        var kernel = ResolveParity210Kernel("parity210_classify_float");
        int __total = size; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = A.Handle; IntPtr la1 = C.Handle; int la2 = mode; int la3 = size;
        void** args = stackalloc void*[4];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void TakeAlongDim(IGpuBuffer input, IGpuBuffer indices, IGpuBuffer output, int outerSize, int axisOut, int innerSize, int axisIn)
    {
        var kernel = ResolveParity210Kernel("parity210_take_along_dim_f");
        int __total = outerSize*axisOut*innerSize; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = input.Handle; IntPtr la1 = indices.Handle; IntPtr la2 = output.Handle; int la3 = outerSize; int la4 = axisOut; int la5 = innerSize; int la6 = axisIn;
        void** args = stackalloc void*[7];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void Cross3(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int innerSize)
    {
        var kernel = ResolveParity210Kernel("parity210_cross3");
        int __total = outerSize*innerSize; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = a.Handle; IntPtr la1 = b.Handle; IntPtr la2 = output.Handle; int la3 = outerSize; int la4 = innerSize;
        void** args = stackalloc void*[5];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void Ldexp(IGpuBuffer input, IGpuBuffer exponents, IGpuBuffer output, int size)
    {
        var kernel = ResolveParity210Kernel("parity210_ldexp");
        int __total = size; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = input.Handle; IntPtr la1 = exponents.Handle; IntPtr la2 = output.Handle; int la3 = size;
        void** args = stackalloc void*[4];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void Kron2D(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int am, int an, int bp, int bq)
    {
        var kernel = ResolveParity210Kernel("parity210_kron2d");
        int __total = (am*bp)*(an*bq); if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = a.Handle; IntPtr la1 = b.Handle; IntPtr la2 = output.Handle; int la3 = am; int la4 = an; int la5 = bp; int la6 = bq;
        void** args = stackalloc void*[7];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void SearchSorted(IGpuBuffer sortedSeq, IGpuBuffer values, IGpuBuffer output, int seqLen, int numValues, int right)
    {
        var kernel = ResolveParity210Kernel("parity210_search_sorted");
        int __total = numValues; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = sortedSeq.Handle; IntPtr la1 = values.Handle; IntPtr la2 = output.Handle; int la3 = seqLen; int la4 = numValues; int la5 = right;
        void** args = stackalloc void*[6];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void NextAfter(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size)
    {
        var kernel = ResolveParity210Kernel("parity210_next_after");
        int __total = size; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = a.Handle; IntPtr la1 = b.Handle; IntPtr la2 = output.Handle; int la3 = size;
        void** args = stackalloc void*[4];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void IndexWrite(IGpuBuffer output, IGpuBuffer indices, IGpuBuffer source, float fillValue, int mode, int outerSize, int idxAxis, int innerSize, int dstAxis)
    {
        var kernel = ResolveParity210Kernel("parity210_index_write");
        int __total = outerSize*dstAxis*innerSize; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = output.Handle; IntPtr la1 = indices.Handle; IntPtr la2 = source.Handle; float la3 = fillValue; int la4 = mode; int la5 = outerSize; int la6 = idxAxis; int la7 = innerSize; int la8 = dstAxis;
        void** args = stackalloc void*[9];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7; args[8] = &la8;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void CDist(IGpuBuffer x1, IGpuBuffer x2, IGpuBuffer output, int m, int n, int d, float p)
    {
        p = AiDotNet.Tensors.Engines.DirectGpuTensorEngine.KernelNormOrder(p);
        var kernel = ResolveParity210Kernel("parity210_cdist");
        int __total = m*n; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = x1.Handle; IntPtr la1 = x2.Handle; IntPtr la2 = output.Handle; int la3 = m; int la4 = n; int la5 = d; float la6 = p;
        void** args = stackalloc void*[7];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void PDist(IGpuBuffer input, IGpuBuffer output, int n, int d, float p)
    {
        p = AiDotNet.Tensors.Engines.DirectGpuTensorEngine.KernelNormOrder(p);
        var kernel = ResolveParity210Kernel("parity210_pdist");
        int __total = n*n; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = input.Handle; IntPtr la1 = output.Handle; int la2 = n; int la3 = d; float la4 = p;
        void** args = stackalloc void*[5];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void Histc(IGpuBuffer input, IGpuBuffer hist, int n, int bins, float mn, float mx)
    {
        var kernel = ResolveParity210Kernel("parity210_histc");
        int __total = n; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = input.Handle; IntPtr la1 = hist.Handle; int la2 = n; int la3 = bins; float la4 = mn; float la5 = mx;
        void** args = stackalloc void*[6];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void BitonicStep(IGpuBuffer values, IGpuBuffer indices, int rowLen, int k, int j, int numRows, int descending)
    {
        var kernel = ResolveParity210Kernel("parity210_bitonic_step");
        int __total = numRows*rowLen; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = values.Handle; IntPtr la1 = indices.Handle; int la2 = rowLen; int la3 = k; int la4 = j; int la5 = numRows; int la6 = descending;
        void** args = stackalloc void*[7];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void CopyRows(IGpuBuffer src, IGpuBuffer dst, int srcRowLen, int dstRowLen, int numRows, int copyLen)
    {
        var kernel = ResolveParity210Kernel("parity210_copy_rows");
        int __total = numRows*copyLen; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = src.Handle; IntPtr la1 = dst.Handle; int la2 = srcRowLen; int la3 = dstRowLen; int la4 = numRows; int la5 = copyLen;
        void** args = stackalloc void*[6];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void Int32ToFloat(IGpuBuffer raw, IGpuBuffer output, int n)
    {
        var kernel = ResolveParity210Kernel("parity210_int32_to_float");
        if (GpuBufferCapacity.IsEmptyLaunch(n)) return; GpuBufferCapacity.Require(raw, n, nameof(raw)); GpuBufferCapacity.Require(output, n, nameof(output));
        uint gsz = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = raw.Handle; IntPtr la1 = output.Handle; int la2 = n;
        void** args = stackalloc void*[3];
        args[0] = &la0; args[1] = &la1; args[2] = &la2;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void ScatterPositions(IGpuBuffer output, int srcDim, int inner, int n)
    {
        var kernel = ResolveParity210Kernel("parity210_scatter_positions");
        if (GpuBufferCapacity.IsEmptyLaunch(n)) return; GpuBufferCapacity.RequirePositions(output, srcDim, inner, n);
        uint gsz = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = output.Handle; int la1 = srcDim; int la2 = inner; int la3 = n;
        void** args = stackalloc void*[4];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void IotaPad(IGpuBuffer idx, int l, int p, int numRows)
    {
        var kernel = ResolveParity210Kernel("parity210_iota_pad");
        int __total = numRows*p; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = idx.Handle; int la1 = l; int la2 = p; int la3 = numRows;
        void** args = stackalloc void*[4];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void Rwkv7Forward(IGpuBuffer r, IGpuBuffer kappa, IGpuBuffer kTilde, IGpuBuffer v, IGpuBuffer decayLogit, IGpuBuffer iclRate, IGpuBuffer output, IGpuBuffer sbuf, int batch, int seqLen, int modelDim, int numHeads, int headDim)
    {
        var kernel = ResolveParity210Kernel("parity210_rwkv7_forward");
        int __total = batch*numHeads; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = r.Handle; IntPtr la1 = kappa.Handle; IntPtr la2 = kTilde.Handle; IntPtr la3 = v.Handle; IntPtr la4 = decayLogit.Handle; IntPtr la5 = iclRate.Handle; IntPtr la6 = output.Handle; IntPtr la7 = sbuf.Handle; int la8 = batch; int la9 = seqLen; int la10 = modelDim; int la11 = numHeads; int la12 = headDim;
        void** args = stackalloc void*[13];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7; args[8] = &la8; args[9] = &la9; args[10] = &la10; args[11] = &la11; args[12] = &la12;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void HierarchicalSoftmaxPaths(IGpuBuffer acts, IGpuBuffer output, int rows, int treeDepth, int numClasses)
    {
        var kernel = ResolveParity210Kernel("parity210_hsoftmax_paths");
        int __total = rows*numClasses; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = acts.Handle; IntPtr la1 = output.Handle; int la2 = rows; int la3 = treeDepth; int la4 = numClasses;
        void** args = stackalloc void*[5];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void IsIn(IGpuBuffer elements, IGpuBuffer sortedTest, IGpuBuffer mask, int numElements, int testLen)
    {
        var kernel = ResolveParity210Kernel("parity210_isin");
        int __total = numElements; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = elements.Handle; IntPtr la1 = sortedTest.Handle; IntPtr la2 = mask.Handle; int la3 = numElements; int la4 = testLen;
        void** args = stackalloc void*[5];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void CopyBlock2D(IGpuBuffer block, IGpuBuffer output, int blockRows, int blockCols, int totalCols, int rowOff, int colOff)
    {
        var kernel = ResolveParity210Kernel("parity210_copy_block_2d");
        int __total = blockRows*blockCols; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = block.Handle; IntPtr la1 = output.Handle; int la2 = blockRows; int la3 = blockCols; int la4 = totalCols; int la5 = rowOff; int la6 = colOff;
        void** args = stackalloc void*[7];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void Zeta(IGpuBuffer x, IGpuBuffer q, IGpuBuffer output, int size)
    {
        var kernel = ResolveParity210Kernel("parity210_zeta");
        int __total = size; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = x.Handle; IntPtr la1 = q.Handle; IntPtr la2 = output.Handle; int la3 = size;
        void** args = stackalloc void*[4];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void Polygamma(IGpuBuffer x, IGpuBuffer output, int n, int size)
    {
        var kernel = ResolveParity210Kernel("parity210_polygamma");
        int __total = size; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = x.Handle; IntPtr la1 = output.Handle; int la2 = n; int la3 = size;
        void** args = stackalloc void*[4];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void ShiftedDiff(IGpuBuffer x, IGpuBuffer mask, int n)
    {
        var kernel = ResolveParity210Kernel("parity210_shifted_diff");
        int __total = n; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = x.Handle; IntPtr la1 = mask.Handle; int la2 = n;
        void** args = stackalloc void*[3];
        args[0] = &la0; args[1] = &la1; args[2] = &la2;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void ReflectPad1d(IGpuBuffer input, IGpuBuffer output, int batch, int l, int lp, int pad)
    {
        var kernel = ResolveParity210Kernel("parity210_reflect_pad_1d");
        int __total = batch*lp; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = input.Handle; IntPtr la1 = output.Handle; int la2 = batch; int la3 = l; int la4 = lp; int la5 = pad;
        void** args = stackalloc void*[6];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void StftMagPhase(IGpuBuffer padded, IGpuBuffer window, IGpuBuffer mag, IGpuBuffer phase, int batch, int lp, int nFft, int hop, int numFrames, int numFreqs)
    {
        var kernel = ResolveParity210Kernel("parity210_stft_mag_phase");
        int __total = batch*numFreqs*numFrames; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = padded.Handle; IntPtr la1 = window.Handle; IntPtr la2 = mag.Handle; IntPtr la3 = phase.Handle; int la4 = batch; int la5 = lp; int la6 = nFft; int la7 = hop; int la8 = numFrames; int la9 = numFreqs;
        void** args = stackalloc void*[10];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7; args[8] = &la8; args[9] = &la9;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void PhaseVocoder(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer newMag, IGpuBuffer newPhase, int leading, int numFrames, int numFreqs, int outFrames, float rate)
    {
        var kernel = ResolveParity210Kernel("parity210_phase_vocoder");
        int __total = leading*numFreqs; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = mag.Handle; IntPtr la1 = phase.Handle; IntPtr la2 = newMag.Handle; IntPtr la3 = newPhase.Handle; int la4 = leading; int la5 = numFrames; int la6 = numFreqs; int la7 = outFrames; float la8 = rate;
        void** args = stackalloc void*[9];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7; args[8] = &la8;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void BuildSpectrum(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer specRe, IGpuBuffer specIm, int batch, int numFreqs, int numFrames, int nFft)
    {
        var kernel = ResolveParity210Kernel("parity210_build_spectrum");
        int __total = batch*numFrames; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = mag.Handle; IntPtr la1 = phase.Handle; IntPtr la2 = specRe.Handle; IntPtr la3 = specIm.Handle; int la4 = batch; int la5 = numFreqs; int la6 = numFrames; int la7 = nFft;
        void** args = stackalloc void*[8];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void IstftFromSpectrum(IGpuBuffer specRe, IGpuBuffer specIm, IGpuBuffer window, IGpuBuffer result, IGpuBuffer windowSum, int batch, int numFrames, int nFft, int hop, int outputLength, int center)
    {
        var kernel = ResolveParity210Kernel("parity210_istft_from_spectrum");
        int __total = batch*outputLength; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = specRe.Handle; IntPtr la1 = specIm.Handle; IntPtr la2 = window.Handle; IntPtr la3 = result.Handle; IntPtr la4 = windowSum.Handle; int la5 = batch; int la6 = numFrames; int la7 = nFft; int la8 = hop; int la9 = outputLength; int la10 = center;
        void** args = stackalloc void*[11];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7; args[8] = &la8; args[9] = &la9; args[10] = &la10;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    private static bool IsReleased(IGpuBuffer buffer) =>
        buffer.Handle == IntPtr.Zero || (buffer is HipGpuBuffer hip && hip.IsReleased);

    public unsafe void StftBackwardFrames(IGpuBuffer grad, IGpuBuffer magnitude, IGpuBuffer phase, IGpuBuffer frameGrad, int batch, int nFft, int numFrames, int numFreqs, int phaseTarget)
    {
        var kernel = ResolveParity210Kernel("parity210_stft_backward_frames");
        int __total = GpuBufferCapacity.RequireStftFrames(grad, magnitude, phase, frameGrad, batch, nFft, numFrames, numFreqs, phaseTarget);
        if (IsReleased(grad) || IsReleased(magnitude) || IsReleased(phase) || IsReleased(frameGrad))
            throw new ObjectDisposedException(nameof(IGpuBuffer), "An STFT backward operand was released before launch.");
        uint grid = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = grad.Handle; IntPtr la1 = magnitude.Handle; IntPtr la2 = phase.Handle; IntPtr la3 = frameGrad.Handle; int la4 = batch; int la5 = nFft; int la6 = numFrames; int la7 = numFreqs; int la8 = phaseTarget;
        void** args = stackalloc void*[9];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7; args[8] = &la8;
        LaunchKernel(kernel, grid, DefaultBlockSize, args);
        if (_stream != IntPtr.Zero)
            HipNativeBindings.CheckError(HipNativeBindings.hipStreamSynchronize(_stream), "hipStreamSynchronize (STFT backward)");
    }
    public unsafe void StftBackwardSignal(IGpuBuffer frameGrad, IGpuBuffer window, IGpuBuffer gradSignal, int batch, int length, int pad, int nFft, int hop, int numFrames)
    {
        var kernel = ResolveParity210Kernel("parity210_stft_backward_signal");
        int __total = GpuBufferCapacity.RequireStftSignal(frameGrad, window, gradSignal, batch, length, pad, nFft, hop, numFrames);
        if (IsReleased(frameGrad) || IsReleased(window) || IsReleased(gradSignal))
            throw new ObjectDisposedException(nameof(IGpuBuffer), "An STFT backward operand was released before launch.");
        uint grid = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = frameGrad.Handle; IntPtr la1 = window.Handle; IntPtr la2 = gradSignal.Handle; int la3 = batch; int la4 = length; int la5 = pad; int la6 = nFft; int la7 = hop; int la8 = numFrames;
        void** args = stackalloc void*[9];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7; args[8] = &la8;
        LaunchKernel(kernel, grid, DefaultBlockSize, args);
        if (_stream != IntPtr.Zero)
            HipNativeBindings.CheckError(HipNativeBindings.hipStreamSynchronize(_stream), "hipStreamSynchronize (STFT backward)");
    }
    public unsafe void StftBackwardWindow(IGpuBuffer frameGrad, IGpuBuffer signal, IGpuBuffer gradWindow, int batch, int length, int pad, int nFft, int hop, int numFrames)
    {
        var kernel = ResolveParity210Kernel("parity210_stft_backward_window");
        int __total = GpuBufferCapacity.RequireStftWindow(frameGrad, signal, gradWindow, batch, length, pad, nFft, hop, numFrames);
        if (IsReleased(frameGrad) || IsReleased(signal) || IsReleased(gradWindow))
            throw new ObjectDisposedException(nameof(IGpuBuffer), "An STFT backward operand was released before launch.");
        uint grid = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = frameGrad.Handle; IntPtr la1 = signal.Handle; IntPtr la2 = gradWindow.Handle; int la3 = batch; int la4 = length; int la5 = pad; int la6 = nFft; int la7 = hop; int la8 = numFrames;
        void** args = stackalloc void*[9];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7; args[8] = &la8;
        LaunchKernel(kernel, grid, DefaultBlockSize, args);
        if (_stream != IntPtr.Zero)
            HipNativeBindings.CheckError(HipNativeBindings.hipStreamSynchronize(_stream), "hipStreamSynchronize (STFT backward)");
    }
    public unsafe void IstftNormalize(IGpuBuffer result, IGpuBuffer windowSum, int total)
    {
        var kernel = ResolveParity210Kernel("parity210_istft_normalize");
        int __total = total; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = result.Handle; IntPtr la1 = windowSum.Handle; int la2 = total;
        void** args = stackalloc void*[3];
        args[0] = &la0; args[1] = &la1; args[2] = &la2;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void HistogramDD(IGpuBuffer samples, IGpuBuffer hist, IGpuBuffer bins, IGpuBuffer mins, IGpuBuffer maxs, int n, int d)
    {
        var kernel = ResolveParity210Kernel("parity210_histogramdd");
        int __total = n; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = samples.Handle; IntPtr la1 = hist.Handle; IntPtr la2 = bins.Handle; IntPtr la3 = mins.Handle; IntPtr la4 = maxs.Handle; int la5 = n; int la6 = d;
        void** args = stackalloc void*[7];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void MasksToBoxes(IGpuBuffer masks, IGpuBuffer output, int n, int h, int w)
    {
        var kernel = ResolveParity210Kernel("parity210_masks_to_boxes");
        int __total = n; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = masks.Handle; IntPtr la1 = output.Handle; int la2 = n; int la3 = h; int la4 = w;
        void** args = stackalloc void*[5];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void PairwiseIou(IGpuBuffer boxes, IGpuBuffer iou, int n)
    {
        var kernel = ResolveParity210Kernel("parity210_pairwise_iou");
        int __total = n*n; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = boxes.Handle; IntPtr la1 = iou.Handle; int la2 = n;
        void** args = stackalloc void*[3];
        args[0] = &la0; args[1] = &la1; args[2] = &la2;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void LogicalOp(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int mode, int n)
    {
        var kernel = ResolveParity210Kernel("parity210_logical_op");
        int __total = n; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = a.Handle; IntPtr la1 = b.Handle; IntPtr la2 = output.Handle; int la3 = mode; int la4 = n;
        void** args = stackalloc void*[5];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void LogicalNot(IGpuBuffer a, IGpuBuffer output, int n)
    {
        var kernel = ResolveParity210Kernel("parity210_logical_not");
        int __total = n; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = a.Handle; IntPtr la1 = output.Handle; int la2 = n;
        void** args = stackalloc void*[3];
        args[0] = &la0; args[1] = &la1; args[2] = &la2;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void GridSampleBackwardInputNhwc(IGpuBuffer gradOut, IGpuBuffer grid, IGpuBuffer gradIn, int batch, int h, int w, int c, int outH, int outW)
    {
        var kernel = ResolveParity210Kernel("parity210_gridsample_backward_input");
        int __total = batch*outH*outW*c; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = gradOut.Handle; IntPtr la1 = grid.Handle; IntPtr la2 = gradIn.Handle; int la3 = batch; int la4 = h; int la5 = w; int la6 = c; int la7 = outH; int la8 = outW;
        void** args = stackalloc void*[9];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7; args[8] = &la8;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void GridSampleBackwardGridNhwc(IGpuBuffer gradOut, IGpuBuffer input, IGpuBuffer grid, IGpuBuffer gradGrid, int batch, int h, int w, int c, int outH, int outW)
    {
        var kernel = ResolveParity210Kernel("parity210_gridsample_backward_grid");
        int __total = batch*outH*outW; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = gradOut.Handle; IntPtr la1 = input.Handle; IntPtr la2 = grid.Handle; IntPtr la3 = gradGrid.Handle; int la4 = batch; int la5 = h; int la6 = w; int la7 = c; int la8 = outH; int la9 = outW;
        void** args = stackalloc void*[10];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7; args[8] = &la8; args[9] = &la9;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void ScatterReduce(IGpuBuffer output, IGpuBuffer source, IGpuBuffer index, int outerSize, int srcDim, int dstDim, int innerSize, int mode)
    {
        var kernel = ResolveParity210Kernel("parity210_scatter_reduce");
        int __total = outerSize*srcDim*innerSize; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = output.Handle; IntPtr la1 = source.Handle; IntPtr la2 = index.Handle; int la3 = outerSize; int la4 = srcDim; int la5 = dstDim; int la6 = innerSize; int la7 = mode;
        void** args = stackalloc void*[8];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }
    public unsafe void Unfold(IGpuBuffer src, IGpuBuffer dst, int outerSize, int dimSize, int innerSize, int nWindows, int size, int step)
    {
        var kernel = ResolveParity210Kernel("parity210_unfold");
        int __total = outerSize*nWindows*innerSize*size; if (__total <= 0) return;
        uint gsz = (uint)((__total + DefaultBlockSize - 1) / DefaultBlockSize);
        IntPtr la0 = src.Handle; IntPtr la1 = dst.Handle; int la2 = outerSize; int la3 = dimSize; int la4 = innerSize; int la5 = nWindows; int la6 = size; int la7 = step;
        void** args = stackalloc void*[8];
        args[0] = &la0; args[1] = &la1; args[2] = &la2; args[3] = &la3; args[4] = &la4; args[5] = &la5; args[6] = &la6; args[7] = &la7;
        LaunchKernel(kernel, gsz, DefaultBlockSize, args);
        Synchronize();
    }

    public unsafe void Equal(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        if (!_kernelCache.TryGetValue("equals", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: equals");

        LaunchBinaryOp(krnl, A, B, C, size);
    }

    public unsafe void Where(IGpuBuffer condition, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        if (!_kernelCache.TryGetValue("where_cond", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: where_cond");

            {
            IntPtr _p0 = condition.Handle;
            IntPtr _p1 = A.Handle;
            IntPtr _p2 = B.Handle;
            IntPtr _p3 = C.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void NotEqualScalar(IGpuBuffer A, IGpuBuffer C, float scalar, int size)
    {
        if (!_kernelCache.TryGetValue("not_equal_scalar", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: not_equal_scalar");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = C.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &scalar;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    private unsafe void LaunchBinaryOp(IntPtr krnl, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            IntPtr _p2 = C.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <summary>
    /// Launches a binary op with automatic vec4 selection when size is divisible by 4.
    /// </summary>
    private unsafe void LaunchBinaryOpAutoVec4(string kernelName, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        if (size % 4 == 0 && _kernelCache.TryGetValue(kernelName + "_vec4", out var vec4Krnl))
        {
            int size4 = size / 4;
                {
                IntPtr _p0 = A.Handle;
                IntPtr _p1 = B.Handle;
                IntPtr _p2 = C.Handle;
                void** args = stackalloc void*[4];
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &_p2;
                args[3] = &size4;
                uint grid = (uint)((size4 + DefaultBlockSize - 1) / DefaultBlockSize);
                LaunchKernel(vec4Krnl, grid, DefaultBlockSize, args);
                Synchronize();
                }
            return;
        }

        if (!_kernelCache.TryGetValue(kernelName, out var krnl))
            throw new GpuCapabilityUnavailableException($"HIP kernel not found: {kernelName}");
        LaunchBinaryOp(krnl, A, B, C, size);
    }

    #endregion

    #region Statistics Operations

    public unsafe void MeanAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
    {
        if (!_kernelCache.TryGetValue("sum_axis", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: sum_axis");

        // First sum, then divide
            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &outerSize;
            args[3] = &reduceSize;


            uint grid = (uint)((outerSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }

        // Divide by reduceSize to get mean
        Scale(B, B, 1.0f / reduceSize, outerSize);
    }

    // var_axis reduces each [reduceSize] row of [outerSize, reduceSize], one thread per row. This used to launch
    // compute_mean_var, BatchNorm's kernel, which reduces over the OUTER axis and writes reduceSize means and
    // variances: wrong values, and for a whole-tensor variance (outerSize 1) a write of reduceSize floats into
    // one-element buffers, corrupting whatever device memory followed them.
    public unsafe void VarAxis(IGpuBuffer A, IGpuBuffer mean, IGpuBuffer variance, int outerSize, int reduceSize)
    {
        if (!_kernelCache.TryGetValue("var_axis", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: var_axis");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = mean.Handle;
            IntPtr _p2 = variance.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &outerSize;
            args[4] = &reduceSize;


            uint grid = (uint)((outerSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    // Rows at least this wide reduce with one block per row (arg_extreme_axis_rows, the CUDA kernel); narrower rows
    // keep one thread per row.
    private long _argExtremeRowLaunches;
    long IArgExtremeRowLaunchCounter.ArgExtremeRowLaunches => System.Threading.Interlocked.Read(ref _argExtremeRowLaunches);


    private unsafe bool TryLaunchArgExtremeRows(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize, int findMin)
    {
        if (reduceSize < ArgExtremeRows.MinWidth || outerSize <= 0
            || !_kernelCache.TryGetValue("arg_extreme_axis_rows", out var kernel))
            return false;
        IntPtr inputPtr = A.Handle;
        IntPtr indicesPtr = indices.Handle;
        int outerSizeVal = outerSize, reduceSizeVal = reduceSize, findMinVal = findMin;
        void** args = stackalloc void*[5];
        args[0] = &inputPtr; args[1] = &indicesPtr; args[2] = &outerSizeVal; args[3] = &reduceSizeVal; args[4] = &findMinVal;
        LaunchKernel(kernel, (uint)outerSize, DefaultBlockSize, args);
        System.Threading.Interlocked.Increment(ref _argExtremeRowLaunches);
        return true;
    }

    public unsafe void ArgMax(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize)
    {
        if (TryLaunchArgExtremeRows(A, indices, outerSize, reduceSize, findMin: 0)) { Synchronize(); return; }
        if (!_kernelCache.TryGetValue("argmax_axis", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: argmax_axis");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = indices.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &outerSize;
            args[3] = &reduceSize;


            uint grid = (uint)((outerSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void ArgMin(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize)
    {
        if (TryLaunchArgExtremeRows(A, indices, outerSize, reduceSize, findMin: 1)) { Synchronize(); return; }
        if (!_kernelCache.TryGetValue("argmin_axis", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: argmin_axis");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = indices.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &outerSize;
            args[3] = &reduceSize;


            uint grid = (uint)((outerSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void MaxAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
    {
        if (!_kernelCache.TryGetValue("max_axis", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: max_axis");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &outerSize;
            args[3] = &reduceSize;


            uint grid = (uint)((outerSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void TopK(IGpuBuffer A, IGpuBuffer values, IGpuBuffer indices, int outerSize, int reduceSize, int k, bool sorted = true)
    {
        if (outerSize <= 0 || reduceSize <= 0 || k <= 0) return;
        if (k > reduceSize) throw new ArgumentOutOfRangeException(nameof(k), "k cannot exceed reduceSize.");
        if (!_kernelCache.TryGetValue("topk", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: topk");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = values.Handle;
            IntPtr _p2 = indices.Handle;
            var _p3 = sorted ? 1 : 0;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &outerSize;
            args[4] = &reduceSize;
            args[5] = &k;
            args[6] = &_p3;


            // One block per row, 256 threads (the exact selection's block reduction needs a power of two)
            uint grid = (uint)outerSize;
            LaunchKernel(krnl, grid, DefaultBlockSize, args, 0);
            Synchronize();
            }
    }

    public unsafe void AffineGrid(IGpuBuffer theta, IGpuBuffer grid, int batch, int outputHeight, int outputWidth)
    {
        if (!_kernelCache.TryGetValue("affine_grid", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: affine_grid");

            {
            IntPtr _p0 = theta.Handle;
            IntPtr _p1 = grid.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batch;
            args[3] = &outputHeight;
            args[4] = &outputWidth;


            // 3D grid: (width, height, batch)
            uint gridX = (uint)((outputWidth + 15) / 16);
            uint gridY = (uint)((outputHeight + 15) / 16);
            uint gridZ = (uint)Math.Min((long)batch, MaxGridDimY);
            LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
            Synchronize();
            }
    }

    public unsafe void GridSample(IGpuBuffer input, IGpuBuffer grid, IGpuBuffer output,
        int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth,
        int paddingMode = 0, bool alignCorners = false)
    {
        if (!_kernelCache.TryGetValue("grid_sample", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: grid_sample");

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = grid.Handle;
            IntPtr _p2 = output.Handle;
            void** args = stackalloc void*[11];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batch;
            args[4] = &channels;
            args[5] = &inHeight;
            args[6] = &inWidth;
            args[7] = &outHeight;
            args[8] = &outWidth;
            args[9] = &paddingMode;
            int alignCornersInt = alignCorners ? 1 : 0;
            args[10] = &alignCornersInt;

                uint gridX = (uint)((outWidth + 15) / 16);
                uint gridY = (uint)((outHeight + 15) / 16);
                uint gridZ = (uint)Math.Min((long)(batch * channels), MaxGridDimY);
                LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
                Synchronize();
            }
    }

    public unsafe void GridSampleBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer grid,
        IGpuBuffer gradInput, IGpuBuffer gradGrid,
        int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth,
        int paddingMode = 0, bool alignCorners = false)
    {
        IntPtr _p0 = gradOutput.Handle;
        IntPtr _p1 = input.Handle;
        IntPtr _p2 = grid.Handle;
        IntPtr _p3 = gradInput.Handle;
        IntPtr _p4 = gradGrid.Handle;
        int alignCornersInt = alignCorners ? 1 : 0;

        if (GpuDeterminism.IsActive)
        {
            // Issue #382: split into gradGrid (per output pos) + gradInput (per input cell).
            if (!_kernelCache.TryGetValue("grid_sample_backward_grad_grid_deterministic", out var krnlG))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: grid_sample_backward_grad_grid_deterministic");

            void** argsG = stackalloc void*[12];
            argsG[0] = &_p0;
            argsG[1] = &_p1;
            argsG[2] = &_p2;
            argsG[3] = &_p4;
            argsG[4] = &batch;
            argsG[5] = &channels;
            argsG[6] = &inHeight;
            argsG[7] = &inWidth;
            argsG[8] = &outHeight;
            argsG[9] = &outWidth;
            argsG[10] = &paddingMode;
            argsG[11] = &alignCornersInt;
            uint gGX = (uint)((outWidth + 15) / 16);
            uint gGY = (uint)((outHeight + 15) / 16);
            uint gGZ = (uint)Math.Min((long)batch, MaxGridDimY);
            LaunchKernel3D(krnlG, gGX, gGY, gGZ, 16, 16, 1, argsG);

            if (!_kernelCache.TryGetValue("grid_sample_backward_grad_input_deterministic", out var krnlI))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: grid_sample_backward_grad_input_deterministic");

            void** argsI = stackalloc void*[11];
            argsI[0] = &_p0;
            argsI[1] = &_p2;
            argsI[2] = &_p3;
            argsI[3] = &batch;
            argsI[4] = &channels;
            argsI[5] = &inHeight;
            argsI[6] = &inWidth;
            argsI[7] = &outHeight;
            argsI[8] = &outWidth;
            argsI[9] = &paddingMode;
            argsI[10] = &alignCornersInt;
            uint gIX = (uint)((inWidth + 15) / 16);
            uint gIY = (uint)((inHeight + 15) / 16);
            uint gIZ = (uint)Math.Min((long)(batch * channels), MaxGridDimY);
            LaunchKernel3D(krnlI, gIX, gIY, gIZ, 16, 16, 1, argsI);
            Synchronize();
            return;
        }

        if (!_kernelCache.TryGetValue("grid_sample_backward", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: grid_sample_backward");

        void** args = stackalloc void*[13];
        args[0] = &_p0;
        args[1] = &_p1;
        args[2] = &_p2;
        args[3] = &_p3;
        args[4] = &_p4;
        args[5] = &batch;
        args[6] = &channels;
        args[7] = &inHeight;
        args[8] = &inWidth;
        args[9] = &outHeight;
        args[10] = &outWidth;
        args[11] = &paddingMode;
        args[12] = &alignCornersInt;
        uint gridX = (uint)((outWidth + 15) / 16);
        uint gridY = (uint)((outHeight + 15) / 16);
        uint gridZ = (uint)Math.Min((long)batch, MaxGridDimY);
        LaunchKernel3D(krnl, gridX, gridY, gridZ, 16, 16, 1, args);
        Synchronize();
    }

    public void BroadcastMultiplyLastAxis(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int outerSize, int innerSize)
        // This looked up "broadcast_multiply_last_axis", which no HIP source defines, so every call threw
        // GpuCapabilityUnavailableException and the engine fell back to the CPU. broadcast_mul_last is
        // C[idx] = A[idx] * B[idx % innerSize] with these five arguments (CudaBackend made the same repoint).
        => BroadcastMulLast(A, B, C, outerSize, innerSize);

    public unsafe void BroadcastMultiplyFirstAxis(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int outerSize, int innerSize)
    {
        if (!_kernelCache.TryGetValue("broadcast_multiply_first_axis", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: broadcast_multiply_first_axis");

            {
            IntPtr _p0 = A.Handle;
            IntPtr _p1 = B.Handle;
            IntPtr _p2 = C.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &outerSize;
            args[4] = &innerSize;


            int totalSize = outerSize * innerSize;
            uint grid = (uint)((totalSize + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    #endregion

    #region FFT and Signal Processing

    private IntPtr GetRequiredFftKernel(string kernelName)
    {
        if (_kernelCache.TryGetValue(kernelName, out var kernel))
            return kernel;

        throw new InvalidOperationException(
            $"HIP kernel not found: {kernelName}. The FFT module is unavailable on this device " +
            $"({DeviceName}); the transform cannot run.");
    }

    /// <summary>
    /// Performs in-place FFT or IFFT using the Cooley-Tukey radix-2 algorithm.
    /// </summary>
    public unsafe void FFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag, int n, bool inverse)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        IntPtr bitRevKernel = GetRequiredFftKernel("bit_reverse_permutation");
        IntPtr butterflyKernel = GetRequiredFftKernel("fft_butterfly");
        IntPtr scaleKernel = inverse ? GetRequiredFftKernel("scale_inverse") : IntPtr.Zero;

        int log2n = (int)Math.Log(n, 2);
        bool inputAliasesOutput =
            inputReal.Handle == outputReal.Handle || inputReal.Handle == outputImag.Handle ||
            inputImag.Handle == outputReal.Handle || inputImag.Handle == outputImag.Handle;
        bool needsScratch = inputAliasesOutput;
        using var permScratchReal = needsScratch ? AllocateBufferUninitialized(n) : null;
        using var permScratchImag = needsScratch ? AllocateBufferUninitialized(n) : null;
        IGpuBuffer transformReal = permScratchReal ?? outputReal;
        IGpuBuffer transformImag = permScratchImag ?? outputImag;

        // Distinct outputs receive the permutation directly. Aliased calls use scratch as the
        // transform buffer and copy only the completed FFT back to the caller.
        {
            uint gridSize = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = inputReal.Handle;
            IntPtr _p1 = inputImag.Handle;
            IntPtr _p2 = transformReal.Handle;
            IntPtr _p3 = transformImag.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &n;
            args[5] = &log2n;


            LaunchKernel(bitRevKernel, gridSize, (uint)DefaultBlockSize, args);
            }
        }

        // Butterfly stages
        int inverseFlag = inverse ? 1 : 0;
        for (int stride = 2; stride <= n; stride *= 2)
        {
            int numButterflies = n / 2;
            uint gridSize = (uint)((numButterflies + DefaultBlockSize - 1) / DefaultBlockSize);

                {
                IntPtr _p0 = transformReal.Handle;
                IntPtr _p1 = transformImag.Handle;
                #pragma warning disable CA2014
                void** args = stackalloc void*[5];
                #pragma warning restore CA2014
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &n;
                args[3] = &stride;
                args[4] = &inverseFlag;


                LaunchKernel(butterflyKernel, gridSize, (uint)DefaultBlockSize, args);
                }
        }

        if (needsScratch)
        {
            HipCopyBuffer(transformReal, outputReal, n);
            HipCopyBuffer(transformImag, outputImag, n);
        }

        // Scale by 1/n for inverse FFT (n elements, factor 1/n).
        if (inverse)
        {
            uint gridSize = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);
                {
                IntPtr _p0 = outputReal.Handle;
                IntPtr _p1 = outputImag.Handle;
                float invScale = 1.0f / n;
                void** args = stackalloc void*[4];
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &n;
                args[3] = &invScale;


                LaunchKernel(scaleKernel, gridSize, (uint)DefaultBlockSize, args);
                }
        }

        Synchronize();
    }

    /// <summary>
    /// Real-to-complex FFT exploiting conjugate symmetry.
    /// </summary>
    public unsafe void RFFT(IGpuBuffer input, IGpuBuffer outputReal, IGpuBuffer outputImag, int n)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        // Allocate temporary buffers for full complex FFT
        using var tempReal = AllocateBuffer(n);
        using var tempImag = AllocateBuffer(n);

        // Copy real input to tempReal, zero tempImag
        HipCopyBuffer(input, tempReal, n);
        HipZeroBuffer(tempImag, n);

        // Perform full FFT
        FFT(tempReal, tempImag, tempReal, tempImag, n, inverse: false);

        // Post-process to extract positive frequencies (n/2 + 1 elements)
        if (_kernelCache.TryGetValue("rfft_postprocess", out var postprocessKernel))
        {
            int outLen = n / 2 + 1;
            uint gridSize = (uint)((outLen + DefaultBlockSize - 1) / DefaultBlockSize);

                {
                IntPtr _p0 = tempReal.Handle;
                IntPtr _p1 = tempImag.Handle;
                IntPtr _p2 = outputReal.Handle;
                IntPtr _p3 = outputImag.Handle;
                void** args = stackalloc void*[5];
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &_p2;
                args[3] = &_p3;
                args[4] = &n;


                LaunchKernel(postprocessKernel, gridSize, (uint)DefaultBlockSize, args);
                }
        }

        Synchronize();
    }

    /// <summary>
    /// Complex-to-real IFFT exploiting conjugate symmetry.
    /// </summary>
    public unsafe void IRFFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer output, int n)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        // Allocate temporary buffers for full complex FFT
        using var tempReal = AllocateBuffer(n);
        using var tempImag = AllocateBuffer(n);

        // Pre-process to reconstruct negative frequencies
        if (_kernelCache.TryGetValue("irfft_preprocess", out var preprocessKernel))
        {
            uint gridSize = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);

                {
                IntPtr _p0 = inputReal.Handle;
                IntPtr _p1 = inputImag.Handle;
                IntPtr _p2 = tempReal.Handle;
                IntPtr _p3 = tempImag.Handle;
                void** args = stackalloc void*[5];
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &_p2;
                args[3] = &_p3;
                args[4] = &n;


                LaunchKernel(preprocessKernel, gridSize, (uint)DefaultBlockSize, args);
                }
        }

        // Perform full inverse FFT
        using var outputImag = AllocateBuffer(n);
        FFT(tempReal, tempImag, output, outputImag, n, inverse: true);
    }

    /// <summary>
    /// Batched FFT for processing multiple signals in parallel.
    /// </summary>
    public unsafe void BatchedFFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag, int batch, int n, bool inverse)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        // One launch when a row fits in shared memory (2*n floats, 32 KB at n = 4096): batched_fft_smem
        // bit-reverses on load, runs every stage on chip and writes once. Same kernel as CUDA's.
        if (batch > 0 && n >= 2 && n <= 4096 && (n & (n - 1)) == 0
            && _kernelCache.TryGetValue("batched_fft_smem", out var smemFftKernel))
        {
            IntPtr inRe = inputReal.Handle, inIm = inputImag.Handle, outRe = outputReal.Handle, outIm = outputImag.Handle;
            int lg = (int)Math.Round(Math.Log(n, 2));
            int invFlag = inverse ? 1 : 0;
            float scale = inverse ? 1.0f / n : 1.0f;
            void** smemArgs = stackalloc void*[8];
            smemArgs[0] = &inRe;
            smemArgs[1] = &inIm;
            smemArgs[2] = &outRe;
            smemArgs[3] = &outIm;
            smemArgs[4] = &n;
            smemArgs[5] = &lg;
            smemArgs[6] = &invFlag;
            smemArgs[7] = &scale;
            LaunchKernelWithSharedMem(smemFftKernel, (uint)batch, (uint)Math.Min(n / 2, 512),
                (uint)(2 * n * sizeof(float)), smemArgs);
            return;
        }

        IntPtr bitRevKernel = GetRequiredFftKernel("batched_bit_reverse");
        IntPtr butterflyKernel = GetRequiredFftKernel("batched_fft_butterfly");
        IntPtr scaleKernel = inverse ? GetRequiredFftKernel("scale_inverse") : IntPtr.Zero;

        int log2n = (int)Math.Log(n, 2);
        bool inputAliasesOutput =
            inputReal.Handle == outputReal.Handle || inputReal.Handle == outputImag.Handle ||
            inputImag.Handle == outputReal.Handle || inputImag.Handle == outputImag.Handle;
        bool needsScratch = inputAliasesOutput;
        int total = batch * n;
        using var brScratchReal = needsScratch ? AllocateBufferUninitialized(total) : null;
        using var brScratchImag = needsScratch ? AllocateBufferUninitialized(total) : null;
        IGpuBuffer transformReal = brScratchReal ?? outputReal;
        IGpuBuffer transformImag = brScratchImag ?? outputImag;

        {
            uint gridX = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);
            uint gridY = (uint)Math.Min((long)batch, MaxGridDimY);

            {
            IntPtr _p0 = inputReal.Handle;
            IntPtr _p1 = inputImag.Handle;
            IntPtr _p2 = transformReal.Handle;
            IntPtr _p3 = transformImag.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &batch;
            args[5] = &n;
            args[6] = &log2n;


            LaunchKernel2D(bitRevKernel, gridX, gridY, (uint)DefaultBlockSize, 1, args);
            }
        }

        // Batched butterfly stages
        int inverseFlag = inverse ? 1 : 0;
        for (int stride = 2; stride <= n; stride *= 2)
        {
            int numButterflies = n / 2;
            uint gridX = (uint)((numButterflies + DefaultBlockSize - 1) / DefaultBlockSize);
            uint gridZ = (uint)Math.Min((long)batch, MaxGridDimY);

                {
                IntPtr _p0 = transformReal.Handle;
                IntPtr _p1 = transformImag.Handle;
#pragma warning disable CA2014
                void** args = stackalloc void*[6];
#pragma warning restore CA2014
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &batch;
                args[3] = &n;
                args[4] = &stride;
                args[5] = &inverseFlag;

                LaunchKernel3D(butterflyKernel, gridX, 1, gridZ, (uint)DefaultBlockSize, 1, 1, args);
                }
        }

        if (needsScratch)
        {
            HipCopyBuffer(transformReal, outputReal, total);
            HipCopyBuffer(transformImag, outputImag, total);
        }

        // Scale batched inverse: touch batch*n elements but scale each by 1/n (NOT 1/(batch*n)).
        if (inverse)
        {
            uint gridSize = (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize);
                {
                IntPtr _p0 = outputReal.Handle;
                IntPtr _p1 = outputImag.Handle;
                float invScale = 1.0f / n;   // per-transform length, NOT 1/(batch*n)
                void** args = stackalloc void*[4];
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &total;
                args[3] = &invScale;


                LaunchKernel(scaleKernel, gridSize, (uint)DefaultBlockSize, args);
                }
        }

        Synchronize();
    }

    /// <summary>
    /// 2D FFT using row-column decomposition.
    /// </summary>
    private unsafe void StridedDft(IGpuBuffer inRe, IGpuBuffer inIm, IGpuBuffer outRe, IGpuBuffer outIm,
        int lines, int n, int elemStride, int lineStride, bool inverse)
    {
        IntPtr kernel = GetRequiredFftKernel("strided_dft");
        IntPtr p0 = inRe.Handle, p1 = inIm.Handle, p2 = outRe.Handle, p3 = outIm.Handle;
        int inv = inverse ? 1 : 0;
        void** args = stackalloc void*[9];
        args[0] = &p0; args[1] = &p1; args[2] = &p2; args[3] = &p3;
        args[4] = &lines; args[5] = &n; args[6] = &elemStride; args[7] = &lineStride; args[8] = &inv;
        int total = lines * n;
        LaunchKernel(kernel, (uint)((total + 255) / 256), 256, args);
    }

    public unsafe void FFT2D(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag, int height, int width, bool inverse)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        if ((height & (height - 1)) != 0 || (width & (width - 1)) != 0)
        {
            // The radix-2 kernels need power-of-two sides: rows into a temporary, then columns into the output.
            using var rowsReal = AllocateBuffer(height * width);
            using var rowsImag = AllocateBuffer(height * width);
            StridedDft(inputReal, inputImag, rowsReal, rowsImag, height, width, 1, width, inverse);
            StridedDft(rowsReal, rowsImag, outputReal, outputImag, width, height, width, 1, inverse);
            return;
        }

        IntPtr rowsBitRevKernel = GetRequiredFftKernel("fft_rows_bit_reverse");
        IntPtr rowsButterflyKernel = GetRequiredFftKernel("fft_rows_butterfly");
        IntPtr colsBitRevKernel = GetRequiredFftKernel("fft_cols_bit_reverse");
        IntPtr colsButterflyKernel = GetRequiredFftKernel("fft_cols_butterfly");
        IntPtr scaleKernel = inverse ? GetRequiredFftKernel("scale_inverse") : IntPtr.Zero;

        int total = height * width;
        int log2Width = (int)Math.Log(width, 2);
        int log2Height = (int)Math.Log(height, 2);

        // Row permutation writes input -> scratch; after the row butterflies, the column
        // permutation writes scratch -> output. Both permutation kernels therefore remain
        // out of place without any full-buffer copy-back.
        using var brScratch2DReal = AllocateBufferUninitialized(total);
        using var brScratch2DImag = AllocateBufferUninitialized(total);

        // Row-wise bit reversal (DIT operates on bit-reversed input) then row butterflies. The previous
        // code left an EMPTY per-row loop here (no bit reversal at all), so the DIT butterflies ran on
        // un-permuted data and the whole 2D FFT produced garbage. Now each row is bit-reversed first.
        {
            uint gridBrX = (uint)((width + DefaultBlockSize - 1) / DefaultBlockSize);
            uint gridBrY = (uint)height;
            IntPtr _b0 = inputReal.Handle;
            IntPtr _b1 = inputImag.Handle;
            IntPtr _b2 = brScratch2DReal.Handle;
            IntPtr _b3 = brScratch2DImag.Handle;
#pragma warning disable CA2014
            void** brArgs = stackalloc void*[7];
#pragma warning restore CA2014
            brArgs[0] = &_b0;
            brArgs[1] = &_b1;
            brArgs[2] = &_b2;
            brArgs[3] = &_b3;
            brArgs[4] = &height;
            brArgs[5] = &width;
            brArgs[6] = &log2Width;
            LaunchKernel2D(rowsBitRevKernel, gridBrX, gridBrY, (uint)DefaultBlockSize, 1, brArgs);
        }

        int inverseFlag = inverse ? 1 : 0;
        for (int stride = 2; stride <= width; stride *= 2)
        {
            int numButterflies = width / 2;
            uint gridX = (uint)((numButterflies + DefaultBlockSize - 1) / DefaultBlockSize);
            uint gridY = (uint)height;
                {
                IntPtr _p0 = brScratch2DReal.Handle;
                IntPtr _p1 = brScratch2DImag.Handle;
#pragma warning disable CA2014
                void** args = stackalloc void*[6];
#pragma warning restore CA2014
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &height;
                args[3] = &width;
                args[4] = &stride;
                args[5] = &inverseFlag;

                LaunchKernel2D(rowsButterflyKernel, gridX, gridY, (uint)DefaultBlockSize, 1, args);
                }
        }

        // Column-wise bit reversal then column butterflies (same missing-bit-reversal fix as the rows).
        {
            uint gridBrX = (uint)((height + DefaultBlockSize - 1) / DefaultBlockSize);
            uint gridBrY = (uint)width;
            IntPtr _b0 = brScratch2DReal.Handle;
            IntPtr _b1 = brScratch2DImag.Handle;
            IntPtr _b2 = outputReal.Handle;
            IntPtr _b3 = outputImag.Handle;
#pragma warning disable CA2014
            void** brArgs = stackalloc void*[7];
#pragma warning restore CA2014
            brArgs[0] = &_b0;
            brArgs[1] = &_b1;
            brArgs[2] = &_b2;
            brArgs[3] = &_b3;
            brArgs[4] = &height;
            brArgs[5] = &width;
            brArgs[6] = &log2Height;
            LaunchKernel2D(colsBitRevKernel, gridBrX, gridBrY, (uint)DefaultBlockSize, 1, brArgs);
        }

        for (int stride = 2; stride <= height; stride *= 2)
        {
            int numButterflies = height / 2;
            uint gridX = (uint)((numButterflies + DefaultBlockSize - 1) / DefaultBlockSize);
            uint gridY = (uint)width;

                {
                IntPtr _p0 = outputReal.Handle;
                IntPtr _p1 = outputImag.Handle;
#pragma warning disable CA2014
                void** args = stackalloc void*[6];
#pragma warning restore CA2014
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &height;
                args[3] = &width;
                args[4] = &stride;
                args[5] = &inverseFlag;


                LaunchKernel2D(colsButterflyKernel, gridX, gridY, (uint)DefaultBlockSize, 1, args);
                }
        }

        // Scale by 1/(height*width) for inverse 2D FFT.
        if (inverse)
        {
            uint gridSize = (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize);
                {
                IntPtr _p0 = outputReal.Handle;
                IntPtr _p1 = outputImag.Handle;
                float invScale = 1.0f / total;   // 2D transform length = height*width
                void** args = stackalloc void*[4];
                args[0] = &_p0;
                args[1] = &_p1;
                args[2] = &total;
                args[3] = &invScale;


                LaunchKernel(scaleKernel, gridSize, (uint)DefaultBlockSize, args);
                }
        }

        Synchronize();
    }

    /// <summary>
    /// Applies a window function element-wise.
    /// </summary>
    /// <inheritdoc/>
    /// <inheritdoc/>
    public void BatchedFFT2D(IGpuBuffer inputReal, IGpuBuffer inputImag,
        IGpuBuffer outputReal, IGpuBuffer outputImag,
        int batch, int height, int width, bool inverse)
    {
        if (batch <= 0 || height <= 0 || width <= 0) return;
        int sliceSize = height * width;

        if (batch == 1)
        {
            FFT2D(inputReal, inputImag, outputReal, outputImag, height, width, inverse);
            return;
        }

        // Temp slice buffers reused across all slices — fully GPU-resident
        var tempInR = AllocateBuffer(sliceSize);
        var tempInI = AllocateBuffer(sliceSize);
        var tempOutR = AllocateBuffer(sliceSize);
        var tempOutI = AllocateBuffer(sliceSize);
        try
        {
            for (int b = 0; b < batch; b++)
            {
                int off = b * sliceSize;
                Copy(inputReal, off, tempInR, 0, sliceSize);
                Copy(inputImag, off, tempInI, 0, sliceSize);
                FFT2D(tempInR, tempInI, tempOutR, tempOutI, height, width, inverse);
                Copy(tempOutR, 0, outputReal, off, sliceSize);
                Copy(tempOutI, 0, outputImag, off, sliceSize);
            }
        }
        finally
        {
            tempInR.Dispose(); tempInI.Dispose();
            tempOutR.Dispose(); tempOutI.Dispose();
        }
    }

    public unsafe void ApplyWindow(IGpuBuffer input, IGpuBuffer window, IGpuBuffer output, int n)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        if (!_kernelCache.TryGetValue("apply_window", out var kernel))
            throw new GpuCapabilityUnavailableException("apply_window kernel not found");

        uint gridSize = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = window.Handle;
            IntPtr _p2 = output.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &n;


            LaunchKernel(kernel, gridSize, (uint)DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <summary>
    /// Computes magnitude from complex numbers: magnitude = sqrt(real^2 + imag^2).
    /// </summary>
    public unsafe void ComplexMagnitude(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer magnitude, int n)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        if (!_kernelCache.TryGetValue("complex_magnitude", out var kernel))
            throw new GpuCapabilityUnavailableException("complex_magnitude kernel not found");

        uint gridSize = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);

            {
            IntPtr _p0 = real.Handle;
            IntPtr _p1 = imag.Handle;
            IntPtr _p2 = magnitude.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &n;


            LaunchKernel(kernel, gridSize, (uint)DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <summary>
    /// Computes phase from complex numbers: phase = atan2(imag, real).
    /// </summary>
    public unsafe void ComplexPhase(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer phase, int n)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        if (!_kernelCache.TryGetValue("complex_phase", out var kernel))
            throw new GpuCapabilityUnavailableException("complex_phase kernel not found");

        uint gridSize = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);

            {
            IntPtr _p0 = real.Handle;
            IntPtr _p1 = imag.Handle;
            IntPtr _p2 = phase.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &n;


            LaunchKernel(kernel, gridSize, (uint)DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <summary>
    /// Converts polar coordinates to complex: real = mag*cos(phase), imag = mag*sin(phase).
    /// </summary>
    public unsafe void PolarToComplex(IGpuBuffer magnitude, IGpuBuffer phase, IGpuBuffer real, IGpuBuffer imag, int n)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        if (!_kernelCache.TryGetValue("polar_to_complex", out var kernel))
            throw new GpuCapabilityUnavailableException("polar_to_complex kernel not found");

        uint gridSize = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);

            {
            IntPtr _p0 = magnitude.Handle;
            IntPtr _p1 = phase.Handle;
            IntPtr _p2 = real.Handle;
            IntPtr _p3 = imag.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &n;


            LaunchKernel(kernel, gridSize, (uint)DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <summary>
    /// Applies Mel filterbank to power spectrum.
    /// </summary>
    public unsafe void ApplyMelFilterbank(IGpuBuffer powerSpec, IGpuBuffer filterbank, IGpuBuffer melSpec, int numFrames, int numFreqs, int nMels)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        if (!_kernelCache.TryGetValue("apply_mel_filterbank", out var kernel))
            throw new GpuCapabilityUnavailableException("apply_mel_filterbank kernel not found");

        uint gridX = (uint)numFrames;
        uint gridY = (uint)((nMels + DefaultBlockSize - 1) / DefaultBlockSize);

            {
            IntPtr _p0 = powerSpec.Handle;
            IntPtr _p1 = filterbank.Handle;
            IntPtr _p2 = melSpec.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &numFrames;
            args[4] = &numFreqs;
            args[5] = &nMels;


            // The kernel indexes mels as blockIdx.y * blockDim.x + threadIdx.x: the block is DefaultBlockSize wide in x.
            // It was launched (1, DefaultBlockSize), so each block computed one mel band and the rest stayed unwritten.
            LaunchKernel2D(kernel, gridX, gridY, (uint)DefaultBlockSize, 1, args);
            Synchronize();
            }
    }

    /// <summary>
    /// Converts power spectrum to decibels.
    /// </summary>
    public unsafe void PowerToDb(IGpuBuffer power, IGpuBuffer db, int n, float refValue, float minDb)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        if (!_kernelCache.TryGetValue("power_to_db", out var kernel))
            throw new GpuCapabilityUnavailableException("power_to_db kernel not found");

        uint gridSize = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);

            {
            IntPtr _p0 = power.Handle;
            IntPtr _p1 = db.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &n;
            args[3] = &refValue;
            args[4] = &minDb;


            LaunchKernel(kernel, gridSize, (uint)DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <summary>
    /// Converts decibels to power spectrum.
    /// </summary>
    public unsafe void DbToPower(IGpuBuffer db, IGpuBuffer power, int n, float refValue)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend not available");

        if (!_kernelCache.TryGetValue("db_to_power", out var kernel))
            throw new GpuCapabilityUnavailableException("db_to_power kernel not found");

        uint gridSize = (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize);

            {
            IntPtr _p0 = db.Handle;
            IntPtr _p1 = power.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &n;
            args[3] = &refValue;


            LaunchKernel(kernel, gridSize, (uint)DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <summary>
    /// Helper method to copy GPU buffer contents.
    /// </summary>
    private void HipCopyBuffer(IGpuBuffer source, IGpuBuffer destination, int count)
    {
        var size = (UIntPtr)((ulong)count * sizeof(float));
        var result = HipNativeBindings.hipMemcpy(
            destination.Handle,
            source.Handle,
            size,
            HipMemcpyKind.DeviceToDevice);
        HipNativeBindings.CheckError(result, "hipMemcpy D2D");
        GpuLaunchProbe.OnLaunch();   // a device-to-device copy is GPU work
    }

    /// <summary>
    /// Helper method to zero GPU buffer contents.
    /// </summary>
    private void HipZeroBuffer(IGpuBuffer buffer, int count)
    {
        var size = (UIntPtr)((ulong)count * sizeof(float));
        var result = HipNativeBindings.hipMemset(buffer.Handle, 0, size);
        HipNativeBindings.CheckError(result, "hipMemset");
        GpuLaunchProbe.OnLaunch();   // a device-side memset is GPU work
    }

    #endregion

    #region IAsyncGpuBackend Methods

    /// <inheritdoc/>
    public IGpuStream CreateStream(GpuStreamType streamType)
    {
        HipGpuBuffer.SecondaryStreamsInUse = true;
        return new HipStream(this, streamType);
    }

    /// <inheritdoc/>
    public IGpuStream CreateStream(GpuStreamType streamType, int priority)
    {
        HipGpuBuffer.SecondaryStreamsInUse = true;
        return new HipStream(this, streamType, priority);
    }

    /// <inheritdoc/>
    public IGpuEvent CreateEvent()
    {
        return new HipEvent(this, null, true);
    }

    /// <inheritdoc/>
    public IGpuEvent CreateEvent(bool enableTiming)
    {
        return new HipEvent(this, null, enableTiming);
    }

    /// <inheritdoc/>
    public void RecordEvent(IGpuEvent gpuEvent, IGpuStream stream)
    {
        if (gpuEvent is not HipEvent hipEvent)
        {
            throw new ArgumentException("Event must be a HipEvent", nameof(gpuEvent));
        }

        if (stream is not HipStream)
        {
            throw new ArgumentException("Stream must be a HipStream", nameof(stream));
        }

        hipEvent.Record(stream);
    }

    /// <inheritdoc/>
    public void StreamWaitEvent(IGpuStream stream, IGpuEvent gpuEvent)
    {
        if (stream is not HipStream hipStream)
        {
            throw new ArgumentException("Stream must be a HipStream", nameof(stream));
        }

        hipStream.WaitEvent(gpuEvent);
    }

    /// <inheritdoc/>
    public GpuSyncPoint CreateSyncPoint(IGpuStream stream)
    {
        if (stream is not HipStream hipStream)
        {
            throw new ArgumentException("Stream must be a HipStream", nameof(stream));
        }

        return new HipSyncPoint(this, hipStream);
    }

    /// <inheritdoc/>
    public GpuSyncPoint CreateSyncPoint()
    {
        return CreateSyncPoint(DefaultStream);
    }

    /// <inheritdoc/>
    public unsafe void UploadBufferAsync([ReadOnlyOperand] float[] data, IGpuBuffer buffer, IGpuStream stream)
    {
        int byteSize = data.Length * sizeof(float);
        var pinnedPtr = _pinnedPool.Rent(byteSize);
        try
        {
            // Copy managed data to pinned host memory
            fixed (float* src = data)
            {
                Buffer.MemoryCopy(src, (void*)pinnedPtr, byteSize, byteSize);
            }

            var result = HipNativeBindings.hipMemcpyAsync(
                buffer.Handle,
                pinnedPtr,
                (UIntPtr)byteSize,
                HipMemcpyKind.HostToDevice,
                stream.Handle);
            HipNativeBindings.CheckError(result, "hipMemcpyAsync H2D");

            // Synchronize to safely return the pinned buffer
            var syncResult = HipNativeBindings.hipStreamSynchronize(stream.Handle);
            HipNativeBindings.CheckError(syncResult, "hipStreamSynchronize(pinned upload)");
        }
        finally
        {
            _pinnedPool.Return(pinnedPtr, byteSize);
        }
    }

    /// <inheritdoc/>
    public unsafe void UploadBufferAsync(ReadOnlySpan<float> data, IGpuBuffer buffer, IGpuStream stream)
    {
        int byteSize = data.Length * sizeof(float);
        var pinnedPtr = _pinnedPool.Rent(byteSize);
        try
        {
            fixed (float* src = data)
            {
                Buffer.MemoryCopy(src, (void*)pinnedPtr, byteSize, byteSize);
            }

            var result = HipNativeBindings.hipMemcpyAsync(
                buffer.Handle,
                pinnedPtr,
                (UIntPtr)byteSize,
                HipMemcpyKind.HostToDevice,
                stream.Handle);
            HipNativeBindings.CheckError(result, "hipMemcpyAsync H2D");

            var syncResult = HipNativeBindings.hipStreamSynchronize(stream.Handle);
            HipNativeBindings.CheckError(syncResult, "hipStreamSynchronize(pinned upload)");
        }
        finally
        {
            _pinnedPool.Return(pinnedPtr, byteSize);
        }
    }

    /// <inheritdoc/>
    public unsafe void DownloadBufferAsync(IGpuBuffer buffer, float[] destination, IGpuStream stream)
    {
        int byteSize = destination.Length * sizeof(float);
        var pinnedPtr = _pinnedPool.Rent(byteSize);
        try
        {
            var result = HipNativeBindings.hipMemcpyAsync(
                pinnedPtr,
                buffer.Handle,
                (UIntPtr)byteSize,
                HipMemcpyKind.DeviceToHost,
                stream.Handle);
            HipNativeBindings.CheckError(result, "hipMemcpyAsync D2H");

            // Must synchronize before copying out of pinned buffer
            var syncResult = HipNativeBindings.hipStreamSynchronize(stream.Handle);
            HipNativeBindings.CheckError(syncResult, "hipStreamSynchronize(pinned download)");

            fixed (float* dst = destination)
            {
                Buffer.MemoryCopy((void*)pinnedPtr, dst, byteSize, byteSize);
            }
        }
        finally
        {
            _pinnedPool.Return(pinnedPtr, byteSize);
        }
    }

    /// <inheritdoc/>
    public IGpuBuffer AllocateBufferAsync(float[] data, IGpuStream stream)
    {
        var buffer = AllocateBuffer(data.Length);
        UploadBufferAsync(data, buffer, stream);
        return buffer;
    }

    /// <inheritdoc/>
    public void CopyBufferAsync(IGpuBuffer source, IGpuBuffer destination, int size, IGpuStream stream)
    {
        var byteSize = (UIntPtr)((ulong)size * sizeof(float));
        var result = HipNativeBindings.hipMemcpyAsync(
            destination.Handle,
            source.Handle,
            byteSize,
            HipMemcpyKind.DeviceToDevice,
            stream.Handle);
        HipNativeBindings.CheckError(result, "hipMemcpyAsync D2D");
        GpuLaunchProbe.OnLaunch();   // a device-to-device copy is GPU work
    }

    /// <inheritdoc/>
    public void GemmAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K,
        float alpha, float beta, IGpuStream stream)
    {
        GemmOnStream(A, B, C, M, N, K, alpha, beta, stream.Handle, synchronize: false);
    }

    /// <inheritdoc/>
    public void FusedGemmBiasActivationAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, IGpuBuffer output,
        int M, int N, int K, FusedActivationType activation, IGpuStream stream)
    {
        if (activation == FusedActivationType.Softmax)
        {
            FusedGemmBiasRowSoftmax(A, B, bias, output, M, N, K, stream);
            return;
        }

        // Map activation type to appropriate kernel
        string kernelName = activation switch
        {
            FusedActivationType.ReLU => "gemm_bias_relu",
            FusedActivationType.Sigmoid => "gemm_bias_sigmoid",
            FusedActivationType.Tanh => "gemm_bias_tanh",
            FusedActivationType.None => "gemm_bias",
            _ => throw new NotSupportedException($"Activation type {activation} not supported for fused GEMM")
        };

        ExecuteFusedGemmOnStream(kernelName, A, B, bias, output, M, N, K, stream.Handle, synchronize: false);
    }

    /// <summary>
    /// GEMM + bias followed by a softmax over each of the <paramref name="M"/> rows of length <paramref name="N"/>.
    /// A softmax reads its whole row, so it has no per-element GEMM epilogue: the affine part is the plain
    /// <c>gemm_bias</c> launch on the caller's <paramref name="stream"/>, into scratch logits. The row softmax kernel
    /// runs on the backend stream, so the caller's stream is drained before it and the backend stream after it; the
    /// result is complete in <paramref name="output"/> on return.
    /// </summary>
    private void FusedGemmBiasRowSoftmax(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, IGpuBuffer output,
        int M, int N, int K, IGpuStream stream)
    {
        using var logits = AllocateBuffer(M * N);
        FusedGemmBiasActivationAsync(A, B, bias, logits, M, N, K, FusedActivationType.None, stream);
        SynchronizeStream(stream);
        Softmax(logits, output, M, N);
        Synchronize();
    }

    /// <summary>
    /// Executes GEMM on a specific stream with optional synchronization.
    /// </summary>
    private unsafe void GemmOnStream(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K,
        float alpha, float beta, IntPtr stream, bool synchronize)
    {
        var bufferA = (HipGpuBuffer)A;
        var bufferB = (HipGpuBuffer)B;
        var bufferC = (HipGpuBuffer)C;

        // CDNA: the tuned MFMA GEMM (shape tiers, fixed-order split-K, XCD swizzle; #1747 step D).
        if (TryTunedMfmaGemm(MatrixCoreGemmInput.Float32, A, B, C, M, N, K, alpha, beta, stream, synchronize))
            return;

        IntPtr kernel = SelectGemmKernel(M, N, K);
        if (kernel == IntPtr.Zero)
        {
            throw new InvalidOperationException("No suitable GEMM kernel available");
        }

        GemmKernelType kernelType = GetKernelType(kernel);

        int tileM, tileN, blockSize;
        switch (kernelType)
        {
            case GemmKernelType.Mfma:
                tileM = HipMfmaKernel.MfmaTile;
                tileN = HipMfmaKernel.MfmaTile;
                blockSize = 256;
                break;
            case GemmKernelType.RdnaWave32:
                tileM = 32;
                tileN = 32;
                blockSize = 256;
                break;
            case GemmKernelType.Scalar:
            default:
                tileM = 16;
                tileN = 16;
                blockSize = 256;
                break;
        }

        uint gridDimX = (uint)((M + tileM - 1) / tileM);
        uint gridDimY = (uint)((N + tileN - 1) / tileN);

        // Launch with the argument pointers it fills. This used to pass a separate, never-filled IntPtr[8], so every
        // kernel argument was a null pointer and GemmAsync crashed the process with an access violation.
        IntPtr argA = bufferA.Handle, argB = bufferB.Handle, argC = bufferC.Handle;
        void** args = stackalloc void*[8];
        args[0] = &argA;
        args[1] = &argB;
        args[2] = &argC;
        args[3] = &M;
        args[4] = &N;
        args[5] = &K;
        args[6] = &alpha;
        args[7] = &beta;
        GpuLaunchProbe.OnLaunch();
        var result = HipNativeBindings.hipModuleLaunchKernel(
            kernel,
            gridDimX, gridDimY, 1,
            (uint)blockSize, 1, 1,
            0, stream,
            (IntPtr)args,
            IntPtr.Zero);
        HipNativeBindings.CheckError(result, "hipModuleLaunchKernel");

        if (synchronize)
        {
            var syncResult = HipNativeBindings.hipStreamSynchronize(stream);
            HipNativeBindings.CheckError(syncResult, "hipStreamSynchronize");
        }
    }

    /// <inheritdoc/>
    public void SynchronizeStream(IGpuStream stream)
    {
        if (stream is not HipStream)
        {
            throw new ArgumentException("Stream must be a HipStream", nameof(stream));
        }

        stream.Synchronize();
    }

    /// <inheritdoc/>
    public bool QueryStreamComplete(IGpuStream stream)
    {
        if (stream is not HipStream)
        {
            throw new ArgumentException("Stream must be a HipStream", nameof(stream));
        }

        return stream.Query();
    }

    /// <inheritdoc/>
    public bool QueryEventComplete(IGpuEvent gpuEvent)
    {
        if (gpuEvent is not HipEvent)
        {
            throw new ArgumentException("Event must be a HipEvent", nameof(gpuEvent));
        }

        return gpuEvent.Query();
    }

    /// <inheritdoc/>
    public float GetEventElapsedTime(IGpuEvent start, IGpuEvent end)
    {
        if (end is not HipEvent hipEnd)
        {
            throw new ArgumentException("Event must be a HipEvent", nameof(end));
        }

        return hipEnd.GetElapsedTime(start);
    }

    #endregion

    public void Synchronize()
    {
        if (_stream != IntPtr.Zero)
        {
            var result = HipNativeBindings.hipStreamSynchronize(_stream);
            // Don't throw on sync errors, just log
            if (result != HipError.Success)
            {
                System.Diagnostics.Debug.WriteLine($"hipStreamSynchronize warning: {result}");
            }
        }
    }

    public void Copy(IGpuBuffer source, int sourceOffset, IGpuBuffer destination, int destinationOffset, int length)
    {
        long width = GpuCopyLayout.CheckedElementBytes(source, sourceOffset, destination, destinationOffset, length, nameof(Copy));
        IntPtr srcPtr = (IntPtr)((long)source.Handle + sourceOffset * width);
        IntPtr dstPtr = (IntPtr)((long)destination.Handle + destinationOffset * width);
        var sizeBytes = (UIntPtr)((ulong)length * (ulong)width);
        // A range copied onto itself moves nothing.
        if (srcPtr == dstPtr) return;
        if (GpuCopyLayout.Overlaps((long)srcPtr, (long)dstPtr, length * width))
        {
            GpuCopyLayout.ThroughScratch(this, source, sourceOffset, destination, destinationOffset, length);
            return;
        }

        var result = HipNativeBindings.hipMemcpy(dstPtr, srcPtr, sizeBytes, HipMemcpyKind.DeviceToDevice);
        HipNativeBindings.CheckError(result, "hipMemcpy D2D (strided)");
        GpuLaunchProbe.OnLaunch();   // a device-to-device copy is GPU work
    }

    /// <inheritdoc/>
    public bool ArgMaxIndicesAreBitReinterpreted => false; // HIP kernel uses (float)cast

    public unsafe void ArgMaxAxis(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize)
    {
        if (TryLaunchArgExtremeRows(A, indices, outerSize, reduceSize, findMin: 0)) return;
        if (!_kernelCache.TryGetValue("argmax_axis", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: argmax_axis");

        IntPtr inputPtr = A.Handle;
        IntPtr indicesPtr = indices.Handle;
        void** args = stackalloc void*[4];
        args[0] = &inputPtr; args[1] = &indicesPtr; args[2] = &outerSize; args[3] = &reduceSize;
        uint grid = (uint)((outerSize + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(kernel, grid, DefaultBlockSize, args);
    }

    public unsafe void GenerateRandomUniform(IGpuBuffer output, int size, float min, float max, ulong seed)
    {
        if (!_kernelCache.TryGetValue("generate_random_uniform", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: generate_random_uniform");

        IntPtr outputPtr = output.Handle;
        void** args = stackalloc void*[5];
        args[0] = &outputPtr; args[1] = &size; args[2] = &min; args[3] = &max; args[4] = &seed;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(kernel, grid, DefaultBlockSize, args);
    }

    public unsafe void GenerateStatelessDropoutMask(
        IGpuBuffer output, int size, uint threshold, float scale, uint seed)
    {
        if (!_kernelCache.TryGetValue("stateless_dropout_mask", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: stateless_dropout_mask");

        IntPtr outputPtr = output.Handle;
        void** args = stackalloc void*[5];
        args[0] = &outputPtr;
        args[1] = &size;
        args[2] = &threshold;
        args[3] = &scale;
        args[4] = &seed;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(kernel, grid, DefaultBlockSize, args);
    }

    public unsafe void GenerateRandomNormal(IGpuBuffer output, int size, float mean, float stdDev, ulong seed)
    {
        if (!_kernelCache.TryGetValue("generate_random_normal", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: generate_random_normal");

        IntPtr outputPtr = output.Handle;
        void** args = stackalloc void*[5];
        args[0] = &outputPtr; args[1] = &size; args[2] = &mean; args[3] = &stdDev; args[4] = &seed;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(kernel, grid, DefaultBlockSize, args);
    }

    public void GenerateSecureRandomUniform(IGpuBuffer output, int size, float min, float max)
    {
        if (size <= 0) return;
        GenerateRandomUniform(output, size, min, max, GpuRandomSeed.Create());
    }

    public unsafe void RbfForward(IGpuBuffer input, IGpuBuffer centers, IGpuBuffer epsilons, IGpuBuffer output, int batchSize, int numCenters, int inputDim)
    {
        if (!_kernelCache.TryGetValue("rbf_forward", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: rbf_forward");

        IntPtr inputPtr = input.Handle, centersPtr = centers.Handle;
        IntPtr epsilonsPtr = epsilons.Handle, outputPtr = output.Handle;
        void** args = stackalloc void*[7];
        args[0] = &inputPtr; args[1] = &centersPtr; args[2] = &epsilonsPtr; args[3] = &outputPtr;
        args[4] = &batchSize; args[5] = &numCenters; args[6] = &inputDim;
        uint total = (uint)(batchSize * numCenters);
        LaunchKernel(kernel, (total + DefaultBlockSize - 1) / DefaultBlockSize, DefaultBlockSize, args);
    }

    public unsafe void StdpUpdate(IGpuBuffer weights, IGpuBuffer preTrace, IGpuBuffer postTrace, IGpuBuffer preSpike, IGpuBuffer postSpike,
        float ltpRate, float ltdRate, float homeostasisRate, float minWeight, float maxWeight, int numPre, int numPost)
    {
        if (!_kernelCache.TryGetValue("stdp_update", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: stdp_update");

        IntPtr wPtr = weights.Handle, preTPtr = preTrace.Handle, postTPtr = postTrace.Handle;
        IntPtr preSPtr = preSpike.Handle, postSPtr = postSpike.Handle;
        void** args = stackalloc void*[12];
        args[0] = &wPtr; args[1] = &preTPtr; args[2] = &postTPtr;
        args[3] = &preSPtr; args[4] = &postSPtr;
        args[5] = &ltpRate; args[6] = &ltdRate; args[7] = &homeostasisRate;
        args[8] = &minWeight; args[9] = &maxWeight;
        args[10] = &numPre; args[11] = &numPost;
        uint total = (uint)(numPre * numPost);
        LaunchKernel(kernel, (total + DefaultBlockSize - 1) / DefaultBlockSize, DefaultBlockSize, args);
    }

    public unsafe void UpdateTraces(IGpuBuffer traces, IGpuBuffer spikes, IGpuBuffer input, float decay, float threshold, int size)
    {
        if (!_kernelCache.TryGetValue("update_traces", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: update_traces");

        IntPtr tracesPtr = traces.Handle, spikesPtr = spikes.Handle, inputPtr = input.Handle;
        void** args = stackalloc void*[6];
        args[0] = &tracesPtr; args[1] = &spikesPtr; args[2] = &inputPtr;
        args[3] = &decay; args[4] = &threshold; args[5] = &size;
        uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
        LaunchKernel(kernel, grid, DefaultBlockSize, args);
    }

    #region Hyperbolic Geometry Operations

    public unsafe void PoincareProject(IGpuBuffer input, IGpuBuffer output, int batchSize, int dim, float curvature, float epsilon = 1e-5f)
    {
        if (!_kernelCache.TryGetValue("poincare_project", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: poincare_project");

        uint grid = (uint)((batchSize + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batchSize;
            args[3] = &dim;
            args[4] = &curvature;
            args[5] = &epsilon;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void MobiusAdd(IGpuBuffer x, IGpuBuffer y, IGpuBuffer output, int batchSize, int dim, float curvature)
    {
        if (!_kernelCache.TryGetValue("mobius_add", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: mobius_add");

        uint grid = (uint)((batchSize + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = x.Handle;
            IntPtr _p1 = y.Handle;
            IntPtr _p2 = output.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batchSize;
            args[4] = &dim;
            args[5] = &curvature;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void PoincareExpMap(IGpuBuffer basePoint, IGpuBuffer tangentVec, IGpuBuffer output, int batchSize, int dim, float curvature)
    {
        if (!_kernelCache.TryGetValue("poincare_exp_map", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: poincare_exp_map");

        uint grid = (uint)((batchSize + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = basePoint.Handle;
            IntPtr _p1 = tangentVec.Handle;
            IntPtr _p2 = output.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batchSize;
            args[4] = &dim;
            args[5] = &curvature;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void PoincareDistance(IGpuBuffer x, IGpuBuffer y, IGpuBuffer output, int batchSize, int dim, float curvature)
    {
        if (!_kernelCache.TryGetValue("poincare_distance", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: poincare_distance");

        uint grid = (uint)((batchSize + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = x.Handle;
            IntPtr _p1 = y.Handle;
            IntPtr _p2 = output.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batchSize;
            args[4] = &dim;
            args[5] = &curvature;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void HyperbolicLinearForward(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures, float curvature, float epsilon)
    {
        if (!_kernelCache.TryGetValue("hyperbolic_linear_euclidean_forward", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hyperbolic_linear_euclidean_forward");

        int totalThreads = batchSize * outputFeatures;
        uint grid = (uint)((totalThreads + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = weights.Handle;
            IntPtr _p2 = biases.Handle;
            IntPtr _p3 = output.Handle;
            void** args = stackalloc void*[9];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &batchSize;
            args[5] = &inputFeatures;
            args[6] = &outputFeatures;
            args[7] = &curvature;
            args[8] = &epsilon;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
        PoincareProject(output, output, batchSize, outputFeatures, curvature, epsilon);
    }

    /// <inheritdoc/>
    public unsafe void HyperbolicLinearBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradInput,
        int batchSize, int inputFeatures, int outputFeatures, float curvature)
    {
        if (!_kernelCache.TryGetValue("hyperbolic_linear_backward_input", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hyperbolic_linear_backward_input");

        int totalThreads = batchSize * inputFeatures;
        uint grid = (uint)((totalThreads + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = weights.Handle;
            IntPtr _p3 = gradInput.Handle;
            void** args = stackalloc void*[8];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &batchSize;
            args[5] = &inputFeatures;
            args[6] = &outputFeatures;
            args[7] = &curvature;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void HyperbolicLinearBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
        int batchSize, int inputFeatures, int outputFeatures, float curvature)
    {
        if (!_kernelCache.TryGetValue("hyperbolic_linear_backward_weights", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hyperbolic_linear_backward_weights");

        int totalThreads = outputFeatures * inputFeatures;
        uint grid = (uint)((totalThreads + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradWeights.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batchSize;
            args[4] = &inputFeatures;
            args[5] = &outputFeatures;
            args[6] = &curvature;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void HyperbolicLinearBackwardBiases(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradBiases,
        int batchSize, int inputFeatures, int outputFeatures, float curvature)
    {
        if (!_kernelCache.TryGetValue("hyperbolic_linear_backward_biases", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: hyperbolic_linear_backward_biases");

        // Bias gradients: one per output feature (not outputFeatures * inputFeatures)
        int totalThreads = outputFeatures;
        uint grid = (uint)((totalThreads + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradBiases.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batchSize;
            args[4] = &inputFeatures;
            args[5] = &outputFeatures;
            args[6] = &curvature;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    #endregion

    #region Octonion Algebra Operations

    public unsafe void OctonionMultiply(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int count)
    {
        if (!_kernelCache.TryGetValue("octonion_multiply", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: octonion_multiply");

        uint grid = (uint)((count + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = a.Handle;
            IntPtr _p1 = b.Handle;
            IntPtr _p2 = output.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &count;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void OctonionAdd(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int count)
    {
        if (!_kernelCache.TryGetValue("octonion_add", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: octonion_add");

        int totalElements = count * 8;
        uint grid = (uint)((totalElements + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = a.Handle;
            IntPtr _p1 = b.Handle;
            IntPtr _p2 = output.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &count;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void OctonionLinearForward(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures)
    {
        if (!_kernelCache.TryGetValue("octonion_linear_forward", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: octonion_linear_forward");

        int totalThreads = batchSize * outputFeatures;
        uint grid = (uint)((totalThreads + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = weights.Handle;
            IntPtr _p2 = biases.Handle;
            IntPtr _p3 = output.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &batchSize;
            args[5] = &inputFeatures;
            args[6] = &outputFeatures;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void OctonionLinearBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradInput,
        int batchSize, int inputFeatures, int outputFeatures)
    {
        if (!_kernelCache.TryGetValue("octonion_linear_backward_input", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: octonion_linear_backward_input");

        int totalThreads = batchSize * inputFeatures;
        uint grid = (uint)((totalThreads + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = weights.Handle;
            IntPtr _p3 = gradInput.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &batchSize;
            args[5] = &inputFeatures;
            args[6] = &outputFeatures;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void OctonionLinearBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
        int batchSize, int inputFeatures, int outputFeatures)
    {
        if (!_kernelCache.TryGetValue("octonion_linear_backward_weights", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: octonion_linear_backward_weights");

        int totalThreads = outputFeatures * inputFeatures;
        uint grid = (uint)((totalThreads + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = input.Handle;
            IntPtr _p2 = gradWeights.Handle;
            void** args = stackalloc void*[6];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batchSize;
            args[4] = &inputFeatures;
            args[5] = &outputFeatures;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void OctonionLinearBackwardBiases(IGpuBuffer gradOutput, IGpuBuffer gradBiases,
        int batchSize, int outputFeatures)
    {
        if (!_kernelCache.TryGetValue("octonion_linear_backward_biases", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: octonion_linear_backward_biases");

        uint grid = (uint)((outputFeatures + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = gradBiases.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batchSize;
            args[3] = &outputFeatures;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    #endregion

    #region Fused Kernel Operations

    public void HyperbolicLinearForwardFused(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures, float curvature, float epsilon)
        => HyperbolicLinearForward(input, weights, biases, output, batchSize, inputFeatures, outputFeatures, curvature, epsilon);

    public unsafe void OctonionLinearForwardFusedReLU(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
        int batchSize, int inputFeatures, int outputFeatures)
    {
        if (!_kernelCache.TryGetValue("octonion_linear_forward_fused_relu", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: octonion_linear_forward_fused_relu");

        int totalOutputs = batchSize * outputFeatures;
        uint grid = (uint)((totalOutputs + DefaultBlockSize - 1) / DefaultBlockSize);
        {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = weights.Handle;
            IntPtr _p2 = biases.Handle;
            IntPtr _p3 = output.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &batchSize;
            args[5] = &inputFeatures;
            args[6] = &outputFeatures;
            LaunchKernel(kernel, grid, (uint)DefaultBlockSize, args);
        }
    }

    #endregion

    #region Complex Tensor Operations

    public unsafe void ComplexMultiply(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int numPairs)
    {
        if (numPairs <= 0) return;
        if (numPairs * 2 > a.Size || numPairs * 2 > b.Size || numPairs * 2 > output.Size)
            throw new ArgumentException($"numPairs ({numPairs}) requires {numPairs * 2} elements but buffer sizes are a={a.Size}, b={b.Size}, out={output.Size}.");
        if (!_kernelCache.TryGetValue("complex_multiply", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: complex_multiply");
        uint grid = (uint)((numPairs + DefaultBlockSize - 1) / DefaultBlockSize);
        {
            IntPtr _p0 = a.Handle, _p1 = b.Handle, _p2 = output.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &numPairs;
            LaunchKernel(kernel, grid, (uint)DefaultBlockSize, args);
        }
    }

    public unsafe void ComplexConjugate(IGpuBuffer input, IGpuBuffer output, int numPairs)
    {
        if (numPairs <= 0) return;
        if (numPairs * 2 > input.Size || numPairs * 2 > output.Size)
            throw new ArgumentException($"numPairs ({numPairs}) requires {numPairs * 2} elements but buffer sizes are in={input.Size}, out={output.Size}.");
        if (!_kernelCache.TryGetValue("complex_conjugate", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: complex_conjugate");
        uint grid = (uint)((numPairs + DefaultBlockSize - 1) / DefaultBlockSize);
        {
            IntPtr _p0 = input.Handle, _p1 = output.Handle;
            void** args = stackalloc void*[3];
            args[0] = &_p0; args[1] = &_p1; args[2] = &numPairs;
            LaunchKernel(kernel, grid, (uint)DefaultBlockSize, args);
        }
    }

    public unsafe void ComplexMagnitude(IGpuBuffer input, IGpuBuffer output, int numPairs)
    {
        if (numPairs <= 0) return;
        if (numPairs * 2 > input.Size)
            throw new ArgumentException($"numPairs ({numPairs}) requires {numPairs * 2} elements but input buffer has {input.Size}.");
        if (numPairs > output.Size)
            throw new ArgumentException($"numPairs ({numPairs}) exceeds output buffer size ({output.Size}).");
        if (!_kernelCache.TryGetValue("complex_magnitude_interleaved", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: complex_magnitude_interleaved");
        uint grid = (uint)((numPairs + DefaultBlockSize - 1) / DefaultBlockSize);
        {
            IntPtr _p0 = input.Handle, _p1 = output.Handle;
            void** args = stackalloc void*[3];
            args[0] = &_p0; args[1] = &_p1; args[2] = &numPairs;
            LaunchKernel(kernel, grid, (uint)DefaultBlockSize, args);
        }
    }

    #endregion

    #region Quantum Computing Operations

    public unsafe void QuantumMeasurement(IGpuBuffer realPart, IGpuBuffer imagPart, IGpuBuffer probabilities, int batchSize, int stateSize)
    {
        if (!_kernelCache.TryGetValue("quantum_measurement", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: quantum_measurement");

        int totalElements = batchSize * stateSize;
        uint grid = (uint)((totalElements + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = realPart.Handle;
            IntPtr _p1 = imagPart.Handle;
            IntPtr _p2 = probabilities.Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &batchSize;
            args[4] = &stateSize;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void NormalizeProbabilities(IGpuBuffer probabilities, int batchSize, int stateSize)
    {
        if (!_kernelCache.TryGetValue("normalize_probabilities", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: normalize_probabilities");

        uint sharedMemSize = (uint)(DefaultBlockSize * sizeof(float));
            {
            IntPtr _p0 = probabilities.Handle;
            void** args = stackalloc void*[3];
            args[0] = &_p0;
            args[1] = &batchSize;
            args[2] = &stateSize;


            LaunchKernel(kernel, (uint)batchSize, DefaultBlockSize, args, sharedMemSize);
            Synchronize();
            }
    }

    public unsafe void ComplexMatVec(IGpuBuffer matReal, IGpuBuffer matImag, IGpuBuffer vecReal, IGpuBuffer vecImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int batchSize, int dim)
    {
        if (!_kernelCache.TryGetValue("complex_matvec", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: complex_matvec");

        int totalElements = batchSize * dim;
        uint grid = (uint)((totalElements + DefaultBlockSize - 1) / DefaultBlockSize);
            {
            IntPtr _p0 = matReal.Handle;
            IntPtr _p1 = matImag.Handle;
            IntPtr _p2 = vecReal.Handle;
            IntPtr _p3 = vecImag.Handle;
            IntPtr _p4 = outReal.Handle;
            IntPtr _p5 = outImag.Handle;
            void** args = stackalloc void*[8];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &batchSize;
            args[7] = &dim;


            LaunchKernel(kernel, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void QuantumRotation(IGpuBuffer stateReal, IGpuBuffer stateImag, IGpuBuffer outReal, IGpuBuffer outImag,
        IGpuBuffer angles, int numQubits, int batchSize)
    {
        if (!_kernelCache.TryGetValue("quantum_rotation", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: quantum_rotation");

            {
            IntPtr _p0 = stateReal.Handle;
            IntPtr _p1 = stateImag.Handle;
            IntPtr _p2 = outReal.Handle;
            IntPtr _p3 = outImag.Handle;
            IntPtr _p4 = angles.Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &numQubits;
            args[6] = &batchSize;


            LaunchKernel(kernel, (uint)batchSize, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void MeasurementForward(IGpuBuffer input, IGpuBuffer output, int batchSize, int stateSize)
    {
        if (!_kernelCache.TryGetValue("measurement_forward", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: measurement_forward");

        uint sharedMemSize = (uint)(DefaultBlockSize * sizeof(float));
            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[4];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &batchSize;
            args[3] = &stateSize;


            LaunchKernel(kernel, (uint)batchSize, DefaultBlockSize, args, sharedMemSize);
            Synchronize();
            }
    }

    #endregion

    #region RNN (LSTM/GRU) Sequence Operations

    public unsafe void LstmForwardSequence(
        IGpuBuffer input, IGpuBuffer hInit, IGpuBuffer cInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer biasIh, IGpuBuffer biasHh,
        IGpuBuffer output, IGpuBuffer hFinal, IGpuBuffer cFinal,
        IGpuBuffer allH, IGpuBuffer allC, IGpuBuffer cacheGates,
        int seqLen, int batch, int inputSize, int hiddenSize)
    {
        if (!_kernelCache.TryGetValue("lstm_forward_sequence", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: lstm_forward_sequence");

        // Validate hiddenSize fits in a block for correct synchronization
        if (hiddenSize > MaxRnnBlockSize)
        {
            throw new InvalidOperationException(
                $"LSTM forward sequence hiddenSize ({hiddenSize}) exceeds max block size ({MaxRnnBlockSize}). " +
                "The kernel requires all hidden units of a batch to fit within a single block for " +
                "correct synchronization. Use smaller hiddenSize or use cell-level LSTM operations.");
        }

        // Grid = one block per batch sample, block = hiddenSize threads per batch
        // This ensures __syncthreads() correctly synchronizes all threads for the same batch
        uint grid = (uint)batch;

        // Kernel signature: input, h_init, c_init, Wi, Wh, biasIh, biasHh, output, h_states, c_states, gates, batch, timeSteps, inputSize, hiddenSize
            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = hInit.Handle;
            IntPtr _p2 = cInit.Handle;
            IntPtr _p3 = weightsIh.Handle;
            IntPtr _p4 = weightsHh.Handle;
            IntPtr _p5 = biasIh.Handle;
            IntPtr _p6 = biasHh.Handle;
            IntPtr _p7 = output.Handle;
            IntPtr _p8 = allH.Handle;
            IntPtr _p9 = allC.Handle;
            IntPtr _p10 = cacheGates.Handle;
            void** args = stackalloc void*[15];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &_p6;
            args[7] = &_p7;
            args[8] = &_p8;
            args[9] = &_p9;
            args[10] = &_p10;
            args[11] = &batch;
            args[12] = &seqLen;
            args[13] = &inputSize;
            args[14] = &hiddenSize;


            LaunchKernel(kernel, grid, (uint)hiddenSize, args);
            Synchronize();

            // Copy the last timestep from allH and allC into hFinal and cFinal
            // allH layout: [(seqLen + 1) * batch * hiddenSize] where index 0 is hInit
            // So final hidden state is at index seqLen (last timestep output)
            // The kernel stores step t at h_states[t] (t = 0..seqLen-1), as CUDA's does: the final state is step
            // seqLen - 1.
            int finalStateOffset = (seqLen - 1) * batch * hiddenSize;
            int stateSize = batch * hiddenSize;
            var byteSize = (UIntPtr)((ulong)stateSize * sizeof(float));

            // Device-to-device copy from allH[seqLen] to hFinal
            IntPtr srcH = IntPtr.Add(allH.Handle, finalStateOffset * sizeof(float));
            var resultH = HipNativeBindings.hipMemcpy(
                hFinal.Handle,
                srcH,
                byteSize,
                HipMemcpyKind.DeviceToDevice);
            HipNativeBindings.CheckError(resultH, "hipMemcpy D2D (hFinal from allH)");
            GpuLaunchProbe.OnLaunch();   // a device-to-device copy is GPU work

            // Device-to-device copy from allC[seqLen] to cFinal
            IntPtr srcC = IntPtr.Add(allC.Handle, finalStateOffset * sizeof(float));
            var resultC = HipNativeBindings.hipMemcpy(
                cFinal.Handle,
                srcC,
                byteSize,
                HipMemcpyKind.DeviceToDevice);
            HipNativeBindings.CheckError(resultC, "hipMemcpy D2D (cFinal from allC)");
            GpuLaunchProbe.OnLaunch();   // a device-to-device copy is GPU work
            }
    }

    public unsafe void LstmBackwardSequence(
        IGpuBuffer gradOutput, IGpuBuffer allH, IGpuBuffer allC, IGpuBuffer cacheGates,
        IGpuBuffer hInit, IGpuBuffer cInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer input,
        IGpuBuffer gradInput, IGpuBuffer gradHInit, IGpuBuffer gradCInit,
        IGpuBuffer gradWeightsIh, IGpuBuffer gradWeightsHh, IGpuBuffer gradBiasIh, IGpuBuffer gradBiasHh,
        int seqLen, int batch, int inputSize, int hiddenSize)
    {
        if (!_kernelCache.TryGetValue("lstm_backward_sequence", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: lstm_backward_sequence");

        // Validate hiddenSize fits in a block for correct synchronization
        if (hiddenSize > MaxRnnBlockSize)
        {
            throw new InvalidOperationException(
                $"LSTM backward sequence hiddenSize ({hiddenSize}) exceeds max block size ({MaxRnnBlockSize}). " +
                "The kernel requires all hidden units of a batch to fit within a single block for " +
                "correct synchronization. Use smaller hiddenSize or use cell-level LSTM operations.");
        }

        // Grid = one block per batch sample, block = hiddenSize threads per batch
        // This ensures __syncthreads() correctly synchronizes all threads for the same batch
        uint grid = (uint)batch;

        // Kernel signature: gradOutput, h_states, c_states, gates, c_init, h_init, input, Wi, Wh,
        //                   gradInput, dWi, dWh, dBiasIh, dBiasHh, dH_init, dC_init, batch, timeSteps, inputSize, hiddenSize
            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = allH.Handle;
            IntPtr _p2 = allC.Handle;
            IntPtr _p3 = cacheGates.Handle;
            IntPtr _p4 = cInit.Handle;
            IntPtr _p5 = hInit.Handle;
            IntPtr _p6 = input.Handle;
            IntPtr _p7 = weightsIh.Handle;
            IntPtr _p8 = weightsHh.Handle;
            IntPtr _p9 = gradInput.Handle;
            IntPtr _p10 = gradWeightsIh.Handle;
            IntPtr _p11 = gradWeightsHh.Handle;
            IntPtr _p12 = gradBiasIh.Handle;
            IntPtr _p13 = gradBiasHh.Handle;
            IntPtr _p14 = gradHInit.Handle;
            IntPtr _p15 = gradCInit.Handle;
            void** args = stackalloc void*[20];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &_p6;
            args[7] = &_p7;
            args[8] = &_p8;
            args[9] = &_p9;
            args[10] = &_p10;
            args[11] = &_p11;
            args[12] = &_p12;
            args[13] = &_p13;
            args[14] = &_p14;
            args[15] = &_p15;
            args[16] = &batch;
            args[17] = &seqLen;
            args[18] = &inputSize;
            args[19] = &hiddenSize;


            LaunchKernel(kernel, grid, (uint)hiddenSize, args);
            Synchronize();
            }
    }

    public unsafe void GruForwardSequence(
        IGpuBuffer input, IGpuBuffer hInit,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer biasIh, IGpuBuffer biasHh,
        IGpuBuffer output, IGpuBuffer hFinal, IGpuBuffer allH, IGpuBuffer cacheGates,
        int seqLen, int batch, int inputSize, int hiddenSize)
    {
        if (!_kernelCache.TryGetValue("gru_forward_sequence", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: gru_forward_sequence");

        // The forward kernel uses __syncthreads() which only synchronizes within a block.
        // If hiddenSize > MaxRnnBlockSize, threads within a batch would span multiple blocks,
        // causing a race condition when reading reset gates computed by other threads.
        // Enforce one-block-per-batch constraint for correctness.
        if (hiddenSize > MaxRnnBlockSize)
        {
            throw new InvalidOperationException(
                $"GRU forward sequence hiddenSize ({hiddenSize}) exceeds max block size ({MaxRnnBlockSize}). " +
                "The kernel requires all hidden units of a batch to fit within a single block for " +
                "correct synchronization. Use smaller hiddenSize or use cell-level GRU operations.");
        }

        // Grid = one block per batch sample, block = hiddenSize threads per batch
        // This ensures __syncthreads() correctly synchronizes all threads for the same batch
        uint grid = (uint)batch;

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = hInit.Handle;
            IntPtr _p2 = weightsIh.Handle;
            IntPtr _p3 = weightsHh.Handle;
            IntPtr _p4 = biasIh.Handle;
            IntPtr _p5 = biasHh.Handle;
            IntPtr _p6 = output.Handle;
            IntPtr _p7 = hFinal.Handle;
            IntPtr _p8 = allH.Handle;
            IntPtr _p9 = cacheGates.Handle;
            void** args = stackalloc void*[14];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &_p6;
            args[7] = &_p7;
            args[8] = &_p8;
            args[9] = &_p9;
            args[10] = &seqLen;
            args[11] = &batch;
            args[12] = &inputSize;
            args[13] = &hiddenSize;


            LaunchKernel(kernel, grid, (uint)hiddenSize, args);
            Synchronize();
            }
    }

    public unsafe void GruBackwardSequence(
        IGpuBuffer gradOutput, IGpuBuffer allH, IGpuBuffer cacheGates,
        IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer input,
        IGpuBuffer gradInput, IGpuBuffer gradHInit, IGpuBuffer dHBuffer,
        IGpuBuffer gradWeightsIh, IGpuBuffer gradWeightsHh, IGpuBuffer gradBiasIh, IGpuBuffer gradBiasHh,
        int seqLen, int batch, int inputSize, int hiddenSize)
    {
        if (!_kernelCache.TryGetValue("gru_backward_sequence", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: gru_backward_sequence");

        // Validate hiddenSize fits in a block for correct synchronization
        if (hiddenSize > MaxRnnBlockSize)
        {
            throw new InvalidOperationException(
                $"GRU backward sequence hiddenSize ({hiddenSize}) exceeds max block size ({MaxRnnBlockSize}). " +
                "The kernel requires all hidden units of a batch to fit within a single block for " +
                "correct synchronization. Use smaller hiddenSize or use cell-level GRU operations.");
        }

        // Grid = one block per batch sample, block = hiddenSize threads per batch
        // This ensures __syncthreads() correctly synchronizes all threads for the same batch
        uint grid = (uint)batch;

        // Shared memory size for accumulated hidden gradients (one float per thread)
        uint sharedMemSize = (uint)(4 * hiddenSize * sizeof(float)); // one step's r/z/n/r*n gate gradients

        // The kernel accumulates weight and bias gradients over batch rows and time steps: start them at zero.
        Fill(gradWeightsIh, 0f, 3 * hiddenSize * inputSize);
        Fill(gradWeightsHh, 0f, 3 * hiddenSize * hiddenSize);
        Fill(gradBiasIh, 0f, 3 * hiddenSize);
        Fill(gradBiasHh, 0f, 3 * hiddenSize);

            {
            IntPtr _p0 = gradOutput.Handle;
            IntPtr _p1 = allH.Handle;
            IntPtr _p2 = cacheGates.Handle;
            IntPtr _p3 = weightsIh.Handle;
            IntPtr _p4 = weightsHh.Handle;
            IntPtr _p5 = input.Handle;
            IntPtr _p6 = gradInput.Handle;
            IntPtr _p7 = gradHInit.Handle;
            IntPtr _p8 = dHBuffer.Handle;
            IntPtr _p9 = gradWeightsIh.Handle;
            IntPtr _p10 = gradWeightsHh.Handle;
            IntPtr _p11 = gradBiasIh.Handle;
            IntPtr _p12 = gradBiasHh.Handle;
            void** args = stackalloc void*[17];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &_p6;
            args[7] = &_p7;
            args[8] = &_p8;
            args[9] = &_p9;
            args[10] = &_p10;
            args[11] = &_p11;
            args[12] = &_p12;
            args[13] = &seqLen;
            args[14] = &batch;
            args[15] = &inputSize;
            args[16] = &hiddenSize;


                        LaunchKernelWithSharedMem(kernel, grid, (uint)hiddenSize, sharedMemSize, args); // block = one batch row's hidden units
            Synchronize();
            }
    }

    public unsafe void GruCellBackward(
        IGpuBuffer gradH, IGpuBuffer gateR, IGpuBuffer gateZ, IGpuBuffer gateN, IGpuBuffer prevH,
        IGpuBuffer weightsHh,
        IGpuBuffer gradPrevH, IGpuBuffer gradGateR, IGpuBuffer gradGateZ, IGpuBuffer gradGateN,
        int batch, int hiddenSize)
    {
        int totalThreads = batch * hiddenSize;
        uint grid = (uint)((totalThreads + DefaultBlockSize - 1) / DefaultBlockSize);

        // Step 1: Call gru_cell_backward_unified to compute gate gradients and partial gradPrevH
        if (!_kernelCache.TryGetValue("gru_cell_backward_unified", out var cellBackwardKernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: gru_cell_backward_unified");

            {
            IntPtr _p0 = gradH.Handle;
            IntPtr _p1 = gateR.Handle;
            IntPtr _p2 = gateZ.Handle;
            IntPtr _p3 = gateN.Handle;
            IntPtr _p4 = prevH.Handle;
            IntPtr _p5 = weightsHh.Handle;
            IntPtr _p6 = gradPrevH.Handle;
            IntPtr _p7 = gradGateR.Handle;
            IntPtr _p8 = gradGateZ.Handle;
            IntPtr _p9 = gradGateN.Handle;
            void** args1 = stackalloc void*[12];
            args1[0] = &_p0;
            args1[1] = &_p1;
            args1[2] = &_p2;
            args1[3] = &_p3;
            args1[4] = &_p4;
            args1[5] = &_p5;
            args1[6] = &_p6;
            args1[7] = &_p7;
            args1[8] = &_p8;
            args1[9] = &_p9;
            args1[10] = &batch;
            args1[11] = &hiddenSize;


            LaunchKernel(cellBackwardKernel, grid, DefaultBlockSize, args1);
            Synchronize();
            }

        // Step 2: Call gru_backward_prevh_unified to compute full gradPrevH using all gate gradients
        if (!_kernelCache.TryGetValue("gru_backward_prevh_unified", out var prevhKernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: gru_backward_prevh_unified");

            {
            IntPtr _p0 = gradGateR.Handle;
            IntPtr _p1 = gradGateZ.Handle;
            IntPtr _p2 = gradGateN.Handle;
            IntPtr _p3 = gradH.Handle;
            IntPtr _p4 = gateR.Handle;
            IntPtr _p5 = gateZ.Handle;
            IntPtr _p6 = weightsHh.Handle;
            IntPtr _p7 = gradPrevH.Handle;
            void** args2 = stackalloc void*[10];
            args2[0] = &_p0;
            args2[1] = &_p1;
            args2[2] = &_p2;
            args2[3] = &_p3;
            args2[4] = &_p4;
            args2[5] = &_p5;
            args2[6] = &_p6;
            args2[7] = &_p7;
            args2[8] = &batch;
            args2[9] = &hiddenSize;


            LaunchKernel(prevhKernel, grid, DefaultBlockSize, args2);
            Synchronize();
            }
    }

    #endregion

    public void Dispose()
    {
        if (_disposed) return;
        GC.SuppressFinalize(this);
        if (!IsAvailable || DeviceMemoryReclaim.ProcessExiting)
        {
            DisposeResources();
            return;
        }
        // hipSetDevice is per thread: the teardown binds this backend's device, and the caller's device comes back
        // afterwards, so disposing a backend of another device does not move the caller's later work.
        RunBoundToDevice(_hipDeviceIndex, CurrentDeviceOfThisThread, BindDeviceToThisThread, () =>
        {
            // Finish the device's queued work before anything is torn down: once _disposed is set, the release of an
            // imported DLPack buffer no longer waits (SynchronizeDeviceForRelease), so its producer's deleter must not
            // be able to run while one of our kernels still reads the memory.
            try
            {
                ((IThreadContextBackend)this).EnsureContextCurrent();
                HipNativeBindings.CheckError(HipNativeBindings.hipDeviceSynchronize(), "hipDeviceSynchronize(Dispose)");
            }
            catch (HipException ex)
            {
                // A faulted device has no work left running; tear down regardless.
                System.Diagnostics.Debug.WriteLine($"HIP device synchronize before Dispose failed: {ex}");
            }
            DisposeResources();
            return true;
        });
    }

    /// <summary>
    /// Runs <paramref name="body"/> with <paramref name="device"/> bound to the calling thread and binds the thread's
    /// previous device again afterwards (also when <paramref name="body"/> throws) — the HIP counterpart of CUDA's
    /// cuCtxPushCurrent/cuCtxPopCurrent around a teardown. The device query and bind are parameters so the
    /// save/restore contract is testable without a HIP device.
    /// </summary>
    internal static bool RunBoundToDevice(int device, Func<int> currentDevice, Action<int> bindDevice, Func<bool> body)
    {
        int previous = currentDevice();
        bool rebind = previous != device;
        if (rebind) bindDevice(device);
        try
        {
            return body();
        }
        finally
        {
            if (rebind) bindDevice(previous);
        }
    }

    private static int CurrentDeviceOfThisThread() => HipNativeBindings.GetCurrentDevice("hipGetDevice(Dispose)");

    private static void BindDeviceToThisThread(int device) =>
        HipNativeBindings.SetCurrentDevice(device, "hipSetDevice(Dispose)");

    // Backends collected without Dispose (queued by the finalizer). Each is disposed on an ordinary thread - the next
    // allocation's drain, or the next HipBackend constructor - after the buffer frees queued before it.
    internal static readonly System.Collections.Concurrent.ConcurrentQueue<HipBackend> PendingAbandonedBackends = new();

    [ThreadStatic] private static bool t_drainingAbandonedBackends;

    /// <summary>
    /// Disposes the backends collected without Dispose whose work has finished. One still running is put back for a
    /// later drain rather than waited for: the draining thread belongs to an unrelated operation, possibly on another
    /// device, and must not stall on (or synchronize) that device.
    /// </summary>
    internal static void DrainPendingAbandonedBackends()
    {
        if (PendingAbandonedBackends.IsEmpty || t_drainingAbandonedBackends) return;
        t_drainingAbandonedBackends = true;
        try
        {
            // Only the backends queued when the drain began: one put back is retried at a later drain, not spun on.
            for (int pending = PendingAbandonedBackends.Count; pending > 0; pending--)
            {
                if (!PendingAbandonedBackends.TryDequeue(out var backend)) break;
                bool done;
                try { done = backend.TryDisposeAbandoned(); }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    // A device gone or faulted: the driver reclaims what is left with the process.
                    System.Diagnostics.Debug.WriteLine($"Deferred HIP backend dispose failed: {ex}");
                    done = true;
                }
                if (!done) PendingAbandonedBackends.Enqueue(backend);
            }
        }
        finally
        {
            t_drainingAbandonedBackends = false;
        }
    }

    /// <summary>
    /// The deferred Dispose of a backend collected without Dispose. Its device is bound for the teardown (module
    /// unloads, frees and handle destroys act on the current device) and the draining thread's device is bound again
    /// afterwards. There is no device-wide synchronize: nothing can queue new work on an unreachable backend, so its
    /// own stream finishing is all the teardown needs, and that is polled (hipStreamQuery) rather than waited for.
    /// Returns false, changing nothing, while that stream still has work.
    /// </summary>
    private bool TryDisposeAbandoned()
    {
        if (_disposed || !IsAvailable || DeviceMemoryReclaim.ProcessExiting || RuntimeShutdown.IsTearingDown) return true;
        return RunBoundToDevice(_hipDeviceIndex, CurrentDeviceOfThisThread, BindDeviceToThisThread, () =>
        {
            if (_stream != IntPtr.Zero && HipNativeBindings.hipStreamQuery(_stream) == HipError.ErrorNotReady)
                return false;
            DisposeResources();
            return true;
        });
    }

    private void DisposeResources()
    {
        _disposed = true;

        DisposeCompiledCodegenKernels();
        DisposeGeneratedFusedKernels();
        DisposeKnowledgeDistillationKernels();
        DisposeMatrixCoreModules();
        DisposeMatrixCoreMoeAttentionModule();
        DisposeMultiTensorTable();

        if (_normModule != IntPtr.Zero)
        {
            UnloadModule(_normModule);
            _normModule = IntPtr.Zero;
        }

        // Dispose the default stream wrapper (does not destroy underlying stream)
        _defaultStream?.Dispose();
        _defaultStream = null;
        _bufferPool.Dispose();
        _pinnedPool.Dispose();

        // Unload all kernel modules
        if (_mfmaModule != IntPtr.Zero)
        {
            UnloadModule(_mfmaModule);
            _mfmaModule = IntPtr.Zero;
        }
        if (_gemmPortableModule != IntPtr.Zero)
        {
            UnloadModule(_gemmPortableModule);
            _gemmPortableModule = IntPtr.Zero;
        }
        if (_activationModule != IntPtr.Zero)
        {
            UnloadModule(_activationModule);
            _activationModule = IntPtr.Zero;
        }
        if (_categoricalModule != IntPtr.Zero)
        {
            UnloadModule(_categoricalModule);
            _categoricalModule = IntPtr.Zero;
        }

        if (_batchExecutionModule != IntPtr.Zero)
        {
            UnloadModule(_batchExecutionModule);
            _batchExecutionModule = IntPtr.Zero;
        }
        if (_torchParityModule != IntPtr.Zero)
        {
            UnloadModule(_torchParityModule);
            _torchParityModule = IntPtr.Zero;
        }
        if (_torchModelOpsModule != IntPtr.Zero)
        {
            UnloadModule(_torchModelOpsModule);
            _torchModelOpsModule = IntPtr.Zero;
        }
        if (_neuralNetModule != IntPtr.Zero)
        {
            UnloadModule(_neuralNetModule);
            _neuralNetModule = IntPtr.Zero;
        }
        if (_convolutionModule != IntPtr.Zero)
        {
            UnloadModule(_convolutionModule);
            _convolutionModule = IntPtr.Zero;
        }
        if (_poolingModule != IntPtr.Zero)
        {
            UnloadModule(_poolingModule);
            _poolingModule = IntPtr.Zero;
        }
        if (_normalizationModule != IntPtr.Zero)
        {
            UnloadModule(_normalizationModule);
            _normalizationModule = IntPtr.Zero;
        }
        if (_fusedModule != IntPtr.Zero)
        {
            UnloadModule(_fusedModule);
            _fusedModule = IntPtr.Zero;
        }

        if (_quantGemmModule != IntPtr.Zero)
        {
            UnloadModule(_quantGemmModule);
            _quantGemmModule = IntPtr.Zero;
        }

        if (_pagedAttnModule != IntPtr.Zero)
        {
            UnloadModule(_pagedAttnModule);
            _pagedAttnModule = IntPtr.Zero;
        }

        if (_flashDecodeModule != IntPtr.Zero)
        {
            UnloadModule(_flashDecodeModule);
            _flashDecodeModule = IntPtr.Zero;
        }
        DisposeServingDecodeModule();
        DisposeQuantizedGemvModule();
        if (_attentionModule != IntPtr.Zero)
        {
            UnloadModule(_attentionModule);
            _attentionModule = IntPtr.Zero;
        }
        if (_fftModule != IntPtr.Zero)
        {
            UnloadModule(_fftModule);
            _fftModule = IntPtr.Zero;
        }
        DisposeClBlastGemm();
        if (_spectralPerfModule != IntPtr.Zero)
        {
            UnloadModule(_spectralPerfModule);
            _spectralPerfModule = IntPtr.Zero;
        }
        if (_missingLookupModule != IntPtr.Zero)
        {
            UnloadModule(_missingLookupModule);
            _missingLookupModule = IntPtr.Zero;
        }
        if (_octonionModule != IntPtr.Zero)
        {
            UnloadModule(_octonionModule);
            _octonionModule = IntPtr.Zero;
        }
        if (_locallyConnectedModule != IntPtr.Zero)
        {
            UnloadModule(_locallyConnectedModule);
            _locallyConnectedModule = IntPtr.Zero;
        }
        if (_deformableConvModule != IntPtr.Zero)
        {
            UnloadModule(_deformableConvModule);
            _deformableConvModule = IntPtr.Zero;
        }
        if (_optimizerModule != IntPtr.Zero)
        {
            UnloadModule(_optimizerModule);
            _optimizerModule = IntPtr.Zero;
        }
        if (_fusedConvolutionModule != IntPtr.Zero)
        {
            UnloadModule(_fusedConvolutionModule);
            _fusedConvolutionModule = IntPtr.Zero;
        }
        if (_sparseModule != IntPtr.Zero)
        {
            // lgtm[cs/call-to-unmanaged-code] HIP interop requires native driver calls.
            UnloadModule(_sparseModule);
            _sparseModule = IntPtr.Zero;
        }
        if (_specializedModule != IntPtr.Zero)
        {
            UnloadModule(_specializedModule);
            _specializedModule = IntPtr.Zero;
        }
        if (_fp16Module != IntPtr.Zero)
        {
            UnloadModule(_fp16Module);
            _fp16Module = IntPtr.Zero;
        }

        if (_integerModule != IntPtr.Zero)
        {
            UnloadModule(_integerModule);
            _integerModule = IntPtr.Zero;
        }

        if (_lstmModule != IntPtr.Zero)
        {
            UnloadModule(_lstmModule);
            _lstmModule = IntPtr.Zero;
        }

        if (_gruModule != IntPtr.Zero)
        {
            UnloadModule(_gruModule);
            _gruModule = IntPtr.Zero;
        }

        // Fused recurrence kernels (#1464): unload each loaded module so repeated
        // backend create/dispose cycles don't leak HIP module handles.
        if (_glaModule != IntPtr.Zero)
        {
            UnloadModule(_glaModule);
            _glaModule = IntPtr.Zero;
        }
        if (_xlstmModule != IntPtr.Zero)
        {
            UnloadModule(_xlstmModule);
            _xlstmModule = IntPtr.Zero;
        }
        if (_gatedDeltaNetModule != IntPtr.Zero)
        {
            UnloadModule(_gatedDeltaNetModule);
            _gatedDeltaNetModule = IntPtr.Zero;
        }
        if (_rgLruModule != IntPtr.Zero)
        {
            UnloadModule(_rgLruModule);
            _rgLruModule = IntPtr.Zero;
        }
        if (_rwkv4Module != IntPtr.Zero)
        {
            UnloadModule(_rwkv4Module);
            _rwkv4Module = IntPtr.Zero;
        }
        if (_mambaModule != IntPtr.Zero)
        {
            UnloadModule(_mambaModule);
            _mambaModule = IntPtr.Zero;
        }
        if (_mamba2Module != IntPtr.Zero)
        {
            UnloadModule(_mamba2Module);
            _mamba2Module = IntPtr.Zero;
        }
        if (_fusedCeModule != IntPtr.Zero)
        {
            UnloadModule(_fusedCeModule);
            _fusedCeModule = IntPtr.Zero;
        }

        if (_capsuleModule != IntPtr.Zero)
        {
            UnloadModule(_capsuleModule);
            _capsuleModule = IntPtr.Zero;
        }

        if (_snnModule != IntPtr.Zero)
        {
            UnloadModule(_snnModule);
            _snnModule = IntPtr.Zero;
        }

        if (_linalgModule != IntPtr.Zero)
        {
            UnloadModule(_linalgModule);
            _linalgModule = IntPtr.Zero;
        }

        // Unload the Issue #217 kernel modules (detection / geometry / roi / audio).
        foreach (var modRef in new[] { _detectionModule, _geometryModule, _roiModule, _audioModule })
        {
            if (modRef != IntPtr.Zero)
                UnloadModule(modRef);
        }
        _detectionModule = _geometryModule = _roiModule = _audioModule = IntPtr.Zero;

        // Unload the fused ANN kernel module (IAnnBackend).
        if (_annModule != IntPtr.Zero)
        {
            UnloadModule(_annModule);
            _annModule = IntPtr.Zero;
        }

        // Unload all additional kernel modules
        foreach (var modField in new[] { _dotProductModule, _reductionModule2, _broadcastModule, _gatedModule, _shapeModule, _lossModule, _softmaxVarModule, _tunedRowModule, _winogradModule, _winogradFusedModule, _fusedLinearModule, _fusedAdvancedModule, _iouModule, _complexModule, _residentProgramModule })
        {
            if (modField != IntPtr.Zero)
                UnloadModule(modField);
        }
        _dotProductModule = _reductionModule2 = _broadcastModule = _gatedModule = _shapeModule = _lossModule = _softmaxVarModule = _tunedRowModule = _winogradModule = _winogradFusedModule = _fusedLinearModule = _fusedAdvancedModule = _iouModule = _complexModule = _residentProgramModule = IntPtr.Zero;

        // Settle first (ruling the load out if it never ran, or waiting out one in flight), so no handle appears after this.
        SettleHipBlas(load: false);
        if (_hipblasHandle != IntPtr.Zero)
        {
            HipBlasNative.hipblasDestroy(_hipblasHandle); // lgtm[cs/call-to-unmanaged-code] HIP BLAS uses native bindings.
            _hipblasHandle = IntPtr.Zero;
        }
        _hipblasAvailable = false;

        UnloadRemainingModules();

        if (_stream != IntPtr.Zero)
        {
            HipNativeBindings.hipStreamDestroy(_stream);
            _stream = IntPtr.Zero;
        }

        // Drop the diagnostics registrations for these handles. A driver may reuse a freed
        // handle address, so a stale entry would name a later kernel wrongly (Issue #996).
        foreach (var handle in _kernelCache.Values) GpuKernelDiagnostics.UnregisterKernelName(handle);
        _kernelCache.Clear();
    }

    #region Optimizer Operations

    private static double ComputeHipBiasCorrection(float beta, int step)
    {
        if (beta <= 0f) return 1.0;
        int safeStep = step < 1 ? 1 : step;
        return 1.0 - Math.Pow((double)beta, safeStep);
    }

    /// <inheritdoc/>
    public unsafe void SgdMomentumUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer velocity,
        float learningRate, float momentum, float weightDecay, int size)
    {
        if (size <= 0) return;
        IntPtr _p0 = ((HipGpuBuffer)param).Handle;
        IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
        IntPtr _p2 = ((HipGpuBuffer)velocity).Handle;
        if (size >= 4 && ((_p0.ToInt64() | _p1.ToInt64() | _p2.ToInt64()) & 15) == 0 &&
            _kernelCache.TryGetValue("sgd_momentum_update_vec4", out var krnlV))
        {
            void** args = stackalloc void*[7];
            args[0] = &_p0; args[1] = &_p1; args[2] = &_p2;
            args[3] = &learningRate; args[4] = &momentum; args[5] = &weightDecay; args[6] = &size;
            int work = (size >> 2) + (size & 3);
            uint grid = (uint)((work + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnlV, grid, DefaultBlockSize, args);
            Synchronize();
            return;
        }
        if (!_kernelCache.TryGetValue("sgd_momentum_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: sgd_momentum_update");

            {
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &learningRate;
            args[4] = &momentum;
            args[5] = &weightDecay;
            args[6] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void SgdUpdate(IGpuBuffer param, IGpuBuffer gradient,
        float learningRate, float weightDecay, int size)
    {
        if (size <= 0) return;
        IntPtr _p0 = ((HipGpuBuffer)param).Handle;
        IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
        if (size >= 4 && ((_p0.ToInt64() | _p1.ToInt64()) & 15) == 0 &&
            _kernelCache.TryGetValue("sgd_update_vec4", out var krnlV))
        {
            void** args = stackalloc void*[5];
            args[0] = &_p0; args[1] = &_p1; args[2] = &learningRate; args[3] = &weightDecay; args[4] = &size;
            int work = (size >> 2) + (size & 3);
            uint grid = (uint)((work + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnlV, grid, DefaultBlockSize, args);
            Synchronize();
            return;
        }
        if (!_kernelCache.TryGetValue("sgd_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: sgd_update");

            {
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &learningRate;
            args[3] = &weightDecay;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void AdamUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
    {
        if (size <= 0) return;
        IntPtr _p0 = ((HipGpuBuffer)param).Handle;
        IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
        IntPtr _p2 = ((HipGpuBuffer)m).Handle;
        IntPtr _p3 = ((HipGpuBuffer)v).Handle;
        if (size >= 4 && ((_p0.ToInt64() | _p1.ToInt64() | _p2.ToInt64() | _p3.ToInt64()) & 15) == 0 &&
            _kernelCache.TryGetValue("adam_update_vec4", out var krnlV))
        {
            double bc1 = ComputeHipBiasCorrection(beta1, step);
            double bc2 = ComputeHipBiasCorrection(beta2, step);
            float stepSize = (float)(learningRate / bc1);
            float oneMinusBeta1 = 1.0f - beta1;
            float oneMinusBeta2 = 1.0f - beta2;
            float invBc2 = (float)(1.0 / bc2);
            void** args = stackalloc void*[13];
            args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3;
            args[4] = &stepSize; args[5] = &beta1; args[6] = &oneMinusBeta1;
            args[7] = &beta2; args[8] = &oneMinusBeta2; args[9] = &invBc2;
            args[10] = &epsilon; args[11] = &weightDecay; args[12] = &size;
            int work = (size >> 2) + (size & 3);
            uint grid = (uint)((work + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnlV, grid, DefaultBlockSize, args);
            Synchronize();
            return;
        }
        if (!_kernelCache.TryGetValue("adam_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: adam_update");

            {
            void** args = stackalloc void*[11];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &learningRate;
            args[5] = &beta1;
            args[6] = &beta2;
            args[7] = &epsilon;
            args[8] = &weightDecay;
            args[9] = &step;
            args[10] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void AdamWUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
    {
        if (size <= 0) return;
        IntPtr _p0 = ((HipGpuBuffer)param).Handle;
        IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
        IntPtr _p2 = ((HipGpuBuffer)m).Handle;
        IntPtr _p3 = ((HipGpuBuffer)v).Handle;
        if (size >= 4 && ((_p0.ToInt64() | _p1.ToInt64() | _p2.ToInt64() | _p3.ToInt64()) & 15) == 0 &&
            _kernelCache.TryGetValue("adamw_update_vec4", out var krnlV))
        {
            double bc1 = ComputeHipBiasCorrection(beta1, step);
            double bc2 = ComputeHipBiasCorrection(beta2, step);
            float stepSize = (float)(learningRate / bc1);
            float decayFactor = weightDecay > 0.0f ? (1.0f - learningRate * weightDecay) : 1.0f;
            float oneMinusBeta1 = 1.0f - beta1;
            float oneMinusBeta2 = 1.0f - beta2;
            float invBc2 = (float)(1.0 / bc2);
            void** args = stackalloc void*[13];
            args[0] = &_p0; args[1] = &_p1; args[2] = &_p2; args[3] = &_p3;
            args[4] = &stepSize; args[5] = &decayFactor; args[6] = &beta1; args[7] = &oneMinusBeta1;
            args[8] = &beta2; args[9] = &oneMinusBeta2; args[10] = &invBc2;
            args[11] = &epsilon; args[12] = &size;
            int work = (size >> 2) + (size & 3);
            uint grid = (uint)((work + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnlV, grid, DefaultBlockSize, args);
            Synchronize();
            return;
        }
        if (!_kernelCache.TryGetValue("adamw_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: adamw_update");

            {
            void** args = stackalloc void*[11];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &learningRate;
            args[5] = &beta1;
            args[6] = &beta2;
            args[7] = &epsilon;
            args[8] = &weightDecay;
            args[9] = &step;
            args[10] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void AdamUpdateBf16(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
    {
        if (!_kernelCache.TryGetValue("adam_bf16_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: adam_bf16_update");

            {
            IntPtr _p0 = param.Handle;
            IntPtr _p1 = gradient.Handle;
            IntPtr _p2 = m.Handle;
            IntPtr _p3 = v.Handle;
            void** args = stackalloc void*[11];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &learningRate;
            args[5] = &beta1;
            args[6] = &beta2;
            args[7] = &epsilon;
            args[8] = &weightDecay;
            args[9] = &step;
            args[10] = &size;

            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public unsafe void AdamWUpdateBf16(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
    {
        if (!_kernelCache.TryGetValue("adamw_bf16_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: adamw_bf16_update");

            {
            IntPtr _p0 = param.Handle;
            IntPtr _p1 = gradient.Handle;
            IntPtr _p2 = m.Handle;
            IntPtr _p3 = v.Handle;
            void** args = stackalloc void*[11];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &learningRate;
            args[5] = &beta1;
            args[6] = &beta2;
            args[7] = &epsilon;
            args[8] = &weightDecay;
            args[9] = &step;
            args[10] = &size;

            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    public void Adam8BitUpdate(IGpuBuffer param, IGpuBuffer gradient,
        IGpuBuffer mQuant, IGpuBuffer vQuant, IGpuBuffer mScales, IGpuBuffer vScales,
        float learningRate, float beta1, float beta2, float epsilon,
        float oneMinusBeta1, float oneMinusBeta2, float biasCorrection1, float biasCorrection2,
        int blockSize, int paramLength, int numBlocks)
        => Adam8BitUpdate(param, gradient, mQuant, vQuant, mScales, vScales, learningRate, beta1, beta2, epsilon,
            oneMinusBeta1, oneMinusBeta2, biasCorrection1, biasCorrection2, blockSize, paramLength, numBlocks,
            weightDecay: 0f, decoupledWeightDecay: false);

    /// <inheritdoc/>
    public unsafe void Adam8BitUpdate(IGpuBuffer param, IGpuBuffer gradient,
        IGpuBuffer mQuant, IGpuBuffer vQuant, IGpuBuffer mScales, IGpuBuffer vScales,
        float learningRate, float beta1, float beta2, float epsilon,
        float oneMinusBeta1, float oneMinusBeta2, float biasCorrection1, float biasCorrection2,
        int blockSize, int paramLength, int numBlocks, float weightDecay, bool decoupledWeightDecay)
    {
        if (paramLength == 0) return;
        CompressedMomentHyperparameters.Validate(learningRate, beta1, beta2, epsilon, weightDecay, nameof(learningRate));
        CompressedMomentHyperparameters.ValidateInt8Factors(oneMinusBeta1, oneMinusBeta2, biasCorrection1, biasCorrection2);
        CompressedMomentBufferValidation.ValidateInt8(paramLength, blockSize, numBlocks,
            param, gradient, mQuant, vQuant, mScales, vScales);
        if (!_kernelCache.TryGetValue("adam8bit_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: adam8bit_update");

            {
            IntPtr _p0 = param.Handle;
            IntPtr _p1 = gradient.Handle;
            IntPtr _p2 = mQuant.Handle;
            IntPtr _p3 = vQuant.Handle;
            IntPtr _p4 = mScales.Handle;
            IntPtr _p5 = vScales.Handle;
            int decoupled = decoupledWeightDecay ? 1 : 0;
            void** args = stackalloc void*[19];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &_p5;
            args[6] = &learningRate;
            args[7] = &beta1;
            args[8] = &beta2;
            args[9] = &epsilon;
            args[10] = &oneMinusBeta1;
            args[11] = &oneMinusBeta2;
            args[12] = &biasCorrection1;
            args[13] = &biasCorrection2;
            args[14] = &blockSize;
            args[15] = &paramLength;
            args[16] = &numBlocks;
            args[17] = &weightDecay;
            args[18] = &decoupled;

            LaunchKernel(krnl, (uint)numBlocks, 256u, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void RmspropUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer squaredAvg,
        float learningRate, float rho, float epsilon, float weightDecay, int size)
    {
        if (!_kernelCache.TryGetValue("rmsprop_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: rmsprop_update");

            {
            IntPtr _p0 = ((HipGpuBuffer)param).Handle;
            IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
            IntPtr _p2 = ((HipGpuBuffer)squaredAvg).Handle;
            void** args = stackalloc void*[8];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &learningRate;
            args[4] = &rho;
            args[5] = &epsilon;
            args[6] = &weightDecay;
            args[7] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void AdagradUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer accumulatedGrad,
        float learningRate, float epsilon, float weightDecay, int size)
    {
        if (!_kernelCache.TryGetValue("adagrad_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: adagrad_update");

            {
            IntPtr _p0 = ((HipGpuBuffer)param).Handle;
            IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
            IntPtr _p2 = ((HipGpuBuffer)accumulatedGrad).Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &learningRate;
            args[4] = &epsilon;
            args[5] = &weightDecay;
            args[6] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void NagUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer velocity,
        float learningRate, float momentum, float weightDecay, int size)
    {
        if (!_kernelCache.TryGetValue("nag_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: nag_update");

            {
            IntPtr _p0 = ((HipGpuBuffer)param).Handle;
            IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
            IntPtr _p2 = ((HipGpuBuffer)velocity).Handle;
            void** args = stackalloc void*[7];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &learningRate;
            args[4] = &momentum;
            args[5] = &weightDecay;
            args[6] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public void LarsUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer velocity,
        float learningRate, float momentum, float weightDecay, float trustCoeff, float epsilon, int size)
        // The local rate needs two whole-tensor norms, so it is computed between phases (GpuLars), the same
        // algorithm on every backend.
        => GpuLars.Step(this, param, gradient, velocity, learningRate, momentum, weightDecay, trustCoeff, epsilon, size);

    /// <inheritdoc/>
    public void LambUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size,
        float maxTrustRatio = 0f, bool biasCorrection = true)
        // The trust ratio needs two whole-tensor norms, so it is computed between an element-wise phase and the
        // update rather than in one kernel (the old kernel was always passed a ratio of 1, i.e. it ran AdamW).
        => GpuLamb.Step(this, param, gradient, m, v, learningRate, beta1, beta2, epsilon, weightDecay, step, size,
            maxTrustRatio, biasCorrection);

    /// <inheritdoc/>
    public unsafe void AdadeltaUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer accumGrad, IGpuBuffer accumUpdate,
        float rho, float epsilon, float weightDecay, int size)
    {
        if (!_kernelCache.TryGetValue("adadelta_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: adadelta_update");

            {
            IntPtr _p0 = ((HipGpuBuffer)param).Handle;
            IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
            IntPtr _p2 = ((HipGpuBuffer)accumGrad).Handle;
            IntPtr _p3 = ((HipGpuBuffer)accumUpdate).Handle;
            void** args = stackalloc void*[8];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &rho;
            args[5] = &epsilon;
            args[6] = &weightDecay;
            args[7] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void AmsgradUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v, IGpuBuffer vMax,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
    {
        if (!_kernelCache.TryGetValue("amsgrad_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: amsgrad_update");

            {
            IntPtr _p0 = ((HipGpuBuffer)param).Handle;
            IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
            IntPtr _p2 = ((HipGpuBuffer)m).Handle;
            IntPtr _p3 = ((HipGpuBuffer)v).Handle;
            IntPtr _p4 = ((HipGpuBuffer)vMax).Handle;
            void** args = stackalloc void*[12];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &_p4;
            args[5] = &learningRate;
            args[6] = &beta1;
            args[7] = &beta2;
            args[8] = &epsilon;
            args[9] = &weightDecay;
            args[10] = &step;
            args[11] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void AdamaxUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer u,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
    {
        if (!_kernelCache.TryGetValue("adamax_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: adamax_update");

            {
            IntPtr _p0 = ((HipGpuBuffer)param).Handle;
            IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
            IntPtr _p2 = ((HipGpuBuffer)m).Handle;
            IntPtr _p3 = ((HipGpuBuffer)u).Handle;
            void** args = stackalloc void*[11];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &learningRate;
            args[5] = &beta1;
            args[6] = &beta2;
            args[7] = &epsilon;
            args[8] = &weightDecay;
            args[9] = &step;
            args[10] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void LionUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m,
        float learningRate, float beta1, float beta2, float weightDecay, int size)
    {
        if (!_kernelCache.TryGetValue("lion_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: lion_update");

            {
            IntPtr _p0 = ((HipGpuBuffer)param).Handle;
            IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
            IntPtr _p2 = ((HipGpuBuffer)m).Handle;
            void** args = stackalloc void*[8];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &learningRate;
            args[4] = &beta1;
            args[5] = &beta2;
            args[6] = &weightDecay;
            args[7] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void NadamUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
        float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
    {
        if (!_kernelCache.TryGetValue("nadam_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: nadam_update");

            {
            IntPtr _p0 = ((HipGpuBuffer)param).Handle;
            IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
            IntPtr _p2 = ((HipGpuBuffer)m).Handle;
            IntPtr _p3 = ((HipGpuBuffer)v).Handle;
            void** args = stackalloc void*[11];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &learningRate;
            args[5] = &beta1;
            args[6] = &beta2;
            args[7] = &epsilon;
            args[8] = &weightDecay;
            args[9] = &step;
            args[10] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void FtrlUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer z, IGpuBuffer n,
        float learningRate, float l1Reg, float l2Reg, float beta, int size)
    {
        if (!_kernelCache.TryGetValue("ftrl_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: ftrl_update");

            {
            IntPtr _p0 = ((HipGpuBuffer)param).Handle;
            IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
            IntPtr _p2 = ((HipGpuBuffer)z).Handle;
            IntPtr _p3 = ((HipGpuBuffer)n).Handle;
            void** args = stackalloc void*[9];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &_p2;
            args[3] = &_p3;
            args[4] = &learningRate;
            args[5] = &l1Reg;
            args[6] = &l2Reg;
            args[7] = &beta;
            args[8] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void ProximalL1Update(IGpuBuffer param, IGpuBuffer gradient,
        float learningRate, float l1Strength, int size)
    {
        if (!_kernelCache.TryGetValue("proximal_l1_update", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: proximal_l1_update");

            {
            IntPtr _p0 = ((HipGpuBuffer)param).Handle;
            IntPtr _p1 = ((HipGpuBuffer)gradient).Handle;
            void** args = stackalloc void*[5];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &learningRate;
            args[3] = &l1Strength;
            args[4] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void ConvertToFp16(IGpuBuffer input, IGpuBuffer output, int size)
    {
        if (!_kernelCache.TryGetValue("convert_fp32_to_fp16", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: convert_fp32_to_fp16. FP16 conversion requires a proper GPU kernel.");

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[3];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    /// <inheritdoc/>
    public unsafe void ConvertToFp32(IGpuBuffer input, IGpuBuffer output, int size)
    {
        if (!_kernelCache.TryGetValue("convert_fp16_to_fp32", out var krnl))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: convert_fp16_to_fp32. FP32 conversion requires a proper GPU kernel.");

            {
            IntPtr _p0 = input.Handle;
            IntPtr _p1 = output.Handle;
            void** args = stackalloc void*[3];
            args[0] = &_p0;
            args[1] = &_p1;
            args[2] = &size;


            uint grid = (uint)((size + DefaultBlockSize - 1) / DefaultBlockSize);
            LaunchKernel(krnl, grid, DefaultBlockSize, args);
            Synchronize();
            }
    }

    #endregion
// Fused kernel dispatch methods    public void ReduceMean(IGpuBuffer i, IGpuBuffer o, int sz) { LaunchFusedAxis("reduce_mean", i, o, 1, sz); }    public unsafe void ClipKernel(IGpuBuffer i, IGpuBuffer o, float mn, float mx, int sz) { if(!_kernelCache.TryGetValue("clip_kernel",out var k))throw new GpuCapabilityUnavailableException("HIP kernel not found: clip_kernel"); using var _=PushContext(); IntPtr ip=i.Handle,op=o.Handle; void** a=stackalloc void*[5]; a[0]=&ip;a[1]=&op;a[2]=&mn;a[3]=&mx;a[4]=&sz; LaunchKernel(k,(uint)((sz+DefaultBlockSize-1)/DefaultBlockSize),DefaultBlockSize,a); }    public void PowScalar(IGpuBuffer i, IGpuBuffer o, float ex, int sz) { LaunchFusedScalar("pow_scalar", i, o, ex, sz); }    public void FracKernel(IGpuBuffer i, IGpuBuffer o, int sz) { LaunchFusedUnary("frac_kernel", i, o, sz); }    public unsafe void EyeKernel(IGpuBuffer o, int n) { if(!_kernelCache.TryGetValue("eye_kernel",out var k))throw new GpuCapabilityUnavailableException("HIP kernel not found: eye_kernel"); using var _=PushContext(); IntPtr op=o.Handle; void** a=stackalloc void*[2]; a[0]=&op;a[1]=&n; LaunchKernel(k,(uint)((n*n+DefaultBlockSize-1)/DefaultBlockSize),DefaultBlockSize,a); }    public unsafe void OneHotKernel(IGpuBuffer idx, IGpuBuffer o, int bs, int nc) { if(!_kernelCache.TryGetValue("one_hot_kernel",out var k))throw new GpuCapabilityUnavailableException("HIP kernel not found: one_hot_kernel"); using var _=PushContext(); IntPtr ip=idx.Handle,op=o.Handle; void** a=stackalloc void*[4]; a[0]=&ip;a[1]=&op;a[2]=&bs;a[3]=&nc; LaunchKernel(k,(uint)((bs*nc+DefaultBlockSize-1)/DefaultBlockSize),DefaultBlockSize,a); }    public unsafe void MaskedFillKernel(IGpuBuffer i, IGpuBuffer m, IGpuBuffer o, float fv, int sz) { if(!_kernelCache.TryGetValue("masked_fill_kernel",out var k))throw new GpuCapabilityUnavailableException("HIP kernel not found: masked_fill_kernel"); using var _=PushContext(); IntPtr ip=i.Handle,mp=m.Handle,op=o.Handle; void** a=stackalloc void*[5]; a[0]=&ip;a[1]=&mp;a[2]=&op;a[3]=&fv;a[4]=&sz; LaunchKernel(k,(uint)((sz+DefaultBlockSize-1)/DefaultBlockSize),DefaultBlockSize,a); }    public void EqualsKernel(IGpuBuffer a1, IGpuBuffer b1, IGpuBuffer o, int sz) { LaunchFusedBinary("equals_kernel", a1, b1, o, sz); }    public void NotEqualsKernel(IGpuBuffer a1, IGpuBuffer b1, IGpuBuffer o, int sz) { LaunchFusedBinary("not_equals_kernel", a1, b1, o, sz); }    public unsafe void OuterProduct(IGpuBuffer a1, IGpuBuffer b1, IGpuBuffer o, int M, int N) { if(!_kernelCache.TryGetValue("outer_product",out var k))throw new GpuCapabilityUnavailableException("HIP kernel not found: outer_product"); using var _=PushContext(); IntPtr ap=a1.Handle,bp=b1.Handle,op=o.Handle; void** a=stackalloc void*[5]; a[0]=&ap;a[1]=&bp;a[2]=&op;a[3]=&M;a[4]=&N; LaunchKernel(k,(uint)((M*N+DefaultBlockSize-1)/DefaultBlockSize),DefaultBlockSize,a); }    public unsafe void BatchDotProduct(IGpuBuffer a1, IGpuBuffer b1, IGpuBuffer o, int bs, int dim) { if(!_kernelCache.TryGetValue("batch_dot_product",out var k))throw new GpuCapabilityUnavailableException("HIP kernel not found: batch_dot_product"); using var _=PushContext(); IntPtr ap=a1.Handle,bp=b1.Handle,op=o.Handle; void** a=stackalloc void*[5]; a[0]=&ap;a[1]=&bp;a[2]=&op;a[3]=&bs;a[4]=&dim; LaunchKernel(k,(uint)((bs+DefaultBlockSize-1)/DefaultBlockSize),DefaultBlockSize,a); }    public void GluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) { LaunchFusedAxis("glu_forward", i, o, os, hd); }    public void GeGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) { LaunchFusedAxis("geglu_forward", i, o, os, hd); }    public void ReGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) { LaunchFusedAxis("reglu_forward", i, o, os, hd); }    public void SwiGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) { LaunchFusedAxis("swiglu_forward", i, o, os, hd); }    public void BceLoss(IGpuBuffer p, IGpuBuffer t, IGpuBuffer l, int sz) { LaunchFusedBinary("bce_loss", p, t, l, sz); }

    /// <inheritdoc/>
    public void SpectralFilter(IGpuBuffer inputReal, IGpuBuffer filterReal, IGpuBuffer filterImag,
        IGpuBuffer outputReal, int batch, int height, int width, int filterSliceCount)
    {
        if (batch <= 0 || height <= 0 || width <= 0) return;
        if (filterSliceCount <= 0 || (filterSliceCount != 1 && filterSliceCount != batch))
            throw new ArgumentException($"filterSliceCount must be 1 (shared) or batch ({batch}). Got {filterSliceCount}.");

        int sliceSize = height * width;
        int totalSize = batch * sliceSize;

        IGpuBuffer? fftR = null, fftI = null, mulR = null, mulI = null, ifftI = null, zeroI = null;
        try
        {
            fftR = AllocateBuffer(totalSize);
            fftI = AllocateBuffer(totalSize);
            mulR = AllocateBuffer(totalSize);
            mulI = AllocateBuffer(totalSize);
            ifftI = AllocateBuffer(totalSize);
            zeroI = AllocateBuffer(totalSize);
        Fill(zeroI, 0f, totalSize);

            BatchedFFT2D(inputReal, zeroI, fftR, fftI, batch, height, width, inverse: false);

            if (filterSliceCount == batch)
            {
                SplitComplexMultiply(fftR, fftI, filterReal, filterImag, mulR, mulI, totalSize);
            }
            else
            {
                var bcastFR = AllocateBuffer(totalSize);
                var bcastFI = AllocateBuffer(totalSize);
                try
                {
                    for (int b = 0; b < batch; b++)
                    {
                        Copy(filterReal, 0, bcastFR, b * sliceSize, sliceSize);
                        Copy(filterImag, 0, bcastFI, b * sliceSize, sliceSize);
                    }
                    SplitComplexMultiply(fftR, fftI, bcastFR, bcastFI, mulR, mulI, totalSize);
                }
                finally { bcastFR.Dispose(); bcastFI.Dispose(); }
            }

            BatchedFFT2D(mulR, mulI, outputReal, ifftI, batch, height, width, inverse: true);
        }
        finally
        {
            fftR?.Dispose(); fftI?.Dispose();
            mulR?.Dispose(); mulI?.Dispose();
            ifftI?.Dispose(); zeroI?.Dispose();
        }
    }

    /// <inheritdoc/>
    public unsafe void Atan2Elementwise(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer output, int n)
    {
        if (n <= 0) return;
        if (!_kernelCache.TryGetValue("atan2_elementwise", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: atan2_elementwise");
        IntPtr ip = imag.Handle, rp = real.Handle, op = output.Handle;
        void** args = stackalloc void*[4];
        args[0] = &ip; args[1] = &rp; args[2] = &op; args[3] = &n;
        LaunchKernel(kernel, (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
    }

    /// <inheritdoc/>
    public unsafe void NormalizeRowsFused(IGpuBuffer input, IGpuBuffer output, int rows, int cols)
    {
        if (rows <= 0 || cols <= 0) return;
        if (!_kernelCache.TryGetValue("normalize_rows_fused", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: normalize_rows_fused");
        IntPtr ip = input.Handle, op = output.Handle;
        void** args = stackalloc void*[4];
        args[0] = &ip; args[1] = &op; args[2] = &rows; args[3] = &cols;
        // The kernel uses a tree reduction that requires a power-of-two threadgroup size.
        uint block = 32;
        uint cap = (uint)Math.Min(256, cols);
        while (block * 2 <= cap) block *= 2;
        LaunchKernelWithSharedMem(kernel, (uint)rows, block, block * sizeof(float),
            new IntPtr[] { (IntPtr)args[0], (IntPtr)args[1], (IntPtr)args[2], (IntPtr)args[3] });
    }

    /// <inheritdoc/>
    public unsafe void AnalyticSignalMask(IGpuBuffer specReal, IGpuBuffer specImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int batch, int fftSize, int binLow, int binHigh)
    {
        if (batch <= 0 || fftSize <= 0) return;
        long totalL = (long)batch * fftSize;
        if (totalL <= 0 || totalL > int.MaxValue) return;
        int total = (int)totalL;
        if (!_kernelCache.TryGetValue("analytic_signal_mask", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: analytic_signal_mask");
        IntPtr srP = specReal.Handle, siP = specImag.Handle, orP = outReal.Handle, oiP = outImag.Handle;
        void** args = stackalloc void*[8];
        args[0] = &srP; args[1] = &siP; args[2] = &orP; args[3] = &oiP;
        args[4] = &batch; args[5] = &fftSize; args[6] = &binLow; args[7] = &binHigh;
        LaunchKernel(kernel, (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
    }

    /// <inheritdoc/>
    public unsafe void BispectrumGather(IGpuBuffer specReal, IGpuBuffer specImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int maxF1, int maxF2)
    {
        if (maxF1 <= 0 || maxF2 <= 0) return;
        long totalL = (long)maxF1 * maxF2;
        if (totalL <= 0 || totalL > int.MaxValue) return;
        int total = (int)totalL;
        if (!_kernelCache.TryGetValue("bispectrum_gather", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: bispectrum_gather");
        IntPtr srP = specReal.Handle, siP = specImag.Handle, orP = outReal.Handle, oiP = outImag.Handle;
        void** args = stackalloc void*[6];
        args[0] = &srP; args[1] = &siP; args[2] = &orP; args[3] = &oiP;
        args[4] = &maxF1; args[5] = &maxF2;
        LaunchKernel(kernel, (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
    }

    /// <inheritdoc/>
    public unsafe void TrispectrumGather(IGpuBuffer specReal, IGpuBuffer specImag,
        IGpuBuffer outReal, IGpuBuffer outImag, int maxF1, int maxF2, int maxF3)
    {
        if (maxF1 <= 0 || maxF2 <= 0 || maxF3 <= 0) return;
        long totalL = (long)maxF1 * maxF2 * maxF3;
        if (totalL <= 0 || totalL > int.MaxValue) return;
        int total = (int)totalL;
        if (!_kernelCache.TryGetValue("trispectrum_gather", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: trispectrum_gather");
        IntPtr srP = specReal.Handle, siP = specImag.Handle, orP = outReal.Handle, oiP = outImag.Handle;
        void** args = stackalloc void*[7];
        args[0] = &srP; args[1] = &siP; args[2] = &orP; args[3] = &oiP;
        args[4] = &maxF1; args[5] = &maxF2; args[6] = &maxF3;
        LaunchKernel(kernel, (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
    }

    /// <inheritdoc/>
    public unsafe void CavityBounceInplace(IGpuBuffer workReal, IGpuBuffer workImag, int total, float invN)
    {
        if (total <= 0) return;
        if (!_kernelCache.TryGetValue("cavity_bounce_inplace", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: cavity_bounce_inplace");
        IntPtr wr = workReal.Handle, wi = workImag.Handle;
        void** args = stackalloc void*[4];
        args[0] = &wr; args[1] = &wi; args[2] = &total; args[3] = &invN;
        LaunchKernel(kernel, (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
    }

    /// <inheritdoc/>
    public unsafe void WidebandLogBinPool(IGpuBuffer magBuf, IGpuBuffer output,
        int totalSegBatch, int fftSize, int numBins, int usable)
    {
        if (totalSegBatch <= 0 || fftSize <= 0 || numBins <= 0 || usable <= 0) return;
        long totalL = (long)totalSegBatch * numBins;
        if (totalL <= 0 || totalL > int.MaxValue) return;
        int total = (int)totalL;
        if (!_kernelCache.TryGetValue("wideband_log_bin_pool", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: wideband_log_bin_pool");
        IntPtr mp = magBuf.Handle, op = output.Handle;
        void** args = stackalloc void*[6];
        args[0] = &mp; args[1] = &op;
        args[2] = &totalSegBatch; args[3] = &fftSize; args[4] = &numBins; args[5] = &usable;
        LaunchKernel(kernel, (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
    }

    /// <inheritdoc/>
    public unsafe void MelFilterbankApply(IGpuBuffer powerSpec, IGpuBuffer melFilters, IGpuBuffer melEnergy,
        int totalSegBatch, int specBins, int melBins)
    {
        if (totalSegBatch <= 0 || specBins <= 0 || melBins <= 0) return;
        long totalL = (long)totalSegBatch * melBins;
        if (totalL <= 0 || totalL > int.MaxValue) return;
        int total = (int)totalL;
        if (!_kernelCache.TryGetValue("mel_filterbank_apply", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: mel_filterbank_apply");
        IntPtr ps = powerSpec.Handle, mf = melFilters.Handle, me = melEnergy.Handle;
        void** args = stackalloc void*[6];
        args[0] = &ps; args[1] = &mf; args[2] = &me;
        args[3] = &totalSegBatch; args[4] = &specBins; args[5] = &melBins;
        LaunchKernel(kernel, (uint)((total + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
    }

    /// <inheritdoc/>
    public unsafe void MfccLog1p(IGpuBuffer input, IGpuBuffer output, int n)
    {
        if (n <= 0) return;
        if (!_kernelCache.TryGetValue("mfcc_log1p", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: mfcc_log1p");
        IntPtr ip = input.Handle, op = output.Handle;
        void** args = stackalloc void*[3];
        args[0] = &ip; args[1] = &op; args[2] = &n;
        LaunchKernel(kernel, (uint)((n + DefaultBlockSize - 1) / DefaultBlockSize), DefaultBlockSize, args);
    }

    /// <inheritdoc/>
    public unsafe void PacPhaseBinMi(IGpuBuffer thetaPhase, IGpuBuffer gammaAmp, IGpuBuffer output,
        int batch, int numSamples, int numGammaBands, int gammaIdx)
    {
        if (batch <= 0) return;
        if (numSamples <= 0)
            throw new ArgumentOutOfRangeException(nameof(numSamples), "numSamples must be positive.");
        if (numGammaBands <= 0)
            throw new ArgumentOutOfRangeException(nameof(numGammaBands), "numGammaBands must be positive.");
        if (gammaIdx < 0 || gammaIdx >= numGammaBands)
            throw new ArgumentOutOfRangeException(nameof(gammaIdx), $"gammaIdx must be in [0, {numGammaBands}).");
        IntPtr tp = thetaPhase.Handle, ga = gammaAmp.Handle, op = output.Handle;
        void** args = stackalloc void*[7];
        args[0] = &tp; args[1] = &ga; args[2] = &op;
        args[3] = &batch; args[4] = &numSamples; args[5] = &numGammaBands; args[6] = &gammaIdx;
        var argList = new IntPtr[] { (IntPtr)args[0], (IntPtr)args[1], (IntPtr)args[2], (IntPtr)args[3], (IntPtr)args[4], (IntPtr)args[5], (IntPtr)args[6] };

        if (GpuDeterminism.IsActive)
        {
            // Issue #382: per-(b, bin) parallelization; uses statically-sized __shared__ in kernel.
            if (!_kernelCache.TryGetValue("pac_phase_bin_mi_deterministic", out var krnlD))
                throw new GpuCapabilityUnavailableException("HIP kernel not found: pac_phase_bin_mi_deterministic");
            // block size = NUM_PHASE_BINS = 18 (one thread per bin)
            LaunchKernelWithSharedMem(krnlD, (uint)batch, 18, 0, argList);
            return;
        }

        if (!_kernelCache.TryGetValue("pac_phase_bin_mi", out var kernel))
            throw new GpuCapabilityUnavailableException("HIP kernel not found: pac_phase_bin_mi");
        LaunchKernelWithSharedMem(kernel, (uint)batch, 256, (uint)(2 * 18 * sizeof(float)), argList);
    }
}

/// <summary>
/// HIP GPU buffer wrapper implementing IGpuBuffer.
/// </summary>
internal sealed class HipGpuBuffer : IGpuBuffer, IModelGpuBuffer, IPoolableGpuBuffer, IGpuBufferViewSource, IRetypableGpuBuffer
{
    // The DeviceMemoryReclaim epoch of this buffer's current charge (set at each allocation or pool hit).
    internal long ReclaimEpoch = -1;
    private long _reclaimChargeBytes;

    // Claims the current charge for crediting, so a buffer whose pool return fails and falls back to Release is
    // credited once.
    private long TakeReclaimEpoch() => Interlocked.Exchange(ref ReclaimEpoch, -1);
    public IntPtr Handle { get; }
    private int _size;
    private int _elementType = (int)GpuElementType.Float32;
    public GpuElementType ElementType => (GpuElementType)Volatile.Read(ref _elementType);
    void IRetypableGpuBuffer.SetElementType(GpuElementType type) => Volatile.Write(ref _elementType, (int)type);
    public int Size => Volatile.Read(ref _size);
    public int Capacity { get; }
    public long SizeInBytes => (long)Size * sizeof(float);
    internal HipBackend OwningBackend { get; }
    private readonly Action<HipGpuBuffer>? _returnToPool;
    private int _poolState;
    // 0 while rented, 1 while pooled, 2 once freed. Release and pool return keep Handle and Size nonzero.
    internal bool IsReleased =>
        Volatile.Read(ref _poolState) != 0 || (_viewParent is HipGpuBuffer parent && parent.IsReleased);
    private readonly IGpuBuffer? _viewParent;
    IGpuBuffer? IGpuBufferViewSource.ViewParent => _viewParent;
    private DeviceMemoryHold _memory; // what GpuMemoryStats counts for this memory
    void IModelGpuBuffer.AttachModelCharge(ModelGpuMemory.Charge charge) => _memory.AttachModelCharge(charge);
    // Device memory another library owns (a DLPack import): never pooled or freed here; releasing the buffer waits for
    // the device's queued work and then runs this once. _isExternal is fixed at construction, so the release path is
    // chosen from it rather than from the callback a concurrent release may already have taken.
    private readonly bool _isExternal;
    private Action? _externalRelease;
    // Live DLPack exports of this buffer (HoldForExport) and the releases they parked. _releaseStarted (under
    // s_exportLock) is set once a release or pool return ran unparked, so no export can take a hold on memory that is
    // already on its way to being freed or reused; renting the buffer again clears it.
    private int _exportHolds;
    private bool _releaseStarted;
    private List<Action>? _parkedReleases;
    private static readonly object s_exportLock = new();

    /// <summary>Frees of HIP buffers collected without Dispose, run by the backend's next allocation.</summary>
    internal static readonly DeviceFreeQueue PendingFrees = new();

    public HipGpuBuffer(
        IntPtr handle,
        int size,
        HipBackend owningBackend,
        Action<HipGpuBuffer>? returnToPool = null,
        DeviceMemoryAccount? account = null,
        int capacity = -1)
    {
        Handle = handle;
        _size = size;
        int physicalCapacity = capacity > size ? capacity : size;
        Capacity = physicalCapacity;
        long physicalBytes = (long)physicalCapacity * sizeof(float);
        _reclaimChargeBytes = physicalBytes;
        _memory.OnAllocated(account, physicalBytes);
        OwningBackend = owningBackend ?? throw new ArgumentNullException(nameof(owningBackend));
        _returnToPool = returnToPool;
    }

    private HipGpuBuffer(IntPtr handle, int size, HipBackend owningBackend, IGpuBuffer viewParent)
        : this(handle, size, owningBackend)
    {
        _viewParent = viewParent;
    }

    /// <summary>
    /// A non-owning view into <paramref name="parent"/>'s allocation at <paramref name="handle"/>: never pooled or
    /// freed, and it holds the parent so the parent's memory outlives it.
    /// </summary>
    internal static HipGpuBuffer CreateView(IGpuBuffer parent, IntPtr handle, int size, HipBackend owningBackend)
        => new HipGpuBuffer(handle, size, owningBackend, parent);

    /// <summary>
    /// Wraps device memory another library owns (a DLPack import) as a buffer this backend's kernels read and write
    /// like their own. It is never pooled or freed and counts toward no memory statistics: releasing it waits for the
    /// owning backend's queued work, then runs <paramref name="release"/> once.
    /// </summary>
    internal static HipGpuBuffer CreateExternal(IntPtr handle, int size, HipBackend owningBackend, Action release)
        => new HipGpuBuffer(handle, size, owningBackend, release ?? throw new ArgumentNullException(nameof(release)));

    private HipGpuBuffer(IntPtr handle, int size, HipBackend owningBackend, Action externalRelease)
        : this(handle, size, owningBackend)
    {
        _isExternal = true;
        _externalRelease = externalRelease;
    }

    /// <summary>
    /// Holds this buffer's device memory for a DLPack export: until the returned hold is disposed, a release or a pool
    /// return of this buffer is parked rather than run, so the memory is neither freed nor handed to another allocation
    /// while the consumer still has its address. Disposing the hold runs the parked calls.
    /// </summary>
    /// <remarks>
    /// A view's memory belongs to its parent, so exporting a view holds the parent too. Null when a release of this
    /// buffer (or of a view's parent) has already started: the memory may be freed or reused, so it must not be
    /// published.
    /// </remarks>
    internal IDisposable? HoldForExport()
    {
        IDisposable? parentHold = null;
        if (_viewParent is HipGpuBuffer parent)
        {
            parentHold = parent.HoldForExport();
            if (parentHold is null) return null;
        }
        lock (s_exportLock)
        {
            if (_releaseStarted)
            {
                parentHold?.Dispose();
                return null;
            }
            _exportHolds++;
        }
        return new ExportHold(this, parentHold);
    }

    // Parks a release while an export holds this buffer; false when no export does (run it now). The decision to run it
    // is made under the same lock as HoldForExport, so a hold requested after it is refused rather than racing the free.
    private bool TryParkForExport(Action release)
    {
        lock (s_exportLock)
        {
            if (_exportHolds == 0)
            {
                _releaseStarted = true;
                return false;
            }
            (_parkedReleases ??= new List<Action>()).Add(release);
            return true;
        }
    }

    private void EndExportHold()
    {
        List<Action>? parked = null;
        lock (s_exportLock)
        {
            if (--_exportHolds == 0)
            {
                parked = _parkedReleases;
                _parkedReleases = null;
            }
        }
        if (parked is null) return;
        foreach (var release in parked)
        {
            try { release(); }
            catch (Exception ex) when (ex is not OutOfMemoryException)
            {
                // One parked call failing must not strand the others; the memory is then reclaimed with the context. A
                // parked release of an imported buffer runs the producer's deleter, foreign code that may throw anything.
                System.Diagnostics.Debug.WriteLine($"HIP buffer release after a DLPack export failed: {ex}");
            }
        }
    }

    private sealed class ExportHold : IDisposable
    {
        private HipGpuBuffer? _buffer;
        private readonly IDisposable? _parentHold;

        public ExportHold(HipGpuBuffer buffer, IDisposable? parentHold)
        {
            _buffer = buffer;
            _parentHold = parentHold;
        }

        public void Dispose()
        {
            var buffer = Interlocked.Exchange(ref _buffer, null);
            if (buffer is null) return;
            // The view's parked releases run first, then the parent's: the view never outlives its parent's memory.
            // Declared first, the parent's hold is disposed last, and even when the view's release throws.
            using var parentHold = _parentHold;
            buffer.EndExportHold();
        }
    }

    public void MarkRented(int size)
    {
        // A recycled allocation is a float buffer again until its new owner says otherwise.
        Volatile.Write(ref _elementType, (int)GpuElementType.Float32);
        if (size <= 0 || size > Capacity)
            throw new ArgumentOutOfRangeException(nameof(size));
        Volatile.Write(ref _size, size);
        Volatile.Write(ref _reclaimChargeBytes, (long)size * sizeof(float));
        lock (s_exportLock) _releaseStarted = false;
        Interlocked.Exchange(ref _poolState, 0);
        _memory.OnRented();
    }

    public void Release()
    {
        if (TryParkForExport(Release)) return;
        if (_isExternal)
        {
            ReleaseExternal();
            return;
        }
        if (_viewParent is not null)
        {
            Interlocked.Exchange(ref _poolState, 2);
            GC.SuppressFinalize(this);
            return;
        }

        if (Interlocked.Exchange(ref _poolState, 2) == 2)
            return;

        _memory.OnFreed();
        DeviceMemoryReclaim.OnDeviceRelease(Volatile.Read(ref _reclaimChargeBytes), TakeReclaimEpoch());
        if (Handle != IntPtr.Zero) FreeAfterQueuedWork(Handle);
        GC.SuppressFinalize(this);
    }

    private void ReleaseExternal()
    {
        // Claim the buffer before taking the callback: a second release finds it claimed and does nothing.
        if (Interlocked.Exchange(ref _poolState, 2) == 2) return;
        var release = Interlocked.Exchange(ref _externalRelease, null);
        if (release is null) return;
        GC.SuppressFinalize(this);
        try
        {
            // Kernels or copies on any stream of the device (GemmAsync on a stream from CreateStream, say) may still
            // be using the memory: the owner gets it back once the device has finished them, as a real free does.
            OwningBackend.SynchronizeDeviceForRelease();
        }
        finally
        {
            release();
        }
    }

    // A pooled buffer is reused without synchronizing because the next use is ordered behind the last on the same
    // stream; a real free is not ordered at all, so it first waits for the device. Frees are rare once the caching
    // pool holds the working set (a rejected return, a drain under memory pressure, an engine disposing).
    private static void FreeAfterQueuedWork(IntPtr handle)
    {
        var syncResult = HipNativeBindings.hipDeviceSynchronize();
        if (syncResult != HipError.Success)
            System.Diagnostics.Debug.WriteLine($"hipDeviceSynchronize before hipFree warning: {syncResult}");
        var result = HipNativeBindings.hipFree(handle);
        if (result != HipError.Success)
            System.Diagnostics.Debug.WriteLine($"hipFree warning: {result}");
    }

    /// <summary>
    /// Set once any HIP backend creates a stream of its own. Until then every kernel and copy runs on one in-order
    /// stream, so a collected buffer can be reused at once; after it, work on another stream may still be reading it.
    /// </summary>
    internal static volatile bool SecondaryStreamsInUse;

    // A wrapper for a native allocation the GC collected: it enters the pool as pooled, like a disposed buffer.
    private static HipGpuBuffer Pooled(IntPtr handle, int capacity, HipBackend owningBackend, Action<HipGpuBuffer> returnToPool,
        DeviceMemoryHold memory)
    {
        var buffer = new HipGpuBuffer(handle, capacity, owningBackend, returnToPool);
        buffer._memory = memory;
        buffer._poolState = 1;
        return buffer;
    }

    // An undisposed buffer (a result nothing references any more) goes back to its pool, like one disposed explicitly,
    // so the next allocation reuses it rather than a hipFree and a hipMalloc (see the OpenCL buffer). The return runs
    // on the next allocating thread. The native allocation goes back in a fresh wrapper: resurrecting this one would
    // promote it past generation 0, where the periodic gen-0 collection could no longer reclaim it on its next lease.
    // A buffer in the pool is referenced by the pool, so it is never finalized while pooled; one without a pool frees
    // its device memory through the queue.
    ~HipGpuBuffer()
    {
        if (_viewParent is not null) return; // a view owns no device memory
        // Imported memory: the DLPack deleter handle's own finalizer queues the producer's release behind this
        // backend's work (HipBackend.ReleaseAfterPendingWorkDeferred); nothing of ours to free.
        if (_isExternal) return;
        if (_returnToPool is { } returnToPool && Handle != IntPtr.Zero && Interlocked.CompareExchange(ref _poolState, 2, 0) == 0)
        {
            DeviceMemoryReclaim.OnDeviceFinalized(Volatile.Read(ref _reclaimChargeBytes), TakeReclaimEpoch());
            IntPtr pooledHandle = Handle;
            int capacity = Capacity;
            HipBackend backend = OwningBackend;
            var memory = _memory.TransferToLease();
            PendingFrees.Enqueue(() => returnToPool(Pooled(pooledHandle, capacity, backend, returnToPool, memory)));
            return;
        }
        if (Interlocked.Exchange(ref _poolState, 2) == 2 || Handle == IntPtr.Zero) return;
        _memory.OnFreed();
        DeviceMemoryReclaim.OnDeviceFinalized(Volatile.Read(ref _reclaimChargeBytes), TakeReclaimEpoch());
        var handle = Handle;
        PendingFrees.Enqueue(() => FreeAfterQueuedWork(handle));
    }

    public void Dispose()
    {
        if (TryParkForExport(Dispose)) return;
        if (_returnToPool is not { } returnToPool)
        {
            Release();
            return;
        }

        if (Interlocked.CompareExchange(ref _poolState, 2, 0) != 0)
            return;

        GC.SuppressFinalize(this);
        // Disposed by its owner, not abandoned to the finalizer: no collection is needed to get it back. AllocateBuffer
        // charged a pooled buffer its size (pool hit or hipMalloc); without the credit a TensorScope's frees still counted
        // toward a forced collection. Return the device pointer under a fresh wrapper (one lease, one wrapper) so any stale
        // holder of this wrapper stays permanently released even after TryRent reuses the pooled memory.
        DeviceMemoryReclaim.OnDeviceRelease(Volatile.Read(ref _reclaimChargeBytes), TakeReclaimEpoch());
        var lease = Pooled(Handle, Capacity, OwningBackend, returnToPool, _memory.TransferToLease());
        try
        {
            returnToPool(lease);
        }
        catch (Exception)
        {
            // If returning to pool fails for any reason, release directly
            lease.Release();
        }
    }
}

/// <summary>
/// HIP GPU byte buffer wrapper implementing IGpuBuffer.
/// Used for sparse matrix indices (1 byte per group of 4 elements).
/// </summary>
internal sealed class HipGpuByteBuffer : IGpuBuffer, IModelGpuBuffer, IElementTypedByteBuffer
{
    public IntPtr Handle { get; }
    public GpuElementType ElementType { get; private set; } = GpuElementType.Unspecified;
    public int Size => _elementCount >= 0 ? _elementCount : _byteCount;
    private int _elementCount = -1; // set once the bytes are declared elements of a type
    void IElementTypedByteBuffer.DeclareElements(GpuElementType type, int count)
    {
        if (count < 0 || (long)count * GpuElementTypes.SizeInBytes(type) > SizeInBytes)
            throw new ArgumentOutOfRangeException(nameof(count), $"{count} {type} elements do not fit in {SizeInBytes} bytes.");
        ElementType = type;
        _elementCount = count;
    }
    public long SizeInBytes => _byteCount;
    private readonly int _byteCount;
    private int _disposed;
    private DeviceMemoryHold _memory; // see HipGpuBuffer
    void IModelGpuBuffer.AttachModelCharge(ModelGpuMemory.Charge charge) => _memory.AttachModelCharge(charge);
    // The epoch HipMallocReclaiming charged this allocation in, credited back on release (see HipGpuBuffer).
    internal long ReclaimEpoch = -1;

    public HipGpuByteBuffer(IntPtr handle, int size, DeviceMemoryAccount? account = null)
    {
        Handle = handle;
        _byteCount = size;
        _memory.OnAllocated(account, size);
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 1) return;

        _memory.OnFreed();
        DeviceMemoryReclaim.OnDeviceRelease(SizeInBytes, ReclaimEpoch);
        if (Handle != IntPtr.Zero)
        {
            var result = HipNativeBindings.hipFree(Handle);
            if (result != HipError.Success)
            {
                System.Diagnostics.Debug.WriteLine($"hipFree (byte buffer) warning: {result}");
            }
        }
        GC.SuppressFinalize(this);
    }

    ~HipGpuByteBuffer()
    {
        if (Interlocked.Exchange(ref _disposed, 1) == 1 || Handle == IntPtr.Zero) return;
        _memory.OnFreed();
        DeviceMemoryReclaim.OnDeviceFinalized(SizeInBytes, ReclaimEpoch);
        var handle = Handle;
        HipGpuBuffer.PendingFrees.Enqueue(() => HipNativeBindings.hipFree(handle));
    }
}
