// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Metal GPU backend for Apple Silicon - IDirectGpuBackend implementation.

using AiDotNet.Tensors.Helpers;
using System;
using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines.Compilation.Codegen;
using AiDotNet.Tensors.Helpers.Autotune.TunedKernels;
using static AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

/// <summary>
/// Metal GPU backend implementation for Apple Silicon (M1, M2, M3, M4 chips).
/// </summary>
/// <remarks>
/// <para><b>Key Features:</b></para>
/// <list type="bullet">
/// <item>Unified memory architecture - zero-copy CPU/GPU data sharing</item>
/// <item>Metal Performance Shaders (MPS) for optimized BLAS/neural network ops</item>
/// <item>Apple GPU Family 7-9 feature support</item>
/// <item>Efficient compute shader dispatch with optimal threadgroup sizing</item>
/// </list>
/// <para><b>Performance Notes:</b></para>
/// <para>
/// On Apple Silicon, the unified memory eliminates PCIe transfer overhead,
/// making Metal competitive with discrete GPUs for memory-bound workloads.
/// The MPS library provides hand-tuned implementations of common operations.
/// </para>
/// </remarks>
public sealed partial class MetalBackend : IDirectGpuBackend, IFusedAdvancedKernels, ICompressedMomentGpuOptimizerBackend, IAdam8BitWeightDecayBackend, IPixelShuffleBackend, INativeGpuCodegenExecutor, IFusedRowKernelBackend, IDevicePredicatedMaskBackend, IBiasActivationBackend
{
    /// <summary>
    /// Metal MPSGraph has half/bfloat conv support but it's not wired
    /// through IGpuMixedPrecisionConvBackend yet — returns null so the
    /// capability is reported as absent until the Metal adapter lands.
    /// </summary>

    private readonly MetalDevice _device;
    private readonly MetalCommandQueue _commandQueue;
    private readonly MetalShaderLibrary _shaderLibrary;
    private bool _disposed;
    private readonly object _lock = new();

    // Cached pipeline states for common operations
    private readonly ConcurrentDictionary<string, MetalPipelineState> _pipelineCache = new();

    // Pre-compiled kernel libraries
    private IntPtr _elementWiseLibrary;
    private IntPtr _activationLibrary;
    private IntPtr _recurrenceLibrary; // fused recurrence / LM-head kernels (#1464)
    private IntPtr _trigLibrary;
    private IntPtr _reductionLibrary;
    private IntPtr _matrixLibrary;
    private IntPtr _normalizationLibrary;
    private IntPtr _convolutionLibrary;
    private IntPtr _attentionLibrary;
    private IntPtr _optimizerLibrary;
    private IntPtr _lossLibrary;
    private IntPtr _comparisonLibrary;
    private IntPtr _randomLibrary;
    private IntPtr _dotProductLibrary;
    private IntPtr _gatedActivationLibrary;
    private IntPtr _extendedReductionLibrary;
    private IntPtr _fusedLinearLibrary;
    private IntPtr _quantGemmLibrary; // P0: weight-only fused dequant-GEMM (int8/int4/fp8)
    private IntPtr _pagedAttnLibrary; // P1: paged-attention decode
    private IntPtr _flashDecodeLibrary; // P2: fused decode attention (FlashDecoding)
    private IntPtr _iouLibrary;
    private IntPtr _hyperbolicLibrary;
    private IntPtr _octonionLibrary;
    private IntPtr _spectralPerfLibrary;
    private IntPtr _parity210Library;
    private IntPtr _linalgLibrary;
    private IntPtr _fftLibrary;
    private IntPtr _detectionLibrary;
    private IntPtr _annLibrary; // fused ANN kernels (IAnnBackend: IVF / PQ / IVFPQ / HNSW primitives)
    private IntPtr _categoricalLibrary; // categorical sampling (ICategoricalSamplingBackend)
    private IntPtr _geometryLibrary;
    private IntPtr _roiLibrary;
    private IntPtr _audioLibrary;
    private IntPtr _extendedConvLibrary;
    private IntPtr _fusedAdvancedLibrary;
    private IntPtr _residentLibrary;
    private IntPtr _normLibrary;
    // Sparse-op compute kernels (CSR SpMM + SDDMM). Compiled from
    // MetalSparseKernels.Source; the sparse-autograd backward's dB and dA
    // dispatch through here on Apple hardware without touching MPS.
    private IntPtr _sparseLibrary;

    #region Properties

    /// <summary>
    /// Gets whether this backend is available and initialized.
    /// </summary>
    public bool IsAvailable => _device?.IsAvailable == true && !_disposed;

    /// <summary>
    /// Gets the backend name.
    /// </summary>
    public string BackendName => "Metal";
    public TensorDevice DeviceType => TensorDevice.Metal;

    /// <summary>
    /// Gets the GPU device name.
    /// </summary>
    public string DeviceName => _device?.DeviceName ?? "Not Available";

    /// <summary>
    /// Gets the GPU vendor.
    /// </summary>
    public string DeviceVendor => "Apple";

    /// <summary>
    /// Gets the number of compute units (GPU cores).
    /// </summary>
    public int ComputeUnits => _device?.EstimatedGPUCores ?? 0;

    /// <summary>
    /// Gets the total global memory in bytes.
    /// </summary>
    public long GlobalMemoryBytes => (long)(_device?.RecommendedMaxWorkingSetSize ?? 0);

    /// <summary>
    /// Gets the local (shared) memory per workgroup in bytes.
    /// </summary>
    public long LocalMemoryBytes => (long)(_device?.MaxThreadgroupMemoryLength ?? 32768);

    /// <summary>
    /// Issue #285: per-allocation cap from <c>MTLDevice.maxBufferLength</c>.
    /// This is the hard limit Metal enforces on a single
    /// <c>newBufferWithLength:</c> call; it can be substantially smaller
    /// than <see cref="GlobalMemoryBytes"/> (recommendedMaxWorkingSetSize)
    /// on Apple Silicon and discrete-GPU Macs alike. NOTE: a request
    /// smaller than this cap that still fails (e.g. due to fragmentation
    /// or transient memory pressure) returns nil from
    /// <c>newBufferWithLength:</c>, which our wrapper surfaces as a
    /// generic <c>NullReferenceException</c> — translating that into
    /// <see cref="GpuBufferTooLargeException"/> is follow-up work.
    /// </summary>
    public long MaxBufferAllocBytes => (long)(_device?.MaxBufferLength ?? 0);

    public double TheoreticalGflops { get; }

    #endregion

    #region Constructor and Initialization

    /// <summary>
    /// Creates a new Metal backend using the default device.
    /// </summary>
    public MetalBackend() : this(0)
    {
    }

    /// <summary>
    /// Creates a new Metal backend for the specified device index.
    /// </summary>
    /// <param name="deviceIndex">Device index (0 = default device).</param>
    public MetalBackend(int deviceIndex)
    {
        if (!IsPlatformSupported)
        {
            throw new PlatformNotSupportedException("Metal is only available on macOS/iOS");
        }

        _device = new MetalDevice(deviceIndex);
        if (!_device.IsAvailable)
        {
            throw new InvalidOperationException("Failed to initialize Metal device");
        }

        _commandQueue = new MetalCommandQueue(_device);
        _shaderLibrary = new MetalShaderLibrary(_device);

        InitializeKernelLibraries();
    }

    /// <summary>
    /// Initializes pre-compiled kernel libraries for common operations.
    /// </summary>
    private void InitializeKernelLibraries()
    {
        try
        {
            // Compile element-wise operations
            _elementWiseLibrary = _shaderLibrary.CompileLibrary("ElementWise", MetalKernels.ElementWiseKernels + MetalKernels.ElementWisePerfKernels);

            // Compile activation functions
            _activationLibrary = _shaderLibrary.CompileLibrary("Activation", MetalKernels.ActivationKernels);

            // Compile trigonometric functions. Strict floating point: sin / cos / tan reduce their argument exactly
            // and evaluate minimax polynomials, which fast math (reassociation, approximate reciprocal) would undo.
            _trigLibrary = _shaderLibrary.CompileLibrary("Trig", MetalKernels.TrigKernels, requireStrictFloatingPoint: true);

            // Compile reduction operations
            _reductionLibrary = _shaderLibrary.CompileLibrary("Reduction", MetalKernels.ReductionKernels);

            // Compile matrix operations
            _matrixLibrary = _shaderLibrary.CompileLibrary("Matrix", MetalKernels.MatrixKernels);

            // Compile normalization operations
            _normalizationLibrary = _shaderLibrary.CompileLibrary("Normalization", MetalKernels.NormalizationKernels);

            // Compile convolution operations
            _convolutionLibrary = _shaderLibrary.CompileLibrary("Convolution", MetalKernels.ConvolutionKernels);

            // Compile attention operations
            _attentionLibrary = _shaderLibrary.CompileLibrary("Attention", MetalKernels.AttentionKernels);

            // Compile optimizer operations
            _optimizerLibrary = _shaderLibrary.CompileLibrary("Optimizer", MetalKernels.OptimizerKernels);

            // Compile loss function operations
            _lossLibrary = _shaderLibrary.CompileLibrary("Loss", MetalKernels.LossKernels);

            // Compile comparison operations
            _comparisonLibrary = _shaderLibrary.CompileLibrary("Comparison", MetalKernels.ComparisonKernels);

            // Compile random operations
            _randomLibrary = _shaderLibrary.CompileLibrary("Random", MetalKernels.RandomKernels);

            // Compile dot product operations
            _dotProductLibrary = _shaderLibrary.CompileLibrary("DotProduct", MetalKernels.DotProductKernels);

            // Compile hyperbolic geometry operations
            _hyperbolicLibrary = _shaderLibrary.CompileLibrary("Hyperbolic", MetalKernels.HyperbolicKernels);

            // Compile octonion algebra operations
            _octonionLibrary = _shaderLibrary.CompileLibrary("Octonion", MetalKernels.OctonionKernels);

            // Compile fused recurrence / LM-head kernels (#1464)
            _recurrenceLibrary = _shaderLibrary.CompileLibrary("Recurrence", MetalRecurrenceKernels.Source);
        }
        catch (Exception ex)
        {
            // Log but don't fail - kernels will be compiled on-demand
            System.Diagnostics.Debug.WriteLine($"Metal kernel pre-compilation warning: {ex.Message}");
        }

        // Compile Issue #160 spectral perf kernels independently so a failure here does not
        // prevent the following (unrelated) libraries from being compiled.
        try
        {
            _spectralPerfLibrary = _shaderLibrary.CompileLibrary("SpectralPerf", MetalKernels.SpectralPerfKernels);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal SpectralPerf pre-compilation warning: {ex.Message}");
        }

        // The gated activations (GLU family) and the extended reductions / shape ops (eye, one-hot, outer product) the
        // IDirectGpuBackend fused surface dispatches. Their sources existed but no library compiled them, so every one of
        // those ops failed with "function not found" on a Mac.
        try
        {
            _gatedActivationLibrary = _shaderLibrary.CompileLibrary("GatedActivation", MetalKernels.GatedActivationKernels);
            _extendedReductionLibrary = _shaderLibrary.CompileLibrary("ExtendedReduction", MetalKernels.ExtendedReductionKernels);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal GatedActivation/ExtendedReduction pre-compilation warning: {ex.Message}");
        }

        try
        {
            _fusedLinearLibrary = _shaderLibrary.CompileLibrary("FusedLinear", MetalKernels.FusedLinearKernels);
            _quantGemmLibrary = _shaderLibrary.CompileLibrary("QuantGemm", MetalKernels.QuantGemmKernels);
            _pagedAttnLibrary = _shaderLibrary.CompileLibrary("PagedAttention", MetalKernels.PagedAttentionKernels);
            _flashDecodeLibrary = _shaderLibrary.CompileLibrary("FlashDecode", MetalKernels.FlashDecodeKernels);
            CompileServingDecodeLibrary();
            CompileQuantizedGemvLibrary();
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal FusedLinear pre-compilation warning: {ex.Message}");
        }

        try
        {
            _fusedAdvancedLibrary = _shaderLibrary.CompileLibrary("FusedAdvancedKernels", MetalFusedAdvancedKernels.Source);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal fused-advanced pre-compilation warning: {ex.Message}");
            _fusedAdvancedLibrary = IntPtr.Zero;
        }

        try
        {
            _residentLibrary = _shaderLibrary.CompileLibrary("Resident", MetalResidentKernels.Source);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal resident-kernel pre-compilation warning: {ex.Message}");
            _residentLibrary = IntPtr.Zero;
        }

        // The deterministic global-norm clip (DeterministicNormKernels): integer arithmetic, the same bits as every
        // other backend.
        try
        {
            _normLibrary = _shaderLibrary.CompileLibrary("DeterministicNorm",
                DeterministicNormKernels.Source(DeterministicNormKernels.Dialect.Metal), requireStrictFloatingPoint: true);
        }
        catch (InvalidOperationException ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal deterministic-norm pre-compilation warning: {ex.Message}");
            _normLibrary = IntPtr.Zero;
        }

        // Tuned-kernel registry variants and split references (#1116). Without it every tuned slot runs its reference.
        try
        {
            _tunedRowLibrary = _shaderLibrary.CompileLibrary(TunedRowLibraryName, MetalTunedRowKernels.GetSource());
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal tuned-row pre-compilation warning: {ex.Message}");
            _tunedRowLibrary = IntPtr.Zero;
        }

        try
        {
            _iouLibrary = _shaderLibrary.CompileLibrary("IoULoss", MetalKernels.IoULossKernels);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal IoULoss pre-compilation warning: {ex.Message}");
        }

        // Sparse compute kernels (CSR SpMM + SDDMM) — Metal-native replacement
        // for the previous CPU download-compute-upload stub in MetalBackend.Sparse.CsrSpMM,
        // plus the SDDMM primitive the tape-aware sparse-autograd backward needs.
        // Optional: if compilation fails, callers fall back to the CPU / MPS tiers.
        try
        {
            _sparseLibrary = _shaderLibrary.CompileLibrary("Sparse",
                MetalSparseKernels.Source);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal Sparse pre-compilation warning: {ex.Message}");
            _sparseLibrary = IntPtr.Zero;
        }

        // Parity-210 hot-path kernels — same function surface as CUDA/HIP.
        try
        {
            // Strict floating point: p210_log1p's (u - 1) correction and the special-value checks in the
            // math helpers are exactly what fast math is allowed to fold away.
            _parity210Library = _shaderLibrary.CompileLibrary("Parity210",
                MetalParity210Kernels.Source, requireStrictFloatingPoint: true);
        }
        catch (Exception ex)
        {
            // Parity-210 library is optional; CPU fallback via CpuEngine inheritance stays intact.
            System.Diagnostics.Debug.WriteLine($"Metal Parity-210 pre-compilation warning: {ex.Message}");
            _parity210Library = IntPtr.Zero;
        }

        // Linalg decomposition kernels (#211 moat #2).
        try
        {
            _linalgLibrary = _shaderLibrary.CompileLibrary("Linalg",
                MetalLinalgKernels.Source);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal Linalg pre-compilation warning: {ex.Message}");
            _linalgLibrary = IntPtr.Zero;
        }

        // Vision detection kernels (#217). IDetectionBackend dispatch.
        try
        {
            _detectionLibrary = _shaderLibrary.CompileLibrary("Detection",
                MetalDetectionKernels.Source);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal Detection pre-compilation warning: {ex.Message}");
            _detectionLibrary = IntPtr.Zero;
        }

        // Fused ANN kernels. IAnnBackend dispatch (IVF / PQ / IVFPQ / HNSW primitives).
        // Supply-chain-clean replacement for FaissNet/MKL; optional — on compile
        // failure IAnnBackend calls throw and the engine falls back to AnnPrimitives.
        try
        {
            _annLibrary = _shaderLibrary.CompileLibrary("Ann", MetalAnnKernels.Source);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal ANN pre-compilation warning: {ex.Message}");
            _annLibrary = IntPtr.Zero;
        }

        // Categorical sampling. Its OWN library rather than a shared one: a compile failure here
        // must not take unrelated kernels down with it, and this kernel is the only one whose
        // correctness depends on compensated (non-reassociated) float arithmetic. On failure the
        // engine keeps using CpuEngine.TensorCategoricalSample.
        try
        {
            // requireStrictFloatingPoint: this kernel carries its sum in a compensated two-float
            // expansion because MSL has no double, and fast math would reassociate the compensation
            // terms to zero. If this runtime cannot be told to disable fast math, compilation fails
            // and the route is NOT advertised — the engine keeps the managed sampler rather than
            // sampling at silently reduced precision.
            _categoricalLibrary = _shaderLibrary.CompileLibrary(
                "Categorical", MetalCategoricalKernels.Source, requireStrictFloatingPoint: true);
        }
        catch (OutOfMemoryException)
        {
            // Process-level resource problem; do NOT silently downgrade.
            throw;
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal categorical pre-compilation warning: {ex.Message}");
            _categoricalLibrary = IntPtr.Zero;
        }

        // Geometry / sampling kernels (#217). IGeometryBackend dispatch.
        try
        {
            _geometryLibrary = _shaderLibrary.CompileLibrary("Geometry",
                MetalGeometryKernels.Source);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal Geometry pre-compilation warning: {ex.Message}");
            _geometryLibrary = IntPtr.Zero;
        }

        // RoI family (#217 tail). IRoiBackend dispatch.
        try
        {
            _roiLibrary = _shaderLibrary.CompileLibrary("Roi", MetalRoiKernels.Source);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal RoI pre-compilation warning: {ex.Message}");
            _roiLibrary = IntPtr.Zero;
        }

        // Audio primitives (#217 tail). IAudioBackend dispatch.
        try
        {
            _audioLibrary = _shaderLibrary.CompileLibrary("Audio", MetalAudioKernels.Source);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal Audio pre-compilation warning: {ex.Message}");
            _audioLibrary = IntPtr.Zero;
        }

        // #775 extended conv/pool/interp/mesh/splat kernels. Per-family capability interfaces
        // (ITrilinearInterpolationKernels et al.) dispatch here; see MetalBackend.ExtendedConv.cs.
        try
        {
            _extendedConvLibrary = _shaderLibrary.CompileLibrary("ExtendedConv", MetalExtendedConvKernels.Source);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal ExtendedConv pre-compilation warning: {ex.Message}");
            _extendedConvLibrary = IntPtr.Zero;
        }

        // Parity-212 FFT kernels — custom radix-2 Cooley-Tukey (no external
        // FFT library). Optional in the same sense as Parity-210: if the
        // library fails to compile, IFftBackend.LaunchFft throws and the
        // Fft module falls back to CPU.
        try
        {
            _fftLibrary = _shaderLibrary.CompileLibrary("Fft212", MetalFftKernels.Source);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal FFT pre-compilation warning: {ex.Message}");
            _fftLibrary = IntPtr.Zero;
        }
    }

    /// <summary>
    /// Gets or creates a pipeline state for a kernel.
    /// </summary>
    private MetalPipelineState GetPipeline(string libraryName, IntPtr library, string kernelName)
    {
        var cacheKey = $"{libraryName}::{kernelName}";

        return _pipelineCache.GetOrAdd(cacheKey, _ =>
        {
            var function = _shaderLibrary.GetFunction(library, kernelName);
            try
            {
                var state = _shaderLibrary.CreatePipelineState(function);
                // Names the pipeline in the launch journal (#996).
                GpuKernelDiagnostics.RegisterKernelName(state.Handle, libraryName + ":" + kernelName);
                return state;
            }
            finally
            {
                Release(function);
            }
        });
    }

    /// <summary>
    /// Like <see cref="GetPipeline"/> but returns <c>null</c> instead of throwing when the kernel is missing or
    /// fails to compile into a pipeline. Used by capability gates (e.g. <see cref="Fp16Im2colAvailable"/>) that
    /// must report honestly whether a specific kernel is actually available before dispatching it. On success the
    /// pipeline is cached so a following <see cref="GetPipeline"/> for the same kernel reuses it. (GetOrAdd does
    /// not cache a throwing factory, so a failed probe leaves the cache clean for a later retry.)
    /// </summary>
    private MetalPipelineState? TryGetPipeline(string libraryName, IntPtr library, string kernelName)
    {
        if (library == IntPtr.Zero) return null;
        try
        {
            return GetPipeline(libraryName, library, kernelName);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Metal pipeline '{kernelName}' unavailable: {ex.Message}");
            return null;
        }
    }

    #endregion

    #region Memory Management

    /// <summary>
    /// Allocates a GPU buffer and uploads data.
    /// </summary>
    public IGpuBuffer AllocateBuffer([ReadOnlyOperand] float[] data)
    {
        if (data is not null && ModelGpuMemory.For(this) is { } modelMemory)
        {
            using var admission = modelMemory.Begin(BufferAllocationDiagnostics.Primitive32Bytes(data));
            return admission.Complete(AllocateBuffer(data));
        }
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest && data is not null)
        {
            using var request = BufferAllocationDiagnostics.Begin("Metal", (long)data.Length * sizeof(float));
            return request.Complete(AllocateBuffer(data));
        }
        ThrowIfDisposed();

        if (data is null || data.Length == 0)
        {
            throw new ArgumentException("Data cannot be null or empty", nameof(data));
        }
        // Issue #285: per-allocation cap check.
        GpuBufferSizeGuard.EnsureFits("Metal", (long)data.Length * sizeof(float), MaxBufferAllocBytes, DeviceName);
        InferenceWorkspaceDemandScope.BeforeAllocation(this, data.Length);

        GpuLaunchProbe.OnUpload(data, sizeof(float), GpuBackendType.Metal);

        return MetalGpuBuffer.Create(_device, data, this);
    }

    /// <summary>
    /// Allocates a zero-initialized GPU buffer.
    /// </summary>
    /// <inheritdoc/>
    // Every buffer is a 4-byte-word allocation. Doubles are held two words each, low word first: MSL has no 64-bit
    // float, and the double kernels compute on the words in integer arithmetic (MetalBackend.Float64). The 8- and
    // 16-bit types and Int64 are held as bytes in whole words and computed by the packed kernels
    // (GpuPackedKernelSource).
    public bool SupportsElementType(GpuElementType type)
        => type is GpuElementType.Float32 or GpuElementType.Int32 or GpuElementType.Float64
           || GpuPackedKernelSource.Computes(type);

    /// <inheritdoc/>
    public IGpuBuffer AllocateBuffer(int size, GpuElementType type) => GpuTypedAllocation.Allocate(this, size, type);

    public IGpuBuffer AllocateBuffer(int size) => AllocateBufferCore(size, zeroInitialize: true);

    internal IGpuBuffer AllocateBufferCore(int size, bool zeroInitialize)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)size * sizeof(float), (this, size, zeroInitialize),
                static state => state.Item1.AllocateBufferCore(state.Item2, state.Item3));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("Metal", (long)size * sizeof(float), (this, size, zeroInitialize),
                static state => state.Item1.AllocateBufferCore(state.Item2, state.Item3));
        ThrowIfDisposed();

        if (size <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(size), "Size must be positive");
        }
        // Issue #285: per-allocation cap check.
        GpuBufferSizeGuard.EnsureFits("Metal", (long)size * sizeof(float), MaxBufferAllocBytes, DeviceName);
        InferenceWorkspaceDemandScope.BeforeAllocation(this, size);


        return MetalGpuBuffer.Create(_device, size, zeroInitialize, this);
    }

    /// <summary>
    /// Downloads GPU buffer contents to CPU.
    /// </summary>
    public float[] DownloadBuffer(IGpuBuffer buffer)
    {
        ThrowIfDisposed();

        if (buffer is not MetalGpuBuffer metalBuffer)
        {
            throw new ArgumentException("Buffer must be a MetalGpuBuffer", nameof(buffer));
        }
        GpuFloatLayout.Require(buffer, nameof(DownloadBuffer));
        GpuLaunchProbe.OnReadback((long)buffer.Size * sizeof(float), GpuBackendType.Metal);

        var result = new float[buffer.Size];
        metalBuffer.CopyTo(result);
        return result;
    }

    /// <summary>
    /// Downloads GPU buffer contents to existing CPU array.
    /// </summary>
    public void DownloadBuffer(IGpuBuffer buffer, float[] destination)
    {
        ThrowIfDisposed();
        if (buffer is null) throw new ArgumentNullException(nameof(buffer));
        if (destination is null) throw new ArgumentNullException(nameof(destination));

        if (buffer is not MetalGpuBuffer metalBuffer)
        {
            throw new ArgumentException("Buffer must be a MetalGpuBuffer", nameof(buffer));
        }
        GpuFloatLayout.Require(buffer, nameof(DownloadBuffer));
        if (metalBuffer.Handle == IntPtr.Zero && metalBuffer.Size > 0)
            throw new ObjectDisposedException(nameof(buffer));
        if (destination.Length < metalBuffer.Size)
            throw new ArgumentException("Destination array is too small.", nameof(destination));
        if (metalBuffer.Size == 0) return;
        GpuLaunchProbe.OnReadback((long)buffer.Size * sizeof(float), GpuBackendType.Metal);

        metalBuffer.CopyTo(destination);
    }

    /// <summary>
    /// Downloads raw bytes from a GPU byte buffer.
    /// </summary>
    public byte[] DownloadByteBuffer(IGpuBuffer buffer, int byteCount)
    {
        ThrowIfDisposed();

        if (buffer is not MetalGpuBuffer metalBuffer)
        {
            throw new ArgumentException("Buffer must be a MetalGpuBuffer", nameof(buffer));
        }
        if (byteCount < 0)
            throw new ArgumentOutOfRangeException(nameof(byteCount), "Byte count must be non-negative.");
        if (byteCount > metalBuffer.SizeInBytes)
            throw new ArgumentException($"Requested byte count ({byteCount}) exceeds buffer capacity ({metalBuffer.SizeInBytes}).", nameof(byteCount));
        GpuLaunchProbe.OnReadback(byteCount, GpuBackendType.Metal);

        var result = new byte[byteCount];
        if (byteCount > 0)
            metalBuffer.CopyBytesTo(result, 0, byteCount);
        return result;
    }

    /// <summary>
    /// Uploads raw bytes into an existing GPU byte buffer.
    /// </summary>
    public void UploadByteBuffer(IGpuBuffer buffer, byte[] data)
    {
        ThrowIfDisposed();

        if (data is null)
            throw new ArgumentNullException(nameof(data));
        if (buffer is not MetalGpuBuffer metalBuffer)
        {
            throw new ArgumentException("Buffer must be a MetalGpuBuffer", nameof(buffer));
        }
        if (data.LongLength > metalBuffer.SizeInBytes)
            throw new ArgumentException($"Host data ({data.Length} bytes) exceeds buffer capacity ({metalBuffer.SizeInBytes} bytes).", nameof(data));
        GpuLaunchProbe.OnUpload(data, sizeof(byte), GpuBackendType.Metal);

        if (data.Length > 0)
            metalBuffer.CopyBytesFrom(data, 0, data.Length);
    }

    /// <summary>
    /// Uploads CPU array data to a GPU buffer.
    /// </summary>
    public void UploadToBuffer(IGpuBuffer buffer, float[] source)
    {
        ThrowIfDisposed();

        if (buffer is not MetalGpuBuffer metalBuffer)
        {
            throw new ArgumentException("Buffer must be a MetalGpuBuffer", nameof(buffer));
        }

        metalBuffer.CopyFrom(source);
    }

    /// <summary>
    /// Copies data between GPU buffers.
    /// </summary>
    public void Copy(IGpuBuffer source, int srcOffset, IGpuBuffer destination, int destOffset, int size)
    {
        ThrowIfDisposed();

        if (source is not MetalGpuBuffer srcBuffer || destination is not MetalGpuBuffer destBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        // Offsets and size count elements of the buffers' type. The float kernel below moves one 4-byte word an
        // element; a buffer of doubles (two words each) is copied by the word kernel, its range checked in doubles.
        // A 1- or 2-byte element shares its word with its neighbours (and a blit moves multiples of four bytes), so
        // those ranges are moved by the packed copy kernel, which rewrites only the elements asked for.
        int elementBytes = GpuCopyLayout.CheckedElementBytes(source, srcOffset, destination, destOffset, size, nameof(Copy));
        bool sameStorage = ReferenceEquals(srcBuffer, destBuffer) || srcBuffer.Handle == destBuffer.Handle;
        // A range copied onto itself moves nothing.
        if (size == 0 || (sameStorage && srcBuffer.ByteOffset == destBuffer.ByteOffset && srcOffset == destOffset)) return;
        if (elementBytes == sizeof(byte) || elementBytes == sizeof(ushort))
        {
            if (sameStorage)
            {
                // Through a scratch the size of the range, not of the buffer (the launch would otherwise separate the
                // two arguments by copying the whole destination): the first pass reads the source before an
                // overlapping write, the second rewrites only the requested elements.
                int words = (int)(((long)size * elementBytes + sizeof(uint) - 1) / sizeof(uint));
                using var scratch = AllocateIntBuffer(words);
                GpuPackedCompute.Copy(LaunchPacked, srcBuffer, srcOffset, scratch, 0, size, elementBytes);
                GpuPackedCompute.Copy(LaunchPacked, scratch, 0, destBuffer, destOffset, size, elementBytes);
                return;
            }

            GpuPackedCompute.Copy(LaunchPacked, srcBuffer, srcOffset, destBuffer, destOffset, size, elementBytes);
            return;
        }

        if (elementBytes != sizeof(float) && elementBytes != sizeof(double))
            throw new NotSupportedException($"{nameof(Copy)} on Metal copies 4- or 8-byte elements, not {source.ElementType} ({elementBytes} bytes).");
        if (elementBytes == sizeof(double))
        {
            if (size > 0) CopyFloat64(srcBuffer, srcOffset, destBuffer, destOffset, size);
            return;
        }

        if (size == 0) return;

        // Use element-wise copy kernel
        var pipeline = GetPipeline("ElementWise", _elementWiseLibrary, "copy_buffer");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(size);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(srcBuffer, 0);
        encoder.SetBuffer(destBuffer, 1);
        encoder.SetBytes((uint)size, 2);
        encoder.SetBytes((uint)srcOffset, 3);
        encoder.SetBytes((uint)destOffset, 4);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    /// <summary>
    /// Allocates a byte buffer for sparse indices.
    /// </summary>
    // This backend serves byte buffers from its float allocations; the tag says the bytes are raw, not floats.
    public IGpuBuffer AllocateByteBuffer(int size) => GpuBufferTyping.TagRaw(AllocateByteBufferCore(size));

    private IGpuBuffer AllocateByteBufferCore(int size)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)size * sizeof(byte), (this, size),
                static state => state.Item1.AllocateByteBufferCore(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("Metal", (long)size * sizeof(byte), (this, size),
                static state => state.Item1.AllocateByteBufferCore(state.Item2));
        ThrowIfDisposed();

        if (size <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(size), "Size must be positive");
        }

        // For byte buffers, we allocate as floats and use size/4. Round up
        // in long-space first (size could be near int.MaxValue and `size + 3`
        // would overflow if done in int), then check the actual allocation
        // bytes against the cap.
        long floatSizeLong = ((long)size + 3) / 4;
        long actualBytes = floatSizeLong * sizeof(float);
        GpuBufferSizeGuard.EnsureFits("Metal", actualBytes, MaxBufferAllocBytes, DeviceName);
        // After the cap check, the float-count is guaranteed to fit in int
        // (because actualBytes <= MaxBufferAllocBytes <= long.MaxValue and
        // floatSizeLong * 4 <= int.MaxValue when actualBytes is reasonable).
        return MetalGpuBuffer.Create(_device, checked((int)floatSizeLong), zeroInitialize: true, owner: this);
    }

    /// <summary>
    /// Allocates an integer buffer.
    /// </summary>
    // Int buffers share the float allocation paths (same width); the tag is what tells a reader the bits are int32.
    public IGpuBuffer AllocateIntBuffer(int size) => GpuBufferTyping.Tag(AllocateIntBufferCore(size), GpuElementType.Int32);

    private IGpuBuffer AllocateIntBufferCore(int size)
    {
        if (ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            return BufferAllocationDiagnostics.Observe("Metal", (long)size * sizeof(float), (this, size),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        ThrowIfDisposed();

        if (size <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(size), "Size must be positive");
        }
        GpuBufferSizeGuard.EnsureFits("Metal", (long)size * sizeof(int), MaxBufferAllocBytes, DeviceName);

        // Metal can store int32 in the same buffer format as float32
        return MetalGpuBuffer.Create(_device, size, zeroInitialize: true, owner: this);
    }

    /// <summary>
    /// Allocates an integer buffer with initial data.
    /// </summary>
    /// <inheritdoc/>
    public void UploadIntBufferInPlace(int[] data, IGpuBuffer buffer)
    {
        ThrowIfDisposed();
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (buffer is not MetalGpuBuffer metalBuffer)
            throw new ArgumentException("Buffer is not a MetalGpuBuffer.", nameof(buffer));
        if (data.Length > metalBuffer.Size)
            throw new ArgumentException($"Host data ({data.Length}) exceeds buffer capacity ({metalBuffer.Size}).", nameof(data));
        if (data.Length == 0) return;
        GpuLaunchProbe.OnUpload(data, sizeof(int), GpuBackendType.Metal);

        var packed = new float[data.Length];
        for (int i = 0; i < data.Length; i++)
            packed[i] = Int32BitsToSingleCompat(data[i]);
        metalBuffer.CopyFrom(packed, 0, packed.Length);
    }

    /// <inheritdoc/>
    public void UploadBufferInPlace([ReadOnlyOperand] float[] data, IGpuBuffer buffer)
    {
        ThrowIfDisposed();
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (buffer is not MetalGpuBuffer metalBuffer)
            throw new ArgumentException("Buffer is not a MetalGpuBuffer.", nameof(buffer));
        if (data.Length > metalBuffer.Size)
            throw new ArgumentException($"Host data ({data.Length}) exceeds buffer capacity ({metalBuffer.Size}).", nameof(data));
        if (data.Length == 0) return;
        GpuLaunchProbe.OnUpload(data, sizeof(float), GpuBackendType.Metal);
        metalBuffer.CopyFrom(data, 0, data.Length);
    }

    // Int buffers share the float allocation paths (same width); the tag is what tells a reader the bits are int32.
    public IGpuBuffer AllocateIntBuffer(int[] data) => GpuBufferTyping.Tag(AllocateIntBufferCore(data), GpuElementType.Int32);

    private IGpuBuffer AllocateIntBufferCore(int[] data)
    {
        if (data is not null && ModelGpuMemory.For(this) is { } modelMemory)
            return modelMemory.Allocate((long)data.Length * sizeof(float), (this, data),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest && data is not null)
            return BufferAllocationDiagnostics.Observe("Metal", (long)data.Length * sizeof(float), (this, data),
                static state => state.Item1.AllocateIntBufferCore(state.Item2));
        ThrowIfDisposed();

        if (data is null || data.Length == 0)
        {
            throw new ArgumentException("Data cannot be null or empty", nameof(data));
        }
        GpuBufferSizeGuard.EnsureFits("Metal", (long)data.Length * sizeof(int), MaxBufferAllocBytes, DeviceName);
        GpuLaunchProbe.OnUpload(data, sizeof(int), GpuBackendType.Metal);

        var floatData = new float[data.Length];
        Buffer.BlockCopy(data, 0, floatData, 0, checked(data.Length * sizeof(int)));

        return MetalGpuBuffer.Create(_device, floatData, this);
    }

    /// <summary>
    /// .NET Framework compatible implementation of BitConverter.Int32BitsToSingle.
    /// </summary>
    private static unsafe float Int32BitsToSingleCompat(int value)
    {
        return *(float*)&value;
    }

    /// <summary>
    /// .NET Framework compatible implementation of BitConverter.SingleToInt32Bits.
    /// </summary>
    private static unsafe int SingleToInt32BitsCompat(float value)
    {
        return *(int*)&value;
    }

    #endregion

    #region GEMM Operations

    /// <summary>
    /// General matrix multiplication: C = alpha * A * B + beta * C
    /// </summary>
    /// <inheritdoc/>
    public void MatMulTransposed(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
        ThrowIfDisposed();
        // The matmul_tiled_transposed kernel writes C unconditionally
        // (no β·C blend). Fail fast on β != 0 rather than silently
        // discarding the existing C contents.
        if (Math.Abs(beta) > 1e-7f)
            throw new NotSupportedException(
                "Metal MatMulTransposed currently supports only beta == 0. " +
                "For beta != 0, route through TensorMatMul(A, Transpose(B)).");
        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer || C is not MetalGpuBuffer cBuffer)
            throw new ArgumentException("Buffers must be MetalGpuBuffer");

        if (TryServingDecodeGemv(A, B, C, M, N, K, transB: true, alpha, beta))
            return;

        // Custom tiled kernel that reads B with the [N, K] → Bᵀ index pattern.
        // Skips the materialized transpose copy that the generic Gemm + a
        // separate transpose dispatch would do.
        DispatchTiledMatmul("matmul_tiled_transposed", aBuffer, bBuffer, cBuffer, M, N, K);

        if (Math.Abs(alpha - 1.0f) > 1e-7f)
            Scale(cBuffer, cBuffer, alpha, M * N);
        // beta-blend with prior C contents not implemented for the transposed
        // path yet; callers that need beta!=0 fall back through the generic
        // Gemm + materialize-transpose path. (Not wired here; CPU dispatcher
        // handles that case via TensorMatMul(a, transpose(b))).
    }

    public void Gemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer || C is not MetalGpuBuffer cBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        if (TryServingDecodeGemv(A, B, C, M, N, K, transB: false, alpha, beta))
            return;

        // C = alpha * A * B + beta * C in one pass (FusedGemm's gemm_epilogue); the plain product keeps matmul_tiled.
        if (alpha == 1.0f && beta == 0.0f)
            DispatchTiledMatmul("matmul_tiled", aBuffer, bBuffer, cBuffer, M, N, K);
        else
            DispatchGemmEpilogue(aBuffer, bBuffer, null, cBuffer, M, N, K, GemmActivation.None, alpha, beta, 0f);
    }

    /// <summary>Edge of the square tile <c>matmul_tiled</c> and <c>matmul_tiled_transposed</c> use (TILE_SIZE in the MSL).</summary>
    private const int MatmulTile = 16;

    /// <summary>
    /// Launches one of the tiled matmul kernels. Both take their A and B tiles as <c>[[threadgroup(0)]]</c> /
    /// <c>[[threadgroup(1)]]</c> arguments, which Metal sizes only through setThreadgroupMemoryLength: without it the
    /// tiles have no storage and every output read back as 0 (first run on an Apple GPU, the macOS CI lane). The kernels
    /// index their tiles by TILE_SIZE, so the threadgroup is exactly TILE_SIZE x TILE_SIZE, never the shrunken shape a
    /// generic 2D dispatch could pick.
    /// </summary>
    private void DispatchTiledMatmul(string kernel, MetalGpuBuffer a, MetalGpuBuffer b, MetalGpuBuffer c, int M, int N, int K)
    {
        if (M <= 0 || N <= 0) return;
        var pipeline = GetPipeline("Matrix", _matrixLibrary, kernel);
        if (pipeline.MaxTotalThreadsPerThreadgroup < MatmulTile * MatmulTile)
            throw new GpuCapabilityUnavailableException(
                $"Metal {kernel} needs {MatmulTile * MatmulTile} threads per threadgroup; this pipeline allows {pipeline.MaxTotalThreadsPerThreadgroup}.");
        const uint tileBytes = MatmulTile * MatmulTile * sizeof(float);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(a, 0);
        encoder.SetBuffer(b, 1);
        encoder.SetBuffer(c, 2);
        encoder.SetBytes((uint)M, 3);
        encoder.SetBytes((uint)N, 4);
        encoder.SetBytes((uint)K, 5);
        encoder.SetThreadgroupMemoryLength(tileBytes, 0);
        encoder.SetThreadgroupMemoryLength(tileBytes, 1);
        encoder.DispatchThreadgroups(
            new MTLSize((ulong)((N + MatmulTile - 1) / MatmulTile), (ulong)((M + MatmulTile - 1) / MatmulTile), 1),
            new MTLSize(MatmulTile, MatmulTile, 1));
    }

    /// <summary>
    /// Matrix multiplication with new output buffer: C = A * B
    /// </summary>
    public IGpuBuffer MatMul(IGpuBuffer A, IGpuBuffer B, int M, int N, int K)
    {
        ThrowIfDisposed();

        var C = AllocateBuffer(M * N);
        Gemm(A, B, C, M, N, K);
        return C;
    }

    /// <summary>
    /// Batched matrix multiplication for many small matrices.
    /// </summary>
    public void BatchedGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, int batchCount, float alpha = 1.0f, float beta = 0.0f)
    {
        // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
        using var autocast = _gemmAutocast.Round(this, ref A, (long)batchCount * M * K, ref B, (long)batchCount * K * N);
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer || C is not MetalGpuBuffer cBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        var pipeline = GetPipeline("Matrix", _matrixLibrary, "batch_matmul");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate3DDispatch(N, M, batchCount);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);
        encoder.SetBuffer(bBuffer, 1);
        encoder.SetBuffer(cBuffer, 2);
        encoder.SetBytes((uint)batchCount, 3);
        encoder.SetBytes((uint)M, 4);
        encoder.SetBytes((uint)N, 5);
        encoder.SetBytes((uint)K, 6);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    #endregion

    #region Broadcast Operations

    /// <summary>
    /// Adds a bias vector to each row of a matrix.
    /// </summary>
    public void BiasAdd(IGpuBuffer A, IGpuBuffer bias, IGpuBuffer C, int M, int N)
    {
        ThrowIfDisposed();

        // For each row i: C[i,j] = A[i,j] + bias[j]
        BroadcastAddLastAxis(A, bias, C, M, N);
    }

    /// <summary>
    /// Adds bias to Conv2D output in NCHW format.
    /// </summary>
    public void Conv2DBiasAdd(IGpuBuffer output, IGpuBuffer bias, int batch, int channels, int spatialSize)
    {
        ThrowIfDisposed();

        if (output is not MetalGpuBuffer outBuffer || bias is not MetalGpuBuffer biasBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        // For NCHW: bias[c] across every [b, c, h*w] position. This used broadcast_add_last, which adds B[j] for the
        // SPATIAL index j: it read the bias by pixel, past its end once H*W exceeded the channel count.
        int total = batch * channels * spatialSize;
        if (total <= 0) return;
        var pipeline = GetPipeline("ElementWise", _elementWiseLibrary, "conv2d_bias_add");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(total);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(outBuffer, 0);
        encoder.SetBuffer(biasBuffer, 1);
        encoder.SetBytes((uint)total, 2);
        encoder.SetBytes((uint)channels, 3);
        encoder.SetBytes((uint)spatialSize, 4);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    /// <summary>
    /// Broadcast multiply along last axis: C[i,j] = A[i,j] * B[j]
    /// </summary>
    public void BroadcastMultiplyLastAxis(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int outerSize, int innerSize)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer || C is not MetalGpuBuffer cBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        var pipeline = GetPipeline("ElementWise", _elementWiseLibrary, "broadcast_mul_last");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate2DDispatch(innerSize, outerSize);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);
        encoder.SetBuffer(bBuffer, 1);
        encoder.SetBuffer(cBuffer, 2);
        encoder.SetBytes((uint)outerSize, 3);
        encoder.SetBytes((uint)innerSize, 4);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    /// <summary>
    /// Broadcast multiply along first axis: C[i,j] = A[i,j] * B[i]
    /// </summary>
    public void BroadcastMultiplyFirstAxis(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int outerSize, int innerSize)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer || C is not MetalGpuBuffer cBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        // For first axis broadcast: C[i,j] = A[i,j] * B[i]
        // We can use the same kernel but swap dimensions
        var pipeline = GetPipeline("ElementWise", _elementWiseLibrary, "broadcast_mul_first");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate2DDispatch(innerSize, outerSize);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);
        encoder.SetBuffer(bBuffer, 1);
        encoder.SetBuffer(cBuffer, 2);
        encoder.SetBytes((uint)outerSize, 3);
        encoder.SetBytes((uint)innerSize, 4);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    /// <summary>
    /// Broadcast add along last axis: C[i,j] = A[i,j] + B[j]
    /// </summary>
    private void BroadcastAddLastAxis(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int outerSize, int innerSize)
    {
        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer || C is not MetalGpuBuffer cBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        var pipeline = GetPipeline("ElementWise", _elementWiseLibrary, "broadcast_add_last");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate2DDispatch(innerSize, outerSize);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);
        encoder.SetBuffer(bBuffer, 1);
        encoder.SetBuffer(cBuffer, 2);
        encoder.SetBytes((uint)outerSize, 3);
        encoder.SetBytes((uint)innerSize, 4);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    #endregion

    #region Dot Product Operations

    public void DotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result, int size)
    {
        ThrowIfDisposed();
        if (a is not MetalGpuBuffer aBuffer || b is not MetalGpuBuffer bBuffer || result is not MetalGpuBuffer resultBuffer)
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        if (size <= 0)
        {
            // Zero result for empty input
            Scale(result, result, 0f, Math.Max(1, result.Size));
            return;
        }
        if (size > a.Size) throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds buffer A length ({a.Size}).");
        if (size > b.Size) throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds buffer B length ({b.Size}).");

        uint threadgroupSize = 256;
        uint numGroups = (uint)Math.Min((size + threadgroupSize - 1) / threadgroupSize, 256);

        // Pass 1: compute partial dot products per threadgroup
        using var partialBuf = AllocateBuffer((int)numGroups);
        var partialBuffer = (MetalGpuBuffer)partialBuf;

        var pipeline = GetPipeline("DotProduct", _dotProductLibrary, "dot_product");
        using (var encoder = _commandQueue.CreateScopedComputeEncoder())
        {
            encoder.SetPipelineState(pipeline.Handle);
            encoder.SetBuffer(aBuffer, 0);
            encoder.SetBuffer(bBuffer, 1);
            encoder.SetBuffer(partialBuffer, 2);
            encoder.SetBytes((uint)size, 3);
            encoder.SetThreadgroupMemoryLength(threadgroupSize * sizeof(float), 0);
            encoder.DispatchThreadgroups(
                new MTLSize(numGroups, 1, 1),
                new MTLSize(threadgroupSize, 1, 1));
        }

        // Pass 2: reduce partial sums to final result
        var reducePipeline = GetPipeline("DotProduct", _dotProductLibrary, "reduce_partial_sums");
        using (var encoder = _commandQueue.CreateScopedComputeEncoder())
        {
            encoder.SetPipelineState(reducePipeline.Handle);
            encoder.SetBuffer(partialBuffer, 0);
            encoder.SetBuffer(resultBuffer, 1);
            encoder.SetBytes(numGroups, 2);
            uint reduceThreads = Math.Min(threadgroupSize, numGroups);
            encoder.SetThreadgroupMemoryLength(reduceThreads * sizeof(float), 0);
            encoder.DispatchThreadgroups(
                new MTLSize(1, 1, 1),
                new MTLSize(reduceThreads, 1, 1));
        }
    }

    public void StridedDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result,
        int aSize, int bSize, int bOffset, int bStride)
    {
        ThrowIfDisposed();
        if (a is not MetalGpuBuffer aBuffer || b is not MetalGpuBuffer bBuffer || result is not MetalGpuBuffer resultBuffer)
            throw new ArgumentException("Buffers must be MetalGpuBuffer");

        // Strided dot product uses single-thread kernel (windowed access doesn't parallelize)
        var pipeline = GetPipeline("DotProduct", _dotProductLibrary, "strided_dot_product");
        using (var encoder = _commandQueue.CreateScopedComputeEncoder())
        {
            encoder.SetPipelineState(pipeline.Handle);
            encoder.SetBuffer(aBuffer, 0);
            encoder.SetBuffer(bBuffer, 1);
            encoder.SetBuffer(resultBuffer, 2);
            encoder.SetBytes((uint)aSize, 3);
            encoder.SetBytes((uint)bSize, 4);
            encoder.SetBytes((uint)bOffset, 5);
            encoder.SetBytes((uint)bStride, 6);
            encoder.DispatchThreadgroups(
                new MTLSize(1, 1, 1),
                new MTLSize(1, 1, 1));
        }
    }

    public void BatchedDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result,
        int batchSize, int vecSize)
    {
        ThrowIfDisposed();
        if (a is not MetalGpuBuffer aBuffer || b is not MetalGpuBuffer bBuffer || result is not MetalGpuBuffer resultBuffer)
            throw new ArgumentException("Buffers must be MetalGpuBuffer");

        uint threadgroupSize = (uint)Math.Min(256, vecSize);

        var pipeline = GetPipeline("DotProduct", _dotProductLibrary, "batched_dot_product");
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);
        encoder.SetBuffer(bBuffer, 1);
        encoder.SetBuffer(resultBuffer, 2);
        encoder.SetBytes((uint)batchSize, 3);
        encoder.SetBytes((uint)vecSize, 4);
        encoder.SetThreadgroupMemoryLength(threadgroupSize * sizeof(float), 0);
        encoder.DispatchThreadgroups(
            new MTLSize(1, (ulong)batchSize, 1),
            new MTLSize(threadgroupSize, 1, 1));
    }

    #endregion

    #region Element-wise Operations

    /// <summary>
    /// Element-wise addition: C = A + B
    /// </summary>
    public void Add(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        ThrowIfDisposed();
        ExecuteElementWiseOp("add", A, B, C, size);
    }

    /// <summary>In-place multiply of every element of <paramref name="buffer"/> by the device-resident
    /// scalar at <paramref name="scalar"/>[0]. Metal counterpart of the CUDA scale_by_device_scalar
    /// (the in-place buffer is bound to both A and C; Metal permits the aliasing).</summary>
    public void ScaleByDeviceScalar(IGpuBuffer buffer, IGpuBuffer scalar, int size)
    {
        if (size <= 0) return;
        ThrowIfDisposed();
        ExecuteElementWiseOp("scale_by_device_scalar", buffer, scalar, buffer, size);
    }
    /// <summary>
    /// Element-wise subtraction: C = A - B
    /// </summary>
    public void Subtract(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        ThrowIfDisposed();
        ExecuteElementWiseOp("subtract", A, B, C, size);
    }

    /// <summary>
    /// Element-wise multiplication: C = A * B
    /// </summary>
    public void Multiply(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        ThrowIfDisposed();
        ExecuteElementWiseOp("multiply", A, B, C, size);
    }

    /// <summary>
    /// Element-wise division: C = A / B
    /// </summary>
    public void Divide(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        ThrowIfDisposed();
        ExecuteElementWiseOp("divide", A, B, C, size);
    }

    /// <summary>
    /// Element-wise minimum: C = min(A, B)
    /// </summary>
    public void Min(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        ThrowIfDisposed();
        ExecuteElementWiseOp("minimum", A, B, C, size);
    }

    /// <summary>
    /// Element-wise maximum: C = max(A, B)
    /// </summary>
    public void Max(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        ThrowIfDisposed();
        ExecuteElementWiseOp("maximum", A, B, C, size);
    }

    /// <summary>
    /// Scalar multiplication: B = A * scalar
    /// </summary>
    public void Scale(IGpuBuffer A, IGpuBuffer B, float scalar, int size)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        var pipeline = GetPipeline("ElementWise", _elementWiseLibrary, "multiply_scalar");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(size);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);  // A: input
        encoder.SetBuffer(bBuffer, 1);  // B: output
        encoder.SetBytes(scalar, 2);    // scalar
        encoder.SetBytes((uint)size, 3);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    public void StridedGather(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
    {
        ThrowIfDisposed();
        if (count <= 0) return;
        if (offset < 0) throw new ArgumentOutOfRangeException(nameof(offset));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (offset + (count - 1) * stride >= src.Size) throw new ArgumentOutOfRangeException(nameof(count));

        if (src is not MetalGpuBuffer srcBuffer || dst is not MetalGpuBuffer dstBuffer)
            throw new ArgumentException("Buffers must be MetalGpuBuffer");

        var pipeline = GetPipeline("ElementWise", _elementWiseLibrary, "strided_gather");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(count);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(srcBuffer, 0);
        encoder.SetBuffer(dstBuffer, 1);
        encoder.SetBytes((uint)offset, 2);
        encoder.SetBytes((uint)stride, 3);
        encoder.SetBytes((uint)count, 4);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    public void StridedScatter(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
    {
        ThrowIfDisposed();
        if (count <= 0) return;
        if (offset < 0) throw new ArgumentOutOfRangeException(nameof(offset));
        if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
        if (offset + (count - 1) * stride >= dst.Size) throw new ArgumentOutOfRangeException(nameof(count));

        if (src is not MetalGpuBuffer srcBuffer || dst is not MetalGpuBuffer dstBuffer)
            throw new ArgumentException("Buffers must be MetalGpuBuffer");

        var pipeline = GetPipeline("ElementWise", _elementWiseLibrary, "strided_scatter");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(count);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(srcBuffer, 0);
        encoder.SetBuffer(dstBuffer, 1);
        encoder.SetBytes((uint)offset, 2);
        encoder.SetBytes((uint)stride, 3);
        encoder.SetBytes((uint)count, 4);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    /// <summary>
    /// Power with scalar exponent: B = A ^ exponent
    /// </summary>
    public void Power(IGpuBuffer A, IGpuBuffer B, float exponent, int size)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        var pipeline = GetPipeline("ElementWise", _elementWiseLibrary, "pow_kernel");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(size);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);  // A: input
        encoder.SetBuffer(bBuffer, 1);  // B: output
        encoder.SetBytes(exponent, 2);  // power exponent
        encoder.SetBytes((uint)size, 3);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    /// <summary>
    /// Absolute value: B = abs(A)
    /// </summary>
    public void Abs(IGpuBuffer A, IGpuBuffer B, int size)
    {
        ThrowIfDisposed();
        ExecuteUnaryOp("abs_kernel", A, B, size, _elementWiseLibrary);
    }

    /// <summary>
    /// Exponential: B = exp(A)
    /// </summary>
    public void Exp(IGpuBuffer A, IGpuBuffer B, int size)
    {
        ThrowIfDisposed();
        ExecuteUnaryOp("exp_kernel", A, B, size, _elementWiseLibrary);
    }

    /// <summary>
    /// Natural log: B = log(A)
    /// </summary>
    public void Log(IGpuBuffer A, IGpuBuffer B, int size)
    {
        ThrowIfDisposed();
        ExecuteUnaryOp("log_kernel", A, B, size, _elementWiseLibrary);
    }

    /// <summary>
    /// Square root: B = sqrt(A)
    /// </summary>
    public void Sqrt(IGpuBuffer A, IGpuBuffer B, int size)
    {
        ThrowIfDisposed();
        ExecuteUnaryOp("sqrt_kernel", A, B, size, _elementWiseLibrary);
    }

    /// <summary>
    /// Sign: B = sign(A)
    /// </summary>
    public void Sign(IGpuBuffer A, IGpuBuffer B, int size)
    {
        ThrowIfDisposed();
        ExecuteUnaryOp("sign_kernel", A, B, size, _trigLibrary);
    }

    /// <summary>
    /// Helper to add a scalar: B = A + scalar
    /// </summary>
    public void AddScalar(IGpuBuffer A, IGpuBuffer B, float scalar, int size)
    {
        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        var pipeline = GetPipeline("ElementWise", _elementWiseLibrary, "add_scalar");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(size);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);  // A: input
        encoder.SetBuffer(bBuffer, 1);  // B: output
        encoder.SetBytes(scalar, 2);    // scalar value
        encoder.SetBytes((uint)size, 3);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    /// <summary>
    /// Helper to execute binary element-wise operations.
    /// </summary>
    private void ExecuteElementWiseOp(string kernelName, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
    {
        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer || C is not MetalGpuBuffer cBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        var pipeline = GetPipeline("ElementWise", _elementWiseLibrary, kernelName);
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(size);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);
        encoder.SetBuffer(bBuffer, 1);
        encoder.SetBuffer(cBuffer, 2);
        encoder.SetBytes((uint)size, 3);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    /// <summary>
    /// Helper to execute unary operations.
    /// </summary>
    private void ExecuteUnaryOp(string kernelName, IGpuBuffer A, IGpuBuffer B, int size, IntPtr library)
    {
        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        var libraryName = library == _elementWiseLibrary ? "ElementWise" :
                          library == _activationLibrary ? "Activation" :
                          library == _trigLibrary ? "Trig" : "Unknown";

        var pipeline = GetPipeline(libraryName, library, kernelName);
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(size);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);
        encoder.SetBuffer(bBuffer, 1);
        encoder.SetBytes((uint)size, 2);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    #endregion

    #region Activation Functions

    /// <summary>
    /// ReLU activation: B = max(0, A)
    /// </summary>
    public void Relu(IGpuBuffer A, IGpuBuffer B, int size)
    {
        ThrowIfDisposed();
        ExecuteUnaryOp("relu", A, B, size, _activationLibrary);
    }

    /// <summary>
    /// Sigmoid activation: B = 1 / (1 + exp(-A))
    /// </summary>
    public void Sigmoid(IGpuBuffer A, IGpuBuffer B, int size)
    {
        ThrowIfDisposed();
        ExecuteUnaryOp("sigmoid", A, B, size, _activationLibrary);
    }

    /// <summary>
    /// Tanh activation: B = tanh(A)
    /// </summary>
    public void Tanh(IGpuBuffer A, IGpuBuffer B, int size)
    {
        ThrowIfDisposed();
        ExecuteUnaryOp("tanh_activation", A, B, size, _activationLibrary);
    }

    /// <summary>
    /// GELU activation.
    /// </summary>
    public void Gelu(IGpuBuffer A, IGpuBuffer B, int size)
    {
        ThrowIfDisposed();
        ExecuteUnaryOp("gelu", A, B, size, _activationLibrary);
    }

    /// <summary>
    /// Softmax activation along last dimension.
    /// </summary>
    public void Softmax(IGpuBuffer A, IGpuBuffer B, int batchSize, int features)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer || B is not MetalGpuBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        // Registry dispatch (#1116): the established kernel or a generated row variant, chosen per shape class.
        if (batchSize > 0 && features > 0
            && SoftmaxSlot.TryExecute(RowShape(batchSize, features), new TunedSoftmaxArgs(A, B, batchSize, features)))
            return;
        SoftmaxReference(A, B, batchSize, features);
    }

    #endregion

    #region Reduction Operations

    /// <summary>
    /// Sum all elements in buffer using GPU parallel reduction.
    /// </summary>
    public float Sum(IGpuBuffer A, int size)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer)
        {
            throw new ArgumentException("Buffer must be MetalGpuBuffer", nameof(A));
        }

        // Use GPU parallel reduction with multiple passes
        const int threadgroupSize = 256;
        int numThreadgroups = (size + threadgroupSize - 1) / threadgroupSize;

        // Allocate buffer for partial sums
        using var partialSums = new MetalGpuBuffer(_device, numThreadgroups);

        // First pass: reduce to partial sums
        var pipeline = GetPipeline("Reduction", _reductionLibrary, "sum_reduce");

        using (var encoder = _commandQueue.CreateScopedComputeEncoder())
        {
            encoder.SetPipelineState(pipeline.Handle);
            encoder.SetBuffer(aBuffer, 0);
            encoder.SetBuffer(partialSums, 1);
            encoder.SetBytes((uint)size, 2);
            encoder.SetThreadgroupMemoryLength((uint)(threadgroupSize * sizeof(float)), 0);
            encoder.DispatchThreadgroups(
                new MTLSize((ulong)numThreadgroups, 1, 1),
                new MTLSize((ulong)threadgroupSize, 1, 1));
        }

        // If we have multiple threadgroups, reduce again
        while (numThreadgroups > 1)
        {
            int prevSize = numThreadgroups;
            numThreadgroups = (numThreadgroups + threadgroupSize - 1) / threadgroupSize;
            using var newPartialSums = new MetalGpuBuffer(_device, numThreadgroups);

            using (var encoder = _commandQueue.CreateScopedComputeEncoder())
            {
                encoder.SetPipelineState(pipeline.Handle);
                encoder.SetBuffer(partialSums, 0);
                encoder.SetBuffer(newPartialSums, 1);
                encoder.SetBytes((uint)prevSize, 2);
                encoder.SetThreadgroupMemoryLength((uint)(threadgroupSize * sizeof(float)), 0);
                encoder.DispatchThreadgroups(
                    new MTLSize((ulong)numThreadgroups, 1, 1),
                    new MTLSize((ulong)threadgroupSize, 1, 1));
            }

            if (numThreadgroups == 1)
            {
                var result = new float[1];
                newPartialSums.CopyTo(result);
                return result[0];
            }
        }

        var finalResult = new float[1];
        partialSums.CopyTo(finalResult);
        return finalResult[0];
    }

    /// <summary>
    /// Find maximum element in buffer using GPU parallel reduction.
    /// </summary>
    public float Max(IGpuBuffer A, int size)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer)
        {
            throw new ArgumentException("Buffer must be MetalGpuBuffer", nameof(A));
        }

        const int threadgroupSize = 256;
        int numThreadgroups = (size + threadgroupSize - 1) / threadgroupSize;

        using var partialMax = new MetalGpuBuffer(_device, numThreadgroups);

        var pipeline = GetPipeline("Reduction", _reductionLibrary, "max_reduce");

        using (var encoder = _commandQueue.CreateScopedComputeEncoder())
        {
            encoder.SetPipelineState(pipeline.Handle);
            encoder.SetBuffer(aBuffer, 0);
            encoder.SetBuffer(partialMax, 1);
            encoder.SetBytes((uint)size, 2);
            encoder.SetThreadgroupMemoryLength((uint)(threadgroupSize * sizeof(float)), 0);
            encoder.DispatchThreadgroups(
                new MTLSize((ulong)numThreadgroups, 1, 1),
                new MTLSize((ulong)threadgroupSize, 1, 1));
        }

        while (numThreadgroups > 1)
        {
            int prevSize = numThreadgroups;
            numThreadgroups = (numThreadgroups + threadgroupSize - 1) / threadgroupSize;
            using var newPartialMax = new MetalGpuBuffer(_device, numThreadgroups);

            using (var encoder = _commandQueue.CreateScopedComputeEncoder())
            {
                encoder.SetPipelineState(pipeline.Handle);
                encoder.SetBuffer(partialMax, 0);
                encoder.SetBuffer(newPartialMax, 1);
                encoder.SetBytes((uint)prevSize, 2);
                encoder.SetThreadgroupMemoryLength((uint)(threadgroupSize * sizeof(float)), 0);
                encoder.DispatchThreadgroups(
                    new MTLSize((ulong)numThreadgroups, 1, 1),
                    new MTLSize((ulong)threadgroupSize, 1, 1));
            }

            if (numThreadgroups == 1)
            {
                var result = new float[1];
                newPartialMax.CopyTo(result);
                return result[0];
            }
        }

        var finalResult = new float[1];
        partialMax.CopyTo(finalResult);
        return finalResult[0];
    }

    /// <summary>
    /// Find minimum element in buffer using GPU parallel reduction.
    /// </summary>
    public float Min(IGpuBuffer A, int size)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer)
        {
            throw new ArgumentException("Buffer must be MetalGpuBuffer", nameof(A));
        }

        const int threadgroupSize = 256;
        int numThreadgroups = (size + threadgroupSize - 1) / threadgroupSize;

        using var partialMin = new MetalGpuBuffer(_device, numThreadgroups);

        var pipeline = GetPipeline("Reduction", _reductionLibrary, "min_reduce");

        using (var encoder = _commandQueue.CreateScopedComputeEncoder())
        {
            encoder.SetPipelineState(pipeline.Handle);
            encoder.SetBuffer(aBuffer, 0);
            encoder.SetBuffer(partialMin, 1);
            encoder.SetBytes((uint)size, 2);
            encoder.SetThreadgroupMemoryLength((uint)(threadgroupSize * sizeof(float)), 0);
            encoder.DispatchThreadgroups(
                new MTLSize((ulong)numThreadgroups, 1, 1),
                new MTLSize((ulong)threadgroupSize, 1, 1));
        }

        while (numThreadgroups > 1)
        {
            int prevSize = numThreadgroups;
            numThreadgroups = (numThreadgroups + threadgroupSize - 1) / threadgroupSize;
            using var newPartialMin = new MetalGpuBuffer(_device, numThreadgroups);

            using (var encoder = _commandQueue.CreateScopedComputeEncoder())
            {
                encoder.SetPipelineState(pipeline.Handle);
                encoder.SetBuffer(partialMin, 0);
                encoder.SetBuffer(newPartialMin, 1);
                encoder.SetBytes((uint)prevSize, 2);
                encoder.SetThreadgroupMemoryLength((uint)(threadgroupSize * sizeof(float)), 0);
                encoder.DispatchThreadgroups(
                    new MTLSize((ulong)numThreadgroups, 1, 1),
                    new MTLSize((ulong)threadgroupSize, 1, 1));
            }

            if (numThreadgroups == 1)
            {
                var result = new float[1];
                newPartialMin.CopyTo(result);
                return result[0];
            }
        }

        var finalResult = new float[1];
        partialMin.CopyTo(finalResult);
        return finalResult[0];
    }

    /// <summary>
    /// Sum along axis for batched data using GPU kernel.
    /// </summary>
    public void SumAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        if (outerSize <= 0 || reduceSize <= 0)
            throw new ArgumentException("outerSize and reduceSize must be positive.");

        // #1157 (the CUDA #1150 split): few long rows -- a full reduction is one -- would leave all but a handful of
        // GPU cores idle with a threadgroup per row. Split each row into chunks of about 4 threadgroups per core, sum
        // them into partials, then reduce the partials with this same method. Fixed partition and order.
        int cores = Math.Max(1, ComputeUnits);
        if (reduceSize >= SumAxisSplitMinReduce && outerSize < 2 * cores)
        {
            var split = GetPipeline("Reduction", _reductionLibrary, "sum_axis_rows_split");
            if (split.MaxTotalThreadsPerThreadgroup >= 256)
            {
                int chunks = (int)Math.Max(2, Math.Min(((long)reduceSize + SumAxisSplitChunkMin - 1) / SumAxisSplitChunkMin,
                    4L * cores / outerSize));
                int chunkLen = (int)(((long)reduceSize + chunks - 1) / chunks);
                chunks = (int)(((long)reduceSize + chunkLen - 1) / chunkLen);
                using var partial = AllocateBuffer(outerSize * chunks);
                using (var encoder = _commandQueue.CreateScopedComputeEncoder())
                {
                    encoder.SetPipelineState(split.Handle);
                    encoder.SetBuffer(aBuffer, 0);
                    encoder.SetBuffer((MetalGpuBuffer)partial, 1);
                    encoder.SetBytes((uint)reduceSize, 2);
                    encoder.SetBytes((uint)chunks, 3);
                    encoder.SetBytes((uint)chunkLen, 4);
                    encoder.DispatchThreadgroups(new MTLSize((ulong)chunks, (ulong)outerSize, 1), new MTLSize(256, 1, 1));
                }
                SumAxis(partial, B, outerSize, chunks);
                return;
            }
        }

        // Rows of at least SumAxisRowsMinReduce elements: a threadgroup per row (coalesced reads, parallel tree).
        if (reduceSize >= SumAxisRowsMinReduce)
        {
            var rows = GetPipeline("Reduction", _reductionLibrary, "sum_axis_rows");
            if (rows.MaxTotalThreadsPerThreadgroup >= 256)
            {
                using var encoder = _commandQueue.CreateScopedComputeEncoder();
                encoder.SetPipelineState(rows.Handle);
                encoder.SetBuffer(aBuffer, 0);
                encoder.SetBuffer(bBuffer, 1);
                encoder.SetBytes((uint)outerSize, 2);
                encoder.SetBytes((uint)reduceSize, 3);
                encoder.DispatchThreadgroups(new MTLSize((ulong)outerSize, 1, 1), new MTLSize(256, 1, 1));
                return;
            }
        }

        var pipeline = GetPipeline("Reduction", _reductionLibrary, "sum_axis");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(outerSize);
        using (var encoder = _commandQueue.CreateScopedComputeEncoder())
        {
            encoder.SetPipelineState(pipeline.Handle);
            encoder.SetBuffer(aBuffer, 0);
            encoder.SetBuffer(bBuffer, 1);
            encoder.SetBytes((uint)outerSize, 2);
            encoder.SetBytes((uint)reduceSize, 3);
            encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
        }
    }

    // SumAxis thresholds, as on CUDA, OpenCL and HIP (#1150 / #1157).
    internal const int SumAxisRowsMinReduce = 32;
    internal const int SumAxisSplitMinReduce = 64 * 1024;
    internal const int SumAxisSplitChunkMin = 8 * 1024;

    /// <summary>
    /// Mean along axis for batched data using GPU kernel.
    /// </summary>
    public void MeanAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        var pipeline = GetPipeline("Reduction", _reductionLibrary, "mean_axis");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(outerSize);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);
        encoder.SetBuffer(bBuffer, 1);
        encoder.SetBytes((uint)outerSize, 2);
        encoder.SetBytes((uint)reduceSize, 3);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    /// <summary>
    /// Variance along axis for batched data using GPU kernel.
    /// </summary>
    public void VarAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        var pipeline = GetPipeline("Reduction", _reductionLibrary, "var_axis");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(outerSize);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);
        encoder.SetBuffer(bBuffer, 1);
        encoder.SetBytes((uint)outerSize, 2);
        encoder.SetBytes((uint)reduceSize, 3);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    /// <summary>
    /// Max along axis for batched data using GPU kernel.
    /// </summary>
    public void MaxAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
    {
        ThrowIfDisposed();

        if (A is not MetalGpuBuffer aBuffer || B is not MetalGpuBuffer bBuffer)
        {
            throw new ArgumentException("Buffers must be MetalGpuBuffer");
        }

        var pipeline = GetPipeline("Reduction", _reductionLibrary, "max_axis");
        var (threadgroups, threadsPerGroup) = pipeline.Calculate1DDispatch(outerSize);

        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        encoder.SetBuffer(aBuffer, 0);
        encoder.SetBuffer(bBuffer, 1);
        encoder.SetBytes((uint)outerSize, 2);
        encoder.SetBytes((uint)reduceSize, 3);
        encoder.DispatchThreadgroups(threadgroups, threadsPerGroup);
    }

    /// <summary>
    /// ArgMax along axis for batched data using GPU kernel.
    /// </summary>
    /// <inheritdoc/>
    public bool ArgMaxIndicesAreBitReinterpreted => false; // Metal kernel uses (float)cast

    // The interface returns float indices; the Reduction library's argmax_axis writes int bits, so this shares ArgMax
    // (float indices, exact on the bits, and the work-group-per-row kernel on wide rows) as Vulkan and WebGPU do.
    public void ArgMaxAxis(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize)
        => ArgMax(A, indices, outerSize, reduceSize);

    /// <summary>
    /// ArgMin along axis for batched data using GPU kernel.
    /// </summary>
    /// <remarks>
    /// Shares <see cref="ArgMin"/> for the same reason <see cref="ArgMaxAxis"/> shares ArgMax: the Reduction library's
    /// argmin_axis wrote int bits into the float index buffer and compared with a native less-than, so a NaN never won
    /// and a row of +inf or NaN reported index 0 for the wrong reason.
    /// </remarks>
    public void ArgMinAxis(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize)
        => ArgMin(A, indices, outerSize, reduceSize);

    #endregion

    #region Synchronization

    /// <summary>
    /// Waits for all GPU operations to complete.
    /// </summary>
    public void Synchronize()
    {
        ThrowIfDisposed();
        // Metal operations are automatically synchronized via command buffer wait
        // Additional explicit sync if needed
    }

    #endregion

    #region Utility Methods

    private void ThrowIfDisposed()
    {
        if (_disposed)
        {
            throw new ObjectDisposedException(nameof(MetalBackend));
        }
    }

    /// <summary>
    /// Disposes the Metal backend and releases all resources.
    /// </summary>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;

            // Clear pipeline cache
            foreach (var kvp in _pipelineCache)
            {
                kvp.Value.Dispose();
            }
            _pipelineCache.Clear();

            // Dispose shader library
            _shaderLibrary?.Dispose();

            _normPartials?.Dispose();
            _normPartials = null;

            // Dispose command queue
            _commandQueue?.Dispose();

            // Dispose device
            _device?.Dispose();
        }
    }

    public override string ToString()
    {
        return $"MetalBackend[{DeviceName}, {ComputeUnits} cores, {GlobalMemoryBytes / (1024.0 * 1024 * 1024):F1} GB]";
    }

    #endregion

    // --- Split-buffer native Complex<T> operations (Metal dispatch) ---

    private IntPtr _complexLibrary;
    private readonly object _complexLibraryLock = new();
    private void EnsureComplexLibrary()
    {
        if (_complexLibrary != IntPtr.Zero) return;
        lock (_complexLibraryLock)
        {
            if (_complexLibrary == IntPtr.Zero)
                _complexLibrary = _shaderLibrary.CompileLibrary("Complex", MetalComplexKernels.GetSource());
        }
    }
    private static MetalGpuBuffer AsMetal(IGpuBuffer buf) => (MetalGpuBuffer)buf;

    private void DispatchComplexMetal(string kernel, MetalGpuBuffer[] bufs, int n, float? scalar = null)
    {
        ThrowIfDisposed(); EnsureComplexLibrary();
        var pipeline = GetPipeline("Complex", _complexLibrary, kernel);
        var (tg, tpg) = pipeline.Calculate1DDispatch(n);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        for (int i = 0; i < bufs.Length; i++) enc.SetBuffer(bufs[i], i);
        int next = bufs.Length;
        if (scalar.HasValue) enc.SetBytes(scalar.Value, (ulong)next++);
        enc.SetBytes((uint)n, (ulong)next);
        enc.DispatchThreadgroups(tg, tpg);
    }

    private static void ValidateComplexLayoutBuffers(
        IGpuBuffer real, IGpuBuffer imag, IGpuBuffer interleaved, int n, string opName)
    {
        if (real is null) throw new ArgumentNullException(nameof(real));
        if (imag is null) throw new ArgumentNullException(nameof(imag));
        if (interleaved is null) throw new ArgumentNullException(nameof(interleaved));
        long requiredInterleaved = checked((long)n * 2);
        if (real.Size < n || imag.Size < n || interleaved.Size < requiredInterleaved)
            throw new ArgumentException(
                $"{opName}: real and imag require {n} elements and interleaved requires {requiredInterleaved}; "
                + $"actual sizes are {real.Size}, {imag.Size}, and {interleaved.Size}.");
    }

    public void SplitComplexMultiply(IGpuBuffer aR, IGpuBuffer aI, IGpuBuffer bR, IGpuBuffer bI, IGpuBuffer oR, IGpuBuffer oI, int n) { if (n > 0) DispatchComplexMetal("split_complex_multiply", [AsMetal(aR), AsMetal(aI), AsMetal(bR), AsMetal(bI), AsMetal(oR), AsMetal(oI)], n); }
    public void InterleaveComplex(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer interleaved, int n)
    {
        if (n <= 0) return;
        ValidateComplexLayoutBuffers(real, imag, interleaved, n, nameof(InterleaveComplex));
        DispatchComplexMetal("interleave_complex", [AsMetal(real), AsMetal(imag), AsMetal(interleaved)], n);
    }

    public void DeinterleaveComplex(IGpuBuffer interleaved, IGpuBuffer real, IGpuBuffer imag, int n)
    {
        if (n <= 0) return;
        ValidateComplexLayoutBuffers(real, imag, interleaved, n, nameof(DeinterleaveComplex));
        DispatchComplexMetal("deinterleave_complex", [AsMetal(interleaved), AsMetal(real), AsMetal(imag)], n);
    }

    public void SplitComplexConjugate(IGpuBuffer iR, IGpuBuffer iI, IGpuBuffer oR, IGpuBuffer oI, int n) { if (n > 0) DispatchComplexMetal("split_complex_conjugate", [AsMetal(iR), AsMetal(iI), AsMetal(oR), AsMetal(oI)], n); }
    public void SplitComplexMagnitude(IGpuBuffer iR, IGpuBuffer iI, IGpuBuffer o, int n) { if (n > 0) DispatchComplexMetal("split_complex_magnitude", [AsMetal(iR), AsMetal(iI), AsMetal(o)], n); }
    public void SplitComplexMagnitudeSquared(IGpuBuffer iR, IGpuBuffer iI, IGpuBuffer o, int n) { if (n > 0) DispatchComplexMetal("split_complex_magnitude_squared", [AsMetal(iR), AsMetal(iI), AsMetal(o)], n); }
    public void SplitComplexPhase(IGpuBuffer iR, IGpuBuffer iI, IGpuBuffer o, int n) { if (n > 0) DispatchComplexMetal("split_complex_phase", [AsMetal(iR), AsMetal(iI), AsMetal(o)], n); }
    public void SplitComplexFromPolar(IGpuBuffer m, IGpuBuffer p, IGpuBuffer oR, IGpuBuffer oI, int n) { if (n > 0) DispatchComplexMetal("split_complex_from_polar", [AsMetal(m), AsMetal(p), AsMetal(oR), AsMetal(oI)], n); }
    public void SplitComplexScale(IGpuBuffer iR, IGpuBuffer iI, IGpuBuffer oR, IGpuBuffer oI, float s, int n) { if (n > 0) DispatchComplexMetal("split_complex_scale", [AsMetal(iR), AsMetal(iI), AsMetal(oR), AsMetal(oI)], n, s); }
    public void SplitComplexAdd(IGpuBuffer aR, IGpuBuffer aI, IGpuBuffer bR, IGpuBuffer bI, IGpuBuffer oR, IGpuBuffer oI, int n) { if (n > 0) DispatchComplexMetal("split_complex_add", [AsMetal(aR), AsMetal(aI), AsMetal(bR), AsMetal(bI), AsMetal(oR), AsMetal(oI)], n); }
    public void SplitComplexCrossSpectral(IGpuBuffer xR, IGpuBuffer xI, IGpuBuffer yR, IGpuBuffer yI, IGpuBuffer oR, IGpuBuffer oI, int n) { if (n > 0) DispatchComplexMetal("split_complex_cross_spectral", [AsMetal(xR), AsMetal(xI), AsMetal(yR), AsMetal(yI), AsMetal(oR), AsMetal(oI)], n); }

    public void SplitComplexTopK(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outReal, IGpuBuffer outImag, int n, int k)
    {
        if (n <= 0 || k <= 0) return;
        ThrowIfDisposed(); EnsureComplexLibrary();
        k = Math.Min(k, n);
        var pipeline = GetPipeline("Complex", _complexLibrary, "split_complex_topk");
        var (tg, tpg) = pipeline.Calculate1DDispatch(n);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(AsMetal(inReal), 0);
        enc.SetBuffer(AsMetal(inImag), 1);
        enc.SetBuffer(AsMetal(outReal), 2);
        enc.SetBuffer(AsMetal(outImag), 3);
        enc.SetBytes((uint)k, 4);
        enc.SetBytes((uint)n, 5);
        enc.DispatchThreadgroups(tg, tpg);
    }

    public void SoftmaxRows(IGpuBuffer input, IGpuBuffer output, int rows, int cols)
    {
        if (rows <= 0 || cols <= 0) return;
        EnsureComplexLibrary();
        var pipeline = GetPipeline("Complex", _complexLibrary, "softmax_rows");
        var (tg, tpg) = pipeline.Calculate1DDispatch(rows);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(AsMetal(input), 0);
        enc.SetBuffer(AsMetal(output), 1);
        enc.SetBytes((uint)rows, (ulong)2);
        enc.SetBytes((uint)cols, (ulong)3);
        enc.DispatchThreadgroups(tg, tpg);
    }

    // ─── HRR binding primitives (issue #248) ────────────────────────

    public void SplitComplexUnitPhaseCodebook(
        IGpuBuffer outReal, IGpuBuffer outImag, int seed, int V, int D, bool kPsk, int k)
    {
        ThrowIfDisposed();
        if (V < 0) throw new ArgumentOutOfRangeException(nameof(V), "V must be >= 0.");
        if (D < 0) throw new ArgumentOutOfRangeException(nameof(D), "D must be >= 0.");
        if (V == 0 || D == 0) return;
        long total = (long)V * D;
        if (total > int.MaxValue) throw new ArgumentException($"V*D = {total} exceeds int.MaxValue.");
        if (kPsk && k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
        int n = (int)total;
        if (outReal is null || outImag is null)
            throw new ArgumentNullException(nameof(outReal), "Output buffers must be non-null.");
        var outR = AsMetal(outReal);
        var outI = AsMetal(outImag);
        if (outR.Size < n || outI.Size < n)
            throw new ArgumentException(
                $"Output buffers must each hold at least V*D = {n} elements " +
                $"(got outReal={outR.Size}, outImag={outI.Size}).");
        EnsureComplexLibrary();
        var pipeline = GetPipeline("Complex", _complexLibrary, "hrr_unit_phase_codebook");
        var (tg, tpg) = pipeline.Calculate1DDispatch(n);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(outR, 0);
        enc.SetBuffer(outI, 1);
        enc.SetBytes(seed, 2);
        enc.SetBytes(V, 3);
        enc.SetBytes(D, 4);
        enc.SetBytes(kPsk ? 1 : 0, 5);
        enc.SetBytes(k, 6);
        enc.DispatchThreadgroups(tg, tpg);
    }

    public void SplitComplexPhaseCoherenceDecode(
        IGpuBuffer codesReal, IGpuBuffer codesImag,
        IGpuBuffer queryReal, IGpuBuffer queryImag,
        IGpuBuffer outScores, int V, int D)
    {
        ThrowIfDisposed();
        if (V < 0) throw new ArgumentOutOfRangeException(nameof(V), "V must be >= 0.");
        if (D < 0) throw new ArgumentOutOfRangeException(nameof(D), "D must be >= 0.");
        if (V == 0 || D == 0) return;
        if (codesReal is null || codesImag is null || queryReal is null || queryImag is null || outScores is null)
            throw new ArgumentNullException(nameof(codesReal),
                "All five GPU buffers must be non-null for SplitComplexPhaseCoherenceDecode.");
        long codeCount = (long)V * D;
        if (codeCount > int.MaxValue) throw new ArgumentException($"V*D = {codeCount} exceeds int.MaxValue.");
        var cR = AsMetal(codesReal);
        var cI = AsMetal(codesImag);
        var qR = AsMetal(queryReal);
        var qI = AsMetal(queryImag);
        var os = AsMetal(outScores);
        if (cR.Size < codeCount || cI.Size < codeCount)
            throw new ArgumentException(
                $"codes buffers must each hold at least V*D = {codeCount} elements " +
                $"(got {cR.Size}, {cI.Size}).");
        if (qR.Size < D || qI.Size < D)
            throw new ArgumentException(
                $"query buffers must each hold at least D = {D} elements " +
                $"(got {qR.Size}, {qI.Size}).");
        if (os.Size < V)
            throw new ArgumentException(
                $"outScores must hold at least V = {V} elements (got {os.Size}).");
        EnsureComplexLibrary();
        var pipeline = GetPipeline("Complex", _complexLibrary, "hrr_phase_coherence_decode");
        var (tg, tpg) = pipeline.Calculate1DDispatch(V);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(cR, 0);
        enc.SetBuffer(cI, 1);
        enc.SetBuffer(qR, 2);
        enc.SetBuffer(qI, 3);
        enc.SetBuffer(os, 4);
        enc.SetBytes(V, 5);
        enc.SetBytes(D, 6);
        enc.DispatchThreadgroups(tg, tpg);
    }

    public void SplitComplexHrrBindAccumulate(
        IGpuBuffer keyCodeReal, IGpuBuffer keyCodeImag,
        IGpuBuffer valPermCodeReal, IGpuBuffer valPermCodeImag,
        IGpuBuffer keyIds, IGpuBuffer valIds,
        IGpuBuffer memoryReal, IGpuBuffer memoryImag,
        int N, int D)
    {
        ThrowIfDisposed();
        if (N < 0) throw new ArgumentOutOfRangeException(nameof(N), "N must be >= 0.");
        if (D < 0) throw new ArgumentOutOfRangeException(nameof(D), "D must be >= 0.");
        if (N == 0 || D == 0) return;
        if (keyCodeReal is null || keyCodeImag is null || valPermCodeReal is null || valPermCodeImag is null
            || keyIds is null || valIds is null || memoryReal is null || memoryImag is null)
            throw new ArgumentNullException(nameof(keyCodeReal),
                "All eight GPU buffers must be non-null for SplitComplexHrrBindAccumulate.");
        var kR = AsMetal(keyCodeReal);
        var kI = AsMetal(keyCodeImag);
        var vR = AsMetal(valPermCodeReal);
        var vI = AsMetal(valPermCodeImag);
        var kIds = AsMetal(keyIds);
        var vIds = AsMetal(valIds);
        var mR = AsMetal(memoryReal);
        var mI = AsMetal(memoryImag);
        if (kIds.Size < N || vIds.Size < N)
            throw new ArgumentException(
                $"ID buffers must each hold at least N = {N} elements " +
                $"(got keyIds={kIds.Size}, valIds={vIds.Size}).");
        if (mR.Size < D || mI.Size < D)
            throw new ArgumentException(
                $"Memory buffers must each hold at least D = {D} elements " +
                $"(got memoryReal={mR.Size}, memoryImag={mI.Size}).");
        if (kR.Size < D || kI.Size < D || vR.Size < D || vI.Size < D)
            throw new ArgumentException(
                $"Each codebook buffer must hold at least one full row of D = {D} elements.");
        // Derive vocabulary sizes for in-shader id-bounds checks.
        long nKeysL = kR.Size / D;
        long nValsL = vR.Size / D;
        if (nKeysL > int.MaxValue || nValsL > int.MaxValue)
            throw new ArgumentException("Codebook vocabulary size exceeds int.MaxValue.");
        int nKeys = (int)nKeysL;
        int nVals = (int)nValsL;
        EnsureComplexLibrary();
        var pipeline = GetPipeline("Complex", _complexLibrary, "hrr_bind_accumulate");
        var (tg, tpg) = pipeline.Calculate1DDispatch(D);
        using var enc = _commandQueue.CreateScopedComputeEncoder();
        enc.SetPipelineState(pipeline.Handle);
        enc.SetBuffer(kR, 0);
        enc.SetBuffer(kI, 1);
        enc.SetBuffer(vR, 2);
        enc.SetBuffer(vI, 3);
        enc.SetBuffer(kIds, 4);
        enc.SetBuffer(vIds, 5);
        enc.SetBuffer(mR, 6);
        enc.SetBuffer(mI, 7);
        enc.SetBytes(N, 8);
        enc.SetBytes(D, 9);
        enc.SetBytes(nKeys, 10);
        enc.SetBytes(nVals, 11);
        enc.DispatchThreadgroups(tg, tpg);
    }
}
