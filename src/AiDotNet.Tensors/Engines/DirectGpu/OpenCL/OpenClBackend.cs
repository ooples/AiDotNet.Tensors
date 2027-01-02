// Copyright (c) CrowdTrainer LLC. All rights reserved.
// OpenCL backend using pure P/Invoke - no managed GPU runtime dependency.
// Works on ALL .NET versions including .NET Framework 4.6.2.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation.Codegen;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Helpers;
using Microsoft.Extensions.Logging;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL
{
    /// <summary>
    /// OpenCL backend for direct GPU access on AMD, Intel, and NVIDIA GPUs.
    /// Uses pure P/Invoke with no managed GPU runtime dependency.
    /// </summary>
    /// <remarks>
    /// <para><b>Key Features:</b></para>
    /// <list type="bullet">
    /// <item>Works on ALL .NET versions (4.6.2, 4.7.1, net8.0, etc.)</item>
    /// <item>No managed GPU runtime dependency - pure P/Invoke</item>
    /// <item>Double-buffered GEMM for compute/memory overlap</item>
    /// <item>Fused operations (GEMM+Bias+Activation)</item>
    /// <item>Bank-conflict-free shared memory</item>
    /// </list>
    /// </remarks>
    public sealed partial class OpenClBackend : IAsyncGpuBackend, IFusedAdvancedKernels, ICompressedMomentGpuOptimizerBackend, IAdam8BitWeightDecayBackend, IExtendedConvKernels, IPixelShuffleBackend, INativeGpuCodegenExecutor, IFusedRowKernelBackend, IDevicePredicatedMaskBackend, IBiasActivationBackend, IDeviceMemoryAccounted, IGatedDeltaNetBackwardBackend, IGatedDeltaRuleForwardBackend, IArgExtremeRowLaunchCounter
    {
        /// <summary>
        /// OpenCL has no cuDNN-equivalent half/bfloat16 conv path —
        /// returns null so IDirectGpuBackend's mixed-precision discovery
        /// surface (Issue #337) correctly reports the capability as absent.
        /// </summary>

        /// <summary>
        /// Controls whether initialization and diagnostic output is written to Console.
        /// Set to false to suppress GPU diagnostics for rich terminal UI or batch processing.
        /// Controlled via AIDOTNET_GPU_VERBOSE environment variable (accepts true/false/1/0/yes/no/on/off).
        /// Defaults to true (verbose) when the env var is unset.
        /// </summary>
        public static bool DiagnosticOutput
        {
            get => AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.OpenClDiagnosticOutputOption.Value;
            set => AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.OpenClDiagnosticOutputOption.Set(value);
        }

        private static void WriteDiag(string message)
        {
            if (DiagnosticOutput) Console.WriteLine(message);
        }

        private DirectOpenClContext? _context;
        private readonly OpenClKernelCache _kernelCache;

        /// <summary>Whether a compiled program registered this kernel name (KernelLookupIntegrityTests).</summary>
        internal bool HasCompiledKernel(string name) => _kernelCache.ContainsKey(name);

        /// <summary>Kernel names more than one compiled program registered (see <see cref="OpenClKernelCache.ReregisteredNames"/>).</summary>
        internal IReadOnlyCollection<string> ReregisteredKernelNames => _kernelCache.ReregisteredNames;
        private readonly List<DirectOpenClProgram> _programs;
        private DynamicGemmKernel? _dynamicGemm;
        private bool _disposed;
        // True iff fused-advanced kernels (LoRA, DDIM, sparse-linear) compiled
        // and registered successfully on this backend. Public surface methods
        // gate on this so a partial-cache compile failure surfaces a clear
        // error instead of crashing inside Execute1D.
        private bool _fusedAdvancedKernelsAvailable;
        private OpenClCommandQueue? _defaultStream;
        // The pool is a caching allocator bounded by bytes (half of device memory, set once the device is known), not by
        // a count per size: a steady training loop frees many buffers of one size per step, and each one the pool refused
        // went back to the driver behind a completion marker while the host ran steps ahead of the device. Half, not a
        // quarter: a batch-128 DenseNet-121 inference re-requests over a gigabyte of exactly-sized results every call
        // (each concatenation 50-134 MB), and with a quarter they did not all fit, so every call went back to the driver
        // for them: 421-460 ms a call, 270-285 ms at half, 246-265 ms at all of device memory (gfx1012, 4 GB). Training
        // peaks did not move (MobileNetV2 295-302 MB, ResNet-50 955-984 MB at all three). An allocation that runs out of
        // memory drains the pool and retries (AllocateReclaiming).
        private const int MaxPooledBufferElements = int.MaxValue;
        private const int PooledMemoryDivisor = 2;
        private const int MaxPooledBuffersPerSize = 4096;
        private readonly GpuBufferPool<DirectOpenClGpuBuffer> _bufferPool =
            new GpuBufferPool<DirectOpenClGpuBuffer>(MaxPooledBuffersPerSize, MaxPooledBufferElements);
        private const int DefaultBayesianTrials = 500;

        private enum OfflineTuningMode
        {
            Disabled = 0,
            Evolutionary = 1,
            Exhaustive = 2
        }

        private enum GemmImplementationPreference
        {
            Automatic = 0,
            Vendor = 1,
            BuiltIn = 2
        }
        private readonly Dictionary<(int M, int N, int K), GemmConfig> _tunedConfigCache = new();
        private readonly object _tunedConfigLock = new();
        private bool _tuningDbResetDone;
        private readonly ILogger? _logger;
        private readonly int _deviceIndex;
        // This device's memory counters (GpuMemoryStats): every owning buffer charges them.
        private readonly DeviceMemoryAccount _memoryAccount;
        DeviceMemoryAccount IDeviceMemoryAccounted.MemoryAccount => _memoryAccount;
        private readonly object _clblastLock = new();
        private bool _clblastBaselineInitialized;
        private GemmConfig? _clblastBaselineConfig;
        private bool _clblastPackingKernelsReady;
        private bool _clblastDirectKernelsReady;
        private ClBlastCopyParameters _clblastCopyParams;
        private ClBlastPadParameters _clblastPadParams;
        private ClBlastPadTransposeParameters _clblastPadTransposeParams;
        private ClBlastTransposeParameters _clblastTransposeParams;
        private ClBlastXgemmDirectParameters _clblastDirectParams;
        private int _clblastMinIndirectSize;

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
        internal void ReapCompletedOpenClResources()
            => _context?.ReapCompletedResources();

        internal void CompleteCommandQueueForDisposal(IntPtr commandQueue)
            => _context?.CompleteQueueForDisposal(commandQueue);

        /// <summary>Gets the outcome of this backend's initialization attempt.</summary>
        public GpuBackendInitializationState InitializationState { get; private set; }

        /// <summary>Gets the typed failure captured when <see cref="InitializationState"/> is failed.</summary>
        public Exception? InitializationException { get; private set; }

        /// <summary>Gets the legacy text representation of <see cref="InitializationException"/>.</summary>
        [Obsolete("Use InitializationException for typed failure details.")]
        public string? InitializationError => InitializationException?.ToString();
        public string BackendName => "OpenCL";
        public TensorDevice DeviceType => TensorDevice.OpenCL;
        public string DeviceName { get; }
        public string DeviceVendor { get; }
        public int ComputeUnits { get; }
        public long GlobalMemoryBytes { get; }
        public long LocalMemoryBytes { get; }
        public long MaxBufferAllocBytes { get; }
        public double TheoreticalGflops { get; private set; }

        // IAsyncGpuBackend properties
        public bool SupportsMultiStream => true;
        public bool SupportsEvents => true;
        public bool SupportsAsyncTransfer => true;
        public bool SupportsGraphCapture => false;
        public int MaxConcurrentStreams => 8;
        public IGpuStream DefaultStream => _defaultStream ?? throw new GpuCapabilityUnavailableException("Backend not initialized");

        // Dynamic GPU capabilities - initialized from device queries
        private readonly ulong _maxWorkGroupSize;
        private readonly ulong[] _maxWorkItemSizes;
        private readonly bool _supportsFp16;
        private readonly bool _supportsSubgroups;
        private bool _mixedPrecisionKernelsAvailable;
        private bool _linalgAvailable;
        private string? _linalgCompileError;

        /// <summary>
        /// True when the Parity-211 linalg kernels (Cholesky/LU/QR/Eigh)
        /// compiled successfully on this backend. Callers should prefer
        /// routing through <see cref="DirectGpuTensorEngine"/> which gates
        /// on <see cref="ILinalgBackend"/> + this capability — a false value
        /// means the caller should fall back to the managed CPU path.
        /// </summary>
        public bool LinalgAvailable => _linalgAvailable;

        /// <summary>Diagnostic message when <see cref="LinalgAvailable"/> is false.</summary>
        public string? LinalgCompileError => _linalgCompileError;

        /// <summary>
        /// Gets whether OpenCL is available on this system.
        /// </summary>
        public static bool IsOpenClAvailable => DirectOpenClContext.IsAvailable;

        /// <summary>
        /// True only when a real OpenCL GPU device is exposed (and
        /// <c>AIDOTNET_DISABLE_OPENCL</c> is not set). Use this when deciding whether
        /// to create an OpenCL backend — <see cref="IsOpenClAvailable"/> is true on
        /// CPU-only machines that ship an OpenCL ICD (Intel/AMD CPU runtimes, POCL),
        /// and proceeding into the backend on those machines forces the ~591-kernel
        /// cache to compile against the CPU runtime, inflating RSS by 2-3 GB with
        /// no inference speedup over the SIMD CPU path.
        /// </summary>
        public static bool IsGpuAvailable => DirectOpenClContext.IsGpuAvailable;

        public OpenClBackend(ILogger? logger = null) : this(0, logger)
        {
        }

        public OpenClBackend(int deviceIndex, ILogger? logger = null)
        {
            _logger = logger;
            _deviceIndex = deviceIndex;
            _memoryAccount = DeviceMemoryAccount.For("opencl", deviceIndex);
            _kernelCache = new OpenClKernelCache();
            _programs = new List<DirectOpenClProgram>();
            _maxWorkItemSizes = Array.Empty<ulong>();
            InitializationState = GpuBackendInitializationState.Unavailable;

            // Gate on GPU presence (not just OpenCL ICD presence). On a CPU-only box
            // with an OpenCL CPU runtime installed (Intel/AMD/POCL), the legacy
            // IsAvailable check returned true and we eagerly compiled ~591 kernels
            // against the CPU runtime, costing 2-3 GB of process RSS for nothing.
            // AIDOTNET_DISABLE_OPENCL=1 forces this branch even on machines with a
            // real GPU. See AiDotNet.Tensors#436 (P2 — OpenCL kernel cache RSS).
            //
            // Opt-in CI escape: when AIDOTNET_OPENCL_ALLOW_CPU=1, proceed even if this
            // GPU presence probe reports nothing, so a CPU OpenCL device (POCL) can back
            // the parity lane. Deferring here is deliberate — DirectOpenClContext.Initialize
            // below does the authoritative device selection (prefers a GPU, falls back to a
            // CPU device, and throws if neither exists), so we must not let this earlier,
            // redundant probe short-circuit the fallback. Default (flag unset) is unchanged:
            // no GPU -> bail here without touching the kernel cache.
            if (!DirectOpenClContext.IsGpuAvailable && !OpenClNativeBindings.AllowCpuOpenClDevice)
            {
                IsAvailable = false;
                DeviceName = "None";
                DeviceVendor = "None";
                return;
            }

            try
            {
                WriteDiag($"[OpenClBackend] Creating DirectOpenClContext for device {deviceIndex}...");
                _context = new DirectOpenClContext(deviceIndex);
                WriteDiag($"[OpenClBackend] Context created: Device={_context.DeviceName}, Vendor={_context.DeviceVendor}");

                IsAvailable = true;
                DeviceName = _context.DeviceName;
                DeviceVendor = _context.DeviceVendor;

                // Get CU count from OpenCL, with environment variable override
                int detectedCUs = (int)_context.MaxComputeUnits;
                if (AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.OpenClComputeUnits is int overrideCUs)
                {
                    WriteDiag($"[OpenClBackend] CU override: {detectedCUs} -> {overrideCUs} (via GpuBackendOptions.OpenClComputeUnits)");
                    ComputeUnits = overrideCUs;
                }
                else
                {
                    ComputeUnits = detectedCUs;
                }

                GlobalMemoryBytes = (long)_context.GlobalMemSize;
                _memoryAccount.DeviceTotalBytes = GlobalMemoryBytes;   // what a GpuMemoryBudget fraction is of
                _context.MemoryAccount = _memoryAccount;
                _bufferPool.MaxPooledElements = GlobalMemoryBytes / PooledMemoryDivisor / sizeof(float);
                LocalMemoryBytes = (long)_context.LocalMemSize;
                // Issue #285: per-allocation cap. Drivers cap individual buffers
                // well below total VRAM (typical ~1 GB on consumer AMD/Intel).
                MaxBufferAllocBytes = (long)_context.MaxMemAllocSize;
                TheoreticalGflops = EstimateTheoreticalGflops();

                // Store GPU capabilities for dynamic work group sizing
                _maxWorkGroupSize = _context.MaxWorkGroupSize;
                _maxWorkItemSizes = _context.MaxWorkItemSizes;
                _supportsFp16 = _context.SupportsFp16;
                _supportsSubgroups = _context.SupportsSubgroups;

                // Print GPU capabilities for diagnostics
                WriteDiag($"[OpenClBackend] GPU Capabilities:");
                WriteDiag($"[OpenClBackend]   Compute Units: {ComputeUnits}");
                WriteDiag($"[OpenClBackend]   Max Work Group Size: {_maxWorkGroupSize}");
                if (_maxWorkItemSizes.Length >= 2)
                {
                    WriteDiag($"[OpenClBackend]   Max Work Item Sizes: [{string.Join(", ", _maxWorkItemSizes)}]");
                }
                WriteDiag($"[OpenClBackend]   Local Memory: {LocalMemoryBytes / 1024} KB");
                WriteDiag($"[OpenClBackend]   Supports FP16: {_supportsFp16}");
                WriteDiag($"[OpenClBackend]   Supports Subgroups: {_supportsSubgroups}");

                // Initialize default stream wrapper
                _defaultStream = new OpenClCommandQueue(this, _context.CommandQueue, _context.Context, _context.Device,
                    GpuStreamType.Default, profilingEnabled: false, ownsHandle: false);
                WriteDiag("[OpenClBackend] Default command queue wrapper initialized.");

                WriteDiag("[OpenClBackend] Compiling kernels...");
                CompileKernels();
                WriteDiag($"[OpenClBackend] Kernels compiled successfully. Total: {_kernelCache.Count}");

                // Initialize dynamic kernel generator for Bayesian-optimized GEMM
                _dynamicGemm = new DynamicGemmKernel(_context);
                WriteDiag("[OpenClBackend] Dynamic GEMM kernel generator initialized.");
                InitializationState = GpuBackendInitializationState.Succeeded;
            }
            catch (Exception ex)
            {
                RecordInitializationFailure(ex);
                DeviceName = "None";
                DeviceVendor = "None";
            }
        }

        private void RecordInitializationFailure(Exception exception)
        {
            InitializationState = GpuBackendInitializationState.Failed;
            InitializationException = exception;
            IsAvailable = false;
            WriteDiag($"[OpenClBackend] Initialization FAILED: {exception.GetType().Name}: {exception.Message}");
            if (exception.InnerException != null)
                WriteDiag($"[OpenClBackend] Inner: {exception.InnerException.Message}");
            System.Diagnostics.Debug.WriteLine($"OpenClBackend initialization failed: {exception.Message}");

            try
            {
                Dispose();
            }
            catch (Exception cleanupException)
            {
                InitializationException = new AggregateException(
                    "OpenCL backend initialization and cleanup both failed.", exception, cleanupException);
            }
        }

        // An optional kernel module (#1464): compiled and registered on its own, so a driver that rejects it loses only
        // its kernels. Out of memory is fatal and propagates.
        private void CompileOptionalModule(string source, IEnumerable<string> kernelNames, string buildOptions, string label)
        {
            var context = _context
                ?? throw new InvalidOperationException("The OpenCL context must exist before kernel modules compile.");
            try
            {
                var program = CompileOrLoadCached(source, buildOptions, label);
                _programs.Add(program);
                foreach (var name in kernelNames)
                    _kernelCache[name] = new DirectOpenClKernel(context, program, name);
            }
            catch (OutOfMemoryException)
            {
                throw; // Fatal: never silently downgrade.
            }
            catch (Exception ex)
            {
                WriteDiag($"[OpenClBackend] {label} (#1464) unavailable: {ex.Message}");
            }
        }

        private DirectOpenClProgram CompileOrLoadCached(string source, string buildOptions, string label)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("Context not available");

            // Try loading from binary cache first
            var cached = DirectOpenClProgram.TryCreateFromCache(_context, source, buildOptions);
            if (cached != null)
            {
                WriteDiag($"[OpenClBackend] {label}: loaded from cache");
                return cached;
            }

            // Compile from source
            var program = new DirectOpenClProgram(_context, source);
            try
            {
                program.Build(buildOptions);
                WriteDiag($"[OpenClBackend] {label}: compiled from source");
                return program;
            }
            catch
            {
                program.Dispose();
                throw;
            }
        }

        private void CompileKernels()
        {
            if (_context == null) return;

            // Aggressive optimization flags for maximum performance
            // -cl-fast-relaxed-math: Allows aggressive math optimizations (FMA, reordering)
            // -cl-mad-enable: Enables fused multiply-add instructions (critical for GEMM)
            // -cl-unsafe-math-optimizations: More aggressive optimizations
            // -cl-finite-math-only: Assume no NaN/Inf (safe for GEMM)
            // -cl-no-signed-zeros: Ignore sign of zeros for faster math
            string optimizationFlags = OpenClBuildOptions.OptimizationFlags;

            try
            {
                // Compile GEMM kernels with aggressive optimizations
                WriteDiag("[OpenClBackend] Compiling GEMM kernels...");
                var gemmProgram = CompileOrLoadCached(GemmKernel.GetSource(), optimizationFlags, "GEMM kernels");
                _programs.Add(gemmProgram);
                foreach (var name in GemmKernel.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, gemmProgram, name);
                }
                WriteDiag($"[OpenClBackend] GEMM kernels: {string.Join(", ", GemmKernel.GetKernelNames())}");

                // Weight-only fused dequant-GEMM (P0: quantized LLM-serving hot path).
                var quantGemmProgram = CompileOrLoadCached(QuantGemmKernels.GetSource(), optimizationFlags, "Quant dequant-GEMM kernels");
                _programs.Add(quantGemmProgram);
                foreach (var name in QuantGemmKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, quantGemmProgram, name);
                }
                WriteDiag($"[OpenClBackend] Quant GEMM kernels: {string.Join(", ", QuantGemmKernels.GetKernelNames())}");

                // Paged attention (P1). SafeMathFlags: the kernel relies on INFINITY / exp semantics
                // that -cl-finite-math-only would optimize away.
                var pagedAttnProgram = CompileOrLoadCached(PagedAttentionKernels.GetSource(), OpenClBuildOptions.SafeMathFlags, "Paged attention kernels");
                _programs.Add(pagedAttnProgram);
                foreach (var name in PagedAttentionKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, pagedAttnProgram, name);
                }
                WriteDiag($"[OpenClBackend] Paged attention kernels: {string.Join(", ", PagedAttentionKernels.GetKernelNames())}");

                // Fused decode attention (P2: FlashDecoding). SafeMathFlags for INFINITY / exp semantics.
                var flashDecodeProgram = CompileOrLoadCached(FlashDecodeKernels.GetSource(), OpenClBuildOptions.SafeMathFlags, "Flash decode kernels");
                _programs.Add(flashDecodeProgram);
                foreach (var name in FlashDecodeKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, flashDecodeProgram, name);
                }
                WriteDiag($"[OpenClBackend] Flash decode kernels: {string.Join(", ", FlashDecodeKernels.GetKernelNames())}");

                CompileServingDecodeKernels();
                CompileQuantizedGemvKernels(optimizationFlags);

                // Compile activation kernels with NaN-preserving math flags: the
                // relu kernel propagates NaN by contract, which -cl-finite-math-only
                // / -cl-fast-relaxed-math would optimize away (the compiler assumes
                // no NaN exists). See OpenClBuildOptions.SafeMathFlags.
                var activationProgram = CompileOrLoadCached(ActivationKernels.GetSource(), OpenClBuildOptions.SafeMathFlags, "Activation kernels");
                _programs.Add(activationProgram);
                foreach (var name in ActivationKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, activationProgram, name);
                }

                // Compile fused kernels
                var fusedProgram = CompileOrLoadCached(FusedKernels.GetSource(), optimizationFlags, "Fused kernels");
                _programs.Add(fusedProgram);
                foreach (var name in FusedKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, fusedProgram, name);
                }

                // Compile dot product kernels
                var dotProductProgram = CompileOrLoadCached(DotProductKernels.GetSource(), optimizationFlags, "DotProduct kernels");
                _programs.Add(dotProductProgram);
                foreach (var name in DotProductKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, dotProductProgram, name);
                }

                // Compile reduction kernels
                var reductionProgram = CompileOrLoadCached(ReductionKernels.GetSource(), optimizationFlags, "Reduction kernels");
                _programs.Add(reductionProgram);
                foreach (var name in ReductionKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, reductionProgram, name);
                }

                // Compile packing/pad-copy kernels
                var packingProgram = CompileOrLoadCached(PackingKernels.GetSource(), optimizationFlags, "Packing kernels");
                _programs.Add(packingProgram);
                foreach (var name in PackingKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, packingProgram, name);
                }

                // Compile sparse GEMM kernels (2:4 structured sparsity)
                var sparseProgram = CompileOrLoadCached(SparseGemmKernels.GetSource(), optimizationFlags, "Sparse GEMM kernels");
                _programs.Add(sparseProgram);
                foreach (var name in SparseGemmKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, sparseProgram, name);
                }

                // Compile CSR sparse kernels (general sparsity for GNN)
                var csrSparseProgram = CompileOrLoadCached(CsrSparseKernels.GetSource(), optimizationFlags, "CSR sparse kernels");
                _programs.Add(csrSparseProgram);
                foreach (var name in CsrSparseKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, csrSparseProgram, name);
                }

                // Compile convolution kernels
                var convProgram = CompileOrLoadCached(ConvolutionKernels.GetSource(), optimizationFlags, "Convolution kernels");
                _programs.Add(convProgram);
                foreach (var name in ConvolutionKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, convProgram, name);
                }

                // Compile fused convolution kernels
                var fusedConvProgram = CompileOrLoadCached(FusedConvolutionKernels.GetSource(), optimizationFlags, "Fused convolution kernels");
                _programs.Add(fusedConvProgram);
                foreach (var name in FusedConvolutionKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, fusedConvProgram, name);
                }

                // Compile pooling kernels
                var poolProgram = CompileOrLoadCached(PoolingKernels.GetSource(), optimizationFlags, "Pooling kernels");
                _programs.Add(poolProgram);
                foreach (var name in PoolingKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, poolProgram, name);
                }

                // Compile normalization kernels
                var normProgram = CompileOrLoadCached(NormalizationKernels.GetSource(), optimizationFlags, "Normalization kernels");
                _programs.Add(normProgram);
                foreach (var name in NormalizationKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, normProgram, name);
                }

                // Compile neural network kernels (activation gradients, loss, optimizers)
                // The fused channel bias and leaky activation inherits the scalar kernels' denormal policy.
                var nnProgram = CompileOrLoadCached(NeuralNetKernels.GetSource() + BatchExecutionKernels.GetChannelBiasLeakySource(),
                    optimizationFlags, "Neural network kernels");
                _programs.Add(nnProgram);
                foreach (var name in NeuralNetKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, nnProgram, name);
                }

                var optimizerProgram = CompileOrLoadCached(Kernels.OptimizerKernels.GetSource(), optimizationFlags, "Optimizer kernels");
                _programs.Add(optimizerProgram);
                var finiteGuardNames = new HashSet<string>(Kernels.OptimizerKernels.GetFiniteGuardKernelNames(), StringComparer.Ordinal);
                foreach (var name in Kernels.OptimizerKernels.GetKernelNames())
                {
                    if (finiteGuardNames.Contains(name)) continue;   // registered once, from the NaN-preserving build below
                    _kernelCache[name] = new DirectOpenClKernel(_context, optimizerProgram, name);
                }
                // The global-norm clip and the device finiteness guard exist to see NaN and infinity, which
                // -cl-finite-math-only lets the compiler assume away (the bit tests and comparisons folded: a NaN element
                // left the guard finite and a NaN norm gave a clip scale of 0). They come from the same source built with
                // NaN-preserving flags; every update kernel keeps the aggressive build.
                var finiteGuardProgram = CompileOrLoadCached(Kernels.OptimizerKernels.GetSource(), OpenClBuildOptions.SafeMathFlags,
                    "Optimizer finiteness-guard kernels");
                _programs.Add(finiteGuardProgram);
                foreach (var name in finiteGuardNames)
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, finiteGuardProgram, name);
                }
                // The deterministic global-norm clip: integer arithmetic, built NaN-preserving like the guards
                // (DeterministicNormKernels; the same bits as every other backend).
                var deterministicNormProgram = CompileOrLoadCached(DeterministicNormKernels.Source(DeterministicNormKernels.Dialect.OpenCl),
                    OpenClBuildOptions.SafeMathFlags, "Deterministic norm kernels");
                _programs.Add(deterministicNormProgram);
                foreach (var name in DeterministicNormKernels.PerTensorKernelNames)
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, deterministicNormProgram, name);
                }

                // Compile mixed precision kernels only if device actually supports FP16
                // This is non-fatal - if compilation fails, we fall back to no FP16 support
                _mixedPrecisionKernelsAvailable = false;
                if (_supportsFp16)
                {
                    try
                    {
                        var mixedPrecisionSource = string.Join("\n\n",
                            // The fp16 conversions come from Fp16Kernels (hardware vload_half/vstore_half), registered
                            // unconditionally below; compiling them here too only competed for the same names.
                            MixedPrecisionKernels.MixedPrecisionForward,
                            MixedPrecisionKernels.MixedPrecisionBackward,
                            MixedPrecisionKernels.AccumulateGradientFp32);
                        var mpProgram = CompileOrLoadCached(mixedPrecisionSource, optimizationFlags, "Mixed precision kernels");
                        _programs.Add(mpProgram);
                        _kernelCache["mixed_precision_forward"] = new DirectOpenClKernel(_context, mpProgram, "mixed_precision_forward");
                        _kernelCache["mixed_precision_backward"] = new DirectOpenClKernel(_context, mpProgram, "mixed_precision_backward");
                        _kernelCache["accumulate_gradient_fp32"] = new DirectOpenClKernel(_context, mpProgram, "accumulate_gradient_fp32");
                        _mixedPrecisionKernelsAvailable = true;
                        WriteDiag("[OpenClBackend] Mixed precision kernels compiled: 3 kernels");
                    }
                    catch (Exception ex)
                    {
                        // Mixed precision compilation failed - this is non-fatal
                        // Device may report FP16 support but have driver issues with these kernels
                        WriteDiag($"[OpenClBackend] Warning: Mixed precision kernel compilation failed (non-fatal): {ex.Message}");
                        WriteDiag("[OpenClBackend] Continuing without mixed precision support.");
                    }
                }
                else
                {
                    WriteDiag("[OpenClBackend] Skipping mixed precision kernels (FP16 not supported on this device).");
                }

                // Compile attention kernels (FlashAttention, GQA, ScaledDotProduct)
                var attnProgram = CompileOrLoadCached(AttentionKernels.GetSource(), optimizationFlags, "Attention kernels");
                _programs.Add(attnProgram);
                foreach (var name in AttentionKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, attnProgram, name);
                }

                // Compile FFT kernels
                var fftProgram = CompileOrLoadCached(FFTKernels.GetSource(), optimizationFlags, "FFT kernels");
                _programs.Add(fftProgram);
                foreach (var name in FFTKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, fftProgram, name);
                }

                // Compile spectral perf kernels (Issue #160)
                var spectralPerfProgram = CompileOrLoadCached(SpectralPerfKernels.GetSource(), optimizationFlags, "Spectral perf kernels");
                _programs.Add(spectralPerfProgram);
                foreach (var name in SpectralPerfKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, spectralPerfProgram, name);
                }

                // Compile spatial transformer kernels (TopK, AffineGrid, GridSample)
                var stProgram = CompileOrLoadCached(SpatialTransformerKernels.GetSource(), optimizationFlags, "Spatial transformer kernels");
                _programs.Add(stProgram);
                foreach (var name in new[] { "topk", "affine_grid", "grid_sample", "grid_sample_backward", "grid_sample_backward_grad_grid_deterministic", "grid_sample_backward_grad_input_deterministic", "gaussian_covariance", "spherical_harmonics", "spherical_harmonics_backward" })
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, stProgram, name);
                }
                WriteDiag("[OpenClBackend] Spatial transformer kernels compiled: 4 kernels");

                // Compile locally connected convolution kernels
                var locallyConnectedProgram = CompileOrLoadCached(LocallyConnectedKernels.GetSource(), optimizationFlags, "Locally connected kernels");
                _programs.Add(locallyConnectedProgram);
                foreach (var name in LocallyConnectedKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, locallyConnectedProgram, name);
                }

                // Compile deformable convolution kernels
                var deformableProgram = CompileOrLoadCached(DeformableConvolutionKernels.GetSource(), optimizationFlags, "Deformable conv kernels");
                _programs.Add(deformableProgram);
                foreach (var name in DeformableConvolutionKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, deformableProgram, name);
                }

                // Compile random number generation kernels
                var randomProgram = CompileOrLoadCached(RandomKernels.GetKernels(), optimizationFlags, "Random number kernels");
                _programs.Add(randomProgram);
                foreach (var name in new[] { "GenerateRandomUniform", "GenerateRandomNormal" })
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, randomProgram, name);
                }

                // Compile categorical sampling. Isolated in its own program because it needs fp64 for
                // exact CPU parity: a device without fp64 fails HERE, leaving _categoricalKernelReady
                // false so the engine keeps using the managed reference, rather than failing the
                // whole random program and taking GenerateRandomUniform down with it.
                try
                {
                    // SafeMathFlags, NOT optimizationFlags. The latter enables
                    // -cl-fast-relaxed-math / -cl-unsafe-math-optimizations, which permit the
                    // compiler to reassociate floating-point arithmetic. This kernel's whole point is
                    // an ORDERED double accumulation that reproduces the CPU's inverse-CDF walk
                    // exactly; reassociating `sum` or `cumulative` moves the boundary and selects a
                    // different category, which the exact-parity test reads as a hard mismatch.
                    var categoricalProgram = CompileOrLoadCached(
                        Kernels.CategoricalKernels.GetSource(),
                        OpenClBuildOptions.SafeMathFlags,
                        "Categorical sampling kernels");
                    _programs.Add(categoricalProgram);
                    foreach (var name in Kernels.CategoricalKernels.GetKernelNames())
                    {
                        _kernelCache[name] = new DirectOpenClKernel(_context, categoricalProgram, name);
                    }

                    _categoricalKernelReady = true;
                }
                catch (Exception)
                {
                    // No fp64 (or the device rejected the program): stay on the CPU reference.
                    _categoricalKernelReady = false;
                }

                try
                {
                    // SafeMathFlags: the reductions accumulate in a fixed tree order, which fast-math may reassociate.
                    var float64Program = CompileOrLoadCached(
                        Kernels.Float64Kernels.GetSource(),
                        OpenClBuildOptions.SafeMathFlags,
                        "Double-precision kernels");
                    _programs.Add(float64Program);
                    foreach (var name in Kernels.Float64Kernels.GetKernelNames())
                    {
                        _kernelCache[name] = new DirectOpenClKernel(_context, float64Program, name);
                    }

                    _float64ReductionsReady = true;
                }
                catch (InvalidOperationException float64Failure)
                {
                    // No fp64, or the device rejected the program: double tensors stay on the CPU.
                    _float64ReductionsReady = false;
                    System.Diagnostics.Trace.TraceWarning(
                        "OpenCL double-precision kernels are unavailable: {0}", float64Failure);
                }

                // Compile specialized kernels (hyperbolic geometry, octonion algebra, quantum computing)
                var specializedProgram = CompileOrLoadCached(SpecializedKernels.GetSource(), optimizationFlags, "Specialized kernels");
                _programs.Add(specializedProgram);
                foreach (var name in SpecializedKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, specializedProgram, name);
                }

                // The octonion backward and fused-ReLU kernels live in OctonionKernels, which nothing compiled, so
                // OctonionLinearBackward{Input,Weights,Biases} and OctonionLinearForwardFusedReLU threw kernel-not-found
                // and ran on the CPU. Names the specialized program already registered keep that definition. Optional:
                // a compile failure leaves these ops on the CPU path instead of failing backend initialization.
                try
                {
                    var octonionProgram = CompileOrLoadCached(OctonionKernels.GetSource(), optimizationFlags, "Octonion kernels");
                    // Commit program + kernels together, as the Detection block does, so a kernel that fails to build
                    // does not leave _kernelCache half-populated.
                    CommitKernelModule(_context, octonionProgram, OctonionKernels.GetKernelNames(), skipCached: true);
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    System.Diagnostics.Trace.TraceWarning($"OpenCL octonion kernels unavailable; those ops use the CPU path: {ex.Message}");
                }

                // Kernels OpenClBackend looked up that no OpenCL program defined (the CSR segmented reductions and the
                // SNN rbf_forward / update_traces / stdp_update). Optional, like the octonion program.
                try
                {
                    var missingLookupProgram = CompileOrLoadCached(OpenClMissingLookupKernels.GetSource(), optimizationFlags, "Missing-lookup kernels");
                    CommitKernelModule(_context, missingLookupProgram, OpenClMissingLookupKernels.GetKernelNames(), skipCached: true);
                }
                catch (Exception ex) when (ex is not OutOfMemoryException)
                {
                    System.Diagnostics.Trace.TraceWarning($"OpenCL missing-lookup kernels unavailable; those ops use the CPU path: {ex.Message}");
                }

                // Compile FP16 conversion kernels (half-precision float conversion)
                var fp16Program = CompileOrLoadCached(Fp16Kernels.GetSource(), optimizationFlags, "FP16 conversion kernels");
                _programs.Add(fp16Program);
                foreach (var name in Fp16Kernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, fp16Program, name);
                }

                // Compile loss function kernels (MSE, BCE, CE, Huber, Focal, Triplet, etc.)
                var lossProgram = CompileOrLoadCached(LossKernels.GetSource(), optimizationFlags, "Loss function kernels");
                _programs.Add(lossProgram);
                foreach (var name in LossKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, lossProgram, name);
                }

                // Compile LSTM sequence kernels (forward/backward for BPTT training)
                var lstmProgram = CompileOrLoadCached(LstmKernels.GetSource(), optimizationFlags, "LSTM sequence kernels");
                _programs.Add(lstmProgram);
                foreach (var name in LstmKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, lstmProgram, name);
                }

                // Fused recurrence / LM-head kernels (#1464) are an OPTIONAL capability: a driver that rejects one of these
                // sources must not abort the whole backend init (which would lose every core kernel), and must not take
                // the other modules with it either. One shared try/catch did: on NVIDIA's OpenCL a Gated DeltaNet source
                // error left Mamba, Mamba-2, RG-LRU, RWKV-4 and the fused cross-entropy unregistered too ("kernel not
                // found" for nine kernels). Each module now compiles on its own; one a driver rejects is reported and
                // its methods throw "kernel not found" at call time.
                CompileOptionalModule(GlaKernels.GetSource(), GlaKernels.GetKernelNames(), optimizationFlags, "GLA scan kernels");
                CompileOptionalModule(XLstmKernels.GetSource(), XLstmKernels.GetKernelNames(), optimizationFlags, "xLSTM scan kernels");
                CompileOptionalModule(GatedDeltaNetKernels.GetSource(), GatedDeltaNetKernels.GetKernelNames(), optimizationFlags, "Gated DeltaNet scan kernels");
                CompileOptionalModule(RgLruKernels.GetSource(), RgLruKernels.GetKernelNames(), optimizationFlags, "RG-LRU scan kernels");
                CompileOptionalModule(Rwkv4Kernels.GetSource(), Rwkv4Kernels.GetKernelNames(), optimizationFlags, "RWKV-4 WKV scan kernels");
                CompileOptionalModule(MambaKernels.GetSource(), MambaKernels.GetKernelNames(), optimizationFlags, "Mamba selective scan kernels");
                CompileOptionalModule(Mamba2Kernels.GetSource(), Mamba2Kernels.GetKernelNames(), optimizationFlags, "Mamba-2 SSD scan kernels");
                CompileOptionalModule(FusedLinearCeKernels.GetSource(), FusedLinearCeKernels.GetKernelNames(), optimizationFlags, "Fused linear cross-entropy kernels");

                // Compile GRU sequence kernels (forward/backward for BPTT training)
                var gruProgram = CompileOrLoadCached(GruKernels.GetSource(), optimizationFlags, "GRU sequence kernels");
                _programs.Add(gruProgram);
                foreach (var name in GruKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, gruProgram, name);
                }

                // Compile Capsule Network kernels
                var capsuleProgram = CompileOrLoadCached(CapsuleKernels.GetSource(), optimizationFlags, "Capsule network kernels");
                _programs.Add(capsuleProgram);
                foreach (var name in CapsuleKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, capsuleProgram, name);
                }

                // Compile broadcast/scalar kernels
                var broadcastProgram = CompileOrLoadCached(BroadcastKernels.GetSource(), optimizationFlags, "Broadcast kernels");
                _programs.Add(broadcastProgram);
                foreach (var name in BroadcastKernels.GetKernelNames())
                    _kernelCache[name] = new DirectOpenClKernel(_context, broadcastProgram, name);

                // Compile gated activation kernels (GLU, GeGLU, ReGLU, SwiGLU, derivatives)
                var gatedProgram = CompileOrLoadCached(GatedActivationKernels.GetSource(), optimizationFlags, "Gated activation kernels");
                _programs.Add(gatedProgram);
                foreach (var name in GatedActivationKernels.GetKernelNames())
                    _kernelCache[name] = new DirectOpenClKernel(_context, gatedProgram, name);

                // Compile shape/layout kernels
                // Shape predicates and histogram binning must preserve NaN comparisons and exact
                // boundary divisions. Fast/finite-only math can count NaNs and move samples that
                // lie exactly on an interior bin edge.
                var shapeProgram = CompileOrLoadCached(ShapeKernels.GetSource(), OpenClBuildOptions.SafeMathFlags, "Shape kernels");
                _programs.Add(shapeProgram);
                foreach (var name in ShapeKernels.GetKernelNames())
                    _kernelCache[name] = new DirectOpenClKernel(_context, shapeProgram, name);

                // Compile loss forward kernels
                var lossForwardProgram = CompileOrLoadCached(LossForwardKernels.GetSource(), optimizationFlags, "Loss forward kernels");
                _programs.Add(lossForwardProgram);
                foreach (var name in LossForwardKernels.GetKernelNames())
                    _kernelCache[name] = new DirectOpenClKernel(_context, lossForwardProgram, name);

                // Compile fused linear + activation kernels
                var fusedLinearProgram = CompileOrLoadCached(Kernels.FusedLinearKernels.GetSource(), optimizationFlags, "Fused linear kernels");
                _programs.Add(fusedLinearProgram);
                foreach (var name in Kernels.FusedLinearKernels.GetKernelNames())
                    _kernelCache[name] = new DirectOpenClKernel(_context, fusedLinearProgram, name);

                // fused-advanced kernels are an optional capability — older
                // OpenCL drivers may reject the half/sub-group features used.
                // Build the cache atomically: if ANY individual kernel fails
                // to materialise, roll back the partial inserts so dispatch
                // never reads a half-populated cache and silently crashes.
                try
                {
                    var fusedAdvancedProgram = CompileOrLoadCached(Kernels.OpenClFusedAdvancedKernels.GetSource(), optimizationFlags, "fused-advanced kernels");
                    var fusedAdvancedKernelNames = Kernels.OpenClFusedAdvancedKernels.GetKernelNames();
                    var staged = new List<KeyValuePair<string, DirectOpenClKernel>>(fusedAdvancedKernelNames.Length);
                    bool kernelOk = true;
                    foreach (var name in fusedAdvancedKernelNames)
                    {
                        try
                        {
                            staged.Add(new KeyValuePair<string, DirectOpenClKernel>(
                                name, new DirectOpenClKernel(_context, fusedAdvancedProgram, name)));
                        }
                        catch (OutOfMemoryException)
                        {
                            // Fatal — never silently downgrade to "capability unavailable".
                            throw;
                        }
                        catch (Exception kex)
                        {
                            WriteDiag($"[OpenClBackend] fused-advanced kernel '{name}' failed to materialise: {kex.Message}");
                            kernelOk = false;
                            break;
                        }
                    }
                    if (kernelOk)
                    {
                        _programs.Add(fusedAdvancedProgram);
                        foreach (var kv in staged) _kernelCache[kv.Key] = kv.Value;
                        _fusedAdvancedKernelsAvailable = true;
                    }
                    else
                    {
                        foreach (var kv in staged) kv.Value.Dispose();
                        fusedAdvancedProgram.Dispose();
                    }
                }
                catch (OutOfMemoryException)
                {
                    // OOM during program compile is fatal; suppressing it would
                    // mask a process-level resource problem as a benign capability gap.
                    throw;
                }
                catch (Exception ex)
                {
                    WriteDiag($"[OpenClBackend] fused-advanced-kernels program compile failed: {ex.Message}. Backend will reject FusedLoRAForward/FusedDDIMStep/FusedSparseLinear.");
                }

                // Compile IoU loss kernels
                var iouProgram = CompileOrLoadCached(Kernels.IoUKernels.GetSource(), optimizationFlags, "IoU loss kernels");
                _programs.Add(iouProgram);
                foreach (var name in Kernels.IoUKernels.GetKernelNames())
                    _kernelCache[name] = new DirectOpenClKernel(_context, iouProgram, name);

                // Compile softmax variant + distance kernels
                var softmaxVarProgram = CompileOrLoadCached(SoftmaxVariantKernels.GetSource(), optimizationFlags, "Softmax variant kernels");
                _programs.Add(softmaxVarProgram);
                foreach (var name in SoftmaxVariantKernels.GetKernelNames())
                    _kernelCache[name] = new DirectOpenClKernel(_context, softmaxVarProgram, name);

                // IGpuBatchExecution kernels no other program provides (#1142). Safe math: min |x| starts at
                // INFINITY and the comparisons must keep IEEE semantics.
                var batchExecutionProgram = CompileOrLoadCached(BatchExecutionKernels.GetSource(), OpenClBuildOptions.SafeMathFlags, "Batch execution kernels");
                _programs.Add(batchExecutionProgram);
                foreach (var name in BatchExecutionKernels.GetKernelNames())
                {
                    var program = name == BatchExecutionCudaKernels.ChannelBiasLeaky ? nnProgram : batchExecutionProgram;
                    _kernelCache[name] = new DirectOpenClKernel(_context, program, name);
                }
                // Compile split-buffer complex kernels for native Tensor<Complex<T>> operations
                var complexProgram = CompileOrLoadCached(ComplexKernels.GetSource(), optimizationFlags, "Complex kernels");
                _programs.Add(complexProgram);
                foreach (var name in ComplexKernels.GetKernelNames())
                    _kernelCache[name] = new DirectOpenClKernel(_context, complexProgram, name);

                // Generated row / column variants for the tuned-kernel registry (#1114). Optional: without them every
                // slot keeps its reference candidate (the established kernels above).
                try
                {
                    var tunedProgram = CompileOrLoadCached(Kernels.OpenClTunedRowKernels.GetSource(), OpenClBuildOptions.SafeMathFlags, "Tuned row kernels");
                    CommitKernelModule(_context, tunedProgram, Kernels.OpenClTunedRowKernels.GetKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"OpenCL tuned row kernels compilation failed: {ex.Message}");
                }

                // Winograd F(2x2,3x3) / F(3x3,2x2) tile transforms for the convolution slots (#1370). Optional like the
                // module above, but a failure is logged: it silently drops three tuned candidates for every 3x3 conv.
                CompileWinogradModule(WinogradKernelGroup.Base, "Winograd kernels");

                // The fused weight gradient is a separate module, for the same reason F(4x4,3x3) below is: its kernels
                // are the only ones here that declare shared memory and a fixed 256-wide group, so a driver that
                // rejects them must drop only the fused candidate and leave the transforms above serving.
                CompileWinogradModule(WinogradKernelGroup.Fused, "Winograd fused weight-gradient kernels");
                CompileBatchNormRegisterModule();

                // Winograd F(4x4, 3x3) forward transforms: a separate module so a driver that rejects it drops only this
                // candidate.
                try
                {
                    var f43Program = CompileOrLoadCached(Kernels.WinogradF43Kernels.Source, OpenClBuildOptions.SafeMathFlags,
                        "Winograd F(4x4,3x3) kernels");
                    CommitKernelModule(_context, f43Program, Kernels.WinogradF43Kernels.GetKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Trace.TraceWarning($"OpenCL Winograd F(4x4,3x3) kernels unavailable: {ex.Message}");
                }

                // Row-vector GEMV for batch-1 fully connected layers (see TryExecuteRowVectorGemv).
                try
                {
                    var gemvProgram = CompileOrLoadCached(Kernels.GemvKernels.Source, OpenClBuildOptions.SafeMathFlags, "GEMV kernels");
                    CommitKernelModule(_context, gemvProgram, Kernels.GemvKernels.GetKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Trace.TraceWarning($"OpenCL GEMV kernels unavailable: {ex.Message}");
                }

                // Register-blocked batched GEMM for the Winograd per-point products (see BatchedGemm).
                try
                {
                    var rbProgram = CompileOrLoadCached(Kernels.BatchedGemmKernels.Source, OpenClBuildOptions.SafeMathFlags, "Batched GEMM kernels");
                    CommitKernelModule(_context, rbProgram, Kernels.BatchedGemmKernels.GetKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Trace.TraceWarning($"OpenCL batched GEMM kernels unavailable: {ex.Message}");
                }

                // Fused Winograd F(2x2, 3x3) forward (see TryConv2DForwardWinogradFused).
                try
                {
                    var wfProgram = CompileOrLoadCached(Kernels.WinogradFusedKernels.Source, OpenClBuildOptions.SafeMathFlags, "Fused Winograd kernels");
                    CommitKernelModule(_context, wfProgram, Kernels.WinogradFusedKernels.GetKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Trace.TraceWarning($"OpenCL fused Winograd kernels unavailable: {ex.Message}");
                }

                // Compile Parity-210 kernels (hot-path subset of #210 op surface).
                // Optional — on drivers that reject any op the whole module we
                // swallow the exception and fall back to the CpuEngine path.
                try
                {
                    var parity210Program = CompileOrLoadCached(OpenClParity210Kernels.GetSource(), optimizationFlags, "Parity-210 kernels");
                    _programs.Add(parity210Program);
                    foreach (var name in OpenClParity210Kernels.GetKernelNames())
                        _kernelCache[name] = new DirectOpenClKernel(_context, parity210Program, name);
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"OpenCL Parity-210 compilation failed: {ex.Message}");
                }

                // The FP32-only parity kernels (fmax, fmin, heaviside, greater_equal, less_equal): no double and no 64-bit
                // atomics, so they build on devices the module below does not (an Intel Xe iGPU has no cl_khr_fp64). Strict
                // math, committed together, like the module below.
                try
                {
                    var parityFloatProgram = CompileOrLoadCached(OpenClTorchParityElementwiseKernels.GetFloatSource(), OpenClBuildOptions.StrictMathFlags, "Torch parity FP32 kernels");
                    CommitKernelModule(_context, parityFloatProgram, OpenClTorchParityElementwiseKernels.GetFloatKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"OpenCL torch parity FP32 compilation failed: {ex.Message}");
                }

                // PyTorch-parity elementwise kernels (#1126), built with strict IEEE math: they reproduce the CPU reference
                // on NaN, infinity and -0 inputs, which the relaxed flags let the compiler assume away. Optional: they need
                // cl_khr_fp64 and 64-bit atomics; on a device without them the module fails to build, the kernels stay
                // absent, each launch throws and the engine records its host fallback. Program and kernels are committed
                // together.
                try
                {
                    var torchParityProgram = CompileOrLoadCached(OpenClTorchParityElementwiseKernels.GetSource(), OpenClBuildOptions.StrictMathFlags, "Torch parity elementwise kernels");
                    CommitKernelModule(_context, torchParityProgram, OpenClTorchParityElementwiseKernels.GetKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"OpenCL torch parity elementwise compilation failed: {ex.Message}");
                }

                // Model-level ops (CpuEngine.TorchModelOps), translated from the shared dialect source. Strict math: the
                // CRF's log-sum-exp meets -inf (masked transitions) and the kernels test NaN, which the relaxed flags
                // (-cl-finite-math-only) let the compiler assume away. Optional, committed together, like the parity module.
                try
                {
                    var modelOpsProgram = CompileOrLoadCached(TorchModelOpsTranslation.OpenCl, OpenClBuildOptions.StrictMathFlags, "Torch model-op kernels");
                    CommitKernelModule(_context, modelOpsProgram, TorchModelOpsKernels.KernelNames);
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"OpenCL torch model-op compilation failed: {ex.Message}");
                }

                // Compile Vision-Detection kernels (Issue #217). Optional —
                // same fallback pattern as Parity-210: on compile failure
                // the kernels are simply absent from _kernelCache, the
                // IDetectionBackend implementation throws on call, and
                // DirectGpuTensorEngine catches that and falls through to
                // the CpuEngine path.
                try
                {
                    var detectionProgram = CompileOrLoadCached(OpenClDetectionKernels.GetSource(), optimizationFlags, "Detection kernels");
                    // Commit program + kernels together so a partial failure
                    // doesn't leave _kernelCache in a half-populated state.
                    CommitKernelModule(_context, detectionProgram, OpenClDetectionKernels.GetKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"OpenCL Detection compilation failed: {ex.Message}");
                }

                // Compile fused ANN kernels (IVF / PQ / IVFPQ / HNSW). Optional —
                // same fallback pattern as Detection: on compile failure the
                // kernels are simply absent from _kernelCache, the IAnnBackend
                // implementation throws on call, and the engine falls through to
                // the managed AnnPrimitives CPU reference.
                try
                {
                    var annProgram = CompileOrLoadCached(OpenClAnnKernels.GetSource(), optimizationFlags, "ANN kernels");
                    // Commit program + kernels together so a partial failure
                    // doesn't leave _kernelCache in a half-populated state.
                    CommitKernelModule(_context, annProgram, OpenClAnnKernels.GetKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"OpenCL ANN compilation failed: {ex.Message}");
                }

                // Compile Geometry / sampling kernels (Issue #217 second half).
                try
                {
                    var geometryProgram = CompileOrLoadCached(OpenClGeometryKernels.GetSource(), optimizationFlags, "Geometry kernels");
                    CommitKernelModule(_context, geometryProgram, OpenClGeometryKernels.GetKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"OpenCL Geometry compilation failed: {ex.Message}");
                }

                // Compile RoI kernels (Issue #217 tail).
                try
                {
                    // Strict: the bins must match the CpuEngine's IEEE float edges, and fast-relaxed math may rewrite
                    // the exact-division correction (div_rn) or the corner rounding.
                    var roiProgram = CompileOrLoadCached(OpenClRoiKernels.GetSource(), OpenClBuildOptions.StrictMathFlags, "RoI kernels");
                    CommitKernelModule(_context, roiProgram, OpenClRoiKernels.GetKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"OpenCL RoI compilation failed: {ex.Message}");
                }

                // Compile audio kernels (Issue #217 tail).
                try
                {
                    var audioProgram = CompileOrLoadCached(OpenClAudioKernels.GetSource(), optimizationFlags, "Audio kernels");
                    CommitKernelModule(_context, audioProgram, OpenClAudioKernels.GetKernelNames());
                }
                catch (Exception ex)
                {
                    System.Diagnostics.Debug.WriteLine($"OpenCL Audio compilation failed: {ex.Message}");
                }

                // Linalg decomposition kernels (#211 moat #2). Compilation
                // failure flips _linalgAvailable=false and surfaces via
                // <see cref="LinalgAvailable"/> so callers can route to CPU
                // instead of hitting a late runtime throw from GetLinalgKernel.
                try
                {
                    var linalgProgram = CompileOrLoadCached(OpenClLinalgKernels.GetSource(), optimizationFlags, "Linalg kernels");
                    _programs.Add(linalgProgram);
                    foreach (var name in OpenClLinalgKernels.GetKernelNames())
                        _kernelCache[name] = new DirectOpenClKernel(_context, linalgProgram, name);
                    _linalgAvailable = true;
                }
                catch (Exception ex)
                {
                    _linalgAvailable = false;
                    _linalgCompileError = ex.Message;
                    // Surface via Debug + Console (the latter ensures Release
                    // builds still see the warning) so the capability gate
                    // isn't silent in production. Callers gate on LinalgAvailable.
                    System.Diagnostics.Debug.WriteLine($"OpenCL Linalg compilation failed: {ex.Message}");
                    Console.Error.WriteLine(
                        $"[AiDotNet.Tensors][OpenCL] Parity-211 linalg kernels failed to compile; " +
                        $"routing to CPU. Reason: {ex.Message}");
                }

                // The modules an op used to compile on its first call are built here, so every kernel this backend
                // looks up is in the cache once it is constructed (KernelLookupIntegrityTests). Each records itself as
                // unavailable when it fails to compile, and its ops then decline to the general path.
                SumAroundKeptReady();
                ConvGemmEpilogueReady();
                ShortAttentionReady();
                StatisticConversionsReady();
                RowMlpReady();
            }
            catch (Exception ex)
            {
                System.Diagnostics.Debug.WriteLine($"Kernel compilation failed: {ex.Message}");
                throw;
            }
        }

        /// <summary>
        /// Calculates optimal 2D work group sizes based on GPU capabilities.
        /// </summary>
        /// <param name="globalSizeX">The global size in X dimension</param>
        /// <param name="globalSizeY">The global size in Y dimension</param>
        /// <returns>Tuple of (localSizeX, localSizeY) that respects GPU limits</returns>
        private (int localSizeX, int localSizeY) CalculateOptimalWorkGroupSize(int globalSizeX, int globalSizeY)
        {
            // Start with ideal tile size (16x16 = 256 is a common sweet spot)
            int idealSize = 16;

            // Get per-dimension limits
            ulong maxX = _maxWorkItemSizes.Length > 0 ? _maxWorkItemSizes[0] : 256;
            ulong maxY = _maxWorkItemSizes.Length > 1 ? _maxWorkItemSizes[1] : 256;
            ulong maxTotal = _maxWorkGroupSize > 0 ? _maxWorkGroupSize : 256;

            // Calculate the largest square that fits within constraints
            int localSizeX = idealSize;
            int localSizeY = idealSize;

            // Ensure we don't exceed per-dimension limits
            localSizeX = Math.Min(localSizeX, (int)maxX);
            localSizeY = Math.Min(localSizeY, (int)maxY);

            // Ensure product doesn't exceed total work group size
            while ((ulong)(localSizeX * localSizeY) > maxTotal && localSizeX > 1 && localSizeY > 1)
            {
                // Reduce the larger dimension first
                if (localSizeX >= localSizeY)
                    localSizeX /= 2;
                else
                    localSizeY /= 2;
            }

            // Ensure local size doesn't exceed global size (avoids wasted work items)
            localSizeX = Math.Min(localSizeX, globalSizeX);
            localSizeY = Math.Min(localSizeY, globalSizeY);

            // Ensure we have at least 1
            localSizeX = Math.Max(localSizeX, 1);
            localSizeY = Math.Max(localSizeY, 1);

            return (localSizeX, localSizeY);
        }

        /// <summary>
        /// Calculates optimal 1D work group size based on GPU capabilities.
        /// </summary>
        /// <param name="globalSize">The global size</param>
        /// <returns>Optimal local size that respects GPU limits</returns>
        // Owns a freshly compiled program and the kernels built from it until Commit hands them to the backend. Disposing a
        // stage that was never committed releases them, so a kernel that fails to build leaves nothing unowned.
        private sealed class StagedKernelModule : IDisposable
        {
            private DirectOpenClProgram? _program;
            internal System.Collections.Generic.List<(string Name, DirectOpenClKernel Kernel)> Kernels { get; } =
                new System.Collections.Generic.List<(string Name, DirectOpenClKernel Kernel)>();

            internal StagedKernelModule(DirectOpenClProgram program) => _program = program;

            internal System.Collections.Generic.List<(string Name, DirectOpenClKernel Kernel)> Commit()
            {
                _program = null;
                return Kernels;
            }

            public void Dispose()
            {
                if (_program is null) return;
                foreach (var (_, kernel) in Kernels) kernel.Dispose();
                _program.Dispose();
                _program = null;
            }
        }

        // Builds every named kernel from a freshly compiled program and commits program and kernels together. Until the
        // commit nothing in _programs or _kernelCache owns them, so a kernel that fails to build releases everything this
        // call staged (kernels and program) before the failure propagates to the caller's catch. With skipCached, names
        // another module already registered keep their existing kernel.
        private void CommitKernelModule(DirectOpenClContext context, DirectOpenClProgram program,
            System.Collections.Generic.IEnumerable<string> names, bool skipCached = false)
        {
            using var staged = new StagedKernelModule(program);
            foreach (var name in names.Where(n => !skipCached || !_kernelCache.ContainsKey(n)))
                staged.Kernels.Add((name, new DirectOpenClKernel(context, program, name)));
            var kernels = staged.Commit();
            _programs.Add(program);
            foreach (var (name, kernel) in kernels) _kernelCache[name] = kernel;
        }

        // One Winograd kernel group as its own program, so one group's build failure cannot drop the other's
        // candidates. A failure leaves the group's names absent from _kernelCache, which is what readiness reads.
        private void CompileWinogradModule(WinogradKernelGroup group, string label)
        {
            var context = _context;
            if (context is null) return;
            try
            {
                var program = CompileOrLoadCached(
                    WinogradF23KernelTemplate.GetModuleSource(WinogradKernelDialect.OpenCl, group),
                    OpenClBuildOptions.SafeMathFlags, label);
                CommitKernelModule(context, program, WinogradF23KernelTemplate.GetKernelNames(group));
            }
            catch (Exception ex)
            {
                System.Diagnostics.Trace.TraceWarning($"OpenCL {label} unavailable: {ex.Message}");
            }
        }

        // The largest work-group CL_KERNEL_WORK_GROUP_SIZE allows for one kernel, or zero when the driver does not
        // answer. Register pressure and the local allocation push this below CL_DEVICE_MAX_WORK_GROUP_SIZE per kernel.
        internal int KernelWorkGroupSize(string name)
        {
            var context = _context;
            if (context is null || !_kernelCache.TryGetValue(name, out var kernel)) return 0;
            var reported = OpenClNativeBindings.GetKernelWorkGroupInfoSizeT(kernel.Handle, context.Device,
                OpenClNativeBindings.CL_KERNEL_WORK_GROUP_SIZE);
            return reported == UIntPtr.Zero ? 0 : (int)Math.Min(reported.ToUInt64(), (ulong)int.MaxValue);
        }

        private int CalculateOptimalWorkGroupSize1D(int globalSize)
        {
            // Start with ideal size (256 is common)
            int idealSize = 256;

            ulong maxX = _maxWorkItemSizes.Length > 0 ? _maxWorkItemSizes[0] : 256;
            ulong maxTotal = _maxWorkGroupSize > 0 ? _maxWorkGroupSize : 256;

            int localSize = Math.Min(idealSize, (int)Math.Min(maxX, maxTotal));
            localSize = Math.Min(localSize, globalSize);
            localSize = Math.Max(localSize, 1);

            return localSize;
        }

        private int ClampLocalSizeForKernel(DirectOpenClKernel kernel, int localSize, int localElementBytes)
        {
            if (_context == null)
                return localSize;

            var kernelMaxSize = OpenClNativeBindings.GetKernelWorkGroupInfoSizeT(
                kernel.Handle,
                _context.Device,
                OpenClNativeBindings.CL_KERNEL_WORK_GROUP_SIZE);
            if (kernelMaxSize != UIntPtr.Zero)
            {
                var max = (int)Math.Min(kernelMaxSize.ToUInt64(), (ulong)int.MaxValue);
                if (max > 0)
                {
                    localSize = Math.Min(localSize, max);
                }
            }

            if (_context.LocalMemSize > 0 && localElementBytes > 0)
            {
                var maxByMem = (int)Math.Min(_context.LocalMemSize / (ulong)localElementBytes, (ulong)int.MaxValue);
                if (maxByMem > 0)
                {
                    localSize = Math.Min(localSize, maxByMem);
                }
            }

            return Math.Max(localSize, 1);
        }

        private string GetDeviceSignature()
        {
            if (_context == null)
                return string.Empty;

            return $"{_context.DeviceVendor}|{_context.DeviceName}|{_context.DriverVersion}|{_context.OpenClVersion}";
        }

        private static bool ShouldUseVendorGemm(int m, int n, int k, bool offlineEnabled)
        {
            GemmImplementationPreference preference = GetGemmImplementationPreference();
            if (preference == GemmImplementationPreference.BuiltIn)
            {
                return false;
            }

            if (preference == GemmImplementationPreference.Vendor)
            {
                return true;
            }

            if (offlineEnabled)
            {
                return false;
            }

            long work;
            try
            {
                work = checked((long)m * n * k);
            }
            catch (OverflowException)
            {
                work = long.MaxValue;
            }
            return work >= GpuGemmOptions.VendorGemmThreshold;
        }

        private static GemmImplementationPreference GetGemmImplementationPreference() => GpuGemmOptions.Implementation switch
        {
            GpuGemmImplementation.Vendor => GemmImplementationPreference.Vendor,
            GpuGemmImplementation.BuiltIn => GemmImplementationPreference.BuiltIn,
            _ => GemmImplementationPreference.Automatic,
        };

        private static OfflineTuningMode GetOfflineTuningMode() => GpuGemmOptions.TuningMode switch
        {
            GpuGemmTuningMode.Exhaustive => OfflineTuningMode.Exhaustive,
            GpuGemmTuningMode.Evolutionary => OfflineTuningMode.Evolutionary,
            _ => OfflineTuningMode.Disabled,
        };

        private void ConfigureOfflineTuning()
        {
            bool enableDiag = GpuGemmOptions.TuningDiagnostics;
            if (enableDiag)
                EnableTuningDiagnostics = true;

            var logPath = GpuGemmOptions.TuningLogFile;
            if (!string.IsNullOrWhiteSpace(logPath))
                GemmAutoTuner.LogFilePath = logPath;

            var csvPath = GpuGemmOptions.TuningTrialCsvFile;
            if (!string.IsNullOrWhiteSpace(csvPath))
                GemmAutoTuner.TrialLogFilePath = csvPath;

            if (GpuGemmOptions.TuningProgressInterval is { } progress)
                GemmAutoTuner.ProgressInterval = progress;

            GemmAutoTuner.TrialHeartbeatSeconds = GpuGemmOptions.TuningHeartbeatSeconds ?? (GemmAutoTuner.EnableProgress ? 10 : 0);

            if (_logger != null)
            {
                GemmAutoTuner.Logger = _logger;
            }
            else if (enableDiag && GemmAutoTuner.Logger == null)
            {
                GemmAutoTuner.Logger = new SimpleConsoleLogger();
            }
        }

        private sealed class SimpleConsoleLogger : ILogger
        {
            private sealed class NullScope : IDisposable
            {
                public static readonly NullScope Instance = new();
                public void Dispose() { }
            }

            public IDisposable BeginScope<TState>(TState state) where TState : notnull => NullScope.Instance;
            public bool IsEnabled(LogLevel logLevel) => logLevel >= LogLevel.Information;

            public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception,
                Func<TState, Exception?, string> formatter)
            {
                if (!IsEnabled(logLevel))
                    return;

                string message = formatter(state, exception);
                if (exception != null)
                    message = $"{message} ({exception.GetType().Name}: {exception.Message})";

                var color = GetDiagColor(message);
                if (color.HasValue)
                {
                    var previous = Console.ForegroundColor;
                    Console.ForegroundColor = color.Value;
                    WriteDiag(message);
                    Console.ForegroundColor = previous;
                }
                else
                {
                    WriteDiag(message);
                }
            }

            private static ConsoleColor? GetDiagColor(string message)
            {
                if (message.Contains("Diag[HIGH]", StringComparison.OrdinalIgnoreCase))
                    return ConsoleColor.Red;
                if (message.Contains("Diag[MED]", StringComparison.OrdinalIgnoreCase))
                    return ConsoleColor.Yellow;
                if (message.Contains("Diag[LOW]", StringComparison.OrdinalIgnoreCase))
                    return ConsoleColor.Green;
                return null;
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
            ulong maxAlloc = _context?.MaxMemAllocSize ?? 0;
            if (roundedBytes <= 0 || (maxAlloc > 0 && (ulong)roundedBytes > maxAlloc))
            {
                return requestedSize;
            }

            // Last, since it reserves the padding.
            return ModelGpuMemory.TryReservePadding((long)(rounded - requestedSize) * elementSizeBytes) ? rounded : requestedSize;
        }

        public IGpuBuffer AllocateBuffer([ReadOnlyOperand] float[] data)
        {
            if (ModelGpuMemory.For(this) is { } modelMemory)
            {
                using var admission = modelMemory.Begin(BufferAllocationDiagnostics.Primitive32Bytes(data));
                return admission.Complete(AllocateBuffer(data));
            }
            if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
            {
                using var request = BufferAllocationDiagnostics.Begin("OpenCL", BufferAllocationDiagnostics.Primitive32Bytes(data));
                return request.Complete(AllocateBuffer(data));
            }
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            GpuLaunchProbe.OnUpload(data, sizeof(float), GpuBackendType.OpenCl);
            InferenceWorkspaceDemandScope.BeforeAllocation(this, data.Length);

            DrainCollectedBuffers();

            var affinity = GpuBufferPoolAffinity.ForNativeQueue(_context.CommandQueue);
            if (_bufferPool.TryRentForBackend(data.Length, affinity, this, out var pooled) && pooled != null)
            {
                pooled.Buffer.CopyFromHost(data);
                pooled.ReclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)data.Length * sizeof(float));
                return pooled;
            }
            if (DeviceMemoryReclaim.CollectOnPoolMiss())
            {
                DirectOpenClGpuBuffer.PendingFrees.Drain();
                if (_bufferPool.TryRentForBackend(data.Length, affinity, this, out pooled) && pooled != null)
                {
                    pooled.Buffer.CopyFromHost(data);
                    pooled.ReclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)data.Length * sizeof(float));
                    return pooled;
                }
            }

            var context = _context;
            int physicalCapacity = ResolvePooledAllocationCapacity(data.Length, sizeof(float));
            DirectOpenClBuffer buffer;
            if (physicalCapacity > data.Length)
            {
                try
                {
                    buffer = AllocateReclaiming(() => new DirectOpenClBuffer(context, physicalCapacity));
                    try
                    {
                        buffer.CopyFromHost(data);
                    }
                    catch
                    {
                        buffer.Dispose();
                        throw;
                    }
                }
                catch (GpuOutOfMemoryException)
                {
                    physicalCapacity = data.Length;
                    buffer = AllocateReclaiming(() => new DirectOpenClBuffer(context, data));
                }
            }
            else
            {
                buffer = AllocateReclaiming(() => new DirectOpenClBuffer(context, data));
            }
            long reclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)physicalCapacity * sizeof(float));
            return new DirectOpenClGpuBuffer(buffer, ReturnOpenClBufferToPool, _memoryAccount, logicalSize: data.Length) { ReclaimEpoch = reclaimEpoch };
        }

        /// <inheritdoc/>
        // OpenCL C has every element type but double, which is the cl_khr_fp64 extension. Half is stored and loaded with
        // the core vload_half / vstore_half whatever cl_khr_fp16 says.
        public bool SupportsElementType(GpuElementType type)
            => (type != GpuElementType.Unspecified && Enum.IsDefined(typeof(GpuElementType), type))
                && (type != GpuElementType.Float64 || (_context?.Extensions.Contains("cl_khr_fp64") ?? false));

        /// <inheritdoc/>
        public IGpuBuffer AllocateBuffer(int size, GpuElementType type) => GpuTypedAllocation.Allocate(this, size, type);

        public IGpuBuffer AllocateBuffer(int size)
        {
            if (ModelGpuMemory.For(this) is { } modelMemory)
                return modelMemory.Allocate((long)size * sizeof(float), (this, size),
                    static state => state.Item1.AllocateBuffer(state.Item2));
            if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
                return BufferAllocationDiagnostics.Observe("OpenCL", (long)size * sizeof(float), (this, size),
                    static state => state.Item1.AllocateBuffer(state.Item2));
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            InferenceWorkspaceDemandScope.BeforeAllocation(this, size);

            DrainCollectedBuffers();

            var affinity = GpuBufferPoolAffinity.ForNativeQueue(_context.CommandQueue);
            if (_bufferPool.TryRentForBackend(size, affinity, this, out var pooled) && pooled != null)
            {
                pooled.ReclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)size * sizeof(float));
                return pooled;
            }
            // A result nobody disposed returns to the pool only when the GC finalizes it, and a GPU forward allocates too
            // little managed memory to collect often: each miss became a driver allocation (41% of a ResNet-50 GPU
            // inference call). Collect on a miss, as the Vulkan allocator does, and look again.
            if (DeviceMemoryReclaim.CollectOnPoolMiss())
            {
                DirectOpenClGpuBuffer.PendingFrees.Drain();
                if (_bufferPool.TryRentForBackend(size, affinity, this, out pooled) && pooled != null)
                {
                    pooled.ReclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)size * sizeof(float));
                    return pooled;
                }
            }

            var context = _context;
            int physicalCapacity = ResolvePooledAllocationCapacity(size, sizeof(float));
            DirectOpenClBuffer buffer;
            try
            {
                buffer = AllocateReclaiming(() => new DirectOpenClBuffer(context, physicalCapacity));
            }
            catch (GpuOutOfMemoryException) when (physicalCapacity > size)
            {
                physicalCapacity = size;
                buffer = AllocateReclaiming(() => new DirectOpenClBuffer(context, size));
            }
            long reclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)physicalCapacity * sizeof(float));
            return new DirectOpenClGpuBuffer(buffer, ReturnOpenClBufferToPool, _memoryAccount, logicalSize: size) { ReclaimEpoch = reclaimEpoch };
        }

        /// <summary>
        /// Runs the frees queued by buffers the GC collected (returning them to their pool). Every allocation does this, the pooled ones included: it
        /// used to happen only on a pool miss, and a steady training loop almost never misses, so the device memory of
        /// every collected result waited for the next miss (measured on an MLP with a ~10 MB working set: 20-330 MB
        /// live, and steps of 38-160 ms whenever a miss finally freed hundreds of buffers at once).
        /// </summary>
        private void DrainCollectedBuffers()
        {
            if (!DirectOpenClGpuBuffer.PendingFrees.IsEmpty) DirectOpenClGpuBuffer.PendingFrees.Drain();
            // Retired buffers (released behind a completion marker) are still reaped only on a pool miss: polling every
            // marker on every allocation cost about a second per GPU test in a long run.
        }

        /// <summary>
        /// Creates a device buffer after running the frees queued by collected buffers; on out-of-memory collects
        /// unreachable buffers, runs their frees, drains the pool and retries once (see <see cref="DeviceMemoryReclaim"/>).
        /// </summary>
        private TBuffer AllocateReclaiming<TBuffer>(Func<TBuffer> create)
        {
            if (!DirectOpenClGpuBuffer.PendingFrees.IsEmpty) DirectOpenClGpuBuffer.PendingFrees.Drain();
            return DeviceMemoryReclaim.AllocateWithRetry(create, ex => ex is GpuOutOfMemoryException, () =>
            {
                DirectOpenClGpuBuffer.PendingFrees.Drain();
                _bufferPool.DrainAll();
            });
        }

        private void ReturnOpenClBufferToPool(DirectOpenClGpuBuffer buffer)
        {
            var context = _context;
            if (context is null || _disposed)
            {
                buffer.Release();
                return;
            }

            IntPtr lastQueue;
            lock (DirectOpenClSubmission.Gate)
                lastQueue = buffer.Buffer.LastSubmissionQueue;
            if (lastQueue == IntPtr.Zero)
                lastQueue = context.CommandQueue;
            _bufferPool.Return(buffer, GpuBufferPoolAffinity.ForNativeQueue(lastQueue));
        }

        public float[] DownloadBuffer(IGpuBuffer buffer)
        {
            GpuFloatLayout.Require(buffer, nameof(DownloadBuffer));
            var openClBuffer = (DirectOpenClGpuBuffer)buffer;
            GpuLaunchProbe.OnReadback((long)buffer.Size * sizeof(float), GpuBackendType.OpenCl);
            return openClBuffer.Download();
        }

        public void DownloadBuffer(IGpuBuffer buffer, float[] destination)
        {
            if (buffer is null) throw new ArgumentNullException(nameof(buffer));
            if (destination is null) throw new ArgumentNullException(nameof(destination));
            GpuFloatLayout.Require(buffer, nameof(DownloadBuffer));
            var openClBuffer = (DirectOpenClGpuBuffer)buffer;
            if (openClBuffer.Handle == IntPtr.Zero)
                throw new ObjectDisposedException(nameof(buffer), "GPU buffer was released before its download.");
            if (destination.Length < openClBuffer.Size)
                throw new ArgumentException("Destination array is too small.", nameof(destination));
            if (openClBuffer.Size == 0) return;
            GpuLaunchProbe.OnReadback((long)buffer.Size * sizeof(float), GpuBackendType.OpenCl);
            openClBuffer.Download(destination);
        }

        public byte[] DownloadByteBuffer(IGpuBuffer buffer, int byteCount)
        {
            if (byteCount < 0)
                throw new ArgumentOutOfRangeException(nameof(byteCount), "Byte count must be non-negative.");
            if (buffer is DirectOpenClGpuBuffer wordBuffer)
            {
                // A float or int buffer: its bytes are its 4-byte elements, read back unconverted (the read is a
                // memory copy, so an int's bits survive the float array). CUDA and HIP read any buffer by handle.
                if (byteCount > wordBuffer.SizeInBytes)
                    throw new ArgumentException($"Requested byte count ({byteCount}) exceeds buffer capacity ({wordBuffer.SizeInBytes}).", nameof(byteCount));
                var bytes = new byte[byteCount];
                if (byteCount == 0) return bytes;
                // Only the words that cover the request: a few bytes of a large buffer must not cost its whole read.
                int words = (int)(((long)byteCount + sizeof(float) - 1) / sizeof(float));
                GpuLaunchProbe.OnReadback((long)words * sizeof(float), GpuBackendType.OpenCl);
                Buffer.BlockCopy(wordBuffer.Buffer.ToArray(words), 0, bytes, 0, byteCount);
                return bytes;
            }

            if (buffer is not DirectOpenClGpuByteBuffer byteBuffer)
                throw new ArgumentException("Buffer must be an OpenCL buffer of this backend.", nameof(buffer));
            if (byteCount > byteBuffer.SizeInBytes)
                throw new ArgumentException($"Requested byte count ({byteCount}) exceeds buffer capacity ({byteBuffer.SizeInBytes}).", nameof(byteCount));
            GpuLaunchProbe.OnReadback(byteCount, GpuBackendType.OpenCl);

            var result = new byte[byteCount];
            if (byteCount == 0)
                return result;

            var full = byteBuffer.Download();
            Array.Copy(full, result, byteCount);
            return result;
        }

        public void UploadByteBuffer(IGpuBuffer buffer, byte[] data)
        {
            if (data is null)
                throw new ArgumentNullException(nameof(data));
            if (buffer is not DirectOpenClGpuByteBuffer byteBuffer)
                throw new ArgumentException("Buffer must be a DirectOpenClGpuByteBuffer.", nameof(buffer));
            if (data.Length > byteBuffer.SizeInBytes)
                throw new ArgumentException($"Host data ({data.Length} bytes) exceeds buffer capacity ({byteBuffer.SizeInBytes} bytes).", nameof(data));
            GpuLaunchProbe.OnUpload(data, sizeof(byte), GpuBackendType.OpenCl);

            byteBuffer.Upload(data);
        }

        public void Copy(IGpuBuffer source, int srcOffset, IGpuBuffer destination, int destOffset, int size)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            // Offsets and size count elements of the buffers' type (a double copy moves eight bytes an element).
            ulong width = (ulong)GpuCopyLayout.CheckedElementBytes(source, srcOffset, destination, destOffset, size, nameof(Copy));
            var (srcMemory, srcHandle) = CopyOperand(source, nameof(source));
            var (destMemory, destHandle) = CopyOperand(destination, nameof(destination));
            var srcOffsetBytes = new UIntPtr((ulong)srcOffset * width);
            var destOffsetBytes = new UIntPtr((ulong)destOffset * width);
            var sizeBytes = new UIntPtr((ulong)size * width);
            // A range copied onto itself moves nothing.
            if (srcHandle == destHandle && srcOffset == destOffset) return;
            if (srcHandle == destHandle
                && GpuCopyLayout.Overlaps((long)srcOffset * (long)width, (long)destOffset * (long)width, (long)size * (long)width))
            {
                GpuCopyLayout.ThroughScratch(this, source, srcOffset, destination, destOffset, size);
                return;
            }

            GpuLaunchProbe.OnLaunch(); // device-to-device copy = GPU-resident work (keeps data on device)
            int err = EnqueueTrackedCopy(
                _context.CommandQueue,
                srcMemory,
                destMemory,
                srcHandle,
                destHandle,
                srcOffsetBytes,
                destOffsetBytes,
                sizeBytes);

            if (err != OpenClNativeBindings.CL_SUCCESS)
                throw new InvalidOperationException($"OpenCL copy failed: {err}");
        }

        // The memory object and handle of a copy operand: a float-pool buffer, or a byte allocation holding typed
        // elements (double, half, the narrow integers).
        private static (IDirectOpenClMemoryObject Memory, IntPtr Handle) CopyOperand(IGpuBuffer buffer, string name)
            => buffer switch
            {
                DirectOpenClGpuBuffer floats => (floats.Buffer, floats.Buffer.Handle),
                DirectOpenClGpuByteBuffer bytes => (bytes.Buffer, bytes.Buffer.Handle),
                null => throw new ArgumentNullException(name),
                _ => throw new ArgumentException($"A {buffer.GetType().Name} is not an OpenCL buffer.", name),
            };

        private static int EnqueueTrackedCopy(
            IntPtr commandQueue,
            IDirectOpenClMemoryObject source,
            IDirectOpenClMemoryObject destination,
            IntPtr sourceHandle,
            IntPtr destinationHandle,
            UIntPtr sourceOffset,
            UIntPtr destinationOffset,
            UIntPtr byteCount)
        {
            var memories = DirectOpenClSubmission.GetDirectSubmissionMemories(source, destination);
            try
            {
                lock (DirectOpenClSubmission.Gate)
                {
                    using var waits = DirectOpenClSubmission.PrepareLocked(commandQueue, memories);
                    int err = OpenClNativeBindings.EnqueueCopyBuffer(
                        commandQueue,
                        sourceHandle,
                        destinationHandle,
                        sourceOffset,
                        destinationOffset,
                        byteCount,
                        waits.Count,
                        waits.Pointer,
                        IntPtr.Zero);
                    if (err == OpenClNativeBindings.CL_SUCCESS)
                        DirectOpenClSubmission.CommitLocked(commandQueue, memories);
                    return err;
                }
            }
            finally
            {
                DirectOpenClSubmission.ReleaseDirectSubmissionMemories(memories);
            }
        }

        #endregion

        #region GEMM Operations

        private bool TryGetTunedConfig(int M, int N, int K, out GemmConfig config)
        {
            config = default;
            var key = (M, N, K);
            OfflineTuningMode tuningMode = GetOfflineTuningMode();
            bool offlineEnabled = tuningMode != OfflineTuningMode.Disabled;
            bool useExhaustive = tuningMode == OfflineTuningMode.Exhaustive;
            if (offlineEnabled)
                ConfigureOfflineTuning();

            GemmConfig? fallbackConfig = null;
            lock (_tunedConfigLock)
            {
                if (_tunedConfigCache.TryGetValue(key, out var cachedConfig))
                {
                    if (!offlineEnabled)
                    {
                        config = cachedConfig;
                        return true;
                    }

                    fallbackConfig = cachedConfig;
                }
            }

            try
            {
                string deviceSignature = GetDeviceSignature();
                using var database = new GemmTuningDatabase(deviceSignature: deviceSignature);
                if (offlineEnabled && GpuGemmOptions.ResetTuningDatabase && !_tuningDbResetDone)
                {
                    database.Clear();
                    lock (_tunedConfigLock)
                    {
                        _tunedConfigCache.Clear();
                    }
                    fallbackConfig = null;
                    _tuningDbResetDone = true;
                }

                var cachedEntry = database.GetBestConfigWithGflops(M, N, K);
                if (cachedEntry.HasValue && cachedEntry.Value.GFlops > 0)
                {
                    var cachedConfig = cachedEntry.Value.Config;
                    var validationError = ValidateDynamicGemmConfig(cachedConfig);
                    if (validationError == null)
                    {
                        fallbackConfig ??= cachedConfig;

                        if (!offlineEnabled)
                        {
                            lock (_tunedConfigLock)
                            {
                                _tunedConfigCache[key] = cachedConfig;
                            }

                            config = cachedConfig;
                            return true;
                        }
                    }

                    if (EnableTuningDiagnostics)
                    {
                        WriteDiag($"[GEMM] Cached config invalid: {validationError}");
                    }
                }

                if (!offlineEnabled)
                    return false;

                if (useExhaustive)
                {
                    var results = RunExhaustiveGemmOptimization(M, N, K);
                    if (results.Length > 0 && results[0].IsValid)
                    {
                        lock (_tunedConfigLock)
                        {
                            _tunedConfigCache[key] = results[0].Config;
                        }

                        config = results[0].Config;
                        return true;
                    }

                    if (fallbackConfig.HasValue)
                    {
                        lock (_tunedConfigLock)
                        {
                            _tunedConfigCache[key] = fallbackConfig.Value;
                        }

                        config = fallbackConfig.Value;
                        return true;
                    }

                    return false;
                }

                int maxTrials = GpuGemmOptions.TuningTrials ?? DefaultBayesianTrials;
                var tunedResults = RunBayesianGemmOptimization(M, N, K, maxTrials);
                if (tunedResults.Length > 0 && tunedResults[0].IsValid)
                {
                    lock (_tunedConfigLock)
                    {
                        _tunedConfigCache[key] = tunedResults[0].Config;
                    }

                    config = tunedResults[0].Config;
                    return true;
                }

                if (fallbackConfig.HasValue)
                {
                    lock (_tunedConfigLock)
                    {
                        _tunedConfigCache[key] = fallbackConfig.Value;
                    }

                    config = fallbackConfig.Value;
                    return true;
                }

                return false;
            }
            catch (Exception ex)
            {
                if (EnableTuningDiagnostics)
                {
                    WriteDiag($"[GEMM] Tuning lookup failed: {ex.Message}");
                }

                return false;
            }
        }

        private bool TryGetClBlastBaselineConfig(out GemmConfig config)
        {
            config = default;
            if (_context == null)
                return false;

            lock (_clblastLock)
            {
                if (_clblastBaselineInitialized)
                {
                    if (_clblastBaselineConfig.HasValue)
                    {
                        config = _clblastBaselineConfig.Value;
                        return true;
                    }

                    return false;
                }

                _clblastBaselineInitialized = true;
                var deviceInfo = ClBlastDeviceInfo.FromContext(_context);
                _clblastCopyParams = ClBlastCopyDatabase.GetParameters(deviceInfo);
                _clblastPadParams = ClBlastPadDatabase.GetParameters(deviceInfo);
                _clblastPadTransposeParams = ClBlastPadTransposeDatabase.GetParameters(deviceInfo);
                _clblastTransposeParams = ClBlastTransposeDatabase.GetParameters(deviceInfo);
                _clblastDirectParams = ClBlastXgemmDirectDatabase.GetParameters(deviceInfo);
                _clblastMinIndirectSize = ClBlastGemmRoutineDatabase.GetXgemmMinIndirectSize(deviceInfo);
                WriteDiag($"[OpenClBackend] CLBlast MinIndirectSize threshold: {_clblastMinIndirectSize} (use INDIRECT for M/N >= {_clblastMinIndirectSize})");

                if (ClBlastXgemmDatabase.TryGetConfig(deviceInfo, out var baseline))
                {
                    _clblastBaselineConfig = baseline;
                    config = baseline;
                    return true;
                }

                // FALLBACK: Use default CLBlast baseline config for devices not in database
                // This is the proven CLBlast Xgemm kernel 0 configuration (2300+ GFLOPS)
                // GEMMK=0, MWG=64, NWG=64, KWG=16, VWM=2, VWN=2, SA=1, SB=1
                var defaultBaseline = new GemmConfig
                {
                    TileM = 64,
                    TileN = 64,
                    TileK = 16,
                    ThreadTileM = 8,
                    ThreadTileN = 8,
                    VectorWidthM = 2,
                    VectorWidthN = 2,
                    UseDoubleBuffering = false,
                    UseVectorizedLoads = true,
                    KReg = 1,
                    KUnroll = 2,
                    UseSubgroupOps = false,
                    StrideM = false,
                    StrideN = true,
                    CacheA = true,
                    CacheB = true,
                    MdimaSize = 16,
                    NdimbSize = 8,
                    UseTrueVectorLDS = true,
                    UseColumnMajorA = true,
                    KernelTemplate = GemmKernelTemplate.ClBlastBaselineK0,
                    KernelName = "clblast_baseline_k0"
                };
                _clblastBaselineConfig = defaultBaseline;
                config = defaultBaseline;
                return true;
            }
        }

        private bool EnsureClBlastPackingKernels()
        {
            if (_context == null)
                return false;

            if (_clblastPackingKernelsReady)
                return true;

            lock (_clblastLock)
            {
                if (_clblastPackingKernelsReady)
                    return true;

                if (_clblastPadParams.DimX <= 0 ||
                    _clblastPadTransposeParams.Tile <= 0 ||
                    _clblastCopyParams.DimX <= 0 ||
                    _clblastTransposeParams.Dim <= 0)
                {
                    var deviceInfo = ClBlastDeviceInfo.FromContext(_context);
                    _clblastCopyParams = ClBlastCopyDatabase.GetParameters(deviceInfo);
                    _clblastPadParams = ClBlastPadDatabase.GetParameters(deviceInfo);
                    _clblastPadTransposeParams = ClBlastPadTransposeDatabase.GetParameters(deviceInfo);
                    _clblastTransposeParams = ClBlastTransposeDatabase.GetParameters(deviceInfo);
                }

                var source = ClBlastPackingKernels.BuildSource(
                    _clblastPadParams,
                    _clblastPadTransposeParams,
                    _clblastCopyParams,
                    _clblastTransposeParams);
                var program = CompileOrLoadCached(source, OpenClBuildOptions.OptimizationFlags, "CLBlast packing kernels");
                _programs.Add(program);

                foreach (var name in ClBlastPackingKernels.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, program, name);
                }

                _clblastPackingKernelsReady = true;
                return true;
            }
        }

        private bool EnsureClBlastDirectKernels()
        {
            if (_context == null)
                return false;

            if (_clblastDirectKernelsReady)
                return true;

            lock (_clblastLock)
            {
                if (_clblastDirectKernelsReady)
                    return true;

                if (_clblastDirectParams.Wgd <= 0 || _clblastDirectParams.MdimCd <= 0 || _clblastDirectParams.NdimCd <= 0)
                {
                    var deviceInfo = ClBlastDeviceInfo.FromContext(_context);
                    _clblastDirectParams = ClBlastXgemmDirectDatabase.GetParameters(deviceInfo);
                }

                var source = ClBlastXgemmDirectKernel.BuildSource(_clblastDirectParams);
                var program = CompileOrLoadCached(source, OpenClBuildOptions.OptimizationFlags, "CLBlast direct kernels");
                _programs.Add(program);

                foreach (var name in ClBlastXgemmDirectKernel.GetKernelNames())
                {
                    _kernelCache[name] = new DirectOpenClKernel(_context, program, name);
                }

                _clblastDirectKernelsReady = true;
                return true;
            }
        }

        private (int globalX, int globalY) GetClBlastPadGlobal(int destOne, int destTwo)
        {
            int globalX = CeilToMultiple(CeilDiv(destOne, _clblastPadParams.WorkPerThreadX), _clblastPadParams.DimX);
            int globalY = CeilToMultiple(CeilDiv(destTwo, _clblastPadParams.WorkPerThreadY), _clblastPadParams.DimY);
            return (globalX, globalY);
        }

        private (int globalX, int globalY) GetClBlastPadTransposeGlobal(int destOne, int destTwo)
        {
            int globalX = CeilToMultiple(CeilDiv(destOne, _clblastPadTransposeParams.WorkPerThread), _clblastPadTransposeParams.Tile);
            int globalY = CeilToMultiple(CeilDiv(destTwo, _clblastPadTransposeParams.WorkPerThread), _clblastPadTransposeParams.Tile);
            return (globalX, globalY);
        }

        private static int CeilToMultiple(int value, int multiple)
        {
            if (multiple <= 0)
                return value;

            return ((value + multiple - 1) / multiple) * multiple;
        }

        private static bool IsMultiple(int value, int multiple)
        {
            return multiple > 0 && value % multiple == 0;
        }

        private void ClBlastCopyMatrix(
            IGpuBuffer src,
            IGpuBuffer dst,
            int srcOne,
            int srcTwo,
            int srcLd,
            int srcOffset,
            int destOne,
            int destTwo,
            int destLd,
            int destOffset,
            bool pad)
        {
            bool useFast = srcOffset == 0 &&
                destOffset == 0 &&
                srcOne == destOne &&
                srcTwo == destTwo &&
                srcLd == destLd;

            if (useFast)
            {
                int vectorWidth = _clblastCopyParams.VectorWidth;
                int workPerThread = _clblastCopyParams.WorkPerThread;
                int dimX = _clblastCopyParams.DimX;
                int dimY = _clblastCopyParams.DimY;
                if (IsMultiple(srcLd, vectorWidth) &&
                    IsMultiple(srcOne, vectorWidth * dimX) &&
                    IsMultiple(srcTwo, workPerThread * dimY))
                {
                    var kernel = _kernelCache["CopyMatrixFast"];
                    kernel.SetArg(0, srcLd);
                    kernel.SetArg(1, ((DirectOpenClGpuBuffer)src).Buffer.Handle);
                    kernel.SetArg(2, ((DirectOpenClGpuBuffer)dst).Buffer.Handle);
                    kernel.SetArg(3, 1.0f);

                    int fastGlobalX = destOne / vectorWidth;
                    int fastGlobalY = destTwo / workPerThread;
                    kernel.Execute2D(fastGlobalX, fastGlobalY, dimX, dimY);
                    return;
                }
            }

            string kernelName = pad ? "CopyPadMatrix" : "CopyMatrix";
            var padKernel = _kernelCache[kernelName];
            padKernel.SetArg(0, srcOne);
            padKernel.SetArg(1, srcTwo);
            padKernel.SetArg(2, srcLd);
            padKernel.SetArg(3, srcOffset);
            padKernel.SetArg(4, ((DirectOpenClGpuBuffer)src).Buffer.Handle);
            padKernel.SetArg(5, destOne);
            padKernel.SetArg(6, destTwo);
            padKernel.SetArg(7, destLd);
            padKernel.SetArg(8, destOffset);
            padKernel.SetArg(9, ((DirectOpenClGpuBuffer)dst).Buffer.Handle);
            padKernel.SetArg(10, 1.0f);
            if (pad)
            {
                padKernel.SetArg(11, 0);
            }
            else
            {
                padKernel.SetArg(11, 0);
                padKernel.SetArg(12, 0);
                padKernel.SetArg(13, 0);
            }

            var (globalX, globalY) = GetClBlastPadGlobal(destOne, destTwo);
            padKernel.Execute2D(globalX, globalY, _clblastPadParams.DimX, _clblastPadParams.DimY);
        }

        private void ClBlastTransposeMatrix(
            IGpuBuffer src,
            IGpuBuffer dst,
            int srcOne,
            int srcTwo,
            int srcLd,
            int srcOffset,
            int destOne,
            int destTwo,
            int destLd,
            int destOffset,
            bool pad)
        {
            bool useFast = srcOffset == 0 &&
                destOffset == 0 &&
                srcOne == destOne &&
                srcTwo == destTwo &&
                srcLd == destLd;

            if (useFast)
            {
                int workPerThread = _clblastTransposeParams.WorkPerThread;
                int dim = _clblastTransposeParams.Dim;
                if (IsMultiple(srcLd, workPerThread) &&
                    IsMultiple(srcOne, workPerThread * dim) &&
                    IsMultiple(srcTwo, workPerThread * dim))
                {
                    var kernel = _kernelCache["TransposeMatrixFast"];
                    kernel.SetArg(0, srcLd);
                    kernel.SetArg(1, ((DirectOpenClGpuBuffer)src).Buffer.Handle);
                    kernel.SetArg(2, ((DirectOpenClGpuBuffer)dst).Buffer.Handle);
                    kernel.SetArg(3, 1.0f);

                    int fastGlobalX = destOne / workPerThread;
                    int fastGlobalY = destTwo / workPerThread;
                    kernel.Execute2D(fastGlobalX, fastGlobalY, dim, dim);
                    return;
                }
            }

            string kernelName = pad ? "TransposePadMatrix" : "TransposeMatrix";
            var padKernel = _kernelCache[kernelName];
            padKernel.SetArg(0, srcOne);
            padKernel.SetArg(1, srcTwo);
            padKernel.SetArg(2, srcLd);
            padKernel.SetArg(3, srcOffset);
            padKernel.SetArg(4, ((DirectOpenClGpuBuffer)src).Buffer.Handle);
            padKernel.SetArg(5, destOne);
            padKernel.SetArg(6, destTwo);
            padKernel.SetArg(7, destLd);
            padKernel.SetArg(8, destOffset);
            padKernel.SetArg(9, ((DirectOpenClGpuBuffer)dst).Buffer.Handle);
            padKernel.SetArg(10, 1.0f);
            if (pad)
            {
                padKernel.SetArg(11, 0);
            }
            else
            {
                padKernel.SetArg(11, 0);
                padKernel.SetArg(12, 0);
                padKernel.SetArg(13, 0);
            }

            var (globalX, globalY) = GetClBlastPadTransposeGlobal(destOne, destTwo);
            int tile = _clblastPadTransposeParams.Tile;
            padKernel.Execute2D(globalX, globalY, tile, tile);
        }

        private bool TryExecuteClBlastDirectGemm(
            IGpuBuffer A,
            IGpuBuffer B,
            IGpuBuffer C,
            int M,
            int N,
            int K,
            float alpha,
            float beta)
        {
            if (!EnsureClBlastDirectKernels())
                return false;

            if (_clblastDirectParams.Wgd <= 0 || _clblastDirectParams.MdimCd <= 0 || _clblastDirectParams.NdimCd <= 0)
                return false;

            const int aOffset = 0;
            const int bOffset = 0;
            const int cOffset = 0;
            int aLd = K;
            int bLd = N;
            int cLd = N;

            // Row-major layout: A and C are treated as transposed, B is not.
            var kernel = _kernelCache["XgemmDirectTN"];
            kernel.SetArg(0, M);
            kernel.SetArg(1, N);
            kernel.SetArg(2, K);
            kernel.SetArg(3, alpha);
            kernel.SetArg(4, beta);
            kernel.SetArg(5, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            kernel.SetArg(6, aOffset);
            kernel.SetArg(7, aLd);
            kernel.SetArg(8, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            kernel.SetArg(9, bOffset);
            kernel.SetArg(10, bLd);
            kernel.SetArg(11, ((DirectOpenClGpuBuffer)C).Buffer.Handle);
            kernel.SetArg(12, cOffset);
            kernel.SetArg(13, cLd);
            kernel.SetArg(14, 1);
            kernel.SetArg(15, 0);
            kernel.SetArg(16, 0);

            int mCeiled = CeilToMultiple(M, _clblastDirectParams.Wgd);
            int nCeiled = CeilToMultiple(N, _clblastDirectParams.Wgd);
            int globalX = (mCeiled * _clblastDirectParams.MdimCd) / _clblastDirectParams.Wgd;
            int globalY = (nCeiled * _clblastDirectParams.NdimCd) / _clblastDirectParams.Wgd;
            kernel.Execute2D(globalX, globalY, _clblastDirectParams.MdimCd, _clblastDirectParams.NdimCd);
            return true;
        }

        /// <summary>
        /// CLBlast's own choice between its two GEMM kernels (<c>Xgemm::UseDirectKernel</c>): the packed indirect
        /// kernel once the problem's volume M·N·K reaches MinIndirectSize³, the direct kernel below it.
        /// </summary>
        /// <remarks>
        /// This used to switch to the indirect kernel as soon as M or N alone reached MinIndirectSize. That sent skinny
        /// problems, such as 32x1024x1024 or 1024x64x1024 (both direct in CLBlast at a threshold of 448), through
        /// padding and packing kernels sized for the long side, at 0.34x and 0.40x the native library's speed.
        /// </remarks>
        /// <summary>
        /// True when the CLBlast library multiplies this problem with its direct kernel. False past the packed-kernel
        /// threshold, or when the device has no threshold entry and the library's choice is not known.
        /// </summary>
        internal bool UsesClBlastDirectKernel(int m, int n, int k)
        {
            TryGetClBlastBaselineConfig(out _);
            return _clblastMinIndirectSize > 0 && !UsesClBlastIndirectKernel(m, n, k, _clblastMinIndirectSize);
        }

        internal static bool UsesClBlastIndirectKernel(int m, int n, int k, int minIndirectSize)
        {
            if (minIndirectSize <= 0) return false;
            long threshold = (long)minIndirectSize * minIndirectSize * minIndirectSize;
            return (long)m * n * k >= threshold;
        }

        private bool TryExecuteClBlastBaselineGemm(
            IGpuBuffer A,
            IGpuBuffer B,
            IGpuBuffer C,
            int M,
            int N,
            int K,
            float alpha,
            float beta,
            GemmConfig config,
            bool allowDirectSubstitution = true)
        {
            // CLBlast uses MinIndirectSize threshold to decide between XgemmDirect and Xgemm kernels.
            // XgemmDirect is faster for small matrices (no packing overhead).
            // Xgemm (indirect) is faster for large matrices (better cache utilization despite packing).
            // For gfx1012 (RX 5500 XT), threshold is 448 - use indirect for M >= 448 or N >= 448.
            bool traceEnabled = AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.OpenClTraceGemm;
            bool forceDirect = AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.OpenClForceDirectGemm;

            // Keep GEMV/vector-like calls on XgemmDirect. The packed indirect
            // row-major swap path is tuned for matrix-shaped GEMM and corrupts
            // N=1 results once M crosses the CLBlast MinIndirectSize threshold.
            bool isVectorLikeGemm = M == 1 || N == 1;
            bool useIndirectPath = !isVectorLikeGemm && UsesClBlastIndirectKernel(M, N, K, _clblastMinIndirectSize);

            // Try direct path only for small matrices (below MinIndirectSize threshold)
            if (allowDirectSubstitution && (!useIndirectPath || forceDirect))
            {
                if (traceEnabled)
                    WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] Trying DIRECT path (M/N < {_clblastMinIndirectSize} or forceDirect={forceDirect})");
                if (TryExecuteClBlastDirectGemm(A, B, C, M, N, K, alpha, beta))
                {
                    if (traceEnabled)
                        WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] SUCCESS: DIRECT path executed");
                    return true;
                }
                if (traceEnabled)
                    WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] DIRECT path failed, trying INDIRECT");
            }
            else if (traceEnabled)
            {
                WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] Skipping DIRECT path (M/N >= {_clblastMinIndirectSize}), using INDIRECT");
            }

            if (_dynamicGemm == null)
            {
                return false;
            }

            if (!EnsureClBlastPackingKernels())
            {
                return false;
            }

            int kReg = config.KReg > 0 ? config.KReg : 1;
            int kUnit = config.TileK * kReg;
            if (config.TileM <= 0 || config.TileN <= 0 || kUnit <= 0)
                return false;

            bool kernel1 = IsClBlastBaselineKernel1(config);

            // ROW-MAJOR SWAP TRICK (Zero-Copy Optimization):
            // For row-major GEMM C = A × B where A(M×K), B(K×N), C(M×N):
            //   C^T = (A × B)^T = B^T × A^T
            // Row-major data reinterpreted as column-major is already transposed!
            // So: column-major computation with swapped args gives row-major result.
            //
            // For GEMMK=0 (kernel1=false):
            // - OLD: Physical transpose A and C (48% overhead!)
            // - NEW: Swap A↔B, M↔N, pass to kernel. Zero data movement!
            //
            // The kernel computes C' = B' × A' in column-major where:
            // - B' = B(K×N row-major) reinterpreted as N×K column-major
            // - A' = A(M×K row-major) reinterpreted as K×M column-major
            // - C' = C(M×N row-major) reinterpreted as N×M column-major
            // Result: C' (column-major N×M) = C (row-major M×N) ✓
            bool useRowMajorSwap = !kernel1;

            // Timing diagnostics (enable with AIDOTNET_GEMM_TIMING=1)
            var timingEnabled = AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.OpenClTimeGemm;
            var sw = timingEnabled ? System.Diagnostics.Stopwatch.StartNew() : null;
            long allocTime = 0, packATime = 0, packBTime = 0, packCTime = 0, gemmTime = 0, unpackCTime = 0;

            if (useRowMajorSwap)
            {
                // Row-major swap trick: Swap A↔B and M↔N for zero-copy operation.
                // After swap: new_M = old_N, new_N = old_M
                // The kernel sees: "A"=B (N×K col-major), "B"=A (K×M col-major), "C"=C (N×M col-major)
                int swappedM = N;
                int swappedN = M;
                int mCeiled = CeilDiv(swappedM, config.TileM) * config.TileM;
                int nCeiled = CeilDiv(swappedN, config.TileN) * config.TileN;
                int kCeiled = CeilDiv(K, kUnit) * kUnit;

                // For the swapped computation, check if padding is needed
                // A (originally B): K×N row-major → N×K column-major, needs to be mCeiled×kCeiled
                // B (originally A): M×K row-major → K×M column-major, needs to be nCeiled×kCeiled
                // C: M×N row-major → N×M column-major, needs to be mCeiled×nCeiled
                bool aNeedsPad = N != mCeiled || K != kCeiled;
                bool bNeedsPad = M != nCeiled || K != kCeiled;
                bool cNeedsPad = N != mCeiled || M != nCeiled;

                long aSize = (long)mCeiled * kCeiled;
                long bSize = (long)nCeiled * kCeiled;
                long cSize = (long)mCeiled * nCeiled;
                if (aSize > int.MaxValue || bSize > int.MaxValue || cSize > int.MaxValue)
                    return false;

                IGpuBuffer? aTemp = null;
                IGpuBuffer? bTemp = null;
                IGpuBuffer? cTemp = null;
                IGpuBuffer aBuf = B;  // Swapped! Original B becomes kernel's A
                IGpuBuffer bBuf = A;  // Swapped! Original A becomes kernel's B
                IGpuBuffer cBuf = C;

                try
                {
                    // Pad "A" (originally B) if needed - NO TRANSPOSE, just copy with padding
                    if (aNeedsPad)
                    {
                        if (sw is not null) { Synchronize(); sw.Restart(); }
                        aTemp = AllocateBuffer((int)aSize);
                        if (sw is not null) { allocTime += sw.ElapsedTicks; sw.Restart(); }
                        // B is K×N row-major. Reinterpreted as column-major, it's N×K.
                        // We need mCeiled×kCeiled = swappedM_ceiled × K_ceiled.
                        // Copy K rows of N elements, with output stride mCeiled.
                        ClBlastCopyMatrix(B, aTemp, N, K, N, 0, mCeiled, kCeiled, mCeiled, 0, true);
                        aBuf = aTemp;
                        if (sw is not null) { Synchronize(); packATime = sw.ElapsedTicks; }
                    }

                    // Materialize "B" (originally A) as A^T — ALWAYS, even when no padding.
                    //
                    // The CLBlast Xgemm kernel's two operands use DIFFERENT load conventions:
                    // it reads its A operand column-major (agm[idm + idk*ld]) but its B operand
                    // row-major/"transposed" (bgm[idk*ld + idn]). The row-major-swap reinterpret
                    // trick (row-major X == column-major X^T) therefore works for the A slot
                    // (agm = original B, passed as-is) but NOT for the B slot: the kernel needs
                    // bgm[k*ld + n] == A[n,k], i.e. the PHYSICAL transpose A^T (K×M, ld=nCeiled).
                    // The previous code copied A un-transposed (and skipped the copy entirely when
                    // no padding was needed), so the kernel contracted the wrong axis and produced
                    // wrong results for every non-symmetric input >= MinIndirectSize (symmetric
                    // inputs like all-ones masked the bug). Transposing A fixes it. (#364 follow-up)
                    {
                        if (sw is not null) { sw.Restart(); }
                        bTemp = AllocateBuffer((int)bSize);
                        if (sw is not null) { allocTime += sw.ElapsedTicks; sw.Restart(); }
                        // A is M×K row-major (one=K cols, two=M rows, ld=K). Transpose to
                        // A^T = K×M, padded to (kCeiled rows × nCeiled cols), ld=nCeiled.
                        ClBlastTransposeMatrix(A, bTemp, K, M, K, 0, nCeiled, kCeiled, nCeiled, 0, true);
                        bBuf = bTemp;
                        if (sw is not null) { Synchronize(); packBTime = sw.ElapsedTicks; }
                    }

                    // Pad C if needed (for beta != 0) - NO TRANSPOSE
                    if (cNeedsPad)
                    {
                        if (sw is not null) { sw.Restart(); }
                        cTemp = AllocateBuffer((int)cSize);
                        if (sw is not null) { allocTime += sw.ElapsedTicks; sw.Restart(); }
                        if (beta != 0.0f)
                        {
                            // C is M×N row-major. Reinterpreted as column-major, it's N×M.
                            // We need mCeiled×nCeiled.
                            ClBlastCopyMatrix(C, cTemp, N, M, N, 0, mCeiled, nCeiled, mCeiled, 0, true);
                            if (sw is not null) { Synchronize(); packCTime = sw.ElapsedTicks; }
                        }
                        cBuf = cTemp;
                    }

                    // Execute GEMM with swapped dimensions
                    if (sw is not null) { sw.Restart(); }
                    if (!TryExecuteDynamicGemm(aBuf, bBuf, cBuf, mCeiled, nCeiled, kCeiled, alpha, beta, config))
                        return false;
                    if (sw is not null) { Synchronize(); gemmTime = sw.ElapsedTicks; }

                    // Copy result back if we used temp buffer - NO TRANSPOSE
                    if (cNeedsPad)
                    {
                        if (sw is not null) { sw.Restart(); }
                        // Result is mCeiled×nCeiled column-major = nCeiled×mCeiled row-major.
                        // But we want M×N row-major. Copy with original dimensions.
                        ClBlastCopyMatrix(cBuf, C, mCeiled, nCeiled, mCeiled, 0, N, M, N, 0, false);
                        if (sw is not null) { Synchronize(); unpackCTime = sw.ElapsedTicks; }
                    }

                    if (timingEnabled)
                    {
                        double ticksPerMs = System.Diagnostics.Stopwatch.Frequency / 1000.0;
                        var total = allocTime + packATime + packBTime + packCTime + gemmTime + unpackCTime;
                        double flops = 2.0 * M * N * K;
                        double gflops = flops / (total / ticksPerMs) / 1e6;
                        WriteDiag($"[TIMING-SWAP {M}x{N}x{K}] Alloc={allocTime / ticksPerMs:F2}ms PackA={packATime / ticksPerMs:F2}ms PackB={packBTime / ticksPerMs:F2}ms GEMM={gemmTime / ticksPerMs:F2}ms UnpackC={unpackCTime / ticksPerMs:F2}ms Total={total / ticksPerMs:F2}ms ({gflops:F0} GFLOPS)");
                    }

                    return true;
                }
                finally
                {
                    cTemp?.Dispose();
                    bTemp?.Dispose();
                    aTemp?.Dispose();
                }
            }
            else
            {
                // GEMMK=1 path (kernel1=true): Original logic without row-major swap
                int mCeiled = CeilDiv(M, config.TileN) * config.TileN;
                int nCeiled = CeilDiv(N, config.TileM) * config.TileM;
                int kCeiled = CeilDiv(K, kUnit) * kUnit;

                int aOne = K;
                int aTwo = M;
                int bOne = N;
                int bTwo = K;
                int cOne = N;
                int cTwo = M;

                int aOneI = kCeiled;
                int aTwoI = mCeiled;
                int bOneI = nCeiled;
                int bTwoI = kCeiled;
                int cOneI = nCeiled;
                int cTwoI = mCeiled;

                bool aNoTemp = aOne == aOneI && aTwo == aTwoI;
                bool bNoTemp = bOne == bOneI && bTwo == bTwoI;
                bool cNoTemp = cOne == cOneI && cTwo == cTwoI;

                long aSize = (long)aOneI * aTwoI;
                long bSize = (long)bOneI * bTwoI;
                long cSize = (long)cOneI * cTwoI;
                if (aSize > int.MaxValue || bSize > int.MaxValue || cSize > int.MaxValue)
                    return false;

                IGpuBuffer? aTemp = null;
                IGpuBuffer? bTemp = null;
                IGpuBuffer? cTemp = null;
                IGpuBuffer aBuf = A;
                IGpuBuffer bBuf = B;
                IGpuBuffer cBuf = C;

                try
                {
                    if (!aNoTemp)
                    {
                        if (sw is not null) { Synchronize(); sw.Restart(); }
                        aTemp = AllocateBuffer((int)aSize);
                        aBuf = aTemp;
                        if (sw is not null) { allocTime += sw.ElapsedTicks; sw.Restart(); }
                        ClBlastCopyMatrix(A, aBuf, aOne, aTwo, aOne, 0, aOneI, aTwoI, aOneI, 0, true);
                        if (sw is not null) { Synchronize(); packATime = sw.ElapsedTicks; }
                    }

                    if (!bNoTemp)
                    {
                        if (sw is not null) { sw.Restart(); }
                        bTemp = AllocateBuffer((int)bSize);
                        bBuf = bTemp;
                        if (sw is not null) { allocTime += sw.ElapsedTicks; sw.Restart(); }
                        ClBlastCopyMatrix(B, bBuf, bOne, bTwo, bOne, 0, bOneI, bTwoI, bOneI, 0, true);
                        if (sw is not null) { Synchronize(); packBTime = sw.ElapsedTicks; }
                    }

                    if (!cNoTemp)
                    {
                        if (sw is not null) { sw.Restart(); }
                        cTemp = AllocateBuffer((int)cSize);
                        cBuf = cTemp;
                        if (sw is not null) { allocTime += sw.ElapsedTicks; sw.Restart(); }
                        if (beta != 0.0f)
                        {
                            ClBlastCopyMatrix(C, cBuf, cOne, cTwo, cOne, 0, cOneI, cTwoI, cOneI, 0, true);
                            if (sw is not null) { Synchronize(); packCTime = sw.ElapsedTicks; }
                        }
                    }

                    if (sw is not null) { sw.Restart(); }
                    if (!TryExecuteDynamicGemm(aBuf, bBuf, cBuf, mCeiled, nCeiled, kCeiled, alpha, beta, config))
                        return false;
                    if (sw is not null) { Synchronize(); gemmTime = sw.ElapsedTicks; }

                    if (!cNoTemp)
                    {
                        if (sw is not null) { sw.Restart(); }
                        ClBlastCopyMatrix(cBuf, C, cOneI, cTwoI, cOneI, 0, cOne, cTwo, cOne, 0, false);
                        if (sw is not null) { Synchronize(); unpackCTime = sw.ElapsedTicks; }
                    }

                    if (timingEnabled)
                    {
                        double ticksPerMs = System.Diagnostics.Stopwatch.Frequency / 1000.0;
                        var total = allocTime + packATime + packBTime + packCTime + gemmTime + unpackCTime;
                        WriteDiag($"[TIMING {M}x{N}x{K}] Alloc={allocTime / ticksPerMs:F2}ms PackA={packATime / ticksPerMs:F2}ms PackB={packBTime / ticksPerMs:F2}ms GEMM={gemmTime / ticksPerMs:F2}ms UnpackC={unpackCTime / ticksPerMs:F2}ms Total={total / ticksPerMs:F2}ms");
                    }

                    return true;
                }
                finally
                {
                    cTemp?.Dispose();
                    bTemp?.Dispose();
                    aTemp?.Dispose();
                }
            }
        }

        private static int CeilDiv(int value, int divisor)
        {
            return (value + divisor - 1) / divisor;
        }

        private void PadCopyMatrix(IGpuBuffer src, IGpuBuffer dst, int srcRows, int srcCols, int dstRows, int dstCols)
        {
            var kernel = _kernelCache["pad_copy"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)src).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)dst).Buffer.Handle);
            kernel.SetArg(2, srcRows);
            kernel.SetArg(3, srcCols);
            kernel.SetArg(4, dstRows);
            kernel.SetArg(5, dstCols);

            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(dstRows, dstCols);
            kernel.Execute2D(dstRows, dstCols, localSizeX, localSizeY);
        }

        private void PadCopyTransposeMatrix(IGpuBuffer src, IGpuBuffer dst, int srcRows, int srcCols, int dstRows, int dstCols)
        {
            var kernel = _kernelCache["pad_copy_transpose"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)src).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)dst).Buffer.Handle);
            kernel.SetArg(2, srcRows);
            kernel.SetArg(3, srcCols);
            kernel.SetArg(4, dstRows);
            kernel.SetArg(5, dstCols);

            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(dstRows, dstCols);
            kernel.Execute2D(dstRows, dstCols, localSizeX, localSizeY);
        }

        private void PadCopyFromColumnMajorMatrix(IGpuBuffer src, IGpuBuffer dst, int srcRows, int srcCols, int dstRows, int dstCols)
        {
            var kernel = _kernelCache["pad_copy_from_column_major"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)src).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)dst).Buffer.Handle);
            kernel.SetArg(2, srcRows);
            kernel.SetArg(3, srcCols);
            kernel.SetArg(4, dstRows);
            kernel.SetArg(5, dstCols);

            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(dstRows, dstCols);
            kernel.Execute2D(dstRows, dstCols, localSizeX, localSizeY);
        }

        private void CopySubmatrix(IGpuBuffer src, IGpuBuffer dst, int rows, int cols, int srcStride, int dstStride)
        {
            var kernel = _kernelCache["copy_submatrix"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)src).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)dst).Buffer.Handle);
            kernel.SetArg(2, rows);
            kernel.SetArg(3, cols);
            kernel.SetArg(4, srcStride);
            kernel.SetArg(5, dstStride);

            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(rows, cols);
            kernel.Execute2D(rows, cols, localSizeX, localSizeY);
        }

        private bool TryExecutePackedDynamicGemm(
            IGpuBuffer A,
            IGpuBuffer B,
            IGpuBuffer C,
            int M,
            int N,
            int K,
            float alpha,
            float beta,
            GemmConfig config,
            bool requireExactConfiguration = false)
        {
            if (IsClBlastBaselineKernel(config))
                return TryExecuteClBlastBaselineGemm(
                    A, B, C, M, N, K, alpha, beta, config,
                    allowDirectSubstitution: !requireExactConfiguration);

            int kReg = config.KReg > 0 ? config.KReg : 1;
            int kUnit = config.TileK * kReg;
            if (config.TileM <= 0 || config.TileN <= 0 || kUnit <= 0)
                return false;

            int mPad = CeilDiv(M, config.TileM) * config.TileM;
            int nPad = CeilDiv(N, config.TileN) * config.TileN;
            int kPad = CeilDiv(K, kUnit) * kUnit;

            bool useColumnMajorA = config.UseColumnMajorA || IsClBlastBaselineKernel0(config);
            bool useColumnMajorC = IsClBlastBaselineKernel0(config);
            bool needsPadding = mPad != M || nPad != N || kPad != K;
            if (!needsPadding && !useColumnMajorA && !useColumnMajorC)
                return TryExecuteDynamicGemm(A, B, C, M, N, K, alpha, beta, config);

            long aSize = (long)mPad * kPad;
            long bSize = (long)kPad * nPad;
            long cSize = (long)mPad * nPad;
            if (aSize > int.MaxValue || bSize > int.MaxValue || cSize > int.MaxValue)
                return false;

            if (EnableTuningDiagnostics)
            {
                WriteDiag($"[GEMM] Packed GEMM: {M}x{N}x{K} -> {mPad}x{nPad}x{kPad}");
            }

            using var aPad = AllocateBuffer(mPad * kPad);
            using var bPad = AllocateBuffer(kPad * nPad);
            using var cPad = AllocateBuffer(mPad * nPad);

            if (useColumnMajorA)
                PadCopyTransposeMatrix(A, aPad, M, K, mPad, kPad);
            else
                PadCopyMatrix(A, aPad, M, K, mPad, kPad);
            PadCopyMatrix(B, bPad, K, N, kPad, nPad);
            if (useColumnMajorC)
            {
                if (beta != 0.0f)
                    PadCopyTransposeMatrix(C, cPad, M, N, mPad, nPad);
                else
                    PadCopyMatrix(C, cPad, 0, 0, mPad, nPad);
            }
            else
            {
                if (beta != 0.0f)
                    PadCopyMatrix(C, cPad, M, N, mPad, nPad);
                else
                    PadCopyMatrix(C, cPad, 0, 0, mPad, nPad);
            }

            if (!TryExecuteDynamicGemm(aPad, bPad, cPad, mPad, nPad, kPad, alpha, beta, config))
                return false;

            if (useColumnMajorC)
                PadCopyFromColumnMajorMatrix(cPad, C, mPad, nPad, M, N);
            else
                CopySubmatrix(cPad, C, M, N, nPad, N);
            return true;
        }

        private static bool IsClBlastBaselineKernel0(GemmConfig config)
        {
            return config.KernelTemplate == GemmKernelTemplate.ClBlastBaselineK0;
        }

        private static bool IsClBlastBaselineKernel1(GemmConfig config)
        {
            return config.KernelTemplate == GemmKernelTemplate.ClBlastBaselineK1;
        }

        private static bool IsClBlastBaselineKernel(GemmConfig config)
        {
            return IsClBlastBaselineKernel0(config) || IsClBlastBaselineKernel1(config);
        }

        private bool TryExecuteDynamicGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha, float beta, GemmConfig config)
        {
            if (_dynamicGemm == null)
                return false;

            var validationError = ValidateDynamicGemmConfig(config);
            if (validationError != null)
            {
                if (EnableTuningDiagnostics)
                {
                    WriteDiag($"[GEMM] Dynamic config invalid: {validationError}");
                }
                return false;
            }

            try
            {
                // Use size-aware kernel selection that falls back to baseline for small matrices
                var kernel = _dynamicGemm.GetKernelForSize(config, M, N, K);
                _dynamicGemm.Execute(kernel, config, A, B, C, M, N, K, alpha, beta);
                return true;
            }
            catch (Exception ex)
            {
                if (EnableTuningDiagnostics)
                {
                    WriteDiag($"[GEMM] Dynamic kernel failed ({config.KernelName}): {ex.Message}");
                }
                return false;
            }
        }

        private string? ValidateDynamicGemmConfig(GemmConfig config)
        {
            DirectOpenClContext context = _context ??
                throw new GpuCapabilityUnavailableException("OpenCL context not available.");
            int maxWorkGroupSize = checked((int)Math.Min(context.MaxWorkGroupSize, (ulong)int.MaxValue));
            int maxWorkItemSizeX = checked((int)Math.Min(
                context.MaxWorkItemSizes.Length > 0
                    ? context.MaxWorkItemSizes[0]
                    : context.MaxWorkGroupSize,
                (ulong)int.MaxValue));
            int maxWorkItemSizeY = checked((int)Math.Min(
                context.MaxWorkItemSizes.Length > 1
                    ? context.MaxWorkItemSizes[1]
                    : context.MaxWorkGroupSize,
                (ulong)int.MaxValue));
            long localMemoryBytes = checked((long)Math.Min(context.LocalMemSize, (ulong)long.MaxValue));
            return DynamicGemmKernel.ValidateConfig(
                config,
                maxWorkGroupSize,
                localMemoryBytes,
                maxWorkItemSizeX,
                maxWorkItemSizeY);
        }

        /// <inheritdoc/>
        public void MatMulTransposed(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
            using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            if (M <= 0 || N <= 0 || K <= 0)
                throw new ArgumentOutOfRangeException(nameof(M), "Matrix dimensions M, N, K must all be positive.");
            if ((long)A.Size < (long)M * K)
                throw new ArgumentException($"A.Size {A.Size} < M*K = {(long)M * K}.", nameof(A));
            if ((long)B.Size < (long)N * K)
                throw new ArgumentException($"B.Size {B.Size} < N*K = {(long)N * K}.", nameof(B));
            if ((long)C.Size < (long)M * N)
                throw new ArgumentException($"C.Size {C.Size} < M*N = {(long)M * N}.", nameof(C));

            if (TryServingDecodeGemv(A, B, C, M, N, K, transB: true, alpha, beta))
            {
                RecordGemmDispatch(OpenClGemmDispatchPath.BuiltInKernel);
                return;
            }

            // CLBlast's direct kernel reads the operands in place, in one launch. Past its packed-kernel threshold the
            // library first copies and pads the operands into buffers it allocates itself, outside the pool (VGG-11's
            // classifier input gradient, 64 x 4096 x 4096, held a 64 MB copy of the weight at every step, which set the
            // model's training memory peak), so those take transposed copies from the pool and an on-device GEMM.
            if (UsesClBlastDirectKernel(M, N, K)
                && TryExecuteClBlastLibraryGemm(ClBlastNative.Transpose.No, ClBlastNative.Transpose.Yes, A, K, B, K, C, M, N, K, alpha, beta))
            {
                // CLBlast enqueues directly through the native OpenCL command queue, bypassing DirectOpenClKernel's
                // dispatch hook.
                GpuLaunchProbe.OnLaunch();
                RecordGemmDispatch(OpenClGemmDispatchPath.ClBlastLibrary);
                return;
            }

            if ((long)M * K + (long)M * N < (long)N * K)
            {
                // B is the largest operand (a weight against a small batch): Cᵀ[N,M] = B[N,K] · Aᵀ[K,M] reads it as
                // stored, so only A and C, the smaller ones, are transposed.
                using var transposedA = AllocateBuffer(K * M);
                using var transposedC = AllocateBuffer(N * M);
                Transpose(A, transposedA, M, K);
                if (beta != 0f) Transpose(C, transposedC, M, N);
                // The register-blocked split-K GEMM, not Gemm: B is large here, and for this shape Gemm's route is
                // CLBlast's packed kernel, which copies a row-major A operand (B) before multiplying.
                if (alpha is 1f && beta is 0f
                    && HasTunedKernel(Kernels.BatchedGemmKernels.Rb64SplitK) && HasTunedKernel(Kernels.BatchedGemmKernels.SplitKReduce))
                {
                    RbSplitKGemm(B, transposedA, transposedC, N, M, K);
                    RecordGemmDispatch(OpenClGemmDispatchPath.BuiltInKernel);
                }
                else
                    Gemm(B, transposedA, transposedC, N, M, K, alpha, beta);
                Transpose(transposedC, C, N, M);
                return;
            }

            using var transposedB = AllocateBuffer(N * K);
            Transpose(B, transposedB, N, K);
            Gemm(A, transposedB, C, M, N, K, alpha, beta);
        }

        public void Gemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
            using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            bool offlineEnabled = GetOfflineTuningMode() != OfflineTuningMode.Disabled;
            RecordGemmDispatch(OpenClGemmDispatchPath.None);

            // A single row (a fully connected layer at batch 1) is a memory-bound GEMV: every weight read once.
            if (TryServingDecodeGemv(A, B, C, M, N, K, transB: false, alpha, beta))
            {
                RecordGemmDispatch(OpenClGemmDispatchPath.BuiltInKernel);
                return;
            }
            if (TryExecuteRowVectorGemv(A, B, C, M, N, K, alpha, beta))
                return;

            // A few outputs over a long K (a classifier head: 32 x 10 x 4096) gave a tiled GEMM a handful of work groups
            // each walking all of K: CLBlast's direct kernel took ~490 us on gfx1012 for 2.6 MFLOP. The register-blocked
            // split-K GEMM spreads K over the device.
            // alpha and beta are exactly the defaults (constant patterns: an exact compare, which is the intent here).
            if (alpha is 1f && beta is 0f && K >= 1024 && (long)((M + 63) / 64) * ((N + 63) / 64) <= 4
                && HasTunedKernel(Kernels.BatchedGemmKernels.Rb64SplitK) && HasTunedKernel(Kernels.BatchedGemmKernels.SplitKReduce))
            {
                RbSplitKGemm(A, B, C, M, N, K);
                RecordGemmDispatch(OpenClGemmDispatchPath.BuiltInKernel);
                return;
            }

            // Per shape, the faster of this established route and the split-K GEMM (OpenClBackend.TunedGemm). Not while
            // offline tuning runs: that measures the route below.
            if (!offlineEnabled && TryTunedGemm(A, B, C, M, N, K, alpha, beta))
                return;

            // A deployment reaches this slot only after the first-party experiment scaffold has
            // compiled it, compared its output with the independent CPU oracle, and applied the
            // paired finalist gate. Give that exact typed deployment priority over generic vendor
            // heuristics; otherwise a successful tuning run would never affect serving.
            if (_dynamicGemm != null &&
                TryGetEvolutionaryGemmDeployment(M, N, K, out GemmConfig evolutionaryConfig) &&
                TryExecutePackedDynamicGemm(
                    A, B, C, M, N, K, alpha, beta, evolutionaryConfig,
                    requireExactConfiguration: true))
            {
                RecordGemmDispatch(OpenClGemmDispatchPath.EvolutionaryNativeKernel);
                return;
            }

            // DIAGNOSTIC TRACING (always prints for debugging)
            bool traceEnabled = AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.OpenClTraceGemm;

            if (ClBlastNative.IsAvailable && ShouldUseVendorGemm(M, N, K, offlineEnabled))
            {
                if (traceEnabled)
                    WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] Trying CLBlast library");

                if (TryExecuteClBlastLibraryGemm(A, B, C, M, N, K, alpha, beta))
                {
                    RecordGemmDispatch(OpenClGemmDispatchPath.ClBlastLibrary);
                    if (traceEnabled)
                        WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] SUCCESS: CLBlast library executed");
                    return;
                }

                if (traceEnabled)
                    WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] FALLBACK: CLBlast library FAILED");
            }
            else if (traceEnabled && !ClBlastNative.IsAvailable)
            {
                WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] SKIP: CLBlast library not available");
            }

            if (!offlineEnabled && TryGetClBlastBaselineConfig(out var baselineConfig))
            {
                if (traceEnabled)
                    WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] Trying CLBlast baseline (TileM={baselineConfig.TileM}, TileN={baselineConfig.TileN}, TileK={baselineConfig.TileK})");

                if (TryExecuteClBlastBaselineGemm(A, B, C, M, N, K, alpha, beta, baselineConfig))
                {
                    RecordGemmDispatch(OpenClGemmDispatchPath.ClBlastGeneratedKernel);
                    if (traceEnabled)
                        WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] SUCCESS: CLBlast baseline executed");
                    return;
                }
                if (traceEnabled)
                    WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] FALLBACK: CLBlast baseline FAILED");
            }
            else
            {
                if (traceEnabled)
                    WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] SKIP: CLBlast baseline not available (offline={offlineEnabled})");
            }

            if (_dynamicGemm != null && M >= 128 && N >= 128 && K >= 64 &&
                TryGetTunedConfig(M, N, K, out var tunedConfig))
            {
                if (traceEnabled)
                    WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] Trying dynamic GEMM");
                if (TryExecutePackedDynamicGemm(A, B, C, M, N, K, alpha, beta, tunedConfig))
                {
                    RecordGemmDispatch(OpenClGemmDispatchPath.LegacyTunedNativeKernel);
                    if (traceEnabled)
                        WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] SUCCESS: Dynamic GEMM executed");
                    return;
                }
                if (traceEnabled)
                    WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] FALLBACK: Dynamic GEMM FAILED");
            }

            // FALLBACK: Using our own kernels (NOT CLBlast identical!)
            if (traceEnabled)
                WriteDiag($"[GEMM-TRACE {M}x{N}x{K}] FALLBACK: Using built-in kernel (NOT CLBlast!)");
            RecordGemmDispatch(OpenClGemmDispatchPath.BuiltInKernel);

            // Choose kernel based on matrix size
            // Use optimized kernel for matrices >= 128 in any dimension
            if (M >= 128 && N >= 128 && K >= 64)
            {
                // Large matrix - use CLBlast-style register-blocked kernel
                // Kernel uses 16x16 work group (256 threads), each computes 4x4 outputs = 64x64 tile
                _logger?.LogWarning("[GEMM {M}x{N}x{K}] FALLBACK kernel: gemm_double_buffered (expected ~30% slower than CLBlast)", M, N, K);
                var kernel = _kernelCache["gemm_double_buffered"];

                kernel.SetArg(0, bufferA.Handle);
                kernel.SetArg(1, bufferB.Handle);
                kernel.SetArg(2, bufferC.Handle);
                kernel.SetArg(3, M);
                kernel.SetArg(4, N);
                kernel.SetArg(5, K);
                kernel.SetArg(6, alpha);
                kernel.SetArg(7, beta);

                // CRITICAL: Correct global work size calculation for tiled kernel
                // Each work group processes a 64x64 output tile
                // Work group size is 16x16 (256 threads)
                // Each thread computes 4x4 outputs
                int numTilesM = (M + GemmKernel.TILE_M - 1) / GemmKernel.TILE_M;  // Number of 64-row tiles
                int numTilesN = (N + GemmKernel.TILE_N - 1) / GemmKernel.TILE_N;  // Number of 64-col tiles
                int globalSizeX = numTilesM * GemmKernel.WG_SIZE_M;  // 16 threads per tile in M
                int globalSizeY = numTilesN * GemmKernel.WG_SIZE_N;  // 16 threads per tile in N

                kernel.Execute2D(globalSizeX, globalSizeY, GemmKernel.WG_SIZE_M, GemmKernel.WG_SIZE_N);
            }
            else
            {
                // Small matrix - use simple kernel (one thread per output)
                var kernel = _kernelCache["gemm_small"];

                kernel.SetArg(0, bufferA.Handle);
                kernel.SetArg(1, bufferB.Handle);
                kernel.SetArg(2, bufferC.Handle);
                kernel.SetArg(3, M);
                kernel.SetArg(4, N);
                kernel.SetArg(5, K);
                kernel.SetArg(6, alpha);
                kernel.SetArg(7, beta);

                // Simple kernel: one thread per output element
                var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(M, N);
                kernel.Execute2D(M, N, localSizeX, localSizeY);
            }

            // Note: Synchronization removed from inner loop - caller should sync when needed
        }

        public IGpuBuffer MatMul(IGpuBuffer A, IGpuBuffer B, int M, int N, int K)
        {
            WriteDiag($"[OpenClBackend.MatMul] Called: {M}x{N}x{K}");
            var C = AllocateBuffer(M * N);
            Gemm(A, B, C, M, N, K, 1.0f, 0.0f);
            return C;
        }

        /// <summary>
        /// CLBlast-style GEMM with RDNA1-optimized parameters.
        /// </summary>
        public void GemmClblastRdna1(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            ExecuteGemmKernel("gemm_clblast_rdna1", A, B, C, M, N, K, alpha, beta, 64, 8);
        }

        /// <summary>
        /// Medium tile GEMM kernel.
        /// </summary>
        public void GemmMediumTile(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            ExecuteGemmKernel("gemm_medium_tile", A, B, C, M, N, K, alpha, beta, 32, 16);
        }

        /// <summary>
        /// Wide vector GEMM kernel.
        /// </summary>
        public void GemmWideVec(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            ExecuteGemmKernel("gemm_wide_vec", A, B, C, M, N, K, alpha, beta, 64, 16);
        }

        /// <summary>
        /// KREG4 GEMM kernel with 4-element register blocking.
        /// </summary>
        public void GemmKreg4(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            ExecuteGemmKernel("gemm_kreg4", A, B, C, M, N, K, alpha, beta, 64, 16);
        }

        /// <summary>
        /// Prefetching GEMM kernel.
        /// </summary>
        public void GemmPrefetch(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            ExecuteGemmKernel("gemm_prefetch", A, B, C, M, N, K, alpha, beta, 64, 16);
        }


        /// <summary>
        /// Simple tiled GEMM kernel.
        /// </summary>
        public void GemmSimple(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            ExecuteGemmKernel("gemm_tiled_simple", A, B, C, M, N, K, alpha, beta, 16, 16);
        }

        /// <summary>
        /// Small tile GEMM kernel.
        /// </summary>
        public void GemmSmallTile(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            ExecuteGemmKernel("gemm_small_tile", A, B, C, M, N, K, alpha, beta, 16, 16);
        }

        /// <summary>
        /// Coalesced GEMM kernel.
        /// </summary>
        public void GemmCoalesced(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            ExecuteGemmKernel("gemm_coalesced", A, B, C, M, N, K, alpha, beta, 32, 16);
        }

        /// <summary>
        /// Vectorized tile GEMM kernel.
        /// </summary>
        public void GemmVectorizedTile(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            ExecuteGemmKernel("gemm_vectorized_tile", A, B, C, M, N, K, alpha, beta, 32, 16);
        }

        /// <summary>
        /// Low register GEMM kernel.
        /// </summary>
        public void GemmLowRegister(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            ExecuteGemmKernel("gemm_low_register", A, B, C, M, N, K, alpha, beta, 32, 16);
        }

        private void ExecuteGemmKernel(string kernelName, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha, float beta, int tileSize, int wgSize)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            var kernel = _kernelCache[kernelName];

            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferB.Handle);
            kernel.SetArg(2, bufferC.Handle);
            kernel.SetArg(3, M);
            kernel.SetArg(4, N);
            kernel.SetArg(5, K);
            kernel.SetArg(6, alpha);
            kernel.SetArg(7, beta);

            int numTilesM = (M + tileSize - 1) / tileSize;
            int numTilesN = (N + tileSize - 1) / tileSize;
            int globalSizeX = numTilesM * wgSize;
            int globalSizeY = numTilesN * wgSize;

            kernel.Execute2D(globalSizeX, globalSizeY, wgSize, wgSize);
        }

        /// <summary>
        /// GPU-resident GEMM that avoids synchronization.
        /// Use this in loops where result stays on GPU for further computation.
        /// Call Synchronize() explicitly when done.
        /// </summary>
        public void GemmAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            Gemm(A, B, C, M, N, K, alpha, beta);
            // No sync - caller will sync when needed
        }

        public void BatchedGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, int batchCount, float alpha = 1.0f, float beta = 0.0f)
        {
            // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
            using var autocast = _gemmAutocast.Round(this, ref A, (long)batchCount * M * K, ref B, (long)batchCount * K * N);
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            if (batchCount <= 0)
                throw new ArgumentException("Batch count must be positive", nameof(batchCount));

            if (M <= 0 || N <= 0) return;

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            // The vendor GEMM per batch item, by element offset into the concatenated buffers: the 16x16-tile kernel below
            // reached about a third of CLBlast's rate on the Winograd convolutions' sixteen per-point GEMMs.
            // A plain product through the register-blocked kernel: on the F(4x4,3x3) convolutions' 36 per-point GEMMs it
            // measured 1.27 / 1.09 / 1.01 ms against CLBlast's 1.58 / 1.34 / 1.27 ms (64/128/256 channels at 224/112/56).
            if (alpha == 1f && beta == 0f
                && _kernelCache.TryGetValue(Kernels.BatchedGemmKernels.Rb64, out var rb))
            {
                // Products of at least 128 x 128 through the 128-tile kernel: 0.85 / 0.93 ms against 0.99 / 1.07 ms on
                // the F(4x4,3x3) convolutions at 256@56 and 128@112.
                if (M >= 128 && N >= 128
                    && _kernelCache.TryGetValue(Kernels.BatchedGemmKernels.Rb128V, out var rb128))
                {
                    rb128.SetArg(0, BufferHandle(A)); rb128.SetArg(1, BufferHandle(B)); rb128.SetArg(2, BufferHandle(C));
                    rb128.SetArg(3, M); rb128.SetArg(4, N); rb128.SetArg(5, K);
                    rb128.Execute3D(RoundUpToMultiple(N, 128) / 8, RoundUpToMultiple(M, 128) / 8, batchCount, 16, 16, 1);
                    return;
                }
                // #1432: the prefetching variant where this kernel would run, once K fills its 32-deep step. Paired on
                // the RX 5500 XT (F(4x4,3x3) per-point GEMMs, 36 batches): 1.65x at 512x49x512, 1.76x at 512x16x512,
                // 1.49x at 512x49x256, 1.19x at 64x3136x64; slower at K = 3 (0.84x), which keeps rb64.
                if (K >= 32 && TryBatchedGemmRb64Prefetch(A, B, C, M, N, K, batchCount)) return;
                rb.SetArg(0, BufferHandle(A)); rb.SetArg(1, BufferHandle(B)); rb.SetArg(2, BufferHandle(C));
                rb.SetArg(3, M); rb.SetArg(4, N); rb.SetArg(5, K);
                rb.Execute3D(RoundUpToMultiple(N, 64) / 4, RoundUpToMultiple(M, 64) / 4, batchCount, 16, 16, 1);
                return;
            }
            if (TryExecuteClBlastBatchedGemm(A, B, C, M, N, K, batchCount, alpha, beta)) return;

            // One 16x16 output tile per work group, the batch in z (see gemm_batched_tiled).
            var kernel = _kernelCache["gemm_batched_tiled"];
            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferB.Handle);
            kernel.SetArg(2, bufferC.Handle);
            kernel.SetArg(3, M);
            kernel.SetArg(4, N);
            kernel.SetArg(5, K);
            kernel.SetArg(6, alpha);
            kernel.SetArg(7, beta);
            kernel.Execute3D(RoundUpToMultiple(N, 16), RoundUpToMultiple(M, 16), batchCount, 16, 16, 1);
            // No Finish: the queue is in order, so every later kernel sees these results, and a host read
            // waits on its own download. A full device sync here stalled the host on every batched GEMM
            // (25% of a ResNet-50 GPU inference call, whose 1x1 convolutions run through it).
        }

        #endregion

        #region Fused Operations

        public IGpuBuffer GemmBiasRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
            => GemmBiasActivation(A, B, bias, M, N, K, mode: 1);

        public IGpuBuffer GemmBiasGelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
            => GemmBiasActivation(A, B, bias, M, N, K, mode: 2);

        /// <summary>
        /// Paged-attention decode for a single query token (P1): out[heads*headDim] =
        /// softmax(scale · Q·K) · V over the sequence, reading K/V from the physical block pool
        /// (layout [maxBlocks, blockSize, heads, headDim]) via <paramref name="blockTable"/> (an int
        /// buffer of physical block ids). headDim &lt;= 256. Matches a standard-attention CPU oracle.
        /// </summary>
        public IGpuBuffer PagedAttentionDecode(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
            int heads, int headDim, int blockSize, int seqLen, float scale)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");
            GpuKernelGuards.Attention(heads, headDim, blockSize, seqLen, nameof(PagedAttentionDecode));
            GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, heads, headDim, blockSize, seqLen, 1, nameof(PagedAttentionDecode));
            var output = AllocateBuffer(heads * headDim);
            try
            {
                var kernel = _kernelCache["paged_attention_decode"];
                kernel.SetArg(0, ((DirectOpenClGpuBuffer)q).Buffer.Handle);
                kernel.SetArg(1, ((DirectOpenClGpuBuffer)kcache).Buffer.Handle);
                kernel.SetArg(2, ((DirectOpenClGpuBuffer)vcache).Buffer.Handle);
                kernel.SetArg(3, ((DirectOpenClGpuBuffer)blockTable).Buffer.Handle);
                kernel.SetArg(4, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                kernel.SetArg(5, heads);
                kernel.SetArg(6, headDim);
                kernel.SetArg(7, blockSize);
                kernel.SetArg(8, seqLen);
                kernel.SetArg(9, scale);
                int local = CalculateOptimalWorkGroupSize1D(heads);
                int global = ((heads + local - 1) / local) * local;
                kernel.Execute1D(global, local);
                return output;
            }
            catch
            {
                output.Dispose();
                throw;
            }
        }

        /// <summary>
        /// Prefill / multi-query paged attention (P1): causal attention for <paramref name="numQueries"/>
        /// query positions (logical positions startPos..startPos+numQueries-1) over K/V read from the
        /// physical block pool via <paramref name="blockTable"/>. Query qi attends to key positions
        /// 0..(startPos+qi). q/out are [numQueries, heads, headDim]; headDim &lt;= 256.
        /// </summary>
        public IGpuBuffer PagedAttentionPrefill(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
            int heads, int headDim, int blockSize, int numQueries, int startPos, float scale)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");
            GpuKernelGuards.Attention(heads, headDim, blockSize, numQueries, nameof(PagedAttentionPrefill));
            if (startPos < 0) throw new ArgumentOutOfRangeException(nameof(startPos));
            GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, heads, headDim, blockSize, checked(startPos + numQueries), numQueries, nameof(PagedAttentionPrefill));
            var output = AllocateBuffer(numQueries * heads * headDim);
            try
            {
                var kernel = _kernelCache["paged_attention_prefill"];
                kernel.SetArg(0, ((DirectOpenClGpuBuffer)q).Buffer.Handle);
                kernel.SetArg(1, ((DirectOpenClGpuBuffer)kcache).Buffer.Handle);
                kernel.SetArg(2, ((DirectOpenClGpuBuffer)vcache).Buffer.Handle);
                kernel.SetArg(3, ((DirectOpenClGpuBuffer)blockTable).Buffer.Handle);
                kernel.SetArg(4, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                kernel.SetArg(5, heads);
                kernel.SetArg(6, headDim);
                kernel.SetArg(7, blockSize);
                kernel.SetArg(8, numQueries);
                kernel.SetArg(9, startPos);
                kernel.SetArg(10, scale);
                int totalItems = numQueries * heads;
                int local = CalculateOptimalWorkGroupSize1D(totalItems);
                int global = ((totalItems + local - 1) / local) * local;
                kernel.Execute1D(global, local);
                return output;
            }
            catch
            {
                output.Dispose();
                throw;
            }
        }

        /// <summary>GQA decode (P1): grouped-query paged attention decode. Query head h shares KV head
        /// h/(heads/kvHeads); K/V pool laid out [maxBlocks, blockSize, kvHeads, headDim]. headDim &lt;= 256.</summary>
        public IGpuBuffer PagedAttentionDecodeGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
            int heads, int kvHeads, int headDim, int blockSize, int seqLen, float scale)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");
            GpuKernelGuards.Attention(heads, headDim, blockSize, seqLen, nameof(PagedAttentionDecodeGqa));
            GpuKernelGuards.Gqa(heads, kvHeads, nameof(PagedAttentionDecodeGqa));
            GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, kvHeads, headDim, blockSize, seqLen, 1, nameof(PagedAttentionDecodeGqa));
            var output = AllocateBuffer(heads * headDim);
            try
            {
                var kernel = _kernelCache["paged_attention_decode_gqa"];
                kernel.SetArg(0, ((DirectOpenClGpuBuffer)q).Buffer.Handle);
                kernel.SetArg(1, ((DirectOpenClGpuBuffer)kcache).Buffer.Handle);
                kernel.SetArg(2, ((DirectOpenClGpuBuffer)vcache).Buffer.Handle);
                kernel.SetArg(3, ((DirectOpenClGpuBuffer)blockTable).Buffer.Handle);
                kernel.SetArg(4, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                kernel.SetArg(5, heads);
                kernel.SetArg(6, kvHeads);
                kernel.SetArg(7, headDim);
                kernel.SetArg(8, blockSize);
                kernel.SetArg(9, seqLen);
                kernel.SetArg(10, scale);
                int local = CalculateOptimalWorkGroupSize1D(heads);
                int global = ((heads + local - 1) / local) * local;
                kernel.Execute1D(global, local);
                return output;
            }
            catch { output.Dispose(); throw; }
        }

        /// <summary>GQA prefill (P1): causal multi-query paged attention with grouped KV heads.</summary>
        public IGpuBuffer PagedAttentionPrefillGqa(IGpuBuffer q, IGpuBuffer kcache, IGpuBuffer vcache, IGpuBuffer blockTable,
            int heads, int kvHeads, int headDim, int blockSize, int numQueries, int startPos, float scale)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");
            GpuKernelGuards.Attention(heads, headDim, blockSize, numQueries, nameof(PagedAttentionPrefillGqa));
            GpuKernelGuards.Gqa(heads, kvHeads, nameof(PagedAttentionPrefillGqa));
            if (startPos < 0) throw new ArgumentOutOfRangeException(nameof(startPos));
            GpuKernelGuards.PagedAttentionBuffers(q, kcache, vcache, blockTable, heads, kvHeads, headDim, blockSize, checked(startPos + numQueries), numQueries, nameof(PagedAttentionPrefillGqa));
            var output = AllocateBuffer(numQueries * heads * headDim);
            try
            {
                var kernel = _kernelCache["paged_attention_prefill_gqa"];
                kernel.SetArg(0, ((DirectOpenClGpuBuffer)q).Buffer.Handle);
                kernel.SetArg(1, ((DirectOpenClGpuBuffer)kcache).Buffer.Handle);
                kernel.SetArg(2, ((DirectOpenClGpuBuffer)vcache).Buffer.Handle);
                kernel.SetArg(3, ((DirectOpenClGpuBuffer)blockTable).Buffer.Handle);
                kernel.SetArg(4, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                kernel.SetArg(5, heads);
                kernel.SetArg(6, kvHeads);
                kernel.SetArg(7, headDim);
                kernel.SetArg(8, blockSize);
                kernel.SetArg(9, numQueries);
                kernel.SetArg(10, startPos);
                kernel.SetArg(11, scale);
                int totalItems = numQueries * heads;
                int local = CalculateOptimalWorkGroupSize1D(totalItems);
                int global = ((totalItems + local - 1) / local) * local;
                kernel.Execute1D(global, local);
                return output;
            }
            catch { output.Dispose(); throw; }
        }

        /// <summary>
        /// Fused decode attention (P2, FlashDecoding): single-query attention for one token per head over
        /// contiguous K/V of shape [seqLen, kvHeads, headDim]. The sequence is split into
        /// <paramref name="splits"/> chunks computed in parallel, then merged with an online-softmax
        /// reduction — parallelising the autoregressive-decode hot path across the KV sequence. GQA via
        /// kvHead = h/(heads/kvHeads); pass <paramref name="kvHeads"/> == heads for standard MHA.
        /// q is [heads*headDim], output is [heads*headDim]; headDim &lt;= 256. Matches a CPU attention oracle.
        /// </summary>
        public IGpuBuffer FlashDecode(IGpuBuffer q, IGpuBuffer k, IGpuBuffer v,
            int heads, int kvHeads, int headDim, int seqLen, float scale, int splits = 0)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");
            GpuKernelGuards.FlashDecode(heads, kvHeads, headDim, seqLen, nameof(FlashDecode));
            GpuKernelGuards.Capacity(q, (long)heads * headDim, nameof(q), nameof(FlashDecode));
            GpuKernelGuards.Capacity(k, (long)seqLen * kvHeads * headDim, nameof(k), nameof(FlashDecode));
            GpuKernelGuards.Capacity(v, (long)seqLen * kvHeads * headDim, nameof(v), nameof(FlashDecode));
            // Default split count: enough to expose parallelism without tiny chunks. Clamp to seqLen.
            int effSplits = splits > 0 ? splits : Math.Min(seqLen, 8);
            if (effSplits > seqLen) effSplits = seqLen;
            int splitLen = (seqLen + effSplits - 1) / effSplits;

            var output = AllocateBuffer(heads * headDim);
            var partialM = AllocateBuffer(heads * effSplits);
            var partialL = AllocateBuffer(heads * effSplits);
            var partialAcc = AllocateBuffer(heads * effSplits * headDim);
            try
            {
                var part = _kernelCache["flash_decode_partial"];
                part.SetArg(0, ((DirectOpenClGpuBuffer)q).Buffer.Handle);
                part.SetArg(1, ((DirectOpenClGpuBuffer)k).Buffer.Handle);
                part.SetArg(2, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
                part.SetArg(3, ((DirectOpenClGpuBuffer)partialM).Buffer.Handle);
                part.SetArg(4, ((DirectOpenClGpuBuffer)partialL).Buffer.Handle);
                part.SetArg(5, ((DirectOpenClGpuBuffer)partialAcc).Buffer.Handle);
                part.SetArg(6, heads);
                part.SetArg(7, kvHeads);
                part.SetArg(8, headDim);
                part.SetArg(9, seqLen);
                part.SetArg(10, effSplits);
                part.SetArg(11, splitLen);
                part.SetArg(12, scale);
                int totalItems = heads * effSplits;
                int localP = CalculateOptimalWorkGroupSize1D(totalItems);
                int globalP = ((totalItems + localP - 1) / localP) * localP;
                part.Execute1D(globalP, localP);

                var reduce = _kernelCache["flash_decode_reduce"];
                reduce.SetArg(0, ((DirectOpenClGpuBuffer)partialM).Buffer.Handle);
                reduce.SetArg(1, ((DirectOpenClGpuBuffer)partialL).Buffer.Handle);
                reduce.SetArg(2, ((DirectOpenClGpuBuffer)partialAcc).Buffer.Handle);
                reduce.SetArg(3, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                reduce.SetArg(4, heads);
                reduce.SetArg(5, headDim);
                reduce.SetArg(6, effSplits);
                int localR = CalculateOptimalWorkGroupSize1D(heads);
                int globalR = ((heads + localR - 1) / localR) * localR;
                reduce.Execute1D(globalR, localR);
                return output;
            }
            catch { output.Dispose(); throw; }
            finally { partialM.Dispose(); partialL.Dispose(); partialAcc.Dispose(); }
        }

        /// <summary>
        /// Weight-only fused dequant-GEMM: <c>C[M,N] = activations[M,K] · dequant(int8 W[K,N])</c>.
        /// Symmetric scales, matching the CPU oracle <c>FusedDequantMatmulKernels.Q8MatMul</c>
        /// (per-tensor when <paramref name="scaleCount"/> == 1, else per-group over the flattened
        /// buffer with <paramref name="groupSize"/>). <paramref name="weightsInt8"/> is a byte buffer
        /// (the sbyte payload reinterpreted as bytes via <see cref="AllocateByteBuffer"/> +
        /// <see cref="UploadByteBuffer"/>); <paramref name="scales"/> is a float buffer. Returns a
        /// freshly allocated float output buffer [M*N].
        /// </summary>
        public IGpuBuffer DequantGemmInt8(
            IGpuBuffer activations, IGpuBuffer weightsInt8, IGpuBuffer scales,
            int M, int K, int N, int groupSize, int scaleCount)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            GpuKernelGuards.DequantGemm(M, K, N, groupSize, scaleCount, nameof(DequantGemmInt8));
            GpuKernelGuards.Capacity(activations, (long)M * K, nameof(activations), nameof(DequantGemmInt8));
            GpuKernelGuards.Capacity(weightsInt8, (long)K * N, nameof(weightsInt8), nameof(DequantGemmInt8));
            GpuKernelGuards.Capacity(scales, scaleCount, nameof(scales), nameof(DequantGemmInt8));

            var output = AllocateBuffer(M * N);
            try
            {
                if (TryDequantGemvInt8NN(activations, weightsInt8, scales, output, M, K, N, groupSize, scaleCount))
                    return output;
                var kernel = _kernelCache["dequant_gemm_int8"];
                kernel.SetArg(0, ((DirectOpenClGpuBuffer)activations).Buffer.Handle);
                kernel.SetArg(1, ((DirectOpenClGpuByteBuffer)weightsInt8).Buffer.Handle);
                kernel.SetArg(2, ((DirectOpenClGpuBuffer)scales).Buffer.Handle);
                kernel.SetArg(3, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                kernel.SetArg(4, M);
                kernel.SetArg(5, K);
                kernel.SetArg(6, N);
                kernel.SetArg(7, groupSize);
                kernel.SetArg(8, scaleCount);

                var (localX, localY) = CalculateOptimalWorkGroupSize(M, N);
                int globalX = ((M + localX - 1) / localX) * localX;
                int globalY = ((N + localY - 1) / localY) * localY;
                kernel.Execute2D(globalX, globalY, localX, localY);
                return output;
            }
            catch
            {
                output.Dispose();
                throw;
            }
        }

        /// <summary>
        /// Weight-only fused dequant-GEMM for int4 weights (2 signed nibbles per byte, low nibble =
        /// even element; matches <c>PackedInt4</c> / llama.cpp Q4_0 and the CPU oracle
        /// <c>FusedDequantMatmulKernels.Q4MatMul</c>). <paramref name="weightsInt4Packed"/> is a byte
        /// buffer of length <c>ceil(K*N/2)</c>; scales are symmetric (per-tensor when
        /// <paramref name="scaleCount"/> == 1, else per-group over the flattened K*N buffer).
        /// </summary>
        public IGpuBuffer DequantGemmInt4(
            IGpuBuffer activations, IGpuBuffer weightsInt4Packed, IGpuBuffer scales,
            int M, int K, int N, int groupSize, int scaleCount)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            GpuKernelGuards.DequantGemm(M, K, N, groupSize, scaleCount, nameof(DequantGemmInt4));
            GpuKernelGuards.Capacity(activations, (long)M * K, nameof(activations), nameof(DequantGemmInt4));
            GpuKernelGuards.Capacity(weightsInt4Packed, ((long)K * N + 1) / 2, nameof(weightsInt4Packed), nameof(DequantGemmInt4));
            GpuKernelGuards.Capacity(scales, scaleCount, nameof(scales), nameof(DequantGemmInt4));

            var output = AllocateBuffer(M * N);
            try
            {
                if (TryDequantGemvInt4NN(activations, weightsInt4Packed, scales, output, M, K, N, groupSize, scaleCount))
                    return output;
                var kernel = _kernelCache["dequant_gemm_int4"];
                kernel.SetArg(0, ((DirectOpenClGpuBuffer)activations).Buffer.Handle);
                kernel.SetArg(1, ((DirectOpenClGpuByteBuffer)weightsInt4Packed).Buffer.Handle);
                kernel.SetArg(2, ((DirectOpenClGpuBuffer)scales).Buffer.Handle);
                kernel.SetArg(3, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                kernel.SetArg(4, M);
                kernel.SetArg(5, K);
                kernel.SetArg(6, N);
                kernel.SetArg(7, groupSize);
                kernel.SetArg(8, scaleCount);

                var (localX, localY) = CalculateOptimalWorkGroupSize(M, N);
                int globalX = ((M + localX - 1) / localX) * localX;
                int globalY = ((N + localY - 1) / localY) * localY;
                kernel.Execute2D(globalX, globalY, localX, localY);
                return output;
            }
            catch
            {
                output.Dispose();
                throw;
            }
        }

        /// <summary>
        /// Weight-only fused dequant-GEMM for OCP FP8 E4M3 weights: <c>C[M,N] = act[M,K] ·
        /// (scale · decode_e4m3(W[K,N]))</c>. <paramref name="weightsFp8"/> is a byte buffer of the
        /// raw fp8 e4m3 bytes (matching <c>Float8E4M3.RawValue</c> / decode via <c>ToFloat</c>);
        /// symmetric scales (per-tensor when <paramref name="scaleCount"/> == 1, else per-group over
        /// the flattened K*N buffer).
        /// </summary>
        public IGpuBuffer DequantGemmFp8E4M3(
            IGpuBuffer activations, IGpuBuffer weightsFp8, IGpuBuffer scales,
            int M, int K, int N, int groupSize, int scaleCount)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            GpuKernelGuards.DequantGemm(M, K, N, groupSize, scaleCount, nameof(DequantGemmFp8E4M3));
            GpuKernelGuards.Capacity(activations, (long)M * K, nameof(activations), nameof(DequantGemmFp8E4M3));
            GpuKernelGuards.Capacity(weightsFp8, (long)K * N, nameof(weightsFp8), nameof(DequantGemmFp8E4M3));
            GpuKernelGuards.Capacity(scales, scaleCount, nameof(scales), nameof(DequantGemmFp8E4M3));

            var output = AllocateBuffer(M * N);
            try
            {
                var kernel = _kernelCache["dequant_gemm_fp8_e4m3"];
                kernel.SetArg(0, ((DirectOpenClGpuBuffer)activations).Buffer.Handle);
                kernel.SetArg(1, ((DirectOpenClGpuByteBuffer)weightsFp8).Buffer.Handle);
                kernel.SetArg(2, ((DirectOpenClGpuBuffer)scales).Buffer.Handle);
                kernel.SetArg(3, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                kernel.SetArg(4, M);
                kernel.SetArg(5, K);
                kernel.SetArg(6, N);
                kernel.SetArg(7, groupSize);
                kernel.SetArg(8, scaleCount);

                var (localX, localY) = CalculateOptimalWorkGroupSize(M, N);
                int globalX = ((M + localX - 1) / localX) * localX;
                int globalY = ((N + localY - 1) / localY) * localY;
                kernel.Execute2D(globalX, globalY, localX, localY);
                return output;
            }
            catch
            {
                output.Dispose();
                throw;
            }
        }

        public IGpuBuffer GemmBiasSigmoid(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
            => GemmBiasActivation(A, B, bias, M, N, K, mode: 3);

        public IGpuBuffer GemmBiasTanh(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
            => GemmBiasActivation(A, B, bias, M, N, K, mode: 4);

// A dense layer's forward: C = act(A * B + bias) as the GEMM into C, then one in-place pass (bias_activation) for
        // the bias and the activation. Each GemmBias* used to run the GEMM, a bias_add pass into C, and the activation
        // into a second buffer: two more passes over the output and a temporary the size of it. mode is bias_activation's.
        private IGpuBuffer GemmBiasActivation(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K, int mode,
            float alpha = 0f)
        {
            // Matmul autocast: under an open scope the operands are rounded to its 16-bit type first.
            using var autocast = _gemmAutocast.Round(this, ref A, (long)M * K, ref B, (long)K * N);
            var C = AllocateBuffer(M * N);
            try
            {
                // Batch 1: the split-K GEMV applies the epilogue in its reduce, one launch fewer and no second pass.
                if (TryExecuteRowVectorGemv(A, B, C, M, N, K, 1f, 0f, bias, mode, alpha))
                    return C;
                Gemm(A, B, C, M, N, K);
                var kernel = _kernelCache["bias_activation"];
                kernel.SetArg(0, BufferHandle(C));
                kernel.SetArg(1, BufferHandle(bias));
                kernel.SetArg(2, M);
                kernel.SetArg(3, N);
                kernel.SetArg(4, mode);
                kernel.SetArg(5, alpha);
                int total = M * N;
                int local = (int)Math.Min(256UL, Math.Max(1UL, _maxWorkGroupSize));
                kernel.Execute1D((total + local - 1) / local * local, local);
                return C;
            }
            catch
            {
                C.Dispose();
                throw;
            }
        }

        public IGpuBuffer GemmBias(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
            => GemmBiasActivation(A, B, bias, M, N, K, mode: 0);

        public IGpuBuffer GemmBiasSwish(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
            => GemmBiasActivation(A, B, bias, M, N, K, mode: 5);

        public IGpuBuffer GemmBiasLeakyRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K, float alpha = 0.01f)
            => GemmBiasActivation(A, B, bias, M, N, K, mode: 6, alpha);

        /// <summary>
        /// The fused GEMM kernels stage 16 x 16 tiles in local memory and read every tile element, so the work-group
        /// must be exactly 16 x 16; the global size is padded to whole tiles and the kernels guard their stores. A
        /// smaller work-group (the old min(16, M) x min(16, N) for small outputs) left tile entries unloaded and
        /// produced wrong results.
        /// </summary>
        private (int GlobalX, int GlobalY, int Tile) FusedGemmLaunchShape(int M, int N)
        {
            const int Tile = 16;
            if (_maxWorkGroupSize > 0 && _maxWorkGroupSize < Tile * Tile)
                throw new InvalidOperationException(
                    $"Fused GEMM needs a {Tile}x{Tile} work-group; this device allows {_maxWorkGroupSize} work-items.");
            return ((M + Tile - 1) / Tile * Tile, (N + Tile - 1) / Tile * Tile, Tile);
        }

        private IGpuBuffer ExecuteFusedGemm(string kernelName, IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, int M, int N, int K)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferBias = ((DirectOpenClGpuBuffer)bias).Buffer;
            var C = AllocateBuffer(M * N);
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            var kernel = _kernelCache[kernelName];

            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferB.Handle);
            kernel.SetArg(2, bufferBias.Handle);
            kernel.SetArg(3, bufferC.Handle);
            kernel.SetArg(4, M);
            kernel.SetArg(5, N);
            kernel.SetArg(6, K);

            // Fused kernels use 16x16 tiles with one thread per output element
            // Local work size must be 16x16 to match kernel's TILE_SIZE
            var (globalSizeX, globalSizeY, tile) = FusedGemmLaunchShape(M, N);
            kernel.Execute2D(globalSizeX, globalSizeY, tile, tile);

            return C;
        }

        #endregion

        #region Broadcast Operations

        public void BiasAdd(IGpuBuffer A, IGpuBuffer bias, IGpuBuffer C, int M, int N)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferBias = ((DirectOpenClGpuBuffer)bias).Buffer;
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            var kernel = _kernelCache["bias_add"];

            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferBias.Handle);
            kernel.SetArg(2, bufferC.Handle);
            kernel.SetArg(3, M);
            kernel.SetArg(4, N);

            // Use 2D dispatch: one thread per output element
            const int localSize = 16;
            int localSizeX = Math.Min(localSize, M);
            int localSizeY = Math.Min(localSize, N);

            // Ensure local sizes fit within GPU limits
            while ((ulong)(localSizeX * localSizeY) > _maxWorkGroupSize && localSizeX > 1 && localSizeY > 1)
            {
                if (localSizeX >= localSizeY)
                    localSizeX /= 2;
                else
                    localSizeY /= 2;
            }

            // Global size padded to local size
            int globalSizeX = ((M + localSizeX - 1) / localSizeX) * localSizeX;
            int globalSizeY = ((N + localSizeY - 1) / localSizeY) * localSizeY;

            kernel.Execute2D(globalSizeX, globalSizeY, localSizeX, localSizeY);
        }

        public void Conv2DBiasAdd(IGpuBuffer output, IGpuBuffer bias, int batch, int channels, int spatialSize)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferOutput = ((DirectOpenClGpuBuffer)output).Buffer;
            var bufferBias = ((DirectOpenClGpuBuffer)bias).Buffer;

            var kernel = _kernelCache["conv2d_bias_add"];

            kernel.SetArg(0, bufferOutput.Handle);
            kernel.SetArg(1, bufferBias.Handle);
            kernel.SetArg(2, batch);
            kernel.SetArg(3, channels);
            kernel.SetArg(4, spatialSize);

            int totalSize = batch * channels * spatialSize;
            const int localSize = 256;
            int globalSize = ((totalSize + localSize - 1) / localSize) * localSize;

            kernel.Execute1D(globalSize, localSize);
        }

        #endregion

        #region Element-wise Operations

        public void Add(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            ExecuteElementwise("add_vectors", A, B, C, size);
        }

        public void AddRelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            ExecuteElementwise("add_relu", A, B, C, size);
        }

        public void AddSigmoid(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            ExecuteElementwise("add_sigmoid", A, B, C, size);
        }

        public void AddGelu(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            ExecuteElementwise("add_gelu", A, B, C, size);
        }

        public void Subtract(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            ExecuteElementwise("subtract_vectors", A, B, C, size);
        }

        public void Multiply(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            ExecuteElementwise("multiply_vectors", A, B, C, size);
        }

        public void Divide(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            ExecuteElementwise("divide_vectors", A, B, C, size);
        }

        public void Min(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            ExecuteElementwise("min_vectors", A, B, C, size);
        }

        public void Max(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            ExecuteElementwise("max_vectors", A, B, C, size);
        }

        public void DotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result, int size)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (size <= 0)
            {
                // Zero result for empty input
                Scale(result, result, 0f, Math.Max(1, result.Size));
                return;
            }
            if (size > a.Size) throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds buffer A length ({a.Size}).");
            if (size > b.Size) throw new ArgumentOutOfRangeException(nameof(size), $"Size ({size}) exceeds buffer B length ({b.Size}).");

            var bufA = ((DirectOpenClGpuBuffer)a).Buffer;
            var bufB = ((DirectOpenClGpuBuffer)b).Buffer;
            var bufR = ((DirectOpenClGpuBuffer)result).Buffer;

            int localSize = 256;
            int numGroups = Math.Min((size + localSize - 1) / localSize, 256);

            // Pass 1: compute partial dot products per workgroup using dedicated kernel
            using var partialBuf = AllocateBuffer(numGroups);
            var partialClBuf = ((DirectOpenClGpuBuffer)partialBuf).Buffer;

            var kernel = _kernelCache["dot_product"];
            kernel.SetArg(0, bufA.Handle);
            kernel.SetArg(1, bufB.Handle);
            kernel.SetArg(2, partialClBuf.Handle);
            kernel.SetArg(3, size);
            kernel.SetLocalArg(4, localSize * sizeof(float));
            kernel.Execute1D(numGroups * localSize, localSize);

            // Pass 2: final reduction of partial sums
            var reduceKernel = _kernelCache["reduce_partial_sums"];
            reduceKernel.SetArg(0, partialClBuf.Handle);
            reduceKernel.SetArg(1, bufR.Handle);
            reduceKernel.SetArg(2, numGroups);
            // reduce_partial_sums halves its work-group in a tree, so the group size must be a power of two: min(256, numGroups)
            // dropped partial sums whenever the group count was not one (20 groups for 5000 elements). The strided loop
            // covers every partial at any group size.
            int reduceLocal = 1;
            while (reduceLocal * 2 <= Math.Min(localSize, numGroups)) reduceLocal *= 2;
            reduceKernel.SetLocalArg(3, reduceLocal * sizeof(float));
            reduceKernel.Execute1D(reduceLocal, reduceLocal);
        }

        public void StridedDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result,
            int aSize, int bSize, int bOffset, int bStride)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (aSize <= 0) return;

            var bufA = ((DirectOpenClGpuBuffer)a).Buffer;
            var bufB = ((DirectOpenClGpuBuffer)b).Buffer;
            var bufR = ((DirectOpenClGpuBuffer)result).Buffer;

            int localSize = 256;
            int numGroups = Math.Min((aSize + localSize - 1) / localSize, 256);

            using var partialBuf = AllocateBuffer(numGroups);
            var partialClBuf = ((DirectOpenClGpuBuffer)partialBuf).Buffer;

            var kernel = _kernelCache["strided_dot_product"];
            kernel.SetArg(0, bufA.Handle);
            kernel.SetArg(1, bufB.Handle);
            kernel.SetArg(2, partialClBuf.Handle);
            kernel.SetArg(3, aSize);
            kernel.SetArg(4, bSize);
            kernel.SetArg(5, bOffset);
            kernel.SetArg(6, bStride);
            kernel.SetLocalArg(7, localSize * sizeof(float));
            kernel.Execute1D(numGroups * localSize, localSize);

            var reduceKernel = _kernelCache["reduce_partial_sums"];
            reduceKernel.SetArg(0, partialClBuf.Handle);
            reduceKernel.SetArg(1, bufR.Handle);
            reduceKernel.SetArg(2, numGroups);
            // reduce_partial_sums halves its work-group in a tree, so the group size must be a power of two: min(256, numGroups)
            // dropped partial sums whenever the group count was not one (20 groups for 5000 elements). The strided loop
            // covers every partial at any group size.
            int reduceLocal = 1;
            while (reduceLocal * 2 <= Math.Min(localSize, numGroups)) reduceLocal *= 2;
            reduceKernel.SetLocalArg(3, reduceLocal * sizeof(float));
            reduceKernel.Execute1D(reduceLocal, reduceLocal);
        }

        public void BatchedDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer result,
            int batchSize, int vecSize)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (batchSize <= 0 || vecSize <= 0) return;
            long totalElements = (long)batchSize * vecSize;
            if (totalElements > a.Size) throw new ArgumentOutOfRangeException(nameof(batchSize), $"batchSize*vecSize ({totalElements}) exceeds buffer A length ({a.Size}).");
            if (totalElements > b.Size) throw new ArgumentOutOfRangeException(nameof(batchSize), $"batchSize*vecSize ({totalElements}) exceeds buffer B length ({b.Size}).");

            var bufA = ((DirectOpenClGpuBuffer)a).Buffer;
            var bufB = ((DirectOpenClGpuBuffer)b).Buffer;
            var bufR = ((DirectOpenClGpuBuffer)result).Buffer;

            // The kernel's tree reduction halves the work-group size, so it must be a power of two: min(256, vecSize)
            // at vecSize = 255 dropped one partial sum. The strided loop covers every element at any group size.
            int localSize = 1;
            while (localSize * 2 <= Math.Min(256, vecSize)) localSize *= 2;

            var kernel = _kernelCache["batched_dot_product"];
            kernel.SetArg(0, bufA.Handle);
            kernel.SetArg(1, bufB.Handle);
            kernel.SetArg(2, bufR.Handle);
            kernel.SetArg(3, batchSize);
            kernel.SetArg(4, vecSize);
            kernel.SetLocalArg(5, localSize * sizeof(float));
            kernel.Execute2D(localSize, batchSize, localSize, 1);
        }

        public void Scale(IGpuBuffer A, IGpuBuffer B, float scalar, int size)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;

            var kernel = _kernelCache["scale_vector"];
            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferB.Handle);
            kernel.SetArg(2, scalar);
            kernel.SetArg(3, size);

            int localSize = CalculateOptimalWorkGroupSize1D(size);
            kernel.Execute1D(size, localSize);
            // No sync - element-wise ops can be chained asynchronously
        }

        public void StridedGather(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (count <= 0) return;
            if (offset < 0) throw new ArgumentOutOfRangeException(nameof(offset));
            if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
            if (offset + (count - 1) * stride >= src.Size) throw new ArgumentOutOfRangeException(nameof(count));

            var bufferSrc = ((DirectOpenClGpuBuffer)src).Buffer;
            var bufferDst = ((DirectOpenClGpuBuffer)dst).Buffer;

            var kernel = _kernelCache["strided_gather"];
            kernel.SetArg(0, bufferSrc.Handle);
            kernel.SetArg(1, bufferDst.Handle);
            kernel.SetArg(2, offset);
            kernel.SetArg(3, stride);
            kernel.SetArg(4, count);

            int localSize = CalculateOptimalWorkGroupSize1D(count);
            kernel.Execute1D(count, localSize);
        }

        public void StridedScatter(IGpuBuffer src, IGpuBuffer dst, int offset, int stride, int count)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (count <= 0) return;
            if (offset < 0) throw new ArgumentOutOfRangeException(nameof(offset));
            if (stride <= 0) throw new ArgumentOutOfRangeException(nameof(stride));
            if (offset + (count - 1) * stride >= dst.Size) throw new ArgumentOutOfRangeException(nameof(count));

            var bufferSrc = ((DirectOpenClGpuBuffer)src).Buffer;
            var bufferDst = ((DirectOpenClGpuBuffer)dst).Buffer;

            var kernel = _kernelCache["strided_scatter"];
            kernel.SetArg(0, bufferSrc.Handle);
            kernel.SetArg(1, bufferDst.Handle);
            kernel.SetArg(2, offset);
            kernel.SetArg(3, stride);
            kernel.SetArg(4, count);

            int localSize = CalculateOptimalWorkGroupSize1D(count);
            kernel.Execute1D(count, localSize);
        }

        public void Power(IGpuBuffer A, IGpuBuffer B, float exponent, int size)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;

            var kernel = _kernelCache["power_scalar"];
            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferB.Handle);
            kernel.SetArg(2, exponent);
            kernel.SetArg(3, size);

            int localSize = CalculateOptimalWorkGroupSize1D(size);
            kernel.Execute1D(size, localSize);
        }

        public void Abs(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("abs_vector", A, B, size);
        }

        public void Exp(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("exp_vector", A, B, size);
        }

        public void Exp2(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("exp2_vector", A, B, size);
        }

        public void Exp10(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("exp10_vector", A, B, size);
        }

        public void ExpM1(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("expm1_vector", A, B, size);
        }

        public void Log(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("log_vector", A, B, size);
        }

        public void Log2(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("log2_vector", A, B, size);
        }

        public void Log1P(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("log1p_vector", A, B, size);
        }

        public void Sqrt(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("sqrt_vector", A, B, size);
        }

        public void Sign(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("sign_vector", A, B, size);
        }

        // Trigonometric operations
        public void Sin(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("sin_vector", A, B, size);
        }

        public void Cos(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("cos_vector", A, B, size);
        }

        public void Tan(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("tan_vector", A, B, size);
        }

        public void Asin(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("asin_vector", A, B, size);
        }

        public void Acos(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("acos_vector", A, B, size);
        }

        public void Atan(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("atan_vector", A, B, size);
        }

        // Hyperbolic operations
        public void Sinh(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("sinh_vector", A, B, size);
        }

        public void Cosh(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("cosh_vector", A, B, size);
        }

        public void Asinh(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("asinh_vector", A, B, size);
        }

        public void Acosh(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("acosh_vector", A, B, size);
        }

        public void Atanh(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("atanh_vector", A, B, size);
        }

        // Additional unary operations
        public void Reciprocal(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("reciprocal_vector", A, B, size);
        }

        public void Cbrt(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("cbrt_vector", A, B, size);
        }

        public void Log10(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("log10_vector", A, B, size);
        }

        public void Negate(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("negate_vector", A, B, size);
        }

        public void Floor(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("floor_vector", A, B, size);
        }

        public void Ceiling(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("ceil_vector", A, B, size);
        }

        public void Round(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("round_vector", A, B, size);
        }

        public void Truncate(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteUnary("trunc_vector", A, B, size);
        }

        private void ExecuteElementwise(string kernelName, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            var kernel = _kernelCache[kernelName];
            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferB.Handle);
            kernel.SetArg(2, bufferC.Handle);
            kernel.SetArg(3, size);

            // Kernels are float4-vectorized: each work item processes 4 elements
            int workItems = (size + 3) / 4;
            int localSize = CalculateOptimalWorkGroupSize1D(workItems);
            kernel.Execute1D(workItems, localSize);
        }

        private void ExecuteScalarElementwise(string kernelName, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var kernel = _kernelCache[kernelName];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            kernel.SetArg(2, ((DirectOpenClGpuBuffer)C).Buffer.Handle);
            kernel.SetArg(3, size);
            kernel.Execute1D(size, CalculateOptimalWorkGroupSize1D(size));
        }

        private void ExecuteUnary(string kernelName, IGpuBuffer A, IGpuBuffer B, int size)
        {
            // The kernels routed through ExecuteUnary (negate_vector, floor_vector,
            // ceil_vector, round_vector, trunc_vector) are SCALAR — one element per
            // work item with an `if (idx >= size) return` early-out. Activation
            // kernels (relu, sigmoid, etc) routed directly through ExecuteActivation
            // are float4-vectorized. ExecuteActivation launches `(size+3)/4` work
            // items assuming the float4 layout — that's correct for activations but
            // catastrophically wrong for scalar kernels: only the first
            // ceil(size/4) elements get a work item, so for size=3 only B[0] is
            // written and B[1..2] stay at their pre-launch (post-allocation,
            // device-default-zero) values. Manifests as TensorNegate returning
            // [-1, 0, 0] for input [1, 1, 1] on the backward path. Fix: launch
            // exactly `size` work items so every element gets one.
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;

            var kernel = _kernelCache[kernelName];
            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferB.Handle);
            kernel.SetArg(2, size);

            int localSize = CalculateOptimalWorkGroupSize1D(size);
            kernel.Execute1D(size, localSize);
        }

        public void Relu(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteActivation("relu", A, B, size);
        }

        public void Sigmoid(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteActivation("sigmoid", A, B, size);
        }

        public void Tanh(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteActivation("tanh_activation", A, B, size);
        }

        public void Gelu(IGpuBuffer A, IGpuBuffer B, int size)
        {
            ExecuteActivation("gelu", A, B, size);
        }

        private void ExecuteActivation(string kernelName, IGpuBuffer A, IGpuBuffer B, int size)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;

            var kernel = _kernelCache[kernelName];
            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferB.Handle);
            kernel.SetArg(2, size);

            // Kernels are float4-vectorized: each work item processes 4 elements
            int workItems = (size + 3) / 4;
            int localSize = CalculateOptimalWorkGroupSize1D(workItems);
            kernel.Execute1D(workItems, localSize);
        }

        public void Softmax(IGpuBuffer A, IGpuBuffer B, int batchSize, int features)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;

            // For large feature dimensions with small batch, use element-wise 3-pass approach
            // to fully utilize all GPU CUs instead of 1 workgroup per row
            if (batchSize <= 4 && features > 131072)
            {
                SoftmaxLargeRow(A, B, batchSize, features);
                return;
            }

            // Registry dispatch (#1114): the established kernel or a generated row variant, chosen per shape class.
            if (batchSize > 0 && features > 0
                && SoftmaxSlot.TryExecute(RowShape(batchSize, features), new TunedSoftmaxArgs(A, B, batchSize, features)))
                return;
            SoftmaxReference(A, B, batchSize, features);
        }

        /// <summary>
        /// Single-kernel fused softmax for large feature dimensions.
        /// ONE kernel launch does: tile max + exp+sum + atomic merge + spin-wait + normalize.
        /// Eliminates: ZeroBuffer call, Finish() sync, second kernel launch.
        /// </summary>
        private void SoftmaxLargeRow(IGpuBuffer A, IGpuBuffer B, int batchSize, int features)
        {
            if (_context == null) return;

            int localSize = 256;
            int numGroups = Math.Max(2, ComputeUnits * 4); // 4 workgroups per CU, min 2
            int scratchInts = numGroups * 2 + 4; // maxBits[nG], sumBits[nG], counter, readyFlag, globalMaxBits, globalSumBits

            // Allocate scratch as int buffer (used with atomic_add and as_float/as_int)
            using var scratchBuf = AllocateBuffer(scratchInts);

            var k = _kernelCache["softmax_fused"];

            for (int b = 0; b < batchSize; b++)
            {
                int offset = b * features;

                // Scratch is zeroed by thread 0 of WG 0 inside the kernel itself
                k.SetArg(0, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
                k.SetArg(1, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
                k.SetArg(2, ((DirectOpenClGpuBuffer)scratchBuf).Buffer.Handle);
                k.SetArg(3, offset);
                k.SetArg(4, features);
                k.SetArg(5, numGroups);
                k.SetLocalArg(6, localSize * sizeof(float));

                // Single kernel launch — all phases happen inside the kernel
                k.Execute1D(numGroups * localSize, localSize);
            }
        }

        public void Squash(IGpuBuffer input, IGpuBuffer output, int numCapsules, int capsuleDim, float epsilon)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferInput = ((DirectOpenClGpuBuffer)input).Buffer;
            var bufferOutput = ((DirectOpenClGpuBuffer)output).Buffer;

            var kernel = _kernelCache["squash"];
            kernel.SetArg(0, bufferInput.Handle);
            kernel.SetArg(1, bufferOutput.Handle);
            kernel.SetArg(2, numCapsules);
            kernel.SetArg(3, capsuleDim);
            kernel.SetArg(4, epsilon);

            int localSize = CalculateOptimalWorkGroupSize1D(numCapsules);
            kernel.Execute1D(numCapsules, localSize);
        }

        public void SquashBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int numCapsules, int capsuleDim, float epsilon)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferGradOutput = ((DirectOpenClGpuBuffer)gradOutput).Buffer;
            var bufferInput = ((DirectOpenClGpuBuffer)input).Buffer;
            var bufferGradInput = ((DirectOpenClGpuBuffer)gradInput).Buffer;

            var kernel = _kernelCache["squash_backward"];
            kernel.SetArg(0, bufferGradOutput.Handle);
            kernel.SetArg(1, bufferInput.Handle);
            kernel.SetArg(2, bufferGradInput.Handle);
            kernel.SetArg(3, numCapsules);
            kernel.SetArg(4, capsuleDim);
            kernel.SetArg(5, epsilon);

            int localSize = CalculateOptimalWorkGroupSize1D(numCapsules);
            kernel.Execute1D(numCapsules, localSize);
        }

        public void CapsulePredictions(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
            int batchSize, int inputCapsules, int inputDim, int outputCapsules, int outputDim)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var kernel = _kernelCache["capsule_predictions"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            kernel.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(3, batchSize);
            kernel.SetArg(4, inputCapsules);
            kernel.SetArg(5, inputDim);
            kernel.SetArg(6, outputCapsules);
            kernel.SetArg(7, outputDim);

            int total = batchSize * inputCapsules * outputCapsules * outputDim;
            int localSize = CalculateOptimalWorkGroupSize1D(total);
            kernel.Execute1D(total, localSize);
        }

        public void CapsuleTransform(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
            int batchSize, int inputCapsules, int inputDim, int numCapsules, int capsuleDim)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var kernel = _kernelCache["capsule_transform"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            kernel.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(3, batchSize);
            kernel.SetArg(4, inputCapsules);
            kernel.SetArg(5, inputDim);
            kernel.SetArg(6, numCapsules);
            kernel.SetArg(7, capsuleDim);

            int total = batchSize * inputCapsules * numCapsules * capsuleDim;
            int localSize = CalculateOptimalWorkGroupSize1D(total);
            kernel.Execute1D(total, localSize);
        }

        public void CapsuleWeightedSum(IGpuBuffer coupling, IGpuBuffer predictions, IGpuBuffer output,
            int batchSize, int inputCapsules, int outputCapsules, int capsuleDim)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var kernel = _kernelCache["capsule_weighted_sum"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)coupling).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            kernel.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(3, batchSize);
            kernel.SetArg(4, inputCapsules);
            kernel.SetArg(5, outputCapsules);
            kernel.SetArg(6, capsuleDim);

            int total = batchSize * outputCapsules * capsuleDim;
            int localSize = CalculateOptimalWorkGroupSize1D(total);
            kernel.Execute1D(total, localSize);
        }

        public void CapsuleAgreement(IGpuBuffer predictions, IGpuBuffer output, IGpuBuffer agreement,
            int batchSize, int inputCapsules, int outputCapsules, int capsuleDim)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var kernel = _kernelCache["capsule_agreement"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(2, ((DirectOpenClGpuBuffer)agreement).Buffer.Handle);
            kernel.SetArg(3, batchSize);
            kernel.SetArg(4, inputCapsules);
            kernel.SetArg(5, outputCapsules);
            kernel.SetArg(6, capsuleDim);

            int total = batchSize * inputCapsules * outputCapsules;
            int localSize = CalculateOptimalWorkGroupSize1D(total);
            kernel.Execute1D(total, localSize);
        }

        public void TileBatch(IGpuBuffer input, IGpuBuffer output, int repeats, int innerSize)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (repeats <= 0 || innerSize <= 0) return;

            // out[i * repeats + r] = in[i], total innerSize * repeats. This looked up "tile_batch", which no OpenCL
            // program defines; repeat_elements launched as (outerSize: innerSize, innerSize: 1, repeats) computes
            // output[idx] = input[idx / repeats], which is this contract (CudaBackend.TileBatch does the same).
            RepeatElements(input, output, innerSize, 1, repeats);
        }

        public void TileAxis(IGpuBuffer input, IGpuBuffer output, int outerSize, int axisSize, int innerSize, int repeats)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferInput = ((DirectOpenClGpuBuffer)input).Buffer;
            var bufferOutput = ((DirectOpenClGpuBuffer)output).Buffer;

            var kernel = _kernelCache["tile_axis"];
            kernel.SetArg(0, bufferInput.Handle);
            kernel.SetArg(1, bufferOutput.Handle);
            kernel.SetArg(2, outerSize);
            kernel.SetArg(3, axisSize);
            kernel.SetArg(4, innerSize);
            kernel.SetArg(5, repeats);

            int totalSize = outerSize * axisSize * repeats * innerSize;
            int localSize = CalculateOptimalWorkGroupSize1D(totalSize);
            kernel.Execute1D(totalSize, localSize);
        }

        #endregion

        #region Reduction Operations

        public float Sum(IGpuBuffer A, int size)
        {
            return ReduceScalar("reduce_sum", A, size, 0.0f);
        }

        public float Max(IGpuBuffer A, int size)
        {
            return CanonicalNaN(ReduceScalar("reduce_max", A, size, float.MinValue));
        }

        public float Min(IGpuBuffer A, int size)
        {
            return CanonicalNaN(ReduceScalar("reduce_min", A, size, float.MaxValue));
        }

        // A NaN maximum or minimum is float.NaN's bit pattern, as on the CPU. The kernel writes it for every range it
        // reduces, but a single element needs no pass and came back as the element itself, payload included.
        private static float CanonicalNaN(float value) => float.IsNaN(value) ? float.NaN : value;

        private float ReduceScalar(string kernelName, IGpuBuffer input, int size, float emptyValue)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (size <= 0) return emptyValue;
            var kernel = _kernelCache[kernelName];
            int maximumLocalSize = CalculateOptimalWorkGroupSize1D(size);
            maximumLocalSize = ClampLocalSizeForKernel(kernel, maximumLocalSize, sizeof(float));
            int maximumPartials = (size + maximumLocalSize - 1) / maximumLocalSize;
            using var temporaryA = AllocateBuffer(Math.Max(1, maximumPartials));
            using var temporaryB = AllocateBuffer(Math.Max(1, maximumPartials));
            IGpuBuffer current = input;
            int currentSize = size;
            bool writeA = true;
            while (currentSize > 1)
            {
                int localSize = CalculateOptimalWorkGroupSize1D(currentSize);
                localSize = ClampLocalSizeForKernel(kernel, localSize, sizeof(float));
                if (localSize <= 1)
                    throw new NotSupportedException(
                        $"OpenCL kernel '{kernelName}' cannot reduce {currentSize} values because the device only supports a local size of one.");
                int partialCount = (currentSize + localSize - 1) / localSize;
                IGpuBuffer next = writeA ? temporaryA : temporaryB;
                var currentBuffer = ((DirectOpenClGpuBuffer)current).Buffer;
                var nextBuffer = ((DirectOpenClGpuBuffer)next).Buffer;
                kernel.SetArg(0, currentBuffer.Handle);
                kernel.SetArg(1, nextBuffer.Handle);
                kernel.SetLocalArg(2, localSize * sizeof(float));
                kernel.SetArg(3, currentSize);
                kernel.Execute1D(currentSize, localSize);
                current = next;
                currentSize = partialCount;
                writeA = !writeA;
            }

            // Only the leading scalar is live after the final reduction pass. Read that value
            // directly instead of copying the scratch buffer's logical size (or its still larger
            // pooled capacity) merely to discard the tail.
            var resultBuffer = (DirectOpenClGpuBuffer)current;
            float scalar = resultBuffer.Buffer.ToArray(1)[0];
            GpuLaunchProbe.OnReadback(sizeof(float), GpuBackendType.OpenCl);
            return scalar;
        }

        public void SumAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            if (outerSize <= 0 || reduceSize <= 0)
                throw new ArgumentException("outerSize and reduceSize must be positive.");
            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            int rowGroup = SumAxisRowGroupSize();

            // #1157 (the CUDA #1150 split): few long rows -- a full reduction is one -- would leave all but a handful
            // of compute units idle with a work-group per row. Split each row into chunks of about 4 work-groups per
            // compute unit, sum them into partials, then reduce the partials with this same method. Fixed partition
            // and order: deterministic.
            if (rowGroup > 0 && reduceSize >= SumAxisSplitMinReduce && outerSize < 2 * Math.Max(1, ComputeUnits)
                && _kernelCache.TryGetValue("sum_axis_rows_split", out var splitKernel))
            {
                int chunks = (int)Math.Max(2, Math.Min(((long)reduceSize + SumAxisSplitChunkMin - 1) / SumAxisSplitChunkMin,
                    4L * Math.Max(1, ComputeUnits) / outerSize));
                int chunkLen = (int)(((long)reduceSize + chunks - 1) / chunks);
                chunks = (int)(((long)reduceSize + chunkLen - 1) / chunkLen);
                using var partial = AllocateBuffer(outerSize * chunks);
                splitKernel.SetArg(0, bufferA.Handle);
                splitKernel.SetArg(1, ((DirectOpenClGpuBuffer)partial).Buffer.Handle);
                splitKernel.SetArg(2, reduceSize);
                splitKernel.SetArg(3, chunks);
                splitKernel.SetArg(4, chunkLen);
                splitKernel.Execute2D(chunks * rowGroup, outerSize, rowGroup, 1);
                System.Threading.Interlocked.Increment(ref _sumAxisSplitLaunches);
                SumAxis(partial, B, outerSize, chunks);
                return;
            }

            // Rows of at least SumAxisRowsMinReduce elements: one work-group per row (coalesced reads, parallel
            // in-row tree). Short rows keep sum_axis (one work-item per row), where a work-group would mostly idle.
            if (rowGroup > 0 && reduceSize >= SumAxisRowsMinReduce
                && _kernelCache.TryGetValue("sum_axis_rows", out var rowsKernel))
            {
                rowsKernel.SetArg(0, bufferA.Handle);
                rowsKernel.SetArg(1, bufferB.Handle);
                rowsKernel.SetArg(2, outerSize);
                rowsKernel.SetArg(3, reduceSize);
                rowsKernel.Execute1D(outerSize * rowGroup, rowGroup);
                return;
            }

            var kernel = _kernelCache["sum_axis"];
            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferB.Handle);
            kernel.SetArg(2, outerSize);
            kernel.SetArg(3, reduceSize);

            int localSize = CalculateOptimalWorkGroupSize1D(outerSize);
            kernel.Execute1D(outerSize, localSize);
            // No sync - can be chained asynchronously
        }

        // SumAxis thresholds, as on CUDA (#1150 / #1157).
        internal const int SumAxisRowsMinReduce = 32;
        internal const int SumAxisSplitMinReduce = 64 * 1024;
        internal const int SumAxisSplitChunkMin = 8 * 1024;
        private long _sumAxisSplitLaunches;
        internal long SumAxisSplitLaunches => System.Threading.Interlocked.Read(ref _sumAxisSplitLaunches);

        // The row kernels' work-group size: 256 (their local scratch), or the largest power of two the device
        // allows; 0 when that is below 32 (then sum_axis serves every shape).
        private int SumAxisRowGroupSize()
        {
            long max = Math.Min(256L, (long)_maxWorkGroupSize);
            int size = 1;
            while (size * 2 <= max) size *= 2;
            return size >= 32 ? size : 0;
        }

        #endregion

        #region Sparse Operations (2:4 Structured Sparsity)

        public IGpuBuffer AllocateByteBuffer(int size)
        {
            if (ModelGpuMemory.For(this) is { } modelMemory)
                return modelMemory.Allocate((long)size * sizeof(byte), (this, size),
                    static state => state.Item1.AllocateByteBuffer(state.Item2));
            if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest)
                return BufferAllocationDiagnostics.Observe("OpenCL", (long)size * sizeof(byte), (this, size),
                    static state => state.Item1.AllocateByteBuffer(state.Item2));
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            // Allocate as byte buffer (size in bytes, not floats)
            var context = _context;
            var buffer = AllocateReclaiming(() => new DirectOpenClByteBuffer(context, size));
            return new DirectOpenClGpuByteBuffer(buffer, _memoryAccount);
        }

        public void Enforce2x4Sparsity(IGpuBuffer denseInput, IGpuBuffer sparseValues, IGpuBuffer sparseIndices, int M, int K)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            if (K % 4 != 0)
                throw new ArgumentException("K must be divisible by 4 for 2:4 sparsity", nameof(K));

            var bufferInput = ((DirectOpenClGpuBuffer)denseInput).Buffer;
            var bufferValues = ((DirectOpenClGpuBuffer)sparseValues).Buffer;
            var bufferIndices = ((DirectOpenClGpuByteBuffer)sparseIndices).Buffer;

            var kernel = _kernelCache["enforce_2_4_sparsity"];
            kernel.SetArg(0, bufferInput.Handle);
            kernel.SetArg(1, bufferValues.Handle);
            kernel.SetArg(2, bufferIndices.Handle);
            kernel.SetArg(3, M);
            kernel.SetArg(4, K);

            int numGroups = K / 4;
            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(M, numGroups);
            kernel.Execute2D(M, numGroups, localSizeX, localSizeY);
            // No sync - can be chained asynchronously
        }

        public void Decompress2x4Sparse(IGpuBuffer sparseValues, IGpuBuffer sparseIndices, IGpuBuffer denseOutput, int M, int K)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            if (K % 4 != 0)
                throw new ArgumentException("K must be divisible by 4 for 2:4 sparsity", nameof(K));

            var bufferValues = ((DirectOpenClGpuBuffer)sparseValues).Buffer;
            var bufferIndices = ((DirectOpenClGpuByteBuffer)sparseIndices).Buffer;
            var bufferOutput = ((DirectOpenClGpuBuffer)denseOutput).Buffer;

            var kernel = _kernelCache["decompress_2_4_sparse"];
            kernel.SetArg(0, bufferValues.Handle);
            kernel.SetArg(1, bufferIndices.Handle);
            kernel.SetArg(2, bufferOutput.Handle);
            kernel.SetArg(3, M);
            kernel.SetArg(4, K);

            int numGroups = K / 4;
            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(M, numGroups);
            kernel.Execute2D(M, numGroups, localSizeX, localSizeY);
            // No sync - can be chained asynchronously
        }

        /// <summary>TILE_SIZE of SparseGemmKernels: the side of the local B tile and of the work-group.</summary>
        private const int SparseGemmTile = 16;

        private static int RoundUpToSparseTile(int extent) => (extent + SparseGemmTile - 1) / SparseGemmTile * SparseGemmTile;

        public void SparseGemm(
            IGpuBuffer sparseAValues, IGpuBuffer sparseAIndices,
            IGpuBuffer B, IGpuBuffer C,
            int M, int N, int K,
            float alpha = 1.0f, float beta = 0.0f)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            if (K % 4 != 0)
                throw new ArgumentException("K must be divisible by 4 for 2:4 sparsity", nameof(K));

            var bufferAValues = ((DirectOpenClGpuBuffer)sparseAValues).Buffer;
            var bufferAIndices = ((DirectOpenClGpuByteBuffer)sparseAIndices).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            var kernel = _kernelCache["sparse_gemm_2_4"];
            kernel.SetArg(0, bufferAValues.Handle);
            kernel.SetArg(1, bufferAIndices.Handle);
            kernel.SetArg(2, bufferB.Handle);
            kernel.SetArg(3, bufferC.Handle);
            kernel.SetArg(4, M);
            kernel.SetArg(5, N);
            kernel.SetArg(6, K);
            kernel.SetArg(7, alpha);
            kernel.SetArg(8, beta);

            // The kernel stages B through a TILE_SIZE x TILE_SIZE local tile indexed by the local ids, so the work-group
            // is exactly that tile (a smaller one left most of each tile unloaded) and the range is rounded up to it.
            kernel.Execute2D(RoundUpToSparseTile(M), RoundUpToSparseTile(N), SparseGemmTile, SparseGemmTile);
            // No sync - can be chained asynchronously
        }

        public IGpuBuffer SparseGemmBiasRelu(
            IGpuBuffer sparseAValues, IGpuBuffer sparseAIndices,
            IGpuBuffer B, IGpuBuffer bias,
            int M, int N, int K)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            if (K % 4 != 0)
                throw new ArgumentException("K must be divisible by 4 for 2:4 sparsity", nameof(K));

            var bufferAValues = ((DirectOpenClGpuBuffer)sparseAValues).Buffer;
            var bufferAIndices = ((DirectOpenClGpuByteBuffer)sparseAIndices).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferBias = ((DirectOpenClGpuBuffer)bias).Buffer;
            var C = AllocateBuffer(M * N);
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            var kernel = _kernelCache["sparse_gemm_bias_relu"];
            kernel.SetArg(0, bufferAValues.Handle);
            kernel.SetArg(1, bufferAIndices.Handle);
            kernel.SetArg(2, bufferB.Handle);
            kernel.SetArg(3, bufferBias.Handle);
            kernel.SetArg(4, bufferC.Handle);
            kernel.SetArg(5, M);
            kernel.SetArg(6, N);
            kernel.SetArg(7, K);

            // The kernel stages B through a TILE_SIZE x TILE_SIZE local tile indexed by the local ids, so the work-group
            // is exactly that tile (a smaller one left most of each tile unloaded) and the range is rounded up to it.
            kernel.Execute2D(RoundUpToSparseTile(M), RoundUpToSparseTile(N), SparseGemmTile, SparseGemmTile);

            return C;
        }

        #endregion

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
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var kernel = _kernelCache["csr_spmm"];
            var bufferValues = ((DirectOpenClGpuBuffer)csrValues).Buffer;
            var bufferColIndices = ((DirectOpenClGpuBuffer)csrColIndices).Buffer;
            var bufferRowPointers = ((DirectOpenClGpuBuffer)csrRowPointers).Buffer;
            var bufferDenseB = ((DirectOpenClGpuBuffer)denseB).Buffer;
            var bufferOutput = ((DirectOpenClGpuBuffer)output).Buffer;

            kernel.SetArg(0, bufferValues.Handle);
            kernel.SetArg(1, bufferColIndices.Handle);
            kernel.SetArg(2, bufferRowPointers.Handle);
            kernel.SetArg(3, bufferDenseB.Handle);
            kernel.SetArg(4, bufferOutput.Handle);
            kernel.SetArg(5, M);
            kernel.SetArg(6, K);
            kernel.SetArg(7, N);
            kernel.SetArg(8, nnz);

            // Global work size: [N, M] - columns then rows for coalesced memory access
            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(N, M);
            kernel.Execute2D(N, M, localSizeX, localSizeY);
        }

        /// <summary>
        /// SDDMM: output[p] = sum_k x[rowIndices[p], k] * y[colIndices[p], k], one work-item per
        /// pattern non-zero. Buffers are GPU-resident. Used by the pattern-preserving sparse-matmul
        /// backward's dA.
        /// </summary>
        public void CsrSddmm(
            IGpuBuffer rowIndices,
            IGpuBuffer colIndices,
            IGpuBuffer x,
            IGpuBuffer y,
            IGpuBuffer output,
            int nnz, int innerK)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (nnz == 0) return;

            var kernel = _kernelCache["sddmm"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)rowIndices).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)colIndices).Buffer.Handle);
            kernel.SetArg(2, ((DirectOpenClGpuBuffer)x).Buffer.Handle);
            kernel.SetArg(3, ((DirectOpenClGpuBuffer)y).Buffer.Handle);
            kernel.SetArg(4, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(5, nnz);
            kernel.SetArg(6, innerK);

            kernel.Execute1D(nnz, Math.Min(256, nnz));
        }

        /// <summary>
        /// Collaborative SDDMM — one WORKGROUP (256 work-items) per pattern non-zero, threads share
        /// the innerK reduction via local memory tree reduce. Beats the base <see cref="CsrSddmm"/>
        /// when innerK is large enough that a single work-item's serial reduction becomes the
        /// bottleneck (empirically innerK ≥ 64). Callers pick between this and the base variant
        /// via the <c>SparseOps</c> adaptive-dispatch tier list; this method is the raw kernel launch.
        /// </summary>
        public void CsrSddmmCollab(
            IGpuBuffer rowIndices,
            IGpuBuffer colIndices,
            IGpuBuffer x,
            IGpuBuffer y,
            IGpuBuffer output,
            int nnz, int innerK)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (nnz == 0) return;

            const int WorkgroupSize = 256;
            var kernel = _kernelCache["sddmm_collab"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)rowIndices).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)colIndices).Buffer.Handle);
            kernel.SetArg(2, ((DirectOpenClGpuBuffer)x).Buffer.Handle);
            kernel.SetArg(3, ((DirectOpenClGpuBuffer)y).Buffer.Handle);
            kernel.SetArg(4, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(5, nnz);
            kernel.SetArg(6, innerK);
            // __local float partial[256] — 1024 bytes at arg index 7.
            kernel.SetLocalArg(7, WorkgroupSize * sizeof(float));

            // Global work size must be a multiple of local work size. nnz * 256 = one workgroup
            // per non-zero. If nnz is very large the multiplication could exceed int.MaxValue,
            // but the SparseOps GpuDispatchThreshold gates on nnz * innerK so we never see
            // pathological nnz counts routing here.
            long globalSize = (long)nnz * WorkgroupSize;
            if (globalSize > int.MaxValue)
                throw new InvalidOperationException(
                    $"Collaborative SDDMM dispatch overflow (nnz*256 = {globalSize}); route to base kernel.");
            kernel.Execute1D((int)globalSize, WorkgroupSize);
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
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var kernel = _kernelCache["csr_spmm_bias"];
            var bufferValues = ((DirectOpenClGpuBuffer)csrValues).Buffer;
            var bufferColIndices = ((DirectOpenClGpuBuffer)csrColIndices).Buffer;
            var bufferRowPointers = ((DirectOpenClGpuBuffer)csrRowPointers).Buffer;
            var bufferDenseB = ((DirectOpenClGpuBuffer)denseB).Buffer;
            var bufferBias = ((DirectOpenClGpuBuffer)bias).Buffer;
            var bufferOutput = ((DirectOpenClGpuBuffer)output).Buffer;

            kernel.SetArg(0, bufferValues.Handle);
            kernel.SetArg(1, bufferColIndices.Handle);
            kernel.SetArg(2, bufferRowPointers.Handle);
            kernel.SetArg(3, bufferDenseB.Handle);
            kernel.SetArg(4, bufferBias.Handle);
            kernel.SetArg(5, bufferOutput.Handle);
            kernel.SetArg(6, M);
            kernel.SetArg(7, K);
            kernel.SetArg(8, N);
            kernel.SetArg(9, nnz);

            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(N, M);
            kernel.Execute2D(N, M, localSizeX, localSizeY);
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
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            // First zero the output buffer
            var zeroKernel = _kernelCache["zero_buffer"];
            var bufferOutput = ((DirectOpenClGpuBuffer)output).Buffer;
            int outputSize = numNodes * features;
            zeroKernel.SetArg(0, bufferOutput.Handle);
            zeroKernel.SetArg(1, outputSize);
            zeroKernel.Execute1D(outputSize, 256);

            // Then scatter-add. Issue #382: route to atomic-free variant when
            // GpuDeterminism.IsActive — that variant parallelizes per (tgt, feat)
            // output cell and scans edges in fixed order.
            var kernel = GpuDeterminism.IsActive
                ? _kernelCache["scatter_add_edges_deterministic"]
                : _kernelCache["scatter_add_edges"];
            var bufferInput = ((DirectOpenClGpuBuffer)input).Buffer;
            var bufferSource = ((DirectOpenClGpuBuffer)sourceIndices).Buffer;
            var bufferTarget = ((DirectOpenClGpuBuffer)targetIndices).Buffer;

            kernel.SetArg(0, bufferInput.Handle);
            kernel.SetArg(1, bufferSource.Handle);
            kernel.SetArg(2, bufferTarget.Handle);

            if (edgeValues is not null)
            {
                var bufferEdgeValues = ((DirectOpenClGpuBuffer)edgeValues).Buffer;
                kernel.SetArg(3, bufferEdgeValues.Handle);
            }
            else
            {
                kernel.SetArg(3, IntPtr.Zero);
            }

            kernel.SetArg(4, bufferOutput.Handle);
            kernel.SetArg(5, numNodes);
            kernel.SetArg(6, numEdges);
            kernel.SetArg(7, features);
            kernel.SetArg(8, edgeValues is not null ? 1 : 0);

            // Deterministic launches with dim1=numNodes (one per target), atomic
            // variant launches with dim1=numEdges (one per edge).
            int dim1 = GpuDeterminism.IsActive ? numNodes : numEdges;
            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(features, dim1);
            kernel.Execute2D(features, dim1, localSizeX, localSizeY);
        }

        /// <inheritdoc/>
        public void CsrSegmentedMax(
            IGpuBuffer csrColIndices,
            IGpuBuffer csrRowPointers,
            IGpuBuffer input,
            IGpuBuffer output,
            int M, int K, int N)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var kernel = _kernelCache["csr_segmented_max"];
            var bufferColIndices = ((DirectOpenClGpuBuffer)csrColIndices).Buffer;
            var bufferRowPointers = ((DirectOpenClGpuBuffer)csrRowPointers).Buffer;
            var bufferInput = ((DirectOpenClGpuBuffer)input).Buffer;
            var bufferOutput = ((DirectOpenClGpuBuffer)output).Buffer;

            kernel.SetArg(0, bufferColIndices.Handle);
            kernel.SetArg(1, bufferRowPointers.Handle);
            kernel.SetArg(2, bufferInput.Handle);
            kernel.SetArg(3, bufferOutput.Handle);
            kernel.SetArg(4, M);
            kernel.SetArg(5, K);
            kernel.SetArg(6, N);

            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(N, M);
            kernel.Execute2D(N, M, localSizeX, localSizeY);
        }

        /// <inheritdoc/>
        public void CsrSegmentedMin(
            IGpuBuffer csrColIndices,
            IGpuBuffer csrRowPointers,
            IGpuBuffer input,
            IGpuBuffer output,
            int M, int K, int N)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var kernel = _kernelCache["csr_segmented_min"];
            var bufferColIndices = ((DirectOpenClGpuBuffer)csrColIndices).Buffer;
            var bufferRowPointers = ((DirectOpenClGpuBuffer)csrRowPointers).Buffer;
            var bufferInput = ((DirectOpenClGpuBuffer)input).Buffer;
            var bufferOutput = ((DirectOpenClGpuBuffer)output).Buffer;

            kernel.SetArg(0, bufferColIndices.Handle);
            kernel.SetArg(1, bufferRowPointers.Handle);
            kernel.SetArg(2, bufferInput.Handle);
            kernel.SetArg(3, bufferOutput.Handle);
            kernel.SetArg(4, M);
            kernel.SetArg(5, K);
            kernel.SetArg(6, N);

            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(N, M);
            kernel.Execute2D(N, M, localSizeX, localSizeY);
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
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var kernel = _kernelCache["csr_segmented_stddev"];
            var bufferColIndices = ((DirectOpenClGpuBuffer)csrColIndices).Buffer;
            var bufferRowPointers = ((DirectOpenClGpuBuffer)csrRowPointers).Buffer;
            var bufferInput = ((DirectOpenClGpuBuffer)input).Buffer;
            var bufferOutput = ((DirectOpenClGpuBuffer)output).Buffer;

            kernel.SetArg(0, bufferColIndices.Handle);
            kernel.SetArg(1, bufferRowPointers.Handle);
            kernel.SetArg(2, bufferInput.Handle);
            kernel.SetArg(3, bufferOutput.Handle);
            kernel.SetArg(4, M);
            kernel.SetArg(5, K);
            kernel.SetArg(6, N);
            kernel.SetArg(7, epsilon);

            var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(N, M);
            kernel.Execute2D(N, M, localSizeX, localSizeY);
        }

        #endregion

        // The one place this backend drains its queue for a caller. Operations do not Finish after enqueuing:
        // the queue is in order, so a later kernel sees an earlier one's results; a host read is a blocking
        // download that waits on its own; and OpenCL keeps a released buffer alive until the commands using it
        // complete (pooled buffers are retired against completion events before reuse). Per-op Finish calls
        // had serialized the host with the device on every GEMM, fused GEMM, attention and scan.
        public void Synchronize()
        {
            _context?.Finish();
        }

        #region IAsyncGpuBackend Implementation

        /// <inheritdoc/>
        public IGpuStream CreateStream(GpuStreamType streamType)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            return new OpenClCommandQueue(this, _context.Context, _context.Device, streamType, enableProfiling: false);
        }

        /// <summary>
        /// Creates an explicitly profiling-capable queue for device-event benchmarking.
        /// The normal serving queues remain profiling-free so timing instrumentation adds no
        /// overhead to production dispatch.
        /// </summary>
        public IGpuStream CreateProfilingStream(GpuStreamType streamType)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (!_context.IsProfilingEnabled)
                throw new NotSupportedException("The selected OpenCL device does not support profiling queues.");
            return new OpenClCommandQueue(
                this, _context.Context, _context.Device, streamType, enableProfiling: true);
        }

        /// <inheritdoc/>
        public IGpuStream CreateStream(GpuStreamType streamType, int priority)
        {
            // OpenCL doesn't support queue priorities, so we ignore the priority parameter
            return CreateStream(streamType);
        }

        /// <inheritdoc/>
        public IGpuEvent CreateEvent()
        {
            // Create an unrecorded event (will be recorded later)
            return new OpenClEvent(this, IntPtr.Zero, null, profilingEnabled: false);
        }

        /// <inheritdoc/>
        public IGpuEvent CreateEvent(bool enableTiming)
        {
            return new OpenClEvent(this, IntPtr.Zero, null, profilingEnabled: enableTiming);
        }

        /// <inheritdoc/>
        public void RecordEvent(IGpuEvent gpuEvent, IGpuStream stream)
        {
            if (gpuEvent is not OpenClEvent openClEvent)
                throw new ArgumentException("Event must be an OpenClEvent", nameof(gpuEvent));

            openClEvent.Record(stream);
        }

        /// <inheritdoc/>
        public void StreamWaitEvent(IGpuStream stream, IGpuEvent gpuEvent)
        {
            if (stream is not OpenClCommandQueue openClQueue)
                throw new ArgumentException("Stream must be an OpenClCommandQueue", nameof(stream));

            openClQueue.WaitEvent(gpuEvent);
        }

        /// <inheritdoc/>
        public GpuSyncPoint CreateSyncPoint(IGpuStream stream)
        {
            if (stream is not OpenClCommandQueue openClQueue)
                throw new ArgumentException("Stream must be an OpenClCommandQueue", nameof(stream));

            return new OpenClSyncPoint(this, openClQueue);
        }

        /// <inheritdoc/>
        public GpuSyncPoint CreateSyncPoint()
        {
            if (_defaultStream == null)
                throw new GpuCapabilityUnavailableException("Backend not initialized");

            return new OpenClSyncPoint(this, _defaultStream);
        }

        /// <inheritdoc/>
        public void UploadBufferAsync([ReadOnlyOperand] float[] data, IGpuBuffer buffer, IGpuStream stream)
        {
            if (data == null) throw new ArgumentNullException(nameof(data));
            UploadBufferAsync(data, data.Length, buffer, stream, pooledStaging: null);
        }

        // Writes data[0 .. count) into buffer on stream; the pin (and pooledStaging, when the data is a staging array
        // rented from ArrayPool<float>.Shared) is released once the copy completes. data is only read; the staging array
        // is passed separately because this method owns it, and returning it to the pool is not a read.
        private void UploadBufferAsync([ReadOnlyOperand] float[] data, int count, IGpuBuffer buffer, IGpuStream stream, float[]? pooledStaging)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (buffer == null) throw new ArgumentNullException(nameof(buffer));
            if (stream == null) throw new ArgumentNullException(nameof(stream));
            if (count > buffer.Size)
                throw new ArgumentException(
                    $"Source length {count} exceeds buffer capacity {buffer.Size}.", nameof(data));

            var openClBuffer = (DirectOpenClGpuBuffer)buffer;
            GCHandle pinned = GCHandle.Alloc(data, GCHandleType.Pinned);
            IntPtr transferEvent = IntPtr.Zero;
            bool ownershipTransferred = false;
            var memories = DirectOpenClSubmission.GetDirectSubmissionMemories(openClBuffer.Buffer);
            try
            {
                int err;
                lock (DirectOpenClSubmission.Gate)
                {
                    using var waits = DirectOpenClSubmission.PrepareLocked(stream.Handle, memories);
                    err = OpenClNativeBindings.EnqueueWriteBufferWithEvent(
                        stream.Handle, openClBuffer.Buffer.Handle, 0, UIntPtr.Zero,
                        (UIntPtr)((long)count * sizeof(float)), pinned.AddrOfPinnedObject(),
                        waits.Count, waits.Pointer, out transferEvent);
                    if (err == OpenClNativeBindings.CL_SUCCESS)
                        DirectOpenClSubmission.CommitLocked(stream.Handle, memories);
                }

                if (err != OpenClNativeBindings.CL_SUCCESS)
                    throw new InvalidOperationException($"clEnqueueWriteBuffer failed: {err}");

                OpenClNativeBindings.Flush(stream.Handle);
                ownershipTransferred = true;
                _context.TrackHostTransfer(transferEvent, pinned, pooledStaging);
            }
            finally
            {
                DirectOpenClSubmission.ReleaseDirectSubmissionMemories(memories);
                if (!ownershipTransferred)
                {
                    if (transferEvent != IntPtr.Zero)
                    {
                        OpenClNativeBindings.WaitForEvents(1, new[] { transferEvent });
                        OpenClNativeBindings.ReleaseEvent(transferEvent);
                    }
                    if (pinned.IsAllocated) pinned.Free();
                    if (pooledStaging is not null) System.Buffers.ArrayPool<float>.Shared.Return(pooledStaging);
                }
            }
        }

        /// <inheritdoc/>
        public void UploadBufferAsync(ReadOnlySpan<float> data, IGpuBuffer buffer, IGpuStream stream)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (buffer == null) throw new ArgumentNullException(nameof(buffer));
            if (stream == null) throw new ArgumentNullException(nameof(stream));

            if (data.Length > buffer.Size)
                throw new ArgumentException(
                    $"Source length {data.Length} exceeds buffer capacity {buffer.Size}.", nameof(data));

            // A ReadOnlySpan may point at movable managed memory or the caller's stack. Neither can legally
            // outlive this asynchronous method, so stage it into an array whose pin is retained until the device
            // copy completes. The array is rented and returned to the pool then: a fresh array per upload made a
            // host copy the size of every upload (a bf16 weight re-uploaded under a device budget allocated its
            // whole size each time).
            var staging = System.Buffers.ArrayPool<float>.Shared.Rent(data.Length);
            try
            {
                data.CopyTo(staging);
            }
            catch
            {
                System.Buffers.ArrayPool<float>.Shared.Return(staging);
                throw;
            }
            UploadBufferAsync(staging, data.Length, buffer, stream, pooledStaging: staging);
        }

        /// <inheritdoc/>
        public void DownloadBufferAsync(IGpuBuffer buffer, float[] destination, IGpuStream stream)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (buffer == null) throw new ArgumentNullException(nameof(buffer));
            if (destination == null) throw new ArgumentNullException(nameof(destination));
            if (stream == null) throw new ArgumentNullException(nameof(stream));
            if (destination.Length > buffer.Size)
                throw new ArgumentException(
                    $"Destination length {destination.Length} exceeds buffer capacity {buffer.Size}.",
                    nameof(destination));

            var openClBuffer = (DirectOpenClGpuBuffer)buffer;
            GCHandle pinned = GCHandle.Alloc(destination, GCHandleType.Pinned);
            IntPtr transferEvent = IntPtr.Zero;
            bool ownershipTransferred = false;
            var memories = DirectOpenClSubmission.GetDirectSubmissionMemories(openClBuffer.Buffer);
            try
            {
                int err;
                lock (DirectOpenClSubmission.Gate)
                {
                    using var waits = DirectOpenClSubmission.PrepareLocked(stream.Handle, memories);
                    err = OpenClNativeBindings.EnqueueReadBufferWithEvent(
                        stream.Handle, openClBuffer.Buffer.Handle, 0, UIntPtr.Zero,
                        (UIntPtr)(destination.Length * sizeof(float)), pinned.AddrOfPinnedObject(),
                        waits.Count, waits.Pointer, out transferEvent);
                    if (err == OpenClNativeBindings.CL_SUCCESS)
                        DirectOpenClSubmission.CommitLocked(stream.Handle, memories);
                }

                if (err != OpenClNativeBindings.CL_SUCCESS)
                    throw new InvalidOperationException($"clEnqueueReadBuffer failed: {err}");

                OpenClNativeBindings.Flush(stream.Handle);
                _context.TrackHostTransfer(transferEvent, pinned);
                ownershipTransferred = true;
            }
            finally
            {
                DirectOpenClSubmission.ReleaseDirectSubmissionMemories(memories);
                if (!ownershipTransferred)
                {
                    if (transferEvent != IntPtr.Zero)
                    {
                        OpenClNativeBindings.WaitForEvents(1, new[] { transferEvent });
                        OpenClNativeBindings.ReleaseEvent(transferEvent);
                    }
                    if (pinned.IsAllocated) pinned.Free();
                }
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
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (source == null) throw new ArgumentNullException(nameof(source));
            if (destination == null) throw new ArgumentNullException(nameof(destination));
            if (stream == null) throw new ArgumentNullException(nameof(stream));

            var srcBuffer = (DirectOpenClGpuBuffer)source;
            var dstBuffer = (DirectOpenClGpuBuffer)destination;

            GpuLaunchProbe.OnLaunch(); // device-to-device copy = GPU-resident work
            int err = EnqueueTrackedCopy(
                stream.Handle,
                srcBuffer.Buffer,
                dstBuffer.Buffer,
                srcBuffer.Buffer.Handle,
                dstBuffer.Buffer.Handle,
                UIntPtr.Zero,
                UIntPtr.Zero,
                (UIntPtr)(size * sizeof(float)));

            if (err != OpenClNativeBindings.CL_SUCCESS)
                throw new InvalidOperationException($"clEnqueueCopyBuffer failed: {err}");
        }

        /// <inheritdoc/>
        public void GemmAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K,
            float alpha, float beta, IGpuStream stream)
        {
            // Matmul autocast rounds the operands on the backend's own queue, which a GEMM on another stream's queue
            // would not be ordered after: under a casting scope the product runs in order, on that queue.
            if (_gemmAutocast.CastType is not null)
            {
                Gemm(A, B, C, M, N, K, alpha, beta);
                return;
            }

            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            // Use the simple tiled kernel for async operations on specific streams
            var kernel = _kernelCache["gemm_tiled_simple"];

            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferB.Handle);
            kernel.SetArg(2, bufferC.Handle);
            kernel.SetArg(3, M);
            kernel.SetArg(4, N);
            kernel.SetArg(5, K);
            kernel.SetArg(6, alpha);
            kernel.SetArg(7, beta);

            const int tileSize = 16;
            const int wgSize = 16;
            int numTilesM = (M + tileSize - 1) / tileSize;
            int numTilesN = (N + tileSize - 1) / tileSize;
            int globalSizeX = numTilesM * wgSize;
            int globalSizeY = numTilesN * wgSize;

            // Execute on the specified stream
            kernel.Execute2DOnQueue(stream.Handle, globalSizeX, globalSizeY, wgSize, wgSize);
        }

        /// <inheritdoc/>
        public void FusedGemmBiasActivationAsync(IGpuBuffer A, IGpuBuffer B, IGpuBuffer bias, IGpuBuffer output,
            int M, int N, int K, FusedActivationType activation, IGpuStream stream)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            if (activation == FusedActivationType.Softmax)
            {
                FusedGemmBiasRowSoftmax(A, B, bias, output, M, N, K, stream);
                return;
            }

            // Map activation to fused kernel name
            string kernelName = activation switch
            {
                FusedActivationType.ReLU => "gemm_bias_relu",
                FusedActivationType.Sigmoid => "gemm_bias_sigmoid",
                FusedActivationType.Tanh => "gemm_bias_tanh",
                FusedActivationType.None => "gemm_bias",
                _ => throw new NotSupportedException($"Activation type {activation} not supported for fused GEMM")
            };

            if (!_kernelCache.TryGetValue(kernelName, out var kernel))
                throw new GpuCapabilityUnavailableException($"Fused kernel not found: {kernelName}");

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferBias = ((DirectOpenClGpuBuffer)bias).Buffer;
            var bufferC = ((DirectOpenClGpuBuffer)output).Buffer;

            kernel.SetArg(0, bufferA.Handle);
            kernel.SetArg(1, bufferB.Handle);
            kernel.SetArg(2, bufferBias.Handle);
            kernel.SetArg(3, bufferC.Handle);
            kernel.SetArg(4, M);
            kernel.SetArg(5, N);
            kernel.SetArg(6, K);

            var (globalX, globalY, tile) = FusedGemmLaunchShape(M, N);
            kernel.Execute2DOnQueue(stream.Handle, globalX, globalY, tile, tile);
        }

        /// <summary>
        /// GEMM + bias followed by a softmax over each of the <paramref name="M"/> rows of length <paramref name="N"/>.
        /// A softmax reads its whole row, so it has no per-element GEMM epilogue: the affine part is the plain
        /// <c>gemm_bias</c> launch on the caller's <paramref name="stream"/>, into scratch logits. The row softmax
        /// kernel runs on the backend queue, so the caller's queue is drained before it and the backend queue after
        /// it; the result is complete in <paramref name="output"/> on return.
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

        /// <inheritdoc/>
        public void SynchronizeStream(IGpuStream stream)
        {
            if (stream == null) throw new ArgumentNullException(nameof(stream));

            int err = OpenClNativeBindings.Finish(stream.Handle);
            if (err != OpenClNativeBindings.CL_SUCCESS)
                throw new InvalidOperationException($"clFinish failed: {err}");
        }

        /// <inheritdoc/>
        public bool QueryStreamComplete(IGpuStream stream)
        {
            if (stream is not OpenClCommandQueue openClQueue)
                throw new ArgumentException("Stream must be an OpenClCommandQueue", nameof(stream));

            return openClQueue.Query();
        }

        /// <inheritdoc/>
        public bool QueryEventComplete(IGpuEvent gpuEvent)
        {
            if (gpuEvent is not OpenClEvent openClEvent)
                throw new ArgumentException("Event must be an OpenClEvent", nameof(gpuEvent));

            return openClEvent.Query();
        }

        /// <inheritdoc/>
        public float GetEventElapsedTime(IGpuEvent start, IGpuEvent end)
        {
            if (start is not OpenClEvent openClStart)
                throw new ArgumentException("Start event must be an OpenClEvent", nameof(start));
            if (end is not OpenClEvent openClEnd)
                throw new ArgumentException("End event must be an OpenClEvent", nameof(end));

            return openClEnd.GetElapsedTime(openClStart);
        }

        #endregion

        #region Profiling and Diagnostics

        /// <summary>
        /// Gets whether profiling is enabled on this backend.
        /// Profiling requires a command queue created with CL_QUEUE_PROFILING_ENABLE.
        /// </summary>
        public bool IsProfilingEnabled => _context?.IsProfilingEnabled ?? false;

        /// <summary>
        /// Gets GPU device information for diagnostics.
        /// </summary>
        public GpuDeviceInfo GetDeviceInfo()
        {
            if (_context == null)
                return new GpuDeviceInfo();

            return new GpuDeviceInfo
            {
                DeviceName = DeviceName,
                DeviceVendor = DeviceVendor,
                ComputeUnits = ComputeUnits,
                GlobalMemoryBytes = GlobalMemoryBytes,
                LocalMemoryBytes = LocalMemoryBytes,
                MaxWorkGroupSize = (int)_maxWorkGroupSize,
                MaxWorkItemSizes = _maxWorkItemSizes,
                ClockFrequencyMHz = _context.ClockFrequencyMHz,
                SupportsFp16 = _supportsFp16,
                SupportsSubgroups = _supportsSubgroups,
                // Theoretical peak GFLOPS: 2 ops per FMA * CUs * SIMDs per CU * wavefront size * clock
                // For AMD RDNA: ~64 FMA ops per CU per cycle
                // For NVIDIA: ~128 FMA ops per SM per cycle
                TheoreticalPeakGflops = EstimateTheoreticalGflops()
            };
        }

        private double EstimateTheoreticalGflops()
        {
            if (_context == null) return 0;

            // Estimate based on vendor and compute units
            double opsPerCuPerCycle;
            if (DeviceVendor.Contains("NVIDIA"))
            {
                // NVIDIA: ~128 FP32 ops per SM per cycle (Ampere/Ada)
                opsPerCuPerCycle = 128;
            }
            else if (DeviceVendor.Contains("AMD") || DeviceVendor.Contains("Advanced Micro"))
            {
                // AMD RDNA: ~128 FP32 ops per CU per cycle (dual issue)
                opsPerCuPerCycle = 128;
            }
            else
            {
                // Intel/Other: ~32 FP32 ops per EU per cycle (conservative)
                opsPerCuPerCycle = 32;
            }

            // GFLOPS = CUs * ops/CU/cycle * MHz * 1e-3
            return ComputeUnits * opsPerCuPerCycle * _context.ClockFrequencyMHz / 1000.0;
        }

        /// <summary>
        /// Executes GEMM with comprehensive profiling diagnostics.
        /// Uses OpenCL profiling events for accurate GPU timing.
        /// </summary>
        /// <param name="A">Input matrix A (M x K)</param>
        /// <param name="B">Input matrix B (K x N)</param>
        /// <param name="C">Output matrix C (M x N)</param>
        /// <param name="M">Number of rows in A and C</param>
        /// <param name="N">Number of columns in B and C</param>
        /// <param name="K">Number of columns in A / rows in B</param>
        /// <param name="alpha">Scalar multiplier for A*B</param>
        /// <param name="beta">Scalar multiplier for C</param>
        /// <returns>Detailed timing and performance diagnostics</returns>
        public GemmDiagnostics GemmWithDiagnostics(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var diagnostics = new GemmDiagnostics
            {
                M = M,
                N = N,
                K = K,
                KernelName = "unknown",
                IsProfilingAvailable = _context.IsProfilingEnabled
            };

            var sw = Stopwatch.StartNew();
            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            // Calculate theoretical metrics
            long flops = 2L * M * N * K; // 2 ops (multiply + add) per output element per K
            long bytesRead = (long)(M * K + K * N) * sizeof(float);  // A + B
            long bytesWritten = (long)M * N * sizeof(float);  // C
            long totalBytes = bytesRead + bytesWritten;
            diagnostics.FlopsRequired = flops;
            diagnostics.BytesTransferred = totalBytes;

            IntPtr kernelEvent = IntPtr.Zero;

            try
            {
                if (M >= 128 && N >= 128 && K >= 64)
                {
                    // Large matrix - use optimized kernel
                    diagnostics.KernelName = "gemm_double_buffered";
                    var kernel = _kernelCache["gemm_double_buffered"];

                    kernel.SetArg(0, bufferA.Handle);
                    kernel.SetArg(1, bufferB.Handle);
                    kernel.SetArg(2, bufferC.Handle);
                    kernel.SetArg(3, M);
                    kernel.SetArg(4, N);
                    kernel.SetArg(5, K);
                    kernel.SetArg(6, alpha);
                    kernel.SetArg(7, beta);

                    int numTilesM = (M + GemmKernel.TILE_M - 1) / GemmKernel.TILE_M;
                    int numTilesN = (N + GemmKernel.TILE_N - 1) / GemmKernel.TILE_N;
                    int globalSizeX = numTilesM * GemmKernel.WG_SIZE_M;
                    int globalSizeY = numTilesN * GemmKernel.WG_SIZE_N;

                    diagnostics.GlobalSizeX = globalSizeX;
                    diagnostics.GlobalSizeY = globalSizeY;
                    diagnostics.LocalSizeX = GemmKernel.WG_SIZE_M;
                    diagnostics.LocalSizeY = GemmKernel.WG_SIZE_N;
                    diagnostics.WorkItemsLaunched = globalSizeX * globalSizeY;
                    diagnostics.WorkGroupsLaunched = numTilesM * numTilesN;

                    kernelEvent = kernel.Execute2DProfiled(globalSizeX, globalSizeY, GemmKernel.WG_SIZE_M, GemmKernel.WG_SIZE_N);
                }
                else
                {
                    // Small matrix - use simple kernel
                    diagnostics.KernelName = "gemm_small";
                    var kernel = _kernelCache["gemm_small"];

                    kernel.SetArg(0, bufferA.Handle);
                    kernel.SetArg(1, bufferB.Handle);
                    kernel.SetArg(2, bufferC.Handle);
                    kernel.SetArg(3, M);
                    kernel.SetArg(4, N);
                    kernel.SetArg(5, K);
                    kernel.SetArg(6, alpha);
                    kernel.SetArg(7, beta);

                    var (localSizeX, localSizeY) = CalculateOptimalWorkGroupSize(M, N);
                    diagnostics.GlobalSizeX = M;
                    diagnostics.GlobalSizeY = N;
                    diagnostics.LocalSizeX = localSizeX;
                    diagnostics.LocalSizeY = localSizeY;
                    diagnostics.WorkItemsLaunched = M * N;
                    diagnostics.WorkGroupsLaunched = ((M + localSizeX - 1) / localSizeX) * ((N + localSizeY - 1) / localSizeY);

                    kernelEvent = kernel.Execute2DProfiled(M, N, localSizeX, localSizeY);
                }

                // Wait for kernel completion and get profiling info
                if (kernelEvent != IntPtr.Zero && _context.IsProfilingEnabled)
                {
                    // Wait for event to complete
                    var events = new IntPtr[] { kernelEvent };
                    int waitErr = OpenClNativeBindings.WaitForEvents(1, events);

                    if (waitErr == OpenClNativeBindings.CL_SUCCESS)
                    {
                        // Get GPU timestamps (in nanoseconds)
                        ulong queued = OpenClNativeBindings.GetEventProfilingInfoULong(kernelEvent, OpenClNativeBindings.CL_PROFILING_COMMAND_QUEUED);
                        ulong submit = OpenClNativeBindings.GetEventProfilingInfoULong(kernelEvent, OpenClNativeBindings.CL_PROFILING_COMMAND_SUBMIT);
                        ulong start = OpenClNativeBindings.GetEventProfilingInfoULong(kernelEvent, OpenClNativeBindings.CL_PROFILING_COMMAND_START);
                        ulong end = OpenClNativeBindings.GetEventProfilingInfoULong(kernelEvent, OpenClNativeBindings.CL_PROFILING_COMMAND_END);

                        diagnostics.QueueToSubmitNs = submit - queued;
                        diagnostics.SubmitToStartNs = start - submit;
                        diagnostics.KernelExecutionNs = end - start;
                        diagnostics.TotalGpuTimeNs = end - queued;

                        // Calculate achieved performance
                        double kernelTimeSeconds = diagnostics.KernelExecutionNs / 1e9;
                        if (kernelTimeSeconds > 0)
                        {
                            diagnostics.AchievedGflops = flops / kernelTimeSeconds / 1e9;
                            diagnostics.AchievedBandwidthGBps = totalBytes / kernelTimeSeconds / 1e9;
                        }
                    }
                    else
                    {
                        diagnostics.ProfilingError = $"WaitForEvents failed with error {waitErr}";
                    }
                }
                else
                {
                    // Fallback to wall clock timing
                    _context?.Finish();
                    diagnostics.WallClockMs = sw.Elapsed.TotalMilliseconds;
                    if (diagnostics.WallClockMs > 0)
                    {
                        diagnostics.AchievedGflops = flops / (diagnostics.WallClockMs / 1000.0) / 1e9;
                        diagnostics.AchievedBandwidthGBps = totalBytes / (diagnostics.WallClockMs / 1000.0) / 1e9;
                    }
                }
            }
            finally
            {
                // Release the event
                if (kernelEvent != IntPtr.Zero)
                {
                    OpenClNativeBindings.ReleaseEvent(kernelEvent);
                }
            }

            sw.Stop();
            if (diagnostics.WallClockMs == 0)
            {
                diagnostics.WallClockMs = sw.Elapsed.TotalMilliseconds;
            }

            // Calculate efficiency metrics
            var deviceInfo = GetDeviceInfo();
            if (deviceInfo.TheoreticalPeakGflops > 0)
            {
                diagnostics.ComputeEfficiency = diagnostics.AchievedGflops / deviceInfo.TheoreticalPeakGflops * 100;
            }

            // Estimate memory bound vs compute bound
            // Arithmetic intensity = FLOPS / Bytes
            double arithmeticIntensity = (double)flops / totalBytes;
            diagnostics.ArithmeticIntensity = arithmeticIntensity;

            // Roofline analysis: if achieved GFLOPS is limited by bandwidth
            // peak_compute_bound_gflops = theoretical_peak
            // peak_memory_bound_gflops = bandwidth * arithmetic_intensity
            // If achieved is closer to memory bound, we're memory limited
            if (diagnostics.AchievedBandwidthGBps > 0)
            {
                double memoryBoundPeakGflops = diagnostics.AchievedBandwidthGBps * arithmeticIntensity;
                diagnostics.IsLikelyMemoryBound = diagnostics.AchievedGflops < memoryBoundPeakGflops * 0.8;
            }

            return diagnostics;
        }

        /// <summary>
        /// Prints comprehensive profiling diagnostics for a GEMM operation.
        /// </summary>
        public void PrintGemmDiagnostics(GemmDiagnostics diagnostics)
        {
            void WriteColored(string message, ConsoleColor color)
            {
                if (Console.IsOutputRedirected)
                {
                    WriteDiag(message);
                    return;
                }

                var previous = Console.ForegroundColor;
                Console.ForegroundColor = color;
                WriteDiag(message);
                Console.ForegroundColor = previous;
            }

            if (DiagnosticOutput) Console.WriteLine();
            WriteDiag("=== OpenCL GEMM Diagnostics ===");
            WriteDiag($"Matrix dimensions: M={diagnostics.M}, N={diagnostics.N}, K={diagnostics.K}");
            WriteDiag($"Kernel: {diagnostics.KernelName}");
            WriteDiag($"Work configuration: Global({diagnostics.GlobalSizeX}x{diagnostics.GlobalSizeY}), Local({diagnostics.LocalSizeX}x{diagnostics.LocalSizeY})");
            WriteDiag($"Work items launched: {diagnostics.WorkItemsLaunched:N0}");
            WriteDiag($"Work groups launched: {diagnostics.WorkGroupsLaunched:N0}");
            if (DiagnosticOutput) Console.WriteLine();

            if (diagnostics.IsProfilingAvailable && diagnostics.KernelExecutionNs > 0)
            {
                WriteDiag("--- GPU Timing (from OpenCL events) ---");
                WriteDiag($"Queue to Submit: {diagnostics.QueueToSubmitNs / 1e6:F3} ms");
                WriteDiag($"Submit to Start (launch overhead): {diagnostics.SubmitToStartNs / 1e6:F3} ms");
                WriteDiag($"Kernel Execution: {diagnostics.KernelExecutionNs / 1e6:F3} ms");
                WriteDiag($"Total GPU Time: {diagnostics.TotalGpuTimeNs / 1e6:F3} ms");
            }
            else if (!string.IsNullOrEmpty(diagnostics.ProfilingError))
            {
                WriteDiag($"Profiling error: {diagnostics.ProfilingError}");
            }

            WriteDiag($"Wall clock time: {diagnostics.WallClockMs:F3} ms");
            if (DiagnosticOutput) Console.WriteLine();

            WriteDiag("--- Performance Metrics ---");
            WriteDiag($"FLOPS required: {diagnostics.FlopsRequired:N0} ({diagnostics.FlopsRequired / 1e9:F2} GFLOP)");
            WriteDiag($"Bytes transferred: {diagnostics.BytesTransferred:N0} ({diagnostics.BytesTransferred / 1e6:F2} MB)");
            WriteDiag($"Arithmetic intensity: {diagnostics.ArithmeticIntensity:F2} FLOP/byte");
            WriteDiag($"Achieved GFLOPS: {diagnostics.AchievedGflops:F2}");
            WriteDiag($"Achieved bandwidth: {diagnostics.AchievedBandwidthGBps:F2} GB/s");
            WriteDiag($"Compute efficiency: {diagnostics.ComputeEfficiency:F1}% of theoretical peak");
            if (DiagnosticOutput) Console.WriteLine();

            WriteDiag("--- Bottleneck Analysis ---");
            if (diagnostics.SubmitToStartNs > diagnostics.KernelExecutionNs * 0.5 && diagnostics.KernelExecutionNs > 0)
            {
                WriteColored("WARNING: High launch overhead detected (>50% of kernel time)", ConsoleColor.Yellow);
                WriteDiag("  -> Consider batching multiple small operations");
            }
            if (diagnostics.IsLikelyMemoryBound)
            {
                WriteColored("LIKELY MEMORY BOUND: Achieved GFLOPS limited by memory bandwidth", ConsoleColor.Yellow);
                WriteDiag("  -> Consider using data tiling, caching, or reducing data movement");
            }
            else if (diagnostics.ComputeEfficiency < 50)
            {
                WriteColored("LIKELY COMPUTE BOUND with low efficiency:", ConsoleColor.Red);
                WriteDiag("  -> Check for bank conflicts, divergent warps, or suboptimal work group size");
            }
            else if (diagnostics.ComputeEfficiency < 80)
            {
                WriteColored("MODERATE EFFICIENCY: Some room for optimization", ConsoleColor.Yellow);
            }
            else
            {
                WriteColored("GOOD EFFICIENCY: Kernel is well-optimized", ConsoleColor.Green);
            }
            if (DiagnosticOutput) Console.WriteLine();
        }

        /// <summary>
        /// Runs a diagnostic benchmark on the GEMM kernel with various matrix sizes.
        /// </summary>
        public void RunGemmBenchmark(int[] sizes, int warmupIterations = 3, int benchmarkIterations = 10)
        {
            if (_context == null)
            {
                WriteDiag("OpenCL context not available");
                return;
            }

            var deviceInfo = GetDeviceInfo();
            WriteDiag("=== OpenCL GEMM Benchmark ===");
            WriteDiag($"Device: {deviceInfo.DeviceName}");
            WriteDiag($"Vendor: {deviceInfo.DeviceVendor}");
            WriteDiag($"Compute Units: {deviceInfo.ComputeUnits}");
            WriteDiag($"Clock: {deviceInfo.ClockFrequencyMHz} MHz");
            WriteDiag($"Theoretical Peak: {deviceInfo.TheoreticalPeakGflops:F0} GFLOPS");
            WriteDiag($"Profiling enabled: {IsProfilingEnabled}");
            if (DiagnosticOutput) Console.WriteLine();

            int sizeIndex = 0;
            foreach (int size in sizes)
            {
                sizeIndex++;
                int M = size, N = size, K = size;
                WriteDiag($"[Progress] {sizeIndex}/{sizes.Length} size {size}x{size}x{size}");
                WriteDiag($"--- Matrix size: {size}x{size}x{size} ---");

                // Allocate buffers
                var dataA = new float[M * K];
                var dataB = new float[K * N];
                for (int i = 0; i < dataA.Length; i++) dataA[i] = 1.0f;
                for (int i = 0; i < dataB.Length; i++) dataB[i] = 1.0f;

                using var bufA = AllocateBuffer(dataA);
                using var bufB = AllocateBuffer(dataB);
                using var bufC = AllocateBuffer(M * N);

                // Warmup
                for (int i = 0; i < warmupIterations; i++)
                {
                    Gemm(bufA, bufB, bufC, M, N, K);
                }
                Synchronize();

                // Benchmark with diagnostics
                var allDiagnostics = new List<GemmDiagnostics>();
                for (int i = 0; i < benchmarkIterations; i++)
                {
                    var diag = GemmWithDiagnostics(bufA, bufB, bufC, M, N, K);
                    allDiagnostics.Add(diag);
                }

                // Summarize results
                double avgKernelTimeMs = 0;
                double avgGflops = 0;
                double avgBandwidth = 0;
                double avgLaunchOverhead = 0;

                foreach (var d in allDiagnostics)
                {
                    if (d.KernelExecutionNs > 0)
                    {
                        avgKernelTimeMs += d.KernelExecutionNs / 1e6;
                        avgLaunchOverhead += d.SubmitToStartNs / 1e6;
                    }
                    else
                    {
                        avgKernelTimeMs += d.WallClockMs;
                    }
                    avgGflops += d.AchievedGflops;
                    avgBandwidth += d.AchievedBandwidthGBps;
                }

                avgKernelTimeMs /= benchmarkIterations;
                avgGflops /= benchmarkIterations;
                avgBandwidth /= benchmarkIterations;
                avgLaunchOverhead /= benchmarkIterations;

                WriteDiag($"  Kernel: {allDiagnostics[0].KernelName}");
                WriteDiag($"  Avg kernel time: {avgKernelTimeMs:F3} ms");
                if (avgLaunchOverhead > 0)
                {
                    WriteDiag($"  Avg launch overhead: {avgLaunchOverhead:F3} ms");
                }
                WriteDiag($"  Avg GFLOPS: {avgGflops:F2}");
                WriteDiag($"  Avg bandwidth: {avgBandwidth:F2} GB/s");
                WriteDiag($"  Efficiency: {avgGflops / deviceInfo.TheoreticalPeakGflops * 100:F1}%");
                if (DiagnosticOutput) Console.WriteLine();
            }
        }


        /// <summary>
        /// Execute GEMM using dynamically compiled kernel with parameters baked in.
        /// </summary>
        public double GemmWithDynamicKernel(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, GemmConfig config)
        {
            if (_context == null || _dynamicGemm == null)
                throw new GpuCapabilityUnavailableException("OpenCL context or dynamic GEMM not available");

            var sw = Stopwatch.StartNew();
            if (!TryExecutePackedDynamicGemm(A, B, C, M, N, K, 1.0f, 0.0f, config))
                throw new InvalidOperationException("Packed GEMM execution failed");
            _dynamicGemm.Synchronize();
            sw.Stop();

            return sw.Elapsed.TotalMilliseconds;
        }

        /// <summary>
        /// Runs Bayesian optimization to find the optimal GEMM kernel configuration.
        /// </summary>
        /// <summary>
        /// Enable verbose diagnostics for GEMM tuning and kernel compilation.
        /// </summary>
        public static bool EnableTuningDiagnostics
        {
            get => GemmAutoTuner.EnableDiagnostics;
            set
            {
                GemmAutoTuner.EnableDiagnostics = value;
                DynamicGemmKernel.EnableDiagnostics = value;
            }
        }

        public TuningResult[] RunBayesianGemmOptimization(int M, int N, int K, int maxTrials = 20, int warmupRuns = 2, int benchmarkRuns = 3)
        {
            if (_context == null || _dynamicGemm == null)
                throw new GpuCapabilityUnavailableException("OpenCL context or dynamic GEMM not available");

            ConfigureOfflineTuning();

            var capabilities = GpuCapabilities.Detect(ComputeUnits, GlobalMemoryBytes, (int)LocalMemoryBytes,
                (int)_maxWorkGroupSize, DeviceVendor, DeviceName, _context.Extensions, _maxWorkItemSizes);

            WriteDiag("=== Bayesian GEMM Optimization ===");
            WriteDiag($"Matrix: {M}x{N}x{K}, Device: {DeviceName}, Max trials: {maxTrials}");

            // Print GPU capabilities if diagnostics enabled
            if (EnableTuningDiagnostics)
            {
                WriteDiag("[GPU Capabilities]");
                WriteDiag(capabilities.GetDiagnosticString());
            }

            var dataA = new float[M * K];
            var dataB = new float[K * N];
            for (int i = 0; i < dataA.Length; i++) dataA[i] = 1.0f;
            for (int i = 0; i < dataB.Length; i++) dataB[i] = 1.0f;

            using var bufA = AllocateBuffer(dataA);
            using var bufB = AllocateBuffer(dataB);
            using var bufC = AllocateBuffer(M * N);

            string deviceSignature = GetDeviceSignature();
            using var database = new GemmTuningDatabase(deviceSignature: deviceSignature);
            if (GpuGemmOptions.ResetTuningDatabase && !_tuningDbResetDone)
            {
                database.Clear();
                lock (_tunedConfigLock)
                {
                    _tunedConfigCache.Clear();
                }
                _tuningDbResetDone = true;
            }
            var tuner = new GemmAutoTuner();

            int benchmarkAttempts = 0;
            int benchmarkFailures = 0;
            double ops = 2.0 * M * N * K;

            double BenchmarkConfig(GemmConfig config, bool allowCached)
            {
                benchmarkAttempts++;

                // Validate config before attempting execution
                var validationError = ValidateDynamicGemmConfig(config);
                if (validationError != null)
                {
                    benchmarkFailures++;
                    if (EnableTuningDiagnostics)
                    {
                        WriteDiag($"  [Validation] {config.KernelName}: {validationError}");
                    }
                    database.MarkAsTested(M, N, K, config, 0);
                    return double.NaN;
                }

                if (allowCached && database.HasBeenTested(M, N, K, config))
                {
                    var cachedGflops = database.GetCachedGflops(M, N, K, config);
                    if (cachedGflops.HasValue && cachedGflops.Value > 0)
                    {
                        if (EnableTuningDiagnostics)
                        {
                            WriteDiag($"  [Cache] {config.KernelName}: {cachedGflops.Value:F2} GFLOPS");
                        }

                        return ops / (cachedGflops.Value * 1e6);
                    }

                    benchmarkFailures++;
                    return double.NaN;
                }

                try
                {
                    for (int i = 0; i < warmupRuns; i++)
                        GemmWithDynamicKernel(bufA, bufB, bufC, M, N, K, config);

                    double totalTimeMs = 0;
                    for (int i = 0; i < benchmarkRuns; i++)
                        totalTimeMs += GemmWithDynamicKernel(bufA, bufB, bufC, M, N, K, config);

                    double avgTimeMs = totalTimeMs / benchmarkRuns;
                    if (double.IsNaN(avgTimeMs) || double.IsInfinity(avgTimeMs) || avgTimeMs <= 0)
                    {
                        benchmarkFailures++;
                        database.MarkAsTested(M, N, K, config, 0);
                        return double.NaN;
                    }

                    double gflops = ops / (avgTimeMs * 1e6);
                    database.MarkAsTested(M, N, K, config, gflops);
                    return avgTimeMs;
                }
                catch (Exception ex)
                {
                    benchmarkFailures++;
                    WriteDiag($"  Config {config} failed: {ex.Message}");

                    // Print kernel stats on failure
                    if (EnableTuningDiagnostics && _dynamicGemm != null)
                    {
                        WriteDiag($"  [DynamicGemm Stats] {_dynamicGemm.GetDiagnosticStats()}");
                    }

                    database.MarkAsTested(M, N, K, config, 0);
                    return double.NaN;
                }
            }

            double BenchmarkConfigCached(GemmConfig config) => BenchmarkConfig(config, true);
            double BenchmarkConfigNoCache(GemmConfig config) => BenchmarkConfig(config, false);

            // Check for cached result first - use DATABASE GFLOPS as baseline
            var cachedEntry = database.GetBestConfigWithGflops(M, N, K);
            TuningResult? cachedResult = null;
            double databaseGflops = 0;  // The historical best from database - this is the threshold to beat

            if (cachedEntry.HasValue)
            {
                var cachedConfig = cachedEntry.Value.Config;
                databaseGflops = cachedEntry.Value.GFlops;  // Use stored GFLOPS as baseline
                WriteDiag($"Using cached configuration: {cachedConfig}");
                WriteDiag($"Database best: {databaseGflops:F2} GFLOPS (threshold to beat)");

                // Re-benchmark to validate config works and add to result set
                var cachedTimeMs = BenchmarkConfigNoCache(cachedConfig);
                if (!double.IsNaN(cachedTimeMs))
                {
                    double revalidatedGflops = (ops / (cachedTimeMs / 1000.0)) / 1e9;
                    cachedResult = new TuningResult
                    {
                        Config = cachedConfig,
                        TimeMs = cachedTimeMs,
                        GFlops = revalidatedGflops,
                        IsValid = true
                    };
                    WriteDiag($"Revalidated: {revalidatedGflops:F2} GFLOPS");
                }
            }

            // Run Bayesian optimization
            int initialRandomSamples = Math.Min(maxTrials, Math.Max(12, maxTrials / 10));
            var results = tuner.TuneWithBayesianOptimization(M, N, K, capabilities, BenchmarkConfigCached, maxTrials, initialRandomSamples, 0, 1);

            // Print final statistics
            if (EnableTuningDiagnostics)
            {
                WriteDiag($"\n[Benchmark Stats] Attempts: {benchmarkAttempts}, Failures: {benchmarkFailures}");
                if (_dynamicGemm != null)
                {
                    WriteDiag($"[DynamicGemm Stats] {_dynamicGemm.GetDiagnosticStats()}");
                }
            }

            // Merge cached result with optimization results
            var allResults = new List<TuningResult>(results);
            if (cachedResult.HasValue)
            {
                allResults.Add(cachedResult.Value);
            }

            // Sort by GFLOPS descending
            allResults.Sort((a, b) => b.GFlops.CompareTo(a.GFlops));

            if (allResults.Count > 0 && allResults[0].IsValid)
            {
                var best = allResults[0];
                WriteDiag($"Best: {best.Config} - {best.GFlops:F2} GFLOPS");

                // Only update database if we found something better than the DATABASE best
                // Note: We compare against databaseGflops (historical best), NOT re-benchmarked value
                if (best.GFlops > databaseGflops)
                {
                    WriteDiag($"NEW GLOBAL BEST! {best.GFlops:F2} > {databaseGflops:F2} GFLOPS (previous best)");
                    database.StoreResult(M, N, K, best.Config, best.GFlops);
                }
                else
                {
                    WriteDiag($"No improvement: {best.GFlops:F2} <= {databaseGflops:F2} GFLOPS (database best)");
                }
            }

            return allResults.ToArray();
        }

        /// <summary>
        /// Runs EXHAUSTIVE optimization (tests ALL configurations) like CLBlast does.
        /// This is slower but guarantees finding the global optimum.
        /// </summary>
        public TuningResult[] RunExhaustiveGemmOptimization(int M, int N, int K, int warmupRuns = 2, int benchmarkRuns = 3)
        {
            if (_context == null || _dynamicGemm == null)
                throw new GpuCapabilityUnavailableException("OpenCL context or dynamic GEMM not available");

            ConfigureOfflineTuning();

            var capabilities = GpuCapabilities.Detect(ComputeUnits, GlobalMemoryBytes, (int)LocalMemoryBytes,
                (int)_maxWorkGroupSize, DeviceVendor, DeviceName, _context.Extensions, _maxWorkItemSizes);

            WriteDiag("=== EXHAUSTIVE GEMM Optimization (CLBlast-style) ===");
            WriteDiag($"Matrix: {M}x{N}x{K}, Device: {DeviceName}");

            var dataA = new float[M * K];
            var dataB = new float[K * N];
            for (int i = 0; i < dataA.Length; i++) dataA[i] = 1.0f;
            for (int i = 0; i < dataB.Length; i++) dataB[i] = 1.0f;

            using var bufA = AllocateBuffer(dataA);
            using var bufB = AllocateBuffer(dataB);
            using var bufC = AllocateBuffer(M * N);

            string deviceSignature = GetDeviceSignature();
            using var database = new GemmTuningDatabase(deviceSignature: deviceSignature);
            if (GpuGemmOptions.ResetTuningDatabase && !_tuningDbResetDone)
            {
                database.Clear();
                lock (_tunedConfigLock)
                {
                    _tunedConfigCache.Clear();
                }
                _tuningDbResetDone = true;
            }
            var tuner = new GemmAutoTuner();
            double ops = 2.0 * M * N * K;

            double BenchmarkConfig(GemmConfig config, bool allowCached)
            {
                // Validate config before attempting execution
                var validationError = ValidateDynamicGemmConfig(config);
                if (validationError != null)
                {
                    if (EnableTuningDiagnostics)
                    {
                        WriteDiag($"  [Validation] {config.KernelName}: {validationError}");
                    }
                    database.MarkAsTested(M, N, K, config, 0);
                    return double.NaN;
                }

                if (allowCached && database.HasBeenTested(M, N, K, config))
                {
                    var cachedGflops = database.GetCachedGflops(M, N, K, config);
                    if (cachedGflops.HasValue && cachedGflops.Value > 0)
                    {
                        if (EnableTuningDiagnostics)
                        {
                            WriteDiag($"  [Cache] {config.KernelName}: {cachedGflops.Value:F2} GFLOPS");
                        }

                        return ops / (cachedGflops.Value * 1e6);
                    }

                    return double.NaN;
                }

                try
                {
                    for (int i = 0; i < warmupRuns; i++)
                        GemmWithDynamicKernel(bufA, bufB, bufC, M, N, K, config);

                    double totalTimeMs = 0;
                    for (int i = 0; i < benchmarkRuns; i++)
                        totalTimeMs += GemmWithDynamicKernel(bufA, bufB, bufC, M, N, K, config);

                    double avgTimeMs = totalTimeMs / benchmarkRuns;
                    if (double.IsNaN(avgTimeMs) || double.IsInfinity(avgTimeMs) || avgTimeMs <= 0)
                    {
                        database.MarkAsTested(M, N, K, config, 0);
                        return double.NaN;
                    }

                    double gflops = ops / (avgTimeMs * 1e6);
                    database.MarkAsTested(M, N, K, config, gflops);
                    return avgTimeMs;
                }
                catch (Exception ex)
                {
                    WriteDiag($"  Config {config} failed: {ex.Message}");
                    database.MarkAsTested(M, N, K, config, 0);
                    return double.NaN;
                }
            }

            double BenchmarkConfigCached(GemmConfig config) => BenchmarkConfig(config, true);

            // Use exhaustive search - tests ALL configurations
            var results = tuner.TuneForDimensions(M, N, K, capabilities, BenchmarkConfigCached, 0, 1, useFullSearchSpace: true);

            if (results.Length > 0 && results[0].IsValid)
            {
                var best = results[0];
                WriteDiag($"EXHAUSTIVE Best: {best.Config} - {best.GFlops:F2} GFLOPS");

                database.StoreResult(M, N, K, best.Config, best.GFlops);
            }

            return results;
        }

        /// <summary>
        /// Executes GEMM using the actual CLBlast library for head-to-head comparison.
        /// Returns the execution time in milliseconds, or -1 if CLBlast is not available.
        /// </summary>
        // C[1 x N] = alpha * A[1 x K] * B[K x N] through the split-K GEMV kernels. VGG-16's 25088 x 4096 classifier
        // took 4.7 ms through the tiled GEMM; its weights are 411 MB, so the bandwidth floor is under 2 ms. False (nothing
        // launched) unless M is 1, beta is 0, N is a multiple of 4 (vload4 alignment) and the kernels compiled.
        // With epilogueBias, C = act(A * B + bias) in the reduce (alpha is then 1): epilogueMode is bias_activation's, and
        // only 0, 1 and 6 are taken (see gemv_rowvec_reduce_epilogue).
        private bool TryExecuteRowVectorGemv(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha, float beta,
            IGpuBuffer? epilogueBias = null, int epilogueMode = 0, float epilogueSlope = 0f)
        {
            string reduceName = epilogueBias is null ? Kernels.GemvKernels.Reduce : Kernels.GemvKernels.ReduceEpilogue;
            if (M != 1 || beta != 0f || N < 4 || (N & 3) != 0 || K < 256
                || (epilogueBias is not null && (alpha != 1f || epilogueMode is not (0 or 1 or 6)))
                || !_kernelCache.TryGetValue(Kernels.GemvKernels.Partial, out var partialKernel)
                || !_kernelCache.TryGetValue(reduceName, out var reduceKernel))
                return false;

            // About 64K work items in flight: enough to cover the device's memory latency at any N.
            int columnGroups = N / 4;
            int splits = Math.Max(1, Math.Min(K / 64, (65536 + columnGroups - 1) / columnGroups));
            int kChunk = (K + splits - 1) / splits;
            splits = (K + kChunk - 1) / kChunk;
            using var partial = AllocateBuffer(checked(splits * N));

            uint arg = 0;
            partialKernel.SetArg(arg++, BufferHandle(A)); partialKernel.SetArg(arg++, BufferHandle(B));
            partialKernel.SetArg(arg++, BufferHandle(partial));
            partialKernel.SetArg(arg++, N); partialKernel.SetArg(arg++, K); partialKernel.SetArg(arg++, kChunk);
            partialKernel.Execute2D(RoundUpToMultiple(columnGroups, 64), splits, 64, 1);

            arg = 0;
            reduceKernel.SetArg(arg++, BufferHandle(partial)); reduceKernel.SetArg(arg++, BufferHandle(C));
            reduceKernel.SetArg(arg++, N); reduceKernel.SetArg(arg++, splits);
            if (epilogueBias is null)
            {
                reduceKernel.SetArg(arg, alpha);
            }
            else
            {
                reduceKernel.SetArg(arg++, BufferHandle(epilogueBias));
                reduceKernel.SetArg(arg++, epilogueMode);
                reduceKernel.SetArg(arg, epilogueSlope);
            }
            reduceKernel.Execute1D(RoundUpToMultiple(N, 64), 64);
            return true;
        }

        // C[b] = alpha * A[b] * B[b] + beta * C[b] for each b, over row-major batches laid end to end (A[b] at b*M*K, B[b] at
        // b*K*N, C[b] at b*M*N), as one CLBlast strided-batched SGEMM.
        // strideA: elements between consecutive A matrices, M * K when negative; 0 shares one A across the batch.
        private bool TryExecuteClBlastBatchedGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, int batchCount,
            float alpha, float beta, long strideA = -1)
        {
            if (_context == null || !ClBlastNative.IsAvailable || K <= 0 || beta != 0f)
                return false;

            EnsureNativeClBlastTuned();

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            IntPtr queue = _context.CommandQueue;
            var memories = DirectOpenClSubmission.GetDirectSubmissionMemories(bufferA, bufferB, bufferC);
            var status = ClBlastNative.StatusCode.Success;
            int launched = 0;
            try
            {
                lock (DirectOpenClSubmission.Gate)
                {
                    using var waits = DirectOpenClSubmission.PrepareLocked(queue, memories);
                    waits.EnqueueBridgeMarker(queue);
                    // One strided-batched launch: the per-item launches it replaced cost more than the arithmetic on the
                    // late, small-tile Winograd GEMMs (36 launches of a 512 x 49 x 512 product).
                    try
                    {
                        status = ClBlastNative.SgemmStridedBatched(
                            ClBlastNative.Layout.RowMajor,
                            ClBlastNative.Transpose.No,
                            ClBlastNative.Transpose.No,
                            (UIntPtr)M, (UIntPtr)N, (UIntPtr)K,
                            alpha,
                            bufferA.Handle, UIntPtr.Zero, (UIntPtr)K, (UIntPtr)(strideA < 0 ? (long)M * K : strideA),
                            bufferB.Handle, UIntPtr.Zero, (UIntPtr)N, (UIntPtr)((long)K * N),
                            beta,
                            bufferC.Handle, UIntPtr.Zero, (UIntPtr)N, (UIntPtr)((long)M * N),
                            (UIntPtr)batchCount,
                            ref queue,
                            IntPtr.Zero);
                    }
                    catch (EntryPointNotFoundException)
                    {
                        // A CLBlast build without the strided-batched entry point: the tiled kernel runs instead.
                        return false;
                    }
                    if (status == ClBlastNative.StatusCode.Success) launched = batchCount;
                    if (launched > 0)
                        DirectOpenClSubmission.CommitLocked(queue, memories);
                }
            }
            finally
            {
                DirectOpenClSubmission.ReleaseDirectSubmissionMemories(memories);
            }

            if (status == ClBlastNative.StatusCode.Success)
                return true;
            if (EnableTuningDiagnostics)
                WriteDiag($"CLBlast strided-batched SGEMM failed with status: {status}");
            // beta is 0 here, so the caller's fallback rewriting every slice is correct whatever was launched.
            return false;
        }

        private bool TryExecuteClBlastLibraryGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha, float beta)
        {
            return TryExecuteClBlastLibraryGemm(ClBlastNative.Transpose.No, ClBlastNative.Transpose.No, A, K, B, N, C, M, N, K, alpha, beta);
        }

        /// <summary>Row-major C[M,N] = alpha · op(A) · op(B) + beta · C through the CLBlast library.</summary>
        private bool TryExecuteClBlastLibraryGemm(
            ClBlastNative.Transpose transA, ClBlastNative.Transpose transB, IGpuBuffer A, int lda, IGpuBuffer B, int ldb,
            IGpuBuffer C, int M, int N, int K, float alpha, float beta)
        {
            if (_context == null || !ClBlastNative.IsAvailable)
                return false;

            EnsureNativeClBlastTuned();

            var bufferA = ((DirectOpenClGpuBuffer)A).Buffer;
            var bufferB = ((DirectOpenClGpuBuffer)B).Buffer;
            var bufferC = ((DirectOpenClGpuBuffer)C).Buffer;

            IntPtr queue = _context.CommandQueue;
            var memories = DirectOpenClSubmission.GetDirectSubmissionMemories(bufferA, bufferB, bufferC);
            ClBlastNative.StatusCode status;
            try
            {
                lock (DirectOpenClSubmission.Gate)
                {
                    using var waits = DirectOpenClSubmission.PrepareLocked(queue, memories);
                    waits.EnqueueBridgeMarker(queue);
                    status = ClBlastNative.Sgemm(
                        ClBlastNative.Layout.RowMajor,
                        transA,
                        transB,
                        (UIntPtr)M, (UIntPtr)N, (UIntPtr)K,
                        alpha,
                        bufferA.Handle, UIntPtr.Zero, (UIntPtr)lda,
                        bufferB.Handle, UIntPtr.Zero, (UIntPtr)ldb,
                        beta,
                        bufferC.Handle, UIntPtr.Zero, (UIntPtr)N,
                        ref queue,
                        IntPtr.Zero);
                    if (status == ClBlastNative.StatusCode.Success)
                        DirectOpenClSubmission.CommitLocked(queue, memories);
                }
            }
            finally
            {
                DirectOpenClSubmission.ReleaseDirectSubmissionMemories(memories);
            }

            if (status != ClBlastNative.StatusCode.Success)
            {
                if (EnableTuningDiagnostics)
                {
                    WriteDiag($"CLBlast SGEMM failed with status: {status}");
                }
                return false;
            }

            return true;
        }

        public double GemmWithClBlast(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var sw = Stopwatch.StartNew();
            bool ok = TryExecuteClBlastLibraryGemm(A, B, C, M, N, K, alpha, beta);
            OpenClNativeBindings.Finish(_context.CommandQueue);
            sw.Stop();

            if (!ok)
                return -1.0;

            return sw.Elapsed.TotalMilliseconds;
        }

        /// <summary>
        /// Checks if the CLBlast library is available for use.
        /// </summary>
        public static bool IsClBlastAvailable => ClBlastNative.IsAvailable;

        #endregion

        #region Enhanced Diagnostics and Roofline Analysis

        /// <summary>
        /// Environment variable to enable deep profiling: AIDOTNET_GEMM_PROFILE=1
        /// This enables detailed roofline model analysis and bottleneck detection.
        /// </summary>

        /// <summary>
        /// Environment variable to set theoretical peak GFLOPS: AIDOTNET_GPU_PEAK_GFLOPS=5196
        /// If not set, estimates based on compute units and assumed clock speed.
        /// </summary>

        /// <summary>
        /// Environment variable to set memory bandwidth in GB/s: AIDOTNET_GPU_BANDWIDTH_GBS=224
        /// If not set, uses a conservative estimate of 200 GB/s.
        /// </summary>

        /// <summary>
        /// Roofline model analysis result containing bottleneck information.
        /// </summary>
        public sealed class RooflineAnalysis
        {
            /// <summary>Matrix dimensions (M x N x K).</summary>
            public int M { get; init; }
            public int N { get; init; }
            public int K { get; init; }

            /// <summary>Achieved performance in GFLOPS.</summary>
            public double AchievedGflops { get; init; }

            /// <summary>Theoretical peak performance in GFLOPS.</summary>
            public double PeakGflops { get; init; }

            /// <summary>Memory bandwidth in GB/s.</summary>
            public double MemoryBandwidthGBs { get; init; }

            /// <summary>Arithmetic intensity (FLOPs per byte).</summary>
            public double ArithmeticIntensity { get; init; }

            /// <summary>Ridge point (AI where memory and compute roofs meet).</summary>
            public double RidgePoint { get; init; }

            /// <summary>Maximum attainable performance based on roofline model.</summary>
            public double RooflineLimit { get; init; }

            /// <summary>Efficiency as percentage of roofline limit.</summary>
            public double RooflineEfficiency { get; init; }

            /// <summary>Efficiency as percentage of theoretical peak.</summary>
            public double PeakEfficiency { get; init; }

            /// <summary>Whether the operation is memory-bound (AI < ridge point).</summary>
            public bool IsMemoryBound { get; init; }

            /// <summary>Estimated memory bytes transferred.</summary>
            public long MemoryBytesTransferred { get; init; }

            /// <summary>Effective memory bandwidth achieved (GB/s).</summary>
            public double AchievedBandwidthGBs { get; init; }

            /// <summary>Total FLOPs performed (2*M*N*K for GEMM).</summary>
            public long TotalFlops { get; init; }

            /// <summary>Execution time in milliseconds.</summary>
            public double TimeMs { get; init; }

            /// <summary>Primary bottleneck identified.</summary>
            public string Bottleneck { get; init; } = string.Empty;

            /// <summary>Recommendations for improvement.</summary>
            public List<string> Recommendations { get; init; } = new();

            public override string ToString()
            {
                var sb = new System.Text.StringBuilder();
                sb.AppendLine($"=== GEMM Roofline Analysis ({M}x{N}x{K}) ===");
                sb.AppendLine($"Achieved:    {AchievedGflops:F2} GFLOPS ({PeakEfficiency:F1}% of peak, {RooflineEfficiency:F1}% of roofline)");
                sb.AppendLine($"Peak:        {PeakGflops:F0} GFLOPS");
                sb.AppendLine($"Roofline:    {RooflineLimit:F2} GFLOPS (at AI={ArithmeticIntensity:F2})");
                sb.AppendLine($"Ridge Point: {RidgePoint:F2} FLOPs/byte");
                sb.AppendLine($"Bound:       {(IsMemoryBound ? "MEMORY" : "COMPUTE")}");
                sb.AppendLine($"Bandwidth:   {AchievedBandwidthGBs:F2} GB/s (of {MemoryBandwidthGBs:F0} GB/s peak)");
                sb.AppendLine($"Time:        {TimeMs:F3} ms");
                sb.AppendLine($"Bottleneck:  {Bottleneck}");
                if (Recommendations.Count > 0)
                {
                    sb.AppendLine("Recommendations:");
                    foreach (var rec in Recommendations)
                        sb.AppendLine($"  - {rec}");
                }
                return sb.ToString();
            }
        }

        /// <summary>
        /// Performs GEMM with comprehensive profiling and returns roofline analysis.
        /// Enable with AIDOTNET_GEMM_PROFILE=1 for automatic analysis output.
        /// </summary>
        public RooflineAnalysis ProfileGemm(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int M, int N, int K, float alpha = 1.0f, float beta = 0.0f, int warmupRuns = 2, int benchmarkRuns = 5)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            // Get GPU specs from environment or estimate
            double peakGflops = GpuGemmOptions.PeakGflops ?? 0;
            if (peakGflops <= 0)
            {
                // Use architecture-specific clock speed for accurate peak GFLOPS
                var arch = Profiling.GpuArchitectureSpec.DetectFromDeviceName(DeviceName);
                peakGflops = arch.CalculatePeakGflops(ComputeUnits);
            }

            double bandwidthGBs = GpuGemmOptions.BandwidthGBs ?? 0;
            if (bandwidthGBs <= 0)
            {
                // Conservative estimate for GDDR6
                bandwidthGBs = 200.0;
            }

            // Warmup runs
            for (int i = 0; i < warmupRuns; i++)
            {
                Gemm(A, B, C, M, N, K, alpha, beta);
                Synchronize();
            }

            // Benchmark runs
            var sw = Stopwatch.StartNew();
            for (int i = 0; i < benchmarkRuns; i++)
            {
                Gemm(A, B, C, M, N, K, alpha, beta);
                Synchronize();
            }
            sw.Stop();

            double avgTimeMs = sw.Elapsed.TotalMilliseconds / benchmarkRuns;
            long totalFlops = 2L * M * N * K;
            double achievedGflops = totalFlops / (avgTimeMs * 1e6);

            // Memory bytes: A(M*K) + B(K*N) + C(M*N read + write)
            // For beta=0: A + B + C_write = M*K + K*N + M*N floats
            // For beta!=0: A + B + C_read + C_write = M*K + K*N + 2*M*N floats
            long memBytes = ((long)M * K + (long)K * N + (beta == 0 ? (long)M * N : 2L * M * N)) * sizeof(float);
            double achievedBandwidthGBs = memBytes / (avgTimeMs * 1e6);

            // Arithmetic intensity (FLOPs per byte)
            double ai = (double)totalFlops / memBytes;

            // Ridge point: where memory and compute roofs meet
            double ridgePoint = peakGflops / bandwidthGBs;

            // Roofline limit
            double rooflineLimit = Math.Min(peakGflops, ai * bandwidthGBs);
            bool isMemoryBound = ai < ridgePoint;

            // Efficiency
            double rooflineEfficiency = 100.0 * achievedGflops / rooflineLimit;
            double peakEfficiency = 100.0 * achievedGflops / peakGflops;

            // Bottleneck analysis
            var recommendations = new List<string>();
            string bottleneck;

            if (rooflineEfficiency >= 90)
            {
                bottleneck = "Near-optimal - approaching roofline";
            }
            else if (isMemoryBound)
            {
                bottleneck = $"MEMORY BANDWIDTH (AI={ai:F2} < ridge={ridgePoint:F2})";
                if (M * N < 256 * 256)
                    recommendations.Add("Use batched GEMM to amortize memory transfer overhead");
                if (achievedBandwidthGBs < bandwidthGBs * 0.7)
                    recommendations.Add("Check memory access patterns - may have uncoalesced accesses");
                recommendations.Add("Consider fusing with subsequent operations to reduce memory traffic");
            }
            else
            {
                bottleneck = "COMPUTE (AI > ridge point, should be compute-bound)";
                if (rooflineEfficiency < 50)
                {
                    recommendations.Add("Check occupancy - may need smaller tile sizes for better wave scheduling");
                    recommendations.Add("Verify LDS bank conflicts with AMD rocprof-compute");
                    recommendations.Add("Check register spilling - may need fewer registers per thread");
                }
                if (rooflineEfficiency < 70)
                {
                    recommendations.Add("Try larger thread tiles (16x8 or 8x16) for more ILP");
                    recommendations.Add("Enable Wave32 mode if on RDNA architecture");
                    recommendations.Add("Check loop unrolling factor - may need more aggressive unrolling");
                }
                if (peakEfficiency < 50)
                    recommendations.Add("Check for instruction mix - may have too many non-FMA instructions");
            }

            // Additional checks
            if (M < 128 || N < 128)
                recommendations.Add($"Small matrix ({M}x{N}) - consider XgemmDirect kernel for reduced overhead");
            if (K < 64)
                recommendations.Add($"Small K dimension ({K}) - reduction overhead may dominate");
            if ((long)M * N * K < 1000000)
                recommendations.Add("Matrix too small to saturate GPU - batch multiple operations");

            var result = new RooflineAnalysis
            {
                M = M,
                N = N,
                K = K,
                AchievedGflops = achievedGflops,
                PeakGflops = peakGflops,
                MemoryBandwidthGBs = bandwidthGBs,
                ArithmeticIntensity = ai,
                RidgePoint = ridgePoint,
                RooflineLimit = rooflineLimit,
                RooflineEfficiency = rooflineEfficiency,
                PeakEfficiency = peakEfficiency,
                IsMemoryBound = isMemoryBound,
                MemoryBytesTransferred = memBytes,
                AchievedBandwidthGBs = achievedBandwidthGBs,
                TotalFlops = totalFlops,
                TimeMs = avgTimeMs,
                Bottleneck = bottleneck,
                Recommendations = recommendations
            };

            // Auto-print if profiling is enabled
            if (GpuGemmOptions.GemmProfile)
            {
                WriteDiag(result.ToString());
            }

            return result;
        }

        /// <summary>
        /// Compares our GEMM implementation against CLBlast and returns detailed analysis.
        /// </summary>
        public string CompareWithClBlast(int M, int N, int K, int warmupRuns = 3, int benchmarkRuns = 10)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var sb = new System.Text.StringBuilder();
            sb.AppendLine($"=== GEMM Comparison: Our Implementation vs CLBlast ({M}x{N}x{K}) ===");

            // Allocate test matrices
            var random = new Random(42);
            var dataA = new float[M * K];
            var dataB = new float[K * N];
            for (int i = 0; i < dataA.Length; i++) dataA[i] = (float)(random.NextDouble() - 0.5);
            for (int i = 0; i < dataB.Length; i++) dataB[i] = (float)(random.NextDouble() - 0.5);

            var bufA = AllocateBuffer(dataA);
            var bufB = AllocateBuffer(dataB);
            var bufC_ours = AllocateBuffer(M * N);
            var bufC_clblast = AllocateBuffer(M * N);

            try
            {
                long flops = 2L * M * N * K;

                // Benchmark our implementation
                for (int i = 0; i < warmupRuns; i++)
                {
                    Gemm(bufA, bufB, bufC_ours, M, N, K, 1.0f, 0.0f);
                    Synchronize();
                }

                var sw = Stopwatch.StartNew();
                for (int i = 0; i < benchmarkRuns; i++)
                {
                    Gemm(bufA, bufB, bufC_ours, M, N, K, 1.0f, 0.0f);
                    Synchronize();
                }
                sw.Stop();
                double ourTimeMs = sw.Elapsed.TotalMilliseconds / benchmarkRuns;
                double ourGflops = flops / (ourTimeMs * 1e6);

                sb.AppendLine($"Our Implementation: {ourGflops:F2} GFLOPS ({ourTimeMs:F3} ms)");

                // Benchmark CLBlast if available
                if (IsClBlastAvailable)
                {
                    for (int i = 0; i < warmupRuns; i++)
                    {
                        GemmWithClBlast(bufA, bufB, bufC_clblast, M, N, K, 1.0f, 0.0f);
                    }

                    double totalClBlastTime = 0;
                    for (int i = 0; i < benchmarkRuns; i++)
                    {
                        totalClBlastTime += GemmWithClBlast(bufA, bufB, bufC_clblast, M, N, K, 1.0f, 0.0f);
                    }
                    double clblastTimeMs = totalClBlastTime / benchmarkRuns;
                    double clblastGflops = flops / (clblastTimeMs * 1e6);

                    sb.AppendLine($"CLBlast:            {clblastGflops:F2} GFLOPS ({clblastTimeMs:F3} ms)");

                    double speedup = ourGflops / clblastGflops;
                    sb.AppendLine($"Speedup:            {speedup:F2}x ({(speedup > 1 ? "FASTER" : "SLOWER")} than CLBlast)");

                    // Verify correctness
                    var resultOurs = ((DirectOpenClGpuBuffer)bufC_ours).Download();
                    var resultClBlast = ((DirectOpenClGpuBuffer)bufC_clblast).Download();
                    double maxDiff = 0;
                    for (int i = 0; i < resultOurs.Length; i++)
                    {
                        maxDiff = Math.Max(maxDiff, Math.Abs(resultOurs[i] - resultClBlast[i]));
                    }
                    sb.AppendLine($"Max Diff:           {maxDiff:E3} (should be < 1e-4)");
                }
                else
                {
                    sb.AppendLine("CLBlast: NOT AVAILABLE");
                }

                return sb.ToString();
            }
            finally
            {
                bufA.Dispose();
                bufB.Dispose();
                bufC_ours.Dispose();
                bufC_clblast.Dispose();
            }
        }

        /// <summary>
        /// Prints a summary of available diagnostic environment variables.
        /// </summary>
        public static void PrintDiagnosticHelp()
        {
            if (DiagnosticOutput) Console.WriteLine(@"
=== AiDotNet GPU Diagnostic Environment Variables ===

TIMING & TRACING:
  AIDOTNET_GEMM_TIMING=1      Show timing breakdown for each GEMM operation
  AIDOTNET_GEMM_TRACE=1       Trace kernel path selection (DIRECT vs INDIRECT)
  AIDOTNET_GEMM_PROFILE=1     Enable roofline model analysis output

TUNING:
  AIDOTNET_GPU_TUNE=1         Enable offline auto-tuning (Bayesian search)
  AIDOTNET_GPU_TUNE=exhaustive Full exhaustive search (slow but thorough)
  AIDOTNET_GPU_TUNE_TRIALS=N  Number of tuning trials (default: 500)
  AIDOTNET_GPU_TUNE_DIAG=1    Verbose tuning diagnostics
  AIDOTNET_GPU_TUNE_LOG=path  Log tuning output to file
  AIDOTNET_GPU_TUNE_CSV=path  Log trial results to CSV

GPU SPECS (for accurate roofline analysis):
  AIDOTNET_GPU_PEAK_GFLOPS=N  Theoretical peak FP32 GFLOPS (e.g., 5196 for RX 5500 XT)
  AIDOTNET_GPU_BANDWIDTH_GBS=N Memory bandwidth in GB/s (e.g., 224 for RX 5500 XT)

DEBUG:
  AIDOTNET_FORCE_DIRECT=1     Force XgemmDirect path (skip indirect path)

KERNEL VARIANTS (A/B testing):
  AIDOTNET_GEMM_VARIANT=ClBlastBaseline Original CLBlast baseline
  AIDOTNET_GEMM_VARIANT=XorSwizzle      XOR LDS swizzling
  AIDOTNET_GEMM_VARIANT=RdnaOptimized   RDNA optimized source
");
        }

        /// <summary>
        /// A/B tests different kernel optimization variants and returns comparative results.
        /// Tests: Original CLBlast vs XOR Swizzle vs RDNA1 Optimized
        /// </summary>
        public string ABTestKernelVariants(int M, int N, int K, int warmupRuns = 3, int benchmarkRuns = 10)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var sb = new System.Text.StringBuilder();
            sb.AppendLine($"=== A/B Testing Kernel Variants ({M}x{N}x{K}) ===");
            sb.AppendLine($"Device: {DeviceName} ({DeviceVendor})");
            sb.AppendLine($"Warmup: {warmupRuns} runs, Benchmark: {benchmarkRuns} runs");
            sb.AppendLine();

            // Allocate test matrices
            var random = new Random(42);
            var dataA = new float[M * K];
            var dataB = new float[K * N];
            for (int i = 0; i < dataA.Length; i++) dataA[i] = (float)(random.NextDouble() - 0.5);
            for (int i = 0; i < dataB.Length; i++) dataB[i] = (float)(random.NextDouble() - 0.5);

            var bufA = AllocateBuffer(dataA);
            var bufB = AllocateBuffer(dataB);
            var bufC = AllocateBuffer(M * N);

            try
            {
                long flops = 2L * M * N * K;
                var results = new List<(DynamicGemmKernelVariant Variant, string Name, double Gflops, double TimeMs)>();
                float[]? referenceResult = null;

                // Test each kernel variant
                foreach (DynamicGemmKernelVariant variant in new[]
                         {
                             DynamicGemmKernelVariant.ClBlastBaseline,
                             DynamicGemmKernelVariant.XorSwizzle,
                             DynamicGemmKernelVariant.RdnaOptimized
                         })
                {
                    string variantName = variant switch
                    {
                        DynamicGemmKernelVariant.ClBlastBaseline => "CLBlast Baseline",
                        DynamicGemmKernelVariant.XorSwizzle => "XOR Swizzle",
                        DynamicGemmKernelVariant.RdnaOptimized => "RDNA Optimized",
                        _ => throw new ArgumentOutOfRangeException(nameof(variant))
                    };

                    // Set kernel variant
                    DynamicGemmKernelVariant originalVariant = DynamicGemmKernel.KernelVariant;
                    bool originalDiag = DynamicGemmKernel.EnableDiagnostics;
                    DynamicGemmKernel.KernelVariant = variant;
                    DynamicGemmKernel.EnableDiagnostics = true; // Enable for debugging

                    // Clear kernel cache to force recompilation with new variant
                    _dynamicGemm?.ClearCache();

                    try
                    {
                        // Zero output buffer
                        ((DirectOpenClGpuBuffer)bufC).Buffer.CopyFromHost(new float[M * N]);

                        // Warmup
                        for (int i = 0; i < warmupRuns; i++)
                        {
                            Gemm(bufA, bufB, bufC, M, N, K, 1.0f, 0.0f);
                            Synchronize();
                        }

                        // Benchmark
                        var sw = Stopwatch.StartNew();
                        for (int i = 0; i < benchmarkRuns; i++)
                        {
                            Gemm(bufA, bufB, bufC, M, N, K, 1.0f, 0.0f);
                            Synchronize();
                        }
                        sw.Stop();

                        double timeMs = sw.Elapsed.TotalMilliseconds / benchmarkRuns;
                        double gflops = flops / (timeMs * 1e6);
                        results.Add((variant, variantName, gflops, timeMs));

                        // Store reference result for verification
                        if (variant == DynamicGemmKernelVariant.ClBlastBaseline)
                        {
                            referenceResult = ((DirectOpenClGpuBuffer)bufC).Download();
                        }
                        else if (referenceResult != null)
                        {
                            // Verify correctness against baseline
                            var currentResult = ((DirectOpenClGpuBuffer)bufC).Download();
                            double maxDiff = 0;
                            for (int i = 0; i < currentResult.Length; i++)
                            {
                                maxDiff = Math.Max(maxDiff, Math.Abs(currentResult[i] - referenceResult[i]));
                            }
                            sb.AppendLine($"{variantName}: {gflops:F2} GFLOPS ({timeMs:F3} ms) [MaxDiff: {maxDiff:E2}]");
                            continue;
                        }

                        sb.AppendLine($"{variantName}: {gflops:F2} GFLOPS ({timeMs:F3} ms)");
                    }
                    catch (Exception ex)
                    {
                        sb.AppendLine($"{variantName}: FAILED - {ex.Message}");
                    }
                    finally
                    {
                        DynamicGemmKernel.KernelVariant = originalVariant;
                        DynamicGemmKernel.EnableDiagnostics = originalDiag;
                    }
                }

                // Summary
                if (results.Count > 1)
                {
                    sb.AppendLine();
                    sb.AppendLine("=== Summary ===");
                    var baseline = results[0];
                    foreach (var result in results)
                    {
                        double speedup = result.Gflops / baseline.Gflops;
                        string status = speedup > 1.01 ? "FASTER" : speedup < 0.99 ? "SLOWER" : "SAME";
                        sb.AppendLine($"{result.Name}: {result.Gflops:F2} GFLOPS ({speedup:F2}x vs baseline) [{status}]");
                    }

                    var best = results.OrderByDescending(r => r.Gflops).First();
                    sb.AppendLine();
                    sb.AppendLine($"** WINNER: {best.Name} at {best.Gflops:F2} GFLOPS **");

                    // Recommendation
                    sb.AppendLine();
                    sb.AppendLine("To use the best variant, set environment variable:");
                    sb.AppendLine($"  AIDOTNET_GEMM_VARIANT={best.Variant}");
                }

                return sb.ToString();
            }
            finally
            {
                bufA.Dispose();
                bufB.Dispose();
                bufC.Dispose();
            }
        }

        /// <summary>
        /// Comprehensive multi-size A/B testing with profiling and bottleneck analysis.
        /// Tests all kernel variants across multiple matrix sizes to identify optimal configuration per size.
        /// </summary>
        /// <param name="sizes">Matrix sizes to test (M=N=K). Default: common sizes from 128 to 4096.</param>
        /// <param name="warmupRuns">Warmup runs per test.</param>
        /// <param name="benchmarkRuns">Benchmark runs per test.</param>
        /// <returns>Comprehensive analysis report.</returns>
        public string ComprehensiveAbTest(int[]? sizes = null, int warmupRuns = 2, int benchmarkRuns = 5)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            sizes ??= new[] { 128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096 };

            var sb = new System.Text.StringBuilder();
            sb.AppendLine("=".PadRight(100, '='));
            sb.AppendLine("COMPREHENSIVE GEMM A/B TESTING - ALL SIZES & VARIANTS");
            sb.AppendLine("=".PadRight(100, '='));
            sb.AppendLine($"Device: {DeviceName} ({DeviceVendor})");
            sb.AppendLine($"Compute Units: {ComputeUnits}");
            sb.AppendLine($"Sizes: {string.Join(", ", sizes)}");
            sb.AppendLine($"Warmup: {warmupRuns}, Benchmark: {benchmarkRuns}");
            sb.AppendLine();

            // Detect architecture and estimate peak using architecture-specific clock speed
            var arch = Profiling.GpuArchitectureSpec.DetectFromDeviceName(DeviceName);
            double estimatedPeakGflops = arch.CalculatePeakGflops(ComputeUnits);
            if (AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.PeakGflops is int peakVal)
                estimatedPeakGflops = peakVal;

            double estimatedBandwidth = 224.0; // Default for GDDR6
            if (AiDotNet.Tensors.Engines.DirectGpu.GpuBackendOptions.BandwidthGbs is int bwVal)
                estimatedBandwidth = bwVal;

            var roofline = new Profiling.RooflineAnalyzer(estimatedPeakGflops, estimatedBandwidth);
            sb.AppendLine($"Architecture: {arch.Name}");
            sb.AppendLine($"Estimated Peak: {estimatedPeakGflops:F0} GFLOPS, Bandwidth: {estimatedBandwidth:F0} GB/s");
            sb.AppendLine($"Ridge Point: {roofline.RidgePoint:F1} FLOPS/byte");
            sb.AppendLine();

            // Track results per size
            var allResults = new Dictionary<int, List<(string Variant, double Gflops, double TimeMs, bool Correct)>>();
            var winnerBySize = new Dictionary<int, (string Variant, double Gflops)>();

            // Test each size
            foreach (var size in sizes)
            {
                sb.AppendLine($"--- Size: {size}x{size}x{size} ---");

                int M = size, N = size, K = size;
                long flops = 2L * M * N * K;
                double ai = Profiling.RooflineAnalyzer.CalculateGemmArithmeticIntensity(M, N, K);
                double rooflineLimit = roofline.GetRooflineLimitGflops(ai);
                bool isMemoryBound = ai < roofline.RidgePoint;

                sb.AppendLine($"  AI: {ai:F1} FLOPS/byte, Roofline: {rooflineLimit:F0} GFLOPS, Bound: {(isMemoryBound ? "MEMORY" : "COMPUTE")}");

                // Allocate test matrices
                var random = new Random(42);
                var dataA = new float[M * K];
                var dataB = new float[K * N];
                for (int i = 0; i < dataA.Length; i++) dataA[i] = (float)(random.NextDouble() - 0.5);
                for (int i = 0; i < dataB.Length; i++) dataB[i] = (float)(random.NextDouble() - 0.5);

                var bufA = AllocateBuffer(dataA);
                var bufB = AllocateBuffer(dataB);
                var bufC = AllocateBuffer(M * N);

                try
                {
                    var sizeResults = new List<(string Variant, double Gflops, double TimeMs, bool Correct)>();
                    float[]? referenceResult = null;

                    // Test each kernel variant
                    foreach (DynamicGemmKernelVariant variant in new[]
                             {
                                 DynamicGemmKernelVariant.ClBlastBaseline,
                                 DynamicGemmKernelVariant.XorSwizzle,
                                 DynamicGemmKernelVariant.RdnaOptimized
                             })
                    {
                        string variantName = variant switch
                        {
                            DynamicGemmKernelVariant.ClBlastBaseline => "CLBlast",
                            DynamicGemmKernelVariant.XorSwizzle => "XOR Swizzle",
                            DynamicGemmKernelVariant.RdnaOptimized => "RDNA Opt",
                            _ => throw new ArgumentOutOfRangeException(nameof(variant))
                        };

                        DynamicGemmKernelVariant originalVariant = DynamicGemmKernel.KernelVariant;
                        DynamicGemmKernel.KernelVariant = variant;
                        _dynamicGemm?.ClearCache();

                        try
                        {
                            ((DirectOpenClGpuBuffer)bufC).Buffer.CopyFromHost(new float[M * N]);

                            // Warmup
                            for (int i = 0; i < warmupRuns; i++)
                            {
                                Gemm(bufA, bufB, bufC, M, N, K, 1.0f, 0.0f);
                                Synchronize();
                            }

                            // Benchmark
                            var sw = Stopwatch.StartNew();
                            for (int i = 0; i < benchmarkRuns; i++)
                            {
                                Gemm(bufA, bufB, bufC, M, N, K, 1.0f, 0.0f);
                                Synchronize();
                            }
                            sw.Stop();

                            double timeMs = sw.Elapsed.TotalMilliseconds / benchmarkRuns;
                            double gflops = flops / (timeMs * 1e6);
                            double efficiency = 100.0 * gflops / estimatedPeakGflops;

                            // Verify correctness
                            bool correct = true;
                            if (variant == DynamicGemmKernelVariant.ClBlastBaseline)
                            {
                                referenceResult = ((DirectOpenClGpuBuffer)bufC).Download();
                            }
                            else if (referenceResult != null)
                            {
                                var currentResult = ((DirectOpenClGpuBuffer)bufC).Download();
                                double maxDiff = 0;
                                for (int i = 0; i < Math.Min(currentResult.Length, referenceResult.Length); i++)
                                {
                                    maxDiff = Math.Max(maxDiff, Math.Abs(currentResult[i] - referenceResult[i]));
                                }
                                correct = maxDiff < 0.01f; // Allow small numerical differences
                            }

                            sizeResults.Add((variantName, gflops, timeMs, correct));
                            sb.AppendLine($"    {variantName,-12}: {gflops,7:F0} GFLOPS ({efficiency,5:F1}%) {timeMs,8:F3} ms {(correct ? "OK" : "WRONG!")}");
                        }
                        catch (Exception ex)
                        {
                            sb.AppendLine($"    {variantName,-12}: FAILED - {ex.Message}");
                            sizeResults.Add((variantName, 0, 0, false));
                        }
                        finally
                        {
                            DynamicGemmKernel.KernelVariant = originalVariant;
                        }
                    }

                    allResults[size] = sizeResults;

                    // Determine winner for this size
                    var validResults = sizeResults.Where(r => r.Correct && r.Gflops > 0).ToList();
                    if (validResults.Any())
                    {
                        var best = validResults.OrderByDescending(r => r.Gflops).First();
                        winnerBySize[size] = (best.Variant, best.Gflops);
                        sb.AppendLine($"    ** Winner: {best.Variant} ({best.Gflops:F0} GFLOPS) **");
                    }
                }
                finally
                {
                    bufA.Dispose();
                    bufB.Dispose();
                    bufC.Dispose();
                }
                sb.AppendLine();
            }

            // Summary table
            sb.AppendLine("=".PadRight(100, '='));
            sb.AppendLine("SUMMARY: BEST VARIANT PER SIZE");
            sb.AppendLine("=".PadRight(100, '='));
            sb.AppendLine();
            sb.AppendLine(string.Format("{0,-8} {1,-12} {2,10} {3,10} {4,10} {5,-15}",
                "Size", "Winner", "GFLOPS", "Eff%", "AI", "Bound"));
            sb.AppendLine("-".PadRight(70, '-'));

            foreach (var size in sizes)
            {
                if (winnerBySize.TryGetValue(size, out var winner))
                {
                    double ai = Profiling.RooflineAnalyzer.CalculateGemmArithmeticIntensity(size, size, size);
                    bool isMemBound = ai < roofline.RidgePoint;
                    double eff = 100.0 * winner.Gflops / estimatedPeakGflops;

                    sb.AppendLine(string.Format("{0,-8} {1,-12} {2,10:F0} {3,9:F1}% {4,10:F1} {5,-15}",
                        size, winner.Variant, winner.Gflops, eff, ai, isMemBound ? "MEMORY" : "COMPUTE"));
                }
            }

            // Analyze patterns
            sb.AppendLine();
            sb.AppendLine("=".PadRight(100, '='));
            sb.AppendLine("ANALYSIS & RECOMMENDATIONS");
            sb.AppendLine("=".PadRight(100, '='));

            // Group by winner
            var byWinner = winnerBySize.GroupBy(kv => kv.Value.Variant).ToDictionary(g => g.Key, g => g.Select(kv => kv.Key).ToList());
            foreach (var group in byWinner)
            {
                sb.AppendLine($"  {group.Key}: wins at sizes {string.Join(", ", group.Value)}");
            }

            // Size-specific recommendations
            sb.AppendLine();
            var smallSizes = winnerBySize.Where(kv => kv.Key <= 512).ToList();
            var mediumSizes = winnerBySize.Where(kv => kv.Key > 512 && kv.Key <= 1536).ToList();
            var largeSizes = winnerBySize.Where(kv => kv.Key > 1536).ToList();

            if (smallSizes.Any())
            {
                var avgEff = smallSizes.Average(kv => 100.0 * kv.Value.Gflops / estimatedPeakGflops);
                sb.AppendLine($"  Small (<=512): Avg efficiency {avgEff:F1}%");
                if (avgEff < 30)
                    sb.AppendLine($"    -> RECOMMENDATION: Consider CPU fallback or batching for sizes < 256");
            }

            if (mediumSizes.Any())
            {
                var avgEff = mediumSizes.Average(kv => 100.0 * kv.Value.Gflops / estimatedPeakGflops);
                sb.AppendLine($"  Medium (513-1536): Avg efficiency {avgEff:F1}%");
                if (avgEff < 50)
                    sb.AppendLine($"    -> RECOMMENDATION: Focus on LDS tiling and register blocking");
            }

            if (largeSizes.Any())
            {
                var avgEff = largeSizes.Average(kv => 100.0 * kv.Value.Gflops / estimatedPeakGflops);
                sb.AppendLine($"  Large (>1536): Avg efficiency {avgEff:F1}%");
                if (avgEff < 60)
                    sb.AppendLine($"    -> RECOMMENDATION: Optimize memory prefetching and double buffering");
            }

            sb.AppendLine();
            sb.AppendLine("=".PadRight(100, '='));

            return sb.ToString();
        }

        #endregion

        #region Convolution Operations

        public void Conv2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW)
        {
            // Registry dispatch (#1114): the established generic dispatch, the explicit tiled / direct kernels, or
            // im2col + GEMM, chosen per shape class.
            var args = new TunedConv2DArgs(input, kernel, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight,
                outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);
            if (batch > 0 && outHeight > 0 && outWidth > 0 && Conv2DForwardSlot.TryExecute(args.Shape(), args)) return;
            Conv2DGenericCore(input, kernel, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight, outWidth,
                kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);
        }

        /// <inheritdoc/>
        public bool TryConv2DBiasActivation(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer? bias, IGpuBuffer output,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW, FusedActivationType activation)
        {
            if (activation != FusedActivationType.None && activation != FusedActivationType.ReLU) return false;
            if (batch <= 0 || outHeight <= 0 || outWidth <= 0) return false;
            var args = new TunedConv2DArgs(input, kernel, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight,
                outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, bias, activation);
            if (!Conv2DForwardSlot.TryExecute(args.Shape(), args))
            {
                Conv2DGenericCore(input, kernel, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight,
                    outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);
                ConvEpiloguePasses(args);
            }
            return true;
        }

        private void Conv2DGenericCore(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW)
        {
            // Route: Winograd (3x3 stride-1 dilation-1) → Tiled (shared mem) → Direct fallback
            bool useWinograd = kernelH == 3 && kernelW == 3 && strideH == 1 && strideW == 1
                               && dilationH == 1 && dilationW == 1;
            bool useTiled = !useWinograd && kernelH <= 7 && kernelW <= 7;

            if (useWinograd && _kernelCache.ContainsKey("conv2d_winograd_f2x2_3x3"))
            {
                var k = _kernelCache["conv2d_winograd_f2x2_3x3"];
                uint arg = 0;
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)kernel).Buffer.Handle);
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                k.SetArg(arg++, batch);
                k.SetArg(arg++, inChannels);
                k.SetArg(arg++, inHeight);
                k.SetArg(arg++, inWidth);
                k.SetArg(arg++, outChannels);
                k.SetArg(arg++, outHeight);
                k.SetArg(arg++, outWidth);
                k.SetArg(arg++, padH);
                k.SetArg(arg++, padW);

                int numTilesX = (outWidth + 1) / 2;
                int numTilesY = (outHeight + 1) / 2;
                k.Execute3D(numTilesX, numTilesY, batch * outChannels, 8, 8, 1);
            }
            else if (useTiled)
            {
                const int TILE_OUT = 16;
                var k = _kernelCache["conv2d_tiled"];
                uint arg = 0;
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)kernel).Buffer.Handle);
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                k.SetArg(arg++, batch);
                k.SetArg(arg++, inChannels);
                k.SetArg(arg++, inHeight);
                k.SetArg(arg++, inWidth);
                k.SetArg(arg++, outChannels);
                k.SetArg(arg++, outHeight);
                k.SetArg(arg++, outWidth);
                k.SetArg(arg++, kernelH);
                k.SetArg(arg++, kernelW);
                k.SetArg(arg++, strideH);
                k.SetArg(arg++, strideW);
                k.SetArg(arg++, padH);
                k.SetArg(arg++, padW);
                k.SetArg(arg++, dilationH);
                k.SetArg(arg++, dilationW);

                // Shared memory for input tile: (TILE_OUT*stride + (kernelH-1)*dilation) * (TILE_OUT*stride + (kernelW-1)*dilation) * sizeof(float)
                int tileInH = TILE_OUT * strideH + (kernelH - 1) * dilationH;
                int tileInW = TILE_OUT * strideW + (kernelW - 1) * dilationW;
                int sharedMemSize = tileInH * tileInW * sizeof(float);
                k.SetLocalArg(arg++, sharedMemSize);
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)kernel).Buffer.Handle); // no bias: the epilogue flags are 0 (the filter stands in; see ConvEpilogueBias)
                k.SetArg(arg++, 0);

                int numTilesX = (outWidth + TILE_OUT - 1) / TILE_OUT;
                int numTilesY = (outHeight + TILE_OUT - 1) / TILE_OUT;
                k.Execute3D(numTilesX * TILE_OUT, numTilesY * TILE_OUT, batch * outChannels, TILE_OUT, TILE_OUT, 1);
            }
            else
            {
                // Fallback: direct conv2d with 3D grid
                var k = _kernelCache["conv2d_direct"];
                uint arg = 0;
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)kernel).Buffer.Handle);
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                k.SetArg(arg++, batch);
                k.SetArg(arg++, inChannels);
                k.SetArg(arg++, inHeight);
                k.SetArg(arg++, inWidth);
                k.SetArg(arg++, outChannels);
                k.SetArg(arg++, outHeight);
                k.SetArg(arg++, outWidth);
                k.SetArg(arg++, kernelH);
                k.SetArg(arg++, kernelW);
                k.SetArg(arg++, strideH);
                k.SetArg(arg++, strideW);
                k.SetArg(arg++, padH);
                k.SetArg(arg++, padW);
                k.SetArg(arg++, dilationH);
                k.SetArg(arg++, dilationW);
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)kernel).Buffer.Handle); // no bias: the epilogue flags are 0 (the filter stands in; see ConvEpilogueBias)
                k.SetArg(arg++, 0);

                k.ExecutePlanes(outWidth, outHeight, batch * outChannels);
            }
        }

        public void Conv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW)
        {
            // Registry dispatch (#1370): the direct kernel or Winograd F(2x2,3x3), chosen per shape class.
            var args = new TunedConv2DBackwardArgs(gradOutput, kernel, gradInput, false, batch, inChannels, inHeight, inWidth,
                outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);
            if (batch > 0 && outHeight > 0 && outWidth > 0 && Conv2DBackwardDataSlot.TryExecute(args.Shape(), args)) return;
            LaunchDxDirect(args);
        }

        public void Conv2DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW)
        {
            // Registry dispatch (#1370): the direct kernel or Winograd F(3x3,2x2), chosen per shape class.
            var args = new TunedConv2DBackwardArgs(input, gradOutput, gradKernel, true, batch, inChannels, inHeight, inWidth,
                outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);
            if (batch > 0 && outHeight > 0 && outWidth > 0 && Conv2DBackwardFilterSlot.TryExecute(args.Shape(), args)) return;
            LaunchDwDirect(args);
        }

        private static void BackwardConvArgs(DirectOpenClKernel k, in TunedConv2DBackwardArgs a)
        {
            uint arg = 0;
            k.SetArg(arg++, BufferHandle(a.First));
            k.SetArg(arg++, BufferHandle(a.Second));
            k.SetArg(arg++, BufferHandle(a.Output));
            k.SetArg(arg++, a.Batch);
            k.SetArg(arg++, a.InChannels);
            k.SetArg(arg++, a.InHeight);
            k.SetArg(arg++, a.InWidth);
            k.SetArg(arg++, a.OutChannels);
            k.SetArg(arg++, a.OutHeight);
            k.SetArg(arg++, a.OutWidth);
            k.SetArg(arg++, a.KernelH);
            k.SetArg(arg++, a.KernelW);
            k.SetArg(arg++, a.StrideH);
            k.SetArg(arg++, a.StrideW);
            k.SetArg(arg++, a.PadH);
            k.SetArg(arg++, a.PadW);
            k.SetArg(arg++, a.DilationH);
            k.SetArg(arg++, a.DilationW);
        }

        // The input gradient's direct kernel: one work item per input element, (inWidth, inHeight, batch * inChannels).
        private void LaunchDxDirect(in TunedConv2DBackwardArgs a)
        {
            var k = _kernelCache["conv2d_backward_input"];
            BackwardConvArgs(k, a);
            k.Execute3D(a.InWidth, a.InHeight, a.Batch * a.InChannels, 8, 8, 1);
        }

        // The weight gradient's direct kernel: one work item per weight, (kernelW, kernelH, outChannels * inChannels).
        private void LaunchDwDirect(in TunedConv2DBackwardArgs a)
        {
            var k = _kernelCache["conv2d_backward_weights"];
            BackwardConvArgs(k, a);
            k.Execute3D(a.KernelW, a.KernelH, a.OutChannels * a.InChannels, Math.Min(8, a.KernelW), Math.Min(8, a.KernelH), 1);
        }
        public void Conv1D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
            int batch, int inChannels, int inLength,
            int outChannels, int outLength, int kernelLength,
            int stride, int padding, int dilation)
        {
            Conv2D(input, kernel, output, batch, inChannels, 1, inLength,
                outChannels, 1, outLength, 1, kernelLength, 1, stride, 0, padding, 1, dilation);
        }

        public void Conv1DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
            int batch, int inChannels, int inLength,
            int outChannels, int outLength, int kernelLength,
            int stride, int padding, int dilation)
        {
            Conv2DBackwardInput(gradOutput, kernel, gradInput, batch, inChannels, 1, inLength,
                outChannels, 1, outLength, 1, kernelLength, 1, stride, 0, padding, 1, dilation);
        }

        public void Conv1DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
            int batch, int inChannels, int inLength,
            int outChannels, int outLength, int kernelLength,
            int stride, int padding, int dilation)
        {
            Conv2DBackwardKernel(input, gradOutput, gradKernel, batch, inChannels, 1, inLength,
                outChannels, 1, outLength, 1, kernelLength, 1, stride, 0, padding, 1, dilation);
        }

        public void Unfold(IGpuBuffer input, IGpuBuffer output,
            int batch, int channels, int height, int width,
            int kernelH, int kernelW, int strideH, int strideW, int padH, int padW)
        {
            var k = _kernelCache["im2col"];
            int outH = (height + 2 * padH - kernelH) / strideH + 1;
            int outW = (width + 2 * padW - kernelW) / strideW + 1;
            int totalPatches = batch * outH * outW;
            int dilationH = 1, dilationW = 1;
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch); k.SetArg(arg++, channels);
            k.SetArg(arg++, height); k.SetArg(arg++, width);
            k.SetArg(arg++, kernelH); k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH); k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH); k.SetArg(arg++, padW);
            k.SetArg(arg++, dilationH); k.SetArg(arg++, dilationW);
            k.SetArg(arg++, outH); k.SetArg(arg++, outW);
            k.Execute1D(totalPatches, Math.Min(256, (int)_maxWorkGroupSize));
        }

        public void Fold(IGpuBuffer input, IGpuBuffer output,
            int batch, int channels, int outputH, int outputW,
            int kernelH, int kernelW, int strideH, int strideW, int padH, int padW)
        {
            int totalSize = batch * channels * outputH * outputW;
            ZeroBuffer(output, totalSize);
            var k = _kernelCache["col2im"];
            int outH = (outputH + 2 * padH - kernelH) / strideH + 1;
            int outW = (outputW + 2 * padW - kernelW) / strideW + 1;
            int dilationH = 1, dilationW = 1;
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch); k.SetArg(arg++, channels);
            k.SetArg(arg++, outputH); k.SetArg(arg++, outputW);
            k.SetArg(arg++, kernelH); k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH); k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH); k.SetArg(arg++, padW);
            k.SetArg(arg++, dilationH); k.SetArg(arg++, dilationW);
            k.SetArg(arg++, outH); k.SetArg(arg++, outW);
            k.Execute1D(totalSize, Math.Min(256, (int)_maxWorkGroupSize));
        }

        public void Conv3D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
            int batch, int inChannels, int inDepth, int inHeight, int inWidth,
            int outChannels, int outDepth, int outHeight, int outWidth,
            int kernelD, int kernelH, int kernelW,
            int strideD, int strideH, int strideW,
            int padD, int padH, int padW,
            int dilationD, int dilationH, int dilationW)
        {
            var k = _kernelCache["conv3d_direct"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)kernel).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inDepth);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outDepth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelD);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideD);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padD);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            k.SetArg(arg++, dilationD);
            k.SetArg(arg++, dilationH);
            k.SetArg(arg++, dilationW);

            // Work distribution: (outWidth, outDepth * outHeight, batch * outChannels)
            int localX = 8, localY = 4, localZ = 1;
            k.Execute3D(outWidth, outDepth * outHeight, batch * outChannels, localX, localY, localZ);
        }

        public void DepthwiseConv2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
            int batch, int channels, int inHeight, int inWidth,
            int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW)
        {
            var k = _kernelCache["depthwise_conv2d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)kernel).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);

            k.ExecutePlanes(outWidth, outHeight, batch * channels);
        }

        public void ConvTranspose2D(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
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
                return;
            var k = _kernelCache["conv_transpose2d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)kernel).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            // The conv_transpose2d kernel declares outputPadH/outputPadW as the last two parameters. OpenCL
            // requires EVERY declared kernel argument to be bound before enqueue, so omitting these two raised
            // CL_INVALID_KERNEL_ARGS (-52) at launch and the engine silently fell back to the CPU reference.
            k.SetArg(arg++, outputPadH);
            k.SetArg(arg++, outputPadW);

            int localX = 8, localY = 8, localZ = 1;
            k.Execute3D(outWidth, outHeight, batch * outChannels, localX, localY, localZ);
        }

        public void ConvTranspose2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW,
            int outputPadH, int outputPadW)
        {
            int totalInput = batch * inChannels * inHeight * inWidth;

            var k = _kernelCache["conv_transpose2d_backward_input"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)kernel).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            k.SetArg(arg++, outputPadH);
            k.SetArg(arg++, outputPadW);
            k.SetArg(arg++, totalInput);

            int blockSize = 256;
            int numBlocks = (totalInput + blockSize - 1) / blockSize;
            k.Execute1D(numBlocks * blockSize, blockSize);
        }

        public void ConvTranspose2DBackwardKernel(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer gradKernel,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW,
            int outputPadH, int outputPadW)
        {
            int totalKernel = inChannels * outChannels * kernelH * kernelW;

            // Zero the gradient buffer first (kernel uses atomic add to accumulate)
            Fill(gradKernel, 0.0f, totalKernel);

            var k = _kernelCache["conv_transpose2d_backward_weights"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradKernel).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            k.SetArg(arg++, outputPadH);
            k.SetArg(arg++, outputPadW);
            k.SetArg(arg++, totalKernel);

            int blockSize = 256;
            int numBlocks = (totalKernel + blockSize - 1) / blockSize;
            k.Execute1D(numBlocks * blockSize, blockSize);
        }

        public void LocallyConnectedConv2D(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer? bias, IGpuBuffer output,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW, int strideH, int strideW)
        {
            var k = _kernelCache["locally_connected_conv2d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            k.SetArg(arg++, bias != null ? ((DirectOpenClGpuBuffer)bias).Buffer.Handle : IntPtr.Zero);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, bias != null ? 1 : 0);

            int localX = 8, localY = 8, localZ = 1;
            k.Execute3D(outWidth, outHeight, batch * outChannels, localX, localY, localZ);
        }

        public void LocallyConnectedConv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer weights, IGpuBuffer gradInput,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW, int strideH, int strideW)
        {
            var k = _kernelCache["locally_connected_conv2d_backward_input"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);

            int totalInputSize = batch * inChannels * inHeight * inWidth;
            int localSize = 256;
            int globalSize = ((totalInputSize + localSize - 1) / localSize) * localSize;
            k.Execute1D(globalSize, localSize);
        }

        // Parameter order MUST match IDirectGpuBackend (gradOutput, input, gradWeights): the engine
        // calls this via the interface positionally, so a swapped (input, gradOutput) signature here
        // silently fed gradOutput into the kernel's `input` slot and vice versa (C# binds interface
        // impls by parameter type, not name — both are IGpuBuffer). The kernel reads gradOutput by
        // [b,oc,oh,ow] and input by [b,ic,ih,iw]; swapping the buffers reads each at the other's
        // index/shape, so the weight gradient was wrong (GpuConvKernelCoverageTests).
        public void LocallyConnectedConv2DBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW, int strideH, int strideW)
        {
            var k = _kernelCache["locally_connected_conv2d_backward_weights"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradWeights).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);

            int totalWeights = outHeight * outWidth * outChannels * inChannels * kernelH * kernelW;
            int localSize = 256;
            int globalSize = ((totalWeights + localSize - 1) / localSize) * localSize;
            k.Execute1D(globalSize, localSize);
        }

        public void LocallyConnectedConv2DBackwardBias(IGpuBuffer gradOutput, IGpuBuffer gradBias,
            int batch, int outChannels, int outHeight, int outWidth)
        {
            var k = _kernelCache["locally_connected_conv2d_backward_bias"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradBias).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);

            int localSize = Math.Min(256, outChannels);
            int globalSize = ((outChannels + localSize - 1) / localSize) * localSize;
            k.Execute1D(globalSize, localSize);
        }

        public void DeformableConv2D(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer output,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW, int groups, int deformGroups)
        {
            var k = _kernelCache["deformable_conv2d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)offsets).Buffer.Handle);
            k.SetArg(arg++, mask != null ? ((DirectOpenClGpuBuffer)mask).Buffer.Handle : IntPtr.Zero);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            k.SetArg(arg++, dilationH);
            k.SetArg(arg++, dilationW);
            k.SetArg(arg++, groups);
            k.SetArg(arg++, deformGroups);
            k.SetArg(arg++, mask != null ? 1 : 0);

            int localX = 8, localY = 8, localZ = 1;
            k.Execute3D(outWidth, outHeight, batch * outChannels, localX, localY, localZ);
        }

        public void DeformableConv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradInput,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW, int groups, int deformGroups)
        {
            var k = _kernelCache["deformable_conv2d_backward_input"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)offsets).Buffer.Handle);
            k.SetArg(arg++, mask != null ? ((DirectOpenClGpuBuffer)mask).Buffer.Handle : IntPtr.Zero);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            k.SetArg(arg++, dilationH);
            k.SetArg(arg++, dilationW);
            k.SetArg(arg++, groups);
            k.SetArg(arg++, deformGroups);
            k.SetArg(arg++, mask != null ? 1 : 0);

            int totalInputSize = batch * inChannels * inHeight * inWidth;
            int localSize = 256;
            int globalSize = ((totalInputSize + localSize - 1) / localSize) * localSize;
            k.Execute1D(globalSize, localSize);
        }

        // IDirectGpuBackend declares gradOutput first; this class's public method keeps its shipped parameter order, so
        // a positional caller of the concrete class still binds as before. Both bind the kernel's buffers by name.
        void IDirectGpuBackend.DeformableConv2DBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradWeights,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW, int groups, int deformGroups)
            => DeformableConv2DBackwardWeights(input, gradOutput, offsets, mask, gradWeights,
                batch, inChannels, inHeight, inWidth, outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, groups, deformGroups);

        public void DeformableConv2DBackwardWeights(IGpuBuffer input, IGpuBuffer gradOutput, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradWeights,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW, int groups, int deformGroups)
        {
            var k = _kernelCache["deformable_conv2d_backward_weights"];
            uint arg = 0;
            // Kernel signature is (gradOutput, input, offsets, mask, gradWeights). The C# parameter
            // order follows the engine call (input, gradOutput, ...), so binding by parameter position
            // swapped gradOutput/input — the kernel read input as gradOutput. Bind in kernel order.
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)offsets).Buffer.Handle);
            k.SetArg(arg++, mask != null ? ((DirectOpenClGpuBuffer)mask).Buffer.Handle : IntPtr.Zero);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradWeights).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            k.SetArg(arg++, dilationH);
            k.SetArg(arg++, dilationW);
            k.SetArg(arg++, groups);
            k.SetArg(arg++, deformGroups);
            k.SetArg(arg++, mask != null ? 1 : 0);

            int totalWeights = (outChannels / groups) * inChannels * kernelH * kernelW;
            int localSize = 256;
            int globalSize = ((totalWeights + localSize - 1) / localSize) * localSize;
            k.Execute1D(globalSize, localSize);
        }

        // IDirectGpuBackend declares gradOutput first; this class's public method keeps its shipped parameter order, so
        // a positional caller of the concrete class still binds as before. Both bind the kernel's buffers by name.
        void IDirectGpuBackend.DeformableConv2DBackwardOffset(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradOffset,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW, int groups, int deformGroups)
            => DeformableConv2DBackwardOffset(input, weights, gradOutput, offsets, mask, gradOffset,
                batch, inChannels, inHeight, inWidth, outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, groups, deformGroups);

        public void DeformableConv2DBackwardOffset(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradOutput, IGpuBuffer offsets, IGpuBuffer? mask, IGpuBuffer gradOffset,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW, int groups, int deformGroups)
        {
            var k = _kernelCache["deformable_conv2d_backward_offset"];
            uint arg = 0;
            // Kernel signature is (gradOutput, input, weights, offsets, mask, gradOffsets) — bind in
            // that order, not the C# parameter order (input, weights, gradOutput, ...).
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)offsets).Buffer.Handle);
            k.SetArg(arg++, mask != null ? ((DirectOpenClGpuBuffer)mask).Buffer.Handle : IntPtr.Zero);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOffset).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            k.SetArg(arg++, dilationH);
            k.SetArg(arg++, dilationW);
            k.SetArg(arg++, groups);
            k.SetArg(arg++, deformGroups);
            k.SetArg(arg++, mask != null ? 1 : 0);

            int totalOffsets = batch * deformGroups * 2 * kernelH * kernelW * outHeight * outWidth;
            int localSize = 256;
            int globalSize = ((totalOffsets + localSize - 1) / localSize) * localSize;
            k.Execute1D(globalSize, localSize);
        }

        // IDirectGpuBackend declares gradOutput first; this class's public method keeps its shipped parameter order, so
        // a positional caller of the concrete class still binds as before. Both bind the kernel's buffers by name.
        void IDirectGpuBackend.DeformableConv2DBackwardMask(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer offsets, IGpuBuffer gradMask,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW, int groups, int deformGroups)
            => DeformableConv2DBackwardMask(input, weights, gradOutput, offsets, gradMask,
                batch, inChannels, inHeight, inWidth, outChannels, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, groups, deformGroups);

        public void DeformableConv2DBackwardMask(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradOutput, IGpuBuffer offsets, IGpuBuffer gradMask,
            int batch, int inChannels, int inHeight, int inWidth,
            int outChannels, int outHeight, int outWidth,
            int kernelH, int kernelW, int strideH, int strideW, int padH, int padW,
            int dilationH, int dilationW, int groups, int deformGroups)
        {
            var k = _kernelCache["deformable_conv2d_backward_mask"];
            uint arg = 0;
            // Kernel signature is (gradOutput, input, weights, offsets, gradMask) — bind in that order,
            // not the C# parameter order (input, weights, gradOutput, ...).
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)offsets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradMask).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, inChannels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outChannels);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            k.SetArg(arg++, dilationH);
            k.SetArg(arg++, dilationW);
            k.SetArg(arg++, groups);
            k.SetArg(arg++, deformGroups);

            int totalMask = batch * deformGroups * kernelH * kernelW * outHeight * outWidth;
            int localSize = 256;
            int globalSize = ((totalMask + localSize - 1) / localSize) * localSize;
            k.Execute1D(globalSize, localSize);
        }

        #endregion

        #region Pooling Operations

        public void MaxPool2D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer? indices,
            int batch, int channels, int inHeight, int inWidth,
            int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW)
        {
            if (kernelH == 2 && kernelW == 2 && strideH == 2 && strideW == 2 && padH == 0 && padW == 0
                && inWidth % 4 == 0 && inHeight % 2 == 0 && outHeight == inHeight / 2 && outWidth == inWidth / 2
                && _kernelCache.TryGetValue("maxpool2d_2x2s2", out var pool2))
            {
                long pairs = (long)batch * channels * outHeight * (outWidth / 2);
                uint a2 = 0;
                pool2.SetArg(a2++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
                pool2.SetArg(a2++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                pool2.SetArg(a2++, indices != null ? ((DirectOpenClGpuBuffer)indices).Buffer.Handle : IntPtr.Zero);
                pool2.SetArg(a2++, batch * channels);
                pool2.SetArg(a2++, inHeight);
                pool2.SetArg(a2++, inWidth);
                pool2.SetArg(a2++, outHeight);
                pool2.SetArg(a2++, outWidth);
                pool2.SetArg(a2, indices != null ? 1 : 0);
                // No local memory and no reqd_work_group_size: any group the compiled kernel admits works.
                // Within the compiled kernel's group limit and the device's first-dimension limit.
                ulong[] itemLimits = _context?.MaxWorkItemSizes ?? Array.Empty<ulong>();
                ulong xLimit = itemLimits.Length > 0 && itemLimits[0] > 0 ? itemLimits[0] : 256UL;
                int local = (int)Math.Max(1UL, Math.Min(Math.Min(256UL, pool2.MaxWorkGroupSize), xLimit));
                pool2.Execute1D(RoundUpToMultiple(checked((int)pairs), local), local);
                return;
            }
            var k = _kernelCache["maxpool2d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, indices != null ? ((DirectOpenClGpuBuffer)indices).Buffer.Handle : IntPtr.Zero);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            k.SetArg(arg++, indices != null ? 1 : 0);

            k.ExecutePlanes(outWidth, outHeight, batch * channels);
        }

        public void MaxPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput,
            int batch, int channels, int inHeight, int inWidth,
            int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW)
        {
            if (!_kernelCache.TryGetValue("maxpool2d_backward", out var k))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: maxpool2d_backward");
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);

            k.ExecutePlanes(outWidth, outHeight, batch * channels);
        }

        public void AvgPool2D(IGpuBuffer input, IGpuBuffer output,
            int batch, int channels, int inHeight, int inWidth,
            int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW,
            bool countIncludePad)
        {
            if (kernelH == 2 && kernelW == 2 && strideH == 2 && strideW == 2 && padH == 0 && padW == 0
                && inWidth % 4 == 0 && inHeight % 2 == 0 && outHeight == inHeight / 2 && outWidth == inWidth / 2
                && _kernelCache.TryGetValue("avgpool2d_2x2s2", out var pool2))
            {
                long pairs = (long)batch * channels * outHeight * (outWidth / 2);
                uint a2 = 0;
                pool2.SetArg(a2++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
                pool2.SetArg(a2++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                pool2.SetArg(a2++, batch * channels);
                pool2.SetArg(a2++, inHeight);
                pool2.SetArg(a2++, inWidth);
                pool2.SetArg(a2++, outHeight);
                pool2.SetArg(a2, outWidth);
                ulong[] itemLimits = _context?.MaxWorkItemSizes ?? Array.Empty<ulong>();
                ulong xLimit = itemLimits.Length > 0 && itemLimits[0] > 0 ? itemLimits[0] : 256UL;
                int local = (int)Math.Max(1UL, Math.Min(Math.Min(256UL, pool2.MaxWorkGroupSize), xLimit));
                pool2.Execute1D(RoundUpToMultiple(checked((int)pairs), local), local);
                return;
            }
            var k = _kernelCache["avgpool2d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            k.SetArg(arg++, countIncludePad ? 1 : 0);

            k.ExecutePlanes(outWidth, outHeight, batch * channels);
        }

        public void AvgPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
            int batch, int channels, int inHeight, int inWidth,
            int outHeight, int outWidth,
            int kernelH, int kernelW,
            int strideH, int strideW, int padH, int padW,
            bool countIncludePad)
        {
            if (!_kernelCache.TryGetValue("avgpool2d_backward", out var k))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: avgpool2d_backward");
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, padH);
            k.SetArg(arg++, padW);
            k.SetArg(arg++, countIncludePad ? 1 : 0);

            int localX = 8, localY = 8, localZ = 1;
            k.Execute3D(inWidth, inHeight, batch * channels, localX, localY, localZ);
        }

        public void GlobalAvgPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int height, int width)
        {
            int planes = batch * channels;
            if (planes <= 0) return;
            var k = _kernelCache["global_avgpool2d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, height);
            k.SetArg(arg++, width);

            ulong[] itemLimits = _context?.MaxWorkItemSizes ?? Array.Empty<ulong>();
            ulong xLimit = itemLimits.Length > 0 && itemLimits[0] > 0 ? itemLimits[0] : 256UL;
            ulong maxLocal = Math.Min(Math.Min(256UL, k.MaxWorkGroupSize), xLimit);
            int local = 1;
            while ((ulong)(local << 1) <= maxLocal) local <<= 1;
            k.Execute1D(checked(planes * local), local);
        }

        public void GlobalMaxPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int height, int width)
        {
            var k = _kernelCache["global_maxpool2d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, height);
            k.SetArg(arg++, width);

            k.Execute1D(batch * channels, Math.Min(64, batch * channels));
        }

        public void GlobalMaxPool2D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer indices, int batch, int channels, int height, int width)
        {
            var k = _kernelCache["global_maxpool2d_with_indices"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, height);
            k.SetArg(arg++, width);

            k.Execute1D(batch * channels, Math.Min(64, batch * channels));
        }

        public void GlobalAvgPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batch, int channels, int height, int width)
        {
            if (!_kernelCache.TryGetValue("global_avgpool2d_backward", out var k))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: global_avgpool2d_backward");
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, height);
            k.SetArg(arg++, width);

            int totalElements = batch * channels * height * width;
            k.Execute1D(totalElements, Math.Min(64, totalElements));
        }

        public void GlobalMaxPool2DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput, int batch, int channels, int height, int width)
        {
            if (!_kernelCache.TryGetValue("global_maxpool2d_backward", out var k))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: global_maxpool2d_backward");

            // First zero out the gradient input
            Fill(gradInput, 0f, batch * channels * height * width);
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, height);
            k.SetArg(arg++, width);

            int totalOutputs = batch * channels;
            k.Execute1D(totalOutputs, Math.Min(64, totalOutputs));
        }

        public void AdaptiveAvgPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth)
        {
            if (outHeight == 1 && outWidth == 1)
            {
                GlobalAvgPool2D(input, output, batch, channels, inHeight, inWidth);
                return;
            }
            var k = _kernelCache["adaptive_avgpool2d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);

            k.ExecutePlanes(outWidth, outHeight, batch * channels);
        }

        // #775: adaptive max pooling 2D on the adaptive_max_pool2d kernel (same 3D dispatch as avg).
        public void AdaptiveMaxPool2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth)
        {
            var k = _kernelCache["adaptive_max_pool2d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);

            k.ExecutePlanes(outWidth, outHeight, batch * channels);
        }

        public void MaxPool3D(IGpuBuffer input, IGpuBuffer output, IGpuBuffer? indices,
            int batch, int channels,
            int inDepth, int inHeight, int inWidth,
            int outDepth, int outHeight, int outWidth,
            int kernelD, int kernelH, int kernelW,
            int strideD, int strideH, int strideW)
        {
            var k = _kernelCache["maxpool3d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, indices is not null ? ((DirectOpenClGpuBuffer)indices).Buffer.Handle : IntPtr.Zero);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inDepth);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outDepth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelD);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideD);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, indices is not null ? 1 : 0);

            int localX = 8, localY = 8, localZ = 1;
            k.Execute3D(outWidth, outHeight, batch * channels * outDepth, localX, localY, localZ);
        }

        public void MaxPool3DBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradInput,
            int batch, int channels,
            int inDepth, int inHeight, int inWidth,
            int outDepth, int outHeight, int outWidth)
        {
            var k = _kernelCache["maxpool3d_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inDepth);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outDepth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);

            int localX = 8, localY = 8, localZ = 1;
            k.Execute3D(outWidth, outHeight, batch * channels * outDepth, localX, localY, localZ);
        }

        // #775: 3D average pooling on the existing avgpool3d kernel (NCDHW, no padding).
        public void AvgPool3D(IGpuBuffer input, IGpuBuffer output,
            int batch, int channels,
            int inDepth, int inHeight, int inWidth,
            int outDepth, int outHeight, int outWidth,
            int kernelD, int kernelH, int kernelW,
            int strideD, int strideH, int strideW, int countIncludePad)
        {
            var k = _kernelCache["avgpool3d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inDepth);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outDepth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelD);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideD);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, countIncludePad);
            k.Execute3D(outWidth, outHeight, batch * channels * outDepth, 8, 8, 1);
        }

        // #775: 3D average-pool backward. The kernel parallelizes over INPUT elements (each gathers from
        // the output windows covering it), so no scatter race and no pre-zeroing needed.
        public void AvgPool3DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
            int batch, int channels,
            int inDepth, int inHeight, int inWidth,
            int outDepth, int outHeight, int outWidth,
            int kernelD, int kernelH, int kernelW,
            int strideD, int strideH, int strideW, int countIncludePad)
        {
            var k = _kernelCache["avgpool3d_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inDepth);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outDepth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, kernelD);
            k.SetArg(arg++, kernelH);
            k.SetArg(arg++, kernelW);
            k.SetArg(arg++, strideD);
            k.SetArg(arg++, strideH);
            k.SetArg(arg++, strideW);
            k.SetArg(arg++, countIncludePad);
            k.Execute3D(inWidth, inHeight, batch * channels * inDepth, 8, 8, 1);
        }

        // #775: Conv3D backward w.r.t. input (no dilation). 1D over gradInput elements (gather, no zero/atomic).
        public void Conv3DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer weights, IGpuBuffer gradInput,
            int n, int inC, int inD, int inH, int inW, int outC, int outD, int outH, int outW,
            int kD, int kH, int kW, int strideD, int strideH, int strideW, int padD, int padH, int padW)
        {
            var k = _kernelCache["conv3d_backward_input"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, n); k.SetArg(arg++, inC); k.SetArg(arg++, inD); k.SetArg(arg++, inH); k.SetArg(arg++, inW);
            k.SetArg(arg++, outC); k.SetArg(arg++, outD); k.SetArg(arg++, outH); k.SetArg(arg++, outW);
            k.SetArg(arg++, kD); k.SetArg(arg++, kH); k.SetArg(arg++, kW);
            k.SetArg(arg++, strideD); k.SetArg(arg++, strideH); k.SetArg(arg++, strideW);
            k.SetArg(arg++, padD); k.SetArg(arg++, padH); k.SetArg(arg++, padW);
            int total = n * inC * inD * inH * inW;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: Conv3D backward w.r.t. weights (no dilation). 1D over gradKernel elements (gather).
        public void Conv3DBackwardKernel(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradKernel,
            int n, int inC, int inD, int inH, int inW, int outC, int outD, int outH, int outW,
            int kD, int kH, int kW, int strideD, int strideH, int strideW, int padD, int padH, int padW)
        {
            var k = _kernelCache["conv3d_backward_weights"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradKernel).Buffer.Handle);
            k.SetArg(arg++, n); k.SetArg(arg++, inC); k.SetArg(arg++, inD); k.SetArg(arg++, inH); k.SetArg(arg++, inW);
            k.SetArg(arg++, outC); k.SetArg(arg++, outD); k.SetArg(arg++, outH); k.SetArg(arg++, outW);
            k.SetArg(arg++, kD); k.SetArg(arg++, kH); k.SetArg(arg++, kW);
            k.SetArg(arg++, strideD); k.SetArg(arg++, strideH); k.SetArg(arg++, strideW);
            k.SetArg(arg++, padD); k.SetArg(arg++, padH); k.SetArg(arg++, padW);
            int total = outC * inC * kD * kH * kW;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: Depthwise Conv2D backward w.r.t. input. 1D over gradInput elements (gather).
        public void DepthwiseConv2DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer kernel, IGpuBuffer gradInput,
            int n, int inC, int h, int w, int m, int outH, int outW, int kH, int kW,
            int strideH, int strideW, int padH, int padW)
        {
            var k = _kernelCache["depthwise_conv2d_backward_input"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)kernel).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, n); k.SetArg(arg++, inC); k.SetArg(arg++, h); k.SetArg(arg++, w);
            k.SetArg(arg++, m); k.SetArg(arg++, outH); k.SetArg(arg++, outW); k.SetArg(arg++, kH); k.SetArg(arg++, kW);
            k.SetArg(arg++, strideH); k.SetArg(arg++, strideW); k.SetArg(arg++, padH); k.SetArg(arg++, padW);
            int total = n * inC * h * w;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: Depthwise Conv2D backward w.r.t. weights. 1D over gradKernel elements (gather).
        public void DepthwiseConv2DBackwardKernel(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradKernel,
            int n, int inC, int h, int w, int m, int outH, int outW, int kH, int kW,
            int strideH, int strideW, int padH, int padW)
        {
            var k = _kernelCache["depthwise_conv2d_backward_weights"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradKernel).Buffer.Handle);
            k.SetArg(arg++, n); k.SetArg(arg++, inC); k.SetArg(arg++, h); k.SetArg(arg++, w);
            k.SetArg(arg++, m); k.SetArg(arg++, outH); k.SetArg(arg++, outW); k.SetArg(arg++, kH); k.SetArg(arg++, kW);
            k.SetArg(arg++, strideH); k.SetArg(arg++, strideW); k.SetArg(arg++, padH); k.SetArg(arg++, padW);
            int total = inC * m * kH * kW;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: Trilinear interpolation of a [D,H,W,C] grid at [P,3] positions -> [P,C]. 1D over P*C.
        public void TrilinearInterpolate(IGpuBuffer grid, IGpuBuffer positions, IGpuBuffer output,
            int d, int h, int w, int c, int p, float upperEps)
        {
            var k = _kernelCache["trilinear_interpolate"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)grid).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)positions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, d); k.SetArg(arg++, h); k.SetArg(arg++, w); k.SetArg(arg++, c);
            k.SetArg(arg++, p); k.SetArg(arg++, upperEps);
            int total = p * c;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: Trilinear-interpolate backward w.r.t. the grid. 1D over grid cells (gather, deterministic).
        public void TrilinearInterpolateBackward(IGpuBuffer gradOutput, IGpuBuffer positions, IGpuBuffer gradGrid,
            int d, int h, int w, int c, int p, float upperEps)
        {
            var k = _kernelCache["trilinear_interpolate_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)positions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradGrid).Buffer.Handle);
            k.SetArg(arg++, d); k.SetArg(arg++, h); k.SetArg(arg++, w); k.SetArg(arg++, c);
            k.SetArg(arg++, p); k.SetArg(arg++, upperEps);
            int total = d * h * w * c;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: ConvTranspose3D forward. 1D over output elements (gather), weights [inC,outC,kD,kH,kW].
        public void ConvTranspose3D(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer output,
            int n, int inC, int iD, int iH, int iW, int outC, int outD, int outH, int outW,
            int kD, int kH, int kW, int strideD, int strideH, int strideW, int padD, int padH, int padW)
        {
            var k = _kernelCache["conv_transpose3d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, n); k.SetArg(arg++, inC); k.SetArg(arg++, iD); k.SetArg(arg++, iH); k.SetArg(arg++, iW);
            k.SetArg(arg++, outC); k.SetArg(arg++, outD); k.SetArg(arg++, outH); k.SetArg(arg++, outW);
            k.SetArg(arg++, kD); k.SetArg(arg++, kH); k.SetArg(arg++, kW);
            k.SetArg(arg++, strideD); k.SetArg(arg++, strideH); k.SetArg(arg++, strideW);
            k.SetArg(arg++, padD); k.SetArg(arg++, padH); k.SetArg(arg++, padW);
            int total = n * outC * outD * outH * outW;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: ConvTranspose3D backward w.r.t. input. 1D over gradInput (gather).
        public void ConvTranspose3DBackwardInput(IGpuBuffer gradOutput, IGpuBuffer weights, IGpuBuffer gradInput,
            int n, int inC, int iD, int iH, int iW, int outC, int outD, int outH, int outW,
            int kD, int kH, int kW, int strideD, int strideH, int strideW, int padD, int padH, int padW)
        {
            var k = _kernelCache["conv_transpose3d_backward_input"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, n); k.SetArg(arg++, inC); k.SetArg(arg++, iD); k.SetArg(arg++, iH); k.SetArg(arg++, iW);
            k.SetArg(arg++, outC); k.SetArg(arg++, outD); k.SetArg(arg++, outH); k.SetArg(arg++, outW);
            k.SetArg(arg++, kD); k.SetArg(arg++, kH); k.SetArg(arg++, kW);
            k.SetArg(arg++, strideD); k.SetArg(arg++, strideH); k.SetArg(arg++, strideW);
            k.SetArg(arg++, padD); k.SetArg(arg++, padH); k.SetArg(arg++, padW);
            int total = n * inC * iD * iH * iW;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: ConvTranspose3D backward w.r.t. weights. 1D over gradWeights (gather).
        public void ConvTranspose3DBackwardKernel(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
            int n, int inC, int iD, int iH, int iW, int outC, int outD, int outH, int outW,
            int kD, int kH, int kW, int strideD, int strideH, int strideW, int padD, int padH, int padW)
        {
            var k = _kernelCache["conv_transpose3d_backward_weights"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradWeights).Buffer.Handle);
            k.SetArg(arg++, n); k.SetArg(arg++, inC); k.SetArg(arg++, iD); k.SetArg(arg++, iH); k.SetArg(arg++, iW);
            k.SetArg(arg++, outC); k.SetArg(arg++, outD); k.SetArg(arg++, outH); k.SetArg(arg++, outW);
            k.SetArg(arg++, kD); k.SetArg(arg++, kH); k.SetArg(arg++, kW);
            k.SetArg(arg++, strideD); k.SetArg(arg++, strideH); k.SetArg(arg++, strideW);
            k.SetArg(arg++, padD); k.SetArg(arg++, padH); k.SetArg(arg++, padW);
            int total = inC * outC * kD * kH * kW;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: SpiralConv (mesh conv). 1D over V*outC.
        public void SpiralConv(IGpuBuffer vertexFeatures, IGpuBuffer spiralIndices, IGpuBuffer weights,
            IGpuBuffer biases, IGpuBuffer output, int v, int inC, int spiralLength, int outC)
        {
            var k = _kernelCache["spiral_conv"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)vertexFeatures).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)spiralIndices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)biases).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, v); k.SetArg(arg++, inC); k.SetArg(arg++, spiralLength); k.SetArg(arg++, outC);
            int total = v * outC;
            k.Execute1D(total, Math.Min(256, total));
        }

        public void SpiralConvBackwardInput(IGpuBuffer gradOutput, IGpuBuffer spiralIndices, IGpuBuffer weights,
            IGpuBuffer gradVertexFeatures, int v, int inC, int spiralLength, int outC)
        {
            var k = _kernelCache["spiral_conv_backward_input"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)spiralIndices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradVertexFeatures).Buffer.Handle);
            k.SetArg(arg++, v); k.SetArg(arg++, inC); k.SetArg(arg++, spiralLength); k.SetArg(arg++, outC);
            int total = v * inC;
            k.Execute1D(total, Math.Min(256, total));
        }

        public void SpiralConvBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer vertexFeatures, IGpuBuffer spiralIndices,
            IGpuBuffer gradWeights, int v, int inC, int spiralLength, int outC)
        {
            var k = _kernelCache["spiral_conv_backward_weights"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)vertexFeatures).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)spiralIndices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradWeights).Buffer.Handle);
            k.SetArg(arg++, v); k.SetArg(arg++, inC); k.SetArg(arg++, spiralLength); k.SetArg(arg++, outC);
            int total = outC * inC * spiralLength;
            k.Execute1D(total, Math.Min(256, total));
        }

        public void NearestNeighborUpsample3D(IGpuBuffer input, IGpuBuffer output,
            int batch, int channels,
            int inDepth, int inHeight, int inWidth,
            int scaleD, int scaleH, int scaleW)
        {
            var k = _kernelCache["nearest_upsample3d"];
            int outDepth = inDepth * scaleD;
            int outHeight = inHeight * scaleH;
            int outWidth = inWidth * scaleW;

            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inDepth);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, scaleD);
            k.SetArg(arg++, scaleH);
            k.SetArg(arg++, scaleW);

            int localX = 8, localY = 8, localZ = 1;
            k.Execute3D(outWidth, outHeight, batch * channels * outDepth, localX, localY, localZ);
        }

        public void NearestNeighborUpsample3DBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
            int batch, int channels,
            int inDepth, int inHeight, int inWidth,
            int scaleD, int scaleH, int scaleW)
        {
            var k = _kernelCache["nearest_upsample3d_backward"];
            int outDepth = inDepth * scaleD;
            int outHeight = inHeight * scaleH;
            int outWidth = inWidth * scaleW;

            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inDepth);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, scaleD);
            k.SetArg(arg++, scaleH);
            k.SetArg(arg++, scaleW);

            int localX = 8, localY = 8, localZ = 1;
            k.Execute3D(outWidth, outHeight, batch * channels * outDepth, localX, localY, localZ);
        }

        #endregion

        #region Spatial Transformer Operations

        public void AffineGrid(IGpuBuffer theta, IGpuBuffer grid, int batch, int outputHeight, int outputWidth)
        {
            var k = _kernelCache["affine_grid"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)theta).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)grid).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, outputHeight);
            k.SetArg(arg++, outputWidth);

            int localX = 16, localY = 16, localZ = 1;
            k.Execute3D(outputWidth, outputHeight, batch, localX, localY, localZ);
        }

        // #775: 3D Gaussian-splat covariance. rotations [N,4], scales [N,3] -> covariances [N,6].
        public void GaussianCovariance(IGpuBuffer rotations, IGpuBuffer scales, IGpuBuffer covariances, int numGaussians)
        {
            var k = _kernelCache["gaussian_covariance"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)rotations).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)scales).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)covariances).Buffer.Handle);
            k.SetArg(arg++, numGaussians);
            k.Execute1D(numGaussians, Math.Min(256, numGaussians));
        }

        // #775: spherical-harmonics color eval. shCoefficients [N,basisCount,numChannels], viewDirections
        // [N or 1,3] -> colors [N,numChannels].
        public void SphericalHarmonics(IGpuBuffer shCoefficients, IGpuBuffer viewDirections, IGpuBuffer output,
            int numPoints, int basisCount, int numChannels, int degree, int broadcastDir)
        {
            var k = _kernelCache["spherical_harmonics"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)shCoefficients).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)viewDirections).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, numPoints); k.SetArg(arg++, basisCount); k.SetArg(arg++, numChannels);
            k.SetArg(arg++, degree); k.SetArg(arg++, broadcastDir);
            int total = numPoints * numChannels;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: SH backward w.r.t. coefficients -> shGrad [N, basisCount, numChannels].
        public void SphericalHarmonicsBackward(IGpuBuffer shCoefficients, IGpuBuffer viewDirections,
            IGpuBuffer outputGradient, IGpuBuffer shGrad,
            int numPoints, int basisCount, int numChannels, int degree, int broadcastDir)
        {
            var k = _kernelCache["spherical_harmonics_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)shCoefficients).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)viewDirections).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputGradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)shGrad).Buffer.Handle);
            k.SetArg(arg++, numPoints); k.SetArg(arg++, basisCount); k.SetArg(arg++, numChannels);
            k.SetArg(arg++, degree); k.SetArg(arg++, broadcastDir);
            int total = numPoints * basisCount * numChannels;
            k.Execute1D(total, Math.Min(256, total));
        }

        public void GridSample(IGpuBuffer input, IGpuBuffer grid, IGpuBuffer output,
            int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth,
            int paddingMode = 0, bool alignCorners = false)
        {
            var k = _kernelCache["grid_sample"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)grid).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, paddingMode);
            k.SetArg(arg++, alignCorners ? 1 : 0);

            int localX = 16, localY = 16, localZ = 1;
            k.Execute3D(outWidth, outHeight, batch * channels, localX, localY, localZ);
        }

        public void GridSampleBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer grid,
            IGpuBuffer gradInput, IGpuBuffer gradGrid,
            int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth,
            int paddingMode = 0, bool alignCorners = false)
        {
            if (GpuDeterminism.IsActive)
            {
                // Issue #382: split into gradGrid (per output pos, deterministic by
                // construction) + gradInput (per input cell scans output positions).
                var kg = _kernelCache["grid_sample_backward_grad_grid_deterministic"];
                uint ag = 0;
                kg.SetArg(ag++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
                kg.SetArg(ag++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
                kg.SetArg(ag++, ((DirectOpenClGpuBuffer)grid).Buffer.Handle);
                kg.SetArg(ag++, ((DirectOpenClGpuBuffer)gradGrid).Buffer.Handle);
                kg.SetArg(ag++, batch);
                kg.SetArg(ag++, channels);
                kg.SetArg(ag++, inHeight);
                kg.SetArg(ag++, inWidth);
                kg.SetArg(ag++, outHeight);
                kg.SetArg(ag++, outWidth);
                kg.SetArg(ag++, paddingMode);
                kg.SetArg(ag++, alignCorners ? 1 : 0);
                kg.Execute3D(outWidth, outHeight, batch, 16, 16, 1);

                var ki = _kernelCache["grid_sample_backward_grad_input_deterministic"];
                uint ai = 0;
                ki.SetArg(ai++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
                ki.SetArg(ai++, ((DirectOpenClGpuBuffer)grid).Buffer.Handle);
                ki.SetArg(ai++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
                ki.SetArg(ai++, batch);
                ki.SetArg(ai++, channels);
                ki.SetArg(ai++, inHeight);
                ki.SetArg(ai++, inWidth);
                ki.SetArg(ai++, outHeight);
                ki.SetArg(ai++, outWidth);
                ki.SetArg(ai++, paddingMode);
                ki.SetArg(ai++, alignCorners ? 1 : 0);
                ki.Execute3D(inWidth, inHeight, batch * channels, 16, 16, 1);
                return;
            }

            var k = _kernelCache["grid_sample_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)grid).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradGrid).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, inHeight);
            k.SetArg(arg++, inWidth);
            k.SetArg(arg++, outHeight);
            k.SetArg(arg++, outWidth);
            k.SetArg(arg++, paddingMode);
            k.SetArg(arg++, alignCorners ? 1 : 0);

            int localX = 16, localY = 16, localZ = 1;
            k.Execute3D(outWidth, outHeight, batch, localX, localY, localZ);
        }

        #endregion

        #region Normalization Operations

        public void BatchNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
            IGpuBuffer runningMean, IGpuBuffer runningVar, IGpuBuffer saveMean, IGpuBuffer saveInvVar,
            int batch, int channels, int spatialSize, float epsilon, float momentum, bool training)
        {
            // Inference reduces nothing, so it runs one work-item per element instead of the training
            // kernel's work-group per channel (which left most of the device idle on early, low-channel
            // layers: 0.59 ms vs 0.19 ms for an element-wise pass over a [1,256,56,56] activation).
            // Neither route writes saveMean/saveInvVar in inference.
            if (!training && TryLaunchBatchNormInference(input, output, gamma, beta, runningMean, runningVar, batch,
                    channels, spatialSize, epsilon, activation: 0))
                return;

            var k = _kernelCache["batchnorm_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gamma).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)beta).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)runningMean).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)runningVar).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)saveMean).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)saveInvVar).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, spatialSize);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, momentum);
            k.SetArg(arg++, training ? 1 : 0);

            // Workgroup-parallel: 1 workgroup per channel, 256 threads cooperate
            int bnLocalSize = Math.Min(256, batch * spatialSize);
            bnLocalSize = (int)Math.Pow(2, Math.Floor(Math.Log(Math.Max(1, bnLocalSize), 2)));
            bnLocalSize = Math.Max(1, bnLocalSize);
            k.SetLocalArg(arg++, bnLocalSize * sizeof(float));
            k.Execute1D(channels * bnLocalSize, bnLocalSize);
        }

        // batchnorm_inference: one work item per element, the running statistics, ReLU when relu is set. False (nothing
        // launched) when the kernel did not compile or the element count does not fit an int.
        private bool TryLaunchBatchNormInference(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
            IGpuBuffer runningMean, IGpuBuffer runningVar, int batch, int channels, int spatialSize, float epsilon, int activation)
        {
            long total = (long)batch * channels * spatialSize;
            if (total <= 0 || total > int.MaxValue) return false;
            // Four elements of one channel plane per work item where the plane splits into whole float4s.
            if ((spatialSize & 3) == 0 && (long)batch * channels <= int.MaxValue
                && _kernelCache.TryGetValue("batchnorm_inference4", out var kernel4))
            {
                uint a4 = 0;
                kernel4.SetArg(a4++, BufferHandle(input));
                kernel4.SetArg(a4++, BufferHandle(output));
                kernel4.SetArg(a4++, BufferHandle(gamma));
                kernel4.SetArg(a4++, BufferHandle(beta));
                kernel4.SetArg(a4++, BufferHandle(runningMean));
                kernel4.SetArg(a4++, BufferHandle(runningVar));
                kernel4.SetArg(a4++, channels);
                kernel4.SetArg(a4++, spatialSize);
                kernel4.SetArg(a4++, epsilon);
                kernel4.SetArg(a4, activation);
                int quads = spatialSize / 4;
                int localX = quads >= 64 ? 64 : RoundUpToMultiple(quads, 8);
                kernel4.Execute2D(RoundUpToMultiple(quads, localX), batch * channels, localX, 1);
                return true;
            }
            if (!_kernelCache.TryGetValue("batchnorm_inference", out var kernel))
                return false;
            uint arg = 0;
            kernel.SetArg(arg++, BufferHandle(input));
            kernel.SetArg(arg++, BufferHandle(output));
            kernel.SetArg(arg++, BufferHandle(gamma));
            kernel.SetArg(arg++, BufferHandle(beta));
            kernel.SetArg(arg++, BufferHandle(runningMean));
            kernel.SetArg(arg++, BufferHandle(runningVar));
            kernel.SetArg(arg++, batch);
            kernel.SetArg(arg++, channels);
            kernel.SetArg(arg++, spatialSize);
            kernel.SetArg(arg++, epsilon);
            kernel.SetArg(arg, activation);   // 0 none, 1 ReLU, 2 ReLU6
            // The largest power of two within 256 and the device work-group limit.
            int local = (int)Math.Min(256UL, Math.Max(1UL, _maxWorkGroupSize));
            local = 1 << (int)Math.Floor(Math.Log(local, 2));
            kernel.Execute1D(RoundUpToMultiple((int)total, local), local);
            return true;
        }

        public bool TryFusedBatchNormActivation(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
            IGpuBuffer runningMean, IGpuBuffer runningVar, IGpuBuffer saveMean, IGpuBuffer saveInvVar,
            int batch, int channels, int spatialSize, float epsilon, float momentum, bool training,
            FusedActivationType activation)
        {
            if (training || activation == FusedActivationType.None)
                return false;

            // ReLU through the element-wise inference kernel: batchnorm_relu measured slower than batch norm then a
            // separate ReLU (0.114 vs 0.096 ms on [1,256,56,56]), where this one-pass form beats both.
            if (activation == FusedActivationType.ReLU && TryLaunchBatchNormInference(input, output, gamma, beta, runningMean,
                    runningVar, batch, channels, spatialSize, epsilon, activation: 1))
                return true;
            // ReLU6 (MobileNet's every BatchNorm) the same way. It declined here, so the engine ran the whole op on the
            // host: a blocking download and an upload per layer, most of a GPU MobileNetV2 b32 forward.
            if (activation == FusedActivationType.ReLU6 && TryLaunchBatchNormInference(input, output, gamma, beta, runningMean,
                    runningVar, batch, channels, spatialSize, epsilon, activation: 2))
                return true;

            string kernelName = activation switch
            {
                FusedActivationType.ReLU => "batchnorm_relu",
                FusedActivationType.GELU => "batchnorm_gelu",
                FusedActivationType.Sigmoid => "batchnorm_sigmoid",
                FusedActivationType.Tanh => "batchnorm_tanh",
                _ => ""
            };

            if (string.IsNullOrEmpty(kernelName) || !_kernelCache.ContainsKey(kernelName))
                return false;

            var k = _kernelCache[kernelName];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gamma).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)beta).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)runningMean).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)runningVar).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, spatialSize);
            k.SetArg(arg++, epsilon);

            int totalSize = batch * channels * spatialSize;
            if (totalSize <= 0) return false;
            int localSize = Math.Min(256, totalSize);
            localSize = (int)Math.Pow(2, Math.Floor(Math.Log(Math.Max(1, localSize), 2)));
            localSize = Math.Max(1, localSize);
            int globalSize = ((totalSize + localSize - 1) / localSize) * localSize;
            k.Execute1D(globalSize, localSize);
            return true;
        }

        public void BatchNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
            IGpuBuffer saveMean, IGpuBuffer saveInvVar, IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
            int batch, int channels, int spatialSize, float epsilon)
        {
            var k = _kernelCache["batchnorm_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gamma).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)saveMean).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)saveInvVar).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradGamma).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradBeta).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, spatialSize);
            k.SetArg(arg++, epsilon);

            // Workgroup-parallel: 1 workgroup per channel, 256 threads cooperate
            int bnbLocalSize = Math.Min(256, batch * spatialSize);
            bnbLocalSize = (int)Math.Pow(2, Math.Floor(Math.Log(Math.Max(1, bnbLocalSize), 2)));
            bnbLocalSize = Math.Max(1, bnbLocalSize);
            k.SetLocalArg(arg++, bnbLocalSize * sizeof(float));
            k.SetLocalArg(arg++, bnbLocalSize * sizeof(float));
            k.Execute1D(channels * bnbLocalSize, bnbLocalSize);
        }

        public void LayerNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
            IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batchSize, int normalizedSize, float epsilon)
        {
            var args = new TunedLayerNormArgs(input, output, gamma, beta, saveMean, saveInvVar, batchSize, normalizedSize, epsilon);
            if (batchSize > 0 && normalizedSize > 0 && LayerNormSlot.TryExecute(RowShape(batchSize, normalizedSize), args))
                return;
            LayerNormReference(args);
        }

        public void LayerNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
            IGpuBuffer saveMean, IGpuBuffer saveInvVar, IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
            int batchSize, int normalizedSize, float epsilon)
        {
            // Two registry slots: the input gradient (row kernels) and the affine gradients (column reductions).
            bool rowsValid = batchSize > 0 && normalizedSize > 0;
            var inputGradArgs = new TunedNormBackwardArgs(gradOutput, input, gamma, saveMean, saveInvVar, gradInput, null,
                batchSize, normalizedSize);
            if (!(rowsValid && LayerNormBackwardSlot.TryExecute(RowShape(batchSize, normalizedSize), inputGradArgs)))
                LayerNormBackwardInputReference(inputGradArgs);
            var paramArgs = new TunedNormBackwardArgs(gradOutput, input, null, saveMean, saveInvVar, gradGamma, gradBeta,
                batchSize, normalizedSize);
            if (!(rowsValid && LayerNormGradParametersSlot.TryExecute(RowShape(batchSize, normalizedSize), paramArgs)))
                ColumnGradReference(rms: false, paramArgs);
        }

        public void GroupNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
            IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batch, int numGroups, int channels, int spatialSize, float epsilon)
        {
            var k = _kernelCache["groupnorm_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gamma).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)beta).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)saveMean).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)saveInvVar).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, numGroups);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, spatialSize);
            k.SetArg(arg++, epsilon);

            k.Execute1D(batch * numGroups, Math.Min(64, batch * numGroups));
        }

        public void InstanceNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer beta,
            IGpuBuffer saveMean, IGpuBuffer saveInvVar, int batch, int channels, int spatialSize, float epsilon)
        {
            var k = _kernelCache["instancenorm_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gamma).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)beta).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)saveMean).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)saveInvVar).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, channels);
            k.SetArg(arg++, spatialSize);
            k.SetArg(arg++, epsilon);

            k.Execute1D(batch * channels, Math.Min(64, batch * channels));
        }

        public void InstanceNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma,
            IGpuBuffer saveMean, IGpuBuffer saveInvVar,
            IGpuBuffer gradInput, IGpuBuffer gradGamma, IGpuBuffer gradBeta,
            int batch, int channels, int spatialSize, float epsilon)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            int totalSize = batch * channels * spatialSize;
            int localSize = CalculateOptimalWorkGroupSize1D(totalSize);

            // Allocate temp buffers for per-instance sums
            using var sumDyBuf = AllocateBuffer(batch * channels);
            using var sumDyXhatBuf = AllocateBuffer(batch * channels);

            // Zero the accumulation buffers
            ZeroBuffer(sumDyBuf, batch * channels);
            ZeroBuffer(sumDyXhatBuf, batch * channels);
            ZeroBuffer(gradGamma, channels);
            ZeroBuffer(gradBeta, channels);

            // Pass 1: compute sums.
            // Issue #382: atomic_add_float in instancenorm_backward_sums is FP-non-
            // deterministic across runs. Under DeterministicMode, dispatch to two
            // atomic-free kernels (per-channel for gradGamma/gradBeta, per-instance
            // for sumDy/sumDyXhat) — each work-item owns one output cell and reduces
            // its contributing range in fixed order.
            if (GpuDeterminism.IsActive)
            {
                int hw = spatialSize; // host treats spatialSize as flat H, W = 1
                var kpc = _kernelCache["instancenorm_backward_sums_per_channel_deterministic"];
                uint apc = 0;
                kpc.SetArg(apc++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
                kpc.SetArg(apc++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
                kpc.SetArg(apc++, ((DirectOpenClGpuBuffer)saveMean).Buffer.Handle);
                kpc.SetArg(apc++, ((DirectOpenClGpuBuffer)saveInvVar).Buffer.Handle);
                kpc.SetArg(apc++, ((DirectOpenClGpuBuffer)gradGamma).Buffer.Handle);
                kpc.SetArg(apc++, ((DirectOpenClGpuBuffer)gradBeta).Buffer.Handle);
                kpc.SetArg(apc++, batch);
                kpc.SetArg(apc++, channels);
                kpc.SetArg(apc++, hw);
                kpc.SetArg(apc++, 1);
                kpc.Execute1D(channels, Math.Min(256, channels));

                var kpi = _kernelCache["instancenorm_backward_sums_per_instance_deterministic"];
                uint api = 0;
                kpi.SetArg(api++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
                kpi.SetArg(api++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
                kpi.SetArg(api++, ((DirectOpenClGpuBuffer)saveMean).Buffer.Handle);
                kpi.SetArg(api++, ((DirectOpenClGpuBuffer)saveInvVar).Buffer.Handle);
                kpi.SetArg(api++, ((DirectOpenClGpuBuffer)gamma).Buffer.Handle);
                kpi.SetArg(api++, ((DirectOpenClGpuBuffer)sumDyBuf).Buffer.Handle);
                kpi.SetArg(api++, ((DirectOpenClGpuBuffer)sumDyXhatBuf).Buffer.Handle);
                kpi.SetArg(api++, batch);
                kpi.SetArg(api++, channels);
                kpi.SetArg(api++, hw);
                kpi.SetArg(api++, 1);
                int nc = batch * channels;
                kpi.Execute1D(nc, Math.Min(256, nc));
            }
            else
            {
                var k1 = _kernelCache["instancenorm_backward_sums"];
                uint arg = 0;
                k1.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
                k1.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
                k1.SetArg(arg++, ((DirectOpenClGpuBuffer)saveMean).Buffer.Handle);
                k1.SetArg(arg++, ((DirectOpenClGpuBuffer)saveInvVar).Buffer.Handle);
                k1.SetArg(arg++, ((DirectOpenClGpuBuffer)gamma).Buffer.Handle);
                k1.SetArg(arg++, ((DirectOpenClGpuBuffer)sumDyBuf).Buffer.Handle);
                k1.SetArg(arg++, ((DirectOpenClGpuBuffer)sumDyXhatBuf).Buffer.Handle);
                k1.SetArg(arg++, ((DirectOpenClGpuBuffer)gradGamma).Buffer.Handle);
                k1.SetArg(arg++, ((DirectOpenClGpuBuffer)gradBeta).Buffer.Handle);
                k1.SetArg(arg++, batch);
                k1.SetArg(arg++, channels);
                k1.SetArg(arg++, spatialSize); // H
                k1.SetArg(arg++, 1);           // W = 1 (treat spatialSize as flat)
                k1.Execute1D(totalSize, localSize);
            }

            // Pass 2: compute gradInput using the accumulated sums (deterministic by
            // construction — one work-item per (n, c, h, w), disjoint output cells).
            var k2 = _kernelCache["instancenorm_backward"];
            uint arg2 = 0;
            k2.SetArg(arg2++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k2.SetArg(arg2++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k2.SetArg(arg2++, ((DirectOpenClGpuBuffer)saveMean).Buffer.Handle);
            k2.SetArg(arg2++, ((DirectOpenClGpuBuffer)saveInvVar).Buffer.Handle);
            k2.SetArg(arg2++, ((DirectOpenClGpuBuffer)gamma).Buffer.Handle);
            k2.SetArg(arg2++, ((DirectOpenClGpuBuffer)sumDyBuf).Buffer.Handle);
            k2.SetArg(arg2++, ((DirectOpenClGpuBuffer)sumDyXhatBuf).Buffer.Handle);
            k2.SetArg(arg2++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k2.SetArg(arg2++, batch);
            k2.SetArg(arg2++, channels);
            k2.SetArg(arg2++, spatialSize); // H
            k2.SetArg(arg2++, 1);           // W = 1

            k2.Execute1D(totalSize, localSize);
        }

        public void RmsNorm(IGpuBuffer input, IGpuBuffer output, IGpuBuffer gamma, IGpuBuffer saveRms,
            int batchSize, int normalizedSize, float epsilon)
        {
            var k = _kernelCache["rmsnorm_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gamma).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)saveRms).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, normalizedSize);
            k.SetArg(arg++, epsilon);

            // Workgroup-parallel: 1 workgroup per batch element
            int rmsLocalSize = Math.Min(256, normalizedSize);
            rmsLocalSize = (int)Math.Pow(2, Math.Floor(Math.Log(Math.Max(1, rmsLocalSize), 2)));
            rmsLocalSize = Math.Max(1, rmsLocalSize);
            k.SetLocalArg(arg++, rmsLocalSize * sizeof(float));
            k.Execute1D(batchSize * rmsLocalSize, rmsLocalSize);
        }

        public void RmsNormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gamma, IGpuBuffer saveRms,
            IGpuBuffer gradInput, IGpuBuffer gradGamma, int batchSize, int normalizedSize, float epsilon)
        {
            // Compute gradInput
            var k = _kernelCache["rmsnorm_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gamma).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)saveRms).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradGamma).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, normalizedSize);
            k.SetArg(arg++, epsilon);

            // Workgroup-parallel: 1 workgroup per batch element
            int rmsbLocalSize = Math.Min(256, normalizedSize);
            rmsbLocalSize = (int)Math.Pow(2, Math.Floor(Math.Log(Math.Max(1, rmsbLocalSize), 2)));
            rmsbLocalSize = Math.Max(1, rmsbLocalSize);
            k.SetLocalArg(arg++, rmsbLocalSize * sizeof(float));
            k.Execute1D(batchSize * rmsbLocalSize, rmsbLocalSize);

            // Compute gradGamma
            // The gamma gradient is a column reduction served by the registry (#1114).
            var gammaArgs = new TunedNormBackwardArgs(gradOutput, input, null, saveRms, null, gradGamma, null, batchSize, normalizedSize);
            if (!(batchSize > 0 && normalizedSize > 0
                  && RmsNormGradGammaSlot.TryExecute(RowShape(batchSize, normalizedSize), gammaArgs)))
                ColumnGradReference(rms: true, gammaArgs);
        }

        #endregion

        #region Dropout Operations

        public void Dropout(IGpuBuffer input, IGpuBuffer output, IGpuBuffer mask, int size, float dropoutRate, ulong seed, bool training)
        {
            var k = _kernelCache["dropout_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)mask).Buffer.Handle);
            k.SetArg(arg++, size);
            k.SetArg(arg++, dropoutRate);
            k.SetArg(arg++, GpuSeed.Mix(seed));
            k.SetArg(arg++, training ? 1 : 0);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void DropoutBackward(IGpuBuffer gradOutput, IGpuBuffer mask, IGpuBuffer gradInput, int size, float dropoutRate)
        {
            var k = _kernelCache["dropout_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)mask).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public bool TryFusedBiasDropout(IGpuBuffer input, IGpuBuffer output, IGpuBuffer bias, IGpuBuffer mask,
            int rows, int cols, float dropoutRate, float scale)
        {
            if (!_kernelCache.TryGetValue("bias_dropout", out var k))
                return false;

            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)bias).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)mask).Buffer.Handle);
            k.SetArg(arg++, rows);
            k.SetArg(arg++, cols);
            k.SetArg(arg++, dropoutRate);
            k.SetArg(arg++, scale);

            // 2D dispatch: global_id(0)=col, global_id(1)=row
            if (rows <= 0 || cols <= 0) return false;
            int maxLocal = (int)Math.Min(_maxWorkGroupSize, 256);
            int localSizeX = Math.Min(Math.Min(16, cols), maxLocal);
            int localSizeY = Math.Min(maxLocal / Math.Max(localSizeX, 1), rows);
            if (localSizeX <= 0) localSizeX = 1;
            if (localSizeY <= 0) localSizeY = 1;
            int globalSizeX = ((cols + localSizeX - 1) / localSizeX) * localSizeX;
            int globalSizeY = ((rows + localSizeY - 1) / localSizeY) * localSizeY;
            k.Execute2D(globalSizeX, globalSizeY, localSizeX, localSizeY);
            return true;
        }

        #endregion

        #region Embedding Operations

        public void Embedding(IGpuBuffer indices, IGpuBuffer embeddingTable, IGpuBuffer output, int numIndices, int embeddingDim)
        {
            // The OpenCL forward-embedding kernel is registered as "embedding_lookup"
            // (NeuralNetKernels embedding_lookup + its registration list), NOT
            // "embedding_forward" like the CUDA/HIP/WebGpu backends. The wrong key threw
            // KeyNotFoundException on the deferred-replay path (eager fell back to CPU,
            // masking it). Use the OpenCL kernel's actual name.
            var k = _kernelCache["embedding_lookup"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)embeddingTable).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, numIndices);
            k.SetArg(arg++, embeddingDim);

            int localX = Math.Min(16, embeddingDim);
            int localY = Math.Min(8, numIndices);
            k.Execute2D(embeddingDim, numIndices, localX, localY);
        }

        public void EmbeddingBackward(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradEmbedding, int numIndices, int embeddingDim, int vocabSize)
        {
            if (GpuDeterminism.IsActive)
            {
                // Issue #382: atomic_add_float in embedding_backward is FP-non-deterministic
                // across runs because OpenCL atomic ordering is scheduler-dependent.
                // Route to the atomic-free variant that pins one thread per (v, d) output
                // cell and scans numIndices in fixed order.
                var kd = _kernelCache["embedding_backward_deterministic"];
                uint argD = 0;
                kd.SetArg(argD++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
                kd.SetArg(argD++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
                kd.SetArg(argD++, ((DirectOpenClGpuBuffer)gradEmbedding).Buffer.Handle);
                kd.SetArg(argD++, numIndices);
                kd.SetArg(argD++, embeddingDim);
                kd.SetArg(argD++, vocabSize);

                int localDx = Math.Min(8, vocabSize);
                int localDy = Math.Min(16, embeddingDim);
                kd.Execute2D(vocabSize, embeddingDim, localDx, localDy);
                return;
            }

            var k = _kernelCache["embedding_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradEmbedding).Buffer.Handle);
            k.SetArg(arg++, numIndices);
            k.SetArg(arg++, embeddingDim);
            k.SetArg(arg++, vocabSize);

            int localX = Math.Min(16, embeddingDim);
            int localY = Math.Min(8, numIndices);
            k.Execute2D(embeddingDim, numIndices, localX, localY);
        }

        // Int buffers share the float allocation paths (same width); the tag is what tells a reader the bits are int32.
        public IGpuBuffer AllocateIntBuffer(int size) => GpuBufferTyping.Tag(AllocateIntBufferCore(size), GpuElementType.Int32);

        private IGpuBuffer AllocateIntBufferCore(int size) => AllocateBuffer(size);

        /// <inheritdoc/>
        public void UploadIntBufferInPlace(int[] data, IGpuBuffer buffer)
        {
            if (data is null) throw new ArgumentNullException(nameof(data));
            if (buffer is null) throw new ArgumentNullException(nameof(buffer));
            GpuLaunchProbe.OnUpload(data, sizeof(int), GpuBackendType.OpenCl);
            // Mirror AllocateIntBuffer: the OpenCL backend stores int buffers as the reinterpreted
            // float bit pattern (net471-compatible), so convert and write the floats into the existing
            // buffer in place (blocking) rather than allocating a new one.
            var floatData = new float[data.Length];
            if (data.Length > 0)
                Buffer.BlockCopy(data, 0, floatData, 0, checked(data.Length * sizeof(int)));
            ((DirectOpenClGpuBuffer)buffer).Buffer.CopyFromHost(floatData);
        }

        /// <inheritdoc/>
        public void UploadBufferInPlace([ReadOnlyOperand] float[] data, IGpuBuffer buffer)
        {
            if (data is null) throw new ArgumentNullException(nameof(data));
            if (buffer is null) throw new ArgumentNullException(nameof(buffer));
            if (buffer.Handle == IntPtr.Zero)
                throw new ObjectDisposedException(nameof(buffer));
            if (data.Length > buffer.Size)
                throw new ArgumentException($"Host data ({data.Length}) exceeds buffer capacity ({buffer.Size}).", nameof(data));
            if (data.Length == 0) return;
            GpuLaunchProbe.OnUpload(data, sizeof(float), GpuBackendType.OpenCl);
            ((DirectOpenClGpuBuffer)buffer).Buffer.CopyFromHost(data);
        }

        // Read-only int tables a kernel takes by buffer (shapes, strides, permutations), cached by content. Never written
        // after upload, so sharing one buffer across calls and queues is safe. Bounded: when full the cache starts a new
        // generation. An evicted table is not freed then: a caller on another thread may hold it without having bound it
        // to a kernel yet, so no queued use protects it. It is freed at the next eviction, a full generation of new
        // tables later, by when every call that looked it up has submitted its kernel (each binds its table in the same
        // call), so its release is retired behind those kernels like any freed buffer.
        private readonly System.Collections.Concurrent.ConcurrentDictionary<string, IGpuBuffer> _constantIntTables = new();
        private readonly object _constantIntTablesGate = new();
        private List<IGpuBuffer> _evictedConstantIntTables = new();
        private const int MaxConstantIntTables = 1024;

        private IGpuBuffer ConstantIntTable(int[] values)
        {
            string key = string.Join(",", values);
            if (_constantIntTables.TryGetValue(key, out var cached)) return cached;
            lock (_constantIntTablesGate)
            {
                // Lookup, eviction and insertion are one step, so no two callers evict at once or drop a fresh table.
                if (_constantIntTables.TryGetValue(key, out cached)) return cached;
                if (_constantIntTables.Count >= MaxConstantIntTables)
                {
                    foreach (var stale in _evictedConstantIntTables) stale.Dispose();
                    _evictedConstantIntTables = new List<IGpuBuffer>(_constantIntTables.Values);
                    _constantIntTables.Clear();
                }
                var table = AllocateIntBuffer(values);
                _constantIntTables[key] = table;
                return table;
            }
        }

        // Int buffers share the float allocation paths (same width); the tag is what tells a reader the bits are int32.
        public IGpuBuffer AllocateIntBuffer(int[] data) => GpuBufferTyping.Tag(AllocateIntBufferCore(data), GpuElementType.Int32);

        private IGpuBuffer AllocateIntBufferCore(int[] data)
        {
            if (data is not null && ModelGpuMemory.For(this) is { } modelMemory)
                return modelMemory.Allocate((long)data.Length * sizeof(float), (this, data),
                    static state => state.Item1.AllocateIntBufferCore(state.Item2));
            if (BufferAllocationDiagnostics.Enabled && !BufferAllocationDiagnostics.IsInsideRequest && data is not null)
                return BufferAllocationDiagnostics.Observe("OpenCL", (long)data.Length * sizeof(float), (this, data),
                    static state => state.Item1.AllocateIntBufferCore(state.Item2));
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (data is null)
                throw new ArgumentNullException(nameof(data));
            GpuLaunchProbe.OnUpload(data, sizeof(int), GpuBackendType.OpenCl);
            DrainCollectedBuffers();

            // Convert int array to float array for storage (net471 compatible)
            var floatData = new float[data.Length];
            if (data.Length > 0)
                Buffer.BlockCopy(data, 0, floatData, 0, checked(data.Length * sizeof(int)));

            var affinity = GpuBufferPoolAffinity.ForNativeQueue(_context.CommandQueue);
            if (_bufferPool.TryRentForBackend(floatData.Length, affinity, this, out var pooled) && pooled != null)
            {
                pooled.Buffer.CopyFromHost(floatData);
                pooled.ReclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)floatData.Length * sizeof(int));
                return pooled;
            }
            if (DeviceMemoryReclaim.CollectOnPoolMiss())
            {
                DirectOpenClGpuBuffer.PendingFrees.Drain();
                if (_bufferPool.TryRentForBackend(floatData.Length, affinity, this, out pooled) && pooled != null)
                {
                    pooled.Buffer.CopyFromHost(floatData);
                    pooled.ReclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)floatData.Length * sizeof(int));
                    return pooled;
                }
            }

            var context = _context;
            int physicalCapacity = ResolvePooledAllocationCapacity(floatData.Length, sizeof(int));
            DirectOpenClBuffer buffer;
            if (physicalCapacity > floatData.Length)
            {
                try
                {
                    buffer = AllocateReclaiming(() => new DirectOpenClBuffer(context, physicalCapacity));
                    try
                    {
                        buffer.CopyFromHost(floatData);
                    }
                    catch
                    {
                        buffer.Dispose();
                        throw;
                    }
                }
                catch (GpuOutOfMemoryException)
                {
                    physicalCapacity = floatData.Length;
                    buffer = AllocateReclaiming(() => new DirectOpenClBuffer(context, floatData));
                }
            }
            else
            {
                buffer = AllocateReclaiming(() => new DirectOpenClBuffer(context, floatData));
            }
            long reclaimEpoch = DeviceMemoryReclaim.OnDeviceAllocation((long)physicalCapacity * sizeof(int));
            return new DirectOpenClGpuBuffer(buffer, ReturnOpenClBufferToPool, _memoryAccount, logicalSize: floatData.Length) { ReclaimEpoch = reclaimEpoch };
        }

        #endregion

        #region Attention Operations

        public void ScaledDotProductAttention(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
            IGpuBuffer output, IGpuBuffer? attentionWeights, IGpuBuffer? mask,
            int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal, float softcap = 0.0f,
            int numKVHeads = 0)
        {
            if (batch <= 0 || numHeads <= 0 || seqQ <= 0 || seqK <= 0 || headDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch), "Attention dimensions must be positive.");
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
            int maskMode = mask is null ? 0 : mask.Size >= weightsSize ? 2 : 1;

            if (seqQ == 1 && attentionWeights is null && mask is null &&
                TryFlashDecodeGqa(query, key, value, output, batch, numHeads, kvHeads, seqK, headDim, scale, softcap))
                return;

            var k = _kernelCache["scaled_dot_product_attention"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)query).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)key).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)value).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, attentionWeights != null ? ((DirectOpenClGpuBuffer)attentionWeights).Buffer.Handle : IntPtr.Zero);
            k.SetArg(arg++, mask != null ? ((DirectOpenClGpuBuffer)mask).Buffer.Handle : IntPtr.Zero);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, numHeads);
            k.SetArg(arg++, seqQ);
            k.SetArg(arg++, seqK);
            k.SetArg(arg++, headDim);
            k.SetArg(arg++, scale);
            k.SetArg(arg++, isCausal ? 1 : 0);
            k.SetArg(arg++, maskMode);
            k.SetArg(arg++, attentionWeights != null ? 1 : 0);
            k.SetArg(arg++, softcap);
            k.SetArg(arg++, kvHeads);

            int rows = checked(batch * numHeads * seqQ);
            k.Execute1D(rows, Math.Min(256, rows));
        }

        public void RopeInterleaved(IGpuBuffer input, IGpuBuffer cos, IGpuBuffer sin, IGpuBuffer output,
            int rows, int headDim, int seqLen, int startPosition)
        {
            if (rows <= 0 || headDim <= 0 || seqLen <= 0)
                throw new ArgumentOutOfRangeException(nameof(rows), "RoPE dimensions must be positive.");
            if ((headDim & 1) != 0)
                throw new ArgumentException("RoPE requires an even head dimension.", nameof(headDim));
            int total = checked(rows * headDim);
            if (input.Size < total || output.Size < total)
                throw new ArgumentException("RoPE input/output buffers are smaller than rows * headDim.");

            var k = _kernelCache["rope_interleaved"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)cos).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)sin).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, rows);
            k.SetArg(arg++, headDim);
            k.SetArg(arg++, seqLen);
            k.SetArg(arg++, startPosition);

            int pairs = checked(rows * (headDim / 2));
            k.Execute1D(pairs, Math.Min(256, pairs));
        }

        public void ScaledDotProductAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
            IGpuBuffer attentionWeights, IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
            int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal)
        {
            GroupedQueryAttentionBackward(gradOutput, query, key, value, attentionWeights,
                gradQuery, gradKey, gradValue, batch, numHeads, numHeads,
                seqQ, seqK, headDim, scale, 1);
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

            // FlashAttention is a memory-efficient version - for OpenCL, use tiled implementation
            var k = _kernelCache["flash_attention_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)query).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)key).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)value).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, mask != null ? ((DirectOpenClGpuBuffer)mask).Buffer.Handle : IntPtr.Zero);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, numHeads);
            k.SetArg(arg++, seqLen);
            k.SetArg(arg++, headDim);
            k.SetArg(arg++, scale);
            k.SetArg(arg++, isCausal ? 1 : 0);
            k.SetArg(arg++, mask != null ? 1 : 0);

            int localX = Math.Min(32, seqLen);
            k.Execute2D(seqLen, batch * numHeads, localX, 1);
        }

        public void FlashAttentionV2(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
            IGpuBuffer output, IGpuBuffer softmaxStats,
            int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal,
            IGpuBuffer? attentionBias = null, int biasBatchStride = 0, double dropoutRate = 0.0, ulong dropoutSeed = 0)
        {
            if (biasBatchStride < 0) throw new ArgumentOutOfRangeException(nameof(biasBatchStride), "The bias batch stride is 0 (one bias broadcast across the batch) or a positive element stride.");
            // FlashAttention V2 with online softmax and log-sum-exp statistics
            // Uses tiled computation for O(N) memory complexity
            var dropout = new Autodiff.AttentionDropout(dropoutRate, dropoutSeed);
            var k = _kernelCache["flash_attention_v2"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)query).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)key).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)value).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)softmaxStats).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, numHeads);
            k.SetArg(arg++, seqQ);
            k.SetArg(arg++, seqK);
            k.SetArg(arg++, headDim);
            k.SetArg(arg++, scale);
            k.SetArg(arg++, isCausal ? 1 : 0);

            // Attention bias parameters
            if (attentionBias is not null)
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)attentionBias).Buffer.Handle);
            else
                k.SetArg(arg++, IntPtr.Zero);
            k.SetArg(arg++, attentionBias is not null ? 1 : 0);
            k.SetArg(arg++, biasBatchStride);
            k.SetArg(arg++, dropout.Threshold);
            k.SetArg(arg++, dropout.SeedLo);
            k.SetArg(arg++, dropout.SeedHi);
            k.SetArg(arg, (float)dropout.KeepScale);

            // Each work item handles one query position
            int localX = Math.Min(64, seqQ);
            k.Execute2D(seqQ, batch * numHeads, localX, 1);
        }

        public void FlashAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
            IGpuBuffer output, IGpuBuffer softmaxStats,
            IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
            int batch, int numHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal,
            IGpuBuffer? attentionBias = null, int biasBatchStride = 0, double dropoutRate = 0.0, ulong dropoutSeed = 0)
        {
            if (biasBatchStride < 0) throw new ArgumentOutOfRangeException(nameof(biasBatchStride), "The bias batch stride is 0 (one bias broadcast across the batch) or a positive element stride.");
            var dropout = new Autodiff.AttentionDropout(dropoutRate, dropoutSeed);
            if (GpuDeterminism.IsActive)
            {
                // Issue #382: atomic_add_float scatter into gradKey/gradValue is FP-
                // non-deterministic across runs. Split into two atomic-free kernels:
                //   gradq: per (bh, qi) — writes gradQuery only
                //   gradkv: per (bh, ki, d) — accumulates gradKey/gradValue with
                //           fixed qi traversal order
                var kq = _kernelCache["flash_attention_backward_gradq_deterministic"];
                uint aq = 0;
                kq.SetArg(aq++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
                kq.SetArg(aq++, ((DirectOpenClGpuBuffer)query).Buffer.Handle);
                kq.SetArg(aq++, ((DirectOpenClGpuBuffer)key).Buffer.Handle);
                kq.SetArg(aq++, ((DirectOpenClGpuBuffer)value).Buffer.Handle);
                kq.SetArg(aq++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                kq.SetArg(aq++, ((DirectOpenClGpuBuffer)softmaxStats).Buffer.Handle);
                kq.SetArg(aq++, ((DirectOpenClGpuBuffer)gradQuery).Buffer.Handle);
                kq.SetArg(aq++, batch);
                kq.SetArg(aq++, numHeads);
                kq.SetArg(aq++, seqQ);
                kq.SetArg(aq++, seqK);
                kq.SetArg(aq++, headDim);
                kq.SetArg(aq++, scale);
                kq.SetArg(aq++, isCausal ? 1 : 0);
                if (attentionBias is not null)
                    kq.SetArg(aq++, ((DirectOpenClGpuBuffer)attentionBias).Buffer.Handle);
                else
                    kq.SetArg(aq++, IntPtr.Zero);
                kq.SetArg(aq++, attentionBias is not null ? 1 : 0);
                kq.SetArg(aq++, biasBatchStride);
                kq.SetArg(aq++, dropout.Threshold);
                kq.SetArg(aq++, dropout.SeedLo);
                kq.SetArg(aq++, dropout.SeedHi);
                kq.SetArg(aq, (float)dropout.KeepScale);

                int lqx = Math.Min(64, seqQ);
                kq.Execute2D(seqQ, batch * numHeads, lqx, 1);

                var kkv = _kernelCache["flash_attention_backward_gradkv_deterministic"];
                uint akv = 0;
                kkv.SetArg(akv++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
                kkv.SetArg(akv++, ((DirectOpenClGpuBuffer)query).Buffer.Handle);
                kkv.SetArg(akv++, ((DirectOpenClGpuBuffer)key).Buffer.Handle);
                kkv.SetArg(akv++, ((DirectOpenClGpuBuffer)value).Buffer.Handle);
                kkv.SetArg(akv++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                kkv.SetArg(akv++, ((DirectOpenClGpuBuffer)softmaxStats).Buffer.Handle);
                kkv.SetArg(akv++, ((DirectOpenClGpuBuffer)gradKey).Buffer.Handle);
                kkv.SetArg(akv++, ((DirectOpenClGpuBuffer)gradValue).Buffer.Handle);
                kkv.SetArg(akv++, batch);
                kkv.SetArg(akv++, numHeads);
                kkv.SetArg(akv++, seqQ);
                kkv.SetArg(akv++, seqK);
                kkv.SetArg(akv++, headDim);
                kkv.SetArg(akv++, scale);
                kkv.SetArg(akv++, isCausal ? 1 : 0);
                if (attentionBias is not null)
                    kkv.SetArg(akv++, ((DirectOpenClGpuBuffer)attentionBias).Buffer.Handle);
                else
                    kkv.SetArg(akv++, IntPtr.Zero);
                kkv.SetArg(akv++, attentionBias is not null ? 1 : 0);
                kkv.SetArg(akv++, biasBatchStride);
                kkv.SetArg(akv++, dropout.Threshold);
                kkv.SetArg(akv++, dropout.SeedLo);
                kkv.SetArg(akv++, dropout.SeedHi);
                kkv.SetArg(akv, (float)dropout.KeepScale);

                int lkvX = Math.Min(16, headDim);
                int lkvY = Math.Min(4, seqK);
                kkv.Execute3D(headDim, seqK, batch * numHeads, lkvX, lkvY, 1);
                return;
            }

            // FlashAttention backward with recomputation for memory efficiency
            var k = _kernelCache["flash_attention_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)query).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)key).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)value).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)softmaxStats).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradQuery).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradKey).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradValue).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, numHeads);
            k.SetArg(arg++, seqQ);
            k.SetArg(arg++, seqK);
            k.SetArg(arg++, headDim);
            k.SetArg(arg++, scale);
            k.SetArg(arg++, isCausal ? 1 : 0);

            // Attention bias parameters
            if (attentionBias is not null)
                k.SetArg(arg++, ((DirectOpenClGpuBuffer)attentionBias).Buffer.Handle);
            else
                k.SetArg(arg++, IntPtr.Zero);
            k.SetArg(arg++, attentionBias is not null ? 1 : 0);
            k.SetArg(arg++, biasBatchStride);
            k.SetArg(arg++, dropout.Threshold);
            k.SetArg(arg++, dropout.SeedLo);
            k.SetArg(arg++, dropout.SeedHi);
            k.SetArg(arg, (float)dropout.KeepScale);

            // Process in blocks
            int localX = Math.Min(64, seqQ);
            k.Execute2D(seqQ, batch * numHeads, localX, 1);
        }

        public void GroupedQueryAttention(IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
            IGpuBuffer output, IGpuBuffer? attentionWeights,
            int batch, int numQHeads, int numKVHeads, int seqQ, int seqK, int headDim, float scale, bool isCausal)
        {
            // GQA: Multiple query heads share same KV heads
            // numQHeads must be divisible by numKVHeads
            if (seqQ == 1 && attentionWeights is null &&
                TryFlashDecodeGqa(query, key, value, output, batch, numQHeads, numKVHeads, seqK, headDim, scale, 0.0f))
                return;
            var k = _kernelCache["grouped_query_attention"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)query).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)key).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)value).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, attentionWeights != null ? ((DirectOpenClGpuBuffer)attentionWeights).Buffer.Handle : IntPtr.Zero);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, numQHeads);
            k.SetArg(arg++, numKVHeads);
            k.SetArg(arg++, numQHeads / numKVHeads); // queries per KV head
            k.SetArg(arg++, seqQ);
            k.SetArg(arg++, seqK);
            k.SetArg(arg++, headDim);
            k.SetArg(arg++, scale);
            k.SetArg(arg++, isCausal ? 1 : 0);
            k.SetArg(arg++, attentionWeights != null ? 1 : 0);

            // Each work item handles one query head position
            int localX = Math.Min(16, headDim);
            int localY = Math.Min(8, seqQ);
            k.Execute3D(headDim, seqQ, batch * numQHeads, localX, localY, 1);
        }

        public void GroupedQueryAttentionBackward(IGpuBuffer gradOutput, IGpuBuffer query, IGpuBuffer key, IGpuBuffer value,
            IGpuBuffer attentionWeights,
            IGpuBuffer gradQuery, IGpuBuffer gradKey, IGpuBuffer gradValue,
            int batch, int numQHeads, int numKVHeads, int seqQ, int seqK, int headDim, float scale,
            int numQueriesPerKV)
        {
            // Validate the external head-mapping parameter before launching any kernel: the kernels divide
            // qh by numQueriesPerKV and use the result as a KV-head index, so 0/negative divides by zero and
            // a too-small value indexes KV gradients out of bounds.
            if (numQueriesPerKV <= 0)
                throw new ArgumentOutOfRangeException(nameof(numQueriesPerKV), numQueriesPerKV,
                    "numQueriesPerKV must be positive.");
            if (numQHeads <= 0 || numKVHeads <= 0)
                throw new ArgumentOutOfRangeException(nameof(numQHeads), "GQA head counts must be positive.");
            if (batch <= 0 || seqQ <= 0 || seqK <= 0 || headDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch),
                    $"GQA dimensions must be positive (batch={batch}, seqQ={seqQ}, seqK={seqK}, headDim={headDim}).");
            if ((numQHeads - 1) / numQueriesPerKV >= numKVHeads)
                throw new ArgumentException(
                    "numQueriesPerKV maps at least one query head outside the available KV head range.",
                    nameof(numQueriesPerKV));

            // The kernels must honor the SAME head mapping as the CPU reference: kvh = qh / numQueriesPerKV
            // (the explicit parameter), NOT a recomputed numQHeads/numKVHeads. For a consistent GQA config
            // these are equal, but the parity harness drives inconsistent combos (e.g. Q=K=3 heads with
            // numQueriesPerKV=2) where they differ — recomputing produced garbage gradients (#628).
            //
            // The non-deterministic backward kernel ACCUMULATES into the gradient buffers (gradQuery via +=,
            // gradKey/gradValue via atomic_add across the shared query heads). AllocateBuffer returns pooled
            // (stale) or uninitialized GPU memory — never zeroed — so without this the gradients accumulate
            // onto garbage (observed GPU-vs-CPU max_abs_err ~372). Zero them first. (The deterministic split
            // kernels write with =, so this is belt-and-suspenders for that path.)
            Fill(gradQuery, 0f, batch * numQHeads * seqQ * headDim);
            Fill(gradKey, 0f, batch * numKVHeads * seqK * headDim);
            Fill(gradValue, 0f, batch * numKVHeads * seqK * headDim);
            if (GpuDeterminism.IsActive)
            {
                // Issue #382: gradkey/gradValue scatter atomics are FP-non-deterministic;
                // split into per (bqh, qi) gradQuery and per (b, kvh, ki, d) gradKV.
                var kqg = _kernelCache["grouped_query_attention_backward_gradq_deterministic"];
                uint aqg = 0;
                kqg.SetArg(aqg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
                kqg.SetArg(aqg++, ((DirectOpenClGpuBuffer)query).Buffer.Handle);
                kqg.SetArg(aqg++, ((DirectOpenClGpuBuffer)key).Buffer.Handle);
                kqg.SetArg(aqg++, ((DirectOpenClGpuBuffer)value).Buffer.Handle);
                kqg.SetArg(aqg++, ((DirectOpenClGpuBuffer)attentionWeights).Buffer.Handle);
                kqg.SetArg(aqg++, ((DirectOpenClGpuBuffer)gradQuery).Buffer.Handle);
                kqg.SetArg(aqg++, batch);
                kqg.SetArg(aqg++, numQHeads);
                kqg.SetArg(aqg++, numKVHeads);
                kqg.SetArg(aqg++, numQueriesPerKV);
                kqg.SetArg(aqg++, seqQ);
                kqg.SetArg(aqg++, seqK);
                kqg.SetArg(aqg++, headDim);
                kqg.SetArg(aqg++, scale);
                int lqgx = Math.Min(16, headDim);
                int lqgy = Math.Min(8, seqQ);
                kqg.Execute3D(headDim, seqQ, batch * numQHeads, lqgx, lqgy, 1);

                var kkvg = _kernelCache["grouped_query_attention_backward_gradkv_deterministic"];
                uint akvg = 0;
                kkvg.SetArg(akvg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
                kkvg.SetArg(akvg++, ((DirectOpenClGpuBuffer)query).Buffer.Handle);
                kkvg.SetArg(akvg++, ((DirectOpenClGpuBuffer)key).Buffer.Handle);
                kkvg.SetArg(akvg++, ((DirectOpenClGpuBuffer)value).Buffer.Handle);
                kkvg.SetArg(akvg++, ((DirectOpenClGpuBuffer)attentionWeights).Buffer.Handle);
                kkvg.SetArg(akvg++, ((DirectOpenClGpuBuffer)gradKey).Buffer.Handle);
                kkvg.SetArg(akvg++, ((DirectOpenClGpuBuffer)gradValue).Buffer.Handle);
                kkvg.SetArg(akvg++, batch);
                kkvg.SetArg(akvg++, numQHeads);
                kkvg.SetArg(akvg++, numKVHeads);
                kkvg.SetArg(akvg++, numQueriesPerKV);
                kkvg.SetArg(akvg++, seqQ);
                kkvg.SetArg(akvg++, seqK);
                kkvg.SetArg(akvg++, headDim);
                kkvg.SetArg(akvg++, scale);
                int lkvgx = Math.Min(16, headDim);
                int lkvgy = Math.Min(4, seqK);
                kkvg.Execute3D(headDim, seqK, batch * numKVHeads, lkvgx, lkvgy, 1);
                return;
            }

            // GQA backward - accumulate gradients for K,V across shared query heads
            var k = _kernelCache["grouped_query_attention_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)query).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)key).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)value).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)attentionWeights).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradQuery).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradKey).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradValue).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, numQHeads);
            k.SetArg(arg++, numKVHeads);
            k.SetArg(arg++, numQueriesPerKV);
            k.SetArg(arg++, seqQ);
            k.SetArg(arg++, seqK);
            k.SetArg(arg++, headDim);
            k.SetArg(arg++, scale);

            int localX = Math.Min(16, headDim);
            int localY = Math.Min(8, seqQ);
            k.Execute3D(headDim, seqQ, batch * numQHeads, localX, localY, 1);
        }

        #endregion

        #region Transpose and Reshape Operations

        public void Transpose(IGpuBuffer A, IGpuBuffer B, int rows, int cols)
        {
            var k = _kernelCache["transpose2d"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, rows);
            k.SetArg(arg++, cols);

            int localX = Math.Min(16, cols);
            int localY = Math.Min(16, rows);
            k.Execute2D(cols, rows, localX, localY);
        }

        public void BatchedTranspose(IGpuBuffer A, IGpuBuffer B, int batch, int rows, int cols)
        {
            var k = _kernelCache["batched_transpose"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, batch);
            k.SetArg(arg++, rows);
            k.SetArg(arg++, cols);

            int localX = Math.Min(16, cols);
            int localY = Math.Min(16, rows);
            k.Execute3D(cols, rows, batch, localX, localY, 1);
        }

        public void Permute(IGpuBuffer input, IGpuBuffer output, int[] shape, int[] permutation)
        {
            if (shape is null) throw new ArgumentNullException(nameof(shape));
            if (permutation is null) throw new ArgumentNullException(nameof(permutation));
            if (shape.Length == 0 || permutation.Length != shape.Length)
                throw new ArgumentException("Shape and permutation must have the same non-zero rank.", nameof(permutation));

            if (shape.Length == 2 && permutation[0] == 1 && permutation[1] == 0)
            {
                Transpose(input, output, shape[0], shape[1]);
                return;
            }

            bool[] seen = new bool[shape.Length];
            int totalSize = 1;
            for (int i = 0; i < shape.Length; i++)
            {
                if (shape[i] < 0) throw new ArgumentOutOfRangeException(nameof(shape), "Shape dimensions cannot be negative.");
                if ((uint)permutation[i] >= (uint)shape.Length || seen[permutation[i]])
                    throw new ArgumentException("Permutation must contain each axis exactly once.", nameof(permutation));
                seen[permutation[i]] = true;
                totalSize = checked(totalSize * shape[i]);
            }
            if (totalSize == 0) return;

            int[] strides = new int[shape.Length];
            int[] permutedShape = new int[shape.Length];
            int[] permutedStrides = new int[shape.Length];

            strides[shape.Length - 1] = 1;
            for (int i = shape.Length - 2; i >= 0; i--)
                strides[i] = strides[i + 1] * shape[i + 1];

            for (int i = 0; i < shape.Length; i++)
                permutedShape[i] = shape[permutation[i]];

            permutedStrides[shape.Length - 1] = 1;
            for (int i = shape.Length - 2; i >= 0; i--)
                permutedStrides[i] = permutedStrides[i + 1] * permutedShape[i + 1];

            // The tables depend only on the shape and permutation, which a training step repeats every step: cached,
            // so a warm step uploads nothing (each call uploaded three small tables: 12 of a Transformer step's 22
            // host/device crossings).
            var inputStridesBuffer = ConstantIntTable(strides);
            var outputStridesBuffer = ConstantIntTable(permutedStrides);
            var permutationBuffer = ConstantIntTable(permutation);
            var kernel = _kernelCache["permute_general"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(2, ((DirectOpenClGpuBuffer)inputStridesBuffer).Buffer.Handle);
            kernel.SetArg(3, ((DirectOpenClGpuBuffer)outputStridesBuffer).Buffer.Handle);
            kernel.SetArg(4, ((DirectOpenClGpuBuffer)permutationBuffer).Buffer.Handle);
            kernel.SetArg(5, shape.Length);
            kernel.SetArg(6, totalSize);
            kernel.Execute1D(totalSize, CalculateOptimalWorkGroupSize1D(totalSize));
        }

        public void Copy(IGpuBuffer source, IGpuBuffer destination, int size)
        {
            Copy(source, 0, destination, 0, size);
        }

        public void PixelShuffle(IGpuBuffer input, IGpuBuffer output,
            int batch, int channels, int inH, int inW, int scale)
        {
            int total = checked(batch * channels * inH * scale * inW * scale);
            var kernel = _kernelCache["pixel_shuffle"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(2, batch);
            kernel.SetArg(3, channels);
            kernel.SetArg(4, inH);
            kernel.SetArg(5, inW);
            kernel.SetArg(6, scale);
            kernel.Execute1D(total, CalculateOptimalWorkGroupSize1D(total));
        }

        public void PixelShuffleBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput,
            int batch, int channels, int inH, int inW, int scale)
        {
            int total = checked(batch * channels * scale * scale * inH * inW);
            var kernel = _kernelCache["pixel_shuffle_backward"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            kernel.SetArg(2, batch);
            kernel.SetArg(3, channels);
            kernel.SetArg(4, inH);
            kernel.SetArg(5, inW);
            kernel.SetArg(6, scale);
            kernel.Execute1D(total, CalculateOptimalWorkGroupSize1D(total));
        }

        public void Fill(IGpuBuffer buffer, float value, int size)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (size <= 0) return;
            var kernel = _kernelCache["fill_buffer"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)buffer).Buffer.Handle);
            kernel.SetArg(1, value);
            kernel.SetArg(2, size);
            kernel.Execute1D(size, CalculateOptimalWorkGroupSize1D(size));
        }

        /// <inheritdoc/>
        public void Copy2DStrided(IGpuBuffer source, IGpuBuffer destination, int numRows, int srcCols, int destTotalCols, int destColOffset)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            if (numRows <= 0 || srcCols <= 0) return;
            // Groups run along one row (a concatenation's rows are whole images, each one contiguous run), four columns per
            // work item where every row starts 16-byte aligned.
            bool vector = (srcCols & 3) == 0 && (destTotalCols & 3) == 0 && (destColOffset & 3) == 0
                && _kernelCache.ContainsKey("copy_2d_strided4");
            var kernel = _kernelCache[vector ? "copy_2d_strided4" : "copy_2d_strided"];
            var bufferSrc = ((DirectOpenClGpuBuffer)source).Buffer;
            var bufferDst = ((DirectOpenClGpuBuffer)destination).Buffer;

            kernel.SetArg(0, bufferSrc.Handle);
            kernel.SetArg(1, bufferDst.Handle);
            kernel.SetArg(2, numRows);
            kernel.SetArg(3, srcCols);
            kernel.SetArg(4, destTotalCols);
            kernel.SetArg(5, destColOffset);

            int columns = vector ? srcCols / 4 : srcCols;
            int local = (int)Math.Min(256UL, Math.Max(1UL, _maxWorkGroupSize));
            local = Math.Min(local, RoundUpToMultiple(columns, 64));
            kernel.Execute2D(RoundUpToMultiple(columns, local), numRows, local, 1);
        }

        /// <inheritdoc/>
        public void NearestNeighborUpsample(IGpuBuffer input, IGpuBuffer output, int batchChannels, int height, int width, int scaleFactor)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            if (!_kernelCache.TryGetValue("nearest_neighbor_upsample", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: nearest_neighbor_upsample");

            var bufferIn = ((DirectOpenClGpuBuffer)input).Buffer;
            var bufferOut = ((DirectOpenClGpuBuffer)output).Buffer;

            int outHeight = height * scaleFactor;
            int outWidth = width * scaleFactor;
            int outputSize = batchChannels * outHeight * outWidth;

            kernel.SetArg(0, bufferIn.Handle);
            kernel.SetArg(1, bufferOut.Handle);
            kernel.SetArg(2, batchChannels);
            kernel.SetArg(3, height);
            kernel.SetArg(4, width);
            kernel.SetArg(5, scaleFactor);
            kernel.SetArg(6, outputSize);

            kernel.Execute1D(outputSize, Math.Min(256, outputSize));
        }

        /// <inheritdoc/>
        public void NearestNeighborUpsampleBackward(IGpuBuffer gradOutput, IGpuBuffer gradInput, int batchChannels, int height, int width, int scaleFactor)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");

            if (!_kernelCache.TryGetValue("nearest_neighbor_upsample_backward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: nearest_neighbor_upsample_backward");

            int inputSize = batchChannels * height * width;

            // Kernel iterates over input elements, accumulating from scaleFactor x scaleFactor output regions
            // No zeroing needed - kernel writes directly (not +=)
            var bufferIn = ((DirectOpenClGpuBuffer)gradOutput).Buffer;
            var bufferOut = ((DirectOpenClGpuBuffer)gradInput).Buffer;

            kernel.SetArg(0, bufferIn.Handle);
            kernel.SetArg(1, bufferOut.Handle);
            kernel.SetArg(2, batchChannels);
            kernel.SetArg(3, height);
            kernel.SetArg(4, width);
            kernel.SetArg(5, scaleFactor);
            kernel.SetArg(6, inputSize);

            kernel.Execute1D(inputSize, Math.Min(256, inputSize));
        }

        #endregion

        #region Activation Gradient Operations

        public void ReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["relu_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void SigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["sigmoid_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void TanhBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["tanh_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void GeluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["gelu_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void SoftmaxBackward(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer gradInput, int batchSize, int features)
        {
            // Registry dispatch (#1114): the established kernel or a generated row variant, chosen per shape class.
            if (batchSize > 0 && features > 0
                && SoftmaxBackwardSlot.TryExecute(RowShape(batchSize, features),
                    new TunedSoftmaxBackwardArgs(gradOutput, output, gradInput, batchSize, features)))
                return;
            SoftmaxBackwardReference(gradOutput, output, gradInput, batchSize, features);
        }

        public void LeakyRelu(IGpuBuffer A, IGpuBuffer B, float alpha, int size)
        {
            var k = _kernelCache["leaky_relu_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, alpha);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void LeakyReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float alpha, int size)
        {
            var k = _kernelCache["leaky_relu_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, alpha);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Elu(IGpuBuffer A, IGpuBuffer B, float alpha, int size)
        {
            var k = _kernelCache["elu_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, alpha);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void EluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer output, IGpuBuffer gradInput, float alpha, int size)
        {
            var k = _kernelCache["elu_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, alpha);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Swish(IGpuBuffer A, IGpuBuffer B, int size)
        {
            var k = _kernelCache["swish_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void SwishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["swish_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Silu(IGpuBuffer A, IGpuBuffer B, int size)
        {
            var k = _kernelCache["silu_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Mish(IGpuBuffer A, IGpuBuffer B, int size)
        {
            var k = _kernelCache["mish_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Softplus(IGpuBuffer A, IGpuBuffer B, int size)
        {
            var k = _kernelCache["softplus_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Hardswish(IGpuBuffer A, IGpuBuffer B, int size)
        {
            var k = _kernelCache["hardswish_forward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Selu(IGpuBuffer A, IGpuBuffer B, float alpha, float scale, int size)
        {
            // #775: the registered kernel is "selu" (was the unregistered "selu_forward" -> silent CPU
            // fallback). SELU has FIXED constants by definition, and the "selu" kernel hardcodes exactly
            // the standard scale/alpha every caller passes, so it takes (input, output, size) only — the
            // alpha/scale params are redundant here and intentionally not forwarded.
            _ = alpha; _ = scale;
            var k = _kernelCache["selu"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Hardsigmoid(IGpuBuffer A, IGpuBuffer B, int size)
        {
            var k = _kernelCache["hardsigmoid"]; // #775: kernel is registered as "hardsigmoid" (was silent CPU fallback)
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Hardtanh(IGpuBuffer A, IGpuBuffer B, float minVal, float maxVal, int size)
        {
            var k = _kernelCache["hardtanh"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, minVal);
            k.SetArg(arg++, maxVal);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // SiLU backward uses SwishBackward since they're mathematically equivalent
        public void SiluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        {
            SwishBackward(gradOutput, input, gradInput, size);
        }

        public void MishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["mish_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void SoftplusBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["softplus_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void HardswishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["hardswish_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void SeluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float alpha, float scale, int size)
        {
            // #775: the selu_backward kernel hardcodes the SELU constants and takes 4 args
            // (gradOutput, input, gradInput, size) — NOT alpha/scale. Setting those extra args wrote
            // alpha's bits into `size` and hit an invalid arg index (threw), so this was routed to base.
            var k = _kernelCache["selu_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void HardsigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["hardsigmoid_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void HardtanhBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float minVal, float maxVal, int size)
        {
            var k = _kernelCache["hardtanh_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, minVal);
            k.SetArg(arg++, maxVal);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Relu6(IGpuBuffer A, IGpuBuffer B, int size)
        {
            var k = _kernelCache["relu6"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void Relu6Backward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["relu6_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void PRelu(IGpuBuffer input, IGpuBuffer alpha, IGpuBuffer output, int size, int alphaSize)
        {
            var k = _kernelCache["prelu"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)alpha).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, size);
            k.SetArg(arg++, alphaSize);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void PReluBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer alpha, IGpuBuffer gradInput, int size, int alphaSize)
        {
            var k = _kernelCache["prelu_backward_input"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)alpha).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);
            k.SetArg(arg++, alphaSize);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void PReluBackwardAlpha(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradAlpha, int size, int alphaSize)
        {
            var k = _kernelCache["prelu_backward_alpha"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradAlpha).Buffer.Handle);
            k.SetArg(arg++, size);
            k.SetArg(arg++, alphaSize);
            k.Execute1D(alphaSize, Math.Min(256, alphaSize));
        }

        public void RRelu(IGpuBuffer input, IGpuBuffer noise, IGpuBuffer output, int size)
        {
            var k = _kernelCache["rrelu"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)noise).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void RReluBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer noise, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["rrelu_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)noise).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void SoftShrink(IGpuBuffer input, IGpuBuffer output, float lambda, int size)
        {
            if (!_kernelCache.TryGetValue("soft_shrink_forward", out var k))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: soft_shrink_forward");
            k.SetArg(0, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(2, lambda);
            k.SetArg(3, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void Threshold(IGpuBuffer input, IGpuBuffer output, float threshold, float value, int size)
        {
            var k = _kernelCache["threshold_forward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, threshold);
            k.SetArg(arg++, value);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void ThresholdBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, float threshold, int size)
        {
            var k = _kernelCache["threshold_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, threshold);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void ReciprocalBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["reciprocal_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void VarBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer mean, IGpuBuffer gradInput, int outerSize, int reduceSize)
        {
            var k = _kernelCache["var_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)mean).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, outerSize); k.SetArg(arg++, reduceSize);
            k.Execute1D(outerSize * reduceSize, Math.Max(1, Math.Min(256, outerSize * reduceSize)));
        }

        public void StdBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer mean, IGpuBuffer std, IGpuBuffer gradInput, int outerSize, int reduceSize)
        {
            var k = _kernelCache["std_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)mean).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)std).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, outerSize); k.SetArg(arg++, reduceSize);
            k.Execute1D(outerSize * reduceSize, Math.Max(1, Math.Min(256, outerSize * reduceSize)));
        }

        public void MaskedFillBackward(IGpuBuffer gradOutput, IGpuBuffer mask, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["masked_fill_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)mask).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void WhereBackward(IGpuBuffer gradOutput, IGpuBuffer condition, IGpuBuffer gradX, IGpuBuffer gradY, int size)
        {
            var k = _kernelCache["where_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)condition).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradX).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradY).Buffer.Handle);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void NormBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer norm, IGpuBuffer gradInput, int outerSize, int reduceSize)
        {
            var k = _kernelCache["norm_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)norm).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, outerSize); k.SetArg(arg++, reduceSize);
            k.Execute1D(outerSize * reduceSize, Math.Max(1, Math.Min(256, outerSize * reduceSize)));
        }

        public void LogSumExpBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer lse, IGpuBuffer gradInput, int outerSize, int reduceSize)
        {
            var k = _kernelCache["logsumexp_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)lse).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, outerSize); k.SetArg(arg++, reduceSize);
            k.Execute1D(outerSize * reduceSize, Math.Max(1, Math.Min(256, outerSize * reduceSize)));
        }

        public void AvgPool1D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride)
        {
            var k = _kernelCache["avg_pool1d"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch); k.SetArg(arg++, channels);
            k.SetArg(arg++, inLength); k.SetArg(arg++, outLength);
            k.SetArg(arg++, kernelSize); k.SetArg(arg++, stride);
            k.Execute1D(batch * channels * outLength, Math.Max(1, Math.Min(256, batch * channels * outLength)));
        }

        public void MaxPool1D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride)
        {
            var k = _kernelCache["max_pool1d"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch); k.SetArg(arg++, channels);
            k.SetArg(arg++, inLength); k.SetArg(arg++, outLength);
            k.SetArg(arg++, kernelSize); k.SetArg(arg++, stride);
            k.Execute1D(batch * channels * outLength, Math.Max(1, Math.Min(256, batch * channels * outLength)));
        }

        public void BilinearUpsample2D(IGpuBuffer input, IGpuBuffer output, int batch, int channels, int inH, int inW, int outH, int outW)
        {
            var k = _kernelCache["bilinear_upsample2d"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batch); k.SetArg(arg++, channels);
            k.SetArg(arg++, inH); k.SetArg(arg++, inW);
            k.SetArg(arg++, outH); k.SetArg(arg++, outW);
            k.Execute1D(batch * channels * outH * outW, Math.Max(1, Math.Min(256, batch * channels * outH * outW)));
        }

        public void ScatterMean(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output, IGpuBuffer counts, int sourceSize, int outputSize, int featureSize)
        {
            // Initialize output and counts to zero before accumulation
            Fill(output, 0f, outputSize * featureSize);
            Fill(counts, 0f, outputSize);

            if (GpuDeterminism.IsActive)
            {
                // Issue #382: atomic accumulation is FP-non-deterministic across runs;
                // dispatch to the variant that pins one work-item per (dstRow, col)
                // and scans source rows in fixed order.
                var k1d = _kernelCache["scatter_mean_deterministic"]; uint a1d = 0;
                k1d.SetArg(a1d++, ((DirectOpenClGpuBuffer)source).Buffer.Handle);
                k1d.SetArg(a1d++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
                k1d.SetArg(a1d++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                k1d.SetArg(a1d++, ((DirectOpenClGpuBuffer)counts).Buffer.Handle);
                k1d.SetArg(a1d++, sourceSize);
                k1d.SetArg(a1d++, outputSize);
                k1d.SetArg(a1d++, featureSize);
                int lDx = Math.Min(8, outputSize);
                int lDy = Math.Min(16, featureSize);
                k1d.Execute2D(outputSize, featureSize, lDx, lDy);
            }
            else
            {
                var k1 = _kernelCache["scatter_mean"]; uint arg1 = 0;
                k1.SetArg(arg1++, ((DirectOpenClGpuBuffer)source).Buffer.Handle);
                k1.SetArg(arg1++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
                k1.SetArg(arg1++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
                k1.SetArg(arg1++, ((DirectOpenClGpuBuffer)counts).Buffer.Handle);
                k1.SetArg(arg1++, sourceSize); k1.SetArg(arg1++, featureSize); k1.SetArg(arg1++, outputSize);
                k1.Execute1D(sourceSize, Math.Min(256, sourceSize));
            }

            // scatter_mean_divide expects flat output element count (kernel guards
            // `idx < outputSize` and indexes `output[idx]`), so pass outputSize *
            // featureSize as the flat element count. Pre-existing bug surfaced
            // by PR #390 review: prior code passed row count and dispatched only
            // `outputSize` work-items, normalizing just the first row.
            int outputFlat = outputSize * featureSize;
            var k2 = _kernelCache["scatter_mean_divide"]; uint arg2 = 0;
            k2.SetArg(arg2++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k2.SetArg(arg2++, ((DirectOpenClGpuBuffer)counts).Buffer.Handle);
            k2.SetArg(arg2++, outputFlat); k2.SetArg(arg2++, featureSize);
            k2.Execute1D(outputFlat, Math.Min(256, outputFlat));
        }

        public void L1Loss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numFeatures)
        {
            var k = _kernelCache["l1_loss"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)loss).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, numFeatures);
            k.Execute1D(batchSize, Math.Min(256, batchSize));
        }

        public void HuberLoss(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numFeatures, float delta)
        {
            if (batchSize <= 0 || numFeatures <= 0) return;
            const int localSize = 256;
            var k = _kernelCache["huber_loss"];
            if (_maxWorkGroupSize < localSize || (k.MaxWorkGroupSize != 0 && k.MaxWorkGroupSize < localSize))
                throw new GpuCapabilityUnavailableException($"OpenCL kernel 'huber_loss' requires work-group size {localSize}, but device/kernel limit is {Math.Min(_maxWorkGroupSize, k.MaxWorkGroupSize == 0 ? _maxWorkGroupSize : k.MaxWorkGroupSize)}.");
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)loss).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, numFeatures);
            k.SetArg(arg++, delta);
            k.Execute1D(checked((long)batchSize * localSize), localSize);
        }

        public void BceWithLogitsLoss(IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer loss, int size)
        {
            var k = _kernelCache["bce_with_logits_loss"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)logits).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)loss).Buffer.Handle);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void NllLoss(IGpuBuffer logProbs, IGpuBuffer targets, IGpuBuffer loss, int batchSize, int numClasses)
        {
            var k = _kernelCache["nll_loss"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)logProbs).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)loss).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, numClasses);
            k.Execute1D(batchSize, Math.Min(256, batchSize));
        }

        public void KlDivLoss(IGpuBuffer input, IGpuBuffer target, IGpuBuffer loss, int size)
        {
            var k = _kernelCache["kl_div_loss"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)target).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)loss).Buffer.Handle);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void MseLossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN)
        {
            var k = _kernelCache["mse_loss_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);
            k.SetArg(arg++, invN);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void L1LossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN)
        {
            var k = _kernelCache["l1_loss_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);
            k.SetArg(arg++, invN);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void HuberLossBackward(IGpuBuffer gradOutput, IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN, float delta)
        {
            var k = _kernelCache["huber_loss_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);
            k.SetArg(arg++, invN);
            k.SetArg(arg++, delta);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void BceWithLogitsBackward(IGpuBuffer gradOutput, IGpuBuffer logits, IGpuBuffer targets, IGpuBuffer gradInput, int size, float invN)
        {
            var k = _kernelCache["bce_with_logits_backward"]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)logits).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);
            k.SetArg(arg++, invN);
            k.Execute1D(size, Math.Min(256, size));
        }

        #endregion

        #region StopGradient, Fused Linear, and IoU Operations

        public void FusedLinearReLU(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearOcl("fused_linear_relu", input, weight, bias, output, batchSize, inFeatures, outFeatures); }
        public void FusedLinearSigmoid(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearOcl("fused_linear_sigmoid", input, weight, bias, output, batchSize, inFeatures, outFeatures); }
        public void FusedLinearTanh(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearOcl("fused_linear_tanh", input, weight, bias, output, batchSize, inFeatures, outFeatures); }
        public void FusedLinearGELU(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearOcl("fused_linear_gelu", input, weight, bias, output, batchSize, inFeatures, outFeatures); }
        public void FusedLinearSwish(IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearOcl("fused_linear_swish", input, weight, bias, output, batchSize, inFeatures, outFeatures); }
        public void FusedLinearReLUBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearBackwardOcl("fused_linear_relu_backward_grad_input", gradOutput, input, weight, preActivation, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures, 0); }
        public void FusedLinearSigmoidBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer output, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearBackwardOcl("fused_linear_sigmoid_backward_grad_input", gradOutput, input, weight, output, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures, 1); }
        public void FusedLinearTanhBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer output, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearBackwardOcl("fused_linear_tanh_backward_grad_input", gradOutput, input, weight, output, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures, 2); }
        public void FusedLinearGELUBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearBackwardOcl("fused_linear_gelu_backward_grad_input", gradOutput, input, weight, preActivation, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures, 3); }
        public void FusedLinearSwishBackward(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer preActivation, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures) { LaunchFusedLinearBackwardOcl("fused_linear_swish_backward_grad_input", gradOutput, input, weight, preActivation, gradInput, gradWeight, gradBias, batchSize, inFeatures, outFeatures, 4); }
        public void IoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) { LaunchIoUOcl("iou_loss", predicted, target, loss, numBoxes); }
        public void GIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) { LaunchIoUOcl("giou_loss", predicted, target, loss, numBoxes); }
        public void DIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) { LaunchIoUOcl("diou_loss", predicted, target, loss, numBoxes); }
        public void CIoULoss(IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes) { LaunchIoUOcl("ciou_loss", predicted, target, loss, numBoxes); }
        public void IoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) { LaunchIoUBackwardOcl("iou_loss_backward", gradOutput, predicted, target, gradPredicted, numBoxes); }
        public void GIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) { LaunchIoUBackwardOcl("giou_loss_backward", gradOutput, predicted, target, gradPredicted, numBoxes); }
        public void DIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) { LaunchIoUBackwardOcl("diou_loss_backward", gradOutput, predicted, target, gradPredicted, numBoxes); }
        public void CIoULossBackward(IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes) { LaunchIoUBackwardOcl("ciou_loss_backward", gradOutput, predicted, target, gradPredicted, numBoxes); }

        private void LaunchFusedLinearOcl(string name, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer output, int batchSize, int inFeatures, int outFeatures)
        {
            var k = _kernelCache[name]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weight).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)bias).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, inFeatures);
            k.SetArg(arg++, outFeatures);
            int total = batchSize * outFeatures;
            k.Execute1D(total, Math.Min(256, total));
        }

        private void LaunchFusedLinearBackwardOcl(string gradInputKernel, IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weight, IGpuBuffer saved, IGpuBuffer gradInput, IGpuBuffer gradWeight, IGpuBuffer gradBias, int batchSize, int inFeatures, int outFeatures, int activationType)
        {
            // Grad input
            var k = _kernelCache[gradInputKernel]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)weight).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)saved).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, inFeatures);
            k.SetArg(arg++, outFeatures);
            int totalIn = batchSize * inFeatures;
            k.Execute1D(totalIn, Math.Min(256, totalIn));

            // Weight grad
            var wk = _kernelCache["fused_linear_weight_grad"]; arg = 0;
            wk.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            wk.SetArg(arg++, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            wk.SetArg(arg++, ((DirectOpenClGpuBuffer)saved).Buffer.Handle);
            wk.SetArg(arg++, ((DirectOpenClGpuBuffer)gradWeight).Buffer.Handle);
            wk.SetArg(arg++, batchSize);
            wk.SetArg(arg++, inFeatures);
            wk.SetArg(arg++, outFeatures);
            wk.SetArg(arg++, activationType);
            int totalW = inFeatures * outFeatures;
            wk.Execute1D(totalW, Math.Min(256, totalW));

            // Bias grad
            var bk = _kernelCache["fused_linear_bias_grad"]; arg = 0;
            bk.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            bk.SetArg(arg++, ((DirectOpenClGpuBuffer)saved).Buffer.Handle);
            bk.SetArg(arg++, ((DirectOpenClGpuBuffer)gradBias).Buffer.Handle);
            bk.SetArg(arg++, batchSize);
            bk.SetArg(arg++, outFeatures);
            bk.SetArg(arg++, activationType);
            bk.Execute1D(outFeatures, Math.Min(256, outFeatures));
        }

        private void LaunchIoUOcl(string name, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer loss, int numBoxes)
        {
            if (numBoxes <= 0) return;
            var k = _kernelCache[name]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predicted).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)target).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)loss).Buffer.Handle);
            k.SetArg(arg++, numBoxes);
            k.Execute1D(numBoxes, Math.Min(256, numBoxes));
        }

        private void LaunchIoUBackwardOcl(string name, IGpuBuffer gradOutput, IGpuBuffer predicted, IGpuBuffer target, IGpuBuffer gradPredicted, int numBoxes)
        {
            if (numBoxes <= 0) return;
            var k = _kernelCache[name]; uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predicted).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)target).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradPredicted).Buffer.Handle);
            k.SetArg(arg++, numBoxes);
            k.Execute1D(numBoxes, Math.Min(256, numBoxes));
        }

        #endregion

        #region Loss Function Operations

        public float CrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int batchSize, int numClasses)
        {
            // Allocate output buffer for per-sample losses
            using var lossBuffer = AllocateBuffer(batchSize);

            var k = _kernelCache["cross_entropy_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)lossBuffer).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, numClasses);

            k.Execute1D(batchSize, Math.Min(64, batchSize));
            _context?.Finish();

            return Sum(lossBuffer, batchSize) / batchSize;
        }

        public void CrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int batchSize, int numClasses)
        {
            if (batchSize <= 0 || numClasses <= 0) return;
            const int localSize = 256;
            var k = _kernelCache["cross_entropy_backward"];
            if (_maxWorkGroupSize < localSize || (k.MaxWorkGroupSize != 0 && k.MaxWorkGroupSize < localSize))
                throw new GpuCapabilityUnavailableException($"OpenCL kernel 'cross_entropy_backward' requires work-group size {localSize}, but device/kernel limit is {Math.Min(_maxWorkGroupSize, k.MaxWorkGroupSize == 0 ? _maxWorkGroupSize : k.MaxWorkGroupSize)}.");
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, numClasses);

            // 1 workgroup (256 threads) per batch row: O(batchSize * numClasses).
            k.Execute1D(checked((long)batchSize * localSize), localSize);
        }

        public float BinaryCrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        {
            using var lossBuffer = AllocateBuffer(size);

            var k = _kernelCache["bce_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)lossBuffer).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
            _context?.Finish();

            return Sum(lossBuffer, size) / size;
        }

        public void BinaryCrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["bce_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public float MseLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        {
            using var lossBuffer = AllocateBuffer(size);

            var k = _kernelCache["mse_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)lossBuffer).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
            _context?.Finish();

            return Sum(lossBuffer, size) / size;
        }

        public void MseBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        {
            var k = _kernelCache["mse_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public float SmoothL1Loss(IGpuBuffer predictions, IGpuBuffer targets, int size, float beta)
        {
            using var lossBuffer = AllocateBuffer(size);

            var k = _kernelCache["smooth_l1_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)lossBuffer).Buffer.Handle);
            k.SetArg(arg++, size);
            k.SetArg(arg++, beta);

            k.Execute1D(size, Math.Min(256, size));
            _context?.Finish();

            return Sum(lossBuffer, size) / size;
        }

        public void SmoothL1Backward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float beta)
        {
            var k = _kernelCache["smooth_l1_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);
            k.SetArg(arg++, beta);

            k.Execute1D(size, Math.Min(256, size));
        }

        public float TripletLoss(IGpuBuffer anchor, IGpuBuffer positive, IGpuBuffer negative, int batchSize, int embeddingDim, float margin)
        {
            if (anchor is null) throw new ArgumentNullException(nameof(anchor));
            if (positive is null) throw new ArgumentNullException(nameof(positive));
            if (negative is null) throw new ArgumentNullException(nameof(negative));
            if (batchSize <= 0) throw new ArgumentOutOfRangeException(nameof(batchSize), "Batch size must be positive.");
            if (embeddingDim <= 0) throw new ArgumentOutOfRangeException(nameof(embeddingDim), "Embedding dimension must be positive.");

            using var lossBuffer = AllocateBuffer(batchSize);

            var k = _kernelCache["triplet_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)anchor).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)positive).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)negative).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)lossBuffer).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, embeddingDim);
            k.SetArg(arg++, margin);

            k.Execute1D(batchSize, Math.Min(256, batchSize));
            _context?.Finish();

            return Sum(lossBuffer, batchSize) / batchSize;
        }

        public void TripletLossBackward(IGpuBuffer anchor, IGpuBuffer positive, IGpuBuffer negative,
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

            var k = _kernelCache["triplet_loss_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)anchor).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)positive).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)negative).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradAnchor).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradPositive).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradNegative).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, embeddingDim);
            k.SetArg(arg++, margin);

            k.Execute1D(batchSize, Math.Min(256, batchSize));
        }

        // Huber Loss
        public float HuberLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float delta)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            // The per-element form (predicted, actual, output, delta, size); huber_loss is the per-row mean.
            var k = _kernelCache["huber_loss_elementwise"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, delta);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void HuberBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float delta)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["huber_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, delta);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Focal Loss
        public float FocalLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float alpha, float gamma)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["focal_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, alpha);
            k.SetArg(arg++, gamma);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void FocalBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float alpha, float gamma)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["focal_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, alpha);
            k.SetArg(arg++, gamma);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // MAE Loss
        public float MaeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["mae_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void MaeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["mae_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Log-Cosh Loss
        public float LogCoshLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["log_cosh_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void LogCoshBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["log_cosh_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Quantile Loss
        public float QuantileLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float quantile)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["quantile_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, quantile);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void QuantileBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float quantile)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["quantile_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, quantile);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Hinge Loss
        public float HingeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["hinge_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void HingeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["hinge_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Squared Hinge Loss
        public float SquaredHingeLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["squared_hinge_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void SquaredHingeBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["squared_hinge_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Poisson Loss
        public float PoissonLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["poisson_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void PoissonBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["poisson_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Exponential Loss
        public float ExponentialLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["exponential_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void ExponentialBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["exponential_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Modified Huber Loss
        public float ModifiedHuberLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["modified_huber_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void ModifiedHuberBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["modified_huber_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Categorical Cross-Entropy Loss
        public float CategoricalCrossEntropyLoss(IGpuBuffer predictions, IGpuBuffer targets, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["categorical_cross_entropy_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void CategoricalCrossEntropyBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["categorical_cross_entropy_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Charbonnier Loss
        public float CharbonnierLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float epsilon)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["charbonnier_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void CharbonnierBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float epsilon)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["charbonnier_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Elastic Net Loss
        public float ElasticNetLoss(IGpuBuffer predictions, IGpuBuffer targets, int size, float l1Weight, float l2Weight)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));

            using var outputBuffer = AllocateBuffer(size);

            var k = _kernelCache["elastic_net_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, l1Weight);
            k.SetArg(arg++, l2Weight);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));

            return Sum(outputBuffer, size) / size;
        }

        public void ElasticNetBackward(IGpuBuffer predictions, IGpuBuffer targets, IGpuBuffer gradInput, int size, float l1Weight, float l2Weight)
        {
            if (predictions is null) throw new ArgumentNullException(nameof(predictions));
            if (targets is null) throw new ArgumentNullException(nameof(targets));
            if (gradInput is null) throw new ArgumentNullException(nameof(gradInput));

            var k = _kernelCache["elastic_net_gradient"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)predictions).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)targets).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            k.SetArg(arg++, l1Weight);
            k.SetArg(arg++, l2Weight);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        // Contrastive Loss
        public float ContrastiveLoss(IGpuBuffer anchor, IGpuBuffer other, IGpuBuffer labels, int batchSize, int embeddingDim, float margin)
        {
            if (anchor is null) throw new ArgumentNullException(nameof(anchor));
            if (other is null) throw new ArgumentNullException(nameof(other));
            if (labels is null) throw new ArgumentNullException(nameof(labels));

            using var outputBuffer = AllocateBuffer(batchSize);

            var k = _kernelCache["contrastive_loss"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)anchor).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)other).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)labels).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)outputBuffer).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, embeddingDim);
            k.SetArg(arg++, margin);

            k.Execute1D(batchSize, Math.Min(256, batchSize));

            return Sum(outputBuffer, batchSize) / batchSize;
        }

        public void ContrastiveBackward(IGpuBuffer anchor, IGpuBuffer other, IGpuBuffer labels,
            IGpuBuffer gradAnchor, IGpuBuffer gradOther,
            int batchSize, int embeddingDim, float margin)
        {
            if (anchor is null) throw new ArgumentNullException(nameof(anchor));
            if (other is null) throw new ArgumentNullException(nameof(other));
            if (labels is null) throw new ArgumentNullException(nameof(labels));
            if (gradAnchor is null) throw new ArgumentNullException(nameof(gradAnchor));
            if (gradOther is null) throw new ArgumentNullException(nameof(gradOther));

            var k = _kernelCache["contrastive_loss_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)anchor).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)other).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)labels).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradAnchor).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOther).Buffer.Handle);
            k.SetArg(arg++, batchSize);
            k.SetArg(arg++, embeddingDim);
            k.SetArg(arg++, margin);

            k.Execute1D(batchSize, Math.Min(256, batchSize));   // one work-item per batch row
        }

        #endregion

        #region Gradient Clipping and Utility Operations

        public void Clamp(IGpuBuffer A, IGpuBuffer B, float min, float max, int size)
        {
            var k = _kernelCache["clamp_values"]; // #775: kernel is registered as "clamp_values" (was silent CPU fallback)
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, min);
            k.SetArg(arg++, max);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public float L2Norm(IGpuBuffer A, int size)
        {
            using var squaredBuffer = AllocateBuffer(size);

            var k = _kernelCache["l2_norm_squared"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)squaredBuffer).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
            _context?.Finish();

            return (float)Math.Sqrt(Sum(squaredBuffer, size));
        }

        public void ClipByValue(IGpuBuffer A, IGpuBuffer B, float clipValue, int size)
        {
            Clamp(A, B, -clipValue, clipValue, size);
        }

        public void ClipByNorm(IGpuBuffer A, IGpuBuffer B, float maxNorm, int size)
        {
            if (size <= 0) return;
            using var squared = AllocateBuffer(size);
            using var squaredSum = AllocateBuffer(1);
            var squareKernel = _kernelCache["l2_norm_squared"];
            squareKernel.SetArg(0, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            squareKernel.SetArg(1, ((DirectOpenClGpuBuffer)squared).Buffer.Handle);
            squareKernel.SetArg(2, size);
            squareKernel.Execute1D(size, Math.Min(256, size));
            SumAxis(squared, squaredSum, 1, size);
            var clipKernel = _kernelCache["clip_by_norm_from_squared_sum"];
            clipKernel.SetArg(0, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            clipKernel.SetArg(1, ((DirectOpenClGpuBuffer)squaredSum).Buffer.Handle);
            clipKernel.SetArg(2, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            clipKernel.SetArg(3, maxNorm);
            clipKernel.SetArg(4, size);
            clipKernel.Execute1D(size, Math.Min(256, size));
        }

        public void Fma(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, IGpuBuffer D, int size)
        {
            if (size <= 0) return;
            // The registered kernel is fma_kernel (D = fma(A, B, C)); "fma" was defined nowhere.
            var k = _kernelCache["fma_kernel"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)C).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)D).Buffer.Handle);
            k.SetArg(arg++, size);

            int localSize = CalculateOptimalWorkGroupSize1D(size);
            k.Execute1D(size, localSize);
        }

        public void Lerp(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, float t, int size)
        {
            if (size <= 0) return;
            var k = _kernelCache["lerp_fused"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)a).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)b).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, t);
            k.SetArg(arg++, size);

            int localSize = CalculateOptimalWorkGroupSize1D(size);
            k.Execute1D(size, localSize);
        }

        public void AddScaled(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, float scaleA, float scaleB, int size)
        {
            if (size <= 0) return;
            var k = _kernelCache["add_scaled"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)a).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)b).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, scaleA);
            k.SetArg(arg++, scaleB);
            k.SetArg(arg++, size);

            int localSize = CalculateOptimalWorkGroupSize1D(size);
            k.Execute1D(size, localSize);
        }

        public float StdDev(IGpuBuffer input, int size)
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
            var kernel = _kernelCache["squared_deviation_from_mean"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)mean).Buffer.Handle);
            kernel.SetArg(2, ((DirectOpenClGpuBuffer)squaredDeviations).Buffer.Handle);
            kernel.SetArg(3, size);
            kernel.Execute1D(size, Math.Min(256, size));
            float variance = Sum(squaredDeviations, size) / size;
            return MathF.Sqrt(Math.Max(0.0f, variance));
        }

        public void ScatterAdd(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer destination, int sourceSize, int destSize)
        {
            // Issue #382: route to atomic-free variant when deterministic mode is set.
            // The dispatch name in this file was previously "scatter_add" (a kernel
            // that doesn't exist by that bare name in OpenCL); both variants now
            // route to the proper kernel names ("scatter_add_kernel" / its
            // deterministic counterpart) which take (source, indices, dst, srcSize,
            // featureSize) with featureSize=1 here since ScatterAdd is per-element.
            int featureSize = 1;
            if (GpuDeterminism.IsActive)
            {
                var kd = _kernelCache["scatter_add_kernel_deterministic"];
                uint argD = 0;
                kd.SetArg(argD++, ((DirectOpenClGpuBuffer)source).Buffer.Handle);
                kd.SetArg(argD++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
                kd.SetArg(argD++, ((DirectOpenClGpuBuffer)destination).Buffer.Handle);
                kd.SetArg(argD++, sourceSize);
                kd.SetArg(argD++, destSize);
                kd.SetArg(argD++, featureSize);
                int lDx = Math.Min(8, destSize);
                int lDy = Math.Min(1, featureSize);
                kd.Execute2D(destSize, featureSize, lDx, lDy);
                return;
            }

            var k = _kernelCache["scatter_add_kernel"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)source).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)destination).Buffer.Handle);
            k.SetArg(arg++, sourceSize);
            k.SetArg(arg++, featureSize);

            k.Execute1D(sourceSize, Math.Min(256, sourceSize));
        }

        // #775: GNN scatter-add (index_add) along dim 0 -> [outDimSize, innerSize]. Gather over output.
        public void ScatterAddRows(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output,
            int srcDimSize, int innerSize, int outDimSize)
        {
            var k = _kernelCache["scatter_add_rows"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)source).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, srcDimSize); k.SetArg(arg++, innerSize); k.SetArg(arg++, outDimSize);
            int total = outDimSize * innerSize;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: GNN scatter-mean along dim 0 -> [outDimSize, innerSize] (scatter-add / per-row count).
        public void ScatterMeanRows(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output,
            int srcDimSize, int innerSize, int outDimSize)
        {
            var k = _kernelCache["scatter_mean_rows"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)source).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, srcDimSize); k.SetArg(arg++, innerSize); k.SetArg(arg++, outDimSize);
            int total = outDimSize * innerSize;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: GNN scatter-max along dim 0 -> [outDimSize, innerSize] (empty groups -> -INFINITY).
        public void ScatterMaxRows(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output,
            int srcDimSize, int innerSize, int outDimSize)
        {
            var k = _kernelCache["scatter_max_rows"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)source).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, srcDimSize); k.SetArg(arg++, innerSize); k.SetArg(arg++, outDimSize);
            int total = outDimSize * innerSize;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: GNN scatter-softmax (softmax within each index-group); output has the source shape.
        public void ScatterSoftmaxRows(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output,
            int srcDimSize, int innerSize, int numGroups)
        {
            var k = _kernelCache["scatter_softmax_rows"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)source).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, srcDimSize); k.SetArg(arg++, innerSize); k.SetArg(arg++, numGroups);
            int total = srcDimSize * innerSize;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: ScatterAdd backward (gather) -> gradSource [srcDimSize, innerSize].
        public void ScatterAddBackwardRows(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer gradSource,
            int srcDimSize, int innerSize, int outDimSize)
        {
            var k = _kernelCache["scatter_add_backward_rows"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradSource).Buffer.Handle);
            k.SetArg(arg++, srcDimSize); k.SetArg(arg++, innerSize); k.SetArg(arg++, outDimSize);
            int total = srcDimSize * innerSize;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: ScatterMean backward (gather / count) -> gradSource [srcDimSize, innerSize].
        public void ScatterMeanBackwardRows(IGpuBuffer gradOutput, IGpuBuffer indices, IGpuBuffer counts,
            IGpuBuffer gradSource, int srcDimSize, int innerSize, int outDimSize)
        {
            var k = _kernelCache["scatter_mean_backward_rows"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)counts).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradSource).Buffer.Handle);
            k.SetArg(arg++, srcDimSize); k.SetArg(arg++, innerSize); k.SetArg(arg++, outDimSize);
            int total = srcDimSize * innerSize;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: ScatterMax backward (route each output's grad to its argmax source row) -> gradSource.
        public void ScatterMaxBackwardRows(IGpuBuffer gradOutput, IGpuBuffer argmax, IGpuBuffer gradSource,
            int srcDimSize, int innerSize, int outDimSize)
        {
            var k = _kernelCache["scatter_max_backward_rows"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)argmax).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradSource).Buffer.Handle);
            k.SetArg(arg++, srcDimSize); k.SetArg(arg++, innerSize); k.SetArg(arg++, outDimSize);
            int total = srcDimSize * innerSize;
            k.Execute1D(total, Math.Min(256, total));
        }

        // #775: ScatterSoftmax backward (softmax jacobian per index-group) -> gradSource [source shape].
        public void ScatterSoftmaxBackwardRows(IGpuBuffer gradOutput, IGpuBuffer output, IGpuBuffer indices,
            IGpuBuffer gradSource, int srcDimSize, int innerSize, int numGroups)
        {
            var k = _kernelCache["scatter_softmax_backward_rows"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradSource).Buffer.Handle);
            k.SetArg(arg++, srcDimSize); k.SetArg(arg++, innerSize); k.SetArg(arg++, numGroups);
            int total = srcDimSize * innerSize;
            k.Execute1D(total, Math.Min(256, total));
        }

        public void ScatterAddBackward(IGpuBuffer gradDestination, IGpuBuffer indices, IGpuBuffer gradSource,
            int numIndices, int featureSize)
        {
            var k = _kernelCache["scatter_add_backward"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradDestination).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradSource).Buffer.Handle);
            k.SetArg(arg++, numIndices);
            k.SetArg(arg++, featureSize);

            k.Execute1D(numIndices, Math.Min(256, numIndices));
        }

        public void Gather(IGpuBuffer source, IGpuBuffer indices, IGpuBuffer output, int numIndices, int featureSize)
        {
            // #775: registered as "gather_kernel". It is a 1D axis-0 ROW gather over `numIndices` output
            // rows (get_global_id(0) = output row, loops featureSize), reading INT indices — which all 9
            // callers upload via AllocateIntBuffer. (The prior "gather" lookup threw and every caller's
            // catch silently fell to the CPU; the residency probe surfaced it.)
            var k = _kernelCache["gather_kernel"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)source).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            k.SetArg(arg++, numIndices);
            k.SetArg(arg++, featureSize);

            // 1D over the OUTPUT ROWS (get_global_id(0) in [0,numIndices), loops featureSize internally).
            // Execute2D(featureSize, numIndices) would leave get_global_id(0) spanning featureSize and drop
            // rows whenever featureSize < numIndices.
            k.Execute1D(numIndices, Math.Min(256, numIndices));
        }

        #endregion

        #region Comparison Operations

        public void GreaterThan(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            var k = _kernelCache["greater_than"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)C).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void LessThan(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            var k = _kernelCache["less_than"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)C).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Equal(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            var k = _kernelCache["equal_values"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)C).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void Where(IGpuBuffer condition, IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int size)
        {
            var k = _kernelCache["where_select"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)condition).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)C).Buffer.Handle);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void NotEqualScalar(IGpuBuffer A, IGpuBuffer C, float scalar, int size)
        {
            var k = _kernelCache["not_equal_scalar"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)C).Buffer.Handle);
            k.SetArg(arg++, scalar);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        #endregion

        #region Statistics Operations

        public void MeanAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
        {
            var k = _kernelCache["mean_axis"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, outerSize);
            k.SetArg(arg++, reduceSize);

            k.Execute1D(outerSize, Math.Min(64, outerSize));
        }

        public void VarAxis(IGpuBuffer A, IGpuBuffer mean, IGpuBuffer variance, int outerSize, int reduceSize)
        {
            var k = _kernelCache["var_axis"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)mean).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)variance).Buffer.Handle);
            k.SetArg(arg++, outerSize);
            k.SetArg(arg++, reduceSize);

            k.Execute1D(outerSize, Math.Min(64, outerSize));
        }

        private long _argExtremeRowLaunches;
        long IArgExtremeRowLaunchCounter.ArgExtremeRowLaunches => System.Threading.Interlocked.Read(ref _argExtremeRowLaunches);

        // A row at least ArgExtremeRows.MinWidth wide: one 256-item work group per row.
        private bool TryLaunchArgExtremeRows(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize, int findMin)
        {
            if (reduceSize < ArgExtremeRows.MinWidth || outerSize <= 0 || (long)outerSize * 256 > int.MaxValue
                || !_kernelCache.TryGetValue("arg_extreme_axis_rows", out var k) || k.MaxWorkGroupSize < 256)
                return false;
            k.SetArg(0, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(1, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(2, outerSize);
            k.SetArg(3, reduceSize);
            k.SetArg(4, findMin);
            k.Execute1D(outerSize * 256, 256);
            System.Threading.Interlocked.Increment(ref _argExtremeRowLaunches);
            return true;
        }

        public void ArgMax(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize)
        {
            if (TryLaunchArgExtremeRows(A, indices, outerSize, reduceSize, findMin: 0)) return;
            var k = _kernelCache["argmax_axis"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, outerSize);
            k.SetArg(arg++, reduceSize);

            k.Execute1D(outerSize, Math.Min(64, outerSize));
        }

        public void ArgMin(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize)
        {
            if (TryLaunchArgExtremeRows(A, indices, outerSize, reduceSize, findMin: 1)) return;
            var k = _kernelCache["argmin_axis"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            k.SetArg(arg++, outerSize);
            k.SetArg(arg++, reduceSize);

            k.Execute1D(outerSize, Math.Min(64, outerSize));
        }

        public void MaxAxis(IGpuBuffer A, IGpuBuffer B, int outerSize, int reduceSize)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var aBuf = ((DirectOpenClGpuBuffer)A).Buffer;
            var bBuf = ((DirectOpenClGpuBuffer)B).Buffer;

            // Reduce is simple element-wise for now (single work item per row)
            // For large reduceSize, this should be a parallel reduction.
            // Current kernel uses 1 thread per outer element.
            var kernel = _kernelCache["max_axis"];
            kernel.SetArg(0, aBuf.Handle);
            kernel.SetArg(1, bBuf.Handle);
            kernel.SetArg(2, outerSize);
            kernel.SetArg(3, reduceSize);

            // Execute 1D over outerSize
            kernel.Execute1D(outerSize, Math.Min(64, outerSize));
        }

        /// <inheritdoc/>
        public bool ArgMaxIndicesAreBitReinterpreted => false; // OpenCL kernel uses (float)cast

        public void ArgMaxAxis(IGpuBuffer A, IGpuBuffer indices, int outerSize, int reduceSize)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (TryLaunchArgExtremeRows(A, indices, outerSize, reduceSize, findMin: 0)) return;

            var aBuf = ((DirectOpenClGpuBuffer)A).Buffer;
            var idxBuf = ((DirectOpenClGpuBuffer)indices).Buffer;

            var kernel = _kernelCache["argmax_axis"];
            kernel.SetArg(0, aBuf.Handle);
            kernel.SetArg(1, idxBuf.Handle);
            kernel.SetArg(2, outerSize);
            kernel.SetArg(3, reduceSize);

            // Execute 1D over outerSize
            kernel.Execute1D(outerSize, Math.Min(64, outerSize));
        }

        #endregion

        public void TopK(IGpuBuffer A, IGpuBuffer values, IGpuBuffer indices, int outerSize, int reduceSize, int k, bool sorted = true)
        {
            if (outerSize <= 0 || reduceSize <= 0 || k <= 0) return;
            if (k > reduceSize) throw new ArgumentOutOfRangeException(nameof(k), "k cannot exceed reduceSize.");
            var kernel = _kernelCache["topk"];
            uint arg = 0;
            kernel.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            kernel.SetArg(arg++, ((DirectOpenClGpuBuffer)values).Buffer.Handle);
            kernel.SetArg(arg++, ((DirectOpenClGpuBuffer)indices).Buffer.Handle);
            kernel.SetArg(arg++, outerSize);
            kernel.SetArg(arg++, reduceSize);
            kernel.SetArg(arg++, k);
            kernel.SetArg(arg++, sorted ? 1 : 0);
            // Local memory: one best value and index per work item (64, a power of two, for the group reduction)
            const int TopKGroupSize = 64;
            kernel.SetLocalArg(arg++, TopKGroupSize * sizeof(float));
            kernel.SetLocalArg(arg++, TopKGroupSize * sizeof(int));

            // One work group per row
            kernel.Execute1D(outerSize * TopKGroupSize, TopKGroupSize);
        }

        public void BroadcastMultiplyLastAxis(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int outerSize, int innerSize)
        {
            var k = _kernelCache["broadcast_mul_last"]; // #775: kernel is registered as "broadcast_mul_last" (was silent CPU fallback)
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)C).Buffer.Handle);
            k.SetArg(arg++, outerSize);
            k.SetArg(arg++, innerSize);

            int totalSize = outerSize * innerSize;
            k.Execute1D(totalSize, Math.Min(256, totalSize));
        }

        public void BroadcastMultiplyFirstAxis(IGpuBuffer A, IGpuBuffer B, IGpuBuffer C, int outerSize, int innerSize)
        {
            var k = _kernelCache["broadcast_multiply_first_axis"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)A).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)B).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)C).Buffer.Handle);
            k.SetArg(arg++, outerSize);
            k.SetArg(arg++, innerSize);

            int totalSize = outerSize * innerSize;
            k.Execute1D(totalSize, Math.Min(256, totalSize));
        }

        #region Optimizer Operations

        public void SgdMomentumUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer velocity,
            float learningRate, float momentum, float weightDecay, int size)
        {
            if (size <= 0) return;
            if (size >= 4 && _kernelCache.TryGetValue("sgd_momentum_update_vec4", out var kv))
            {
                uint argV = 0;
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)velocity).Buffer.Handle);
                kv.SetArg(argV++, learningRate);
                kv.SetArg(argV++, momentum);
                kv.SetArg(argV++, weightDecay);
                kv.SetArg(argV++, size);
                int work = (size >> 2) + (size & 3);
                kv.Execute1D(work, Math.Min(256, work));
                return;
            }
            var k = _kernelCache["sgd_momentum_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)velocity).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, momentum);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        private static double ComputeOpenClBiasCorrection(float beta, int step)
        {
            if (beta <= 0f) return 1.0;
            int safeStep = step < 1 ? 1 : step;
            return 1.0 - Math.Pow((double)beta, safeStep);
        }

        public void AdamUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
            float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        {
            if (size <= 0) return;
            if (size >= 4 && _kernelCache.TryGetValue("adam_update_vec4", out var kv))
            {
                float bc1 = (float)ComputeOpenClBiasCorrection(beta1, step);
                float bc2 = (float)ComputeOpenClBiasCorrection(beta2, step);
                uint argV = 0;
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)m).Buffer.Handle);
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
                kv.SetArg(argV++, learningRate);
                kv.SetArg(argV++, beta1);
                kv.SetArg(argV++, beta2);
                kv.SetArg(argV++, bc1);
                kv.SetArg(argV++, bc2);
                kv.SetArg(argV++, epsilon);
                kv.SetArg(argV++, weightDecay);
                kv.SetArg(argV++, size);
                int work = (size >> 2) + (size & 3);
                kv.Execute1D(work, Math.Min(256, work));
                return;
            }
            var k = _kernelCache["adam_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)m).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, beta1);
            k.SetArg(arg++, beta2);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, step);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void AdamWUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
            float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        {
            if (size <= 0) return;
            if (size >= 4 && _kernelCache.TryGetValue("adamw_update_vec4", out var kv))
            {
                float bc1 = (float)ComputeOpenClBiasCorrection(beta1, step);
                float bc2 = (float)ComputeOpenClBiasCorrection(beta2, step);
                uint argV = 0;
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)m).Buffer.Handle);
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
                kv.SetArg(argV++, learningRate);
                kv.SetArg(argV++, beta1);
                kv.SetArg(argV++, beta2);
                kv.SetArg(argV++, bc1);
                kv.SetArg(argV++, bc2);
                kv.SetArg(argV++, epsilon);
                kv.SetArg(argV++, weightDecay);
                kv.SetArg(argV++, size);
                int work = (size >> 2) + (size & 3);
                kv.Execute1D(work, Math.Min(256, work));
                return;
            }
            var k = _kernelCache["adamw_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)m).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, beta1);
            k.SetArg(arg++, beta2);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, step);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void AdamUpdateBf16(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
            float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        {
            var k = _kernelCache["adam_bf16_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuByteBuffer)m).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuByteBuffer)v).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, beta1);
            k.SetArg(arg++, beta2);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, step);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        public void AdamWUpdateBf16(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
            float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        {
            var k = _kernelCache["adamw_bf16_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuByteBuffer)m).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuByteBuffer)v).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, beta1);
            k.SetArg(arg++, beta2);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, step);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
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
        public void Adam8BitUpdate(IGpuBuffer param, IGpuBuffer gradient,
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
            var k = _kernelCache["adam8bit_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuByteBuffer)mQuant).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuByteBuffer)vQuant).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)mScales).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)vScales).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, beta1);
            k.SetArg(arg++, beta2);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, oneMinusBeta1);
            k.SetArg(arg++, oneMinusBeta2);
            k.SetArg(arg++, biasCorrection1);
            k.SetArg(arg++, biasCorrection2);
            k.SetArg(arg++, blockSize);
            k.SetArg(arg++, paramLength);
            k.SetArg(arg++, numBlocks);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, decoupledWeightDecay ? 1 : 0);

            // The adam8bit kernel does a FIXED 256-wide per-block workgroup reduction (its __local
            // arrays are sized [256]), so the local size must be exactly 256 — it cannot be clamped
            // down (that would silently corrupt the reduction) nor exceed the device limit. On a device
            // whose max workgroup size is < 256, fail with a clear, actionable error instead of an opaque
            // CL_INVALID_WORK_GROUP_SIZE at enqueue.
            if (_maxWorkGroupSize > 0 && _maxWorkGroupSize < 256)
                throw new NotSupportedException(
                    $"int8 block-quantized Adam requires a device max workgroup size >= 256; this device " +
                    $"reports {_maxWorkGroupSize}. Use bf16 moments or the CPU optimizer path on this device.");
            k.Execute1D(CompressedMomentBufferValidation.CheckedInt8WorkSize(numBlocks), 256);
        }

        /// <inheritdoc/>
        public void RmspropUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer squaredAvg,
            float learningRate, float rho, float epsilon, float weightDecay, int size)
        {
            var k = _kernelCache["rmsprop_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)squaredAvg).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, rho);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        /// <inheritdoc/>
        public void AdagradUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer accumulatedGrad,
            float learningRate, float epsilon, float weightDecay, int size)
        {
            var k = _kernelCache["adagrad_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)accumulatedGrad).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        /// <inheritdoc/>
        public void NagUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer velocity,
            float learningRate, float momentum, float weightDecay, int size)
        {
            var k = _kernelCache["nag_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)velocity).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, momentum);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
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
        public void SgdUpdate(IGpuBuffer param, IGpuBuffer gradient,
            float learningRate, float weightDecay, int size)
        {
            if (size <= 0) return;
            if (size >= 4 && _kernelCache.TryGetValue("sgd_update_vec4", out var kv))
            {
                uint argV = 0;
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
                kv.SetArg(argV++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
                kv.SetArg(argV++, learningRate);
                kv.SetArg(argV++, weightDecay);
                kv.SetArg(argV++, size);
                int work = (size >> 2) + (size & 3);
                kv.Execute1D(work, Math.Min(256, work));
                return;
            }
            var k = _kernelCache["sgd_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        /// <inheritdoc/>
        public void AdadeltaUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer accumGrad, IGpuBuffer accumUpdate,
            float rho, float epsilon, float weightDecay, int size)
        {
            var k = _kernelCache["adadelta_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)accumGrad).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)accumUpdate).Buffer.Handle);
            k.SetArg(arg++, rho);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        /// <inheritdoc/>
        public void AmsgradUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v, IGpuBuffer vMax,
            float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        {
            var k = _kernelCache["amsgrad_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)m).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)vMax).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, beta1);
            k.SetArg(arg++, beta2);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, step);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        /// <inheritdoc/>
        public void AdamaxUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer u,
            float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        {
            var k = _kernelCache["adamax_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)m).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)u).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, beta1);
            k.SetArg(arg++, beta2);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, step);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        /// <inheritdoc/>
        public void LionUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m,
            float learningRate, float beta1, float beta2, float weightDecay, int size)
        {
            var k = _kernelCache["lion_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)m).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, beta1);
            k.SetArg(arg++, beta2);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        /// <inheritdoc/>
        public void NadamUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer m, IGpuBuffer v,
            float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int size)
        {
            var k = _kernelCache["nadam_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)m).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, beta1);
            k.SetArg(arg++, beta2);
            k.SetArg(arg++, epsilon);
            k.SetArg(arg++, weightDecay);
            k.SetArg(arg++, step);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        /// <inheritdoc/>
        public void FtrlUpdate(IGpuBuffer param, IGpuBuffer gradient, IGpuBuffer z, IGpuBuffer n,
            float learningRate, float l1Reg, float l2Reg, float beta, int size)
        {
            var k = _kernelCache["ftrl_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)z).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)n).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, l1Reg);
            k.SetArg(arg++, l2Reg);
            k.SetArg(arg++, beta);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        /// <inheritdoc/>
        public void ProximalL1Update(IGpuBuffer param, IGpuBuffer gradient,
            float learningRate, float l1Strength, int size)
        {
            var k = _kernelCache["proximal_l1_update"];
            uint arg = 0;
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)param).Buffer.Handle);
            k.SetArg(arg++, ((DirectOpenClGpuBuffer)gradient).Buffer.Handle);
            k.SetArg(arg++, learningRate);
            k.SetArg(arg++, l1Strength);
            k.SetArg(arg++, size);

            k.Execute1D(size, Math.Min(256, size));
        }

        #endregion

        #region FFT and Signal Processing

        /// <inheritdoc/>
        public void FFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag, int n, bool inverse)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var inReal = ((DirectOpenClGpuBuffer)inputReal).Buffer;
            var inImag = ((DirectOpenClGpuBuffer)inputImag).Buffer;
            var outReal = ((DirectOpenClGpuBuffer)outputReal).Buffer;
            var outImag = ((DirectOpenClGpuBuffer)outputImag).Buffer;

            // Copy input to output for in-place FFT
            if (inputReal.Handle != outputReal.Handle)
                CopyBuffer(inputReal, outputReal, n);
            if (inputImag.Handle != outputImag.Handle)
                CopyBuffer(inputImag, outputImag, n);

            int log2n = (int)MathHelper.Log2(n);

            // Bit-reversal permutation, out of place through scratch. Input and output may be the
            // same buffer here (the copies above are conditional), so the permutation reads the
            // output — which already holds the input — and lands in scratch before being copied
            // back. See batched_bit_reverse for why the in-place swap this replaces was unsafe.
            using var permScratchReal = AllocateBuffer(n);
            using var permScratchImag = AllocateBuffer(n);
            var permSrcR = ((DirectOpenClGpuBuffer)permScratchReal).Buffer;
            var permSrcI = ((DirectOpenClGpuBuffer)permScratchImag).Buffer;

            var bitRevKernel = _kernelCache["bit_reverse_permutation"];
            bitRevKernel.SetArg(0, outReal.Handle);
            bitRevKernel.SetArg(1, outImag.Handle);
            bitRevKernel.SetArg(2, permSrcR.Handle);
            bitRevKernel.SetArg(3, permSrcI.Handle);
            bitRevKernel.SetArg(4, n);
            bitRevKernel.SetArg(5, log2n);
            bitRevKernel.Execute1D(n, Math.Min(256, n));
            CopyBuffer(permScratchReal, outputReal, n);
            CopyBuffer(permScratchImag, outputImag, n);

            // FFT butterfly stages
            var butterflyKernel = _kernelCache["fft_butterfly"];
            for (int stride = 2; stride <= n; stride *= 2)
            {
                int halfStride = stride / 2;
                butterflyKernel.SetArg(0, outReal.Handle);
                butterflyKernel.SetArg(1, outImag.Handle);
                butterflyKernel.SetArg(2, n);
                butterflyKernel.SetArg(3, stride);
                butterflyKernel.SetArg(4, inverse ? 1 : 0);
                butterflyKernel.Execute1D(n / 2, Math.Min(256, n / 2));
            }

            // Scale for inverse FFT
            if (inverse)
            {
                ScaleBuffer(outputReal, 1.0f / n, n);
                ScaleBuffer(outputImag, 1.0f / n, n);
            }
        }

        /// <inheritdoc/>
        public void RFFT(IGpuBuffer input, IGpuBuffer outputReal, IGpuBuffer outputImag, int n)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            // Allocate temporary buffers for full complex FFT
            var tempReal = AllocateBuffer(n);
            var tempImag = AllocateBuffer(n);

            try
            {
                // Copy real input and zero imaginary
                CopyBuffer(input, tempReal, n);
                ZeroBuffer(tempImag, n);

                // Perform full complex FFT
                FFT(tempReal, tempImag, tempReal, tempImag, n, false);

                // Extract positive frequencies (n/2+1 elements)
                var rfftKernel = _kernelCache["rfft_postprocess"];
                rfftKernel.SetArg(0, ((DirectOpenClGpuBuffer)tempReal).Buffer.Handle);
                rfftKernel.SetArg(1, ((DirectOpenClGpuBuffer)tempImag).Buffer.Handle);
                rfftKernel.SetArg(2, ((DirectOpenClGpuBuffer)outputReal).Buffer.Handle);
                rfftKernel.SetArg(3, ((DirectOpenClGpuBuffer)outputImag).Buffer.Handle);
                rfftKernel.SetArg(4, n);
                rfftKernel.Execute1D(n / 2 + 1, Math.Min(256, n / 2 + 1));
            }
            finally
            {
                tempReal.Dispose();
                tempImag.Dispose();
            }
        }

        /// <inheritdoc/>
        public void IRFFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer output, int n)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            // Allocate temporary buffers for full complex FFT
            var tempReal = AllocateBuffer(n);
            var tempImag = AllocateBuffer(n);

            try
            {
                // Reconstruct negative frequencies using conjugate symmetry
                var irfftKernel = _kernelCache["irfft_preprocess"];
                irfftKernel.SetArg(0, ((DirectOpenClGpuBuffer)inputReal).Buffer.Handle);
                irfftKernel.SetArg(1, ((DirectOpenClGpuBuffer)inputImag).Buffer.Handle);
                irfftKernel.SetArg(2, ((DirectOpenClGpuBuffer)tempReal).Buffer.Handle);
                irfftKernel.SetArg(3, ((DirectOpenClGpuBuffer)tempImag).Buffer.Handle);
                irfftKernel.SetArg(4, n);
                irfftKernel.Execute1D(n, Math.Min(256, n));

                // Perform inverse FFT
                FFT(tempReal, tempImag, tempReal, tempImag, n, true);

                // Copy real part to output
                CopyBuffer(tempReal, output, n);
            }
            finally
            {
                tempReal.Dispose();
                tempImag.Dispose();
            }
        }


        /// <inheritdoc/>
        public void BatchedFFT(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag, int batch, int n, bool inverse)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var inReal = ((DirectOpenClGpuBuffer)inputReal).Buffer;
            var inImag = ((DirectOpenClGpuBuffer)inputImag).Buffer;
            var outReal = ((DirectOpenClGpuBuffer)outputReal).Buffer;
            var outImag = ((DirectOpenClGpuBuffer)outputImag).Buffer;

            // No input copy: batched_bit_reverse reads the input and writes the permuted result
            // straight into the output, so the permutation IS the copy.
            int log2n = (int)MathHelper.Log2(n);

            // One dispatch when a row fits in local memory: batched_fft_local bit-reverses on load, runs every
            // stage on chip and writes once, instead of log2(n)+1 passes over global memory.
            if (batch > 0 && n >= 2 && (n & (n - 1)) == 0 && (ulong)(2 * n * sizeof(float)) <= _context.LocalMemSize
                && _kernelCache.TryGetValue("batched_fft_local", out var localFft))
            {
                int group = (int)Math.Min((ulong)Math.Min(n / 2, 256), _context.MaxWorkGroupSize);
                while ((group & (group - 1)) != 0) group &= group - 1;
                localFft.SetArg(0, inReal.Handle);
                localFft.SetArg(1, inImag.Handle);
                localFft.SetArg(2, outReal.Handle);
                localFft.SetArg(3, outImag.Handle);
                localFft.SetArg(4, n);
                localFft.SetArg(5, log2n);
                localFft.SetArg(6, inverse ? 1 : 0);
                localFft.SetArg(7, inverse ? 1.0f / n : 1.0f);
                localFft.SetLocalArg(8, n * sizeof(float));
                localFft.SetLocalArg(9, n * sizeof(float));
                localFft.Execute1D(checked(batch * group), group);
                return;
            }

            // Batched bit-reversal. NOTE: batched_bit_reverse / batched_fft_butterfly index via a
            // FLATTENED get_global_id(0) (b = idx/n, batchIdx = tid/(n/2)), so they MUST be dispatched
            // 1D over batch*n (resp. batch*(n/2)). They were dispatched via Execute2D — a real 2D
            // NDRange where get_global_id(0) only spanned one signal's worth — so only batch 0 was
            // transformed and every other signal passed through untouched (op-parity #775: the batched
            // FFT path that N-D IFFT / wideband / mel-spectrogram all route through).
            int bitRevItems = batch * n;
            var bitRevKernel = _kernelCache["batched_bit_reverse"];
            bitRevKernel.SetArg(0, inReal.Handle);
            bitRevKernel.SetArg(1, inImag.Handle);
            bitRevKernel.SetArg(2, outReal.Handle);
            bitRevKernel.SetArg(3, outImag.Handle);
            bitRevKernel.SetArg(4, batch);
            bitRevKernel.SetArg(5, n);
            bitRevKernel.SetArg(6, log2n);
            bitRevKernel.Execute1D(bitRevItems, Math.Min(256, bitRevItems));

            // Batched FFT butterfly stages (batch * (n/2) butterfly pairs per stage)
            int butterflyItems = batch * (n / 2);
            var butterflyKernel = _kernelCache["batched_fft_butterfly"];
            for (int stride = 2; stride <= n; stride *= 2)
            {
                butterflyKernel.SetArg(0, outReal.Handle);
                butterflyKernel.SetArg(1, outImag.Handle);
                butterflyKernel.SetArg(2, batch);
                butterflyKernel.SetArg(3, n);
                butterflyKernel.SetArg(4, stride);
                butterflyKernel.SetArg(5, inverse ? 1 : 0);
                butterflyKernel.Execute1D(butterflyItems, Math.Min(256, butterflyItems));
            }

            // Scale for inverse FFT
            if (inverse)
            {
                ScaleBuffer(outputReal, 1.0f / n, batch * n);
                ScaleBuffer(outputImag, 1.0f / n, batch * n);
            }
        }

        /// <inheritdoc/>
        private void StridedDft(IGpuBuffer inRe, IGpuBuffer inIm, IGpuBuffer outRe, IGpuBuffer outIm,
            int lines, int n, int elemStride, int lineStride, bool inverse)
        {
            var kernel = _kernelCache["strided_dft"];
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)inRe).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)inIm).Buffer.Handle);
            kernel.SetArg(2, ((DirectOpenClGpuBuffer)outRe).Buffer.Handle);
            kernel.SetArg(3, ((DirectOpenClGpuBuffer)outIm).Buffer.Handle);
            kernel.SetArg(4, lines);
            kernel.SetArg(5, n);
            kernel.SetArg(6, elemStride);
            kernel.SetArg(7, lineStride);
            kernel.SetArg(8, inverse ? 1 : 0);
            int total = lines * n;
            kernel.Execute1D(total, Math.Min(256, total));
        }

        public void FFT2D(IGpuBuffer inputReal, IGpuBuffer inputImag, IGpuBuffer outputReal, IGpuBuffer outputImag, int height, int width, bool inverse)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var inReal = ((DirectOpenClGpuBuffer)inputReal).Buffer;
            var inImag = ((DirectOpenClGpuBuffer)inputImag).Buffer;
            var outReal = ((DirectOpenClGpuBuffer)outputReal).Buffer;
            var outImag = ((DirectOpenClGpuBuffer)outputImag).Buffer;
            if ((height & (height - 1)) != 0 || (width & (width - 1)) != 0)
            {
                // The radix-2 kernels need power-of-two sides: rows into a temporary, then columns into the output.
                using var rowsReal = AllocateBuffer(height * width);
                using var rowsImag = AllocateBuffer(height * width);
                StridedDft(inputReal, inputImag, rowsReal, rowsImag, height, width, 1, width, inverse);
                StridedDft(rowsReal, rowsImag, outputReal, outputImag, width, height, width, 1, inverse);
                return;
            }

            // Copy input to output for in-place FFT (an in-place call already has it there: a self-copy is
            // CL_MEM_COPY_OVERLAP)
            if (!ReferenceEquals(inputReal, outputReal)) CopyBuffer(inputReal, outputReal, height * width);
            if (!ReferenceEquals(inputImag, outputImag)) CopyBuffer(inputImag, outputImag, height * width);

            int log2Width = (int)MathHelper.Log2(width);
            int log2Height = (int)MathHelper.Log2(height);

            // Row-wise bit reversal. NOTE: these 2D-FFT kernels index via a FLATTENED
            // get_global_id(0) (row = tid/width etc.), so they MUST be dispatched 1D over the full
            // element count. They were dispatched via Execute2D (a real 2D NDRange), so
            // get_global_id(0) only spanned one row/col's worth and every row/col but the first was
            // left untransformed — the root cause of the whole GPU 2D/ND-FFT divergence family (#775).
            int rowsTotal = width * height;

            // Both bit-reversals below run out of place through scratch and are copied back, for
            // the reason recorded on batched_bit_reverse: the in-place swap they used to perform
            // lost the second half of each exchange, leaving one slot of every pair unwritten.
            using var brScratchReal = AllocateBuffer(rowsTotal);
            using var brScratchImag = AllocateBuffer(rowsTotal);
            var brR = ((DirectOpenClGpuBuffer)brScratchReal).Buffer;
            var brI = ((DirectOpenClGpuBuffer)brScratchImag).Buffer;

            var bitRevRowsKernel = _kernelCache["bit_reverse_rows"];
            bitRevRowsKernel.SetArg(0, outReal.Handle);
            bitRevRowsKernel.SetArg(1, outImag.Handle);
            bitRevRowsKernel.SetArg(2, brR.Handle);
            bitRevRowsKernel.SetArg(3, brI.Handle);
            bitRevRowsKernel.SetArg(4, height);
            bitRevRowsKernel.SetArg(5, width);
            bitRevRowsKernel.SetArg(6, log2Width);
            bitRevRowsKernel.Execute1D(rowsTotal, Math.Min(256, rowsTotal));
            CopyBuffer(brScratchReal, outputReal, rowsTotal);
            CopyBuffer(brScratchImag, outputImag, rowsTotal);

            // Row-wise FFT (one butterfly pair per work item: (width/2) pairs per row × height rows)
            int rowButterflyItems = (width / 2) * height;
            var rowButterfly = _kernelCache["fft_rows_butterfly"];
            for (int stride = 2; stride <= width; stride *= 2)
            {
                rowButterfly.SetArg(0, outReal.Handle);
                rowButterfly.SetArg(1, outImag.Handle);
                rowButterfly.SetArg(2, height);
                rowButterfly.SetArg(3, width);
                rowButterfly.SetArg(4, stride);
                rowButterfly.SetArg(5, inverse ? 1 : 0);
                rowButterfly.Execute1D(rowButterflyItems, Math.Min(256, rowButterflyItems));
            }

            // Column-wise bit reversal
            var bitRevColsKernel = _kernelCache["bit_reverse_cols"];
            bitRevColsKernel.SetArg(0, outReal.Handle);
            bitRevColsKernel.SetArg(1, outImag.Handle);
            bitRevColsKernel.SetArg(2, brR.Handle);
            bitRevColsKernel.SetArg(3, brI.Handle);
            bitRevColsKernel.SetArg(4, height);
            bitRevColsKernel.SetArg(5, width);
            bitRevColsKernel.SetArg(6, log2Height);
            bitRevColsKernel.Execute1D(rowsTotal, Math.Min(256, rowsTotal));
            CopyBuffer(brScratchReal, outputReal, rowsTotal);
            CopyBuffer(brScratchImag, outputImag, rowsTotal);

            // Column-wise FFT ((height/2) pairs per col × width cols)
            int colButterflyItems = (height / 2) * width;
            var colButterfly = _kernelCache["fft_cols_butterfly"];
            for (int stride = 2; stride <= height; stride *= 2)
            {
                colButterfly.SetArg(0, outReal.Handle);
                colButterfly.SetArg(1, outImag.Handle);
                colButterfly.SetArg(2, height);
                colButterfly.SetArg(3, width);
                colButterfly.SetArg(4, stride);
                colButterfly.SetArg(5, inverse ? 1 : 0);
                colButterfly.Execute1D(colButterflyItems, Math.Min(256, colButterflyItems));
            }

            // Scale for inverse FFT
            if (inverse)
            {
                ScaleBuffer(outputReal, 1.0f / (height * width), height * width);
                ScaleBuffer(outputImag, 1.0f / (height * width), height * width);
            }
        }

        /// <inheritdoc/>
        public void BatchedFFT2D(IGpuBuffer inputReal, IGpuBuffer inputImag,
            IGpuBuffer outputReal, IGpuBuffer outputImag,
            int batch, int height, int width, bool inverse)
        {
            if (batch <= 0 || height <= 0 || width <= 0) return;
            int sliceSize = height * width;

            if (batch == 1)
            {
                // Single image — direct FFT2D, no temp buffers needed
                FFT2D(inputReal, inputImag, outputReal, outputImag, height, width, inverse);
                return;
            }

            // Allocate temp slice-sized buffers ONCE (reused across all slices)
            var tempInR = AllocateBuffer(sliceSize);
            var tempInI = AllocateBuffer(sliceSize);
            var tempOutR = AllocateBuffer(sliceSize);
            var tempOutI = AllocateBuffer(sliceSize);
            try
            {
                for (int b = 0; b < batch; b++)
                {
                    int off = b * sliceSize;
                    // GPU-to-GPU copy: extract slice from batched buffer
                    Copy(inputReal, off, tempInR, 0, sliceSize);
                    Copy(inputImag, off, tempInI, 0, sliceSize);
                    // FFT2D on GPU (fully GPU-resident, no CPU round-trip)
                    FFT2D(tempInR, tempInI, tempOutR, tempOutI, height, width, inverse);
                    // GPU-to-GPU copy: write result back to batched output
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

        public void ApplyWindow(IGpuBuffer input, IGpuBuffer window, IGpuBuffer output, int n)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var inBuf = ((DirectOpenClGpuBuffer)input).Buffer;
            var winBuf = ((DirectOpenClGpuBuffer)window).Buffer;
            var outBuf = ((DirectOpenClGpuBuffer)output).Buffer;

            var kernel = _kernelCache["apply_window"];
            kernel.SetArg(0, inBuf.Handle);
            kernel.SetArg(1, winBuf.Handle);
            kernel.SetArg(2, outBuf.Handle);
            kernel.SetArg(3, n);
            kernel.Execute1D(n, CalculateOptimalWorkGroupSize1D(n));
        }

        /// <inheritdoc/>
        public void ComplexMagnitude(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer magnitude, int n)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var realBuf = ((DirectOpenClGpuBuffer)real).Buffer;
            var imagBuf = ((DirectOpenClGpuBuffer)imag).Buffer;
            var magBuf = ((DirectOpenClGpuBuffer)magnitude).Buffer;

            var kernel = _kernelCache["complex_magnitude"];
            kernel.SetArg(0, realBuf.Handle);
            kernel.SetArg(1, imagBuf.Handle);
            kernel.SetArg(2, magBuf.Handle);
            kernel.SetArg(3, n);
            kernel.Execute1D(n, CalculateOptimalWorkGroupSize1D(n));
        }

        /// <inheritdoc/>
        public void ComplexPhase(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer phase, int n)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var realBuf = ((DirectOpenClGpuBuffer)real).Buffer;
            var imagBuf = ((DirectOpenClGpuBuffer)imag).Buffer;
            var phaseBuf = ((DirectOpenClGpuBuffer)phase).Buffer;

            var kernel = _kernelCache["complex_phase"];
            kernel.SetArg(0, realBuf.Handle);
            kernel.SetArg(1, imagBuf.Handle);
            kernel.SetArg(2, phaseBuf.Handle);
            kernel.SetArg(3, n);
            kernel.Execute1D(n, CalculateOptimalWorkGroupSize1D(n));
        }

        /// <inheritdoc/>
        public void PolarToComplex(IGpuBuffer magnitude, IGpuBuffer phase, IGpuBuffer real, IGpuBuffer imag, int n)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var magBuf = ((DirectOpenClGpuBuffer)magnitude).Buffer;
            var phaseBuf = ((DirectOpenClGpuBuffer)phase).Buffer;
            var realBuf = ((DirectOpenClGpuBuffer)real).Buffer;
            var imagBuf = ((DirectOpenClGpuBuffer)imag).Buffer;

            var kernel = _kernelCache["polar_to_complex"];
            kernel.SetArg(0, magBuf.Handle);
            kernel.SetArg(1, phaseBuf.Handle);
            kernel.SetArg(2, realBuf.Handle);
            kernel.SetArg(3, imagBuf.Handle);
            kernel.SetArg(4, n);
            kernel.Execute1D(n, CalculateOptimalWorkGroupSize1D(n));
        }

        /// <inheritdoc/>
        public void ApplyMelFilterbank(IGpuBuffer powerSpec, IGpuBuffer filterbank, IGpuBuffer melSpec, int numFrames, int numFreqs, int nMels)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var powerBuf = ((DirectOpenClGpuBuffer)powerSpec).Buffer;
            var fbBuf = ((DirectOpenClGpuBuffer)filterbank).Buffer;
            var melBuf = ((DirectOpenClGpuBuffer)melSpec).Buffer;

            var kernel = _kernelCache["apply_mel_filterbank"];
            kernel.SetArg(0, powerBuf.Handle);
            kernel.SetArg(1, fbBuf.Handle);
            kernel.SetArg(2, melBuf.Handle);
            kernel.SetArg(3, numFrames);
            kernel.SetArg(4, numFreqs);
            kernel.SetArg(5, nMels);
            // apply_mel_filterbank indexes a FLATTENED get_global_id(0) (frame = idx/nMels), so it MUST
            // be dispatched 1D over numFrames*nMels. Dispatching Execute2D made get_global_id(0) span only
            // [0,nMels), leaving all but the first frame's higher mel bins uncomputed (op-parity #775).
            int melTotal = numFrames * nMels;
            kernel.Execute1D(melTotal, Math.Min(256, melTotal));
        }

        /// <inheritdoc/>
        public void PowerToDb(IGpuBuffer power, IGpuBuffer db, int n, float refValue, float minDb)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var powerBuf = ((DirectOpenClGpuBuffer)power).Buffer;
            var dbBuf = ((DirectOpenClGpuBuffer)db).Buffer;

            var kernel = _kernelCache["power_to_db"];
            kernel.SetArg(0, powerBuf.Handle);
            kernel.SetArg(1, dbBuf.Handle);
            kernel.SetArg(2, n);
            kernel.SetArg(3, refValue);
            kernel.SetArg(4, minDb);
            kernel.Execute1D(n, CalculateOptimalWorkGroupSize1D(n));
        }

        /// <inheritdoc/>
        public void DbToPower(IGpuBuffer db, IGpuBuffer power, int n, float refValue)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var dbBuf = ((DirectOpenClGpuBuffer)db).Buffer;
            var powerBuf = ((DirectOpenClGpuBuffer)power).Buffer;

            var kernel = _kernelCache["db_to_power"];
            kernel.SetArg(0, dbBuf.Handle);
            kernel.SetArg(1, powerBuf.Handle);
            kernel.SetArg(2, n);
            kernel.SetArg(3, refValue);
            kernel.Execute1D(n, CalculateOptimalWorkGroupSize1D(n));
        }

        public void ConvertToFp16(IGpuBuffer input, IGpuBuffer output, int size)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (size < 0) throw new ArgumentOutOfRangeException(nameof(size));
            if (size == 0) return;
            IntPtr inputHandle = GetPrecisionBufferHandle(input, (long)size * sizeof(float));
            IntPtr outputHandle = GetPrecisionBufferHandle(output, (long)size * sizeof(ushort));

            // Prefer the cl_khr_fp16 (hardware-extension) convert kernel when present; otherwise fall back to
            // the NATIVE convert kernel, which uses only the CORE vstore_half built-in (no cl_khr_fp16). The
            // native path runs on every OpenCL 1.0+ device — including NVIDIA OpenCL, which exposes
            // vload_half/vstore_half but NOT the cl_khr_fp16 arithmetic extension — so half round-trips no
            // longer throw "FP16 conversion is not supported" on such devices.
            DirectOpenClKernel? k = null;
            if (_supportsFp16 && _mixedPrecisionKernelsAvailable)
                _kernelCache.TryGetValue("convert_fp32_to_fp16", out k);
            if (k is null && EnsureFp16NativeOpKernels())
                _kernelCache.TryGetValue(Fp16NativeOpKernels.ConvertF32ToF16KernelName, out k);
            if (k is null)
                throw new NotSupportedException(
                    "FP16 conversion is not available on this OpenCL device (neither the cl_khr_fp16 convert kernel " +
                    "nor the native vstore_half convert kernel could be used).");

            uint arg = 0;
            k.SetArg(arg++, inputHandle);
            k.SetArg(arg++, outputHandle);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void ConvertToFp32(IGpuBuffer input, IGpuBuffer output, int size)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (size < 0) throw new ArgumentOutOfRangeException(nameof(size));
            if (size == 0) return;
            IntPtr inputHandle = GetPrecisionBufferHandle(input, (long)size * sizeof(ushort));
            IntPtr outputHandle = GetPrecisionBufferHandle(output, (long)size * sizeof(float));

            DirectOpenClKernel? k = null;
            if (_supportsFp16 && _mixedPrecisionKernelsAvailable)
                _kernelCache.TryGetValue("convert_fp16_to_fp32", out k);
            if (k is null && EnsureFp16NativeOpKernels())
                _kernelCache.TryGetValue(Fp16NativeOpKernels.ConvertF16ToF32KernelName, out k);
            if (k is null)
                throw new NotSupportedException(
                    "FP32 conversion from FP16 is not available on this OpenCL device (neither the cl_khr_fp16 convert " +
                    "kernel nor the native vload_half convert kernel could be used).");

            uint arg = 0;
            k.SetArg(arg++, inputHandle);
            k.SetArg(arg++, outputHandle);
            k.SetArg(arg++, size);
            k.Execute1D(size, Math.Min(256, size));
        }

        public void CopyBuffer(IGpuBuffer src, IGpuBuffer dst, int size)
        {
            if (_context == null) return;
            ulong width = (ulong)GpuCopyLayout.CheckedElementBytes(src, 0, dst, 0, size, nameof(CopyBuffer));
            var (srcBuf, srcHandle) = CopyOperand(src, nameof(src));
            var (dstBuf, dstHandle) = CopyOperand(dst, nameof(dst));

            // Use EnqueueCopyBuffer for device-to-device copy
            GpuLaunchProbe.OnLaunch(); // device-to-device copy = GPU-resident work
            int err = EnqueueTrackedCopy(
                _context.CommandQueue,
                srcBuf,
                dstBuf,
                srcHandle,
                dstHandle,
                UIntPtr.Zero,
                UIntPtr.Zero,
                (UIntPtr)((ulong)size * width));

            if (err != OpenClNativeBindings.CL_SUCCESS)
                throw new InvalidOperationException($"Failed to copy OpenCL buffer: {err}");
        }

        private void ZeroBuffer(IGpuBuffer buffer, int size)
        {
            ZeroBufferOnDevice(buffer, size);
        }

        // Device-side buffer zeroing via the zero_buffer kernel — no host array
        // allocation or CPU->GPU upload (unlike Fill / the host-copy ZeroBuffer above).
        private void ZeroBufferOnDevice(IGpuBuffer buffer, int size)
        {
            if (size <= 0) return;
            if ((long)size * sizeof(float) > buffer.SizeInBytes)
                throw new ArgumentException(
                    $"ZeroBufferOnDevice would write {(long)size * sizeof(float)} bytes but buffer has {buffer.SizeInBytes}.", nameof(size));
            var zeroKernel = _kernelCache["zero_buffer"];
            zeroKernel.SetArg(0, ((DirectOpenClGpuBuffer)buffer).Buffer.Handle);
            zeroKernel.SetArg(1, size);
            zeroKernel.Execute1D(size, CalculateOptimalWorkGroupSize1D(size));
        }

        /// <summary>In-place multiply of every element of <paramref name="buffer"/> by the device-resident
        /// scalar at <paramref name="scalar"/>[0]. OpenCL counterpart of the CUDA scale_by_device_scalar.</summary>
        public void ScaleByDeviceScalar(IGpuBuffer buffer, IGpuBuffer scalar, int size)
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
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: scale_by_device_scalar");
            kernel.SetArg(0, ((DirectOpenClGpuBuffer)buffer).Buffer.Handle);
            kernel.SetArg(1, ((DirectOpenClGpuBuffer)scalar).Buffer.Handle);
            kernel.SetArg(2, size);
            kernel.Execute1D(size, CalculateOptimalWorkGroupSize1D(size));
        }

        private void ScaleBuffer(IGpuBuffer buffer, float scale, int size)
        {
            if (_context == null) return;
            var buf = ((DirectOpenClGpuBuffer)buffer).Buffer;
            var kernel = _kernelCache["scale_vector"];
            kernel.SetArg(0, buf.Handle);
            kernel.SetArg(1, buf.Handle);
            kernel.SetArg(2, scale);
            kernel.SetArg(3, size);
            kernel.Execute1D(size, Math.Min(256, size));
        }

        #endregion

        #region Random Number Generation

        public void GenerateRandomUniform(IGpuBuffer output, int size, float min, float max, ulong seed)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferOut = ((DirectOpenClGpuBuffer)output).Buffer;
            var kernel = _kernelCache["GenerateRandomUniform"];

            kernel.SetArg(0, bufferOut.Handle);
            kernel.SetArg(1, size);
            kernel.SetArg(2, min);
            kernel.SetArg(3, max);
            kernel.SetArg(4, seed);

            kernel.Execute1D(size, Math.Min(256, size));
        }

        public void GenerateStatelessDropoutMask(
            IGpuBuffer output, int size, uint threshold, float scale, uint seed)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (size <= 0) return;
            var kernel = _kernelCache["stateless_dropout_mask"];
            uint arg = 0;
            kernel.SetArg(arg++, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(arg++, size);
            kernel.SetArg(arg++, threshold);
            kernel.SetArg(arg++, scale);
            kernel.SetArg(arg++, seed);
            kernel.Execute1D(size, Math.Min(256, size));
        }

        public void GenerateRandomNormal(IGpuBuffer output, int size, float mean, float stdDev, ulong seed)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var bufferOut = ((DirectOpenClGpuBuffer)output).Buffer;
            var kernel = _kernelCache["GenerateRandomNormal"];

            kernel.SetArg(0, bufferOut.Handle);
            kernel.SetArg(1, size);
            kernel.SetArg(2, mean);
            kernel.SetArg(3, stdDev);
            kernel.SetArg(4, seed);

            // Each thread generates 2 numbers
            int numThreads = (size + 1) / 2;
            kernel.Execute1D(numThreads, Math.Min(256, numThreads));
        }

        public void GenerateSecureRandomUniform(IGpuBuffer output, int size, float min, float max)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");
            if (size <= 0) return;
            GenerateRandomUniform(output, size, min, max, GpuRandomSeed.Create());
        }

        #endregion

        #region Specialized Layer Operations

        public void RbfForward(IGpuBuffer input, IGpuBuffer centers, IGpuBuffer epsilons, IGpuBuffer output,
            int batchSize, int numCenters, int inputDim)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var inBuf = ((DirectOpenClGpuBuffer)input).Buffer;
            var cBuf = ((DirectOpenClGpuBuffer)centers).Buffer;
            var eBuf = ((DirectOpenClGpuBuffer)epsilons).Buffer;
            var outBuf = ((DirectOpenClGpuBuffer)output).Buffer;

            var kernel = _kernelCache["rbf_forward"];
            kernel.SetArg(0, inBuf.Handle);
            kernel.SetArg(1, cBuf.Handle);
            kernel.SetArg(2, eBuf.Handle);
            kernel.SetArg(3, outBuf.Handle);
            kernel.SetArg(4, batchSize);
            kernel.SetArg(5, numCenters);
            kernel.SetArg(6, inputDim);

            kernel.Execute2D(batchSize, numCenters, Math.Min(16, batchSize), Math.Min(16, numCenters));
        }

        public void UpdateTraces(IGpuBuffer traces, IGpuBuffer spikes, IGpuBuffer input,
            float decay, float threshold, int size)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var trBuf = ((DirectOpenClGpuBuffer)traces).Buffer;
            var spBuf = ((DirectOpenClGpuBuffer)spikes).Buffer;
            var inBuf = ((DirectOpenClGpuBuffer)input).Buffer;

            var kernel = _kernelCache["update_traces"];
            kernel.SetArg(0, trBuf.Handle);
            kernel.SetArg(1, spBuf.Handle);
            kernel.SetArg(2, inBuf.Handle);
            kernel.SetArg(3, decay);
            kernel.SetArg(4, threshold);
            kernel.SetArg(5, size);

            int localSize = Math.Min(256, size);
            kernel.Execute1D(size, localSize);
        }

        public void StdpUpdate(IGpuBuffer weights, IGpuBuffer preTrace, IGpuBuffer postTrace,
            IGpuBuffer preSpike, IGpuBuffer postSpike,
            float ltpRate, float ltdRate, float homeostasisRate,
            float minWeight, float maxWeight,
            int numPre, int numPost)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available");

            var wBuf = ((DirectOpenClGpuBuffer)weights).Buffer;
            var preT = ((DirectOpenClGpuBuffer)preTrace).Buffer;
            var postT = ((DirectOpenClGpuBuffer)postTrace).Buffer;
            var preS = ((DirectOpenClGpuBuffer)preSpike).Buffer;
            var postS = ((DirectOpenClGpuBuffer)postSpike).Buffer;

            var kernel = _kernelCache["stdp_update"];
            kernel.SetArg(0, wBuf.Handle);
            kernel.SetArg(1, preT.Handle);
            kernel.SetArg(2, postT.Handle);
            kernel.SetArg(3, preS.Handle);
            kernel.SetArg(4, postS.Handle);
            kernel.SetArg(5, ltpRate);
            kernel.SetArg(6, ltdRate);
            kernel.SetArg(7, homeostasisRate);
            kernel.SetArg(8, minWeight);
            kernel.SetArg(9, maxWeight);
            kernel.SetArg(10, numPre);
            kernel.SetArg(11, numPost);

            kernel.Execute2D(numPre, numPost, Math.Min(16, numPre), Math.Min(16, numPost));
        }

        #endregion

        #region Hyperbolic Geometry Operations

        public void PoincareProject(IGpuBuffer input, IGpuBuffer output, int batchSize, int dim, float curvature, float epsilon = 1e-5f)
        {
            if (!_kernelCache.TryGetValue("poincare_project", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: poincare_project");

            int localSize = CalculateOptimalWorkGroupSize1D(batchSize);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(2u, batchSize);
            kernel.SetArg(3u, dim);
            kernel.SetArg(4u, curvature);
            kernel.SetArg(5u, epsilon);
            kernel.Execute1D(batchSize, localSize);
        }

        public void MobiusAdd(IGpuBuffer x, IGpuBuffer y, IGpuBuffer output, int batchSize, int dim, float curvature)
        {
            if (!_kernelCache.TryGetValue("mobius_add", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: mobius_add");

            int localSize = CalculateOptimalWorkGroupSize1D(batchSize);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)x).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)y).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(3u, batchSize);
            kernel.SetArg(4u, dim);
            kernel.SetArg(5u, curvature);
            kernel.Execute1D(batchSize, localSize);
        }

        public void PoincareExpMap(IGpuBuffer basePoint, IGpuBuffer tangentVec, IGpuBuffer output, int batchSize, int dim, float curvature)
        {
            if (!_kernelCache.TryGetValue("poincare_exp_map", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: poincare_exp_map");

            int localSize = CalculateOptimalWorkGroupSize1D(batchSize);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)basePoint).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)tangentVec).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(3u, batchSize);
            kernel.SetArg(4u, dim);
            kernel.SetArg(5u, curvature);
            kernel.Execute1D(batchSize, localSize);
        }

        public void PoincareDistance(IGpuBuffer x, IGpuBuffer y, IGpuBuffer output, int batchSize, int dim, float curvature)
        {
            if (!_kernelCache.TryGetValue("poincare_distance", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: poincare_distance");

            int localSize = CalculateOptimalWorkGroupSize1D(batchSize);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)x).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)y).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(3u, batchSize);
            kernel.SetArg(4u, dim);
            kernel.SetArg(5u, curvature);
            kernel.Execute1D(batchSize, localSize);
        }

        public void HyperbolicLinearForward(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
            int batchSize, int inputFeatures, int outputFeatures, float curvature, float epsilon)
        {
            if (!_kernelCache.TryGetValue("hyperbolic_linear_euclidean_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: hyperbolic_linear_euclidean_forward");

            int totalThreads = batchSize * outputFeatures;
            int localSize = CalculateOptimalWorkGroupSize1D(totalThreads);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)biases).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(4u, batchSize);
            kernel.SetArg(5u, inputFeatures);
            kernel.SetArg(6u, outputFeatures);
            kernel.SetArg(7u, curvature);
            kernel.SetArg(8u, epsilon);
            kernel.Execute1D(totalThreads, localSize);
            PoincareProject(output, output, batchSize, outputFeatures, curvature, epsilon);
        }

        /// <inheritdoc/>
        public void HyperbolicLinearBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradInput,
            int batchSize, int inputFeatures, int outputFeatures, float curvature)
        {
            if (!_kernelCache.TryGetValue("hyperbolic_linear_backward_input", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: hyperbolic_linear_backward_input");

            int totalThreads = batchSize * inputFeatures;
            int localSize = CalculateOptimalWorkGroupSize1D(totalThreads);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            kernel.SetArg(4u, batchSize);
            kernel.SetArg(5u, inputFeatures);
            kernel.SetArg(6u, outputFeatures);
            kernel.SetArg(7u, curvature);
            kernel.Execute1D(totalThreads, localSize);
        }

        /// <inheritdoc/>
        public void HyperbolicLinearBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
            int batchSize, int inputFeatures, int outputFeatures, float curvature)
        {
            if (!_kernelCache.TryGetValue("hyperbolic_linear_backward_weights", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: hyperbolic_linear_backward_weights");

            int totalThreads = outputFeatures * inputFeatures;
            int localSize = CalculateOptimalWorkGroupSize1D(totalThreads);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)gradWeights).Buffer.Handle);
            kernel.SetArg(3u, batchSize);
            kernel.SetArg(4u, inputFeatures);
            kernel.SetArg(5u, outputFeatures);
            kernel.SetArg(6u, curvature);
            kernel.Execute1D(totalThreads, localSize);
        }

        /// <inheritdoc/>
        public void HyperbolicLinearBackwardBiases(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradBiases,
            int batchSize, int inputFeatures, int outputFeatures, float curvature)
        {
            if (!_kernelCache.TryGetValue("hyperbolic_linear_backward_biases", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: hyperbolic_linear_backward_biases");

            // Bias gradients: one per output feature (not outputFeatures * inputFeatures)
            int totalThreads = outputFeatures;
            int localSize = CalculateOptimalWorkGroupSize1D(totalThreads);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)gradBiases).Buffer.Handle);
            kernel.SetArg(3u, batchSize);
            kernel.SetArg(4u, inputFeatures);
            kernel.SetArg(5u, outputFeatures);
            kernel.SetArg(6u, curvature);
            kernel.Execute1D(totalThreads, localSize);
        }

        #endregion

        #region Octonion Algebra Operations

        public void OctonionMultiply(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int count)
        {
            if (!_kernelCache.TryGetValue("octonion_multiply", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: octonion_multiply");

            int localSize = CalculateOptimalWorkGroupSize1D(count);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)a).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)b).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(3u, count);
            kernel.Execute1D(count, localSize);
        }

        public void OctonionAdd(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int count)
        {
            if (!_kernelCache.TryGetValue("octonion_add", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: octonion_add");

            int totalElements = count * 8;
            int localSize = CalculateOptimalWorkGroupSize1D(totalElements);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)a).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)b).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(3u, count);
            kernel.Execute1D(totalElements, localSize);
        }

        public void OctonionLinearForward(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
            int batchSize, int inputFeatures, int outputFeatures)
        {
            if (!_kernelCache.TryGetValue("octonion_linear_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: octonion_linear_forward");

            int totalThreads = batchSize * outputFeatures;
            int localSize = CalculateOptimalWorkGroupSize1D(totalThreads);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)biases).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(4u, batchSize);
            kernel.SetArg(5u, inputFeatures);
            kernel.SetArg(6u, outputFeatures);
            kernel.Execute1D(totalThreads, localSize);
        }

        public void OctonionLinearBackwardInput(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer weights, IGpuBuffer gradInput,
            int batchSize, int inputFeatures, int outputFeatures)
        {
            if (!_kernelCache.TryGetValue("octonion_linear_backward_input", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: octonion_linear_backward_input");

            int totalThreads = batchSize * inputFeatures;
            int localSize = CalculateOptimalWorkGroupSize1D(totalThreads);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            kernel.SetArg(4u, batchSize);
            kernel.SetArg(5u, inputFeatures);
            kernel.SetArg(6u, outputFeatures);
            kernel.Execute1D(totalThreads, localSize);
        }

        public void OctonionLinearBackwardWeights(IGpuBuffer gradOutput, IGpuBuffer input, IGpuBuffer gradWeights,
            int batchSize, int inputFeatures, int outputFeatures)
        {
            if (!_kernelCache.TryGetValue("octonion_linear_backward_weights", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: octonion_linear_backward_weights");

            int totalThreads = outputFeatures * inputFeatures;
            int localSize = CalculateOptimalWorkGroupSize1D(totalThreads);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)gradWeights).Buffer.Handle);
            kernel.SetArg(3u, batchSize);
            kernel.SetArg(4u, inputFeatures);
            kernel.SetArg(5u, outputFeatures);
            kernel.Execute1D(totalThreads, localSize);
        }

        public void OctonionLinearBackwardBiases(IGpuBuffer gradOutput, IGpuBuffer gradBiases,
            int batchSize, int outputFeatures)
        {
            if (!_kernelCache.TryGetValue("octonion_linear_backward_biases", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: octonion_linear_backward_biases");

            int localSize = CalculateOptimalWorkGroupSize1D(outputFeatures);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)gradBiases).Buffer.Handle);
            kernel.SetArg(2u, batchSize);
            kernel.SetArg(3u, outputFeatures);
            kernel.Execute1D(outputFeatures, localSize);
        }

        #endregion

        #region Fused Kernel Operations

        public void HyperbolicLinearForwardFused(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
            int batchSize, int inputFeatures, int outputFeatures, float curvature, float epsilon)
            => HyperbolicLinearForward(input, weights, biases, output, batchSize, inputFeatures, outputFeatures, curvature, epsilon);

        public void OctonionLinearForwardFusedReLU(IGpuBuffer input, IGpuBuffer weights, IGpuBuffer biases, IGpuBuffer output,
            int batchSize, int inputFeatures, int outputFeatures)
        {
            if (!_kernelCache.TryGetValue("octonion_linear_forward_fused_relu", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: octonion_linear_forward_fused_relu");

            int totalOutputs = batchSize * outputFeatures;
            int localSize = CalculateOptimalWorkGroupSize1D(totalOutputs);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)weights).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)biases).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(4u, batchSize);
            kernel.SetArg(5u, inputFeatures);
            kernel.SetArg(6u, outputFeatures);
            kernel.Execute1D(totalOutputs, localSize);
        }

        #endregion

        #region Complex Tensor Operations

        public void ComplexMultiply(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int numPairs)
        {
            if (numPairs <= 0) return;
            if (numPairs * 2 > a.Size || numPairs * 2 > b.Size || numPairs * 2 > output.Size)
                throw new ArgumentException($"numPairs ({numPairs}) requires {numPairs * 2} elements but buffer sizes are a={a.Size}, b={b.Size}, out={output.Size}.");
            if (!_kernelCache.TryGetValue("complex_multiply", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: complex_multiply");
            int localSize = CalculateOptimalWorkGroupSize1D(numPairs);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)a).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)b).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(3u, numPairs);
            kernel.Execute1D(numPairs, localSize);
        }

        public void ComplexConjugate(IGpuBuffer input, IGpuBuffer output, int numPairs)
        {
            if (numPairs <= 0) return;
            if (numPairs * 2 > input.Size || numPairs * 2 > output.Size)
                throw new ArgumentException($"numPairs ({numPairs}) requires {numPairs * 2} elements but buffer sizes are in={input.Size}, out={output.Size}.");
            if (!_kernelCache.TryGetValue("complex_conjugate", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: complex_conjugate");
            int localSize = CalculateOptimalWorkGroupSize1D(numPairs);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(2u, numPairs);
            kernel.Execute1D(numPairs, localSize);
        }

        public void ComplexMagnitude(IGpuBuffer input, IGpuBuffer output, int numPairs)
        {
            if (numPairs <= 0) return;
            if (numPairs * 2 > input.Size)
                throw new ArgumentException($"numPairs ({numPairs}) requires {numPairs * 2} elements but input buffer has {input.Size}.");
            if (numPairs > output.Size)
                throw new ArgumentException($"numPairs ({numPairs}) exceeds output buffer size ({output.Size}).");

            if (!_kernelCache.TryGetValue("complex_magnitude_interleaved", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: complex_magnitude_interleaved");
            int localSize = CalculateOptimalWorkGroupSize1D(numPairs);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(2u, numPairs);
            kernel.Execute1D(numPairs, localSize);
        }

        // --- Split-buffer native Complex<T> operations (OpenCL dispatch) ---

        private void DispatchSplitComplex(string kernelName, IGpuBuffer[] buffers, int n, float? scalar = null)
        {
            if (n <= 0) return;
            if (!_kernelCache.TryGetValue(kernelName, out var kernel))
                throw new GpuCapabilityUnavailableException($"OpenCL kernel not found: {kernelName}. Register ComplexKernels.");
            int localSize = CalculateOptimalWorkGroupSize1D(n);
            uint argIdx = 0;
            foreach (var buf in buffers)
                kernel.SetArg(argIdx++, ((DirectOpenClGpuBuffer)buf).Buffer.Handle);
            if (scalar.HasValue)
                kernel.SetArg(argIdx++, scalar.Value);
            kernel.SetArg(argIdx, n);
            kernel.Execute1D(n, localSize);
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

        public void SplitComplexMultiply(IGpuBuffer aReal, IGpuBuffer aImag, IGpuBuffer bReal, IGpuBuffer bImag, IGpuBuffer outReal, IGpuBuffer outImag, int n)
            => DispatchSplitComplex("split_complex_multiply", [aReal, aImag, bReal, bImag, outReal, outImag], n);

        public void InterleaveComplex(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer interleaved, int n)
        {
            if (n <= 0) return;
            ValidateComplexLayoutBuffers(real, imag, interleaved, n, nameof(InterleaveComplex));
            DispatchSplitComplex("interleave_complex", [real, imag, interleaved], n);
        }

        public void DeinterleaveComplex(IGpuBuffer interleaved, IGpuBuffer real, IGpuBuffer imag, int n)
        {
            if (n <= 0) return;
            ValidateComplexLayoutBuffers(real, imag, interleaved, n, nameof(DeinterleaveComplex));
            DispatchSplitComplex("deinterleave_complex", [interleaved, real, imag], n);
        }

        public void SplitComplexConjugate(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outReal, IGpuBuffer outImag, int n)
            => DispatchSplitComplex("split_complex_conjugate", [inReal, inImag, outReal, outImag], n);

        public void SplitComplexMagnitude(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outMag, int n)
            => DispatchSplitComplex("split_complex_magnitude", [inReal, inImag, outMag], n);

        public void SplitComplexMagnitudeSquared(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outMagSq, int n)
            => DispatchSplitComplex("split_complex_magnitude_squared", [inReal, inImag, outMagSq], n);

        public void SplitComplexPhase(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outPhase, int n)
            => DispatchSplitComplex("split_complex_phase", [inReal, inImag, outPhase], n);

        public void SplitComplexFromPolar(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer outReal, IGpuBuffer outImag, int n)
            => DispatchSplitComplex("split_complex_from_polar", [mag, phase, outReal, outImag], n);

        public void SplitComplexScale(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outReal, IGpuBuffer outImag, float scalar, int n)
            => DispatchSplitComplex("split_complex_scale", [inReal, inImag, outReal, outImag], n, scalar);

        public void SplitComplexAdd(IGpuBuffer aReal, IGpuBuffer aImag, IGpuBuffer bReal, IGpuBuffer bImag, IGpuBuffer outReal, IGpuBuffer outImag, int n)
            => DispatchSplitComplex("split_complex_add", [aReal, aImag, bReal, bImag, outReal, outImag], n);

        public void SplitComplexCrossSpectral(IGpuBuffer xReal, IGpuBuffer xImag, IGpuBuffer yReal, IGpuBuffer yImag, IGpuBuffer outReal, IGpuBuffer outImag, int n)
            => DispatchSplitComplex("split_complex_cross_spectral", [xReal, xImag, yReal, yImag, outReal, outImag], n);

        public void SplitComplexTopK(IGpuBuffer inReal, IGpuBuffer inImag, IGpuBuffer outReal, IGpuBuffer outImag, int n, int k)
        {
            if (n <= 0 || k <= 0) return;
            // GPU magnitude + CPU threshold + GPU kernel
            if (!_kernelCache.TryGetValue("split_complex_topk", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: split_complex_topk");
            k = Math.Min(k, n);
            int localSize = CalculateOptimalWorkGroupSize1D(n);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)inReal).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)inImag).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)outReal).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)outImag).Buffer.Handle);
            kernel.SetArg(4u, k);
            kernel.SetArg(5u, n);
            kernel.Execute1D(n, localSize);
        }

        public void SoftmaxRows(IGpuBuffer input, IGpuBuffer output, int rows, int cols)
        {
            if (rows <= 0 || cols <= 0) return;
            if (!_kernelCache.TryGetValue("softmax_rows", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: softmax_rows");
            int localSize = CalculateOptimalWorkGroupSize1D(rows);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(2u, rows);
            kernel.SetArg(3u, cols);
            kernel.Execute1D(rows, localSize);
        }

        // ─── HRR binding primitives (issue #248) ────────────────────────

        private static void EnsureHrrMinSize(IGpuBuffer buffer, long required, string paramName)
        {
            if (buffer is null) throw new ArgumentNullException(paramName);
            if (buffer.Size < required)
                throw new ArgumentException(
                    $"{paramName} must contain at least {required} elements (got {buffer.Size}).",
                    paramName);
        }

        public void SplitComplexUnitPhaseCodebook(
            IGpuBuffer outReal, IGpuBuffer outImag, int seed, int V, int D, bool kPsk, int k)
        {
            if (V < 0) throw new ArgumentOutOfRangeException(nameof(V), "V must be >= 0.");
            if (D < 0) throw new ArgumentOutOfRangeException(nameof(D), "D must be >= 0.");
            if (V == 0 || D == 0) return;
            long total = (long)V * D;
            if (total > int.MaxValue) throw new ArgumentException($"V*D = {total} exceeds int.MaxValue.");
            if (kPsk && k <= 0) throw new ArgumentOutOfRangeException(nameof(k));
            int n = (int)total;
            EnsureHrrMinSize(outReal, n, nameof(outReal));
            EnsureHrrMinSize(outImag, n, nameof(outImag));
            if (!_kernelCache.TryGetValue("hrr_unit_phase_codebook", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: hrr_unit_phase_codebook");
            int localSize = CalculateOptimalWorkGroupSize1D(n);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)outReal).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)outImag).Buffer.Handle);
            kernel.SetArg(2u, seed);
            kernel.SetArg(3u, V);
            kernel.SetArg(4u, D);
            kernel.SetArg(5u, kPsk ? 1 : 0);
            kernel.SetArg(6u, k);
            kernel.Execute1D(n, localSize);
        }

        public void SplitComplexPhaseCoherenceDecode(
            IGpuBuffer codesReal, IGpuBuffer codesImag,
            IGpuBuffer queryReal, IGpuBuffer queryImag,
            IGpuBuffer outScores, int V, int D)
        {
            if (V <= 0 || D <= 0) return;
            long codeElems = (long)V * D;
            if (codeElems > int.MaxValue) throw new ArgumentException($"V*D = {codeElems} exceeds int.MaxValue.");
            EnsureHrrMinSize(codesReal, codeElems, nameof(codesReal));
            EnsureHrrMinSize(codesImag, codeElems, nameof(codesImag));
            EnsureHrrMinSize(queryReal, D, nameof(queryReal));
            EnsureHrrMinSize(queryImag, D, nameof(queryImag));
            EnsureHrrMinSize(outScores, V, nameof(outScores));
            if (!_kernelCache.TryGetValue("hrr_phase_coherence_decode", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: hrr_phase_coherence_decode");
            int localSize = CalculateOptimalWorkGroupSize1D(V);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)codesReal).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)codesImag).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)queryReal).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)queryImag).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)outScores).Buffer.Handle);
            kernel.SetArg(5u, V);
            kernel.SetArg(6u, D);
            kernel.Execute1D(V, localSize);
        }

        public void SplitComplexHrrBindAccumulate(
            IGpuBuffer keyCodeReal, IGpuBuffer keyCodeImag,
            IGpuBuffer valPermCodeReal, IGpuBuffer valPermCodeImag,
            IGpuBuffer keyIds, IGpuBuffer valIds,
            IGpuBuffer memoryReal, IGpuBuffer memoryImag,
            int N, int D)
        {
            if (N <= 0 || D <= 0) return;
            EnsureHrrMinSize(keyIds, N, nameof(keyIds));
            EnsureHrrMinSize(valIds, N, nameof(valIds));
            EnsureHrrMinSize(memoryReal, D, nameof(memoryReal));
            EnsureHrrMinSize(memoryImag, D, nameof(memoryImag));
            EnsureHrrMinSize(keyCodeReal, D, nameof(keyCodeReal));
            EnsureHrrMinSize(keyCodeImag, D, nameof(keyCodeImag));
            EnsureHrrMinSize(valPermCodeReal, D, nameof(valPermCodeReal));
            EnsureHrrMinSize(valPermCodeImag, D, nameof(valPermCodeImag));
            if (!_kernelCache.TryGetValue("hrr_bind_accumulate", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: hrr_bind_accumulate");
            int localSize = CalculateOptimalWorkGroupSize1D(D);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)keyCodeReal).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)keyCodeImag).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)valPermCodeReal).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)valPermCodeImag).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)keyIds).Buffer.Handle);
            kernel.SetArg(5u, ((DirectOpenClGpuBuffer)valIds).Buffer.Handle);
            kernel.SetArg(6u, ((DirectOpenClGpuBuffer)memoryReal).Buffer.Handle);
            kernel.SetArg(7u, ((DirectOpenClGpuBuffer)memoryImag).Buffer.Handle);
            kernel.SetArg(8u, N);
            kernel.SetArg(9u, D);
            kernel.Execute1D(D, localSize);
        }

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
        public void Atan2Elementwise(IGpuBuffer real, IGpuBuffer imag, IGpuBuffer output, int n)
        {
            if (n <= 0) return;
            if (!_kernelCache.TryGetValue("atan2_elementwise", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: atan2_elementwise");
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)imag).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)real).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(3u, n);
            kernel.Execute1D(n, CalculateOptimalWorkGroupSize1D(n));
        }

        /// <inheritdoc/>
        public void NormalizeRowsFused(IGpuBuffer input, IGpuBuffer output, int rows, int cols)
        {
            if (rows <= 0 || cols <= 0) return;
            if (!_kernelCache.TryGetValue("normalize_rows_fused", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: normalize_rows_fused");
            // Tree reduction requires a power-of-two local work-group size. Clamp to the
            // device's max work-group size via the backend's sizing helper.
            int ideal = CalculateOptimalWorkGroupSize1D(cols);
            int block = 32;
            int cap = Math.Min(ideal, cols);
            while (block * 2 <= cap) block *= 2;
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetLocalArg(2u, block * sizeof(float));
            kernel.SetArg(3u, rows);
            kernel.SetArg(4u, cols);
            kernel.Execute1D(rows * block, block);
        }

        /// <inheritdoc/>
        public void AnalyticSignalMask(IGpuBuffer specReal, IGpuBuffer specImag,
            IGpuBuffer outReal, IGpuBuffer outImag, int batch, int fftSize, int binLow, int binHigh)
        {
            if (batch <= 0 || fftSize <= 0) return;
            long totalL = (long)batch * fftSize;
            if (totalL <= 0 || totalL > int.MaxValue) return;
            int total = (int)totalL;
            if (!_kernelCache.TryGetValue("analytic_signal_mask", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: analytic_signal_mask");
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)specReal).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)specImag).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)outReal).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)outImag).Buffer.Handle);
            kernel.SetArg(4u, batch);
            kernel.SetArg(5u, fftSize);
            kernel.SetArg(6u, binLow);
            kernel.SetArg(7u, binHigh);
            kernel.Execute1D(total, CalculateOptimalWorkGroupSize1D(total));
        }

        /// <inheritdoc/>
        public void BispectrumGather(IGpuBuffer specReal, IGpuBuffer specImag,
            IGpuBuffer outReal, IGpuBuffer outImag, int maxF1, int maxF2)
        {
            if (maxF1 <= 0 || maxF2 <= 0) return;
            long totalL = (long)maxF1 * maxF2;
            if (totalL <= 0 || totalL > int.MaxValue) return;
            int total = (int)totalL;
            if (!_kernelCache.TryGetValue("bispectrum_gather", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: bispectrum_gather");
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)specReal).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)specImag).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)outReal).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)outImag).Buffer.Handle);
            kernel.SetArg(4u, maxF1);
            kernel.SetArg(5u, maxF2);
            kernel.Execute1D(total, CalculateOptimalWorkGroupSize1D(total));
        }

        /// <inheritdoc/>
        public void TrispectrumGather(IGpuBuffer specReal, IGpuBuffer specImag,
            IGpuBuffer outReal, IGpuBuffer outImag, int maxF1, int maxF2, int maxF3)
        {
            if (maxF1 <= 0 || maxF2 <= 0 || maxF3 <= 0) return;
            long totalL = (long)maxF1 * maxF2 * maxF3;
            if (totalL <= 0 || totalL > int.MaxValue) return;
            int total = (int)totalL;
            if (!_kernelCache.TryGetValue("trispectrum_gather", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: trispectrum_gather");
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)specReal).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)specImag).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)outReal).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)outImag).Buffer.Handle);
            kernel.SetArg(4u, maxF1);
            kernel.SetArg(5u, maxF2);
            kernel.SetArg(6u, maxF3);
            kernel.Execute1D(total, CalculateOptimalWorkGroupSize1D(total));
        }

        /// <inheritdoc/>
        public void CavityBounceInplace(IGpuBuffer workReal, IGpuBuffer workImag, int total, float invN)
        {
            if (total <= 0) return;
            if (!_kernelCache.TryGetValue("cavity_bounce_inplace", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: cavity_bounce_inplace");
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)workReal).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)workImag).Buffer.Handle);
            kernel.SetArg(2u, total);
            kernel.SetArg(3u, invN);
            kernel.Execute1D(total, CalculateOptimalWorkGroupSize1D(total));
        }

        /// <inheritdoc/>
        public void WidebandLogBinPool(IGpuBuffer magBuf, IGpuBuffer output,
            int totalSegBatch, int fftSize, int numBins, int usable)
        {
            if (totalSegBatch <= 0 || fftSize <= 0 || numBins <= 0 || usable <= 0) return;
            long totalL = (long)totalSegBatch * numBins;
            if (totalL <= 0 || totalL > int.MaxValue) return;
            int total = (int)totalL;
            if (!_kernelCache.TryGetValue("wideband_log_bin_pool", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: wideband_log_bin_pool");
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)magBuf).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(2u, totalSegBatch);
            kernel.SetArg(3u, fftSize);
            kernel.SetArg(4u, numBins);
            kernel.SetArg(5u, usable);
            kernel.Execute1D(total, CalculateOptimalWorkGroupSize1D(total));
        }

        /// <inheritdoc/>
        public void MelFilterbankApply(IGpuBuffer powerSpec, IGpuBuffer melFilters, IGpuBuffer melEnergy,
            int totalSegBatch, int specBins, int melBins)
        {
            if (totalSegBatch <= 0 || specBins <= 0 || melBins <= 0) return;
            long totalL = (long)totalSegBatch * melBins;
            if (totalL <= 0 || totalL > int.MaxValue) return;
            int total = (int)totalL;
            if (!_kernelCache.TryGetValue("mel_filterbank_apply", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: mel_filterbank_apply");
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)powerSpec).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)melFilters).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)melEnergy).Buffer.Handle);
            kernel.SetArg(3u, totalSegBatch);
            kernel.SetArg(4u, specBins);
            kernel.SetArg(5u, melBins);
            kernel.Execute1D(total, CalculateOptimalWorkGroupSize1D(total));
        }

        /// <inheritdoc/>
        public void MfccLog1p(IGpuBuffer input, IGpuBuffer output, int n)
        {
            if (n <= 0) return;
            if (!_kernelCache.TryGetValue("mfcc_log1p", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: mfcc_log1p");
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(2u, n);
            kernel.Execute1D(n, CalculateOptimalWorkGroupSize1D(n));
        }

        /// <inheritdoc/>
        public void PacPhaseBinMi(IGpuBuffer thetaPhase, IGpuBuffer gammaAmp, IGpuBuffer output,
            int batch, int numSamples, int numGammaBands, int gammaIdx)
        {
            if (batch <= 0) return;
            if (numSamples <= 0)
                throw new ArgumentOutOfRangeException(nameof(numSamples), "numSamples must be positive.");
            if (numGammaBands <= 0)
                throw new ArgumentOutOfRangeException(nameof(numGammaBands), "numGammaBands must be positive.");
            if (gammaIdx < 0 || gammaIdx >= numGammaBands)
                throw new ArgumentOutOfRangeException(nameof(gammaIdx), $"gammaIdx must be in [0, {numGammaBands}).");
            if (!_kernelCache.TryGetValue("pac_phase_bin_mi", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: pac_phase_bin_mi");
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)thetaPhase).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)gammaAmp).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(3u, batch);
            kernel.SetArg(4u, numSamples);
            kernel.SetArg(5u, numGammaBands);
            kernel.SetArg(6u, gammaIdx);
            kernel.Execute1D(batch, CalculateOptimalWorkGroupSize1D(batch));
        }

        #endregion

        #region Quantum Computing Operations

        public void QuantumMeasurement(IGpuBuffer realPart, IGpuBuffer imagPart, IGpuBuffer probabilities, int batchSize, int stateSize)
        {
            if (!_kernelCache.TryGetValue("quantum_measurement", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: quantum_measurement");

            int totalElements = batchSize * stateSize;
            int localSize = CalculateOptimalWorkGroupSize1D(totalElements);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)realPart).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)imagPart).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)probabilities).Buffer.Handle);
            kernel.SetArg(3u, batchSize);
            kernel.SetArg(4u, stateSize);
            kernel.Execute1D(totalElements, localSize);
        }

        public void NormalizeProbabilities(IGpuBuffer probabilities, int batchSize, int stateSize)
        {
            if (!_kernelCache.TryGetValue("normalize_probabilities", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: normalize_probabilities");

            int localSize = CalculateOptimalWorkGroupSize1D(batchSize);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)probabilities).Buffer.Handle);
            kernel.SetLocalArg(1u, localSize * sizeof(float));
            kernel.SetArg(2u, batchSize);
            kernel.SetArg(3u, stateSize);
            // Execute with batchSize work groups, each of localSize items
            kernel.Execute1D(batchSize * localSize, localSize);
        }

        public void ComplexMatVec(IGpuBuffer matReal, IGpuBuffer matImag, IGpuBuffer vecReal, IGpuBuffer vecImag,
            IGpuBuffer outReal, IGpuBuffer outImag, int batchSize, int dim)
        {
            if (!_kernelCache.TryGetValue("complex_matvec", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: complex_matvec");

            int totalElements = batchSize * dim;
            int localSize = CalculateOptimalWorkGroupSize1D(totalElements);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)matReal).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)matImag).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)vecReal).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)vecImag).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)outReal).Buffer.Handle);
            kernel.SetArg(5u, ((DirectOpenClGpuBuffer)outImag).Buffer.Handle);
            kernel.SetArg(6u, batchSize);
            kernel.SetArg(7u, dim);
            kernel.Execute1D(totalElements, localSize);
        }

        public void QuantumRotation(IGpuBuffer stateReal, IGpuBuffer stateImag, IGpuBuffer outReal, IGpuBuffer outImag,
            IGpuBuffer angles, int numQubits, int batchSize)
        {
            if (!_kernelCache.TryGetValue("quantum_rotation", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: quantum_rotation");

            int localSize = CalculateOptimalWorkGroupSize1D(batchSize);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)stateReal).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)stateImag).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)outReal).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)outImag).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)angles).Buffer.Handle);
            kernel.SetArg(5u, numQubits);
            kernel.SetArg(6u, batchSize);
            // Execute with batchSize work groups, each of localSize items
            kernel.Execute1D(batchSize * localSize, localSize);
        }

        public void MeasurementForward(IGpuBuffer input, IGpuBuffer output, int batchSize, int stateSize)
        {
            if (!_kernelCache.TryGetValue("measurement_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: measurement_forward");

            int localSize = CalculateOptimalWorkGroupSize1D(batchSize);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetLocalArg(2u, localSize * sizeof(float));
            kernel.SetArg(3u, batchSize);
            kernel.SetArg(4u, stateSize);
            // Execute with batchSize work groups, each of localSize items
            kernel.Execute1D(batchSize * localSize, localSize);
        }

        #endregion

        #region RNN (LSTM/GRU) Sequence Operations

        // ── Fused GLA (Gated Linear Attention) scan (#1464) ────────────────────────────────
        public void GlaScanForward(
            IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer gate, IGpuBuffer output,
            int batch, int seqLen, int modelDim, int numHeads, int headDim)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute GlaScanForward.");
            if (batch <= 0 || seqLen <= 0 || modelDim <= 0 || numHeads <= 0 || headDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch), "GLA dimensions must be positive.");
            if (modelDim != numHeads * headDim)
                throw new ArgumentException($"modelDim ({modelDim}) must equal numHeads * headDim ({numHeads * headDim}).");
            if (headDim > Kernels.GlaKernels.MaxHeadDim)
                throw new InvalidOperationException($"GLA headDim ({headDim}) exceeds max ({Kernels.GlaKernels.MaxHeadDim}).");
            if (!_kernelCache.TryGetValue("gla_scan_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: gla_scan_forward");

            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)q).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)k).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)gate).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(5u, batch);
            kernel.SetArg(6u, seqLen);
            kernel.SetArg(7u, modelDim);
            kernel.SetArg(8u, numHeads);
            kernel.SetArg(9u, headDim);

            int total = batch * numHeads * headDim;
            int localSize = CalculateOptimalWorkGroupSize1D(total);
            int globalSize = ((total + localSize - 1) / localSize) * localSize;
            kernel.Execute1D(globalSize, localSize);
        }

        // dQ/dK/dV (each [batch,seqLen,modelDim]) and dG ([batch,seqLen,numHeads]); dQ/dK/dG are
        // atomic accumulators and are zeroed internally below (no caller pre-zeroing required).
        public void GlaScanBackward(
            IGpuBuffer dOut, IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer gate,
            IGpuBuffer dQ, IGpuBuffer dK, IGpuBuffer dV, IGpuBuffer dG,
            int batch, int seqLen, int modelDim, int numHeads, int headDim)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute GlaScanBackward.");
            if (batch <= 0 || seqLen <= 0 || modelDim <= 0 || numHeads <= 0 || headDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch), "GLA dimensions must be positive.");
            if (modelDim != numHeads * headDim)
                throw new ArgumentException($"modelDim ({modelDim}) must equal numHeads * headDim ({numHeads * headDim}).");
            if (headDim > Kernels.GlaKernels.MaxHeadDim)
                throw new InvalidOperationException($"GLA headDim ({headDim}) exceeds max ({Kernels.GlaKernels.MaxHeadDim}).");
            if (!_kernelCache.TryGetValue("gla_scan_backward_slices", out var backward)
                || !_kernelCache.TryGetValue("gla_scan_backward_reduce_slices", out var reduceSlices))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: gla_scan_backward_slices");
            // The kernel's reductions assume full SliceThreads-item groups; a device or compiled kernel that cannot hold
            // that many leaves the op to another engine.
            if (backward.MaxWorkGroupSize < (ulong)Kernels.GlaKernels.SliceThreads)
                throw new GpuCapabilityUnavailableException(
                    $"gla_scan_backward_slices needs {Kernels.GlaKernels.SliceThreads} work items per group; this device allows {backward.MaxWorkGroupSize}.");

            // gla_scan_backward_slices: one work group per (batch, head, key-column slice), every reduction in a fixed
            // order and every output element stored (deterministic, no atomics, no zero-fill). State checkpoints every
            // `chunk` steps plus one chunk of recomputed states instead of the full trajectory (GlaScanCheckpoint). With
            // several slices dV/dG come out as per-slice partials that gla_scan_backward_reduce_slices adds in order.
            int nSlices = Kernels.GlaKernels.SliceCount(headDim);
            long groupsLong = checked((long)batch * numHeads * nSlices);
            long nVLong = checked((long)batch * seqLen * modelDim), nGLong = checked((long)batch * seqLen * numHeads);
            if (groupsLong * Kernels.GlaKernels.SliceThreads > int.MaxValue || (nVLong + nGLong) * nSlices > int.MaxValue)
                throw new ArgumentOutOfRangeException(nameof(batch), "GLA dimensions exceed OpenCL launch/buffer limits.");
            int nV = (int)nVLong, nG = (int)nGLong;
            var (chunk, ckptLen, scratchLen) = GlaScanCheckpoint.Plan(batch, seqLen, numHeads, headDim);
            using var ckptBuf = AllocateBuffer(ckptLen);
            using var scratchBuf = AllocateBuffer(scratchLen);
            using var vParts = nSlices > 1 ? AllocateBuffer(nSlices * nV) : null;
            using var gParts = nSlices > 1 ? AllocateBuffer(nSlices * nG) : null;
            var dvTarget = vParts ?? dV;
            var dgTarget = gParts ?? dG;
            uint arg = 0;
            backward.SetArg(arg++, ((DirectOpenClGpuBuffer)dOut).Buffer.Handle);
            backward.SetArg(arg++, ((DirectOpenClGpuBuffer)q).Buffer.Handle);
            backward.SetArg(arg++, ((DirectOpenClGpuBuffer)k).Buffer.Handle);
            backward.SetArg(arg++, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
            backward.SetArg(arg++, ((DirectOpenClGpuBuffer)gate).Buffer.Handle);
            backward.SetArg(arg++, ((DirectOpenClGpuBuffer)ckptBuf).Buffer.Handle);
            backward.SetArg(arg++, ((DirectOpenClGpuBuffer)scratchBuf).Buffer.Handle);
            backward.SetArg(arg++, ((DirectOpenClGpuBuffer)dQ).Buffer.Handle);
            backward.SetArg(arg++, ((DirectOpenClGpuBuffer)dK).Buffer.Handle);
            backward.SetArg(arg++, ((DirectOpenClGpuBuffer)dvTarget).Buffer.Handle);
            backward.SetArg(arg++, ((DirectOpenClGpuBuffer)dgTarget).Buffer.Handle);
            backward.SetArg(arg++, batch);
            backward.SetArg(arg++, seqLen);
            backward.SetArg(arg++, modelDim);
            backward.SetArg(arg++, numHeads);
            backward.SetArg(arg++, headDim);
            backward.SetArg(arg++, chunk);
            backward.SetArg(arg, nSlices);
            backward.Execute1D((int)groupsLong * Kernels.GlaKernels.SliceThreads, Kernels.GlaKernels.SliceThreads);
            if (vParts is null) return;

            int total = nV + nG;
            int localSize = CalculateOptimalWorkGroupSize1D(total);
            arg = 0;
            reduceSlices.SetArg(arg++, ((DirectOpenClGpuBuffer)vParts).Buffer.Handle);
            reduceSlices.SetArg(arg++, ((DirectOpenClGpuBuffer)gParts!).Buffer.Handle);
            reduceSlices.SetArg(arg++, ((DirectOpenClGpuBuffer)dV).Buffer.Handle);
            reduceSlices.SetArg(arg++, ((DirectOpenClGpuBuffer)dG).Buffer.Handle);
            reduceSlices.SetArg(arg++, nV);
            reduceSlices.SetArg(arg++, nG);
            reduceSlices.SetArg(arg, nSlices);
            reduceSlices.Execute1D(((total + localSize - 1) / localSize) * localSize, localSize);
        }

        // ── Fused xLSTM (mLSTM) scan forward (#1464) ────────────────────────────────────────
        public void XLstmScanForward(
            IGpuBuffer q, IGpuBuffer k, IGpuBuffer v,
            IGpuBuffer iGate, IGpuBuffer fGate, IGpuBuffer oGate, IGpuBuffer output,
            int batch, int seqLen, int modelDim, int numHeads, int headDim)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute XLstmScanForward.");
            if (batch <= 0 || seqLen <= 0 || modelDim <= 0 || numHeads <= 0 || headDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch), "xLSTM dimensions must be positive.");
            if (modelDim != numHeads * headDim)
                throw new ArgumentException($"modelDim ({modelDim}) must equal numHeads * headDim ({numHeads * headDim}).");
            if (headDim > Kernels.XLstmKernels.MaxHeadDim)
                throw new InvalidOperationException($"xLSTM headDim ({headDim}) exceeds max ({Kernels.XLstmKernels.MaxHeadDim}).");
            if (!_kernelCache.TryGetValue("xlstm_scan_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: xlstm_scan_forward");

            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)q).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)k).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)iGate).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)fGate).Buffer.Handle);
            kernel.SetArg(5u, ((DirectOpenClGpuBuffer)oGate).Buffer.Handle);
            kernel.SetArg(6u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(7u, batch);
            kernel.SetArg(8u, seqLen);
            kernel.SetArg(9u, modelDim);
            kernel.SetArg(10u, numHeads);
            kernel.SetArg(11u, headDim);

            int total = batch * numHeads;
            int localSize = CalculateOptimalWorkGroupSize1D(total);
            int globalSize = ((total + localSize - 1) / localSize) * localSize;
            kernel.Execute1D(globalSize, localSize);
        }

        // ── Fused Gated DeltaNet scan forward (#1464) ───────────────────────────────────────
        public void GatedDeltaNetScanForward(
            IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer alpha, IGpuBuffer beta, IGpuBuffer output,
            int batch, int seqLen, int modelDim, int numHeads, int headDim)
            => ((IGatedDeltaRuleForwardBackend)this).GatedDeltaNetScanForward(q, k, v, alpha, beta, output,
                batch, seqLen, modelDim, numHeads, headDim, GatedDeltaNetBackwardResolver.OriginalKeyScale(headDim), false);

        void IGatedDeltaRuleForwardBackend.GatedDeltaNetScanForward(
            IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer alpha, IGpuBuffer beta, IGpuBuffer output,
            int batch, int seqLen, int modelDim, int numHeads, int headDim, float keyScale, bool decayFirst)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute GatedDeltaNetScanForward.");
            if (batch <= 0 || seqLen <= 0 || modelDim <= 0 || numHeads <= 0 || headDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch), "GatedDeltaNet dimensions must be positive.");
            if (modelDim != numHeads * headDim)
                throw new ArgumentException($"modelDim ({modelDim}) must equal numHeads * headDim ({numHeads * headDim}).");
            if (headDim > Kernels.GatedDeltaNetKernels.MaxHeadDim)
                throw new InvalidOperationException($"GatedDeltaNet headDim ({headDim}) exceeds max ({Kernels.GatedDeltaNetKernels.MaxHeadDim}).");
            if (!_kernelCache.TryGetValue("gated_delta_scan_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: gated_delta_scan_forward");

            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)q).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)k).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)alpha).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)beta).Buffer.Handle);
            kernel.SetArg(5u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(6u, batch);
            kernel.SetArg(7u, seqLen);
            kernel.SetArg(8u, modelDim);
            kernel.SetArg(9u, numHeads);
            kernel.SetArg(10u, headDim);
            kernel.SetArg(11u, keyScale);
            kernel.SetArg(12u, decayFirst ? 1 : 0);

            int total = batch * numHeads * headDim;
            int localSize = CalculateOptimalWorkGroupSize1D(total);
            int globalSize = ((total + localSize - 1) / localSize) * localSize;
            kernel.Execute1D(globalSize, localSize);
        }

        void IGatedDeltaNetBackwardBackend.GatedDeltaNetScanBackward(
            IGpuBuffer dOut, IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer alpha, IGpuBuffer beta,
            IGpuBuffer dQ, IGpuBuffer dK, IGpuBuffer dV, IGpuBuffer dAlpha, IGpuBuffer dBeta,
            int batch, int seqLen, int modelDim, int numHeads, int headDim, float keyScale, bool decayFirst)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute GatedDeltaNetScanBackward.");
            if (batch <= 0 || seqLen <= 0 || modelDim <= 0 || numHeads <= 0 || headDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch), "GatedDeltaNet dimensions must be positive.");
            if (modelDim != numHeads * headDim)
                throw new ArgumentException($"modelDim ({modelDim}) must equal numHeads * headDim ({numHeads * headDim}).");
            if (headDim > Kernels.GatedDeltaNetKernels.MaxHeadDim)
                throw new InvalidOperationException($"GatedDeltaNet headDim ({headDim}) exceeds max ({Kernels.GatedDeltaNetKernels.MaxHeadDim}).");
            GatedDeltaNetBackwardResolver.ValidateBuffers(dOut, q, k, v, alpha, beta, dQ, dK, dV, dAlpha, dBeta, batch, seqLen, modelDim, numHeads);
            if (!_kernelCache.TryGetValue(GatedDeltaNetCheckpoint.KernelName, out var backward))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: " + GatedDeltaNetCheckpoint.KernelName);

            // Checkpointed, deterministic BPTT (GatedDeltaNetCheckpoint): O(sqrt(seqLen)) state memory per head instead
            // of the seqLen * headDim^2 trajectory, every gradient element written, nothing to clear first.
            var (chunk, headStride, workLen) = GatedDeltaNetCheckpoint.Plan(batch, seqLen, numHeads, headDim);
            // Disposed below and fully written before it is read: not charged toward the reclaim collections.
            IGpuBuffer workScratch;
            using (DeviceMemoryReclaim.EnterScopedScratch()) workScratch = AllocateBuffer(workLen);
            using var work = workScratch;
            int groups = batch * numHeads;
            // The kernel's private state row can push CL_KERNEL_WORK_GROUP_SIZE below the device maximum; its threads
            // stride over the rows, so any group size is correct.
            int localSize = GatedDeltaNetCheckpoint.GroupSize(headDim, ClampLocalSizeForKernel(backward, 256, 0));

            backward.SetArg(0u, ((DirectOpenClGpuBuffer)dOut).Buffer.Handle);
            backward.SetArg(1u, ((DirectOpenClGpuBuffer)q).Buffer.Handle);
            backward.SetArg(2u, ((DirectOpenClGpuBuffer)k).Buffer.Handle);
            backward.SetArg(3u, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
            backward.SetArg(4u, ((DirectOpenClGpuBuffer)alpha).Buffer.Handle);
            backward.SetArg(5u, ((DirectOpenClGpuBuffer)beta).Buffer.Handle);
            backward.SetArg(6u, ((DirectOpenClGpuBuffer)work).Buffer.Handle);
            backward.SetArg(7u, ((DirectOpenClGpuBuffer)dQ).Buffer.Handle);
            backward.SetArg(8u, ((DirectOpenClGpuBuffer)dK).Buffer.Handle);
            backward.SetArg(9u, ((DirectOpenClGpuBuffer)dV).Buffer.Handle);
            backward.SetArg(10u, ((DirectOpenClGpuBuffer)dAlpha).Buffer.Handle);
            backward.SetArg(11u, ((DirectOpenClGpuBuffer)dBeta).Buffer.Handle);
            SetScanDims(backward, 12u, batch, seqLen, modelDim, numHeads, headDim);
            backward.SetArg(17u, chunk);
            backward.SetArg(18u, headStride);
            backward.SetArg(19u, keyScale);
            backward.SetArg(20u, decayFirst ? 1 : 0);
            backward.Execute1D(checked(groups * localSize), localSize);
        }

        private static void SetScanDims(DirectOpenClKernel kernel, uint first, int batch, int seqLen, int modelDim,
            int numHeads, int headDim)
        {
            kernel.SetArg(first, batch);
            kernel.SetArg(first + 1, seqLen);
            kernel.SetArg(first + 2, modelDim);
            kernel.SetArg(first + 3, numHeads);
            kernel.SetArg(first + 4, headDim);
        }

        // ── Fused RG-LRU scan forward (#1464) ───────────────────────────────────────────────
        public void RgLruScanForward(
            IGpuBuffer value, IGpuBuffer recGate, IGpuBuffer inpGate, IGpuBuffer decay, IGpuBuffer output,
            int batch, int seqLen, int recDim)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute RgLruScanForward.");
            if (batch <= 0 || seqLen <= 0 || recDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch), "RG-LRU dimensions must be positive.");
            if (!_kernelCache.TryGetValue("rglru_scan_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: rglru_scan_forward");

            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)value).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)recGate).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)inpGate).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)decay).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(5u, batch);
            kernel.SetArg(6u, seqLen);
            kernel.SetArg(7u, recDim);

            int total = batch * recDim;
            int localSize = CalculateOptimalWorkGroupSize1D(total);
            int globalSize = ((total + localSize - 1) / localSize) * localSize;
            kernel.Execute1D(globalSize, localSize);
        }

        // ── Fused RWKV-4 WKV scan forward (#1464) ───────────────────────────────────────────
        public void Rwkv4WkvForward(
            IGpuBuffer r, IGpuBuffer k, IGpuBuffer v, IGpuBuffer timeDecay, IGpuBuffer timeFirst, IGpuBuffer output,
            int batch, int seqLen, int modelDim)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute Rwkv4WkvForward.");
            if (batch <= 0 || seqLen <= 0 || modelDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch), "RWKV-4 dimensions must be positive.");
            if (!_kernelCache.TryGetValue("rwkv4_wkv_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: rwkv4_wkv_forward");

            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)r).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)k).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)v).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)timeDecay).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)timeFirst).Buffer.Handle);
            kernel.SetArg(5u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(6u, batch);
            kernel.SetArg(7u, seqLen);
            kernel.SetArg(8u, modelDim);

            int total = batch * modelDim;
            int localSize = CalculateOptimalWorkGroupSize1D(total);
            int globalSize = ((total + localSize - 1) / localSize) * localSize;
            kernel.Execute1D(globalSize, localSize);
        }

        // ── Fused Mamba selective scan forward (#1464) ──────────────────────────────────────
        public void MambaSelectiveScanForward(
            IGpuBuffer x, IGpuBuffer delta, IGpuBuffer aLog, IGpuBuffer bParam, IGpuBuffer cParam, IGpuBuffer dParam,
            IGpuBuffer output, int batch, int seqLen, int innerDim, int stateDim)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute MambaSelectiveScanForward.");
            if (batch <= 0 || seqLen <= 0 || innerDim <= 0 || stateDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch), "Mamba dimensions must be positive.");
            if (stateDim > Kernels.MambaKernels.MaxStateDim)
                throw new InvalidOperationException($"Mamba stateDim ({stateDim}) exceeds max ({Kernels.MambaKernels.MaxStateDim}).");
            if (!_kernelCache.TryGetValue("mamba_selective_scan_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: mamba_selective_scan_forward");

            int total = batch * innerDim;

            // Global scratch for the scan state (one stateDim slice per work-item), replacing the old
            // per-work-item private float[256] that faulted on register-constrained GPUs (#775). The
            // kernel zero-inits its own slice, so no pre-fill is needed.
            using var hState = AllocateBuffer(total * stateDim);

            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)x).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)delta).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)aLog).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)bParam).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)cParam).Buffer.Handle);
            kernel.SetArg(5u, ((DirectOpenClGpuBuffer)dParam).Buffer.Handle);
            kernel.SetArg(6u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(7u, ((DirectOpenClGpuBuffer)hState).Buffer.Handle);
            kernel.SetArg(8u, batch);
            kernel.SetArg(9u, seqLen);
            kernel.SetArg(10u, innerDim);
            kernel.SetArg(11u, stateDim);

            int localSize = CalculateOptimalWorkGroupSize1D(total);
            int globalSize = ((total + localSize - 1) / localSize) * localSize;
            kernel.Execute1D(globalSize, localSize);
        }

        public void ComplexDiagonalSsmScanForward(
            IGpuBuffer input, IGpuBuffer transitionReal, IGpuBuffer transitionImag,
            IGpuBuffer inputMapReal, IGpuBuffer inputMapImag,
            IGpuBuffer outputMapReal, IGpuBuffer outputMapImag, IGpuBuffer skip,
            IGpuBuffer output, int batch, int time, int groups, int width, int state)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context is not initialized.");
            if (batch <= 0 || time <= 0 || groups <= 0 || width <= 0 || state <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch), "Complex diagonal SSM dimensions must be positive.");
            if (!_kernelCache.TryGetValue("complex_diagonal_ssm_scan_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: complex_diagonal_ssm_scan_forward");
            int total = batch * groups;
            using var stateR = AllocateBuffer(total * state);
            using var stateI = AllocateBuffer(total * state);
            IGpuBuffer[] buffers = { input, transitionReal, transitionImag, inputMapReal, inputMapImag,
                outputMapReal, outputMapImag, skip, output, stateR, stateI };
            for (uint i = 0; i < buffers.Length; i++) kernel.SetArg(i, ((DirectOpenClGpuBuffer)buffers[i]).Buffer.Handle);
            kernel.SetArg(11u, batch); kernel.SetArg(12u, time); kernel.SetArg(13u, groups); kernel.SetArg(14u, width); kernel.SetArg(15u, state);
            int local = CalculateOptimalWorkGroupSize1D(total);
            kernel.Execute1D(((total + local - 1) / local) * local, local);
        }

        public void MesaScanForward(
            IGpuBuffer q, IGpuBuffer k, IGpuBuffer v, IGpuBuffer initialWeights,
            IGpuBuffer regularization, IGpuBuffer output,
            IGpuBuffer workWeights, IGpuBuffer covariance,
            int batch, int time, int model, int heads, int headDim)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context is not initialized.");
            if (batch <= 0 || time <= 0 || model <= 0 || heads <= 0 || headDim <= 0 ||
                model != heads * headDim || headDim > 32)
                throw new ArgumentOutOfRangeException(nameof(batch), "Mesa dimensions are invalid or headDim exceeds 32.");
            if (!_kernelCache.TryGetValue("mesa_scan_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: mesa_scan_forward");
            IGpuBuffer[] buffers = { q, k, v, initialWeights, regularization, output, workWeights, covariance };
            for (uint i = 0; i < buffers.Length; i++) kernel.SetArg(i, ((DirectOpenClGpuBuffer)buffers[i]).Buffer.Handle);
            kernel.SetArg(8u, batch); kernel.SetArg(9u, time); kernel.SetArg(10u, model);
            kernel.SetArg(11u, heads); kernel.SetArg(12u, headDim);
            int total = batch * heads, local = CalculateOptimalWorkGroupSize1D(total);
            kernel.Execute1D(((total + local - 1) / local) * local, local);
        }

        public void RoutedDiagonalSsmScanForward(
            IGpuBuffer input, IGpuBuffer activeMask, IGpuBuffer transition, IGpuBuffer inputMap, IGpuBuffer outputMap, IGpuBuffer skip,
            IGpuBuffer output, IGpuBuffer stateScratch, int batch, int time, int model, int experts, int state)
        {
            if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context is not initialized.");
            if (batch <= 0 || time <= 0 || model <= 0 || experts <= 0 || state <= 0) throw new ArgumentOutOfRangeException(nameof(batch));
            if (!_kernelCache.TryGetValue("routed_diagonal_ssm_scan_forward", out var kernel)) throw new GpuCapabilityUnavailableException("OpenCL kernel not found: routed_diagonal_ssm_scan_forward");
            IGpuBuffer[] buffers = { input, activeMask, transition, inputMap, outputMap, skip, output, stateScratch }; for (uint i = 0; i < buffers.Length; i++) kernel.SetArg(i, ((DirectOpenClGpuBuffer)buffers[i]).Buffer.Handle);
            kernel.SetArg(8u, batch); kernel.SetArg(9u, time); kernel.SetArg(10u, model); kernel.SetArg(11u, experts); kernel.SetArg(12u, state);
            int total = batch * experts, local = CalculateOptimalWorkGroupSize1D(total); kernel.Execute1D(((total + local - 1) / local) * local, local);
        }

        // ── Fused Mamba-2 SSD scan forward (#1464) ──────────────────────────────────────────
        public void Mamba2SsdScanForward(
            IGpuBuffer x, IGpuBuffer delta, IGpuBuffer aLog, IGpuBuffer bParam, IGpuBuffer cParam, IGpuBuffer dParam,
            IGpuBuffer output, int batch, int seqLen, int innerDim, int numHeads, int headDim, int stateDim)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute Mamba2SsdScanForward.");
            if (batch <= 0 || seqLen <= 0 || innerDim <= 0 || numHeads <= 0 || headDim <= 0 || stateDim <= 0)
                throw new ArgumentOutOfRangeException(nameof(batch), "Mamba-2 dimensions must be positive.");
            if (innerDim != numHeads * headDim)
                throw new ArgumentException($"innerDim ({innerDim}) must equal numHeads * headDim ({numHeads * headDim}).");
            if (stateDim > Kernels.Mamba2Kernels.MaxStateDim)
                throw new InvalidOperationException($"Mamba-2 stateDim ({stateDim}) exceeds max ({Kernels.Mamba2Kernels.MaxStateDim}).");
            if (!_kernelCache.TryGetValue("mamba2_ssd_scan_forward", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: mamba2_ssd_scan_forward");

            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)x).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)delta).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)aLog).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)bParam).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)cParam).Buffer.Handle);
            kernel.SetArg(5u, ((DirectOpenClGpuBuffer)dParam).Buffer.Handle);
            kernel.SetArg(6u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(7u, batch);
            kernel.SetArg(8u, seqLen);
            kernel.SetArg(9u, innerDim);
            kernel.SetArg(10u, numHeads);
            kernel.SetArg(11u, headDim);
            kernel.SetArg(12u, stateDim);

            int total = batch * innerDim;
            int localSize = CalculateOptimalWorkGroupSize1D(total);
            int globalSize = ((total + localSize - 1) / localSize) * localSize;
            kernel.Execute1D(globalSize, localSize);
        }

        // ── Fused linear (LM head) + cross-entropy (#1464) ──────────────────────────────────
        public float FusedLinearCrossEntropyIndex(
            IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer targetIds, int n, int d, int vocab)
            => FusedCeLaunch("fused_linear_ce_index", hidden, weight, bias, targetIds, n, d, vocab);

        public float FusedLinearCrossEntropyDense(
            IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer target, int n, int d, int vocab)
            => FusedCeLaunch("fused_linear_ce_dense", hidden, weight, bias, target, n, d, vocab);

        public void FusedLinearCrossEntropyIndex(
            IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer targetIds,
            IGpuBuffer meanLoss, int n, int d, int vocab)
            => FusedCeLaunchResident("fused_linear_ce_index", hidden, weight, bias, targetIds, meanLoss, n, d, vocab);

        public void FusedLinearCrossEntropyDense(
            IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer target,
            IGpuBuffer meanLoss, int n, int d, int vocab)
            => FusedCeLaunchResident("fused_linear_ce_dense", hidden, weight, bias, target, meanLoss, n, d, vocab);

        private float FusedCeLaunch(
            string kernelName, IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer tgt, int n, int d, int vocab)
        {
            using var lossBuf = AllocateBuffer(1);
            FusedCeLaunchResident(kernelName, hidden, weight, bias, tgt, lossBuf, n, d, vocab);
            return DownloadBuffer(lossBuf)[0];
        }

        private void FusedCeLaunchResident(
            string kernelName, IGpuBuffer hidden, IGpuBuffer weight, IGpuBuffer bias, IGpuBuffer tgt,
            IGpuBuffer meanLoss, int n, int d, int vocab)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute FusedLinearCrossEntropy.");
            if (n <= 0 || d <= 0 || vocab <= 0)
                throw new ArgumentOutOfRangeException(nameof(n), "Fused CE dimensions (n, d, vocab) must be positive.");
            if (!_kernelCache.TryGetValue(kernelName, out var kernel))
                throw new GpuCapabilityUnavailableException($"OpenCL kernel not found: {kernelName}");

            Fill(meanLoss, 0f, 1);
            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)hidden).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)weight).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)bias).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)tgt).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)meanLoss).Buffer.Handle);
            kernel.SetArg(5u, n);
            kernel.SetArg(6u, d);
            kernel.SetArg(7u, vocab);

            int localSize = CalculateOptimalWorkGroupSize1D(n);
            int globalSize = ((n + localSize - 1) / localSize) * localSize;
            kernel.Execute1D(globalSize, localSize);
            Scale(meanLoss, meanLoss, 1f / n, 1);
        }

        public void LstmForwardSequence(
            IGpuBuffer input, IGpuBuffer hInit, IGpuBuffer cInit,
            IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer biasIh, IGpuBuffer biasHh,
            IGpuBuffer output, IGpuBuffer hFinal, IGpuBuffer cFinal,
            IGpuBuffer allH, IGpuBuffer allC, IGpuBuffer cacheGates,
            int seqLen, int batch, int inputSize, int hiddenSize)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute LstmForwardSequence.");

            if (seqLen <= 0)
                throw new ArgumentException($"seqLen must be positive, got {seqLen}", nameof(seqLen));
            if (batch <= 0)
                throw new ArgumentException($"batch must be positive, got {batch}", nameof(batch));
            if (inputSize <= 0)
                throw new ArgumentException($"inputSize must be positive, got {inputSize}", nameof(inputSize));
            if (hiddenSize <= 0)
                throw new ArgumentException($"hiddenSize must be positive, got {hiddenSize}", nameof(hiddenSize));

            if (!_kernelCache.TryGetValue("lstm_forward_sequence", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: lstm_forward_sequence");

            // One work-group per batch row: each work-item reads only its own row's previous hidden state, and the
            // kernel's barrier orders those reads only within a work-group. A generic work-group size let a row
            // straddle two groups and read a timestep its neighbour had not written yet.
            int maxHidden = MaxLstmSequenceHidden();
            if (hiddenSize > maxHidden)
                throw new InvalidOperationException(
                    $"LSTM forward sequence hiddenSize ({hiddenSize}) exceeds this device's work-group limit ({maxHidden}). " +
                    "Each batch row must fit in one work-group. Use cell-level LSTM operations instead.");
            int totalThreads = batch * hiddenSize;
            int localSize = hiddenSize;

            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)hInit).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)cInit).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)weightsIh).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)weightsHh).Buffer.Handle);
            kernel.SetArg(5u, ((DirectOpenClGpuBuffer)biasIh).Buffer.Handle);
            kernel.SetArg(6u, ((DirectOpenClGpuBuffer)biasHh).Buffer.Handle);
            kernel.SetArg(7u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(8u, ((DirectOpenClGpuBuffer)hFinal).Buffer.Handle);
            kernel.SetArg(9u, ((DirectOpenClGpuBuffer)cFinal).Buffer.Handle);
            kernel.SetArg(10u, ((DirectOpenClGpuBuffer)allH).Buffer.Handle);
            kernel.SetArg(11u, ((DirectOpenClGpuBuffer)allC).Buffer.Handle);
            kernel.SetArg(12u, ((DirectOpenClGpuBuffer)cacheGates).Buffer.Handle);
            kernel.SetArg(13u, seqLen);
            kernel.SetArg(14u, batch);
            kernel.SetArg(15u, inputSize);
            kernel.SetArg(16u, hiddenSize);

            kernel.Execute1D(totalThreads, localSize);
        }

        public void LstmBackwardSequence(
            IGpuBuffer gradOutput, IGpuBuffer allH, IGpuBuffer allC, IGpuBuffer cacheGates,
            IGpuBuffer hInit, IGpuBuffer cInit,
            IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer input,
            IGpuBuffer gradInput, IGpuBuffer gradHInit, IGpuBuffer gradCInit,
            IGpuBuffer gradWeightsIh, IGpuBuffer gradWeightsHh, IGpuBuffer gradBiasIh, IGpuBuffer gradBiasHh,
            int seqLen, int batch, int inputSize, int hiddenSize)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute LstmBackwardSequence.");

            if (seqLen <= 0)
                throw new ArgumentException($"seqLen must be positive, got {seqLen}", nameof(seqLen));
            if (batch <= 0)
                throw new ArgumentException($"batch must be positive, got {batch}", nameof(batch));
            if (inputSize <= 0)
                throw new ArgumentException($"inputSize must be positive, got {inputSize}", nameof(inputSize));
            if (hiddenSize <= 0)
                throw new ArgumentException($"hiddenSize must be positive, got {hiddenSize}", nameof(hiddenSize));

            // The forward cache interleaves i/f/g/o per hidden element; the shared
            // parallel backward consumes four contiguous gate planes per (time, batch).
            using var planarGates = AllocateBuffer(checked(seqLen * batch * 4 * hiddenSize));
            BatchedTranspose(cacheGates, planarGates, checked(seqLen * batch), hiddenSize, 4);
            PortableLstmSequence.Backward(this, LaunchBatch,
                gradOutput, allH, allC, planarGates, weightsIh, weightsHh, input,
                gradInput, gradHInit, gradCInit, gradWeightsIh, gradWeightsHh, gradBiasIh, gradBiasHh,
                seqLen, batch, inputSize, hiddenSize);
        }

        public void GruForwardSequence(
            IGpuBuffer input, IGpuBuffer hInit,
            IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer biasIh, IGpuBuffer biasHh,
            IGpuBuffer output, IGpuBuffer hFinal, IGpuBuffer allH, IGpuBuffer cacheGates,
            int seqLen, int batch, int inputSize, int hiddenSize)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute GruForwardSequence.");

            if (seqLen <= 0)
                throw new ArgumentException($"seqLen must be positive, got {seqLen}", nameof(seqLen));
            if (batch <= 0)
                throw new ArgumentException($"batch must be positive, got {batch}", nameof(batch));
            if (inputSize <= 0)
                throw new ArgumentException($"inputSize must be positive, got {inputSize}", nameof(inputSize));
            if (hiddenSize <= 0)
                throw new ArgumentException($"hiddenSize must be positive, got {hiddenSize}", nameof(hiddenSize));

            if (!_kernelCache.TryGetValue("gru_forward_sequence", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: gru_forward_sequence");

            int localSize = GruSequenceWorkGroupSize(hiddenSize);

            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)hInit).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)weightsIh).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)weightsHh).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)biasIh).Buffer.Handle);
            kernel.SetArg(5u, ((DirectOpenClGpuBuffer)biasHh).Buffer.Handle);
            kernel.SetArg(6u, ((DirectOpenClGpuBuffer)output).Buffer.Handle);
            kernel.SetArg(7u, ((DirectOpenClGpuBuffer)hFinal).Buffer.Handle);
            kernel.SetArg(8u, ((DirectOpenClGpuBuffer)allH).Buffer.Handle);
            kernel.SetArg(9u, ((DirectOpenClGpuBuffer)cacheGates).Buffer.Handle);
            kernel.SetArg(10u, seqLen);
            kernel.SetArg(11u, batch);
            kernel.SetArg(12u, inputSize);
            kernel.SetArg(13u, hiddenSize);

            // One work-group per batch row (the kernel synchronizes a row's hidden units with barriers).
            kernel.Execute1D(batch * localSize, localSize);
        }

        public void GruBackwardSequence(
            IGpuBuffer gradOutput, IGpuBuffer allH, IGpuBuffer cacheGates,
            IGpuBuffer weightsIh, IGpuBuffer weightsHh, IGpuBuffer input,
            IGpuBuffer gradInput, IGpuBuffer gradHInit, IGpuBuffer dHBuffer,
            IGpuBuffer gradWeightsIh, IGpuBuffer gradWeightsHh, IGpuBuffer gradBiasIh, IGpuBuffer gradBiasHh,
            int seqLen, int batch, int inputSize, int hiddenSize)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute GruBackwardSequence.");

            if (seqLen <= 0)
                throw new ArgumentException($"seqLen must be positive, got {seqLen}", nameof(seqLen));
            if (batch <= 0)
                throw new ArgumentException($"batch must be positive, got {batch}", nameof(batch));
            if (inputSize <= 0)
                throw new ArgumentException($"inputSize must be positive, got {inputSize}", nameof(inputSize));
            if (hiddenSize <= 0)
                throw new ArgumentException($"hiddenSize must be positive, got {hiddenSize}", nameof(hiddenSize));

            if (!_kernelCache.TryGetValue("gru_backward_sequence", out var kernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: gru_backward_sequence");

            int localSize = GruSequenceWorkGroupSize(hiddenSize);
            long localBytes = 4L * hiddenSize * sizeof(float);   // one step's r, z, n and r*n gate gradients
            if (LocalMemoryBytes > 0 && localBytes > LocalMemoryBytes)
                throw new InvalidOperationException(
                    $"GRU backward sequence needs {localBytes} bytes of local memory for hiddenSize {hiddenSize}; the device has {LocalMemoryBytes}.");

            // The kernel accumulates weight and bias gradients over batch rows and steps: start them at zero.
            Fill(gradWeightsIh, 0f, 3 * hiddenSize * inputSize);
            Fill(gradWeightsHh, 0f, 3 * hiddenSize * hiddenSize);
            Fill(gradBiasIh, 0f, 3 * hiddenSize);
            Fill(gradBiasHh, 0f, 3 * hiddenSize);

            kernel.SetArg(0u, ((DirectOpenClGpuBuffer)gradOutput).Buffer.Handle);
            kernel.SetArg(1u, ((DirectOpenClGpuBuffer)allH).Buffer.Handle);
            kernel.SetArg(2u, ((DirectOpenClGpuBuffer)cacheGates).Buffer.Handle);
            kernel.SetArg(3u, ((DirectOpenClGpuBuffer)weightsIh).Buffer.Handle);
            kernel.SetArg(4u, ((DirectOpenClGpuBuffer)weightsHh).Buffer.Handle);
            kernel.SetArg(5u, ((DirectOpenClGpuBuffer)input).Buffer.Handle);
            kernel.SetArg(6u, ((DirectOpenClGpuBuffer)gradInput).Buffer.Handle);
            kernel.SetArg(7u, ((DirectOpenClGpuBuffer)gradHInit).Buffer.Handle);
            kernel.SetArg(8u, ((DirectOpenClGpuBuffer)dHBuffer).Buffer.Handle);
            kernel.SetArg(9u, ((DirectOpenClGpuBuffer)gradWeightsIh).Buffer.Handle);
            kernel.SetArg(10u, ((DirectOpenClGpuBuffer)gradWeightsHh).Buffer.Handle);
            kernel.SetArg(11u, ((DirectOpenClGpuBuffer)gradBiasIh).Buffer.Handle);
            kernel.SetArg(12u, ((DirectOpenClGpuBuffer)gradBiasHh).Buffer.Handle);
            kernel.SetArg(13u, seqLen);
            kernel.SetArg(14u, batch);
            kernel.SetArg(15u, inputSize);
            kernel.SetArg(16u, hiddenSize);

            kernel.SetLocalArg(17u, (int)localBytes);
            kernel.Execute1D(batch * localSize, localSize);
        }

        /// <summary>Work-group size for the GRU sequence kernels: one group per batch row whose work-items stride over
        /// the hidden units, so a group of up to the device limit (a multiple of 64) covers any hidden size.</summary>
        private int GruSequenceWorkGroupSize(int hiddenSize)
        {
            int max = _maxWorkGroupSize > 0 ? (int)Math.Min(_maxWorkGroupSize, 1024UL) : 256;
            int size = ((hiddenSize + 63) / 64) * 64;
            return Math.Max(1, Math.Min(size, max));
        }

        public void GruCellBackward(
            IGpuBuffer gradH, IGpuBuffer gateR, IGpuBuffer gateZ, IGpuBuffer gateN, IGpuBuffer prevH,
            IGpuBuffer weightsHh,
            IGpuBuffer gradPrevH, IGpuBuffer gradGateR, IGpuBuffer gradGateZ, IGpuBuffer gradGateN,
            int batch, int hiddenSize)
        {
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context is not initialized. Cannot execute GruCellBackward.");

            if (batch <= 0)
                throw new ArgumentException($"batch must be positive, got {batch}", nameof(batch));
            if (hiddenSize <= 0)
                throw new ArgumentException($"hiddenSize must be positive, got {hiddenSize}", nameof(hiddenSize));

            // Step 1: Call gru_cell_backward to compute gate gradients and partial gradPrevH (direct path only)
            if (!_kernelCache.TryGetValue("gru_cell_backward", out var cellBackwardKernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: gru_cell_backward");

            int totalThreads = batch * hiddenSize;
            int localSize = CalculateOptimalWorkGroupSize1D(totalThreads);
            int globalSize = ((totalThreads + localSize - 1) / localSize) * localSize;

            cellBackwardKernel.SetArg(0u, ((DirectOpenClGpuBuffer)gradH).Buffer.Handle);
            cellBackwardKernel.SetArg(1u, ((DirectOpenClGpuBuffer)gateR).Buffer.Handle);
            cellBackwardKernel.SetArg(2u, ((DirectOpenClGpuBuffer)gateZ).Buffer.Handle);
            cellBackwardKernel.SetArg(3u, ((DirectOpenClGpuBuffer)gateN).Buffer.Handle);
            cellBackwardKernel.SetArg(4u, ((DirectOpenClGpuBuffer)prevH).Buffer.Handle);
            cellBackwardKernel.SetArg(5u, ((DirectOpenClGpuBuffer)weightsHh).Buffer.Handle);
            cellBackwardKernel.SetArg(6u, ((DirectOpenClGpuBuffer)gradPrevH).Buffer.Handle);
            cellBackwardKernel.SetArg(7u, ((DirectOpenClGpuBuffer)gradGateR).Buffer.Handle);
            cellBackwardKernel.SetArg(8u, ((DirectOpenClGpuBuffer)gradGateZ).Buffer.Handle);
            cellBackwardKernel.SetArg(9u, ((DirectOpenClGpuBuffer)gradGateN).Buffer.Handle);
            cellBackwardKernel.SetArg(10u, batch);
            cellBackwardKernel.SetArg(11u, hiddenSize);

            cellBackwardKernel.Execute1D(globalSize, localSize);

            // Step 2: Call gru_backward_prevh to compute full gradPrevH using all gate gradients
            // This overwrites the partial result from step 1 with the complete gradient
            if (!_kernelCache.TryGetValue("gru_backward_prevh", out var prevhKernel))
                throw new GpuCapabilityUnavailableException("OpenCL kernel not found: gru_backward_prevh");

            prevhKernel.SetArg(0u, ((DirectOpenClGpuBuffer)gradGateR).Buffer.Handle);
            prevhKernel.SetArg(1u, ((DirectOpenClGpuBuffer)gradGateZ).Buffer.Handle);
            prevhKernel.SetArg(2u, ((DirectOpenClGpuBuffer)gradGateN).Buffer.Handle);
            prevhKernel.SetArg(3u, ((DirectOpenClGpuBuffer)gradH).Buffer.Handle);
            prevhKernel.SetArg(4u, ((DirectOpenClGpuBuffer)gateR).Buffer.Handle);
            prevhKernel.SetArg(5u, ((DirectOpenClGpuBuffer)gateZ).Buffer.Handle);
            prevhKernel.SetArg(6u, ((DirectOpenClGpuBuffer)weightsHh).Buffer.Handle);
            prevhKernel.SetArg(7u, ((DirectOpenClGpuBuffer)gradPrevH).Buffer.Handle);
            prevhKernel.SetArg(8u, batch);
            prevhKernel.SetArg(9u, hiddenSize);

            prevhKernel.Execute1D(globalSize, localSize);
        }

        #endregion

        public void Dispose()
        {
            if (_disposed) return;

            // FAIL CLOSED FIRST. IsAvailable reads !_disposed, and teardown below disposes the
            // dynamic GEMM, the buffer pool, every cached kernel and program, and the context. Set
            // last, this flag would leave a window -- one that grows with the number of compiled
            // kernels -- where a concurrent caller holding the process-wide cached backend still
            // sees IsAvailable == true while _kernelCache is being cleared, and hits exactly the
            // KeyNotFoundException this guard exists to prevent.
            _disposed = true;

            DisposeCompiledCodegenKernels();
            DisposeGeneratedFusedKernels();
            DisposeKnowledgeDistillationKernels();
            _dynamicGemm?.Dispose();
            ReleaseWinogradFilterCache();
            lock (_normPartialsLock)
            {
                Synchronize();
                _normPartials?.Dispose();
                _normPartials = null;
            }
            _bufferPool.Dispose();
            lock (_constantIntTablesGate)
            {
                foreach (var table in _constantIntTables.Values) table.Dispose();
                _constantIntTables.Clear();
                foreach (var table in _evictedConstantIntTables) table.Dispose();
                _evictedConstantIntTables.Clear();
            }

            // Snapshot both collections to arrays before disposing their members.
            // A child's Dispose() (or a concurrent GPU finalizer under load) can
            // mutate the backing _kernelCache / _programs collection, which would
            // throw "Collection was modified" if we enumerated the live view.
            // Snapshotting decouples iteration from any such mutation, then we
            // clear the originals once.
            ReleaseIntegerKernels();
            var kernels = new List<DirectOpenClKernel>(_kernelCache.Values);
            foreach (var kernel in kernels)
            {
                kernel.Dispose();
            }
            _kernelCache.Clear();

            var programs = _programs.ToArray();
            foreach (var program in programs)
            {
                program.Dispose();
            }
            _programs.Clear();

            _context?.Dispose();
        }

        // o[0] = mean(i[0 .. sz)): the row sum times 1 / sz in the reduction's last launch. A row long enough to split is
        // summed in chunks across the compute units first (as SumAxis does), then the chunk partials are reduced and scaled.
        public void ReduceMean(IGpuBuffer i, IGpuBuffer o, int sz)
        {
            if (sz <= 0) return;
            if (_context == null)
                throw new GpuCapabilityUnavailableException("OpenCL context not available");
            int rowGroup = SumAxisRowGroupSize();
            if (rowGroup > 0 && _kernelCache.TryGetValue("reduce_mean", out var scaled)
                && _kernelCache.TryGetValue("sum_axis_rows_split", out var splitKernel))
            {
                var input = ((DirectOpenClGpuBuffer)i).Buffer;
                int length = sz;
                int chunks = 0, chunkLen = 0;
                if (sz >= SumAxisSplitMinReduce)
                {
                    chunks = (int)Math.Max(2, Math.Min(((long)sz + SumAxisSplitChunkMin - 1) / SumAxisSplitChunkMin,
                        4L * Math.Max(1, ComputeUnits)));
                    chunkLen = (int)(((long)sz + chunks - 1) / chunks);
                    chunks = (int)(((long)sz + chunkLen - 1) / chunkLen);
                }
                using var partial = chunks > 0 ? (DirectOpenClGpuBuffer)AllocateBuffer(chunks) : null;
                if (partial is not null)
                {
                    splitKernel.SetArg(0, input.Handle);
                    splitKernel.SetArg(1, partial.Buffer.Handle);
                    splitKernel.SetArg(2, sz);
                    splitKernel.SetArg(3, chunks);
                    splitKernel.SetArg(4, chunkLen);
                    splitKernel.Execute2D(chunks * rowGroup, 1, rowGroup, 1);
                    System.Threading.Interlocked.Increment(ref _sumAxisSplitLaunches);
                    input = partial.Buffer;
                    length = chunks;
                }
                scaled.SetArg(0, input.Handle);
                scaled.SetArg(1, ((DirectOpenClGpuBuffer)o).Buffer.Handle);
                scaled.SetArg(2, 1);
                scaled.SetArg(3, length);
                scaled.SetArg(4, 1f / sz);
                scaled.Execute1D(rowGroup, rowGroup);
                return;
            }
            SumAxis(i, o, 1, sz);
            Scale(o, o, 1f / sz, 1);
        }
        public void ClipKernel(IGpuBuffer i, IGpuBuffer o, float mn, float mx, int sz) { if (_context == null) return; var k = _kernelCache["clip_kernel"]; k.SetArg(0, ((DirectOpenClGpuBuffer)i).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(2, mn); k.SetArg(3, mx); k.SetArg(4, sz); k.Execute1D(sz, CalculateOptimalWorkGroupSize1D(sz)); }
        public void PowScalar(IGpuBuffer i, IGpuBuffer o, float ex, int sz) { if (_context == null) return; var k = _kernelCache["pow_scalar"]; k.SetArg(0, ((DirectOpenClGpuBuffer)i).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(2, ex); k.SetArg(3, sz); k.Execute1D(sz, CalculateOptimalWorkGroupSize1D(sz)); }
        public void FracKernel(IGpuBuffer i, IGpuBuffer o, int sz) { ExecuteActivation("frac_kernel", i, o, sz); }
        public void EyeKernel(IGpuBuffer o, int n) { if (_context == null) return; var k = _kernelCache["eye_kernel"]; k.SetArg(0, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(1, n); k.Execute1D(n * n, CalculateOptimalWorkGroupSize1D(n * n)); }
        public void OneHotKernel(IGpuBuffer idx, IGpuBuffer o, int bs, int nc) { if (_context == null) return; var k = _kernelCache["one_hot_kernel"]; k.SetArg(0, ((DirectOpenClGpuBuffer)idx).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(2, bs); k.SetArg(3, nc); k.Execute1D(bs * nc, CalculateOptimalWorkGroupSize1D(bs * nc)); }
        public void MaskedFillKernel(IGpuBuffer i, IGpuBuffer m, IGpuBuffer o, float fv, int sz) { if (_context == null) return; var k = _kernelCache["masked_fill_kernel"]; k.SetArg(0, ((DirectOpenClGpuBuffer)i).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)m).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(3, fv); k.SetArg(4, sz); k.Execute1D(sz, CalculateOptimalWorkGroupSize1D(sz)); }
        public void EqualsKernel(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int sz) { ExecuteScalarElementwise("equals_kernel", a, b, o, sz); }
        public void NotEqualsKernel(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int sz) { ExecuteScalarElementwise("not_equals_kernel", a, b, o, sz); }
        public void ClassifyFloat(IGpuBuffer a, IGpuBuffer c, int mode, int sz) { if (_context == null) return; var k = _kernelCache["classify_float"]; k.SetArg(0, ((DirectOpenClGpuBuffer)a).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)c).Buffer.Handle); k.SetArg(2, mode); k.SetArg(3, sz); k.Execute1D(sz, CalculateOptimalWorkGroupSize1D(sz)); }
        public void TakeAlongDim(IGpuBuffer input, IGpuBuffer indices, IGpuBuffer output, int outerSize, int axisOut, int innerSize, int axisIn) { if (_context == null) return; var k = _kernelCache["take_along_dim"]; k.SetArg(0, ((DirectOpenClGpuBuffer)input).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)indices).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(3, outerSize); k.SetArg(4, axisOut); k.SetArg(5, innerSize); k.SetArg(6, axisIn); int total = outerSize * axisOut * innerSize; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void Cross3(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int outerSize, int innerSize) { if (_context == null) return; var k = _kernelCache["cross3"]; k.SetArg(0, ((DirectOpenClGpuBuffer)a).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)b).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(3, outerSize); k.SetArg(4, innerSize); int total = outerSize * innerSize; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void Ldexp(IGpuBuffer input, IGpuBuffer exponents, IGpuBuffer output, int size) { if (_context == null) return; var k = _kernelCache["ldexp_kernel"]; k.SetArg(0, ((DirectOpenClGpuBuffer)input).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)exponents).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(3, size); k.Execute1D(size, CalculateOptimalWorkGroupSize1D(size)); }
        public void Kron2D(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int am, int an, int bp, int bq) { if (_context == null) return; var k = _kernelCache["kron2d"]; k.SetArg(0, ((DirectOpenClGpuBuffer)a).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)b).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(3, am); k.SetArg(4, an); k.SetArg(5, bp); k.SetArg(6, bq); int total = am * bp * an * bq; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void SearchSorted(IGpuBuffer sortedSeq, IGpuBuffer values, IGpuBuffer output, int seqLen, int numValues, int right) { if (_context == null) return; var k = _kernelCache["search_sorted"]; k.SetArg(0, ((DirectOpenClGpuBuffer)sortedSeq).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)values).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(3, seqLen); k.SetArg(4, numValues); k.SetArg(5, right); k.Execute1D(numValues, CalculateOptimalWorkGroupSize1D(numValues)); }
        public void NextAfter(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int size) { if (_context == null) return; var k = _kernelCache["next_after"]; k.SetArg(0, ((DirectOpenClGpuBuffer)a).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)b).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(3, size); k.Execute1D(size, CalculateOptimalWorkGroupSize1D(size)); }
        public void IndexWrite(IGpuBuffer output, IGpuBuffer indices, IGpuBuffer source, float fillValue, int mode, int outerSize, int idxAxis, int innerSize, int dstAxis) { if (_context == null) return; var k = _kernelCache["index_write"]; k.SetArg(0, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)indices).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)source).Buffer.Handle); k.SetArg(3, fillValue); k.SetArg(4, mode); k.SetArg(5, outerSize); k.SetArg(6, idxAxis); k.SetArg(7, innerSize); k.SetArg(8, dstAxis); int total = outerSize * dstAxis * innerSize; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void CDist(IGpuBuffer x1, IGpuBuffer x2, IGpuBuffer output, int m, int n, int d, float p) { if (_context == null) return; p = AiDotNet.Tensors.Engines.DirectGpuTensorEngine.KernelNormOrder(p); var k = _kernelCache["cdist"]; k.SetArg(0, ((DirectOpenClGpuBuffer)x1).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)x2).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(3, m); k.SetArg(4, n); k.SetArg(5, d); k.SetArg(6, p); int total = m * n; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void PDist(IGpuBuffer input, IGpuBuffer output, int n, int d, float p) { if (_context == null) return; p = AiDotNet.Tensors.Engines.DirectGpuTensorEngine.KernelNormOrder(p); var k = _kernelCache["pdist"]; k.SetArg(0, ((DirectOpenClGpuBuffer)input).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(2, n); k.SetArg(3, d); k.SetArg(4, p); int total = n * n; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void Histc(IGpuBuffer input, IGpuBuffer hist, int n, int bins, float mn, float mx) { if (_context == null) return; var k = _kernelCache["histc"]; k.SetArg(0, ((DirectOpenClGpuBuffer)input).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)hist).Buffer.Handle); k.SetArg(2, n); k.SetArg(3, bins); k.SetArg(4, mn); k.SetArg(5, mx); k.Execute1D(n, CalculateOptimalWorkGroupSize1D(n)); }
        public void BitonicStep(IGpuBuffer values, IGpuBuffer indices, int rowLen, int kk, int jj, int numRows, int descending) { if (_context == null) return; var k = _kernelCache["bitonic_step"]; k.SetArg(0, ((DirectOpenClGpuBuffer)values).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)indices).Buffer.Handle); k.SetArg(2, rowLen); k.SetArg(3, kk); k.SetArg(4, jj); k.SetArg(5, numRows); k.SetArg(6, descending); int total = numRows * rowLen; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void CopyRows(IGpuBuffer src, IGpuBuffer dst, int srcRowLen, int dstRowLen, int numRows, int copyLen) { if (_context == null) return; var k = _kernelCache["copy_rows"]; k.SetArg(0, ((DirectOpenClGpuBuffer)src).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)dst).Buffer.Handle); k.SetArg(2, srcRowLen); k.SetArg(3, dstRowLen); k.SetArg(4, numRows); k.SetArg(5, copyLen); int total = numRows * copyLen; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void Int32ToFloat(IGpuBuffer raw, IGpuBuffer output, int n) { if (_context == null) throw new GpuCapabilityUnavailableException("The OpenCL context is unavailable."); if (GpuBufferCapacity.IsEmptyLaunch(n)) return; GpuBufferCapacity.Require(raw, n, nameof(raw)); GpuBufferCapacity.Require(output, n, nameof(output)); var k = _kernelCache["int32_to_float"]; k.SetArg(0, ((DirectOpenClGpuBuffer)raw).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(2, n); k.Execute1D(n, CalculateOptimalWorkGroupSize1D(n)); }
        public void ScatterPositions(IGpuBuffer output, int srcDim, int inner, int n) { if (_context == null) throw new GpuCapabilityUnavailableException("The OpenCL context is unavailable."); if (GpuBufferCapacity.IsEmptyLaunch(n)) return; GpuBufferCapacity.RequirePositions(output, srcDim, inner, n); var k = _kernelCache["scatter_positions"]; k.SetArg(0, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(1, srcDim); k.SetArg(2, inner); k.SetArg(3, n); k.Execute1D(n, CalculateOptimalWorkGroupSize1D(n)); }
        public void IotaPad(IGpuBuffer idx, int l, int p, int numRows) { if (_context == null) return; var k = _kernelCache["iota_pad"]; k.SetArg(0, ((DirectOpenClGpuBuffer)idx).Buffer.Handle); k.SetArg(1, l); k.SetArg(2, p); k.SetArg(3, numRows); int total = numRows * p; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void Rwkv7Forward(IGpuBuffer r, IGpuBuffer kappa, IGpuBuffer kTilde, IGpuBuffer v, IGpuBuffer decayLogit, IGpuBuffer iclRate, IGpuBuffer output, IGpuBuffer sbuf, int batch, int seqLen, int modelDim, int numHeads, int headDim) { if (_context == null) return; var kk = _kernelCache["rwkv7_forward"]; kk.SetArg(0, ((DirectOpenClGpuBuffer)r).Buffer.Handle); kk.SetArg(1, ((DirectOpenClGpuBuffer)kappa).Buffer.Handle); kk.SetArg(2, ((DirectOpenClGpuBuffer)kTilde).Buffer.Handle); kk.SetArg(3, ((DirectOpenClGpuBuffer)v).Buffer.Handle); kk.SetArg(4, ((DirectOpenClGpuBuffer)decayLogit).Buffer.Handle); kk.SetArg(5, ((DirectOpenClGpuBuffer)iclRate).Buffer.Handle); kk.SetArg(6, ((DirectOpenClGpuBuffer)output).Buffer.Handle); kk.SetArg(7, ((DirectOpenClGpuBuffer)sbuf).Buffer.Handle); kk.SetArg(8, batch); kk.SetArg(9, seqLen); kk.SetArg(10, modelDim); kk.SetArg(11, numHeads); kk.SetArg(12, headDim); int total = batch * numHeads; kk.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void HierarchicalSoftmaxPaths(IGpuBuffer acts, IGpuBuffer output, int rows, int treeDepth, int numClasses) { if (_context == null) return; var k = _kernelCache["hsoftmax_paths"]; k.SetArg(0, ((DirectOpenClGpuBuffer)acts).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(2, rows); k.SetArg(3, treeDepth); k.SetArg(4, numClasses); int total = rows * numClasses; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void IsIn(IGpuBuffer elements, IGpuBuffer sortedTest, IGpuBuffer mask, int numElements, int testLen) { if (_context == null) return; var k = _kernelCache["isin"]; k.SetArg(0, ((DirectOpenClGpuBuffer)elements).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)sortedTest).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)mask).Buffer.Handle); k.SetArg(3, numElements); k.SetArg(4, testLen); k.Execute1D(numElements, CalculateOptimalWorkGroupSize1D(numElements)); }
        public void CopyBlock2D(IGpuBuffer block, IGpuBuffer output, int blockRows, int blockCols, int totalCols, int rowOff, int colOff) { if (_context == null) return; var k = _kernelCache["copy_block_2d"]; k.SetArg(0, ((DirectOpenClGpuBuffer)block).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(2, blockRows); k.SetArg(3, blockCols); k.SetArg(4, totalCols); k.SetArg(5, rowOff); k.SetArg(6, colOff); int total = blockRows * blockCols; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void Zeta(IGpuBuffer x, IGpuBuffer q, IGpuBuffer output, int size) { if (_context == null) return; var k = _kernelCache["zeta_kernel"]; k.SetArg(0, ((DirectOpenClGpuBuffer)x).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)q).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(3, size); k.Execute1D(size, CalculateOptimalWorkGroupSize1D(size)); }
        public void Polygamma(IGpuBuffer x, IGpuBuffer output, int n, int size) { if (_context == null) return; var k = _kernelCache["polygamma_kernel"]; k.SetArg(0, ((DirectOpenClGpuBuffer)x).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(2, n); k.SetArg(3, size); k.Execute1D(size, CalculateOptimalWorkGroupSize1D(size)); }
        public void ShiftedDiff(IGpuBuffer x, IGpuBuffer mask, int n) { if (_context == null) return; var k = _kernelCache["shifted_diff"]; k.SetArg(0, ((DirectOpenClGpuBuffer)x).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)mask).Buffer.Handle); k.SetArg(2, n); k.Execute1D(n, CalculateOptimalWorkGroupSize1D(n)); }
        public void ReflectPad1d(IGpuBuffer input, IGpuBuffer output, int batch, int l, int lp, int pad) { if (_context == null) return; var k = _kernelCache["reflect_pad_1d"]; k.SetArg(0, ((DirectOpenClGpuBuffer)input).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(2, batch); k.SetArg(3, l); k.SetArg(4, lp); k.SetArg(5, pad); int total = batch * lp; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void StftMagPhase(IGpuBuffer padded, IGpuBuffer window, IGpuBuffer mag, IGpuBuffer phase, int batch, int lp, int nFft, int hop, int numFrames, int numFreqs) { if (_context == null) return; var k = _kernelCache["stft_mag_phase"]; k.SetArg(0, ((DirectOpenClGpuBuffer)padded).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)window).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)mag).Buffer.Handle); k.SetArg(3, ((DirectOpenClGpuBuffer)phase).Buffer.Handle); k.SetArg(4, batch); k.SetArg(5, lp); k.SetArg(6, nFft); k.SetArg(7, hop); k.SetArg(8, numFrames); k.SetArg(9, numFreqs); int total = batch * numFreqs * numFrames; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void PhaseVocoder(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer newMag, IGpuBuffer newPhase, int leading, int numFrames, int numFreqs, int outFrames, float rate) { if (_context == null) return; var k = _kernelCache["phase_vocoder"]; k.SetArg(0, ((DirectOpenClGpuBuffer)mag).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)phase).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)newMag).Buffer.Handle); k.SetArg(3, ((DirectOpenClGpuBuffer)newPhase).Buffer.Handle); k.SetArg(4, leading); k.SetArg(5, numFrames); k.SetArg(6, numFreqs); k.SetArg(7, outFrames); k.SetArg(8, rate); int total = leading * numFreqs; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void BuildSpectrum(IGpuBuffer mag, IGpuBuffer phase, IGpuBuffer specRe, IGpuBuffer specIm, int batch, int numFreqs, int numFrames, int nFft) { if (_context == null) return; var k = _kernelCache["build_spectrum"]; k.SetArg(0, ((DirectOpenClGpuBuffer)mag).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)phase).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)specRe).Buffer.Handle); k.SetArg(3, ((DirectOpenClGpuBuffer)specIm).Buffer.Handle); k.SetArg(4, batch); k.SetArg(5, numFreqs); k.SetArg(6, numFrames); k.SetArg(7, nFft); int total = batch * numFrames; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void IstftFromSpectrum(IGpuBuffer specRe, IGpuBuffer specIm, IGpuBuffer window, IGpuBuffer result, IGpuBuffer windowSum, int batch, int numFrames, int nFft, int hop, int outputLength, int center) { if (_context == null) return; var k = _kernelCache["istft_from_spectrum"]; k.SetArg(0, ((DirectOpenClGpuBuffer)specRe).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)specIm).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)window).Buffer.Handle); k.SetArg(3, ((DirectOpenClGpuBuffer)result).Buffer.Handle); k.SetArg(4, ((DirectOpenClGpuBuffer)windowSum).Buffer.Handle); k.SetArg(5, batch); k.SetArg(6, numFrames); k.SetArg(7, nFft); k.SetArg(8, hop); k.SetArg(9, outputLength); k.SetArg(10, center); int total = batch * outputLength; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        private static DirectOpenClGpuBuffer RequireLiveStftBuffer(IGpuBuffer buffer) =>
            buffer is DirectOpenClGpuBuffer ocl && !ocl.IsReleased && ocl.Handle != IntPtr.Zero
                ? ocl
                : throw new ObjectDisposedException(nameof(IGpuBuffer), "An STFT backward operand was released before launch.");
        public void StftBackwardFrames(IGpuBuffer grad, IGpuBuffer magnitude, IGpuBuffer phase, IGpuBuffer frameGrad, int batch, int nFft, int numFrames, int numFreqs, int phaseTarget) { if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available"); int total = GpuBufferCapacity.RequireStftFrames(grad, magnitude, phase, frameGrad, batch, nFft, numFrames, numFreqs, phaseTarget); var g = RequireLiveStftBuffer(grad); var m = RequireLiveStftBuffer(magnitude); var p = RequireLiveStftBuffer(phase); var fg = RequireLiveStftBuffer(frameGrad); var k = _kernelCache["stft_backward_frames"]; k.SetArg(0, g.Buffer.Handle); k.SetArg(1, m.Buffer.Handle); k.SetArg(2, p.Buffer.Handle); k.SetArg(3, fg.Buffer.Handle); k.SetArg(4, batch); k.SetArg(5, nFft); k.SetArg(6, numFrames); k.SetArg(7, numFreqs); k.SetArg(8, phaseTarget); k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void StftBackwardSignal(IGpuBuffer frameGrad, IGpuBuffer window, IGpuBuffer gradSignal, int batch, int length, int pad, int nFft, int hop, int numFrames) { if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available"); int total = GpuBufferCapacity.RequireStftSignal(frameGrad, window, gradSignal, batch, length, pad, nFft, hop, numFrames); var fg = RequireLiveStftBuffer(frameGrad); var w = RequireLiveStftBuffer(window); var gs = RequireLiveStftBuffer(gradSignal); var k = _kernelCache["stft_backward_signal"]; k.SetArg(0, fg.Buffer.Handle); k.SetArg(1, w.Buffer.Handle); k.SetArg(2, gs.Buffer.Handle); k.SetArg(3, batch); k.SetArg(4, length); k.SetArg(5, pad); k.SetArg(6, nFft); k.SetArg(7, hop); k.SetArg(8, numFrames); k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void StftBackwardWindow(IGpuBuffer frameGrad, IGpuBuffer signal, IGpuBuffer gradWindow, int batch, int length, int pad, int nFft, int hop, int numFrames) { if (_context == null) throw new GpuCapabilityUnavailableException("OpenCL context not available"); int total = GpuBufferCapacity.RequireStftWindow(frameGrad, signal, gradWindow, batch, length, pad, nFft, hop, numFrames); var fg = RequireLiveStftBuffer(frameGrad); var s = RequireLiveStftBuffer(signal); var gw = RequireLiveStftBuffer(gradWindow); var k = _kernelCache["stft_backward_window"]; k.SetArg(0, fg.Buffer.Handle); k.SetArg(1, s.Buffer.Handle); k.SetArg(2, gw.Buffer.Handle); k.SetArg(3, batch); k.SetArg(4, length); k.SetArg(5, pad); k.SetArg(6, nFft); k.SetArg(7, hop); k.SetArg(8, numFrames); k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void IstftNormalize(IGpuBuffer result, IGpuBuffer windowSum, int total) { if (_context == null) return; var k = _kernelCache["istft_normalize"]; k.SetArg(0, ((DirectOpenClGpuBuffer)result).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)windowSum).Buffer.Handle); k.SetArg(2, total); k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void HistogramDD(IGpuBuffer samples, IGpuBuffer hist, IGpuBuffer bins, IGpuBuffer mins, IGpuBuffer maxs, int n, int d) { if (_context == null) return; var k = _kernelCache["histogramdd"]; k.SetArg(0, ((DirectOpenClGpuBuffer)samples).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)hist).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)bins).Buffer.Handle); k.SetArg(3, ((DirectOpenClGpuBuffer)mins).Buffer.Handle); k.SetArg(4, ((DirectOpenClGpuBuffer)maxs).Buffer.Handle); k.SetArg(5, n); k.SetArg(6, d); k.Execute1D(n, CalculateOptimalWorkGroupSize1D(n)); }
        public void MasksToBoxes(IGpuBuffer masks, IGpuBuffer output, int n, int h, int w) { if (_context == null) return; var k = _kernelCache["masks_to_boxes"]; k.SetArg(0, ((DirectOpenClGpuBuffer)masks).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(2, n); k.SetArg(3, h); k.SetArg(4, w); k.Execute1D(n, CalculateOptimalWorkGroupSize1D(n)); }
        public void PairwiseIou(IGpuBuffer boxes, IGpuBuffer iou, int n) { if (_context == null) return; var k = _kernelCache["pairwise_iou"]; k.SetArg(0, ((DirectOpenClGpuBuffer)boxes).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)iou).Buffer.Handle); k.SetArg(2, n); int total = n * n; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void LogicalOp(IGpuBuffer a, IGpuBuffer b, IGpuBuffer output, int mode, int n) { if (_context == null) return; var k = _kernelCache["logical_op"]; k.SetArg(0, ((DirectOpenClGpuBuffer)a).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)b).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(3, mode); k.SetArg(4, n); k.Execute1D(n, CalculateOptimalWorkGroupSize1D(n)); }
        public void LogicalNot(IGpuBuffer a, IGpuBuffer output, int n) { if (_context == null) return; var k = _kernelCache["logical_not"]; k.SetArg(0, ((DirectOpenClGpuBuffer)a).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(2, n); k.Execute1D(n, CalculateOptimalWorkGroupSize1D(n)); }
        public void GridSampleBackwardInputNhwc(IGpuBuffer gradOut, IGpuBuffer grid, IGpuBuffer gradIn, int batch, int h, int w, int c, int outH, int outW) { if (_context == null) return; var k = _kernelCache["gridsample_backward_input"]; k.SetArg(0, ((DirectOpenClGpuBuffer)gradOut).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)grid).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)gradIn).Buffer.Handle); k.SetArg(3, batch); k.SetArg(4, h); k.SetArg(5, w); k.SetArg(6, c); k.SetArg(7, outH); k.SetArg(8, outW); int total = batch * outH * outW * c; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void GridSampleBackwardGridNhwc(IGpuBuffer gradOut, IGpuBuffer input, IGpuBuffer grid, IGpuBuffer gradGrid, int batch, int h, int w, int c, int outH, int outW) { if (_context == null) return; var k = _kernelCache["gridsample_backward_grid"]; k.SetArg(0, ((DirectOpenClGpuBuffer)gradOut).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)input).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)grid).Buffer.Handle); k.SetArg(3, ((DirectOpenClGpuBuffer)gradGrid).Buffer.Handle); k.SetArg(4, batch); k.SetArg(5, h); k.SetArg(6, w); k.SetArg(7, c); k.SetArg(8, outH); k.SetArg(9, outW); int total = batch * outH * outW; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void ScatterReduce(IGpuBuffer output, IGpuBuffer source, IGpuBuffer index, int outerSize, int srcDim, int dstDim, int innerSize, int mode) { if (_context == null) return; var k = _kernelCache["scatter_reduce"]; k.SetArg(0, ((DirectOpenClGpuBuffer)output).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)source).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)index).Buffer.Handle); k.SetArg(3, outerSize); k.SetArg(4, srcDim); k.SetArg(5, dstDim); k.SetArg(6, innerSize); k.SetArg(7, mode); int total = outerSize * srcDim * innerSize; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void Unfold(IGpuBuffer src, IGpuBuffer dst, int outerSize, int dimSize, int innerSize, int nWindows, int size, int step) { if (_context == null) return; var k = _kernelCache["unfold"]; k.SetArg(0, ((DirectOpenClGpuBuffer)src).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)dst).Buffer.Handle); k.SetArg(2, outerSize); k.SetArg(3, dimSize); k.SetArg(4, innerSize); k.SetArg(5, nWindows); k.SetArg(6, size); k.SetArg(7, step); int total = outerSize * nWindows * innerSize * size; k.Execute1D(total, CalculateOptimalWorkGroupSize1D(total)); }
        public void OuterProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int M, int N) { if (_context == null) return; var k = _kernelCache["outer_product"]; k.SetArg(0, ((DirectOpenClGpuBuffer)a).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)b).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(3, M); k.SetArg(4, N); k.Execute1D(M * N, CalculateOptimalWorkGroupSize1D(M * N)); }
        public void BatchDotProduct(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int bs, int dim) { if (_context == null) return; var k = _kernelCache["batch_dot_product"]; k.SetArg(0, ((DirectOpenClGpuBuffer)a).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)b).Buffer.Handle); k.SetArg(2, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(3, bs); k.SetArg(4, dim); k.Execute1D(bs, CalculateOptimalWorkGroupSize1D(bs)); }
        public void GluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) { if (_context == null) return; var k = _kernelCache["glu_forward"]; k.SetArg(0, ((DirectOpenClGpuBuffer)i).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(2, os); k.SetArg(3, hd); k.Execute1D(os * hd, CalculateOptimalWorkGroupSize1D(os * hd)); }
        public void GeGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) { if (_context == null) return; var k = _kernelCache["geglu_forward"]; k.SetArg(0, ((DirectOpenClGpuBuffer)i).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(2, os); k.SetArg(3, hd); k.Execute1D(os * hd, CalculateOptimalWorkGroupSize1D(os * hd)); }
        public void ReGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) { if (_context == null) return; var k = _kernelCache["reglu_forward"]; k.SetArg(0, ((DirectOpenClGpuBuffer)i).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(2, os); k.SetArg(3, hd); k.Execute1D(os * hd, CalculateOptimalWorkGroupSize1D(os * hd)); }
        public void SwiGluForward(IGpuBuffer i, IGpuBuffer o, int os, int hd) { if (_context == null) return; if (TryServingDecodeSwiGlu(i, o, os, hd)) return; var k = _kernelCache["swiglu_forward"]; k.SetArg(0, ((DirectOpenClGpuBuffer)i).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(2, os); k.SetArg(3, hd); k.Execute1D(os * hd, CalculateOptimalWorkGroupSize1D(os * hd)); }
        public void BceLoss(IGpuBuffer p, IGpuBuffer t, IGpuBuffer l, int sz) { ExecuteElementwise("bce_loss", p, t, l, sz); }
        public void AddScalar(IGpuBuffer i, IGpuBuffer o, float sc, int sz) { if (_context == null) return; var k = _kernelCache["add_scalar"]; k.SetArg(0, ((DirectOpenClGpuBuffer)i).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(2, sc); k.SetArg(3, sz); k.Execute1D(sz, CalculateOptimalWorkGroupSize1D(sz)); }
        public void SubScalar(IGpuBuffer i, IGpuBuffer o, float sc, int sz) { if (_context == null) return; var k = _kernelCache["sub_scalar"]; k.SetArg(0, ((DirectOpenClGpuBuffer)i).Buffer.Handle); k.SetArg(1, ((DirectOpenClGpuBuffer)o).Buffer.Handle); k.SetArg(2, sc); k.SetArg(3, sz); k.Execute1D(sz, CalculateOptimalWorkGroupSize1D(sz)); }
        public void BroadcastAddLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => BroadcastLastOp("broadcast_add_last", a, b, o, os, isz);
        public void BroadcastSubLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => BroadcastLastOp("broadcast_sub_last", a, b, o, os, isz);
        public void BroadcastMulLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => BroadcastLastOp("broadcast_mul_last", a, b, o, os, isz);
        public void BroadcastDivLast(IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz) => BroadcastLastOp("broadcast_div_last", a, b, o, os, isz);
        private void BroadcastLastOp(string kernelName, IGpuBuffer a, IGpuBuffer b, IGpuBuffer o, int os, int isz)
        {
            if (_context == null || os <= 0 || isz <= 0) return;
            if ((isz & 3) == 0 && _kernelCache.TryGetValue(kernelName + "_vec4", out var vk))
            {
                int isz4 = isz >> 2;
                int total4 = checked(os * isz4);
                vk.SetArg(0, ((DirectOpenClGpuBuffer)a).Buffer.Handle);
                vk.SetArg(1, ((DirectOpenClGpuBuffer)b).Buffer.Handle);
                vk.SetArg(2, ((DirectOpenClGpuBuffer)o).Buffer.Handle);
                vk.SetArg(3, os);
                vk.SetArg(4, isz4);
                vk.Execute1D(total4, CalculateOptimalWorkGroupSize1D(total4));
                return;
            }
            var k = _kernelCache[kernelName];
            k.SetArg(0, ((DirectOpenClGpuBuffer)a).Buffer.Handle);
            k.SetArg(1, ((DirectOpenClGpuBuffer)b).Buffer.Handle);
            k.SetArg(2, ((DirectOpenClGpuBuffer)o).Buffer.Handle);
            k.SetArg(3, os);
            k.SetArg(4, isz);
            k.Execute1D(os * isz, CalculateOptimalWorkGroupSize1D(os * isz));
        }
    }

    /// <summary>
    /// OpenCL GPU buffer wrapper implementing IGpuBuffer.
    /// Uses pure P/Invoke with no managed GPU runtime dependency.
    /// </summary>
    internal sealed class DirectOpenClGpuBuffer : IGpuBuffer, IModelGpuBuffer, IPoolableGpuBuffer, IGpuBufferViewSource, IRetypableGpuBuffer
    {
        internal readonly DirectOpenClBuffer Buffer;
        private readonly IGpuBuffer? _viewParent;
        IGpuBuffer? IGpuBufferViewSource.ViewParent => _viewParent;
        private readonly Action<DirectOpenClGpuBuffer>? _returnToPool;
        private int _poolState;
        internal bool IsReleased => Volatile.Read(ref _poolState) != 0;
        private int _size;

        private int _elementType = (int)GpuElementType.Float32;
        public GpuElementType ElementType => (GpuElementType)Volatile.Read(ref _elementType);
        void IRetypableGpuBuffer.SetElementType(GpuElementType type) => Volatile.Write(ref _elementType, (int)type);
        public int Size => Volatile.Read(ref _size);
        public int Capacity => Buffer.Length;
        public long SizeInBytes => (long)Size * sizeof(float);
        public IntPtr Handle => IsReleased ? IntPtr.Zero : Buffer.Handle;

        // The DeviceMemoryReclaim epoch of this buffer's current charge (set at each allocation or pool hit).
        internal long ReclaimEpoch = -1;
        private long _reclaimChargeBytes;

        private long TakeReclaimEpoch() => Interlocked.Exchange(ref ReclaimEpoch, -1);

        /// <summary>Frees of OpenCL buffers collected without Dispose, run by the backend's next allocation.</summary>
        internal static readonly DeviceFreeQueue PendingFrees = new();

        private DeviceMemoryHold _memory; // what GpuMemoryStats counts for this memory
        void IModelGpuBuffer.AttachModelCharge(ModelGpuMemory.Charge charge) => _memory.AttachModelCharge(charge);

        /// <summary>Wraps an OpenCL buffer as a GPU buffer that may return itself to a pool on dispose.</summary>
        /// <param name="account">The device's memory counters, for a fresh allocation; null for a view or a pool's new
        /// wrapper of memory already counted.</param>
        /// <param name="logicalSize">Logical element count when smaller than the rounded physical bucket capacity, or -1 for full buffer length.</param>
        public DirectOpenClGpuBuffer(DirectOpenClBuffer buffer, Action<DirectOpenClGpuBuffer>? returnToPool = null,
            DeviceMemoryAccount? account = null, IGpuBuffer? viewParent = null, int logicalSize = -1)
        {
            Buffer = buffer;
            _viewParent = viewParent;
            _returnToPool = returnToPool;
            int resolvedSize = logicalSize >= 0 ? logicalSize : buffer.Length;
            if (resolvedSize > buffer.Length)
                throw new ArgumentOutOfRangeException(nameof(logicalSize), "Logical size cannot exceed physical buffer capacity.");
            _size = resolvedSize;
            long physicalBytes = (long)buffer.Length * sizeof(float);
            _reclaimChargeBytes = physicalBytes;
            _memory.OnAllocated(account, physicalBytes);
        }

        // A wrapper for a device buffer the GC collected: it enters the pool as pooled, like a disposed buffer.
        private static DirectOpenClGpuBuffer Pooled(DirectOpenClBuffer buffer, Action<DirectOpenClGpuBuffer> returnToPool,
            DeviceMemoryHold memory)
            => new DirectOpenClGpuBuffer(buffer, returnToPool) { _poolState = 1, _memory = memory };

        // An undisposed buffer (a result nothing references any more) goes back to its pool, like one disposed
        // explicitly: the pool hands it out again on the queue it last ran on, where in-order execution makes reuse
        // safe at once (PyTorch's caching allocator relies on the same stream order). Releasing it to the driver
        // instead waited on a completion marker, and a training loop that never synchronizes runs many steps ahead of
        // the device: every step's results sat in the retirement list (measured: ~500 retired buffers, 20-330 MB live
        // for a ~10 MB working set). The return runs on the next allocating thread, not the finalizer thread; a pooled
        // buffer is referenced by its pool, so it is never finalized while pooled. The device buffer goes back in a fresh
        // wrapper: resurrecting this one would promote it past generation 0, where the periodic gen-0 collection could
        // no longer reclaim it on its next lease. The inner buffer has no finalizer and keeps the queue it last ran on.
        ~DirectOpenClGpuBuffer()
        {
            if (_returnToPool is { } returnToPool && Interlocked.CompareExchange(ref _poolState, 2, 0) == 0)
            {
                DeviceMemoryReclaim.OnDeviceFinalized(Volatile.Read(ref _reclaimChargeBytes), TakeReclaimEpoch());
                var pooledBuffer = Buffer;
                var memory = _memory.TransferToLease();
                PendingFrees.Enqueue(() =>
                {
                    var lease = Pooled(pooledBuffer, returnToPool, memory);
                    try
                    {
                        returnToPool(lease);
                    }
                    catch (Exception)
                    {
                        lease.ReleaseCore();
                    }
                });
                return;
            }
            if (Interlocked.Exchange(ref _poolState, 2) == 2) return;
            _memory.OnFreed();
            DeviceMemoryReclaim.OnDeviceFinalized(Volatile.Read(ref _reclaimChargeBytes), TakeReclaimEpoch());
            var inner = Buffer;
            PendingFrees.Enqueue(inner.Dispose);
        }

        public float[] Download()
        {
            return Buffer.ToArray(Size);
        }

        public void Download(float[] destination)
        {
            Buffer.CopyToHost(destination, Size);
        }

        public void MarkRented(int size)
        {
            // A recycled allocation is a float buffer again until its new owner says otherwise.
            Volatile.Write(ref _elementType, (int)GpuElementType.Float32);
            if (size <= 0 || size > Capacity)
                throw new ArgumentOutOfRangeException(nameof(size));
            Volatile.Write(ref _size, size);
            Volatile.Write(ref _reclaimChargeBytes, (long)size * sizeof(float));
            Interlocked.Exchange(ref _poolState, 0);
            _memory.OnRented();
        }

        public void Release()
        {
            if (GpuBufferReleaseDeferral.IsActive && GpuBufferReleaseDeferral.TryDefer(ReleaseCore)) return;
            ReleaseCore();
        }

        private void ReleaseCore()
        {
            if (Interlocked.Exchange(ref _poolState, 2) == 2)
                return;
            GC.SuppressFinalize(this);
            _memory.OnFreed();
            DeviceMemoryReclaim.OnDeviceRelease(Volatile.Read(ref _reclaimChargeBytes), TakeReclaimEpoch());

            if (GpuBufferReleaseDeferral.IsActive && GpuBufferReleaseDeferral.TryDefer(Buffer.Dispose))
                return;

            Buffer.Dispose();
        }

        public void Dispose()
        {
            if (GpuBufferReleaseDeferral.IsActive && GpuBufferReleaseDeferral.TryDefer(DisposeCore))
                return;

            DisposeCore();
        }

        private void DisposeCore()
        {
            if (_returnToPool is not { } returnToPool)
            {
                ReleaseCore();
                return;
            }

            if (Interlocked.CompareExchange(ref _poolState, 2, 0) != 0)
                return;

            GC.SuppressFinalize(this);
            // Disposed by its owner, not abandoned to the finalizer: no collection is needed to get it back.
            // Hand the device buffer to the pool under a fresh wrapper (one lease, one wrapper, matching the finalizer
            // and CudaGpuBuffer.DetachForPool) so any stale holder of this wrapper stays permanently released even
            // after TryRent reuses the underlying OpenCL buffer.
            DeviceMemoryReclaim.OnDeviceRelease(Volatile.Read(ref _reclaimChargeBytes), TakeReclaimEpoch());
            var lease = Pooled(Buffer, returnToPool, _memory.TransferToLease());
            try
            {
                returnToPool(lease);
            }
            catch (Exception)
            {
                lease.ReleaseCore();
            }
        }
    }

    /// <summary>
    /// Contains GPU device information for diagnostics.
    /// </summary>
    public sealed class GpuDeviceInfo
    {
        /// <summary>
        /// Device name (e.g., "AMD Radeon RX 7900 XTX").
        /// </summary>
        public string DeviceName { get; set; } = string.Empty;

        /// <summary>
        /// Device vendor (e.g., "AMD", "NVIDIA", "Intel").
        /// </summary>
        public string DeviceVendor { get; set; } = string.Empty;

        /// <summary>
        /// Number of compute units (CUs for AMD, SMs for NVIDIA).
        /// </summary>
        public int ComputeUnits { get; set; }

        /// <summary>
        /// Global memory size in bytes.
        /// </summary>
        public long GlobalMemoryBytes { get; set; }

        /// <summary>
        /// Local (shared) memory size in bytes per work group.
        /// </summary>
        public long LocalMemoryBytes { get; set; }

        /// <summary>
        /// Maximum work items per work group.
        /// </summary>
        public int MaxWorkGroupSize { get; set; }

        /// <summary>
        /// Maximum work items per dimension.
        /// </summary>
        public ulong[] MaxWorkItemSizes { get; set; } = Array.Empty<ulong>();

        /// <summary>
        /// GPU clock frequency in MHz.
        /// </summary>
        public uint ClockFrequencyMHz { get; set; }

        /// <summary>
        /// Whether FP16 (half precision) is supported.
        /// </summary>
        public bool SupportsFp16 { get; set; }

        /// <summary>
        /// Whether subgroups/wavefronts are supported.
        /// </summary>
        public bool SupportsSubgroups { get; set; }

        /// <summary>
        /// Estimated theoretical peak GFLOPS (FP32).
        /// </summary>
        public double TheoreticalPeakGflops { get; set; }
    }

    /// <summary>
    /// Contains comprehensive GEMM profiling diagnostics.
    /// </summary>
    public sealed class GemmDiagnostics
    {
        // Matrix dimensions
        public int M { get; set; }
        public int N { get; set; }
        public int K { get; set; }

        // Kernel configuration
        public string KernelName { get; set; } = string.Empty;
        public int GlobalSizeX { get; set; }
        public int GlobalSizeY { get; set; }
        public int LocalSizeX { get; set; }
        public int LocalSizeY { get; set; }
        public int WorkItemsLaunched { get; set; }
        public int WorkGroupsLaunched { get; set; }

        // GPU timing (nanoseconds) - from OpenCL profiling events
        public bool IsProfilingAvailable { get; set; }
        public ulong QueueToSubmitNs { get; set; }
        public ulong SubmitToStartNs { get; set; }
        public ulong KernelExecutionNs { get; set; }
        public ulong TotalGpuTimeNs { get; set; }
        public string ProfilingError { get; set; } = string.Empty;

        // Wall clock timing (milliseconds) - fallback
        public double WallClockMs { get; set; }

        // Performance metrics
        public long FlopsRequired { get; set; }
        public long BytesTransferred { get; set; }
        public double ArithmeticIntensity { get; set; }
        public double AchievedGflops { get; set; }
        public double AchievedBandwidthGBps { get; set; }
        public double ComputeEfficiency { get; set; }

        // Bottleneck analysis
        public bool IsLikelyMemoryBound { get; set; }
    }

    /// <summary>
    /// OpenCL byte buffer wrapper implementing IGpuBuffer.
    /// Used for sparse matrix indices (1 byte per group of 4 elements).
    /// </summary>
    internal sealed class DirectOpenClGpuByteBuffer : IGpuBuffer, IModelGpuBuffer, IElementTypedByteBuffer
    {
        internal readonly DirectOpenClByteBuffer Buffer;
        private int _disposed;

        public GpuElementType ElementType { get; private set; } = GpuElementType.Unspecified;
        public int Size => _elementCount >= 0 ? _elementCount : Buffer.Length;
        private int _elementCount = -1; // set once the bytes are declared elements of a type
        void IElementTypedByteBuffer.DeclareElements(GpuElementType type, int count)
        {
            if (count < 0 || (long)count * GpuElementTypes.SizeInBytes(type) > SizeInBytes)
                throw new ArgumentOutOfRangeException(nameof(count), $"{count} {type} elements do not fit in {SizeInBytes} bytes.");
            ElementType = type;
            _elementCount = count;
        }
        public long SizeInBytes => Buffer.Length;
        public IntPtr Handle => Buffer.Handle;

        private DeviceMemoryHold _memory; // see DirectOpenClGpuBuffer
        void IModelGpuBuffer.AttachModelCharge(ModelGpuMemory.Charge charge) => _memory.AttachModelCharge(charge);

        public DirectOpenClGpuByteBuffer(DirectOpenClByteBuffer buffer, DeviceMemoryAccount? account = null)
        {
            Buffer = buffer;
            _memory.OnAllocated(account, buffer.Length);
        }

        ~DirectOpenClGpuByteBuffer()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            _memory.OnFreed();
            var inner = Buffer;
            DirectOpenClGpuBuffer.PendingFrees.Enqueue(inner.Dispose);
        }

        public byte[] Download()
        {
            return Buffer.ToArray();
        }

        public void Download(byte[] destination)
        {
            Buffer.CopyToHost(destination);
        }

        public void Upload(byte[] source)
        {
            Buffer.CopyFromHost(source);
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
                return;
            GC.SuppressFinalize(this);
            _memory.OnFreed();

            if (GpuBufferReleaseDeferral.IsActive && GpuBufferReleaseDeferral.TryDefer(Buffer.Dispose))
                return;

            Buffer.Dispose();
        }
    }
}
