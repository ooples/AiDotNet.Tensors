// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Process-wide backend-selection settings of the GPU engines (<see cref="DirectGpuEngine"/>,
/// <see cref="DirectGpuBackendFactory"/> and the engine <see cref="AiDotNetEngine"/> auto-detects).
/// </summary>
/// <remarks>
/// Backend detection tries CUDA first. When a CUDA backend cannot be created, detection moves on to the next backend
/// (OpenCL, HIP) or to the CPU, and always says so with a warning that names the CUDA failure. Set
/// <see cref="RequiredBackend"/> when running on anything else is an error: an engine that cannot create the
/// required backend then throws, naming why, instead of running on another backend or on the CPU.
/// </remarks>
public static class GpuBackendOptions
{
    internal static readonly LegacyEnvironmentOption<bool> OpenClKernelBinaryCacheOption = new(
        "AIDOTNET_DISABLE_KERNEL_CACHE", nameof(GpuBackendOptions) + "." + nameof(OpenClKernelBinaryCache), true,
        static v => !(string.Equals(v, "1", StringComparison.OrdinalIgnoreCase) || string.Equals(v, "true", StringComparison.OrdinalIgnoreCase)),
        readEveryTime: false);

    /// <summary>The OpenCL backend caches compiled program binaries on disk. Default: on. Replaces
    /// <c>AIDOTNET_DISABLE_KERNEL_CACHE=1</c> (off).</summary>
    public static bool OpenClKernelBinaryCache
    {
        get => OpenClKernelBinaryCacheOption.Value;
        set => OpenClKernelBinaryCacheOption.Set(value);
    }

    internal static readonly LegacyEnvironmentOption<bool> VulkanSynchronousSubmitOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_VULKAN_SYNC_SUBMIT", nameof(GpuBackendOptions) + "." + nameof(VulkanSynchronousSubmit), readEveryTime: false);

    /// <summary>
    /// Diagnostic: the Vulkan backend waits for every submission instead of letting dispatches run ahead of the host,
    /// so a device error surfaces at the op that caused it. Default: off. Read when a Vulkan backend is created.
    /// Replaces <c>AIDOTNET_VULKAN_SYNC_SUBMIT=1</c>.
    /// </summary>
    public static bool VulkanSynchronousSubmit
    {
        get => VulkanSynchronousSubmitOption.Value;
        set => VulkanSynchronousSubmitOption.Set(value);
    }

    private static int _requiredBackend = (int)GpuBackendType.None;

    /// <summary>
    /// The backend a GPU engine must run on, or <see cref="GpuBackendType.None"/> (the default) to take the first that
    /// works. Read when an engine is created; an engine that already exists keeps its backend.
    /// </summary>
    public static GpuBackendType RequiredBackend
    {
        get => (GpuBackendType)System.Threading.Volatile.Read(ref _requiredBackend);
        set
        {
            if (value is not (GpuBackendType.None or GpuBackendType.Cuda or GpuBackendType.OpenCl
                or GpuBackendType.Hip or GpuBackendType.Vulkan))
                throw new ArgumentOutOfRangeException(nameof(value), value,
                    "A GPU engine can be required to run on CUDA, OpenCL, HIP or Vulkan.");
            System.Threading.Volatile.Write(ref _requiredBackend, (int)value);
            // A requirement is an opt-in to the GPU: the next read of AiDotNetEngine.Current checks it, also when an
            // earlier read already settled on the CPU engine.
            if (value != GpuBackendType.None) AiDotNetEngine.OweDetectionForRequiredBackend();
        }
    }

    private const string Owner = nameof(GpuBackendOptions) + ".";
    // Read-only: handed out as the option's value, so callers must not be able to change the default for everyone.
    private static readonly IReadOnlyList<GpuBackendType> DefaultOrder =
        Array.AsReadOnly(new[] { GpuBackendType.Cuda, GpuBackendType.OpenCl, GpuBackendType.Hip });

    internal static readonly LegacyEnvironmentOption<IReadOnlyList<GpuBackendType>> BackendOrderOption = new(
        "AIDOTNET_DIRECTGPU_BACKENDS", Owner + nameof(BackendOrder), DefaultOrder, ParseLegacyBackendOrder,
        readEveryTime: true);
    internal static readonly LegacyEnvironmentOption<bool> StrictFp64FallbackOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_DIRECTGPU_STRICT_FP64", Owner + nameof(StrictFp64Fallback), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> ValidateGemmOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GEMM_VALIDATE", Owner + nameof(ValidateGemm), readEveryTime: false);
    private static int s_disabledReported;

    /// <summary>
    /// The backends a <see cref="DirectGpuEngine"/> tries, in order, taking the first that can be created. Default:
    /// CUDA, OpenCL, HIP (Vulkan only when listed). An empty list disables the direct GPU backends: engines run on the
    /// CPU, and say so with a warning. Ignored while <see cref="RequiredBackend"/> is set. Read when an engine is
    /// created, so set it before then: an engine already created keeps the backend it chose (or its CPU fallback),
    /// and a later change applies only to engines created afterwards.
    /// </summary>
    /// <remarks>
    /// Replaces the <c>AIDOTNET_DIRECTGPU_BACKENDS</c> environment variable (a comma-separated list, or <c>none</c>),
    /// now deprecated: it is read only while this has never been set, with a warning, and a set order always wins.
    /// </remarks>
    public static IReadOnlyList<GpuBackendType> BackendOrder
    {
        get => BackendOrderOption.Value;
        set
        {
            if (value is null) throw new ArgumentNullException(nameof(value));
            var order = new List<GpuBackendType>();
            foreach (var backend in value)
            {
                if (backend is not (GpuBackendType.Cuda or GpuBackendType.OpenCl or GpuBackendType.Hip or GpuBackendType.Vulkan))
                    throw new ArgumentOutOfRangeException(nameof(value), backend,
                        "A direct GPU backend order lists CUDA, OpenCL, HIP or Vulkan.");
                if (!order.Contains(backend)) order.Add(backend);
            }
            BackendOrderOption.Set(order.AsReadOnly());
        }
    }

    /// <summary>
    /// Double-precision work falls back to the CPU instead of running converted to single precision on the GPU (the
    /// package default; <see cref="Gpu.GpuExecutionPolicyScope"/> requests preservation per scope). Default: off.
    /// Replaces <c>AIDOTNET_DIRECTGPU_STRICT_FP64=1</c>.
    /// </summary>
    public static bool StrictFp64Fallback { get => StrictFp64FallbackOption.Value; set => StrictFp64FallbackOption.Set(value); }

    /// <summary>
    /// Diagnostic: checks every <see cref="DirectGpuEngine"/> GEMM result for non-finite values and recomputes it on the
    /// CPU when it has any. Costs a scan of each result. Default: off. Replaces <c>AIDOTNET_GEMM_VALIDATE=1</c>.
    /// </summary>
    public static bool ValidateGemm { get => ValidateGemmOption.Value; set => ValidateGemmOption.Set(value); }

    /// <summary>Whether the backend order was configured (set, or the deprecated variable is set) rather than defaulted.</summary>
    internal static bool IsBackendOrderConfigured
        => BackendOrderOption.IsSet
        || !string.IsNullOrWhiteSpace(BackendOrderOption.RawLegacyText);

    /// <summary>Tests: back to never set, forgetting the deprecated variables' readings and warnings.</summary>
    internal static void ResetForTests()
    {
        BackendOrderOption.ResetForTests();
        StrictFp64FallbackOption.ResetForTests();
        ValidateGemmOption.ResetForTests();
        System.Threading.Volatile.Write(ref s_disabledReported, 0);
    }

    // The deprecated variable's list: none/disable(d) anywhere disables; auto/default add nothing; an unknown token is
    // skipped with a warning; a list naming no backend is the default order. WebGPU and Metal throw, as the typed setter
    // does: they are real backends a direct GPU engine cannot host, so skipping them would run a different backend (or
    // the CPU) than the one asked for, silently.
    private static IReadOnlyList<GpuBackendType> ParseLegacyBackendOrder(string value)
    {
        var tokens = value.Split(new[] { ',', ';', ' ', '|' }, StringSplitOptions.RemoveEmptyEntries);
        foreach (var token in tokens)
            if (token.Trim().ToLowerInvariant() is "none" or "disable" or "disabled")
                return Array.Empty<GpuBackendType>();
        var order = new List<GpuBackendType>();
        foreach (var token in tokens)
        {
            GpuBackendType? backend = token.Trim().ToLowerInvariant() switch
            {
                "cuda" or "nvidia" or "nv" => GpuBackendType.Cuda,
                "opencl" or "ocl" => GpuBackendType.OpenCl,
                "hip" or "rocm" => GpuBackendType.Hip,
                "vulkan" or "vk" => GpuBackendType.Vulkan,
                "webgpu" or "wgpu" or "metal" => throw new GpuBackendConfigurationException(
                    $"{BackendOrderOption.Variable} lists '{token.Trim()}', which a direct GPU engine cannot run on: "
                    + "a direct GPU backend order lists CUDA, OpenCL, HIP or Vulkan. WebGPU runs through AsyncEngine."),
                "auto" or "default" or "" => null,
                _ => Unknown(token),
            };
            if (backend is { } b && !order.Contains(b)) order.Add(b);
        }
        return order.Count > 0 ? order.AsReadOnly() : DefaultOrder;

        static GpuBackendType? Unknown(string token)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"[DirectGpuEngine] Unknown backend token '{token}' in {BackendOrderOption.Variable}. Expected: cuda, opencl, hip, vulkan, auto, none.");
            return null;
        }
    }

    /// <summary>
    /// Whether <paramref name="exception"/> is a backend-selection configuration error: the engine factories that fall
    /// back to the CPU when a GPU engine cannot be created let it propagate, since the configuration, not the
    /// hardware, is at fault.
    /// </summary>
    internal static bool IsConfigurationError(Exception exception) => exception is GpuBackendConfigurationException;

    // An engine created with the direct GPU backends disabled says so where it is seen (the trace listeners and, once
    // per process, stderr): a run that silently trains on the CPU is the failure this exists to surface.
    internal static void WarnDirectGpuDisabled()
    {
        string source = BackendOrderOption.IsSet
            ? $"{nameof(GpuBackendOptions)}.{nameof(BackendOrder)} is empty"
            : $"the deprecated {BackendOrderOption.Variable} is 'none'";
        string message = $"[AiDotNet.Tensors] Direct GPU backends are disabled ({source}); running on the CPU.";
        System.Diagnostics.Trace.TraceWarning(message);
        if (System.Threading.Interlocked.Exchange(ref s_disabledReported, 1) != 0) return;
        try { Console.Error.WriteLine(message); }
        catch (System.IO.IOException) { }
        catch (ObjectDisposedException) { }
    }

    internal static readonly LegacyEnvironmentOption<string?> KernelCacheDirectoryOption = new(
        "AIDOTNET_KERNEL_CACHE_DIR", "GpuBackendOptions.KernelCacheDirectory", null,
        LegacyEnvironmentParse.Text, readEveryTime: true);

    /// <summary>Where CUDA and OpenCL kernel binaries are cached, or null for the per-user default. Replaces <c>AIDOTNET_KERNEL_CACHE_DIR</c>.</summary>
    public static string? KernelCacheDirectory { get => KernelCacheDirectoryOption.Value; set => KernelCacheDirectoryOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> MetalBufferPoolingOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_METAL_BUFFER_POOL", "GpuBackendOptions.MetalBufferPooling", readEveryTime: false);

    /// <summary>Metal buffers are pooled for reuse. Default: on. Replaces <c>AIDOTNET_METAL_BUFFER_POOL</c>.</summary>
    public static bool MetalBufferPooling { get => MetalBufferPoolingOption.Value; set => MetalBufferPoolingOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> VulkanBufferPoolingOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_VULKAN_BUFFER_POOL", "GpuBackendOptions.VulkanBufferPooling", readEveryTime: false);

    /// <summary>Vulkan buffers are pooled for reuse. Default: on. Replaces <c>AIDOTNET_VULKAN_BUFFER_POOL</c>.</summary>
    public static bool VulkanBufferPooling { get => VulkanBufferPoolingOption.Value; set => VulkanBufferPoolingOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> WebGpuBufferPoolingOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_WEBGPU_BUFFER_POOL", "GpuBackendOptions.WebGpuBufferPooling", readEveryTime: false);

    /// <summary>WebGPU buffers are pooled for reuse. Default: on. Replaces <c>AIDOTNET_WEBGPU_BUFFER_POOL</c>.</summary>
    public static bool WebGpuBufferPooling { get => WebGpuBufferPoolingOption.Value; set => WebGpuBufferPoolingOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> PeakGflopsOption = new(
        "AIDOTNET_GPU_PEAK_GFLOPS", "GpuBackendOptions.PeakGflops", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: true);

    /// <summary>The device's peak GFLOPS for GEMM profiling and roofline estimates, or null to estimate it. Replaces <c>AIDOTNET_GPU_PEAK_GFLOPS</c>.</summary>
    public static int? PeakGflops
    {
        get => PeakGflopsOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            PeakGflopsOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int?> BandwidthGbsOption = new(
        "AIDOTNET_GPU_BANDWIDTH_GBS", "GpuBackendOptions.BandwidthGbs", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: true);

    /// <summary>The device's memory bandwidth in GB/s for GEMM profiling and roofline estimates, or null to estimate it. Replaces <c>AIDOTNET_GPU_BANDWIDTH_GBS</c>.</summary>
    public static int? BandwidthGbs
    {
        get => BandwidthGbsOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            BandwidthGbsOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int?> OpenClComputeUnitsOption = new(
        "AIDOTNET_GPU_COMPUTE_UNITS", "GpuBackendOptions.OpenClComputeUnits", null,
        static v => int.TryParse(v, out int n) && n > 0 && n <= 256 ? n : (int?)null, readEveryTime: true);

    /// <summary>OpenCL: the compute-unit count kernels are tuned for, or null for what the device reports. In 1..256. Replaces <c>AIDOTNET_GPU_COMPUTE_UNITS</c>.</summary>
    public static int? OpenClComputeUnits
    {
        get => OpenClComputeUnitsOption.Value;
        set
        {
            if (value is <= 0 or > 256) throw new ArgumentOutOfRangeException(nameof(value), value, "In 1..256.");
            OpenClComputeUnitsOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int?> OpenClGemmMinSwizzleSizeOption = new(
        "AIDOTNET_GEMM_MIN_SWIZZLE_SIZE", "GpuBackendOptions.OpenClGemmMinSwizzleSize", null,
        static v => int.TryParse(v, out int n) && n >= 64 && n <= 4096 ? n : (int?)null, readEveryTime: false);

    /// <summary>OpenCL: the smallest GEMM dimension that uses the swizzled dynamic kernel, or null for the default. In 64..4096. Read when the dynamic GEMM is first used. Replaces <c>AIDOTNET_GEMM_MIN_SWIZZLE_SIZE</c>.</summary>
    public static int? OpenClGemmMinSwizzleSize
    {
        get => OpenClGemmMinSwizzleSizeOption.Value;
        set
        {
            if (value is < 64 or > 4096) throw new ArgumentOutOfRangeException(nameof(value), value, "In 64..4096.");
            OpenClGemmMinSwizzleSizeOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int?> OpenClGemmMinDynamicSizeOption = new(
        "AIDOTNET_GEMM_MIN_DYNAMIC_SIZE", "GpuBackendOptions.OpenClGemmMinDynamicSize", null,
        static v => int.TryParse(v, out int n) && n >= 32 && n <= 1024 ? n : (int?)null, readEveryTime: false);

    /// <summary>OpenCL: the smallest GEMM dimension that uses the dynamic kernel, or null for 256. In 32..1024. Read when the dynamic GEMM is first used. Replaces <c>AIDOTNET_GEMM_MIN_DYNAMIC_SIZE</c>.</summary>
    public static int? OpenClGemmMinDynamicSize
    {
        get => OpenClGemmMinDynamicSizeOption.Value;
        set
        {
            if (value is < 32 or > 1024) throw new ArgumentOutOfRangeException(nameof(value), value, "In 32..1024.");
            OpenClGemmMinDynamicSizeOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<string?> OpenClGemmVariantOption = new(
        "AIDOTNET_GEMM_VARIANT", "GpuBackendOptions.OpenClGemmVariant", null,
        LegacyEnvironmentParse.Text, readEveryTime: false);

    /// <summary>OpenCL: the dynamic GEMM kernel variant by name (case-insensitive), or null for <c>Adaptive</c>. Read when the dynamic GEMM is first used. Replaces <c>AIDOTNET_GEMM_VARIANT</c>.</summary>
    public static string? OpenClGemmVariant { get => OpenClGemmVariantOption.Value; set => OpenClGemmVariantOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> OpenClTraceGemmOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GEMM_TRACE", "GpuBackendOptions.OpenClTraceGemm", readEveryTime: true);

    /// <summary>Diagnostic, OpenCL: traces each GEMM's kernel choice. Default: off. Replaces <c>AIDOTNET_GEMM_TRACE</c>.</summary>
    public static bool OpenClTraceGemm { get => OpenClTraceGemmOption.Value; set => OpenClTraceGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> OpenClForceDirectGemmOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_FORCE_DIRECT", "GpuBackendOptions.OpenClForceDirectGemm", readEveryTime: true);

    /// <summary>OpenCL: every GEMM takes the direct kernel. Default: off. Replaces <c>AIDOTNET_FORCE_DIRECT</c>.</summary>
    public static bool OpenClForceDirectGemm { get => OpenClForceDirectGemmOption.Value; set => OpenClForceDirectGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> OpenClTimeGemmOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GEMM_TIMING", "GpuBackendOptions.OpenClTimeGemm", readEveryTime: true);

    /// <summary>Diagnostic, OpenCL: times the phases of each packed GEMM. Default: off. Replaces <c>AIDOTNET_GEMM_TIMING</c>.</summary>
    public static bool OpenClTimeGemm { get => OpenClTimeGemmOption.Value; set => OpenClTimeGemmOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> OpenClDiagnosticOutputOption = new(
        "AIDOTNET_GPU_VERBOSE", "OpenClBackend.DiagnosticOutput", true,
        static v => !(v.Equals("0", StringComparison.OrdinalIgnoreCase) || v.Equals("false", StringComparison.OrdinalIgnoreCase) || v.Equals("no", StringComparison.OrdinalIgnoreCase) || v.Equals("off", StringComparison.OrdinalIgnoreCase)), readEveryTime: false);
    internal static readonly LegacyEnvironmentOption<bool> OpenClPreciseMathOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_GPU_PRECISE_MATH", "GpuBackendOptions.OpenClPreciseMath", readEveryTime: true);

    /// <summary>OpenCL: programs build with precise IEEE-leaning math flags instead of fast math. Set before a backend is created. Default: off. Replaces <c>AIDOTNET_GPU_PRECISE_MATH</c>.</summary>
    public static bool OpenClPreciseMath { get => OpenClPreciseMathOption.Value; set => OpenClPreciseMathOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> OpenClAllowCpuDeviceOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_OPENCL_ALLOW_CPU", "GpuBackendOptions.OpenClAllowCpuDevice", readEveryTime: true);

    /// <summary>OpenCL: a CPU OpenCL device may be selected. Default: off. Replaces <c>AIDOTNET_OPENCL_ALLOW_CPU</c>.</summary>
    public static bool OpenClAllowCpuDevice { get => OpenClAllowCpuDeviceOption.Value; set => OpenClAllowCpuDeviceOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> DisableOpenClOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_DISABLE_OPENCL", "GpuBackendOptions.DisableOpenCl", readEveryTime: true);

    /// <summary>OpenCL is never probed. Default: off. Replaces <c>AIDOTNET_DISABLE_OPENCL</c>.</summary>
    public static bool DisableOpenCl { get => DisableOpenClOption.Value; set => DisableOpenClOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> OpenClTraceContextsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_OPENCL_TRACE_CONTEXTS", "GpuBackendOptions.OpenClTraceContexts", readEveryTime: false);

    /// <summary>Diagnostic, OpenCL: records where each context was created and reports the live ones at exit. Default: off. Replaces <c>AIDOTNET_OPENCL_TRACE_CONTEXTS</c>.</summary>
    public static bool OpenClTraceContexts { get => OpenClTraceContextsOption.Value; set => OpenClTraceContextsOption.Set(value); }

    // MatrixCoreGemm (bit 0, default on) and MatrixCoreReducedPrecision (bit 1) in one word, so a launch reads the pair
    // from one state (MatrixCorePolicy.Snapshot) and never combines one setting from before a change with one after.
    internal const int MatrixCoreGemmBit = 1, MatrixCoreReducedPrecisionBit = 2;
    private static int _matrixCoreFlags = MatrixCoreGemmBit;

    internal static int MatrixCoreFlags => System.Threading.Volatile.Read(ref _matrixCoreFlags);

    private static void SetMatrixCoreFlag(int bit, bool value)
    {
        int current, next;
        do
        {
            current = System.Threading.Volatile.Read(ref _matrixCoreFlags);
            next = value ? current | bit : current & ~bit;
        } while (System.Threading.Interlocked.CompareExchange(ref _matrixCoreFlags, next, current) != current);
    }

    /// <summary>
    /// The matrix units of the Vulkan, Metal, OpenCL and WebGPU backends (cooperative matrices, simdgroup matrices,
    /// subgroup matrix multiply-accumulate) may run GEMMs whose products are fp32 (fp32 inputs, fp32 accumulate: only
    /// the summation order differs from the FMA kernels). Default: on. Read at each launch. CUDA's tensor cores follow
    /// <see cref="CudaBackendOptions.AllowTf32"/> instead; HIP's MFMA kernels, which are fp32, follow
    /// <c>HipMatrixCoreOptions</c>.
    /// </summary>
    public static bool MatrixCoreGemm
    {
        get => (MatrixCoreFlags & MatrixCoreGemmBit) != 0;
        set => SetMatrixCoreFlag(MatrixCoreGemmBit, value);
    }

    /// <summary>
    /// Opt-in reduced precision on the matrix units of the Vulkan, Metal, OpenCL and WebGPU backends: their GEMMs may
    /// round fp32 inputs to fp16 (10-bit mantissa, as CUDA's TF32; finite only below 65504) and accumulate in fp32 where
    /// the device has no fp32 matrix unit. Default: off, so those backends' GEMMs stay fp32 exact unless asked. Needs
    /// <see cref="MatrixCoreGemm"/>. Read at each launch. When on, a backend that built fp16-input matrix GEMMs runs them
    /// in preference to its fp32 ones (they are the faster), even on a device that also has an fp32 matrix unit.
    /// </summary>
    public static bool MatrixCoreReducedPrecision
    {
        get => (MatrixCoreFlags & MatrixCoreReducedPrecisionBit) != 0;
        set => SetMatrixCoreFlag(MatrixCoreReducedPrecisionBit, value);
    }

    internal static string NameOf(GpuBackendType backend) => backend switch
    {
        GpuBackendType.Cuda => "cuda",
        GpuBackendType.OpenCl => "opencl",
        GpuBackendType.Hip => "hip",
        GpuBackendType.Vulkan => "vulkan",
        _ => backend.ToString().ToLowerInvariant(),
    };

    // Says that detection did not land on CUDA where it tried it, wherever it landed: the trace listeners and stderr,
    // since a run that silently trains on another backend (or the CPU) is the failure this exists to surface.
    internal static void WarnCudaFallback(string cudaFailure, string landedOn)
    {
        string message = $"[AiDotNet.Tensors] CUDA backend unavailable ({cudaFailure}); running on {landedOn} instead. "
            + $"Set {nameof(GpuBackendOptions)}.{nameof(RequiredBackend)} = {nameof(GpuBackendType)}.{nameof(GpuBackendType.Cuda)} "
            + "to make this an error.";
        System.Diagnostics.Trace.TraceWarning(message);
        try { Console.Error.WriteLine(message); }
        catch (System.IO.IOException) { }
        catch (ObjectDisposedException) { }
    }
}

/// <summary>A GPU backend selection that names a backend the engine cannot run on.</summary>
internal sealed class GpuBackendConfigurationException : InvalidOperationException
{
    internal GpuBackendConfigurationException(string message) : base(message) { }
}
