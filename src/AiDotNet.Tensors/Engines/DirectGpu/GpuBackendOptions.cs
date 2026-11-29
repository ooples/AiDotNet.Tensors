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
        }
    }

    private const string Owner = nameof(GpuBackendOptions) + ".";
    private static readonly GpuBackendType[] DefaultOrder = { GpuBackendType.Cuda, GpuBackendType.OpenCl, GpuBackendType.Hip };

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
    /// created.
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
        || !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(BackendOrderOption.Variable));

    /// <summary>Tests: back to never set, forgetting the deprecated variables' readings and warnings.</summary>
    internal static void ResetForTests()
    {
        BackendOrderOption.ResetForTests();
        StrictFp64FallbackOption.ResetForTests();
        ValidateGemmOption.ResetForTests();
        System.Threading.Volatile.Write(ref s_disabledReported, 0);
    }

    // The deprecated variable's list: none/disable(d) anywhere disables; auto/default add nothing; an unknown token is
    // skipped with a warning; a list naming no backend is the default order.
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
