// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Process-wide switches of engine selection: whether a GPU is detected at startup, whether the GPU may be used at
/// all, and whether the engine logs.
/// </summary>
/// <remarks>
/// Each switch replaces an <c>AIDOTNET_*</c> environment variable, now deprecated: the variable is read only while its
/// switch has never been set, with a warning (naming the variable, never its value) the first time, and a set switch
/// always wins over it. Both are read whenever the engine is selected or logs.
/// </remarks>
public static class EngineOptions
{
    internal static readonly LegacyEnvironmentOption<bool> DisableGpuOption = new(
        "AIDOTNET_DISABLE_GPU", "EngineOptions.DisableGpu", false,
        static v => true, readEveryTime: true);

    /// <summary>Keeps the process on the CPU engine: no GPU is detected or adopted, and no GPU runtime is loaded. Default: off. (The deprecated variable disabled the GPU when set to anything.) Replaces <c>AIDOTNET_DISABLE_GPU</c>.</summary>
    public static bool DisableGpu { get => DisableGpuOption.Value; set => DisableGpuOption.Set(value); }

    private static int s_autoDetectGpu;

    /// <summary>
    /// Opts the process in to GPU auto-detection: the first read of <see cref="AiDotNetEngine.Current"/> after this is
    /// set probes for a GPU and adopts it when one works. Default: off, so every machine starts on the CPU engine and
    /// the same program computes the same results whatever hardware it runs on.
    /// </summary>
    /// <remarks>
    /// Setting it to <c>false</c> cancels a detection that has not run yet; it does not demote a GPU engine already
    /// adopted (use <see cref="AiDotNetEngine.ResetToCpu"/> for that). The other ways to choose the GPU are unchanged:
    /// call <see cref="AiDotNetEngine.AutoDetectAndConfigureGpu()"/>, assign an engine to
    /// <see cref="AiDotNetEngine.Current"/>, or set <see cref="DirectGpu.GpuBackendOptions.RequiredBackend"/>.
    /// <see cref="DisableGpu"/> wins over this switch.
    /// </remarks>
    public static bool AutoDetectGpu
    {
        get => System.Threading.Volatile.Read(ref s_autoDetectGpu) != 0;
        set
        {
            System.Threading.Volatile.Write(ref s_autoDetectGpu, value ? 1 : 0);
            if (value) AiDotNetEngine.DeferGpuAutoDetection(DirectGpu.DirectGpuEngineOptions.VerboseInitialization);
            else AiDotNetEngine.CancelDeferredGpuAutoDetection();
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> QuietOption = new(
        "AIDOTNET_QUIET", "EngineOptions.Quiet", false,
        static v => true, readEveryTime: true);

    /// <summary>Silences the engine's own log lines, whatever a caller asks for. Default: off. (The deprecated variable silenced it when set to anything.) Replaces <c>AIDOTNET_QUIET</c>.</summary>
    public static bool Quiet { get => QuietOption.Value; set => QuietOption.Set(value); }
}
