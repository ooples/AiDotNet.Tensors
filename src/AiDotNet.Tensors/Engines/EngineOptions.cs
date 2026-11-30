// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Process-wide switches of engine selection: whether the GPU may be used at all, and whether the engine logs.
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

    internal static readonly LegacyEnvironmentOption<bool> QuietOption = new(
        "AIDOTNET_QUIET", "EngineOptions.Quiet", false,
        static v => true, readEveryTime: true);

    /// <summary>Silences the engine's own log lines, whatever a caller asks for. Default: off. (The deprecated variable silenced it when set to anything.) Replaces <c>AIDOTNET_QUIET</c>.</summary>
    public static bool Quiet { get => QuietOption.Value; set => QuietOption.Set(value); }
}
