// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System.Threading;

namespace AiDotNet.Tensors.Engines.Compilation;

/// <summary>Immutable execution settings for one model. Hardware limits and explicit process
/// opt-outs still apply. Calling an unrelated model never changes a process option.</summary>
internal sealed class ModelCompilationPolicy
{
    private static readonly AsyncLocal<ModelCompilationPolicy?> Local = new();

    internal static ModelCompilationPolicy? Current
    {
        get => Local.Value;
        set => Local.Value = value;
    }

    internal bool AllowTf32 { get; }
    internal bool EnableCudaGraphs { get; }
    internal bool Deterministic { get; }

    internal ModelCompilationPolicy(bool allowTf32, bool enableCudaGraphs, bool deterministic)
    {
        AllowTf32 = allowTf32;
        EnableCudaGraphs = enableCudaGraphs;
        Deterministic = deterministic;
    }

    // Both switches are off by default on standalone Tensors. A builder opts in to them
    // unless the user opted out on the process or requested eager execution on this model.
    internal static bool GraphEnabled(LegacyEnvironmentOption<bool> option, bool? explicitOverride = null)
        => Current is { } model
            ? model.EnableCudaGraphs && (explicitOverride ?? option.ValueWithDefault(true))
            : explicitOverride ?? option.Value;
}
