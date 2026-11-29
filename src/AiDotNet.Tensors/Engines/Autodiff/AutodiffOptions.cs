// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.Autodiff;

/// <summary>
/// Process-wide switches of automatic differentiation: backward parallelism, buffer recycling and gradient deferral,
/// and their diagnostics.
/// </summary>
/// <remarks>
/// Each switch replaces an <c>AIDOTNET_*</c> environment variable, now deprecated: the variable is read only while its
/// switch has never been set, with a warning (naming the variable, never its value) the first time, and a set switch
/// always wins over it. They are read once, when the backward code is first used, so set them before the first backward pass.
/// </remarks>
public static class AutodiffOptions
{
    internal static readonly LegacyEnvironmentOption<long> BackwardMinWorkForParallelOption = new(
        "AIDOTNET_BWD_MIN_WORK", "AutodiffOptions.BackwardMinWorkForParallel", 256L * 1024,
        static v => long.TryParse(v, out long n) && n > 0 ? n : 256L * 1024, readEveryTime: false);

    /// <summary>Fewest elements of work a backward op runs in parallel for. Default: 262144. Replaces <c>AIDOTNET_BWD_MIN_WORK</c>.</summary>
    public static long BackwardMinWorkForParallel
    {
        get => BackwardMinWorkForParallelOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            BackwardMinWorkForParallelOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int?> BackwardMaxDegreeOfParallelismOption = new(
        "AIDOTNET_BWD_MAX_DOP", "AutodiffOptions.BackwardMaxDegreeOfParallelism", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: false);

    /// <summary>Most threads a backward op uses (capped at the processor count), or null for at most eight. Replaces <c>AIDOTNET_BWD_MAX_DOP</c>.</summary>
    public static int? BackwardMaxDegreeOfParallelism
    {
        get => BackwardMaxDegreeOfParallelismOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            BackwardMaxDegreeOfParallelismOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> BackwardRecyclingOption = new(
        "AIDOTNET_BACKWARD_RECYCLE", "AutodiffOptions.BackwardRecycling", true,
        static v => v is not ("0" or "false" or "False"), readEveryTime: false);

    /// <summary>Backward passes recycle their intermediate buffers. Default: on. Replaces <c>AIDOTNET_BACKWARD_RECYCLE</c>.</summary>
    public static bool BackwardRecycling { get => BackwardRecyclingOption.Value; set => BackwardRecyclingOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> BackwardRecyclingStressOption = new(
        "AIDOTNET_BACKWARD_RECYCLE_STRESS", "AutodiffOptions.BackwardRecyclingStress", false,
        static v => v is "1" or "true" or "True", readEveryTime: false);

    /// <summary>Diagnostic: backward recycling never reuses a released buffer (finds use-after-release). Default: off. Replaces <c>AIDOTNET_BACKWARD_RECYCLE_STRESS</c>.</summary>
    public static bool BackwardRecyclingStress { get => BackwardRecyclingStressOption.Value; set => BackwardRecyclingStressOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> BackwardRecyclingDirtyOption = new(
        "AIDOTNET_BACKWARD_RECYCLE_DIRTY", "AutodiffOptions.BackwardRecyclingDirty", false,
        static v => v is "1" or "true" or "True", readEveryTime: false);

    /// <summary>Diagnostic: recycled backward buffers are filled with NaN (finds reads before writes). Default: off. Replaces <c>AIDOTNET_BACKWARD_RECYCLE_DIRTY</c>.</summary>
    public static bool BackwardRecyclingDirty { get => BackwardRecyclingDirtyOption.Value; set => BackwardRecyclingDirtyOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CompiledBackwardOption = new(
        "AIDOTNET_COMPILED_BACKWARD", "AutodiffOptions.CompiledBackward", false,
        static v => !(v == "0" || string.Equals(v, "false", StringComparison.OrdinalIgnoreCase)), readEveryTime: false);

    /// <summary>Backward passes walk a compiled delegate chain instead of the tape. Default: off. Replaces <c>AIDOTNET_COMPILED_BACKWARD</c>.</summary>
    public static bool CompiledBackward { get => CompiledBackwardOption.Value; set => CompiledBackwardOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> TimeBackwardOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_BWD_TIMING", "AutodiffOptions.TimeBackward", readEveryTime: false);

    /// <summary>Diagnostic: times each backward op. Default: off. Replaces <c>AIDOTNET_BWD_TIMING</c>.</summary>
    public static bool TimeBackward { get => TimeBackwardOption.Value; set => TimeBackwardOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> GradientDeferralOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_GRAD_DEFER", "AutodiffOptions.GradientDeferral", readEveryTime: false);

    /// <summary>Gradient contributions are parked and summed once instead of added as they arrive. Default: on. Replaces <c>AIDOTNET_GRAD_DEFER</c>.</summary>
    public static bool GradientDeferral { get => GradientDeferralOption.Value; set => GradientDeferralOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> TapeOwnedArenaOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_TAPE_OWNED_ARENA", "AutodiffOptions.TapeOwnedArena", readEveryTime: false);

    /// <summary>A gradient tape owns the arena its forward allocated from. Default: on. Replaces <c>AIDOTNET_TAPE_OWNED_ARENA</c>.</summary>
    public static bool TapeOwnedArena { get => TapeOwnedArenaOption.Value; set => TapeOwnedArenaOption.Set(value); }
}
