// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Process-wide switches of the CUDA backend's direct-PTX kernels: the master switch, the per-feature opt-ins for
/// kernels that have not been promoted to default, autotuning and the compiled-kernel caches.
/// </summary>
/// <remarks>
/// <para>Each switch replaces an <c>AIDOTNET_DIRECT_PTX*</c> (or <c>AIDOTNET_KERNEL_ARTIFACTS_DIR</c>) environment variable,
/// now deprecated: the variable is read only while its switch has never been set, with a warning the first time, and
/// a set switch always wins over it.</para>
/// <para>The feature gates are a process-start contract: the backend snapshots them the first time a direct-PTX kernel
/// is considered, so its launch path never re-reads them. Set them before the first GPU work; a set after that warns
/// that it does not apply.</para>
/// </remarks>
public static class DirectPtxOptions
{
    private const string Owner = nameof(DirectPtxOptions) + ".";
    private const string VariablePrefix = "AIDOTNET_DIRECT_PTX_";
    private const string GateConsumer = "the direct-PTX feature gates (snapshotted on first use)";

    internal static readonly LegacyEnvironmentOption<bool> EnabledOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_DIRECT_PTX", Owner + nameof(Enabled), readEveryTime: false);

    /// <summary>Every direct-PTX feature, promoted or not, runs where it applies. Default: off. Replaces
    /// <c>AIDOTNET_DIRECT_PTX=1</c>. Read once, on first use.</summary>
    public static bool Enabled { get => EnabledOption.Value; set => EnabledOption.Set(value); }

    private static IReadOnlyCollection<string>? s_enabledFeatures;
    private static int s_featuresConsumed;
    private static int s_lateFeatureSetWarned;

    /// <summary>
    /// The unpromoted direct-PTX features to run, by name: the suffix of the deprecated variable that opted into each
    /// (<c>ATTENTION</c>, <c>RESIDUAL_RMSNORM</c>, <c>VISION_NMS</c>, ...), case-insensitive. Null (the default) leaves the
    /// decision to the deprecated <c>AIDOTNET_DIRECT_PTX_&lt;FEATURE&gt;=1</c> variables; a set collection, even empty, wins
    /// over every one of them.
    /// </summary>
    public static IReadOnlyCollection<string>? EnabledFeatures
    {
        get => Volatile.Read(ref s_enabledFeatures);
        set
        {
            IReadOnlyCollection<string>? copy = value is null
                ? null
                : new HashSet<string>(value.Select(v => v.Trim().ToUpperInvariant()), StringComparer.Ordinal);
            Volatile.Write(ref s_enabledFeatures, copy);
            if (Volatile.Read(ref s_featuresConsumed) != 0 && Interlocked.Exchange(ref s_lateFeatureSetWarned, 1) == 0)
                System.Diagnostics.Trace.TraceWarning(
                    $"{Owner}{nameof(EnabledFeatures)} was set after {GateConsumer} had already taken their values; the new "
                    + $"value does not apply to them. Set {Owner}{nameof(EnabledFeatures)} before the first GPU work.");
        }
    }

    private static readonly ConcurrentDictionary<string, LegacyEnvironmentOption<bool>> s_featureVariables = new(StringComparer.Ordinal);

    /// <summary>
    /// Whether the feature the deprecated <paramref name="variable"/> (<c>AIDOTNET_DIRECT_PTX_&lt;FEATURE&gt;</c>) gated is
    /// opted into: by <see cref="EnabledFeatures"/> once set, else by the variable (<c>1</c>, warned once). The caller
    /// snapshots the result.
    /// </summary>
    internal static bool IsFeatureEnabled(string variable)
    {
        Volatile.Write(ref s_featuresConsumed, 1);
        if (!variable.StartsWith(VariablePrefix, StringComparison.Ordinal))
            throw new ArgumentException($"Not a direct-PTX feature variable: {variable}.", nameof(variable));
        if (Volatile.Read(ref s_enabledFeatures) is { } features)
            return features.Contains(variable.Substring(VariablePrefix.Length));
        return s_featureVariables.GetOrAdd(variable, static v => LegacyEnvironmentParse.DefaultOff(
            v, Owner + nameof(EnabledFeatures), readEveryTime: false)).Consume(GateConsumer);
    }

    internal static readonly LegacyEnvironmentOption<bool> AutotuneOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_DIRECT_PTX_AUTOTUNE", Owner + nameof(Autotune), readEveryTime: false);

    /// <summary>Direct-PTX kernels autotune their launch configurations. Default: on. Replaces
    /// <c>AIDOTNET_DIRECT_PTX_AUTOTUNE=0</c> (off).</summary>
    public static bool Autotune { get => AutotuneOption.Value; set => AutotuneOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int> CacheCapacityOption = new(
        "AIDOTNET_DIRECT_PTX_CACHE_CAPACITY", Owner + nameof(CacheCapacity), 32,
        static v => int.TryParse(v, out int n) && n is >= 4 and <= 256 ? n : 32, readEveryTime: false);

    /// <summary>Compiled direct-PTX modules kept in memory, 4 to 256. Default: 32. Read when the cache is created.
    /// Replaces <c>AIDOTNET_DIRECT_PTX_CACHE_CAPACITY</c>.</summary>
    public static int CacheCapacity
    {
        get => CacheCapacityOption.Value;
        set
        {
            if (value is < 4 or > 256) throw new ArgumentOutOfRangeException(nameof(value), value, "From 4 to 256.");
            CacheCapacityOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<string?> CubinCacheDirectoryOption = LegacyEnvironmentParse.Path(
        "AIDOTNET_DIRECT_PTX_CACHE_PATH", Owner + nameof(CubinCacheDirectory), readEveryTime: true);

    /// <summary>The directory linked direct-PTX cubins are cached in on disk, or null for
    /// <c>%LOCALAPPDATA%/AiDotNet/Tensors/DirectPtx</c>. Replaces <c>AIDOTNET_DIRECT_PTX_CACHE_PATH</c>.</summary>
    public static string? CubinCacheDirectory { get => CubinCacheDirectoryOption.Value; set => CubinCacheDirectoryOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> ExternalKernelArtifactsDirectoryOption = LegacyEnvironmentParse.Path(
        "AIDOTNET_KERNEL_ARTIFACTS_DIR", Owner + nameof(ExternalKernelArtifactsDirectory), readEveryTime: true);

    /// <summary>A directory of <c>*.kernel.json</c> external kernel artifacts a CUDA backend loads when its first tuned
    /// kernel slot is created, or null for none. Replaces <c>AIDOTNET_KERNEL_ARTIFACTS_DIR</c>.</summary>
    public static string? ExternalKernelArtifactsDirectory
    {
        get => ExternalKernelArtifactsDirectoryOption.Value;
        set => ExternalKernelArtifactsDirectoryOption.Set(value);
    }

    /// <summary>Tests: forgets the feature set and every feature variable's reading.</summary>
    internal static void ResetFeaturesForTests()
    {
        Volatile.Write(ref s_enabledFeatures, null);
        Volatile.Write(ref s_featuresConsumed, 0);
        Volatile.Write(ref s_lateFeatureSetWarned, 0);
        foreach (var option in s_featureVariables.Values) option.ResetForTests();
    }
}
