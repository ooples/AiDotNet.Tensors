// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Process-wide switches of CPU parallelism: the cores and threads CPU work uses and the persistent worker pool's
/// spinning and stealing.
/// </summary>
/// <remarks>
/// Each switch replaces an <c>AIDOTNET_*</c> environment variable, now deprecated: the variable is read only while its
/// switch has never been set, with a warning (naming the variable, never its value) the first time, and a set switch
/// always wins over it. Most are read once, when the pool or topology is first used, so set them before the first CPU work.
/// </remarks>
public static class CpuParallelOptions
{
    internal static readonly LegacyEnvironmentOption<string?> CpuCoresOption = new(
        "AIDOTNET_CPU_CORES", "CpuParallelOptions.CpuCores", null,
        LegacyEnvironmentParse.Text, readEveryTime: false);

    /// <summary>The physical cores (indexes and ranges such as <c>0-15,32</c>) this process's CPU work is confined to, or null for all. A malformed list throws on first CPU work. Replaces <c>AIDOTNET_CPU_CORES</c>.</summary>
    public static string? CpuCores { get => CpuCoresOption.Value; set => CpuCoresOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> SpanProcessorGroupsOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_CPU_SPAN_GROUPS", "CpuParallelOptions.SpanProcessorGroups", readEveryTime: true);

    /// <summary>The worker pool may take cores of other processor groups. Default: on. Replaces <c>AIDOTNET_CPU_SPAN_GROUPS</c>.</summary>
    public static bool SpanProcessorGroups { get => SpanProcessorGroupsOption.Value; set => SpanProcessorGroupsOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> CpuThreadsOption = new(
        "AIDOTNET_CPU_THREADS", "CpuParallelOptions.CpuThreads", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: false);

    /// <summary>The CPU engine's default degree of parallelism, or null for one thread per usable core. Replaces <c>AIDOTNET_CPU_THREADS</c>.</summary>
    public static int? CpuThreads
    {
        get => CpuThreadsOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            CpuThreadsOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<WorkerPinning> WorkerPinningOption = new(
        "AIDOTNET_PIN_WORKERS", "CpuParallelOptions.WorkerPinning", WorkerPinning.Auto,
        static v => Enum.TryParse(v, ignoreCase: true, out WorkerPinning p) && Enum.IsDefined(typeof(WorkerPinning), p) ? p : WorkerPinning.Auto, readEveryTime: false);

    /// <summary>Whether the pool's workers are pinned to cores. Default: <see cref="Helpers.WorkerPinning.Auto"/>. Replaces <c>AIDOTNET_PIN_WORKERS</c>.</summary>
    public static WorkerPinning WorkerPinning { get => WorkerPinningOption.Value; set => WorkerPinningOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> PoolThreadsOption = new(
        "AIDOTNET_POOL_THREADS", "CpuParallelOptions.PoolThreads", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: true);

    /// <summary>The ceiling on the persistent pool's workers, or null for 32. Replaces <c>AIDOTNET_POOL_THREADS</c>.</summary>
    public static int? PoolThreads
    {
        get => PoolThreadsOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            PoolThreadsOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int?> ElementwiseGrainOption = new(
        "AIDOTNET_ELEMENTWISE_GRAIN", "CpuParallelOptions.ElementwiseGrain", null,
        static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: false);

    /// <summary>Elements per chunk of a parallel elementwise kernel, or null for the built-in grain. Replaces <c>AIDOTNET_ELEMENTWISE_GRAIN</c>.</summary>
    public static int? ElementwiseGrain
    {
        get => ElementwiseGrainOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            ElementwiseGrainOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> CapChunksAtParticipantsOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_PFOS_CHUNK_CAP", "CpuParallelOptions.CapChunksAtParticipants", readEveryTime: false);

    /// <summary>A parallel loop splits into no more chunks than participating threads. Default: on. Replaces <c>AIDOTNET_PFOS_CHUNK_CAP</c>.</summary>
    public static bool CapChunksAtParticipants { get => CapChunksAtParticipantsOption.Value; set => CapChunksAtParticipantsOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CooperativePoolOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_COOP_POOL", "CpuParallelSettings.UseCooperativePool", readEveryTime: false);

    internal static readonly LegacyEnvironmentOption<int> SpinCountOption = new(
        "AIDOTNET_PPE_SPINCOUNT", "CpuParallelOptions.SpinCount", 32,
        static v => int.TryParse(v, out int n) && n >= 0 && n <= 2047 ? n : 32, readEveryTime: false);

    /// <summary>Spins of the persistent pool's wait handles before they block (0..2047). Default: 32. Replaces <c>AIDOTNET_PPE_SPINCOUNT</c>.</summary>
    public static int SpinCount
    {
        get => SpinCountOption.Value;
        set
        {
            if (value < 0 || value > 2047) throw new ArgumentOutOfRangeException(nameof(value), value, "In 0..2047.");
            SpinCountOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int> CompletionSpinMicrosecondsOption = new(
        "AIDOTNET_PPE_COMPLETION_SPIN_US", "CpuParallelOptions.CompletionSpinMicroseconds", 100,
        static v => int.TryParse(v, out int n) && n >= 0 ? n : 100, readEveryTime: false);

    /// <summary>Microseconds the dispatching thread spins for its workers to finish before it blocks. Default: 100. Replaces <c>AIDOTNET_PPE_COMPLETION_SPIN_US</c>.</summary>
    public static int CompletionSpinMicroseconds
    {
        get => CompletionSpinMicrosecondsOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Not negative.");
            CompletionSpinMicrosecondsOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<int?> WarmWindowMicrosecondsOption = new(
        "AIDOTNET_PPE_WARMWINDOW_US", "CpuParallelOptions.WarmWindowMicroseconds", null,
        static v => int.TryParse(v, out int n) && n >= 0 ? n : (int?)null, readEveryTime: false);

    /// <summary>Microseconds an idle worker keeps spinning for the next dispatch, or null for the built-in window. Replaces <c>AIDOTNET_PPE_WARMWINDOW_US</c>.</summary>
    public static int? WarmWindowMicroseconds
    {
        get => WarmWindowMicrosecondsOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Not negative.");
            WarmWindowMicrosecondsOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> WarmAtFullWidthOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_PPE_WARM_FULL_WIDTH", "CpuParallelOptions.WarmAtFullWidth", readEveryTime: false);

    /// <summary>Every worker of a full-width team keeps warm between dispatches (off: they park). Default: on. Replaces <c>AIDOTNET_PPE_WARM_FULL_WIDTH</c>.</summary>
    public static bool WarmAtFullWidth { get => WarmAtFullWidthOption.Value; set => WarmAtFullWidthOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int> StealAfterMicrosecondsOption = new(
        "AIDOTNET_PPE_STEAL_AFTER_US", "CpuParallelOptions.StealAfterMicroseconds", 50,
        static v => int.TryParse(v, out int n) && n >= 0 ? n : 50, readEveryTime: false);

    /// <summary>Microseconds before an idle worker steals another's chunks. Default: 50. Replaces <c>AIDOTNET_PPE_STEAL_AFTER_US</c>.</summary>
    public static int StealAfterMicroseconds
    {
        get => StealAfterMicrosecondsOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Not negative.");
            StealAfterMicrosecondsOption.Set(value);
        }
    }
}
