// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Process-wide switches of tensor memory: arenas, pools, result recycling, copy-on-write clones and their
/// diagnostics.
/// </summary>
/// <remarks>
/// Each switch replaces an <c>AIDOTNET_*</c> environment variable, now deprecated: the variable is read only while its
/// switch has never been set, with a warning (naming the variable, never its value) the first time, and a set switch
/// always wins over it. The variable is read once; a set switch applies from its next use, except
/// <see cref="ResultRecycling"/>, which is decided when it is first used (a later set warns that it does not apply).
/// </remarks>
public static class TensorMemoryOptions
{
    internal static readonly LegacyEnvironmentOption<long?> AutoTensorCacheMaxBytesOption = new(
        "AIDOTNET_AUTOTENSORCACHE_MAX_BYTES", "TensorMemoryOptions.AutoTensorCacheMaxBytes", null,
        static v => long.TryParse(v, System.Globalization.NumberStyles.Integer, System.Globalization.CultureInfo.InvariantCulture, out long n) && n >= 0 ? n : (long?)null, readEveryTime: false);

    /// <summary>Bytes the automatic tensor cache may pool across threads, or null for the built-in cap. Replaces <c>AIDOTNET_AUTOTENSORCACHE_MAX_BYTES</c>.</summary>
    public static long? AutoTensorCacheMaxBytes
    {
        get => AutoTensorCacheMaxBytesOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Not negative.");
            AutoTensorCacheMaxBytesOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> AllocationDiagnosticsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_ALLOC_DIAG", "TensorMemoryOptions.AllocationDiagnostics", readEveryTime: false);

    /// <summary>Diagnostic: counts arena hits and misses. Default: off. Replaces <c>AIDOTNET_ALLOC_DIAG</c>.</summary>
    public static bool AllocationDiagnostics { get => AllocationDiagnosticsOption.Value; set => AllocationDiagnosticsOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ArenaInducedCollectionOption = LegacyEnvironmentParse.DefaultOn(
        "AIDOTNET_TAPE_ARENA_COLLECT", "TensorMemoryOptions.ArenaInducedCollection", readEveryTime: false);

    /// <summary>Arenas induce a collection to free quarantined buffers. Default: on. Replaces <c>AIDOTNET_TAPE_ARENA_COLLECT</c>.</summary>
    public static bool ArenaInducedCollection { get => ArenaInducedCollectionOption.Value; set => ArenaInducedCollectionOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ArenaDiagnosticsOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_ARENA_DIAG", "TensorMemoryOptions.ArenaDiagnostics", readEveryTime: true);

    /// <summary>Diagnostic: an arena writes its statistics to standard error when disposed. Default: off. Replaces <c>AIDOTNET_ARENA_DIAG</c>.</summary>
    public static bool ArenaDiagnostics { get => ArenaDiagnosticsOption.Value; set => ArenaDiagnosticsOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ResultRecyclingOption = new(
        "AIDOTNET_DISABLE_RESULT_RECYCLING", "TensorMemoryOptions.ResultRecycling", true,
        static v => !(v == "1" || v.Equals("true", StringComparison.OrdinalIgnoreCase)), readEveryTime: false);

    /// <summary>Op results nobody kept are recycled. Default: on. (The deprecated variable turned it off with <c>1</c> or <c>true</c>.) Replaces <c>AIDOTNET_DISABLE_RESULT_RECYCLING</c>.</summary>
    public static bool ResultRecycling { get => ResultRecyclingOption.Value; set => ResultRecyclingOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<long> ResultRecycleMinBytesOption = new(
        "AIDOTNET_RESULT_RECYCLE_MIN_BYTES", "TensorMemoryOptions.ResultRecycleMinBytes", 85_000,
        static v => long.TryParse(v, out long n) && n >= 0 ? n : 85_000, readEveryTime: false);

    /// <summary>Smallest result recycled, in bytes. Default: 85000. Replaces <c>AIDOTNET_RESULT_RECYCLE_MIN_BYTES</c>.</summary>
    public static long ResultRecycleMinBytes
    {
        get => ResultRecycleMinBytesOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Not negative.");
            ResultRecycleMinBytesOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<long> ResultRecycleCollectBudgetBytesOption = new(
        "AIDOTNET_RESULT_RECYCLE_COLLECT_BYTES", "TensorMemoryOptions.ResultRecycleCollectBudgetBytes", 32L << 20,
        static v => long.TryParse(v, out long n) && n >= 0 ? n : 32L << 20, readEveryTime: false);

    /// <summary>Bytes of results awaiting a collection before one is induced. Default: 32 MiB. Replaces <c>AIDOTNET_RESULT_RECYCLE_COLLECT_BYTES</c>.</summary>
    public static long ResultRecycleCollectBudgetBytes
    {
        get => ResultRecycleCollectBudgetBytesOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Not negative.");
            ResultRecycleCollectBudgetBytesOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<long> ResultRecycleHardCapBytesOption = new(
        "AIDOTNET_RESULT_RECYCLE_CAP_BYTES", "TensorMemoryOptions.ResultRecycleHardCapBytes", 1L << 30,
        static v => long.TryParse(v, out long n) && n >= 0 ? n : 1L << 30, readEveryTime: false);

    /// <summary>Most bytes of results tracked for recycling. Default: 1 GiB. Replaces <c>AIDOTNET_RESULT_RECYCLE_CAP_BYTES</c>.</summary>
    public static long ResultRecycleHardCapBytes
    {
        get => ResultRecycleHardCapBytesOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Not negative.");
            ResultRecycleHardCapBytesOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<long> ResultRecycleFreeCapBytesOption = new(
        "AIDOTNET_RESULT_RECYCLE_FREE_BYTES", "TensorMemoryOptions.ResultRecycleFreeCapBytes", 64L << 20,
        static v => long.TryParse(v, out long n) && n >= 0 ? n : 64L << 20, readEveryTime: false);

    /// <summary>Most bytes of recycled results kept free for reuse. Default: 64 MiB. Replaces <c>AIDOTNET_RESULT_RECYCLE_FREE_BYTES</c>.</summary>
    public static long ResultRecycleFreeCapBytes
    {
        get => ResultRecycleFreeCapBytesOption.Value;
        set
        {
            if (value < 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Not negative.");
            ResultRecycleFreeCapBytesOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<bool> ResultRecycleStressOption = new(
        "AIDOTNET_RECYCLE_STRESS", "TensorMemoryOptions.ResultRecycleStress", false,
        static v => v == "1" || v.Equals("true", StringComparison.OrdinalIgnoreCase), readEveryTime: false);

    /// <summary>Diagnostic: result recycling poisons and checks recycled buffers. Default: off. Replaces <c>AIDOTNET_RECYCLE_STRESS</c>.</summary>
    public static bool ResultRecycleStress { get => ResultRecycleStressOption.Value; set => ResultRecycleStressOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> ResultRecycleTraceEscapesOption = new(
        "AIDOTNET_RECYCLE_TRACE_ESCAPES", "TensorMemoryOptions.ResultRecycleTraceEscapes", false,
        static v => v == "1" || v.Equals("true", StringComparison.OrdinalIgnoreCase), readEveryTime: false);

    /// <summary>Diagnostic: traces results that escaped recycling. Default: off. Replaces <c>AIDOTNET_RECYCLE_TRACE_ESCAPES</c>.</summary>
    public static bool ResultRecycleTraceEscapes { get => ResultRecycleTraceEscapesOption.Value; set => ResultRecycleTraceEscapesOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> TensorPoolEnabledOption = new(
        "AIDOTNET_DISABLE_TENSOR_POOL", "TensorPool.Enabled", true,
        static v => !(string.Equals(v, "1", StringComparison.OrdinalIgnoreCase) || string.Equals(v, "true", StringComparison.OrdinalIgnoreCase)), readEveryTime: false);

    internal static readonly LegacyEnvironmentOption<long> ArenaIdleRetentionOption = new(
        "AIDOTNET_ARENA_IDLE_RETENTION_MB", "TensorPool.ArenaIdleRetentionBytes", 256L * 1024 * 1024,
        static v => { long mb = long.TryParse(v, out long n) && n >= 0 ? n : 256; return mb > long.MaxValue / (1024L * 1024L) ? long.MaxValue : mb * 1024L * 1024L; }, readEveryTime: false);

    internal static readonly LegacyEnvironmentOption<bool> StreamingPoolSweepOption = new(
        "AIDOTNET_STREAMING_POOL_NO_SWEEP", "TensorMemoryOptions.StreamingPoolSweep", true,
        static v => false, readEveryTime: true);

    /// <summary>Stranded streaming-pool spill directories of dead processes are swept. Default: on. (The deprecated variable turned it off when set to anything.) Replaces <c>AIDOTNET_STREAMING_POOL_NO_SWEEP</c>.</summary>
    public static bool StreamingPoolSweep { get => StreamingPoolSweepOption.Value; set => StreamingPoolSweepOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> DebugContiguousOption = LegacyEnvironmentParse.DefaultOff(
        "AIDOTNET_DEBUG_CONTIG", "TensorMemoryOptions.DebugContiguous", readEveryTime: false);

    /// <summary>Diagnostic: traces every copying <c>Contiguous()</c>. Default: off. Replaces <c>AIDOTNET_DEBUG_CONTIG</c>.</summary>
    public static bool DebugContiguous { get => DebugContiguousOption.Value; set => DebugContiguousOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> CopyOnWriteCloneOption = new(
        "AIDOTNET_COW_CLONE", "TensorMemoryOptions.CopyOnWriteClone", true,
        static v => !(v == "0" || string.Equals(v, "false", StringComparison.OrdinalIgnoreCase) || string.Equals(v, "off", StringComparison.OrdinalIgnoreCase)), readEveryTime: false);

    /// <summary>Tensor clones share storage until the first write (off: eager deep copies). Default: on. Replaces <c>AIDOTNET_COW_CLONE</c>.</summary>
    public static bool CopyOnWriteClone { get => CopyOnWriteCloneOption.Value; set => CopyOnWriteCloneOption.Set(value); }
}
