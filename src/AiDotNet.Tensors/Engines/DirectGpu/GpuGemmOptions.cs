// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>Which GEMM implementation the OpenCL and HIP backends run.</summary>
public enum GpuGemmImplementation
{
    /// <summary>The vendor library (CLBlast, hipBLAS) at or above <see cref="GpuGemmOptions.VendorGemmThreshold"/>, the
    /// built-in kernels below it (and on OpenCL while offline tuning runs).</summary>
    Automatic = 0,

    /// <summary>Always the vendor library.</summary>
    Vendor = 1,

    /// <summary>Always the built-in kernels.</summary>
    BuiltIn = 2,
}

/// <summary>How the OpenCL backend tunes its GEMM kernels offline.</summary>
public enum GpuGemmTuningMode
{
    /// <summary>No offline tuning (the default).</summary>
    Disabled = 0,

    /// <summary>An evolutionary search over the kernel configurations.</summary>
    Evolutionary = 1,

    /// <summary>Every configuration.</summary>
    Exhaustive = 2,
}

/// <summary>
/// Process-wide GEMM switches of the OpenCL and HIP backends: the vendor-library route, offline tuning and the GEMM
/// profile's roofline figures.
/// </summary>
/// <remarks>
/// Each switch replaces an <c>AIDOTNET_GPU_*</c> (or <c>AIDOTNET_GEMM_PROFILE</c>) environment variable, now
/// deprecated: the variable is read only while its switch has never been set, with a warning the first time, and a
/// set switch always wins over it. They are read where they apply, so a value set at any time takes effect from the
/// next GEMM.
/// </remarks>
public static class GpuGemmOptions
{
    private const string Owner = nameof(GpuGemmOptions) + ".";
    internal const long DefaultVendorGemmThreshold = 128L * 128L * 128L;

    internal static readonly LegacyEnvironmentOption<GpuGemmImplementation> ImplementationOption = new(
        "AIDOTNET_GPU_GEMM_IMPL", Owner + nameof(Implementation), GpuGemmImplementation.Automatic, ParseImplementation,
        readEveryTime: true);

    /// <summary>Which GEMM implementation runs. Default: <see cref="GpuGemmImplementation.Automatic"/>. Replaces
    /// <c>AIDOTNET_GPU_GEMM_IMPL</c> (<c>vendor</c>, <c>clblast</c>, <c>hipblas</c>; <c>builtin</c>, <c>internal</c>,
    /// <c>kernel</c>, <c>custom</c>).</summary>
    public static GpuGemmImplementation Implementation { get => ImplementationOption.Value; set => ImplementationOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<long> VendorGemmThresholdOption = new(
        "AIDOTNET_GPU_GEMM_VENDOR_THRESHOLD", Owner + nameof(VendorGemmThreshold), DefaultVendorGemmThreshold,
        static v => long.TryParse(v, out long n) && n > 0 ? n : DefaultVendorGemmThreshold, readEveryTime: true);

    /// <summary>Fewest multiply-adds (m·n·k) a GEMM must have to take the vendor library under
    /// <see cref="GpuGemmImplementation.Automatic"/>. Default: 128³. Replaces <c>AIDOTNET_GPU_GEMM_VENDOR_THRESHOLD</c>.</summary>
    public static long VendorGemmThreshold
    {
        get => VendorGemmThresholdOption.Value;
        set
        {
            if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive.");
            VendorGemmThresholdOption.Set(value);
        }
    }

    internal static readonly LegacyEnvironmentOption<GpuGemmTuningMode> TuningModeOption = new(
        "AIDOTNET_GPU_TUNE", Owner + nameof(TuningMode), GpuGemmTuningMode.Disabled, ParseTuningMode, readEveryTime: true);

    /// <summary>OpenCL offline GEMM tuning. Default: <see cref="GpuGemmTuningMode.Disabled"/>. Replaces
    /// <c>AIDOTNET_GPU_TUNE</c> (<c>0</c>/<c>false</c>/<c>off</c>; <c>exhaustive</c>/<c>full</c>/<c>all</c>; anything
    /// else evolutionary).</summary>
    public static GpuGemmTuningMode TuningMode { get => TuningModeOption.Value; set => TuningModeOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> TuningTrialsOption = PositiveInt("AIDOTNET_GPU_TUNE_TRIALS", nameof(TuningTrials));

    /// <summary>Trials an evolutionary tuning run takes, or null for 500. Replaces <c>AIDOTNET_GPU_TUNE_TRIALS</c>.</summary>
    public static int? TuningTrials { get => TuningTrialsOption.Value; set => TuningTrialsOption.Set(Positive(value)); }

    internal static readonly LegacyEnvironmentOption<bool> TuningDiagnosticsOption = Flag("AIDOTNET_GPU_TUNE_DIAG", nameof(TuningDiagnostics));

    /// <summary>Diagnostic: tuning writes its diagnostics (to the console without a logger). Default: off. Replaces
    /// <c>AIDOTNET_GPU_TUNE_DIAG</c>.</summary>
    public static bool TuningDiagnostics { get => TuningDiagnosticsOption.Value; set => TuningDiagnosticsOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> TuningLogFileOption = LegacyEnvironmentParse.Path(
        "AIDOTNET_GPU_TUNE_LOG", Owner + nameof(TuningLogFile), readEveryTime: true);

    /// <summary>A file tuning logs to. Default: none. Replaces <c>AIDOTNET_GPU_TUNE_LOG</c>.</summary>
    public static string? TuningLogFile { get => TuningLogFileOption.Value; set => TuningLogFileOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<string?> TuningTrialCsvFileOption = LegacyEnvironmentParse.Path(
        "AIDOTNET_GPU_TUNE_CSV", Owner + nameof(TuningTrialCsvFile), readEveryTime: true);

    /// <summary>A CSV file tuning writes every trial to. Default: none. Replaces <c>AIDOTNET_GPU_TUNE_CSV</c>.</summary>
    public static string? TuningTrialCsvFile { get => TuningTrialCsvFileOption.Value; set => TuningTrialCsvFileOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> TuningProgressIntervalOption = PositiveInt("AIDOTNET_GPU_TUNE_PROGRESS", nameof(TuningProgressInterval));

    /// <summary>Trials between tuning progress reports, or null for the tuner's default. Replaces
    /// <c>AIDOTNET_GPU_TUNE_PROGRESS</c>.</summary>
    public static int? TuningProgressInterval { get => TuningProgressIntervalOption.Value; set => TuningProgressIntervalOption.Set(Positive(value)); }

    internal static readonly LegacyEnvironmentOption<int?> TuningHeartbeatSecondsOption = PositiveInt("AIDOTNET_GPU_TUNE_HEARTBEAT", nameof(TuningHeartbeatSeconds));

    /// <summary>Seconds between heartbeats during one long trial, or null for 10 with progress reports on, else none.
    /// Replaces <c>AIDOTNET_GPU_TUNE_HEARTBEAT</c>.</summary>
    public static int? TuningHeartbeatSeconds { get => TuningHeartbeatSecondsOption.Value; set => TuningHeartbeatSecondsOption.Set(Positive(value)); }

    internal static readonly LegacyEnvironmentOption<bool> ResetTuningDatabaseOption = Flag("AIDOTNET_GPU_TUNE_RESET", nameof(ResetTuningDatabase));

    /// <summary>The first tuning run of the process starts from an empty tuning database. Default: off. Replaces
    /// <c>AIDOTNET_GPU_TUNE_RESET</c>.</summary>
    public static bool ResetTuningDatabase { get => ResetTuningDatabaseOption.Value; set => ResetTuningDatabaseOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<bool> GemmProfileOption = Flag("AIDOTNET_GEMM_PROFILE", nameof(GemmProfile));

    /// <summary>Diagnostic: profiles each OpenCL GEMM against the device's roofline. Default: off. Replaces
    /// <c>AIDOTNET_GEMM_PROFILE</c>.</summary>
    public static bool GemmProfile { get => GemmProfileOption.Value; set => GemmProfileOption.Set(value); }

    internal static readonly LegacyEnvironmentOption<int?> PeakGflopsOption = PositiveInt("AIDOTNET_GPU_PEAK_GFLOPS", nameof(PeakGflops));

    /// <summary>The device's peak GFLOPS for the GEMM profile, or null to estimate it. Replaces
    /// <c>AIDOTNET_GPU_PEAK_GFLOPS</c>.</summary>
    public static int? PeakGflops { get => PeakGflopsOption.Value; set => PeakGflopsOption.Set(Positive(value)); }

    internal static readonly LegacyEnvironmentOption<int?> BandwidthGBsOption = PositiveInt("AIDOTNET_GPU_BANDWIDTH_GBS", nameof(BandwidthGBs));

    /// <summary>The device's memory bandwidth (GB/s) for the GEMM profile, or null to estimate it. Replaces
    /// <c>AIDOTNET_GPU_BANDWIDTH_GBS</c>.</summary>
    public static int? BandwidthGBs { get => BandwidthGBsOption.Value; set => BandwidthGBsOption.Set(Positive(value)); }

    private static LegacyEnvironmentOption<int?> PositiveInt(string variable, string name) => new(
        variable, Owner + name, null, static v => int.TryParse(v, out int n) && n > 0 ? n : (int?)null, readEveryTime: true);

    // As the backend read these: 1/true/yes/on on, anything else off.
    private static LegacyEnvironmentOption<bool> Flag(string variable, string name) => new(
        variable, Owner + name, false,
        static v => v.Equals("1", StringComparison.OrdinalIgnoreCase) || v.Equals("true", StringComparison.OrdinalIgnoreCase)
            || v.Equals("yes", StringComparison.OrdinalIgnoreCase) || v.Equals("on", StringComparison.OrdinalIgnoreCase),
        readEveryTime: true);

    private static int? Positive(int? value)
    {
        if (value <= 0) throw new ArgumentOutOfRangeException(nameof(value), value, "Positive, or null for the default.");
        return value;
    }

    private static GpuGemmImplementation ParseImplementation(string value)
    {
        if (string.Equals(value, "vendor", StringComparison.OrdinalIgnoreCase)
            || string.Equals(value, "clblast", StringComparison.OrdinalIgnoreCase)
            || string.Equals(value, "hipblas", StringComparison.OrdinalIgnoreCase))
            return GpuGemmImplementation.Vendor;
        if (string.Equals(value, "builtin", StringComparison.OrdinalIgnoreCase)
            || string.Equals(value, "internal", StringComparison.OrdinalIgnoreCase)
            || string.Equals(value, "kernel", StringComparison.OrdinalIgnoreCase)
            || string.Equals(value, "custom", StringComparison.OrdinalIgnoreCase))
            return GpuGemmImplementation.BuiltIn;
        return GpuGemmImplementation.Automatic;
    }

    private static GpuGemmTuningMode ParseTuningMode(string value)
    {
        if (value.Equals("0", StringComparison.OrdinalIgnoreCase) || value.Equals("false", StringComparison.OrdinalIgnoreCase)
            || value.Equals("off", StringComparison.OrdinalIgnoreCase))
            return GpuGemmTuningMode.Disabled;
        if (value.Equals("exhaustive", StringComparison.OrdinalIgnoreCase) || value.Equals("full", StringComparison.OrdinalIgnoreCase)
            || value.Equals("all", StringComparison.OrdinalIgnoreCase))
            return GpuGemmTuningMode.Exhaustive;
        return GpuGemmTuningMode.Evolutionary;
    }
}
