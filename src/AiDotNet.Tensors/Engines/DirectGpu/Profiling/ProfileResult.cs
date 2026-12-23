// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.DirectGpu.Profiling;

/// <summary>
/// Identifies the primary performance bottleneck.
/// </summary>
public enum BottleneckType
{
    /// <summary>Unknown or not yet analyzed.</summary>
    Unknown,

    /// <summary>Kernel launch overhead dominates - matrix too small.</summary>
    LaunchOverhead,

    /// <summary>Memory bandwidth limited - need better memory access patterns.</summary>
    MemoryBandwidth,

    /// <summary>Compute limited - achieving good hardware utilization.</summary>
    Compute,

    /// <summary>Occupancy limited - not enough waves to hide latency.</summary>
    Occupancy,

    /// <summary>LDS bandwidth limited - bank conflicts or insufficient LDS.</summary>
    LdsBandwidth
}

/// <summary>
/// Recommended optimization action based on bottleneck analysis.
/// </summary>
public enum OptimizationAction
{
    /// <summary>No action needed - already optimal.</summary>
    None,

    /// <summary>Batch multiple small operations together.</summary>
    BatchOperations,

    /// <summary>Use CPU instead - GPU overhead too high for this size.</summary>
    UseCpu,

    /// <summary>Improve memory tiling and prefetching.</summary>
    OptimizeTiling,

    /// <summary>Increase occupancy by reducing register/LDS usage.</summary>
    IncreaseOccupancy,

    /// <summary>Reduce LDS bank conflicts with padding or swizzling.</summary>
    ReduceBankConflicts,

    /// <summary>Try different GEMM parameters via auto-tuning.</summary>
    AutoTune,

    /// <summary>Use vectorized loads (float4) for better memory throughput.</summary>
    Vectorize
}

/// <summary>
/// Result of profiling a single GEMM operation.
/// </summary>
public sealed class GemmProfileEntry
{
    /// <summary>Matrix M dimension.</summary>
    public int M { get; init; }

    /// <summary>Matrix N dimension.</summary>
    public int N { get; init; }

    /// <summary>Matrix K dimension.</summary>
    public int K { get; init; }

    /// <summary>Time spent in kernel queue (microseconds).</summary>
    public double QueueTimeUs { get; init; }

    /// <summary>Time from queue to kernel start (microseconds).</summary>
    public double SubmitToStartUs { get; init; }

    /// <summary>Actual kernel execution time (microseconds).</summary>
    public double ExecutionTimeUs { get; init; }

    /// <summary>Total wall-clock time including overhead (microseconds).</summary>
    public double TotalTimeUs { get; init; }

    /// <summary>Achieved GFLOPS (2*M*N*K / execution_time).</summary>
    public double Gflops { get; init; }

    /// <summary>Efficiency as percentage of theoretical peak.</summary>
    public double EfficiencyPercent { get; init; }

    /// <summary>Achieved memory bandwidth in GB/s.</summary>
    public double MemoryBandwidthGBs { get; init; }

    /// <summary>Arithmetic intensity (FLOPs per byte transferred).</summary>
    public double ArithmeticIntensity { get; init; }

    /// <summary>Roofline-limited performance (GB/s).</summary>
    public double RooflineLimitGflops { get; init; }

    /// <summary>Primary bottleneck identified.</summary>
    public BottleneckType Bottleneck { get; init; }

    /// <summary>Recommended optimization action.</summary>
    public OptimizationAction RecommendedAction { get; init; }

    /// <summary>Occupancy analysis result (if available).</summary>
    public OccupancyResult? Occupancy { get; init; }

    /// <summary>Launch overhead as percentage of total time.</summary>
    public double LaunchOverheadPercent => TotalTimeUs > 0
        ? 100.0 * (TotalTimeUs - ExecutionTimeUs) / TotalTimeUs
        : 0;

    /// <summary>
    /// Gets a human-readable summary of this profile entry.
    /// </summary>
    public string GetSummary()
    {
        return $"{M}x{N}x{K}: {Gflops:F0} GFLOPS ({EfficiencyPercent:F1}%) - {Bottleneck} → {RecommendedAction}";
    }
}

/// <summary>
/// Comprehensive profiling result for a GPU GEMM analysis session.
/// </summary>
public sealed class ProfileResult
{
    /// <summary>GPU device name.</summary>
    public string DeviceName { get; init; } = string.Empty;

    /// <summary>Detected GPU architecture.</summary>
    public GpuArchitectureSpec? Architecture { get; init; }

    /// <summary>Theoretical peak GFLOPS for this GPU.</summary>
    public double PeakGflops { get; init; }

    /// <summary>Theoretical peak memory bandwidth in GB/s.</summary>
    public double PeakBandwidthGBs { get; init; }

    /// <summary>Ridge point (FLOPS/byte where compute = memory bound).</summary>
    public double RidgePoint { get; init; }

    /// <summary>Timestamp when profiling started.</summary>
    public DateTime ProfileStartTime { get; init; }

    /// <summary>Total profiling duration in seconds.</summary>
    public double ProfileDurationSeconds { get; init; }

    /// <summary>Individual GEMM profile entries.</summary>
    public List<GemmProfileEntry> Entries { get; init; } = [];

    private static readonly string s_equalsLine = new string('=', 100);
    private static readonly string s_dashLine = new string('-', 100);

    /// <summary>Best achieved GFLOPS across all sizes.</summary>
    public double BestGflops
    {
        get
        {
            var entries = Entries;
            if (entries.Count == 0) return 0;
            double best = entries[0].Gflops;
            for (int i = 1; i < entries.Count; i++)
            {
                double v = entries[i].Gflops;
                if (double.IsNaN(best) || v > best) best = v;
            }
            return best;
        }
    }

    /// <summary>Best efficiency percentage achieved.</summary>
    public double BestEfficiencyPercent
    {
        get
        {
            var entries = Entries;
            if (entries.Count == 0) return 0;
            double best = entries[0].EfficiencyPercent;
            for (int i = 1; i < entries.Count; i++)
            {
                double v = entries[i].EfficiencyPercent;
                if (double.IsNaN(best) || v > best) best = v;
            }
            return best;
        }
    }

    /// <summary>Matrix size that achieved best performance.</summary>
    public (int M, int N, int K) BestSize
    {
        get
        {
            var entries = Entries;
            if (entries.Count == 0) return (0, 0, 0);
            var best = entries[0];
            for (int i = 1; i < entries.Count; i++)
            {
                if (double.IsNaN(best.Gflops) || entries[i].Gflops > best.Gflops) best = entries[i];
            }
            return (best.M, best.N, best.K);
        }
    }

    /// <summary>
    /// Gets the crossover point where GPU becomes faster than CPU.
    /// </summary>
    /// <param name="cpuGflops">CPU baseline GFLOPS.</param>
    /// <returns>Minimum matrix dimension where GPU wins, or -1 if never.</returns>
    public int GetGpuCrossoverSize(double cpuGflops)
    {
        // Find smallest matrix where GPU GFLOPS exceeds CPU
        var entries = Entries;
        GemmProfileEntry? best = null;
        long bestVol = long.MaxValue;
        for (int i = 0; i < entries.Count; i++)
        {
            var e = entries[i];
            if (e.Gflops > cpuGflops)
            {
                long vol = (long)e.M * e.N * e.K;
                if (best == null || vol < bestVol)
                {
                    best = e;
                    bestVol = vol;
                }
            }
        }

        return best != null ? Math.Min(best.M, Math.Min(best.N, best.K)) : -1;
    }

    /// <summary>
    /// Gets entries grouped by bottleneck type.
    /// </summary>
    public Dictionary<BottleneckType, List<GemmProfileEntry>> GetBottleneckGroups()
    {
        var entries = Entries;
        var groups = new Dictionary<BottleneckType, List<GemmProfileEntry>>(6);
        for (int i = 0; i < entries.Count; i++)
        {
            var e = entries[i];
            if (!groups.TryGetValue(e.Bottleneck, out var list))
            {
                list = new List<GemmProfileEntry>();
                groups[e.Bottleneck] = list;
            }
            list.Add(e);
        }
        return groups;
    }

    /// <summary>
    /// Generates a formatted console report.
    /// </summary>
    public string GenerateConsoleReport()
    {
        var sb = new System.Text.StringBuilder(Entries.Count * 96 + 640);

        sb.AppendLine(s_equalsLine);
        sb.AppendLine("GPU GEMM PROFILING REPORT");
        sb.AppendLine(s_equalsLine);
        sb.AppendLine();
        sb.AppendLine($"Device: {DeviceName}");
        if (Architecture != null)
        {
            sb.AppendLine($"Architecture: {Architecture.Name}");
            sb.AppendLine($"  VGPRs/SIMD: {Architecture.VgprsPerSimd}");
            sb.AppendLine($"  LDS/CU: {Architecture.LdsPerCuBytes / 1024} KB");
            sb.AppendLine($"  Max Waves/SIMD: {Architecture.MaxWavesPerSimd}");
            sb.AppendLine($"  Wavefront Size: {Architecture.WavefrontSize}");
        }
        sb.AppendLine($"Peak Performance: {PeakGflops:F0} GFLOPS");
        sb.AppendLine($"Peak Bandwidth: {PeakBandwidthGBs:F0} GB/s");
        sb.AppendLine($"Ridge Point: {RidgePoint:F1} FLOPS/byte");
        sb.AppendLine();
        sb.AppendLine($"Best Achieved: {BestGflops:F0} GFLOPS ({BestEfficiencyPercent:F1}% efficiency)");
        var (bm, bn, bk) = BestSize;
        sb.AppendLine($"Best Size: {bm}x{bn}x{bk}");
        sb.AppendLine();

        // Table header
        sb.AppendLine(s_dashLine);
        sb.AppendLine(string.Format("{0,-15} {1,10} {2,8} {3,10} {4,10} {5,12} {6,-15}",
            "Size", "GFLOPS", "Eff%", "BW GB/s", "AI F/B", "Bottleneck", "Action"));
        sb.AppendLine(s_dashLine);

        var sortedEntries = Entries.ToArray();
        Array.Sort(sortedEntries, static (a, b) => ((long)a.M * a.N * a.K).CompareTo((long)b.M * b.N * b.K));
        for (int i = 0; i < sortedEntries.Length; i++)
        {
            var entry = sortedEntries[i];
            string sizeStr = entry.M == entry.N && entry.N == entry.K
                ? entry.M.ToString()
                : $"{entry.M}x{entry.N}x{entry.K}";

            sb.AppendLine(string.Format("{0,-15} {1,10:F0} {2,7:F1}% {3,10:F1} {4,10:F2} {5,12} {6,-15}",
                sizeStr,
                entry.Gflops,
                entry.EfficiencyPercent,
                entry.MemoryBandwidthGBs,
                entry.ArithmeticIntensity,
                entry.Bottleneck,
                entry.RecommendedAction));
        }

        sb.AppendLine(s_dashLine);

        // Bottleneck summary
        sb.AppendLine();
        sb.AppendLine("BOTTLENECK SUMMARY:");
        var groups = GetBottleneckGroups();
        var sortedGroups = new KeyValuePair<BottleneckType, List<GemmProfileEntry>>[groups.Count];
        int gIdx = 0;
        foreach (var kv in groups) sortedGroups[gIdx++] = kv;
        Array.Sort(sortedGroups, static (a, b) => b.Value.Count.CompareTo(a.Value.Count));
        for (int g = 0; g < sortedGroups.Length; g++)
        {
            var group = sortedGroups[g];
            sb.Append("  ").Append(group.Key).Append(": ").Append(group.Value.Count).Append(" sizes (");
            var list = group.Value;
            for (int j = 0; j < list.Count; j++)
            {
                if (j > 0) sb.Append(", ");
                sb.Append(list[j].M);
            }
            sb.AppendLine(")");
        }

        sb.AppendLine();
        sb.AppendLine($"Profile completed at {ProfileStartTime:yyyy-MM-dd HH:mm:ss} ({ProfileDurationSeconds:F1}s)");
        sb.AppendLine(s_equalsLine);

        return sb.ToString();
    }
}
