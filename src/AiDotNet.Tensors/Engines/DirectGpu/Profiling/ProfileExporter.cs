// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace AiDotNet.Tensors.Engines.DirectGpu.Profiling;

/// <summary>
/// Exports profiling results to various formats (JSON, CSV, Markdown).
/// </summary>
public static class ProfileExporter
{
    private static readonly JsonSerializerOptions s_jsonIndented = new JsonSerializerOptions
    {
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        Converters = { new JsonStringEnumConverter() }
    };

    private static readonly JsonSerializerOptions s_jsonCompact = new JsonSerializerOptions
    {
        WriteIndented = false,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        Converters = { new JsonStringEnumConverter() }
    };

    /// <summary>
    /// Exports a ProfileResult to JSON format.
    /// </summary>
    /// <param name="result">The profile result to export.</param>
    /// <param name="indented">Whether to format with indentation.</param>
    /// <returns>JSON string representation.</returns>
    public static string ToJson(ProfileResult result, bool indented = true)
    {
        return JsonSerializer.Serialize(result, indented ? s_jsonIndented : s_jsonCompact);
    }

    /// <summary>
    /// Exports a ProfileResult to JSON and writes to file.
    /// </summary>
    /// <param name="result">The profile result to export.</param>
    /// <param name="filePath">Output file path.</param>
    /// <param name="indented">Whether to format with indentation.</param>
    public static void ToJsonFile(ProfileResult result, string filePath, bool indented = true)
    {
        var json = ToJson(result, indented);
        File.WriteAllText(filePath, json, Encoding.UTF8);
    }

    /// <summary>
    /// Exports a ProfileResult to CSV format.
    /// </summary>
    /// <param name="result">The profile result to export.</param>
    /// <param name="includeHeader">Whether to include column headers.</param>
    /// <returns>CSV string representation.</returns>
    public static string ToCsv(ProfileResult result, bool includeHeader = true)
    {
        var entries = result.Entries;
        var sb = new StringBuilder(entries.Count * 128 + (includeHeader ? 200 : 16));

        if (includeHeader)
        {
            sb.AppendLine("M,N,K,GFLOPS,EfficiencyPct,MemoryBWGBs,ArithmeticIntensity," +
                          "RooflineLimitGFLOPS,QueueTimeUs,SubmitToStartUs,ExecutionTimeUs," +
                          "TotalTimeUs,LaunchOverheadPct,Bottleneck,RecommendedAction," +
                          "OccupancyPct,LimitingFactor");
        }

        var inv = CultureInfo.InvariantCulture;
        for (int i = 0; i < entries.Count; i++)
        {
            var entry = entries[i];
            sb.Append(entry.M.ToString(inv)).Append(',');
            sb.Append(entry.N.ToString(inv)).Append(',');
            sb.Append(entry.K.ToString(inv)).Append(',');
            sb.Append(entry.Gflops.ToString("F2", inv)).Append(',');
            sb.Append(entry.EfficiencyPercent.ToString("F2", inv)).Append(',');
            sb.Append(entry.MemoryBandwidthGBs.ToString("F2", inv)).Append(',');
            sb.Append(entry.ArithmeticIntensity.ToString("F4", inv)).Append(',');
            sb.Append(entry.RooflineLimitGflops.ToString("F2", inv)).Append(',');
            sb.Append(entry.QueueTimeUs.ToString("F2", inv)).Append(',');
            sb.Append(entry.SubmitToStartUs.ToString("F2", inv)).Append(',');
            sb.Append(entry.ExecutionTimeUs.ToString("F2", inv)).Append(',');
            sb.Append(entry.TotalTimeUs.ToString("F2", inv)).Append(',');
            sb.Append(entry.LaunchOverheadPercent.ToString("F2", inv)).Append(',');
            sb.Append(entry.Bottleneck).Append(',');
            sb.Append(entry.RecommendedAction).Append(',');
            if (entry.Occupancy != null)
            {
                sb.Append(entry.Occupancy.TheoreticalOccupancy.ToString("F1", inv)).Append(',');
                sb.Append(entry.Occupancy.LimitingFactor);
            }
            else
            {
                sb.Append(',');
            }
            sb.AppendLine();
        }

        return sb.ToString();
    }

    /// <summary>
    /// Exports a ProfileResult to CSV and writes to file.
    /// </summary>
    /// <param name="result">The profile result to export.</param>
    /// <param name="filePath">Output file path.</param>
    /// <param name="includeHeader">Whether to include column headers.</param>
    public static void ToCsvFile(ProfileResult result, string filePath, bool includeHeader = true)
    {
        var csv = ToCsv(result, includeHeader);
        File.WriteAllText(filePath, csv, Encoding.UTF8);
    }

    /// <summary>
    /// Exports a ProfileResult to Markdown table format.
    /// </summary>
    /// <param name="result">The profile result to export.</param>
    /// <returns>Markdown string representation.</returns>
    public static string ToMarkdown(ProfileResult result)
    {
        var sb = new StringBuilder();

        sb.AppendLine("# GPU GEMM Profiling Report");
        sb.AppendLine();
        sb.AppendLine("## Device Information");
        sb.AppendLine();
        sb.AppendLine($"- **Device**: {result.DeviceName}");
        if (result.Architecture != null)
        {
            sb.AppendLine($"- **Architecture**: {result.Architecture.Name}");
            sb.AppendLine($"- **Wavefront Size**: {result.Architecture.WavefrontSize}");
            sb.AppendLine($"- **VGPRs/SIMD**: {result.Architecture.VgprsPerSimd}");
            sb.AppendLine($"- **LDS/CU**: {result.Architecture.LdsPerCuBytes / 1024} KB");
        }
        sb.AppendLine($"- **Peak GFLOPS**: {result.PeakGflops:F0}");
        sb.AppendLine($"- **Peak Bandwidth**: {result.PeakBandwidthGBs:F0} GB/s");
        sb.AppendLine($"- **Ridge Point**: {result.RidgePoint:F1} FLOPS/byte");
        sb.AppendLine();

        sb.AppendLine("## Summary");
        sb.AppendLine();
        sb.AppendLine($"- **Best GFLOPS**: {result.BestGflops:F0}");
        sb.AppendLine($"- **Best Efficiency**: {result.BestEfficiencyPercent:F1}%");
        var (bm, bn, bk) = result.BestSize;
        sb.AppendLine($"- **Best Size**: {bm}x{bn}x{bk}");
        sb.AppendLine($"- **Profile Duration**: {result.ProfileDurationSeconds:F1}s");
        sb.AppendLine();

        sb.AppendLine("## Performance Results");
        sb.AppendLine();
        sb.AppendLine("| Size | GFLOPS | Efficiency | BW (GB/s) | AI (F/B) | Bottleneck | Action |");
        sb.AppendLine("|------|--------|------------|-----------|----------|------------|--------|");

        var sortedEntries = result.Entries.ToArray();
        Array.Sort(sortedEntries, static (a, b) => ((long)a.M * a.N * a.K).CompareTo((long)b.M * b.N * b.K));
        for (int i = 0; i < sortedEntries.Length; i++)
        {
            var entry = sortedEntries[i];
            string sizeStr = entry.M == entry.N && entry.N == entry.K
                ? entry.M.ToString()
                : $"{entry.M}x{entry.N}x{entry.K}";

            sb.AppendLine($"| {sizeStr} | {entry.Gflops:F0} | {entry.EfficiencyPercent:F1}% | " +
                          $"{entry.MemoryBandwidthGBs:F1} | {entry.ArithmeticIntensity:F2} | " +
                          $"{entry.Bottleneck} | {entry.RecommendedAction} |");
        }

        sb.AppendLine();
        sb.AppendLine("## Bottleneck Analysis");
        sb.AppendLine();

        var groups = result.GetBottleneckGroups();
        var sortedGroups = new KeyValuePair<BottleneckType, List<GemmProfileEntry>>[groups.Count];
        int gIdx = 0;
        foreach (var kv in groups) sortedGroups[gIdx++] = kv;
        Array.Sort(sortedGroups, static (a, b) => b.Value.Count.CompareTo(a.Value.Count));
        for (int g = 0; g < sortedGroups.Length; g++)
        {
            var group = sortedGroups[g];
            sb.Append("### ").AppendLine(group.Key.ToString());
            sb.AppendLine();
            sb.Append("- **Count**: ").Append(group.Value.Count).AppendLine(" sizes");
            sb.Append("- **Sizes**: ");
            var list = group.Value;
            for (int j = 0; j < list.Count; j++)
            {
                if (j > 0) sb.Append(", ");
                sb.Append(list[j].M);
            }
            sb.AppendLine();
            sb.AppendLine();
        }

        sb.AppendLine("---");
        sb.AppendLine($"*Generated at {result.ProfileStartTime:yyyy-MM-dd HH:mm:ss}*");

        return sb.ToString();
    }

    /// <summary>
    /// Exports a ProfileResult to Markdown and writes to file.
    /// </summary>
    /// <param name="result">The profile result to export.</param>
    /// <param name="filePath">Output file path.</param>
    public static void ToMarkdownFile(ProfileResult result, string filePath)
    {
        var markdown = ToMarkdown(result);
        File.WriteAllText(filePath, markdown, Encoding.UTF8);
    }

    /// <summary>
    /// Exports only the roofline curve data to CSV for plotting.
    /// </summary>
    /// <param name="analyzer">The roofline analyzer.</param>
    /// <param name="entries">Optional profile entries to include as data points.</param>
    /// <returns>CSV string with roofline curve and data points.</returns>
    public static string RooflineToCsv(RooflineAnalyzer analyzer, IEnumerable<GemmProfileEntry>? entries = null)
    {
        var sb = new StringBuilder();
        sb.AppendLine("Type,ArithmeticIntensity,GFLOPS,Label");

        // Generate roofline curve points
        var curve = analyzer.GenerateRooflineCurve(0.1, 100, 100);
        foreach (var (ai, gflops) in curve)
        {
            sb.AppendLine($"Roofline,{ai.ToString("F4", CultureInfo.InvariantCulture)}," +
                          $"{gflops.ToString("F2", CultureInfo.InvariantCulture)},");
        }

        // Add ridge point
        sb.AppendLine($"RidgePoint,{analyzer.RidgePoint.ToString("F4", CultureInfo.InvariantCulture)}," +
                      $"{analyzer.PeakGflops.ToString("F2", CultureInfo.InvariantCulture)},Ridge");

        // Add data points from profiling
        if (entries != null)
        {
            foreach (var entry in entries)
            {
                sb.AppendLine($"DataPoint,{entry.ArithmeticIntensity.ToString("F4", CultureInfo.InvariantCulture)}," +
                              $"{entry.Gflops.ToString("F2", CultureInfo.InvariantCulture)}," +
                              $"{entry.M}x{entry.N}x{entry.K}");
            }
        }

        return sb.ToString();
    }

    /// <summary>
    /// Exports compact summary for quick reference.
    /// </summary>
    /// <param name="result">The profile result to export.</param>
    /// <returns>Compact summary string.</returns>
    public static string ToCompactSummary(ProfileResult result)
    {
        var sb = new StringBuilder();

        sb.AppendLine($"GPU: {result.DeviceName}");
        sb.AppendLine($"Peak: {result.PeakGflops:F0} GFLOPS | {result.PeakBandwidthGBs:F0} GB/s");
        sb.AppendLine($"Best: {result.BestGflops:F0} GFLOPS ({result.BestEfficiencyPercent:F1}%)");
        sb.AppendLine();

        // Show size categories in a single pass without intermediate lists or GroupBy allocations
        var entries = result.Entries;
        int smallCount = 0, medCount = 0, largeCount = 0;
        double smallGflops = 0, medGflops = 0, largeGflops = 0;
        const int BottleneckSlots = 6;
        Span<int> smallCounts = stackalloc int[BottleneckSlots];
        Span<int> medCounts = stackalloc int[BottleneckSlots];
        Span<int> largeCounts = stackalloc int[BottleneckSlots];
        Span<int> smallFirst = stackalloc int[BottleneckSlots];
        Span<int> medFirst = stackalloc int[BottleneckSlots];
        Span<int> largeFirst = stackalloc int[BottleneckSlots];
        for (int b = 0; b < BottleneckSlots; b++)
        {
            smallFirst[b] = -1;
            medFirst[b] = -1;
            largeFirst[b] = -1;
        }

        for (int i = 0; i < entries.Count; i++)
        {
            var e = entries[i];
            int bi = (int)e.Bottleneck;
            if (e.M <= 512)
            {
                smallCount++;
                smallGflops += e.Gflops;
                if ((uint)bi < BottleneckSlots)
                {
                    if (smallFirst[bi] < 0) smallFirst[bi] = i;
                    smallCounts[bi]++;
                }
            }
            else if (e.M <= 2048)
            {
                medCount++;
                medGflops += e.Gflops;
                if ((uint)bi < BottleneckSlots)
                {
                    if (medFirst[bi] < 0) medFirst[bi] = i;
                    medCounts[bi]++;
                }
            }
            else
            {
                largeCount++;
                largeGflops += e.Gflops;
                if ((uint)bi < BottleneckSlots)
                {
                    if (largeFirst[bi] < 0) largeFirst[bi] = i;
                    largeCounts[bi]++;
                }
            }
        }

        if (smallCount > 0)
        {
            sb.AppendLine($"Small (<=512): {smallGflops / smallCount:F0} avg GFLOPS, " +
                          $"typical: {MostFrequentBottleneck(smallCounts, smallFirst)}");
        }

        if (medCount > 0)
        {
            sb.AppendLine($"Medium (513-2048): {medGflops / medCount:F0} avg GFLOPS, " +
                          $"typical: {MostFrequentBottleneck(medCounts, medFirst)}");
        }

        if (largeCount > 0)
        {
            sb.AppendLine($"Large (>2048): {largeGflops / largeCount:F0} avg GFLOPS, " +
                          $"typical: {MostFrequentBottleneck(largeCounts, largeFirst)}");
        }

        return sb.ToString();
    }

    private static BottleneckType MostFrequentBottleneck(ReadOnlySpan<int> counts, ReadOnlySpan<int> firstSeen)
    {
        int bestIdx = 0;
        int bestCount = -1;
        int bestOrder = int.MaxValue;
        for (int i = 0; i < counts.Length; i++)
        {
            int c = counts[i];
            if (c > bestCount || (c == bestCount && c > 0 && firstSeen[i] < bestOrder))
            {
                bestCount = c;
                bestIdx = i;
                bestOrder = firstSeen[i];
            }
        }
        return (BottleneckType)bestIdx;
    }
}
