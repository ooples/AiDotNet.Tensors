using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Text;

namespace AiDotNet.Tensors.Engines;

/// <summary>
/// Timing categories for GPU operations.
/// </summary>
public enum GpuTimingCategory
{
    /// <summary>Memory allocation from pool.</summary>
    MemoryAlloc,
    /// <summary>CPU to GPU memory transfer.</summary>
    CpuToGpuTransfer,
    /// <summary>GPU kernel execution.</summary>
    KernelExecution,
    /// <summary>GPU to CPU memory transfer.</summary>
    GpuToCpuTransfer,
    /// <summary>Memory return to pool.</summary>
    MemoryReturn,
    /// <summary>GPU synchronization.</summary>
    Synchronization,
    /// <summary>View/buffer creation.</summary>
    ViewCreation,
    /// <summary>Lock acquisition.</summary>
    LockAcquisition,
    /// <summary>Total operation time.</summary>
    TotalOperation
}

/// <summary>
/// Records timing data for a single GPU operation.
/// </summary>
public readonly struct GpuTimingRecord
{
    /// <summary>Operation name.</summary>
    public string Operation { get; }
    /// <summary>Timing category.</summary>
    public GpuTimingCategory Category { get; }
    /// <summary>Elapsed time in milliseconds.</summary>
    public double ElapsedMs { get; }
    /// <summary>Data size in bytes (if applicable).</summary>
    public long DataSizeBytes { get; }
    /// <summary>Timestamp when recorded.</summary>
    public long TimestampTicks { get; }

    public GpuTimingRecord(string operation, GpuTimingCategory category, double elapsedMs, long dataSizeBytes = 0)
    {
        Operation = operation;
        Category = category;
        ElapsedMs = elapsedMs;
        DataSizeBytes = dataSizeBytes;
        TimestampTicks = Stopwatch.GetTimestamp();
    }
}

/// <summary>
/// Provides detailed timing diagnostics for GPU operations.
/// Thread-safe for use in concurrent environments.
/// </summary>
/// <remarks>
/// <para><b>Phase B: GPU Performance Profiling</b></para>
/// <para>
/// This class helps identify performance bottlenecks by tracking:
/// - Memory allocation/deallocation overhead
/// - CPU-GPU transfer times
/// - Kernel execution times
/// - Synchronization overhead
/// </para>
/// </remarks>
public class GpuTimingDiagnostics
{
    private readonly struct TimingKey : IEquatable<TimingKey>
    {
        public readonly string Operation;
        public readonly GpuTimingCategory Category;

        public TimingKey(string operation, GpuTimingCategory category)
        {
            Operation = operation;
            Category = category;
        }

        public bool Equals(TimingKey other) =>
            Category == other.Category && string.Equals(Operation, other.Operation, StringComparison.Ordinal);

        public override bool Equals(object? obj) => obj is TimingKey other && Equals(other);

        public override int GetHashCode()
        {
            unchecked
            {
                int h = Operation is null ? 0 : StringComparer.Ordinal.GetHashCode(Operation);
                return (h * 397) ^ (int)Category;
            }
        }
    }

    private readonly ConcurrentQueue<GpuTimingRecord> _records;
    private readonly ConcurrentDictionary<TimingKey, long> _operationCounts;
    private readonly ConcurrentDictionary<TimingKey, double> _operationTotalMs;
    private readonly bool _isEnabled;
    private readonly int _maxRecords;

    /// <summary>
    /// Global instance for easy access. Disabled by default for performance.
    /// </summary>
    public static GpuTimingDiagnostics Instance { get; } = new GpuTimingDiagnostics(enabled: false);

    /// <summary>
    /// Creates a new diagnostic-enabled instance for testing.
    /// </summary>
    public static GpuTimingDiagnostics CreateEnabled(int maxRecords = 10000)
        => new GpuTimingDiagnostics(enabled: true, maxRecords);

    /// <summary>
    /// Initializes a new instance of GpuTimingDiagnostics.
    /// </summary>
    /// <param name="enabled">Whether timing collection is enabled.</param>
    /// <param name="maxRecords">Maximum records to retain before dropping oldest.</param>
    public GpuTimingDiagnostics(bool enabled = false, int maxRecords = 10000)
    {
        _isEnabled = enabled;
        _maxRecords = maxRecords;
        _records = new ConcurrentQueue<GpuTimingRecord>();
        _operationCounts = new ConcurrentDictionary<TimingKey, long>();
        _operationTotalMs = new ConcurrentDictionary<TimingKey, double>();
    }

    /// <summary>
    /// Whether timing collection is enabled.
    /// </summary>
    public bool IsEnabled => _isEnabled;

    /// <summary>
    /// Records a timing measurement.
    /// </summary>
    public void Record(string operation, GpuTimingCategory category, double elapsedMs, long dataSizeBytes = 0)
    {
        if (!_isEnabled) return;

        var record = new GpuTimingRecord(operation, category, elapsedMs, dataSizeBytes);
        _records.Enqueue(record);

        // Update aggregates without string formatting allocation
        var key = new TimingKey(operation, category);
        _operationCounts.AddOrUpdate(key, 1, (_, c) => c + 1);
        _operationTotalMs.AddOrUpdate(key, elapsedMs, (_, t) => t + elapsedMs);

        // Trim if over max
        while (_records.Count > _maxRecords && _records.TryDequeue(out _)) { }
    }

    /// <summary>
    /// Starts a timing scope that automatically records when disposed.
    /// </summary>
    public TimingScope StartScope(string operation, GpuTimingCategory category, long dataSizeBytes = 0)
        => new TimingScope(this, operation, category, dataSizeBytes);

    /// <summary>
    /// Clears all recorded timing data.
    /// </summary>
    public void Clear()
    {
        while (_records.TryDequeue(out _)) { }
        _operationCounts.Clear();
        _operationTotalMs.Clear();
    }

    /// <summary>
    /// Gets a summary report of all timing data.
    /// </summary>
    public string GetSummary()
    {
        if (!_isEnabled)
            return "GPU Timing Diagnostics: DISABLED (enable for performance profiling)";

        var sb = new StringBuilder();
        sb.AppendLine("=== GPU TIMING DIAGNOSTICS SUMMARY ===");
        sb.AppendLine();

        var byCategory = new Dictionary<GpuTimingCategory, List<(string Operation, long Count, double TotalMs, double AvgMs)>>();
        foreach (var kv in _operationCounts)
        {
            long count = kv.Value;
            double totalMs = _operationTotalMs.TryGetValue(kv.Key, out var t) ? t : 0;
            double avgMs = count > 0 ? totalMs / count : 0;
            if (!byCategory.TryGetValue(kv.Key.Category, out var list))
            {
                list = new List<(string, long, double, double)>();
                byCategory[kv.Key.Category] = list;
            }
            list.Add((kv.Key.Operation, count, totalMs, avgMs));
        }

        var categorySummaries = new List<(GpuTimingCategory Category, double TotalMs, long Count, List<(string Operation, long Count, double TotalMs, double AvgMs)> Ops)>(byCategory.Count);
        double grandTotal = 0;
        foreach (var kv in byCategory)
        {
            double catTotal = 0;
            long catCount = 0;
            var ops = kv.Value;
            for (int i = 0; i < ops.Count; i++)
            {
                catTotal += ops[i].TotalMs;
                catCount += ops[i].Count;
            }
            grandTotal += catTotal;
            categorySummaries.Add((kv.Key, catTotal, catCount, ops));
        }
        categorySummaries.Sort((a, b) => b.TotalMs.CompareTo(a.TotalMs));

        for (int cIdx = 0; cIdx < categorySummaries.Count; cIdx++)
        {
            var cat = categorySummaries[cIdx];
            sb.AppendLine($"[{cat.Category}] Total: {cat.TotalMs:F3}ms | Count: {cat.Count}");
            sb.AppendLine(new string('-', 60));

            cat.Ops.Sort((a, b) => b.TotalMs.CompareTo(a.TotalMs));
            int limit = Math.Min(10, cat.Ops.Count);
            for (int i = 0; i < limit; i++)
            {
                var op = cat.Ops[i];
                sb.AppendLine($"  {op.Operation,-30} | Total: {op.TotalMs,10:F3}ms | Count: {op.Count,6} | Avg: {op.AvgMs,8:F3}ms");
            }
            sb.AppendLine();
        }

        // Overall breakdown
        sb.AppendLine("=== TIME BREAKDOWN BY CATEGORY ===");
        for (int cIdx = 0; cIdx < categorySummaries.Count; cIdx++)
        {
            var cat = categorySummaries[cIdx];
            double pct = grandTotal > 0 ? (cat.TotalMs / grandTotal * 100) : 0;
            sb.AppendLine($"  {cat.Category,-20} | {cat.TotalMs,10:F3}ms | {pct,5:F1}%");
        }
        sb.AppendLine($"  {"GRAND TOTAL",-20} | {grandTotal,10:F3}ms | 100.0%");

        return sb.ToString();
    }

    /// <summary>
    /// Gets detailed breakdown for a specific operation.
    /// </summary>
    public string GetOperationBreakdown(string operationName)
    {
        if (!_isEnabled)
            return "GPU Timing Diagnostics: DISABLED";

        var statsByCat = new Dictionary<GpuTimingCategory, (double Total, double Min, double Max, long Count, long DataBytes)>();
        foreach (var r in _records)
        {
            if (r.Operation == null || !r.Operation.StartsWith(operationName, StringComparison.Ordinal)) continue;
            if (statsByCat.TryGetValue(r.Category, out var s))
            {
                double newMin = double.IsNaN(s.Min) || double.IsNaN(r.ElapsedMs)
                    ? double.NaN
                    : (r.ElapsedMs < s.Min ? r.ElapsedMs : s.Min);
                double newMax = double.IsNaN(s.Max)
                    ? r.ElapsedMs
                    : (r.ElapsedMs > s.Max ? r.ElapsedMs : s.Max);
                statsByCat[r.Category] = (
                    s.Total + r.ElapsedMs,
                    newMin,
                    newMax,
                    s.Count + 1,
                    s.DataBytes + r.DataSizeBytes);
            }
            else
            {
                statsByCat[r.Category] = (r.ElapsedMs, r.ElapsedMs, r.ElapsedMs, 1, r.DataSizeBytes);
            }
        }

        if (statsByCat.Count == 0)
            return $"No timing data for operation: {operationName}";

        var ordered = new List<(GpuTimingCategory Category, double Total, double Min, double Max, long Count, long DataBytes)>(statsByCat.Count);
        foreach (var kv in statsByCat)
            ordered.Add((kv.Key, kv.Value.Total, kv.Value.Min, kv.Value.Max, kv.Value.Count, kv.Value.DataBytes));
        ordered.Sort((a, b) => b.Total.CompareTo(a.Total));

        var sb = new StringBuilder();
        sb.AppendLine($"=== BREAKDOWN: {operationName} ===");

        for (int i = 0; i < ordered.Count; i++)
        {
            var g = ordered[i];
            double avg = g.Count > 0 ? g.Total / g.Count : 0;
            sb.AppendLine($"  {g.Category,-20} | Total: {g.Total,10:F3}ms | Avg: {avg,8:F3}ms | Min: {g.Min,8:F3}ms | Max: {g.Max,8:F3}ms");
            if (g.DataBytes > 0)
            {
                double throughputMBps = g.DataBytes / (g.Total / 1000.0) / (1024 * 1024);
                sb.AppendLine($"    Data: {g.DataBytes / 1024.0:F1} KB | Throughput: {throughputMBps:F1} MB/s");
            }
        }

        return sb.ToString();
    }

    /// <summary>
    /// Returns recent records for inspection.
    /// </summary>
    public GpuTimingRecord[] GetRecentRecords(int count = 100)
    {
        var allRecords = _records.ToArray();
        if (allRecords.Length <= count)
            return allRecords;
        var result = new GpuTimingRecord[count];
        Array.Copy(allRecords, allRecords.Length - count, result, 0, count);
        return result;
    }

    /// <summary>
    /// RAII-style timing scope.
    /// </summary>
    public readonly struct TimingScope : IDisposable
    {
        private readonly GpuTimingDiagnostics _diagnostics;
        private readonly string _operation;
        private readonly GpuTimingCategory _category;
        private readonly long _dataSizeBytes;
        private readonly long _startTicks;

        internal TimingScope(GpuTimingDiagnostics diagnostics, string operation, GpuTimingCategory category, long dataSizeBytes)
        {
            _diagnostics = diagnostics;
            _operation = operation;
            _category = category;
            _dataSizeBytes = dataSizeBytes;
            _startTicks = diagnostics._isEnabled ? Stopwatch.GetTimestamp() : 0;
        }

        public void Dispose()
        {
            if (!_diagnostics._isEnabled) return;

            long endTicks = Stopwatch.GetTimestamp();
            double elapsedMs = (endTicks - _startTicks) * 1000.0 / Stopwatch.Frequency;
            _diagnostics.Record(_operation, _category, elapsedMs, _dataSizeBytes);
        }
    }
}
