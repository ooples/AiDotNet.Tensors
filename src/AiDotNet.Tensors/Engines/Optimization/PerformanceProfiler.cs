using System;
using System.Collections.Concurrent;
using System.Diagnostics;
using System.Linq;
using System.Threading;

namespace AiDotNet.Tensors.Engines.Optimization
{
    /// <summary>
    /// Thread-safe performance profiler for tracking operation timings and statistics.
    /// Use this to measure and optimize tensor operations.
    /// </summary>
    public sealed class PerformanceProfiler
    {
        private static readonly Lazy<PerformanceProfiler> _instance =
            new Lazy<PerformanceProfiler>(() => new PerformanceProfiler());

        private static readonly string s_dashLine = new string('-', 120);

        private sealed class StatsBucket
        {
            public readonly string OperationName;
            public long CallCount;
            public long TotalTicks;
            public long MinTicks;
            public long MaxTicks;
            public long TotalMemoryBytes;

            public StatsBucket(string operationName, long elapsedTicks, long memoryBytes)
            {
                OperationName = operationName;
                CallCount = 1;
                TotalTicks = elapsedTicks;
                MinTicks = elapsedTicks;
                MaxTicks = elapsedTicks;
                TotalMemoryBytes = memoryBytes;
            }

            private readonly object _sync = new object();

            public void Record(long elapsedTicks, long memoryBytes)
            {
                lock (_sync)
                {
                    CallCount++;
                    TotalTicks += elapsedTicks;
                    TotalMemoryBytes += memoryBytes;
                    if (elapsedTicks < MinTicks) MinTicks = elapsedTicks;
                    if (elapsedTicks > MaxTicks) MaxTicks = elapsedTicks;
                }
            }

            public OperationStats Snapshot()
            {
                lock (_sync)
                {
                    return new OperationStats
                    {
                        OperationName = OperationName,
                        CallCount = CallCount,
                        TotalTicks = TotalTicks,
                        MinTicks = MinTicks,
                        MaxTicks = MaxTicks,
                        TotalMemoryBytes = TotalMemoryBytes
                    };
                }
            }
        }

        private readonly ConcurrentDictionary<string, StatsBucket> _stats;

        /// <summary>
        /// Gets the singleton instance of the profiler
        /// </summary>
        public static PerformanceProfiler Instance => _instance.Value;

        // Keep the public process profiler untouched. A model owns its counters, and only
        // operations in its execution context can see them, including async continuations.
        private static readonly AsyncLocal<ModelScope?> _model = new();
        internal static PerformanceProfiler Current => _model.Value?.Target ?? Instance;

        internal static PerformanceProfiler CreateForModel() => new PerformanceProfiler { Enabled = true };

        internal static IDisposable? UseForModel(PerformanceProfiler? profiler)
        {
            var parent = _model.Value;
            // The normal unprofiled path needs no allocation or execution-context write.
            if (profiler is null && parent?.Target is null) return null;
            var scope = new ModelScope(parent, profiler);
            _model.Value = scope;
            return scope;
        }

        private sealed class ModelScope : IDisposable
        {
            private readonly ModelScope? _parent;
            private PerformanceProfiler? _target;

            internal ModelScope(ModelScope? parent, PerformanceProfiler? target)
            {
                _parent = parent;
                _target = target;
            }

            internal PerformanceProfiler? Target => Volatile.Read(ref _target);

            public void Dispose()
            {
                // An execution context copied into detached work can outlive this operation.
                // Revoke its access to this profile too, without clobbering a nested scope.
                Interlocked.Exchange(ref _target, null);
                if (ReferenceEquals(_model.Value, this)) _model.Value = _parent;
            }
        }

        /// <summary>
        /// Enable or disable profiling (disabled by default for production)
        /// </summary>
        public bool Enabled { get; set; }

        private PerformanceProfiler()
        {
            _stats = new ConcurrentDictionary<string, StatsBucket>();
            Enabled = false;
        }

        /// <summary>
        /// Starts profiling an operation
        /// </summary>
        public IDisposable Profile(string operationName)
        {
            if (!Enabled)
                return DisposableHelper.Empty;

            return new ProfileScope(this, operationName);
        }

        /// <summary>
        /// Records a completed operation
        /// </summary>
        internal void RecordOperation(string operationName, long elapsedTicks, long memoryBytes = 0)
        {
            if (!Enabled)
                return;

            if (_stats.TryGetValue(operationName, out var bucket))
            {
                bucket.Record(elapsedTicks, memoryBytes);
                return;
            }

            var created = new StatsBucket(operationName, elapsedTicks, memoryBytes);
            var existing = _stats.GetOrAdd(operationName, created);
            if (!ReferenceEquals(existing, created))
            {
                existing.Record(elapsedTicks, memoryBytes);
            }
        }

        /// <summary>
        /// Gets statistics for a specific operation
        /// </summary>
        public OperationStats? GetStats(string operationName)
        {
            return _stats.TryGetValue(operationName, out var bucket) ? bucket.Snapshot() : null;
        }

        /// <summary>
        /// Gets all recorded statistics
        /// </summary>
        public OperationStats[] GetAllStats()
        {
            var entries = _stats.ToArray();
            if (entries.Length == 0)
                return Array.Empty<OperationStats>();

            var result = new OperationStats[entries.Length];
            for (int i = 0; i < entries.Length; i++)
                result[i] = entries[i].Value.Snapshot();

            Array.Sort(result, static (a, b) => b.TotalTicks.CompareTo(a.TotalTicks));
            return result;
        }

        /// <summary>
        /// Clears all statistics
        /// </summary>
        public void Clear()
        {
            _stats.Clear();
        }

        /// <summary>
        /// Generates a performance report
        /// </summary>
        public string GenerateReport()
        {
            var stats = GetAllStats();
            if (stats.Length == 0)
                return "No profiling data available.";

            var report = new System.Text.StringBuilder(stats.Length * 112 + 320);
            report.AppendLine("=== Performance Profile Report ===");
            report.AppendLine();
            report.AppendLine($"{"Operation",-40} {"Calls",10} {"Total (ms)",12} {"Avg (ms)",12} {"Min (ms)",12} {"Max (ms)",12} {"Memory (MB)",12}");
            report.AppendLine(s_dashLine);

            double totalMs = 0;
            for (int i = 0; i < stats.Length; i++)
            {
                var stat = stats[i];
                totalMs += stat.TotalMilliseconds;
                report.AppendLine($"{stat.OperationName,-40} {stat.CallCount,10} {stat.TotalMilliseconds,12:F3} " +
                                $"{stat.AverageMilliseconds,12:F3} {stat.MinMilliseconds,12:F3} " +
                                $"{stat.MaxMilliseconds,12:F3} {stat.TotalMemoryMB,12:F2}");
            }

            report.AppendLine();
            report.AppendLine($"Total operations: {stats.Length}");
            report.AppendLine($"Total time: {totalMs:F3} ms");

            return report.ToString();
        }

        private sealed class ProfileScope : IDisposable
        {
            private readonly PerformanceProfiler _profiler;
            private readonly string _operationName;
            private readonly long _startTicks;
            private readonly long _startMemory;

            public ProfileScope(PerformanceProfiler profiler, string operationName)
            {
                _profiler = profiler;
                _operationName = operationName;
#if NET6_0_OR_GREATER
                // Use per-thread allocation tracking for more accurate measurements
                _startMemory = GC.GetAllocatedBytesForCurrentThread();
#else
                // Fallback for .NET Framework - less accurate but functional
                _startMemory = GC.GetTotalMemory(false);
#endif
                _startTicks = Stopwatch.GetTimestamp();
            }

            public void Dispose()
            {
                long elapsedTicks = Stopwatch.GetTimestamp() - _startTicks;
#if NET6_0_OR_GREATER
                long endMemory = GC.GetAllocatedBytesForCurrentThread();
#else
                long endMemory = GC.GetTotalMemory(false);
#endif
                // Only report positive memory delta (allocation), ignore GC effects
                long memoryDelta = Math.Max(0, endMemory - _startMemory);

                _profiler.RecordOperation(_operationName, elapsedTicks, memoryDelta);
            }
        }

        private static class DisposableHelper
        {
            public static readonly IDisposable Empty = new EmptyDisposable();

            private class EmptyDisposable : IDisposable
            {
                public void Dispose() { }
            }
        }
    }

    /// <summary>
    /// Statistics for a profiled operation
    /// </summary>
    public class OperationStats
    {
        public string OperationName { get; set; } = string.Empty;
        public long CallCount { get; set; }
        public long TotalTicks { get; set; }
        public long MinTicks { get; set; }
        public long MaxTicks { get; set; }
        public long TotalMemoryBytes { get; set; }

        public double TotalMilliseconds => TotalTicks * 1000.0 / Stopwatch.Frequency;
        public double AverageMilliseconds => CallCount > 0 ? TotalMilliseconds / CallCount : 0;
        public double MinMilliseconds => MinTicks * 1000.0 / Stopwatch.Frequency;
        public double MaxMilliseconds => MaxTicks * 1000.0 / Stopwatch.Frequency;
        public double TotalMemoryMB => TotalMemoryBytes / (1024.0 * 1024.0);
        public double AverageMemoryMB => CallCount > 0 ? TotalMemoryMB / CallCount : 0;

        public double ThroughputOpsPerSecond => TotalMilliseconds > 0 ? CallCount / (TotalMilliseconds / 1000.0) : 0;
    }
}
