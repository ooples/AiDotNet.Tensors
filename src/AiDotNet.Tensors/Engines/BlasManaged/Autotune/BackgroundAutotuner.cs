using System;
using System.Buffers;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using AiDotNet.Tensors.Helpers;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Engines.BlasManaged;

/// <summary>
/// Bounded-LRU shape-sighting tracker (#375 G4). Gates background measurement to a
/// shape's 2nd+ sighting (one-shot shapes never sweep) and de-dups so concurrent
/// callers enqueue a shape once while its measurement is in flight. Shape identity
/// includes the transpose flags — a transB call is a different tuning target than
/// the non-transposed shape, and the shapes reaching strategy selection are typically
/// transposed (Sub-S handles non-transposed aligned GEMM).
/// </summary>
internal sealed class SightingTracker
{
    internal readonly record struct ShapeId(int M, int N, int K, bool Fp64, bool TransA, bool TransB);

    private readonly int _capacity;
    private readonly object _lock = new();
    private readonly LinkedList<ShapeId> _lru = new();
    private readonly Dictionary<ShapeId, (LinkedListNode<ShapeId> node, int count, bool inFlight)> _map = new();

    public SightingTracker(int capacity = 4096)
    {
        if (capacity < 1)
            throw new ArgumentOutOfRangeException(nameof(capacity), capacity,
                "Capacity must be >= 1 (a non-positive cap would evict from an empty LRU and dereference null).");
        _capacity = capacity;
    }

    /// <summary>Record a sighting; return true iff this shape should be measured now
    /// (2nd+ sighting and not already in flight).</summary>
    public bool RecordAndShouldMeasure(ShapeId id)
    {
        lock (_lock)
        {
            if (_map.TryGetValue(id, out var e))
            {
                _lru.Remove(e.node);
                _lru.AddFirst(e.node);
                int newCount = e.count + 1;
                bool measure = newCount >= 2 && !e.inFlight;
                _map[id] = (e.node, newCount, e.inFlight || measure);
                return measure;
            }
            LinkedListNode<ShapeId> node;
            if (_map.Count >= _capacity && _lru.Last is LinkedListNode<ShapeId> oldest)
            {
                _lru.RemoveLast();
                _map.Remove(oldest.Value);
                oldest.Value = id;
                node = oldest;
            }
            else
            {
                node = new LinkedListNode<ShapeId>(id);
            }
            _lru.AddFirst(node);
            _map[id] = (node, 1, false);
            return false;
        }
    }

    /// <summary>Clear the in-flight flag after a measurement completes.</summary>
    public void MarkDone(ShapeId id)
    {
        lock (_lock)
        {
            if (_map.TryGetValue(id, out var e))
                _map[id] = (e.node, e.count, false);
        }
    }
}

/// <summary>
/// Non-blocking background strategy autotuner (#375 Phase 3). A single below-normal
/// priority worker sweeps Streaming / PackAOnly / PackBoth on freshly-allocated scratch
/// buffers (never caller data, G5-safe), in the serving path's current BlasMode, and
/// persists the winner (strategy + blocking, KernelVersion-tagged) under the trans-aware
/// shape key. Skips large shapes (G3) — those get offline pre-warm instead.
/// </summary>
internal static class BackgroundAutotuner
{
    internal const long WorkCeiling = 8_000_000L;  // skip background measurement above this

    private static readonly BlockingCollection<SightingTracker.ShapeId> _queue =
        new(boundedCapacity: 64);
    private static readonly SightingTracker _tracker = new();
    private static int _started;

    /// <summary>
    /// Master switch for the background autotuner. Default ON (the #375 differentiator —
    /// learn the deployment's shapes without blocking). The test suite turns it OFF so its
    /// concurrent measurement load doesn't perturb timing-sensitive tests; the tests that
    /// exercise it re-enable locally inside their serialized collection.
    /// </summary>
    internal static bool Enabled { get; set; } = true;

    internal static bool ShouldMeasureSize(int m, int n, int k) => (long)m * n * k <= WorkCeiling;

    /// <summary>
    /// Called from SelectStrategy. Records the sighting and enqueues a measurement on the
    /// 2nd+ sighting of a not-too-large shape. Never blocks the caller.
    /// </summary>
    public static void Observe(int m, int n, int k, bool fp64, bool transA, bool transB)
    {
        if (!Enabled || !ShouldMeasureSize(m, n, k)) return;
        // Deterministic mode never consults the learned cache (see the determinism gate in
        // Dispatcher.SelectStrategy), so measuring for it would burn wall-clock producing an
        // entry nothing reads. Gated HERE, in the dispatch-path entry point, rather than
        // inside Measure() — so MeasureNowForTest and the offline pre-warm pipeline keep
        // working regardless of the ambient mode.
        if (BlasProvider.IsDeterministicMode) return;
        var id = new SightingTracker.ShapeId(m, n, k, fp64, transA, transB);
        if (!_tracker.RecordAndShouldMeasure(id)) return;
        EnsureStarted();
        if (!_queue.TryAdd(id)) _tracker.MarkDone(id); // queue full → drop, re-eligible later
    }

    private static void EnsureStarted()
    {
        if (Interlocked.CompareExchange(ref _started, 1, 0) != 0) return;
        var t = new Thread(WorkerLoop)
        {
            IsBackground = true,
            Priority = ThreadPriority.BelowNormal,
            Name = "AiDotNet-BlasAutotuner",
        };
        DetachedContext.Start(t);
    }

    [MethodImpl(Hot)]
    private static void WorkerLoop()
    {
        foreach (var id in _queue.GetConsumingEnumerable())
        {
            try { Measure(id); }
            catch { /* best-effort; table default stands */ }
            finally { _tracker.MarkDone(id); }
            Thread.Yield();
        }
    }

    /// <summary>Synchronous measurement entry point for tests + the pre-warm pipeline.</summary>
    internal static void MeasureNowForTest(SightingTracker.ShapeId id) => Measure(id);

    [MethodImpl(Hot)]
    private static void Measure(SightingTracker.ShapeId id)
    {
        bool deterministic = BlasProvider.IsDeterministicMode;
        var shape = id.Fp64
            ? BlasManagedAutotune.EncodeShape<double>(id.M, id.N, id.K, id.TransA, id.TransB, 0, 0, false, deterministic)
            : BlasManagedAutotune.EncodeShape<float>(id.M, id.N, id.K, id.TransA, id.TransB, 0, 0, false, deterministic);

        // Candidate strategies. PackAOnly has no transB path (Gemm redirects it to PackBoth),
        // so skip it as a distinct candidate when transB to avoid a redundant PackBoth timing.
        Span<PackingMode> candidates = id.TransB
            ? stackalloc[] { PackingMode.ForceStreaming, PackingMode.ForcePackBoth }
            : stackalloc[] { PackingMode.ForceStreaming, PackingMode.ForcePackAOnly, PackingMode.ForcePackBoth };

        PackingMode best = id.Fp64
            ? SweepFp64(id, candidates)
            : SweepFp32(id, candidates);
        // Strategy + (heuristic) blocking stored together (G11). Blocking refinement reuses
        // the heuristic defaults for now; the strategy is the measured winner.
        BlasManagedAutotune.StoreStrategy(shape, best, ParallelismAxis.M,
            mc: 64, nc: 64, kc: 64, threadCount: Environment.ProcessorCount, BlasKernelVersion.Current);
    }

    [MethodImpl(Hot)]
    private static PackingMode SweepFp32(SightingTracker.ShapeId id, ReadOnlySpan<PackingMode> candidates)
    {
        int aRows = id.TransA ? id.K : id.M, aCols = id.TransA ? id.M : id.K;
        int bRows = id.TransB ? id.N : id.K, bCols = id.TransB ? id.K : id.N;
        int aLen = aRows * aCols;
        int bLen = bRows * bCols;
        int cLen = id.M * id.N;
        var a = ArrayPool<float>.Shared.Rent(aLen);
        var b = ArrayPool<float>.Shared.Rent(bLen);
        var c = ArrayPool<float>.Shared.Rent(cLen);
        try
        {
            uint state = 0x9E3779B9u;
            FillScratchFloat(a, aLen, ref state);
            FillScratchFloat(b, bLen, ref state);
            var aSpan = new ReadOnlySpan<float>(a, 0, aLen);
            var bSpan = new ReadOnlySpan<float>(b, 0, bLen);
            var cSpan = new Span<float>(c, 0, cLen);

            PackingMode best = PackingMode.ForceStreaming;
            long bestTicks = long.MaxValue;
            for (int ci = 0; ci < candidates.Length; ci++)
            {
                var opts = new BlasOptions<float> { PackingMode = candidates[ci] };
                for (int w = 0; w < 3; w++)
                    BlasManaged.Gemm<float>(aSpan, aCols, id.TransA, bSpan, bCols, id.TransB, cSpan, id.N, id.M, id.N, id.K, opts);
                long ticks = MinOfNTicks<float>(aSpan, aCols, id.TransA, bSpan, bCols, id.TransB, cSpan, id.M, id.N, id.K, in opts);
                if (ticks < bestTicks) { bestTicks = ticks; best = candidates[ci]; }
            }
            return best;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(a);
            ArrayPool<float>.Shared.Return(b);
            ArrayPool<float>.Shared.Return(c);
        }
    }

    [MethodImpl(Hot)]
    private static PackingMode SweepFp64(SightingTracker.ShapeId id, ReadOnlySpan<PackingMode> candidates)
    {
        int aRows = id.TransA ? id.K : id.M, aCols = id.TransA ? id.M : id.K;
        int bRows = id.TransB ? id.N : id.K, bCols = id.TransB ? id.K : id.N;
        int aLen = aRows * aCols;
        int bLen = bRows * bCols;
        int cLen = id.M * id.N;
        var a = ArrayPool<double>.Shared.Rent(aLen);
        var b = ArrayPool<double>.Shared.Rent(bLen);
        var c = ArrayPool<double>.Shared.Rent(cLen);
        try
        {
            uint state = 0x9E3779B9u;
            FillScratchDouble(a, aLen, ref state);
            FillScratchDouble(b, bLen, ref state);
            var aSpan = new ReadOnlySpan<double>(a, 0, aLen);
            var bSpan = new ReadOnlySpan<double>(b, 0, bLen);
            var cSpan = new Span<double>(c, 0, cLen);

            PackingMode best = PackingMode.ForceStreaming;
            long bestTicks = long.MaxValue;
            for (int ci = 0; ci < candidates.Length; ci++)
            {
                var opts = new BlasOptions<double> { PackingMode = candidates[ci] };
                for (int w = 0; w < 3; w++)
                    BlasManaged.Gemm<double>(aSpan, aCols, id.TransA, bSpan, bCols, id.TransB, cSpan, id.N, id.M, id.N, id.K, opts);
                long ticks = MinOfNTicks<double>(aSpan, aCols, id.TransA, bSpan, bCols, id.TransB, cSpan, id.M, id.N, id.K, in opts);
                if (ticks < bestTicks) { bestTicks = ticks; best = candidates[ci]; }
            }
            return best;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(a);
            ArrayPool<double>.Shared.Return(b);
            ArrayPool<double>.Shared.Return(c);
        }
    }

    private static void FillScratchFloat(float[] dst, int len, ref uint state)
    {
        const float Scale = 2f / 16777216f;
        for (int i = 0; i < len; i++)
        {
            uint x = state;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            state = x;
            dst[i] = (x >> 8) * Scale - 1f;
        }
    }

    private static void FillScratchDouble(double[] dst, int len, ref uint state)
    {
        const double Scale = 2.0 / 16777216.0;
        for (int i = 0; i < len; i++)
        {
            uint x = state;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            state = x;
            dst[i] = (x >> 8) * Scale - 1.0;
        }
    }

    /// <summary>
    /// #653: per-run MIN over N timings, NOT the sum/mean of a run-batch. The background sweep
    /// runs concurrently with foreground work (BelowNormal, but not exclusive), so any single
    /// run can be preempted/contended; summing 10 runs lets one spike inflate a strategy and
    /// pick the wrong winner. The MIN captures the contention-free slice — the strategy's true
    /// cost — and is what makes the learned choice match a clean micro-benchmark.
    /// </summary>
    [MethodImpl(Hot)]
    private static long MinOfNTicks<T>(
        ReadOnlySpan<T> a, int aCols, bool transA, ReadOnlySpan<T> b, int bCols, bool transB,
        Span<T> c, int m, int n, int k, in BlasOptions<T> opts, int reps = 12) where T : unmanaged
    {
        long best = long.MaxValue;
        for (int i = 0; i < reps; i++)
        {
            long start = Stopwatch.GetTimestamp();
            BlasManaged.Gemm<T>(a, aCols, transA, b, bCols, transB, c, n, m, n, k, opts);
            long elapsed = Stopwatch.GetTimestamp() - start;
            if (elapsed < best) best = elapsed;
        }
        return best;
    }
}
