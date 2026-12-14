#if NET5_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Helpers;

/// <summary>
/// #1952: free tracked arrays (owner collected, not reused yet) used to be trimmed to
/// <see cref="ResultBufferTracker.FreeCapBytes"/> only on the next large miss, so a process that went idle after a job
/// kept up to <see cref="ResultBufferTracker.HardCapBytes"/> of dead results reachable through the tracker after a full
/// compacting collection. Every gen-2 collection now trims them to the cap, and
/// <see cref="AiDotNetEngine.ReleaseCachedResults"/> drops them all. Arrays of live results are never released.
/// </summary>
/// <remarks>
/// Other test collections run in parallel and may track arrays of their own, so the primary checks are on the arrays
/// these tests produce (tracked or not, collected or not) and on the tracker's own counters; the managed-heap size is
/// only a sanity bound.
/// </remarks>
[Collection(ResultBufferTrackerCollection.Name)]
public sealed class ResultBufferTrackerReleaseTests
{
    // Distinct sizes of 8-15 MB each (~90 MB in all): more than a small free cap, and no result can reuse another's array.
    private static readonly int[] Sizes = { 1000, 1050, 1100, 1150, 1200, 1250, 1300, 1350 };

    private static Matrix<double> Square(int n)
    {
        var m = new Matrix<double>(n, n);
        var span = m.AsWritableSpanUnmarked();
        for (int i = 0; i < span.Length; i++) span[i] = i;
        return m;
    }

    // Produces one result in a frame of its own and returns its array through a weak reference only.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference ProduceAndDrop(int n)
    {
        var result = Square(n).Multiply(2.0);
        return new WeakReference(result.AsSpanUnmarkedArray());
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static List<WeakReference> ProduceAndDropAll()
    {
        var arrays = new List<WeakReference>();
        foreach (int n in Sizes) arrays.Add(ProduceAndDrop(n));
        return arrays;
    }

    private static long BytesOf(int n) => (long)n * n * sizeof(double);

    private static long TotalBytes()
    {
        long total = 0;
        foreach (int n in Sizes) total += BytesOf(n);
        return total;
    }

    // Bytes of the produced arrays the tracker still holds (alive only through it, since nothing else references them).
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static long TrackedBytesOf(List<WeakReference> arrays)
    {
        long bytes = 0;
        foreach (var weak in arrays)
            if (weak.Target is double[] array && ResultBufferTracker.IsTracked(array)) bytes += (long)array.Length * sizeof(double);
        return bytes;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static int AliveCount(List<WeakReference> arrays)
    {
        int alive = 0;
        foreach (var weak in arrays) if (weak.IsAlive) alive++;
        return alive;
    }

    private static void FullCompactingCollect()
    {
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        // The gen-2 hook runs on the finalizer thread after the collection that queued it: wait for it, or the
        // assertions race the trim. (The first wait also guarantees the hook is not still running from an earlier
        // collection, which would let the second collection pass without queueing it.)
        GC.WaitForPendingFinalizers();
    }

    private static void WithSettings(long freeCap, Action body)
    {
        long savedBudget = ResultBufferTracker.CollectBudgetBytes, savedCap = ResultBufferTracker.FreeCapBytes;
        bool savedStress = ResultBufferTracker.Stress;
        // No induced collections (and so no miss-time trim) while the results are produced: only the gen-2 hook or the
        // release call may trim here.
        ResultBufferTracker.CollectBudgetBytes = long.MaxValue / 64;
        ResultBufferTracker.FreeCapBytes = freeCap;
        ResultBufferTracker.Stress = false;
        try { body(); }
        finally
        {
            ResultBufferTracker.CollectBudgetBytes = savedBudget;
            ResultBufferTracker.FreeCapBytes = savedCap;
            ResultBufferTracker.Stress = savedStress;
        }
    }

    [Fact]
    public void FullCollection_TrimsFreeArraysToTheCap_WithoutALargeMiss()
    {
        const long smallCap = 4L << 20;   // below every produced size, so none of them may stay free
        WithSettings(long.MaxValue / 64, () =>
        {
            var arrays = ProduceAndDropAll();
            // With a cap above everything, a full collection frees the owners but keeps every array for reuse.
            FullCompactingCollect();
            Assert.Equal(TotalBytes(), TrackedBytesOf(arrays));
            long heapBefore = GC.GetTotalMemory(forceFullCollection: true);
            long trimsBefore = Interlocked.Read(ref ResultBufferTracker.Gen2Trims);

            ResultBufferTracker.FreeCapBytes = smallCap;
            FullCompactingCollect();
            // The hook skips a collection while another thread holds the tracker's lock (it never blocks the
            // finalizer thread); the next gen-2 collection trims instead.
            for (int attempt = 0; attempt < 5 && Interlocked.Read(ref ResultBufferTracker.Gen2Trims) == trimsBefore; attempt++)
                FullCompactingCollect();

            Assert.True(Interlocked.Read(ref ResultBufferTracker.Gen2Trims) > trimsBefore, "no gen-2 collection trimmed the tracker");
            Assert.Equal(0, TrackedBytesOf(arrays));
            // Another test collection may release results of its own meanwhile; any gen-2 collection trims it back.
            long free = ResultBufferTracker.FreeBytes;
            for (int attempt = 0; attempt < 3 && free > smallCap; attempt++)
            {
                FullCompactingCollect();
                free = ResultBufferTracker.FreeBytes;
            }
            Assert.True(free <= smallCap, $"the tracker holds {free} free bytes after a full collection, over its {smallCap}-byte cap");

            // Released by the tracker, the arrays are garbage: the next collection reclaims them.
            FullCompactingCollect();
            Assert.Equal(0, AliveCount(arrays));
            // Sanity bound only (other collections allocate in parallel): the heap shrank by a fair part of them.
            long heapAfter = GC.GetTotalMemory(forceFullCollection: true);
            Assert.True(heapBefore - heapAfter >= TotalBytes() / 4,
                $"the managed heap went from {heapBefore} to {heapAfter} bytes after releasing {TotalBytes()} bytes of free arrays");
        });
    }

    [Fact]
    public void ReleaseCachedResults_DropsEveryFreeArray()
    {
        WithSettings(long.MaxValue / 64, () =>
        {
            var arrays = ProduceAndDropAll();
            FullCompactingCollect();
            Assert.Equal(TotalBytes(), TrackedBytesOf(arrays));

            long released = AiDotNetEngine.ReleaseCachedResults();

            Assert.True(released >= TotalBytes(), $"released {released} bytes, fewer than the {TotalBytes()} free here");
            Assert.Equal(0, TrackedBytesOf(arrays));
            FullCompactingCollect();
            Assert.Equal(0, AliveCount(arrays));
        });
    }

    // A disposed result's array waits in the thread cache for the next result of its size (parked in the tracker).
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference DisposeIntoTheThreadCache(int n)
    {
        var input = new Tensor<double>(new[] { n, n });
        input.AsWritableSpan().Fill(1.5);
        var result = new CpuEngine().TensorAdd(input, input);
        var array = result.GetDataArrayUnmarked();
        Assert.True(ResultBufferTracker.IsTracked(array), "a large result was not tracked");
        long retainedBefore = ThreadLocalTensorCache<double>.RetainedBytes;
        result.Dispose();
        Assert.True(ThreadLocalTensorCache<double>.RetainedBytes > retainedBefore, "the thread cache did not take the disposed result");
        return new WeakReference(array);
    }

    // In a frame of its own, so no local of the test method keeps the array reachable.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool StillTracked(WeakReference array) => array.Target is double[] held && ResultBufferTracker.IsTracked(held);

    [Fact]
    public void ReleaseCachedResults_AlsoDropsTheThreadCachesBuffers()
    {
        // Taken over from #1954: a disposed result's array is not free (the thread cache holds it for the next rent), so
        // dropping the free arrays alone would keep it. The release call clears the calling thread's cache first.
        WithSettings(long.MaxValue / 64, () =>
        {
            Assert.Null(TensorArena.Current);
            ThreadLocalTensorCache<double>.Clear();
            var array = DisposeIntoTheThreadCache(1000);
            FullCompactingCollect();
            Assert.True(array.IsAlive, "the thread cache's buffer was collected before the release call");

            AiDotNetEngine.ReleaseCachedResults();

            Assert.Equal(0, ThreadLocalTensorCache<double>.RetainedBytes);
            Assert.False(StillTracked(array), "the tracker still holds the buffer");
            FullCompactingCollect();
            Assert.False(array.IsAlive, "the thread cache's buffer survived the release call");
        });
    }

    [Fact]
    public void Gen2Trim_KeepsFreeArraysWithinTheCap_AndNeverLiveOnes()
    {
        WithSettings(long.MaxValue / 64, () =>
        {
            var live = Square(Sizes[0]).Multiply(2.0);
            var liveArray = live.AsSpanUnmarkedArray();
            var arrays = ProduceAndDropAll();
            FullCompactingCollect();
            Assert.Equal(TotalBytes(), TrackedBytesOf(arrays));

            // Within the cap the trim keeps them for reuse; with a zero cap it drops every free one, never the live one.
            Assert.True(ResultBufferTracker.OnGen2Collection());
            Assert.Equal(TotalBytes(), TrackedBytesOf(arrays));
            ResultBufferTracker.FreeCapBytes = 0;
            Assert.True(ResultBufferTracker.OnGen2Collection());
            Assert.Equal(0, TrackedBytesOf(arrays));
            Assert.True(ResultBufferTracker.IsTracked(liveArray), "the gen-2 trim released a live result's array");
            GC.KeepAlive(live);
        });
    }

    [Fact]
    public void FreeBytes_CountsOnlyFreeArrays()
    {
        WithSettings(long.MaxValue / 64, () =>
        {
            AiDotNetEngine.ReleaseCachedResults();
            var live = Square(Sizes[1]).Multiply(2.0);
            var arrays = ProduceAndDropAll();
            FullCompactingCollect();
            // Other collections may add free arrays of their own, never take these: no one rents these sizes.
            Assert.True(ResultBufferTracker.FreeBytes >= TotalBytes(), $"free bytes {ResultBufferTracker.FreeBytes} < {TotalBytes()}");
            Assert.True(AiDotNetEngine.ReleaseCachedResults() >= TotalBytes());
            Assert.Equal(0, TrackedBytesOf(arrays));
            Assert.True(ResultBufferTracker.IsTracked(live.AsSpanUnmarkedArray()));
            GC.KeepAlive(live);
        });
    }

    private sealed class ThrowingListener : System.Diagnostics.TraceListener
    {
        internal int Calls;
        public override void Write(string? message) { Calls++; throw new System.IO.IOException("listener failed"); }
        public override void WriteLine(string? message) { Calls++; throw new System.IO.IOException("listener failed"); }
    }

    [Fact]
    public void Gen2Trim_Failure_NeverEscapes_EvenWhenTheTraceListenerThrows()
    {
        // The hook runs in a finalizer, where an escaping exception ends the process. A failed trim is reported through
        // Trace, and a listener that throws while reporting it must not let that second exception out either.
        var listener = new ThrowingListener();
        System.Diagnostics.Trace.Listeners.Add(listener);
        try
        {
            bool trimmed = ResultBufferTracker.RunGen2Trim(() => throw new System.IO.IOException("trim failed"));
            Assert.False(trimmed);
            Assert.True(listener.Calls > 0, "the failure was not reported");
        }
        finally
        {
            System.Diagnostics.Trace.Listeners.Remove(listener);
        }
        Assert.True(ResultBufferTracker.RunGen2Trim(() => true));
    }

    [Fact]
    public void LiveResults_AreNeverReleased()
    {
        WithSettings(0, () =>
        {
            var live = new List<Matrix<double>>();
            foreach (int n in Sizes) live.Add(Square(n).Multiply(2.0));
            var arrays = new List<double[]>();
            foreach (var m in live) arrays.Add(m.AsSpanUnmarkedArray());
            foreach (var array in arrays) Assert.True(ResultBufferTracker.IsTracked(array), "a large result was not tracked");

            // A zero free cap: the gen-2 hook and the release call drop everything free, but nothing here is free.
            FullCompactingCollect();
            AiDotNetEngine.ReleaseCachedResults();
            FullCompactingCollect();

            for (int i = 0; i < live.Count; i++)
            {
                Assert.True(ResultBufferTracker.IsTracked(arrays[i]), $"the array of live result {i} was released");
                Assert.Same(arrays[i], live[i].AsSpanUnmarkedArray());
                var values = live[i].AsSpanUnmarked();
                for (int j = 0; j < values.Length; j += 4099) Assert.Equal(j * 2.0, values[j]);
            }
            GC.KeepAlive(live);
        });
    }
}
#endif
