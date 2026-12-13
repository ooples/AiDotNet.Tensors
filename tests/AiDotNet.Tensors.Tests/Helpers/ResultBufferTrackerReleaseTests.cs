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
