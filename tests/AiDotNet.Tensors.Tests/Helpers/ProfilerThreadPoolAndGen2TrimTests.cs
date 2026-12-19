// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Diagnostics;
using System.Threading;
using AiDotNet.Tensors.Helpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Helpers;

[Collection("CompilationGlobalState")]
public sealed class PersistentParallelExecutorLazySpawnAndParkTests
{
    private readonly ITestOutputHelper _output;

    public PersistentParallelExecutorLazySpawnAndParkTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static bool PoolDisabled => Environment.GetEnvironmentVariable("AIDOTNET_COOP_POOL") == "0";

    [SkippableFact]
    public void LazySpawn_RespectsMaxDegreeOfParallelism_AndGrowsWithoutPermanentCap()
    {
        Skip.If(PoolDisabled, "AIDOTNET_COOP_POOL=0: dispatches never reach the persistent workers.");
        int priorDop = CpuParallelSettings.MaxDegreeOfParallelism;
        var priorWarm = PersistentParallelExecutor.WarmWindow;
        try
        {
            PersistentParallelExecutor.WarmWindow = TimeSpan.Zero;
            var pool = new PersistentParallelExecutor(32);
            Assert.Equal(32, pool.WorkerCount);
            Assert.Equal(0, pool.SpawnedWorkerCount);
            Assert.True(pool.IsParked(0));

            CpuParallelSettings.MaxDegreeOfParallelism = 1;
            int sum = 0;
            pool.Execute(32, i => Interlocked.Add(ref sum, i));
            Assert.Equal(32 * 31 / 2, sum);
            Assert.Equal(0, pool.SpawnedWorkerCount);

            CpuParallelSettings.MaxDegreeOfParallelism = 4;
            pool.Execute(32, _ => Thread.SpinWait(100));
            Assert.Equal(3, pool.SpawnedWorkerCount);

            CpuParallelSettings.MaxDegreeOfParallelism = 8;
            pool.Execute(64, _ => Thread.SpinWait(100));
            Assert.Equal(7, pool.SpawnedWorkerCount);
            Assert.True(pool.IsParked(7));

            _output.WriteLine($"Capacity={pool.WorkerCount}, Spawned@DoP8={pool.SpawnedWorkerCount} (was eager 32).");
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = priorDop;
            PersistentParallelExecutor.WarmWindow = priorWarm;
        }
    }

    [SkippableFact]
    public void LoweringMaxDegreeOfParallelism_ParksExcessWorkersImmediately()
    {
        Skip.If(PoolDisabled, "AIDOTNET_COOP_POOL=0: dispatches never reach the persistent workers.");
        Skip.If(Environment.ProcessorCount < 6, "Needs at least 6 logical processors.");
        int priorDop = CpuParallelSettings.MaxDegreeOfParallelism;
        var priorWarm = PersistentParallelExecutor.WarmWindow;
        try
        {
            var pool = new PersistentParallelExecutor(8);
            PersistentParallelExecutor.WarmWindow = TimeSpan.FromSeconds(5);
            CpuParallelSettings.MaxDegreeOfParallelism = 6;

            pool.Execute(48, _ => Thread.SpinWait(20_000));
            Assert.True(WaitUntil(() => AllUnparked(pool, 5), 500), "expected 5 workers to be spinning");

            // Lower cap without dispatching again: slots 1..4 must park promptly instead of spinning for 5 seconds.
            var sw = Stopwatch.StartNew();
            CpuParallelSettings.MaxDegreeOfParallelism = 2;
            bool parked = WaitUntil(() => AllParked(pool, 1, 5), 500);
            sw.Stop();

            Assert.True(parked, $"excess workers did not park within 500 ms (elapsed={sw.ElapsedMilliseconds} ms)");
            _output.WriteLine($"Excess workers 1..4 parked in {sw.Elapsed.TotalMilliseconds:F2} ms (warm window was 5000 ms).");
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = priorDop;
            PersistentParallelExecutor.WarmWindow = priorWarm;
        }
    }

    [SkippableFact]
    public void AFailedWorkerStart_RunsNoChunk_AndIsRetriedByTheNextDispatch()
    {
        Skip.If(PoolDisabled, "AIDOTNET_COOP_POOL=0: dispatches never reach the persistent workers.");
        int priorDop = CpuParallelSettings.MaxDegreeOfParallelism;
        try
        {
            CpuParallelSettings.MaxDegreeOfParallelism = 5;
            var pool = new PersistentParallelExecutor(4);
            int failures = 0;
            // Slot 2 fails to start once, as Thread.Start does when the OS refuses a thread.
            pool.TestBeforeWorkerStart = slot =>
            {
                if (slot == 2 && Interlocked.Exchange(ref failures, 1) == 0)
                    throw new OutOfMemoryException("simulated thread start failure");
            };

            // The failure surfaces before the dispatch is published: no chunk ran, so nothing still uses the caller's
            // buffers when Execute throws, and the slot that failed holds no unstarted thread.
            var hits = new int[16];
            Assert.Throws<OutOfMemoryException>(() => pool.Execute(16, c => Interlocked.Increment(ref hits[c])));
            Assert.All(hits, h => Assert.Equal(0, h));
            Assert.Null(pool.PublishedJob);
            Assert.Equal(2, pool.SpawnedWorkerCount);

            // The next dispatches start the slot again and complete; the thread-local variant waits on every worker
            // it wakes, so an unstarted thread left in the slot would hang it.
            pool.Execute(16, c => Interlocked.Increment(ref hits[c]));
            Assert.All(hits, h => Assert.Equal(1, h));
            Assert.Equal(4, pool.SpawnedWorkerCount);

            int total = 0;
            var done = new Thread(() => pool.Execute(16, 0, () => 0, (c, local) => { }, _ => Interlocked.Increment(ref total)))
                { IsBackground = true };
            done.Start();
            Assert.True(done.Join(TimeSpan.FromSeconds(30)), "the thread-local dispatch did not complete");
            Assert.Equal(1, failures);
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = priorDop;
        }
    }

    [Fact]
    public void DefaultWarmWindow_IsFiveMilliseconds()
    {
        Assert.Equal(5_000, PersistentParallelExecutor.DefaultWarmWindowMicros);
    }

    private static bool AllUnparked(PersistentParallelExecutor pool, int count)
    {
        for (int i = 0; i < count; i++)
            if (pool.IsParked(i)) return false;
        return true;
    }

    private static bool AllParked(PersistentParallelExecutor pool, int from, int to)
    {
        for (int i = from; i < to; i++)
            if (!pool.IsParked(i)) return false;
        return true;
    }

    private static bool WaitUntil(Func<bool> condition, int timeoutMs)
    {
        var sw = Stopwatch.StartNew();
        while (!condition())
        {
            if (sw.ElapsedMilliseconds > timeoutMs) return false;
            Thread.Sleep(1);
        }
        return true;
    }
}

// ResultBufferTrackerCollection (and the tracker tests it serializes) is net-core-only, as is the zero-allocation check.
#if NET5_0_OR_GREATER
[Collection(ResultBufferTrackerCollection.Name)]
public sealed class ResultBufferTrackerThrottleTests
{
    private readonly ITestOutputHelper _output;

    public ResultBufferTrackerThrottleTests(ITestOutputHelper output)
    {
        _output = output;
    }

    [Fact]
    public void OnGen2Collection_BelowCap_HitsLockFreeFastPathWithZeroAllocations()
    {
        long savedCap = ResultBufferTracker.FreeCapBytes;
        try
        {
            ResultBufferTracker.FreeCapBytes = long.MaxValue / 64;
            long trimsBefore = Interlocked.Read(ref ResultBufferTracker.Gen2Trims);
            long skipsBefore = Interlocked.Read(ref ResultBufferTracker.Gen2TrimFastSkips);

            // Warm up JIT
            Assert.True(ResultBufferTracker.OnGen2Collection());

            long startTicks = Stopwatch.GetTimestamp();
            long allocBefore = GC.GetAllocatedBytesForCurrentThread();
            const int iters = 100_000;
            for (int i = 0; i < iters; i++)
            {
                if (!ResultBufferTracker.OnGen2Collection())
                    Assert.Fail("Expected OnGen2Collection fast path to return true.");
            }
            long allocAfter = GC.GetAllocatedBytesForCurrentThread();
            long elapsedTicks = Stopwatch.GetTimestamp() - startTicks;

            long trimsDelta = Interlocked.Read(ref ResultBufferTracker.Gen2Trims) - trimsBefore;
            long skipsDelta = Interlocked.Read(ref ResultBufferTracker.Gen2TrimFastSkips) - skipsBefore;
            Assert.Equal(0, trimsDelta);
            Assert.True(skipsDelta >= iters);
            Assert.Equal(0, allocAfter - allocBefore);

            double elapsedMs = elapsedTicks * 1000.0 / Stopwatch.Frequency;
            _output.WriteLine($"{iters:N0} below-cap OnGen2Collection calls: {elapsedMs:F2} ms ({elapsedMs * 1_000_000.0 / iters:F1} ns/call), alloc=0 B, trims={trimsDelta}, fastSkips={skipsDelta}.");
        }
        finally
        {
            ResultBufferTracker.FreeCapBytes = savedCap;
        }
    }

    [Fact]
    public void OnGen2Collection_DeduplicatesSameGeneration_AcrossConcurrentCallers()
    {
        long savedCap = ResultBufferTracker.FreeCapBytes;
        try
        {
            ResultBufferTracker.FreeCapBytes = long.MaxValue / 64;
            int errors = 0;
            using var start = new ManualResetEventSlim(false);
            var threads = new Thread[8];
            for (int t = 0; t < threads.Length; t++)
            {
                threads[t] = new Thread(() =>
                {
                    start.Wait();
                    for (int i = 0; i < 10_000; i++)
                    {
                        try { _ = ResultBufferTracker.OnGen2Collection(); }
                        catch { Interlocked.Increment(ref errors); }
                    }
                })
                { IsBackground = true };
                threads[t].Start();
            }
            start.Set();
            for (int t = 0; t < threads.Length; t++) threads[t].Join();
            Assert.Equal(0, errors);
        }
        finally
        {
            ResultBufferTracker.FreeCapBytes = savedCap;
        }
    }

    [Fact]
    public void DeferredTrim_ThatDidNothing_ReArmsUntilOneSucceeds_AndStopsAfterTheRetryBound()
    {
        // An hour out, so the armed timer cannot fire (and clear what this test checks) while it runs.
        long savedRetry = Interlocked.Exchange(ref ResultBufferTracker.DeferredTrimRetryTicks, Stopwatch.Frequency * 3600);
        try
        {
            AssertDeferredTrimRetries();
        }
        finally
        {
            Interlocked.Exchange(ref ResultBufferTracker.DeferredTrimRetryTicks, savedRetry);
        }
    }

    private static void AssertDeferredTrimRetries()
    {
        // A failed attempt (busy lock, or a throw) arms the next one.
        Assert.False(ResultBufferTracker.OnDeferredTrim(() => false));
        Assert.True(ResultBufferTracker.DeferredTrimPending);
        Assert.False(ResultBufferTracker.OnDeferredTrim(() => throw new InvalidOperationException("contained")));
        Assert.True(ResultBufferTracker.DeferredTrimPending);

        // A successful attempt arms nothing.
        Assert.True(ResultBufferTracker.OnDeferredTrim(() => true));
        Assert.False(ResultBufferTracker.DeferredTrimPending);

        // Bounded: after MaxDeferredTrimRetries consecutive failures no retry is armed.
        for (int i = 1; i < ResultBufferTracker.MaxDeferredTrimRetries; i++)
        {
            Assert.False(ResultBufferTracker.OnDeferredTrim(() => false));
            Assert.True(ResultBufferTracker.DeferredTrimPending);
        }
        Assert.False(ResultBufferTracker.OnDeferredTrim(() => false));
        Assert.False(ResultBufferTracker.DeferredTrimPending);

        // The count restarts: the next failure is retried again.
        Assert.False(ResultBufferTracker.OnDeferredTrim(() => false));
        Assert.True(ResultBufferTracker.DeferredTrimPending);
        Assert.True(ResultBufferTracker.OnDeferredTrim(() => true));
    }
}
#endif
