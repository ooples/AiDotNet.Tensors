using System;
using System.Diagnostics;
using System.Threading;
using AiDotNet.Tensors.Helpers;
using Xunit;

namespace AiDotNet.Tensors.Tests.Helpers;

/// <summary>
/// #1248: in a plain dispatch each participant takes its own chunk set with one claim, and the calling thread, after a
/// short grace period, takes any set a woken worker has not started; the dispatch completes when every chunk has
/// finished, so a worker that never gets a core no longer holds it. That lets a worker wake late, after its dispatch
/// ended or into the next one; these pin that it still runs every chunk exactly once, never joins a dispatch twice,
/// never runs a thread-local dispatch's chunks as a slot that dispatch did not wake, and that a chunk's exception
/// still reaches the caller.
/// </summary>
[Collection("CompilationGlobalState")]
public sealed class PersistentExecutorClaimedChunksTests
{
    [Fact]
    public void AlternatingPlainAndThreadLocalDispatches_RunEveryChunkExactlyOnce()
    {
        int priorDop = CpuParallelSettings.MaxDegreeOfParallelism;
        try
        {
            CpuParallelSettings.MaxDegreeOfParallelism = Math.Max(2, Math.Min(16, Environment.ProcessorCount));
            var rng = new Random(1248);
            for (int it = 0; it < 3000; it++)
            {
                int chunks = rng.Next(2, 64);
                if (it % 3 == 2)
                {
                    // Thread-local: per-participant partial sums of the chunk indices.
                    long total = 0;
                    var hits = new int[chunks];
                    PersistentParallelExecutor.Instance.Execute(chunks, 0,
                        () => new long[1],
                        (c, acc) => { Interlocked.Increment(ref hits[c]); acc[0] += c; },
                        acc => Interlocked.Add(ref total, acc[0]));
                    Assert.Equal((long)chunks * (chunks - 1) / 2, total);
                    for (int c = 0; c < chunks; c++)
                        Assert.True(hits[c] == 1, $"thread-local dispatch {it}: chunk {c} ran {hits[c]} times");
                }
                else
                {
                    var hits = new int[chunks];
                    // Uneven chunk costs, so claiming order varies from dispatch to dispatch.
                    PersistentParallelExecutor.Instance.Execute(chunks, c =>
                    {
                        if ((c * 7 + it) % 5 == 0) Thread.SpinWait(400);
                        Interlocked.Increment(ref hits[c]);
                    });
                    for (int c = 0; c < chunks; c++)
                        Assert.True(hits[c] == 1, $"plain dispatch {it}: chunk {c} ran {hits[c]} times");
                }
            }
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = priorDop;
        }
    }

    [Fact]
    public void AWorkerThatDoesNotStart_DoesNotHoldTheDispatch()
    {
        // Worker slot 0 waits 200 ms after waking before it claims its set -- a worker the OS has not scheduled (in the
        // ONNX case, ONNX Runtime's spinning pool held the cores). With fixed sets the dispatch waited for it (~200 ms);
        // now the calling thread takes the untouched set after its 50 us grace period and the dispatch ends early.
        int priorDop = CpuParallelSettings.MaxDegreeOfParallelism;
        try
        {
            CpuParallelSettings.MaxDegreeOfParallelism = 4;
            PersistentParallelExecutor.TestWorkerStartDelay = slot => { if (slot == 0) Thread.Sleep(200); };
            var hits = new int[32];
            var sw = Stopwatch.StartNew();
            PersistentParallelExecutor.Instance.Execute(32, c => Interlocked.Increment(ref hits[c]));
            sw.Stop();
            Assert.All(hits, h => Assert.Equal(1, h));
            Assert.True(sw.ElapsedMilliseconds < 100, $"dispatch took {sw.ElapsedMilliseconds} ms (fixed sets: ~200 ms)");
        }
        finally
        {
            PersistentParallelExecutor.TestWorkerStartDelay = null;
            CpuParallelSettings.MaxDegreeOfParallelism = priorDop;
            // Let the delayed worker finish its sleep and find its set taken before other tests dispatch.
            Thread.Sleep(250);
        }
    }

    [SkippableFact]
    public void WarmWorkers_AWorkerDoneWithItsSetTakesALateWorkersChunk()
    {
        // The same with a warm team, whose dispatches give the late worker the caller's grace period: a worker held
        // back (another process on its core, an efficiency core) used to keep its chunk until the calling thread had
        // finished its own and taken it, so on a full-width team the caller ran every late worker's chunk in a row.
        // A worker done with its own set now takes it.
        Skip.If(Environment.GetEnvironmentVariable("AIDOTNET_COOP_POOL") == "0", "AIDOTNET_COOP_POOL=0: no persistent workers.");
        Skip.If(Math.Min(Environment.ProcessorCount, PersistentParallelExecutor.Instance.WorkerCount + 1) < 4, "Needs a team of three workers.");
        int priorDop = CpuParallelSettings.MaxDegreeOfParallelism;
        var priorWarm = PersistentParallelExecutor.WarmWindow;
        try
        {
            CpuParallelSettings.MaxDegreeOfParallelism = 4;
            PersistentParallelExecutor.WarmWindow = TimeSpan.FromSeconds(5);
            PersistentParallelExecutor.Instance.Execute(4, _ => Thread.SpinWait(20_000)); // the team runs, then spins
            PersistentParallelExecutor.TestWorkerStartDelay = slot => { if (slot == 0) Thread.Sleep(200); };
            int caller = Environment.CurrentManagedThreadId;
            var ranOn = new int[4];
            var hits = new int[4];
            PersistentParallelExecutor.Instance.Execute(4, c =>
            {
                if (c == 0) Thread.Sleep(100);
                ranOn[c] = Environment.CurrentManagedThreadId;
                Interlocked.Increment(ref hits[c]);
            });
            Skip.If(PersistentParallelExecutor.Instance.LastDispatchStoleEagerly, "The team had parked (a busy host): see the parked test.");
            Assert.All(hits, h => Assert.Equal(1, h));
            Assert.NotEqual(caller, ranOn[1]);
        }
        finally
        {
            PersistentParallelExecutor.TestWorkerStartDelay = null;
            PersistentParallelExecutor.WarmWindow = priorWarm;
            CpuParallelSettings.MaxDegreeOfParallelism = priorDop;
            // Let the delayed worker finish its sleep and find its set taken before other tests dispatch.
            Thread.Sleep(250);
        }
    }

    [Fact]
    public void ParkedWorkers_AWorkerDoneWithItsSetTakesALateWorkersChunk()
    {
        // Workers woken from a park (no warm window here) start only after an OS wake-up. Every participant done with
        // its own set then takes the sets nobody has started: worker slot 0 is held 200 ms, the calling thread's own
        // chunk takes 100 ms, and the late worker's chunk must run on another worker -- not wait for the caller to
        // finish its chunk and take it then, as when only the caller stole.
        int priorDop = CpuParallelSettings.MaxDegreeOfParallelism;
        var priorWarm = PersistentParallelExecutor.WarmWindow;
        try
        {
            CpuParallelSettings.MaxDegreeOfParallelism = 4;
            PersistentParallelExecutor.WarmWindow = TimeSpan.Zero;
            PersistentParallelExecutor.TestWorkerStartDelay = slot => { if (slot == 0) Thread.Sleep(200); };
            int caller = Environment.CurrentManagedThreadId;
            var ranOn = new int[4];
            var hits = new int[4];
            var sw = Stopwatch.StartNew();
            PersistentParallelExecutor.Instance.Execute(4, c =>
            {
                if (c == 0) Thread.Sleep(100);
                ranOn[c] = Environment.CurrentManagedThreadId;
                Interlocked.Increment(ref hits[c]);
            });
            sw.Stop();
            Assert.All(hits, h => Assert.Equal(1, h));
            Assert.NotEqual(caller, ranOn[1]);
            Assert.True(sw.ElapsedMilliseconds < 190, $"dispatch took {sw.ElapsedMilliseconds} ms (waiting for the late worker: ~200 ms)");
        }
        finally
        {
            PersistentParallelExecutor.TestWorkerStartDelay = null;
            PersistentParallelExecutor.WarmWindow = priorWarm;
            CpuParallelSettings.MaxDegreeOfParallelism = priorDop;
            // Let the delayed worker finish its sleep and find its set taken before other tests dispatch.
            Thread.Sleep(250);
        }
    }

    [Fact]
    public void ChunkException_ReachesTheCaller_AndTheNextDispatchIsClean()
    {
        int priorDop = CpuParallelSettings.MaxDegreeOfParallelism;
        try
        {
            CpuParallelSettings.MaxDegreeOfParallelism = Math.Max(2, Math.Min(8, Environment.ProcessorCount));
            for (int it = 0; it < 200; it++)
            {
                int bad = it % 16;
                var ex = Assert.Throws<InvalidOperationException>(() =>
                    PersistentParallelExecutor.Instance.Execute(16, c =>
                    {
                        if (c == bad) throw new InvalidOperationException("chunk " + c);
                    }));
                Assert.Equal("chunk " + bad, ex.Message);

                var hits = new int[16];
                PersistentParallelExecutor.Instance.Execute(16, c => Interlocked.Increment(ref hits[c]));
                Assert.All(hits, h => Assert.Equal(1, h));
            }
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = priorDop;
        }
    }
}
