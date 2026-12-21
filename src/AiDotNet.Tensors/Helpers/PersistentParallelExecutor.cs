using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Pre-spawned worker thread pool for near-zero dispatch overhead parallel execution.
/// Mimics libtorch's OpenMP pattern: threads idle between calls, wake instantly on signal.
/// Eliminates per-call ThreadPool queuing, CountdownEvent allocation, and closure overhead.
/// </summary>
internal sealed class PersistentParallelExecutor
{
    private static readonly Lazy<PersistentParallelExecutor> LazyInstance =
        new(() => new PersistentParallelExecutor(), LazyThreadSafetyMode.ExecutionAndPublication);

    internal static PersistentParallelExecutor Instance => LazyInstance.Value;

    /// <summary>
    /// The most threads one dispatch runs on: the pool's workers plus the calling thread. A split sized from
    /// <see cref="CpuParallelSettings.MaxDegreeOfParallelism"/> alone (128 on a 128-thread host) hands this pool
    /// several tasks per participant, and the slowest participant's extra task sets the dispatch's time.
    /// </summary>
    internal int MaxParticipants => _numWorkers + 1;

    // Per-worker MRES spin count before a parked worker truly blocks.
    //
    // History: #475 set this to 2047 (the MRES max) to keep the resident workers hot so
    // back-to-back small GEMMs in INFERENCE find them already spinning (no per-dispatch wake
    // latency). But under TRAINING on a many-core box the pool is woken by a near-continuous
    // stream of tiny forward/backward GEMM dispatches, and each of the ~32 workers re-arming
    // its MRES spins ~2047 iterations EVERY dispatch — profiled on an N-BEATS train (128
    // logical cores) as ~15 avg-cores of PURE SPIN (TotalProcessorTime/wall), i.e. ~12 cores
    // burned doing nothing while wall barely changed. Dropping the spin to a small bridge
    // value parks idle workers almost immediately: the SAME train fell from ~15 to ~3.8
    // avg-cores at unchanged wall (the beneficial ~4-way fan-out still happens; only the idle
    // spin is removed), freeing the rest of the box for concurrent work. 32 still bridges the
    // sub-µs gap between two GEMMs issued back-to-back in one op without holding a core for
    // tens of µs of idle spin. Env override: AIDOTNET_PPE_SPINCOUNT (0 = park immediately).
    // Clamped to ManualResetEventSlim's valid 0..2047 range — its ctor throws
    // ArgumentOutOfRangeException for spinCount > 2047 (the count is stored in an 11-bit
    // field, max (1 << 11) - 1). An unparseable OR out-of-range value falls back to the
    // default 32 so a bad env value can never fail executor init and take the whole pool down.
    private static readonly int _mresSpinCount = CpuParallelOptions.SpinCountOption.Consume("the CPU worker pool");

    private readonly int _numWorkers;
    private int _spawnedWorkers;

    /// <summary>Maximum worker thread slots in the pool (a dispatch's participants are at most this plus the caller).</summary>
    internal int WorkerCount => _numWorkers;

    /// <summary>Worker threads actually spawned so far (workers are created lazily up to the widest dispatch).</summary>
    internal int SpawnedWorkerCount => Volatile.Read(ref _spawnedWorkers);

    private readonly Thread?[] _workers;

    // Per-worker signaling: workers wait on these to receive work
    private readonly ManualResetEventSlim[] _workReady;

    // Per-worker: 1 while the worker is parked (blocked in its wait), 0 while it runs chunks or warm-spins.
    private readonly int[] _parked;

    // Per-dispatch work — ONE Job published via _job before any worker is woken. A worker reads _job once and
    // takes everything (body, chunk count, stride) from one sequence-checked view of it (Job.TryView), so it can
    // never observe a partially-updated or cross-dispatch-contaminated field set — the class of race that made the
    // earlier shared-mutable-field design fragile under load. Cleared to null after each dispatch, and the plain
    // Job's body dropped, so the body's captured references (e.g. the large im2col / GEMM arrays a thread-local
    // body closes over) are released for GC between dispatches.
    private volatile Job? _job;

    // The plain-mode Job, re-armed for every plain dispatch so a dispatch allocates nothing (see Job).
    private readonly Job _plainJob = new();

    // Plain-mode chunk cursors, one per participant on its own cache line (stride 8 longs = 64 bytes). Each holds
    // (dispatch Id << 32) | next index into that participant's strided set. Ids only increase, so a cursor stamped
    // with an older Id reads as index 0 of this dispatch: nobody re-initialises the cursors before a dispatch (writing
    // every participant's line on the calling thread cost the shortest ops ~0.6 us), a claim is one compare-exchange,
    // and a worker that wakes late holding a finished dispatch can never claim for a later one (its Id is smaller).
    // Reused across dispatches: no allocation per op.
    private const int CursorStride = 8;

    /// <summary>Tests only: runs on a worker after it wakes for a plain dispatch and before it claims its set, to stand
    /// in for a worker the OS has not scheduled yet.</summary>
    internal static Action<int>? TestWorkerStartDelay;

    /// <summary>Tests only: runs on a worker between reading the published Job and taking its view, to hold a worker
    /// with the reusable plain Job while the dispatcher re-arms it for later dispatches. The second argument is whether
    /// the worker read a published Job (false: the dispatch it woke for had already ended).</summary>
    internal static Action<int, bool>? TestWorkerViewDelay;

    /// <summary>Tests only: runs on a worker once it is done with the dispatch it woke for (joined, ran its part, or
    /// found nothing to do), so a test can wait for a held worker to finish instead of sleeping.</summary>
    internal static Action<int>? TestWorkerAttemptDone;

    /// <summary>Tests only: runs on the dispatching thread before it signals worker <c>slot</c>, after the dispatch is
    /// published; a test can block or be interrupted here as in a contended wake.</summary>
    internal static Action<int>? TestBeforeWake;

    /// <summary>Tests only: the Job published for the dispatch in flight, if any.</summary>
    internal object? PublishedJob => _job;

    /// <summary>Tests only: whether the latest plain dispatch let the caller steal unstarted chunks without a grace period.</summary>
    internal bool LastDispatchStoleEagerly => Volatile.Read(ref _lastStoleEagerly);
    private bool _lastStoleEagerly;

    /// <summary>Tests only: whether worker <paramref name="slot"/> is parked.</summary>
    internal bool IsParked(int slot) => Volatile.Read(ref _parked[slot]) != 0;
    private long[] _cursors = Array.Empty<long>();

    /// <summary>
    /// One dispatch. Either <see cref="Action"/> (plain mode) OR the
    /// <see cref="LocalInit"/>/<see cref="LocalBody"/>/<see cref="LocalFinally"/> trio (thread-local
    /// mode — each participant builds ONE TLocal, boxed to object, and reuses it across its strided
    /// chunks) is set. Chunks are distributed round-robin across participants by <see cref="Stride"/>
    /// (= active workers + 1): participant p runs p, p+Stride, … &lt; <see cref="NumChunks"/>.
    /// </summary>
    /// <remarks>
    /// <para>A thread-local Job is built for its dispatch and never changes. The plain-mode Job is one object per
    /// executor, re-armed by the dispatcher for every plain dispatch (no allocation per op). A worker can still hold it
    /// from an earlier dispatch when it is re-armed (it wakes late), so it never reads the fields directly: it takes a
    /// <see cref="JobView"/> with <see cref="TryView"/>, a sequence-checked copy (a seqlock: <see cref="_sequence"/>
    /// is odd while the dispatcher writes). A view is either one dispatch's complete field set or rejected, never a
    /// mix of two. A stale but consistent view is harmless: its chunks are claimed on cursors stamped with its own
    /// <see cref="Id"/>, which a finished dispatch has exhausted and a later dispatch has superseded.</para>
    /// <para>Re-arming happens only under the executor lock, after the previous plain dispatch finished (every chunk
    /// claimed and run, Pending zero). <see cref="Pending"/> is only decremented by a participant that claimed a
    /// chunk of the live dispatch, so a stale worker never touches the live count.</para>
    /// </remarks>
    private sealed class Job
    {
        public Action<int>? Action;
        public readonly Func<object?>? LocalInit;
        public readonly Action<int, object?>? LocalBody;
        public readonly Action<object?>? LocalFinally;
        public int NumChunks;
        public int Stride;
        /// <summary>Distinct per dispatch: a worker joins a dispatch at most once.</summary>
        public long Id;
        /// <summary>Plain mode: chunks not yet finished; the dispatch completes when this reaches zero.</summary>
        public int Pending;
        /// <summary>
        /// Plain mode: the workers this dispatch woke were parked, not spinning, so their chunks wait out an OS wake-up.
        /// The dispatcher then takes the unstarted chunks of the others as soon as its own set is done, without the
        /// steal grace. (A worker always does, see <see cref="JoinDispatch"/>.)
        /// </summary>
        public bool StealEagerly;

        // Even while the fields are stable, odd while the dispatcher re-arms or clears them.
        private int _sequence;

        private static long s_ids;

        // Dispatch ids are process-wide (cursors compare them across Jobs), so they come from one static counter.
        private static long NextId() => Interlocked.Increment(ref s_ids);

        public Job(Action<int>? action, Func<object?>? localInit, Action<int, object?>? localBody,
            Action<object?>? localFinally, int numChunks, int stride, bool stealEagerly = false)
        {
            Action = action;
            LocalInit = localInit;
            LocalBody = localBody;
            LocalFinally = localFinally;
            NumChunks = numChunks;
            Stride = stride;
            Id = NextId();
            Pending = numChunks;
            StealEagerly = stealEagerly;
        }

        /// <summary>A plain-mode Job to re-arm with <see cref="Arm"/>; idle (no action) until then.</summary>
        public Job() { }

        /// <summary>Dispatcher only, under the executor lock, before publishing: re-arm for the next plain dispatch.</summary>
        public void Arm(Action<int> action, int numChunks, int stride, bool stealEagerly)
        {
            BeginWrite();
            Action = action;
            NumChunks = numChunks;
            Stride = stride;
            Id = NextId();
            Pending = numChunks;
            StealEagerly = stealEagerly;
            EndWrite();
        }

        /// <summary>Dispatcher only, after the dispatch: drop the body so its captured references can be collected.</summary>
        public void Clear()
        {
            BeginWrite();
            Action = null;
            EndWrite();
        }

        // Interlocked: a full fence, so no field store moves ahead of the odd mark.
        private void BeginWrite() => Interlocked.Increment(ref _sequence);

        // Release: every field store is visible before the even mark.
        private void EndWrite() => Volatile.Write(ref _sequence, _sequence + 1);

        /// <summary>The dispatcher's own view (it is the only writer).</summary>
        public JobView View() => new(this, Action, LocalBody, NumChunks, Stride, Id, StealEagerly);

        /// <summary>
        /// A worker's view: false while the dispatcher is writing, or if it wrote while the fields were copied.
        /// </summary>
        public bool TryView(out JobView view)
        {
            int before = Volatile.Read(ref _sequence);
            if ((before & 1) != 0)
            {
                view = default;
                return false;
            }
            view = new JobView(this, Action, LocalBody, NumChunks, Stride, Id, StealEagerly);
            // Every field read completes before the sequence is read again.
            Interlocked.MemoryBarrier();
            return Volatile.Read(ref _sequence) == before;
        }
    }

    /// <summary>One consistent copy of a <see cref="Job"/>'s dispatch fields (see <see cref="Job.TryView"/>).</summary>
    private readonly struct JobView
    {
        public readonly Job Job;
        public readonly Action<int>? Action;
        public readonly Action<int, object?>? LocalBody;
        public readonly int NumChunks;
        public readonly int Stride;
        public readonly long Id;
        public readonly bool StealEagerly;

        public JobView(Job job, Action<int>? action, Action<int, object?>? localBody, int numChunks, int stride,
            long id, bool stealEagerly)
        {
            Job = job;
            Action = action;
            LocalBody = localBody;
            NumChunks = numChunks;
            Stride = stride;
            Id = id;
            StealEagerly = stealEagerly;
        }
    }

    // Completion tracking — workers decrement, dispatcher waits for zero
    private int _remaining;

    // Completion signal for the dispatcher
    private readonly ManualResetEventSlim _allDone = new(false);

    // How long the dispatching thread spins on _remaining before blocking on _allDone (Stopwatch ticks).
    // Blocking made every dispatch pay a kernel wait plus a wake-up handshake (ManualResetEventSlim.Wait's
    // Monitor slow path on the dispatcher, Set's lock + PulseAll on the last worker): on a CPU training step
    // that issues dozens of 10-100 us dispatches, ~20% of the dispatching thread went to that machinery. The
    // participants' chunks are equal-sized, so the woken workers usually finish within microseconds of the
    // dispatcher. The spin is bounded, so a slow straggler still gets a blocking wait. Env override
    // AIDOTNET_PPE_COMPLETION_SPIN_US (0 = block immediately, the old behaviour). Default 100 us.
    private static readonly long _completionSpinTicks = ComputeCompletionSpinTicks();

    private static long ComputeCompletionSpinTicks()
    {
        long micros = CpuParallelOptions.CompletionSpinMicrosecondsOption.Consume("the CPU worker pool");
        return (long)(micros * (System.Diagnostics.Stopwatch.Frequency / 1_000_000.0));
    }

    /// <summary>
    /// Waits until every woken worker has decremented <see cref="_remaining"/>: a bounded spin, then the event.
    /// </summary>
    /// <remarks>
    /// The event can carry a STALE set: when the spin sees the count reach zero it returns before the last
    /// worker's <c>_allDone.Set()</c>, which may then land after the next dispatch's <c>Reset()</c>. So the
    /// count, never the event, decides completion: after each wake the event is reset and the count re-read.
    /// The last worker sets the event only AFTER its decrement, so a non-zero count read after the reset
    /// guarantees that set is still to come -- no wake-up can be lost.
    /// </remarks>
    private void WaitForWorkers() => WaitForZero(ref _remaining);

    /// <summary>Waits until <paramref name="counter"/> is zero, by the protocol described on <see cref="WaitForWorkers"/>.</summary>
    private void WaitForZero(ref int counter)
    {
        long budget = _completionSpinTicks;
        if (budget > 0 && Volatile.Read(ref counter) != 0)
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            int spins = 0;
            while (Volatile.Read(ref counter) != 0)
            {
                System.Threading.Thread.SpinWait(16);
                if ((++spins & 0x3F) == 0 && System.Diagnostics.Stopwatch.GetTimestamp() - start >= budget)
                    break;
            }
        }
        // An interrupt (Thread.Interrupt) must not end the wait early: the counter belongs to a dispatch whose
        // chunks are still running elsewhere, and the plain Job is re-armed by the next dispatch -- a straggler's
        // late decrement would then land on that dispatch's count. Keep waiting, then report the interrupt.
        ThreadInterruptedException? interrupted = null;
        while (Volatile.Read(ref counter) != 0)
        {
            try
            {
                _allDone.Wait();
            }
            catch (ThreadInterruptedException ex)
            {
                interrupted ??= ex;
                continue;
            }
            _allDone.Reset();
        }
        if (interrupted is not null)
            System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(interrupted).Throw();
    }

    /// <summary>
    /// Wakes the first <paramref name="count"/> workers of a dispatch already published in <see cref="_job"/>. Set takes
    /// the event's monitor when a worker waits on it, and a contended monitor entry throws on
    /// <see cref="Thread.Interrupt"/>; leaving then would skip the drain while woken or warm workers run the
    /// dispatch's chunks, and their late completions would count against the next dispatch. So every worker is still
    /// woken, and the interrupt is returned for the caller to report once the dispatch has drained.
    /// </summary>
    private sealed class WorkerStartState
    {
        private readonly PersistentParallelExecutor _executor;
        private readonly int _slot;
        public WorkerStartState(PersistentParallelExecutor executor, int slot) { _executor = executor; _slot = slot; }
        public void Run() => _executor.WorkerLoop(_slot);
    }

    /// <summary>Tests only: runs on the dispatching thread just before worker <c>slot</c> of THIS executor is started,
    /// so a test can make the start fail as <see cref="Thread.Start()"/> does when the OS refuses a thread.</summary>
    internal Action<int>? TestBeforeWorkerStart;

    /// <summary>
    /// Starts the first <paramref name="count"/> worker threads. Called BEFORE a dispatch is published in
    /// <see cref="_job"/>: a start that throws (out of memory, the OS refusing a thread) then leaves with no worker
    /// running the dispatch's callback, so the caller's scratch buffers are not still in use when the exception
    /// reaches it, and there is nothing to drain.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void EnsureWorkersStarted(int count)
    {
        for (int i = 0; i < count; i++)
        {
            if (_workers[i] is null)
                StartWorkerSlow(i);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void StartWorkerSlow(int slot)
    {
        if (_workers[slot] is not null)
            return;
        var start = new WorkerStartState(this, slot);
        var thread = new Thread(start.Run)
        {
            IsBackground = true,
            Name = $"AiDotNet-Worker-{slot}"
        };
        try
        {
            TestBeforeWorkerStart?.Invoke(slot);
            DetachedContext.Start(thread);
        }
        catch
        {
            // Commit the slot only for a thread that is running: an unstarted thread left in the slot would make every
            // later dispatch skip starting it, and a thread-local dispatch would then wait forever for its completion.
            if ((thread.ThreadState & ThreadState.Unstarted) != 0)
                throw;
            CommitWorker(slot, thread);
            throw;
        }
        CommitWorker(slot, thread);
    }

    private void CommitWorker(int slot, Thread thread)
    {
        _workers[slot] = thread;
        Interlocked.Increment(ref _spawnedWorkers);
    }

    private ThreadInterruptedException? WakeWorkers(int count)
    {
        ThreadInterruptedException? interrupted = null;
        for (int i = 0; i < count; i++)
        {
            try
            {
                TestBeforeWake?.Invoke(i);
                _workReady[i].Set();
            }
            catch (ThreadInterruptedException ex)
            {
                interrupted ??= ex;
                i--; // this worker is not signalled yet: signal it again
            }
        }
        return interrupted;
    }

    // Serialize concurrent Execute calls
    private readonly object _executeLock = new();

    [MethodImpl(Hot)]
    private PersistentParallelExecutor()
        : this(Math.Max(1, Math.Min(Environment.ProcessorCount - 1, 32)))
    {
    }

    internal PersistentParallelExecutor(int maxWorkers)
    {
        // Reserve pool capacity to the machine width (cores-1, ceiling 32), NOT
        // CpuParallelSettings.WorkerPoolThreads, so a transient low MaxDoP on first dispatch
        // never permanently caps the pool. Worker OS threads are spawned LAZILY inside
        // EnsureWorkersStarted when a dispatch first needs each slot, so a process configured
        // with MaxDegreeOfParallelism = 8 never spawns or holds more than 7 worker threads
        // (and MaxDegreeOfParallelism = 1 spawns 0).
        _numWorkers = Math.Max(1, maxWorkers);
        _workers = new Thread?[_numWorkers];
        _workReady = new ManualResetEventSlim[_numWorkers];
        _parked = new int[_numWorkers];

        for (int i = 0; i < _numWorkers; i++)
        {
            _workReady[i] = new ManualResetEventSlim(false, spinCount: _mresSpinCount);
            _parked[i] = 1;
        }
    }

    // Captured worker exception (first one wins)
    private volatile Exception? _workerException;

    // Adaptive keep-warm window (Stopwatch ticks). After finishing an op, a worker
    // stays hot — cooperatively spinning for the next dispatch — for as long as the
    // pool has been dispatched-to within this window, then parks (blocks) so a
    // genuinely-idle pool burns no CPU.
    //
    // Why time-, not spin-count-based: the MRES spinCount and the old fixed SpinWait
    // budget (#475 lowered it to 32 to stop ~12 idle cores burning during training)
    // are far too short to bridge the inter-op gaps in a forward pass
    // (LayerNorm→MHA→FFN→…), so a parked worker paid the full OS wakeup latency on
    // EVERY op — profiled as the dominant small-op cost (a transformer LayerNorm
    // measured 192 µs parked vs ~65 µs of actual work), and the head-to-head bench
    // showed a ~70 µs wakeup floor on cold medium-work dispatches. A window keyed on
    // *dispatch recency* keeps workers hot across a hot loop (training / a forward
    // pass issue dispatches every few µs, so the window never lapses → near-free
    // dispatch) yet lets them park the moment the loop ends.
    //
    // Why this no longer re-introduces the #475 idle burn / oversubscription: the
    // spin is COOPERATIVE — it yields the core (Thread.Yield) on a fixed cadence, so
    // a spinning worker releases its core to the dispatcher / other runnable work
    // instead of monopolizing it. A fixed busy-SpinWait budget (the naive keep-warm)
    // instead blew up 7× at high worker counts because ~31 workers all held cores and
    // starved the dispatcher; the periodic yield removes that (verified: 64-chunk/32-
    // worker dispatch stays ~equal to Parallel.For instead of the 1.8× regression the
    // busy-spin showed). Env override AIDOTNET_PPE_WARMWINDOW_US sets the window in
    // microseconds; 0 disables (park immediately). Settable at run time through
    // CpuParallelSettings.WorkerSpinTime.
    //
    // Default 200 ms, OpenMP's block time (KMP_BLOCKTIME), which is how libtorch stays fast on calls a
    // few milliseconds apart. Measured in a process of its own (no other spinning runtime): a 1M-element
    // subtract 1-5 ms after the previous op took 125-147 µs with the old 200 µs window and 12-15 µs
    // with 200 ms; a [32768, 64] LayerNorm 189-389 µs against 68-100 µs. (An earlier A/B ran inside a
    // process that also hosted libtorch, whose own 64 spinning OpenMP threads competed with ours and
    // made the long window look worse.) Workers yield their core periodically while spinning.
    // Default 5 ms: still bridges 1-5 ms inter-op gaps without OS wake latency while cutting
    // idle busy-spin burn by 40x vs the previous 200 ms window when a host mixes tensor ops with
    // I/O or concurrent processes. Settable via CpuParallelSettings.WorkerSpinTime or
    // AIDOTNET_PPE_WARMWINDOW_US.
    internal const long DefaultWarmWindowMicros = 5_000;

    private static long _warmWindowTicks = ComputeWarmWindowTicks();

    private static long ComputeWarmWindowTicks()
    {
        long micros = CpuParallelOptions.WarmWindowMicrosecondsOption.Consume("the CPU worker pool") ?? DefaultWarmWindowMicros;
        return ToStopwatchTicks(micros * (TimeSpan.TicksPerMillisecond / 1000));
    }

    // Exact TimeSpan-tick -> Stopwatch-tick conversion. A positive duration rounds UP, so a small window never
    // becomes 0, which would park workers immediately instead of spinning; the multiply runs in decimal, so it
    // neither overflows nor loses the low digits a double would.
    private static long ToStopwatchTicks(long timeSpanTicks)
    {
        if (timeSpanTicks <= 0) return 0;
        decimal ticks = Math.Ceiling((decimal)timeSpanTicks * System.Diagnostics.Stopwatch.Frequency / TimeSpan.TicksPerSecond);
        return ticks >= long.MaxValue ? long.MaxValue : (long)ticks;
    }

    private static TimeSpan FromStopwatchTicks(long stopwatchTicks)
    {
        decimal ticks = (decimal)stopwatchTicks * TimeSpan.TicksPerSecond / System.Diagnostics.Stopwatch.Frequency;
        return TimeSpan.FromTicks(ticks >= long.MaxValue ? long.MaxValue : (long)Math.Ceiling(ticks));
    }

    /// <summary>
    /// How long a worker keeps spinning for the next dispatch before it parks. Zero parks immediately.
    /// </summary>
    internal static TimeSpan WarmWindow
    {
        get => FromStopwatchTicks(System.Threading.Volatile.Read(ref _warmWindowTicks));
        set
        {
            if (value < TimeSpan.Zero) throw new ArgumentOutOfRangeException(nameof(value), "Spin time cannot be negative.");
            System.Threading.Volatile.Write(ref _warmWindowTicks, ToStopwatchTicks(value.Ticks));
        }
    }

    // Timestamp (Stopwatch ticks) of the most recent dispatch. Workers read this to
    // decide whether to keep warm-spinning or park. Written on every Execute.
    private long _lastDispatchTicks;

    // Worker count of the most recent dispatch. Warm-spinning only pays off when the
    // dispatch leaves SPARE cores: a worker that busy-spins on a core the dispatcher
    // (or another about-to-run worker) needs just steals it, so a dispatch that
    // already saturates the machine (workersNeeded ≈ _numWorkers) must PARK its
    // workers instead — spinning there caused the 7× oversubscription blow-up in the
    // 64-chunk/32-core bench. Workers read this (from the previous, same-shape dispatch
    // in a hot loop) to gate the warm-spin; it self-corrects within one op on a shape
    // change. Written on every Execute.
    private int _lastWorkersNeeded;

    private static readonly int s_hardwareThreads = Environment.ProcessorCount;

    // Whether a team that fills the machine exactly (the caller plus every worker, one per hardware thread) still keeps
    // its workers warm between dispatches. Every participant is then this pool's own thread on its own hardware thread,
    // so a spinning worker takes no core from the dispatcher; parking instead put an OS wake-up (tens of microseconds,
    // more in a VM) on every parallel region. On the 4-vCPU CI runner, where the default team is the whole machine, a
    // 1x1 convolution took 0.30-0.46 ms at 4 threads against 0.18 ms at 3 (whose team left a thread free and so stayed
    // warm). The spin keeps its periodic yield for other runnable threads. AIDOTNET_PPE_WARM_FULL_WIDTH=0 restores parking.
    private static bool s_warmAtFullWidth => CpuParallelOptions.WarmAtFullWidth;

    // How long a warm-spinning worker that the latest dispatches no longer wake keeps spinning before it parks (20 ms).
    private static readonly long s_leftOutTicks = System.Diagnostics.Stopwatch.Frequency / 50;

    // Whether a dispatch team of lastWorkers workers plus the dispatching thread may warm-spin (see s_warmAtFullWidth).
    private static bool TeamLeavesWarmRoom(int lastWorkers)
        => s_warmAtFullWidth ? lastWorkers + 1 <= s_hardwareThreads : lastWorkers + 1 < s_hardwareThreads;

#if NET5_0_OR_GREATER
    private static readonly Lazy<(ushort Group, byte Number)[]> s_workerCores =
        new(AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.UsableCores);


    private static readonly Lazy<AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.Domain[]> s_physicalCores =
        new(AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.DetectPhysicalCores);

    // Every processor of the first worker's group that its physical cores cover: the affinity that undoes a core bind
    // when the mode later turns binding off on a host where the #653 core pinning is not eligible.
    private static readonly Lazy<AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.Domain?> s_groupDomain = new(() =>
    {
        var cores = s_workerCores.Value;
        if (cores.Length == 0) return null;
        ulong mask = 0;
        foreach (var c in s_physicalCores.Value)
            if (c.Group == cores[0].Group) mask |= c.Mask;
        return mask == 0 ? null
            : new AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.Domain(mask, cores[0].Group, System.Numerics.BitOperations.PopCount(mask));
    });

    private static bool CoreBindingAvailable => s_workerCores.Value.Length >= 2;

    [ThreadStatic] private static bool t_dispatcherHinted;

    /// <summary>
    /// Gives a dispatching thread core 0 of the worker list as its ideal processor (a hint, not an affinity), once per
    /// thread, while workers are bound: it runs a chunk of every dispatch and the bound workers hold the other cores,
    /// so left to chance it shared one of theirs and finished last.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void HintDispatcherCore()
    {
        if (t_dispatcherHinted) return;
        t_dispatcherHinted = true;
        if (CpuParallelSettings.WorkerPinning == WorkerPinning.Never || !CoreBindingAvailable) return;
        var (group, number) = s_workerCores.Value[0];
        AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.TrySetCurrentThreadIdealProcessor(group, number);
    }

    /// <summary>
    /// Keeps a worker on its own physical core, so the chunk it is handed every dispatch stays in that core's caches.
    /// A .NET GC suspends every managed thread, and on resume Windows placed most workers on whichever cores were
    /// idle: on a 16-CCX Threadripper 3990X, 23 of 31 chunks of a 1M-element sqrt ran on a different CPU after each GC
    /// and pulled every line they wrote out of another CCX first, ~160 µs instead of ~11 µs (libtorch's OpenMP threads
    /// are native and never suspended by the GC). Each worker gets one physical core of the process's group as its
    /// ideal processor and an affinity to that core's hardware threads; the dispatching thread gets core 0 as a hint.
    /// Measured on that host: the sqrt right after a GC 16-20 µs bound against 169-182 µs unbound, and a 512^3 GEMM
    /// steady at ~145 µs across processes instead of 150-210 µs. Windows only; elsewhere this does nothing.
    /// Applied by <see cref="ApplyPinning"/> unless the mode is <see cref="WorkerPinning.Never"/>.
    /// </summary>
    [MethodImpl(Hot)]
    private static void BindWorkerToCore(int slot)
    {
        var cores = s_workerCores.Value;
        if (cores.Length < 2) return;
        // Core 0 of the list is the dispatching thread's (see HintDispatcherCore); workers take cores 1..n-1 and wrap
        // within them, never onto core 0. With 32 cores for 32 workers (a process limited to one group of a 128-thread
        // host) the last worker used to wrap onto core 0 and share it with the dispatcher, which runs a chunk of every
        // dispatch, and that chunk set the time: a 512^3 GEMM measured ~305 µs bound against ~203 µs unbound.
        var (group, number) = cores[1 + slot % (cores.Length - 1)];
        AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.TrySetCurrentThreadIdealProcessor(group, number);

        // Bind to that physical core: both of its hardware threads, no other worker's. A whole-L3-domain affinity let
        // the scheduler stack two FMA-bound workers on one core's SMT pair while another core of the domain idled:
        // under BenchmarkDotNet a 512^3 GEMM took 336 µs bound to the domain against 139 µs bound to the core
        // (256^3: 47 -> 27 µs; a 1M double exp: 81 -> 56 µs), with the GC-migration fix kept.
        ulong bit = 1UL << number;
        foreach (var c in s_physicalCores.Value)
        {
            if (c.Group == group && (c.Mask & bit) != 0)
            {
                AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.TryPinCurrentThread(c);
                return;
            }
        }
    }
#endif

    /// <summary>
    /// Runs one participant's strided chunk set: chunks <paramref name="firstChunk"/>,
    /// firstChunk+Stride, … &lt; <c>job.NumChunks</c>. In normal mode calls <c>job.Action</c> per chunk;
    /// in thread-local mode (<c>job.LocalBody</c> set) creates ONE TLocal via <c>job.LocalInit</c> for
    /// the whole run and disposes it once via <c>job.LocalFinally</c>. Returns the first exception
    /// thrown by any chunk (or localInit/localFinally), matching Parallel.For's "finish the rest,
    /// re-throw first" semantics. Shared by the main thread and every worker (each passed the SAME
    /// immutable <paramref name="job"/>) so both paths behave identically.
    /// </summary>
    /// <summary>
    /// Plain mode: runs <paramref name="owner"/>'s strided set (owner, owner+stride, ...), claiming each chunk on that
    /// owner's cursor, then subtracts the chunks it ran from the pending total once. Every participant runs its own set,
    /// as with fixed assignment, so a repeated op keeps each chunk on the same core and its data in that core's cache
    /// (1M-element elementwise ops run from L2; claiming from one shared counter scattered chunks across cores and made
    /// them ~10x slower). The caller steals through the same cursors, so even a worker stalled part-way through its set
    /// gives up the chunks it has not started.
    /// </summary>
    [MethodImpl(Hot)]
    private Exception? RunSet(in JobView job, int owner, bool publish)
    {
        Exception? first = null;
        var action = job.Action;
        if (action is null)
            return null; // a cleared Job: its dispatch is over
        int numChunks = job.NumChunks, stride = job.Stride;
        uint id = (uint)job.Id;
        long[] cursors = _cursors;
        int count = owner < stride ? (numChunks - owner + stride - 1) / stride : 0;
        int done = 0;
        while (TryClaim(cursors, owner, id, count, out int i))
        {
            try { action(owner + i * stride); }
            catch (Exception ex)
            {
                first ??= ex;
                if (publish)
                    Interlocked.CompareExchange(ref _workerException, ex, null);
            }
            done++;
        }
        // One update of the shared count per participant, not per chunk.
        // Claims succeed only for the live dispatch (cursors carry its Id), so this is the live count.
        if (done > 0 && Interlocked.Add(ref job.Job.Pending, -done) == 0)
            _allDone.Set();
        return first;
    }

    // How long the dispatching thread waits, after its own chunks, for the woken workers before it takes the chunks
    // they have not started (Stopwatch ticks). A normal dispatch finishes well inside this, so nothing is stolen and
    // nothing scans the other cursors; a worker that does not get a core (another runtime's spinning threads, a busy
    // CI host) costs this delay instead of holding the dispatch until the OS runs it: an ONNX MatMul chain run right
    // after ONNX Runtime (whose pool keeps spinning after Run) took 21.8 ms on its first call against ~40 us steady
    // (#1248). Env override AIDOTNET_PPE_STEAL_AFTER_US; default 50 us.
    private static readonly long _stealAfterTicks = ComputeStealAfterTicks();

    private static long ComputeStealAfterTicks()
    {
        long micros = CpuParallelOptions.StealAfterMicrosecondsOption.Consume("the CPU worker pool");
        return (long)(micros * (System.Diagnostics.Stopwatch.Frequency / 1_000_000.0));
    }

    /// <summary>
    /// Dispatcher side of a plain dispatch, after its own set: wait up to <see cref="_stealAfterTicks"/> for the rest,
    /// then run every chunk still unstarted (each owner's cursor, compare-exchanged like the owner does, so each chunk
    /// still runs once), then wait for the chunks still running elsewhere.
    /// </summary>
    /// <summary>
    /// A participant done with its own set runs every other participant's unstarted chunks, starting with the next
    /// owner so concurrent stealers spread out. Each chunk is still claimed on its owner's cursor, so it runs once.
    /// </summary>
    [MethodImpl(Hot)]
    private void StealUnstarted(in JobView job, int self)
    {
        int stride = job.Stride;
        // Pending may already belong to a later dispatch; that only costs claims that fail on this view's Id.
        for (int k = 1; k < stride && Volatile.Read(ref job.Job.Pending) != 0; k++)
            _ = RunSet(job, (self + k) % stride, publish: true);
    }

    [MethodImpl(Hot)]
    private Exception? FinishPlainDispatch(Job live)
    {
        var job = live.View();
        if (job.StealEagerly)
        {
            // Parked workers: no grace -- the dispatcher takes unstarted chunks right after its own set.
            Exception? eager = null;
            for (int owner = 1; owner < job.Stride && Volatile.Read(ref live.Pending) != 0; owner++)
            {
                var ex = RunSet(in job, owner, publish: false);
                eager ??= ex;
            }
            WaitForZero(ref live.Pending);
            return eager;
        }
        if (Volatile.Read(ref live.Pending) != 0)
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            int spins = 0;
            while (Volatile.Read(ref live.Pending) != 0)
            {
                System.Threading.Thread.SpinWait(16);
                if ((++spins & 0x3F) == 0 && System.Diagnostics.Stopwatch.GetTimestamp() - start >= _stealAfterTicks)
                    break;
            }
        }
        Exception? first = null;
        if (Volatile.Read(ref live.Pending) != 0)
        {
            for (int owner = 1; owner < job.Stride; owner++)
            {
                var ex = RunSet(in job, owner, publish: false);
                first ??= ex;
            }
        }
        WaitForZero(ref live.Pending);
        return first;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryClaim(long[] cursors, int owner, uint id, int count, out int index)
    {
        ref long slot = ref cursors[owner * CursorStride];
        while (true)
        {
            long cur = Volatile.Read(ref slot);
            uint curId = (uint)((ulong)cur >> 32);
            if (curId > id)
            {
                index = 0;
                return false; // a later dispatch owns this cursor: this caller is a late worker
            }
            int idx = curId == id ? (int)(uint)cur : 0;
            if (idx >= count)
            {
                index = 0;
                return false;
            }
            long next = (long)(((ulong)id << 32) | (uint)(idx + 1));
            if (Interlocked.CompareExchange(ref slot, next, cur) == cur)
            {
                index = idx;
                return true;
            }
        }
    }

    [MethodImpl(Hot)]
    private static Exception? RunParticipantChunks(Job job, int firstChunk)
    {
        Exception? first = null;
        int numChunks = job.NumChunks, stride = job.Stride;
        var localBody = job.LocalBody;
        if (localBody is null)
        {
            var action = job.Action!;
            for (int c = firstChunk; c < numChunks; c += stride)
            {
                try { action(c); }
                catch (Exception ex) { first ??= ex; }
            }
            return first;
        }

        // Thread-local mode: one TLocal for this participant's whole strided run.
        object? tlocal = null;
        bool inited = false;
        try
        {
            tlocal = job.LocalInit!();
            inited = true;
            for (int c = firstChunk; c < numChunks; c += stride)
            {
                try { localBody(c, tlocal); }
                catch (Exception ex) { first ??= ex; }
            }
        }
        catch (Exception ex) { first ??= ex; }   // localInit threw
        finally
        {
            if (inited)
            {
                try { job.LocalFinally!(tlocal); }
                catch (Exception ex) { first ??= ex; }
            }
        }
        return first;
    }

#if NET5_0_OR_GREATER
    // Worker pinning (see WorkerPinning). Resolved once: the physical cores, whether this process may
    // use all of them, and the process-wide mask that "unpinned" restores.
    private static readonly AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.Domain[] s_pinCores;
    private static readonly AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.Domain s_unpinnedDomain;
    private static readonly bool s_pinEligible;

    // 0 = never applied, 1 = pinned, 2 = unpinned. Per worker thread, so a wake only touches the
    // affinity when the desired state changed.
    [ThreadStatic] private static int t_pinState;

    static PersistentParallelExecutor()
    {
        s_pinCores = Array.Empty<AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.Domain>();
        s_unpinnedDomain = default;
        s_pinEligible = false;
        if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows) || Environment.ProcessorCount > 64) return;
        // Environment.ProcessorCount honours the process affinity: a process restricted to one 64-processor group
        // of a 128-thread host (BenchmarkDotNet does this) reports 64 and passes the full-mask check below, while
        // the physical-core list spans both groups. Pinning there measured 390 µs for a 512^3 GEMM against 203 µs
        // unpinned. Any process that does not see every processor of the machine counts as restricted.
        if (AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.MachineLogicalProcessorCount() is int machine
            && machine > Environment.ProcessorCount) return;
        try
        {
            ulong processMask = (ulong)(long)System.Diagnostics.Process.GetCurrentProcess().ProcessorAffinity;
            ulong allProcessors = Environment.ProcessorCount == 64 ? ulong.MaxValue : (1UL << Environment.ProcessorCount) - 1;
            var cores = AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.DetectPhysicalCores();
            // A restricted affinity (a container, or a user who pinned the process) is respected: no pinning.
            if (cores.Length > 1 && (processMask & allProcessors) == allProcessors)
            {
                s_pinCores = cores;
                s_unpinnedDomain = new AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.Domain(
                    processMask, 0, System.Numerics.BitOperations.PopCount(processMask));
                s_pinEligible = true;
            }
        }
        catch (Exception ex) when (ex is System.ComponentModel.Win32Exception || ex is InvalidOperationException || ex is PlatformNotSupportedException)
        {
            // Pinning is an optimization; without the topology the pool runs unpinned, as before.
            System.Diagnostics.Trace.TraceWarning($"AiDotNet worker pinning disabled: {ex.GetType().Name}: {ex.Message}");
        }
    }

    // Worker placement, re-evaluated on every wake (CpuParallelSettings.WorkerPinning can change between ops):
    //   Never                                   -> unbound
    //   #653 core pinning eligible and (Always, or Auto with MaxDegreeOfParallelism <= physical cores)
    //                                           -> pinned to a physical core, #653's mapping
    //   otherwise, with physical cores detected -> bound to a physical core (BindWorkerToCore), core 0 left to the
    //                                              dispatching thread
    //   otherwise                               -> unbound
    // #653's pinning is only eligible up to 64 logical processors with an unrestricted affinity; above that, and above
    // the core count in Auto, BindWorkerToCore keeps a worker's chunk in its core's caches across GC suspensions.
    private static void ApplyPinning(int slot)
    {
        var mode = CpuParallelSettings.WorkerPinning;
        int desired;   // 1 = #653 core pin, 2 = unbound, 3 = core bind
        if (mode == WorkerPinning.Never) desired = 2;
        else if (s_pinEligible && (mode == WorkerPinning.Always || CpuParallelSettings.MaxDegreeOfParallelism <= s_pinCores.Length)) desired = 1;
        else if (CoreBindingAvailable) desired = 3;
        else desired = 2;
        if (t_pinState == desired) return;
        int previous = t_pinState;
        t_pinState = desired;
        if (desired == 1)
        {
            // Slot i takes core i + 1: the calling thread, which runs participant 0, is left core 0's share.
            AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.TryPinCurrentThread(s_pinCores[(slot + 1) % s_pinCores.Length]);
        }
        else if (desired == 3)
        {
            BindWorkerToCore(slot);
        }
        else if (s_pinEligible)
        {
            AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.TryPinCurrentThread(s_unpinnedDomain);
        }
        else if (previous != 0 && s_groupDomain.Value is { } group)
        {
            AiDotNet.Tensors.Engines.BlasManaged.CpuTopology.TryPinCurrentThread(group);
        }
    }
#endif
    [MethodImpl(Hot)]
    private void WorkerLoop(int slot)
    {
        long lastJobId = 0;
        while (true)
        {
            // Adaptive cooperative warm-spin: stay hot while the pool is actively
            // being dispatched to (recency window), but yield the core periodically so
            // we never oversubscribe the dispatcher, and give up to a blocking park
            // once the pool goes idle past the window.
            long warm = System.Threading.Volatile.Read(ref _warmWindowTicks);
            // Only warm-spin when the last dispatch left spare cores (workersNeeded <
            // _numWorkers). When a dispatch saturates the machine, spinning steals the
            // core the dispatcher needs → oversubscription; park instead so the wakeup
            // overlaps the (already large, since saturating dispatches are big-work) op.
            // "Saturating" is judged against the MACHINE, not the pool: the team (workers + the
            // dispatching thread) must leave a hardware thread free. Comparing against _numWorkers made
            // every dispatch of 33+ chunks park on hosts wider than the 32-worker pool, so the next
            // dispatch re-woke all 32 parked workers: ~100 µs per dispatch instead of ~14 µs on a
            // 128-thread host. On machines with no spare thread the behaviour is unchanged.
            // Only a slot the last dispatch actually used keeps warm: dispatches of a hot loop wake the same
            // first slots, and a slot outside them would spin for a wake-up that is not coming.
            int lastWorkers = System.Threading.Volatile.Read(ref _lastWorkersNeeded);
            int allowedWorkers = Math.Max(0, CpuParallelSettings.MaxDegreeOfParallelism - 1);
            if (warm > 0 && slot < lastWorkers && slot < allowedWorkers && TeamLeavesWarmRoom(lastWorkers) && !_workReady[slot].IsSet)
            {
                int spins = 0;
                // When this slot was first seen left out of the team (0 = it is in the team). The grace period runs
                // from here, not from the last wake-up: a slot woken long ago would otherwise park on its first
                // left-out check, which is the premature parking the grace period exists to prevent.
                long leftOutSinceTicks = 0;
                while (!_workReady[slot].IsSet)
                {
                    // Tight, responsive spin on EVERY iteration so an imminent dispatch is
                    // caught in ~tens of ns (checking IsSet each pass). Yielding on every
                    // pass — the naive "cooperative" version — deschedules a hot worker out
                    // from under the very dispatch it is waiting for, which measured SLOWER
                    // than parking on realistic inter-op-gap loops (118 µs vs 80 µs/op).
                    System.Threading.Thread.SpinWait(32);
                    if ((++spins & 0x1FF) == 0)
                    {
                        // Only every ~512 passes (~tens of µs): a single cooperative yield as
                        // a pressure-relief valve for the pathological all-workers-spinning-on-
                        // a-saturated-machine case (this is what kept the busy-spin from the
                        // 7× oversubscription blow-up), plus the idle-window check that parks
                        // the worker once the pool goes quiet. Infrequent enough that it never
                        // costs a hot worker its responsiveness.
                        System.Threading.Thread.Yield();
                        if (System.Diagnostics.Stopwatch.GetTimestamp() - System.Threading.Volatile.Read(ref _lastDispatchTicks) >= warm)
                            break;
                        if (slot >= Math.Max(0, CpuParallelSettings.MaxDegreeOfParallelism - 1))
                            break;
                        // A stream of smaller dispatches keeps the pool recent but no longer wakes this slot (or no
                        // longer leaves the team room to spin): once that has lasted s_leftOutTicks, park rather than
                        // compete with the active team. A shorter lapse stays warm: ops interleave narrow and wide
                        // dispatches, and parking on the first narrow one put a wake-up on the next wide one.
                        int teamNow = System.Threading.Volatile.Read(ref _lastWorkersNeeded);
                        if (slot >= teamNow || !TeamLeavesWarmRoom(teamNow))
                        {
                            long now = System.Diagnostics.Stopwatch.GetTimestamp();
                            if (leftOutSinceTicks == 0) leftOutSinceTicks = now;
                            else if (now - leftOutSinceTicks >= s_leftOutTicks) break;
                        }
                        else
                        {
                            leftOutSinceTicks = 0;
                        }
                    }
                }
            }
            // Wait for work signal (returns immediately if the warm-spin already saw it).
            if (!_workReady[slot].IsSet)
            {
                System.Threading.Volatile.Write(ref _parked[slot], 1);
                _workReady[slot].Wait();
            }
            System.Threading.Volatile.Write(ref _parked[slot], 0);
            _workReady[slot].Reset();
#if NET5_0_OR_GREATER
            ApplyPinning(slot);
#endif

            // Execute all assigned chunks for this worker slot.
            // Chunks are assigned round-robin across all participants (workers + main thread).
            // Total participants = _numWorkers + 1 (main). Worker slot N gets chunks (slot+1), (slot+1+stride), etc.
            // Set reentrancy guard on worker thread so nested Execute() from
            // callbacks falls back to sequential instead of deadlocking on _executeLock.
            _isExecuting = true;
            // Read the whole dispatch once: _job was published (volatile) BEFORE this worker's _workReady was
            // Set, and the sequence-checked view below is one dispatch's complete field set or nothing — no
            // half-updated body/stride/chunk-count from a concurrent or prior dispatch.
            var published = _job;
            TestWorkerViewDelay?.Invoke(slot, published is not null);
            // A plain dispatch can complete without a woken worker (others claimed its chunks), so a worker can
            // wake late: after its dispatch ended (job null), into the next dispatch, or twice into the same one.
            // It joins each dispatch at most once, and a thread-local one only as a slot that dispatch woke.
            if (published is null || !JoinDispatch(published, slot, ref lastJobId))
            {
                TestWorkerAttemptDone?.Invoke(slot);
                continue;
            }

            // Thread-local mode: this worker's strided chunk set. Capture the first exception, re-thrown on the
            // caller thread. A thread-local Job is never re-armed, so its fields are read directly.
            var workerEx = RunParticipantChunks(published, slot + 1);
            if (workerEx is not null)
                Interlocked.CompareExchange(ref _workerException, workerEx, null);

            // Signal completion
            if (Interlocked.Decrement(ref _remaining) == 0)
            {
                _allDone.Set();
            }
            TestWorkerAttemptDone?.Invoke(slot);
        }
    }

    /// <summary>
    /// A woken worker's part of the published dispatch. Plain mode runs here, on a view that lives only in this frame
    /// (a struct view held in the worker loop's frame kept the last body, and everything it captured, reachable
    /// while the worker waited). Returns true only for a thread-local dispatch this slot must run and then report.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining | Hot)]
    private bool JoinDispatch(Job published, int slot, ref long lastJobId)
    {
        // The plain Job is re-armed per dispatch, so a late worker may catch it mid-write or cleared: the view is
        // rejected or empty, which is the same as finding no dispatch.
        if (!published.TryView(out var job) || job.Id == lastJobId)
            return false;
        if (job.LocalBody is null)
        {
            if (job.Action is null)
                return false;
            lastJobId = job.Id;
            // Only a slot inside this dispatch's team joins it. A worker woken for an earlier, wider dispatch and held
            // before its view can read the re-armed Job of a narrower one; running or stealing its chunks would put
            // more threads on it than its cap allows.
            if (slot >= job.Stride - 1)
                return false;
            // Plain mode: its own set (none if this dispatch did not wake it). A chunk's exception is published
            // before the chunk counts as finished.
            TestWorkerStartDelay?.Invoke(slot);
            _ = RunSet(in job, slot + 1, publish: true);
            // Then the unstarted chunks of the others, warm team or not. A worker held back by the OS (another process
            // on its core, an efficiency core, a late wake-up) otherwise kept its chunks until the dispatcher's grace ran
            // out, and the dispatcher then ran them all alone: on a 28-thread hybrid laptop a full-width dispatch of 28
            // empty chunks took ~100 us (5 us with this), and a [4096, 4096] row sum ran seven of its 28 chunks in a
            // row on the dispatching thread (1.16 ms; 0.49 ms with this and finer chunks). A chunk still runs once:
            // stealing claims on the owner's cursor, as the owner does, so a busy owner loses only chunks it has not started.
            StealUnstarted(in job, slot + 1);
            return false;
        }
        lastJobId = job.Id;
        return slot < job.Stride - 1;
    }

    /// <summary>
    /// Execute an action in parallel with near-zero dispatch overhead.
    /// The main thread executes chunk 0, worker threads execute chunks 1..numChunks-1.
    /// </summary>
    [ThreadStatic]
    private static bool _isExecuting;

    /// <summary>
    /// Default serial-fallback grain size — total elementwise work
    /// below this threshold runs inline on the calling thread (no
    /// worker dispatch). 32K elements matches PyTorch's
    /// <c>at::internal::GRAIN_SIZE</c> default. Tuned for fp32 work;
    /// fp64-heavy hot loops can override per-call via the
    /// <see cref="Execute(int, long, Action{int})"/> overload.
    ///
    /// <para>Issue #313 background: profiling ViT-Base CPU training
    /// found ~90% of wall time in <c>LowLevelLifoSemaphore.WaitForSignal</c>
    /// and <c>ManualResetEventSlim.Wait</c> — workers being dispatched
    /// to per-channel work that's smaller than the dispatch overhead
    /// itself. Below the grain size, serial inline beats parallel
    /// dispatch + signal + join by a wide margin.</para>
    /// </summary>
    public static int DefaultSerialGrainSize { get; set; } = 32 * 1024;

    /// <summary>
    /// Parallel execute with PyTorch-style serial-fallback below
    /// <paramref name="totalWork"/> &lt; <see cref="DefaultSerialGrainSize"/>.
    /// Use this overload from any kernel that knows its inner-loop
    /// size — pass the rough element-FMA count and we'll skip the
    /// worker pool entirely when the work is too small to justify
    /// the dispatch.
    /// </summary>
    /// <param name="numChunks">Chunk count for the parallel path.</param>
    /// <param name="totalWork">Total elementwise work the
    /// <paramref name="action"/> body will perform across all chunks
    /// combined. Compared against <see cref="DefaultSerialGrainSize"/>
    /// to decide between serial inline and parallel dispatch.</param>
    /// <param name="action">Per-chunk callback.</param>
    [MethodImpl(MethodImplOptions.AggressiveInlining | Hot)]
    public void Execute(int numChunks, long totalWork, Action<int> action)
    {
        if (numChunks <= 0) return;
        if (totalWork < DefaultSerialGrainSize)
        {
            // Below grain size — run inline on the calling thread.
            // No worker wakeup, no completion-event wait, no
            // _executeLock contention. Workers stay parked.
            //
            // Match the parallel path's exception semantics: capture
            // the first thrown exception, finish the remaining chunks
            // (the parallel path already runs main + workers to
            // completion before the dispatcher re-throws), then
            // re-throw at the end. Without this, a kernel that
            // crosses the grain-size threshold mid-run (dynamic batch
            // shrinking, varying inner shapes) would observe a
            // behavior change between the two paths: chunks 1+
            // skipped on the serial path, run on the parallel path.
            RunSerialChunks(numChunks, action);
            return;
        }
        Execute(numChunks, action);
    }

    private static void RunSerialChunks(int numChunks, Action<int> action)
    {
        Exception? first = null;
        for (int c = 0; c < numChunks; c++)
        {
            try { action(c); }
            catch (Exception ex) { first ??= ex; }
        }
        if (first is not null) System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(first).Throw();
    }

    // The calling thread's chunks, marked as executing so a nested dispatch from a chunk runs inline. _isExecuting is
    // thread-static: the mark belongs to this thread, not to an instance.
    private static void RunSerialChunksAsExecuting(int numChunks, Action<int> action)
    {
        _isExecuting = true;
        try { RunSerialChunks(numChunks, action); }
        finally { _isExecuting = false; }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Execute(int numChunks, Action<int> action) => Execute(numChunks, 0, action);

    /// <summary>
    /// Per-dispatch max-degree-of-parallelism variant. <paramref name="maxDop"/> &lt;= 0 uses the
    /// global <see cref="CpuParallelSettings.MaxDegreeOfParallelism"/>; a positive value caps THIS
    /// dispatch's participant count (bounded by the global, so the process-wide "pin to 1" off-switch
    /// still wins). The drop-in for a <c>Parallel.For</c> whose <c>ParallelOptions.MaxDegreeOfParallelism</c>
    /// is set per call (e.g. the SpMM row loop's thread pin).
    /// </summary>
    [MethodImpl(Hot)]
    public void Execute(int numChunks, int maxDop, Action<int> action)
    {
        if (numChunks <= 0)
            return;
        // Before anything is armed: a null body on the reusable plain Job reads as a cleared Job, so no participant
        // would claim a chunk and the dispatch would wait for ever while holding the executor lock.
        if (action is null)
            throw new ArgumentNullException(nameof(action));
        if (numChunks == 1)
        {
            action(0);
            return;
        }

        // A worker runs the chunk under the dispatching thread's fresh-allocation override (a compiled step's first
        // trace), so an op's allocations do not depend on which thread ran its chunk. Only while one is in force.
        int freshOverride = TensorPool.ThreadFreshOverride;
        if (freshOverride != 0) action = TensorPool.UnderThreadFreshOverride(freshOverride, action);

        // Detect reentrancy (nested Execute from callback) — fall back to sequential
        if (_isExecuting)
        {
            for (int c = 0; c < numChunks; c++)
                action(c);
            return;
        }

        // Single global A/B / kill-switch (AIDOTNET_COOP_POOL=0), in ONE place for every
        // call site (PR #762 consolidation): route the whole dispatch to the .NET ThreadPool's
        // Parallel.For instead of the persistent worker pool. Disjoint [0,numChunks) chunks ⇒
        // bit-identical to the pool path. This is the ONLY remaining Parallel.For dispatch on the
        // CPU compute path — kept as the benchmark baseline (ParallelPrimitiveBench --ab-parallel)
        // and the operational rollback if the pool ever misbehaves on an unusual host.
        if (!CpuParallelSettings.UseCooperativePool)
        {
            int gm = CpuParallelSettings.MaxDegreeOfParallelism;
            int md = maxDop > 0 ? Math.Min(maxDop, gm) : gm;
            try
            {
                System.Threading.Tasks.Parallel.For(0, numChunks,
                    new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, md) },
                    action);
            }
            catch (AggregateException aggregate)
            {
                // The cooperative executor exposes a worker's original exception. Parallel.For
                // wraps the same failure in AggregateException, which made caller-visible behavior
                // depend on the operational A/B switch. Preserve the raw exception contract when
                // every worker reported the same exception family; retain AggregateException for
                // genuinely heterogeneous concurrent failures.
                // Inspect the outer Parallel.For wrapper only. Flattening would destroy an
                // AggregateException intentionally thrown by the action and expose its leaf,
                // while the cooperative backend rethrows that action AggregateException intact.
                var failures = aggregate.InnerExceptions;
                if (failures.Count > 0)
                {
                    Type failureType = failures[0].GetType();
                    bool sameType = true;
                    for (int i = 1; i < failures.Count; i++)
                    {
                        if (failures[i].GetType() != failureType)
                        {
                            sameType = false;
                            break;
                        }
                    }

                    if (sameType)
                        System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(failures[0]).Throw();
                }

                throw;
            }
            return;
        }

        // A single participant has no shared job to publish. Independent rank threads can each run
        // their own chunks, retaining the nested-dispatch and exception behavior of a pool job.
        if (maxDop == 1 || CpuParallelSettings.MaxDegreeOfParallelism <= 1)
        {
            System.Threading.Volatile.Write(ref _lastWorkersNeeded, 0);
            RunSerialChunksAsExecuting(numChunks, action);
            return;
        }

        lock (_executeLock)
        {
#if NET5_0_OR_GREATER
            HintDispatcherCore();
#endif
            _isExecuting = true;
            try
            {
                // Honor the CURRENT MaxDegreeOfParallelism per dispatch: wake at most
                // MaxDoP-1 workers (the caller participates as the MaxDoP-th). The parked pool
                // is machine-width, but a low MaxDoP must not oversubscribe — and the stride
                // below is set to the participant count so the un-woken slots' chunks aren't
                // dropped. A positive per-call maxDop caps this further (bounded by the global).
                int globalMaxDeg = CpuParallelSettings.MaxDegreeOfParallelism;
                int maxDeg = maxDop > 0 ? Math.Min(maxDop, globalMaxDeg) : globalMaxDeg;
                int effWorkers = Math.Min(_numWorkers, Math.Max(0, maxDeg - 1));
                int workersNeeded = Math.Min(numChunks - 1, effWorkers);
                int stride = workersNeeded + 1;   // participants = main + woken workers

                // Were the workers this dispatch wakes still warm-spinning (WorkerLoop's gate on the previous
                // dispatch), or parked? A parked worker starts its set only after an OS wake-up, so waiting for it to
                // run its own chunks (keeping their cache residency) costs more than the residency saves: on 16
                // hardware threads every full-width dispatch parks the pool, and owned chunks put that wake-up on
                // each one -- 16 x 10 us chunks took 45-58 us against 38-41 us claimed from a shared counter
                // (Ryzen 4800H). Parked: every participant takes unstarted chunks once its own set is done.
                long nowTicks = System.Diagnostics.Stopwatch.GetTimestamp();
                int prevWorkers = System.Threading.Volatile.Read(ref _lastWorkersNeeded);
                long warmTicks = System.Threading.Volatile.Read(ref _warmWindowTicks);
                bool workersWarm = warmTicks > 0 && workersNeeded <= prevWorkers && TeamLeavesWarmRoom(prevWorkers)
                    && nowTicks - System.Threading.Volatile.Read(ref _lastDispatchTicks) < warmTicks;

                // Publish dispatch time + worker count so warm-spinning workers know the
                // pool is active and whether this dispatch left spare cores to spin on
                // (adaptive keep-warm, gated on spare capacity).
                System.Threading.Volatile.Write(ref _lastWorkersNeeded, workersNeeded);
                System.Threading.Volatile.Write(ref _lastDispatchTicks, nowTicks);

                // Completion state, then publish the whole dispatch as ONE immutable Job. The
                // _job volatile write (and the _workReady Set() release below) publishes _remaining
                // too, so a woken worker reads a fully-consistent dispatch. Every worker this dispatch needs is
                // started first: a failed start then throws with no worker running the callback and nothing armed
                // (see EnsureWorkersStarted).
                EnsureWorkersStarted(workersNeeded);
                _workerException = null;
                _allDone.Reset();
                var job = _plainJob;
                job.Arm(action, numChunks, stride, stealEagerly: !workersWarm);
                _lastStoleEagerly = !workersWarm;
                if (_cursors.Length < stride * CursorStride)
                    _cursors = new long[(_numWorkers + 1) * CursorStride];
                _job = job; // publish BEFORE waking any worker (the volatile write also publishes the cursors)

                // Wake workers (they're already spinning/blocked on ManualResetEventSlim). The Job is published, so an
                // interrupt here must not leave before the dispatch drains (see WakeWorkers).
                var wakeInterrupt = WakeWorkers(workersNeeded);

                // The calling thread runs its own set (participant 0), gives the workers a short grace period, then
                // runs any chunk still unstarted and waits for the ones running elsewhere -- not for every woken
                // worker: one that has not started holds no chunk and is not waited on.
                var view = job.View();
                Exception? mainException;
                try
                {
                    mainException = RunSet(in view, 0, publish: false);
                    // Always finish the dispatch, also when one of the caller's own chunks threw: `mainException ??=
                    // FinishPlainDispatch(job)` skipped it then, so Execute rethrew without waiting for the workers or
                    // running the chunks they had not started -- a sibling chunk could be skipped, or still be running
                    // after Execute returned (seen once the caller owned the throwing chunk, at a smaller team on a
                    // 4-core CI runner). An interrupt is reported only once the dispatch has drained (WaitForZero).
                    Exception? finishException = FinishPlainDispatch(job);
                    mainException ??= finishException;
                }
                finally
                {
                    _job = null; // release the body's captured references for GC between dispatches
                    job.Clear();
                }

                if (wakeInterrupt is not null)
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(wakeInterrupt).Throw();

                // Re-throw first captured exception (worker or main thread)
                var workerEx = _workerException;
                if (mainException is not null)
                    throw mainException;
                if (workerEx is not null)
                    throw workerEx;
            }
            finally
            {
                _isExecuting = false;
            }
        }
    }

    /// <summary>
    /// Thread-local-state variant — the persistent-pool equivalent of
    /// <see cref="System.Threading.Tasks.Parallel.For{TLocal}(int,int,Func{TLocal},Func{int,System.Threading.Tasks.ParallelLoopState,TLocal,TLocal},Action{TLocal})"/>.
    /// Each participant (main + each woken worker) calls <paramref name="localInit"/> ONCE, reuses that
    /// TLocal across the strided run of chunks it owns (<paramref name="body"/>(chunk, tlocal)), then
    /// calls <paramref name="localFinally"/> ONCE — so a per-worker rented buffer is rented/returned
    /// once per participant, not per chunk. <paramref name="maxDop"/> &lt;= 0 uses the global cap.
    /// </summary>
    [MethodImpl(Hot)]
    public void Execute<TLocal>(int numChunks, int maxDop,
        Func<TLocal> localInit, Action<int, TLocal> body, Action<TLocal> localFinally)
    {
        if (numChunks <= 0) return;
        if (localInit is null) throw new ArgumentNullException(nameof(localInit));
        if (body is null) throw new ArgumentNullException(nameof(body));
        if (localFinally is null) throw new ArgumentNullException(nameof(localFinally));

        // Single-chunk or reentrant/nested: run inline on the calling thread, still honoring the
        // one-TLocal lifecycle. (Reentrancy would otherwise deadlock on _executeLock.)
        if (numChunks == 1 || _isExecuting)
        {
            TLocal tl = localInit();
            Exception? first = null;
            try
            {
                for (int c = 0; c < numChunks; c++)
                {
                    try { body(c, tl); }
                    catch (Exception ex) { first ??= ex; }
                }
            }
            finally
            {
                try { localFinally(tl); }
                catch (Exception ex) { first ??= ex; }
            }
            if (first is not null) throw first;
            return;
        }

        // Each participant's local init, chunks and finally run under the dispatching thread's fresh-allocation
        // override (see the Action overload): the per-participant buffers are an op's allocations too.
        int freshOverride = TensorPool.ThreadFreshOverride;
        if (freshOverride != 0)
        {
            var init = localInit; var run = body; var fin = localFinally;
            localInit = () => { int p = TensorPool.SwapThreadFreshOverride(freshOverride); try { return init(); } finally { TensorPool.SwapThreadFreshOverride(p); } };
            body = (c, tl) => { int p = TensorPool.SwapThreadFreshOverride(freshOverride); try { run(c, tl); } finally { TensorPool.SwapThreadFreshOverride(p); } };
            localFinally = tl => { int p = TensorPool.SwapThreadFreshOverride(freshOverride); try { fin(tl); } finally { TensorPool.SwapThreadFreshOverride(p); } };
        }

        // Single global A/B / kill-switch (AIDOTNET_COOP_POOL=0) — one place for the thread-local
        // path too. Parallel.For's TLocal overload preserves the one-local-per-task + merge-once
        // semantics (localFinally runs per task, same as the pool's per-participant merge).
        if (!CpuParallelSettings.UseCooperativePool)
        {
            int gm = CpuParallelSettings.MaxDegreeOfParallelism;
            int md = maxDop > 0 ? Math.Min(maxDop, gm) : gm;
            System.Threading.Tasks.Parallel.For(0, numChunks,
                new System.Threading.Tasks.ParallelOptions { MaxDegreeOfParallelism = Math.Max(1, md) },
                localInit,
                (c, state, tl) => { body(c, tl); return tl; },
                localFinally);
            return;
        }

        lock (_executeLock)
        {
#if NET5_0_OR_GREATER
            HintDispatcherCore();
#endif
            _isExecuting = true;
            try
            {
                int globalMaxDeg = CpuParallelSettings.MaxDegreeOfParallelism;
                int maxDeg = maxDop > 0 ? Math.Min(maxDop, globalMaxDeg) : globalMaxDeg;
                int effWorkers = Math.Min(_numWorkers, Math.Max(0, maxDeg - 1));
                int workersNeeded = Math.Min(numChunks - 1, effWorkers);
                int stride = workersNeeded + 1;

                System.Threading.Volatile.Write(ref _lastWorkersNeeded, workersNeeded);
                System.Threading.Volatile.Write(ref _lastDispatchTicks, System.Diagnostics.Stopwatch.GetTimestamp());

                // Completion state, then publish the whole thread-local dispatch as ONE Job (the
                // boxed TLocal lifecycle lives inside it), atomically, BEFORE waking any worker.
                // Start every worker this dispatch needs BEFORE publishing it (see EnsureWorkersStarted).
                EnsureWorkersStarted(workersNeeded);
                _remaining = workersNeeded;
                _workerException = null;
                _allDone.Reset();
                _job = new Job(
                    action: null,
                    localInit: () => localInit(),
                    localBody: (c, o) => body(c, (TLocal)o!),
                    localFinally: o => localFinally((TLocal)o!),
                    numChunks: numChunks,
                    stride: stride);
                var job = _job;

                var wakeInterrupt = WakeWorkers(workersNeeded);

                Exception? mainException;
                try
                {
                    mainException = RunParticipantChunks(job, 0);

                    if (workersNeeded > 0)
                        WaitForWorkers();
                }
                finally
                {
                    _job = null; // release the body's captured references for GC between dispatches
                }

                if (wakeInterrupt is not null)
                    System.Runtime.ExceptionServices.ExceptionDispatchInfo.Capture(wakeInterrupt).Throw();

                var workerEx = _workerException;
                if (mainException is not null) throw mainException;
                if (workerEx is not null) throw workerEx;
            }
            finally
            {
                _isExecuting = false;
            }
        }
    }

    /// <summary>
    /// Reducing thread-local variant — the persistent-pool equivalent of
    /// <see cref="System.Threading.Tasks.Parallel.For{TLocal}(int,int,Func{TLocal},Func{int,System.Threading.Tasks.ParallelLoopState,TLocal,TLocal},Action{TLocal})"/>
    /// where the body <b>returns</b> the updated accumulator (functional reduction over a value- or
    /// reference-type <typeparamref name="TLocal"/>) rather than mutating it in place. Each participant
    /// seeds one accumulator via <paramref name="localInit"/>, threads it through its strided chunk set
    /// (<c>local = reduceBody(chunk, local)</c>), then merges once via <paramref name="localFinally"/>.
    ///
    /// <para>Built on the in-place <see cref="Execute{TLocal}(int,int,Func{TLocal},Action{int,TLocal},Action{TLocal})"/>
    /// overload by holding the accumulator in a single-element <c>TLocal[]</c>, so it reuses the exact
    /// same (validated) Job dispatch/join machinery — the array is the per-participant reference the
    /// Action overload mutates, and its element is the threaded accumulator. (A one-element array is
    /// used rather than <see cref="StrongBox{T}"/> because array element access is typed
    /// <c>TLocal</c>, not <c>TLocal?</c>, so it needs no null-suppression on the reduce/merge calls.)</para>
    /// </summary>
    public void Execute<TLocal>(int numChunks, int maxDop,
        Func<TLocal> localInit, Func<int, TLocal, TLocal> reduceBody, Action<TLocal> localFinally)
    {
        if (localInit is null) throw new ArgumentNullException(nameof(localInit));
        if (reduceBody is null) throw new ArgumentNullException(nameof(reduceBody));
        if (localFinally is null) throw new ArgumentNullException(nameof(localFinally));

        Execute<TLocal[]>(
            numChunks,
            maxDop,
            localInit: () => new[] { localInit() },
            body: (chunk, slot) => slot[0] = reduceBody(chunk, slot[0]),
            localFinally: slot => localFinally(slot[0]));
    }
}
