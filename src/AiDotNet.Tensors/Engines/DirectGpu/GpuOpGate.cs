// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Lets a GPU engine release its native resources while other threads may still be running ops on it. Every op takes
/// a lease (<see cref="Enter"/>) for as long as it uses the backend; <see cref="CloseAndDrain"/> stops new leases and
/// waits until every thread's leases are returned, so teardown never frees a handle or buffer under a running op (the
/// cudnnSetStream access violation a disposal under a concurrent convolution caused).
/// </summary>
/// <remarks>
/// <para>Per-op cost is one uncontended interlocked increment and decrement on a counter only the current thread
/// takes leases on, plus a volatile read: no shared cache line bounces between threads running ops in parallel, as a
/// single shared in-flight counter would. The increment is a full fence and so is the close's state write, so either
/// the op sees the gate closed or the drain sees its lease (Dekker's handshake); no process-wide barrier is needed and
/// the scheme is the same on every target framework.</para>
/// <para>A closed gate refuses new leases rather than blocking: the engine's ops take their CPU fallbacks, as they do
/// whenever the GPU is unavailable. A thread already holding a lease keeps it until the op ends, nested ops included.
/// </para>
/// </remarks>
internal sealed class GpuOpGate
{
    // One per thread that ever took a lease here; padded so two threads' counters never share a cache line.
    internal sealed class Counter
    {
#pragma warning disable CS0169, IDE0051 // padding only
        private long _p0, _p1, _p2, _p3, _p4, _p5, _p6;
#pragma warning restore CS0169, IDE0051
        // Low 32 bits: leases held. High 32 bits: how often that count returned to zero (WaitForRunningOps). One word, so
        // no reader sees a count without the completions that belong to it: kept apart, a new op could begin between the
        // two writes that ended the previous one, and the late second write then passed for the new op's end.
        internal long State;

        // BufferRetirement.WaitsBegun as the op holding the first of these leases began.
        internal long BeganAt;

        internal int Depth => DepthOf(Volatile.Read(ref State));

        internal static int DepthOf(long state) => unchecked((int)state);
        internal static int CompletionsOf(long state) => unchecked((int)(state >> 32));

        // Takes back one lease; true when it was the last. A lease can be returned from another thread, hence a
        // compare-and-swap, uncontended otherwise.
        internal bool Return()
        {
            long seen = Volatile.Read(ref State);
            while (true)
            {
                bool last = DepthOf(seen) == 1;
                long next = unchecked(last ? seen - 1 + (1L << 32) : seen - 1);
                long found = Interlocked.CompareExchange(ref State, next, seen);
                if (found == seen) return last;
                seen = found;
            }
        }
        // The device-memory budget of the model whose op holds the lease.
        internal ModelGpuMemory? ModelMemory;
#pragma warning disable CS0169, IDE0051
        private long _q0, _q1, _q2, _q3, _q4, _q5, _q6;
#pragma warning restore CS0169, IDE0051
    }

    /// <summary>A held lease; disposing it returns it. The default value holds nothing (the gate was closed).</summary>
    internal readonly struct Lease : IDisposable
    {
        private readonly Counter? _counter;
        // The op backend this lease made current on its thread, and the pair it displaced (restored on Dispose).
        private readonly IDirectGpuBackend? _backend;
        private readonly IDirectGpuBackend? _previousBackend;
        private readonly Counter? _previousCounter;
        private readonly int _threadId;

        internal Lease(Counter counter, IDirectGpuBackend? backend)
        {
            _counter = counter;
            _backend = backend;
            _previousBackend = null;
            _previousCounter = null;
            _threadId = 0;
            if (backend is not null)
            {
                // Whatever is installed is a live enclosing op: Enter cleared a stale entry before it took this lease.
                _previousBackend = t_opBackend;
                _previousCounter = t_opCounter;
                _threadId = Environment.CurrentManagedThreadId;
                t_opBackend = backend;
                t_opCounter = counter;
            }
        }

        /// <summary>True when the lease was granted; false when the gate was closed and the op must not use the GPU.</summary>
        public bool Held => _counter is not null;

        // Interlocked, not a plain write: an async op can return its lease from another thread.
        public void Dispose()
        {
            if (_counter is null) return;
            // Only the thread that installed the op backend restores it: an async op returning its lease from another
            // thread cannot reach that thread's [ThreadStatic] at all. That thread's entry then goes stale, which
            // CurrentOpBackend detects through the counter (its depth drops to zero below).
            bool outermost = false;
            if (_backend is not null && _threadId == Environment.CurrentManagedThreadId
                && ReferenceEquals(t_opBackend, _backend))
            {
                t_opBackend = _previousBackend;
                t_opCounter = _previousCounter;
                outermost = _previousBackend is null;
            }
            if (_counter.Return() && t_onOpEnd is { } ended)
            {
                t_onOpEnd = null;
                ended();
            }
            // A policy rejection raised inside this op and swallowed by an op's "any GPU failure -> CPU fallback" catch
            // is rethrown here, as the outermost op on the thread ends: the caller sees it instead of a CPU result.
            // (When it was not swallowed this rethrows the exception already propagating.)
            if (outermost && t_pendingRejection is { } rejection)
            {
                t_pendingRejection = null;
                throw rejection;
            }
        }
    }

    [ThreadStatic] private static Action? t_onOpEnd;

    /// <summary>Runs <paramref name="action"/> once as the calling thread's current op ends (the next lease count to reach
    /// zero on it): a backend takes back what it lent the op.</summary>
    internal static void RunWhenThreadOpEnds(Action action) => t_onOpEnd = action;

    // The backend of the innermost engine op running on this thread (null outside every op), with the lease counter
    // that holds it. Tensor.TryGetGpuBuffer compares a tensor's owning backend against it, so a buffer another backend
    // placed is never handed to this op's kernels as a raw device address (see CrossBackendTensors).
    //
    // Thread-static rather than AsyncLocal on purpose: an engine op is synchronous from EnterGpuOp to its lease's
    // Dispose (no DirectGpuTensorEngine method awaits; a backend's asynchronous work completes inside the backend call,
    // after its buffers were resolved), so the op never resumes on another thread with buffers still to resolve, and
    // the hot path pays a field read instead of an ExecutionContext lookup and copy-on-write per op. An engine op that
    // ever awaits mid-op must resolve its tensors before the await, or against an explicit backend
    // (CrossBackendTensors.ResolveIfForeign).
    [ThreadStatic] private static IDirectGpuBackend? t_opBackend;
    [ThreadStatic] private static Counter? t_opCounter;
    // A cross-backend policy rejection raised inside the op running on this thread, until that op ends.
    [ThreadStatic] private static Exception? t_pendingRejection;

    internal ModelGpuMemory? ModelMemory { get; set; }
    internal static ModelGpuMemory? CurrentModelMemory => CurrentOpBackend is null ? null : t_opCounter?.ModelMemory;
    internal static bool IsPolicyRejection(Exception exception) => ReferenceEquals(t_pendingRejection, exception);

    // Drops the calling thread's op entry when its lease was returned from another thread (its counter shows no
    // lease held), with any rejection that op left pending.
    private static void ClearStaleOpEntry()
    {
        if (t_opCounter is not { } installed || installed.Depth != 0) return;
        t_opBackend = null;
        t_opCounter = null;
        t_pendingRejection = null;
    }

    /// <summary>
    /// Leaves <paramref name="rejection"/> pending on the calling thread when it is inside an engine op, so the
    /// outermost op rethrows it on exit even if an inner catch answered it with a CPU fallback. Outside an op there is
    /// no catch between the throw and the caller, and nothing is recorded.
    /// </summary>
    internal static void NotePolicyRejection(Exception rejection)
    {
        if (CurrentOpBackend is not null) t_pendingRejection = rejection;
    }

    /// <summary>
    /// The backend of the engine op running on the calling thread, or null outside one. An entry whose lease was
    /// returned from another thread (an async op) no longer counts: its counter shows no lease held.
    /// </summary>
    internal static IDirectGpuBackend? CurrentOpBackend
        => t_opBackend is { } backend && t_opCounter is { } counter && counter.Depth > 0
            ? backend : null;

    /// <summary><see cref="BufferRetirement.WaitsBegun"/> as the calling thread's op began; only inside one.</summary>
    internal static long CurrentOpBeganAt => t_opCounter?.BeganAt ?? long.MaxValue;

    /// <summary>Clears the calling thread's op backend until disposed: work done on a tensor's OWNING backend from
    /// inside another backend's op (the cross-backend readback) must not be judged foreign itself.</summary>
    internal static OpBackendSuspension SuspendOpBackend() => new(t_opBackend, t_opCounter);

    internal readonly struct OpBackendSuspension : IDisposable
    {
        private readonly IDirectGpuBackend? _savedBackend;
        private readonly Counter? _savedCounter;

        internal OpBackendSuspension(IDirectGpuBackend? savedBackend, Counter? savedCounter)
        {
            _savedBackend = savedBackend;
            _savedCounter = savedCounter;
            t_opBackend = null;
            t_opCounter = null;
        }

        public void Dispose()
        {
            t_opBackend = _savedBackend;
            t_opCounter = _savedCounter;
        }
    }

    private const int Open = 0, Closed = 1;
    private int _state;
    private readonly ThreadLocal<Counter> _counters = new(() => new Counter(), trackAllValues: true);

    // The last gate this thread leased on and its counter: a field read instead of a ThreadLocal lookup on the
    // common path (one engine per thread).
    [ThreadStatic] private static GpuOpGate? t_lastGate;
    [ThreadStatic] private static Counter? t_lastCounter;

    /// <summary>
    /// Whether <see cref="DirectGpuTensorEngine"/>'s backend accessors require the calling thread to hold a lease
    /// (AIDOTNET_GPU_LEASE_STRICT=1): a test-suite check that every op leases, so a missed site fails instead of
    /// racing a release. Settable so a test can turn it on around the ops it drives.
    /// </summary>
    internal static bool Strict { get; set; } =
        AiDotNet.Tensors.Engines.DirectGpu.DirectGpuEngineOptions.StrictGpuLeases;

    /// <summary>Strict mode for this gate only (a test's own engine), alongside the process-wide <see cref="Strict"/>.</summary>
    internal bool StrictLeases { get; set; }

    /// <summary>False once <see cref="CloseAndDrain"/> began: new ops do not use the GPU.</summary>
    public bool IsOpen => Volatile.Read(ref _state) == Open;

    /// <summary>
    /// Takes a lease for the calling op. When the gate is closed the returned lease holds nothing (check
    /// <see cref="Lease.Held"/> or the engine's availability, which reads the same state).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Lease Enter() => Enter(null);

    /// <summary>
    /// <see cref="Enter()"/> that also makes <paramref name="backend"/> the calling thread's op backend
    /// (<see cref="CurrentOpBackend"/>) until the lease is disposed.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public Lease Enter(IDirectGpuBackend? backend)
    {
        var counter = ReferenceEquals(t_lastGate, this) ? t_lastCounter! : CounterForThisThread(this);
        // An entry whose lease was returned from another thread is stale: its counter shows no lease held. It is cleared
        // BEFORE this lease increments a counter - on the same gate that is the very counter the entry is judged by,
        // and the stale backend would then pass for an enclosing op. The op starting here is the outermost on its
        // thread and starts with nothing pending: a rejection the other op left behind never reached its rethrow.
        ClearStaleOpEntry();
        // Full fence: the increment is visible before the state is read, the order the drain relies on.
        counter.ModelMemory = ModelMemory;
        long held = Interlocked.Increment(ref counter.State);
        if (Volatile.Read(ref _state) != Open)
        {
            counter.Return();
            return default;
        }
        // After the increment: a release that begins its wait later than the number read here sees this lease.
        if (Counter.DepthOf(held) == 1) counter.BeganAt = BufferRetirement.WaitsBegun;
        return new Lease(counter, backend);
    }

    // Static: it fills the thread's one-entry cache, which is per thread rather than per gate.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Counter CounterForThisThread(GpuOpGate gate)
    {
        var counter = gate._counters.Value!;
        t_lastGate = gate;
        t_lastCounter = counter;
        return counter;
    }

    /// <summary>Whether the calling thread holds a lease on this gate (the strict-mode check).</summary>
    public bool HeldByCurrentThread
    {
        get
        {
            var counter = ReferenceEquals(t_lastGate, this) ? t_lastCounter : null;
            if (counter is null)
            {
                if (!_counters.IsValueCreated) return false;
                counter = _counters.Value;
            }
            return counter is not null && counter.Depth > 0;
        }
    }

    /// <summary>
    /// Closes the gate (no new leases) and waits up to <paramref name="timeout"/> for every other thread's leases to
    /// be returned. Leases the calling thread itself holds are not waited for: it cannot return them while it waits.
    /// Returns false on timeout; the gate stays closed and the caller must not free what the leases protect.
    /// </summary>
    public bool CloseAndDrain(TimeSpan timeout)
    {
        // Full fence: the closed state is visible before any counter is read (the other half of the handshake).
        Interlocked.Exchange(ref _state, Closed);
        Counter? own = _counters.IsValueCreated ? _counters.Value : null;
        int ownDepth = own?.Depth ?? 0;
        var clock = Stopwatch.StartNew();
        var spin = new SpinWait();
        while (true)
        {
            bool busy = false;
            foreach (var counter in _counters.Values)
            {
                int depth = counter.Depth - (ReferenceEquals(counter, own) ? ownDepth : 0);
                if (depth > 0) { busy = true; break; }
            }
            if (!busy) return true;
            if (clock.Elapsed >= timeout) return false;
            spin.SpinOnce();
        }
    }

    /// <summary>
    /// Waits up to <paramref name="timeout"/> until every lease held when the call began has been returned, leaving the
    /// gate open: ops that start meanwhile are not waited for. A caller that unbound something before the call may free
    /// it after, since an op able to have read it was already running. Returns false on timeout, and at once when the
    /// calling thread itself holds a lease.
    /// </summary>
    public bool WaitForRunningOps(TimeSpan timeout)
    {
        // Full fence: what the caller unbound is visible before any counter is read (Enter's increment is the other half).
        Interlocked.MemoryBarrier();
        if (HeldByCurrentThread) return false;
        var clock = Stopwatch.StartNew();
        Interlocked.Increment(ref _waiters);
        try { return WaitForRunningOps(clock, timeout); }
        finally { Interlocked.Decrement(ref _waiters); }
    }

    private int _waiters;

    /// <summary>How many threads are in <see cref="WaitForRunningOps(TimeSpan)"/> now (tests).</summary>
    internal int WaitersForTests => Volatile.Read(ref _waiters);

    private bool WaitForRunningOps(Stopwatch clock, TimeSpan timeout)
    {
        foreach (var counter in _counters.Values)
        {
            // A thread issuing ops back to back is not waited for past the one that was running: its count returned to
            // zero since, which the completions read together with the leases tell.
            long began = Volatile.Read(ref counter.State);
            if (Counter.DepthOf(began) == 0) continue;
            var spin = new SpinWait();
            while (Counter.CompletionsOf(Volatile.Read(ref counter.State)) == Counter.CompletionsOf(began))
            {
                if (clock.Elapsed >= timeout) return false;
                spin.SpinOnce();
            }
        }
        return true;
    }

    /// <summary>
    /// The ops running now, on every thread (the calling one included). A caller that unbound something before the call
    /// may free it once they <see cref="RunningOps.Ended"/>: an op able to have read it was already running.
    /// </summary>
    internal RunningOps CurrentlyRunning()
    {
        // Full fence: what the caller unbound is visible before any counter is read (Enter's increment is the other half).
        Interlocked.MemoryBarrier();
        List<(Counter Counter, int Completions)>? running = null;
        foreach (var counter in _counters.Values)
        {
            long state = Volatile.Read(ref counter.State);
            if (Counter.DepthOf(state) != 0) (running ??= new()).Add((counter, Counter.CompletionsOf(state)));
        }
        return new RunningOps(running?.ToArray());
    }

    /// <summary>The ops that were running at one moment (<see cref="CurrentlyRunning"/>).</summary>
    internal readonly struct RunningOps
    {
        private readonly (Counter Counter, int Completions)[]? _ops;

        internal RunningOps((Counter Counter, int Completions)[]? ops) => _ops = ops;

        /// <summary>Whether each of them has ended.</summary>
        internal bool Ended => _ops is null
            || Array.TrueForAll(_ops, op => Counter.CompletionsOf(Volatile.Read(ref op.Counter.State)) != op.Completions);
    }

    /// <summary>Reopens a gate whose drain timed out, so the engine it guards can be used (and released) again.</summary>
    public void Reopen() => Interlocked.Exchange(ref _state, Open);
}
