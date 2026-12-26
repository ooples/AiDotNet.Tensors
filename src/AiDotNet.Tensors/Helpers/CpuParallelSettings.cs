using System;
using System.Collections.Generic;
using System.IO;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Runtime.CompilerServices;
using static AiDotNet.Tensors.Compatibility.MethodImplHelper;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Provides configuration settings for CPU parallel operations.
/// </summary>
/// <remarks>
/// <b>For Beginners:</b> This static class holds settings that control how
/// operations are parallelized across CPU cores. The default values are
/// optimized for most modern systems.
/// </remarks>
public static class CpuParallelSettings
{
    /// <summary>
    /// Gets or sets the maximum degree of parallelism for CPU operations.
    /// </summary>
    /// <remarks>
    /// Default is the physical core count (<see cref="PhysicalCoreCount"/>, the logical count when it cannot be
    /// detected), as PyTorch and OpenMP default to; the <c>AIDOTNET_CPU_THREADS</c> environment variable overrides it.
    /// Set to 1 to disable parallelism.
    /// </remarks>
    public static int MaxDegreeOfParallelism
    {
        get
        {
            int degree = Volatile.Read(ref s_maxDegreeOfParallelism);
            return degree != UndecidedDegree ? degree : DecideDegreeOfParallelism();
        }
        set
        {
            // A caller that sets the count before any CPU work still gets the process confined to its requested cores.
            EnsureCoreConfinement();
            // The one value that means "not decided" is stored as its neighbour: both run everything serially.
            Volatile.Write(ref s_maxDegreeOfParallelism, value == UndecidedDegree ? UndecidedDegree + 1 : value);
        }
    }

    private const int UndecidedDegree = int.MinValue;

    // One word, read and written atomically, so the hot read takes no lock.
    private static int s_maxDegreeOfParallelism = UndecidedDegree;

    // Decided on first use rather than when the type loads: confining the process to AIDOTNET_CPU_CORES can fail, and
    // the failure must reach the caller as itself (naming the setting), not as a type-initialization error. Every
    // path that runs CPU work in parallel -- or decides to run it inline -- reads the count first, so the process is
    // confined before that work runs whether or not the worker pool is ever used.
    private static int DecideDegreeOfParallelism()
    {
        EnsureCoreConfinement();
        // Kept only if no caller set a count meanwhile.
        Interlocked.CompareExchange(ref s_maxDegreeOfParallelism, DefaultDegreeOfParallelism(), UndecidedDegree);
        return Volatile.Read(ref s_maxDegreeOfParallelism);
    }

    private static void EnsureCoreConfinement()
    {
#if NET5_0_OR_GREATER
        Engines.BlasManaged.CpuTopology.EnsureConfined();
#endif
    }

    // #653: a dispatch as wide as every logical processor cost ~90-120 us before any work on a 16-core / 32-thread 3950X:
    // the 31 workers plus the dispatching thread leave no hardware thread spare, so the pool parks them between
    // dispatches (spinning there oversubscribes) and every op re-wakes 31 threads through the OS. At the physical core
    // count the workers stay warm and a dispatch costs ~3-5 us; FMA-bound kernels gain nothing from the SMT sibling.
    // Measured at 16 against 32 threads: a 256x[784,512,512,10] MLP training step 1.53 vs 1.70 ms, 1024^3 GEMM 1.38 vs
    // 1.62 ms, a 1024-wide MLP 30.0 vs 31.5 ms, an LSTM step 16.6 vs 16.0 ms, 2048^3 GEMM 32.0 vs 32.5 ms.
    private static int DefaultDegreeOfParallelism()
    {
        if (CpuParallelOptions.CpuThreadsOption.Consume("the CPU parallelism default") is { } requested)
            return requested;
        // A process confined to a core set (AIDOTNET_CPU_CORES) runs one thread per core of it.
#if NET5_0_OR_GREATER
        if (Engines.BlasManaged.CpuTopology.RequestedCores is { Length: > 0 } cores) return cores.Length;
#endif
        int physical = DetectPhysicalCores();
        return physical > 0 && physical <= Environment.ProcessorCount ? physical : Environment.ProcessorCount;
    }

    // #475 thread-scaling: FMA-bound GEMM gets nothing from SMT and the 2nd-thread contention HURTS
    // (measured: ffn scaling peaks at 16 physical cores, regresses at 24/32). GEMM fan-out should cap
    // at PHYSICAL cores, not the logical Environment.ProcessorCount. Detected once; any failure falls
    // back to the logical count (no cap — safe). Other (memory-bound) ops keep the logical count.
    private static int _physicalCores;

    /// <summary>Physical (non-SMT) core count; falls back to <see cref="Environment.ProcessorCount"/>
    /// on any detection failure. Cached after first use.</summary>
    public static int PhysicalCoreCount
    {
        get
        {
            if (_physicalCores == 0) _physicalCores = DetectPhysicalCores();
            return _physicalCores;
        }
    }

    /// <summary>GEMM fan-out cap at <see cref="PhysicalCoreCount"/>. DEFAULT OFF — a clean same-process
    /// A/B measured it as a LOSS (medium 0.77×, ffn 0.91×): more threads beat fewer even on a 16-physical
    /// box, so FMA-bound GEMM is NOT SMT-oversubscribed here (the noisy scaling curve that suggested it
    /// was wrong). Kept as a knob; the detection is reused elsewhere.</summary>
    public static bool CapGemmAtPhysicalCores { get; set; } = false;

    /// <summary>
    /// Whether the persistent worker pool pins its threads to distinct physical cores. Defaults to
    /// <see cref="Helpers.WorkerPinning.Auto"/>; the <c>AIDOTNET_PIN_WORKERS</c> environment variable
    /// (<c>auto</c>, <c>always</c> or <c>never</c>) sets the starting value. Workers re-read it each time
    /// they wake, so a change takes effect on the next parallel op.
    /// </summary>
    public static WorkerPinning WorkerPinning
    {
        get => CpuParallelOptions.WorkerPinning;
        set => CpuParallelOptions.WorkerPinning = value;
    }


    /// <summary>The thread count the GEMM strategies should fan out to: the requested count capped at
    /// physical cores when <see cref="CapGemmAtPhysicalCores"/> (FMA-bound work hates SMT).</summary>
    public static int GemmThreadCount(int requested)
        => CapGemmAtPhysicalCores ? Math.Min(requested, PhysicalCoreCount) : requested;

    private static int DetectPhysicalCores()
    {
        try
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows)) return DetectPhysicalCoresWindows();
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux)) return DetectPhysicalCoresLinux();
        }
        catch { /* any failure → no cap */ }
        return Environment.ProcessorCount;
    }

    /// <summary>
    /// Value of <see cref="SystemLogicalProcessorInformation.Relationship"/> that denotes a physical
    /// processor core (Win32 <c>LOGICAL_PROCESSOR_RELATIONSHIP.RelationProcessorCore</c>). Encodes the
    /// native interop contract instead of testing the raw <c>0</c> in the scan loop.
    /// </summary>
    private const int RelationProcessorCore = 0;

    [StructLayout(LayoutKind.Sequential)]
    private struct SystemLogicalProcessorInformation
    {
        public UIntPtr ProcessorMask;
        public int Relationship;   // RelationProcessorCore
        private readonly int _pad;
        private readonly ulong _u0, _u1; // union (16 bytes)
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool GetLogicalProcessorInformation(IntPtr buffer, ref uint returnLength);

    [MethodImpl(Hot)]
    private static unsafe int DetectPhysicalCoresWindows()
    {
        uint len = 0;
        GetLogicalProcessorInformation(IntPtr.Zero, ref len); // probe size (expected to "fail" with len set)
        if (len == 0) return Environment.ProcessorCount;
        int structSize = Marshal.SizeOf<SystemLogicalProcessorInformation>();
        IntPtr buf = Marshal.AllocHGlobal((int)len);
        try
        {
            if (!GetLogicalProcessorInformation(buf, ref len)) return Environment.ProcessorCount;
            int n = (int)(len / structSize), cores = 0;
            var p = (SystemLogicalProcessorInformation*)buf;
            for (int i = 0; i < n; i++) if (p[i].Relationship == RelationProcessorCore) cores++;
            return cores > 0 ? cores : Environment.ProcessorCount;
        }
        finally { Marshal.FreeHGlobal(buf); }
    }

    /// <summary>Linux file that lists per-logical-processor topology used for physical-core counting.</summary>
    private const string LinuxCpuInfoPath = "/proc/cpuinfo";

    [MethodImpl(Hot)]
    private static int DetectPhysicalCoresLinux() => CountPhysicalCores(File.ReadLines(LinuxCpuInfoPath));

    /// <summary>
    /// Distinct (physical id, core id) pairs in /proc/cpuinfo text, one per processor record (records are separated by a
    /// blank line). A record missing either id makes the topology unknown, so the count falls back to
    /// <see cref="Environment.ProcessorCount"/>: carrying an id over from the previous record could merge distinct
    /// cores and under-count, which now sets the default parallel width.
    /// </summary>
    internal static int CountPhysicalCores(IEnumerable<string> cpuInfoLines)
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        string? physicalId = null, coreId = null;
        bool inRecord = false, complete = true;

        void EndRecord()
        {
            if (!inRecord) return;
            if (physicalId is null || coreId is null) complete = false;
            else seen.Add(physicalId + "|" + coreId);
            physicalId = null;
            coreId = null;
            inRecord = false;
        }

        foreach (var line in cpuInfoLines)
        {
            if (line.Trim().Length == 0) { EndRecord(); continue; }
            inRecord = true;
            int colon = line.IndexOf(':');
            if (colon < 0) continue;
            string key = line.Substring(0, colon).Trim(), value = line.Substring(colon + 1).Trim();
            if (key == "physical id") physicalId = value;
            else if (key == "core id") coreId = value;
        }
        EndRecord();
        return complete && seen.Count > 0 ? seen.Count : Environment.ProcessorCount;
    }

    /// <summary>
    /// Worker-thread count for the library's persistent custom thread pool (PersistentParallelExecutor).
    /// Honors <see cref="MaxDegreeOfParallelism"/> and clamps to a ceiling so a high-core box (e.g. 64
    /// logical processors) does NOT spawn ~63 mostly-parked worker threads of pure oversubscription tax.
    /// The pool reads this once at construction. Override the ceiling with <see cref="CpuParallelOptions.PoolThreads"/>.
    /// </summary>
    public static int WorkerPoolThreads
    {
        get
        {
            int ceiling = 32;
            if (CpuParallelOptions.PoolThreads is { } c) ceiling = c;
            return Math.Max(1, Math.Min(Math.Min(MaxDegreeOfParallelism, Environment.ProcessorCount) - 1, ceiling));
        }
    }

    /// <summary>
    /// When true, the grain-size-gated <see cref="ParallelForOrSerial(int,int,long,System.Action{int})"/>
    /// helpers run serially regardless of work size. This is for the order-dependent reduction/
    /// accumulation kernels routed through these helpers, whose multi-threaded partial-sum
    /// combination is non-deterministic in floating point (thread-completion order). GEMM/conv use
    /// their own parallel paths and are unaffected, so enabling this keeps those fast while making
    /// reductions bit-reproducible. Default false (full speed); test harnesses that assert on exact
    /// training trajectories set it true alongside <see cref="BlasProvider.SetDeterministicMode"/>.
    /// </summary>
    public static bool DeterministicReductions
    {
        get => Engines.Compilation.ModelCompilationPolicy.Current?.Deterministic ?? s_deterministicReductions;
        set => s_deterministicReductions = value;
    }

    private static volatile bool s_deterministicReductions;

    /// <summary>
    /// Gets or sets whether SIMD (Single Instruction, Multiple Data) operations are enabled.
    /// </summary>
    /// <remarks>
    /// SIMD allows processing multiple data elements with a single instruction,
    /// significantly speeding up vector and matrix operations on supported hardware.
    /// </remarks>
    public static bool EnableSimd { get; set; } = true;

    /// <summary>
    /// Gets or sets the minimum array length before parallelization is applied.
    /// </summary>
    /// <remarks>
    /// For small arrays, the overhead of parallelization may exceed the benefits.
    /// Operations on arrays smaller than this threshold will run sequentially.
    /// </remarks>
    public static int ParallelThreshold { get; set; } = 50000;

    /// <summary>
    /// Elements per parallel chunk for elementwise kernels (add, subtract, multiply, divide, activations).
    /// </summary>
    /// <remarks>
    /// 32,768, the grain libtorch uses (<c>at::internal::GRAIN_SIZE</c>). The previous per-op grains of
    /// 250K-500K elements put a 1M-element float subtract on two threads: 86 µs against libtorch's 26 µs
    /// in the same process; at 32K it takes 25 µs. Smaller grains (16K) measured far slower again.
    /// </remarks>
    public const int ElementwiseGrainSize = 32 * 1024;

    /// <summary>
    /// The grain in effect: <see cref="ElementwiseGrainSize"/> unless AIDOTNET_ELEMENTWISE_GRAIN sets a positive value.
    /// The one knob for every elementwise split (CpuEngine.ElementwiseChunks reads it too).
    /// </summary>
    internal static int ElementwiseGrain => CpuParallelOptions.ElementwiseGrain ?? ElementwiseGrainSize;

    /// <summary>Number of chunks to split an elementwise kernel of <paramref name="length"/> elements into.</summary>
    internal static int ElementwiseChunkCount(int length)
        => Math.Min(MaxDegreeOfParallelism, Math.Max(1, length / ElementwiseGrain));

    /// <summary>
    /// How long a pool worker keeps spinning for the next parallel operation before it parks.
    /// </summary>
    /// <remarks>
    /// <para>Default 200 ms, the block time OpenMP (and therefore libtorch) uses: after a parallel
    /// operation the workers keep spinning for the next one, so calls a few milliseconds apart do not pay
    /// an operating-system wake-up (measured 125-147 µs -> 12-15 µs for a 1M-element op after a 1-5 ms
    /// pause). The cost is CPU time while the pool is idle inside the window, as with libtorch. Set a
    /// shorter window (or zero) to favour idle CPU over latency, e.g. when sharing the machine with
    /// another runtime that also spins.</para>
    /// <para>The spin yields its core periodically and is skipped when the previous operation already
    /// used every core. <see cref="TimeSpan.Zero"/> parks immediately. The
    /// <c>AIDOTNET_PPE_WARMWINDOW_US</c> environment variable sets the initial value in microseconds.</para>
    /// </remarks>
    public static TimeSpan WorkerSpinTime
    {
        get => PersistentParallelExecutor.WarmWindow;
        set => PersistentParallelExecutor.WarmWindow = value;
    }

    /// <summary>
    /// Gets or sets whether AVX2 hardware gather instructions are used for strided memory access.
    /// </summary>
    /// <remarks>
    /// AVX2 VGATHERDPS/VPGATHERDD can gather 8 floats in a single instruction using an index vector.
    /// This provides significant speedup for wavelet transforms, FFT butterfly patterns, and
    /// interleaved channel separation. However, some AMD processors (pre-Zen 3) have slow
    /// gather implementations that can be slower than scalar loops. Set to false to force
    /// scalar fallback on such hardware.
    /// </remarks>
    public static bool EnableAvx2Gather { get; set; } = true;

    /// <summary>
    /// The minimum chunk size for parallel operations.
    /// </summary>
    /// <remarks>
    /// This ensures each parallel task processes at least this many elements
    /// to avoid excessive task creation overhead.
    /// </remarks>
    public const int MinChunkSize = 8192;

    /// <summary>
    /// Thread-local flag: true while the calling thread is executing a body
    /// dispatched by one of this class's parallel loops. Nested parallel calls
    /// inspect it and run serially.
    /// </summary>
    /// <remarks>
    /// <b>Why this exists (nested-parallelism deadlock):</b> several kernels run
    /// an outer <see cref="ParallelForOrSerial(int,int,long,Action{int})"/> and,
    /// inside each iteration, call another parallel primitive — e.g. the float
    /// <c>ScaledDotProductAttention</c> parallelizes over batch·heads and each head
    /// runs a (multi-threaded) BlasManaged GEMM. Without this guard the outer
    /// workers occupy every ThreadPool thread and then block waiting on the inner
    /// loop's tasks, which can't get a thread to run on. The pool only recovers by
    /// slowly injecting new threads (~1/500ms), so the op crawls for minutes. The
    /// double SDPA path avoided this by hand-calling a sequential inner kernel; this
    /// guard generalizes that: once inside a parallel region, nested parallel loops
    /// collapse to serial automatically.
    /// </remarks>
    [ThreadStatic]
    private static bool _inParallelRegion;

    /// <summary>
    /// True when the calling thread is already running inside a parallel region
    /// dispatched by this class. Raw <c>Parallel.For</c> sites (e.g. the BlasManaged
    /// GEMM strategies) consult this to fall back to a serial loop when nested,
    /// preventing ThreadPool starvation. See <see cref="EnterParallelRegion"/>.
    /// </summary>
    public static bool IsInParallelRegion => _inParallelRegion;

    /// <summary>
    /// Marks the calling thread as inside a parallel region until the returned
    /// scope is disposed, restoring the prior value on dispose. Wrap the body of
    /// any <c>Parallel.For</c> worker with this so nested parallel calls serialize.
    /// </summary>
    internal static ParallelRegionScope EnterParallelRegion() => new ParallelRegionScope(true);

    /// <summary>
    /// RAII scope toggling <see cref="IsInParallelRegion"/>. Struct (no allocation);
    /// restores the previous value on <see cref="Dispose"/> so it nests correctly.
    /// </summary>
    internal readonly struct ParallelRegionScope : IDisposable
    {
        private readonly bool _previous;
        internal ParallelRegionScope(bool entering)
        {
            _previous = _inParallelRegion;
            _inParallelRegion = entering;
        }
        public void Dispose() => _inParallelRegion = _previous;
    }

    /// <summary>
    /// Executes a parallel for loop with chunked iterations.
    /// </summary>
    /// <param name="length">Total number of elements to process.</param>
    /// <param name="minChunkSize">Minimum elements per chunk.</param>
    /// <param name="action">Action to execute for each chunk (start index, count).</param>
    /// <remarks>
    /// <b>For Beginners:</b> This method divides work into chunks and processes
    /// them in parallel across available CPU cores for better performance.
    /// </remarks>
    public static void ParallelForChunks(int length, int minChunkSize, Action<int, int> action)
    {
        if (length <= 0)
            return;

        if (action is null)
            throw new ArgumentNullException(nameof(action));

        int maxDegree = MaxDegreeOfParallelism;
        // Nested call (already inside a parallel region) → serial, to avoid
        // ThreadPool starvation. See _inParallelRegion.
        if (maxDegree <= 1 || length <= minChunkSize || _inParallelRegion)
        {
            // Single-threaded execution
            action(0, length);
            return;
        }

        // Calculate number of chunks based on length and min chunk size
        int numChunks = Math.Min(maxDegree, (length + minChunkSize - 1) / minChunkSize);
        if (numChunks <= 1)
        {
            action(0, length);
            return;
        }

        int chunkSize = (length + numChunks - 1) / numChunks;

        // Persistent-pool dispatch: the benchmark-proven winner (ParallelPrimitiveBench)
        // over both raw Parallel.For and the since-removed cooperative-scheduler path — parked
        // workers wake with near-zero latency (adaptive keep-warm, PR #762). Disjoint
        // [start,count) chunks ⇒ bit-identical to Parallel.For. The A/B / kill-switch
        // (AIDOTNET_COOP_POOL=0 → raw Parallel.For) now lives in ONE place inside
        // PersistentParallelExecutor.Execute, so this call site has a single path.
        PersistentParallelExecutor.Instance.Execute(numChunks, i =>
        {
            using var _region = EnterParallelRegion();
            int start = i * chunkSize;
            int count = Math.Min(chunkSize, length - start);
            if (count > 0) action(start, count);
        });
    }

    /// <summary>
    /// Runs <paramref name="body"/> for each <c>p</c> in <c>[0, count)</c> across
    /// threads — but serially when the calling thread is already inside a parallel
    /// region (<see cref="IsInParallelRegion"/>) or parallelism is pinned off.
    /// Each parallel worker marks itself in-region so its own nested loops serialize.
    /// </summary>
    /// <remarks>
    /// For the BlasManaged GEMM strategies, which partition a fixed work count
    /// (<c>procs</c>) and always want all of it parallel at the top level, but must
    /// collapse to serial when invoked from inside another parallel loop (e.g. the
    /// per-head GEMM in float ScaledDotProductAttention) to avoid ThreadPool
    /// starvation. Unlike <see cref="ParallelForOrSerial(int,int,long,Action{int})"/>
    /// there is no grain-size gate — the caller has already decided this work is
    /// worth parallelizing.
    /// </remarks>
    /// <param name="count">Number of partitions / iterations.</param>
    /// <param name="body">Body invoked with each partition index.</param>
    [MethodImpl(Hot)]
    public static void ParallelForRegion(int count, Action<int> body)
    {
        if (count <= 0) return;
        if (body is null) throw new ArgumentNullException(nameof(body));
        if (count == 1 || MaxDegreeOfParallelism <= 1 || _inParallelRegion)
        {
            for (int p = 0; p < count; p++) body(p);
            return;
        }
        // Route off raw Parallel.For (the .NET ThreadPool — per-call task/range allocation +
        // LowLevelLifoSemaphore park/wakeup, the per-op dispatch overhead that shows as
        // Parallel.ForWorker in the leaf profile) onto the low-latency cooperative pool, exactly
        // as ParallelForOrSerial does (PR #531/#688). The caller already chose `count` partitions
        // (disjoint-write GEMM tiles), so cooperative chunking is bit-identical to Parallel.For.
        // The A/B / kill-switch fallback (AIDOTNET_COOP_POOL=0) lives inside Execute.
        PersistentParallelExecutor.Instance.Execute(count, p =>
        {
            using var _region = EnterParallelRegion();
            body(p);
        });
    }

    /// <summary>
    /// High-performance parallel execution using pre-spawned worker threads.
    /// Near-zero dispatch overhead — threads are already idle and wake instantly.
    /// Mimics libtorch's OpenMP thread pool pattern for maximum throughput.
    /// </summary>
    /// <param name="numChunks">Number of chunks to process in parallel.</param>
    /// <param name="action">Action receiving chunk index (0..numChunks-1).</param>
    public static void LightweightParallel(int numChunks, Action<int> action)
    {
        PersistentParallelExecutor.Instance.Execute(numChunks, action);
    }

    /// <summary>
    /// Grain-size-aware variant: forwards to
    /// <see cref="PersistentParallelExecutor.Execute(int, long, Action{int})"/>
    /// so callers that know their op's elementwise work can engage
    /// PyTorch-style serial-fallback below
    /// <see cref="PersistentParallelExecutor.DefaultSerialGrainSize"/>.
    /// Issue #319 follow-up to PR #316: kernels that pass a real
    /// totalWork value skip dispatch overhead on small ops.
    /// </summary>
    /// <param name="numChunks">Number of chunks to process in parallel.</param>
    /// <param name="totalWork">Total elementwise work the action will
    /// perform across all chunks combined.</param>
    /// <param name="action">Action receiving chunk index (0..numChunks-1).</param>
    public static void LightweightParallel(int numChunks, long totalWork, Action<int> action)
    {
        PersistentParallelExecutor.Instance.Execute(numChunks, totalWork, action);
    }

    /// <summary>
    /// Per-call max-degree-of-parallelism variant. <paramref name="maxDop"/> &lt;= 0 uses the global
    /// <see cref="MaxDegreeOfParallelism"/>; a positive value caps THIS dispatch (bounded by the
    /// global). The lightweight-pool drop-in for a <c>Parallel.For</c> whose <c>ParallelOptions</c>
    /// pin <c>MaxDegreeOfParallelism</c> per call — e.g. the SpMM row loop, which already pre-decides
    /// serial vs parallel and passes a pinned thread count.
    /// </summary>
    /// <param name="numChunks">Number of work items (e.g. rows) to distribute across participants.</param>
    /// <param name="maxDop">Per-call participant cap; &lt;= 0 uses the global setting.</param>
    /// <param name="action">Action receiving each work-item index (0..numChunks-1).</param>
    public static void LightweightParallel(int numChunks, int maxDop, Action<int> action)
    {
        PersistentParallelExecutor.Instance.Execute(numChunks, maxDop, action);
    }

    /// <summary>
    /// Thread-local-state variant — the persistent-pool drop-in for
    /// <c>Parallel.For&lt;TLocal&gt;(from, to, localInit, body, localFinally)</c>. Each participant
    /// (main + each woken worker) gets ONE <typeparamref name="TLocal"/> from
    /// <paramref name="localInit"/>, reuses it across the strided run of chunks it owns, then disposes
    /// it once via <paramref name="localFinally"/> — so a per-worker rented buffer (e.g. an im2col
    /// packing panel) is rented/returned once per participant, not per chunk. <paramref name="maxDop"/>
    /// &lt;= 0 uses the global <see cref="MaxDegreeOfParallelism"/>.
    /// </summary>
    public static void LightweightParallel<TLocal>(int numChunks, int maxDop,
        Func<TLocal> localInit, Action<int, TLocal> body, Action<TLocal> localFinally)
    {
        PersistentParallelExecutor.Instance.Execute(numChunks, maxDop, localInit, body, localFinally);
    }

    /// <summary>
    /// Runs a small fixed set of INDEPENDENT actions in parallel on the persistent worker pool —
    /// the lightweight drop-in for <see cref="System.Threading.Tasks.Parallel.Invoke(Action[])"/>.
    /// For 0/1 actions (or when parallelism is pinned off / already inside a parallel region) it runs
    /// them inline. Intended for a flat, fixed handful of tasks (e.g. two independent backward passes);
    /// NOT for recursive/nested fork-join, which a fixed-worker pool serializes by design — keep those
    /// on the TPL or restructure to iterative chunking.
    /// </summary>
    [MethodImpl(Hot)]
    public static void LightweightInvoke(params Action[] actions)
    {
        if (actions is null) throw new ArgumentNullException(nameof(actions));
        int n = actions.Length;
        if (n == 0) return;
        if (n == 1 || MaxDegreeOfParallelism <= 1 || _inParallelRegion)
        {
            Exception? first = null;
            for (int i = 0; i < n; i++)
            {
                try { actions[i](); }
                catch (Exception ex) { first ??= ex; }
            }
            if (first is not null) throw first;
            return;
        }
        PersistentParallelExecutor.Instance.Execute(n, i =>
        {
            using var _region = EnterParallelRegion();
            actions[i]();
        });
    }

    /// <summary>
    /// Grain-size-aware drop-in for <see cref="System.Threading.Tasks.Parallel.For(int, int, Action{int})"/>.
    /// When <paramref name="totalWork"/> is below
    /// <see cref="PersistentParallelExecutor.DefaultSerialGrainSize"/>,
    /// runs the body inline on the calling thread — no ThreadPool
    /// dispatch, no <c>LowLevelLifoSemaphore</c> wait. Above the
    /// threshold, falls through to <c>Parallel.For</c>.
    ///
    /// <para>Issue #319 background: the original profile showed 42.59%
    /// of ViT-Base CPU train wall-clock in
    /// <c>LowLevelLifoSemaphore.WaitForSignal</c> — that's the .NET
    /// ThreadPool primitive used by every <c>Parallel.For</c> call.
    /// Hundreds of small-op call sites in <c>CpuEngine</c> dispatch
    /// to <c>Parallel.For</c> unconditionally even when the work is
    /// smaller than the dispatch overhead itself. This helper is the
    /// migration vehicle: each call site swaps
    /// <c>Parallel.For(0, n, body)</c> for
    /// <c>ParallelForOrSerial(0, n, totalWork, body)</c> and the
    /// JIT eliminates the dispatch on workloads below threshold.</para>
    /// </summary>
    /// <param name="fromInclusive">First index, inclusive.</param>
    /// <param name="toExclusive">One past last index, exclusive.</param>
    /// <param name="totalWork">Total elementwise work the body will
    /// perform across all iterations combined.</param>
    /// <param name="body">Iteration body — same shape as
    /// <c>Parallel.For</c>'s <c>Action&lt;int&gt;</c>.</param>
    /// <param name="deterministicSafe">When <see langword="true"/>, this loop is
    /// exempt from the <see cref="DeterministicReductions"/> serial-forcing gate: the
    /// caller guarantees its parallelism is bit-reproducible regardless of thread count
    /// (disjoint-write output tiles where each element's reduction is done by a single
    /// thread in fixed order — e.g. GEMM M/N-tile splits, see
    /// <c>DeterministicParallelGemmContractTests</c>). Order-dependent reduction/
    /// accumulation kernels leave this <see langword="false"/> so deterministic mode
    /// serializes them for reproducibility.</param>
    public static void ParallelForOrSerial(int fromInclusive, int toExclusive, long totalWork, Action<int> body, bool deterministicSafe = false)
        => ParallelForOrSerial(
            fromInclusive,
            toExclusive,
            totalWork,
            body,
            MaxDegreeOfParallelism,
            deterministicSafe);

    /// <summary>
    /// Grain-size-aware parallel loop with a per-dispatch degree cap. The process-wide cap still
    /// wins, so a global single-thread setting cannot be overridden by a tuned kernel plan.
    /// </summary>
    [MethodImpl(Hot)]
    public static void ParallelForOrSerial(
        int fromInclusive,
        int toExclusive,
        long totalWork,
        Action<int> body,
        int maximumDegreeOfParallelism,
        bool deterministicSafe = false)
    {
        if (toExclusive <= fromInclusive) return;
        if (maximumDegreeOfParallelism <= 0)
            throw new ArgumentOutOfRangeException(nameof(maximumDegreeOfParallelism));
        // Honor the class-level MaxDegreeOfParallelism contract: if the user has
        // pinned to 1 thread, run serial regardless of work size. Same
        // pattern as ParallelForChunks (line 84) and the legacy LightweightParallel
        // code path. Snapshot BOTH gating values once so a concurrent setter
        // mid-call can't toggle us between the serial and parallel paths.
        if (!TryPlanIndependentDispatch(toExclusive - fromInclusive, totalWork, maximumDegreeOfParallelism,
                deterministicSafe, out int chunks, out int maxDegree))
        {
            // Match Parallel.For's exception semantics: capture
            // first thrown exception, finish remaining iterations,
            // re-throw at end. Parallel.For uses
            // AggregateException — for serial-mode we re-throw the
            // raw first exception (consistent with the
            // PersistentParallelExecutor.Execute serial path).
            Exception? firstException = null;
            for (int i = fromInclusive; i < toExclusive; i++)
            {
                try { body(i); }
                catch (Exception ex) { firstException ??= ex; }
            }
            if (firstException is not null) throw firstException;
            return;
        }

        DispatchChunks(fromInclusive, toExclusive - fromInclusive, chunks, maxDegree, body);
    }

    /// <summary>
    /// The dispatch decision of <see cref="ParallelForOrSerial(int, int, long, Action{int}, int, bool)"/>, without the
    /// dispatch: false when the loop runs serially on the calling thread (one thread allowed, deterministic mode for a
    /// loop that is not <paramref name="deterministicSafe"/>, already inside a parallel region, one iteration, or too
    /// little work); otherwise the number of pool chunks and the degree cap to pass to
    /// <see cref="PersistentParallelExecutor.Execute(int, int, Action{int})"/>. The global degree is read once.
    /// Callers that cache their chunk body (no per-call closure) plan here and dispatch themselves.
    /// </summary>
    internal static bool TryPlanIndependentDispatch(int count, long totalWork, int maximumDegreeOfParallelism,
        bool deterministicSafe, out int chunks, out int maxDegree)
    {
        chunks = 0;
        maxDegree = Math.Min(MaxDegreeOfParallelism, maximumDegreeOfParallelism);
        // DeterministicReductions forces order-dependent reductions serial for
        // bit-reproducibility; deterministicSafe callers stay parallel (they're already
        // reproducible across thread counts) so deterministic mode doesn't lose GEMM
        // parallelism — the whole point of Lever A (deterministic AND parallel).
        bool deterministic = DeterministicReductions && !deterministicSafe;
        // _inParallelRegion: a nested call (this thread is already a parallel
        // worker) runs serial to avoid ThreadPool starvation. See its docs.
        // (toExclusive - fromInclusive) <= 1: a single-iteration loop must run
        // INLINE on the calling thread, NOT via the parallel pool — the parallel
        // path wraps the body in EnterParallelRegion(), which sets _inParallelRegion
        // and makes any parallel op the body itself invokes serialize (nested-
        // parallelism avoidance). There is no parallelism to gain from one iteration,
        // and entering a region throttles the body's inner parallel work. This was the
        // root cause of Conv2DBackwardInput having ~0 thread scaling at batch=1 (its
        // 1-iteration batch loop forced the inner GEMM + col2im serial) — the dominant
        // serial fraction of foundation-scale diffusion training. ParallelForRegion
        // already special-cases count==1; this brings ParallelForOrSerial in line.
        if (maxDegree <= 1 || deterministic || _inParallelRegion
            || count <= 1
            || totalWork < PersistentParallelExecutor.DefaultSerialGrainSize)
            return false;

        // PR #531: route the general parallel-op path off raw Parallel.For (the .NET
        // ThreadPool — high dispatch latency + per-call task/range allocation, and the
        // LowLevelLifoSemaphore park/wakeup that dominated the small-op trace) onto the
        // low-latency cooperative pool. The scheduler's fixed worker set + caller-
        // participation gives cheaper dispatch (15x less allocation, lower median/p95 —
        // PR #531 bench) and no oversubscription under concurrent inference; it serializes
        // concurrent callers' chunks cooperatively rather than spawning per-call threads.
        // Disjoint-iteration safety is the SAME contract Parallel.For already requires of
        // its callers (this is the Action overload — each iteration writes its own output,
        // no cross-iteration reduction — so chunking is bit-identical to Parallel.For).
        // Default-on (validated across the full test suite); the A/B / kill-switch fallback
        // to Parallel.For (AIDOTNET_COOP_POOL=0)
        // now lives in ONE place inside PersistentParallelExecutor.Execute.
        // Scale the chunk count with the work, not blindly to maxDegree. Waking all
        // cores-1 workers (plus the participating caller) for a small memory-bound op
        // oversubscribes the box — the OS preempts active workers and a stolen chunk
        // stalls the caller's join, which is the entire p95 tail (PR #531 sweep: at the
        // 64K-relu shape, 8 active threads → p95 29.6us beating Parallel.For's 32.6us,
        // while 31 → 224us). One chunk per ~16K work units gives each chunk enough to
        // amortize dispatch, caps active threads for small ops, and still fans a large
        // compute-bound op out to maxDegree. The pool keeps cores-1 workers parked; only
        // `chunks` of them wake per dispatch.
        const long workPerChunk = 8 * 1024;
        int byWork = (int)Math.Min(count, Math.Max(1, totalWork / workPerChunk));
        // Up to ChunksPerParticipant chunks a thread, so a participant that runs slower (an efficiency core, a
        // hyper-thread sharing its core, a thread another process preempts) leaves chunks the others take: a
        // participant done with its own set takes the unstarted chunks of the rest. One chunk a thread gave nothing to
        // take, and the slowest thread set the time (a [4096, 4096] row sum 0.72 ms at 28 threads, 0.49 ms with four).
        // The number of threads woken is unchanged: it is still the chunk count capped at maxDegree.
        chunks = (int)Math.Min((long)maxDegree * ChunksPerParticipant, byWork);
        // Chunks beyond that only add per-chunk overhead and an uneven tail: on 128 logical CPUs (32 workers) a
        // 256-head attention forward split 128 ways took 84-90 us vs 50 us split 33 ways, before participants took
        // each other's chunks. AIDOTNET_PFOS_CHUNK_CAP=0 disables the cap.
        if (s_capChunksAtParticipants)
            chunks = Math.Min(chunks, (PersistentParallelExecutor.Instance.WorkerCount + 1) * ChunksPerParticipant);
        return true;
    }

    // Chunks per participant of a ParallelForOrSerial dispatch (see TryPlanIndependentDispatch).
    private const int ChunksPerParticipant = 4;

    // The pool dispatch, apart from the serial path above so a serial call does not allocate the closure.
    private static void DispatchChunks(int from, int count, int chunks, int maxDegree, Action<int> body)
    {
        PersistentParallelExecutor.Instance.Execute(chunks, maxDegree, [MethodImpl(Hot)] (chunk) =>
        {
            using var _region = EnterParallelRegion();
            int cs = from + (int)((long)chunk * count / chunks);
            int ce = from + (int)((long)(chunk + 1) * count / chunks);
            for (int i = cs; i < ce; i++) body(i);
        });
    }

    /// <summary>
    /// The deterministic-safe Action loop's dispatch with one disposable local per joined
    /// participant. Iterations must write disjoint destinations and perform no cross-iteration
    /// reduction. The public reduction-local overload retains its existing deterministic gate.
    /// </summary>
    [MethodImpl(Hot)]
    internal static void ParallelForIndependentWithLocal<TLocal>(
        int fromInclusive, int toExclusive, long totalWork,
        Func<TLocal> localInit, Action<int, TLocal> body, Action<TLocal> localFinally)
        => ParallelForIndependentWithLocal(fromInclusive, toExclusive, totalWork, localInit, body, localFinally, int.MaxValue);

    [MethodImpl(Hot)]
    internal static void ParallelForIndependentWithLocal<TLocal>(
        int fromInclusive, int toExclusive, long totalWork,
        Func<TLocal> localInit, Action<int, TLocal> body, Action<TLocal> localFinally,
        int maximumDegreeOfParallelism)
    {
        if (toExclusive <= fromInclusive) return;
        int globalMaximum = MaxDegreeOfParallelism;
        if (globalMaximum <= 0) throw new ArgumentOutOfRangeException(nameof(MaxDegreeOfParallelism));
        if (maximumDegreeOfParallelism <= 0) throw new ArgumentOutOfRangeException(nameof(maximumDegreeOfParallelism));
        int maxDegree = Math.Min(globalMaximum, maximumDegreeOfParallelism);
        if (maxDegree <= 1 || _inParallelRegion
            || (toExclusive - fromInclusive) <= 1
            || totalWork < PersistentParallelExecutor.DefaultSerialGrainSize)
        {
            TLocal local = localInit();
            Exception? firstException = null;
            try
            {
                for (int i = fromInclusive; i < toExclusive; i++)
                {
                    try { body(i, local); }
                    catch (Exception ex) { firstException ??= ex; }
                }
            }
            finally
            {
                try { localFinally(local); }
                catch (Exception ex) { firstException ??= ex; }
            }
            if (firstException is not null) throw firstException;
            return;
        }

        // Keep the deterministic-safe Action overload's grain size, participant cap and
        // contiguous chunk boundaries. The executor owns each local across all that
        // participant's chunks and returns it before the dispatch joins (also on failure).
        int count = toExclusive - fromInclusive;
        const long workPerChunk = 8 * 1024;
        int byWork = (int)Math.Min(count, Math.Max(1, totalWork / workPerChunk));
        int chunks = Math.Min(maxDegree, byWork);
        if (s_capChunksAtParticipants)
            chunks = Math.Min(chunks, PersistentParallelExecutor.Instance.WorkerCount + 1);
        int from = fromInclusive;
        PersistentParallelExecutor.Instance.Execute(chunks, maxDegree, localInit,
            [MethodImpl(Hot)] (chunk, local) =>
            {
                using var _region = EnterParallelRegion();
                int cs = from + (int)((long)chunk * count / chunks);
                int ce = from + (int)((long)(chunk + 1) * count / chunks);
                for (int i = cs; i < ce; i++) body(i, local);
            }, localFinally);
    }

    /// <summary>
    /// Route <see cref="ParallelForOrSerial(int,int,long,Action{int},bool)"/>'s parallel
    /// path through the low-latency persistent worker pool (<see cref="PersistentParallelExecutor"/>)
    /// instead of <see cref="System.Threading.Tasks.Parallel.For(int,int,Action{int})"/>. Cheaper
    /// dispatch (≈15× less per-call allocation, lower median/p95 — the pool's fixed worker set
    /// + caller-participation avoids the .NET ThreadPool's per-call task/range state and
    /// park/wakeup) with no oversubscription under concurrent inference.
    ///
    /// <para>Default <c>true</c>. Gates BOTH the Action and the reduction-style <c>TLocal</c>
    /// dispatch paths (PR #762 routed the <c>TLocal</c> reduction overload onto the pool too);
    /// disjoint-write iterations mean the result is bit-identical to <c>Parallel.For</c> regardless
    /// of chunk scheduling, and per-participant reduction merges in the same nondeterministic order
    /// <c>Parallel.For&lt;TLocal&gt;</c> already used (bit-reproducibility is a separate concern
    /// handled by <see cref="DeterministicReductions"/>, which forces serial). The switch is now
    /// read in ONE place — inside <see cref="PersistentParallelExecutor"/>'s dispatch — so every
    /// call site has a single code path. Set <c>false</c> to fall back to <c>Parallel.For</c>
    /// (e.g. to avoid the pool's dedicated worker threads in a thread-count-sensitive host,
    /// or to A/B benchmark the pool against the .NET ThreadPool).</para>
    /// </summary>
    private static bool s_capChunksAtParticipants => CpuParallelOptions.CapChunksAtParticipants;

    public static bool UseCooperativePool // the deprecated AIDOTNET_COOP_POOL=0 forces raw Parallel.For for A/B
    {
        get => CpuParallelOptions.CooperativePoolOption.Value;
        set => CpuParallelOptions.CooperativePoolOption.Set(value);
    }

    /// <summary>
    /// Grain-size-aware drop-in for the localInit/localFinally overload of
    /// <see cref="System.Threading.Tasks.Parallel.For{TLocal}(int, int, Func{TLocal}, Func{int, System.Threading.Tasks.ParallelLoopState, TLocal, TLocal}, Action{TLocal})"/>.
    /// When <paramref name="totalWork"/> is below
    /// <see cref="PersistentParallelExecutor.DefaultSerialGrainSize"/>,
    /// runs the body inline on the calling thread with a single
    /// thread-local accumulator that's seeded by <paramref name="localInit"/>
    /// before the loop and finalised by <paramref name="localFinally"/> after.
    /// Above the threshold, dispatches through the persistent worker pool's
    /// reducing <see cref="PersistentParallelExecutor.Execute{TLocal}(int,int,Func{TLocal},Func{int,TLocal,TLocal},Action{TLocal})"/>
    /// overload (PR #762), which falls back to <c>Parallel.For</c>'s per-task-local
    /// overload only when the pool is disabled (<see cref="UseCooperativePool"/>).
    ///
    /// <para>Issue #319 follow-up: closes the gap for kernels that build
    /// per-thread accumulators (cross-entropy loss, BatchNorm reductions,
    /// random-fill primitives) — these previously stayed on raw <c>Parallel.For</c>
    /// because the existing helper only had the <c>Action&lt;int&gt;</c>
    /// signature. The serial-path <paramref name="localFinally"/> still runs
    /// once, so callers that aggregate per-task results into a shared field
    /// behave identically (a single thread accumulates everything inline).</para>
    /// </summary>
    /// <typeparam name="TLocal">Type of the per-task-local accumulator.</typeparam>
    /// <param name="fromInclusive">First index, inclusive.</param>
    /// <param name="toExclusive">One past last index, exclusive.</param>
    /// <param name="totalWork">Total elementwise work the body will
    /// perform across all iterations combined.</param>
    /// <param name="localInit">Factory producing the initial per-task local.</param>
    /// <param name="body">Iteration body — same shape as
    /// <c>Parallel.For</c>'s <c>Func&lt;int, ParallelLoopState, TLocal, TLocal&gt;</c>.</param>
    /// <param name="localFinally">Action invoked once per task with the final
    /// per-task local — typically merges the local into a shared accumulator.</param>
    [MethodImpl(Hot)]
    public static void ParallelForOrSerial<TLocal>(
        int fromInclusive,
        int toExclusive,
        long totalWork,
        Func<TLocal> localInit,
        Func<int, System.Threading.Tasks.ParallelLoopState, TLocal, TLocal> body,
        Action<TLocal> localFinally)
    {
        if (toExclusive <= fromInclusive) return;
        // Honor the class-level MaxDegreeOfParallelism contract: pinning to 1
        // forces serial regardless of work size (same as the Action<int>
        // overload above). Snapshot both gating values once for consistency.
        int maxDegree = MaxDegreeOfParallelism;
        bool deterministic = DeterministicReductions;
        // _inParallelRegion: nested call → serial (avoids ThreadPool starvation).
        if (maxDegree <= 1 || deterministic || _inParallelRegion
            || totalWork < PersistentParallelExecutor.DefaultSerialGrainSize)
        {
            // Serial fast path: one local accumulator, no
            // ParallelLoopState (Stop/Break never fire serial-side).
            // Match Parallel.For's exception semantics: capture
            // first thrown exception, finish remaining iterations,
            // re-throw at end via raw exception (consistent with
            // PersistentParallelExecutor.Execute serial path).
            //
            // ParallelLoopState is sealed with no public constructor,
            // so we pass null. The body must tolerate it — same
            // contract that PersistentParallelExecutor's serial path
            // already imposes on its non-localInit body shape.
            TLocal local = localInit();
            Exception? firstException = null;
            for (int i = fromInclusive; i < toExclusive; i++)
            {
                try { local = body(i, null!, local); }
                catch (Exception ex) { firstException ??= ex; }
            }
            try { localFinally(local); }
            catch (Exception ex) { firstException ??= ex; }
            if (firstException is not null) throw firstException;
            return;
        }
        // Route the reduction overload's parallel path onto the persistent worker pool
        // (PR #762 consolidation), matching the Action overload above — same low-latency
        // dispatch, same disjoint chunking. Each pool chunk owns a contiguous index
        // sub-range and threads its per-participant accumulator through reduceBody, then
        // localFinally merges once per participant (identical merge semantics to
        // Parallel.For<TLocal>, whose per-task localFinally also runs in nondeterministic
        // order — DeterministicReductions already forced the serial path above when
        // bit-reproducibility is required). The A/B / kill-switch fallback to Parallel.For
        // (AIDOTNET_COOP_POOL=0) lives in ONE place inside PersistentParallelExecutor.
        int count = toExclusive - fromInclusive;
        // Same work-scaled chunk count as the Action overload: one chunk per ~8K work
        // units, capped at maxDegree, so a small reduction doesn't oversubscribe.
        const long workPerChunk = 8 * 1024;
        int byWork = (int)Math.Min(count, Math.Max(1, totalWork / workPerChunk));
        int chunks = Math.Min(maxDegree, byWork);
        // The pool hands chunks out round-robin with no stealing, so chunks beyond its participants (workers + the
        // caller) only add per-chunk overhead and an uneven tail: on 128 logical CPUs (32 workers) a 256-head
        // attention forward split 128 ways took 84-90 us vs 50 us split 33 ways. AIDOTNET_PFOS_CHUNK_CAP=0 disables.
        if (s_capChunksAtParticipants)
            chunks = Math.Min(chunks, PersistentParallelExecutor.Instance.WorkerCount + 1);
        int from = fromInclusive;
        PersistentParallelExecutor.Instance.Execute<TLocal>(
            chunks,
            maxDegree,
            localInit,
            [MethodImpl(Hot)] (chunk, local) =>
            {
                using var _region = EnterParallelRegion();
                int cs = from + (int)((long)chunk * count / chunks);
                int ce = from + (int)((long)(chunk + 1) * count / chunks);
                // ParallelLoopState is null on this path (no Stop/Break) — the serial
                // path above passes null! for the same reason (ParallelLoopState is
                // sealed with no public ctor), so the body contract is unchanged.
                for (int i = cs; i < ce; i++) local = body(i, null!, local);
                return local;
            },
            localFinally);
    }
}
