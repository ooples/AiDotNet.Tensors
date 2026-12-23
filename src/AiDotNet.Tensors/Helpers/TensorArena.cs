using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Arena-style allocator for tensor training loops. Pre-allocates arrays during the first
/// iteration, then reuses them for subsequent iterations — zero allocation, zero GC after warmup.
///
/// <para><b>Why this beats PyTorch:</b> PyTorch CPU tensors use malloc/free per tensor, causing
/// fragmentation and GC pauses. TensorArena eliminates per-tensor allocation after the first
/// iteration by reusing the same arrays via a ring buffer of pooled arrays.</para>
///
/// <para><b>Usage:</b></para>
/// <code>
/// using var arena = TensorArena.Create();
/// for (int epoch = 0; epoch &lt; epochs; epoch++)
/// {
///     arena.Reset(); // Reuse arrays from previous iteration
///     var output = model.Forward(input);  // Allocations come from arena
///     var grads = model.Backward(loss);   // Zero new GC allocations after warmup
/// }
/// </code>
///
/// <para><b>How it works:</b> On first use (warmup), arrays are allocated normally and tracked.
/// On Reset(), the cursor rewinds to 0 — subsequent Rent calls return the same arrays.
/// Arrays are only allocated if the arena doesn't have one of the right size.</para>
///
/// <para><b>Thread safety:</b> Each thread gets its own arena via [ThreadStatic]. No locks.</para>
/// </summary>
public sealed class TensorArena : IDisposable
{
    [ThreadStatic]
    private static TensorArena? _current;

    // Suspension (see Suspend). The thread-static _current says which arena this THREAD last activated; whether the
    // calling code may rent from it is a property of the logical flow, which an await or a parallel work item carries
    // to other threads. So a suspension is recorded in the flow (an AsyncLocal), and it hides every arena that was not
    // activated inside it, on whichever thread the flow runs: the arena it suspended, and an arena a pool thread had
    // active for some other flow. An arena activated inside the suspension (a tape's own arena, a nested Create)
    // stays usable. Suspend never writes _current, so disposing a suspension on another thread can no longer hand
    // that thread this one's arena.
    private static readonly System.Threading.AsyncLocal<SuspendScope?> s_suspension = new();
    // Suspensions not yet disposed, process-wide. While none are, Current skips the AsyncLocal read.
    private static int s_liveSuspensions;
    private static bool AnySuspensionOpen => Volatile.Read(ref s_liveSuspensions) != 0;

    // The only writes to the thread's active arena; instance members (Dispose, Activate, ActivationScope) go through it.
    private static void SetCurrent(TensorArena? arena) => _current = arena;
    // The calling flow's innermost open suspension when this arena last became a thread's _current (Create or
    // Activate); null when it was activated outside any suspension.
    private SuspendScope? _activatedUnder;
    // The thread's _current before this arena was created (even a suspended one): Dispose restores it. _previous is
    // the arena that was usable then, which decides nesting (pooling, boundary carries).
    private readonly TensorArena? _restore;

    /// <summary>
    /// SCRATCH pool: short-lived per-step intermediates. Pool of arrays allocated
    /// during warmup, keyed by (element type, element count). Cursors rewind on
    /// <see cref="Reset"/> so the next iteration reuses these arrays. This is
    /// what every <see cref="TensorAllocator.Rent{T}(int[])"/> call lands in.
    /// </summary>
    private readonly Dictionary<(Type, int), List<Array>> _pool = new();

    /// <summary>
    /// Scratch-pool reuse cursor — how many arrays of each (type, size) have
    /// been handed out since the last <see cref="Reset"/>.
    /// </summary>
    private readonly Dictionary<(Type, int), int> _cursor = new();

    /// <summary>
    /// Reusable scratch buffer for <see cref="Reset"/>'s key snapshot, so the
    /// steady-state reset is allocation-free (the arena's key set is stable
    /// across training iterations). Grown only when the key count rises.
    /// </summary>
    private (Type, int)[]? _resetKeyScratch;

    /// <summary>
    /// PINNED list: long-lived allocations that survive <see cref="Reset"/>.
    /// Model weights (from layer EnsureInitialized), optimizer moment state
    /// (Adam m / v), running BatchNorm statistics, positional embeddings —
    /// anything carried across training steps lives here. Tracked so
    /// <see cref="Dispose"/> can drop references for GC, but the cursor never
    /// rewinds, so Reset can't accidentally hand a pinned array out as scratch
    /// on the next iteration. This eliminates the corruption hazard that
    /// would otherwise happen if model weights and per-step intermediates
    /// shared one cursor: rewinding the cursor would let Rent re-issue the
    /// weight tensor's underlying array as scratch storage.
    /// </summary>
    private readonly List<Array> _pinnedArrays = new();

    // Backing arrays handed out by the tensor RING (TryRentTensor) this
    // lifetime, tracked with their (element type, element count) so Dispose
    // can return them to the cross-arena persistent pool. The ring caches
    // Tensor<T> WRAPPERS in _tensorRing; those are cheap and dropped on
    // Dispose, but their large backing arrays must survive to the next arena.
    private readonly List<(Type Type, int Size, Array Arr)> _ringBackingArrays = new();

    // ---------------------------------------------------------------------
    // Cross-arena PERSISTENT pool (issue #478)
    //
    // The per-instance _pool / ring are dropped on Dispose. Production callers
    // that create + dispose a fresh arena PER training step (e.g.
    // NeuralNetworkBase.TrainWithTape) therefore re-allocate and gen2-collect
    // the entire transient working set (~param-count × sizeof(T), ~1 GB for a
    // paper-scale model) every step — the bottleneck profiled in #478. To make
    // that pattern allocation-free after warmup WITHOUT requiring callers to
    // hold a long-lived arena, Dispose RETURNS large backing arrays to this
    // thread-static pool and allocation RENTS from it first. The next arena on
    // the same thread reuses the buffers instead of asking the GC for new ones.
    //
    // Thread-static: each thread keeps its own pool (no locks, matches the
    // [ThreadStatic] _current contract). Bounded: only arrays at/above
    // PersistThresholdElems, or on the Large Object Heap, are retained (small buffers GC cheaply and would
    // bloat the dictionary), and at most MaxPersistPerSize per (type,size) so
    // a model with many distinct shapes can't grow the pool without bound.
    // ---------------------------------------------------------------------
    [ThreadStatic]
    private static Dictionary<(Type, int), Bucket>? _persistent;

    /// <summary>
    /// One (type, size) bucket plus the arena generation that last touched it.
    /// </summary>
    /// <remarks>
    /// The generation stamp is what makes retention self-limiting ACROSS models.
    /// <see cref="MaxPersistPerSize"/> bounds a single bucket, but nothing bounded the NUMBER of
    /// buckets, and the bucket key is an EXACT (type, element-count) pair — so a process that runs
    /// many distinct shapes accumulated one bucket per shape and released none of them until
    /// <see cref="ClearPersistentPool"/> was called by hand. Every retained buffer is at least
    /// 85 KB (the Large Object Heap threshold, see <see cref="Persists"/>) and there
    /// can be up to <see cref="MaxPersistPerSize"/> of them per bucket, so the ceiling was
    /// shapes × 64 × 256 KB — hundreds of MB of Gen2 for a few dozen shapes.
    /// Measured on AiDotNet's RecurrentGemma finite-difference gradcheck: 11-13 s in a clean
    /// process, past its entire 120 s budget once 29 sibling model tests had filled the pool on the
    /// same thread. Nothing was wrong with the gradcheck; it was paying for buffers no one would
    /// ever rent again.
    /// </remarks>
    private sealed class Bucket
    {
        internal readonly Stack<Array> Arrays = new Stack<Array>(MaxPersistPerSize);

        internal long LastTouchedGeneration;
    }

    /// <summary>
    /// Completed top-level arena lifetimes on this thread. Buckets are stamped with it on every
    /// rent and return, and <see cref="PruneStaleCrossArenaBuckets"/> drops those that have gone
    /// <see cref="MaxIdleGenerations"/> lifetimes without a touch.
    /// </summary>
    [ThreadStatic]
    private static long _arenaGeneration;

    /// <summary>
    /// How many arena lifetimes a bucket may sit untouched before it is dropped.
    /// </summary>
    /// <remarks>
    /// The pool's stated purpose is that "the NEXT arena on the same thread reuses the buffers", so
    /// a bucket untouched for several lifetimes is not serving that purpose — it is holding a
    /// previous model's working set resident. Two preserves steady-state reuse for a train loop that
    /// rents the same shapes every step (touched every generation, so never stale) while releasing a
    /// different model's shapes within two lifetimes. The generation policy decides what is IDLE; a byte budget
    /// (<see cref="TensorPool.ArenaIdleRetentionBytes"/>) then bounds only the idle part. A cap on
    /// ALL retained bytes could not tell "one paper-scale model's ~1 GB working set, which the next
    /// step genuinely wants" apart from "twenty models' leftovers"; a cap on idle bytes never touches
    /// the first (it is active) and still bounds the second. Without it a process alternating two or
    /// more models evicted each one's buffers between its calls and re-allocated (and zeroed) every
    /// intermediate on every call.
    /// </remarks>
    private const long MaxIdleGenerations = 2;

    // Test/diagnostic: counts how many times a large buffer was served from the
    // cross-arena persistent pool (a reuse hit) rather than freshly allocated.
    [ThreadStatic]
    private static long _persistentReuseHits;

    /// <summary>Number of cross-arena persistent-pool reuse hits on this thread
    /// since the last <see cref="ClearPersistentPool"/>. Test-only signal that
    /// large buffers are actually being recycled across arena lifetimes.</summary>
    internal static long PersistentReuseHits => _persistentReuseHits;

    /// <summary>Minimum element count for an array to be worth persisting across
    /// arena lifetimes. 65536 elems = 256 KB (float) / 512 KB (double) — matches
    /// <see cref="TensorAllocator.ArrayPoolThresholdValue"/>'s intent: below this,
    /// allocation/GC is cheap and pooling churns the dictionary for no gain.</summary>
    private const int PersistThresholdElems = 64 * 1024;

    /// <summary>Arrays of at least this many bytes are allocated on the Large Object Heap.</summary>
    private const int LargeObjectHeapThresholdBytes = 85_000;

    /// <summary>
    /// True when a buffer of <paramref name="elementCount"/> elements of <paramref name="type"/> is kept across arena
    /// lifetimes: at or above <see cref="PersistThresholdElems"/>, or whenever it lands on the Large Object Heap. An LOH
    /// array is not cheap to GC: only a gen-2 collection reclaims it, so a per-call inference arena that dropped its
    /// 85-256 KB activations allocated them again on every forward (MobileNetV2 at batch 16: 5.7 MB a forward on the
    /// LOH and a gen-2 GC every ninth call, the gap to torch.compile at that batch, #2561).
    /// </summary>
    /// <summary>True when an arena returns a buffer of <paramref name="elementCount"/> elements to the cross-arena
    /// pool at Dispose, so the next arena reuses it; false when it leaves it to the garbage collector.</summary>
    internal static bool KeepsAcrossArenas<T>(int elementCount) => Persists(typeof(T), elementCount);

    private static bool Persists(Type type, int elementCount)
        => elementCount >= PersistThresholdElems
           || (elementCount >= 1024 && (long)elementCount * ElementBytes(type) >= LargeObjectHeapThresholdBytes);

    /// <summary>Max retained buffers per (type, size). Retention is SELF-LIMITING:
    /// a single arena's Dispose returns exactly as many same-size buffers as the
    /// step actually used, so a shallow model that rents a size once retains one —
    /// raising this cap costs nothing for it. The cap only bites DEEP models: an
    /// N-layer transformer produces N same-shaped hidden-state / gradient tensors
    /// per step (NOT "O(1) per size" as an earlier revision assumed), so with the
    /// old cap of 4 a fresh-arena-per-step trainer dropped N-4 of them on Dispose
    /// and re-allocated them next step — measured as ~2 GB/step of Double[] churn
    /// for an 18-layer VALL-E-X-clone (PerfView, TensorArena.TryRentTensor). 64
    /// covers realistic deep stacks (ViT/GPT-scale) while the returned-count self-
    /// limit keeps the extra retention bounded by the model's own working set,
    /// which already had to be resident during the step.</summary>
    private const int MaxPersistPerSize = 64;

    /// <summary>Bytes per MiB, used to render byte counters in the diagnostic messages.</summary>
    private const double BytesPerMiB = 1024.0 * 1024.0;

    private static Array? RentPersistent(Type type, int elementCount, bool zero = true)
    {
        if (!Persists(type, elementCount)) return null;
        var pool = _persistent;
        if (pool is null) return null;
        if (pool.TryGetValue((type, elementCount), out var bucket) && bucket.Arrays.Count > 0)
        {
            var arr = bucket.Arrays.Pop();
            bucket.LastTouchedGeneration = _arenaGeneration;
            _persistentReuseHits++;
            // Zero the recycled buffer. The arena's previous behaviour allocated
            // every first-use-per-arena buffer via `new T[]`, which the CLR
            // always zeroes — so consumers (e.g. GroupNorm reductions, any op
            // that accumulates into a "fresh" scratch tensor) latently rely on
            // zero-init even on the "uninitialized" ring path. A recycled buffer
            // carries the previous lifetime's bytes, so it MUST be cleared to
            // preserve that contract. This costs the same memset `new T[]` paid
            // anyway — we just skip the allocation + GC. Without this, the
            // cross-arena reuse corrupts those consumers (caught by GroupNorm
            // correctness tests).
            if (zero) ClearLarge(arr);
            HostSync.ClearReleased(arr);   // new owner: no inherited release mark
            return arr;
        }
        return null;
    }

    // Elements per parallel chunk when clearing a recycled buffer (1 MiB of float).
    private const int ParallelClearChunk = 256 * 1024;

    /// <summary>
    /// Zeroes a recycled buffer. Step-sized buffers (a [tokens, vocab] logits tensor is ~200 MB) were cleared with
    /// one serial memset per rent -- ~10% of a CPU LM training step -- so buffers spanning several chunks are cleared
    /// in parallel fixed chunks. Same result, every element zero.
    /// </summary>
    private static void ClearLarge(Array arr)
    {
        int length = arr.Length;
        int chunks = (length + ParallelClearChunk - 1) / ParallelClearChunk;
        if (chunks < 4) { Array.Clear(arr, 0, length); return; }
        CpuParallelSettings.ParallelForOrSerial(0, chunks, length, c =>
        {
            int start = c * ParallelClearChunk;
            Array.Clear(arr, start, Math.Min(ParallelClearChunk, length - start));
        }, deterministicSafe: true);
    }

    private static void ReturnPersistent(Type type, int elementCount, Array arr)
    {
        PooledArrayRecycling.Notify(arr);
        if (!Persists(type, elementCount)) return; // let small (gen-0) buffers GC
        var pool = _persistent ??= new Dictionary<(Type, int), Bucket>();
        var key = (type, elementCount);
        if (!pool.TryGetValue(key, out var bucket))
        {
            bucket = new Bucket();
            pool[key] = bucket;
        }
        bucket.LastTouchedGeneration = _arenaGeneration;
        if (bucket.Arrays.Count < MaxPersistPerSize)
            bucket.Arrays.Push(arr);
        // else: at cap — drop the reference, let GC reclaim (don't hoard).
    }

    /// <summary>
    /// Rents a ZEROED backing array from the cross-arena persistent pool, or
    /// allocates a fresh zeroed one on a pool miss. For LONG-LIVED state that
    /// must outlive the transient per-step arena and be reused across
    /// re-allocations — e.g. a fused optimizer's Adam m/v moment buffers, which
    /// the plan re-creates every time the compiled plan is invalidated (lazy
    /// layer init during warmup). Using the transient arena for these would let
    /// the ring recycle them mid-step (corruption); a plain <c>new T[]</c> per
    /// re-create is the ~2 GB/step Double[] churn PerfView flagged in
    /// <c>ConfigureOptimizerDouble</c>. The persistent pool sits ABOVE the
    /// transient tier: entries survive arena Dispose and are handed back here,
    /// so they pool across re-creations without ever being recycled as scratch.
    /// Return with <see cref="ReturnPersistentBuffer{T}"/> when the state is
    /// discarded (on the next re-configure). Buffers below
    /// gen-0 size (see <see cref="Persists"/>) aren't pooled (they GC cheaply) — a
    /// fresh zeroed array is returned, matching the pooled path's zero-init.
    /// </summary>
    internal static T[] RentPersistentZeroed<T>(int elementCount)
    {
        if (elementCount == 0) return Array.Empty<T>();
        return RentPersistent(typeof(T), elementCount) as T[] ?? new T[elementCount];
    }

    /// <summary>
    /// Returns a buffer previously handed out by <see cref="RentPersistentZeroed{T}"/>
    /// to the cross-arena persistent pool for reuse. No-op for arrays below the
    /// pooling threshold or already at the per-size cap (they GC). The caller
    /// must not touch the array after returning it.
    /// </summary>
    internal static void ReturnPersistentBuffer<T>(T[] arr)
    {
        if (arr is null || arr.Length == 0) return;
        ReturnPersistent(typeof(T), arr.Length, arr);
    }

    // ---------------------------------------------------------------------
    // Boundary-CARRY pool (#1824). Separate from _persistent because carries
    // pool at ANY size (the scratch pool skips < PersistThresholdElems, since
    // small scratch GCs cheaply — but a carried layer boundary is copied EVERY
    // forward, so even a small one must be reused or it re-introduces exactly
    // the per-forward churn the arena exists to eliminate). Keyed by
    // (type, size) and capped at MaxPersistPerSize; a model's set of boundary
    // shapes is small and stable across calls, so this reuses perfectly while
    // staying bounded. Thread-static, matching the [ThreadStatic] pool contract.
    // ---------------------------------------------------------------------
    [ThreadStatic]
    private static Dictionary<(Type, int), Bucket>? _carryPool;

    private static Array? RentCarry(Type type, int elementCount)
    {
        var pool = _carryPool;
        if (pool is null) return null;
        if (pool.TryGetValue((type, elementCount), out var bucket) && bucket.Arrays.Count > 0)
        {
            var arr = bucket.Arrays.Pop();
            bucket.LastTouchedGeneration = _arenaGeneration;
            _persistentReuseHits++;
            return arr; // caller overwrites every element from the boundary — no clear needed
        }
        return null;
    }

    private static void ReturnCarry(Type type, int elementCount, Array arr)
    {
        PooledArrayRecycling.Notify(arr);
        var pool = _carryPool ??= new Dictionary<(Type, int), Bucket>();
        var key = (type, elementCount);
        if (!pool.TryGetValue(key, out var bucket))
        {
            bucket = new Bucket();
            pool[key] = bucket;
        }
        bucket.LastTouchedGeneration = _arenaGeneration;
        if (bucket.Arrays.Count < MaxPersistPerSize)
            bucket.Arrays.Push(arr);
    }

    /// <summary>
    /// Drops cross-arena buckets that have gone <see cref="MaxIdleGenerations"/> arena lifetimes
    /// without a rent or a return. Called once per top-level <see cref="Dispose"/>, after the
    /// generation counter advances, so the cost is one dictionary walk per arena rather than per
    /// buffer.
    /// </summary>
    private static void PruneStaleCrossArenaBuckets()
    {
        // Idle = untouched for more than MaxIdleGenerations lifetimes. Empty idle buckets hold nothing and are always
        // dropped; non-empty ones are kept while their total bytes fit TensorPool.ArenaIdleRetentionBytes, evicting
        // the least recently touched first. A steady train loop touches its buckets every lifetime, so none of its
        // buffers is ever idle; a process alternating between models keeps each model's working set within budget.
        long budget = TensorPool.ArenaIdleRetentionBytes;
        List<(Dictionary<(Type, int), Bucket> Pool, (Type, int) Key, long Generation, long Bytes)>? idle = null;
        long idleBytes = 0;
        Collect(_persistent);
        Collect(_carryPool);
        if (idle is null || idleBytes <= budget) return;

        idle.Sort((a, b) => a.Generation.CompareTo(b.Generation));
        for (int i = 0; i < idle.Count && idleBytes > budget; i++)
        {
            idle[i].Pool.Remove(idle[i].Key);
            idleBytes -= idle[i].Bytes;
        }

        void Collect(Dictionary<(Type, int), Bucket>? pool)
        {
            if (pool is null || pool.Count == 0) return;
            List<(Type, int)>? empty = null;
            foreach (var kvp in pool)
            {
                if (kvp.Value.LastTouchedGeneration + MaxIdleGenerations >= _arenaGeneration) continue;
                if (kvp.Value.Arrays.Count == 0) { (empty ??= new List<(Type, int)>()).Add(kvp.Key); continue; }
                long bytes = (long)kvp.Value.Arrays.Count * kvp.Key.Item2 * ElementBytes(kvp.Key.Item1);
                (idle ??= new()).Add((pool, kvp.Key, kvp.Value.LastTouchedGeneration, bytes));
                idleBytes += bytes;
            }
            if (empty is not null)
                for (int i = 0; i < empty.Count; i++) pool.Remove(empty[i]);
        }
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<Type, int> s_elementBytes = new();

    private static readonly System.Reflection.MethodInfo s_unsafeSizeOf =
        typeof(System.Runtime.CompilerServices.Unsafe).GetMethod(nameof(System.Runtime.CompilerServices.Unsafe.SizeOf))
        ?? throw new MissingMethodException(nameof(System.Runtime.CompilerServices.Unsafe), nameof(System.Runtime.CompilerServices.Unsafe.SizeOf));

    /// <summary>
    /// Bytes per element of a pooled array's element type: its managed size, as an array of it stores it (pointer size
    /// for a reference type). Marshal.SizeOf is not that: it throws for a generic struct such as
    /// <c>Complex&lt;double&gt;</c>, and a pointer-size fallback charged its 16-byte elements as 8.
    /// </summary>
    internal static int ElementBytes(Type type) => s_elementBytes.GetOrAdd(type, static t =>
        s_unsafeSizeOf.MakeGenericMethod(t).Invoke(null, null) is int bytes ? bytes : IntPtr.Size);

    /// <summary>
    /// Buckets currently held across the two cross-arena pools on this thread. Diagnostic: lets a
    /// test assert that retention stays bounded as distinct shapes keep arriving, which is the
    /// property <see cref="MaxPersistPerSize"/> alone does not give.
    /// </summary>
    internal static int CrossArenaBucketCount =>
        (_persistent?.Count ?? 0) + (_carryPool?.Count ?? 0);

    /// <summary>
    /// Arrays currently retained across the two cross-arena pools on this thread. Diagnostic.
    /// </summary>
    internal static int CrossArenaRetainedArrayCount
    {
        get
        {
            int total = 0;
            if (_persistent is not null)
                foreach (var kvp in _persistent) total += kvp.Value.Arrays.Count;
            if (_carryPool is not null)
                foreach (var kvp in _carryPool) total += kvp.Value.Arrays.Count;
            return total;
        }
    }

    /// <summary>
    /// Drops every buffer held in the calling thread's cross-arena pools.
    /// </summary>
    /// <remarks>
    /// This used to say production code never needs it "(the pool is bounded by
    /// <see cref="MaxPersistPerSize"/>)". That was not true: MaxPersistPerSize bounds one bucket,
    /// and nothing bounded how many buckets a thread accumulated, so the only thing keeping the pool
    /// from growing with the number of distinct shapes a process saw was a caller remembering to
    /// come here. Retention is now genuinely bounded by <see cref="MaxIdleGenerations"/>, so this is
    /// once again what it claims to be: a hard reset for tests and for explicit memory-pressure
    /// handling, not a leak valve.
    /// </remarks>
    public static void ClearPersistentPool()
    {
        t_quarantine?.Clear();
        _persistent?.Clear();
        _carryPool?.Clear();
        _persistentReuseHits = 0;
    }

    private bool _disposed;
    private readonly TensorArena? _previous;

    // ---------------------------------------------------------------------
    // Live working-set accounting (peak backing bytes).
    //
    // Every backing array this arena HOLDS (scratch buckets, the tensor ring,
    // and the pinned tier) is counted here the moment it is first added to a
    // bucket/ring. Reuse after Reset() does NOT add — the cursor rewinds and
    // hands the SAME array back — so the counter reflects the arena's live
    // resident working set, not per-call churn. Because arrays are only ever
    // released on Dispose, the counter is monotonic within a lifetime, so the
    // peak equals the final value. This is the deterministic signal a caller
    // needs to prove a forward is memory-BOUNDED: with per-layer recycling
    // (detach the boundary + Reset between layers) the arena reuses one
    // block's buffers for every layer, so peak stays ~O(one block); without
    // recycling every layer adds fresh buffers, so peak grows ~O(depth·block).
    private long _liveBackingBytes;
    private long _peakBackingBytes;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void TrackBackingBytes<T>(int elementCount)
    {
        _liveBackingBytes += (long)elementCount * Unsafe.SizeOf<T>();
        if (_liveBackingBytes > _peakBackingBytes) _peakBackingBytes = _liveBackingBytes;
    }

    /// <summary>
    /// Peak total bytes of backing arrays this arena has held over its lifetime
    /// (scratch pool + tensor ring + pinned tier). Reuse after <see cref="Reset"/>
    /// does not grow it, so it measures the live resident working set — the peak
    /// memory a forward pass actually needs. Diagnostic / test signal for
    /// memory-bounded inference.
    /// </summary>
    public long PeakBackingBytes => _peakBackingBytes;

    [ThreadStatic]
    private static long _lastDisposedPeakBackingBytes;

    /// <summary>
    /// <see cref="PeakBackingBytes"/> of the most recently disposed arena on this
    /// thread. Lets a caller read a per-call arena's peak working set AFTER the
    /// (internally created + disposed) arena is gone — e.g. a test that measures
    /// <c>NeuralNetworkBase.Predict</c>'s bounded forward peak without holding the
    /// arena reference. Reset to the disposing arena's peak on every Dispose.
    /// </summary>
    public static long LastDisposedPeakBackingBytes => _lastDisposedPeakBackingBytes;

    /// <summary>
    /// Gets the currently active arena for this thread, or null if none.
    /// </summary>
    internal static TensorArena? Current
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
            var current = _current;
            if (current is null || !AnySuspensionOpen) return current;
            return IsHiddenBySuspension(current) ? null : current;
        }
    }

    // True when the calling flow is inside a suspension that began after this arena was activated.
    private static bool IsHiddenBySuspension(TensorArena arena)
    {
        var suspension = ActiveSuspension();
        if (suspension is null) return false;
        // A sealed suspension (a plan trace) hides every arena, even one opened inside it.
        for (var open = suspension; open is not null; open = open.Outer)
            if (open.Sealed && !open.IsDisposed) return true;
        for (var under = Volatile.Read(ref arena._activatedUnder); under is not null; under = under.Outer)
            if (ReferenceEquals(under, suspension)) return false;
        return true;
    }

    // The innermost suspension of the calling flow still open. A scope disposed on another flow (another thread, or
    // after the async method that opened it returned) cannot clear this flow's AsyncLocal, so it is skipped here.
    private static SuspendScope? ActiveSuspension()
    {
        var suspension = s_suspension.Value;
        while (suspension is not null && suspension.IsDisposed) suspension = suspension.Outer;
        return suspension;
    }

    /// <summary>True while the calling flow is inside a <see cref="Suspend"/> scope.</summary>
    internal static bool IsSuspended => AnySuspensionOpen && ActiveSuspension() is not null;

    // The arena to make current again when a nested activation ends: the given one, or the nearest outer arena it would
    // have restored that is not disposed (one disposed while the nested arena was current issues nothing again). An
    // arena's predecessors are what its open Activate scopes saved, innermost first, then the arena current when it was
    // created. Activations can save an arena more than once or save each other (A inside A, or A, B, A), so the walk
    // keeps a visited set: it always ends, at the nearest live saved arena or at none.
    private static TensorArena? LiveRestoreTarget(TensorArena? arena)
    {
        if (arena is null || !arena._disposed) return arena;
        var visited = new HashSet<TensorArena>();
        var pending = new Stack<TensorArena>();
        pending.Push(arena);
        while (pending.Count > 0)
        {
            var candidate = pending.Pop();
            if (!visited.Add(candidate)) continue;
            if (!candidate._disposed) return candidate;
            // Pushed outermost first, so the innermost saved arena is tried first.
            if (candidate._restore is { } restore) pending.Push(restore);
            foreach (var saved in ActivationSavesOf(candidate).OfType<TensorArena>())
                pending.Push(saved);
        }
        return null;
    }

    private void RecordActivation()
        => Volatile.Write(ref _activatedUnder, AnySuspensionOpen ? ActiveSuspension() : null);

    // Every backing array an arena has issued, for as long as the array lives. An arena array outlives the step that
    // rented it: Reset hands it to the next rent of this arena, and Dispose hands it to the cross-arena persistent pool
    // and so to a later arena. Anything that recycles tensors on its own terms (TensorPool) must therefore never keep
    // one, or the same buffer ends up behind two live tensors. Weak keys and weak arena targets never extend life.
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Array, IssuedOwnerChain> s_issuedArrays = new();

    private sealed class IssuedOwnerChain
    {
        private readonly object _gate = new();
        private readonly List<WeakReference<TensorArena>> _owners = new(1);

        internal void Record(TensorArena arena)
        {
            lock (_gate)
            {
                for (int i = _owners.Count - 1; i >= 0; i--)
                {
                    if (!_owners[i].TryGetTarget(out var existing) || existing._disposed)
                        _owners.RemoveAt(i);
                    else if (ReferenceEquals(existing, arena))
                        return;
                }
                _owners.Add(arena.WeakSelf);
            }
        }

        internal TensorArena[] SnapshotLive()
        {
            lock (_gate)
            {
                var live = new List<TensorArena>(_owners.Count);
                for (int i = _owners.Count - 1; i >= 0; i--)
                {
                    if (!_owners[i].TryGetTarget(out var existing) || existing._disposed)
                        _owners.RemoveAt(i);
                    else
                        live.Add(existing);
                }
                return live.ToArray();
            }
        }
    }

    private void MarkIssued(Array array)
        => s_issuedArrays.GetValue(array, static _ => new IssuedOwnerChain()).Record(this);

    // A scratch or ring array too small for the cross-arena persistent pool (see Persists) can only ever be reissued
    // by the arena that rented it, and only until that arena is disposed, when it is dropped for the GC. It is
    // tracked here instead of in s_issuedArrays: each entry there is a dependent GC handle, and a long-lived
    // ConditionalWeakTable frees the handles of dead entries only when its old containers are finalized, at a gen-2
    // collection. An arena per step (a per-sample GradientTape's tape-owned arena) rents fresh small arrays every
    // step, so those handles piled up by the hundred thousand between gen-2 collections and every gen-0 collection
    // scanned them all: a per-sample CPU training loop slowed down fit after fit. Identity, strong keys: the arena
    // holds these arrays anyway until it is disposed, which forgets them all at once.
    private HashSet<Array>? _localIssued;

    // Arenas with a _localIssued set, for IsArenaIssued from any thread. Copy-on-write under s_localIssuersGate. Weak:
    // an arena dropped without Dispose (a detached arena's holder let go) issues nothing again and must not be kept.
    private static WeakReference<TensorArena>[] s_localIssuers = Array.Empty<WeakReference<TensorArena>>();
    private static readonly object s_localIssuersGate = new();

    // One weak reference to this arena, shared by every registration of it (s_localIssuers and each IssuedOwnerChain).
    private WeakReference<TensorArena>? _weakSelf;
    private WeakReference<TensorArena> WeakSelf
    {
        get
        {
            var weak = Volatile.Read(ref _weakSelf);
            if (weak is not null) return weak;
            var created = new WeakReference<TensorArena>(this);
            return Interlocked.CompareExchange(ref _weakSelf, created, null) ?? created;
        }
    }

    // The registry of arenas holding a local issued set is process-wide: it is written only here, under its gate, by
    // static methods (an arena registers itself on its first local issue and leaves on ForgetLocallyIssued). Entries
    // whose arena was collected are dropped on every write.
    private static void RegisterLocalIssuer(WeakReference<TensorArena> self)
    {
        var current = s_localIssuers;
        int liveCount = 0;
        for (int i = 0; i < current.Length; i++)
        {
            if (current[i].TryGetTarget(out _)) liveCount++;
        }
        var next = new WeakReference<TensorArena>[liveCount + 1];
        int dst = 0;
        for (int i = 0; i < current.Length; i++)
        {
            if (current[i].TryGetTarget(out _) && dst < liveCount) next[dst++] = current[i];
        }
        next[dst++] = self;
        if (dst != next.Length) Array.Resize(ref next, dst);
        Volatile.Write(ref s_localIssuers, next);
    }

    private static void UnregisterLocalIssuer(TensorArena arena)
    {
        var current = s_localIssuers;
        int liveCount = 0;
        for (int i = 0; i < current.Length; i++)
        {
            if (current[i].TryGetTarget(out var live) && !ReferenceEquals(live, arena)) liveCount++;
        }
        if (liveCount == 0)
        {
            Volatile.Write(ref s_localIssuers, Array.Empty<WeakReference<TensorArena>>());
            return;
        }
        var next = new WeakReference<TensorArena>[liveCount];
        int dst = 0;
        for (int i = 0; i < current.Length; i++)
        {
            if (current[i].TryGetTarget(out var live) && !ReferenceEquals(live, arena) && dst < liveCount)
                next[dst++] = current[i];
        }
        if (dst == 0)
        {
            Volatile.Write(ref s_localIssuers, Array.Empty<WeakReference<TensorArena>>());
            return;
        }
        if (dst != next.Length) Array.Resize(ref next, dst);
        Volatile.Write(ref s_localIssuers, next);
    }

    private void MarkIssued(Array array, Type type, int elementCount)
    {
        if (Persists(type, elementCount))
        {
            MarkIssued(array);   // may move to the persistent pool, and so to later arenas
            return;
        }
        var local = _localIssued;
        if (local is null)
        {
            local = new HashSet<Array>(Engines.Autodiff.ReferenceEqualityComparer<Array>.Instance);
            lock (s_localIssuersGate)
            {
                RegisterLocalIssuer(WeakSelf);
                _localIssued = local;
            }
        }
        lock (local) local.Add(array);
    }

    private bool IsLocallyIssued(Array array)
    {
        var local = _localIssued;
        if (local is null) return false;
        lock (local) return local.Contains(array);
    }

    // An array this arena gives up to a caller leaves the local set: like any other array an arena issued that
    // outlives it, it is entered in s_issuedArrays, so IsArenaIssued keeps answering for it after this arena is gone.
    private void PromoteLocallyIssued(Array array)
    {
        var local = _localIssued;
        if (local is null) return;
        bool removed;
        lock (local) removed = local.Remove(array);
        if (removed) MarkIssued(array);
    }

    private void ForgetLocallyIssued()
    {
        var local = _localIssued;
        if (local is null) return;
        lock (s_localIssuersGate)
        {
            UnregisterLocalIssuer(this);
            _localIssued = null;
        }
        lock (local) local.Clear();
    }

    /// <summary>True when <paramref name="array"/> was issued by an arena, which may reissue it.</summary>
    internal static bool IsArenaIssued(Array array)
    {
        if (s_issuedArrays.TryGetValue(array, out _)) return true;
        var issuers = Volatile.Read(ref s_localIssuers);
        for (int i = 0; i < issuers.Length; i++)
        {
            if (issuers[i].TryGetTarget(out var arena) && arena.IsLocallyIssued(array))
                return true;
        }
        return false;
    }

    // When true, Dispose returns this arena's scratch/ring backing arrays to the
    // cross-arena persistent pool EVEN when nested (_previous != null). Normally
    // only a TOP-LEVEL arena may pool (a nested arena's op outputs can escape to the
    // still-live outer scope — the #1221 hazard). A caller sets this ONLY when it can
    // guarantee none of the arena's tensors escape the scope — e.g. the per-step FUSED
    // training arena, whose forward/backward intermediates are all consumed inside
    // CompiledTrainingPlan.Step (the loss is copied out; gradients use the persistent
    // pool). Without this, that per-step arena — nested inside TrainWithTape's own
    // arena — GC-drops its large (>ArrayPool-cap) buffers every step (the ~1 GB/step
    // churn on foundation-scale training; AiDotNet #478 only fixed the top-level case).
    private readonly bool _poolWhenNested;

    private TensorArena(TensorArena? previous, bool poolWhenNested = false, TensorArena? restore = null)
    {
        _previous = previous;
        _restore = restore ?? previous;
        _poolWhenNested = poolWhenNested;
    }

    /// <summary>
    /// Creates and activates a new arena for this thread.
    /// All <see cref="TensorAllocator.Rent{T}"/> calls on this thread will allocate from the arena
    /// until it is disposed.
    /// </summary>
    /// <param name="poolWhenNested">When true, this arena pools its backing arrays into the
    /// cross-arena persistent pool on <see cref="Dispose"/> even if it is nested inside another
    /// arena. Set ONLY when the caller guarantees no arena tensor escapes the scope (e.g. a
    /// self-contained per-step fused training arena); pooling an escaped buffer corrupts the live
    /// outer-scope tensor (#1221).</param>
    /// <returns>An arena that must be disposed to deactivate.</returns>
    public static TensorArena Create(bool poolWhenNested = false)
    {
        // Nested only under an arena this flow may use: under a suspension the new arena is top-level, as it was when
        // Suspend cleared _current, but Dispose still restores the suspended one.
        var arena = new TensorArena(Current, poolWhenNested, _current);
        arena.RecordActivation();
        _current = arena;
        return arena;
    }

    /// <summary>
    /// Creates a DETACHED, long-lived arena that is NOT activated (the thread's <see cref="Current"/>
    /// is unchanged). The caller holds it across iterations and drives it with <see cref="Activate"/>
    /// then <see cref="Reset"/> to reuse ALL of its backing buffers — no cross-arena persist threshold
    /// or per-size cap, unlike the create+dispose-per-step pattern which only reuses via the capped
    /// <c>_persistent</c> pool. This is the zero-GC per-step training arena: a foundation-scale fused
    /// step re-allocated its entire ~1 GB working set every step because its per-step arena's small
    /// buffers fell under the persist threshold and its large ones hit the per-size cap. The holder
    /// owns the lifetime (call <see cref="Dispose"/> when the model is torn down).
    /// </summary>
    public static TensorArena CreateDetached() => new TensorArena(null);

    /// <summary>
    /// Activates this arena as the thread's <see cref="Current"/> for the lifetime of the returned
    /// scope, restoring the previously-active arena on <see cref="ActivationScope.Dispose"/>. Does NOT
    /// dispose or reset this arena — pair with <see cref="Reset"/> between iterations to reuse its
    /// buffers. Only valid on a detached arena (one the caller owns across iterations).
    /// </summary>
    // What each open Activate scope of this arena saved, outermost first: one entry per scope, so activating the arena
    // again (or inside an arena it saved) never overwrites the arena an outer scope restores.
    private List<TensorArena?>? _activationSaves;

    // A snapshot of the arena's open activation saves, outermost first (an arena may be activated on several threads).
    private static TensorArena?[] ActivationSavesOf(TensorArena arena)
    {
        var saves = Volatile.Read(ref arena._activationSaves);
        if (saves is null) return Array.Empty<TensorArena?>();
        lock (saves) return saves.ToArray();
    }

    public ActivationScope Activate()
    {
        var saved = _current;
        var saves = Volatile.Read(ref _activationSaves);
        if (saves is null)
        {
            var created = new List<TensorArena?>();
            saves = Interlocked.CompareExchange(ref _activationSaves, created, null) ?? created;
        }
        int depth;
        lock (saves)
        {
            depth = saves.Count;
            saves.Add(saved);
        }
        var savedSuspension = Volatile.Read(ref _activatedUnder);
        RecordActivation();
        SetCurrent(this);
        return new ActivationScope(this, saved, savedSuspension, depth);
    }

    /// <summary>Restores the thread's active arena to what it was before the paired
    /// <see cref="TensorArena.Activate"/>. Does not dispose the activated arena.</summary>
    /// <remarks>
    /// Dispose is idempotent AND ownership-aware. An unconditional <c>_current = _saved</c> would
    /// clobber a NEWER active arena on a repeated or out-of-order dispose, after which subsequent
    /// rents target the wrong arena and can hand back buffers that are still live. The restore
    /// therefore only happens while this scope's arena is still the active one.
    /// </remarks>
    public struct ActivationScope : IDisposable
    {
        private readonly TensorArena? _saved;
        private readonly TensorArena _activated;
        private readonly SuspendScope? _savedSuspension;
        private readonly int _depth;
        private bool _disposed;

        internal ActivationScope(TensorArena activated, TensorArena? saved, SuspendScope? savedSuspension, int depth)
        {
            _activated = activated;
            _saved = saved;
            _savedSuspension = savedSuspension;
            _depth = depth;
            _disposed = false;
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            // Only unwind if we are still the innermost activation; a nested scope activated
            // after us owns _current until it disposes.
            if (ReferenceEquals(_current, _activated))
            {
                // This scope's saved arena, and any left by scopes nested in it that ended out of order.
                var saves = _activated._activationSaves;
                if (saves is not null)
                    lock (saves)
                        if (saves.Count > _depth) saves.RemoveRange(_depth, saves.Count - _depth);
                // Back to the activation it had before: re-activating an arena inside a suspension must not leave it
                // usable there once that activation ends.
                Volatile.Write(ref _activated._activatedUnder, _savedSuspension);
                SetCurrent(LiveRestoreTarget(_saved));
            }
        }
    }

    /// <summary>
    /// Hides every arena active before the call from the calling flow for the lifetime of the returned
    /// scope, so allocations made inside it do NOT land in the (transient, per-iteration) arena
    /// scratch pool. The arenas become usable again on dispose.
    ///
    /// <para><b>Why (compiled-plan buffer liveness):</b> a <see cref="Compilation.CompiledTrainingPlan{T}"/>
    /// is traced+compiled ONCE and then replayed for the life of the model, so its forward-activation
    /// and gradient buffers are LONG-LIVED plan state — not per-iteration scratch. But the trace runs
    /// inside whatever transient arena the caller opened for the current training step. Without this
    /// suspension those persistent buffers were allocated from that step's arena and RETURNED to the
    /// shared pool when the step's arena disposed; a later step's backward temporary (e.g. the
    /// <c>ReduceSum</c> gradient broadcast, which tiles a fresh <c>[B,V]</c> buffer) could then re-rent
    /// a live forward activation's array and overwrite it BEFORE its backward consumer read it —
    /// silently zeroing gradients on REPLAY for large activations (≥ the ArrayPool bucket boundary),
    /// freezing training at large vocab. Compiling with the arena suspended makes the plan own its
    /// buffers independently of any transient arena, so they can never be recycled underneath a replay.</para>
    /// </summary>
    /// <remarks>
    /// <para><b>Flow, not thread.</b> The suspension belongs to the calling logical flow (it is held in an
    /// <see cref="System.Threading.AsyncLocal{T}"/>), so it holds across an <c>await</c> that resumes on another thread
    /// and inside parallel work items started from the scope, and it hides whatever arena such a thread had active.
    /// An arena created or activated inside the scope is usable there. The scope may be disposed on any thread.</para>
    /// </remarks>
    /// <param name="sealedScope">Also hide arenas created or activated inside the scope. For a plan trace: what it
    /// rents is plan state, and an arena the traced code opens is reset or disposed while the plan still uses it.</param>
    // Unwinds the disposing flow's chain when it is the one that opened the scope; any other flow skips the disposed
    // scope (ActiveSuspension).
    private static void EndSuspension(SuspendScope ended)
    {
        if (ReferenceEquals(s_suspension.Value, ended)) s_suspension.Value = ActiveSuspension();
        Interlocked.Decrement(ref s_liveSuspensions);
    }

    internal static IDisposable Suspend(bool sealedScope)
    {
        Interlocked.Increment(ref s_liveSuspensions);
        // Linked to the innermost OPEN suspension: scopes other flows disposed are not kept on this flow's chain.
        var suspension = new SuspendScope(ActiveSuspension(), sealedScope);
        s_suspension.Value = suspension;
        return suspension;
    }

    // AiDotNet assemblies built against 0.156.0 and earlier call this signature.
    /// <inheritdoc cref="Suspend(bool)"/>
    internal static IDisposable Suspend() => Suspend(sealedScope: false);

    internal sealed class SuspendScope : IDisposable
    {
        internal readonly SuspendScope? Outer;
        internal readonly bool Sealed;
        private int _disposed;
        internal SuspendScope(SuspendScope? outer, bool sealedScope) { Outer = outer; Sealed = sealedScope; }
        internal bool IsDisposed => Volatile.Read(ref _disposed) != 0;
        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            EndSuspension(this);
        }
    }

    /// <summary>
    /// Tries to rent an array of the given size from the arena.
    /// During warmup (first iteration): allocates a new array and tracks it.
    /// After Reset() (subsequent iterations): returns a previously-allocated array.
    /// Returns null only if disposed.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal T[]? TryAllocate<T>(int elementCount)
    {
        return TryAllocateCore<T>(elementCount, clear: true);
    }

    /// <summary>
    /// Like TryAllocate but skips Array.Clear. Use ONLY when the caller guarantees it will
    /// write every element before reading (e.g., backward kernels that overwrite the entire buffer).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal T[]? TryAllocateUninitialized<T>(int elementCount)
    {
        return TryAllocateCore<T>(elementCount, clear: false);
    }

    /// <summary>
    /// Allocates a long-lived array tracked in the PINNED tier. Unlike
    /// <see cref="TryAllocate{T}"/> (scratch), pinned allocations are NOT
    /// rewound by <see cref="Reset"/> — the caller can hold a reference
    /// across many training iterations without risk of the arena re-issuing
    /// the same backing array as scratch on the next iteration. Use for
    /// model weights (layer EnsureInitialized), optimizer state (Adam m / v),
    /// running BatchNorm statistics, anything that's part of the network's
    /// learnable state. Returns null only when the arena is disposed.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal T[]? TryAllocatePinned<T>(int elementCount)
    {
        if (_disposed) return null;
        var arr = new T[elementCount];
        MarkIssued(arr);
        _pinnedArrays.Add(arr);
        TrackBackingBytes<T>(elementCount);
        return arr;
    }

    /// <summary>
    /// Promotes an already-rented arena tensor from scratch storage to the pinned tier.
    /// </summary>
    /// <remarks>
    /// Parameter initialization commonly flows through an engine operation and only becomes
    /// identifiable as long-lived when the layer calls <c>RegisterPersistentTensor</c>. At that
    /// point the wrapper may already live in the resettable tensor ring. Leaving it there lets a
    /// later layer-boundary reset reissue the SAME tensor object as scratch, including reshaping it
    /// in place. Remove both the wrapper and its backing array from the resettable pools so model
    /// state remains stable for the arena's lifetime.
    /// </remarks>
    internal void PinExistingTensor<T>(LinearAlgebra.Tensor<T> tensor)
        => ExtractExistingTensor(tensor, keepPinned: true);

    // A named result belongs to its consumer, beyond both tape and caller-arena disposal. Transfer its existing
    // storage, without a host copy: no arena may reshape an alias or return this array to a reuse pool. Unlike
    // persistent model state, the arena must not strongly pin each generation until a long caller scope ends.
    internal static void TransferOutputOwnership<T>(LinearAlgebra.Tensor<T> tensor)
    {
        if (tensor is null) return;
        HashSet<TensorArena>? visited = null;
        if (_current is not null)
        {
            visited = new HashSet<TensorArena>();
            var pending = new Stack<TensorArena>();
            pending.Push(_current);
            while (pending.Count > 0)
            {
                var arena = pending.Pop();
                if (!visited.Add(arena)) continue;
                arena.ExtractExistingTensor(tensor, keepPinned: false);
                if (arena._previous is { } prev) pending.Push(prev);
                if (arena._restore is { } restore) pending.Push(restore);
                var saves = ActivationSavesOf(arena);
                for (int s = 0; s < saves.Length; s++)
                {
                    if (saves[s] is TensorArena saved) pending.Push(saved);
                }
            }
        }
        if (((LinearAlgebra.IBackingArraySource)tensor).TryGetBackingArray(out var localBacking) && localBacking is not null)
        {
            var issuers = Volatile.Read(ref s_localIssuers);
            for (int i = 0; i < issuers.Length; i++)
            {
                if (issuers[i].TryGetTarget(out var owner) && owner.IsLocallyIssued(localBacking) && (visited is null || visited.Add(owner)))
                    owner.ExtractExistingTensor(tensor, keepPinned: false);
            }
        }
        if (((LinearAlgebra.IBackingArraySource)tensor).TryGetBackingArray(out var backing)
            && backing is not null
            && s_issuedArrays.TryGetValue(backing, out var chain))
        {
            var liveOwners = chain.SnapshotLive();
            for (int i = 0; i < liveOwners.Length; i++)
            {
                var owner = liveOwners[i];
                if (visited is null || visited.Add(owner))
                    owner.ExtractExistingTensor(tensor, keepPinned: false);
            }
        }
    }

    private System.Runtime.CompilerServices.ConditionalWeakTable<Array, object>? _callerOwnedArrays;
    private static readonly object CallerOwnedMarker = new();

    private void ExtractExistingTensor<T>(LinearAlgebra.Tensor<T> tensor, bool keepPinned)
    {
        if (_disposed || tensor is null)
            return;

        // Ownership concerns the whole storage slab, not this view's logical offset/strides/length.
        // This identity lookup neither realizes deferred values nor reads stale device-backed data.
        if (!((LinearAlgebra.IBackingArraySource)tensor).TryGetBackingArray(out var backing) || backing is null)
            return;

        bool ownedByArena = false;

        if (_tensorRing is not null)
        {
            for (int bucketIndex = 0; bucketIndex < _tensorRingCount; bucketIndex++)
            {
                if (_tensorRing[bucketIndex] is not List<object> bucket)
                    continue;
                for (int itemIndex = bucket.Count - 1; itemIndex >= 0; itemIndex--)
                {
                    // StopGradient and shape views can share a ring tensor's storage. Removing only the named
                    // wrapper would leave its producer alias available for reshaping and overwriting on reset.
                    if (bucket[itemIndex] is not LinearAlgebra.IBackingArraySource alias
                        || !alias.TryGetBackingArray(out var aliasBacking) || !ReferenceEquals(aliasBacking, backing))
                        continue;
                    bucket.RemoveAt(itemIndex);
                    if (_tensorRingCursors![bucketIndex] > itemIndex)
                        _tensorRingCursors[bucketIndex]--;
                    ownedByArena = true;
                }
            }
        }

        for (int i = _ringBackingArrays.Count - 1; i >= 0; i--)
        {
            if (!ReferenceEquals(_ringBackingArrays[i].Arr, backing))
                continue;
            _ringBackingArrays.RemoveAt(i);
            ownedByArena = true;
        }

        var scratchKey = (typeof(T), backing.Length);
        if (_pool.TryGetValue(scratchKey, out var arrays))
        {
            for (int i = arrays.Count - 1; i >= 0; i--)
            {
                if (!ReferenceEquals(arrays[i], backing))
                    continue;
                arrays.RemoveAt(i);
                if (_cursor[scratchKey] > i)
                    _cursor[scratchKey]--;
                ownedByArena = true;
            }
        }

        // An array returned earlier this step (ReturnIssued) would be handed to the next rent of its size.
        if (_poolFree is not null && _poolFree.TryGetValue(scratchKey, out var returnedArrays) && returnedArrays.Count > 0)
        {
            var others = new List<Array>(returnedArrays.Count);
            foreach (var returned in returnedArrays)   // top of the stack first
                if (!ReferenceEquals(returned, backing)) others.Add(returned);
            if (others.Count != returnedArrays.Count)
            {
                returnedArrays.Clear();
                for (int i = others.Count - 1; i >= 0; i--) returnedArrays.Push(others[i]);   // same order as before
                ownedByArena = true;
            }
        }
        if (_pendingCarryReturn is { } carry && ReferenceEquals(carry.arr, backing))
        {
            _pendingCarryReturn = null;
            ownedByArena = true;
        }
        if (ownedByArena) PromoteLocallyIssued(backing);
        if (!keepPinned)
        {
            for (int i = _pinnedArrays.Count - 1; i >= 0; i--)
                if (ReferenceEquals(_pinnedArrays[i], backing))
                {
                    _pinnedArrays.RemoveAt(i);
                    ownedByArena = true;
                }
            if (ownedByArena)
                (_callerOwnedArrays ??= new System.Runtime.CompilerServices.ConditionalWeakTable<Array, object>())
                    .GetValue(backing, _ => CallerOwnedMarker);
            return;
        }


        if (!ownedByArena)
            return;

        for (int i = 0; i < _pinnedArrays.Count; i++)
            if (ReferenceEquals(_pinnedArrays[i], backing))
                return;
        _pinnedArrays.Add(backing);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private T[]? TryAllocateCore<T>(int elementCount, bool clear)
    {
        if (_disposed) return null;

        var key = (typeof(T), elementCount);
        if (!_pool.TryGetValue(key, out var bucket))
        {
            bucket = new List<Array>(4);
            _pool[key] = bucket;
            _cursor[key] = 0;
        }

        // An array returned earlier this step (ReturnIssued) is free again before the cursor's next one.
        if (_poolFree is not null && _poolFree.TryGetValue(key, out var freeArrays) && freeArrays.Count > 0)
        {
            var returned = (T[])freeArrays.Pop();
            if (clear) Array.Clear(returned, 0, elementCount);
            _issueLog?.Add(new IssuedBuffer(returned, -1, 0));
            return returned;
        }

        int cursor = _cursor[key];
        // Skip arrays a finished step handed to its caller (see ResetKeeping); they are still in use.
        if (_heldOver is not null)
            while (cursor < bucket.Count && _heldOver.Contains(bucket[cursor])) cursor++;

        if (cursor < bucket.Count)
        {
            // Reuse path: return existing array, advance cursor
            var existing = (T[])bucket[cursor];
            _cursor[key] = cursor + 1;
            if (clear) Array.Clear(existing, 0, elementCount);
            _issueLog?.Add(new IssuedBuffer(existing, -1, 0));
            return existing;
        }

        // Warmup path: reuse a buffer from the cross-arena persistent pool if
        // one is available for this (type,size), else allocate fresh. A zeroing
        // rent gets ZEROED memory from both sources — RentPersistent clears
        // recycled buffers, and `new T[]` is CLR-zeroed — so the `clear` contract
        // is satisfied without an extra Array.Clear here. (The within-arena reuse
        // path above still clears, because those buffers were handed out earlier
        // THIS lifetime and may hold stale data the caller wrote.) An uninitialized
        // rent skips the clear, as the tensor ring does: the ring overflows into
        // here for models with many distinct sizes, and zeroing each recycled
        // buffer was 17% of DenseNet-121 training's main-thread zeroing.
        var arr = RentPersistent(typeof(T), elementCount, zero: clear) as T[] ?? new T[elementCount];
        MarkIssued(arr, typeof(T), elementCount);
        bucket.Add(arr);
        TrackBackingBytes<T>(elementCount);
        _cursor[key] = cursor + 1;
        _issueLog?.Add(new IssuedBuffer(arr, -1, 0));
        return arr;
    }

    /// <summary>
    /// Gives up every wrapper and buffer this arena has issued so far, leaving them to the garbage collector: the
    /// tensor ring's wrappers, their backing arrays, and the scratch pool's arrays. A streaming backward that releases
    /// activations as it goes needs exactly that - while the arena held them, nothing it released could be freed
    /// before the tape was disposed. Later rents allocate afresh, so the arena loses only this step's reuse.
    /// </summary>
    internal void DisownIssued()
    {
        if (_disposed) return;
        if (_tensorRing is not null)
        {
            for (int i = 0; i < _tensorRingCount; i++)
            {
                if (_tensorRing[i] is List<object> bucket) bucket.Clear();
                _tensorRingCursors![i] = 0;
            }
        }
        _ringBackingArrays.Clear();
        foreach (var arrays in _pool.Values) arrays.Clear();
        // Keys stay (TryAllocate indexes the cursor table by the pool's keys); the cursors restart on empty lists.
        var keys = new List<(Type, int)>(_cursor.Keys);
        foreach (var key in keys) _cursor[key] = 0;
        ClearReturned();
    }

    /// <summary>
    /// True for the arena a top-level <see cref="Engines.Autodiff.GradientTape{T}"/> created for itself, as opposed
    /// to one a model base or Optimize() call site opened for a training step and resets per step.
    /// </summary>
    internal bool OwnedByTape { get; set; }

    // ---------------------------------------------------------------------
    // Within-step return
    //
    // The cursors rewind only at a step boundary, so a step's backing memory is the SUM of every buffer it rents: a
    // backward pass keeps each gradient and backward temporary it has finished with until the step ends. PyTorch frees
    // them as backward goes, so its peak is the most that is live at once. A caller that can prove a buffer dead before
    // the boundary (Engines.Autodiff.BackwardRecycler) opens an issue log, and hands the dead ones back through
    // ReturnIssued; the next rent of the same element type and count takes a returned buffer before the cursor's next.
    //
    // Only the ARRAY is reused within the step, never a ring wrapper: a tensor rent takes a returned array under a new
    // Tensor object. Reissuing the wrapper itself handed one object to a second owner while state kept on the object
    // (its gradient-write generation, tape pin, cached layout) still described the first, and a LayerNorm and a
    // BatchNorm backward computed wrong input gradients that way. The wrapper waits for the step boundary, as before.
    // ---------------------------------------------------------------------

    /// <summary>A buffer this arena issued while an issue log was open, and where it lives for <see cref="ReturnIssued"/>.</summary>
    internal readonly struct IssuedBuffer
    {
        internal IssuedBuffer(Array array, int ringSlot, int position)
        {
            Array = array;
            RingSlot = ringSlot;
            Position = position;
        }

        /// <summary>The backing array.</summary>
        internal readonly Array Array;

        /// <summary>The tensor-ring slot of its wrapper, or -1 for an array from the scratch pool or a returned one.</summary>
        internal readonly int RingSlot;

        /// <summary>The wrapper's position in its ring bucket.</summary>
        internal readonly int Position;
    }

    private List<IssuedBuffer>? _issueLog;
    private Dictionary<(Type, int), Stack<Array>>? _poolFree;

    /// <summary>
    /// Records every buffer issued from now on into <paramref name="log"/>, until <see cref="CloseIssueLog"/>. Returns
    /// false, recording nothing, when another log is already open: the arena has one log, and a second owner (a
    /// recycler of another element type on the same thread) would take it over and later close it for the first.
    /// </summary>
    internal bool OpenIssueLog(List<IssuedBuffer> log)
    {
        if (_issueLog is not null) return false;
        _issueLog = log;
        return true;
    }

    /// <summary>
    /// Whether another pass holds the issue log, so a second owner can decline before taking anything else. The forward
    /// activation log records through the same slot until a recycler takes it, so it is not another pass's log.
    /// </summary>
    internal bool IssueLogOpen => _issueLog is not null && !ReferenceEquals(_issueLog, _forwardLog?.Buffers);

    /// <summary>Stops recording issued buffers into <paramref name="log"/>; a log another owner opened stays open.</summary>
    internal void CloseIssueLog(List<IssuedBuffer> log)
    {
        if (ReferenceEquals(_issueLog, log)) _issueLog = null;
    }

    /// <summary>
    /// The buffers a training step's forward pass rented, for a tape that hands its activations back during backward
    /// (<see cref="Engines.Autodiff.GradientTapeOptions.ReleaseActivationsDuringBackward"/>).
    /// </summary>
    internal sealed class ForwardActivationLog
    {
        /// <summary>Every buffer issued between the tape's construction and its backward.</summary>
        internal readonly List<IssuedBuffer> Buffers = new();

        /// <summary>A backward returned some of them, so the forward's tensors no longer hold their values.</summary>
        internal bool Released;
    }

    private ForwardActivationLog? _forwardLog;

    /// <summary>Records every buffer issued from now on into <paramref name="log"/>, until it is taken.</summary>
    internal void OpenForwardActivationLog(ForwardActivationLog log)
    {
        _forwardLog = log;
        _issueLog = log.Buffers;
    }

    /// <summary>Stops recording the forward pass and hands its log to the caller; null when none is open.</summary>
    internal ForwardActivationLog? TakeForwardActivationLog()
    {
        var log = _forwardLog;
        if (log is null) return null;
        _forwardLog = null;
        if (ReferenceEquals(_issueLog, log.Buffers)) _issueLog = null;
        return log;
    }

    /// <summary>True when <paramref name="array"/> was pinned as persistent model state (<see cref="PinExistingTensor"/>).</summary>
    internal bool IsPinned(Array array)
    {
        for (int i = 0; i < _pinnedArrays.Count; i++)
            if (ReferenceEquals(_pinnedArrays[i], array)) return true;
        return false;
    }

    /// <summary>
    /// Makes a buffer issued this step available to the next rent of its size before the step ends. The caller must
    /// have proven that nothing reads or writes it any more: the arena reissues the same array, under a new tensor
    /// when a tensor is rented.
    /// </summary>
    internal void ReturnIssued(in IssuedBuffer buffer)
    {
        if (_disposed) return;
        // A buffer pinned since it was issued belongs to the model now (PinExistingTensor), however dead the step's
        // last use of it looked.
        if (IsPinned(buffer.Array) || (_callerOwnedArrays?.TryGetValue(buffer.Array, out _) ?? false)) return;
        PooledArrayRecycling.Notify(buffer.Array);
        var key = (buffer.Array.GetType().GetElementType() ?? typeof(float), buffer.Array.Length);
        _poolFree ??= new Dictionary<(Type, int), Stack<Array>>();
        if (!_poolFree.TryGetValue(key, out var arrays))
            _poolFree[key] = arrays = new Stack<Array>();
        arrays.Push(buffer.Array);
    }

    // At a step boundary every issued buffer is free again through the cursors, so the returned ones must not be
    // handed out a second time from the free lists.
    private void ClearReturned()
    {
        if (_poolFree is not null)
            foreach (var arrays in _poolFree.Values) arrays.Clear();
    }

    // Flat tensor ring buffer — sequential scan is faster than dictionary hash for <10 sizes.
    // A slot is keyed by element TYPE as well as element count: one arena can serve float and double
    // operations (a float model whose preprocessing runs in double, a mixed-precision step), and a
    // count-only key handed a Tensor<double> to a Tensor<float> request, failing the cast below.
    private object[]? _tensorRing;
    private Type?[]? _tensorRingTypes;
    private int[]? _tensorRingSizes;
    private int[]? _tensorRingCursors;
    private int _tensorRingCount;
    private const int MaxTensorRingSlots = 32;

    /// <summary>
    /// Rents a Tensor object from the arena. Returns a cached Tensor with its
    /// backing array already pooled. Uses a flat array with linear scan instead of
    /// Dictionary — eliminates hash computation overhead for the 3-5 unique sizes
    /// in a typical training step.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal LinearAlgebra.Tensor<T>? TryRentTensor<T>(int totalSize, int[] shape)
    {
        if (_disposed) return null;

        // Lazy init
        if (_tensorRing == null)
        {
            _tensorRing = new object[MaxTensorRingSlots];
            _tensorRingTypes = new Type?[MaxTensorRingSlots];
            _tensorRingSizes = new int[MaxTensorRingSlots];
            _tensorRingCursors = new int[MaxTensorRingSlots];
        }

        // Linear scan for matching element type and size (fast for <10 entries)
        for (int i = 0; i < _tensorRingCount; i++)
        {
            if (_tensorRingSizes![i] == totalSize
                && ReferenceEquals(_tensorRingTypes![i], typeof(T))
                && _tensorRing[i] is List<object> bucket)
            {
                // An array returned earlier this step (ReturnIssued) is free again before the cursor's next one.
                if (_poolFree is not null && _poolFree.TryGetValue((typeof(T), totalSize), out var returned)
                    && returned.Count > 0)
                {
                    var array = (T[])returned.Pop();
                    _issueLog?.Add(new IssuedBuffer(array, -1, 0));
                    return Watched(LinearAlgebra.Tensor<T>.FromMemory(new Memory<T>(array, 0, totalSize), shape), array);
                }
                int cursor = _tensorRingCursors![i];
                // Skip wrappers a finished step handed to its caller (see ResetKeeping); they are still in use, and
                // reissuing one would reshape and overwrite a tensor the caller holds. The caller may hold just the
                // wrapper's array: a buffer returned within the step (ReturnIssued) is reissued under a NEW tensor, so
                // a gradient formed there is a different wrapper over this one's array.
                if (_heldOver is not null)
                    while (cursor < bucket.Count && IsHeldOverRingWrapper<T>(bucket[cursor])) cursor++;
                if (cursor < bucket.Count)
                {
                    _tensorRingCursors[i] = cursor + 1;
                    return ReissueRingTensor<T>(bucket, cursor, i, totalSize, shape);
                }

                // Need one more tensor of this size — reuse a persistent-pool
                // backing array if available (ring tensors are uninitialized:
                // the caller overwrites every element, so no clear needed).
                var newArr = RentPersistent(typeof(T), totalSize, zero: false) as T[] ?? new T[totalSize];
                MarkIssued(newArr, typeof(T), totalSize);
                _ringBackingArrays.Add((typeof(T), totalSize, newArr));
                TrackBackingBytes<T>(totalSize);
                var newTensor = Watched(LinearAlgebra.Tensor<T>.FromMemory(new Memory<T>(newArr, 0, totalSize), shape), newArr);
                bucket.Add(newTensor);
                _tensorRingCursors[i] = cursor + 1;
                _issueLog?.Add(new IssuedBuffer(newArr, i, bucket.Count - 1));
                return newTensor;
            }
        }

        // New size — add slot
        if (_tensorRingCount < MaxTensorRingSlots)
        {
            var arr = RentPersistent(typeof(T), totalSize, zero: false) as T[] ?? new T[totalSize];
            MarkIssued(arr, typeof(T), totalSize);
            _ringBackingArrays.Add((typeof(T), totalSize, arr));
            TrackBackingBytes<T>(totalSize);
            var tensor = Watched(LinearAlgebra.Tensor<T>.FromMemory(new Memory<T>(arr, 0, totalSize), shape), arr);
            var newBucket = new List<object>(4) { tensor };
            int idx = _tensorRingCount++;
            _tensorRing[idx] = newBucket;
            _tensorRingTypes![idx] = typeof(T);
            _tensorRingSizes![idx] = totalSize;
            _tensorRingCursors![idx] = 1;
            _issueLog?.Add(new IssuedBuffer(arr, idx, 0));
            return tensor;
        }

        // Ring is full: this model produces more distinct tensor sizes than
        // MaxTensorRingSlots (deep models exhaust the ring with forward
        // activation shapes before the large backward gradient shapes arrive).
        // Returning null sends the caller to ArrayPool.Shared, whose largest
        // retained bucket is 2^20 elements — every paper-scale weight gradient
        // exceeds that, so ArrayPool.Rent returns a FRESH array and Return drops
        // it (the ~1 GB/step GC churn in #478). Instead fall back to the
        // UNCAPPED dictionary scratch tier (which itself rents from / returns to
        // the cross-arena persistent pool), so large gradients pool+reuse no
        // matter how many distinct sizes the model has. Uninitialized — matches
        // the ring's contract that the caller writes every element first.
        var overflowArr = TryAllocateUninitialized<T>(totalSize);
        if (overflowArr is null) return null; // disposed
        return Watched(LinearAlgebra.Tensor<T>.FromMemory(new Memory<T>(overflowArr, 0, totalSize), shape), overflowArr);
    }

    private bool IsHeldOverRingWrapper<T>(object wrapper) =>
        _heldOver!.Contains(wrapper)
        || (((LinearAlgebra.Tensor<T>)wrapper).GetBackingArrayForCacheLookupUnsafe() is { } array && _heldOver.Contains(array));

    // Hands out the ring wrapper at a bucket position again, under the requested shape and with no previous owner's
    // state. Shared by the cursor's reuse and the free list of wrappers returned earlier this step.
    private LinearAlgebra.Tensor<T> ReissueRingTensor<T>(List<object> bucket, int position, int slot, int totalSize, int[] shape)
    {
        var cached = (LinearAlgebra.Tensor<T>)bucket[position];

        // Tensor<T> is publicly IDisposable, so a caller may legitimately release a
        // short-lived engine result before the next step. The arena still retains the
        // wrapper in this ring; reissuing it after Reset used to hand the next operation
        // a wrapper whose TensorStorage reference count was already zero. Do not revive
        // the disposed object (which would make an externally retained disposed handle
        // usable again). Replace just this ring slot with a fresh wrapper and backing
        // buffer. The exceptional dispose-before-reset path pays one allocation while
        // the normal zero-allocation reuse path below remains unchanged.
        if (cached.IsDisposed)
        {
            var replacementArray = RentPersistent(typeof(T), totalSize, zero: false) as T[] ?? new T[totalSize];
            MarkIssued(replacementArray, typeof(T), totalSize);
            _ringBackingArrays.Add((typeof(T), totalSize, replacementArray));
            TrackBackingBytes<T>(totalSize);
            cached = Watched(LinearAlgebra.Tensor<T>.FromMemory(
                new Memory<T>(replacementArray, 0, totalSize), shape), replacementArray);
            bucket[position] = cached;
        }

        // The ring buckets by element COUNT, not shape. The cached wrapper
        // carries the shape it was FIRST created with, so a same-count /
        // different-shape request (e.g. an [B,L] vs [L,B] permute in N-BEATS)
        // must be re-issued under the REQUESTED shape — otherwise a stale-shaped
        // tensor flows downstream and crashes shape checks on this post-Reset
        // reuse path (AiDotNet #1804). The buffer is contiguous with matching
        // element count, so this is a zero-copy metadata swap that does NOT
        // record a Reshape node on the active tape.
        if (!cached._shape.AsSpan().SequenceEqual(shape))
            cached.ArenaReshapeInPlace(shape);
        // Re-issued to a new owner: drop any release mark the previous owner's data left behind.
        cached.ClearReleaseMarks();
        // A reissued tensor is a new tensor and must not carry its previous owner's autograd history. A
        // backward kernel that fills it without recording left that GradFn in place, and the next step's graph
        // walk followed it into a node of an earlier step whose tensors the ring had since reissued under
        // other shapes (AiDotNet's StyleGAN after its R1 penalty's createGraph backward: "Multiples length (1)
        // must match tensor dimensions (3)" in ReduceSumBackward). AutoTensorCache resets the same state.
        cached.GradFn = null;
        cached.Grad = null;
        cached.LazySource = null;
        // Nor its previous contents' uniform-fill tag: a kernel that writes the buffer through a lease does not clear
        // it, so ReluBackward's uniform fast path read a recycled ReduceSum-backward ones tensor as all ones after
        // LayerNorm's backward had written its gradient into it (#1702).
        cached.UniformFillValue = null;
        _issueLog?.Add(new IssuedBuffer(BackingArrayOf(cached), slot, position));
        return cached;
    }

    private static Array BackingArrayOf<T>(LinearAlgebra.Tensor<T> tensor)
    {
        tensor._storage.TryGetBackingArrayIdentity(out var array, out _);
        return array!;
    }

    // Boundary-carry buffer produced by the PREVIOUS DetachBoundaryAndReset, pending return to
    // the cross-arena persistent pool once the next layer has consumed it. See that method.
    private (Type type, int size, Array arr)? _pendingCarryReturn;

    /// <summary>
    /// Copies a layer-boundary tensor OUT of the recyclable scratch region, then <see cref="Reset"/>s
    /// the scratch pool so the NEXT layer reuses THIS layer's intermediate buffers instead of
    /// allocating fresh — the core primitive of memory-bounded inference (AiDotNet #1824). Peak
    /// backing memory stays ~O(one layer's scratch + one boundary) instead of O(depth · scratch).
    /// </summary>
    /// <remarks>
    /// The copy destination is drawn from the cross-arena PERSISTENT pool (a top-level arena) so
    /// the carried boundary both (a) survives the <see cref="Reset"/> that recycles the scratch
    /// pool, and (b) is REUSED across calls — no per-forward GC churn for the boundary, preserving
    /// the arena's cross-call allocation win. Double-buffered: the previous carry buffer is
    /// returned to the pool here — by the time this new boundary exists, the layer that produced
    /// it has already consumed the previous boundary, so the previous buffer is dead. A NESTED
    /// arena (<c>_previous != null</c>) copies to a plain GC array instead: its op outputs can
    /// escape to the still-live outer scope, and pooling an escaped buffer is the #1221 hazard the
    /// Dispose path already guards against — the nested-inference case is rare, so the GC copy is
    /// an acceptable, unconditionally-safe fallback.
    /// </remarks>
    public LinearAlgebra.Tensor<T> DetachBoundaryAndReset<T>(LinearAlgebra.Tensor<T> boundary)
    {
        int total = 1;
        var shape = new int[boundary.Rank];
        for (int i = 0; i < shape.Length; i++)
        {
            shape[i] = boundary.Shape[i];
            total *= shape[i];
        }

        if (_previous is not null || _disposed)
        {
            // Nested (or already-disposed) — plain GC copy, never touch the shared pool.
            var gc = boundary.ToArray();
            Reset();
            return LinearAlgebra.Tensor<T>.FromMemory(new Memory<T>(gc, 0, total), shape);
        }

        // Top-level: carry the boundary in a CARRY-pool buffer (survives Reset, reused across
        // calls at any size). We overwrite every element from the boundary immediately, so the
        // buffer's initial contents don't matter.
        var buf = (RentCarry(typeof(T), total) as T[]) ?? new T[total];
        MarkIssued(buf);   // the carry pool hands this buffer out again on a later boundary
        boundary.AsSpan().CopyTo(new Span<T>(buf, 0, total));

        if (_pendingCarryReturn is { } prev)
            ReturnCarry(prev.type, prev.size, prev.arr);
        _pendingCarryReturn = (typeof(T), total, buf);

        Reset();
        return LinearAlgebra.Tensor<T>.FromMemory(new Memory<T>(buf, 0, total), shape);
    }

    // Outputs a finished step handed to its caller (a tape's returned gradients), as backing arrays and tensor
    // wrappers. Reuse skips them until the NEXT step boundary replaces the set, so they stay valid for one step.
    private HashSet<object>? _heldOver;

    // Backing arrays a disposed step-owned arena withheld from the cross-arena pool for the same reason, returned to
    // that pool at the next step boundary on this thread.
    [ThreadStatic] private static List<(Type Type, int Size, Array Arr)>? t_withheldFromPool;

    /// <summary>
    /// Ends a step like <see cref="Reset"/>, except that <paramref name="keep"/>, the arrays and tensor wrappers the
    /// step handed to its caller, are not reissued until the next step boundary.
    /// </summary>
    /// <remarks>
    /// A tape's returned gradients are arena memory, and an optimizer step, a weight clip or gradient logging after
    /// the tape's scope rents from the arena again. Without this the very next rent of the same size could be handed
    /// the gradient, reshaped and overwritten in place (issue #1031). Holding them for exactly one step keeps the
    /// steady state allocation-free: the next step's own outputs take other slots, and these return to the rotation
    /// when that step ends.
    /// </remarks>
    internal void ResetKeeping(HashSet<object>? keep)
    {
        ReturnWithheldFromPool();
        _heldOver = keep is { Count: > 0 } ? keep : null;
        Reset();
    }

    /// <summary>
    /// Disposes a step-owned arena like <see cref="Dispose"/>, except that the backing arrays in
    /// <paramref name="keep"/> are withheld from the cross-arena pool until the next step boundary on this thread.
    /// </summary>
    internal void DisposeKeeping(HashSet<object>? keep)
    {
        ReturnWithheldFromPool();
        _heldOver = keep is { Count: > 0 } ? keep : null;
        Dispose();
    }

    // Only a tape step boundary releases the previous step's gradients. Caller-owned arenas reach this through
    // ResetKeeping, and tape-owned arenas through DisposeKeeping. An unrelated arena's Dispose must not drain it:
    // its caller may still be consuming those gradients before the next training step.
    private static void ReturnWithheldFromPool()
    {
        var previous = t_withheldFromPool;
        t_withheldFromPool = null;
        if (previous is not null)
            foreach (var (type, size, arr) in previous) ReturnPersistent(type, size, arr);
    }

    // ---------------------------------------------------------------------
    // Escape quarantine for tape-owned arenas.
    //
    // A tape-owned arena is one the caller never opened: a top-level GradientTape creates it, so nothing tells the
    // caller that the op outputs of its forward end with the tape. A hand-rolled loop that keeps a forward output past
    // its tape still holds arena memory, and pooling that buffer on Dispose let a later tape rent it and overwrite the
    // kept tensor (TapeOwnedArenaLifetimeTests at 64Ki+ elements). So a tape-owned arena records each wrapper its
    // FORWARD issues (the tape suspends the watch around its backward, whose temporaries never reach the caller; the
    // gradients it hands back keep their one-step hold, HoldOverStepBoundary), and on Dispose each such buffer waits
    // here until that wrapper and the storage it had (shared by every view of it) have both been collected: only then
    // does nothing read the buffer, and it joins the cross-arena pool. A buffer still referenced after
    // MaxQuarantineSweeps arena lifetimes belongs to the caller; it leaves the quarantine and the GC owns it. Explicit
    // arenas (a model base's step, Predict's per-call arena) scope their outputs and pool directly, as before. The weak
    // references and their lists are recycled per thread, so a steady loop allocates none of this bookkeeping.
    // ---------------------------------------------------------------------

    private struct Quarantined
    {
        internal Type Type;
        internal int Size;
        internal Array Array;
        internal List<WeakReference> Owners;
        internal int Sweeps;
    }

    [ThreadStatic] private static List<Quarantined>? t_quarantine;
    [ThreadStatic] private static Stack<WeakReference>? t_freeWeakRefs;
    [ThreadStatic] private static Stack<List<WeakReference>>? t_freeOwnerLists;

    // Wrappers this tape-owned arena's forward issued, per backing array (identity): the wrapper and its storage.
    private Dictionary<Array, List<WeakReference>>? _watchedOwners;
    private int _escapeWatchSuspended;

    /// <summary>
    /// Arena lifetimes a quarantined buffer may stay referenced before the caller is taken to own it (GC-owned from
    /// then). Short, so the quarantine retains a few steps' buffers at most: a buffer the caller dropped is found dead at
    /// the first sweep after a collection, and one the caller keeps longer is the caller's.
    /// </summary>
    private const int MaxQuarantineSweeps = 4;

    // Per (type, size): buffers the newest arena quarantined this sweep, the most a sweep returns to the pool.
    [ThreadStatic] private static Dictionary<(Type, int), int>? t_sweepNeed;

    /// <summary>Most buffers held in quarantine on a thread; the oldest leave (GC-owned) beyond it.</summary>
    private const int MaxQuarantined = 4096;

    /// <summary>Buffers currently waiting in this thread's escape quarantine. Diagnostic.</summary>
    internal static int QuarantinedCount => t_quarantine?.Count ?? 0;

    /// <summary>Stops recording issued wrappers (a tape's backward); pair with <see cref="ResumeEscapeWatch"/>.</summary>
    internal void SuspendEscapeWatch() => _escapeWatchSuspended++;

    /// <summary>Resumes recording after <see cref="SuspendEscapeWatch"/>.</summary>
    internal void ResumeEscapeWatch() => _escapeWatchSuspended--;

    private LinearAlgebra.Tensor<T> Watched<T>(LinearAlgebra.Tensor<T> tensor, T[] array)
    {
        if (OwnedByTape && _escapeWatchSuspended == 0) Watch(array, tensor, tensor._storage);
        return tensor;
    }

    /// <summary>
    /// Records that <paramref name="owner"/> (and <paramref name="storage"/>, when it has one its views share) reads
    /// <paramref name="array"/>, a buffer this arena issued: the allocators call it for the tensors, matrices and
    /// vectors they wrap around a scratch array. A no-op except in a tape-owned arena's forward.
    /// </summary>
    internal void WatchIssued(Array array, object owner, object? storage = null)
    {
        if (OwnedByTape && _escapeWatchSuspended == 0) Watch(array, owner, storage);
    }

    private void Watch(Array array, object owner, object? storage)
    {
        var map = _watchedOwners ??= new Dictionary<Array, List<WeakReference>>(
            Engines.Autodiff.ReferenceEqualityComparer<Array>.Instance);
        if (!map.TryGetValue(array, out var owners))
        {
            var lists = t_freeOwnerLists;
            map[array] = owners = lists is { Count: > 0 } ? lists.Pop() : new List<WeakReference>(2);
        }
        owners.Add(WeakTo(owner));
        if (storage is not null) owners.Add(WeakTo(storage));
    }

    private static WeakReference WeakTo(object target)
    {
        var free = t_freeWeakRefs;
        if (free is { Count: > 0 }) { var w = free.Pop(); w.Target = target; return w; }
        return new WeakReference(target);
    }

    private static void Recycle(List<WeakReference> owners)
    {
        var free = t_freeWeakRefs ??= new Stack<WeakReference>();
        foreach (var w in owners) { w.Target = null; free.Push(w); }
        owners.Clear();
        (t_freeOwnerLists ??= new Stack<List<WeakReference>>()).Push(owners);
    }

    private void ReturnOrQuarantine(Type type, int size, Array arr)
    {
        if (_watchedOwners is not null && _watchedOwners.TryGetValue(arr, out var owners))
        {
            _watchedOwners.Remove(arr);
            if (!Persists(type, size)) { Recycle(owners); return; } // gen-0: the GC reclaims it once the caller lets go
            (t_quarantine ??= new List<Quarantined>()).Add(
                new Quarantined { Type = type, Size = size, Array = arr, Owners = owners });
            return;
        }
        ReturnPersistentUnlessHeld(type, size, arr);
    }

    // Drops the bookkeeping of watched buffers Dispose did not pool or quarantine.
    private void RecycleUnvisitedWatches()
    {
        if (_watchedOwners is null) return;
        foreach (var kvp in _watchedOwners) Recycle(kvp.Value);
        _watchedOwners = null;
    }

    /// <summary>
    /// Bytes of unresolved quarantine (buffers whose readers no collection has yet shown dead) above which a sweep
    /// asks for a gen-1 collection first. Each quarantined buffer is LOH-sized, so the alternative is allocating its
    /// replacement on the LOH, and LOH allocation budgets trigger gen-2 collections.
    /// </summary>
    private const long InducedCollectMinBytes = 1L << 20;

    private static bool InducedCollectEnabled => TensorMemoryOptions.ArenaInducedCollection;

    [ThreadStatic] private static int t_lastSweepCollectionCount;

    // A quarantined buffer is known dead only once a collection has cleared the weak references to its readers. A
    // hand-rolled tape loop allocates little besides the arena's own buffers, so collections are rare, and every step
    // re-allocated its LOH-sized buffers (2 MB a step and a gen-2 collection every ~8 steps on a [128,512]x[512,512]
    // MLP) while the dead ones waited. A gen-1 collection here finds this and earlier steps' dropped readers (the
    // step's tensors are young), so the sweep pools them at once: 19 KB a step, no gen-2 collections, and 15% faster
    // than without the arena. Skipped when a collection already ran since the last sweep, or for small quarantines.
    private static void CollectIfQuarantineUnresolved(List<Quarantined> q)
    {
        if (!InducedCollectEnabled) return;
        int collections = GC.CollectionCount(0);
        if (collections != t_lastSweepCollectionCount) { t_lastSweepCollectionCount = collections; return; }
        long bytes = 0;
        foreach (var entry in q)
            if ((bytes += (long)entry.Size * ElementBytes(entry.Type)) >= InducedCollectMinBytes) break;
        if (bytes < InducedCollectMinBytes) return;
        GC.Collect(1, GCCollectionMode.Forced, blocking: true, compacting: false);
        t_lastSweepCollectionCount = GC.CollectionCount(0);
    }

    // Moves quarantined buffers nothing references any more into the cross-arena pool; ages the rest. A collection
    // frees many steps' buffers at once, so a sweep returns no more of a size than the newest arena quarantined (one
    // step's use, the self-limit an arena's own Dispose has); the others are left to the GC.
    private static void SweepQuarantine()
    {
        var q = t_quarantine;
        if (q is null || q.Count == 0) return;
        CollectIfQuarantineUnresolved(q);
        var need = t_sweepNeed ??= new Dictionary<(Type, int), int>();
        need.Clear();
        foreach (var entry in q)
            if (entry.Sweeps == 0)
                need[(entry.Type, entry.Size)] = need.TryGetValue((entry.Type, entry.Size), out int n) ? n + 1 : 1;
        int keep = 0;
        for (int i = 0; i < q.Count; i++)
        {
            var entry = q[i];
            bool referenced = false;
            foreach (var owner in entry.Owners)
                if (owner.IsAlive) { referenced = true; break; }
            if (!referenced)
            {
                Recycle(entry.Owners);
                var key = (entry.Type, entry.Size);
                if (need.TryGetValue(key, out int left) && left > 0)
                {
                    need[key] = left - 1;
                    ReturnPersistent(entry.Type, entry.Size, entry.Array);
                }
                continue;
            }
            if (++entry.Sweeps > MaxQuarantineSweeps) { Recycle(entry.Owners); continue; } // the caller keeps it
            q[keep++] = entry;
        }
        q.RemoveRange(keep, q.Count - keep);
        if (q.Count > MaxQuarantined)
        {
            int drop = q.Count - MaxQuarantined;
            for (int i = 0; i < drop; i++) Recycle(q[i].Owners);
            q.RemoveRange(0, drop);
        }
    }

    // Returns an array to the cross-arena pool unless the finished step's caller still holds it.
    private void ReturnPersistentUnlessHeld(Type type, int size, Array arr)
    {
        if (_heldOver is not null && _heldOver.Contains(arr))
            (t_withheldFromPool ??= new List<(Type, int, Array)>()).Add((type, size, arr));
        else
            ReturnPersistent(type, size, arr);
    }

    /// <summary>
    /// Resets the arena for the next iteration. After this, subsequent Rent calls
    /// will reuse arrays from the previous iteration — zero allocation.
    /// </summary>
    public void Reset()
    {
        if (TensorAllocator.AllocDiag)
        {
            var diag = TensorAllocator.Counters.Snapshot();
            System.Console.Error.WriteLine($"[ALLOC-DIAG] arenaHit={diag.Hit}({diag.HitBytes / BytesPerMiB:F0}MB) arenaMiss={diag.Miss}({diag.MissBytes / BytesPerMiB:F0}MB) arenaNull={diag.Null}({diag.NullBytes / BytesPerMiB:F0}MB)");
            TensorAllocator.Counters.Reset();
        }
        // Rewind all cursors to 0 — arrays and tensors stay pooled.
        // NOTE: must snapshot the keys before mutating. On .NET Framework
        // (net471), Dictionary<,>.this[key] = value increments the collection
        // version even when updating an EXISTING key, so iterating
        // _cursor.Keys while assigning _cursor[key] throws "Collection was
        // modified". (.NET Core / net5+ doesn't bump version on update, which
        // is why this only reproduced on the net471 TFM.)
        int n = _cursor.Count;
        if (n > 0)
        {
            // Reuse a scratch buffer so steady-state Reset() allocates nothing
            // (the key set is stable across iterations); grow only when it rises.
            if (_resetKeyScratch is null || _resetKeyScratch.Length < n)
                _resetKeyScratch = new (Type, int)[n];
            _cursor.Keys.CopyTo(_resetKeyScratch, 0);
            bool notifyListeners = PooledArrayRecycling.HasListeners;
            for (int i = 0; i < n; i++)
            {
                var key = _resetKeyScratch[i];
                if (notifyListeners && _cursor.TryGetValue(key, out int usedCount) && usedCount > 0
                    && _pool.TryGetValue(key, out var bucket))
                {
                    int limit = Math.Min(usedCount, bucket.Count);
                    for (int j = 0; j < limit; j++)
                    {
                        var recycledArr = bucket[j];
                        if (!IsPinned(recycledArr))
                            PooledArrayRecycling.Notify(recycledArr);
                    }
                }
                _cursor[key] = 0;
            }
        }
        // Reset flat tensor ring cursors
        if (_tensorRingCursors != null)
        {
            if (PooledArrayRecycling.HasListeners)
            {
                for (int i = 0; i < _ringBackingArrays.Count; i++)
                {
                    var ringArr = _ringBackingArrays[i].Arr;
                    if (!IsPinned(ringArr))
                        PooledArrayRecycling.Notify(ringArr);
                }
            }
            for (int i = 0; i < _tensorRingCount; i++)
                _tensorRingCursors[i] = 0;
        }
        ClearReturned();
    }

    /// <summary>
    /// Gets the total number of arrays tracked by this arena.
    /// </summary>
    public int TrackedArrayCount
    {
        get
        {
            int count = 0;
            foreach (var bucket in _pool.Values)
                count += bucket.Count;
            return count;
        }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;

        // Publish this arena's peak working set so a caller that let a
        // per-call arena be created + disposed internally (e.g.
        // NeuralNetworkBase.Predict) can still read the forward's bounded
        // peak afterward. Set unconditionally (nested arenas overwrite;
        // the outermost disposes last, so the last write is the top-level
        // forward's peak — the number a memory-bound test cares about).
        _lastDisposedPeakBackingBytes = _peakBackingBytes;

        if (_current == this)
        {
            // Restore the outer arena if nested (a suspended one stays suspended), skipping any already disposed: an
            // outer arena disposed while this one was current must not become the thread's arena again.
            SetCurrent(LiveRestoreTarget(this));
        }

        // Return large backing arrays to the cross-arena persistent pool so the
        // NEXT arena on this thread reuses them instead of GC-allocating fresh
        // (issue #478). Small buffers (see Persists) are skipped by
        // ReturnPersistent and simply dropped for GC. The pinned tier is NOT
        // returned — those are long-lived (weights / optimizer state) and the
        // owner still holds references to them.
        //
        // ONLY a TOP-LEVEL arena (no outer arena active) may pool its scratch/ring
        // buffers. A NESTED arena (_previous != null) disposes back into a still-live
        // outer scope, and its op-output tensors routinely ESCAPE there — a layer caches
        // the forward activation for backward, the caller retains the model output, etc.
        // Pooling an escaped buffer lets a later RentPersistent zero+reuse it and silently
        // corrupt the live tensor (issue #1221: MobileNetV3 trained under an outer arena,
        // then a per-step training arena's escaped activation buffer was recycled into the
        // following eval forward, making Predict non-idempotent — first forward ≠ rest).
        // Top-level per-step training arenas (the #478 pattern: TrainWithTape's own
        // `using var arena`, no outer wrapper) keep pooling, so the GC win is preserved.
        if (_previous is null || _poolWhenNested)
        {
            foreach (var kvp in _pool)
            {
                var (type, size) = kvp.Key;
                var bucket = kvp.Value;
                for (int i = 0; i < bucket.Count; i++)
                    ReturnOrQuarantine(type, size, bucket[i]);
            }
            for (int i = 0; i < _ringBackingArrays.Count; i++)
            {
                var (type, size, arr) = _ringBackingArrays[i];
                ReturnOrQuarantine(type, size, arr);
            }
            // Return the last boundary-carry buffer (#1824). By Dispose the final layer has
            // consumed it and the model output is a fresh detached copy, so the carry is dead.
            if (_pendingCarryReturn is { } carry)
                ReturnCarry(carry.type, carry.size, carry.arr);
        }
        if (TensorMemoryOptions.ArenaDiagnostics)
            System.Console.Error.WriteLine($"[ARENA-DISPOSE] pooled={( _previous is null || _poolWhenNested)} poolWhenNested={_poolWhenNested} prevNull={_previous is null} ringBackings={_ringBackingArrays.Count} poolBuckets={_pool.Count} peakMB={_peakBackingBytes / BytesPerMiB:F1} reuseHitsTotal={_persistentReuseHits}");
        _pendingCarryReturn = null;
        RecycleUnvisitedWatches();
        if (_previous is null) SweepQuarantine();

        _pool.Clear();
        _cursor.Clear();
        _pinnedArrays.Clear();
        _ringBackingArrays.Clear();
        ForgetLocallyIssued();   // dropped for the GC above: no arena reissues them any more
        _poolFree = null;
        _issueLog = null;
        _forwardLog = null;

        // Clear tensor ring pools (the Tensor<T> wrappers; their backing arrays
        // were just handed to the persistent pool above).
        if (_tensorRing != null)
        {
            Array.Clear(_tensorRing, 0, _tensorRingCount);
            if (_tensorRingTypes != null) Array.Clear(_tensorRingTypes, 0, _tensorRingCount);
            _tensorRingCount = 0;
        }

        // One arena lifetime has ended: advance the generation and drop whatever has not been
        // touched for MaxIdleGenerations of them. Only a TOP-LEVEL arena counts as a lifetime — a
        // nested arena disposing back into a live outer scope is part of the OUTER lifetime, and
        // counting it would age the outer scope's own buckets out from under it.
        if (_previous is null)
        {
            _arenaGeneration++;
            PruneStaleCrossArenaBuckets();
        }
    }

    /// <summary>
    /// Number of arrays currently held in the PINNED tier. Diagnostic — lets
    /// tests / benchmarks verify that long-lived allocations (weights,
    /// optimizer state) are landing in the right tier and not bloating the
    /// scratch pool. Pinned count grows monotonically across <see cref="Reset"/>
    /// calls (only <see cref="Dispose"/> drops these references).
    /// </summary>
    public int PinnedArrayCount => _pinnedArrays.Count;
}
