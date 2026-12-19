using AiDotNet.Tensors.Helpers;
using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Threading;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// The owner of one tracked result array. Every vector or matrix over the array (including zero-copy views of other
/// types, which reach it through <see cref="ResultBufferTracker.Find"/>) holds a reference to it, so it becomes
/// unreachable exactly when the last wrapper does. Tensors reach it through their storage's vector.
/// </summary>
internal sealed class ResultBufferOwner
{
    internal ResultBufferOwner(ResultBufferState state) => State = state;

    /// <summary>Shared with the tracker entry, so the escape mark outlives this owner.</summary>
    internal readonly ResultBufferState State;

    /// <summary>
    /// Records that raw access other than a lease handed out this array (a span, Memory or the array itself), so it
    /// is never recycled: nothing guarantees that access ends before every wrapper is collected.
    /// </summary>
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]
    internal void MarkEscaped()
    {
        if (State.Escaped) return;
        if (ResultBufferTracker.TraceEscapes) ResultBufferTracker.RecordEscape();
        State.Escaped = true;
        // It can never be reused now, so stop tracking it: the tracker holds tracked arrays strongly, and an escaped one
        // used to stay held (dead) until a rent of its size scanned it or a trim ran, which a run through many one-off
        // shapes might never trigger before reaching the tracked-bytes cap.
        ResultBufferTracker.ReleaseEscaped(State);
    }
}

/// <summary>Per-array state the owner and the tracker both reference.</summary>
internal sealed class ResultBufferState
{
    /// <summary>Raw access other than a lease reached the array; it must never be recycled.</summary>
    internal volatile bool Escaped;

    /// <summary>The array this state's tracker entry holds, until the entry is released.</summary>
    internal Array? TrackedArray;

    /// <summary>
    /// Vectors and matrices that have attached this owner: 1 for the result that tracked the array, plus one per
    /// zero-copy wrap <see cref="ResultBufferTracker.Find(Array)"/> handed it to. Never decremented, since wrappers are
    /// not disposed. While it is 1, the result's own vector is the only wrapper, so disposing the result's last
    /// storage leaves nothing that can still read the array.
    /// </summary>
    internal int Wrappers = 1;
}

/// <summary>
/// Reuses the arrays of large results that nobody disposed, once every wrapper over them is gone.
/// </summary>
/// <remarks>
/// <para><b>Why.</b> A fresh large result is not just an allocation: the large-object heap hands back memory the OS has
/// to fault in and zero again (about 210 page faults per 2 MB result on Windows; the first write costs about twice a
/// rewrite), and the churn drives gen-2 collections. Reusing an array the previous result no longer needs costs only
/// the arithmetic. Measured on a Threadripper 3990X: a 16K-element double result 43 us fresh vs 4.4 us reused, 1M
/// elements 1311 vs 689 us. Below the large-object threshold the gen-0 allocator is already within 0.15 us of reuse,
/// so small results are left to it (and to <see cref="TensorArena"/> scopes).</para>
/// <para><b>How.</b> The tracker holds each array strongly (so it never becomes large-object garbage) and its
/// <see cref="ResultBufferOwner"/> through ONE weak handle, grouped by element type and length. A large rent that
/// misses the thread cache takes a same-size array whose owner a collection has cleared. When none is free and tracked
/// bytes have grown past the collection mark, it induces a collection (gen 0, escalating while promoted owners keep it
/// from freeing anything) and looks again. Free arrays stay with the tracker until a rent of their size takes them,
/// up to <see cref="FreeCapBytes"/>: a large miss and every gen-2 collection trim them to it, and
/// <see cref="Engines.AiDotNetEngine.ReleaseCachedResults"/> drops them all.</para>
/// <para><b>Contract.</b> Raw access that can outlive a wrapper (a span or Memory taken from a result and used after
/// the result's last reference) must keep the wrapper alive. Wrapping a tracked array whose owner has already died is
/// such a bug; the array then stops being tracked rather than ever being reused (<c>AIDOTNET_RECYCLE_STRESS=1</c>
/// throws instead, so tests surface it).</para>
/// </remarks>
internal static class ResultBufferTracker
{
    // Ownership metadata for fresh compiled-gradient arrays. These entries never retain an array for recycling:
    // the key is weak, the owner is weak, and vectors keep the owner alive only while they use that array.
    private static readonly ConditionalWeakTable<Array, WeakReference<ResultBufferOwner>> s_privateOwners = new();
    private static volatile bool s_privateOwnershipSeen;

    /// <summary>
    /// Registers a genuinely fresh, unexposed array. Zero wrappers means registration precedes its first Memory
    /// wrapper; one means its sole creator vector already exists and will immediately receive the returned owner.
    /// This is independent of result recycling budgets and never makes this array available to a rent.
    /// </summary>
    internal static ResultBufferOwner? TrackFreshPrivateArray<T>(T[] array, int existingWrappers)
    {
        if (array.Length == 0) return null;
        if (existingWrappers != 0 && existingWrappers != 1) throw new ArgumentOutOfRangeException(nameof(existingWrappers));
        var owner = new ResultBufferOwner(new ResultBufferState { Wrappers = existingWrappers });
        s_privateOwners.Add(array, new WeakReference<ResultBufferOwner>(owner));
        s_privateOwnershipSeen = true;
        return owner;
    }

    // Identity query only: it neither hands out array contents nor attaches another wrapper.
    internal static bool IsUnexposedPrivateArray(Array array) => s_privateOwnershipSeen
        && s_privateOwners.TryGetValue(array, out var weak) && weak.TryGetTarget(out var owner)
        && !owner.State.Escaped;


    private sealed class Entry
    {
        internal GCHandle Owner;
        internal ResultBufferState State = null!;
        internal Array Array = null!;
        internal long Bytes;
        internal List<Entry> Group = null!;
        /// <summary>
        /// The array sits in a thread cache after its result was disposed (<see cref="Park"/>): no owner, but never
        /// free, since the cache hands it out next.
        /// </summary>
        internal bool Parked;
    }

    private sealed class ArrayIdentity : IEqualityComparer<Array>
    {
        internal static readonly ArrayIdentity Instance = new();
        public bool Equals(Array? x, Array? y) => ReferenceEquals(x, y);
        public int GetHashCode(Array obj) => RuntimeHelpers.GetHashCode(obj);
    }

    private static readonly object s_lock = new();
    private static readonly Dictionary<Array, Entry> s_byArray = new(ArrayIdentity.Instance);
    private static readonly Dictionary<(Type, int), List<Entry>> s_bySize = new();
    // When each size group was last asked for (TakeFreeOnce), for TrimFree. Keyed by the group list itself.
    private static readonly Dictionary<List<Entry>, long> s_groupAsked = new();
    private static long s_askTick;
    private static int s_count;
    private static int s_parked;
    private static long s_trackedBytes;

    // Collection pacing: large bytes handed to results (reused and fresh) since the last gen-0 collection, natural or
    // induced. Once they pass CollectBudgetBytes, the next miss collects and looks again, so fresh allocation between
    // collections stays bounded. Counting reused bytes too is what lets a steady loop run on reuse alone: counting only
    // fresh bytes restarted every cycle with a full budget of fresh arrays after the freed ones ran out, which held a
    // maxpool loop at 48% reuse. (Pacing on TOTAL tracked bytes let the mark run away: tracked arrays reached the cap
    // with no collection, and 46% of results were fresh.) The generation escalates while a collection frees nothing of
    // the size asked for (owners promoted past gen 0 need a deeper one) and resets once one does.
    private static long s_issuedSinceCollect;
    private static int s_lastGen0 = -1;
    // Backoff, per (element type, length): a collection that freed nothing of that size doubles that size's budget for
    // the next one (up to 32x) and takes it to gen 1, so a workload that holds or escapes its results of one size does
    // not pay a collection every few calls. Reset once that size is reused. Per size, because one process-wide shift let
    // one op family that held its results (conv2d) push the budget to 32x for every other size: maxpool then reused 3%.
    private static readonly Dictionary<(Type, int), int> s_backoff = new();
    private static int s_backoffCount;

    /// <summary>Whether result recycling is active (off on .NET Framework, where large results are not pooled).</summary>
    internal static readonly bool Enabled =
#if NET5_0_OR_GREATER
        TensorMemoryOptions.ResultRecyclingOption.Consume("result recycling, decided when it is first used");
#else
        false;
#endif

    /// <summary>Smallest array, in bytes, that is tracked. Default: the large-object-heap threshold.</summary>
    internal static long MinBytes
    {
        get => TensorMemoryOptions.ResultRecycleMinBytes;
        set => TensorMemoryOptions.ResultRecycleMinBytesOption.SetOrClear(value);
    }

    /// <summary>Tracked bytes at which a miss with nothing free induces a collection.</summary>
    internal static long CollectBudgetBytes
    {
        get => TensorMemoryOptions.ResultRecycleCollectBudgetBytes;
        set => TensorMemoryOptions.ResultRecycleCollectBudgetBytesOption.SetOrClear(value);
    }

    /// <summary>Tracked bytes (live and free) past which new results are left untracked (plain GC arrays).</summary>
    internal static long HardCapBytes
    {
        get => TensorMemoryOptions.ResultRecycleHardCapBytes;
        set => TensorMemoryOptions.ResultRecycleHardCapBytesOption.SetOrClear(value);
    }

    /// <summary>Free (owner collected, not yet reused) bytes kept for reuse; beyond it the oldest free arrays go to the GC.</summary>
    internal static long FreeCapBytes
    {
        get => TensorMemoryOptions.ResultRecycleFreeCapBytes;
        set => TensorMemoryOptions.ResultRecycleFreeCapBytesOption.SetOrClear(value);
    }

    /// <summary>
    /// Test mode: every large miss collects first, freed arrays are poisoned before reuse, and wrapping a tracked
    /// array whose owner is gone throws. Makes a lifetime bug fail loudly instead of corrupting data occasionally.
    /// </summary>
    internal static bool Stress
    {
        get => TensorMemoryOptions.ResultRecycleStress;
        set => TensorMemoryOptions.ResultRecycleStressOption.SetOrClear(value);
    }

    /// <summary>
    /// Diagnostic: records which member first escaped each tracked array (AIDOTNET_RECYCLE_TRACE_ESCAPES=1), to rank the
    /// call sites still keeping results from being recycled. Costs a stack walk per escape; off by default.
    /// </summary>
    internal static bool TraceEscapes
    {
        get => TensorMemoryOptions.ResultRecycleTraceEscapes;
        set => TensorMemoryOptions.ResultRecycleTraceEscapesOption.SetOrClear(value);
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, int> s_escapeSites = new();

    [MethodImpl(MethodImplOptions.NoInlining)]
    internal static void RecordEscape()
    {
        // Frame 0 is this method, 1 MarkEscaped, 2 the raw accessor, 3+ the caller; skip accessors of the storage types.
        var trace = new System.Diagnostics.StackTrace(2, false);
        for (int i = 0; i < trace.FrameCount; i++)
        {
            var method = trace.GetFrame(i)?.GetMethod();
            var type = method?.DeclaringType;
            if (method is null || type is null) continue;
            string ns = type.Namespace ?? "";
            if (ns == "AiDotNet.Tensors.LinearAlgebra" && (type.Name.StartsWith("VectorBase") || type.Name.StartsWith("MatrixBase")
                || type.Name.StartsWith("TensorBase") || type.Name.StartsWith("TensorStorage"))) continue;
            s_escapeSites.AddOrUpdate($"{type.Name}.{method.Name}", 1, static (_, n) => n + 1);
            return;
        }
    }

    /// <summary>The most frequent first-escape sites recorded since the last reset, as (site, count).</summary>
    internal static System.Collections.Generic.List<System.Collections.Generic.KeyValuePair<string, int>> TopEscapeSites(int count)
    {
        var list = new System.Collections.Generic.List<System.Collections.Generic.KeyValuePair<string, int>>(s_escapeSites);
        list.Sort((a, b) => b.Value.CompareTo(a.Value));
        if (list.Count > count) list.RemoveRange(count, list.Count - count);
        return list;
    }

    internal static int TrackedCount => Volatile.Read(ref s_count);
    internal static long TrackedBytes => Interlocked.Read(ref s_trackedBytes);
    internal static long InducedCollections;
    internal static long ReusedArrays;
    /// <summary>Tracked arrays released because raw access escaped them (they are never reused).</summary>
    internal static long EscapedArrays;

    /// <summary>Whether an array of <paramref name="length"/> elements of <typeparamref name="T"/> is tracked.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Qualifies<T>(int length)
        => Enabled && TensorPool.Enabled && (long)length * Unsafe.SizeOf<T>() >= MinBytes;

    /// <summary>
    /// Starts tracking <paramref name="array"/>, a pooled array a new result is about to own, and returns the owner the
    /// result must hold. Null when the array is not tracked (too small, disabled, or past the cap).
    /// </summary>
    internal static ResultBufferOwner? Track<T>(T[] array)
    {
        if (!Qualifies<T>(array.Length)) return null;
#if NET5_0_OR_GREATER
        // Arrays of references are never reused: a reused one would keep the previous result's objects reachable.
        if (RuntimeHelpers.IsReferenceOrContainsReferences<T>()) return null;
#endif
        long bytes = (long)array.Length * Unsafe.SizeOf<T>();
        if (Interlocked.Read(ref s_trackedBytes) + bytes > HardCapBytes) return null;

        var state = new ResultBufferState { TrackedArray = array };
        var owner = new ResultBufferOwner(state);
        lock (s_lock)
        {
            // Re-issued without an untrack (a path that returned it to the cache directly): the old owner's death must
            // not hand out an array the new result now uses.
            if (s_byArray.TryGetValue(array, out var previous)) RemoveLocked(previous);

            var key = (typeof(T), array.Length);
            if (!s_bySize.TryGetValue(key, out var group)) s_bySize[key] = group = new List<Entry>();
            var entry = new Entry { Owner = GCHandle.Alloc(owner, GCHandleType.Weak), State = state, Array = array, Bytes = bytes, Group = group };
            group.Add(entry);
            s_byArray[array] = entry;
            s_trackedBytes += bytes;
            s_count++;
        }
        EnsureGen2Trimmer();
        return owner;
    }

    /// <summary>
    /// The owner of the array behind <paramref name="memory"/> when it is tracked, so a zero-copy wrapper of any type
    /// (and any offset) keeps it alive. Null when untracked.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static ResultBufferOwner? Find<T>(ReadOnlyMemory<T> memory)
    {
        if (!s_privateOwnershipSeen && Volatile.Read(ref s_count) == 0) return null;
        var array = ReadOnlyKernelArray.Backing(memory, out _);
        return array is null ? null : Find(array);
    }

    /// <summary>The owner of a tracked <paramref name="array"/>; null when untracked.</summary>
    internal static ResultBufferOwner? Find([ReadOnlyOperand] Array array)
    {
        if (s_privateOwnershipSeen && s_privateOwners.TryGetValue(array, out var privateEntry)
            && privateEntry.TryGetTarget(out var privateOwner))
        {
            Interlocked.Increment(ref privateOwner.State.Wrappers);
            return privateOwner;
        }
        if (Volatile.Read(ref s_count) == 0) return null;
        lock (s_lock)
        {
            if (!s_byArray.TryGetValue(array, out var entry)) return null;
            if (entry.Owner.Target is ResultBufferOwner owner)
            {
                // A second wrapper: disposing the result no longer proves the array unreachable.
                Interlocked.Increment(ref owner.State.Wrappers);
                return owner;
            }

            // Every wrapper is gone, yet something still had the array to wrap: raw access outlived its result.
            if (Stress)
                throw new InvalidOperationException(
                    "A tracked result array was wrapped after every result over it was collected: raw access (a span, " +
                    "Memory<T> or array taken from a result) outlived the result. Keep the result alive while using it.");
            // Never reuse it: from now on it is an ordinary array the GC owns.
            RemoveLocked(entry);
            return null;
        }
    }

    /// <summary>Stops tracking the array behind <paramref name="state"/> once raw access escaped it.</summary>
    internal static void ReleaseEscaped(ResultBufferState state)
    {
        lock (s_lock)
        {
            if (state.TrackedArray is { } array && s_byArray.TryGetValue(array, out var entry) && ReferenceEquals(entry.State, state))
            {
                RemoveLocked(entry);
                Interlocked.Increment(ref EscapedArrays);
            }
            state.TrackedArray = null;
        }
    }

    /// <summary>
    /// Keeps the entry of a disposed result's array while the array waits in a thread cache, so the next result the
    /// cache hands it to is tracked again by <see cref="Reissue"/> without a fresh registration. False when the entry is
    /// not <paramref name="state"/>'s (the array then has to be untracked).
    /// </summary>
    internal static bool Park(Array array, ResultBufferState state)
    {
        lock (s_lock)
        {
            if (!s_byArray.TryGetValue(array, out var entry) || !ReferenceEquals(entry.State, state) || state.Escaped)
                return false;
            if (!entry.Parked) { entry.Parked = true; s_parked++; }
            entry.Owner.Target = null;
            return true;
        }
    }

    /// <summary>
    /// Makes the array behind <paramref name="state"/> free now, without waiting for a collection to clear its owner:
    /// its result was released (disposed, or its <see cref="Engines.TensorScope"/> ended) and nothing else can reach
    /// the array, but the thread cache had no room for it. The next rent of its size takes it. False when the entry is
    /// not <paramref name="state"/>'s, or the array escaped.
    /// </summary>
    internal static bool MarkFree(ResultBufferState state)
    {
        lock (s_lock)
        {
            if (state.Escaped || state.TrackedArray is not { } array || !s_byArray.TryGetValue(array, out var entry)
                || !ReferenceEquals(entry.State, state) || entry.Parked)
                return false;
            entry.Owner.Target = null;
            return true;
        }
    }

    /// <summary>
    /// The owner a new result takes over a parked array the thread cache just handed out; null when the array is not
    /// parked (an explicitly returned array, which stays untracked). Free when nothing is parked.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static ResultBufferOwner? Reissue(Array array)
    {
        if (Volatile.Read(ref s_parked) == 0) return null;
        return ReissueSlow(array);
    }

    private static ResultBufferOwner? ReissueSlow(Array array)
    {
        lock (s_lock)
        {
            if (!s_byArray.TryGetValue(array, out var entry) || !entry.Parked) return null;
            // No wrapper yet: the new result's vector is created over the array after this, and counts itself when
            // it attaches the owner (through Find, or Tensor.FromPooledMemory).
            var state = new ResultBufferState { TrackedArray = array, Wrappers = 0 };
            var owner = new ResultBufferOwner(state);
            entry.Parked = false;
            s_parked--;
            entry.State = state;
            entry.Owner.Target = owner;
            return owner;
        }
    }

    /// <summary>
    /// Drops the entry of a parked array a thread cache handed out (or evicted) on a path that does not take it over
    /// with <see cref="Reissue"/>. Free when nothing is parked.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Unpark(Array array)
    {
        if (Volatile.Read(ref s_parked) == 0) return;
        lock (s_lock)
        {
            if (s_byArray.TryGetValue(array, out var entry) && entry.Parked) RemoveLocked(entry);
        }
    }

    /// <summary>Stops tracking <paramref name="array"/> (it is being returned to the cache explicitly).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Untrack(Array array)
    {
        if (Volatile.Read(ref s_count) == 0) return;
        lock (s_lock)
        {
            if (s_byArray.TryGetValue(array, out var entry)) RemoveLocked(entry);
        }
    }

    /// <summary>
    /// For a large rent that missed the thread cache: an array of exactly <paramref name="length"/> elements whose
    /// result is gone, collecting first when nothing is free and tracked bytes have passed the collection mark. Null
    /// when none is available. The caller tracks it again when a new result takes it.
    /// </summary>
    internal static T[]? TakeFree<T>(int length)
    {
        if (Volatile.Read(ref s_count) == 0) return null;
        if (Stress)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            return TakeFreeOnce<T>(length);
        }

        long bytes = (long)length * Unsafe.SizeOf<T>();
        var key = (typeof(T), length);
        var array = TakeFreeOnce<T>(length);
        if (array is not null)
        {
            IssuedSinceCollect(bytes);
            if (Volatile.Read(ref s_backoffCount) != 0) SetBackoff(key, 0);
            return array;
        }
        int shift = GetBackoff(key);
        if (IssuedSinceCollect(bytes) < (CollectBudgetBytes << shift)) return null;

        if (Interlocked.CompareExchange(ref s_collectInProgress, 1, 0) != 0) return null;
        try
        {
            // Gen 1 when gen 0 cannot free what is pending: this size freed nothing last time, or a collection's worth of
            // tracked owners already sit in gen 1. A collection runs inside an op, so the results still in flight (the op's
            // inputs, the caller's partial results) survive it and are promoted, and a gen-0 collection never frees them
            // even once they die. Counting them keeps them from piling up until a natural gen-2: with no other garbage, a
            // five-op chain over 4 MB results held 700 MB tracked between gen-2s, a third of its results fresh. Never
            // gen 2: a full collection costs too much in a large heap (an inference loop whose results all escaped paid
            // 0.35 ms per call that way) and the GC runs gen 2 on its own schedule anyway.
            GC.Collect(shift > 0 || PromotedOwnerBytes() >= CollectBudgetBytes ? 1 : 0, GCCollectionMode.Forced, blocking: true);
            Interlocked.Increment(ref InducedCollections);
            Volatile.Write(ref s_lastGen0, GC.CollectionCount(0));
            Interlocked.Exchange(ref s_issuedSinceCollect, 0);
            array = TakeFreeOnce<T>(length);
            SetBackoff(key, array is not null ? 0 : Math.Min(5, shift + 1));
            TrimFree();
            return array;
        }
        finally
        {
            Volatile.Write(ref s_collectInProgress, 0);
        }
    }

    /// <summary>
    /// Bytes of tracked arrays whose owner is still reachable and in gen 1: dead or alive, only a gen-1 (or deeper)
    /// collection can tell. Gen-2 owners are left to the GC's own gen-2 schedule.
    /// </summary>
    private static long PromotedOwnerBytes()
    {
        long bytes = 0;
        lock (s_lock)
        {
            foreach (var entry in s_byArray.Values)
            {
                if (entry.Parked || entry.Owner.Target is not { } owner) continue;
                if (GC.GetGeneration(owner) == 1) bytes += entry.Bytes;
            }
        }
        return bytes;
    }

    private static int GetBackoff((Type, int) key)
    {
        if (Volatile.Read(ref s_backoffCount) == 0) return 0;
        lock (s_lock) return s_backoff.TryGetValue(key, out int shift) ? shift : 0;
    }

    private static void SetBackoff((Type, int) key, int shift)
    {
        lock (s_lock)
        {
            if (shift == 0) s_backoff.Remove(key);
            else s_backoff[key] = shift;
            Volatile.Write(ref s_backoffCount, s_backoff.Count);
        }
    }

    /// <summary>
    /// Adds <paramref name="bytes"/> handed to a large result, reused or fresh, to the count since the last gen-0
    /// collection (natural or induced, either restarts it) and returns the new count.
    /// </summary>
    private static long IssuedSinceCollect(long bytes)
    {
        int gen0 = GC.CollectionCount(0);
        if (gen0 != Volatile.Read(ref s_lastGen0))
        {
            Volatile.Write(ref s_lastGen0, gen0);
            Interlocked.Exchange(ref s_issuedSinceCollect, 0);
        }
        return Interlocked.Add(ref s_issuedSinceCollect, bytes);
    }

    private static T[]? TakeFreeOnce<T>(int length)
    {
        Entry? found = null;
        lock (s_lock)
        {
            if (!s_bySize.TryGetValue((typeof(T), length), out var group)) return null;
            s_groupAsked[group] = ++s_askTick;
            for (int i = group.Count - 1; i >= 0; i--)
            {
                var candidate = group[i];
                if (candidate.Parked || candidate.Owner.Target is not null) continue;
                RemoveLocked(candidate);
                // Raw access that is not a lease reached it: whatever holds that access may still be using it, so it
                // is left to the GC, never reused.
                if (candidate.State.Escaped) { Interlocked.Increment(ref EscapedArrays); continue; }
                found = candidate;
                break;
            }
        }
        if (found is null) return null;

        var array = (T[])found.Array;
        // The previous result's device copies and pending downloads are keyed by this array; drop them before reuse.
        PooledArrayRecycling.Notify(array);
        HostSync.Forget(array);
        if (Stress) Poison(array);
        Interlocked.Increment(ref ReusedArrays);
        return array;
    }

    /// <summary>Lets the GC have free arrays beyond <see cref="FreeCapBytes"/> (sizes asked for least recently first).</summary>
    private static long TrimFree() => TrimFree(FreeCapBytes);

    /// <summary>
    /// Lets the GC have free arrays (owner collected, not parked, not yet reused) beyond <paramref name="cap"/> bytes,
    /// sizes asked for least recently first. Returns the bytes released.
    /// </summary>
    private static long TrimFree(long cap)
    {
        if (Interlocked.Read(ref s_trackedBytes) <= cap) return 0;
        long released = 0;
        lock (s_lock)
        {
            long free = 0;
            List<Entry>? candidates = null;
            foreach (var entry in s_byArray.Values)
            {
                if (entry.Parked || entry.Owner.Target is not null) continue;
                free += entry.Bytes;
                (candidates ??= new List<Entry>()).Add(entry);
            }
            if (free <= cap || candidates is null) return 0;
            // Sizes asked for least recently go first (never asked: first of all), largest first among equals. Largest
            // first alone dropped the arrays of the biggest size still in use (a 1024x1024 transpose reused 19% of its
            // results) while sizes no op asks for any more kept their free arrays.
            candidates.Sort((x, y) =>
            {
                long ax = s_groupAsked.TryGetValue(x.Group, out var tx) ? tx : 0, ay = s_groupAsked.TryGetValue(y.Group, out var ty) ? ty : 0;
                return ax != ay ? ax.CompareTo(ay) : y.Bytes.CompareTo(x.Bytes);
            });
            foreach (var entry in candidates)
            {
                if (free <= cap) break;
                free -= entry.Bytes;
                released += entry.Bytes;
                RemoveLocked(entry);
            }
        }
        return released;
    }

    /// <summary>
    /// Bytes of free tracked arrays: their owner is gone (collected, or the result was released) and they are neither
    /// parked in a thread cache nor reused yet. The tracker holds them strongly until a rent takes them or a trim drops
    /// them.
    /// </summary>
    internal static long FreeBytes
    {
        get
        {
            if (Volatile.Read(ref s_count) == 0) return 0;
            lock (s_lock)
                return System.Linq.Enumerable.Sum(
                    System.Linq.Enumerable.Where(s_byArray.Values, static entry => !entry.Parked && entry.Owner.Target is null),
                    static entry => entry.Bytes);
        }
    }

    /// <summary>Whether <paramref name="array"/> has a tracker entry (live, parked or free).</summary>
    internal static bool IsTracked(Array array)
    {
        lock (s_lock) return s_byArray.ContainsKey(array);
    }

    /// <summary>
    /// Gen-2 collections after which the tracker trimmed its free arrays (<see cref="Gen2Trimmer"/>). One whose trim
    /// found the lock busy is not counted; the next gen-2 collection trims instead.
    /// </summary>
    internal static long Gen2Trims;

    /// <summary>
    /// Gen-2 trim checks skipped on the lock-free fast path (nothing tracked, total tracked bytes within
    /// <see cref="FreeCapBytes"/>, already trimmed for this gen-2 generation, or another trim already active).
    /// </summary>
    internal static long Gen2TrimFastSkips;

    private static int s_collectInProgress;
    private static int s_trimInProgress;
    private static int s_lastTrimGen2 = -1;
    private static long s_lastTrimTicks;
    private static long s_lastTrimCapBytes = long.MaxValue;
    private static readonly long s_minGen2TrimIntervalTicks = System.Diagnostics.Stopwatch.Frequency / 10; // 100 ms

    /// <summary>
    /// Drops every free tracked array (see <see cref="FreeBytes"/>), so the GC can reclaim it; arrays of live results
    /// and arrays parked in a thread cache stay. Returns the bytes released.
    /// </summary>
    internal static long ReleaseFree() => Volatile.Read(ref s_count) == 0 ? 0 : TrimFree(0);

    // Set once the first array is tracked: a process that never tracks one never registers the gen-2 hook.
    private static int s_gen2TrimmerStarted;

    private static void EnsureGen2Trimmer()
    {
        if (Volatile.Read(ref s_gen2TrimmerStarted) != 0 || Interlocked.Exchange(ref s_gen2TrimmerStarted, 1) != 0) return;
        Gen2Trimmer.Start();
    }

    /// <summary>
    /// Trims the free arrays to <see cref="FreeCapBytes"/> after every gen-2 collection, so a process that stops asking
    /// for large results (a worker between jobs) does not keep up to <see cref="HardCapBytes"/> of dead results
    /// reachable until its next large miss: <see cref="TakeFree{T}"/> was the only caller of the trim. A full collection is also the point where every dead owner's weak handle has
    /// been cleared, so everything a trim can drop is known to be free then.
    /// </summary>
    /// <remarks>
    /// The runtime's <c>Gen2GcCallback</c> pattern: an unreachable object whose finalizer re-registers itself, so it runs
    /// after each collection of the generation the object lives in (gen 2 once it is promoted there). The finalizer
    /// acts only when the gen-2 collection count moved, so the early gen-0 and gen-1 finalizations while it is still
    /// young do nothing. It never blocks the finalizer thread: when another thread holds the tracker's lock, it skips
    /// this collection and the next gen-2 one trims instead. It does not drop everything under high memory load: that
    /// made reuse depend on the machine's load (on a host near the GC's high-load mark every gen-2 collection emptied
    /// the tracker), and within the cap the free arrays are at most <see cref="FreeCapBytes"/>.
    /// </remarks>
    private sealed class Gen2Trimmer
    {
        private int _lastGen2 = GC.CollectionCount(2);

        private Gen2Trimmer() { }

        // Allocated and dropped at once: only the finalizer keeps it going.
        internal static void Start() => _ = new Gen2Trimmer();

        ~Gen2Trimmer()
        {
            if (Environment.HasShutdownStarted) return;
            int gen2 = GC.CollectionCount(2);
            if (gen2 != _lastGen2 && RunGen2Trim(OnGen2Collection)) _lastGen2 = gen2;
            GC.ReRegisterForFinalize(this);
        }
    }

    /// <summary>
    /// Runs <paramref name="trim"/> for the gen-2 hook without letting anything escape: an exception escaping a
    /// finalizer ends the process. A failed trim is reported through <see cref="System.Diagnostics.Trace"/>, and a
    /// listener that throws while reporting it is ignored too (the first failure can itself come from a listener: the
    /// trim reads <see cref="FreeCapBytes"/>, whose deprecated environment variable warns through Trace). False when
    /// nothing was trimmed, so the next gen-2 collection tries again.
    /// </summary>
    internal static bool RunGen2Trim(Func<bool> trim)
    {
        try
        {
            return trim();
        }
        catch (Exception error)   // deliberately every exception: this is a finalizer boundary
        {
            try
            {
                System.Diagnostics.Trace.TraceWarning($"ResultBufferTracker gen-2 trim failed: {error}");
            }
            catch   // deliberately every exception: a trace listener can throw anything
            {
                // Nothing left to report it to; the next gen-2 collection tries again.
            }
            return false;
        }
    }

    /// <summary>
    /// The gen-2 trim: free arrays down to <see cref="FreeCapBytes"/>. False when the tracker's lock was busy and nothing
    /// was done.
    /// </summary>
    internal static bool OnGen2Collection()
    {
        if (Volatile.Read(ref s_count) == 0)
        {
            Interlocked.Increment(ref Gen2TrimFastSkips);
            return true;
        }
        long cap = FreeCapBytes;
        long tracked = Interlocked.Read(ref s_trackedBytes);
        if (tracked <= cap)
        {
            Interlocked.Increment(ref Gen2TrimFastSkips);
            return true;
        }
        int gen2 = GC.CollectionCount(2);
        long lastCap = Interlocked.Read(ref s_lastTrimCapBytes);
        if (gen2 == Volatile.Read(ref s_lastTrimGen2) && cap >= lastCap)
        {
            Interlocked.Increment(ref Gen2TrimFastSkips);
            return true;
        }
        long nowTicks = System.Diagnostics.Stopwatch.GetTimestamp();
        long lastTicks = Interlocked.Read(ref s_lastTrimTicks);
        // Throttle rapid back-to-back gen-2 bursts unless FreeCapBytes was lowered or tracked bytes
        // exceed 2x the cap (so explicit cap drops in tests and real memory spikes trim immediately).
        bool capLowered = cap < lastCap;
        bool overDoubleCap = cap <= long.MaxValue / 2 && tracked > cap * 2;
        if (!capLowered && !overDoubleCap && lastTicks != 0 && nowTicks - lastTicks < s_minGen2TrimIntervalTicks)
        {
            Interlocked.Increment(ref Gen2TrimFastSkips);
            // A throttled collection must still be trimmed: an idle process may see no further gen-2 collection, and
            // the excess free arrays would then stay reachable for good. Retry once the interval has passed.
            ScheduleDeferredTrim(s_minGen2TrimIntervalTicks - (nowTicks - lastTicks));
            return false;
        }
        if (Interlocked.CompareExchange(ref s_trimInProgress, 1, 0) != 0)
        {
            Interlocked.Increment(ref Gen2TrimFastSkips);
            return false;
        }
        try
        {
            if (!Monitor.TryEnter(s_lock)) return false;
            try
            {
                TrimFree(cap);
            }
            finally
            {
                Monitor.Exit(s_lock);
            }
            Volatile.Write(ref s_lastTrimGen2, gen2);
            Interlocked.Exchange(ref s_lastTrimTicks, nowTicks);
            Interlocked.Exchange(ref s_lastTrimCapBytes, cap);
            Interlocked.Increment(ref Gen2Trims);
            return true;
        }
        finally
        {
            Volatile.Write(ref s_trimInProgress, 0);
        }
    }

    // One-shot retry of a gen-2 trim the throttle skipped. Created on the first throttled trim; at most one pending.
    private static Timer? s_deferredTrimTimer;
    private static readonly object s_deferredTrimTimerLock = new object();
    private static int s_deferredTrimScheduled;
    private static int s_deferredTrimFailures;

    // A deferred trim that did nothing (the tracker's lock was busy, another trim was running, or the trim threw) is
    // retried this many times in a row, one throttle interval apart; a later collection, rent or release tries again.
    internal const int MaxDeferredTrimRetries = 20;

    /// <summary>The delay before a retry of a deferred trim that did nothing: one throttle interval (settable by tests).</summary>
    internal static long DeferredTrimRetryTicks = s_minGen2TrimIntervalTicks;

    /// <summary>Whether a deferred trim is armed (for tests).</summary>
    internal static bool DeferredTrimPending => Volatile.Read(ref s_deferredTrimScheduled) != 0;

    private static void ScheduleDeferredTrim(long delayTicks)
    {
        if (Interlocked.Exchange(ref s_deferredTrimScheduled, 1) != 0) return;
        try
        {
            long delayMs = delayTicks * 1000 / System.Diagnostics.Stopwatch.Frequency + 1;
            int dueMs = (int)Math.Max(1, Math.Min(int.MaxValue, delayMs));
            Timer timer;
            // Created once, under a lock, so no second timer is ever made and nothing needs disposing.
            lock (s_deferredTrimTimerLock)
            {
                // Detached: the timer must not keep the ExecutionContext of whichever thread first got throttled.
                timer = s_deferredTrimTimer ??= DetachedContext.Run(
                    () => new Timer(static _ => OnDeferredTrim(OnGen2Collection), null, Timeout.Infinite, Timeout.Infinite));
            }
            timer.Change(dueMs, Timeout.Infinite);
        }
        catch
        {
            Volatile.Write(ref s_deferredTrimScheduled, 0);
            throw;
        }
    }

    /// <summary>
    /// The deferred trim. When <paramref name="trim"/> did nothing, another is armed one throttle interval later (up to
    /// <see cref="MaxDeferredTrimRetries"/> in a row), so an idle process does not keep its excess free arrays.
    /// </summary>
    internal static bool OnDeferredTrim(Func<bool> trim)
    {
        // Cleared first, so a retry that is throttled again (another trim ran meanwhile) can schedule the next one.
        Volatile.Write(ref s_deferredTrimScheduled, 0);
        if (RunGen2Trim(trim))
        {
            Volatile.Write(ref s_deferredTrimFailures, 0);
            return true;
        }
        if (Interlocked.Increment(ref s_deferredTrimFailures) < MaxDeferredTrimRetries)
        {
            // Contained like the trim itself: this runs on a timer thread. A no-op when the throttle already re-armed.
            RunGen2Trim(static () =>
            {
                ScheduleDeferredTrim(Interlocked.Read(ref DeferredTrimRetryTicks));
                return true;
            });
        }
        else
        {
            Volatile.Write(ref s_deferredTrimFailures, 0);
        }
        return false;
    }

    private static void RemoveLocked(Entry entry)
    {
        if (entry.Parked) { entry.Parked = false; s_parked--; }
        entry.State.TrackedArray = null;
        entry.Owner.Free();
        entry.Group.Remove(entry);
        if (entry.Group.Count == 0)
        {
            // Drop the empty group, so a run through many shapes does not keep a group per shape it ever saw.
            s_bySize.Remove((entry.Array.GetType().GetElementType()!, entry.Array.Length));
            s_groupAsked.Remove(entry.Group);
        }
        s_byArray.Remove(entry.Array);
        s_trackedBytes -= entry.Bytes;
        s_count--;
    }

    internal static void Poison(Array array)
    {
        switch (array)
        {
            case float[] f: f.AsSpan().Fill(float.NaN); break;
            case double[] d: d.AsSpan().Fill(double.NaN); break;
            // No poison value for integer types; zero at least erases the previous result's data.
            default: Array.Clear(array, 0, array.Length); break;
        }
    }
}
