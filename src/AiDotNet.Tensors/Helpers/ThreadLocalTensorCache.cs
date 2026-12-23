using System.Runtime.CompilerServices;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Thread-local zero-contention tensor buffer cache. After the first forward pass warms
/// up the cache, all subsequent operations get buffer reuse with zero allocation, zero GC,
/// and zero lock contention — completely invisible to callers.
///
/// This is the facade that makes <see cref="TensorAllocator.Rent{T}"/> zero-alloc without
/// any caller changes. The cache is per-thread and per-type, so float and double operations
/// maintain separate pools.
///
/// Flow:
/// 1. TensorAllocator.Rent(shape) → ThreadLocalTensorCache.TryRent(totalSize) → reuse or allocate
/// 2. TensorAllocator.Return(tensor) → ThreadLocalTensorCache.Return(array) → cache for reuse
/// </summary>
/// <remarks>
/// <para><b>Retention is bounded by bytes, not just by bucket depth.</b> This used to keep up to
/// <see cref="MaxBuffersPerSize"/> buffers per size and describe that as preventing "unbounded
/// memory growth". It did not: the key is an EXACT element count, nothing capped how many distinct
/// sizes a thread accumulated, and unlike the arena's cross-lifetime pool this one caches at ANY
/// size. A process that keeps meeting new shapes — a model-family test class, a service hosting
/// several models, a shape-polymorphic pipeline — therefore grew one bucket per size it had ever
/// seen and released none of them until someone called <see cref="Clear"/> by hand.
/// </para>
/// <para>
/// The cache now tracks retained bytes AND bucket count, evicting least-recently-touched buckets when
/// a return would push it past <see cref="MaxRetainedBytes"/> or <see cref="MaxBuckets"/>. Recency is a cheap monotonic counter stamped on the
/// bucket, so the hot path stays two dictionary operations and the O(buckets) trim runs only on the
/// rare return that actually hits the budget.
/// </para>
/// </remarks>
/// <typeparam name="T">The element type (float, double, etc.)</typeparam>
internal static class ThreadLocalTensorCache<T>
{
    /// <summary>
    /// Maximum buffers cached per size bucket per thread.
    /// 4 is sufficient for most forward passes (conv output, norm output, activation output, residual).
    /// </summary>
    private const int MaxBuffersPerSize = 4;

    /// <summary>
    /// Total bytes this thread may retain for this element type.
    /// </summary>
    /// <remarks>
    /// The cache exists to make the buffers of a single forward/backward reusable, so the budget only
    /// has to cover one pass's working set — 64 MiB is generous for that and small enough that a
    /// process cycling through many models cannot accumulate their combined working sets in Gen2.
    /// It is per (element type, thread), matching the <c>[ThreadStatic]</c> generic-static contract.
    /// </remarks>
    private const long MaxRetainedBytes = 64L * 1024 * 1024;

    /// <summary>
    /// Maximum size buckets this thread may keep for this element type.
    /// </summary>
    /// <remarks>
    /// The byte budget alone does not bound the dictionary. <see cref="TryRent"/> pops a buffer and
    /// drops <see cref="_retainedBytes"/> back down, so a caller that returns and immediately rents
    /// one buffer per distinct size holds zero bytes, never trips the budget, and would still leave
    /// one empty entry behind per size it ever touched — the same "bounded per bucket, unbounded in
    /// buckets" defect one level up. Measured before this cap: 4,000 sizes left 4,000 entries.
    ///
    /// The entry is deliberately NOT dropped the moment its last buffer is rented, which is the
    /// obvious alternative. A single buffer cycling return -> rent -> return is the hottest pattern
    /// this cache serves, and recreating the Bucket (and its Stack) on every return costs an
    /// allocation per cycle: measured at 1,212,984 bytes over 10,000 cycles, in the one place the
    /// whole class exists to keep allocation-free. Keeping the empty entry and bounding how many
    /// there can be gives both — the hot bucket survives because every rent stamps it as touched,
    /// and stale entries are evicted oldest-first.
    /// </remarks>
    private const int MaxBuckets = 1024;

    /// <summary>
    /// How far below <see cref="MaxRetainedBytes"/> / <see cref="MaxBuckets"/> an eviction reclaims
    /// to, so that hitting a limit does not make every subsequent return pay for another sweep.
    /// </summary>
    private const double TrimTargetFraction = 0.75;

    private static readonly int ElementSize = Unsafe.SizeOf<T>();

    private sealed class Bucket
    {
        internal readonly Stack<T[]> Buffers = new Stack<T[]>(MaxBuffersPerSize);

        internal long LastTouch;
    }

    /// <summary>
    /// Thread-local cache: size → bucket of reusable buffers.
    /// [ThreadStatic] ensures zero lock contention — each thread has its own cache.
    /// Generic type parameter ensures float[] and double[] caches are separate.
    /// </summary>
    [ThreadStatic]
    private static Dictionary<int, Bucket>? _cache;

    [ThreadStatic]
    private static long _retainedBytes;

    [ThreadStatic]
    private static long _touchCounter;

    /// <summary>Bytes currently retained on this thread for this element type. Diagnostic.</summary>
    internal static long RetainedBytes => _retainedBytes;

    /// <summary>Size buckets currently held on this thread for this element type. Diagnostic.</summary>
    internal static int BucketCount => _cache?.Count ?? 0;

    /// <summary>
    /// Tries to get a reusable buffer of exactly <paramref name="minSize"/> elements.
    /// Returns null if no cached buffer of that exact size is available.
    /// Zero contention — thread-local access only.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static T[]? TryRent(int minSize)
    {
        var array = Pop(minSize);
        // A parked array (a disposed result's) goes to a caller that does not track it, so its entry goes.
        if (array is not null) ResultBufferTracker.Unpark(array);
        return array;
    }

    /// <summary>
    /// <see cref="TryRent"/> for a tensor result: when the array is a disposed result's, parked with the tracker,
    /// <paramref name="owner"/> is the new result's owner over it (null otherwise, as for an explicitly returned array).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static T[]? TryRentForResult(int minSize, out ResultBufferOwner? owner)
    {
        var array = Pop(minSize);
        owner = array is null ? null : ResultBufferTracker.Reissue(array);
        return array;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static T[]? Pop(int minSize)
    {
        if (_cache is null) return null;

        if (_cache.TryGetValue(minSize, out var bucket) && bucket.Buffers.Count > 0)
        {
            var array = bucket.Buffers.Pop();
            _retainedBytes -= (long)array.Length * ElementSize;
            bucket.LastTouch = ++_touchCounter;
            // Re-issued to a new owner: drop any release mark the previous owner's data left behind.
            HostSync.ClearReleased(array);
            // ...and any derived CPU cache built from its previous contents (TryReturn bumped it too; a rent that did
            // not come through TryReturn still must not hit).
            Engines.Simd.SimdGemm.NoteArrayReused(array);
            return array;
        }

        return null;
    }

    /// <summary>
    /// An array of exactly <paramref name="size"/> elements: one this thread returned earlier, or a new
    /// one (uninitialized for value types, so callers that need zeros must clear it).
    /// </summary>
    /// <remarks>
    /// The allocators use this instead of <see cref="System.Buffers.ArrayPool{T}.Shared"/>, whose
    /// power-of-two buckets handed out arrays longer than the tensor, vector or matrix they backed.
    /// Arrays from here are not ArrayPool bucket sizes and must never be passed to ArrayPool.Return.
    /// </remarks>
#if NET5_0_OR_GREATER
    internal static T[] RentOrAllocateExact(int size)
    {
        var cached = TryRent(size);
        if (cached is not null) return cached;
        // A large miss takes the array of a result nobody disposed, once that result is gone (ResultBufferTracker):
        // reusing one costs the arithmetic only, where a fresh large array is page-faulted in and zeroed by the OS.
        if (ResultBufferTracker.Qualifies<T>(size) && ResultBufferTracker.TakeFree<T>(size) is { } free)
            return free;
        return RuntimeHelpers.IsReferenceOrContainsReferences<T>()
            ? new T[size]
            : GC.AllocateUninitializedArray<T>(size);
    }
#endif

    /// <summary>
    /// Returns a buffer to the thread-local cache for reuse.
    /// If the bucket for this size is full, or caching the buffer would exceed
    /// <see cref="MaxRetainedBytes"/> even after trimming, the buffer is not cached (let GC collect
    /// it or caller can fall through to ArrayPool.Return).
    /// </summary>
    /// <param name="array">The buffer.</param>
    /// <param name="parkState">
    /// The tracker state of a disposed result that owned the array: its entry is kept (parked) while the array is
    /// cached, so the next result is tracked again. Null for an explicit return, whose array leaves the tracker.
    /// </param>
    /// <returns>true if cached for reuse, false if not cached (caller should dispose otherwise).</returns>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool TryReturn(T[] array, ResultBufferState? parkState = null)
    {
        // The array's owner is done with it, cached or not: drop device copies keyed by it.
        PooledArrayRecycling.Notify(array);
        _cache ??= new Dictionary<int, Bucket>();

        int size = array.Length;
        long bytes = (long)size * ElementSize;

        // A single buffer larger than the whole budget is never worth evicting everything for.
        if (bytes > MaxRetainedBytes) return false;

        // Evict BEFORE get-or-add so a bucket this call creates cannot be dropped underneath it.
        // Count pressure is checked as well as bytes: renting drains bytes but leaves the entry.
        if (_retainedBytes + bytes > MaxRetainedBytes || _cache.Count >= MaxBuckets)
            Evict(bytes);

        if (!_cache.TryGetValue(size, out var bucket))
        {
            bucket = new Bucket();
            _cache[size] = bucket;
        }

        bucket.LastTouch = ++_touchCounter;

        if (bucket.Buffers.Count >= MaxBuffersPerSize)
            return false; // Bucket full, don't hoard

        if (_retainedBytes + bytes > MaxRetainedBytes)
            return false; // Still over budget after trimming — this thread is saturated

        // Taken: the next rent hands the array to another tensor, so drop its tracking entry, so a result that still
        // held the array can never also hand it back later. A declined array keeps its entry: the tracker reuses it
        // once its result is collected, as for any result nobody returned.
        if (parkState is null || !ResultBufferTracker.Park(array, parkState)) ResultBufferTracker.Untrack(array);
        bucket.Buffers.Push(array);
        _retainedBytes += bytes;
        return true;
    }

    /// <summary>
    /// Drops least-recently-touched buckets until retention leaves room for
    /// <paramref name="incomingBytes"/> and the dictionary is back under
    /// <see cref="MaxBuckets"/>, both with headroom to spare.
    /// </summary>
    /// <remarks>
    /// Oldest-first by touch stamp, so a bucket a caller is actively cycling survives even while
    /// momentarily empty — every rent stamps it — while entries left behind by shapes the thread has
    /// moved on from are the first to go.
    /// </remarks>
    private static void Evict(long incomingBytes)
    {
        var cache = _cache;
        if (cache is null || cache.Count == 0) return;

        long byteTarget = (long)(MaxRetainedBytes * TrimTargetFraction) - incomingBytes;
        if (byteTarget < 0) byteTarget = 0;
        int countTarget = (int)(MaxBuckets * TrimTargetFraction);

        var byAge = new List<KeyValuePair<int, Bucket>>(cache);
        byAge.Sort(static (left, right) => left.Value.LastTouch.CompareTo(right.Value.LastTouch));

        for (int i = 0; i < byAge.Count; i++)
        {
            if (_retainedBytes <= byteTarget && cache.Count <= countTarget) return;

            var bucket = byAge[i].Value;
            while (bucket.Buffers.Count > 0 && _retainedBytes > byteTarget)
            {
                var array = bucket.Buffers.Pop();
                _retainedBytes -= (long)array.Length * ElementSize;
                // Evicted to the GC: a parked entry would hold it strongly forever.
                ResultBufferTracker.Unpark(array);
            }

            // Drop the entry when it holds nothing — that is what relieves count pressure, and an
            // empty bucket is pure bookkeeping either way.
            if (bucket.Buffers.Count == 0) cache.Remove(byAge[i].Key);
        }
    }

    /// <summary>
    /// Clears all cached buffers for this thread and type.
    /// Call during shutdown or when memory pressure is detected.
    /// </summary>
    public static void Clear()
    {
        if (_cache is not null)
        {
            foreach (var bucket in _cache.Values)
                foreach (var array in bucket.Buffers) ResultBufferTracker.Unpark(array);
            _cache.Clear();
        }
        _retainedBytes = 0;
    }
}
