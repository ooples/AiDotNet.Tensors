using System.Collections.Concurrent;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Tensors.Helpers;

/// <summary>
/// Thread-local auto-caching tensor pool for zero-allocation eager operations.
/// When CpuEngine needs an output tensor, it checks this cache first.
/// If a matching-shape buffer exists, it's reused instead of allocating.
///
/// Hardware-adaptive: detects L1/L2/L3 cache sizes and available RAM
/// to set optimal caching thresholds:
///   - Tensors fitting in L2: cached aggressively (4 copies per shape)
///   - Tensors fitting in L3: cached moderately (2 copies per shape)
///   - Tensors exceeding L3 but under RAM budget: cached conservatively (1 copy)
///   - Tensors exceeding RAM budget: not cached
///
/// Thread-static to avoid contention. Configurable via CachePolicy.
/// </summary>
internal static class AutoTensorCache
{
    /// <summary>Whether auto-caching is enabled (default: true).</summary>
    internal static bool Enabled { get; set; } = true;

    internal enum CachePolicy
    {
        Auto,
        Aggressive,
        Conservative,
        Balanced
    }

    internal static CachePolicy Policy { get; set; } = CachePolicy.Auto;

    [ThreadStatic]
    private static ConcurrentDictionary<long, ConcurrentQueue<object>>? _pools;

    // O(1) counters per shape key — avoids O(n) ConcurrentQueue.Count on hot path
    // Thread-local so no locking needed
    [ThreadStatic]
    private static Dictionary<long, int>? _poolCounts;

    // Bytes all threads' pools hold, against MaxPooledBytes. Process-wide: the pools are per thread, and a parallel
    // kernel's workers each filled their own, so a per-thread budget multiplied by the worker count.
    private static long s_pooledBytes;

    // Clear() empties every thread's pools but can only reset the calling thread's shape counts; a thread whose epoch
    // is behind resets its own on its next rent or return, instead of refusing buffers against counts of emptied pools.
    private static int s_clearEpoch;
    [ThreadStatic]
    private static int _seenClearEpoch;

    /// <summary>
    /// Most bytes the cache holds across all shapes and threads (default 64 MB; <c>AIDOTNET_AUTOTENSORCACHE_MAX_BYTES</c>).
    /// </summary>
    /// <remarks>
    /// The per-shape copy limits bounded each shape, not the total: every distinct shape a model ever produced kept
    /// its copies for the life of the thread, so the total grew with the number of distinct shapes outside an arena
    /// (inside one, arena buffers are refused and this cache stays nearly empty). Large results already recycle through ResultBufferTracker, whose free list has the
    /// same 64 MB cap.
    /// </remarks>
    internal static long MaxPooledBytes
    {
        get => TensorMemoryOptions.AutoTensorCacheMaxBytes ?? DefaultMaxPooledBytes;
        set => TensorMemoryOptions.AutoTensorCacheMaxBytesOption.SetOrClear(value);
    }

    /// <summary>Bytes all threads' pools hold now, against <see cref="MaxPooledBytes"/>. Diagnostic.</summary>
    internal static long PooledBytes => System.Threading.Interlocked.Read(ref s_pooledBytes);

    /// <summary>The default of <see cref="MaxPooledBytes"/>: 64 MB, the same cap as ResultBufferTracker's free list.</summary>
    internal const long DefaultMaxPooledBytes = 64L << 20;

    private static void SyncClearEpoch()
    {
        int epoch = System.Threading.Volatile.Read(ref s_clearEpoch);
        if (_seenClearEpoch == epoch) return;
        _seenClearEpoch = epoch;
        _poolCounts?.Clear();
    }

    // Track all thread-local pools so Clear() can flush all threads, not just the caller's
    private static readonly List<PoolRegistration> _allPools = new();

    // This thread's entry in _allPools.
    [ThreadStatic]
    private static PoolRegistration? _registration;

    /// <summary>
    /// A thread's pools, held weakly so they die with the thread, and the bytes they hold, held strongly: a dead
    /// thread's tensors are unreachable, so its bytes leave the shared budget when its entry is reaped, or the budget
    /// would shrink by them for the life of the process.
    /// </summary>
    private sealed class PoolRegistration
    {
        public PoolRegistration(ConcurrentDictionary<long, ConcurrentQueue<object>> pools)
            => Pools = new WeakReference<ConcurrentDictionary<long, ConcurrentQueue<object>>>(pools);

        public WeakReference<ConcurrentDictionary<long, ConcurrentQueue<object>>> Pools { get; }

        public long Bytes;
    }

    // This thread's pools, created and registered on first use.
    private static ConcurrentDictionary<long, ConcurrentQueue<object>> ThreadPools(out PoolRegistration registration)
    {
        var pools = _pools;
        if (pools is not null && _registration is { } existing)
        {
            registration = existing;
            return pools;
        }

        pools = new ConcurrentDictionary<long, ConcurrentQueue<object>>();
        registration = new PoolRegistration(pools);
        _pools = pools;
        _registration = registration;
        lock (_allPools)
        {
            ReapDeadPools();
            _allPools.Add(registration);
        }

        return pools;
    }

    // Under the _allPools lock: drops the entries of threads that have exited, giving their bytes back to the budget.
    private static void ReapDeadPools()
    {
        for (int i = _allPools.Count - 1; i >= 0; i--)
        {
            var registration = _allPools[i];
            if (registration.Pools.TryGetTarget(out _)) continue;
            System.Threading.Interlocked.Add(ref s_pooledBytes, -System.Threading.Interlocked.Exchange(ref registration.Bytes, 0));
            _allPools.RemoveAt(i);
        }
    }

    // Moves bytes in or out of the shared budget and the owning thread's share of it.
    private static void AddPooledBytes(PoolRegistration registration, long bytes)
    {
        System.Threading.Interlocked.Add(ref s_pooledBytes, bytes);
        System.Threading.Interlocked.Add(ref registration.Bytes, bytes);
    }

    // ═══ Hardware-detected cache hierarchy ═══
    // These are computed once at startup from actual CPU cache sizes.

    /// <summary>L1 data cache size per core in bytes (typically 32-48KB).</summary>
    internal static readonly int L1CacheBytes;

    /// <summary>L2 cache size per core in bytes (typically 256KB-1MB).</summary>
    internal static readonly int L2CacheBytes;

    /// <summary>L3 cache size (shared) in bytes (typically 4-64MB).</summary>
    internal static readonly long L3CacheBytes;

    /// <summary>L4 cache / HBM size in bytes (0 if not present; 64MB-4GB on server platforms).</summary>
    internal static readonly long L4CacheBytes;

    /// <summary>Total available RAM in bytes.</summary>
    internal static readonly long AvailableRamBytes;

    // Derived limits per cache tier
    private static readonly int _maxPerShapeL2;   // copies for tensors fitting in L2
    private static readonly int _maxPerShapeL3;   // copies for tensors fitting in L3
    private static readonly int _maxPerShapeL4;   // copies for tensors fitting in L4/HBM
    private static readonly int _maxPerShapeRam;  // copies for tensors in RAM only
    private static readonly long _maxElementsL2;  // elements that fit in L2 (per core)
    private static readonly long _maxElementsL3;  // elements that fit in L3 (shared)
    private static readonly long _maxElementsL4;  // elements that fit in L4/HBM
    private static readonly long _maxElementsRam; // absolute max elements to cache

    // User-configurable overrides (0 = use auto-detected defaults)
    internal static long MaxElementsOverride { get; set; }
    internal static int MaxBuffersPerShapeOverride { get; set; }

    static AutoTensorCache()
    {
        // Detect hardware cache hierarchy
        var (l1, l2, l3) = DetectCacheSizes();
        L1CacheBytes = l1;
        L2CacheBytes = l2;
        L3CacheBytes = l3;
        AvailableRamBytes = GetAvailableMemoryBytes();

        // Detect L4/HBM: some server platforms (Sapphire Rapids, etc.) have
        // 64MB-4GB of on-package HBM acting as L4 cache
        L4CacheBytes = DetectL4Cache(AvailableRamBytes);

        int coreCount = Environment.ProcessorCount;

        // L2 tier: tensors fitting in a single core's L2
        // Highest reuse benefit — keep most copies
        _maxElementsL2 = L2CacheBytes / sizeof(float);  // e.g. 512KB → 128K floats
        _maxPerShapeL2 = Math.Min(6, coreCount >= 16 ? 4 : 3);

        // L3 tier: tensors fitting in shared L3
        // Good reuse but shared across cores
        _maxElementsL3 = L3CacheBytes / sizeof(float);  // e.g. 16MB → 4M floats
        _maxPerShapeL3 = 2;

        // L4/HBM tier: tensors fitting in on-package memory
        // Still faster than DRAM — worth caching
        _maxElementsL4 = L4CacheBytes > 0 ? L4CacheBytes / sizeof(float) : _maxElementsL3;
        _maxPerShapeL4 = L4CacheBytes > 0 ? 2 : 1;

        // RAM tier: tensors too large for any cache
        // Budget: min(1GB, RAM/8) per thread
        long ramBudget = Math.Min(1024L * 1024 * 1024, AvailableRamBytes / 8);
        _maxElementsRam = ramBudget / sizeof(float);
        _maxPerShapeRam = 1;
    }

    /// <summary>
    /// Gets the max cached tensors per shape, adaptive to tensor size and cache tier.
    /// </summary>
    internal static int GetMaxPerShape(long tensorElements)
    {
        if (MaxBuffersPerShapeOverride > 0) return MaxBuffersPerShapeOverride;

        int baseMax;
        if (tensorElements <= _maxElementsL2)
            baseMax = _maxPerShapeL2;       // Fits in L2 -> aggressive
        else if (tensorElements <= _maxElementsL3)
            baseMax = _maxPerShapeL3;       // Fits in L3 -> moderate
        else if (tensorElements <= _maxElementsL4)
            baseMax = _maxPerShapeL4;       // Fits in L4/HBM -> still worth caching
        else
            baseMax = _maxPerShapeRam;      // RAM only -> minimal

        return Policy switch
        {
            CachePolicy.Aggressive => baseMax + 2,
            CachePolicy.Conservative => Math.Max(1, baseMax / 2),
            CachePolicy.Balanced => 2,
            _ => baseMax // Auto
        };
    }

    /// <summary>
    /// Gets the max element count for cached tensors, based on cache hierarchy.
    /// </summary>
    internal static long MaxElementsPerTensor
    {
        get
        {
            if (MaxElementsOverride > 0) return MaxElementsOverride;
            return Policy switch
            {
                CachePolicy.Aggressive => _maxElementsRam,
                CachePolicy.Conservative => _maxElementsL3,
                CachePolicy.Balanced => _maxElementsL3,
                _ => _maxElementsRam // Auto: cache up to RAM budget
            };
        }
    }

    /// <summary>
    /// Gets a cached tensor with the given shape, or allocates a new one.
    /// The returned tensor's data is UNINITIALIZED — caller must overwrite.
    /// </summary>
    internal static Tensor<T> RentOrAllocate<T>(int[] shape)
    {
        if (!Enabled)
            return TensorAllocator.RentUninitialized<T>(shape);

        var pools = ThreadPools(out var registration);
        long key = ComputeKey<T>(shape);
        SyncClearEpoch();

        if (pools.TryGetValue(key, out var pool) && pool.TryDequeue(out var obj))
        {
            var tensor = (Tensor<T>)obj;
            AddPooledBytes(registration, -(long)tensor.Length * System.Runtime.CompilerServices.Unsafe.SizeOf<T>());
            // Decrement O(1) counter
            var counts = _poolCounts;
            if (counts is not null && counts.TryGetValue(key, out var cnt) && cnt > 0)
                counts[key] = cnt - 1;

            bool ownWritable = !tensor.IsView && tensor._storageOffset == 0
                && !tensor._storage.IsReadOnlyMapped && !tensor._storage.IsWritableMmapped
                && !tensor._storage.HasGpuBufferOwner
                && (tensor.Length == 0 || tensor.GetBackingArrayForCacheLookupUnsafe() is not null);
            if (ShapesMatch(tensor._shape, shape) && ownWritable)
            {
                // Clear mutable state from previous use to prevent stale metadata
                tensor.Grad = null;
                tensor.LazySource = null;
                tensor.GradFn = null;
                // A uniform-fill tag describes the previous owner's contents; the new owner writes its own.
                tensor.UniformFillValue = null;
                // A new owner: no derived cache built from the previous owner's values may serve it.
                Engines.Simd.SimdGemm.NoteArrayReused(tensor.GetBackingArrayForCacheLookupUnsafe());
                // The same storage and data vector come back, so device copies keyed by them (and stamped with the
                // storage's version) would still look current to the new owner.
                tensor._storage.IncrementGpuCacheVersionIfTracked();
                return tensor;
            }
            if (ownWritable)
            {
                pool.Enqueue(obj);
                AddPooledBytes(registration, (long)tensor.Length * System.Runtime.CompilerServices.Unsafe.SizeOf<T>());
                if (counts is not null)
                    counts[key] = (counts.TryGetValue(key, out var _cv) ? _cv : 0) + 1;
            }
        }

        return TensorAllocator.RentUninitialized<T>(shape);
    }

    /// <summary>
    /// Returns a tensor to the cache for reuse by future ops.
    /// Cache tier (L2/L3/RAM) determines how many copies are kept.
    /// </summary>
    internal static void Return<T>(Tensor<T> tensor)
    {
        // Never cache views, non-zero-offset slices, mmap-aliased, GPU-owned, or borrowed/non-array-backed
        // tensors: handing them out to an unrelated op would overwrite live external/parent data. Oversized
        // ArrayPool backing arrays (_storage.Length >= Length, _storageOffset == 0, !IsView) are owned.
        if (!Enabled || tensor == null || !tensor.IsContiguous || tensor.IsView || tensor._storageOffset != 0
            || tensor._storage.IsReadOnlyMapped || tensor._storage.IsWritableMmapped || tensor._storage.HasGpuBufferOwner)
            return;

        long elements = tensor.Length;
        if (elements > MaxElementsPerTensor)
            return;

        var backing = tensor.GetBackingArrayForCacheLookupUnsafe();
        if (elements > 0 && backing is null)
            return;

        // Tape-pinning safety check: when a tensor has a live GradFn, it
        // is the recorded output of an op that may still be needed by an
        // outstanding backward pass (especially for higher-order AD where
        // createGraph=true records gradient ops onto the tape and those
        // recorded ops reference this tensor as an input). Pooling such a
        // tensor would let the next RentOrAllocate hand the same buffer
        // out to an unrelated op which would overwrite the data the
        // recorded entry still needs to read. Refusing to pool here is
        // the .NET equivalent of PyTorch's refcount-based "alive while
        // referenced" lifecycle. The cleanup path in
        // GradientTape.ComputeGradientsViaGraphCore explicitly nulls
        // GradFn on forward intermediates BEFORE calling Return, so this
        // check is a safety net for callers that pool from inside the
        // backward (per-op intermediate pooling).
        if (tensor.GradFn is not null) return;
        // Device state must never ride along into the next rental. A tensor bound to a GPU buffer (a resident-step
        // binding, a view carrying its source's buffer, a device-owned tensor) or with a pending device->host download
        // would come back out of this process-wide pool still pointing at that buffer; the next op then resolves it
        // through the _gpuBuffer fast path and reads memory owned by something else - or freed, when the rental lands
        // in a later engine's work. Measured: a captured training step reported a NEGATIVE mean-squared loss late in a
        // long test process. TensorPool refuses these tensors for the same reason (PR #638).
        if (tensor._gpuBuffer is not null || tensor._device != TensorDevice.CPU) return;
        if (backing is not null && (HostSync.IsPending(backing) || TensorArena.IsArenaIssued(backing))) return;

        var pools = ThreadPools(out var registration);
        long key = ComputeKey<T>(tensor._shape);

        // Use O(1) counter instead of O(n) pool.Count, checking capacity before pool creation.
        SyncClearEpoch();
        var counts = _poolCounts ??= new Dictionary<long, int>();
        int currentCount = (counts.TryGetValue(key, out var _cv) ? _cv : 0);
        int maxCopies = GetMaxPerShape(elements);
        if (currentCount >= maxCopies) return;

        long bytes = elements * System.Runtime.CompilerServices.Unsafe.SizeOf<T>();
        // Reserve the bytes first, so concurrent returns from parallel workers cannot all pass the check together.
        if (System.Threading.Interlocked.Add(ref s_pooledBytes, bytes) > MaxPooledBytes)
        {
            System.Threading.Interlocked.Add(ref s_pooledBytes, -bytes);
            return;
        }
        if (!pools.TryGetValue(key, out var pool))
            pool = pools.GetOrAdd(key, _ => new ConcurrentQueue<object>());
        System.Threading.Interlocked.Add(ref registration.Bytes, bytes);
        // Its owner is done with it and the next rent hands it to an unrelated op: drop what is keyed by its array.
        if (backing is not null) PooledArrayRecycling.Notify(backing);
        pool.Enqueue(tensor);
        counts[key] = currentCount + 1;
    }

    /// <summary>Clears all cached tensors across all threads, releasing memory immediately.</summary>
    /// <remarks>
    /// Each tensor's bytes leave the budget as it leaves its pool, the way a rent's do. Zeroing the total instead raced
    /// the pools' other users, which take no lock: a return counted after the zeroing then dropped by the emptying left
    /// bytes counted with no tensor, and a rent subtracting after the zeroing drove the total below zero.
    /// </remarks>
    internal static void Clear()
    {
        _poolCounts?.Clear(); // Reset O(1) counters so Return() accepts buffers again
        System.Threading.Interlocked.Increment(ref s_clearEpoch);
        lock (_allPools)
        {
            ReapDeadPools();
            foreach (var registration in _allPools)
                if (registration.Pools.TryGetTarget(out var pools))
                    Drain(registration, pools);
        }
    }

    /// <summary>
    /// The bytes every thread's pools hold, counted tensor by tensor. Diagnostic: with no rent or return running it
    /// equals <see cref="PooledBytes"/>.
    /// </summary>
    internal static long CountPooledBytes()
    {
        long total = 0;
        lock (_allPools)
        {
            foreach (var registration in _allPools)
                if (registration.Pools.TryGetTarget(out var pools))
                    foreach (var queue in pools.Values)
                        foreach (var pooled in queue)
                            total += BytesOf(pooled);
        }

        return total;
    }

    // Empties every queue but keeps the queues: removing one could drop a tensor a concurrent return just counted.
    private static void Drain(PoolRegistration registration, ConcurrentDictionary<long, ConcurrentQueue<object>> pools)
    {
        foreach (var queue in pools.Values)
            while (queue.TryDequeue(out var pooled))
                AddPooledBytes(registration, -BytesOf(pooled));
    }

    // The bytes a pooled tensor holds against the budget, as Return counted them: Length * sizeof(T). Clear-only, so
    // the per-element-type delegate is built by reflection once and cached.
    private static readonly ConcurrentDictionary<Type, Func<object, long>> s_bytesOf = new();

    private static long BytesOf(object pooled) => s_bytesOf.GetOrAdd(pooled.GetType(), type =>
    {
        for (var t = type; t is not null; t = t.BaseType)
        {
            if (t.IsGenericType && t.GetGenericTypeDefinition() == typeof(Tensor<>))
            {
                var method = typeof(AutoTensorCache).GetMethod(nameof(TensorBytes),
                    System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Static);
                if (method is not null)
                    return (Func<object, long>)method.MakeGenericMethod(t.GetGenericArguments()[0])
                        .CreateDelegate(typeof(Func<object, long>));
            }
        }

        return _ => 0;
    })(pooled);

    private static long TensorBytes<T>(object tensor) =>
        (long)((Tensor<T>)tensor).Length * System.Runtime.CompilerServices.Unsafe.SizeOf<T>();

    /// <summary>Compute a fast hash key from shape + type.</summary>
    private static long ComputeKey<T>(int[] shape)
    {
        long hash = unchecked((long)0xcbf29ce484222325L);
        hash ^= typeof(T).GetHashCode();
        hash *= 0x100000001b3L;
        for (int i = 0; i < shape.Length; i++)
        {
            hash ^= shape[i];
            hash *= 0x100000001b3L;
        }
        hash ^= shape.Length;
        hash *= 0x100000001b3L;
        return hash;
    }

    private static bool ShapesMatch(int[] a, int[] b)
    {
        if (a.Length != b.Length) return false;
        for (int i = 0; i < a.Length; i++)
            if (a[i] != b[i]) return false;
        return true;
    }

    /// <summary>
    /// Detects CPU cache sizes (L1, L2, L3) using runtime introspection.
    /// Falls back to common defaults if detection fails.
    /// </summary>
    private static (int l1, int l2, long l3) DetectCacheSizes()
    {
        // Defaults based on modern CPUs (2020+):
        // L1: 32KB data per core, L2: 512KB per core, L3: 16MB shared
        int defaultL1 = 32 * 1024;
        int defaultL2 = 512 * 1024;
        long defaultL3 = 16L * 1024 * 1024;

        try
        {
#if NET8_0_OR_GREATER
            // .NET 8+ has System.Runtime.Intrinsics.X86.X86Base.CpuId for cache detection
            // But the simplest reliable approach is environment-based heuristics
            if (System.Runtime.Intrinsics.X86.X86Base.IsSupported)
            {
                // ProcessorCount includes hyperthreads — estimate physical cores
                int logicalCores = Environment.ProcessorCount;
                int physicalCores = Math.Max(1, logicalCores / 2); // SMT/HT gives 2x

                // Scale L3 by physical cores (each core contributes ~2MB L3 slice)
                // AMD Zen 2/3: ~4MB L3 per core (CCX-based, 16MB per 4-core CCX)
                // AMD Zen 4: ~4MB L3 per core (32MB per CCD)
                // Intel 12th+: ~1.5-2.5MB L3 per core
                long l3Estimate = physicalCores * 4L * 1024 * 1024; // ~4MB per physical core
                l3Estimate = Math.Min(l3Estimate, 128L * 1024 * 1024); // Cap at 128MB

                // L1/L2 per core:
                // AMD Zen 2/3: L1=32KB, L2=512KB
                // AMD Zen 4: L1=32KB, L2=1MB
                // Intel 12th+: L1=48KB, L2=1.25MB
                // Intel 13th+: L1=48KB, L2=2MB (P-cores)
                // Default to AMD Zen 2/3 (most common for compute workloads)
                int l1 = 32 * 1024;   // 32KB — safe conservative default
                int l2 = 512 * 1024;  // 512KB — AMD Zen 2/3 default

                // Detect if Intel (has wider L2)
                // Simple heuristic: check if SSE4.2 + no FMA3 fallback needed
                // This isn't reliable, so just use physical cores as proxy:
                // High core count (24+) = likely server/Intel with bigger L2
                if (physicalCores >= 24)
                {
                    l1 = 48 * 1024;    // Intel P-core style
                    l2 = 2048 * 1024;  // Intel 13th gen+ P-core L2
                }
                else if (physicalCores >= 12)
                {
                    l2 = 1024 * 1024;  // Could be AMD Zen 4 or Intel 12th
                }

                return (l1, l2, l3Estimate);
            }
#endif
#if NET5_0_OR_GREATER
            // Try /sys/devices/system/cpu on Linux for exact cache sizes
            if (OperatingSystem.IsLinux())
            {
                return DetectCacheSizesLinux() ?? (defaultL1, defaultL2, defaultL3);
            }
#endif
        }
        catch
        {
            // Detection failed — use defaults
        }

        return (defaultL1, defaultL2, defaultL3);
    }

    private static (int l1, int l2, long l3)? DetectCacheSizesLinux()
    {
        try
        {
            // Read from /sys/devices/system/cpu/cpu0/cache/
            int l1 = 32 * 1024, l2 = 512 * 1024;
            long l3 = 16L * 1024 * 1024;

            string basePath = "/sys/devices/system/cpu/cpu0/cache";
            if (System.IO.Directory.Exists(basePath))
            {
                foreach (var indexDir in System.IO.Directory.GetDirectories(basePath))
                {
                    string levelFile = System.IO.Path.Combine(indexDir, "level");
                    string sizeFile = System.IO.Path.Combine(indexDir, "size");
                    string typeFile = System.IO.Path.Combine(indexDir, "type");

                    if (!System.IO.File.Exists(levelFile) || !System.IO.File.Exists(sizeFile))
                        continue;

                    string level = System.IO.File.ReadAllText(levelFile).Trim();
                    string sizeStr = System.IO.File.ReadAllText(sizeFile).Trim();
                    string type = System.IO.File.Exists(typeFile) ? System.IO.File.ReadAllText(typeFile).Trim() : "";

                    long sizeBytes = ParseCacheSize(sizeStr);
                    if (sizeBytes <= 0) continue;

                    if (level == "1" && type == "Data")
                        l1 = (int)sizeBytes;
                    else if (level == "2")
                        l2 = (int)sizeBytes;
                    else if (level == "3")
                        l3 = sizeBytes;
                }
                return (l1, l2, l3);
            }
            return null;
        }
        catch { return null; }
    }

    private static long ParseCacheSize(string sizeStr)
    {
        // Parse "32K", "512K", "16384K", "16M"
        if (string.IsNullOrEmpty(sizeStr)) return 0;
        sizeStr = sizeStr.Trim();
        if (sizeStr.EndsWith("K", StringComparison.OrdinalIgnoreCase))
        {
            if (long.TryParse(sizeStr.Substring(0, sizeStr.Length - 1), out long kb))
                return kb * 1024;
        }
        else if (sizeStr.EndsWith("M", StringComparison.OrdinalIgnoreCase))
        {
            if (long.TryParse(sizeStr.Substring(0, sizeStr.Length - 1), out long mb))
                return mb * 1024 * 1024;
        }
        else if (long.TryParse(sizeStr, out long bytes))
        {
            return bytes;
        }
        return 0;
    }

    /// <summary>
    /// Detects L4/HBM cache. Server platforms like Intel Sapphire Rapids
    /// have 64MB-4GB of on-package HBM. Detected via core count + RAM heuristics.
    /// </summary>
    private static long DetectL4Cache(long totalRam)
    {
        // L4/HBM detection heuristics:
        // - Very high core count (64+) with massive RAM (512GB+) → likely server with HBM
        // - 32+ cores with 128GB+ → possible HBM
        // For now, return 0 since we can't reliably detect HBM from managed code.
        // On Linux, /sys/devices/system/cpu/cpu0/cache/index4 would indicate L4.
        int cores = Environment.ProcessorCount;
#if NET5_0_OR_GREATER
        if (OperatingSystem.IsLinux())
        {
            try
            {
                string l4Path = "/sys/devices/system/cpu/cpu0/cache/index4";
                if (System.IO.Directory.Exists(l4Path))
                {
                    string sizeFile = System.IO.Path.Combine(l4Path, "size");
                    if (System.IO.File.Exists(sizeFile))
                    {
                        string sizeStr = System.IO.File.ReadAllText(sizeFile).Trim();
                        long bytes = ParseCacheSize(sizeStr);
                        if (bytes > 0) return bytes;
                    }
                }
            }
            catch { }
        }
#endif
        // Heuristic: very high-end server with 64+ cores likely has HBM
        if (cores >= 64 && totalRam > 256L * 1024 * 1024 * 1024)
            return 256L * 1024 * 1024; // Assume 256MB HBM as conservative estimate

        return 0; // No L4 detected
    }

    private static long GetAvailableMemoryBytes()
    {
        try
        {
#if NET5_0_OR_GREATER
            var gcInfo = GC.GetGCMemoryInfo();
            return gcInfo.TotalAvailableMemoryBytes;
#else
            return GC.GetTotalMemory(false) * 16; // rough estimate for net471
#endif
        }
        catch
        {
            return 8L * 1024 * 1024 * 1024; // Default: 8GB
        }
    }
}
