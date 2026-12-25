// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu;

namespace AiDotNet.Tensors.Engines.DevicePrimitives;

/// <summary>
/// GPU memory stats — mirrors <c>torch.cuda.memory_stats()</c> +
/// <c>memory_summary()</c> + <c>memory_snapshot()</c>. Aggregates state
/// from every backend allocator (CUDA caching allocator, ROCm caching
/// allocator, the in-process <c>TensorArena</c>, the GPU workspace
/// pool) so a snapshot during a training step lists every allocation
/// across every backend, satisfying #219's acceptance criterion:
/// "Memory snapshot: snapshot during a training step lists all
/// <c>TensorArena</c> + <c>GpuWorkspace</c> allocations with correct
/// sizes."
///
/// <para>The CPU-side memory profiler from #220 covers
/// <c>TensorAllocator</c> + in-process arena and is wired in by the
/// follow-up integration commit once #220 lands; this facade owns the
/// GPU-allocator surface independently so it ships with #219 alone.</para>
/// </summary>
public static class GpuMemoryStats
{
    private static readonly object _lock = new();
    private static long _peakBytes;
    private static long _currentBytes;
    private static long _totalBytes;
    private static long _activeAllocations;
    // Per-allocator counters keyed by the label passed to
    // RecordAllocation/RecordFree (e.g. "cuda_caching", "cuda_pinned_host",
    // "rocm_caching", "gpu_workspace"). Without this, every backend's
    // state collapsed into the global aggregates and the
    // "backend-by-backend snapshot" #219 promised was unreachable from
    // outside. Updated under the same _lock as the aggregates.
    private static readonly Dictionary<string, AllocatorState> _byAllocator = new(StringComparer.Ordinal);

    private sealed class AllocatorState
    {
        public long CurrentBytes;
        public long PeakBytes;
        public long TotalBytes;
        public long ActiveAllocations;
    }

    /// <summary>
    /// Bytes currently held by every labelled allocator: the device buffers each GPU backend has handed out
    /// (<c>cuda_caching</c>, <c>hip_caching</c>, <c>opencl_device</c>, <c>metal_device</c>, <c>vulkan_device</c>,
    /// <c>webgpu_device</c>), plus the allocators that report through <see cref="RecordAllocation"/> (page-locked host
    /// staging, workspaces). The device labels together equal <see cref="GpuMemorySnapshot.AllocatedBytes"/> of
    /// <see cref="Snapshot()"/>; per device, read <see cref="Snapshot(IDirectGpuBackend)"/>.
    /// </summary>
    public static long CurrentBytes
    {
        get { lock (_lock) return _currentBytes; }
    }

    /// <summary>Maximum <see cref="CurrentBytes"/> observed since
    /// <see cref="ResetPeakStats"/>.</summary>
    public static long PeakBytes
    {
        get { lock (_lock) return _peakBytes; }
    }

    /// <summary>Lifetime sum of bytes allocated.</summary>
    public static long TotalAllocatedBytes
    {
        get { lock (_lock) return _totalBytes; }
    }

    /// <summary>Number of currently-live allocations.</summary>
    public static long ActiveAllocations
    {
        get { lock (_lock) return _activeAllocations; }
    }

    /// <summary>Allocator hook — call after a successful GPU
    /// allocation. Backends (CUDA caching allocator, GPU workspace,
    /// ROCm allocator) call into this to publish their state.</summary>
    public static void RecordAllocation(string allocator, long bytes)
    {
        if (allocator is null) throw new ArgumentNullException(nameof(allocator));
        if (bytes <= 0)
            throw new ArgumentOutOfRangeException(nameof(bytes),
                $"Allocation byte count must be > 0; got {bytes}. A negative or zero value would silently corrupt the live-byte counter.");
        lock (_lock)
        {
            _currentBytes += bytes;
            _totalBytes += bytes;
            _activeAllocations++;
            if (_currentBytes > _peakBytes) _peakBytes = _currentBytes;

            if (!_byAllocator.TryGetValue(allocator, out var state))
            {
                state = new AllocatorState();
                _byAllocator[allocator] = state;
            }
            state.CurrentBytes += bytes;
            state.TotalBytes += bytes;
            state.ActiveAllocations++;
            if (state.CurrentBytes > state.PeakBytes) state.PeakBytes = state.CurrentBytes;
        }
    }

    /// <summary>
    /// Device-buffer hook: a backend handed <paramref name="bytes"/> of device memory to a caller. Called by every
    /// device account (see <c>DeviceMemoryAccount.Acquire</c>), so all backends feed the aggregate the same way.
    /// </summary>
    internal static void RecordDeviceAcquire(string allocator, long bytes)
    {
        if (bytes <= 0) return;
        lock (_lock)
        {
            _currentBytes += bytes;
            _totalBytes += bytes;
            _activeAllocations++;
            if (_currentBytes > _peakBytes) _peakBytes = _currentBytes;
            if (!_byAllocator.TryGetValue(allocator, out var state))
            {
                state = new AllocatorState();
                _byAllocator[allocator] = state;
            }
            state.CurrentBytes += bytes;
            state.TotalBytes += bytes;
            state.ActiveAllocations++;
            if (state.CurrentBytes > state.PeakBytes) state.PeakBytes = state.CurrentBytes;
        }
    }

    /// <summary>
    /// Device-buffer hook: a caller gave back a buffer <see cref="RecordDeviceAcquire"/> counted. Unlike
    /// <see cref="RecordFree"/> it never throws: it runs from buffer disposal and finalizers, and after a
    /// <see cref="Reset"/> the label holds less than the buffers still live, so it removes at most what the label
    /// holds.
    /// </summary>
    internal static void RecordDeviceRelinquish(string allocator, long bytes)
    {
        if (bytes <= 0) return;
        lock (_lock)
        {
            if (!_byAllocator.TryGetValue(allocator, out var state) || state.ActiveAllocations <= 0)
                return;
            long removed = Math.Min(bytes, state.CurrentBytes);
            state.CurrentBytes -= removed;
            state.ActiveAllocations--;
            _currentBytes -= removed;
            _activeAllocations--;
        }
    }

    /// <summary>Free hook — pairs with <see cref="RecordAllocation"/>.</summary>
    public static void RecordFree(string allocator, long bytes)
    {
        if (allocator is null) throw new ArgumentNullException(nameof(allocator));
        if (bytes <= 0)
            throw new ArgumentOutOfRangeException(nameof(bytes),
                $"Free byte count must be > 0; got {bytes}. A negative or zero value would silently corrupt the live-byte counter.");
        lock (_lock)
        {
            // Verify the per-allocator state exists AND covers this free
            // BEFORE mutating the global counters — without this guard,
            // a backend with a stale allocator label or a double-free
            // would silently drive _currentBytes / _activeAllocations
            // negative. Mismatches mean the backend's Alloc/Free
            // bookkeeping is broken; surface that as an
            // InvalidOperationException rather than swallowing the drift.
            if (!_byAllocator.TryGetValue(allocator, out var state))
                throw new InvalidOperationException(
                    $"RecordFree called for unknown allocator '{allocator}' — no matching RecordAllocation seen. " +
                    "This indicates the calling backend's allocator labels don't pair between Alloc/Free.");
            if (bytes > state.CurrentBytes || state.ActiveAllocations <= 0)
                throw new InvalidOperationException(
                    $"Mismatched free for allocator '{allocator}': free bytes={bytes}, " +
                    $"current per-allocator bytes={state.CurrentBytes}, active count={state.ActiveAllocations}. " +
                    "Possible double-free or wrong-size free.");

            _currentBytes -= bytes;
            _activeAllocations--;
            state.CurrentBytes -= bytes;
            state.ActiveAllocations--;
        }
    }

    /// <summary>Resets every peak counter to its current value: the labelled allocators', every device's and the
    /// host-shadow peak.</summary>
    public static void ResetPeakStats()
    {
        lock (_lock)
        {
            _peakBytes = _currentBytes;
            foreach (var state in _byAllocator.Values)
                state.PeakBytes = state.CurrentBytes;
        }
        DeviceMemoryAccount.Total.ResetPeaks();
        foreach (var device in DeviceMemoryAccount.Devices) device.ResetPeaks();
        HostShadowMemory.ResetPeak();
    }

    /// <summary>Resets the peak counters of <paramref name="backend"/>'s device and the host-shadow peak, as
    /// <c>torch.cuda.reset_peak_memory_stats(device)</c>.</summary>
    public static void ResetPeakStats(IDirectGpuBackend backend)
    {
        AccountOf(backend).ResetPeaks();
        HostShadowMemory.ResetPeak();
    }

    /// <summary>
    /// Free and total memory of <paramref name="backend"/>'s device as its driver reports them (cuMemGetInfo on CUDA,
    /// hipMemGetInfo on HIP): what every process on the device uses, as <c>nvidia-smi</c> shows, where
    /// <see cref="Snapshot(IDirectGpuBackend)"/> counts this process's allocators. False when the backend's driver
    /// reports no free memory (Metal, WebGPU).
    /// </summary>
    public static bool TryGetDeviceMemory(IDirectGpuBackend backend, out long freeBytes, out long totalBytes)
    {
        if (backend is null) throw new ArgumentNullException(nameof(backend));
        freeBytes = totalBytes = 0;
        if (backend is not IDeviceMemoryPressure pressure || !pressure.TryGetDeviceMemory(out ulong free, out ulong total))
            return false;
        freeBytes = (long)free;
        totalBytes = (long)total;
        return true;
    }

    /// <summary>Device memory summed over every GPU device the process has used.</summary>
    public static GpuMemorySnapshot Snapshot() => DeviceMemoryAccount.Total.Snapshot();

    /// <summary>Device memory of <paramref name="backend"/>'s device. Backend instances on one device share it.</summary>
    public static GpuMemorySnapshot Snapshot(IDirectGpuBackend backend) => AccountOf(backend).Snapshot();

    /// <summary>Device memory of the named device (see <see cref="DeviceNames"/>), such as <c>cuda:0</c>.</summary>
    public static GpuMemorySnapshot Snapshot(string device)
    {
        if (device is null) throw new ArgumentNullException(nameof(device));
        if (!DeviceMemoryAccount.TryGet(device, out var account))
            throw new ArgumentException($"No GPU device named '{device}' has memory counters in this process.", nameof(device));
        return account.Snapshot();
    }

    /// <summary>The devices this process has allocated memory on, <c>backend:index</c> in lower case.</summary>
    public static IReadOnlyList<string> DeviceNames
    {
        get
        {
            var devices = DeviceMemoryAccount.Devices;
            var names = new List<string>(devices.Length);
            for (int i = 0; i < devices.Length; i++)
            {
                if (devices[i].HasActivity)
                    names.Add(devices[i].Device);
            }
            names.Sort(StringComparer.Ordinal);
            return names;
        }
    }

    private static DeviceMemoryAccount AccountOf(IDirectGpuBackend backend)
    {
        if (backend is null) throw new ArgumentNullException(nameof(backend));
        return backend is IDeviceMemoryAccounted accounted
            ? accounted.MemoryAccount
            : throw new NotSupportedException($"{backend.GetType().Name} does not report device memory.");
    }

    /// <summary>Drops every counter back to zero. Used for test
    /// isolation; production code shouldn't call this mid-training.</summary>
    public static void Reset()
    {
        lock (_lock)
        {
            _peakBytes = 0;
            _currentBytes = 0;
            _totalBytes = 0;
            _activeAllocations = 0;
            _byAllocator.Clear();
        }
    }

    /// <summary>
    /// Snapshot of every per-allocator counter set, keyed by allocator
    /// label. The dictionary is a deep copy taken under the lock — safe
    /// to enumerate / serialise without holding any state from this
    /// type. Mirrors PyTorch's per-pool entries in <c>memory_stats()</c>.
    /// </summary>
    public static IReadOnlyDictionary<string, IReadOnlyDictionary<string, long>> StatsByAllocator()
    {
        lock (_lock)
        {
            var result = new Dictionary<string, IReadOnlyDictionary<string, long>>(_byAllocator.Count, StringComparer.Ordinal);
            foreach (var kv in _byAllocator)
            {
                result[kv.Key] = new Dictionary<string, long>(4)
                {
                    ["allocated_bytes.current"] = kv.Value.CurrentBytes,
                    ["allocated_bytes.peak"]    = kv.Value.PeakBytes,
                    ["allocated_bytes.total"]   = kv.Value.TotalBytes,
                    ["active.current"]          = kv.Value.ActiveAllocations,
                };
            }
            return result;
        }
    }

    /// <summary>
    /// Human-readable summary suitable for emitting from
    /// <c>memory_summary()</c>-style debug calls.
    /// </summary>
    public static string Summary()
    {
        lock (_lock)
        {
            return $"GPU Memory Summary\n" +
                   $"  Current:    {_currentBytes:N0} B\n" +
                   $"  Peak:       {_peakBytes:N0} B\n" +
                   $"  Total Alloc:{_totalBytes:N0} B\n" +
                   $"  Active:     {_activeAllocations:N0} allocations\n";
        }
    }

    /// <summary>Returns a serializable per-counter dictionary, mirroring
    /// PyTorch's <c>memory_stats()</c> shape.</summary>
    public static IReadOnlyDictionary<string, long> Stats()
    {
        lock (_lock)
        {
            return new Dictionary<string, long>(15)
            {
                ["allocated_bytes.current"] = _currentBytes,
                ["allocated_bytes.peak"]    = _peakBytes,
                ["allocated_bytes.total"]   = _totalBytes,
                ["active.current"]          = _activeAllocations,
            }.WithDevice(DeviceMemoryAccount.Total.Snapshot());
        }
    }

    /// <summary>The device keys of <see cref="Stats()"/> for <paramref name="backend"/>'s device, named as
    /// <c>torch.cuda.memory_stats(device)</c> names them.</summary>
    public static IReadOnlyDictionary<string, long> Stats(IDirectGpuBackend backend)
        => new Dictionary<string, long>(11).WithDevice(Snapshot(backend));

    private static Dictionary<string, long> WithDevice(this Dictionary<string, long> stats, GpuMemorySnapshot device)
    {
        stats["allocated_bytes.all.current"] = device.AllocatedBytes;
        stats["allocated_bytes.all.peak"] = device.PeakAllocatedBytes;
        stats["reserved_bytes.all.current"] = device.ReservedBytes;
        stats["reserved_bytes.all.peak"] = device.PeakReservedBytes;
        stats["num_device_alloc"] = device.DeviceAllocations;
        stats["num_device_free"] = device.DeviceFrees;
        stats["host_shadow_bytes.current"] = device.HostShadowBytes;
        stats["host_shadow_bytes.peak"] = device.PeakHostShadowBytes;
        stats["device_total_bytes"] = device.DeviceTotalBytes;
        stats["device_other_bytes"] = device.DeviceOtherBytes;
        stats["device_oversubscribed"] = device.IsOversubscribed ? 1 : 0;
        return stats;
    }

    private static long s_oversubscriptionWarnings;

    /// <summary>
    /// Devices found oversubscribed so far: this process's reserved memory plus what else used the device exceeded its
    /// physical memory (<see cref="GpuMemorySnapshot.IsOversubscribed"/>). Each device is reported once per process,
    /// with a <see cref="System.Diagnostics.Trace"/> warning and <see cref="DeviceOversubscribed"/>.
    /// </summary>
    public static long OversubscriptionWarnings => Interlocked.Read(ref s_oversubscriptionWarnings);

    /// <summary>
    /// Raised, once per device per process, when a device is found oversubscribed after this process's reserve grew,
    /// with the device's snapshot. On Windows (WDDM) the driver backs the excess with shared system memory rather than
    /// failing an allocation, so GPU utilization drops and steps slow down with no error. Handlers run on the
    /// allocating thread and must not allocate device memory.
    /// </summary>
    public static event Action<GpuMemorySnapshot>? DeviceOversubscribed;

    internal static void ReportOversubscription(DeviceMemoryAccount account, long reserved, long other, long total)
    {
        Interlocked.Increment(ref s_oversubscriptionWarnings);
        System.Diagnostics.Trace.TraceWarning(
            $"[AiDotNet.Tensors] {account.Device} is oversubscribed: this process reserves {reserved:N0} bytes and other "
            + $"usage holds {other:N0} bytes of {total:N0} bytes of device memory. On Windows (WDDM) the driver backs the "
            + "excess with shared system memory, so kernels stall and steps slow down without an error. Release cached "
            + "memory (DirectGpuTensorEngine.ReleaseUnusedDeviceMemory) after a phase that allocates heavily, or set "
            + $"{nameof(GpuMemoryBudget)}.{nameof(GpuMemoryBudget.PoolReleaseThresholdBytes)} so the CUDA pool trims "
            + "back at stream syncs.");
        var handler = DeviceOversubscribed;
        if (handler is null) return;
        try { handler(account.Snapshot()); }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            System.Diagnostics.Trace.TraceWarning($"[AiDotNet.Tensors] A {nameof(DeviceOversubscribed)} handler threw: {ex.Message}");
        }
    }
}

/// <summary>A backend whose buffers feed the device counters of <see cref="GpuMemoryStats"/>.</summary>
internal interface IDeviceMemoryAccounted
{
    DeviceMemoryAccount MemoryAccount { get; }
}
