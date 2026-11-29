// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines.DevicePrimitives;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Tests.Engines.DirectGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DevicePrimitives;

/// <summary>
/// #1803: on Windows (WDDM) a CUDA process can reserve more device memory than the GPU has, and the driver backs the
/// excess with shared system memory instead of failing; steps then slow down many times over with nothing reported.
/// The device counters now carry the device's physical memory, a reserve past it (with what else uses the device) is
/// warned about once per device, and <see cref="GpuMemoryBudget.PoolReleaseThresholdBytes"/> trims the CUDA pool back
/// at syncs.
/// </summary>
[Collection(GpuMemoryStatsGlobalStateCollection.Name)]
public sealed class GpuOversubscriptionTests
{
    [Fact]
    public void A_reserve_past_the_devices_memory_is_reported_once()
    {
        var account = DeviceMemoryAccount.For("oversubscriptiontest", 0);
        account.DeviceTotalBytes = 1_000_000;
        account.ResetOversubscriptionForTests(otherUsageBytes: 200_000);
        long warningsBefore = GpuMemoryStats.OversubscriptionWarnings;
        var raised = new List<GpuMemorySnapshot>();
        Action<GpuMemorySnapshot> handler = raised.Add;
        GpuMemoryStats.DeviceOversubscribed += handler;
        using var warnings = new LegacyEnvironmentSwitchTests.WarningRecorder("oversubscriptiontest:0 is oversubscribed");
        long reserved = 0;
        try
        {
            account.Reserve(700_000);
            reserved += 700_000;
            Assert.Equal(0, warnings.Count);   // 700 KB + 200 KB of other usage fits in 1 MB
            Assert.False(GpuMemoryStats.Snapshot("oversubscriptiontest:0").IsOversubscribed);

            account.Reserve(200_000);
            reserved += 200_000;
            account.Reserve(300_000);
            reserved += 300_000;

            Assert.Equal(1, warnings.Count);
            Assert.Equal(warningsBefore + 1, GpuMemoryStats.OversubscriptionWarnings);
            var reported = Assert.Single(raised);
            Assert.Equal("oversubscriptiontest:0", reported.Device);
            Assert.Equal(1_000_000, reported.DeviceTotalBytes);
            Assert.Equal(200_000, reported.DeviceOtherBytes);
            Assert.True(reported.IsOversubscribed);

            var snapshot = GpuMemoryStats.Snapshot("oversubscriptiontest:0");
            Assert.True(snapshot.IsOversubscribed);
            Assert.Equal(1_200_000, snapshot.ReservedBytes);
        }
        finally
        {
            GpuMemoryStats.DeviceOversubscribed -= handler;
            account.Unreserve(reserved);
            account.ResetOversubscriptionForTests();
        }
    }

    [Fact]
    public void Other_usage_is_remeasured_so_a_process_that_starts_later_is_counted_and_one_that_exits_is_not()
    {
        var account = DeviceMemoryAccount.CreateDetachedForTests("remeasuretest:0");
        account.DeviceTotalBytes = 1_000_000;
        long used = 100_000;   // the device's used memory as the probe reports it (this reserve included)
        account.SetUsageProbe(() => used, sysmemFallbackPossible: true);
        account.ResetOversubscriptionForTests(otherUsageBytes: 0);
        using var warnings = new LegacyEnvironmentSwitchTests.WarningRecorder("remeasuretest:0 is oversubscribed");
        long reserved = 0;
        try
        {
            // Another process held 500 KB when the reserve was first checked, then exits: with only the first reading
            // a 550 KB reserve + 500 KB would warn falsely; re-measured (100 KB of other usage) it fits.
            used = 600_000;
            account.Reserve(100_000); reserved += 100_000;
            Assert.Equal(500_000, account.OtherUsageBytes);
            used = 550_000 + 100_000;
            account.ResetOversubscriptionForTests(account.OtherUsageBytes);   // forget the rate limit, keep the reading
            account.Reserve(450_000); reserved += 450_000;
            Assert.Equal(0, warnings.Count);
            Assert.Equal(100_000, account.OtherUsageBytes);

            // A process that starts later takes 700 KB: re-measured, a 550 KB reserve + 700 KB other > 1 MB.
            used = 550_001 + 700_000;
            account.ResetOversubscriptionForTests(account.OtherUsageBytes);
            account.Reserve(1); reserved += 1;
            Assert.Equal(1, warnings.Count);
        }
        finally
        {
            account.Unreserve(reserved);
            account.SetUsageProbe(null, sysmemFallbackPossible: true);
        }
    }

    [Fact]
    public void Where_the_driver_fails_an_over_reserve_instead_of_backing_it_nothing_warns()
    {
        var account = DeviceMemoryAccount.CreateDetachedForTests("tcctest:0");
        account.DeviceTotalBytes = 1_000_000;
        account.SetUsageProbe(null, sysmemFallbackPossible: false);
        account.ResetOversubscriptionForTests(otherUsageBytes: 900_000);
        using var warnings = new LegacyEnvironmentSwitchTests.WarningRecorder("tcctest:0 is oversubscribed");
        try
        {
            account.Reserve(500_000);
            Assert.Equal(0, warnings.Count);
        }
        finally
        {
            account.Unreserve(500_000);
        }
    }

    [Fact]
    public void Stats_report_the_reserve_beside_the_devices_total()
    {
        var total = GpuMemoryStats.Stats();
        Assert.True(total.ContainsKey("reserved_bytes.all.current"));
        Assert.True(total.ContainsKey("device_total_bytes"));
        Assert.True(total.ContainsKey("device_other_bytes"));
        Assert.True(total.ContainsKey("device_oversubscribed"));
    }

    [SkippableFact]
    public void Cuda_a_pool_reserve_forced_past_physical_memory_warns_once()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA driver or NVRTC is unavailable.");
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "The CUDA backend did not initialize.");
        Skip.IfNot(backend.UsesStreamOrderedAllocation, "This CUDA backend allocates synchronously.");
        string device = GpuMemoryStats.Snapshot(backend).Device;
        Assert.True(DeviceMemoryAccount.TryGet(device, out var account));
        Assert.Equal(backend.GlobalMemoryBytes, GpuMemoryStats.Stats(backend)["device_total_bytes"]);
        account.ResetOversubscriptionForTests(account.OtherUsageBytes);
        long warningsBefore = GpuMemoryStats.OversubscriptionWarnings;
        using var warnings = new LegacyEnvironmentSwitchTests.WarningRecorder(device + " is oversubscribed");

        // Each request asks the driver for the whole device plus 512 MB: only a driver that backs device memory with
        // system memory (WDDM's sysmem fallback) grants it, and then the reserve is past physical memory.
        CudaBackend.AllocationBytesOverrideForTests = (ulong)backend.GlobalMemoryBytes + (512UL << 20);
        IGpuBuffer? first = null, second = null;
        try
        {
            try { first = backend.AllocateBuffer(1024); }
            catch (GpuOutOfMemoryException)
            {
                Skip.If(true, "The driver refuses an allocation past the device's memory (no sysmem fallback here).");
            }
            Assert.Equal(1, warnings.Count);
            Assert.Equal(warningsBefore + 1, GpuMemoryStats.OversubscriptionWarnings);
            Assert.True(GpuMemoryStats.Snapshot(backend).IsOversubscribed);
            Assert.Equal(1, GpuMemoryStats.Stats(backend)["device_oversubscribed"]);

            try { second = backend.AllocateBuffer(1024); }
            catch (GpuOutOfMemoryException) { /* the fallback has room for one such request only: nothing more to see */ }
            Assert.Equal(1, warnings.Count);   // once per device, however far the reserve grows
        }
        finally
        {
            CudaBackend.AllocationBytesOverrideForTests = null;
            second?.Dispose();
            first?.Dispose();
            ((IDeviceMemoryPressure)backend).ReleaseCachedBuffers();
            account.ResetOversubscriptionForTests(account.OtherUsageBytes);
        }
    }

    [SkippableFact]
    public void Cuda_a_pool_release_threshold_returns_the_reserve_toward_live_use_at_a_sync()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA driver or NVRTC is unavailable.");
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "The CUDA backend did not initialize.");
        Skip.IfNot(backend.UsesStreamOrderedAllocation, "This CUDA backend allocates synchronously.");
        const int Buffers = 4;
        const int Floats = 64 * 1024 * 1024 / sizeof(float);   // 64 MB each
        const long Released = (long)Buffers * Floats * sizeof(float);
        try
        {
            // Keep everything first: the freed 256 MB stays reserved in the pool after the sync.
            GpuMemoryBudget.PoolReleaseThresholdBytes = long.MaxValue;
            AllocateAndFree(backend, Buffers, Floats);
            long kept = GpuMemoryStats.Stats(backend)["reserved_bytes.all.current"];
            var keptPool = backend.StreamOrderedPoolBytesForTests();
            Assert.True(keptPool.Reserved - keptPool.Used >= Released,
                $"The pool did not keep the {Released} freed bytes: backing/used {keptPool}.");

            // A zero threshold: the next sync returns what nothing uses.
            GpuMemoryBudget.PoolReleaseThresholdBytes = 0;
            backend.ReturnPooledBuffersToDriverPoolForTests();
            long trimmed = GpuMemoryStats.Stats(backend)["reserved_bytes.all.current"];
            var trimmedPool = backend.StreamOrderedPoolBytesForTests();
            Assert.True(kept - trimmed >= Released,
                $"reserved_bytes.all.current fell from {kept} to {trimmed}, less than the {Released} bytes nothing uses.");
            Assert.True(trimmedPool.Reserved - trimmedPool.Used < Released / Buffers,
                $"The pool still caches {trimmedPool.Reserved - trimmedPool.Used} unused bytes after the sync: backing/used {trimmedPool}.");
        }
        finally
        {
            GpuMemoryBudget.ResetPoolReleaseThresholdForTests();
            CudaBackend.ApplyPoolReleaseThresholdToLiveBackends();
            GpuMemoryBudget.ResetPoolReleaseThresholdForTests();   // forget the reading the apply made
        }
    }

    private static void AllocateAndFree(CudaBackend backend, int count, int floats)
    {
        var buffers = new List<IGpuBuffer>();
        for (int i = 0; i < count; i++) buffers.Add(backend.AllocateBuffer(floats));
        foreach (var buffer in buffers) buffer.Dispose();
        // The host-side reuse pool parks the freed buffers; return them to the driver pool and wait for those frees.
        backend.ReturnPooledBuffersToDriverPoolForTests();
    }
}
