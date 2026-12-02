// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu;

/// <summary>
/// Device-memory pressure (#1154): reading free memory, and releasing device buffers that only unreachable managed
/// objects still hold (their finalizers free them). A backend whose driver cannot report free memory answers
/// <see cref="TryGetDeviceMemory"/> false, so pressure-gated reclamation never triggers there.
/// </summary>
internal interface IDeviceMemoryPressure
{
    /// <summary>Free and total device memory in bytes, or false when the driver cannot report them.</summary>
    bool TryGetDeviceMemory(out ulong free, out ulong total);

    /// <summary>Runs the finalizer sweep when free memory is below a fifth of the device, with back-off.</summary>
    void ReclaimUnderPressure();

    /// <summary>Runs the finalizer sweep unconditionally.</summary>
    void ReclaimNow();

    /// <summary>
    /// Frees the device buffers this backend's pool retains for reuse (torch.cuda.empty_cache): no tensor holds them,
    /// so it is safe while other threads run ops. Returns how many were freed; a backend without a pool frees none.
    /// </summary>
    int ReleaseCachedBuffers();

    /// <summary>True when the backend's allocator already reclaims and retries on an out-of-memory failure.</summary>
    bool ReclaimsOnAllocationFailure { get; }
}

/// <summary>The sweep every backend runs: finalizers release device buffers unreachable managed objects held.</summary>
internal static class DeviceMemorySweep
{
    // A first resident step drains reusable buffers separately. Defer the process-wide full collections only
    // when both the library and the driver confirm little memory could be returned, even counting other processes.
    internal static bool CanDeferFirstPlanSweep(IDeviceMemoryPressure pressure, DevicePrimitives.DeviceMemoryAccount? account)
    {
        if (!pressure.ReclaimsOnAllocationFailure || account is null || !account.HasActivity
            || account.LimitBytes.HasValue || account.AllocatedBytes >= DeviceMemoryReclaim.CollectAfterDeviceBytes)
            return false;

        return pressure.TryGetDeviceMemory(out ulong free, out ulong total)
            && total > 0 && free <= total && free > total / 5
            && total - free < (ulong)DeviceMemoryReclaim.CollectNowAfterDeviceBytes;
    }

    public static void Run()
    {
        System.GC.Collect();
        System.GC.WaitForPendingFinalizers();
        System.GC.Collect();
    }
}
