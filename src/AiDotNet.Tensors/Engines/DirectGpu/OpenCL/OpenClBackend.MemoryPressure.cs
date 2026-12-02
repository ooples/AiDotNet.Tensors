// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

public sealed partial class OpenClBackend : IDeviceMemoryPressure
{
    unsafe bool IDeviceMemoryPressure.TryGetDeviceMemory(out ulong free, out ulong total)
    {
        free = 0; total = 0;
        var context = _context;
        if (context is null || GlobalMemoryBytes <= 0 || !context.Extensions.Contains("cl_amd_device_attribute_query"))
            return false;

        // AMD reports free KiB in the first cl_ulong. ROCm also returns the largest free block as a second one, and
        // refuses (CL_INVALID_VALUE) a destination too small for both, so room for two is passed; a driver that
        // returns one fills the first. Accept only a complete, plausible first reading.
        const uint ClDeviceGlobalFreeMemoryAmd = 0x4039;
        ulong* words = stackalloc ulong[2];
        int status = OpenClNativeBindings.GetDeviceInfo(context.Device, ClDeviceGlobalFreeMemoryAmd,
            (UIntPtr)(2 * sizeof(ulong)), (IntPtr)words, out var returned);
        ulong kib = words[0];
        if (status != OpenClNativeBindings.CL_SUCCESS || returned.ToUInt64() < sizeof(ulong)
            || kib > (ulong)GlobalMemoryBytes / 1024)
            return false;
        free = kib * 1024;
        total = (ulong)GlobalMemoryBytes;
        return true;
    }

    void IDeviceMemoryPressure.ReclaimUnderPressure()
    {
    }

    void IDeviceMemoryPressure.ReclaimNow() => DeviceMemorySweep.Run();

    int IDeviceMemoryPressure.ReleaseCachedBuffers()
    {
        DrainCollectedBuffers();
        int drained = _bufferPool.DrainAll();
        // A drained buffer still used by queued work is retired behind a completion marker, not freed: wait for those
        // markers so the memory is actually released when this returns.
        _context?.WaitAndReleaseRetiredMemory();
        return drained;
    }

    /// <remarks>AllocateReclaiming collects unreachable buffers, drains the pool and retries once on out-of-memory.</remarks>
    bool IDeviceMemoryPressure.ReclaimsOnAllocationFailure => true;
}
