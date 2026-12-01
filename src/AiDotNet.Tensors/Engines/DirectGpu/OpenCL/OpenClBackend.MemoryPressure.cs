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

        // AMD reports free KiB in the first cl_ulong. Some drivers also return the largest free block when
        // the caller requests a second word. Accept only a complete, plausible reading.
        const uint ClDeviceGlobalFreeMemoryAmd = 0x4039;
        ulong kib = 0;
        int status = OpenClNativeBindings.GetDeviceInfo(context.Device, ClDeviceGlobalFreeMemoryAmd,
            (UIntPtr)sizeof(ulong), (IntPtr)(&kib), out var returned);
        if (status != OpenClNativeBindings.CL_SUCCESS || returned.ToUInt64() != sizeof(ulong)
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
