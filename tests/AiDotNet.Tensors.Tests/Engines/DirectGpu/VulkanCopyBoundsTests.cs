using System;
using AiDotNet.Tensors.Engines.DirectGpu;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Vulkan device copies: the range checks hold for offsets near int.MaxValue (an int sum would wrap and let an
/// out-of-range compute copy through), and a copy larger than one dispatch's workgroup limit still completes.
/// </summary>
[Collection("VulkanGlobalState")]
public sealed class VulkanCopyBoundsTests
{
    private static IDirectGpuBackend? Device()
    {
        try
        {
            var backend = AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend.Instance;
            return backend.Initialize() ? backend : null;
        }
        catch (Exception unavailable) when (unavailable is DllNotFoundException or InvalidOperationException or NotSupportedException)
        {
            return null;
        }
    }

    [SkippableFact]
    public void An_offset_whose_int_sum_wraps_is_refused()
    {
        var backend = Device();
        Skip.If(backend is null, "No Vulkan device.");
        using var source = backend.AllocateBuffer(new float[] { 1f });
        using var destination = backend.AllocateBuffer(new float[] { 2f });
        Assert.Throws<ArgumentOutOfRangeException>(() => backend.Copy(source, int.MaxValue, destination, 0, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => backend.Copy(source, 0, destination, int.MaxValue, 1));
        backend.Synchronize();
        Assert.Equal(2f, backend.DownloadBuffer(destination)[0]);
    }

    [SkippableFact]
    public void A_copy_wider_than_one_dispatch_completes()
    {
        var backend = Device();
        Skip.If(backend is null, "No Vulkan device.");
        // 65,536 workgroups of 256: one more than the minimum maxComputeWorkGroupCountX.
        const int length = 16_777_216;
        var values = new float[length];
        for (int i = 0; i < length; i++) values[i] = i % 9973;
        using var source = backend.AllocateBuffer(values);
        using var destination = backend.AllocateBuffer(length);
        backend.Copy(source, 0, destination, 0, length);
        backend.Synchronize();
        var back = backend.DownloadBuffer(destination);
        foreach (int i in new[] { 0, 1, 255, 256, length / 2, length - 257, length - 1 })
            Assert.Equal(values[i], back[i]);
    }
}
