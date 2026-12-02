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

    // The device minimum for maxComputeWorkGroupCountX: on a device at that limit, a 16,777,216-float copy (65,536
    // workgroups of 256) takes the transfer path. Capping it here reaches that path on any device.
    [SkippableTheory]
    [InlineData(true)]
    [InlineData(false)]
    public void A_wide_copy_inside_a_batch_keeps_the_work_recorded_before_it(bool atTheMinimumDispatchLimit)
    {
        var backend = Device() as AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend;
        Skip.If(backend is null, "No Vulkan device.");
        const int length = 16_777_216;
        using var a = backend.AllocateBuffer(new float[] { 7f });
        using var b = backend.AllocateBuffer(length);
        using var c = backend.AllocateBuffer(length);
        backend.Synchronize();
        using (atTheMinimumDispatchLimit ? AiDotNet.Tensors.Engines.DirectGpu.Vulkan.VulkanBackend.CapCopyWorkgroups(65_535) : null)
        {
            long transfersBefore = backend.TransferCopies;
            backend.BeginBatch();
            try
            {
                backend.Copy(a, 0, b, 0, 1);           // A compute dispatch, recorded into the batch.
                backend.Copy(b, 0, c, 0, length);      // The transfer path at the minimum limit, else a compute dispatch.
            }
            finally
            {
                backend.EndBatch();
            }
            if (atTheMinimumDispatchLimit)
                Assert.Equal(transfersBefore + 1, backend.TransferCopies);
        }
        backend.Synchronize();
        Assert.Equal(7f, backend.DownloadBuffer(b)[0]);
        Assert.Equal(7f, backend.DownloadBuffer(c)[0]);
    }
}
