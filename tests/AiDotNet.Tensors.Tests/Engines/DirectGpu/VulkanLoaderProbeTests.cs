// Copyright (c) CrowdTrainer LLC. All rights reserved.

using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// <see cref="VulkanDevicePrimitives.IsAvailable"/> (the loader probe) must report Vulkan wherever the Vulkan backend
/// initializes. The probe used to run from a field initializer, before its static constructor registered the resolver
/// that maps "vulkan-1" to libvulkan.so.1, so it answered false on every Linux host, lavapipe included.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class VulkanLoaderProbeTests
{
    [SkippableFact]
    public void LoaderProbe_ReportsVulkan_WhereverTheBackendInitializes()
    {
        var backend = VulkanBackend.Instance;   // process-wide singleton: not disposed here
        Skip.IfNot(backend.Initialize(), "The Vulkan backend does not initialize on this host.");
        Assert.True(VulkanDevicePrimitives.IsAvailable,
            "VulkanBackend initialized, but the Vulkan loader probe reports no Vulkan loader.");
        Assert.True(VulkanSparseBackend.IsAvailable, "VulkanSparseBackend.IsAvailable disagrees with the backend.");
    }
}
