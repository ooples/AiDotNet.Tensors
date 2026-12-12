#if NET6_0_OR_GREATER
// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// <see cref="IDirectGpuBackend.Softplus"/> of every backend on inputs past the float32 range of <c>exp</c>
/// (<c>exp(x)</c> overflows to +inf for x &gt; 88.7), where an unguarded <c>log(1 + exp(x))</c> returns +inf instead
/// of x, and on large negative inputs, where it must stay finite and non-negative. Checked against a float64 stable
/// reference, <c>max(x, 0) + log1p(exp(-|x|))</c>.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class SoftplusLargeInputBackendTests
{
    private static readonly float[] Inputs =
    {
        88.0f, 88.8f, 89.0f, 90.0f, 100.0f, 200.0f, 1000.0f, 3.0e38f,
        20.5f, 15.0f, 1.0f, 0.0f, -1.0f, -15.0f, -20.5f, -88.0f, -100.0f, -1000.0f,
    };

    private static void Check(IDirectGpuBackend backend)
    {
        using var input = backend.AllocateBuffer(Inputs);
        using var output = backend.AllocateBuffer(new float[Inputs.Length]);
        backend.Softplus(input, output, Inputs.Length);
        backend.Synchronize();
        var actual = backend.DownloadBuffer(output);
        for (int i = 0; i < Inputs.Length; i++)
        {
            double x = Inputs[i];
            double expected = Math.Max(x, 0.0) + Math.Log(1.0 + Math.Exp(-Math.Abs(x)));
            float y = actual[i];
            Assert.True(float.IsFinite(y), $"{backend.GetType().Name}: softplus({x}) = {y}, expected {expected}.");
            Assert.True(y >= 0f, $"{backend.GetType().Name}: softplus({x}) = {y} is negative.");
            double tolerance = 1e-6 * Math.Max(1.0, Math.Abs(expected)) + 1e-6;
            Assert.True(Math.Abs(y - expected) <= tolerance,
                $"{backend.GetType().Name}: softplus({x}) = {y}, expected {expected}.");
        }
    }

    [SkippableFact]
    public void Cuda_Softplus_LargeInputs_AreFinite()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void Hip_Softplus_LargeInputs_AreFinite()
    {
        using var backend = new HipBackend();
        Skip.IfNot(backend.IsAvailable, "HIP is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void OpenCl_Softplus_LargeInputs_AreFinite()
    {
        using var backend = new OpenClBackend();
        Skip.IfNot(backend.IsAvailable, "OpenCL is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void Vulkan_Softplus_LargeInputs_AreFinite()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void Metal_Softplus_LargeInputs_AreFinite()
    {
        Skip.IfNot(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS(), "Metal is only available on macOS/iOS.");
        using var backend = new MetalBackend();
        Skip.IfNot(backend.IsAvailable, "Metal is not available.");
        Check(backend);
    }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_Softplus_LargeInputs_AreFinite()
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();   // the real backend, executing on Dawn; shared, so not disposed
        Check(backend);
    }
#endif
}
#endif
