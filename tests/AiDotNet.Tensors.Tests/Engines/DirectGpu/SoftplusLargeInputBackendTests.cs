// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// <see cref="IDirectGpuBackend.Softplus"/> and <see cref="IDirectGpuBackend.SoftplusBackward"/> of every backend on
/// inputs past the float32 range of <c>exp</c> (<c>exp(x)</c> overflows to +inf for x &gt; 88.7, where an unguarded
/// <c>log(1 + exp(x))</c> returns +inf instead of x) and on large negative inputs, against a float64 reference:
/// <c>max(x, 0) + log1p(exp(-|x|))</c> forward and <c>g * sigmoid(x)</c> backward. A backend whose runtime is absent
/// skips (a failure under AIDOTNET_REQUIRE_GPU_TESTS=1); a runtime that is present but fails to initialize fails.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class SoftplusLargeInputBackendTests
{
    private static readonly float[] Inputs =
    {
        -100f, -20f, 0f, 20f, 88.7f, 89f, 100f, 1e4f,
        88.0f, 88.8f, 90.0f, 200.0f, 1000.0f, 3.0e38f, 20.5f, 15.0f, 1.0f, -1.0f, -15.0f, -20.5f, -88.0f, -1000.0f,
        -3.0e38f,
    };

    private static bool RequireGpu =>
        string.Equals(Environment.GetEnvironmentVariable("AIDOTNET_REQUIRE_GPU_TESTS"), "1", StringComparison.Ordinal);

    // The runtime is absent: a skip, except where the lane exists to run the backend.
    private static void Absent(string reason)
    {
        if (RequireGpu)
            throw new InvalidOperationException(reason + " (AIDOTNET_REQUIRE_GPU_TESTS=1 requires the backend).");
        Skip.If(true, reason);
    }

    private static double SoftplusReference(double x) => Math.Max(x, 0.0) + Math.Log(1.0 + Math.Exp(-Math.Abs(x)));

    private static double SigmoidReference(double x)
    {
        double e = Math.Exp(-Math.Abs(x));
        return (x >= 0 ? 1.0 : e) / (1.0 + e);
    }

    private static bool IsFinite(float v) => !float.IsNaN(v) && !float.IsInfinity(v);

    private static float[] Gradients()
    {
        var g = new float[Inputs.Length];
        for (int i = 0; i < g.Length; i++) g[i] = 1f - 0.75f * (i % 3);   // 1, 0.25, -0.5
        return g;
    }

    private static void AssertForward(string name, float[] actual)
    {
        for (int i = 0; i < Inputs.Length; i++)
        {
            double x = Inputs[i];
            double expected = SoftplusReference(x);
            float y = actual[i];
            Assert.True(IsFinite(y), $"{name}: softplus({x:R}) = {y:R}, expected {expected:R}.");
            Assert.True(y >= 0f, $"{name}: softplus({x:R}) = {y:R} is negative.");
            double tolerance = 1e-6 * Math.Max(1.0, Math.Abs(expected)) + 1e-6;
            Assert.True(Math.Abs(y - expected) <= tolerance, $"{name}: softplus({x:R}) = {y:R}, expected {expected:R}.");
        }
    }

    private static void AssertBackward(string name, float[] gradOutput, float[] actual)
    {
        for (int i = 0; i < Inputs.Length; i++)
        {
            double x = Inputs[i];
            double expected = gradOutput[i] * SigmoidReference(x);
            float y = actual[i];
            Assert.True(IsFinite(y), $"{name}: softplus'({x:R}) * {gradOutput[i]} = {y:R}, expected {expected:R}.");
            Assert.True(Math.Abs(y - expected) <= 2e-6,
                $"{name}: softplus'({x:R}) * {gradOutput[i]} = {y:R}, expected {expected:R}.");
        }
    }

    private static void Check(IDirectGpuBackend backend)
    {
        string name = backend.GetType().Name;
        var g = Gradients();
        using var input = backend.AllocateBuffer(Inputs);
        using var output = backend.AllocateBuffer(new float[Inputs.Length]);
        using var gradOutput = backend.AllocateBuffer(g);
        using var gradInput = backend.AllocateBuffer(new float[Inputs.Length]);
        backend.Softplus(input, output, Inputs.Length);
        backend.SoftplusBackward(gradOutput, input, gradInput, Inputs.Length);
        backend.Synchronize();
        AssertForward(name, backend.DownloadBuffer(output));
        AssertBackward(name, g, backend.DownloadBuffer(gradInput));
    }

    [Fact]
    public void Cpu_Softplus_ForwardAndBackward_MatchTheFloat64Reference()
    {
        var engine = new CpuEngine();
        var g = Gradients();
        var x = new Tensor<float>(Inputs, new[] { Inputs.Length });
        AssertForward("CpuEngine<float>", engine.Softplus(x).ToArray());
        AssertBackward("CpuEngine<float>", g,
            engine.SoftplusBackward(new Tensor<float>(g, new[] { g.Length }), x).ToArray());

        var xd = new Tensor<double>(Array.ConvertAll(Inputs, v => (double)v), new[] { Inputs.Length });
        var yd = engine.Softplus(xd).ToArray();
        for (int i = 0; i < Inputs.Length; i++)
        {
            double expected = SoftplusReference(Inputs[i]);
            Assert.True(Math.Abs(yd[i] - expected) <= 1e-15 * Math.Max(1.0, Math.Abs(expected)),
                $"CpuEngine<double>: softplus({Inputs[i]:R}) = {yd[i]:R}, expected {expected:R}.");
        }
    }

    [SkippableFact]
    public void Cuda_Softplus_ForwardAndBackward_MatchTheFloat64Reference()
    {
        if (!CudaBackend.IsCudaAvailable) { Absent("CUDA driver or NVRTC is not available."); return; }
        using var backend = new CudaBackend();
        Assert.True(backend.IsAvailable,
            "CUDA and NVRTC are present, but the CUDA backend failed to initialize: " + backend.InitializationError);
        Check(backend);
    }

    [SkippableFact]
    public void Hip_Softplus_ForwardAndBackward_MatchTheFloat64Reference()
    {
        if (!HipBackend.IsHipAvailable) { Absent("The HIP runtime is not available."); return; }
        using var backend = new HipBackend();
        Assert.True(backend.IsAvailable, "The HIP runtime is present, but the HIP backend failed to initialize.");
        Check(backend);
    }

    [SkippableFact]
    public void OpenCl_Softplus_ForwardAndBackward_MatchTheFloat64Reference()
    {
        // A GPU device, or (AIDOTNET_OPENCL_ALLOW_CPU=1, as on the POCL lane) a CPU device the backend may bind.
        if (!OpenClNativeBindings.IsGpuAvailable) { Absent("No OpenCL device the backend may bind."); return; }
        using var backend = new OpenClBackend();
        Assert.True(backend.IsAvailable,
            "An OpenCL device is present, but the OpenCL backend failed to initialize: " + backend.InitializationError);
        Check(backend);
    }

    [SkippableFact]
    public void Vulkan_Softplus_ForwardAndBackward_MatchTheFloat64Reference()
    {
        if (!VulkanDevicePrimitives.IsAvailable) { Absent("The Vulkan loader is not available."); return; }
        var backend = VulkanBackend.Instance;   // process-wide singleton: not disposed here
        // A loader without a device (no ICD, or lavapipe not installed) initializes to false rather than throwing.
        if (!backend.Initialize()) { Absent("The Vulkan loader has no usable device."); return; }
        Assert.True(backend.IsGlslCompilerAvailable, "Vulkan initialized, but its GLSL compiler is unavailable.");
        Check(backend);
    }

    [SkippableFact]
    public void Metal_Softplus_ForwardAndBackward_MatchTheFloat64Reference()
    {
        if (!RuntimeInformation.IsOSPlatform(OSPlatform.OSX) || !MetalDevice.IsMetalAvailable)
        {
            Absent("Metal is not available.");
            return;
        }
        using var backend = new MetalBackend();
        Assert.True(backend.IsAvailable, "A Metal device is present, but the Metal backend failed to initialize.");
        Check(backend);
    }

#if NET7_0_OR_GREATER
    [SkippableFact]
    public void WebGpu_Softplus_ForwardAndBackward_MatchTheFloat64Reference()
    {
        // The real backend executing on Dawn; shared, so not disposed. A Dawn that fails to start throws.
        Check(DawnHostedWebGpu.BackendOrSkip());
    }
#endif
}
