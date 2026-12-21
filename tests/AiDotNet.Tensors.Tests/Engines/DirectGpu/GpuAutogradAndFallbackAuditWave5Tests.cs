// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Ptx;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Parity and device-residency regression tests for GPU autograd paths (clamp/clip, pow, frac,
/// scalar equality/inequality under an active tape), the 2-kernel <c>ClampBackward</c> GPU route,
/// and the <c>BroadcastAddFirst</c>/<c>BroadcastMulFirst</c> vector-first contract.
/// </summary>
[Collection("VulkanGlobalState")]
public sealed class GpuAutogradAndFallbackAuditWave5Tests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;

    public GpuAutogradAndFallbackAuditWave5Tests(DirectGpuTensorEngineTestFixture fixture) => _fixture = fixture;

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void ClampAndClipUnderTape_MatchCpu_WithZeroHostReadbacks(bool useClip)
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        if (_fixture.Engine is not { } gpu)
        {
            Skip.If(true, "No GPU engine.");
            return;
        }

        var x = new Tensor<float>(new[] { 4, 8 });
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = -2.0f + i * (4.0f / (x.Length - 1));
        }

        // Exact boundary hits at -0.5 and 0.5 plus interior and clamped-out elements.
        x[0] = -0.5f;
        x[1] = 0.5f;
        x[2] = 0.0f;

        (float[] values, float[] grad) Run(IEngine engine, out long readback, out string sites)
        {
            var previous = AiDotNetEngine.Current;
            try
            {
                AiDotNetEngine.Current = engine;
                using var tape = new GradientTape<float>();
                // Stage input on device without changing boundary values (add 0).
                var resident = engine.TensorAddScalar(x, 0.0f);
                GpuLaunchProbe.Reset();
                var y = useClip
                    ? engine.TensorClip(resident, -0.5f, 0.5f)
                    : engine.TensorClamp(resident, -0.5f, 0.5f);
                var loss = engine.ReduceSum(engine.TensorMultiply(y, y), new[] { 0, 1 }, keepDims: false);
                var grads = tape.ComputeGradients(loss, new[] { x });
                var g = grads[x];
                readback = GpuLaunchProbe.ReadbackBytes;
                sites = string.Join("; ", GpuLaunchProbe.ReadbackSites);
                return (y.ToArray(), g.ToArray());
            }
            finally
            {
                AiDotNetEngine.Current = previous;
            }
        }

        var (cpuVal, cpuGrad) = Run(new CpuEngine(), out _, out _);
        bool savedCapture = GpuLaunchProbe.CaptureReadbackSites;
        bool savedThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        try
        {
            GpuLaunchProbe.CaptureReadbackSites = true;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            var (gpuVal, gpuGrad) = Run(gpu, out long readback, out string sites);

            Assert.True(readback == 0, $"{(useClip ? "TensorClip" : "TensorClamp")} fwd+bwd read back {readback} bytes: {sites}");
            AssertArraysClose(cpuVal, gpuVal, 1e-5f);
            AssertArraysClose(cpuGrad, gpuGrad, 1e-4f);
        }
        finally
        {
            GpuLaunchProbe.CaptureReadbackSites = savedCapture;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = savedThrow;
        }
    }

    [SkippableFact]
    public void PowAndFracUnderTape_MatchCpu_WithZeroHostReadbacks()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        if (_fixture.Engine is not { } gpu)
        {
            Skip.If(true, "No GPU engine.");
            return;
        }

        var x = new Tensor<float>(new[] { 4, 8 });
        for (int i = 0; i < x.Length; i++)
        {
            // Positive non-integers so both Pow(2.5) and Frac are smooth everywhere.
            x[i] = 0.25f + i * 0.13f;
        }

        (float[] powVal, float[] powGrad, float[] fracVal, float[] fracGrad) Run(IEngine engine, out long readback, out string sites)
        {
            var previous = AiDotNetEngine.Current;
            try
            {
                AiDotNetEngine.Current = engine;
                using var tape = new GradientTape<float>();
                var resident = engine.TensorAddScalar(x, 0.0f);
                GpuLaunchProbe.Reset();
                var p = engine.TensorPow(resident, 2.5f);
                var f = engine.TensorFrac(resident);
                var lossP = engine.ReduceSum(p, new[] { 0, 1 }, keepDims: false);
                var gp = tape.ComputeGradients(lossP, new[] { resident })[resident];
                var lossF = engine.ReduceSum(f, new[] { 0, 1 }, keepDims: false);
                var gf = tape.ComputeGradients(lossF, new[] { resident })[resident];
                readback = GpuLaunchProbe.ReadbackBytes;
                sites = string.Join("; ", GpuLaunchProbe.ReadbackSites);
                return (p.ToArray(), gp.ToArray(), f.ToArray(), gf.ToArray());
            }
            finally
            {
                AiDotNetEngine.Current = previous;
            }
        }

        var (cpuP, cpuGp, cpuF, cpuGf) = Run(new CpuEngine(), out _, out _);
        bool savedCapture = GpuLaunchProbe.CaptureReadbackSites;
        bool savedThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        try
        {
            GpuLaunchProbe.CaptureReadbackSites = true;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            var (gpuP, gpuGp, gpuF, gpuGf) = Run(gpu, out long readback, out string sites);

            Assert.True(readback == 0, $"TensorPow/TensorFrac fwd+bwd read back {readback} bytes: {sites}");
            AssertArraysClose(cpuP, gpuP, 1e-4f);
            AssertArraysClose(cpuGp, gpuGp, 1e-3f);
            AssertArraysClose(cpuF, gpuF, 1e-5f);
            AssertArraysClose(cpuGf, gpuGf, 1e-5f);
        }
        finally
        {
            GpuLaunchProbe.CaptureReadbackSites = savedCapture;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = savedThrow;
        }
    }

    [SkippableFact]
    public void ScalarEqualsAndNotEqualsUnderTape_MatchCpu_WithZeroHostReadbacks()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        if (_fixture.Engine is not { } gpu)
        {
            Skip.If(true, "No GPU engine.");
            return;
        }

        var x = new Tensor<float>(new[] { 4, 8 });
        for (int i = 0; i < x.Length; i++)
        {
            x[i] = (i % 5) switch
            {
                0 => 0.0f,
                1 => -1.0f,
                _ => i * 0.25f,
            };
        }

        (float[] eq, float[] neq) Run(IEngine engine, out long readback, out string sites)
        {
            var previous = AiDotNetEngine.Current;
            try
            {
                AiDotNetEngine.Current = engine;
                using var tape = new GradientTape<float>();
                var resident = engine.TensorAddScalar(x, 0.0f);
                GpuLaunchProbe.Reset();
                var eq = engine.TensorEquals(resident, 0.0f);
                var neq = engine.TensorNotEquals(resident, -1.0f);
                readback = GpuLaunchProbe.ReadbackBytes;
                sites = string.Join("; ", GpuLaunchProbe.ReadbackSites);
                return (eq.ToArray(), neq.ToArray());
            }
            finally
            {
                AiDotNetEngine.Current = previous;
            }
        }

        var (cpuEq, cpuNeq) = Run(new CpuEngine(), out _, out _);
        bool savedCapture = GpuLaunchProbe.CaptureReadbackSites;
        bool savedThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        try
        {
            GpuLaunchProbe.CaptureReadbackSites = true;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            var (gpuEq, gpuNeq) = Run(gpu, out long readback, out string sites);

            Assert.True(readback == 0, $"Scalar TensorEquals/TensorNotEquals under tape read back {readback} bytes: {sites}");
            Assert.Equal(cpuEq, gpuEq);
            Assert.Equal(cpuNeq, gpuNeq);
        }
        finally
        {
            GpuLaunchProbe.CaptureReadbackSites = savedCapture;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = savedThrow;
        }
    }

    [Fact]
    public void BroadcastFirstManifest_DescribesVectorFirstOperandOrder()
    {
        var addCell = Assert.Single(DirectPtxPointwiseCoverageManifest.All, c => c.Api == "CudaBackend.BroadcastAddFirst");
        var mulCell = Assert.Single(DirectPtxPointwiseCoverageManifest.All, c => c.Api == "CudaBackend.BroadcastMulFirst");

        Assert.Contains("vector[outer]", addCell.PhysicalLayout);
        Assert.Contains("[outer,inner]", addCell.PhysicalLayout);
        Assert.True(addCell.PhysicalLayout.IndexOf("vector[outer]", StringComparison.Ordinal)
            < addCell.PhysicalLayout.IndexOf("[outer,inner]", StringComparison.Ordinal));

        Assert.Contains("vector[outer]", mulCell.PhysicalLayout);
        Assert.Contains("[outer,inner]", mulCell.PhysicalLayout);
        Assert.True(mulCell.PhysicalLayout.IndexOf("vector[outer]", StringComparison.Ordinal)
            < mulCell.PhysicalLayout.IndexOf("[outer,inner]", StringComparison.Ordinal));
    }

    private static void AssertArraysClose(float[] expected, float[] actual, float tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = MathF.Abs(expected[i] - actual[i]);
            Assert.True(diff <= tol, $"Mismatch at index {i}: expected {expected[i]}, actual {actual[i]}, diff {diff} > {tol}.");
        }
    }
}
