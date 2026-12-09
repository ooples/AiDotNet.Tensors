#if NET6_0_OR_GREATER
using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// <see cref="IFastWalshHadamardBackend"/> on every backend against <see cref="CpuEngine.TensorFastWalshHadamard{T}"/>.
/// Each stage is one rounded add or subtract and the last also one rounded multiply, the same operations in the same
/// order as the CPU loop, so the results must be bit-identical.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class FastWalshHadamardBackendParityTests
{
    // (outer, axisLen, inner, blockSize): the default 64-wide block over a last axis, several blocks per row, an inner
    // stride (a transform along a middle axis), the smallest block, and a 1024-wide block.
    private static readonly (int Outer, int AxisLen, int Inner, int BlockSize)[] Shapes =
    {
        (3, 64, 1, 64), (2, 256, 1, 64), (4, 32, 5, 8), (7, 6, 3, 2), (1, 2048, 1, 1024),
    };

    private static float[] Values(int count, int seed)
    {
        var random = new Random(seed);
        var values = new float[count];
        for (int i = 0; i < count; i++) values[i] = (float)(random.NextDouble() * 8.0 - 4.0);
        return values;
    }

    // subnormals: also check values below 2^-126 in and out, which a kernel compiled with fast math flushes to zero.
    // Only for the backends whose kernels are built to keep them (CUDA's precise module, HIP); the other APIs leave
    // float32 denormal support to the device.
    private static void Check(IDirectGpuBackend backend, bool subnormals = false)
    {
        var fwht = Assert.IsAssignableFrom<IFastWalshHadamardBackend>(backend);
        var cpu = new CpuEngine();
        foreach (var (outer, axisLen, inner, blockSize) in Shapes)
        {
            var values = Values(outer * axisLen * inner, outer * 1000 + axisLen + inner + blockSize);
            if (subnormals)
                for (int i = 0; i < values.Length; i++) values[i] *= 1e-39f;
            var expected = cpu.TensorFastWalshHadamard(
                new Tensor<float>((float[])values.Clone(), new[] { outer, axisLen, inner }), blockSize, axis: 1).ToArray();

            using var data = backend.AllocateBuffer(values);
            fwht.FastWalshHadamard(data, outer, axisLen, inner, blockSize);
            var actual = backend.DownloadBuffer(data);
            for (int i = 0; i < expected.Length; i++)
                Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                    $"[{outer}x{axisLen}x{inner}, block {blockSize}] element {i}: expected {expected[i]:R}, got {actual[i]:R}");
        }
    }

    [SkippableFact]
    public void OpenCl_FastWalshHadamard_MatchesCpuBitForBit()
    {
        using var backend = new OpenClBackend();
        Skip.IfNot(backend.IsAvailable, "OpenCL is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void Vulkan_FastWalshHadamard_MatchesCpuBitForBit()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void Cuda_FastWalshHadamard_MatchesCpuBitForBit()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        Check(backend);
        Check(backend, subnormals: true);
    }

    [SkippableFact]
    public void Hip_FastWalshHadamard_MatchesCpuBitForBit()
    {
        using var backend = new HipBackend();
        Skip.IfNot(backend.IsAvailable, "HIP is not available.");
        Check(backend);
        Check(backend, subnormals: true);
    }

    [SkippableFact]
    public void Metal_FastWalshHadamard_MatchesCpuBitForBit()
    {
        Skip.IfNot(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS(), "Metal is only available on macOS/iOS.");
        using var backend = new AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalBackend();
        Skip.IfNot(backend.IsAvailable, "Metal is not available.");
        Check(backend);
    }

    [SkippableFact]
    public void WebGpuWgsl_FastWalshHadamard_MatchesCpuBitForBit_OnDawn()
    {
        var dawn = DawnWgslLauncher.TryCreate();
        Skip.If(dawn is null, "Set AIDOTNET_WEBGPU_NODE_DIR to a directory with node_modules/webgpu (npm install webgpu).");
        using (dawn)
        {
            using var host = new OpenClBackend();
            Skip.IfNot(host.IsAvailable, "OpenCL (the buffer host) is not available.");
            Check(new DawnWebGpuBatchBackend(host, dawn!));
        }
    }

    [SkippableFact]
    public void Engine_TransformsOnTheDeviceAndMatchesCpu()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No DirectGpu backend available");
        var values = Values(4 * 128 * 3, seed: 11);
        var input = new Tensor<float>(values, new[] { 4, 128, 3 });
        var expected = new CpuEngine().TensorFastWalshHadamard(input, blockSize: 64, axis: 1).ToArray();

        long launches = GpuLaunchProbe.Count;
        var actual = gpu.TensorFastWalshHadamard(input, blockSize: 64, axis: 1);
        // log2(64) stage launches (plus the copy), never a host fallback.
        Assert.True(GpuLaunchProbe.Count - launches >= 6, $"expected at least 6 launches, saw {GpuLaunchProbe.Count - launches}");
        Assert.Equal(expected, actual.ToArray());
    }

    [SkippableFact]
    public void Engine_GradientIsTheTransformOfTheUpstreamGradient()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No DirectGpu backend available");
        var x = new Tensor<float>(Values(2 * 16, seed: 5), new[] { 2, 16 });
        var weights = new Tensor<float>(Values(2 * 16, seed: 6), new[] { 2, 16 });

        Tensor<float> gradX;
        using (var tape = new GradientTape<float>())
        {
            var y = gpu.TensorFastWalshHadamard(x, blockSize: 8);
            var loss = gpu.ReduceSum(gpu.TensorMultiply(y, weights), null, false);
            gradX = tape.ComputeGradients(loss, new[] { x })[x];
        }

        // The normalized transform is symmetric, so d(sum(w * H x))/dx = H w.
        var expected = new CpuEngine().TensorFastWalshHadamard(weights, blockSize: 8).ToArray();
        var actual = gradX.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5f, $"element {i}: expected {expected[i]}, got {actual[i]}");
    }
}
#endif
