#if NET6_0_OR_GREATER
using System;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// <see cref="IFastWalshHadamardBackend"/> on every backend against <see cref="CpuEngine.TensorFastWalshHadamard{T}"/>.
/// Each stage is one rounded add or subtract and the last also one rounded multiply, the same operations in the same
/// order as the CPU loop, so the results must be bit-identical.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class FastWalshHadamardBackendParityTests
{
    private readonly ITestOutputHelper _output;

    public FastWalshHadamardBackendParityTests(ITestOutputHelper output)
    {
        _output = output;
    }
    // (outer, axisLen, inner, blockSize): the default 64-wide block over a last axis, several blocks per row, an inner
    // stride (a transform along a middle axis), the smallest block, and a 1024-wide block. The contiguous shapes with a
    // block of at most 512 take the fused shared-memory kernel: the smallest fused block, the largest (more pairs than a
    // 256-lane workgroup, so lanes stride), and a mid-size one.
    private static readonly (int Outer, int AxisLen, int Inner, int BlockSize)[] Shapes =
    {
        (3, 64, 1, 64), (2, 256, 1, 64), (4, 32, 5, 8), (7, 6, 3, 2), (1, 2048, 1, 1024),
        (5, 8, 1, 2), (3, 1024, 1, 512), (6, 256, 1, 128),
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
            AssertBitIdentical(expected, backend.DownloadBuffer(data), $"[{outer}x{axisLen}x{inner}, block {blockSize}] in place");

            // The fused kernel covers every contiguous block up to 512 on every backend, and writes a separate output
            // without touching the input; the other shapes decline so the engine stages them.
            bool fusable = inner == 1 && blockSize <= FastWalshHadamardStages.FusedMaxBlockSize;
            using var source = backend.AllocateBuffer(values);
            using var destination = backend.AllocateBuffer(values.Length);
            bool fused = fwht.TryFastWalshHadamardOutOfPlace(source, destination, outer, axisLen, inner, blockSize);
            Assert.True(fused == fusable,
                $"{backend.GetType().Name} [{outer}x{axisLen}x{inner}, block {blockSize}]: fused path taken = {fused}, expected {fusable}.");
            if (fused)
            {
                AssertBitIdentical(expected, backend.DownloadBuffer(destination), $"[{outer}x{axisLen}x{inner}, block {blockSize}] out of place");
                AssertBitIdentical(values, backend.DownloadBuffer(source), $"[{outer}x{axisLen}x{inner}, block {blockSize}] input after out of place");
            }
        }
    }

    private static void AssertBitIdentical(float[] expected, float[] actual, string label)
    {
        for (int i = 0; i < expected.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                $"{label} element {i}: expected {expected[i]:R}, got {actual[i]:R}");
    }

    // The engine bound to this backend, whatever backend order the process is configured with. It borrows the backend,
    // so disposing the engine leaves the caller's backend open.
    private static DirectGpuTensorEngine EngineOn(IDirectGpuBackend backend)
    {
        var engine = new DirectGpuTensorEngine(new DirectGpuEngine(backend, borrowsBackend: true));
        Assert.Same(backend, engine.GetBackend());
        return engine;
    }

    [Theory]
    [InlineData(8388607, true)]
    [InlineData(8388608, false)]
    public void FusedShapeRule_DeclinesALaunchWhoseThreadCountOverflows(int outer, bool fits)
    {
        // blockSize 2 over axisLen 2: one block per row. 8388608 blocks x 256 lanes is 2^31 threads, past an int, where
        // the staged path needs only 8388608; that shape must stage rather than throw at launch.
        Assert.Equal(fits, FastWalshHadamardStages.FusedShapeFits(outer, 2, 1, 2, out int numBlocks));
        Assert.Equal(fits ? outer : 0, numBlocks);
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

    [SkippableFact]
    public void Cuda_FastWalshHadamard_ParityAcrossBlockSizesAndStrides()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        using var gpu = EngineOn(backend);

        var cpu = new CpuEngine();
        int[] blockSizes = { 16, 64, 128, 256, 512 };
        int[] innerStrides = { 1, 3 };
        float globalMaxErr = 0f;

        foreach (int blockSize in blockSizes)
        {
            foreach (int inner in innerStrides)
            {
                int outer = 3;
                int axisLen = blockSize * 2;
                var values = Values(outer * axisLen * inner, blockSize * 31 + inner * 7);
                var shape = inner == 1 ? new[] { outer, axisLen } : new[] { outer, axisLen, inner };
                int axis = inner == 1 ? -1 : 1;
                var input = new Tensor<float>(values, shape);

                var expected = cpu.TensorFastWalshHadamard(input, blockSize, axis).ToArray();

                // 1. Direct backend in-place check
                using (var buf = backend.AllocateBuffer(values))
                {
                    ((IFastWalshHadamardBackend)backend).FastWalshHadamard(buf, outer, axisLen, inner, blockSize);
                    var actualBackend = backend.DownloadBuffer(buf);
                    float maxErr = 0f;
                    for (int i = 0; i < expected.Length; i++)
                    {
                        float err = Math.Abs(expected[i] - actualBackend[i]);
                        if (err > maxErr) maxErr = err;
                        Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actualBackend[i]),
                            $"Backend [block={blockSize}, inner={inner}] idx={i}: expected {expected[i]:R}, got {actualBackend[i]:R}");
                    }
                    if (maxErr > globalMaxErr) globalMaxErr = maxErr;
                }

                // 2. Engine out-of-place check
                var actualEngine = gpu.TensorFastWalshHadamard(input, blockSize, axis).ToArray();
                for (int i = 0; i < expected.Length; i++)
                {
                    float err = Math.Abs(expected[i] - actualEngine[i]);
                    if (err > globalMaxErr) globalMaxErr = err;
                    Assert.True(err < 1e-5f, $"Engine [block={blockSize}, inner={inner}] idx={i}: expected {expected[i]:R}, got {actualEngine[i]:R}");
                }
            }
        }

        _output.WriteLine($"FWHT parity max_abs_err across blockSizes={{16,64,128,256,512}}, inner={{1,3}}: {globalMaxErr:E3}");
    }

    [SkippableFact]
    public void Cuda_FastWalshHadamard_BenchmarkBlock128()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        using var gpu = EngineOn(backend);
        var cpu = new CpuEngine();

        var shapes = new[] { (Rows: 2048, Cols: 2048), (Rows: 4096, Cols: 4096) };
        const int blockSize = 128;
        const int warmup = 10;
        const int iters = 50;
        double ticksToMs = 1000.0 / Stopwatch.Frequency;

        foreach (var (rows, cols) in shapes)
        {
            var data = Values(rows * cols, rows + cols);
            using var buf = backend.AllocateBuffer(data);
            var fwht = (IFastWalshHadamardBackend)backend;

            for (int w = 0; w < warmup; w++)
                fwht.FastWalshHadamard(buf, rows, cols, 1, blockSize);
            backend.Synchronize();

            var backendTimes = new double[iters];
            for (int i = 0; i < iters; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                fwht.FastWalshHadamard(buf, rows, cols, 1, blockSize);
                backend.Synchronize();
                backendTimes[i] = (Stopwatch.GetTimestamp() - t0) * ticksToMs;
            }
            Array.Sort(backendTimes);

            // Outside the timed loops: one transform of fresh data on the backend, bit-identical to the CPU.
            var expected = cpu.TensorFastWalshHadamard(new Tensor<float>((float[])data.Clone(), new[] { rows, cols }), blockSize, -1).ToArray();
            using (var check = backend.AllocateBuffer(data))
            {
                fwht.FastWalshHadamard(check, rows, cols, 1, blockSize);
                AssertBitIdentical(expected, backend.DownloadBuffer(check), $"backend [{rows}x{cols}, block {blockSize}]");
            }

            var input = new Tensor<float>(data, new[] { rows, cols });
            // Pre-upload input to GPU so we measure steady-state GPU-resident engine dispatch
            var warmed = gpu.TensorFastWalshHadamard(input, blockSize, -1);
            var deviceInput = warmed;
            AssertBitIdentical(expected, warmed.ToArray(), $"engine [{rows}x{cols}, block {blockSize}]");
            for (int w = 0; w < warmup; w++)
            {
                var tmp = gpu.TensorFastWalshHadamard(deviceInput, blockSize, -1);
                tmp.Dispose();
            }
            gpu.GetBackend()?.Synchronize();

            var engineTimes = new double[iters];
            for (int i = 0; i < iters; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                var outTensor = gpu.TensorFastWalshHadamard(deviceInput, blockSize, -1);
                gpu.GetBackend()?.Synchronize();
                engineTimes[i] = (Stopwatch.GetTimestamp() - t0) * ticksToMs;
                outTensor.Dispose();
            }
            deviceInput.Dispose();
            Array.Sort(engineTimes);

            _output.WriteLine(
                $"FWHT[{rows}x{cols}, b={blockSize}] Backend median={backendTimes[iters / 2]:F4} ms (p95={backendTimes[(int)(iters * 0.95)]:F4} ms) | " +
                $"Engine median={engineTimes[iters / 2]:F4} ms (p95={engineTimes[(int)(iters * 0.95)]:F4} ms)");
        }
    }
}
#endif
