// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET6_0_OR_GREATER
using System;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("DirectGpuSerial")]
public sealed class LookupTableGemvTests
{
    private readonly ITestOutputHelper _output;

    public LookupTableGemvTests(ITestOutputHelper output)
    {
        _output = output;
    }

    private static (Tensor<float> Input, Tensor<byte> Indices, Tensor<float> Codebook, Tensor<float> Scales)
        MakeProblem(int outFeatures, int inFeatures, int vecDim, int codebookSize, bool rank2Input, int seed)
    {
        var rng = new Random(seed);
        int numGroups = (inFeatures + vecDim - 1) / vecDim;

        double inputScale = 1.0 / Math.Sqrt(inFeatures);
        var inputData = new float[inFeatures];
        for (int i = 0; i < inFeatures; i++)
            inputData[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * inputScale);

        var idxData = new byte[outFeatures * numGroups];
        for (int i = 0; i < idxData.Length; i++)
            idxData[i] = (byte)rng.Next(codebookSize);

        var cbData = new float[codebookSize * vecDim];
        for (int i = 0; i < cbData.Length; i++)
            cbData[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        var scaleData = new float[outFeatures];
        for (int i = 0; i < outFeatures; i++)
            scaleData[i] = (float)(0.25 + rng.NextDouble() * 1.5);

        var inputShape = rank2Input ? new[] { 1, inFeatures } : new[] { inFeatures };
        return (
            new Tensor<float>(inputData, inputShape),
            new Tensor<byte>(idxData, new[] { outFeatures, numGroups }),
            new Tensor<float>(cbData, new[] { codebookSize, vecDim }),
            new Tensor<float>(scaleData, new[] { outFeatures }));
    }

    [Theory]
    [InlineData(16, 32, 1, 16, false)]
    [InlineData(17, 35, 3, 64, true)]
    [InlineData(32, 64, 4, 256, false)]
    [InlineData(19, 63, 4, 256, true)]
    public void CpuEngine_LookupTableGemv_MatchesMaterializedReference(
        int outFeatures, int inFeatures, int vecDim, int codebookSize, bool rank2Input)
    {
        var cpu = new CpuEngine();
        var (input, indices, codebook, scales) = MakeProblem(outFeatures, inFeatures, vecDim, codebookSize, rank2Input, seed: outFeatures * 13 + inFeatures + vecDim);

        var actual = cpu.TensorLookupTableGemv(input, indices, codebook, scales, outFeatures, inFeatures, vecDim);
        Assert.Equal(rank2Input ? new[] { 1, outFeatures } : new[] { outFeatures }, actual._shape);

        int numGroups = (inFeatures + vecDim - 1) / vecDim;
        var inArr = input.ToArray();
        var idxArr = indices.ToArray();
        var cbArr = codebook.ToArray();
        var scArr = scales.ToArray();
        var actArr = actual.ToArray();

        float maxErr = 0f;
        for (int m = 0; m < outFeatures; m++)
        {
            double sum = 0.0;
            for (int k = 0; k < inFeatures; k++)
            {
                int t = k / vecDim;
                int d = k % vecDim;
                int idx = idxArr[m * numGroups + t];
                sum += (double)cbArr[idx * vecDim + d] * inArr[k];
            }
            float expected = (float)(sum * scArr[m]);
            float err = Math.Abs(expected - actArr[m]);
            if (err > maxErr) maxErr = err;
            Assert.True(err < 1e-4f, $"Row {m}: expected {expected:R}, got {actArr[m]:R}");
        }
        _output.WriteLine($"CPU LUT-GEMV [{outFeatures}x{inFeatures}, d={vecDim}, cb={codebookSize}] max_abs_err={maxErr:E3}");
    }

    [SkippableFact]
    public void DirectGpuEngine_LookupTableGemv_MatchesCpuAcrossVecDimsAndShapes()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No DirectGpu backend available");
        var cpu = new CpuEngine();

        var cases = new[]
        {
            (Out: 64, In: 128, VecDim: 1, Cb: 16, Rank2: false),
            (Out: 65, In: 127, VecDim: 3, Cb: 64, Rank2: true),
            (Out: 64, In: 130, VecDim: 4, Cb: 256, Rank2: false),
            (Out: 2048, In: 2048, VecDim: 1, Cb: 16, Rank2: false),
            (Out: 2048, In: 2048, VecDim: 3, Cb: 256, Rank2: true),
            (Out: 2048, In: 2048, VecDim: 4, Cb: 256, Rank2: false),
            (Out: 14336, In: 4096, VecDim: 4, Cb: 256, Rank2: true),
        };

        float globalMaxErr = 0f;
        foreach (var c in cases)
        {
            var (input, indices, codebook, scales) = MakeProblem(c.Out, c.In, c.VecDim, c.Cb, c.Rank2, seed: c.Out + c.In + c.VecDim * 97);
            var expected = cpu.TensorLookupTableGemv(input, indices, codebook, scales, c.Out, c.In, c.VecDim);
            var actual = gpu.TensorLookupTableGemv(input, indices, codebook, scales, c.Out, c.In, c.VecDim);

            Assert.Equal(expected._shape, actual._shape);
            var expArr = expected.ToArray();
            var actArr = actual.ToArray();
            float maxErr = 0f;
            for (int i = 0; i < expArr.Length; i++)
            {
                float err = Math.Abs(expArr[i] - actArr[i]);
                if (err > maxErr) maxErr = err;
                Assert.True(err < 1e-4f,
                    $"[{c.Out}x{c.In}, d={c.VecDim}, cb={c.Cb}] idx={i}: expected {expArr[i]:R}, got {actArr[i]:R} (err={err:E3})");
            }
            if (maxErr > globalMaxErr) globalMaxErr = maxErr;
            _output.WriteLine($"GPU vs CPU LUT-GEMV [{c.Out}x{c.In}, d={c.VecDim}, cb={c.Cb}] max_abs_err={maxErr:E3}");
        }

        _output.WriteLine($"Overall GPU vs CPU LUT-GEMV max_abs_err={globalMaxErr:E3}");
    }

    private static void CheckBackend(IDirectGpuBackend backend)
    {
        var lut = Assert.IsAssignableFrom<ILookupTableGemvBackend>(backend);
        var cpu = new CpuEngine();
        foreach (int vecDim in new[] { 1, 3, 4 })
        {
            int outFeatures = 37;
            int inFeatures = 73;
            int codebookSize = vecDim == 1 ? 16 : 64;
            int numGroups = (inFeatures + vecDim - 1) / vecDim;
            var (input, indices, codebook, scales) = MakeProblem(outFeatures, inFeatures, vecDim, codebookSize, false, seed: 500 + vecDim);
            var expected = cpu.TensorLookupTableGemv(input, indices, codebook, scales, outFeatures, inFeatures, vecDim).ToArray();

            var idxBytes = indices.ToArray();
            using var inBuf = backend.AllocateBuffer(input.ToArray());
            using var idxBuf = backend.AllocateByteBuffer(idxBytes.Length);
            backend.UploadByteBuffer(idxBuf, idxBytes);
            using var cbBuf = backend.AllocateBuffer(codebook.ToArray());
            using var scBuf = backend.AllocateBuffer(scales.ToArray());
            using var outBuf = backend.AllocateBuffer(outFeatures);

            lut.LookupTableGemv(inBuf, idxBuf, cbBuf, scBuf, outBuf, outFeatures, inFeatures, numGroups, codebookSize, vecDim);
            var actual = backend.DownloadBuffer(outBuf);
            for (int i = 0; i < expected.Length; i++)
            {
                float err = Math.Abs(expected[i] - actual[i]);
                Assert.True(err < 1e-4f, $"{backend.GetType().Name} [d={vecDim}] idx={i}: expected {expected[i]:R}, got {actual[i]:R}");
            }
        }
    }

    [SkippableFact]
    public void Cuda_LookupTableGemv_MatchesCpu()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        CheckBackend(backend);
    }

    [SkippableFact]
    public void OpenCl_LookupTableGemv_MatchesCpu()
    {
        using var backend = new OpenClBackend();
        Skip.IfNot(backend.IsAvailable, "OpenCL is not available.");
        CheckBackend(backend);
    }

    [SkippableFact]
    public void Vulkan_LookupTableGemv_MatchesCpu()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with GLSL compiler is not available.");
        CheckBackend(backend);
    }

    [SkippableFact]
    public void DirectGpuEngine_LookupTableGemv_Benchmark()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No DirectGpu backend available");
        var cpu = new CpuEngine();

        var shapes = new[] { (Out: 2048, In: 2048, VecDim: 4, Cb: 256), (Out: 14336, In: 4096, VecDim: 4, Cb: 256) };
        const int warmup = 10;
        const int iters = 50;
        double ticksToMs = 1000.0 / Stopwatch.Frequency;

        foreach (var (outF, inF, vecDim, cbSize) in shapes)
        {
            var (input, indices, codebook, scales) = MakeProblem(outF, inF, vecDim, cbSize, rank2Input: true, seed: outF + inF);

            // CPU timing (5 iters)
            var cpuTimes = new double[5];
            for (int i = 0; i < 5; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                var yCpu = cpu.TensorLookupTableGemv(input, indices, codebook, scales, outF, inF, vecDim);
                cpuTimes[i] = (Stopwatch.GetTimestamp() - t0) * ticksToMs;
                yCpu.Dispose();
            }
            Array.Sort(cpuTimes);

            // GPU steady-state timing (indices cached on GPU, input/codebook/scales resident)
            for (int w = 0; w < warmup; w++)
            {
                var tmp = gpu.TensorLookupTableGemv(input, indices, codebook, scales, outF, inF, vecDim);
                tmp.Dispose();
            }
            gpu.GetBackend()?.Synchronize();

            var gpuTimes = new double[iters];
            for (int i = 0; i < iters; i++)
            {
                long t0 = Stopwatch.GetTimestamp();
                var yGpu = gpu.TensorLookupTableGemv(input, indices, codebook, scales, outF, inF, vecDim);
                gpu.GetBackend()?.Synchronize();
                gpuTimes[i] = (Stopwatch.GetTimestamp() - t0) * ticksToMs;
                yGpu.Dispose();
            }
            Array.Sort(gpuTimes);

            _output.WriteLine(
                $"LUT-GEMV[{outF}x{inF}, d={vecDim}, cb={cbSize}] CPU median={cpuTimes[2]:F4} ms | " +
                $"GPU median={gpuTimes[iters / 2]:F4} ms (p95={gpuTimes[(int)(iters * 0.95)]:F4} ms) | " +
                $"Speedup={cpuTimes[2] / gpuTimes[iters / 2]:F1}x");
        }
    }
}
#endif
