// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET6_0_OR_GREATER
using System;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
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

            // Accuracy assertion outside timed loops: verify GPU output matches CPU reference.
            var cpuRef = cpu.TensorLookupTableGemv(input, indices, codebook, scales, outF, inF, vecDim);
            var gpuRef = gpu.TensorLookupTableGemv(input, indices, codebook, scales, outF, inF, vecDim);
            var cpuRefArr = cpuRef.ToArray();
            var gpuRefArr = gpuRef.ToArray();
            for (int i = 0; i < cpuRefArr.Length; i++)
            {
                float err = Math.Abs(cpuRefArr[i] - gpuRefArr[i]);
                Assert.True(err < 1e-4f, $"Benchmark accuracy check [{outF}x{inF}] idx={i}: expected {cpuRefArr[i]:R}, got {gpuRefArr[i]:R}");
            }
            cpuRef.Dispose();
            gpuRef.Dispose();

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

    [Fact]
    public void LookupTableGemv_SlicedTensors_MatchMaterializedReferenceOnCpu()
    {
        var cpu = new CpuEngine();
        const int outFeatures = 8;
        const int inFeatures = 14;
        const int vecDim = 4;
        const int codebookSize = 16;
        int numGroups = (inFeatures + vecDim - 1) / vecDim;

        // Allocate padded backing tensors and take non-zero-offset slices.
        var fullInput = new Tensor<float>(new float[3 + inFeatures + 2], new[] { 3 + inFeatures + 2 });
        var fullIndices = new Tensor<byte>(new byte[(2 + outFeatures + 1) * numGroups], new[] { 2 + outFeatures + 1, numGroups });
        var fullCodebook = new Tensor<float>(new float[(4 + codebookSize + 2) * vecDim], new[] { 4 + codebookSize + 2, vecDim });
        var fullScales = new Tensor<float>(new float[5 + outFeatures + 3], new[] { 5 + outFeatures + 3 });

        var rng = new Random(1234);
        for (int i = 0; i < fullInput.Length; i++) fullInput[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int r = 0; r < fullIndices._shape[0]; r++)
            for (int c = 0; c < numGroups; c++)
                fullIndices[r, c] = (byte)rng.Next(codebookSize);
        for (int r = 0; r < fullCodebook._shape[0]; r++)
            for (int c = 0; c < vecDim; c++)
                fullCodebook[r, c] = (float)(rng.NextDouble() * 2.0 - 1.0);
        for (int i = 0; i < fullScales.Length; i++) fullScales[i] = (float)(0.5 + rng.NextDouble());

        var slicedInput = fullInput.Slice(0, 3, 3 + inFeatures);
        var slicedIndices = fullIndices.Slice(0, 2, 2 + outFeatures);
        var slicedCodebook = fullCodebook.Slice(0, 4, 4 + codebookSize);
        var slicedScales = fullScales.Slice(0, 5, 5 + outFeatures);

        var actual = cpu.TensorLookupTableGemv(slicedInput, slicedIndices, slicedCodebook, slicedScales, outFeatures, inFeatures, vecDim);
        var expected = cpu.TensorLookupTableGemv(
            new Tensor<float>(slicedInput.ToArray(), new[] { inFeatures }),
            new Tensor<byte>(slicedIndices.ToArray(), new[] { outFeatures, numGroups }),
            new Tensor<float>(slicedCodebook.ToArray(), new[] { codebookSize, vecDim }),
            new Tensor<float>(slicedScales.ToArray(), new[] { outFeatures }),
            outFeatures, inFeatures, vecDim);

        var actArr = actual.ToArray();
        var expArr = expected.ToArray();
        for (int i = 0; i < expArr.Length; i++)
            Assert.True(Math.Abs(expArr[i] - actArr[i]) < 1e-6f, $"Sliced CPU mismatch at {i}: expected {expArr[i]:R}, got {actArr[i]:R}");
    }

    [Fact]
    public void LookupTableGemv_ActiveGradientTape_ThrowsAndNoGradScopeSucceeds()
    {
        var cpu = new CpuEngine();
        var (input, indices, codebook, scales) = MakeProblem(8, 16, 4, 16, false, seed: 42);

        using (var tape = new GradientTape<float>())
        {
            Assert.Throws<NotSupportedException>(() =>
                cpu.TensorLookupTableGemv(input, indices, codebook, scales, 8, 16, 4));

            using (new NoGradScope<float>())
            {
                var y = cpu.TensorLookupTableGemv(input, indices, codebook, scales, 8, 16, 4);
                Assert.Equal(new[] { 8 }, y._shape);
            }
        }
    }

    [SkippableFact]
    public void DirectGpuEngine_LookupTableGemv_ValidatesIndicesTapeAndMutations()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No DirectGpu backend available");
        var cpu = new CpuEngine();

        var (input, indices, codebook, scales) = MakeProblem(8, 16, 4, 16, false, seed: 77);

        // 1. Active GradientTape must throw on GPU too.
        using (var tape = new GradientTape<float>())
        {
            Assert.Throws<NotSupportedException>(() =>
                gpu.TensorLookupTableGemv(input, indices, codebook, scales, 8, 16, 4));
        }

        // 2. Out-of-range index must throw ArgumentOutOfRangeException on GPU (matching CPU).
        var badIndices = new Tensor<byte>(indices.ToArray(), new[] { 8, 4 });
        badIndices[3, 2] = 16; // codebookSize == 16 -> valid range [0..15]
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            gpu.TensorLookupTableGemv(input, badIndices, codebook, scales, 8, 16, 4));

        // 3. In-place mutation of cached packedIndices must re-upload and match CPU.
        var yBefore = gpu.TensorLookupTableGemv(input, indices, codebook, scales, 8, 16, 4).ToArray();
        indices[0, 0] = (byte)((indices[0, 0] + 1) % 16);
        var yAfterGpu = gpu.TensorLookupTableGemv(input, indices, codebook, scales, 8, 16, 4).ToArray();
        var yAfterCpu = cpu.TensorLookupTableGemv(input, indices, codebook, scales, 8, 16, 4).ToArray();

        Assert.NotEqual(yBefore[0], yAfterGpu[0]);
        for (int i = 0; i < yAfterCpu.Length; i++)
            Assert.True(Math.Abs(yAfterCpu[i] - yAfterGpu[i]) < 1e-4f, $"Mutated row {i}: expected {yAfterCpu[i]:R}, got {yAfterGpu[i]:R}");
    }
}
#endif
