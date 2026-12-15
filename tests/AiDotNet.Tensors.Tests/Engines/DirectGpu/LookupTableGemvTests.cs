// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET6_0_OR_GREATER
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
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

    [Fact]
    public void CpuEngine_LookupTableGemv_ViewOperandsReadTheirOwnElements()
    {
        // Every operand a view at a non-zero storage offset: [99, 2, 3][1..] is [2, 3], so the row is (2 + 3) * 1 = 5.
        var cpu = new CpuEngine();
        var indices = new Tensor<byte>(new byte[] { 0, 0 }, new[] { 1, 2 });

        var inputF = new Tensor<float>(new[] { 99f, 2f, 3f }, new[] { 3 }).Slice(0, 1);
        var codebookF = new Tensor<float>(new[] { 7f, 1f }, new[] { 2 }).Slice(0, 1);
        var scalesF = new Tensor<float>(new[] { 11f, 1f }, new[] { 2 }).Slice(0, 1);
        Assert.NotEqual(0, inputF._storageOffset);
        Assert.Equal(new[] { 5f }, cpu.TensorLookupTableGemv(inputF, indices, codebookF, scalesF, 1, 2).ToArray());

        var inputD = new Tensor<double>(new[] { 99.0, 2.0, 3.0 }, new[] { 3 }).Slice(0, 1);
        var codebookD = new Tensor<double>(new[] { 7.0, 1.0 }, new[] { 2 }).Slice(0, 1);
        var scalesD = new Tensor<double>(new[] { 11.0, 1.0 }, new[] { 2 }).Slice(0, 1);
        Assert.Equal(new[] { 5.0 }, cpu.TensorLookupTableGemv(inputD, indices, codebookD, scalesD, 1, 2).ToArray());
    }

    [Fact]
    public void CpuEngine_LookupTableGemv_HalfAccumulatesInFloat()
    {
        // A Half running sum stops at 2048 (2048 + 1 rounds back to 2048); 4096 ones must sum to 4096, exact in Half.
        const int n = 4096;
        var ones = new Half[n];
        for (int i = 0; i < n; i++) ones[i] = (Half)1f;
        var input = new Tensor<Half>(ones, new[] { n });
        var indices = new Tensor<byte>(new byte[n], new[] { 1, n });
        var codebook = new Tensor<Half>(new[] { (Half)1f }, new[] { 1 });
        var scales = new Tensor<Half>(new[] { (Half)1f }, new[] { 1 });

        var y = new CpuEngine().TensorLookupTableGemv(input, indices, codebook, scales, 1, n);
        Assert.Equal(4096f, (float)y.ToArray()[0]);
    }

    // Reference gradients of sum(w * y) in double: dx[k] = sum_m w[m] s[m] cb[idx, d], dcb[idx, d] += w[m] s[m] x[k],
    // ds[m] = w[m] * sum_k cb[idx, d] x[k].
    private static void CheckTapeGradients(IEngine engine, string label)
    {
        const int outFeatures = 9, inFeatures = 14, vecDim = 3, codebookSize = 5;
        var (input, indices, codebook, scales) = MakeProblem(outFeatures, inFeatures, vecDim, codebookSize, false, seed: 77);
        var weights = new Tensor<float>(MakeProblem(outFeatures, outFeatures, 1, 1, false, seed: 78).Input.ToArray(), new[] { outFeatures });

        Dictionary<Tensor<float>, Tensor<float>> grads;
        using (var tape = new GradientTape<float>())
        {
            var y = engine.TensorLookupTableGemv(input, indices, codebook, scales, outFeatures, inFeatures, vecDim);
            var loss = engine.ReduceSum(engine.TensorMultiply(y, weights), null, false);
            grads = tape.ComputeGradients(loss, new[] { input, codebook, scales });
        }

        int numGroups = (inFeatures + vecDim - 1) / vecDim;
        float[] x = input.ToArray(), cb = codebook.ToArray(), s = scales.ToArray(), w = weights.ToArray();
        byte[] idx = indices.ToArray();
        var dx = new double[inFeatures];
        var dcb = new double[cb.Length];
        var ds = new double[outFeatures];
        for (int m = 0; m < outFeatures; m++)
        {
            double acc = 0;
            for (int k = 0; k < inFeatures; k++)
            {
                int c = idx[m * numGroups + k / vecDim] * vecDim + k % vecDim;
                acc += (double)cb[c] * x[k];
                dx[k] += (double)w[m] * s[m] * cb[c];
                dcb[c] += (double)w[m] * s[m] * x[k];
            }
            ds[m] = w[m] * acc;
        }

        void Compare(Tensor<float> source, double[] expected, string name)
        {
            Assert.True(grads.ContainsKey(source), $"{label}: no gradient recorded for {name}.");
            var actual = grads[source].ToArray();
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5 * Math.Max(1.0, Math.Abs(expected[i])),
                    $"{label} d{name}[{i}]: expected {expected[i]:R}, got {actual[i]:R}");
        }
        Compare(input, dx, "input");
        Compare(codebook, dcb, "codebook");
        Compare(scales, ds, "scales");
    }

    [Fact]
    public void CpuEngine_LookupTableGemv_UnderTapeRecordsInputCodebookAndScaleGradients()
        => CheckTapeGradients(new CpuEngine(), "CPU");

    [SkippableFact]
    public void DirectGpuEngine_LookupTableGemv_UnderTapeRecordsInputCodebookAndScaleGradients()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No DirectGpu backend available");
        CheckTapeGradients(gpu, gpu.GetBackend()?.GetType().Name ?? "GPU");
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
    public void CpuEngine_LookupTableGemv_UnderNoGradScopeRecordsNothing()
    {
        var cpu = new CpuEngine();
        var (input, indices, codebook, scales) = MakeProblem(8, 16, 4, 16, false, seed: 42);
        using var tape = new GradientTape<float>();
        using (new NoGradScope<float>())
        {
            var y = cpu.TensorLookupTableGemv(input, indices, codebook, scales, 8, 16, 4);
            Assert.Equal(new[] { 8 }, y._shape);
            Assert.Null(y.GradFn);
        }
    }

    [Fact]
    public void CpuEngine_LookupTableGemv_CreateGraphGradientDifferentiatesAgain()
    {
        // y = 3x, loss = y^2 = 9x^2: d loss/dx = 18x = 36 at x = 2, and its derivative is 18.
        var cpu = new CpuEngine();
        var x = new Tensor<double>(new[] { 2.0 }, new[] { 1 });
        var indices = new Tensor<byte>(new byte[] { 0 }, new[] { 1, 1 });
        var codebook = new Tensor<double>(new[] { 3.0 }, new[] { 1 });
        var scales = new Tensor<double>(new[] { 1.0 }, new[] { 1 });

        using var tape = new GradientTape<double>();
        var y = cpu.TensorLookupTableGemv(x, indices, codebook, scales, 1, 1);
        var loss = cpu.ReduceSum(cpu.TensorMultiply(y, y), null);
        var dx = tape.ComputeGradients(loss, new[] { x }, createGraph: true)[x];
        Assert.Equal(36.0, dx.ToArray()[0], 12);
        var ddx = tape.ComputeGradients(cpu.ReduceSum(dx, null), new[] { x })[x];
        Assert.Equal(18.0, ddx.ToArray()[0], 12);
    }

    [Fact]
    public void CpuEngine_LookupTableGemv_ComplexRunsWithoutATapeAndIsRefusedUnderOne()
    {
        var cpu = new CpuEngine();
        var x = new Tensor<Complex<double>>(new[] { new Complex<double>(2.0, 1.0) }, new[] { 1 });
        var indices = new Tensor<byte>(new byte[] { 0 }, new[] { 1, 1 });
        var codebook = new Tensor<Complex<double>>(new[] { new Complex<double>(3.0, 0.0) }, new[] { 1 });
        var scales = new Tensor<Complex<double>>(new[] { new Complex<double>(1.0, 0.0) }, new[] { 1 });

        var y = cpu.TensorLookupTableGemv(x, indices, codebook, scales, 1, 1).ToArray()[0];
        Assert.Equal(6.0, y.Real, 12);
        Assert.Equal(3.0, y.Imaginary, 12);

        using var tape = new GradientTape<Complex<double>>();
        Assert.Throws<NotSupportedException>(() => cpu.TensorLookupTableGemv(x, indices, codebook, scales, 1, 1));
        using (new NoGradScope<Complex<double>>())
            Assert.Equal(6.0, cpu.TensorLookupTableGemv(x, indices, codebook, scales, 1, 1).ToArray()[0].Real, 12);
    }

    [SkippableFact]
    public void Cuda_LookupTableGemv_WarpReductionKeepsCancellingRowsFinite()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        var lut = (ILookupTableGemvBackend)backend;
        // Lanes 0 and 2 (and 1 and 3) meet first in the shuffle tree: two float partials of 2e38 overflow, while the row
        // sums to 0 in order, as the CPU computes it.
        var x = new[] { 2e38f, -2e38f, 2e38f, -2e38f };
        float expected = new CpuEngine().TensorLookupTableGemv(new Tensor<float>((float[])x.Clone(), new[] { 4 }),
            new Tensor<byte>(new byte[4], new[] { 1, 4 }), new Tensor<float>(new[] { 1f }, new[] { 1 }),
            new Tensor<float>(new[] { 1f }, new[] { 1 }), 1, 4).ToArray()[0];
        Assert.Equal(0f, expected);

        Assert.True(backend.UsesLookupTableGemvWarp(1, 1), "The warp kernel is not loaded, so the shuffle reduction is untested.");
        using var inBuf = backend.AllocateBuffer(x);
        using var idxBuf = backend.AllocateByteBuffer(4);
        backend.UploadByteBuffer(idxBuf, new byte[4]);
        using var cbBuf = backend.AllocateBuffer(new[] { 1f });
        using var scBuf = backend.AllocateBuffer(new[] { 1f });
        using var outBuf = backend.AllocateBuffer(1);
        lut.LookupTableGemv(inBuf, idxBuf, cbBuf, scBuf, outBuf, 1, 4, 4, 1, 1);
        Assert.Equal(expected, backend.DownloadBuffer(outBuf)[0]);
    }

    [SkippableFact]
    public void DirectGpuEngine_LookupTableGemv_PrefixViewsKeepTheirOwnUploadsAndDisposeFreesThem()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        var gpu = new DirectGpuTensorEngine(new DirectGpuEngine(backend, borrowsBackend: true));
        try
        {
            var input = new Tensor<float>(new[] { 1f, 10f }, new[] { 2 });
            var codebook = new Tensor<float>(new[] { 2f, 3f }, new[] { 2 });
            var scales2 = new Tensor<float>(new[] { 1f, 1f }, new[] { 2 });
            var scales1 = new Tensor<float>(new[] { 1f }, new[] { 1 });
            // [[0, 1], [1, 0]] and its zero-offset first row share one array but not their logical bytes.
            var full = new Tensor<byte>(new byte[] { 0, 1, 1, 0 }, new[] { 2, 2 });
            var prefix = full.Slice(0, 0, 1);

            for (int round = 0; round < 3; round++)
            {
                Assert.Equal(new[] { 32f, 23f }, gpu.TensorLookupTableGemv(input, full, codebook, scales2, 2, 2).ToArray());
                Assert.Equal(new[] { 32f }, gpu.TensorLookupTableGemv(input, prefix, codebook, scales1, 1, 2).ToArray());
            }
            Assert.Equal(2, gpu.LookupIndexUploadsOutstanding);
        }
        finally
        {
            gpu.Dispose();
        }
        // The borrowed backend stays open, so only the engine's teardown can free these uploads.
        Assert.Equal(0, gpu.LookupIndexUploadsOutstanding);
    }

    [Fact]
    public void CpuEngine_LookupTableGemv_HalfCodebookGradientSumsDuplicatesInFloatWithAndWithoutCreateGraph()
    {
        // 4096 unit inputs all selecting codebook entry 0: dcb[0] = 4096, which a Half running sum stops at 2048.
        const int n = 4096;
        var ones = new Half[n];
        for (int i = 0; i < n; i++) ones[i] = (Half)1f;
        foreach (bool createGraph in new[] { false, true })
        {
            var cpu = new CpuEngine();
            var input = new Tensor<Half>((Half[])ones.Clone(), new[] { n });
            var indices = new Tensor<byte>(new byte[n], new[] { 1, n });
            var codebook = new Tensor<Half>(new[] { (Half)1f }, new[] { 1 });
            var scales = new Tensor<Half>(new[] { (Half)1f }, new[] { 1 });
            using var tape = new GradientTape<Half>();
            var y = cpu.TensorLookupTableGemv(input, indices, codebook, scales, 1, n);
            var grads = tape.ComputeGradients(cpu.ReduceSum(y, null), new[] { codebook }, createGraph);
            Assert.Equal(4096f, (float)grads[codebook].ToArray()[0]);
        }
    }

    [Fact]
    public void CpuEngine_LookupTableGemv_HalfInputGradientCancelsAcrossTilesWithAndWithoutCreateGraph()
    {
        // 4096 inputs and more rows than one row tile holds: the scales 4096, 1, 0 ..., -4096 sum to 1 in every column.
        // Rounding a partial sum to Half (4097 -> 4096) before the last row cancels it would return 0.
        const int inFeatures = 4096;
        int outFeatures = CpuEngine.LookupTableGemvBackwardTileElements / inFeatures + 1;
        var scaleValues = new Half[outFeatures];
        scaleValues[0] = (Half)4096f;
        scaleValues[1] = (Half)1f;
        scaleValues[outFeatures - 1] = (Half)(-4096f);
        var ones = new Half[inFeatures];
        for (int i = 0; i < inFeatures; i++) ones[i] = (Half)1f;
        foreach (bool createGraph in new[] { false, true })
        {
            var cpu = new CpuEngine();
            var input = new Tensor<Half>((Half[])ones.Clone(), new[] { inFeatures });
            var indices = new Tensor<byte>(new byte[outFeatures * inFeatures], new[] { outFeatures, inFeatures });
            var codebook = new Tensor<Half>(new[] { (Half)1f }, new[] { 1 });
            var scales = new Tensor<Half>((Half[])scaleValues.Clone(), new[] { outFeatures });
            using var tape = new GradientTape<Half>();
            var y = cpu.TensorLookupTableGemv(input, indices, codebook, scales, outFeatures, inFeatures);
            var dx = tape.ComputeGradients(cpu.ReduceSum(y, null), new[] { input }, createGraph)[input].ToArray();
            Assert.All(dx, v => Assert.Equal(1f, (float)v));
        }
    }

    [Fact]
    public void CpuEngine_LookupTableGemv_HalfCodebookGradientDoesNotOverflowBeforeItCancels()
    {
        // dcb[0] = 2 * 32768 + 2 * -32768 = 0, but each product alone (65536) overflows Half to an infinity.
        foreach (bool createGraph in new[] { false, true })
        {
            var cpu = new CpuEngine();
            var input = new Tensor<Half>(new[] { (Half)32768f, (Half)(-32768f) }, new[] { 2 });
            var indices = new Tensor<byte>(new byte[2], new[] { 1, 2 });
            var codebook = new Tensor<Half>(new[] { (Half)1f }, new[] { 1 });
            var scales = new Tensor<Half>(new[] { (Half)2f }, new[] { 1 });
            using var tape = new GradientTape<Half>();
            var y = cpu.TensorLookupTableGemv(input, indices, codebook, scales, 1, 2);
            var dcb = tape.ComputeGradients(cpu.ReduceSum(y, null), new[] { codebook }, createGraph)[codebook];
            Assert.Equal(0f, (float)dcb.ToArray()[0]);
        }
    }

    [Fact]
    public void CpuEngine_IndexAdd_LeavesTheBitsOfSlotsNoIndexReaches()
    {
        // A signaling-NaN BFloat16 in slot 0: a float round trip would return it quiet (0x7FC1).
        var cpu = new CpuEngine();
        var tensor = new Tensor<AiDotNet.Tensors.NumericOperations.BFloat16>(new[]
        {
            AiDotNet.Tensors.NumericOperations.BFloat16.FromRawBits(0x7F81),
            AiDotNet.Tensors.NumericOperations.BFloat16.FromFloat(1f),
        }, new[] { 2 });
        var source = new Tensor<AiDotNet.Tensors.NumericOperations.BFloat16>(new[]
        {
            AiDotNet.Tensors.NumericOperations.BFloat16.FromFloat(2f),
            AiDotNet.Tensors.NumericOperations.BFloat16.FromFloat(3f),
        }, new[] { 2 });
        var result = cpu.TensorIndexAdd(tensor, 0, new Tensor<int>(new[] { 1, 1 }, new[] { 2 }), source).ToArray();
        Assert.Equal((ushort)0x7F81, result[0].RawValue);
        Assert.Equal(6f, (float)result[1]);
    }

    [Fact]
    public void CpuEngine_LookupTableGemv_CreateGraphBackwardMatchesAcrossRowTiles()
    {
        // More rows than one tile of the recorded backward holds, so ds comes from several row tiles and dx from
        // several column tiles.
        int inFeatures = 4;
        int outFeatures = CpuEngine.LookupTableGemvBackwardTileElements / inFeatures + 3;
        const int vecDim = 2, codebookSize = 3;
        var rng = new Random(91);
        var x = new double[inFeatures]; for (int i = 0; i < x.Length; i++) x[i] = rng.NextDouble() - 0.5;
        var cb = new double[codebookSize * vecDim]; for (int i = 0; i < cb.Length; i++) cb[i] = rng.NextDouble() - 0.5;
        var sc = new double[outFeatures]; for (int i = 0; i < sc.Length; i++) sc[i] = 0.5 + rng.NextDouble();
        var idx = new byte[outFeatures * 2]; for (int i = 0; i < idx.Length; i++) idx[i] = (byte)rng.Next(codebookSize);

        Dictionary<Tensor<double>, Tensor<double>> Run(bool createGraph, out Tensor<double> input, out Tensor<double> codebook, out Tensor<double> scales)
        {
            var cpu = new CpuEngine();
            input = new Tensor<double>((double[])x.Clone(), new[] { inFeatures });
            codebook = new Tensor<double>((double[])cb.Clone(), new[] { codebookSize, vecDim });
            scales = new Tensor<double>((double[])sc.Clone(), new[] { outFeatures });
            var indices = new Tensor<byte>((byte[])idx.Clone(), new[] { outFeatures, 2 });
            using var tape = new GradientTape<double>();
            var y = cpu.TensorLookupTableGemv(input, indices, codebook, scales, outFeatures, inFeatures, vecDim);
            return tape.ComputeGradients(cpu.ReduceSum(y, null), new[] { input, codebook, scales }, createGraph);
        }

        var plain = Run(false, out var i0, out var c0, out var s0);
        var recorded = Run(true, out var i1, out var c1, out var s1);
        void Same(Tensor<double> a, Tensor<double> b, string name)
        {
            var e = a.ToArray(); var r = b.ToArray();
            for (int i = 0; i < e.Length; i++)
                Assert.True(Math.Abs(e[i] - r[i]) <= 1e-9 * Math.Max(1.0, Math.Abs(e[i])), $"d{name}[{i}]: {e[i]:R} vs {r[i]:R}");
        }
        Same(plain[i0], recorded[i1], "input");
        Same(plain[c0], recorded[c1], "codebook");
        Same(plain[s0], recorded[s1], "scales");
    }

    [Fact]
    public void CpuEngine_LookupTableGemv_ComplexTrainingTraceIsRefusedBeforeRecording()
    {
        var cpu = new CpuEngine();
        var x = new Tensor<Complex<double>>(new[] { new Complex<double>(2.0, 1.0) }, new[] { 1 });
        var indices = new Tensor<byte>(new byte[] { 0 }, new[] { 1, 1 });
        var codebook = new Tensor<Complex<double>>(new[] { new Complex<double>(3.0, 0.0) }, new[] { 1 });
        var scales = new Tensor<Complex<double>>(new[] { new Complex<double>(1.0, 0.0) }, new[] { 1 });
        using var cache = new AiDotNet.Tensors.Engines.Compilation.CompiledModelCache<Complex<double>>();
        Assert.Throws<AiDotNet.Tensors.Engines.Compilation.GraphCaptureNotSupportedException>(() =>
            cache.GetOrCompileTraining(x._shape,
                () => cpu.TensorLookupTableGemv(x, indices, codebook, scales, 1, 1), new[] { x }));
    }

    [SkippableFact]
    public void DirectGpuEngine_LookupTableGemv_CapsUploadsPerArrayAndFreesThoseOfCollectedArrays()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        var gpu = new DirectGpuTensorEngine(new DirectGpuEngine(backend, borrowsBackend: true));
        try
        {
            var input = new Tensor<float>(new[] { 1f }, new[] { 1 });
            var codebook = new Tensor<float>(new[] { 2f }, new[] { 1 });
            RunSixteenPrefixesOfOneArray(gpu, input, codebook);
            Assert.Equal(DirectGpuTensorEngine.MaxLookupIndexUploadsPerArray, gpu.LookupIndexUploadsOutstanding);

            // Once that array is collected, the next new array sweeps its uploads away.
            GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect();
            var other = new Tensor<byte>(new byte[1], new[] { 1, 1 });
            gpu.TensorLookupTableGemv(input, other, codebook, new Tensor<float>(new[] { 1f }, new[] { 1 }), 1, 1).ToArray();
            Assert.Equal(1, gpu.LookupIndexUploadsOutstanding);
            GC.KeepAlive(other);
        }
        finally
        {
            gpu.Dispose();
        }
        Assert.Equal(0, gpu.LookupIndexUploadsOutstanding);
    }

    // Sixteen zero-offset prefixes of one index array, which is unreachable once this returns.
    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static void RunSixteenPrefixesOfOneArray(DirectGpuTensorEngine gpu, Tensor<float> input, Tensor<float> codebook)
    {
        var full = new Tensor<byte>(new byte[16], new[] { 16, 1 });
        for (int rows = 1; rows <= 16; rows++)
        {
            var scales = new Tensor<float>(Enumerable.Repeat(1f, rows).ToArray(), new[] { rows });
            var y = gpu.TensorLookupTableGemv(input, full.Slice(0, 0, rows), codebook, scales, rows, 1).ToArray();
            Assert.All(y, v => Assert.Equal(2f, v));
        }
    }

    [SkippableFact]
    public void DirectGpuEngine_LookupTableGemv_CapturedGraphReplaysTheCurrentIndices()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        using var gpu = new DirectGpuTensorEngine(new DirectGpuEngine(backend, borrowsBackend: true));
        Skip.IfNot(gpu.SupportsInferenceGraphCapture, "This CUDA backend does not capture graphs.");
        using var scope = gpu.EnterResidentCaptureScope();
        var input = new Tensor<float>(new[] { 1f }, new[] { 1 });
        var codebook = new Tensor<float>(new[] { 2f, 3f }, new[] { 2, 1 });
        var scales = new Tensor<float>(new[] { 1f }, new[] { 1 });
        var indices = new Tensor<byte>(new byte[] { 0 }, new[] { 1, 1 });
        // The float operands stay on the device across the capture, as a model's weights do; only the indices are host-fed.
        gpu.RegisterPersistentTensor(input, PersistentTensorRole.Weights);
        gpu.RegisterPersistentTensor(codebook, PersistentTensorRole.Weights);
        gpu.RegisterPersistentTensor(scales, PersistentTensorRole.Weights);

        Tensor<float>? captured = null;
        void Step() => captured = gpu.TensorLookupTableGemv(input, indices, codebook, scales, 1, 1);
        Step();
        IntPtr graph = gpu.CaptureGpuGraph(Step);
        Assert.True(graph != IntPtr.Zero, ((IGpuGraphCapture)backend).LastCaptureFailure);
        try
        {
            var output = Assert.IsType<Tensor<float>>(captured);
            indices[0, 0] = 1;
            gpu.LaunchGpuGraph(graph);
            gpu.SynchronizeStream();
            Assert.Equal(new[] { 3f }, output.ToArray());

            indices[0, 0] = 2;
            Assert.Throws<ArgumentOutOfRangeException>(() => gpu.LaunchGpuGraph(graph));
        }
        finally
        {
            gpu.DestroyGpuGraph(graph);
        }
    }

    [SkippableFact]
    public void DirectGpuEngine_LookupTableGemv_RefusesACaptureThatCouldNotRefreshItsIndices()
    {
        // The backend's own CaptureGraph installs no index bindings, so its replay would keep reading index 0 after the
        // tensor says 1. The capture is refused; the engine's CaptureGpuGraph (which refreshes them) still captures.
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        using var gpu = new DirectGpuTensorEngine(new DirectGpuEngine(backend, borrowsBackend: true));
        Skip.IfNot(gpu.SupportsInferenceGraphCapture, "This CUDA backend does not capture graphs.");
        using var scope = gpu.EnterResidentCaptureScope();
        var input = new Tensor<float>(new[] { 1f }, new[] { 1 });
        var codebook = new Tensor<float>(new[] { 2f, 3f }, new[] { 2, 1 });
        var scales = new Tensor<float>(new[] { 1f }, new[] { 1 });
        var indices = new Tensor<byte>(new byte[] { 0 }, new[] { 1, 1 });
        gpu.RegisterPersistentTensor(input, PersistentTensorRole.Weights);
        gpu.RegisterPersistentTensor(codebook, PersistentTensorRole.Weights);
        gpu.RegisterPersistentTensor(scales, PersistentTensorRole.Weights);
        void Step() => gpu.TensorLookupTableGemv(input, indices, codebook, scales, 1, 1);
        Step();

        IntPtr raw = backend.CaptureGraph(Step);
        if (raw != IntPtr.Zero) backend.DestroyCapturedGraph(raw);
        Assert.Equal(IntPtr.Zero, raw);
        Assert.Contains("CaptureGpuGraph", ((IGpuGraphCapture)backend).LastCaptureFailure ?? string.Empty);

        IntPtr managed = gpu.CaptureGpuGraph(Step);
        Assert.True(managed != IntPtr.Zero, ((IGpuGraphCapture)backend).LastCaptureFailure);
        gpu.DestroyGpuGraph(managed);
        Assert.Equal(new[] { 2f }, gpu.TensorLookupTableGemv(input, indices, codebook, scales, 1, 1).ToArray());
    }

    [Fact]
    public void CpuEngine_LookupTableGemv_RejectsAnIndexPastTheCodebook()
    {
        var (input, codebook, scales) = (new Tensor<float>(new[] { 1f }, new[] { 1 }),
            new Tensor<float>(new[] { 2f }, new[] { 1, 1 }), new Tensor<float>(new[] { 1f }, new[] { 1 }));
        var indices = new Tensor<byte>(new byte[] { 1 }, new[] { 1, 1 });
        Assert.Throws<ArgumentOutOfRangeException>(() => new CpuEngine().TensorLookupTableGemv(input, indices, codebook, scales, 1, 1));
    }

    [SkippableFact]
    public void DirectGpuEngine_LookupTableGemv_RejectsAnIndexPastTheCodebookLikeTheCpu()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No DirectGpu backend available");
        var input = new Tensor<float>(new[] { 1f }, new[] { 1 });
        var codebook = new Tensor<float>(new[] { 2f }, new[] { 1, 1 });
        var scales = new Tensor<float>(new[] { 1f }, new[] { 1 });

        // Uploaded fresh, and again after a valid call has cached the same index storage on the device.
        var bad = new Tensor<byte>(new byte[] { 1 }, new[] { 1, 1 });
        Assert.Throws<ArgumentOutOfRangeException>(() => gpu.TensorLookupTableGemv(input, bad, codebook, scales, 1, 1));

        var cached = new Tensor<byte>(new byte[] { 0 }, new[] { 1, 1 });
        Assert.Equal(new[] { 2f }, gpu.TensorLookupTableGemv(input, cached, codebook, scales, 1, 1).ToArray());
        cached[0, 0] = 1;
        Assert.Throws<ArgumentOutOfRangeException>(() => gpu.TensorLookupTableGemv(input, cached, codebook, scales, 1, 1));
    }

    [SkippableFact]
    public void DirectGpuEngine_LookupTableGemv_SeesAnInPlaceIndexEdit()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.IfNot(gpu.IsGpuAvailable, "No DirectGpu backend available");
        var input = new Tensor<float>(new[] { 1f }, new[] { 1 });
        var codebook = new Tensor<float>(new[] { 2f, 3f }, new[] { 2, 1 });
        var scales = new Tensor<float>(new[] { 1f }, new[] { 1 });
        var indices = new Tensor<byte>(new byte[] { 0 }, new[] { 1, 1 });

        Assert.Equal(new[] { 2f }, gpu.TensorLookupTableGemv(input, indices, codebook, scales, 1, 1).ToArray());
        indices[0, 0] = 1;
        Assert.Equal(new[] { 3f }, gpu.TensorLookupTableGemv(input, indices, codebook, scales, 1, 1).ToArray());
        indices.SetFlatIndex(0, 0);
        Assert.Equal(new[] { 2f }, gpu.TensorLookupTableGemv(input, indices, codebook, scales, 1, 1).ToArray());
    }

    [SkippableFact]
    public void Cuda_LookupTableGemv_KeepsSubnormalInputs()
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        var lut = (ILookupTableGemvBackend)backend;
        var cpu = new CpuEngine();
        // vecDim 1 takes the warp kernel; a 256 x 17 codebook (4352 floats) is past its shared cache and takes the
        // portable kernel. Both must keep float.Epsilon: epsilon * 1e38 * 1e9 is about 140, where a flush gives 0.
        foreach (var (vecDim, codebookSize) in new[] { (1, 1), (17, 256) })
        {
            var x = new float[vecDim];
            x[0] = float.Epsilon;
            var cb = new float[codebookSize * vecDim];
            cb[0] = 1e38f;
            var input = new Tensor<float>(x, new[] { vecDim });
            var indices = new Tensor<byte>(new byte[1], new[] { 1, 1 });
            var codebook = new Tensor<float>(cb, new[] { codebookSize, vecDim });
            var scales = new Tensor<float>(new[] { 1e9f }, new[] { 1 });
            float expected = cpu.TensorLookupTableGemv(input, indices, codebook, scales, 1, vecDim, vecDim).ToArray()[0];
            Assert.True(expected > 100f, $"CPU reference {expected:R}");
            Assert.Equal(vecDim == 1, backend.UsesLookupTableGemvWarp(codebookSize, vecDim));

            using var inBuf = backend.AllocateBuffer(x);
            using var idxBuf = backend.AllocateByteBuffer(4);
            backend.UploadByteBuffer(idxBuf, new byte[4]);
            using var cbBuf = backend.AllocateBuffer(cb);
            using var scBuf = backend.AllocateBuffer(new[] { 1e9f });
            using var outBuf = backend.AllocateBuffer(1);
            lut.LookupTableGemv(inBuf, idxBuf, cbBuf, scBuf, outBuf, 1, vecDim, 1, codebookSize, vecDim);
            float actual = backend.DownloadBuffer(outBuf)[0];
            Assert.True(Math.Abs(expected - actual) <= 1e-5f * expected,
                $"[vecDim {vecDim}, codebook {codebookSize}] expected {expected:R}, got {actual:R}");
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

            // Outside the timed region: the GPU result against the CPU's, and proof the device computed it (a backend
            // that declines falls back to the CPU, which would also match and would time the CPU as the GPU).
            var reference = cpu.TensorLookupTableGemv(input, indices, codebook, scales, outF, inF, vecDim).ToArray();
            int fallbacks = GpuLaunchProbe.Fallbacks.Length;
            var deviceResult = gpu.TensorLookupTableGemv(input, indices, codebook, scales, outF, inF, vecDim);
            Assert.True(deviceResult.IsGpuResident || deviceResult.HasPendingGpuData,
                $"LUT-GEMV[{outF}x{inF}] did not run on {gpu.GetBackend()?.GetType().Name}.");
            Assert.Equal(fallbacks, GpuLaunchProbe.Fallbacks.Length);
            var check = deviceResult.ToArray();
            for (int i = 0; i < reference.Length; i++)
                Assert.True(Math.Abs(reference[i] - check[i]) < 1e-4f,
                    $"LUT-GEMV[{outF}x{inF}] idx={i}: expected {reference[i]:R}, got {check[i]:R}");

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
                Assert.True(yGpu.IsGpuResident || yGpu.HasPendingGpuData, "A timed LUT-GEMV fell back to the CPU.");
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
