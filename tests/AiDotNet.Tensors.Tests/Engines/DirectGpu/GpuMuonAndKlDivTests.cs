using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Engines.Optimization.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("EngineCurrentGlobalState")]
public sealed class GpuMuonAndKlDivTests
{
    private readonly ITestOutputHelper _output;

    public GpuMuonAndKlDivTests(ITestOutputHelper output) => _output = output;

    // Null only when this machine has no GPU backend. A backend that fails to initialize throws here: a GPU lane must
    // report that failure, not skip the comparison as if the device were absent.
    private static DirectGpuTensorEngine? TryCreateGpuEngine()
    {
        var gpu = new DirectGpuTensorEngine();
        if (gpu.SupportsGpu && gpu.GetBackend() is not null)
            return gpu;
        gpu.Dispose();
        return null;
    }

    private static Tensor<float> CreateDeterministicTensor(int[] shape, int seed, float scale = 0.5f)
    {
        int len = 1;
        for (int i = 0; i < shape.Length; i++) len *= shape[i];
        var data = new float[len];
        var rng = new Random(seed);
        for (int i = 0; i < len; i++)
            data[i] = (float)((rng.NextDouble() * 2.0 - 1.0) * scale);
        return new Tensor<float>(data, shape);
    }

    private static Tensor<float> CreateProbabilityTensor(int[] shape, int seed)
    {
        int len = 1;
        for (int i = 0; i < shape.Length; i++) len *= shape[i];
        var data = new float[len];
        var rng = new Random(seed);
        int last = shape[shape.Length - 1];
        int rows = len / last;
        for (int r = 0; r < rows; r++)
        {
            float sum = 0f;
            int offset = r * last;
            for (int c = 0; c < last; c++)
            {
                // Include exact zeros (~10% of entries) to exercise t <= 0 branch.
                float v = (c % 10 == 0) ? 0f : (float)(rng.NextDouble() + 0.05);
                data[offset + c] = v;
                sum += v;
            }
            if (sum > 0f)
            {
                float inv = 1f / sum;
                for (int c = 0; c < last; c++) data[offset + c] *= inv;
            }
        }
        return new Tensor<float>(data, shape);
    }

    [SkippableTheory]
    [InlineData(128, 64, 0.0, 1.0)]
    [InlineData(64, 128, 1.0, 0.0)]
    [InlineData(96, 96, 0.0, 1.0)]
    public void MuonOptimizer_GpuMatchesCpu_MultiStep(int rows, int cols, double adjust, double nesterov)
    {
        using var gpu = TryCreateGpuEngine();
        Skip.If(gpu is null, "No GPU available");

        var prev = AiDotNetEngine.Current;
        try
        {
            var shape = new[] { rows, cols };
            var wInit = CreateDeterministicTensor(shape, seed: 42);
            var g1 = CreateDeterministicTensor(shape, seed: 101);
            var g2 = CreateDeterministicTensor(shape, seed: 202);
            var g3 = CreateDeterministicTensor(shape, seed: 303);

            var options = new Dictionary<string, double>
            {
                ["lr"] = 2e-2,
                ["weight_decay"] = 0.05,
                ["momentum"] = 0.9,
                ["nesterov"] = nesterov,
                ["adjust_lr_fn"] = adjust,
                ["ns_steps"] = 5.0
            };

            // CPU reference
            AiDotNetEngine.Current = new CpuEngine();
            var wCpu = new Tensor<float>(wInit.ToArray(), shape);
            var optCpu = new MuonOptimizer();
            optCpu.AddParamGroup(options).AddParameter(wCpu);
            optCpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wCpu] = new Tensor<float>(g1.ToArray(), shape) });
            optCpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wCpu] = new Tensor<float>(g2.ToArray(), shape) });
            optCpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wCpu] = new Tensor<float>(g3.ToArray(), shape) });
            var expected = wCpu.ToArray();

            // GPU path
            AiDotNetEngine.Current = gpu;
            var wGpu = gpu.TensorAdd(new Tensor<float>(wInit.ToArray(), shape), new Tensor<float>(new float[rows * cols], shape));
            var g1Gpu = gpu.TensorAdd(new Tensor<float>(g1.ToArray(), shape), new Tensor<float>(new float[rows * cols], shape));
            var g2Gpu = gpu.TensorAdd(new Tensor<float>(g2.ToArray(), shape), new Tensor<float>(new float[rows * cols], shape));
            var g3Gpu = gpu.TensorAdd(new Tensor<float>(g3.ToArray(), shape), new Tensor<float>(new float[rows * cols], shape));
            Assert.True(wGpu.IsGpuResident);
            Assert.True(g1Gpu.IsGpuResident);

            var optGpu = new MuonOptimizer();
            optGpu.AddParamGroup(options).AddParameter(wGpu);
            optGpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wGpu] = g1Gpu });
            optGpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wGpu] = g2Gpu });
            optGpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wGpu] = g3Gpu });
            var actual = wGpu.ToArray();

            float maxAbsDiff = 0f;
            for (int i = 0; i < expected.Length; i++)
            {
                float d = Math.Abs(expected[i] - actual[i]);
                if (d > maxAbsDiff) maxAbsDiff = d;
            }
            Assert.True(maxAbsDiff < 1e-4f, $"Muon GPU vs CPU maxAbsDiff={maxAbsDiff:E3} exceeded 1e-4 for [{rows}x{cols}]");
        }
        finally
        {
            AiDotNetEngine.Current = prev;
        }
    }

    [SkippableFact]
    public void TensorKLDivLoss_GpuForwardAndBackward_MatchesCpu()
    {
        using var gpu = TryCreateGpuEngine();
        Skip.If(gpu is null, "No GPU available");

        var prev = AiDotNetEngine.Current;
        try
        {
            var shape = new[] { 4, 32, 256 };
            var logits = CreateDeterministicTensor(shape, seed: 77, scale: 2.0f);
            var targetProbs = CreateProbabilityTensor(shape, seed: 88);

            // CPU reference
            var cpu = new CpuEngine();
            AiDotNetEngine.Current = cpu;
            var logProbsCpu = cpu.TensorLogSoftmax(new Tensor<float>(logits.ToArray(), shape), -1);
            var targetCpu = new Tensor<float>(targetProbs.ToArray(), shape);
            float expectedLoss;
            float[] expectedGrad;
            using (var tape = new GradientTape<float>())
            {
                var loss = cpu.TensorKLDivLoss(logProbsCpu, targetCpu);
                expectedLoss = loss.ToArray()[0];
                var grads = tape.ComputeGradients(loss, new[] { logProbsCpu });
                expectedGrad = grads[logProbsCpu].ToArray();
            }

            // GPU forward + backward
            AiDotNetEngine.Current = gpu;
            var logProbsGpu = gpu.TensorLogSoftmax(new Tensor<float>(logits.ToArray(), shape), -1);
            var targetGpu = gpu.TensorAdd(new Tensor<float>(targetProbs.ToArray(), shape), new Tensor<float>(new float[targetProbs.Length], shape));
            Assert.True(logProbsGpu.IsGpuResident);
            Assert.True(targetGpu.IsGpuResident);

            float actualLoss;
            float[] actualGrad;
            bool gradResident;
            using (var tape = new GradientTape<float>())
            {
                var loss = gpu.TensorKLDivLoss(logProbsGpu, targetGpu);
                actualLoss = loss.ToArray()[0];
                var grads = tape.ComputeGradients(loss, new[] { logProbsGpu });
                gradResident = grads[logProbsGpu].IsGpuResident;
                actualGrad = grads[logProbsGpu].ToArray();
            }

            float lossDiff = Math.Abs(expectedLoss - actualLoss);
            Assert.True(lossDiff < 1e-4f, $"KLDivLoss GPU={actualLoss:F6} vs CPU={expectedLoss:F6} diff={lossDiff:E3}");

            float maxGradDiff = 0f;
            for (int i = 0; i < expectedGrad.Length; i++)
            {
                float d = Math.Abs(expectedGrad[i] - actualGrad[i]);
                if (d > maxGradDiff) maxGradDiff = d;
            }
            Assert.True(maxGradDiff < 1e-6f, $"KLDivLoss grad maxAbsDiff={maxGradDiff:E3}");
            _output.WriteLine($"KLDivLoss GPU={actualLoss:F6} CPU={expectedLoss:F6} lossDiff={lossDiff:E2} maxGradDiff={maxGradDiff:E2} gradResident={gradResident}");
        }
        finally
        {
            AiDotNetEngine.Current = prev;
        }
    }

    [SkippableFact]
    public void Benchmark_GpuMuonAndKlDiv_RawStopwatch()
    {
        using var gpu = TryCreateGpuEngine();
        Skip.If(gpu is null, "No GPU available");

        var prev = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            var backend = gpu.GetBackend();

            // 1. MuonOptimizer 1024x1024 (4 MB weight)
            int mRows = 1024, mCols = 1024;
            var mShape = new[] { mRows, mCols };
            var wGpu = gpu.TensorAdd(CreateDeterministicTensor(mShape, 11), new Tensor<float>(new float[mRows * mCols], mShape));
            var gGpu = gpu.TensorAdd(CreateDeterministicTensor(mShape, 12), new Tensor<float>(new float[mRows * mCols], mShape));
            var opt = new MuonOptimizer();
            opt.AddParamGroup(new Dictionary<string, double> { ["lr"] = 1e-2, ["ns_steps"] = 5.0 }).AddParameter(wGpu);
            var gMap = new Dictionary<Tensor<float>, Tensor<float>> { [wGpu] = gGpu };

            // Warmup
            opt.Step(gMap);
            backend?.Synchronize();

            var muonTimes = new double[5];
            for (int it = 0; it < muonTimes.Length; it++)
            {
                long t0 = Stopwatch.GetTimestamp();
                opt.Step(gMap);
                backend?.Synchronize();
                long t1 = Stopwatch.GetTimestamp();
                muonTimes[it] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            }
            Array.Sort(muonTimes);
            _output.WriteLine($"Muon[1024x1024] median={muonTimes[2]:F3} ms (min={muonTimes[0]:F3}, max={muonTimes[4]:F3})");

            // 2. KLDivLoss Forward+Backward under GradientTape [4, 256, 4096] (4.19M elems, 16 MB/tensor)
            var klShape = new[] { 4, 256, 4096 };
            var logP = gpu.TensorLogSoftmax(CreateDeterministicTensor(klShape, 21, 2.0f), -1);
            var tgtP = gpu.TensorAdd(CreateProbabilityTensor(klShape, 22), new Tensor<float>(new float[4 * 256 * 4096], klShape));

            // Warmup
            using (var tape = new GradientTape<float>())
            {
                var l = gpu.TensorKLDivLoss(logP, tgtP);
                _ = tape.ComputeGradients(l, new[] { logP });
            }
            backend?.Synchronize();

            var klTrainTimes = new double[5];
            for (int it = 0; it < klTrainTimes.Length; it++)
            {
                long t0 = Stopwatch.GetTimestamp();
                using (var tape = new GradientTape<float>())
                {
                    var l = gpu.TensorKLDivLoss(logP, tgtP);
                    var grads = tape.ComputeGradients(l, new[] { logP });
                    _ = grads[logP];
                }
                backend?.Synchronize();
                long t1 = Stopwatch.GetTimestamp();
                klTrainTimes[it] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            }
            Array.Sort(klTrainTimes);
            _output.WriteLine($"KLDivTrain[4x256x4096] median={klTrainTimes[2]:F3} ms (min={klTrainTimes[0]:F3}, max={klTrainTimes[4]:F3})");

            // 3. KLDivLoss Inference Forward (no tape) [4, 256, 4096]
            _ = gpu.TensorKLDivLoss(logP, tgtP);
            backend?.Synchronize();

            var klInferTimes = new double[5];
            for (int it = 0; it < klInferTimes.Length; it++)
            {
                long t0 = Stopwatch.GetTimestamp();
                _ = gpu.TensorKLDivLoss(logP, tgtP);
                backend?.Synchronize();
                long t1 = Stopwatch.GetTimestamp();
                klInferTimes[it] = (t1 - t0) * 1000.0 / Stopwatch.Frequency;
            }
            Array.Sort(klInferTimes);
            _output.WriteLine($"KLDivInfer[4x256x4096] median={klInferTimes[2]:F3} ms (min={klInferTimes[0]:F3}, max={klInferTimes[4]:F3})");
        }
        finally
        {
            AiDotNetEngine.Current = prev;
        }
    }
}
