using System;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.TestHelpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("DirectGpuSerial")]
public sealed class GpuGeneralAndServingWave11Tests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    private readonly ITestOutputHelper _output;

    public GpuGeneralAndServingWave11Tests(DirectGpuTensorEngineTestFixture fixture, ITestOutputHelper output)
    {
        _fixture = fixture;
        _output = output;
    }

    private DirectGpuTensorEngine RequireGpu()
    {
        Skip.If(!_fixture.IsAvailable || _fixture.Engine is null, "No DirectGpu backend available.");
        var gpu = _fixture.Engine;
        if (gpu is null) throw new SkipException("No DirectGpu backend available.");
        return gpu;
    }

    private DirectGpuTensorEngine RequireBackend<TInterface>(string capabilityName)
    {
        var gpu = RequireGpu();
        using var lease = gpu.EnterGpuOp();
        Skip.IfNot(gpu.GetBackend() is TInterface, $"Backend lacks {capabilityName} capability.");
        return gpu;
    }

    private static Tensor<float> RandomTensor(Random rng, int[] shape, float min = -1f, float max = 1f)
    {
        var t = new Tensor<float>(shape);
        var arr = t.GetDataArray();
        float span = max - min;
        for (int i = 0; i < arr.Length; i++)
            arr[i] = min + (float)rng.NextDouble() * span;
        return t;
    }

    private static void AssertClose(Tensor<float> expected, Tensor<float> actual, float absTol, string label)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
        {
            if (float.IsNegativeInfinity(e[i]))
            {
                Assert.True(float.IsNegativeInfinity(a[i]), $"{label} mismatch at [{i}]: expected -Inf, actual {a[i]}.");
                continue;
            }
            if (float.IsPositiveInfinity(e[i]))
            {
                Assert.True(float.IsPositiveInfinity(a[i]), $"{label} mismatch at [{i}]: expected +Inf, actual {a[i]}.");
                continue;
            }
            if (float.IsNaN(e[i]))
            {
                Assert.True(float.IsNaN(a[i]), $"{label} mismatch at [{i}]: expected NaN, actual {a[i]}.");
                continue;
            }
            float diff = MathF.Abs(e[i] - a[i]);
            if (diff > absTol || float.IsNaN(a[i]))
                Assert.Fail($"{label} mismatch at [{i}]: expected {e[i]}, actual {a[i]}, diff {diff} > {absTol}.");
        }
    }

    private static void AssertResident<T>(Tensor<T> tensor, string label)
    {
        Assert.True(tensor.IsGpuResident || tensor.HasPendingGpuData, $"{label} was not kept GPU-resident.");
    }

    [SkippableFact]
    public void TorchModelOps_Inference_StaysResident_ZeroReadbacks_AndMatchesCpu()
    {
        var gpu = RequireBackend<ITorchModelOpsBackend>("ITorchModelOpsBackend");
        var cpu = new CpuEngine();
        var rng = new Random(1101);

        var x = RandomTensor(rng, new[] { 4, 32 }, -2f, 2f);
        var scores = RandomTensor(rng, new[] { 8, 16 }, -3f, 3f);
        var timesteps = new Tensor<float>(new[] { 0f, 1f, 7f, 42f }, new[] { 4 });
        var emissions = RandomTensor(rng, new[] { 2, 5, 4 }, -1f, 1f);
        var transitions = RandomTensor(rng, new[] { 4, 4 }, -0.5f, 0.5f);
        var startScores = RandomTensor(rng, new[] { 4 }, -0.5f, 0.5f);
        var endScores = RandomTensor(rng, new[] { 4 }, -0.5f, 0.5f);

        // Warmup
        _ = gpu.TensorLisht(RandomTensor(rng, new[] { 2, 8 }));
        _ = gpu.TensorFakeQuantize(RandomTensor(rng, new[] { 2, 8 }), 8, null, null, true);
        _ = gpu.TensorTopKSoftmax(RandomTensor(rng, new[] { 2, 8 }), 3);
        _ = gpu.TensorSinusoidalTimeEmbedding(new Tensor<float>(new[] { 1f }, new[] { 1 }), 16);
        _ = gpu.TensorCrfForward(RandomTensor(rng, new[] { 1, 2, 3 }), RandomTensor(rng, new[] { 3, 3 }), null, null);
        using (gpu.EnterGpuOp()) gpu.GetBackend()?.Synchronize();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> lisht, bent, fq, topk, emb, crfNoEnds, crfEnds;
        long readbacks;
        string[] fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            lisht = gpu.TensorLisht(x);
            bent = gpu.TensorBentIdentity(x);
            fq = gpu.TensorFakeQuantize(x, 8, null, null, true);
            topk = gpu.TensorTopKSoftmax(scores, 4);
            emb = gpu.TensorSinusoidalTimeEmbedding(timesteps, 32);
            crfNoEnds = gpu.TensorCrfForward(emissions, transitions, null, null);
            crfEnds = gpu.TensorCrfForward(emissions, transitions, startScores, endScores);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"TorchModelOps inference: elapsed={sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        AssertResident(lisht, "lisht");
        AssertResident(bent, "bent");
        AssertResident(fq, "fakeQuantize");
        AssertResident(topk, "topKSoftmax");
        AssertResident(emb, "timeEmbedding");
        AssertResident(crfNoEnds, "crfNoEnds");
        AssertResident(crfEnds, "crfEnds");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);

        AssertClose(cpu.TensorLisht(x), lisht, 1e-4f, "lisht");
        AssertClose(cpu.TensorBentIdentity(x), bent, 1e-4f, "bent");
        AssertClose(cpu.TensorFakeQuantize(x, 8, null, null, true), fq, 1e-4f, "fakeQuantize");
        AssertClose(cpu.TensorTopKSoftmax(scores, 4), topk, 1e-4f, "topKSoftmax");
        AssertClose(cpu.TensorSinusoidalTimeEmbedding(timesteps, 32), emb, 1e-4f, "timeEmbedding");
        AssertClose(cpu.TensorCrfForward(emissions, transitions, null, null), crfNoEnds, 1e-3f, "crfNoEnds");
        AssertClose(cpu.TensorCrfForward(emissions, transitions, startScores, endScores), crfEnds, 1e-3f, "crfEnds");
    }

    [SkippableFact]
    public void TorchModelOps_TapeBackward_UnderStrictLeases_MatchesCpu()
    {
        var gpu = RequireBackend<ITorchModelOpsBackend>("ITorchModelOpsBackend");
        var cpu = new CpuEngine();
        var rng = new Random(1102);

        var x = RandomTensor(rng, new[] { 3, 16 }, -1.5f, 1.5f);
        var projX = RandomTensor(rng, new[] { 3, 16 }, -0.5f, 0.5f);
        var t = new Tensor<float>(new[] { 0.5f, 3.0f, 10.0f }, new[] { 3 });
        var projT = RandomTensor(rng, new[] { 3, 16 }, -0.5f, 0.5f);
        var emissions = RandomTensor(rng, new[] { 2, 4, 3 }, -0.8f, 0.8f);
        var transitions = RandomTensor(rng, new[] { 3, 3 }, -0.4f, 0.4f);
        var startScores = RandomTensor(rng, new[] { 3 }, -0.4f, 0.4f);
        var endScores = RandomTensor(rng, new[] { 3 }, -0.4f, 0.4f);
        var projCrf = new Tensor<float>(new[] { 0.7f, -0.3f }, new[] { 2 });

        var prevEngine = AiDotNetEngine.Current;
        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;

        try
        {
            AiDotNetEngine.Current = gpu;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            DirectGpuEngineOptions.StrictGpuLeases = true;

            GpuLaunchProbe.Reset();
            Tensor<float> gxLisht, gxFq, gtEmb, geCrf, gtrCrf, gsCrf, gendCrf;
            using (var tape = new GradientTape<float>())
            {
                var yLisht = gpu.TensorLisht(x);
                var loss = gpu.ReduceSum(gpu.TensorMultiply(yLisht, projX), new[] { 0, 1 }, keepDims: false);
                var grads = tape.ComputeGradients(loss, new[] { x });
                gxLisht = grads[x];
            }
            using (var tape = new GradientTape<float>())
            {
                var yFq = gpu.TensorFakeQuantize(x, 8, null, null, true);
                var loss = gpu.ReduceSum(gpu.TensorMultiply(yFq, projX), new[] { 0, 1 }, keepDims: false);
                var grads = tape.ComputeGradients(loss, new[] { x });
                gxFq = grads[x];
            }
            using (var tape = new GradientTape<float>())
            {
                var yEmb = gpu.TensorSinusoidalTimeEmbedding(t, 16);
                var loss = gpu.ReduceSum(gpu.TensorMultiply(yEmb, projT), new[] { 0, 1 }, keepDims: false);
                var grads = tape.ComputeGradients(loss, new[] { t });
                gtEmb = grads[t];
            }
            using (var tape = new GradientTape<float>())
            {
                var logZ = gpu.TensorCrfForward(emissions, transitions, startScores, endScores);
                var loss = gpu.ReduceSum(gpu.TensorMultiply(logZ, projCrf), new[] { 0 }, keepDims: false);
                var grads = tape.ComputeGradients(loss, new[] { emissions, transitions, startScores, endScores });
                geCrf = grads[emissions];
                gtrCrf = grads[transitions];
                gsCrf = grads[startScores];
                gendCrf = grads[endScores];
            }
            Assert.Empty(GpuLaunchProbe.Fallbacks);
            AssertResident(gxLisht, "gradLisht");
            AssertResident(gxFq, "gradFakeQuantize");
            AssertResident(gtEmb, "gradTimeEmbedding");
            AssertResident(geCrf, "gradCrfEmissions");

            AiDotNetEngine.Current = cpu;
            Tensor<float> cxLisht, cxFq, ctEmb, ceCrf, ctrCrf, csCrf, cendCrf;
            using (var tape = new GradientTape<float>())
            {
                var yLisht = cpu.TensorLisht(x);
                var loss = cpu.ReduceSum(cpu.TensorMultiply(yLisht, projX), new[] { 0, 1 }, keepDims: false);
                cxLisht = tape.ComputeGradients(loss, new[] { x })[x];
            }
            using (var tape = new GradientTape<float>())
            {
                var yFq = cpu.TensorFakeQuantize(x, 8, null, null, true);
                var loss = cpu.ReduceSum(cpu.TensorMultiply(yFq, projX), new[] { 0, 1 }, keepDims: false);
                cxFq = tape.ComputeGradients(loss, new[] { x })[x];
            }
            using (var tape = new GradientTape<float>())
            {
                var yEmb = cpu.TensorSinusoidalTimeEmbedding(t, 16);
                var loss = cpu.ReduceSum(cpu.TensorMultiply(yEmb, projT), new[] { 0, 1 }, keepDims: false);
                ctEmb = tape.ComputeGradients(loss, new[] { t })[t];
            }
            using (var tape = new GradientTape<float>())
            {
                var logZ = cpu.TensorCrfForward(emissions, transitions, startScores, endScores);
                var loss = cpu.ReduceSum(cpu.TensorMultiply(logZ, projCrf), new[] { 0 }, keepDims: false);
                var grads = tape.ComputeGradients(loss, new[] { emissions, transitions, startScores, endScores });
                ceCrf = grads[emissions];
                ctrCrf = grads[transitions];
                csCrf = grads[startScores];
                cendCrf = grads[endScores];
            }

            AssertClose(cxLisht, gxLisht, 1e-4f, "gradLisht");
            AssertClose(cxFq, gxFq, 1e-4f, "gradFakeQuantize");
            AssertClose(ctEmb, gtEmb, 1e-3f, "gradTimeEmbedding");
            AssertClose(ceCrf, geCrf, 1e-3f, "gradCrfEmissions");
            AssertClose(ctrCrf, gtrCrf, 1e-3f, "gradCrfTransitions");
            AssertClose(csCrf, gsCrf, 1e-3f, "gradCrfStart");
            AssertClose(cendCrf, gendCrf, 1e-3f, "gradCrfEnd");
        }
        finally
        {
            AiDotNetEngine.Current = prevEngine;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }
    }

    [SkippableFact]
    public void TorchParityPooling_UniformAndNonUniform_StaysResident_AndMatchesCpu()
    {
        var gpu = RequireGpu();
        var cpu = new CpuEngine();
        var rng = new Random(1103);

        var xUniform = RandomTensor(rng, new[] { 2, 4, 16 }, -2f, 2f);
        var xRagged = RandomTensor(rng, new[] { 2, 4, 13 }, -2f, 2f);
        var x3d = RandomTensor(rng, new[] { 1, 2, 4, 4, 4 }, -1f, 1f);
        var xPos = RandomTensor(rng, new[] { 2, 3, 8 }, 0.1f, 2f);

        // Warmup
        _ = gpu.TensorAdaptiveAvgPool1D(RandomTensor(rng, new[] { 1, 2, 8 }), 4);
        using (gpu.EnterGpuOp()) gpu.GetBackend()?.Synchronize();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> avgUniform, avgRagged, avg3d, max1d, lp2;
        long readbacks;
        string[] fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            avgUniform = gpu.TensorAdaptiveAvgPool1D(xUniform, 4);
            avgRagged = gpu.TensorAdaptiveAvgPool1D(xRagged, 4);
            avg3d = gpu.TensorAdaptiveAvgPool3D(x3d, new[] { 2, 2, 2 });
            max1d = gpu.TensorAdaptiveMaxPool1D(xRagged, 5);
            lp2 = gpu.TensorLpPool(xPos, 2.0, new[] { 2 }, new[] { 2 });
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"TorchParityPooling: elapsed={sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        AssertResident(avgUniform, "avgUniform");
        AssertResident(avgRagged, "avgRagged");
        AssertResident(avg3d, "avg3d");
        AssertResident(max1d, "max1d");
        AssertResident(lp2, "lp2");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);

        AssertClose(cpu.TensorAdaptiveAvgPool1D(xUniform, 4), avgUniform, 1e-4f, "avgUniform");
        AssertClose(cpu.TensorAdaptiveAvgPool1D(xRagged, 4), avgRagged, 1e-4f, "avgRagged");
        AssertClose(cpu.TensorAdaptiveAvgPool3D(x3d, new[] { 2, 2, 2 }), avg3d, 1e-4f, "avg3d");
        AssertClose(cpu.TensorAdaptiveMaxPool1D(xRagged, 5), max1d, 1e-4f, "max1d");
        AssertClose(cpu.TensorLpPool(xPos, 2.0, new[] { 2 }, new[] { 2 }), lp2, 1e-4f, "lp2");
    }

    [SkippableFact]
    public void FusedMseLoss_ForwardAndBackward_StaysResident_AndMatchesCpu()
    {
        var gpu = RequireBackend<IFusedMseLossBackend>("IFusedMseLossBackend");
        var cpu = new CpuEngine();
        var rng = new Random(1104);

        var pred = RandomTensor(rng, new[] { 4, 16 }, -1f, 1f);
        var target = RandomTensor(rng, new[] { 4, 16 }, -1f, 1f);
        var gradLoss = new Tensor<float>(new[] { 1.5f }, new[] { 1 });

        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        try
        {
            var loss = gpu.TryFusedMseLoss(pred, target, new[] { 1 });
            Assert.NotNull(loss);
            AssertResident(loss, "mseLoss");

            var dp = gpu.TryFusedMseLossBackward(gradLoss, pred, target, targetGradient: true, out var dy);
            Assert.NotNull(dp);
            Assert.NotNull(dy);
            AssertResident(dp, "mseDp");
            AssertResident(dy, "mseDy");

            var diff = cpu.TensorSubtract(pred, target);
            var expectedLoss = cpu.ReduceMean(cpu.TensorMultiply(diff, diff), new[] { 0, 1 }, keepDims: false);
            AssertClose(cpu.Reshape(expectedLoss, new[] { 1 }), loss, 1e-4f, "mseLoss");
            float scale = 2f * 1.5f / pred.Length;
            AssertClose(cpu.TensorMultiplyScalar(diff, scale), dp, 1e-4f, "mseDp");
            AssertClose(cpu.TensorMultiplyScalar(diff, -scale), dy, 1e-4f, "mseDy");

            int m = 4, k = 8, n = 6;
            if (gpu.SupportsFusedLinearMseLoss(m, k, n))
            {
                var x = RandomTensor(rng, new[] { m, k }, -1f, 1f);
                var w = RandomTensor(rng, new[] { k, n }, -0.5f, 0.5f);
                var b = RandomTensor(rng, new[] { n }, -0.5f, 0.5f);
                var y = RandomTensor(rng, new[] { m, n }, -1f, 1f);

                var linLoss = gpu.TryFusedLinearMseLoss(x, w, b, y, new[] { 1 });
                Assert.NotNull(linLoss);
                AssertResident(linLoss, "linearMseLoss");

                bool ok = gpu.TryFusedLinearMseLossBackward(gradLoss, x, w, b, y, out var dx, out var dw, out var db);
                Assert.True(ok);
                Assert.NotNull(dx);
                Assert.NotNull(dw);
                Assert.NotNull(db);
                AssertResident(dx, "linearMseDx");
                AssertResident(dw, "linearMseDw");
                AssertResident(db, "linearMseDb");

                var outCpu = cpu.TensorBroadcastAdd(cpu.TensorMatMul(x, w), b);
                var dCpu = cpu.TensorSubtract(outCpu, y);
                var expLinLoss = cpu.Reshape(cpu.ReduceMean(cpu.TensorMultiply(dCpu, dCpu), new[] { 0, 1 }, keepDims: false), new[] { 1 });
                AssertClose(expLinLoss, linLoss, 1e-4f, "linearMseLoss");
                var dpCpu = cpu.TensorMultiplyScalar(dCpu, 2f * 1.5f / (m * n));
                AssertClose(cpu.TensorMatMul(dpCpu, cpu.TensorTranspose(w)), dx, 1e-3f, "linearMseDx");
                AssertClose(cpu.TensorMatMul(cpu.TensorTranspose(x), dpCpu), dw, 1e-3f, "linearMseDw");
                AssertClose(cpu.ReduceSum(dpCpu, new[] { 0 }, keepDims: false), db, 1e-3f, "linearMseDb");
            }
        }
        finally
        {
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }
    }

    [SkippableFact]
    public void GroupedMatMulFloatOffsets_StaysResident_AndMatchesCpu()
    {
        var gpu = RequireBackend<IDeviceOffsetsGroupedGemmBackend>("IDeviceOffsetsGroupedGemmBackend");
        var cpu = new CpuEngine();
        var rng = new Random(1105);

        int g = 3, m = 9, k = 8, n = 6, tableRows = 12;
        var a = RandomTensor(rng, new[] { m, k }, -1f, 1f);
        var b = RandomTensor(rng, new[] { g, k, n }, -0.5f, 0.5f);
        var c = RandomTensor(rng, new[] { m, n }, -1f, 1f);
        var offsets = new Tensor<float>(new[] { 2f, 6f, 9f }, new[] { g });
        var table = RandomTensor(rng, new[] { tableRows, k }, -1f, 1f);
        var gather = new Tensor<float>(new[] { 0f, 3f, 1f, 7f, 2f, 5f, 4f, 11f, 8f }, new[] { m });

        // Warmup
        _ = gpu.GroupedRowsMatMulFloatOffsets(a, b, offsets, false);
        using (gpu.EnterGpuOp()) gpu.GetBackend()?.Synchronize();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> y, dw, yGather, dwGather;
        long readbacks;
        string[] fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            y = gpu.GroupedRowsMatMulFloatOffsets(a, b, offsets, false);
            dw = gpu.GroupedRowsWeightGradFloatOffsets(a, c, offsets);
            yGather = gpu.GroupedRowsMatMulGatherActFloatOffsets(table, gather, b, offsets, relu: true);
            dwGather = gpu.GroupedRowsWeightGradGatherFloatOffsets(table, gather, c, offsets);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"GroupedMatMulFloatOffsets: elapsed={sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        AssertResident(y, "groupedY");
        AssertResident(dw, "groupedDw");
        AssertResident(yGather, "groupedYGather");
        AssertResident(dwGather, "groupedDwGather");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);

        AssertClose(cpu.GroupedRowsMatMulFloatOffsets(a, b, offsets, false), y, 1e-3f, "groupedY");
        AssertClose(cpu.GroupedRowsWeightGradFloatOffsets(a, c, offsets), dw, 1e-3f, "groupedDw");
        AssertClose(cpu.GroupedRowsMatMulGatherActFloatOffsets(table, gather, b, offsets, relu: true), yGather, 1e-3f, "groupedYGather");
        AssertClose(cpu.GroupedRowsWeightGradGatherFloatOffsets(table, gather, c, offsets), dwGather, 1e-3f, "groupedDwGather");
    }

    [SkippableFact]
    public void NumericRecurrence_AllOps_StaysResident_ZeroReadbacks_AndMatchesCpu()
    {
        var gpu = RequireBackend<INumericRecurrenceBackend>("INumericRecurrenceBackend");
        var cpu = new CpuEngine();
        var rng = new Random(1106);

        int batch = 3, n = 8;
        var lower = RandomTensor(rng, new[] { batch, n - 1 }, -0.2f, 0.2f);
        var diag = RandomTensor(rng, new[] { batch, n }, 2.0f, 3.0f);
        var upper = RandomTensor(rng, new[] { batch, n - 1 }, -0.2f, 0.2f);
        var rhs = RandomTensor(rng, new[] { batch, n }, -1f, 1f);
        var slopes = RandomTensor(rng, new[] { batch, n }, -2f, 2f);
        var secants = RandomTensor(rng, new[] { batch, n - 1 }, -1f, 1f);

        // Single-element edge case (n = 1)
        var d1 = new Tensor<float>(new[] { 2f, 4f }, new[] { 2, 1 });
        var r1 = new Tensor<float>(new[] { 6f, 8f }, new[] { 2, 1 });
        var emptyBand = new Tensor<float>(Array.Empty<float>(), new[] { 2, 0 });

        // CTC inputs: [T=5, N=2, C=4]
        var rawLogits = RandomTensor(rng, new[] { 5, 2, 4 }, -2f, 2f);
        var logProbs = cpu.TensorLogSoftmax(rawLogits, axis: 2);
        var targets = new Tensor<int>(new[] { 1, 2, 3, 1 }, new[] { 4 });
        int[] inLens = { 5, 4 };
        int[] tgtLens = { 2, 2 };

        var cost = RandomTensor(rng, new[] { 3, 5, 5 }, 0.1f, 5f);

        // Warmup
        _ = gpu.TensorTridiagonalSolve(lower, diag, upper, rhs);
        using (gpu.EnterGpuOp()) gpu.GetBackend()?.Synchronize();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> tri, tri1, fc, fc1, alpha, beta, gamma;
        Tensor<int> lsa;
        long readbacks;
        string[] fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            tri = gpu.TensorTridiagonalSolve(lower, diag, upper, rhs);
            tri1 = gpu.TensorTridiagonalSolve(emptyBand, d1, emptyBand, r1);
            fc = gpu.TensorFritschCarlsonLimit(slopes, secants);
            fc1 = gpu.TensorFritschCarlsonLimit(r1, emptyBand);
            (alpha, beta) = gpu.TensorCTCForwardBackward(logProbs, targets, inLens, tgtLens, blank: 0);
            gamma = gpu.TensorCTCLabelPosteriors(logProbs, targets, inLens, tgtLens, blank: 0);
            lsa = gpu.TensorLinearSumAssignment(cost);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"NumericRecurrence: elapsed={sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        AssertResident(tri, "tri");
        AssertResident(tri1, "tri1");
        AssertResident(fc, "fc");
        AssertResident(fc1, "fc1");
        AssertResident(alpha, "ctcAlpha");
        AssertResident(beta, "ctcBeta");
        AssertResident(gamma, "ctcGamma");
        AssertResident(lsa, "lsa");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);

        AssertClose(cpu.TensorTridiagonalSolve(lower, diag, upper, rhs), tri, 1e-3f, "tri");
        AssertClose(cpu.TensorTridiagonalSolve(emptyBand, d1, emptyBand, r1), tri1, 1e-5f, "tri1");
        AssertClose(cpu.TensorFritschCarlsonLimit(slopes, secants), fc, 1e-4f, "fc");
        AssertClose(cpu.TensorFritschCarlsonLimit(r1, emptyBand), fc1, 1e-5f, "fc1");
        var (expAlpha, expBeta) = cpu.TensorCTCForwardBackward(logProbs, targets, inLens, tgtLens, blank: 0);
        AssertClose(expAlpha, alpha, 1e-3f, "ctcAlpha");
        AssertClose(expBeta, beta, 1e-3f, "ctcBeta");
        AssertClose(cpu.TensorCTCLabelPosteriors(logProbs, targets, inLens, tgtLens, blank: 0), gamma, 1e-3f, "ctcGamma");
        Assert.Equal(cpu.TensorLinearSumAssignment(cost).ToArray(), lsa.ToArray());
    }
}
