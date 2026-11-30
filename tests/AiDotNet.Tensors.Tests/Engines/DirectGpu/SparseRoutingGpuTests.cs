#if NET6_0_OR_GREATER
// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Diagnostics;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.DirectGpu.HIP;
using AiDotNet.Tensors.Engines.DirectGpu.Metal;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL;
using AiDotNet.Tensors.Engines.DirectGpu.Vulkan;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Engines.Gpu.Graph;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// Sparse routing ops and readout-detached fused cross-entropy on the GPU engine under a tape: forward and gradients
/// must match the CPU engine and remain device-resident.
/// </summary>
[Collection("VulkanGlobalState")]
public sealed class SparseRoutingTapeGpuTests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;

    public SparseRoutingTapeGpuTests(DirectGpuTensorEngineTestFixture fixture) => _fixture = fixture;

    internal static Tensor<float> Rand(int[] shape, int seed)
    {
        var rng = new Random(seed);
        var t = new Tensor<float>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = (float)(rng.NextDouble() - 0.5);
        return t;
    }

    internal static Tensor<int> RandIndices(int[] shape, int numBins, int seed)
    {
        var rng = new Random(seed);
        var t = new Tensor<int>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = rng.Next(0, numBins);
        return t;
    }

    internal static void AssertClose(float[] e, float[] a, string name)
    {
        Assert.Equal(e.Length, a.Length);
        double scale = Math.Max(e.Select(v => (double)Math.Abs(v)).DefaultIfEmpty(0).Max(), 1e-6);
        for (int i = 0; i < e.Length; i++)
            Assert.True(Math.Abs(e[i] - a[i]) <= 1e-4 * scale, $"{name}[{i}]: cpu {e[i]}, gpu {a[i]} (scale {scale})");
    }

    [SkippableTheory]
    [InlineData(2, 9, 16, 4, 40)]
    [InlineData(3, 17, 32, 6, 70)]
    public void SparseRouting_TapeForwardAndGradients_MatchCpu_OnDevice(int b, int s, int g, int k, int c)
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var cpu = new CpuEngine();

        var logits = Rand([b, s, g], 1);
        var indices = RandIndices([b, s, k], g, 2);
        var table = Rand([g, c], 3);
        var upstream = Rand([b, s, c], 4);

        (float[] Y, float[] Dl, float[] Dt, float[] Counts) Run(CpuEngine e, bool onDevice)
        {
            using var tape = new GradientTape<float>();
            var picked = e.TensorGatherRowValues(logits, indices);
            var weights = e.Softmax(picked, -1);
            var mixed = e.TopKWeightedRowMix(table, indices, weights);
            var counts = e.TensorCountIndices<float>(indices, g);
            if (onDevice)
            {
                Assert.True(picked.IsGpuResident || picked.HasPendingGpuData, "TensorGatherRowValues ran on host");
                Assert.True(mixed.IsGpuResident || mixed.HasPendingGpuData, "TopKWeightedRowMix ran on host");
                Assert.True(counts.IsGpuResident || counts.HasPendingGpuData, "TensorCountIndices ran on host");
            }
            var loss = e.ReduceSum(e.TensorMultiply(mixed, upstream), [0, 1, 2], keepDims: false);
            var grads = tape.ComputeGradients(loss, [logits, table]);
            if (onDevice)
            {
                Assert.True(grads[logits].IsGpuResident || grads[logits].HasPendingGpuData, "dLogits ran on host");
                Assert.True(grads[table].IsGpuResident || grads[table].HasPendingGpuData, "dTable ran on host");
            }
            return (mixed.ToArray(), grads[logits].ToArray(), grads[table].ToArray(), counts.ToArray());
        }

        var cpuRun = Run(cpu, false);
        var gpuRun = Run(gpu, true);
        AssertClose(cpuRun.Y, gpuRun.Y, "mixed");
        AssertClose(cpuRun.Dl, gpuRun.Dl, "dLogits");
        AssertClose(cpuRun.Dt, gpuRun.Dt, "dTable");
        AssertClose(cpuRun.Counts, gpuRun.Counts, "counts");
    }

    [SkippableFact]
    public void FusedLinearCrossEntropy_DetachedReadout_MatchesCpu_OnDevice()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var cpu = new CpuEngine();

        int n = 32, d = 24, vocab = 96;
        var hInter = Rand([n, d], 10);
        var hFinal = Rand([n, d], 11);
        var w = Rand([d, vocab], 12);
        var b = Rand([vocab], 13);
        var targets = RandIndices([n], vocab, 14);

        (float Loss, float[] DhInter, float[] DhFinal, float[] Dw, float[] Db) Run(CpuEngine e, bool onDevice)
        {
            using var tape = new GradientTape<float>();
            var l1 = e.FusedLinearCrossEntropyWithLogits(hInter, w, b, targets, computeReadoutGrads: false);
            var l2 = e.FusedLinearCrossEntropyWithLogits(hFinal, w, b, targets, computeReadoutGrads: true);
            var total = e.TensorAdd(e.TensorMultiplyScalar(l1, 0.5f), l2);
            var grads = tape.ComputeGradients(total, [hInter, hFinal, w, b]);
            if (onDevice)
            {
                Assert.True(grads[hInter].IsGpuResident || grads[hInter].HasPendingGpuData, "dhInter ran on host");
                Assert.True(grads[w].IsGpuResident || grads[w].HasPendingGpuData, "dw ran on host");
            }
            return (total[0], grads[hInter].ToArray(), grads[hFinal].ToArray(), grads[w].ToArray(), grads[b].ToArray());
        }

        var c = Run(cpu, false);
        var g = Run(gpu, true);
        Assert.True(Math.Abs(c.Loss - g.Loss) <= 1e-4f, $"loss: cpu {c.Loss}, gpu {g.Loss}");
        AssertClose(c.DhInter, g.DhInter, "dhInter");
        AssertClose(c.DhFinal, g.DhFinal, "dhFinal");
        AssertClose(c.Dw, g.Dw, "dw");
        AssertClose(c.Db, g.Db, "db");
    }

    [SkippableFact]
    public void TopKWeightedRowMixBackwardTable_EntriesAbove65535_MatchesCpu_OnDevice()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var cpu = new CpuEngine();

        const int rows = 48, numEntries = 65_600, k = 4, channels = 8;
        var gradOut = Rand([rows, channels], 31);
        var indices = RandIndices([rows, k], numEntries, 32);
        var weights = Rand([rows, k], 33);

        var expected = cpu.TopKWeightedRowMixBackwardTable(gradOut, indices, weights, numEntries);
        var actual = gpu.TopKWeightedRowMixBackwardTable(gradOut, indices, weights, numEntries);
        Assert.True(actual.IsGpuResident || actual.HasPendingGpuData, "TopKWeightedRowMixBackwardTable fell back to host");
        AssertClose(expected.ToArray(), actual.ToArray(), "dTable_65600");
    }

    [SkippableFact]
    public void TensorBinCount_ExactInt32AboveFloat24BitLimit_PreservesExactUpperBin_OnDevice()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var gpu = _fixture.Engine!;
        var cpu = new CpuEngine();

        var hostInput = new Tensor<int>(new[] { 3, 16_777_217, 3 }, new[] { 3 });
        var cpuBins = cpu.TensorBinCount(hostInput);
        var gpuBins = gpu.TensorBinCount(hostInput);

        Assert.Equal(16_777_218, gpuBins.Length);
        Assert.Equal(cpuBins[0], gpuBins[0]);
        Assert.Equal(2, gpuBins[3]);
        Assert.Equal(0, gpuBins[16_777_216]);
        Assert.Equal(1, gpuBins[16_777_217]);
    }

    [SkippableFact]
    public void RecordingGpuBackend_EagerTrace_RecordsAndReplaysSparseRouting()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        var physical = _fixture.Engine!.GetBackend();
        Skip.If(physical is null || SparseRoutingResolver.Resolve(physical) is null,
            "Physical GPU backend does not implement ISparseRoutingBackend.");

        var recording = new RecordingGpuBackend(physical!) { ExecuteWhileRecording = true };
        var sr = SparseRoutingResolver.Resolve(recording);
        Assert.Same(recording, sr);

        var cpu = new CpuEngine();
        const int rows = 12, numEntries = 20, k = 3, channels = 16;
        var values1 = Rand([rows, numEntries], 41);
        var indices1 = RandIndices([rows, k], numEntries, 42);
        var table1 = Rand([numEntries, channels], 43);
        var weights1 = Rand([rows, k], 44);
        var gradMix1 = Rand([rows, channels], 45);

        using var valB = physical.AllocateBuffer(values1.ToArray());
        using var idxB = physical.AllocateIntBuffer(indices1.ToArray());
        using var tblB = physical.AllocateBuffer(table1.ToArray());
        using var wB = physical.AllocateBuffer(weights1.ToArray());
        using var gmB = physical.AllocateBuffer(gradMix1.ToArray());
        using var ygB = physical.AllocateBuffer(rows * k);
        using var ymB = physical.AllocateBuffer(rows * channels);
        using var dtB = physical.AllocateBuffer(numEntries * channels);
        using var cntB = physical.AllocateBuffer(numEntries);
        using var mmB = physical.AllocateBuffer(2);

        using var builder = new ExecutionGraphBuilder();
        recording.BeginRecording(builder);
        try
        {
            sr!.GatherRowValuesForward(valB, idxB, ygB, rows, numEntries, k);
            sr.TopKWeightedRowMixForward(tblB, idxB, wB, ymB, rows, numEntries, k, channels);
            sr.TopKWeightedRowMixBackwardTable(gmB, idxB, wB, dtB, rows, numEntries, k, channels);
            sr.CountIndicesInt32(idxB, cntB, rows * k, numEntries);
            sr.MinMaxInt32(idxB, mmB, rows * k);
        }
        finally
        {
            recording.EndRecording();
        }

        Assert.Equal(5, builder.NodeCount);
        AssertClose(cpu.TensorGatherRowValues(values1, indices1).ToArray(), physical.DownloadBuffer(ygB), "eager_gather");
        AssertClose(cpu.TopKWeightedRowMix(table1, indices1, weights1).ToArray(), physical.DownloadBuffer(ymB), "eager_mix");
        AssertClose(cpu.TopKWeightedRowMixBackwardTable(gradMix1, indices1, weights1, numEntries).ToArray(), physical.DownloadBuffer(dtB), "eager_dtable");
        AssertClose(cpu.TensorCountIndices<float>(indices1, numEntries).ToArray(), physical.DownloadBuffer(cntB), "eager_counts");

        // Zero outputs in-place, then replay the compiled graph and verify sparse-routing nodes actually execute on replay.
        physical.Fill(ygB, 0f, rows * k);
        physical.Fill(ymB, 0f, rows * channels);
        physical.Fill(dtB, 0f, numEntries * channels);
        physical.Fill(cntB, 0f, numEntries);
        physical.Fill(mmB, 0f, 2);

        var compiled = builder.Build();
        compiled.Execute(physical);

        AssertClose(cpu.TensorGatherRowValues(values1, indices1).ToArray(), physical.DownloadBuffer(ygB), "replay_gather");
        AssertClose(cpu.TopKWeightedRowMix(table1, indices1, weights1).ToArray(), physical.DownloadBuffer(ymB), "replay_mix");
        AssertClose(cpu.TopKWeightedRowMixBackwardTable(gradMix1, indices1, weights1, numEntries).ToArray(), physical.DownloadBuffer(dtB), "replay_dtable");
        AssertClose(cpu.TensorCountIndices<float>(indices1, numEntries).ToArray(), physical.DownloadBuffer(cntB), "replay_counts");
        var mmFloats = physical.DownloadBuffer(mmB);
        var mmInts = new int[2];
        Buffer.BlockCopy(mmFloats, 0, mmInts, 0, 2 * sizeof(int));
        Assert.Equal(indices1.ToArray().Min(), mmInts[0]);
        Assert.Equal(indices1.ToArray().Max(), mmInts[1]);
    }

    [SkippableFact]
    public void GraphMode_InferenceCudaGraphAndTraining_SparseRouting_MatchesCpu_OnDevice()
    {
        Skip.IfNot(_fixture.IsAvailable, "No GPU device.");
        if (_fixture.Engine is not { } gpu)
        {
            return;
        }

        var cpu = new CpuEngine();
        var priorEngine = AiDotNetEngine.Current;
        var priorCudaGraphOverride = AiDotNet.Tensors.Engines.Compilation.CompiledInferencePlan<float>.InferenceCudaGraphOverride;
        AiDotNetEngine.Current = gpu;
        AiDotNet.Tensors.Engines.Compilation.CompiledInferencePlan<float>.InferenceCudaGraphOverride = true;
        try
        {
            const int rows = 6, numEntries = 16, k = 4, channels = 12;
            var scores = Rand([rows, numEntries], 51);
            var values = Rand([rows, numEntries], 52);
            var table = Rand([numEntries, channels], 53);
            var upstream = Rand([rows, channels], 54);

            // 1. Compiled inference with InferenceCudaGraphOverride = true (2 warmup + captured graph replays).
            AiDotNet.Tensors.Engines.Compilation.ICompiledPlan<float> infPlan;
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.EnableInference())
            {
                _ = gpu.TensorTopK(scores, k, -1, out var topIdx);
                var gathered = gpu.TensorGatherRowValues(values, topIdx);
                var weights = gpu.Softmax(gathered, -1);
                var mixed = gpu.TopKWeightedRowMix(table, topIdx, weights);
                var counts = gpu.TensorCountIndices<float>(topIdx, numEntries);
                var combined = gpu.TensorAdd(
                    gpu.ReduceSum(mixed, [0, 1], keepDims: false),
                    gpu.TensorMultiplyScalar(gpu.ReduceSum(counts, [0], keepDims: false), 0.1f));
                infPlan = scope.CompileInference<float>();
                _ = combined;
            }

            using (infPlan)
            {
                for (int step = 0; step < 5; step++)
                {
                    var stepScores = Rand([rows, numEntries], 60 + step);
                    infPlan.SetInputs(new[] { stepScores });
                    var gpuOut = infPlan.Execute().ToArray();

                    _ = cpu.TensorTopK(stepScores, k, -1, out var cpuIdx);
                    var cpuGathered = cpu.TensorGatherRowValues(values, cpuIdx);
                    var cpuWeights = cpu.Softmax(cpuGathered, -1);
                    var cpuMixed = cpu.TopKWeightedRowMix(table, cpuIdx, cpuWeights);
                    var cpuCounts = cpu.TensorCountIndices<float>(cpuIdx, numEntries);
                    var cpuOut = cpu.TensorAdd(
                        cpu.ReduceSum(cpuMixed, [0, 1], keepDims: false),
                        cpu.TensorMultiplyScalar(cpu.ReduceSum(cpuCounts, [0], keepDims: false), 0.1f)).ToArray();

                    AssertClose(cpuOut, gpuOut, $"gpu_compiled_inf_step_{step}");
                }
            }

            // 2. Compiled training on DirectGpuTensorEngine across mutated inputs.
            AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlan<float> trainPlan;
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.EnableTraining(new[] { values, table }))
            {
                _ = gpu.TensorTopK(scores, k, -1, out var topIdx);
                var gathered = gpu.TensorGatherRowValues(values, topIdx);
                var weights = gpu.Softmax(gathered, -1);
                var mixed = gpu.TopKWeightedRowMix(table, topIdx, weights);
                var loss = gpu.ReduceSum(gpu.TensorMultiply(mixed, upstream), [0, 1], keepDims: false);
                trainPlan = scope.CompileTraining(new[] { values, table });
                _ = loss;
            }

            using (trainPlan)
            {
                for (int step = 0; step < 3; step++)
                {
                    var nextScores = Rand([rows, numEntries], 75 + step);
                    nextScores.AsSpan().CopyTo(scores.AsWritableSpan());
                    scores.IncrementVersion();

                    var gpuLoss = trainPlan.Step().ToArray();
                    var gpuDValues = trainPlan.Gradients[0].ToArray();
                    var gpuDTable = trainPlan.Gradients[1].ToArray();

                    using var tape = new GradientTape<float>();
                    _ = cpu.TensorTopK(nextScores, k, -1, out var cpuIdx);
                    var cpuGathered = cpu.TensorGatherRowValues(values, cpuIdx);
                    var cpuWeights = cpu.Softmax(cpuGathered, -1);
                    var cpuMixed = cpu.TopKWeightedRowMix(table, cpuIdx, cpuWeights);
                    var cpuLoss = cpu.ReduceSum(cpu.TensorMultiply(cpuMixed, upstream), [0, 1], keepDims: false);
                    var cpuGrads = tape.ComputeGradients(cpuLoss, [values, table]);

                    AssertClose(cpuLoss.ToArray(), gpuLoss, $"gpu_compiled_train_loss_{step}");
                    AssertClose(cpuGrads[values].ToArray(), gpuDValues, $"gpu_compiled_train_dValues_{step}");
                    AssertClose(cpuGrads[table].ToArray(), gpuDTable, $"gpu_compiled_train_dTable_{step}");
                }
            }
        }
        finally
        {
            AiDotNet.Tensors.Engines.Compilation.CompiledInferencePlan<float>.InferenceCudaGraphOverride = priorCudaGraphOverride;
            AiDotNetEngine.Current = priorEngine;
        }
    }
}

/// <summary>
/// Every backend's <see cref="ISparseRoutingBackend"/> kernels driven directly against the CPU engine, verifying zero
/// host-device transfers during kernel execution across all 6 GPU backends.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class SparseRoutingBackendParityTests
    : IClassFixture<OpenClBackendTestFixture>, IClassFixture<HipBackendTestFixture>
{
    private readonly OpenClBackendTestFixture _openClFixture;
    private readonly HipBackendTestFixture _hipFixture;

    public SparseRoutingBackendParityTests(OpenClBackendTestFixture openClFixture, HipBackendTestFixture hipFixture)
    {
        _openClFixture = openClFixture;
        _hipFixture = hipFixture;
    }

    public static TheoryData<int, int, int, int> Shapes => new()
    {
        { 18, 16, 4, 40 },
        { 9, 24, 1, 33 },    // top-1; channels not a multiple of 32
        { 31, 12, 5, 70 },   // rows not a multiple of 8; channels > 64
        { 25, 300, 4, 16 },  // numEntries > 256: exercises both shared-memory and global-atomic count paths
    };

    private static void Check(IDirectGpuBackend backend, int rows, int numEntries, int k, int channels)
    {
        var sr = Assert.IsAssignableFrom<ISparseRoutingBackend>(backend);
        var cpu = new CpuEngine();

        var values = SparseRoutingTapeGpuTests.Rand([rows, numEntries], 21);
        var indices = SparseRoutingTapeGpuTests.RandIndices([rows, k], numEntries, 22);
        var gradGather = SparseRoutingTapeGpuTests.Rand([rows, k], 23);
        var table = SparseRoutingTapeGpuTests.Rand([numEntries, channels], 24);
        var weights = SparseRoutingTapeGpuTests.Rand([rows, k], 25);
        var gradMix = SparseRoutingTapeGpuTests.Rand([rows, channels], 26);

        var idxArr = indices.ToArray();
        var yGather = cpu.TensorGatherRowValues(values, indices).ToArray();
        var dvGather = cpu.TensorGatherRowValuesBackward(gradGather, indices, numEntries).ToArray();
        var yMix = cpu.TopKWeightedRowMix(table, indices, weights).ToArray();
        var dwMix = cpu.TopKWeightedRowMixBackwardWeights(gradMix, table, indices).ToArray();
        var dtMix = cpu.TopKWeightedRowMixBackwardTable(gradMix, indices, weights, numEntries).ToArray();
        var counts = cpu.TensorCountIndices<float>(indices, numEntries).ToArray();

        using var valB = backend.AllocateBuffer(values.ToArray());
        using var idxB = backend.AllocateIntBuffer(idxArr);
        using var ggB = backend.AllocateBuffer(gradGather.ToArray());
        using var tblB = backend.AllocateBuffer(table.ToArray());
        using var wB = backend.AllocateBuffer(weights.ToArray());
        using var gmB = backend.AllocateBuffer(gradMix.ToArray());

        using var ygB = backend.AllocateBuffer(rows * k);
        using var dvB = backend.AllocateBuffer(rows * numEntries);
        using var ymB = backend.AllocateBuffer(rows * channels);
        using var dwB = backend.AllocateBuffer(rows * k);
        using var dtB = backend.AllocateBuffer(numEntries * channels);
        using var cntB = backend.AllocateBuffer(numEntries);
        using var mmB = backend.AllocateBuffer(2);

        GpuResidencyScope scope;
        using (scope = GpuResidencyScope.Begin(captureOperations: true))
        {
            sr.GatherRowValuesForward(valB, idxB, ygB, rows, numEntries, k);
            sr.GatherRowValuesBackward(ggB, idxB, dvB, rows, numEntries, k);
            sr.TopKWeightedRowMixForward(tblB, idxB, wB, ymB, rows, numEntries, k, channels);
            sr.TopKWeightedRowMixBackwardWeights(gmB, tblB, idxB, dwB, rows, numEntries, k, channels);
            sr.TopKWeightedRowMixBackwardTable(gmB, idxB, wB, dtB, rows, numEntries, k, channels);
            sr.CountIndicesInt32(idxB, cntB, rows * k, numEntries);
            sr.MinMaxInt32(idxB, mmB, rows * k);
        }

        Assert.True(scope.Uploads + scope.Downloads == 0,
            "sparse routing crossed the host-device boundary: "
            + string.Join(", ", scope.Events.Select(e => $"{e.Kind} {e.Bytes} B {e.Operation}")));

        SparseRoutingTapeGpuTests.AssertClose(yGather, backend.DownloadBuffer(ygB), "yGather");
        SparseRoutingTapeGpuTests.AssertClose(dvGather, backend.DownloadBuffer(dvB), "dvGather");
        SparseRoutingTapeGpuTests.AssertClose(yMix, backend.DownloadBuffer(ymB), "yMix");
        SparseRoutingTapeGpuTests.AssertClose(dwMix, backend.DownloadBuffer(dwB), "dwMix");
        SparseRoutingTapeGpuTests.AssertClose(dtMix, backend.DownloadBuffer(dtB), "dtMix");
        SparseRoutingTapeGpuTests.AssertClose(counts, backend.DownloadBuffer(cntB), "counts");
        var mmFloats = backend.DownloadBuffer(mmB);
        var mmInts = new int[2];
        Buffer.BlockCopy(mmFloats, 0, mmInts, 0, 2 * sizeof(int));
        Assert.Equal(idxArr.Min(), mmInts[0]);
        Assert.Equal(idxArr.Max(), mmInts[1]);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void OpenCl_MatchesCpu_OnDevice(int rows, int numEntries, int k, int channels)
    {
        var backend = _openClFixture.Backend;
        if (backend.InitializationState == GpuBackendInitializationState.Failed)
            throw new InvalidOperationException("OpenCL initialization failed.", backend.InitializationException);
        Skip.IfNot(_openClFixture.IsAvailable, "OpenCL is not available.");
        Check(backend, rows, numEntries, k, channels);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Vulkan_MatchesCpu_OnDevice(int rows, int numEntries, int k, int channels)
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");
        Check(backend, rows, numEntries, k, channels);
    }

    [SkippableFact]
    public void Vulkan_ChunkedWorkgroupsAndBatchedUploads_PreserveDataAndDeferredDisposals()
    {
        var backend = VulkanBackend.Instance;
        Skip.IfNot(backend.Initialize() && backend.IsGlslCompilerAvailable, "Vulkan with a GLSL compiler is not available.");

        // 1. Force 1-workgroup-per-launch chunking across all sparse-routing dispatches (> 256 workItems -> multiple chunks).
        backend.MaxSparseRoutingWorkgroupsXForTests = 1;
        try
        {
            Check(backend, rows: 35, numEntries: 20, k: 4, channels: 32);
        }
        finally
        {
            backend.MaxSparseRoutingWorkgroupsXForTests = null;
        }

        // 2. Inside BeginBatch..EndBatch, disposing a batch-uploaded buffer immediately must NOT allow a subsequent
        // same-sized upload in the same batch to reuse/overwrite its staging or storage before submission completes,
        // and TopKWeightedRowMixBackwardTable's internal CSR buffer must survive until EndBatch.
        const int n = 64;
        var data1 = Enumerable.Range(0, n).Select(i => (float)(i + 1)).ToArray();
        var data2 = Enumerable.Range(0, n).Select(i => (float)(1000 + i)).ToArray();
        using var out1 = backend.AllocateBuffer(n);
        using var out2 = backend.AllocateBuffer(n);

        const int rows = 8, numEntries = 6, k = 2, channels = 8;
        var gradMix = SparseRoutingTapeGpuTests.Rand([rows, channels], 91);
        var indices = SparseRoutingTapeGpuTests.RandIndices([rows, k], numEntries, 92);
        var weights = SparseRoutingTapeGpuTests.Rand([rows, k], 93);
        using var gmB = backend.AllocateBuffer(gradMix.ToArray());
        using var idxB = backend.AllocateIntBuffer(indices.ToArray());
        using var wB = backend.AllocateBuffer(weights.ToArray());
        using var dtB = backend.AllocateBuffer(numEntries * channels);

        backend.BeginBatch();
        try
        {
            var up1 = backend.AllocateBuffer(data1);
            backend.Scale(up1, out1, 1.0f, n);
            up1.Dispose(); // Disposed mid-batch before up2 is allocated!

            var up2 = backend.AllocateBuffer(data2);
            backend.Scale(up2, out2, 1.0f, n);
            up2.Dispose();

            ((ISparseRoutingBackend)backend).TopKWeightedRowMixBackwardTable(
                gmB, idxB, wB, dtB, rows, numEntries, k, channels);
        }
        finally
        {
            backend.EndBatch();
        }

        Assert.Equal(data1, backend.DownloadBuffer(out1));
        Assert.Equal(data2, backend.DownloadBuffer(out2));
        var expectedDt = new CpuEngine().TopKWeightedRowMixBackwardTable(gradMix, indices, weights, numEntries).ToArray();
        SparseRoutingTapeGpuTests.AssertClose(expectedDt, backend.DownloadBuffer(dtB), "batched_csr_dtable");
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Cuda_MatchesCpu_OnDevice(int rows, int numEntries, int k, int channels)
    {
        using var backend = new CudaBackend();
        Skip.IfNot(backend.IsAvailable, "CUDA is not available.");
        Check(backend, rows, numEntries, k, channels);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Hip_MatchesCpu_OnDevice(int rows, int numEntries, int k, int channels)
    {
        var backend = _hipFixture.Backend;
        if (backend.InitializationState == GpuBackendInitializationState.Failed)
            throw new InvalidOperationException("HIP initialization failed.", backend.InitializationException);
        Skip.IfNot(_hipFixture.IsAvailable, "HIP is not available.");
        Check(backend, rows, numEntries, k, channels);
    }

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Metal_MatchesCpu_OnDevice(int rows, int numEntries, int k, int channels)
    {
        Skip.IfNot(OperatingSystem.IsMacOS() || OperatingSystem.IsIOS(), "Metal is only available on macOS/iOS.");
        using var backend = new MetalBackend();
        Skip.IfNot(backend.IsAvailable, "Metal is not available.");
        Check(backend, rows, numEntries, k, channels);
    }

#if NET7_0_OR_GREATER
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void WebGpu_MatchesCpu_OnDevice(int rows, int numEntries, int k, int channels)
    {
        var backend = DawnHostedWebGpu.BackendOrSkip();
        Check(backend, rows, numEntries, k, channels);
    }
#endif
}
#endif
