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
public sealed class GpuGeneralAndServingWave12Tests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    private readonly ITestOutputHelper _output;

    public GpuGeneralAndServingWave12Tests(DirectGpuTensorEngineTestFixture fixture, ITestOutputHelper output)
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

    private static Tensor<int> RandomIntTensor(Random rng, int[] shape, int minInclusive, int maxExclusive)
    {
        var t = new Tensor<int>(shape);
        var arr = t.GetDataArray();
        for (int i = 0; i < arr.Length; i++)
            arr[i] = rng.Next(minInclusive, maxExclusive);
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
    public void SparseRouting_ForwardBackwardAndCount_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            var backend = gpu.GetBackend();
            Skip.If(backend is null || SparseRoutingResolver.Resolve(backend) is null, "Backend lacks SparseRouting capability.");
        }

        var cpu = new CpuEngine();
        var rng = new Random(1201);

        const int rows = 8;
        const int cols = 16;
        const int k = 3;
        const int numEntries = 12;
        const int channels = 10;

        var values = RandomTensor(rng, new[] { rows, cols }, -2f, 2f);
        var gatherIdx = RandomIntTensor(rng, new[] { rows, k }, 0, cols);
        var gradGather = RandomTensor(rng, new[] { rows, k }, -1f, 1f);

        var table = RandomTensor(rng, new[] { numEntries, channels }, -1.5f, 1.5f);
        var mixIdx = RandomIntTensor(rng, new[] { rows, k }, 0, numEntries);
        var weights = RandomTensor(rng, new[] { rows, k }, 0.05f, 1.0f);
        var gradMix = RandomTensor(rng, new[] { rows, channels }, -1f, 1f);

        // Warmup
        _ = gpu.TensorGatherRowValues(values, gatherIdx);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> gathered, dv, mixed, dw, dt, countsF;
        long readbacks;
        System.Collections.Generic.IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            gathered = gpu.TensorGatherRowValues(values, gatherIdx);
            dv = gpu.TensorGatherRowValuesBackward(gradGather, gatherIdx, cols);
            mixed = gpu.TopKWeightedRowMix(table, mixIdx, weights);
            dw = gpu.TopKWeightedRowMixBackwardWeights(gradMix, table, mixIdx);
            dt = gpu.TopKWeightedRowMixBackwardTable(gradMix, mixIdx, weights, numEntries);
            countsF = gpu.TensorCountIndices<float>(mixIdx, numEntries);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"SparseRouting 6-op batch: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);
        AssertResident(gathered, "gathered");
        AssertResident(dv, "dv");
        AssertResident(mixed, "mixed");
        AssertResident(dw, "dw");
        AssertResident(dt, "dt");
        AssertResident(countsF, "countsF");

        AssertClose(cpu.TensorGatherRowValues(values, gatherIdx), gathered, 1e-5f, "GatherRowValues");
        AssertClose(cpu.TensorGatherRowValuesBackward(gradGather, gatherIdx, cols), dv, 1e-4f, "GatherRowValuesBackward");
        AssertClose(cpu.TopKWeightedRowMix(table, mixIdx, weights), mixed, 1e-4f, "TopKWeightedRowMix");
        AssertClose(cpu.TopKWeightedRowMixBackwardWeights(gradMix, table, mixIdx), dw, 1e-4f, "TopKWeightedRowMixBackwardWeights");
        AssertClose(cpu.TopKWeightedRowMixBackwardTable(gradMix, mixIdx, weights, numEntries), dt, 1e-4f, "TopKWeightedRowMixBackwardTable");
        AssertClose(cpu.TensorCountIndices<float>(mixIdx, numEntries), countsF, 1e-5f, "TensorCountIndices");
    }

    [SkippableFact]
    public void GroupedMatMul_ForwardAndWeightGrad_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireBackend<IGroupedGemmBackend>("IGroupedGemmBackend");
        var cpu = new CpuEngine();
        var rng = new Random(1202);

        const int g = 3;
        const int m = 9;
        const int k = 6;
        const int n = 8;
        int[] ends = new[] { 2, 6, 9 };

        var a = RandomTensor(rng, new[] { m, k }, -1f, 1f);
        var b = RandomTensor(rng, new[] { g, k, n }, -1f, 1f);
        var bT = RandomTensor(rng, new[] { g, n, k }, -1f, 1f);
        var bias = RandomTensor(rng, new[] { g, n }, -0.5f, 0.5f);
        var c = RandomTensor(rng, new[] { m, n }, -1f, 1f);

        // Warmup
        _ = gpu.GroupedRowsMatMul(a, b, ends, transposeB: false);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> yNoBias, yBiasT, dw;
        long readbacks;
        System.Collections.Generic.IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            yNoBias = gpu.GroupedRowsMatMul(a, b, ends, transposeB: false);
            yBiasT = gpu.GroupedRowsMatMul(a, bT, ends, transposeB: true, bias: bias);
            dw = gpu.GroupedRowsWeightGrad(a, c, ends);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"GroupedMatMul 3-op batch: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);
        AssertResident(yNoBias, "yNoBias");
        AssertResident(yBiasT, "yBiasT");
        AssertResident(dw, "dw");

        AssertClose(cpu.GroupedRowsMatMul(a, b, ends, transposeB: false), yNoBias, 1e-3f, "GroupedRowsMatMul");
        AssertClose(cpu.GroupedRowsMatMul(a, bT, ends, transposeB: true, bias: bias), yBiasT, 1e-3f, "GroupedRowsMatMulTransposeBias");
        AssertClose(cpu.GroupedRowsWeightGrad(a, c, ends), dw, 1e-3f, "GroupedRowsWeightGrad");
    }

    [SkippableFact]
    public void TailLogSumExp_ForwardAndBackward_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireBackend<ITailLogSumExpBackend>("ITailLogSumExpBackend");
        var cpu = new CpuEngine();
        var rng = new Random(1203);

        const int rows = 8;
        const int cols = 64;
        const int k = 4;

        var logProbs = RandomTensor(rng, new[] { rows, cols }, -6f, -0.1f);
        var topIdx = new Tensor<int>(new[] { rows, k });
        var idxArr = topIdx.GetDataArray();
        for (int r = 0; r < rows; r++)
        {
            for (int j = 0; j < k; j++)
                idxArr[r * k + j] = (r * 7 + j * 5) % cols;
        }
        var gradTail = RandomTensor(rng, new[] { rows, 1 }, -1f, 1f);

        // Warmup
        _ = gpu.TailLogSumExp(logProbs, topIdx);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> tail, dx;
        long readbacks;
        System.Collections.Generic.IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            tail = gpu.TailLogSumExp(logProbs, topIdx);
            dx = gpu.TailLogSumExpGradient(logProbs, topIdx, tail, gradTail);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"TailLogSumExp fwd+bwd: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);
        AssertResident(tail, "tail");
        AssertResident(dx, "dx");

        var expectedTail = cpu.TailLogSumExp(logProbs, topIdx);
        var expectedDx = cpu.TailLogSumExpGradient(logProbs, topIdx, expectedTail, gradTail);
        AssertClose(expectedTail, tail, 1e-4f, "TailLogSumExp");
        AssertClose(expectedDx, dx, 1e-4f, "TailLogSumExpGradient");
    }

    [SkippableFact]
    public void LogSumExp_InferenceAndTapeBackward_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireBackend<IGpuBatchExecution>("IGpuBatchExecution");
        var cpu = new CpuEngine();
        IEngine gpuEngine = gpu;
        IEngine cpuEngine = cpu;
        var rng = new Random(1204);

        var x = RandomTensor(rng, new[] { 3, 5, 16 }, -3f, 3f);

        // Warmup
        _ = gpuEngine.TensorLogSumExp(x, axis: -1, keepDims: true);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> lseLastKeep, lseMidDrop;
        long readbacks;
        System.Collections.Generic.IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            lseLastKeep = gpuEngine.TensorLogSumExp(x, axis: 2, keepDims: true);
            lseMidDrop = gpuEngine.TensorLogSumExp(x, axis: 1, keepDims: false);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"LogSumExp inference: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);
        AssertResident(lseLastKeep, "lseLastKeep");
        AssertResident(lseMidDrop, "lseMidDrop");

        AssertClose(cpuEngine.TensorLogSumExp(x, axis: 2, keepDims: true), lseLastKeep, 1e-4f, "LogSumExpLastKeep");
        AssertClose(cpuEngine.TensorLogSumExp(x, axis: 1, keepDims: false), lseMidDrop, 1e-4f, "LogSumExpMidDrop");

        // Tape backward check
        var prevEngine = AiDotNetEngine.Current;
        Tensor<float> gxGpu;
        try
        {
            AiDotNetEngine.Current = gpu;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
            DirectGpuEngineOptions.StrictGpuLeases = true;
            using var tape = new GradientTape<float>();
            var y = gpuEngine.TensorLogSumExp(x, axis: 1, keepDims: false);
            var loss = gpu.ReduceSum(y, new[] { 0, 1 }, keepDims: false);
            gxGpu = tape.ComputeGradients(loss, new[] { x })[x];
            AssertResident(gxGpu, "gradLogSumExp");
        }
        finally
        {
            AiDotNetEngine.Current = prevEngine;
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        Tensor<float> gxCpu;
        try
        {
            AiDotNetEngine.Current = cpu;
            using var tape = new GradientTape<float>();
            var y = cpuEngine.TensorLogSumExp(x, axis: 1, keepDims: false);
            var loss = cpu.ReduceSum(y, new[] { 0, 1 }, keepDims: false);
            gxCpu = tape.ComputeGradients(loss, new[] { x })[x];
        }
        finally
        {
            AiDotNetEngine.Current = prevEngine;
        }

        AssertClose(gxCpu, gxGpu, 1e-4f, "LogSumExpBackward");
    }

    [SkippableFact]
    public void ElementwiseExtra_AllTenOps_StayResident_ZeroReadbacks_MatchCpu()
    {
        var gpu = RequireGpu();
        var cpu = new CpuEngine();
        var rng = new Random(1205);

        var xSigned = RandomTensor(rng, new[] { 4, 32 }, -1.2f, 1.2f);
        var xPos = RandomTensor(rng, new[] { 4, 32 }, 0.2f, 5.0f);
        var xGe1 = RandomTensor(rng, new[] { 4, 32 }, 1.05f, 5.0f);
        var xGtNeg1 = RandomTensor(rng, new[] { 4, 32 }, -0.8f, 3.0f);

        // Warmup
        _ = gpu.TensorAsinh(xSigned);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> acosh, asinh, exp2, expm1, log10, log1p, log2, rsqrt, tan, trunc;
        long readbacks;
        System.Collections.Generic.IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            acosh = gpu.TensorAcosh(xGe1);
            asinh = gpu.TensorAsinh(xSigned);
            exp2 = gpu.TensorExp2(xSigned);
            expm1 = gpu.TensorExpm1(xSigned);
            log10 = gpu.TensorLog10(xPos);
            log1p = gpu.TensorLog1p(xGtNeg1);
            log2 = gpu.TensorLog2(xPos);
            rsqrt = gpu.TensorRsqrt(xPos);
            tan = gpu.TensorTan(xSigned);
            trunc = gpu.TensorTrunc(xSigned);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"ElementwiseExtra 10-op batch: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);
        AssertResident(acosh, "Acosh");
        AssertResident(asinh, "Asinh");
        AssertResident(exp2, "Exp2");
        AssertResident(expm1, "Expm1");
        AssertResident(log10, "Log10");
        AssertResident(log1p, "Log1p");
        AssertResident(log2, "Log2");
        AssertResident(rsqrt, "Rsqrt");
        AssertResident(tan, "Tan");
        AssertResident(trunc, "Trunc");

        AssertClose(cpu.TensorAcosh(xGe1), acosh, 1e-4f, "Acosh");
        AssertClose(cpu.TensorAsinh(xSigned), asinh, 1e-4f, "Asinh");
        AssertClose(cpu.TensorExp2(xSigned), exp2, 1e-4f, "Exp2");
        AssertClose(cpu.TensorExpm1(xSigned), expm1, 1e-4f, "Expm1");
        AssertClose(cpu.TensorLog10(xPos), log10, 1e-4f, "Log10");
        AssertClose(cpu.TensorLog1p(xGtNeg1), log1p, 1e-4f, "Log1p");
        AssertClose(cpu.TensorLog2(xPos), log2, 1e-4f, "Log2");
        AssertClose(cpu.TensorRsqrt(xPos), rsqrt, 1e-4f, "Rsqrt");
        AssertClose(cpu.TensorTan(xSigned), tan, 1e-4f, "Tan");
        AssertClose(cpu.TensorTrunc(xSigned), trunc, 1e-6f, "Trunc");
    }

    [SkippableFact]
    public void ChannelsLast_LayoutAndBatchNorm_StayResident_ZeroReadbacks_MatchRoundTrip()
    {
        var gpu = RequireBackend<IChannelsLastBackend>("IChannelsLastBackend");
        var rng = new Random(1206);

        var x = RandomTensor(rng, new[] { 2, 4, 4, 4 }, -1f, 1f);
        var gamma = RandomTensor(rng, new[] { 4 }, 0.5f, 1.5f);
        var beta = RandomTensor(rng, new[] { 4 }, -0.2f, 0.2f);
        var gradOut = RandomTensor(rng, new[] { 2, 4, 4, 4 }, -1f, 1f);

        // Warmup & capability check
        var probeNhwc = gpu.TryChangeLayout(x, toChannelsLast: true);
        Skip.If(probeNhwc is null, "Backend declined TryChangeLayout.");

        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float>? nhwc, roundTrip, bnY, bnMean, bnVar, bnDx;
        Tensor<float>? bnDg = null;
        Tensor<float>? bnDb = null;
        long readbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            nhwc = gpu.TryChangeLayout(x, toChannelsLast: true);
            Assert.NotNull(nhwc);
            roundTrip = gpu.TryChangeLayout(nhwc, toChannelsLast: false);
            bnY = gpu.TryBatchNormChannelsLast(nhwc, gamma, beta, 1e-5, act: 0, slope: 0f, out bnMean, out bnVar);
            if (bnY is not null && bnMean is not null && bnVar is not null)
                bnDx = gpu.TryBatchNormChannelsLastBackward(gradOut, bnY, nhwc, gamma, bnMean, bnVar, 1e-5, act: 0, slope: 0f, out bnDg, out bnDb);
            else
                bnDx = null;
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
        }
        finally
        {
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"ChannelsLast batch: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.NotNull(roundTrip);
        AssertResident(roundTrip, "roundTrip");
        AssertClose(x, roundTrip, 1e-6f, "ChannelsLastRoundTrip");

        if (bnY is not null)
        {
            AssertResident(bnY, "bnY");
            Assert.NotNull(bnMean);
            Assert.NotNull(bnVar);
            AssertResident(bnMean, "bnMean");
            AssertResident(bnVar, "bnVar");
        }
        if (bnDx is not null)
        {
            AssertResident(bnDx, "bnDx");
            Assert.NotNull(bnDg);
            Assert.NotNull(bnDb);
            AssertResident(bnDg, "bnDg");
            AssertResident(bnDb, "bnDb");
        }
    }
}
