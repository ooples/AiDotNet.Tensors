using System;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.TestHelpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("DirectGpuSerial")]
public sealed class GpuGeneralAndServingWave10Tests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    private readonly ITestOutputHelper _output;

    public GpuGeneralAndServingWave10Tests(DirectGpuTensorEngineTestFixture fixture, ITestOutputHelper output)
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

    private static Tensor<float> CloneTensor(Tensor<float> source)
    {
        var copy = new Tensor<float>((int[])source._shape.Clone());
        Array.Copy(source.ToArray(), copy.GetDataArray(), source.Length);
        return copy;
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
    public void KvCacheAppend_StaysResident_ZeroReadbacks_AndMatchesCpu()
    {
        var gpu = RequireBackend<IKvCacheAppendBackend>("IKvCacheAppendBackend");
        var cpu = new CpuEngine();
        var rng = new Random(1001);

        int batch = 4, capacity = 16, width = 32;
        var cacheCpu = new Tensor<float>(new[] { batch, capacity, width });
        var cacheGpu = CloneTensor(cacheCpu);
        var posCpu = new Tensor<float>(new[] { 0f }, new[] { 1 });
        var posGpu = new Tensor<float>(new[] { 0f }, new[] { 1 });
        var v0 = RandomTensor(rng, new[] { batch, width });
        var v1 = RandomTensor(rng, new[] { batch, width });
        var v2 = RandomTensor(rng, new[] { batch, width });

        // Warmup with separate tensors
        var warmCache = new Tensor<float>(new[] { 1, 4, 8 });
        var warmPos = new Tensor<float>(new[] { 0f }, new[] { 1 });
        _ = gpu.KvCacheAppend(warmCache, warmPos, RandomTensor(rng, new[] { 1, 8 }));
        using (gpu.EnterGpuOp()) gpu.GetBackend()?.Synchronize();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        Tensor<float> m0, m1, m2;
        long readbacks;
        string[] fallbacks;
        var sw = new Stopwatch();
        try
        {
            GpuLaunchProbe.Reset();
            sw.Start();
            m0 = gpu.KvCacheAppend(cacheGpu, posGpu, v0);
            m1 = gpu.KvCacheAppend(cacheGpu, posGpu, v1);
            m2 = gpu.KvCacheAppend(cacheGpu, posGpu, v2);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"KvCacheAppend 3-step: elapsed={sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        AssertResident(m0, "mask0");
        AssertResident(m1, "mask1");
        AssertResident(m2, "mask2");
        AssertResident(cacheGpu, "cache");
        AssertResident(posGpu, "position");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);

        var cm0 = cpu.KvCacheAppend(cacheCpu, posCpu, v0);
        var cm1 = cpu.KvCacheAppend(cacheCpu, posCpu, v1);
        var cm2 = cpu.KvCacheAppend(cacheCpu, posCpu, v2);
        AssertClose(cm0, m0, 1e-6f, "mask0");
        AssertClose(cm1, m1, 1e-6f, "mask1");
        AssertClose(cm2, m2, 1e-6f, "mask2");
        AssertClose(cacheCpu, cacheGpu, 1e-6f, "cache");
        AssertClose(posCpu, posGpu, 1e-6f, "position");
    }

    [SkippableFact]
    public void CausalConv1dStep_StaysResident_ZeroReadbacks_AndMatchesCpu()
    {
        var gpu = RequireBackend<ICausalConv1dStepBackend>("ICausalConv1dStepBackend");
        var cpu = new CpuEngine();
        var rng = new Random(1002);

        int taps = 3, batch = 4, channels = 32;
        var histCpu = RandomTensor(rng, new[] { taps, batch, channels });
        var histGpu = CloneTensor(histCpu);
        var x = RandomTensor(rng, new[] { batch, channels });
        var w = RandomTensor(rng, new[] { channels, taps + 1 });
        var b = RandomTensor(rng, new[] { channels });

        // Warmup
        _ = gpu.CausalConv1dStep(RandomTensor(rng, new[] { taps, 1, 8 }), RandomTensor(rng, new[] { 1, 8 }),
            RandomTensor(rng, new[] { 8, taps + 1 }), RandomTensor(rng, new[] { 8 }), silu: true);
        using (gpu.EnterGpuOp()) gpu.GetBackend()?.Synchronize();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        Tensor<float> yBias, yNoBias;
        long readbacks;
        string[] fallbacks;
        try
        {
            GpuLaunchProbe.Reset();
            yBias = gpu.CausalConv1dStep(histGpu, x, w, b, silu: true);
            yNoBias = gpu.CausalConv1dStep(histGpu, x, w, null, silu: false);
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        AssertResident(yBias, "CausalConv1dStep(bias,silu)");
        AssertResident(yNoBias, "CausalConv1dStep(nobias)");
        AssertResident(histGpu, "history");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);

        var cyBias = cpu.CausalConv1dStep(histCpu, x, w, b, silu: true);
        var cyNoBias = cpu.CausalConv1dStep(histCpu, x, w, null, silu: false);
        AssertClose(cyBias, yBias, 1e-4f, "CausalConv1dStep(bias,silu)");
        AssertClose(cyNoBias, yNoBias, 1e-4f, "CausalConv1dStep(nobias)");
        AssertClose(histCpu, histGpu, 1e-5f, "history");
    }

    [SkippableFact]
    public void GatedDeltaNetStep_StaysResident_ZeroReadbacks_AndMatchesCpu()
    {
        var gpu = RequireBackend<IGatedDeltaNetStepBackend>("IGatedDeltaNetStepBackend");
        var cpu = new CpuEngine();
        var rng = new Random(1003);

        int rows = 4, dv = 16, dk = 16;
        var stateCpu = RandomTensor(rng, new[] { rows, dv, dk }, -0.5f, 0.5f);
        var stateGpu = CloneTensor(stateCpu);
        var q = RandomTensor(rng, new[] { rows, dk }, -0.5f, 0.5f);
        var k = RandomTensor(rng, new[] { rows, dk }, -0.5f, 0.5f);
        var v = RandomTensor(rng, new[] { rows, dv }, -0.5f, 0.5f);
        var alpha = RandomTensor(rng, new[] { rows }, 0.1f, 0.9f);
        var beta = RandomTensor(rng, new[] { rows }, 0.1f, 0.9f);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        Tensor<float> yScaled, yStd;
        long readbacks;
        string[] fallbacks;
        try
        {
            GpuLaunchProbe.Reset();
            yScaled = gpu.GatedDeltaNetStep(stateGpu, q, k, v, alpha, beta, GatedDeltaRule.ScaledKeys);
            yStd = gpu.GatedDeltaNetStep(stateGpu, q, k, v, alpha, beta, GatedDeltaRule.Standard);
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        AssertResident(yScaled, "GatedDeltaNetStep(ScaledKeys)");
        AssertResident(yStd, "GatedDeltaNetStep(Standard)");
        AssertResident(stateGpu, "state");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);

        var cyScaled = cpu.GatedDeltaNetStep(stateCpu, q, k, v, alpha, beta, GatedDeltaRule.ScaledKeys);
        var cyStd = cpu.GatedDeltaNetStep(stateCpu, q, k, v, alpha, beta, GatedDeltaRule.Standard);
        AssertClose(cyScaled, yScaled, 1e-4f, "GatedDeltaNetStep(ScaledKeys)");
        AssertClose(cyStd, yStd, 1e-4f, "GatedDeltaNetStep(Standard)");
        AssertClose(stateCpu, stateGpu, 1e-4f, "state");
    }

    [SkippableTheory]
    [InlineData(1, false)]
    [InlineData(4, true)]
    public void LookupTableGemv_UninitializedOutput_StaysResident_AndMatchesCpu(int vecDim, bool rank2Input)
    {
        var gpu = RequireBackend<ILookupTableGemvBackend>("ILookupTableGemvBackend");
        var cpu = new CpuEngine();
        var rng = new Random(1004 + vecDim);

        int outFeatures = 48, inFeatures = 32, codebookSize = 16;
        int numGroups = (inFeatures + vecDim - 1) / vecDim;
        var inputHost = RandomTensor(rng, rank2Input ? new[] { 1, inFeatures } : new[] { inFeatures });
        var codebookHost = RandomTensor(rng, new[] { codebookSize, vecDim });
        var scalesHost = RandomTensor(rng, new[] { outFeatures }, 0.2f, 2.0f);
        var idxBytes = new byte[outFeatures * numGroups];
        for (int i = 0; i < idxBytes.Length; i++)
            idxBytes[i] = (byte)rng.Next(codebookSize);
        var indices = new Tensor<byte>(idxBytes, new[] { outFeatures, numGroups });

        // Warmup so index upload is cached and recycled uninitialized output buffers are exercised.
        var warmup = gpu.TensorLookupTableGemv(inputHost, indices, codebookHost, scalesHost, outFeatures, inFeatures, vecDim);
        _ = warmup.ToArray();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        Tensor<float> actual;
        long readbacks;
        string[] fallbacks;
        try
        {
            GpuLaunchProbe.Reset();
            actual = gpu.TensorLookupTableGemv(inputHost, indices, codebookHost, scalesHost, outFeatures, inFeatures, vecDim);
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        AssertResident(actual, "TensorLookupTableGemv");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);

        var expected = cpu.TensorLookupTableGemv(inputHost, indices, codebookHost, scalesHost, outFeatures, inFeatures, vecDim);
        AssertClose(expected, actual, 1e-4f, $"TensorLookupTableGemv(vecDim={vecDim})");
    }

    [SkippableFact]
    public void CausalDepthwiseConv1D_ForwardAndBackward_StayResident_AndMatchCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            var backend = gpu.GetBackend();
            Skip.If(backend is null || CausalDepthwiseConvResolver.Resolve(backend) is null,
                "Backend lacks ICausalDepthwiseConvBackend.");
        }

        var cpu = new CpuEngine();
        var rng = new Random(1005);
        int batch = 2, seq = 12, channels = 16, taps = 4;
        var x = RandomTensor(rng, new[] { batch, seq, channels });
        var w = RandomTensor(rng, new[] { taps, channels });
        var dy = RandomTensor(rng, new[] { batch, seq, channels });

        // Warmup
        _ = gpu.CausalDepthwiseConv1D(x, w);
        using (gpu.EnterGpuOp()) gpu.GetBackend()?.Synchronize();

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        Tensor<float> y, dx, dw;
        long readbacks;
        string[] fallbacks;
        try
        {
            GpuLaunchProbe.Reset();
            y = gpu.CausalDepthwiseConv1D(x, w);
            dx = gpu.CausalDepthwiseConv1DBackwardInput(dy, w);
            dw = gpu.CausalDepthwiseConv1DBackwardKernel(dy, x, taps);
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        AssertResident(y, "CausalDepthwiseConv1D");
        AssertResident(dx, "CausalDepthwiseConv1DBackwardInput");
        AssertResident(dw, "CausalDepthwiseConv1DBackwardKernel");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);

        AssertClose(cpu.CausalDepthwiseConv1D(x, w), y, 1e-4f, "CausalDepthwiseConv1D");
        AssertClose(cpu.CausalDepthwiseConv1DBackwardInput(dy, w), dx, 1e-4f, "CausalDepthwiseConv1DBackwardInput");
        AssertClose(cpu.CausalDepthwiseConv1DBackwardKernel(dy, x, taps), dw, 1e-4f, "CausalDepthwiseConv1DBackwardKernel");
    }

    [SkippableFact]
    public void FusedLinearSparseDistillation_ChunkAccumulator_MatchesCpu_AndZeroChunkReturnsZeros()
    {
        var gpu = RequireBackend<ITransposedAGemm>("ITransposedAGemm");
        var rng = new Random(1006);
        int n = 8, d = 16, vocab = 24, rowsPerChunk = 3;
        var hidden = RandomTensor(rng, new[] { n, d }, -0.5f, 0.5f);
        var weight = RandomTensor(rng, new[] { d, vocab }, -0.5f, 0.5f);
        var bias = RandomTensor(rng, new[] { vocab }, -0.2f, 0.2f);
        var dzFull = RandomTensor(rng, new[] { n, vocab }, -0.5f, 0.5f);

        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        try
        {
            // Zero-chunk Complete() must return exact zeros despite uninitialized allocation.
            using (var emptyAcc = gpu.TryCreateFusedSparseDistillationChunkAccumulator(hidden, weight, bias, rowsPerChunk, computeReadoutGrads: true))
            {
                Assert.NotNull(emptyAcc);
                var zeroGrads = emptyAcc.Complete();
                Assert.All(zeroGrads.Hidden.ToArray(), v => Assert.Equal(0f, v));
                Assert.NotNull(zeroGrads.Weight);
                Assert.All(zeroGrads.Weight.ToArray(), v => Assert.Equal(0f, v));
                Assert.NotNull(zeroGrads.Bias);
                Assert.All(zeroGrads.Bias.ToArray(), v => Assert.Equal(0f, v));
            }

            // Multi-chunk accumulation must match CPU matmul reference and keep outputs resident.
            using var acc = gpu.TryCreateFusedSparseDistillationChunkAccumulator(hidden, weight, bias, rowsPerChunk, computeReadoutGrads: true);
            Assert.NotNull(acc);
            for (int start = 0; start < n; start += rowsPerChunk)
            {
                int rows = Math.Min(rowsPerChunk, n - start);
                var chunk = gpu.TensorNarrow(dzFull, 0, start, rows).Contiguous();
                acc.AccumulateChunk(chunk, start, rows);
            }
            var grads = acc.Complete();
            AssertResident(grads.Hidden, "dHidden");
            Assert.NotNull(grads.Weight);
            AssertResident(grads.Weight, "dWeight");
            Assert.NotNull(grads.Bias);
            AssertResident(grads.Bias, "dBias");

            var cpu = new CpuEngine();
            var expDH = cpu.TensorMatMul(dzFull, cpu.TensorTranspose(weight));
            var expDW = cpu.TensorMatMul(cpu.TensorTranspose(hidden), dzFull);
            var expDB = cpu.ReduceSum(dzFull, new[] { 0 }, keepDims: false);
            AssertClose(expDH, grads.Hidden, 1e-4f, "dHidden");
            AssertClose(expDW, grads.Weight, 1e-4f, "dWeight");
            AssertClose(expDB, grads.Bias, 1e-4f, "dBias");
        }
        finally
        {
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }
    }

    [SkippableFact]
    public void LstmAndGruTrain_UnderStrictLeases_ProduceFiniteMatchingGradients()
    {
        var gpu = RequireGpu();
        var cpu = new CpuEngine();
        var rng = new Random(1007);
        var prevEngine = AiDotNetEngine.Current;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        try
        {
            AiDotNetEngine.Current = gpu;
            bool hasLstm;
            bool hasGru;
            using (gpu.EnterGpuOp())
            {
                var backend = gpu.GetBackend();
                hasLstm = backend is IFusedLstmSequenceTraining;
                hasGru = backend is IFusedGruSequence;
            }
            Skip.If(!hasLstm && !hasGru, "Backend lacks fused LSTM and GRU training capabilities.");

            int b = 2, t = 4, inSize = 6, h = 8;
            if (hasLstm)
            {
                var x = RandomTensor(rng, new[] { b, t, inSize }, -0.4f, 0.4f);
                var wIh = RandomTensor(rng, new[] { 4 * h, inSize }, -0.2f, 0.2f);
                var wHh = RandomTensor(rng, new[] { 4 * h, h }, -0.2f, 0.2f);
                var bias = RandomTensor(rng, new[] { 4 * h }, -0.1f, 0.1f);
                var proj = RandomTensor(rng, new[] { b, t, h }, -0.5f, 0.5f);

                using var tape = new GradientTape<float>();
                var y = gpu.TryLstmSequenceTrain(x, wIh, wHh, bias);
                Assert.NotNull(y);
                AssertResident(y, "LstmSequenceTrain");
                var loss = gpu.ReduceMean(gpu.TensorMultiply(y, proj), new[] { 0, 1, 2 }, keepDims: false);
                var grads = tape.ComputeGradients(loss, new[] { x, wIh, wHh, bias });
                Assert.All(grads[x].ToArray(), v => Assert.True(MathCompat.IsFinite(v), "Non-finite LSTM dx."));
                Assert.All(grads[wIh].ToArray(), v => Assert.True(MathCompat.IsFinite(v), "Non-finite LSTM dwIh."));
                Assert.All(grads[wHh].ToArray(), v => Assert.True(MathCompat.IsFinite(v), "Non-finite LSTM dwHh."));
                Assert.All(grads[bias].ToArray(), v => Assert.True(MathCompat.IsFinite(v), "Non-finite LSTM dbias."));
            }

            if (hasGru)
            {
                var x = RandomTensor(rng, new[] { b, t, inSize }, -0.4f, 0.4f);
                var wIh = RandomTensor(rng, new[] { 3 * h, inSize }, -0.2f, 0.2f);
                var wHh = RandomTensor(rng, new[] { 3 * h, h }, -0.2f, 0.2f);
                var bIh = RandomTensor(rng, new[] { 3 * h }, -0.1f, 0.1f);
                var bHh = RandomTensor(rng, new[] { 3 * h }, -0.1f, 0.1f);
                var proj = RandomTensor(rng, new[] { b, t, h }, -0.5f, 0.5f);

                var sources = new[] { x, wIh, wHh, bIh, bHh };
                ICompiledTrainingPlan<float> plan;
                using (var scope = GraphMode.Enable())
                {
                    var y = gpu.GruSequenceForward(x, null, wIh, wHh, bIh, bHh, returnSequences: true, resetAfter: true);
                    _ = gpu.ReduceMean(gpu.TensorMultiply(y, proj), new[] { 0, 1, 2 }, keepDims: false);
                    plan = scope.CompileTraining(sources);
                }

                float gpuLoss;
                using (plan)
                {
                    plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0.0f);
                    gpuLoss = plan.Step().ToArray()[0];
                    // Before the plan goes: a GPU plan takes gradients nobody read with it.
                    foreach (var src in sources)
                    {
                        Assert.NotNull(src.Grad);
                        Assert.All(src.Grad.ToArray(), v => Assert.True(MathCompat.IsFinite(v), "Non-finite GRU grad."));
                    }
                }

                AiDotNetEngine.Current = cpu;
                var yCpu = cpu.GruSequenceForward(CloneTensor(x), null, CloneTensor(wIh), CloneTensor(wHh),
                    CloneTensor(bIh), CloneTensor(bHh), returnSequences: true, resetAfter: true);
                float cpuLoss = cpu.ReduceMean(cpu.TensorMultiply(yCpu, proj), new[] { 0, 1, 2 }, keepDims: false).ToArray()[0];
                Assert.True(MathF.Abs(gpuLoss - cpuLoss) <= 1e-4f, $"Compiled GRU loss mismatch: gpu={gpuLoss}, cpu={cpuLoss}.");
            }
        }
        finally
        {
            AiDotNetEngine.Current = prevEngine;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }
    }
}
