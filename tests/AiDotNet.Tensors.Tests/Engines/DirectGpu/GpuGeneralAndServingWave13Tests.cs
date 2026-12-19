using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.Tests.TestHelpers;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("DirectGpuSerial")]
public sealed class GpuGeneralAndServingWave13Tests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    private readonly ITestOutputHelper _output;

    public GpuGeneralAndServingWave13Tests(DirectGpuTensorEngineTestFixture fixture, ITestOutputHelper output)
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
    public void FusedAttention_InferenceAndTraining_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            var backend = gpu.GetBackend();
            Skip.If(backend is not IFusedAttentionBackend fused || !fused.SupportsFusedAttention(32),
                "Backend lacks IFusedAttentionBackend for headDim=32.");
        }

        var cpu = new CpuEngine();
        var rng = new Random(1301);
        const int batch = 2, heads = 2, seq = 16, headDim = 32;
        var q = RandomTensor(rng, new[] { batch, heads, seq, headDim }, -0.5f, 0.5f);
        var k = RandomTensor(rng, new[] { batch, heads, seq, headDim }, -0.5f, 0.5f);
        var v = RandomTensor(rng, new[] { batch, heads, seq, headDim }, -0.5f, 0.5f);

        var qi = RandomTensor(rng, new[] { batch, seq, heads * headDim }, -0.5f, 0.5f);
        var ki = RandomTensor(rng, new[] { batch, seq, heads * headDim }, -0.5f, 0.5f);
        var vi = RandomTensor(rng, new[] { batch, seq, heads * headDim }, -0.5f, 0.5f);

        // Warmup
        _ = gpu.ScaledDotProductAttention(q, k, v, isCausal: true);
        _ = gpu.MultiHeadAttentionCore(qi, ki, vi, heads, causal: false);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> sdpaOut, mhaOut;
        Tensor<float>? dq = null, dk = null, dv = null;
        long readbacks;
        IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            sdpaOut = gpu.ScaledDotProductAttention(q, k, v, isCausal: true);
            mhaOut = gpu.MultiHeadAttentionCore(qi, ki, vi, heads, causal: false);

            var prevEngine = AiDotNetEngine.Current;
            AiDotNetEngine.Current = gpu;
            try
            {
                using var tape = new GradientTape<float>();
                var attn = gpu.ScaledDotProductAttention(q, k, v, isCausal: true);
                var loss = gpu.ReduceSum(attn, new[] { 0, 1, 2, 3 }, keepDims: false);
                var grads = tape.ComputeGradients(loss, new[] { q, k, v });
                grads.TryGetValue(q, out dq);
                grads.TryGetValue(k, out dk);
                grads.TryGetValue(v, out dv);
            }
            finally
            {
                AiDotNetEngine.Current = prevEngine;
            }
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"FusedAttention fwd+mha+bwd: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);
        AssertResident(sdpaOut, "sdpaOut");
        AssertResident(mhaOut, "mhaOut");
        Assert.NotNull(dq);
        Assert.NotNull(dk);
        Assert.NotNull(dv);

        AssertClose(cpu.ScaledDotProductAttention(q, k, v, isCausal: true), sdpaOut, 1e-3f, "SDPA");
        AssertClose(cpu.MultiHeadAttentionCore(qi, ki, vi, heads, causal: false), mhaOut, 1e-3f, "MHA");
    }

    [SkippableFact]
    public void RmsNormResident_IntoOpsAndBackwardDirect_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        var cpu = new CpuEngine();
        var rng = new Random(1302);
        const int rows = 8, cols = 16;
        const float eps = 1e-5f;

        var x = RandomTensor(rng, new[] { rows, cols }, -1.5f, 1.5f);
        var gamma = RandomTensor(rng, new[] { cols }, 0.5f, 1.5f);
        var beta = RandomTensor(rng, new[] { cols }, -0.5f, 0.5f);
        var gradOut = RandomTensor(rng, new[] { rows, cols }, -1f, 1f);
        var softmaxOut = cpu.Softmax(x, axis: -1);

        var rmsOut = new Tensor<float>(new[] { rows, cols });
        var rmsOutNoCap = new Tensor<float>(new[] { rows, cols });
        var capturedRms = new Tensor<float>(new[] { rows });
        var lnOut = new Tensor<float>(new[] { rows, cols });
        var smGrad = new Tensor<float>(new[] { rows, cols });
        var negOut = new Tensor<float>(new[] { rows, cols });

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        bool okRms, okRmsNoCap, okLn, okSm, okSmAcc, okNeg, okNegAcc;
        long readbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            okRms = gpu.TryExecuteRmsNormInto(rmsOut, x, gamma, eps, capturedRms);
            okRmsNoCap = gpu.TryExecuteRmsNormInto(rmsOutNoCap, x, gamma, eps);
            okLn = gpu.TryExecuteLayerNormInto(lnOut, x, gamma, beta, eps);
            okSm = gpu.TryExecuteSoftmaxBackwardInto(smGrad, gradOut, softmaxOut, -1, accumulate: false);
            okSmAcc = gpu.TryExecuteSoftmaxBackwardInto(smGrad, gradOut, softmaxOut, -1, accumulate: true);
            okNeg = gpu.TryExecuteNegateInto(negOut, x, accumulate: false);
            okNegAcc = gpu.TryExecuteNegateInto(negOut, x, accumulate: true);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"RmsNormResident 7-op batch: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.True(okRms);
        Assert.True(okRmsNoCap);
        Assert.True(okLn);
        Assert.True(okSm);
        Assert.True(okSmAcc);
        Assert.True(okNeg);
        Assert.True(okNegAcc);
        AssertResident(rmsOut, "rmsOut");
        AssertResident(capturedRms, "capturedRms");
        AssertResident(lnOut, "lnOut");
        AssertResident(smGrad, "smGrad");
        AssertResident(negOut, "negOut");

        var expectedRms = cpu.RMSNorm(x, gamma, eps, out _);
        var expectedLn = cpu.LayerNorm(x, gamma, beta, eps, out _, out _);
        var expectedSm = cpu.TensorMultiplyScalar(cpu.SoftmaxBackward(gradOut, softmaxOut, -1), 2f);
        var expectedNeg = cpu.TensorMultiplyScalar(x, -2f);

        AssertClose(expectedRms, rmsOut, 1e-4f, "RmsNormInto");
        AssertClose(expectedRms, rmsOutNoCap, 1e-4f, "RmsNormInto(noCap)");
        AssertClose(expectedLn, lnOut, 1e-4f, "LayerNormInto");
        AssertClose(expectedSm, smGrad, 1e-4f, "SoftmaxBackwardInto(acc)");
        AssertClose(expectedNeg, negOut, 1e-5f, "NegateInto(acc)");
    }

    [SkippableFact]
    public void FusedPatterns_RowAndLossOps_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            var backend = gpu.GetBackend();
            Skip.If(backend is not IFusedRowKernelBackend, "Backend lacks IFusedRowKernelBackend.");
        }

        var cpu = new CpuEngine();
        var rng = new Random(1303);
        const int rows = 8, cols = 16;
        const float eps = 1e-5f;

        var x = RandomTensor(rng, new[] { rows, cols }, -1f, 1f);
        var res = RandomTensor(rng, new[] { rows, cols }, -1f, 1f);
        var gamma = RandomTensor(rng, new[] { cols }, 0.5f, 1.5f);
        var beta = RandomTensor(rng, new[] { cols }, -0.5f, 0.5f);
        var bias = RandomTensor(rng, new[] { cols }, -0.5f, 0.5f);

        var outRms = gpu.TensorMultiplyScalar(x, 0f);
        var rmsBuf = new Tensor<float>(new[] { rows });
        var outLn = gpu.TensorMultiplyScalar(x, 0f);
        var meanBuf = new Tensor<float>(new[] { rows });
        var invStdBuf = new Tensor<float>(new[] { rows });
        var outBiasAct = gpu.TensorMultiplyScalar(x, 0f);

        var cos = RandomTensor(rng, new[] { rows, cols / 2 }, -1f, 1f);
        var sin = RandomTensor(rng, new[] { rows, cols / 2 }, -1f, 1f);
        var outRope = gpu.TensorMultiplyScalar(new Tensor<float>(new[] { 1, rows, cols }), 0f);

        // Warmup
        _ = gpu.TryExecuteFusedRmsNormResidualInto(x, res, gamma, outRms, rmsBuf, rows, cols, eps);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        bool okRms, okLn, okBias, okRope;
        long readbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            okRms = gpu.TryExecuteFusedRmsNormResidualInto(x, res, gamma, outRms, rmsBuf, rows, cols, eps);
            okLn = gpu.TryExecuteFusedLayerNormResidualInto(x, res, gamma, beta, outLn, meanBuf, invStdBuf, rows, cols, eps);
            okBias = gpu.TryExecuteFusedBiasActivationRowInto(x, bias, outBiasAct, rows, cols, CompiledFusedKernels.RowActivationKind.ReLU);
            okRope = gpu.TryExecuteFusedRotarySplitHalfInto(x, cos, sin, outRope, 1, rows, cols, cols / 2, inverseAdjoint: false);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"FusedPatterns 4-op batch: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);

        var sum = cpu.TensorAdd(x, res);
        if (okRms)
        {
            AssertResident(outRms, "outRms");
            AssertClose(cpu.RMSNorm(sum, gamma, eps, out _), outRms, 1e-4f, "FusedRmsNormResidual");
        }
        if (okLn)
        {
            AssertResident(outLn, "outLn");
            AssertClose(cpu.LayerNorm(sum, gamma, beta, eps, out _, out _), outLn, 1e-4f, "FusedLayerNormResidual");
        }
        if (okBias)
        {
            AssertResident(outBiasAct, "outBiasAct");
            var expected = cpu.ReLU(cpu.TensorBroadcastAdd(x, bias));
            AssertClose(expected, outBiasAct, 1e-5f, "FusedBiasActivationRow");
        }
        if (okRope)
        {
            AssertResident(outRope, "outRope");
        }
    }

    [SkippableFact]
    public void Moe_ForwardAndBackward_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            var backend = gpu.GetBackend();
            Skip.If(backend is not IMoeKernelBackend moe || !moe.MoeKernelsReady, "Backend lacks ready IMoeKernelBackend.");
        }

        var cpu = new CpuEngine();
        var rng = new Random(1304);
        const int n = 8, d = 16, g = 4, f = 24, topK = 2, sequences = 2;

        var x = RandomTensor(rng, new[] { n, d }, -0.5f, 0.5f);
        var scores = RandomTensor(rng, new[] { n, g }, -1f, 1f);
        var bias = RandomTensor(rng, new[] { g }, -0.2f, 0.2f);
        var w1 = RandomTensor(rng, new[] { g, d, f }, -0.3f, 0.3f);
        var w3 = RandomTensor(rng, new[] { g, d, f }, -0.3f, 0.3f);
        var w2 = RandomTensor(rng, new[] { g, f, d }, -0.3f, 0.3f);
        var dy = RandomTensor(rng, new[] { n, d }, -0.5f, 0.5f);

        // Warmup
        _ = gpu.MoeSwiGluForward(x, scores, bias, w1, w3, w2, topK, sequences, keepSaved: false, out _, out _);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> yInf, loadsInf, yTrain, loadsTrain;
        MoeSaved? saved;
        (Tensor<float> Dx, Tensor<float> Ds, Tensor<float> Dw1, Tensor<float> Dw3, Tensor<float> Dw2) grads;
        long readbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            yInf = gpu.MoeSwiGluForward(x, scores, bias, w1, w3, w2, topK, sequences, keepSaved: false, out loadsInf, out _);
            yTrain = gpu.MoeSwiGluForward(x, scores, bias, w1, w3, w2, topK, sequences, keepSaved: true, out loadsTrain, out saved);
            if (saved is null) throw new InvalidOperationException("Expected non-null MoeSaved.");
            grads = gpu.MoeSwiGluGradients(dy, x, w1, w3, w2, saved);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"MoE fwd(inf)+fwd(train)+bwd: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        AssertResident(yInf, "yInf");
        AssertResident(loadsInf, "loadsInf");
        AssertResident(yTrain, "yTrain");
        AssertResident(loadsTrain, "loadsTrain");
        AssertResident(grads.Dx, "dx");
        AssertResident(grads.Dw1, "dw1");

        var expectedY = cpu.MoeSwiGluForward(x, scores, bias, w1, w3, w2, topK, sequences, keepSaved: true, out var expectedLoads, out var expectedSaved);
        Assert.NotNull(expectedSaved);
        AssertClose(expectedY, yInf, 1e-3f, "MoeForward(inf)");
        AssertClose(expectedY, yTrain, 1e-3f, "MoeForward(train)");
        AssertClose(expectedLoads, loadsInf, 1e-5f, "MoeLoads");
        if (expectedSaved is not null)
        {
            var expectedGrads = cpu.MoeSwiGluGradients(dy, x, w1, w3, w2, expectedSaved);
            AssertClose(expectedGrads.Dx, grads.Dx, 1e-3f, "MoeDx");
            AssertClose(expectedGrads.Ds, grads.Ds, 1e-3f, "MoeDs");
            AssertClose(expectedGrads.Dw1, grads.Dw1, 1e-3f, "MoeDw1");
            AssertClose(expectedGrads.Dw3, grads.Dw3, 1e-3f, "MoeDw3");
            AssertClose(expectedGrads.Dw2, grads.Dw2, 1e-3f, "MoeDw2");
        }
    }

    [SkippableFact]
    public void RfftMagnitude_ForwardAndBackward_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            var backend = gpu.GetBackend();
            Skip.If(backend is not IRfftMagnitudeKernels, "Backend lacks IRfftMagnitudeKernels.");
        }

        var cpu = new CpuEngine();
        var rng = new Random(1305);
        const int rows = 4, n = 32;
        const double eps = 1e-6;
        var x = RandomTensor(rng, new[] { rows, n }, -1f, 1f);
        var gradOut = RandomTensor(rng, new[] { rows, n / 2 + 1 }, -0.5f, 0.5f);
        var gradIn = new Tensor<float>(new[] { rows, n });

        // Warmup
        _ = gpu.TensorRfftMagnitude(x, eps);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> mag;
        long readbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            mag = gpu.TensorRfftMagnitude(x, eps);
            gpu.TensorRfftMagnitudeBackwardInto(gradOut, x, gradIn, eps, accumulate: false);
            gpu.TensorRfftMagnitudeBackwardInto(gradOut, x, gradIn, eps, accumulate: true);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"RfftMagnitude fwd+bwd(acc): {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        AssertResident(mag, "mag");
        AssertResident(gradIn, "gradIn");

        var expectedMag = cpu.TensorRfftMagnitude(x, eps);
        var expectedGrad = new Tensor<float>(new[] { rows, n });
        cpu.TensorRfftMagnitudeBackwardInto(gradOut, x, expectedGrad, eps, accumulate: false);
        cpu.TensorRfftMagnitudeBackwardInto(gradOut, x, expectedGrad, eps, accumulate: true);
        AssertClose(expectedMag, mag, 1e-4f, "RfftMagnitude");
        AssertClose(expectedGrad, gradIn, 1e-4f, "RfftMagnitudeBackward(acc)");
    }

    [SkippableFact]
    public void WeightNorm_ForwardAndBackward_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            var backend = gpu.GetBackend();
            Skip.If(backend is not IGpuBatchExecution, "Backend lacks IGpuBatchExecution.");
        }

        var cpu = new CpuEngine();
        var rng = new Random(1306);
        const int rows = 8, cols = 16;
        const double eps = 1e-12;
        var direction = RandomTensor(rng, new[] { rows, cols }, -1.5f, 1.5f);
        var gain = RandomTensor(rng, new[] { rows }, 0.2f, 2.0f);
        var gradOut = RandomTensor(rng, new[] { rows, cols }, -1f, 1f);
        var gradDir = new Tensor<float>(new[] { rows, cols });
        var gradGain = new Tensor<float>(new[] { rows });

        // Warmup
        _ = gpu.TensorWeightNorm(direction, gain, eps);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> wn;
        long readbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            wn = gpu.TensorWeightNorm(direction, gain, eps);
            gpu.TensorWeightNormBackwardInto(gradOut, direction, gain, gradDir, gradGain, eps,
                accumulateDirection: false, accumulateGain: false);
            gpu.TensorWeightNormBackwardInto(gradOut, direction, gain, gradDir, gradGain, eps,
                accumulateDirection: true, accumulateGain: true);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"WeightNorm fwd+bwd(acc): {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        AssertResident(wn, "wn");
        AssertResident(gradDir, "gradDir");
        AssertResident(gradGain, "gradGain");

        var expectedWn = cpu.TensorWeightNorm(direction, gain, eps);
        var expectedGd = new Tensor<float>(new[] { rows, cols });
        var expectedGg = new Tensor<float>(new[] { rows });
        cpu.TensorWeightNormBackwardInto(gradOut, direction, gain, expectedGd, expectedGg, eps, false, false);
        cpu.TensorWeightNormBackwardInto(gradOut, direction, gain, expectedGd, expectedGg, eps, true, true);
        AssertClose(expectedWn, wn, 1e-4f, "WeightNorm");
        AssertClose(expectedGd, gradDir, 1e-4f, "WeightNormGradDir(acc)");
        AssertClose(expectedGg, gradGain, 1e-4f, "WeightNormGradGain(acc)");
    }
}
