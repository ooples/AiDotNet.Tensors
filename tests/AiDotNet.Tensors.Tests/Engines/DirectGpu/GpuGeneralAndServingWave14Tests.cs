using System;
using System.Collections.Generic;
using System.Diagnostics;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("DirectGpuSerial")]
public sealed class GpuGeneralAndServingWave14Tests : IClassFixture<DirectGpuTensorEngineTestFixture>
{
    private readonly DirectGpuTensorEngineTestFixture _fixture;
    private readonly ITestOutputHelper _output;

    public GpuGeneralAndServingWave14Tests(DirectGpuTensorEngineTestFixture fixture, ITestOutputHelper output)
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
    public void FusedAdvancedKernels_LoRA_DDIM_Sparse_Dense_StayResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            Skip.If(gpu.GetBackend() is not IFusedAdvancedKernels, "Backend lacks IFusedAdvancedKernels.");
        }

        var rng = new Random(1401);
        const int batch = 4, inFeat = 16, rank = 4, outFeat = 12;

        var input = RandomTensor(rng, new[] { batch, inFeat }, -0.5f, 0.5f);
        var baseOut = RandomTensor(rng, new[] { batch, outFeat }, -0.5f, 0.5f);
        var loraA = RandomTensor(rng, new[] { inFeat, rank }, -0.3f, 0.3f);
        var loraB = RandomTensor(rng, new[] { rank, outFeat }, -0.3f, 0.3f);
        var loraOut = new Tensor<float>(new[] { batch, outFeat });
        var loraOutRef = new Tensor<float>(new[] { batch, outFeat });

        var xT = RandomTensor(rng, new[] { 2, 4, 8 }, -1f, 1f);
        var eps = RandomTensor(rng, new[] { 2, 4, 8 }, -0.5f, 0.5f);
        var ddimOut = new Tensor<float>(new[] { 2, 4, 8 });
        var ddimOutRef = new Tensor<float>(new[] { 2, 4, 8 });

        // Simple deterministic CSR weight [outFeat, inFeat] with 2 non-zeros per row.
        var rowOffsets = new int[outFeat + 1];
        var colIndices = new int[outFeat * 2];
        var sparseVals = new Tensor<float>(new[] { outFeat * 2 });
        var svArr = sparseVals.GetDataArray();
        for (int r = 0; r < outFeat; r++)
        {
            rowOffsets[r] = r * 2;
            colIndices[r * 2] = r % inFeat;
            colIndices[r * 2 + 1] = (r + 5) % inFeat;
            svArr[r * 2] = (float)(rng.NextDouble() * 0.6 - 0.3);
            svArr[r * 2 + 1] = (float)(rng.NextDouble() * 0.6 - 0.3);
        }
        rowOffsets[outFeat] = outFeat * 2;
        var bias = RandomTensor(rng, new[] { outFeat }, -0.2f, 0.2f);
        var sparseOut = new Tensor<float>(new[] { batch, outFeat });
        var sparseOutRef = new Tensor<float>(new[] { batch, outFeat });

        var denseW = RandomTensor(rng, new[] { inFeat, outFeat }, -0.3f, 0.3f);
        var denseOut = new Tensor<float>(new[] { batch, outFeat });
        var denseOutRef = new Tensor<float>(new[] { batch, outFeat });

        // CPU references before GPU residency/version mutation.
        CpuFusedOperations.FusedLoRAForward(input, baseOut, loraA, loraB, 0.5f, loraOutRef);
        CpuFusedOperations.FusedDDIMStep(xT, eps, 0.6f, 0.8f, ddimOutRef);
        CpuFusedOperations.FusedSparseLinear(input, rowOffsets, colIndices, sparseVals, bias, FusedActivationType.ReLU, sparseOutRef);
        CpuFusedOperations.FusedGemmBiasActivationUnchecked(
            input.ToArray(), denseW.ToArray(), bias.ToArray(), denseOutRef.GetDataArray(),
            batch, outFeat, inFeat, FusedActivationType.ReLU, allowCachedB: false);

        // Warmup
        gpu.FusedLoRAForwardInto(loraOut, input, baseOut, loraA, loraB, 0.5f);
        gpu.FusedDDIMStepInto(ddimOut, xT, eps, 0.6f, 0.8f);
        gpu.FusedSparseLinearInto(sparseOut, input, rowOffsets, colIndices, sparseVals, bias, FusedActivationType.ReLU);
        gpu.FusedDenseLinearInto(denseOut, input, denseW, bias, FusedActivationType.ReLU);

        long vLora = loraOut.Version;
        long vDdim = ddimOut.Version;

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        long readbacks;
        IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            gpu.FusedLoRAForwardInto(loraOut, input, baseOut, loraA, loraB, 0.5f);
            gpu.FusedDDIMStepInto(ddimOut, xT, eps, 0.6f, 0.8f);
            gpu.FusedSparseLinearInto(sparseOut, input, rowOffsets, colIndices, sparseVals, bias, FusedActivationType.ReLU);
            gpu.FusedDenseLinearInto(denseOut, input, denseW, bias, FusedActivationType.ReLU);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"FusedAdvancedKernels: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);
        Assert.True(loraOut.Version > vLora, "FusedLoRAForwardInto did not increment output version.");
        Assert.True(ddimOut.Version > vDdim, "FusedDDIMStepInto did not increment output version.");
        AssertResident(loraOut, "loraOut");
        AssertResident(ddimOut, "ddimOut");
        AssertResident(sparseOut, "sparseOut");
        AssertResident(denseOut, "denseOut");

        AssertClose(loraOutRef, loraOut, 1e-4f, "FusedLoRAForwardInto");
        AssertClose(ddimOutRef, ddimOut, 1e-4f, "FusedDDIMStepInto");
        AssertClose(sparseOutRef, sparseOut, 1e-4f, "FusedSparseLinearInto");
        AssertClose(denseOutRef, denseOut, 1e-4f, "FusedDenseLinearInto");
    }

    [SkippableFact]
    public void GraphAttentionCsr_ForwardAndBackward_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            Skip.If(gpu.GetBackend() is not IGraphAttentionBackend, "Backend lacks IGraphAttentionBackend.");
        }

        var cpu = new CpuEngine();
        var rng = new Random(1402);
        const int nodes = 6, heads = 2, features = 4;
        var graph = new CsrGraph(
            nodes,
            new[] { 0, 2, 4, 6, 8, 10, 12 },
            new[] { 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 0 });
        var wh = RandomTensor(rng, new[] { nodes, heads, features }, -0.5f, 0.5f);
        var attn = RandomTensor(rng, new[] { heads, features * 2 }, -0.4f, 0.4f);
        var gradOut = RandomTensor(rng, new[] { nodes, heads, features }, -0.5f, 0.5f);

        // Warmup
        _ = gpu.GraphAttentionCsrForward(wh, attn, graph, 0.2, 0.0, 0u);
        _ = gpu.GraphAttentionCsrBackward(gradOut, wh, attn, graph, 0.2, 0.0, 0u);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> fwd, gWh, gAttn;
        long readbacks;
        IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            fwd = gpu.GraphAttentionCsrForward(wh, attn, graph, 0.2, 0.0, 0u);
            (gWh, gAttn) = gpu.GraphAttentionCsrBackward(gradOut, wh, attn, graph, 0.2, 0.0, 0u);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"GraphAttentionCsr fwd+bwd: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);
        AssertResident(fwd, "fwd");
        AssertResident(gWh, "gWh");
        AssertResident(gAttn, "gAttn");

        AssertClose(cpu.GraphAttentionCsrForward(wh, attn, graph, 0.2, 0.0, 0u), fwd, 1e-3f, "GAT fwd");
        var (refGWh, refGAttn) = cpu.GraphAttentionCsrBackward(gradOut, wh, attn, graph, 0.2, 0.0, 0u);
        AssertClose(refGWh, gWh, 1e-3f, "GAT gWh");
        AssertClose(refGAttn, gAttn, 1e-3f, "GAT gAttn");
    }

    [SkippableFact]
    public void GroupedConv2D_ForwardAndBackwardWithAccumulate_StaysResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            Skip.If(gpu.GetBackend() is not IGroupedConv2DBackend, "Backend lacks IGroupedConv2DBackend.");
        }

        var cpu = new CpuEngine();
        var rng = new Random(1403);
        var g = new GroupedConv2DGeometry(
            batch: 2, inChannels: 4, inHeight: 6, inWidth: 6, outChannels: 6,
            kernelH: 3, kernelW: 3, strideH: 1, strideW: 1, padH: 1, padW: 1, dilationH: 1, dilationW: 1, groups: 2);

        var input = RandomTensor(rng, g.InputShape, -0.5f, 0.5f);
        var kernel = RandomTensor(rng, g.KernelShape, -0.5f, 0.5f);
        var gradOut = RandomTensor(rng, g.OutputShape, -0.5f, 0.5f);
        var initDx = RandomTensor(rng, g.InputShape, -0.2f, 0.2f);
        var initDw = RandomTensor(rng, g.KernelShape, -0.2f, 0.2f);

        var gpuDx = new Tensor<float>(g.InputShape);
        Array.Copy(initDx.GetDataArray(), gpuDx.GetDataArray(), initDx.Length);
        var gpuDw = new Tensor<float>(g.KernelShape);
        Array.Copy(initDw.GetDataArray(), gpuDw.GetDataArray(), initDw.Length);

        var cpuOut = new Tensor<float>(g.OutputShape);
        cpu.GroupedConv2DInto(cpuOut, input, kernel, in g);
        var cpuDx = new Tensor<float>(g.InputShape);
        Array.Copy(initDx.GetDataArray(), cpuDx.GetDataArray(), initDx.Length);
        var cpuDw = new Tensor<float>(g.KernelShape);
        Array.Copy(initDw.GetDataArray(), cpuDw.GetDataArray(), initDw.Length);
        cpu.GroupedConv2DBackwardInto(gradOut, input, kernel, cpuDx, cpuDw, in g, true, true);

        // Warmup
        _ = gpu.GroupedConv2DOutput(input, kernel, in g);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float> gpuOut;
        long readbacks;
        IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            gpuOut = gpu.GroupedConv2DOutput(input, kernel, in g);
            gpu.GroupedConv2DBackwardInto(gradOut, input, kernel, gpuDx, gpuDw, in g, true, true);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"GroupedConv2D fwd+bwd(acc): {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);
        AssertResident(gpuOut, "gpuOut");
        AssertResident(gpuDx, "gpuDx");
        AssertResident(gpuDw, "gpuDw");

        AssertClose(cpuOut, gpuOut, 1e-3f, "GroupedConv2D fwd");
        AssertClose(cpuDx, gpuDx, 1e-3f, "GroupedConv2D dx");
        AssertClose(cpuDw, gpuDw, 1e-3f, "GroupedConv2D dw");
    }

    [SkippableFact]
    public void ChannelEpilogue_ForwardAndBackward_StaysResident_ZeroReadbacks_MatchesReference()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            Skip.If(gpu.GetBackend() is not IChannelEpilogueBackend, "Backend lacks IChannelEpilogueBackend.");
        }

        var rng = new Random(1404);
        const int n = 2, c = 4, h = 4, w = 4;
        const float slope = 0.2f;
        var z = RandomTensor(rng, new[] { n, c, h, w }, -1f, 1f);
        var bias = RandomTensor(rng, new[] { c }, -0.3f, 0.3f);
        var scale = RandomTensor(rng, new[] { c }, 0.5f, 1.5f);
        var shift = RandomTensor(rng, new[] { c }, -0.2f, 0.2f);
        var dy = RandomTensor(rng, new[] { n, c, h, w }, -1f, 1f);

        // Warmup
        var warmY = gpu.TryChannelEpilogue(z, bias, scale, shift, ChannelEpilogueActivation.LeakyRelu, slope);
        Skip.If(warmY is null, "Backend declined TryChannelEpilogue for this shape.");

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;

        Tensor<float>? y, dz;
        long readbacks;
        IReadOnlyList<string> fallbacks;
        var sw = Stopwatch.StartNew();
        try
        {
            GpuLaunchProbe.Reset();
            y = gpu.TryChannelEpilogue(z, bias, scale, shift, ChannelEpilogueActivation.LeakyRelu, slope);
            dz = y is null ? null : gpu.TryChannelEpilogueBackward(dy, y, scale, ChannelEpilogueActivation.LeakyRelu, slope);
            sw.Stop();
            readbacks = GpuLaunchProbe.ReadbackBytes;
            fallbacks = GpuLaunchProbe.Fallbacks;
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
        }

        _output.WriteLine($"ChannelEpilogue fwd+bwd: {sw.Elapsed.TotalMilliseconds:F3} ms, readbacks={readbacks} B");
        Assert.Equal(0L, readbacks);
        Assert.Empty(fallbacks);
        Assert.NotNull(y);
        Assert.NotNull(dz);
        if (y is null || dz is null) return;
        AssertResident(y, "y");
        AssertResident(dz, "dz");

        var expectedY = new Tensor<float>(new[] { n, c, h, w });
        var expectedDz = new Tensor<float>(new[] { n, c, h, w });
        int spatial = h * w;
        var zArr = z.GetDataArray();
        var bArr = bias.GetDataArray();
        var sArr = scale.GetDataArray();
        var shArr = shift.GetDataArray();
        var dyArr = dy.GetDataArray();
        var eyArr = expectedY.GetDataArray();
        var edzArr = expectedDz.GetDataArray();
        for (int i = 0; i < zArr.Length; i++)
        {
            int ch = (i / spatial) % c;
            float v = (zArr[i] + bArr[ch]) * sArr[ch] + shArr[ch];
            float act = v >= 0f ? v : v * slope;
            eyArr[i] = act;
            edzArr[i] = (act >= 0f ? 1f : slope) * dyArr[i] * sArr[ch];
        }
        AssertClose(expectedY, y, 1e-4f, "ChannelEpilogue fwd");
        AssertClose(expectedDz, dz, 1e-4f, "ChannelEpilogue bwd");
    }

    [SkippableFact]
    public void PreActivatedConv_And_ConvBiasResidual_StayResident_ZeroReadbacks_MatchesCpu()
    {
        var gpu = RequireGpu();
        bool hasPre, hasCbr;
        using (gpu.EnterGpuOp())
        {
            var backend = gpu.GetBackend();
            hasPre = backend is IConvPreActivationBackend;
            hasCbr = backend is IConvBiasResidualBackend;
        }
        Skip.If(!hasPre && !hasCbr, "Backend lacks both IConvPreActivationBackend and IConvBiasResidualBackend.");

        var cpu = new CpuEngine();
        var rng = new Random(1405);
        const int n = 1, ic = 4, oc = 4, h = 6, w = 6;
        var input = RandomTensor(rng, new[] { n, ic, h, w }, -0.5f, 0.5f);
        var kernel = RandomTensor(rng, new[] { oc, ic, 3, 3 }, -0.3f, 0.3f);
        var bias = RandomTensor(rng, new[] { oc }, -0.2f, 0.2f);
        var gamma = RandomTensor(rng, new[] { ic }, 0.5f, 1.5f);
        var beta = RandomTensor(rng, new[] { ic }, -0.2f, 0.2f);
        var mean = RandomTensor(rng, new[] { ic }, -0.2f, 0.2f);
        var variance = RandomTensor(rng, new[] { ic }, 0.5f, 1.5f);
        var residual = RandomTensor(rng, new[] { n, oc, h, w }, -0.5f, 0.5f);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        bool prevStrict = DirectGpuEngineOptions.StrictGpuLeases;
        bool prevCbr = DirectGpuEngineOptions.InferenceConvBiasResidualFusion;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        DirectGpuEngineOptions.StrictGpuLeases = true;
        DirectGpuEngineOptions.InferenceConvBiasResidualFusion = true;

        try
        {
            if (hasPre)
            {
                _ = gpu.BatchNormActivationConv2D(input, gamma, beta, mean, variance, 1e-5, kernel, bias,
                    1, 1, 1, 1, 1, 1, FusedActivationType.None);
                GpuLaunchProbe.Reset();
                var preOut = gpu.BatchNormActivationConv2D(input, gamma, beta, mean, variance, 1e-5, kernel, bias,
                    1, 1, 1, 1, 1, 1, FusedActivationType.None);
                Assert.Equal(0L, GpuLaunchProbe.ReadbackBytes);
                Assert.Empty(GpuLaunchProbe.Fallbacks);
                AssertResident(preOut, "preOut");
                var preRef = cpu.BatchNormActivationConv2D(input, gamma, beta, mean, variance, 1e-5, kernel, bias,
                    1, 1, 1, 1, 1, 1, FusedActivationType.None);
                AssertClose(preRef, preOut, 1e-3f, "BatchNormActivationConv2D");
            }

            if (hasCbr)
            {
                bool ranWarm = gpu.TryConvBiasResidualInference(input, kernel, bias, residual,
                    1, 1, 1, 1, 1, 1, 0.1f, writeActivation: true, out _, out _);
                if (ranWarm)
                {
                    GpuLaunchProbe.Reset();
                    bool ran = gpu.TryConvBiasResidualInference(input, kernel, bias, residual,
                        1, 1, 1, 1, 1, 1, 0.1f, writeActivation: true, out var sum, out var act);
                    Assert.True(ran);
                    Assert.Equal(0L, GpuLaunchProbe.ReadbackBytes);
                    Assert.Empty(GpuLaunchProbe.Fallbacks);
                    Assert.NotNull(sum);
                    Assert.NotNull(act);
                    if (sum is null || act is null) return;
                    AssertResident(sum, "cbrSum");
                    AssertResident(act, "cbrAct");

                    var convRef = cpu.Conv2D(input, kernel, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 });
                    var refSum = new Tensor<float>(residual.Shape.ToArray());
                    var refAct = new Tensor<float>(residual.Shape.ToArray());
                    var cArr = convRef.ToArray();
                    var bArr = bias.ToArray();
                    var rArr = residual.ToArray();
                    var rsArr = refSum.GetDataArray();
                    var raArr = refAct.GetDataArray();
                    int spatial = h * w;
                    for (int i = 0; i < cArr.Length; i++)
                    {
                        float s = cArr[i] + bArr[(i / spatial) % oc] + rArr[i];
                        rsArr[i] = s;
                        raArr[i] = s >= 0f ? s : s * 0.1f;
                    }
                    AssertClose(refSum, sum, 1e-3f, "ConvBiasResidual sum");
                    AssertClose(refAct, act, 1e-3f, "ConvBiasResidual act");
                }
            }
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
            DirectGpuEngineOptions.StrictGpuLeases = prevStrict;
            DirectGpuEngineOptions.InferenceConvBiasResidualFusion = prevCbr;
        }
    }

    /// <summary>
    /// A GPU-resident operand written on the host through the indexer keeps its device buffer, but the write bumps its
    /// version and leaves those bytes stale: the eager LoRA and DDIM routes must re-upload it rather than read the old
    /// device values.
    /// </summary>
    [SkippableFact]
    public void FusedLoRA_And_DDIM_ResidentOperandMutatedOnHost_UseHostValues_MatchCpu()
    {
        var gpu = RequireGpu();
        using (gpu.EnterGpuOp())
        {
            Skip.If(gpu.GetBackend() is not IFusedAdvancedKernels, "Backend lacks IFusedAdvancedKernels.");
        }

        var rng = new Random(1402);
        const int batch = 4, inFeat = 16, rank = 4, outFeat = 12;
        var loraA = RandomTensor(rng, new[] { inFeat, rank }, -0.3f, 0.3f);
        var loraB = RandomTensor(rng, new[] { rank, outFeat }, -0.3f, 0.3f);

        // Every operand is produced on the device, so it carries a bound _gpuBuffer.
        Tensor<float> MakeResident(int[] shape)
        {
            var t = new Tensor<float>(shape);
            gpu.FusedDDIMStepInto(t, RandomTensor(rng, shape, -1f, 1f), RandomTensor(rng, shape, -0.5f, 0.5f), 0.6f, 0.8f);
            AssertResident(t, "operand");
            return t;
        }
        var input = MakeResident(new[] { batch, inFeat });
        var baseOut = MakeResident(new[] { batch, outFeat });
        var xT = MakeResident(new[] { 2, 4, 8 });
        var eps = MakeResident(new[] { 2, 4, 8 });
        var loraOut = new Tensor<float>(new[] { batch, outFeat });
        var ddimOut = new Tensor<float>(new[] { 2, 4, 8 });

        // A first pass reads the fresh device buffers.
        gpu.FusedLoRAForwardInto(loraOut, input, baseOut, loraA, loraB, 0.5f);
        gpu.FusedDDIMStepInto(ddimOut, xT, eps, 0.6f, 0.8f);

        input[1, 3] = 4.5f;
        baseOut[2, 5] = -3.25f;
        xT[1, 2, 6] = 5.5f;
        eps[0, 3, 1] = -4.75f;

        var loraRef = new Tensor<float>(new[] { batch, outFeat });
        var ddimRef = new Tensor<float>(new[] { 2, 4, 8 });
        CpuFusedOperations.FusedLoRAForward(input, baseOut, loraA, loraB, 0.5f, loraRef);
        CpuFusedOperations.FusedDDIMStep(xT, eps, 0.6f, 0.8f, ddimRef);

        bool prevThrow = DirectGpuTensorEngine.ThrowOnGpuKernelFallback;
        DirectGpuTensorEngine.ThrowOnGpuKernelFallback = true;
        try
        {
            gpu.FusedLoRAForwardInto(loraOut, input, baseOut, loraA, loraB, 0.5f);
            gpu.FusedDDIMStepInto(ddimOut, xT, eps, 0.6f, 0.8f);
        }
        finally
        {
            DirectGpuTensorEngine.ThrowOnGpuKernelFallback = prevThrow;
        }

        AssertClose(loraRef, loraOut, 1e-4f, "FusedLoRAForwardInto after host write");
        AssertClose(ddimRef, ddimOut, 1e-4f, "FusedDDIMStepInto after host write");
    }
}
