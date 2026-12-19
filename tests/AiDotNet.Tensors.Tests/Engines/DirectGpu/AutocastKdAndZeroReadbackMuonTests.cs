// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.Engines.Optimization.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("EngineCurrentGlobalState")]
public sealed class AutocastKdAndZeroReadbackMuonTests
{
    [Theory]
    [InlineData(PrecisionMode.BFloat16)]
    [InlineData(PrecisionMode.Float16)]
    [InlineData(PrecisionMode.Float32)]
    public void AutocastKd_EagerAndGraphMode_DispatchesFusedGpuKernels(PrecisionMode precision)
    {
        var mockState = new MockBackendState();
        var telemetry = new KnowledgeDistillationFusedKernelTests.MockKdTelemetry();
        var inner = MockDirectGpuBackend.Create(mockState);
        var backend = KnowledgeDistillationFusedKernelTests.MockKdGpuBackendProxy.Wrap(inner, telemetry);
        using var direct = new DirectGpuEngine(backend);
        using var gpu = new DirectGpuTensorEngine(direct);
        var cpu = new CpuEngine();

        var rng = new Random(2026);
        int rows = 4;
        int cols = 24;
        int k = 5;
        var sArr = RandomFloats(rng, rows * cols, -2f, 2f);
        var tArr = RandomFloats(rng, rows * cols, -2f, 2f);
        var targetIndices = new Tensor<int>(new[] { 1, -1, 7, 23 }, new[] { rows });

        var sharedGpu = new Tensor<float>((float[])sArr.Clone(), new[] { rows, cols });
        var teacherGpu = new Tensor<float>((float[])tArr.Clone(), new[] { rows, cols });

        Tensor<float> topPGpu;
        Tensor<int> topIGpu;
        Tensor<float> gpuTotalLoss;
        Tensor<float> gpuSharedGrad;

        var prevEngine = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = gpu;
            using (new AutocastScope(precision))
            {
            (topPGpu, topIGpu) = gpu.TensorTemperatureSoftmaxTopK(teacherGpu, 2.0, k);
            Assert.Equal(1, telemetry.TempSoftmaxTopKCalls);

            int downloadsBefore = telemetry.DownloadCalls;
            using (var tapeGpu = new GradientTape<float>())
            {
                var lFull = gpu.TensorDistillationKlCrossEntropy(sharedGpu, teacherGpu, null, targetIndices, 2.0, 0.3);
                var lSparse = gpu.TensorSparseTopKTailDistillationLoss(sharedGpu, topPGpu, topIGpu, null, targetIndices, 2.0, 0.3);
                gpuTotalLoss = gpu.TensorAdd(lFull, lSparse);
                gpuSharedGrad = tapeGpu.ComputeGradients(gpuTotalLoss, new[] { sharedGpu })[sharedGpu];
            }

            Assert.Equal(1, telemetry.FullFwdCalls);
            Assert.Equal(1, telemetry.FullBwdCalls);
            Assert.Equal(1, telemetry.SparseFwdCalls);
            Assert.Equal(1, telemetry.SparseBwdCalls);
            Assert.Equal(downloadsBefore, telemetry.DownloadCalls);
        }

        // Verify parity against CpuEngine.
        AiDotNetEngine.Current = cpu;
        var sharedCpu = new Tensor<float>((float[])sArr.Clone(), new[] { rows, cols });
        var teacherCpu = new Tensor<float>((float[])tArr.Clone(), new[] { rows, cols });
        var (topPCpu, topICpu) = cpu.TensorTemperatureSoftmaxTopK(teacherCpu, 2.0, k);
        float expectedLoss;
        float[] expectedGrad;
        using (var tapeCpu = new GradientTape<float>())
        {
            var lFull = cpu.TensorDistillationKlCrossEntropy(sharedCpu, teacherCpu, null, targetIndices, 2.0, 0.3);
            var lSparse = cpu.TensorSparseTopKTailDistillationLoss(sharedCpu, topPCpu, topICpu, null, targetIndices, 2.0, 0.3);
            var cpuTotalLoss = cpu.TensorAdd(lFull, lSparse);
            expectedLoss = cpuTotalLoss.ToArray()[0];
            expectedGrad = tapeCpu.ComputeGradients(cpuTotalLoss, new[] { sharedCpu })[sharedCpu].ToArray();
        }

        Assert.True(Math.Abs(expectedLoss - gpuTotalLoss.ToArray()[0]) <= 2e-5f);
        AssertClose(expectedGrad, gpuSharedGrad.ToArray(), 3e-5f);

        // GraphMode under AutocastScope must also keep fused KD nodes.
        AiDotNetEngine.Current = gpu;
        var paramLogits = new Tensor<float>((float[])sArr.Clone(), new[] { rows, cols });
        ICompiledTrainingPlan<float> plan;
        using (new AutocastScope(precision))
        {
            using (var scope = GraphMode.Enable())
            {
                var cFull = gpu.TensorDistillationKlCrossEntropy(paramLogits, teacherGpu, null, targetIndices, 2.0, 0.3);
                var cSparse = gpu.TensorSparseTopKTailDistillationLoss(paramLogits, topPGpu, topIGpu, null, targetIndices, 2.0, 0.3);
                _ = gpu.TensorAdd(cFull, cSparse);
                plan = scope.CompileTraining(new[] { paramLogits });
            }

            using (plan)
            {
                var graphLoss = plan.Step().ToArray()[0];
                Assert.Equal(2, telemetry.FullFwdCalls);
                Assert.Equal(2, telemetry.FullBwdCalls);
                Assert.Equal(2, telemetry.SparseFwdCalls);
                Assert.Equal(2, telemetry.SparseBwdCalls);
                Assert.True(Math.Abs(expectedLoss - graphLoss) <= 2e-5f);
                AssertClose(expectedGrad, plan.Gradients[0].ToArray(), 3e-5f);
            }
        }
        }
        finally
        {
            AiDotNetEngine.Current = prevEngine;
        }
    }

    [Theory]
    [InlineData(8, 4, 0.0, 1.0)]
    [InlineData(4, 8, 1.0, 0.0)]
    [InlineData(6, 6, 0.0, 1.0)]
    public void MuonOptimizer_DeviceRoute_MatchesCpu_WithZeroHostReadbacks(
        int rows, int cols, double adjust, double nesterov)
    {
        RunMuonParityAndZeroReadbackCheck(rows, cols, adjust, nesterov, zeroGradients: false);
    }

    [Fact]
    public void MuonOptimizer_DeviceRoute_ZeroGradient_MatchesCpu_WithZeroHostReadbacks()
    {
        RunMuonParityAndZeroReadbackCheck(4, 6, 0.0, 1.0, zeroGradients: true);
    }

    private static void RunMuonParityAndZeroReadbackCheck(
        int rows, int cols, double adjust, double nesterov, bool zeroGradients)
    {
        var shape = new[] { rows, cols };
        int n = rows * cols;
        var wInit = RandomFloats(new Random(42), n, -0.5f, 0.5f);
        var g1 = zeroGradients ? new float[n] : RandomFloats(new Random(101), n, -0.5f, 0.5f);
        var g2 = zeroGradients ? new float[n] : RandomFloats(new Random(202), n, -0.5f, 0.5f);
        var g3 = zeroGradients ? new float[n] : RandomFloats(new Random(303), n, -0.5f, 0.5f);

        var options = new Dictionary<string, double>
        {
            ["lr"] = 2e-2,
            ["weight_decay"] = 0.05,
            ["momentum"] = 0.9,
            ["nesterov"] = nesterov,
            ["adjust_lr_fn"] = adjust,
            ["ns_steps"] = 5.0
        };

        var prev = AiDotNetEngine.Current;
        try
        {
            AiDotNetEngine.Current = new CpuEngine();
            var wCpu = new Tensor<float>((float[])wInit.Clone(), shape);
            var optCpu = new MuonOptimizer();
            optCpu.AddParamGroup(options).AddParameter(wCpu);
            optCpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wCpu] = new Tensor<float>((float[])g1.Clone(), shape) });
            optCpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wCpu] = new Tensor<float>((float[])g2.Clone(), shape) });
            optCpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wCpu] = new Tensor<float>((float[])g3.Clone(), shape) });
            var expected = wCpu.ToArray();

            var mockState = new MockBackendState();
            var muonState = new MuonTelemetry();
            var inner = MockDirectGpuBackend.Create(mockState);
            var backend = MuonMockBackendProxy.Wrap(inner, muonState);
            using var direct = new DirectGpuEngine(backend);
            using var gpu = new DirectGpuTensorEngine(direct);
            AiDotNetEngine.Current = gpu;

            var zeros = new Tensor<float>(new float[n], shape);
            var wGpu = gpu.TensorAdd(new Tensor<float>((float[])wInit.Clone(), shape), zeros);
            var g1Gpu = gpu.TensorAdd(new Tensor<float>((float[])g1.Clone(), shape), zeros);
            var g2Gpu = gpu.TensorAdd(new Tensor<float>((float[])g2.Clone(), shape), zeros);
            var g3Gpu = gpu.TensorAdd(new Tensor<float>((float[])g3.Clone(), shape), zeros);
            Assert.True(wGpu.IsGpuResident);
            Assert.True(g1Gpu.IsGpuResident);

            int downloadsBefore = mockState.DownloadBufferCalls;
            var optGpu = new MuonOptimizer();
            optGpu.AddParamGroup(options).AddParameter(wGpu);
            optGpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wGpu] = g1Gpu });
            optGpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wGpu] = g2Gpu });
            optGpu.Step(new Dictionary<Tensor<float>, Tensor<float>> { [wGpu] = g3Gpu });

            Assert.Equal(downloadsBefore, mockState.DownloadBufferCalls);
            Assert.Equal(0, muonState.L2NormCalls);
            Assert.Equal(0, muonState.SumCalls);
            Assert.Equal(0, muonState.SynchronizeCalls);
            Assert.True(muonState.GemmCalls >= 3 * 5 * 3, $"Expected >= 45 device GEMMs, got {muonState.GemmCalls}.");

            var actual = wGpu.ToArray();
            AssertClose(expected, actual, 1e-4f);
        }
        finally
        {
            AiDotNetEngine.Current = prev;
        }
    }

    private static float[] RandomFloats(Random rng, int len, float lo, float hi)
    {
        var arr = new float[len];
        for (int i = 0; i < len; i++)
            arr[i] = lo + (hi - lo) * (float)rng.NextDouble();
        return arr;
    }

    private static void AssertClose(float[] expected, float[] actual, float tol)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            float diff = Math.Abs(expected[i] - actual[i]);
            Assert.True(diff <= tol, $"Index {i}: expected {expected[i]}, actual {actual[i]}, diff {diff:E3}");
        }
    }

    internal sealed class MuonTelemetry
    {
        public int L2NormCalls;
        public int SumCalls;
        public int SynchronizeCalls;
        public int GemmCalls;
    }

    public class MuonMockBackendProxy : DispatchProxy
    {
        private IDirectGpuBackend? _inner;
        private MuonTelemetry? _telemetry;

        internal static IDirectGpuBackend Wrap(IDirectGpuBackend inner, MuonTelemetry telemetry)
        {
            var proxy = Create<IDirectGpuBackend, MuonMockBackendProxy>();
            var impl = (MuonMockBackendProxy)(object)proxy;
            impl._inner = inner;
            impl._telemetry = telemetry;
            return proxy;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod is null) throw new ArgumentNullException(nameof(targetMethod));
            var inner = _inner ?? throw new InvalidOperationException("Mock proxy not initialized.");
            var telemetry = _telemetry ?? throw new InvalidOperationException("Mock telemetry not initialized.");
            var a = args ?? Array.Empty<object?>();

            switch (targetMethod.Name)
            {
                case "L2Norm":
                    telemetry.L2NormCalls++;
                    throw new InvalidOperationException("Muon GPU step must not call blocking L2Norm.");
                case "Sum":
                    telemetry.SumCalls++;
                    throw new InvalidOperationException("Muon GPU step must not call blocking Sum.");
                case "Synchronize":
                    telemetry.SynchronizeCalls++;
                    return null;
                case "Lerp":
                {
                    var x = (MockGpuBuffer)(a[0] ?? throw new ArgumentNullException(nameof(args)));
                    var y = (MockGpuBuffer)(a[1] ?? throw new ArgumentNullException(nameof(args)));
                    var o = (MockGpuBuffer)(a[2] ?? throw new ArgumentNullException(nameof(args)));
                    float t = (float)(a[3] ?? 0f);
                    int size = (int)(a[4] ?? 0);
                    for (int i = 0; i < size; i++) o.Data[i] = x.Data[i] + t * (y.Data[i] - x.Data[i]);
                    return null;
                }
                case "AddScaled":
                {
                    var x = (MockGpuBuffer)(a[0] ?? throw new ArgumentNullException(nameof(args)));
                    var y = (MockGpuBuffer)(a[1] ?? throw new ArgumentNullException(nameof(args)));
                    var o = (MockGpuBuffer)(a[2] ?? throw new ArgumentNullException(nameof(args)));
                    float sa = (float)(a[3] ?? 0f);
                    float sb = (float)(a[4] ?? 0f);
                    int size = (int)(a[5] ?? 0);
                    for (int i = 0; i < size; i++) o.Data[i] = sa * x.Data[i] + sb * y.Data[i];
                    return null;
                }
                case "Transpose":
                {
                    var x = (MockGpuBuffer)(a[0] ?? throw new ArgumentNullException(nameof(args)));
                    var o = (MockGpuBuffer)(a[1] ?? throw new ArgumentNullException(nameof(args)));
                    int rows = (int)(a[2] ?? 0);
                    int cols = (int)(a[3] ?? 0);
                    for (int r = 0; r < rows; r++)
                        for (int c = 0; c < cols; c++)
                            o.Data[c * rows + r] = x.Data[r * cols + c];
                    return null;
                }
                case "Gemm":
                {
                    telemetry.GemmCalls++;
                    var ma = (MockGpuBuffer)(a[0] ?? throw new ArgumentNullException(nameof(args)));
                    var mb = (MockGpuBuffer)(a[1] ?? throw new ArgumentNullException(nameof(args)));
                    var mc = (MockGpuBuffer)(a[2] ?? throw new ArgumentNullException(nameof(args)));
                    int m = (int)(a[3] ?? 0);
                    int n = (int)(a[4] ?? 0);
                    int k = (int)(a[5] ?? 0);
                    float alpha = (float)(a[6] ?? 1f);
                    float beta = (float)(a[7] ?? 0f);
                    for (int i = 0; i < m; i++)
                    {
                        for (int j = 0; j < n; j++)
                        {
                            float acc = 0f;
                            for (int p = 0; p < k; p++)
                                acc += ma.Data[i * k + p] * mb.Data[p * n + j];
                            mc.Data[i * n + j] = alpha * acc + (beta == 0f ? 0f : beta * mc.Data[i * n + j]);
                        }
                    }
                    return null;
                }
                case "SumAxis":
                {
                    var x = (MockGpuBuffer)(a[0] ?? throw new ArgumentNullException(nameof(args)));
                    var o = (MockGpuBuffer)(a[1] ?? throw new ArgumentNullException(nameof(args)));
                    int outer = (int)(a[2] ?? 0);
                    int reduce = (int)(a[3] ?? 0);
                    for (int i = 0; i < outer; i++)
                    {
                        float acc = 0f;
                        int baseIdx = i * reduce;
                        for (int j = 0; j < reduce; j++) acc += x.Data[baseIdx + j];
                        o.Data[i] = acc;
                    }
                    return null;
                }
                case "Sqrt":
                {
                    var x = (MockGpuBuffer)(a[0] ?? throw new ArgumentNullException(nameof(args)));
                    var o = (MockGpuBuffer)(a[1] ?? throw new ArgumentNullException(nameof(args)));
                    int size = (int)(a[2] ?? 0);
                    for (int i = 0; i < size; i++) o.Data[i] = (float)Math.Sqrt(x.Data[i]);
                    return null;
                }
                case "Clamp":
                {
                    var x = (MockGpuBuffer)(a[0] ?? throw new ArgumentNullException(nameof(args)));
                    var o = (MockGpuBuffer)(a[1] ?? throw new ArgumentNullException(nameof(args)));
                    float lo = (float)(a[2] ?? 0f);
                    float hi = (float)(a[3] ?? 0f);
                    int size = (int)(a[4] ?? 0);
                    for (int i = 0; i < size; i++) o.Data[i] = Math.Min(Math.Max(x.Data[i], lo), hi);
                    return null;
                }
                case "Reciprocal":
                {
                    var x = (MockGpuBuffer)(a[0] ?? throw new ArgumentNullException(nameof(args)));
                    var o = (MockGpuBuffer)(a[1] ?? throw new ArgumentNullException(nameof(args)));
                    int size = (int)(a[2] ?? 0);
                    for (int i = 0; i < size; i++) o.Data[i] = 1f / x.Data[i];
                    return null;
                }
                case "BroadcastMultiplyLastAxis":
                {
                    var x = (MockGpuBuffer)(a[0] ?? throw new ArgumentNullException(nameof(args)));
                    var y = (MockGpuBuffer)(a[1] ?? throw new ArgumentNullException(nameof(args)));
                    var o = (MockGpuBuffer)(a[2] ?? throw new ArgumentNullException(nameof(args)));
                    int outer = (int)(a[3] ?? 0);
                    int innerSize = (int)(a[4] ?? 0);
                    int total = outer * innerSize;
                    for (int i = 0; i < total; i++) o.Data[i] = x.Data[i] * y.Data[i % innerSize];
                    return null;
                }
            }

            try
            {
                return targetMethod.Invoke(inner, args);
            }
            catch (TargetInvocationException ex) when (ex.InnerException is not null)
            {
                throw ex.InnerException;
            }
        }
    }
}
