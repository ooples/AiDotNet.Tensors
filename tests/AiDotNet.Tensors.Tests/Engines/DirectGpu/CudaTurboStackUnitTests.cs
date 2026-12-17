// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NETCOREAPP
using System;
using System.Collections.Generic;
using System.Reflection;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

[Collection("FusedLinearSparseDistillation")]
public sealed class CudaTurboStackUnitTests
{
    [Theory]
    [InlineData(0.0, 2.0, true, true)]
    [InlineData(0.25, 1.5, true, true)]
    [InlineData(0.25, 1.5, false, true)]
    [InlineData(0.3, 2.0, true, false)]
    public void FusedLinearSparseTopKTailDistillation_ChunkedParityMatchesUnchunkedWithin1e4(
        double alpha, double temperature, bool useBias, bool computeReadoutGrads)
    {
        const int n = 19;
        const int d = 12;
        const int vocab = 37;
        const int topK = 5;

        var rng = new Random(42 + (useBias ? 1 : 0) + (computeReadoutGrads ? 2 : 0));
        var hiddenData = new float[n * d];
        var weightData = new float[d * vocab];
        var biasData = new float[vocab];
        for (int i = 0; i < hiddenData.Length; i++) hiddenData[i] = (float)(rng.NextDouble() * 0.6 - 0.3);
        for (int i = 0; i < weightData.Length; i++) weightData[i] = (float)(rng.NextDouble() * 0.4 - 0.2);
        for (int i = 0; i < biasData.Length; i++) biasData[i] = (float)(rng.NextDouble() * 0.2 - 0.1);

        var probsData = new float[n * topK];
        var topIdxData = new int[n * topK];
        var targetData = new int[n];
        for (int r = 0; r < n; r++)
        {
            var chosen = new HashSet<int>();
            float sum = 0f;
            for (int k = 0; k < topK; k++)
            {
                int idx;
                do { idx = rng.Next(vocab); } while (!chosen.Add(idx));
                topIdxData[r * topK + k] = idx;
                float p = (float)(0.05 + rng.NextDouble() * 0.12);
                probsData[r * topK + k] = p;
                sum += p;
            }
            if (sum > 0.9f)
            {
                float scale = 0.85f / sum;
                for (int k = 0; k < topK; k++) probsData[r * topK + k] *= scale;
            }
            targetData[r] = rng.Next(vocab);
        }

        var engine = new CpuEngine();
        var hiddenRef = new Tensor<float>(hiddenData, new[] { n, d });
        var weightRef = new Tensor<float>(weightData, new[] { d, vocab });
        Tensor<float>? biasRef = useBias ? new Tensor<float>(biasData, new[] { vocab }) : null;
        var probsRef = new Tensor<float>(probsData, new[] { n, topK });
        var topIdxRef = new Tensor<int>(topIdxData, new[] { n, topK });
        Tensor<int>? targetsRef = alpha > 0.0 ? new Tensor<int>(targetData, new[] { n }) : null;

        var hiddenChunked = new Tensor<float>((float[])hiddenData.Clone(), new[] { n, d });
        var weightChunked = new Tensor<float>((float[])weightData.Clone(), new[] { d, vocab });
        Tensor<float>? biasChunked = useBias ? new Tensor<float>((float[])biasData.Clone(), new[] { vocab }) : null;
        var probsChunked = new Tensor<float>((float[])probsData.Clone(), new[] { n, topK });
        var topIdxChunked = new Tensor<int>((int[])topIdxData.Clone(), new[] { n, topK });
        Tensor<int>? targetsChunked = alpha > 0.0 ? new Tensor<int>((int[])targetData.Clone(), new[] { n }) : null;

        long savedBudget = CpuEngine.FusedSparseDistillationChunkElements;
        try
        {
            // Reference: single unchunked pass
            CpuEngine.FusedSparseDistillationChunkElements = 1L << 25;
            float refLoss;
            Dictionary<Tensor<float>, Tensor<float>> refGrads;
            using (var tape = new GradientTape<float>())
            {
                var loss = engine.FusedLinearSparseTopKTailDistillationLoss(
                    hiddenRef, weightRef, biasRef, probsRef, topIdxRef, targetsRef,
                    temperature: temperature, alpha: alpha, computeReadoutGrads: computeReadoutGrads);
                refLoss = loss.GetDataArray()[0];
                var sources = BuildSources(hiddenRef, weightRef, biasRef, computeReadoutGrads);
                refGrads = tape.ComputeGradients(loss, sources);
            }

            // Chunked: force 5 rows per chunk (4 chunks: 5 + 5 + 5 + 4)
            CpuEngine.FusedSparseDistillationChunkElements = 5L * vocab;
            float chunkedLoss;
            Dictionary<Tensor<float>, Tensor<float>> chunkedGrads;
            using (var tape = new GradientTape<float>())
            {
                var loss = engine.FusedLinearSparseTopKTailDistillationLoss(
                    hiddenChunked, weightChunked, biasChunked, probsChunked, topIdxChunked, targetsChunked,
                    temperature: temperature, alpha: alpha, computeReadoutGrads: computeReadoutGrads);
                chunkedLoss = loss.GetDataArray()[0];
                var sources = BuildSources(hiddenChunked, weightChunked, biasChunked, computeReadoutGrads);
                chunkedGrads = tape.ComputeGradients(loss, sources);
            }

            Assert.True(Math.Abs(refLoss - chunkedLoss) < 1e-4f,
                $"Loss mismatch: ref={refLoss}, chunked={chunkedLoss}");
            AssertTensorClose(refGrads[hiddenRef], chunkedGrads[hiddenChunked], 1e-4f, "dHidden");

            if (computeReadoutGrads)
            {
                AssertTensorClose(refGrads[weightRef], chunkedGrads[weightChunked], 1e-4f, "dWeight");
                if (biasRef is not null && biasChunked is not null)
                    AssertTensorClose(refGrads[biasRef], chunkedGrads[biasChunked], 1e-4f, "dBias");
            }
            else
            {
                Assert.False(chunkedGrads.ContainsKey(weightChunked));
                if (biasChunked is not null)
                    Assert.False(chunkedGrads.ContainsKey(biasChunked));
            }
        }
        finally
        {
            CpuEngine.FusedSparseDistillationChunkElements = savedBudget;
        }
    }

    [Fact]
    public void CudaGraphRunner_CaptureReplayResetAndDisposeLifecycle()
    {
        var harness = FakeCaptureBackend.Create();
        using var runner = new CudaGraphRunner(harness.Backend);

        Assert.True(runner.IsSupported);
        Assert.False(runner.HasGraph);
        Assert.Equal(0, runner.ReplayCount);
        Assert.Throws<InvalidOperationException>(() => runner.Replay());

        int bodyRuns = 0;
        Assert.True(runner.TryCapture(() => bodyRuns++));
        Assert.Equal(1, bodyRuns);
        Assert.True(runner.HasGraph);
        Assert.Null(runner.LastFailure);
        Assert.NotNull(runner.LastNodeCounts);

        runner.Replay(synchronize: true);
        runner.Replay(synchronize: false);
        Assert.Equal(2, runner.ReplayCount);
        Assert.Equal(1, harness.SyncLaunches);
        Assert.Equal(1, harness.AsyncEnqueues);
        Assert.Equal(1, bodyRuns);

        // Recapture destroys prior graph handle
        Assert.True(runner.TryCapture(() => bodyRuns++));
        Assert.Equal(1, harness.DestroyedGraphs);
        Assert.Equal(2, bodyRuns);

        // Reset destroys current handle without disposing runner
        runner.Reset();
        Assert.Equal(2, harness.DestroyedGraphs);
        Assert.False(runner.HasGraph);

        // Failed capture reports LastFailure cleanly
        harness.FailNextCapture = true;
        Assert.False(runner.TryCapture(() => bodyRuns++));
        Assert.False(runner.HasGraph);
        Assert.Contains("simulated", runner.LastFailure ?? string.Empty, StringComparison.OrdinalIgnoreCase);

        // Dispose is idempotent and blocks subsequent operations
        harness.FailNextCapture = false;
        runner.Capture(() => bodyRuns++);
        runner.Dispose();
        runner.Dispose();
        Assert.Equal(3, harness.DestroyedGraphs);
        Assert.False(runner.HasGraph);
        Assert.Throws<ObjectDisposedException>(() => runner.Replay());
        Assert.Throws<ObjectDisposedException>(() => runner.TryCapture(() => { }));
    }

    [Theory]
    [InlineData(16, 16, 4, 16)]
    [InlineData(16, 16, 8, 16)]
    [InlineData(25, 24, 8, 28)]
    [InlineData(24, 24, 8, 24)]
    [InlineData(31, 24, 8, 33)]
    [InlineData(13, 12, 4, 13)]
    public void CuBlasLtMatmul_GridLeadingDimension_PreservesElementAlignment(
        int ld, int gridRows, int alignment, int expected)
    {
        int actual = CuBlasLtMatmul.GridLeadingDimension(ld, gridRows, alignment);
        Assert.Equal(expected, actual);
        Assert.Equal(ld % alignment == 0, actual % alignment == 0);
    }

    private static Tensor<float>[] BuildSources(
        Tensor<float> hidden, Tensor<float> weight, Tensor<float>? bias, bool computeReadoutGrads)
    {
        if (!computeReadoutGrads)
            return new[] { hidden };
        return bias is null ? new[] { hidden, weight } : new[] { hidden, weight, bias };
    }

    private static void AssertTensorClose(Tensor<float> expected, Tensor<float> actual, float tol, string name)
    {
        var e = expected.GetDataArray();
        var a = actual.GetDataArray();
        Assert.Equal(e.Length, a.Length);
        float maxDiff = 0f;
        for (int i = 0; i < e.Length; i++)
        {
            float diff = Math.Abs(e[i] - a[i]);
            Assert.True(!float.IsNaN(diff) && !float.IsInfinity(diff),
                $"{name}[{i}] produced non-finite difference (expected={e[i]}, actual={a[i]})");
            if (diff > maxDiff) maxDiff = diff;
        }
        Assert.True(maxDiff < tol, $"{name} max abs diff {maxDiff} >= {tol}");
    }

    public class FakeCaptureBackend : DispatchProxy
    {
        private long _nextHandle = 100;
        private string? _lastFailure;

        internal IGpuGraphCapture Backend => (IGpuGraphCapture)(object)this;
        public bool FailNextCapture { get; set; }
        public int SyncLaunches { get; private set; }
        public int AsyncEnqueues { get; private set; }
        public int DestroyedGraphs { get; private set; }

        public static FakeCaptureBackend Create()
        {
            object proxy = DispatchProxy.Create<IGpuGraphCapture, FakeCaptureBackend>();
            return (FakeCaptureBackend)proxy;
        }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            string name = targetMethod?.Name ?? string.Empty;
            switch (name)
            {
                case "get_SupportsGraphCapture":
                case "get_ContextIsLive":
                    return true;
                case "get_CaptureActiveOnThisThread":
                case "IsStreamCapturing":
                    return false;
                case "get_LastCaptureFailure":
                    return _lastFailure;
                case "get_LastCaptureNodeCounts":
                    return _lastFailure is null ? new GraphNodeCounts(4, 0, 0) : (GraphNodeCounts?)null;
                case "CaptureGraph":
                    if (FailNextCapture)
                    {
                        _lastFailure = "Simulated capture failure.";
                        return IntPtr.Zero;
                    }
                    _lastFailure = null;
                    if (args is { Length: 1 } && args[0] is Action action)
                        action();
                    return new IntPtr(++_nextHandle);
                case "LaunchCapturedGraph":
                    SyncLaunches++;
                    return null;
                case "EnqueueCapturedGraph":
                    AsyncEnqueues++;
                    return null;
                case "DestroyCapturedGraph":
                    DestroyedGraphs++;
                    return null;
                default:
                    if (targetMethod?.ReturnType == typeof(void) || targetMethod is null)
                        return null;
                    return targetMethod.ReturnType.IsValueType
                        ? Activator.CreateInstance(targetMethod.ReturnType)
                        : null;
            }
        }
    }
}
#endif
