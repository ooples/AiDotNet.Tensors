using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// The fused knowledge-distillation losses on a real GPU backend against the CPU engine, forward and backward. The
/// generic differential harness cannot drive them (an integer index operand, a teacher top-K pair that must come from
/// the same teacher, an optional dense-target operand), so GpuCpuAutoDifferentialTests lists them as dedicatedly
/// covered by this test.
/// </summary>
public class KnowledgeDistillationGpuCpuTests
{
    private const float Tol = 5e-5f;

    private static float[] Floats(int seed, int n, float scale)
    {
        var rng = new Random(seed);
        return Enumerable.Range(0, n).Select(_ => (float)((rng.NextDouble() * 2 - 1) * scale)).ToArray();
    }

    private static (float Loss, float[] Grad) Run(IEngine engine, float[] student, float[] teacher, float[]? dense,
        int[] targets, int rows, int vocab, bool sparse, int k, double temperature, double alpha)
    {
        var s = new Tensor<float>((float[])student.Clone(), new[] { rows, vocab });
        var t = new Tensor<float>((float[])teacher.Clone(), new[] { rows, vocab });
        var d = dense is null ? null : new Tensor<float>((float[])dense.Clone(), new[] { rows, vocab });
        var idx = new Tensor<int>((int[])targets.Clone(), new[] { rows });
        using var tape = new GradientTape<float>();
        Tensor<float> loss;
        if (sparse)
        {
            var (topP, topI) = engine.TensorTemperatureSoftmaxTopK(t, temperature, k);
            loss = engine.TensorSparseTopKTailDistillationLoss(s, topP, topI, d, d is null ? idx : null, temperature, alpha);
        }
        else
        {
            loss = engine.TensorDistillationKlCrossEntropy(s, t, d, d is null ? idx : null, temperature, alpha);
        }
        var grad = tape.ComputeGradients(loss, new[] { s })[s];
        if (engine is DirectGpuTensorEngine)
        {
            // Inputs are host tensors, so a CPU fallback returns host results; the GPU kernels return device
            // results with a pending download. Checked before any read, so the comparison is never CPU against CPU.
            Assert.True(loss.HasPendingGpuData, "the loss did not run on the GPU");
            Assert.True(grad.HasPendingGpuData, "the gradient did not run on the GPU");
        }
        return (loss.ToArray()[0], grad.ToArray());
    }

    [SkippableTheory]
    [InlineData(false, false, 7, 33, 0, 2.0, 0.3)]
    [InlineData(false, true, 5, 130, 0, 1.0, 0.5)]
    [InlineData(false, false, 3, 2051, 0, 4.0, 0.0)]
    [InlineData(true, false, 7, 33, 6, 2.0, 0.3)]
    [InlineData(true, true, 5, 130, 16, 1.0, 0.5)]
    [InlineData(true, false, 3, 2051, 40, 4.0, 0.2)]
    public void Gpu_MatchesCpu_ForwardAndBackward(bool sparse, bool denseTargets, int rows, int vocab, int k,
        double temperature, double alpha)
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.If(!gpu.IsGpuAvailable, "needs a DirectGpu backend (CUDA/OpenCL/...).");
        var cpu = new CpuEngine();

        var student = Floats(11 + vocab, rows * vocab, 3f);
        var teacher = Floats(23 + vocab, rows * vocab, 3f);
        // Row 1 has an ignored (negative) target, exercising the zero hard-loss path.
        var targets = Enumerable.Range(0, rows).Select(r => r == 1 ? -1 : (r * 37 + 5) % vocab).ToArray();
        float[]? dense = null;
        if (denseTargets)
        {
            dense = new float[rows * vocab];
            for (int r = 0; r < rows; r++) dense[r * vocab + (r * 37 + 5) % vocab] = 1f;
        }

        var expected = Run(cpu, student, teacher, dense, targets, rows, vocab, sparse, k, temperature, alpha);
        var actual = Run(gpu, student, teacher, dense, targets, rows, vocab, sparse, k, temperature, alpha);

        Assert.False(float.IsNaN(expected.Loss) || float.IsInfinity(expected.Loss));
        Assert.True(Math.Abs(expected.Loss - actual.Loss) <= Tol * Math.Max(1f, Math.Abs(expected.Loss)),
            $"loss: cpu {expected.Loss} gpu {actual.Loss}");
        Assert.Equal(expected.Grad.Length, actual.Grad.Length);
        for (int i = 0; i < expected.Grad.Length; i++)
            Assert.True(Math.Abs(expected.Grad[i] - actual.Grad[i]) <= Tol * Math.Max(1f, Math.Abs(expected.Grad[i])),
                $"grad[{i}]: cpu {expected.Grad[i]} gpu {actual.Grad[i]}");
    }

    private static float[] RunComponents(IEngine engine, float[] student, float[] teacher, float[]? dense,
        int[] targets, int rows, int vocab, bool sparse, int k, double temperature, double alpha)
        => AccumulateComponents(engine, student, teacher, dense, targets, rows, vocab, sparse, k, temperature, alpha).ToArray();

    private static Tensor<float> AccumulateComponents(IEngine engine, float[] student, float[] teacher, float[]? dense,
        int[] targets, int rows, int vocab, bool sparse, int k, double temperature, double alpha)
    {
        var s = new Tensor<float>((float[])student.Clone(), new[] { rows, vocab });
        var t = new Tensor<float>((float[])teacher.Clone(), new[] { rows, vocab });
        var d = dense is null ? null : new Tensor<float>((float[])dense.Clone(), new[] { rows, vocab });
        var idx = new Tensor<int>((int[])targets.Clone(), new[] { rows });
        var acc = new Tensor<float>(new[] { DistillationLossComponents.Count });
        for (int step = 0; step < 2; step++)
        {
            if (sparse)
            {
                var (topP, topI) = engine.TensorTemperatureSoftmaxTopK(t, temperature, k);
                engine.TensorSparseTopKTailDistillationLoss(s, topP, topI, d, d is null ? idx : null, temperature, alpha, acc);
            }
            else
            {
                engine.TensorDistillationKlCrossEntropy(s, t, d, d is null ? idx : null, temperature, alpha, acc);
            }
        }
        if (engine is DirectGpuTensorEngine)
            Assert.True(acc.HasPendingGpuData, "the components were not accumulated on the GPU");
        return acc;
    }

    /// <summary>
    /// The accumulator's sums live only in a device buffer the engine adopted into the accumulator's storage. Disposing
    /// an engine that owns its backend frees that buffer, so the engine must download the sums first: a later host read
    /// returned the stale host values (zeros) instead.
    /// </summary>
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gpu_LossComponents_SurviveDisposingTheEngine(bool sparse)
    {
        const int rows = 5, vocab = 33, k = 6;
        var student = Floats(41, rows * vocab, 3f);
        var teacher = Floats(43, rows * vocab, 3f);
        var targets = Enumerable.Range(0, rows).Select(r => (r * 7 + 3) % vocab).ToArray();
        var expected = RunComponents(new CpuEngine(), student, teacher, null, targets, rows, vocab, sparse, k, 2.0, 0.3);

        Tensor<float> acc;
        var gpu = new DirectGpuTensorEngine();
        try
        {
            Skip.If(!gpu.IsGpuAvailable, "needs a DirectGpu backend (CUDA/OpenCL/...).");
            acc = AccumulateComponents(gpu, student, teacher, null, targets, rows, vocab, sparse, k, 2.0, 0.3);
        }
        finally
        {
            gpu.Dispose();
        }

        float[] actual = acc.ToArray();
        Assert.Equal(2f * rows, expected[DistillationLossComponents.Rows]);
        for (int i = 0; i < DistillationLossComponents.Count; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-4f * Math.Max(1f, Math.Abs(expected[i])),
                $"component {i}: cpu {expected[i]} gpu after disposal {actual[i]}");
        Assert.False(acc._storage.HasGpuBufferOwner, "the storage still owns the buffer the disposal freed");
    }

    [SkippableTheory]
    [InlineData(false, false, 7, 33, 0, 2.0, 0.3)]
    [InlineData(false, true, 5, 130, 0, 1.0, 0.5)]
    [InlineData(false, false, 3, 2051, 0, 4.0, 0.0)]
    [InlineData(true, false, 7, 33, 6, 2.0, 0.3)]
    [InlineData(true, true, 5, 130, 16, 1.0, 0.5)]
    [InlineData(true, false, 3, 2051, 40, 4.0, 0.2)]
    [InlineData(true, false, 3, 2051, 300, 2.0, 0.2)]
    public void Gpu_LossComponents_MatchCpu(bool sparse, bool denseTargets, int rows, int vocab, int k,
        double temperature, double alpha)
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.If(!gpu.IsGpuAvailable, "needs a DirectGpu backend (CUDA/OpenCL/...).");
        var cpu = new CpuEngine();

        var student = Floats(11 + vocab, rows * vocab, 3f);
        var teacher = Floats(23 + vocab, rows * vocab, 3f);
        // Row 0 shares its arg-max between student and teacher, so the agreement count is non-trivial.
        student[vocab / 2] = 9f;
        teacher[vocab / 2] = 9f;
        var targets = Enumerable.Range(0, rows).Select(r => r == 1 ? -1 : (r * 37 + 5) % vocab).ToArray();
        float[]? dense = null;
        if (denseTargets)
        {
            dense = new float[rows * vocab];
            for (int r = 0; r < rows; r++) dense[r * vocab + (r * 37 + 5) % vocab] = 1f;
        }

        var expected = RunComponents(cpu, student, teacher, dense, targets, rows, vocab, sparse, k, temperature, alpha);
        var actual = RunComponents(gpu, student, teacher, dense, targets, rows, vocab, sparse, k, temperature, alpha);
        Assert.Equal(2f * rows, expected[DistillationLossComponents.Rows]);
        Assert.True(expected[DistillationLossComponents.Top1Agreement] >= 2f, "row 0 must agree on both steps");
        for (int i = 0; i < DistillationLossComponents.Count; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 2e-4f * Math.Max(1f, Math.Abs(expected[i])),
                $"component {i}: cpu {expected[i]} gpu {actual[i]}");
    }

    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gpu_IgnoredNonfiniteRowsPreserveHardLossAndExactLabelCount(bool sparse)
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.If(!gpu.IsGpuAvailable, "Needs a DirectGpu backend.");
        CheckIgnoredRows(gpu, sparse);
    }

    [SkippableFact]
    public void Gpu_DisposePreservesUnreadDistillationAccumulator()
    {
        using var gpu = new DirectGpuTensorEngine();
        Skip.If(!gpu.IsGpuAvailable, "Needs a DirectGpu backend.");
        using var logits = new Tensor<float>(new[] { 0f, 0f }, new[] { 1, 2 });
        using var acc = new Tensor<float>(new[] { DistillationLossComponents.Count });
        using var loss = gpu.TensorDistillationKlCrossEntropy(logits, logits, componentAccumulator: acc);
        Assert.True(acc.HasPendingGpuData);
        gpu.Dispose();
        Assert.Null(acc._gpuBuffer);
        Assert.Equal(1f, acc.ToArray()[DistillationLossComponents.Rows]);
    }

    [Fact]
    public void DistillationAccumulatorOutlivesCompiledActionScratch()
    {
        var backend = MockDirectGpuBackend.Create(new MockBackendState());
        using var device = new AiDotNet.Tensors.Engines.DirectGpu.DirectGpuEngine(backend);
        using var gpu = new DirectGpuTensorEngine(device);
        using var acc = new Tensor<float>(new[] { DistillationLossComponents.Count });
        var previous = DirectGpuTensorEngine.EnterScratchPool(gpu.CreateScratchPool());
        gpu.SuspendActivationEviction();
        try
        {
            using (gpu.EnterCompiledCapturePath())
            {
                gpu.SetCurrentScratchAction(0);
                var owned = Assert.IsType<MockGpuBuffer>(gpu.EnsureDistillationAccumulatorResident(acc));
                gpu.SetCurrentScratchAction(0);
                Assert.NotSame(owned, gpu.RentActionScratchOrAllocate(backend, acc.Length));
                gpu.ClearActionScratchPool();
                Assert.Equal(0, owned.DisposeCount);
            }
        }
        finally
        {
            gpu.ClearActionScratchPool();
            DirectGpuTensorEngine.RestoreScratchPool(previous);
            gpu.ResumeActivationEviction();
        }
    }

#if NET6_0_OR_GREATER
    [SkippableTheory]
    [InlineData(false)]
    [InlineData(true)]
    public void Metal_IgnoredNonfiniteRowsPreserveHardLossAndExactLabelCount(bool sparse)
    {
        Skip.IfNot(OperatingSystem.IsMacOS(), "Requires macOS and a Metal device.");
        using var backend = new AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalBackend();
        Assert.True(backend.IsAvailable);
        using var device = new AiDotNet.Tensors.Engines.DirectGpu.DirectGpuEngine(backend, borrowsBackend: true);
        using var gpu = new DirectGpuTensorEngine(device);
        CheckIgnoredRows(gpu, sparse);
    }
#endif

    private static void CheckIgnoredRows(DirectGpuTensorEngine gpu, bool sparse)
    {
        var student = new Tensor<float>(new[] { 0f, 0f, float.NegativeInfinity, float.NegativeInfinity }, new[] { 2, 2 });
        var targets = new Tensor<int>(new[] { 0, -100 }, new[] { 2 });
        float cap = DistillationLossComponents.MaxExactFloatCount;
        var acc = new Tensor<float>(new[] { 0f, 0f, 0f, 0f, cap - 1f, cap - 1f }, new[] { DistillationLossComponents.Count });
        if (sparse)
        {
            var probabilities = new Tensor<float>(new[] { 1f, 1f }, new[] { 2, 1 });
            var indices = new Tensor<int>(new[] { 2, 1 });
            gpu.TensorSparseTopKTailDistillationLoss(student, probabilities, indices, null, targets, 1.0, 0.5, acc);
            gpu.TensorSparseTopKTailDistillationLoss(student, probabilities, indices, null, null, 1.0, 0.0, acc);

            var fresh = new Tensor<float>(new[] { DistillationLossComponents.Count });
            gpu.TensorSparseTopKTailDistillationLoss(new Tensor<float>(new[] { 1, 2 }),
                new Tensor<float>(new[] { float.NaN }, new[] { 1, 1 }), new Tensor<int>(new[] { 1, 1 }),
                null, null, 1.0, 0.0, fresh);
            Assert.True(fresh.HasPendingGpuData);
            Assert.True(float.IsNaN(fresh.ToArray()[DistillationLossComponents.TeacherEntropy]));
        }
        else
        {
            var teacher = new Tensor<float>(new[] { 2, 2 });
            gpu.TensorDistillationKlCrossEntropy(student, teacher, null, targets, 1.0, 0.5, acc);
            gpu.TensorDistillationKlCrossEntropy(student, teacher, null, null, 1.0, 0.0, acc);
        }
        Assert.True(acc.HasPendingGpuData);
        float[] totals = acc.ToArray();
        Assert.Equal(Math.Log(2), totals[DistillationLossComponents.HardCrossEntropy], 5);
        Assert.Equal(cap, totals[DistillationLossComponents.LabeledRows]);
        Assert.True(float.IsNaN(totals[DistillationLossComponents.Rows]));
    }
}
