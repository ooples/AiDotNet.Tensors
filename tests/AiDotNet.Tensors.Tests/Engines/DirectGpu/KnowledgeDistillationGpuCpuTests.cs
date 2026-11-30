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
}
