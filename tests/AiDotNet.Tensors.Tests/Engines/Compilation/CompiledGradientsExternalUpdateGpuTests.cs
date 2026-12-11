using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// A compiled plan without a configured optimizer computes gradients that an optimizer outside the plan applies. On the
/// GPU engine the plan replays a captured step graph after its warm-up steps; every replay must read the weights the
/// external update left (on the device, written on the host, or written on the host with the engine's weight cache
/// dropped, as generated layer code does) and hand back that step's gradients. Every fifth step is a short batch (an
/// epoch's last), trained by a second plan over the same weights between the first plan's replays.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class CompiledGradientsExternalUpdateGpuTests
{
    private const int Steps = 15;
    private const float LearningRate = 0.01f;

    public enum Update { OnDevice, OnHost, OnHostDroppingTheCache }

    [SkippableTheory]
    [InlineData(Update.OnDevice)]
    [InlineData(Update.OnHost)]
    [InlineData(Update.OnHostDroppingTheCache)]
    public void ReplayedSteps_MatchTheEagerTape(Update update)
    {
        DirectGpuTensorEngine gpu;
        try { gpu = new DirectGpuTensorEngine(); }
        catch { Skip.If(true, "No GPU backend"); return; }
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }

        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            var eager = Train(gpu, compiled: false, update, out _);
            long replaysBefore = CompiledTrainingPlan<float>.GraphReplayCount;
            var compiled = Train(gpu, compiled: true, update, out var captureFailure);
            for (int i = 0; i < eager.Length; i++)
                Assert.True(Math.Abs(eager[i] - compiled[i]) <= 1e-5f * (1 + Math.Abs(eager[i])),
                    $"weight[{i}]: eager {eager[i]} vs compiled {compiled[i]}");
            // On a backend with whole-step graph capture the replays are what this test is about: a capture failure would
            // let the eager fallback match the tape without exercising the weight buffers the graph reads.
            if (gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.IGpuGraphCapture { SupportsGraphCapture: true })
            {
                Assert.Null(captureFailure);
                Assert.True(CompiledTrainingPlan<float>.GraphReplayCount > replaysBefore, "the plan never replayed its step graph");
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            gpu.Dispose();
        }
    }

    private static float[] Train(DirectGpuTensorEngine gpu, bool compiled, Update update, out string? captureFailure)
    {
        var batches = new[] { (X: Rnd(new[] { 16, 6 }, 1), R: Rnd(new[] { 16, 3 }, 2)), (X: Rnd(new[] { 1, 6 }, 5), R: Rnd(new[] { 1, 3 }, 6)) };
        var w1 = Rnd(new[] { 6, 5 }, 3);
        var w2 = Rnd(new[] { 5, 3 }, 4);
        var weights = new[] { w1, w2 };
        Tensor<float> Loss(int batch)
            => gpu.ReduceSum(gpu.TensorMultiply(gpu.TensorMatMul(gpu.Tanh(gpu.TensorMatMul(batches[batch].X, w1)), w2), batches[batch].R), null);

        var plans = new ICompiledTrainingPlan<float>?[batches.Length];
        try
        {
            for (int step = 0; step < Steps; step++)
            {
                int batch = step % 5 == 4 ? 1 : 0;
                Tensor<float>[] gradients;
                if (compiled)
                {
                    if (plans[batch] is null)
                        using (var scope = GraphMode.Enable())
                        {
                            Loss(batch);
                            plans[batch] = scope.CompileTraining(weights);
                        }
                    var plan = plans[batch] ?? throw new InvalidOperationException("The plan was not compiled.");
                    plan.Step();
                    gradients = plan.Gradients;
                }
                else
                {
                    using var tape = new GradientTape<float>();
                    var map = tape.ComputeGradients(Loss(batch), weights);
                    gradients = new[] { map[w1], map[w2] };
                }
                for (int p = 0; p < weights.Length; p++)
                {
                    if (update != Update.OnDevice)
                    {
                        var g = gradients[p].Contiguous().AsSpan().ToArray();
                        var w = weights[p].AsWritableSpan();
                        for (int i = 0; i < w.Length; i++) w[i] -= LearningRate * g[i];
                        weights[p].MarkModified();
                        // The optimizer reads the updated weight on the device (a norm for its trust region): the read
                        // uploads it, replacing the cached copy unless the plan holds the buffer its graph reads.
                        gpu.ReduceSum(gpu.TensorMultiply(weights[p], weights[p]), null).Contiguous().AsSpan().ToArray();
                        // Then the layer drops its cached copy, so the next step's own pre-pass uploads the weight.
                        if (update == Update.OnHostDroppingTheCache) gpu.InvalidatePersistentTensor(weights[p]);
                    }
                    else
                    {
                        gpu.TensorSubtractInPlace(weights[p], gpu.TensorMultiplyScalar(gradients[p], LearningRate));
                    }
                }
            }
            captureFailure = (plans[0] as CompiledTrainingPlan<float>)?.GraphCaptureFailureReason;
            return w1.Contiguous().AsSpan().ToArray();
        }
        finally
        {
            foreach (var plan in plans) plan?.Dispose();
        }
    }

    private static Tensor<float> Rnd(int[] shape, int seed)
    {
        var random = new Random(seed);
        int n = 1;
        foreach (int d in shape) n *= d;
        var data = new float[n];
        for (int i = 0; i < n; i++) data[i] = (float)(random.NextDouble() * 2 - 1);
        return new Tensor<float>(data, shape);
    }
}
