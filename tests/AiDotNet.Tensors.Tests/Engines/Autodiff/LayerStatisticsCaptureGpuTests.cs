using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Autodiff;

/// <summary>
/// A compiled training plan on the GPU engine records, on every step, what an eager GPU tape step records: through the
/// warm-up steps, the CUDA-graph capture step (pre-pass plus captured body) and the replays after it, with output Gram
/// requests that differ from the captured step's.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class LayerStatisticsCaptureGpuTests
{
    private const int In = 6, Out = 5, Sample = 8, Steps = 14, Seed = 5;

    [SkippableTheory]
    [InlineData(32)]
    [InlineData(1)]
    public void CompiledTrainingPlan_OnTheGpu_RecordsTheEagerStatisticsOnEveryStep(int rows)
    {
        DirectGpuTensorEngine gpu;
        try { gpu = new DirectGpuTensorEngine(); }
        catch { Skip.If(true, "No GPU backend"); return; }
        if (!gpu.IsGpuAvailable) { gpu.Dispose(); Skip.If(true, "No GPU available"); return; }

        var previous = AiDotNetEngine.Current;
        AiDotNetEngine.Current = gpu;
        try
        {
            var x = Rnd(new[] { rows, In }, 61);
            var w1 = Rnd(new[] { In, Out }, 62);
            var w2 = Rnd(new[] { Out, 3 }, 63);
            var r = Rnd(new[] { rows, 3 }, 64);
            Tensor<float> Loss(IEngine e)
            {
                var h = e.Tanh(e.FusedLinear(x, w1, null, FusedActivationType.None));
                return e.ReduceSum(e.TensorMultiply(e.TensorMatMul(h, w2), r), null);
            }

            // Eager reference: the same sampler seed draws the same rows on every step.
            var expected = new List<float[][]>();
            using (var eager = new LayerStatisticsCapture<float>(Sample, Seed))
            {
                eager.Watch(w1);
                eager.Watch(w2);
                for (int step = 0; step < Steps; step++)
                {
                    eager.BeginStep();
                    if (GramStep(step)) eager.RequestOutputGram(w2);
                    using (var tape = new GradientTape<float>())
                        tape.ComputeGradients(Loss(gpu), new[] { w1, w2 });
                    AssertGramPresence(eager, w2, step, "eager");
                    expected.Add(Rows(eager, w1, w2));
                    eager.EndStep();
                }
            }

            using var cap = new LayerStatisticsCapture<float>(Sample, Seed);
            cap.Watch(w1);
            cap.Watch(w2);
            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.Enable())
            {
                Loss(gpu);
                plan = scope.CompileTraining(new[] { w1, w2 });
            }
            long replaysBefore = CompiledTrainingPlan<float>.GraphReplayCount;
            try
            {
                for (int step = 0; step < Steps; step++)
                {
                    cap.BeginStep();
                    if (GramStep(step)) cap.RequestOutputGram(w2);
                    plan.Step();
                    Assert.True(cap.Statistics.ContainsKey(w1) && cap.Statistics.ContainsKey(w2), $"step {step}: not captured");
                    foreach (var w in new[] { w1, w2 })
                    {
                        Assert.Equal(step, cap.Statistics[w].Step);
                        Assert.Equal(1, cap.Statistics[w].CaptureCount);
                    }
                    Assert.Same(w1, cap.Statistics[w2].Feeder);
                    Assert.Equal(FusedActivationType.Tanh, cap.Statistics[w1].Activation);
                    AssertGramPresence(cap, w2, step, "compiled");
                    var actual = Rows(cap, w1, w2);
                    for (int k = 0; k < actual.Length; k++)
                        AssertClose(expected[step][k], actual[k], $"step {step} field {k}");
                    cap.EndStep();
                }
                // On a backend with whole-step graph capture the capture must succeed and the later steps be replays, so
                // their statistics came from the graph (a capture failure would pass the comparisons above eagerly).
                if (gpu.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.IGpuGraphCapture { SupportsGraphCapture: true })
                {
                    var compiled = Assert.IsType<CompiledTrainingPlan<float>>(plan);
                    Assert.Null(compiled.GraphCaptureFailureReason);
                    Assert.True(CompiledTrainingPlan<float>.GraphReplayCount > replaysBefore, "the plan never replayed its step graph");
                }
            }
            finally
            {
                plan.Dispose();
            }
        }
        finally
        {
            AiDotNetEngine.Current = previous;
            gpu.Dispose();
        }
    }

    private static float[][] Rows(LayerStatisticsCapture<float> capture, Tensor<float> w1, Tensor<float> w2) => new[]
    {
        Arr(capture.Statistics[w1].InputRows), Arr(capture.Statistics[w1].PreActivationGradientRows),
        Arr(capture.Statistics[w1].ActivationDerivativeRows),
        Arr(capture.Statistics[w2].InputRows), Arr(capture.Statistics[w2].PreActivationGradientRows),
        Arr(capture.Statistics[w2].OutputGradientGram),
    };

    // A Gram on the capture step (the graph computes one the next step no longer wants) and on a replayed step (one the
    // graph does not compute).
    private static bool GramStep(int step) => step == 3 || step == 11;

    // The Gram is there exactly on the steps that request it: an empty-array comparison would hide a missing or stale one.
    private static void AssertGramPresence(LayerStatisticsCapture<float> capture, Tensor<float> w, int step, string path)
        => Assert.True((capture.Statistics[w].OutputGradientGram is not null) == GramStep(step),
            $"{path} step {step}: Gram {(GramStep(step) ? "missing" : "present but not requested")}");

    private static void AssertClose(float[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-5f * (1 + Math.Abs(expected[i])),
                $"{what}[{i}]: {expected[i]} vs {actual[i]}");
    }

    private static float[] Arr(Tensor<float>? t) => t is null ? Array.Empty<float>() : t.Contiguous().AsSpan().ToArray();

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
