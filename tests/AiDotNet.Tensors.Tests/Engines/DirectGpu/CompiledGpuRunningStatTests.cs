using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// A compiled training plan on a GPU engine updates a BatchNorm-style running statistic in place every step
/// (runningMean = 0.9 * runningMean + 0.1 * batchMean, as AiDotNet's BatchNorm layers record it). The statistic is a
/// host tensor the plan binds to a device buffer; the in-place updates run on that buffer. After several steps it must
/// hold every step's contribution, equal to the same plan on the CPU, whether or not the host read it in between. With a
/// ReLU after the BatchNorm the pair fuses (the fused node writes the batch statistics the update reads), and the
/// statistic must be the same.
/// </summary>
[Collection("DirectGpuSerial")]
public class CompiledGpuRunningStatTests
{
    [SkippableTheory]
    [InlineData(false, false, false)]
    [InlineData(true, false, false)]
    [InlineData(true, true, false)]
    [InlineData(true, false, true)]
    public void WholeStorageReshapeKeepsTheRunningStatesResidentBinding(bool readBetweenSteps, bool editState,
        bool recordAnotherObjective)
    {
        DirectGpuTensorEngine engine;
        try { engine = new DirectGpuTensorEngine(); }
        catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException or DllNotFoundException)
        {
            Skip.If(true, "No GPU engine: " + ex.GetType().Name);
            return;
        }
        using (engine)
        {
            Skip.IfNot(engine.IsGpuAvailable, "No GPU device.");
            var state = new Tensor<float>(new[] { 1f, 2f, 3f, 4f }, new[] { 4 });
            var increment = new Tensor<float>(new[] { .5f, -1f, 2f, -2f }, new[] { 1, 4 });
            ICompiledTrainingPlan<float> plan;
            using (var graph = GraphMode.EnableTraining(new[] { increment }))
            {
                var view = engine.Reshape(state, new[] { 1, 4 });
                var next = engine.TensorAdd(view, increment);
                engine.TensorCopyInPlace(state, engine.Reshape(next, new[] { 4 }));
                plan = graph.CompileTraining(new[] { increment }, engine.ReduceSum(next));
            }
            using (plan)
            {
                plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0);
                for (int i = 0; i < 3; i++) plan.Step();
                var binding = state._gpuBuffer;
                Assert.NotNull(binding);
                if (recordAnotherObjective)
                {
                    // TensorMax determines its output shape by evaluating its operand during recording. The
                    // speculative in-place write must roll back before the first plan reuses the statistic.
                    using (GraphMode.EnableTraining(new[] { increment }))
                    {
                        var next = engine.TensorAdd(state, engine.Reshape(increment, new[] { 4 }));
                        engine.TensorCopyInPlace(state, next);
                        _ = ((IEngine)engine).TensorMax(state, .25f);
                    }
                    Assert.Same(binding, state._gpuBuffer);
                    Assert.Equal(new[] { 2.5f, -1f, 9f, -2f }, state.ToArray());
                }
                for (int i = 0; i < 3; i++)
                {
                    if (editState && i == 1) state[0] = 10f;
                    plan.Step();
                    Assert.Same(binding, state._gpuBuffer);
                    if (readBetweenSteps)
                    {
                        float first = editState && i >= 1 ? 10f + .5f * i : 3f + .5f * i;
                        Assert.Equal(new[] { first, -2f - i, 11f + 2f * i, -4f - 2f * i }, state.ToArray());
                    }
                }
                Assert.Equal(new[] { editState ? 11f : 4f, -4f, 15f, -8f }, state.ToArray());
            }
        }
    }

    private static Tensor<float> Filled(int[] shape, int seed, float scale)
    {
        var rng = new Random(seed);
        var t = new Tensor<float>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = (float)(rng.NextDouble() - 0.5) * scale;
        return t;
    }

    private static float[] Run(IEngine engine, int steps, bool readBetweenSteps, bool relu, out IReadOnlyList<string> backwardKinds)
    {
        var x = Filled(new[] { 4, 3, 8, 8 }, 1, 2f);
        var kernel = Filled(new[] { 6, 3, 3, 3 }, 2, 0.6f);
        var gamma = Filled(new[] { 6 }, 3, 1f);
        var beta = Filled(new[] { 6 }, 4, 1f);
        // Nonzero, as a running statistic is after its first step: every in-place update then changes it.
        var runningMean = Filled(new[] { 6 }, 5, 2f);
        ICompiledTrainingPlan<float> plan;
        using (var scope = GraphMode.Enable())
        {
            var conv = engine.Conv2D(x, kernel, new[] { 1, 1 }, new[] { 1, 1 }, new[] { 1, 1 });
            var y = engine.BatchNorm(conv, gamma, beta, 1e-5, out var mean, out _);
            engine.TensorMultiplyScalarInPlace(runningMean, 0.9f);
            engine.TensorAddInPlace(runningMean, engine.TensorMultiplyScalar(mean, 0.1f));
            if (relu) y = engine.ReLU(y);
            engine.ReduceSum(engine.TensorMultiply(y, y), null);
            plan = scope.CompileTraining(new[] { kernel, gamma, beta });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0.0f);
            for (int s = 0; s < steps; s++)
            {
                plan.Step();
                if (readBetweenSteps) _ = runningMean.ToArray();
            }
            backwardKinds = plan is CompiledTrainingPlan<float> compiled ? compiled.BackwardStepKinds : Array.Empty<string>();
            return runningMean.ToArray();
        }
    }

    [SkippableTheory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(false, true)]
    [InlineData(true, true)]
    public void RunningStatistic_AccumulatesEveryStep_LikeTheCpu(bool readBetweenSteps, bool relu)
    {
        DirectGpuTensorEngine gpu;
        try { gpu = new DirectGpuTensorEngine(); }
        catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException or DllNotFoundException)
        {
            Skip.If(true, "No GPU engine: " + ex.GetType().Name);
            return;
        }
        Skip.IfNot(gpu.IsGpuAvailable, "No GPU device.");
        using (gpu)
        {
            const int steps = 4;
            var expected = Run(new CpuEngine(), steps, readBetweenSteps: false, relu, out _);
            var actual = Run(gpu, steps, readBetweenSteps, relu, out var gpuBackward);
            // The GPU plan runs the pair fused: one BatchNorm+ReLU backward and no separate ReLU backward.
            if (relu)
            {
                Assert.Contains(gpuBackward, k => k.Contains("BatchNormReLU"));
                Assert.DoesNotContain(gpuBackward, k => k == "generic:ReLU");
            }
            // With the learning rate at zero every step's batch mean is the same m, so after n steps the statistic is
            // 0.9^n * r0 + (1 - 0.9^n) * m: a lost or skipped update leaves a different value.
            Assert.Contains(expected, v => Math.Abs(v) > 1e-3f);
            for (int i = 0; i < expected.Length; i++)
                Assert.True(Math.Abs(expected[i] - actual[i]) <= 1e-4f * (1f + Math.Abs(expected[i])),
                    $"[{i}]: cpu {expected[i]}, gpu {actual[i]} (readBetweenSteps={readBetweenSteps}, relu={relu})");
        }
    }

    /// <summary>
    /// A BatchNorm layer invalidates its running statistic right after updating it. While the step is recorded that must
    /// not run the recorded update: the plan's first step runs it, and the statistic took one update too many.
    /// </summary>
    [SkippableTheory]
    [InlineData(false, false, true)]
    [InlineData(false, true, true)]
    [InlineData(true, false, true)]
    [InlineData(true, true, true)]
    [InlineData(false, false, false)]
    [InlineData(false, true, false)]
    [InlineData(true, false, false)]
    [InlineData(true, true, false)]
    public void InvalidatingARecordedRunningStatistic_DoesNotRunItsUpdate(bool registered, bool unregister, bool doubles)
    {
        DirectGpuTensorEngine gpu;
        try { gpu = new DirectGpuTensorEngine(); }
        catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException or DllNotFoundException)
        {
            Skip.If(true, "No GPU engine: " + ex.GetType().Name);
            return;
        }
        using (gpu)
        {
            Skip.IfNot(gpu.IsGpuAvailable, "No GPU device.");
            if (doubles) UpdateOncePerStep<double>(gpu, registered, unregister);
            else UpdateOncePerStep<float>(gpu, registered, unregister);
        }
    }

    private static void UpdateOncePerStep<T>(DirectGpuTensorEngine engine, bool registered, bool unregister)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        T D(double value) => ops.FromDouble(value);
        var x = new Tensor<T>(new[] { D(1), D(2), D(3), D(4) }, new[] { 2, 2 });
        var w = new Tensor<T>(new[] { D(1), D(0), D(0), D(1) }, new[] { 2, 2 });
        var running = new Tensor<T>(new[] { D(10), D(20) }, new[] { 1, 2 });
        if (registered) engine.RegisterPersistentTensor(running, PersistentTensorRole.NormalizationParams);
        // Eager use first: the statistic is on the device when the step is recorded, as after a warm-up forward.
        RunningStatistics.UpdateInPlace(engine, running, new Tensor<T>(new[] { D(2), D(3) }, new[] { 1, 2 }), D(.5), D(.5));

        ICompiledTrainingPlan<T> plan;
        using (var scope = GraphMode.EnableTraining(new[] { x }))
        {
            var y = engine.TensorMatMul(x, w);
            RunningStatistics.UpdateInPlace(engine, running, engine.ReduceMean(y, new[] { 0 }, true), D(.5), D(.5));
            if (unregister) engine.UnregisterPersistentTensor(running);
            else engine.InvalidatePersistentTensor(running);
            engine.ReduceSum(engine.TensorMultiply(y, y), null);
            plan = scope.CompileTraining(new[] { w });
        }
        using (plan)
        {
            plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0f);
            double first = 6, second = 11.5;   // (10 + 2) / 2 and (20 + 3) / 2; the batch means are 2 and 3
            for (int step = 0; step < 4; step++)
            {
                plan.Step();
                first = (first + 2) / 2;
                second = (second + 3) / 2;
                Assert.Equal(first, ops.ToDouble(running[0, 0]), 5);
                Assert.Equal(second, ops.ToDouble(running[0, 1]), 5);
            }
        }
    }

    /// <summary>
    /// A graph capture that fails after its pre-pass runs the step again eagerly: the pre-pass's update of the running
    /// statistic must not count.
    /// </summary>
    [SkippableFact]
    public void FailedCapture_UpdatesTheRunningStatisticOnce()
    {
        DirectGpuTensorEngine engine;
        try { engine = new DirectGpuTensorEngine(); }
        catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException or DllNotFoundException)
        {
            Skip.If(true, "No GPU engine: " + ex.GetType().Name);
            return;
        }
        using (engine)
        {
            Skip.IfNot(engine.IsGpuAvailable && engine.GetBackend() is AiDotNet.Tensors.Engines.DirectGpu.IGpuGraphCapture { SupportsGraphCapture: true },
                "No graph capture.");
            var x = new Tensor<float>(new[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });
            var w = new Tensor<float>(new[] { 1f, 0f, 0f, 1f }, new[] { 2, 2 });
            var running = new Tensor<float>(new[] { 10f, 20f }, new[] { 1, 2 });
            ICompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(new[] { x }))
            {
                var y = engine.TensorMatMul(x, w);
                RunningStatistics.UpdateInPlace(engine, running, engine.ReduceMean(y, new[] { 0 }, true), .5f, .5f);
                engine.ReduceSum(engine.TensorMultiply(y, y), null);
                plan = scope.CompileTraining(new[] { w });
            }
            using (plan)
            {
                var compiled = (CompiledTrainingPlan<float>)plan;
                compiled.FailNextCaptureForTesting = true;
                plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0f);
                double first = 10, second = 20;
                for (int step = 0; step < 8; step++)
                {
                    plan.Step();
                    first = (first + 2) / 2;
                    second = (second + 3) / 2;
                    Assert.Equal(first, running[0, 0], 4);
                    Assert.Equal(second, running[0, 1], 4);
                }
                Assert.False(compiled.FailNextCaptureForTesting);   // a capture was tried, and failed
            }
        }
    }
}
