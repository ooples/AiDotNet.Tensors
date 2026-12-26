using System;
using System.Buffers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// End-to-end storage-contract coverage for compiled closures that retain raw arrays.
/// A closure must bind live storage or decline the optimization; retaining a logical
/// <c>GetDataArray()</c> materialization silently stale-reads inputs and drops writes
/// for pool-padded tensors and views.
/// </summary>
[Collection("CompilationGlobalState")]
public sealed class CompiledStorageContractFusionTests
{
    [Fact]
    public void DataflowFusion_PoolPaddedOperands_ReplayUsesLiveStorageAndGradients()
    {
        const int m = 2, k = 3, h = 128, n = 3;
        var input = PooledTensor(new[] { m, k }, 1.0f);
        var w1 = PooledTensor(new[] { k, h }, 1.0f);
        var w2 = PooledTensor(new[] { h, n }, 1.0f);
        AssertPoolPadded(input, w1, w2);

        var engine = new CpuEngine();
        var previousEngine = AiDotNetEngine.Current;
        // Save restores the thread's options and determinism override; SetCurrent(Current) would leave an override behind (#1221).
        var previousOptions = TensorCodecOptions.Save();
        TensorCodecOptions.SetCurrent(new TensorCodecOptions
        {
            EnableDataflowFusion = true,
            EnableBackwardGradientPooling = false,
        });
        AiDotNetEngine.Current = engine;

        try
        {
            var parameters = new[] { w1, w2 };
            CompiledTrainingPlan<float> plan;
            Tensor<float> output;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                var hidden = engine.ReLU(engine.TensorMatMul(input, w1));
                output = engine.TensorMatMul(hidden, w2);
                var loss = engine.ReduceSum(output, axes: null, keepDims: false);
                plan = scope.CompileTraining(parameters, loss);
            }

            using (plan)
            {
                Fill(w1, 2.0f); // mutate after closure construction
                var loss = plan.Step();

                Assert.Equal(4608.0f, loss[0], 3);
                Assert.NotNull(output.Grad);
                AssertAllClose(output.Grad!, 1.0f);
                Assert.Same(plan.Gradients[0], w1.Grad);
                Assert.Same(plan.Gradients[1], w2.Grad);
                AssertAllClose(plan.Gradients[0], 6.0f);
                AssertAllClose(plan.Gradients[1], 12.0f);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
            previousOptions.Dispose();
            TensorAllocator.Return(input);
            TensorAllocator.Return(w1);
            TensorAllocator.Return(w2);
        }
    }

    [Fact]
    public void DataflowFusion_OffsetParameterView_DeclinesAndFallbackUsesCorrectSlice()
    {
        const int m = 2, k = 3, h = 128, n = 3;
        var input = new Tensor<float>(new float[m * k], new[] { m, k });
        Fill(input, 1.0f);
        var backing = new float[k * h + 2];
        backing[0] = 12345.0f;
        backing[^1] = -12345.0f;
        var w1 = Tensor<float>.FromMemory(
            new Memory<float>(backing, 1, k * h), new[] { k, h });
        var w2 = new Tensor<float>(new float[h * n], new[] { h, n });
        Fill(w1, 2.0f);
        Fill(w2, 1.0f);
        Assert.Null(w1.GetLiveBackingArrayAllowingPaddingOrNull());

        var engine = new CpuEngine();
        var previousEngine = AiDotNetEngine.Current;
        // Save restores the thread's options and determinism override; SetCurrent(Current) would leave an override behind (#1221).
        var previousOptions = TensorCodecOptions.Save();
        TensorCodecOptions.SetCurrent(new TensorCodecOptions
        {
            EnableDataflowFusion = true,
            EnableBackwardGradientPooling = false,
        });
        AiDotNetEngine.Current = engine;

        try
        {
            var parameters = new[] { w1, w2 };
            CompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                var hidden = engine.ReLU(engine.TensorMatMul(input, w1));
                var output = engine.TensorMatMul(hidden, w2);
                var loss = engine.ReduceSum(output, axes: null, keepDims: false);
                plan = scope.CompileTraining(parameters, loss);
            }

            using (plan)
            {
                Assert.Equal(4608.0f, plan.Step()[0], 3);
                AssertAllClose(plan.Gradients[0], 6.0f);
            }

            Assert.Equal(12345.0f, backing[0]);
            Assert.Equal(-12345.0f, backing[^1]);
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
            previousOptions.Dispose();
        }
    }

    [Fact]
    public void AnalyticMatMulLoss_PoolPaddedReplay_WritesLiveLossAndGradients()
    {
        const int m = 3, k = 5, n = 7;
        var input = PooledTensor(new[] { m, k }, 1.0f);
        var weight = PooledTensor(new[] { k, n }, 1.0f);
        AssertPoolPadded(input, weight);

        var engine = new CpuEngine();
        var previousEngine = AiDotNetEngine.Current;
        string? previousAnalytic = Environment.GetEnvironmentVariable("AIDOTNET_ANALYTIC_FORWARD");
        Environment.SetEnvironmentVariable("AIDOTNET_ANALYTIC_FORWARD", "1");
        AiDotNetEngine.Current = engine;

        try
        {
            var parameters = new[] { weight };
            CompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                var output = engine.TensorMatMul(input, weight);
                var loss = engine.ReduceSum(output, axes: null, keepDims: false);
                plan = scope.CompileTraining(parameters, loss);
            }

            using (plan)
            {
                Fill(weight, 2.0f);
                Assert.Equal(210.0f, plan.Step()[0], 3);
                AssertAllClose(plan.Gradients[0], 3.0f);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
            Environment.SetEnvironmentVariable("AIDOTNET_ANALYTIC_FORWARD", previousAnalytic);
            TensorAllocator.Return(input);
            TensorAllocator.Return(weight);
        }
    }

    [Fact]
    public void SlicePrefixFusion_PoolPaddedReplay_WritesLiveLossAndGradientPrefix()
    {
        const int m = 2, k = 3, nFull = 5, nUsed = 2;
        var input = PooledTensor(new[] { m, k }, 1.0f);
        var weight = PooledTensor(new[] { k, nFull }, 1.0f);
        AssertPoolPadded(input, weight);

        var engine = new CpuEngine();
        var previousEngine = AiDotNetEngine.Current;
        // Save restores the thread's options and determinism override; SetCurrent(Current) would leave an override behind (#1221).
        var previousOptions = TensorCodecOptions.Save();
        string? previousSlice = Environment.GetEnvironmentVariable("AIDOTNET_SLICE_PREFIX_FUSION");
        Environment.SetEnvironmentVariable("AIDOTNET_SLICE_PREFIX_FUSION", "1");
        TensorCodecOptions.SetCurrent(new TensorCodecOptions { EnableBackwardGradientPooling = false });
        AiDotNetEngine.Current = engine;

        try
        {
            var parameters = new[] { weight };
            CompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                var full = engine.TensorMatMul(input, weight);
                var prefix = engine.TensorSlice(full, new[] { 0, 0 }, new[] { m, nUsed });
                var loss = engine.ReduceSum(prefix, axes: null, keepDims: false);
                plan = scope.CompileTraining(parameters, loss);
            }

            using (plan)
            {
                Fill(weight, 2.0f);
                Assert.Equal(24.0f, plan.Step()[0], 3);
                var gradient = plan.Gradients[0].AsSpan();
                for (int row = 0; row < k; row++)
                for (int col = 0; col < nFull; col++)
                    Assert.Equal(col < nUsed ? 2.0f : 0.0f, gradient[row * nFull + col], 3);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
            previousOptions.Dispose();
            Environment.SetEnvironmentVariable("AIDOTNET_SLICE_PREFIX_FUSION", previousSlice);
            TensorAllocator.Return(input);
            TensorAllocator.Return(weight);
        }
    }

    [Fact]
    public void CrossLayerMatMulFusion_PoolPaddedReplay_WritesLiveLossAndGradients()
    {
        const int m = 2, k = 3, h = 4, n = 5;
        var input = PooledTensor(new[] { m, k }, 1.0f);
        var w1 = PooledTensor(new[] { k, h }, 1.0f);
        var w2 = PooledTensor(new[] { h, n }, 1.0f);
        AssertPoolPadded(input, w1, w2);

        var engine = new CpuEngine();
        var previousEngine = AiDotNetEngine.Current;
        // Save restores the thread's options and determinism override; SetCurrent(Current) would leave an override behind (#1221).
        var previousOptions = TensorCodecOptions.Save();
        string? previousCross = Environment.GetEnvironmentVariable("AIDOTNET_CROSS_LAYER_FUSION");
        Environment.SetEnvironmentVariable("AIDOTNET_CROSS_LAYER_FUSION", "1");
        TensorCodecOptions.SetCurrent(new TensorCodecOptions
        {
            EnableDataflowFusion = true,
            EnableBackwardGradientPooling = false,
        });
        AiDotNetEngine.Current = engine;

        try
        {
            var parameters = new[] { w1, w2 };
            CompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                var hidden = engine.TensorMatMul(input, w1);
                var output = engine.TensorMatMul(hidden, w2);
                var loss = engine.ReduceMean(output, axes: null, keepDims: false);
                plan = scope.CompileTraining(parameters, loss);
            }

            using (plan)
            {
                Fill(w1, 2.0f);
                Assert.Equal(24.0f, plan.Step()[0], 3);
                AssertAllClose(plan.Gradients[0], 1.0f);
                AssertAllClose(plan.Gradients[1], 1.2f);
            }
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
            previousOptions.Dispose();
            Environment.SetEnvironmentVariable("AIDOTNET_CROSS_LAYER_FUSION", previousCross);
            TensorAllocator.Return(input);
            TensorAllocator.Return(w1);
            TensorAllocator.Return(w2);
        }
    }

    public enum Chain
    {
        Single,
        Adjacent,
        Mixed,
        Overlap,
        SharedWeight,
        Disabled,
    }

    // Every block has a hidden width large enough to exercise the real fused kernel.
    // These checks use closed-form derivatives, so matching mistakes in pooled and
    // unpooled execution cannot make the test pass.
    [Theory]
    [InlineData(false, Chain.Single)]
    [InlineData(true, Chain.Single)]
    [InlineData(false, Chain.Adjacent)]
    [InlineData(true, Chain.Adjacent)]
    [InlineData(true, Chain.Mixed)]
    [InlineData(true, Chain.Overlap)]
    [InlineData(true, Chain.SharedWeight)]
    [InlineData(true, Chain.Disabled)]
    public void DataflowFusion_ReplaysInGraphOrderAndPreservesEveryGradient(bool pool, Chain chain)
    {
        const int rows = 2, width = 2, hidden = 128;
        var engine = new CpuEngine();
        var previousEngine = AiDotNetEngine.Current;
        using var restore = TensorCodecOptions.Save();
        string? previousCross = Environment.GetEnvironmentVariable("AIDOTNET_CROSS_LAYER_FUSION");
        string? previousPool = Environment.GetEnvironmentVariable("AIDOTNET_COMPILED_GRAD_POOL");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_COMPILED_GRAD_POOL", null);
            Environment.SetEnvironmentVariable("AIDOTNET_CROSS_LAYER_FUSION", chain is Chain.Mixed or Chain.Overlap ? "1" : "0");
            TensorCodecOptions.SetCurrent(new TensorCodecOptions
            {
                EnableDataflowFusion = chain != Chain.Disabled,
                EnableBackwardGradientPooling = pool,
            });
            AiDotNetEngine.Current = engine;

            var p = Tensor<float>.CreateDefault(new[] { rows, width }, 1f);
            var a = Tensor<float>.CreateDefault(new[] { width, hidden }, 1f / width);
            var b = Tensor<float>.CreateDefault(new[] { hidden, width }, 1f / hidden);
            var c = chain == Chain.SharedWeight ? a : Tensor<float>.CreateDefault(new[] { width, hidden }, 1f / width);
            var d = Tensor<float>.CreateDefault(new[] { hidden, width }, 1f / hidden);
            bool single = chain is Chain.Single or Chain.Disabled;
            var parameters = single ? new[] { p, a, b } : chain == Chain.SharedWeight ? new[] { p, a, b, d } : new[] { p, a, b, c, d };
            CompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                // dp needs the first fused group's backward result before the scale's backward runs.
                var scaled = engine.TensorMultiplyScalar(p, 2f);
                var y = engine.TensorMatMul(engine.ReLU(engine.TensorMatMul(scaled, a)), b);
                if (chain == Chain.Mixed)
                {
                    // The pair detector discovers this later group before the earlier triple.
                    y = engine.TensorMatMul(engine.TensorMatMul(engine.TensorMultiplyScalar(y, 0.5f), c), d);
                }
                else if (!single)
                {
                    // With cross-layer fusion, the middle two matmuls form a pair.
                    // Neither overlapping activation triple may also claim those steps.
                    y = engine.TensorMatMul(engine.ReLU(engine.TensorMatMul(y, c)), d);
                }
                var loss = engine.ReduceSum(y, axes: null, keepDims: false);
                plan = scope.CompileTraining(parameters, loss);
            }

            using (plan)
            {
                int groups = chain switch
                {
                    Chain.Disabled or Chain.SharedWeight => 0,
                    Chain.Single or Chain.Overlap => 1,
                    _ => 2
                };
                Assert.Equal(groups, plan.FusedMatMulCount);
                for (int step = 1; step <= 3; step++)
                {
                    Fill(p, step);
                    // The averaging matrices preserve a constant row in each block.
                    float scale = chain == Chain.Mixed ? 1f : 2f;
                    float value = scale * step;
                    Assert.Equal(rows * width * value, plan.Step()[0], 4);
                    AssertAllClose(plan.Gradients[0], scale);
                    float upstream = rows * width * value / hidden;
                    AssertAllClose(plan.Gradients[1], chain == Chain.SharedWeight ? 2 * upstream : upstream);
                    AssertAllClose(plan.Gradients[2], rows * value);
                    if (!single)
                    {
                        if (chain != Chain.SharedWeight) AssertAllClose(plan.Gradients[3], upstream);
                        AssertAllClose(plan.Gradients[parameters.Length - 1], rows * value);
                    }
                }
            }
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
            Environment.SetEnvironmentVariable("AIDOTNET_CROSS_LAYER_FUSION", previousCross);
            Environment.SetEnvironmentVariable("AIDOTNET_COMPILED_GRAD_POOL", previousPool);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PooledFusion_BackpropagatesIntoAConstantBranchOnlyForRequestedInputs(bool inputGradients)
    {
        var previousEngine = AiDotNetEngine.Current;
        bool? previousRequest = CompiledTrainingPlan<float>.CompiledInputGradientsForTests;
        using var restore = TensorCodecOptions.Save();
        try
        {
            var engine = new CpuEngine();
            AiDotNetEngine.Current = engine;
            TensorCodecOptions.SetCurrent(new TensorCodecOptions
            {
                EnableDataflowFusion = true,
                EnableBackwardGradientPooling = true,
            });
            CompiledTrainingPlan<float>.CompiledInputGradientsForTests = inputGradients;
            var x = Tensor<float>.CreateDefault(new[] { 2, 2 }, 3f);
            var a = Tensor<float>.CreateDefault(new[] { 2, 128 }, 0.5f);
            var b = Tensor<float>.CreateDefault(new[] { 128, 2 }, 1f / 128);
            var weights = new[] { Tensor<float>.CreateDefault(new[] { 2, 2 }, 2f) };
            CompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(weights))
            {
                var y = engine.TensorMatMul(engine.ReLU(engine.TensorMatMul(x, a)), b);
                var loss = engine.ReduceSum(engine.TensorMultiply(y, weights[0]), axes: null, keepDims: false);
                plan = scope.CompileTraining(weights, loss);
            }
            using (plan)
            {
                Assert.Equal(1, plan.FusedMatMulCount);
                for (int step = 1; step <= 3; step++)
                {
                    Fill(x, step);
                    Assert.Equal(8f * step, plan.Step()[0], 4);
                    AssertAllClose(plan.Gradients[0], step);
                    if (inputGradients)
                    {
                        Assert.NotNull(x.Grad);
                        AssertAllClose(x.Grad!, 2f);
                    }
                    else Assert.Null(x.Grad);
                }
            }
        }
        finally
        {
            CompiledTrainingPlan<float>.CompiledInputGradientsForTests = previousRequest;
            AiDotNetEngine.Current = previousEngine;
        }
    }

    [Theory]
    [InlineData(false, "pair")]
    [InlineData(true, "pair")]
    [InlineData(false, "relu")]
    [InlineData(true, "relu")]
    [InlineData(false, "second")]
    [InlineData(true, "second")]
    [InlineData(false, "analytic")]
    [InlineData(true, "analytic")]
    public void CachedWeights_RefreshWhenAnEarlierActionProducesThem(bool pool, string producer)
    {
        var previousEngine = AiDotNetEngine.Current;
        using var restore = TensorCodecOptions.Save();
        string? previousCross = Environment.GetEnvironmentVariable("AIDOTNET_CROSS_LAYER_FUSION");
        string? previousAnalytic = Environment.GetEnvironmentVariable("AIDOTNET_ANALYTIC_FORWARD");
        string? previousPool = Environment.GetEnvironmentVariable("AIDOTNET_COMPILED_GRAD_POOL");
        try
        {
            Environment.SetEnvironmentVariable("AIDOTNET_CROSS_LAYER_FUSION", "1");
            Environment.SetEnvironmentVariable("AIDOTNET_ANALYTIC_FORWARD", producer == "analytic" ? "1" : "0");
            Environment.SetEnvironmentVariable("AIDOTNET_COMPILED_GRAD_POOL", null);
            TensorCodecOptions.SetCurrent(new TensorCodecOptions
            {
                EnableDataflowFusion = true,
                EnableBackwardGradientPooling = pool,
            });
            var engine = new CpuEngine();
            AiDotNetEngine.Current = engine;
            int hidden = producer == "relu" ? 128 : 2;
            using var x = Tensor<float>.CreateDefault(new[] { 2, 2 }, 1f);
            using var p = Tensor<float>.CreateDefault(new[] { 2, 2 }, 1f);
            using var a = Tensor<float>.CreateDefault(new[] { 2, hidden }, 0.5f);
            using var b = Tensor<float>.CreateDefault(new[] { hidden, 2 }, 1f / hidden);
            using var w = Tensor<float>.CreateDefault(new[] { 2, 2 }, 0.5f);
            var parameters = new[] { x, p, a, b, w };
            CompiledTrainingPlan<float> plan;
            using (var scope = GraphMode.EnableTraining(parameters))
            {
                // The weight comes from a specialized op, a fused pair or a fused triple.
                // Its live storage changes on replay without any external parameter write.
                Tensor<float> derived;
                if (producer == "second") derived = engine.ReLU(p);
                else
                {
                    var first = engine.TensorMatMul(p, a);
                    derived = engine.TensorMatMul(producer == "relu" ? engine.ReLU(first) : first, b);
                }
                var output = producer switch
                {
                    "second" => engine.TensorMatMul(engine.TensorMatMul(x, w), derived),
                    "analytic" => engine.TensorMatMul(x, derived),
                    _ => engine.TensorMatMul(engine.TensorMatMul(x, derived), w),
                };
                var loss = engine.ReduceSum(output, axes: null, keepDims: false);
                plan = scope.CompileTraining(parameters, loss);
            }
            using (plan)
            {
                Assert.Equal(producer is "pair" or "relu" ? 2 : 1, plan.FusedMatMulCount);
                for (int step = 1; step <= 3; step++)
                {
                    p.Fill(step);
                    Assert.Equal(8f * step, plan.Step()[0], 4);
                    var gradients = plan.Gradients;
                    AssertAllClose(gradients[0], 2f * step);
                    AssertAllClose(gradients[1], 2f);
                    AssertAllClose(gradients[2], producer == "second" ? 0f : 8f * step / hidden);
                    AssertAllClose(gradients[3], producer == "second" ? 0f : 4f * step);
                    AssertAllClose(gradients[4], producer == "analytic" ? 0f : 4f * step);
                }
            }
        }
        finally
        {
            AiDotNetEngine.Current = previousEngine;
            Environment.SetEnvironmentVariable("AIDOTNET_CROSS_LAYER_FUSION", previousCross);
            Environment.SetEnvironmentVariable("AIDOTNET_ANALYTIC_FORWARD", previousAnalytic);
            Environment.SetEnvironmentVariable("AIDOTNET_COMPILED_GRAD_POOL", previousPool);
        }
    }

    private static Tensor<float> PooledTensor(int[] shape, float value)
    {
        int length = 1;
        for (int i = 0; i < shape.Length; i++) length *= shape[i];
        var backing = ArrayPool<float>.Shared.Rent(length);
        Array.Clear(backing, 0, backing.Length);
        var tensor = Tensor<float>.FromPooledMemory(
            new Memory<float>(backing, 0, length), shape, backing);
        Fill(tensor, value);
        return tensor;
    }

    private static void Fill(Tensor<float> tensor, float value)
    {
        var span = tensor.AsWritableSpan();
        for (int i = 0; i < span.Length; i++) span[i] = value;
    }

    private static void AssertPoolPadded(params Tensor<float>[] tensors)
    {
        foreach (var tensor in tensors)
        {
            var live = tensor.GetLiveBackingArrayAllowingPaddingOrNull();
            Assert.NotNull(live);
            Assert.True(live!.Length > tensor.Length,
                $"Test shape [{string.Join(",", tensor._shape)}] did not receive padded storage.");
        }
    }

    private static void AssertAllClose(Tensor<float> tensor, float expected)
    {
        var span = tensor.AsSpan();
        for (int i = 0; i < span.Length; i++)
            Assert.True(MathF.Abs(span[i] - expected) <= 1e-3f,
                $"Gradient[{i}] was {span[i]:R}; expected {expected:R}.");
    }
}
