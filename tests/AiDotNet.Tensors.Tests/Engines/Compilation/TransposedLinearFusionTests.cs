// Copyright (c) CrowdTrainer LLC. All rights reserved.

using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

[Collection("CompiledTrainingPlanSerial")]
public class TransposedLinearFusionTests
{
    [Fact]
    public void SquareProjection_UsesWeightRowsOnReplay()
    {
        CheckProjection<double>([2, -1], [1, 3, 4, -2], [.5, -1], [-.5, 9]);
        CheckProjection<float>([2, -1], [1, 3, 4, -2], [.5f, -1], [-.5f, 9]);
    }

    [Fact]
    public void RectangularProjection_ConsumesTheInputWidth()
    {
        CheckProjection<double>([2, -1, 3], [1, 3, 7, 4, -2, 2], [.5, -1], [20.5, 15]);
        CheckProjection<float>([2, -1, 3], [1, 3, 7, 4, -2, 2], [.5f, -1], [20.5f, 15]);
    }

    private static void CheckProjection<T>(T[] input, T[] weights, T[] bias, T[] expected)
    {
        var engine = new CpuEngine();
        var x = new Tensor<T>(input, [1, input.Length]);
        var w = new Tensor<T>(weights, [bias.Length, input.Length]);
        var b = new Tensor<T>(bias, [bias.Length]);
        Tensor<T> Forward(Tensor<T> row) => engine.TensorAdd(engine.TensorMatMulTransposed(row, w), b);

        Assert.Equal(expected, Forward(x).ToArray());
        using var cache = new CompiledModelCache<T>();
        var plan = cache.GetOrCompileInference(x, Forward);
        Assert.Equal(expected, plan.Execute().ToArray());

        // Rebind a same-shaped input. The zero row must return exactly the bias.
        var zeros = new Tensor<T>(new int[] { 1, input.Length });
        Assert.Same(plan, cache.GetOrCompileInference(zeros, Forward));
        Assert.Equal(bias, plan.Execute().ToArray());
    }

    [Fact]
    public void Training_UsesTransposedForwardAndStoredLayoutGradients()
    {
        var engine = new CpuEngine();
        var x = new Tensor<double>(new double[] { 2, -1 }, [1, 2]);
        var w = new Tensor<double>(new double[] { 1, 3, 4, -2 }, [2, 2]);
        var b = new Tensor<double>(new double[] { .5, -1 }, [2]);

        using var cache = new CompiledModelCache<double>();
        var plan = cache.GetOrCompileTraining([1, 2], () =>
        {
            var y = engine.TensorAdd(engine.TensorMatMulTransposed(x, w), b);
            return engine.ReduceSum(engine.TensorMultiply(y, y), null);
        }, [w, b]);

        // y = [-0.5, 9], so dW = (2y)^T x and db = 2y.
        Assert.Equal(new double[] { 81.25 }, plan.Step().ToArray());
        Assert.Equal(new double[] { -2, 1, 36, -18 }, plan.Gradients[0].ToArray());
        Assert.Equal(new double[] { -1, 18 }, plan.Gradients[1].ToArray());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SparseProjection_PreservesStoredOrientation(bool masked)
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { 2, -1 }, [1, 2]);
        var w = new Tensor<float>(new float[] { 1, 3, 4, -2 }, [2, 2]);
        var mask = new Tensor<float>(new float[] { 0, 1, 0, 0 }, [2, 2]);
        var sparse = new Tensor<float>(new float[] { 0, 3, 0, 0 }, [2, 2]);
        using var cache = new CompiledModelCache<float>();
        var plan = cache.GetOrCompileInference(x, row => engine.TensorMatMulTransposed(
            row, masked ? engine.TensorMultiply(w, mask) : sparse));
        Assert.Equal(new float[] { -3, 0 }, plan.Execute().ToArray());
    }

    [Theory]
    [InlineData(true, 10.5f, -3f)]
    [InlineData(false, 12f, -2f)]
    public void LoRAProjection_PreservesBothWeightLayouts(bool transposeA, float first, float second)
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { 2, -1 }, [1, 2]);
        var a = new Tensor<float>(new float[] { 1, 3, 4, -2 }, [2, 2]);
        var b = new Tensor<float>(new float[] { 3, 2, 1, -1 }, [2, 2]);
        var baseline = new Tensor<float>(new float[] { 7, 3 }, [1, 2]);
        using var cache = new CompiledModelCache<float>();
        var plan = cache.GetOrCompileInference(x, row =>
        {
            var hidden = transposeA ? engine.TensorMatMulTransposed(row, a) : engine.TensorMatMul(row, a);
            var delta = transposeA ? engine.TensorMatMul(hidden, b) : engine.TensorMatMulTransposed(hidden, b);
            return engine.TensorAdd(baseline, engine.TensorMultiplyScalar(delta, .5f));
        });
        Assert.Equal(new float[] { first, second }, plan.Execute().ToArray());
    }

    [Fact]
    public void StandardProjection_RetainsFusedStep()
    {
        var engine = new CpuEngine();
        var x = new Tensor<float>(new float[] { 2, -1 }, [1, 2]);
        var w = new Tensor<float>(new float[] { 1, 3, 4, -2 }, [2, 2]);
        var b = new Tensor<float>(new float[] { .5f, -1 }, [2]);
        using var cache = new CompiledModelCache<float>();
        var plan = cache.GetOrCompileInference(x, row => engine.TensorAdd(engine.TensorMatMul(row, w), b));
        Assert.Equal(1, plan.StepCount);
        Assert.Equal(new float[] { -1.5f, 7 }, plan.Execute().ToArray());
    }
}
