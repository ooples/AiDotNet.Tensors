using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

/// <summary>
/// The CPU fused distillation losses save a state object that holds both their configuration (temperature, weight,
/// target indices) and per-row statistics they rewrite every step. A closure objective that uses them must stay
/// signable, so a compiled plan can replay the next step, and must still tell configurations apart.
/// </summary>
public class DistillationLossSignatureTests
{
    private static Tensor<T> Filled<T>(int rows, int cols, int seed, Func<double, T> convert)
    {
        var rng = RandomHelper.CreateSeededRandom(seed);
        var t = new Tensor<T>(new[] { rows, cols });
        for (int i = 0; i < rows * cols; i++) t.SetFlat(i, convert(rng.NextDouble() - 0.5));
        return t;
    }

    private static ObjectiveSignature Probe<T>(Func<Tensor<T>> objective, Tensor<T>[] parameters)
    {
        using var scope = GraphMode.EnableProbe();
        objective();
        return ObjectiveSignature.Build(scope.Nodes, parameters, out _);
    }

    private static void FullLossIsSignableAndKeysOnTemperature<T>(Func<double, T> convert)
    {
        var engine = new CpuEngine();
        var w = Filled(4, 3, 1, convert);
        Tensor<T> Loss(int seed, double temperature) => engine.TensorDistillationKlCrossEntropy(
            engine.TensorMatMul(Filled(5, 4, seed, convert), w), Filled(5, 3, seed + 100, convert),
            null, null, temperature, 0.0);

        var first = Probe(() => Loss(2, 2.0), new[] { w });
        var second = Probe(() => Loss(3, 2.0), new[] { w });
        var hotter = Probe(() => Loss(3, 4.0), new[] { w });

        Assert.True(first.Signable, first.UnsignableReason);
        Assert.Equal(first, second);
        Assert.NotEqual(first, hotter);
    }

    private static void SparseLossIsSignableAndKeysOnAlpha<T>(Func<double, T> convert)
    {
        var engine = new CpuEngine();
        var w = Filled(4, 6, 1, convert);
        // The teacher's top-K is data, computed before the objective as a training step would receive it.
        (Tensor<T> Top, Tensor<int> Indices) Teacher(int seed)
        {
            var top = engine.TensorTopK(engine.TensorSoftmax(Filled(5, 6, seed + 100, convert), 1), 2, 1, out var indices);
            return (top, indices);
        }

        var teachers = new[] { Teacher(2), Teacher(3) };
        Tensor<T> Loss(int seed, double alpha)
        {
            var (top, indices) = teachers[seed - 2];
            var labels = new Tensor<int>(new[] { 0, 1, 2, 3, 4 }, new[] { 5 });
            return engine.TensorSparseTopKTailDistillationLoss(
                engine.TensorMatMul(Filled(5, 4, seed, convert), w), top, indices, null, labels, 1.5, alpha);
        }

        var first = Probe(() => Loss(2, 0.25), new[] { w });
        var second = Probe(() => Loss(3, 0.25), new[] { w });
        var other = Probe(() => Loss(3, 0.5), new[] { w });

        Assert.True(first.Signable, first.UnsignableReason);
        Assert.Equal(first, second);
        Assert.NotEqual(first, other);
    }

    [Fact]
    public void Full_distillation_loss_in_double_is_signable_and_keys_on_temperature()
        => FullLossIsSignableAndKeysOnTemperature(v => v);

    [Fact]
    public void Full_distillation_loss_in_float_is_signable_and_keys_on_temperature()
        => FullLossIsSignableAndKeysOnTemperature(v => (float)v);

    [Fact]
    public void Sparse_distillation_loss_in_double_is_signable_and_keys_on_alpha()
        => SparseLossIsSignableAndKeysOnAlpha(v => v);

    [Fact]
    public void Sparse_distillation_loss_in_float_is_signable_and_keys_on_alpha()
        => SparseLossIsSignableAndKeysOnAlpha(v => (float)v);
}
