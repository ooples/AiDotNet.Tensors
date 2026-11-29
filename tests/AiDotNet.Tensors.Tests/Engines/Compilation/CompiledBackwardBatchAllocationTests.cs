#if NET5_0_OR_GREATER
using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

// Three specialized backwards that rented a result or product tensor every step and handed it back: a softmax over the
// last axis, the bias gradient of a dense layer's [rows, C] + [C] add (column sums of dY), and a product whose operand is
// used twice (h * h), which adds into a shared gradient. Each now writes into the plan's gradient buffers. Over a long
// steady-state window none may allocate more than a small fraction of one activation per step, and each gradient must
// match the eager tape's.
[Collection("CompilationGlobalState")]
public sealed class CompiledBackwardBatchAllocationTests : IDisposable
{
    private readonly IEngine _priorEngine = AiDotNetEngine.Current;
    private readonly ITestOutputHelper _output;

    public CompiledBackwardBatchAllocationTests(ITestOutputHelper output)
    {
        _output = output;
        AiDotNetEngine.Current = new CpuEngine();
    }

    public void Dispose() => AiDotNetEngine.Current = _priorEngine;

    private const int Rows = 128, Cols = 512, Depth = 4;
    private const long ActivationBytes = (long)Rows * Cols * sizeof(float);

    public static TheoryData<string> Ops() => new() { "softmax", "denseBias", "square" };

    private static Tensor<float> Forward(CpuEngine e, string op, Tensor<float> x, Tensor<float> w, Tensor<float> bias)
    {
        // The op is applied Depth times in a row, so a per-step temporary each instance used to rent stands well clear
        // of the plan's fixed per-step bookkeeping.
        var h = e.TensorMultiply(x, w);
        for (int i = 0; i < Depth; i++)
        {
            h = op switch
            {
                "softmax" => e.Softmax(h, -1),
                "denseBias" => e.TensorBroadcastAdd(h, bias),
                _ => e.TensorMultiplyScalar(e.TensorMultiply(h, h), 0.5f),
            };
        }
        return h;
    }

    private static (Tensor<float> X, Tensor<float> W, Tensor<float> Bias) Inputs()
    {
        var rng = new Random(5);
        var x = new Tensor<float>(new[] { Rows, Cols });
        var w = new Tensor<float>(new[] { Rows, Cols });
        var bias = new Tensor<float>(new[] { Cols });
        for (int i = 0; i < x.Length; i++) x[i] = (float)(rng.NextDouble() * 2 - 1);
        for (int i = 0; i < w.Length; i++) w[i] = (float)(rng.NextDouble() + .5);
        for (int i = 0; i < bias.Length; i++) bias[i] = (float)(rng.NextDouble() - .5);
        return (x, w, bias);
    }

    // Only the dense-bias graph reads the bias.
    private static Tensor<float>[] Parameters(string op, Tensor<float> x, Tensor<float> w, Tensor<float> bias)
        => op == "denseBias" ? new[] { x, w, bias } : new[] { x, w };

    private static ICompiledTrainingPlan<float> Compile(string op, Tensor<float> x, Tensor<float> w, Tensor<float> bias)
    {
        var e = new CpuEngine();
        var parameters = Parameters(op, x, w, bias);
        using var scope = GraphMode.EnableTraining(parameters);
        var y = Forward(e, op, x, w, bias);
        var loss = e.ReduceSum(e.TensorMultiply(y, y), null);
        return scope.CompileTraining(parameters, loss);
    }

    [Theory]
    [MemberData(nameof(Ops))]
    public void CompiledBackwardStep_AllocatesNoActivationSizedTemporary(string op)
    {
        var (x, w, bias) = Inputs();
        using var plan = Compile(op, x, w, bias);
        plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0);
        for (int i = 0; i < 64; i++) plan.Step();
        var first = new[] { plan.Gradients[0].ToArray(), plan.Gradients[1].ToArray() };
        const int Steps = 2000;
        long before = GC.GetTotalAllocatedBytes(true);
        for (int i = 0; i < Steps; i++) plan.Step();
        long perStep = (GC.GetTotalAllocatedBytes(true) - before) / Steps;
        _output.WriteLine($"{op}: {perStep} B/step");
        // Learning rate 0: every step sees the same inputs, so a handed-back buffer leaking into a gradient would change it.
        for (int g = 0; g < 2; g++)
            Assert.Equal(first[g], plan.Gradients[g].ToArray());
        // Before these specializations each instance's rented temporary cost about 2 KB of wrappers a step (softmax
        // 3.8 KB, dense bias 6.5 KB, square 4.2 KB with one instance); the plan's own bookkeeping is under 2 KB.
        Assert.True(perStep < 4096,
            $"{op}: a compiled training step allocated {perStep} B; one activation is {ActivationBytes} B");
    }

    [Theory]
    [MemberData(nameof(Ops))]
    public void CompiledBackward_MatchesTheEagerTape(string op)
    {
        var (x, w, bias) = Inputs();
        float[][] eager;
        var e = new CpuEngine();
        using (var tape = new GradientTape<float>())
        {
            var y = Forward(e, op, x, w, bias);
            var loss = e.ReduceSum(e.TensorMultiply(y, y), null);
            var parameters = Parameters(op, x, w, bias);
            var grads = tape.ComputeGradients(loss, parameters);
            eager = Array.ConvertAll(parameters, p => grads[p].ToArray());
        }

        using var plan = Compile(op, x, w, bias);
        plan.ConfigureOptimizer(OptimizerType.SGD, learningRate: 0);
        plan.Step();
        for (int g = 0; g < eager.Length; g++)
        {
            var compiled = plan.Gradients[g].ToArray();
            Assert.Equal(eager[g].Length, compiled.Length);
            for (int i = 0; i < compiled.Length; i++)
                Assert.True(Math.Abs(eager[g][i] - compiled[i]) <= 1e-4f * (1f + Math.Abs(eager[g][i])),
                    $"{op} gradient {g}[{i}]: eager {eager[g][i]}, compiled {compiled[i]}");
        }
    }
}
#endif
