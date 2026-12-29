using System;
using System.Linq;
using System.Runtime.CompilerServices;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Export;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Export;

[Collection("CompilationGlobalState")]
public sealed class ProgramLifetimeTests
{
    private static void Collect()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (WeakReference Temporary, Tensor<float> Output) FirstTwoSteps(Tensor<float> x)
    {
        var e = AiDotNetEngine.Current;
        var temporary = e.TensorMultiplyScalar(x, 2f);
        return (new WeakReference(temporary), e.TensorAddScalar(temporary, 1f));
    }

    private static Tensor<float> ThreeSteps(Tensor<float> x)
    {
        var (temporary, output) = FirstTwoSteps(x);
        if (AiDotNetEngine.Current is TracingEngine)
        {
            Collect();
            Assert.False(temporary.IsAlive);
        }
        return AiDotNetEngine.Current.TensorAddScalar(output, 3f);
    }

    private sealed class ReplayProbe : CpuEngine
    {
        private WeakReference? _temporary;
        internal bool Checked { get; private set; }

        public override Tensor<T> TensorMultiplyScalar<T>(Tensor<T> tensor, T scalar)
        {
            var result = base.TensorMultiplyScalar(tensor, scalar);
            _temporary = new WeakReference(result);
            return result;
        }

        public override Tensor<T> TensorAddScalar<T>(Tensor<T> tensor, T scalar)
        {
            if (_temporary is not null && !ReferenceEquals(tensor, _temporary.Target))
            {
                Collect();
                Assert.False(_temporary.IsAlive);
                Checked = true;
            }
            return base.TensorAddScalar(tensor, scalar);
        }
    }

    [Fact]
    public void TraceAndReplayCanCollectDeadIntermediatesBeforeTheLastCall()
    {
        using var cpu = AiDotNetEngine.PushThreadEngine(new CpuEngine());
        using var x = new Tensor<float>(new[] { 1f, 2f }, new[] { 1, 2 });
        var program = TensorProgram.Trace(ThreeSteps, x);
        using var alternate = new Tensor<float>(new[] { 7f, -4f }, new[] { 1, 2 });
        var probe = new ReplayProbe();
        using var actual = Assert.Single(program.Run(probe, new[] { alternate }));
        Assert.True(probe.Checked);
        Assert.Equal(new[] { 18f, -4f }, actual.ToArray());
    }

    [Fact]
    public void LastUseRetainsLiveParametersAliasesViewsAndRepeatedOutputs()
    {
        using var cpu = AiDotNetEngine.PushThreadEngine(new CpuEngine());
        using var x = new Tensor<float>(new[] { 2f, 4f }, new[] { 1, 2 });
        using var weight = new Tensor<float>(new[] { 3f, -1f }, new[] { 1, 2 });
        var program = TensorProgram.Trace<float>(inputs =>
        {
            var engine = AiDotNetEngine.Current;
            var shared = engine.TensorMultiply(inputs[0], weight);
            var view = engine.Reshape(shared, new[] { 2, 1 });
            var accumulator = engine.TensorAddScalar(shared, 2f);
            var alias = accumulator;
            engine.TensorAddInPlace(accumulator, inputs[0]);
            var joined = engine.TensorConcatenate(new[] { shared, alias, shared }, 1);
            return new[] { view, alias, joined, alias };
        }, new[] { x }, new TraceOptions { Parameters = new object[] { weight }, InferDynamicDimensions = false });
        Assert.Same(weight, Assert.Single(program.GetParameters<float>()));
        weight[0, 0] = -2f;
        Collect();
        using var second = new Tensor<float>(new[] { 1f, 5f }, new[] { 1, 2 });
        var results = program.Run(new[] { second });
        using var view = results[0];
        using var alias = results[1];
        using var joined = results[2];
        Assert.Same(alias, results[3]);
        Collect();
        Assert.Equal(new[] { -2f, -5f }, view.ToArray());
        Assert.Equal(new[] { 1f, 2f }, alias.ToArray());
        Assert.Equal(new[] { -2f, -5f, 1f, 2f, -2f, -5f }, joined.ToArray());
        Assert.Equal(new[] { 1f, 5f }, second.ToArray());
    }

    [Fact]
    public void DisposedConstantsAreSnapshottedAndGradientsSurviveForcedCollection()
    {
        using var cpu = AiDotNetEngine.PushThreadEngine(new CpuEngine());
        using var x = new Tensor<float>(new[] { 1f, 2f }, new[] { 1, 2 });
        using var weight = new Tensor<float>(new[] { 2f, 3f }, new[] { 1, 2 });
        TensorProgram program;
        using (var bias = new Tensor<float>(new[] { 3f, -1f }, new[] { 1, 2 }))
        {
            program = TensorProgram.Trace(input =>
            {
                var e = AiDotNetEngine.Current;
                var hidden = e.TensorMultiply(input, weight);
                return e.TensorAdd(e.TensorMultiply(hidden, hidden), bias);
            }, x, new TraceOptions { Parameters = new object[] { weight }, InferDynamicDimensions = false });
        }

        using var tape = new GradientTape<float>();
        using var result = program.Run(x);
        Collect();
        Assert.Equal(new[] { 7f, 35f }, result.ToArray());
        using var loss = AiDotNetEngine.Current.ReduceSum(result);
        var gradients = tape.ComputeGradients(loss, new[] { weight });
        Assert.Equal(new[] { 4f, 24f }, gradients[weight].ToArray());
    }
}
