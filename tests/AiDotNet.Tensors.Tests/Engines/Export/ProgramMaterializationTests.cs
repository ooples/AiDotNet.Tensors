using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Export;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Export;

[Collection("CompilationGlobalState")]
public sealed class ProgramMaterializationTests
{
    private static Tensor<float> Input(int offset) =>
        new(Enumerable.Range(offset, 24).Select(v => (float)v).ToArray(), new[] { 4, 3, 2 });

    [Theory]
    [InlineData("permutation")]
    [InlineData("offset")]
    [InlineData("slice")]
    [InlineData("scalar")]
    public void MaterializedViewFollowsNewDataAndKeepsIndependentStorageAcrossSave(string kind)
    {
        using var cpu = AiDotNetEngine.PushThreadEngine(new CpuEngine());
        Tensor<float>[] Forward(Tensor<float>[] inputs)
        {
            var e = AiDotNetEngine.Current;
            var x = inputs[0];
            var view = kind switch
            {
                "permutation" => e.TensorPermute(x, new[] { 0, 2, 1 }),
                "offset" => e.TensorNarrow(x, 0, 1, 1),
                "slice" => e.TensorNarrow(x, 2, 1, 1),
                "scalar" => e.Reshape(e.TensorNarrow(e.Reshape(x, new[] { x.Length }), 0, 7, 1), Array.Empty<int>()),
                _ => throw new ArgumentOutOfRangeException(nameof(kind)),
            };
            var copy = view.Contiguous();
            e.TensorAddInPlace(copy, e.TensorFullLike(copy, 2f));
            return new[] { x, copy };
        }

        using var example = Input(0);
        var program = TensorProgram.Trace<float>(Forward, new[] { example });
        using var file = new MemoryStream();
        new ProgramPackage(program).Save(file);
        file.Position = 0;
        var loaded = ProgramPackage.Load(file).Program;
        using var changed = Input(101);
        var original = changed.ToArray();
        using var expected = Forward(new[] { changed })[1];
        foreach (var candidate in new[] { program, loaded })
        {
            var replayed = candidate.Run(new[] { changed });
            using var copy = replayed[1];
            Assert.Same(changed, replayed[0]);
            Assert.Equal(original, changed.ToArray());
            Assert.Equal(expected.Shape.ToArray(), copy.Shape.ToArray());
            Assert.Equal(expected.ToArray(), copy.ToArray());
        }
    }

    [Fact]
    public void MaterializationOfTransposedWeightsPreservesLiveParametersAndGradients()
    {
        using var cpu = AiDotNetEngine.PushThreadEngine(new CpuEngine());
        using var weights = new Tensor<float>(new[] { 1f, 2f, 3f, 4f, 5f, 6f }, new[] { 2, 3 });
        using var features = new Tensor<float>(new[] { 2f, 3f, 5f }, new[] { 1, 3 });
        var program = TensorProgram.Trace(input =>
        {
            var e = AiDotNetEngine.Current;
            return e.TensorMatMul(input, e.TensorPermute(weights, new[] { 1, 0 }).Contiguous());
        }, features, new TraceOptions { Parameters = new object[] { weights } });
        Assert.Same(weights, Assert.Single(program.GetParameters<float>()));
        weights[0, 0] = -1;
        using var tape = new GradientTape<float>();
        using var result = program.Run(features);
        Assert.Equal(new[] { 19f, 53f }, result.ToArray());
        using var loss = AiDotNetEngine.Current.ReduceSum(result);
        var gradients = tape.ComputeGradients(loss, new[] { weights });
        Assert.Equal(new[] { 2f, 3f, 5f, 2f, 3f, 5f }, gradients[weights].ToArray());
    }

    [Fact]
    public void NestedCopiesAndAlreadyContiguousInputsDoNotAddProgramNodes()
    {
        using var cpu = AiDotNetEngine.PushThreadEngine(new CpuEngine());
        using var input = Input(0);
        var program = TensorProgram.Trace(x =>
        {
            var e = AiDotNetEngine.Current;
            var permutation = e.TensorPermute(x.Contiguous(), new[] { 0, 2, 1 });
            return e.TensorMultiplyScalar(permutation, 2f);
        }, input);
        Assert.Equal(new[] { "TensorPermute", "TensorMultiplyScalar" }, program.Nodes.Select(n => n.Op.Name));
    }

    private sealed class Observer : IEngineCallRecorder
    {
        internal readonly List<string> Calls = new();
        public bool TryEnter() => true;
        public void Exit() { }
        public void BeforeInPlace(int op, object?[] args) { }
        public void Record(int op, Type[] typeArguments, object?[] args, object? result)
            => Calls.Add(EngineOpCatalog.Ops[op].Name);
        public void Opaque(int op) => throw new InvalidOperationException();
        public bool IsOffThread => false;
        public void OffThread(int op, object?[] args) => throw new InvalidOperationException();
    }

    [Fact]
    public void CustomObserverStillReceivesOnlyUserEngineCalls()
    {
        var observer = new Observer();
        using var scope = AiDotNetEngine.PushThreadEngine(new TracingEngine(new CpuEngine(), observer));
        using var input = Input(0);
        using var transposed = AiDotNetEngine.Current.TensorPermute(input, new[] { 0, 2, 1 });
        using var copy = transposed.Contiguous();
        Assert.Equal(new[] { "TensorPermute" }, observer.Calls);
    }
}
