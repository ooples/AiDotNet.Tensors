using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Export;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Export;

[Collection("CompilationGlobalState")]
public sealed class ProgramCpuTraceTests
{
    private sealed class CaptureProbe : CpuEngine
    {
        internal int Deferred { get; private set; }

        public override Tensor<T> TensorAddScalar<T>(Tensor<T> tensor, T scalar)
        {
            var result = base.TensorAddScalar(tensor, scalar);
            if (GraphMode.Current?.TraceKind == GraphTraceKind.Inference && result.HasDeferredHostStorage)
                Deferred++;
            return result;
        }
    }

    [Fact]
    public void CpuProgramDefersLongLivedTraceArraysAndPreservesBranchesAndOwnedResults()
    {
        var cpu = new CaptureProbe();
        using var context = AiDotNetEngine.PushThreadEngine(cpu);
        using var sample = new Tensor<float>(new[] { 1, 8192 });
        using var changed = new Tensor<float>(Enumerable.Repeat(3f, sample.Length).ToArray(), sample.Shape.ToArray());
        var program = TensorProgram.Trace<float>(input =>
        {
            var engine = AiDotNetEngine.Current;
            var x = input;
            for (int i = 0; i < 16; i++) x = engine.TensorAddScalar(x, 1f);
            var branch = engine.Reshape(x, new[] { 1, 2, 4096 });
            for (int i = 0; i < 16; i++) x = engine.TensorAddScalar(x, 1f);
            return engine.TensorAdd(x, engine.Reshape(branch, new[] { 1, 8192 }));
        }, sample, new TraceOptions { InferDynamicDimensions = false });
        var package = new ProgramPackage(program);
        Assert.True(package.TryExecuteCompiled(cpu, new[] { sample }, out var first));
        using var saved = Assert.Single(first);
        Assert.Equal(32, cpu.Deferred);
        GC.Collect();
        GC.WaitForPendingFinalizers();
        Assert.True(package.TryExecuteCompiled(cpu, new[] { changed }, out var second));
        using var result = Assert.Single(second);
        Assert.Equal(1, package.BuildCount);
        Assert.Equal(Enumerable.Repeat(48f, sample.Length), saved.ToArray());
        Assert.Equal(Enumerable.Repeat(54f, sample.Length), result.ToArray());
        Assert.Equal(Enumerable.Repeat(3f, sample.Length), changed.ToArray());
    }

    [Fact]
    public void AHostReadDuringProgramCaptureRealizesTheActualValues()
    {
        var cpu = new CpuEngine();
        using var context = AiDotNetEngine.PushThreadEngine(cpu);
        using var input = new Tensor<double>(new[] { 1d, -3d, 7d }, new[] { 1, 3 });
        using var scope = GraphMode.EnableInference();
        scope.DeferCpuProgramOutputs(cpu);
        using var output = cpu.TensorMultiplyScalar(input, 2d);
        Assert.True(output.HasDeferredHostStorage);
        Assert.Equal(new[] { 2d, -6d, 14d }, output.ToArray());
        Assert.False(output.HasDeferredHostStorage);
        Assert.Equal(new[] { 1d, -3d, 7d }, input.ToArray());
    }

    [Fact]
    public void DeferredCpuConvolutionWritesTheStorageReadByLaterSteps()
    {
        var cpu = new CpuEngine();
        using var context = AiDotNetEngine.PushThreadEngine(cpu);
        using var input = new Tensor<float>(Enumerable.Range(1, 32).Select(i => (float)i).ToArray(), new[] { 2, 1, 4, 4 });
        using var filter = new Tensor<float>(new[] { 1f, -1f, 0f, 0f, 1f, 0f, 0f, 0f, -1f }, new[] { 1, 1, 3, 3 });
        using var pointwise = new Tensor<float>(new[] { 2f }, new[] { 1, 1, 1, 1 });
        Tensor<float> Forward(Tensor<float> x) =>
            cpu.Conv2D(cpu.ReLU(cpu.Conv2D(x, filter, 1, 1, 1)), pointwise, 1, 0, 1);
        using var expected = Forward(input);
        Assert.Contains(expected.ToArray(), value => value != 0f);
        using var scope = GraphMode.EnableInference();
        scope.DeferCpuProgramOutputs(cpu);
        var output = Forward(input);
        Assert.True(output.HasDeferredHostStorage);
        using var plan = scope.CompileInference<float>(output, new[] { input });
        Assert.Equal(expected.ToArray(), plan.Execute().ToArray());
    }

    [Fact]
    public void ACompiledCpuChainReleasesItsInteriorEvenWhenOffsetReplayIsRequired()
    {
        var cpu = new CpuEngine();
        using var context = AiDotNetEngine.PushThreadEngine(cpu);
        using var matrix = new Tensor<float>(Enumerable.Range(-8, 16).Select(i => i * 0.25f).ToArray(), new[] { 4, 4 });
        using var offset = matrix.CreateNarrowView(0, 1, 4, recordAutodiff: false);
        using var scale = new Tensor<float>(Enumerable.Repeat(2f, 12).ToArray(), new[] { 3, 4 });
        Assert.NotEqual(0, offset._storageOffset);
        var (chain, intermediate) = CompileOffsetChain(cpu, offset, scale);
        using var actual = new Tensor<float>(new[] { 3, 4 });
        for (int trial = 0; trial < 2; trial++)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
            Assert.False(intermediate.TryGetTarget(out _));
            using var expected = cpu.TensorNegate(cpu.Swish(cpu.TensorAddScalar(cpu.TensorMultiply(offset, scale), 0.25f)));
            chain.Execute(cpu, actual);
            Assert.Equal(expected.ToArray(), actual.ToArray());
            matrix[1, 0] = 1.5f;
            scale[2, 2] = -3f;
        }
    }

    [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.NoInlining)]
    private static (LazyNode<float>, WeakReference<Tensor<float>>) CompileOffsetChain(
        CpuEngine cpu, Tensor<float> offset, Tensor<float> scale)
    {
        using var scope = GraphMode.EnableInference();
        var product = cpu.TensorMultiply(offset, scale);
        var interior = cpu.TensorAddScalar(product, 0.25f);
        _ = cpu.TensorNegate(cpu.Swish(interior));
        var compiled = new LazyGraphCompiler(forTraining: false).Compile(scope.Nodes);
        var chain = Assert.IsType<LazyNode<float>>(Assert.Single(compiled));
        Assert.Equal("FusedElementwiseChain", chain.OpName);
        return (chain, new WeakReference<Tensor<float>>(interior));
    }

    private sealed class GpuCapabilityProbe : CpuEngine
    {
        public override bool SupportsGpu => true;
    }

    [Fact]
    public void OrdinaryInferenceAndOtherEngineBindingsKeepTheirAllocationPolicy()
    {
        var cpu = new CpuEngine();
        using var context = AiDotNetEngine.PushThreadEngine(cpu);
        using var input = new Tensor<float>(new[] { 1, 32 });
        using (var scope = GraphMode.EnableInference())
        {
            using var output = cpu.TensorMultiplyScalar(input, 2f);
            Assert.False(output.HasDeferredHostStorage);
        }
        using (var scope = GraphMode.EnableInference())
        {
            scope.DeferCpuProgramOutputs(new GpuCapabilityProbe());
            using var output = cpu.TensorMultiplyScalar(input, 2f);
            Assert.False(output.HasDeferredHostStorage);
        }
        using (var scope = GraphMode.EnableInference())
        {
            scope.BindEngineIfUnset(cpu);
            scope.DeferCpuProgramOutputs(new CpuEngine());
            using var output = cpu.TensorMultiplyScalar(input, 2f);
            Assert.False(output.HasDeferredHostStorage);
        }
    }
}
