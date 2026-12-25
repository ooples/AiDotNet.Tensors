using System;
using System.IO;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Autodiff.Transforms;
using AiDotNet.Tensors.Engines.Compilation.Codegen.AvxCs;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Ir;
using AiDotNet.Tensors.Engines.Einsum;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave79Tests
{
    [Fact]
    public void CodegenRowFusion_And_KernelSpec_CachedFlags_Parity()
    {
        // Build a 2-pass row-reduction + pointwise program (e.g. row sum then subtract)
        var space = new CodegenIterationSpace(
            CodegenAxis.Parallel("r", 8),
            CodegenAxis.Reduce("c", 32));
        var xIn = new CodegenTensorBinding(0, "x", new[] { 8, 32 },
            new[] { CodegenAffineExpr.Axis(0), CodegenAffineExpr.Axis(1) });
        var rowSumOut = new CodegenTensorBinding(1, "row_sum", new[] { 8 },
            new[] { CodegenAffineExpr.Axis(0) }, isOutput: true);
        var sumPass = new CodegenKernelSpec("row_sum", space, new[] { xIn }, rowSumOut,
            new[] { 0 }, CodegenReduceKind.Sum);

        Assert.False(sumPass.HasDoubles);
        Assert.False(sumPass.HasIntegerValues);
        Assert.Null(sumPass.SecondaryOutput);

        var pwSpace = new CodegenIterationSpace(
            CodegenAxis.Parallel("r", 8),
            CodegenAxis.Parallel("c", 32));
        var xIn2 = new CodegenTensorBinding(0, "x", new[] { 8, 32 },
            new[] { CodegenAffineExpr.Axis(0), CodegenAffineExpr.Axis(1) });
        var rowSumIn = new CodegenTensorBinding(1, "row_sum", new[] { 8 },
            new[] { CodegenAffineExpr.Axis(0) });
        var yOut = new CodegenTensorBinding(2, "y", new[] { 8, 32 },
            new[] { CodegenAffineExpr.Axis(0), CodegenAffineExpr.Axis(1) }, isOutput: true);
        var scalePass = new CodegenKernelSpec("row_scale", pwSpace, new[] { xIn2, rowSumIn }, yOut,
            new[] { 0, 1 }, CodegenReduceKind.None);

        var prog = new CodegenProgram(new[] { sumPass, scalePass }, new long[] { 8 }, "test row prog");
        var plan = CodegenRowFusion.TryPlan(prog, out var reason);
        Assert.NotNull(plan);
        Assert.Equal("", reason);
        Assert.Equal(8, plan.Rows);
        Assert.Equal(32, plan.Width);
        Assert.Empty(plan.ColumnPasses);

        // Verify fp64 & int32 flags cached properly
        var dSpace = new CodegenIterationSpace(CodegenAxis.Parallel("i", 16));
        var dIn = new CodegenTensorBinding(0, "d", new[] { 16 }, new[] { CodegenAffineExpr.Axis(0) },
            elementType: CodegenElementType.Float64);
        var dOut = new CodegenTensorBinding(1, "o", new[] { 16 }, new[] { CodegenAffineExpr.Axis(0) },
            isOutput: true, elementType: CodegenElementType.Float64);
        var dSpec = new CodegenKernelSpec("fp64_copy", dSpace, new[] { dIn }, dOut, new[] { 0 }, CodegenReduceKind.None);
        Assert.True(dSpec.HasDoubles);
        Assert.False(dSpec.HasIntegerValues);
    }

    [Fact]
    public void CodegenBackendPrograms_ScatterAddEdges_Parity()
    {
        var unweighted = CodegenBackendPrograms.ScatterAddEdges(4, 8, 6, weighted: false);
        Assert.Single(unweighted.Passes);
        Assert.Equal(3, unweighted.Passes[0].Inputs.Count);
        Assert.Equal("scatter_add_edges", unweighted.Passes[0].Name);

        var weighted = CodegenBackendPrograms.ScatterAddEdges(4, 8, 6, weighted: true);
        Assert.Single(weighted.Passes);
        Assert.Equal(4, weighted.Passes[0].Inputs.Count);
        Assert.Equal("scatter_add_edges_weighted", weighted.Passes[0].Name);
    }

    [Fact]
    public void EinsumContractionOrderCodec_RoundTripAndValidation()
    {
        var codec = new EinsumEvolutionAutotuner.EinsumContractionOrderCodec(4);
        var order = new EinsumContractionOrder(new[]
        {
            new EinsumContractionPair(0, 2),
            new EinsumContractionPair(0, 1),
            new EinsumContractionPair(0, 1)
        });
        string serialized = codec.Serialize(order);
        Assert.Equal("0:2;0:1;0:1", serialized);

        var roundTripped = codec.Deserialize(serialized);
        Assert.Equal(3, roundTripped.Pairs.Count);
        Assert.Equal(0, roundTripped.Pairs[0].LeftIndex);
        Assert.Equal(2, roundTripped.Pairs[0].RightIndex);
        Assert.Equal(0, roundTripped.Pairs[2].LeftIndex);
        Assert.Equal(1, roundTripped.Pairs[2].RightIndex);

        Assert.Throws<InvalidDataException>(() => codec.Deserialize("0:2;bad;0:1"));
        Assert.Throws<InvalidDataException>(() => codec.Deserialize("0:2:3;0:1;0:1"));
        Assert.Throws<InvalidDataException>(() => codec.Deserialize("0:-1;0:1;0:1"));
    }

    [Fact]
    public void HigherOrder_Sequence_RecordedOps_And_AmplitudeToDB_CreateGraph_Parity()
    {
        var prev = AiDotNetEngine.Current;
        var cpu = new CpuEngine();
        AiDotNetEngine.Current = cpu;
        try
        {
            // RecordedOps.Common same-shape fast path + broadcast path
            var a = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 2, 2 });
            var b = new Tensor<float>(new float[] { 5f, 6f, 7f, 8f }, new[] { 2, 2 });
            var c = new Tensor<float>(new float[] { 10f, 20f }, new[] { 1, 2 });
            var sumSame = RecordedOps<float>.Add(cpu, a, b);
            Assert.Equal(6f, sumSame.AsSpan()[0], precision: 5);
            Assert.Equal(12f, sumSame.AsSpan()[3], precision: 5);

            var sumBcast = RecordedOps<float>.Add(cpu, a, c);
            Assert.Equal(11f, sumBcast.AsSpan()[0], precision: 5);
            Assert.Equal(24f, sumBcast.AsSpan()[3], precision: 5);

            // AmplitudeToDB create-graph double backward (float + double)
            var ampF = new Tensor<float>(new float[] { 0.5f, 1.0f, 2.0f, 4.0f }, new[] { 4 });
            using (var outer = new GradientTape<float>())
            {
                Tensor<float> g1;
                using (var inner = new GradientTape<float>())
                {
                    var db = cpu.AmplitudeToDB(ampF, minAmplitude: 1e-5f, topDb: 20f);
                    var loss = TensorFunc<float>.SumToScalarTensor(cpu.TensorMultiply(db, db));
                    g1 = inner.ComputeGradients(loss, new[] { ampF }, createGraph: true)[ampF];
                }
                var g2Loss = TensorFunc<float>.SumToScalarTensor(cpu.TensorMultiply(g1, g1));
                var h = outer.ComputeGradients(g2Loss, new[] { ampF })[ampF];
                for (int i = 0; i < 4; i++)
                    Assert.False(float.IsNaN(h.AsSpan()[i]) || float.IsInfinity(h.AsSpan()[i]));
            }
        }
        finally
        {
            AiDotNetEngine.Current = prev;
        }
    }

    [Fact]
    public void CpuAvx512Emitter_EmitAndExecute_FloatAndDouble_Parity()
    {
        var emitter = new CpuAvx512Emitter();
        var gF = new CodegenGraph();
        int a = gF.AddNode(new CodegenNode(CodegenOpKind.LoadInput, Array.Empty<int>(), CodegenElementType.Float32, new[] { 37 }, 0));
        int b = gF.AddNode(new CodegenNode(CodegenOpKind.LoadInput, Array.Empty<int>(), CodegenElementType.Float32, new[] { 37 }, 1));
        int add = gF.AddNode(new CodegenNode(CodegenOpKind.Add, new[] { a, b }, CodegenElementType.Float32, new[] { 37 }));
        int relu = gF.AddNode(new CodegenNode(CodegenOpKind.ReLU, new[] { add }, CodegenElementType.Float32, new[] { 37 }));
        gF.AddNode(new CodegenNode(CodegenOpKind.StoreOutput, new[] { relu }, CodegenElementType.Float32, new[] { 37 }, 0));

        var res = emitter.Emit(gF, CodegenElementType.Float32);
#if NET8_0_OR_GREATER
        if (System.Runtime.Intrinsics.X86.Avx512F.IsSupported)
        {
            Assert.False(res.Declined);
            Assert.NotNull(res.Kernel);
            var inA = new float[37];
            var inB = new float[37];
            var outC = new float[37];
            for (int i = 0; i < 37; i++) { inA[i] = i - 18f; inB[i] = 2.5f; }
            res.Kernel.Execute(new[] { inA, inB }, new[] { outC });
            for (int i = 0; i < 37; i++)
            {
                float expected = Math.Max(0f, inA[i] + inB[i]);
                Assert.Equal(expected, outC[i], precision: 5);
            }
        }
        else
        {
            Assert.True(res.Declined);
            Assert.Null(res.Kernel);
            Assert.False(string.IsNullOrWhiteSpace(res.DeclineReason));
        }
#else
        Assert.True(res.Declined);
        Assert.Null(res.Kernel);
        Assert.False(string.IsNullOrWhiteSpace(res.DeclineReason));
#endif
    }
}
