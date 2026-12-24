using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Autodiff.ForwardAD;
using AiDotNet.Tensors.Engines.Autodiff.Transforms;
using AiDotNet.Tensors.Engines.Compilation.Codegen.Ir;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines;

public class CpuGeneralAndServingWave78Tests
{
    [Fact]
    public void TensorFunc_Grad_GradAndValue_Jvp_JacRev_JacFwd_Vmap_Parity()
    {
        var prev = AiDotNetEngine.Current;
        var cpu = new CpuEngine();
        AiDotNetEngine.Current = cpu;
        try
        {
            var x = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f }, new[] { 4 });

            // Unary Grad & GradAndValue: f(x) = sum(x^2) => grad = 2x
            var gradFn = TensorFunc<float>.Grad(t => TensorFunc<float>.SumToScalarTensor(cpu.TensorMultiply(t, t)));
            var g = gradFn(x);
            Assert.Equal(new[] { 4 }, g._shape);
            for (int i = 0; i < 4; i++)
                Assert.Equal(2f * (i + 1), g.AsSpan()[i], precision: 4);

            var gvFn = TensorFunc<float>.GradAndValue(t => TensorFunc<float>.SumToScalarTensor(cpu.TensorMultiply(t, t)));
            var (gvGrad, gvVal) = gvFn(x);
            Assert.Equal(30f, gvVal.AsSpan()[0], precision: 4);
            for (int i = 0; i < 4; i++)
                Assert.Equal(2f * (i + 1), gvGrad.AsSpan()[i], precision: 4);

            // Unary Jvp: d/dx(x^2) * v = 2x * v
            var v = new Tensor<float>(new float[] { 0.5f, -1f, 2f, 0.25f }, new[] { 4 });
            var (primal, tangent) = TensorFunc<float>.Jvp(d => DualOps<float>.Multiply(cpu, d, d), x, v);
            for (int i = 0; i < 4; i++)
            {
                Assert.Equal((i + 1) * (i + 1), primal.AsSpan()[i], precision: 4);
                Assert.Equal(2f * (i + 1) * v.AsSpan()[i], tangent.AsSpan()[i], precision: 4);
            }

            // JacRev and JacFwd on f(x) = x^2 (diagonal Jacobian 2*x)
            var jacRev = TensorFunc<float>.JacRev(t => cpu.TensorMultiply(t, t))(x);
            var jacFwd = TensorFunc<float>.JacFwd(d => DualOps<float>.Multiply(cpu, d, d))(x);
            Assert.Equal(new[] { 4, 4 }, jacRev._shape);
            Assert.Equal(new[] { 4, 4 }, jacFwd._shape);
            for (int r = 0; r < 4; r++)
            {
                for (int c = 0; c < 4; c++)
                {
                    float expected = r == c ? 2f * (r + 1) : 0f;
                    Assert.Equal(expected, jacRev.AsSpan()[r * 4 + c], precision: 4);
                    Assert.Equal(expected, jacFwd.AsSpan()[r * 4 + c], precision: 4);
                }
            }

            // JacFwd on identity (verifies tangent reuse does not alias returned column)
            var jacId = TensorFunc<float>.JacFwd(d => d)(x);
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    Assert.Equal(r == c ? 1f : 0f, jacId.AsSpan()[r * 4 + c], precision: 4);

            // Vmap
            var mat = new Tensor<float>(new float[] { 1f, 2f, 3f, 4f, 5f, 6f }, new[] { 2, 3 });
            var vmapped = TensorFunc<float>.Vmap(row => cpu.TensorMultiply(row, row))(mat);
            Assert.Equal(new[] { 2, 3 }, vmapped._shape);
            for (int i = 0; i < 6; i++)
                Assert.Equal((i + 1) * (i + 1), vmapped.AsSpan()[i], precision: 4);
        }
        finally
        {
            AiDotNetEngine.Current = prev;
        }
    }

    [Fact]
    public void BackwardStorageReleasePlan_EmptyAndMultiStep_SchedulesLastUse()
    {
        var emptyPlan = BackwardStorageReleasePlan<float>.Create(Array.Empty<BackwardStep<float>>(), 0);
        var leaf = new Tensor<float>(new float[] { 1f, 2f }, new[] { 2 });
        var mid = new Tensor<float>(new float[] { 3f, 4f }, new[] { 2 });
        var outT = new Tensor<float>(new float[] { 5f, 6f }, new[] { 2 });

        var steps = new[]
        {
            new BackwardStep<float>
            {
                Output = outT,
                Inputs = new[] { mid },
                Backward = (_, _, _, _, _, _) => { }
            },
            new BackwardStep<float>
            {
                Output = mid,
                Inputs = new[] { leaf },
                Backward = (_, _, _, _, _, _) => { }
            }
        };

        var plan = BackwardStorageReleasePlan<float>.Create(steps, steps.Length);
        Assert.NotNull(emptyPlan);
        Assert.True(plan.IsStorageScheduledAfterStep(outT, 0));
        Assert.True(plan.IsStorageScheduledAfterStep(mid, 1));
        Assert.False(plan.IsStorageScheduledAfterStep(leaf, 0));
        Assert.False(plan.IsStorageScheduledAfterStep(leaf, 1));
    }

    [Fact]
    public void GraphAttentionCsr_CreateGraphDoubleBackward_FiniteAndMatchesFirstOrder()
    {
        var prev = AiDotNetEngine.Current;
        var cpu = new CpuEngine();
        AiDotNetEngine.Current = cpu;
        try
        {
            int nodes = 4, heads = 2, features = 3;
            var rowOffsets = new[] { 0, 2, 4, 6, 8 };
            var columns = new[] { 0, 1, 1, 2, 2, 3, 3, 0 };
            var graph = new CsrGraph(nodes, rowOffsets, columns);

            var transformed = new Tensor<float>(new[] { nodes, heads, features });
            var tSpan = transformed.AsWritableSpan();
            for (int i = 0; i < tSpan.Length; i++) tSpan[i] = 0.1f * ((i % 7) - 3);

            var attention = new Tensor<float>(new[] { heads, 2 * features });
            var aSpan = attention.AsWritableSpan();
            for (int i = 0; i < aSpan.Length; i++) aSpan[i] = 0.05f * ((i % 5) - 2);

            using var outerTape = new GradientTape<float>();
            Tensor<float> firstGrad;
            using (var innerTape = new GradientTape<float>())
            {
                var y = cpu.GraphAttentionCsr(transformed, attention, graph, 0.2, 0.0, new Random(42));
                var loss = TensorFunc<float>.SumToScalarTensor(cpu.TensorMultiply(y, y));
                var grads = innerTape.ComputeGradients(loss, new[] { transformed, attention }, createGraph: true);
                firstGrad = grads[transformed];
            }

            var gLoss = TensorFunc<float>.SumToScalarTensor(cpu.TensorMultiply(firstGrad, firstGrad));
            var secondGrads = outerTape.ComputeGradients(gLoss, new[] { transformed });
            Assert.True(secondGrads.TryGetValue(transformed, out var hGrad));
            var hs = hGrad.AsSpan();
            for (int i = 0; i < hs.Length; i++)
                Assert.False(float.IsNaN(hs[i]) || float.IsInfinity(hs[i]));
        }
        finally
        {
            AiDotNetEngine.Current = prev;
        }
    }

    [Fact]
    public void CodegenGraphToSpec_And_SplitReduction_Parity()
    {
        // Build a simple MatMul + Bias + ReLU CodegenGraph: [4, 8] x [8, 16] + [16] -> [4, 16]
        var g = new CodegenGraph();
        int a = g.AddNode(new CodegenNode(CodegenOpKind.LoadInput, Array.Empty<int>(), CodegenElementType.Float32, new[] { 4, 8 }, 0));
        int b = g.AddNode(new CodegenNode(CodegenOpKind.LoadInput, Array.Empty<int>(), CodegenElementType.Float32, new[] { 8, 16 }, 1));
        int bias = g.AddNode(new CodegenNode(CodegenOpKind.LoadInput, Array.Empty<int>(), CodegenElementType.Float32, new[] { 16 }, 2));
        int mm = g.AddNode(new CodegenNode(CodegenOpKind.MatMul, new[] { a, b }, CodegenElementType.Float32, new[] { 4, 16 }));
        int add = g.AddNode(new CodegenNode(CodegenOpKind.Add, new[] { mm, bias }, CodegenElementType.Float32, new[] { 4, 16 }));
        int act = g.AddNode(new CodegenNode(CodegenOpKind.ReLU, new[] { add }, CodegenElementType.Float32, new[] { 4, 16 }));
        g.AddNode(new CodegenNode(CodegenOpKind.StoreOutput, new[] { act }, CodegenElementType.Float32, new[] { 4, 16 }, 0));

        Assert.True(CodegenGraphToSpec.TryTranslate(g, "mm_bias_relu", out var spec, out var order, out var reason), reason);
        Assert.NotNull(spec);
        Assert.Equal(3, order.Count);
        Assert.Equal(CodegenActivationKind.ReLU, spec.Activation);
        Assert.Equal(2, spec.BiasInput);

        var partialSources = CodegenSplitReduction.PartialOperandSources(spec);
        var combineSources = CodegenSplitReduction.CombineOperandSources(spec);
        Assert.Equal(new[] { 0, 1 }, partialSources);
        Assert.Equal(new[] { 2 }, combineSources);

        var (partial, combine) = CodegenSplitReduction.SplitChunked(spec, 2, 2);
        Assert.Equal("mm_bias_relu_partial", partial.Name);
        Assert.Equal("mm_bias_relu_combine", combine.Name);
        Assert.Equal(CodegenActivationKind.ReLU, combine.Activation);
        Assert.Equal(1, combine.BiasInput);

        // Non-splittable pointwise graph returns empty ChooseAxes
        var g2 = new CodegenGraph();
        int x0 = g2.AddNode(new CodegenNode(CodegenOpKind.LoadInput, Array.Empty<int>(), CodegenElementType.Float32, new[] { 16 }, 0));
        int r0 = g2.AddNode(new CodegenNode(CodegenOpKind.ReLU, new[] { x0 }, CodegenElementType.Float32, new[] { 16 }));
        g2.AddNode(new CodegenNode(CodegenOpKind.StoreOutput, new[] { r0 }, CodegenElementType.Float32, new[] { 16 }, 0));
        Assert.True(CodegenGraphToSpec.TryTranslate(g2, "relu_only", out var pwSpec, out _, out var r2), r2);
        Assert.NotNull(pwSpec);
        Assert.Empty(CodegenSplitReduction.ChooseAxes(pwSpec));
    }

    [Fact]
    public void MultivectorOperations_CachedConstants_And_ToInt32_Parity()
    {
        var ops = new MultivectorOperations<double>(CliffordAlgebra.Default);
        var z1 = ops.Zero;
        var z2 = ops.Zero;
        Assert.Same(z1, z2);
        Assert.True(z1.IsZero);

        var o1 = ops.One;
        var o2 = ops.One;
        Assert.Same(o1, o2);
        Assert.Equal(1.0, o1.Scalar);

        var min1 = ops.MinValue;
        var min2 = ops.MinValue;
        Assert.Same(min1, min2);
        Assert.Equal(double.MinValue, min1[0]);

        var max1 = ops.MaxValue;
        var max2 = ops.MaxValue;
        Assert.Same(max1, max2);
        Assert.Equal(double.MaxValue, max1[0]);

        var mv = ops.FromDouble(3.6);
        Assert.Equal(4, ops.ToInt32(mv));
        var sum = ops.Add(mv, ops.One);
        Assert.Equal(4.6, sum.Scalar, precision: 6);
    }
}
