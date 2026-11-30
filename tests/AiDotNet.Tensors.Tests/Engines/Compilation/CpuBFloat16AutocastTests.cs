using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tensors.NumericOperations;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Compilation;

public class CpuBFloat16AutocastTests
{
    private static float Bf16(float x) => BFloat16.ToFloat(BFloat16.FromFloat(x));

    [Theory]
    [InlineData("matmul")]
    [InlineData("transposed")]
    [InlineData("linear")]
    [InlineData("conv")]
    [InlineData("fusedconv")]
    public void CompiledAndEagerProductsMatchExplicitBFloat16WithFp32Gradients(string kind)
    {
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        bool conv = kind is "conv" or "fusedconv";
        bool biased = kind is "linear" or "fusedconv";
        var x = new Tensor<float>(conv ? new[] { 1, 2, 1, 1 } : new[] { 1, 2 },
            new Vector<float>(new[] { 1.005f, 1.013f }));
        var w = new Tensor<float>(conv ? new[] { 1, 2, 1, 1 } : kind == "transposed" ? new[] { 1, 2 } : new[] { 2, 1 },
            new Vector<float>(new[] { 1.009f, 1.019f }));
        var bias = new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { 0.1273f }));
        var parameters = biased ? new[] { x, w, bias } : new[] { x, w };
        const float seed = 1.037f;
        Tensor<float> Loss()
        {
            var value = kind switch
            {
                "transposed" => cpu.TensorMatMulTransposed(x, w),
                "linear" => cpu.FusedLinear(x, w, bias, FusedActivationType.None),
                "conv" => cpu.Conv2D(x, w),
                "fusedconv" => cpu.FusedConv2D(x, w, bias, 1, 1, 0, 0, 1, 1, FusedActivationType.None),
                _ => cpu.TensorMatMul(x, w),
            };
            return cpu.TensorMultiplyScalar(cpu.ReduceSum(value, null), seed);
        }

        ICompiledTrainingPlan<float> plan;
        using (cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16))
        using (var graph = GraphMode.Enable())
        {
            Loss();
            plan = graph.CompileTraining(parameters);
        }

        using (plan)
        {
            for (int step = 0; step < 2; step++)
            {
                w.SetFlat(0, step == 0 ? 1.009f : 1.119f);
                float expected = (Bf16(x.GetFlat(0)) * Bf16(w.GetFlat(0)) + Bf16(x.GetFlat(1)) * Bf16(w.GetFlat(1))
                    + (biased ? bias.GetFlat(0) : 0f)) * seed;
                Assert.NotEqual(expected, Loss().GetFlat(0));
                Assert.Equal(expected, plan.Step().GetFlat(0));
                using var cast = cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16);
                using var tape = new GradientTape<float>();
                var eager = Loss();
                Assert.Equal(expected, eager.GetFlat(0));
                var eagerGrads = tape.ComputeGradients(eager, sources: parameters);
                for (int i = 0; i < parameters.Length; i++)
                {
                    float[] reference = i == 2 ? new[] { seed }
                        : (i == 0 ? w : x).ToArray().Select(value => Bf16(seed) * Bf16(value)).ToArray();
                    Assert.Equal(reference, eagerGrads[parameters[i]].ToArray());
                    Assert.Equal(reference, plan.Gradients[i].ToArray());
                }
            }
        }
    }

    [Fact]
    public void RoundsTiesAndSpecialValuesAcrossVectorAndScalarLanes()
    {
        var cpu = new CpuEngine();
        float[] values = Enumerable.Range(0, 35).Select(i => 1f + i / 256f).ToArray();
        values[1] = float.PositiveInfinity;
        values[4] = float.NaN;
        values[16] = -1.00390625f;
        values[31] = -1.01171875f;
        var x = new Tensor<float>(new[] { values.Length, 1 }, new Vector<float>(values));
        var one = new Tensor<float>(new[] { 1, 1 }, new Vector<float>(new[] { 1f }));
        using var cast = cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16);
        Assert.Equal(values.Select(Bf16), cpu.TensorMatMul(x, one).ToArray());

        var grid = new Tensor<float>(new[] { 5, 7 }, new Vector<float>(Enumerable.Range(0, 35).Select(i => i * 0.017f).ToArray()));
        var transposed = cpu.TensorPermute(grid, new[] { 1, 0 });
        var weights = new Tensor<float>(new[] { 5, 1 }, new Vector<float>(Enumerable.Repeat(1f, 5).ToArray()));
        var reference = Enumerable.Range(0, 7).Select(row => Enumerable.Range(0, 5).Sum(col => Bf16(grid.GetFlat(col * 7 + row))));
        Assert.Equal(reference, cpu.TensorMatMul(transposed, weights).ToArray());
    }

    [Fact]
    public void ScopesNestOnTheOwningEngineAndDeclineFp16()
    {
        var cpu = new CpuEngine();
        var other = new CpuEngine();
        var tensor = new Tensor<float>(new[] { 1, 1 }, new Vector<float>(new[] { 1.001f }));
        float Product(CpuEngine engine) => engine.TensorMatMul(tensor, tensor).GetFlat(0);
        float full = Product(cpu);
        Assert.Throws<NotSupportedException>(() => cpu.EnterCpuMatMulAutocast(PrecisionMode.Float16));
        using (cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16))
        {
            Assert.Equal(1f, Product(cpu));
            Assert.Equal(full, Product(other));
            using (cpu.EnterCpuMatMulAutocast(PrecisionMode.Float32)) Assert.Equal(full, Product(cpu));
            Assert.Equal(1f, Product(cpu));
        }
        Assert.Equal(full, Product(cpu));
        var outer = cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16);
        var inner = cpu.EnterCpuMatMulAutocast(PrecisionMode.Float32);
        outer.Dispose();
        inner.Dispose();
        Assert.Equal(full, Product(cpu));
    }
}
