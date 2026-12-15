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
    [InlineData(false)]
    [InlineData(true)]
    public void SameShapeCacheSelectsPrecisionOfTheTracedEngine(bool bf16First)
    {
        var cpu = new CpuEngine();
        var other = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(other);
        using var cache = new CompiledModelCache<float>();
        int[] shape = { 1, 1 };
        var x = new Tensor<float>(shape, new Vector<float>(new[] { 1.00390625f }));
        var w = new Tensor<float>(shape, new Vector<float>(new[] { 1f }));
        Tensor<float> Product() => cpu.TensorMatMul(x, w);
        Tensor<float> Loss() => cpu.ReduceSum(Product(), null);
        var parameters = new[] { w };

        (ICompiledPlan<float> Inference, ICompiledTrainingPlan<float> Training) Get(bool bf16)
        {
            using var cast = cpu.EnterCpuMatMulAutocast(bf16 ? PrecisionMode.BFloat16 : PrecisionMode.Float32);
            var inference = cache.GetOrCompileInference(x, Product);
            var training = cache.GetOrCompileTraining(shape, Loss, parameters);
            float expected = bf16 ? 1f : x.GetFlat(0);
            Assert.Equal(expected, inference.Execute().GetFlat(0));
            Assert.Equal(expected, training.Step().GetFlat(0));
            return (inference, training);
        }

        var first = Get(bf16First);
        var second = Get(!bf16First);
        Assert.NotSame(first.Inference, second.Inference);
        Assert.NotSame(first.Training, second.Training);
        using (other.EnterCpuMatMulAutocast(PrecisionMode.BFloat16))
        {
            var replay = Get(bf16First);
            Assert.Same(first.Inference, replay.Inference);
            Assert.Same(first.Training, replay.Training);
        }
        Assert.Equal(2, cache.InferencePlanCount);
        Assert.Equal(2, cache.TrainingPlanCount);
        cache.Invalidate();
        Assert.Equal(0, cache.InferencePlanCount);
        Assert.Equal(0, cache.TrainingPlanCount);
        Assert.NotSame(first.Inference, Get(bf16First).Inference);
    }

    [Fact]
    public void SymbolicCacheRetracesTheFirstBFloat16ShapeAfterAnFp32Family()
    {
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        using var cache = new CompiledModelCache<float>();
        var family = SymbolicShape.BatchDynamic(new[] { 2, 1 });
        var weight = new Tensor<float>(new[] { 1, 1 }, new Vector<float>(new[] { 1f }));
        int traces = 0;
        Tensor<float> Forward(Tensor<float> input)
        {
            traces++;
            return cpu.TensorMatMul(input, weight);
        }
        float Evaluate(int batch)
        {
            var input = new Tensor<float>(new[] { batch, 1 },
                new Vector<float>(Enumerable.Repeat(1.00390625f, batch).ToArray()));
            var plan = cache.GetOrCompileInference(input, Forward, family);
            plan.SetInputs(new[] { input });
            return plan.Execute().GetFlat(0);
        }

        Assert.Equal(1.00390625f, Evaluate(2));
        Assert.Equal(1.00390625f, Evaluate(3));
        Assert.Equal(1.00390625f, Evaluate(4));
        Assert.Equal(2, traces);
        using (cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16))
        {
            Assert.Equal(1f, Evaluate(5));
            Assert.Equal(3, traces);
        }
        Assert.Equal(1.00390625f, Evaluate(5));
        Assert.Equal(3, traces);
    }

    [Fact]
    public void ConfiguredSgdRetainsFp32MasterWeightsAcrossBFloat16Steps()
    {
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        var x = new Tensor<float>(new[] { 1, 2 }, new Vector<float>(new[] { 1.013f, -0.51f }));
        var w = new Tensor<float>(new[] { 2, 2 }, new Vector<float>(new[] { 1f, -1f, 1f, -1f }));
        var eagerW = (Tensor<float>)w.CloneDeepCopy();
        Tensor<float> Loss(Tensor<float> weights) => cpu.ReduceSum(cpu.TensorMatMul(x, weights), null);
        const float rate = 1f / 4096;
        using var cache = new CompiledModelCache<float>();
        using var cast = cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16);
        var plan = cache.GetOrCompileTraining(new[] { 1, 2 }, () => Loss(w), new[] { w });
        plan.ConfigureOptimizer(OptimizerType.SGD, rate);

        for (int step = 0; step < 24; step++)
        {
            using var tape = new GradientTape<float>();
            var eagerLoss = Loss(eagerW);
            var grad = tape.ComputeGradients(eagerLoss, sources: new[] { eagerW })[eagerW];
            Assert.Equal(eagerLoss.GetFlat(0), plan.Step().GetFlat(0));
            for (int i = 0; i < eagerW.Length; i++)
                eagerW.SetFlat(i, eagerW.GetFlat(i) - rate * grad.GetFlat(i));
            Assert.Equal(eagerW.ToArray(), w.ToArray());
            if (step == 0)
            {
                Assert.NotEqual(1f, w.GetFlat(0));
                Assert.Equal(1f, Bf16(w.GetFlat(0)));
            }
        }
        Assert.NotEqual(1f, Bf16(w.GetFlat(0)));
    }

    [Theory]
    [InlineData(FusedActivationType.ReLU)]
    [InlineData(FusedActivationType.Sigmoid)]
    [InlineData(FusedActivationType.Tanh)]
    [InlineData(FusedActivationType.GELU)]
    [InlineData(FusedActivationType.Swish)]
    public void EagerFusedLinearConvenienceRecordsTheBFloat16Gradients(FusedActivationType activation)
    {
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        var x = new Tensor<float>(new[] { 1, 1 }, new Vector<float>(new[] { 1f }));
        var w = new Tensor<float>(new[] { 1, 1 }, new Vector<float>(new[] { 1.00390625f }));
        var b = new Tensor<float>(new[] { 1 }, new Vector<float>(new[] { 0f }));
        var sources = new[] { x, w, b };
        float[] Run(bool convenience)
        {
            using var tape = new GradientTape<float>();
            Tensor<float> value;
            using (cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16))
                value = convenience ? activation switch
            {
                FusedActivationType.ReLU => cpu.FusedLinearReLU(x, w, b),
                FusedActivationType.Sigmoid => cpu.FusedLinearSigmoid(x, w, b),
                FusedActivationType.Tanh => cpu.FusedLinearTanh(x, w, b),
                FusedActivationType.GELU => cpu.FusedLinearGELU(x, w, b),
                _ => cpu.FusedLinearSwish(x, w, b),
            } : cpu.FusedLinear(x, w, b, activation);
            var grads = tape.ComputeGradients(cpu.ReduceSum(value, null), sources: sources);
            return new[] { value.GetFlat(0), grads[x].GetFlat(0), grads[w].GetFlat(0), grads[b].GetFlat(0) };
        }
        var reference = Run(false);
        if (activation == FusedActivationType.ReLU) Assert.Equal(1f, reference[1]);
        Assert.Equal(reference, Run(true));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void PackedConvolutionUsesTheLogicalChannels(bool arrayOverload)
    {
        var cpu = new CpuEngine();
        using var current = AiDotNetEngine.UseInCurrentContext(cpu);
        var plain = new Tensor<float>(new[] { 1, 8, 1, 2 },
            new Vector<float>(Enumerable.Range(0, 16).Select(i => (float)(1 + i / 2)).ToArray()));
        var packed = cpu.ReorderToNchwc(plain, TensorLayout.Nchwc8);
        var kernel = new Tensor<float>(new[] { 8, 8, 1, 1 },
            new Vector<float>(Enumerable.Range(0, 64).Select(i => i / 8 == i % 8 ? 1f : 0f).ToArray()));
        using var cast = cpu.EnterCpuMatMulAutocast(PrecisionMode.BFloat16);
        Tensor<float> Produce() => arrayOverload
            ? cpu.Conv2D(packed, kernel, new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 })
            : cpu.Conv2D(packed, kernel);
        Assert.Equal(plain.ToArray(), cpu.ReorderToNchw(Produce()).ToArray());
        using var cache = new CompiledModelCache<float>();
        var plan = cache.GetOrCompileInference(new[] { 1, 8, 1, 2 }, Produce);
        Assert.Equal(plain.ToArray(), cpu.ReorderToNchw(plan.Execute()).ToArray());
        using var tape = new GradientTape<float>();
        var loss = cpu.ReduceSum(cpu.TensorMultiply(Produce(), plain), null);
        var gradients = tape.ComputeGradients(loss, sources: new[] { packed, kernel });
        Assert.Equal(plain.ToArray(), cpu.ReorderToNchw(gradients[packed]).ToArray());
    }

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
    public void ScopesNestOnTheOwningEngineAndDeclineFloat8()
    {
        var cpu = new CpuEngine();
        var other = new CpuEngine();
        var tensor = new Tensor<float>(new[] { 1, 1 }, new Vector<float>(new[] { 1.001f }));
        float Product(CpuEngine engine) => engine.TensorMatMul(tensor, tensor).GetFlat(0);
        float full = Product(cpu);
        Assert.Throws<NotSupportedException>(() => cpu.EnterCpuMatMulAutocast(PrecisionMode.Float8E4M3));
        Assert.Throws<NotSupportedException>(() => cpu.EnterCpuMatMulAutocast(PrecisionMode.Float8E5M2));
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
