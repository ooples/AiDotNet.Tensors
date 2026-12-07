#if NETCOREAPP
using System;
using System.Linq;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// #1751: under an FP16 <see cref="AutocastScope"/> a linear layer runs as torch.autocast runs it -- forward and both
/// gradient GEMMs on operands rounded to FP16, accumulated in FP32. Before, the forward multiplied the FP32 operands
/// (the fused-linear kernels) while the gradients went through materialized transposes and planner conversions.
/// Checked against the CPU on the rounded operands: forward over ragged shapes and activations, tape gradients, and a
/// compiled training step against the eager tape.
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class AutocastLinearGemmCastTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly IEngine _prior = AiDotNetEngine.Current;
    private readonly bool _priorCast = DirectGpuTensorEngine.s_autocastLinearGemmCast;

    public AutocastLinearGemmCastTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        DirectGpuTensorEngine.s_autocastLinearGemmCast = _priorCast;
        AiDotNetEngine.Current = _prior;
    }

    private static DirectGpuTensorEngine RequireCublasEngine()
    {
        Skip.IfNot(CudaBackend.IsCudaAvailable, "CUDA is not available.");
        DirectGpuTensorEngine engine;
        try
        {
            engine = new DirectGpuTensorEngine();
        }
        catch (Exception ex) when (ex is PlatformNotSupportedException or DllNotFoundException)
        {
            throw new SkipException("GPU backend did not resolve: " + ex.Message);
        }
        if (!engine.IsGpuAvailable || engine.GetBackend() is not CudaBackend)
        {
            engine.Dispose();
            Skip.If(true, "Needs the CUDA backend.");
        }
        try
        {
            using (engine.EnterMatMulAutocast(PrecisionMode.Float16)) { }
        }
        catch (GpuCapabilityUnavailableException ex)
        {
            engine.Dispose();
            throw new SkipException("FP16 matmul autocast unavailable: " + ex.Message);
        }
        return engine;
    }

    private static Tensor<float> Random(int[] shape, int seed, float scale = 1f)
    {
        var rng = new Random(seed);
        var t = new Tensor<float>(shape);
        for (int i = 0; i < t.Length; i++) t[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
        return t;
    }

    private static Tensor<float> Rounded(Tensor<float> t)
    {
        var r = new Tensor<float>(t._shape);
        for (int i = 0; i < t.Length; i++) r[i] = (float)(Half)t[i];
        return r;
    }

    private static double MaxError(float[] reference, float[] actual)
    {
        Assert.Equal(reference.Length, actual.Length);
        double worst = 0;
        for (int i = 0; i < reference.Length; i++)
        {
            Assert.False(float.IsNaN(actual[i]), $"element {i} is NaN");
            worst = Math.Max(worst, Math.Abs((double)reference[i] - actual[i]));
        }
        return worst;
    }

    private static double Scale(float[] reference) => Math.Max(1e-6, reference.Max(v => Math.Abs((double)v)));

    // FP32 accumulation of exactly rounded operands: only summation order separates the GPU from the CPU.
    private static void AssertClose(float[] reference, float[] actual, string what, double relative = 1e-4)
    {
        double worst = MaxError(reference, actual), bound = relative * Scale(reference);
        Assert.True(worst <= bound, $"{what}: max |gpu - ref| {worst:E3} exceeds {bound:E3}");
    }

    public static TheoryData<int, int, int> Shapes => new()
    {
        // rows, in features, out features
        { 1, 1, 1 },
        { 3, 5, 7 },
        { 32, 64, 10 },
        { 64, 800, 16 },     // a CNN head over flattened features
        { 17, 33, 129 },
        { 128, 256, 64 },
        { 2, 4096, 3 },      // long reduction, few outputs (the FP32 path's row-reduce kernel)
        { 300, 24, 40 },     // short reduction (the FP32 path's tiny-K kernel)
    };

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void Forward_MultipliesTheRoundedOperands_InFp32(int m, int k, int n)
    {
        using var engine = RequireCublasEngine();
        var cpu = new CpuEngine();
        var x = Random([m, k], 100 + m + k);
        var w = Random([k, n], 200 + k + n, 0.5f);
        var b = Random([n], 300 + n, 0.5f);
        foreach (var activation in new[] { FusedActivationType.None, FusedActivationType.ReLU, FusedActivationType.Tanh })
        {
            string what = $"[{m},{k}]x[{k},{n}] {activation}";
            var rounded = cpu.FusedLinear(Rounded(x), Rounded(w), b, activation).ToArray();
            var exact = cpu.FusedLinear(x, w, b, activation).ToArray();
            float[] Run(bool cast)
            {
                DirectGpuTensorEngine.s_autocastLinearGemmCast = cast;
                using (new AutocastScope(PrecisionMode.Float16))
                    return engine.FusedLinear(x, w, b, activation).ToArray();
            }

            var autocast = Run(cast: true);
            AssertClose(rounded, autocast, what + " (cast)");
            // The FP32 path it replaces multiplied the unrounded operands.
            var fp32 = Run(cast: false);
            AssertClose(exact, fp32, what + " (fp32 path)");
            _output.WriteLine($"{what}: |cast - rounded ref| {MaxError(rounded, autocast):E2}, "
                + $"|cast - fp32 ref| {MaxError(exact, autocast):E2}");
        }
    }

    // dY reaches both gradient GEMMs rounded, as the weight and input do: dX = r(dY)·r(W)ᵀ, dW = r(X)ᵀ·r(dY); the bias
    // gradient is dY's FP32 column sum.
    [SkippableTheory]
    [InlineData(32, 64, 10)]
    [InlineData(17, 33, 129)]
    [InlineData(64, 800, 16)]
    [InlineData(5, 3, 2)]
    public void TapeGradients_AreProductsOfTheRoundedOperands(int m, int k, int n)
    {
        using var engine = RequireCublasEngine();
        AiDotNetEngine.Current = engine;
        DirectGpuTensorEngine.s_autocastLinearGemmCast = true;
        var cpu = new CpuEngine();
        var x = Random([m, k], 1 + m);
        var w = Random([k, n], 2 + k, 0.5f);
        var b = Random([n], 3 + n, 0.5f);
        foreach (var activation in new[] { FusedActivationType.None, FusedActivationType.ReLU })
        {
            float[] y, dx, dw, db;
            using (new AutocastScope(PrecisionMode.Float16))
            using (var tape = new GradientTape<float>())
            {
                var yt = engine.FusedLinear(x, w, b, activation);
                var loss = engine.ReduceSum(engine.TensorMultiply(yt, yt), null);
                var g = tape.ComputeGradients(loss, sources: new[] { x, w, b });
                y = yt.ToArray();
                dx = g[x].ToArray();
                dw = g[w].ToArray();
                db = g[b].ToArray();
            }

            // d(sum y²)/d(pre-activation) = 2y: for ReLU it is 0 exactly where y is.
            var dy = new Tensor<float>([m, n]);
            for (int i = 0; i < dy.Length; i++) dy[i] = 2 * y[i];
            var rdy = Rounded(dy);
            string what = $"[{m},{k}]x[{k},{n}] {activation}";
            AssertClose(cpu.TensorMatMul(rdy, cpu.TensorTranspose(Rounded(w))).ToArray(), dx, what + " dX");
            AssertClose(cpu.TensorMatMul(cpu.TensorTranspose(Rounded(x)), rdy).ToArray(), dw, what + " dW");
            AssertClose(cpu.ReduceSum(dy, new[] { 0 }, keepDims: false).ToArray(), db, what + " db");
        }
    }

    // A compiled FP16 MLP step (resident forward and gradient GEMMs, CUDA graph) against the eager tape: same loss and
    // gradients up to FP32 summation order.
    [SkippableFact]
    public void CompiledStep_MatchesTheEagerAutocastTape()
    {
        using var engine = RequireCublasEngine();
        AiDotNetEngine.Current = engine;
        DirectGpuTensorEngine.s_autocastLinearGemmCast = true;
        const int batch = 24;
        var xh = Random([batch, 40], 51);
        var w1h = Random([40, 48], 52, 0.3f);
        var b1h = Random([48], 53, 0.1f);
        var w2h = Random([48, 6], 54, 0.3f);
        var b2h = Random([6], 55, 0.1f);

        float eagerLoss;
        float[][] eagerGrads;
        using (new AutocastScope(PrecisionMode.Float16))
        using (var tape = new GradientTape<float>())
        {
            var h = engine.FusedLinear(xh, w1h, b1h, FusedActivationType.ReLU);
            var o = engine.FusedLinear(h, w2h, b2h, FusedActivationType.None);
            var loss = engine.ReduceSum(engine.TensorMultiply(o, o), new[] { 0, 1 }, keepDims: false);
            var g = tape.ComputeGradients(loss, sources: new[] { w1h, b1h, w2h, b2h });
            eagerLoss = loss.ToArray()[0];
            eagerGrads = new[] { g[w1h].ToArray(), g[b1h].ToArray(), g[w2h].ToArray(), g[b2h].ToArray() };
        }

        var x = xh.Clone().Gpu();
        var w1 = w1h.Clone().Gpu();
        var b1 = b1h.Clone().Gpu();
        var w2 = w2h.Clone().Gpu();
        var b2 = b2h.Clone().Gpu();
        using var scope16 = new AutocastScope(PrecisionMode.Float16);
        AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlan<float> plan;
        var trainedParameters = new[] { w1, b1, w2, b2 };
        // A training trace enters through EnableTraining, which privatizes the copy-on-write parameters first.
        using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.EnableTraining(trainedParameters))
        {
            var h = engine.FusedLinear(x, w1, b1, FusedActivationType.ReLU);
            var o = engine.FusedLinear(h, w2, b2, FusedActivationType.None);
            engine.ReduceSum(engine.TensorMultiply(o, o), new[] { 0, 1 }, keepDims: false);
            plan = scope.CompileTraining(trainedParameters);
        }
        plan.ConfigureOptimizer(AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGD, 0.0);
        using (plan)
        {
            for (int step = 0; step < 3; step++)   // zero learning rate: every step sees the initial weights
            {
                float loss = plan.Step().ToArray()[0];
                Assert.True(Math.Abs(loss - eagerLoss) <= 1e-4 * Math.Abs(eagerLoss), $"step {step}: loss {loss:R} vs eager {eagerLoss:R}");
                var grads = plan.Gradients.Select(g => g.ToArray()).ToArray();
                Assert.Equal(eagerGrads.Length, grads.Length);
                for (int i = 0; i < grads.Length; i++) AssertClose(eagerGrads[i], grads[i], $"step {step} gradient {i}");
            }
        }
    }
}
#endif
