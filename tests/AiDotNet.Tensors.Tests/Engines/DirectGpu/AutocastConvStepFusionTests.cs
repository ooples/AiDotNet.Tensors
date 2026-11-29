#if NETCOREAPP
using System;
using System.Linq;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using Xunit.Abstractions;

namespace AiDotNet.Tensors.Tests.Engines.DirectGpu;

/// <summary>
/// #1751: two passes the FP16 autocast convolution saves on CUDA, each meant to be exact.
/// <list type="bullet">
/// <item>The forward widens its 16-bit output with the bias add and a ReLU folded in
/// (<c>fftg_transpose_to_f32_bias_act</c>), instead of widening and then running <c>conv2d_bias_add</c> and the
/// activation over the whole FP32 output. The fold must be bit-identical to the three passes, forward and through the
/// tape, on every shape the channels-last route takes (ragged channel counts, planes that are not a multiple of the
/// 32x32 tile, one output channel), and agree with the CPU convolution of the rounded operands.</item>
/// <item>Inside a compiled step a backward pass reads the 16-bit filter and input the forward narrowed instead of
/// narrowing them again. Trained with and without it, the losses and gradients must be bit-identical.</item>
/// </list>
/// </summary>
[Collection("DirectGpuSerial")]
public sealed class AutocastConvStepFusionTests : IDisposable
{
    private readonly ITestOutputHelper _output;
    private readonly IEngine _prior = AiDotNetEngine.Current;
    private readonly bool _priorFold = CudaBackend.ChannelsLastEpilogueFold;
    private readonly bool _priorReuse = DirectGpuTensorEngine.ReuseForwardNarrowings;
    private readonly bool _priorDeterministic = AiDotNetEngine.DeterministicMode;

    public AutocastConvStepFusionTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        CudaBackend.ChannelsLastEpilogueFold = _priorFold;
        DirectGpuTensorEngine.ReuseForwardNarrowings = _priorReuse;
        AiDotNetEngine.SetDeterministicMode(_priorDeterministic);
        AiDotNetEngine.Current = _prior;
        DirectGpuTensorEngine.AutocastConvOverride = null;
    }

    private static DirectGpuTensorEngine RequireChannelsLastCudnnEngine()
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
        if (!engine.IsGpuAvailable
            || engine.GetBackend() is not CudaBackend
            || !engine.SupportsEffectiveAutocastConv(PrecisionMode.Float16)
            || engine.GetBackend() is not AiDotNet.Tensors.Engines.DirectGpu.IChannelsLastMixedConvBackend channelsLast
            || !channelsLast.SupportsChannelsLastMixedConv(GpuMixedPrecisionDataType.Half))
        {
            engine.Dispose();
            Skip.If(true, "Needs CUDA with cuDNN channels-last FP16 tensor-core convolution.");
        }
        DirectGpuTensorEngine.AutocastConvOverride = true;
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

    private static void AssertBitIdentical(float[] expected, float[] actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(BitConverter.SingleToInt32Bits(expected[i]) == BitConverter.SingleToInt32Bits(actual[i]),
                $"{what}: element {i} differs ({expected[i]:R} vs {actual[i]:R})");
    }

    // Relative to the reference's largest magnitude: FP16 output rounding is 2^-11, plus accumulation order.
    private static void AssertClose(float[] reference, float[] actual, string what)
    {
        Assert.Equal(reference.Length, actual.Length);
        double scale = Math.Max(1e-6, reference.Max(v => Math.Abs((double)v)));
        double worst = 0;
        for (int i = 0; i < reference.Length; i++) worst = Math.Max(worst, Math.Abs((double)reference[i] - actual[i]));
        Assert.True(worst <= 2e-3 * scale, $"{what}: max |gpu - ref| {worst:E3} exceeds {2e-3 * scale:E3}");
    }

    public static TheoryData<int, int, int, int, int, int, int> Shapes => new()
    {
        // batch, inC, outC, size, kernel, stride, pad
        { 2, 16, 32, 12, 3, 1, 1 },
        { 3, 8, 16, 11, 3, 2, 1 },    // stride 2, odd plane (121 positions: not a multiple of the 32-row tile)
        { 2, 32, 16, 9, 1, 1, 0 },    // 1x1
        { 4, 3, 24, 16, 5, 2, 2 },    // 3 input channels (padded to 8 for the tensor cores)
        { 2, 5, 12, 10, 3, 1, 1 },    // neither channel count a multiple of 8
        { 3, 64, 1, 4, 4, 1, 0 },     // one output channel over a 1x1 output plane
        { 1, 8, 40, 33, 3, 1, 1 },    // 40 output channels (past one 32-column tile), 33x33 plane (1089 rows)
        { 64, 1, 32, 28, 3, 1, 1 },   // the parity CNN's stem: one input channel, batch 64
    };

    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void FoldedEpilogue_IsBitIdenticalToTheSeparatePasses_AndMatchesTheRoundedReference(int batch, int inC,
        int outC, int size, int k, int stride, int pad)
    {
        using var engine = RequireChannelsLastCudnnEngine();
        var x = Random([batch, inC, size, size], 11 + size);
        var w = Random([outC, inC, k, k], 12 + size, 0.3f);
        var b = Random([outC], 13 + size, 0.5f);
        var cpu = new CpuEngine();
        foreach (var activation in new[] { FusedActivationType.None, FusedActivationType.ReLU })
        foreach (var bias in new[] { b, null })
        {
            string what = $"[{batch},{inC},{size},{size}] k{k} s{stride} p{pad} -> {outC} {activation} bias={bias is not null}";
            float[] Run(bool fold, out long folded)
            {
                CudaBackend.ChannelsLastEpilogueFold = fold;
                long before = CudaBackend.ChannelsLastEpilogueWidenings;
                using (new AutocastScope(PrecisionMode.Float16))
                {
                    var y = engine.FusedConv2D(x, w, bias, stride, stride, pad, pad, 1, 1, activation).ToArray();
                    folded = CudaBackend.ChannelsLastEpilogueWidenings - before;
                    return y;
                }
            }

            var separate = Run(fold: false, out long separateFolds);
            var fused = Run(fold: true, out long fusedFolds);
            Assert.Equal(0, separateFolds);
            Assert.Equal(1, fusedFolds);
            AssertBitIdentical(separate, fused, what);
            var reference = cpu.FusedConv2D(Rounded(x), Rounded(w), bias, stride, stride, pad, pad, 1, 1, activation)
                .ToArray();
            AssertClose(reference, fused, what);
            _output.WriteLine(what + ": bit-identical");
        }
    }

    // NaN and infinities reach the epilogue as the separate passes see them: the bias add and relu_nan_safe propagate
    // NaN, and +-Inf clamp or pass as ReLU does.
    [SkippableFact]
    public void FoldedEpilogue_PropagatesNaNAndInfinityAsTheSeparatePassesDo()
    {
        using var engine = RequireChannelsLastCudnnEngine();
        var x = Random([2, 8, 6, 6], 21);
        x[0] = float.NaN;
        x[40] = float.PositiveInfinity;
        x[100] = float.NegativeInfinity;
        var w = Random([16, 8, 1, 1], 22, 0.3f);
        var b = Random([16], 23);
        float[] Run(bool fold)
        {
            CudaBackend.ChannelsLastEpilogueFold = fold;
            using (new AutocastScope(PrecisionMode.Float16))
                return engine.FusedConv2D(x, w, b, 1, 1, 0, 0, 1, 1, FusedActivationType.ReLU).ToArray();
        }

        var separate = Run(fold: false);
        var fused = Run(fold: true);
        Assert.Contains(separate, float.IsNaN);
        AssertBitIdentical(separate, fused, "non-finite inputs");
    }

    // The fold changes only the forward's last pass: tape gradients through a biased ReLU convolution are bit-identical.
    [SkippableFact]
    public void TapeGradients_ThroughTheFoldedEpilogue_AreBitIdentical()
    {
        using var engine = RequireChannelsLastCudnnEngine();
        AiDotNetEngine.Current = engine;
        var x = Random([2, 8, 10, 10], 31);
        var w = Random([16, 8, 3, 3], 32, 0.3f);
        var b = Random([16], 33, 0.2f);
        (float[] Dx, float[] Dw, float[] Db) Grads(bool fold)
        {
            CudaBackend.ChannelsLastEpilogueFold = fold;
            using (new AutocastScope(PrecisionMode.Float16))
            using (var tape = new GradientTape<float>())
            {
                var y = engine.FusedConv2D(x, w, b, 1, 1, 1, 1, 1, 1, FusedActivationType.ReLU);
                var loss = engine.ReduceSum(engine.TensorMultiply(y, y), null);
                var g = tape.ComputeGradients(loss, sources: new[] { x, w, b });
                return (g[x].ToArray(), g[w].ToArray(), g[b].ToArray());
            }
        }

        var separate = Grads(fold: false);
        var fused = Grads(fold: true);
        AssertBitIdentical(separate.Dx, fused.Dx, "dX");
        AssertBitIdentical(separate.Dw, fused.Dw, "dW");
        AssertBitIdentical(separate.Db, fused.Db, "db");
    }

    // A compiled FP16 conv net: its backward passes read the filters and inputs the forward narrowed (the counter), and
    // the losses and gradients are bit-identical to narrowing them again. Deterministic mode pins cuDNN to algorithms
    // without atomics, so two runs of the same passes agree bit for bit.
    [SkippableFact]
    public void CompiledStep_ReusesTheForwardsNarrowedOperands_BitIdentically()
    {
        using var engine = RequireChannelsLastCudnnEngine();
        AiDotNetEngine.SetDeterministicMode(true);
        const int batch = 4, steps = 4;

        (float[] Losses, float[][] Grads, long Reused) Train(bool reuse)
        {
            DirectGpuTensorEngine.ReuseForwardNarrowings = reuse;
            AiDotNetEngine.Current = engine;
            var x = Random([batch, 3, 16, 16], 41).Gpu();
            var w1 = Random([16, 3, 3, 3], 42, 0.3f).Gpu();
            var b1 = Random([16], 43, 0.1f).Gpu();
            var w2 = Random([24, 16, 3, 3], 44, 0.1f).Gpu();
            var b2 = Random([24], 45, 0.1f).Gpu();
            var w3 = Random([8, 24, 1, 1], 46, 0.2f).Gpu();
            using var scope16 = new AutocastScope(PrecisionMode.Float16);
            AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlan<float> plan;
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.Enable())
            {
                var h1 = engine.FusedConv2D(x, w1, b1, 1, 1, 1, 1, 1, 1, FusedActivationType.ReLU);
                var h2 = engine.FusedConv2D(h1, w2, b2, 2, 2, 1, 1, 1, 1, FusedActivationType.ReLU);
                var h3 = engine.Conv2D(h2, w3, new[] { 1, 1 }, new[] { 0, 0 }, new[] { 1, 1 });
                engine.ReduceSum(engine.TensorMultiply(h3, h3), new[] { 0, 1, 2, 3 }, keepDims: false);
                plan = scope.CompileTraining(new[] { w1, b1, w2, b2, w3 });
            }
            plan.ConfigureOptimizer(AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGD, 1e-3);
            long reusedBefore = StepScratchPool.ReusedForwardNarrowings;
            var losses = new float[steps];
            float[][] grads = [];
            using (plan)
                for (int st = 0; st < steps; st++)
                {
                    losses[st] = plan.Step().ToArray()[0];
                    grads = plan.Gradients.Select(g => g.ToArray()).ToArray();
                }
            return (losses, grads, StepScratchPool.ReusedForwardNarrowings - reusedBefore);
        }

        var again = Train(reuse: false);
        var reused = Train(reuse: true);
        _output.WriteLine($"backward narrowings reused: {reused.Reused} (off: {again.Reused})");
        Assert.Equal(0, again.Reused);
        Assert.True(reused.Reused > 0, "no backward pass read the forward's narrowed operands");
        AssertBitIdentical(again.Losses, reused.Losses, "losses");
        Assert.Equal(5, again.Grads.Length);   // every parameter's gradient, so the loop below compares all five
        Assert.Equal(5, reused.Grads.Length);
        for (int i = 0; i < again.Grads.Length; i++) AssertBitIdentical(again.Grads[i], reused.Grads[i], $"gradient {i}");
    }
}
#endif
