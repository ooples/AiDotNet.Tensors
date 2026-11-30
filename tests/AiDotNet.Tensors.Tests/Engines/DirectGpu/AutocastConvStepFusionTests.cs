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
/// narrowing them again (on a ping-pong plan's odd replays too, through the copies mirrored for its second weights);
/// a linear layer's backward GEMMs read the casts of its input and weights its forward kept. Trained with and without
/// either, the losses and gradients must be bit-identical.</item>
/// <item>A convolution's backward prologue (the ReLU backward, the bias gradient and dY's 16-bit channels-last copy)
/// runs in one pass: the pre-activation gradient and the copy bit-identical to the separate passes, the bias gradient
/// a sum of the same values in another fixed order.</item>
/// <item>16-bit channels-last passes run the cuDNN backend-API engine plan timed fastest: the same convolution as the
/// legacy algorithm's to accumulation order.</item>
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
    private readonly bool _priorPrologue = CudaBackend.ConvBackwardPrologueEnabled;
    private readonly bool _priorEnginePlans = CuDnnConvolution.ChannelsLastEnginePlans;
    private readonly bool _priorGemmCasts = DirectGpuTensorEngine.ReuseLinearGemmCasts;

    public AutocastConvStepFusionTests(ITestOutputHelper output) => _output = output;

    public void Dispose()
    {
        CudaBackend.ChannelsLastEpilogueFold = _priorFold;
        DirectGpuTensorEngine.ReuseForwardNarrowings = _priorReuse;
        CudaBackend.ConvBackwardPrologueEnabled = _priorPrologue;
        CuDnnConvolution.ChannelsLastEnginePlans = _priorEnginePlans;
        DirectGpuTensorEngine.ReuseLinearGemmCasts = _priorGemmCasts;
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
        const int batch = 4, steps = 6;

        (float[] Losses, float[][] Grads, long Reused, long Mirrored) Train(bool reuse)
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
            long mirroredBefore = StepScratchPool.MirroredNarrowedOperands;
            var losses = new float[steps];
            float[][] grads = [];
            using (plan)
                for (int st = 0; st < steps; st++)
                {
                    losses[st] = plan.Step().ToArray()[0];
                    grads = plan.Gradients.Select(g => g.ToArray()).ToArray();
                }
            return (losses, grads, StepScratchPool.ReusedForwardNarrowings - reusedBefore,
                StepScratchPool.MirroredNarrowedOperands - mirroredBefore);
        }

        var again = Train(reuse: false);
        var reused = Train(reuse: true);
        _output.WriteLine($"backward narrowings reused: {reused.Reused} (off: {again.Reused}); mirrored copies: " +
                          $"{reused.Mirrored} (off: {again.Mirrored})");
        Assert.Equal(0, again.Reused);
        Assert.Equal(0, again.Mirrored);
        Assert.True(reused.Reused > 0, "no backward pass read the forward's narrowed operands");
        // The odd-parity graph binds the second weight buffers: each kept filter copy got a twin for them.
        Assert.True(reused.Mirrored > 0, "no narrowed copy was mirrored for the ping-pong plan's second weights");
        AssertBitIdentical(again.Losses, reused.Losses, "losses");
        Assert.Equal(5, again.Grads.Length);   // every parameter's gradient, so the loop below compares all five
        Assert.Equal(5, reused.Grads.Length);
        for (int i = 0; i < again.Grads.Length; i++) AssertBitIdentical(again.Grads[i], reused.Grads[i], $"gradient {i}");
    }

    // A compiled FP16 MLP: each linear backward reads the casts of its input and weights its forward kept (the counter)
    // and casts its output gradient once for both GEMMs; the losses and gradients are bit-identical to casting every
    // GEMM operand afresh.
    [SkippableFact]
    public void CompiledStep_LinearBackwardReadsTheForwardsGemmCasts_BitIdentically()
    {
        using var engine = RequireChannelsLastCudnnEngine();
        AiDotNetEngine.SetDeterministicMode(true);
        const int rows = 64, width = 96, steps = 6;

        (float[] Losses, float[][] Grads, long Reused) Train(bool reuse)
        {
            DirectGpuTensorEngine.ReuseLinearGemmCasts = reuse;
            AiDotNetEngine.Current = engine;
            var x = Random([rows, width], 61);
            var y = Random([rows, 10], 62);
            var w1 = Random([width, 128], 63, 0.1f).Gpu();
            var b1 = Random([128], 64, 0.1f).Gpu();
            var w2 = Random([128, 10], 65, 0.1f).Gpu();
            var b2 = Random([10], 66, 0.1f).Gpu();
            var parameters = new[] { w1, b1, w2, b2 };
            using var scope16 = new AutocastScope(PrecisionMode.Float16);
            AiDotNet.Tensors.Engines.Compilation.ICompiledTrainingPlan<float> plan;
            using (var scope = AiDotNet.Tensors.Engines.Compilation.GraphMode.EnableTraining(parameters))
            {
                var h = engine.FusedLinear(x, w1, b1, FusedActivationType.ReLU);
                engine.TensorMSELoss(engine.FusedLinear(h, w2, b2, FusedActivationType.None), y);
                plan = scope.CompileTraining(parameters);
            }
            plan.ConfigureOptimizer(AiDotNet.Tensors.Engines.Compilation.OptimizerType.SGD, 1e-2);
            long before = StepScratchPool.ReusedForwardNarrowings;
            var losses = new float[steps];
            float[][] grads = [];
            using (plan)
                for (int st = 0; st < steps; st++)
                {
                    losses[st] = plan.Step().ToArray()[0];
                    grads = plan.Gradients.Select(g => g.ToArray()).ToArray();
                }
            return (losses, grads, StepScratchPool.ReusedForwardNarrowings - before);
        }

        var fresh = Train(reuse: false);
        var kept = Train(reuse: true);
        _output.WriteLine($"GEMM casts reused: {kept.Reused} (off: {fresh.Reused})");
        Assert.Equal(0, fresh.Reused);
        Assert.True(kept.Reused > 0, "no linear backward read its forward's GEMM casts");
        AssertBitIdentical(fresh.Losses, kept.Losses, "losses");
        for (int i = 0; i < fresh.Grads.Length; i++) AssertBitIdentical(fresh.Grads[i], kept.Grads[i], $"gradient {i}");
    }

    public static TheoryData<int, int, int> PrologueShapes => new()
    {
        // batch, channels, spatial
        { 2, 16, 144 },
        { 3, 40, 1089 },   // channels past one 32-row tile, a plane that is not a multiple of 32
        { 64, 32, 784 },   // the parity CNN's first convolution
        { 1, 5, 7 },       // smaller than one tile both ways
        { 2, 64, 49 },
    };

    // The fused prologue against the passes it replaces, on the backend: relu_backward's gradient and the channels-last
    // narrowing of it bit for bit, and the bias gradient against a double-precision sum of that gradient.
    [SkippableTheory]
    [MemberData(nameof(PrologueShapes))]
    public void BackwardPrologue_MatchesTheSeparatePasses(int batch, int channels, int spatial)
    {
        using var engine = RequireChannelsLastCudnnEngine();
        var backend = (CudaBackend)engine.GetBackend()!;
        var prologue = (AiDotNet.Tensors.Engines.DirectGpu.IConvBackwardPrologueBackend)backend;
        var layout = (AiDotNet.Tensors.Engines.DirectGpu.IChannelsLastMixedConvBackend)backend;
        var fft = (AiDotNet.Tensors.Engines.DirectGpu.IGenericFftBackend)backend;
        int n = batch * channels * spatial;
        var dy = Random([n], 71 + n).ToArray();
        var y = Random([n], 72 + n).ToArray();
        for (int i = 0; i < n; i++) y[i] = i % 7 == 0 ? 0f : Math.Max(0f, y[i]);   // ReLU outputs, some exactly 0
        foreach (bool relu in new[] { true, false })
        {
            string what = $"[{batch},{channels},{spatial}] relu={relu}";
            using var g = backend.AllocateBuffer(dy);
            using var o = backend.AllocateBuffer(y);
            using var pre = backend.AllocateBuffer(n);
            using var narrowed = backend.AllocateBuffer((n + 1) / 2);
            using var scratch = backend.AllocateBuffer(prologue.ConvBackwardPrologueScratchFloats(batch, channels, spatial));
            using var bias = backend.AllocateBuffer(channels);
            long before = CudaBackend.ConvBackwardPrologues;
            Assert.True(prologue.TryConvBackwardPrologue(g, o, pre, narrowed, scratch, bias, batch, channels, spatial,
                GpuMixedPrecisionDataType.Half, relu), what);
            Assert.Equal(1, CudaBackend.ConvBackwardPrologues - before);

            using var preRef = backend.AllocateBuffer(n);
            using var narrowedRef = backend.AllocateBuffer((n + 1) / 2);
            if (relu) backend.ReluBackward(g, o, preRef, n);
            else backend.Copy(g, preRef, n);
            layout.NarrowToChannelsLast(preRef, narrowedRef, batch, channels, spatial, GpuMixedPrecisionDataType.Half);
            using var wide = backend.AllocateBuffer(n);
            using var wideRef = backend.AllocateBuffer(n);
            fft.ConvertFftStorageToFloat(narrowed, wide, n, global::AiDotNet.Tensors.Engines.DirectGpu.FftElementType.Float16);
            fft.ConvertFftStorageToFloat(narrowedRef, wideRef, n, global::AiDotNet.Tensors.Engines.DirectGpu.FftElementType.Float16);
            var preHost = backend.DownloadBuffer(pre);
            AssertBitIdentical(backend.DownloadBuffer(preRef), preHost, what + " pre-activation gradient");
            AssertBitIdentical(backend.DownloadBuffer(wideRef), backend.DownloadBuffer(wide), what + " narrowed copy");

            var biasHost = backend.DownloadBuffer(bias);
            for (int c = 0; c < channels; c++)
            {
                double sum = 0, magnitude = 0;
                for (int b = 0; b < batch; b++)
                for (int s2 = 0; s2 < spatial; s2++)
                {
                    double v = preHost[(b * channels + c) * spatial + s2];
                    sum += v;
                    magnitude += Math.Abs(v);
                }
                Assert.True(Math.Abs(biasHost[c] - sum) <= 1e-5 * Math.Max(1, magnitude),
                    $"{what} bias[{c}]: {biasHost[c]:R} vs {sum:R}");
            }
        }
    }

    // A compiled FP16 net of biased ReLU convolutions: their backward prologues run fused (the counter), the loss and
    // the filter gradients are bit-identical to the separate passes (the same dY copy reaches the same convolutions),
    // and the bias gradients agree to summation order.
    [SkippableFact]
    public void CompiledStep_FusedBackwardPrologue_MatchesTheSeparatePasses()
    {
        using var engine = RequireChannelsLastCudnnEngine();
        AiDotNetEngine.SetDeterministicMode(true);
        const int batch = 4;

        (float Loss, float[][] Grads, long Fused) Train(bool fused)
        {
            CudaBackend.ConvBackwardPrologueEnabled = fused;
            AiDotNetEngine.Current = engine;
            var x = Random([batch, 3, 16, 16], 81).Gpu();
            var w1 = Random([16, 3, 3, 3], 82, 0.3f).Gpu();
            var b1 = Random([16], 83, 0.1f).Gpu();
            var w2 = Random([40, 16, 3, 3], 84, 0.1f).Gpu();
            var b2 = Random([40], 85, 0.1f).Gpu();
            var w3 = Random([8, 40, 1, 1], 86, 0.2f).Gpu();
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
            long before = engine.ConvBackwardPrologueCount;
            using (plan)
            {
                float loss = plan.Step().ToArray()[0];
                return (loss, plan.Gradients.Select(g => g.ToArray()).ToArray(), engine.ConvBackwardPrologueCount - before);
            }
        }

        var separate = Train(fused: false);
        var fused = Train(fused: true);
        _output.WriteLine($"fused prologues: {fused.Fused} (off: {separate.Fused})");
        Assert.Equal(0, separate.Fused);
        Assert.True(fused.Fused >= 2, $"expected both biased convolutions' prologues fused, got {fused.Fused}");
        Assert.Equal(separate.Loss, fused.Loss);
        foreach (int i in new[] { 0, 2, 4 }) AssertBitIdentical(separate.Grads[i], fused.Grads[i], $"filter gradient {i}");
        foreach (int i in new[] { 1, 3 }) AssertClose(separate.Grads[i], fused.Grads[i], $"bias gradient {i}");
    }

    // Each 16-bit channels-last pass on the engine plan cuDNN's backend API timed fastest (the counter) against the
    // legacy algorithm, on fresh engines (plans are kept per backend): forward and both gradients agree to accumulation
    // order.
    [SkippableTheory]
    [MemberData(nameof(Shapes))]
    public void EnginePlans_MatchTheLegacyAlgorithms(int batch, int inC, int outC, int size, int k, int stride, int pad)
    {
        var x = Random([batch, inC, size, size], 91 + size);
        var w = Random([outC, inC, k, k], 92 + size, 0.3f);
        var b = Random([outC], 93 + size, 0.5f);
        (float[] Y, float[] Dx, float[] Dw, float[] Db, long Tried, long Built) Run(bool enginePlans)
        {
            CuDnnConvolution.ChannelsLastEnginePlans = enginePlans;
            using var engine = RequireChannelsLastCudnnEngine();
            AiDotNetEngine.Current = engine;
            long before = CuDnnConvolution.ChannelsLastEnginePlansBuilt;
            long triedBefore = CuDnnConvolution.ChannelsLastEnginePlansTried;
            using (new AutocastScope(PrecisionMode.Float16))
            using (var tape = new GradientTape<float>())
            {
                var y = engine.FusedConv2D(x, w, b, stride, stride, pad, pad, 1, 1, FusedActivationType.ReLU);
                var loss = engine.ReduceSum(engine.TensorMultiply(y, y), null);
                var g = tape.ComputeGradients(loss, sources: new[] { x, w, b });
                return (y.ToArray(), g[x].ToArray(), g[w].ToArray(), g[b].ToArray(),
                    CuDnnConvolution.ChannelsLastEnginePlansTried - triedBefore,
                    CuDnnConvolution.ChannelsLastEnginePlansBuilt - before);
            }
        }

        var legacy = Run(enginePlans: false);
        var plans = Run(enginePlans: true);
        string what = $"[{batch},{inC},{size},{size}] k{k} s{stride} p{pad} -> {outC}";
        _output.WriteLine($"{what}: engine plans tried {plans.Tried}, built {plans.Built} (off: {legacy.Tried}, {legacy.Built})");
        Assert.Equal(0, legacy.Tried);
        Assert.Equal(0, legacy.Built);
        // Every shape's passes are offered to the backend API; one may still run the legacy algorithm (no engine
        // survives setup for it, or none is faster), and its results must match all the same. The plain 3x3 shape with
        // tensor-core channel counts is the case every tensor-core cuDNN builds a plan for.
        Assert.True(plans.Tried > 0, what + ": no pass was offered to the engine plans");
        if (inC % 8 == 0 && outC % 8 == 0 && k == 3 && stride == 1)
            Assert.True(plans.Built > 0, what + ": no pass built an engine plan");
        AssertClose(legacy.Y, plans.Y, what + " y");
        AssertClose(legacy.Dx, plans.Dx, what + " dX");
        AssertClose(legacy.Dw, plans.Dw, what + " dW");
        AssertClose(legacy.Db, plans.Db, what + " db");
    }
}
#endif
