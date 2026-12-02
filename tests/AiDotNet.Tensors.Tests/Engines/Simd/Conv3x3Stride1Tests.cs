// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET5_0_OR_GREATER
using System;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Simd;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tensors.Tests.Engines.Simd;

/// <summary>
/// The 3x3 stride-1 padding-1 route (<see cref="Conv3x3Stride1"/>): Winograd F(2x2, 3x3) and the small-plane GEMMs
/// against a double-precision direct sum, for the forward and both gradients, written and accumulated, on planes that are
/// and are not multiples of the tile and on shapes that reach every blocking and GEMM tail. Each is also held to at least
/// the accuracy of an FP32 direct sum in the plain order (what the routes replace), measured against the exact result.
/// Then the routing itself and the engine's entry points.
/// </summary>
[Collection("BlasManaged-Stats-Serial")]
public class Conv3x3Stride1Tests
{
    private static bool KernelsRun =>
        System.Runtime.Intrinsics.X86.Avx2.IsSupported && System.Runtime.Intrinsics.X86.Fma.IsSupported;

    public static TheoryData<int, int, int, int, int> WinogradShapes => new()
    {
        { 4, 16, 16, 8, 8 },      // the narrowest layer it takes
        { 3, 16, 24, 9, 11 },     // odd plane: partial tiles on both edges; 24 output columns (16 + an 8-wide tail)
        { 3, 24, 32, 14, 14 },
        { 1, 16, 40, 30, 33 },    // 15 tiles a row -> bands of 2 tile rows, the last partial; 40 columns (32 + 8)
        { 1, 16, 16, 10, 64 },    // 32 tiles a row: one tile row a band, five bands an image
        { 17, 128, 136, 4, 4 },   // whole images per job: 8 images of 4 patches, 8, then 1
        { 18, 64, 64, 3, 5 },     // 2x3 tiles an image, 5 images a job (rows not a multiple of the six-row tile)
        { 8, 48, 16, 6, 6 },      // 72 patches in jobs of 27 + 27 + 18
        { 33, 32, 32, 2, 4 },     // 2x4 plane (F(2x2), not small-plane): 66 patches, 16 images a job
        { 16, 128, 128, 4, 4 },   // 64 patches: the few-patch forward and input gradient, the batch-wide weight gradient
        { 4, 128, 144, 8, 8 },    // few-patch over 64 patches (144 = 9 panels of 16); batch-wide rows 64 + 64 + 16
        { 4, 136, 128, 8, 8 },    // few-patch forward, its last weight slab 8 channels; batch-wide with an 8-wide panel
        { 4, 128, 128, 12, 12 },  // 144 patches (past the few-patch limit): patch-blocked forward through packed U,
                                  // batch-wide weight gradient
    };

    public static TheoryData<int, int, int, int, int> SmallPlaneShapes => new()
    {
        { 4, 512, 512, 1, 1 },    // ResNet-18 layer 4 on CIFAR
        { 4, 256, 256, 2, 2 },    // layer 3
        { 1, 8, 8, 1, 1 },
        { 3, 8, 24, 1, 2 },
        { 5, 24, 8, 2, 1 },
        { 7, 72, 136, 2, 2 },     // 136 columns: 2 x 64 + an 8-wide tail; 7 rows (6 + 1)
    };

    [SkippableTheory]
    [MemberData(nameof(WinogradShapes))]
    public void WinogradF23_MatchesTheExactSum_AndBeatsThePlainFp32Sum(int n, int c, int k, int h, int w)
    {
        Skip.IfNot(KernelsRun, "The kernels need AVX2 + FMA.");
        CheckAllPasses(n, c, k, h, w, Conv3x3Stride1.Kernel.WinogradF23,
            (x, wt, y, acc) => WinogradF23.Forward(x, 0, wt, 0, y, 0, acc, n, c, h, w, k),
            (dy, wt, dx, acc) => WinogradF23.BackwardInput(dy, 0, wt, 0, dx, 0, acc, n, c, h, w, k),
            (x, dy, dw, acc) => WinogradF23.BackwardKernel(x, 0, dy, 0, dw, 0, acc, n, c, h, w, k));
    }

#if NET9_0_OR_GREATER
    /// <summary>The 512-bit GEMM tile (run in software where the hardware lacks it) sums every output's products in the
    /// order the 256-bit tile does, on every F(2x2) form, so each pass gives the same bits on either.</summary>
    [SkippableTheory]
    [InlineData(8, 128, 128, 4, 4)]      // few-patch and batch-wide
    [InlineData(2, 128, 144, 6, 6)]      // 144 columns: 32-wide tiles, then a 16-wide tail
    [InlineData(3, 24, 40, 9, 11)]       // patch-blocked, 40 columns: a 32-wide tile and an 8-wide 256-bit tail
    [InlineData(4, 136, 128, 8, 8)]
    public void WinogradF23_512BitTile_GivesTheSameBits(int n, int c, int k, int h, int w)
    {
        Skip.IfNot(KernelsRun, "The kernels need AVX2 + FMA.");
        var rng = new Random(91);
        float[] x = Fill(rng, n * c * h * w), wt = Fill(rng, k * c * 9, 1 / Math.Sqrt(9.0 * c)), dy = Fill(rng, n * k * h * w);
        float[][] Run()
        {
            float[] y = new float[n * k * h * w], dx = new float[n * c * h * w], dw = new float[k * c * 9];
            WinogradF23.Forward(x, 0, wt, 0, y, 0, false, n, c, h, w, k);
            WinogradF23.BackwardInput(dy, 0, wt, 0, dx, 0, false, n, c, h, w, k);
            WinogradF23.BackwardKernel(x, 0, dy, 0, dw, 0, false, n, c, h, w, k);
            return new[] { y, dx, dw };
        }
        bool? previous = SimdGemm.s_forceVector512Direct;
        try
        {
            SimdGemm.s_forceVector512Direct = false;
            var narrow = Run();
            SimdGemm.s_forceVector512Direct = true;
            var wide = Run();
            // Bit patterns, not values: +0 and -0 compare equal as floats.
            for (int i = 0; i < narrow.Length; i++)
                Assert.Equal(System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(narrow[i]).ToArray(),
                    System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(wide[i]).ToArray());
        }
        finally
        {
            SimdGemm.s_forceVector512Direct = previous;
        }
    }
#endif

    /// <summary>The split weight gradient keeps its 32-patch jobs (the forward's 48-patch blocking would regroup its
    /// partials): at batch 16 on 4x4 planes the two partials are images 0-7 and 8-15, so contributions of 2^25 and -2^25
    /// in images 8 and 12 cancel before the 1 of image 0 is added. In 48-patch jobs the 1 is rounded away into 2^25.</summary>
    [SkippableFact]
    public void WinogradF23_SplitWeightGradient_KeepsItsPartialBoundaries()
    {
        Skip.IfNot(KernelsRun, "The kernels need AVX2 + FMA.");
        const int n = 16, c = 64, k = 64, h = 4, w = 4;
        Assert.False(WinogradF23.UsesBatchWideWeightGradient(n, c, k, h, w));
        float[] x = new float[n * c * h * w], dy = new float[n * k * h * w], dw = new float[k * c * 9];
        int pixel = 1 * w + 1;
        foreach (var (image, gradient) in new[] { (0, 1f), (8, 33554432f), (12, -33554432f) })
        {
            x[image * c * h * w + pixel] = 1f;
            dy[image * k * h * w + pixel] = gradient;
        }
        WinogradF23.BackwardKernel(x, 0, dy, 0, dw, 0, false, n, c, h, w, k);
        Assert.Equal(1f, dw[4], 3); // dw[k=0, c=0, centre tap]
    }

    [SkippableTheory]
    [MemberData(nameof(SmallPlaneShapes))]
    public void SmallPlane_MatchesTheExactSum_AndBeatsThePlainFp32Sum(int n, int c, int k, int h, int w)
    {
        Skip.IfNot(KernelsRun, "The kernels need AVX2 + FMA.");
        CheckAllPasses(n, c, k, h, w, Conv3x3Stride1.Kernel.SmallPlane,
            (x, wt, y, acc) => SmallPlaneConv3x3.Forward(x, 0, wt, 0, y, 0, acc, n, c, h, w, k),
            (dy, wt, dx, acc) => SmallPlaneConv3x3.BackwardInput(dy, 0, wt, 0, dx, 0, acc, n, c, h, w, k),
            (x, dy, dw, acc) => SmallPlaneConv3x3.BackwardKernel(x, 0, dy, 0, dw, 0, acc, n, c, h, w, k));
    }

    private static void CheckAllPasses(int n, int c, int k, int h, int w, Conv3x3Stride1.Kernel expectedRoute,
        Action<float[], float[], float[], bool> forward, Action<float[], float[], float[], bool> inputGradient,
        Action<float[], float[], float[], bool> weightGradient)
    {
        // The kernels run directly below; the route only reaches F(2x2) while Winograd is not opted out.
        var route = expectedRoute == Conv3x3Stride1.Kernel.WinogradF23 && !CpuEngineOptions.Winograd
            ? Conv3x3Stride1.Kernel.None : expectedRoute;
        foreach (var pass in new[] { Conv3x3Stride1.Pass.Forward, Conv3x3Stride1.Pass.InputGradient, Conv3x3Stride1.Pass.WeightGradient })
            Assert.Equal(route, Conv3x3Stride1.Choose(pass, n, c, k, h, w, 3, 3, 1, 1, 1, 1, 1, 1));
        var rng = new Random(n * 1000 + c * 10 + k + h * 7 + w);
        float[] x = Fill(rng, n * c * h * w), wt = Fill(rng, k * c * 9, 1 / Math.Sqrt(9.0 * c)), dy = Fill(rng, n * k * h * w);
        var exact = new Reference(n, c, k, h, w, x, wt, dy);
        foreach (bool accumulate in new[] { false, true })
        {
            float[] start = Fill(new Random(5), Math.Max(n * k * h * w, Math.Max(n * c * h * w, k * c * 9)));
            float[] y = start[..(n * k * h * w)], dx = start[..(n * c * h * w)], dw = start[..(k * c * 9)];
            float[] y0 = (float[])y.Clone(), dx0 = (float[])dx.Clone(), dw0 = (float[])dw.Clone();
            forward(x, wt, y, accumulate);
            inputGradient(dy, wt, dx, accumulate);
            weightGradient(x, dy, dw, accumulate);
            AssertClose(exact.Y, exact.YMagnitude, y, accumulate ? y0 : null, "forward");
            AssertClose(exact.Dx, exact.DxMagnitude, dx, accumulate ? dx0 : null, "input gradient");
            AssertClose(exact.Dw, exact.DwMagnitude, dw, accumulate ? dw0 : null, "weight gradient");
            if (accumulate) continue;
            // Relative L2 error against the exact result, against an FP32 direct sum in the plain order.
            AssertAtLeastAsAccurate(exact.Y, y, exact.PlainY(), "forward");
            AssertAtLeastAsAccurate(exact.Dx, dx, exact.PlainDx(), "input gradient");
            AssertAtLeastAsAccurate(exact.Dw, dw, exact.PlainDw(), "weight gradient");
        }
    }

    // |got - (start + exact)| within a few roundings of the products' magnitude (the transforms add a handful).
    private static void AssertClose(double[] exact, double[] magnitude, float[] got, float[]? start, string pass)
    {
        for (int i = 0; i < exact.Length; i++)
        {
            double expected = (start is null ? 0 : start[i]) + exact[i];
            double bound = 16 * Math.Pow(2, -24) * (magnitude[i] + Math.Abs(expected)) + 1e-30;
            Assert.True(Math.Abs(got[i] - expected) <= bound,
                $"{pass}[{i}]: expected {expected:R}, got {got[i]:R} (bound {bound:E2}).");
        }
    }

    private static void AssertAtLeastAsAccurate(double[] exact, float[] got, float[] plain, string pass)
    {
        double norm = 0, e = 0, ep = 0;
        for (int i = 0; i < exact.Length; i++)
        {
            norm += exact[i] * exact[i];
            e += (got[i] - exact[i]) * (got[i] - exact[i]);
            ep += (plain[i] - exact[i]) * (plain[i] - exact[i]);
        }
        double rel = Math.Sqrt(e / norm), plainRel = Math.Sqrt(ep / norm);
        // A 1x1 plane's input gradient sums as few products as the plain order does at small K; allow rounding ties.
        Assert.True(rel <= plainRel * 1.05 + 1e-9,
            $"{pass}: relative error {rel:E3} against the plain FP32 sum's {plainRel:E3}.");
    }

    [SkippableFact]
    public void SmallPlane_LeavesShapesWhosePackedPairsOverflowInt()
    {
        Skip.IfNot(KernelsRun, "The kernels need AVX2 + FMA.");
        // 2x2 weight gradient: 16 pairs x 8,388,608 images x 16 channels = 2^31 packed floats.
        Assert.False(SmallPlaneConv3x3.Applies(8_388_608, 8, 16, 2, 2, 3, 3, 1, 1, 1, 1, 1, 1));
        Assert.True(SmallPlaneConv3x3.Applies(8_388_607, 8, 16, 2, 2, 3, 3, 1, 1, 1, 1, 1, 1));
        Assert.True(SmallPlaneConv3x3.Applies(33_554_431, 8, 16, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1));
    }

    /// <summary>An output sharing storage with its input (a 1x1 plane, C = K, several column jobs) is computed from the
    /// input as it was, by each kernel the route picks.</summary>
    [SkippableTheory]
    [InlineData(4, 192, 1, 1)]    // small plane, centre tap straight into the output
    [InlineData(4, 192, 2, 2)]    // small plane, pixel blocks then scatter
    [InlineData(4, 64, 8, 8)]     // F(2x2)
    public void Route_ReadsAnAliasedInputAsItWas(int n, int c, int h, int w)
    {
        Skip.IfNot(KernelsRun, "The kernels need AVX2 + FMA.");
        var rng = new Random(77);
        float[] x = Fill(rng, n * c * h * w), wt = Fill(rng, c * c * 9, 1 / Math.Sqrt(9.0 * c));
        bool smallPlane = h <= 2 && w <= 2;
        // Only the F(2x2) row depends on the Winograd option; the small-plane rows must always take their kernel.
        Skip.If(!smallPlane && !CpuEngineOptions.Winograd, "Winograd is opted out.");
        Assert.True(Conv3x3Stride1.TryChoose(Conv3x3Stride1.Pass.Forward, n, c, c, h, w, 3, 3, 1, 1, 1, 1, 1, 1,
            out var kernel));
        Assert.Equal(smallPlane ? Conv3x3Stride1.Kernel.SmallPlane : Conv3x3Stride1.Kernel.WinogradF23, kernel);
        var expected = new float[x.Length];
        Conv3x3Stride1.Forward(kernel, x, 0, wt, 0, expected, 0, accumulate: false, n, c, h, w, c);
        var shared = (float[])x.Clone();
        Conv3x3Stride1.Forward(kernel, shared, 0, wt, 0, shared, 0, accumulate: false, n, c, h, w, c);
        Assert.Equal(expected, shared);
        // Input gradient: dy and dx are both [N, C, H, W] when C = K.
        var expectedDx = new float[x.Length];
        Conv3x3Stride1.BackwardInput(kernel, x, 0, wt, 0, expectedDx, 0, accumulate: false, n, c, h, w, c);
        shared = (float[])x.Clone();
        Conv3x3Stride1.BackwardInput(kernel, shared, 0, wt, 0, shared, 0, accumulate: false, n, c, h, w, c);
        Assert.Equal(expectedDx, shared);
        // Weight gradient into storage that starts with x, then with dy (dw [C, C, 3, 3] and the activations differ in
        // length, so the shared buffer holds the longer).
        var dy = Fill(new Random(78), x.Length);
        var expectedDw = new float[c * c * 9];
        Conv3x3Stride1.BackwardKernel(kernel, x, 0, dy, 0, expectedDw, 0, accumulate: false, n, c, h, w, c);
        foreach (bool aliasX in new[] { true, false })
        {
            var buffer = new float[Math.Max(x.Length, expectedDw.Length)];
            (aliasX ? x : dy).CopyTo(buffer, 0);
            float[] xs = aliasX ? buffer : x, dys = aliasX ? dy : buffer;
            Conv3x3Stride1.BackwardKernel(kernel, xs, 0, dys, 0, buffer, 0, accumulate: false, n, c, h, w, c);
            Assert.Equal(expectedDw, buffer[..expectedDw.Length]);
        }
    }

    [SkippableFact]
    public void Choose_RoutesEachShapeToItsKernel()
    {
        Skip.IfNot(KernelsRun && CpuEngineOptions.Winograd, "Needs AVX2 + FMA and Winograd not opted out.");
        var fwd = Conv3x3Stride1.Pass.Forward;
        Conv3x3Stride1.Kernel K(int n, int c, int k, int h, int w, int kh = 3, int s = 1, int p = 1, int d = 1)
            => Conv3x3Stride1.Choose(fwd, n, c, k, h, w, kh, kh, s, s, p, p, d, d);
        Assert.Equal(Conv3x3Stride1.Kernel.SmallPlane, K(4, 512, 512, 1, 1));
        Assert.Equal(Conv3x3Stride1.Kernel.SmallPlane, K(4, 256, 256, 2, 2));
        Assert.Equal(Conv3x3Stride1.Kernel.SmallPlane, K(1, 8, 8, 2, 1));
        Assert.Equal(Conv3x3Stride1.Kernel.WinogradF23, K(4, 128, 128, 4, 4));    // 16 patches: the floor
        // Its weight gradient sums 64 pixels a weight: direct; 256 take F(2x2).
        Assert.Equal(Conv3x3Stride1.Kernel.None,
            Conv3x3Stride1.Choose(Conv3x3Stride1.Pass.WeightGradient, 4, 128, 128, 4, 4, 3, 3, 1, 1, 1, 1, 1, 1));
        Assert.Equal(Conv3x3Stride1.Kernel.WinogradF23,
            Conv3x3Stride1.Choose(Conv3x3Stride1.Pass.WeightGradient, 16, 128, 128, 4, 4, 3, 3, 1, 1, 1, 1, 1, 1));
        Assert.Equal(Conv3x3Stride1.Kernel.WinogradF23,
            Conv3x3Stride1.Choose(Conv3x3Stride1.Pass.InputGradient, 4, 128, 128, 4, 4, 3, 3, 1, 1, 1, 1, 1, 1));
        Assert.Equal(Conv3x3Stride1.Kernel.None, K(3, 128, 128, 4, 4));           // 12 patches
        Assert.Equal(Conv3x3Stride1.Kernel.WinogradF23, K(32, 64, 64, 32, 32));
        Assert.Equal(Conv3x3Stride1.Kernel.None, K(32, 8, 64, 32, 32));           // 8 input channels
        Assert.Equal(Conv3x3Stride1.Kernel.None, K(32, 64, 60, 32, 32));          // 60 output channels
        Assert.Equal(Conv3x3Stride1.Kernel.None, K(4, 12, 64, 1, 1));             // small plane, 12 input channels
        Assert.Equal(Conv3x3Stride1.Kernel.None, K(32, 64, 64, 32, 32, s: 2));    // stride 2
        Assert.Equal(Conv3x3Stride1.Kernel.None, K(32, 64, 64, 32, 32, p: 0));    // padding 0
        Assert.Equal(Conv3x3Stride1.Kernel.None, K(32, 64, 64, 32, 32, p: 2, d: 2));
        Assert.Equal(Conv3x3Stride1.Kernel.None, K(32, 64, 64, 32, 32, kh: 5, p: 2));
        bool previous = Conv3x3Stride1.s_disable;
        Conv3x3Stride1.s_disable = true;
        try
        {
            Assert.Equal(Conv3x3Stride1.Kernel.None, K(32, 64, 64, 32, 32));
        }
        finally
        {
            Conv3x3Stride1.s_disable = previous;
        }
    }

    // The engine's allocating and Into entry points reach the route (with its accumulate flag) and agree with the exact
    // sums; each result is the same bits at one worker and at four.
    [SkippableTheory]
    [InlineData(8, 64, 72, 16, 16)]
    [InlineData(4, 512, 512, 1, 1)]
    [InlineData(4, 256, 256, 2, 2)]
    [InlineData(4, 128, 128, 4, 4)]   // one patch job: at four workers F(2x2) splits it into output-channel groups
    public void Engine_EntryPoints_TakeTheRoute_AndAreDeterministic(int n, int c, int k, int h, int w)
    {
        Skip.IfNot(KernelsRun && CpuEngineOptions.Winograd, "Needs AVX2 + FMA and Winograd not opted out.");
        var rng = new Random(77);
        float[] xs = Fill(rng, n * c * h * w), ws = Fill(rng, k * c * 9, 1 / Math.Sqrt(9.0 * c)), gs = Fill(rng, n * k * h * w);
        var exact = new Reference(n, c, k, h, w, xs, ws, gs);
        var x = new Tensor<float>(xs, new[] { n, c, h, w });
        var wt = new Tensor<float>(ws, new[] { k, c, 3, 3 });
        var dy = new Tensor<float>(gs, new[] { n, k, h, w });
        int[] stride = { 1, 1 }, pad = { 1, 1 }, dil = { 1, 1 };
        var engine = new CpuEngine();
        int previous = CpuParallelSettings.MaxDegreeOfParallelism;
        float[][] Run()
        {
            float[] y = engine.Conv2D(x, wt, stride, pad, dil).ToArray();
            float[] dx = engine.Conv2DBackwardInput(dy, wt, x._shape, stride, pad, dil).ToArray();
            float[] dw = engine.Conv2DBackwardKernel(dy, x, wt._shape, stride, pad, dil).ToArray();
            var yInto = new Tensor<float>(new[] { n, k, h, w });
            engine.Conv2DInto(yInto, x, wt, stride, pad, dil);
            var dxInto = new Tensor<float>(Fill(new Random(3), n * c * h * w), new[] { n, c, h, w });
            float[] dxStart = dxInto.ToArray();
            engine.Conv2DBackwardInputInto(dxInto, dy, wt, x._shape, stride, pad, dil, accumulate: true);
            var dwInto = new Tensor<float>(Fill(new Random(4), k * c * 9), new[] { k, c, 3, 3 });
            float[] dwStart = dwInto.ToArray();
            engine.Conv2DBackwardKernelInto(dwInto, dy, x, wt._shape, stride, pad, dil, accumulate: true);
            AssertClose(exact.Y, exact.YMagnitude, y, null, "Conv2D");
            AssertClose(exact.Y, exact.YMagnitude, yInto.ToArray(), null, "Conv2DInto");
            AssertClose(exact.Dx, exact.DxMagnitude, dx, null, "Conv2DBackwardInput");
            AssertClose(exact.Dx, exact.DxMagnitude, dxInto.ToArray(), dxStart, "Conv2DBackwardInputInto");
            AssertClose(exact.Dw, exact.DwMagnitude, dw, null, "Conv2DBackwardKernel");
            AssertClose(exact.Dw, exact.DwMagnitude, dwInto.ToArray(), dwStart, "Conv2DBackwardKernelInto");
            AssertAtLeastAsAccurate(exact.Y, y, exact.PlainY(), "Conv2D");
            AssertAtLeastAsAccurate(exact.Dx, dx, exact.PlainDx(), "Conv2DBackwardInput");
            AssertAtLeastAsAccurate(exact.Dw, dw, exact.PlainDw(), "Conv2DBackwardKernel");
            return new[] { y, dx, dw, yInto.ToArray(), dxInto.ToArray(), dwInto.ToArray() };
        }
        try
        {
            CpuParallelSettings.MaxDegreeOfParallelism = 1;
            var one = Run();
            CpuParallelSettings.MaxDegreeOfParallelism = 4;
            var four = Run();
            for (int i = 0; i < one.Length; i++) Assert.Equal(one[i], four[i]);
        }
        finally
        {
            CpuParallelSettings.MaxDegreeOfParallelism = previous;
        }
    }

    [Fact]
    public void HalfRateVector512_IsZen4Only()
    {
        Assert.True(CpuMicroarchitecture.IsHalfRateVector512("AuthenticAMD", 0x19, avx512: true));    // Zen 4
        Assert.False(CpuMicroarchitecture.IsHalfRateVector512("AuthenticAMD", 0x19, avx512: false));  // Zen 3
        Assert.False(CpuMicroarchitecture.IsHalfRateVector512("AuthenticAMD", 0x1A, avx512: true));   // Zen 5
        Assert.False(CpuMicroarchitecture.IsHalfRateVector512("GenuineIntel", 0x6, avx512: true));
    }

    private static float[] Fill(Random rng, int length, double scale = 1)
    {
        var a = new float[length];
        for (int i = 0; i < length; i++) a[i] = (float)((rng.NextDouble() * 2 - 1) * scale);
        return a;
    }

    /// <summary>The exact (double) forward and gradients of a 3x3 padding-1 convolution, the sums of the products'
    /// magnitudes, and the FP32 direct sums in the plain order (channel, then tap row, then tap column).</summary>
    private sealed class Reference
    {
        private readonly int _n, _c, _k, _h, _w;
        private readonly float[] _x, _wt, _dy;
        public readonly double[] Y, YMagnitude, Dx, DxMagnitude, Dw, DwMagnitude;

        public Reference(int n, int c, int k, int h, int w, float[] x, float[] wt, float[] dy)
        {
            (_n, _c, _k, _h, _w, _x, _wt, _dy) = (n, c, k, h, w, x, wt, dy);
            Y = new double[n * k * h * w]; YMagnitude = new double[Y.Length];
            Dx = new double[n * c * h * w]; DxMagnitude = new double[Dx.Length];
            Dw = new double[k * c * 9]; DwMagnitude = new double[Dw.Length];
            Visit((yi, xi, wi, gi) =>
            {
                double xw = (double)x[xi] * wt[wi], gw = (double)dy[gi] * wt[wi], gx = (double)dy[gi] * x[xi];
                Y[yi] += xw; YMagnitude[yi] += Math.Abs(xw);
                Dx[xi] += gw; DxMagnitude[xi] += Math.Abs(gw);
                Dw[wi] += gx; DwMagnitude[wi] += Math.Abs(gx);
            });
        }

        // Every (output element, input element, weight) triple, in the plain order for each sum.
        private void Visit(Action<int, int, int, int> visit)
        {
            for (int b = 0; b < _n; b++)
                for (int o = 0; o < _k; o++)
                    for (int i = 0; i < _h; i++)
                        for (int j = 0; j < _w; j++)
                            for (int ic = 0; ic < _c; ic++)
                                for (int di = 0; di < 3; di++)
                                    for (int dj = 0; dj < 3; dj++)
                                    {
                                        int si = i - 1 + di, sj = j - 1 + dj;
                                        if (si < 0 || si >= _h || sj < 0 || sj >= _w) continue;
                                        int yi = ((b * _k + o) * _h + i) * _w + j;
                                        visit(yi, ((b * _c + ic) * _h + si) * _w + sj, (o * _c + ic) * 9 + di * 3 + dj, yi);
                                    }
        }

        public float[] PlainY()
        {
            var y = new float[Y.Length];
            Visit((yi, xi, wi, _) => y[yi] = MathF.FusedMultiplyAdd(_x[xi], _wt[wi], y[yi]));
            return y;
        }

        // The input gradient's plain order: per input element, output channel then tap.
        public float[] PlainDx()
        {
            var dx = new float[Dx.Length];
            for (int b = 0; b < _n; b++)
                for (int ic = 0; ic < _c; ic++)
                    for (int si = 0; si < _h; si++)
                        for (int sj = 0; sj < _w; sj++)
                        {
                            float sum = 0;
                            for (int o = 0; o < _k; o++)
                                for (int di = 0; di < 3; di++)
                                    for (int dj = 0; dj < 3; dj++)
                                    {
                                        int i = si + 1 - di, j = sj + 1 - dj;
                                        if (i < 0 || i >= _h || j < 0 || j >= _w) continue;
                                        sum = MathF.FusedMultiplyAdd(_dy[((b * _k + o) * _h + i) * _w + j],
                                            _wt[(o * _c + ic) * 9 + di * 3 + dj], sum);
                                    }
                            dx[((b * _c + ic) * _h + si) * _w + sj] = sum;
                        }
            return dx;
        }

        // The weight gradient's plain order: per weight, image then output pixel.
        public float[] PlainDw()
        {
            var dw = new float[Dw.Length];
            for (int o = 0; o < _k; o++)
                for (int ic = 0; ic < _c; ic++)
                    for (int di = 0; di < 3; di++)
                        for (int dj = 0; dj < 3; dj++)
                        {
                            float sum = 0;
                            for (int b = 0; b < _n; b++)
                                for (int i = 0; i < _h; i++)
                                    for (int j = 0; j < _w; j++)
                                    {
                                        int si = i - 1 + di, sj = j - 1 + dj;
                                        if (si < 0 || si >= _h || sj < 0 || sj >= _w) continue;
                                        sum = MathF.FusedMultiplyAdd(_dy[((b * _k + o) * _h + i) * _w + j],
                                            _x[((b * _c + ic) * _h + si) * _w + sj], sum);
                                    }
                            dw[(o * _c + ic) * 9 + di * 3 + dj] = sum;
                        }
            return dw;
        }
    }
}
#endif
