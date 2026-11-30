// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET5_0_OR_GREATER
using System;
using System.Runtime.Intrinsics.X86;

namespace AiDotNet.Tensors.Engines.Simd;

/// <summary>
/// The route for float 3x3, stride-1, padding-1, undilated NCHW convolutions and their gradients: the one place that
/// picks between <see cref="SmallPlaneConv3x3"/> (planes up to 2x2), <see cref="WinogradF23"/> and the general kernels
/// (<see cref="Kernel.None"/>: the caller's direct and GEMM routes). Every kernel it picks is at least as accurate as
/// PyTorch's FP32 CPU convolution against an exact reference, pass by pass.
/// </summary>
internal static class Conv3x3Stride1
{
    internal enum Kernel { None, SmallPlane, WinogradF23 }

    internal enum Pass { Forward, InputGradient, WeightGradient }

    /// <summary>Test switch: true leaves every shape the calling thread routes to the general kernels. Per thread
    /// (the route is chosen on the caller before any parallel split) so a test pinning another kernel cannot
    /// reroute tests running beside it.</summary>
    [ThreadStatic] internal static bool s_disable;

    /// <summary>Fewest input and output channels F(2x2) takes: narrower, its transforms cost more than the multiplies
    /// they save.</summary>
    internal const int WinogradMinChannels = 16;

    /// <summary>Fewest 2x2 output tiles (batch x tiles) F(2x2) takes: fewer, its weight transform (16 C K values) costs
    /// more than the multiplies it saves. At 16 (ResNet-18's 128-channel 4x4 layer at batch 4, one thread, i7-13850HX)
    /// the forward ran 0.19 ms against the direct kernel's 0.23 and PyTorch's 0.21.</summary>
    internal const int WinogradMinPatches = 16;

    /// <summary>
    /// Fewest output pixels (batch x height x width) F(2x2) takes the weight gradient over. Each weight's gradient sums
    /// that many products; F(2x2)'s transforms add a fixed rounding that a short plain sum does not have (relative L2
    /// error against the exact sum, F(2x2) / plain FP32: 1.30 at 64 pixels, 1.00 at 128, 0.63-0.73 at 256, 0.47-0.54 at
    /// 512), so shorter sums stay on the direct kernel.
    /// </summary>
    internal const int WinogradMinWeightGradientPixels = 256;

    /// <summary>The kernel for a convolution with <paramref name="inChannels"/> input and <paramref name="outChannels"/>
    /// output channels (the forward's, whichever pass).</summary>
    internal static Kernel Choose(Pass pass, int batch, int inChannels, int outChannels, int height, int width,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, int dilationH, int dilationW)
    {
        if (s_disable || !Avx2.IsSupported || !Fma.IsSupported || DirectConvAvx2.SuppressedOnThisThread) return Kernel.None;
        if (kernelH != 3 || kernelW != 3 || strideH != 1 || strideW != 1 || padH != 1 || padW != 1
            || dilationH != 1 || dilationW != 1 || batch <= 0) return Kernel.None;
        if (SmallPlaneConv3x3.Applies(batch, inChannels, outChannels, height, width, kernelH, kernelW, strideH, strideW,
                padH, padW, dilationH, dilationW))
            return Kernel.SmallPlane;
        if (!CpuEngineOptions.Winograd || inChannels % 8 != 0 || outChannels % 8 != 0
            || Math.Min(inChannels, outChannels) < WinogradMinChannels || !WinogradF23.Fits(inChannels, outChannels, width))
            return Kernel.None;
        long patches = (long)batch * ((height + 1) / 2) * ((width + 1) / 2);
        if (patches < WinogradMinPatches) return Kernel.None;
        if (pass == Pass.WeightGradient && (long)batch * height * width < WinogradMinWeightGradientPixels) return Kernel.None;
        return Kernel.WinogradF23;
    }

    internal static bool Applies(Pass pass, int batch, int inChannels, int outChannels, int height, int width,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, int dilationH, int dilationW)
        => Choose(pass, batch, inChannels, outChannels, height, width, kernelH, kernelW, strideH, strideW, padH, padW,
            dilationH, dilationW) != Kernel.None;

    /// <summary>y [N, K, H, W] (=, or += when accumulate) from x [N, C, H, W] and w [K, C, 3, 3]; the shape must be one
    /// <see cref="Applies"/> takes.</summary>
    internal static void Forward(float[] x, int xOff, float[] w, int wOff, float[] y, int yOff, bool accumulate,
        int batch, int inChannels, int height, int width, int outChannels)
    {
        switch (Choose(Pass.Forward, batch, inChannels, outChannels, height, width, 3, 3, 1, 1, 1, 1, 1, 1))
        {
            case Kernel.SmallPlane:
                SmallPlaneConv3x3.Forward(x, xOff, w, wOff, y, yOff, accumulate, batch, inChannels, height, width, outChannels);
                return;
            case Kernel.WinogradF23:
                WinogradF23.Forward(x, xOff, w, wOff, y, yOff, accumulate, batch, inChannels, height, width, outChannels);
                return;
            default:
                throw new InvalidOperationException("Conv3x3Stride1.Forward called for a shape it does not take.");
        }
    }

    /// <summary>dx [N, C, H, W] (=, or += when accumulate) from dy [N, K, H, W] and w [K, C, 3, 3].</summary>
    internal static void BackwardInput(float[] dy, int dyOff, float[] w, int wOff, float[] dx, int dxOff, bool accumulate,
        int batch, int inChannels, int height, int width, int outChannels)
    {
        switch (Choose(Pass.InputGradient, batch, inChannels, outChannels, height, width, 3, 3, 1, 1, 1, 1, 1, 1))
        {
            case Kernel.SmallPlane:
                SmallPlaneConv3x3.BackwardInput(dy, dyOff, w, wOff, dx, dxOff, accumulate, batch, inChannels, height, width,
                    outChannels);
                return;
            case Kernel.WinogradF23:
                WinogradF23.BackwardInput(dy, dyOff, w, wOff, dx, dxOff, accumulate, batch, inChannels, height, width,
                    outChannels);
                return;
            default:
                throw new InvalidOperationException("Conv3x3Stride1.BackwardInput called for a shape it does not take.");
        }
    }

    /// <summary>dw [K, C, 3, 3] (=, or += when accumulate) from x [N, C, H, W] and dy [N, K, H, W].</summary>
    internal static void BackwardKernel(float[] x, int xOff, float[] dy, int dyOff, float[] dw, int dwOff, bool accumulate,
        int batch, int inChannels, int height, int width, int outChannels)
    {
        switch (Choose(Pass.WeightGradient, batch, inChannels, outChannels, height, width, 3, 3, 1, 1, 1, 1, 1, 1))
        {
            case Kernel.SmallPlane:
                SmallPlaneConv3x3.BackwardKernel(x, xOff, dy, dyOff, dw, dwOff, accumulate, batch, inChannels, height, width,
                    outChannels);
                return;
            case Kernel.WinogradF23:
                WinogradF23.BackwardKernel(x, xOff, dy, dyOff, dw, dwOff, accumulate, batch, inChannels, height, width,
                    outChannels);
                return;
            default:
                throw new InvalidOperationException("Conv3x3Stride1.BackwardKernel called for a shape it does not take.");
        }
    }
}
#endif
