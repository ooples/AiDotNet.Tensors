using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Helpers.Autotune.TunedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

/// <summary>2-D convolution arguments (NCHW input, [Cout, Cin, kH, kW] filter).</summary>
internal readonly struct CudaConv2DArgs
{
    internal CudaConv2DArgs(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth, int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, int dilationH, int dilationW,
        IGpuBuffer? bias = null, FusedActivationType activation = FusedActivationType.None,
        IGpuBuffer? preScale = null, IGpuBuffer? preShift = null)
    {
        Input = input; Kernel = kernel; Output = output; Bias = bias; Activation = activation;
        PreScale = preScale; PreShift = preShift;
        Batch = batch; InChannels = inChannels; InHeight = inHeight; InWidth = inWidth;
        OutChannels = outChannels; OutHeight = outHeight; OutWidth = outWidth;
        KernelH = kernelH; KernelW = kernelW; StrideH = strideH; StrideW = strideW;
        PadH = padH; PadW = padW; DilationH = dilationH; DilationW = dilationW;
    }

    internal IGpuBuffer Input { get; }
    internal IGpuBuffer Kernel { get; }
    internal IGpuBuffer Output { get; }

    /// <summary>A per-output-channel bias added to the convolution's result, or null (see <see cref="ConvEpilogue"/>).</summary>
    internal IGpuBuffer? Bias { get; }

    /// <summary>The activation after the bias; every route produces the same result, fused or as passes after it.</summary>
    internal FusedActivationType Activation { get; }

    /// <summary>
    /// The input prologue: relu(x * PreScale[ci] + PreShift[ci]) on every in-bounds input element (an inference batch
    /// norm and ReLU before the convolution), or null. Only the engine's fused kernels take it; the tuned slot never
    /// sees such arguments.
    /// </summary>
    internal IGpuBuffer? PreScale { get; }

    /// <summary>The prologue's per-input-channel shift (with <see cref="PreScale"/>).</summary>
    internal IGpuBuffer? PreShift { get; }

    /// <summary>The output kernels' epilogue flags: bit 0 bias, bit 1 ReLU. A ReLU6 is not in them (those kernels
    /// add only the bias); <see cref="CudaBackend.RunActivationAfterKernelEpilogue"/> applies it after.</summary>
    internal int EpilogueFlags => (Bias is null ? 0 : 1) | (Activation == FusedActivationType.ReLU ? 2 : 0);

    /// <summary>The implicit-GEMM engine's epilogue flags: <see cref="EpilogueFlags"/>, and bits 1 and 2 (ReLU, then the
    /// clamp at 6) for a ReLU6.</summary>
    internal int EngineEpilogueFlags => EpilogueFlags | (Activation == FusedActivationType.ReLU6 ? 6 : 0);

    internal int Batch { get; }
    internal int InChannels { get; }
    internal int InHeight { get; }
    internal int InWidth { get; }
    internal int OutChannels { get; }
    internal int OutHeight { get; }
    internal int OutWidth { get; }
    internal int KernelH { get; }
    internal int KernelW { get; }
    internal int StrideH { get; }
    internal int StrideW { get; }
    internal int PadH { get; }
    internal int PadW { get; }
    internal int DilationH { get; }
    internal int DilationW { get; }

    internal int OutputCount => Batch * OutChannels * OutHeight * OutWidth;

    /// <summary>Shape class: every geometric parameter (output extent follows from them), never the epilogue (bias,
    /// activation, input prologue). One geometry runs one algorithm whether or not a bias and activation are fused in:
    /// keyed apart, a compiled plan's fused convolution and the eager tape's bare one were tuned apart, ran different
    /// TF32 cuDNN algorithms, and trained differently (MobileNetV2's fused step vs its eager tape, through batch norms
    /// over four values). The channels-last epilogue twins compete in the same decision; a bare call that picks one runs
    /// the twin's algorithm without the epilogue.</summary>
    internal unsafe TunedShape Shape()
    {
        int* d = stackalloc int[15];
        d[0] = Batch; d[1] = InChannels; d[2] = InHeight; d[3] = InWidth; d[4] = OutChannels;
        d[5] = KernelH; d[6] = KernelW; d[7] = StrideH; d[8] = StrideW; d[9] = PadH; d[10] = PadW;
        d[11] = DilationH; d[12] = DilationW; d[13] = OutHeight; d[14] = OutWidth;
        return TunedShape.Create(TunedKernelDType.Float32, new ReadOnlySpan<int>(d, 15));
    }
}

/// <summary>
/// Convolution forward through the tuned-kernel registry. The reference is the established generic dispatch
/// (Winograd F(2x2,3x3) for 3x3 stride 1, else tiled, else direct); the candidates are the explicit tiled and
/// direct kernels and im2col + one strided-batched cuBLAS GEMM (the implicit-GEMM formulation the backward pass
/// already uses), each selected per shape class only after the correctness and paired-timing gate.
/// </summary>
public sealed partial class CudaBackend : IConvBiasActivationBackend, IConvPreActivationBackend, IRowConcatBackend
{
    // Convolution reassociates long K = Cin*kH*kW dot products; Winograd and GEMM differ from the direct sum by
    // a few ulps of the output scale. Under the plain-TF32 opt-in the reference is the TF32 engine, itself ~4e-4 of the
    // output scale from the fp32 sum (10-bit mantissa products): at 1e-4 every fp32 candidate failed the gate against it
    // and the slot served TF32 everywhere, 1.75x slower than the fp32 Winograd/r8 routes on DenseNet-121's 3x3 layers.
    // The gate is set to the reference's own precision instead.
    private double ConvolutionTolerance =>
        CudaDispatchPolicy.ConvReducedPrecisionTF32 && ConvTensorCoresAvailable ? 2e-3 : 1e-4;

    // The convolution slots and what they were built from: one set where plain TF32 convolutions are allowed, one where
    // they are not. The policy is a model's own (ModelCompilationPolicy), and a slot serves whatever it decided for a
    // shape without asking again: shared, it ran one model's TF32 choice for another that forbids it.
    private sealed class ConvolutionSlots
    {
        internal TunedKernelSlot<CudaConv2DArgs>? Conv2DForwardSlot, Conv2DForwardVendorSlot;
        internal TunedKernelSlot<TunedConv2DBackwardArgs>? Conv2DBackwardFilterSlot, Conv2DBackwardDataSlot,
            Conv2DBackwardFilterVendorSlot, Conv2DBackwardDataVendorSlot;
        internal ITunedKernelCandidate<CudaConv2DArgs>[]? Conv2DForwardCandidateList;
        internal ITunedKernelCandidate<TunedConv2DBackwardArgs>[]? Conv2DBackwardFilterCandidateList, Conv2DBackwardDataCandidateList;
        internal readonly TunedKernelSlot<CudaConvVariantArgs>?[] ConvVariantSlots = new TunedKernelSlot<CudaConvVariantArgs>?[6];
    }

    private readonly ConvolutionSlots _tf32ConvSlots = new(), _fp32ConvSlots = new();

    private ConvolutionSlots ConvSlots => CudaDispatchPolicy.ConvReducedPrecisionTF32 ? _tf32ConvSlots : _fp32ConvSlots;

    internal TunedKernelSlot<CudaConv2DArgs> Conv2DForwardSlot
    {
        get
        {
            var slots = ConvSlots;
            if (slots.Conv2DForwardSlot is { } s) return s;
            lock (_tunedSlotsLock)
            {
                if (slots.Conv2DForwardSlot is null)
                {
                    // A route switched off for the process (AIDOTNET_CONV_GEMM_BACKWARD=0, AIDOTNET_IMPLICIT_CONV=0,
                    // AIDOTNET_CONV_ENGINE_FPROP=0) is not registered at all, rather than registered as inapplicable:
                    // persisted tuning decisions are keyed by the registered candidate set, so the two states of a switch
                    // must not share (and read back) each other's decisions.
                    // The first applicable candidate is the slot's reference (served under capture and once the online
                    // tuning budget is spent), so #1325's engine, fastest on every ResNet-18 layer, goes first when on.
                    var candidates = new List<ITunedKernelCandidate<CudaConv2DArgs>>();
                    // #1335: one candidate per engine mainloop, the precision default first (plain TF32 under the
                    // TF32 policy, default on, then FMA and 3xTF32 on Ampere+), so the reference keeps the requested precision.
                    if (s_convEngineFprop)
                        foreach (int mainloop in ConvEngineMainloopsInOrder())
                        {
                            int ml = mainloop;
                            candidates.Add(new CudaTunedKernelCandidate<CudaConv2DArgs>(
                                "nvrtc.conv2d.implicit_engine" + ConvMainloopSuffix(ml), TunedKernelOrigin.Builtin, true,
                                _ => HasTunedKernel("conv2d_fprop_ig128_tap" + ConvMainloopSuffix(ml)),
                                (in CudaConv2DArgs a) => { if (!ExecuteConv2DForwardEngine(a, ml)) RunConvEpiloguePasses(a); }));
                        }
                    candidates.Add(
                        new CudaTunedKernelCandidate<CudaConv2DArgs>("nvrtc.conv2d.generic", TunedKernelOrigin.Builtin,
                            true, _ => true, (in CudaConv2DArgs a) =>
                            {
                                LaunchConv2DGeneric(a.Input, a.Kernel, a.Output,
                                    a.Batch, a.InChannels, a.InHeight, a.InWidth, a.OutChannels, a.OutHeight, a.OutWidth,
                                    a.KernelH, a.KernelW, a.StrideH, a.StrideW, a.PadH, a.PadW, a.DilationH, a.DilationW);
                                RunConvEpiloguePasses(a);
                            }));
                    if (s_convGemmBackward)
                        candidates.Add(new CudaTunedKernelCandidate<CudaConv2DArgs>("cublas.conv2d.im2col_gemm",
                            TunedKernelOrigin.Vendor, true, ConvGemmForwardFits,
                            (in CudaConv2DArgs a) => { ExecuteConv2DForwardGemm(a); RunConvEpiloguePasses(a); }));
                    // The 8x8-micro-tile implicit GEMM (conv2d_fprop_r8_*): never the reference. Measured against the
                    // engine's FMA mainloop (RTX 3080, batch 8): 64->128 s2 47.2 -> 36.5 us, 128->256 s2 53.3 -> 41.3,
                    // 256->512 s2 55.8 -> 44.7, 512@4 84.4 -> 64.9; slower on the 1x1 shortcuts, where the slot keeps the
                    // engine.
                    if (s_convR8FpropEnv)
                        foreach (var (tileM, tileN) in Kernels.CudaConvFpropR8Kernels.TileShapes)
                        {
                            int tm = tileM, tn = tileN;
                            candidates.Add(new CudaTunedKernelCandidate<CudaConv2DArgs>($"nvrtc.conv2d.r8_{tm}x{tn}",
                                TunedKernelOrigin.Builtin, true, shape => shape[1] % 4 == 0 && EnsureFpropR8Module(),
                                (in CudaConv2DArgs a) =>
                                {
                                    if (!TryConv2DForwardR8(a, tm, tn))
                                        LaunchConv2DGeneric(a.Input, a.Kernel, a.Output, a.Batch, a.InChannels, a.InHeight, a.InWidth,
                                            a.OutChannels, a.OutHeight, a.OutWidth, a.KernelH, a.KernelW, a.StrideH, a.StrideW,
                                            a.PadH, a.PadW, a.DilationH, a.DilationW);
                                    RunConvEpiloguePasses(a);
                                }));
                        }
                    // #1274's narrow-layer implicit GEMM (Cout <= 64). It used to run ahead of the slot for every shape it
                    // admits; as a candidate it is chosen only where it measures fastest.
                    if (ImplicitConvEnabled)
                        candidates.Add(new CudaTunedKernelCandidate<CudaConv2DArgs>("nvrtc.conv2d.implicit_narrow",
                            TunedKernelOrigin.Builtin, true,
                            shape => HasTunedKernel("conv2d_implicit_gemm") && ImplicitConvAdmits(shape[0], shape[1],
                                shape[4], shape[13], shape[14], shape[5], shape[6], shape[7], shape[8], shape[11], shape[12]),
                            (in CudaConv2DArgs a) => { ExecuteConv2DForwardNarrow(a); RunConvEpiloguePasses(a); }));
                    // Winograd F(2x2,3x3): 2.25x fewer multiplies for 3x3 stride-1 (what cuDNN runs for ResNet's mid
                    // layers). Never the reference: it loses where the tile count is small (ResNet-18's 512@4x4).
                    candidates.Add(new CudaTunedKernelCandidate<CudaConv2DArgs>("nvrtc.conv2d.winograd_f23",
                        TunedKernelOrigin.Builtin, true, shape => WinogradF23AdmitsShape(shape) && EnsureWinogradModule(),
                        (in CudaConv2DArgs a) =>
                        {
                            if (TryConv2DForwardWinogradF23(a)) RunActivationAfterKernelEpilogue(a);
                            else
                            {
                                LaunchConv2DGeneric(a.Input, a.Kernel, a.Output, a.Batch, a.InChannels, a.InHeight, a.InWidth,
                                    a.OutChannels, a.OutHeight, a.OutWidth, a.KernelH, a.KernelW, a.StrideH, a.StrideW,
                                    a.PadH, a.PadW, a.DilationH, a.DilationW);
                                RunConvEpiloguePasses(a);
                            }
                        }));
                    // The same F(2x2) arithmetic fused into one kernel after the filter transform: no V/M round trips
                    // through global memory.
                    candidates.Add(new CudaTunedKernelCandidate<CudaConv2DArgs>("nvrtc.conv2d.winograd_f23_fused",
                        TunedKernelOrigin.Builtin, true, shape => WinogradF23AdmitsShape(shape) && EnsureWinogradFusedModule(),
                        (in CudaConv2DArgs a) =>
                        {
                            if (!TryConv2DForwardWinogradF23Fused(a))
                                LaunchConv2DGeneric(a.Input, a.Kernel, a.Output, a.Batch, a.InChannels, a.InHeight, a.InWidth,
                                    a.OutChannels, a.OutHeight, a.OutWidth, a.KernelH, a.KernelW, a.StrideH, a.StrideW,
                                    a.PadH, a.PadW, a.DilationH, a.DilationW);
                            RunConvEpiloguePasses(a);
                        }));
                    candidates.Add(new CudaTunedKernelCandidate<CudaConv2DArgs>("nvrtc.conv2d.tiled", TunedKernelOrigin.Builtin,
                        true, _ => HasTunedKernel("conv2d_tiled"), (in CudaConv2DArgs a) => { LaunchConv2DTiled(a); RunActivationAfterKernelEpilogue(a); }));
                    candidates.Add(new CudaTunedKernelCandidate<CudaConv2DArgs>("nvrtc.conv2d.direct", TunedKernelOrigin.Builtin,
                        true, _ => HasTunedKernel("conv2d_direct"), (in CudaConv2DArgs a) => { LaunchConv2DDirect(a); RunActivationAfterKernelEpilogue(a); }));
                    // #890 phase 4b: the declared implicit-GEMM programs, last, so never the reference.
                    AddDeclaredConvForwardCandidates(candidates);
                    slots.Conv2DForwardCandidateList = candidates.ToArray();
                    slots.Conv2DForwardSlot = new TunedKernelSlot<CudaConv2DArgs>(TunedKernelOp.Conv2DForward,
                        TunedDeviceKey,
                        new CudaTunedKernelHarness<CudaConv2DArgs>(this, ConvolutionTolerance,
                            a => new[] { (a.Output, a.OutputCount) },
                            a => a.Output.Handle == a.Input.Handle || a.Output.Handle == a.Kernel.Handle),
                        () => GpuDeterminism.IsActive, candidates.ToArray());
                    slots.Conv2DForwardSlot.UntunedPreference = static shape => ConvUntuned.Forward(shape);
                }
                return Created(slots.Conv2DForwardSlot);
            }
        }
    }

    // The bias add and ReLU after a route whose kernels do not take the epilogue (ConvEpilogue).
    private void RunConvEpiloguePasses(in CudaConv2DArgs a)
    {
        if (a.Bias is { } bias) Conv2DBiasAdd(a.Output, bias, a.Batch, a.OutChannels, a.OutHeight * a.OutWidth);
        if (a.Activation == FusedActivationType.ReLU) Relu(a.Output, a.Output, a.OutputCount);
        else if (a.Activation == FusedActivationType.ReLU6) Relu6(a.Output, a.Output, a.OutputCount);
    }

    // The activation a kernel that applied EpilogueFlags (bias, ReLU) left out: ReLU6, whose clamp those kernels lack.
    internal void RunActivationAfterKernelEpilogue(in CudaConv2DArgs a)
    {
        if (a.Activation == FusedActivationType.ReLU6) Relu6(a.Output, a.Output, a.OutputCount);
    }

    /// <summary>The activations the CUDA convolution routes apply (in the engine's output store, or as passes):
    /// none, ReLU and ReLU6 (MobileNet's).</summary>
    internal static bool CudaConvFuses(FusedActivationType activation)
        => activation is FusedActivationType.None or FusedActivationType.ReLU or FusedActivationType.ReLU6;

    // The im2col scratch is batch * Cin*kH*kW * outH*outW floats; keep it under 256 MiB.
    private static bool ConvGemmForwardFits(TunedShape s)
    {
        long outPixels = (long)s[13] * s[14];
        long floats = (long)s[0] * s[1] * s[5] * s[6] * outPixels;
        return floats > 0 && floats <= 64L * 1024 * 1024;
    }

    private void ExecuteConv2DForwardGemm(in CudaConv2DArgs a)
    {
        // Only transient states land here (applicability already excludes the process-wide opt-out): during capture
        // without a cuBLAS workspace, or with the scratch not yet sized, the generic kernel computes the same convolution.
        if (!TryConv2DForwardGemm(a))
            LaunchConv2DGeneric(a.Input, a.Kernel, a.Output, a.Batch, a.InChannels, a.InHeight, a.InWidth,
                a.OutChannels, a.OutHeight, a.OutWidth, a.KernelH, a.KernelW, a.StrideH, a.StrideW,
                a.PadH, a.PadW, a.DilationH, a.DilationW);
    }

    private void ExecuteConv2DForwardNarrow(in CudaConv2DArgs a)
    {
        if (!TryConv2DImplicitGemm(a.Input, a.Kernel, a.Output, a.Batch, a.InChannels, a.InHeight, a.InWidth,
                a.OutChannels, a.OutHeight, a.OutWidth, a.KernelH, a.KernelW, a.StrideH, a.StrideW,
                a.PadH, a.PadW, a.DilationH, a.DilationW))
            LaunchConv2DGeneric(a.Input, a.Kernel, a.Output, a.Batch, a.InChannels, a.InHeight, a.InWidth,
                a.OutChannels, a.OutHeight, a.OutWidth, a.KernelH, a.KernelW, a.StrideH, a.StrideW,
                a.PadH, a.PadW, a.DilationH, a.DilationW);
    }

    /// <summary>
    /// The engine mainloops to register, the default (the slot's reference) first: plain TF32 under the TF32 policy
    /// reduced-precision opt-in, else FP32 FMA. 3xTF32 (fp32-level accuracy, Ampere+) competes as a measured candidate:
    /// on the RTX 3080 it is still 20-25% slower than FMA (the engine is data-path bound, not math bound), so it is not
    /// the default until it measures faster (#1335).
    /// </summary>
    private int[] ConvEngineMainloopsInOrder()
    {
        if (!ConvTensorCoresAvailable) return new[] { ConvMainloopFma };
        return CudaDispatchPolicy.ConvReducedPrecisionTF32
            ? new[] { ConvMainloopTf32, ConvMainloopFma, ConvMainloop3xTf32 }
            : new[] { ConvMainloopFma, ConvMainloop3xTf32 };
    }

    // True when the bias and activation were applied in the engine's output store (one launch covers K).
    private bool ExecuteConv2DForwardEngine(in CudaConv2DArgs a, int mainloop)
    {
        // Declines only transiently (split-K partials not yet sized during a capture): the generic kernel computes the
        // same convolution.
        if (TryConv2DForwardEngine(a, mainloop, fuseEpilogue: true, out bool applied)) return applied;
        LaunchConv2DGeneric(a.Input, a.Kernel, a.Output, a.Batch, a.InChannels, a.InHeight, a.InWidth,
            a.OutChannels, a.OutHeight, a.OutWidth, a.KernelH, a.KernelW, a.StrideH, a.StrideW,
            a.PadH, a.PadW, a.DilationH, a.DilationW);
        return false;
    }

    /// <summary>out_b[Cout, L] = W[Cout, P] * col_b[P, L] for every batch item, as one strided-batched GEMM.</summary>
    private bool TryConv2DForwardGemm(in CudaConv2DArgs a)
    {
        if (!ConvGemmUsable() || a.Batch <= 0) return false;
        int L = a.OutHeight * a.OutWidth, P = a.InChannels * a.KernelH * a.KernelW;
        long needed = (long)a.Batch * P * L;
        using var _ = PushContext();
        // Null when the scratch cannot be sized (too large, or undersized during a capture): the slot's next
        // candidate runs instead.
        var col = TryConvScratch(ref _convColScratch, needed);
        if (col is null) return false;
        LaunchIm2Col(a.Input, col, a.Batch, a.InChannels, a.InHeight, a.InWidth, a.KernelH, a.KernelW,
            a.StrideH, a.StrideW, a.PadH, a.PadW, a.DilationH, a.DilationW, a.OutHeight, a.OutWidth);
        ApplyDeterministicGemmMathMode();
        float one = 1f, zero = 0f;
        // Column-major: out_b^T[L x Cout] = col_b^T-view[L x P] * W^T-view[P x Cout]; W is shared (stride 0).
        BlasSgemmStridedBatched(
            CublasOperation.None, CublasOperation.None, L, a.OutChannels, P,
            ref one, col.Handle, L, (long)P * L, a.Kernel.Handle, P, 0L,
            ref zero, a.Output.Handle, L, (long)a.OutChannels * L, a.Batch, "cublasSgemmStridedBatched(conv fwd)");
        return true;
    }

    private unsafe void LaunchConv2DTiled(in CudaConv2DArgs a)
    {
        IntPtr tiledKernel = _kernelCache["conv2d_tiled"];
        using var _ = PushContext();
        const int TILE_OUT = 16;
        int effKH = (a.KernelH - 1) * a.DilationH + 1;
        int effKW = (a.KernelW - 1) * a.DilationW + 1;
        int tileInH = TILE_OUT * a.StrideH + effKH - a.StrideH;
        int tileInW = TILE_OUT * a.StrideW + effKW - a.StrideW;
        uint sharedMem = (uint)(tileInH * tileInW * sizeof(float));
        LaunchConv2DGrid(tiledKernel, a, (uint)((a.OutWidth + TILE_OUT - 1) / TILE_OUT),
            (uint)((a.OutHeight + TILE_OUT - 1) / TILE_OUT), TILE_OUT, sharedMem);
    }

    private unsafe void LaunchConv2DDirect(in CudaConv2DArgs a)
    {
        IntPtr directKernel = _kernelCache["conv2d_direct"];
        using var _ = PushContext();
        const int BLOCK = 16;
        LaunchConv2DGrid(directKernel, a, (uint)((a.OutWidth + BLOCK - 1) / BLOCK),
            (uint)((a.OutHeight + BLOCK - 1) / BLOCK), BLOCK, 0);
    }

    // conv2d_tiled and conv2d_direct share the 20-parameter ABI (in, w, out, B, Cin, H, W, Cout, OH, OW, kH, kW,
    // sH, sW, pH, pW, dH, dW, bias, epilogue flags) and a (OW tiles, OH tiles, B*Cout) grid; both apply the epilogue.
    private unsafe void LaunchConv2DGrid(IntPtr function, in CudaConv2DArgs a, uint gx, uint gy, int block, uint sharedMem)
    {
        IntPtr inputPtr = a.Input.Handle, kernelPtr = a.Kernel.Handle, outputPtr = a.Output.Handle;
        int batch = a.Batch, inC = a.InChannels, inH = a.InHeight, inW = a.InWidth, outC = a.OutChannels;
        int outH = a.OutHeight, outW = a.OutWidth, kH = a.KernelH, kW = a.KernelW, sH = a.StrideH, sW = a.StrideW;
        int pH = a.PadH, pW = a.PadW, dH = a.DilationH, dW = a.DilationW;
        IntPtr biasPtr = (a.Bias ?? a.Output).Handle;
        int epilogue = a.EpilogueFlags;
        void** args = stackalloc void*[20];
        args[0] = &inputPtr; args[1] = &kernelPtr; args[2] = &outputPtr; args[3] = &batch; args[4] = &inC;
        args[5] = &inH; args[6] = &inW; args[7] = &outC; args[8] = &outH; args[9] = &outW; args[10] = &kH;
        args[11] = &kW; args[12] = &sH; args[13] = &sW; args[14] = &pH; args[15] = &pW; args[16] = &dH;
        args[17] = &dW; args[18] = &biasPtr; args[19] = &epilogue;
        LaunchKernel3D(function, gx, gy, (uint)(batch * outC), (uint)block, (uint)block, 1, args, sharedMem);
    }

    // AIDOTNET_CONV_PREACTIVATION=0: pre-activated convolutions take the engine's base path (a batch norm pass, then
    // the convolution).
    private static bool s_convPreActivation =>
        AiDotNet.Tensors.Engines.DirectGpu.CudaBackendOptions.ConvPreActivation;

    /// <inheritdoc/>
    bool IConvPreActivationBackend.TryConv2DPreActivatedBiasActivation(IGpuBuffer input, IGpuBuffer scale, IGpuBuffer shift, IGpuBuffer kernel,
        IGpuBuffer? bias, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW, FusedActivationType activation)
    {
        // The engine's fused kernels only (the tuned slot's other routes read the input as stored): its default
        // mainloop, the one the slot's reference runs. Deterministic: split-K partials are summed in a fixed order.
        if (!s_convEngineFprop || !s_convPreActivation || !CudaConvFuses(activation)
            || batch <= 0 || outHeight <= 0 || outWidth <= 0)
            return false;
        var args = new CudaConv2DArgs(input, kernel, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight,
            outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, bias, activation, scale, shift);
        if (!TryConv2DForwardEngine(args, ConvEngineMainloop, fuseEpilogue: true, out bool applied)) return false;
        if (!applied) RunConvEpiloguePasses(args);
        return true;
    }

    /// <inheritdoc/>
    public bool TryConv2DBiasActivation(IGpuBuffer input, IGpuBuffer kernel, IGpuBuffer? bias, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW, FusedActivationType activation)
    {
        if (!CudaConvFuses(activation) || batch <= 0 || outHeight <= 0 || outWidth <= 0) return false;
        var args = new CudaConv2DArgs(input, kernel, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight,
            outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, bias, activation);
        // cuDNN, when the policy routes convolutions there, then the passes; otherwise the tuned routes (each applies the
        // epilogue, in its output kernel or as passes after it), else the generic dispatch and the passes.
        // With cuDNN on, the vendor slot (cuDNN's default the reference, every cuDNN algorithm and backend route a
        // candidate); every candidate applies the epilogue itself.
        var slot = CudaDispatchPolicy.UseCudnnForConv ? Conv2DForwardVendorSlot : Conv2DForwardSlot;
        if (!slot.TryExecute(args.Shape(), args))
        {
            LaunchConv2DGeneric(input, kernel, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight,
                outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW);
            RunConvEpiloguePasses(args);
        }
        return true;
    }
}
