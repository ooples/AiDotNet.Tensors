// Copyright (c) CrowdTrainer LLC. All rights reserved.
// cuDNN as candidates of the tuned convolution slots (#890 phase 4b). With cuDNN on (TensorCodecOptions.UseCudnn, the
// default where it loads), the forward used to call cuDNN's implicit-precomp-GEMM unconditionally -- whatever the
// shape, and bypassing every measured route -- and the backward never called cuDNN at all. Now each pass has a vendor
// slot: the established path is its reference (cuDNN's default algorithm for the forward, the backend's own routes
// for the gradients), and every cuDNN algorithm and every backend route competes under the slot's evidence gate, so a
// shape runs whichever measured fastest, as cudnn.benchmark does for PyTorch but against our kernels too.
//
// Precision: the descriptors use FMA math (strict fp32) unless the TF32 policy (default on, as PyTorch)
// (CudaDispatchPolicy.ConvReducedPrecisionTF32) allows tensor-core TF32, the policy the backend's own engine follows
// (the forward used to request tensor-op math, which is TF32 for fp32 data on Ampere, whatever the opt-in).
// Non-finite values: only the GEMM, implicit-GEMM and direct algorithms are offered (CuDnnConvolution.KeepsNonFiniteLocal).
// FFT and Winograd mix a whole tile through transform coefficients, so a NaN input reached every output of its map.
// Determinism: cuDNN's backward-data algorithm 0 and backward-filter algorithms 0 and 3 accumulate with atomics, so
// under GpuDeterminism the slot never considers them.

using System;
using System.Collections.Generic;
using AiDotNet.Tensors.Helpers.Autotune.TunedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend
{
    // A cuDNN algorithm needing more workspace than this is not offered (FFT algorithms can ask for gigabytes).
    private const ulong CudnnCandidateMaxWorkspace = 256UL << 20;


    internal bool CudnnExecutionDiagnosticsEnabled { get; set; } =
        AiDotNet.Tensors.Engines.DirectGpu.CudaBackendOptions.CudnnExecutionDiagnostics;
    private long _cudnnForwardExecutions, _cudnnBackwardDataExecutions, _cudnnBackwardFilterExecutions;
    internal long CudnnForwardExecutions => System.Threading.Volatile.Read(ref _cudnnForwardExecutions);
    internal long CudnnBackwardDataExecutions => System.Threading.Volatile.Read(ref _cudnnBackwardDataExecutions);
    internal long CudnnBackwardFilterExecutions => System.Threading.Volatile.Read(ref _cudnnBackwardFilterExecutions);

    private CuDnnNative.CudnnMathType CudnnConvMath =>
        CudaDispatchPolicy.ConvReducedPrecisionTF32 && ConvTensorCoresAvailable
            ? CuDnnNative.CudnnMathType.TensorOp
            : CuDnnNative.CudnnMathType.Fma;

    private static bool CudnnAlgorithmIsDeterministic(int pass, int algorithm) =>
        pass switch
        {
            1 => algorithm != (int)CuDnnNative.CudnnConvolutionBwdDataAlgo.Algo0,
            2 => algorithm != (int)CuDnnNative.CudnnConvolutionBwdFilterAlgo.Algo0 &&
                 algorithm != (int)CuDnnNative.CudnnConvolutionBwdFilterAlgo.Algo3,
            _ => true,
        };

    // Whether cuDNN supports this algorithm for the shape class within the workspace bound. -1 is the wrapper's own
    // choice, which always applies.
    private bool CudnnAdmits(int pass, int algorithm, TunedShape s)
    {
        if (algorithm < 0) return true;
        EnsureCudnnConv();
        if (_cudnnConv is not { } conv) return false;
        try
        {
            using var _ = PushContext();
            ulong? workspace = conv.AlgorithmWorkspace(pass, algorithm, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[13],
                s[14], s[9], s[10], s[7], s[8], s[11], s[12], CudnnConvMath);
            return workspace is { } bytes && bytes <= CudnnCandidateMaxWorkspace;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    private void RunCudnnForward(in CudaConv2DArgs a, int algorithm)
    {
        using var _ = PushContext();
        EnsureCudnnConv();
        var conv = _cudnnConv ?? throw new InvalidOperationException("cuDNN convolution is unavailable.");
        var context = _cudnnContext ?? throw new InvalidOperationException("cuDNN is unavailable.");
        lock (context.StreamBindingLock)
        {
            context.BindStream(_stream);
            conv.Conv2DForwardGpu(a.Input.Handle, a.Kernel.Handle, a.Output.Handle, a.Batch, a.InChannels, a.InHeight,
                a.InWidth, a.OutChannels, a.KernelH, a.KernelW, a.OutHeight, a.OutWidth, a.PadH, a.PadW, a.StrideH,
                a.StrideW, a.DilationH, a.DilationW, algorithm: algorithm, mathType: CudnnConvMath);
        }
        RunConvEpiloguePasses(a);
        if (CudnnExecutionDiagnosticsEnabled)
            System.Threading.Interlocked.Increment(ref _cudnnForwardExecutions);
    }

    // AIDOTNET_CUDNN_NHWC_EPILOGUE=0 keeps the NCHW output and the epilogue passes (A/B, tests).
    internal static bool s_cudnnChannelsLastEpilogue =
        AiDotNet.Tensors.Engines.DirectGpu.CudaBackendOptions.CudnnChannelsLastEpilogue;

    // The channels-last twin of a cuDNN forward candidate: its epilogue route where it applies, else the NCHW forward
    // and passes. A separate candidate rather than the plain one's behavior because it is not always faster: where cuDNN
    // runs a kernel native to NCHW (no layout passes of its own), asking for a channels-last result moves it to another
    // kernel, which can cost more than the bias pass saved (a 3-channel first layer: implicit_convolve_sgemm). The
    // slot measures both per shape.
    private void RunCudnnForwardChannelsLast(in CudaConv2DArgs a, int algorithm)
    {
        if (!TryCudnnForwardChannelsLastEpilogue(a, algorithm)) RunCudnnForward(a, algorithm);
    }

    /// <summary>cuDNN forwards whose bias and activation ran in the layout-changing epilogue (tests).</summary>
    internal static long CudnnChannelsLastEpilogues;

    private IGpuBuffer? _convNhwcScratch;

    /// <summary>
    /// A cuDNN forward with a bias or activation: cuDNN writes the result channels-last into a scratch buffer -- its
    /// tensor-core kernels' native layout, so the NCHW conversion it otherwise runs after them is skipped -- and one
    /// kernel (conv_epilogue_nhwc_nchw) converts it to NCHW while adding the bias and applying the activation. Three
    /// passes over the output (cuDNN's conversion, the bias add, the activation) become one, with the same values.
    /// False -- nothing launched -- without the kernel, when the scratch cannot be sized (during a capture), or when the
    /// algorithm does not take a channels-last output; the caller then runs the NCHW forward and the passes.
    /// </summary>
    private unsafe bool TryCudnnForwardChannelsLastEpilogue(in CudaConv2DArgs a, int algorithm)
    {
        if (!s_cudnnChannelsLastEpilogue || (a.Bias is null && a.Activation == FusedActivationType.None)
            || !CudaConvFuses(a.Activation) || a.PreScale is not null
            || !_kernelCache.TryGetValue("conv_epilogue_nhwc_nchw", out var epilogue))
            return false;
        int spatial = a.OutHeight * a.OutWidth;
        using var _ = PushContext();
        EnsureCudnnConv();
        if (_cudnnConv is not { } conv || _cudnnContext is not { } context) return false;
        var scratch = TryConvScratch(ref _convNhwcScratch, (long)a.OutputCount);
        if (scratch is null) return false;
        lock (context.StreamBindingLock)
        {
            context.BindStream(_stream);
            try
            {
                conv.Conv2DForwardGpu(a.Input.Handle, a.Kernel.Handle, scratch.Handle, a.Batch, a.InChannels, a.InHeight,
                    a.InWidth, a.OutChannels, a.KernelH, a.KernelW, a.OutHeight, a.OutWidth, a.PadH, a.PadW, a.StrideH,
                    a.StrideW, a.DilationH, a.DilationW, CuDnnNative.CudnnDataType.Float, algorithm, CudnnConvMath,
                    outputNhwc: true);
            }
            catch (NotSupportedException)
            {
                return false;   // this algorithm does not write channels-last: nothing was launched
            }
        }
        IntPtr src = scratch.Handle, bias = a.Bias?.Handle ?? IntPtr.Zero, dst = a.Output.Handle;
        int channels = a.OutChannels, s = spatial;
        int act = a.Activation == FusedActivationType.ReLU ? 1 : a.Activation == FusedActivationType.ReLU6 ? 2 : 0;
        void** args = stackalloc void*[6];
        args[0] = &src; args[1] = &bias; args[2] = &dst; args[3] = &channels; args[4] = &s; args[5] = &act;
        LaunchKernel3D(epilogue, (uint)((spatial + 31) / 32), (uint)((channels + 31) / 32), (uint)a.Batch, 32, 8, 1, args);
        System.Threading.Interlocked.Increment(ref CudnnChannelsLastEpilogues);
        return true;
    }

    private void RunCudnnBackward(in TunedConv2DBackwardArgs a, int algorithm)
    {
        using var _ = PushContext();
        EnsureCudnnConv();
        var conv = _cudnnConv ?? throw new InvalidOperationException("cuDNN convolution is unavailable.");
        var context = _cudnnContext ?? throw new InvalidOperationException("cuDNN is unavailable.");
        lock (context.StreamBindingLock)
        {
            context.BindStream(_stream);
            // Weight gradient: First = input, Second = gradOutput. Data gradient: First = gradOutput, Second = kernel.
            if (a.WeightGradient)
                conv.Conv2DBackwardFilterGpu(a.First.Handle, a.Second.Handle, a.Output.Handle, a.Batch, a.InChannels,
                    a.InHeight, a.InWidth, a.OutChannels, a.KernelH, a.KernelW, a.OutHeight, a.OutWidth, a.PadH, a.PadW,
                    a.StrideH, a.StrideW, a.DilationH, a.DilationW, algorithm: algorithm, mathType: CudnnConvMath);
            else
                conv.Conv2DBackwardDataGpu(a.Second.Handle, a.First.Handle, a.Output.Handle, a.Batch, a.InChannels,
                    a.InHeight, a.InWidth, a.OutChannels, a.KernelH, a.KernelW, a.OutHeight, a.OutWidth, a.PadH, a.PadW,
                    a.StrideH, a.StrideW, a.DilationH, a.DilationW, algorithm: algorithm, mathType: CudnnConvMath);
        }
        if (CudnnExecutionDiagnosticsEnabled)
        {
            if (a.WeightGradient) System.Threading.Interlocked.Increment(ref _cudnnBackwardFilterExecutions);
            else System.Threading.Interlocked.Increment(ref _cudnnBackwardDataExecutions);
        }
    }

    /// <summary>The forward slot with cuDNN: cuDNN's default algorithm the reference, every route a candidate.</summary>
    internal TunedKernelSlot<CudaConv2DArgs> Conv2DForwardVendorSlot
    {
        get
        {
            var slots = ConvSlots;
            if (slots.Conv2DForwardVendorSlot is { } s) return s;
            _ = Conv2DForwardSlot;   // builds the backend's own candidate list
            lock (_tunedSlotsLock)
            {
                if (slots.Conv2DForwardVendorSlot is null)
                {
                    var candidates = new List<ITunedKernelCandidate<CudaConv2DArgs>>
                    {
                        new CudaTunedKernelCandidate<CudaConv2DArgs>("cudnn.conv2d.default", TunedKernelOrigin.Vendor, true,
                            _ => true, (in CudaConv2DArgs a) => RunCudnnForward(a, -1)),
                    };
                    candidates.AddRange(slots.Conv2DForwardCandidateList ?? Array.Empty<ITunedKernelCandidate<CudaConv2DArgs>>());
                    candidates.Add(new CudaTunedKernelCandidate<CudaConv2DArgs>("cudnn.conv2d.default.nhwc",
                        TunedKernelOrigin.Vendor, true, _ => true, (in CudaConv2DArgs a) => RunCudnnForwardChannelsLast(a, -1)));
                    for (int algorithm = 0; algorithm < (int)CuDnnNative.CudnnConvolutionFwdAlgo.Count; algorithm++)
                    {
                        // FFT and Winograd spread a NaN or infinity beyond its receptive field: never offered.
                        if (!CuDnnConvolution.KeepsNonFiniteLocal(0, algorithm)) continue;
                        int al = algorithm;
                        candidates.Add(new CudaTunedKernelCandidate<CudaConv2DArgs>("cudnn.conv2d.algo" + al,
                            TunedKernelOrigin.Vendor, CudnnAlgorithmIsDeterministic(0, al), shape => CudnnAdmits(0, al, shape),
                            (in CudaConv2DArgs a) => RunCudnnForward(a, al)));
                        candidates.Add(new CudaTunedKernelCandidate<CudaConv2DArgs>("cudnn.conv2d.algo" + al + ".nhwc",
                            TunedKernelOrigin.Vendor, CudnnAlgorithmIsDeterministic(0, al), shape => CudnnAdmits(0, al, shape),
                            (in CudaConv2DArgs a) => RunCudnnForwardChannelsLast(a, al)));
                    }
                    slots.Conv2DForwardVendorSlot = new TunedKernelSlot<CudaConv2DArgs>(TunedKernelOp.Conv2DForward,
                        TunedDeviceKey,
                        new CudaTunedKernelHarness<CudaConv2DArgs>(this, ConvolutionTolerance,
                            a => new[] { (a.Output, a.OutputCount) },
                            a => a.Output.Handle == a.Input.Handle || a.Output.Handle == a.Kernel.Handle),
                        () => GpuDeterminism.IsActive, candidates.ToArray());
                }
                return Created(slots.Conv2DForwardVendorSlot);
            }
        }
    }

    /// <summary>A gradient slot with cuDNN: the backend's own reference first, then its routes, then cuDNN's.</summary>
    internal TunedKernelSlot<TunedConv2DBackwardArgs> Conv2DBackwardVendorSlot(bool weightGradient)
    {
        var slots = ConvSlots;
        var existing = weightGradient ? slots.Conv2DBackwardFilterVendorSlot : slots.Conv2DBackwardDataVendorSlot;
        if (existing is { } s) return s;
        _ = weightGradient ? Conv2DBackwardFilterSlot : Conv2DBackwardDataSlot;   // builds the backend's own list
        lock (_tunedSlotsLock)
        {
            existing = weightGradient ? slots.Conv2DBackwardFilterVendorSlot : slots.Conv2DBackwardDataVendorSlot;
            if (existing is null)
            {
                int pass = weightGradient ? 2 : 1;
                string prefix = weightGradient ? "cudnn.conv2d_dw.algo" : "cudnn.conv2d_dx.algo";
                string defaultName = weightGradient ? "cudnn.conv2d_dw.default" : "cudnn.conv2d_dx.default";
                var candidates = new List<ITunedKernelCandidate<TunedConv2DBackwardArgs>>
                {
                    new CudaTunedKernelCandidate<TunedConv2DBackwardArgs>(defaultName, TunedKernelOrigin.Vendor, true,
                        _ => true, (in TunedConv2DBackwardArgs a) => RunCudnnBackward(a, -1)),
                };
                candidates.AddRange(
                    (weightGradient ? slots.Conv2DBackwardFilterCandidateList : slots.Conv2DBackwardDataCandidateList)
                    ?? Array.Empty<ITunedKernelCandidate<TunedConv2DBackwardArgs>>());
                int count = weightGradient ? (int)CuDnnNative.CudnnConvolutionBwdFilterAlgo.Count
                    : (int)CuDnnNative.CudnnConvolutionBwdDataAlgo.Count;
                for (int algorithm = 0; algorithm < count; algorithm++)
                {
                    if (!CuDnnConvolution.KeepsNonFiniteLocal(pass, algorithm)) continue;   // as the forward's
                    int al = algorithm;
                    candidates.Add(new CudaTunedKernelCandidate<TunedConv2DBackwardArgs>(prefix + al, TunedKernelOrigin.Vendor,
                        CudnnAlgorithmIsDeterministic(pass, al), shape => CudnnAdmits(pass, al, shape),
                        (in TunedConv2DBackwardArgs a) => RunCudnnBackward(a, al)));
                }
                existing = new TunedKernelSlot<TunedConv2DBackwardArgs>(
                    weightGradient ? TunedKernelOp.Conv2DBackwardFilter : TunedKernelOp.Conv2DBackwardData,
                    TunedDeviceKey, BackwardHarness(), () => GpuDeterminism.IsActive, candidates.ToArray());
                if (weightGradient) slots.Conv2DBackwardFilterVendorSlot = existing;
                else slots.Conv2DBackwardDataVendorSlot = existing;
            }
            return Created(existing);
        }
    }
}
