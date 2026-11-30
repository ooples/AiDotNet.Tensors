// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

// The pre-activated convolution (inference batch norm and ReLU applied as the column matrix is read from the input, never
// written on their own) and the two-input row concatenation, through PreActivatedConvKernelTemplate's kernels, compiled on
// first need (#1749).
public sealed partial class HipBackend : IConvPreActivationBackend, IRowConcatBackend
{
    private IntPtr _preActivatedConvModule;
    private bool? _preActivatedConvReady;

    // The module, built once; a compile the device rejects leaves the engine's base path serving, and says why.
    private bool PreActivatedConvReady
    {
        get
        {
            if (_preActivatedConvReady is { } ready) return ready;
            lock (_tunedSlotsLock)
            {
                if (_preActivatedConvReady is null)
                {
                    bool ok = IsAvailable;
                    if (ok)
                    {
                        var failure = CompileKernelModule(
                            PreActivatedConvKernelTemplate.GetModuleSource(WinogradKernelDialect.Hip), "preactivated_conv",
                            ref _preActivatedConvModule, PreActivatedConvKernelTemplate.GetKernelNames(), useFastMath: false);
                        if (failure is not null)
                            System.Diagnostics.Trace.TraceWarning($"HIP pre-activated convolution kernels unavailable: {failure.Message}");
                        ok = failure is null;
                        foreach (var name in PreActivatedConvKernelTemplate.GetKernelNames()) ok &= HasTunedKernel(name);
                    }
                    _preActivatedConvReady = ok;
                }
                return _preActivatedConvReady.Value;
            }
        }
    }

    private unsafe void LaunchPreActivatedConv(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints)
    {
        int count = buffers.Length + ints.Length;
        IntPtr* handles = stackalloc IntPtr[buffers.Length];
        int* values = stackalloc int[ints.Length];
        void** args = stackalloc void*[count];
        for (int i = 0; i < buffers.Length; i++) { handles[i] = buffers[i].Handle; args[i] = &handles[i]; }
        for (int i = 0; i < ints.Length; i++) { values[i] = ints[i]; args[buffers.Length + i] = &values[i]; }
        LaunchKernel(TunedKernel(kernelName), (uint)groups, (uint)PreActivatedConvKernelTemplate.GroupSize, args);
    }

    // Where the convolution slot runs im2col + GEMM for the shape (PortablePreActivatedConv.ResolvesToIm2ColGemm).
    private bool PreActivatedRouteAdmits(in TunedConv2DArgs a)
        => PortablePreActivatedConv.ResolvesToIm2ColGemm(Conv2DForwardSlot, a, "hip.conv2d.im2col_gemm");

    // The GEMM from the pre-activated columns, then the bias and ReLU (as the im2col + GEMM route).
    private void PreActivatedColumnsConvolution(in TunedConv2DArgs a, IGpuBuffer col)
    {
        if (!Conv2DColumnsGemm(a, col)) ConvEpilogue.RunPasses(this, a);
    }

    // The im2col + GEMM convolution's layout, bias and ReLU in one pass, through this module's epilogue kernels.
    private bool TryFusedConvEpilogue(IGpuBuffer gemmOutput, in TunedConv2DArgs a)
        => PreActivatedConvReady && PortablePreActivatedConv.TryGemmEpilogue(LaunchPreActivatedConv, gemmOutput, a);

    /// <inheritdoc/>
    bool IConvPreActivationBackend.TryConv2DPreActivatedBiasActivation(IGpuBuffer input, IGpuBuffer scale, IGpuBuffer shift,
        IGpuBuffer kernel, IGpuBuffer? bias, IGpuBuffer output,
        int batch, int inChannels, int inHeight, int inWidth,
        int outChannels, int outHeight, int outWidth,
        int kernelH, int kernelW,
        int strideH, int strideW, int padH, int padW,
        int dilationH, int dilationW, FusedActivationType activation)
    {
        if (!PreActivatedConvReady) return false;
        if (!PortablePreActivatedConv.TryForward(this, LaunchPreActivatedConv, PreActivatedRouteAdmits,
                PreActivatedColumnsConvolution, input, scale,
                shift, kernel, bias, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight, outWidth,
                kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, activation))
            return false;
        // As TryConv2DBiasActivation: the result is complete when this returns.
        Synchronize();
        return true;
    }

    /// <inheritdoc/>
    bool IRowConcatBackend.TryConcatRows2(IGpuBuffer a, int colsA, IGpuBuffer b, int colsB, IGpuBuffer destination, int rows)
        => PreActivatedConvReady
           && PortablePreActivatedConv.TryConcatRows2(LaunchPreActivatedConv, a, colsA, b, colsB, destination, rows);
}
