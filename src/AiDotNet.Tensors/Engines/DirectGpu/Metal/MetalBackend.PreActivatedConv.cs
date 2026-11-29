// Copyright (c) CrowdTrainer LLC. All rights reserved.
// NOTE: validated only on a Metal runner -- the dev box has no Apple GPU. The template emits the same bodies as the
// OpenCL instance, whose PreActivatedConvPortTests run on a real device.
using System;
using static AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

// The pre-activated convolution (inference batch norm and ReLU applied as the column matrix is read from the input, never
// written on their own) and the two-input row concatenation, through PreActivatedConvKernelTemplate's kernels, compiled as
// their own library on first need (#1749).
public sealed partial class MetalBackend : IConvPreActivationBackend, IRowConcatBackend
{
    private const string PreActivatedConvLibraryName = "PreActivatedConv";
    private IntPtr _preActivatedConvLibrary;
    private bool? _preActivatedConvReady;

    // The library, compiled once, and both kernels able to run 256 threads in one threadgroup; otherwise the engine's base
    // path serves, and the trace says why.
    private bool PreActivatedConvReady
    {
        get
        {
            if (_preActivatedConvReady is { } ready) return ready;
            lock (_tunedSlotsLock)
            {
                if (_preActivatedConvReady is null)
                {
                    bool ok;
                    try
                    {
                        _preActivatedConvLibrary = _shaderLibrary.CompileLibrary(PreActivatedConvLibraryName,
                            PreActivatedConvKernelTemplate.GetModuleSource(WinogradKernelDialect.Metal));
                        ok = _preActivatedConvLibrary != IntPtr.Zero;
                        if (ok)
                            foreach (var name in PreActivatedConvKernelTemplate.GetKernelNames())
                                ok &= GetPipeline(PreActivatedConvLibraryName, _preActivatedConvLibrary, name)
                                    .MaxTotalThreadsPerThreadgroup >= PreActivatedConvKernelTemplate.GroupSize;
                    }
                    catch (Exception ex)
                    {
                        System.Diagnostics.Trace.TraceWarning($"Metal pre-activated convolution kernels unavailable: {ex.Message}");
                        ok = false;
                    }
                    _preActivatedConvReady = ok;
                }
                return _preActivatedConvReady.Value;
            }
        }
    }

    private void LaunchPreActivatedConv(string kernelName, int groups, IGpuBuffer[] buffers, int[] ints)
    {
        var pipeline = GetPipeline(PreActivatedConvLibraryName, _preActivatedConvLibrary, kernelName);
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        for (int i = 0; i < buffers.Length; i++) encoder.SetBuffer((MetalGpuBuffer)buffers[i], i);
        for (int i = 0; i < ints.Length; i++) encoder.SetBytes((uint)ints[i], (uint)(buffers.Length + i));
        encoder.DispatchThreadgroups(new MTLSize((ulong)groups, 1, 1),
            new MTLSize((ulong)PreActivatedConvKernelTemplate.GroupSize, 1, 1));
    }

    // Where the convolution slot runs im2col + GEMM for the shape (PortablePreActivatedConv.ResolvesToIm2ColGemm).
    private bool PreActivatedRouteAdmits(in TunedConv2DArgs a)
        => PortablePreActivatedConv.ResolvesToIm2ColGemm(Conv2DForwardSlot, a, "metal.conv2d.im2col_gemm");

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
        ThrowIfDisposed();
        return PreActivatedConvReady
               && PortablePreActivatedConv.TryForward(this, LaunchPreActivatedConv, PreActivatedRouteAdmits,
                PreActivatedColumnsConvolution, input,
                   scale, shift, kernel, bias, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight,
                   outWidth, kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, activation);
    }

    /// <inheritdoc/>
    bool IRowConcatBackend.TryConcatRows2(IGpuBuffer a, int colsA, IGpuBuffer b, int colsB, IGpuBuffer destination, int rows)
        => PreActivatedConvReady
           && PortablePreActivatedConv.TryConcatRows2(LaunchPreActivatedConv, a, colsA, b, colsB, destination, rows);
}
