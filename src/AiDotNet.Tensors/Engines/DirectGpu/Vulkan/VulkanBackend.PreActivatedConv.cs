// Copyright (c) CrowdTrainer LLC. All rights reserved.
using System;
using System.Collections.Generic;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

// The pre-activated convolution (inference batch norm and ReLU applied as the column matrix is read from the input, never
// written on their own) and the two-input row concatenation, through PreActivatedConvKernelTemplate's kernels as GLSL
// compute shaders, built on first need (#1749).
public sealed unsafe partial class VulkanBackend : IConvPreActivationBackend, IRowConcatBackend
{
    private static readonly Dictionary<string, string> s_preActivatedConvShaders = BuildPreActivatedConvShaders();

    private static Dictionary<string, string> BuildPreActivatedConvShaders()
    {
        var shaders = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (var name in PreActivatedConvKernelTemplate.GetKernelNames())
            shaders[name] = PreActivatedConvKernelTemplate.GetGlslSource(name);
        return shaders;
    }

    private bool? _preActivatedConvReady;

    // Both pipelines, built once; a shader the driver rejects leaves the engine's base path serving, and says why.
    private bool PreActivatedConvReady
    {
        get
        {
            if (_preActivatedConvReady is { } ready) return ready;
            lock (_tunedSlotsLock)
            {
                if (_preActivatedConvReady is null)
                {
                    bool ok = true;
                    try
                    {
                        EnsureInitialized();
                        foreach (var spec in PreActivatedConvKernelTemplate.Kernels)
                            if (GetOrCreateGlslPipeline(s_preActivatedConvShaders[spec.Name], spec.Buffers.Length,
                                    (uint)(spec.Ints.Length * sizeof(uint))) is null)
                            {
                                System.Diagnostics.Trace.TraceWarning(
                                    $"Vulkan pre-activated convolution kernels unavailable: '{spec.Name}' did not build.");
                                ok = false;
                                break;
                            }
                    }
                    catch (Exception ex)
                    {
                        System.Diagnostics.Trace.TraceWarning($"Vulkan pre-activated convolution kernels unavailable: {ex.Message}");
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
        var push = new uint[ints.Length];
        for (int i = 0; i < ints.Length; i++) push[i] = unchecked((uint)ints[i]);
        // The shaders' local size is the group size, so the thread count dispatches exactly `groups` workgroups.
        TryDispatchConvPoolGlsl(s_preActivatedConvShaders[kernelName], push,
            groups * PreActivatedConvKernelTemplate.GroupSize, buffers);
    }

    // Where the convolution slot runs im2col + GEMM for the shape (PortablePreActivatedConv.ResolvesToIm2ColGemm).
    private bool PreActivatedRouteAdmits(in TunedConv2DArgs a)
        => PortablePreActivatedConv.ResolvesToIm2ColGemm(Conv2DForwardSlot, a, "vulkan.conv2d.im2col_gemm");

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
        => PreActivatedConvReady
           && PortablePreActivatedConv.TryForward(this, LaunchPreActivatedConv, PreActivatedRouteAdmits,
                PreActivatedColumnsConvolution, input, scale,
               shift, kernel, bias, output, batch, inChannels, inHeight, inWidth, outChannels, outHeight, outWidth,
               kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW, activation);

    /// <inheritdoc/>
    bool IRowConcatBackend.TryConcatRows2(IGpuBuffer a, int colsA, IGpuBuffer b, int colsB, IGpuBuffer destination, int rows)
        => PreActivatedConvReady
           && PortablePreActivatedConv.TryConcatRows2(LaunchPreActivatedConv, a, colsA, b, colsB, destination, rows);
}
