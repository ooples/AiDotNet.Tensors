// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

public sealed partial class HipBackend
{
    private const int QuantDequantMaxGrid = 65535;
    private IntPtr _quantDequantModule;
    private bool _quantDequantReady;

    private IntPtr GetQuantDequantKernel(string kernelName)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("HIP backend is not available.");

        if (!_quantDequantReady)
        {
            lock (_tunedSlotsLock)
            {
                if (!_quantDequantReady)
                {
                    var failure = CompileKernelModule(
                        HipQuantDequantKernels.GetSource(),
                        "quant_dequant_kernels",
                        ref _quantDequantModule,
                        HipQuantDequantKernels.GetKernelNames(),
                        useFastMath: false);
                    if (failure is not null)
                        throw new GpuCapabilityUnavailableException($"HIP quant/dequant kernels unavailable: {failure.Message}", failure);
                    _quantDequantReady = true;
                }
            }
        }

        if (!HasTunedKernel(kernelName))
            throw new GpuCapabilityUnavailableException($"HIP kernel not found: {kernelName}");
        return TunedKernel(kernelName);
    }

    private static uint QuantDequantGrid1D(long totalElements)
        => (uint)Math.Min(QuantDequantMaxGrid, Math.Max(1L,
            (totalElements + HipQuantDequantKernels.GroupSize - 1) / HipQuantDequantKernels.GroupSize));

    /// <inheritdoc />
    public unsafe void DequantInt4ToFp32(
        IGpuBuffer weightsInt4Packed,
        IGpuBuffer scalesFp32,
        IGpuBuffer outFp32,
        int numElements,
        int groupSize)
    {
        if (!QuantDequantValidation.ValidateDequantInt4(weightsInt4Packed, scalesFp32, outFp32, numElements, groupSize))
            return;

        IntPtr fn = GetQuantDequantKernel(HipQuantDequantKernels.DequantInt4KernelName);
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr pw = weightsInt4Packed.Handle, ps = scalesFp32.Handle, po = outFp32.Handle;
        int n = numElements, gs = groupSize;
        void** args = stackalloc void*[5];
        args[0] = &pw; args[1] = &ps; args[2] = &po; args[3] = &n; args[4] = &gs;
        LaunchKernel(fn, QuantDequantGrid1D(numElements), HipQuantDequantKernels.GroupSize, args);
    }

    /// <inheritdoc />
    public unsafe void DequantFp8E4M3Scaled2DToFp32(
        IGpuBuffer weightsFp8,
        IGpuBuffer scales2DFp32,
        IGpuBuffer outFp32,
        int rows,
        int cols,
        int blockRows,
        int blockCols)
    {
        if (!QuantDequantValidation.ValidateDequantFp8E4M3Scaled2D(weightsFp8, scales2DFp32, outFp32, rows, cols, blockRows, blockCols, out long total))
            return;

        IntPtr fn = GetQuantDequantKernel(HipQuantDequantKernels.DequantFp8E4M3Scaled2DKernelName);
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr pw = weightsFp8.Handle, ps = scales2DFp32.Handle, po = outFp32.Handle;
        int r = rows, c = cols, br = blockRows, bc = blockCols;
        void** args = stackalloc void*[7];
        args[0] = &pw; args[1] = &ps; args[2] = &po; args[3] = &r; args[4] = &c; args[5] = &br; args[6] = &bc;
        LaunchKernel(fn, QuantDequantGrid1D(total), HipQuantDequantKernels.GroupSize, args);
    }

    /// <inheritdoc />
    public unsafe void CausalDepthwiseConv1dSilu(
        IGpuBuffer input,
        IGpuBuffer weight,
        IGpuBuffer output,
        int batch,
        int seqLen,
        int channels,
        int kernelSize)
    {
        if (!QuantDequantValidation.ValidateCausalDepthwiseConv1dSilu(input, weight, output, batch, seqLen, channels, kernelSize, out long total))
            return;

        IntPtr fn = GetQuantDequantKernel(HipQuantDequantKernels.CausalDepthwiseConv1dSiluKernelName);
        ((IThreadContextBackend)this).EnsureContextCurrent();
        IntPtr px = input.Handle, pw = weight.Handle, py = output.Handle;
        int b = batch, s = seqLen, ch = channels, k = kernelSize;
        void** args = stackalloc void*[7];
        args[0] = &px; args[1] = &pw; args[2] = &py; args[3] = &b; args[4] = &s; args[5] = &ch; args[6] = &k;
        LaunchKernel(fn, QuantDequantGrid1D(total), HipQuantDequantKernels.GroupSize, args);
    }
}
