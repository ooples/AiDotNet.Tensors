// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Internal CUDA dispatch for INT4 group dequantization, OCP FP8 E4M3 2D block-scaled
// dequantization (including subnormals), and causal depthwise Conv1D + SiLU.
// Compiles lazily into a dedicated module on first use (zero scratch allocations once compiled).

using System;
using AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend
{
    private bool _quantDequantModuleCompiled;

    private IntPtr GetQuantDequantKernel(string kernelName)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("CUDA backend is not available.");

        if (_quantDequantModuleCompiled && _kernelCache.TryGetValue(kernelName, out var cached))
            return cached;

        lock (_tunedSlotsLock)
        {
            if (!_quantDequantModuleCompiled)
            {
                using var _ = PushContext();
                CompileKernelModule(
                    _cuDevice,
                    CudaQuantDequantKernels.GetSource(),
                    "quant_dequant_kernels",
                    CudaQuantDequantKernels.GetKernelNames(),
                    useFastMath: false);
                _quantDequantModuleCompiled = true;
            }
        }

        return _kernelCache.TryGetValue(kernelName, out var kernel)
            ? kernel
            : throw new GpuCapabilityUnavailableException($"CUDA kernel not found: {kernelName}");
    }

    private static uint Compute1DGrid(long totalElements, string paramName)
    {
        long grid = (totalElements + DefaultBlockSize - 1) / DefaultBlockSize;
        if (grid > uint.MaxValue)
            throw new ArgumentOutOfRangeException(paramName, "Kernel launch grid exceeds the 1D CUDA limit.");
        return (uint)grid;
    }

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

        IntPtr fn = GetQuantDequantKernel(CudaQuantDequantKernels.DequantInt4KernelName);
        using var _ = PushContext();
        IntPtr pw = weightsInt4Packed.Handle;
        IntPtr ps = scalesFp32.Handle;
        IntPtr po = outFp32.Handle;
        int n = numElements;
        int gs = groupSize;
        void** args = stackalloc void*[5];
        args[0] = &pw;
        args[1] = &ps;
        args[2] = &po;
        args[3] = &n;
        args[4] = &gs;
        LaunchKernel(fn, Compute1DGrid(numElements, nameof(numElements)), (uint)DefaultBlockSize, args);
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

        IntPtr fn = GetQuantDequantKernel(CudaQuantDequantKernels.DequantFp8E4M3Scaled2DKernelName);
        using var _ = PushContext();
        IntPtr pw = weightsFp8.Handle;
        IntPtr ps = scales2DFp32.Handle;
        IntPtr po = outFp32.Handle;
        int r = rows;
        int c = cols;
        int br = blockRows;
        int bc = blockCols;
        void** args = stackalloc void*[7];
        args[0] = &pw;
        args[1] = &ps;
        args[2] = &po;
        args[3] = &r;
        args[4] = &c;
        args[5] = &br;
        args[6] = &bc;
        LaunchKernel(fn, Compute1DGrid(total, nameof(rows)), (uint)DefaultBlockSize, args);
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

        IntPtr fn = GetQuantDequantKernel(CudaQuantDequantKernels.CausalDepthwiseConv1dSiluKernelName);
        using var _ = PushContext();
        IntPtr px = input.Handle;
        IntPtr pw = weight.Handle;
        IntPtr py = output.Handle;
        int b = batch;
        int s = seqLen;
        int ch = channels;
        int k = kernelSize;
        void** args = stackalloc void*[7];
        args[0] = &px;
        args[1] = &pw;
        args[2] = &py;
        args[3] = &b;
        args[4] = &s;
        args[5] = &ch;
        args[6] = &k;
        LaunchKernel(fn, Compute1DGrid(total, nameof(batch)), (uint)DefaultBlockSize, args);
    }
}
