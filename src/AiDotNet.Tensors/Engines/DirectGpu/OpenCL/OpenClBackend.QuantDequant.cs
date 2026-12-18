// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Threading;
using AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

public sealed partial class OpenClBackend
{
    private const int QuantDequantMaxGroups = 65535;
    private int _quantDequantReady; // 0 = uninitialized, 1 = ready

    private DirectOpenClKernel GetQuantDequantKernel(string kernelName)
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("OpenCL backend is not available.");

        if (Volatile.Read(ref _quantDequantReady) != 1)
        {
            lock (_tunedSlotsLock)
            {
                if (_quantDequantReady != 1)
                {
                    var context = _context;
                    if (context is null)
                        throw new GpuCapabilityUnavailableException("OpenCL context is not available.");
                    var program = CompileOrLoadCached(
                        OpenClQuantDequantKernels.GetSource(),
                        OpenClBuildOptions.SafeMathFlags,
                        "quant/dequant kernels");
                    var built = new List<(string, DirectOpenClKernel)>();
                    try
                    {
                        foreach (var name in OpenClQuantDequantKernels.GetKernelNames())
                            built.Add((name, new DirectOpenClKernel(context, program, name)));
                    }
                    catch
                    {
                        foreach (var (_, k) in built) k.Dispose();
                        program.Dispose();
                        throw;
                    }
                    _programs.Add(program);
                    foreach (var (name, k) in built) _kernelCache[name] = k;
                    Volatile.Write(ref _quantDequantReady, 1);
                }
            }
        }

        if (!_kernelCache.TryGetValue(kernelName, out var kernel))
            throw new GpuCapabilityUnavailableException($"OpenCL kernel not found: {kernelName}");
        return kernel;
    }

    private int QuantDequantLocalSize(string kernelName)
    {
        int size = KernelWorkGroupSize(kernelName);
        if (size <= 0) size = (int)Math.Min(_maxWorkGroupSize, (ulong)int.MaxValue);
        return Math.Max(1, Math.Min(OpenClQuantDequantKernels.GroupSize, size));
    }

    private static int QuantDequantGlobalSize(long totalElements, int localSize)
    {
        long groups = Math.Min(QuantDequantMaxGroups, Math.Max(1L, (totalElements + localSize - 1) / localSize));
        return (int)(groups * localSize);
    }

    /// <inheritdoc />
    public void DequantInt4ToFp32(
        IGpuBuffer weightsInt4Packed,
        IGpuBuffer scalesFp32,
        IGpuBuffer outFp32,
        int numElements,
        int groupSize)
    {
        if (!QuantDequantValidation.ValidateDequantInt4(weightsInt4Packed, scalesFp32, outFp32, numElements, groupSize))
            return;

        string name = OpenClQuantDequantKernels.DequantInt4KernelName;
        var kernel = GetQuantDequantKernel(name);
        int local = QuantDequantLocalSize(name);
        kernel.SetArg(0, BufferHandle(weightsInt4Packed));
        kernel.SetArg(1, BufferHandle(scalesFp32));
        kernel.SetArg(2, BufferHandle(outFp32));
        kernel.SetArg(3, numElements);
        kernel.SetArg(4, groupSize);
        kernel.Execute1D(QuantDequantGlobalSize(numElements, local), local);
    }

    /// <inheritdoc />
    public void DequantFp8E4M3Scaled2DToFp32(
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

        string name = OpenClQuantDequantKernels.DequantFp8E4M3Scaled2DKernelName;
        var kernel = GetQuantDequantKernel(name);
        int local = QuantDequantLocalSize(name);
        kernel.SetArg(0, BufferHandle(weightsFp8));
        kernel.SetArg(1, BufferHandle(scales2DFp32));
        kernel.SetArg(2, BufferHandle(outFp32));
        kernel.SetArg(3, rows);
        kernel.SetArg(4, cols);
        kernel.SetArg(5, blockRows);
        kernel.SetArg(6, blockCols);
        kernel.Execute1D(QuantDequantGlobalSize(total, local), local);
    }

    /// <inheritdoc />
    public void CausalDepthwiseConv1dSilu(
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

        string name = OpenClQuantDequantKernels.CausalDepthwiseConv1dSiluKernelName;
        var kernel = GetQuantDequantKernel(name);
        int local = QuantDequantLocalSize(name);
        kernel.SetArg(0, BufferHandle(input));
        kernel.SetArg(1, BufferHandle(weight));
        kernel.SetArg(2, BufferHandle(output));
        kernel.SetArg(3, batch);
        kernel.SetArg(4, seqLen);
        kernel.SetArg(5, channels);
        kernel.SetArg(6, kernelSize);
        kernel.Execute1D(QuantDequantGlobalSize(total, local), local);
    }
}
