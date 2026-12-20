// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using static AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

public sealed partial class MetalBackend
{
    private const string QuantDequantLibraryName = "QuantDequantKernels";
    private const int QuantDequantMaxGroups = 65535;
    private IntPtr _quantDequantLibrary;
    private bool _quantDequantReady;

    private void EnsureQuantDequantLibrary()
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("Metal backend is not available.");

        if (_quantDequantReady)
            return;

        lock (_tunedSlotsLock)
        {
            if (!_quantDequantReady)
            {
                _quantDequantLibrary = _shaderLibrary.CompileLibrary(
                    QuantDequantLibraryName,
                    MetalQuantDequantKernels.GetSource(),
                    requireStrictFloatingPoint: true);
                if (_quantDequantLibrary == IntPtr.Zero)
                    throw new GpuCapabilityUnavailableException("Failed to compile Metal quant/dequant shader library.");
                _quantDequantReady = true;
            }
        }
    }

    private void DispatchMetalQuantDequant(string kernelName, long totalElements, IGpuBuffer[] buffers, int[] ints)
    {
        EnsureQuantDequantLibrary();
        var pipeline = GetPipeline(QuantDequantLibraryName, _quantDequantLibrary, kernelName);
        int groupSize = Math.Max(1, Math.Min(MetalQuantDequantKernels.GroupSize, (int)pipeline.MaxTotalThreadsPerThreadgroup));
        ulong groups = (ulong)Math.Min(QuantDequantMaxGroups, Math.Max(1L, (totalElements + groupSize - 1) / groupSize));
        using var encoder = _commandQueue.CreateScopedComputeEncoder();
        encoder.SetPipelineState(pipeline.Handle);
        for (int i = 0; i < buffers.Length; i++) encoder.SetBuffer((MetalGpuBuffer)buffers[i], i);
        for (int i = 0; i < ints.Length; i++) encoder.SetBytes(ints[i], (uint)(buffers.Length + i));
        encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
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

        DispatchMetalQuantDequant(
            MetalQuantDequantKernels.DequantInt4KernelName,
            numElements,
            new[] { weightsInt4Packed, scalesFp32, outFp32 },
            new[] { numElements, groupSize });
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

        DispatchMetalQuantDequant(
            MetalQuantDequantKernels.DequantFp8E4M3Scaled2DKernelName,
            total,
            new[] { weightsFp8, scales2DFp32, outFp32 },
            new[] { rows, cols, blockRows, blockCols });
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

        DispatchMetalQuantDequant(
            MetalQuantDequantKernels.CausalDepthwiseConv1dSiluKernelName,
            total,
            new[] { input, weight, output },
            new[] { batch, seqLen, channels, kernelSize });
    }
}
