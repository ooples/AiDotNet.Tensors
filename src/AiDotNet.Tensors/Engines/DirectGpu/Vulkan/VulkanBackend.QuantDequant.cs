// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

public sealed unsafe partial class VulkanBackend
{
    private const int QuantDequantMaxGroups = 65535;
    private bool _quantDequantReady;

    private void EnsureQuantDequantPipelines()
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("Vulkan backend is not available.");

        if (_quantDequantReady)
            return;

        lock (_tunedSlotsLock)
        {
            if (!_quantDequantReady)
            {
                foreach (var (shader, bindings, pushInts) in VulkanQuantDequantKernels.GetAllSpecs())
                {
                    if (GetOrCreateGlslPipeline(shader, bindings, (uint)(pushInts * sizeof(uint))) is null)
                        throw new GpuCapabilityUnavailableException("Failed to compile Vulkan quant/dequant GLSL pipeline.");
                }
                _quantDequantReady = true;
            }
        }
    }

    private void DispatchVulkanQuantDequant1D(string shader, uint[] push, long totalElements, params IGpuBuffer[] buffers)
    {
        EnsureQuantDequantPipelines();
        int groups = (int)Math.Min(QuantDequantMaxGroups, Math.Max(1L,
            (totalElements + VulkanQuantDequantKernels.GroupSize - 1) / VulkanQuantDequantKernels.GroupSize));
        TryDispatchConvPoolGlsl(shader, push, groups * VulkanQuantDequantKernels.GroupSize, buffers);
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

        DispatchVulkanQuantDequant1D(
            VulkanQuantDequantKernels.DequantInt4ToFp32,
            new[] { unchecked((uint)numElements), unchecked((uint)groupSize) },
            numElements,
            weightsInt4Packed, scalesFp32, outFp32);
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

        if (total > uint.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(rows), "Vulkan 32-bit element indexing limit exceeded.");

        DispatchVulkanQuantDequant1D(
            VulkanQuantDequantKernels.DequantFp8E4M3Scaled2DToFp32,
            new[] { unchecked((uint)rows), unchecked((uint)cols), unchecked((uint)blockRows), unchecked((uint)blockCols) },
            total,
            weightsFp8, scales2DFp32, outFp32);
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

        if (total > uint.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(batch), "Vulkan 32-bit element indexing limit exceeded.");

        DispatchVulkanQuantDequant1D(
            VulkanQuantDequantKernels.CausalDepthwiseConv1dSilu,
            new[] { unchecked((uint)batch), unchecked((uint)seqLen), unchecked((uint)channels), unchecked((uint)kernelSize) },
            total,
            input, weight, output);
    }
}
