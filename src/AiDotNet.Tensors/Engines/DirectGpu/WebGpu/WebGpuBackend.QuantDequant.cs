#if NET7_0_OR_GREATER
// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

public sealed partial class WebGpuBackend
{
    private const string QuantDequantModulePrefix = "QuantDequant_";
    private const int QuantDequantMaxGroups = 65535;
    private bool _quantDequantReady;

    private void EnsureQuantDequantPipelines()
    {
        if (!IsAvailable)
            throw new GpuCapabilityUnavailableException("WebGPU backend is not available.");
        RequireSynchronousRoute();

        if (_quantDequantReady)
            return;

        lock (_tunedSlotsLock)
        {
            if (!_quantDequantReady)
            {
                foreach (var name in WebGpuQuantDequantKernels.GetKernelNames())
                {
                    GetOrCreatePipelineAsync(
                        QuantDequantModulePrefix + name,
                        WebGpuQuantDequantKernels.SourceFor(name),
                        name).GetAwaiter().GetResult();
                }
                _quantDequantReady = true;
            }
        }
    }

    private void DispatchWebGpuQuantDequant(string kernelName, long totalElements, IGpuBuffer[] buffers, int a, int b, int c = 0, int d = 0)
    {
        EnsureQuantDequantPipelines();
        int groups = (int)Math.Min(QuantDequantMaxGroups, Math.Max(1L,
            (totalElements + WebGpuQuantDequantKernels.GroupSize - 1) / WebGpuQuantDequantKernels.GroupSize));
        var uniforms = new float[WebGpuQuantDequantKernels.UniformWords];
        uniforms[0] = BitConverter.Int32BitsToSingle(a);
        uniforms[1] = BitConverter.Int32BitsToSingle(b);
        uniforms[2] = BitConverter.Int32BitsToSingle(c);
        uniforms[3] = BitConverter.Int32BitsToSingle(d);
        DispatchNBufferAsync(
            QuantDequantModulePrefix + kernelName,
            WebGpuQuantDequantKernels.SourceFor(kernelName),
            kernelName,
            buffers,
            uniforms,
            groups * WebGpuQuantDequantKernels.GroupSize).GetAwaiter().GetResult();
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

        DispatchWebGpuQuantDequant(
            WebGpuQuantDequantKernels.DequantInt4KernelName,
            numElements,
            new[] { weightsInt4Packed, scalesFp32, outFp32 },
            numElements, groupSize);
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
            throw new ArgumentOutOfRangeException(nameof(rows), "WebGPU 32-bit element indexing limit exceeded.");

        DispatchWebGpuQuantDequant(
            WebGpuQuantDequantKernels.DequantFp8E4M3Scaled2DKernelName,
            total,
            new[] { weightsFp8, scales2DFp32, outFp32 },
            rows, cols, blockRows, blockCols);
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
            throw new ArgumentOutOfRangeException(nameof(batch), "WebGPU 32-bit element indexing limit exceeded.");

        DispatchWebGpuQuantDequant(
            WebGpuQuantDequantKernels.CausalDepthwiseConv1dSiluKernelName,
            total,
            new[] { input, weight, output },
            batch, seqLen, channels, kernelSize);
    }
}
#endif
