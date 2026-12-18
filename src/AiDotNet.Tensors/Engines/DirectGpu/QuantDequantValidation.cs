// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;

namespace AiDotNet.Tensors.Engines.DirectGpu;

internal static class QuantDequantValidation
{
    internal static bool ValidateDequantInt4(
        IGpuBuffer weightsInt4Packed,
        IGpuBuffer scalesFp32,
        IGpuBuffer outFp32,
        int numElements,
        int groupSize)
    {
        if (weightsInt4Packed is null) throw new ArgumentNullException(nameof(weightsInt4Packed));
        if (scalesFp32 is null) throw new ArgumentNullException(nameof(scalesFp32));
        if (outFp32 is null) throw new ArgumentNullException(nameof(outFp32));
        if (numElements < 0) throw new ArgumentOutOfRangeException(nameof(numElements), "numElements must be non-negative.");
        if (groupSize <= 0) throw new ArgumentOutOfRangeException(nameof(groupSize), "groupSize must be positive.");
        if (numElements == 0) return false;

        long requiredPackedBytes = ((long)numElements + 1) / 2;
        long requiredScaleBytes = (((long)numElements + groupSize - 1) / groupSize) * sizeof(float);
        long requiredOutBytes = (long)numElements * sizeof(float);
        if (weightsInt4Packed.SizeInBytes < requiredPackedBytes)
            throw new ArgumentException($"weightsInt4Packed buffer too small: {weightsInt4Packed.SizeInBytes} < {requiredPackedBytes} bytes.", nameof(weightsInt4Packed));
        if (scalesFp32.SizeInBytes < requiredScaleBytes)
            throw new ArgumentException($"scalesFp32 buffer too small: {scalesFp32.SizeInBytes} < {requiredScaleBytes} bytes.", nameof(scalesFp32));
        if (outFp32.SizeInBytes < requiredOutBytes)
            throw new ArgumentException($"outFp32 buffer too small: {outFp32.SizeInBytes} < {requiredOutBytes} bytes.", nameof(outFp32));
        return true;
    }

    internal static bool ValidateDequantFp8E4M3Scaled2D(
        IGpuBuffer weightsFp8,
        IGpuBuffer scales2DFp32,
        IGpuBuffer outFp32,
        int rows,
        int cols,
        int blockRows,
        int blockCols,
        out long total)
    {
        if (weightsFp8 is null) throw new ArgumentNullException(nameof(weightsFp8));
        if (scales2DFp32 is null) throw new ArgumentNullException(nameof(scales2DFp32));
        if (outFp32 is null) throw new ArgumentNullException(nameof(outFp32));
        if (rows < 0) throw new ArgumentOutOfRangeException(nameof(rows), "rows must be non-negative.");
        if (cols < 0) throw new ArgumentOutOfRangeException(nameof(cols), "cols must be non-negative.");
        if (blockRows <= 0) throw new ArgumentOutOfRangeException(nameof(blockRows), "blockRows must be positive.");
        if (blockCols <= 0) throw new ArgumentOutOfRangeException(nameof(blockCols), "blockCols must be positive.");
        total = (long)rows * cols;
        if (total == 0) return false;

        long scaleRows = ((long)rows + blockRows - 1) / blockRows;
        long scaleCols = ((long)cols + blockCols - 1) / blockCols;
        long requiredScaleBytes = scaleRows * scaleCols * sizeof(float);
        long requiredOutBytes = total * sizeof(float);
        if (weightsFp8.SizeInBytes < total)
            throw new ArgumentException($"weightsFp8 buffer too small: {weightsFp8.SizeInBytes} < {total} bytes.", nameof(weightsFp8));
        if (scales2DFp32.SizeInBytes < requiredScaleBytes)
            throw new ArgumentException($"scales2DFp32 buffer too small: {scales2DFp32.SizeInBytes} < {requiredScaleBytes} bytes.", nameof(scales2DFp32));
        if (outFp32.SizeInBytes < requiredOutBytes)
            throw new ArgumentException($"outFp32 buffer too small: {outFp32.SizeInBytes} < {requiredOutBytes} bytes.", nameof(outFp32));
        return true;
    }

    internal static bool ValidateCausalDepthwiseConv1dSilu(
        IGpuBuffer input,
        IGpuBuffer weight,
        IGpuBuffer output,
        int batch,
        int seqLen,
        int channels,
        int kernelSize,
        out long total)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (weight is null) throw new ArgumentNullException(nameof(weight));
        if (output is null) throw new ArgumentNullException(nameof(output));
        if (batch < 0) throw new ArgumentOutOfRangeException(nameof(batch), "batch must be non-negative.");
        if (seqLen < 0) throw new ArgumentOutOfRangeException(nameof(seqLen), "seqLen must be non-negative.");
        if (channels < 0) throw new ArgumentOutOfRangeException(nameof(channels), "channels must be non-negative.");
        if (kernelSize <= 0) throw new ArgumentOutOfRangeException(nameof(kernelSize), "kernelSize must be positive.");
        total = checked((long)batch * seqLen * channels);
        if (total == 0) return false;

        long requiredIoBytes = total * sizeof(float);
        long requiredWeightBytes = (long)channels * kernelSize * sizeof(float);
        if (input.SizeInBytes < requiredIoBytes)
            throw new ArgumentException($"input buffer too small: {input.SizeInBytes} < {requiredIoBytes} bytes.", nameof(input));
        if (weight.SizeInBytes < requiredWeightBytes)
            throw new ArgumentException($"weight buffer too small: {weight.SizeInBytes} < {requiredWeightBytes} bytes.", nameof(weight));
        if (output.SizeInBytes < requiredIoBytes)
            throw new ArgumentException($"output buffer too small: {output.SizeInBytes} < {requiredIoBytes} bytes.", nameof(output));
        return true;
    }
}
