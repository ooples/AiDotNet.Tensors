// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend : IFastWalshHadamardBackend
{
    void IFastWalshHadamardBackend.FastWalshHadamard(IGpuBuffer data, int outer, int axisLen, int inner, int blockSize)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));

        if (inner == 1 && blockSize >= 2 && blockSize <= 512 && (blockSize & (blockSize - 1)) == 0
            && outer >= 1 && axisLen > 0 && axisLen % blockSize == 0
            && TryFastWalshHadamardOutOfPlace(data, data, outer, axisLen, inner, blockSize))
        {
            return;
        }

        FastWalshHadamardStages.Run(data, outer, axisLen, inner, blockSize, (threads, h, scale) =>
            LaunchBatchKernel(BatchExecutionCudaKernels.FastWalshHadamardStage, threads, data, outer, axisLen, inner, blockSize, h, scale));
    }

    bool IFastWalshHadamardBackend.TryFastWalshHadamardOutOfPlace(
        IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
        => TryFastWalshHadamardOutOfPlace(input, output, outer, axisLen, inner, blockSize);

    internal unsafe bool TryFastWalshHadamardOutOfPlace(
        IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
    {
        if (inner != 1 || blockSize < 2 || blockSize > 512 || (blockSize & (blockSize - 1)) != 0)
            return false;
        if (outer < 1 || axisLen <= 0 || axisLen % blockSize != 0)
            return false;
        if (input is null || output is null)
            return false;
        if (!_kernelCache.TryGetValue(BatchExecutionCudaKernels.FastWalshHadamardFusedBlock, out var kernel))
            return false;

        int count = checked(outer * axisLen);
        GpuBufferCapacity.Require(input, count, nameof(input));
        GpuBufferCapacity.Require(output, count, nameof(output));

        int numBlocks = checked(outer * (axisLen / blockSize));
        int halfBlock = blockSize >> 1;
        float scale = (float)(1.0 / Math.Sqrt(blockSize));

        using var _ = PushContext();
        IntPtr inPtr = input.Handle;
        IntPtr outPtr = output.Handle;
        void** args = stackalloc void*[5];
        args[0] = &inPtr;
        args[1] = &outPtr;
        args[2] = &numBlocks;
        args[3] = &blockSize;
        args[4] = &scale;
        LaunchKernel(kernel, (uint)numBlocks, (uint)halfBlock, args);
        return true;
    }
}
