// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend : IFastWalshHadamardBackend
{
    void IFastWalshHadamardBackend.FastWalshHadamard(IGpuBuffer data, int outer, int axisLen, int inner, int blockSize)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (TryFastWalshHadamardOutOfPlace(data, data, outer, axisLen, inner, blockSize))
            return;

        FastWalshHadamardStages.Run(data, outer, axisLen, inner, blockSize, (threads, h, scale) =>
            LaunchBatchKernel(BatchExecutionCudaKernels.FastWalshHadamardStage, threads, data, outer, axisLen, inner, blockSize, h, scale));
    }

    bool IFastWalshHadamardBackend.TryFastWalshHadamardOutOfPlace(
        IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
        => TryFastWalshHadamardOutOfPlace(input, output, outer, axisLen, inner, blockSize);

    // blockSize / 2 lanes per block (at most 256): each lane owns one butterfly pair of every stage.
    internal unsafe bool TryFastWalshHadamardOutOfPlace(
        IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
    {
        if (!FastWalshHadamardStages.TryGetFusedLaunch(input, output, outer, axisLen, inner, blockSize, out var launch))
            return false;
        if (!_kernelCache.TryGetValue(BatchExecutionCudaKernels.FastWalshHadamardFusedBlock, out var kernel))
            return false;

        int numBlocks = launch.NumBlocks;
        float scale = launch.Scale;
        int halfBlock = blockSize >> 1;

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
