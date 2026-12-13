// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

public sealed partial class HipBackend : IFastWalshHadamardBackend
{
    void IFastWalshHadamardBackend.FastWalshHadamard(IGpuBuffer data, int outer, int axisLen, int inner, int blockSize)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (TryFastWalshHadamardFused(data, data, outer, axisLen, inner, blockSize))
            return;
        FastWalshHadamardStages.Run(data, outer, axisLen, inner, blockSize, (threads, h, scale) =>
            LaunchBatch(BatchExecutionCudaKernels.FastWalshHadamardStage, threads, data, outer, axisLen, inner, blockSize, h, scale));
    }

    bool IFastWalshHadamardBackend.TryFastWalshHadamardOutOfPlace(IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
        => TryFastWalshHadamardFused(input, output, outer, axisLen, inner, blockSize);

    // One 256-lane workgroup per block (LaunchBatch's block width); HIP compiles the batch module precisely, so the
    // fused kernel keeps subnormals like the stage kernel.
    private bool TryFastWalshHadamardFused(IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
    {
        if (!FastWalshHadamardStages.TryGetFusedLaunch(input, output, outer, axisLen, inner, blockSize, out var launch))
            return false;
        if (!_kernelCache.ContainsKey(BatchExecutionCudaKernels.FastWalshHadamardFusedBlock))
            return false;
        LaunchBatch(BatchExecutionCudaKernels.FastWalshHadamardFusedBlock, checked(launch.NumBlocks * DefaultBlockSize),
            input, output, launch.NumBlocks, blockSize, launch.Scale);
        return true;
    }
}
