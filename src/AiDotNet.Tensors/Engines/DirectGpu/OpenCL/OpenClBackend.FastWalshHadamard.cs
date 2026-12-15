// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

public sealed partial class OpenClBackend : IFastWalshHadamardBackend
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

    // One workgroup per block, launched by the row launcher the weight-norm reductions use (a power-of-two width the
    // OpenCL pipeline supports, at most 256); bx_fwht_fused_block strides its lanes over the block, so any width is exact.
    private bool TryFastWalshHadamardFused(IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
    {
        if (!FastWalshHadamardStages.TryGetFusedLaunch(input, output, outer, axisLen, inner, blockSize, out var launch))
            return false;
        LaunchWeightNormRows(BatchExecutionCudaKernels.FastWalshHadamardFusedBlock, launch.NumBlocks,
            input, output, launch.NumBlocks, blockSize, launch.Scale);
        return true;
    }
}
