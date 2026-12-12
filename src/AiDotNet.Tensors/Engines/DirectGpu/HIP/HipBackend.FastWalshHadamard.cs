// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

public sealed partial class HipBackend : IFastWalshHadamardBackend
{
    void IFastWalshHadamardBackend.FastWalshHadamard(IGpuBuffer data, int outer, int axisLen, int inner, int blockSize)
        => FastWalshHadamardStages.Run(data, outer, axisLen, inner, blockSize, (threads, h, scale) =>
            LaunchBatch(BatchExecutionCudaKernels.FastWalshHadamardStage, threads, data, outer, axisLen, inner, blockSize, h, scale));

    bool IFastWalshHadamardBackend.TryFastWalshHadamardOutOfPlace(IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
        => false;
}
