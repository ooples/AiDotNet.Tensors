// Copyright (c) CrowdTrainer LLC. All rights reserved.
#if NET7_0_OR_GREATER
namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

internal static partial class WebGpuBatchExecutionKernels
{
    // The WGSL port of BatchExecutionCudaKernels.FastWalshHadamardSource.
    internal static readonly string FastWalshHadamardStage = Shader(new[] { "rw:data" },
        "outer: i32, axisLen: i32, inner: i32, blockSize: i32, h: i32, scale: f32", Main + @"
    let halfAxis = p.axisLen / 2;
    if (i >= p.outer * halfAxis * p.inner) { return; }
    let s = i % p.inner; let rest = i / p.inner; let pair = rest % halfAxis; let o = rest / halfAxis;
    let halfBlock = p.blockSize / 2; let blk = pair / halfBlock; let q = pair % halfBlock;
    let a = blk * p.blockSize + (q / p.h) * 2 * p.h + (q % p.h);
    let ia = (o * p.axisLen + a) * p.inner + s; let ib = ia + p.h * p.inner;
    let u = data[ia]; let v = data[ib];
    data[ia] = (u + v) * p.scale; data[ib] = (u - v) * p.scale;
}");
}

public sealed partial class WebGpuBackend : IFastWalshHadamardBackend
{
    void IFastWalshHadamardBackend.FastWalshHadamard(IGpuBuffer data, int outer, int axisLen, int inner, int blockSize)
        => FastWalshHadamardStages.Run(data, outer, axisLen, inner, blockSize, (threads, h, scale) =>
            LaunchBatch(BatchExecutionCudaKernels.FastWalshHadamardStage, threads, data, outer, axisLen, inner, blockSize, h, scale));

    bool IFastWalshHadamardBackend.TryFastWalshHadamardOutOfPlace(IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
        => false;
}
#endif
