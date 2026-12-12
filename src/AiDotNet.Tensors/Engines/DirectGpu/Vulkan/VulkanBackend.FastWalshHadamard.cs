// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

internal static partial class VulkanBatchExecutionKernels
{
    // The GLSL port of BatchExecutionCudaKernels.FastWalshHadamardSource; precise keeps each sum and product rounded
    // separately, as the CPU reference computes them.
    internal static readonly string FastWalshHadamardStageShader = Shader(new[] { "rw:data" },
        "int outer; int axisLen; int inner; int blockSize; int h; float scale;", @"
void main() {
    int t = bx_gid(); int halfAxis = axisLen / 2; if (t >= outer * halfAxis * inner) return;
    int s = t % inner; int rest = t / inner; int p = rest % halfAxis; int o = rest / halfAxis;
    int halfBlock = blockSize / 2; int blk = p / halfBlock; int q = p % halfBlock;
    int a = blk * blockSize + (q / h) * 2 * h + (q % h);
    int ia = (o * axisLen + a) * inner + s; int ib = ia + h * inner;
    float u = data[ia]; float v = data[ib];
    precise float sum = u + v; precise float diff = u - v;
    precise float scaledSum = sum * scale; precise float scaledDiff = diff * scale;
    data[ia] = scaledSum; data[ib] = scaledDiff;
}
");
}

public sealed partial class VulkanBackend : IFastWalshHadamardBackend
{
    void IFastWalshHadamardBackend.FastWalshHadamard(IGpuBuffer data, int outer, int axisLen, int inner, int blockSize)
        => FastWalshHadamardStages.Run(data, outer, axisLen, inner, blockSize, (threads, h, scale) =>
            GlslNaryOp(VulkanBatchExecutionKernels.FastWalshHadamardStageShader, new[] { data }, threads,
                new[] { Bits(outer), Bits(axisLen), Bits(inner), Bits(blockSize), Bits(h), FloatBits(scale) }));

    bool IFastWalshHadamardBackend.TryFastWalshHadamardOutOfPlace(IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
        => false;
}
