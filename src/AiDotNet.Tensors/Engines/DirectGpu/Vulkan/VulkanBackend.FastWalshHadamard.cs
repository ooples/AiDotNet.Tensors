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

    // The GLSL port of BatchExecutionCudaKernels.FastWalshHadamardFusedBlockSource: one 256-lane workgroup per block,
    // every stage in shared memory. Two bindings when the output is a separate buffer, one when it is transformed in
    // place (a buffer bound twice with a write would alias two qualified bindings).
    internal static readonly string FastWalshHadamardFusedShader = Shader(new[] { "r:x", "w:y" },
        "int numBlocks; int blockSize; float scale;", @"
shared float fwhtTile[512];
void main() {
    int blk = int(gl_WorkGroupID.x); int lane = int(gl_LocalInvocationID.x);
    if (blk >= numBlocks) return;
    int halfBlock = blockSize / 2; int baseIdx = blk * blockSize;
    for (int j = lane; j < blockSize; j += 256) fwhtTile[j] = x[baseIdx + j];
    barrier();
    for (int h = 1; h < halfBlock; h *= 2) {
        for (int q = lane; q < halfBlock; q += 256) {
            int a = (q / h) * 2 * h + (q % h); int b = a + h;
            float u = fwhtTile[a]; float v = fwhtTile[b];
            precise float sum = u + v; precise float diff = u - v;
            fwhtTile[a] = sum; fwhtTile[b] = diff;
        }
        barrier();
    }
    for (int q = lane; q < halfBlock; q += 256) {
        float u = fwhtTile[q]; float v = fwhtTile[q + halfBlock];
        precise float sum = u + v; precise float diff = u - v;
        precise float scaledSum = sum * scale; precise float scaledDiff = diff * scale;
        y[baseIdx + q] = scaledSum; y[baseIdx + q + halfBlock] = scaledDiff;
    }
}
");

    internal static readonly string FastWalshHadamardFusedInPlaceShader = Shader(new[] { "rw:data" },
        "int numBlocks; int blockSize; float scale;", @"
shared float fwhtTile[512];
void main() {
    int blk = int(gl_WorkGroupID.x); int lane = int(gl_LocalInvocationID.x);
    if (blk >= numBlocks) return;
    int halfBlock = blockSize / 2; int baseIdx = blk * blockSize;
    for (int j = lane; j < blockSize; j += 256) fwhtTile[j] = data[baseIdx + j];
    barrier();
    for (int h = 1; h < halfBlock; h *= 2) {
        for (int q = lane; q < halfBlock; q += 256) {
            int a = (q / h) * 2 * h + (q % h); int b = a + h;
            float u = fwhtTile[a]; float v = fwhtTile[b];
            precise float sum = u + v; precise float diff = u - v;
            fwhtTile[a] = sum; fwhtTile[b] = diff;
        }
        barrier();
    }
    for (int q = lane; q < halfBlock; q += 256) {
        float u = fwhtTile[q]; float v = fwhtTile[q + halfBlock];
        precise float sum = u + v; precise float diff = u - v;
        precise float scaledSum = sum * scale; precise float scaledDiff = diff * scale;
        data[baseIdx + q] = scaledSum; data[baseIdx + q + halfBlock] = scaledDiff;
    }
}
");
}

public sealed partial class VulkanBackend : IFastWalshHadamardBackend
{
    // The dispatch is one dimension of workgroups; 65,535 is the count every Vulkan device guarantees.
    private const int FastWalshHadamardMaxFusedBlocks = 65535;

    void IFastWalshHadamardBackend.FastWalshHadamard(IGpuBuffer data, int outer, int axisLen, int inner, int blockSize)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        if (TryFastWalshHadamardFused(data, data, outer, axisLen, inner, blockSize))
            return;
        FastWalshHadamardStages.Run(data, outer, axisLen, inner, blockSize, (threads, h, scale) =>
            GlslNaryOp(VulkanBatchExecutionKernels.FastWalshHadamardStageShader, new[] { data }, threads,
                new[] { Bits(outer), Bits(axisLen), Bits(inner), Bits(blockSize), Bits(h), FloatBits(scale) }));
    }

    bool IFastWalshHadamardBackend.TryFastWalshHadamardOutOfPlace(IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
        => TryFastWalshHadamardFused(input, output, outer, axisLen, inner, blockSize);

    private bool TryFastWalshHadamardFused(IGpuBuffer input, IGpuBuffer output, int outer, int axisLen, int inner, int blockSize)
    {
        if (!FastWalshHadamardStages.TryGetFusedLaunch(input, output, outer, axisLen, inner, blockSize, out var launch))
            return false;
        if (launch.NumBlocks > FastWalshHadamardMaxFusedBlocks)
            return false;
        var push = new[] { Bits(launch.NumBlocks), Bits(blockSize), FloatBits(launch.Scale) };
        int threads = checked(launch.NumBlocks * FastWalshHadamardStages.FusedMaxLanes);
        if (ReferenceEquals(input, output))
            GlslNaryOp(VulkanBatchExecutionKernels.FastWalshHadamardFusedInPlaceShader, new[] { input }, threads, push);
        else
            GlslNaryOp(VulkanBatchExecutionKernels.FastWalshHadamardFusedShader, new[] { input, output }, threads, push);
        return true;
    }
}
