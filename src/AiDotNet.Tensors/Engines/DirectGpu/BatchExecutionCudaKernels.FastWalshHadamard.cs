// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu;

internal static partial class BatchExecutionCudaKernels
{
    internal const string FastWalshHadamardStage = "bx_fwht_stage";

    // One radix-2 stage of the block Fast Walsh-Hadamard transform, in place, over data laid out as
    // [outer, axisLen, inner]. Each thread owns one butterfly pair (a, a + h) inside one block of blockSize along the
    // axis. The caller passes scale 1 for every stage but the last and 1/sqrt(blockSize) for the last, so each element
    // is summed then scaled exactly as CpuEngine's loop does it.
    /// <summary>
    /// The stage alone, for the CUDA module that compiles it without --use_fast_math: fast math flushes subnormal inputs
    /// and products to zero, where the CPU (and the bit-exact parity of every other backend) keeps them. HIP already
    /// compiles the whole batch module precisely.
    /// </summary>
    internal const string FastWalshHadamardPreciseSource =
        "__device__ __forceinline__ int bx_gid() { return blockIdx.x * blockDim.x + threadIdx.x; }\n" + FastWalshHadamardSource;

    internal const string FastWalshHadamardSource = @"
extern ""C"" __global__ __launch_bounds__(256) void bx_fwht_stage(float* data, int outer, int axisLen, int inner,
    int blockSize, int h, float scale) {
    int t = bx_gid(); int halfAxis = axisLen / 2; if (t >= outer * halfAxis * inner) return;
    int s = t % inner; int rest = t / inner; int p = rest % halfAxis; int o = rest / halfAxis;
    int halfBlock = blockSize / 2; int blk = p / halfBlock; int q = p % halfBlock;
    int a = blk * blockSize + (q / h) * 2 * h + (q % h);
    int ia = (o * axisLen + a) * inner + s; int ib = ia + h * inner;
    float u = data[ia]; float v = data[ib];
    float sum = u + v; float diff = u - v;
    data[ia] = sum * scale; data[ib] = diff * scale;
}
";
}
