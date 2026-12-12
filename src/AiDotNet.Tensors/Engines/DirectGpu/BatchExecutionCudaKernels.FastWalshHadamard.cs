// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu;

internal static partial class BatchExecutionCudaKernels
{
    internal const string FastWalshHadamardStage = "bx_fwht_stage";
    internal const string FastWalshHadamardFusedBlock = "bx_fwht_fused_block";

    // One radix-2 stage of the block Fast Walsh-Hadamard transform, in place, over data laid out as
    // [outer, axisLen, inner]. Each thread owns one butterfly pair (a, a + h) inside one block of blockSize along the
    // axis. The caller passes scale 1 for every stage but the last and 1/sqrt(blockSize) for the last, so each element
    // is summed then scaled exactly as CpuEngine's loop does it.
    /// <summary>
    /// The precise FWHT kernels compiled without --use_fast_math: fast math flushes subnormal inputs and products to
    /// zero, where the CPU (and the bit-exact parity of every other backend) keeps them. HIP already compiles the whole
    /// batch module precisely.
    /// </summary>
    internal const string FastWalshHadamardPreciseSource =
        "__device__ __forceinline__ int bx_gid() { return blockIdx.x * blockDim.x + threadIdx.x; }\n"
        + FastWalshHadamardSource
        + FastWalshHadamardFusedBlockSource;

    internal const string FastWalshHadamardFusedBlockSource = @"
extern ""C"" __global__ __launch_bounds__(256) void bx_fwht_fused_block(
    const float* input, float* output, int numBlocks, int blockSize, float scale) {
    int blk = blockIdx.x;
    if (blk >= numBlocks) return;
    int tid = threadIdx.x;
    int halfBlock = blockSize >> 1;
    if (tid >= halfBlock) return;

    __shared__ float sdata[512];
    size_t baseIdx = (size_t)blk * (size_t)blockSize;
    sdata[tid] = input[baseIdx + tid];
    sdata[tid + halfBlock] = input[baseIdx + tid + halfBlock];
    __syncthreads();

    for (int h = 1; h < halfBlock; h <<= 1) {
        int mask = h - 1;
        int a = ((tid & ~mask) << 1) | (tid & mask);
        int b = a + h;
        float u = sdata[a];
        float v = sdata[b];
        sdata[a] = u + v;
        sdata[b] = u - v;
        __syncthreads();
    }

    float u = sdata[tid];
    float v = sdata[tid + halfBlock];
    output[baseIdx + tid] = (u + v) * scale;
    output[baseIdx + tid + halfBlock] = (u - v) * scale;
}
";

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
