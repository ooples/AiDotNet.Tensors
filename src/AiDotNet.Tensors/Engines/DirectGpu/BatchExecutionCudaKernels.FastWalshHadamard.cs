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

    // The whole block transform in one launch: one workgroup owns one contiguous block of blockSize (inner == 1) and
    // runs every radix-2 stage in shared memory, so the data crosses global memory once instead of once per stage.
    // Each lane strides over the block's pairs by the workgroup width, so the kernel is correct for any width the
    // backend launches (CUDA launches blockSize / 2 lanes, the portable backends a fixed or device-limited width) and
    // every lane reaches every barrier. Input and output may alias: every read lands before the first barrier and every
    // write after the last. The sums and the scale are the stage kernel's (scale 1 until the last stage), so the result
    // is bit-identical to the staged schedule and the CPU loop.
    internal const string FastWalshHadamardFusedBlockSource = @"
extern ""C"" __global__ __launch_bounds__(256) void bx_fwht_fused_block(
    const float* input, float* output, int numBlocks, int blockSize, float scale) {
    int blk = (int)blockIdx.x; int lane = (int)threadIdx.x; int width = (int)blockDim.x;
    if (blk >= numBlocks) return;
    __shared__ float fwhtTile[512];
    int halfBlock = blockSize / 2;
    int baseIdx = blk * blockSize;
    for (int j = lane; j < blockSize; j += width) fwhtTile[j] = input[baseIdx + j];
    __syncthreads();
    for (int h = 1; h < halfBlock; h *= 2) {
        for (int q = lane; q < halfBlock; q += width) {
            int a = (q / h) * 2 * h + (q % h); int b = a + h;
            float u = fwhtTile[a]; float v = fwhtTile[b];
            float sum = u + v; float diff = u - v;
            fwhtTile[a] = sum; fwhtTile[b] = diff;
        }
        __syncthreads();
    }
    for (int q = lane; q < halfBlock; q += width) {
        float u = fwhtTile[q]; float v = fwhtTile[q + halfBlock];
        float sum = u + v; float diff = u - v;
        output[baseIdx + q] = sum * scale; output[baseIdx + q + halfBlock] = diff * scale;
    }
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
