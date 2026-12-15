// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu;

internal static partial class BatchExecutionCudaKernels
{
    internal const string LookupTableGemv = "bx_lut_gemv";
    internal const string LookupTableGemvWarp = "bx_lut_gemv_warp";

    /// <summary>
    /// The portable kernel alone, for the CUDA module that compiles it without --use_fast_math (the fallback for a
    /// codebook too large for the warp kernel's shared cache): fast math flushes subnormal inputs and products to zero,
    /// where the CPU reference keeps them.
    /// </summary>
    internal const string LookupTableGemvPreciseSource =
        "__device__ __forceinline__ int bx_gid() { return blockIdx.x * blockDim.x + threadIdx.x; }\n" + LookupTableGemvSource;

    // Portable lookup-table GEMV (one thread per output row, reading byte indices through 32-bit int words so it
    // translates cleanly to HIP, OpenCL, Metal, GLSL, and WGSL).
    internal const string LookupTableGemvSource = @"
extern ""C"" __global__ __launch_bounds__(256) void bx_lut_gemv(
    const float* x, const int* packedIndices, const float* codebook, const float* rowScales, float* y,
    int outFeatures, int inFeatures, int numGroups, int codebookSize, int vecDim) {
    int m = bx_gid();
    if (m >= outFeatures) return;
    float acc = 0.0f;
    int rowBase = m * numGroups;
    int fullGroups = inFeatures / vecDim;
    for (int t = 0; t < fullGroups; t++) {
        int j = rowBase + t;
        int idx = (packedIndices[j >> 2] >> ((j & 3) * 8)) & 255;
        if (idx < codebookSize) {
            int cbBase = idx * vecDim;
            int kBase = t * vecDim;
            for (int d = 0; d < vecDim; d++) {
                acc += codebook[cbBase + d] * x[kBase + d];
            }
        }
    }
    if (fullGroups < numGroups) {
        int j = rowBase + fullGroups;
        int idx = (packedIndices[j >> 2] >> ((j & 3) * 8)) & 255;
        if (idx < codebookSize) {
            int cbBase = idx * vecDim;
            int kBase = fullGroups * vecDim;
            for (int d = 0; d < vecDim; d++) {
                int k = kBase + d;
                if (k < inFeatures) {
                    acc += codebook[cbBase + d] * x[k];
                }
            }
        }
    }
    y[m] = acc * rowScales[m];
}
";

    // CUDA-specific high-throughput warp-per-row lookup-table GEMV:
    // 4 warps (128 threads) per block, 1 warp per output row, coalesced 32-lane byte loads across numGroups,
    // shared-memory codebook caching (up to 4096 floats = 16 KB), and warp-shuffle reduction. Each float product is
    // summed in double: lanes combine their partials in shuffle order, not the row's order, so two like-signed float
    // partials could overflow to +inf and -inf where the sequential sum cancels to a finite value. The row total is
    // rounded to float once, before the row scale, as the CPU's float accumulator is.
    internal const string LookupTableGemvCudaSource = @"
extern ""C"" __global__ __launch_bounds__(128) void bx_lut_gemv_warp(
    const float* __restrict__ x,
    const unsigned char* __restrict__ packedIndices,
    const float* __restrict__ codebook,
    const float* __restrict__ rowScales,
    float* __restrict__ y,
    int outFeatures, int inFeatures, int numGroups, int codebookSize, int vecDim) {
    __shared__ float sCodebook[4096];
    int cbElems = codebookSize * vecDim;
    for (int i = threadIdx.x; i < cbElems; i += blockDim.x) {
        sCodebook[i] = codebook[i];
    }
    __syncthreads();

    int warpId = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int m = (blockIdx.x << 2) + warpId;
    if (m >= outFeatures) return;

    const unsigned char* rowPtr = packedIndices + (size_t)m * (size_t)numGroups;
    int fullGroups = inFeatures / vecDim;
    double acc = 0.0;

    if (vecDim == 1) {
        for (int t = lane; t < fullGroups; t += 32) {
            int idx = (int)rowPtr[t];
            if (idx < codebookSize) {
                acc += (double)(sCodebook[idx] * x[t]);
            }
        }
    } else if (vecDim == 3) {
        for (int t = lane; t < fullGroups; t += 32) {
            int idx = (int)rowPtr[t];
            if (idx < codebookSize) {
                int cb = idx * 3;
                int k = t * 3;
                acc += (double)(sCodebook[cb] * x[k]) + (double)(sCodebook[cb + 1] * x[k + 1]) + (double)(sCodebook[cb + 2] * x[k + 2]);
            }
        }
    } else if (vecDim == 4) {
        for (int t = lane; t < fullGroups; t += 32) {
            int idx = (int)rowPtr[t];
            if (idx < codebookSize) {
                int cb = idx << 2;
                int k = t << 2;
                acc += (double)(sCodebook[cb] * x[k])
                     + (double)(sCodebook[cb + 1] * x[k + 1])
                     + (double)(sCodebook[cb + 2] * x[k + 2])
                     + (double)(sCodebook[cb + 3] * x[k + 3]);
            }
        }
    } else {
        for (int t = lane; t < fullGroups; t += 32) {
            int idx = (int)rowPtr[t];
            if (idx < codebookSize) {
                int cb = idx * vecDim;
                int k = t * vecDim;
                for (int d = 0; d < vecDim; d++) {
                    acc += (double)(sCodebook[cb + d] * x[k + d]);
                }
            }
        }
    }

    if (fullGroups < numGroups && lane == 0) {
        int idx = (int)rowPtr[fullGroups];
        if (idx < codebookSize) {
            int cb = idx * vecDim;
            int kBase = fullGroups * vecDim;
            for (int d = 0; d < vecDim; d++) {
                int k = kBase + d;
                if (k < inFeatures) {
                    acc += (double)(sCodebook[cb + d] * x[k]);
                }
            }
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }

    if (lane == 0) {
        y[m] = (float)acc * rowScales[m];
    }
}
";
}
