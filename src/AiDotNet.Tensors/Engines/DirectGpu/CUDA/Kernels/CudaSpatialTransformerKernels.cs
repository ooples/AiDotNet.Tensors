// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CUDA kernels for spatial transformer operations including TopK selection.

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels
{
    /// <summary>
    /// CUDA kernels for spatial transformer and selection operations.
    /// </summary>
    internal static class CudaSpatialTransformerKernels
    {
        public static string GetSource()
        {
            return @"
#include <math.h>

// ===========================================================================
// TOP-K SELECTION KERNEL
// ===========================================================================

// TopK selection: one block per row, k rounds of a block-wide arg-best. Round r keeps, per thread, the best element
// strictly after the (r-1)-th selection in the output order, then reduces those across the block; the order is
// value descending, NaN above every number, ties to the lower index (the host engine's TopK order). Exact for any
// k <= reduceSize and any input (all negative, ties, +-inf, NaN); output is best-first whether or not sorted is set.
// The block size must be a power of two no larger than 256.
__device__ __forceinline__ int topk_before(float a, int ia, float b, int ib)
{
    int na = a != a, nb = b != b;
    if (na != nb) return na;
    if (!na && a != b) return a > b;
    return ia < ib;
}

__device__ void topk_rows_select(
    const float* input, float* values, int* indices, int outerSize, int reduceSize, int k)
{
    __shared__ float bestValue[256];
    __shared__ int bestIndex[256];
    int row = blockIdx.x;
    if (row >= outerSize) return;
    const float* rowData = input + (long long)row * reduceSize;
    float* outValues = values + (long long)row * k;
    int* outIndices = indices + (long long)row * k;
    float lastValue = 0.0f;
    int lastIndex = -1;   // -1 before the first selection
    for (int r = 0; r < k; r++) {
        float v = 0.0f;
        int vi = -1;
        for (int i = threadIdx.x; i < reduceSize; i += blockDim.x) {
            float x = rowData[i];
            if (lastIndex >= 0 && !topk_before(lastValue, lastIndex, x, i)) continue;
            if (vi < 0 || topk_before(x, i, v, vi)) { v = x; vi = i; }
        }
        bestValue[threadIdx.x] = v;
        bestIndex[threadIdx.x] = vi;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                int oi = bestIndex[threadIdx.x + s];
                float ov = bestValue[threadIdx.x + s];
                int ci = bestIndex[threadIdx.x];
                if (oi >= 0 && (ci < 0 || topk_before(ov, oi, bestValue[threadIdx.x], ci))) {
                    bestValue[threadIdx.x] = ov;
                    bestIndex[threadIdx.x] = oi;
                }
            }
            __syncthreads();
        }
        lastValue = bestValue[0];
        lastIndex = bestIndex[0];
        if (threadIdx.x == 0) { outValues[r] = lastValue; outIndices[r] = lastIndex; }
        __syncthreads();
    }
}

__device__ __forceinline__ unsigned int topk_float_key(float x)
{
    if (x != x) return 0xFFFFFFFFu;
    if (x == 0.0f) return 0x80000000u;
    unsigned int bits = __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// 8-bit radix select for TopK when 8 < k <= 256 and reduceSize >= 256.
// 4 histogram passes find the exact k-th largest key in O(4 * reduceSize), followed by a single
// collect pass and shared-memory sort of the k winners. Preserves exact topk_before order
// (value descending, NaN above every number, ties to lower index).
__device__ void topk_rows_radix(
    const float* input, float* values, int* indices, int outerSize, int reduceSize, int k)
{
    __shared__ unsigned int sHist[256];
    __shared__ float sVal[256];
    __shared__ int sIdx[256];
    __shared__ unsigned int sPrefix;
    __shared__ int sRemaining;
    __shared__ int sCount;

    int row = blockIdx.x;
    if (row >= outerSize) return;
    int tid = threadIdx.x;
    const float* rowData = input + (long long)row * reduceSize;
    float* outValues = values + (long long)row * k;
    int* outIndices = indices + (long long)row * k;

    if (tid == 0) {
        sPrefix = 0u;
        sRemaining = k;
        sCount = 0;
    }
    __syncthreads();

    const int TopkRadixBlockSize = 256;
    const int TopkRadixMaxK = 256;
    const int TopkRadixBins = 256;

    unsigned int prefixMask = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        sHist[tid] = 0u;
        __syncthreads();

        unsigned int prefix = sPrefix;
        for (int i = tid; i < reduceSize; i += TopkRadixBlockSize) {
            unsigned int key = topk_float_key(rowData[i]);
            if ((key & prefixMask) == prefix) {
                atomicAdd(&sHist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = sRemaining;
            int chosen = 0;
            for (int b = TopkRadixBins - 1; b >= 0; b--) {
                int c = (int)sHist[b];
                if (rem <= c) {
                    chosen = b;
                    break;
                }
                rem -= c;
            }
            sPrefix = prefix | ((unsigned int)chosen << shift);
            sRemaining = rem;
        }
        prefixMask |= (0xFFu << shift);
        __syncthreads();
    }

    unsigned int thresh = sPrefix;
    int tieBudget = sRemaining;

    // Collect all elements strictly greater than thresh
    for (int i = tid; i < reduceSize; i += TopkRadixBlockSize) {
        float x = rowData[i];
        if (topk_float_key(x) > thresh) {
            int pos = atomicAdd(&sCount, 1);
            if (pos < TopkRadixMaxK) {
                sVal[pos] = x;
                sIdx[pos] = i;
            }
        }
    }
    __syncthreads();

    // Collect the first `tieBudget` elements with key == thresh (lowest indices first)
    if (tieBudget > 0) {
        for (int base = 0; base < reduceSize && sCount < k; base += TopkRadixBlockSize) {
            int i = base + tid;
            int isTie = (i < reduceSize && topk_float_key(rowData[i]) == thresh) ? 1 : 0;
            sHist[tid] = (unsigned int)isTie;
            __syncthreads();
            if (tid == 0) {
                int cnt = sCount;
                for (int j = 0; j < 256 && cnt < k; j++) {
                    if (sHist[j]) {
                        int idx = base + j;
                        sVal[cnt] = rowData[idx];
                        sIdx[cnt] = idx;
                        cnt++;
                    }
                }
                sCount = cnt;
            }
            __syncthreads();
        }
    }

    // Odd-even transposition sort in shared memory (k <= 256, 128 parallel steps)
    for (int phase = 0; phase < k; phase++) {
        int pair = (tid << 1) + (phase & 1);
        if (pair + 1 < k) {
            float va = sVal[pair], vb = sVal[pair + 1];
            int ia = sIdx[pair], ib = sIdx[pair + 1];
            if (topk_before(vb, ib, va, ia)) {
                sVal[pair] = vb; sIdx[pair] = ib;
                sVal[pair + 1] = va; sIdx[pair + 1] = ia;
            }
        }
        __syncthreads();
    }

    if (tid < k) {
        outValues[tid] = sVal[tid];
        outIndices[tid] = sIdx[tid];
    }
}

extern ""C"" __global__ __launch_bounds__(256) void topk(
    const float* input, float* values, int* indices,
    int outerSize, int reduceSize, int k, int sorted)
{
    if (k > 8 && k <= 256 && reduceSize >= 256) {
        topk_rows_radix(input, values, indices, outerSize, reduceSize, k);
        return;
    }
    topk_rows_select(input, values, indices, outerSize, reduceSize, k);
}

extern ""C"" __global__ __launch_bounds__(256) void topk_small(
    const float* input, float* values, int* indices,
    int outerSize, int reduceSize, int k)
{
    topk_rows_select(input, values, indices, outerSize, reduceSize, k);
}

// ===========================================================================
// FAST RADIX-SELECT TOP-K KERNEL (512 threads/block, k <= 1024)
// ===========================================================================

__device__ __forceinline__ unsigned int topk_float_to_uint(float x)
{
    if (x != x) return 0xFFFFFFFFu; // NaN sorts above +inf, matching topk_before
    if (x == 0.0f) return 0x80000000u; // -0.0f and +0.0f tie by index
    unsigned int u = __float_as_uint(x);
    return (u & 0x80000000u) ? (~u) : (u ^ 0x80000000u);
}

__device__ __forceinline__ bool topk_pair_before(unsigned int ka, int ia, unsigned int kb, int ib)
{
    return (ka > kb) || (ka == kb && ia < ib);
}

// In-place descending bitonic sort on shared memory arrays of length nPow2 (power of 2, <= 2048).
// Unused padding slots must have key = 0, idx = 0x7FFFFFFF so they sort to the end.
__device__ void topk_bitonic_sort_desc(unsigned int* keys, int* idxs, int nPow2)
{
    int tid = threadIdx.x;
    for (int size = 2; size <= nPow2; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < (nPow2 >> 1); i += blockDim.x) {
                int pos = (i / stride) * (stride << 1) + (i % stride);
                int partner = pos + stride;
                bool ascending = ((pos & size) != 0);
                unsigned int ka = keys[pos];
                int ia = idxs[pos];
                unsigned int kb = keys[partner];
                int ib = idxs[partner];
                bool aBeforeB = topk_pair_before(ka, ia, kb, ib);
                if (ascending ? aBeforeB : !aBeforeB) {
                    keys[pos] = kb;
                    idxs[pos] = ib;
                    keys[partner] = ka;
                    idxs[partner] = ia;
                }
            }
            __syncthreads();
        }
    }
}

extern ""C"" __global__ __launch_bounds__(512) void topk_radix(
    const float* __restrict__ input,
    float* __restrict__ values,
    int* __restrict__ indices,
    int outerSize,
    int reduceSize,
    int k,
    int sorted)
{
    int row = blockIdx.x;
    if (row >= outerSize) return;

    const float* rowData = input + (long long)row * reduceSize;
    float* outValues = values + (long long)row * k;
    int* outIndices = indices + (long long)row * k;

    __shared__ unsigned int hist[2048];
    __shared__ unsigned int warpSums[16];
    __shared__ unsigned int outKeys[1024];
    __shared__ int outIdx[1024];
    __shared__ unsigned int candKeys[2048];
    __shared__ int candIdx[2048];
    __shared__ unsigned int sB1;
    __shared__ unsigned int sGtCount;
    __shared__ unsigned int sEqCount;
    __shared__ unsigned int sOutCount;
    __shared__ unsigned int sCandCount;
    __shared__ unsigned int sThreshKey;

    int tid = threadIdx.x;

    // Pass 1: 11-bit histogram over top bits [31..21]
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        hist[tid + i * 512] = 0u;
    }
    __syncthreads();

    for (int i = tid; i < reduceSize; i += 512) {
        unsigned int key = topk_float_to_uint(__ldg(rowData + i));
        atomicAdd(&hist[key >> 21], 1u);
    }
    __syncthreads();

    // Parallel reduction of 2048 histogram buckets into 16 warp sums (128 buckets/warp)
    int warpId = tid >> 5;
    int laneId = tid & 31;
    unsigned int wSum = 0u;
    int wBase = warpId * 128;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wSum += hist[wBase + laneId + j * 32];
    }
    for (int off = 16; off > 0; off >>= 1) {
        wSum += __shfl_down_sync(0xFFFFFFFFu, wSum, off);
    }
    if (laneId == 0) warpSums[warpId] = wSum;
    __syncthreads();

    if (tid == 0) {
        unsigned int acc = 0u;
        int targetWarp = 0;
        for (int w = 15; w >= 0; --w) {
            if (acc + warpSums[w] >= (unsigned int)k) {
                targetWarp = w;
                break;
            }
            acc += warpSums[w];
        }
        int bStart = targetWarp * 128 + 127;
        int bEnd = targetWarp * 128;
        unsigned int bFound = (unsigned int)bEnd;
        for (int b = bStart; b >= bEnd; --b) {
            unsigned int c = hist[b];
            if (acc + c >= (unsigned int)k) {
                bFound = (unsigned int)b;
                sEqCount = c;
                break;
            }
            acc += c;
        }
        sB1 = bFound;
        sGtCount = acc;
        sOutCount = 0u;
        sCandCount = 0u;
    }
    __syncthreads();

    unsigned int b1 = sB1;
    unsigned int gtCount = sGtCount;
    unsigned int eqCount = sEqCount;

    if (eqCount <= 2048u) {
        // Fast path: 1 more global memory read collects all > b1 into outKeys and == b1 into candKeys
        for (int i = tid; i < reduceSize; i += 512) {
            unsigned int key = topk_float_to_uint(__ldg(rowData + i));
            unsigned int bucket = key >> 21;
            if (bucket > b1) {
                unsigned int pos = atomicAdd(&sOutCount, 1u);
                outKeys[pos] = key;
                outIdx[pos] = i;
            } else if (bucket == b1) {
                unsigned int pos = atomicAdd(&sCandCount, 1u);
                candKeys[pos] = key;
                candIdx[pos] = i;
            }
        }
        __syncthreads();

        int rem = k - (int)gtCount;
        if (rem > 0) {
            int nPow2 = 1;
            while (nPow2 < (int)eqCount) nPow2 <<= 1;
            for (int i = (int)eqCount + tid; i < nPow2; i += 512) {
                candKeys[i] = 0u;
                candIdx[i] = 0x7FFFFFFF;
            }
            __syncthreads();

            topk_bitonic_sort_desc(candKeys, candIdx, nPow2);

            for (int i = tid; i < rem; i += 512) {
                outKeys[gtCount + i] = candKeys[i];
                outIdx[gtCount + i] = candIdx[i];
            }
            __syncthreads();
        }
    } else {
        // Fallback path when > 2048 elements share the same top 11 bits:
        // Pass 2: bits [20..10] (11 bits)
        #pragma unroll
        for (int i = 0; i < 4; ++i) hist[tid + i * 512] = 0u;
        __syncthreads();

        for (int i = tid; i < reduceSize; i += 512) {
            unsigned int key = topk_float_to_uint(__ldg(rowData + i));
            if ((key >> 21) == b1) {
                atomicAdd(&hist[(key >> 10) & 0x7FFu], 1u);
            }
        }
        __syncthreads();

        unsigned int wSum2 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) wSum2 += hist[wBase + laneId + j * 32];
        for (int off = 16; off > 0; off >>= 1) wSum2 += __shfl_down_sync(0xFFFFFFFFu, wSum2, off);
        if (laneId == 0) warpSums[warpId] = wSum2;
        __syncthreads();

        if (tid == 0) {
            unsigned int acc = gtCount;
            int targetWarp = 0;
            for (int w = 15; w >= 0; --w) {
                if (acc + warpSums[w] >= (unsigned int)k) { targetWarp = w; break; }
                acc += warpSums[w];
            }
            int bStart = targetWarp * 128 + 127;
            int bEnd = targetWarp * 128;
            unsigned int b2Found = (unsigned int)bEnd;
            for (int b = bStart; b >= bEnd; --b) {
                unsigned int c = hist[b];
                if (acc + c >= (unsigned int)k) { b2Found = (unsigned int)b; break; }
                acc += c;
            }
            sThreshKey = (b1 << 21) | (b2Found << 10);
            sGtCount = acc;
        }
        __syncthreads();

        unsigned int prefix22 = sThreshKey;
        gtCount = sGtCount;

        // Pass 3: bits [9..0] (10 bits, 1024 buckets)
        if (tid < 512) {
            hist[tid] = 0u;
            hist[tid + 512] = 0u;
        }
        __syncthreads();

        for (int i = tid; i < reduceSize; i += 512) {
            unsigned int key = topk_float_to_uint(__ldg(rowData + i));
            if ((key & 0xFFFFFC00u) == prefix22) {
                atomicAdd(&hist[key & 0x3FFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            unsigned int acc = gtCount;
            unsigned int b3Found = 0u;
            for (int b = 1023; b >= 0; --b) {
                unsigned int c = hist[b];
                if (acc + c >= (unsigned int)k) { b3Found = (unsigned int)b; break; }
                acc += c;
            }
            sThreshKey = prefix22 | b3Found;
            sGtCount = acc;
            sOutCount = 0u;
        }
        __syncthreads();

        unsigned int threshKey = sThreshKey;
        gtCount = sGtCount;
        int rem = k - (int)gtCount;

        // Collect strictly greater elements
        for (int i = tid; i < reduceSize; i += 512) {
            unsigned int key = topk_float_to_uint(__ldg(rowData + i));
            if (key > threshKey) {
                unsigned int pos = atomicAdd(&sOutCount, 1u);
                outKeys[pos] = key;
                outIdx[pos] = i;
            }
        }
        __syncthreads();

        // Collect the first `rem` elements with key == threshKey in ascending index order
        if (rem > 0) {
            __shared__ unsigned int sRemFound;
            if (tid == 0) sRemFound = 0u;
            __syncthreads();
            for (int base = 0; base < reduceSize && sRemFound < (unsigned int)rem; base += 512) {
                int i = base + tid;
                int match = (i < reduceSize && topk_float_to_uint(__ldg(rowData + i)) == threshKey) ? 1 : 0;
                // Warp ballot prefix sum to preserve exact ascending index order
                unsigned int mask = __ballot_sync(0xFFFFFFFFu, match);
                int wCount = __popc(mask);
                if (laneId == 0) warpSums[warpId] = (unsigned int)wCount;
                __syncthreads();
                if (tid == 0) {
                    unsigned int off = sRemFound;
                    for (int w = 0; w < 16; ++w) {
                        unsigned int c = warpSums[w];
                        warpSums[w] = off;
                        off += c;
                    }
                    sRemFound = off;
                }
                __syncthreads();
                if (match) {
                    unsigned int laneOff = (unsigned int)__popc(mask & ((1u << laneId) - 1u));
                    unsigned int eqPos = warpSums[warpId] + laneOff;
                    if (eqPos < (unsigned int)rem) {
                        outKeys[gtCount + eqPos] = threshKey;
                        outIdx[gtCount + eqPos] = i;
                    }
                }
                __syncthreads();
            }
        }
    }

    // Sort final k elements descending (ties to lower index)
    if (sorted && k > 1) {
        int kPow2 = 1;
        while (kPow2 < k) kPow2 <<= 1;
        for (int i = k + tid; i < kPow2; i += 512) {
            outKeys[i] = 0u;
            outIdx[i] = 0x7FFFFFFF;
        }
        __syncthreads();
        topk_bitonic_sort_desc(outKeys, outIdx, kPow2);
    }

    for (int i = tid; i < k; i += 512) {
        int idx = outIdx[i];
        outValues[i] = rowData[idx];
        outIndices[i] = idx;
    }
}

// ===========================================================================
// AFFINE GRID GENERATION KERNEL
// ===========================================================================

// Generate affine sampling grid
// theta: [batch, 2, 3] affine transformation matrices
// grid: [batch, outH, outW, 2] output sampling coordinates
__device__ __forceinline__ void affine_grid_at(
    const float* theta, float* grid,
    int batch, int outHeight, int outWidth, int gridStrideZ)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int b = gridStrideZ;

    if (x >= outWidth || y >= outHeight || b >= batch) return;

    // Normalized coordinates in [-1, 1]
    float nx = 2.0f * x / (outWidth - 1) - 1.0f;
    float ny = 2.0f * y / (outHeight - 1) - 1.0f;

    // Handle edge case for dimension 1
    if (outWidth == 1) nx = 0.0f;
    if (outHeight == 1) ny = 0.0f;

    // Affine transformation: [x', y'] = theta * [x, y, 1]^T
    const float* t = theta + b * 6;
    float outX = t[0] * nx + t[1] * ny + t[2];
    float outY = t[3] * nx + t[4] * ny + t[5];

    // Output grid location
    int gridIdx = ((b * outHeight + y) * outWidth + x) * 2;
    grid[gridIdx] = outX;
    grid[gridIdx + 1] = outY;
}
extern ""C"" __global__ __launch_bounds__(256) void affine_grid(
    const float* theta, float* grid,
    int batch, int outHeight, int outWidth)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch; gridStrideZ += gridDim.z)
        affine_grid_at(theta, grid, batch, outHeight, outWidth, gridStrideZ);
}

// ===========================================================================
// GRID SAMPLE KERNEL (BILINEAR INTERPOLATION)
// ===========================================================================

// Sample from input using grid with bilinear interpolation
// input: [batch, channels, inH, inW] NCHW format
// grid: [batch, outH, outW, 2] sampling coordinates in [-1, 1]
// output: [batch, channels, outH, outW]
// #1134: a NaN, infinite or out-of-int-range grid point samples nothing and has no gradient (the CPU rule).
__device__ __forceinline__ bool gs_point_usable(float ix, float iy)
{
    const float lim = 2147483520.0f;
    return ix > -lim && ix < lim && iy > -lim && iy < lim;
}

__device__ __forceinline__ void grid_sample_at(
    const float* input, const float* grid, float* output,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int paddingMode, int alignCorners, int gridStrideZ)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int bc = gridStrideZ;
    int b = bc / channels;
    int c = bc % channels;

    if (x >= outWidth || y >= outHeight || b >= batch) return;

    // Get sampling location from grid
    int gridIdx = ((b * outHeight + y) * outWidth + x) * 2;
    float gx = grid[gridIdx];
    float gy = grid[gridIdx + 1];

    // Convert from [-1, 1] to pixel coordinates
    float ix, iy;
    if (alignCorners) {
        ix = (gx + 1.0f) * 0.5f * (inWidth - 1);
        iy = (gy + 1.0f) * 0.5f * (inHeight - 1);
    } else {
        ix = ((gx + 1.0f) * inWidth - 1.0f) * 0.5f;
        iy = ((gy + 1.0f) * inHeight - 1.0f) * 0.5f;
    }

    if (!gs_point_usable(ix, iy)) {
        output[((b * channels + c) * outHeight + y) * outWidth + x] = 0.0f;
        return;
    }

    // Get the four nearest pixel coordinates
    int ix0 = (int)floorf(ix);
    int iy0 = (int)floorf(iy);
    int ix1 = ix0 + 1;
    int iy1 = iy0 + 1;

    // Interpolation weights
    float wx1 = ix - ix0;
    float wy1 = iy - iy0;
    float wx0 = 1.0f - wx1;
    float wy0 = 1.0f - wy1;

    // Helper function to get pixel value with padding
    #define GET_PIXEL(px, py) \
        ((px >= 0 && px < inWidth && py >= 0 && py < inHeight) ? \
            input[((b * channels + c) * inHeight + py) * inWidth + px] : \
            (paddingMode == 1 ? input[((b * channels + c) * inHeight + \
                max(0, min(py, inHeight - 1))) * inWidth + max(0, min(px, inWidth - 1))] : 0.0f))

    // Bilinear interpolation
    float v00 = GET_PIXEL(ix0, iy0);
    float v01 = GET_PIXEL(ix1, iy0);
    float v10 = GET_PIXEL(ix0, iy1);
    float v11 = GET_PIXEL(ix1, iy1);

    float result = wy0 * (wx0 * v00 + wx1 * v01) + wy1 * (wx0 * v10 + wx1 * v11);

    #undef GET_PIXEL

    // Write output
    int outIdx = ((b * channels + c) * outHeight + y) * outWidth + x;
    output[outIdx] = result;
}
extern ""C"" __global__ __launch_bounds__(256) void grid_sample(
    const float* input, const float* grid, float* output,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int paddingMode, int alignCorners)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        grid_sample_at(input, grid, output, batch, channels, inHeight, inWidth, outHeight, outWidth, paddingMode, alignCorners, gridStrideZ);
}

// ===========================================================================
// GRID SAMPLE BACKWARD KERNEL
// ===========================================================================

__device__ __forceinline__ void grid_sample_backward_at(
    const float* gradOutput, const float* input, const float* grid,
    float* gradInput, float* gradGrid,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int paddingMode, int alignCorners, int gridStrideZ)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int b = gridStrideZ;

    if (x >= outWidth || y >= outHeight || b >= batch) return;

    // Get sampling location from grid
    int gridIdx = ((b * outHeight + y) * outWidth + x) * 2;
    float gx = grid[gridIdx];
    float gy = grid[gridIdx + 1];

    // Convert from [-1, 1] to pixel coordinates
    float ix, iy;
    float gradMultX, gradMultY;
    if (alignCorners) {
        ix = (gx + 1.0f) * 0.5f * (inWidth - 1);
        iy = (gy + 1.0f) * 0.5f * (inHeight - 1);
        gradMultX = 0.5f * (inWidth - 1);
        gradMultY = 0.5f * (inHeight - 1);
    } else {
        ix = ((gx + 1.0f) * inWidth - 1.0f) * 0.5f;
        iy = ((gy + 1.0f) * inHeight - 1.0f) * 0.5f;
        gradMultX = 0.5f * inWidth;
        gradMultY = 0.5f * inHeight;
    }
    if (!gs_point_usable(ix, iy)) {
        gradGrid[gridIdx] = 0.0f;
        gradGrid[gridIdx + 1] = 0.0f;
        return;
    }

    int ix0 = (int)floorf(ix);
    int iy0 = (int)floorf(iy);
    int ix1 = ix0 + 1;
    int iy1 = iy0 + 1;

    float wx1 = ix - ix0;
    float wy1 = iy - iy0;
    float wx0 = 1.0f - wx1;
    float wy0 = 1.0f - wy1;

    float gradGridX = 0.0f;
    float gradGridY = 0.0f;

    // Accumulate gradients for each channel
    for (int c = 0; c < channels; c++) {
        int outIdx = ((b * channels + c) * outHeight + y) * outWidth + x;
        float go = gradOutput[outIdx];

        // Get input values
        #define GET_PIXEL(px, py) \
            ((px >= 0 && px < inWidth && py >= 0 && py < inHeight) ? \
                input[((b * channels + c) * inHeight + py) * inWidth + px] : 0.0f)

        float v00 = GET_PIXEL(ix0, iy0);
        float v01 = GET_PIXEL(ix1, iy0);
        float v10 = GET_PIXEL(ix0, iy1);
        float v11 = GET_PIXEL(ix1, iy1);

        #undef GET_PIXEL

        // Gradient with respect to grid
        // d(result)/d(ix) = wy0 * (v01 - v00) + wy1 * (v11 - v10)
        // d(result)/d(iy) = wx0 * (v10 - v00) + wx1 * (v11 - v01)
        gradGridX += go * (wy0 * (v01 - v00) + wy1 * (v11 - v10)) * gradMultX;
        gradGridY += go * (wx0 * (v10 - v00) + wx1 * (v11 - v01)) * gradMultY;

        // Gradient with respect to input (scatter add)
        // NON-DETERMINISTIC (issue #382); deterministic split below as
        // grid_sample_backward_grad_grid_deterministic + grid_sample_backward_grad_input_deterministic.
        if (ix0 >= 0 && ix0 < inWidth && iy0 >= 0 && iy0 < inHeight)
            atomicAdd(&gradInput[((b * channels + c) * inHeight + iy0) * inWidth + ix0], go * wy0 * wx0);
        if (ix1 >= 0 && ix1 < inWidth && iy0 >= 0 && iy0 < inHeight)
            atomicAdd(&gradInput[((b * channels + c) * inHeight + iy0) * inWidth + ix1], go * wy0 * wx1);
        if (ix0 >= 0 && ix0 < inWidth && iy1 >= 0 && iy1 < inHeight)
            atomicAdd(&gradInput[((b * channels + c) * inHeight + iy1) * inWidth + ix0], go * wy1 * wx0);
        if (ix1 >= 0 && ix1 < inWidth && iy1 >= 0 && iy1 < inHeight)
            atomicAdd(&gradInput[((b * channels + c) * inHeight + iy1) * inWidth + ix1], go * wy1 * wx1);
    }

    // Write grid gradient
    gradGrid[gridIdx] = gradGridX;
    gradGrid[gridIdx + 1] = gradGridY;
}
extern ""C"" __global__ __launch_bounds__(256) void grid_sample_backward(
    const float* gradOutput, const float* input, const float* grid,
    float* gradInput, float* gradGrid,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int paddingMode, int alignCorners)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch; gridStrideZ += gridDim.z)
        grid_sample_backward_at(gradOutput, input, grid, gradInput, gradGrid, batch, channels, inHeight, inWidth, outHeight, outWidth, paddingMode, alignCorners, gridStrideZ);
}

// grid_sample_backward — bit-deterministic split (issue #382).
//   grad_grid: per (b, y, x) output position writes gradGrid only (no atomics)
//   grad_input: per (b, c, h_in, w_in) input cell scans every (y, x) output position
//               and accumulates the bilinear weight times gradOutput from any of the
//               four corner positions that map to this input cell.
__device__ __forceinline__ void grid_sample_backward_grad_grid_deterministic_at(
    const float* gradOutput, const float* input, const float* grid,
    float* gradGrid,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int paddingMode, int alignCorners, int gridStrideZ)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int b = gridStrideZ;
    if (x >= outWidth || y >= outHeight || b >= batch) return;

    int gridIdx = ((b * outHeight + y) * outWidth + x) * 2;
    float gx = grid[gridIdx];
    float gy = grid[gridIdx + 1];

    float ix, iy, gradMultX, gradMultY;
    if (alignCorners) {
        ix = (gx + 1.0f) * 0.5f * (inWidth - 1);
        iy = (gy + 1.0f) * 0.5f * (inHeight - 1);
        gradMultX = 0.5f * (inWidth - 1);
        gradMultY = 0.5f * (inHeight - 1);
    } else {
        ix = ((gx + 1.0f) * inWidth - 1.0f) * 0.5f;
        iy = ((gy + 1.0f) * inHeight - 1.0f) * 0.5f;
        gradMultX = 0.5f * inWidth;
        gradMultY = 0.5f * inHeight;
    }
    if (!gs_point_usable(ix, iy)) {
        gradGrid[gridIdx] = 0.0f;
        gradGrid[gridIdx + 1] = 0.0f;
        return;
    }
    int ix0 = (int)floorf(ix);
    int iy0 = (int)floorf(iy);
    int ix1 = ix0 + 1;
    int iy1 = iy0 + 1;
    float wx1 = ix - ix0;
    float wy1 = iy - iy0;
    float wx0 = 1.0f - wx1;
    float wy0 = 1.0f - wy1;

    float gradGridX = 0.0f;
    float gradGridY = 0.0f;

    for (int c = 0; c < channels; c++) {
        int outIdx = ((b * channels + c) * outHeight + y) * outWidth + x;
        float go = gradOutput[outIdx];

        #define GET_PIXEL_DET(px, py) \
            ((px >= 0 && px < inWidth && py >= 0 && py < inHeight) ? \
                input[((b * channels + c) * inHeight + py) * inWidth + px] : \
                (paddingMode == 1 ? input[((b * channels + c) * inHeight + \
                    max(0, min(py, inHeight - 1))) * inWidth + max(0, min(px, inWidth - 1))] : 0.0f))

        float v00 = GET_PIXEL_DET(ix0, iy0);
        float v01 = GET_PIXEL_DET(ix1, iy0);
        float v10 = GET_PIXEL_DET(ix0, iy1);
        float v11 = GET_PIXEL_DET(ix1, iy1);
        #undef GET_PIXEL_DET

        gradGridX += go * (wy0 * (v01 - v00) + wy1 * (v11 - v10)) * gradMultX;
        gradGridY += go * (wx0 * (v10 - v00) + wx1 * (v11 - v01)) * gradMultY;
    }

    gradGrid[gridIdx] = gradGridX;
    gradGrid[gridIdx + 1] = gradGridY;
}
extern ""C"" __global__ __launch_bounds__(256) void grid_sample_backward_grad_grid_deterministic(
    const float* gradOutput, const float* input, const float* grid,
    float* gradGrid,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int paddingMode, int alignCorners)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch; gridStrideZ += gridDim.z)
        grid_sample_backward_grad_grid_deterministic_at(gradOutput, input, grid, gradGrid, batch, channels, inHeight, inWidth, outHeight, outWidth, paddingMode, alignCorners, gridStrideZ);
}

__device__ __forceinline__ void grid_sample_backward_grad_input_deterministic_at(
    const float* gradOutput, const float* grid,
    float* gradInput,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int paddingMode, int alignCorners, int gridStrideZ)
{
    int w_in = blockIdx.x * blockDim.x + threadIdx.x;
    int h_in = blockIdx.y * blockDim.y + threadIdx.y;
    int bc = gridStrideZ;
    if (w_in >= inWidth || h_in >= inHeight || bc >= batch * channels) return;

    int b = bc / channels;
    int c = bc % channels;

    float sum = 0.0f;
    // Scan every output position; check if its 4 bilinear corners include (w_in, h_in).
    for (int y = 0; y < outHeight; y++) {
        for (int x = 0; x < outWidth; x++) {
            int gridIdx = ((b * outHeight + y) * outWidth + x) * 2;
            float gx = grid[gridIdx];
            float gy = grid[gridIdx + 1];
            float ix, iy;
            if (alignCorners) {
                ix = (gx + 1.0f) * 0.5f * (inWidth - 1);
                iy = (gy + 1.0f) * 0.5f * (inHeight - 1);
            } else {
                ix = ((gx + 1.0f) * inWidth - 1.0f) * 0.5f;
                iy = ((gy + 1.0f) * inHeight - 1.0f) * 0.5f;
            }
            if (!gs_point_usable(ix, iy)) continue;
            int ix0 = (int)floorf(ix);
            int iy0 = (int)floorf(iy);
            int ix1 = ix0 + 1;
            int iy1 = iy0 + 1;
            float wx1 = ix - ix0;
            float wy1 = iy - iy0;
            float wx0 = 1.0f - wx1;
            float wy0 = 1.0f - wy1;

            // Border padding (paddingMode == 1): clamp out-of-range corner
            // coords to the boundary so border samples in the forward pass
            // contribute back to the boundary pixels in the backward pass.
            if (paddingMode == 1) {
                ix0 = max(0, min(ix0, inWidth - 1));
                ix1 = max(0, min(ix1, inWidth - 1));
                iy0 = max(0, min(iy0, inHeight - 1));
                iy1 = max(0, min(iy1, inHeight - 1));
            }

            int outIdx = ((b * channels + c) * outHeight + y) * outWidth + x;
            float go = gradOutput[outIdx];

            // Explicit in-bounds check on every corner: under zero padding
            // (paddingMode == 0) out-of-range corners must not contribute;
            // under border padding the clamps above guarantee the test passes.
            if (ix0 >= 0 && ix0 < inWidth && iy0 >= 0 && iy0 < inHeight && w_in == ix0 && h_in == iy0) sum += go * wy0 * wx0;
            if (ix1 >= 0 && ix1 < inWidth && iy0 >= 0 && iy0 < inHeight && w_in == ix1 && h_in == iy0) sum += go * wy0 * wx1;
            if (ix0 >= 0 && ix0 < inWidth && iy1 >= 0 && iy1 < inHeight && w_in == ix0 && h_in == iy1) sum += go * wy1 * wx0;
            if (ix1 >= 0 && ix1 < inWidth && iy1 >= 0 && iy1 < inHeight && w_in == ix1 && h_in == iy1) sum += go * wy1 * wx1;
        }
    }
    gradInput[((b * channels + c) * inHeight + h_in) * inWidth + w_in] += sum;
}
extern ""C"" __global__ __launch_bounds__(256) void grid_sample_backward_grad_input_deterministic(
    const float* gradOutput, const float* grid,
    float* gradInput,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int paddingMode, int alignCorners)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        grid_sample_backward_grad_input_deterministic_at(gradOutput, grid, gradInput, batch, channels, inHeight, inWidth, outHeight, outWidth, paddingMode, alignCorners, gridStrideZ);
}

// #775: 3D Gaussian-splat covariance R*S^2*R^T. rotations [N,4] quaternion, scales [N,3] -> [N,6] upper
// triangular. CUDA mirror of the OpenCL gaussian_covariance kernel.
extern ""C"" __global__ __launch_bounds__(256) void gaussian_covariance(
    const float* __restrict__ rotations,
    const float* __restrict__ scales,
    float* __restrict__ covariances,
    int numGaussians)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numGaussians) return;
    float qw = rotations[i * 4], qx = rotations[i * 4 + 1], qy = rotations[i * 4 + 2], qz = rotations[i * 4 + 3];
    float qNorm = sqrtf(qw * qw + qx * qx + qy * qy + qz * qz);
    if (qNorm > 0.0f) { float inv = 1.0f / qNorm; qw *= inv; qx *= inv; qy *= inv; qz *= inv; }
    float r00 = 1.0f - 2.0f * (qy * qy + qz * qz);
    float r01 = 2.0f * (qx * qy - qw * qz);
    float r02 = 2.0f * (qx * qz + qw * qy);
    float r10 = 2.0f * (qx * qy + qw * qz);
    float r11 = 1.0f - 2.0f * (qx * qx + qz * qz);
    float r12 = 2.0f * (qy * qz - qw * qx);
    float r20 = 2.0f * (qx * qz - qw * qy);
    float r21 = 2.0f * (qy * qz + qw * qx);
    float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);
    float sx = fmaxf(1e-6f, fabsf(scales[i * 3])); float sx2 = sx * sx;
    float sy = fmaxf(1e-6f, fabsf(scales[i * 3 + 1])); float sy2 = sy * sy;
    float sz = fmaxf(1e-6f, fabsf(scales[i * 3 + 2])); float sz2 = sz * sz;
    float m00 = r00 * sx2, m01 = r01 * sy2, m02 = r02 * sz2;
    float m10 = r10 * sx2, m11 = r11 * sy2, m12 = r12 * sz2;
    float m20 = r20 * sx2, m21 = r21 * sy2, m22 = r22 * sz2;
    int o = i * 6;
    covariances[o]     = m00 * r00 + m01 * r01 + m02 * r02;
    covariances[o + 1] = m00 * r10 + m01 * r11 + m02 * r12;
    covariances[o + 2] = m00 * r20 + m01 * r21 + m02 * r22;
    covariances[o + 3] = m10 * r10 + m11 * r11 + m12 * r12;
    covariances[o + 4] = m10 * r20 + m11 * r21 + m12 * r22;
    covariances[o + 5] = m20 * r20 + m21 * r21 + m22 * r22;
}

// #775: spherical-harmonics color eval -> clamp01(sum_b coeff*basis_b(dir)). CUDA mirror of OpenCL.
extern ""C"" __global__ __launch_bounds__(256) void spherical_harmonics(
    const float* __restrict__ shCoefficients,
    const float* __restrict__ viewDirections,
    float* __restrict__ output,
    int numPoints, int basisCount, int numChannels, int degree, int broadcastDir)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints * numChannels) return;
    int ch = idx % numChannels;
    int i = idx / numChannels;
    int dirIdx = broadcastDir ? 0 : i;
    float dx = viewDirections[dirIdx * 3], dy = viewDirections[dirIdx * 3 + 1], dz = viewDirections[dirIdx * 3 + 2];
    float norm = sqrtf(dx * dx + dy * dy + dz * dz);
    if (norm > 0.0f) { float inv = 1.0f / norm; dx *= inv; dy *= inv; dz *= inv; }
    float basis[16];
    basis[0] = 0.282095f;
    if (degree >= 1) { basis[1] = 0.488603f * dy; basis[2] = 0.488603f * dz; basis[3] = 0.488603f * dx; }
    if (degree >= 2) {
        basis[4] = 1.092548f * dx * dy; basis[5] = 1.092548f * dy * dz;
        basis[6] = 0.315392f * (3.0f * dz * dz - 1.0f);
        basis[7] = 1.092548f * dx * dz; basis[8] = 0.546274f * (dx * dx - dy * dy);
    }
    if (degree >= 3) {
        basis[9]  = 0.590044f * dy * (3.0f * dx * dx - dy * dy);
        basis[10] = 2.890611f * dx * dy * dz;
        basis[11] = 0.457046f * dy * (5.0f * dz * dz - 1.0f);
        basis[12] = 0.373176f * dz * (5.0f * dz * dz - 3.0f);
        basis[13] = 0.457046f * dx * (5.0f * dz * dz - 1.0f);
        basis[14] = 1.445306f * dz * (dx * dx - dy * dy);
        basis[15] = 0.590044f * dx * (dx * dx - 3.0f * dy * dy);
    }
    float color = 0.0f;
    for (int b = 0; b < basisCount; b++)
        color += shCoefficients[i * basisCount * numChannels + b * numChannels + ch] * basis[b];
    output[i * numChannels + ch] = fminf(fmaxf(color, 0.0f), 1.0f);
}

// #775: SH backward w.r.t. coefficients (clamp01 derivative masks the gradient). CUDA mirror of OpenCL.
extern ""C"" __global__ __launch_bounds__(256) void spherical_harmonics_backward(
    const float* __restrict__ shCoefficients,
    const float* __restrict__ viewDirections,
    const float* __restrict__ outputGradient,
    float* __restrict__ shGrad,
    int numPoints, int basisCount, int numChannels, int degree, int broadcastDir)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numPoints * basisCount * numChannels) return;
    int ch = idx % numChannels;
    int b = (idx / numChannels) % basisCount;
    int i = idx / (basisCount * numChannels);
    int dirIdx = broadcastDir ? 0 : i;
    float dx = viewDirections[dirIdx * 3], dy = viewDirections[dirIdx * 3 + 1], dz = viewDirections[dirIdx * 3 + 2];
    float norm = sqrtf(dx * dx + dy * dy + dz * dz);
    if (norm > 0.0f) { float inv = 1.0f / norm; dx *= inv; dy *= inv; dz *= inv; }
    float basis[16];
    basis[0] = 0.282095f;
    if (degree >= 1) { basis[1] = 0.488603f * dy; basis[2] = 0.488603f * dz; basis[3] = 0.488603f * dx; }
    if (degree >= 2) {
        basis[4] = 1.092548f * dx * dy; basis[5] = 1.092548f * dy * dz;
        basis[6] = 0.315392f * (3.0f * dz * dz - 1.0f);
        basis[7] = 1.092548f * dx * dz; basis[8] = 0.546274f * (dx * dx - dy * dy);
    }
    if (degree >= 3) {
        basis[9]  = 0.590044f * dy * (3.0f * dx * dx - dy * dy);
        basis[10] = 2.890611f * dx * dy * dz;
        basis[11] = 0.457046f * dy * (5.0f * dz * dz - 1.0f);
        basis[12] = 0.373176f * dz * (5.0f * dz * dz - 3.0f);
        basis[13] = 0.457046f * dx * (5.0f * dz * dz - 1.0f);
        basis[14] = 1.445306f * dz * (dx * dx - dy * dy);
        basis[15] = 0.590044f * dx * (dx * dx - 3.0f * dy * dy);
    }
    float preclamp = 0.0f;
    for (int bb = 0; bb < basisCount; bb++)
        preclamp += shCoefficients[i * basisCount * numChannels + bb * numChannels + ch] * basis[bb];
    float colorGrad = outputGradient[i * numChannels + ch];
    if (preclamp < 0.0f || preclamp > 1.0f) colorGrad = 0.0f;
    shGrad[idx] = colorGrad * basis[b];
}
";
        }

        public static string[] GetKernelNames()
        {
            return new[]
            {
                "topk",
                "topk_small",
                "topk_radix",
                "affine_grid",
                "grid_sample",
                "grid_sample_backward",
                "grid_sample_backward_grad_grid_deterministic",
                "grid_sample_backward_grad_input_deterministic",
                "gaussian_covariance",
                "spherical_harmonics",
                "spherical_harmonics_backward"
            };
        }
    }
}
