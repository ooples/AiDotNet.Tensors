namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

/// <summary>
/// Fused CUDA reduction kernels: Sum, Mean, Variance, StdDev, Norm, LogSumExp,
/// Min/Max with magnitude, Product, CumSum, ScalarMinus, and axis-based variants.
/// All kernels use warp-level primitives (__shfl_down_sync) for maximum throughput
/// and shared memory tiling to minimize global memory traffic.
/// </summary>
public static class CudaReductionKernels
{
    public static string GetSource()
    {
        return @"
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

#ifdef __HIP_PLATFORM_AMD__
#define AIDOTNET_SHFL_DOWN(mask, value, offset) __shfl_down(value, offset)
#else
#define AIDOTNET_SHFL_DOWN(mask, value, offset) __shfl_down_sync(mask, value, offset)
#endif

// ============================================================================
// Warp-level reduction primitives (32 threads, zero shared memory)
// ============================================================================

__device__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += AIDOTNET_SHFL_DOWN(0xffffffff, val, offset);
    return val;
}

__device__ float warp_reduce_max(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fmaxf(val, AIDOTNET_SHFL_DOWN(0xffffffff, val, offset));
    return val;
}

__device__ float warp_reduce_min(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fminf(val, AIDOTNET_SHFL_DOWN(0xffffffff, val, offset));
    return val;
}

__device__ float warp_reduce_prod(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val *= AIDOTNET_SHFL_DOWN(0xffffffff, val, offset);
    return val;
}

// ============================================================================
// Block-level reduction using shared memory + warp primitives
// ============================================================================

__device__ float block_reduce_sum(float val) {
    __shared__ float shared[32]; // One slot per warp
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;

    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

__device__ float block_reduce_max(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;

    val = warp_reduce_max(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : -INFINITY;
    if (wid == 0) val = warp_reduce_max(val);
    return val;
}

__device__ float block_reduce_min(float val) {
    __shared__ float shared[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;

    val = warp_reduce_min(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < (blockDim.x >> 5)) ? shared[lane] : INFINITY;
    if (wid == 0) val = warp_reduce_min(val);
    return val;
}

// ============================================================================
// Full tensor reductions (single output scalar)
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void reduce_mean(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    float sum = 0.0f;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    if ((((size_t)input & 15) == 0) && size >= 4) {
        int n4 = size >> 2;
        const float4* __restrict__ in4 = (const float4*)input;
        for (int i = tid; i < n4; i += stride) {
            float4 v = __ldg(&in4[i]);
            sum += (v.x + v.y) + (v.z + v.w);
        }
        int tailStart = n4 << 2;
        for (int i = tailStart + tid; i < size; i += stride)
            sum += __ldg(&input[i]);
    } else {
        for (int i = tid; i < size; i += stride)
            sum += __ldg(&input[i]);
    }
    sum = block_reduce_sum(sum);
    // NON-DETERMINISTIC (issue #382): inter-block atomicAdd ordering is scheduler-
    // dependent. See *_deterministic variants below — launch with grid=1, single block
    // iterates the entire tensor strided.
    if (threadIdx.x == 0) atomicAdd(output, sum / (float)size);
}

// Single-block deterministic reductions (issue #382).
// Launch with gridDim=1, blockDim=256. The single block strides through the entire
// input in fixed (threadIdx + k*blockDim) order; intra-block reduction is fixed.
// No inter-block atomic combine. Slower than the multi-block atomic version for
// very large tensors (limited to blockDim parallelism), but bit-identical across runs.
extern ""C"" __global__ __launch_bounds__(256) void reduce_mean_deterministic(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x)
        sum += input[i];
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) *output = sum / (float)size;
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_product(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    float prod = 1.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x)
        prod *= input[i];
    prod = warp_reduce_prod(prod);
    // atomicMul doesn't exist — use atomicCAS-based multiply
    if ((threadIdx.x & 31) == 0) {
        float* addr = output;
        float old = *addr, assumed;
        do {
            assumed = old;
            old = __int_as_float(atomicCAS((int*)addr, __float_as_int(assumed), __float_as_int(assumed * prod)));
        } while (assumed != old);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_norm_l2(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    float sum_sq = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        float v = input[i];
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    if (threadIdx.x == 0) atomicAdd(output, sum_sq);
    // Caller takes sqrt of output. NON-DETERMINISTIC (issue #382); see *_deterministic.
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_norm_l2_deterministic(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        float v = input[i];
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    if (threadIdx.x == 0) *output = sum_sq;
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_sum_of_squares(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    float sum_sq = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x) {
        float v = input[i];
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    if (threadIdx.x == 0) atomicAdd(output, sum_sq);
    // NON-DETERMINISTIC (issue #382); see reduce_sum_of_squares_deterministic.
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_sum_of_squares_deterministic(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        float v = input[i];
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);
    if (threadIdx.x == 0) *output = sum_sq;
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_max_magnitude(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    float max_abs = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x)
        max_abs = fmaxf(max_abs, fabsf(input[i]));
    max_abs = block_reduce_max(max_abs);
    if (threadIdx.x == 0) {
        // atomicMax for float via CAS
        float* addr = output;
        float old = *addr, assumed;
        do {
            assumed = old;
            if (assumed >= max_abs) break;
            old = __int_as_float(atomicCAS((int*)addr, __float_as_int(assumed), __float_as_int(max_abs)));
        } while (assumed != old);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_min_magnitude(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    float min_abs = INFINITY;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x)
        min_abs = fminf(min_abs, fabsf(input[i]));
    min_abs = block_reduce_min(min_abs);
    if (threadIdx.x == 0) {
        float* addr = output;
        float old = *addr, assumed;
        do {
            assumed = old;
            if (assumed <= min_abs) break;
            old = __int_as_float(atomicCAS((int*)addr, __float_as_int(assumed), __float_as_int(min_abs)));
        } while (assumed != old);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_logsumexp(
    const float* __restrict__ input, float* __restrict__ output,
    float maxVal, int size)
{
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += blockDim.x * gridDim.x)
        sum += expf(input[i] - maxVal);
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) atomicAdd(output, sum);
    // Caller computes: maxVal + log(output). NON-DETERMINISTIC (issue #382).
}

// Vectorized multi-block full LogSumExp: float4 grid-stride sum of exp(x - maxVal) with capped grid + atomicAdd,
// followed by logsumexp_finalize (1 thread) to compute maxVal + logf(sum) with zero host sync.
extern ""C"" __global__ __launch_bounds__(256) void reduce_logsumexp_vec4(
    const float* __restrict__ input, float* __restrict__ output,
    float maxVal, int size)
{
    float sum = 0.0f;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    if ((((size_t)input & 15) == 0) && size >= 4) {
        int n4 = size >> 2;
        const float4* in4 = (const float4*)input;
        for (int i = tid; i < n4; i += stride) {
            float4 v = __ldg(&in4[i]);
            sum += (expf(v.x - maxVal) + expf(v.y - maxVal))
                 + (expf(v.z - maxVal) + expf(v.w - maxVal));
        }
        int tailStart = n4 << 2;
        for (int i = tailStart + tid; i < size; i += stride)
            sum += expf(__ldg(&input[i]) - maxVal);
    } else {
        for (int i = tid; i < size; i += stride)
            sum += expf(__ldg(&input[i]) - maxVal);
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) atomicAdd(output, sum);
}

extern ""C"" __global__ __launch_bounds__(1) void logsumexp_finalize(
    float* __restrict__ output, float maxVal)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        output[0] = maxVal + logf(output[0]);
    }
}

// Deterministic 2-stage float4 full reductions (bit-reproducible: fixed partition, no inter-block atomics).
// Stage 1: gridDim.x blocks (<= 256) each reduce their fixed strided slice into partial[blockIdx.x].
extern ""C"" __global__ __launch_bounds__(256) void reduce_mean_stage1(
    const float* __restrict__ input, float* __restrict__ partial, int size)
{
    float sum = 0.0f;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    if ((((size_t)input & 15) == 0) && size >= 4) {
        int n4 = size >> 2;
        const float4* in4 = (const float4*)input;
        for (int i = tid; i < n4; i += stride) {
            float4 v = __ldg(&in4[i]);
            sum += (v.x + v.y) + (v.z + v.w);
        }
        int tailStart = n4 << 2;
        for (int i = tailStart + tid; i < size; i += stride)
            sum += __ldg(&input[i]);
    } else {
        for (int i = tid; i < size; i += stride)
            sum += __ldg(&input[i]);
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_mean_stage2(
    const float* __restrict__ partial, float* __restrict__ output, int numPartials, int totalSize)
{
    float sum = (threadIdx.x < numPartials) ? partial[threadIdx.x] : 0.0f;
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) output[0] = sum / (float)totalSize;
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_logsumexp_stage1(
    const float* __restrict__ input, float* __restrict__ partial, float maxVal, int size)
{
    float sum = 0.0f;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    if ((((size_t)input & 15) == 0) && size >= 4) {
        int n4 = size >> 2;
        const float4* in4 = (const float4*)input;
        for (int i = tid; i < n4; i += stride) {
            float4 v = __ldg(&in4[i]);
            sum += (expf(v.x - maxVal) + expf(v.y - maxVal))
                 + (expf(v.z - maxVal) + expf(v.w - maxVal));
        }
        int tailStart = n4 << 2;
        for (int i = tailStart + tid; i < size; i += stride)
            sum += expf(__ldg(&input[i]) - maxVal);
    } else {
        for (int i = tid; i < size; i += stride)
            sum += expf(__ldg(&input[i]) - maxVal);
    }
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) partial[blockIdx.x] = sum;
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_logsumexp_stage2(
    const float* __restrict__ partial, float* __restrict__ output, int numPartials, float maxVal)
{
    float sum = (threadIdx.x < numPartials) ? partial[threadIdx.x] : 0.0f;
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) output[0] = maxVal + logf(sum);
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_logsumexp_deterministic(
    const float* __restrict__ input, float* __restrict__ output,
    float maxVal, int size)
{
    float sum = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x)
        sum += expf(input[i] - maxVal);
    sum = block_reduce_sum(sum);
    if (threadIdx.x == 0) *output = sum;
}

// ============================================================================
// Axis-based reductions: operate on innermost dimension
// Each thread handles one outer position
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void mean_axis(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize) return;

    float sum = 0.0f;
    const float* row = input + idx * reduceSize;
    for (int j = 0; j < reduceSize; j++)
        sum += row[j];
    output[idx] = sum / (float)reduceSize;
}

extern ""C"" __global__ __launch_bounds__(256) void variance_axis(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize) return;

    const float* row = input + idx * reduceSize;
    float sum = 0.0f;
    for (int j = 0; j < reduceSize; j++)
        sum += row[j];
    float mean = sum / (float)reduceSize;

    float var_sum = 0.0f;
    for (int j = 0; j < reduceSize; j++) {
        float diff = row[j] - mean;
        var_sum += diff * diff;
    }
    output[idx] = var_sum / (float)reduceSize;
}

extern ""C"" __global__ __launch_bounds__(256) void std_axis(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize) return;

    const float* row = input + idx * reduceSize;
    float sum = 0.0f;
    for (int j = 0; j < reduceSize; j++)
        sum += row[j];
    float mean = sum / (float)reduceSize;

    float var_sum = 0.0f;
    for (int j = 0; j < reduceSize; j++) {
        float diff = row[j] - mean;
        var_sum += diff * diff;
    }
    output[idx] = sqrtf(var_sum / (float)reduceSize);
}

// Block-per-row Welford parallel variance / std reduction (single-pass, coalesced, float4 vectorized).
__device__ __forceinline__ void welford_combine(
    float& countA, float& meanA, float& m2A,
    float countB, float meanB, float m2B)
{
    if (countB == 0.0f) return;
    if (countA == 0.0f) {
        countA = countB; meanA = meanB; m2A = m2B;
        return;
    }
    float newCount = countA + countB;
    float delta = meanB - meanA;
    meanA += delta * (countB / newCount);
    m2A += m2B + delta * delta * (countA * countB / newCount);
    countA = newCount;
}

__device__ __forceinline__ void welford_add(float& count, float& mean, float& m2, float x)
{
    count += 1.0f;
    float delta = x - mean;
    mean += delta / count;
    float delta2 = x - mean;
    m2 += delta * delta2;
}

__device__ __forceinline__ float block_reduce_variance_row(const float* __restrict__ row, int reduceSize)
{
    float count = 0.0f, mean = 0.0f, m2 = 0.0f;
    if ((((unsigned long long)row) & 15ULL) == 0ULL) {
        int size4 = reduceSize >> 2;
        const float4* __restrict__ row4 = (const float4*)row;
        for (int j = threadIdx.x; j < size4; j += blockDim.x) {
            float4 v = row4[j];
            welford_add(count, mean, m2, v.x);
            welford_add(count, mean, m2, v.y);
            welford_add(count, mean, m2, v.z);
            welford_add(count, mean, m2, v.w);
        }
        int tailStart = size4 << 2;
        for (int j = tailStart + threadIdx.x; j < reduceSize; j += blockDim.x)
            welford_add(count, mean, m2, row[j]);
    } else {
        for (int j = threadIdx.x; j < reduceSize; j += blockDim.x)
            welford_add(count, mean, m2, row[j]);
    }

    // Warp-level Welford merge
    for (int offset = 16; offset > 0; offset >>= 1) {
        float oCount = AIDOTNET_SHFL_DOWN(0xffffffff, count, offset);
        float oMean  = AIDOTNET_SHFL_DOWN(0xffffffff, mean,  offset);
        float oM2    = AIDOTNET_SHFL_DOWN(0xffffffff, m2,    offset);
        welford_combine(count, mean, m2, oCount, oMean, oM2);
    }

    __shared__ float sCount[32];
    __shared__ float sMean[32];
    __shared__ float sM2[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) {
        sCount[wid] = count;
        sMean[wid]  = mean;
        sM2[wid]    = m2;
    }
    __syncthreads();

    int numWarps = blockDim.x >> 5;
    if (wid == 0) {
        count = (lane < numWarps) ? sCount[lane] : 0.0f;
        mean  = (lane < numWarps) ? sMean[lane]  : 0.0f;
        m2    = (lane < numWarps) ? sM2[lane]    : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float oCount = AIDOTNET_SHFL_DOWN(0xffffffff, count, offset);
            float oMean  = AIDOTNET_SHFL_DOWN(0xffffffff, mean,  offset);
            float oM2    = AIDOTNET_SHFL_DOWN(0xffffffff, m2,    offset);
            welford_combine(count, mean, m2, oCount, oMean, oM2);
        }
    }
    return m2 / (float)reduceSize;
}

extern ""C"" __global__ __launch_bounds__(256) void variance_axis_rows(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int reduceSize)
{
    int rowIdx = blockIdx.x;
    if (rowIdx >= outerSize) return;
    float var = block_reduce_variance_row(input + (size_t)rowIdx * reduceSize, reduceSize);
    if (threadIdx.x == 0) output[rowIdx] = var;
}

extern ""C"" __global__ __launch_bounds__(256) void std_axis_rows(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int reduceSize)
{
    int rowIdx = blockIdx.x;
    if (rowIdx >= outerSize) return;
    float var = block_reduce_variance_row(input + (size_t)rowIdx * reduceSize, reduceSize);
    if (threadIdx.x == 0) output[rowIdx] = sqrtf(var);
}

extern ""C"" __global__ __launch_bounds__(256) void product_axis(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize) return;

    float prod = 1.0f;
    const float* row = input + idx * reduceSize;
    for (int j = 0; j < reduceSize; j++)
        prod *= row[j];
    output[idx] = prod;
}

extern ""C"" __global__ __launch_bounds__(256) void norm_axis(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize) return;

    float sum_sq = 0.0f;
    const float* row = input + idx * reduceSize;
    for (int j = 0; j < reduceSize; j++) {
        float v = row[j];
        sum_sq += v * v;
    }
    output[idx] = sqrtf(sum_sq);
}

extern ""C"" __global__ __launch_bounds__(256) void logsumexp_axis(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize) return;

    const float* row = input + idx * reduceSize;

    // Numerically stable: max then log(sum(exp(x - max)))
    float max_val = -INFINITY;
    for (int j = 0; j < reduceSize; j++)
        max_val = fmaxf(max_val, row[j]);

    float sum_exp = 0.0f;
    for (int j = 0; j < reduceSize; j++)
        sum_exp += expf(row[j] - max_val);

    output[idx] = max_val + logf(sum_exp);
}

// Block-per-row single-pass online LogSumExp with float4 vectorized loads and warp+block reductions.
extern ""C"" __global__ __launch_bounds__(256) void logsumexp_axis_rows(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int reduceSize)
{
    int row = blockIdx.x;
    if (row >= outerSize) return;

    const float* rowPtr = input + (size_t)row * (unsigned int)reduceSize;
    float m = -INFINITY;
    float s = 0.0f;

    if ((((size_t)rowPtr & 15) == 0) && reduceSize >= 4) {
        int n4 = reduceSize >> 2;
        const float4* row4 = (const float4*)rowPtr;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = __ldg(&row4[i]);
            if (isnan(v.x) || isnan(v.y) || isnan(v.z) || isnan(v.w)) {
                m = NAN; s = NAN;
            } else {
                float localMax = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
                float newM = fmaxf(m, localMax);
                if (newM > -INFINITY) {
                    s = (m > -INFINITY ? s * expf(m - newM) : 0.0f)
                      + (expf(v.x - newM) + expf(v.y - newM))
                      + (expf(v.z - newM) + expf(v.w - newM));
                    m = newM;
                }
            }
        }
        int tailStart = n4 << 2;
        for (int i = tailStart + threadIdx.x; i < reduceSize; i += blockDim.x) {
            float x = __ldg(&rowPtr[i]);
            if (isnan(x)) {
                m = NAN; s = NAN;
            } else {
                float newM = fmaxf(m, x);
                if (newM > -INFINITY) {
                    s = (m > -INFINITY ? s * expf(m - newM) : 0.0f) + expf(x - newM);
                    m = newM;
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < reduceSize; i += blockDim.x) {
            float x = __ldg(&rowPtr[i]);
            if (isnan(x)) {
                m = NAN; s = NAN;
            } else {
                float newM = fmaxf(m, x);
                if (newM > -INFINITY) {
                    s = (m > -INFINITY ? s * expf(m - newM) : 0.0f) + expf(x - newM);
                    m = newM;
                }
            }
        }
    }

    __shared__ float sharedMax;
    float blockMax = block_reduce_max(m);
    if (threadIdx.x == 0) sharedMax = blockMax;
    __syncthreads();
    blockMax = sharedMax;

    float scaledS = (m > -INFINITY && blockMax > -INFINITY) ? (s * expf(m - blockMax)) : 0.0f;
    float totalS = block_reduce_sum(scaledS);
    if (threadIdx.x == 0) {
        output[row] = (blockMax > -INFINITY) ? (blockMax + logf(totalS)) : -INFINITY;
    }
}

// ============================================================================
// Cumulative sum (inclusive prefix sum along last axis)
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void cumsum_axis(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int innerSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize) return;

    const float* in_row = input + idx * innerSize;
    float* out_row = output + idx * innerSize;

    float running = 0.0f;
    for (int j = 0; j < innerSize; j++) {
        running += in_row[j];
        out_row[j] = running;
    }
}

// ============================================================================
// Element-wise: scalar minus tensor, normalize, broadcast divide
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void scalar_minus_tensor(
    const float* __restrict__ input, float* __restrict__ output,
    float scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = scalar - input[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void normalize_l2(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int innerSize)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= outerSize) return;

    const float* in_row = input + row * innerSize;
    float* out_row = output + row * innerSize;

    float sum_sq = 0.0f;
    for (int j = 0; j < innerSize; j++) {
        float v = in_row[j];
        sum_sq += v * v;
    }
    float inv_norm = 1.0f / (sqrtf(sum_sq) + 1e-12f);

    for (int j = 0; j < innerSize; j++)
        out_row[j] = in_row[j] * inv_norm;
}

// Reduce backward: dL/dx_i = dL/dsum for ReduceSum, dL/dmean * (1/n) for ReduceMean
extern ""C"" __global__ __launch_bounds__(256) void reduce_sum_backward(
    const float* __restrict__ grad_output, float* __restrict__ grad_input,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;

    int outer = idx / reduceSize;
    grad_input[idx] = grad_output[outer];
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_mean_backward(
    const float* __restrict__ grad_output, float* __restrict__ grad_input,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;

    int outer = idx / reduceSize;
    grad_input[idx] = grad_output[outer] / (float)reduceSize;
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_max_backward(
    const float* __restrict__ grad_output,
    const float* __restrict__ input,
    const float* __restrict__ max_values,
    float* __restrict__ grad_input,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;

    int outer = idx / reduceSize;
    // Gradient flows only to the max element
    grad_input[idx] = (input[idx] == max_values[outer]) ? grad_output[outer] : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_variance_backward(
    const float* __restrict__ grad_output,
    const float* __restrict__ input,
    const float* __restrict__ means,
    float* __restrict__ grad_input,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;

    int outer = idx / reduceSize;
    // dVar/dx_i = 2*(x_i - mean) / N
    float diff = input[idx] - means[outer];
    grad_input[idx] = grad_output[outer] * 2.0f * diff / (float)reduceSize;
}

// ============================================================================
// Log-variance reduction: log(variance) = log(E[(x-mu)^2])
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void reduce_log_variance(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outerSize) return;

    const float* row = input + idx * reduceSize;
    float sum = 0.0f;
    for (int j = 0; j < reduceSize; j++)
        sum += row[j];
    float mean = sum / (float)reduceSize;

    float var_sum = 0.0f;
    for (int j = 0; j < reduceSize; j++) {
        float diff = row[j] - mean;
        var_sum += diff * diff;
    }
    output[idx] = logf(var_sum / (float)reduceSize + 1e-8f);
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_log_variance_backward(
    const float* __restrict__ grad_output,
    const float* __restrict__ input,
    const float* __restrict__ means,
    const float* __restrict__ variances,
    float* __restrict__ grad_input,
    int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;

    int outer = idx / reduceSize;
    // d(log(var))/dx_i = (1/var) * d(var)/dx_i = (1/var) * 2*(x_i - mean)/N
    float diff = input[idx] - means[outer];
    float inv_var = 1.0f / (variances[outer] + 1e-8f);
    grad_input[idx] = grad_output[outer] * inv_var * 2.0f * diff / (float)reduceSize;
}
";
    }

    public static string[] GetKernelNames()
    {
        return
        [
            "reduce_mean",
            "reduce_mean_deterministic",
            "reduce_product",
            "reduce_norm_l2",
            "reduce_norm_l2_deterministic",
            "reduce_sum_of_squares",
            "reduce_sum_of_squares_deterministic",
            "reduce_max_magnitude",
            "reduce_min_magnitude",
            "reduce_logsumexp",
            "reduce_logsumexp_deterministic",
            "reduce_logsumexp_vec4",
            "logsumexp_finalize",
            "reduce_mean_stage1",
            "reduce_mean_stage2",
            "reduce_logsumexp_stage1",
            "reduce_logsumexp_stage2",
            "mean_axis",
            "variance_axis",
            "std_axis",
            "variance_axis_rows",
            "std_axis_rows",
            "product_axis",
            "norm_axis",
            "logsumexp_axis",
            "logsumexp_axis_rows",
            "cumsum_axis",
            "scalar_minus_tensor",
            "normalize_l2",
            "reduce_sum_backward",
            "reduce_mean_backward",
            "reduce_max_backward",
            "reduce_variance_backward",
            "reduce_log_variance",
            "reduce_log_variance_backward"
        ];
    }
}
