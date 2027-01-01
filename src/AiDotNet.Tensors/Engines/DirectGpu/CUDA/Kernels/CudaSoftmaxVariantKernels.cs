namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

/// <summary>
/// Fused CUDA kernels for softmax variants: LogSoftmax, GumbelSoftmax,
/// Sparsemax, TaylorSoftmax, SphericalSoftmax.
/// Each is a single-pass fused kernel (no intermediate allocations).
/// </summary>
public static class CudaSoftmaxVariantKernels
{
    public static string GetSource()
    {
        return @"
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif

// Warp-per-row register-cached float4 LogSoftmax (4 warps = 4 rows per 128-thread block, zero __syncthreads, zero shared memory)
// Supports innerSize <= 1024, (innerSize & 3) == 0, 16-byte aligned input/output.
// Parity tracking (per CudaConvWinogradKernels pattern): CUDA-only fast path for now; peer backend
// follow-up parity tracked under #2023 for HIP, Metal, OpenCL, Vulkan, and WebGPU (which continue to
// serve their existing log_softmax routes until each backend port lands).
extern ""C"" __global__ __launch_bounds__(128) void log_softmax_warp_vec4(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int innerSize)
{
    int row = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (row >= outerSize) return;
    int lane = threadIdx.x & 31;
    int vecCount = innerSize >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(input + (size_t)row * innerSize);
    float4* out4 = reinterpret_cast<float4*>(output + (size_t)row * innerSize);

    float4 vals[8];
    float localMax = -INFINITY;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int idx = lane + (k << 5);
        if (idx < vecCount) {
            float4 v = __ldg(&in4[idx]);
            vals[k] = v;
            localMax = fmaxf(localMax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffffu, localMax, offset));

    float localSum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int idx = lane + (k << 5);
        if (idx < vecCount) {
            float4 v = vals[k];
            localSum += (__expf(v.x - localMax) + __expf(v.y - localMax)) +
                        (__expf(v.z - localMax) + __expf(v.w - localMax));
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        localSum += __shfl_xor_sync(0xffffffffu, localSum, offset);

    float logSum = __logf(localSum);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int idx = lane + (k << 5);
        if (idx < vecCount) {
            float4 v = vals[k];
            out4[idx] = make_float4(
                (v.x - localMax) - logSum,
                (v.y - localMax) - logSum,
                (v.z - localMax) - logSum,
                (v.w - localMax) - logSum);
        }
    }
}

// ============================================================================
// LogSoftmax: log(softmax(x)) = x - max(x) - log(sum(exp(x - max(x))))
// Numerically stable, single-pass per row (small innerSize fallback)
// ============================================================================

extern ""C"" __global__ __launch_bounds__(512) void log_softmax(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int innerSize)
{
    int row = blockIdx.x;
    if (row >= outerSize) return;

    const float* in_row = input + (size_t)row * innerSize;
    float* out_row = output + (size_t)row * innerSize;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int numWarps = blockDim.x >> 5;

    __shared__ float sMax[32];
    __shared__ float sSum[32];

    if (innerSize <= 1024 && (innerSize & 3) == 0 &&
        ((((size_t)in_row | (size_t)out_row) & 15u) == 0u)) {
        // Register-cached float4 single-read, single-write path (128 threads x up to 2 float4s = 1024 elements)
        int vecCount = innerSize >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(in_row);
        float4* out4 = reinterpret_cast<float4*>(out_row);
        float4 v0 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float4 v1 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float localMax = -INFINITY;
        int idx0 = tid;
        int idx1 = tid + blockDim.x;
        if (idx0 < vecCount) {
            v0 = __ldg(&in4[idx0]);
            localMax = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
        }
        if (idx1 < vecCount) {
            v1 = __ldg(&in4[idx1]);
            localMax = fmaxf(localMax, fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w)));
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            localMax = fmaxf(localMax, __shfl_down_sync(0xffffffffu, localMax, offset));
        if (lane == 0) sMax[warpId] = localMax;
        __syncthreads();
        if (warpId == 0) {
            float m = (lane < numWarps) ? sMax[lane] : -INFINITY;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, offset));
            if (lane == 0) sMax[0] = m;
        }
        __syncthreads();
        float maxVal = sMax[0];

        float localSum = 0.0f;
        if (idx0 < vecCount) {
            localSum += __expf(v0.x - maxVal) + __expf(v0.y - maxVal) +
                        __expf(v0.z - maxVal) + __expf(v0.w - maxVal);
        }
        if (idx1 < vecCount) {
            localSum += __expf(v1.x - maxVal) + __expf(v1.y - maxVal) +
                        __expf(v1.z - maxVal) + __expf(v1.w - maxVal);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            localSum += __shfl_down_sync(0xffffffffu, localSum, offset);
        if (lane == 0) sSum[warpId] = localSum;
        __syncthreads();
        if (warpId == 0) {
            float s = (lane < numWarps) ? sSum[lane] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, offset);
            if (lane == 0) sSum[0] = __logf(s);
        }
        __syncthreads();
        float logSum = sSum[0];

        if (idx0 < vecCount) {
            out4[idx0] = make_float4((v0.x - maxVal) - logSum, (v0.y - maxVal) - logSum, (v0.z - maxVal) - logSum, (v0.w - maxVal) - logSum);
        }
        if (idx1 < vecCount) {
            out4[idx1] = make_float4((v1.x - maxVal) - logSum, (v1.y - maxVal) - logSum, (v1.z - maxVal) - logSum, (v1.w - maxVal) - logSum);
        }
        return;
    }

    if (innerSize <= 1024) {
        // Explicit-register scalar path (zero local memory spilling)
        float r0 = -INFINITY, r1 = -INFINITY, r2 = -INFINITY, r3 = -INFINITY;
        float localMax = -INFINITY;
        if (tid < innerSize)       { r0 = __ldg(&in_row[tid]);       localMax = fmaxf(localMax, r0); }
        if (tid + 256 < innerSize) { r1 = __ldg(&in_row[tid + 256]); localMax = fmaxf(localMax, r1); }
        if (tid + 512 < innerSize) { r2 = __ldg(&in_row[tid + 512]); localMax = fmaxf(localMax, r2); }
        if (tid + 768 < innerSize) { r3 = __ldg(&in_row[tid + 768]); localMax = fmaxf(localMax, r3); }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            localMax = fmaxf(localMax, __shfl_down_sync(0xffffffffu, localMax, offset));
        if (lane == 0) sMax[warpId] = localMax;
        __syncthreads();
        if (warpId == 0) {
            float m = (lane < numWarps) ? sMax[lane] : -INFINITY;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, offset));
            if (lane == 0) sMax[0] = m;
        }
        __syncthreads();
        float maxVal = sMax[0];

        float localSum = 0.0f;
        if (tid < innerSize)       localSum += __expf(r0 - maxVal);
        if (tid + 256 < innerSize) localSum += __expf(r1 - maxVal);
        if (tid + 512 < innerSize) localSum += __expf(r2 - maxVal);
        if (tid + 768 < innerSize) localSum += __expf(r3 - maxVal);
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            localSum += __shfl_down_sync(0xffffffffu, localSum, offset);
        if (lane == 0) sSum[warpId] = localSum;
        __syncthreads();
        if (warpId == 0) {
            float s = (lane < numWarps) ? sSum[lane] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, offset);
            if (lane == 0) sSum[0] = __logf(s);
        }
        __syncthreads();
        float logSum = sSum[0];

        if (tid < innerSize)       out_row[tid]       = (r0 - maxVal) - logSum;
        if (tid + 256 < innerSize) out_row[tid + 256] = (r1 - maxVal) - logSum;
        if (tid + 512 < innerSize) out_row[tid + 512] = (r2 - maxVal) - logSum;
        if (tid + 768 < innerSize) out_row[tid + 768] = (r3 - maxVal) - logSum;
        return;
    }

    // Large-row online LogSoftmax: peel 0..3 elements so EVERY row uses 128-bit float4 loads (even odd innerSize like 50257)
    float localMax = -INFINITY;
    float localSum = 0.0f;
    int lead = (int)(((16u - ((size_t)in_row & 15u)) & 15u) >> 2);
    if (lead > innerSize) lead = innerSize;
    if (tid < lead) {
        float v = __ldg(&in_row[tid]);
        if (isnan(v)) {
            localMax = v;
            localSum = v;
        } else if (v > -INFINITY) {
            localMax = v;
            localSum = 1.0f;
        }
    }
    int rem = innerSize - lead;
    int vecCount = rem >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in_row + lead);
    for (int i = tid; i < vecCount; i += blockDim.x) {
        float4 v = __ldg(&in4[i]);
        if (isnan(v.x) || isnan(v.y) || isnan(v.z) || isnan(v.w)) {
            float nanVal = v.x + v.y + v.z + v.w;
            localMax = nanVal;
            localSum = nanVal;
        } else {
            float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
            if (m4 > -INFINITY) {
                float newMax = fmaxf(localMax, m4);
                if (newMax > localMax) {
                    localSum = (localMax > -INFINITY) ? (localSum * __expf(localMax - newMax)) : 0.0f;
                    localMax = newMax;
                }
                localSum += __expf(v.x - localMax) + __expf(v.y - localMax) +
                            __expf(v.z - localMax) + __expf(v.w - localMax);
            }
        }
    }
    int tailStart = lead + (vecCount << 2);
    for (int j = tailStart + tid; j < innerSize; j += blockDim.x) {
        float v = __ldg(&in_row[j]);
        if (isnan(v)) {
            localMax = v;
            localSum = v;
        } else if (v > -INFINITY) {
            if (v > localMax) {
                localSum = (localMax > -INFINITY) ? (localSum * __expf(localMax - v) + 1.0f) : 1.0f;
                localMax = v;
            } else {
                localSum += __expf(v - localMax);
            }
        }
    }

    // Warp online reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float oMax = __shfl_down_sync(0xffffffffu, localMax, offset);
        float oSum = __shfl_down_sync(0xffffffffu, localSum, offset);
        if (isnan(localMax) || isnan(oMax)) {
            float nanVal = localMax + oMax;
            localMax = nanVal;
            localSum = nanVal;
        } else if (oMax > -INFINITY) {
            if (localMax == -INFINITY) {
                localMax = oMax;
                localSum = oSum;
            } else {
                float newMax = fmaxf(localMax, oMax);
                localSum = localSum * __expf(localMax - newMax) + oSum * __expf(oMax - newMax);
                localMax = newMax;
            }
        }
    }
    if (lane == 0) {
        sMax[warpId] = localMax;
        sSum[warpId] = localSum;
    }
    __syncthreads();
    if (warpId == 0) {
        float m = (lane < numWarps) ? sMax[lane] : -INFINITY;
        float s = (lane < numWarps) ? sSum[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float oMax = __shfl_down_sync(0xffffffffu, m, offset);
            float oSum = __shfl_down_sync(0xffffffffu, s, offset);
            if (isnan(m) || isnan(oMax)) {
                float nanVal = m + oMax;
                m = nanVal;
                s = nanVal;
            } else if (oMax > -INFINITY) {
                if (m == -INFINITY) {
                    m = oMax;
                    s = oSum;
                } else {
                    float newMax = fmaxf(m, oMax);
                    s = s * __expf(m - newMax) + oSum * __expf(oMax - newMax);
                    m = newMax;
                }
            }
        }
        if (lane == 0) {
            sMax[0] = m;
            sSum[0] = __logf(s);
        }
    }
    __syncthreads();
    float maxVal = sMax[0];
    float logSum = sSum[0];

    bool outAlignedAfterLead = ((((size_t)(out_row + lead)) & 15u) == 0u);
    if (outAlignedAfterLead) {
        if (tid < lead) {
            out_row[tid] = (__ldg(&in_row[tid]) - maxVal) - logSum;
        }
        float4* out4 = reinterpret_cast<float4*>(out_row + lead);
        for (int i = tid; i < vecCount; i += blockDim.x) {
            float4 v = __ldg(&in4[i]);
            out4[i] = make_float4((v.x - maxVal) - logSum, (v.y - maxVal) - logSum, (v.z - maxVal) - logSum, (v.w - maxVal) - logSum);
        }
        for (int j = tailStart + tid; j < innerSize; j += blockDim.x) {
            out_row[j] = (__ldg(&in_row[j]) - maxVal) - logSum;
        }
    } else {
        for (int j = tid; j < innerSize; j += blockDim.x) {
            out_row[j] = (__ldg(&in_row[j]) - maxVal) - logSum;
        }
    }
}

__device__ __forceinline__ void online_softmax_update(float& m, float& s, float x)
{
    if (isnan(x) || isnan(m) || isnan(s)) {
        m = NAN;
        s = NAN;
        return;
    }
    if (x > m) {
        s = (m == -INFINITY) ? 1.0f : (s * expf(m - x) + 1.0f);
        m = x;
    } else if (x != -INFINITY) {
        s += expf(x - m);
    }
}

__device__ __forceinline__ void online_softmax_combine(float& m, float& s, float m2, float s2)
{
    if (isnan(m) || isnan(s) || isnan(m2) || isnan(s2)) {
        m = NAN;
        s = NAN;
        return;
    }
    if (m2 == -INFINITY) return;
    if (m == -INFINITY) { m = m2; s = s2; return; }
    if (m2 > m) {
        s = s * expf(m - m2) + s2;
        m = m2;
    } else {
        s = s + s2 * expf(m2 - m);
    }
}

// Block-cooperative online LogSoftmax: 1 block (256 threads) per row,
// float4 vectorized when innerSize % 4 == 0 and 16-byte aligned.
extern ""C"" __global__ __launch_bounds__(256) void log_softmax_block(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int innerSize)
{
    int row = blockIdx.x;
    if (row >= outerSize) return;

    int tid = threadIdx.x;
    const float* in_row = input + (size_t)row * innerSize;
    float* out_row = output + (size_t)row * innerSize;

    bool vec4 = ((innerSize & 3) == 0) &&
                ((((size_t)in_row | (size_t)out_row) & 15u) == 0u);

    float m = -INFINITY;
    float s = 0.0f;

    if (vec4) {
        int n4 = innerSize >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(in_row);
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = in4[i];
            online_softmax_update(m, s, v.x);
            online_softmax_update(m, s, v.y);
            online_softmax_update(m, s, v.z);
            online_softmax_update(m, s, v.w);
        }
    } else {
        for (int i = tid; i < innerSize; i += blockDim.x) {
            online_softmax_update(m, s, in_row[i]);
        }
    }

    // Intra-warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m2 = __shfl_down_sync(0xffffffffu, m, offset);
        float s2 = __shfl_down_sync(0xffffffffu, s, offset);
        online_softmax_combine(m, s, m2, s2);
    }

    __shared__ float sm_m[8];
    __shared__ float sm_s[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) {
        sm_m[warp] = m;
        sm_s[warp] = s;
    }
    __syncthreads();

    if (warp == 0) {
        m = (lane < 8) ? sm_m[lane] : -INFINITY;
        s = (lane < 8) ? sm_s[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float m2 = __shfl_down_sync(0xffffffffu, m, offset);
            float s2 = __shfl_down_sync(0xffffffffu, s, offset);
            online_softmax_combine(m, s, m2, s2);
        }
        if (lane == 0) {
            sm_m[0] = m;
            sm_s[0] = logf(s);
        }
    }
    __syncthreads();

    float max_val = sm_m[0];
    float log_sum = sm_s[0];
    if (vec4) {
        int n4 = innerSize >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(in_row);
        float4* out4 = reinterpret_cast<float4*>(out_row);
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 v = in4[i];
            v.x = (v.x - max_val) - log_sum;
            v.y = (v.y - max_val) - log_sum;
            v.z = (v.z - max_val) - log_sum;
            v.w = (v.w - max_val) - log_sum;
            out4[i] = v;
        }
    } else {
        for (int i = tid; i < innerSize; i += blockDim.x) {
            out_row[i] = (in_row[i] - max_val) - log_sum;
        }
    }
}

// ============================================================================
// Gumbel-Softmax: softmax((log_probs + gumbel_noise) / temperature)
// For differentiable discrete sampling (Jang et al. 2017)
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void gumbel_softmax(
    const float* __restrict__ logits, float* __restrict__ output,
    int outerSize, int innerSize, float temperature, unsigned long long seed)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= outerSize) return;

    const float* in_row = logits + row * innerSize;
    float* out_row = output + row * innerSize;

    // Generate Gumbel noise and add to logits, divide by temperature
    float max_val = -INFINITY;
    for (int j = 0; j < innerSize; j++) {
        // Philox PRNG for this element
        unsigned int counter = (unsigned int)(row * innerSize + j);
        unsigned int key = (unsigned int)(seed ^ (seed >> 32));
        unsigned long long prod = (unsigned long long)counter * 0xCD9E8D57u;
        counter = (unsigned int)(prod >> 32) ^ key ^ (unsigned int)prod;
        prod = (unsigned long long)counter * 0xCD9E8D57u;
        counter = (unsigned int)(prod >> 32) ^ (key + 1u) ^ (unsigned int)prod;

        float u = (float)(counter >> 8) * (1.0f / 16777216.0f) + (0.5f / 16777216.0f);
        float gumbel = -logf(-logf(u));

        float safe_temp = fmaxf(temperature, 1e-7f);
        float perturbed = (in_row[j] + gumbel) / safe_temp;
        out_row[j] = perturbed;
        max_val = fmaxf(max_val, perturbed);
    }

    // Softmax over perturbed logits
    float sum_exp = 0.0f;
    for (int j = 0; j < innerSize; j++) {
        out_row[j] = expf(out_row[j] - max_val);
        sum_exp += out_row[j];
    }
    float inv_sum = 1.0f / (sum_exp + 1e-10f);
    for (int j = 0; j < innerSize; j++)
        out_row[j] *= inv_sum;
}

// ============================================================================
// Sparsemax: projects onto probability simplex (Martins & Astudillo 2016)
// Produces sparse outputs (exact zeros)
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void sparsemax(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int innerSize)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= outerSize) return;

    const float* in_row = input + row * innerSize;
    float* out_row = output + row * innerSize;

    // Sort descending using insertion sort (ok for small innerSize typical in classification)
    // For large innerSize, a parallel sort would be needed.
    // IMPORTANT: Host code MUST validate innerSize <= 1024 before launching this kernel.
    // If innerSize > 1024, only the first 1024 elements are considered for tau computation.
    float sorted[1024];
    int n = innerSize < 1024 ? innerSize : 1024;
    for (int j = 0; j < n; j++) sorted[j] = in_row[j];

    // Insertion sort descending
    for (int i = 1; i < n; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] < key) {
            sorted[j + 1] = sorted[j];
            j--;
        }
        sorted[j + 1] = key;
    }

    // Find threshold tau
    float cumsum = 0.0f;
    float tau = 0.0f;
    int k_star = 0;
    for (int k = 0; k < n; k++) {
        cumsum += sorted[k];
        float candidate = (cumsum - 1.0f) / (float)(k + 1);
        if (sorted[k] > candidate) {
            tau = candidate;
            k_star = k + 1;
        }
    }

    // Output = max(input - tau, 0)
    for (int j = 0; j < innerSize; j++)
        out_row[j] = fmaxf(in_row[j] - tau, 0.0f);
}

// ============================================================================
// Taylor Softmax: uses Taylor expansion of exp for better numerical stability
// exp(x) ≈ 1 + x + x²/2 (second-order Taylor)
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void taylor_softmax(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int innerSize)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= outerSize) return;

    const float* in_row = input + row * innerSize;
    float* out_row = output + row * innerSize;

    float sum = 0.0f;
    for (int j = 0; j < innerSize; j++) {
        float x = in_row[j];
        float taylor = 1.0f + x + 0.5f * x * x;
        taylor = fmaxf(taylor, 1e-10f); // Ensure positive
        out_row[j] = taylor;
        sum += taylor;
    }

    float inv_sum = 1.0f / sum;
    for (int j = 0; j < innerSize; j++)
        out_row[j] *= inv_sum;
}

// ============================================================================
// Spherical Softmax: normalizes to unit sphere then applies softmax
// output = softmax(||x|| * (x / ||x||))
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void spherical_softmax(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int innerSize)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= outerSize) return;

    const float* in_row = input + row * innerSize;
    float* out_row = output + row * innerSize;

    // Compute L2 norm
    float norm_sq = 0.0f;
    for (int j = 0; j < innerSize; j++)
        norm_sq += in_row[j] * in_row[j];
    float norm = sqrtf(norm_sq + 1e-12f);

    // Normalize then softmax
    float max_val = -INFINITY;
    for (int j = 0; j < innerSize; j++) {
        float normalized = in_row[j] / norm;
        out_row[j] = normalized; // Spherical normalization (L2-normalized input to softmax)
        max_val = fmaxf(max_val, out_row[j]);
    }

    float sum_exp = 0.0f;
    for (int j = 0; j < innerSize; j++) {
        out_row[j] = expf(out_row[j] - max_val);
        sum_exp += out_row[j];
    }
    float inv_sum = 1.0f / (sum_exp + 1e-10f);
    for (int j = 0; j < innerSize; j++)
        out_row[j] *= inv_sum;
}

// ============================================================================
// Batch dot product: output[b] = sum_i(a[b,i] * b[b,i])
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void batch_dot_product(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int batchSize, int dim)
{
    int batch = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch >= batchSize) return;

    float sum = 0.0f;
    for (int i = 0; i < dim; i++)
        sum += a[batch * dim + i] * b[batch * dim + i];
    output[batch] = sum;
}

// ============================================================================
// Outer product: output[i,j] = a[i] * b[j]
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void outer_product(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int M, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;

    int i = idx / N;
    int j = idx % N;
    output[idx] = a[i] * b[j];
}

// ============================================================================
// Batch outer product: output[b,i,j] = a[b,i] * b[b,j]
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void batch_outer_product(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int batchSize, int M, int N)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batchSize * M * N;
    if (idx >= total) return;

    int mn = M * N;
    int batch = idx / mn;
    int inner = idx % mn;
    int i = inner / N;
    int j = inner % N;

    output[idx] = a[batch * M + i] * b[batch * N + j];
}

// Cosine similarity: dot(a,b) / (||a|| * ||b||)
extern ""C"" __global__ __launch_bounds__(256) void cosine_similarity(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int batchSize, int dim)
{
    int batch = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch >= batchSize) return;

    float dot = 0.0f, norm_a = 0.0f, norm_b = 0.0f;
    for (int i = 0; i < dim; i++) {
        float ai = a[batch * dim + i];
        float bi = b[batch * dim + i];
        dot += ai * bi;
        norm_a += ai * ai;
        norm_b += bi * bi;
    }
    output[batch] = dot / (sqrtf(norm_a) * sqrtf(norm_b) + 1e-8f);
}

// Pairwise L2 distance: output[i,j] = ||a[i] - b[j]||
extern ""C"" __global__ __launch_bounds__(256) void pairwise_distance(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int M, int N, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;

    int i = idx / N;
    int j = idx % N;

    float dist_sq = 0.0f;
    for (int d = 0; d < dim; d++) {
        float diff = a[i * dim + d] - b[j * dim + d];
        dist_sq += diff * diff;
    }
    output[idx] = sqrtf(dist_sq);
}

extern ""C"" __global__ __launch_bounds__(256) void pairwise_distance_squared(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int M, int N, int dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;

    int i = idx / N;
    int j = idx % N;

    float dist_sq = 0.0f;
    for (int d = 0; d < dim; d++) {
        float diff = a[i * dim + d] - b[j * dim + d];
        dist_sq += diff * diff;
    }
    output[idx] = dist_sq;
}
";
    }

    public static string[] GetKernelNames()
    {
        return
        [
            "log_softmax",
            "log_softmax_warp_vec4",
            "log_softmax_block",
            "gumbel_softmax",
            "sparsemax",
            "taylor_softmax",
            "spherical_softmax",
            "batch_dot_product",
            "outer_product",
            "batch_outer_product",
            "cosine_similarity",
            "pairwise_distance",
            "pairwise_distance_squared"
        ];
    }
}
