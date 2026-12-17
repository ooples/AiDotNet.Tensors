// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CUDA serving and autoregressive decode kernels for low-batch (M <= 4, S_q == 1) LLM inference:
//   - Warp-specialized FP32 GEMV (NT and NN layouts) with vectorized float4 loads and warp shuffle reductions
//   - Fused S_q == 1 Flash-Decoding GQA/MHA online-softmax attention with zero score-tensor materialization
//   - In-place GPU KV-cache slice scatter (K and V in one launch)
//   - Fused Residual-Add + RMSNorm (single launch, supports in-place residual update)
//   - Vectorized SwiGLU decode (interleaved and split gate/up forms)

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels
{
    /// <summary>
    /// CUDA NVRTC kernels optimized for autoregressive serving decode (<c>M &lt;= 4</c>, <c>S_q == 1</c>).
    /// </summary>
    internal static class CudaServingDecodeKernels
    {
        public static string[] GetKernelNames() => new[]
        {
            "cuda_gemv_m1_nt",
            "cuda_gemv_m1_nn",
            "cuda_gemv_m1_nn_vec4",
            "cuda_flash_decode_gqa",
            "cuda_kv_cache_scatter_pair",
            "cuda_fused_residual_rmsnorm",
            "cuda_swiglu_decode_vec4",
            "cuda_swiglu_split_decode"
        };

        public static string GetSource() => @"
#include <math.h>

// ===========================================================================
// 1. Warp-Specialized M <= 4 Decode GEMV (NT layout: C[M,N] = alpha * A[M,K] * B[N,K]^T + beta * C[M,N])
// 4 warps per block (128 threads), 1 warp per output column n.
// Uses 128-bit float4 coalesced loads along K when K % 4 == 0 and 16-byte aligned,
// reusing each B[n, k] load across all M <= 4 batch rows, followed by __shfl_down_sync reduction.
// ===========================================================================
__device__ __forceinline__ float sd_warp_reduce_sum(float val) {
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);
    return val;
}

extern ""C"" __global__ __launch_bounds__(128) void cuda_gemv_m1_nt(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    float alpha, float beta)
{
    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warpId;
    if (n >= N) return;

    const float* bRow = B + (long long)n * K;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const bool vec4Ok = ((K & 3) == 0)
        && ((((unsigned long long)A | (unsigned long long)B) & 15ULL) == 0ULL);

    if (vec4Ok) {
        const int K4 = K >> 2;
        const float4* bRow4 = reinterpret_cast<const float4*>(bRow);
        const float4* a0 = reinterpret_cast<const float4*>(A);
        const float4* a1 = (M > 1) ? reinterpret_cast<const float4*>(A + K) : a0;
        const float4* a2 = (M > 2) ? reinterpret_cast<const float4*>(A + (long long)2 * K) : a0;
        const float4* a3 = (M > 3) ? reinterpret_cast<const float4*>(A + (long long)3 * K) : a0;

        for (int k4 = lane; k4 < K4; k4 += 32) {
            float4 b4 = bRow4[k4];
            float4 v0 = a0[k4];
            acc0 = fmaf(v0.x, b4.x, fmaf(v0.y, b4.y, fmaf(v0.z, b4.z, fmaf(v0.w, b4.w, acc0))));
            if (M > 1) {
                float4 v1 = a1[k4];
                acc1 = fmaf(v1.x, b4.x, fmaf(v1.y, b4.y, fmaf(v1.z, b4.z, fmaf(v1.w, b4.w, acc1))));
            }
            if (M > 2) {
                float4 v2 = a2[k4];
                acc2 = fmaf(v2.x, b4.x, fmaf(v2.y, b4.y, fmaf(v2.z, b4.z, fmaf(v2.w, b4.w, acc2))));
            }
            if (M > 3) {
                float4 v3 = a3[k4];
                acc3 = fmaf(v3.x, b4.x, fmaf(v3.y, b4.y, fmaf(v3.z, b4.z, fmaf(v3.w, b4.w, acc3))));
            }
        }
    } else {
        const float* a0 = A;
        const float* a1 = (M > 1) ? (A + K) : a0;
        const float* a2 = (M > 2) ? (A + (long long)2 * K) : a0;
        const float* a3 = (M > 3) ? (A + (long long)3 * K) : a0;

        for (int k = lane; k < K; k += 32) {
            float bv = bRow[k];
            acc0 = fmaf(a0[k], bv, acc0);
            if (M > 1) acc1 = fmaf(a1[k], bv, acc1);
            if (M > 2) acc2 = fmaf(a2[k], bv, acc2);
            if (M > 3) acc3 = fmaf(a3[k], bv, acc3);
        }
    }

    acc0 = sd_warp_reduce_sum(acc0);
    if (M > 1) acc1 = sd_warp_reduce_sum(acc1);
    if (M > 2) acc2 = sd_warp_reduce_sum(acc2);
    if (M > 3) acc3 = sd_warp_reduce_sum(acc3);

    if (lane == 0) {
        if (beta == 0.0f) {
            C[n] = alpha * acc0;
            if (M > 1) C[(long long)N + n] = alpha * acc1;
            if (M > 2) C[(long long)2 * N + n] = alpha * acc2;
            if (M > 3) C[(long long)3 * N + n] = alpha * acc3;
        } else {
            C[n] = fmaf(alpha, acc0, beta * C[n]);
            if (M > 1) C[(long long)N + n] = fmaf(alpha, acc1, beta * C[(long long)N + n]);
            if (M > 2) C[(long long)2 * N + n] = fmaf(alpha, acc2, beta * C[(long long)2 * N + n]);
            if (M > 3) C[(long long)3 * N + n] = fmaf(alpha, acc3, beta * C[(long long)3 * N + n]);
        }
    }
}

// ===========================================================================
// 2. Warp-Specialized M <= 4 Decode GEMV (NN layout: C[M,N] = alpha * A[M,K] * B[K,N] + beta * C[M,N])
// Block is (32, 8) = 256 threads: 32 coalesced lanes along N, 8 warps splitting K,
// reduced in shared memory with deterministic summation order.
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void cuda_gemv_m1_nn(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    float alpha, float beta)
{
    __shared__ float smem[8][32];

    const int tx = threadIdx.x; // 0..31 along N
    const int ty = threadIdx.y; // 0..7 splitting K
    const int n = blockIdx.x * 32 + tx;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (n < N) {
        for (int k = ty; k < K; k += 8) {
            float bv = B[(long long)k * N + n];
            acc0 = fmaf(A[k], bv, acc0);
            if (M > 1) acc1 = fmaf(A[(long long)K + k], bv, acc1);
            if (M > 2) acc2 = fmaf(A[(long long)2 * K + k], bv, acc2);
            if (M > 3) acc3 = fmaf(A[(long long)3 * K + k], bv, acc3);
        }
    }

    // Reduce row 0..M-1 deterministically across ty = 0..7
    smem[ty][tx] = acc0;
    __syncthreads();
    if (ty == 0 && n < N) {
        float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                  + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        C[n] = (beta == 0.0f) ? (alpha * sum) : fmaf(alpha, sum, beta * C[n]);
    }

    if (M > 1) {
        __syncthreads();
        smem[ty][tx] = acc1;
        __syncthreads();
        if (ty == 0 && n < N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            long long idx = (long long)N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sum) : fmaf(alpha, sum, beta * C[idx]);
        }
    }

    if (M > 2) {
        __syncthreads();
        smem[ty][tx] = acc2;
        __syncthreads();
        if (ty == 0 && n < N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            long long idx = (long long)2 * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sum) : fmaf(alpha, sum, beta * C[idx]);
        }
    }

    if (M > 3) {
        __syncthreads();
        smem[ty][tx] = acc3;
        __syncthreads();
        if (ty == 0 && n < N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            long long idx = (long long)3 * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sum) : fmaf(alpha, sum, beta * C[idx]);
        }
    }
}

// Vectorized float4 NN decode GEMV: requires (N & 3) == 0 and 16-byte aligned B, C.
// Each block processes 128 output columns (32 threads x float4) with 8 warps splitting K.
extern ""C"" __global__ __launch_bounds__(256) void cuda_gemv_m1_nn_vec4(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    float alpha, float beta)
{
    __shared__ float4 smem4[8][32];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int N4 = N >> 2;
    const int n4 = blockIdx.x * 32 + tx;

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (n4 < N4) {
        const float4* B4 = reinterpret_cast<const float4*>(B);
        for (int k = ty; k < K; k += 8) {
            float4 b4 = B4[(long long)k * N4 + n4];
            float a0 = A[k];
            acc0.x = fmaf(a0, b4.x, acc0.x);
            acc0.y = fmaf(a0, b4.y, acc0.y);
            acc0.z = fmaf(a0, b4.z, acc0.z);
            acc0.w = fmaf(a0, b4.w, acc0.w);
            if (M > 1) {
                float a1 = A[(long long)K + k];
                acc1.x = fmaf(a1, b4.x, acc1.x);
                acc1.y = fmaf(a1, b4.y, acc1.y);
                acc1.z = fmaf(a1, b4.z, acc1.z);
                acc1.w = fmaf(a1, b4.w, acc1.w);
            }
            if (M > 2) {
                float a2 = A[(long long)2 * K + k];
                acc2.x = fmaf(a2, b4.x, acc2.x);
                acc2.y = fmaf(a2, b4.y, acc2.y);
                acc2.z = fmaf(a2, b4.z, acc2.z);
                acc2.w = fmaf(a2, b4.w, acc2.w);
            }
            if (M > 3) {
                float a3 = A[(long long)3 * K + k];
                acc3.x = fmaf(a3, b4.x, acc3.x);
                acc3.y = fmaf(a3, b4.y, acc3.y);
                acc3.z = fmaf(a3, b4.z, acc3.z);
                acc3.w = fmaf(a3, b4.w, acc3.w);
            }
        }
    }

    float4* C4 = reinterpret_cast<float4*>(C);

    #define SD_REDUCE_STORE_M(rowIdx, accVec) do { \
        smem4[ty][tx] = (accVec); \
        __syncthreads(); \
        if (ty == 0 && n4 < N4) { \
            float4 s = smem4[0][tx]; \
            for (int r = 1; r < 8; ++r) { \
                float4 v = smem4[r][tx]; \
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w; \
            } \
            long long outIdx = (long long)(rowIdx) * N4 + n4; \
            if (beta == 0.0f) { \
                C4[outIdx] = make_float4(alpha * s.x, alpha * s.y, alpha * s.z, alpha * s.w); \
            } else { \
                float4 oldC = C4[outIdx]; \
                C4[outIdx] = make_float4( \
                    fmaf(alpha, s.x, beta * oldC.x), \
                    fmaf(alpha, s.y, beta * oldC.y), \
                    fmaf(alpha, s.z, beta * oldC.z), \
                    fmaf(alpha, s.w, beta * oldC.w)); \
            } \
        } \
    } while (0)

    SD_REDUCE_STORE_M(0, acc0);
    if (M > 1) { __syncthreads(); SD_REDUCE_STORE_M(1, acc1); }
    if (M > 2) { __syncthreads(); SD_REDUCE_STORE_M(2, acc2); }
    if (M > 3) { __syncthreads(); SD_REDUCE_STORE_M(3, acc3); }

    #undef SD_REDUCE_STORE_M
}

// ===========================================================================
// 3. Fused S_q == 1 Flash-Decoding GQA/MHA Attention Kernel
// Operates directly on standard [B, H_q, 1, D] Q and [B, H_kv, S_kv, D] K/V tensors.
// Zero [B, H, 1, S_kv] score materialization and zero scratch buffer allocation.
// 1 block (256 threads = 8 warps) per (batch, qHead). Each lane owns headDim/32 elements
// in registers (supports headDim <= 256 with zero local-memory spills).
// ===========================================================================
#define SD_FD_NUM_WARPS 8
#define SD_FD_MAX_PER_LANE 8

extern ""C"" __global__ __launch_bounds__(256) void cuda_flash_decode_gqa(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int batch,
    int numHeads,
    int numKVHeads,
    int seqK,
    int headDim,
    float scale,
    float softcap)
{
    extern __shared__ float smem[];
    float* sM = smem;                                       // [SD_FD_NUM_WARPS]
    float* sL = sM + SD_FD_NUM_WARPS;                       // [SD_FD_NUM_WARPS]
    float* sAcc = sL + SD_FD_NUM_WARPS;                     // [SD_FD_NUM_WARPS * headDim]

    const int bh = blockIdx.x;
    if (bh >= batch * numHeads) return;

    const int b = bh / numHeads;
    const int qHead = bh % numHeads;
    const int headsPerKv = numHeads / numKVHeads;
    const int kvHead = qHead / headsPerKv;

    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const long long qBase = (long long)bh * headDim;
    const long long kvBase = ((long long)b * numKVHeads + kvHead) * seqK * headDim;

    float qReg[SD_FD_MAX_PER_LANE];
    float accReg[SD_FD_MAX_PER_LANE];
    const int numElems = (headDim + 31) >> 5;

    #pragma unroll
    for (int i = 0; i < SD_FD_MAX_PER_LANE; ++i) {
        int d = lane + (i << 5);
        qReg[i] = (d < headDim) ? Q[qBase + d] : 0.0f;
        accReg[i] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    for (int t = warpId; t < seqK; t += SD_FD_NUM_WARPS) {
        const long long kRow = kvBase + (long long)t * headDim;
        float dot = 0.0f;
        for (int i = 0; i < numElems; ++i) {
            int d = lane + (i << 5);
            if (d < headDim) {
                dot = fmaf(qReg[i], K[kRow + d], dot);
            }
        }
        // Full-warp butterfly reduction so all 32 lanes obtain the exact dot product.
        dot += __shfl_xor_sync(0xffffffffu, dot, 16);
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);

        float logit = dot * scale;
        if (softcap > 0.0f) {
            logit = softcap * tanhf(logit / softcap);
        }

        float newM = fmaxf(m, logit);
        float corr = (m == -INFINITY) ? 0.0f : expf(m - newM);
        float p = expf(logit - newM);
        float newL = l * corr + p;
        float prevScale = (newL > 0.0f) ? ((l * corr) / newL) : 0.0f;
        float currScale = (newL > 0.0f) ? (p / newL) : 0.0f;
        l = newL;
        m = newM;

        for (int i = 0; i < numElems; ++i) {
            int d = lane + (i << 5);
            if (d < headDim) {
                accReg[i] = fmaf(accReg[i], prevScale, currScale * V[kRow + d]);
            }
        }
    }

    // Store per-warp online-softmax state into shared memory.
    if (lane == 0) {
        sM[warpId] = m;
        sL[warpId] = l;
    }
    float* warpAcc = sAcc + warpId * headDim;
    for (int i = 0; i < numElems; ++i) {
        int d = lane + (i << 5);
        if (d < headDim) {
            warpAcc[d] = accReg[i];
        }
    }
    __syncthreads();

    // Warp 0 merges the 8 warp partials and writes normalized output.
    if (warpId == 0) {
        float globalM = -INFINITY;
        for (int w = 0; w < SD_FD_NUM_WARPS; ++w) {
            if (sL[w] > 0.0f) {
                globalM = fmaxf(globalM, sM[w]);
            }
        }

        float weights[SD_FD_NUM_WARPS];
        float globalL = 0.0f;
        for (int w = 0; w < SD_FD_NUM_WARPS; ++w) {
            float lw = sL[w];
            if (lw > 0.0f) {
                float pw = lw * expf(sM[w] - globalM);
                weights[w] = pw;
                globalL += pw;
            } else {
                weights[w] = 0.0f;
            }
        }

        float invL = (globalL > 0.0f) ? (1.0f / globalL) : 0.0f;
        for (int w = 0; w < SD_FD_NUM_WARPS; ++w) {
            weights[w] *= invL;
        }
        for (int i = 0; i < numElems; ++i) {
            int d = lane + (i << 5);
            if (d < headDim) {
                float sum = 0.0f;
                for (int w = 0; w < SD_FD_NUM_WARPS; ++w) {
                    if (weights[w] != 0.0f) {
                        sum = fmaf(sAcc[w * headDim + d], weights[w], sum);
                    }
                }
                O[qBase + d] = sum;
            }
        }
    }
}

// ===========================================================================
// 4. Zero-Allocation In-Place GPU KV-Cache Slice Scatter (K and V in one launch)
// Appends kNew/vNew [B, H_kv, seqNew, D] into pre-allocated kCache/vCache [B, H_kv, maxSeq, D]
// starting at position pos.
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void cuda_kv_cache_scatter_pair(
    const float* __restrict__ kNew,
    const float* __restrict__ vNew,
    float* __restrict__ kCache,
    float* __restrict__ vCache,
    int batch,
    int numKVHeads,
    int maxSeqLen,
    int seqNew,
    int headDim,
    int pos)
{
    const long long total = (long long)batch * numKVHeads * seqNew * headDim;
    const bool vec4Ok = ((headDim & 3) == 0)
        && ((((unsigned long long)kNew | (unsigned long long)vNew
            | (unsigned long long)kCache | (unsigned long long)vCache) & 15ULL) == 0ULL);

    if (vec4Ok) {
        const long long total4 = total >> 2;
        const long long idx4 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= total4) return;

        const int d4Len = headDim >> 2;
        const int d4 = (int)(idx4 % d4Len);
        long long rem = idx4 / d4Len;
        const int s = (int)(rem % seqNew);
        const long long bh = rem / seqNew;

        const long long dst4 = (bh * maxSeqLen + (pos + s)) * d4Len + d4;
        reinterpret_cast<float4*>(kCache)[dst4] = reinterpret_cast<const float4*>(kNew)[idx4];
        reinterpret_cast<float4*>(vCache)[dst4] = reinterpret_cast<const float4*>(vNew)[idx4];
    } else {
        const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        const int d = (int)(idx % headDim);
        long long rem = idx / headDim;
        const int s = (int)(rem % seqNew);
        const long long bh = rem / seqNew;

        const long long dst = (bh * maxSeqLen + (pos + s)) * headDim + d;
        kCache[dst] = kNew[idx];
        vCache[dst] = vNew[idx];
    }
}

// ===========================================================================
// 5. Fused Residual-Add + RMSNorm (single kernel launch)
// Computes:
//   residualOut[b, i] = residual[b, i] + x[b, i]
//   normOut[b, i]     = residualOut[b, i] * rsqrt(mean(residualOut[b, :]^2) + eps) * gamma[i]
// Supports residualOut == residual (in-place residual update) and optional saveRms (may be null).
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void cuda_fused_residual_rmsnorm(
    const float* residual,
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* residualOut,
    float* __restrict__ normOut,
    float* __restrict__ saveRms,
    int batchSize,
    int normalizedSize,
    float epsilon)
{
    __shared__ float warpSums[8];
    const int row = blockIdx.x;
    if (row >= batchSize) return;

    const int tid = threadIdx.x;
    const int warpId = tid >> 5;
    const int lane = tid & 31;
    const long long rowOffset = (long long)row * normalizedSize;

    const float* rRow = residual + rowOffset;
    const float* xRow = x + rowOffset;
    float* roRow = residualOut + rowOffset;
    float* noRow = normOut + rowOffset;

    const bool vec4Ok = ((normalizedSize & 3) == 0)
        && ((((unsigned long long)residual | (unsigned long long)x
            | (unsigned long long)gamma | (unsigned long long)residualOut
            | (unsigned long long)normOut) & 15ULL) == 0ULL);

    float localSq = 0.0f;
    if (vec4Ok) {
        const int n4 = normalizedSize >> 2;
        const float4* r4 = reinterpret_cast<const float4*>(rRow);
        const float4* x4 = reinterpret_cast<const float4*>(xRow);
        float4* ro4 = reinterpret_cast<float4*>(roRow);
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 rv = r4[i];
            float4 xv = x4[i];
            float4 sum = make_float4(rv.x + xv.x, rv.y + xv.y, rv.z + xv.z, rv.w + xv.w);
            ro4[i] = sum;
            localSq = fmaf(sum.x, sum.x, fmaf(sum.y, sum.y, fmaf(sum.z, sum.z, fmaf(sum.w, sum.w, localSq))));
        }
    } else {
        for (int i = tid; i < normalizedSize; i += blockDim.x) {
            float sum = rRow[i] + xRow[i];
            roRow[i] = sum;
            localSq = fmaf(sum, sum, localSq);
        }
    }

    localSq = sd_warp_reduce_sum(localSq);
    if (lane == 0) warpSums[warpId] = localSq;
    __syncthreads();

    float totalSq = 0.0f;
    if (warpId == 0) {
        totalSq = (lane < 8) ? warpSums[lane] : 0.0f;
        totalSq = sd_warp_reduce_sum(totalSq);
        if (lane == 0) {
            float rms = sqrtf(totalSq / (float)normalizedSize + epsilon);
            warpSums[0] = 1.0f / rms;
            if (saveRms != 0) saveRms[row] = rms;
        }
    }
    __syncthreads();

    const float invRms = warpSums[0];
    if (vec4Ok) {
        const int n4 = normalizedSize >> 2;
        const float4* ro4 = reinterpret_cast<const float4*>(roRow);
        const float4* g4 = reinterpret_cast<const float4*>(gamma);
        float4* no4 = reinterpret_cast<float4*>(noRow);
        for (int i = tid; i < n4; i += blockDim.x) {
            float4 rv = ro4[i];
            float4 gv = g4[i];
            no4[i] = make_float4(
                rv.x * invRms * gv.x,
                rv.y * invRms * gv.y,
                rv.z * invRms * gv.z,
                rv.w * invRms * gv.w);
        }
    } else {
        for (int i = tid; i < normalizedSize; i += blockDim.x) {
            noRow[i] = roRow[i] * invRms * gamma[i];
        }
    }
}

// ===========================================================================
// 6. Vectorized SwiGLU Decode Kernels
//   - cuda_swiglu_decode_vec4: interleaved [outerSize, 2 * halfDim] -> [outerSize, halfDim]
//       out = value * silu(gate) where value = input[..., :halfDim], gate = input[..., halfDim:]
//   - cuda_swiglu_split_decode: separate gate & up buffers of length totalElements
//       out[i] = silu(gate[i]) * up[i]
// ===========================================================================
__device__ __forceinline__ float sd_silu(float g) {
    return g / (1.0f + expf(-g));
}

extern ""C"" __global__ __launch_bounds__(256) void cuda_swiglu_decode_vec4(
    const float* __restrict__ input,
    float* __restrict__ output,
    int outerSize,
    int halfDim)
{
    const int halfDim4 = halfDim >> 2;
    const long long total4 = (long long)outerSize * halfDim4;
    const long long idx4 = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= total4) return;

    const int outer = (int)(idx4 / halfDim4);
    const int d4 = (int)(idx4 % halfDim4);
    const int fullDim4 = halfDim4 << 1;

    const float4* in4 = reinterpret_cast<const float4*>(input);
    float4* out4 = reinterpret_cast<float4*>(output);

    float4 val = in4[(long long)outer * fullDim4 + d4];
    float4 gate = in4[(long long)outer * fullDim4 + halfDim4 + d4];

    out4[idx4] = make_float4(
        val.x * sd_silu(gate.x),
        val.y * sd_silu(gate.y),
        val.z * sd_silu(gate.z),
        val.w * sd_silu(gate.w));
}

extern ""C"" __global__ __launch_bounds__(256) void cuda_swiglu_split_decode(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ output,
    int totalElements)
{
    const bool vec4Ok = ((totalElements & 3) == 0)
        && ((((unsigned long long)gate | (unsigned long long)up | (unsigned long long)output) & 15ULL) == 0ULL);

    if (vec4Ok) {
        const int total4 = totalElements >> 2;
        const int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= total4) return;
        float4 g = reinterpret_cast<const float4*>(gate)[idx4];
        float4 u = reinterpret_cast<const float4*>(up)[idx4];
        reinterpret_cast<float4*>(output)[idx4] = make_float4(
            sd_silu(g.x) * u.x,
            sd_silu(g.y) * u.y,
            sd_silu(g.z) * u.z,
            sd_silu(g.w) * u.w);
    } else {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= totalElements) return;
        output[idx] = sd_silu(gate[idx]) * up[idx];
    }
}
";
    }
}
