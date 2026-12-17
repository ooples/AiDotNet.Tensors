// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Fused on-the-fly INT4/INT8 weight-only dequantization + warp-specialized decode GEMV CUDA kernels
// for low-batch (M <= 4) autoregressive serving:
//   - cuda_gemv_w8a32_per_row : W8A32 NT decode GEMV with per-row FP32/FP16 scales (uint32 4-weight loads)
//   - cuda_gemv_w8a32_group   : W8A32 NT decode GEMV with group-wise FP32/FP16 scales & optional zero-points
//   - cuda_gemv_w4a32_group   : W4A32 NT decode GEMV with packed 4-bit nibbles (uint32 8-weight loads),
//                               signed/unsigned int4, group-wise FP32/FP16 scales & optional zero-points
//   - cuda_gemv_w8a32_nn      : W8A32 NN split-K decode GEMV matching DequantGemmInt8 contract
//   - cuda_gemv_w4a32_nn      : W4A32 NN split-K decode GEMV matching DequantGemmInt4 contract

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels
{
    /// <summary>
    /// CUDA NVRTC kernels for fused on-the-fly INT8 and INT4 weight-only dequant-GEMV
    /// (<c>W8A32</c> / <c>W4A32</c>) optimized for low-batch (<c>M &lt;= 4</c>) serving decode.
    /// All kernels dequantize directly in registers with zero intermediate weight buffers
    /// and zero scratch allocations (CUDA-graph-capture safe).
    /// </summary>
    internal static class CudaQuantizedGemvKernels
    {
        public static string[] GetKernelNames() => new[]
        {
            "cuda_gemv_w8a32_per_row",
            "cuda_gemv_w8a32_group",
            "cuda_gemv_w4a32_group",
            "cuda_gemv_w8a32_nn",
            "cuda_gemv_w4a32_nn"
        };

        public static string GetSource() => @"
// ===========================================================================
// Shared warp-reduction, IEEE-754 FP16->FP32, and nibble-unpacking helpers
// ===========================================================================
__device__ __forceinline__ float qgemv_warp_reduce_sum(float val) {
    val += __shfl_down_sync(0xffffffffu, val, 16);
    val += __shfl_down_sync(0xffffffffu, val, 8);
    val += __shfl_down_sync(0xffffffffu, val, 4);
    val += __shfl_down_sync(0xffffffffu, val, 2);
    val += __shfl_down_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ float qgemv_fp16_to_fp32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    int exp = (int)((h >> 10) & 0x1Fu);
    unsigned int mant = (unsigned int)(h & 0x03FFu);
    if (exp == 0) {
        if (mant == 0u) return __uint_as_float(sign);
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            exp--;
        }
        exp++;
        mant &= ~0x0400u;
        unsigned int bits = sign | ((unsigned int)(exp + 112) << 23) | (mant << 13);
        return __uint_as_float(bits);
    }
    if (exp == 31) {
        unsigned int bits = sign | 0x7F800000u | (mant << 13);
        return __uint_as_float(bits);
    }
    unsigned int bits = sign | ((unsigned int)(exp + 112) << 23) | (mant << 13);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float qgemv_load_scale(const void* scales, long long idx, int scalesAreFp16) {
    if (scalesAreFp16) {
        return qgemv_fp16_to_fp32(reinterpret_cast<const unsigned short*>(scales)[idx]);
    }
    return reinterpret_cast<const float*>(scales)[idx];
}

__device__ __forceinline__ float qgemv_unpack_nibble(unsigned int packed, int shift, int isSigned) {
    unsigned int nib = (packed >> shift) & 0xFu;
    if (isSigned) {
        int val = (int)(nib & 0x7u) - (int)(nib & 0x8u);
        return (float)val;
    }
    return (float)nib;
}

// ===========================================================================
// 1. W8A32 Per-Row NT Decode GEMV:
//    C[M, N] = alpha * (A[M, K] @ (W[N, K] * scales[N])^T) + beta * C[M, N]
//    4 warps per block (128 threads), 1 warp per output row n.
//    Coalesced uint32 (4 x int8) weight loads + float4 activation loads, reused
//    across all M <= 4 batch rows, with scale applied once after warp reduction.
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(128) void cuda_gemv_w8a32_per_row(
    const float* __restrict__ A,
    const signed char* __restrict__ W,
    const void* __restrict__ scales,
    float* __restrict__ C,
    int M, int N, int K,
    int scalesAreFp16,
    float alpha, float beta)
{
    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warpId;
    if (n >= N) return;

    const signed char* wRow = W + (long long)n * K;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const bool vec4Ok = ((K & 3) == 0)
        && (((unsigned long long)A & 15ULL) == 0ULL)
        && (((unsigned long long)W & 3ULL) == 0ULL);

    if (vec4Ok) {
        const int K4 = K >> 2;
        const unsigned int* wRowU32 = reinterpret_cast<const unsigned int*>(wRow);
        const float4* a0 = reinterpret_cast<const float4*>(A);
        const float4* a1 = (M > 1) ? reinterpret_cast<const float4*>(A + K) : a0;
        const float4* a2 = (M > 2) ? reinterpret_cast<const float4*>(A + (long long)2 * K) : a0;
        const float4* a3 = (M > 3) ? reinterpret_cast<const float4*>(A + (long long)3 * K) : a0;

        for (int k4 = lane; k4 < K4; k4 += 32) {
            unsigned int packed = wRowU32[k4];
            float w0 = (float)(signed char)(packed & 0xFFu);
            float w1 = (float)(signed char)((packed >> 8) & 0xFFu);
            float w2 = (float)(signed char)((packed >> 16) & 0xFFu);
            float w3 = (float)(signed char)((packed >> 24) & 0xFFu);

            float4 v0 = a0[k4];
            acc0 = fmaf(v0.x, w0, fmaf(v0.y, w1, fmaf(v0.z, w2, fmaf(v0.w, w3, acc0))));
            if (M > 1) {
                float4 v1 = a1[k4];
                acc1 = fmaf(v1.x, w0, fmaf(v1.y, w1, fmaf(v1.z, w2, fmaf(v1.w, w3, acc1))));
            }
            if (M > 2) {
                float4 v2 = a2[k4];
                acc2 = fmaf(v2.x, w0, fmaf(v2.y, w1, fmaf(v2.z, w2, fmaf(v2.w, w3, acc2))));
            }
            if (M > 3) {
                float4 v3 = a3[k4];
                acc3 = fmaf(v3.x, w0, fmaf(v3.y, w1, fmaf(v3.z, w2, fmaf(v3.w, w3, acc3))));
            }
        }
    } else {
        const float* a0 = A;
        const float* a1 = (M > 1) ? (A + K) : a0;
        const float* a2 = (M > 2) ? (A + (long long)2 * K) : a0;
        const float* a3 = (M > 3) ? (A + (long long)3 * K) : a0;

        for (int k = lane; k < K; k += 32) {
            float wv = (float)wRow[k];
            acc0 = fmaf(a0[k], wv, acc0);
            if (M > 1) acc1 = fmaf(a1[k], wv, acc1);
            if (M > 2) acc2 = fmaf(a2[k], wv, acc2);
            if (M > 3) acc3 = fmaf(a3[k], wv, acc3);
        }
    }

    acc0 = qgemv_warp_reduce_sum(acc0);
    if (M > 1) acc1 = qgemv_warp_reduce_sum(acc1);
    if (M > 2) acc2 = qgemv_warp_reduce_sum(acc2);
    if (M > 3) acc3 = qgemv_warp_reduce_sum(acc3);

    if (lane == 0) {
        float rowScale = alpha * qgemv_load_scale(scales, (long long)n, scalesAreFp16);
        if (beta == 0.0f) {
            C[n] = rowScale * acc0;
            if (M > 1) C[(long long)N + n] = rowScale * acc1;
            if (M > 2) C[(long long)2 * N + n] = rowScale * acc2;
            if (M > 3) C[(long long)3 * N + n] = rowScale * acc3;
        } else {
            C[n] = fmaf(rowScale, acc0, beta * C[n]);
            if (M > 1) C[(long long)N + n] = fmaf(rowScale, acc1, beta * C[(long long)N + n]);
            if (M > 2) C[(long long)2 * N + n] = fmaf(rowScale, acc2, beta * C[(long long)2 * N + n]);
            if (M > 3) C[(long long)3 * N + n] = fmaf(rowScale, acc3, beta * C[(long long)3 * N + n]);
        }
    }
}

// ===========================================================================
// 2. W8A32 Group-Wise NT Decode GEMV:
//    C[M, N] = alpha * (A[M, K] @ dequant(W[N, K])^T) + beta * C[M, N]
//    scales (and optional zeroPoints) have shape [N, groupsPerRow], where
//    groupsPerRow = (K + groupSize - 1) / groupSize.
//    dequant(q) = ((float)q - zp) * scale (zp = 0 when zeroPoints == nullptr).
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(128) void cuda_gemv_w8a32_group(
    const float* __restrict__ A,
    const signed char* __restrict__ W,
    const void* __restrict__ scales,
    const void* __restrict__ zeroPoints,
    float* __restrict__ C,
    int M, int N, int K,
    int groupSize,
    int scalesAreFp16,
    float alpha, float beta)
{
    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warpId;
    if (n >= N || K <= 0 || groupSize <= 0) return;

    const int groupsPerRow = 1 + (K - 1) / groupSize;
    const long long scaleRowBase = (long long)n * groupsPerRow;
    const signed char* wRow = W + (long long)n * K;
    const bool hasZp = (zeroPoints != 0);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const bool vec4Ok = ((K & 3) == 0)
        && ((groupSize & 3) == 0)
        && (((unsigned long long)A & 15ULL) == 0ULL)
        && (((unsigned long long)W & 3ULL) == 0ULL);

    if (vec4Ok) {
        const int K4 = K >> 2;
        const unsigned int* wRowU32 = reinterpret_cast<const unsigned int*>(wRow);
        const float4* a0 = reinterpret_cast<const float4*>(A);
        const float4* a1 = (M > 1) ? reinterpret_cast<const float4*>(A + K) : a0;
        const float4* a2 = (M > 2) ? reinterpret_cast<const float4*>(A + (long long)2 * K) : a0;
        const float4* a3 = (M > 3) ? reinterpret_cast<const float4*>(A + (long long)3 * K) : a0;

        for (int k4 = lane; k4 < K4; k4 += 32) {
            unsigned int packed = wRowU32[k4];
            long long sIdx = scaleRowBase + ((k4 << 2) / groupSize);
            float sc = qgemv_load_scale(scales, sIdx, scalesAreFp16);
            float zp = hasZp ? qgemv_load_scale(zeroPoints, sIdx, scalesAreFp16) : 0.0f;

            float w0 = (float)(signed char)(packed & 0xFFu) - zp;
            float w1 = (float)(signed char)((packed >> 8) & 0xFFu) - zp;
            float w2 = (float)(signed char)((packed >> 16) & 0xFFu) - zp;
            float w3 = (float)(signed char)((packed >> 24) & 0xFFu) - zp;

            float4 v0 = a0[k4];
            float d0 = fmaf(v0.x, w0, fmaf(v0.y, w1, fmaf(v0.z, w2, v0.w * w3)));
            acc0 = fmaf(d0, sc, acc0);

            if (M > 1) {
                float4 v1 = a1[k4];
                float d1 = fmaf(v1.x, w0, fmaf(v1.y, w1, fmaf(v1.z, w2, v1.w * w3)));
                acc1 = fmaf(d1, sc, acc1);
            }
            if (M > 2) {
                float4 v2 = a2[k4];
                float d2 = fmaf(v2.x, w0, fmaf(v2.y, w1, fmaf(v2.z, w2, v2.w * w3)));
                acc2 = fmaf(d2, sc, acc2);
            }
            if (M > 3) {
                float4 v3 = a3[k4];
                float d3 = fmaf(v3.x, w0, fmaf(v3.y, w1, fmaf(v3.z, w2, v3.w * w3)));
                acc3 = fmaf(d3, sc, acc3);
            }
        }
    } else {
        const float* a0 = A;
        const float* a1 = (M > 1) ? (A + K) : a0;
        const float* a2 = (M > 2) ? (A + (long long)2 * K) : a0;
        const float* a3 = (M > 3) ? (A + (long long)3 * K) : a0;

        for (int k = lane; k < K; k += 32) {
            long long sIdx = scaleRowBase + (k / groupSize);
            float sc = qgemv_load_scale(scales, sIdx, scalesAreFp16);
            float zp = hasZp ? qgemv_load_scale(zeroPoints, sIdx, scalesAreFp16) : 0.0f;
            float wv = ((float)wRow[k] - zp) * sc;
            acc0 = fmaf(a0[k], wv, acc0);
            if (M > 1) acc1 = fmaf(a1[k], wv, acc1);
            if (M > 2) acc2 = fmaf(a2[k], wv, acc2);
            if (M > 3) acc3 = fmaf(a3[k], wv, acc3);
        }
    }

    acc0 = qgemv_warp_reduce_sum(acc0);
    if (M > 1) acc1 = qgemv_warp_reduce_sum(acc1);
    if (M > 2) acc2 = qgemv_warp_reduce_sum(acc2);
    if (M > 3) acc3 = qgemv_warp_reduce_sum(acc3);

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
// 3. W4A32 Group-Wise NT Decode GEMV:
//    C[M, N] = alpha * (A[M, K] @ dequant(W_packed[N, ceil(K/2)])^T) + beta * C[M, N]
//    Packed 4-bit nibbles: low nibble = even k, high nibble = odd k.
//    When (K % 8 == 0 && groupSize % 8 == 0), reads uint32 = 8 INT4 weights per
//    coalesced 32-bit load (256 weights per warp transaction) + 2 x float4 activations.
//    Supports signed two's-complement [-8, 7] (isSigned != 0) and unsigned [0, 15]
//    (isSigned == 0), FP32/FP16 scales, and optional per-group zero-points.
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(128) void cuda_gemv_w4a32_group(
    const float* __restrict__ A,
    const unsigned char* __restrict__ W,
    const void* __restrict__ scales,
    const void* __restrict__ zeroPoints,
    float* __restrict__ C,
    int M, int N, int K,
    int groupSize,
    int isSigned,
    int scalesAreFp16,
    float alpha, float beta)
{
    const int warpId = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warpId;
    if (n >= N || K <= 0 || groupSize <= 0) return;

    const int groupsPerRow = 1 + (K - 1) / groupSize;
    const long long scaleRowBase = (long long)n * groupsPerRow;
    const long long packedRowBytes = ((long long)K + 1LL) >> 1;
    const unsigned char* wRow = W + (long long)n * packedRowBytes;
    const bool hasZp = (zeroPoints != 0);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    const bool vec8Ok = ((K & 7) == 0)
        && ((groupSize & 7) == 0)
        && (((unsigned long long)A & 15ULL) == 0ULL)
        && (((unsigned long long)W & 3ULL) == 0ULL);

    if (vec8Ok) {
        const int K8 = K >> 3;
        const unsigned int* wRowU32 = reinterpret_cast<const unsigned int*>(wRow);
        const float4* a0 = reinterpret_cast<const float4*>(A);
        const float4* a1 = (M > 1) ? reinterpret_cast<const float4*>(A + K) : a0;
        const float4* a2 = (M > 2) ? reinterpret_cast<const float4*>(A + (long long)2 * K) : a0;
        const float4* a3 = (M > 3) ? reinterpret_cast<const float4*>(A + (long long)3 * K) : a0;

        for (int k8 = lane; k8 < K8; k8 += 32) {
            unsigned int packed = wRowU32[k8];
            long long sIdx = scaleRowBase + ((k8 << 3) / groupSize);
            float sc = qgemv_load_scale(scales, sIdx, scalesAreFp16);
            float zp = hasZp ? qgemv_load_scale(zeroPoints, sIdx, scalesAreFp16) : 0.0f;

            float w0 = qgemv_unpack_nibble(packed, 0, isSigned) - zp;
            float w1 = qgemv_unpack_nibble(packed, 4, isSigned) - zp;
            float w2 = qgemv_unpack_nibble(packed, 8, isSigned) - zp;
            float w3 = qgemv_unpack_nibble(packed, 12, isSigned) - zp;
            float w4 = qgemv_unpack_nibble(packed, 16, isSigned) - zp;
            float w5 = qgemv_unpack_nibble(packed, 20, isSigned) - zp;
            float w6 = qgemv_unpack_nibble(packed, 24, isSigned) - zp;
            float w7 = qgemv_unpack_nibble(packed, 28, isSigned) - zp;

            int k4 = k8 << 1;
            float4 v0a = a0[k4];
            float4 v0b = a0[k4 + 1];
            float d0 = fmaf(v0a.x, w0, fmaf(v0a.y, w1, fmaf(v0a.z, w2, fmaf(v0a.w, w3,
                       fmaf(v0b.x, w4, fmaf(v0b.y, w5, fmaf(v0b.z, w6, v0b.w * w7)))))));
            acc0 = fmaf(d0, sc, acc0);

            if (M > 1) {
                float4 v1a = a1[k4];
                float4 v1b = a1[k4 + 1];
                float d1 = fmaf(v1a.x, w0, fmaf(v1a.y, w1, fmaf(v1a.z, w2, fmaf(v1a.w, w3,
                           fmaf(v1b.x, w4, fmaf(v1b.y, w5, fmaf(v1b.z, w6, v1b.w * w7)))))));
                acc1 = fmaf(d1, sc, acc1);
            }
            if (M > 2) {
                float4 v2a = a2[k4];
                float4 v2b = a2[k4 + 1];
                float d2 = fmaf(v2a.x, w0, fmaf(v2a.y, w1, fmaf(v2a.z, w2, fmaf(v2a.w, w3,
                           fmaf(v2b.x, w4, fmaf(v2b.y, w5, fmaf(v2b.z, w6, v2b.w * w7)))))));
                acc2 = fmaf(d2, sc, acc2);
            }
            if (M > 3) {
                float4 v3a = a3[k4];
                float4 v3b = a3[k4 + 1];
                float d3 = fmaf(v3a.x, w0, fmaf(v3a.y, w1, fmaf(v3a.z, w2, fmaf(v3a.w, w3,
                           fmaf(v3b.x, w4, fmaf(v3b.y, w5, fmaf(v3b.z, w6, v3b.w * w7)))))));
                acc3 = fmaf(d3, sc, acc3);
            }
        }
    } else {
        const float* a0 = A;
        const float* a1 = (M > 1) ? (A + K) : a0;
        const float* a2 = (M > 2) ? (A + (long long)2 * K) : a0;
        const float* a3 = (M > 3) ? (A + (long long)3 * K) : a0;

        for (int k = lane; k < K; k += 32) {
            unsigned char b = wRow[k >> 1];
            unsigned int nib = (k & 1) ? ((unsigned int)(b >> 4) & 0xFu) : ((unsigned int)b & 0xFu);
            float qf = isSigned ? (float)((int)(nib & 0x7u) - (int)(nib & 0x8u)) : (float)nib;
            long long sIdx = scaleRowBase + (k / groupSize);
            float sc = qgemv_load_scale(scales, sIdx, scalesAreFp16);
            float zp = hasZp ? qgemv_load_scale(zeroPoints, sIdx, scalesAreFp16) : 0.0f;
            float wv = (qf - zp) * sc;
            acc0 = fmaf(a0[k], wv, acc0);
            if (M > 1) acc1 = fmaf(a1[k], wv, acc1);
            if (M > 2) acc2 = fmaf(a2[k], wv, acc2);
            if (M > 3) acc3 = fmaf(a3[k], wv, acc3);
        }
    }

    acc0 = qgemv_warp_reduce_sum(acc0);
    if (M > 1) acc1 = qgemv_warp_reduce_sum(acc1);
    if (M > 2) acc2 = qgemv_warp_reduce_sum(acc2);
    if (M > 3) acc3 = qgemv_warp_reduce_sum(acc3);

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
// 4. W8A32 NN Split-K Decode GEMV (auto-dispatched from CudaBackend.DequantGemmInt8):
//    C[M, N] = A[M, K] @ dequant(W[K, N]) for 1 <= M <= 4.
//    Block is (32, 8) = 256 threads: 32 coalesced lanes along N, 8 warps split K,
//    reusing each dequantized weight across all M <= 4 batch rows.
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void cuda_gemv_w8a32_nn(
    const float* __restrict__ act,
    const signed char* __restrict__ w,
    const float* __restrict__ scales,
    float* __restrict__ outbuf,
    int M, int K, int N,
    int groupSize, int scaleCount)
{
    __shared__ float smem[8][32];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int j = blockIdx.x * 32 + tx;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (j < N) {
        if (scaleCount == 1) {
            for (int k = ty; k < K; k += 8) {
                float wv = (float)w[(long long)k * N + j];
                acc0 = fmaf(act[k], wv, acc0);
                if (M > 1) acc1 = fmaf(act[(long long)K + k], wv, acc1);
                if (M > 2) acc2 = fmaf(act[(long long)2 * K + k], wv, acc2);
                if (M > 3) acc3 = fmaf(act[(long long)3 * K + k], wv, acc3);
            }
        } else {
            for (int k = ty; k < K; k += 8) {
                long long flat = (long long)k * N + j;
                float wv = (float)w[flat] * scales[flat / groupSize];
                acc0 = fmaf(act[k], wv, acc0);
                if (M > 1) acc1 = fmaf(act[(long long)K + k], wv, acc1);
                if (M > 2) acc2 = fmaf(act[(long long)2 * K + k], wv, acc2);
                if (M > 3) acc3 = fmaf(act[(long long)3 * K + k], wv, acc3);
            }
        }
    }

    const float outScale = (scaleCount == 1) ? scales[0] : 1.0f;

    smem[ty][tx] = acc0;
    __syncthreads();
    if (ty == 0 && j < N) {
        float sum0 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                   + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        outbuf[j] = sum0 * outScale;
    }

    if (M > 1) {
        __syncthreads();
        smem[ty][tx] = acc1;
        __syncthreads();
        if (ty == 0 && j < N) {
            float sum1 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long long)N + j] = sum1 * outScale;
        }
    }

    if (M > 2) {
        __syncthreads();
        smem[ty][tx] = acc2;
        __syncthreads();
        if (ty == 0 && j < N) {
            float sum2 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long long)2 * N + j] = sum2 * outScale;
        }
    }

    if (M > 3) {
        __syncthreads();
        smem[ty][tx] = acc3;
        __syncthreads();
        if (ty == 0 && j < N) {
            float sum3 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long long)3 * N + j] = sum3 * outScale;
        }
    }
}

// ===========================================================================
// 5. W4A32 NN Split-K Decode GEMV (auto-dispatched from CudaBackend.DequantGemmInt4):
//    C[M, N] = A[M, K] @ dequant(W_packed[K, N]) for 1 <= M <= 4.
//    2 signed nibbles/byte, low nibble even, matching dequant_gemm_int4 contract.
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void cuda_gemv_w4a32_nn(
    const float* __restrict__ act,
    const unsigned char* __restrict__ w,
    const float* __restrict__ scales,
    float* __restrict__ outbuf,
    int M, int K, int N,
    int groupSize, int scaleCount)
{
    __shared__ float smem[8][32];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int j = blockIdx.x * 32 + tx;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (j < N) {
        if (scaleCount == 1) {
            for (int k = ty; k < K; k += 8) {
                long long flat = (long long)k * N + j;
                unsigned char b = w[flat >> 1];
                int nib = (flat & 1LL) ? ((b >> 4) & 0xF) : (b & 0xF);
                float wv = (float)((nib & 0x7) - (nib & 0x8));
                acc0 = fmaf(act[k], wv, acc0);
                if (M > 1) acc1 = fmaf(act[(long long)K + k], wv, acc1);
                if (M > 2) acc2 = fmaf(act[(long long)2 * K + k], wv, acc2);
                if (M > 3) acc3 = fmaf(act[(long long)3 * K + k], wv, acc3);
            }
        } else {
            for (int k = ty; k < K; k += 8) {
                long long flat = (long long)k * N + j;
                unsigned char b = w[flat >> 1];
                int nib = (flat & 1LL) ? ((b >> 4) & 0xF) : (b & 0xF);
                float wv = (float)((nib & 0x7) - (nib & 0x8)) * scales[flat / groupSize];
                acc0 = fmaf(act[k], wv, acc0);
                if (M > 1) acc1 = fmaf(act[(long long)K + k], wv, acc1);
                if (M > 2) acc2 = fmaf(act[(long long)2 * K + k], wv, acc2);
                if (M > 3) acc3 = fmaf(act[(long long)3 * K + k], wv, acc3);
            }
        }
    }

    const float outScale = (scaleCount == 1) ? scales[0] : 1.0f;

    smem[ty][tx] = acc0;
    __syncthreads();
    if (ty == 0 && j < N) {
        float sum0 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                   + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        outbuf[j] = sum0 * outScale;
    }

    if (M > 1) {
        __syncthreads();
        smem[ty][tx] = acc1;
        __syncthreads();
        if (ty == 0 && j < N) {
            float sum1 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long long)N + j] = sum1 * outScale;
        }
    }

    if (M > 2) {
        __syncthreads();
        smem[ty][tx] = acc2;
        __syncthreads();
        if (ty == 0 && j < N) {
            float sum2 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long long)2 * N + j] = sum2 * outScale;
        }
    }

    if (M > 3) {
        __syncthreads();
        smem[ty][tx] = acc3;
        __syncthreads();
        if (ty == 0 && j < N) {
            float sum3 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long long)3 * N + j] = sum3 * outScale;
        }
    }
}
";
    }
}
