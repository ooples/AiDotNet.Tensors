// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Fused on-the-fly INT4/INT8 weight-only dequantization + decode GEMV OpenCL C kernels
// for low-batch (M <= 4) autoregressive serving.

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels
{
    /// <summary>
    /// Portable OpenCL C kernels for fused on-the-fly INT8 and INT4 weight-only dequant-GEMV
    /// (<c>W8A32</c> / <c>W4A32</c>) optimized for low-batch (<c>M &lt;= 4</c>) serving decode.
    /// </summary>
    internal static class OpenClQuantizedGemvKernels
    {
        public static string[] GetKernelNames() => new[]
        {
            "ocl_gemv_w8a32_per_row",
            "ocl_gemv_w8a32_group",
            "ocl_gemv_w4a32_group",
            "ocl_gemv_w8a32_nn",
            "ocl_gemv_w4a32_nn"
        };

        public static string GetSource() => @"
inline float ocl_qgemv_fp16_to_fp32(ushort h) {
    uint sign = ((uint)(h & 0x8000u)) << 16;
    int expBits = (int)((h >> 10) & 0x1Fu);
    uint mant = (uint)(h & 0x03FFu);
    if (expBits == 0) {
        if (mant == 0u) return as_float(sign);
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            expBits--;
        }
        expBits++;
        mant &= ~0x0400u;
        return as_float(sign | ((uint)(expBits + 112) << 23) | (mant << 13));
    }
    if (expBits == 31) {
        return as_float(sign | 0x7F800000u | (mant << 13));
    }
    return as_float(sign | ((uint)(expBits + 112) << 23) | (mant << 13));
}

inline float ocl_qgemv_load_scale(__global const uchar* scales, long idx, int scalesAreFp16) {
    if (scalesAreFp16 != 0) {
        __global const ushort* s16 = (__global const ushort*)scales;
        return ocl_qgemv_fp16_to_fp32(s16[idx]);
    }
    __global const float* s32 = (__global const float*)scales;
    return s32[idx];
}

__kernel void ocl_gemv_w8a32_per_row(
    __global const float* restrict A,
    __global const char* restrict W,
    __global const uchar* restrict scales,
    __global float* restrict C,
    const int M, const int N, const int K,
    const int scalesAreFp16,
    const float alpha, const float beta)
{
    __local float sRed[4][32];
    const int tid = (int)get_local_id(0);
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int n = (int)get_group_id(0) * 4 + sg;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (n < N) {
        const long wBase = (long)n * (long)K;
        for (int k = lane; k < K; k += 32) {
            float wv = (float)W[wBase + k];
            acc0 = fma(A[k], wv, acc0);
            if (M > 1) acc1 = fma(A[(long)K + k], wv, acc1);
            if (M > 2) acc2 = fma(A[(long)2 * K + k], wv, acc2);
            if (M > 3) acc3 = fma(A[(long)3 * K + k], wv, acc3);
        }
    }

    float rowScale = (n < N) ? (alpha * ocl_qgemv_load_scale(scales, (long)n, scalesAreFp16)) : 0.0f;

    sRed[sg][lane] = acc0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && n < N) {
        C[n] = (beta == 0.0f) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], beta * C[n]);
    }

    if (M > 1) {
        sRed[sg][lane] = acc1;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)N + n;
            C[idx] = (beta == 0.0f) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 2) {
        sRed[sg][lane] = acc2;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)2 * N + n;
            C[idx] = (beta == 0.0f) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 3) {
        sRed[sg][lane] = acc3;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)3 * N + n;
            C[idx] = (beta == 0.0f) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], beta * C[idx]);
        }
    }
}

__kernel void ocl_gemv_w8a32_group(
    __global const float* restrict A,
    __global const char* restrict W,
    __global const uchar* restrict scales,
    __global const uchar* restrict zeroPoints,
    __global float* restrict C,
    const int M, const int N, const int K,
    const int groupSize,
    const int hasZeroPoints,
    const int scalesAreFp16,
    const float alpha, const float beta)
{
    __local float sRed[4][32];
    const int tid = (int)get_local_id(0);
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int n = (int)get_group_id(0) * 4 + sg;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (n < N && K > 0 && groupSize > 0) {
        const int groupsPerRow = 1 + (K - 1) / groupSize;
        const long scaleRowBase = (long)n * (long)groupsPerRow;
        const long wBase = (long)n * (long)K;
        for (int k = lane; k < K; k += 32) {
            long sIdx = scaleRowBase + (long)(k / groupSize);
            float sc = ocl_qgemv_load_scale(scales, sIdx, scalesAreFp16);
            float zp = (hasZeroPoints != 0) ? ocl_qgemv_load_scale(zeroPoints, sIdx, scalesAreFp16) : 0.0f;
            float wv = ((float)W[wBase + k] - zp) * sc;
            acc0 = fma(A[k], wv, acc0);
            if (M > 1) acc1 = fma(A[(long)K + k], wv, acc1);
            if (M > 2) acc2 = fma(A[(long)2 * K + k], wv, acc2);
            if (M > 3) acc3 = fma(A[(long)3 * K + k], wv, acc3);
        }
    }

    sRed[sg][lane] = acc0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && n < N) {
        C[n] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[n]);
    }

    if (M > 1) {
        sRed[sg][lane] = acc1;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 2) {
        sRed[sg][lane] = acc2;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)2 * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 3) {
        sRed[sg][lane] = acc3;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)3 * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }
}

__kernel void ocl_gemv_w4a32_group(
    __global const float* restrict A,
    __global const uchar* restrict W,
    __global const uchar* restrict scales,
    __global const uchar* restrict zeroPoints,
    __global float* restrict C,
    const int M, const int N, const int K,
    const int groupSize,
    const int isSigned,
    const int hasZeroPoints,
    const int scalesAreFp16,
    const float alpha, const float beta)
{
    __local float sRed[4][32];
    const int tid = (int)get_local_id(0);
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int n = (int)get_group_id(0) * 4 + sg;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (n < N && K > 0 && groupSize > 0) {
        const int groupsPerRow = 1 + (K - 1) / groupSize;
        const long scaleRowBase = (long)n * (long)groupsPerRow;
        const long packedRowBytes = ((long)K + 1L) >> 1;
        const long wBase = (long)n * packedRowBytes;
        for (int k = lane; k < K; k += 32) {
            uchar b = W[wBase + (k >> 1)];
            uint nib = (k & 1) ? (((uint)b >> 4) & 0xFu) : ((uint)b & 0xFu);
            float qf = (isSigned != 0) ? (float)((int)(nib & 0x7u) - (int)(nib & 0x8u)) : (float)nib;
            long sIdx = scaleRowBase + (long)(k / groupSize);
            float sc = ocl_qgemv_load_scale(scales, sIdx, scalesAreFp16);
            float zp = (hasZeroPoints != 0) ? ocl_qgemv_load_scale(zeroPoints, sIdx, scalesAreFp16) : 0.0f;
            float wv = (qf - zp) * sc;
            acc0 = fma(A[k], wv, acc0);
            if (M > 1) acc1 = fma(A[(long)K + k], wv, acc1);
            if (M > 2) acc2 = fma(A[(long)2 * K + k], wv, acc2);
            if (M > 3) acc3 = fma(A[(long)3 * K + k], wv, acc3);
        }
    }

    sRed[sg][lane] = acc0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && n < N) {
        C[n] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[n]);
    }

    if (M > 1) {
        sRed[sg][lane] = acc1;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 2) {
        sRed[sg][lane] = acc2;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)2 * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 3) {
        sRed[sg][lane] = acc3;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)3 * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }
}

__kernel void ocl_gemv_w8a32_nn(
    __global const float* restrict act,
    __global const char* restrict w,
    __global const float* restrict scales,
    __global float* restrict outbuf,
    const int M, const int K, const int N,
    const int groupSize, const int scaleCount)
{
    __local float smem[8][32];
    const int tx = (int)get_local_id(0);
    const int ty = (int)get_local_id(1);
    const int j = (int)get_group_id(0) * 32 + tx;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (j < N) {
        if (scaleCount == 1) {
            for (int k = ty; k < K; k += 8) {
                float wv = (float)w[(long)k * (long)N + j];
                acc0 = fma(act[k], wv, acc0);
                if (M > 1) acc1 = fma(act[(long)K + k], wv, acc1);
                if (M > 2) acc2 = fma(act[(long)2 * K + k], wv, acc2);
                if (M > 3) acc3 = fma(act[(long)3 * K + k], wv, acc3);
            }
        } else {
            for (int k = ty; k < K; k += 8) {
                long flat = (long)k * (long)N + j;
                float wv = (float)w[flat] * scales[flat / (long)groupSize];
                acc0 = fma(act[k], wv, acc0);
                if (M > 1) acc1 = fma(act[(long)K + k], wv, acc1);
                if (M > 2) acc2 = fma(act[(long)2 * K + k], wv, acc2);
                if (M > 3) acc3 = fma(act[(long)3 * K + k], wv, acc3);
            }
        }
    }

    const float outScale = (scaleCount == 1) ? scales[0] : 1.0f;

    smem[ty][tx] = acc0;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ty == 0 && j < N) {
        float sum0 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                   + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        outbuf[j] = sum0 * outScale;
    }

    if (M > 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        smem[ty][tx] = acc1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ty == 0 && j < N) {
            float sum1 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long)N + j] = sum1 * outScale;
        }
    }

    if (M > 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        smem[ty][tx] = acc2;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ty == 0 && j < N) {
            float sum2 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long)2 * N + j] = sum2 * outScale;
        }
    }

    if (M > 3) {
        barrier(CLK_LOCAL_MEM_FENCE);
        smem[ty][tx] = acc3;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ty == 0 && j < N) {
            float sum3 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long)3 * N + j] = sum3 * outScale;
        }
    }
}

__kernel void ocl_gemv_w4a32_nn(
    __global const float* restrict act,
    __global const uchar* restrict w,
    __global const float* restrict scales,
    __global float* restrict outbuf,
    const int M, const int K, const int N,
    const int groupSize, const int scaleCount)
{
    __local float smem[8][32];
    const int tx = (int)get_local_id(0);
    const int ty = (int)get_local_id(1);
    const int j = (int)get_group_id(0) * 32 + tx;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (j < N) {
        if (scaleCount == 1) {
            for (int k = ty; k < K; k += 8) {
                long flat = (long)k * (long)N + j;
                uchar b = w[flat >> 1];
                int nib = (flat & 1L) ? (((int)b >> 4) & 0xF) : ((int)b & 0xF);
                float wv = (float)((nib & 0x7) - (nib & 0x8));
                acc0 = fma(act[k], wv, acc0);
                if (M > 1) acc1 = fma(act[(long)K + k], wv, acc1);
                if (M > 2) acc2 = fma(act[(long)2 * K + k], wv, acc2);
                if (M > 3) acc3 = fma(act[(long)3 * K + k], wv, acc3);
            }
        } else {
            for (int k = ty; k < K; k += 8) {
                long flat = (long)k * (long)N + j;
                uchar b = w[flat >> 1];
                int nib = (flat & 1L) ? (((int)b >> 4) & 0xF) : ((int)b & 0xF);
                float wv = (float)((nib & 0x7) - (nib & 0x8)) * scales[flat / (long)groupSize];
                acc0 = fma(act[k], wv, acc0);
                if (M > 1) acc1 = fma(act[(long)K + k], wv, acc1);
                if (M > 2) acc2 = fma(act[(long)2 * K + k], wv, acc2);
                if (M > 3) acc3 = fma(act[(long)3 * K + k], wv, acc3);
            }
        }
    }

    const float outScale = (scaleCount == 1) ? scales[0] : 1.0f;

    smem[ty][tx] = acc0;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ty == 0 && j < N) {
        float sum0 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                   + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        outbuf[j] = sum0 * outScale;
    }

    if (M > 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        smem[ty][tx] = acc1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ty == 0 && j < N) {
            float sum1 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long)N + j] = sum1 * outScale;
        }
    }

    if (M > 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        smem[ty][tx] = acc2;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ty == 0 && j < N) {
            float sum2 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long)2 * N + j] = sum2 * outScale;
        }
    }

    if (M > 3) {
        barrier(CLK_LOCAL_MEM_FENCE);
        smem[ty][tx] = acc3;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ty == 0 && j < N) {
            float sum3 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[(long)3 * N + j] = sum3 * outScale;
        }
    }
}
";
    }
}
