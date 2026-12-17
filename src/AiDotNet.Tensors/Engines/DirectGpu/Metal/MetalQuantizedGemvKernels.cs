// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Metal Shading Language (MSL) fused on-the-fly INT4/INT8 weight-only dequant-GEMV kernels
// for low-batch (M <= 4) serving decode.

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

/// <summary>
/// Metal Shading Language kernels for fused on-the-fly INT8 and INT4 weight-only dequant-GEMV
/// (<c>W8A32</c> / <c>W4A32</c>) optimized for low-batch (<c>M &lt;= 4</c>) serving decode.
/// </summary>
internal static class MetalQuantizedGemvKernels
{
    public static string[] GetKernelNames() => new[]
    {
        "metal_gemv_w8a32_per_row",
        "metal_gemv_w8a32_group",
        "metal_gemv_w4a32_group",
        "metal_gemv_w8a32_nn",
        "metal_gemv_w4a32_nn"
    };

    public static string GetSource() => @"
#include <metal_stdlib>
using namespace metal;

inline float metal_qgemv_fp16_to_fp32(ushort h) {
    uint sign = (uint(h & 0x8000u)) << 16;
    int expBits = int((h >> 10) & 0x1Fu);
    uint mant = uint(h & 0x03FFu);
    if (expBits == 0) {
        if (mant == 0u) return as_type<float>(sign);
        while ((mant & 0x0400u) == 0u) {
            mant <<= 1;
            expBits--;
        }
        expBits++;
        mant &= ~0x0400u;
        return as_type<float>(sign | (uint(expBits + 112) << 23) | (mant << 13));
    }
    if (expBits == 31) {
        return as_type<float>(sign | 0x7F800000u | (mant << 13));
    }
    return as_type<float>(sign | (uint(expBits + 112) << 23) | (mant << 13));
}

inline float metal_qgemv_load_scale(device const uchar* scales, long idx, int scalesAreFp16) {
    if (scalesAreFp16 != 0) {
        device const ushort* s16 = reinterpret_cast<device const ushort*>(scales);
        return metal_qgemv_fp16_to_fp32(s16[idx]);
    }
    device const float* s32 = reinterpret_cast<device const float*>(scales);
    return s32[idx];
}

kernel void metal_gemv_w8a32_per_row(
    device const float* A [[buffer(0)]],
    device const char* W [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& N [[buffer(5)]],
    constant int& K [[buffer(6)]],
    constant int& scalesAreFp16 [[buffer(7)]],
    constant float& alpha [[buffer(8)]],
    constant float& beta [[buffer(9)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float sRed[4][32];
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const int n = int(gid) * 4 + int(sg);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (n < N) {
        const long wBase = long(n) * long(K);
        for (int k = int(lane); k < K; k += 32) {
            float wv = float(W[wBase + k]);
            acc0 = fma(A[k], wv, acc0);
            if (M > 1) acc1 = fma(A[long(K) + k], wv, acc1);
            if (M > 2) acc2 = fma(A[long(2) * K + k], wv, acc2);
            if (M > 3) acc3 = fma(A[long(3) * K + k], wv, acc3);
        }
    }

    float rowScale = (n < N) ? (alpha * metal_qgemv_load_scale(scales, long(n), scalesAreFp16)) : 0.0f;

    sRed[sg][lane] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 16; off > 0; off >>= 1) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u && n < N) {
        C[n] = (beta == 0.0f) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], beta * C[n]);
    }

    if (M > 1) {
        sRed[sg][lane] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(N) + n;
            C[idx] = (beta == 0.0f) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 2) {
        sRed[sg][lane] = acc2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(2) * N + n;
            C[idx] = (beta == 0.0f) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 3) {
        sRed[sg][lane] = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(3) * N + n;
            C[idx] = (beta == 0.0f) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], beta * C[idx]);
        }
    }
}

kernel void metal_gemv_w8a32_group(
    device const float* A [[buffer(0)]],
    device const char* W [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeroPoints [[buffer(3)]],
    device float* C [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    constant int& groupSize [[buffer(8)]],
    constant int& hasZeroPoints [[buffer(9)]],
    constant int& scalesAreFp16 [[buffer(10)]],
    constant float& alpha [[buffer(11)]],
    constant float& beta [[buffer(12)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float sRed[4][32];
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const int n = int(gid) * 4 + int(sg);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (n < N && K > 0 && groupSize > 0) {
        const int groupsPerRow = 1 + (K - 1) / groupSize;
        const long scaleRowBase = long(n) * long(groupsPerRow);
        const long wBase = long(n) * long(K);
        for (int k = int(lane); k < K; k += 32) {
            long sIdx = scaleRowBase + long(k / groupSize);
            float sc = metal_qgemv_load_scale(scales, sIdx, scalesAreFp16);
            float zp = (hasZeroPoints != 0) ? metal_qgemv_load_scale(zeroPoints, sIdx, scalesAreFp16) : 0.0f;
            float wv = (float(W[wBase + k]) - zp) * sc;
            acc0 = fma(A[k], wv, acc0);
            if (M > 1) acc1 = fma(A[long(K) + k], wv, acc1);
            if (M > 2) acc2 = fma(A[long(2) * K + k], wv, acc2);
            if (M > 3) acc3 = fma(A[long(3) * K + k], wv, acc3);
        }
    }

    sRed[sg][lane] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 16; off > 0; off >>= 1) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u && n < N) {
        C[n] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[n]);
    }

    if (M > 1) {
        sRed[sg][lane] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(N) + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 2) {
        sRed[sg][lane] = acc2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(2) * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 3) {
        sRed[sg][lane] = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(3) * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }
}

kernel void metal_gemv_w4a32_group(
    device const float* A [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* scales [[buffer(2)]],
    device const uchar* zeroPoints [[buffer(3)]],
    device float* C [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    constant int& groupSize [[buffer(8)]],
    constant int& isSigned [[buffer(9)]],
    constant int& hasZeroPoints [[buffer(10)]],
    constant int& scalesAreFp16 [[buffer(11)]],
    constant float& alpha [[buffer(12)]],
    constant float& beta [[buffer(13)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float sRed[4][32];
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const int n = int(gid) * 4 + int(sg);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (n < N && K > 0 && groupSize > 0) {
        const int groupsPerRow = 1 + (K - 1) / groupSize;
        const long scaleRowBase = long(n) * long(groupsPerRow);
        const long packedRowBytes = (long(K) + 1L) >> 1;
        const long wBase = long(n) * packedRowBytes;
        for (int k = int(lane); k < K; k += 32) {
            uchar b = W[wBase + (k >> 1)];
            uint nib = (k & 1) ? ((uint(b) >> 4) & 0xFu) : (uint(b) & 0xFu);
            float qf = (isSigned != 0) ? float(int(nib & 0x7u) - int(nib & 0x8u)) : float(nib);
            long sIdx = scaleRowBase + long(k / groupSize);
            float sc = metal_qgemv_load_scale(scales, sIdx, scalesAreFp16);
            float zp = (hasZeroPoints != 0) ? metal_qgemv_load_scale(zeroPoints, sIdx, scalesAreFp16) : 0.0f;
            float wv = (qf - zp) * sc;
            acc0 = fma(A[k], wv, acc0);
            if (M > 1) acc1 = fma(A[long(K) + k], wv, acc1);
            if (M > 2) acc2 = fma(A[long(2) * K + k], wv, acc2);
            if (M > 3) acc3 = fma(A[long(3) * K + k], wv, acc3);
        }
    }

    sRed[sg][lane] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 16; off > 0; off >>= 1) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u && n < N) {
        C[n] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[n]);
    }

    if (M > 1) {
        sRed[sg][lane] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(N) + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 2) {
        sRed[sg][lane] = acc2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(2) * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }

    if (M > 3) {
        sRed[sg][lane] = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(3) * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sRed[sg][0]) : fma(alpha, sRed[sg][0], beta * C[idx]);
        }
    }
}

kernel void metal_gemv_w8a32_nn(
    device const float* act [[buffer(0)]],
    device const char* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* outbuf [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& groupSize [[buffer(7)]],
    constant int& scaleCount [[buffer(8)]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]])
{
    threadgroup float smem[8][32];
    const uint tx = lid.x;
    const uint ty = lid.y;
    const int j = int(gid.x) * 32 + int(tx);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (j < N) {
        if (scaleCount == 1) {
            for (int k = int(ty); k < K; k += 8) {
                float wv = float(w[long(k) * long(N) + j]);
                acc0 = fma(act[k], wv, acc0);
                if (M > 1) acc1 = fma(act[long(K) + k], wv, acc1);
                if (M > 2) acc2 = fma(act[long(2) * K + k], wv, acc2);
                if (M > 3) acc3 = fma(act[long(3) * K + k], wv, acc3);
            }
        } else {
            for (int k = int(ty); k < K; k += 8) {
                long flat = long(k) * long(N) + j;
                float wv = float(w[flat]) * scales[flat / long(groupSize)];
                acc0 = fma(act[k], wv, acc0);
                if (M > 1) acc1 = fma(act[long(K) + k], wv, acc1);
                if (M > 2) acc2 = fma(act[long(2) * K + k], wv, acc2);
                if (M > 3) acc3 = fma(act[long(3) * K + k], wv, acc3);
            }
        }
    }

    const float outScale = (scaleCount == 1) ? scales[0] : 1.0f;

    smem[ty][tx] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && j < N) {
        float sum0 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                   + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        outbuf[j] = sum0 * outScale;
    }

    if (M > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[ty][tx] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u && j < N) {
            float sum1 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[long(N) + j] = sum1 * outScale;
        }
    }

    if (M > 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[ty][tx] = acc2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u && j < N) {
            float sum2 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[long(2) * N + j] = sum2 * outScale;
        }
    }

    if (M > 3) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[ty][tx] = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u && j < N) {
            float sum3 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[long(3) * N + j] = sum3 * outScale;
        }
    }
}

kernel void metal_gemv_w4a32_nn(
    device const float* act [[buffer(0)]],
    device const uchar* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* outbuf [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& groupSize [[buffer(7)]],
    constant int& scaleCount [[buffer(8)]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]])
{
    threadgroup float smem[8][32];
    const uint tx = lid.x;
    const uint ty = lid.y;
    const int j = int(gid.x) * 32 + int(tx);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (j < N) {
        if (scaleCount == 1) {
            for (int k = int(ty); k < K; k += 8) {
                long flat = long(k) * long(N) + j;
                uchar b = w[flat >> 1];
                int nib = (flat & 1L) ? ((int(b) >> 4) & 0xF) : (int(b) & 0xF);
                float wv = float((nib & 0x7) - (nib & 0x8));
                acc0 = fma(act[k], wv, acc0);
                if (M > 1) acc1 = fma(act[long(K) + k], wv, acc1);
                if (M > 2) acc2 = fma(act[long(2) * K + k], wv, acc2);
                if (M > 3) acc3 = fma(act[long(3) * K + k], wv, acc3);
            }
        } else {
            for (int k = int(ty); k < K; k += 8) {
                long flat = long(k) * long(N) + j;
                uchar b = w[flat >> 1];
                int nib = (flat & 1L) ? ((int(b) >> 4) & 0xF) : (int(b) & 0xF);
                float wv = float((nib & 0x7) - (nib & 0x8)) * scales[flat / long(groupSize)];
                acc0 = fma(act[k], wv, acc0);
                if (M > 1) acc1 = fma(act[long(K) + k], wv, acc1);
                if (M > 2) acc2 = fma(act[long(2) * K + k], wv, acc2);
                if (M > 3) acc3 = fma(act[long(3) * K + k], wv, acc3);
            }
        }
    }

    const float outScale = (scaleCount == 1) ? scales[0] : 1.0f;

    smem[ty][tx] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && j < N) {
        float sum0 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                   + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        outbuf[j] = sum0 * outScale;
    }

    if (M > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[ty][tx] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u && j < N) {
            float sum1 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[long(N) + j] = sum1 * outScale;
        }
    }

    if (M > 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[ty][tx] = acc2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u && j < N) {
            float sum2 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[long(2) * N + j] = sum2 * outScale;
        }
    }

    if (M > 3) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[ty][tx] = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u && j < N) {
            float sum3 = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                       + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            outbuf[long(3) * N + j] = sum3 * outScale;
        }
    }
}
";
}
