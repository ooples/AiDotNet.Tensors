// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Vulkan GLSL 450 fused on-the-fly INT4/INT8 weight-only dequant-GEMV compute shaders
// for low-batch (M <= 4) serving decode. Uses standard 32-bit uint storage buffers and
// unpackHalf2x16 so zero 8-bit/16-bit storage extensions are required.

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

/// <summary>
/// Vulkan GLSL 450 compute shaders for fused on-the-fly INT8 and INT4 weight-only dequant-GEMV
/// (<c>W8A32</c> / <c>W4A32</c>) optimized for low-batch (<c>M &lt;= 4</c>) serving decode.
/// </summary>
internal static class VulkanQuantizedGemvKernels
{
    public static string[] GetKernelNames() => new[]
    {
        "vulkan_gemv_w8a32_per_row",
        "vulkan_gemv_w8a32_group",
        "vulkan_gemv_w4a32_group",
        "vulkan_gemv_w8a32_nn",
        "vulkan_gemv_w4a32_nn"
    };

    public static string GemvW8A32PerRow => @"
#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufA { float A[]; };
layout(std430, binding = 1) readonly buffer BufW { uint W[]; };
layout(std430, binding = 2) readonly buffer BufS { uint S[]; };
layout(std430, binding = 3) buffer BufC { float C[]; };

layout(push_constant) uniform Params {
    uint M;
    uint N;
    uint K;
    uint scalesAreFp16;
    float alpha;
    float beta;
} p;

shared float sRed[4][32];

float load_i8(uint byteIdx) {
    uint word = W[byteIdx >> 2u];
    uint b = (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
    int v = (b >= 128u) ? (int(b) - 256) : int(b);
    return float(v);
}

float load_scale(uint idx) {
    if (p.scalesAreFp16 != 0u) {
        uint word = S[idx >> 1u];
        uint h = ((idx & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
        return unpackHalf2x16(h).x;
    }
    return uintBitsToFloat(S[idx]);
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint n = gl_WorkGroupID.x * 4u + sg;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    if (n < p.N) {
        uint wBase = n * p.K;
        for (uint k = lane; k < p.K; k += 32u) {
            float wv = load_i8(wBase + k);
            acc0 = fma(A[k], wv, acc0);
            if (p.M > 1u) acc1 = fma(A[p.K + k], wv, acc1);
            if (p.M > 2u) acc2 = fma(A[2u * p.K + k], wv, acc2);
            if (p.M > 3u) acc3 = fma(A[3u * p.K + k], wv, acc3);
        }
    }

    float rowScale = (n < p.N) ? (p.alpha * load_scale(n)) : 0.0;

    sRed[sg][lane] = acc0;
    barrier();
    for (uint off = 16u; off > 0u; off >>= 1u) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        barrier();
    }
    if (lane == 0u && n < p.N) {
        C[n] = (p.beta == 0.0) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], p.beta * C[n]);
    }

    if (p.M > 1u) {
        sRed[sg][lane] = acc1;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = p.N + n;
            C[idx] = (p.beta == 0.0) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], p.beta * C[idx]);
        }
    }

    if (p.M > 2u) {
        sRed[sg][lane] = acc2;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = 2u * p.N + n;
            C[idx] = (p.beta == 0.0) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], p.beta * C[idx]);
        }
    }

    if (p.M > 3u) {
        sRed[sg][lane] = acc3;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = 3u * p.N + n;
            C[idx] = (p.beta == 0.0) ? (rowScale * sRed[sg][0]) : fma(rowScale, sRed[sg][0], p.beta * C[idx]);
        }
    }
}
";

    public static string GemvW8A32Group => @"
#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufA { float A[]; };
layout(std430, binding = 1) readonly buffer BufW { uint W[]; };
layout(std430, binding = 2) readonly buffer BufS { uint S[]; };
layout(std430, binding = 3) readonly buffer BufZ { uint Z[]; };
layout(std430, binding = 4) buffer BufC { float C[]; };

layout(push_constant) uniform Params {
    uint M;
    uint N;
    uint K;
    uint groupSize;
    uint hasZeroPoints;
    uint scalesAreFp16;
    float alpha;
    float beta;
} p;

shared float sRed[4][32];

float load_i8(uint byteIdx) {
    uint word = W[byteIdx >> 2u];
    uint b = (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
    int v = (b >= 128u) ? (int(b) - 256) : int(b);
    return float(v);
}

float load_s(uint idx) {
    if (p.scalesAreFp16 != 0u) {
        uint word = S[idx >> 1u];
        uint h = ((idx & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
        return unpackHalf2x16(h).x;
    }
    return uintBitsToFloat(S[idx]);
}

float load_z(uint idx) {
    if (p.scalesAreFp16 != 0u) {
        uint word = Z[idx >> 1u];
        uint h = ((idx & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
        return unpackHalf2x16(h).x;
    }
    return uintBitsToFloat(Z[idx]);
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint n = gl_WorkGroupID.x * 4u + sg;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    if (n < p.N) {
        uint groupsPerRow = (p.K + p.groupSize - 1u) / p.groupSize;
        uint scaleRowBase = n * groupsPerRow;
        uint wBase = n * p.K;
        for (uint k = lane; k < p.K; k += 32u) {
            uint sIdx = scaleRowBase + (k / p.groupSize);
            float sc = load_s(sIdx);
            float zp = (p.hasZeroPoints != 0u) ? load_z(sIdx) : 0.0;
            float wv = (load_i8(wBase + k) - zp) * sc;
            acc0 = fma(A[k], wv, acc0);
            if (p.M > 1u) acc1 = fma(A[p.K + k], wv, acc1);
            if (p.M > 2u) acc2 = fma(A[2u * p.K + k], wv, acc2);
            if (p.M > 3u) acc3 = fma(A[3u * p.K + k], wv, acc3);
        }
    }

    sRed[sg][lane] = acc0;
    barrier();
    for (uint off = 16u; off > 0u; off >>= 1u) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        barrier();
    }
    if (lane == 0u && n < p.N) {
        C[n] = (p.beta == 0.0) ? (p.alpha * sRed[sg][0]) : fma(p.alpha, sRed[sg][0], p.beta * C[n]);
    }

    if (p.M > 1u) {
        sRed[sg][lane] = acc1;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = p.N + n;
            C[idx] = (p.beta == 0.0) ? (p.alpha * sRed[sg][0]) : fma(p.alpha, sRed[sg][0], p.beta * C[idx]);
        }
    }

    if (p.M > 2u) {
        sRed[sg][lane] = acc2;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = 2u * p.N + n;
            C[idx] = (p.beta == 0.0) ? (p.alpha * sRed[sg][0]) : fma(p.alpha, sRed[sg][0], p.beta * C[idx]);
        }
    }

    if (p.M > 3u) {
        sRed[sg][lane] = acc3;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = 3u * p.N + n;
            C[idx] = (p.beta == 0.0) ? (p.alpha * sRed[sg][0]) : fma(p.alpha, sRed[sg][0], p.beta * C[idx]);
        }
    }
}
";

    public static string GemvW4A32Group => @"
#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufA { float A[]; };
layout(std430, binding = 1) readonly buffer BufW { uint W[]; };
layout(std430, binding = 2) readonly buffer BufS { uint S[]; };
layout(std430, binding = 3) readonly buffer BufZ { uint Z[]; };
layout(std430, binding = 4) buffer BufC { float C[]; };

layout(push_constant) uniform Params {
    uint M;
    uint N;
    uint K;
    uint groupSize;
    uint isSigned;
    uint hasZeroPoints;
    uint scalesAreFp16;
    float alpha;
    float beta;
} p;

shared float sRed[4][32];

uint load_u8(uint byteIdx) {
    uint word = W[byteIdx >> 2u];
    return (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
}

float load_s(uint idx) {
    if (p.scalesAreFp16 != 0u) {
        uint word = S[idx >> 1u];
        uint h = ((idx & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
        return unpackHalf2x16(h).x;
    }
    return uintBitsToFloat(S[idx]);
}

float load_z(uint idx) {
    if (p.scalesAreFp16 != 0u) {
        uint word = Z[idx >> 1u];
        uint h = ((idx & 1u) != 0u) ? (word >> 16u) : (word & 0xFFFFu);
        return unpackHalf2x16(h).x;
    }
    return uintBitsToFloat(Z[idx]);
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint n = gl_WorkGroupID.x * 4u + sg;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    if (n < p.N) {
        uint groupsPerRow = (p.K + p.groupSize - 1u) / p.groupSize;
        uint scaleRowBase = n * groupsPerRow;
        uint packedRowBytes = (p.K + 1u) >> 1u;
        uint wByteBase = n * packedRowBytes;
        for (uint k = lane; k < p.K; k += 32u) {
            uint b = load_u8(wByteBase + (k >> 1u));
            uint nib = ((k & 1u) != 0u) ? ((b >> 4u) & 0xFu) : (b & 0xFu);
            float qf = (p.isSigned != 0u) ? float(int(nib & 7u) - int(nib & 8u)) : float(nib);
            uint sIdx = scaleRowBase + (k / p.groupSize);
            float sc = load_s(sIdx);
            float zp = (p.hasZeroPoints != 0u) ? load_z(sIdx) : 0.0;
            float wv = (qf - zp) * sc;
            acc0 = fma(A[k], wv, acc0);
            if (p.M > 1u) acc1 = fma(A[p.K + k], wv, acc1);
            if (p.M > 2u) acc2 = fma(A[2u * p.K + k], wv, acc2);
            if (p.M > 3u) acc3 = fma(A[3u * p.K + k], wv, acc3);
        }
    }

    sRed[sg][lane] = acc0;
    barrier();
    for (uint off = 16u; off > 0u; off >>= 1u) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        barrier();
    }
    if (lane == 0u && n < p.N) {
        C[n] = (p.beta == 0.0) ? (p.alpha * sRed[sg][0]) : fma(p.alpha, sRed[sg][0], p.beta * C[n]);
    }

    if (p.M > 1u) {
        sRed[sg][lane] = acc1;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = p.N + n;
            C[idx] = (p.beta == 0.0) ? (p.alpha * sRed[sg][0]) : fma(p.alpha, sRed[sg][0], p.beta * C[idx]);
        }
    }

    if (p.M > 2u) {
        sRed[sg][lane] = acc2;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = 2u * p.N + n;
            C[idx] = (p.beta == 0.0) ? (p.alpha * sRed[sg][0]) : fma(p.alpha, sRed[sg][0], p.beta * C[idx]);
        }
    }

    if (p.M > 3u) {
        sRed[sg][lane] = acc3;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = 3u * p.N + n;
            C[idx] = (p.beta == 0.0) ? (p.alpha * sRed[sg][0]) : fma(p.alpha, sRed[sg][0], p.beta * C[idx]);
        }
    }
}
";

    public static string GemvW8A32Nn => @"
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufAct { float act[]; };
layout(std430, binding = 1) readonly buffer BufW { uint W[]; };
layout(std430, binding = 2) readonly buffer BufS { float scales[]; };
layout(std430, binding = 3) writeonly buffer BufOut { float outbuf[]; };

layout(push_constant) uniform Params {
    uint M;
    uint K;
    uint N;
    uint groupSize;
    uint scaleCount;
} p;

shared float smem[8][32];

float load_i8(uint byteIdx) {
    uint word = W[byteIdx >> 2u];
    uint b = (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
    int v = (b >= 128u) ? (int(b) - 256) : int(b);
    return float(v);
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tx = tid & 31u;
    uint ty = tid >> 5u;
    uint j = gl_WorkGroupID.x * 32u + tx;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    if (j < p.N) {
        if (p.scaleCount == 1u) {
            for (uint k = ty; k < p.K; k += 8u) {
                float wv = load_i8(k * p.N + j);
                acc0 = fma(act[k], wv, acc0);
                if (p.M > 1u) acc1 = fma(act[p.K + k], wv, acc1);
                if (p.M > 2u) acc2 = fma(act[2u * p.K + k], wv, acc2);
                if (p.M > 3u) acc3 = fma(act[3u * p.K + k], wv, acc3);
            }
            float s = scales[0];
            acc0 *= s;
            if (p.M > 1u) acc1 *= s;
            if (p.M > 2u) acc2 *= s;
            if (p.M > 3u) acc3 *= s;
        } else {
            for (uint k = ty; k < p.K; k += 8u) {
                uint flat = k * p.N + j;
                float wv = load_i8(flat) * scales[flat / p.groupSize];
                acc0 = fma(act[k], wv, acc0);
                if (p.M > 1u) acc1 = fma(act[p.K + k], wv, acc1);
                if (p.M > 2u) acc2 = fma(act[2u * p.K + k], wv, acc2);
                if (p.M > 3u) acc3 = fma(act[3u * p.K + k], wv, acc3);
            }
        }
    }

    smem[ty][tx] = acc0;
    barrier();
    if (ty == 0u && j < p.N) {
        outbuf[j] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                  + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
    }

    if (p.M > 1u) {
        barrier();
        smem[ty][tx] = acc1;
        barrier();
        if (ty == 0u && j < p.N) {
            outbuf[p.N + j] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                            + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        }
    }

    if (p.M > 2u) {
        barrier();
        smem[ty][tx] = acc2;
        barrier();
        if (ty == 0u && j < p.N) {
            outbuf[2u * p.N + j] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                                 + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        }
    }

    if (p.M > 3u) {
        barrier();
        smem[ty][tx] = acc3;
        barrier();
        if (ty == 0u && j < p.N) {
            outbuf[3u * p.N + j] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                                 + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        }
    }
}
";

    public static string GemvW4A32Nn => @"
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufAct { float act[]; };
layout(std430, binding = 1) readonly buffer BufW { uint W[]; };
layout(std430, binding = 2) readonly buffer BufS { float scales[]; };
layout(std430, binding = 3) writeonly buffer BufOut { float outbuf[]; };

layout(push_constant) uniform Params {
    uint M;
    uint K;
    uint N;
    uint groupSize;
    uint scaleCount;
} p;

shared float smem[8][32];

uint load_u8(uint byteIdx) {
    uint word = W[byteIdx >> 2u];
    return (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
}

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tx = tid & 31u;
    uint ty = tid >> 5u;
    uint j = gl_WorkGroupID.x * 32u + tx;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    if (j < p.N) {
        if (p.scaleCount == 1u) {
            for (uint k = ty; k < p.K; k += 8u) {
                uint flat = k * p.N + j;
                uint b = load_u8(flat >> 1u);
                uint nib = ((flat & 1u) != 0u) ? ((b >> 4u) & 0xFu) : (b & 0xFu);
                float wv = float(int(nib & 7u) - int(nib & 8u));
                acc0 = fma(act[k], wv, acc0);
                if (p.M > 1u) acc1 = fma(act[p.K + k], wv, acc1);
                if (p.M > 2u) acc2 = fma(act[2u * p.K + k], wv, acc2);
                if (p.M > 3u) acc3 = fma(act[3u * p.K + k], wv, acc3);
            }
            float s = scales[0];
            acc0 *= s;
            if (p.M > 1u) acc1 *= s;
            if (p.M > 2u) acc2 *= s;
            if (p.M > 3u) acc3 *= s;
        } else {
            for (uint k = ty; k < p.K; k += 8u) {
                uint flat = k * p.N + j;
                uint b = load_u8(flat >> 1u);
                uint nib = ((flat & 1u) != 0u) ? ((b >> 4u) & 0xFu) : (b & 0xFu);
                float wv = float(int(nib & 7u) - int(nib & 8u)) * scales[flat / p.groupSize];
                acc0 = fma(act[k], wv, acc0);
                if (p.M > 1u) acc1 = fma(act[p.K + k], wv, acc1);
                if (p.M > 2u) acc2 = fma(act[2u * p.K + k], wv, acc2);
                if (p.M > 3u) acc3 = fma(act[3u * p.K + k], wv, acc3);
            }
        }
    }

    smem[ty][tx] = acc0;
    barrier();
    if (ty == 0u && j < p.N) {
        outbuf[j] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                  + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
    }

    if (p.M > 1u) {
        barrier();
        smem[ty][tx] = acc1;
        barrier();
        if (ty == 0u && j < p.N) {
            outbuf[p.N + j] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                            + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        }
    }

    if (p.M > 2u) {
        barrier();
        smem[ty][tx] = acc2;
        barrier();
        if (ty == 0u && j < p.N) {
            outbuf[2u * p.N + j] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                                 + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        }
    }

    if (p.M > 3u) {
        barrier();
        smem[ty][tx] = acc3;
        barrier();
        if (ty == 0u && j < p.N) {
            outbuf[3u * p.N + j] = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                                 + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        }
    }
}
";
}
