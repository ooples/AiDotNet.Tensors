namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

/// <summary>
/// Native Metal Shading Language (MSL) compute kernels for Block-128 Fast Walsh-Hadamard Transform,
/// Gaussian Lloyd-Max 4/3/2-bit Dequant-GEMV (including 128-bit coalesced INT4 fast path),
/// RMSNorm, SwiGLU, and MoE weighted accumulation.
/// </summary>
internal static class MetalDequantGemvMoeKernels
{
    internal const string BlockRht128KernelName = "block_rht128_fp32";
    internal const string GemvLm4KernelName = "gemv_lm4_rht128";
    internal const string GemvLm4V4KernelName = "gemv_lm4_rht128_v4";
    internal const string GemvLm3KernelName = "gemv_lm3_rht128";
    internal const string GemvLm2KernelName = "gemv_lm2_rht128";
    internal const string RmsNormKernelName = "rmsnorm_fp32";
    internal const string SwiGluKernelName = "swiglu_fp32";
    internal const string MoeAccumKernelName = "moe_weighted_accum_fp32";

    internal static string[] GetKernelNames() => new[]
    {
        BlockRht128KernelName,
        GemvLm4KernelName,
        GemvLm4V4KernelName,
        GemvLm3KernelName,
        GemvLm2KernelName,
        RmsNormKernelName,
        SwiGluKernelName,
        MoeAccumKernelName
    };

    internal static string GetSource() => """
#include <metal_stdlib>
using namespace metal;

constant float c_lm4[16] = {
    -2.7326126f, -2.0690000f, -1.6180000f, -1.2562500f,
    -0.9424000f, -0.6568000f, -0.3881000f, -0.1284000f,
     0.1284000f,  0.3881000f,  0.6568000f,  0.9424000f,
     1.2562500f,  1.6180000f,  2.0690000f,  2.7326126f
};
constant float c_lm3[8] = {
    -2.1519063f, -1.3439000f, -0.7560000f, -0.2450893f,
     0.2450893f,  0.7560000f,  1.3439000f,  2.1519063f
};
constant float c_lm2[4] = {
    -1.5104000f, -0.4528000f, 0.4528000f, 1.5104000f
};

kernel void block_rht128_fp32(
    device const float* x [[buffer(0)]],
    device const float* signs [[buffer(1)]],
    device const float* invDiagH [[buffer(2)]],
    device float* xRot [[buffer(3)]],
    constant int& applyDiagH [[buffer(4)]],
    constant int& numBlocks [[buffer(5)]],
    uint b [[threadgroup_position_in_grid]],
    uint t [[thread_position_in_threadgroup]])
{
    threadgroup float smem[128];
    if (int(b) >= numBlocks) return;
    uint idx = (b << 7) + t;
    float v = x[idx] * signs[t];
    if (applyDiagH != 0) v *= invDiagH[idx];
    smem[t] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint len = 1; len < 128; len <<= 1) {
        uint partner = t ^ len;
        float a = smem[t];
        float p = smem[partner];
        float res = ((t & len) == 0) ? (a + p) : (p - a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[t] = res;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    xRot[idx] = smem[t] * 0.0883883476f;
}

kernel void gemv_lm4_rht128(
    device const uchar* codes [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const float* xRot [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant int& rows [[buffer(4)]],
    constant int& groupsPerRow [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[128];
    uint subId = tid >> 5;
    uint lane = tid & 31;
    int row = int((gid << 2) + subId);
    bool active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = long(row) * long(groupsPerRow);
        device const ushort* rowCodes = reinterpret_cast<device const ushort*>(codes + (baseGroup << 6)) + lane;
        device const half* rowScales = scales + baseGroup;
        device const float4* rowX = reinterpret_cast<device const float4*>(xRot) + lane;

        for (int g = 0; g < groupsPerRow; g++) {
            float sc = float(rowScales[g]);
            uint packed = uint(rowCodes[g * 32]);
            float4 xv = rowX[g * 32];
            float dot = c_lm4[packed & 15u] * xv.x
                      + c_lm4[(packed >> 4) & 15u] * xv.y
                      + c_lm4[(packed >> 8) & 15u] * xv.z
                      + c_lm4[(packed >> 12) & 15u] * xv.w;
            acc = fma(dot, sc, acc);
        }
    }

    smem[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active && lane == 0) y[row] = smem[tid];
}

kernel void gemv_lm4_rht128_v4(
    device const uchar* codes [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const float* xRot [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant int& rows [[buffer(4)]],
    constant int& groupsPerRow [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[128];
    uint subId = tid >> 5;
    uint lane = tid & 31;
    int row = int((gid << 2) + subId);
    bool active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = long(row) * long(groupsPerRow);
        device const uint4* rowCodes = reinterpret_cast<device const uint4*>(codes + (baseGroup << 6)) + lane;
        device const half* rowScales = scales + baseGroup + (lane >> 2);
        device const float4* rowX = reinterpret_cast<device const float4*>(xRot) + (lane << 3);

        for (int g = 0; g < groupsPerRow; g += 8) {
            float sc = float(rowScales[g]);
            uint4 w4 = rowCodes[(g >> 3) * 32];
            uint words[4] = { w4.x, w4.y, w4.z, w4.w };
            device const float4* xp = rowX + (g * 32);
            float dot = 0.0f;
            for (int wi = 0; wi < 4; wi++) {
                uint w = words[wi];
                float4 x0 = xp[wi * 2];
                float4 x1 = xp[wi * 2 + 1];
                dot = fma(c_lm4[w & 15u], x0.x, dot);
                dot = fma(c_lm4[(w >> 4) & 15u], x0.y, dot);
                dot = fma(c_lm4[(w >> 8) & 15u], x0.z, dot);
                dot = fma(c_lm4[(w >> 12) & 15u], x0.w, dot);
                dot = fma(c_lm4[(w >> 16) & 15u], x1.x, dot);
                dot = fma(c_lm4[(w >> 20) & 15u], x1.y, dot);
                dot = fma(c_lm4[(w >> 24) & 15u], x1.z, dot);
                dot = fma(c_lm4[(w >> 28) & 15u], x1.w, dot);
            }
            acc = fma(dot, sc, acc);
        }
    }

    smem[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active && lane == 0) y[row] = smem[tid];
}

kernel void gemv_lm3_rht128(
    device const uchar* codes [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const float* xRot [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant int& rows [[buffer(4)]],
    constant int& groupsPerRow [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[128];
    uint subId = tid >> 5;
    uint lane = tid & 31;
    int row = int((gid << 2) + subId);
    bool active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = long(row) * long(groupsPerRow);
        device const uchar* rowCodes = codes + baseGroup * 48L + (lane >> 1) * 3;
        uint baseShift = (lane & 1) * 12;
        device const half* rowScales = scales + baseGroup;
        device const float4* rowX = reinterpret_cast<device const float4*>(xRot) + lane;

        for (int g = 0; g < groupsPerRow; g++) {
            float sc = float(rowScales[g]);
            device const uchar* cp = rowCodes + g * 48;
            uint packed = (uint(cp[0]) | (uint(cp[1]) << 8) | (uint(cp[2]) << 16)) >> baseShift;
            float4 xv = rowX[g * 32];
            float dot = c_lm3[packed & 7u] * xv.x
                      + c_lm3[(packed >> 3) & 7u] * xv.y
                      + c_lm3[(packed >> 6) & 7u] * xv.z
                      + c_lm3[(packed >> 9) & 7u] * xv.w;
            acc = fma(dot, sc, acc);
        }
    }

    smem[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active && lane == 0) y[row] = smem[tid];
}

kernel void gemv_lm2_rht128(
    device const uchar* codes [[buffer(0)]],
    device const half* scales [[buffer(1)]],
    device const float* xRot [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant int& rows [[buffer(4)]],
    constant int& groupsPerRow [[buffer(5)]],
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[128];
    uint subId = tid >> 5;
    uint lane = tid & 31;
    int row = int((gid << 2) + subId);
    bool active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = long(row) * long(groupsPerRow);
        device const uchar* rowCodes = codes + (baseGroup << 5) + lane;
        device const half* rowScales = scales + baseGroup;
        device const float4* rowX = reinterpret_cast<device const float4*>(xRot) + lane;

        for (int g = 0; g < groupsPerRow; g++) {
            float sc = float(rowScales[g]);
            uint packed = uint(rowCodes[g * 32]);
            float4 xv = rowX[g * 32];
            float dot = c_lm2[packed & 3u] * xv.x
                      + c_lm2[(packed >> 2) & 3u] * xv.y
                      + c_lm2[(packed >> 4) & 3u] * xv.z
                      + c_lm2[(packed >> 6) & 3u] * xv.w;
            acc = fma(dot, sc, acc);
        }
    }

    smem[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active && lane == 0) y[row] = smem[tid];
}

kernel void rmsnorm_fp32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant int& dim [[buffer(3)]],
    constant float& eps [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float smem[256];
    threadgroup float sScale;
    threadgroup float sInvRms;
    float maxAbs = 0.0f;
    for (int i = int(tid); i < dim; i += 256) {
        maxAbs = max(maxAbs, fabs(x[i]));
    }
    smem[tid] = maxAbs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128; off > 0; off >>= 1) {
        if (tid < off) smem[tid] = max(smem[tid], smem[tid + off]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        sScale = max(smem[0], sqrt(eps));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = sScale;
    float invScale = scale > 0.0f ? (1.0f / scale) : 0.0f;
    float sum = 0.0f;
    for (int i = int(tid); i < dim; i += 256) {
        float s = x[i] * invScale;
        sum = fma(s, s, sum);
    }
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 128; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        if (scale > 0.0f) {
            float epsScaled = sqrt(eps) * invScale;
            sInvRms = invScale * rsqrt(smem[0] / float(dim) + epsScaled * epsScaled);
        } else {
            sInvRms = rsqrt(0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invRms = sInvRms;
    for (int i = int(tid); i < dim; i += 256) {
        y[i] = x[i] * invRms * w[i];
    }
}

kernel void swiglu_fp32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* outBuf [[buffer(2)]],
    constant int& n [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (int(idx) >= n) return;
    float g = gate[idx];
    float sig = 1.0f / (1.0f + exp(-g));
    outBuf[idx] = g * sig * up[idx];
}

kernel void moe_weighted_accum_fp32(
    device float* dst [[buffer(0)]],
    device const float* expertOut [[buffer(1)]],
    constant float& weight [[buffer(2)]],
    constant int& n [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (int(idx) >= n) return;
    dst[idx] = fma(expertOut[idx], weight, dst[idx]);
}
""";
}
