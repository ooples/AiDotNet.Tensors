namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

/// <summary>
/// Native OpenCL C kernels for Block-128 Fast Walsh-Hadamard Transform, Gaussian Lloyd-Max
/// 4/3/2-bit Dequant-GEMV (including vectorized INT4 fast path), RMSNorm, SwiGLU, and MoE weighted accumulation.
/// </summary>
internal static class OpenClDequantGemvMoeKernels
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
__constant float c_lm4[16] = {
    -2.7326126f, -2.0690000f, -1.6180000f, -1.2562500f,
    -0.9424000f, -0.6568000f, -0.3881000f, -0.1284000f,
     0.1284000f,  0.3881000f,  0.6568000f,  0.9424000f,
     1.2562500f,  1.6180000f,  2.0690000f,  2.7326126f
};
__constant float c_lm3[8] = {
    -2.1519063f, -1.3439000f, -0.7560000f, -0.2450893f,
     0.2450893f,  0.7560000f,  1.3439000f,  2.1519063f
};
__constant float c_lm2[4] = {
    -1.5104000f, -0.4528000f, 0.4528000f, 1.5104000f
};

static inline float half_bits_to_float(ushort h) {
    uint sign = ((uint)(h & 0x8000u)) << 16;
    uint exp = ((uint)h >> 10) & 0x1Fu;
    uint mant = (uint)h & 0x03FFu;
    uint bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 113u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return as_float(bits);
}

__kernel void block_rht128_fp32(
    __global const float* x,
    __global const float* signs,
    __global const float* invDiagH,
    int applyDiagH,
    __global float* xRot,
    int numBlocks)
{
    __local float smem[128];
    int b = get_group_id(0);
    if (b >= numBlocks) return;
    int t = get_local_id(0);
    int idx = (b << 7) + t;
    float v = x[idx] * signs[t];
    if (applyDiagH != 0) v *= invDiagH[idx];
    smem[t] = v;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int len = 1; len < 128; len <<= 1) {
        int partner = t ^ len;
        float a = smem[t];
        float p = smem[partner];
        float res = ((t & len) == 0) ? (a + p) : (p - a);
        barrier(CLK_LOCAL_MEM_FENCE);
        smem[t] = res;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    xRot[idx] = smem[t] * 0.0883883476f;
}

__kernel void gemv_lm4_rht128(
    __global const uchar* codes,
    __global const ushort* scales,
    __global const float* xRot,
    __global float* y,
    int rows,
    int groupsPerRow)
{
    __local float smem[128];
    int tid = get_local_id(0);
    int subId = tid >> 5;
    int lane = tid & 31;
    int row = (get_group_id(0) << 2) + subId;
    int active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = (long)row * (long)groupsPerRow;
        __global const ushort* rowCodes = ((__global const ushort*)(codes + (baseGroup << 6))) + lane;
        __global const ushort* rowScales = scales + baseGroup;
        __global const float4* rowX = ((__global const float4*)xRot) + lane;

        for (int g = 0; g < groupsPerRow; g++) {
            float sc = half_bits_to_float(rowScales[g]);
            uint packed = (uint)rowCodes[g * 32];
            float4 xv = rowX[g * 32];
            float dot = c_lm4[packed & 15u] * xv.x
                      + c_lm4[(packed >> 4) & 15u] * xv.y
                      + c_lm4[(packed >> 8) & 15u] * xv.z
                      + c_lm4[(packed >> 12) & 15u] * xv.w;
            acc = fma(dot, sc, acc);
        }
    }

    smem[tid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (active && lane == 0) y[row] = smem[tid];
}

__kernel void gemv_lm4_rht128_v4(
    __global const uchar* codes,
    __global const ushort* scales,
    __global const float* xRot,
    __global float* y,
    int rows,
    int groupsPerRow)
{
    __local float smem[128];
    int tid = get_local_id(0);
    int subId = tid >> 5;
    int lane = tid & 31;
    int row = (get_group_id(0) << 2) + subId;
    int active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = (long)row * (long)groupsPerRow;
        __global const uint4* rowCodes = ((__global const uint4*)(codes + (baseGroup << 6))) + lane;
        __global const ushort* rowScales = scales + baseGroup + (lane >> 2);
        __global const float4* rowX = ((__global const float4*)xRot) + (lane << 3);

        for (int g = 0; g < groupsPerRow; g += 8) {
            float sc = half_bits_to_float(rowScales[g]);
            uint4 w4 = rowCodes[(g >> 3) * 32];
            uint words[4] = { w4.x, w4.y, w4.z, w4.w };
            __global const float4* xp = rowX + (g * 32);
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
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (active && lane == 0) y[row] = smem[tid];
}

__kernel void gemv_lm3_rht128(
    __global const uchar* codes,
    __global const ushort* scales,
    __global const float* xRot,
    __global float* y,
    int rows,
    int groupsPerRow)
{
    __local float smem[128];
    int tid = get_local_id(0);
    int subId = tid >> 5;
    int lane = tid & 31;
    int row = (get_group_id(0) << 2) + subId;
    int active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = (long)row * (long)groupsPerRow;
        __global const uchar* rowCodes = codes + baseGroup * 48L + (lane >> 1) * 3;
        int baseShift = (lane & 1) * 12;
        __global const ushort* rowScales = scales + baseGroup;
        __global const float4* rowX = ((__global const float4*)xRot) + lane;

        for (int g = 0; g < groupsPerRow; g++) {
            float sc = half_bits_to_float(rowScales[g]);
            __global const uchar* cp = rowCodes + g * 48;
            uint packed = ((uint)cp[0] | ((uint)cp[1] << 8) | ((uint)cp[2] << 16)) >> baseShift;
            float4 xv = rowX[g * 32];
            float dot = c_lm3[packed & 7u] * xv.x
                      + c_lm3[(packed >> 3) & 7u] * xv.y
                      + c_lm3[(packed >> 6) & 7u] * xv.z
                      + c_lm3[(packed >> 9) & 7u] * xv.w;
            acc = fma(dot, sc, acc);
        }
    }

    smem[tid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (active && lane == 0) y[row] = smem[tid];
}

__kernel void gemv_lm2_rht128(
    __global const uchar* codes,
    __global const ushort* scales,
    __global const float* xRot,
    __global float* y,
    int rows,
    int groupsPerRow)
{
    __local float smem[128];
    int tid = get_local_id(0);
    int subId = tid >> 5;
    int lane = tid & 31;
    int row = (get_group_id(0) << 2) + subId;
    int active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = (long)row * (long)groupsPerRow;
        __global const uchar* rowCodes = codes + (baseGroup << 5) + lane;
        __global const ushort* rowScales = scales + baseGroup;
        __global const float4* rowX = ((__global const float4*)xRot) + lane;

        for (int g = 0; g < groupsPerRow; g++) {
            float sc = half_bits_to_float(rowScales[g]);
            uint packed = (uint)rowCodes[g * 32];
            float4 xv = rowX[g * 32];
            float dot = c_lm2[packed & 3u] * xv.x
                      + c_lm2[(packed >> 2) & 3u] * xv.y
                      + c_lm2[(packed >> 4) & 3u] * xv.z
                      + c_lm2[(packed >> 6) & 3u] * xv.w;
            acc = fma(dot, sc, acc);
        }
    }

    smem[tid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (active && lane == 0) y[row] = smem[tid];
}

__kernel void rmsnorm_fp32(
    __global const float* x,
    __global const float* w,
    __global float* y,
    int dim,
    float eps)
{
    __local float smem[256];
    __local float sScale;
    __local float sInvRms;
    int tid = get_local_id(0);
    float maxAbs = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        maxAbs = fmax(maxAbs, fabs(x[i]));
    }
    smem[tid] = maxAbs;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) smem[tid] = fmax(smem[tid], smem[tid + off]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        sScale = fmax(smem[0], sqrt(eps));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float scale = sScale;
    float invScale = scale > 0.0f ? (1.0f / scale) : 0.0f;
    float sum = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float s = x[i] * invScale;
        sum = fma(s, s, sum);
    }
    smem[tid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (tid == 0) {
        if (scale > 0.0f) {
            float epsScaled = sqrt(eps) * invScale;
            sInvRms = invScale * rsqrt(smem[0] / (float)dim + epsScaled * epsScaled);
        } else {
            sInvRms = rsqrt(0.0f);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float invRms = sInvRms;
    for (int i = tid; i < dim; i += 256) {
        y[i] = x[i] * invRms * w[i];
    }
}

__kernel void swiglu_fp32(
    __global const float* gate,
    __global const float* up,
    __global float* outBuf,
    int n)
{
    int idx = get_global_id(0);
    if (idx >= n) return;
    float g = gate[idx];
    float sig = 1.0f / (1.0f + exp(-g));
    outBuf[idx] = g * sig * up[idx];
}

__kernel void moe_weighted_accum_fp32(
    __global float* dst,
    __global const float* expertOut,
    float weight,
    int n)
{
    int idx = get_global_id(0);
    if (idx >= n) return;
    dst[idx] = fma(expertOut[idx], weight, dst[idx]);
}
""";
}
