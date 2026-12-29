namespace AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

/// <summary>
/// Native HIP/ROCm C++ kernels for Block-128 Fast Walsh-Hadamard Transform, Gaussian Lloyd-Max
/// 4/3/2-bit Dequant-GEMV (including 128-bit coalesced INT4 fast path), RMSNorm, SwiGLU, and MoE weighted accumulation.
/// </summary>
internal static class HipDequantGemvMoeKernels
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
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

__device__ __constant__ float c_lm4[16] = {
    -2.7326126f, -2.0690000f, -1.6180000f, -1.2562500f,
    -0.9424000f, -0.6568000f, -0.3881000f, -0.1284000f,
     0.1284000f,  0.3881000f,  0.6568000f,  0.9424000f,
     1.2562500f,  1.6180000f,  2.0690000f,  2.7326126f
};
__device__ __constant__ float c_lm3[8] = {
    -2.1519063f, -1.3439000f, -0.7560000f, -0.2450893f,
     0.2450893f,  0.7560000f,  1.3439000f,  2.1519063f
};
__device__ __constant__ float c_lm2[4] = {
    -1.5104000f, -0.4528000f, 0.4528000f, 1.5104000f
};

__device__ __forceinline__ float half_bits_to_float(unsigned short h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

extern "C" __global__ void block_rht128_fp32(
    const float* __restrict__ x,
    const float* __restrict__ signs,
    const float* __restrict__ invDiagH,
    int applyDiagH,
    float* __restrict__ xRot,
    int numBlocks)
{
    __shared__ float smem[128];
    int b = blockIdx.x;
    if (b >= numBlocks) return;
    int t = threadIdx.x;
    int idx = (b << 7) + t;
    float v = x[idx] * signs[t];
    if (applyDiagH != 0) v *= invDiagH[idx];
    smem[t] = v;
    __syncthreads();

    for (int len = 1; len < 128; len <<= 1) {
        int partner = t ^ len;
        float a = smem[t];
        float p = smem[partner];
        float res = ((t & len) == 0) ? (a + p) : (p - a);
        __syncthreads();
        smem[t] = res;
        __syncthreads();
    }
    xRot[idx] = smem[t] * 0.0883883476f;
}

extern "C" __global__ void gemv_lm4_rht128(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const float* __restrict__ xRot,
    float* __restrict__ y,
    int rows,
    int groupsPerRow)
{
    __shared__ float smem[128];
    int tid = threadIdx.x;
    int subId = tid >> 5;
    int lane = tid & 31;
    int row = (blockIdx.x << 2) + subId;
    bool active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = (long)row * groupsPerRow;
        const unsigned short* rowCodes = reinterpret_cast<const unsigned short*>(codes + (baseGroup << 6)) + lane;
        const unsigned short* rowScales = scales + baseGroup;
        const float4* rowX = reinterpret_cast<const float4*>(xRot) + lane;

        for (int g = 0; g < groupsPerRow; g++) {
            float sc = half_bits_to_float(rowScales[g]);
            unsigned int packed = rowCodes[g * 32];
            float4 xv = rowX[g * 32];
            float dot = c_lm4[packed & 15u] * xv.x
                      + c_lm4[(packed >> 4) & 15u] * xv.y
                      + c_lm4[(packed >> 8) & 15u] * xv.z
                      + c_lm4[(packed >> 12) & 15u] * xv.w;
            acc = fmaf(dot, sc, acc);
        }
    }

    smem[tid] = acc;
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (active && lane == 0) y[row] = smem[tid];
}

extern "C" __global__ void gemv_lm4_rht128_v4(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const float* __restrict__ xRot,
    float* __restrict__ y,
    int rows,
    int groupsPerRow)
{
    __shared__ float smem[128];
    int tid = threadIdx.x;
    int subId = tid >> 5;
    int lane = tid & 31;
    int row = (blockIdx.x << 2) + subId;
    bool active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = (long)row * groupsPerRow;
        const uint4* rowCodes = reinterpret_cast<const uint4*>(codes + (baseGroup << 6)) + lane;
        const unsigned short* rowScales = scales + baseGroup + (lane >> 2);
        const float4* rowX = reinterpret_cast<const float4*>(xRot) + (lane << 3);

        for (int g = 0; g < groupsPerRow; g += 8) {
            float sc = half_bits_to_float(rowScales[g]);
            uint4 w4 = rowCodes[(g >> 3) * 32];
            unsigned int words[4] = { w4.x, w4.y, w4.z, w4.w };
            const float4* xp = rowX + (g * 32);
            float dot = 0.0f;
            for (int wi = 0; wi < 4; wi++) {
                unsigned int w = words[wi];
                float4 x0 = xp[wi * 2];
                float4 x1 = xp[wi * 2 + 1];
                dot = fmaf(c_lm4[w & 15u], x0.x, dot);
                dot = fmaf(c_lm4[(w >> 4) & 15u], x0.y, dot);
                dot = fmaf(c_lm4[(w >> 8) & 15u], x0.z, dot);
                dot = fmaf(c_lm4[(w >> 12) & 15u], x0.w, dot);
                dot = fmaf(c_lm4[(w >> 16) & 15u], x1.x, dot);
                dot = fmaf(c_lm4[(w >> 20) & 15u], x1.y, dot);
                dot = fmaf(c_lm4[(w >> 24) & 15u], x1.z, dot);
                dot = fmaf(c_lm4[(w >> 28) & 15u], x1.w, dot);
            }
            acc = fmaf(dot, sc, acc);
        }
    }

    smem[tid] = acc;
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (active && lane == 0) y[row] = smem[tid];
}

extern "C" __global__ void gemv_lm3_rht128(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const float* __restrict__ xRot,
    float* __restrict__ y,
    int rows,
    int groupsPerRow)
{
    __shared__ float smem[128];
    int tid = threadIdx.x;
    int subId = tid >> 5;
    int lane = tid & 31;
    int row = (blockIdx.x << 2) + subId;
    bool active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = (long)row * groupsPerRow;
        const unsigned char* rowCodes = codes + baseGroup * 48L + (lane >> 1) * 3;
        int baseShift = (lane & 1) * 12;
        const unsigned short* rowScales = scales + baseGroup;
        const float4* rowX = reinterpret_cast<const float4*>(xRot) + lane;

        for (int g = 0; g < groupsPerRow; g++) {
            float sc = half_bits_to_float(rowScales[g]);
            const unsigned char* cp = rowCodes + g * 48;
            unsigned int packed = ((unsigned int)cp[0] | ((unsigned int)cp[1] << 8) | ((unsigned int)cp[2] << 16)) >> baseShift;
            float4 xv = rowX[g * 32];
            float dot = c_lm3[packed & 7u] * xv.x
                      + c_lm3[(packed >> 3) & 7u] * xv.y
                      + c_lm3[(packed >> 6) & 7u] * xv.z
                      + c_lm3[(packed >> 9) & 7u] * xv.w;
            acc = fmaf(dot, sc, acc);
        }
    }

    smem[tid] = acc;
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (active && lane == 0) y[row] = smem[tid];
}

extern "C" __global__ void gemv_lm2_rht128(
    const unsigned char* __restrict__ codes,
    const unsigned short* __restrict__ scales,
    const float* __restrict__ xRot,
    float* __restrict__ y,
    int rows,
    int groupsPerRow)
{
    __shared__ float smem[128];
    int tid = threadIdx.x;
    int subId = tid >> 5;
    int lane = tid & 31;
    int row = (blockIdx.x << 2) + subId;
    bool active = row < rows;
    float acc = 0.0f;
    if (active) {
        long baseGroup = (long)row * groupsPerRow;
        const unsigned char* rowCodes = codes + (baseGroup << 5) + lane;
        const unsigned short* rowScales = scales + baseGroup;
        const float4* rowX = reinterpret_cast<const float4*>(xRot) + lane;

        for (int g = 0; g < groupsPerRow; g++) {
            float sc = half_bits_to_float(rowScales[g]);
            unsigned int packed = rowCodes[g * 32];
            float4 xv = rowX[g * 32];
            float dot = c_lm2[packed & 3u] * xv.x
                      + c_lm2[(packed >> 2) & 3u] * xv.y
                      + c_lm2[(packed >> 4) & 3u] * xv.z
                      + c_lm2[(packed >> 6) & 3u] * xv.w;
            acc = fmaf(dot, sc, acc);
        }
    }

    smem[tid] = acc;
    __syncthreads();
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (active && lane == 0) y[row] = smem[tid];
}

extern "C" __global__ void rmsnorm_fp32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int dim,
    float eps)
{
    __shared__ double smem[256];
    __shared__ double sInvRms;
    int tid = threadIdx.x;
    double sum = 0.0;
    for (int i = tid; i < dim; i += 256) {
        double v = (double)x[i];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) smem[tid] += smem[tid + off];
        __syncthreads();
    }
    if (tid == 0) {
        double denom = smem[0] / (double)dim + (double)eps;
        sInvRms = denom > 0.0 ? (1.0 / sqrt(denom)) : 0.0;
    }
    __syncthreads();
    double invRms = sInvRms;
    for (int i = tid; i < dim; i += 256) {
        y[i] = (float)((double)x[i] * invRms * (double)w[i]);
    }
}

extern "C" __global__ void swiglu_fp32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ outBuf,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float g = gate[idx];
    float sig;
    if (g >= 0.0f) {
        sig = 1.0f / (1.0f + expf(-g));
    } else {
        float e = expf(g);
        sig = e / (1.0f + e);
    }
    outBuf[idx] = g * sig * up[idx];
}

extern "C" __global__ void moe_weighted_accum_fp32(
    float* __restrict__ dst,
    const float* __restrict__ expertOut,
    float weight,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = fmaf(expertOut[idx], weight, dst[idx]);
}
""";
}
