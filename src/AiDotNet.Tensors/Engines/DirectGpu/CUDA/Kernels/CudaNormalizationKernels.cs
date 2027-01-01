// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CUDA normalization kernels for neural network layers.

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels
{
    /// <summary>
    /// CUDA kernels for normalization operations.
    /// </summary>
    internal static class CudaNormalizationKernels
    {
        public static string GetSource()
        {
            return @"
#include <math.h>

// ===========================================================================
// NORMALIZATION KERNELS - Parallel Shared Memory Reductions
// Each block handles one normalization unit (channel, batch element, etc.)
// 256 threads cooperate on tree reductions for 10-20x speedup.
// ===========================================================================

// Warp-level sum reduction using shuffle intrinsics (no shared memory needed)
__device__ __forceinline__ float warpReduceSumNorm(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

// Block-level reduction: shared memory tree for inter-warp, warp shuffle for intra-warp
// ~30% faster than pure shared memory tree for 256 threads
#define BLOCK_REDUCE(sdata, tid) \
    __syncthreads(); \
    for (int s = blockDim.x / 2; s > 32; s >>= 1) { \
        if ((tid) < s) (sdata)[(tid)] += (sdata)[(tid) + s]; \
        __syncthreads(); \
    } \
    if ((tid) < 32) { \
        float wval = (sdata)[(tid)]; \
        if (blockDim.x >= 64) wval += (sdata)[(tid) + 32]; \
        wval = warpReduceSumNorm(wval); \
        (sdata)[(tid)] = wval; \
    } \
    __syncthreads();

// Batch Normalization forward pass (training & fallback)
// 1 block per channel, 256 threads, single-pass double-precision sum/sumSq + float4 vectorized loads/stores
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_forward(
    const float* __restrict__ input, float* __restrict__ output,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ runningMean, float* __restrict__ runningVar,
    float* __restrict__ saveMean, float* __restrict__ saveInvVar,
    int batch, int channels, int spatialSize,
    float epsilon, float momentum, int training)
{
    int c = blockIdx.x;
    if (c >= channels) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int batchSpatial = batch * spatialSize;

    __shared__ double sSum[8];
    __shared__ double sSumSq[8];
    __shared__ float sStats[2];

    float mean, invVar;

    if (training) {
        double localSum = 0.0;
        double localSumSq = 0.0;
        bool spatialVec = ((spatialSize & 3) == 0) && (((size_t)input & 15) == 0);
        int vecS = spatialVec ? (spatialSize >> 2) : 0;

        for (int b = 0; b < batch; b++) {
            const float* in_ptr = input + ((size_t)b * channels + c) * spatialSize;
            if (spatialVec) {
                const float4* in4 = (const float4*)in_ptr;
                for (int s = tid; s < vecS; s += 256) {
                    float4 v = in4[s];
                    localSum += (double)v.x + (double)v.y + (double)v.z + (double)v.w;
                    localSumSq += (double)v.x * (double)v.x + (double)v.y * (double)v.y
                                + (double)v.z * (double)v.z + (double)v.w * (double)v.w;
                }
            } else {
                for (int s = tid; s < spatialSize; s += 256) {
                    double v = (double)in_ptr[s];
                    localSum += v;
                    localSumSq += v * v;
                }
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            localSum += __shfl_down_sync(0xffffffff, localSum, offset);
            localSumSq += __shfl_down_sync(0xffffffff, localSumSq, offset);
        }
        if (lane == 0) {
            sSum[warpId] = localSum;
            sSumSq[warpId] = localSumSq;
        }
        __syncthreads();
        if (warpId == 0) {
            double sm = (lane < 8) ? sSum[lane] : 0.0;
            double sq = (lane < 8) ? sSumSq[lane] : 0.0;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1) {
                sm += __shfl_down_sync(0xffffffff, sm, offset);
                sq += __shfl_down_sync(0xffffffff, sq, offset);
            }
            if (lane == 0) {
                double invN = 1.0 / (double)batchSpatial;
                double meanD = sm * invN;
                double varD = sq * invN - meanD * meanD;
                float mF = (float)meanD;
                float vF = (varD > 0.0) ? (float)varD : 0.0f;
                float ivF = rsqrtf(vF + epsilon);
                sStats[0] = mF;
                sStats[1] = ivF;
                saveMean[c] = mF;
                saveInvVar[c] = ivF;
                runningMean[c] = (1.0f - momentum) * runningMean[c] + momentum * mF;
                float runVarUnbiased = batchSpatial > 1
                    ? vF * (float)batchSpatial / (float)(batchSpatial - 1)
                    : vF;
                runningVar[c] = (1.0f - momentum) * runningVar[c] + momentum * runVarUnbiased;
            }
        }
        __syncthreads();
        mean = sStats[0];
        invVar = sStats[1];
    } else {
        mean = runningMean[c];
        invVar = rsqrtf(runningVar[c] + epsilon);
    }

    float g = gamma[c];
    float bVal = beta[c];
    bool bothVec = ((spatialSize & 3) == 0) && (((size_t)input & 15) == 0) && (((size_t)output & 15) == 0);
    int vecS = bothVec ? (spatialSize >> 2) : 0;

    for (int b = 0; b < batch; b++) {
        size_t base = ((size_t)b * channels + c) * spatialSize;
        const float* in_ptr = input + base;
        float* out_ptr = output + base;
        if (bothVec) {
            const float4* in4 = (const float4*)in_ptr;
            float4* out4 = (float4*)out_ptr;
            for (int s = tid; s < vecS; s += 256) {
                float4 v = in4[s];
                out4[s] = make_float4(
                    fmaf(g, (v.x - mean) * invVar, bVal),
                    fmaf(g, (v.y - mean) * invVar, bVal),
                    fmaf(g, (v.z - mean) * invVar, bVal),
                    fmaf(g, (v.w - mean) * invVar, bVal));
            }
        } else {
            for (int s = tid; s < spatialSize; s += 256) {
                out_ptr[s] = fmaf(g, (in_ptr[s] - mean) * invVar, bVal);
            }
        }
    }
}

// High-occupancy Batch Normalization inference pass: 1 block per (batch, channel), float4 vectorized
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_inference(
    const float* __restrict__ input, float* __restrict__ output,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    const float* __restrict__ runningMean, const float* __restrict__ runningVar,
    int batch, int channels, int spatialSize, float epsilon)
{
    int bc = blockIdx.x;
    if (bc >= batch * channels) return;
    int c = bc % channels;
    int tid = threadIdx.x;

    float mean = runningMean[c];
    float invVar = rsqrtf(runningVar[c] + epsilon);
    float g = gamma[c];
    float bVal = beta[c];

    size_t base = (size_t)bc * spatialSize;
    const float* in_ptr = input + base;
    float* out_ptr = output + base;

    bool bothVec = (((size_t)in_ptr & 15) == 0) && (((size_t)out_ptr & 15) == 0);
    int vecS = bothVec ? (spatialSize >> 2) : 0;
    const float4* in4 = (const float4*)in_ptr;
    float4* out4 = (float4*)out_ptr;
    for (int s = tid; s < vecS; s += 256) {
        float4 v = in4[s];
        out4[s] = make_float4(
            fmaf(g, (v.x - mean) * invVar, bVal),
            fmaf(g, (v.y - mean) * invVar, bVal),
            fmaf(g, (v.z - mean) * invVar, bVal),
            fmaf(g, (v.w - mean) * invVar, bVal));
    }
    for (int s = (vecS << 2) + tid; s < spatialSize; s += 256) {
        out_ptr[s] = fmaf(g, (in_ptr[s] - mean) * invVar, bVal);
    }
}

// Batch Normalization backward pass
// 1 block per channel, 256 threads parallel reduce with float4 vectorization and warp-shuffle
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ input,
    const float* __restrict__ gamma, const float* __restrict__ saveMean, const float* __restrict__ saveInvVar,
    float* __restrict__ gradInput, float* __restrict__ gradGamma, float* __restrict__ gradBeta,
    int batch, int channels, int spatialSize, float epsilon)
{
    __shared__ float warpS0[8];
    __shared__ float warpS1[8];
    __shared__ float warpS2[8];
    __shared__ float warpS3[8];
    int c = blockIdx.x;
    if (c >= channels) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int batchSpatial = batch * spatialSize;
    float mean = saveMean[c];
    float invVar = saveInvVar[c];
    float g = gamma[c];

    float locDGamma = 0.0f, locDBeta = 0.0f, locSumDxhat = 0.0f, locSumDxhatXhat = 0.0f;
    bool useVec4 = ((spatialSize & 3) == 0) &&
                   ((((size_t)input | (size_t)gradOutput | (size_t)gradInput) & 15) == 0);
    if (useVec4) {
        int vecS = spatialSize >> 2;
        for (int b = 0; b < batch; b++) {
            size_t base = ((size_t)b * channels + c) * spatialSize;
            const float4* x4Ptr = reinterpret_cast<const float4*>(input + base);
            const float4* dy4Ptr = reinterpret_cast<const float4*>(gradOutput + base);
            for (int s = tid; s < vecS; s += 256) {
                float4 x4 = x4Ptr[s];
                float4 dy4 = dy4Ptr[s];
                float xh0 = (x4.x - mean) * invVar, xh1 = (x4.y - mean) * invVar;
                float xh2 = (x4.z - mean) * invVar, xh3 = (x4.w - mean) * invVar;
                locDGamma += dy4.x * xh0 + dy4.y * xh1 + dy4.z * xh2 + dy4.w * xh3;
                locDBeta += dy4.x + dy4.y + dy4.z + dy4.w;
                float dxh0 = dy4.x * g, dxh1 = dy4.y * g, dxh2 = dy4.z * g, dxh3 = dy4.w * g;
                locSumDxhat += dxh0 + dxh1 + dxh2 + dxh3;
                locSumDxhatXhat += dxh0 * xh0 + dxh1 * xh1 + dxh2 * xh2 + dxh3 * xh3;
            }
        }
    } else {
        for (int b = 0; b < batch; b++) {
            size_t base = ((size_t)b * channels + c) * spatialSize;
            for (int s = tid; s < spatialSize; s += 256) {
                size_t idx = base + s;
                float xhat = (input[idx] - mean) * invVar;
                float dy = gradOutput[idx];
                float dxhat = dy * g;
                locDGamma += dy * xhat;
                locDBeta += dy;
                locSumDxhat += dxhat;
                locSumDxhatXhat += dxhat * xhat;
            }
        }
    }

    locDGamma = warpReduceSumNorm(locDGamma);
    locDBeta = warpReduceSumNorm(locDBeta);
    locSumDxhat = warpReduceSumNorm(locSumDxhat);
    locSumDxhatXhat = warpReduceSumNorm(locSumDxhatXhat);
    if (lane == 0) {
        warpS0[warpId] = locDGamma;
        warpS1[warpId] = locDBeta;
        warpS2[warpId] = locSumDxhat;
        warpS3[warpId] = locSumDxhatXhat;
    }
    __syncthreads();
    if (warpId == 0) {
        float v0 = (lane < 8) ? warpS0[lane] : 0.0f;
        float v1 = (lane < 8) ? warpS1[lane] : 0.0f;
        float v2 = (lane < 8) ? warpS2[lane] : 0.0f;
        float v3 = (lane < 8) ? warpS3[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            v0 += __shfl_down_sync(0xffffffff, v0, offset);
            v1 += __shfl_down_sync(0xffffffff, v1, offset);
            v2 += __shfl_down_sync(0xffffffff, v2, offset);
            v3 += __shfl_down_sync(0xffffffff, v3, offset);
        }
        if (lane == 0) {
            gradGamma[c] = v0;
            gradBeta[c] = v1;
            warpS2[0] = v2;
            warpS3[0] = v3;
        }
    }
    __syncthreads();
    float sumDxhat = warpS2[0];
    float sumDxhatXhat = warpS3[0];

    float invN = 1.0f / (float)batchSpatial;
    if (useVec4) {
        int vecS = spatialSize >> 2;
        for (int b = 0; b < batch; b++) {
            size_t base = ((size_t)b * channels + c) * spatialSize;
            const float4* x4Ptr = reinterpret_cast<const float4*>(input + base);
            const float4* dy4Ptr = reinterpret_cast<const float4*>(gradOutput + base);
            float4* dx4Ptr = reinterpret_cast<float4*>(gradInput + base);
            for (int s = tid; s < vecS; s += 256) {
                float4 x4 = x4Ptr[s];
                float4 dy4 = dy4Ptr[s];
                float4 dx4;
                float xh0 = (x4.x - mean) * invVar;
                float xh1 = (x4.y - mean) * invVar;
                float xh2 = (x4.z - mean) * invVar;
                float xh3 = (x4.w - mean) * invVar;
                dx4.x = invVar * (dy4.x * g - invN * (sumDxhat + xh0 * sumDxhatXhat));
                dx4.y = invVar * (dy4.y * g - invN * (sumDxhat + xh1 * sumDxhatXhat));
                dx4.z = invVar * (dy4.z * g - invN * (sumDxhat + xh2 * sumDxhatXhat));
                dx4.w = invVar * (dy4.w * g - invN * (sumDxhat + xh3 * sumDxhatXhat));
                dx4Ptr[s] = dx4;
            }
        }
    } else {
        for (int b = 0; b < batch; b++) {
            size_t base = ((size_t)b * channels + c) * spatialSize;
            for (int s = tid; s < spatialSize; s += 256) {
                size_t idx = base + s;
                float xhat = (input[idx] - mean) * invVar;
                float dxhat = gradOutput[idx] * g;
                gradInput[idx] = invVar * (dxhat - invN * (sumDxhat + xhat * sumDxhatXhat));
            }
        }
    }
}

// ---- Register-resident batch norm (training) for channel slices of at most 2048 float4s (8192 elements) ----
// One block per channel holds the channel's whole slice in registers, so the forward reads its input once (the generic
// kernel reads it three times) and the backward reads x and dY once each (twice each). Statistics are kept as the
// biased variance the engine reports: the forward stores it and the backward derives 1/sqrt(var + eps) itself, which
// removes the separate inverse-std / variance conversion launches. spatial % 4 == 0 (float4 rows).
__device__ __forceinline__ float bn_block_sum(float v, float* red)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    __syncthreads();   // red may still be read by the previous reduction
    if (lane == 0) red[w] = v;
    __syncthreads();
    v = lane < nw ? red[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    return v;
}

// The normalized, scaled and shifted value g * ((v - mean) * inv) + bt, one explicit fused multiply-add: the forward and
// the backward that rebuilds the ReLU mask from it (bn_bwd_reg's MASK) must round it identically.
__device__ __forceinline__ float bn_affine(float v, float mean, float inv, float g, float bt)
{
    return __fmaf_rn(g, (v - mean) * inv, bt);
}

// The activation after the BatchNorm: ReLU, or with LEAKY a LeakyReLU of positive slope, written as the leaky_relu
// kernel's own expression (z > 0 ? z : slope * z) so the fused output is bit-identical to BatchNorm then LeakyReLU.
template <bool LEAKY>
__device__ __forceinline__ float bn_act(float z, float slope)
{
    return LEAKY ? (z > 0.0f ? z : slope * z) : fmaxf(z, 0.0f);
}

// The activation's backward factor applied to dy where the activation's input (or, for a positive slope, its output:
// the sign is kept) is not positive: 0 for ReLU, slope for LeakyReLU -- leaky_relu_backward's dy * (z > 0 ? 1 : slope).
template <bool LEAKY>
__device__ __forceinline__ float bn_act_grad(bool positive, float dy, float slope)
{
    return positive ? dy : (LEAKY ? dy * slope : 0.0f);
}

// RES: a residual is added before the ReLU (BatchNorm -> add -> ReLU, a residual block's tail).
// LEAKY (with RELU, not RES): the activation is a LeakyReLU of the given slope.
template <int K4, bool RELU, bool RES, bool LEAKY = false>
__device__ __forceinline__ void bn_fwd_reg(const float* __restrict__ input, const float* __restrict__ residual,
    float* __restrict__ output,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ saveMean, float* __restrict__ saveVar,
    int batch, int channels, int spatial, float epsilon, float slope = 0.0f)
{
    __shared__ float red[32];
    const int c = blockIdx.x, tid = threadIdx.x, s4 = spatial >> 2, n4 = batch * s4;
    float4 v[K4];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < K4; k++)
    {
        int q = tid + k * blockDim.x;
        if (q < n4)
        {
            int b = q / s4;
            v[k] = reinterpret_cast<const float4*>(input + ((long long)b * channels + c) * spatial)[q - b * s4];
            sum += (v[k].x + v[k].y) + (v[k].z + v[k].w);
        }
        else v[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const float n = (float)(n4 * 4);
    const float mean = bn_block_sum(sum, red) / n;
    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < K4; k++)
        if (tid + k * blockDim.x < n4)
        {
            float a = v[k].x - mean, b2 = v[k].y - mean, c2 = v[k].z - mean, d = v[k].w - mean;
            sq += (a * a + b2 * b2) + (c2 * c2 + d * d);
        }
    const float var = bn_block_sum(sq, red) / n;
    const float inv = rsqrtf(var + epsilon);
    if (tid == 0) { saveMean[c] = mean; saveVar[c] = var; }
    const float g = gamma[c], bt = beta[c];
    #pragma unroll
    for (int k = 0; k < K4; k++)
    {
        int q = tid + k * blockDim.x;
        if (q < n4)
        {
            int b = q / s4;
            float4 y;
            y.x = bn_affine(v[k].x, mean, inv, g, bt);
            y.y = bn_affine(v[k].y, mean, inv, g, bt);
            y.z = bn_affine(v[k].z, mean, inv, g, bt);
            y.w = bn_affine(v[k].w, mean, inv, g, bt);
            if (RES)
            {
                float4 r = reinterpret_cast<const float4*>(residual + ((long long)b * channels + c) * spatial)[q - b * s4];
                y.x += r.x; y.y += r.y; y.z += r.z; y.w += r.w;
            }
            if (RELU)
            {
                y.x = bn_act<LEAKY>(y.x, slope); y.y = bn_act<LEAKY>(y.y, slope);
                y.z = bn_act<LEAKY>(y.z, slope); y.w = bn_act<LEAKY>(y.w, slope);
            }
            reinterpret_cast<float4*>(output + ((long long)b * channels + c) * spatial)[q - b * s4] = y;
        }
    }
}

// RELU: the forward was BatchNorm followed by ReLU and reluOutput is that ReLU's output; dY is masked where it is not
// positive (ReLU(z) > 0 exactly when z > 0), so the ReLU backward needs no pass of its own.
// RES: the forward added a residual before the ReLU; the residual's gradient is the masked dY, written to gradResidual.
// MASK (RELU without RES): reluOutput is beta instead, and the mask is rebuilt from x, which this kernel reads anyway:
// ReLU(z) > 0 exactly when z = bn_affine(x) > 0, the forward's own value, so it skips reading the ReLU output.
// LEAKY: the activation was a LeakyReLU of positive slope; dy is scaled by the slope instead of zeroed.
template <int K4, bool RELU, bool RES, bool MASK = false, bool LEAKY = false>
__device__ __forceinline__ void bn_bwd_reg(const float* __restrict__ gradOutput, const float* __restrict__ reluOutput,
    float* __restrict__ gradResidual, const float* __restrict__ input,
    const float* __restrict__ gamma, const float* __restrict__ saveMean, const float* __restrict__ saveVar,
    float* __restrict__ gradInput, float* __restrict__ gradGamma, float* __restrict__ gradBeta,
    int batch, int channels, int spatial, float epsilon, const float* __restrict__ gradOutput2, int accumulate,
    float slope = 0.0f)
{
    __shared__ float red[32];
    const int c = blockIdx.x, tid = threadIdx.x, s4 = spatial >> 2, n4 = batch * s4;
    const float mean = saveMean[c], inv = rsqrtf(saveVar[c] + epsilon);
    float4 x[K4], dy[K4];
    float sdy = 0.0f, sdyx = 0.0f;
    #pragma unroll
    for (int k = 0; k < K4; k++)
    {
        int q = tid + k * blockDim.x;
        if (q < n4)
        {
            int b = q / s4;
            long long row = ((long long)b * channels + c) * spatial;
            x[k] = reinterpret_cast<const float4*>(input + row)[q - b * s4];
            dy[k] = reinterpret_cast<const float4*>(gradOutput + row)[q - b * s4];
            if (gradOutput2 != nullptr)
            {
                // A second contribution to the output gradient the plan deferred instead of adding into gradOutput
                // (GradientDeferral): summed here as gradOutput + gradOutput2, the in-place accumulation's own order.
                const float4 d2 = reinterpret_cast<const float4*>(gradOutput2 + row)[q - b * s4];
                dy[k].x = dy[k].x + d2.x; dy[k].y = dy[k].y + d2.y; dy[k].z = dy[k].z + d2.z; dy[k].w = dy[k].w + d2.w;
            }
            if (MASK)
            {
                const float gm = gamma[c], bt = reluOutput[c];
                dy[k].x = bn_act_grad<LEAKY>(bn_affine(x[k].x, mean, inv, gm, bt) > 0.0f, dy[k].x, slope);
                dy[k].y = bn_act_grad<LEAKY>(bn_affine(x[k].y, mean, inv, gm, bt) > 0.0f, dy[k].y, slope);
                dy[k].z = bn_act_grad<LEAKY>(bn_affine(x[k].z, mean, inv, gm, bt) > 0.0f, dy[k].z, slope);
                dy[k].w = bn_act_grad<LEAKY>(bn_affine(x[k].w, mean, inv, gm, bt) > 0.0f, dy[k].w, slope);
            }
            else if (RELU)
            {
                float4 o = reinterpret_cast<const float4*>(reluOutput + row)[q - b * s4];
                dy[k].x = bn_act_grad<LEAKY>(o.x > 0.0f, dy[k].x, slope); dy[k].y = bn_act_grad<LEAKY>(o.y > 0.0f, dy[k].y, slope);
                dy[k].z = bn_act_grad<LEAKY>(o.z > 0.0f, dy[k].z, slope); dy[k].w = bn_act_grad<LEAKY>(o.w > 0.0f, dy[k].w, slope);
            }
            if (RES) reinterpret_cast<float4*>(gradResidual + row)[q - b * s4] = dy[k];
            sdy += (dy[k].x + dy[k].y) + (dy[k].z + dy[k].w);
            sdyx += (dy[k].x * ((x[k].x - mean) * inv) + dy[k].y * ((x[k].y - mean) * inv))
                  + (dy[k].z * ((x[k].z - mean) * inv) + dy[k].w * ((x[k].w - mean) * inv));
        }
    }
    const float sumDy = bn_block_sum(sdy, red);
    const float sumDyXhat = bn_block_sum(sdyx, red);
    if (tid == 0) { gradGamma[c] = sumDyXhat; gradBeta[c] = sumDy; }
    const float g = gamma[c], invN = 1.0f / (float)(n4 * 4);
    const float sumDxhat = g * sumDy, sumDxhatXhat = g * sumDyXhat;
    #pragma unroll
    for (int k = 0; k < K4; k++)
    {
        int q = tid + k * blockDim.x;
        if (q < n4)
        {
            int b = q / s4;
            float4 r;
            r.x = inv * (dy[k].x * g - invN * (sumDxhat + ((x[k].x - mean) * inv) * sumDxhatXhat));
            r.y = inv * (dy[k].y * g - invN * (sumDxhat + ((x[k].y - mean) * inv) * sumDxhatXhat));
            r.z = inv * (dy[k].z * g - invN * (sumDxhat + ((x[k].z - mean) * inv) * sumDxhatXhat));
            r.w = inv * (dy[k].w * g - invN * (sumDxhat + ((x[k].w - mean) * inv) * sumDxhatXhat));
            float4* dst = reinterpret_cast<float4*>(gradInput + ((long long)b * channels + c) * spatial) + (q - b * s4);
            if (accumulate) { const float4 o = *dst; r.x += o.x; r.y += o.y; r.z += o.z; r.w += o.w; }
            *dst = r;
        }
    }
}

#define BN_REG_ENTRY(K4, RELU, RES, SUFFIX) \
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_fwd##SUFFIX##_reg##K4(const float* input, \
    const float* residual, float* output, const float* gamma, const float* beta, float* saveMean, float* saveVar, \
    int batch, int channels, int spatial, float epsilon) \
{ bn_fwd_reg<K4, RELU, RES>(input, residual, output, gamma, beta, saveMean, saveVar, batch, channels, spatial, \
    epsilon); } \
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_bwd##SUFFIX##_reg##K4(const float* gradOutput, \
    const float* reluOutput, float* gradResidual, const float* input, const float* gamma, const float* saveMean, \
    const float* saveVar, float* gradInput, float* gradGamma, float* gradBeta, int batch, int channels, int spatial, \
    float epsilon, const float* gradOutput2, int accumulate) \
{ bn_bwd_reg<K4, RELU, RES>(gradOutput, reluOutput, gradResidual, input, gamma, saveMean, saveVar, gradInput, \
    gradGamma, gradBeta, batch, channels, spatial, epsilon, gradOutput2, accumulate); }
BN_REG_ENTRY(1, false, false, )
BN_REG_ENTRY(2, false, false, )
BN_REG_ENTRY(4, false, false, )
BN_REG_ENTRY(8, false, false, )
BN_REG_ENTRY(1, true, false, _relu)
BN_REG_ENTRY(2, true, false, _relu)
BN_REG_ENTRY(4, true, false, _relu)
BN_REG_ENTRY(8, true, false, _relu)
// The ReLU mask rebuilt from x (bn_bwd_reg's MASK); its reluOutput argument is beta.
#define BN_REG_MASK_ENTRY(K4) \
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_bwd_relumask_reg##K4(const float* gradOutput, \
    const float* beta, float* gradResidual, const float* input, const float* gamma, const float* saveMean, \
    const float* saveVar, float* gradInput, float* gradGamma, float* gradBeta, int batch, int channels, int spatial, \
    float epsilon, const float* gradOutput2, int accumulate) \
{ bn_bwd_reg<K4, true, false, true>(gradOutput, beta, gradResidual, input, gamma, saveMean, saveVar, gradInput, \
    gradGamma, gradBeta, batch, channels, spatial, epsilon, gradOutput2, accumulate); }
BN_REG_MASK_ENTRY(1)
BN_REG_MASK_ENTRY(2)
BN_REG_MASK_ENTRY(4)
BN_REG_MASK_ENTRY(8)
// BatchNorm -> LeakyReLU(slope > 0): the forward, the backward masked by the LeakyReLU output's sign, and the backward
// with that mask rebuilt from x (its reluOutput argument is beta). Each takes the slope last.
#define BN_REG_LEAKY_ENTRY(K4) \
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_fwd_leaky_reg##K4(const float* input, \
    const float* residual, float* output, const float* gamma, const float* beta, float* saveMean, float* saveVar, \
    int batch, int channels, int spatial, float epsilon, float slope) \
{ bn_fwd_reg<K4, true, false, true>(input, residual, output, gamma, beta, saveMean, saveVar, batch, channels, spatial, \
    epsilon, slope); } \
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_bwd_leaky_reg##K4(const float* gradOutput, \
    const float* leakyOutput, float* gradResidual, const float* input, const float* gamma, const float* saveMean, \
    const float* saveVar, float* gradInput, float* gradGamma, float* gradBeta, int batch, int channels, int spatial, \
    float epsilon, const float* gradOutput2, int accumulate, float slope) \
{ bn_bwd_reg<K4, true, false, false, true>(gradOutput, leakyOutput, gradResidual, input, gamma, saveMean, saveVar, \
    gradInput, gradGamma, gradBeta, batch, channels, spatial, epsilon, gradOutput2, accumulate, slope); } \
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_bwd_leakymask_reg##K4(const float* gradOutput, \
    const float* beta, float* gradResidual, const float* input, const float* gamma, const float* saveMean, \
    const float* saveVar, float* gradInput, float* gradGamma, float* gradBeta, int batch, int channels, int spatial, \
    float epsilon, const float* gradOutput2, int accumulate, float slope) \
{ bn_bwd_reg<K4, true, false, true, true>(gradOutput, beta, gradResidual, input, gamma, saveMean, saveVar, gradInput, \
    gradGamma, gradBeta, batch, channels, spatial, epsilon, gradOutput2, accumulate, slope); }
BN_REG_LEAKY_ENTRY(1)
BN_REG_LEAKY_ENTRY(2)
BN_REG_LEAKY_ENTRY(4)
BN_REG_LEAKY_ENTRY(8)
BN_REG_ENTRY(1, true, true, _addrelu)
BN_REG_ENTRY(2, true, true, _addrelu)
BN_REG_ENTRY(4, true, true, _addrelu)
BN_REG_ENTRY(8, true, true, _addrelu)

// ---- Split batch norm (training) for channel slices too large for the register-resident variant ----
// A slice of batch * spatial elements (spatial % 4 == 0) is cut into `splits` chunks of float4s; grid (channels, splits).
// Two launches per direction: a reduce writes each chunk's partial sums to `partials`, and an apply merges the channel's
// partials (in double) and writes its own chunk. Every element is read twice and written once, from many blocks per
// channel instead of one block looping over the whole slice (the generic kernels: one block of 256 threads per channel,
// scalar loads and a div/mod per element, plus separate ReLU-backward and inverse-std launches).
// The forward's sums are shifted by the channel's first element, so the variance does not cancel catastrophically when
// the mean is large against the spread.
__device__ __forceinline__ void bn_split_range(int batch, int spatial, int splits, int& s4, int& begin, int& end)
{
    s4 = spatial >> 2;
    const int units = batch * s4;
    const int chunk = (units + splits - 1) / splits;
    begin = blockIdx.y * chunk;
    end = min(units, begin + chunk);
}

extern ""C"" __global__ __launch_bounds__(256) void batchnorm_split_stats(const float* __restrict__ input,
    float* __restrict__ partials, int batch, int channels, int spatial, int splits)
{
    __shared__ float red[32];
    const int c = blockIdx.x;
    int s4, begin, end;
    bn_split_range(batch, spatial, splits, s4, begin, end);
    const float shift = input[(long long)c * spatial];
    float s1 = 0.0f, s2 = 0.0f;
    for (int q = begin + threadIdx.x; q < end; q += blockDim.x)
    {
        const int b = q / s4;
        const float4 v = reinterpret_cast<const float4*>(input + ((long long)b * channels + c) * spatial)[q - b * s4];
        const float a = v.x - shift, bb = v.y - shift, cc = v.z - shift, d = v.w - shift;
        s1 += (a + bb) + (cc + d);
        s2 += (a * a + bb * bb) + (cc * cc + d * d);
    }
    s1 = bn_block_sum(s1, red);
    s2 = bn_block_sum(s2, red);
    if (threadIdx.x == 0)
    {
        float* p = partials + ((long long)c * splits + blockIdx.y) * 3;
        p[0] = (float)(max(end - begin, 0) * 4); p[1] = s1; p[2] = s2;
    }
}

// Merges a channel's `splits` partials of `width` floats each with the block's first warp; lane sums in double.
__device__ __forceinline__ void bn_split_merge(const float* __restrict__ partials, int c, int splits, int width,
    double* out)
{
    if (threadIdx.x < 32)
    {
        double acc[3] = { 0.0, 0.0, 0.0 };
        for (int i = threadIdx.x; i < splits; i += 32)
        {
            const float* p = partials + ((long long)c * splits + i) * width;
            for (int k = 0; k < width; k++) acc[k] += (double)p[k];
        }
        for (int k = 0; k < width; k++)
        {
            double v = acc[k];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (threadIdx.x == 0) out[k] = v;
        }
    }
    __syncthreads();
}

template <bool RELU, bool RES, bool LEAKY = false>
__device__ __forceinline__ void bn_fwd_split_apply(const float* __restrict__ input, const float* __restrict__ residual,
    float* __restrict__ output, const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ saveMean, float* __restrict__ saveVar, const float* __restrict__ partials,
    int batch, int channels, int spatial, float epsilon, int splits, float slope = 0.0f)
{
    __shared__ double stats[3];
    const int c = blockIdx.x;
    bn_split_merge(partials, c, splits, 3, stats);
    const double n = stats[0], m = stats[1] / n;
    const double varD = stats[2] / n - m * m;
    const float mean = (float)((double)input[(long long)c * spatial] + m);
    const float var = (float)(varD > 0.0 ? varD : 0.0);
    if (blockIdx.y == 0 && threadIdx.x == 0) { saveMean[c] = mean; saveVar[c] = var; }
    const float inv = rsqrtf(var + epsilon), g = gamma[c], bt = beta[c];
    int s4, begin, end;
    bn_split_range(batch, spatial, splits, s4, begin, end);
    for (int q = begin + threadIdx.x; q < end; q += blockDim.x)
    {
        const int b = q / s4;
        const long long row = ((long long)b * channels + c) * spatial;
        const float4 v = reinterpret_cast<const float4*>(input + row)[q - b * s4];
        float4 y;
        y.x = bn_affine(v.x, mean, inv, g, bt);
        y.y = bn_affine(v.y, mean, inv, g, bt);
        y.z = bn_affine(v.z, mean, inv, g, bt);
        y.w = bn_affine(v.w, mean, inv, g, bt);
        if (RES)
        {
            const float4 r = reinterpret_cast<const float4*>(residual + row)[q - b * s4];
            y.x += r.x; y.y += r.y; y.z += r.z; y.w += r.w;
        }
        if (RELU)
        {
            y.x = bn_act<LEAKY>(y.x, slope); y.y = bn_act<LEAKY>(y.y, slope);
            y.z = bn_act<LEAKY>(y.z, slope); y.w = bn_act<LEAKY>(y.w, slope);
        }
        reinterpret_cast<float4*>(output + row)[q - b * s4] = y;
    }
}

// MODE 0: no mask; 1: masked where maskSource (the ReLU output) is not positive; 2: masked where the rebuilt
// pre-activation bn_affine(x) is not positive (maskSource is beta). The masked, summed output gradient of element q.
template <int MODE, bool LEAKY = false>
__device__ __forceinline__ float4 bn_split_dy(const float* __restrict__ gradOutput, const float* __restrict__ gradOutput2,
    const float* __restrict__ maskSource, long long row, int q, float4 x, float mean, float inv, float g, int c,
    float slope = 0.0f)
{
    float4 dy = reinterpret_cast<const float4*>(gradOutput + row)[q];
    if (gradOutput2 != nullptr)
    {
        const float4 d2 = reinterpret_cast<const float4*>(gradOutput2 + row)[q];
        dy.x = dy.x + d2.x; dy.y = dy.y + d2.y; dy.z = dy.z + d2.z; dy.w = dy.w + d2.w;
    }
    if (MODE == 1)
    {
        const float4 o = reinterpret_cast<const float4*>(maskSource + row)[q];
        dy.x = bn_act_grad<LEAKY>(o.x > 0.0f, dy.x, slope); dy.y = bn_act_grad<LEAKY>(o.y > 0.0f, dy.y, slope);
        dy.z = bn_act_grad<LEAKY>(o.z > 0.0f, dy.z, slope); dy.w = bn_act_grad<LEAKY>(o.w > 0.0f, dy.w, slope);
    }
    else if (MODE == 2)
    {
        const float bt = maskSource[c];
        dy.x = bn_act_grad<LEAKY>(bn_affine(x.x, mean, inv, g, bt) > 0.0f, dy.x, slope);
        dy.y = bn_act_grad<LEAKY>(bn_affine(x.y, mean, inv, g, bt) > 0.0f, dy.y, slope);
        dy.z = bn_act_grad<LEAKY>(bn_affine(x.z, mean, inv, g, bt) > 0.0f, dy.z, slope);
        dy.w = bn_act_grad<LEAKY>(bn_affine(x.w, mean, inv, g, bt) > 0.0f, dy.w, slope);
    }
    return dy;
}

template <int MODE, bool LEAKY = false>
__device__ __forceinline__ void bn_bwd_split_reduce(const float* __restrict__ gradOutput,
    const float* __restrict__ maskSource, const float* __restrict__ gradOutput2, const float* __restrict__ input,
    const float* __restrict__ gamma, const float* __restrict__ saveMean, const float* __restrict__ saveVar,
    float* __restrict__ partials, int batch, int channels, int spatial, float epsilon, int splits, float slope = 0.0f)
{
    __shared__ float red[32];
    const int c = blockIdx.x;
    const float mean = saveMean[c], inv = rsqrtf(saveVar[c] + epsilon), g = gamma[c];
    int s4, begin, end;
    bn_split_range(batch, spatial, splits, s4, begin, end);
    float sdy = 0.0f, sdyx = 0.0f;
    for (int q = begin + threadIdx.x; q < end; q += blockDim.x)
    {
        const int b = q / s4;
        const long long row = ((long long)b * channels + c) * spatial;
        const float4 x = reinterpret_cast<const float4*>(input + row)[q - b * s4];
        const float4 dy = bn_split_dy<MODE, LEAKY>(gradOutput, gradOutput2, maskSource, row, q - b * s4, x, mean, inv,
            g, c, slope);
        sdy += (dy.x + dy.y) + (dy.z + dy.w);
        sdyx += (dy.x * ((x.x - mean) * inv) + dy.y * ((x.y - mean) * inv))
              + (dy.z * ((x.z - mean) * inv) + dy.w * ((x.w - mean) * inv));
    }
    sdy = bn_block_sum(sdy, red);
    sdyx = bn_block_sum(sdyx, red);
    if (threadIdx.x == 0)
    {
        float* p = partials + ((long long)c * splits + blockIdx.y) * 2;
        p[0] = sdy; p[1] = sdyx;
    }
}

template <int MODE, bool RES, bool LEAKY = false>
__device__ __forceinline__ void bn_bwd_split_apply(const float* __restrict__ gradOutput,
    const float* __restrict__ maskSource, const float* __restrict__ gradOutput2, float* __restrict__ gradResidual,
    const float* __restrict__ input, const float* __restrict__ gamma, const float* __restrict__ saveMean,
    const float* __restrict__ saveVar, float* __restrict__ gradInput, float* __restrict__ gradGamma,
    float* __restrict__ gradBeta, const float* __restrict__ partials, int batch, int channels, int spatial,
    float epsilon, int splits, int accumulate, float slope = 0.0f)
{
    __shared__ double sums[3];
    const int c = blockIdx.x;
    bn_split_merge(partials, c, splits, 2, sums);
    const float sumDy = (float)sums[0], sumDyXhat = (float)sums[1];
    if (blockIdx.y == 0 && threadIdx.x == 0) { gradGamma[c] = sumDyXhat; gradBeta[c] = sumDy; }
    const float mean = saveMean[c], inv = rsqrtf(saveVar[c] + epsilon), g = gamma[c];
    const float invN = 1.0f / (float)((long long)batch * spatial);
    const float sumDxhat = g * sumDy, sumDxhatXhat = g * sumDyXhat;
    int s4, begin, end;
    bn_split_range(batch, spatial, splits, s4, begin, end);
    for (int q = begin + threadIdx.x; q < end; q += blockDim.x)
    {
        const int b = q / s4;
        const long long row = ((long long)b * channels + c) * spatial;
        const float4 x = reinterpret_cast<const float4*>(input + row)[q - b * s4];
        const float4 dy = bn_split_dy<MODE, LEAKY>(gradOutput, gradOutput2, maskSource, row, q - b * s4, x, mean, inv,
            g, c, slope);
        if (RES) reinterpret_cast<float4*>(gradResidual + row)[q - b * s4] = dy;
        float4 r;
        r.x = inv * (dy.x * g - invN * (sumDxhat + ((x.x - mean) * inv) * sumDxhatXhat));
        r.y = inv * (dy.y * g - invN * (sumDxhat + ((x.y - mean) * inv) * sumDxhatXhat));
        r.z = inv * (dy.z * g - invN * (sumDxhat + ((x.z - mean) * inv) * sumDxhatXhat));
        r.w = inv * (dy.w * g - invN * (sumDxhat + ((x.w - mean) * inv) * sumDxhatXhat));
        float4* dst = reinterpret_cast<float4*>(gradInput + row) + (q - b * s4);
        if (accumulate) { const float4 o = *dst; r.x += o.x; r.y += o.y; r.z += o.z; r.w += o.w; }
        *dst = r;
    }
}

#define BN_SPLIT_FWD_ENTRY(RELU, RES, SUFFIX) \
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_fwd##SUFFIX##_split(const float* input, \
    const float* residual, float* output, const float* gamma, const float* beta, float* saveMean, float* saveVar, \
    const float* partials, int batch, int channels, int spatial, float epsilon, int splits) \
{ bn_fwd_split_apply<RELU, RES>(input, residual, output, gamma, beta, saveMean, saveVar, partials, batch, channels, \
    spatial, epsilon, splits); }
BN_SPLIT_FWD_ENTRY(false, false, )
BN_SPLIT_FWD_ENTRY(true, false, _relu)
BN_SPLIT_FWD_ENTRY(true, true, _addrelu)

#define BN_SPLIT_BWD_ENTRY(MODE, RES, SUFFIX) \
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_bwd##SUFFIX##_split_reduce(const float* gradOutput, \
    const float* maskSource, const float* gradOutput2, const float* input, const float* gamma, const float* saveMean, \
    const float* saveVar, float* partials, int batch, int channels, int spatial, float epsilon, int splits) \
{ bn_bwd_split_reduce<MODE>(gradOutput, maskSource, gradOutput2, input, gamma, saveMean, saveVar, partials, batch, \
    channels, spatial, epsilon, splits); } \
extern ""C"" __global__ __launch_bounds__(256) void batchnorm_bwd##SUFFIX##_split_apply(const float* gradOutput, \
    const float* maskSource, const float* gradOutput2, float* gradResidual, const float* input, const float* gamma, \
    const float* saveMean, const float* saveVar, float* gradInput, float* gradGamma, float* gradBeta, \
    const float* partials, int batch, int channels, int spatial, float epsilon, int splits, int accumulate) \
{ bn_bwd_split_apply<MODE, RES>(gradOutput, maskSource, gradOutput2, gradResidual, input, gamma, saveMean, saveVar, \
    gradInput, gradGamma, gradBeta, partials, batch, channels, spatial, epsilon, splits, accumulate); }
BN_SPLIT_BWD_ENTRY(0, false, )
BN_SPLIT_BWD_ENTRY(1, false, _relu)
BN_SPLIT_BWD_ENTRY(2, false, _relumask)
BN_SPLIT_BWD_ENTRY(1, true, _addrelu)

// Layer Normalization forward pass
// 1 block per batch element, 256 threads parallel reduce across normalizedSize
extern ""C"" __global__ __launch_bounds__(256) void layernorm_forward(
    const float* __restrict__ input, float* __restrict__ output,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ saveMean, float* __restrict__ saveInvVar,
    int batchSize, int normalizedSize, float epsilon)
{
    extern __shared__ float smem[];
    int b = blockIdx.x;
    if (b >= batchSize) return;
    int tid = threadIdx.x;
    int base = b * normalizedSize;

    // Parallel mean
    float localSum = 0.0f;
    for (int i = tid; i < normalizedSize; i += blockDim.x)
        localSum += input[base + i];
    smem[tid] = localSum;
    BLOCK_REDUCE(smem, tid);
    float mean = smem[0] / (float)normalizedSize;
    __syncthreads();

    // Parallel variance
    float localVar = 0.0f;
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        float diff = input[base + i] - mean;
        localVar += diff * diff;
    }
    smem[tid] = localVar;
    BLOCK_REDUCE(smem, tid);
    float invVar = rsqrtf(smem[0] / (float)normalizedSize + epsilon);

    if (tid == 0) {
        saveMean[b] = mean;
        saveInvVar[b] = invVar;
    }

    // Parallel normalize
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        int idx = base + i;
        float normalized = (input[idx] - mean) * invVar;
        output[idx] = gamma[i] * normalized + beta[i];
    }
}

// Vectorized float4 LayerNorm forward with single-pass sum+sumSq warp-shuffle reduction.
// Zero local memory spilling, 128-bit coalesced loads/stores, single synchronization barrier.
extern ""C"" __global__ __launch_bounds__(256) void layernorm_forward_vec4(
    const float4* __restrict__ input, float4* __restrict__ output,
    const float4* __restrict__ gamma, const float4* __restrict__ beta,
    float* __restrict__ saveMean, float* __restrict__ saveInvVar,
    int batchSize, int n4, float epsilon)
{
    __shared__ float warpSum[8];
    __shared__ float warpSumSq[8];
    int b = blockIdx.x;
    if (b >= batchSize) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int numWarps = blockDim.x >> 5;
    const float4* rowIn = input + (long long)b * n4;
    float4* rowOut = output + (long long)b * n4;

    float localSum = 0.0f;
    float localSumSq = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        float4 v = rowIn[i];
        localSum += (v.x + v.y) + (v.z + v.w);
        localSumSq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }

    localSum = warpReduceSumNorm(localSum);
    localSumSq = warpReduceSumNorm(localSumSq);
    if (lane == 0) {
        warpSum[warpId] = localSum;
        warpSumSq[warpId] = localSumSq;
    }
    __syncthreads();

    float totalSum = (tid < numWarps) ? warpSum[tid] : 0.0f;
    float totalSumSq = (tid < numWarps) ? warpSumSq[tid] : 0.0f;
    if (warpId == 0) {
        totalSum = warpReduceSumNorm(totalSum);
        totalSumSq = warpReduceSumNorm(totalSumSq);
        if (lane == 0) {
            warpSum[0] = totalSum;
            warpSumSq[0] = totalSumSq;
        }
    }
    __syncthreads();

    float invN = 1.0f / (float)(n4 * 4);
    float mean = warpSum[0] * invN;

    // Centered variance pass (numerically stable for large-offset inputs)
    float localVar = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        float4 v = rowIn[i];
        float d0 = v.x - mean;
        float d1 = v.y - mean;
        float d2 = v.z - mean;
        float d3 = v.w - mean;
        localVar += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    }
    localVar = warpReduceSumNorm(localVar);
    if (lane == 0) warpSumSq[warpId] = localVar;
    __syncthreads();
    float totalVar = (tid < numWarps) ? warpSumSq[tid] : 0.0f;
    if (warpId == 0) {
        totalVar = warpReduceSumNorm(totalVar);
        if (lane == 0) warpSumSq[0] = totalVar;
    }
    __syncthreads();

    float var = warpSumSq[0] * invN;
    float invVar = rsqrtf(var + epsilon);
    if (tid == 0) {
        saveMean[b] = mean;
        saveInvVar[b] = invVar;
    }

    for (int i = tid; i < n4; i += blockDim.x) {
        float4 v = rowIn[i];
        float4 g = gamma[i];
        float4 bt = beta[i];
        float4 o;
        o.x = fmaf(g.x, (v.x - mean) * invVar, bt.x);
        o.y = fmaf(g.y, (v.y - mean) * invVar, bt.y);
        o.z = fmaf(g.z, (v.z - mean) * invVar, bt.z);
        o.w = fmaf(g.w, (v.w - mean) * invVar, bt.w);
        rowOut[i] = o;
    }
}

// Warp-per-row register-cached float4 LayerNorm forward (normalizedSize % 4 == 0 && normalizedSize <= 1024)
extern ""C"" __global__ __launch_bounds__(256) void layernorm_forward_warp_vec4(
    const float* __restrict__ input, float* __restrict__ output,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ saveMean, float* __restrict__ saveInvVar,
    int batchSize, int normalizedSize, float epsilon)
{
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warpId >= batchSize) return;

    int vecN = normalizedSize >> 2;
    long long rowOff = (long long)warpId * normalizedSize;
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input + rowOff);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(output + rowOff);
    const float4* __restrict__ g4 = reinterpret_cast<const float4*>(gamma);
    const float4* __restrict__ b4 = reinterpret_cast<const float4*>(beta);

    float4 cache[8];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = lane + (k << 5);
        if (i < vecN) {
            float4 v = in4[i];
            cache[k] = v;
            sum += (v.x + v.y) + (v.z + v.w);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, offset);
    float invN = 1.0f / (float)normalizedSize;
    float mean = sum * invN;

    float varSum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = lane + (k << 5);
        if (i < vecN) {
            float4 v = cache[k];
            float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
            varSum += (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        varSum += __shfl_xor_sync(0xffffffff, varSum, offset);
    float invVar = rsqrtf(varSum * invN + epsilon);

    if (lane == 0) {
        saveMean[warpId] = mean;
        saveInvVar[warpId] = invVar;
    }

    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = lane + (k << 5);
        if (i < vecN) {
            float4 v = cache[k];
            float4 gv = g4[i];
            float4 bv = b4[i];
            float4 o;
            o.x = gv.x * ((v.x - mean) * invVar) + bv.x;
            o.y = gv.y * ((v.y - mean) * invVar) + bv.y;
            o.z = gv.z * ((v.z - mean) * invVar) + bv.z;
            o.w = gv.w * ((v.w - mean) * invVar) + bv.w;
            out4[i] = o;
        }
    }
}

// Warp-per-row register-cached float4 LayerNorm backward (gradInput, normalizedSize % 4 == 0 && normalizedSize <= 1024)
extern ""C"" __global__ __launch_bounds__(256) void layernorm_backward_warp_vec4(
    const float* __restrict__ gradOutput, const float* __restrict__ input,
    const float* __restrict__ gamma, const float* __restrict__ saveMean, const float* __restrict__ saveInvVar,
    float* __restrict__ gradInput, int batchSize, int normalizedSize)
{
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warpId >= batchSize) return;

    int vecN = normalizedSize >> 2;
    long long rowOff = (long long)warpId * normalizedSize;
    const float4* __restrict__ dy4 = reinterpret_cast<const float4*>(gradOutput + rowOff);
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input + rowOff);
    const float4* __restrict__ g4 = reinterpret_cast<const float4*>(gamma);
    float4* __restrict__ dx4 = reinterpret_cast<float4*>(gradInput + rowOff);

    float mean = saveMean[warpId];
    float invVar = saveInvVar[warpId];

    float4 xmuCache[8];
    float4 dxhatCache[8];
    float sumDy = 0.0f, sumDyXmu = 0.0f;
    int count = 0;
    for (int i = lane; i < vecN; i += 32) {
        float4 x = in4[i];
        float4 dy = dy4[i];
        float4 g = g4[i];
        float4 xmu = make_float4(x.x - mean, x.y - mean, x.z - mean, x.w - mean);
        float4 dxh = make_float4(dy.x * g.x, dy.y * g.y, dy.z * g.z, dy.w * g.w);
        xmuCache[count] = xmu;
        dxhatCache[count] = dxh;
        count++;
        sumDy += (dxh.x + dxh.y) + (dxh.z + dxh.w);
        sumDyXmu += (dxh.x * xmu.x + dxh.y * xmu.y) + (dxh.z * xmu.z + dxh.w * xmu.w);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumDy += __shfl_xor_sync(0xffffffff, sumDy, offset);
        sumDyXmu += __shfl_xor_sync(0xffffffff, sumDyXmu, offset);
    }

    float invN = 1.0f / (float)normalizedSize;
    float c1 = sumDy * invN;
    float c2 = sumDyXmu * invVar * invVar * invN;
    for (int k = 0, i = lane; k < count; k++, i += 32) {
        float4 xmu = xmuCache[k];
        float4 dxh = dxhatCache[k];
        float4 o;
        o.x = invVar * (dxh.x - c1 - xmu.x * c2);
        o.y = invVar * (dxh.y - c1 - xmu.y * c2);
        o.z = invVar * (dxh.z - c1 - xmu.z * c2);
        o.w = invVar * (dxh.w - c1 - xmu.w * c2);
        dx4[i] = o;
    }
}

// Layer Normalization backward pass
// 1 block per batch element, 256 threads parallel reduce with float4 vectorization and warp-shuffle
extern ""C"" __global__ __launch_bounds__(256) void layernorm_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ input,
    const float* __restrict__ gamma, const float* __restrict__ saveMean, const float* __restrict__ saveInvVar,
    float* __restrict__ gradInput, float* __restrict__ gradGamma, float* __restrict__ gradBeta,
    int batchSize, int normalizedSize, float epsilon)
{
    __shared__ float warpS0[8];
    __shared__ float warpS1[8];
    int b = blockIdx.x;
    if (b >= batchSize) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    size_t base = (size_t)b * normalizedSize;
    float mean = saveMean[b];
    float invVar = saveInvVar[b];
    float invN = 1.0f / (float)normalizedSize;

    const float* dyRow = gradOutput + base;
    const float* xRow = input + base;
    float* dxRow = gradInput + base;
    bool useVec4 = ((normalizedSize & 3) == 0) &&
                   ((((size_t)dyRow | (size_t)xRow | (size_t)gamma | (size_t)dxRow) & 15) == 0);

    float locSumDy = 0.0f, locSumDyXmu = 0.0f;
    if (useVec4) {
        int vecN = normalizedSize >> 2;
        const float4* dy4Ptr = reinterpret_cast<const float4*>(dyRow);
        const float4* x4Ptr = reinterpret_cast<const float4*>(xRow);
        const float4* g4Ptr = reinterpret_cast<const float4*>(gamma);
        for (int i = tid; i < vecN; i += 256) {
            float4 dy4 = dy4Ptr[i];
            float4 x4 = x4Ptr[i];
            float4 g4 = g4Ptr[i];
            float d0 = dy4.x * g4.x, d1 = dy4.y * g4.y, d2 = dy4.z * g4.z, d3 = dy4.w * g4.w;
            locSumDy += d0 + d1 + d2 + d3;
            locSumDyXmu += d0 * (x4.x - mean) + d1 * (x4.y - mean) + d2 * (x4.z - mean) + d3 * (x4.w - mean);
        }
    } else {
        for (int i = tid; i < normalizedSize; i += 256) {
            float dy = dyRow[i] * gamma[i];
            locSumDy += dy;
            locSumDyXmu += dy * (xRow[i] - mean);
        }
    }

    locSumDy = warpReduceSumNorm(locSumDy);
    locSumDyXmu = warpReduceSumNorm(locSumDyXmu);
    if (lane == 0) {
        warpS0[warpId] = locSumDy;
        warpS1[warpId] = locSumDyXmu;
    }
    __syncthreads();
    if (warpId == 0) {
        float v0 = (lane < 8) ? warpS0[lane] : 0.0f;
        float v1 = (lane < 8) ? warpS1[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            v0 += __shfl_down_sync(0xffffffff, v0, offset);
            v1 += __shfl_down_sync(0xffffffff, v1, offset);
        }
        if (lane == 0) {
            warpS0[0] = v0;
            warpS1[0] = v1;
        }
    }
    __syncthreads();
    float sumDy = warpS0[0];
    float coeff = invVar * invVar * warpS1[0];

    if (useVec4) {
        int vecN = normalizedSize >> 2;
        const float4* dy4Ptr = reinterpret_cast<const float4*>(dyRow);
        const float4* x4Ptr = reinterpret_cast<const float4*>(xRow);
        const float4* g4Ptr = reinterpret_cast<const float4*>(gamma);
        float4* dx4Ptr = reinterpret_cast<float4*>(dxRow);
        for (int i = tid; i < vecN; i += 256) {
            float4 dy4 = dy4Ptr[i];
            float4 x4 = x4Ptr[i];
            float4 g4 = g4Ptr[i];
            float4 dx4;
            dx4.x = invVar * (dy4.x * g4.x - (sumDy + (x4.x - mean) * coeff) * invN);
            dx4.y = invVar * (dy4.y * g4.y - (sumDy + (x4.y - mean) * coeff) * invN);
            dx4.z = invVar * (dy4.z * g4.z - (sumDy + (x4.z - mean) * coeff) * invN);
            dx4.w = invVar * (dy4.w * g4.w - (sumDy + (x4.w - mean) * coeff) * invN);
            dx4Ptr[i] = dx4;
        }
    } else {
        for (int i = tid; i < normalizedSize; i += 256) {
            float xmu = xRow[i] - mean;
            float dxhat = dyRow[i] * gamma[i];
            dxRow[i] = invVar * (dxhat - (sumDy + xmu * coeff) * invN);
        }
    }
}

// Layer Normalization gradient accumulation for gamma and beta
// 1 thread per feature, serial over batch (batch is typically small)
extern ""C"" __global__ __launch_bounds__(256) void layernorm_grad_params(
    const float* __restrict__ gradOutput, const float* __restrict__ input,
    const float* __restrict__ saveMean, const float* __restrict__ saveInvVar,
    float* __restrict__ gradGamma, float* __restrict__ gradBeta,
    int batchSize, int normalizedSize)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= normalizedSize) return;

    float dGamma = 0.0f;
    float dBeta = 0.0f;
    for (int b = 0; b < batchSize; b++) {
        int idx = b * normalizedSize + i;
        float mean = saveMean[b];
        float invVar = saveInvVar[b];
        float normalized = (input[idx] - mean) * invVar;
        dGamma += gradOutput[idx] * normalized;
        dBeta += gradOutput[idx];
    }
    gradGamma[i] = dGamma;
    gradBeta[i] = dBeta;
}

// Group Normalization forward pass
// 1 block per (batch, group) pair, 256 threads parallel reduce
extern ""C"" __global__ __launch_bounds__(256) void groupnorm_forward(
    const float* __restrict__ input, float* __restrict__ output,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ saveMean, float* __restrict__ saveInvVar,
    int batch, int numGroups, int channels, int spatialSize, float epsilon)
{
    extern __shared__ float smem[];
    int blockId = blockIdx.x;
    int g = blockId % numGroups;
    int b = blockId / numGroups;
    if (b >= batch) return;
    int tid = threadIdx.x;

    int channelsPerGroup = channels / numGroups;
    int groupSize = channelsPerGroup * spatialSize;

    // Parallel mean
    float localSum = 0.0f;
    for (int i = tid; i < groupSize; i += blockDim.x) {
        int c = g * channelsPerGroup + i / spatialSize;
        int s = i % spatialSize;
        localSum += input[(b * channels + c) * spatialSize + s];
    }
    smem[tid] = localSum;
    BLOCK_REDUCE(smem, tid);
    float mean = smem[0] / (float)groupSize;
    __syncthreads();

    // Parallel variance
    float localVar = 0.0f;
    for (int i = tid; i < groupSize; i += blockDim.x) {
        int c = g * channelsPerGroup + i / spatialSize;
        int s = i % spatialSize;
        float diff = input[(b * channels + c) * spatialSize + s] - mean;
        localVar += diff * diff;
    }
    smem[tid] = localVar;
    BLOCK_REDUCE(smem, tid);
    float invVar = rsqrtf(smem[0] / (float)groupSize + epsilon);

    if (tid == 0) {
        int saveIdx = b * numGroups + g;
        saveMean[saveIdx] = mean;
        saveInvVar[saveIdx] = invVar;
    }

    // Parallel normalize
    for (int i = tid; i < groupSize; i += blockDim.x) {
        int c = g * channelsPerGroup + i / spatialSize;
        int s = i % spatialSize;
        int inputIdx = (b * channels + c) * spatialSize + s;
        float normalized = (input[inputIdx] - mean) * invVar;
        output[inputIdx] = gamma[c] * normalized + beta[c];
    }
}

// Instance Normalization forward pass
// 1 block per (batch, channel) pair, 256 threads parallel reduce across spatial
extern ""C"" __global__ __launch_bounds__(256) void instancenorm_forward(
    const float* __restrict__ input, float* __restrict__ output,
    const float* __restrict__ gamma, const float* __restrict__ beta,
    float* __restrict__ saveMean, float* __restrict__ saveInvVar,
    int batch, int channels, int spatialSize, float epsilon)
{
    extern __shared__ float smem[];
    int blockId = blockIdx.x;
    int c = blockId % channels;
    int b = blockId / channels;
    if (b >= batch) return;
    int tid = threadIdx.x;
    int base = (b * channels + c) * spatialSize;

    // Parallel mean
    float localSum = 0.0f;
    for (int s = tid; s < spatialSize; s += blockDim.x)
        localSum += input[base + s];
    smem[tid] = localSum;
    BLOCK_REDUCE(smem, tid);
    float mean = smem[0] / (float)spatialSize;
    __syncthreads();

    // Parallel variance
    float localVar = 0.0f;
    for (int s = tid; s < spatialSize; s += blockDim.x) {
        float diff = input[base + s] - mean;
        localVar += diff * diff;
    }
    smem[tid] = localVar;
    BLOCK_REDUCE(smem, tid);
    float invVar = rsqrtf(smem[0] / (float)spatialSize + epsilon);

    if (tid == 0) {
        int saveIdx = b * channels + c;
        saveMean[saveIdx] = mean;
        saveInvVar[saveIdx] = invVar;
    }

    // Parallel normalize
    float g = gamma[c];
    float bt = beta[c];
    for (int s = tid; s < spatialSize; s += blockDim.x) {
        int inputIdx = base + s;
        float normalized = (input[inputIdx] - mean) * invVar;
        output[inputIdx] = g * normalized + bt;
    }
}

// RMS Normalization forward pass
// 1 block per batch element, 256 threads parallel reduce
extern ""C"" __global__ __launch_bounds__(256) void rmsnorm_forward(
    const float* __restrict__ input, float* __restrict__ output,
    const float* __restrict__ gamma, float* __restrict__ saveRms,
    int batchSize, int normalizedSize, float epsilon)
{
    extern __shared__ float smem[];
    int b = blockIdx.x;
    if (b >= batchSize) return;
    int tid = threadIdx.x;
    int base = b * normalizedSize;

    // Parallel mean-squared reduction
    float localMeanSq = 0.0f;
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        float x = input[base + i];
        localMeanSq += x * x;
    }
    smem[tid] = localMeanSq;
    BLOCK_REDUCE(smem, tid);
    float rms = sqrtf(smem[0] / (float)normalizedSize + epsilon);
    float invRms = 1.0f / rms;

    if (tid == 0)
        saveRms[b] = rms;

    // Parallel scale
    for (int i = tid; i < normalizedSize; i += blockDim.x) {
        int idx = base + i;
        output[idx] = input[idx] * invRms * gamma[i];
    }
}

// Vectorized float4 RmsNorm forward with single-pass warp-shuffle reduction.
// Zero local memory spilling, 128-bit coalesced loads/stores.
extern ""C"" __global__ __launch_bounds__(256) void rmsnorm_forward_vec4(
    const float4* __restrict__ input, float4* __restrict__ output,
    const float4* __restrict__ gamma, float* __restrict__ saveRms,
    int batchSize, int n4, float epsilon)
{
    __shared__ float warpSums[8];
    int b = blockIdx.x;
    if (b >= batchSize) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int numWarps = blockDim.x >> 5;
    const float4* rowIn = input + (long long)b * n4;
    float4* rowOut = output + (long long)b * n4;

    float localSumSq = 0.0f;
    for (int i = tid; i < n4; i += blockDim.x) {
        float4 v = rowIn[i];
        localSumSq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }

    localSumSq = warpReduceSumNorm(localSumSq);
    if (lane == 0) warpSums[warpId] = localSumSq;
    __syncthreads();

    float totalSumSq = (tid < numWarps) ? warpSums[tid] : 0.0f;
    if (warpId == 0) {
        totalSumSq = warpReduceSumNorm(totalSumSq);
        if (lane == 0) warpSums[0] = totalSumSq;
    }
    __syncthreads();

    float meanSq = warpSums[0] / (float)(n4 * 4);
    float invRms = rsqrtf(meanSq + epsilon);
    if (tid == 0) {
        saveRms[b] = sqrtf(meanSq + epsilon);
    }

    for (int i = tid; i < n4; i += blockDim.x) {
        float4 v = rowIn[i];
        float4 g = gamma[i];
        float4 o;
        o.x = v.x * invRms * g.x;
        o.y = v.y * invRms * g.y;
        o.z = v.z * invRms * g.z;
        o.w = v.w * invRms * g.w;
        rowOut[i] = o;
    }
}

// Warp-per-row register-cached float4 RMSNorm forward (normalizedSize % 4 == 0 && normalizedSize <= 1024)
extern ""C"" __global__ __launch_bounds__(256) void rmsnorm_forward_warp_vec4(
    const float* __restrict__ input, float* __restrict__ output,
    const float* __restrict__ gamma, float* __restrict__ saveRms,
    int batchSize, int normalizedSize, float epsilon)
{
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warpId >= batchSize) return;

    int vecN = normalizedSize >> 2;
    long long rowOff = (long long)warpId * normalizedSize;
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input + rowOff);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(output + rowOff);
    const float4* __restrict__ g4 = reinterpret_cast<const float4*>(gamma);

    float4 cache[8];
    float sumSq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = lane + (k << 5);
        if (i < vecN) {
            float4 v = in4[i];
            cache[k] = v;
            sumSq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sumSq += __shfl_xor_sync(0xffffffff, sumSq, offset);
    float rms = sqrtf(sumSq / (float)normalizedSize + epsilon);
    float invRms = 1.0f / rms;

    if (lane == 0)
        saveRms[warpId] = rms;

    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int i = lane + (k << 5);
        if (i < vecN) {
            float4 v = cache[k];
            float4 gv = g4[i];
            float4 o;
            o.x = v.x * invRms * gv.x;
            o.y = v.y * invRms * gv.y;
            o.z = v.z * invRms * gv.z;
            o.w = v.w * invRms * gv.w;
            out4[i] = o;
        }
    }
}

// Warp-per-row register-cached float4 RMSNorm backward (gradInput, normalizedSize % 4 == 0 && normalizedSize <= 1024)
extern ""C"" __global__ __launch_bounds__(256) void rmsnorm_backward_warp_vec4(
    const float* __restrict__ gradOutput, const float* __restrict__ input,
    const float* __restrict__ gamma, const float* __restrict__ saveRms,
    float* __restrict__ gradInput, int batchSize, int normalizedSize)
{
    int warpId = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warpId >= batchSize) return;

    int vecN = normalizedSize >> 2;
    long long rowOff = (long long)warpId * normalizedSize;
    const float4* __restrict__ dy4 = reinterpret_cast<const float4*>(gradOutput + rowOff);
    const float4* __restrict__ in4 = reinterpret_cast<const float4*>(input + rowOff);
    const float4* __restrict__ g4 = reinterpret_cast<const float4*>(gamma);
    float4* __restrict__ dx4 = reinterpret_cast<float4*>(gradInput + rowOff);

    float rms = saveRms[warpId];
    float invRms = 1.0f / rms;
    float invRms3 = invRms * invRms * invRms;

    float4 xCache[8];
    float4 dygCache[8];
    float sumGradGammaX = 0.0f;
    int count = 0;
    for (int i = lane; i < vecN; i += 32) {
        float4 x = in4[i];
        float4 dy = dy4[i];
        float4 g = g4[i];
        float4 dyg = make_float4(dy.x * g.x, dy.y * g.y, dy.z * g.z, dy.w * g.w);
        xCache[count] = x;
        dygCache[count] = dyg;
        count++;
        sumGradGammaX += (dyg.x * x.x + dyg.y * x.y) + (dyg.z * x.z + dyg.w * x.w);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sumGradGammaX += __shfl_xor_sync(0xffffffff, sumGradGammaX, offset);

    float scale = sumGradGammaX * invRms3 / (float)normalizedSize;
    for (int k = 0, i = lane; k < count; k++, i += 32) {
        float4 x = xCache[k];
        float4 dyg = dygCache[k];
        float4 o;
        o.x = dyg.x * invRms - x.x * scale;
        o.y = dyg.y * invRms - x.y * scale;
        o.z = dyg.z * invRms - x.z * scale;
        o.w = dyg.w * invRms - x.w * scale;
        dx4[i] = o;
    }
}

// RMS Normalization backward pass
// 1 block per batch element, 256 threads parallel reduce with float4 vectorization and warp-shuffle
extern ""C"" __global__ __launch_bounds__(256) void rmsnorm_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ input,
    const float* __restrict__ gamma, const float* __restrict__ saveRms,
    float* __restrict__ gradInput, float* __restrict__ gradGamma,
    int batchSize, int normalizedSize, float epsilon)
{
    __shared__ float warpS[8];
    int b = blockIdx.x;
    if (b >= batchSize) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    size_t base = (size_t)b * normalizedSize;

    float rms = saveRms[b];
    float invRms = 1.0f / rms;
    float invRms3 = invRms * invRms * invRms;
    float invN = 1.0f / (float)normalizedSize;

    const float* dyRow = gradOutput + base;
    const float* xRow = input + base;
    float* dxRow = gradInput + base;
    bool useVec4 = ((normalizedSize & 3) == 0) &&
                   ((((size_t)dyRow | (size_t)xRow | (size_t)gamma | (size_t)dxRow) & 15) == 0);

    float localSum = 0.0f;
    if (useVec4) {
        int vecN = normalizedSize >> 2;
        const float4* dy4Ptr = reinterpret_cast<const float4*>(dyRow);
        const float4* x4Ptr = reinterpret_cast<const float4*>(xRow);
        const float4* g4Ptr = reinterpret_cast<const float4*>(gamma);
        for (int i = tid; i < vecN; i += 256) {
            float4 dy4 = dy4Ptr[i];
            float4 x4 = x4Ptr[i];
            float4 g4 = g4Ptr[i];
            localSum += dy4.x * g4.x * x4.x + dy4.y * g4.y * x4.y + dy4.z * g4.z * x4.z + dy4.w * g4.w * x4.w;
        }
    } else {
        for (int i = tid; i < normalizedSize; i += 256) {
            localSum += dyRow[i] * gamma[i] * xRow[i];
        }
    }

    localSum = warpReduceSumNorm(localSum);
    if (lane == 0) warpS[warpId] = localSum;
    __syncthreads();
    if (warpId == 0) {
        float v = (lane < 8) ? warpS[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0) warpS[0] = v;
    }
    __syncthreads();
    float scale = warpS[0] * invRms3 * invN;

    if (useVec4) {
        int vecN = normalizedSize >> 2;
        const float4* dy4Ptr = reinterpret_cast<const float4*>(dyRow);
        const float4* x4Ptr = reinterpret_cast<const float4*>(xRow);
        const float4* g4Ptr = reinterpret_cast<const float4*>(gamma);
        float4* dx4Ptr = reinterpret_cast<float4*>(dxRow);
        for (int i = tid; i < vecN; i += 256) {
            float4 dy4 = dy4Ptr[i];
            float4 x4 = x4Ptr[i];
            float4 g4 = g4Ptr[i];
            float4 dx4;
            dx4.x = g4.x * dy4.x * invRms - x4.x * scale;
            dx4.y = g4.y * dy4.y * invRms - x4.y * scale;
            dx4.z = g4.z * dy4.z * invRms - x4.z * scale;
            dx4.w = g4.w * dy4.w * invRms - x4.w * scale;
            dx4Ptr[i] = dx4;
        }
    } else {
        for (int i = tid; i < normalizedSize; i += 256) {
            dxRow[i] = gamma[i] * dyRow[i] * invRms - xRow[i] * scale;
        }
    }
}

// RMS Normalization gradient accumulation for gamma
// 1 thread per feature, serial over batch
extern ""C"" __global__ __launch_bounds__(256) void rmsnorm_grad_gamma(
    const float* __restrict__ gradOutput, const float* __restrict__ input,
    const float* __restrict__ saveRms, float* __restrict__ gradGamma,
    int batchSize, int normalizedSize)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= normalizedSize) return;

    float dGamma = 0.0f;
    for (int b = 0; b < batchSize; b++) {
        int idx = b * normalizedSize + i;
        float rms = saveRms[b];
        float invRms = 1.0f / rms;
        dGamma += gradOutput[idx] * input[idx] * invRms;
    }
    gradGamma[i] = dGamma;
}

// LayerNorm's inverse std from the saved variance, invStd = 1 / sqrt(var + eps): the same three operations as the
// add_scalar, sqrt_vector and reciprocal_vector kernels (same compile flags), in one launch instead of three.
extern ""C"" __global__ __launch_bounds__(256) void layernorm_inverse_std(
    const float* __restrict__ variance, float* __restrict__ invStd, int rows, float epsilon)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float s = sqrtf(variance[i] + epsilon);
    invStd[i] = 1.0f / s;
}

// The inverse: LayerNorm's forward reports true variance, var = 1 / (invStd * invStd) - eps, in place -- the
// multiply_vectors, reciprocal_vector and sub_scalar kernels' arithmetic (same compile flags) in one launch.
extern ""C"" __global__ __launch_bounds__(256) void layernorm_variance_from_inverse_std(
    float* __restrict__ values, int rows, float epsilon)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    float inv = values[i];
    float squared = inv * inv;
    float r = 1.0f / squared;
    values[i] = r - epsilon;
}

// LayerNorm's affine gradients over [rows, cols], pass 1 of a deterministic two-pass column reduction. Block (32, 8)
// covers 32 columns of one chunk of rows: each warp reads 32 consecutive floats of a row (coalesced), each of the 8 row
// lanes sums its rows in order, and lane 0 adds the 8 lanes in a fixed order into partials[chunk][col] (gamma) and
// partials[chunks + chunk][col] (beta). The thread-per-column kernel ran on cols / 32 blocks -- 2 for a 64-wide model.
extern ""C"" __global__ __launch_bounds__(256) void layernorm_grad_params_partial(
    const float* __restrict__ gradOutput, const float* __restrict__ input,
    const float* __restrict__ saveMean, const float* __restrict__ saveInvVar,
    float* __restrict__ partials, int rows, int cols, int rowsPerChunk)
{
    __shared__ float sg[8][33];
    __shared__ float sb[8][33];
    int col = blockIdx.x * 32 + threadIdx.x;
    int chunk = blockIdx.y;
    int r0 = chunk * rowsPerChunk;
    int r1 = min(rows, r0 + rowsPerChunk);
    float g = 0.0f, b = 0.0f;
    if (col < cols)
    {
        for (int r = r0 + threadIdx.y; r < r1; r += 8)
        {
            int idx = r * cols + col;
            float dy = gradOutput[idx];
            float normalized = (input[idx] - saveMean[r]) * saveInvVar[r];
            g += dy * normalized;
            b += dy;
        }
    }
    sg[threadIdx.y][threadIdx.x] = g;
    sb[threadIdx.y][threadIdx.x] = b;
    __syncthreads();
    if (threadIdx.y == 0 && col < cols)
    {
        float tg = 0.0f, tb = 0.0f;
        for (int y = 0; y < 8; y++) { tg += sg[y][threadIdx.x]; tb += sb[y][threadIdx.x]; }
        partials[chunk * cols + col] = tg;
        partials[(gridDim.y + chunk) * cols + col] = tb;
    }
}

// Pass 2: each column's chunk partials summed in chunk order, then written to (or added to, for a gradient that
// already holds this step's contributions) gradGamma / gradBeta.
extern ""C"" __global__ __launch_bounds__(256) void layernorm_grad_params_finish(
    const float* __restrict__ partials, float* __restrict__ gradGamma, float* __restrict__ gradBeta,
    int cols, int chunks, int addGamma, int addBeta)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float g = 0.0f, b = 0.0f;
    for (int c = 0; c < chunks; c++)
    {
        g += partials[c * cols + col];
        b += partials[(chunks + c) * cols + col];
    }
    gradGamma[col] = addGamma ? gradGamma[col] + g : g;
    gradBeta[col] = addBeta ? gradBeta[col] + b : b;
}

// Column sums of a row-major [rows, cols] matrix (a linear layer's bias gradient), pass 1: the same deterministic
// (column tile x row chunk) blocking as layernorm_grad_params_partial, writing partials[chunk][col]. cuBLAS ran this
// as a ones-GEMV (gemv2N) at ~10 us for 2048 x 64..256.
extern ""C"" __global__ __launch_bounds__(256) void column_sum_partial(
    const float* __restrict__ input, float* __restrict__ partials, int rows, int cols, int rowsPerChunk)
{
    __shared__ float s[8][33];
    int col = blockIdx.x * 32 + threadIdx.x;
    int chunk = blockIdx.y;
    int r0 = chunk * rowsPerChunk;
    int r1 = min(rows, r0 + rowsPerChunk);
    float acc = 0.0f;
    if (col < cols)
        for (int r = r0 + threadIdx.y; r < r1; r += 8)
            acc += input[r * cols + col];
    s[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y == 0 && col < cols)
    {
        float t = 0.0f;
        for (int y = 0; y < 8; y++) t += s[y][threadIdx.x];
        partials[chunk * cols + col] = t;
    }
}

// A sum over a leading and a trailing block around one kept axis (a convolution's bias gradient): input viewed as
// [L, C, T]. Pass 1: block (c, chunk) sums channel c over rows [chunk * rowsPerChunk, +rowsPerChunk) -- each row a run
// of T contiguous floats -- by a fixed shared-memory tree, into partials[chunk * C + c].
extern ""C"" __global__ __launch_bounds__(256) void sum_around_kept_partial(
    const float* __restrict__ x, float* __restrict__ partials, int L, int C, int T, int rowsPerChunk)
{
    __shared__ float s[256];
    int c = blockIdx.x, chunk = blockIdx.y;
    int l0 = chunk * rowsPerChunk, l1 = min(L, l0 + rowsPerChunk);
    long long span = (long long)max(0, l1 - l0) * T;
    float acc = 0.0f;
    for (long long e = threadIdx.x; e < span; e += blockDim.x)
    {
        int l = l0 + (int)(e / T), t = (int)(e % T);
        acc += x[((long long)l * C + c) * T + t];
    }
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1)
    {
        if (threadIdx.x < o) s[threadIdx.x] += s[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[(long long)chunk * C + c] = s[0];
}

// Pass 2: each channel's partials summed in chunk order, times scale.
extern ""C"" __global__ __launch_bounds__(256) void sum_around_kept_finish(
    const float* __restrict__ partials, float* __restrict__ output, int C, int chunks, float scale)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float t = 0.0f;
    for (int k = 0; k < chunks; k++) t += partials[(long long)k * C + c];
    output[c] = scale * t;
}

// LayerNorm's whole backward over [rows, cols <= 32 * CPL] from the saved mean and VARIANCE, in one pass plus the
// layernorm_grad_params_finish reduce: block = 8 warps over one chunk of rows [chunk * rowsPerChunk, +rowsPerChunk),
// each warp taking every 8th row. Per row the warp holds the row in registers (CPL floats per lane), forms
// invStd = 1 / sqrt(var + eps) as layernorm_inverse_std does, writes (or adds) the input gradient
// dx = invStd * (g*dy - mean_c(g*dy) - xhat * mean_c(g*dy*xhat)) as layernorm_input_grad_add does, and accumulates
// gamma's dy*xhat and beta's dy per column. The 8 warps' column sums are added in warp order into
// partials[chunk][col] (gamma) and partials[chunks + chunk][col] (beta). All orders fixed: deterministic. Replaces
// the inverse-std, input-gradient and affine-partial launches (three dependent kernels) with one.
template <int CPL>
__device__ __forceinline__ void layernorm_backward_rows_body(
    const float* __restrict__ dy, const float* __restrict__ x, const float* __restrict__ gamma,
    const float* __restrict__ mean, const float* __restrict__ variance, float epsilon,
    float* __restrict__ dx, float* __restrict__ partials, int rows, int cols, int rowsPerChunk, int addInput)
{
    __shared__ float sg[8][CPL * 32];
    __shared__ float sb[8][CPL * 32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int chunk = blockIdx.x;
    int r0 = chunk * rowsPerChunk, r1 = min(rows, r0 + rowsPerChunk);
    float gam[CPL], ag[CPL], ab[CPL];
    #pragma unroll
    for (int j = 0; j < CPL; j++)
    {
        int c = lane + 32 * j;
        gam[j] = c < cols ? gamma[c] : 0.0f;
        ag[j] = 0.0f; ab[j] = 0.0f;
    }
    float invCols = 1.0f / cols;
    for (int r = r0 + warp; r < r1; r += 8)
    {
        const float* dyr = dy + (long long)r * cols;
        const float* xr = x + (long long)r * cols;
        float mu = mean[r];
        float is = 1.0f / sqrtf(variance[r] + epsilon);
        float d[CPL], xh[CPL];
        float s1 = 0.0f, s2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < CPL; j++)
        {
            int c = lane + 32 * j;
            d[j] = 0.0f; xh[j] = 0.0f;
            if (c < cols)
            {
                d[j] = dyr[c];
                xh[j] = (xr[c] - mu) * is;
                float gdy = gam[j] * d[j];
                s1 += gdy;
                s2 += gdy * xh[j];
                ag[j] += d[j] * xh[j];
                ab[j] += d[j];
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            s1 += __shfl_xor_sync(0xffffffff, s1, o);
            s2 += __shfl_xor_sync(0xffffffff, s2, o);
        }
        s1 *= invCols;
        s2 *= invCols;
        float* dxr = dx + (long long)r * cols;
        #pragma unroll
        for (int j = 0; j < CPL; j++)
        {
            int c = lane + 32 * j;
            if (c < cols)
            {
                float v = is * (gam[j] * d[j] - s1 - xh[j] * s2);
                dxr[c] = addInput ? dxr[c] + v : v;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < CPL; j++)
    {
        sg[warp][lane + 32 * j] = ag[j];
        sb[warp][lane + 32 * j] = ab[j];
    }
    __syncthreads();
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
    {
        float tg = 0.0f, tb = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) { tg += sg[w][c]; tb += sb[w][c]; }
        partials[(long long)chunk * cols + c] = tg;
        partials[(long long)(gridDim.x + chunk) * cols + c] = tb;
    }
}

#define LN_ROWS_KERNEL(NAME, CPL) \
extern ""C"" __global__ __launch_bounds__(256) void NAME( \
    const float* __restrict__ dy, const float* __restrict__ x, const float* __restrict__ gamma, \
    const float* __restrict__ mean, const float* __restrict__ variance, float epsilon, \
    float* __restrict__ dx, float* __restrict__ partials, int rows, int cols, int rowsPerChunk, int addInput) \
{ layernorm_backward_rows_body<CPL>(dy, x, gamma, mean, variance, epsilon, dx, partials, rows, cols, rowsPerChunk, addInput); }
LN_ROWS_KERNEL(layernorm_backward_rows2, 2)
LN_ROWS_KERNEL(layernorm_backward_rows4, 4)
LN_ROWS_KERNEL(layernorm_backward_rows8, 8)
LN_ROWS_KERNEL(layernorm_backward_rows16, 16)

// layernorm_backward_rows' reduce: one warp per column, its lanes striding over the chunk partials and a fixed xor-shuffle
// tree adding them (deterministic), gamma's then beta's. The thread-per-column finish summed 32 chunks serially per
// thread (~1.8 us for 64 columns).
extern ""C"" __global__ __launch_bounds__(256) void layernorm_grad_params_finish_warp(
    const float* __restrict__ partials, float* __restrict__ gradGamma, float* __restrict__ gradBeta,
    int cols, int chunks, int addGamma, int addBeta)
{
    int col = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (col >= cols) return;
    float g = 0.0f, b = 0.0f;
    for (int c = lane; c < chunks; c += 32)
    {
        g += partials[(long long)c * cols + col];
        b += partials[(long long)(chunks + c) * cols + col];
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        g += __shfl_xor_sync(0xffffffff, g, o);
        b += __shfl_xor_sync(0xffffffff, b, o);
    }
    if (lane == 0)
    {
        gradGamma[col] = addGamma ? gradGamma[col] + g : g;
        gradBeta[col] = addBeta ? gradBeta[col] + b : b;
    }
}

// LayerNorm's input gradient ADDED into gradInput, one warp per row of [rows, cols]:
// dx += invStd * (g*dy - mean_c(g*dy) - xhat * mean_c(g*dy*xhat)), xhat = (x - mean) * invStd. Lane-strided sums
// reduced by a fixed xor-shuffle tree: deterministic.
extern ""C"" __global__ __launch_bounds__(256) void layernorm_input_grad_add(
    const float* __restrict__ dy, const float* __restrict__ x, const float* __restrict__ gamma,
    const float* __restrict__ mean, const float* __restrict__ invStd, float* __restrict__ dx, int rows, int cols)
{
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* dyr = dy + (long long)row * cols;
    const float* xr = x + (long long)row * cols;
    float* dxr = dx + (long long)row * cols;
    float mu = mean[row], is = invStd[row];
    float s1 = 0.0f, s2 = 0.0f;
    for (int c = lane; c < cols; c += 32)
    {
        float gdy = gamma[c] * dyr[c];
        s1 += gdy;
        s2 += gdy * ((xr[c] - mu) * is);
    }
    for (int o = 16; o > 0; o >>= 1)
    {
        s1 += __shfl_xor_sync(0xffffffff, s1, o);
        s2 += __shfl_xor_sync(0xffffffff, s2, o);
    }
    float invCols = 1.0f / cols;
    s1 *= invCols;
    s2 *= invCols;
    for (int c = lane; c < cols; c += 32)
    {
        float gdy = gamma[c] * dyr[c];
        float xh = (xr[c] - mu) * is;
        dxr[c] += is * (gdy - s1 - xh * s2);
    }
}

// The gradient of a sum or mean over one middle block of axes: output[o, r, i] = scale * g[o, i] for an input viewed as
// [outer, reduced, inner], written (or added) in one pass -- a float4 per thread when inner is a multiple of four.
extern ""C"" __global__ __launch_bounds__(256) void broadcast_reduced_middle(
    const float* __restrict__ g, float* __restrict__ output, int outer, int reduced, int inner, float scale, int add)
{
    long long total = (long long)outer * reduced * inner;
    long long stride = (long long)gridDim.x * blockDim.x;
    if ((inner & 3) == 0)
    {
        long long quads = total >> 2;
        for (long long q = (long long)blockIdx.x * blockDim.x + threadIdx.x; q < quads; q += stride)
        {
            long long e = q << 2;
            int i = (int)(e % inner);
            long long o = e / ((long long)reduced * inner);
            float4 v = *reinterpret_cast<const float4*>(g + o * inner + i);
            float4 r = make_float4(scale * v.x, scale * v.y, scale * v.z, scale * v.w);
            float4* out = reinterpret_cast<float4*>(output + e);
            if (add) { float4 c = *out; r.x += c.x; r.y += c.y; r.z += c.z; r.w += c.w; }
            *out = r;
        }
        return;
    }
    for (long long e = (long long)blockIdx.x * blockDim.x + threadIdx.x; e < total; e += stride)
    {
        int i = (int)(e % inner);
        long long o = e / ((long long)reduced * inner);
        float r = scale * g[o * inner + i];
        output[e] = add ? output[e] + r : r;
    }
}

// Column sums of a short matrix (rows <= ColumnSumSmallMaxRows) in one launch: block (32 x 32) sums a 32-column
// tile, each of its 32 row lanes striding over the rows, then lane 0 adds the 32 lane sums in lane order
// (deterministic). Replaces the partial/finish pair, two dependent launches, where the rows are too few to need them.
extern ""C"" __global__ __launch_bounds__(1024) void column_sum_small(
    const float* __restrict__ input, float* __restrict__ output, int rows, int cols, int add)
{
    __shared__ float s[32][33];
    int col = blockIdx.x * 32 + threadIdx.x;
    float acc = 0.0f;
    if (col < cols)
    {
        #pragma unroll 4
        for (int r = threadIdx.y; r < rows; r += 32)
            acc += input[(long long)r * cols + col];
    }
    s[threadIdx.y][threadIdx.x] = acc;
    __syncthreads();
    if (threadIdx.y == 0 && col < cols)
    {
        float t = 0.0f;
        for (int y = 0; y < 32; y++) t += s[y][threadIdx.x];
        output[col] = add ? output[col] + t : t;
    }
}

// Pass 2: each column's partials summed in chunk order, written to (or added to) output.
extern ""C"" __global__ __launch_bounds__(256) void column_sum_finish(
    const float* __restrict__ partials, float* __restrict__ output, int cols, int chunks, int add)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= cols) return;
    float t = 0.0f;
    for (int c = 0; c < chunks; c++) t += partials[c * cols + col];
    output[col] = add ? output[col] + t : t;
}

// Soft-target softmax cross-entropy (IEngine.TensorSoftmaxCrossEntropy), forward pass 1: one warp per row of [rows, cols]
// writes rowStats[0..rows) = row max, [rows..2rows) = sum of targets / sum exp(z - max) (kept apart from the max so
// large equal logits do not lose log(sum) to float rounding), [2rows..3rows) = sum target * logSoftmax,
// [3rows..4rows) = 1 when the target row has mass. Lane-strided sums then a fixed xor-shuffle tree: deterministic.
extern ""C"" __global__ __launch_bounds__(256) void softmax_xent_rows(
    const float* __restrict__ logits, const float* __restrict__ target, float* __restrict__ rowStats, int rows, int cols)
{
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    const float* z = logits + (long long)row * cols;
    const float* t = target + (long long)row * cols;
    float m = -INFINITY;
    for (int c = lane; c < cols; c += 32) m = fmaxf(m, z[c]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, o));
    float s = 0.0f;
    for (int c = lane; c < cols; c += 32) s += expf(z[c] - m);
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffff, s, o);
    float logS = logf(s);
    float sum = 0.0f, dot = 0.0f, mass = 0.0f;
    for (int c = lane; c < cols; c += 32)
    {
        float tv = t[c];
        sum += tv;
        if (tv != 0.0f) dot += tv * ((z[c] - m) - logS);
        mass += fabsf(tv);
    }
    for (int o = 16; o > 0; o >>= 1)
    {
        sum += __shfl_xor_sync(0xffffffff, sum, o);
        dot += __shfl_xor_sync(0xffffffff, dot, o);
        mass += __shfl_xor_sync(0xffffffff, mass, o);
    }
    if (lane == 0)
    {
        rowStats[row] = m;
        rowStats[rows + row] = mass > 0.0f ? sum / s : 0.0f;
        rowStats[2 * rows + row] = dot;
        rowStats[3 * rows + row] = mass > 0.0f ? 1.0f : 0.0f;
    }
}

// Pass 2, one block of 256: loss[0] = -(sum of row dots) / count and count[0] = max(1, supervised rows), summed in a
// fixed order (strided per thread, then a shared-memory tree).
extern ""C"" __global__ __launch_bounds__(256) void softmax_xent_total(
    const float* __restrict__ rowStats, float* __restrict__ loss, float* __restrict__ count, int rows)
{
    __shared__ float sd[256];
    __shared__ float ss[256];
    int tid = threadIdx.x;
    float d = 0.0f, s = 0.0f;
    for (int r = tid; r < rows; r += 256) { d += rowStats[2 * rows + r]; s += rowStats[3 * rows + r]; }
    sd[tid] = d; ss[tid] = s;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1)
    {
        if (tid < w) { sd[tid] += sd[tid + w]; ss[tid] += ss[tid + w]; }
        __syncthreads();
    }
    if (tid == 0)
    {
        float cnt = fmaxf(ss[0], 1.0f);
        count[0] = cnt;
        loss[0] = -(sd[0] / cnt);
    }
}

// Backward: dLogits = gradOut / count * (softmax * sum of the row's targets - target), written or added.
extern ""C"" __global__ __launch_bounds__(256) void softmax_xent_backward(
    const float* __restrict__ logits, const float* __restrict__ target, const float* __restrict__ rowStats,
    const float* __restrict__ count, const float* __restrict__ gradOut, float* __restrict__ gradLogits,
    int rows, int cols, int add)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long n = (long long)rows * cols;
    if (i >= n) return;
    int row = (int)(i / cols);
    float g = gradOut[0] / count[0];
    float w = rowStats[rows + row];
        float v = g * ((w != 0.0f ? expf(logits[i] - rowStats[row]) * w : 0.0f) - target[i]);
    gradLogits[i] = add ? gradLogits[i] + v : v;
}
" + KernelSourceResources.Read("CudaBatchNormChannels.c");
        }

        public static string[] GetKernelNames()
        {
            return new[]
            {
                "batchnorm_forward",
                "batchnorm_inference",
                "batchnorm_backward",
                "batchnorm_fwd_reg1", "batchnorm_fwd_reg2", "batchnorm_fwd_reg4", "batchnorm_fwd_reg8",
                "batchnorm_bwd_reg1", "batchnorm_bwd_reg2", "batchnorm_bwd_reg4", "batchnorm_bwd_reg8",
                "batchnorm_fwd_relu_reg1", "batchnorm_fwd_relu_reg2", "batchnorm_fwd_relu_reg4", "batchnorm_fwd_relu_reg8",
                "batchnorm_bwd_relu_reg1", "batchnorm_bwd_relu_reg2", "batchnorm_bwd_relu_reg4", "batchnorm_bwd_relu_reg8",
                "batchnorm_bwd_relumask_reg1", "batchnorm_bwd_relumask_reg2", "batchnorm_bwd_relumask_reg4", "batchnorm_bwd_relumask_reg8",
                "batchnorm_fwd_addrelu_reg1", "batchnorm_fwd_addrelu_reg2", "batchnorm_fwd_addrelu_reg4", "batchnorm_fwd_addrelu_reg8",
                "batchnorm_bwd_addrelu_reg1", "batchnorm_bwd_addrelu_reg2", "batchnorm_bwd_addrelu_reg4", "batchnorm_bwd_addrelu_reg8",
                "batchnorm_split_stats", "batchnorm_fwd_split", "batchnorm_fwd_relu_split", "batchnorm_fwd_addrelu_split",
                "batchnorm_bwd_split_reduce", "batchnorm_bwd_split_apply",
                "batchnorm_bwd_relu_split_reduce", "batchnorm_bwd_relu_split_apply",
                "batchnorm_bwd_relumask_split_reduce", "batchnorm_bwd_relumask_split_apply",
                "batchnorm_fwd_leaky_reg1", "batchnorm_fwd_leaky_reg2", "batchnorm_fwd_leaky_reg4", "batchnorm_fwd_leaky_reg8",
                "batchnorm_bwd_leaky_reg1", "batchnorm_bwd_leaky_reg2", "batchnorm_bwd_leaky_reg4", "batchnorm_bwd_leaky_reg8",
                "batchnorm_bwd_leakymask_reg1", "batchnorm_bwd_leakymask_reg2", "batchnorm_bwd_leakymask_reg4",
                "batchnorm_bwd_leakymask_reg8",
                "batchnorm_fwd_leaky_split", "batchnorm_bwd_leaky_split_reduce", "batchnorm_bwd_leaky_split_apply",
                "batchnorm_bwd_leakymask_split_reduce", "batchnorm_bwd_leakymask_split_apply",
                "batchnorm_bwd_addrelu_split_reduce", "batchnorm_bwd_addrelu_split_apply",
                "batchnorm_nhwc_stats", "batchnorm_nhwc_finalize", "batchnorm_nhwc_apply",
                "batchnorm_nhwc_bwd_reduce", "batchnorm_nhwc_bwd_finalize", "batchnorm_nhwc_bwd_apply",
                "layernorm_forward",
                "layernorm_forward_vec4",
                "layernorm_forward_warp_vec4",
                "layernorm_backward",
                "layernorm_backward_warp_vec4",
                "layernorm_grad_params",
                "groupnorm_forward",
                "instancenorm_forward",
                "rmsnorm_forward",
                "rmsnorm_forward_vec4",
                "rmsnorm_forward_warp_vec4",
                "rmsnorm_backward",
                "rmsnorm_backward_warp_vec4",
                "rmsnorm_grad_gamma",
                "layernorm_inverse_std",
                "layernorm_variance_from_inverse_std",
                "layernorm_backward_rows2",
                "layernorm_backward_rows4",
                "layernorm_backward_rows8",
                "layernorm_backward_rows16",
                "layernorm_grad_params_finish_warp",
                "layernorm_grad_params_partial",
                "layernorm_grad_params_finish",
                "column_sum_partial",
                "column_sum_finish",
                "column_sum_small",
                "broadcast_reduced_middle",
                "layernorm_input_grad_add",
                "sum_around_kept_partial",
                "sum_around_kept_finish",
                "softmax_xent_rows",
                "softmax_xent_total",
                "softmax_xent_backward"
            };
        }
    }
}
