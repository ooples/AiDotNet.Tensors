// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CUDA neural network kernels - activation gradients, loss functions, optimizers.

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels
{
    /// <summary>
    /// CUDA kernels for neural network operations including activation gradients,
    /// loss functions, and optimizer step updates.
    /// </summary>
    internal static class CudaNeuralNetKernels
    {
        public static string GetSource()
        {
            return ExactFloatKernels.Cuda + global::AiDotNet.Tensors.Engines.Compilation.GeneratedKernels.GeneratedKernelUtf8.Decode(@"
#include <math.h>

// 1 - beta^t for the optimizer bias corrections, without cancellation. These modules compile with --use_fast_math,
// which maps powf to __powf: its ~1e-7 relative error, subtracted from 1, grows by 1/(1 - beta) (1000x for
// beta2 = 0.999 at step 1) and moved an AMSGrad step by 1.7e-4 relative. log1pf and expm1f are not remapped.
__device__ __forceinline__ float bias_correction(float beta, float t)
{
    // beta = 0 (a valid Adam setting): 1 - 0^t = 1 for t >= 1, without relying on log(0) = -inf.
    if (beta <= 0.0f) return 1.0f;
    return -expm1f(t * log1pf(-(1.0f - beta)));
}

// ===========================================================================
// ACTIVATION GRADIENT KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void relu_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = input[idx] > 0.0f ? gradOutput[idx] : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void sigmoid_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ output, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float s = output[idx];
    gradInput[idx] = gradOutput[idx] * s * (1.0f - s);
}

extern ""C"" __global__ __launch_bounds__(256) void tanh_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ output, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float t = output[idx];
    gradInput[idx] = gradOutput[idx] * (1.0f - t * t);
}

__device__ __forceinline__ float gelu_bwd_elem(float x)
{
    const float sqrt2OverPi = 0.7978845608f;
    const float coeff = 0.044715f;
    float inner = sqrt2OverPi * (x + coeff * x * x * x);
    float tanhVal = tanhf(inner);
    float sech2 = 1.0f - tanhVal * tanhVal;
    if (sech2 == 0.0f) return 0.5f * (1.0f + tanhVal);
    float dinnerDx = sqrt2OverPi * (1.0f + 3.0f * coeff * x * x);
    return 0.5f * (1.0f + tanhVal) + 0.5f * x * sech2 * dinnerDx;
}

extern ""C"" __global__ __launch_bounds__(256) void gelu_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = gradOutput[idx] * gelu_bwd_elem(input[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void gelu_backward_vec4(
    const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 g = reinterpret_cast<const float4*>(gradOutput)[idx];
    float4 x = reinterpret_cast<const float4*>(input)[idx];
    float4 r;
    r.x = g.x * gelu_bwd_elem(x.x);
    r.y = g.y * gelu_bwd_elem(x.y);
    r.z = g.z * gelu_bwd_elem(x.z);
    r.w = g.w * gelu_bwd_elem(x.w);
    reinterpret_cast<float4*>(gradInput)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void softmax_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ output, float* __restrict__ gradInput, int batchSize, int features)
{
    int batch = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch >= batchSize) return;

    int baseIdx = batch * features;
    float dot = 0.0f;
    for (int f = 0; f < features; f++) {
        dot += gradOutput[baseIdx + f] * output[baseIdx + f];
    }
    for (int f = 0; f < features; f++) {
        int idx = baseIdx + f;
        gradInput[idx] = output[idx] * (gradOutput[idx] - dot);
    }
}

// High-throughput Softmax backward: 1 block (256 threads) per row, float4 vectorized loads/stores,
// warp-shuffle (__shfl_down_sync) reduction, and single-pass register caching for features <= 1024.
extern ""C"" __global__ __launch_bounds__(256) void softmax_backward_vec4(
    const float* __restrict__ gradOutput, const float* __restrict__ output, float* __restrict__ gradInput, int batchSize, int features)
{
    int row = blockIdx.x;
    if (row >= batchSize) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;

    const float* dyRow = gradOutput + (size_t)row * features;
    const float* yRow = output + (size_t)row * features;
    float* dxRow = gradInput + (size_t)row * features;

    __shared__ float warpSums[8];

    // Fast single-pass register-cached path when features <= 1024 and 16-byte aligned (e.g. [4096, 768])
    if (features <= 1024 && (features & 3) == 0 &&
        (((size_t)dyRow | (size_t)yRow | (size_t)dxRow) & 15) == 0)
    {
        int vecCount = features >> 2;
        float4 dy4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 y4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float localDot = 0.0f;
        if (tid < vecCount) {
            dy4 = reinterpret_cast<const float4*>(dyRow)[tid];
            y4 = reinterpret_cast<const float4*>(yRow)[tid];
            localDot = dy4.x * y4.x + dy4.y * y4.y + dy4.z * y4.z + dy4.w * y4.w;
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            localDot += __shfl_down_sync(0xffffffff, localDot, offset);
        if (lane == 0) warpSums[warpId] = localDot;
        __syncthreads();
        if (warpId == 0) {
            float v = (lane < 8) ? warpSums[lane] : 0.0f;
            #pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1)
                v += __shfl_down_sync(0xffffffff, v, offset);
            if (lane == 0) warpSums[0] = v;
        }
        __syncthreads();
        float dot = warpSums[0];
        if (tid < vecCount) {
            float4 dx4;
            dx4.x = y4.x * (dy4.x - dot);
            dx4.y = y4.y * (dy4.y - dot);
            dx4.z = y4.z * (dy4.z - dot);
            dx4.w = y4.w * (dy4.w - dot);
            reinterpret_cast<float4*>(dxRow)[tid] = dx4;
        }
        return;
    }

    // General path: align row pointers to 16-byte boundary for float4 body (handles e.g. [256, 50257])
    int alignOffset = (int)((4 - (((size_t)dyRow >> 2) & 3)) & 3);
    bool sameAlign = ((((size_t)dyRow ^ (size_t)yRow) | ((size_t)dyRow ^ (size_t)dxRow)) & 15) == 0;
    int head = (sameAlign && alignOffset < features) ? alignOffset : 0;
    int vecCount = sameAlign ? ((features - head) >> 2) : 0;
    int tailStart = head + (vecCount << 2);

    float localDot = 0.0f;
    if (tid < head) {
        localDot += dyRow[tid] * yRow[tid];
    }
    if (vecCount > 0) {
        const float4* dy4Ptr = reinterpret_cast<const float4*>(dyRow + head);
        const float4* y4Ptr = reinterpret_cast<const float4*>(yRow + head);
        for (int i = tid; i < vecCount; i += 256) {
            float4 dy4 = dy4Ptr[i];
            float4 y4 = y4Ptr[i];
            localDot += dy4.x * y4.x + dy4.y * y4.y + dy4.z * y4.z + dy4.w * y4.w;
        }
    }
    for (int i = tailStart + tid; i < features; i += 256) {
        localDot += dyRow[i] * yRow[i];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        localDot += __shfl_down_sync(0xffffffff, localDot, offset);
    if (lane == 0) warpSums[warpId] = localDot;
    __syncthreads();
    if (warpId == 0) {
        float v = (lane < 8) ? warpSums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0) warpSums[0] = v;
    }
    __syncthreads();
    float dot = warpSums[0];

    if (tid < head) {
        dxRow[tid] = yRow[tid] * (dyRow[tid] - dot);
    }
    if (vecCount > 0) {
        const float4* dy4Ptr = reinterpret_cast<const float4*>(dyRow + head);
        const float4* y4Ptr = reinterpret_cast<const float4*>(yRow + head);
        float4* dx4Ptr = reinterpret_cast<float4*>(dxRow + head);
        for (int i = tid; i < vecCount; i += 256) {
            float4 dy4 = dy4Ptr[i];
            float4 y4 = y4Ptr[i];
            float4 dx4;
            dx4.x = y4.x * (dy4.x - dot);
            dx4.y = y4.y * (dy4.y - dot);
            dx4.z = y4.z * (dy4.z - dot);
            dx4.w = y4.w * (dy4.w - dot);
            dx4Ptr[i] = dx4;
        }
    }
    for (int i = tailStart + tid; i < features; i += 256) {
        dxRow[i] = yRow[i] * (dyRow[i] - dot);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void leaky_relu(
    const float* __restrict__ input, float* __restrict__ output, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x >= 0.0f ? x : alpha * x;
}

extern ""C"" __global__ __launch_bounds__(256) void leaky_relu_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = xf_gt(__float_as_uint(input[idx]), 0u) ? gradOutput[idx] : alpha * gradOutput[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void elu(
    const float* __restrict__ input, float* __restrict__ output, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x >= 0.0f ? x : alpha * expm1f(x);
}

extern ""C"" __global__ __launch_bounds__(256) void elu_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ input, const float* __restrict__ output, float* __restrict__ gradInput, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    gradInput[idx] = x > 0.0f ? gradOutput[idx] : gradOutput[idx] * (output[idx] + alpha);
}

extern ""C"" __global__ __launch_bounds__(256) void silu(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float sig = 1.0f / (1.0f + expf(-x));
    output[idx] = x * sig;
}

__device__ __forceinline__ float swish_bwd_elem(float x)
{
    float sig = 1.0f / (1.0f + __expf(-x));
    float swishVal = x * sig;
    return swishVal + sig * (1.0f - swishVal);
}

extern ""C"" __global__ __launch_bounds__(256) void swish_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = gradOutput[idx] * swish_bwd_elem(input[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void swish_backward_vec4(
    const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 g = reinterpret_cast<const float4*>(gradOutput)[idx];
    float4 x = reinterpret_cast<const float4*>(input)[idx];
    float4 r;
    r.x = g.x * swish_bwd_elem(x.x);
    r.y = g.y * swish_bwd_elem(x.y);
    r.z = g.z * swish_bwd_elem(x.z);
    r.w = g.w * swish_bwd_elem(x.w);
    reinterpret_cast<float4*>(gradInput)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void mish(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float sp = log1pf(expf(x));
    output[idx] = x * tanhf(sp);
}

// softplus is defined once, in CudaActivationKernels: a second softplus kernel here (compiled later) replaced it in the
// kernel cache, so the launched math depended on module registration order.

extern ""C"" __global__ __launch_bounds__(256) void hardswish(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float relu6 = fminf(fmaxf(x + 3.0f, 0.0f), 6.0f);
    output[idx] = x * relu6 / 6.0f;
}

// ===========================================================================
// LOSS FUNCTION KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void cross_entropy_loss(
    const float* __restrict__ predictions, const float* __restrict__ targets, float* __restrict__ loss,
    int batchSize, int numClasses)
{
    int batch = blockIdx.x * blockDim.x + threadIdx.x;
    if (batch >= batchSize) return;

    int baseIdx = batch * numClasses;
    float sampleLoss = 0.0f;
    for (int c = 0; c < numClasses; c++) {
        float pred = fmaxf(predictions[baseIdx + c], 1e-7f);
        sampleLoss -= targets[baseIdx + c] * logf(pred);
    }
    loss[batch] = sampleLoss;
}

extern ""C"" __global__ __launch_bounds__(256) void cross_entropy_backward_warp_vec4(
    const float* __restrict__ predictions, const float* __restrict__ targets, float* __restrict__ gradInput,
    int batchSize, int numClasses)
{
    long long warpId = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warpId >= (long long)batchSize) return;

    int vecN = numClasses >> 2;
    long long rowOff = warpId * numClasses;
    const float4* __restrict__ p4 = reinterpret_cast<const float4*>(predictions + rowOff);
    const float4* __restrict__ t4 = reinterpret_cast<const float4*>(targets + rowOff);
    float4* __restrict__ g4 = reinterpret_cast<float4*>(gradInput + rowOff);

    float4 pCache[8];
    float localMax = -INFINITY;
    int count = 0;
    for (int i = lane; i < vecN; i += 32) {
        float4 p = p4[i];
        pCache[count++] = p;
        localMax = fmaxf(localMax, fmaxf(fmaxf(p.x, p.y), fmaxf(p.z, p.w)));
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffff, localMax, offset));

    float sumExp = 0.0f;
    for (int k = 0, i = lane; k < count; k++, i += 32) {
        float4 p = pCache[k];
        float4 e = make_float4(expf(p.x - localMax), expf(p.y - localMax), expf(p.z - localMax), expf(p.w - localMax));
        pCache[k] = e;
        sumExp += (e.x + e.y) + (e.z + e.w);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sumExp += __shfl_xor_sync(0xffffffff, sumExp, offset);
    }

    float invSumExp = 1.0f / sumExp;
    float invBatch = 1.0f / (float)batchSize;
    for (int k = 0, i = lane; k < count; k++, i += 32) {
        float4 e = pCache[k];
        float4 t = t4[i];
        float4 o;
        o.x = (e.x * invSumExp - t.x) * invBatch;
        o.y = (e.y * invSumExp - t.y) * invBatch;
        o.z = (e.z * invSumExp - t.z) * invBatch;
        o.w = (e.w * invSumExp - t.w) * invBatch;
        g4[i] = o;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void cross_entropy_backward(
    const float* __restrict__ predictions, const float* __restrict__ targets, float* __restrict__ gradInput,
    int batchSize, int numClasses)
{
    int b = blockIdx.x;
    if (b >= batchSize) return;

    // CONTRACT: `predictions` are LOGITS. One block per batch row computes row max and sumExp once
    // via warp-shuffle + shared memory reduction in O(numClasses), then writes (softmax - target) / batchSize.
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int rowOffset = b * numClasses;
    __shared__ float warpBuf[8];
    __shared__ float sMax;
    __shared__ float sInvSumExp;

    float localMax = -INFINITY;
    for (int i = tid; i < numClasses; i += blockDim.x)
        localMax = fmaxf(localMax, predictions[rowOffset + i]);
    for (int offset = 16; offset > 0; offset >>= 1)
        localMax = fmaxf(localMax, __shfl_down_sync(0xffffffff, localMax, offset));
    if (lane == 0) warpBuf[warpId] = localMax;
    __syncthreads();
    if (warpId == 0) {
        float v = (lane < 8) ? warpBuf[lane] : -INFINITY;
        for (int offset = 4; offset > 0; offset >>= 1)
            v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
        if (lane == 0) sMax = v;
    }
    __syncthreads();
    float maxVal = sMax;

    float localSum = 0.0f;
    for (int i = tid; i < numClasses; i += blockDim.x)
        localSum += expf(predictions[rowOffset + i] - maxVal);
    for (int offset = 16; offset > 0; offset >>= 1)
        localSum += __shfl_down_sync(0xffffffff, localSum, offset);
    if (lane == 0) warpBuf[warpId] = localSum;
    __syncthreads();
    if (warpId == 0) {
        float v = (lane < 8) ? warpBuf[lane] : 0.0f;
        for (int offset = 4; offset > 0; offset >>= 1)
            v += __shfl_down_sync(0xffffffff, v, offset);
        if (lane == 0) sInvSumExp = 1.0f / v;
    }
    __syncthreads();

    float invSumExp = sInvSumExp;
    float invBatch = 1.0f / (float)batchSize;
    for (int i = tid; i < numClasses; i += blockDim.x) {
        int idx = rowOffset + i;
        float softmax = expf(predictions[idx] - maxVal) * invSumExp;
        gradInput[idx] = (softmax - targets[idx]) * invBatch;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void bce_loss(
    const float* __restrict__ predictions, const float* __restrict__ targets, float* __restrict__ loss, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float p = fmaxf(fminf(predictions[idx], 1.0f - 1e-7f), 1e-7f);
    float t = targets[idx];
    loss[idx] = -(t * logf(p) + (1.0f - t) * logf(1.0f - p));
}

extern ""C"" __global__ __launch_bounds__(256) void bce_backward(
    const float* __restrict__ predictions, const float* __restrict__ targets, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float p = fmaxf(fminf(predictions[idx], 1.0f - 1e-7f), 1e-7f);
    float t = targets[idx];
    gradInput[idx] = (p - t) / (p * (1.0f - p) * (float)size);
}

extern ""C"" __global__ __launch_bounds__(256) void mse_loss_elementwise(
    const float* __restrict__ predictions, const float* __restrict__ targets, float* __restrict__ loss, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float diff = predictions[idx] - targets[idx];
    loss[idx] = diff * diff;
}

extern ""C"" __global__ __launch_bounds__(256) void mse_backward(
    const float* __restrict__ predictions, const float* __restrict__ targets, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    gradInput[idx] = 2.0f * (predictions[idx] - targets[idx]) / (float)size;
}

extern ""C"" __global__ __launch_bounds__(256) void smooth_l1_loss(
    const float* __restrict__ predictions, const float* __restrict__ targets, float* __restrict__ loss,
    int size, float beta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float diff = fabsf(predictions[idx] - targets[idx]);
    loss[idx] = diff < beta ? 0.5f * diff * diff / beta : diff - 0.5f * beta;
}

extern ""C"" __global__ __launch_bounds__(256) void smooth_l1_backward(
    const float* __restrict__ predictions, const float* __restrict__ targets, float* __restrict__ gradInput,
    int size, float beta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float diff = predictions[idx] - targets[idx];
    float absDiff = fabsf(diff);
    float grad;
    if (absDiff < beta) {
        grad = diff / beta;
    } else {
        grad = diff > 0.0f ? 1.0f : -1.0f;
    }
    gradInput[idx] = grad / (float)size;
}

// ---------------------------------------------------------------------------
// Triplet Loss (for metric learning)
// Formula: loss = max(0, ||anchor - positive||² - ||anchor - negative||² + margin)
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void triplet_loss(
    const float* __restrict__ anchor, const float* __restrict__ positive, const float* __restrict__ negative,
    float* loss, int batchSize, int embeddingDim, float margin)
{
    int tripletIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (tripletIdx >= batchSize) return;

    int offset = tripletIdx * embeddingDim;

    // Compute squared distances
    float posDist2 = 0.0f;
    float negDist2 = 0.0f;
    for (int j = 0; j < embeddingDim; j++) {
        float diffPos = anchor[offset + j] - positive[offset + j];
        float diffNeg = anchor[offset + j] - negative[offset + j];
        posDist2 += diffPos * diffPos;
        negDist2 += diffNeg * diffNeg;
    }

    // max(0, pos_dist² - neg_dist² + margin)
    loss[tripletIdx] = fmaxf(0.0f, posDist2 - negDist2 + margin);
}

extern ""C"" __global__ __launch_bounds__(256) void triplet_loss_backward(
    const float* __restrict__ anchor, const float* __restrict__ positive, const float* __restrict__ negative,
    float* gradAnchor, float* gradPositive, float* gradNegative,
    int batchSize, int embeddingDim, float margin)
{
    int tripletIdx = blockIdx.x;
    int tid = threadIdx.x;

    // Block-level early exit is safe - entire block exits together
    if (tripletIdx >= batchSize) return;

    int offset = tripletIdx * embeddingDim;

    // First, compute squared distances (one thread computes, others wait)
    __shared__ float posDist2;
    __shared__ float negDist2;
    __shared__ int isActive;

    if (tid == 0) {
        posDist2 = 0.0f;
        negDist2 = 0.0f;
        for (int j = 0; j < embeddingDim; j++) {
            float diffPos = anchor[offset + j] - positive[offset + j];
            float diffNeg = anchor[offset + j] - negative[offset + j];
            posDist2 += diffPos * diffPos;
            negDist2 += diffNeg * diffNeg;
        }
        isActive = (posDist2 - negDist2 + margin) > 0.0f ? 1 : 0;
    }
    // All threads in block must reach this barrier (no early return before this)
    __syncthreads();

    // Striding loop: each thread processes multiple features when embeddingDim > blockDim.x
    float scale = 2.0f / (float)batchSize;
    for (int featureIdx = tid; featureIdx < embeddingDim; featureIdx += blockDim.x) {
        int globalIdx = offset + featureIdx;
        if (isActive) {
            float diffPos = anchor[globalIdx] - positive[globalIdx];
            float diffNeg = anchor[globalIdx] - negative[globalIdx];

            // d_loss/d_anchor = 2*(anchor - positive) - 2*(anchor - negative)
            gradAnchor[globalIdx] = scale * (diffPos - diffNeg);
            // d_loss/d_positive = -2*(anchor - positive)
            gradPositive[globalIdx] = -scale * diffPos;
            // d_loss/d_negative = 2*(anchor - negative)
            gradNegative[globalIdx] = scale * diffNeg;
        } else {
            gradAnchor[globalIdx] = 0.0f;
            gradPositive[globalIdx] = 0.0f;
            gradNegative[globalIdx] = 0.0f;
        }
    }
}

// ===========================================================================
// ADDITIONAL LOSS KERNELS
// ===========================================================================

// Huber Loss
extern ""C"" __global__ __launch_bounds__(256) void huber_loss_elementwise(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output,
    float delta, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    float abs_diff = fabsf(diff);
    if (abs_diff <= delta) {
        output[idx] = 0.5f * diff * diff;
    } else {
        output[idx] = delta * (abs_diff - 0.5f * delta);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void huber_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient,
    float delta, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    float abs_diff = fabsf(diff);
    if (abs_diff <= delta) {
        gradient[idx] = diff;
    } else {
        gradient[idx] = delta * ((diff > 0.0f) ? 1.0f : -1.0f);
    }
}

// Focal Loss
extern ""C"" __global__ __launch_bounds__(256) void focal_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output,
    float alpha, float gamma, float epsilon, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float pred = fmaxf(fminf(predicted[idx], 1.0f - epsilon), epsilon);
    float target = actual[idx];
    float ce = -logf(pred);
    float focal_weight = powf(1.0f - pred, gamma);
    output[idx] = alpha * focal_weight * target * ce;
}

extern ""C"" __global__ __launch_bounds__(256) void focal_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient,
    float alpha, float gamma, float epsilon, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float pred = fmaxf(fminf(predicted[idx], 1.0f - epsilon), epsilon);
    float target = actual[idx];
    float focal_weight = powf(1.0f - pred, gamma);
    float d_focal = gamma * powf(1.0f - pred, gamma - 1.0f);
    gradient[idx] = alpha * target * (d_focal * logf(pred) - focal_weight / pred);
}

// MAE Loss
extern ""C"" __global__ __launch_bounds__(256) void mae_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = fabsf(predicted[idx] - actual[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void mae_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    gradient[idx] = (diff > 0.0f) ? 1.0f : ((diff < 0.0f) ? -1.0f : 0.0f);
}

// Log-Cosh Loss
extern ""C"" __global__ __launch_bounds__(256) void log_cosh_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // Numerically stable: log(cosh(x)) = |x| + log1p(exp(-2|x|)) - log(2)
    // This avoids overflow that occurs with coshf(x) for |x| > ~20
    float x = predicted[idx] - actual[idx];
    float ax = fabsf(x);
    output[idx] = ax + log1pf(expf(-2.0f * ax)) - 0.69314718056f;
}

extern ""C"" __global__ __launch_bounds__(256) void log_cosh_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // Gradient of log(cosh(x)) is tanh(x), but guard for large inputs
    float x = predicted[idx] - actual[idx];
    gradient[idx] = (fabsf(x) > 20.0f) ? copysignf(1.0f, x) : tanhf(x);
}

// Quantile Loss
extern ""C"" __global__ __launch_bounds__(256) void quantile_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output,
    float quantile, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = actual[idx] - predicted[idx];
    output[idx] = (diff > 0.0f) ? quantile * diff : -(1.0f - quantile) * diff;
}

extern ""C"" __global__ __launch_bounds__(256) void quantile_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient,
    float quantile, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradient[idx] = (actual[idx] > predicted[idx]) ? -quantile : (1.0f - quantile);
}

// Hinge Loss
extern ""C"" __global__ __launch_bounds__(256) void hinge_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float margin = 1.0f - actual[idx] * predicted[idx];
    output[idx] = fmaxf(0.0f, margin);
}

extern ""C"" __global__ __launch_bounds__(256) void hinge_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float margin = actual[idx] * predicted[idx];
    gradient[idx] = (margin < 1.0f) ? -actual[idx] : 0.0f;
}

// Squared Hinge Loss
extern ""C"" __global__ __launch_bounds__(256) void squared_hinge_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float margin = fmaxf(0.0f, 1.0f - actual[idx] * predicted[idx]);
    output[idx] = margin * margin;
}

extern ""C"" __global__ __launch_bounds__(256) void squared_hinge_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float margin = fmaxf(0.0f, 1.0f - actual[idx] * predicted[idx]);
    gradient[idx] = -2.0f * actual[idx] * margin;
}

// Poisson Loss
extern ""C"" __global__ __launch_bounds__(256) void poisson_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output,
    float epsilon, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float pred = fmaxf(predicted[idx], epsilon);
    output[idx] = pred - actual[idx] * logf(pred);
}

extern ""C"" __global__ __launch_bounds__(256) void poisson_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient,
    float epsilon, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float pred = fmaxf(predicted[idx], epsilon);
    gradient[idx] = 1.0f - actual[idx] / pred;
}

// Exponential Loss
extern ""C"" __global__ __launch_bounds__(256) void exponential_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = expf(-actual[idx] * predicted[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void exponential_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradient[idx] = -actual[idx] * expf(-actual[idx] * predicted[idx]);
}

// Modified Huber Loss
extern ""C"" __global__ __launch_bounds__(256) void modified_huber_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float z = actual[idx] * predicted[idx];
    if (z >= 1.0f) {
        output[idx] = 0.0f;
    } else if (z >= -1.0f) {
        float temp = 1.0f - z;
        output[idx] = temp * temp;
    } else {
        output[idx] = -4.0f * z;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void modified_huber_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float z = actual[idx] * predicted[idx];
    if (z >= 1.0f) {
        gradient[idx] = 0.0f;
    } else if (z >= -1.0f) {
        gradient[idx] = -2.0f * actual[idx] * (1.0f - z);
    } else {
        gradient[idx] = -4.0f * actual[idx];
    }
}

// Categorical Cross-Entropy Loss
extern ""C"" __global__ __launch_bounds__(256) void categorical_cross_entropy_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output,
    float epsilon, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float pred = fmaxf(predicted[idx], epsilon);
    output[idx] = -actual[idx] * logf(pred);
}

extern ""C"" __global__ __launch_bounds__(256) void categorical_cross_entropy_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient,
    float epsilon, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float pred = fmaxf(predicted[idx], epsilon);
    gradient[idx] = -actual[idx] / pred;
}

// Charbonnier Loss
extern ""C"" __global__ __launch_bounds__(256) void charbonnier_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output,
    float epsilon, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    // eps*eps fused, as this kernel compiles: pinned, so a separately compiled copy rounds the same.
    output[idx] = sqrtf(fmaf(epsilon, epsilon, diff * diff)) - epsilon;
}

extern ""C"" __global__ __launch_bounds__(256) void charbonnier_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient,
    float epsilon, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    // eps*eps fused, as this kernel compiles: pinned, so a separately compiled copy rounds the same.
    gradient[idx] = diff / sqrtf(fmaf(epsilon, epsilon, diff * diff));
}

// Elastic Net Loss
extern ""C"" __global__ __launch_bounds__(256) void elastic_net_loss(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ output,
    float l1_weight, float l2_weight, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    float pred = predicted[idx];
    output[idx] = diff * diff + l1_weight * fabsf(pred) + l2_weight * pred * pred;
}

extern ""C"" __global__ __launch_bounds__(256) void elastic_net_gradient(
    const float* __restrict__ predicted, const float* __restrict__ actual, float* __restrict__ gradient,
    float l1_weight, float l2_weight, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float diff = predicted[idx] - actual[idx];
    float pred = predicted[idx];
    float sign_pred = (pred > 0.0f) ? 1.0f : ((pred < 0.0f) ? -1.0f : 0.0f);
    gradient[idx] = 2.0f * diff + l1_weight * sign_pred + 2.0f * l2_weight * pred;
}

// Contrastive Loss
// Contrastive loss (Hadsell et al.) over [batchSize, embeddingDim] embeddings, one thread per sample:
// L_b = (1 - y_b) * 0.5 * D^2 + y_b * 0.5 * max(0, margin - D)^2 with D = ||pred1_b - pred2_b||_2 (label 0 = similar,
// 1 = dissimilar). The previous kernel was elementwise (pred[idx] as a 1-D sample, label[idx] per element) and took
// (margin, size) while the backend passed (batchSize, embeddingDim, margin): margin got batchSize's bits as a float and
// the bound became embeddingDim, so it wrote past the batchSize-element output whenever embeddingDim > batchSize.
extern ""C"" __global__ __launch_bounds__(256) void contrastive_loss(
    const float* pred1, const float* pred2, const float* label, float* output,
    int batchSize, int embeddingDim, float margin)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batchSize) return;
    const float* p1 = pred1 + (long long)b * embeddingDim;
    const float* p2 = pred2 + (long long)b * embeddingDim;
    float distSq = 0.0f;
    for (int d = 0; d < embeddingDim; d++) { float diff = p1[d] - p2[d]; distSq += diff * diff; }
    float l = label[b];
    float marginDiff = fmaxf(0.0f, margin - sqrtf(distSq));
    output[b] = (1.0f - l) * 0.5f * distSq + l * 0.5f * marginDiff * marginDiff;
}

// Gradient of the batch mean of contrastive_loss, one thread per sample (the distance is per sample, so an element
// thread cannot compute it; the old kernel also read label[] at element indices past batchSize).
extern ""C"" __global__ __launch_bounds__(256) void contrastive_loss_backward(
    const float* pred1, const float* pred2, const float* label,
    float* grad1, float* grad2, int batchSize, int embeddingDim, float margin)
{
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batchSize) return;
    long long base = (long long)b * embeddingDim;
    float distSq = 0.0f;
    for (int d = 0; d < embeddingDim; d++) { float diff = pred1[base + d] - pred2[base + d]; distSq += diff * diff; }
    float dist = sqrtf(distSq);
    float l = label[b];
    float scale = 1.0f / (float)batchSize;
    // d/dpred1 of 0.5*D^2 is diff; of 0.5*max(0, m - D)^2 it is -(m - D) * diff / D while m > D.
    float coeff = (1.0f - l);
    float marginDiff = margin - dist;
    if (marginDiff > 0.0f && dist > 1e-7f) coeff -= l * marginDiff / dist;
    coeff *= scale;
    for (int d = 0; d < embeddingDim; d++)
    {
        float g = coeff * (pred1[base + d] - pred2[base + d]);
        grad1[base + d] = g;
        grad2[base + d] = -g;
    }
}

// ===========================================================================
// UTILITY KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void clamp(
    const float* input, float* output, float minVal, float maxVal, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    // The CPU clamp (ExactFloatKernels): x < lo ? lo : x, then above hi -> hi, decided on the bit patterns. NaN propagates
    // (fminf/fmaxf returned the bound), and fast math no longer flushes a subnormal or drops the sign of zero.
    output[idx] = xf_clampf(x, minVal, maxVal);
}

// Class-index gather for sparse cross-entropy: out[r] = values[r, round(cls[r])], or 0 when the class is outside
// [0, C) (an ignored target) or NaN. The class indices are read on the device each launch, so a replayed graph
// always gathers against the current targets.
extern ""C"" __global__ __launch_bounds__(256) void gather_class_values(
    const float* values, const float* cls, float* output, int rows, int numClasses)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float cf = cls[r];
    int c = isnan(cf) ? -1 : (int)rintf(cf);
    output[r] = (c >= 0 && c < numClasses) ? values[(long long)r * numClasses + c] : 0.0f;
}

// Embedding gather with FLOAT token ids (rounded on the device): out[i, d] = table[round(ids[i]), d], 0 for an id
// outside [0, vocab) or NaN. One thread per output element (coalesced), and the ids are read on the device, so the
// lookup needs no host conversion, works on device-resident ids, and replays against the current ids.
extern ""C"" __global__ __launch_bounds__(256) void embedding_forward_float_ids(
    const float* ids, const float* table, float* output, int numIndices, int embeddingDim, int vocabSize)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)numIndices * embeddingDim) return;
    int row = (int)(i / embeddingDim);
    int d = (int)(i - (long long)row * embeddingDim);
    float f = ids[row];
    int id = isnan(f) ? -1 : (int)rintf(f);
    output[i] = (id >= 0 && id < vocabSize) ? table[(long long)id * embeddingDim + d] : 0.0f;
}

// Backward of embedding_forward_float_ids: gradTable[round(ids[i]), d] += gradOut[i, d] (gradTable pre-zeroed).
// atomicAdd, so repeated ids accumulate; not bit-deterministic across runs (GpuDeterminism routes elsewhere).
extern ""C"" __global__ __launch_bounds__(256) void embedding_backward_float_ids(
    const float* gradOutput, const float* ids, float* gradTable, int numIndices, int embeddingDim, int vocabSize)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long long)numIndices * embeddingDim) return;
    int row = (int)(i / embeddingDim);
    int d = (int)(i - (long long)row * embeddingDim);
    float f = ids[row];
    int id = isnan(f) ? -1 : (int)rintf(f);
    if (id >= 0 && id < vocabSize) atomicAdd(&gradTable[(long long)id * embeddingDim + d], gradOutput[i]);
}

// Deterministic float-id embedding backward, pass 1: bitonic-sort positions by (id, position) into
// perm = links + 2 * numIndices (sortSize = next power of two >= numIndices slots), then link each id's run.
// O(N log^2 N) instead of an all-pairs scan; positions are distinct, so the order is total and deterministic.
__device__ __forceinline__ int emb_sort_id(const float* ids, int pos)
{
    float f = ids[pos];
    return isnan(f) ? -1 : (int)rintf(f);
}

// True when slot position a sorts strictly before b; padding slots (pos >= numIndices) sort after every real one.
__device__ __forceinline__ bool emb_sort_before(const float* ids, int a, int b, int numIndices)
{
    bool padA = a >= numIndices, padB = b >= numIndices;
    if (padA != padB) return padB;
    if (!padA)
    {
        int ia = emb_sort_id(ids, a), ib = emb_sort_id(ids, b);
        if (ia != ib) return ia < ib;
    }
    return a < b;
}

extern ""C"" __global__ __launch_bounds__(256) void embedding_float_ids_sort_init(
    int* links, int numIndices, int sortSize)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= sortSize) return;
    links[2 * (long long)numIndices + s] = s;
}

// One bitonic compare-exchange step (j, k); each pair is owned by its lower slot.
extern ""C"" __global__ __launch_bounds__(256) void embedding_float_ids_sort_step(
    const float* ids, int* links, int numIndices, int sortSize, int j, int k)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= sortSize) return;
    int partner = t ^ j;
    if (partner <= t) return;
    int* perm = links + 2 * (long long)numIndices;
    int a = perm[t], b = perm[partner];
    bool swap = (t & k) == 0 ? emb_sort_before(ids, b, a, numIndices) : emb_sort_before(ids, a, b, numIndices);
    if (swap) { perm[t] = b; perm[partner] = a; }
}

// links[i] = the next position with i's id (or -1); links[numIndices + i] = 1 when i is the id's first position.
extern ""C"" __global__ __launch_bounds__(256) void embedding_float_ids_links_from_sorted(
    const float* ids, int* links, int numIndices)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= numIndices) return;
    const int* perm = links + 2 * (long long)numIndices;
    int i = perm[s];
    int id = emb_sort_id(ids, i);
    links[i] = (s + 1 < numIndices && emb_sort_id(ids, perm[s + 1]) == id) ? perm[s + 1] : -1;
    links[numIndices + i] = (s == 0 || emb_sort_id(ids, perm[s - 1]) != id) ? 1 : 0;
}

// Pass 2: one thread per (first position, d) sums gradOut over that id's positions in ascending order and writes the
// table row -- a fixed summation order and no atomics, so the result is bit-identical run to run. gradTable is
// pre-zeroed (rows of ids that do not occur stay zero).
extern ""C"" __global__ __launch_bounds__(256) void embedding_backward_float_ids_det(
    const float* gradOutput, const float* ids, const int* links, float* gradTable,
    int numIndices, int embeddingDim, int vocabSize)
{
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (long long)numIndices * embeddingDim) return;
    int i = (int)(t / embeddingDim);
    int d = (int)(t - (long long)i * embeddingDim);
    if (links[numIndices + i] == 0) return;
    float f = ids[i];
    int id = isnan(f) ? -1 : (int)rintf(f);
    if (id < 0 || id >= vocabSize) return;
    float sum = 0.0f;
    for (int j = i; j >= 0; j = links[j]) sum += gradOutput[(long long)j * embeddingDim + d];
    gradTable[(long long)id * embeddingDim + d] = sum;
}

// Backward of gather_class_values: grad[r, c] = gradOut[r] when c == round(cls[r]), else 0. Writes every element,
// so the output needs no separate zero fill; each thread owns one element, so no atomics.
extern ""C"" __global__ __launch_bounds__(256) void scatter_class_grad(
    const float* gradOut, const float* cls, float* grad, int rows, int numClasses)
{
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)rows * numClasses;
    if (i >= total) return;
    int r = (int)(i / numClasses);
    int c = (int)(i - (long long)r * numClasses);
    float cf = cls[r];
    int t = isnan(cf) ? -1 : (int)rintf(cf);
    grad[i] = (t == c) ? gradOut[r] : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void l2_norm_squared(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x * x;
}

extern ""C"" __global__ __launch_bounds__(256) void scale(
    const float* input, float* output, float scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = input[idx] * scalar;
}

extern ""C"" __global__ __launch_bounds__(256) void copy_buffer(const float* src, float* dst, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    dst[idx] = src[idx];
}

// ===========================================================================
// COMPARISON KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void greater_than(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size)
{
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base >= size) return;
    if (base + 3 < size && ((((size_t)A | (size_t)B | (size_t)C) & 15u) == 0u)) {
        float4 a4 = __ldg(reinterpret_cast<const float4*>(A + base));
        float4 b4 = __ldg(reinterpret_cast<const float4*>(B + base));
        float4 c4;
        c4.x = xf_gtf(a4.x, b4.x);
        c4.y = xf_gtf(a4.y, b4.y);
        c4.z = xf_gtf(a4.z, b4.z);
        c4.w = xf_gtf(a4.w, b4.w);
        *reinterpret_cast<float4*>(C + base) = c4;
    } else {
        for (int k = 0; k < 4 && base + k < size; ++k) {
            C[base + k] = xf_gtf(A[base + k], B[base + k]);
        }
    }
}

extern ""C"" __global__ __launch_bounds__(256) void less_than(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size)
{
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base >= size) return;
    if (base + 3 < size && ((((size_t)A | (size_t)B | (size_t)C) & 15u) == 0u)) {
        float4 a4 = __ldg(reinterpret_cast<const float4*>(A + base));
        float4 b4 = __ldg(reinterpret_cast<const float4*>(B + base));
        float4 c4;
        c4.x = xf_ltf(a4.x, b4.x);
        c4.y = xf_ltf(a4.y, b4.y);
        c4.z = xf_ltf(a4.z, b4.z);
        c4.w = xf_ltf(a4.w, b4.w);
        *reinterpret_cast<float4*>(C + base) = c4;
    } else {
        for (int k = 0; k < 4 && base + k < size; ++k) {
            C[base + k] = xf_ltf(A[base + k], B[base + k]);
        }
    }
}

__device__ __forceinline__ float xf_eqf(float a, float b)
{
    unsigned int ab = __float_as_uint(a);
    unsigned int bb = __float_as_uint(b);
    unsigned int aa = ab & 0x7FFFFFFFu;
    unsigned int ba = bb & 0x7FFFFFFFu;
    bool eq = aa <= 0x7F800000u && ba <= 0x7F800000u
        && (ab == bb || ((aa | ba) == 0u));
    return eq ? 1.0f : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void equals(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size)
{
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base >= size) return;
    if (base + 3 < size && ((((size_t)A | (size_t)B | (size_t)C) & 15u) == 0u)) {
        float4 a4 = __ldg(reinterpret_cast<const float4*>(A + base));
        float4 b4 = __ldg(reinterpret_cast<const float4*>(B + base));
        float4 c4;
        c4.x = xf_eqf(a4.x, b4.x);
        c4.y = xf_eqf(a4.y, b4.y);
        c4.z = xf_eqf(a4.z, b4.z);
        c4.w = xf_eqf(a4.w, b4.w);
        *reinterpret_cast<float4*>(C + base) = c4;
    } else {
        for (int k = 0; k < 4 && base + k < size; ++k) {
            C[base + k] = xf_eqf(A[base + k], B[base + k]);
        }
    }
}

extern ""C"" __global__ __launch_bounds__(256) void where_cond(
    const float* condition, const float* A, const float* B, float* C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // condition != 0 on the bits (a flushed subnormal condition read as false), the operand passed through bit for bit.
    C[idx] = xf_selectf(condition[idx], A[idx], B[idx]);
}

// ===========================================================================
// STATISTICS KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void compute_mean_var(
    const float* input, float* mean, float* variance, int batchSize, int features)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= features) return;

    float sum = 0.0f;
    for (int b = 0; b < batchSize; b++) {
        sum += input[b * features + f];
    }
    float m = sum / (float)batchSize;
    mean[f] = m;

    float varSum = 0.0f;
    for (int b = 0; b < batchSize; b++) {
        float diff = input[b * features + f] - m;
        varSum += diff * diff;
    }
    variance[f] = varSum / (float)batchSize;
}

extern ""C"" __global__ __launch_bounds__(256) void argmax_axis(
    const float* input, float* indices, int outerSize, int axisSize)
{
    int outer = blockIdx.x * blockDim.x + threadIdx.x;
    if (outer >= outerSize) return;

    // The CPU scan, exact on the bit patterns (ExactFloatKernels): start at the first element and move only on a
    // strictly greater value, so the first of equal maxima wins, a later NaN is skipped and a leading NaN is kept.
    // A float compare flushed subnormals to ties under --use_fast_math.
    if (axisSize <= 0) { indices[outer] = 0.0f; return; }
    const unsigned int* row = reinterpret_cast<const unsigned int*>(input) + (size_t)outer * axisSize;
    unsigned int best = row[0];
    int maxIdx = 0;
    for (int i = 1; i < axisSize; i++) {
        unsigned int val = row[i];
        if (xf_gt(val, best)) {
            best = val;
            maxIdx = i;
        }
    }
    indices[outer] = (float)maxIdx;
}

extern ""C"" __global__ __launch_bounds__(256) void argmin_axis(
    const float* input, float* indices, int outerSize, int axisSize)
{
    int outer = blockIdx.x * blockDim.x + threadIdx.x;
    if (outer >= outerSize) return;

    // The CPU scan, as argmax_axis with a strictly smaller value.
    if (axisSize <= 0) { indices[outer] = 0.0f; return; }
    const unsigned int* row = reinterpret_cast<const unsigned int*>(input) + (size_t)outer * axisSize;
    unsigned int best = row[0];
    int minIdx = 0;
    for (int i = 1; i < axisSize; i++) {
        unsigned int val = row[i];
        if (xf_lt(val, best)) {
            best = val;
            minIdx = i;
        }
    }
    indices[outer] = (float)minIdx;
}

// argmax_axis / argmin_axis on wide rows: one 256-thread block per row instead of one thread per row. A single thread
// scanning a 49,152-wide vocabulary row took ~3 ms (the whole B=1 decode step's budget); the block reduces it in a few
// microseconds. Same answer as the scan, bit-exact: a leading NaN wins (nothing compares greater than it); otherwise
// the first index of the extreme over the non-NaN values, compared as exact bit keys (xf_key), so ties go to the
// smaller index and later NaNs are skipped. Each thread keeps the first extreme of its strided slice; merging two
// candidates takes the strictly better key, else the smaller index - associative, so the tree gives the scan's result.
extern ""C"" __global__ __launch_bounds__(256) void arg_extreme_axis_rows(
    const float* input, float* indices, int outerSize, int axisSize, int findMin)
{
    __shared__ int sKey[256];
    __shared__ int sIdx[256];
    int outer = blockIdx.x;
    if (outer >= outerSize) return;
    int tid = threadIdx.x;
    if (axisSize <= 0) { if (tid == 0) indices[outer] = 0.0f; return; }
    const unsigned int* row = reinterpret_cast<const unsigned int*>(input) + (size_t)outer * axisSize;
    if (xf_isnan(row[0])) { if (tid == 0) indices[outer] = 0.0f; return; }

    // The max of key' = findMin ? -key : key. |xf_key| <= 0x7F800000, so the negation cannot overflow.
    bool have = false;
    int bestKey = 0, bestIdx = 0;
    for (long long i = tid; i < axisSize; i += blockDim.x) {
        unsigned int v = row[i];
        if (xf_isnan(v)) continue;
        int key = findMin ? -xf_key(v) : xf_key(v);
        if (!have || key > bestKey) { have = true; bestKey = key; bestIdx = (int)i; }
    }
    sKey[tid] = have ? bestKey : (int)0x80000000;   // INT_MIN: below every finite or infinite key
    sIdx[tid] = have ? bestIdx : 0x7FFFFFFF;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            int k2 = sKey[tid + stride], i2 = sIdx[tid + stride];
            if (k2 > sKey[tid] || (k2 == sKey[tid] && i2 < sIdx[tid])) { sKey[tid] = k2; sIdx[tid] = i2; }
        }
        __syncthreads();
    }
    if (tid == 0) indices[outer] = (float)sIdx[0];
}

// Reduce-max along the innermost (contiguous) axis: output[outer] = max over the axisSize block.
// Mirrors argmax_axis but emits the max VALUE (not its index). Consumers: GumbelSoftmax / softmax-max
// subtraction, MelSpectrogram log-floor normalization, BinCount range sizing.
// The CPU ReduceMax scan, exact on the bit patterns: from -inf, take a value only when strictly greater, so the first
// of equal maxima (-0 before +0) is kept. A NaN anywhere in the row is the row's result, as for NumPy and PyTorch.
extern ""C"" __global__ __launch_bounds__(256) void max_axis(
    const float* input, float* output, int outerSize, int axisSize)
{
    int outer = blockIdx.x * blockDim.x + threadIdx.x;
    if (outer >= outerSize) return;

    const unsigned int* row = reinterpret_cast<const unsigned int*>(input) + (size_t)outer * axisSize;
    unsigned int best = 0xFF800000u;
    for (int i = 0; i < axisSize; i++) {
        if (xf_isnan(row[i])) { best = row[i]; break; }
        if (xf_gt(row[i], best)) best = row[i];
    }
    output[outer] = __uint_as_float(best);
}

// max_axis for long rows: one block per row, coalesced strided reads and a shared-memory reduction, with exactly
// max_axis's result (the CPU ReduceMax scan): the row's first NaN when it holds one, and of equal maxima the first
// (-0 before +0). Each thread scans its strided elements in order with the strictly-greater bit compare, stops at a
// NaN, and keeps the index of its pick; the reduction takes the other side's pick when it is a NaN with a lower index
// than a NaN of its own (or its own is no NaN), or else strictly greater, or equal with a lower index, so the block
// agrees with one in-order scan, bits included.
extern ""C"" __global__ __launch_bounds__(256) void max_axis_rows(
    const float* __restrict__ input, float* __restrict__ output, int outerSize, int axisSize)
{
    __shared__ unsigned int bestBits[256];
    __shared__ int bestIndex[256];
    int outer = blockIdx.x;
    if (outer >= outerSize) return;
    const unsigned int* row = reinterpret_cast<const unsigned int*>(input) + (size_t)outer * axisSize;
    unsigned int best = 0xFF800000u;
    int bestAt = 0x7FFFFFFF;
    // 64-bit index: an axis within blockDim.x of int.MaxValue steps an int index past it, which wraps negative and
    // still passes the bound. Every in-range index fits the int it is stored as.
    for (long long i = threadIdx.x; i < axisSize; i += blockDim.x)
    {
        unsigned int v = row[i];
        if (xf_isnan(v)) { best = v; bestAt = (int)i; break; }
        if (xf_gt(v, best)) { best = v; bestAt = (int)i; }
    }
    bestBits[threadIdx.x] = best;
    bestIndex[threadIdx.x] = bestAt;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
        {
            unsigned int mine = bestBits[threadIdx.x], other = bestBits[threadIdx.x + stride];
            int mineAt = bestIndex[threadIdx.x], otherAt = bestIndex[threadIdx.x + stride];
            bool mineNaN = xf_isnan(mine), otherNaN = xf_isnan(other);
            bool take = otherNaN
                ? (!mineNaN || otherAt < mineAt)
                : (!mineNaN && (xf_gt(other, mine) || (!xf_gt(mine, other) && otherAt < mineAt)));
            if (take)
            {
                bestBits[threadIdx.x] = other;
                bestIndex[threadIdx.x] = otherAt;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) output[outer] = __uint_as_float(bestBits[0]);
}

// Warp-per-row float4 (uint4) max_axis: 8 warps per 256-thread block, zero shared memory, exact NaN & tie-breaking.
// Backend parity follow-up: HIP shares this CUDA source via HipKernelSourceCompatibility; OpenCL, Metal,
// Vulkan, and WebGPU currently fall back to their existing axis-reduction/indexing kernels and are tracked
// for dedicated subgroup/vec4 parity kernels in a follow-up pass per backend.
extern ""C"" __global__ __launch_bounds__(256) void max_axis_rows_warp(
    const float* __restrict__ input, float* __restrict__ output, int outerSize, int axisSize)
{
    unsigned int warpGlobal = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warpGlobal >= (unsigned int)outerSize) return;
    unsigned int lane = threadIdx.x & 31;
    const unsigned int* row = reinterpret_cast<const unsigned int*>(input) + (size_t)warpGlobal * (unsigned int)axisSize;
    unsigned int best = 0xFF800000u;
    int bestAt = 0x7FFFFFFF;
    if ((((size_t)row) & 15ULL) == 0ULL)
    {
        unsigned int n4 = (unsigned int)axisSize >> 2;
        const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
        for (unsigned int i = lane; i < n4; i += 32)
        {
            uint4 v = __ldg(&row4[i]);
            int baseIdx = (int)(i << 2);
            if (xf_isnan(v.x)) { best = v.x; bestAt = baseIdx; break; }
            if (xf_gt(v.x, best)) { best = v.x; bestAt = baseIdx; }
            if (xf_isnan(v.y)) { best = v.y; bestAt = baseIdx + 1; break; }
            if (xf_gt(v.y, best)) { best = v.y; bestAt = baseIdx + 1; }
            if (xf_isnan(v.z)) { best = v.z; bestAt = baseIdx + 2; break; }
            if (xf_gt(v.z, best)) { best = v.z; bestAt = baseIdx + 2; }
            if (xf_isnan(v.w)) { best = v.w; bestAt = baseIdx + 3; break; }
            if (xf_gt(v.w, best)) { best = v.w; bestAt = baseIdx + 3; }
        }
        if (!xf_isnan(best))
        {
            unsigned int tail = n4 << 2;
            for (unsigned int i = tail + lane; i < (unsigned int)axisSize; i += 32)
            {
                unsigned int v = __ldg(&row[i]);
                if (xf_isnan(v)) { best = v; bestAt = (int)i; break; }
                if (xf_gt(v, best)) { best = v; bestAt = (int)i; }
            }
        }
    }
    else
    {
        for (unsigned int i = lane; i < (unsigned int)axisSize; i += 32)
        {
            unsigned int v = __ldg(&row[i]);
            if (xf_isnan(v)) { best = v; bestAt = (int)i; break; }
            if (xf_gt(v, best)) { best = v; bestAt = (int)i; }
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        unsigned int other = __shfl_xor_sync(0xFFFFFFFF, best, offset);
        int otherAt = __shfl_xor_sync(0xFFFFFFFF, bestAt, offset);
        bool mineNaN = xf_isnan(best), otherNaN = xf_isnan(other);
        bool take = otherNaN
            ? (!mineNaN || otherAt < bestAt)
            : (!mineNaN && (xf_gt(other, best) || (!xf_gt(best, other) && otherAt < bestAt)));
        if (take) { best = other; bestAt = otherAt; }
    }
    if (lane == 0) output[warpGlobal] = __uint_as_float(best);
}

// 2-stage split max/min reduction with uint4 vectorized loads (findMin: 0=max, 1=min).
extern ""C"" __global__ __launch_bounds__(256) void extreme_axis_rows_split(
    const float* __restrict__ input, float* __restrict__ partial,
    int reduceSize, int chunks, int chunkLen, int findMin)
{
    __shared__ unsigned int sBits[8];
    __shared__ int sAt[8];
    unsigned int chunk = blockIdx.x, row = blockIdx.y;
    size_t start = (size_t)chunk * (unsigned int)chunkLen;
    size_t end = start + (unsigned int)chunkLen;
    if (end > (size_t)(unsigned int)reduceSize) end = (size_t)(unsigned int)reduceSize;
    const unsigned int* rowPtr = reinterpret_cast<const unsigned int*>(input) + (size_t)row * (unsigned int)reduceSize;
    unsigned int identity = findMin ? 0x7F800000u : 0xFF800000u;
    unsigned int best = identity;
    int bestAt = 0x7FFFFFFF;
    if (start < end)
    {
        const unsigned int* chunkPtr = rowPtr + start;
        size_t len = end - start;
        if ((((size_t)chunkPtr) & 15ULL) == 0ULL && len >= 4)
        {
            size_t len4 = len >> 2;
            const uint4* __restrict__ ptr4 = reinterpret_cast<const uint4*>(chunkPtr);
            for (size_t i = threadIdx.x; i < len4; i += blockDim.x)
            {
                uint4 v = __ldg(&ptr4[i]);
                int baseIdx = (int)(i << 2);
                unsigned int vals[4] = { v.x, v.y, v.z, v.w };
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    unsigned int u = vals[k];
                    if (xf_isnan(u)) { best = u; bestAt = baseIdx + k; break; }
                    if (findMin ? xf_lt(u, best) : xf_gt(u, best)) { best = u; bestAt = baseIdx + k; }
                }
                if (xf_isnan(best)) break;
            }
            if (!xf_isnan(best))
            {
                size_t tail = len4 << 2;
                for (size_t i = tail + threadIdx.x; i < len; i += blockDim.x)
                {
                    unsigned int u = __ldg(&chunkPtr[i]);
                    if (xf_isnan(u)) { best = u; bestAt = (int)i; break; }
                    if (findMin ? xf_lt(u, best) : xf_gt(u, best)) { best = u; bestAt = (int)i; }
                }
            }
        }
        else
        {
            for (size_t i = threadIdx.x; i < len; i += blockDim.x)
            {
                unsigned int u = __ldg(&chunkPtr[i]);
                if (xf_isnan(u)) { best = u; bestAt = (int)i; break; }
                if (findMin ? xf_lt(u, best) : xf_gt(u, best)) { best = u; bestAt = (int)i; }
            }
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        unsigned int other = __shfl_xor_sync(0xFFFFFFFF, best, offset);
        int otherAt = __shfl_xor_sync(0xFFFFFFFF, bestAt, offset);
        bool mineNaN = xf_isnan(best), otherNaN = xf_isnan(other);
        bool better = findMin ? xf_lt(other, best) : xf_gt(other, best);
        bool worse  = findMin ? xf_lt(best, other) : xf_gt(best, other);
        bool take = otherNaN
            ? (!mineNaN || otherAt < bestAt)
            : (!mineNaN && (better || (!worse && otherAt < bestAt)));
        if (take) { best = other; bestAt = otherAt; }
    }
    unsigned int lane = threadIdx.x & 31;
    unsigned int wid = threadIdx.x >> 5;
    if (lane == 0) { sBits[wid] = best; sAt[wid] = bestAt; }
    __syncthreads();
    if (wid == 0)
    {
        unsigned int numWarps = (blockDim.x + 31) >> 5;
        best = lane < numWarps ? sBits[lane] : identity;
        bestAt = lane < numWarps ? sAt[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            unsigned int other = __shfl_xor_sync(0xFFFFFFFF, best, offset);
            int otherAt = __shfl_xor_sync(0xFFFFFFFF, bestAt, offset);
            bool mineNaN = xf_isnan(best), otherNaN = xf_isnan(other);
            bool better = findMin ? xf_lt(other, best) : xf_gt(other, best);
            bool worse  = findMin ? xf_lt(best, other) : xf_gt(best, other);
            bool take = otherNaN
                ? (!mineNaN || otherAt < bestAt)
                : (!mineNaN && (better || (!worse && otherAt < bestAt)));
            if (take) { best = other; bestAt = otherAt; }
        }
        if (lane == 0)
            partial[(size_t)row * (unsigned int)chunks + chunk] = __uint_as_float(best);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void extreme_axis_rows_merge(
    const float* __restrict__ partial, float* __restrict__ output, int outerSize, int chunks, int findMin)
{
    __shared__ unsigned int sBits[8];
    __shared__ int sAt[8];
    unsigned int row = blockIdx.x;
    if (row >= (unsigned int)outerSize) return;
    const unsigned int* rowPtr = reinterpret_cast<const unsigned int*>(partial) + (size_t)row * (unsigned int)chunks;
    unsigned int identity = findMin ? 0x7F800000u : 0xFF800000u;
    unsigned int best = identity;
    int bestAt = 0x7FFFFFFF;
    for (int i = threadIdx.x; i < chunks; i += blockDim.x)
    {
        unsigned int u = __ldg(&rowPtr[i]);
        if (xf_isnan(u)) { best = u; bestAt = i; break; }
        if (findMin ? xf_lt(u, best) : xf_gt(u, best)) { best = u; bestAt = i; }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        unsigned int other = __shfl_xor_sync(0xFFFFFFFF, best, offset);
        int otherAt = __shfl_xor_sync(0xFFFFFFFF, bestAt, offset);
        bool mineNaN = xf_isnan(best), otherNaN = xf_isnan(other);
        bool better = findMin ? xf_lt(other, best) : xf_gt(other, best);
        bool worse  = findMin ? xf_lt(best, other) : xf_gt(best, other);
        bool take = otherNaN
            ? (!mineNaN || otherAt < bestAt)
            : (!mineNaN && (better || (!worse && otherAt < bestAt)));
        if (take) { best = other; bestAt = otherAt; }
    }
    unsigned int lane = threadIdx.x & 31;
    unsigned int wid = threadIdx.x >> 5;
    if (lane == 0) { sBits[wid] = best; sAt[wid] = bestAt; }
    __syncthreads();
    if (wid == 0)
    {
        unsigned int numWarps = (blockDim.x + 31) >> 5;
        best = lane < numWarps ? sBits[lane] : identity;
        bestAt = lane < numWarps ? sAt[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            unsigned int other = __shfl_xor_sync(0xFFFFFFFF, best, offset);
            int otherAt = __shfl_xor_sync(0xFFFFFFFF, bestAt, offset);
            bool mineNaN = xf_isnan(best), otherNaN = xf_isnan(other);
            bool better = findMin ? xf_lt(other, best) : xf_gt(other, best);
            bool worse  = findMin ? xf_lt(best, other) : xf_gt(best, other);
            bool take = otherNaN
                ? (!mineNaN || otherAt < bestAt)
                : (!mineNaN && (better || (!worse && otherAt < bestAt)));
            if (take) { best = other; bestAt = otherAt; }
        }
        if (lane == 0) output[row] = __uint_as_float(best);
    }
}

// Warp-per-row uint4 argmax/argmin: 8 warps per 256-thread block, zero shared memory, exact tie-breaking & NaN semantics.
extern ""C"" __global__ __launch_bounds__(256) void arg_extreme_axis_rows_warp(
    const float* __restrict__ input, float* __restrict__ indices, int outerSize, int axisSize, int findMin)
{
    unsigned int warpGlobal = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warpGlobal >= (unsigned int)outerSize) return;
    unsigned int lane = threadIdx.x & 31;
    if (axisSize <= 0) { if (lane == 0) indices[warpGlobal] = 0.0f; return; }
    const unsigned int* row = reinterpret_cast<const unsigned int*>(input) + (size_t)warpGlobal * (unsigned int)axisSize;
    if (xf_isnan(__ldg(&row[0]))) { if (lane == 0) indices[warpGlobal] = 0.0f; return; }

    int bestKey = (int)0x80000000;
    int bestIdx = 0x7FFFFFFF;
    if ((((size_t)row) & 15ULL) == 0ULL)
    {
        unsigned int n4 = (unsigned int)axisSize >> 2;
        const uint4* __restrict__ row4 = reinterpret_cast<const uint4*>(row);
        for (unsigned int i = lane; i < n4; i += 32)
        {
            uint4 v = __ldg(&row4[i]);
            int baseIdx = (int)(i << 2);
            unsigned int vals[4] = { v.x, v.y, v.z, v.w };
            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                unsigned int u = vals[k];
                if (!xf_isnan(u))
                {
                    int key = findMin ? -xf_key(u) : xf_key(u);
                    if (key > bestKey) { bestKey = key; bestIdx = baseIdx + k; }
                }
            }
        }
        unsigned int tail = n4 << 2;
        for (unsigned int i = tail + lane; i < (unsigned int)axisSize; i += 32)
        {
            unsigned int u = __ldg(&row[i]);
            if (!xf_isnan(u))
            {
                int key = findMin ? -xf_key(u) : xf_key(u);
                if (key > bestKey) { bestKey = key; bestIdx = (int)i; }
            }
        }
    }
    else
    {
        for (unsigned int i = lane; i < (unsigned int)axisSize; i += 32)
        {
            unsigned int u = __ldg(&row[i]);
            if (!xf_isnan(u))
            {
                int key = findMin ? -xf_key(u) : xf_key(u);
                if (key > bestKey) { bestKey = key; bestIdx = (int)i; }
            }
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        int k2 = __shfl_xor_sync(0xFFFFFFFF, bestKey, offset);
        int i2 = __shfl_xor_sync(0xFFFFFFFF, bestIdx, offset);
        if (k2 > bestKey || (k2 == bestKey && i2 < bestIdx)) { bestKey = k2; bestIdx = i2; }
    }
    if (lane == 0) indices[warpGlobal] = (float)bestIdx;
}

// 2-stage split argmax/argmin with uint4 vectorized loads.
extern ""C"" __global__ __launch_bounds__(256) void arg_extreme_axis_rows_split(
    const float* __restrict__ input, int* __restrict__ partialKeys, int* __restrict__ partialIndices,
    int reduceSize, int chunks, int chunkLen, int findMin)
{
    __shared__ int sKey[8];
    __shared__ int sIdx[8];
    unsigned int chunk = blockIdx.x, row = blockIdx.y;
    size_t start = (size_t)chunk * (unsigned int)chunkLen;
    size_t end = start + (unsigned int)chunkLen;
    if (end > (size_t)(unsigned int)reduceSize) end = (size_t)(unsigned int)reduceSize;
    const unsigned int* rowPtr = reinterpret_cast<const unsigned int*>(input) + (size_t)row * (unsigned int)reduceSize;
    int bestKey = (int)0x80000000;
    int bestIdx = 0x7FFFFFFF;
    if (start < end)
    {
        const unsigned int* chunkPtr = rowPtr + start;
        size_t len = end - start;
        if ((((size_t)chunkPtr) & 15ULL) == 0ULL && len >= 4)
        {
            size_t len4 = len >> 2;
            const uint4* __restrict__ ptr4 = reinterpret_cast<const uint4*>(chunkPtr);
            for (size_t i = threadIdx.x; i < len4; i += blockDim.x)
            {
                uint4 v = __ldg(&ptr4[i]);
                int baseIdx = (int)(start + (i << 2));
                unsigned int vals[4] = { v.x, v.y, v.z, v.w };
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                {
                    unsigned int u = vals[k];
                    if (!xf_isnan(u))
                    {
                        int key = findMin ? -xf_key(u) : xf_key(u);
                        if (key > bestKey) { bestKey = key; bestIdx = baseIdx + k; }
                    }
                }
            }
            size_t tail = len4 << 2;
            for (size_t i = tail + threadIdx.x; i < len; i += blockDim.x)
            {
                unsigned int u = __ldg(&chunkPtr[i]);
                if (!xf_isnan(u))
                {
                    int key = findMin ? -xf_key(u) : xf_key(u);
                    if (key > bestKey) { bestKey = key; bestIdx = (int)(start + i); }
                }
            }
        }
        else
        {
            for (size_t i = threadIdx.x; i < len; i += blockDim.x)
            {
                unsigned int u = __ldg(&chunkPtr[i]);
                if (!xf_isnan(u))
                {
                    int key = findMin ? -xf_key(u) : xf_key(u);
                    if (key > bestKey) { bestKey = key; bestIdx = (int)(start + i); }
                }
            }
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        int k2 = __shfl_xor_sync(0xFFFFFFFF, bestKey, offset);
        int i2 = __shfl_xor_sync(0xFFFFFFFF, bestIdx, offset);
        if (k2 > bestKey || (k2 == bestKey && i2 < bestIdx)) { bestKey = k2; bestIdx = i2; }
    }
    unsigned int lane = threadIdx.x & 31;
    unsigned int wid = threadIdx.x >> 5;
    if (lane == 0) { sKey[wid] = bestKey; sIdx[wid] = bestIdx; }
    __syncthreads();
    if (wid == 0)
    {
        unsigned int numWarps = (blockDim.x + 31) >> 5;
        bestKey = lane < numWarps ? sKey[lane] : (int)0x80000000;
        bestIdx = lane < numWarps ? sIdx[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            int k2 = __shfl_xor_sync(0xFFFFFFFF, bestKey, offset);
            int i2 = __shfl_xor_sync(0xFFFFFFFF, bestIdx, offset);
            if (k2 > bestKey || (k2 == bestKey && i2 < bestIdx)) { bestKey = k2; bestIdx = i2; }
        }
        if (lane == 0)
        {
            size_t outIdx = (size_t)row * (unsigned int)chunks + chunk;
            partialKeys[outIdx] = bestKey;
            partialIndices[outIdx] = bestIdx;
        }
    }
}

extern ""C"" __global__ __launch_bounds__(256) void arg_extreme_axis_rows_merge(
    const float* __restrict__ input, const int* __restrict__ partialKeys, const int* __restrict__ partialIndices,
    float* __restrict__ indices, int outerSize, int reduceSize, int chunks)
{
    __shared__ int sKey[8];
    __shared__ int sIdx[8];
    unsigned int row = blockIdx.x;
    if (row >= (unsigned int)outerSize) return;
    const unsigned int* rowPtr = reinterpret_cast<const unsigned int*>(input) + (size_t)row * (unsigned int)reduceSize;
    if (xf_isnan(__ldg(&rowPtr[0]))) { if (threadIdx.x == 0) indices[row] = 0.0f; return; }

    size_t base = (size_t)row * (unsigned int)chunks;
    int bestKey = (int)0x80000000;
    int bestIdx = 0x7FFFFFFF;
    for (int i = threadIdx.x; i < chunks; i += blockDim.x)
    {
        int k = partialKeys[base + i];
        int idx = partialIndices[base + i];
        if (k > bestKey || (k == bestKey && idx < bestIdx)) { bestKey = k; bestIdx = idx; }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        int k2 = __shfl_xor_sync(0xFFFFFFFF, bestKey, offset);
        int i2 = __shfl_xor_sync(0xFFFFFFFF, bestIdx, offset);
        if (k2 > bestKey || (k2 == bestKey && i2 < bestIdx)) { bestKey = k2; bestIdx = i2; }
    }
    unsigned int lane = threadIdx.x & 31;
    unsigned int wid = threadIdx.x >> 5;
    if (lane == 0) { sKey[wid] = bestKey; sIdx[wid] = bestIdx; }
    __syncthreads();
    if (wid == 0)
    {
        unsigned int numWarps = (blockDim.x + 31) >> 5;
        bestKey = lane < numWarps ? sKey[lane] : (int)0x80000000;
        bestIdx = lane < numWarps ? sIdx[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            int k2 = __shfl_xor_sync(0xFFFFFFFF, bestKey, offset);
            int i2 = __shfl_xor_sync(0xFFFFFFFF, bestIdx, offset);
            if (k2 > bestKey || (k2 == bestKey && i2 < bestIdx)) { bestKey = k2; bestIdx = i2; }
        }
        if (lane == 0) indices[row] = (float)bestIdx;
    }
}

// ===========================================================================
// OPTIMIZER KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void sgd_step(
    float* param, const float* gradient, float* velocity,
    float learningRate, float momentum, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float v = momentum * velocity[idx] + grad;
    velocity[idx] = v;
    param[idx] -= learningRate * v;
}

extern ""C"" __global__ __launch_bounds__(256) void adam_step(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int t, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    m[idx] = mVal;
    v[idx] = vVal;

    // Guard against t==0 which causes division by zero
    int safe_t = t < 1 ? 1 : t;
    float mHat = mVal / bias_correction(beta1, (float)safe_t);
    float vHat = vVal / bias_correction(beta2, (float)safe_t);

    param[idx] -= learningRate * mHat / (sqrtf(vHat) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void adamw_step(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int t, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    m[idx] = mVal;
    v[idx] = vVal;

    // Guard against t==0 which causes division by zero
    int safe_t = t < 1 ? 1 : t;
    float mHat = mVal / bias_correction(beta1, (float)safe_t);
    float vHat = vVal / bias_correction(beta2, (float)safe_t);

    // AdamW: decoupled weight decay
    param[idx] -= learningRate * (mHat / (sqrtf(vHat) + epsilon) + weightDecay * param[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void rmsprop_step(
    float* param, const float* gradient, float* squaredAvg,
    float learningRate, float rho, float epsilon, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Update moving average of squared gradients
    float sqAvg = rho * squaredAvg[idx] + (1.0f - rho) * grad * grad;
    squaredAvg[idx] = sqAvg;

    // Update parameters
    param[idx] -= learningRate * grad / (sqrtf(sqAvg) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void adagrad_step(
    float* param, const float* gradient, float* accumulatedGrad,
    float learningRate, float epsilon, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Accumulate squared gradients
    float accum = accumulatedGrad[idx] + grad * grad;
    accumulatedGrad[idx] = accum;

    // Update parameters
    param[idx] -= learningRate * grad / (sqrtf(accum) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void nag_step(
    float* param, const float* gradient, float* velocity,
    float learningRate, float momentum, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Nesterov Accelerated Gradient (NAG):
    // Standard formulation matching PyTorch's Nesterov momentum:
    // v_t = momentum * v_{t-1} + grad
    // param = param - lr * (grad + momentum * v_t)
    float v = velocity[idx];
    float vNew = momentum * v + grad;
    velocity[idx] = vNew;

    // NAG update: apply gradient with lookahead via momentum
    param[idx] -= learningRate * (grad + momentum * vNew);
}

// LARS (Layer-wise Adaptive Rate Scaling) optimizer
// Reference: Large Batch Training of Convolutional Networks (You et al., 2017)
// Requires precomputed layer-wise norms: weightNorm = ||w||_2, gradNorm = ||g||_2
// Local learning rate: lr_local = trustCoeff * weightNorm / (gradNorm + weightDecay * weightNorm + eps)
extern ""C"" __global__ __launch_bounds__(256) void lars_step(
    float* param, const float* gradient, float* velocity,
    float learningRate, float momentum, float weightDecay, float trustCoeff,
    float weightNorm, float gradNorm, float epsilon, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float p = param[idx];

    // Compute LARS local learning rate from precomputed layer norms
    float localLr = learningRate;
    if (weightNorm > 0.0f && gradNorm > 0.0f) {
        float denom = gradNorm + weightDecay * weightNorm + epsilon;
        localLr = learningRate * trustCoeff * weightNorm / denom;
    }

    // Apply weight decay to gradient
    if (weightDecay > 0.0f) {
        grad += weightDecay * p;
    }

    // Update velocity with momentum (SGD with momentum)
    float v = momentum * velocity[idx] + localLr * grad;
    velocity[idx] = v;

    // Update parameters
    param[idx] = p - v;
}

extern ""C"" __global__ __launch_bounds__(256) void lamb_step(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, float trustRatio, int t, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float p = param[idx];

    // Adam-like moment updates
    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    m[idx] = mVal;
    v[idx] = vVal;

    // Bias correction
    // Guard against t==0 which causes division by zero
    int safe_t = t < 1 ? 1 : t;
    float mHat = mVal / bias_correction(beta1, (float)safe_t);
    float vHat = vVal / bias_correction(beta2, (float)safe_t);

    // LAMB: Adam update direction with weight decay
    float adamUpdate = mHat / (sqrtf(vHat) + epsilon);
    float update = adamUpdate + weightDecay * p;

    // Apply LAMB trust ratio to scale the update
    param[idx] = p - learningRate * trustRatio * update;
}

// Vanilla SGD update (no momentum)
extern ""C"" __global__ __launch_bounds__(256) void sgd_update(
    float* param, const float* gradient,
    float learningRate, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    param[idx] -= learningRate * grad;
}

// AdaDelta optimizer update
extern ""C"" __global__ __launch_bounds__(256) void adadelta_update(
    float* param, const float* gradient, float* accumGrad, float* accumUpdate,
    float rho, float epsilon, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float ag = rho * accumGrad[idx] + (1.0f - rho) * grad * grad;
    accumGrad[idx] = ag;

    float rmsUpdate = sqrtf(accumUpdate[idx] + epsilon);
    float rmsGrad = sqrtf(ag + epsilon);
    float update = (rmsUpdate / rmsGrad) * grad;

    accumUpdate[idx] = rho * accumUpdate[idx] + (1.0f - rho) * update * update;

    param[idx] -= update;
}

// AMSGrad optimizer update
extern ""C"" __global__ __launch_bounds__(256) void amsgrad_update(
    float* param, const float* gradient, float* m, float* v, float* vMax,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Guard against step==0 to prevent division-by-zero in bias correction
    int safe_step = (step < 1) ? 1 : step;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    v[idx] = vVal;

    float vMaxVal = fmaxf(vMax[idx], vVal);
    vMax[idx] = vMaxVal;

    float beta1Corr = bias_correction(beta1, (float)safe_step);
    float beta2Corr = bias_correction(beta2, (float)safe_step);
    float mHat = mVal / beta1Corr;
    float vMaxHat = vMaxVal / beta2Corr;

    param[idx] -= learningRate * mHat / (sqrtf(vMaxHat) + epsilon);
}

// AdaMax optimizer update
extern ""C"" __global__ __launch_bounds__(256) void adamax_update(
    float* param, const float* gradient, float* m, float* u,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Guard against step==0 to prevent division-by-zero in bias correction
    int safe_step = (step < 1) ? 1 : step;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    float uVal = fmaxf(beta2 * u[idx], fabsf(grad));
    u[idx] = uVal;

    float biasCorrection = bias_correction(beta1, (float)safe_step);

    param[idx] -= (learningRate / biasCorrection) * mVal / (uVal + epsilon);
}

// Lion optimizer update
extern ""C"" __global__ __launch_bounds__(256) void lion_update(
    float* param, const float* gradient, float* m,
    float learningRate, float beta1, float beta2, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float mVal = m[idx];

    float interp = beta1 * mVal + (1.0f - beta1) * grad;
    float update = (interp > 0.0f) ? 1.0f : ((interp < 0.0f) ? -1.0f : 0.0f);

    m[idx] = beta2 * mVal + (1.0f - beta2) * grad;

    if (weightDecay > 0.0f) {
        update += weightDecay * param[idx];
    }

    param[idx] -= learningRate * update;
}

// Nadam optimizer update
extern ""C"" __global__ __launch_bounds__(256) void nadam_update(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Guard against step==0 to prevent division-by-zero in bias correction
    int safe_step = (step < 1) ? 1 : step;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    v[idx] = vVal;

    float beta1Corr = bias_correction(beta1, (float)safe_step);
    float beta1CorrNext = bias_correction(beta1, (float)(safe_step + 1));
    float beta2Corr = bias_correction(beta2, (float)safe_step);
    float vHat = vVal / beta2Corr;

    // Nadam (Dozat 2016, Alg. 2, constant mu = beta1): the momentum look-ahead uses the NEXT step's bias
    // correction (1 - beta1^(t+1)), the current gradient this step's (1 - beta1^t). Matches PyTorch NAdam at
    // constant momentum and FusedOptimizer.NadamUpdateSimd.
    float mNesterov = beta1 * mVal / beta1CorrNext + (1.0f - beta1) * grad / beta1Corr;

    param[idx] -= learningRate * mNesterov / (sqrtf(vHat) + epsilon);
}

// FTRL optimizer update
extern ""C"" __global__ __launch_bounds__(256) void ftrl_update(
    float* param, const float* gradient, float* z, float* n,
    float learningRate, float l1Reg, float l2Reg, float beta, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float nVal = n[idx];
    float zVal = z[idx];
    float pVal = param[idx];

    float nNew = nVal + grad * grad;
    n[idx] = nNew;

    float sigma = (sqrtf(nNew) - sqrtf(nVal)) / learningRate;

    zVal = zVal + grad - sigma * pVal;
    z[idx] = zVal;

    float zSign = (zVal > 0.0f) ? 1.0f : ((zVal < 0.0f) ? -1.0f : 0.0f);
    float zAbs = fabsf(zVal);

    if (zAbs <= l1Reg) {
        param[idx] = 0.0f;
    } else {
        float denom = (beta + sqrtf(nNew)) / learningRate + l2Reg;
        param[idx] = -zSign * (zAbs - l1Reg) / denom;
    }
}

// ===========================================================================
// ADDITIONAL OPTIMIZER KERNELS
// ===========================================================================

// Proximal Gradient Descent with L1 regularization
extern ""C"" __global__ __launch_bounds__(256) void proximal_gradient_step(
    float* param, const float* gradient, 
    float learningRate, float l1Lambda, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    float p = param[idx] - learningRate * gradient[idx];
    // Soft thresholding for L1 regularization
    float threshold = l1Lambda * learningRate;
    if (p > threshold) {
        param[idx] = p - threshold;
    } else if (p < -threshold) {
        param[idx] = p + threshold;
    } else {
        param[idx] = 0.0f;
    }
}

// Conjugate Gradient update
extern ""C"" __global__ __launch_bounds__(256) void conjugate_gradient_step(
    float* param, float* direction, const float* gradient, 
    float* prevGradient, float beta, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    direction[idx] = -gradient[idx] + beta * direction[idx];
    param[idx] += alpha * direction[idx];
    prevGradient[idx] = gradient[idx];
}

// ---------------------------------------------------------------------------
// L-BFGS Two-Loop Recursion GPU Kernels
// ---------------------------------------------------------------------------
// These kernels provide GPU-accelerated primitives for L-BFGS optimization.
// The host orchestrates the sequential two-loop algorithm by calling these
// kernels in order. Each kernel is fully parallelized on GPU.
//
// Algorithm (host orchestration):
// 1. lbfgs_copy_vector: q = gradient
// 2. Backward loop (i = m-1 down to 0):
//    a. lbfgs_dot_product_reduce: compute s[i]·q, store in partial sums
//    b. Host: alpha[i] = rho[i] * dot_result
//    c. lbfgs_axpy: q = q - alpha[i] * y[i]
// 3. lbfgs_scale_vector: r = gamma * q (initial Hessian scaling)
// 4. Forward loop (i = 0 to m-1):
//    a. lbfgs_dot_product_reduce: compute y[i]·r
//    b. Host: beta = rho[i] * dot_result
//    c. lbfgs_axpy: r = r + (alpha[i] - beta) * s[i]
// 5. lbfgs_apply_direction: param = param - lr * r
// ---------------------------------------------------------------------------

// Copy vector: dst = src (used for q = gradient initialization)
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_copy_vector(
    const float* src, float* dst, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    dst[idx] = src[idx];
}

// Parallel reduction for dot product
// Computes partial sums that must be summed on host or with another kernel
// blockPartials[blockIdx.x] = sum of a[i]*b[i] for this block's elements
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_dot_product_reduce(
    const float* a, const float* b, float* blockPartials, int size)
{
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Load and compute product, or 0 if out of bounds
    sdata[tid] = (idx < size) ? (a[idx] * b[idx]) : 0.0f;
    __syncthreads();

    // Parallel reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    // Write this block's partial sum
    if (tid == 0) {
        blockPartials[blockIdx.x] = sdata[0];
    }
}

// Final reduction of block partial sums to single value
// Call with 1 block; handles numBlocks > blockDim.x via strided loop
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_reduce_partials(
    const float* blockPartials, float* result, int numBlocks)
{
    extern __shared__ float sdata[];

    unsigned int tid = threadIdx.x;

    // Each thread accumulates multiple partials if numBlocks > blockDim.x
    // This handles the case where we have more partial blocks than threads
    float sum = 0.0f;
    for (int i = tid; i < numBlocks; i += blockDim.x) {
        sum += blockPartials[i];
    }
    sdata[tid] = sum;
    __syncthreads();

    // Parallel reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        result[0] = sdata[0];
    }
}

// AXPY operation: y = y + alpha * x
// Used for q = q - alpha[i] * y[i] (with negative alpha)
// and r = r + (alpha[i] - beta) * s[i]
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_axpy(
    float* y, const float* x, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    y[idx] = y[idx] + alpha * x[idx];
}

// Scale and copy: dst = gamma * src
// Used for initial Hessian scaling: r = gamma * q
// where gamma = (s·y)/(y·y) for scaled identity initial Hessian
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_scale_vector(
    const float* src, float* dst, float gamma, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    dst[idx] = gamma * src[idx];
}

// Apply final L-BFGS direction to parameters
// param = param - learningRate * direction
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_apply_direction(
    float* param, const float* direction, float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    param[idx] = param[idx] - learningRate * direction[idx];
}

// Compute rho[i] = 1 / (y[i]·s[i]) for history storage
// This is computed once when adding to history
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_compute_rho(
    const float* dotProduct, float* rho)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        float dot = dotProduct[0];
        // Guard against division by zero
        rho[0] = (fabsf(dot) > 1e-10f) ? (1.0f / dot) : 0.0f;
    }
}

// Update history buffers s[newest] = x_new - x_old, y[newest] = g_new - g_old
extern ""C"" __global__ __launch_bounds__(256) void lbfgs_update_history(
    float* s_newest, float* y_newest,
    const float* x_new, const float* x_old,
    const float* g_new, const float* g_old,
    int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    s_newest[idx] = x_new[idx] - x_old[idx];
    y_newest[idx] = g_new[idx] - g_old[idx];
}

// BFGS update using diagonal Hessian approximation
// Note: Full BFGS requires O(n²) memory for dense Hessian inverse. This diagonal
// approximation enables efficient GPU parallelization while preserving per-parameter
// curvature scaling. For full matrix BFGS, use L-BFGS with two-loop recursion.
extern ""C"" __global__ __launch_bounds__(256) void bfgs_step(
    float* param, const float* gradient, const float* invHessianDiag,
    float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Diagonal quasi-Newton: x = x - lr * diag(H^-1) * g
    param[idx] -= learningRate * invHessianDiag[idx] * gradient[idx];
}

// Levenberg-Marquardt with damping
extern ""C"" __global__ __launch_bounds__(256) void levenberg_marquardt_step(
    float* param, const float* gradient, const float* hessianDiag,
    float lambda, float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    // Damped update: (H + λI)^-1 * g
    float dampedHess = hessianDiag[idx] + lambda;
    param[idx] -= learningRate * gradient[idx] / (dampedHess + 1e-8f);
}

// Trust Region update using diagonal Hessian approximation
// Uses per-parameter trust region constraint for GPU-parallel execution.
// Each parameter's step is independently bounded by trustRadius.
extern ""C"" __global__ __launch_bounds__(256) void trust_region_step(
    float* param, const float* gradient, const float* hessianDiag,
    float trustRadius, float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float hess = hessianDiag[idx];

    // Newton step with diagonal Hessian: step = -H^-1 * g
    float step = -grad / (hess + 1e-8f);

    // Apply per-parameter trust region constraint
    float stepMag = fabsf(step);
    if (stepMag > trustRadius) {
        step = (step / stepMag) * trustRadius;
    }

    param[idx] += learningRate * step;
}

// ADMM (Alternating Direction Method of Multipliers)
extern ""C"" __global__ __launch_bounds__(256) void admm_step(
    float* param, const float* gradient, float* dual, 
    const float* consensus, float rho, float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    // ADMM primal update: minimize f(x) + (rho/2)||x - z + u||^2
    float augmentedGrad = gradient[idx] + rho * (param[idx] - consensus[idx] + dual[idx]);
    param[idx] -= learningRate * augmentedGrad;
    
    // Dual update: u = u + (x - z)
    dual[idx] += param[idx] - consensus[idx];
}

// Newton's Method using diagonal Hessian approximation
// Uses per-parameter curvature (diagonal elements) for GPU-parallel second-order optimization.
// Damping parameter prevents instability when Hessian diagonal is near zero or negative.
extern ""C"" __global__ __launch_bounds__(256) void newton_method_step(
    float* param, const float* gradient, const float* hessianDiag,
    float learningRate, float damping, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Damped Newton step: x = x - lr * g / (H_ii + damping)
    float hess = hessianDiag[idx];
    param[idx] -= learningRate * gradient[idx] / (hess + damping);
}

// DFP (Davidon-Fletcher-Powell) - diagonal approximation
extern ""C"" __global__ __launch_bounds__(256) void dfp_step(
    float* param, const float* gradient, const float* invHessianDiag,
    float learningRate, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    
    // DFP update with diagonal approximation
    param[idx] -= learningRate * invHessianDiag[idx] * gradient[idx];
}

// Coordinate Descent (per-coordinate update)
// This kernel should be launched with <<<1, 1>>> since it updates a single coordinate
extern ""C"" __global__ __launch_bounds__(256) void coordinate_descent_step(
    float* param, const float* gradient,
    int coordinate, float learningRate, int size)
{
    // Only allow the first thread to execute to prevent data race
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    if (coordinate >= size) return;
    param[coordinate] -= learningRate * gradient[coordinate];
}

// ===========================================================================
// DROPOUT AND EMBEDDING KERNELS
// ===========================================================================

__device__ __forceinline__ float dropout_philox_mask(unsigned int idx, unsigned int key, float keepProb, float invKeep)
{
    unsigned int counter = idx;
    unsigned long long product = (unsigned long long)counter * 0xCD9E8D57u;
    counter = (unsigned int)(product >> 32) ^ key ^ (unsigned int)product;
    product = (unsigned long long)counter * 0xCD9E8D57u;
    counter = (unsigned int)(product >> 32) ^ (key + 1u) ^ (unsigned int)product;
    float u = (float)(counter >> 8) * (1.0f / 16777216.0f);
    return (u < keepProb) ? invKeep : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void dropout_fused_forward(
    const float* __restrict__ input, float* __restrict__ output, float* __restrict__ mask,
    int size, float keepProb, unsigned long long seed)
{
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base >= size) return;

    unsigned int key = (unsigned int)(seed ^ (seed >> 32));
    float invKeep = (keepProb > 1e-7f) ? (1.0f / keepProb) : 0.0f;

    if (base + 3 < size && ((((size_t)input | (size_t)output | (size_t)mask) & 15u) == 0u)) {
        float4 in4 = __ldg(reinterpret_cast<const float4*>(input + base));
        float4 m4;
        m4.x = dropout_philox_mask((unsigned int)(base + 0), key, keepProb, invKeep);
        m4.y = dropout_philox_mask((unsigned int)(base + 1), key, keepProb, invKeep);
        m4.z = dropout_philox_mask((unsigned int)(base + 2), key, keepProb, invKeep);
        m4.w = dropout_philox_mask((unsigned int)(base + 3), key, keepProb, invKeep);
        float4 out4;
        out4.x = in4.x * m4.x;
        out4.y = in4.y * m4.y;
        out4.z = in4.z * m4.z;
        out4.w = in4.w * m4.w;
        *reinterpret_cast<float4*>(mask + base) = m4;
        *reinterpret_cast<float4*>(output + base) = out4;
    } else {
        for (int k = 0; k < 4 && base + k < size; ++k) {
            int idx = base + k;
            float m = dropout_philox_mask((unsigned int)idx, key, keepProb, invKeep);
            mask[idx] = m;
            output[idx] = input[idx] * m;
        }
    }
}

extern ""C"" __global__ __launch_bounds__(256) void dropout_forward(
    const float* input, float* output, const float* mask,
    float scale, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = input[idx] * mask[idx] * scale;
}

extern ""C"" __global__ __launch_bounds__(256) void dropout_backward(
    const float* __restrict__ gradOutput, const float* __restrict__ mask, float* __restrict__ gradInput,
    float scale, int size)
{
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base >= size) return;
    if (base + 3 < size && ((((size_t)gradOutput | (size_t)mask | (size_t)gradInput) & 15u) == 0u)) {
        float4 g4 = __ldg(reinterpret_cast<const float4*>(gradOutput + base));
        float4 m4 = __ldg(reinterpret_cast<const float4*>(mask + base));
        float4 o4;
        o4.x = g4.x * m4.x * scale;
        o4.y = g4.y * m4.y * scale;
        o4.z = g4.z * m4.z * scale;
        o4.w = g4.w * m4.w * scale;
        *reinterpret_cast<float4*>(gradInput + base) = o4;
    } else {
        for (int k = 0; k < 4 && base + k < size; ++k) {
            gradInput[base + k] = gradOutput[base + k] * mask[base + k] * scale;
        }
    }
}

// ===========================================================================
// High-throughput last-axis CumSum: 1 block (256 threads = 8 warps) per row,
// float4 coalesced loads/stores (1024 elements/tile) + warp-shuffle scan.
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void cumsum_axis_warp_scan(
    const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int innerSize)
{
    int row = blockIdx.x;
    if (row >= outerSize) return;

    const float* in_row = input + (size_t)row * (size_t)innerSize;
    float* out_row = output + (size_t)row * (size_t)innerSize;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;

    __shared__ float warpTotals[8];
    __shared__ float warpOffsets[8];
    __shared__ float tileTotal;

    bool rowAligned = ((((size_t)in_row | (size_t)out_row) & 15u) == 0u);
    float carry = 0.0f;

    for (int tileStart = 0; tileStart < innerSize; tileStart += 1024) {
        int base = tileStart + tid * 4;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        bool fullVec = rowAligned && (base + 3 < innerSize);

        if (fullVec) {
            float4 v = *reinterpret_cast<const float4*>(in_row + base);
            v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
        } else if (base < innerSize) {
            v0 = in_row[base];
            if (base + 1 < innerSize) v1 = in_row[base + 1];
            if (base + 2 < innerSize) v2 = in_row[base + 2];
            if (base + 3 < innerSize) v3 = in_row[base + 3];
        }

        float s0 = v0;
        float s1 = s0 + v1;
        float s2 = s1 + v2;
        float s3 = s2 + v3;

        // Inclusive warp-level scan of s3 using warp shuffles
        float val = s3;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            float n = __shfl_up_sync(0xFFFFFFFFu, val, offset);
            if (lane >= offset) val += n;
        }

        if (lane == 31) {
            warpTotals[warpId] = val;
        }
        __syncthreads();

        // Warp 0 scans the 8 warp totals
        if (warpId == 0) {
            float w = (lane < 8) ? warpTotals[lane] : 0.0f;
            float wInc = w;
            #pragma unroll
            for (int offset = 1; offset < 8; offset <<= 1) {
                float n = __shfl_up_sync(0xFFFFFFFFu, wInc, offset);
                if (lane >= offset) wInc += n;
            }
            float wExcl = __shfl_up_sync(0xFFFFFFFFu, wInc, 1);
            if (lane == 0) wExcl = 0.0f;
            if (lane < 8) {
                warpOffsets[lane] = wExcl; // exclusive prefix for each warp
            }
            if (lane == 7) {
                tileTotal = wInc;
            }
        }
        __syncthreads();

        float prevVal = __shfl_up_sync(0xFFFFFFFFu, val, 1);
        float threadExcl = (lane == 0) ? 0.0f : prevVal;
        float threadPrefix = carry + warpOffsets[warpId] + threadExcl;
        s0 += threadPrefix;
        s1 += threadPrefix;
        s2 += threadPrefix;
        s3 += threadPrefix;

        if (fullVec) {
            float4 o4 = make_float4(s0, s1, s2, s3);
            *reinterpret_cast<float4*>(out_row + base) = o4;
        } else if (base < innerSize) {
            out_row[base] = s0;
            if (base + 1 < innerSize) out_row[base + 1] = s1;
            if (base + 2 < innerSize) out_row[base + 2] = s2;
            if (base + 3 < innerSize) out_row[base + 3] = s3;
        }

        if (tileStart + 1024 < innerSize) {
            carry += tileTotal;
            __syncthreads();
        }
    }
}

extern ""C"" __global__ __launch_bounds__(256) void embedding_forward(
    const int* indices, const float* embeddingTable, float* output,
    int numIndices, int embeddingDim)
{
    // indices is TRUE int32 (every caller uploads via CudaBackend.AllocateIntBuffer). The prior signature
    // `const float* indices` with `(int)indices[i]` float-interpreted the int32 bit pattern — small token IDs
    // became denormals→0 (wrong gather) and some patterns became negative/huge → OOB table read = a sticky
    // CUDA-700/900 that aborted CUDA-graph capture (#38). Same fix already applied to embedding_backward below.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numIndices) return;

    int idx = indices[i];
    for (int d = 0; d < embeddingDim; d++) {
        output[i * embeddingDim + d] = embeddingTable[idx * embeddingDim + d];
    }
}

extern ""C"" __global__ __launch_bounds__(256) void embedding_forward_vec4(
    const int* __restrict__ indices, const float4* __restrict__ embeddingTable,
    float4* __restrict__ output, int numIndices, int dimVec4)
{
    int row = blockIdx.x;
    if (row >= numIndices) return;
    int idx = indices[row];
    const float4* src = embeddingTable + (size_t)idx * dimVec4;
    float4* dst = output + (size_t)row * dimVec4;
    for (int d = threadIdx.x; d < dimVec4; d += blockDim.x) {
        dst[d] = __ldg(&src[d]);
    }
}

// CUDA AllocateIntBuffer uploads true int32 (see CudaBackend.AllocateIntBuffer(int[])).
// Declaring indices as int* (not float*) ensures correct reads; the prior signature
// of const float* with a (int) cast would float-interpret the int's bit pattern
// (denormal for small ints) and truncate to 0 — a long-standing bug surfaced by
// PR #390 review (issue #382).
extern ""C"" __global__ __launch_bounds__(256) void embedding_backward(
    const float* gradOutput, const int* indices, float* gradEmbedding,
    int numIndices, int embeddingDim, int vocabSize)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numIndices) return;

    int idx = indices[i];
    if (idx < 0 || idx >= vocabSize) return;
    for (int d = 0; d < embeddingDim; d++) {
        // Atomic add for thread safety. NON-DETERMINISTIC across runs (issue #382).
        atomicAdd(&gradEmbedding[idx * embeddingDim + d], gradOutput[i * embeddingDim + d]);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void embedding_backward_coop(
    const float* __restrict__ gradOutput, const int* __restrict__ indices,
    float* __restrict__ gradEmbedding, int numIndices, int embeddingDim, int vocabSize)
{
    int row = blockIdx.x;
    if (row >= numIndices) return;
    int idx = indices[row];
    if (idx < 0 || idx >= vocabSize) return;
    const float* src = gradOutput + (size_t)row * embeddingDim;
    float* dst = gradEmbedding + (size_t)idx * embeddingDim;
    for (int d = threadIdx.x; d < embeddingDim; d += blockDim.x) {
        atomicAdd(&dst[d], __ldg(&src[d]));
    }
}

// Embedding backward — bit-deterministic variant (issue #382).
// One thread per (v, d) output cell scans numIndices in fixed ascending order and
// accumulates contributions where indices[i] == v. No atomics; accumulation order is
// identical across runs.
extern ""C"" __global__ __launch_bounds__(256) void embedding_backward_deterministic(
    const float* gradOutput, const int* indices, float* gradEmbedding,
    int numIndices, int embeddingDim, int vocabSize)
{
    int v = blockIdx.y * blockDim.y + threadIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= vocabSize || d >= embeddingDim) return;

    float sum = 0.0f;
    for (int i = 0; i < numIndices; i++) {
        if (indices[i] == v) {
            sum += gradOutput[i * embeddingDim + d];
        }
    }
    // Plain assignment: this launch owns every (v, d) cell, so overwriting keeps
    // the kernel self-contained on reused buffers (no requirement that the caller
    // zero gradEmbedding first).
    gradEmbedding[v * embeddingDim + d] = sum;
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_add_1d(
    const float* __restrict__ source, const int* __restrict__ indices, float* __restrict__ destination,
    int sourceSize, int destSize)
{
    long long tid = ((long long)blockIdx.x * blockDim.x + threadIdx.x) << 2;
    long long stride = ((long long)gridDim.x * blockDim.x) << 2;
    long long srcN = (long long)sourceSize;
    for (long long i = tid; i < srcN; i += stride) {
        if (i + 3 < srcN) {
            int4 idxs = __ldg(reinterpret_cast<const int4*>(&indices[i]));
            float4 vals = __ldg(reinterpret_cast<const float4*>(&source[i]));
            if ((unsigned int)idxs.x < (unsigned int)destSize) atomicAdd(&destination[idxs.x], vals.x);
            if ((unsigned int)idxs.y < (unsigned int)destSize) atomicAdd(&destination[idxs.y], vals.y);
            if ((unsigned int)idxs.z < (unsigned int)destSize) atomicAdd(&destination[idxs.z], vals.z);
            if ((unsigned int)idxs.w < (unsigned int)destSize) atomicAdd(&destination[idxs.w], vals.w);
        } else {
            for (long long k = i; k < srcN; k++) {
                int idx = __ldg(&indices[k]);
                if ((unsigned int)idx < (unsigned int)destSize)
                    atomicAdd(&destination[idx], __ldg(&source[k]));
            }
        }
    }
}

// ===========================================================================
// TRANSPOSE KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void transpose_2d(
    const float* __restrict__ A, float* __restrict__ B, int rows, int cols)
{
    __shared__ float tile[32][33];
    // Diagonal block swizzling eliminates DRAM partition camping on power-of-2 strides (e.g. 2048x2048)
    int bIdxX, bIdxY;
    if (gridDim.x == gridDim.y) {
        bIdxY = blockIdx.x;
        bIdxX = (blockIdx.x + blockIdx.y) % gridDim.x;
    } else {
        int bid = blockIdx.x + gridDim.x * blockIdx.y;
        bIdxY = bid % gridDim.y;
        bIdxX = ((bid / gridDim.y) + bIdxY) % gridDim.x;
    }

    int x = bIdxX * 32 + threadIdx.x;
    int y = bIdxY * 32 + threadIdx.y;
    if (x < cols) {
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            int r = y + j;
            if (r < rows)
                tile[threadIdx.y + j][threadIdx.x] = __ldg(&A[(size_t)r * cols + x]);
        }
    }
    __syncthreads();
    int bx = bIdxY * 32 + threadIdx.x;
    int by = bIdxX * 32 + threadIdx.y;
    if (bx < rows) {
        #pragma unroll
        for (int j = 0; j < 32; j += 8) {
            int c = by + j;
            if (c < cols)
                B[(size_t)c * rows + bx] = tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

extern ""C"" __global__ __launch_bounds__(256) void batched_transpose(
    const float* __restrict__ A, float* __restrict__ B, int batch, int rows, int cols)
{
    __shared__ float tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    int bx = blockIdx.y * 32 + threadIdx.x;
    int by = blockIdx.x * 32 + threadIdx.y;
    size_t sliceStride = (size_t)rows * cols;

    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int b = blockIdx.z; b < batch; b += gridDim.z) {
        const float* __restrict__ Ab = A + (size_t)b * sliceStride;
        float* __restrict__ Bb = B + (size_t)b * sliceStride;
        if (x < cols) {
            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                int r = y + j;
                if (r < rows)
                    tile[threadIdx.y + j][threadIdx.x] = __ldg(&Ab[(size_t)r * cols + x]);
            }
        }
        __syncthreads();
        if (bx < rows) {
            #pragma unroll
            for (int j = 0; j < 32; j += 8) {
                int c = by + j;
                if (c < cols)
                    Bb[(size_t)c * rows + bx] = tile[threadIdx.x][threadIdx.y + j];
            }
        }
        __syncthreads();
    }
}

// Rectangular N-d slice (rank <= 8) in ONE launch: each thread maps its index in the slice [outDims] to the
// element at (starts + coords) of the full tensor. scatter == 0 gathers full -> slice (TensorSlice forward);
// scatter != 0 writes slice -> full (slice backward into a zero-filled gradient). Dims, strides and starts ride
// in a by-value parameter struct, so the launch is graph-capturable and needs no device metadata buffer.
struct RectSliceMeta { int rank; int total; int outDims[8]; int fullStrides[8]; int starts[8]; };
extern ""C"" __global__ __launch_bounds__(256) void rect_slice_nd(
    float* full, float* slice, RectSliceMeta m, int scatter)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m.total) return;
    int remaining = idx;
    int offset = 0;
    for (int d = m.rank - 1; d >= 0; d--)
    {
        int c = remaining % m.outDims[d];
        remaining /= m.outDims[d];
        offset += (m.starts[d] + c) * m.fullStrides[d];
    }
    if (scatter) full[offset] = slice[idx];
    else slice[idx] = full[offset];
}
// General permute for arbitrary axis permutations
// Supports up to 8 dimensions
extern ""C"" __global__ __launch_bounds__(256) void permute_general(
    const float* input, float* output,
    const int* inputStrides, const int* outputStrides, const int* permutation,
    int ndims, int totalSize)
{
    int outIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (outIdx >= totalSize) return;

    // Compute multi-dimensional output indices
    int remaining = outIdx;
    int inputIdx = 0;

    // Unroll for common dimensions (up to 8)
    int outCoords[8];
    for (int d = 0; d < ndims; d++)
    {
        outCoords[d] = remaining / outputStrides[d];
        remaining = remaining % outputStrides[d];
    }

    // Apply inverse permutation to get input coordinates and compute input index
    for (int d = 0; d < ndims; d++)
    {
        int inputDim = permutation[d];
        inputIdx += outCoords[d] * inputStrides[inputDim];
    }

    output[outIdx] = input[inputIdx];
}

// Specialized 4D permute with scalar stride arguments (no global memory stride lookups)
extern ""C"" __global__ __launch_bounds__(256) void permute_4d(
    const float* __restrict__ input, float* __restrict__ output,
    int outD1, int outD2, int outD3,
    int inS0, int inS1, int inS2, int inS3,
    int totalSize)
{
    int outIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (outIdx >= totalSize) return;
    int t = outIdx;
    int c3 = t % outD3; t /= outD3;
    int c2 = t % outD2; t /= outD2;
    int c1 = t % outD1;
    int c0 = t / outD1;
    output[outIdx] = __ldg(&input[c0 * inS0 + c1 * inS1 + c2 * inS2 + c3 * inS3]);
}

// ===========================================================================
// LSTM KERNELS
// ===========================================================================

// LSTM cell forward pass
// Computes gates and cell/hidden states for a single timestep
// Gates: i=input, f=forget, g=cell candidate, o=output
// Formulas:
//   i = sigmoid(Wi*x + Ui*h_prev + bi)
//   f = sigmoid(Wf*x + Uf*h_prev + bf)
//   g = tanh(Wg*x + Ug*h_prev + bg)
//   o = sigmoid(Wo*x + Uo*h_prev + bo)
//   c = f * c_prev + i * g
//   h = o * tanh(c)
extern ""C"" __global__ __launch_bounds__(256) void lstm_cell_forward(
    const float* gates,      // Pre-computed gates: [batch, 4*hidden] = Wi*x + Ui*h + b
    const float* cellPrev,   // Previous cell state: [batch, hidden]
    float* cellNext,         // Output cell state: [batch, hidden]
    float* hiddenNext,       // Output hidden state: [batch, hidden]
    float* gateActivations,  // Store activated gates for backward: [batch, 4*hidden]
    int batchSize, int hiddenSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batchSize * hiddenSize;
    if (idx >= totalSize) return;

    int b = idx / hiddenSize;
    int h = idx % hiddenSize;
    int gateOffset = b * 4 * hiddenSize;

    // Load pre-activated gates
    float gi = gates[gateOffset + h];                    // input gate
    float gf = gates[gateOffset + hiddenSize + h];       // forget gate
    float gg = gates[gateOffset + 2 * hiddenSize + h];   // cell candidate
    float go = gates[gateOffset + 3 * hiddenSize + h];   // output gate

    // Apply activations
    float i = 1.0f / (1.0f + expf(-gi));  // sigmoid
    float f = 1.0f / (1.0f + expf(-gf));  // sigmoid
    float g = tanhf(gg);                   // tanh
    float o = 1.0f / (1.0f + expf(-go));  // sigmoid

    // Compute new cell state
    float cPrev = cellPrev[idx];
    float c = f * cPrev + i * g;

    // Compute new hidden state
    float tanhC = tanhf(c);
    float hNew = o * tanhC;

    // Store outputs
    cellNext[idx] = c;
    hiddenNext[idx] = hNew;

    // Store activated gates for backward pass
    gateActivations[gateOffset + h] = i;
    gateActivations[gateOffset + hiddenSize + h] = f;
    gateActivations[gateOffset + 2 * hiddenSize + h] = g;
    gateActivations[gateOffset + 3 * hiddenSize + h] = o;
}

// LSTM cell backward pass
// Computes gradients for gates, cell state, and hidden state
extern ""C"" __global__ __launch_bounds__(256) void lstm_cell_backward(
    const float* gradHidden,      // Gradient from next layer/timestep: [batch, hidden]
    const float* gradCellNext,    // Gradient of cell from next timestep: [batch, hidden]
    const float* gateActivations, // Stored activated gates: [batch, 4*hidden]
    const float* cellPrev,        // Previous cell state: [batch, hidden]
    const float* cellNext,        // Current cell state: [batch, hidden]
    float* gradGates,             // Output: gradient of pre-activation gates: [batch, 4*hidden]
    float* gradCellPrev,          // Output: gradient of previous cell: [batch, hidden]
    int batchSize, int hiddenSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batchSize * hiddenSize;
    if (idx >= totalSize) return;

    int b = idx / hiddenSize;
    int h = idx % hiddenSize;
    int gateOffset = b * 4 * hiddenSize;

    // Load activated gates
    float i = gateActivations[gateOffset + h];
    float f = gateActivations[gateOffset + hiddenSize + h];
    float g = gateActivations[gateOffset + 2 * hiddenSize + h];
    float o = gateActivations[gateOffset + 3 * hiddenSize + h];

    // Load cell states
    float cPrev = cellPrev[idx];
    float c = cellNext[idx];
    float tanhC = tanhf(c);

    // Gradient from hidden state output
    float dH = gradHidden[idx];
    
    // Gradient through output gate: h = o * tanh(c)
    float dO = dH * tanhC;
    float dTanhC = dH * o;
    
    // Gradient through tanh(c)
    float dC = dTanhC * (1.0f - tanhC * tanhC);
    
    // Add gradient from next timestep's cell
    dC += gradCellNext[idx];
    
    // Gradient through cell update: c = f * c_prev + i * g
    float dF = dC * cPrev;
    float dI = dC * g;
    float dG = dC * i;
    float dCPrev = dC * f;

    // Gradient through sigmoid/tanh activations to pre-activations
    // sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))
    // tanh'(x) = 1 - tanh(x)^2
    float gradGi = dI * i * (1.0f - i);
    float gradGf = dF * f * (1.0f - f);
    float gradGg = dG * (1.0f - g * g);
    float gradGo = dO * o * (1.0f - o);

    // Store gradients
    gradGates[gateOffset + h] = gradGi;
    gradGates[gateOffset + hiddenSize + h] = gradGf;
    gradGates[gateOffset + 2 * hiddenSize + h] = gradGg;
    gradGates[gateOffset + 3 * hiddenSize + h] = gradGo;
    gradCellPrev[idx] = dCPrev;
}

// Fused LSTM gate computation: computes Wi*x + Ui*h + b for all 4 gates
// Each thread computes one output element: gates[b, g] = bias[g] + sum_k(Wi[g,k]*x[b,k]) + sum_k(Uh[g,k]*h[b,k])
extern ""C"" __global__ __launch_bounds__(256) void lstm_gates_precompute(
    const float* input,         // Input: [batch, input_size]
    const float* hiddenPrev,    // Previous hidden: [batch, hidden]
    const float* weightsIH,     // Input-to-hidden weights: [4*hidden, input_size]
    const float* weightsHH,     // Hidden-to-hidden weights: [4*hidden, hidden]
    const float* bias,          // Bias: [4*hidden]
    float* gates,               // Output gates: [batch, 4*hidden]
    int batchSize, int inputSize, int hiddenSize)
{
    // Each thread computes one output element gates[b, g]
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batchSize * 4 * hiddenSize;
    if (idx >= totalSize) return;

    int b = idx / (4 * hiddenSize);
    int g = idx % (4 * hiddenSize);

    float sum = bias[g];

    // Input-to-hidden: weightsIH[g, :] dot input[b, :]
    const float* inputRow = input + b * inputSize;
    const float* weightsIHRow = weightsIH + g * inputSize;
    for (int k = 0; k < inputSize; k++) {
        sum += weightsIHRow[k] * inputRow[k];
    }

    // Hidden-to-hidden: weightsHH[g, :] dot hiddenPrev[b, :]
    const float* hiddenRow = hiddenPrev + b * hiddenSize;
    const float* weightsHHRow = weightsHH + g * hiddenSize;
    for (int k = 0; k < hiddenSize; k++) {
        sum += weightsHHRow[k] * hiddenRow[k];
    }

    gates[idx] = sum;
}

// ===========================================================================
// GRU KERNELS
// ===========================================================================

// GRU cell forward pass
// Gates: r=reset, z=update, n=new
// Formulas:
//   r = sigmoid(Wr*x + Ur*h_prev + br)
//   z = sigmoid(Wz*x + Uz*h_prev + bz)
//   n = tanh(Wn*x + r*(Un*h_prev) + bn)
//   h = (1-z)*n + z*h_prev
extern ""C"" __global__ __launch_bounds__(256) void gru_cell_forward(
    const float* gatesRZ,        // Pre-computed r,z gates: [batch, 2*hidden]
    const float* gateN_input,    // Wn*x + bn part: [batch, hidden]
    const float* gateN_hidden,   // Un*h_prev part: [batch, hidden]
    const float* hiddenPrev,     // Previous hidden: [batch, hidden]
    float* hiddenNext,           // Output hidden: [batch, hidden]
    float* gateActivations,      // Store for backward: [batch, 3*hidden] (r, z, n)
    int batchSize, int hiddenSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batchSize * hiddenSize;
    if (idx >= totalSize) return;

    int b = idx / hiddenSize;
    int h = idx % hiddenSize;

    // Load pre-activated gates
    float gr = gatesRZ[b * 2 * hiddenSize + h];
    float gz = gatesRZ[b * 2 * hiddenSize + hiddenSize + h];

    // Apply sigmoid
    float r = 1.0f / (1.0f + expf(-gr));
    float z = 1.0f / (1.0f + expf(-gz));

    // Compute candidate: n = tanh(Wn*x + r*(Un*h_prev) + bn)
    float nInput = gateN_input[idx];
    float nHidden = gateN_hidden[idx];
    float nPre = nInput + r * nHidden;
    float n = tanhf(nPre);

    // Compute new hidden: h = (1-z)*n + z*h_prev
    float hPrev = hiddenPrev[idx];
    float hNew = (1.0f - z) * n + z * hPrev;

    // Store output
    hiddenNext[idx] = hNew;

    // Store activations for backward
    int actOffset = b * 3 * hiddenSize;
    gateActivations[actOffset + h] = r;
    gateActivations[actOffset + hiddenSize + h] = z;
    gateActivations[actOffset + 2 * hiddenSize + h] = n;
}

// GRU cell backward pass
extern ""C"" __global__ __launch_bounds__(256) void gru_cell_backward(
    const float* gradHidden,      // Gradient from next layer/timestep: [batch, hidden]
    const float* gateActivations, // Stored activations (r, z, n): [batch, 3*hidden]
    const float* hiddenPrev,      // Previous hidden: [batch, hidden]
    const float* gateN_hidden,    // Un*h_prev from forward: [batch, hidden]
    float* gradGatesRZ,           // Output: gradient of r,z pre-activations: [batch, 2*hidden]
    float* gradGateN,             // Output: gradient of n pre-activation: [batch, hidden]
    float* gradHiddenPrev,        // Output: gradient of previous hidden: [batch, hidden]
    int batchSize, int hiddenSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = batchSize * hiddenSize;
    if (idx >= totalSize) return;

    int b = idx / hiddenSize;
    int h = idx % hiddenSize;

    // Load activations
    int actOffset = b * 3 * hiddenSize;
    float r = gateActivations[actOffset + h];
    float z = gateActivations[actOffset + hiddenSize + h];
    float n = gateActivations[actOffset + 2 * hiddenSize + h];

    float hPrev = hiddenPrev[idx];
    float dH = gradHidden[idx];

    // Gradient through h = (1-z)*n + z*h_prev
    float dZ = dH * (hPrev - n);
    float dN = dH * (1.0f - z);
    float dHPrev = dH * z;

    // Gradient through n = tanh(...)
    float dNPre = dN * (1.0f - n * n);

    // Gradient through reset gate in candidate
    float nHidden = gateN_hidden[idx];
    float dR = dNPre * nHidden;
    dHPrev += dNPre * r;  // Gradient through Un*h_prev

    // Gradient through sigmoid activations
    float gradGr = dR * r * (1.0f - r);
    float gradGz = dZ * z * (1.0f - z);

    // Store gradients
    gradGatesRZ[b * 2 * hiddenSize + h] = gradGr;
    gradGatesRZ[b * 2 * hiddenSize + hiddenSize + h] = gradGz;
    gradGateN[idx] = dNPre;
    gradHiddenPrev[idx] = dHPrev;
}

// ===========================================================================
// SCATTER/GATHER OPERATIONS FOR GNNs
// ===========================================================================

// Scatter add: dst[indices[i]] += src[i] for each i
// Used for accumulating gradients in embedding backward and GNN message passing.
// NON-DETERMINISTIC across runs (issue #382); DeterministicMode dispatches to
// scatter_add_deterministic below.
extern ""C"" __global__ __launch_bounds__(256) void scatter_add(
    const float* src,        // Source values: [numElements]
    const int* indices,      // Target indices: [numElements]
    float* dst,              // Destination (accumulated): [dstSize]
    int numElements)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    int dstIdx = indices[idx];
    atomicAdd(&dst[dstIdx], src[idx]);
}

// scatter_add — bit-deterministic variant (issue #382).
// One thread per destination cell; scans numElements in ascending order.
// CodeRabbit (#390): final write is `=` not `+=` — each thread fully owns its
// destination cell, matching embedding_backward_deterministic's self-contained
// pattern (no caller-must-zero precondition).
extern ""C"" __global__ __launch_bounds__(256) void scatter_add_deterministic(
    const float* src,
    const int* indices,
    float* dst,
    int numElements,
    int dstSize)
{
    int dstIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (dstIdx >= dstSize) return;

    float sum = 0.0f;
    for (int i = 0; i < numElements; i++) {
        if (indices[i] == dstIdx) {
            sum += src[i];
        }
    }
    dst[dstIdx] = sum;
}

// scatter_add — bit-deterministic ACCUMULATING variant (issue #742).
// Unlike scatter_add_deterministic (which OVERWRITES: dst = sum), this ADDS onto a
// pre-SEEDED destination (dst += sum) — the semantics the CudaBackend.ScatterAdd
// wrapper needs, since it copies the base tensor into `dst` first and expects the
// indexed contributions accumulated on top. One thread per destination cell scans
// numElements in fixed ascending order (no atomicAdd → bit-identical across runs on
// ANY GPU/driver, unlike the default atomic path which is only incidentally stable).
extern ""C"" __global__ __launch_bounds__(256) void scatter_add_accumulate_deterministic(
    const float* src,
    const int* indices,
    float* dst,              // PRE-SEEDED destination; contributions are ADDED on top
    int numElements,
    int dstSize)
{
    int dstIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (dstIdx >= dstSize) return;

    float sum = 0.0f;
    for (int i = 0; i < numElements; i++) {
        if (indices[i] == dstIdx) {
            sum += src[i];
        }
    }
    dst[dstIdx] += sum;   // accumulate onto seed; this thread solely owns dstIdx → race-free
}

// Batched scatter add for multi-dimensional tensors.
// NON-DETERMINISTIC across runs (issue #382); see scatter_add_batched_deterministic.
extern ""C"" __global__ __launch_bounds__(256) void scatter_add_batched(
    const float* src,        // Source: [numElements, featureSize]
    const int* indices,      // Target indices: [numElements]
    float* dst,              // Destination: [numNodes, featureSize]
    int numElements, int featureSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements * featureSize) return;

    int elemIdx = idx / featureSize;
    int featIdx = idx % featureSize;
    int dstIdx = indices[elemIdx];

    atomicAdd(&dst[dstIdx * featureSize + featIdx], src[idx]);
}

// scatter_add_batched — bit-deterministic variant (issue #382).
// CodeRabbit (#390): same self-contained-write pattern as
// scatter_add_deterministic. One thread per (dstIdx, featIdx); final `=` not `+=`.
extern ""C"" __global__ __launch_bounds__(256) void scatter_add_batched_deterministic(
    const float* src,
    const int* indices,
    float* dst,
    int numElements,
    int numNodes,
    int featureSize)
{
    int dstIdx = blockIdx.y * blockDim.y + threadIdx.y;
    int featIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (dstIdx >= numNodes || featIdx >= featureSize) return;

    float sum = 0.0f;
    for (int i = 0; i < numElements; i++) {
        if (indices[i] == dstIdx) {
            sum += src[i * featureSize + featIdx];
        }
    }
    dst[dstIdx * featureSize + featIdx] = sum;
}

// Scatter max for graph pooling
// Uses atomic compare-and-swap on 32-bit floats for memory-safe max operation
extern ""C"" __global__ __launch_bounds__(256) void scatter_max(
    const float* src,
    const int* indices,
    float* dst,
    int* argmax,  // Store indices of max values (can be NULL if not needed)
    int numElements, int featureSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements * featureSize) return;

    int elemIdx = idx / featureSize;
    int featIdx = idx % featureSize;
    int dstIdx = indices[elemIdx];
    int dstOffset = dstIdx * featureSize + featIdx;

    float val = src[idx];

    // Atomic max using compare-and-swap on float (reinterpreted as uint)
    float old = dst[dstOffset];
    while (val > old) {
        float assumed = old;
        old = __uint_as_float(atomicCAS((unsigned int*)&dst[dstOffset],
                        __float_as_uint(assumed),
                        __float_as_uint(val)));
        if (old == assumed) {
            // Successfully updated dst, now update argmax if provided
            // Note: argmax update is not atomic with dst update, but for graph pooling
            // the eventual consistency is acceptable since we track which element contributed
            if (argmax != NULL) {
                argmax[dstOffset] = elemIdx;
            }
            break;
        }
    }
}

// Scatter mean: accumulate then divide by count.
// NON-DETERMINISTIC (issue #382); see scatter_mean_accumulate_deterministic below.
extern ""C"" __global__ __launch_bounds__(256) void scatter_mean_accumulate(
    const float* src,
    const int* indices,
    float* dst,
    int* counts,
    int numElements, int featureSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements * featureSize) return;

    int elemIdx = idx / featureSize;
    int featIdx = idx % featureSize;
    int dstIdx = indices[elemIdx];

    atomicAdd(&dst[dstIdx * featureSize + featIdx], src[idx]);

    // Only count once per element (when featIdx == 0)
    if (featIdx == 0) {
        atomicAdd(&counts[dstIdx], 1);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_mean_accumulate_deterministic(
    const float* src,
    const int* indices,
    float* dst,
    int* counts,
    int numElements,
    int numNodes,
    int featureSize)
{
    int dstIdx = blockIdx.y * blockDim.y + threadIdx.y;
    int featIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (dstIdx >= numNodes || featIdx >= featureSize) return;

    float sum = 0.0f;
    int cnt = 0;
    for (int i = 0; i < numElements; i++) {
        if (indices[i] == dstIdx) {
            sum += src[i * featureSize + featIdx];
            if (featIdx == 0) cnt++;
        }
    }
    dst[dstIdx * featureSize + featIdx] += sum;
    if (featIdx == 0) counts[dstIdx] += cnt;
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_mean_normalize(
    float* dst,
    const int* counts,
    int numNodes, int featureSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numNodes * featureSize) return;

    int nodeIdx = idx / featureSize;
    int count = counts[nodeIdx];
    if (count > 0) {
        dst[idx] /= (float)count;
    }
}

// ===========================================================================
// ADDITIONAL NORMALIZATION BACKWARD KERNELS
// ===========================================================================

// Group normalization backward - Pass 1: Compute group-wise sums
// This kernel accumulates sum(dy * gamma) and sum(dy * gamma * xHat) for each group
// CRITICAL: Host MUST validate that C % G == 0 before launching this kernel.
// Launching with C not divisible by G will produce incorrect results.
extern ""C"" __global__ __launch_bounds__(256) void groupnorm_backward_sums(
    const float* gradOutput,   // [N, C, H, W]
    const float* input,        // [N, C, H, W]
    const float* mean,         // [N, G]
    const float* invStd,       // [N, G]
    const float* gamma,        // [C]
    float* sumDy,              // [N, G] - sum of dy * gamma per group
    float* sumDyXhat,          // [N, G] - sum of dy * gamma * xHat per group
    float* gradGamma,          // [C] - accumulated
    float* gradBeta,           // [C] - accumulated
    int N, int C, int H, int W, int G)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    // NOTE: Divisibility validation (C % G == 0) must be performed by the host
    // before kernel launch. Do NOT add a kernel-side check that only affects
    // a single thread, as this would cause incorrect results (other threads
    // would continue with truncated channelsPerGroup).

    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    int channelsPerGroup = C / G;
    int g = c / channelsPerGroup;

    float dy = gradOutput[idx];
    float x = input[idx];
    float m = mean[n * G + g];
    float s = invStd[n * G + g];
    float gam = gamma[c];

    float xHat = (x - m) * s;
    float dyGam = dy * gam;

    // Accumulate gamma and beta gradients
    atomicAdd(&gradGamma[c], dy * xHat);
    atomicAdd(&gradBeta[c], dy);

    // Accumulate group-wise sums for input gradient computation
    int groupIdx = n * G + g;
    atomicAdd(&sumDy[groupIdx], dyGam);
    atomicAdd(&sumDyXhat[groupIdx], dyGam * xHat);
}

// GroupNorm backward sums — bit-deterministic variants (issue #382).
// Split into two kernels by output shape:
//   per_channel:  one thread per c, reduces over (N, H, W) -> gradGamma, gradBeta
//   per_group:    one thread per (n, g), reduces over (channelsPerGroup, H, W) -> sumDy, sumDyXhat
extern ""C"" __global__ __launch_bounds__(256) void groupnorm_backward_sums_per_channel_deterministic(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    float* gradGamma,
    float* gradBeta,
    int N, int C, int H, int W, int G)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    int channelsPerGroup = C / G;
    int g = c / channelsPerGroup;
    int HW = H * W;

    float accGamma = 0.0f;
    float accBeta = 0.0f;
    for (int n = 0; n < N; n++) {
        float m = mean[n * G + g];
        float s = invStd[n * G + g];
        int baseNC = (n * C + c) * HW;
        for (int hw = 0; hw < HW; hw++) {
            float dy = gradOutput[baseNC + hw];
            float x = input[baseNC + hw];
            float xHat = (x - m) * s;
            accGamma += dy * xHat;
            accBeta += dy;
        }
    }
    // Plain assignment: each thread owns one (c) slot and performs the full
    // reduction locally. Overwriting keeps the kernel self-contained on reused
    // scratch buffers.
    gradGamma[c] = accGamma;
    gradBeta[c] = accBeta;
}

extern ""C"" __global__ __launch_bounds__(256) void groupnorm_backward_sums_per_group_deterministic(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    const float* gamma,
    float* sumDy,
    float* sumDyXhat,
    int N, int C, int H, int W, int G)
{
    int ng = blockIdx.x * blockDim.x + threadIdx.x;
    if (ng >= N * G) return;

    int n = ng / G;
    int g = ng % G;
    int channelsPerGroup = C / G;
    int cStart = g * channelsPerGroup;
    int HW = H * W;

    float m = mean[ng];
    float s = invStd[ng];

    float accDy = 0.0f;
    float accDyXhat = 0.0f;
    for (int cOff = 0; cOff < channelsPerGroup; cOff++) {
        int c = cStart + cOff;
        float gam = gamma[c];
        int baseNC = (n * C + c) * HW;
        for (int hw = 0; hw < HW; hw++) {
            float dy = gradOutput[baseNC + hw];
            float x = input[baseNC + hw];
            float xHat = (x - m) * s;
            float dyGam = dy * gam;
            accDy += dyGam;
            accDyXhat += dyGam * xHat;
        }
    }
    // Plain assignment: one thread owns each (n*G+g) slot; full reduction is local.
    sumDy[ng] = accDy;
    sumDyXhat[ng] = accDyXhat;
}

// Group normalization backward - Pass 2: Compute final input gradients
// Uses the group-wise sums to compute: dX = invStd * (dy*gamma - (1/groupSize)*(sumDy + xHat*sumDyXhat))
// where groupSize = channelsPerGroup * H * W is the number of elements in each group
// REQUIREMENT: C must be evenly divisible by G (C % G == 0)
extern ""C"" __global__ __launch_bounds__(256) void groupnorm_backward(
    const float* gradOutput,   // [N, C, H, W]
    const float* input,        // [N, C, H, W]
    const float* mean,         // [N, G]
    const float* invStd,       // [N, G]
    const float* gamma,        // [C]
    const float* sumDy,        // [N, G] - precomputed sum of dy * gamma per group
    const float* sumDyXhat,    // [N, G] - precomputed sum of dy * gamma * xHat per group
    float* gradInput,          // [N, C, H, W]
    int N, int C, int H, int W, int G)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    // NOTE: C % G == 0 validation is performed on host side before kernel launch.
    // Kernel assumes valid configuration to avoid thread divergence issues.

    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    int channelsPerGroup = C / G;
    int g = c / channelsPerGroup;
    int groupSize = channelsPerGroup * H * W;
    float invN = 1.0f / (float)groupSize;

    float dy = gradOutput[idx];
    float x = input[idx];
    float m = mean[n * G + g];
    float s = invStd[n * G + g];
    float gam = gamma[c];

    float xHat = (x - m) * s;
    float dyGam = dy * gam;

    int groupIdx = n * G + g;
    float sDy = sumDy[groupIdx];
    float sDyXhat = sumDyXhat[groupIdx];

    // Full group normalization backward formula:
    // dX = invStd * (dy*gamma - invN*(sumDy + xHat*sumDyXhat))
    gradInput[idx] = s * (dyGam - invN * (sDy + xHat * sDyXhat));
}

// Instance normalization backward - Pass 1: Compute instance-wise sums
// For instance norm, each (n, c) pair is its own instance (like group norm with G=C)
extern ""C"" __global__ __launch_bounds__(256) void instancenorm_backward_sums(
    const float* gradOutput,   // [N, C, H, W]
    const float* input,        // [N, C, H, W]
    const float* mean,         // [N, C]
    const float* invStd,       // [N, C]
    const float* gamma,        // [C]
    float* sumDy,              // [N, C] - sum of dy * gamma per instance
    float* sumDyXhat,          // [N, C] - sum of dy * gamma * xHat per instance
    float* gradGamma,          // [C]
    float* gradBeta,           // [C]
    int N, int C, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    float dy = gradOutput[idx];
    float x = input[idx];
    float m = mean[n * C + c];
    float s = invStd[n * C + c];
    float gam = gamma[c];

    float xHat = (x - m) * s;
    float dyGam = dy * gam;

    atomicAdd(&gradGamma[c], dy * xHat);
    atomicAdd(&gradBeta[c], dy);

    int instanceIdx = n * C + c;
    atomicAdd(&sumDy[instanceIdx], dyGam);
    atomicAdd(&sumDyXhat[instanceIdx], dyGam * xHat);
}

// InstanceNorm backward sums — bit-deterministic variants (issue #382).
extern ""C"" __global__ __launch_bounds__(256) void instancenorm_backward_sums_per_channel_deterministic(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    float* gradGamma,
    float* gradBeta,
    int N, int C, int H, int W)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    int HW = H * W;
    float accGamma = 0.0f;
    float accBeta = 0.0f;
    for (int n = 0; n < N; n++) {
        float m = mean[n * C + c];
        float s = invStd[n * C + c];
        int baseNC = (n * C + c) * HW;
        for (int hw = 0; hw < HW; hw++) {
            float dy = gradOutput[baseNC + hw];
            float x = input[baseNC + hw];
            float xHat = (x - m) * s;
            accGamma += dy * xHat;
            accBeta += dy;
        }
    }
    // Plain assignment: see groupnorm_backward_sums_per_channel_deterministic
    // for the rationale (one owner per c, full local reduction).
    gradGamma[c] = accGamma;
    gradBeta[c] = accBeta;
}

extern ""C"" __global__ __launch_bounds__(256) void instancenorm_backward_sums_per_instance_deterministic(
    const float* gradOutput,
    const float* input,
    const float* mean,
    const float* invStd,
    const float* gamma,
    float* sumDy,
    float* sumDyXhat,
    int N, int C, int H, int W)
{
    int nc = blockIdx.x * blockDim.x + threadIdx.x;
    if (nc >= N * C) return;

    int n = nc / C;
    int c = nc % C;
    int HW = H * W;

    float m = mean[nc];
    float s = invStd[nc];
    float gam = gamma[c];

    float accDy = 0.0f;
    float accDyXhat = 0.0f;
    int baseNC = nc * HW;
    for (int hw = 0; hw < HW; hw++) {
        float dy = gradOutput[baseNC + hw];
        float x = input[baseNC + hw];
        float xHat = (x - m) * s;
        float dyGam = dy * gam;
        accDy += dyGam;
        accDyXhat += dyGam * xHat;
    }
    // Plain assignment: one owner per (n*C+c), full local reduction.
    sumDy[nc] = accDy;
    sumDyXhat[nc] = accDyXhat;
}

// Instance normalization backward - Pass 2: Compute final input gradients
extern ""C"" __global__ __launch_bounds__(256) void instancenorm_backward(
    const float* gradOutput,   // [N, C, H, W]
    const float* input,        // [N, C, H, W]
    const float* mean,         // [N, C]
    const float* invStd,       // [N, C]
    const float* gamma,        // [C]
    const float* sumDy,        // [N, C] - precomputed sum of dy * gamma per instance
    const float* sumDyXhat,    // [N, C] - precomputed sum of dy * gamma * xHat per instance
    float* gradInput,          // [N, C, H, W]
    int N, int C, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    int instanceSize = H * W;
    float invN = 1.0f / (float)instanceSize;

    float dy = gradOutput[idx];
    float x = input[idx];
    float m = mean[n * C + c];
    float s = invStd[n * C + c];
    float gam = gamma[c];

    float xHat = (x - m) * s;
    float dyGam = dy * gam;

    int instanceIdx = n * C + c;
    float sDy = sumDy[instanceIdx];
    float sDyXhat = sumDyXhat[instanceIdx];

    // Full instance normalization backward formula:
    // dX = invStd * (dy*gamma - invN*(sumDy + xHat*sumDyXhat))
    gradInput[idx] = s * (dyGam - invN * (sDy + xHat * sDyXhat));
}

// ===========================================================================
// CONV3D BACKWARD KERNELS
// ===========================================================================

// Conv3D backward input gradient
extern ""C"" __global__ __launch_bounds__(256) void conv3d_backward_input(
    const float* gradOutput,  // [N, outC, outD, outH, outW]
    const float* kernel,      // [outC, inC, kD, kH, kW]
    float* gradInput,         // [N, inC, D, H, W]
    int N, int inC, int D, int H, int W,
    int outC, int outD, int outH, int outW,
    int kD, int kH, int kW,
    int strideD, int strideH, int strideW,
    int padD, int padH, int padW)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * inC * D * H * W;
    if (idx >= totalSize) return;

    int w = idx % W;
    int h = (idx / W) % H;
    int d = (idx / (W * H)) % D;
    int ic = (idx / (W * H * D)) % inC;
    int n = idx / (W * H * D * inC);

    float sum = 0.0f;

    for (int oc = 0; oc < outC; oc++) {
        for (int kd = 0; kd < kD; kd++) {
            for (int kh = 0; kh < kH; kh++) {
                for (int kw = 0; kw < kW; kw++) {
                    int od = (d + padD - kd);
                    int oh = (h + padH - kh);
                    int ow = (w + padW - kw);

                    if (od % strideD == 0 && oh % strideH == 0 && ow % strideW == 0) {
                        od /= strideD;
                        oh /= strideH;
                        ow /= strideW;

                        if (od >= 0 && od < outD && oh >= 0 && oh < outH && ow >= 0 && ow < outW) {
                            int gradOutIdx = ((n * outC + oc) * outD + od) * outH * outW + oh * outW + ow;
                            int kernelIdx = ((oc * inC + ic) * kD + kd) * kH * kW + kh * kW + kw;
                            sum += gradOutput[gradOutIdx] * kernel[kernelIdx];
                        }
                    }
                }
            }
        }
    }

    gradInput[idx] = sum;
}

// Conv3D backward weight gradient
extern ""C"" __global__ __launch_bounds__(256) void conv3d_backward_weights(
    const float* gradOutput,  // [N, outC, outD, outH, outW]
    const float* input,       // [N, inC, D, H, W]
    float* gradKernel,        // [outC, inC, kD, kH, kW]
    int N, int inC, int D, int H, int W,
    int outC, int outD, int outH, int outW,
    int kD, int kH, int kW,
    int strideD, int strideH, int strideW,
    int padD, int padH, int padW)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalKernelSize = outC * inC * kD * kH * kW;
    if (idx >= totalKernelSize) return;

    int kw = idx % kW;
    int kh = (idx / kW) % kH;
    int kd = (idx / (kW * kH)) % kD;
    int ic = (idx / (kW * kH * kD)) % inC;
    int oc = idx / (kW * kH * kD * inC);

    float sum = 0.0f;

    for (int n = 0; n < N; n++) {
        for (int od = 0; od < outD; od++) {
            for (int oh = 0; oh < outH; oh++) {
                for (int ow = 0; ow < outW; ow++) {
                    int d = od * strideD + kd - padD;
                    int h = oh * strideH + kh - padH;
                    int w = ow * strideW + kw - padW;

                    if (d >= 0 && d < D && h >= 0 && h < H && w >= 0 && w < W) {
                        int gradOutIdx = ((n * outC + oc) * outD + od) * outH * outW + oh * outW + ow;
                        int inputIdx = ((n * inC + ic) * D + d) * H * W + h * W + w;
                        sum += gradOutput[gradOutIdx] * input[inputIdx];
                    }
                }
            }
        }
    }

    gradKernel[idx] = sum;
}

// ===========================================================================
// GLOBAL POOLING BACKWARD KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void global_avgpool_backward(
    const float* gradOutput,  // [N, C]
    float* gradInput,         // [N, C, H, W]
    int N, int C, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int w = idx % W;
    int h = (idx / W) % H;
    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    float scale = 1.0f / (float)(H * W);
    gradInput[idx] = gradOutput[n * C + c] * scale;
}

extern ""C"" __global__ __launch_bounds__(256) void global_maxpool_backward(
    const float* gradOutput,  // [N, C]
    const float* input,       // [N, C, H, W]
    const int* maxIndices,    // [N, C] - stored during forward
    float* gradInput,         // [N, C, H, W]
    int N, int C, int H, int W)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int w = idx % W;
    int h = (idx / W) % H;
    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    int spatialIdx = h * W + w;
    int maxIdx = maxIndices[n * C + c];

    gradInput[idx] = (spatialIdx == maxIdx) ? gradOutput[n * C + c] : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void adaptive_avgpool_backward(
    const float* gradOutput,   // [N, C, outH, outW]
    float* gradInput,          // [N, C, H, W]
    int N, int C, int H, int W, int outH, int outW)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalSize = N * C * H * W;
    if (idx >= totalSize) return;

    int w = idx % W;
    int h = (idx / W) % H;
    int c = (idx / (W * H)) % C;
    int n = idx / (W * H * C);

    float sum = 0.0f;

    // For each output position that includes this input position
    for (int oh = 0; oh < outH; oh++) {
        int hStart = (oh * H) / outH;
        int hEnd = ((oh + 1) * H) / outH;
        if (h < hStart || h >= hEnd) continue;

        for (int ow = 0; ow < outW; ow++) {
            int wStart = (ow * W) / outW;
            int wEnd = ((ow + 1) * W) / outW;
            if (w < wStart || w >= wEnd) continue;

            int poolSize = (hEnd - hStart) * (wEnd - wStart);
            int gradOutIdx = ((n * C + c) * outH + oh) * outW + ow;
            sum += gradOutput[gradOutIdx] / (float)poolSize;
        }
    }

    gradInput[idx] = sum;
}
"u8);
        }

        public static string[] GetKernelNames()
        {
            return new[]
            {
                // Activation gradients
                "relu_backward",
                "sigmoid_backward",
                "tanh_backward",
                "gelu_backward",
                "softmax_backward",
                "softmax_backward_vec4",
                "leaky_relu",
                "leaky_relu_backward",
                "elu",
                "elu_backward",
                "silu",
                "swish_backward",
                "mish",
                "hardswish",
                // Loss functions
                "cross_entropy_loss",
                "cross_entropy_backward",
                "cross_entropy_backward_warp_vec4",
                "bce_loss",
                "bce_backward",
                "mse_loss_elementwise",
                "mse_backward",
                "smooth_l1_loss",
                "smooth_l1_backward",
                "triplet_loss",
                "triplet_loss_backward",
                // Additional loss functions
                "huber_loss_elementwise",
                "huber_gradient",
                "focal_loss",
                "focal_gradient",
                "mae_loss",
                "mae_gradient",
                "log_cosh_loss",
                "log_cosh_gradient",
                "quantile_loss",
                "quantile_gradient",
                "hinge_loss",
                "hinge_gradient",
                "squared_hinge_loss",
                "squared_hinge_gradient",
                "poisson_loss",
                "poisson_gradient",
                "exponential_loss",
                "exponential_gradient",
                "modified_huber_loss",
                "modified_huber_gradient",
                "categorical_cross_entropy_loss",
                "categorical_cross_entropy_gradient",
                "charbonnier_loss",
                "charbonnier_gradient",
                "elastic_net_loss",
                "elastic_net_gradient",
                // Contrastive Loss
                "contrastive_loss",
                "contrastive_loss_backward",
                // Utilities
                "clamp",
                "gather_class_values",
                "scatter_class_grad",
                "embedding_forward_float_ids",
                "embedding_backward_float_ids",
                "embedding_float_ids_sort_init",
                "embedding_float_ids_sort_step",
                "embedding_float_ids_links_from_sorted",
                "embedding_backward_float_ids_det",
                "l2_norm_squared",
                "scale",
                "copy_buffer",
                // Comparisons
                "greater_than",
                "less_than",
                "equals",
                "where_cond",
                // Statistics
                "compute_mean_var",
                "argmax_axis",
                "argmin_axis",
                "arg_extreme_axis_rows",
                "arg_extreme_axis_rows_warp",
                "arg_extreme_axis_rows_split",
                "arg_extreme_axis_rows_merge",
                "max_axis",
                "max_axis_rows",
                "max_axis_rows_warp",
                "extreme_axis_rows_split",
                "extreme_axis_rows_merge",
                // Optimizers
                "sgd_step",
                "adam_step",
                "adamw_step",
                "rmsprop_step",
                "adagrad_step",
                "nag_step",
                "lars_step",
                "lamb_step",
                "sgd_update",
                "adadelta_update",
                "amsgrad_update",
                "adamax_update",
                "lion_update",
                "nadam_update",
                "ftrl_update",
                // Additional optimizers
                "proximal_gradient_step",
                "conjugate_gradient_step",
                // L-BFGS two-loop recursion kernels
                "lbfgs_copy_vector",
                "lbfgs_dot_product_reduce",
                "lbfgs_reduce_partials",
                "lbfgs_axpy",
                "lbfgs_scale_vector",
                "lbfgs_apply_direction",
                "lbfgs_compute_rho",
                "lbfgs_update_history",
                "bfgs_step",
                "levenberg_marquardt_step",
                "trust_region_step",
                "admm_step",
                "newton_method_step",
                "dfp_step",
                "coordinate_descent_step",
                // Dropout and embedding
                "dropout_fused_forward",
                "dropout_forward",
                "dropout_backward",
                "cumsum_axis_warp_scan",
                "embedding_forward",
                "embedding_forward_vec4",
                "embedding_backward",
                "embedding_backward_coop",
                "embedding_backward_deterministic",
                // Transpose
                "transpose_2d",
                "batched_transpose",
                "permute_general",
                "permute_4d",
                "rect_slice_nd",
                // LSTM kernels
                "lstm_cell_forward",
                "lstm_cell_backward",
                "lstm_gates_precompute",
                // GRU kernels
                "gru_cell_forward",
                "gru_cell_backward",
                // Scatter/Gather for GNNs (issue #382: deterministic variants for
                // bit-reproducible scatter accumulation)
                "scatter_add",
                "scatter_add_1d",
                "scatter_add_deterministic",
                "scatter_add_accumulate_deterministic",
                "scatter_add_batched",
                "scatter_add_batched_deterministic",
                "scatter_max",
                "scatter_mean_accumulate",
                "scatter_mean_accumulate_deterministic",
                "scatter_mean_normalize",
                // Additional normalization backward
                "groupnorm_backward_sums",
                "groupnorm_backward_sums_per_channel_deterministic",
                "groupnorm_backward_sums_per_group_deterministic",
                "groupnorm_backward",
                "instancenorm_backward_sums",
                "instancenorm_backward_sums_per_channel_deterministic",
                "instancenorm_backward_sums_per_instance_deterministic",
                "instancenorm_backward",
                // Conv3D backward
                "conv3d_backward_input",
                "conv3d_backward_weights",
                // Global pooling backward
                "global_avgpool_backward",
                "global_maxpool_backward",
                "adaptive_avgpool_backward",
                "gelu_backward_vec4",
                "swish_backward_vec4"
            };
        }
    }
}
