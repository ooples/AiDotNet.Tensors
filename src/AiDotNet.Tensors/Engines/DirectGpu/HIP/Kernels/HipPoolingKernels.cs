// Copyright (c) CrowdTrainer LLC. All rights reserved.
// HIP pooling kernels for neural network layers.

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

internal static class HipPoolingKernels
{
    public static string GetSource()
    {
        // Note: hiprtc provides device intrinsics built-in, no includes needed
        return ExactFloatKernels.Cuda + @"
// HIP RTC Compatibility - no includes needed, device intrinsics are built-in
#ifndef INFINITY
#define INFINITY __builtin_huge_valf()
#endif

// The CPU engine's max-pool rule, decided on bit patterns (ExactFloatKernels) because this module is built with
// fast math: a window's maximum is its first in-bounds cell, replaced only by a strictly greater one. The first of
// equal maxima (and of +0 / -0) wins, a NaN first cell stays, a later NaN never wins.
__device__ __forceinline__ bool pool_take(bool have, unsigned int v, unsigned int m) { return !have || xf_gt(v, m); }

__device__ __forceinline__ void maxpool2d_at(
    const float* input, float* output, int* indices,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int kernelH, int kernelW,
    int strideH, int strideW, int padH, int padW, int saveIndices, int gridStrideZ)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int c = gridStrideZ % channels;
    int b = gridStrideZ / channels;

    if (ow >= outWidth || oh >= outHeight || b >= batch) return;

    unsigned int maxBits = 0xFF800000u;   // -inf, kept only by a window with no in-bounds cell
    bool have = false;
    int maxIdx = 0;

    for (int kh = 0; kh < kernelH; kh++) {
        for (int kw = 0; kw < kernelW; kw++) {
            int ih = oh * strideH - padH + kh;
            int iw = ow * strideW - padW + kw;
            if (ih >= 0 && ih < inHeight && iw >= 0 && iw < inWidth) {
                int inputIdx = ((b * channels + c) * inHeight + ih) * inWidth + iw;
                unsigned int val = __float_as_uint(input[inputIdx]);
                if (pool_take(have, val, maxBits)) {
                    maxBits = val; have = true;
                    maxIdx = ih * inWidth + iw;
                }
            }
        }
    }

    int outIdx = ((b * channels + c) * outHeight + oh) * outWidth + ow;
    output[outIdx] = __uint_as_float(maxBits);
    if (saveIndices) indices[outIdx] = maxIdx;
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool2d(
    const float* input, float* output, int* indices,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int kernelH, int kernelW,
    int strideH, int strideW, int padH, int padW, int saveIndices)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        maxpool2d_at(input, output, indices, batch, channels, inHeight, inWidth, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, saveIndices, gridStrideZ);
}

// Specialized 2x2 stride-2 unpadded MaxPool2D fast path (unrolled, zero inner loops/bounds checks)
extern ""C"" __global__ __launch_bounds__(256) void maxpool2d_2x2s2(
    const float* __restrict__ input, float* __restrict__ output, int* __restrict__ indices,
    int planes, int inHeight, int inWidth, int outHeight, int outWidth, int saveIndices)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = planes * outHeight * outWidth;
    if (gid >= total) return;
    int ow = gid % outWidth;
    int t = gid / outWidth;
    int oh = t % outHeight;
    int plane = t / outHeight;
    int ih = oh << 1;
    int iw = ow << 1;
    int row0 = (plane * inHeight + ih) * inWidth + iw;
    int row1 = row0 + inWidth;
    int top = ih * inWidth + iw;
    int bot = top + inWidth;
    unsigned int m = __float_as_uint(input[row0]);
    int mi = top;
    unsigned int v1 = __float_as_uint(input[row0 + 1]);
    if (xf_gt(v1, m)) { m = v1; mi = top + 1; }
    unsigned int v2 = __float_as_uint(input[row1]);
    if (xf_gt(v2, m)) { m = v2; mi = bot; }
    unsigned int v3 = __float_as_uint(input[row1 + 1]);
    if (xf_gt(v3, m)) { m = v3; mi = bot + 1; }
    output[gid] = __uint_as_float(m);
    if (saveIndices) indices[gid] = mi;
}

__device__ __forceinline__ void maxpool2d_backward_at(
    const float* gradOutput, const int* indices, float* gradInput,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth, int gridStrideZ)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int c = gridStrideZ % channels;
    int b = gridStrideZ / channels;

    if (ow >= outWidth || oh >= outHeight || b >= batch) return;

    int outIdx = ((b * channels + c) * outHeight + oh) * outWidth + ow;
    float grad = gradOutput[outIdx];
    int maxIdx = indices[outIdx];
    int ih = maxIdx / inWidth;
    int iw = maxIdx % inWidth;
    int inputIdx = ((b * channels + c) * inHeight + ih) * inWidth + iw;
    // NON-DETERMINISTIC (issue #382); see maxpool2d_backward_deterministic.
    atomicAdd(&gradInput[inputIdx], grad);
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool2d_backward(
    const float* gradOutput, const int* indices, float* gradInput,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        maxpool2d_backward_at(gradOutput, indices, gradInput, batch, channels, inHeight, inWidth, outHeight, outWidth, gridStrideZ);
}

__device__ __forceinline__ void maxpool2d_backward_deterministic_at(
    const float* gradOutput, const int* indices, float* gradInput,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth, int gridStrideZ)
{
    int iw = blockIdx.x * blockDim.x + threadIdx.x;
    int ih = blockIdx.y * blockDim.y + threadIdx.y;
    int c = gridStrideZ % channels;
    int b = gridStrideZ / channels;
    if (iw >= inWidth || ih >= inHeight || b >= batch) return;

    int targetMaxIdx = ih * inWidth + iw;
    float sum = 0.0f;
    int outBase = (b * channels + c) * outHeight * outWidth;
    for (int oh = 0; oh < outHeight; oh++) {
        for (int ow = 0; ow < outWidth; ow++) {
            int outIdx = outBase + oh * outWidth + ow;
            if (indices[outIdx] == targetMaxIdx) sum += gradOutput[outIdx];
        }
    }
    gradInput[((b * channels + c) * inHeight + ih) * inWidth + iw] += sum;
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool2d_backward_deterministic(
    const float* gradOutput, const int* indices, float* gradInput,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        maxpool2d_backward_deterministic_at(gradOutput, indices, gradInput, batch, channels, inHeight, inWidth, outHeight, outWidth, gridStrideZ);
}

__device__ __forceinline__ void avgpool2d_at(
    const float* input, float* output,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int kernelH, int kernelW,
    int strideH, int strideW, int padH, int padW, int countIncludePad, int gridStrideZ)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int c = gridStrideZ % channels;
    int b = gridStrideZ / channels;

    if (ow >= outWidth || oh >= outHeight || b >= batch) return;

    float sum = 0.0f;
    int count = 0;

    for (int kh = 0; kh < kernelH; kh++) {
        for (int kw = 0; kw < kernelW; kw++) {
            int ih = oh * strideH - padH + kh;
            int iw = ow * strideW - padW + kw;
            if (ih >= 0 && ih < inHeight && iw >= 0 && iw < inWidth) {
                sum += input[((b * channels + c) * inHeight + ih) * inWidth + iw];
                count++;
            } else if (countIncludePad) {
                count++;
            }
        }
    }

    int divisor = countIncludePad ? (kernelH * kernelW) : count;
    output[((b * channels + c) * outHeight + oh) * outWidth + ow] = sum / (float)max(divisor, 1);
}
extern ""C"" __global__ __launch_bounds__(256) void avgpool2d(
    const float* input, float* output,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int kernelH, int kernelW,
    int strideH, int strideW, int padH, int padW, int countIncludePad)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        avgpool2d_at(input, output, batch, channels, inHeight, inWidth, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, countIncludePad, gridStrideZ);
}

// Specialized 2x2 stride-2 unpadded AvgPool2D fast path (unrolled, zero inner loops/bounds checks)
extern ""C"" __global__ __launch_bounds__(256) void avgpool2d_2x2s2(
    const float* __restrict__ input, float* __restrict__ output,
    int planes, int inHeight, int inWidth, int outHeight, int outWidth)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = planes * outHeight * outWidth;
    if (gid >= total) return;
    int ow = gid % outWidth;
    int t = gid / outWidth;
    int oh = t % outHeight;
    int plane = t / outHeight;
    int row0 = (plane * inHeight + (oh << 1)) * inWidth + (ow << 1);
    int row1 = row0 + inWidth;
    output[gid] = (input[row0] + input[row0 + 1] + input[row1] + input[row1 + 1]) * 0.25f;
}

__device__ __forceinline__ void avgpool2d_backward_at(
    const float* gradOutput, float* gradInput,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int kernelH, int kernelW,
    int strideH, int strideW, int padH, int padW, int countIncludePad, int gridStrideZ)
{
    int iw = blockIdx.x * blockDim.x + threadIdx.x;
    int ih = blockIdx.y * blockDim.y + threadIdx.y;
    int c = gridStrideZ % channels;
    int b = gridStrideZ / channels;

    if (iw >= inWidth || ih >= inHeight || b >= batch) return;

    float sum = 0.0f;
    for (int oh = 0; oh < outHeight; oh++) {
        for (int ow = 0; ow < outWidth; ow++) {
            int hStart = oh * strideH - padH;
            int wStart = ow * strideW - padW;
            int hEnd = hStart + kernelH;
            int wEnd = wStart + kernelW;

            if (ih >= hStart && ih < hEnd && iw >= wStart && iw < wEnd) {
                int poolSize;
                if (countIncludePad) {
                    poolSize = kernelH * kernelW;
                } else {
                    int hStartClamp = max(hStart, 0);
                    int hEndClamp = min(hEnd, inHeight);
                    int wStartClamp = max(wStart, 0);
                    int wEndClamp = min(wEnd, inWidth);
                    poolSize = (hEndClamp - hStartClamp) * (wEndClamp - wStartClamp);
                }
                sum += gradOutput[((b * channels + c) * outHeight + oh) * outWidth + ow] / (float)max(poolSize, 1);
            }
        }
    }
    gradInput[((b * channels + c) * inHeight + ih) * inWidth + iw] = sum;
}
extern ""C"" __global__ __launch_bounds__(256) void avgpool2d_backward(
    const float* gradOutput, float* gradInput,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int kernelH, int kernelW,
    int strideH, int strideW, int padH, int padW, int countIncludePad)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        avgpool2d_backward_at(gradOutput, gradInput, batch, channels, inHeight, inWidth, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, countIncludePad, gridStrideZ);
}

// Global Average Pooling 2D — 256-thread workgroup shared-memory parallel reduction (one block per (b, c) plane)
extern ""C"" __global__ __launch_bounds__(256) void global_avgpool2d(
    const float* __restrict__ input, float* __restrict__ output, int batch, int channels, int height, int width)
{
    __shared__ float sdata[256];
    int plane = blockIdx.x;
    int tid = threadIdx.x;
    if (plane >= batch * channels) return;

    int spatialSize = height * width;
    const float* src = input + (long long)plane * spatialSize;
    float sum = 0.0f;
    for (int i = tid; i < spatialSize; i += blockDim.x) {
        sum += src[i];
    }
    sdata[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[plane] = spatialSize > 0 ? (sdata[0] / (float)spatialSize) : 0.0f;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void global_maxpool2d(
    const float* input, float* output, int* indices,
    int batch, int channels, int height, int width, int saveIndices)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int c = idx % channels;
    int b = idx / channels;

    if (b >= batch) return;

    unsigned int maxBits = 0xFF800000u;   // -inf, kept only by a window with no in-bounds cell
    bool have = false;
    int maxIdx = 0;
    int spatialSize = height * width;

    for (int h = 0; h < height; h++) {
        for (int w = 0; w < width; w++) {
            int spatialIdx = h * width + w;
            unsigned int val = __float_as_uint(input[((b * channels + c) * height + h) * width + w]);
            if (pool_take(have, val, maxBits)) {
                maxBits = val; have = true;
                maxIdx = spatialIdx;
            }
        }
    }

    int outIdx = b * channels + c;
    output[outIdx] = __uint_as_float(maxBits);
    if (saveIndices) indices[outIdx] = maxIdx;
}

// Global Average Pooling 2D Backward
extern ""C"" __global__ __launch_bounds__(256) void global_avgpool2d_backward(
    const float* gradOutput, float* gradInput, int batch, int channels, int height, int width)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int spatialSize = height * width;
    int totalElements = batch * channels * spatialSize;

    if (idx >= totalElements) return;

    int w = idx % width;
    int h = (idx / width) % height;
    int c = (idx / (width * height)) % channels;
    int b = idx / (channels * height * width);

    // Gradient is divided equally among all spatial positions
    float scale = 1.0f / (float)spatialSize;
    gradInput[idx] = gradOutput[b * channels + c] * scale;
}

// Global Max Pooling 2D Backward with indices.
// Each (b, c) has a unique inputOffset and exactly one maxIdx, so although
// this variant uses atomicAdd it is in fact race-free (one writer per slot).
// The deterministic variant below removes the atomic and uses `=` directly
// to make the lack of collision explicit (per issue #382).
extern ""C"" __global__ __launch_bounds__(256) void global_maxpool2d_backward(
    const float* gradOutput, const int* indices, float* gradInput,
    int batch, int channels, int height, int width)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalOutputs = batch * channels;

    if (idx >= totalOutputs) return;

    int c = idx % channels;
    int b = idx / channels;
    int spatialSize = height * width;

    // Get the gradient value and the index of the max element
    float grad = gradOutput[idx];
    int maxIdx = indices[idx];

    // Bounds check: ensure maxIdx is valid before writing to gradInput
    if (maxIdx < 0 || maxIdx >= spatialSize) return;

    // Convert local spatial index to global input index
    int inputOffset = (b * channels + c) * spatialSize;
    atomicAdd(&gradInput[inputOffset + maxIdx], grad);
}

// global_maxpool2d_backward — bit-deterministic variant (issue #382).
// Each (b, c) has exactly one output and one maxIdx, and inputOffset is
// derived from (b, c) — so every thread owns a unique gradInput slot. The
// 1D launch (one thread per (b, c) output cell) writes its grad with `=`,
// no atomic and no race. Caller pre-zeros gradInput; non-maxIdx positions
// stay zero by construction.
extern ""C"" __global__ __launch_bounds__(256) void global_maxpool2d_backward_deterministic(
    const float* gradOutput, const int* indices, float* gradInput,
    int batch, int channels, int height, int width)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalOutputs = batch * channels;
    if (idx >= totalOutputs) return;

    int c = idx % channels;
    int b = idx / channels;
    int spatialSize = height * width;

    float grad = gradOutput[idx];
    int maxIdx = indices[idx];
    if (maxIdx < 0 || maxIdx >= spatialSize) return;

    int inputOffset = (b * channels + c) * spatialSize;
    gradInput[inputOffset + maxIdx] = grad;
}

__device__ __forceinline__ void adaptive_avgpool2d_at(
    const float* input, float* output,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth, int gridStrideZ)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int c = gridStrideZ % channels;
    int b = gridStrideZ / channels;

    if (ow >= outWidth || oh >= outHeight || b >= batch) return;

    int hStart = (oh * inHeight) / outHeight;
    int hEnd = ((oh + 1) * inHeight + outHeight - 1) / outHeight;
    int wStart = (ow * inWidth) / outWidth;
    int wEnd = ((ow + 1) * inWidth + outWidth - 1) / outWidth;

    float sum = 0.0f;
    int count = 0;
    for (int ih = hStart; ih < hEnd; ih++) {
        for (int iw = wStart; iw < wEnd; iw++) {
            sum += input[((b * channels + c) * inHeight + ih) * inWidth + iw];
            count++;
        }
    }
    output[((b * channels + c) * outHeight + oh) * outWidth + ow] = sum / (float)max(count, 1);
}
extern ""C"" __global__ __launch_bounds__(256) void adaptive_avgpool2d(
    const float* input, float* output,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        adaptive_avgpool2d_at(input, output, batch, channels, inHeight, inWidth, outHeight, outWidth, gridStrideZ);
}

// ===========================================================================
// 3D POOLING KERNELS
// ===========================================================================

__device__ __forceinline__ void maxpool3d_at(
    const float* input, float* output, int* indices,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth,
    int kernelD, int kernelH, int kernelW,
    int strideD, int strideH, int strideW,
    int saveIndices, int gridStrideZ)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int linear_z = gridStrideZ;

    int od = linear_z % outDepth;
    int c = (linear_z / outDepth) % channels;
    int b = linear_z / (outDepth * channels);

    if (ow >= outWidth || oh >= outHeight || od >= outDepth || b >= batch) return;

    unsigned int maxBits = 0xFF800000u;   // -inf, kept only by a window with no in-bounds cell
    bool have = false;
    int maxIdx = 0;

    for (int kd = 0; kd < kernelD; kd++) {
        int id = od * strideD + kd;
        if (id >= inDepth) continue;

        for (int kh = 0; kh < kernelH; kh++) {
            int ih = oh * strideH + kh;
            if (ih >= inHeight) continue;

            for (int kw = 0; kw < kernelW; kw++) {
                int iw = ow * strideW + kw;
                if (iw >= inWidth) continue;

                int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth
                             + ih * inWidth + iw;
                unsigned int val = __float_as_uint(input[inputIdx]);

                if (pool_take(have, val, maxBits)) {
                    maxBits = val; have = true;
                    maxIdx = id * inHeight * inWidth + ih * inWidth + iw;
                }
            }
        }
    }

    int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
               + oh * outWidth + ow;
    output[outIdx] = __uint_as_float(maxBits);
    if (saveIndices) indices[outIdx] = maxIdx;
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool3d(
    const float* input, float* output, int* indices,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth,
    int kernelD, int kernelH, int kernelW,
    int strideD, int strideH, int strideW,
    int saveIndices)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * outDepth; gridStrideZ += gridDim.z)
        maxpool3d_at(input, output, indices, batch, channels, inDepth, inHeight, inWidth, outDepth, outHeight, outWidth, kernelD, kernelH, kernelW, strideD, strideH, strideW, saveIndices, gridStrideZ);
}

__device__ __forceinline__ void maxpool3d_backward_at(
    const float* gradOutput, const int* indices, float* gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth, int gridStrideZ)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int linear_z = gridStrideZ;

    int od = linear_z % outDepth;
    int c = (linear_z / outDepth) % channels;
    int b = linear_z / (outDepth * channels);

    if (ow >= outWidth || oh >= outHeight || od >= outDepth || b >= batch) return;

    int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
               + oh * outWidth + ow;
    float grad = gradOutput[outIdx];
    int maxIdx = indices[outIdx];

    int spatialHW = inHeight * inWidth;
    int id = maxIdx / spatialHW;
    int rem = maxIdx % spatialHW;
    int ih = rem / inWidth;
    int iw = rem % inWidth;

    int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth
                 + ih * inWidth + iw;
    // NON-DETERMINISTIC (issue #382); see maxpool3d_backward_deterministic.
    atomicAdd(&gradInput[inputIdx], grad);
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool3d_backward(
    const float* gradOutput, const int* indices, float* gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * outDepth; gridStrideZ += gridDim.z)
        maxpool3d_backward_at(gradOutput, indices, gradInput, batch, channels, inDepth, inHeight, inWidth, outDepth, outHeight, outWidth, gridStrideZ);
}

__device__ __forceinline__ void maxpool3d_backward_deterministic_at(
    const float* gradOutput, const int* indices, float* gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth, int gridStrideZ)
{
    int iw = blockIdx.x * blockDim.x + threadIdx.x;
    int ih = blockIdx.y * blockDim.y + threadIdx.y;
    int linear_z = gridStrideZ;
    int id = linear_z % inDepth;
    int c = (linear_z / inDepth) % channels;
    int b = linear_z / (inDepth * channels);
    if (iw >= inWidth || ih >= inHeight || id >= inDepth || b >= batch) return;

    int spatialHW = inHeight * inWidth;
    int targetMaxIdx = id * spatialHW + ih * inWidth + iw;
    float sum = 0.0f;
    for (int od = 0; od < outDepth; od++) {
        for (int oh = 0; oh < outHeight; oh++) {
            for (int ow = 0; ow < outWidth; ow++) {
                int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
                           + oh * outWidth + ow;
                if (indices[outIdx] == targetMaxIdx) sum += gradOutput[outIdx];
            }
        }
    }
    gradInput[((b * channels + c) * inDepth + id) * inHeight * inWidth + ih * inWidth + iw] += sum;
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool3d_backward_deterministic(
    const float* gradOutput, const int* indices, float* gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * inDepth; gridStrideZ += gridDim.z)
        maxpool3d_backward_deterministic_at(gradOutput, indices, gradInput, batch, channels, inDepth, inHeight, inWidth, outDepth, outHeight, outWidth, gridStrideZ);
}

// Average Pooling 3D
__device__ __forceinline__ void avgpool3d_at(
    const float* input, float* output,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth,
    int kernelD, int kernelH, int kernelW,
    int strideD, int strideH, int strideW,
    int countIncludePad, int gridStrideZ)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int linear_z = gridStrideZ;

    int od = linear_z % outDepth;
    int c = (linear_z / outDepth) % channels;
    int b = linear_z / (outDepth * channels);

    if (ow >= outWidth || oh >= outHeight || od >= outDepth || b >= batch) return;

    float sum = 0.0f;
    int count = 0;

    for (int kd = 0; kd < kernelD; kd++) {
        int id = od * strideD + kd;
        if (id >= inDepth) continue;

        for (int kh = 0; kh < kernelH; kh++) {
            int ih = oh * strideH + kh;
            if (ih >= inHeight) continue;

            for (int kw = 0; kw < kernelW; kw++) {
                int iw = ow * strideW + kw;
                if (iw >= inWidth) continue;

                int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth
                             + ih * inWidth + iw;
                sum += input[inputIdx];
                count++;
            }
        }
    }

    int divisor = countIncludePad ? (kernelD * kernelH * kernelW) : count;
    int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
               + oh * outWidth + ow;
    output[outIdx] = sum / (float)max(divisor, 1);
}
extern ""C"" __global__ __launch_bounds__(256) void avgpool3d(
    const float* input, float* output,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth,
    int kernelD, int kernelH, int kernelW,
    int strideD, int strideH, int strideW,
    int countIncludePad)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * outDepth; gridStrideZ += gridDim.z)
        avgpool3d_at(input, output, batch, channels, inDepth, inHeight, inWidth, outDepth, outHeight, outWidth, kernelD, kernelH, kernelW, strideD, strideH, strideW, countIncludePad, gridStrideZ);
}

// Average Pooling 3D backward pass
__device__ __forceinline__ void avgpool3d_backward_at(
    const float* gradOutput, float* gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth,
    int kernelD, int kernelH, int kernelW,
    int strideD, int strideH, int strideW,
    int countIncludePad, int gridStrideZ)
{
    int iw = blockIdx.x * blockDim.x + threadIdx.x;
    int ih = blockIdx.y * blockDim.y + threadIdx.y;
    int linear_z = gridStrideZ;

    int id = linear_z % inDepth;
    int c = (linear_z / inDepth) % channels;
    int b = linear_z / (inDepth * channels);

    if (iw >= inWidth || ih >= inHeight || id >= inDepth || b >= batch) return;

    float sum = 0.0f;

    for (int od = 0; od < outDepth; od++) {
        int dStart = od * strideD;
        int dEnd = dStart + kernelD;
        if (id < dStart || id >= dEnd) continue;

        for (int oh = 0; oh < outHeight; oh++) {
            int hStart = oh * strideH;
            int hEnd = hStart + kernelH;
            if (ih < hStart || ih >= hEnd) continue;

            for (int ow = 0; ow < outWidth; ow++) {
                int wStart = ow * strideW;
                int wEnd = wStart + kernelW;
                if (iw < wStart || iw >= wEnd) continue;

                int poolSize;
                if (countIncludePad) {
                    poolSize = kernelD * kernelH * kernelW;
                } else {
                    int dEndClamp = min(dEnd, inDepth);
                    int hEndClamp = min(hEnd, inHeight);
                    int wEndClamp = min(wEnd, inWidth);
                    poolSize = (dEndClamp - dStart) * (hEndClamp - hStart) * (wEndClamp - wStart);
                }

                int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
                           + oh * outWidth + ow;
                sum += gradOutput[outIdx] / (float)max(poolSize, 1);
            }
        }
    }

    int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth
                 + ih * inWidth + iw;
    gradInput[inputIdx] = sum;
}
extern ""C"" __global__ __launch_bounds__(256) void avgpool3d_backward(
    const float* gradOutput, float* gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth,
    int kernelD, int kernelH, int kernelW,
    int strideD, int strideH, int strideW,
    int countIncludePad)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * inDepth; gridStrideZ += gridDim.z)
        avgpool3d_backward_at(gradOutput, gradInput, batch, channels, inDepth, inHeight, inWidth, outDepth, outHeight, outWidth, kernelD, kernelH, kernelW, strideD, strideH, strideW, countIncludePad, gridStrideZ);
}

__device__ __forceinline__ void nearest_upsample3d_at(
    const float* input, float* output,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int scaleD, int scaleH, int scaleW, int gridStrideZ)
{
    int outDepth = inDepth * scaleD;
    int outHeight = inHeight * scaleH;
    int outWidth = inWidth * scaleW;

    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int linear_z = gridStrideZ;

    int od = linear_z % outDepth;
    int c = (linear_z / outDepth) % channels;
    int b = linear_z / (outDepth * channels);

    if (ow >= outWidth || oh >= outHeight || od >= outDepth || b >= batch) return;

    int id = od / scaleD;
    int ih = oh / scaleH;
    int iw = ow / scaleW;

    int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth
                 + ih * inWidth + iw;
    int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
               + oh * outWidth + ow;

    output[outIdx] = input[inputIdx];
}
extern ""C"" __global__ __launch_bounds__(256) void nearest_upsample3d(
    const float* input, float* output,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int scaleD, int scaleH, int scaleW)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * inDepth * scaleD; gridStrideZ += gridDim.z)
        nearest_upsample3d_at(input, output, batch, channels, inDepth, inHeight, inWidth, scaleD, scaleH, scaleW, gridStrideZ);
}

__device__ __forceinline__ void nearest_upsample3d_backward_at(
    const float* gradOutput, float* gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int scaleD, int scaleH, int scaleW, int gridStrideZ)
{
    int outDepth = inDepth * scaleD;
    int outHeight = inHeight * scaleH;
    int outWidth = inWidth * scaleW;

    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int linear_z = gridStrideZ;

    int od = linear_z % outDepth;
    int c = (linear_z / outDepth) % channels;
    int b = linear_z / (outDepth * channels);

    if (ow >= outWidth || oh >= outHeight || od >= outDepth || b >= batch) return;

    int id = od / scaleD;
    int ih = oh / scaleH;
    int iw = ow / scaleW;

    int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
               + oh * outWidth + ow;
    int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth
                 + ih * inWidth + iw;

    // NON-DETERMINISTIC (issue #382); see nearest_upsample3d_backward_deterministic.
    atomicAdd(&gradInput[inputIdx], gradOutput[outIdx]);
}
extern ""C"" __global__ __launch_bounds__(256) void nearest_upsample3d_backward(
    const float* gradOutput, float* gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int scaleD, int scaleH, int scaleW)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * inDepth * scaleD; gridStrideZ += gridDim.z)
        nearest_upsample3d_backward_at(gradOutput, gradInput, batch, channels, inDepth, inHeight, inWidth, scaleD, scaleH, scaleW, gridStrideZ);
}

__device__ __forceinline__ void nearest_upsample3d_backward_deterministic_at(
    const float* gradOutput, float* gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int scaleD, int scaleH, int scaleW, int gridStrideZ)
{
    int outHeight = inHeight * scaleH;
    int outWidth = inWidth * scaleW;
    int outDepth = inDepth * scaleD;

    int iw = blockIdx.x * blockDim.x + threadIdx.x;
    int ih = blockIdx.y * blockDim.y + threadIdx.y;
    int linear_z = gridStrideZ;
    int id = linear_z % inDepth;
    int c = (linear_z / inDepth) % channels;
    int b = linear_z / (inDepth * channels);
    if (iw >= inWidth || ih >= inHeight || id >= inDepth || b >= batch) return;

    float sum = 0.0f;
    int odStart = id * scaleD;
    int ohStart = ih * scaleH;
    int owStart = iw * scaleW;
    for (int od = odStart; od < odStart + scaleD; od++) {
        for (int oh = ohStart; oh < ohStart + scaleH; oh++) {
            for (int ow = owStart; ow < owStart + scaleW; ow++) {
                int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
                           + oh * outWidth + ow;
                sum += gradOutput[outIdx];
            }
        }
    }
    gradInput[((b * channels + c) * inDepth + id) * inHeight * inWidth + ih * inWidth + iw] += sum;
}
extern ""C"" __global__ __launch_bounds__(256) void nearest_upsample3d_backward_deterministic(
    const float* gradOutput, float* gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int scaleD, int scaleH, int scaleW)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * inDepth; gridStrideZ += gridDim.z)
        nearest_upsample3d_backward_deterministic_at(gradOutput, gradInput, batch, channels, inDepth, inHeight, inWidth, scaleD, scaleH, scaleW, gridStrideZ);
}

// ===========================================================================
// 2D NEAREST NEIGHBOR UPSAMPLING
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void nearest_neighbor_upsample(
    const float* input, float* output,
    int batchChannels, int height, int width,
    int scaleFactor, int totalOutputSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalOutputSize) return;

    int outHeight = height * scaleFactor;
    int outWidth = width * scaleFactor;
    int spatialOut = outHeight * outWidth;

    int bc = idx / spatialOut;
    int spatial = idx % spatialOut;
    int oh = spatial / outWidth;
    int ow = spatial % outWidth;

    int ih = oh / scaleFactor;
    int iw = ow / scaleFactor;
    int inputIdx = bc * height * width + ih * width + iw;

    output[idx] = input[inputIdx];
}

// Nearest Neighbor Upsample 2D backward pass
// Iterates over INPUT elements to avoid race conditions and atomic contention
// Each thread accumulates gradients from the scaleFactor x scaleFactor output region
extern ""C"" __global__ __launch_bounds__(256) void nearest_neighbor_upsample_backward(
    const float* gradOutput, float* gradInput,
    int batchChannels, int height, int width,
    int scaleFactor, int totalInputSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalInputSize) return;

    int outHeight = height * scaleFactor;
    int outWidth = width * scaleFactor;
    int spatialIn = height * width;
    int spatialOut = outHeight * outWidth;

    // Decompose input index into batch-channel and spatial components
    int bc = idx / spatialIn;
    int spatial = idx % spatialIn;
    int ih = spatial / width;
    int iw = spatial % width;

    // Compute the top-left corner in output space
    int oh_start = ih * scaleFactor;
    int ow_start = iw * scaleFactor;

    // Accumulate gradients from the scaleFactor x scaleFactor output region
    float grad_sum = 0.0f;
    for (int dy = 0; dy < scaleFactor; dy++) {
        for (int dx = 0; dx < scaleFactor; dx++) {
            int oh = oh_start + dy;
            int ow = ow_start + dx;
            int outIdx = bc * spatialOut + oh * outWidth + ow;
            grad_sum += gradOutput[outIdx];
        }
    }

    gradInput[idx] = grad_sum;
}

// #775: Adaptive max pooling 2D (NCHW). One thread per output element; the pooling window bounds derive
// from the output/input ratio. HIP mirror of the OpenCL adaptive_max_pool2d kernel (1D-dispatched here).
extern ""C"" __global__ __launch_bounds__(256) void adaptive_max_pool2d(
    const float* __restrict__ input,
    float* __restrict__ output,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * channels * outHeight * outWidth) return;
    int ow = idx % outWidth;
    int oh = (idx / outWidth) % outHeight;
    int c = (idx / (outWidth * outHeight)) % channels;
    int b = idx / (outWidth * outHeight * channels);
    int hStart = (oh * inHeight) / outHeight;
    int hEnd = ((oh + 1) * inHeight + outHeight - 1) / outHeight;
    int wStart = (ow * inWidth) / outWidth;
    int wEnd = ((ow + 1) * inWidth + outWidth - 1) / outWidth;
    unsigned int maxBits = 0xFF800000u;
    bool have = false;
    for (int ih = hStart; ih < hEnd; ih++) {
        for (int iw = wStart; iw < wEnd; iw++) {
            unsigned int v = __float_as_uint(input[((b * channels + c) * inHeight + ih) * inWidth + iw]);
            if (pool_take(have, v, maxBits)) { maxBits = v; have = true; }
        }
    }
    output[((b * channels + c) * outHeight + oh) * outWidth + ow] = __uint_as_float(maxBits);
}
";
    }

    public static string[] GetKernelNames()
    {
        return new[]
        {
            "maxpool2d", "maxpool2d_2x2s2", "maxpool2d_backward", "maxpool2d_backward_deterministic",
            "avgpool2d", "avgpool2d_2x2s2", "avgpool2d_backward",
            "global_avgpool2d", "global_maxpool2d", "global_avgpool2d_backward",
            "global_maxpool2d_backward", "global_maxpool2d_backward_deterministic",
            "adaptive_avgpool2d", "adaptive_max_pool2d",
            "maxpool3d", "maxpool3d_backward", "maxpool3d_backward_deterministic",
            "avgpool3d", "avgpool3d_backward",
            "nearest_upsample3d", "nearest_upsample3d_backward", "nearest_upsample3d_backward_deterministic",
            "nearest_neighbor_upsample", "nearest_neighbor_upsample_backward"
        };
    }
}
