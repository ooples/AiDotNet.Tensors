// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CUDA pooling kernels for neural network layers.

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels
{
    /// <summary>
    /// CUDA kernels for pooling operations.
    /// </summary>
    internal static class CudaPoolingKernels
    {
        public static string GetSource()
        {
            return ExactFloatKernels.Cuda + @"
#include <math.h>

// ===========================================================================
// POOLING KERNELS
// ===========================================================================

// The CPU engine's max-pool rule, decided on bit patterns (ExactFloatKernels) because this module is built with
// --use_fast_math, which flushes subnormals in float compares: a window's maximum is its first in-bounds cell,
// replaced only by a strictly greater one. The first of equal maxima (and of +0 / -0) wins, a NaN first cell stays,
// a later NaN never wins. 'have' is false before the first cell.
__device__ __forceinline__ bool pool_take(bool have, unsigned int v, unsigned int m) { return !have || xf_gt(v, m); }

// Max Pooling 2D with optional indices for backward pass
__device__ __forceinline__ void maxpool2d_at(
    const float* __restrict__ input, float* __restrict__ output, int* __restrict__ indices,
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
    // The window's winner starts at its own first in-bounds cell (pool_take), as the CPU engine's does. It routed
    // to cell 0 of the plane, which made the deterministic backward scan every window for cell 0.
    int firstH = min(max(oh * strideH - padH, 0), inHeight - 1);
    int firstW = min(max(ow * strideW - padW, 0), inWidth - 1);
    int maxIdx = firstH * inWidth + firstW;

    for (int kh = 0; kh < kernelH; kh++) {
        for (int kw = 0; kw < kernelW; kw++) {
            int ih = oh * strideH - padH + kh;
            int iw = ow * strideW - padW + kw;

            if (ih >= 0 && ih < inHeight && iw >= 0 && iw < inWidth) {
                int inputIdx = ((b * channels + c) * inHeight + ih) * inWidth + iw;
                unsigned int val = __float_as_uint(input[inputIdx]);
                if (pool_take(have, val, maxBits)) {
                    maxBits = val;
                    maxIdx = ih * inWidth + iw;
                    have = true;
                }
            }
        }
    }

    int outIdx = ((b * channels + c) * outHeight + oh) * outWidth + ow;
    output[outIdx] = __uint_as_float(maxBits);
    if (saveIndices) {
        indices[outIdx] = maxIdx;
    }
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool2d(
    const float* __restrict__ input, float* __restrict__ output, int* __restrict__ indices,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int kernelH, int kernelW,
    int strideH, int strideW, int padH, int padW, int saveIndices)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        maxpool2d_at(input, output, indices, batch, channels, inHeight, inWidth, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, saveIndices, gridStrideZ);
}

// Max Pooling 2D backward pass
// NON-DETERMINISTIC across runs (issue #382); see maxpool2d_backward_deterministic.
__device__ __forceinline__ void maxpool2d_backward_at(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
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

    atomicAdd(&gradInput[inputIdx], grad);
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool2d_backward(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        maxpool2d_backward_at(gradOutput, indices, gradInput, batch, channels, inHeight, inWidth, outHeight, outWidth, gridStrideZ);
}

// maxpool2d_backward -- bit-deterministic variant (issue #382).
// One thread per (b, c, ih, iw) input cell gathers, in fixed ascending (oh, ow) order, the gradients of the output
// cells whose indices[outIdx] selected this input cell. Atomic-free, so bit-reproducible.
//
// Only an output cell whose pooling window covers (ih, iw) can have selected it (the forward stores the window's
// argmax), so the scan visits only output cells that could cover it instead of the whole output plane. The engine's
// backward does not know the forward's padding (the stored indices are absolute, so the gradient never needed it),
// and padH/padW arrive as 0 from there; so the bound covers ANY padding p in [0, P], P = max(padH, kH-1):
// oh in [ceil((ih-kH+1)/sH), floor((ih+P)/sH)], likewise ow. A window the scan visits that does not actually cover
// the cell cannot hold its index, so the terms added, and their order, are the same as a full scan's and the result
// is bit-identical; the cost is O((kH+P)/sH * (kW+P)/sW) per cell instead of O(outH*outW). (Bounding with the passed
// padding alone dropped gradient for every padded pool reached through the engine: k3 s2 p1 lost 8 of 60 cells.)
// A winnerless window (all -inf/NaN) stores its own first in-bounds cell (maxpool2d, as the CPU engine and PyTorch),
// so every index lies inside its window and every cell, cell 0 included, takes the bounded scan. The forward stored
// cell 0 for such a window, so cell 0 scanned the whole output plane: one 196-iteration thread per plane, stalling its
// warp, ~135 us per step on the parity CNN's first pool.
__device__ __forceinline__ void maxpool2d_backward_deterministic_at(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth,
    int kernelH, int kernelW, int strideH, int strideW, int padH, int padW, int gridStrideZ)
{
    int iw = blockIdx.x * blockDim.x + threadIdx.x;
    int ih = blockIdx.y * blockDim.y + threadIdx.y;
    int c = gridStrideZ % channels;
    int b = gridStrideZ / channels;
    if (iw >= inWidth || ih >= inHeight || b >= batch) return;

    int targetMaxIdx = ih * inWidth + iw;
    int ohLo = 0, ohHi = outHeight - 1, owLo = 0, owHi = outWidth - 1;
    {
        int padHMax = padH > kernelH - 1 ? padH : kernelH - 1;
        int padWMax = padW > kernelW - 1 ? padW : kernelW - 1;
        int hNum = ih - kernelH + 1;
        int wNum = iw - kernelW + 1;
        ohLo = hNum <= 0 ? 0 : (hNum + strideH - 1) / strideH;
        owLo = wNum <= 0 ? 0 : (wNum + strideW - 1) / strideW;
        int hHi = (ih + padHMax) / strideH;
        int wHi = (iw + padWMax) / strideW;
        if (hHi < ohHi) ohHi = hHi;
        if (wHi < owHi) owHi = wHi;
    }
    float sum = 0.0f;
    int outBase = (b * channels + c) * outHeight * outWidth;
    for (int oh = ohLo; oh <= ohHi; oh++) {
        for (int ow = owLo; ow <= owHi; ow++) {
            int outIdx = outBase + oh * outWidth + ow;
            if (indices[outIdx] == targetMaxIdx) {
                sum += gradOutput[outIdx];
            }
        }
    }
    // WRITE (not +=): each thread owns exactly one (b,c,ih,iw) input cell and computes its COMPLETE
    // gradient in `sum`, so assignment is correct and does not depend on gradInput having been zeroed
    // first (the null-stream zeroing is not ordered against this kernel's non-blocking stream).
    gradInput[((b * channels + c) * inHeight + ih) * inWidth + iw] = sum;
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool2d_backward_deterministic(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth,
    int kernelH, int kernelW, int strideH, int strideW, int padH, int padW)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        maxpool2d_backward_deterministic_at(gradOutput, indices, gradInput, batch, channels, inHeight, inWidth, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, gridStrideZ);
}

// Average Pooling 2D
// Non-overlapping pools (kernel == stride, no padding, the input an exact multiple of the kernel): one thread per output
// window writes its whole k x k block of gradInput -- the window's winner (indices) gets the window's gradient, every
// other cell 0. Each input cell belongs to exactly one window, so there are no atomics and no pre-zeroing, and the
// result is deterministic: the gather per input cell (maxpool2d_backward_deterministic) ran ~6x its memory floor.
extern ""C"" __global__ __launch_bounds__(256) void maxpool2d_backward_tiled(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
    int planes, int inHeight, int inWidth, int outHeight, int outWidth, int kernelH, int kernelW)
{
    long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)planes * outHeight * outWidth;
    if (w >= total) return;
    int ow = (int)(w % outWidth);
    long long t = w / outWidth;
    int oh = (int)(t % outHeight);
    long long plane = t / outHeight;
    float g = gradOutput[w];
    int winner = indices[w];
    float* base = gradInput + plane * inHeight * inWidth;
    for (int kh = 0; kh < kernelH; kh++)
    {
        int ih = oh * kernelH + kh;
        for (int kw = 0; kw < kernelW; kw++)
        {
            int cell = ih * inWidth + ow * kernelW + kw;
            base[cell] = cell == winner ? g : 0.0f;
        }
    }
}

// PERF-164: Vectorized float4 non-overlapping 2x2 stride-2 maxpool2d backward (outWidth even).
// Each thread processes 2 horizontally adjacent output windows -> 2 float4 stores (8 floats) with zero atomics.
extern ""C"" __global__ __launch_bounds__(256) void maxpool2d_backward_2x2_s2_vec4(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
    int planes, int outHeight, int outWidth)
{
    const int halfOutW = outWidth >> 1;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)planes * outHeight * halfOutW;
    if (idx >= total) return;

    const int ow2 = (int)(idx % halfOutW);
    const long long t = idx / halfOutW;
    const int oh = (int)(t % outHeight);
    const long long plane = t / outHeight;

    const float2 g = __ldg(&reinterpret_cast<const float2*>(gradOutput)[idx]);
    const int2 win = __ldg(&reinterpret_cast<const int2*>(indices)[idx]);

    const int inWidth = outWidth << 1;
    const int inHeight = outHeight << 1;
    const int cell00 = (oh << 1) * inWidth + (ow2 << 2);
    const int cell10 = cell00 + inWidth;

    const float4 r0 = make_float4(
        win.x == cell00     ? g.x : 0.0f,
        win.x == cell00 + 1 ? g.x : 0.0f,
        win.y == cell00 + 2 ? g.y : 0.0f,
        win.y == cell00 + 3 ? g.y : 0.0f);
    const float4 r1 = make_float4(
        win.x == cell10     ? g.x : 0.0f,
        win.x == cell10 + 1 ? g.x : 0.0f,
        win.y == cell10 + 2 ? g.y : 0.0f,
        win.y == cell10 + 3 ? g.y : 0.0f);

    float* base = gradInput + plane * (long long)inHeight * inWidth;
    *reinterpret_cast<float4*>(base + cell00) = r0;
    *reinterpret_cast<float4*>(base + cell10) = r1;
}
// As maxpool2d_backward_tiled, with each window's winner found again from the input instead of read from saved
// indices: the window's first strict maximum, a winnerless window (all -inf or NaN) its first cell -- maxpool2d's and
// the CPU engine's rule. A compiled step recorded without indices replayed the whole pool under a tape to recover
// them (a forward pool, its index buffers' zero-fills, the backward and a copy).
extern ""C"" __global__ __launch_bounds__(256) void maxpool2d_backward_recompute_tiled(
    const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput,
    int planes, int inHeight, int inWidth, int outHeight, int outWidth, int kernelH, int kernelW)
{
    long long w = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)planes * outHeight * outWidth;
    if (w >= total) return;
    int ow = (int)(w % outWidth);
    long long t = w / outWidth;
    int oh = (int)(t % outHeight);
    long long plane = t / outHeight;
    const float* in = input + plane * inHeight * inWidth;
    float* out = gradInput + plane * inHeight * inWidth;
    // maxpool2d's rule (pool_take): the window's first cell, then only a strictly greater one, on the bits.
    unsigned int best = 0u;
    bool have = false;
    int winner = (oh * kernelH) * inWidth + ow * kernelW;
    for (int kh = 0; kh < kernelH; kh++)
        for (int kw = 0; kw < kernelW; kw++)
        {
            int cell = (oh * kernelH + kh) * inWidth + ow * kernelW + kw;
            unsigned int v = __float_as_uint(in[cell]);
            if (pool_take(have, v, best)) { best = v; winner = cell; have = true; }
        }
    float g = gradOutput[w];
    for (int kh = 0; kh < kernelH; kh++)
        for (int kw = 0; kw < kernelW; kw++)
        {
            int cell = (oh * kernelH + kh) * inWidth + ow * kernelW + kw;
            out[cell] = cell == winner ? g : 0.0f;
        }
}
__device__ __forceinline__ void avgpool2d_at(
    const float* __restrict__ input, float* __restrict__ output,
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
    const float* __restrict__ input, float* __restrict__ output,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int kernelH, int kernelW,
    int strideH, int strideW, int padH, int padW, int countIncludePad)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        avgpool2d_at(input, output, batch, channels, inHeight, inWidth, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, countIncludePad, gridStrideZ);
}

// Average Pooling 2D backward pass
__device__ __forceinline__ void avgpool2d_backward_at(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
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

    // Only the windows that can cover (ih, iw): hStart <= ih < hStart + kernelH with hStart = oh * strideH - padH, so
    // oh in [ceil((ih + padH - kernelH + 1) / strideH), floor((ih + padH) / strideH)] (clamped to the output). Visiting
    // every output position made each thread's work proportional to the whole output plane (256 windows tested per
    // element for a 2x2 pool from 32x32), measured as 3.4 ms per DenseNet transition backward against a 0.1 ms copy.
    // The order of the summed terms is unchanged (ascending oh, then ow).
    const int ohLo = max(0, (ih + padH - kernelH + strideH) / strideH);
    const int ohHi = min(outHeight - 1, (ih + padH) / strideH);
    const int owLo = max(0, (iw + padW - kernelW + strideW) / strideW);
    const int owHi = min(outWidth - 1, (iw + padW) / strideW);
    for (int oh = ohLo; oh <= ohHi; oh++) {
        for (int ow = owLo; ow <= owHi; ow++) {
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
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
    int batch, int channels, int inHeight, int inWidth,
    int outHeight, int outWidth, int kernelH, int kernelW,
    int strideH, int strideW, int padH, int padW, int countIncludePad)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels; gridStrideZ += gridDim.z)
        avgpool2d_backward_at(gradOutput, gradInput, batch, channels, inHeight, inWidth, outHeight, outWidth, kernelH, kernelW, strideH, strideW, padH, padW, countIncludePad, gridStrideZ);
}

// PERF-164: Vectorized float4 non-overlapping 2x2 stride-2 avgpool2d backward (outWidth even).
// Every 2x2 window is fully in-bounds (pad=0, in=2*out), so divisor is always 4 (scale 0.25f).
extern ""C"" __global__ __launch_bounds__(256) void avgpool2d_backward_2x2_s2_vec4(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
    int planes, int outHeight, int outWidth)
{
    const int halfOutW = outWidth >> 1;
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)planes * outHeight * halfOutW;
    if (idx >= total) return;

    const int ow2 = (int)(idx % halfOutW);
    const long long t = idx / halfOutW;
    const int oh = (int)(t % outHeight);
    const long long plane = t / outHeight;

    const float2 g = __ldg(&reinterpret_cast<const float2*>(gradOutput)[idx]);
    const float g0 = g.x * 0.25f;
    const float g1 = g.y * 0.25f;
    const float4 v = make_float4(g0, g0, g1, g1);

    const int inWidth = outWidth << 1;
    const int inHeight = outHeight << 1;
    const int cell00 = (oh << 1) * inWidth + (ow2 << 2);
    float* base = gradInput + plane * (long long)inHeight * inWidth;
    *reinterpret_cast<float4*>(base + cell00) = v;
    *reinterpret_cast<float4*>(base + cell00 + inWidth) = v;
}

// PERF-164: Vectorized float2 non-overlapping 2x2 stride-2 avgpool2d backward (any outWidth).
extern ""C"" __global__ __launch_bounds__(256) void avgpool2d_backward_2x2_s2(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
    int planes, int outHeight, int outWidth)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)planes * outHeight * outWidth;
    if (idx >= total) return;

    const int ow = (int)(idx % outWidth);
    const long long t = idx / outWidth;
    const int oh = (int)(t % outHeight);
    const long long plane = t / outHeight;

    const float g = __ldg(&gradOutput[idx]) * 0.25f;
    const float2 v = make_float2(g, g);

    const int inWidth = outWidth << 1;
    const int inHeight = outHeight << 1;
    const int cell00 = (oh << 1) * inWidth + (ow << 1);
    float* base = gradInput + plane * (long long)inHeight * inWidth;
    *reinterpret_cast<float2*>(base + cell00) = v;
    *reinterpret_cast<float2*>(base + cell00 + inWidth) = v;
}

// Global Average Pooling 2D
extern ""C"" __global__ __launch_bounds__(256) void global_avgpool2d(
    const float* __restrict__ input, float* __restrict__ output, int batch, int channels, int height, int width)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int c = idx % channels;
    int b = idx / channels;

    if (b >= batch) return;

    float sum = 0.0f;
    int spatialSize = height * width;

    for (int h = 0; h < height; h++) {
        for (int w = 0; w < width; w++) {
            sum += input[((b * channels + c) * height + h) * width + w];
        }
    }

    output[b * channels + c] = sum / (float)spatialSize;
}

// Global Max Pooling 2D with optional indices for backward pass
extern ""C"" __global__ __launch_bounds__(256) void global_maxpool2d(
    const float* __restrict__ input, float* __restrict__ output, int* __restrict__ indices,
    int batch, int channels, int height, int width, int saveIndices)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int c = idx % channels;
    int b = idx / channels;

    if (b >= batch) return;

    unsigned int maxBits = 0xFF800000u;
    bool have = false;
    int maxIdx = 0;
    int spatialSize = height * width;

    for (int h = 0; h < height; h++) {
        for (int w = 0; w < width; w++) {
            int spatialIdx = h * width + w;
            unsigned int val = __float_as_uint(input[((b * channels + c) * height + h) * width + w]);
            if (pool_take(have, val, maxBits)) {
                maxBits = val;
                maxIdx = spatialIdx;
                have = true;
            }
        }
    }

    int outIdx = b * channels + c;
    output[outIdx] = __uint_as_float(maxBits);
    if (saveIndices) indices[outIdx] = maxIdx;
}

// Global Average Pooling 2D Backward
// Each thread handles one output element, broadcasting gradient back to all input positions
extern ""C"" __global__ __launch_bounds__(256) void global_avgpool2d_backward(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput, int batch, int channels, int height, int width)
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

// Global Max Pooling 2D Backward with indices
// Each thread handles one output gradient, scattering it to the max input position
extern ""C"" __global__ __launch_bounds__(256) void global_maxpool2d_backward(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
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
    // NON-DETERMINISTIC (issue #382): only one outputs writes per (b, c) here, BUT
    // multiple grid_z values share the same maxIdx, so atomic ordering matters when
    // multiple gradOutput[idx] target the same input cell across re-runs at different
    // launch configurations. Deterministic variant below.
    atomicAdd(&gradInput[inputOffset + maxIdx], grad);
}

// global_maxpool2d_backward — bit-deterministic variant (issue #382).
// Each (b, c) has exactly one output and one maxIdx, and inputOffset is
// derived from (b, c) — so every thread owns a unique gradInput slot. The
// 1D launch (one thread per (b, c) output cell) writes its grad with `=`,
// no atomic and no race. Caller pre-zeros gradInput; non-maxIdx positions
// stay zero by construction.
extern ""C"" __global__ __launch_bounds__(256) void global_maxpool2d_backward_deterministic(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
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

// Adaptive Average Pooling 2D
extern ""C"" __global__ __launch_bounds__(256) void adaptive_avgpool2d(
    const float* input, float* output,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth)
{
    // One thread per output element over a flat 1D grid. A 16x16 block per (b, c) plane left a 4x4 output with 240 of
    // 256 threads idle (~50 us for the parity CNN's [64,32,14,14] -> 4x4), and capped batch * channels at 65535.
    long long flat = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (flat >= (long long)batch * channels * outHeight * outWidth) return;
    int ow = (int)(flat % outWidth);
    int oh = (int)((flat / outWidth) % outHeight);
    long long plane = flat / ((long long)outWidth * outHeight);
    int c = (int)(plane % channels);
    int b = (int)(plane / channels);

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

// ===========================================================================
// 3D POOLING KERNELS
// ===========================================================================

// Max Pooling 3D with optional indices for backward pass
// Input layout: NCDHW (batch, channels, depth, height, width)
__device__ __forceinline__ void maxpool3d_at(
    const float* __restrict__ input, float* __restrict__ output, int* __restrict__ indices,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth,
    int kernelD, int kernelH, int kernelW,
    int strideD, int strideH, int strideW,
    int saveIndices, int gridStrideZ)
{
    // Thread maps to (ow, oh) with grid z for (batch * channels * outDepth)
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int linear_z = gridStrideZ;

    int od = linear_z % outDepth;
    int c = (linear_z / outDepth) % channels;
    int b = linear_z / (outDepth * channels);

    if (ow >= outWidth || oh >= outHeight || od >= outDepth || b >= batch) return;

    unsigned int maxBits = 0xFF800000u;
    bool have = false;
    int maxIdx = 0;

    // Iterate over 3D kernel window
    for (int kd = 0; kd < kernelD; kd++) {
        int id = od * strideD + kd;
        if (id >= inDepth) continue;

        for (int kh = 0; kh < kernelH; kh++) {
            int ih = oh * strideH + kh;
            if (ih >= inHeight) continue;

            for (int kw = 0; kw < kernelW; kw++) {
                int iw = ow * strideW + kw;
                if (iw >= inWidth) continue;

                // NCDHW layout: ((b * C + c) * D + d) * H * W + h * W + w
                int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth
                             + ih * inWidth + iw;
                unsigned int val = __float_as_uint(input[inputIdx]);

                if (pool_take(have, val, maxBits)) {
                    maxBits = val;
                    // Store linear index within the spatial volume for this (b,c)
                    maxIdx = id * inHeight * inWidth + ih * inWidth + iw;
                    have = true;
                }
            }
        }
    }

    // Output index: NCDHW layout
    int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
               + oh * outWidth + ow;
    output[outIdx] = __uint_as_float(maxBits);

    if (saveIndices) {
        indices[outIdx] = maxIdx;
    }
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool3d(
    const float* __restrict__ input, float* __restrict__ output, int* __restrict__ indices,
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

// Max Pooling 3D backward pass
__device__ __forceinline__ void maxpool3d_backward_at(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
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

    // Decode maxIdx back to (id, ih, iw)
    int spatialHW = inHeight * inWidth;
    int id = maxIdx / spatialHW;
    int rem = maxIdx % spatialHW;
    int ih = rem / inWidth;
    int iw = rem % inWidth;

    int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth
                 + ih * inWidth + iw;
    atomicAdd(&gradInput[inputIdx], grad);
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool3d_backward(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * outDepth; gridStrideZ += gridDim.z)
        maxpool3d_backward_at(gradOutput, indices, gradInput, batch, channels, inDepth, inHeight, inWidth, outDepth, outHeight, outWidth, gridStrideZ);
}

// maxpool3d_backward — bit-deterministic variant (issue #382).
// One thread per (b, c, id, ih, iw) input cell scans every output position and
// accumulates gradients from output cells whose indices[outIdx] points here.
__device__ __forceinline__ void maxpool3d_backward_deterministic_at(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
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
                if (indices[outIdx] == targetMaxIdx) {
                    sum += gradOutput[outIdx];
                }
            }
        }
    }
    gradInput[((b * channels + c) * inDepth + id) * inHeight * inWidth + ih * inWidth + iw] += sum;
}
extern ""C"" __global__ __launch_bounds__(256) void maxpool3d_backward_deterministic(
    const float* __restrict__ gradOutput, const int* __restrict__ indices, float* __restrict__ gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int outDepth, int outHeight, int outWidth)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * inDepth; gridStrideZ += gridDim.z)
        maxpool3d_backward_deterministic_at(gradOutput, indices, gradInput, batch, channels, inDepth, inHeight, inWidth, outDepth, outHeight, outWidth, gridStrideZ);
}

// Average Pooling 3D
// Input layout: NCDHW (batch, channels, depth, height, width)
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
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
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

    // Iterate over all output positions that could have used this input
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
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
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

// ===========================================================================
// 2D UPSAMPLING KERNELS
// ===========================================================================

// Nearest Neighbor Upsample 2D (fast 2x vectorized path: 3D grid over input, float2 stores, zero div/mod)
extern ""C"" __global__ __launch_bounds__(256) void nearest_neighbor_upsample_2x(
    const float* __restrict__ input, float* __restrict__ output,
    int batchChannels, int height, int width)
{
    int iw = blockIdx.x * blockDim.x + threadIdx.x;
    int ih = blockIdx.y * blockDim.y + threadIdx.y;
    if (iw >= width || ih >= height) return;

    int outWidth = width * 2;
    long long inPlaneStride = (long long)height * width;
    long long outPlaneStride = (long long)(height * 2) * outWidth;

    for (int bc = blockIdx.z; bc < batchChannels; bc += gridDim.z) {
        float v = __ldg(&input[bc * inPlaneStride + ih * width + iw]);
        float2 v2 = make_float2(v, v);
        float* outBase = output + bc * outPlaneStride + (long long)(ih * 2) * outWidth;
        reinterpret_cast<float2*>(outBase)[iw] = v2;
        reinterpret_cast<float2*>(outBase + outWidth)[iw] = v2;
    }
}

// Nearest Neighbor Upsample 2D
// Each thread handles one output element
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

    // Map output coord to input coord (nearest neighbor)
    int ih = oh / scaleFactor;
    int iw = ow / scaleFactor;

    int inputIdx = bc * height * width + ih * width + iw;
    output[idx] = input[inputIdx];
}

// Nearest Neighbor Upsample 2D backward pass
// Iterates over INPUT elements to avoid race conditions and atomic contention
// Each thread accumulates gradients from the scaleFactor x scaleFactor output region
extern ""C"" __global__ __launch_bounds__(256) void nearest_neighbor_upsample_backward(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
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

// ===========================================================================
// 3D UPSAMPLING KERNELS
// ===========================================================================

// Nearest Neighbor Upsample 3D
// Upsamples each spatial dimension by integer scale factors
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

    // Map output coord to input coord (nearest neighbor)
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

// Nearest Neighbor Upsample 3D backward pass
__device__ __forceinline__ void nearest_upsample3d_backward_at(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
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

    // Map output coord to input coord
    int id = od / scaleD;
    int ih = oh / scaleH;
    int iw = ow / scaleW;

    int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
               + oh * outWidth + ow;
    int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth
                 + ih * inWidth + iw;

    atomicAdd(&gradInput[inputIdx], gradOutput[outIdx]);
}
extern ""C"" __global__ __launch_bounds__(256) void nearest_upsample3d_backward(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int scaleD, int scaleH, int scaleW)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * inDepth * scaleD; gridStrideZ += gridDim.z)
        nearest_upsample3d_backward_at(gradOutput, gradInput, batch, channels, inDepth, inHeight, inWidth, scaleD, scaleH, scaleW, gridStrideZ);
}

// nearest_upsample3d_backward — bit-deterministic variant (issue #382).
// One thread per (b, c, id, ih, iw) input cell sums the gradients from the
// scaleD*scaleH*scaleW output cells that map back to this input cell.
__device__ __forceinline__ void nearest_upsample3d_backward_deterministic_at(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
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
    int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth + ih * inWidth + iw;
    gradInput[inputIdx] += sum;
}
extern ""C"" __global__ __launch_bounds__(256) void nearest_upsample3d_backward_deterministic(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
    int batch, int channels,
    int inDepth, int inHeight, int inWidth,
    int scaleD, int scaleH, int scaleW)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * channels * inDepth; gridStrideZ += gridDim.z)
        nearest_upsample3d_backward_deterministic_at(gradOutput, gradInput, batch, channels, inDepth, inHeight, inWidth, scaleD, scaleH, scaleW, gridStrideZ);
}

// ===========================================================================
// BILINEAR UPSAMPLE 2D
// ===========================================================================

// Bilinear interpolation upsampling (align_corners=false)
// Maps output pixel to input coordinate, then does 2x2 bilinear interpolation
extern ""C"" __global__ __launch_bounds__(256) void bilinear_upsample(
    const float* __restrict__ input, float* __restrict__ output,
    int batchChannels, int inHeight, int inWidth, int outHeight, int outWidth)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalOut = batchChannels * outHeight * outWidth;
    if (idx >= totalOut) return;

    int ow = idx % outWidth;
    int oh = (idx / outWidth) % outHeight;
    int bc = idx / (outHeight * outWidth);

    // Compute source coordinates (align_corners=false: half-pixel offset)
    float scaleH = (float)inHeight / (float)outHeight;
    float scaleW = (float)inWidth / (float)outWidth;
    float srcH = ((float)oh + 0.5f) * scaleH - 0.5f;
    float srcW = ((float)ow + 0.5f) * scaleW - 0.5f;

    int h0 = (int)floorf(srcH);
    int w0 = (int)floorf(srcW);
    int h1 = h0 + 1;
    int w1 = w0 + 1;
    float hLerp = srcH - (float)h0;
    float wLerp = srcW - (float)w0;

    // Clamp to valid range
    h0 = max(0, min(h0, inHeight - 1));
    h1 = max(0, min(h1, inHeight - 1));
    w0 = max(0, min(w0, inWidth - 1));
    w1 = max(0, min(w1, inWidth - 1));

    int baseIdx = bc * inHeight * inWidth;
    float v00 = __ldg(&input[baseIdx + h0 * inWidth + w0]);
    float v01 = __ldg(&input[baseIdx + h0 * inWidth + w1]);
    float v10 = __ldg(&input[baseIdx + h1 * inWidth + w0]);
    float v11 = __ldg(&input[baseIdx + h1 * inWidth + w1]);

    float top = v00 + wLerp * (v01 - v00);
    float bottom = v10 + wLerp * (v11 - v10);
    output[idx] = top + hLerp * (bottom - top);
}

// Bilinear upsampling backward pass
extern ""C"" __global__ __launch_bounds__(256) void bilinear_upsample_backward(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
    int batchChannels, int inHeight, int inWidth, int outHeight, int outWidth)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalOut = batchChannels * outHeight * outWidth;
    if (idx >= totalOut) return;

    int ow = idx % outWidth;
    int oh = (idx / outWidth) % outHeight;
    int bc = idx / (outHeight * outWidth);

    float scaleH = (float)inHeight / (float)outHeight;
    float scaleW = (float)inWidth / (float)outWidth;
    float srcH = ((float)oh + 0.5f) * scaleH - 0.5f;
    float srcW = ((float)ow + 0.5f) * scaleW - 0.5f;

    int h0 = (int)floorf(srcH);
    int w0 = (int)floorf(srcW);
    int h1 = h0 + 1;
    int w1 = w0 + 1;
    float hLerp = srcH - (float)h0;
    float wLerp = srcW - (float)w0;

    h0 = max(0, min(h0, inHeight - 1));
    h1 = max(0, min(h1, inHeight - 1));
    w0 = max(0, min(w0, inWidth - 1));
    w1 = max(0, min(w1, inWidth - 1));

    float grad = __ldg(&gradOutput[idx]);
    int baseIdx = bc * inHeight * inWidth;

    atomicAdd(&gradInput[baseIdx + h0 * inWidth + w0], grad * (1.0f - hLerp) * (1.0f - wLerp));
    atomicAdd(&gradInput[baseIdx + h0 * inWidth + w1], grad * (1.0f - hLerp) * wLerp);
    atomicAdd(&gradInput[baseIdx + h1 * inWidth + w0], grad * hLerp * (1.0f - wLerp));
    atomicAdd(&gradInput[baseIdx + h1 * inWidth + w1], grad * hLerp * wLerp);
}

// bilinear_upsample_backward — bit-deterministic variant (issue #382).
// One thread per (bc, ih, iw) input cell scans every output position; for each
// output position checks whether this input cell is one of its 4 bilinear corners
// and accumulates the corresponding weighted gradient.
extern ""C"" __global__ __launch_bounds__(256) void bilinear_upsample_backward_deterministic(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
    int batchChannels, int inHeight, int inWidth, int outHeight, int outWidth)
{
    int iwIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int ihIdx = blockIdx.y * blockDim.y + threadIdx.y;
    int bc = blockIdx.z;
    if (iwIdx >= inWidth || ihIdx >= inHeight || bc >= batchChannels) return;

    float sum = 0.0f;
    float scaleH = (float)inHeight / (float)outHeight;
    float scaleW = (float)inWidth / (float)outWidth;

    for (int oh = 0; oh < outHeight; oh++) {
        for (int ow = 0; ow < outWidth; ow++) {
            float srcH = ((float)oh + 0.5f) * scaleH - 0.5f;
            float srcW = ((float)ow + 0.5f) * scaleW - 0.5f;
            int h0 = (int)floorf(srcH);
            int w0 = (int)floorf(srcW);
            int h1 = h0 + 1;
            int w1 = w0 + 1;
            float hLerp = srcH - (float)h0;
            float wLerp = srcW - (float)w0;

            h0 = max(0, min(h0, inHeight - 1));
            h1 = max(0, min(h1, inHeight - 1));
            w0 = max(0, min(w0, inWidth - 1));
            w1 = max(0, min(w1, inWidth - 1));

            int outIdx = (bc * outHeight + oh) * outWidth + ow;
            float grad = gradOutput[outIdx];

            if (h0 == ihIdx && w0 == iwIdx) sum += grad * (1.0f - hLerp) * (1.0f - wLerp);
            if (h0 == ihIdx && w1 == iwIdx) sum += grad * (1.0f - hLerp) * wLerp;
            if (h1 == ihIdx && w0 == iwIdx) sum += grad * hLerp * (1.0f - wLerp);
            if (h1 == ihIdx && w1 == iwIdx) sum += grad * hLerp * wLerp;
        }
    }
    int baseIdx = bc * inHeight * inWidth;
    gradInput[baseIdx + ihIdx * inWidth + iwIdx] += sum;
}

// PERF-164: Zero-atomic, deterministic shared-memory 2x bilinear upsample backward (outH == 2*inH, outW == 2*inW).
// Uses separable [0.25, 0.75, 0.75, 0.25] gather with coordinate-clamped halo so boundary weights (1.0) are exact.
extern ""C"" __global__ __launch_bounds__(256) void bilinear_upsample_backward_2x_smem(
    const float* __restrict__ gradOutput, float* __restrict__ gradInput,
    int batchChannels, int inHeight, int inWidth)
{
    __shared__ float smem[34][36];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 16 + tx;
    const int baseInX = blockIdx.x * 16;
    const int baseInY = blockIdx.y * 16;
    const int outHeight = inHeight << 1;
    const int outWidth = inWidth << 1;
    const int baseOutX = (baseInX << 1) - 1;
    const int baseOutY = (baseInY << 1) - 1;
    const long long outPlaneSize = (long long)outHeight * outWidth;
    const long long inPlaneSize = (long long)inHeight * inWidth;

    for (int bc = blockIdx.z; bc < batchChannels; bc += gridDim.z)
    {
        const float* __restrict__ goPlane = gradOutput + (long long)bc * outPlaneSize;

        // Cooperatively load 34x34 halo tile (1156 elements across 256 threads)
        #pragma unroll
        for (int idx = tid; idx < 1156; idx += 256)
        {
            int sy = idx / 34;
            int sx = idx - sy * 34;
            int oy = baseOutY + sy;
            int ox = baseOutX + sx;
            oy = oy < 0 ? 0 : (oy >= outHeight ? outHeight - 1 : oy);
            ox = ox < 0 ? 0 : (ox >= outWidth ? outWidth - 1 : ox);
            smem[sy][sx] = __ldg(&goPlane[oy * outWidth + ox]);
        }
        __syncthreads();

        const int ix = baseInX + tx;
        const int iy = baseInY + ty;
        if (ix < inWidth && iy < inHeight)
        {
            const int sy = ty << 1;
            const int sx = tx << 1;
            float r0 = 0.25f * (smem[sy    ][sx] + smem[sy    ][sx + 3]) + 0.75f * (smem[sy    ][sx + 1] + smem[sy    ][sx + 2]);
            float r1 = 0.25f * (smem[sy + 1][sx] + smem[sy + 1][sx + 3]) + 0.75f * (smem[sy + 1][sx + 1] + smem[sy + 1][sx + 2]);
            float r2 = 0.25f * (smem[sy + 2][sx] + smem[sy + 2][sx + 3]) + 0.75f * (smem[sy + 2][sx + 1] + smem[sy + 2][sx + 2]);
            float r3 = 0.25f * (smem[sy + 3][sx] + smem[sy + 3][sx + 3]) + 0.75f * (smem[sy + 3][sx + 1] + smem[sy + 3][sx + 2]);
            float sum = 0.25f * (r0 + r3) + 0.75f * (r1 + r2);
            gradInput[(long long)bc * inPlaneSize + iy * inWidth + ix] = sum;
        }
        if (bc + gridDim.z < batchChannels)
            __syncthreads();
    }
}

// #775: Adaptive max pooling 2D (NCHW). One thread per output element; the pooling window bounds derive
// from the output/input ratio. CUDA mirror of the OpenCL adaptive_max_pool2d kernel (1D-dispatched here).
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

// Warp-per-plane Global Average Pooling 2D: 8 warps (256 threads) per block, each warp reduces one (b, c) plane
// with coalesced memory accesses and __shfl_down_sync warp reduction.
extern ""C"" __global__ __launch_bounds__(256) void global_avgpool2d_warp(
    const float* __restrict__ input, float* __restrict__ output, int batch, int channels, int height, int width)
{
    int warpGlobal = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int totalPlanes = batch * channels;
    if (warpGlobal >= totalPlanes) return;

    int spatialSize = height * width;
    const float* plane = input + (size_t)warpGlobal * (unsigned int)spatialSize;
    float sum = 0.0f;

    if ((((size_t)plane & 15) == 0) && spatialSize >= 4) {
        int n4 = spatialSize >> 2;
        const float4* p4 = (const float4*)plane;
        for (int i = lane; i < n4; i += 32) {
            float4 v = __ldg(&p4[i]);
            sum += (v.x + v.y) + (v.z + v.w);
        }
        int tailStart = n4 << 2;
        for (int i = tailStart + lane; i < spatialSize; i += 32) {
            sum += __ldg(&plane[i]);
        }
    } else {
        for (int i = lane; i < spatialSize; i += 32) {
            sum += __ldg(&plane[i]);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }

    if (lane == 0) {
        output[warpGlobal] = sum / (float)spatialSize;
    }
}

// Specialized 2x2 stride-2 pad-0 MaxPool2D: unrolled 4-cell comparison with exact pool_take semantics.
extern ""C"" __global__ __launch_bounds__(256) void maxpool2d_k2s2_p0(
    const float* __restrict__ input, float* __restrict__ output, int* __restrict__ indices,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth, int saveIndices)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    if (ow >= outWidth || oh >= outHeight) return;

    int totalPlanes = batch * channels;
    int ih = oh << 1;
    int iw = ow << 1;
    int inPlaneStride = inHeight * inWidth;
    int outPlaneStride = outHeight * outWidth;
    int row0 = ih * inWidth + iw;
    int row1 = row0 + inWidth;
    int outOff = oh * outWidth + ow;

    for (int plane = blockIdx.z; plane < totalPlanes; plane += gridDim.z) {
        const float* inP = input + (size_t)plane * (unsigned int)inPlaneStride;
        unsigned int b0 = __float_as_uint(__ldg(&inP[row0]));
        unsigned int b1 = __float_as_uint(__ldg(&inP[row0 + 1]));
        unsigned int b2 = __float_as_uint(__ldg(&inP[row1]));
        unsigned int b3 = __float_as_uint(__ldg(&inP[row1 + 1]));

        unsigned int maxBits = b0;
        int maxIdx = row0;
        if (xf_gt(b1, maxBits)) { maxBits = b1; maxIdx = row0 + 1; }
        if (xf_gt(b2, maxBits)) { maxBits = b2; maxIdx = row1; }
        if (xf_gt(b3, maxBits)) { maxBits = b3; maxIdx = row1 + 1; }

        size_t outIdx = (size_t)plane * (unsigned int)outPlaneStride + (unsigned int)outOff;
        output[outIdx] = __uint_as_float(maxBits);
        if (saveIndices) {
            indices[outIdx] = maxIdx;
        }
    }
}

// Specialized 2x2 stride-2 pad-0 AvgPool2D: unrolled 4-cell average with zero bounds checks.
extern ""C"" __global__ __launch_bounds__(256) void avgpool2d_k2s2_p0(
    const float* __restrict__ input, float* __restrict__ output,
    int batch, int channels, int inHeight, int inWidth, int outHeight, int outWidth)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    if (ow >= outWidth || oh >= outHeight) return;

    int totalPlanes = batch * channels;
    int ih = oh << 1;
    int iw = ow << 1;
    int inPlaneStride = inHeight * inWidth;
    int outPlaneStride = outHeight * outWidth;
    int row0 = ih * inWidth + iw;
    int row1 = row0 + inWidth;
    int outOff = oh * outWidth + ow;

    for (int plane = blockIdx.z; plane < totalPlanes; plane += gridDim.z) {
        const float* inP = input + (size_t)plane * (unsigned int)inPlaneStride;
        float sum = (__ldg(&inP[row0]) + __ldg(&inP[row0 + 1])) + (__ldg(&inP[row1]) + __ldg(&inP[row1 + 1]));
        output[(size_t)plane * (unsigned int)outPlaneStride + (unsigned int)outOff] = sum * 0.25f;
    }
}
";
        }

        public static string[] GetKernelNames()
        {
            return new[]
            {
                "maxpool2d",
                "maxpool2d_backward",
                "maxpool2d_backward_deterministic",
            "maxpool2d_backward_tiled",
            "maxpool2d_backward_2x2_s2_vec4",
            "maxpool2d_backward_recompute_tiled",
                "avgpool2d",
                "avgpool2d_backward",
                "avgpool2d_backward_2x2_s2_vec4",
                "avgpool2d_backward_2x2_s2",
                "global_avgpool2d",
                "global_avgpool2d_warp",
                "maxpool2d_k2s2_p0",
                "avgpool2d_k2s2_p0",
                "global_maxpool2d",
                "global_avgpool2d_backward",
                "global_maxpool2d_backward",
                "global_maxpool2d_backward_deterministic",
                "adaptive_avgpool2d",
                "adaptive_max_pool2d",
                "maxpool3d",
                "maxpool3d_backward",
                "maxpool3d_backward_deterministic",
                "nearest_upsample3d_backward_deterministic",
                "bilinear_upsample_backward_deterministic",
                "bilinear_upsample_backward_2x_smem",
                "avgpool3d",
                "avgpool3d_backward",
                "nearest_neighbor_upsample",
                "nearest_neighbor_upsample_2x",
                "nearest_neighbor_upsample_backward",
                "nearest_upsample3d",
                "nearest_upsample3d_backward",
                "bilinear_upsample",
                "bilinear_upsample_backward"
            };
        }
    }
}
