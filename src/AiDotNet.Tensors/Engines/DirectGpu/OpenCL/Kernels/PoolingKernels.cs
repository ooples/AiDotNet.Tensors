// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Pooling kernels for neural network layers.

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels
{
    /// <summary>
    /// GPU kernels for pooling operations.
    /// </summary>
    internal static class PoolingKernels
    {
        /// <summary>
        /// Gets all pooling kernel sources.
        /// </summary>
        public static string GetSource()
        {
            return ExactFloatKernels.OpenCl + @"
// ===========================================================================
// POOLING KERNELS
// ===========================================================================

// The max-pool rule of the CPU engine, decided on bit patterns (ExactFloatKernels) because this program is built
// with fast/finite-math flags: a window's maximum is its first in-bounds cell, replaced only by a strictly greater
// one. The first of equal maxima (and of +0 / -0) wins, a NaN first cell stays, a later NaN never wins, and
// subnormals compare as themselves. 'have' is false before the first cell.
inline int pool_take(int have, uint v, uint m) { return !have || xf_gt(v, m); }

// Float add that is atomic on OpenCL 1.x, which has no native float atomics: retry a compare-exchange on the
// value's bit pattern until no other work-item changed it in between. The backward scatters below need it
// because several outputs can route to the SAME input cell (overlapping max-pool windows, every upsampled
// copy of a cell), and a plain read-modify-write drops all but one of the racing contributions.
inline void pooling_atomic_add_float(__global volatile float* addr, float val)
{
    // Every access to the cell is atomic: the seed comes from an atomic read (or with 0), and each failed
    // exchange hands back the value it found, which becomes the next expectation. A plain float read here
    // would race the other work-items' exchanges.
    __global volatile unsigned int* bits = (__global volatile unsigned int*)addr;
    unsigned int expected = atomic_or(bits, 0u);
    for (;;) {
        unsigned int next = as_uint(as_float(expected) + val);
        unsigned int found = atomic_cmpxchg(bits, expected, next);
        if (found == expected) break;
        expected = found;
    }
}

// Max Pooling 2D with optional indices for backward pass
__kernel void maxpool2d(
    __global const float* input,
    __global float* output,
    __global int* indices,
    const int batch,
    const int channels,
    const int inHeight,
    const int inWidth,
    const int outHeight,
    const int outWidth,
    const int kernelH,
    const int kernelW,
    const int strideH,
    const int strideW,
    const int padH,
    const int padW,
    const int saveIndices)
{
    const int ow = get_global_id(0);
    const int oh = get_global_id(1);
    const int idx2 = get_global_id(2);
    const int c = idx2 % channels;
    const int b = idx2 / channels;

    if (ow >= outWidth || oh >= outHeight || b >= batch) return;

    uint maxBits = 0xFF800000u;   // -inf, kept only by a window with no in-bounds cell
    int maxIdx = 0, have = 0;

    for (int kh = 0; kh < kernelH; kh++) {
        for (int kw = 0; kw < kernelW; kw++) {
            int ih = oh * strideH - padH + kh;
            int iw = ow * strideW - padW + kw;

            if (ih >= 0 && ih < inHeight && iw >= 0 && iw < inWidth) {
                int inputIdx = ((b * channels + c) * inHeight + ih) * inWidth + iw;
                uint val = as_uint(input[inputIdx]);
                if (pool_take(have, val, maxBits)) {
                    maxBits = val;
                    maxIdx = ih * inWidth + iw;
                    have = 1;
                }
            }
        }
    }

    int outIdx = ((b * channels + c) * outHeight + oh) * outWidth + ow;
    output[outIdx] = as_float(maxBits);
    if (saveIndices) {
        indices[outIdx] = maxIdx;
    }
}

// maxpool2d for a 2x2 window at stride 2, unpadded, over rows whose width is a multiple of 4: each work item computes
// two adjacent outputs of one row from one four-wide load of each of its two input rows (maxpool2d ran an item per
// output, each reading its four inputs singly). The comparisons, their order and the saved index are maxpool2d's.
__kernel void maxpool2d_2x2s2(
    __global const float* input,
    __global float* output,
    __global int* indices,
    const int planes,
    const int inHeight,
    const int inWidth,
    const int outHeight,
    const int outWidth,
    const int saveIndices)
{
    const int pairs = outWidth >> 1;
    const long gid = get_global_id(0);
    if (gid >= (long)planes * outHeight * pairs) return;
    const int pr = (int)(gid % pairs);
    const long t = gid / pairs;
    const int oh = (int)(t % outHeight);
    const long plane = t / outHeight;
    const int ih = 2 * oh, iw = 4 * pr;
    __global const float* row = input + (plane * inHeight + ih) * inWidth + iw;
    // Loaded as bit patterns: the window's first cell, then a strictly greater one (pool_take's rule).
    __global const uint* rowBits = (__global const uint*)row;
    const uint4 a = vload4(0, rowBits), b = vload4(0, rowBits + inWidth);
    const int top = ih * inWidth + iw, bottom = top + inWidth;
    uint m0 = a.x, m1 = a.z;
    int i0 = top, i1 = top + 2;
    if (xf_gt(a.y, m0)) { m0 = a.y; i0 = top + 1; }
    if (xf_gt(b.x, m0)) { m0 = b.x; i0 = bottom; }
    if (xf_gt(b.y, m0)) { m0 = b.y; i0 = bottom + 1; }
    if (xf_gt(a.w, m1)) { m1 = a.w; i1 = top + 3; }
    if (xf_gt(b.z, m1)) { m1 = b.z; i1 = bottom + 2; }
    if (xf_gt(b.w, m1)) { m1 = b.w; i1 = bottom + 3; }
    const long o = (plane * outHeight + oh) * outWidth + 2 * pr;
    vstore2((uint2)(m0, m1), 0, (__global uint*)(output + o));
    if (saveIndices) vstore2((int2)(i0, i1), 0, indices + o);
}

// Max Pooling 2D backward pass
__kernel void maxpool2d_backward(
    __global const float* gradOutput,
    __global const int* indices,
    __global float* gradInput,
    const int batch,
    const int channels,
    const int inHeight,
    const int inWidth,
    const int outHeight,
    const int outWidth)
{
    const int ow = get_global_id(0);
    const int oh = get_global_id(1);
    const int idx2 = get_global_id(2);
    const int c = idx2 % channels;
    const int b = idx2 / channels;

    if (ow >= outWidth || oh >= outHeight || b >= batch) return;

    int outIdx = ((b * channels + c) * outHeight + oh) * outWidth + ow;
    float grad = gradOutput[outIdx];
    int maxIdx = indices[outIdx];

    int ih = maxIdx / inWidth;
    int iw = maxIdx % inWidth;
    int inputIdx = ((b * channels + c) * inHeight + ih) * inWidth + iw;

    // Overlapping windows can share a winner, so this must accumulate atomically.
    pooling_atomic_add_float(&gradInput[inputIdx], grad);
}

// Average Pooling 2D
__kernel void avgpool2d(
    __global const float* input,
    __global float* output,
    const int batch,
    const int channels,
    const int inHeight,
    const int inWidth,
    const int outHeight,
    const int outWidth,
    const int kernelH,
    const int kernelW,
    const int strideH,
    const int strideW,
    const int padH,
    const int padW,
    const int countIncludePad)
{
    const int ow = get_global_id(0);
    const int oh = get_global_id(1);
    const int idx2 = get_global_id(2);
    const int c = idx2 % channels;
    const int b = idx2 / channels;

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

// Average Pooling 2D — 2x2 stride-2 unpadded fast path (vectorized vload4/vstore2, 2 adjacent outputs per item)
__kernel void avgpool2d_2x2s2(
    __global const float* input,
    __global float* output,
    const int planes,
    const int inHeight,
    const int inWidth,
    const int outHeight,
    const int outWidth)
{
    const int pairs = outWidth >> 1;
    const long gid = get_global_id(0);
    if (gid >= (long)planes * outHeight * pairs) return;
    const int pr = (int)(gid % pairs);
    const long t = gid / pairs;
    const int oh = (int)(t % outHeight);
    const long plane = t / outHeight;
    const int ih = 2 * oh, iw = 4 * pr;
    __global const float* row = input + (plane * inHeight + ih) * inWidth + iw;
    const float4 a = vload4(0, row), b = vload4(0, row + inWidth);
    const float s0 = (a.x + a.y + b.x + b.y) * 0.25f;
    const float s1 = (a.z + a.w + b.z + b.w) * 0.25f;
    const long o = (plane * outHeight + oh) * outWidth + 2 * pr;
    vstore2((float2)(s0, s1), 0, output + o);
}

// Average Pooling 2D backward pass
__kernel void avgpool2d_backward(
    __global const float* gradOutput,
    __global float* gradInput,
    const int batch,
    const int channels,
    const int inHeight,
    const int inWidth,
    const int outHeight,
    const int outWidth,
    const int kernelH,
    const int kernelW,
    const int strideH,
    const int strideW,
    const int padH,
    const int padW,
    const int countIncludePad)
{
    const int iw = get_global_id(0);
    const int ih = get_global_id(1);
    const int idx2 = get_global_id(2);
    const int c = idx2 % channels;
    const int b = idx2 / channels;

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

// Global Average Pooling 2D — 256-thread workgroup shared-memory parallel reduction (one workgroup per (b, c) plane)
__kernel void global_avgpool2d(
    __global const float* input,
    __global float* output,
    const int batch,
    const int channels,
    const int height,
    const int width)
{
    __local float sdata[256];
    const int plane = get_group_id(0);
    const int lid = get_local_id(0);
    const int lsize = get_local_size(0);
    if (plane >= batch * channels) return;

    const int spatialSize = height * width;
    __global const float* src = input + (long)plane * spatialSize;
    float sum = 0.0f;
    for (int i = lid; i < spatialSize; i += lsize) {
        sum += src[i];
    }
    sdata[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = lsize >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) {
            sdata[lid] += sdata[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        output[plane] = spatialSize > 0 ? (sdata[0] / (float)spatialSize) : 0.0f;
    }
}

// Global Max Pooling 2D
__kernel void global_maxpool2d(
    __global const float* input,
    __global float* output,
    const int batch,
    const int channels,
    const int height,
    const int width)
{
    const int idx = get_global_id(0);
    const int c = idx % channels;
    const int b = idx / channels;

    if (b >= batch) return;

    // fmax under fast math flushed subnormals, dropped NaN first cells and took +0 over a leading -0.
    uint maxBits = 0xFF800000u;
    int have = 0;

    for (int h = 0; h < height; h++) {
        for (int w = 0; w < width; w++) {
            uint val = as_uint(input[((b * channels + c) * height + h) * width + w]);
            if (pool_take(have, val, maxBits)) { maxBits = val; have = 1; }
        }
    }

    output[b * channels + c] = as_float(maxBits);
}

// Global Max Pooling 2D with indices output for backward pass
__kernel void global_maxpool2d_with_indices(
    __global const float* input,
    __global float* output,
    __global int* indices,
    const int batch,
    const int channels,
    const int height,
    const int width)
{
    const int idx = get_global_id(0);
    const int c = idx % channels;
    const int b = idx / channels;

    if (b >= batch) return;

    uint maxBits = 0xFF800000u;
    int maxIdx = 0, have = 0;

    for (int h = 0; h < height; h++) {
        for (int w = 0; w < width; w++) {
            uint val = as_uint(input[((b * channels + c) * height + h) * width + w]);
            if (pool_take(have, val, maxBits)) {
                maxBits = val;
                maxIdx = h * width + w;  // Flattened spatial index
                have = 1;
            }
        }
    }

    output[b * channels + c] = as_float(maxBits);
    indices[b * channels + c] = maxIdx;
}

// Global Average Pooling 2D Backward
// Each work-item handles one element of the gradient input
__kernel void global_avgpool2d_backward(
    __global const float* gradOutput,
    __global float* gradInput,
    const int batch,
    const int channels,
    const int height,
    const int width)
{
    const int idx = get_global_id(0);
    const int spatialSize = height * width;
    const int totalElements = batch * channels * spatialSize;

    if (idx >= totalElements) return;

    const int w = idx % width;
    const int h = (idx / width) % height;
    const int c = (idx / (width * height)) % channels;
    const int b = idx / (channels * height * width);

    // Gradient is divided equally among all spatial positions
    float scale = 1.0f / (float)spatialSize;
    gradInput[idx] = gradOutput[b * channels + c] * scale;
}

// Global Max Pooling 2D Backward with indices
// Each work-item handles one output gradient, scattering it to the max input position
__kernel void global_maxpool2d_backward(
    __global const float* gradOutput,
    __global const int* indices,
    __global float* gradInput,
    const int batch,
    const int channels,
    const int height,
    const int width)
{
    const int idx = get_global_id(0);
    const int totalOutputs = batch * channels;

    if (idx >= totalOutputs) return;

    const int c = idx % channels;
    const int b = idx / channels;
    const int spatialSize = height * width;

    // Get the gradient value and the index of the max element
    float grad = gradOutput[idx];
    int maxIdx = indices[idx];

    // Convert local spatial index to global input index
    int inputOffset = (b * channels + c) * spatialSize;
    // Use atomic add since multiple threads could write to same position
    // Note: OpenCL 1.x doesn't have atomic float add, so we use a workaround
    // For now, we assume the gradient input is zeroed and this is the only write
    gradInput[inputOffset + maxIdx] = grad;
}

// Adaptive Average Pooling 2D
__kernel void adaptive_avgpool2d(
    __global const float* input,
    __global float* output,
    const int batch,
    const int channels,
    const int inHeight,
    const int inWidth,
    const int outHeight,
    const int outWidth)
{
    const int ow = get_global_id(0);
    const int oh = get_global_id(1);
    const int idx2 = get_global_id(2);
    const int c = idx2 % channels;
    const int b = idx2 / channels;

    if (ow >= outWidth || oh >= outHeight || b >= batch) return;

    // Calculate the input region for this output element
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
__kernel void maxpool3d(
    __global const float* input,
    __global float* output,
    __global int* indices,
    const int batch,
    const int channels,
    const int inDepth,
    const int inHeight,
    const int inWidth,
    const int outDepth,
    const int outHeight,
    const int outWidth,
    const int kernelD,
    const int kernelH,
    const int kernelW,
    const int strideD,
    const int strideH,
    const int strideW,
    const int saveIndices)
{
    // Thread maps to (ow, oh) with global id 2 for (batch * channels * outDepth)
    const int ow = get_global_id(0);
    const int oh = get_global_id(1);
    const int linear_z = get_global_id(2);

    const int od = linear_z % outDepth;
    const int c = (linear_z / outDepth) % channels;
    const int b = linear_z / (outDepth * channels);

    if (ow >= outWidth || oh >= outHeight || od >= outDepth || b >= batch) return;

    uint maxBits = 0xFF800000u;
    int maxIdx = 0, have = 0;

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

                // NCDHW layout
                int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth
                             + ih * inWidth + iw;
                uint val = as_uint(input[inputIdx]);

                if (pool_take(have, val, maxBits)) {
                    maxBits = val;
                    maxIdx = id * inHeight * inWidth + ih * inWidth + iw;
                    have = 1;
                }
            }
        }
    }

    // Output index: NCDHW layout
    int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
               + oh * outWidth + ow;
    output[outIdx] = as_float(maxBits);

    if (saveIndices) {
        indices[outIdx] = maxIdx;
    }
}

// Max Pooling 3D backward pass
__kernel void maxpool3d_backward(
    __global const float* gradOutput,
    __global const int* indices,
    __global float* gradInput,
    const int batch,
    const int channels,
    const int inDepth,
    const int inHeight,
    const int inWidth,
    const int outDepth,
    const int outHeight,
    const int outWidth)
{
    const int ow = get_global_id(0);
    const int oh = get_global_id(1);
    const int linear_z = get_global_id(2);

    const int od = linear_z % outDepth;
    const int c = (linear_z / outDepth) % channels;
    const int b = linear_z / (outDepth * channels);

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

    // Overlapping windows can share a winner, so this must accumulate atomically.
    pooling_atomic_add_float(&gradInput[inputIdx], grad);
}

// Average Pooling 3D
// Input layout: NCDHW (batch, channels, depth, height, width)
__kernel void avgpool3d(
    __global const float* input,
    __global float* output,
    const int batch,
    const int channels,
    const int inDepth,
    const int inHeight,
    const int inWidth,
    const int outDepth,
    const int outHeight,
    const int outWidth,
    const int kernelD,
    const int kernelH,
    const int kernelW,
    const int strideD,
    const int strideH,
    const int strideW,
    const int countIncludePad)
{
    const int ow = get_global_id(0);
    const int oh = get_global_id(1);
    const int linear_z = get_global_id(2);

    const int od = linear_z % outDepth;
    const int c = (linear_z / outDepth) % channels;
    const int b = linear_z / (outDepth * channels);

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

// Average Pooling 3D backward pass
__kernel void avgpool3d_backward(
    __global const float* gradOutput,
    __global float* gradInput,
    const int batch,
    const int channels,
    const int inDepth,
    const int inHeight,
    const int inWidth,
    const int outDepth,
    const int outHeight,
    const int outWidth,
    const int kernelD,
    const int kernelH,
    const int kernelW,
    const int strideD,
    const int strideH,
    const int strideW,
    const int countIncludePad)
{
    const int iw = get_global_id(0);
    const int ih = get_global_id(1);
    const int linear_z = get_global_id(2);

    const int id = linear_z % inDepth;
    const int c = (linear_z / inDepth) % channels;
    const int b = linear_z / (inDepth * channels);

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

// Nearest Neighbor Upsample 3D
__kernel void nearest_upsample3d(
    __global const float* input,
    __global float* output,
    const int batch,
    const int channels,
    const int inDepth,
    const int inHeight,
    const int inWidth,
    const int scaleD,
    const int scaleH,
    const int scaleW)
{
    const int outDepth = inDepth * scaleD;
    const int outHeight = inHeight * scaleH;
    const int outWidth = inWidth * scaleW;

    const int ow = get_global_id(0);
    const int oh = get_global_id(1);
    const int linear_z = get_global_id(2);

    const int od = linear_z % outDepth;
    const int c = (linear_z / outDepth) % channels;
    const int b = linear_z / (outDepth * channels);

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

// Nearest Neighbor Upsample 3D backward pass
__kernel void nearest_upsample3d_backward(
    __global const float* gradOutput,
    __global float* gradInput,
    const int batch,
    const int channels,
    const int inDepth,
    const int inHeight,
    const int inWidth,
    const int scaleD,
    const int scaleH,
    const int scaleW)
{
    const int outDepth = inDepth * scaleD;
    const int outHeight = inHeight * scaleH;
    const int outWidth = inWidth * scaleW;

    const int ow = get_global_id(0);
    const int oh = get_global_id(1);
    const int linear_z = get_global_id(2);

    const int od = linear_z % outDepth;
    const int c = (linear_z / outDepth) % channels;
    const int b = linear_z / (outDepth * channels);

    if (ow >= outWidth || oh >= outHeight || od >= outDepth || b >= batch) return;

    // Map output coord to input coord
    int id = od / scaleD;
    int ih = oh / scaleH;
    int iw = ow / scaleW;

    int outIdx = ((b * channels + c) * outDepth + od) * outHeight * outWidth
               + oh * outWidth + ow;
    int inputIdx = ((b * channels + c) * inDepth + id) * inHeight * inWidth
                 + ih * inWidth + iw;

    // Every one of the scaleD*scaleH*scaleW copies of this cell adds here concurrently.
    pooling_atomic_add_float(&gradInput[inputIdx], gradOutput[outIdx]);
}

// ===========================================================================
// 2D NEAREST NEIGHBOR UPSAMPLING
// ===========================================================================

// Nearest Neighbor Upsample 2D
__kernel void nearest_neighbor_upsample(
    __global const float* input,
    __global float* output,
    const int batchChannels,
    const int height,
    const int width,
    const int scaleFactor,
    const int totalOutputSize)
{
    const int idx = get_global_id(0);
    if (idx >= totalOutputSize) return;

    const int outHeight = height * scaleFactor;
    const int outWidth = width * scaleFactor;
    const int spatialOut = outHeight * outWidth;

    const int bc = idx / spatialOut;
    const int spatial = idx % spatialOut;
    const int oh = spatial / outWidth;
    const int ow = spatial % outWidth;

    const int ih = oh / scaleFactor;
    const int iw = ow / scaleFactor;
    const int inputIdx = bc * height * width + ih * width + iw;

    output[idx] = input[inputIdx];
}

// Nearest Neighbor Upsample 2D backward
// Iterates over INPUT elements to avoid race conditions
// Each work-item accumulates gradients from the scaleFactor x scaleFactor output region
__kernel void nearest_neighbor_upsample_backward(
    __global const float* gradOutput,
    __global float* gradInput,
    const int batchChannels,
    const int height,
    const int width,
    const int scaleFactor,
    const int totalInputSize)
{
    const int idx = get_global_id(0);
    if (idx >= totalInputSize) return;

    const int outHeight = height * scaleFactor;
    const int outWidth = width * scaleFactor;
    const int spatialIn = height * width;
    const int spatialOut = outHeight * outWidth;

    // Decompose input index into batch-channel and spatial components
    const int bc = idx / spatialIn;
    const int spatial = idx % spatialIn;
    const int ih = spatial / width;
    const int iw = spatial % width;

    // Compute the top-left corner in output space
    const int oh_start = ih * scaleFactor;
    const int ow_start = iw * scaleFactor;

    // Accumulate gradients from the scaleFactor x scaleFactor output region
    float grad_sum = 0.0f;
    for (int dy = 0; dy < scaleFactor; dy++) {
        for (int dx = 0; dx < scaleFactor; dx++) {
            const int oh = oh_start + dy;
            const int ow = ow_start + dx;
            const int outIdx = bc * spatialOut + oh * outWidth + ow;
            grad_sum += gradOutput[outIdx];
        }
    }

    gradInput[idx] = grad_sum;
}

// #775: adaptive max pooling 2D. Same adaptive window bounds as adaptive_avgpool2d but takes the max
// (gather over output; strict > keeps the first max on ties, matching CpuEngine -> bit-exact).
__kernel void adaptive_max_pool2d(
    __global const float* input,
    __global float* output,
    const int batch,
    const int channels,
    const int inHeight,
    const int inWidth,
    const int outHeight,
    const int outWidth)
{
    const int ow = get_global_id(0);
    const int oh = get_global_id(1);
    const int idx2 = get_global_id(2);
    const int c = idx2 % channels;
    const int b = idx2 / channels;

    if (ow >= outWidth || oh >= outHeight || b >= batch) return;

    int hStart = (oh * inHeight) / outHeight;
    int hEnd = ((oh + 1) * inHeight + outHeight - 1) / outHeight;
    int wStart = (ow * inWidth) / outWidth;
    int wEnd = ((ow + 1) * inWidth + outWidth - 1) / outWidth;

    uint maxBits = 0xFF800000u;
    int have = 0;
    for (int ih = hStart; ih < hEnd; ih++) {
        for (int iw = wStart; iw < wEnd; iw++) {
            uint v = as_uint(input[((b * channels + c) * inHeight + ih) * inWidth + iw]);
            if (pool_take(have, v, maxBits)) { maxBits = v; have = 1; }
        }
    }

    output[((b * channels + c) * outHeight + oh) * outWidth + ow] = as_float(maxBits);
}
";
        }

        /// <summary>
        /// Gets kernel names for compilation.
        /// </summary>
        public static string[] GetKernelNames()
        {
            return new string[]
            {
                "maxpool2d",
                "maxpool2d_2x2s2",
                "maxpool2d_backward",
                "avgpool2d",
                "avgpool2d_2x2s2",
                "avgpool2d_backward",
                "global_avgpool2d",
                "global_maxpool2d",
                "global_maxpool2d_with_indices",
                "global_avgpool2d_backward",
                "global_maxpool2d_backward",
                "adaptive_avgpool2d",
                "adaptive_max_pool2d",
                "maxpool3d",
                "maxpool3d_backward",
                "avgpool3d",
                "avgpool3d_backward",
                "nearest_upsample3d",
                "nearest_upsample3d_backward",
                "nearest_neighbor_upsample",
                "nearest_neighbor_upsample_backward"
            };
        }
    }
}
