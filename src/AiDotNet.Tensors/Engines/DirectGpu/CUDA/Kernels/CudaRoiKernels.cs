// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CUDA kernels for the RoI family (torchvision roi_align / roi_pool) —
// tail of Issue #217. One thread per output element.
namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels
{
    public static class CudaRoiKernels
    {
        public static string[] GetKernelNames() => new[]
        {
            "roi_align",
            "roi_pool",
            "ps_roi_align",
            "ps_roi_pool",
        };

        public static string GetSource() => @"
#include <math.h>
#include <float.h>
// a / b rounded as IEEE division, as the CpuEngine divides: these kernels may compile with approximate division
// (fast-math, or a language that allows ulps of error), and a floor or ceil of a bin edge then crosses an
// integer (3/3 came back 0.99999994 and moved an RoIPool window a row). The quotient moves to whichever
// neighbour leaves the smallest residual a - q * b, which fma computes with one rounding. A quotient of floats
// is never a midpoint, so the nearest is unique. Non-positive or non-finite operands keep the plain quotient.
__device__ __forceinline__ float div_rn(float a, float b) {
    float q = a / b;
    if (!(a > 0.0f) || !(b > 0.0f) || !(q > 0.0f) || q > 1e30f) return q;
    for (int i = 0; i < 4; i++) {
        float r = fabsf(fmaf(-q, b, a));
        float up = __uint_as_float(__float_as_uint(q) + 1u);
        float down = __uint_as_float(__float_as_uint(q) - 1u);
        if (fabsf(fmaf(-up, b, a)) < r) q = up;
        else if (fabsf(fmaf(-down, b, a)) < r) q = down;
        else break;
    }
    return q;
}

__device__ __forceinline__ float bilinear_sample(
    const float* __restrict__ src, int planeBase,
    float y, float x, int H, int W)
{
    if (H <= 0 || W <= 0) return 0.0f;
    if (y < -1.0f || y > (float)H || x < -1.0f || x > (float)W) return 0.0f;
    if (y <= 0) y = 0;
    if (x <= 0) x = 0;
    int y0 = (int)y;
    int x0 = (int)x;
    int y1 = y0 + 1 >= H ? H - 1 : y0 + 1;
    int x1 = x0 + 1 >= W ? W - 1 : x0 + 1;
    if (y0 >= H - 1) { y0 = y1 = H - 1; y = (float)y0; }
    if (x0 >= W - 1) { x0 = x1 = W - 1; x = (float)x0; }
    float ly = y - y0, lx = x - x0;
    float hy = 1.0f - ly, hx = 1.0f - lx;
    float v00 = src[planeBase + y0 * W + x0];
    float v01 = src[planeBase + y0 * W + x1];
    float v10 = src[planeBase + y1 * W + x0];
    float v11 = src[planeBase + y1 * W + x1];
    return hy * hx * v00 + hy * lx * v01 + ly * hx * v10 + ly * lx * v11;
}

extern ""C"" __global__ __launch_bounds__(256) void roi_align(
    const float* __restrict__ input, const float* __restrict__ boxes,
    float* __restrict__ output,
    int N, int C, int H, int W, int K,
    int outH, int outW,
    float spatialScale, int samplingRatio, int aligned)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = K * C * outH * outW;
    if (gid >= total) return;
    int pw = gid % outW; int t1 = gid / outW;
    int ph = t1 % outH; int t2 = t1 / outH;
    int c = t2 % C; int k = t2 / C;

    int n = (int)boxes[k * 5];
    if (n < 0 || n >= N) { output[gid] = 0.0f; return; }
    float offset = aligned ? 0.5f : 0.0f;
    float x1 = boxes[k * 5 + 1] * spatialScale - offset;
    float y1 = boxes[k * 5 + 2] * spatialScale - offset;
    float x2 = boxes[k * 5 + 3] * spatialScale - offset;
    float y2 = boxes[k * 5 + 4] * spatialScale - offset;
    float roiW = aligned ? (x2 - x1) : fmaxf(x2 - x1, 1.0f);
    float roiH = aligned ? (y2 - y1) : fmaxf(y2 - y1, 1.0f);
    float binH = div_rn(roiH, (float)outH);
    float binW = div_rn(roiW, (float)outW);

    int ry = samplingRatio > 0 ? samplingRatio : (int)ceilf(div_rn(roiH, (float)outH));
    int rx = samplingRatio > 0 ? samplingRatio : (int)ceilf(div_rn(roiW, (float)outW));
    // torchvision: an aligned RoI of zero or negative size has an empty sampling grid and averages to 0.

    int planeBase = (n * C + c) * H * W;
    float acc = 0;
    for (int iy = 0; iy < ry; iy++) {
        float sy = y1 + ph * binH + (iy + 0.5f) * binH / ry;
        for (int ix = 0; ix < rx; ix++) {
            float sx = x1 + pw * binW + (ix + 0.5f) * binW / rx;
            acc += bilinear_sample(input, planeBase, sy, sx, H, W);
        }
    }
    output[gid] = acc / max(ry * rx, 1);
}

extern ""C"" __global__ __launch_bounds__(256) void roi_pool(
    const float* __restrict__ input, const float* __restrict__ boxes,
    float* __restrict__ output,
    int N, int C, int H, int W, int K,
    int outH, int outW, float spatialScale)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = K * C * outH * outW;
    if (gid >= total) return;
    int pw = gid % outW; int t1 = gid / outW;
    int ph = t1 % outH; int t2 = t1 / outH;
    int c = t2 % C; int k = t2 / C;

    int n = (int)boxes[k * 5];
    if (n < 0 || n >= N) { output[gid] = 0.0f; return; }
    int x1 = (int)roundf(boxes[k * 5 + 1] * spatialScale);
    int y1 = (int)roundf(boxes[k * 5 + 2] * spatialScale);
    int x2 = (int)roundf(boxes[k * 5 + 3] * spatialScale);
    int y2 = (int)roundf(boxes[k * 5 + 4] * spatialScale);
    int roiW = x2 - x1 + 1; if (roiW < 1) roiW = 1;
    int roiH = y2 - y1 + 1; if (roiH < 1) roiH = 1;
    float binH = div_rn((float)roiH, (float)outH);
    float binW = div_rn((float)roiW, (float)outW);

    int hstart = (int)floorf(ph * binH) + y1;
    int hend = (int)ceilf((ph + 1) * binH) + y1;
    int wstart = (int)floorf(pw * binW) + x1;
    int wend = (int)ceilf((pw + 1) * binW) + x1;
    if (hstart < 0) hstart = 0; if (hstart > H) hstart = H;
    if (hend < 0) hend = 0; if (hend > H) hend = H;
    if (wstart < 0) wstart = 0; if (wstart > W) wstart = W;
    if (wend < 0) wend = 0; if (wend > W) wend = W;

    int planeBase = (n * C + c) * H * W;
    bool empty = hend <= hstart || wend <= wstart;
    if (empty) { output[gid] = 0.0f; return; }
    float best = -FLT_MAX;
    for (int yy = hstart; yy < hend; yy++)
        for (int xx = wstart; xx < wend; xx++) {
            float v = input[planeBase + yy * W + xx];
            if (v > best) best = v;
        }
    output[gid] = best;
}

// ----------------------------------------------------------------------------
// Position-sensitive RoIAlign / RoIPool (R-FCN). Input channel layout:
//   C = outputChannels * outH * outW. Per output (k, co, ph, pw), pull
//   from channel c = (co * outH + ph) * outW + pw.
// ----------------------------------------------------------------------------

extern ""C"" __global__ __launch_bounds__(256) void ps_roi_align(
    const float* __restrict__ input, const float* __restrict__ boxes,
    float* __restrict__ output,
    int N, int C, int H, int W, int K,
    int outH, int outW, int outputChannels,
    float spatialScale, int samplingRatio)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = K * outputChannels * outH * outW;
    if (gid >= total) return;
    int pw = gid % outW; int t1 = gid / outW;
    int ph = t1 % outH; int t2 = t1 / outH;
    int co = t2 % outputChannels; int k = t2 / outputChannels;

    int n = (int)boxes[k * 5];
    if (n < 0 || n >= N) { output[gid] = 0.0f; return; }
    float x1 = boxes[k * 5 + 1] * spatialScale;
    float y1 = boxes[k * 5 + 2] * spatialScale;
    float x2 = boxes[k * 5 + 3] * spatialScale;
    float y2 = boxes[k * 5 + 4] * spatialScale;
    float roiW = fmaxf(x2 - x1, 0.1f);
    float roiH = fmaxf(y2 - y1, 0.1f);
    float binH = div_rn(roiH, (float)outH);
    float binW = div_rn(roiW, (float)outW);
    int ry = samplingRatio > 0 ? samplingRatio : (int)ceilf(div_rn(roiH, (float)outH));
    int rx = samplingRatio > 0 ? samplingRatio : (int)ceilf(div_rn(roiW, (float)outW));
    if (ry < 1) ry = 1;
    if (rx < 1) rx = 1;

    int c = (co * outH + ph) * outW + pw;
    // Guard against malformed PS-RoI: if C doesn't match outputChannels·outH·outW, bail out cleanly.
    if (c >= C) { output[gid] = 0.0f; return; }
    int planeBase = (n * C + c) * H * W;
    float acc = 0;
    for (int iy = 0; iy < ry; iy++) {
        float sy = y1 + ph * binH + (iy + 0.5f) * binH / ry;
        for (int ix = 0; ix < rx; ix++) {
            float sx = x1 + pw * binW + (ix + 0.5f) * binW / rx;
            acc += bilinear_sample(input, planeBase, sy, sx, H, W);
        }
    }
    output[gid] = acc / (ry * rx);
}

extern ""C"" __global__ __launch_bounds__(256) void ps_roi_pool(
    const float* __restrict__ input, const float* __restrict__ boxes,
    float* __restrict__ output,
    int N, int C, int H, int W, int K,
    int outH, int outW, int outputChannels, float spatialScale)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = K * outputChannels * outH * outW;
    if (gid >= total) return;
    int pw = gid % outW; int t1 = gid / outW;
    int ph = t1 % outH; int t2 = t1 / outH;
    int co = t2 % outputChannels; int k = t2 / outputChannels;

    int n = (int)boxes[k * 5];
    if (n < 0 || n >= N) { output[gid] = 0.0f; return; }
    float x1 = boxes[k * 5 + 1] * spatialScale;
    float y1 = boxes[k * 5 + 2] * spatialScale;
    float x2 = boxes[k * 5 + 3] * spatialScale;
    float y2 = boxes[k * 5 + 4] * spatialScale;
    float binH = div_rn(fmaxf(y2 - y1, 0.1f), (float)outH);
    float binW = div_rn(fmaxf(x2 - x1, 0.1f), (float)outW);

    int c = (co * outH + ph) * outW + pw;
    // Guard against malformed PS-RoI: if C doesn't match outputChannels·outH·outW, bail out cleanly.
    if (c >= C) { output[gid] = 0.0f; return; }
    int planeBase = (n * C + c) * H * W;
    int hs = (int)fmaxf(0.0f, floorf(y1 + ph * binH));
    int he = (int)fminf((float)H, ceilf(y1 + (ph + 1) * binH));
    int ws = (int)fmaxf(0.0f, floorf(x1 + pw * binW));
    int we = (int)fminf((float)W, ceilf(x1 + (pw + 1) * binW));
    float acc = 0; int cnt = 0;
    for (int yy = hs; yy < he; yy++)
        for (int xx = ws; xx < we; xx++) {
            acc += input[planeBase + yy * W + xx];
            cnt++;
        }
    output[gid] = cnt > 0 ? acc / cnt : 0.0f;
}
";
    }
}
