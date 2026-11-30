// Copyright (c) CrowdTrainer LLC. All rights reserved.
namespace AiDotNet.Tensors.Engines.DirectGpu.Metal
{
    public static class MetalRoiKernels
    {
        public static string[] GetKernelNames() => new[]
        {
            "roi_align", "roi_pool", "ps_roi_align", "ps_roi_pool",
        };

        public const string Source = @"
#include <metal_stdlib>
#include <metal_math>
using namespace metal;
// a / b rounded as IEEE division, as the CpuEngine divides: these kernels may compile with approximate division
// (fast-math, or a language that allows ulps of error), and a floor or ceil of a bin edge then crosses an
// integer (3/3 came back 0.99999994 and moved an RoIPool window a row). The quotient moves to whichever
// neighbour leaves the smallest residual a - q * b, which fma computes with one rounding. A quotient of floats
// is never a midpoint, so the nearest is unique. Non-positive or non-finite operands keep the plain quotient.
inline float div_rn(float a, float b) {
    float q = a / b;
    if (!(a > 0.0f) || !(b > 0.0f) || !(q > 0.0f) || q > 1e30f) return q;
    for (int i = 0; i < 4; i++) {
        float r = fabs(fma(-q, b, a));
        float up = as_type<float>(as_type<uint>(q) + 1u);
        float down = as_type<float>(as_type<uint>(q) - 1u);
        if (fabs(fma(-up, b, a)) < r) q = up;
        else if (fabs(fma(-down, b, a)) < r) q = down;
        else break;
    }
    return q;
}

inline float bilinear_sample_msl(device const float* src, int planeBase,
    float y, float x, int H, int W)
{
    if (H <= 0 || W <= 0) return 0.0;
    if (y < -1.0 || y > float(H) || x < -1.0 || x > float(W)) return 0.0;
    if (y <= 0) y = 0;
    if (x <= 0) x = 0;
    int y0 = int(y);
    int x0 = int(x);
    int y1 = y0 + 1 >= H ? H - 1 : y0 + 1;
    int x1 = x0 + 1 >= W ? W - 1 : x0 + 1;
    if (y0 >= H - 1) { y0 = y1 = H - 1; y = float(y0); }
    if (x0 >= W - 1) { x0 = x1 = W - 1; x = float(x0); }
    float ly = y - y0, lx = x - x0;
    float hy = 1.0 - ly, hx = 1.0 - lx;
    return hy * hx * src[planeBase + y0 * W + x0]
         + hy * lx * src[planeBase + y0 * W + x1]
         + ly * hx * src[planeBase + y1 * W + x0]
         + ly * lx * src[planeBase + y1 * W + x1];
}

kernel void roi_align(
    device const float* input [[buffer(0)]],
    device const float* boxes [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& N [[buffer(3)]], constant int& C [[buffer(4)]],
    constant int& H [[buffer(5)]], constant int& W [[buffer(6)]],
    constant int& K [[buffer(7)]], constant int& outH [[buffer(8)]],
    constant int& outW [[buffer(9)]],
    constant float& spatialScale [[buffer(10)]],
    constant int& samplingRatio [[buffer(11)]], constant int& aligned [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
    int total = K * C * outH * outW;
    if ((int)gid >= total) return;
    int pw = (int)gid % outW; int t1 = (int)gid / outW;
    int ph = t1 % outH; int t2 = t1 / outH;
    int c = t2 % C; int k = t2 / C;
    int n = (int)boxes[k * 5];
    if (n < 0 || n >= N) { output[gid] = 0.0; return; }
    float offset = aligned ? 0.5 : 0.0;
    float x1 = boxes[k * 5 + 1] * spatialScale - offset;
    float y1 = boxes[k * 5 + 2] * spatialScale - offset;
    float x2 = boxes[k * 5 + 3] * spatialScale - offset;
    float y2 = boxes[k * 5 + 4] * spatialScale - offset;
    float roiW = aligned ? (x2 - x1) : max(x2 - x1, 1.0f);
    float roiH = aligned ? (y2 - y1) : max(y2 - y1, 1.0f);
    float binH = div_rn(roiH, float(outH));
    float binW = div_rn(roiW, float(outW));
    int ry = samplingRatio > 0 ? samplingRatio : int(ceil(div_rn(roiH, float(outH))));
    int rx = samplingRatio > 0 ? samplingRatio : int(ceil(div_rn(roiW, float(outW))));
    // torchvision: an aligned RoI of zero or negative size has an empty sampling grid and averages to 0.
    int planeBase = (n * C + c) * H * W;
    float acc = 0;
    for (int iy = 0; iy < ry; iy++) {
        float sy = y1 + ph * binH + (iy + 0.5f) * binH / ry;
        for (int ix = 0; ix < rx; ix++) {
            float sx = x1 + pw * binW + (ix + 0.5f) * binW / rx;
            acc += bilinear_sample_msl(input, planeBase, sy, sx, H, W);
        }
    }
    output[gid] = acc / max(ry * rx, 1);
}

kernel void roi_pool(
    device const float* input [[buffer(0)]],
    device const float* boxes [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& N [[buffer(3)]], constant int& C [[buffer(4)]],
    constant int& H [[buffer(5)]], constant int& W [[buffer(6)]],
    constant int& K [[buffer(7)]], constant int& outH [[buffer(8)]],
    constant int& outW [[buffer(9)]],
    constant float& spatialScale [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    int total = K * C * outH * outW;
    if ((int)gid >= total) return;
    int pw = (int)gid % outW; int t1 = (int)gid / outW;
    int ph = t1 % outH; int t2 = t1 / outH;
    int c = t2 % C; int k = t2 / C;
    int n = (int)boxes[k * 5];
    if (n < 0 || n >= N) { output[gid] = 0.0; return; }
    int x1 = int(round(boxes[k * 5 + 1] * spatialScale));
    int y1 = int(round(boxes[k * 5 + 2] * spatialScale));
    int x2 = int(round(boxes[k * 5 + 3] * spatialScale));
    int y2 = int(round(boxes[k * 5 + 4] * spatialScale));
    int roiW = x2 - x1 + 1; if (roiW < 1) roiW = 1;
    int roiH = y2 - y1 + 1; if (roiH < 1) roiH = 1;
    float binH = div_rn(float(roiH), float(outH));
    float binW = div_rn(float(roiW), float(outW));
    int hstart = int(floor(ph * binH)) + y1;
    int hend = int(ceil((ph + 1) * binH)) + y1;
    int wstart = int(floor(pw * binW)) + x1;
    int wend = int(ceil((pw + 1) * binW)) + x1;
    if (hstart < 0) hstart = 0; if (hstart > H) hstart = H;
    if (hend < 0) hend = 0; if (hend > H) hend = H;
    if (wstart < 0) wstart = 0; if (wstart > W) wstart = W;
    if (wend < 0) wend = 0; if (wend > W) wend = W;
    int planeBase = (n * C + c) * H * W;
    if (hend <= hstart || wend <= wstart) { output[gid] = 0.0; return; }
    float best = -3.402823466e+38;  // full -FLT_MAX so a region of very negative values still reports its true max
    for (int yy = hstart; yy < hend; yy++)
        for (int xx = wstart; xx < wend; xx++) {
            float v = input[planeBase + yy * W + xx];
            if (v > best) best = v;
        }
    output[gid] = best;
}

kernel void ps_roi_align(
    device const float* input [[buffer(0)]],
    device const float* boxes [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& N [[buffer(3)]], constant int& C [[buffer(4)]],
    constant int& H [[buffer(5)]], constant int& W [[buffer(6)]],
    constant int& K [[buffer(7)]], constant int& outH [[buffer(8)]],
    constant int& outW [[buffer(9)]], constant int& outputChannels [[buffer(10)]],
    constant float& spatialScale [[buffer(11)]], constant int& samplingRatio [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
    int total = K * outputChannels * outH * outW;
    if ((int)gid >= total) return;
    int pw = (int)gid % outW; int t1 = (int)gid / outW;
    int ph = t1 % outH; int t2 = t1 / outH;
    int co = t2 % outputChannels; int k = t2 / outputChannels;

    int n = int(boxes[k * 5]);
    if (n < 0 || n >= N) { output[gid] = 0.0; return; }
    float x1 = boxes[k * 5 + 1] * spatialScale;
    float y1 = boxes[k * 5 + 2] * spatialScale;
    float x2 = boxes[k * 5 + 3] * spatialScale;
    float y2 = boxes[k * 5 + 4] * spatialScale;
    float roiW = max(x2 - x1, 0.1f);
    float roiH = max(y2 - y1, 0.1f);
    float binH = div_rn(roiH, float(outH));
    float binW = div_rn(roiW, float(outW));
    int ry = samplingRatio > 0 ? samplingRatio : int(ceil(div_rn(roiH, float(outH))));
    int rx = samplingRatio > 0 ? samplingRatio : int(ceil(div_rn(roiW, float(outW))));
    if (ry < 1) ry = 1;
    if (rx < 1) rx = 1;

    int c = (co * outH + ph) * outW + pw;
    if (c >= C) { output[gid] = 0.0; return; }
    int planeBase = (n * C + c) * H * W;
    float acc = 0;
    for (int iy = 0; iy < ry; iy++) {
        float sy = y1 + ph * binH + (iy + 0.5f) * binH / ry;
        for (int ix = 0; ix < rx; ix++) {
            float sx = x1 + pw * binW + (ix + 0.5f) * binW / rx;
            acc += bilinear_sample_msl(input, planeBase, sy, sx, H, W);
        }
    }
    output[gid] = acc / (ry * rx);
}

kernel void ps_roi_pool(
    device const float* input [[buffer(0)]],
    device const float* boxes [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& N [[buffer(3)]], constant int& C [[buffer(4)]],
    constant int& H [[buffer(5)]], constant int& W [[buffer(6)]],
    constant int& K [[buffer(7)]], constant int& outH [[buffer(8)]],
    constant int& outW [[buffer(9)]], constant int& outputChannels [[buffer(10)]],
    constant float& spatialScale [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    int total = K * outputChannels * outH * outW;
    if ((int)gid >= total) return;
    int pw = (int)gid % outW; int t1 = (int)gid / outW;
    int ph = t1 % outH; int t2 = t1 / outH;
    int co = t2 % outputChannels; int k = t2 / outputChannels;

    int n = int(boxes[k * 5]);
    if (n < 0 || n >= N) { output[gid] = 0.0; return; }
    float x1 = boxes[k * 5 + 1] * spatialScale;
    float y1 = boxes[k * 5 + 2] * spatialScale;
    float x2 = boxes[k * 5 + 3] * spatialScale;
    float y2 = boxes[k * 5 + 4] * spatialScale;
    float binH = div_rn(max(y2 - y1, 0.1f), float(outH));
    float binW = div_rn(max(x2 - x1, 0.1f), float(outW));

    int c = (co * outH + ph) * outW + pw;
    if (c >= C) { output[gid] = 0.0; return; }
    int planeBase = (n * C + c) * H * W;
    int hs = (int)max(0.0f, floor(y1 + ph * binH));
    int he = (int)min(float(H), ceil(y1 + (ph + 1) * binH));
    int ws = (int)max(0.0f, floor(x1 + pw * binW));
    int we = (int)min(float(W), ceil(x1 + (pw + 1) * binW));
    float acc = 0; int cnt = 0;
    for (int yy = hs; yy < he; yy++)
        for (int xx = ws; xx < we; xx++) { acc += input[planeBase + yy * W + xx]; cnt++; }
    output[gid] = cnt > 0 ? acc / cnt : 0.0;
}
";
    }
}
