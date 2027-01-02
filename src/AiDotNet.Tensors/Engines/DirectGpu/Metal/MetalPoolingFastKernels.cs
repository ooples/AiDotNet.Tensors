// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Optimized Metal pooling & upsampling kernels (256-thread shared-memory GlobalAvgPool2D,
// 2x2 stride-2 unpadded MaxPool2D/AvgPool2D fast paths, and FMA/mix BilinearUpsample2D).

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

internal static class MetalPoolingFastKernels
{
    public const string LibraryName = "PoolingFast";

    public static readonly string Source = @"
#include <metal_stdlib>
using namespace metal;
" + ExactFloatKernels.Msl + @"

// Specialized 2x2 stride-2 unpadded AvgPool2D fast path (unrolled, zero inner loops/bounds checks)
kernel void avgpool2d_2x2s2(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]],
    constant uint& planes [[buffer(2)]], constant uint& inHeight [[buffer(3)]],
    constant uint& inWidth [[buffer(4)]], constant uint& outHeight [[buffer(5)]],
    constant uint& outWidth [[buffer(6)]], uint gid [[thread_position_in_grid]])
{
    uint total = planes * outHeight * outWidth;
    if (gid >= total) return;
    uint ow = gid % outWidth;
    uint t = gid / outWidth;
    uint oh = t % outHeight;
    uint plane = t / outHeight;
    uint row0 = (plane * inHeight + (oh << 1)) * inWidth + (ow << 1);
    uint row1 = row0 + inWidth;
    outp[gid] = (inp[row0] + inp[row0 + 1] + inp[row1] + inp[row1 + 1]) * 0.25f;
}

// Specialized 2x2 stride-2 unpadded MaxPool2D fast path (unrolled, exact-float bit comparisons)
kernel void maxpool2d_2x2s2(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]], device int* indices [[buffer(2)]],
    constant uint& planes [[buffer(3)]], constant uint& inHeight [[buffer(4)]],
    constant uint& inWidth [[buffer(5)]], constant uint& outHeight [[buffer(6)]],
    constant uint& outWidth [[buffer(7)]], uint gid [[thread_position_in_grid]])
{
    uint total = planes * outHeight * outWidth;
    if (gid >= total) return;
    uint ow = gid % outWidth;
    uint t = gid / outWidth;
    uint oh = t % outHeight;
    uint plane = t / outHeight;
    uint ih = oh << 1;
    uint iw = ow << 1;
    uint row0 = (plane * inHeight + ih) * inWidth + iw;
    uint row1 = row0 + inWidth;
    int top = int(ih * inWidth + iw);
    int bot = top + int(inWidth);
    uint m = as_type<uint>(inp[row0]);
    int mi = top;
    uint v1 = as_type<uint>(inp[row0 + 1]);
    if (xf_gt(v1, m)) { m = v1; mi = top + 1; }
    uint v2 = as_type<uint>(inp[row1]);
    if (xf_gt(v2, m)) { m = v2; mi = bot; }
    uint v3 = as_type<uint>(inp[row1 + 1]);
    if (xf_gt(v3, m)) { m = v3; mi = bot + 1; }
    outp[gid] = as_type<float>(m);
    indices[gid] = mi;
}

// Global Average Pooling 2D — 256-thread workgroup shared-memory parallel reduction (one threadgroup per (b, c) plane)
kernel void global_avgpool2d_wg(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& channels [[buffer(3)]],
    constant uint& height [[buffer(4)]], constant uint& width [[buffer(5)]],
    uint plane [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    uint total = batch * channels;
    if (plane >= total) return;
    uint sp = height * width;
    device const float* src = inp + plane * sp;
    float sum = 0.0f;
    for (uint i = lid; i < sp; i += lsize) sum += src[i];
    sdata[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = lsize >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) sdata[lid] += sdata[lid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) outp[plane] = sp > 0u ? (sdata[0] / float(sp)) : 0.0f;
}
";
}
