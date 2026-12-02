// Copyright (c) CrowdTrainer LLC. All rights reserved.

using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

// The masked row logsumexp kernels (see ITailLogSumExpBackend): one 256-thread workgroup per row.
public sealed unsafe partial class VulkanBackend : ITailLogSumExpBackend
{
    private static string? s_glslTailLogSumExpFwd;
    private static string? s_glslTailLogSumExpBwd;

    // The row's ids, sorted into shared memory by rank (they are distinct), and a binary-search membership test.
    private static string GlslTailLogSumExpCommon => GeneratedKernelUtf8.Decode(@"
shared int s_ids[256];
bool tail_lse_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
bool tail_lse_in_set(uint k, int j)
{
    uint lo = 0u;
    uint hi = k;
    while (lo < hi)
    {
        uint mid = (lo + hi) >> 1u;
        if (s_ids[mid] < j) lo = mid + 1u; else hi = mid;
    }
    return lo < k && s_ids[lo] == j;
}
void tail_lse_sort_ids(uint row, uint k, uint tid)
{
    for (uint j = tid; j < k; j += 256u)
    {
        int id = idx_buf[row * k + j];
        uint rank = 0u;
        for (uint m = 0u; m < k; m++) { int o = idx_buf[row * k + m]; rank += (o < id || (o == id && m < j)) ? 1u : 0u; }
        s_ids[rank] = id;
    }
    memoryBarrierShared();
    barrier();
}
"u8);

    internal static string GlslTailLogSumExpFwd => s_glslTailLogSumExpFwd ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float x_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { int idx_buf[]; };
layout(std430, set = 0, binding = 2) buffer B2 { float tail_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint k;
    uint pad;
} p;
shared float s_red[256];
"u8) + GlslTailLogSumExpCommon + GeneratedKernelUtf8.Decode(@"
float tail_lse_max(float a, float b)
{
    if (tail_lse_isnan(a)) return a;
    if (tail_lse_isnan(b)) return b;
    return (b > a) ? b : a;
}
void main()
{
    uint tid = gl_LocalInvocationID.x;
    float negInf = uintBitsToFloat(0xff800000u);
    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        tail_lse_sort_ids(row, p.k, tid);
        uint base = row * p.cols;
        float m = negInf;
        for (uint j = tid; j < p.cols; j += 256u)
        {
            if (tail_lse_in_set(p.k, int(j))) continue;
            m = tail_lse_max(m, x_buf[base + j]);
        }
        s_red[tid] = m;
        memoryBarrierShared();
        barrier();
        for (uint s = 128u; s > 0u; s >>= 1u)
        {
            if (tid < s) s_red[tid] = tail_lse_max(s_red[tid], s_red[tid + s]);
            memoryBarrierShared();
            barrier();
        }
        float mx = s_red[0];
        memoryBarrierShared();
        barrier();
        bool finite = (floatBitsToUint(mx) & 0x7f800000u) != 0x7f800000u;
        float acc = 0.0;
        if (finite)
        {
            for (uint j = tid; j < p.cols; j += 256u)
            {
                if (tail_lse_in_set(p.k, int(j))) continue;
                acc += exp(x_buf[base + j] - mx);
            }
        }
        s_red[tid] = acc;
        memoryBarrierShared();
        barrier();
        for (uint s = 128u; s > 0u; s >>= 1u)
        {
            if (tid < s) s_red[tid] += s_red[tid + s];
            memoryBarrierShared();
            barrier();
        }
        if (tid == 0u) tail_buf[row] = finite ? mx + log(s_red[0]) : mx;
        memoryBarrierShared();
        barrier();
    }
}
"u8);

    internal static string GlslTailLogSumExpBwd => s_glslTailLogSumExpBwd ??= GeneratedKernelUtf8.Decode(@"#version 450
layout(local_size_x = 256) in;
layout(std430, set = 0, binding = 0) readonly buffer B0 { float x_buf[]; };
layout(std430, set = 0, binding = 1) readonly buffer B1 { int idx_buf[]; };
layout(std430, set = 0, binding = 2) readonly buffer B2 { float tail_buf[]; };
layout(std430, set = 0, binding = 3) readonly buffer B3 { float grad_tail_buf[]; };
layout(std430, set = 0, binding = 4) buffer B4 { float grad_x_buf[]; };
layout(push_constant) uniform Params
{
    uint rows;
    uint cols;
    uint k;
    uint pad;
} p;
"u8) + GlslTailLogSumExpCommon + GeneratedKernelUtf8.Decode(@"
void main()
{
    uint tid = gl_LocalInvocationID.x;
    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        tail_lse_sort_ids(row, p.k, tid);
        uint base = row * p.cols;
        float t = tail_buf[row];
        float g = grad_tail_buf[row];
        bool none = floatBitsToUint(t) == 0xff800000u;
        for (uint j = tid; j < p.cols; j += 256u)
        {
            grad_x_buf[base + j] = (none || tail_lse_in_set(p.k, int(j))) ? 0.0 : g * exp(x_buf[base + j] - t);
        }
        memoryBarrierShared();
        barrier();
    }
}
"u8);

    bool ITailLogSumExpBackend.TryTailLogSumExpForward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;
        int workgroups = ComputeVulkanKdWorkgroups(rows);
        if (!CanLaunchGeneratedFused(3, 4u * sizeof(uint), workgroups))
            return false;
        long total = (long)rows * cols;
        if (ExceedsVulkanKdStorageLimits(total, (long)rows * k))
            return false;

        GpuBufferCapacity.Require(x, total, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));

        GlslNaryOp(
            GlslTailLogSumExpFwd,
            new[] { x, topIndices, tail },
            workgroups * GeneratedFusedWorkgroupSize,
            new[] { (uint)rows, (uint)cols, (uint)k, 0u },
            GeneratedFusedWorkgroupSize);
        return true;
    }

    bool ITailLogSumExpBackend.TryTailLogSumExpBackward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, IGpuBuffer gradTail, IGpuBuffer gradX, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;
        int workgroups = ComputeVulkanKdWorkgroups(rows);
        if (!CanLaunchGeneratedFused(5, 4u * sizeof(uint), workgroups))
            return false;
        long total = (long)rows * cols;
        if (ExceedsVulkanKdStorageLimits(total, (long)rows * k))
            return false;

        GpuBufferCapacity.Require(x, total, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));
        GpuBufferCapacity.Require(gradTail, rows, nameof(gradTail));
        GpuBufferCapacity.Require(gradX, total, nameof(gradX));

        GlslNaryOp(
            GlslTailLogSumExpBwd,
            new[] { x, topIndices, tail, gradTail, gradX },
            workgroups * GeneratedFusedWorkgroupSize,
            new[] { (uint)rows, (uint)cols, (uint)k, 0u },
            GeneratedFusedWorkgroupSize);
        return true;
    }
}
