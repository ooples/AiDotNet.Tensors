// Copyright (c) CrowdTrainer LLC. All rights reserved.

using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

// The masked row logsumexp kernels (see TailLogSumExpKernels for the structure): one 256-thread workgroup per row, the
// row walked in 8192-column tiles with a shared bit mask of the tile's ids, any K.
public sealed unsafe partial class VulkanBackend : ITailLogSumExpBackend
{
    private static string? s_glslTailLogSumExpFwd;
    private static string? s_glslTailLogSumExpBwd;

    // Clears the 256-word mask, then marks the ids of `row` that fall in columns c0 to c0 + 8191.
    private static string GlslTailLogSumExpCommon => GeneratedKernelUtf8.Decode(@"
shared uint s_mask[256];
void tail_lse_mark(uint row, uint k, uint c0, uint tid)
{
    s_mask[tid] = 0u;
    memoryBarrierShared();
    barrier();
    for (uint j = tid; j < k; j += 256u)
    {
        int off = idx_buf[row * k + j] - int(c0);
        if (off >= 0 && off < 8192) atomicOr(s_mask[uint(off) >> 5u], 1u << (uint(off) & 31u));
    }
    memoryBarrierShared();
    barrier();
}
bool tail_lse_marked(uint off)
{
    return ((s_mask[off >> 5u] >> (off & 31u)) & 1u) != 0u;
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
bool tail_lse_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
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
    float posInf = uintBitsToFloat(0x7f800000u);
    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        uint base = row * p.cols;
        float m = negInf;
        float s = 0.0;
        bool sawNan = false;
        for (uint c0 = 0u; c0 < p.cols; c0 += 8192u)
        {
            tail_lse_mark(row, p.k, c0, tid);
            uint width = min(p.cols - c0, 8192u);
            for (uint off = tid; off < width; off += 256u)
            {
                if (tail_lse_marked(off)) continue;
                float v = x_buf[base + c0 + off];
                if (tail_lse_isnan(v)) { sawNan = true; continue; }
                if (v == negInf) continue;
                if (v > m) { s = s * exp(m - v) + 1.0; m = v; }
                else if (m != posInf) s += exp(v - m);
            }
            memoryBarrierShared();
            barrier();
        }
        if (sawNan) m = uintBitsToFloat(0x7fc00000u);
        s_red[tid] = m;
        memoryBarrierShared();
        barrier();
        for (uint st = 128u; st > 0u; st >>= 1u)
        {
            if (tid < st) s_red[tid] = tail_lse_max(s_red[tid], s_red[tid + st]);
            memoryBarrierShared();
            barrier();
        }
        float mx = s_red[0];
        memoryBarrierShared();
        barrier();
        bool finite = (floatBitsToUint(mx) & 0x7f800000u) != 0x7f800000u;
        s_red[tid] = (finite && m != negInf) ? s * exp(m - mx) : 0.0;
        memoryBarrierShared();
        barrier();
        for (uint st = 128u; st > 0u; st >>= 1u)
        {
            if (tid < st) s_red[tid] += s_red[tid + st];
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
shared float s_red[256];
"u8) + GlslTailLogSumExpCommon + GeneratedKernelUtf8.Decode(@"
bool tail_lse_isnan(float v)
{
    uint bits = floatBitsToUint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}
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
    float posInf = uintBitsToFloat(0x7f800000u);
    for (uint row = gl_WorkGroupID.x; row < p.rows; row += gl_NumWorkGroups.x)
    {
        uint base = row * p.cols;
        // The forward's max and shifted sum again: where |max| dwarfs log(sum), max + log(sum) rounds to max and
        // exp(x - tail) would give every unselected class the whole mass.
        float m = negInf;
        float s = 0.0;
        bool sawNan = false;
        for (uint c0 = 0u; c0 < p.cols; c0 += 8192u)
        {
            tail_lse_mark(row, p.k, c0, tid);
            uint width = min(p.cols - c0, 8192u);
            for (uint off = tid; off < width; off += 256u)
            {
                if (tail_lse_marked(off)) continue;
                float v = x_buf[base + c0 + off];
                if (tail_lse_isnan(v)) { sawNan = true; continue; }
                if (v == negInf) continue;
                if (v > m) { s = s * exp(m - v) + 1.0; m = v; }
                else if (m != posInf) s += exp(v - m);
            }
            memoryBarrierShared();
            barrier();
        }
        if (sawNan) m = uintBitsToFloat(0x7fc00000u);
        s_red[tid] = m;
        memoryBarrierShared();
        barrier();
        for (uint st = 128u; st > 0u; st >>= 1u)
        {
            if (tid < st) s_red[tid] = tail_lse_max(s_red[tid], s_red[tid + st]);
            memoryBarrierShared();
            barrier();
        }
        float mx = s_red[0];
        memoryBarrierShared();
        barrier();
        bool finite = (floatBitsToUint(mx) & 0x7f800000u) != 0x7f800000u;
        s_red[tid] = (finite && m != negInf) ? s * exp(m - mx) : 0.0;
        memoryBarrierShared();
        barrier();
        for (uint st = 128u; st > 0u; st >>= 1u)
        {
            if (tid < st) s_red[tid] += s_red[tid + st];
            memoryBarrierShared();
            barrier();
        }
        float tail_sum = s_red[0];
        memoryBarrierShared();
        barrier();
        float t = tail_buf[row];
        float g = grad_tail_buf[row];
        bool none = floatBitsToUint(t) == 0xff800000u;
        for (uint c0 = 0u; c0 < p.cols; c0 += 8192u)
        {
            tail_lse_mark(row, p.k, c0, tid);
            uint width = min(p.cols - c0, 8192u);
            for (uint off = tid; off < width; off += 256u)
            {
                grad_x_buf[base + c0 + off] = (none || tail_lse_marked(off)) ? 0.0 : (finite ? g * (exp(x_buf[base + c0 + off] - mx) / tail_sum) : g * exp(x_buf[base + c0 + off] - t));
            }
            memoryBarrierShared();
            barrier();
        }
    }
}
"u8);

    bool ITailLogSumExpBackend.TryTailLogSumExpForward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols)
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
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols)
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
