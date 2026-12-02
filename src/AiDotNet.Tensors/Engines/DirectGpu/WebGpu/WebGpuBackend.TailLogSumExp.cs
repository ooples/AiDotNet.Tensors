// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

// The masked row logsumexp kernels (see ITailLogSumExpBackend): one 256-thread workgroup per row.
public sealed partial class WebGpuBackend : ITailLogSumExpBackend
{
    private static string? s_wgslTailLogSumExpFwd;
    private static string? s_wgslTailLogSumExpBwd;

    // The row's ids, sorted into workgroup memory by rank (they are distinct), and a binary-search membership test.
    // Every barrier sits in control flow that depends only on the uniform parameters and the workgroup id.
    private static string WgslTailLogSumExpCommon => GeneratedKernelUtf8.Decode(@"
struct Params {
    rows : u32,
    cols : u32,
    kVal : u32,
    pad : u32,
};

var<workgroup> s_ids : array<i32, 256>;

fn tail_lse_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

fn tail_lse_in_set(k : u32, j : i32) -> bool {
    var lo : u32 = 0u;
    var hi : u32 = k;
    loop {
        if (lo >= hi) { break; }
        let mid : u32 = (lo + hi) >> 1u;
        if (s_ids[mid] < j) { lo = mid + 1u; } else { hi = mid; }
    }
    if (lo >= k) { return false; }
    return s_ids[lo] == j;
}

fn tail_lse_sort_ids(row : u32, k : u32, tid : u32) {
    var j : u32 = tid;
    loop {
        if (j >= k) { break; }
        let id : i32 = idx_buf[row * k + j];
        var rank : u32 = 0u;
        var m : u32 = 0u;
        loop {
            if (m >= k) { break; }
            let o : i32 = idx_buf[row * k + m];
            rank = rank + select(0u, 1u, o < id || (o == id && m < j));
            m = m + 1u;
        }
        s_ids[rank] = id;
        j = j + 256u;
    }
    workgroupBarrier();
}
"u8);

    internal static string WgslTailLogSumExpFwd => s_wgslTailLogSumExpFwd ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> x_buf : array<f32>;
@group(0) @binding(1) var<storage, read> idx_buf : array<i32>;
@group(0) @binding(2) var<storage, read_write> tail_buf : array<f32>;
"u8) + WgslTailLogSumExpCommon + GeneratedKernelUtf8.Decode(@"
@group(0) @binding(3) var<uniform> p : Params;

var<workgroup> s_red : array<f32, 256>;

fn tail_lse_max(a : f32, b : f32) -> f32 {
    if (tail_lse_isnan(a)) { return a; }
    if (tail_lse_isnan(b)) { return b; }
    return select(a, b, b > a);
}

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid : vec3<u32>,
        @builtin(workgroup_id) wid : vec3<u32>,
        @builtin(num_workgroups) numWg : vec3<u32>) {
    let tid : u32 = lid.x;
    let negInf : f32 = bitcast<f32>(0xff800000u);
    var row : u32 = wid.x;
    loop {
        if (row >= p.rows) { break; }
        tail_lse_sort_ids(row, p.kVal, tid);
        let base : u32 = row * p.cols;
        var m : f32 = negInf;
        var j : u32 = tid;
        loop {
            if (j >= p.cols) { break; }
            if (!tail_lse_in_set(p.kVal, i32(j))) { m = tail_lse_max(m, x_buf[base + j]); }
            j = j + 256u;
        }
        s_red[tid] = m;
        workgroupBarrier();
        var st : u32 = 128u;
        loop {
            if (st == 0u) { break; }
            if (tid < st) { s_red[tid] = tail_lse_max(s_red[tid], s_red[tid + st]); }
            workgroupBarrier();
            st = st >> 1u;
        }
        let mx : f32 = s_red[0];
        workgroupBarrier();
        let finite : bool = (bitcast<u32>(mx) & 0x7f800000u) != 0x7f800000u;
        var acc : f32 = 0.0;
        if (finite) {
            j = tid;
            loop {
                if (j >= p.cols) { break; }
                if (!tail_lse_in_set(p.kVal, i32(j))) { acc = acc + exp(x_buf[base + j] - mx); }
                j = j + 256u;
            }
        }
        s_red[tid] = acc;
        workgroupBarrier();
        st = 128u;
        loop {
            if (st == 0u) { break; }
            if (tid < st) { s_red[tid] = s_red[tid] + s_red[tid + st]; }
            workgroupBarrier();
            st = st >> 1u;
        }
        if (tid == 0u) { tail_buf[row] = select(mx, mx + log(s_red[0]), finite); }
        workgroupBarrier();
        row = row + numWg.x;
    }
}
"u8);

    internal static string WgslTailLogSumExpBwd => s_wgslTailLogSumExpBwd ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> x_buf : array<f32>;
@group(0) @binding(1) var<storage, read> idx_buf : array<i32>;
@group(0) @binding(2) var<storage, read> tail_buf : array<f32>;
@group(0) @binding(3) var<storage, read> grad_tail_buf : array<f32>;
@group(0) @binding(4) var<storage, read_write> grad_x_buf : array<f32>;
"u8) + WgslTailLogSumExpCommon + GeneratedKernelUtf8.Decode(@"
@group(0) @binding(5) var<uniform> p : Params;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid : vec3<u32>,
        @builtin(workgroup_id) wid : vec3<u32>,
        @builtin(num_workgroups) numWg : vec3<u32>) {
    let tid : u32 = lid.x;
    var row : u32 = wid.x;
    loop {
        if (row >= p.rows) { break; }
        tail_lse_sort_ids(row, p.kVal, tid);
        let base : u32 = row * p.cols;
        let t : f32 = tail_buf[row];
        let g : f32 = grad_tail_buf[row];
        let none : bool = bitcast<u32>(t) == 0xff800000u;
        var j : u32 = tid;
        loop {
            if (j >= p.cols) { break; }
            var v : f32 = 0.0;
            if (!none && !tail_lse_in_set(p.kVal, i32(j))) { v = g * exp(x_buf[base + j] - t); }
            grad_x_buf[base + j] = v;
            j = j + 256u;
        }
        workgroupBarrier();
        row = row + numWg.x;
    }
}
"u8);

    bool ITailLogSumExpBackend.TryTailLogSumExpForward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;
        int workgroups = ComputeWebGpuKdWorkgroups(rows);
        if (!CanLaunchGeneratedFused(3, workgroups))
            return false;
        long total = (long)rows * cols;
        if (ExceedsWebGpuKdStorageLimits(total, (long)rows * k))
            return false;

        GpuBufferCapacity.Require(x, total, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));

        DispatchGeneratedFusedAsync(
            "TailLogSumExpFwd",
            WgslTailLogSumExpFwd,
            new[] { x, topIndices, tail },
            new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), 0f },
            workgroups).GetAwaiter().GetResult();
        return true;
    }

    bool ITailLogSumExpBackend.TryTailLogSumExpBackward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, IGpuBuffer gradTail, IGpuBuffer gradX, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK)
            return false;
        int workgroups = ComputeWebGpuKdWorkgroups(rows);
        if (!CanLaunchGeneratedFused(5, workgroups))
            return false;
        long total = (long)rows * cols;
        if (ExceedsWebGpuKdStorageLimits(total, (long)rows * k))
            return false;

        GpuBufferCapacity.Require(x, total, nameof(x));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));
        GpuBufferCapacity.Require(tail, rows, nameof(tail));
        GpuBufferCapacity.Require(gradTail, rows, nameof(gradTail));
        GpuBufferCapacity.Require(gradX, total, nameof(gradX));

        DispatchGeneratedFusedAsync(
            "TailLogSumExpBwd",
            WgslTailLogSumExpBwd,
            new[] { x, topIndices, tail, gradTail, gradX },
            new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), 0f },
            workgroups).GetAwaiter().GetResult();
        return true;
    }
}
#endif
