// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NET7_0_OR_GREATER
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

// The masked row logsumexp kernels (see TailLogSumExpKernels for the structure): one 256-thread workgroup per row, the
// row walked in 8192-column tiles with a workgroup bit mask of the tile's ids, any K. Every barrier sits in control
// flow that depends only on the uniform parameters and the workgroup id.
public sealed partial class WebGpuBackend : ITailLogSumExpBackend
{
    private static string? s_wgslTailLogSumExpFwd;
    private static string? s_wgslTailLogSumExpBwd;

    private static string WgslTailLogSumExpCommon => GeneratedKernelUtf8.Decode(@"
struct Params {
    rows : u32,
    cols : u32,
    kVal : u32,
    pad : u32,
};

var<workgroup> s_mask : array<atomic<u32>, 256>;

fn tail_lse_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

// Clears the mask, then marks the ids of `row` that fall in columns c0 to c0 + 8191.
fn tail_lse_mark(row : u32, k : u32, c0 : u32, tid : u32) {
    atomicStore(&s_mask[tid], 0u);
    workgroupBarrier();
    var j : u32 = tid;
    loop {
        if (j >= k) { break; }
        let off : i32 = idx_buf[row * k + j] - i32(c0);
        if (off >= 0i && off < 8192i) {
            let o : u32 = u32(off);
            atomicOr(&s_mask[o >> 5u], 1u << (o & 31u));
        }
        j = j + 256u;
    }
    workgroupBarrier();
}

fn tail_lse_marked(off : u32) -> bool {
    return ((atomicLoad(&s_mask[off >> 5u]) >> (off & 31u)) & 1u) != 0u;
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
    // Through var, not a constant: Tint const-evaluates bitcast<f32>(constant) and rejects an infinite or NaN result.
    var negInfBits : u32 = 0xff800000u;
    var posInfBits : u32 = 0x7f800000u;
    var nanBits : u32 = 0x7fc00000u;
    let negInf : f32 = bitcast<f32>(negInfBits);
    let posInf : f32 = bitcast<f32>(posInfBits);
    let qnan : f32 = bitcast<f32>(nanBits);
    var row : u32 = wid.x;
    loop {
        if (row >= p.rows) { break; }
        let base : u32 = row * p.cols;
        var m : f32 = negInf;
        var s : f32 = 0.0;
        var sawNan : bool = false;
        var c0 : u32 = 0u;
        loop {
            if (c0 >= p.cols) { break; }
            tail_lse_mark(row, p.kVal, c0, tid);
            let width : u32 = min(p.cols - c0, 8192u);
            var off : u32 = tid;
            loop {
                if (off >= width) { break; }
                if (!tail_lse_marked(off)) {
                    let v : f32 = x_buf[base + c0 + off];
                    if (tail_lse_isnan(v)) {
                        sawNan = true;
                    } else if (v != negInf) {
                        if (v > m) {
                            s = s * exp(m - v) + 1.0;
                            m = v;
                        } else if (m != posInf) {
                            s = s + exp(v - m);
                        }
                    }
                }
                off = off + 256u;
            }
            workgroupBarrier();
            c0 = c0 + 8192u;
        }
        if (sawNan) { m = qnan; }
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
        var contrib : f32 = 0.0;
        if (finite && m != negInf) { contrib = s * exp(m - mx); }
        s_red[tid] = contrib;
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
        let base : u32 = row * p.cols;
        let t : f32 = tail_buf[row];
        let g : f32 = grad_tail_buf[row];
        let none : bool = bitcast<u32>(t) == 0xff800000u;
        var c0 : u32 = 0u;
        loop {
            if (c0 >= p.cols) { break; }
            tail_lse_mark(row, p.kVal, c0, tid);
            let width : u32 = min(p.cols - c0, 8192u);
            var off : u32 = tid;
            loop {
                if (off >= width) { break; }
                var v : f32 = 0.0;
                if (!none && !tail_lse_marked(off)) { v = g * exp(x_buf[base + c0 + off] - t); }
                grad_x_buf[base + c0 + off] = v;
                off = off + 256u;
            }
            workgroupBarrier();
            c0 = c0 + 8192u;
        }
        row = row + numWg.x;
    }
}
"u8);

    bool ITailLogSumExpBackend.TryTailLogSumExpForward(
        IGpuBuffer x, IGpuBuffer topIndices, IGpuBuffer tail, int rows, int cols, int k)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols)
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
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols)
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
