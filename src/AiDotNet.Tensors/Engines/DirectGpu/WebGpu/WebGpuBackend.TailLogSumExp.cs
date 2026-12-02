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

    // One row's unselected entries: the precedence tag of what they hold (0 empty, 1 finite, 2 +inf, 3 NaN) and, for a
    // finite row, their max and sum of exp(x - max). Each lane keeps its state as such a tag and starts its sum at 1 on
    // its first finite value, so only finite values enter the arithmetic: WGSL leaves a non-finite runtime intermediate
    // (exp(-inf - v) for a lane's first value) indeterminate. The forward and the backward both use it, so the backward's
    // weights are the forward's own max and sum, not a tail rounded to max where |max| dwarfs log(sum).
    private static string WgslTailLogSumExpRow => GeneratedKernelUtf8.Decode(@"
var<workgroup> s_red : array<f32, 256>;
var<workgroup> s_tag : array<u32, 256>;

// exp(a - b) for finite a <= b. A difference below -104 rounds to 0 in f32, and is returned as 0 before the subtraction,
// which could overflow for operands of opposite sign near the f32 limit (-3e38 - 3e38).
fn tail_lse_exp_shift(a : f32, b : f32) -> f32 {
    if (a < b - 104.0) { return 0.0; }
    return exp(a - b);
}

struct TailRow {
    tag : u32,
    mx : f32,
    sum : f32,
};

fn tail_lse_row(row : u32, tid : u32) -> TailRow {
    let base : u32 = row * p.cols;
    var tag : u32 = 0u;
    var m : f32 = 0.0;
    var s : f32 = 0.0;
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
                let bits : u32 = bitcast<u32>(v);
                if (tail_lse_isnan(v)) {
                    tag = 3u;
                } else if (bits == 0x7f800000u) {
                    tag = max(tag, 2u);
                } else if (bits != 0xff800000u && tag <= 1u) {
                    if (tag == 0u) {
                        m = v;
                        s = 1.0;
                        tag = 1u;
                    } else if (v > m) {
                        s = s * tail_lse_exp_shift(m, v) + 1.0;
                        m = v;
                    } else {
                        s = s + tail_lse_exp_shift(v, m);
                    }
                }
            }
            off = off + 256u;
        }
        workgroupBarrier();
        c0 = c0 + 8192u;
    }
    s_tag[tid] = tag;
    s_red[tid] = m;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            let a : u32 = s_tag[tid];
            let b : u32 = s_tag[tid + st];
            if (a == 1u && b == 1u) {
                s_red[tid] = max(s_red[tid], s_red[tid + st]);
            } else if (b > a) {
                s_tag[tid] = b;
                s_red[tid] = s_red[tid + st];
            }
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let rowTag : u32 = s_tag[0];
    let mx : f32 = s_red[0];
    workgroupBarrier();
    var contrib : f32 = 0.0;
    if (rowTag == 1u && tag == 1u) { contrib = s * tail_lse_exp_shift(m, mx); }
    s_red[tid] = contrib;
    workgroupBarrier();
    st = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) { s_red[tid] = s_red[tid] + s_red[tid + st]; }
        workgroupBarrier();
        st = st >> 1u;
    }
    let sum : f32 = s_red[0];
    workgroupBarrier();
    return TailRow(rowTag, mx, sum);
}
"u8);

    internal static string WgslTailLogSumExpFwd => s_wgslTailLogSumExpFwd ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> x_buf : array<f32>;
@group(0) @binding(1) var<storage, read> idx_buf : array<i32>;
@group(0) @binding(2) var<storage, read_write> tail_buf : array<f32>;
"u8) + WgslTailLogSumExpCommon + GeneratedKernelUtf8.Decode(@"
@group(0) @binding(3) var<uniform> p : Params;
"u8) + WgslTailLogSumExpRow + GeneratedKernelUtf8.Decode(@"
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid : vec3<u32>,
        @builtin(workgroup_id) wid : vec3<u32>,
        @builtin(num_workgroups) numWg : vec3<u32>) {
    let tid : u32 = lid.x;
    var row : u32 = wid.x;
    loop {
        if (row >= p.rows) { break; }
        let r : TailRow = tail_lse_row(row, tid);
        if (tid == 0u) {
            // Non-finite results as bit patterns, never through the finite formula.
            var bits : u32 = 0xff800000u;
            if (r.tag == 1u) {
                bits = bitcast<u32>(r.mx + log(r.sum));
            } else if (r.tag == 2u) {
                bits = 0x7f800000u;
            } else if (r.tag == 3u) {
                bits = 0x7fc00000u;
            }
            tail_buf[row] = bitcast<f32>(bits);
        }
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
"u8) + WgslTailLogSumExpRow + GeneratedKernelUtf8.Decode(@"
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid : vec3<u32>,
        @builtin(workgroup_id) wid : vec3<u32>,
        @builtin(num_workgroups) numWg : vec3<u32>) {
    let tid : u32 = lid.x;
    var row : u32 = wid.x;
    loop {
        if (row >= p.rows) { break; }
        let r : TailRow = tail_lse_row(row, tid);
        let base : u32 = row * p.cols;
        let g : f32 = grad_tail_buf[row];
        // An empty (-inf) tail has no mass to move.
        let none : bool = bitcast<u32>(tail_buf[row]) == 0xff800000u;
        var c0 : u32 = 0u;
        loop {
            if (c0 >= p.cols) { break; }
            tail_lse_mark(row, p.kVal, c0, tid);
            let width : u32 = min(p.cols - c0, 8192u);
            var off : u32 = tid;
            loop {
                if (off >= width) { break; }
                // As bits: 0 on the selected classes; g * exp(x - max) / sum on a finite row (0 weight at x = -inf);
                // NaN through a NaN row, and at x = +inf on a +inf row, whose finite entries get 0.
                var bits : u32 = 0u;
                if (!none && !tail_lse_marked(off)) {
                    let v : f32 = x_buf[base + c0 + off];
                    let vb : u32 = bitcast<u32>(v);
                    if (r.tag == 1u) {
                        if (vb == 0xff800000u) {
                            bits = bitcast<u32>(g * 0.0);
                        } else {
                            bits = bitcast<u32>(g * (tail_lse_exp_shift(v, r.mx) / r.sum));
                        }
                    } else if (r.tag == 3u || vb == 0x7f800000u) {
                        bits = 0x7fc00000u;
                    } else {
                        bits = bitcast<u32>(g * 0.0);
                    }
                }
                grad_x_buf[base + c0 + off] = bitcast<f32>(bits);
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
