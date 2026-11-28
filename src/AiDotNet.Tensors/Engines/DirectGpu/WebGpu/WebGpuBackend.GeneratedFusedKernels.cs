// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NET7_0_OR_GREATER
using System;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

public sealed partial class WebGpuBackend
{
    private const int GeneratedFusedWorkgroupSize = 256;
    private const int MaxRmsNormRopeHeadDim = 2048;

    private static string? s_wgslFusedRmsNormResidual;
    private static string? s_wgslFusedLayerNormResidual;
    private static string? s_wgslFusedBiasActivationRow;
    private static string? s_wgslFusedRotarySplitHalf;
    private static string? s_wgslFusedRmsNormResidualRope;
    private static string? s_wgslFusedLogSoftmaxCeFwd;
    private static string? s_wgslFusedLogSoftmaxCeBwd;
    private static string? s_wgslAccumFiniteFlag;
    private static string? s_wgslPredicatedHaltingMask;
    private static string? s_wgslPredicatedTopKMask;
    private static string? s_wgslDeviceScalarAdamW;

    private static string WgslFusedRmsNormResidual => s_wgslFusedRmsNormResidual ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> x_buf : array<f32>;
@group(0) @binding(1) var<storage, read> res_buf : array<f32>;
@group(0) @binding(2) var<storage, read> gamma_buf : array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf : array<f32>;
@group(0) @binding(4) var<storage, read_write> rms_buf : array<f32>;
struct Params { rows : u32, cols : u32, eps : f32, pad0 : u32 };
@group(0) @binding(5) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    let r : u32 = wg.x;
    if (r >= p.rows || p.cols == 0u) { return; }
    let tid : u32 = lid.x;
    let baseIdx : u32 = r * p.cols;
    var localSq : f32 = 0.0;
    var c : u32 = tid;
    loop {
        if (c >= p.cols) { break; }
        let s : f32 = x_buf[baseIdx + c] + res_buf[baseIdx + c];
        localSq = localSq + s * s;
        c = c + 256u;
    }
    sdata[tid] = localSq;
    workgroupBarrier();
    var stride : u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let rms : f32 = sqrt(sdata[0] / f32(p.cols) + p.eps);
    if (tid == 0u) {
        rms_buf[r] = rms;
    }
    let invRms : f32 = 1.0 / rms;
    c = tid;
    loop {
        if (c >= p.cols) { break; }
        let s : f32 = x_buf[baseIdx + c] + res_buf[baseIdx + c];
        out_buf[baseIdx + c] = s * invRms * gamma_buf[c];
        c = c + 256u;
    }
}
"u8);

    private static string WgslFusedLayerNormResidual => s_wgslFusedLayerNormResidual ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> x_buf : array<f32>;
@group(0) @binding(1) var<storage, read> res_buf : array<f32>;
@group(0) @binding(2) var<storage, read> gamma_buf : array<f32>;
@group(0) @binding(3) var<storage, read> beta_buf : array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf : array<f32>;
@group(0) @binding(5) var<storage, read_write> mean_buf : array<f32>;
@group(0) @binding(6) var<storage, read_write> invstd_buf : array<f32>;
struct Params { rows : u32, cols : u32, eps : f32, pad0 : u32 };
@group(0) @binding(7) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    let r : u32 = wg.x;
    if (r >= p.rows || p.cols == 0u) { return; }
    let tid : u32 = lid.x;
    let baseIdx : u32 = r * p.cols;
    let invCols : f32 = 1.0 / f32(p.cols);

    var localSum : f32 = 0.0;
    var c : u32 = tid;
    loop {
        if (c >= p.cols) { break; }
        localSum = localSum + (x_buf[baseIdx + c] + res_buf[baseIdx + c]);
        c = c + 256u;
    }
    sdata[tid] = localSum;
    workgroupBarrier();
    var stride : u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let mean : f32 = sdata[0] * invCols;
    workgroupBarrier();

    var localVar : f32 = 0.0;
    c = tid;
    loop {
        if (c >= p.cols) { break; }
        let d : f32 = (x_buf[baseIdx + c] + res_buf[baseIdx + c]) - mean;
        localVar = localVar + d * d;
        c = c + 256u;
    }
    sdata[tid] = localVar;
    workgroupBarrier();
    stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let invStd : f32 = 1.0 / sqrt(sdata[0] * invCols + p.eps);
    if (tid == 0u) {
        mean_buf[r] = mean;
        invstd_buf[r] = invStd;
    }
    c = tid;
    loop {
        if (c >= p.cols) { break; }
        let norm : f32 = ((x_buf[baseIdx + c] + res_buf[baseIdx + c]) - mean) * invStd;
        out_buf[baseIdx + c] = norm * gamma_buf[c] + beta_buf[c];
        c = c + 256u;
    }
}
"u8);

    private static string WgslFusedBiasActivationRow => s_wgslFusedBiasActivationRow ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> x_buf : array<f32>;
@group(0) @binding(1) var<storage, read> bias_buf : array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf : array<f32>;
struct Params { total : u32, cols : u32, actKind : u32, pad0 : u32 };
@group(0) @binding(3) var<uniform> p : Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let idx : u32 = gid.x;
    if (idx >= p.total || p.cols == 0u) { return; }
    let c : u32 = idx % p.cols;
    let z : f32 = x_buf[idx] + bias_buf[c];
    var y : f32 = z;
    if (p.actKind == 1u) {
        y = max(z, 0.0);
    } else if (p.actKind == 2u) {
        y = 0.5 * z * (1.0 + tanh(0.7978845608 * (z + 0.044715 * z * z * z)));
    } else if (p.actKind == 3u) {
        y = z / (1.0 + exp(-z));
    } else if (p.actKind == 4u) {
        y = 1.0 / (1.0 + exp(-z));
    } else if (p.actKind == 5u) {
        y = tanh(z);
    }
    out_buf[idx] = y;
}
"u8);

    private static string WgslFusedRotarySplitHalf => s_wgslFusedRotarySplitHalf ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> x_buf : array<f32>;
@group(0) @binding(1) var<storage, read> cos_buf : array<f32>;
@group(0) @binding(2) var<storage, read> sin_buf : array<f32>;
@group(0) @binding(3) var<storage, read_write> out_buf : array<f32>;
struct Params {
    outerCount : u32,
    seqLen : u32,
    headDim : u32,
    trigStride : u32,
    sinSign : f32,
    pad0 : u32,
    pad1 : u32,
    pad2 : u32
};
@group(0) @binding(4) var<uniform> p : Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let halfDim : u32 = p.headDim >> 1u;
    let totalPairs : u32 = p.outerCount * p.seqLen * halfDim;
    let idx : u32 = gid.x;
    if (idx >= totalPairs || halfDim == 0u || p.seqLen == 0u) { return; }
    let i : u32 = idx % halfDim;
    let rem : u32 = idx / halfDim;
    let s : u32 = rem % p.seqLen;
    let o : u32 = rem / p.seqLen;
    let baseIdx : u32 = (o * p.seqLen + s) * p.headDim;
    let trigIdx : u32 = s * p.trigStride + i;
    let cv : f32 = cos_buf[trigIdx];
    let sv : f32 = sin_buf[trigIdx] * p.sinSign;
    let a : f32 = x_buf[baseIdx + i];
    let b : f32 = x_buf[baseIdx + halfDim + i];
    out_buf[baseIdx + i] = a * cv - b * sv;
    out_buf[baseIdx + halfDim + i] = b * cv + a * sv;
}
"u8);

    private static string WgslFusedRmsNormResidualRope => s_wgslFusedRmsNormResidualRope ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> x_buf : array<f32>;
@group(0) @binding(1) var<storage, read> res_buf : array<f32>;
@group(0) @binding(2) var<storage, read> gamma_buf : array<f32>;
@group(0) @binding(3) var<storage, read> cos_buf : array<f32>;
@group(0) @binding(4) var<storage, read> sin_buf : array<f32>;
@group(0) @binding(5) var<storage, read_write> rope_buf : array<f32>;
struct Params {
    rows : u32,
    seqLen : u32,
    headDim : u32,
    trigStride : u32,
    eps : f32,
    pad0 : u32,
    pad1 : u32,
    pad2 : u32
};
@group(0) @binding(6) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;
var<workgroup> s_norm : array<f32, 2048>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    let row : u32 = wg.x;
    if (row >= p.rows || p.headDim == 0u || p.headDim > 2048u || p.seqLen == 0u) { return; }
    let tid : u32 = lid.x;
    let baseIdx : u32 = row * p.headDim;
    var localSq : f32 = 0.0;
    var c : u32 = tid;
    loop {
        if (c >= p.headDim) { break; }
        let v : f32 = x_buf[baseIdx + c] + res_buf[baseIdx + c];
        localSq = localSq + v * v;
        c = c + 256u;
    }
    sdata[tid] = localSq;
    workgroupBarrier();
    var stride : u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            sdata[tid] = sdata[tid] + sdata[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let invRms : f32 = 1.0 / sqrt(sdata[0] / f32(p.headDim) + p.eps);
    c = tid;
    loop {
        if (c >= p.headDim) { break; }
        s_norm[c] = (x_buf[baseIdx + c] + res_buf[baseIdx + c]) * invRms * gamma_buf[c];
        c = c + 256u;
    }
    workgroupBarrier();
    let halfDim : u32 = p.headDim >> 1u;
    let s : u32 = row % p.seqLen;
    let trigBase : u32 = s * p.trigStride;
    var i : u32 = tid;
    loop {
        if (i >= halfDim) { break; }
        let a : f32 = s_norm[i];
        let b : f32 = s_norm[halfDim + i];
        let cv : f32 = cos_buf[trigBase + i];
        let sv : f32 = sin_buf[trigBase + i];
        rope_buf[baseIdx + i] = a * cv - b * sv;
        rope_buf[baseIdx + halfDim + i] = b * cv + a * sv;
        i = i + 256u;
    }
}
"u8);

    private static string WgslFusedLogSoftmaxCeFwd => s_wgslFusedLogSoftmaxCeFwd ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> logits_buf : array<f32>;
@group(0) @binding(1) var<storage, read> tprobs_buf : array<f32>;
@group(0) @binding(2) var<storage, read_write> rmax_buf : array<f32>;
@group(0) @binding(3) var<storage, read_write> rlse_buf : array<f32>;
@group(0) @binding(4) var<storage, read_write> rloss_buf : array<f32>;
@group(0) @binding(5) var<storage, read_write> ractive_buf : array<f32>;
struct Params { rows : u32, cols : u32, pad0 : u32, pad1 : u32 };
@group(0) @binding(6) var<uniform> p : Params;

var<workgroup> sdata0 : array<f32, 256>;
var<workgroup> sdata1 : array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    let r : u32 = wg.x;
    if (r >= p.rows || p.cols == 0u) { return; }
    let tid : u32 = lid.x;
    let baseIdx : u32 = r * p.cols;

    var localMax : f32 = logits_buf[baseIdx];
    var c : u32 = tid;
    loop {
        if (c >= p.cols) { break; }
        localMax = max(localMax, logits_buf[baseIdx + c]);
        c = c + 256u;
    }
    sdata0[tid] = localMax;
    workgroupBarrier();
    var stride : u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            sdata0[tid] = max(sdata0[tid], sdata0[tid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let rmax : f32 = sdata0[0];
    workgroupBarrier();

    var localExp : f32 = 0.0;
    c = tid;
    loop {
        if (c >= p.cols) { break; }
        localExp = localExp + exp(logits_buf[baseIdx + c] - rmax);
        c = c + 256u;
    }
    sdata0[tid] = localExp;
    workgroupBarrier();
    stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            sdata0[tid] = sdata0[tid] + sdata0[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let shiftedLse : f32 = log(sdata0[0]);
    workgroupBarrier();

    var localLoss : f32 = 0.0;
    var localMass : f32 = 0.0;
    c = tid;
    loop {
        if (c >= p.cols) { break; }
        let t : f32 = tprobs_buf[baseIdx + c];
        if (t != 0.0) {
            localMass = localMass + abs(t);
            localLoss = localLoss + (-t * ((logits_buf[baseIdx + c] - rmax) - shiftedLse));
        }
        c = c + 256u;
    }
    sdata0[tid] = localLoss;
    sdata1[tid] = localMass;
    workgroupBarrier();
    stride = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            sdata0[tid] = sdata0[tid] + sdata0[tid + stride];
            sdata1[tid] = sdata1[tid] + sdata1[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if (tid == 0u) {
        let rowLoss : f32 = sdata0[0];
        let rowMass : f32 = sdata1[0];
        rmax_buf[r] = rmax;
        rlse_buf[r] = shiftedLse;
        rloss_buf[r] = select(0.0, rowLoss, rowMass > 0.0);
        ractive_buf[r] = select(0.0, 1.0, rowMass > 0.0);
    }
}
"u8);

    private static string WgslFusedLogSoftmaxCeBwd => s_wgslFusedLogSoftmaxCeBwd ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> grad_out_buf : array<f32>;
@group(0) @binding(1) var<storage, read> logits_buf : array<f32>;
@group(0) @binding(2) var<storage, read> tprobs_buf : array<f32>;
@group(0) @binding(3) var<storage, read> rmax_buf : array<f32>;
@group(0) @binding(4) var<storage, read> rlse_buf : array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_logits_buf : array<f32>;
struct Params { rows : u32, cols : u32, overallScale : f32, pad0 : u32 };
@group(0) @binding(6) var<uniform> p : Params;

var<workgroup> sdata0 : array<f32, 256>;
var<workgroup> sdata1 : array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    let r : u32 = wg.x;
    if (r >= p.rows || p.cols == 0u) { return; }
    let tid : u32 = lid.x;
    let baseIdx : u32 = r * p.cols;

    var localTargetSum : f32 = 0.0;
    var localMass : f32 = 0.0;
    var c : u32 = tid;
    loop {
        if (c >= p.cols) { break; }
        let t : f32 = tprobs_buf[baseIdx + c];
        localTargetSum = localTargetSum + t;
        localMass = localMass + abs(t);
        c = c + 256u;
    }
    sdata0[tid] = localTargetSum;
    sdata1[tid] = localMass;
    workgroupBarrier();
    var stride : u32 = 128u;
    loop {
        if (stride == 0u) { break; }
        if (tid < stride) {
            sdata0[tid] = sdata0[tid] + sdata0[tid + stride];
            sdata1[tid] = sdata1[tid] + sdata1[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    let targetSum : f32 = sdata0[0];
    let rowMass : f32 = sdata1[0];
    if (rowMass == 0.0) {
        c = tid;
        loop {
            if (c >= p.cols) { break; }
            grad_logits_buf[baseIdx + c] = 0.0;
            c = c + 256u;
        }
    } else {
        let scale : f32 = grad_out_buf[0] * p.overallScale;
        let rmax : f32 = rmax_buf[r];
        let shiftedLse : f32 = rlse_buf[r];
        c = tid;
        loop {
            if (c >= p.cols) { break; }
            let prob : f32 = exp((logits_buf[baseIdx + c] - rmax) - shiftedLse);
            grad_logits_buf[baseIdx + c] = scale * (targetSum * prob - tprobs_buf[baseIdx + c]);
            c = c + 256u;
        }
    }
}
"u8);

    private static string WgslAccumFiniteFlag => s_wgslAccumFiniteFlag ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> data_buf : array<f32>;
@group(0) @binding(1) var<storage, read_write> flag_buf : array<atomic<i32>>;
struct Params { count : u32, pad0 : u32, pad1 : u32, pad2 : u32 };
@group(0) @binding(2) var<uniform> p : Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let idx : u32 = gid.x;
    if (idx >= p.count) { return; }
    let bits : u32 = bitcast<u32>(data_buf[idx]);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        _ = atomicExchange(&flag_buf[0], 0i);
    }
}
"u8);

    private static string WgslPredicatedHaltingMask => s_wgslPredicatedHaltingMask ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> scores_buf : array<f32>;
@group(0) @binding(1) var<storage, read_write> mask_buf : array<f32>;
struct Params { count : u32, threshold : f32, pad0 : u32, pad1 : u32 };
@group(0) @binding(2) var<uniform> p : Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let idx : u32 = gid.x;
    if (idx >= p.count) { return; }
    mask_buf[idx] = select(0.0, 1.0, scores_buf[idx] < p.threshold);
}
"u8);

    private static string WgslPredicatedTopKMask => s_wgslPredicatedTopKMask ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> scores_buf : array<f32>;
@group(0) @binding(1) var<storage, read_write> mask_buf : array<f32>;
struct Params { rows : u32, cols : u32, effK : u32, pad0 : u32 };
@group(0) @binding(2) var<uniform> p : Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let r : u32 = gid.x;
    if (r >= p.rows || p.cols == 0u) { return; }
    let baseIdx : u32 = r * p.cols;
    var c : u32 = 0u;
    loop {
        if (c >= p.cols) { break; }
        let sc : f32 = scores_buf[baseIdx + c];
        let bitsC : u32 = bitcast<u32>(sc);
        let nanC : bool = ((bitsC & 0x7f800000u) == 0x7f800000u) && ((bitsC & 0x007fffffu) != 0u);
        var greaterCount : u32 = 0u;
        var j : u32 = 0u;
        loop {
            if (j >= p.cols) { break; }
            let sj : f32 = scores_buf[baseIdx + j];
            let bitsJ : u32 = bitcast<u32>(sj);
            let nanJ : bool = ((bitsJ & 0x7f800000u) == 0x7f800000u) && ((bitsJ & 0x007fffffu) != 0u);
            var jBeatsC : bool = false;
            if (nanJ != nanC) {
                jBeatsC = !nanJ;
            } else if (nanJ) {
                jBeatsC = j < c;
            } else {
                jBeatsC = (sj > sc) || ((sj == sc) && (j < c));
            }
            if (jBeatsC) {
                greaterCount = greaterCount + 1u;
            }
            j = j + 1u;
        }
        mask_buf[baseIdx + c] = select(0.0, 1.0, greaterCount < p.effK);
        c = c + 1u;
    }
}
"u8);

    private static string WgslDeviceScalarAdamW => s_wgslDeviceScalarAdamW ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read_write> param_buf : array<f32>;
@group(0) @binding(1) var<storage, read> grad_buf : array<f32>;
@group(0) @binding(2) var<storage, read_write> m_buf : array<f32>;
@group(0) @binding(3) var<storage, read_write> v_buf : array<f32>;
@group(0) @binding(4) var<storage, read> sched_buf : array<f32>;
@group(0) @binding(5) var<storage, read_write> flag_buf : array<atomic<i32>>;
struct Params { count : u32, eps : f32, pad0 : u32, pad1 : u32 };
@group(0) @binding(6) var<uniform> p : Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
    let idx : u32 = gid.x;
    if (idx >= p.count) { return; }
    if (atomicLoad(&flag_buf[0]) == 0i) { return; }
    let lr : f32 = sched_buf[0];
    let wd : f32 = sched_buf[1];
    let beta1 : f32 = sched_buf[2];
    let beta2 : f32 = sched_buf[3];
    let bc1 : f32 = sched_buf[4];
    let bc2 : f32 = sched_buf[5];
    let g : f32 = grad_buf[idx];
    let pVal : f32 = param_buf[idx];
    let m : f32 = beta1 * m_buf[idx] + (1.0 - beta1) * g;
    let v : f32 = beta2 * v_buf[idx] + (1.0 - beta2) * g * g;
    m_buf[idx] = m;
    v_buf[idx] = v;
    param_buf[idx] = pVal * (1.0 - lr * wd) - lr * ((m / bc1) / (sqrt(v / bc2) + p.eps));
}
"u8);

    private bool CanLaunchGeneratedFused(int storageBuffers, long workgroupCount)
    {
        if (!SynchronousRouteAvailable)
            return false;
        int storageBufferLimit = _device.Limits?.MaxStorageBuffersPerShaderStage ?? 8;
        int bindingLimit = _device.Limits?.MaxBindingsPerBindGroup ?? 1000;
        if (storageBuffers > storageBufferLimit || storageBuffers + 1 > bindingLimit)
            return false;
        int xLimit = _device.Limits?.MaxComputeWorkgroupSizeX ?? _device.MaxWorkgroupSize;
        if (Math.Min(_device.MaxWorkgroupSize, xLimit) < GeneratedFusedWorkgroupSize)
            return false;
        if (workgroupCount <= 0 || workgroupCount > int.MaxValue)
            return false;
        long maxPerDim = _device.Limits?.MaxComputeWorkgroupsPerDimension ?? 65535;
        if (workgroupCount > maxPerDim * maxPerDim)
            return false;
        return true;
    }

    private static void RequireInt32FlagBuffer(IGpuBuffer buffer, string name)
    {
        if (buffer is null)
            throw new ArgumentNullException(name);
        if (buffer.SizeInBytes < sizeof(int))
            throw new ArgumentException($"{name} must be at least {sizeof(int)} bytes.", name);
    }

    private static float U32Bits(int value) => BitConverter.UInt32BitsToSingle((uint)value);

    private async Task DispatchGeneratedFusedAsync(
        string moduleName,
        string source,
        IGpuBuffer[] buffers,
        float[] uniformParams,
        int workgroupCount)
    {
        ThrowIfNotInitialized();
        var wbufs = new WebGpuBuffer[buffers.Length];
        for (int i = 0; i < buffers.Length; i++)
        {
            if (buffers[i] is not WebGpuBuffer wb || !wb.IsValid)
                throw new ArgumentException($"Buffer at index {i} must be a valid WebGpuBuffer.", nameof(buffers));
            wbufs[i] = wb;
        }
        int pipelineId = await GetOrCreatePipelineAsync(moduleName, source, "main").ConfigureAwait(false);
        using var uniformBuffer = new WebGpuBuffer(uniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup = new WebGpuBindGroup(pipelineId, wbufs);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipelineId, bindGroup.BindGroupId, uniformBuffer.BufferId, workgroupCount, 1, 1).ConfigureAwait(false);
        await WebGpuNativeBindings.SubmitAndWaitAsync().ConfigureAwait(false);
    }

    bool IFusedRowKernelBackend.TryFusedRmsNormResidual(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer output,
        IGpuBuffer rmsOut,
        int rows,
        int cols,
        float epsilon)
    {
        if (rows <= 0 || cols <= 0 || !CanLaunchGeneratedFused(5, rows))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(rmsOut, rows, nameof(rmsOut));

        DispatchGeneratedFusedAsync(
            "GenFusedRmsNormResidual",
            WgslFusedRmsNormResidual,
            new[] { input, residual, gamma, output, rmsOut },
            new[] { U32Bits(rows), U32Bits(cols), epsilon, 0f },
            rows).GetAwaiter().GetResult();
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedLayerNormResidual(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer beta,
        IGpuBuffer output,
        IGpuBuffer meanOut,
        IGpuBuffer invStdOut,
        int rows,
        int cols,
        float epsilon)
    {
        if (rows <= 0 || cols <= 0 || !CanLaunchGeneratedFused(7, rows))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, cols, nameof(gamma));
        GpuBufferCapacity.Require(beta, cols, nameof(beta));
        GpuBufferCapacity.Require(output, total, nameof(output));
        GpuBufferCapacity.Require(meanOut, rows, nameof(meanOut));
        GpuBufferCapacity.Require(invStdOut, rows, nameof(invStdOut));

        DispatchGeneratedFusedAsync(
            "GenFusedLayerNormResidual",
            WgslFusedLayerNormResidual,
            new[] { input, residual, gamma, beta, output, meanOut, invStdOut },
            new[] { U32Bits(rows), U32Bits(cols), epsilon, 0f },
            rows).GetAwaiter().GetResult();
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedBiasActivationRow(
        IGpuBuffer input,
        IGpuBuffer bias,
        IGpuBuffer output,
        int rows,
        int cols,
        CompiledFusedKernels.RowActivationKind activationKind)
    {
        int actCode = activationKind switch
        {
            CompiledFusedKernels.RowActivationKind.None => 0,
            CompiledFusedKernels.RowActivationKind.ReLU => 1,
            CompiledFusedKernels.RowActivationKind.GELU => 2,
            CompiledFusedKernels.RowActivationKind.Swish => 3,
            CompiledFusedKernels.RowActivationKind.Sigmoid => 4,
            CompiledFusedKernels.RowActivationKind.Tanh => 5,
            _ => -1
        };
        if (actCode < 0)
            return false;
        return LaunchFusedBiasActivationRowCore(input, bias, output, rows, cols, actCode);
    }

    bool IBiasActivationBackend.TryBiasAddActivation(
        IGpuBuffer A,
        IGpuBuffer bias,
        IGpuBuffer C,
        int M,
        int N,
        FusedActivationType activation)
    {
        int actCode = activation switch
        {
            FusedActivationType.None => 0,
            FusedActivationType.ReLU => 1,
            FusedActivationType.GELU => 2,
            FusedActivationType.Swish => 3,
            FusedActivationType.Sigmoid => 4,
            FusedActivationType.Tanh => 5,
            _ => -1
        };
        if (actCode < 0)
            return false;
        return LaunchFusedBiasActivationRowCore(A, bias, C, M, N, actCode);
    }

    private bool LaunchFusedBiasActivationRowCore(
        IGpuBuffer input,
        IGpuBuffer bias,
        IGpuBuffer output,
        int rows,
        int cols,
        int actCode)
    {
        if (rows <= 0 || cols <= 0)
            return false;

        int total = checked(rows * cols);
        long workgroups = ((long)total + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(3, workgroups))
            return false;

        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(bias, cols, nameof(bias));
        GpuBufferCapacity.Require(output, total, nameof(output));

        DispatchGeneratedFusedAsync(
            "GenFusedBiasActivationRow",
            WgslFusedBiasActivationRow,
            new[] { input, bias, output },
            new[] { U32Bits(total), U32Bits(cols), U32Bits(actCode), 0f },
            (int)workgroups).GetAwaiter().GetResult();
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedRotarySplitHalf(
        IGpuBuffer input,
        IGpuBuffer cos,
        IGpuBuffer sin,
        IGpuBuffer output,
        int outerCount,
        int seqLen,
        int headDim,
        int trigStride,
        bool inverseAdjoint)
    {
        if (outerCount <= 0 || seqLen <= 0 || headDim <= 0 || (headDim & 1) != 0 || trigStride < 0)
            return false;

        int rows = checked(outerCount * seqLen);
        int total = checked(rows * headDim);
        int halfDim = headDim >> 1;
        int totalPairs = checked(rows * halfDim);
        long workgroups = ((long)totalPairs + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(4, workgroups))
            return false;

        int trigRequired = checked((seqLen - 1) * trigStride + halfDim);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(cos, trigRequired, nameof(cos));
        GpuBufferCapacity.Require(sin, trigRequired, nameof(sin));
        GpuBufferCapacity.Require(output, total, nameof(output));

        float sinSign = inverseAdjoint ? -1.0f : 1.0f;
        DispatchGeneratedFusedAsync(
            "GenFusedRotarySplitHalf",
            WgslFusedRotarySplitHalf,
            new[] { input, cos, sin, output },
            new[] { U32Bits(outerCount), U32Bits(seqLen), U32Bits(headDim), U32Bits(trigStride), sinSign, 0f, 0f, 0f },
            (int)workgroups).GetAwaiter().GetResult();
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedRmsNormResidualRope(
        IGpuBuffer input,
        IGpuBuffer residual,
        IGpuBuffer gamma,
        IGpuBuffer cos,
        IGpuBuffer sin,
        IGpuBuffer ropeOut,
        int outerCount,
        int seqLen,
        int headDim,
        int trigStride,
        float epsilon)
    {
        if (outerCount <= 0 || seqLen <= 0 || headDim <= 0 || (headDim & 1) != 0 ||
            headDim > MaxRmsNormRopeHeadDim || trigStride < 0)
        {
            return false;
        }

        int rows = checked(outerCount * seqLen);
        if (!CanLaunchGeneratedFused(6, rows))
            return false;

        int total = checked(rows * headDim);
        int halfDim = headDim >> 1;
        int trigRequired = checked((seqLen - 1) * trigStride + halfDim);
        GpuBufferCapacity.Require(input, total, nameof(input));
        GpuBufferCapacity.Require(residual, total, nameof(residual));
        GpuBufferCapacity.Require(gamma, headDim, nameof(gamma));
        GpuBufferCapacity.Require(cos, trigRequired, nameof(cos));
        GpuBufferCapacity.Require(sin, trigRequired, nameof(sin));
        GpuBufferCapacity.Require(ropeOut, total, nameof(ropeOut));

        DispatchGeneratedFusedAsync(
            "GenFusedRmsNormResidualRope",
            WgslFusedRmsNormResidualRope,
            new[] { input, residual, gamma, cos, sin, ropeOut },
            new[] { U32Bits(rows), U32Bits(seqLen), U32Bits(headDim), U32Bits(trigStride), epsilon, 0f, 0f, 0f },
            rows).GetAwaiter().GetResult();
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedLogSoftmaxCrossEntropyForward(
        IGpuBuffer logits,
        IGpuBuffer targetProbs,
        IGpuBuffer rowMaxOut,
        IGpuBuffer rowShiftedLseOut,
        IGpuBuffer rowLossesOut,
        IGpuBuffer rowActiveOut,
        int rows,
        int cols)
    {
        if (rows <= 0 || cols <= 0 || !CanLaunchGeneratedFused(6, rows))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMaxOut, rows, nameof(rowMaxOut));
        GpuBufferCapacity.Require(rowShiftedLseOut, rows, nameof(rowShiftedLseOut));
        GpuBufferCapacity.Require(rowLossesOut, rows, nameof(rowLossesOut));
        GpuBufferCapacity.Require(rowActiveOut, rows, nameof(rowActiveOut));

        DispatchGeneratedFusedAsync(
            "GenFusedLogSoftmaxCeFwd",
            WgslFusedLogSoftmaxCeFwd,
            new[] { logits, targetProbs, rowMaxOut, rowShiftedLseOut, rowLossesOut, rowActiveOut },
            new[] { U32Bits(rows), U32Bits(cols), 0f, 0f },
            rows).GetAwaiter().GetResult();
        return true;
    }

    bool IFusedRowKernelBackend.TryFusedLogSoftmaxCrossEntropyBackward(
        IGpuBuffer gradOut,
        IGpuBuffer logits,
        IGpuBuffer targetProbs,
        IGpuBuffer rowMax,
        IGpuBuffer rowShiftedLse,
        IGpuBuffer gradLogits,
        int rows,
        int cols,
        float overallScale)
    {
        if (rows <= 0 || cols <= 0 || !CanLaunchGeneratedFused(6, rows))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(gradOut, 1, nameof(gradOut));
        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(targetProbs, total, nameof(targetProbs));
        GpuBufferCapacity.Require(rowMax, rows, nameof(rowMax));
        GpuBufferCapacity.Require(rowShiftedLse, rows, nameof(rowShiftedLse));
        GpuBufferCapacity.Require(gradLogits, total, nameof(gradLogits));

        DispatchGeneratedFusedAsync(
            "GenFusedLogSoftmaxCeBwd",
            WgslFusedLogSoftmaxCeBwd,
            new[] { gradOut, logits, targetProbs, rowMax, rowShiftedLse, gradLogits },
            new[] { U32Bits(rows), U32Bits(cols), overallScale, 0f },
            rows).GetAwaiter().GetResult();
        return true;
    }

    bool IDevicePredicatedMaskBackend.TryAccumulateFiniteFlag(
        IGpuBuffer data,
        IGpuBuffer isFiniteFlagInt32,
        int count)
    {
        if (count <= 0)
            return false;
        long workgroups = ((long)count + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(2, workgroups))
            return false;

        GpuBufferCapacity.Require(data, count, nameof(data));
        RequireInt32FlagBuffer(isFiniteFlagInt32, nameof(isFiniteFlagInt32));

        DispatchGeneratedFusedAsync(
            "GenAccumFiniteFlag",
            WgslAccumFiniteFlag,
            new[] { data, isFiniteFlagInt32 },
            new[] { U32Bits(count), 0f, 0f, 0f },
            (int)workgroups).GetAwaiter().GetResult();
        return true;
    }

    bool IDevicePredicatedMaskBackend.TryComputePredicatedHaltingMask(
        IGpuBuffer haltingScores,
        IGpuBuffer activeMaskOut,
        int count,
        float threshold)
    {
        if (count <= 0)
            return false;
        long workgroups = ((long)count + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(2, workgroups))
            return false;

        GpuBufferCapacity.Require(haltingScores, count, nameof(haltingScores));
        GpuBufferCapacity.Require(activeMaskOut, count, nameof(activeMaskOut));

        DispatchGeneratedFusedAsync(
            "GenPredicatedHaltingMask",
            WgslPredicatedHaltingMask,
            new[] { haltingScores, activeMaskOut },
            new[] { U32Bits(count), threshold, 0f, 0f },
            (int)workgroups).GetAwaiter().GetResult();
        return true;
    }

    bool IDevicePredicatedMaskBackend.TryComputePredicatedTopKMask(
        IGpuBuffer scores,
        IGpuBuffer topKMaskOut,
        int rows,
        int cols,
        int k)
    {
        if (rows <= 0 || cols <= 0)
            return false;
        long workgroups = ((long)rows + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(2, workgroups))
            return false;

        int total = checked(rows * cols);
        GpuBufferCapacity.Require(scores, total, nameof(scores));
        GpuBufferCapacity.Require(topKMaskOut, total, nameof(topKMaskOut));

        int effK = k < 0 ? 0 : (k > cols ? cols : k);
        DispatchGeneratedFusedAsync(
            "GenPredicatedTopKMask",
            WgslPredicatedTopKMask,
            new[] { scores, topKMaskOut },
            new[] { U32Bits(rows), U32Bits(cols), U32Bits(effK), 0f },
            (int)workgroups).GetAwaiter().GetResult();
        return true;
    }

    bool IDevicePredicatedMaskBackend.TryExecuteDeviceScalarAdamW(
        IGpuBuffer param,
        IGpuBuffer grad,
        IGpuBuffer expAvg,
        IGpuBuffer expAvgSq,
        IGpuBuffer scheduleScalars,
        IGpuBuffer isFiniteFlagInt32,
        int count,
        float epsilon)
    {
        if (count <= 0)
            return false;
        long workgroups = ((long)count + GeneratedFusedWorkgroupSize - 1L) / GeneratedFusedWorkgroupSize;
        if (!CanLaunchGeneratedFused(6, workgroups))
            return false;

        GpuBufferCapacity.Require(param, count, nameof(param));
        GpuBufferCapacity.Require(grad, count, nameof(grad));
        GpuBufferCapacity.Require(expAvg, count, nameof(expAvg));
        GpuBufferCapacity.Require(expAvgSq, count, nameof(expAvgSq));
        GpuBufferCapacity.Require(scheduleScalars, 6, nameof(scheduleScalars));
        RequireInt32FlagBuffer(isFiniteFlagInt32, nameof(isFiniteFlagInt32));

        DispatchGeneratedFusedAsync(
            "GenDeviceScalarAdamW",
            WgslDeviceScalarAdamW,
            new[] { param, grad, expAvg, expAvgSq, scheduleScalars, isFiniteFlagInt32 },
            new[] { U32Bits(count), epsilon, 0f, 0f },
            (int)workgroups).GetAwaiter().GetResult();
        return true;
    }
}
#endif
