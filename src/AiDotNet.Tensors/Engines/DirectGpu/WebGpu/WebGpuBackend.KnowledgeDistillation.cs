// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NET7_0_OR_GREATER
using System;
using System.Threading.Tasks;
using AiDotNet.Tensors.Engines.Compilation.GeneratedKernels;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

public sealed partial class WebGpuBackend : IKnowledgeDistillationBackend, ISparseDistillationTeacherGradientBackend
{
    bool IKnowledgeDistillationBackend.AccumulatesComponentsInForward => false;

    private static readonly string WgslComponentLayout = $@"
const KD_SOFT_KL: u32 = {DistillationLossComponents.SoftKlTemperatureScaled}u;
const KD_HARD_CE: u32 = {DistillationLossComponents.HardCrossEntropy}u;
const KD_ENTROPY: u32 = {DistillationLossComponents.TeacherEntropy}u;
const KD_AGREEMENT: u32 = {DistillationLossComponents.Top1Agreement}u;
const KD_ROWS: u32 = {DistillationLossComponents.Rows}u;
const KD_LABELED_ROWS: u32 = {DistillationLossComponents.LabeledRows}u;
const KD_COUNT: u32 = {DistillationLossComponents.Count}u;
const KD_MAX_EXACT_COUNT: u32 = {DistillationLossComponents.MaxExactFloatCount}u;
";

    private static string? s_wgslKdReduceLossStrided;
    private static string? s_wgslKdAccumulateComponents;
    private static string? s_wgslKdFullFwdDense;
    private static string? s_wgslKdFullFwdIndex;
    private static string? s_wgslKdFullBwdDense;
    private static string? s_wgslKdFullBwdIndex;
    private static string? s_wgslKdSparseFwdDense;
    private static string? s_wgslKdSparseFwdIndex;
    private static string? s_wgslKdSparseBwdDense;
    private static string? s_wgslKdSparseBwdIndex;
    private static string? s_wgslKdTempSoftmaxTopK;
    private static string? s_wgslKdSparseBwdTeacher;

    internal static string WgslKdReduceLossStrided => s_wgslKdReduceLossStrided ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> row_stats_buf : array<f32>;
@group(0) @binding(1) var<storage, read_write> loss_out_buf : array<f32>;
struct Params { rows : u32, stride : u32, slot : u32, pad0 : u32 };
@group(0) @binding(2) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid : vec3<u32>) {
    if (p.rows == 0u) { return; }
    let tid : u32 = lid.x;
    var localSum : f32 = 0.0;
    var r : u32 = tid;
    loop {
        if (r >= p.rows) { break; }
        localSum = localSum + row_stats_buf[r * p.stride + p.slot];
        r = r + 256u;
    }
    sdata[tid] = localSum;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = sdata[tid] + sdata[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    if (tid == 0u) {
        loss_out_buf[0] = sdata[0] / f32(p.rows);
    }
}
"u8);

    internal static string WgslKdAccumulateComponents => s_wgslKdAccumulateComponents ??= WgslComponentLayout + GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> row_stats_buf : array<f32>;
@group(0) @binding(1) var<storage, read_write> acc_buf : array<f32>;
struct Params { rows : u32, compOffset : u32, pad0 : u32, pad1 : u32 };
@group(0) @binding(2) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;
var<workgroup> counts : array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_id) lid : vec3<u32>) {
    let tid : u32 = lid.x;
    var slot : u32 = 0u;
    loop {
        if (slot >= KD_COUNT) { break; }
        let isCount = slot == KD_ROWS || slot == KD_LABELED_ROWS;
        var count = 0u;
        var localSum : f32 = 0.0;
        var r : u32 = tid;
        loop {
            if (r >= p.rows) { break; }
            let value = row_stats_buf[p.compOffset + r * KD_COUNT + slot];
            if (isCount) { count += u32(value); } else { localSum += value; }
            r = r + 256u;
        }
        sdata[tid] = localSum;
        counts[tid] = count;
        workgroupBarrier();
        var st : u32 = 128u;
        loop {
            if (st == 0u) { break; }
            if (tid < st) {
                if (isCount) { counts[tid] += counts[tid + st]; } else { sdata[tid] += sdata[tid + st]; }
            }
            workgroupBarrier();
            st = st >> 1u;
        }
        if (tid == 0u) {
            if (isCount) {
                let n = counts[0];
                let overflow = n > KD_MAX_EXACT_COUNT || acc_buf[slot] > f32(KD_MAX_EXACT_COUNT - n);
                // A runtime bitcast preserves the overflow marker under WGSL constant evaluation.
                var nanBits : u32 = 0x7fc00000u;
                acc_buf[slot] = select(acc_buf[slot] + f32(n), bitcast<f32>(nanBits), overflow);
            } else { acc_buf[slot] += sdata[0]; }
        }
        workgroupBarrier();
        slot = slot + 1u;
    }
}
"u8);

    internal static string WgslKdFullFwdDense => s_wgslKdFullFwdDense ??= WgslComponentLayout + GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> student_buf : array<f32>;
@group(0) @binding(1) var<storage, read> teacher_buf : array<f32>;
@group(0) @binding(2) var<storage, read> dense_targets_buf : array<f32>;
@group(0) @binding(3) var<storage, read_write> row_stats_buf : array<f32>;
struct Params {
    rows : u32,
    cols : u32,
    invTemp : f32,
    tempSq : f32,
    alphaVal : f32,
    softWeight : f32,
    hasLabels : u32,
    compOffset : u32,
};
@group(0) @binding(4) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;
var<workgroup> wg_invalid : u32;

fn aidn_kd_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

fn aidn_kd_nonfinite(v : f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u;
}

fn aidn_kd_max(a : f32, b : f32) -> f32 {
    if (aidn_kd_isnan(a)) { return a; }
    if (aidn_kd_isnan(b)) { return b; }
    return select(a, b, b > a);
}

fn aidn_kd_reduce_sum(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = sdata[tid] + sdata[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

fn aidn_kd_reduce_max(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + st]);
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) numWg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    if (p.rows == 0u || p.cols == 0u) { return; }
    let tid : u32 = lid.x;
    var negInfBits : u32 = 0xff800000u;
    let negInf : f32 = bitcast<f32>(negInfBits);
    var qnanBits : u32 = 0x7fc00000u;
    let qnan : f32 = bitcast<f32>(qnanBits);

    var row : u32 = wg.x;
    loop {
        if (row >= p.rows) { break; }
        let baseIdx : u32 = row * p.cols;
        let st : u32 = row * 6u;
        var lmaxS : f32 = negInf;
        var lmaxT : f32 = negInf;
        var c : u32 = tid;
        loop {
            if (c >= p.cols) { break; }
            lmaxS = aidn_kd_max(lmaxS, student_buf[baseIdx + c]);
            lmaxT = aidn_kd_max(lmaxT, teacher_buf[baseIdx + c]);
            c = c + 256u;
        }
        let maxS : f32 = aidn_kd_reduce_max(lmaxS, tid);
        let maxT : f32 = aidn_kd_reduce_max(lmaxT, tid);
        if (tid == 0u) {
            wg_invalid = select(0u, 1u, aidn_kd_nonfinite(maxS) || aidn_kd_nonfinite(maxT));
        }
        if (workgroupUniformLoad(&wg_invalid) != 0u) {
            if (tid == 0u) {
                var sIdx : u32 = 0u;
                loop {
                    if (sIdx >= 6u) { break; }
                    row_stats_buf[st + sIdx] = qnan;
                    sIdx = sIdx + 1u;
                }
                if (p.compOffset > 0u) {
                    let cb : u32 = p.compOffset + row * KD_COUNT;
                    row_stats_buf[cb + KD_SOFT_KL] = qnan;
                    row_stats_buf[cb + KD_HARD_CE] = select(0.0, qnan, p.hasLabels != 0u);
                    row_stats_buf[cb + KD_ENTROPY] = qnan;
                    row_stats_buf[cb + KD_AGREEMENT] = qnan;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = select(0.0, 1.0, p.hasLabels != 0u);
                }
            }
            workgroupBarrier();
            row = row + numWg.x;
            continue;
        }

        var lsumST : f32 = 0.0;
        var lsumTT : f32 = 0.0;
        var lsumS1 : f32 = 0.0;
        c = tid;
        loop {
            if (c >= p.cols) { break; }
            let zs : f32 = student_buf[baseIdx + c];
            lsumST = lsumST + exp((zs - maxS) * p.invTemp);
            lsumTT = lsumTT + exp((teacher_buf[baseIdx + c] - maxT) * p.invTemp);
            if (p.hasLabels != 0u) {
                lsumS1 = lsumS1 + exp(zs - maxS);
            }
            c = c + 256u;
        }
        let logSumST : f32 = log(aidn_kd_reduce_sum(lsumST, tid));
        let logSumTT : f32 = log(aidn_kd_reduce_sum(lsumTT, tid));
        var logSumS1 : f32 = 0.0;
        if (p.hasLabels != 0u) {
            logSumS1 = log(aidn_kd_reduce_sum(lsumS1, tid));
        }

        var lkl : f32 = 0.0;
        var lent : f32 = 0.0;
        var lagree : f32 = 0.0;
        var lhard : f32 = 0.0;
        c = tid;
        loop {
            if (c >= p.cols) { break; }
            let zs : f32 = student_buf[baseIdx + c];
            let u : f32 = (teacher_buf[baseIdx + c] - maxT) * p.invTemp - logSumTT;
            let pT : f32 = exp(u);
            if (p.compOffset > 0u) {
                if (pT > 0.0) { lent = lent - pT * u; }
                if (student_buf[baseIdx + c] == maxS && teacher_buf[baseIdx + c] == maxT) { lagree = 1.0; }
            }
            if (pT > 0.0) {
                let v : f32 = (zs - maxS) * p.invTemp - logSumST;
                lkl = lkl + pT * (u - v);
            }
            if (p.hasLabels != 0u) {
                let tv : f32 = dense_targets_buf[baseIdx + c];
                if (aidn_kd_isnan(tv) || tv > 0.0 || tv < 0.0) {
                    lhard = lhard - tv * ((zs - maxS) - logSumS1);
                }
            }
            c = c + 256u;
        }
        let klRow : f32 = aidn_kd_reduce_sum(lkl, tid);
        var entRow : f32 = 0.0;
        var agreeRow : f32 = 0.0;
        if (p.compOffset > 0u) {
            entRow = aidn_kd_reduce_sum(lent, tid);
            agreeRow = aidn_kd_reduce_max(lagree, tid);
        }
        var hardRow : f32 = 0.0;
        if (p.hasLabels != 0u) {
            hardRow = aidn_kd_reduce_sum(lhard, tid);
        }
        if (tid == 0u) {
            row_stats_buf[st] = maxS;
            row_stats_buf[st + 1u] = logSumST;
            row_stats_buf[st + 2u] = maxT;
            row_stats_buf[st + 3u] = logSumTT;
            row_stats_buf[st + 4u] = logSumS1;
            row_stats_buf[st + 5u] = p.softWeight * (klRow * p.tempSq) + p.alphaVal * hardRow;
            if (p.compOffset > 0u) {
                let cb : u32 = p.compOffset + row * KD_COUNT;
                row_stats_buf[cb + KD_SOFT_KL] = klRow * p.tempSq;
                row_stats_buf[cb + KD_HARD_CE] = select(0.0, hardRow, p.hasLabels != 0u);
                row_stats_buf[cb + KD_ENTROPY] = entRow;
                row_stats_buf[cb + KD_AGREEMENT] = agreeRow;
                row_stats_buf[cb + KD_ROWS] = 1.0;
                row_stats_buf[cb + KD_LABELED_ROWS] = select(0.0, 1.0, p.hasLabels != 0u);
            }
        }
        workgroupBarrier();
        row = row + numWg.x;
    }
}
"u8);

    internal static string WgslKdFullFwdIndex => s_wgslKdFullFwdIndex ??= WgslComponentLayout + GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> student_buf : array<f32>;
@group(0) @binding(1) var<storage, read> teacher_buf : array<f32>;
@group(0) @binding(2) var<storage, read> target_idx_buf : array<i32>;
@group(0) @binding(3) var<storage, read_write> row_stats_buf : array<f32>;
struct Params {
    rows : u32,
    cols : u32,
    invTemp : f32,
    tempSq : f32,
    alphaVal : f32,
    softWeight : f32,
    compOffset : u32,
    pad1 : u32,
};
@group(0) @binding(4) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;
var<workgroup> wg_invalid : u32;

fn aidn_kd_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

fn aidn_kd_nonfinite(v : f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u;
}

fn aidn_kd_max(a : f32, b : f32) -> f32 {
    if (aidn_kd_isnan(a)) { return a; }
    if (aidn_kd_isnan(b)) { return b; }
    return select(a, b, b > a);
}

fn aidn_kd_reduce_sum(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = sdata[tid] + sdata[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

fn aidn_kd_reduce_max(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + st]);
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) numWg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    if (p.rows == 0u || p.cols == 0u) { return; }
    let tid : u32 = lid.x;
    var negInfBits : u32 = 0xff800000u;
    let negInf : f32 = bitcast<f32>(negInfBits);
    var qnanBits : u32 = 0x7fc00000u;
    let qnan : f32 = bitcast<f32>(qnanBits);

    var row : u32 = wg.x;
    loop {
        if (row >= p.rows) { break; }
        let baseIdx : u32 = row * p.cols;
        let st : u32 = row * 6u;
        var lmaxS : f32 = negInf;
        var lmaxT : f32 = negInf;
        var c : u32 = tid;
        loop {
            if (c >= p.cols) { break; }
            lmaxS = aidn_kd_max(lmaxS, student_buf[baseIdx + c]);
            lmaxT = aidn_kd_max(lmaxT, teacher_buf[baseIdx + c]);
            c = c + 256u;
        }
        let maxS : f32 = aidn_kd_reduce_max(lmaxS, tid);
        let maxT : f32 = aidn_kd_reduce_max(lmaxT, tid);
        if (tid == 0u) {
            wg_invalid = select(0u, 1u, aidn_kd_nonfinite(maxS) || aidn_kd_nonfinite(maxT));
        }
        if (workgroupUniformLoad(&wg_invalid) != 0u) {
            if (tid == 0u) {
                var sIdx : u32 = 0u;
                loop {
                    if (sIdx >= 6u) { break; }
                    row_stats_buf[st + sIdx] = qnan;
                    sIdx = sIdx + 1u;
                }
                if (p.compOffset > 0u) {
                    let cb : u32 = p.compOffset + row * KD_COUNT;
                    row_stats_buf[cb + KD_SOFT_KL] = qnan;
                    row_stats_buf[cb + KD_HARD_CE] = select(0.0, qnan, u32(target_idx_buf[row]) < p.cols);
                    row_stats_buf[cb + KD_ENTROPY] = qnan;
                    row_stats_buf[cb + KD_AGREEMENT] = qnan;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = select(0.0, 1.0, u32(target_idx_buf[row]) < p.cols);
                }
            }
            workgroupBarrier();
            row = row + numWg.x;
            continue;
        }

        var lsumST : f32 = 0.0;
        var lsumTT : f32 = 0.0;
        var lsumS1 : f32 = 0.0;
        c = tid;
        loop {
            if (c >= p.cols) { break; }
            let zs : f32 = student_buf[baseIdx + c];
            lsumST = lsumST + exp((zs - maxS) * p.invTemp);
            lsumTT = lsumTT + exp((teacher_buf[baseIdx + c] - maxT) * p.invTemp);
            lsumS1 = lsumS1 + exp(zs - maxS);
            c = c + 256u;
        }
        let logSumST : f32 = log(aidn_kd_reduce_sum(lsumST, tid));
        let logSumTT : f32 = log(aidn_kd_reduce_sum(lsumTT, tid));
        let logSumS1 : f32 = log(aidn_kd_reduce_sum(lsumS1, tid));

        var lkl : f32 = 0.0;
        var lent : f32 = 0.0;
        var lagree : f32 = 0.0;
        c = tid;
        loop {
            if (c >= p.cols) { break; }
            let u : f32 = (teacher_buf[baseIdx + c] - maxT) * p.invTemp - logSumTT;
            let pT : f32 = exp(u);
            if (p.compOffset > 0u) {
                if (pT > 0.0) { lent = lent - pT * u; }
                if (student_buf[baseIdx + c] == maxS && teacher_buf[baseIdx + c] == maxT) { lagree = 1.0; }
            }
            if (pT > 0.0) {
                let v : f32 = (student_buf[baseIdx + c] - maxS) * p.invTemp - logSumST;
                lkl = lkl + pT * (u - v);
            }
            c = c + 256u;
        }
        let klRow : f32 = aidn_kd_reduce_sum(lkl, tid);
        var entRow : f32 = 0.0;
        var agreeRow : f32 = 0.0;
        if (p.compOffset > 0u) {
            entRow = aidn_kd_reduce_sum(lent, tid);
            agreeRow = aidn_kd_reduce_max(lagree, tid);
        }
        if (tid == 0u) {
            let y : i32 = target_idx_buf[row];
            var hardRow : f32 = 0.0;
            if (y >= 0i && u32(y) < p.cols) {
                hardRow = -((student_buf[baseIdx + u32(y)] - maxS) - logSumS1);
            }
            row_stats_buf[st] = maxS;
            row_stats_buf[st + 1u] = logSumST;
            row_stats_buf[st + 2u] = maxT;
            row_stats_buf[st + 3u] = logSumTT;
            row_stats_buf[st + 4u] = logSumS1;
            row_stats_buf[st + 5u] = p.softWeight * (klRow * p.tempSq) + p.alphaVal * hardRow;
            if (p.compOffset > 0u) {
                let cb : u32 = p.compOffset + row * KD_COUNT;
                row_stats_buf[cb + KD_SOFT_KL] = klRow * p.tempSq;
                row_stats_buf[cb + KD_HARD_CE] = hardRow;
                row_stats_buf[cb + KD_ENTROPY] = entRow;
                row_stats_buf[cb + KD_AGREEMENT] = agreeRow;
                row_stats_buf[cb + KD_ROWS] = 1.0;
                row_stats_buf[cb + KD_LABELED_ROWS] = select(0.0, 1.0, u32(target_idx_buf[row]) < p.cols);
            }
        }
        workgroupBarrier();
        row = row + numWg.x;
    }
}
"u8);

    internal static string WgslKdFullBwdDense => s_wgslKdFullBwdDense ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> student_buf : array<f32>;
@group(0) @binding(1) var<storage, read> teacher_buf : array<f32>;
@group(0) @binding(2) var<storage, read> dense_targets_buf : array<f32>;
@group(0) @binding(3) var<storage, read> row_stats_buf : array<f32>;
@group(0) @binding(4) var<storage, read> grad_out_buf : array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_student_buf : array<f32>;
struct Params {
    rows : u32,
    cols : u32,
    tempVal : f32,
    invTemp : f32,
    alphaVal : f32,
    softWeight : f32,
    hasLabels : u32,
    addFlag : u32,
};
@group(0) @binding(6) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;
var<workgroup> wg_invalid : u32;

fn aidn_kd_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

fn aidn_kd_reduce_sum(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = sdata[tid] + sdata[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) numWg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    if (p.rows == 0u || p.cols == 0u) { return; }
    let tid : u32 = lid.x;
    let upstream : f32 = grad_out_buf[0] / f32(p.rows);
    let softScale : f32 = upstream * p.softWeight * p.tempVal;
    let hardScale : f32 = upstream * p.alphaVal;
    var qnanBits : u32 = 0x7fc00000u;
    let qnan : f32 = bitcast<f32>(qnanBits);

    var row : u32 = wg.x;
    loop {
        if (row >= p.rows) { break; }
        let baseIdx : u32 = row * p.cols;
        let st : u32 = row * 6u;
        let maxS : f32 = row_stats_buf[st];
        let logSumST : f32 = row_stats_buf[st + 1u];
        let maxT : f32 = row_stats_buf[st + 2u];
        let logSumTT : f32 = row_stats_buf[st + 3u];
        let logSumS1 : f32 = row_stats_buf[st + 4u];

        if (tid == 0u) {
            wg_invalid = select(0u, 1u, aidn_kd_isnan(maxS) || aidn_kd_isnan(maxT) || aidn_kd_isnan(upstream));
        }
        if (workgroupUniformLoad(&wg_invalid) != 0u) {
            var cn : u32 = tid;
            loop {
                if (cn >= p.cols) { break; }
                grad_student_buf[baseIdx + cn] = qnan;
                cn = cn + 256u;
            }
            workgroupBarrier();
            row = row + numWg.x;
            continue;
        }

        var rowTargetSum : f32 = 0.0;
        if (p.hasLabels != 0u) {
            var lts : f32 = 0.0;
            var c0 : u32 = tid;
            loop {
                if (c0 >= p.cols) { break; }
                lts = lts + dense_targets_buf[baseIdx + c0];
                c0 = c0 + 256u;
            }
            rowTargetSum = aidn_kd_reduce_sum(lts, tid);
        }

        var c : u32 = tid;
        loop {
            if (c >= p.cols) { break; }
            let zs : f32 = student_buf[baseIdx + c];
            let pST : f32 = exp((zs - maxS) * p.invTemp - logSumST);
            let pTT : f32 = exp((teacher_buf[baseIdx + c] - maxT) * p.invTemp - logSumTT);
            var g : f32 = softScale * (pST - pTT);
            if (p.hasLabels != 0u) {
                let pS1 : f32 = exp((zs - maxS) - logSumS1);
                g = g + hardScale * (rowTargetSum * pS1 - dense_targets_buf[baseIdx + c]);
            }
            if (p.addFlag != 0u) {
                grad_student_buf[baseIdx + c] = grad_student_buf[baseIdx + c] + g;
            } else {
                grad_student_buf[baseIdx + c] = g;
            }
            c = c + 256u;
        }
        row = row + numWg.x;
    }
}
"u8);

    internal static string WgslKdFullBwdIndex => s_wgslKdFullBwdIndex ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> student_buf : array<f32>;
@group(0) @binding(1) var<storage, read> teacher_buf : array<f32>;
@group(0) @binding(2) var<storage, read> target_idx_buf : array<i32>;
@group(0) @binding(3) var<storage, read> row_stats_buf : array<f32>;
@group(0) @binding(4) var<storage, read> grad_out_buf : array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_student_buf : array<f32>;
struct Params {
    rows : u32,
    cols : u32,
    tempVal : f32,
    invTemp : f32,
    alphaVal : f32,
    softWeight : f32,
    addFlag : u32,
    pad0 : u32,
};
@group(0) @binding(6) var<uniform> p : Params;

fn aidn_kd_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) numWg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    if (p.rows == 0u || p.cols == 0u) { return; }
    let tid : u32 = lid.x;
    let upstream : f32 = grad_out_buf[0] / f32(p.rows);
    let softScale : f32 = upstream * p.softWeight * p.tempVal;
    let hardScale : f32 = upstream * p.alphaVal;
    var qnanBits : u32 = 0x7fc00000u;
    let qnan : f32 = bitcast<f32>(qnanBits);

    var row : u32 = wg.x;
    loop {
        if (row >= p.rows) { break; }
        let baseIdx : u32 = row * p.cols;
        let st : u32 = row * 6u;
        let maxS : f32 = row_stats_buf[st];
        let logSumST : f32 = row_stats_buf[st + 1u];
        let maxT : f32 = row_stats_buf[st + 2u];
        let logSumTT : f32 = row_stats_buf[st + 3u];
        let logSumS1 : f32 = row_stats_buf[st + 4u];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(maxT) || aidn_kd_isnan(upstream)) {
            var cn : u32 = tid;
            loop {
                if (cn >= p.cols) { break; }
                grad_student_buf[baseIdx + cn] = qnan;
                cn = cn + 256u;
            }
            row = row + numWg.x;
            continue;
        }

        let y : i32 = target_idx_buf[row];
        let valid : bool = (y >= 0i) && (u32(y) < p.cols);
        var uy : u32 = 0u;
        if (valid) { uy = u32(y); }

        var c : u32 = tid;
        loop {
            if (c >= p.cols) { break; }
            let zs : f32 = student_buf[baseIdx + c];
            let pST : f32 = exp((zs - maxS) * p.invTemp - logSumST);
            let pTT : f32 = exp((teacher_buf[baseIdx + c] - maxT) * p.invTemp - logSumTT);
            var g : f32 = softScale * (pST - pTT);
            if (valid) {
                let pS1 : f32 = exp((zs - maxS) - logSumS1);
                g = g + hardScale * (pS1 - select(0.0, 1.0, c == uy));
            }
            if (p.addFlag != 0u) {
                grad_student_buf[baseIdx + c] = grad_student_buf[baseIdx + c] + g;
            } else {
                grad_student_buf[baseIdx + c] = g;
            }
            c = c + 256u;
        }
        row = row + numWg.x;
    }
}
"u8);

    internal static string WgslKdSparseFwdDense => s_wgslKdSparseFwdDense ??= WgslComponentLayout + GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> student_buf : array<f32>;
@group(0) @binding(1) var<storage, read> top_probs_buf : array<f32>;
@group(0) @binding(2) var<storage, read> top_idx_buf : array<i32>;
@group(0) @binding(3) var<storage, read> dense_targets_buf : array<f32>;
@group(0) @binding(4) var<storage, read_write> row_stats_buf : array<f32>;
struct Params {
    rows : u32,
    cols : u32,
    kVal : u32,
    invTemp : f32,
    tempSq : f32,
    alphaVal : f32,
    softWeight : f32,
    hasLabels : u32,
    compOffset : u32,
    pad0 : u32,
    pad1 : u32,
    pad2 : u32,
};
@group(0) @binding(5) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;
var<workgroup> s_topIdx : array<i32, 256>;
var<workgroup> s_topProb : array<f32, 256>;
var<workgroup> s_bloom : array<u32, 64>;
var<workgroup> wg_invalid : u32;
var<workgroup> wg_need_exact : u32;
var<workgroup> wg_has_tail : u32;

fn aidn_kd_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

fn aidn_kd_isneginf(v : f32) -> bool {
    return bitcast<u32>(v) == 0xff800000u;
}

fn aidn_kd_nonfinite(v : f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u;
}

fn aidn_kd_max(a : f32, b : f32) -> f32 {
    if (aidn_kd_isnan(a)) { return a; }
    if (aidn_kd_isnan(b)) { return b; }
    return select(a, b, b > a);
}

fn aidn_kd_reduce_sum(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = sdata[tid] + sdata[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

fn aidn_kd_reduce_max(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + st]);
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) numWg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    if (p.rows == 0u || p.cols == 0u || p.kVal == 0u) { return; }
    let tid : u32 = lid.x;
    var negInfBits : u32 = 0xff800000u;
    let negInf : f32 = bitcast<f32>(negInfBits);
    var qnanBits : u32 = 0x7fc00000u;
    let qnan : f32 = bitcast<f32>(qnanBits);

    var row : u32 = wg.x;
    loop {
        if (row >= p.rows) { break; }
        let baseIdx : u32 = row * p.cols;
        let kBase : u32 = row * p.kVal;
        let st : u32 = row * 8u;

        var j0 : u32 = tid;
        loop {
            if (j0 >= p.kVal) { break; }
            s_topIdx[j0] = top_idx_buf[kBase + j0];
            s_topProb[j0] = top_probs_buf[kBase + j0];
            j0 = j0 + 256u;
        }
        workgroupBarrier();

        var lmaxS : f32 = negInf;
        var c : u32 = tid;
        loop {
            if (c >= p.cols) { break; }
            lmaxS = aidn_kd_max(lmaxS, student_buf[baseIdx + c]);
            c = c + 256u;
        }
        let maxS : f32 = aidn_kd_reduce_max(lmaxS, tid);
        if (tid == 0u) {
            wg_invalid = select(0u, 1u, aidn_kd_nonfinite(maxS));
        }
        if (workgroupUniformLoad(&wg_invalid) != 0u) {
            if (tid == 0u) {
                var sIdx : u32 = 0u;
                loop {
                    if (sIdx >= 8u) { break; }
                    row_stats_buf[st + sIdx] = qnan;
                    sIdx = sIdx + 1u;
                }
                if (p.compOffset > 0u) {
                    let cb : u32 = p.compOffset + row * KD_COUNT;
                    row_stats_buf[cb + KD_SOFT_KL] = qnan;
                    row_stats_buf[cb + KD_HARD_CE] = select(0.0, qnan, p.hasLabels != 0u);
                    row_stats_buf[cb + KD_ENTROPY] = qnan;
                    row_stats_buf[cb + KD_AGREEMENT] = qnan;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = select(0.0, 1.0, p.hasLabels != 0u);
                }
            }
            workgroupBarrier();
            row = row + numWg.x;
            continue;
        }

        var lsumST : f32 = 0.0;
        var lsumS1 : f32 = 0.0;
        c = tid;
        loop {
            if (c >= p.cols) { break; }
            let zs : f32 = student_buf[baseIdx + c];
            lsumST = lsumST + exp((zs - maxS) * p.invTemp);
            if (p.hasLabels != 0u) {
                lsumS1 = lsumS1 + exp(zs - maxS);
            }
            c = c + 256u;
        }
        let logSumST : f32 = log(aidn_kd_reduce_sum(lsumST, tid));
        var logSumS1 : f32 = 0.0;
        if (p.hasLabels != 0u) {
            logSumS1 = log(aidn_kd_reduce_sum(lsumS1, tid));
        }

        var lmT : f32 = 0.0;
        var lsTop : f32 = 0.0;
        var ltopKl : f32 = 0.0;
        var lent : f32 = 0.0;
        var j : u32 = tid;
        loop {
            if (j >= p.kVal) { break; }
            let idx : i32 = s_topIdx[j];
            let q : f32 = s_topProb[j];
            if (idx >= 0i && u32(idx) < p.cols) {
                var isFirst : bool = true;
                var m : u32 = 0u;
                loop {
                    if (m >= j) { break; }
                    if (s_topIdx[m] == idx) { isFirst = false; break; }
                    m = m + 1u;
                }
                let stuLog : f32 = (student_buf[baseIdx + u32(idx)] - maxS) * p.invTemp - logSumST;
                lmT = lmT + q;
                if (isFirst) { lsTop = lsTop + exp(stuLog); }
                if (aidn_kd_isnan(q)) {
                    ltopKl = qnan;
                    lent = qnan;
                } else if (q > 0.0) {
                    ltopKl = ltopKl + q * (log(q) - stuLog);
                }
                if (p.compOffset > 0u && q > 0.0) { lent = lent - q * log(q); }
            }
            j = j + 256u;
        }
        let mTeacher : f32 = aidn_kd_reduce_sum(lmT, tid);
        let sTop : f32 = aidn_kd_reduce_sum(lsTop, tid);
        var rowKl : f32 = aidn_kd_reduce_sum(ltopKl, tid);
        var entRow : f32 = 0.0;
        if (p.compOffset > 0u) {
            entRow = aidn_kd_reduce_sum(lent, tid);
        }

        var qTail : f32 = 0.0;
        var logSTail : f32 = negInf;
        if (p.kVal < p.cols) {
            if (aidn_kd_isnan(mTeacher)) {
                qTail = qnan;
            } else {
                qTail = max(0.0, 1.0 - mTeacher);
            }
            let fastTail : f32 = 1.0 - sTop;
            if (tid == 0u) {
                wg_need_exact = select(0u, 1u, !(fastTail > 0.01));
            }
            if (workgroupUniformLoad(&wg_need_exact) == 0u) {
                logSTail = log(fastTail);
            } else {
                if (tid < 64u) {
                    s_bloom[tid] = 0u;
                }
                workgroupBarrier();
                if (tid == 0u) {
                    var jb : u32 = 0u;
                    loop {
                        if (jb >= p.kVal) { break; }
                        let bIdx : i32 = s_topIdx[jb];
                        if (bIdx >= 0i && u32(bIdx) < p.cols) {
                            let h : u32 = (u32(bIdx) * 2654435761u) >> 21u;
                            s_bloom[h >> 5u] = s_bloom[h >> 5u] | (1u << (h & 31u));
                        }
                        jb = jb + 1u;
                    }
                }
                workgroupBarrier();

                var lmaxTail : f32 = negInf;
                c = tid;
                loop {
                    if (c >= p.cols) { break; }
                    let h : u32 = (c * 2654435761u) >> 21u;
                    var isTop : bool = false;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                        var jt : u32 = 0u;
                        loop {
                            if (jt >= p.kVal) { break; }
                            if (s_topIdx[jt] == i32(c)) {
                                isTop = true;
                                break;
                            }
                            jt = jt + 1u;
                        }
                    }
                    if (!isTop) {
                        lmaxTail = aidn_kd_max(lmaxTail, (student_buf[baseIdx + c] - maxS) * p.invTemp - logSumST);
                    }
                    c = c + 256u;
                }
                let maxTailLog : f32 = aidn_kd_reduce_max(lmaxTail, tid);
                if (tid == 0u) {
                    wg_has_tail = select(0u, 1u, !aidn_kd_isneginf(maxTailLog) && !aidn_kd_isnan(maxTailLog));
                }
                if (workgroupUniformLoad(&wg_has_tail) != 0u) {
                    var ltailSum : f32 = 0.0;
                    c = tid;
                    loop {
                        if (c >= p.cols) { break; }
                        let h : u32 = (c * 2654435761u) >> 21u;
                        var isTop : bool = false;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                            var jt : u32 = 0u;
                            loop {
                                if (jt >= p.kVal) { break; }
                                if (s_topIdx[jt] == i32(c)) {
                                    isTop = true;
                                    break;
                                }
                                jt = jt + 1u;
                            }
                        }
                        if (!isTop) {
                            let l : f32 = (student_buf[baseIdx + c] - maxS) * p.invTemp - logSumST;
                            ltailSum = ltailSum + exp(l - maxTailLog);
                        }
                        c = c + 256u;
                    }
                    logSTail = maxTailLog + log(aidn_kd_reduce_sum(ltailSum, tid));
                } else if (aidn_kd_isnan(maxTailLog)) {
                    logSTail = qnan;
                }
            }
            if (aidn_kd_isnan(qTail)) {
                rowKl = qnan;
            } else if (qTail > 0.0) {
                rowKl = rowKl + qTail * (log(qTail) - logSTail);
            }
            if (qTail > 0.0) { entRow = entRow - qTail * log(qTail); }
        }

        var hardRow : f32 = 0.0;
        if (p.hasLabels != 0u) {
            var lhard : f32 = 0.0;
            c = tid;
            loop {
                if (c >= p.cols) { break; }
                let tv : f32 = dense_targets_buf[baseIdx + c];
                if (aidn_kd_isnan(tv) || tv > 0.0 || tv < 0.0) {
                    lhard = lhard - tv * ((student_buf[baseIdx + c] - maxS) - logSumS1);
                }
                c = c + 256u;
            }
            hardRow = aidn_kd_reduce_sum(lhard, tid);
        }

        if (tid == 0u) {
            row_stats_buf[st] = maxS;
            row_stats_buf[st + 1u] = logSumST;
            row_stats_buf[st + 2u] = logSumS1;
            row_stats_buf[st + 3u] = mTeacher;
            row_stats_buf[st + 4u] = qTail;
            row_stats_buf[st + 5u] = logSTail;
            row_stats_buf[st + 6u] = p.softWeight * (rowKl * p.tempSq) + p.alphaVal * hardRow;
            row_stats_buf[st + 7u] = 0.0;
            if (p.compOffset > 0u) {
                var topIdx : i32 = -1i;
                var topQ : f32 = 0.0;
                var tj : u32 = 0u;
                loop {
                    if (tj >= p.kVal) { break; }
                    let idx : i32 = s_topIdx[tj];
                    let q : f32 = s_topProb[tj];
                    if (idx >= 0i && u32(idx) < p.cols && (topIdx < 0i || q > topQ)) { topIdx = idx; topQ = q; }
                    tj = tj + 1u;
                }
                var agreeRow : f32 = 0.0;
                if (topIdx >= 0i && student_buf[baseIdx + u32(topIdx)] == maxS) { agreeRow = 1.0; }
                if (p.compOffset > 0u) {
                    let cb : u32 = p.compOffset + row * KD_COUNT;
                    row_stats_buf[cb + KD_SOFT_KL] = rowKl * p.tempSq;
                    row_stats_buf[cb + KD_HARD_CE] = select(0.0, hardRow, p.hasLabels != 0u);
                    row_stats_buf[cb + KD_ENTROPY] = entRow;
                    row_stats_buf[cb + KD_AGREEMENT] = agreeRow;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = select(0.0, 1.0, p.hasLabels != 0u);
                }
            }
        }
        workgroupBarrier();
        row = row + numWg.x;
    }
}
"u8);

    internal static string WgslKdSparseFwdIndex => s_wgslKdSparseFwdIndex ??= WgslComponentLayout + GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> student_buf : array<f32>;
@group(0) @binding(1) var<storage, read> top_probs_buf : array<f32>;
@group(0) @binding(2) var<storage, read> top_idx_buf : array<i32>;
@group(0) @binding(3) var<storage, read> target_idx_buf : array<i32>;
@group(0) @binding(4) var<storage, read_write> row_stats_buf : array<f32>;
struct Params {
    rows : u32,
    cols : u32,
    kVal : u32,
    invTemp : f32,
    tempSq : f32,
    alphaVal : f32,
    softWeight : f32,
    compOffset : u32,
};
@group(0) @binding(5) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;
var<workgroup> s_topIdx : array<i32, 256>;
var<workgroup> s_topProb : array<f32, 256>;
var<workgroup> s_bloom : array<u32, 64>;
var<workgroup> wg_invalid : u32;
var<workgroup> wg_need_exact : u32;
var<workgroup> wg_has_tail : u32;

fn aidn_kd_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

fn aidn_kd_isneginf(v : f32) -> bool {
    return bitcast<u32>(v) == 0xff800000u;
}

fn aidn_kd_nonfinite(v : f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u;
}

fn aidn_kd_max(a : f32, b : f32) -> f32 {
    if (aidn_kd_isnan(a)) { return a; }
    if (aidn_kd_isnan(b)) { return b; }
    return select(a, b, b > a);
}

fn aidn_kd_reduce_sum(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = sdata[tid] + sdata[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

fn aidn_kd_reduce_max(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + st]);
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) numWg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    if (p.rows == 0u || p.cols == 0u || p.kVal == 0u) { return; }
    let tid : u32 = lid.x;
    var negInfBits : u32 = 0xff800000u;
    let negInf : f32 = bitcast<f32>(negInfBits);
    var qnanBits : u32 = 0x7fc00000u;
    let qnan : f32 = bitcast<f32>(qnanBits);

    var row : u32 = wg.x;
    loop {
        if (row >= p.rows) { break; }
        let baseIdx : u32 = row * p.cols;
        let kBase : u32 = row * p.kVal;
        let st : u32 = row * 8u;

        var j0 : u32 = tid;
        loop {
            if (j0 >= p.kVal) { break; }
            s_topIdx[j0] = top_idx_buf[kBase + j0];
            s_topProb[j0] = top_probs_buf[kBase + j0];
            j0 = j0 + 256u;
        }
        workgroupBarrier();

        var lmaxS : f32 = negInf;
        var c : u32 = tid;
        loop {
            if (c >= p.cols) { break; }
            lmaxS = aidn_kd_max(lmaxS, student_buf[baseIdx + c]);
            c = c + 256u;
        }
        let maxS : f32 = aidn_kd_reduce_max(lmaxS, tid);
        if (tid == 0u) {
            wg_invalid = select(0u, 1u, aidn_kd_nonfinite(maxS));
        }
        if (workgroupUniformLoad(&wg_invalid) != 0u) {
            if (tid == 0u) {
                var sIdx : u32 = 0u;
                loop {
                    if (sIdx >= 8u) { break; }
                    row_stats_buf[st + sIdx] = qnan;
                    sIdx = sIdx + 1u;
                }
                if (p.compOffset > 0u) {
                    let cb : u32 = p.compOffset + row * KD_COUNT;
                    row_stats_buf[cb + KD_SOFT_KL] = qnan;
                    row_stats_buf[cb + KD_HARD_CE] = select(0.0, qnan, u32(target_idx_buf[row]) < p.cols);
                    row_stats_buf[cb + KD_ENTROPY] = qnan;
                    row_stats_buf[cb + KD_AGREEMENT] = qnan;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = select(0.0, 1.0, u32(target_idx_buf[row]) < p.cols);
                }
            }
            workgroupBarrier();
            row = row + numWg.x;
            continue;
        }

        var lsumST : f32 = 0.0;
        var lsumS1 : f32 = 0.0;
        c = tid;
        loop {
            if (c >= p.cols) { break; }
            let zs : f32 = student_buf[baseIdx + c];
            lsumST = lsumST + exp((zs - maxS) * p.invTemp);
            lsumS1 = lsumS1 + exp(zs - maxS);
            c = c + 256u;
        }
        let logSumST : f32 = log(aidn_kd_reduce_sum(lsumST, tid));
        let logSumS1 : f32 = log(aidn_kd_reduce_sum(lsumS1, tid));

        var lmT : f32 = 0.0;
        var lsTop : f32 = 0.0;
        var ltopKl : f32 = 0.0;
        var lent : f32 = 0.0;
        var j : u32 = tid;
        loop {
            if (j >= p.kVal) { break; }
            let idx : i32 = s_topIdx[j];
            let q : f32 = s_topProb[j];
            if (idx >= 0i && u32(idx) < p.cols) {
                var isFirst : bool = true;
                var m : u32 = 0u;
                loop {
                    if (m >= j) { break; }
                    if (s_topIdx[m] == idx) { isFirst = false; break; }
                    m = m + 1u;
                }
                let stuLog : f32 = (student_buf[baseIdx + u32(idx)] - maxS) * p.invTemp - logSumST;
                lmT = lmT + q;
                if (isFirst) { lsTop = lsTop + exp(stuLog); }
                if (aidn_kd_isnan(q)) {
                    ltopKl = qnan;
                    lent = qnan;
                } else if (q > 0.0) {
                    ltopKl = ltopKl + q * (log(q) - stuLog);
                }
                if (p.compOffset > 0u && q > 0.0) { lent = lent - q * log(q); }
            }
            j = j + 256u;
        }
        let mTeacher : f32 = aidn_kd_reduce_sum(lmT, tid);
        let sTop : f32 = aidn_kd_reduce_sum(lsTop, tid);
        var rowKl : f32 = aidn_kd_reduce_sum(ltopKl, tid);
        var entRow : f32 = 0.0;
        if (p.compOffset > 0u) {
            entRow = aidn_kd_reduce_sum(lent, tid);
        }

        var qTail : f32 = 0.0;
        var logSTail : f32 = negInf;
        if (p.kVal < p.cols) {
            if (aidn_kd_isnan(mTeacher)) {
                qTail = qnan;
            } else {
                qTail = max(0.0, 1.0 - mTeacher);
            }
            let fastTail : f32 = 1.0 - sTop;
            if (tid == 0u) {
                wg_need_exact = select(0u, 1u, !(fastTail > 0.01));
            }
            if (workgroupUniformLoad(&wg_need_exact) == 0u) {
                logSTail = log(fastTail);
            } else {
                if (tid < 64u) {
                    s_bloom[tid] = 0u;
                }
                workgroupBarrier();
                if (tid == 0u) {
                    var jb : u32 = 0u;
                    loop {
                        if (jb >= p.kVal) { break; }
                        let bIdx : i32 = s_topIdx[jb];
                        if (bIdx >= 0i && u32(bIdx) < p.cols) {
                            let h : u32 = (u32(bIdx) * 2654435761u) >> 21u;
                            s_bloom[h >> 5u] = s_bloom[h >> 5u] | (1u << (h & 31u));
                        }
                        jb = jb + 1u;
                    }
                }
                workgroupBarrier();

                var lmaxTail : f32 = negInf;
                c = tid;
                loop {
                    if (c >= p.cols) { break; }
                    let h : u32 = (c * 2654435761u) >> 21u;
                    var isTop : bool = false;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                        var jt : u32 = 0u;
                        loop {
                            if (jt >= p.kVal) { break; }
                            if (s_topIdx[jt] == i32(c)) {
                                isTop = true;
                                break;
                            }
                            jt = jt + 1u;
                        }
                    }
                    if (!isTop) {
                        lmaxTail = aidn_kd_max(lmaxTail, (student_buf[baseIdx + c] - maxS) * p.invTemp - logSumST);
                    }
                    c = c + 256u;
                }
                let maxTailLog : f32 = aidn_kd_reduce_max(lmaxTail, tid);
                if (tid == 0u) {
                    wg_has_tail = select(0u, 1u, !aidn_kd_isneginf(maxTailLog) && !aidn_kd_isnan(maxTailLog));
                }
                if (workgroupUniformLoad(&wg_has_tail) != 0u) {
                    var ltailSum : f32 = 0.0;
                    c = tid;
                    loop {
                        if (c >= p.cols) { break; }
                        let h : u32 = (c * 2654435761u) >> 21u;
                        var isTop : bool = false;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                            var jt : u32 = 0u;
                            loop {
                                if (jt >= p.kVal) { break; }
                                if (s_topIdx[jt] == i32(c)) {
                                    isTop = true;
                                    break;
                                }
                                jt = jt + 1u;
                            }
                        }
                        if (!isTop) {
                            let l : f32 = (student_buf[baseIdx + c] - maxS) * p.invTemp - logSumST;
                            ltailSum = ltailSum + exp(l - maxTailLog);
                        }
                        c = c + 256u;
                    }
                    logSTail = maxTailLog + log(aidn_kd_reduce_sum(ltailSum, tid));
                } else if (aidn_kd_isnan(maxTailLog)) {
                    logSTail = qnan;
                }
            }
            if (aidn_kd_isnan(qTail)) {
                rowKl = qnan;
            } else if (qTail > 0.0) {
                rowKl = rowKl + qTail * (log(qTail) - logSTail);
            }
            if (qTail > 0.0) { entRow = entRow - qTail * log(qTail); }
        }

        if (tid == 0u) {
            let y : i32 = target_idx_buf[row];
            var hardRow : f32 = 0.0;
            if (y >= 0i && u32(y) < p.cols) {
                hardRow = -((student_buf[baseIdx + u32(y)] - maxS) - logSumS1);
            }
            row_stats_buf[st] = maxS;
            row_stats_buf[st + 1u] = logSumST;
            row_stats_buf[st + 2u] = logSumS1;
            row_stats_buf[st + 3u] = mTeacher;
            row_stats_buf[st + 4u] = qTail;
            row_stats_buf[st + 5u] = logSTail;
            row_stats_buf[st + 6u] = p.softWeight * (rowKl * p.tempSq) + p.alphaVal * hardRow;
            row_stats_buf[st + 7u] = 0.0;
            if (p.compOffset > 0u) {
                var topIdx : i32 = -1i;
                var topQ : f32 = 0.0;
                var tj : u32 = 0u;
                loop {
                    if (tj >= p.kVal) { break; }
                    let idx : i32 = s_topIdx[tj];
                    let q : f32 = s_topProb[tj];
                    if (idx >= 0i && u32(idx) < p.cols && (topIdx < 0i || q > topQ)) { topIdx = idx; topQ = q; }
                    tj = tj + 1u;
                }
                var agreeRow : f32 = 0.0;
                if (topIdx >= 0i && student_buf[baseIdx + u32(topIdx)] == maxS) { agreeRow = 1.0; }
                if (p.compOffset > 0u) {
                    let cb : u32 = p.compOffset + row * KD_COUNT;
                    row_stats_buf[cb + KD_SOFT_KL] = rowKl * p.tempSq;
                    row_stats_buf[cb + KD_HARD_CE] = hardRow;
                    row_stats_buf[cb + KD_ENTROPY] = entRow;
                    row_stats_buf[cb + KD_AGREEMENT] = agreeRow;
                    row_stats_buf[cb + KD_ROWS] = 1.0;
                    row_stats_buf[cb + KD_LABELED_ROWS] = select(0.0, 1.0, u32(target_idx_buf[row]) < p.cols);
                }
            }
        }
        workgroupBarrier();
        row = row + numWg.x;
    }
}
"u8);

    internal static string WgslKdSparseBwdDense => s_wgslKdSparseBwdDense ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> student_buf : array<f32>;
@group(0) @binding(1) var<storage, read> top_probs_buf : array<f32>;
@group(0) @binding(2) var<storage, read> top_idx_buf : array<i32>;
@group(0) @binding(3) var<storage, read> dense_targets_buf : array<f32>;
@group(0) @binding(4) var<storage, read> row_stats_buf : array<f32>;
@group(0) @binding(5) var<storage, read> grad_out_buf : array<f32>;
@group(0) @binding(6) var<storage, read_write> grad_student_buf : array<f32>;
struct Params {
    rows : u32,
    cols : u32,
    kVal : u32,
    tempVal : f32,
    invTemp : f32,
    alphaVal : f32,
    softWeight : f32,
    hasLabels : u32,
    addFlag : u32,
    pad0 : u32,
    pad1 : u32,
    pad2 : u32,
};
@group(0) @binding(7) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;
var<workgroup> s_topIdx : array<i32, 256>;
var<workgroup> s_topProb : array<f32, 256>;
var<workgroup> s_prevDst : array<f32, 256>;
var<workgroup> wg_invalid : u32;

fn aidn_kd_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

fn aidn_kd_isneginf(v : f32) -> bool {
    return bitcast<u32>(v) == 0xff800000u;
}

fn aidn_kd_reduce_sum(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = sdata[tid] + sdata[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) numWg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    if (p.rows == 0u || p.cols == 0u || p.kVal == 0u) { return; }
    let tid : u32 = lid.x;
    let upstream : f32 = grad_out_buf[0] / f32(p.rows);
    let softScale : f32 = upstream * p.softWeight * p.tempVal;
    let hardScale : f32 = upstream * p.alphaVal;
    var qnanBits : u32 = 0x7fc00000u;
    let qnan : f32 = bitcast<f32>(qnanBits);

    var row : u32 = wg.x;
    loop {
        if (row >= p.rows) { break; }
        let baseIdx : u32 = row * p.cols;
        let kBase : u32 = row * p.kVal;
        let st : u32 = row * 8u;

        let maxS : f32 = row_stats_buf[st];
        let logSumST : f32 = row_stats_buf[st + 1u];
        let logSumS1 : f32 = row_stats_buf[st + 2u];
        let mTeacher : f32 = row_stats_buf[st + 3u];
        let qTail : f32 = row_stats_buf[st + 4u];
        let logSTail : f32 = row_stats_buf[st + 5u];

        if (tid == 0u) {
            wg_invalid = select(0u, 1u, aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream));
        }
        if (workgroupUniformLoad(&wg_invalid) != 0u) {
            var cn : u32 = tid;
            loop {
                if (cn >= p.cols) { break; }
                grad_student_buf[baseIdx + cn] = qnan;
                cn = cn + 256u;
            }
            storageBarrier();
            workgroupBarrier();
            row = row + numWg.x;
            continue;
        }

        var j0 : u32 = tid;
        loop {
            if (j0 >= p.kVal) { break; }
            let idx : i32 = top_idx_buf[kBase + j0];
            s_topIdx[j0] = idx;
            s_topProb[j0] = top_probs_buf[kBase + j0];
            var prevVal : f32 = 0.0;
            if (p.addFlag != 0u && idx >= 0i && u32(idx) < p.cols) {
                prevVal = grad_student_buf[baseIdx + u32(idx)];
            }
            s_prevDst[j0] = prevVal;
            j0 = j0 + 256u;
        }
        storageBarrier();
        workgroupBarrier();

        let totalMass : f32 = select(mTeacher + qTail, mTeacher, p.kVal == p.cols);
        let hasActiveTail : bool = (p.kVal < p.cols) && (qTail > 0.0) && !aidn_kd_isneginf(logSTail);

        var rowTargetSum : f32 = 0.0;
        if (p.hasLabels != 0u) {
            var lts : f32 = 0.0;
            var c0 : u32 = tid;
            loop {
                if (c0 >= p.cols) { break; }
                lts = lts + dense_targets_buf[baseIdx + c0];
                c0 = c0 + 256u;
            }
            rowTargetSum = aidn_kd_reduce_sum(lts, tid);
        }

        var c : u32 = tid;
        loop {
            if (c >= p.cols) { break; }
            let zs : f32 = student_buf[baseIdx + c];
            let l : f32 = (zs - maxS) * p.invTemp - logSumST;
            let pST : f32 = exp(l);
            var tailTarget : f32 = 0.0;
            if (hasActiveTail) {
                tailTarget = qTail * exp(min(l - logSTail, 2.0));
            }
            var g : f32 = softScale * (totalMass * pST - tailTarget);
            if (p.hasLabels != 0u) {
                let pS1 : f32 = exp((zs - maxS) - logSumS1);
                g = g + hardScale * (rowTargetSum * pS1 - dense_targets_buf[baseIdx + c]);
            }
            if (p.addFlag != 0u) {
                grad_student_buf[baseIdx + c] = grad_student_buf[baseIdx + c] + g;
            } else {
                grad_student_buf[baseIdx + c] = g;
            }
            c = c + 256u;
        }
        storageBarrier();
        workgroupBarrier();

        var j : u32 = tid;
        loop {
            if (j >= p.kVal) { break; }
            let ci : i32 = s_topIdx[j];
            if (ci >= 0i && u32(ci) < p.cols) {
                var isFirst : bool = true;
                var qSum : f32 = s_topProb[j];
                var m : u32 = 0u;
                loop {
                    if (m >= p.kVal) { break; }
                    if (s_topIdx[m] == ci) {
                        if (m < j) { isFirst = false; break; }
                        if (m > j) { qSum = qSum + s_topProb[m]; }
                    }
                    m = m + 1u;
                }
                if (isFirst) {
                    let cu : u32 = u32(ci);
                    let zs : f32 = student_buf[baseIdx + cu];
                    let pST : f32 = exp((zs - maxS) * p.invTemp - logSumST);
                    var g : f32 = softScale * (totalMass * pST - qSum);
                    if (p.hasLabels != 0u) {
                        let pS1 : f32 = exp((zs - maxS) - logSumS1);
                        g = g + hardScale * (rowTargetSum * pS1 - dense_targets_buf[baseIdx + cu]);
                    }
                    grad_student_buf[baseIdx + cu] = s_prevDst[j] + g;
                }
            }
            j = j + 256u;
        }
        storageBarrier();
        workgroupBarrier();
        row = row + numWg.x;
    }
}
"u8);

    internal static string WgslKdSparseBwdIndex => s_wgslKdSparseBwdIndex ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> student_buf : array<f32>;
@group(0) @binding(1) var<storage, read> top_probs_buf : array<f32>;
@group(0) @binding(2) var<storage, read> top_idx_buf : array<i32>;
@group(0) @binding(3) var<storage, read> target_idx_buf : array<i32>;
@group(0) @binding(4) var<storage, read> row_stats_buf : array<f32>;
@group(0) @binding(5) var<storage, read> grad_out_buf : array<f32>;
@group(0) @binding(6) var<storage, read_write> grad_student_buf : array<f32>;
struct Params {
    rows : u32,
    cols : u32,
    kVal : u32,
    tempVal : f32,
    invTemp : f32,
    alphaVal : f32,
    softWeight : f32,
    addFlag : u32,
};
@group(0) @binding(7) var<uniform> p : Params;

var<workgroup> s_topIdx : array<i32, 256>;
var<workgroup> s_topProb : array<f32, 256>;
var<workgroup> s_prevDst : array<f32, 256>;
var<workgroup> wg_invalid : u32;

fn aidn_kd_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

fn aidn_kd_isneginf(v : f32) -> bool {
    return bitcast<u32>(v) == 0xff800000u;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) numWg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    if (p.rows == 0u || p.cols == 0u || p.kVal == 0u) { return; }
    let tid : u32 = lid.x;
    let upstream : f32 = grad_out_buf[0] / f32(p.rows);
    let softScale : f32 = upstream * p.softWeight * p.tempVal;
    let hardScale : f32 = upstream * p.alphaVal;
    var qnanBits : u32 = 0x7fc00000u;
    let qnan : f32 = bitcast<f32>(qnanBits);

    var row : u32 = wg.x;
    loop {
        if (row >= p.rows) { break; }
        let baseIdx : u32 = row * p.cols;
        let kBase : u32 = row * p.kVal;
        let st : u32 = row * 8u;

        let maxS : f32 = row_stats_buf[st];
        let logSumST : f32 = row_stats_buf[st + 1u];
        let logSumS1 : f32 = row_stats_buf[st + 2u];
        let mTeacher : f32 = row_stats_buf[st + 3u];
        let qTail : f32 = row_stats_buf[st + 4u];
        let logSTail : f32 = row_stats_buf[st + 5u];

        if (tid == 0u) {
            wg_invalid = select(0u, 1u, aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream));
        }
        if (workgroupUniformLoad(&wg_invalid) != 0u) {
            var cn : u32 = tid;
            loop {
                if (cn >= p.cols) { break; }
                grad_student_buf[baseIdx + cn] = qnan;
                cn = cn + 256u;
            }
            storageBarrier();
            workgroupBarrier();
            row = row + numWg.x;
            continue;
        }

        var j0 : u32 = tid;
        loop {
            if (j0 >= p.kVal) { break; }
            let idx : i32 = top_idx_buf[kBase + j0];
            s_topIdx[j0] = idx;
            s_topProb[j0] = top_probs_buf[kBase + j0];
            var prevVal : f32 = 0.0;
            if (p.addFlag != 0u && idx >= 0i && u32(idx) < p.cols) {
                prevVal = grad_student_buf[baseIdx + u32(idx)];
            }
            s_prevDst[j0] = prevVal;
            j0 = j0 + 256u;
        }
        storageBarrier();
        workgroupBarrier();

        let totalMass : f32 = select(mTeacher + qTail, mTeacher, p.kVal == p.cols);
        let hasActiveTail : bool = (p.kVal < p.cols) && (qTail > 0.0) && !aidn_kd_isneginf(logSTail);
        let y : i32 = target_idx_buf[row];
        let valid : bool = (y >= 0i) && (u32(y) < p.cols);
        var uy : u32 = 0u;
        if (valid) { uy = u32(y); }

        var c : u32 = tid;
        loop {
            if (c >= p.cols) { break; }
            let zs : f32 = student_buf[baseIdx + c];
            let l : f32 = (zs - maxS) * p.invTemp - logSumST;
            let pST : f32 = exp(l);
            var tailTarget : f32 = 0.0;
            if (hasActiveTail) {
                tailTarget = qTail * exp(min(l - logSTail, 2.0));
            }
            var g : f32 = softScale * (totalMass * pST - tailTarget);
            if (valid) {
                let pS1 : f32 = exp((zs - maxS) - logSumS1);
                g = g + hardScale * (pS1 - select(0.0, 1.0, c == uy));
            }
            if (p.addFlag != 0u) {
                grad_student_buf[baseIdx + c] = grad_student_buf[baseIdx + c] + g;
            } else {
                grad_student_buf[baseIdx + c] = g;
            }
            c = c + 256u;
        }
        storageBarrier();
        workgroupBarrier();

        var j : u32 = tid;
        loop {
            if (j >= p.kVal) { break; }
            let ci : i32 = s_topIdx[j];
            if (ci >= 0i && u32(ci) < p.cols) {
                var isFirst : bool = true;
                var qSum : f32 = s_topProb[j];
                var m : u32 = 0u;
                loop {
                    if (m >= p.kVal) { break; }
                    if (s_topIdx[m] == ci) {
                        if (m < j) { isFirst = false; break; }
                        if (m > j) { qSum = qSum + s_topProb[m]; }
                    }
                    m = m + 1u;
                }
                if (isFirst) {
                    let cu : u32 = u32(ci);
                    let zs : f32 = student_buf[baseIdx + cu];
                    let pST : f32 = exp((zs - maxS) * p.invTemp - logSumST);
                    var g : f32 = softScale * (totalMass * pST - qSum);
                    if (valid) {
                        let pS1 : f32 = exp((zs - maxS) - logSumS1);
                        g = g + hardScale * (pS1 - select(0.0, 1.0, cu == uy));
                    }
                    grad_student_buf[baseIdx + cu] = s_prevDst[j] + g;
                }
            }
            j = j + 256u;
        }
        storageBarrier();
        workgroupBarrier();
        row = row + numWg.x;
    }
}
"u8);

    internal static string WgslKdTempSoftmaxTopK => s_wgslKdTempSoftmaxTopK ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> logits_buf : array<f32>;
@group(0) @binding(1) var<storage, read_write> top_probs_buf : array<f32>;
@group(0) @binding(2) var<storage, read_write> top_idx_buf : array<i32>;
struct Params {
    rows : u32,
    cols : u32,
    kVal : u32,
    invTemp : f32,
};
@group(0) @binding(3) var<uniform> p : Params;

var<workgroup> sdata : array<f32, 256>;
var<workgroup> s_val : array<f32, 256>;
var<workgroup> s_idx : array<i32, 256>;
var<workgroup> wg_invalid : u32;

fn aidn_kd_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

fn aidn_kd_nonfinite(v : f32) -> bool {
    return (bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u;
}

fn aidn_kd_max(a : f32, b : f32) -> f32 {
    if (aidn_kd_isnan(a)) { return a; }
    if (aidn_kd_isnan(b)) { return b; }
    return select(a, b, b > a);
}

fn aidn_kd_reduce_sum(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = sdata[tid] + sdata[tid + st];
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

fn aidn_kd_reduce_max(val : f32, tid : u32) -> f32 {
    sdata[tid] = val;
    workgroupBarrier();
    var st : u32 = 128u;
    loop {
        if (st == 0u) { break; }
        if (tid < st) {
            sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + st]);
        }
        workgroupBarrier();
        st = st >> 1u;
    }
    let res : f32 = sdata[0];
    workgroupBarrier();
    return res;
}

fn aidn_kd_topk_before(va : f32, ia : i32, vb : f32, ib : i32) -> bool {
    if (ia < 0i) { return false; }
    if (ib < 0i) { return true; }
    let na : bool = aidn_kd_isnan(va);
    let nb : bool = aidn_kd_isnan(vb);
    if (na != nb) { return na; }
    if (!na) {
        if (va > vb) { return true; }
        if (va < vb) { return false; }
    }
    return ia < ib;
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wg : vec3<u32>,
    @builtin(num_workgroups) numWg : vec3<u32>,
    @builtin(local_invocation_id) lid : vec3<u32>
) {
    if (p.rows == 0u || p.cols == 0u || p.kVal == 0u) { return; }
    let tid : u32 = lid.x;
    var negInfBits : u32 = 0xff800000u;
    let negInf : f32 = bitcast<f32>(negInfBits);
    var qnanBits : u32 = 0x7fc00000u;
    let qnan : f32 = bitcast<f32>(qnanBits);

    var row : u32 = wg.x;
    loop {
        if (row >= p.rows) { break; }
        let baseIdx : u32 = row * p.cols;
        var myVal : array<f32, 8>;
        var myIdx : array<i32, 8>;
        var myCount : i32 = 0i;
        var myTotal : i32 = 0i;
        var lmax : f32 = negInf;

        var c : u32 = tid;
        loop {
            if (c >= p.cols) { break; }
            let v : f32 = logits_buf[baseIdx + c];
            let ci : i32 = i32(c);
            lmax = aidn_kd_max(lmax, v);
            myTotal = myTotal + 1i;
            if (myCount < 8i || aidn_kd_topk_before(v, ci, myVal[7], myIdx[7])) {
                var pos : i32 = myCount;
                var j : i32 = 0i;
                loop {
                    if (j >= myCount) { break; }
                    if (aidn_kd_topk_before(v, ci, myVal[j], myIdx[j])) { pos = j; break; }
                    j = j + 1i;
                }
                if (pos < 8i) {
                    let last : i32 = select(7i, myCount, myCount < 8i);
                    var m : i32 = last;
                    loop {
                        if (m <= pos) { break; }
                        myVal[m] = myVal[m - 1i];
                        myIdx[m] = myIdx[m - 1i];
                        m = m - 1i;
                    }
                    myVal[pos] = v;
                    myIdx[pos] = ci;
                    if (myCount < 8i) { myCount = myCount + 1i; }
                }
            }
            c = c + 256u;
        }

        let maxZ : f32 = aidn_kd_reduce_max(lmax, tid);
        if (tid == 0u) {
            wg_invalid = select(0u, 1u, aidn_kd_nonfinite(maxZ));
        }
        var logSum : f32 = qnan;
        if (workgroupUniformLoad(&wg_invalid) == 0u) {
            var lsum : f32 = 0.0;
            c = tid;
            loop {
                if (c >= p.cols) { break; }
                lsum = lsum + exp((logits_buf[baseIdx + c] - maxZ) * p.invTemp);
                c = c + 256u;
            }
            logSum = log(aidn_kd_reduce_sum(lsum, tid));
        }

        var head : i32 = 0i;
        var popped : i32 = 0i;
        let outBase : u32 = row * p.kVal;

        var step : u32 = 0u;
        loop {
            if (step >= p.kVal) { break; }
            if (head < myCount) {
                s_val[tid] = myVal[head];
                s_idx[tid] = myIdx[head];
            } else {
                s_val[tid] = negInf;
                s_idx[tid] = -1i;
            }
            workgroupBarrier();

            var st : u32 = 128u;
            loop {
                if (st == 0u) { break; }
                if (tid < st) {
                    let bv : f32 = s_val[tid + st];
                    let bi : i32 = s_idx[tid + st];
                    if (aidn_kd_topk_before(bv, bi, s_val[tid], s_idx[tid])) {
                        s_val[tid] = bv;
                        s_idx[tid] = bi;
                    }
                }
                workgroupBarrier();
                st = st >> 1u;
            }

            let winVal : f32 = s_val[0];
            let winIdx : i32 = s_idx[0];
            if (tid == 0u) {
                top_idx_buf[outBase + step] = winIdx;
                if (aidn_kd_isnan(winVal) || aidn_kd_isnan(logSum)) {
                    top_probs_buf[outBase + step] = qnan;
                } else {
                    top_probs_buf[outBase + step] = exp((winVal - maxZ) * p.invTemp - logSum);
                }
            }
            workgroupBarrier();

            if (head < myCount && myIdx[head] == winIdx) {
                head = head + 1i;
                popped = popped + 1i;
                if (head == myCount && popped < myTotal) {
                    head = 0i;
                    myCount = 0i;
                    c = tid;
                    loop {
                        if (c >= p.cols) { break; }
                        let v : f32 = logits_buf[baseIdx + c];
                        let ci : i32 = i32(c);
                        if (aidn_kd_topk_before(winVal, winIdx, v, ci)) {
                            if (myCount < 8i || aidn_kd_topk_before(v, ci, myVal[7], myIdx[7])) {
                                var pos : i32 = myCount;
                                var j : i32 = 0i;
                                loop {
                                    if (j >= myCount) { break; }
                                    if (aidn_kd_topk_before(v, ci, myVal[j], myIdx[j])) { pos = j; break; }
                                    j = j + 1i;
                                }
                                if (pos < 8i) {
                                    let last : i32 = select(7i, myCount, myCount < 8i);
                                    var m : i32 = last;
                                    loop {
                                        if (m <= pos) { break; }
                                        myVal[m] = myVal[m - 1i];
                                        myIdx[m] = myIdx[m - 1i];
                                        m = m - 1i;
                                    }
                                    myVal[pos] = v;
                                    myIdx[pos] = ci;
                                    if (myCount < 8i) { myCount = myCount + 1i; }
                                }
                            }
                        }
                        c = c + 256u;
                    }
                }
            }
            step = step + 1u;
        }
        row = row + numWg.x;
    }
}
"u8);

    // Gradient of the sparse Top-K + tail-bucket KL with respect to the teacher's Top-K probabilities:
    // dKL/dq_j = (log q_j + 1 - log p_j) - (log q_tail + 1 - log p_tail), scaled by upstream * softWeight * T^2.
    // One invocation per (row, slot) in a grid-stride loop; the row statistics come from the sparse forward.
    internal static string WgslKdSparseBwdTeacher => s_wgslKdSparseBwdTeacher ??= GeneratedKernelUtf8.Decode(@"
@group(0) @binding(0) var<storage, read> student_buf : array<f32>;
@group(0) @binding(1) var<storage, read> top_probs_buf : array<f32>;
@group(0) @binding(2) var<storage, read> top_idx_buf : array<i32>;
@group(0) @binding(3) var<storage, read> row_stats_buf : array<f32>;
@group(0) @binding(4) var<storage, read> grad_out_buf : array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_top_probs_buf : array<f32>;
struct Params {
    rows : u32,
    cols : u32,
    kVal : u32,
    invTemp : f32,
    softWeightTempSq : f32,
    addFlag : u32,
    pad0 : u32,
    pad1 : u32,
};
@group(0) @binding(6) var<uniform> p : Params;

fn aidn_kd_isnan(v : f32) -> bool {
    let bits : u32 = bitcast<u32>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

// a + b with a non-finite operand resolved by bits (WGSL leaves a non-finite runtime sum indeterminate): NaN if either
// is NaN or they are opposite infinities, otherwise the infinity; ordinary addition for two finite values.
fn aidn_kd_add(a : f32, b : f32) -> f32 {
    let ab : u32 = bitcast<u32>(a);
    let bb : u32 = bitcast<u32>(b);
    let aInf : bool = (ab & 0x7fffffffu) == 0x7f800000u;
    let bInf : bool = (bb & 0x7fffffffu) == 0x7f800000u;
    var bits : u32 = 0x7fc00000u;
    if (aidn_kd_isnan(a) || aidn_kd_isnan(b)) {
        return bitcast<f32>(bits);
    }
    if (aInf && bInf) {
        if (ab == bb) { bits = ab; }
        return bitcast<f32>(bits);
    }
    if (aInf) { bits = ab; return bitcast<f32>(bits); }
    if (bInf) { bits = bb; return bitcast<f32>(bits); }
    return a + b;
}

@compute @workgroup_size(256)
fn main(
    @builtin(global_invocation_id) gid : vec3<u32>,
    @builtin(num_workgroups) numWg : vec3<u32>
) {
    if (p.rows == 0u || p.cols == 0u || p.kVal == 0u) { return; }
    let upstream : f32 = grad_out_buf[0] / f32(p.rows);
    let scale : f32 = upstream * p.softWeightTempSq;
    var qnanBits : u32 = 0x7fc00000u;
    let qnan : f32 = bitcast<f32>(qnanBits);
    let total : u32 = p.rows * p.kVal;
    let stride : u32 = numWg.x * 256u;
    var i : u32 = gid.x;
    loop {
        if (i >= total) { break; }
        let row : u32 = i / p.kVal;
        let st : u32 = row * 8u;
        let maxS : f32 = row_stats_buf[st];
        let logSumST : f32 = row_stats_buf[st + 1u];
        let mTeacher : f32 = row_stats_buf[st + 3u];
        let qTail : f32 = row_stats_buf[st + 4u];
        let logSTail : f32 = row_stats_buf[st + 5u];
        var g : f32 = 0.0;
        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream)) {
            g = qnan;
        } else {
            var tailTerm : f32 = 0.0;
            // A student tail with no mass saves logSTail = -inf: classified by its bits, never subtracted (WGSL leaves a
            // non-finite runtime intermediate indeterminate). The CPU's tail term is then +inf, so its gradient is
            // scale * -inf.
            var tailInf : bool = false;
            if (p.kVal < p.cols && mTeacher < 1.0 && qTail > 0.0) {
                if (bitcast<u32>(logSTail) == 0xff800000u) {
                    tailInf = true;
                } else {
                    tailTerm = log(qTail) + 1.0 - logSTail;
                }
            }
            let q : f32 = top_probs_buf[i];
            let idx : i32 = top_idx_buf[i];
            var topTerm : f32 = 0.0;
            // A selected class with no student mass (logit -inf) makes the CPU's top term +inf; it is classified by its
            // bits too. With both infinite the CPU computes +inf - +inf, NaN.
            var topInf : bool = false;
            if (q > 0.0 && idx >= 0 && u32(idx) < p.cols) {
                let z : f32 = student_buf[row * p.cols + u32(idx)];
                if (bitcast<u32>(z) == 0xff800000u) {
                    topInf = true;
                } else {
                    let logP : f32 = (z - maxS) * p.invTemp - logSumST;
                    topTerm = log(q) + 1.0 - logP;
                }
            }
            if (topInf || tailInf) {
                // scale * (+inf) for the top term, scale * (-inf) for the tail term, NaN for both or a zero scale.
                var infBits : u32 = 0x7fc00000u;
                if (!(topInf && tailInf)) {
                    let positive : bool = (scale > 0.0) == topInf;
                    if (scale != 0.0) { infBits = select(0xff800000u, 0x7f800000u, positive); }
                }
                g = bitcast<f32>(infBits);
            } else {
                g = scale * (topTerm - tailTerm);
            }
        }
        if (p.addFlag != 0u) {
            grad_top_probs_buf[i] = aidn_kd_add(grad_top_probs_buf[i], g);
        } else {
            grad_top_probs_buf[i] = g;
        }
        i = i + stride;
    }
}
"u8);

    private static int ComputeWebGpuKdWorkgroups(int rows)
        => Math.Min(4096, Math.Max(1, rows));

    private static bool IsInvalidWebGpuTemperature(float temperature)
        => float.IsNaN(temperature) || temperature <= 0f || float.IsInfinity(temperature);

    private bool ExceedsWebGpuKdStorageLimits(long totalElements, long secondaryElements)
    {
        if (totalElements > uint.MaxValue || secondaryElements > uint.MaxValue)
            return true;
        long maxBindingBytes = _device.Limits?.MaxStorageBufferBindingSize ?? (128L * 1024 * 1024);
        if (maxBindingBytes <= 0)
            maxBindingBytes = 128L * 1024 * 1024;
        long maxFloatElements = maxBindingBytes / sizeof(float);
        return totalElements > maxFloatElements || secondaryElements > maxFloatElements;
    }

    private static WebGpuBuffer[] ValidateWebGpuBuffers(IGpuBuffer[] buffers)
    {
        var wbufs = new WebGpuBuffer[buffers.Length];
        for (int i = 0; i < buffers.Length; i++)
        {
            if (buffers[i] is not WebGpuBuffer wb || !wb.IsValid)
                throw new ArgumentException($"Buffer at index {i} must be a valid WebGpuBuffer.", nameof(buffers));
            wbufs[i] = wb;
        }
        return wbufs;
    }

    private async Task DispatchGeneratedFusedPairAsync(
        string firstModuleName,
        string firstSource,
        IGpuBuffer[] firstBuffers,
        float[] firstUniformParams,
        int firstWorkgroupCount,
        string secondModuleName,
        string secondSource,
        IGpuBuffer[] secondBuffers,
        float[] secondUniformParams,
        int secondWorkgroupCount)
    {
        ThrowIfNotInitialized();
        var wbufs1 = ValidateWebGpuBuffers(firstBuffers);
        var wbufs2 = ValidateWebGpuBuffers(secondBuffers);
        int pipe1 = await GetOrCreatePipelineAsync(firstModuleName, firstSource, "main").ConfigureAwait(false);
        int pipe2 = await GetOrCreatePipelineAsync(secondModuleName, secondSource, "main").ConfigureAwait(false);
        using var uniformBuffer1 = new WebGpuBuffer(firstUniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup1 = new WebGpuBindGroup(pipe1, wbufs1);
        using var uniformBuffer2 = new WebGpuBuffer(secondUniformParams, WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindGroup2 = new WebGpuBindGroup(pipe2, wbufs2);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipe1, bindGroup1.BindGroupId, uniformBuffer1.BufferId, firstWorkgroupCount, 1, 1).ConfigureAwait(false);
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipe2, bindGroup2.BindGroupId, uniformBuffer2.BufferId, secondWorkgroupCount, 1, 1).ConfigureAwait(false);
        await WebGpuNativeBindings.SubmitAndWaitAsync().ConfigureAwait(false);
    }

    bool IKnowledgeDistillationBackend.TryDistillationLossForward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherLogits,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer lossOut,
        int rows,
        int cols,
        float temperature,
        float alpha,
        int componentOffset,
        IGpuBuffer? inlineAccumulator)
    {
        if (inlineAccumulator is not null) return false;
        if (rows <= 0 || cols <= 0 || IsInvalidWebGpuTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;

        int workgroups = ComputeWebGpuKdWorkgroups(rows);
        if (!CanLaunchGeneratedFused(4, workgroups) || !CanLaunchGeneratedFused(2, 1))
            return false;

        long total = (long)rows * cols;
        long statsElements = (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows;
        if (componentOffset < 0 || (componentOffset > 0 && componentOffset < statsElements))
            return false;
        if (componentOffset > 0)
            statsElements = (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows;
        if (ExceedsWebGpuKdStorageLimits(total, statsElements))
            return false;

        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        float[] reduceUniforms =
        {
            U32Bits(rows),
            U32Bits(KnowledgeDistillationKernelLimits.FullRowStatsStride),
            U32Bits(KnowledgeDistillationKernelLimits.FullRowLossSlot),
            0f
        };

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            DispatchGeneratedFusedPairAsync(
                "KdFullFwdIndex",
                WgslKdFullFwdIndex,
                new[] { studentLogits, teacherLogits, trueTargetIndices, rowStats },
                new[] { U32Bits(rows), U32Bits(cols), invTemp, tempSq, effAlpha, softWeight, U32Bits(componentOffset), 0f },
                workgroups,
                "KdReduceLossStrided",
                WgslKdReduceLossStrided,
                new[] { rowStats, lossOut },
                reduceUniforms,
                1).GetAwaiter().GetResult();
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        IGpuBuffer denseBuf = hasLabels && trueTargets is not null ? trueTargets : studentLogits;
        DispatchGeneratedFusedPairAsync(
            "KdFullFwdDense",
            WgslKdFullFwdDense,
            new[] { studentLogits, teacherLogits, denseBuf, rowStats },
            new[] { U32Bits(rows), U32Bits(cols), invTemp, tempSq, effAlpha, softWeight, U32Bits(hasLabels ? 1 : 0), U32Bits(componentOffset) },
            workgroups,
            "KdReduceLossStrided",
            WgslKdReduceLossStrided,
            new[] { rowStats, lossOut },
            reduceUniforms,
            1).GetAwaiter().GetResult();
        return true;
    }

    bool IKnowledgeDistillationBackend.TryAccumulateDistillationComponents(
        IGpuBuffer rowStats,
        int componentOffset,
        int rows,
        IGpuBuffer accumulator)
    {
        if (rows <= 0 || componentOffset <= 0 || !CanLaunchGeneratedFused(2, 1))
            return false;
        long statsElements = (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows;
        if (ExceedsWebGpuKdStorageLimits(statsElements, statsElements))
            return false;

        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(accumulator, KnowledgeDistillationKernelLimits.ComponentStride, nameof(accumulator));
        if (rowStats is not WebGpuBuffer stats || accumulator is not WebGpuBuffer acc || !stats.IsValid || !acc.IsValid)
            return false;
        EnqueueKdComponentSumsAsync(stats, acc, rows, componentOffset).GetAwaiter().GetResult();
        return true;
    }

    private async Task EnqueueKdComponentSumsAsync(WebGpuBuffer stats, WebGpuBuffer accumulator, int rows, int componentOffset)
    {
        int pipeline = await GetOrCreatePipelineAsync("KdAccumulateComponents", WgslKdAccumulateComponents, "main").ConfigureAwait(false);
        using var uniforms = new WebGpuBuffer(new[] { U32Bits(rows), U32Bits(componentOffset), 0f, 0f },
            WebGpuBufferUsage.Uniform | WebGpuBufferUsage.CopyDst);
        using var bindings = new WebGpuBindGroup(pipeline, new[] { stats, accumulator });
        // Dispatch submits to the queue before returning. Subsequent work and readbacks observe the queue order.
        await WebGpuNativeBindings.DispatchComputeWithUniformsAsync(
            pipeline, bindings.BindGroupId, uniforms.BufferId, 1, 1, 1).ConfigureAwait(false);
    }

    bool IKnowledgeDistillationBackend.TryDistillationLossBackward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherLogits,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradStudentLogits,
        int rows,
        int cols,
        float temperature,
        float alpha,
        bool add)
    {
        if (rows <= 0 || cols <= 0 || IsInvalidWebGpuTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;

        int workgroups = ComputeWebGpuKdWorkgroups(rows);
        if (!CanLaunchGeneratedFused(6, workgroups))
            return false;

        long total = (long)rows * cols;
        long statsElements = (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows;
        if (ExceedsWebGpuKdStorageLimits(total, statsElements))
            return false;

        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        float addBits = U32Bits(add ? 1 : 0);

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            DispatchGeneratedFusedAsync(
                "KdFullBwdIndex",
                WgslKdFullBwdIndex,
                new[] { studentLogits, teacherLogits, trueTargetIndices, rowStats, gradOutput, gradStudentLogits },
                new[] { U32Bits(rows), U32Bits(cols), temperature, invTemp, effAlpha, softWeight, addBits, 0f },
                workgroups).GetAwaiter().GetResult();
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        IGpuBuffer denseBuf = hasLabels && trueTargets is not null ? trueTargets : studentLogits;
        DispatchGeneratedFusedAsync(
            "KdFullBwdDense",
            WgslKdFullBwdDense,
            new[] { studentLogits, teacherLogits, denseBuf, rowStats, gradOutput, gradStudentLogits },
            new[] { U32Bits(rows), U32Bits(cols), temperature, invTemp, effAlpha, softWeight, U32Bits(hasLabels ? 1 : 0), addBits },
            workgroups).GetAwaiter().GetResult();
        return true;
    }

    bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossForward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer lossOut,
        int rows,
        int cols,
        int k,
        float temperature,
        float alpha,
        int componentOffset,
        IGpuBuffer? inlineAccumulator)
    {
        if (inlineAccumulator is not null) return false;
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || IsInvalidWebGpuTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }

        int workgroups = ComputeWebGpuKdWorkgroups(rows);
        if (!CanLaunchGeneratedFused(5, workgroups) || !CanLaunchGeneratedFused(2, 1))
            return false;

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        long statsElements = (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows;
        if (componentOffset < 0 || (componentOffset > 0 && componentOffset < statsElements))
            return false;
        if (componentOffset > 0)
            statsElements = (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows;
        if (ExceedsWebGpuKdStorageLimits(total, statsElements))
            return false;

        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        float[] reduceUniforms =
        {
            U32Bits(rows),
            U32Bits(KnowledgeDistillationKernelLimits.SparseRowStatsStride),
            U32Bits(KnowledgeDistillationKernelLimits.SparseRowLossSlot),
            0f
        };

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            DispatchGeneratedFusedPairAsync(
                "KdSparseFwdIndex",
                WgslKdSparseFwdIndex,
                new[] { studentLogits, teacherTopProbs, teacherTopIndices, trueTargetIndices, rowStats },
                new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), invTemp, tempSq, effAlpha, softWeight, U32Bits(componentOffset) },
                workgroups,
                "KdReduceLossStrided",
                WgslKdReduceLossStrided,
                new[] { rowStats, lossOut },
                reduceUniforms,
                1).GetAwaiter().GetResult();
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        IGpuBuffer denseBuf = hasLabels && trueTargets is not null ? trueTargets : studentLogits;
        DispatchGeneratedFusedPairAsync(
            "KdSparseFwdDense",
            WgslKdSparseFwdDense,
            new[] { studentLogits, teacherTopProbs, teacherTopIndices, denseBuf, rowStats },
            new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), invTemp, tempSq, effAlpha, softWeight, U32Bits(hasLabels ? 1 : 0), U32Bits(componentOffset), 0f, 0f, 0f },
            workgroups,
            "KdReduceLossStrided",
            WgslKdReduceLossStrided,
            new[] { rowStats, lossOut },
            reduceUniforms,
            1).GetAwaiter().GetResult();
        return true;
    }

    bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossBackward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradStudentLogits,
        int rows,
        int cols,
        int k,
        float temperature,
        float alpha,
        bool add)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || IsInvalidWebGpuTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }

        int workgroups = ComputeWebGpuKdWorkgroups(rows);
        if (!CanLaunchGeneratedFused(7, workgroups))
            return false;

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        long statsElements = (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows;
        if (ExceedsWebGpuKdStorageLimits(total, statsElements))
            return false;

        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        float addBits = U32Bits(add ? 1 : 0);

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            DispatchGeneratedFusedAsync(
                "KdSparseBwdIndex",
                WgslKdSparseBwdIndex,
                new[] { studentLogits, teacherTopProbs, teacherTopIndices, trueTargetIndices, rowStats, gradOutput, gradStudentLogits },
                new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), temperature, invTemp, effAlpha, softWeight, addBits },
                workgroups).GetAwaiter().GetResult();
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        IGpuBuffer denseBuf = hasLabels && trueTargets is not null ? trueTargets : studentLogits;
        DispatchGeneratedFusedAsync(
            "KdSparseBwdDense",
            WgslKdSparseBwdDense,
            new[] { studentLogits, teacherTopProbs, teacherTopIndices, denseBuf, rowStats, gradOutput, gradStudentLogits },
            new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), temperature, invTemp, effAlpha, softWeight, U32Bits(hasLabels ? 1 : 0), addBits, 0f, 0f, 0f },
            workgroups).GetAwaiter().GetResult();
        return true;
    }

    bool IKnowledgeDistillationBackend.TryTemperatureSoftmaxTopK(
        IGpuBuffer logits,
        IGpuBuffer topProbs,
        IGpuBuffer topIndices,
        int rows,
        int cols,
        int k,
        float temperature)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK || IsInvalidWebGpuTemperature(temperature))
            return false;

        int workgroups = ComputeWebGpuKdWorkgroups(rows);
        if (!CanLaunchGeneratedFused(3, workgroups))
            return false;

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        if (ExceedsWebGpuKdStorageLimits(total, topTotal))
            return false;

        GpuBufferCapacity.Require(logits, total, nameof(logits));
        GpuBufferCapacity.Require(topProbs, topTotal, nameof(topProbs));
        GpuBufferCapacity.Require(topIndices, topTotal, nameof(topIndices));

        DispatchGeneratedFusedAsync(
            "KdTempSoftmaxTopK",
            WgslKdTempSoftmaxTopK,
            new[] { logits, topProbs, topIndices },
            new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), 1f / temperature },
            workgroups).GetAwaiter().GetResult();
        return true;
    }

    /// <inheritdoc/>
    bool ISparseDistillationTeacherGradientBackend.TrySparseTopKDistillationTeacherGradient(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradTeacherTopProbs,
        int rows,
        int cols,
        int k,
        float temperature,
        float softWeight,
        bool add)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || IsInvalidWebGpuTemperature(temperature) || float.IsNaN(softWeight) || float.IsInfinity(softWeight))
        {
            return false;
        }

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        long statsElements = (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows;
        if (ExceedsWebGpuKdStorageLimits(total, Math.Max(topTotal, statsElements)))
            return false;
        int workgroups = (int)Math.Min(4096L, Math.Max(1L, (topTotal + 255L) / 256L));
        if (!CanLaunchGeneratedFused(6, workgroups))
            return false;

        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, statsElements, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradTeacherTopProbs, topTotal, nameof(gradTeacherTopProbs));

        DispatchGeneratedFusedAsync(
            "KdSparseBwdTeacher",
            WgslKdSparseBwdTeacher,
            new[] { studentLogits, teacherTopProbs, teacherTopIndices, rowStats, gradOutput, gradTeacherTopProbs },
            new[] { U32Bits(rows), U32Bits(cols), U32Bits(k), 1f / temperature, softWeight * temperature * temperature, U32Bits(add ? 1 : 0), 0f, 0f },
            workgroups).GetAwaiter().GetResult();
        return true;
    }
}
#endif
