// Copyright (c) CrowdTrainer LLC. All rights reserved.

#if NET7_0_OR_GREATER

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

/// <summary>
/// Vectorized vec4 WGSL fast-path kernels for LayerNorm, RMSNorm, SiLU/Swish, and AdamW
/// with alignment/tail guards. Kept internal to preserve public const API surface.
/// </summary>
internal static class WebGpuVec4Kernels
{
    public const string LayerNormVec4Source = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

struct Params {
    batch_size: u32,
    feature_size: u32,
    epsilon: f32,
}
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> shared_mean: f32;
var<workgroup> shared_var: f32;
var<workgroup> local_data: array<f32, 256>;

@compute @workgroup_size(256)
fn layer_norm_vec4(@builtin(global_invocation_id) gid: vec3<u32>,
                   @builtin(local_invocation_id) lid: vec3<u32>,
                   @builtin(workgroup_id) wid: vec3<u32>) {
    let batch_idx = wid.x + wid.y * 65535u;
    if (batch_idx >= params.batch_size) { return; }
    let local_idx = lid.x;
    let base = batch_idx * params.feature_size;
    let vec_count = params.feature_size / 4u;
    let tail_start = vec_count * 4u;

    var sum4: vec4<f32> = vec4<f32>(0.0);
    for (var i: u32 = local_idx; i < vec_count; i = i + 256u) {
        let off = base + i * 4u;
        sum4 = sum4 + vec4<f32>(input[off], input[off + 1u], input[off + 2u], input[off + 3u]);
    }
    var local_sum: f32 = sum4.x + sum4.y + sum4.z + sum4.w;
    for (var i: u32 = tail_start + local_idx; i < params.feature_size; i = i + 256u) {
        local_sum = local_sum + input[base + i];
    }
    local_data[local_idx] = local_sum;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride];
        }
        workgroupBarrier();
    }
    if (local_idx == 0u) {
        shared_mean = local_data[0] / f32(params.feature_size);
    }
    workgroupBarrier();

    let mean4 = vec4<f32>(shared_mean);
    var var4: vec4<f32> = vec4<f32>(0.0);
    for (var i: u32 = local_idx; i < vec_count; i = i + 256u) {
        let off = base + i * 4u;
        let d = vec4<f32>(input[off], input[off + 1u], input[off + 2u], input[off + 3u]) - mean4;
        var4 = var4 + d * d;
    }
    var local_var: f32 = var4.x + var4.y + var4.z + var4.w;
    for (var i: u32 = tail_start + local_idx; i < params.feature_size; i = i + 256u) {
        let diff = input[base + i] - shared_mean;
        local_var = local_var + diff * diff;
    }
    local_data[local_idx] = local_var;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride];
        }
        workgroupBarrier();
    }
    if (local_idx == 0u) {
        shared_var = local_data[0] / f32(params.feature_size);
    }
    workgroupBarrier();

    let inv_std = 1.0 / sqrt(shared_var + params.epsilon);
    let inv4 = vec4<f32>(inv_std);
    for (var i: u32 = local_idx; i < vec_count; i = i + 256u) {
        let idx4 = i * 4u;
        let off = base + idx4;
        let x4 = vec4<f32>(input[off], input[off + 1u], input[off + 2u], input[off + 3u]);
        let g4 = vec4<f32>(gamma[idx4], gamma[idx4 + 1u], gamma[idx4 + 2u], gamma[idx4 + 3u]);
        let b4 = vec4<f32>(beta[idx4], beta[idx4 + 1u], beta[idx4 + 2u], beta[idx4 + 3u]);
        let y4 = g4 * ((x4 - mean4) * inv4) + b4;
        output[off] = y4.x; output[off + 1u] = y4.y; output[off + 2u] = y4.z; output[off + 3u] = y4.w;
    }
    for (var i: u32 = tail_start + local_idx; i < params.feature_size; i = i + 256u) {
        output[base + i] = gamma[i] * ((input[base + i] - shared_mean) * inv_std) + beta[i];
    }
}
";

    public const string RmsNormVec4Source = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> save_rms: array<f32>;

struct Params {
    batch_size: u32,
    feature_size: u32,
    epsilon: f32,
}
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> shared_rms: f32;
var<workgroup> local_data: array<f32, 256>;

@compute @workgroup_size(256)
fn rms_norm_vec4(@builtin(global_invocation_id) gid: vec3<u32>,
                 @builtin(local_invocation_id) lid: vec3<u32>,
                 @builtin(workgroup_id) wid: vec3<u32>) {
    let batch_idx = wid.x;
    let local_idx = lid.x;
    let base = batch_idx * params.feature_size;
    let vec_count = params.feature_size / 4u;
    let tail_start = vec_count * 4u;

    var sum4: vec4<f32> = vec4<f32>(0.0);
    for (var i: u32 = local_idx; i < vec_count; i = i + 256u) {
        let off = base + i * 4u;
        let v4 = vec4<f32>(input[off], input[off + 1u], input[off + 2u], input[off + 3u]);
        sum4 = sum4 + v4 * v4;
    }
    var local_sum: f32 = sum4.x + sum4.y + sum4.z + sum4.w;
    for (var i: u32 = tail_start + local_idx; i < params.feature_size; i = i + 256u) {
        let v = input[base + i];
        local_sum = local_sum + v * v;
    }
    local_data[local_idx] = local_sum;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride];
        }
        workgroupBarrier();
    }
    if (local_idx == 0u) {
        let rms_val = sqrt(local_data[0] / f32(params.feature_size) + params.epsilon);
        shared_rms = 1.0 / rms_val;
        save_rms[batch_idx] = rms_val;
    }
    workgroupBarrier();

    let inv4 = vec4<f32>(shared_rms);
    for (var i: u32 = local_idx; i < vec_count; i = i + 256u) {
        let idx4 = i * 4u;
        let off = base + idx4;
        let x4 = vec4<f32>(input[off], input[off + 1u], input[off + 2u], input[off + 3u]);
        let g4 = vec4<f32>(gamma[idx4], gamma[idx4 + 1u], gamma[idx4 + 2u], gamma[idx4 + 3u]);
        let y4 = g4 * x4 * inv4;
        output[off] = y4.x; output[off + 1u] = y4.y; output[off + 2u] = y4.z; output[off + 3u] = y4.w;
    }
    for (var i: u32 = tail_start + local_idx; i < params.feature_size; i = i + 256u) {
        output[base + i] = gamma[i] * input[base + i] * shared_rms;
    }
}
";

    public const string SiluVec4Source = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;
struct Params { size: u32, }
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn silu_vec4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base = gid.x * 4u;
    if (base + 3u < params.size) {
        let x = vec4<f32>(A[base], A[base + 1u], A[base + 2u], A[base + 3u]);
        let y = x / (vec4<f32>(1.0) + exp(-x));
        B[base] = y.x; B[base + 1u] = y.y; B[base + 2u] = y.z; B[base + 3u] = y.w;
    } else {
        for (var i: u32 = base; i < params.size; i = i + 1u) {
            let x = A[i];
            B[i] = x / (1.0 + exp(-x));
        }
    }
}
";

    public const string AdamWVec4Source = @"
@group(0) @binding(0) var<storage, read_write> params_arr: array<f32>;
@group(0) @binding(1) var<storage, read> gradients: array<f32>;
@group(0) @binding(2) var<storage, read_write> momentum: array<f32>;
@group(0) @binding(3) var<storage, read_write> velocity: array<f32>;

struct OptimizerParams {
    size: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    t: u32,
}
@group(0) @binding(4) var<uniform> opt_params: OptimizerParams;

@compute @workgroup_size(256)
fn adamw_vec4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let base = gid.x * 4u;
    let step = f32(opt_params.t);
    let inv_bc1 = 1.0 / wgsl_bias_correction(opt_params.beta1, step);
    let inv_bc2 = 1.0 / wgsl_bias_correction(opt_params.beta2, step);
    if (base + 3u < opt_params.size) {
        let p = vec4<f32>(params_arr[base], params_arr[base + 1u], params_arr[base + 2u], params_arr[base + 3u]);
        let g = vec4<f32>(gradients[base], gradients[base + 1u], gradients[base + 2u], gradients[base + 3u]);
        var m = vec4<f32>(momentum[base], momentum[base + 1u], momentum[base + 2u], momentum[base + 3u]);
        var v = vec4<f32>(velocity[base], velocity[base + 1u], velocity[base + 2u], velocity[base + 3u]);
        m = opt_params.beta1 * m + (1.0 - opt_params.beta1) * g;
        v = opt_params.beta2 * v + (1.0 - opt_params.beta2) * (g * g);
        momentum[base] = m.x; momentum[base + 1u] = m.y; momentum[base + 2u] = m.z; momentum[base + 3u] = m.w;
        velocity[base] = v.x; velocity[base + 1u] = v.y; velocity[base + 2u] = v.z; velocity[base + 3u] = v.w;
        let upd = p * (1.0 - opt_params.lr * opt_params.weight_decay) - opt_params.lr * (m * inv_bc1) / (sqrt(v * inv_bc2) + opt_params.epsilon);
        params_arr[base] = upd.x; params_arr[base + 1u] = upd.y; params_arr[base + 2u] = upd.z; params_arr[base + 3u] = upd.w;
    } else {
        for (var i: u32 = base; i < opt_params.size; i = i + 1u) {
            let grad = gradients[i];
            momentum[i] = opt_params.beta1 * momentum[i] + (1.0 - opt_params.beta1) * grad;
            velocity[i] = opt_params.beta2 * velocity[i] + (1.0 - opt_params.beta2) * grad * grad;
            let m_hat = momentum[i] * inv_bc1;
            let v_hat = velocity[i] * inv_bc2;
            params_arr[i] = params_arr[i] * (1.0 - opt_params.lr * opt_params.weight_decay) - opt_params.lr * m_hat / (sqrt(v_hat) + opt_params.epsilon);
        }
    }
}
" + WebGpuBiasCorrection.Wgsl;
}
#endif
