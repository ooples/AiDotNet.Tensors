// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

/// <summary>
/// Vectorized float4 Metal Shading Language (MSL) fast-path kernels for LayerNorm,
/// RMSNorm, SiLU/Swish, and AdamW with 16-byte alignment and tail guards.
/// </summary>
internal static class MetalVec4Kernels
{
    public const string Source = @"
#include <metal_stdlib>
using namespace metal;

// LayerNorm forward float4 vectorized fast path with alignment and tail guards
kernel void layernorm_forward_vec4(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device float* mean [[buffer(4)]],
    device float* rstd [[buffer(5)]],
    constant float& epsilon [[buffer(6)]],
    constant uint& batch [[buffer(7)]],
    constant uint& norm_size [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= batch) return;
    uint offset = gid * norm_size;
    uint vec_count = norm_size >> 2u;
    uint tail_start = vec_count << 2u;
    bool aligned = ((offset & 3u) == 0u) && (vec_count > 0u);

    float sum = 0.0f;
    if (aligned) {
        device const float4* row_in4 = reinterpret_cast<device const float4*>(input + offset);
        float4 sum4 = float4(0.0f);
        for (uint i = 0u; i < vec_count; i++) sum4 += row_in4[i];
        sum = sum4.x + sum4.y + sum4.z + sum4.w;
        for (uint i = tail_start; i < norm_size; i++) sum += input[offset + i];
    } else {
        for (uint i = 0u; i < norm_size; i++) sum += input[offset + i];
    }
    float m = sum / float(norm_size);
    mean[gid] = m;

    float var_sum = 0.0f;
    if (aligned) {
        device const float4* row_in4 = reinterpret_cast<device const float4*>(input + offset);
        float4 m4 = float4(m);
        float4 var4 = float4(0.0f);
        for (uint i = 0u; i < vec_count; i++) {
            float4 diff4 = row_in4[i] - m4;
            var4 += diff4 * diff4;
        }
        var_sum = var4.x + var4.y + var4.z + var4.w;
        for (uint i = tail_start; i < norm_size; i++) {
            float diff = input[offset + i] - m;
            var_sum += diff * diff;
        }
    } else {
        for (uint i = 0u; i < norm_size; i++) {
            float diff = input[offset + i] - m;
            var_sum += diff * diff;
        }
    }
    float inv_std = rsqrt(var_sum / float(norm_size) + epsilon);
    rstd[gid] = inv_std;

    if (aligned) {
        device const float4* row_in4 = reinterpret_cast<device const float4*>(input + offset);
        device const float4* g4 = reinterpret_cast<device const float4*>(gamma);
        device const float4* b4 = reinterpret_cast<device const float4*>(beta);
        device float4* row_out4 = reinterpret_cast<device float4*>(output + offset);
        float4 m4 = float4(m);
        float4 inv4 = float4(inv_std);
        for (uint i = 0u; i < vec_count; i++) {
            row_out4[i] = g4[i] * ((row_in4[i] - m4) * inv4) + b4[i];
        }
        for (uint i = tail_start; i < norm_size; i++) {
            output[offset + i] = gamma[i] * ((input[offset + i] - m) * inv_std) + beta[i];
        }
    } else {
        for (uint i = 0u; i < norm_size; i++) {
            output[offset + i] = gamma[i] * ((input[offset + i] - m) * inv_std) + beta[i];
        }
    }
}

// RMSNorm forward float4 vectorized fast path with alignment and tail guards
kernel void rmsnorm_forward_vec4(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device float* rstd [[buffer(3)]],
    constant float& epsilon [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& norm_size [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= batch) return;
    uint offset = gid * norm_size;
    uint vec_count = norm_size >> 2u;
    uint tail_start = vec_count << 2u;
    bool aligned = ((offset & 3u) == 0u) && (vec_count > 0u);

    float sum_sq = 0.0f;
    if (aligned) {
        device const float4* row_in4 = reinterpret_cast<device const float4*>(input + offset);
        float4 sum4 = float4(0.0f);
        for (uint i = 0u; i < vec_count; i++) {
            float4 v = row_in4[i];
            sum4 += v * v;
        }
        sum_sq = sum4.x + sum4.y + sum4.z + sum4.w;
        for (uint i = tail_start; i < norm_size; i++) {
            float val = input[offset + i];
            sum_sq += val * val;
        }
    } else {
        for (uint i = 0u; i < norm_size; i++) {
            float val = input[offset + i];
            sum_sq += val * val;
        }
    }
    float inv_rms = rsqrt(sum_sq / float(norm_size) + epsilon);
    rstd[gid] = inv_rms;

    if (aligned) {
        device const float4* row_in4 = reinterpret_cast<device const float4*>(input + offset);
        device const float4* g4 = reinterpret_cast<device const float4*>(gamma);
        device float4* row_out4 = reinterpret_cast<device float4*>(output + offset);
        float4 inv4 = float4(inv_rms);
        for (uint i = 0u; i < vec_count; i++) {
            row_out4[i] = row_in4[i] * inv4 * g4[i];
        }
        for (uint i = tail_start; i < norm_size; i++) {
            output[offset + i] = input[offset + i] * inv_rms * gamma[i];
        }
    } else {
        for (uint i = 0u; i < norm_size; i++) {
            output[offset + i] = input[offset + i] * inv_rms * gamma[i];
        }
    }
}

// SiLU/Swish activation float4 vectorized fast path with tail guard
kernel void silu_vec4(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    uint base = gid * 4u;
    if (base + 3u < size) {
        float4 x = reinterpret_cast<device const float4*>(A)[gid];
        reinterpret_cast<device float4*>(B)[gid] = x / (float4(1.0f) + exp(-x));
    } else {
        for (uint i = base; i < size; i++) {
            float x = A[i];
            B[i] = x / (1.0f + exp(-x));
        }
    }
}

// AdamW update float4 vectorized fast path with tail guard
kernel void adamw_update_vec4(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* m [[buffer(2)]],
    device float* v [[buffer(3)]],
    constant float& lr [[buffer(4)]],
    constant float& beta1 [[buffer(5)]],
    constant float& beta2 [[buffer(6)]],
    constant float& epsilon [[buffer(7)]],
    constant float& weight_decay [[buffer(8)]],
    constant float& beta1_t [[buffer(9)]],
    constant float& beta2_t [[buffer(10)]],
    constant uint& size [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    uint base = gid * 4u;
    float inv_bc1 = 1.0f / (1.0f - beta1_t);
    float inv_bc2 = 1.0f / (1.0f - beta2_t);
    if (base + 3u < size) {
        float4 p = reinterpret_cast<device float4*>(param)[gid];
        float4 g = reinterpret_cast<device const float4*>(grad)[gid];
        float4 mv = reinterpret_cast<device float4*>(m)[gid];
        float4 vv = reinterpret_cast<device float4*>(v)[gid];
        p -= (lr * weight_decay) * p;
        mv = beta1 * mv + (1.0f - beta1) * g;
        vv = beta2 * vv + (1.0f - beta2) * (g * g);
        reinterpret_cast<device float4*>(m)[gid] = mv;
        reinterpret_cast<device float4*>(v)[gid] = vv;
        float4 m_hat = mv * inv_bc1;
        float4 v_hat = vv * inv_bc2;
        reinterpret_cast<device float4*>(param)[gid] = p - lr * m_hat / (sqrt(v_hat) + epsilon);
    } else {
        for (uint i = base; i < size; i++) {
            float p = param[i];
            float g = grad[i];
            p -= lr * weight_decay * p;
            float m_new = beta1 * m[i] + (1.0f - beta1) * g;
            m[i] = m_new;
            float v_new = beta2 * v[i] + (1.0f - beta2) * g * g;
            v[i] = v_new;
            float m_hat = m_new * inv_bc1;
            float v_hat = v_new * inv_bc2;
            param[i] = p - lr * m_hat / (sqrt(v_hat) + epsilon);
        }
    }
}
";
}
