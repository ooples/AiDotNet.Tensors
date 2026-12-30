// Copyright (c) CrowdTrainer LLC. All rights reserved.
// GPU kernels for gradient-based optimizers.
// Provides element-wise parameter updates for various optimization algorithms.

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

/// <summary>
/// GPU kernels for gradient-based optimizers.
/// These kernels enable GPU-resident training by keeping parameters
/// and optimizer state entirely on the GPU during training.
/// </summary>
internal static class OptimizerKernels
{
    /// <summary>
    /// Gets all optimizer kernel sources.
    /// </summary>
    public static string GetSource()
    {
        return Compilation.DynamicQuantizationCodebook.KernelPrelude(Compilation.DynamicQuantizationCodebook.KernelLanguage.OpenCl) + @"
// ===========================================================================
// OPTIMIZER KERNELS
// ===========================================================================
// These kernels implement element-wise parameter updates for various
// gradient-based optimization algorithms. Each kernel operates on individual
// parameter elements in parallel.

// 1 - beta^t without cancellation (see CudaOptimizerKernels.bias_correction): pow's relative error, subtracted from 1,
// grows by 1/(1 - beta), 1000x for beta2 = 0.999 at step 1.
static inline float ocl_opt_bias_correction(float beta, float t)
{
    // beta = 0 (a valid Adam setting): 1 - 0^t = 1 for t >= 1, without relying on log(0) = -inf.
    if (beta <= 0.0f) return 1.0f;
    return -expm1(t * log1p(-(1.0f - beta)));
}

static inline float bf16_to_float(ushort x)
{
    return as_float(((uint)x) << 16);
}

static inline ushort float_to_bf16_rne(float x)
{
    uint bits = as_uint(x);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
        return (ushort)((bits >> 16) | 0x0040U);
    }
    uint rounding = 0x7FFFU + ((bits >> 16) & 1U);
    return (ushort)((bits + rounding) >> 16);
}

// ---------------------------------------------------------------------------
// SGD with momentum update
// Formula: v = momentum * v + grad
//          param = param - lr * v
// ---------------------------------------------------------------------------
__kernel void sgd_momentum_update(
    __global float* param,
    __global const float* gradient,
    __global float* velocity,
    const float learningRate,
    const float momentum,
    const float weightDecay,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float v = momentum * velocity[idx] + grad;
    velocity[idx] = v;
    param[idx] -= learningRate * v;
}

// ---------------------------------------------------------------------------
// Vanilla SGD update
// Formula: param = param - lr * grad
// ---------------------------------------------------------------------------
inline void sgd_body(__global float* param, __global const float* gradient, const float learningRate,
    const float weightDecay, const int idx)
{
    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    param[idx] -= learningRate * grad;
}

// The device-side finiteness guard: a double in the guard buffer's first eight bytes (a multi-tensor sum of squares,
// NaN when any gradient is not finite). Read as its high word's exponent bits, so the test needs no double support
// and survives fast-relaxed-math.
inline bool guard_not_finite(__global const uint* guard)
{
    return (guard[1] & 0x7ff00000u) == 0x7ff00000u;
}

__kernel void sgd_update(
    __global float* param,
    __global const float* gradient,
    const float learningRate,
    const float weightDecay,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;
    sgd_body(param, gradient, learningRate, weightDecay, idx);
}

// sgd_update that writes nothing when the guard is not finite (IMultiTensorGpuOptimizerBackend's guarded update).
__kernel void sgd_update_guarded(
    __global float* param,
    __global const float* gradient,
    const float learningRate,
    const float weightDecay,
    const int size,
    __global const uint* guard)
{
    const int idx = get_global_id(0);
    if (idx >= size || guard_not_finite(guard)) return;
    sgd_body(param, gradient, learningRate, weightDecay, idx);
}

// ---------------------------------------------------------------------------
// Adam optimizer update
// Formula: m = beta1 * m + (1 - beta1) * grad
//          v = beta2 * v + (1 - beta2) * grad^2
//          m_hat = m / (1 - beta1^t)
//          v_hat = v / (1 - beta2^t)
//          param = param - lr * m_hat / (sqrt(v_hat) + epsilon)
// ---------------------------------------------------------------------------
inline void adam_body(__global float* param, __global const float* gradient, __global float* m, __global float* v,
    const float learningRate, const float beta1, const float beta2, const float epsilon, const float weightDecay,
    const int step, const int idx)
{
    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Update biased first moment estimate
    float m_new = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = m_new;

    // Update biased second moment estimate
    float v_new = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    v[idx] = v_new;

    // Bias correction - guard against step==0 which causes division by zero
    // Step should always be >= 1; if step==0, use step==1 to avoid NaN/Inf
    int safe_step = step < 1 ? 1 : step;
    float m_hat = m_new / (ocl_opt_bias_correction(beta1, (float)safe_step));
    float v_hat = v_new / (ocl_opt_bias_correction(beta2, (float)safe_step));

    // Update parameters
    param[idx] -= learningRate * m_hat / (sqrt(v_hat) + epsilon);
}

__kernel void adam_update(
    __global float* param,
    __global const float* gradient,
    __global float* m,
    __global float* v,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float epsilon,
    const float weightDecay,
    const int step,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;
    adam_body(param, gradient, m, v, learningRate, beta1, beta2, epsilon, weightDecay, step, idx);
}

// adam_update that writes nothing when the guard is not finite.
__kernel void adam_update_guarded(
    __global float* param,
    __global const float* gradient,
    __global float* m,
    __global float* v,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float bc1,
    const float bc2,
    const float epsilon,
    const float weightDecay,
    const int size,
    __global const uint* guard)
{
    if (guard_not_finite(guard)) return;
    const int vecIdx = get_global_id(0);
    const int vecCount = size >> 2;
    const float oneMinusBeta1 = 1.0f - beta1;
    const float oneMinusBeta2 = 1.0f - beta2;
    if (vecIdx < vecCount) {
        float4 p = vload4(vecIdx, param);
        float4 g = vload4(vecIdx, gradient);
        float4 mv = vload4(vecIdx, m);
        float4 vv = vload4(vecIdx, v);
        if (weightDecay > 0.0f) g += weightDecay * p;
        mv = beta1 * mv + oneMinusBeta1 * g;
        vv = beta2 * vv + oneMinusBeta2 * g * g;
        float4 mHat = mv / bc1;
        float4 vHat = vv / bc2;
        p -= learningRate * mHat / (sqrt(vHat) + epsilon);
        vstore4(mv, vecIdx, m);
        vstore4(vv, vecIdx, v);
        vstore4(p, vecIdx, param);
        return;
    }
    const int tailIdx = (vecCount << 2) + (vecIdx - vecCount);
    if (tailIdx < size) {
        float p = param[tailIdx];
        float g = gradient[tailIdx];
        if (weightDecay > 0.0f) g += weightDecay * p;
        float mv = beta1 * m[tailIdx] + oneMinusBeta1 * g;
        float vv = beta2 * v[tailIdx] + oneMinusBeta2 * g * g;
        m[tailIdx] = mv;
        v[tailIdx] = vv;
        float mHat = mv / bc1;
        float vHat = vv / bc2;
        param[tailIdx] = p - learningRate * mHat / (sqrt(vHat) + epsilon);
    }
}

// ---------------------------------------------------------------------------
// AdamW optimizer update (decoupled weight decay)
// Like Adam but weight decay is applied directly to params, not gradients
// ---------------------------------------------------------------------------
inline void adamw_body(__global float* param, __global const float* gradient, __global float* m, __global float* v,
    const float learningRate, const float beta1, const float beta2, const float epsilon, const float weightDecay,
    const int step, const int idx)
{
    float grad = gradient[idx];

    // Decoupled weight decay (applied directly to params, not gradients)
    if (weightDecay > 0.0f) {
        param[idx] *= (1.0f - learningRate * weightDecay);
    }

    // Update biased first moment estimate
    float m_new = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = m_new;

    // Update biased second moment estimate
    float v_new = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    v[idx] = v_new;

    // Bias correction - guard against step==0 which causes division by zero
    int safe_step = step < 1 ? 1 : step;
    float m_hat = m_new / (ocl_opt_bias_correction(beta1, (float)safe_step));
    float v_hat = v_new / (ocl_opt_bias_correction(beta2, (float)safe_step));

    // Update parameters
    param[idx] -= learningRate * m_hat / (sqrt(v_hat) + epsilon);
}

__kernel void adamw_update(
    __global float* param,
    __global const float* gradient,
    __global float* m,
    __global float* v,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float epsilon,
    const float weightDecay,
    const int step,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;
    adamw_body(param, gradient, m, v, learningRate, beta1, beta2, epsilon, weightDecay, step, idx);
}

// 128-bit float4 vectorized optimizer kernels with host-precomputed double-precision bias corrections
__kernel void sgd_momentum_update_vec4(
    __global float* param,
    __global const float* gradient,
    __global float* velocity,
    const float learningRate,
    const float momentum,
    const float weightDecay,
    const int size)
{
    const int vecIdx = get_global_id(0);
    const int vecCount = size >> 2;
    if (vecIdx < vecCount) {
        float4 p = vload4(vecIdx, param);
        float4 g = vload4(vecIdx, gradient);
        float4 v = vload4(vecIdx, velocity);
        if (weightDecay > 0.0f) g += weightDecay * p;
        v = momentum * v + g;
        p -= learningRate * v;
        vstore4(v, vecIdx, velocity);
        vstore4(p, vecIdx, param);
        return;
    }
    const int tailIdx = (vecCount << 2) + (vecIdx - vecCount);
    if (tailIdx < size) {
        float p = param[tailIdx];
        float g = gradient[tailIdx];
        if (weightDecay > 0.0f) g += weightDecay * p;
        float v = momentum * velocity[tailIdx] + g;
        velocity[tailIdx] = v;
        param[tailIdx] = p - learningRate * v;
    }
}

__kernel void sgd_update_vec4(
    __global float* param,
    __global const float* gradient,
    const float learningRate,
    const float weightDecay,
    const int size)
{
    const int vecIdx = get_global_id(0);
    const int vecCount = size >> 2;
    if (vecIdx < vecCount) {
        float4 p = vload4(vecIdx, param);
        float4 g = vload4(vecIdx, gradient);
        if (weightDecay > 0.0f) g += weightDecay * p;
        p -= learningRate * g;
        vstore4(p, vecIdx, param);
        return;
    }
    const int tailIdx = (vecCount << 2) + (vecIdx - vecCount);
    if (tailIdx < size) {
        float p = param[tailIdx];
        float g = gradient[tailIdx];
        if (weightDecay > 0.0f) g += weightDecay * p;
        param[tailIdx] = p - learningRate * g;
    }
}

__kernel void adam_update_vec4(
    __global float* param,
    __global const float* gradient,
    __global float* m,
    __global float* v,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float bc1,
    const float bc2,
    const float epsilon,
    const float weightDecay,
    const int size)
{
    const int vecIdx = get_global_id(0);
    const int vecCount = size >> 2;
    const float oneMinusBeta1 = 1.0f - beta1;
    const float oneMinusBeta2 = 1.0f - beta2;
    if (vecIdx < vecCount) {
        float4 p = vload4(vecIdx, param);
        float4 g = vload4(vecIdx, gradient);
        float4 mv = vload4(vecIdx, m);
        float4 vv = vload4(vecIdx, v);
        if (weightDecay > 0.0f) g += weightDecay * p;
        mv = beta1 * mv + oneMinusBeta1 * g;
        vv = beta2 * vv + oneMinusBeta2 * g * g;
        float4 mHat = mv / bc1;
        float4 vHat = vv / bc2;
        p -= learningRate * mHat / (sqrt(vHat) + epsilon);
        vstore4(mv, vecIdx, m);
        vstore4(vv, vecIdx, v);
        vstore4(p, vecIdx, param);
        return;
    }
    const int tailIdx = (vecCount << 2) + (vecIdx - vecCount);
    if (tailIdx < size) {
        float p = param[tailIdx];
        float g = gradient[tailIdx];
        if (weightDecay > 0.0f) g += weightDecay * p;
        float mv = beta1 * m[tailIdx] + oneMinusBeta1 * g;
        float vv = beta2 * v[tailIdx] + oneMinusBeta2 * g * g;
        m[tailIdx] = mv;
        v[tailIdx] = vv;
        float mHat = mv / bc1;
        float vHat = vv / bc2;
        param[tailIdx] = p - learningRate * mHat / (sqrt(vHat) + epsilon);
    }
}

__kernel void adamw_update_vec4(
    __global float* param,
    __global const float* gradient,
    __global float* m,
    __global float* v,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float bc1,
    const float bc2,
    const float epsilon,
    const float weightDecay,
    const int size)
{
    const int vecIdx = get_global_id(0);
    const int vecCount = size >> 2;
    const float oneMinusBeta1 = 1.0f - beta1;
    const float oneMinusBeta2 = 1.0f - beta2;
    if (vecIdx < vecCount) {
        float4 p = vload4(vecIdx, param);
        float4 g = vload4(vecIdx, gradient);
        float4 mv = vload4(vecIdx, m);
        float4 vv = vload4(vecIdx, v);
        if (weightDecay > 0.0f) p *= (1.0f - learningRate * weightDecay);
        mv = beta1 * mv + oneMinusBeta1 * g;
        vv = beta2 * vv + oneMinusBeta2 * g * g;
        float4 mHat = mv / bc1;
        float4 vHat = vv / bc2;
        p -= learningRate * mHat / (sqrt(vHat) + epsilon);
        vstore4(mv, vecIdx, m);
        vstore4(vv, vecIdx, v);
        vstore4(p, vecIdx, param);
        return;
    }
    const int tailIdx = (vecCount << 2) + (vecIdx - vecCount);
    if (tailIdx < size) {
        float p = param[tailIdx];
        if (weightDecay > 0.0f) p *= (1.0f - learningRate * weightDecay);
        float g = gradient[tailIdx];
        float mv = beta1 * m[tailIdx] + oneMinusBeta1 * g;
        float vv = beta2 * v[tailIdx] + oneMinusBeta2 * g * g;
        m[tailIdx] = mv;
        v[tailIdx] = vv;
        float mHat = mv / bc1;
        float vHat = vv / bc2;
        param[tailIdx] = p - learningRate * mHat / (sqrt(vHat) + epsilon);
    }
}

// adamw_update that writes nothing when the guard is not finite.
__kernel void adamw_update_guarded(
    __global float* param,
    __global const float* gradient,
    __global float* m,
    __global float* v,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float bc1,
    const float bc2,
    const float epsilon,
    const float weightDecay,
    const int size,
    __global const uint* guard)
{
    if (guard_not_finite(guard)) return;
    const int vecIdx = get_global_id(0);
    const int vecCount = size >> 2;
    const float oneMinusBeta1 = 1.0f - beta1;
    const float oneMinusBeta2 = 1.0f - beta2;
    if (vecIdx < vecCount) {
        float4 p = vload4(vecIdx, param);
        float4 g = vload4(vecIdx, gradient);
        float4 mv = vload4(vecIdx, m);
        float4 vv = vload4(vecIdx, v);
        if (weightDecay > 0.0f) p *= (1.0f - learningRate * weightDecay);
        mv = beta1 * mv + oneMinusBeta1 * g;
        vv = beta2 * vv + oneMinusBeta2 * g * g;
        float4 mHat = mv / bc1;
        float4 vHat = vv / bc2;
        p -= learningRate * mHat / (sqrt(vHat) + epsilon);
        vstore4(mv, vecIdx, m);
        vstore4(vv, vecIdx, v);
        vstore4(p, vecIdx, param);
        return;
    }
    const int tailIdx = (vecCount << 2) + (vecIdx - vecCount);
    if (tailIdx < size) {
        float p = param[tailIdx];
        if (weightDecay > 0.0f) p *= (1.0f - learningRate * weightDecay);
        float g = gradient[tailIdx];
        float mv = beta1 * m[tailIdx] + oneMinusBeta1 * g;
        float vv = beta2 * v[tailIdx] + oneMinusBeta2 * g * g;
        m[tailIdx] = mv;
        v[tailIdx] = vv;
        float mHat = mv / bc1;
        float vHat = vv / bc2;
        param[tailIdx] = p - learningRate * mHat / (sqrt(vHat) + epsilon);
    }
}

// ---------------------------------------------------------------------------
// Adam optimizer update with bfloat16 moment storage
// ---------------------------------------------------------------------------
__kernel void adam_bf16_update(
    __global float* param,
    __global const float* gradient,
    __global ushort* m,
    __global ushort* v,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float epsilon,
    const float weightDecay,
    const int step,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }
    float oldM = step <= 1 ? 0.0f : bf16_to_float(m[idx]);
    float oldV = step <= 1 ? 0.0f : bf16_to_float(v[idx]);
    float m_new = beta1 * oldM + (1.0f - beta1) * grad;
    float v_new = beta2 * oldV + (1.0f - beta2) * grad * grad;
    m[idx] = float_to_bf16_rne(m_new);
    v[idx] = float_to_bf16_rne(v_new);

    int safe_step = step < 1 ? 1 : step;
    float m_hat = m_new / (ocl_opt_bias_correction(beta1, (float)safe_step));
    float v_hat = v_new / (ocl_opt_bias_correction(beta2, (float)safe_step));

    param[idx] -= learningRate * m_hat / (sqrt(v_hat) + epsilon);
}

// ---------------------------------------------------------------------------
// AdamW optimizer update with bfloat16 moment storage
// ---------------------------------------------------------------------------
__kernel void adamw_bf16_update(
    __global float* param,
    __global const float* gradient,
    __global ushort* m,
    __global ushort* v,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float epsilon,
    const float weightDecay,
    const int step,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        param[idx] *= (1.0f - learningRate * weightDecay);
    }

    float oldM = step <= 1 ? 0.0f : bf16_to_float(m[idx]);
    float oldV = step <= 1 ? 0.0f : bf16_to_float(v[idx]);
    float m_new = beta1 * oldM + (1.0f - beta1) * grad;
    float v_new = beta2 * oldV + (1.0f - beta2) * grad * grad;
    m[idx] = float_to_bf16_rne(m_new);
    v[idx] = float_to_bf16_rne(v_new);

    int safe_step = step < 1 ? 1 : step;
    float m_hat = m_new / (ocl_opt_bias_correction(beta1, (float)safe_step));
    float v_hat = v_new / (ocl_opt_bias_correction(beta2, (float)safe_step));

    param[idx] -= learningRate * m_hat / (sqrt(v_hat) + epsilon);
}

// ---------------------------------------------------------------------------
// 8-bit Adam blockwise dynamic quantization. One OpenCL workgroup per quant block.
// ---------------------------------------------------------------------------
__kernel void adam8bit_update(
    __global float* param,
    __global const float* gradient,
    __global uchar* mQ,
    __global uchar* vQ,
    __global float* mScales,
    __global float* vScales,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float epsilon,
    const float oneMinusBeta1,
    const float oneMinusBeta2,
    const float biasCorrection1,
    const float biasCorrection2,
    const int blockSize,
    const int paramLength,
    const int numBlocks,
    const float weightDecay,
    const int decoupled)
{
    const int blk = get_group_id(0);
    const int tid = get_local_id(0);
    if (blk >= numBlocks) return;

    int start = blk * blockSize;
    int endIdx = start + blockSize;
    if (endIdx > paramLength) endIdx = paramLength;
    int firstStep = (biasCorrection1 <= oneMinusBeta1 + 1e-7f) && (biasCorrection2 <= oneMinusBeta2 + 1e-7f); /* both corrections must indicate step 1 — bc1 alone is always-true when beta1==0, wrongly discarding v history every step */
    float mScale = firstStep ? 0.0f : mScales[blk];
    float vScale = firstStep ? 0.0f : vScales[blk];

    __local float sMaxM[256];
    __local float sMaxV[256];

    float locM = 0.0f;
    float locV = 0.0f;
    for (int i = start + tid; i < endIdx; i += 256) {
        float m_i = firstStep ? 0.0f : adam8_dec_s(mQ[i]) * mScale;
        float v_i = firstStep ? 0.0f : adam8_dec_u(vQ[i]) * vScale;
        float g = decoupled ? gradient[i] : gradient[i] + weightDecay * param[i];
        float newM = beta1 * m_i + oneMinusBeta1 * g;
        float newV = beta2 * v_i + oneMinusBeta2 * (g * g);
        locM = fmax(locM, fabs(newM));
        locV = fmax(locV, fabs(newV));
    }

    sMaxM[tid] = locM;
    sMaxV[tid] = locV;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            sMaxM[tid] = fmax(sMaxM[tid], sMaxM[tid + s]);
            sMaxV[tid] = fmax(sMaxV[tid], sMaxV[tid + s]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Block-wise dynamic quantization: scale = block absmax, value = nearest codebook entry (linear /127 and
    // /255 rounded small second moments to zero and exploded the update).
    float newMScale = fmax(sMaxM[0], 1e-30f);
    float newVScale = fmax(sMaxV[0], 1e-30f);
    if (tid == 0) {
        mScales[blk] = newMScale;
        vScales[blk] = newVScale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int i = start + tid; i < endIdx; i += 256) {
        float m_i = firstStep ? 0.0f : adam8_dec_s(mQ[i]) * mScale;
        float v_i = firstStep ? 0.0f : adam8_dec_u(vQ[i]) * vScale;
        float g = decoupled ? gradient[i] : gradient[i] + weightDecay * param[i];
        float newM = beta1 * m_i + oneMinusBeta1 * g;
        float newV = beta2 * v_i + oneMinusBeta2 * (g * g);

        float mHat = newM / biasCorrection1;
        float vHat = newV / biasCorrection2;
        param[i] = (decoupled ? param[i] * (1.0f - learningRate * weightDecay) : param[i])
            - learningRate * mHat / (sqrt(vHat) + epsilon);

        mQ[i] = (uchar)adam8_enc_s(newM / newMScale);
        vQ[i] = (uchar)adam8_enc_u(newV / newVScale);
    }
}

// ---------------------------------------------------------------------------
// RMSprop optimizer update
// Formula: sq_avg = rho * sq_avg + (1 - rho) * grad^2
//          param = param - lr * grad / (sqrt(sq_avg) + epsilon)
// ---------------------------------------------------------------------------
__kernel void rmsprop_update(
    __global float* param,
    __global const float* gradient,
    __global float* squaredAvg,
    const float learningRate,
    const float rho,
    const float epsilon,
    const float weightDecay,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Update moving average of squared gradients
    float sqAvg = rho * squaredAvg[idx] + (1.0f - rho) * grad * grad;
    squaredAvg[idx] = sqAvg;

    // Update parameters
    param[idx] -= learningRate * grad / (sqrt(sqAvg) + epsilon);
}

// ---------------------------------------------------------------------------
// Adagrad optimizer update
// Formula: accum = accum + grad^2
//          param = param - lr * grad / (sqrt(accum) + epsilon)
// ---------------------------------------------------------------------------
__kernel void adagrad_update(
    __global float* param,
    __global const float* gradient,
    __global float* accumulatedGrad,
    const float learningRate,
    const float epsilon,
    const float weightDecay,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Accumulate squared gradients
    float accum = accumulatedGrad[idx] + grad * grad;
    accumulatedGrad[idx] = accum;

    // Update parameters
    param[idx] -= learningRate * grad / (sqrt(accum) + epsilon);
}

// ---------------------------------------------------------------------------
// Nesterov Accelerated Gradient (NAG) optimizer update
// Formula: v_new = momentum * v - lr * grad
//          param = param + momentum * v_new - lr * grad (lookahead)
// ---------------------------------------------------------------------------
__kernel void nag_update(
    __global float* param,
    __global const float* gradient,
    __global float* velocity,
    const float learningRate,
    const float momentum,
    const float weightDecay,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Nesterov momentum: the step looks ahead along the new velocity, as the CUDA, HIP, Vulkan and WebGPU kernels and
    // the sparse kernel do (applying the velocity alone was plain momentum).
    float v = velocity[idx];
    float vNew = momentum * v - learningRate * grad;
    velocity[idx] = vNew;
    param[idx] += momentum * vNew - learningRate * grad;
}

// ---------------------------------------------------------------------------
// LAMB (Layer-wise Adaptive Moments) optimizer update
// Combines Adam moments with layer-wise trust ratio.
// The trust ratio (||w|| / ||update||) must be pre-computed externally.
// Set trustRatio=1.0f to disable trust ratio scaling (degenerates to AdamW).
// ---------------------------------------------------------------------------
__kernel void lamb_update(
    __global float* param,
    __global const float* gradient,
    __global float* m,
    __global float* v,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float epsilon,
    const float weightDecay,
    const float trustRatio,    // Pre-computed: ||param|| / ||update||, or 1.0 to disable
    const int step,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    float p = param[idx];

    // Adam-like moment updates
    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    m[idx] = mVal;
    v[idx] = vVal;

    // Bias correction - guard against step==0 which causes division by zero
    int safe_step = step < 1 ? 1 : step;
    float mHat = mVal / (ocl_opt_bias_correction(beta1, (float)safe_step));
    float vHat = vVal / (ocl_opt_bias_correction(beta2, (float)safe_step));

    // LAMB: Adam update direction with weight decay
    float adamUpdate = mHat / (sqrt(vHat) + epsilon);
    float update = adamUpdate + weightDecay * p;

    // Apply trust ratio scaling (LAMB's layer-wise adaptive learning rate)
    param[idx] = p - learningRate * trustRatio * update;
}

// ---------------------------------------------------------------------------
// AdaDelta optimizer update
// Uses running averages of gradients and updates (no learning rate needed)
// Formula: accum_grad = rho * accum_grad + (1 - rho) * grad^2
//          update = sqrt(accum_update + eps) / sqrt(accum_grad + eps) * grad
//          accum_update = rho * accum_update + (1 - rho) * update^2
//          param = param - update
// ---------------------------------------------------------------------------
__kernel void adadelta_update(
    __global float* param,
    __global const float* gradient,
    __global float* accumGrad,
    __global float* accumUpdate,
    const float rho,
    const float epsilon,
    const float weightDecay,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Update accumulated gradient
    float ag = rho * accumGrad[idx] + (1.0f - rho) * grad * grad;
    accumGrad[idx] = ag;

    // Compute update using accumulated update (from previous step)
    float rmsUpdate = sqrt(accumUpdate[idx] + epsilon);
    float rmsGrad = sqrt(ag + epsilon);
    float update = (rmsUpdate / rmsGrad) * grad;

    // Update accumulated update
    accumUpdate[idx] = rho * accumUpdate[idx] + (1.0f - rho) * update * update;

    // Update parameters
    param[idx] -= update;
}

// ---------------------------------------------------------------------------
// AMSGrad optimizer update
// Like Adam but uses max of v instead of v for stability
// Formula: m = beta1 * m + (1 - beta1) * grad
//          v = beta2 * v + (1 - beta2) * grad^2
//          v_hat = max(v_hat, v)  (element-wise max)
//          param = param - lr * m / (sqrt(v_hat) + epsilon)
// ---------------------------------------------------------------------------
__kernel void amsgrad_update(
    __global float* param,
    __global const float* gradient,
    __global float* m,
    __global float* v,
    __global float* vMax,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float epsilon,
    const float weightDecay,
    const int step,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Update biased first moment estimate
    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    // Update biased second moment estimate
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    v[idx] = vVal;

    // Compute max of v_hat (AMSGrad modification)
    float vMaxVal = fmax(vMax[idx], vVal);
    vMax[idx] = vMaxVal;

    // Bias correction.
    // Guard against step==0 which causes division by zero
    int safe_step = step < 1 ? 1 : step;
    float mHat = mVal / (ocl_opt_bias_correction(beta1, (float)safe_step));
    float vMaxHat = vMaxVal / (ocl_opt_bias_correction(beta2, (float)safe_step));

    // Update parameters using v_max instead of v
    param[idx] -= learningRate * mHat / (sqrt(vMaxHat) + epsilon);
}

// ---------------------------------------------------------------------------
// AdaMax optimizer update
// Variant of Adam using infinity norm instead of L2 norm
// Formula: m = beta1 * m + (1 - beta1) * grad
//          u = max(beta2 * u, |grad|)
//          param = param - lr / (1 - beta1^t) * m / u
// ---------------------------------------------------------------------------
__kernel void adamax_update(
    __global float* param,
    __global const float* gradient,
    __global float* m,
    __global float* u,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float epsilon,
    const float weightDecay,
    const int step,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Update biased first moment estimate
    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    // Update infinity norm (element-wise max)
    float uVal = fmax(beta2 * u[idx], fabs(grad));
    u[idx] = uVal;

    // Bias correction for learning rate - guard against step==0 which causes division by zero
    int safe_step = step < 1 ? 1 : step;
    float biasCorrection = ocl_opt_bias_correction(beta1, (float)safe_step);

    // Update parameters
    param[idx] -= (learningRate / biasCorrection) * mVal / (uVal + epsilon);
}

// ---------------------------------------------------------------------------
// Lion optimizer update (Evolved Sign Momentum)
// Formula: update = sign(beta1 * m + (1 - beta1) * grad)
//          m = beta2 * m + (1 - beta2) * grad
//          param = param - lr * (update + weight_decay * param)
// ---------------------------------------------------------------------------
__kernel void lion_update(
    __global float* param,
    __global const float* gradient,
    __global float* m,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float weightDecay,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    float mVal = m[idx];

    // Compute update direction (interpolation + sign)
    float interp = beta1 * mVal + (1.0f - beta1) * grad;
    float update = (interp > 0.0f) ? 1.0f : ((interp < 0.0f) ? -1.0f : 0.0f);

    // Update momentum (uses different beta than update computation)
    m[idx] = beta2 * mVal + (1.0f - beta2) * grad;

    // Apply weight decay (decoupled, like AdamW)
    if (weightDecay > 0.0f) {
        update += weightDecay * param[idx];
    }

    // Update parameters
    param[idx] -= learningRate * update;
}

// ---------------------------------------------------------------------------
// Nadam optimizer update (Nesterov-accelerated Adam)
// Combines Adam with Nesterov momentum for lookahead
// ---------------------------------------------------------------------------
__kernel void nadam_update(
    __global float* param,
    __global const float* gradient,
    __global float* m,
    __global float* v,
    const float learningRate,
    const float beta1,
    const float beta2,
    const float epsilon,
    const float weightDecay,
    const int step,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    // Update biased first moment estimate
    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    // Update biased second moment estimate
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    v[idx] = vVal;

    // Bias corrections - guard against step==0 which causes division by zero
    int safe_step = step < 1 ? 1 : step;
    float beta1PowBc = ocl_opt_bias_correction(beta1, (float)safe_step);
    float beta1PowNextBc = ocl_opt_bias_correction(beta1, (float)(safe_step + 1));
    float beta2PowBc = ocl_opt_bias_correction(beta2, (float)safe_step);
    float vHat = vVal / beta2PowBc;

    // Nadam (Dozat 2016, Alg. 2, constant mu = beta1): the momentum look-ahead uses the NEXT step's bias
    // correction (1 - beta1^(t+1)), the current gradient this step's (1 - beta1^t). Matches PyTorch NAdam at
    // constant momentum and FusedOptimizer.NadamUpdateSimd.
    float mNesterov = beta1 * mVal / beta1PowNextBc + (1.0f - beta1) * grad / beta1PowBc;

    // Update parameters
    param[idx] -= learningRate * mNesterov / (sqrt(vHat) + epsilon);
}

// ---------------------------------------------------------------------------
// FTRL (Follow The Regularized Leader) optimizer update
// Used for sparse data with L1/L2 regularization
// ---------------------------------------------------------------------------
__kernel void ftrl_update(
    __global float* param,
    __global const float* gradient,
    __global float* z,
    __global float* n,
    const float learningRate,
    const float l1Reg,
    const float l2Reg,
    const float beta,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float grad = gradient[idx];
    float nVal = n[idx];
    float zVal = z[idx];
    float pVal = param[idx];

    // Update n (accumulated squared gradients)
    float nNew = nVal + grad * grad;
    n[idx] = nNew;

    // Compute sigma = (sqrt(n_new) - sqrt(n)) / lr
    float sigma = (sqrt(nNew) - sqrt(nVal)) / learningRate;

    // Update z
    zVal = zVal + grad - sigma * pVal;
    z[idx] = zVal;

    // Compute new param with L1 regularization (soft threshold)
    float zSign = (zVal > 0.0f) ? 1.0f : ((zVal < 0.0f) ? -1.0f : 0.0f);
    float zAbs = fabs(zVal);

    if (zAbs <= l1Reg) {
        param[idx] = 0.0f;
    } else {
        float denom = (beta + sqrt(nNew)) / learningRate + l2Reg;
        param[idx] = -zSign * (zAbs - l1Reg) / denom;
    }
}

// ---------------------------------------------------------------------------
// Proximal gradient (ISTA) update with L1 soft-thresholding
// Formula: tmp = param - lr * grad
//          param = sign(tmp) * max(abs(tmp) - lr * l1Strength, 0)
// ---------------------------------------------------------------------------
__kernel void proximal_l1_update(
    __global float* param,
    __global const float* gradient,
    const float learningRate,
    const float l1Strength,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float tmp = param[idx] - learningRate * gradient[idx];
    float mag = fabs(tmp) - (learningRate * l1Strength);
    if (mag <= 0.0f) {
        param[idx] = 0.0f;
    } else {
        float signTmp = (tmp > 0.0f) ? 1.0f : -1.0f;
        param[idx] = signTmp * mag;
    }
}

inline int decode_sparse_index(float raw, int param_size)
{
    int bitcast = as_int(raw);
    if (bitcast >= 0 && bitcast < param_size) return bitcast;
    // Validate in the FLOAT domain before the (int) cast — (int)raw is undefined for NaN/Inf or
    // out-of-int-range values on the device. Only convert once raw is finite, non-negative, in range
    // and integral.
    if (isfinite(raw) && raw >= 0.0f && raw < (float)param_size && raw == trunc(raw)) return (int)raw;
    return -1;
}

__kernel void sparse_sgd_update(
    __global float* param, __global const float* indices, __global const float* values,
    const float learningRate, const float weightDecay, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    param[i] -= learningRate * grad;
}

__kernel void sparse_sgd_momentum_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* velocity,
    const float learningRate, const float momentum, const float weightDecay, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float v = momentum * velocity[i] + grad;
    velocity[i] = v;
    param[i] -= learningRate * v;
}

__kernel void sparse_adam_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* m, __global float* v,
    const float learningRate, const float beta1, const float beta2, const float epsilon,
    const float weightDecay, const int step, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float mVal = beta1 * m[i] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[i] + (1.0f - beta2) * grad * grad;
    m[i] = mVal;
    v[i] = vVal;
    float mHat = mVal / (ocl_opt_bias_correction(beta1, (float)step));
    float vHat = vVal / (ocl_opt_bias_correction(beta2, (float)step));
    param[i] -= learningRate * mHat / (sqrt(vHat) + epsilon);
}

__kernel void sparse_adamw_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* m, __global float* v,
    const float learningRate, const float beta1, const float beta2, const float epsilon,
    const float weightDecay, const int step, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    float p = param[i];
    if (weightDecay > 0.0f) p -= learningRate * weightDecay * p;
    float mVal = beta1 * m[i] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[i] + (1.0f - beta2) * grad * grad;
    m[i] = mVal;
    v[i] = vVal;
    float mHat = mVal / (ocl_opt_bias_correction(beta1, (float)step));
    float vHat = vVal / (ocl_opt_bias_correction(beta2, (float)step));
    param[i] = p - learningRate * mHat / (sqrt(vHat) + epsilon);
}

__kernel void sparse_rmsprop_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* squaredAvg,
    const float learningRate, const float rho, const float epsilon, const float weightDecay, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float sq = rho * squaredAvg[i] + (1.0f - rho) * grad * grad;
    squaredAvg[i] = sq;
    param[i] -= learningRate * grad / (sqrt(sq) + epsilon);
}

__kernel void sparse_adagrad_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* accum,
    const float learningRate, const float epsilon, const float weightDecay, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float a = accum[i] + grad * grad;
    accum[i] = a;
    param[i] -= learningRate * grad / (sqrt(a) + epsilon);
}

__kernel void sparse_nag_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* velocity,
    const float learningRate, const float momentum, const float weightDecay, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float vOld = velocity[i];
    float vNew = momentum * vOld + grad;
    velocity[i] = vNew;
    param[i] -= learningRate * ((1.0f + momentum) * vNew - momentum * vOld);
}

__kernel void sparse_adadelta_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* accumGrad, __global float* accumUpdate,
    const float rho, const float epsilon, const float weightDecay, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float oneMinusRho = 1.0f - rho;
    float ag = rho * accumGrad[i] + oneMinusRho * grad * grad;
    accumGrad[i] = ag;
    float dx = sqrt(accumUpdate[i] + epsilon) / sqrt(ag + epsilon) * grad;
    accumUpdate[i] = rho * accumUpdate[i] + oneMinusRho * dx * dx;
    param[i] -= dx;
}

__kernel void sparse_amsgrad_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* m, __global float* v, __global float* vMax,
    const float learningRate, const float beta1, const float beta2, const float epsilon,
    const float weightDecay, const int step, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float mVal = beta1 * m[i] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[i] + (1.0f - beta2) * grad * grad;
    m[i] = mVal;
    v[i] = vVal;
    float vMaxNew = fmax(vMax[i], vVal);
    vMax[i] = vMaxNew;
    float mHat = mVal / (ocl_opt_bias_correction(beta1, (float)step));
    float vHat = vMaxNew / (ocl_opt_bias_correction(beta2, (float)step));
    param[i] -= learningRate * mHat / (sqrt(vHat) + epsilon);
}

__kernel void sparse_adamax_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* m, __global float* u,
    const float learningRate, const float beta1, const float beta2, const float epsilon,
    const float weightDecay, const int step, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float mVal = beta1 * m[i] + (1.0f - beta1) * grad;
    float uVal = fmax(beta2 * u[i], fabs(grad));
    m[i] = mVal;
    u[i] = uVal;
    float lrAdj = learningRate / (ocl_opt_bias_correction(beta1, (float)step));
    param[i] -= lrAdj * mVal / (uVal + epsilon);
}

__kernel void sparse_lion_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* m,
    const float learningRate, const float beta1, const float beta2, const float weightDecay, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    float c = beta1 * m[i] + (1.0f - beta1) * grad;
    float update = (c > 0.0f) ? 1.0f : ((c < 0.0f) ? -1.0f : 0.0f);
    if (weightDecay > 0.0f) update += weightDecay * param[i];
    param[i] -= learningRate * update;
    m[i] = beta2 * m[i] + (1.0f - beta2) * grad;
}

__kernel void sparse_nadam_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* m, __global float* v,
    const float learningRate, const float beta1, const float beta2, const float epsilon,
    const float weightDecay, const int step, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float mVal = beta1 * m[i] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[i] + (1.0f - beta2) * grad * grad;
    m[i] = mVal;
    v[i] = vVal;
    float bc1 = ocl_opt_bias_correction(beta1, (float)step);
    float bc1Next = ocl_opt_bias_correction(beta1, (float)(step + 1));
    float bc2 = ocl_opt_bias_correction(beta2, (float)step);
    float mHat = beta1 * (mVal / bc1Next) + (1.0f - beta1) * grad / bc1;   // Dozat 2016 Alg. 2; see nadam_update
    float vHat = vVal / bc2;
    param[i] -= learningRate * mHat / (sqrt(vHat) + epsilon);
}

__kernel void sparse_ftrl_update(
    __global float* param, __global const float* indices, __global const float* values,
    __global float* z, __global float* n,
    const float learningRate, const float l1Reg, const float l2Reg, const float beta, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    float nOld = n[i];
    float nNew = nOld + grad * grad;
    n[i] = nNew;
    float sigma = (sqrt(nNew) - sqrt(nOld)) / learningRate;
    z[i] += grad - sigma * param[i];
    float zVal = z[i];
    if (fabs(zVal) <= l1Reg) {
        param[i] = 0.0f;
    } else {
        float sign = (zVal > 0.0f) ? 1.0f : -1.0f;
        param[i] = (sign * l1Reg - zVal) / ((beta + sqrt(nNew)) / learningRate + l2Reg);
    }
}

__kernel void sparse_proximal_l1_update(
    __global float* param, __global const float* indices, __global const float* values,
    const float learningRate, const float l1Strength, const int nnz, const int param_size)
{
    const int k = get_global_id(0);
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float p = param[i] - learningRate * values[k];
    float threshold = learningRate * l1Strength;
    if (p > threshold)       param[i] = p - threshold;
    else if (p < -threshold) param[i] = p + threshold;
    else                     param[i] = 0.0f;
}

// Global-norm clip, the OpenCL port of CUDA's multi-tensor kernels: one work-group of 256 per tensor (the host
// launches global = local = 256). Each work-item strides the tensor; work-item 0 then adds the group's partials, in
// order, to acc[0] (the sum of squares) and acc[1] (the sum of (x * 2^-80)^2), or sets acc[1] to NaN when any element
// was not finite. Launches on one queue run in order, so the accumulation needs no atomics and is deterministic.
// Finiteness is tested on the exponent bits: fast-relaxed-math may fold isfinite() to true.
// The scaled sum carries a norm past the float range: when acc[0] overflows (the sum is at least 2^128) the scaled sum
// is at least 2^-32, a normal float, and it cannot itself overflow below ~4e9 elements at FLT_MAX. Squares of elements
// under 2^17 vanish from it: at most n * 2^34 against a sum of at least 2^128.
__kernel void tensor_sum_squares_accumulate(__global const float* x, const int n, __global float* acc)
{
    __local float partial[256];
    __local float scaled[256];
    __local uint flags[256];
    const int lid = get_local_id(0);
    const float down = as_float(0x17800000u); // 2^-80, exact
    float v = 0.0f, w = 0.0f;
    uint bad = 0u;
    for (int i = lid; i < n; i += 256)
    {
        const float e = x[i];
        const float d = e * down;
        v += e * e;
        w += d * d;
        bad |= (as_uint(e) & 0x7f800000u) == 0x7f800000u ? 1u : 0u;
    }
    partial[lid] = v;
    scaled[lid] = w;
    flags[lid] = bad;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0)
    {
        float s = 0.0f, t = 0.0f;
        uint f = 0u;
        for (int j = 0; j < 256; j++) { s += partial[j]; t += scaled[j]; f |= flags[j]; }
        acc[0] += s;
        // NaN stays NaN by its bits, not by arithmetic propagation.
        acc[1] = (f != 0u || (as_uint(acc[1]) & 0x7f800000u) == 0x7f800000u) ? as_float(0x7fc00000u) : acc[1] + t;
    }
}

// The accumulated (float sum, scaled sum) as the double IDeviceScalarOps and the guarded updates read: NaN when any
// element was not finite (the scaled sum is NaN), the scaled sum times 2^160 when only the float sum overflowed (every
// element finite: the finite value CUDA's double accumulation gives), else the float sum exactly. Built from bits, so
// the device needs no double support. Writing DBL_MAX for an overflow made the clip coefficient ~0 and erased the
// gradients, where CUDA scales a 3e19 element to ~0.7.
__kernel void sum_squares_finish_double(__global float* acc)
{
    if (get_global_id(0) != 0) return;
    const uint u = as_uint(acc[0]);
    const uint e = (u >> 23) & 0xffu, mant = u & 0x7fffffu;
    const uint su = as_uint(acc[1]);
    const uint se = (su >> 23) & 0xffu, smant = su & 0x7fffffu;
    uint hi, lo;
    if (se == 0xffu) { hi = 0x7ff80000u; lo = 0u; }
    else if (e == 0xffu)
    {
        // The scaled sum is >= 2^-32 here, so normal; re-bias its exponent by the 2^160 the scaling removed.
        hi = se == 0u ? 0x7fefffffu : ((se + 896u + 160u) << 20) | (smant >> 3);
        lo = se == 0u ? 0xffffffffu : smant << 29;
    }
    else if (e == 0u && mant == 0u) { hi = 0u; lo = 0u; }
    else if (e == 0u)
    {
        // A subnormal float: normalise its mantissa into the double's.
        const int shift = (int)clz(mant) - 8;
        const uint m = (mant << shift) & 0x7fffffu;
        hi = ((uint)(1 - shift - 127 + 1023) << 20) | (m >> 3);
        lo = m << 29;
    }
    else { hi = ((e + 896u) << 20) | (mant >> 3); lo = mant << 29; }
    acc[0] = as_float(lo);
    acc[1] = as_float(hi);
}

// PyTorch clip_grad_norm_ coefficient: min(1, maxNorm / (norm + 1e-6)), from the double sum_squares_finish_double
// wrote. The norm is taken from the double's exponent and mantissa (sum = m * 2^k, norm = sqrt(m) * 2^(k/2)), so a sum
// past the float range -- carried by the finish from the scaled sum -- gives the coefficient CUDA's double norm does.
// Narrowing the sum to a float made it infinite and left those gradients unscaled. A non-finite norm (any element NaN or infinite) leaves the gradients unscaled (1).
__kernel void clip_scale_from_sum_squares(__global const float* acc, const float maxNorm, __global float* scale)
{
    if (get_global_id(0) != 0) return;
    const uint lo = as_uint(acc[0]), hi = as_uint(acc[1]);
    const uint ef = (hi >> 20) & 0x7ffu;
    float c = 1.0f;
    if (ef == 0u) c = maxNorm / 1e-6f;
    else if (ef != 0x7ffu)
    {
        int k = (int)ef - 1023;
        float m = as_float(0x3f800000u | ((hi & 0xfffffu) << 3) | (lo >> 29));
        if ((k & 1) != 0) { m *= 2.0f; k -= 1; }
        const int h = k / 2;
        const float root = sqrt(m);
        c = h < 64 ? maxNorm / (ldexp(root, h) + 1e-6f) : ldexp(maxNorm / root, -h);
    }
    scale[0] = c < 1.0f ? c : 1.0f;
}

// x[i] *= scale[0], in place.
__kernel void scale_by_device_scalar_inplace(__global float* x, const int n, __global const float* scale)
{
    const int i = get_global_id(0);
    if (i < n) x[i] *= scale[0];
}";
    }

    /// <summary>
    /// The kernels that must see NaN and infinity in float data (the global-norm clip's sum of squares, its finish into
    /// the guard's double and the clip scale), which the backend builds with NaN-preserving flags. The guarded updates
    /// read the guard as integers and keep the aggressive build, so they match the unguarded updates bit for bit.
    /// </summary>
    public static string[] GetFiniteGuardKernelNames() => new[]
    {
        "tensor_sum_squares_accumulate", "sum_squares_finish_double", "clip_scale_from_sum_squares",
    };

    /// <summary>
    /// Gets the list of kernel names for compilation.
    /// </summary>
    public static string[] GetKernelNames()
    {
        return new[]
        {
            "sgd_momentum_update",            "tensor_sum_squares_accumulate",
            "clip_scale_from_sum_squares",   "sum_squares_finish_double",
            "sgd_update_guarded",            "adam_update_guarded",            "adamw_update_guarded",
            "scale_by_device_scalar_inplace",

            "sgd_update",
            "adam_update",
            "adamw_update",
            "sgd_momentum_update_vec4",
            "sgd_update_vec4",
            "adam_update_vec4",
            "adamw_update_vec4",
            "adam_bf16_update",
            "adamw_bf16_update",
            "adam8bit_update",
            "rmsprop_update",
            "adagrad_update",
            "nag_update",
            "lamb_update",
            "adadelta_update",
            "amsgrad_update",
            "adamax_update",
            "lion_update",
            "nadam_update",
            "ftrl_update",
            "proximal_l1_update",
            "sparse_sgd_update",
            "sparse_sgd_momentum_update",
            "sparse_adam_update",
            "sparse_adamw_update",
            "sparse_rmsprop_update",
            "sparse_adagrad_update",
            "sparse_nag_update",
            "sparse_adadelta_update",
            "sparse_amsgrad_update",
            "sparse_adamax_update",
            "sparse_lion_update",
            "sparse_nadam_update",
            "sparse_ftrl_update",
            "sparse_proximal_l1_update"
        };
    }
}
