// Copyright (c) CrowdTrainer LLC. All rights reserved.
// HIP GPU kernels for gradient-based optimizers.
// Provides element-wise parameter updates for various optimization algorithms.

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

/// <summary>
/// HIP GPU kernels for gradient-based optimizers.
/// These kernels enable GPU-resident training by keeping parameters
/// and optimizer state entirely on the GPU during training.
/// </summary>
internal static class HipOptimizerKernels
{
    /// <summary>
    /// Gets all optimizer kernel sources.
    /// </summary>
    public static string GetSource()
    {
        return Compilation.DynamicQuantizationCodebook.KernelPrelude(Compilation.DynamicQuantizationCodebook.KernelLanguage.CudaHip) + @"
// ===========================================================================
// HIP OPTIMIZER KERNELS
// ===========================================================================

// 1 - beta^t without cancellation (see CudaOptimizerKernels.bias_correction): powf's relative error, subtracted from 1,
// grows by 1/(1 - beta), 1000x for beta2 = 0.999 at step 1.
__device__ __forceinline__ float hip_opt_bias_correction(float beta, float t)
{
    // beta = 0 (a valid Adam setting): 1 - 0^t = 1 for t >= 1, without relying on log(0) = -inf.
    if (beta <= 0.0f) return 1.0f;
    return -expm1f(t * log1pf(-(1.0f - beta)));
}

__device__ __forceinline__ float bf16_to_float(unsigned short x)
{
    unsigned int bits = ((unsigned int)x) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ unsigned short float_to_bf16_rne(float x)
{
    unsigned int bits = __float_as_uint(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (unsigned short)((bits >> 16) | 0x0040u);
    }
    unsigned int rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return (unsigned short)((bits + rounding) >> 16);
}

// ---------------------------------------------------------------------------
// SGD with momentum update
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void sgd_momentum_update(
    float* param, const float* gradient, float* velocity,
    float learningRate, float momentum, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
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
// Vanilla SGD update (no momentum)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void sgd_body(float* param, const float* gradient, float learningRate, float weightDecay,
    int idx)
{
    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    param[idx] -= learningRate * grad;
}

// The device-side finiteness guard (#1519): a double in the guard buffer's first eight bytes (the multi-tensor sum of
// squares, NaN when any gradient is not finite), read as its high word's exponent bits so the test survives fast math.
__device__ __forceinline__ bool guard_not_finite(const unsigned int* guard)
{
    return (guard[1] & 0x7ff00000u) == 0x7ff00000u;
}

extern ""C"" __global__ __launch_bounds__(256) void sgd_update(
    float* param, const float* gradient,
    float learningRate, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    sgd_body(param, gradient, learningRate, weightDecay, idx);
}

// sgd_update that writes nothing when the guard is not finite (IMultiTensorGpuOptimizerBackend's guarded update).
extern ""C"" __global__ __launch_bounds__(256) void sgd_update_guarded(
    float* param, const float* gradient,
    float learningRate, float weightDecay, int size, const unsigned int* guard)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size || guard_not_finite(guard)) return;
    sgd_body(param, gradient, learningRate, weightDecay, idx);
}

// ---------------------------------------------------------------------------
// Adam optimizer update
// ---------------------------------------------------------------------------
__device__ __forceinline__ void adam_body(float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int idx)
{
    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    m[idx] = mVal;
    v[idx] = vVal;

    float mHat = mVal / (hip_opt_bias_correction(beta1, (float)step));
    float vHat = vVal / (hip_opt_bias_correction(beta2, (float)step));

    param[idx] -= learningRate * mHat / (sqrtf(vHat) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void adam_update(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    adam_body(param, gradient, m, v, learningRate, beta1, beta2, epsilon, weightDecay, step, idx);
}

extern ""C"" __global__ __launch_bounds__(256) void adam_update_guarded(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size, const unsigned int* guard)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size || guard_not_finite(guard)) return;
    adam_body(param, gradient, m, v, learningRate, beta1, beta2, epsilon, weightDecay, step, idx);
}

// ---------------------------------------------------------------------------
// AdamW optimizer update (decoupled weight decay)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void adamw_body(float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon, float weightDecay, int step, int idx)
{
    float grad = gradient[idx];

    // Decoupled weight decay
    if (weightDecay > 0.0f) {
        param[idx] *= (1.0f - learningRate * weightDecay);
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    m[idx] = mVal;
    v[idx] = vVal;

    float mHat = mVal / (hip_opt_bias_correction(beta1, (float)step));
    float vHat = vVal / (hip_opt_bias_correction(beta2, (float)step));

    param[idx] -= learningRate * mHat / (sqrtf(vHat) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void adamw_update(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    adamw_body(param, gradient, m, v, learningRate, beta1, beta2, epsilon, weightDecay, step, idx);
}

extern ""C"" __global__ __launch_bounds__(256) void adamw_update_guarded(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size, const unsigned int* guard)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size || guard_not_finite(guard)) return;
    adamw_body(param, gradient, m, v, learningRate, beta1, beta2, epsilon, weightDecay, step, idx);
}

// 128-bit float4 vectorized optimizer kernels with host-precomputed double-precision bias corrections
extern ""C"" __global__ __launch_bounds__(256) void sgd_momentum_update_vec4(
    float* param, const float* gradient, float* velocity,
    float learningRate, float momentum, float weightDecay, int size)
{
    int vecIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int vecCount = size >> 2;
    if (vecIdx < vecCount) {
        float4 p = reinterpret_cast<float4*>(param)[vecIdx];
        float4 g = reinterpret_cast<const float4*>(gradient)[vecIdx];
        float4 v = reinterpret_cast<float4*>(velocity)[vecIdx];
        if (weightDecay > 0.0f) {
            g.x += weightDecay * p.x; g.y += weightDecay * p.y;
            g.z += weightDecay * p.z; g.w += weightDecay * p.w;
        }
        v.x = momentum * v.x + g.x; v.y = momentum * v.y + g.y;
        v.z = momentum * v.z + g.z; v.w = momentum * v.w + g.w;
        p.x -= learningRate * v.x; p.y -= learningRate * v.y;
        p.z -= learningRate * v.z; p.w -= learningRate * v.w;
        reinterpret_cast<float4*>(velocity)[vecIdx] = v;
        reinterpret_cast<float4*>(param)[vecIdx] = p;
        return;
    }
    int tailIdx = (vecCount << 2) + (vecIdx - vecCount);
    if (tailIdx < size) {
        float p = param[tailIdx];
        float g = gradient[tailIdx];
        if (weightDecay > 0.0f) g += weightDecay * p;
        float v = momentum * velocity[tailIdx] + g;
        velocity[tailIdx] = v;
        param[tailIdx] = p - learningRate * v;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void sgd_update_vec4(
    float* param, const float* gradient,
    float learningRate, float weightDecay, int size)
{
    int vecIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int vecCount = size >> 2;
    if (vecIdx < vecCount) {
        float4 p = reinterpret_cast<float4*>(param)[vecIdx];
        float4 g = reinterpret_cast<const float4*>(gradient)[vecIdx];
        if (weightDecay > 0.0f) {
            g.x += weightDecay * p.x; g.y += weightDecay * p.y;
            g.z += weightDecay * p.z; g.w += weightDecay * p.w;
        }
        p.x -= learningRate * g.x; p.y -= learningRate * g.y;
        p.z -= learningRate * g.z; p.w -= learningRate * g.w;
        reinterpret_cast<float4*>(param)[vecIdx] = p;
        return;
    }
    int tailIdx = (vecCount << 2) + (vecIdx - vecCount);
    if (tailIdx < size) {
        float p = param[tailIdx];
        float g = gradient[tailIdx];
        if (weightDecay > 0.0f) g += weightDecay * p;
        param[tailIdx] = p - learningRate * g;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void adam_update_vec4(
    float* param, const float* gradient, float* m, float* v,
    float stepSize, float beta1, float oneMinusBeta1,
    float beta2, float oneMinusBeta2, float invBc2,
    float epsilon, float weightDecay, int size)
{
    int vecIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int vecCount = size >> 2;
    if (vecIdx < vecCount) {
        float4 p = reinterpret_cast<float4*>(param)[vecIdx];
        float4 g = reinterpret_cast<const float4*>(gradient)[vecIdx];
        float4 mv = reinterpret_cast<float4*>(m)[vecIdx];
        float4 vv = reinterpret_cast<float4*>(v)[vecIdx];
        if (weightDecay > 0.0f) {
            g.x += weightDecay * p.x; g.y += weightDecay * p.y;
            g.z += weightDecay * p.z; g.w += weightDecay * p.w;
        }
        mv.x = beta1 * mv.x + oneMinusBeta1 * g.x; mv.y = beta1 * mv.y + oneMinusBeta1 * g.y;
        mv.z = beta1 * mv.z + oneMinusBeta1 * g.z; mv.w = beta1 * mv.w + oneMinusBeta1 * g.w;
        vv.x = beta2 * vv.x + oneMinusBeta2 * g.x * g.x; vv.y = beta2 * vv.y + oneMinusBeta2 * g.y * g.y;
        vv.z = beta2 * vv.z + oneMinusBeta2 * g.z * g.z; vv.w = beta2 * vv.w + oneMinusBeta2 * g.w * g.w;
        p.x -= stepSize * mv.x / (sqrtf(vv.x * invBc2) + epsilon);
        p.y -= stepSize * mv.y / (sqrtf(vv.y * invBc2) + epsilon);
        p.z -= stepSize * mv.z / (sqrtf(vv.z * invBc2) + epsilon);
        p.w -= stepSize * mv.w / (sqrtf(vv.w * invBc2) + epsilon);
        reinterpret_cast<float4*>(m)[vecIdx] = mv;
        reinterpret_cast<float4*>(v)[vecIdx] = vv;
        reinterpret_cast<float4*>(param)[vecIdx] = p;
        return;
    }
    int tailIdx = (vecCount << 2) + (vecIdx - vecCount);
    if (tailIdx < size) {
        float p = param[tailIdx];
        float g = gradient[tailIdx];
        if (weightDecay > 0.0f) g += weightDecay * p;
        float mv = beta1 * m[tailIdx] + oneMinusBeta1 * g;
        float vv = beta2 * v[tailIdx] + oneMinusBeta2 * g * g;
        m[tailIdx] = mv;
        v[tailIdx] = vv;
        param[tailIdx] = p - stepSize * mv / (sqrtf(vv * invBc2) + epsilon);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void adamw_update_vec4(
    float* param, const float* gradient, float* m, float* v,
    float stepSize, float decayFactor, float beta1, float oneMinusBeta1,
    float beta2, float oneMinusBeta2, float invBc2,
    float epsilon, int size)
{
    int vecIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int vecCount = size >> 2;
    if (vecIdx < vecCount) {
        float4 p = reinterpret_cast<float4*>(param)[vecIdx];
        float4 g = reinterpret_cast<const float4*>(gradient)[vecIdx];
        float4 mv = reinterpret_cast<float4*>(m)[vecIdx];
        float4 vv = reinterpret_cast<float4*>(v)[vecIdx];
        p.x *= decayFactor; p.y *= decayFactor; p.z *= decayFactor; p.w *= decayFactor;
        mv.x = beta1 * mv.x + oneMinusBeta1 * g.x; mv.y = beta1 * mv.y + oneMinusBeta1 * g.y;
        mv.z = beta1 * mv.z + oneMinusBeta1 * g.z; mv.w = beta1 * mv.w + oneMinusBeta1 * g.w;
        vv.x = beta2 * vv.x + oneMinusBeta2 * g.x * g.x; vv.y = beta2 * vv.y + oneMinusBeta2 * g.y * g.y;
        vv.z = beta2 * vv.z + oneMinusBeta2 * g.z * g.z; vv.w = beta2 * vv.w + oneMinusBeta2 * g.w * g.w;
        p.x -= stepSize * mv.x / (sqrtf(vv.x * invBc2) + epsilon);
        p.y -= stepSize * mv.y / (sqrtf(vv.y * invBc2) + epsilon);
        p.z -= stepSize * mv.z / (sqrtf(vv.z * invBc2) + epsilon);
        p.w -= stepSize * mv.w / (sqrtf(vv.w * invBc2) + epsilon);
        reinterpret_cast<float4*>(m)[vecIdx] = mv;
        reinterpret_cast<float4*>(v)[vecIdx] = vv;
        reinterpret_cast<float4*>(param)[vecIdx] = p;
        return;
    }
    int tailIdx = (vecCount << 2) + (vecIdx - vecCount);
    if (tailIdx < size) {
        float p = param[tailIdx] * decayFactor;
        float g = gradient[tailIdx];
        float mv = beta1 * m[tailIdx] + oneMinusBeta1 * g;
        float vv = beta2 * v[tailIdx] + oneMinusBeta2 * g * g;
        m[tailIdx] = mv;
        v[tailIdx] = vv;
        param[tailIdx] = p - stepSize * mv / (sqrtf(vv * invBc2) + epsilon);
    }
}

// ---------------------------------------------------------------------------
// Adam optimizer update with bfloat16 moment storage
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void adam_bf16_update(
    float* param, const float* gradient, unsigned short* m, unsigned short* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }
    float oldM = step <= 1 ? 0.0f : bf16_to_float(m[idx]);
    float oldV = step <= 1 ? 0.0f : bf16_to_float(v[idx]);
    float mVal = beta1 * oldM + (1.0f - beta1) * grad;
    float vVal = beta2 * oldV + (1.0f - beta2) * grad * grad;
    m[idx] = float_to_bf16_rne(mVal);
    v[idx] = float_to_bf16_rne(vVal);

    float mHat = mVal / (hip_opt_bias_correction(beta1, (float)step));
    float vHat = vVal / (hip_opt_bias_correction(beta2, (float)step));

    param[idx] -= learningRate * mHat / (sqrtf(vHat) + epsilon);
}

// ---------------------------------------------------------------------------
// AdamW optimizer update with bfloat16 moment storage
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void adamw_bf16_update(
    float* param, const float* gradient, unsigned short* m, unsigned short* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        param[idx] *= (1.0f - learningRate * weightDecay);
    }

    float oldM = step <= 1 ? 0.0f : bf16_to_float(m[idx]);
    float oldV = step <= 1 ? 0.0f : bf16_to_float(v[idx]);
    float mVal = beta1 * oldM + (1.0f - beta1) * grad;
    float vVal = beta2 * oldV + (1.0f - beta2) * grad * grad;
    m[idx] = float_to_bf16_rne(mVal);
    v[idx] = float_to_bf16_rne(vVal);

    float mHat = mVal / (hip_opt_bias_correction(beta1, (float)step));
    float vHat = vVal / (hip_opt_bias_correction(beta2, (float)step));

    param[idx] -= learningRate * mHat / (sqrtf(vHat) + epsilon);
}

// ---------------------------------------------------------------------------
// 8-bit Adam blockwise dynamic quantization. One HIP block per quant block.
// mQ / vQ are indices into the signed / unsigned dynamic codebooks (ADAM8_S / ADAM8_U), scaled by the block absmax.
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void adam8bit_update(
    float* param, const float* gradient,
    unsigned char* mQ, unsigned char* vQ,
    float* mScales, float* vScales,
    float learningRate, float beta1, float beta2, float epsilon,
    float oneMinusBeta1, float oneMinusBeta2, float biasCorrection1, float biasCorrection2,
    int blockSize, int paramLength, int numBlocks, float weightDecay, int decoupled)
{
    int blk = blockIdx.x;
    if (blk >= numBlocks) return;
    int start = blk * blockSize;
    int endIdx = start + blockSize; if (endIdx > paramLength) endIdx = paramLength;
    int firstStep = (biasCorrection1 <= oneMinusBeta1 + 1e-7f) && (biasCorrection2 <= oneMinusBeta2 + 1e-7f); /* both corrections must indicate step 1 — bc1 alone is always-true when beta1==0, wrongly discarding v history every step */
    float mScale = firstStep ? 0.0f : mScales[blk];
    float vScale = firstStep ? 0.0f : vScales[blk];

    __shared__ float sMaxM[256];
    __shared__ float sMaxV[256];

    float locM = 0.0f, locV = 0.0f;
    for (int i = start + threadIdx.x; i < endIdx; i += blockDim.x) {
        float m_i = firstStep ? 0.0f : adam8_dec_s(mQ[i]) * mScale;
        float v_i = firstStep ? 0.0f : adam8_dec_u(vQ[i]) * vScale;
        float g = decoupled ? gradient[i] : gradient[i] + weightDecay * param[i];
        float newM = beta1 * m_i + oneMinusBeta1 * g;
        float newV = beta2 * v_i + oneMinusBeta2 * (g * g);
        locM = fmaxf(locM, fabsf(newM));
        locV = fmaxf(locV, fabsf(newV));
    }
    sMaxM[threadIdx.x] = locM; sMaxV[threadIdx.x] = locV;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sMaxM[threadIdx.x] = fmaxf(sMaxM[threadIdx.x], sMaxM[threadIdx.x + s]);
            sMaxV[threadIdx.x] = fmaxf(sMaxV[threadIdx.x], sMaxV[threadIdx.x + s]);
        }
        __syncthreads();
    }
    // Block-wise dynamic quantization: scale = block absmax, value = nearest codebook entry (linear /127 and
    // /255 rounded small second moments to zero and exploded the update).
    float newMScale = fmax(sMaxM[0], 1e-30f);
    float newVScale = fmax(sMaxV[0], 1e-30f);
    if (threadIdx.x == 0) { mScales[blk] = newMScale; vScales[blk] = newVScale; }
    __syncthreads();

    for (int i = start + threadIdx.x; i < endIdx; i += blockDim.x) {
        float m_i = firstStep ? 0.0f : adam8_dec_s(mQ[i]) * mScale;
        float v_i = firstStep ? 0.0f : adam8_dec_u(vQ[i]) * vScale;
        float g = decoupled ? gradient[i] : gradient[i] + weightDecay * param[i];
        float newM = beta1 * m_i + oneMinusBeta1 * g;
        float newV = beta2 * v_i + oneMinusBeta2 * (g * g);

        float mHat = newM / biasCorrection1;
        float vHat = newV / biasCorrection2;
        param[i] = (decoupled ? param[i] * (1.0f - learningRate * weightDecay) : param[i])
            - learningRate * mHat / (sqrtf(vHat) + epsilon);

        mQ[i] = (unsigned char)adam8_enc_s(newM / newMScale);
        vQ[i] = (unsigned char)adam8_enc_u(newV / newVScale);
    }
}

// ---------------------------------------------------------------------------
// RMSprop optimizer update
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void rmsprop_update(
    float* param, const float* gradient, float* squaredAvg,
    float learningRate, float rho, float epsilon, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float sqAvg = rho * squaredAvg[idx] + (1.0f - rho) * grad * grad;
    squaredAvg[idx] = sqAvg;

    param[idx] -= learningRate * grad / (sqrtf(sqAvg) + epsilon);
}

// ---------------------------------------------------------------------------
// Adagrad optimizer update
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void adagrad_update(
    float* param, const float* gradient, float* accumulatedGrad,
    float learningRate, float epsilon, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float accum = accumulatedGrad[idx] + grad * grad;
    accumulatedGrad[idx] = accum;

    param[idx] -= learningRate * grad / (sqrtf(accum) + epsilon);
}

// ---------------------------------------------------------------------------
// Nesterov Accelerated Gradient (NAG) optimizer update
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void nag_update(
    float* param, const float* gradient, float* velocity,
    float learningRate, float momentum, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float v = velocity[idx];
    float vNew = momentum * v - learningRate * grad;
    velocity[idx] = vNew;

    param[idx] += momentum * vNew - learningRate * grad;
}

// ---------------------------------------------------------------------------
// LAMB optimizer update
// Note: LAMB requires layer-wise trust ratio computation (||w|| / ||update||).
// The trust ratio must be pre-computed externally and passed to this kernel.
// Set trustRatio=1.0f to disable trust ratio scaling (degenerates to AdamW).
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void lamb_update(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, float trustRatio, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float p = param[idx];

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    m[idx] = mVal;
    v[idx] = vVal;

    float mHat = mVal / (hip_opt_bias_correction(beta1, (float)step));
    float vHat = vVal / (hip_opt_bias_correction(beta2, (float)step));

    float adamUpdate = mHat / (sqrtf(vHat) + epsilon);
    float update = adamUpdate + weightDecay * p;

    // Apply trust ratio scaling (LAMB's layer-wise adaptive learning rate)
    param[idx] = p - learningRate * trustRatio * update;
}

// ---------------------------------------------------------------------------
// AdaDelta optimizer update
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void adadelta_update(
    float* param, const float* gradient, float* accumGrad, float* accumUpdate,
    float rho, float epsilon, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float ag = rho * accumGrad[idx] + (1.0f - rho) * grad * grad;
    accumGrad[idx] = ag;

    float rmsUpdate = sqrtf(accumUpdate[idx] + epsilon);
    float rmsGrad = sqrtf(ag + epsilon);
    float update = (rmsUpdate / rmsGrad) * grad;

    accumUpdate[idx] = rho * accumUpdate[idx] + (1.0f - rho) * update * update;

    param[idx] -= update;
}

// ---------------------------------------------------------------------------
// AMSGrad optimizer update
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void amsgrad_update(
    float* param, const float* gradient, float* m, float* v, float* vMax,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    v[idx] = vVal;

    float vMaxVal = fmaxf(vMax[idx], vVal);
    vMax[idx] = vMaxVal;

    float beta2PowBc = hip_opt_bias_correction(beta2, (float)step);
    float mHat = mVal / (hip_opt_bias_correction(beta1, (float)step));
    float vMaxHat = vMaxVal / beta2PowBc;

    param[idx] -= learningRate * mHat / (sqrtf(vMaxHat) + epsilon);
}

// ---------------------------------------------------------------------------
// AdaMax optimizer update
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void adamax_update(
    float* param, const float* gradient, float* m, float* u,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    float uVal = fmaxf(beta2 * u[idx], fabsf(grad));
    u[idx] = uVal;

    float biasCorrection = hip_opt_bias_correction(beta1, (float)step);

    param[idx] -= (learningRate / biasCorrection) * mVal / (uVal + epsilon);
}

// ---------------------------------------------------------------------------
// Lion optimizer update (Evolved Sign Momentum)
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void lion_update(
    float* param, const float* gradient, float* m,
    float learningRate, float beta1, float beta2, float weightDecay, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float mVal = m[idx];

    float interp = beta1 * mVal + (1.0f - beta1) * grad;
    float update = (interp > 0.0f) ? 1.0f : ((interp < 0.0f) ? -1.0f : 0.0f);

    m[idx] = beta2 * mVal + (1.0f - beta2) * grad;

    if (weightDecay > 0.0f) {
        update += weightDecay * param[idx];
    }

    param[idx] -= learningRate * update;
}

// ---------------------------------------------------------------------------
// Nadam optimizer update (Nesterov-accelerated Adam)
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void nadam_update(
    float* param, const float* gradient, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    if (weightDecay > 0.0f) {
        grad += weightDecay * param[idx];
    }

    float mVal = beta1 * m[idx] + (1.0f - beta1) * grad;
    m[idx] = mVal;

    float vVal = beta2 * v[idx] + (1.0f - beta2) * grad * grad;
    v[idx] = vVal;

    float beta1PowBc = hip_opt_bias_correction(beta1, (float)step);
    float beta1PowNextBc = hip_opt_bias_correction(beta1, (float)(step + 1));
    float beta2PowBc = hip_opt_bias_correction(beta2, (float)step);
    float vHat = vVal / beta2PowBc;

    // Nadam (Dozat 2016, Alg. 2, constant mu = beta1): the momentum look-ahead uses the NEXT step's bias
    // correction (1 - beta1^(t+1)), the current gradient this step's (1 - beta1^t). Matches PyTorch NAdam at
    // constant momentum and FusedOptimizer.NadamUpdateSimd.
    float mNesterov = beta1 * mVal / beta1PowNextBc + (1.0f - beta1) * grad / beta1PowBc;

    param[idx] -= learningRate * mNesterov / (sqrtf(vHat) + epsilon);
}

// ---------------------------------------------------------------------------
// FTRL optimizer update
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void ftrl_update(
    float* param, const float* gradient, float* z, float* n,
    float learningRate, float l1Reg, float l2Reg, float beta, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float grad = gradient[idx];
    float nVal = n[idx];
    float zVal = z[idx];
    float pVal = param[idx];

    float nNew = nVal + grad * grad;
    n[idx] = nNew;

    float sigma = (sqrtf(nNew) - sqrtf(nVal)) / learningRate;

    zVal = zVal + grad - sigma * pVal;
    z[idx] = zVal;

    float zSign = (zVal > 0.0f) ? 1.0f : ((zVal < 0.0f) ? -1.0f : 0.0f);
    float zAbs = fabsf(zVal);

    if (zAbs <= l1Reg) {
        param[idx] = 0.0f;
    } else {
        float denom = (beta + sqrtf(nNew)) / learningRate + l2Reg;
        param[idx] = -zSign * (zAbs - l1Reg) / denom;
    }
}

// ---------------------------------------------------------------------------
// Proximal gradient (ISTA) update with L1 soft-thresholding
// ---------------------------------------------------------------------------
extern ""C"" __global__ __launch_bounds__(256) void proximal_l1_update(
    float* param, const float* gradient,
    float learningRate, float l1Strength, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float tmp = param[idx] - learningRate * gradient[idx];
    float mag = fabsf(tmp) - (learningRate * l1Strength);
    if (mag <= 0.0f) {
        param[idx] = 0.0f;
    } else {
        float signTmp = (tmp > 0.0f) ? 1.0f : -1.0f;
        param[idx] = signTmp * mag;
    }
}

__device__ __forceinline__ int decode_sparse_index(float raw, int param_size)
{
    int bitcast = __float_as_int(raw);
    if (bitcast >= 0 && bitcast < param_size) return bitcast;
    // Validate in the FLOAT domain before the (int) cast — (int)raw is undefined for NaN/Inf or
    // out-of-int-range values on the device. Only convert once raw is finite, non-negative, in range
    // and integral.
    if (isfinite(raw) && raw >= 0.0f && raw < (float)param_size && raw == truncf(raw)) return (int)raw;
    return -1;
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_sgd_update(
    float* param, const float* indices, const float* values,
    float learningRate, float weightDecay, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    param[i] -= learningRate * grad;
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_sgd_momentum_update(
    float* param, const float* indices, const float* values, float* velocity,
    float learningRate, float momentum, float weightDecay, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float v = momentum * velocity[i] + grad;
    velocity[i] = v;
    param[i] -= learningRate * v;
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_adam_update(
    float* param, const float* indices, const float* values, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float mVal = beta1 * m[i] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[i] + (1.0f - beta2) * grad * grad;
    m[i] = mVal;
    v[i] = vVal;
    float mHat = mVal / (hip_opt_bias_correction(beta1, (float)step));
    float vHat = vVal / (hip_opt_bias_correction(beta2, (float)step));
    param[i] -= learningRate * mHat / (sqrtf(vHat) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_adamw_update(
    float* param, const float* indices, const float* values, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    float p = param[i];
    if (weightDecay > 0.0f) p -= learningRate * weightDecay * p;
    float mVal = beta1 * m[i] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[i] + (1.0f - beta2) * grad * grad;
    m[i] = mVal;
    v[i] = vVal;
    float mHat = mVal / (hip_opt_bias_correction(beta1, (float)step));
    float vHat = vVal / (hip_opt_bias_correction(beta2, (float)step));
    param[i] = p - learningRate * mHat / (sqrtf(vHat) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_rmsprop_update(
    float* param, const float* indices, const float* values, float* squaredAvg,
    float learningRate, float rho, float epsilon, float weightDecay, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float sq = rho * squaredAvg[i] + (1.0f - rho) * grad * grad;
    squaredAvg[i] = sq;
    param[i] -= learningRate * grad / (sqrtf(sq) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_adagrad_update(
    float* param, const float* indices, const float* values, float* accum,
    float learningRate, float epsilon, float weightDecay, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float a = accum[i] + grad * grad;
    accum[i] = a;
    param[i] -= learningRate * grad / (sqrtf(a) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_nag_update(
    float* param, const float* indices, const float* values, float* velocity,
    float learningRate, float momentum, float weightDecay, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float vOld = velocity[i];
    float vNew = momentum * vOld + grad;
    velocity[i] = vNew;
    param[i] -= learningRate * ((1.0f + momentum) * vNew - momentum * vOld);
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_adadelta_update(
    float* param, const float* indices, const float* values,
    float* accumGrad, float* accumUpdate,
    float rho, float epsilon, float weightDecay, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float oneMinusRho = 1.0f - rho;
    float ag = rho * accumGrad[i] + oneMinusRho * grad * grad;
    accumGrad[i] = ag;
    float dx = sqrtf(accumUpdate[i] + epsilon) / sqrtf(ag + epsilon) * grad;
    accumUpdate[i] = rho * accumUpdate[i] + oneMinusRho * dx * dx;
    param[i] -= dx;
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_amsgrad_update(
    float* param, const float* indices, const float* values,
    float* m, float* v, float* vMax,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float mVal = beta1 * m[i] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[i] + (1.0f - beta2) * grad * grad;
    m[i] = mVal;
    v[i] = vVal;
    float vMaxNew = fmaxf(vMax[i], vVal);
    vMax[i] = vMaxNew;
    float mHat = mVal / (hip_opt_bias_correction(beta1, (float)step));
    float vHat = vMaxNew / (hip_opt_bias_correction(beta2, (float)step));
    param[i] -= learningRate * mHat / (sqrtf(vHat) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_adamax_update(
    float* param, const float* indices, const float* values,
    float* m, float* u,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float mVal = beta1 * m[i] + (1.0f - beta1) * grad;
    float uVal = fmaxf(beta2 * u[i], fabsf(grad));
    m[i] = mVal;
    u[i] = uVal;
    float lrAdj = learningRate / (hip_opt_bias_correction(beta1, (float)step));
    param[i] -= lrAdj * mVal / (uVal + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_lion_update(
    float* param, const float* indices, const float* values, float* m,
    float learningRate, float beta1, float beta2, float weightDecay, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    float c = beta1 * m[i] + (1.0f - beta1) * grad;
    float update = (c > 0.0f) ? 1.0f : ((c < 0.0f) ? -1.0f : 0.0f);
    if (weightDecay > 0.0f) update += weightDecay * param[i];
    param[i] -= learningRate * update;
    m[i] = beta2 * m[i] + (1.0f - beta2) * grad;
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_nadam_update(
    float* param, const float* indices, const float* values, float* m, float* v,
    float learningRate, float beta1, float beta2, float epsilon,
    float weightDecay, int step, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    if (weightDecay > 0.0f) grad += weightDecay * param[i];
    float mVal = beta1 * m[i] + (1.0f - beta1) * grad;
    float vVal = beta2 * v[i] + (1.0f - beta2) * grad * grad;
    m[i] = mVal;
    v[i] = vVal;
    float bc1 = hip_opt_bias_correction(beta1, (float)step);
    float bc1Next = hip_opt_bias_correction(beta1, (float)(step + 1));
    float bc2 = hip_opt_bias_correction(beta2, (float)step);
    float mHat = beta1 * (mVal / bc1Next) + (1.0f - beta1) * grad / bc1;   // Dozat 2016 Alg. 2; see nadam_update
    float vHat = vVal / bc2;
    param[i] -= learningRate * mHat / (sqrtf(vHat) + epsilon);
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_ftrl_update(
    float* param, const float* indices, const float* values, float* z, float* n,
    float learningRate, float l1Reg, float l2Reg, float beta, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float grad = values[k];
    float nOld = n[i];
    float nNew = nOld + grad * grad;
    n[i] = nNew;
    float sigma = (sqrtf(nNew) - sqrtf(nOld)) / learningRate;
    z[i] += grad - sigma * param[i];
    float zVal = z[i];
    if (fabsf(zVal) <= l1Reg) {
        param[i] = 0.0f;
    } else {
        float sign = (zVal > 0.0f) ? 1.0f : -1.0f;
        param[i] = (sign * l1Reg - zVal) / ((beta + sqrtf(nNew)) / learningRate + l2Reg);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void sparse_proximal_l1_update(
    float* param, const float* indices, const float* values,
    float learningRate, float l1Strength, int nnz, int param_size)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nnz) return;
    int i = decode_sparse_index(indices[k], param_size); if (i < 0) return;
    float p = param[i] - learningRate * values[k];
    float threshold = learningRate * l1Strength;
    if (p > threshold)       param[i] = p - threshold;
    else if (p < -threshold) param[i] = p + threshold;
    else                     param[i] = 0.0f;
}
";
    }

    /// <summary>
    /// Gets the list of kernel names for compilation.
    /// </summary>
    public static string[] GetKernelNames()
    {
        return new[]
        {
            "sgd_momentum_update",
            "sgd_update",
            "adam_update",
            "adamw_update",
            "sgd_momentum_update_vec4",
            "sgd_update_vec4",
            "adam_update_vec4",
            "adamw_update_vec4",
            "sgd_update_guarded",
            "adam_update_guarded",
            "adamw_update_guarded",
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
