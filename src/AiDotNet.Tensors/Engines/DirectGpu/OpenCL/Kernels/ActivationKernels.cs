// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Activation function kernels for neural network layers.
// Works on ALL .NET versions including .NET Framework 4.6.2.

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels
{
    /// <summary>
    /// GPU kernels for common activation functions.
    /// </summary>
    internal static class ActivationKernels
    {
        /// <summary>
        /// Gets all activation kernel sources.
        /// </summary>
        public static string GetSource()
        {
            return ExactFloatKernels.OpenCl + PackedFloatLibrary.OpenCl + @"
// ===========================================================================
// Fast exp4 — Cephes-style polynomial approximation for float4.
// ~0.01% relative error, 3-5x faster than hardware exp() on most GPUs.
// Uses range reduction: exp(x) = 2^n * exp(r) where r = x - n*ln2, |r| < ln2/2
// Then exp(r) via 6th-order minimax polynomial.
// ===========================================================================
inline float4 fast_exp4(float4 x) {
    // Clamp to avoid inf/nan
    x = clamp(x, (float4)(-87.3f), (float4)(88.7f));
    // Range reduction: n = round(x / ln2), r = x - n * ln2
    const float4 LOG2E = (float4)(1.44269504088896f);
    const float4 LN2_HI = (float4)(0.693359375f);
    const float4 LN2_LO = (float4)(-2.12194440e-4f);
    float4 n = rint(x * LOG2E);
    float4 r = x - n * LN2_HI - n * LN2_LO;
    // Polynomial: exp(r) ~ 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120 + r^6/720
    float4 r2 = r * r;
    float4 p = (float4)(1.0f/720.0f);
    p = p * r + (float4)(1.0f/120.0f);
    p = p * r + (float4)(1.0f/24.0f);
    p = p * r + (float4)(1.0f/6.0f);
    p = p * r + (float4)(0.5f);
    p = p * r + (float4)(1.0f);
    p = p * r + (float4)(1.0f);
    // Reconstruct: exp(x) = 2^n * exp(r) via IEEE 754 exponent manipulation
    int4 ni = convert_int4(n);
    // ldexp(p, n) = p * 2^n
    p = p * as_float4((ni + 127) << 23);
    return p;
}

inline float fast_exp1(float x) {
    x = clamp(x, -87.3f, 88.7f);
    float n = rint(x * 1.44269504088896f);
    float r = x - n * 0.693359375f - n * (-2.12194440e-4f);
    float r2 = r * r;
    float p = 1.0f/720.0f;
    p = p * r + 1.0f/120.0f;
    p = p * r + 1.0f/24.0f;
    p = p * r + 1.0f/6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    int ni = convert_int(n);
    return p * as_float((ni + 127) << 23);
}

// ===========================================================================
// ACTIVATION KERNELS
// ===========================================================================

// ReLU: max(0, x) — NaN-preserving.
// fmax(0, NaN) returns 0 in OpenCL because NaN compares as less-than,
// silently zeroing incoming NaN values. CPU ReluNaNSafe* preserves NaN
// as a debugging signal — match that contract here too.
//
// NaN is detected by reinterpreting the float bits, NOT by isnan()/float
// comparison: the program is built with -cl-finite-math-only (see
// OpenClBuildOptions.OptimizationFlags), which lets the compiler assume no
// NaN/Inf exists and fold isnan(x) to constant-false — silently defeating a
// select()/ternary that depends on it. The integer test below survives those
// flags because it operates on the raw bit pattern: a float is NaN iff its
// exponent is all-ones and the mantissa is non-zero, i.e. (bits & 0x7fffffff)
// exceeds 0x7f800000 (the bit pattern of +Inf).
__kernel void relu(
    __global const float* input,
    __global float* output,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 x = vload4(idx, input);
        float4 m = fmax((float4)(0.0f), x);
        // Vector relational ops return a signed int vector (-1 per true lane);
        // select() picks x (the NaN) where the lane's MSB is set, m otherwise.
        int4 nanMask = (as_uint4(x) & (uint4)(0x7fffffffu)) > (uint4)(0x7f800000u);
        vstore4(select(m, x, nanMask), idx, output);
    } else {
        for (int i = idx4; i < size; i++) {
            float v = input[i];
            uint bits = as_uint(v) & 0x7fffffffu;
            output[i] = (bits > 0x7f800000u) ? v : fmax(0.0f, v);
        }
    }
}

// Leaky ReLU: x > 0 ? x : alpha * x
__kernel void leaky_relu(
    __global const float* input,
    __global float* output,
    const float alpha,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 x = vload4(idx, input);
        vstore4(select(x * alpha, x, isgreater(x, (float4)(0.0f))), idx, output);
    } else {
        for (int i = idx4; i < size; i++) { float x = input[i]; output[i] = x > 0.0f ? x : alpha * x; }
    }
}

// Sigmoid: 1 / (1 + exp(-x))
__kernel void sigmoid(
    __global const float* input,
    __global float* output,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 x = vload4(idx, input);
        vstore4((float4)(1.0f) / ((float4)(1.0f) + fast_exp4(-x)), idx, output);
    } else {
        for (int i = idx4; i < size; i++) output[i] = 1.0f / (1.0f + fast_exp1(-input[i]));
    }
}

// Tanh: clamp to [-20, 20] to avoid NaN, then use hardware tanh. clamp of a NaN is undefined (fmax/fmin return the
// bound, so tanh(NaN) came back -1); select keeps a NaN input as the result.
__kernel void tanh_activation(
    __global const float* input,
    __global float* output,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 v = vload4(idx, input);
        float4 y = tanh(clamp(v, (float4)(-20.0f), (float4)(20.0f)));
        vstore4(select(y, v, isnan(v)), idx, output);
    } else {
        for (int i = idx4; i < size; i++) { float v = input[i]; output[i] = isnan(v) ? v : tanh(clamp(v, -20.0f, 20.0f)); }
    }
}

// GELU (Gaussian Error Linear Unit) - approximation
// 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
__kernel void gelu(
    __global const float* input,
    __global float* output,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    const float SQRT_2_OVER_PI = 0.7978845608f;
    const float COEFF = 0.044715f;
    if (idx4 + 3 < size) {
        float4 x = vload4(idx, input);
        float4 x3 = x * x * x;
        float4 inner = SQRT_2_OVER_PI * (x + COEFF * x3);
        vstore4(0.5f * x * ((float4)(1.0f) + tanh(inner)), idx, output);
    } else {
        for (int i = idx4; i < size; i++) {
            float x = input[i]; float x3 = x * x * x;
            output[i] = 0.5f * x * (1.0f + tanh(SQRT_2_OVER_PI * (x + COEFF * x3)));
        }
    }
}

// Swish: x * sigmoid(x) = x / (1 + exp(-x))
__kernel void swish(
    __global const float* input,
    __global float* output,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 x = vload4(idx, input);
        vstore4(x / ((float4)(1.0f) + fast_exp4(-x)), idx, output);
    } else {
        for (int i = idx4; i < size; i++) { float x = input[i]; output[i] = x / (1.0f + fast_exp1(-x)); }
    }
}

// Softmax (per batch row) — multi-workgroup for large feature dimensions
// For features <= 4096: single workgroup per row (low overhead)
// For features > 4096: multiple workgroups per row with global max/sum scratch
__kernel void softmax(
    __global const float* input,
    __global float* output,
    const int batchSize,
    const int features,
    __local float* localBuf)
{
    const int batch = get_group_id(0);
    const int lid = get_local_id(0);
    const int localSize = get_local_size(0);

    if (batch >= batchSize) return;

    __global const float* rowIn = input + batch * features;
    __global float* rowOut = output + batch * features;

    // Phase 1: Each thread finds max over its strided elements (float4 vectorized)
    float threadMax = -INFINITY;
    int f = lid * 4;
    for (; f + 3 < features; f += localSize * 4) {
        float4 v = vload4(0, rowIn + f);
        threadMax = fmax(threadMax, fmax(fmax(v.x, v.y), fmax(v.z, v.w)));
    }
    for (int i = (features / 4) * 4 + lid; i < features; i += localSize) {
        if (i < features) threadMax = fmax(threadMax, rowIn[i]);
    }

    // Reduce max across workgroup
    localBuf[lid] = threadMax;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = localSize >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) localBuf[lid] = fmax(localBuf[lid], localBuf[lid + stride]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float rowMax = localBuf[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 2: Each thread computes exp and partial sum (float4 vectorized)
    float threadSum = 0.0f;
    f = lid * 4;
    for (; f + 3 < features; f += localSize * 4) {
        float4 v = vload4(0, rowIn + f);
        float4 e = fast_exp4(v - (float4)(rowMax));
        vstore4(e, 0, rowOut + f);
        threadSum += e.x + e.y + e.z + e.w;
    }
    for (int i = (features / 4) * 4 + lid; i < features; i += localSize) {
        if (i < features) { float e = fast_exp1(rowIn[i] - rowMax); rowOut[i] = e; threadSum += e; }
    }

    // Reduce sum across workgroup
    localBuf[lid] = threadSum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = localSize >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) localBuf[lid] += localBuf[lid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float rowSum = localBuf[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // Phase 3: Normalize (float4 vectorized)
    float invSum = 1.0f / rowSum;
    f = lid * 4;
    for (; f + 3 < features; f += localSize * 4) {
        vstore4(vload4(0, rowOut + f) * invSum, 0, rowOut + f);
    }
    for (int i = (features / 4) * 4 + lid; i < features; i += localSize) {
        if (i < features) rowOut[i] *= invSum;
    }
}

// ===========================================================================
// ELEMENT-WISE OPERATIONS (float4-vectorized for 4x memory throughput)
// Each work item processes 4 floats via 128-bit loads/stores.
// Scalar tail handles sizes not divisible by 4.
// ===========================================================================

// Vector addition: C = A + B
__kernel void add_vectors(
    __global const float* A,
    __global const float* B,
    __global float* C,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 a = vload4(idx, A);
        float4 b = vload4(idx, B);
        vstore4(a + b, idx, C);
    } else {
        for (int i = idx4; i < size; i++) C[i] = A[i] + B[i];
    }
}

// Vector subtraction: C = A - B
__kernel void subtract_vectors(
    __global const float* A,
    __global const float* B,
    __global float* C,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 a = vload4(idx, A);
        float4 b = vload4(idx, B);
        vstore4(a - b, idx, C);
    } else {
        for (int i = idx4; i < size; i++) C[i] = A[i] - B[i];
    }
}

// Vector multiplication: C = A * B (element-wise)
__kernel void multiply_vectors(
    __global const float* A,
    __global const float* B,
    __global float* C,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 a = vload4(idx, A);
        float4 b = vload4(idx, B);
        vstore4(a * b, idx, C);
    } else {
        for (int i = idx4; i < size; i++) C[i] = A[i] * B[i];
    }
}

// Vector division: C = A / B (element-wise)
__kernel void divide_vectors(
    __global const float* A,
    __global const float* B,
    __global float* C,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 a = vload4(idx, A);
        float4 b = vload4(idx, B);
        vstore4(a / b, idx, C);
    } else {
        for (int i = idx4; i < size; i++) C[i] = A[i] / B[i];
    }
}

// Vector min: C = a < b ? a : b (the CPU engine's x86 MINPS), decided and selected on the bit patterns: fmin flushed
// subnormals under fast math and dropped a NaN the CPU returns. See ExactFloatKernels.
__kernel void min_vectors(
    __global const float* A,
    __global const float* B,
    __global float* C,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    __global const uint* a = (__global const uint*)A;
    __global const uint* b = (__global const uint*)B;
    __global uint* c = (__global uint*)C;
    if (idx4 + 3 < size) {
        uint4 va = vload4(idx, a);
        uint4 vb = vload4(idx, b);
        vstore4((uint4)(xf_min(va.x, vb.x), xf_min(va.y, vb.y), xf_min(va.z, vb.z), xf_min(va.w, vb.w)), idx, c);
    } else {
        for (int i = idx4; i < size; i++) c[i] = xf_min(a[i], b[i]);
    }
}

// Vector max: C = a > b ? a : b (the CPU engine's x86 MAXPS), exact on the bit patterns.
__kernel void max_vectors(
    __global const float* A,
    __global const float* B,
    __global float* C,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    __global const uint* a = (__global const uint*)A;
    __global const uint* b = (__global const uint*)B;
    __global uint* c = (__global uint*)C;
    if (idx4 + 3 < size) {
        uint4 va = vload4(idx, a);
        uint4 vb = vload4(idx, b);
        vstore4((uint4)(xf_max(va.x, vb.x), xf_max(va.y, vb.y), xf_max(va.z, vb.z), xf_max(va.w, vb.w)), idx, c);
    } else {
        for (int i = idx4; i < size; i++) c[i] = xf_max(a[i], b[i]);
    }
}

// Scalar multiplication: B = A * scalar
__kernel void scale_vector(
    __global const float* A,
    __global float* B,
    const float scalar,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 a = vload4(idx, A);
        vstore4(a * scalar, idx, B);
    } else {
        for (int i = idx4; i < size; i++) B[i] = A[i] * scalar;
    }
}

// In-place multiply of every element by a DEVICE-resident scalar (scalar[0]). OpenCL counterpart of the
// CUDA scale_by_device_scalar; one element per work-item (global size == size).
__kernel void scale_by_device_scalar(__global float* buf, __global const float* scalar, const int size) {
    const int idx = get_global_id(0);
    if (idx < size) buf[idx] *= scalar[0];
}

// Absolute value: the sign bit cleared, so a subnormal survives where a flushing fabs would zero it.
__kernel void abs_vector(__global const float* A, __global float* B, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    __global const uint* a = (__global const uint*)A;
    __global uint* b = (__global uint*)B;
    if (idx4 + 3 < size) { vstore4(vload4(idx, a) & (uint4)(0x7FFFFFFFu), idx, b); }
    else { for (int i = idx4; i < size; i++) b[i] = xf_abs(a[i]); }
}

// Exponential
__kernel void exp_vector(__global const float* A, __global float* B, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) { vstore4(exp(vload4(idx, A)), idx, B); }
    else { for (int i = idx4; i < size; i++) B[i] = exp(A[i]); }
}

// Natural log
__kernel void log_vector(__global const float* A, __global float* B, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) { vstore4(log(vload4(idx, A)), idx, B); }
    else { for (int i = idx4; i < size; i++) B[i] = log(A[i]); }
}

// Base-2 log
__kernel void log2_vector(__global const float* A, __global float* B, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) { vstore4(log2(vload4(idx, A)), idx, B); }
    else { for (int i = idx4; i < size; i++) B[i] = log2(A[i]); }
}

// Base-2 exp
__kernel void exp2_vector(__global const float* A, __global float* B, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) { vstore4(exp2(vload4(idx, A)), idx, B); }
    else { for (int i = idx4; i < size; i++) B[i] = exp2(A[i]); }
}

// Base-10 exp
__kernel void exp10_vector(__global const float* A, __global float* B, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) { float4 a = vload4(idx, A); vstore4(exp(a * (float4)(2.302585093f)), idx, B); }
    else { for (int i = idx4; i < size; i++) B[i] = exp(A[i] * 2.302585093f); }
}

// exp(x) - 1 through the built-in, which keeps a small x's digits (exp(x) - 1.0f keeps only a few of them)
__kernel void expm1_vector(__global const float* A, __global float* B, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) { vstore4(expm1(vload4(idx, A)), idx, B); }
    else { for (int i = idx4; i < size; i++) B[i] = expm1(A[i]); }
}

// log(1 + x)
__kernel void log1p_vector(__global const float* A, __global float* B, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) { vstore4(log1p(vload4(idx, A)), idx, B); }
    else { for (int i = idx4; i < size; i++) B[i] = log1p(A[i]); }
}

// Square root
__kernel void sqrt_vector(__global const float* A, __global float* B, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) { vstore4(sqrt(vload4(idx, A)), idx, B); }
    else { for (int i = idx4; i < size; i++) B[i] = sqrt(A[i]); }
}

// Sign: 1, -1, or +0 for both zeros and NaN (the CPU engine's SIMD sign), decided on the bit pattern so a subnormal
// keeps its sign under fast math.
__kernel void sign_vector(__global const float* A, __global float* B, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    __global const uint* a = (__global const uint*)A;
    __global uint* b = (__global uint*)B;
    for (int i = idx4; i < idx4 + 4 && i < size; i++) b[i] = xf_sign(a[i]);
}

// Power with scalar exponent
__kernel void power_scalar(
    __global const float* A,
    __global float* B,
    const float exponent,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    const float x = A[idx];
    // Some pow implementations route through log2(x), which is invalid for a
    // negative x even when the exponent is integral. Compute the magnitude
    // from |x| and restore the sign for odd exponents.
    if (x < 0.0f && exponent == trunc(exponent))
    {
        const float magnitude = pow(-x, exponent);
        B[idx] = (fmod(fabs(exponent), 2.0f) == 1.0f) ? -magnitude : magnitude;
    }
    else
    {
        B[idx] = pow(x, exponent);
    }
}

// ===========================================================================
// TRIGONOMETRIC OPERATIONS
// ===========================================================================

// Sine
__kernel void sin_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = sin(A[idx]);
}

// Cosine
__kernel void cos_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = cos(A[idx]);
}

// Tangent
__kernel void tan_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = tan(A[idx]);
}

// Arc sine
__kernel void asin_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = asin(A[idx]);
}

// Arc cosine
__kernel void acos_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = acos(A[idx]);
}

// Arc tangent
__kernel void atan_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = atan(A[idx]);
}

// ===========================================================================
// HYPERBOLIC OPERATIONS
// ===========================================================================

// Hyperbolic sine
__kernel void sinh_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = sinh(A[idx]);
}

// Hyperbolic cosine
__kernel void cosh_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = cosh(A[idx]);
}

// Inverse hyperbolic sine
__kernel void asinh_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = asinh(A[idx]);
}

// Inverse hyperbolic cosine
__kernel void acosh_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = acosh(A[idx]);
}

// Inverse hyperbolic tangent
__kernel void atanh_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = atanh(A[idx]);
}

// ===========================================================================
// ADDITIONAL UNARY OPERATIONS
// ===========================================================================

// Reciprocal: 1/x
__kernel void reciprocal_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = 1.0f / A[idx];
}

// Cube root
__kernel void cbrt_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = cbrt(A[idx]);
}

// Base-10 log
__kernel void log10_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = log10(A[idx]);
}

// Negate: the IEEE negate, the sign bit flipped on the bits, so a subnormal is never flushed (amin = -max(-x) relies
// on it).
__kernel void negate_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    ((__global uint*)B)[idx] = ((__global const uint*)A)[idx] ^ 0x80000000u;
}

// Floor
__kernel void floor_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = floor(A[idx]);
}

// Ceiling
__kernel void ceil_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = ceil(A[idx]);
}

// Round
__kernel void round_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = rint(A[idx]);   // half to even, as the CPU and torch.round; round() rounds halves away from zero
}

// Truncate
__kernel void trunc_vector(
    __global const float* A,
    __global float* B,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    B[idx] = trunc(A[idx]);
}

// ===========================================================================
// BROADCAST OPERATIONS
// ===========================================================================

// Bias addition with broadcast: C[i,j] = A[i,j] + bias[j]
// Broadcasts bias vector (N elements) across M rows
__kernel void bias_add(
    __global const float* A,
    __global const float* bias,
    __global float* C,
    const int M,
    const int N)
{
    const int row = get_global_id(0);
    const int col = get_global_id(1);
    if (row >= M || col >= N) return;

    const int idx = row * N + col;
    C[idx] = A[idx] + bias[col];
}

// A dense layer's epilogue in place, one pass: C[i, j] = act(C[i, j] + bias[j]) over row-major [M, N], one element per
// work item in order (coalesced; bias_add's 2D grid put consecutive work items a row apart). Each activation is the
// scalar form of its own kernel above (relu, gelu, sigmoid, tanh_activation, swish, leaky_relu), so the result is the
// bias add then the activation, bit for bit. mode: 0 none, 1 ReLU, 2 GELU, 3 sigmoid, 4 tanh, 5 swish, 6 leaky ReLU.
__kernel void bias_activation(
    __global float* C,
    __global const float* bias,
    const int M,
    const int N,
    const int mode,
    const float alpha)
{
    const int idx = get_global_id(0);
    if (idx >= M * N) return;
    float x = C[idx] + bias[idx % N];
    if (mode == 1) {
        uint bits = as_uint(x) & 0x7fffffffu;
        x = (bits > 0x7f800000u) ? x : fmax(0.0f, x);
    } else if (mode == 2) {
        const float SQRT_2_OVER_PI = 0.7978845608f;
        const float COEFF = 0.044715f;
        float x3 = x * x * x;
        x = 0.5f * x * (1.0f + tanh(SQRT_2_OVER_PI * (x + COEFF * x3)));
    } else if (mode == 3) {
        x = 1.0f / (1.0f + fast_exp1(-x));
    } else if (mode == 4) {
        x = tanh(clamp(x, -20.0f, 20.0f));
    } else if (mode == 5) {
        x = x / (1.0f + fast_exp1(-x));
    } else if (mode == 6) {
        x = x > 0.0f ? x : alpha * x;
    }
    C[idx] = x;
}

// Conv2D bias add in NCHW format: output[b,c,h,w] += bias[c]
// Memory layout: output is [batch, channels, height, width] in row-major order
__kernel void conv2d_bias_add(
    __global float* output,
    __global const float* bias,
    const int batch,
    const int channels,
    const int spatialSize)
{
    const int idx = get_global_id(0);
    const int totalSize = batch * channels * spatialSize;
    if (idx >= totalSize) return;
    const int channel = (idx / spatialSize) % channels;
    // Keeps subnormals on a device that flushes them (pk_add_keep), as the CPU does.
    output[idx] = pk_add_keep(output[idx], bias[channel]);
}

// ===========================================================================
// ADDITIONAL FORWARD ACTIVATIONS
// ===========================================================================

// Mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
__kernel void mish(
    __global const float* input,
    __global float* output,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float x = input[idx];
    // Numerically stable softplus
    float sp = x > 20.0f ? x : (x < -20.0f ? exp(x) : log(1.0f + exp(x)));
    output[idx] = x * tanh(sp);
}

// Softplus: ln(1 + exp(x))
__kernel void softplus(
    __global const float* input,
    __global float* output,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float x = input[idx];
    // max(x, 0) + log1p(exp(-|x|)): exp never sees a positive argument, so no input overflows to +inf.
    output[idx] = fmax(x, 0.0f) + log1p(exp(-fabs(x)));
}

// HardSwish: x * clamp(x + 3, 0, 6) / 6
__kernel void hardswish(
    __global const float* input,
    __global float* output,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float x = input[idx];
    float inner = x + 3.0f;
    inner = fmax(0.0f, fmin(6.0f, inner));
    output[idx] = x * inner / 6.0f;
}

// SELU: scale * (x > 0 ? x : alpha * (exp(x) - 1))
// With scale = 1.0507 and alpha = 1.6733
__kernel void selu(
    __global const float* input,
    __global float* output,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    const float scale = 1.0507009873554804934193349852946f;
    const float alpha = 1.6732632423543772848170429916717f;

    float x = input[idx];
    output[idx] = scale * (x > 0.0f ? x : alpha * (exp(x) - 1.0f));
}

// HardSigmoid: clamp((x + 3) / 6, 0, 1)
__kernel void hardsigmoid(
    __global const float* input,
    __global float* output,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float x = input[idx];
    output[idx] = fmax(0.0f, fmin(1.0f, (x + 3.0f) / 6.0f));
}

// HardTanh: clamp(x, minVal, maxVal), the same signature as the CUDA/HIP kernel
__kernel void hardtanh(
    __global const float* input,
    __global float* output,
    const float minVal,
    const float maxVal,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    // The CPU's x < lo ? lo : (x > hi ? hi : x), on bits: NaN stays NaN and -0 keeps its sign.
    output[idx] = as_float(xf_clamp(as_uint(input[idx]), as_uint(minVal), as_uint(maxVal)));
}

// ===========================================================================
// ACTIVATION BACKWARD KERNELS
// ===========================================================================

// ReLU backward: grad * (x > 0 ? 1 : 0)
__kernel void relu_backward(
    __global const float* gradOutput,
    __global const float* input,
    __global float* gradInput,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    gradInput[idx] = input[idx] > 0.0f ? gradOutput[idx] : 0.0f;
}

// Leaky ReLU backward: grad * (x > 0 ? 1 : alpha)
__kernel void leaky_relu_backward(
    __global const float* gradOutput,
    __global const float* input,
    __global float* gradInput,
    const float alpha,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float x = input[idx];
    gradInput[idx] = gradOutput[idx] * (x > 0.0f ? 1.0f : alpha);
}





// Mish backward
__kernel void mish_backward(
    __global const float* gradOutput,
    __global const float* input,
    __global float* gradInput,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float x = input[idx];
    // Numerically stable softplus
    float sp = x > 20.0f ? x : (x < -20.0f ? exp(x) : log(1.0f + exp(x)));
    float tanh_sp = tanh(sp);
    float sig = 1.0f / (1.0f + exp(-x));
    float sech2_sp = 1.0f - tanh_sp * tanh_sp;
    float dmish = tanh_sp + x * sech2_sp * sig;
    gradInput[idx] = gradOutput[idx] * dmish;
}

// Softplus backward: grad * sigmoid(x)
__kernel void softplus_backward(
    __global const float* gradOutput,
    __global const float* input,
    __global float* gradInput,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float x = input[idx];
    // sigmoid(x) from e = exp(-|x|) <= 1: 1/(1+e) for x >= 0, e/(1+e) below, so exp never overflows.
    float e = exp(-fabs(x));
    float sig = (x >= 0.0f ? 1.0f : e) / (1.0f + e);
    gradInput[idx] = gradOutput[idx] * sig;
}

// HardSwish backward
__kernel void hardswish_backward(
    __global const float* gradOutput,
    __global const float* input,
    __global float* gradInput,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float x = input[idx];
    float grad;
    if (x < -3.0f) {
        grad = 0.0f;
    } else if (x > 3.0f) {
        grad = 1.0f;
    } else {
        // Divided on the bits: fast math divides by a reciprocal, and -0.5 at the kink came out -0.49999997.
        grad = as_float(pk_fdiv(as_uint(2.0f * x + 3.0f), 0x40C00000u));
    }
    gradInput[idx] = pk_mul_keep(gradOutput[idx], grad);
}

// SELU backward
__kernel void selu_backward(
    __global const float* gradOutput,
    __global const float* input,
    __global float* gradInput,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    const float scale = 1.0507009873554804934193349852946f;
    const float alpha = 1.6732632423543772848170429916717f;

    float x = input[idx];
    // #775: use >= to match CpuEngine (deriv = x >= 0 ? scale : scale*alpha*exp(x)); differs only at
    // exactly x==0 but keeps CPU/GPU bit-identical. Constants are hardcoded (kernel takes 4 args, not 6).
    float grad = x >= 0.0f ? scale : scale * alpha * exp(x);
    gradInput[idx] = gradOutput[idx] * grad;
}

// HardSigmoid backward
__kernel void hardsigmoid_backward(
    __global const float* gradOutput,
    __global const float* input,
    __global float* gradInput,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float x = input[idx];
    float grad = (x > -3.0f && x < 3.0f) ? (1.0f / 6.0f) : 0.0f;
    gradInput[idx] = gradOutput[idx] * grad;
}

// HardTanh backward: passes the gradient strictly inside (minVal, maxVal)
__kernel void hardtanh_backward(
    __global const float* gradOutput,
    __global const float* input,
    __global float* gradInput,
    const float minVal,
    const float maxVal,
    const int size)
{
    const int idx = get_global_id(0);
    if (idx >= size) return;

    float x = input[idx];
    float grad = (x > minVal && x < maxVal) ? 1.0f : 0.0f;
    gradInput[idx] = gradOutput[idx] * grad;
}

// ReLU6: min(max(0, x), 6)
__kernel void relu6(__global const float* input, __global float* output, const int size)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    // The CPU clamp(x, 0, 6) on bits: -0 stays -0 (-cl-no-signed-zeros let fmax return +0) and NaN stays NaN.
    output[idx] = as_float(xf_clamp(as_uint(input[idx]), 0u, 0x40C00000u));
}
__kernel void relu6_backward(__global const float* gradOutput, __global const float* input, __global float* gradInput, const int size)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    float x = input[idx]; gradInput[idx] = (x > 0.0f && x < 6.0f) ? gradOutput[idx] : 0.0f;
}
// PReLU
__kernel void prelu(__global const float* input, __global const float* alpha, __global float* output, const int size, const int alphaSize)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    float x = input[idx]; float a = alpha[idx % alphaSize];
    output[idx] = x >= 0.0f ? x : a * x;
}
__kernel void prelu_backward_input(__global const float* gradOutput, __global const float* input, __global const float* alpha, __global float* gradInput, const int size, const int alphaSize)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    float x = input[idx]; float a = alpha[idx % alphaSize];
    gradInput[idx] = x >= 0.0f ? gradOutput[idx] : a * gradOutput[idx];
}
// PReLU backward alpha: segmented reduction, one workitem per alpha channel
__kernel void prelu_backward_alpha(__global const float* gradOutput, __global const float* input, __global float* gradAlpha, const int size, const int alphaSize)
{
    const int c = get_global_id(0); if (c >= alphaSize) return;
    float sum = 0.0f;
    for (int i = c; i < size; i += alphaSize) {
        if (input[i] < 0.0f) sum += input[i] * gradOutput[i];
    }
    gradAlpha[c] = sum;
}
// RReLU
__kernel void rrelu(__global const float* input, __global const float* noise, __global float* output, const int size)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    float x = input[idx]; output[idx] = x >= 0.0f ? x : noise[idx] * x;
}
__kernel void rrelu_backward(__global const float* gradOutput, __global const float* input, __global const float* noise, __global float* gradInput, const int size)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    float x = input[idx]; gradInput[idx] = gradOutput[idx] * (x >= 0.0f ? 1.0f : noise[idx]);
}
// Threshold
__kernel void threshold_forward(__global const float* input, __global float* output, const float thresh, const float val, const int size)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    output[idx] = input[idx] > thresh ? input[idx] : val;
}
// Soft shrink: x - clamp(x, -lambda, lambda)
__kernel void soft_shrink_forward(__global const float* input, __global float* output, const float lam, const int size)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    float x = input[idx]; float c = -lam > x ? -lam : x; output[idx] = x - (lam < c ? lam : c);
}
__kernel void threshold_backward(__global const float* gradOutput, __global const float* input, __global float* gradInput, const float thresh, const int size)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    gradInput[idx] = input[idx] > thresh ? gradOutput[idx] : 0.0f;
}
// Reciprocal backward: -1/x^2
// #775: `input` here is the reciprocal OUTPUT y=1/x (what IEngine.ReciprocalBackward passes). The
// derivative d(1/x)/dx = -1/x^2 = -y^2, so grad = -gradOutput * y^2. The old kernel DIVIDED by y^2
// (-gradOutput / y^2) which is wrong; it was deliberately routed to CpuEngine. Multiply instead.
__kernel void reciprocal_backward(__global const float* gradOutput, __global const float* input, __global float* gradInput, const int size)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    // g * y first: y * y overflows float for |y| > 1.8e19 even when the derivative g * y^2 does not.
    float y = input[idx]; gradInput[idx] = -(gradOutput[idx] * y) * y;
}

__kernel void var_backward(__global const float* gradOutput, __global const float* input, __global const float* mean, __global float* gradInput, const int outerSize, const int reduceSize)
{
    const int idx = get_global_id(0); int total = outerSize * reduceSize; if (idx >= total) return;
    int outer = idx / reduceSize;
    gradInput[idx] = gradOutput[outer] * 2.0f * (input[idx] - mean[outer]) / (float)reduceSize;
}

__kernel void std_backward(__global const float* gradOutput, __global const float* input, __global const float* mean, __global const float* stddev, __global float* gradInput, const int outerSize, const int reduceSize)
{
    const int idx = get_global_id(0); int total = outerSize * reduceSize; if (idx >= total) return;
    int outer = idx / reduceSize; float s = max(stddev[outer], 1e-8f);
    gradInput[idx] = gradOutput[outer] * (input[idx] - mean[outer]) / ((float)reduceSize * s);
}

__kernel void masked_fill_backward(__global const float* gradOutput, __global const float* mask, __global float* gradInput, const int size)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    gradInput[idx] = (mask[idx] != 0.0f) ? 0.0f : gradOutput[idx];
}

__kernel void where_backward(__global const float* gradOutput, __global const float* condition, __global float* gradX, __global float* gradY, const int size)
{
    const int idx = get_global_id(0); if (idx >= size) return;
    float cond = condition[idx];
    gradX[idx] = (cond != 0.0f) ? gradOutput[idx] : 0.0f;
    gradY[idx] = (cond != 0.0f) ? 0.0f : gradOutput[idx];
}

__kernel void norm_backward(__global const float* gradOutput, __global const float* input, __global const float* norm, __global float* gradInput, const int outerSize, const int reduceSize)
{
    const int idx = get_global_id(0); int total = outerSize * reduceSize; if (idx >= total) return;
    int outer = idx / reduceSize; float n = max(norm[outer], 1e-8f);
    gradInput[idx] = gradOutput[outer] * input[idx] / n;
}

__kernel void logsumexp_backward(__global const float* gradOutput, __global const float* input, __global const float* lse, __global float* gradInput, const int outerSize, const int reduceSize)
{
    const int idx = get_global_id(0); int total = outerSize * reduceSize; if (idx >= total) return;
    int outer = idx / reduceSize;
    gradInput[idx] = gradOutput[outer] * exp(input[idx] - lse[outer]);
}

__kernel void avg_pool1d(__global const float* input, __global float* output, const int batch, const int channels, const int inLength, const int outLength, const int kernelSize, const int stride)
{
    const int idx = get_global_id(0); int total = batch * channels * outLength; if (idx >= total) return;
    int o = idx % outLength; int c = (idx / outLength) % channels; int b = idx / (outLength * channels);
    int inOff = (b * channels + c) * inLength;
    float sum = 0.0f; int cnt = 0;
    for (int k = 0; k < kernelSize; k++) { int pos = o * stride + k; if (pos < inLength) { sum += input[inOff + pos]; cnt++; } }
    output[idx] = cnt > 0 ? sum / (float)cnt : 0.0f;
}

__kernel void max_pool1d(__global const float* input, __global float* output, const int batch, const int channels, const int inLength, const int outLength, const int kernelSize, const int stride)
{
    const int idx = get_global_id(0); int total = batch * channels * outLength; if (idx >= total) return;
    int o = idx % outLength; int c = (idx / outLength) % channels; int b = idx / (outLength * channels);
    int inOff = (b * channels + c) * inLength;
    // The CPU max-pool rule on bit patterns: the window's first cell, then only a strictly greater one. The
    // -FLT_MAX seed answered -FLT_MAX for a -inf window, and max() dropped NaN and ordered the zeros its own way.
    uint maxBits = 0xFF800000u;
    int have = 0;
    for (int k = 0; k < kernelSize; k++) {
        int pos = o * stride + k;
        if (pos < inLength) {
            uint v = as_uint(input[inOff + pos]);
            if (!have || xf_gt(v, maxBits)) { maxBits = v; have = 1; }
        }
    }
    output[idx] = as_float(maxBits);
}

// Bilinear upsample — matches PyTorch's align_corners=False (the
// CpuEngine.TensorUpsampleBilinearInto convention). See
// CudaActivationKernels for the full rationale; the align_corners=True
// formula previously used here diverged from the CPU reference.
__kernel void bilinear_upsample2d(__global const float* input, __global float* output, const int batch, const int channels, const int inH, const int inW, const int outH, const int outW)
{
    const int idx = get_global_id(0); int total = batch * channels * outH * outW; if (idx >= total) return;
    int ow = idx % outW; int oh = (idx / outW) % outH; int c = (idx / (outW * outH)) % channels; int b = idx / (outW * outH * channels);
    float srcH = ((float)oh + 0.5f) * (float)inH / (float)outH - 0.5f;
    float srcW = ((float)ow + 0.5f) * (float)inW / (float)outW - 0.5f;
    int h0 = max(0, (int)floor(srcH));
    int w0 = max(0, (int)floor(srcW));
    int h1 = min(h0 + 1, inH - 1);
    int w1 = min(w0 + 1, inW - 1);
    float hd = srcH - (float)h0; float wd = srcW - (float)w0;
    if (hd < 0.0f) hd = 0.0f;
    if (wd < 0.0f) wd = 0.0f;
    int base_idx = (b * channels + c) * inH * inW;
    output[idx] = (1.0f-hd)*(1.0f-wd)*input[base_idx+h0*inW+w0] + (1.0f-hd)*wd*input[base_idx+h0*inW+w1] + hd*(1.0f-wd)*input[base_idx+h1*inW+w0] + hd*wd*input[base_idx+h1*inW+w1];
}

// CAS-based atomic float add for OpenCL (no native float atomics)
inline void atomic_add_float(__global volatile float* addr, float val) {
    union { unsigned int u; float f; } oldval, newval;
    do {
        oldval.f = *addr;
        newval.f = oldval.f + val;
    } while (atomic_cmpxchg((__global volatile unsigned int*)addr, oldval.u, newval.u) != oldval.u);
}

// scatter_mean: source[srcRow, col] is scattered into output[indices[srcRow], col]
// then divided by per-output-row count. The atomic_add_float CAS loop is FP-
// non-deterministic across runs (issue #382). When DeterministicMode is set,
// dispatch routes to scatter_mean_deterministic below.
__kernel void scatter_mean(__global const float* source, __global const int* indices, __global volatile float* output, __global volatile int* counts, const int sourceSize, const int featureSize, const int outputSize)
{
    const int idx = get_global_id(0); if (idx >= sourceSize) return;
    int row = idx / featureSize; int col = idx % featureSize;
    int targetRow = indices[row];
    // An index outside [0, outputSize) contributes nowhere, as the deterministic variant skips it.
    if (targetRow < 0 || targetRow >= outputSize) return;
    atomic_add_float(&output[targetRow * featureSize + col], source[idx]);
    if (col == 0) atomic_add(&counts[targetRow], 1);
}

// scatter_mean — bit-deterministic variant (issue #382).
// Transposes the work: one work-item per (dstRow, col) cell of the output. The
// work-item scans all source rows in fixed ascending order and accumulates
// contributions whose target row matches dstRow. No atomics; accumulation order
// is identical across runs.
//
// Cost: O(outputSize * featureSize * numSrcRows) vs the atomic kernel's
// O(sourceSize) = O(numSrcRows * featureSize). Trade-off matches the documented
// DeterministicMode contract.
__kernel void scatter_mean_deterministic(
    __global const float* source,
    __global const int* indices,
    __global float* output,
    __global int* counts,
    const int sourceSize,
    const int outputSize,
    const int featureSize)
{
    const int dstRow = get_global_id(0);
    const int col = get_global_id(1);
    if (dstRow >= outputSize || col >= featureSize) return;

    int numSrcRows = sourceSize / featureSize;
    float sum = 0.0f;
    int cnt = 0;
    for (int srcRow = 0; srcRow < numSrcRows; srcRow++) {
        if (indices[srcRow] == dstRow) {
            sum += source[srcRow * featureSize + col];
            if (col == 0) cnt++;
        }
    }
    // Match additive semantics of the non-deterministic atomic path so callers
    // that pre-seed `output`/`counts` (e.g. accumulating across multiple scatters)
    // see identical results in deterministic mode.
    output[dstRow * featureSize + col] += sum;
    if (col == 0) counts[dstRow] += cnt;
}

__kernel void scatter_mean_divide(__global float* output, __global const int* counts, const int outputSize, const int featureSize)
{
    const int idx = get_global_id(0); if (idx >= outputSize) return;
    int row = idx / featureSize; int cnt = counts[row];
    if (cnt > 0) output[idx] /= (float)cnt;
}

// ============================================================================
// Single-kernel fused softmax for large rows.
// All workgroups cooperate within ONE kernel launch:
//   Step 1: Each WG computes tile max + sum(exp(x-tileMax)) in local memory
//   Step 2: Last WG (via atomic counter) merges tile results to global max/sum
//   Step 3: All WGs spin-wait on ready flag, then normalize their tile in-place
// Zero kernel-launch overhead between phases. Only 1 clEnqueueNDRange call.
// ============================================================================
__kernel void softmax_fused(
    __global const float* input,
    __global float* output,
    __global volatile int* scratch, // layout: [maxBits[nG] | sumBits[nG] | counter | readyFlag | globalMaxBits | globalSumBits]
    const int rowOffset,
    const int features,
    const int numGroups,
    __local float* localBuf)
{
    const int gid = get_group_id(0);
    const int lid = get_local_id(0);
    const int localSize = get_local_size(0);

    // Thread 0 of WG 0 initializes scratch (avoids separate ZeroBuffer kernel launch)
    if (gid == 0 && lid == 0) {
        for (int i = 0; i < numGroups * 2 + 4; i++) scratch[i] = 0;
    }
    // All WGs must wait for scratch init via global memory fence
    if (lid == 0) mem_fence(CLK_GLOBAL_MEM_FENCE);
    barrier(CLK_LOCAL_MEM_FENCE);

    __global const float* row = input + rowOffset;
    __global float* rowOut = output + rowOffset;

    // Tile bounds for this workgroup
    int tileSize = (features + numGroups - 1) / numGroups;
    int tileStart = gid * tileSize;
    int tileEnd = min(tileStart + tileSize, features);

    // --- Step 1: Tile-local max ---
    float threadMax = -INFINITY;
    for (int f = tileStart + lid; f < tileEnd; f += localSize)
        threadMax = fmax(threadMax, row[f]);

    localBuf[lid] = threadMax;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = localSize >> 1; s > 0; s >>= 1) {
        if (lid < s) localBuf[lid] = fmax(localBuf[lid], localBuf[lid + s]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float tileMax = localBuf[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    // --- Step 1b: Tile-local exp sum ---
    float threadSum = 0.0f;
    for (int f = tileStart + lid; f < tileEnd; f += localSize)
        threadSum += fast_exp1(row[f] - tileMax);

    localBuf[lid] = threadSum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int s = localSize >> 1; s > 0; s >>= 1) {
        if (lid < s) localBuf[lid] += localBuf[lid + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float tileSum = localBuf[0];

    // --- Step 2: Thread 0 publishes tile results and last WG merges ---
    if (lid == 0) {
        // Store as int bits to use atomic-visible scratch (volatile int*)
        scratch[gid] = as_int(tileMax);
        scratch[numGroups + gid] = as_int(tileSum);

        // Memory fence to ensure all WGs see the writes
        mem_fence(CLK_GLOBAL_MEM_FENCE);

        // Atomic increment — last WG to arrive does the merge
        int counterIdx = numGroups * 2;
        int old = atomic_add(&scratch[counterIdx], 1);

        if (old == numGroups - 1) {
            // Last workgroup: merge all tile results
            float globalMax = as_float(scratch[0]);
            for (int i = 1; i < numGroups; i++)
                globalMax = fmax(globalMax, as_float(scratch[i]));

            float globalSum = 0.0f;
            for (int i = 0; i < numGroups; i++)
                globalSum += as_float(scratch[numGroups + i]) * fast_exp1(as_float(scratch[i]) - globalMax);

            // Publish global results
            scratch[counterIdx + 2] = as_int(globalMax);
            scratch[counterIdx + 3] = as_int(globalSum);

            // Memory fence then set ready flag (all WGs will see this)
            mem_fence(CLK_GLOBAL_MEM_FENCE);
            scratch[counterIdx + 1] = 1; // readyFlag = 1
        }
    }

    // --- Step 3: All threads spin-wait for ready flag, then normalize ---
    if (lid == 0) {
        int readyIdx = numGroups * 2 + 1;
        while (scratch[readyIdx] == 0) { /* spin */ }
    }
    barrier(CLK_LOCAL_MEM_FENCE); // broadcast ready to all threads in WG

    float globalMax = as_float(scratch[numGroups * 2 + 2]);
    float invSum = 1.0f / as_float(scratch[numGroups * 2 + 3]);

    // Normalize this tile with full thread parallelism
    for (int f = tileStart + lid; f < tileEnd; f += localSize)
        rowOut[f] = fast_exp1(row[f] - globalMax) * invSum;
}

// Softmax helper: B[offset + idx*4..+3] = exp(A[offset + idx*4..+3] - scalar)
// Full GPU parallelism for large-row softmax pass 2
__kernel void softmax_exp_sub(
    __global const float* A,
    __global float* B,
    const float scalar,
    const int offset,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 v = vload4(0, A + offset + idx4);
        vstore4(fast_exp4(v - (float4)(scalar)), 0, B + offset + idx4);
    } else {
        for (int i = idx4; i < size; i++) B[offset + i] = fast_exp1(A[offset + i] - scalar);
    }
}

// Softmax helper: B[offset + idx*4..+3] *= scalar
// Full GPU parallelism for large-row softmax pass 4
__kernel void softmax_div_scalar(
    __global float* B,
    const float scalar,
    const int offset,
    const int size)
{
    const int idx = get_global_id(0);
    const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 v = vload4(0, B + offset + idx4);
        vstore4(v * scalar, 0, B + offset + idx4);
    } else {
        for (int i = idx4; i < size; i++) B[offset + i] *= scalar;
    }
}


// ===========================================================================
// FUSED ELEMENT-WISE OPERATIONS
// These eliminate one full memory round-trip by combining two ops in one pass.
// ===========================================================================

// Fused Add + ReLU: C = relu(A + B) with relu's contract (a NaN sum stays NaN, -0 becomes +0), where
// fmax(0, NaN) returned 0. NaN is tested on the bits, as relu does, because of -cl-finite-math-only.
inline float add_relu_keep_nan(float s) {
    return ((as_uint(s) & 0x7fffffffu) > 0x7f800000u) ? s : (s > 0.0f ? s : 0.0f);
}
__kernel void add_relu(__global const float* A, __global const float* B, __global float* C, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 s = vload4(idx, A) + vload4(idx, B);
        vstore4((float4)(add_relu_keep_nan(s.x), add_relu_keep_nan(s.y), add_relu_keep_nan(s.z), add_relu_keep_nan(s.w)),
                idx, C);
    } else { for (int i = idx4; i < size; i++) C[i] = add_relu_keep_nan(A[i] + B[i]); }
}

// Fused Add + Sigmoid: C = sigmoid(A + B)
__kernel void add_sigmoid(__global const float* A, __global const float* B, __global float* C, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 s = vload4(idx, A) + vload4(idx, B);
        vstore4((float4)(1.0f) / ((float4)(1.0f) + fast_exp4(-s)), idx, C);
    } else { for (int i = idx4; i < size; i++) { float s = A[i] + B[i]; C[i] = 1.0f / (1.0f + fast_exp1(-s)); } }
}

// Fused Multiply + Add (FMA): C = A * B + D — common in residual/normalization
__kernel void fused_mul_add(__global const float* A, __global const float* B, __global const float* D, __global float* C, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        vstore4(fma(vload4(idx, A), vload4(idx, B), vload4(idx, D)), idx, C);
    } else { for (int i = idx4; i < size; i++) C[i] = fma(A[i], B[i], D[i]); }
}

// Fused Add + GELU: C = GELU(A + B) — common in transformer FFN residuals
__kernel void add_gelu(__global const float* A, __global const float* B, __global float* C, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 x = vload4(idx, A) + vload4(idx, B);
        float4 x3 = x * x * x;
        float4 inner = 0.7978845608f * (x + 0.044715f * x3);
        vstore4(0.5f * x * ((float4)(1.0f) + tanh(inner)), idx, C);
    } else {
        for (int i = idx4; i < size; i++) {
            float x = A[i] + B[i]; float x3 = x * x * x;
            C[i] = 0.5f * x * (1.0f + tanh(0.7978845608f * (x + 0.044715f * x3)));
        }
    }
}

// Fused Scale + Add (bias): C = A * scalar + B — common in normalization
__kernel void scale_add(__global const float* A, __global const float* B, __global float* C, const float scalar, const int size) {
    const int idx = get_global_id(0); const int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        vstore4(fma(vload4(idx, A), (float4)(scalar), vload4(idx, B)), idx, C);
    } else { for (int i = idx4; i < size; i++) C[i] = fma(A[i], scalar, B[i]); }
}

__kernel void l2_norm_squared(__global const float* input, __global float* output, const int size) {
    int index = get_global_id(0); if (index < size) output[index] = input[index] * input[index];
}

__kernel void squared_deviation_from_mean(
    __global const float* input, __global const float* mean, __global float* output, const int size) {
    int index = get_global_id(0); if (index < size) { float difference = input[index] - mean[0]; output[index] = difference * difference; }
}

__kernel void clip_by_norm_from_squared_sum(
    __global const float* input, __global const float* squaredSum, __global float* output,
    const float maximumNorm, const int size) {
    int index = get_global_id(0); if (index >= size) return;
    float norm = sqrt(fmax(squaredSum[0], 0.0f)); float scale = norm > maximumNorm ? maximumNorm / norm : 1.0f;
    output[index] = input[index] * scale;
}
";
        }

        /// <summary>
        /// Gets kernel names for compilation.
        /// </summary>
        public static string[] GetKernelNames()
        {
            return new string[]
            {
                // Activations (forward)
                "relu", "leaky_relu", "sigmoid", "tanh_activation",
                "gelu", "swish", "softmax", "softmax_exp_sub", "softmax_div_scalar",
                "softmax_fused",
                "mish", "softplus", "hardswish", "selu", "hardsigmoid", "hardtanh",
                // Activation backward kernels
                "relu_backward", "leaky_relu_backward", "mish_backward", "softplus_backward",
                "hardswish_backward", "selu_backward", "hardsigmoid_backward", "hardtanh_backward",
                "relu6", "relu6_backward",
                "prelu", "prelu_backward_input", "prelu_backward_alpha",
                "rrelu", "rrelu_backward",
                "threshold_forward", "threshold_backward", "soft_shrink_forward",
                "reciprocal_backward",
                "var_backward", "std_backward", "masked_fill_backward",
                "where_backward", "norm_backward", "logsumexp_backward",
                "avg_pool1d", "max_pool1d", "bilinear_upsample2d",
                "scatter_mean", "scatter_mean_deterministic", "scatter_mean_divide",
                // Element-wise binary
                "add_vectors", "subtract_vectors", "multiply_vectors",
                "divide_vectors", "min_vectors", "max_vectors",
                // Fused element-wise
                "add_relu", "add_sigmoid", "add_gelu", "fused_mul_add", "scale_add",
                "l2_norm_squared", "squared_deviation_from_mean", "clip_by_norm_from_squared_sum",
                // Scalar ops
                "scale_vector", "scale_by_device_scalar", "power_scalar",
                // Unary math
                "abs_vector", "exp_vector", "log_vector",
                "log2_vector", "exp2_vector", "exp10_vector",
                "expm1_vector", "log1p_vector", "sqrt_vector",
                "sign_vector",
                // Trigonometric
                "sin_vector", "cos_vector", "tan_vector",
                "asin_vector", "acos_vector", "atan_vector",
                // Hyperbolic
                "sinh_vector", "cosh_vector",
                "asinh_vector", "acosh_vector", "atanh_vector",
                // Additional unary
                "reciprocal_vector", "cbrt_vector", "log10_vector",
                "negate_vector", "floor_vector", "ceil_vector",
                "round_vector", "trunc_vector",
                // Broadcast operations
                "bias_add", "bias_activation",
                // Conv2D operations
                "conv2d_bias_add"
            };
        }
    }
}
