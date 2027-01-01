// Copyright (c) CrowdTrainer LLC. All rights reserved.
// CUDA activation kernels and simple elementwise ops.
namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels
{
    internal static class CudaActivationKernels
    {
        public static string GetSource()
        {
            return ExactFloatKernels.Cuda + global::AiDotNet.Tensors.Engines.Compilation.GeneratedKernels.GeneratedKernelUtf8.Decode(@"
#include <math.h>

// NaN-preserving ReLU. A plain (x > 0 ? x : 0) maps NaN to 0 because every
// ordered comparison with NaN is false, silently swallowing NaN — the CPU
// ReluNaNSafe* path instead keeps NaN as a numerical-blowup signal, so match
// that contract here. NaN is detected on the raw bit pattern via
// __float_as_uint, NOT isnan()/float comparison: the kernels compile with
// --use_fast_math, and a bit test survives that (a float is NaN iff its
// exponent is all-ones and mantissa non-zero, i.e. (bits & 0x7fffffff) exceeds
// 0x7f800000, the bit pattern of +Inf).
__device__ __forceinline__ float relu_nan_safe(float x)
{
    unsigned int bits = __float_as_uint(x) & 0x7fffffffu;
    return (bits > 0x7f800000u) ? x : (x > 0.0f ? x : 0.0f);
}

extern ""C"" __global__ __launch_bounds__(256) void relu(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = relu_nan_safe(input[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void sigmoid(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = 1.0f / (1.0f + expf(-x));
}

extern ""C"" __global__ __launch_bounds__(256) void tanh_activation(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // Clamp to avoid NaN on some GPU drivers; tanh saturates to +/-1 for |x| > ~10
    float v = input[idx];
    // fmaxf/fminf drop a NaN operand, so the clamp alone turned tanh(NaN) into -1.
    float x = fminf(fmaxf(v, -20.0f), 20.0f);
    output[idx] = (__float_as_uint(v) & 0x7fffffffu) > 0x7f800000u ? v : tanhf(x);   // a bit test: fast math folds v != v
}

extern ""C"" __global__ __launch_bounds__(256) void gelu(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    const float sqrt2OverPi = 0.7978845608f;
    const float coeff = 0.044715f;
    float x = input[idx];
    float x3 = x * x * x;
    float inner = sqrt2OverPi * (x + coeff * x3);
    // GELU(x) = x * sigmoid(2 * inner). Avoid cancellation in 1 + tanh(inner)
    // on the negative tail and the architecture-dependent tanh.approx error.
    float e = expf(-fabsf(2.0f * inner));
    output[idx] = x * (inner >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e));
}

extern ""C"" __global__ __launch_bounds__(256) void swish(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x / (1.0f + expf(-x));
}

// ===========================================================================
// ADDITIONAL ACTIVATION KERNELS (Forward)
// ===========================================================================

// Mish: x * tanh(softplus(x)) = x * tanh(ln(1 + e^x))
// Uses numerically stable softplus to prevent overflow for large x
extern ""C"" __global__ __launch_bounds__(256) void mish(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    // Numerically stable softplus: for large x, softplus(x) ≈ x
    float sp;
    if (x > 20.0f) {
        sp = x;
    } else if (x < -20.0f) {
        sp = expf(x);
    } else {
        sp = log1pf(expf(x));
    }
    output[idx] = x * tanhf(sp);
}

// Softplus: ln(1 + e^x)
extern ""C"" __global__ __launch_bounds__(256) void softplus(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    // max(x, 0) + log1p(exp(-|x|)): exp never sees a positive argument, so no input overflows to +inf.
    output[idx] = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

// Hardswish: x * relu6(x + 3) / 6
extern ""C"" __global__ __launch_bounds__(256) void hardswish(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    if (x <= -3.0f) {
        output[idx] = 0.0f;
    } else if (x >= 3.0f) {
        output[idx] = x;
    } else {
        output[idx] = x * (x + 3.0f) / 6.0f;
    }
}

// SELU: scale * (max(0,x) + min(0, alpha*(exp(x)-1)))
// scale = 1.0507009873554804934193349852946, alpha = 1.6732632423543772848170429916717
extern ""C"" __global__ __launch_bounds__(256) void selu(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    const float alpha = 1.6732632423543772848170429916717f;
    const float scale = 1.0507009873554804934193349852946f;
    float x = input[idx];
    output[idx] = scale * (x > 0.0f ? x : alpha * expm1f(x));
}

// Hardsigmoid: relu6(x + 3) / 6 = clip((x + 3) / 6, 0, 1)
extern ""C"" __global__ __launch_bounds__(256) void hardsigmoid(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float result = (x + 3.0f) / 6.0f;
    output[idx] = fminf(fmaxf(result, 0.0f), 1.0f);
}

// Hardtanh: clip(x, min_val, max_val) - default min=-1, max=1
// The bounds are parameters: the backend passes the caller's minVal/maxVal. The kernel used to take (input, output,
// size) and clamp to [-1, 1] while the launch passed (input, output, minVal, maxVal, size), so `size` received minVal's
// bit pattern and every thread of the grid ran past both buffers.
extern ""C"" __global__ __launch_bounds__(256) void hardtanh(const float* __restrict__ input, float* __restrict__ output, float minVal, float maxVal, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = xf_clampf(x, minVal, maxVal);   // the CPU clamp, exact: NaN stays NaN, -0 keeps its sign
}

// Leaky ReLU: x > 0 ? x : alpha * x
extern ""C"" __global__ __launch_bounds__(256) void leaky_relu(const float* __restrict__ input, float* __restrict__ output, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x > 0.0f ? x : alpha * x;
}

// ===========================================================================
// ACTIVATION BACKWARD KERNELS
// ===========================================================================

// ReLU backward: grad * (x > 0 ? 1 : 0)
extern ""C"" __global__ __launch_bounds__(256) void relu_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = input[idx] > 0.0f ? gradOutput[idx] : 0.0f;
}

// Leaky ReLU backward: grad * (x > 0 ? 1 : alpha)
extern ""C"" __global__ __launch_bounds__(256) void leaky_relu_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    gradInput[idx] = gradOutput[idx] * (x > 0.0f ? 1.0f : alpha);
}

// Sigmoid backward: grad * sigmoid(x) * (1 - sigmoid(x))
extern ""C"" __global__ __launch_bounds__(256) void sigmoid_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float sig = 1.0f / (1.0f + expf(-input[idx]));
    gradInput[idx] = gradOutput[idx] * sig * (1.0f - sig);
}

// Tanh backward: grad * (1 - tanh(x)^2)
extern ""C"" __global__ __launch_bounds__(256) void tanh_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float t = tanhf(input[idx]);
    gradInput[idx] = gradOutput[idx] * (1.0f - t * t);
}

// GELU backward (approximation)
extern ""C"" __global__ __launch_bounds__(256) void gelu_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const float sqrt2OverPi = 0.7978845608f;
    const float coeff = 0.044715f;

    float x = input[idx];
    float x2 = x * x;
    float x3 = x2 * x;
    float inner = sqrt2OverPi * (x + coeff * x3);
    float t = tanhf(inner);
    float sech2 = 1.0f - t * t;
    float dInner = sqrt2OverPi * (1.0f + 3.0f * coeff * x2);

    float dgelu = 0.5f * (1.0f + t) + 0.5f * x * sech2 * dInner;
    gradInput[idx] = gradOutput[idx] * dgelu;
}

// Swish backward: grad * (swish(x) + sigmoid(x) * (1 - swish(x)))
extern ""C"" __global__ __launch_bounds__(256) void swish_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float x = input[idx];
    float sig = 1.0f / (1.0f + expf(-x));
    float swish_val = x * sig;
    float dswish = swish_val + sig * (1.0f - swish_val);
    gradInput[idx] = gradOutput[idx] * dswish;
}

// Mish backward: d/dx[x * tanh(softplus(x))]
// Uses numerically stable softplus and sigmoid to prevent overflow
extern ""C"" __global__ __launch_bounds__(256) void mish_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    // Numerically stable softplus
    float sp;
    if (x > 20.0f) {
        sp = x;
    } else if (x < -20.0f) {
        sp = expf(x);
    } else {
        sp = log1pf(expf(x));
    }
    float tsp = tanhf(sp);
    // Numerically stable sigmoid
    float sigmoid_x;
    if (x >= 0.0f) {
        float ex = expf(-x);
        sigmoid_x = 1.0f / (1.0f + ex);
    } else {
        float ex = expf(x);
        sigmoid_x = ex / (1.0f + ex);
    }
    float sech2_sp = 1.0f - tsp * tsp;
    // d(mish)/dx = tanh(sp) + x * sech^2(sp) * sigmoid(x)
    float grad = tsp + x * sech2_sp * sigmoid_x;
    gradInput[idx] = gradOutput[idx] * grad;
}

// Softplus backward: d/dx[ln(1 + e^x)] = sigmoid(x)
extern ""C"" __global__ __launch_bounds__(256) void softplus_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    // sigmoid(x) from e = exp(-|x|) <= 1: 1/(1+e) for x >= 0, e/(1+e) below, so exp never overflows.
    float e = expf(-fabsf(x));
    float sigmoid_x = (x >= 0.0f ? 1.0f : e) / (1.0f + e);
    gradInput[idx] = gradOutput[idx] * sigmoid_x;
}

// Hardswish backward
extern ""C"" __global__ __launch_bounds__(256) void hardswish_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float grad;
    if (x < -3.0f) {
        grad = 0.0f;
    } else if (x > 3.0f) {
        grad = 1.0f;
    } else {
        // d/dx[x * (x + 3) / 6] = (2x + 3) / 6
        grad = (2.0f * x + 3.0f) / 6.0f;
    }
    gradInput[idx] = gradOutput[idx] * grad;
}

// SELU backward
extern ""C"" __global__ __launch_bounds__(256) void selu_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    const float alpha = 1.6732632423543772848170429916717f;
    const float scale = 1.0507009873554804934193349852946f;
    float x = input[idx];
    // #775: use >= to match CpuEngine (deriv = x >= 0 ? scale : scale*alpha*exp(x)). The fix landed in the
    // OpenCL and WebGpu kernels but was missed here, in HIP and in Metal, while this kernel's own caller in
    // DirectGpuTensorEngine documented it as already using >=. Measured divergence at x==0 and x==-0 was
    // 1.7E-01 / 1.8E-01 absolute (a factor of alpha), zero elsewhere. -0.0 matters: `-0.0 >= 0` is true but
    // `-0.0 > 0` is false, so signed zero took the wrong branch too.
    float grad = x >= 0.0f ? scale : scale * alpha * expf(x);
    gradInput[idx] = gradOutput[idx] * grad;
}

// Hardsigmoid backward
extern ""C"" __global__ __launch_bounds__(256) void hardsigmoid_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float grad = (x > -3.0f && x < 3.0f) ? (1.0f / 6.0f) : 0.0f;
    gradInput[idx] = gradOutput[idx] * grad;
}

// Hardtanh backward
// Same signature fix as hardtanh: the launch always passed (gradOutput, input, gradInput, minVal, maxVal, size).
extern ""C"" __global__ __launch_bounds__(256) void hardtanh_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, float minVal, float maxVal, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float grad = (x > minVal && x < maxVal) ? 1.0f : 0.0f;
    gradInput[idx] = gradOutput[idx] * grad;
}

// ===========================================================================
// ReLU6 forward: min(max(0, x), 6)
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void relu6(const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // The CPU clamp(x, 0, 6), exact: -0 stays -0 and NaN stays NaN.
    output[idx] = xf_clampf(input[idx], 0.0f, 6.0f);
}

// ReLU6 backward: grad * (0 < x < 6 ? 1 : 0)
extern ""C"" __global__ __launch_bounds__(256) void relu6_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    gradInput[idx] = (x > 0.0f && x < 6.0f) ? gradOutput[idx] : 0.0f;
}

// ===========================================================================
// PReLU forward: max(0,x) + alpha * min(0,x) where alpha is per-channel
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void prelu(const float* __restrict__ input, const float* __restrict__ alpha, float* __restrict__ output, int size, int alphaSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float a = alpha[idx % alphaSize];
    output[idx] = x >= 0.0f ? x : a * x;
}

// PReLU backward: d/dx = (x >= 0) ? grad : alpha * grad; d/dalpha = (x < 0) ? x * grad : 0
extern ""C"" __global__ __launch_bounds__(256) void prelu_backward_input(const float* __restrict__ gradOutput, const float* __restrict__ input, const float* __restrict__ alpha, float* __restrict__ gradInput, int size, int alphaSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float a = alpha[idx % alphaSize];
    gradInput[idx] = x >= 0.0f ? gradOutput[idx] : a * gradOutput[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void prelu_backward_alpha(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradAlpha, int size, int alphaSize)
{
    // Atomic add for per-channel alpha gradient accumulation
    // NON-DETERMINISTIC (issue #382); see prelu_backward_alpha_deterministic below.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    if (x < 0.0f) {
        int alphaIdx = idx % alphaSize;
        atomicAdd(&gradAlpha[alphaIdx], x * gradOutput[idx]);
    }
}

// prelu_backward_alpha — bit-deterministic variant (issue #382).
// One thread per alpha channel scans every input position in fixed ascending order
// and accumulates x*gradOutput where this thread's channel is targeted (idx % alphaSize == channel).
extern ""C"" __global__ __launch_bounds__(256) void prelu_backward_alpha_deterministic(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradAlpha, int size, int alphaSize)
{
    int alphaIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (alphaIdx >= alphaSize) return;

    float sum = 0.0f;
    // idx % alphaSize == alphaIdx iff idx = alphaIdx + k * alphaSize for k = 0, 1, ...
    for (int idx = alphaIdx; idx < size; idx += alphaSize) {
        float x = input[idx];
        if (x < 0.0f) sum += x * gradOutput[idx];
    }
    gradAlpha[alphaIdx] += sum;
}

// ===========================================================================
// RReLU forward: x >= 0 ? x : noise[i] * x
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void rrelu(const float* __restrict__ input, const float* __restrict__ noise, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x >= 0.0f ? x : noise[idx] * x;
}

// RReLU backward: grad * (x >= 0 ? 1 : noise[i])
extern ""C"" __global__ __launch_bounds__(256) void rrelu_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, const float* __restrict__ noise, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    gradInput[idx] = gradOutput[idx] * (x >= 0.0f ? 1.0f : noise[idx]);
}

// ===========================================================================
// Threshold: x > threshold ? x : value
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void threshold_forward(const float* __restrict__ input, float* __restrict__ output, float thresh, float val, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x > thresh ? x : val;
}

// Soft shrink: x - clamp(x, -lambda, lambda)
extern ""C"" __global__ __launch_bounds__(256) void soft_shrink_forward(const float* __restrict__ input, float* __restrict__ output, float lam, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx]; float c = -lam > x ? -lam : x; output[idx] = x - (lam < c ? lam : c);
}

// Threshold backward: grad * (x > threshold ? 1 : 0)
extern ""C"" __global__ __launch_bounds__(256) void threshold_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, float* __restrict__ gradInput, float thresh, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = input[idx] > thresh ? gradOutput[idx] : 0.0f;
}

// ===========================================================================
// Reciprocal backward: d(1/x)/dx = -1/x^2
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void reciprocal_backward(const float* __restrict__ gradOutput, const float* __restrict__ output, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // Second arg is the reciprocal OUTPUT y = 1/x (see ReciprocalBackward signature), so
    // d/dx(1/x) = -1/x^2 = -y^2. Must MULTIPLY by y*y, not divide (matches CpuEngine.ReciprocalBackward).
    float y = output[idx];
    // g * y first: y * y overflows float for |y| > 1.8e19 even when the derivative g * y^2 does not.
    gradInput[idx] = -(gradOutput[idx] * y) * y;
}

// ===========================================================================
// Variance backward: dx = gradOutput * 2*(x - mean)/n
// gradOutput is [outerSize], input is [outerSize * reduceSize], mean is [outerSize]
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void var_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, const float* __restrict__ mean, float* __restrict__ gradInput, int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;
    int outer = idx / reduceSize;
    float g = gradOutput[outer];
    float m = mean[outer];
    float x = input[idx];
    gradInput[idx] = g * 2.0f * (x - m) / (float)reduceSize;
}

// ===========================================================================
// Std backward: dx = gradOutput * (x - mean) / (n * std)
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void std_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, const float* __restrict__ mean, const float* __restrict__ stddev, float* __restrict__ gradInput, int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;
    int outer = idx / reduceSize;
    float g = gradOutput[outer];
    float m = mean[outer];
    float s = stddev[outer];
    float x = input[idx];
    gradInput[idx] = g * (x - m) / ((float)reduceSize * fmaxf(s, 1e-8f));
}

// ===========================================================================
// MaskedFill backward: zero where mask is nonzero, pass gradient where zero
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void masked_fill_backward(const float* __restrict__ gradOutput, const float* __restrict__ mask, float* __restrict__ gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = (mask[idx] != 0.0f) ? 0.0f : gradOutput[idx];
}

// ===========================================================================
// Where backward: route gradient based on condition
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void where_backward(const float* __restrict__ gradOutput, const float* __restrict__ condition, float* __restrict__ gradX, float* __restrict__ gradY, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float cond = condition[idx];
    gradX[idx] = (cond != 0.0f) ? gradOutput[idx] : 0.0f;
    gradY[idx] = (cond != 0.0f) ? 0.0f : gradOutput[idx];
}

// ===========================================================================
// Norm backward: dx = gradOutput * x / norm
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void norm_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, const float* __restrict__ norm, float* __restrict__ gradInput, int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;
    int outer = idx / reduceSize;
    float n = fmaxf(norm[outer], 1e-8f);
    gradInput[idx] = gradOutput[outer] * input[idx] / n;
}

// ===========================================================================
// LogSumExp backward: dx = gradOutput * softmax(x)
// softmax_i = exp(x_i - lse) where lse = log(sum(exp(x)))
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void logsumexp_backward(const float* __restrict__ gradOutput, const float* __restrict__ input, const float* __restrict__ lse, float* __restrict__ gradInput, int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;
    int outer = idx / reduceSize;
    float softmax_val = expf(input[idx] - lse[outer]);
    gradInput[idx] = gradOutput[outer] * softmax_val;
}

// ===========================================================================
// 1D Average Pooling
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void avg_pool1d(const float* __restrict__ input, float* __restrict__ output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels * outLength;
    if (idx >= total) return;
    int o = idx % outLength;
    int c = (idx / outLength) % channels;
    int b = idx / (outLength * channels);
    int inOffset = (b * channels + c) * inLength;
    float sum = 0.0f;
    int count = 0;
    for (int k = 0; k < kernelSize; k++) {
        int pos = o * stride + k;
        if (pos < inLength) { sum += input[inOffset + pos]; count++; }
    }
    output[idx] = count > 0 ? sum / (float)count : 0.0f;
}

// ===========================================================================
// 1D Max Pooling
// ===========================================================================
extern ""C"" __global__ __launch_bounds__(256) void max_pool1d(const float* __restrict__ input, float* __restrict__ output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels * outLength;
    if (idx >= total) return;
    int o = idx % outLength;
    int c = (idx / outLength) % channels;
    int b = idx / (outLength * channels);
    int inOffset = (b * channels + c) * inLength;
    // The CPU max-pool rule on bit patterns: the window's first cell, then only a strictly greater one. The
    // -FLT_MAX seed answered -FLT_MAX for a -inf window, and fmaxf dropped NaN and flushed subnormals.
    unsigned int maxBits = 0xFF800000u;
    bool have = false;
    for (int k = 0; k < kernelSize; k++) {
        int pos = o * stride + k;
        if (pos < inLength) {
            unsigned int v = __float_as_uint(input[inOffset + pos]);
            if (!have || xf_gt(v, maxBits)) { maxBits = v; have = true; }
        }
    }
    output[idx] = __uint_as_float(maxBits);
}

// ===========================================================================
// Bilinear Upsample 2D
// ===========================================================================
// Bilinear upsample matching PyTorch's align_corners=False convention.
// Source coordinate mapping uses pixel-center alignment:
//   srcH = (oh + 0.5) * inH / outH - 0.5
//   srcW = (ow + 0.5) * inW / outW - 0.5
// (CpuEngine.TensorUpsampleBilinearInto uses this same formula.) The
// alternative align_corners=True mapping `oh * (inH-1)/(outH-1)` was
// previously used here, producing ~half-pixel divergence near edges
// (observed as 0.21 relError in gradient correctness test).
extern ""C"" __global__ __launch_bounds__(256) void bilinear_upsample2d(const float* __restrict__ input, float* __restrict__ output, int batch, int channels, int inH, int inW, int outH, int outW)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels * outH * outW;
    if (idx >= total) return;
    int ow = idx % outW;
    int oh = (idx / outW) % outH;
    int c = (idx / (outW * outH)) % channels;
    int b = idx / (outW * outH * channels);
    float srcH = ((float)oh + 0.5f) * (float)inH / (float)outH - 0.5f;
    float srcW = ((float)ow + 0.5f) * (float)inW / (float)outW - 0.5f;
    int h0 = max(0, (int)floorf(srcH));
    int w0 = max(0, (int)floorf(srcW));
    int h1 = min(h0 + 1, inH - 1);
    int w1 = min(w0 + 1, inW - 1);
    float hd = srcH - (float)h0;
    float wd = srcW - (float)w0;
    if (hd < 0.0f) hd = 0.0f;
    if (wd < 0.0f) wd = 0.0f;
    int base_idx = (b * channels + c) * inH * inW;
    float v00 = input[base_idx + h0 * inW + w0];
    float v01 = input[base_idx + h0 * inW + w1];
    float v10 = input[base_idx + h1 * inW + w0];
    float v11 = input[base_idx + h1 * inW + w1];
    output[idx] = (1.0f-hd)*(1.0f-wd)*v00 + (1.0f-hd)*wd*v01 + hd*(1.0f-wd)*v10 + hd*wd*v11;
}

// Fast 2D+Z bilinear upsampling: eliminates integer div/mod per pixel and computes 2 horizontal pixels per thread
// reusing vertical coordinates (h0, h1, hd).
extern ""C"" __global__ __launch_bounds__(256) void bilinear_upsample2d_2d(
    const float* __restrict__ input, float* __restrict__ output,
    int batch, int channels, int inH, int inW, int outH, int outW)
{
    int owBase = (blockIdx.x * blockDim.x + threadIdx.x) << 1;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    if (owBase >= outW || oh >= outH) return;

    float scaleH = (float)inH / (float)outH;
    float scaleW = (float)inW / (float)outW;

    float srcH = ((float)oh + 0.5f) * scaleH - 0.5f;
    int h0 = max(0, (int)floorf(srcH));
    int h1 = min(h0 + 1, inH - 1);
    float hd = fmaxf(0.0f, srcH - (float)h0);
    float oneMinusHd = 1.0f - hd;

    float srcW0 = ((float)owBase + 0.5f) * scaleW - 0.5f;
    int w0_0 = max(0, (int)floorf(srcW0));
    int w1_0 = min(w0_0 + 1, inW - 1);
    float wd0 = fmaxf(0.0f, srcW0 - (float)w0_0);
    float oneMinusWd0 = 1.0f - wd0;

    bool hasSecond = (owBase + 1) < outW;
    int w0_1 = 0, w1_1 = 0;
    float wd1 = 0.0f, oneMinusWd1 = 1.0f;
    if (hasSecond) {
        float srcW1 = ((float)(owBase + 1) + 0.5f) * scaleW - 0.5f;
        w0_1 = max(0, (int)floorf(srcW1));
        w1_1 = min(w0_1 + 1, inW - 1);
        wd1 = fmaxf(0.0f, srcW1 - (float)w0_1);
        oneMinusWd1 = 1.0f - wd1;
    }

    int totalPlanes = batch * channels;
    int inPlaneStride = inH * inW;
    int outPlaneStride = outH * outW;
    int inRow0Off = h0 * inW;
    int inRow1Off = h1 * inW;
    int outRowOff = oh * outW + owBase;

    for (int plane = blockIdx.z; plane < totalPlanes; plane += gridDim.z) {
        const float* inP = input + (size_t)plane * (unsigned int)inPlaneStride;
        const float* r0 = inP + inRow0Off;
        const float* r1 = inP + inRow1Off;
        float* outP = output + (size_t)plane * (unsigned int)outPlaneStride + (unsigned int)outRowOff;

        float top0 = oneMinusWd0 * __ldg(&r0[w0_0]) + wd0 * __ldg(&r0[w1_0]);
        float bot0 = oneMinusWd0 * __ldg(&r1[w0_0]) + wd0 * __ldg(&r1[w1_0]);
        float res0 = oneMinusHd * top0 + hd * bot0;

        if (hasSecond) {
            float top1 = oneMinusWd1 * __ldg(&r0[w0_1]) + wd1 * __ldg(&r0[w1_1]);
            float bot1 = oneMinusWd1 * __ldg(&r1[w0_1]) + wd1 * __ldg(&r1[w1_1]);
            float res1 = oneMinusHd * top1 + hd * bot1;
            if (((size_t)outP & 7) == 0) {
                *((float2*)outP) = make_float2(res0, res1);
            } else {
                outP[0] = res0;
                outP[1] = res1;
            }
        } else {
            outP[0] = res0;
        }
    }
}

// ===========================================================================
// Scatter Mean: accumulate by index and divide by count
// ===========================================================================
// scatter_mean — atomic accumulator. NON-DETERMINISTIC (issue #382);
// see scatter_mean_deterministic below.
extern ""C"" __global__ __launch_bounds__(256) void scatter_mean(const float* __restrict__ source, const int* __restrict__ indices, float* __restrict__ output, int* __restrict__ counts, int sourceSize, int featureSize, int outputSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sourceSize) return;
    int row = idx / featureSize;
    int col = idx % featureSize;
    int targetRow = indices[row];
    // An index outside [0, outputSize) contributes nowhere, as the deterministic variant skips it; unchecked it wrote
    // before or past the output buffer (CUDA 700 on a -1 id, #1441).
    if (targetRow < 0 || targetRow >= outputSize) return;
    atomicAdd(&output[targetRow * featureSize + col], source[idx]);
    if (col == 0) atomicAdd(&counts[targetRow], 1);
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_mean_activation_deterministic(
    const float* __restrict__ source, const int* __restrict__ indices,
    float* __restrict__ output, int* __restrict__ counts,
    int sourceSize, int outputSize, int featureSize)
{
    int dstRow = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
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
    output[dstRow * featureSize + col] = sum;
    if (col == 0) counts[dstRow] = cnt;
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_mean_divide(float* __restrict__ output, const int* __restrict__ counts, int outputSize, int featureSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outputSize) return;
    int row = idx / featureSize;
    int cnt = counts[row];
    if (cnt > 0) output[idx] /= (float)cnt;
}

// Warp-level reduction helpers for maximum performance
__device__ __forceinline__ float warpReduceMax(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down_sync(0xffffffff, val, offset));
    return val;
}

__device__ __forceinline__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

// Warp-per-row register-cached float4 softmax (4 warps = 4 rows per 128-thread block, zero __syncthreads, zero shared memory)
// Supports features <= 1024, (features & 3) == 0, 16-byte aligned input/output, in-place safe.
extern ""C"" __global__ __launch_bounds__(128) void softmax_warp_vec4(const float* input, float* output, int batchSize, int features)
{
    int row = (blockIdx.x << 2) + (threadIdx.x >> 5);
    if (row >= batchSize) return;
    int lane = threadIdx.x & 31;
    int vecCount = features >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(input + (size_t)row * features);
    float4* out4 = reinterpret_cast<float4*>(output + (size_t)row * features);

    float4 vals[8];
    float localMax = -INFINITY;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int idx = lane + (k << 5);
        if (idx < vecCount) {
            float4 v = __ldg(&in4[idx]);
            vals[k] = v;
            localMax = fmaxf(localMax, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffffu, localMax, offset));

    float localSum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int idx = lane + (k << 5);
        if (idx < vecCount) {
            float4 v = vals[k];
            v.x = __expf(v.x - localMax);
            v.y = __expf(v.y - localMax);
            v.z = __expf(v.z - localMax);
            v.w = __expf(v.w - localMax);
            vals[k] = v;
            localSum += (v.x + v.y) + (v.z + v.w);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        localSum += __shfl_xor_sync(0xffffffffu, localSum, offset);

    float invSum = (localSum > 0.0f) ? __fdividef(1.0f, localSum) : 1.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        int idx = lane + (k << 5);
        if (idx < vecCount) {
            float4 v = vals[k];
            out4[idx] = make_float4(v.x * invSum, v.y * invSum, v.z * invSum, v.w * invSum);
        }
    }
}

// Parallel softmax: 1 block per row, 256 threads cooperate on reduction
// Uses warp shuffles for the last 32 elements, shared memory tree for inter-warp
// No __restrict__: output may be input (the chunked fused cross-entropy's in-place softmax). Every element is read
// before this thread writes it, and no other thread reads it afterwards.
extern ""C"" __global__ __launch_bounds__(512) void softmax(const float* input, float* output, int batchSize, int features)
{
    int batch = blockIdx.x;
    if (batch >= batchSize) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warpId = tid >> 5;
    int numWarps = blockDim.x >> 5;
    const float* in_row = input + (size_t)batch * features;
    float* out_row = output + (size_t)batch * features;

    __shared__ float sMax[32];
    __shared__ float sSum[32];

    if (features <= 1024 && (features & 3) == 0 &&
        ((((size_t)in_row | (size_t)out_row) & 15u) == 0u)) {
        // Register-cached float4 single-read, single-write path (128 threads x up to 2 float4s = 1024 elements, in-place safe)
        int vecCount = features >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(in_row);
        float4* out4 = reinterpret_cast<float4*>(out_row);
        float4 v0 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float4 v1 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
        float localMax = -INFINITY;
        int idx0 = tid;
        int idx1 = tid + blockDim.x;
        if (idx0 < vecCount) {
            v0 = __ldg(&in4[idx0]);
            localMax = fmaxf(fmaxf(v0.x, v0.y), fmaxf(v0.z, v0.w));
        }
        if (idx1 < vecCount) {
            v1 = __ldg(&in4[idx1]);
            localMax = fmaxf(localMax, fmaxf(fmaxf(v1.x, v1.y), fmaxf(v1.z, v1.w)));
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            localMax = fmaxf(localMax, __shfl_down_sync(0xffffffffu, localMax, offset));
        if (lane == 0) sMax[warpId] = localMax;
        __syncthreads();
        if (warpId == 0) {
            float m = (lane < numWarps) ? sMax[lane] : -INFINITY;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, offset));
            if (lane == 0) sMax[0] = m;
        }
        __syncthreads();
        float maxVal = sMax[0];

        float4 e0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 e1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float localSum = 0.0f;
        if (idx0 < vecCount) {
            e0.x = __expf(v0.x - maxVal);
            e0.y = __expf(v0.y - maxVal);
            e0.z = __expf(v0.z - maxVal);
            e0.w = __expf(v0.w - maxVal);
            localSum += (e0.x + e0.y) + (e0.z + e0.w);
        }
        if (idx1 < vecCount) {
            e1.x = __expf(v1.x - maxVal);
            e1.y = __expf(v1.y - maxVal);
            e1.z = __expf(v1.z - maxVal);
            e1.w = __expf(v1.w - maxVal);
            localSum += (e1.x + e1.y) + (e1.z + e1.w);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            localSum += __shfl_down_sync(0xffffffffu, localSum, offset);
        if (lane == 0) sSum[warpId] = localSum;
        __syncthreads();
        if (warpId == 0) {
            float s = (lane < numWarps) ? sSum[lane] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, offset);
            if (lane == 0) sSum[0] = (s > 0.0f) ? __fdividef(1.0f, s) : 1.0f;
        }
        __syncthreads();
        float invSum = sSum[0];

        if (idx0 < vecCount) {
            out4[idx0] = make_float4(e0.x * invSum, e0.y * invSum, e0.z * invSum, e0.w * invSum);
        }
        if (idx1 < vecCount) {
            out4[idx1] = make_float4(e1.x * invSum, e1.y * invSum, e1.z * invSum, e1.w * invSum);
        }
        return;
    }

    if (features <= 1024) {
        // Explicit-register scalar path (zero local memory spilling, in-place safe)
        float r0 = -INFINITY, r1 = -INFINITY, r2 = -INFINITY, r3 = -INFINITY;
        float localMax = -INFINITY;
        if (tid < features)       { r0 = __ldg(&in_row[tid]);       localMax = fmaxf(localMax, r0); }
        if (tid + 256 < features) { r1 = __ldg(&in_row[tid + 256]); localMax = fmaxf(localMax, r1); }
        if (tid + 512 < features) { r2 = __ldg(&in_row[tid + 512]); localMax = fmaxf(localMax, r2); }
        if (tid + 768 < features) { r3 = __ldg(&in_row[tid + 768]); localMax = fmaxf(localMax, r3); }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            localMax = fmaxf(localMax, __shfl_down_sync(0xffffffffu, localMax, offset));
        if (lane == 0) sMax[warpId] = localMax;
        __syncthreads();
        if (warpId == 0) {
            float m = (lane < numWarps) ? sMax[lane] : -INFINITY;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, offset));
            if (lane == 0) sMax[0] = m;
        }
        __syncthreads();
        float maxVal = sMax[0];

        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
        float localSum = 0.0f;
        if (tid < features)       { e0 = __expf(r0 - maxVal); localSum += e0; }
        if (tid + 256 < features) { e1 = __expf(r1 - maxVal); localSum += e1; }
        if (tid + 512 < features) { e2 = __expf(r2 - maxVal); localSum += e2; }
        if (tid + 768 < features) { e3 = __expf(r3 - maxVal); localSum += e3; }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            localSum += __shfl_down_sync(0xffffffffu, localSum, offset);
        if (lane == 0) sSum[warpId] = localSum;
        __syncthreads();
        if (warpId == 0) {
            float s = (lane < numWarps) ? sSum[lane] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                s += __shfl_down_sync(0xffffffffu, s, offset);
            if (lane == 0) sSum[0] = (s > 0.0f) ? __fdividef(1.0f, s) : 1.0f;
        }
        __syncthreads();
        float invSum = sSum[0];

        if (tid < features)       out_row[tid]       = e0 * invSum;
        if (tid + 256 < features) out_row[tid + 256] = e1 * invSum;
        if (tid + 512 < features) out_row[tid + 512] = e2 * invSum;
        if (tid + 768 < features) out_row[tid + 768] = e3 * invSum;
        return;
    }

    // Phase 1: Online max + sum_exp in a single read pass (peel 0..3 elements so EVERY row uses float4)
    float localMax = -INFINITY;
    float localSum = 0.0f;
    int lead = (int)(((16u - ((size_t)in_row & 15u)) & 15u) >> 2);
    if (lead > features) lead = features;
    if (tid < lead) {
        float v = __ldg(&in_row[tid]);
        if (v > -INFINITY) {
            localMax = v;
            localSum = 1.0f;
        }
    }
    int rem = features - lead;
    int vecCount = rem >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in_row + lead);
    for (int i = tid; i < vecCount; i += blockDim.x) {
        float4 v = __ldg(&in4[i]);
        float m4 = fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w));
        if (m4 > -INFINITY) {
            float newMax = fmaxf(localMax, m4);
            if (newMax > localMax) {
                localSum = (localMax > -INFINITY) ? (localSum * __expf(localMax - newMax)) : 0.0f;
                localMax = newMax;
            }
            localSum += __expf(v.x - localMax) + __expf(v.y - localMax) +
                        __expf(v.z - localMax) + __expf(v.w - localMax);
        }
    }
    int tailStart = lead + (vecCount << 2);
    for (int f = tailStart + tid; f < features; f += blockDim.x) {
        float v = __ldg(&in_row[f]);
        if (v > -INFINITY) {
            if (v > localMax) {
                localSum = (localMax > -INFINITY) ? (localSum * __expf(localMax - v) + 1.0f) : 1.0f;
                localMax = v;
            } else {
                localSum += __expf(v - localMax);
            }
        }
    }

    // Warp-level online (max, sum) reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float oMax = __shfl_down_sync(0xffffffffu, localMax, offset);
        float oSum = __shfl_down_sync(0xffffffffu, localSum, offset);
        if (oMax > -INFINITY) {
            if (localMax == -INFINITY) {
                localMax = oMax;
                localSum = oSum;
            } else {
                float newMax = fmaxf(localMax, oMax);
                localSum = localSum * __expf(localMax - newMax) + oSum * __expf(oMax - newMax);
                localMax = newMax;
            }
        }
    }
    if (lane == 0) {
        sMax[warpId] = localMax;
        sSum[warpId] = localSum;
    }
    __syncthreads();
    if (warpId == 0) {
        float m = (lane < numWarps) ? sMax[lane] : -INFINITY;
        float s = (lane < numWarps) ? sSum[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float oMax = __shfl_down_sync(0xffffffffu, m, offset);
            float oSum = __shfl_down_sync(0xffffffffu, s, offset);
            if (oMax > -INFINITY) {
                if (m == -INFINITY) {
                    m = oMax;
                    s = oSum;
                } else {
                    float newMax = fmaxf(m, oMax);
                    s = s * __expf(m - newMax) + oSum * __expf(oMax - newMax);
                    m = newMax;
                }
            }
        }
        if (lane == 0) {
            sMax[0] = m;
            sSum[0] = (s > 0.0f) ? __fdividef(1.0f, s) : 1.0f;
        }
    }
    __syncthreads();
    float maxVal = sMax[0];
    float invSum = sSum[0];

    // Phase 2: Write normalized exp(x - max) * invSum (in-place safe, float4 vectorized on EVERY aligned-after-lead row)
    bool outAlignedAfterLead = ((((size_t)(out_row + lead)) & 15u) == 0u);
    if (outAlignedAfterLead) {
        if (tid < lead) {
            out_row[tid] = __expf(__ldg(&in_row[tid]) - maxVal) * invSum;
        }
        float4* out4 = reinterpret_cast<float4*>(out_row + lead);
        for (int i = tid; i < vecCount; i += blockDim.x) {
            float4 v = __ldg(&in4[i]);
            out4[i] = make_float4(
                __expf(v.x - maxVal) * invSum,
                __expf(v.y - maxVal) * invSum,
                __expf(v.z - maxVal) * invSum,
                __expf(v.w - maxVal) * invSum);
        }
        for (int f = tailStart + tid; f < features; f += blockDim.x) {
            out_row[f] = __expf(__ldg(&in_row[f]) - maxVal) * invSum;
        }
    } else {
        for (int f = tid; f < features; f += blockDim.x) {
            out_row[f] = __expf(__ldg(&in_row[f]) - maxVal) * invSum;
        }
    }
}

// D = fma(A, B, C), one rounding, in one pass. No __restrict__: D may be C (an in-place accumulate), which the
// former Multiply-into-D-then-Add composition got wrong (it overwrote C before reading it).
extern ""C"" __global__ __launch_bounds__(256) void fma_vectors(const float* A, const float* B, const float* C, float* D, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    D[idx] = fmaf(A[idx], B[idx], C[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void add_vectors(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    C[idx] = A[idx] + B[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void subtract_vectors(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    C[idx] = A[idx] - B[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void multiply_vectors(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    C[idx] = A[idx] * B[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void divide_vectors(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float b = B[idx];
    C[idx] = (b != 0.0f) ? (A[idx] / b) : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void min_vectors(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float a = A[idx];
    float b = B[idx];
    // a < b ? a : b (x86 MINPS, the CPU engine), decided on the bit patterns: fast math flushed subnormals to ties.
    C[idx] = xf_minf(a, b);
}

extern ""C"" __global__ __launch_bounds__(256) void max_vectors(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float a = A[idx];
    float b = B[idx];
    // a > b ? a : b (x86 MAXPS, the CPU engine), decided on the bit patterns: fast math flushed subnormals to ties.
    C[idx] = xf_maxf(a, b);
}

extern ""C"" __global__ __launch_bounds__(256) void scale_vector(const float* __restrict__ A, float* __restrict__ B, float scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = A[idx] * scalar;
}

// In-place multiply of every element by a DEVICE-resident scalar (scalar[0]). Used by the GPU-resident
// global-L2 gradient clip so the per-step clip scale never round-trips to the host (keeps the whole clip
// device-resident, so grad clipping can stay ON without disabling CUDA-graph capture).
extern ""C"" __global__ __launch_bounds__(256) void scale_by_device_scalar(float* __restrict__ buf, const float* __restrict__ scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    buf[idx] *= scalar[0];
}

extern ""C"" __global__ __launch_bounds__(256) void abs_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // The sign bit cleared, as abs_vector_vec4 and the CPU engine do. `x < 0 ? -x : x` kept -0 and, with fast
    // math flushing the comparison, every negative subnormal; fabsf under --use_fast_math flushed every subnormal.
    B[idx] = xf_absf(A[idx]);
}

// No __restrict__: B may be A (in place).
extern ""C"" __global__ __launch_bounds__(256) void exp_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = expf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void log_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = logf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void log2_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    // log2.approx has absolute error that dominates the small result near one.
    B[idx] = fabsf(x - 1.0f) < 0.25f
        ? log1pf(x - 1.0f) * 1.4426950408889634f
        : log2f(x);
}

extern ""C"" __global__ __launch_bounds__(256) void exp2_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = exp2f(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void exp10_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = powf(10.0f, A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void expm1_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = expm1f(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void log1p_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = log1pf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void sqrt_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = sqrtf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void sign_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    // 1, -1, or +0 for both zeros and NaN (the CPU engine), on the bits so a subnormal keeps its sign under fast math.
    B[idx] = xf_signf(x);
}

extern ""C"" __global__ __launch_bounds__(256) void squared_deviation_from_mean(
    const float* __restrict__ input, const float* __restrict__ mean, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float difference = input[idx] - mean[0];
    output[idx] = difference * difference;
}

extern ""C"" __global__ __launch_bounds__(256) void power_scalar(const float* __restrict__ A, float* __restrict__ B, float exponent, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    // This module compiles with --use_fast_math, under which powf lowers to the fast intrinsic
    // exp2(y * log2(x)). log2 of a negative number is NaN, so powf(-2, 2) returned NaN instead of 4 —
    // i.e. squaring any negative value produced NaN on GPU while the CPU path returned the right answer.
    // pow(x, y) IS defined for x < 0 when y is integral, so handle that case explicitly via |x| and
    // restore the sign from the exponent's parity. Non-integral exponents with x < 0 remain genuinely
    // undefined and keep propagating NaN, matching the CPU/IEEE behaviour.
    float r;
    if (x < 0.0f && exponent == truncf(exponent))
    {
        float magnitude = powf(-x, exponent);
        // Odd exponent keeps the negative sign; even exponent is positive.
        r = (fmodf(fabsf(exponent), 2.0f) == 1.0f) ? -magnitude : magnitude;
    }
    else
    {
        r = powf(x, exponent);
    }
    B[idx] = r;
}
// Double-precision element-wise arithmetic: one IEEE operation per element.
#define BINARY_F64(name, expression) \
extern ""C"" __global__ void name(const double* a, const double* b, double* output, int size) \
{ \
    int i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i < size) { const double x = a[i]; const double y = b[i]; output[i] = (expression); } \
}
BINARY_F64(add_f64, x + y)
BINARY_F64(subtract_f64, x - y)
BINARY_F64(multiply_f64, x * y)
BINARY_F64(divide_f64, x / y)

#define UNARY_F64(name, expression) \
extern ""C"" __global__ void name(const double* a, double* output, int size) \
{ \
    int i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i < size) { const double x = a[i]; output[i] = (expression); } \
}
UNARY_F64(negate_f64, -x)
UNARY_F64(abs_f64, fabs(x))
UNARY_F64(sqrt_f64, sqrt(x))
UNARY_F64(exp_f64, exp(x))
UNARY_F64(log_f64, log(x))
UNARY_F64(tanh_f64, tanh(x))
UNARY_F64(sigmoid_f64, x < 0.0 ? exp(x) / (1.0 + exp(x)) : 1.0 / (1.0 + exp(-x)))
UNARY_F64(relu_f64, x > 0.0 ? x : (x != x ? x : 0.0))

// The scalar is the right operand.
#define SCALAR_F64(name, expression) \
extern ""C"" __global__ void name(const double* a, double* output, double y, int size) \
{ \
    int i = blockIdx.x * blockDim.x + threadIdx.x; \
    if (i < size) { const double x = a[i]; output[i] = (expression); } \
}
SCALAR_F64(add_scalar_f64, x + y)
SCALAR_F64(subtract_scalar_f64, x - y)
SCALAR_F64(multiply_scalar_f64, x * y)
SCALAR_F64(divide_scalar_f64, x / y)

// Double-precision reductions: one partial per block, a shared-memory tree (the block size is a power of two).
extern ""C"" __global__ __launch_bounds__(256) void reduce_sum_f64(const double* input, double* output, int size)
{
    extern __shared__ double f64_scratch[];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    f64_scratch[tid] = (idx < (unsigned int)size) ? input[idx] : 0.0;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s)
            f64_scratch[tid] += f64_scratch[tid + s];
        __syncthreads();
    }
    if (tid == 0)
        output[blockIdx.x] = f64_scratch[0];
}

// The larger (OP >) or smaller (OP <) of two values, a NaN before either.
#define F64_EXTREME(a, b, OP) (((a) != (a)) ? (a) : ((((b) != (b)) || ((b) OP (a))) ? (b) : (a)))
#define REDUCE_EXTREME_F64(NAME, OP) \
extern ""C"" __global__ __launch_bounds__(256) void NAME(const double* input, double* output, int size) \
{ \
    extern __shared__ double f64_scratch[]; \
    unsigned int tid = threadIdx.x; \
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x; \
    /* Past the end, the block's first element: it changes neither extreme. */ \
    f64_scratch[tid] = input[(idx < (unsigned int)size) ? idx : blockIdx.x * blockDim.x]; \
    __syncthreads(); \
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) \
    { \
        if (tid < s) \
        { \
            const double p = f64_scratch[tid]; \
            const double q = f64_scratch[tid + s]; \
            f64_scratch[tid] = F64_EXTREME(p, q, OP); \
        } \
        __syncthreads(); \
    } \
    if (tid == 0) \
        output[blockIdx.x] = f64_scratch[0]; \
}
REDUCE_EXTREME_F64(reduce_max_f64, >)
REDUCE_EXTREME_F64(reduce_min_f64, <)

extern ""C"" __global__ __launch_bounds__(256) void reduce_dot_f64(const double* a, const double* b, double* output, int size)
{
    extern __shared__ double f64_scratch[];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    f64_scratch[tid] = (idx < (unsigned int)size) ? a[idx] * b[idx] : 0.0;
    __syncthreads();
    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s)
            f64_scratch[tid] += f64_scratch[tid + s];
        __syncthreads();
    }
    if (tid == 0)
        output[blockIdx.x] = f64_scratch[0];
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_sum(const float* __restrict__ input, float* __restrict__ output, int size)
{
    extern __shared__ float scratch[];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float val = (idx < (unsigned int)size) ? __ldg(&input[idx]) : 0.0f;

    // Warp-level reduction first (no __syncthreads needed within a warp)
    unsigned int mask = 0xFFFFFFFF;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(mask, val, offset);

    // Write warp results to shared memory
    unsigned int lane = tid & 31;
    unsigned int warpId = tid >> 5;
    if (lane == 0)
        scratch[warpId] = val;
    __syncthreads();

    // Final reduction across warps. Every lane in the first warp participates and
    // lanes beyond numWarps contribute the identity. Using a partial active mask with
    // offsets larger than numWarps makes __shfl_down_sync read an inactive source lane;
    // CUDA leaves that value undefined (observed as zero for 4-element reductions).
    unsigned int numWarps = (blockDim.x + 31) >> 5;
    if (warpId == 0)
    {
        val = lane < numWarps ? scratch[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            val += __shfl_down_sync(0xFFFFFFFF, val, offset);

        if (tid == 0)
            output[blockIdx.x] = val;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_max(const float* __restrict__ input, float* __restrict__ output, int size)
{
    extern __shared__ unsigned int xf_scratch[];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Exact on the bit patterns (ExactFloatKernels): a NaN anywhere is the result, as for NumPy, PyTorch and the CPU kernels (it wins every
    // merge below), and fmaxf no longer flushes a subnormal under fast math.
    unsigned int val = (idx < (unsigned int)size) ? __float_as_uint(__ldg(&input[idx])) : 0xFF800000u;
    if (xf_isnan(val)) val = 0xFFC00000u;

    // Warp-level reduction first (no __syncthreads needed within a warp)
    unsigned int mask = 0xFFFFFFFF;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        unsigned int other = __shfl_down_sync(mask, val, offset);
        val = (xf_isnan(other) || xf_gt(other, val)) ? other : val;
    }

    // Write warp results to shared memory
    unsigned int lane = tid & 31;
    unsigned int warpId = tid >> 5;
    if (lane == 0)
        xf_scratch[warpId] = val;
    __syncthreads();

    // Final reduction across warps; inactive logical lanes contribute -infinity.
    unsigned int numWarps = (blockDim.x + 31) >> 5;
    if (warpId == 0)
    {
        val = lane < numWarps ? xf_scratch[lane] : 0xFF800000u;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            unsigned int other = __shfl_down_sync(0xFFFFFFFF, val, offset);
            val = (xf_isnan(other) || xf_gt(other, val)) ? other : val;
        }

        if (tid == 0)
            output[blockIdx.x] = __uint_as_float(val);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_min(const float* __restrict__ input, float* __restrict__ output, int size)
{
    extern __shared__ unsigned int xf_scratch[];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Exact as reduce_max: a NaN anywhere is the result, +inf identity.
    unsigned int val = (idx < (unsigned int)size) ? __float_as_uint(__ldg(&input[idx])) : 0x7F800000u;
    if (xf_isnan(val)) val = 0xFFC00000u;

    // Warp-level reduction first (no __syncthreads needed within a warp)
    unsigned int mask = 0xFFFFFFFF;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        unsigned int other = __shfl_down_sync(mask, val, offset);
        val = (xf_isnan(other) || xf_lt(other, val)) ? other : val;
    }

    // Write warp results to shared memory
    unsigned int lane = tid & 31;
    unsigned int warpId = tid >> 5;
    if (lane == 0)
        xf_scratch[warpId] = val;
    __syncthreads();

    // Final reduction across warps; inactive logical lanes contribute +infinity.
    unsigned int numWarps = (blockDim.x + 31) >> 5;
    if (warpId == 0)
    {
        val = lane < numWarps ? xf_scratch[lane] : 0x7F800000u;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            unsigned int other = __shfl_down_sync(0xFFFFFFFF, val, offset);
            val = (xf_isnan(other) || xf_lt(other, val)) ? other : val;
        }

        if (tid == 0)
            output[blockIdx.x] = __uint_as_float(val);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void sum_axis(const float* __restrict__ input, float* __restrict__ output, int outerSize, int reduceSize)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)outerSize) return;

    float sum = 0.0f;
    unsigned int baseOffset = idx * (unsigned int)reduceSize;
    for (int i = 0; i < reduceSize; ++i)
        sum += input[baseOffset + (unsigned int)i];
    output[idx] = sum;
}

// Row sum with one BLOCK per row, for rows long enough that sum_axis's one-thread-per-row loop is the
// bottleneck: there each thread walks its own row, so a warp's loads hit 32 different rows (uncoalesced) and a
// call with few rows leaves almost the whole GPU idle while one thread sums serially. Here the block's threads
// stride across the row (coalesced), then reduce through warp shuffles and one shared-memory step. Launched with
// gridDim.x = outerSize and 256 threads.
extern ""C"" __global__ __launch_bounds__(256) void sum_axis_rows(const float* __restrict__ input, float* __restrict__ output, int outerSize, int reduceSize)
{
    __shared__ float warpSums[8];
    unsigned int row = blockIdx.x;
    if (row >= (unsigned int)outerSize) return;

    const float* rowPtr = input + (size_t)row * (unsigned int)reduceSize;
    float sum = 0.0f;
    if ((((size_t)rowPtr & 15) == 0) && reduceSize >= 4) {
        unsigned int n4 = (unsigned int)reduceSize >> 2;
        const float4* row4 = (const float4*)rowPtr;
        for (unsigned int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = __ldg(&row4[i]);
            sum += (v.x + v.y) + (v.z + v.w);
        }
        unsigned int tailStart = n4 << 2;
        for (unsigned int i = tailStart + threadIdx.x; i < (unsigned int)reduceSize; i += blockDim.x)
            sum += __ldg(&rowPtr[i]);
    } else {
        for (unsigned int i = threadIdx.x; i < (unsigned int)reduceSize; i += blockDim.x)
            sum += __ldg(&rowPtr[i]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);

    unsigned int lane = threadIdx.x & 31;
    unsigned int warpId = threadIdx.x >> 5;
    if (lane == 0)
        warpSums[warpId] = sum;
    __syncthreads();

    if (warpId == 0)
    {
        unsigned int numWarps = (blockDim.x + 31) >> 5;
        sum = lane < numWarps ? warpSums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
        if (lane == 0)
            output[row] = sum;
    }
}

// sum_axis_rows divided by the row length: mean_axis likewise gives each row to one thread, so a full reduction (a loss
// mean is one row) summed every element serially on a single thread (4.4 us for 320 floats in the parity LSTM step).
extern ""C"" __global__ __launch_bounds__(256) void mean_axis_rows(const float* __restrict__ input, float* __restrict__ output, int outerSize, int reduceSize)
{
    __shared__ float warpSums[8];
    unsigned int row = blockIdx.x;
    if (row >= (unsigned int)outerSize) return;

    const float* rowPtr = input + (size_t)row * (unsigned int)reduceSize;
    float sum = 0.0f;
    if ((((size_t)rowPtr & 15) == 0) && reduceSize >= 4) {
        unsigned int n4 = (unsigned int)reduceSize >> 2;
        const float4* row4 = (const float4*)rowPtr;
        for (unsigned int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = __ldg(&row4[i]);
            sum += (v.x + v.y) + (v.z + v.w);
        }
        unsigned int tailStart = n4 << 2;
        for (unsigned int i = tailStart + threadIdx.x; i < (unsigned int)reduceSize; i += blockDim.x)
            sum += __ldg(&rowPtr[i]);
    } else {
        for (unsigned int i = threadIdx.x; i < (unsigned int)reduceSize; i += blockDim.x)
            sum += __ldg(&rowPtr[i]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);

    unsigned int lane = threadIdx.x & 31;
    unsigned int warpId = threadIdx.x >> 5;
    if (lane == 0)
        warpSums[warpId] = sum;
    __syncthreads();

    if (warpId == 0)
    {
        unsigned int numWarps = (blockDim.x + 31) >> 5;
        sum = lane < numWarps ? warpSums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
        if (lane == 0)
            output[row] = sum / (float)reduceSize;
    }
}

// #1150: one long row split across blocks. Block (chunk, row) sums elements [chunk * chunkLen, (chunk + 1) * chunkLen) of
// its row (clipped to reduceSize) into partial[row * chunks + chunk], with float4 vectorized coalesced loads and fixed
// shuffle tree; a second SumAxis over the partials finishes. The partition and both orders are fixed, so the result is
// deterministic. Launched with grid (chunks, outerSize) and 256 threads.
extern ""C"" __global__ __launch_bounds__(256) void sum_axis_rows_split(const float* __restrict__ input, float* __restrict__ partial,
    int reduceSize, int chunks, int chunkLen)
{
    __shared__ double warpSums[8];
    unsigned int chunk = blockIdx.x, row = blockIdx.y;
    size_t start = (size_t)chunk * (unsigned int)chunkLen;
    size_t end = start + (unsigned int)chunkLen;
    if (end > (size_t)(unsigned int)reduceSize) end = (size_t)(unsigned int)reduceSize;
    const float* rowPtr = input + (size_t)row * (unsigned int)reduceSize;
    double sum = 0.0;
    if (start < end)
    {
        const float* chunkPtr = rowPtr + start;
        size_t len = end - start;
        if ((((size_t)chunkPtr) & 15ULL) == 0ULL && len >= 4)
        {
            size_t len4 = len >> 2;
            const float4* __restrict__ ptr4 = (const float4*)chunkPtr;
            for (size_t i = threadIdx.x; i < len4; i += blockDim.x)
            {
                float4 v = __ldg(&ptr4[i]);
                sum += ((double)v.x + (double)v.y) + ((double)v.z + (double)v.w);
            }
            size_t tail = len4 << 2;
            for (size_t i = tail + threadIdx.x; i < len; i += blockDim.x)
                sum += (double)__ldg(&chunkPtr[i]);
        }
        else
        {
            for (size_t i = threadIdx.x; i < len; i += blockDim.x)
                sum += (double)__ldg(&chunkPtr[i]);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset);

    unsigned int lane = threadIdx.x & 31;
    unsigned int warpId = threadIdx.x >> 5;
    if (lane == 0)
        warpSums[warpId] = sum;
    __syncthreads();

    if (warpId == 0)
    {
        unsigned int numWarps = (blockDim.x + 31) >> 5;
        sum = lane < numWarps ? warpSums[lane] : 0.0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset);
        if (lane == 0)
            partial[(size_t)row * (unsigned int)chunks + chunk] = (float)sum;
    }
}

// Warp-per-row float4 sum / mean: 8 warps per 256-thread block (8 rows/block), zero shared memory, zero __syncthreads().
extern ""C"" __global__ __launch_bounds__(256) void sum_axis_rows_warp(
    const float* __restrict__ input, float* __restrict__ output, int outerSize, int reduceSize)
{
    unsigned int warpGlobal = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warpGlobal >= (unsigned int)outerSize) return;
    unsigned int lane = threadIdx.x & 31;
    const float* rowPtr = input + (size_t)warpGlobal * (unsigned int)reduceSize;
    double sum = 0.0;
    if ((((size_t)rowPtr) & 15ULL) == 0ULL)
    {
        unsigned int n4 = (unsigned int)reduceSize >> 2;
        const float4* __restrict__ ptr4 = (const float4*)rowPtr;
        for (unsigned int i = lane; i < n4; i += 32)
        {
            float4 v = __ldg(&ptr4[i]);
            sum += ((double)v.x + (double)v.y) + ((double)v.z + (double)v.w);
        }
        unsigned int tail = n4 << 2;
        for (unsigned int i = tail + lane; i < (unsigned int)reduceSize; i += 32)
            sum += (double)__ldg(&rowPtr[i]);
    }
    else
    {
        for (unsigned int i = lane; i < (unsigned int)reduceSize; i += 32)
            sum += (double)__ldg(&rowPtr[i]);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset);
    if (lane == 0)
        output[warpGlobal] = (float)sum;
}

extern ""C"" __global__ __launch_bounds__(256) void mean_axis_rows_warp(
    const float* __restrict__ input, float* __restrict__ output, int outerSize, int reduceSize)
{
    unsigned int warpGlobal = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (warpGlobal >= (unsigned int)outerSize) return;
    unsigned int lane = threadIdx.x & 31;
    const float* rowPtr = input + (size_t)warpGlobal * (unsigned int)reduceSize;
    double sum = 0.0;
    if ((((size_t)rowPtr) & 15ULL) == 0ULL)
    {
        unsigned int n4 = (unsigned int)reduceSize >> 2;
        const float4* __restrict__ ptr4 = (const float4*)rowPtr;
        for (unsigned int i = lane; i < n4; i += 32)
        {
            float4 v = __ldg(&ptr4[i]);
            sum += ((double)v.x + (double)v.y) + ((double)v.z + (double)v.w);
        }
        unsigned int tail = n4 << 2;
        for (unsigned int i = tail + lane; i < (unsigned int)reduceSize; i += 32)
            sum += (double)__ldg(&rowPtr[i]);
    }
    else
    {
        for (unsigned int i = lane; i < (unsigned int)reduceSize; i += 32)
            sum += (double)__ldg(&rowPtr[i]);
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset);
    if (lane == 0)
        output[warpGlobal] = (float)(sum / (double)reduceSize);
}

// Final stage for split MeanAxis: reduces partials and multiplies by invReduceSize.
extern ""C"" __global__ __launch_bounds__(256) void sum_axis_rows_scale(
    const float* __restrict__ input, float* __restrict__ output, int outerSize, int reduceSize, float scale)
{
    __shared__ float warpSums[8];
    unsigned int row = blockIdx.x;
    if (row >= (unsigned int)outerSize) return;
    const float* rowPtr = input + (size_t)row * (unsigned int)reduceSize;
    float sum = 0.0f;
    for (unsigned int i = threadIdx.x; i < (unsigned int)reduceSize; i += blockDim.x)
        sum += __ldg(&rowPtr[i]);
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset);
    unsigned int lane = threadIdx.x & 31;
    unsigned int warpId = threadIdx.x >> 5;
    if (lane == 0) warpSums[warpId] = sum;
    __syncthreads();
    if (warpId == 0)
    {
        unsigned int numWarps = (blockDim.x + 31) >> 5;
        sum = lane < numWarps ? warpSums[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, offset);
        if (lane == 0)
            output[row] = sum * scale;
    }
}

__device__ __forceinline__ void bias_add_at(float* __restrict__ data, const float* __restrict__ bias, int rows, int cols, int gridStrideY)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = gridStrideY;
    if (col >= cols || row >= rows) return;
    data[row * cols + col] += __ldg(&bias[col]);
}
extern ""C"" __global__ __launch_bounds__(256) void bias_add(float* __restrict__ data, const float* __restrict__ bias, int rows, int cols)
{
    // gridDim.y is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideY = blockIdx.y; gridStrideY < rows; gridStrideY += gridDim.y)
        bias_add_at(data, bias, rows, cols, gridStrideY);
}

// Bias add with separate output: C[i,j] = A[i,j] + bias[j], over the flat [rows * cols] range (grid-stride). One block
// per row left most of a block idle for a linear layer's 64-128 columns (~80 GB/s on a GTX 1660 Ti). With cols % 4 == 0
// (and 16-byte aligned A and C, which the caller checks) each thread moves a float4: vec4 = 1. relu = 1 also applies
// relu_nan_safe to each sum -- the relu kernel's operation, so the fused pass equals bias_add_out followed by relu.
// A and C carry no __restrict__: C may be A (in place); each element is read once, before it is written.
extern ""C"" __global__ __launch_bounds__(256) void bias_add_out(const float* A, const float* __restrict__ bias, float* C, int rows, int cols, int vec4, int relu)
{
    long long stride = (long long)gridDim.x * blockDim.x;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (vec4)
    {
        long long total4 = (long long)rows * cols / 4;
        int cols4 = cols / 4;
        const float4* a4 = (const float4*)A;
        const float4* b4 = (const float4*)bias;
        float4* c4 = (float4*)C;
        for (; i < total4; i += stride)
        {
            float4 a = a4[i], b = __ldg(&b4[i % cols4]);
            float4 s = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            if (relu) s = make_float4(relu_nan_safe(s.x), relu_nan_safe(s.y), relu_nan_safe(s.z), relu_nan_safe(s.w));
            c4[i] = s;
        }
        return;
    }
    long long total = (long long)rows * cols;
    for (; i < total; i += stride)
    {
        float s = A[i] + __ldg(&bias[i % cols]);
        C[i] = relu ? relu_nan_safe(s) : s;
    }
}

// Conv2D bias add in NCHW format: output[b,c,h,w] += bias[c]
// Uses 2D grid to eliminate integer division/modulo:
//   blockIdx.y = batch * channel index, blockIdx.x * blockDim.x + threadIdx.x = spatial index
// gridDim.y is capped at 65535 by the hardware, so the launch clamps it and each block strides over the
// remaining (batch, channel) rows: batch 128 x 512 channels is 65536 rows, one more than a grid can hold.
// conv2d_bias_add written out of place: output = input + bias[channel], one pass. The in-place form needed the input
// copied into a zero-filled output first (a fill, a copy and the add: three passes over a convolution's output).
extern ""C"" __global__ __launch_bounds__(256) void conv2d_bias_add_out(const float* __restrict__ input,
    const float* __restrict__ bias, float* __restrict__ output, int batch, int channels, int spatialSize)
{
    int spatialIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (spatialIdx >= spatialSize) return;
    int rows = batch * channels;
    for (int bc = blockIdx.y; bc < rows; bc += gridDim.y)
    {
        long long i = (long long)bc * spatialSize + spatialIdx;
        output[i] = input[i] + __ldg(&bias[bc % channels]);
    }
}
extern ""C"" __global__ __launch_bounds__(256) void conv2d_bias_add(float* __restrict__ output, const float* __restrict__ bias, int batch, int channels, int spatialSize)
{
    int spatialIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (spatialIdx >= spatialSize) return;
    int rows = batch * channels;
    for (int bc = blockIdx.y; bc < rows; bc += gridDim.y)
        output[(long long)bc * spatialSize + spatialIdx] += __ldg(&bias[bc % channels]);
}

// ===========================================================================
// TRIGONOMETRIC KERNELS
// ===========================================================================













// ===========================================================================
// HYPERBOLIC KERNELS
// ===========================================================================











// ===========================================================================
// ADDITIONAL UNARY KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void reciprocal_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = 1.0f / A[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void cbrt_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = cbrtf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void log10_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    B[idx] = fabsf(x - 1.0f) < 0.25f
        ? log1pf(x - 1.0f) * 0.4342944819032518f
        : log10f(x);
}

extern ""C"" __global__ __launch_bounds__(256) void negate_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // The sign bit flipped on the bits (IEEE negate): -x under --use_fast_math flushed a subnormal to zero, which made
    // amin = -max(-x) lose every subnormal.
    B[idx] = xf_negf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void floor_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = floorf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void ceil_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = ceilf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void round_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = rintf(A[idx]); // Match CPU TensorRound and embedding IDs at half-integers.
}

extern ""C"" __global__ __launch_bounds__(256) void trunc_vector(const float* __restrict__ A, float* __restrict__ B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = truncf(A[idx]);
}

// ===========================================================================
// VECTORIZED (float4) UNARY KERNELS - 128-bit loads/stores
// Each thread processes 4 elements. size4 = originalSize / 4.
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void relu_vec4(const float* __restrict__ input, float* __restrict__ output, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(input)[idx];
    // Use relu_nan_safe so NaN propagates here too — same contract as scalar relu.
    float4 r;
    r.x = relu_nan_safe(v.x);
    r.y = relu_nan_safe(v.y);
    r.z = relu_nan_safe(v.z);
    r.w = relu_nan_safe(v.w);
    reinterpret_cast<float4*>(output)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void sigmoid_vec4(const float* __restrict__ input, float* __restrict__ output, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(input)[idx];
    float4 r;
    r.x = 1.0f / (1.0f + expf(-v.x));
    r.y = 1.0f / (1.0f + expf(-v.y));
    r.z = 1.0f / (1.0f + expf(-v.z));
    r.w = 1.0f / (1.0f + expf(-v.w));
    reinterpret_cast<float4*>(output)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void tanh_activation_vec4(const float* __restrict__ input, float* __restrict__ output, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(input)[idx];
    float4 r;
    r.x = tanhf(v.x);
    r.y = tanhf(v.y);
    r.z = tanhf(v.z);
    r.w = tanhf(v.w);
    reinterpret_cast<float4*>(output)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void gelu_vec4(const float* __restrict__ input, float* __restrict__ output, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    const float sqrt2OverPi = 0.7978845608f;
    const float coeff = 0.044715f;
    float4 v = reinterpret_cast<const float4*>(input)[idx];
    float4 r;
    { float x = v.x; float x3 = x*x*x; float inner = sqrt2OverPi * (x + coeff * x3); r.x = 0.5f * x * (1.0f + tanhf(inner)); }
    { float x = v.y; float x3 = x*x*x; float inner = sqrt2OverPi * (x + coeff * x3); r.y = 0.5f * x * (1.0f + tanhf(inner)); }
    { float x = v.z; float x3 = x*x*x; float inner = sqrt2OverPi * (x + coeff * x3); r.z = 0.5f * x * (1.0f + tanhf(inner)); }
    { float x = v.w; float x3 = x*x*x; float inner = sqrt2OverPi * (x + coeff * x3); r.w = 0.5f * x * (1.0f + tanhf(inner)); }
    reinterpret_cast<float4*>(output)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void swish_vec4(const float* __restrict__ input, float* __restrict__ output, int size4)
{
    int idx0 = blockIdx.x * (blockDim.x * 2) + threadIdx.x;
    int idx1 = idx0 + blockDim.x;
    const float4* in4 = reinterpret_cast<const float4*>(input);
    float4* out4 = reinterpret_cast<float4*>(output);
    if (idx1 < size4) {
        float4 v0 = __ldg(in4 + idx0);
        float4 v1 = __ldg(in4 + idx1);
        float4 r0, r1;
        r0.x = __fdividef(v0.x, 1.0f + __expf(-v0.x));
        r0.y = __fdividef(v0.y, 1.0f + __expf(-v0.y));
        r0.z = __fdividef(v0.z, 1.0f + __expf(-v0.z));
        r0.w = __fdividef(v0.w, 1.0f + __expf(-v0.w));
        r1.x = __fdividef(v1.x, 1.0f + __expf(-v1.x));
        r1.y = __fdividef(v1.y, 1.0f + __expf(-v1.y));
        r1.z = __fdividef(v1.z, 1.0f + __expf(-v1.z));
        r1.w = __fdividef(v1.w, 1.0f + __expf(-v1.w));
        out4[idx0] = r0;
        out4[idx1] = r1;
    } else if (idx0 < size4) {
        float4 v0 = __ldg(in4 + idx0);
        float4 r0;
        r0.x = __fdividef(v0.x, 1.0f + __expf(-v0.x));
        r0.y = __fdividef(v0.y, 1.0f + __expf(-v0.y));
        r0.z = __fdividef(v0.z, 1.0f + __expf(-v0.z));
        r0.w = __fdividef(v0.w, 1.0f + __expf(-v0.w));
        out4[idx0] = r0;
    }
}

extern ""C"" __global__ __launch_bounds__(256) void abs_vector_vec4(const float* __restrict__ A, float* __restrict__ B, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(A)[idx];
    float4 r;
    r.x = xf_absf(v.x);
    r.y = xf_absf(v.y);
    r.z = xf_absf(v.z);
    r.w = xf_absf(v.w);
    reinterpret_cast<float4*>(B)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void exp_vector_vec4(const float* __restrict__ A, float* __restrict__ B, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(A)[idx];
    float4 r;
    r.x = expf(v.x); r.y = expf(v.y); r.z = expf(v.z); r.w = expf(v.w);
    reinterpret_cast<float4*>(B)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void log_vector_vec4(const float* __restrict__ A, float* __restrict__ B, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(A)[idx];
    float4 r;
    r.x = logf(v.x); r.y = logf(v.y); r.z = logf(v.z); r.w = logf(v.w);
    reinterpret_cast<float4*>(B)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void sqrt_vector_vec4(const float* __restrict__ A, float* __restrict__ B, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(A)[idx];
    float4 r;
    r.x = sqrtf(v.x); r.y = sqrtf(v.y); r.z = sqrtf(v.z); r.w = sqrtf(v.w);
    reinterpret_cast<float4*>(B)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void negate_vector_vec4(const float* __restrict__ A, float* __restrict__ B, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(A)[idx];
    float4 r;
    r.x = xf_negf(v.x); r.y = xf_negf(v.y); r.z = xf_negf(v.z); r.w = xf_negf(v.w);
    reinterpret_cast<float4*>(B)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void scale_vector_vec4(const float* __restrict__ A, float* __restrict__ B, float scalar, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(A)[idx];
    float4 r;
    r.x = v.x * scalar; r.y = v.y * scalar; r.z = v.z * scalar; r.w = v.w * scalar;
    reinterpret_cast<float4*>(B)[idx] = r;
}

// ===========================================================================
// VECTORIZED (float4) BINARY KERNELS
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void add_vectors_vec4(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    c.x = a.x + b.x; c.y = a.y + b.y; c.z = a.z + b.z; c.w = a.w + b.w;
    reinterpret_cast<float4*>(C)[idx] = c;
}

extern ""C"" __global__ __launch_bounds__(256) void subtract_vectors_vec4(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    c.x = a.x - b.x; c.y = a.y - b.y; c.z = a.z - b.z; c.w = a.w - b.w;
    reinterpret_cast<float4*>(C)[idx] = c;
}

extern ""C"" __global__ __launch_bounds__(256) void multiply_vectors_vec4(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    c.x = a.x * b.x; c.y = a.y * b.y; c.z = a.z * b.z; c.w = a.w * b.w;
    reinterpret_cast<float4*>(C)[idx] = c;
}

extern ""C"" __global__ __launch_bounds__(256) void divide_vectors_vec4(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    c.x = (b.x != 0.0f) ? (a.x / b.x) : 0.0f;
    c.y = (b.y != 0.0f) ? (a.y / b.y) : 0.0f;
    c.z = (b.z != 0.0f) ? (a.z / b.z) : 0.0f;
    c.w = (b.w != 0.0f) ? (a.w / b.w) : 0.0f;
    reinterpret_cast<float4*>(C)[idx] = c;
}

extern ""C"" __global__ __launch_bounds__(256) void min_vectors_vec4(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    // a < b ? a : b, as min_vectors and the CPU engine (x86 MINPS); see max_vectors_vec4.
    c.x = xf_minf(a.x, b.x); c.y = xf_minf(a.y, b.y); c.z = xf_minf(a.z, b.z); c.w = xf_minf(a.w, b.w);
    reinterpret_cast<float4*>(C)[idx] = c;
}

extern ""C"" __global__ __launch_bounds__(256) void max_vectors_vec4(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    // a > b ? a : b, as max_vectors and the CPU engine (x86 MAXPS: the second operand when either is NaN). fmaxf
    // dropped the NaN instead, so a NaN's fate depended on whether the buffers happened to be 16-byte aligned.
    c.x = xf_maxf(a.x, b.x); c.y = xf_maxf(a.y, b.y); c.z = xf_maxf(a.z, b.z); c.w = xf_maxf(a.w, b.w);
    reinterpret_cast<float4*>(C)[idx] = c;
}
"u8) + KernelSourceResources.Read("CudaChannelEpilogue.c");
        }

        public static string[] GetKernelNames()
        {
            return new[]
            {
                // Activations
                "relu",
                "sigmoid",
                "tanh_activation",
                "gelu",
                "swish",
                "mish",
                "softplus",
                "hardswish",
                "selu",
                "hardsigmoid",
                "hardtanh",
                "leaky_relu",
                "softmax",
                // Activation backward
                "relu_backward",
                "leaky_relu_backward",
                "sigmoid_backward",
                "tanh_backward",
                "gelu_backward",
                "swish_backward",
                "mish_backward",
                "softplus_backward",
                "hardswish_backward",
                "selu_backward",
                "hardsigmoid_backward",
                "hardtanh_backward",
                // New activation forward + backward
                "relu6",
                "relu6_backward",
                "prelu",
                "prelu_backward_input",
                "prelu_backward_alpha",
                "prelu_backward_alpha_deterministic",
                "rrelu",
                "rrelu_backward",
                "threshold_forward",
                "threshold_backward",
                "soft_shrink_forward",
                "reciprocal_backward",
                "var_backward",
                "std_backward",
                "masked_fill_backward",
                "where_backward",
                "norm_backward",
                "logsumexp_backward",
                "avg_pool1d", "max_pool1d", "bilinear_upsample2d", "bilinear_upsample2d_2d",
                "scatter_mean", "scatter_mean_activation_deterministic", "scatter_mean_divide",
                // Element-wise binary
                "add_vectors", "fma_vectors",
                "subtract_vectors",
                "multiply_vectors",
                "divide_vectors",
                "min_vectors",
                "max_vectors",
                // Scalar ops
                "scale_vector",
                "scale_by_device_scalar",
                "power_scalar",
                // Unary math
                "abs_vector",
                "exp_vector",
                "log_vector",
                "log2_vector",
                "exp2_vector",
                "exp10_vector",
                "expm1_vector",
                "log1p_vector",
                "sqrt_vector",
                "sign_vector",
                // Trigonometric
                // Hyperbolic
                // Additional unary
                "reciprocal_vector",
                "cbrt_vector",
                "log10_vector",
                "negate_vector",
                "floor_vector",
                "ceil_vector",
                "round_vector",
                "trunc_vector",
                // Reductions
                "reduce_sum",
                "reduce_sum_f64",
                "reduce_dot_f64",
                "reduce_max_f64",
                "reduce_min_f64",
                "add_f64",
                "subtract_f64",
                "multiply_f64",
                "divide_f64",
                "negate_f64",
                "abs_f64",
                "sqrt_f64",
                "exp_f64",
                "log_f64",
                "tanh_f64",
                "sigmoid_f64",
                "relu_f64",
                "add_scalar_f64",
                "subtract_scalar_f64",
                "multiply_scalar_f64",
                "divide_scalar_f64",
                "reduce_max",
                "reduce_min",
                "squared_deviation_from_mean",
                "sum_axis",
                "sum_axis_rows",
                "mean_axis_rows",
                "sum_axis_rows_split",
                "sum_axis_rows_warp",
                "mean_axis_rows_warp",
                "sum_axis_rows_scale",
                "bias_add",
                "bias_add_out",
                "conv2d_bias_add",
                "conv_epilogue_nhwc_nchw",
                "channel_epilogue_fwd",
                "channel_epilogue_bwd",
                "channel_epilogue_flat_fwd",
                "channel_epilogue_flat_bwd",
                "layout_transpose_tiles",
                "conv2d_bias_add_out",
                // Vectorized (float4) unary
                "relu_vec4",
                "sigmoid_vec4",
                "tanh_activation_vec4",
                "gelu_vec4",
                "swish_vec4",
                "softmax_warp_vec4",
                "abs_vector_vec4",
                "exp_vector_vec4",
                "log_vector_vec4",
                "sqrt_vector_vec4",
                "negate_vector_vec4",
                "scale_vector_vec4",
                // Vectorized (float4) binary
                "add_vectors_vec4",
                "subtract_vectors_vec4",
                "multiply_vectors_vec4",
                "divide_vectors_vec4",
                "min_vectors_vec4",
                "max_vectors_vec4"
            };
        }
    }
}
