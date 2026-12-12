// Copyright (c) CrowdTrainer LLC. All rights reserved.
// HIP activation kernels and simple elementwise ops.
// HIP is source-compatible with CUDA device code.

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

internal static class HipActivationKernels
{
    public static string GetSource()
    {
        // Note: hiprtc provides device intrinsics built-in, no includes needed
        // blockIdx, blockDim, threadIdx, expf, tanhf, etc. are all available
        return ExactFloatKernels.Cuda + global::AiDotNet.Tensors.Engines.Compilation.GeneratedKernels.GeneratedKernelUtf8.Decode(@"
// HIP RTC Compatibility - no includes needed, device intrinsics are built-in
#ifndef INFINITY
#define INFINITY __builtin_huge_valf()
#endif

extern ""C"" __global__ __launch_bounds__(256) void relu(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    // NaN passes (tested on its bits: the module compiles with fast math, which may fold x != x).
    output[idx] = (__float_as_int(x) & 0x7fffffff) > 0x7f800000 ? x : (x > 0.0f ? x : 0.0f);
}

extern ""C"" __global__ __launch_bounds__(256) void sigmoid(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = 1.0f / (1.0f + expf(-x));
}

extern ""C"" __global__ __launch_bounds__(256) void tanh_activation(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // Clamp to avoid NaN on some GPU drivers; tanh saturates to +/-1 for |x| > ~10
    float v = input[idx];
    // fmaxf/fminf drop a NaN operand, so the clamp alone turned tanh(NaN) into -1.
    float x = fminf(fmaxf(v, -20.0f), 20.0f);
    output[idx] = (__float_as_uint(v) & 0x7fffffffu) > 0x7f800000u ? v : tanhf(x);   // a bit test: fast math folds v != v
}

extern ""C"" __global__ __launch_bounds__(256) void gelu(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    const float sqrt2OverPi = 0.7978845608f;
    const float coeff = 0.044715f;
    float x = input[idx];
    float x3 = x * x * x;
    float inner = sqrt2OverPi * (x + coeff * x3);
    output[idx] = 0.5f * x * (1.0f + tanhf(inner));
}

extern ""C"" __global__ __launch_bounds__(256) void swish(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x / (1.0f + expf(-x));
}

extern ""C"" __global__ __launch_bounds__(256) void leaky_relu(const float* input, float* output, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x > 0.0f ? x : alpha * x;
}

extern ""C"" __global__ __launch_bounds__(256) void leaky_relu_backward(const float* gradOutput, const float* input, float* gradInput, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float grad = gradOutput[idx];
    float x = input[idx];
    gradInput[idx] = x > 0.0f ? grad : alpha * grad;
}

extern ""C"" __global__ __launch_bounds__(256) void elu(const float* input, float* output, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x > 0.0f ? x : alpha * expm1f(x);
}

extern ""C"" __global__ __launch_bounds__(256) void elu_backward(const float* gradOutput, const float* input, const float* output, float* gradInput, float alpha, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float grad = gradOutput[idx];
    float x = input[idx];
    float y = output[idx];
    gradInput[idx] = x > 0.0f ? grad : grad * (y + alpha);
}

extern ""C"" __global__ __launch_bounds__(256) void swish_backward(const float* gradOutput, const float* input, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float sigmoid = 1.0f / (1.0f + expf(-x));
    float swish = x * sigmoid;
    gradInput[idx] = gradOutput[idx] * (swish + sigmoid * (1.0f - swish));
}

// Warp-level reduction helpers using HIP shuffle intrinsics
// Use warpSize/2 as initial offset to handle both 32-wide and 64-wide wavefronts
__device__ __forceinline__ float warpReduceMax(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_down(val, offset));
    return val;
}

__device__ __forceinline__ float warpReduceSum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
        val += __shfl_down(val, offset);
    return val;
}

// Parallel softmax: 1 block per row, 256 threads cooperate on reduction
// Uses warp shuffles for the last warp, shared memory tree for inter-warp
extern ""C"" __global__ __launch_bounds__(256) void softmax(const float* input, float* output, int batchSize, int features)
{
    int batch = blockIdx.x;
    if (batch >= batchSize) return;

    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int baseIdx = batch * features;
    int warpId = tid / warpSize;
    int lane = tid % warpSize;

    // Phase 1: Find max (parallel reduction with warp shuffles)
    float localMax = -INFINITY;
    for (int f = tid; f < features; f += blockDim.x) {
        localMax = fmaxf(localMax, input[baseIdx + f]);
    }
    localMax = warpReduceMax(localMax);
    int numWarps = (blockDim.x + warpSize - 1) / warpSize;
    if (lane == 0) smem[warpId] = localMax;
    __syncthreads();
    if (warpId == 0) {
        localMax = (lane < numWarps) ? smem[lane] : -INFINITY;
        localMax = warpReduceMax(localMax);
    }
    if (tid == 0) smem[0] = localMax;
    __syncthreads();
    float maxVal = smem[0];
    __syncthreads();

    // Phase 2: Compute sum of exp(x - max)
    float localSum = 0.0f;
    for (int f = tid; f < features; f += blockDim.x) {
        float expVal = expf(input[baseIdx + f] - maxVal);
        output[baseIdx + f] = expVal;
        localSum += expVal;
    }
    localSum = warpReduceSum(localSum);
    if (lane == 0) smem[warpId] = localSum;
    __syncthreads();
    if (warpId == 0) {
        localSum = (lane < numWarps) ? smem[lane] : 0.0f;
        localSum = warpReduceSum(localSum);
    }
    if (tid == 0) smem[0] = localSum;
    __syncthreads();
    float invSum = (smem[0] > 0.0f) ? (1.0f / smem[0]) : 1.0f;

    // Phase 3: Normalize
    for (int f = tid; f < features; f += blockDim.x) {
        output[baseIdx + f] *= invSum;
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

extern ""C"" __global__ __launch_bounds__(256) void add_vectors(const float* A, const float* B, float* C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    C[idx] = A[idx] + B[idx];
}

// Add then activation in one pass (the residual join of a ResNet block): the same arithmetic as add_vectors followed
// by relu / sigmoid / gelu, without writing and re-reading the sum.
// relu's contract: a NaN sum stays NaN (tested on the bits, which fast math cannot fold), -0 becomes +0.
__device__ __forceinline__ float add_act_relu(float v)
{
    return ((__float_as_uint(v) & 0x7fffffffu) > 0x7f800000u) ? v : (v > 0.0f ? v : 0.0f);
}
__device__ __forceinline__ float add_act_sigmoid(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ __forceinline__ float add_act_gelu(float v)
{
    const float sqrt2OverPi = 0.7978845608f;
    const float coeff = 0.044715f;
    return 0.5f * v * (1.0f + tanhf(sqrt2OverPi * (v + coeff * v * v * v)));
}

#define ADD_ACT_KERNELS(NAME, ACT) \
extern ""C"" __global__ __launch_bounds__(256) void NAME(const float* A, const float* B, float* C, int size) \
{ \
    int idx = blockIdx.x * blockDim.x + threadIdx.x; \
    if (idx >= size) return; \
    C[idx] = ACT(A[idx] + B[idx]); \
} \
extern ""C"" __global__ __launch_bounds__(256) void NAME##_vec4(const float* A, const float* B, float* C, int size4) \
{ \
    int idx = blockIdx.x * blockDim.x + threadIdx.x; \
    if (idx >= size4) return; \
    float4 a = reinterpret_cast<const float4*>(A)[idx]; \
    float4 b = reinterpret_cast<const float4*>(B)[idx]; \
    float4 c; \
    c.x = ACT(a.x + b.x); c.y = ACT(a.y + b.y); c.z = ACT(a.z + b.z); c.w = ACT(a.w + b.w); \
    reinterpret_cast<float4*>(C)[idx] = c; \
}

ADD_ACT_KERNELS(add_relu, add_act_relu)
ADD_ACT_KERNELS(add_sigmoid, add_act_sigmoid)
ADD_ACT_KERNELS(add_gelu, add_act_gelu)

extern ""C"" __global__ __launch_bounds__(256) void subtract_vectors(const float* A, const float* B, float* C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    C[idx] = A[idx] - B[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void multiply_vectors(const float* A, const float* B, float* C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    C[idx] = A[idx] * B[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void divide_vectors(const float* A, const float* B, float* C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float b = B[idx];
    C[idx] = (b != 0.0f) ? (A[idx] / b) : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void min_vectors(const float* A, const float* B, float* C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float a = A[idx];
    float b = B[idx];
    // a < b ? a : b (x86 MINPS, the CPU engine), decided on the bit patterns (ExactFloatKernels): fast math flushes subnormals.
    C[idx] = xf_minf(a, b);
}

extern ""C"" __global__ __launch_bounds__(256) void max_vectors(const float* A, const float* B, float* C, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float a = A[idx];
    float b = B[idx];
    // a > b ? a : b (x86 MAXPS, the CPU engine), decided on the bit patterns.
    C[idx] = xf_maxf(a, b);
}

extern ""C"" __global__ __launch_bounds__(256) void scale_vector(const float* A, float* B, float scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = A[idx] * scalar;
}

// In-place multiply of every element by a DEVICE-resident scalar (scalar[0]). Mirrors the CUDA kernel of
// the same name; keeps the GPU-resident global-L2 gradient clip from round-tripping the scale to the host.
extern ""C"" __global__ __launch_bounds__(256) void scale_by_device_scalar(float* buf, const float* scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    buf[idx] *= scalar[0];
}

extern ""C"" __global__ __launch_bounds__(256) void abs_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    // The sign bit cleared, as abs_vector_vec4 and the CPU engine: x < 0 ? -x : x kept -0 and lost subnormals to fast math.
    B[idx] = xf_absf(x);
}

extern ""C"" __global__ __launch_bounds__(256) void exp_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = expf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void log_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = logf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void log2_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = log2f(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void exp2_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = exp2f(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void exp10_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = powf(10.0f, A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void expm1_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = expm1f(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void log1p_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = log1pf(A[idx]);   // logf(1 + x) keeps only a few digits of a small x
}

extern ""C"" __global__ __launch_bounds__(256) void sqrt_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = sqrtf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void sign_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    // 1, -1, or +0 for both zeros and NaN (the CPU engine), on the bits so a subnormal keeps its sign under fast math.
    B[idx] = xf_signf(x);
}

extern ""C"" __global__ __launch_bounds__(256) void squared_deviation_from_mean(
    const float* input, const float* mean, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float difference = input[idx] - mean[0];
    output[idx] = difference * difference;
}

extern ""C"" __global__ __launch_bounds__(256) void clip_by_norm_from_squared_sum(
    const float* input, const float* squaredSum, float* output, float maximumNorm, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float norm = sqrtf(fmaxf(squaredSum[0], 0.0f));
    float scale = norm > maximumNorm ? maximumNorm / norm : 1.0f;
    output[idx] = input[idx] * scale;
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_add_accumulate_deterministic(
    const float* source, const int* indices, float* destination, int sourceSize, int destinationSize)
{
    int destinationIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (destinationIndex >= destinationSize) return;
    float value = destination[destinationIndex];
    for (int sourceIndex = 0; sourceIndex < sourceSize; ++sourceIndex)
        if (indices[sourceIndex] == destinationIndex) value += source[sourceIndex];
    destination[destinationIndex] = value;
}

extern ""C"" __global__ __launch_bounds__(256) void power_scalar(const float* A, float* B, float exponent, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    // Fast pow implementations route through log2(x), which is invalid for a
    // negative x even when the exponent is integral. Compute the magnitude
    // from |x| and restore the sign for odd exponents.
    if (x < 0.0f && exponent == truncf(exponent))
    {
        float magnitude = powf(-x, exponent);
        B[idx] = (fmodf(fabsf(exponent), 2.0f) == 1.0f) ? -magnitude : magnitude;
    }
    else
    {
        B[idx] = powf(x, exponent);
    }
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

extern ""C"" __global__ __launch_bounds__(256) void reduce_sum(const float* input, float* output, int size)
{
    extern __shared__ float scratch[];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float val = (idx < (unsigned int)size) ? input[idx] : 0.0f;
    scratch[tid] = val;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s)
            scratch[tid] += scratch[tid + s];
        __syncthreads();
    }

    if (tid == 0)
        output[blockIdx.x] = scratch[0];
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_max(const float* input, float* output, int size)
{
    extern __shared__ unsigned int xf_scratch[];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Exact on the bit patterns (ExactFloatKernels): a NaN anywhere is the result, as for NumPy, PyTorch and the CPU kernels (it wins every
    // merge below), and the compare no longer flushes a subnormal under fast math. Ties keep the left operand.
    unsigned int val = (idx < (unsigned int)size) ? __float_as_uint(input[idx]) : 0xFF800000u;
    if (xf_isnan(val)) val = 0xFFC00000u;
    xf_scratch[tid] = val;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s)
        {
            unsigned int other = xf_scratch[tid + s];
            if (xf_isnan(other) || xf_gt(other, xf_scratch[tid]))
                xf_scratch[tid] = other;
        }
        __syncthreads();
    }

    if (tid == 0)
        output[blockIdx.x] = __uint_as_float(xf_scratch[0]);
}

extern ""C"" __global__ __launch_bounds__(256) void reduce_min(const float* input, float* output, int size)
{
    extern __shared__ unsigned int xf_scratch[];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Exact as reduce_max: a NaN anywhere is the result, +inf identity.
    unsigned int val = (idx < (unsigned int)size) ? __float_as_uint(input[idx]) : 0x7F800000u;
    if (xf_isnan(val)) val = 0xFFC00000u;
    xf_scratch[tid] = val;
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (tid < s)
        {
            unsigned int other = xf_scratch[tid + s];
            if (xf_isnan(other) || xf_lt(other, xf_scratch[tid]))
                xf_scratch[tid] = other;
        }
        __syncthreads();
    }

    if (tid == 0)
        output[blockIdx.x] = __uint_as_float(xf_scratch[0]);
}

extern ""C"" __global__ __launch_bounds__(256) void sum_axis(const float* input, float* output, int outerSize, int reduceSize)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (unsigned int)outerSize) return;

    float sum = 0.0f;
    unsigned int baseOffset = idx * (unsigned int)reduceSize;
    for (int i = 0; i < reduceSize; ++i)
        sum += input[baseOffset + (unsigned int)i];
    output[idx] = sum;
}

// #1157: one 256-thread block per long row -- strided partial sums, then a fixed shared-memory tree (no wavefront
// shuffles: AMD wavefronts are 64 wide). Deterministic order.
extern ""C"" __global__ __launch_bounds__(256) void sum_axis_rows(const float* __restrict__ input, float* __restrict__ output,
    int outerSize, int reduceSize)
{
    __shared__ float scratch[256];
    unsigned int row = blockIdx.x;
    const float* rowPtr = input + (size_t)row * (unsigned int)reduceSize;
    float sum = 0.0f;
    for (unsigned int i = threadIdx.x; i < (unsigned int)reduceSize; i += blockDim.x)
        sum += rowPtr[i];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) scratch[threadIdx.x] += scratch[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) output[row] = scratch[0];
}

// #1157 (the CUDA #1150 split): block (chunk, row) sums chunk `chunk` of row `row` into partial[row * chunks + chunk];
// the host reduces the partials with SumAxis. Fixed partition and order.
extern ""C"" __global__ __launch_bounds__(256) void sum_axis_rows_split(const float* __restrict__ input,
    float* __restrict__ partial, int reduceSize, int chunks, int chunkLen)
{
    __shared__ float scratch[256];
    unsigned int chunk = blockIdx.x, row = blockIdx.y;
    size_t start = (size_t)chunk * (unsigned int)chunkLen;
    size_t end = start + (unsigned int)chunkLen;
    if (end > (size_t)(unsigned int)reduceSize) end = (size_t)(unsigned int)reduceSize;
    const float* rowPtr = input + (size_t)row * (unsigned int)reduceSize;
    float sum = 0.0f;
    for (size_t i = start + threadIdx.x; i < end; i += blockDim.x)
        sum += rowPtr[i];
    scratch[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1)
    {
        if (threadIdx.x < s) scratch[threadIdx.x] += scratch[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[(size_t)row * (unsigned int)chunks + chunk] = scratch[0];
}

__device__ __forceinline__ void bias_add_at(float* __restrict__ data, const float* __restrict__ bias, int rows, int cols, int gridStrideY)
{
    // 2D grid: gridStrideY = row, blockIdx.x * blockDim.x + threadIdx.x = column
    // Eliminates ~20-cycle integer division from idx % cols
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = gridStrideY;
    if (col >= cols || row >= rows) return;
    data[row * cols + col] += bias[col];
}
extern ""C"" __global__ __launch_bounds__(256) void bias_add(float* __restrict__ data, const float* __restrict__ bias, int rows, int cols)
{
    // gridDim.y is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideY = blockIdx.y; gridStrideY < rows; gridStrideY += gridDim.y)
        bias_add_at(data, bias, rows, cols, gridStrideY);
}

// Trigonometric
extern ""C"" __global__ __launch_bounds__(256) void sin_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = sinf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void cos_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = cosf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void tan_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = tanf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void asin_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = asinf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void acos_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = acosf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void atan_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = atanf(A[idx]);
}

// Hyperbolic
extern ""C"" __global__ __launch_bounds__(256) void sinh_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = sinhf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void cosh_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = coshf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void asinh_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = asinhf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void acosh_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = acoshf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void atanh_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = atanhf(A[idx]);
}

// Additional unary
extern ""C"" __global__ __launch_bounds__(256) void reciprocal_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = 1.0f / A[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void cbrt_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = cbrtf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void log10_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = log10f(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void negate_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = xf_negf(A[idx]); // the sign bit flipped: -x under fast math flushed a subnormal
}

extern ""C"" __global__ __launch_bounds__(256) void floor_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = floorf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void ceil_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = ceilf(A[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void round_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = rintf(A[idx]); // Match CPU TensorRound and embedding IDs at half-integers.
}

extern ""C"" __global__ __launch_bounds__(256) void trunc_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = truncf(A[idx]);
}

// Mish: x * tanh(softplus(x)) = x * tanh(ln(1 + exp(x)))
extern ""C"" __global__ __launch_bounds__(256) void mish_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    float sp = logf(1.0f + expf(x));
    B[idx] = x * tanhf(sp);
}

// Softplus: ln(1 + exp(x)) with numerical stability
extern ""C"" __global__ __launch_bounds__(256) void softplus_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    // max(x, 0) + log1p(exp(-|x|)): exp never sees a positive argument, so no input overflows to +inf.
    B[idx] = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

// Hardswish: x * min(max(x+3, 0), 6) / 6
extern ""C"" __global__ __launch_bounds__(256) void hardswish_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    B[idx] = x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) / 6.0f;
}

// SELU: scale * (x > 0 ? x : alpha * (exp(x) - 1))
extern ""C"" __global__ __launch_bounds__(256) void selu_vector(const float* A, float* B, float alpha, float scale, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    B[idx] = scale * (x > 0.0f ? x : alpha * expm1f(x));
}

// Hardsigmoid: min(max((x+3)/6, 0), 1)
extern ""C"" __global__ __launch_bounds__(256) void hardsigmoid_vector(const float* A, float* B, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = A[idx];
    B[idx] = fminf(fmaxf((x + 3.0f) / 6.0f, 0.0f), 1.0f);
}

// Hardtanh: clamp(x, minVal, maxVal)
extern ""C"" __global__ __launch_bounds__(256) void hardtanh_vector(const float* A, float* B, float minVal, float maxVal, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    B[idx] = xf_clampf(A[idx], minVal, maxVal);   // the CPU clamp, exact: NaN stays NaN, -0 keeps its sign
}

// ===========================================================================
// ACTIVATION BACKWARD KERNELS
// ===========================================================================

// ReLU backward: grad * (x > 0 ? 1 : 0)
extern ""C"" __global__ __launch_bounds__(256) void relu_backward(const float* gradOutput, const float* input, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = input[idx] > 0.0f ? gradOutput[idx] : 0.0f;
}

// Sigmoid backward: grad * sigmoid(x) * (1 - sigmoid(x))
extern ""C"" __global__ __launch_bounds__(256) void sigmoid_backward(const float* gradOutput, const float* input, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float sig = 1.0f / (1.0f + expf(-input[idx]));
    gradInput[idx] = gradOutput[idx] * sig * (1.0f - sig);
}

// Tanh backward: grad * (1 - tanh(x)^2)
extern ""C"" __global__ __launch_bounds__(256) void tanh_backward(const float* gradOutput, const float* input, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float t = tanhf(input[idx]);
    gradInput[idx] = gradOutput[idx] * (1.0f - t * t);
}

// GELU backward (approximation)
extern ""C"" __global__ __launch_bounds__(256) void gelu_backward(const float* gradOutput, const float* input, float* gradInput, int size)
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

// Mish backward: d/dx[x * tanh(softplus(x))]
extern ""C"" __global__ __launch_bounds__(256) void mish_backward(const float* gradOutput, const float* input, float* gradInput, int size)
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
        sp = logf(1.0f + expf(x));
    }
    // tanh of softplus
    float tanh_sp = tanhf(sp);
    // Sigmoid of x
    float sig = 1.0f / (1.0f + expf(-x));
    // sech^2(sp) = 1 - tanh^2(sp)
    float sech2_sp = 1.0f - tanh_sp * tanh_sp;
    // Mish derivative: tanh(sp) + x * sech^2(sp) * sig
    float dmish = tanh_sp + x * sech2_sp * sig;
    gradInput[idx] = gradOutput[idx] * dmish;
}

// Softplus backward: d/dx[log(1 + exp(x))] = sigmoid(x)
extern ""C"" __global__ __launch_bounds__(256) void softplus_backward(const float* gradOutput, const float* input, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    // sigmoid(x) from e = exp(-|x|) <= 1: 1/(1+e) for x >= 0, e/(1+e) below, so exp never overflows.
    float e = expf(-fabsf(x));
    float sig = (x >= 0.0f ? 1.0f : e) / (1.0f + e);
    gradInput[idx] = gradOutput[idx] * sig;
}

// Hardswish backward
// f(x) = 0 if x <= -3
// f(x) = x if x >= 3
// f(x) = x * (x + 3) / 6 otherwise
// f'(x) = 0 if x < -3
// f'(x) = 1 if x > 3
// f'(x) = (2x + 3) / 6 otherwise
extern ""C"" __global__ __launch_bounds__(256) void hardswish_backward(const float* gradOutput, const float* input, float* gradInput, int size)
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
        grad = (2.0f * x + 3.0f) / 6.0f;
    }
    gradInput[idx] = gradOutput[idx] * grad;
}

// SELU backward
extern ""C"" __global__ __launch_bounds__(256) void selu_backward(const float* gradOutput, const float* input, float* gradInput, float alpha, float scale, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    // #775: use >= to match CpuEngine (deriv = x >= 0 ? scale : scale*alpha*exp(x)), as OpenCL and WebGpu
    // already do. Differs only at x==0 and x==-0, where it is a factor-of-alpha error.
    float grad = x >= 0.0f ? scale : scale * alpha * expf(x);
    gradInput[idx] = gradOutput[idx] * grad;
}

// Hardsigmoid backward
extern ""C"" __global__ __launch_bounds__(256) void hardsigmoid_backward(const float* gradOutput, const float* input, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float grad = (x > -3.0f && x < 3.0f) ? 1.0f / 6.0f : 0.0f;
    gradInput[idx] = gradOutput[idx] * grad;
}

// Hardtanh backward
extern ""C"" __global__ __launch_bounds__(256) void hardtanh_backward(const float* gradOutput, const float* input, float* gradInput, float minVal, float maxVal, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float grad = (x > minVal && x < maxVal) ? 1.0f : 0.0f;
    gradInput[idx] = gradOutput[idx] * grad;
}

// ReLU6: min(max(0, x), 6)
extern ""C"" __global__ __launch_bounds__(256) void relu6(const float* input, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // The CPU clamp(x, 0, 6), exact: -0 stays -0 and NaN stays NaN (fmaxf returned 0 for both).
    output[idx] = xf_clampf(input[idx], 0.0f, 6.0f);
}

extern ""C"" __global__ __launch_bounds__(256) void relu6_backward(const float* gradOutput, const float* input, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    gradInput[idx] = (x > 0.0f && x < 6.0f) ? gradOutput[idx] : 0.0f;
}

// PReLU: max(0,x) + alpha * min(0,x)
extern ""C"" __global__ __launch_bounds__(256) void prelu(const float* input, const float* alpha, float* output, int size, int alphaSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float a = alpha[idx % alphaSize];
    output[idx] = x >= 0.0f ? x : a * x;
}

extern ""C"" __global__ __launch_bounds__(256) void prelu_backward_input(const float* gradOutput, const float* input, const float* alpha, float* gradInput, int size, int alphaSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    float a = alpha[idx % alphaSize];
    gradInput[idx] = x >= 0.0f ? gradOutput[idx] : a * gradOutput[idx];
}

// NON-DETERMINISTIC (issue #382); see prelu_backward_alpha_deterministic.
extern ""C"" __global__ __launch_bounds__(256) void prelu_backward_alpha(const float* gradOutput, const float* input, float* gradAlpha, int size, int alphaSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    if (x < 0.0f) {
        int alphaIdx = idx % alphaSize;
        atomicAdd(&gradAlpha[alphaIdx], x * gradOutput[idx]);
    }
}

extern ""C"" __global__ __launch_bounds__(256) void prelu_backward_alpha_deterministic(const float* gradOutput, const float* input, float* gradAlpha, int size, int alphaSize)
{
    int alphaIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (alphaIdx >= alphaSize) return;
    float sum = 0.0f;
    for (int idx = alphaIdx; idx < size; idx += alphaSize) {
        float x = input[idx];
        if (x < 0.0f) sum += x * gradOutput[idx];
    }
    gradAlpha[alphaIdx] += sum;
}

// RReLU
extern ""C"" __global__ __launch_bounds__(256) void rrelu(const float* input, const float* noise, float* output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    output[idx] = x >= 0.0f ? x : noise[idx] * x;
}

extern ""C"" __global__ __launch_bounds__(256) void rrelu_backward(const float* gradOutput, const float* input, const float* noise, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    gradInput[idx] = gradOutput[idx] * (x >= 0.0f ? 1.0f : noise[idx]);
}

// Threshold
extern ""C"" __global__ __launch_bounds__(256) void threshold_forward(const float* input, float* output, float thresh, float val, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = input[idx] > thresh ? input[idx] : val;
}

// Soft shrink: x - clamp(x, -lambda, lambda)
extern ""C"" __global__ __launch_bounds__(256) void soft_shrink_forward(const float* input, float* output, float lam, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx]; float c = -lam > x ? -lam : x; output[idx] = x - (lam < c ? lam : c);
}

extern ""C"" __global__ __launch_bounds__(256) void threshold_backward(const float* gradOutput, const float* input, float* gradInput, float thresh, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = input[idx] > thresh ? gradOutput[idx] : 0.0f;
}

// Reciprocal backward. The engine passes the forward OUTPUT y = 1/x, so d/dx(1/x) = -1/x^2 = -y^2: multiply by
// y*y, never divide (matches CpuEngine.ReciprocalBackward and the CUDA/OpenCL kernels).
extern ""C"" __global__ __launch_bounds__(256) void reciprocal_backward(const float* gradOutput, const float* input, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float y = input[idx];
    // g * y first: y * y overflows float for |y| > 1.8e19 even when the derivative g * y^2 does not.
    gradInput[idx] = -(gradOutput[idx] * y) * y;
}

// Variance backward: dx = gradOutput * 2*(x - mean)/n
extern ""C"" __global__ __launch_bounds__(256) void var_backward(const float* gradOutput, const float* input, const float* mean, float* gradInput, int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;
    int outer = idx / reduceSize;
    gradInput[idx] = gradOutput[outer] * 2.0f * (input[idx] - mean[outer]) / (float)reduceSize;
}

// Std backward: dx = gradOutput * (x - mean) / (n * std)
extern ""C"" __global__ __launch_bounds__(256) void std_backward(const float* gradOutput, const float* input, const float* mean, const float* stddev, float* gradInput, int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;
    int outer = idx / reduceSize;
    float s = stddev[outer];
    gradInput[idx] = gradOutput[outer] * (input[idx] - mean[outer]) / ((float)reduceSize * fmaxf(s, 1e-8f));
}

// MaskedFill backward: zero where mask is nonzero
extern ""C"" __global__ __launch_bounds__(256) void masked_fill_backward(const float* gradOutput, const float* mask, float* gradInput, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    gradInput[idx] = (mask[idx] != 0.0f) ? 0.0f : gradOutput[idx];
}

// Where backward: route gradient based on condition
extern ""C"" __global__ __launch_bounds__(256) void where_backward(const float* gradOutput, const float* condition, float* gradX, float* gradY, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float cond = condition[idx];
    gradX[idx] = (cond != 0.0f) ? gradOutput[idx] : 0.0f;
    gradY[idx] = (cond != 0.0f) ? 0.0f : gradOutput[idx];
}

// Norm backward: dx = gradOutput * x / norm
extern ""C"" __global__ __launch_bounds__(256) void norm_backward(const float* gradOutput, const float* input, const float* norm, float* gradInput, int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;
    int outer = idx / reduceSize;
    float n = fmaxf(norm[outer], 1e-8f);
    gradInput[idx] = gradOutput[outer] * input[idx] / n;
}

// LogSumExp backward: dx = gradOutput * softmax(x)
extern ""C"" __global__ __launch_bounds__(256) void logsumexp_backward(const float* gradOutput, const float* input, const float* lse, float* gradInput, int outerSize, int reduceSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * reduceSize;
    if (idx >= total) return;
    int outer = idx / reduceSize;
    float softmax_val = expf(input[idx] - lse[outer]);
    gradInput[idx] = gradOutput[outer] * softmax_val;
}

extern ""C"" __global__ __launch_bounds__(256) void avg_pool1d(const float* input, float* output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels * outLength;
    if (idx >= total) return;
    int o = idx % outLength; int c = (idx / outLength) % channels; int b = idx / (outLength * channels);
    int inOffset = (b * channels + c) * inLength;
    float sum = 0.0f; int count = 0;
    for (int k = 0; k < kernelSize; k++) { int pos = o * stride + k; if (pos < inLength) { sum += input[inOffset + pos]; count++; } }
    output[idx] = count > 0 ? sum / (float)count : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void max_pool1d(const float* input, float* output, int batch, int channels, int inLength, int outLength, int kernelSize, int stride)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels * outLength;
    if (idx >= total) return;
    int o = idx % outLength; int c = (idx / outLength) % channels; int b = idx / (outLength * channels);
    int inOffset = (b * channels + c) * inLength;
    // The CPU max-pool rule on bit patterns: the window's first cell, then only a strictly greater one. The
    // -FLT_MAX seed answered -FLT_MAX for a -inf window, and fmaxf dropped NaN.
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

// Bilinear upsample — matches PyTorch's align_corners=False (the
// CpuEngine.TensorUpsampleBilinearInto convention). See
// CudaActivationKernels for the full rationale; the align_corners=True
// formula `oh * (inH-1)/(outH-1)` previously used here diverged from
// the CPU reference by ~half a pixel near edges.
extern ""C"" __global__ __launch_bounds__(256) void bilinear_upsample2d(const float* input, float* output, int batch, int channels, int inH, int inW, int outH, int outW)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch * channels * outH * outW;
    if (idx >= total) return;
    int ow = idx % outW; int oh = (idx / outW) % outH; int c = (idx / (outW * outH)) % channels; int b = idx / (outW * outH * channels);
    float srcH = ((float)oh + 0.5f) * (float)inH / (float)outH - 0.5f;
    float srcW = ((float)ow + 0.5f) * (float)inW / (float)outW - 0.5f;
    int h0 = max(0, (int)floorf(srcH));
    int w0 = max(0, (int)floorf(srcW));
    int h1 = min(h0 + 1, inH - 1);
    int w1 = min(w0 + 1, inW - 1);
    float hd = srcH - (float)h0; float wd = srcW - (float)w0;
    if (hd < 0.0f) hd = 0.0f;
    if (wd < 0.0f) wd = 0.0f;
    int base_idx = (b * channels + c) * inH * inW;
    output[idx] = (1.0f-hd)*(1.0f-wd)*input[base_idx+h0*inW+w0] + (1.0f-hd)*wd*input[base_idx+h0*inW+w1] + hd*(1.0f-wd)*input[base_idx+h1*inW+w0] + hd*wd*input[base_idx+h1*inW+w1];
}

// NON-DETERMINISTIC (issue #382); see scatter_mean_activation_deterministic.
extern ""C"" __global__ __launch_bounds__(256) void scatter_mean(const float* source, const int* indices, float* output, int* counts, int sourceSize, int featureSize, int outputSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= sourceSize) return;
    int row = idx / featureSize; int col = idx % featureSize;
    int targetRow = indices[row];
    // An index outside [0, outputSize) contributes nowhere, as the deterministic variant skips it.
    if (targetRow < 0 || targetRow >= outputSize) return;
    atomicAdd(&output[targetRow * featureSize + col], source[idx]);
    if (col == 0) atomicAdd(&counts[targetRow], 1);
}

extern ""C"" __global__ __launch_bounds__(256) void scatter_mean_activation_deterministic(
    const float* source, const int* indices, float* output, int* counts,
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

extern ""C"" __global__ __launch_bounds__(256) void scatter_mean_divide(float* output, const int* counts, int outputSize, int featureSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outputSize) return;
    int row = idx / featureSize; int cnt = counts[row];
    if (cnt > 0) output[idx] /= (float)cnt;
}

// Conv2D bias add in NCHW format: output[b,c,h,w] += bias[c]
// Memory layout: output is [batch, channels, height, width] in row-major order
// gridDim.y is capped at 65535, so the launch clamps it and each block strides over the remaining rows.
extern ""C"" __global__ __launch_bounds__(256) void conv2d_bias_add(float* __restrict__ output, const float* __restrict__ bias, int batch, int channels, int spatialSize)
{
    int spatialIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (spatialIdx >= spatialSize) return;
    int rows = batch * channels;
    for (int bc = blockIdx.y; bc < rows; bc += gridDim.y)
        output[(long long)bc * spatialSize + spatialIdx] += bias[bc % channels];
}

// ===========================================================================
// VECTORIZED (float4) UNARY KERNELS - 128-bit loads/stores
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void relu_vec4(const float* input, float* output, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(input)[idx];
    float4 r;
    r.x = (__float_as_int(v.x) & 0x7fffffff) > 0x7f800000 ? v.x : (v.x > 0.0f ? v.x : 0.0f);
    r.y = (__float_as_int(v.y) & 0x7fffffff) > 0x7f800000 ? v.y : (v.y > 0.0f ? v.y : 0.0f);
    r.z = (__float_as_int(v.z) & 0x7fffffff) > 0x7f800000 ? v.z : (v.z > 0.0f ? v.z : 0.0f);
    r.w = (__float_as_int(v.w) & 0x7fffffff) > 0x7f800000 ? v.w : (v.w > 0.0f ? v.w : 0.0f);
    reinterpret_cast<float4*>(output)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void sigmoid_vec4(const float* input, float* output, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(input)[idx];
    float4 r;
    r.x = 1.0f / (1.0f + expf(-v.x)); r.y = 1.0f / (1.0f + expf(-v.y));
    r.z = 1.0f / (1.0f + expf(-v.z)); r.w = 1.0f / (1.0f + expf(-v.w));
    reinterpret_cast<float4*>(output)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void tanh_activation_vec4(const float* input, float* output, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(input)[idx];
    float4 r;
    r.x = tanhf(v.x); r.y = tanhf(v.y); r.z = tanhf(v.z); r.w = tanhf(v.w);
    reinterpret_cast<float4*>(output)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void gelu_vec4(const float* input, float* output, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    const float sqrt2OverPi = 0.7978845608f;
    const float coeff = 0.044715f;
    float4 v = reinterpret_cast<const float4*>(input)[idx];
    float4 r;
    { float x = v.x; float x3 = x*x*x; r.x = 0.5f * x * (1.0f + tanhf(sqrt2OverPi * (x + coeff * x3))); }
    { float x = v.y; float x3 = x*x*x; r.y = 0.5f * x * (1.0f + tanhf(sqrt2OverPi * (x + coeff * x3))); }
    { float x = v.z; float x3 = x*x*x; r.z = 0.5f * x * (1.0f + tanhf(sqrt2OverPi * (x + coeff * x3))); }
    { float x = v.w; float x3 = x*x*x; r.w = 0.5f * x * (1.0f + tanhf(sqrt2OverPi * (x + coeff * x3))); }
    reinterpret_cast<float4*>(output)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void swish_vec4(const float* input, float* output, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(input)[idx];
    float4 r;
    r.x = v.x / (1.0f + expf(-v.x)); r.y = v.y / (1.0f + expf(-v.y));
    r.z = v.z / (1.0f + expf(-v.z)); r.w = v.w / (1.0f + expf(-v.w));
    reinterpret_cast<float4*>(output)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void abs_vector_vec4(const float* A, float* B, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(A)[idx];
    float4 r;
    r.x = xf_absf(v.x); r.y = xf_absf(v.y); r.z = xf_absf(v.z); r.w = xf_absf(v.w);
    reinterpret_cast<float4*>(B)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void exp_vector_vec4(const float* A, float* B, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(A)[idx];
    float4 r;
    r.x = expf(v.x); r.y = expf(v.y); r.z = expf(v.z); r.w = expf(v.w);
    reinterpret_cast<float4*>(B)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void log_vector_vec4(const float* A, float* B, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(A)[idx];
    float4 r;
    r.x = logf(v.x); r.y = logf(v.y); r.z = logf(v.z); r.w = logf(v.w);
    reinterpret_cast<float4*>(B)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void sqrt_vector_vec4(const float* A, float* B, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(A)[idx];
    float4 r;
    r.x = sqrtf(v.x); r.y = sqrtf(v.y); r.z = sqrtf(v.z); r.w = sqrtf(v.w);
    reinterpret_cast<float4*>(B)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void negate_vector_vec4(const float* A, float* B, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 v = reinterpret_cast<const float4*>(A)[idx];
    float4 r;
    r.x = xf_negf(v.x); r.y = xf_negf(v.y); r.z = xf_negf(v.z); r.w = xf_negf(v.w);
    reinterpret_cast<float4*>(B)[idx] = r;
}

extern ""C"" __global__ __launch_bounds__(256) void scale_vector_vec4(const float* A, float* B, float scalar, int size4)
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

extern ""C"" __global__ __launch_bounds__(256) void add_vectors_vec4(const float* A, const float* B, float* C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    c.x = a.x + b.x; c.y = a.y + b.y; c.z = a.z + b.z; c.w = a.w + b.w;
    reinterpret_cast<float4*>(C)[idx] = c;
}

extern ""C"" __global__ __launch_bounds__(256) void subtract_vectors_vec4(const float* A, const float* B, float* C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    c.x = a.x - b.x; c.y = a.y - b.y; c.z = a.z - b.z; c.w = a.w - b.w;
    reinterpret_cast<float4*>(C)[idx] = c;
}

extern ""C"" __global__ __launch_bounds__(256) void multiply_vectors_vec4(const float* A, const float* B, float* C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    c.x = a.x * b.x; c.y = a.y * b.y; c.z = a.z * b.z; c.w = a.w * b.w;
    reinterpret_cast<float4*>(C)[idx] = c;
}

extern ""C"" __global__ __launch_bounds__(256) void divide_vectors_vec4(const float* A, const float* B, float* C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    c.x = (b.x != 0.0f) ? (a.x / b.x) : 0.0f; c.y = (b.y != 0.0f) ? (a.y / b.y) : 0.0f;
    c.z = (b.z != 0.0f) ? (a.z / b.z) : 0.0f; c.w = (b.w != 0.0f) ? (a.w / b.w) : 0.0f;
    reinterpret_cast<float4*>(C)[idx] = c;
}

extern ""C"" __global__ __launch_bounds__(256) void min_vectors_vec4(const float* A, const float* B, float* C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    // a < b ? a : b exactly, as min_vectors (fminf dropped the NaN the CPU returns).
    c.x = xf_minf(a.x, b.x); c.y = xf_minf(a.y, b.y); c.z = xf_minf(a.z, b.z); c.w = xf_minf(a.w, b.w);
    reinterpret_cast<float4*>(C)[idx] = c;
}

extern ""C"" __global__ __launch_bounds__(256) void max_vectors_vec4(const float* A, const float* B, float* C, int size4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size4) return;
    float4 a = reinterpret_cast<const float4*>(A)[idx];
    float4 b = reinterpret_cast<const float4*>(B)[idx];
    float4 c;
    // a > b ? a : b exactly, as max_vectors.
    c.x = xf_maxf(a.x, b.x); c.y = xf_maxf(a.y, b.y); c.z = xf_maxf(a.z, b.z); c.w = xf_maxf(a.w, b.w);
    reinterpret_cast<float4*>(C)[idx] = c;
}
"u8);
    }

    public static string[] GetKernelNames()
    {
        return new[]
        {
            "relu", "sigmoid", "tanh_activation", "gelu", "swish", "softmax",
            "leaky_relu", "leaky_relu_backward", "elu", "elu_backward", "swish_backward",
            "add_vectors", "subtract_vectors", "multiply_vectors", "divide_vectors",
            "fma_vectors", "add_relu", "add_sigmoid", "add_gelu", "add_relu_vec4", "add_sigmoid_vec4", "add_gelu_vec4",
            "min_vectors", "max_vectors", "scale_vector", "scale_by_device_scalar", "power_scalar",
            "squared_deviation_from_mean", "clip_by_norm_from_squared_sum", "scatter_add_accumulate_deterministic",
            "abs_vector", "exp_vector", "log_vector", "log2_vector", "exp2_vector",
            "exp10_vector", "expm1_vector", "log1p_vector", "sqrt_vector", "sign_vector",
            "sin_vector", "cos_vector", "tan_vector", "asin_vector", "acos_vector", "atan_vector",
            "sinh_vector", "cosh_vector", "asinh_vector", "acosh_vector", "atanh_vector",
            "reciprocal_vector", "cbrt_vector", "log10_vector", "negate_vector",
            "floor_vector", "ceil_vector", "round_vector", "trunc_vector",
            "mish_vector", "softplus_vector", "hardswish_vector", "selu_vector",
            "hardsigmoid_vector", "hardtanh_vector",
            // Activation backward kernels
            "relu_backward", "sigmoid_backward", "tanh_backward", "gelu_backward",
            "mish_backward", "softplus_backward", "hardswish_backward",
            "selu_backward", "hardsigmoid_backward", "hardtanh_backward",
            "relu6", "relu6_backward",
            "prelu", "prelu_backward_input", "prelu_backward_alpha", "prelu_backward_alpha_deterministic",
            "rrelu", "rrelu_backward",
            "threshold_forward", "threshold_backward", "soft_shrink_forward",
            "reciprocal_backward",
            "var_backward", "std_backward", "masked_fill_backward",
            "where_backward", "norm_backward", "logsumexp_backward",
            "avg_pool1d", "max_pool1d", "bilinear_upsample2d",
            "scatter_mean", "scatter_mean_activation_deterministic", "scatter_mean_divide",
            "reduce_sum", "reduce_sum_f64", "reduce_dot_f64", "reduce_max_f64", "reduce_min_f64", "add_f64", "subtract_f64", "multiply_f64", "divide_f64",
            "negate_f64", "abs_f64", "sqrt_f64", "exp_f64", "log_f64", "tanh_f64", "sigmoid_f64", "relu_f64", "add_scalar_f64", "subtract_scalar_f64", "multiply_scalar_f64", "divide_scalar_f64", "reduce_max", "reduce_min", "sum_axis", "sum_axis_rows", "sum_axis_rows_split", "bias_add",
            "conv2d_bias_add",
            // Vectorized (float4) unary
            "relu_vec4", "sigmoid_vec4", "tanh_activation_vec4", "gelu_vec4", "swish_vec4",
            "abs_vector_vec4", "exp_vector_vec4", "log_vector_vec4", "sqrt_vector_vec4",
            "negate_vector_vec4", "scale_vector_vec4",
            // Vectorized (float4) binary
            "add_vectors_vec4", "subtract_vectors_vec4", "multiply_vectors_vec4",
            "divide_vectors_vec4", "min_vectors_vec4", "max_vectors_vec4"
        };
    }
}
