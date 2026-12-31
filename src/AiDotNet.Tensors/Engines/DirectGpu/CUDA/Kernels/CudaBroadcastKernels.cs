namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

/// <summary>
/// Fused CUDA kernels for broadcast operations, scalar arithmetic, and
/// element-wise ops that don't fit the simple unary/binary pattern.
/// Uses grid-stride loops for maximum occupancy.
/// </summary>
public static class CudaBroadcastKernels
{
    public static string GetSource()
    {
        return ExactFloatKernels.Cuda + @"
// ============================================================================
// Broadcast binary ops: a[outer, inner] op b[1, inner] → output[outer, inner]
// Last-axis broadcast (most common: bias add, channel scale, etc.)
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void broadcast_add_last(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int outerSize, int innerSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize;
    if (idx >= total) return;
    output[idx] = a[idx] + b[idx % innerSize];
}

extern ""C"" __global__ __launch_bounds__(256) void broadcast_sub_last(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int outerSize, int innerSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize;
    if (idx >= total) return;
    output[idx] = a[idx] - b[idx % innerSize];
}

// a and output carry no __restrict__: output may be a (in place).
extern ""C"" __global__ __launch_bounds__(256) void broadcast_mul_last(
    const float* a, const float* __restrict__ b,
    float* output, int outerSize, int innerSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize;
    if (idx >= total) return;
    output[idx] = a[idx] * b[idx % innerSize];
}

extern ""C"" __global__ __launch_bounds__(256) void broadcast_div_last(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int outerSize, int innerSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize;
    if (idx >= total) return;
    output[idx] = a[idx] / (b[idx % innerSize] + 1e-12f);
}

// First-axis broadcast: a[outer] op b[outer, inner]
extern ""C"" __global__ __launch_bounds__(256) void broadcast_add_first(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int outerSize, int innerSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize;
    if (idx >= total) return;
    int outer = idx / innerSize;
    output[idx] = a[outer] + b[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void broadcast_mul_first(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int outerSize, int innerSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize;
    if (idx >= total) return;
    int outer = idx / innerSize;
    output[idx] = a[outer] * b[idx];
}

// Full-tensor first-axis broadcast: a[outer, inner] * b[outer]
extern ""C"" __global__ __launch_bounds__(256) void broadcast_multiply_first_axis(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int outerSize, int innerSize)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize;
    if (idx >= total) return;
    output[idx] = a[idx] * b[idx / innerSize];
}

// ============================================================================
// Vectorized float4 broadcast ops (innerSize % 4 == 0, 16-byte aligned)
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void broadcast_add_last_vec4(
    const float4* __restrict__ a, const float4* __restrict__ b,
    float4* __restrict__ output, int outerSize, int innerSize4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize4;
    if (idx >= total) return;
    float4 va = a[idx];
    float4 vb = b[idx % innerSize4];
    output[idx] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
}

extern ""C"" __global__ __launch_bounds__(256) void broadcast_sub_last_vec4(
    const float4* __restrict__ a, const float4* __restrict__ b,
    float4* __restrict__ output, int outerSize, int innerSize4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize4;
    if (idx >= total) return;
    float4 va = a[idx];
    float4 vb = b[idx % innerSize4];
    output[idx] = make_float4(va.x - vb.x, va.y - vb.y, va.z - vb.z, va.w - vb.w);
}

extern ""C"" __global__ __launch_bounds__(256) void broadcast_mul_last_vec4(
    const float4* a, const float4* __restrict__ b,
    float4* output, int outerSize, int innerSize4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize4;
    if (idx >= total) return;
    float4 va = a[idx];
    float4 vb = b[idx % innerSize4];
    output[idx] = make_float4(va.x * vb.x, va.y * vb.y, va.z * vb.z, va.w * vb.w);
}

extern ""C"" __global__ __launch_bounds__(256) void broadcast_div_last_vec4(
    const float4* __restrict__ a, const float4* __restrict__ b,
    float4* __restrict__ output, int outerSize, int innerSize4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize4;
    if (idx >= total) return;
    float4 va = a[idx];
    float4 vb = b[idx % innerSize4];
    output[idx] = make_float4(
        va.x / (vb.x + 1e-12f),
        va.y / (vb.y + 1e-12f),
        va.z / (vb.z + 1e-12f),
        va.w / (vb.w + 1e-12f));
}

extern ""C"" __global__ __launch_bounds__(256) void broadcast_add_first_vec4(
    const float* __restrict__ a, const float4* __restrict__ b,
    float4* __restrict__ output, int outerSize, int innerSize4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize4;
    if (idx >= total) return;
    float va = a[idx / innerSize4];
    float4 vb = b[idx];
    output[idx] = make_float4(va + vb.x, va + vb.y, va + vb.z, va + vb.w);
}

extern ""C"" __global__ __launch_bounds__(256) void broadcast_mul_first_vec4(
    const float* __restrict__ a, const float4* __restrict__ b,
    float4* __restrict__ output, int outerSize, int innerSize4)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = outerSize * innerSize4;
    if (idx >= total) return;
    float va = a[idx / innerSize4];
    float4 vb = b[idx];
    output[idx] = make_float4(va * vb.x, va * vb.y, va * vb.z, va * vb.w);
}

// ============================================================================
// Scalar operations
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void add_scalar(
    const float* __restrict__ input, float* __restrict__ output,
    float scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = input[idx] + scalar;
}

extern ""C"" __global__ __launch_bounds__(256) void sub_scalar(
    const float* __restrict__ input, float* __restrict__ output,
    float scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = input[idx] - scalar;
}

extern ""C"" __global__ __launch_bounds__(256) void div_scalar(
    const float* __restrict__ input, float* __restrict__ output,
    float scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = input[idx] / scalar;
}

extern ""C"" __global__ __launch_bounds__(256) void pow_scalar(
    const float* __restrict__ input, float* __restrict__ output,
    float exponent, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    float x = input[idx];
    // Under --use_fast_math powf is exp2(y * log2|x|): a negative base came back as |x|^y (no sign for an odd exponent,
    // no NaN for a fractional one). C's pow: |x|^y with the sign restored for an odd integral exponent, NaN otherwise.
    if (x < 0.0f) {
        if (exponent == truncf(exponent)) {
            float magnitude = powf(-x, exponent);
            float half_exponent = fabsf(exponent) * 0.5f;
            output[idx] = (half_exponent != floorf(half_exponent)) ? -magnitude : magnitude;
        } else {
            output[idx] = __int_as_float(0x7fc00000);
        }
    } else {
        output[idx] = powf(x, exponent);
    }
}

// ============================================================================
// Multi-tensor element-wise (add_many, multiply_many)
// Fused: output[i] = sum of all inputs[k][i]
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void add_many_2(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = a[idx] + b[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void add_many_3(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ c, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = a[idx] + b[idx] + c[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void add_many_4(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ c, const float* __restrict__ d,
    float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = a[idx] + b[idx] + c[idx] + d[idx];
}

extern ""C"" __global__ __launch_bounds__(256) void multiply_many_3(
    const float* __restrict__ a, const float* __restrict__ b,
    const float* __restrict__ c, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = a[idx] * b[idx] * c[idx];
}

// ============================================================================
// Frac, Clip, Reciprocal-sqrt, SinCos
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void frac_kernel(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = input[idx] - floorf(input[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void clip_kernel(
    const float* __restrict__ input, float* __restrict__ output,
    float minVal, float maxVal, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // The clamp contract (ExactFloatKernels): x < lo ? lo : x, then above hi -> hi, on the bit patterns.
    output[idx] = xf_clampf(input[idx], minVal, maxVal);
}

extern ""C"" __global__ __launch_bounds__(256) void rsqrt_kernel(
    const float* __restrict__ input, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    output[idx] = rsqrtf(input[idx] + 1e-12f);
}

extern ""C"" __global__ __launch_bounds__(256) void sincos_kernel(
    const float* __restrict__ input,
    float* __restrict__ sin_output, float* __restrict__ cos_output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    sincosf(input[idx], &sin_output[idx], &cos_output[idx]);
}

// ============================================================================
// Comparison ops
// ============================================================================

extern ""C"" __global__ __launch_bounds__(256) void equals_kernel(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    unsigned int ab = __float_as_uint(a[idx]);
    unsigned int bb = __float_as_uint(b[idx]);
    unsigned int aa = ab & 0x7FFFFFFFu;
    unsigned int ba = bb & 0x7FFFFFFFu;
    bool equal = aa <= 0x7F800000u && ba <= 0x7F800000u
        && (ab == bb || ((aa | ba) == 0u));
    output[idx] = equal ? 1.0f : 0.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void where_select(
    const float* __restrict__ condition, const float* __restrict__ a,
    const float* __restrict__ b, float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    // The CPU where: the condition is true when it is not +0 or -0 (NaN is true), tested on the bits so a subnormal condition
    // is not flushed to false, and the chosen operand passes through bit for bit.
    output[idx] = xf_selectf(condition[idx], a[idx], b[idx]);
}

extern ""C"" __global__ __launch_bounds__(256) void where_select_vec4(
    const float* __restrict__ condition, const float* __restrict__ a,
    const float* __restrict__ b, float* __restrict__ output, int size)
{
    int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    int vec4Count = size >> 2;
    if (idx4 < vec4Count) {
        float4 cv = __ldg(reinterpret_cast<const float4*>(condition) + idx4);
        float4 av = __ldg(reinterpret_cast<const float4*>(a) + idx4);
        float4 bv = __ldg(reinterpret_cast<const float4*>(b) + idx4);
        float4 res;
        res.x = xf_selectf(cv.x, av.x, bv.x);
        res.y = xf_selectf(cv.y, av.y, bv.y);
        res.z = xf_selectf(cv.z, av.z, bv.z);
        res.w = xf_selectf(cv.w, av.w, bv.w);
        reinterpret_cast<float4*>(output)[idx4] = res;
    } else {
        int t = (vec4Count << 2) + (idx4 - vec4Count);
        if (t < size) {
            output[t] = xf_selectf(condition[t], a[t], b[t]);
        }
    }
}

extern ""C"" __global__ __launch_bounds__(256) void not_equals_kernel(
    const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ output, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    unsigned int ab = __float_as_uint(a[idx]);
    unsigned int bb = __float_as_uint(b[idx]);
    unsigned int aa = ab & 0x7FFFFFFFu;
    unsigned int ba = bb & 0x7FFFFFFFu;
    bool equal = aa <= 0x7F800000u && ba <= 0x7F800000u
        && (ab == bb || ((aa | ba) == 0u));
    output[idx] = equal ? 0.0f : 1.0f;
}

extern ""C"" __global__ __launch_bounds__(256) void not_equal_scalar(
    const float* __restrict__ input, float* __restrict__ output,
    float scalar, int size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;
    unsigned int ab = __float_as_uint(input[idx]);
    unsigned int bb = __float_as_uint(scalar);
    unsigned int aa = ab & 0x7FFFFFFFu;
    unsigned int ba = bb & 0x7FFFFFFFu;
    bool equal = aa <= 0x7F800000u && ba <= 0x7F800000u
        && (ab == bb || ((aa | ba) == 0u));
    output[idx] = equal ? 0.0f : 1.0f;
}
";
    }

    public static string[] GetKernelNames()
    {
        return
        [
            "broadcast_add_last",
            "broadcast_sub_last",
            "broadcast_mul_last",
            "broadcast_div_last",
            "broadcast_add_first",
            "broadcast_mul_first",
            "broadcast_multiply_first_axis",
            "broadcast_add_last_vec4",
            "broadcast_sub_last_vec4",
            "broadcast_mul_last_vec4",
            "broadcast_div_last_vec4",
            "broadcast_add_first_vec4",
            "broadcast_mul_first_vec4",
            "add_scalar",
            "sub_scalar",
            "div_scalar",
            "pow_scalar",
            "add_many_2",
            "add_many_3",
            "add_many_4",
            "multiply_many_3",
            "frac_kernel",
            "clip_kernel",
            "rsqrt_kernel",
            "sincos_kernel",
            "equals_kernel",
            "not_equals_kernel",
            "where_select",
            "where_select_vec4",
            "not_equal_scalar"
        ];
    }
}
