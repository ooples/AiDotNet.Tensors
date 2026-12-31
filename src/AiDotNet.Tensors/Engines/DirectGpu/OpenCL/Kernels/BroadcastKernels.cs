namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

/// <summary>
/// OpenCL broadcast, scalar, and element-wise utility kernels.
/// </summary>
public static class BroadcastKernels
{
    public static string GetSource()
    {
        return ExactFloatKernels.OpenCl + @"
__kernel void broadcast_add_last(__global const float* a, __global const float* b, __global float* output, int outerSize, int innerSize) {
    int idx = get_global_id(0); if (idx >= outerSize * innerSize) return;
    output[idx] = a[idx] + b[idx % innerSize];
}
__kernel void broadcast_sub_last(__global const float* a, __global const float* b, __global float* output, int outerSize, int innerSize) {
    int idx = get_global_id(0); if (idx >= outerSize * innerSize) return;
    output[idx] = a[idx] - b[idx % innerSize];
}
__kernel void broadcast_mul_last(__global const float* a, __global const float* b, __global float* output, int outerSize, int innerSize) {
    int idx = get_global_id(0); if (idx >= outerSize * innerSize) return;
    output[idx] = a[idx] * b[idx % innerSize];
}
#define BROADCAST_DIV_EPS 1e-12f
__kernel void broadcast_div_last(__global const float* a, __global const float* b, __global float* output, int outerSize, int innerSize) {
    int idx = get_global_id(0); if (idx >= outerSize * innerSize) return;
    output[idx] = a[idx] / (b[idx % innerSize] + BROADCAST_DIV_EPS);
}
__kernel void broadcast_add_first(__global const float* a, __global const float* b, __global float* output, int outerSize, int innerSize) {
    int idx = get_global_id(0); if (idx >= outerSize * innerSize) return;
    output[idx] = a[idx / innerSize] + b[idx];
}
__kernel void broadcast_mul_first(__global const float* a, __global const float* b, __global float* output, int outerSize, int innerSize) {
    int idx = get_global_id(0); if (idx >= outerSize * innerSize) return;
    output[idx] = a[idx / innerSize] * b[idx];
}
__kernel void broadcast_multiply_first_axis(__global const float* a, __global const float* b, __global float* output, int outerSize, int innerSize) {
    int idx = get_global_id(0); if (idx >= outerSize * innerSize) return;
    output[idx] = a[idx] * b[idx / innerSize];
}
__kernel void broadcast_add_last_vec4(__global const float* a, __global const float* b, __global float* output, int outerSize, int innerSize4) {
    int idx = get_global_id(0); if (idx >= outerSize * innerSize4) return;
    vstore4(vload4(idx, a) + vload4(idx % innerSize4, b), idx, output);
}
__kernel void broadcast_sub_last_vec4(__global const float* a, __global const float* b, __global float* output, int outerSize, int innerSize4) {
    int idx = get_global_id(0); if (idx >= outerSize * innerSize4) return;
    vstore4(vload4(idx, a) - vload4(idx % innerSize4, b), idx, output);
}
__kernel void broadcast_mul_last_vec4(__global const float* a, __global const float* b, __global float* output, int outerSize, int innerSize4) {
    int idx = get_global_id(0); if (idx >= outerSize * innerSize4) return;
    vstore4(vload4(idx, a) * vload4(idx % innerSize4, b), idx, output);
}
__kernel void broadcast_div_last_vec4(__global const float* a, __global const float* b, __global float* output, int outerSize, int innerSize4) {
    int idx = get_global_id(0); if (idx >= outerSize * innerSize4) return;
    vstore4(vload4(idx, a) / (vload4(idx % innerSize4, b) + (float4)(BROADCAST_DIV_EPS)), idx, output);
}
__kernel void add_scalar(__global const float* input, __global float* output, float scalar, int size) {
    int idx = get_global_id(0); if (idx >= size) return;
    output[idx] = input[idx] + scalar;
}
__kernel void sub_scalar(__global const float* input, __global float* output, float scalar, int size) {
    int idx = get_global_id(0); if (idx >= size) return;
    output[idx] = input[idx] - scalar;
}
__kernel void div_scalar(__global const float* input, __global float* output, float scalar, int size) {
    int idx = get_global_id(0); if (idx >= size) return;
    float safe_scalar = (scalar == 0.0f) ? 1e-10f : scalar;
    output[idx] = input[idx] / safe_scalar;
}
__kernel void pow_scalar(__global const float* input, __global float* output, float exponent, int size) {
    int idx = get_global_id(0); if (idx >= size) return;
    float x = input[idx];
    // A relaxed-math pow may evaluate exp2(y * log2|x|), returning |x|^y for a negative base. C's pow: the sign restored
    // for an odd integral exponent, NaN for a fractional one.
    if (x < 0.0f) {
        if (exponent == trunc(exponent)) {
            float magnitude = pow(-x, exponent);
            float half_exponent = fabs(exponent) * 0.5f;
            output[idx] = (half_exponent != floor(half_exponent)) ? -magnitude : magnitude;
        } else {
            output[idx] = as_float(0x7fc00000u);
        }
    } else {
        output[idx] = pow(x, exponent);
    }
}
// #775: frac_kernel is dispatched via ExecuteActivation, which launches (size+3)/4 work items
// because it assumes FLOAT4-VECTORIZED kernels (each work item handles 4 elements). The old scalar
// form (one element per work item) therefore wrote only the first quarter of the output and left
// the rest uninitialized — nondeterministic garbage (the CPU-vs-GPU op-parity scaffold caught it as
// a run-to-run mismatch). Vectorize to float4 so one work item covers 4 elements, matching the
// ExecuteActivation contract and the other activation kernels.
__kernel void frac_kernel(__global const float* input, __global float* output, int size) {
    int idx = get_global_id(0);
    int idx4 = idx * 4;
    if (idx4 + 3 < size) {
        float4 x = vload4(idx, input);
        vstore4(x - floor(x), idx, output);
    } else {
        for (int i = idx4; i < size; i++) output[i] = input[i] - floor(input[i]);
    }
}
__kernel void clip_kernel(__global const float* input, __global float* output, float minVal, float maxVal, int size) {
    int idx = get_global_id(0); if (idx >= size) return;
    // The clamp contract (ExactFloatKernels): x < lo ? lo : x, then above hi -> hi, on the bit patterns.
    output[idx] = as_float(xf_clamp(as_uint(input[idx]), as_uint(minVal), as_uint(maxVal)));
}
__kernel void rsqrt_kernel(__global const float* input, __global float* output, int size) {
    int idx = get_global_id(0); if (idx >= size) return;
    output[idx] = rsqrt(input[idx] + 1e-12f);
}
__kernel void equals_kernel(__global const float* a, __global const float* b, __global float* output, int size) {
    int idx = get_global_id(0); if (idx >= size) return;
    uint ab = as_uint(a[idx]);
    uint bb = as_uint(b[idx]);
    uint aa = ab & 0x7FFFFFFFu;
    uint ba = bb & 0x7FFFFFFFu;
    int equal = aa <= 0x7F800000u && ba <= 0x7F800000u
        && (ab == bb || ((aa | ba) == 0u));
    output[idx] = equal ? 1.0f : 0.0f;
}
__kernel void not_equals_kernel(__global const float* a, __global const float* b, __global float* output, int size) {
    int idx = get_global_id(0); if (idx >= size) return;
    uint ab = as_uint(a[idx]);
    uint bb = as_uint(b[idx]);
    uint aa = ab & 0x7FFFFFFFu;
    uint ba = bb & 0x7FFFFFFFu;
    int equal = aa <= 0x7F800000u && ba <= 0x7F800000u
        && (ab == bb || ((aa | ba) == 0u));
    output[idx] = equal ? 0.0f : 1.0f;
}
__kernel void not_equal_scalar(__global const float* input, __global float* output, float scalar, int size) {
    int idx = get_global_id(0); if (idx >= size) return;
    uint ab = as_uint(input[idx]);
    uint bb = as_uint(scalar);
    uint aa = ab & 0x7FFFFFFFu;
    uint ba = bb & 0x7FFFFFFFu;
    int equal = aa <= 0x7F800000u && ba <= 0x7F800000u
        && (ab == bb || ((aa | ba) == 0u));
    output[idx] = equal ? 0.0f : 1.0f;
}
// IEEE-754 classify via the bit pattern (robust to fast/finite-math which folds isnan/!= away).
// mode: 0 = isnan, 1 = isinf, 2 = isfinite.
__kernel void classify_float(__global const float* a, __global float* output, int mode, int size) {
    int idx = get_global_id(0); if (idx >= size) return;
    uint bits = as_uint(a[idx]);
    uint expo = (bits >> 23) & 0xFFu;
    uint mant = bits & 0x7FFFFFu;
    int isNan = (expo == 0xFFu) && (mant != 0u);
    int isInf = (expo == 0xFFu) && (mant == 0u);
    float r;
    if (mode == 0)      r = isNan ? 1.0f : 0.0f;
    else if (mode == 1) r = isInf ? 1.0f : 0.0f;
    else                r = (!isNan && !isInf) ? 1.0f : 0.0f;
    output[idx] = r;
}
";
    }

    public static string[] GetKernelNames()
    {
        return new[]
        {
            "broadcast_add_last", "broadcast_sub_last", "broadcast_mul_last", "broadcast_div_last",
            "broadcast_add_last_vec4", "broadcast_sub_last_vec4", "broadcast_mul_last_vec4", "broadcast_div_last_vec4",
            "broadcast_add_first", "broadcast_mul_first", "broadcast_multiply_first_axis",
            "add_scalar", "sub_scalar", "div_scalar", "pow_scalar",
            "frac_kernel", "clip_kernel", "rsqrt_kernel",
            "equals_kernel", "not_equals_kernel", "not_equal_scalar", "classify_float"
        };
    }
}
