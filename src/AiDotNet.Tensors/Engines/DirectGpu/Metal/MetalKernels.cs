// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Metal Shading Language (MSL) compute kernels for GPU-accelerated tensor operations.
// These kernels are compiled at runtime and executed on Apple Silicon GPUs.

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

/// <summary>
/// Contains Metal Shading Language (MSL) compute kernel source code for GPU operations.
/// </summary>
/// <remarks>
/// <para><b>Architecture:</b></para>
/// <para>
/// Metal compute kernels are written in MSL (Metal Shading Language), which is based on C++14.
/// Each kernel is a function marked with the 'kernel' attribute that runs in parallel across
/// GPU threads organized into threadgroups.
/// </para>
/// <para><b>Memory Model:</b></para>
/// <list type="bullet">
/// <item><b>device</b> - Global GPU memory, accessible by all threads</item>
/// <item><b>threadgroup</b> - Shared memory within a threadgroup (32KB typical)</item>
/// <item><b>thread</b> - Per-thread private memory (registers)</item>
/// </list>
/// <para><b>Threading Model:</b></para>
/// <list type="bullet">
/// <item><b>thread_position_in_grid</b> - Global thread ID</item>
/// <item><b>thread_position_in_threadgroup</b> - Local thread ID within threadgroup</item>
/// <item><b>threadgroup_position_in_grid</b> - Threadgroup ID</item>
/// <item><b>threads_per_threadgroup</b> - Threadgroup dimensions</item>
/// </list>
/// </remarks>
public static class MetalKernels
{
    #region Common Header

    /// <summary>
    /// Common includes and type definitions used across all kernels.
    /// </summary>
    private const string CommonHeader = @"
#include <metal_stdlib>
#include <metal_math>
using namespace metal;

// Constants
constant float EPSILON = 1e-7f;
constant float PI = 3.14159265358979323846f;
constant float SQRT_2_OVER_PI = 0.7978845608028654f;
constant float GELU_COEF = 0.044715f;

// Helper functions
inline float sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float safe_divide(float a, float b) {
    return a / (b + EPSILON);
}

// IEEE-754 binary32: the bits other than the sign, and +Inf's bit pattern. A value whose magnitude bits exceed +Inf's is
// NaN, a test the default fast math cannot fold away the way it folds isnan().
constant uint F32_ABS_MASK = 0x7fffffffu;
constant uint F32_POS_INF_BITS = 0x7f800000u;

inline float clamp_value(float x, float min_val, float max_val) {
    // torch.clamp propagates NaN.
    return ((as_type<uint>(x) & F32_ABS_MASK) > F32_POS_INF_BITS) ? x : max(min_val, min(max_val, x));
}
";

    #endregion

    #region Element-wise Operations

    /// <summary>
    /// Element-wise operation kernels: add, subtract, multiply, divide, etc.
    /// </summary>
    public const string ElementWiseKernels = CommonHeader + ExactFloatKernels.Msl + @"

// Vector addition: C = A + B
kernel void add(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = A[gid] + B[gid];
    }
}

// Vector subtraction: C = A - B
kernel void subtract(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = A[gid] - B[gid];
    }
}

// Element-wise multiplication: C = A * B
kernel void multiply(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = A[gid] * B[gid];
    }
}

// In-place multiply by a DEVICE-resident scalar (B[0]). Metal counterpart of the CUDA
// scale_by_device_scalar; the caller binds the same buffer to A and C (Metal allows aliasing, and each
// thread reads then writes its own index).
kernel void scale_by_device_scalar(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = A[gid] * B[0];
    }
}

// Element-wise division: C = A / B
kernel void divide(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = safe_divide(A[gid], B[gid]);
    }
}

// Element-wise minimum: C = min(A, B)
kernel void minimum(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = xf_minf(A[gid], B[gid]);   // a < b ? a : b (x86 MINPS, the CPU engine), exact on the bits
    }
}

// Element-wise maximum: C = max(A, B)
kernel void maximum(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = xf_maxf(A[gid], B[gid]);   // a > b ? a : b (x86 MAXPS, the CPU engine), exact on the bits
    }
}

// Scalar multiplication: B = A * scalar
kernel void multiply_scalar(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant float& scalar [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = A[gid] * scalar;
    }
}

kernel void strided_gather(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& offset [[buffer(2)]],
    constant uint& stride [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) {
        dst[gid] = src[offset + gid * stride];
    }
}

kernel void strided_scatter(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& offset [[buffer(2)]],
    constant uint& stride [[buffer(3)]],
    constant uint& count [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < count) {
        dst[offset + gid * stride] = src[gid];
    }
}

// Scalar addition: B = A + scalar
kernel void add_scalar(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant float& scalar [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = A[gid] + scalar;
    }
}

// Power: B = A^power
kernel void pow_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant float& power [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        // Metal pow is undefined for a negative base. Integral exponents are
        // mathematically valid, so evaluate |x|^power and restore odd parity.
        if (x < 0.0f) {
            if (power == trunc(power)) {
                float magnitude = pow(-x, power);
                B[gid] = (fmod(fabs(power), 2.0f) == 1.0f) ? -magnitude : magnitude;
            } else {
                B[gid] = NAN;
            }
        } else {
            B[gid] = pow(x, power);
        }
    }
}

// Absolute value: B = |A|
kernel void abs_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = xf_absf(A[gid]);   // the sign bit cleared: a subnormal is never flushed
    }
}

// Exponential: B = exp(A)
kernel void exp_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = exp(A[gid]);
    }
}

// Natural logarithm: B = log(A)
kernel void log_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = log(A[gid] + EPSILON);
    }
}

// Square root: B = sqrt(A)
kernel void sqrt_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = sqrt(A[gid]);
    }
}

// Reciprocal: B = 1/A, exactly as the CUDA, HIP, OpenCL and WebGPU kernels compute it. safe_divide's 1/(A + EPSILON) is
// not 1/A: it halves the reciprocal of an operand already clamped to 1e-7 (Muon's 1/max(||X||, eps)) and returned 1e7
// where the CPU gives inf for 1/0.
kernel void reciprocal_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = 1.0f / A[gid];
    }
}

// Negate: B = -A
kernel void negate_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = xf_negf(A[gid]);   // IEEE negate: the sign bit flipped
    }
}

// Square: B = A^2
kernel void square_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float val = A[gid];
        B[gid] = val * val;
    }
}

// Copy buffer
kernel void copy_buffer(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    constant uint& srcOffset [[buffer(3)]],
    constant uint& dstOffset [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        dst[dstOffset + gid] = src[srcOffset + gid];
    }
}

// Repeat each logical axis element as a contiguous inner block.
kernel void tile_axis(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& outerSize [[buffer(2)]],
    constant uint& axisSize [[buffer(3)]],
    constant uint& innerSize [[buffer(4)]],
    constant uint& repeats [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint expandedAxis = axisSize * repeats;
    uint total = outerSize * expandedAxis * innerSize;
    if (gid >= total) return;
    uint inner = gid % innerSize;
    uint expandedIndex = (gid / innerSize) % expandedAxis;
    uint outer = gid / (expandedAxis * innerSize);
    uint axis = expandedIndex / repeats;
    output[gid] = input[(outer * axisSize + axis) * innerSize + inner];
}

kernel void pixel_shuffle(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& inH [[buffer(4)]],
    constant uint& inW [[buffer(5)]],
    constant uint& scale [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint outH = inH * scale;
    uint outW = inW * scale;
    if (gid >= batch * channels * outH * outW) return;
    uint ow = gid % outW;
    uint temp = gid / outW;
    uint oh = temp % outH;
    temp /= outH;
    uint oc = temp % channels;
    uint b = temp / channels;
    uint srcC = oc * scale * scale + (oh % scale) * scale + (ow % scale);
    output[gid] = input[((b * channels * scale * scale + srcC) * inH + oh / scale) * inW + ow / scale];
}

kernel void pixel_shuffle_backward(
    device const float* gradOutput [[buffer(0)]],
    device float* gradInput [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& inH [[buffer(4)]],
    constant uint& inW [[buffer(5)]],
    constant uint& scale [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint inputChannels = channels * scale * scale;
    if (gid >= batch * inputChannels * inH * inW) return;
    uint iw = gid % inW;
    uint temp = gid / inW;
    uint ih = temp % inH;
    temp /= inH;
    uint ic = temp % inputChannels;
    uint b = temp / inputChannels;
    uint oc = ic / (scale * scale);
    uint sub = ic % (scale * scale);
    uint outH = inH * scale;
    uint outW = inW * scale;
    gradInput[gid] = gradOutput[((b * channels + oc) * outH + ih * scale + sub / scale) * outW + iw * scale + sub % scale];
}

// Fill buffer with constant value
kernel void fill_buffer(
    device float* buffer [[buffer(0)]],
    constant float& value [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        buffer[gid] = value;
    }
}

// Fused multiply-add: D = A * B + C
kernel void fma_kernel(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device const float* C [[buffer(2)]],
    device float* D [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        D[gid] = fma(A[gid], B[gid], C[gid]);
    }
}

// Clamp values: B = clamp(A, min, max)
kernel void clamp_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant float& min_val [[buffer(2)]],
    constant float& max_val [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        // The CPU clamp (ExactFloatKernels): x < lo ? lo : x, then above hi -> hi, decided on the bits. NaN propagates.
        B[gid] = xf_clampf(A[gid], min_val, max_val);
    }
}

// A convolution's per-channel bias, in place over NCHW: out[i] += bias[(i / spatial) % channels].
kernel void conv2d_bias_add(
    device float* out [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint& total [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& spatial [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < total) out[gid] += bias[(gid / spatial) % channels];
}

// Broadcast add along last axis: C[i,j] = A[i,j] + B[j]
kernel void broadcast_add_last(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& outer_size [[buffer(3)]],
    constant uint& inner_size [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.y;
    uint j = gid.x;
    if (i < outer_size && j < inner_size) {
        uint idx = i * inner_size + j;
        C[idx] = A[idx] + B[j];
    }
}

// Broadcast multiply along last axis: C[i,j] = A[i,j] * B[j]
kernel void broadcast_mul_last(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& outer_size [[buffer(3)]],
    constant uint& inner_size [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.y;
    uint j = gid.x;
    if (i < outer_size && j < inner_size) {
        uint idx = i * inner_size + j;
        C[idx] = A[idx] * B[j];
    }
}

// Broadcast multiply along first axis: C[i,j] = A[i,j] * B[i]
kernel void broadcast_mul_first(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& outer_size [[buffer(3)]],
    constant uint& inner_size [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.y;
    uint j = gid.x;
    if (i < outer_size && j < inner_size) {
        uint idx = i * inner_size + j;
        C[idx] = A[idx] * B[i];
    }
}

// Broadcast add along first axis: C[i,j] = A[i,j] + B[i]
kernel void broadcast_add_first(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& outer_size [[buffer(3)]],
    constant uint& inner_size [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.y;
    uint j = gid.x;
    if (i < outer_size && j < inner_size) {
        uint idx = i * inner_size + j;
        C[idx] = A[idx] + B[i];
    }
}

// Fused linear interpolation: output = a + t * (b - a)
kernel void lerp_fused(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant float& t [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = fma(t, B[gid] - A[gid], A[gid]);
    }
}

// Fused scaled addition: output = scaleA * a + scaleB * b
kernel void add_scaled(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant float& scaleA [[buffer(3)]],
    constant float& scaleB [[buffer(4)]],
    constant uint& size [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = fma(scaleA, A[gid], scaleB * B[gid]);
    }
}

// The IDirectGpuBackend fused-op surface (MetalBackend.FusedKernels) the host bound by name with no kernel behind it;
// semantics are the CUDA/OpenCL kernels' (CudaBroadcastKernels, BroadcastKernels).
kernel void pow_scalar(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant float& exponent [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= size) return;
    float x = input[gid];
    // MSL pow is undefined for a negative base. An integral exponent is valid there (C's pow): evaluate |x|^exponent
    // and restore the sign for an odd one; a fractional exponent of a negative base is NaN.
    if (x < 0.0f) {
        if (exponent == trunc(exponent)) {
            float magnitude = pow(-x, exponent);
            float half_exponent = fabs(exponent) * 0.5f;
            output[gid] = (half_exponent != floor(half_exponent)) ? -magnitude : magnitude;
        } else {
            output[gid] = NAN;
        }
    } else {
        output[gid] = pow(x, exponent);
    }
}

kernel void sub_scalar(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant float& scalar [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) output[gid] = input[gid] - scalar;
}

kernel void frac_kernel(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) output[gid] = input[gid] - floor(input[gid]);
}

kernel void masked_fill_kernel(
    device const float* input [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant float& fillValue [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) output[gid] = mask[gid] != 0.0f ? fillValue : input[gid];
}

// IEEE equality on the bit patterns, as the OpenCL kernel: NaN equals nothing and +0 equals -0. Comparing bits keeps
// fast math from folding NaN comparisons.
static inline bool ieee_equal(float a, float b)
{
    uint ab = as_type<uint>(a), bb = as_type<uint>(b);
    uint aa = ab & 0x7FFFFFFFu, ba = bb & 0x7FFFFFFFu;
    return aa <= 0x7F800000u && ba <= 0x7F800000u && (ab == bb || (aa | ba) == 0u);
}

kernel void equals_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) output[gid] = ieee_equal(a[gid], b[gid]) ? 1.0f : 0.0f;
}

kernel void not_equals_kernel(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) output[gid] = ieee_equal(a[gid], b[gid]) ? 0.0f : 1.0f;
}

// Last-axis broadcasts in the 2D layout of broadcast_add_last / broadcast_mul_last (x = inner, y = outer).
kernel void broadcast_sub_last(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& outer_size [[buffer(3)]],
    constant uint& inner_size [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.y < outer_size && gid.x < inner_size) {
        uint idx = gid.y * inner_size + gid.x;
        C[idx] = A[idx] - B[gid.x];
    }
}

kernel void broadcast_div_last(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& outer_size [[buffer(3)]],
    constant uint& inner_size [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.y < outer_size && gid.x < inner_size) {
        uint idx = gid.y * inner_size + gid.x;
        C[idx] = A[idx] / (B[gid.x] + 1e-12f);
    }
}

// Mean of a whole buffer into output[0], one 256-thread group: strided partial sums, then a fixed-order tree, so the
// result does not depend on scheduling.
kernel void reduce_mean_full(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint lid [[thread_position_in_threadgroup]])
{
    threadgroup float partial[256];
    float sum = 0.0f;
    for (uint i = lid; i < size; i += 256u) sum += input[i];
    partial[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 128u; stride > 0u; stride >>= 1) {
        if (lid < stride) partial[lid] += partial[lid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0u) output[0] = size == 0u ? 0.0f : partial[0] / (float)size;
}
";

    #endregion

    #region Activation Functions

    /// <summary>
    /// Neural network activation function kernels.
    /// </summary>
    public const string ActivationKernels = CommonHeader + ExactFloatKernels.Msl + @"

// ReLU activation: B = max(0, A)
kernel void relu(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        // NaN passes, tested on its bits (Metal compiles with fast math, which folds v != v).
        float v = A[gid];
        B[gid] = (as_type<int>(v) & 0x7fffffff) > 0x7f800000 ? v : max(0.0f, v);
    }
}

// ReLU backward: gradInput = gradOutput * (input > 0)
kernel void relu_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        gradInput[gid] = input[gid] > 0.0f ? gradOutput[gid] : 0.0f;
    }
}

// Leaky ReLU: B = x > 0 ? x : alpha * x
kernel void leaky_relu(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant float& alpha [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        B[gid] = x > 0.0f ? x : alpha * x;
    }
}

// Leaky ReLU backward
kernel void leaky_relu_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant float& alpha [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        gradInput[gid] = input[gid] > 0.0f ? gradOutput[gid] : alpha * gradOutput[gid];
    }
}

// Sigmoid activation: B = 1 / (1 + exp(-A))
kernel void sigmoid(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        // Numerically stable sigmoid
        if (x >= 0.0f) {
            float exp_neg_x = exp(-x);
            B[gid] = 1.0f / (1.0f + exp_neg_x);
        } else {
            float exp_x = exp(x);
            B[gid] = exp_x / (1.0f + exp_x);
        }
    }
}

// Sigmoid backward: gradInput = gradOutput * sigmoid * (1 - sigmoid)
kernel void sigmoid_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* output [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float s = output[gid];
        gradInput[gid] = gradOutput[gid] * s * (1.0f - s);
    }
}

// Tanh activation
kernel void tanh_activation(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        // Clamp to avoid NaN on some GPU drivers; tanh saturates to +/-1 for |x| > ~10. MSL clamp is fmin(fmax(..)),
        // which turns a NaN into the lower bound, so a NaN input is passed through instead.
        float v = A[gid];
        B[gid] = isnan(v) ? v : tanh(clamp(v, -20.0f, 20.0f));
    }
}

// Tanh backward: gradInput = gradOutput * (1 - tanh^2)
kernel void tanh_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* output [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float t = output[gid];
        gradInput[gid] = gradOutput[gid] * (1.0f - t * t);
    }
}

// GELU activation: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
kernel void gelu(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        float x3 = x * x * x;
        float inner = SQRT_2_OVER_PI * (x + GELU_COEF * x3);
        B[gid] = 0.5f * x * (1.0f + tanh(inner));
    }
}

// GELU backward (approximate)
kernel void gelu_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = input[gid];
        float x2 = x * x;
        float x3 = x2 * x;
        float inner = SQRT_2_OVER_PI * (x + GELU_COEF * x3);
        float tanh_inner = tanh(inner);
        float sech2 = 1.0f - tanh_inner * tanh_inner;
        float inner_deriv = SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_COEF * x2);
        float grad = 0.5f * (1.0f + tanh_inner) + 0.5f * x * sech2 * inner_deriv;
        gradInput[gid] = gradOutput[gid] * grad;
    }
}

// SiLU/Swish activation: x * sigmoid(x)
kernel void silu(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        float sig = 1.0f / (1.0f + exp(-x));
        B[gid] = x * sig;
    }
}

// SiLU backward
kernel void silu_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = input[gid];
        float sig = 1.0f / (1.0f + exp(-x));
        float grad = sig * (1.0f + x * (1.0f - sig));
        gradInput[gid] = gradOutput[gid] * grad;
    }
}

// ELU activation: x > 0 ? x : alpha * (exp(x) - 1)
kernel void elu(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant float& alpha [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        B[gid] = x > 0.0f ? x : alpha * (exp(x) - 1.0f);
    }
}

// SELU activation: scale * (x > 0 ? x : alpha * (exp(x) - 1))
kernel void selu(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        const float alpha = 1.6732632423543772f;
        const float scale = 1.0507009873554805f;
        float x = A[gid];
        B[gid] = scale * (x > 0.0f ? x : alpha * (exp(x) - 1.0f));
    }
}

// Softplus: log(1 + exp(x)), as max(x, 0) + log(1 + exp(-|x|)) so exp never sees a positive argument and no input
// overflows to +inf. Bound like every unary kernel (A, B, size at 2): it used to read a beta at 2 and the size at 3,
// which ExecuteUnaryOp never binds.
kernel void softplus(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        B[gid] = max(x, 0.0f) + log(1.0f + exp(-abs(x)));
    }
}

// Mish: x * tanh(softplus(x))
kernel void mish(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        float sp = log(1.0f + exp(x));
        B[gid] = x * tanh(sp);
    }
}

// Hardswish: x * min(max(x + 3, 0), 6) / 6
kernel void hardswish(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        float relu6 = min(max(x + 3.0f, 0.0f), 6.0f);
        B[gid] = x * relu6 / 6.0f;
    }
}

// Hardsigmoid: min(max(x + 3, 0), 6) / 6
kernel void hardsigmoid(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        B[gid] = min(max(x + 3.0f, 0.0f), 6.0f) / 6.0f;
    }
}

// PReLU: x > 0 ? x : weight * x (per-channel weights)
kernel void prelu(
    device const float* input [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& spatial_size [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        uint channel = (gid / spatial_size) % channels;
        float x = input[gid];
        float w = weight[channel];
        output[gid] = x > 0.0f ? x : w * x;
    }
}

// ReLU6: min(max(0, x), 6)
kernel void relu6(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = xf_clampf(A[gid], 0.0f, 6.0f);   // the CPU clamp(x, 0, 6) on the bits: -0 and NaN pass through
    }
}

kernel void relu6_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = input[gid];
        gradInput[gid] = (x > 0.0f && x < 6.0f) ? gradOutput[gid] : 0.0f;
    }
}

// RReLU: x >= 0 ? x : noise * x
kernel void rrelu(
    device const float* input [[buffer(0)]],
    device const float* noise [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = input[gid];
        output[gid] = x >= 0.0f ? x : noise[gid] * x;
    }
}

kernel void rrelu_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* noise [[buffer(2)]],
    device float* gradInput [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = input[gid];
        gradInput[gid] = gradOutput[gid] * (x >= 0.0f ? 1.0f : noise[gid]);
    }
}

// Soft shrink: x - clamp(x, -lambda, lambda)
kernel void soft_shrink_forward(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant float& lam [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = input[gid]; float c = -lam > x ? -lam : x; output[gid] = x - (lam < c ? lam : c);
    }
}

// Threshold: x > threshold ? x : value
kernel void threshold_forward(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant float& thresh [[buffer(2)]],
    constant float& val [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        output[gid] = input[gid] > thresh ? input[gid] : val;
    }
}

kernel void threshold_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant float& thresh [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        gradInput[gid] = input[gid] > thresh ? gradOutput[gid] : 0.0f;
    }
}

// Reciprocal backward: -grad / (x * x)
kernel void reciprocal_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        // The second buffer is the reciprocal OUTPUT y = 1/x, so d(1/x)/dx = -1/x^2 = -y^2 (#775, #1680).
        float y = input[gid];
        // g * y first: y * y overflows float for |y| > 1.8e19 even when the derivative g * y^2 does not.
        gradInput[gid] = -(gradOutput[gid] * y) * y;
    }
}

// Variance backward: dx = gradOutput * 2*(x - mean)/n
kernel void var_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* mean [[buffer(2)]],
    device float* gradInput [[buffer(3)]],
    constant uint& outerSize [[buffer(4)]],
    constant uint& reduceSize [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = outerSize * reduceSize;
    if (gid < total) {
        uint outer = gid / reduceSize;
        gradInput[gid] = gradOutput[outer] * 2.0f * (input[gid] - mean[outer]) / float(reduceSize);
    }
}

// Std backward: dx = gradOutput * (x - mean) / (n * std)
kernel void std_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* mean [[buffer(2)]],
    device const float* stddev [[buffer(3)]],
    device float* gradInput [[buffer(4)]],
    constant uint& outerSize [[buffer(5)]],
    constant uint& reduceSize [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = outerSize * reduceSize;
    if (gid < total) {
        uint outer = gid / reduceSize;
        float s = max(stddev[outer], 1e-8f);
        gradInput[gid] = gradOutput[outer] * (input[gid] - mean[outer]) / (float(reduceSize) * s);
    }
}

// MaskedFill backward: zero where mask is nonzero
kernel void masked_fill_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* mask [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        gradInput[gid] = (mask[gid] != 0.0f) ? 0.0f : gradOutput[gid];
    }
}

// Where backward: route gradient based on condition
kernel void where_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* condition [[buffer(1)]],
    device float* gradX [[buffer(2)]],
    device float* gradY [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float cond = condition[gid];
        gradX[gid] = (cond != 0.0f) ? gradOutput[gid] : 0.0f;
        gradY[gid] = (cond != 0.0f) ? 0.0f : gradOutput[gid];
    }
}

// Norm backward: dx = gradOutput * x / norm
kernel void norm_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* norm [[buffer(2)]],
    device float* gradInput [[buffer(3)]],
    constant uint& outerSize [[buffer(4)]],
    constant uint& reduceSize [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = outerSize * reduceSize;
    if (gid < total) {
        uint outer = gid / reduceSize;
        float n = max(norm[outer], 1e-8f);
        gradInput[gid] = gradOutput[outer] * input[gid] / n;
    }
}

// LogSumExp backward: dx = gradOutput * softmax(x)
kernel void logsumexp_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* lse [[buffer(2)]],
    device float* gradInput [[buffer(3)]],
    constant uint& outerSize [[buffer(4)]],
    constant uint& reduceSize [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = outerSize * reduceSize;
    if (gid < total) {
        uint outer = gid / reduceSize;
        float softmax_val = exp(input[gid] - lse[outer]);
        gradInput[gid] = gradOutput[outer] * softmax_val;
    }
}

// 1D Average Pooling
kernel void avg_pool1d(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& inLength [[buffer(4)]],
    constant uint& outLength [[buffer(5)]],
    constant uint& kernelSize [[buffer(6)]],
    constant uint& stride [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * outLength;
    if (gid < total) {
        uint o = gid % outLength; uint c = (gid / outLength) % channels; uint b = gid / (outLength * channels);
        uint inOff = (b * channels + c) * inLength;
        float sum = 0.0f; uint cnt = 0;
        for (uint k = 0; k < kernelSize; k++) { uint pos = o * stride + k; if (pos < inLength) { sum += input[inOff + pos]; cnt++; } }
        output[gid] = cnt > 0 ? sum / float(cnt) : 0.0f;
    }
}

// 1D Max Pooling
kernel void max_pool1d(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& inLength [[buffer(4)]],
    constant uint& outLength [[buffer(5)]],
    constant uint& kernelSize [[buffer(6)]],
    constant uint& stride [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * outLength;
    if (gid < total) {
        uint o = gid % outLength; uint c = (gid / outLength) % channels; uint b = gid / (outLength * channels);
        uint inOff = (b * channels + c) * inLength;
        // The CPU max-pool rule on the bits: the window's first cell, then only a strictly greater one.
        uint maxBits = 0xFF800000u; bool have = false;
        for (uint k = 0; k < kernelSize; k++) {
            uint pos = o * stride + k;
            if (pos < inLength) { uint v = as_type<uint>(input[inOff + pos]); if (!have || xf_gt(v, maxBits)) { maxBits = v; have = true; } }
        }
        output[gid] = as_type<float>(maxBits);
    }
}

// Bilinear Upsample 2D
kernel void bilinear_upsample2d(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& inH [[buffer(4)]],
    constant uint& inW [[buffer(5)]],
    constant uint& outH [[buffer(6)]],
    constant uint& outW [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * outH * outW;
    if (gid < total) {
        uint ow = gid % outW; uint oh = (gid / outW) % outH; uint c = (gid / (outW * outH)) % channels; uint b = gid / (outW * outH * channels);
        // align_corners=False (half-pixel centres), as CpuEngine.TensorUpsampleBilinear and PyTorch's default.
        float srcH = (float(oh) + 0.5f) * float(inH) / float(outH) - 0.5f;
        float srcW = (float(ow) + 0.5f) * float(inW) / float(outW) - 0.5f;
        uint h0 = uint(max(0, int(floor(srcH)))); uint h1 = min(h0 + 1, inH - 1);
        uint w0 = uint(max(0, int(floor(srcW)))); uint w1 = min(w0 + 1, inW - 1);
        float hd = max(0.0f, srcH - float(h0)); float wd = max(0.0f, srcW - float(w0));
        uint base_idx = (b * channels + c) * inH * inW;
        output[gid] = (1-hd)*(1-wd)*input[base_idx+h0*inW+w0] + (1-hd)*wd*input[base_idx+h0*inW+w1] + hd*(1-wd)*input[base_idx+h1*inW+w0] + hd*wd*input[base_idx+h1*inW+w1];
    }
}

// Scatter Mean (accumulate)
// NON-DETERMINISTIC across runs (issue #382); see scatter_mean_deterministic below.
kernel void scatter_mean(
    device const float* source [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device atomic_float* output [[buffer(2)]],
    device atomic_int* counts [[buffer(3)]],
    constant uint& sourceSize [[buffer(4)]],
    constant uint& featureSize [[buffer(5)]],
    constant uint& outputSize [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < sourceSize) {
        uint row = gid / featureSize; uint col = gid % featureSize;
        int targetRow = indices[row];
        // An index outside [0, outputSize) contributes nowhere, as the deterministic variant skips it.
        if (targetRow < 0 || (uint)targetRow >= outputSize) return;
        atomic_fetch_add_explicit(&output[targetRow * featureSize + col], source[gid], memory_order_relaxed);
        if (col == 0) atomic_fetch_add_explicit(&counts[targetRow], 1, memory_order_relaxed);
    }
}

// scatter_mean — bit-deterministic variant (issue #382).
// Parallelize per (dstRow, col) output cell; scan source rows in fixed
// ascending order; no atomics.
kernel void scatter_mean_deterministic(
    device const float* source [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device float* output [[buffer(2)]],
    device int* counts [[buffer(3)]],
    constant uint& sourceSize [[buffer(4)]],
    constant uint& outputSize [[buffer(5)]],
    constant uint& featureSize [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint dstRow = gid.y;
    uint col = gid.x;
    if (dstRow >= outputSize || col >= featureSize) return;

    uint numSrcRows = sourceSize / featureSize;
    float sum = 0.0f;
    int cnt = 0;
    for (uint srcRow = 0u; srcRow < numSrcRows; srcRow++) {
        if (uint(indices[srcRow]) == dstRow) {
            sum += source[srcRow * featureSize + col];
            if (col == 0u) cnt++;
        }
    }
    output[dstRow * featureSize + col] = sum;
    if (col == 0u) counts[dstRow] = cnt;
}

// Scatter Mean Divide
kernel void scatter_mean_divide(
    device float* output [[buffer(0)]],
    device const int* counts [[buffer(1)]],
    constant uint& outputSize [[buffer(2)]],
    constant uint& featureSize [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < outputSize) {
        uint row = gid / featureSize; int cnt = counts[row];
        if (cnt > 0) output[gid] /= float(cnt);
    }
}

// SELU backward
kernel void selu_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        const float alpha = 1.6732632423543772f;
        const float scale = 1.0507009873554805f;
        float x = input[gid];
        // #775: use >= to match CpuEngine (deriv = x >= 0 ? scale : scale*alpha*exp(x)), as OpenCL and
        // WebGpu already do. Differs only at x==0 and x==-0, where it is a factor-of-alpha error.
        float grad = x >= 0.0f ? scale : scale * alpha * exp(x);
        gradInput[gid] = gradOutput[gid] * grad;
    }
}

// Hardsigmoid backward
kernel void hardsigmoid_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = input[gid];
        float grad = (x > -3.0f && x < 3.0f) ? (1.0f / 6.0f) : 0.0f;
        gradInput[gid] = gradOutput[gid] * grad;
    }
}

// Hardtanh backward
kernel void hardtanh_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    constant float& minVal [[buffer(2)]],
    constant float& maxVal [[buffer(3)]],
    device float* gradInput [[buffer(4)]],
    constant uint& size [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = input[gid];
        gradInput[gid] = (x > minVal && x < maxVal) ? gradOutput[gid] : 0.0f;
    }
}

// PReLU backward for input gradients
kernel void prelu_backward_input(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* alpha [[buffer(2)]],
    device float* gradInput [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    constant uint& alphaSize [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = input[gid];
        float a = alpha[gid % alphaSize];
        gradInput[gid] = x >= 0.0f ? gradOutput[gid] : a * gradOutput[gid];
    }
}

// PReLU backward for alpha: segmented reduction, one thread per alpha channel
kernel void prelu_backward_alpha(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradAlpha [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    constant uint& alphaSize [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < alphaSize) {
        float sum = 0.0f;
        for (uint i = gid; i < size; i += alphaSize) {
            if (input[i] < 0.0f) {
                sum += input[i] * gradOutput[i];
            }
        }
        gradAlpha[gid] = sum;
    }
}

// L1 Loss element-wise
kernel void l1_loss_elementwise(
    device const float* predictions [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* loss [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        loss[gid] = abs(predictions[gid] - targets[gid]);
    }
}

// BCE with logits element-wise
kernel void bce_with_logits_elementwise(
    device const float* logits [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* loss [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = logits[gid];
        float t = targets[gid];
        float ax = abs(x);
        loss[gid] = max(x, 0.0f) - x * t + log(1.0f + exp(-ax));
    }
}

// KL divergence element-wise
kernel void kl_div_elementwise(
    device const float* input [[buffer(0)]],
    device const float* target [[buffer(1)]],
    device float* loss [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float t = target[gid];
        loss[gid] = (t > 0.0f) ? t * (log(t) - input[gid]) : 0.0f;
    }
}

// L1 loss backward
kernel void l1_loss_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* predictions [[buffer(1)]],
    device const float* targets [[buffer(2)]],
    device float* gradInput [[buffer(3)]],
    constant float& invN [[buffer(4)]],
    constant uint& size [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float d = predictions[gid] - targets[gid];
        float s = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
        gradInput[gid] = gradOutput[0] * s * invN;
    }
}

// BCE with logits backward
kernel void bce_with_logits_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* logits [[buffer(1)]],
    device const float* targets [[buffer(2)]],
    device float* gradInput [[buffer(3)]],
    constant float& invN [[buffer(4)]],
    constant uint& size [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float sig = 1.0f / (1.0f + exp(-logits[gid]));
        gradInput[gid] = gradOutput[0] * (sig - targets[gid]) * invN;
    }
}

// Activation backwards the host bound by name but no library defined (MetalBackend.Activations); the math is the
// OpenCL kernels' (NeuralNetKernels.cs, ActivationKernels.cs).
kernel void elu_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* output [[buffer(2)]],
    constant float& alpha [[buffer(3)]],
    device float* gradInput [[buffer(4)]],
    constant uint& size [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= size) return;
    gradInput[gid] = input[gid] > 0.0f ? gradOutput[gid] : gradOutput[gid] * (output[gid] + alpha);
}

kernel void swish_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= size) return;
    float x = input[gid];
    float sig = 1.0f / (1.0f + exp(-x));
    float swishVal = x * sig;
    gradInput[gid] = gradOutput[gid] * (swishVal + sig * (1.0f - swishVal));
}

kernel void mish_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= size) return;
    float x = input[gid];
    float sp = x > 20.0f ? x : (x < -20.0f ? exp(x) : log(1.0f + exp(x)));
    float tanh_sp = tanh(sp);
    float sig = 1.0f / (1.0f + exp(-x));
    gradInput[gid] = gradOutput[gid] * (tanh_sp + x * (1.0f - tanh_sp * tanh_sp) * sig);
}

kernel void hardswish_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= size) return;
    float x = input[gid];
    float grad = x < -3.0f ? 0.0f : (x > 3.0f ? 1.0f : (2.0f * x + 3.0f) / 6.0f);
    gradInput[gid] = gradOutput[gid] * grad;
}
";

    #endregion

    #region Trigonometric Functions

    /// <summary>
    /// Trigonometric and hyperbolic function kernels.
    /// </summary>
    public const string TrigKernels = CommonHeader + ExactFloatKernels.Msl + @"

// sin, cos and tan to about 1 ulp for every float: the same algorithm as the Vulkan and WebGPU kernels
// (VulkanGlslKernels.AccurateTrigFunctions, WebGpuKernels.TrigSource), which are measured against the CPU on device.
// Metal's sin / cos / tan are only as accurate as the compiler's math mode allows (fast math by default).
// |x| = n*pi/2 + r, |r| <= pi/4, is reduced exactly in integers (Payne-Hanek over the 96 bits of 2/pi that matter
// for x's exponent), r is rounded to float in integers, and the cephes minimax polynomials evaluate on [-pi/4, pi/4].
constant uint ACC_TWO_OVER_PI[8] = { 0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u, 0xDB629599u, 0x3C439041u,
    0xFE5163ABu, 0xDEBBC561u };

// Word k (from the least significant) of the 128-bit product p = (p.x:p.y:p.z:p.w), zero above it.
static inline uint acc_word(uint4 p, int k) { return k == 0 ? p.w : (k == 1 ? p.z : (k == 2 ? p.y : (k == 3 ? p.x : 0u))); }

// Bits [top - 32, top) of p; bits below 0 read as zero.
static inline uint acc_bits32(uint4 p, int top) {
    int lo = top - 32;
    if (lo < 0) return acc_word(p, 0) << uint(-lo);
    int k = lo >> 5, off = lo & 31;
    return off == 0 ? acc_word(p, k) : (acc_word(p, k) >> uint(off)) | (acc_word(p, k + 1) << uint(32 - off));
}

// ax = n*pi/2 + r for a finite ax > pi/4: returns r (|r| <= pi/4) and the quadrant n mod 4.
static float acc_reduce(float ax, thread uint &n) {
    uint bits = as_type<uint>(ax);
    int e = int(bits >> 23) - 150;                           // ax = m * 2^e, 2^23 <= m < 2^24
    uint m = (bits & 0x7FFFFFu) | 0x800000u;
    // Bits of 2/pi with weight 2^-i for i < e - 1 turn m*2^e into multiples of 4: the window starts past them.
    int i0 = max(1, e - 1);
    int q = (i0 - 1) >> 5, o = (i0 - 1) & 31;
    uint w0 = ACC_TWO_OVER_PI[q], w1 = ACC_TWO_OVER_PI[q + 1], w2 = ACC_TWO_OVER_PI[q + 2];
    if (o != 0) {
        uint w3 = ACC_TWO_OVER_PI[q + 3];
        w0 = (w0 << uint(o)) | (w1 >> uint(32 - o));
        w1 = (w1 << uint(o)) | (w2 >> uint(32 - o));
        w2 = (w2 << uint(o)) | (w3 >> uint(32 - o));
    }
    // p = m * (w0:w1:w2), and ax * 2/pi = p * 2^-s (mod 4).
    uint h0 = mulhi(m, w0), l0 = m * w0;
    uint h1 = mulhi(m, w1), l1 = m * w1;
    uint h2 = mulhi(m, w2), l2 = m * w2;
    uint r2 = h2 + l1;
    uint c1 = r2 < h2 ? 1u : 0u;
    uint r1a = h1 + l0;
    uint c2 = r1a < h1 ? 1u : 0u;
    uint r1 = r1a + c1;
    uint c3 = r1 < r1a ? 1u : 0u;
    uint4 p = uint4(h0 + c2 + c3, r1, r2, l2);
    int s = i0 + 95 - e;
    n = acc_bits32(p, s + 32) & 3u;
    uint g0 = acc_bits32(p, s), g1 = acc_bits32(p, s - 32), g2 = acc_bits32(p, s - 64);
    bool negative = (g0 & 0x80000000u) != 0u;
    if (negative) {                                          // fraction >= 1/2: the next quadrant, with r < 0
        n = (n + 1u) & 3u;
        g2 = ~g2 + 1u;
        uint b2 = g2 == 0u ? 1u : 0u;
        g1 = ~g1 + b2;
        uint b1 = (b2 == 1u && g1 == 0u) ? 1u : 0u;
        g0 = ~g0 + b1;
    }
    int lz;
    uint mant;
    if (g0 != 0u) { int z = int(clz(g0)); mant = z == 0 ? g0 : (g0 << uint(z)) | (g1 >> uint(32 - z)); lz = z; }
    else if (g1 != 0u) { int z = int(clz(g1)); mant = z == 0 ? g1 : (g1 << uint(z)) | (g2 >> uint(32 - z)); lz = 32 + z; }
    else if (g2 != 0u) { int z = int(clz(g2)); mant = g2 << uint(z); lz = 64 + z; }
    else return 0.0f;
    // r = fraction * pi/2 = (ph:pl) * 2^-(63 + lz), from mant * 2^-(32 + lz) times pi/2 = 0xC90FDAA2 * 2^-31,
    // rounded to 24 bits in integers (round half to even, the low word as sticky).
    uint ph = mulhi(mant, 0xC90FDAA2u), pl = mant * 0xC90FDAA2u;
    int k = 0;
    if (ph < 0x80000000u) { ph = (ph << 1) | (pl >> 31); pl <<= 1; k = 1; }
    uint q24 = ph >> 8, rem = ph & 0xFFu;
    if (rem > 0x80u || (rem == 0x80u && (pl != 0u || (q24 & 1u) != 0u))) q24 += 1u;
    float r = ldexp(float(q24), -(23 + lz + k));
    return negative ? -r : r;
}

static inline float acc_sin_poly(float r) { float z = r * r; return r + r * z * (-1.6666654611e-1f + z * (8.3321608736e-3f + z * -1.9515295891e-4f)); }
static inline float acc_cos_poly(float r) { float z = r * r; return 1.0f - 0.5f * z + z * z * (4.166664568298827e-2f + z * (-1.388731625493765e-3f + z * 2.443315711809948e-5f)); }
static inline float acc_tan_poly(float r) { float z = r * r; return r + r * z * (3.33331568548e-1f + z * (1.33387994085e-1f + z * (5.34112807005e-2f + z * (2.44301354525e-2f + z * (3.11992232697e-3f + z * 9.38540185543e-3f))))); }

static float acc_sin(float x) {
    uint ux = as_type<uint>(x) & 0x7FFFFFFFu;
    if (ux >= 0x7F800000u) return as_type<float>(ux | 0x7FC00000u);   // NaN for NaN and +-infinity
    if (ux < 0x39800000u) return x;                          // |x| < 2^-12: sin x rounds to x (keeps -0)
    if (ux <= 0x3F490FDBu) return acc_sin_poly(x);           // |x| <= pi/4
    uint n;
    float r = acc_reduce(as_type<float>(ux), n);
    float v = (n & 1u) == 0u ? acc_sin_poly(r) : acc_cos_poly(r);
    if ((n & 2u) != 0u) v = -v;
    return (as_type<uint>(x) & 0x80000000u) != 0u ? -v : v;
}

static float acc_cos(float x) {
    uint ux = as_type<uint>(x) & 0x7FFFFFFFu;
    if (ux >= 0x7F800000u) return as_type<float>(ux | 0x7FC00000u);
    if (ux <= 0x3F490FDBu) return acc_cos_poly(x);
    uint n;
    float r = acc_reduce(as_type<float>(ux), n);
    float v = (n & 1u) == 0u ? acc_cos_poly(r) : acc_sin_poly(r);
    return ((n + 1u) & 2u) != 0u ? -v : v;
}

static float acc_tan(float x) {
    uint ux = as_type<uint>(x) & 0x7FFFFFFFu;
    if (ux >= 0x7F800000u) return as_type<float>(ux | 0x7FC00000u);
    if (ux < 0x39800000u) return x;                          // |x| < 2^-12: tan x rounds to x
    if (ux <= 0x3F490FDBu) return acc_tan_poly(x);
    uint n;
    float r = acc_reduce(as_type<float>(ux), n);
    float t = acc_tan_poly(r);
    float v = (n & 1u) == 0u ? t : -1.0f / t;                // tan(r + pi/2) = -1 / tan(r)
    return (as_type<uint>(x) & 0x80000000u) != 0u ? -v : v;
}

// Sine
kernel void sin_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = acc_sin(A[gid]);
    }
}

// Cosine
kernel void cos_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = acc_cos(A[gid]);
    }
}

// Tangent
kernel void tan_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = acc_tan(A[gid]);
    }
}

// Arc sine
kernel void asin_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = asin(clamp_value(A[gid], -1.0f, 1.0f));
    }
}

// Arc cosine
kernel void acos_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = acos(clamp_value(A[gid], -1.0f, 1.0f));
    }
}

// Arc tangent
kernel void atan_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = atan(A[gid]);
    }
}

// Hyperbolic sine
kernel void sinh_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = sinh(A[gid]);
    }
}

// Hyperbolic cosine
kernel void cosh_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = cosh(A[gid]);
    }
}

// Hyperbolic tangent (already defined in activations as tanh_activation)

// Inverse hyperbolic sine
kernel void asinh_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        B[gid] = log(x + sqrt(x * x + 1.0f));
    }
}

// Inverse hyperbolic cosine
kernel void acosh_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        // acosh is NaN below 1 (the CPU engine and CUDA); clamping to 1 returned 0 there. NaN passes through: x < 1
        // is false for it, and log(NaN) is NaN.
        float x = A[gid];
        B[gid] = x < 1.0f ? NAN : log(x + sqrt(x * x - 1.0f));
    }
}

// Inverse hyperbolic tangent
kernel void atanh_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        // IEEE atanh: NaN outside [-1, 1], +-Inf at +-1, NaN passed through. Clamping into the open interval
        // returned a finite ~8.3 for every |x| >= 1 instead.
        float x = A[gid];
        float ax = fabs(x);
        if (ax < 1.0f) B[gid] = 0.5f * log((1.0f + x) / (1.0f - x));
        else if (ax == 1.0f) B[gid] = x > 0.0f ? as_type<float>(0x7f800000u) : as_type<float>(0xff800000u);
        else B[gid] = as_type<float>(0x7fc00000u);
    }
}

// Floor
kernel void floor_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = floor(A[gid]);
    }
}

// Ceiling
kernel void ceil_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = ceil(A[gid]);
    }
}

// Round
kernel void round_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        B[gid] = rint(A[gid]);   // half to even, as the CPU and torch.round; round() rounds halves away from zero
    }
}

// Sign
kernel void sign_kernel(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float x = A[gid];
        B[gid] = xf_signf(x);   // 1, -1, or +0 for both zeros and NaN (the CPU engine), decided on the bits
    }
}
";

    #endregion

    #region Reduction Operations

    /// <summary>
    /// Reduction operation kernels using parallel reduction algorithm.
    /// </summary>
    public const string ReductionKernels = CommonHeader + ExactFloatKernels.Msl + @"

// Threadgroup size for reductions (should match dispatch)
constant uint REDUCTION_THREADGROUP_SIZE = 256;

// Parallel sum reduction within threadgroup
kernel void sum_reduce(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    uint group_size [[threads_per_threadgroup]])
{
    // Load data to shared memory
    float sum = 0.0f;
    for (uint i = gid; i < size; i += group_size * 256) {
        sum += input[i];
    }
    shared[lid] = sum;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel reduction in shared memory
    for (uint stride_active = group_size, stride = (group_size + 1) / 2; stride > 0; stride_active = stride, stride = (stride > 1) ? (stride + 1) / 2 : 0) {
        if (lid < stride && lid + stride < stride_active) {
            shared[lid] += shared[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // First thread writes result
    if (lid == 0) {
        output[group_id] = shared[0];
    }
}

// Parallel max reduction
kernel void max_reduce(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    uint group_size [[threads_per_threadgroup]])
{
    // Exact on the bit patterns (ExactFloatKernels): a NaN anywhere is the result, as for NumPy, PyTorch and the CPU kernels (once taken it is
    // kept, and it wins every merge below), and max() no longer flushes a subnormal. Ties keep the left operand.
    uint max_val = 0xFF800000u;
    for (uint i = gid; i < size; i += group_size * 256) {
        uint v = as_type<uint>(input[i]);
        if (xf_isnan(v)) max_val = 0xFFC00000u; else if (xf_gt(v, max_val)) max_val = v;
    }
    shared[lid] = as_type<float>(max_val);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride_active = group_size, stride = (group_size + 1) / 2; stride > 0; stride_active = stride, stride = (stride > 1) ? (stride + 1) / 2 : 0) {
        if (lid < stride && lid + stride < stride_active) {
            uint right = as_type<uint>(shared[lid + stride]);
            if (xf_isnan(right) || xf_gt(right, as_type<uint>(shared[lid]))) shared[lid] = as_type<float>(right);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0) {
        output[group_id] = shared[0];
    }
}

// Parallel min reduction
kernel void min_reduce(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    uint group_size [[threads_per_threadgroup]])
{
    // Exact as max_reduce: a NaN anywhere is the result, +inf identity.
    uint min_val = 0x7F800000u;
    for (uint i = gid; i < size; i += group_size * 256) {
        uint v = as_type<uint>(input[i]);
        if (xf_isnan(v)) min_val = 0xFFC00000u; else if (xf_lt(v, min_val)) min_val = v;
    }
    shared[lid] = as_type<float>(min_val);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride_active = group_size, stride = (group_size + 1) / 2; stride > 0; stride_active = stride, stride = (stride > 1) ? (stride + 1) / 2 : 0) {
        if (lid < stride && lid + stride < stride_active) {
            uint right = as_type<uint>(shared[lid + stride]);
            if (xf_isnan(right) || xf_lt(right, as_type<uint>(shared[lid]))) shared[lid] = as_type<float>(right);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0) {
        output[group_id] = shared[0];
    }
}

// Sum along axis (row-wise)
kernel void sum_axis(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& outer_size [[buffer(2)]],
    constant uint& reduce_size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < outer_size) {
        float sum = 0.0f;
        uint offset = gid * reduce_size;
        for (uint i = 0; i < reduce_size; i++) {
            sum += input[offset + i];
        }
        output[gid] = sum;
    }
}

// #1157: one 256-thread threadgroup per long row -- strided partial sums, then a fixed threadgroup-memory tree.
// Deterministic order. Dispatched only with exactly 256 threads per threadgroup.
kernel void sum_axis_rows(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& outer_size [[buffer(2)]],
    constant uint& reduce_size [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsz [[threads_per_threadgroup]])
{
    threadgroup float scratch[256];
    device const float* rowPtr = input + (ulong)row * (ulong)reduce_size;
    float sum = 0.0f;
    for (uint i = lid; i < reduce_size; i += lsz) sum += rowPtr[i];
    scratch[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] += scratch[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0 && row < outer_size) output[row] = scratch[0];
}

// #1157 (the CUDA #1150 split): threadgroup (chunk, row) sums chunk `chunk` of row `row` into
// partial[row * chunks + chunk]; the host reduces the partials with SumAxis. Fixed partition and order.
kernel void sum_axis_rows_split(
    device const float* input [[buffer(0)]],
    device float* partial [[buffer(1)]],
    constant uint& reduce_size [[buffer(2)]],
    constant uint& chunks [[buffer(3)]],
    constant uint& chunk_len [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 lid2 [[thread_position_in_threadgroup]],
    uint2 lsz2 [[threads_per_threadgroup]])
{
    // Metal wants the thread-position inputs all scalar or all the same vector width; the threadgroup is (256, 1, 1).
    uint lid = lid2.x, lsz = lsz2.x;
    threadgroup float scratch[256];
    uint chunk = group.x, row = group.y;
    ulong start = (ulong)chunk * (ulong)chunk_len;
    ulong stop = start + (ulong)chunk_len;
    ulong end = stop < (ulong)reduce_size ? stop : (ulong)reduce_size;
    device const float* rowPtr = input + (ulong)row * (ulong)reduce_size;
    float sum = 0.0f;
    for (ulong i = start + lid; i < end; i += lsz) sum += rowPtr[i];
    scratch[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = lsz >> 1; s > 0; s >>= 1) {
        if (lid < s) scratch[lid] += scratch[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) partial[(ulong)row * (ulong)chunks + (ulong)chunk] = scratch[0];
}

// Mean along axis
kernel void mean_axis(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& outer_size [[buffer(2)]],
    constant uint& reduce_size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < outer_size) {
        float sum = 0.0f;
        uint offset = gid * reduce_size;
        for (uint i = 0; i < reduce_size; i++) {
            sum += input[offset + i];
        }
        output[gid] = sum / float(reduce_size);
    }
}

// Variance along axis
kernel void var_axis(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& outer_size [[buffer(2)]],
    constant uint& reduce_size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < outer_size) {
        uint offset = gid * reduce_size;

        // Compute mean
        float sum = 0.0f;
        for (uint i = 0; i < reduce_size; i++) {
            sum += input[offset + i];
        }
        float mean = sum / float(reduce_size);

        // Compute variance
        float var_sum = 0.0f;
        for (uint i = 0; i < reduce_size; i++) {
            float diff = input[offset + i] - mean;
            var_sum += diff * diff;
        }
        output[gid] = var_sum / float(reduce_size);
    }
}

// Max along axis
kernel void max_axis(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& outer_size [[buffer(2)]],
    constant uint& reduce_size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < outer_size) {
        // The CPU ReduceMax scan, exact on the bits (ExactFloatKernels): from -inf, take a value only when strictly
        // greater, so the first of equal maxima (-0 before +0) is kept. A NaN anywhere in the row is the row's result.
        uint max_val = 0xFF800000u;
        uint offset = gid * reduce_size;
        for (uint i = 0; i < reduce_size; i++) {
            uint v = as_type<uint>(input[offset + i]);
            if (xf_isnan(v)) { max_val = v; break; }
            if (xf_gt(v, max_val)) max_val = v;
        }
        output[gid] = as_type<float>(max_val);
    }
}

// ArgMax along axis
kernel void argmax_axis(
    device const float* input [[buffer(0)]],
    device int* output [[buffer(1)]],
    constant uint& outer_size [[buffer(2)]],
    constant uint& reduce_size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < outer_size) {
        // The CPU arg-max scan, exact on the bits: start at the first element and move only on a strictly greater value,
        // so the first of equal maxima wins, a later NaN is skipped and a leading NaN is kept.
        int max_idx = 0;
        uint offset = gid * reduce_size;
        uint max_val = reduce_size > 0 ? as_type<uint>(input[offset]) : 0u;
        for (uint i = 1; i < reduce_size; i++) {
            uint val = as_type<uint>(input[offset + i]);
            if (xf_gt(val, max_val)) {
                max_val = val;
                max_idx = int(i);
            }
        }
        output[gid] = max_idx;
    }
}

// ArgMin along axis
kernel void argmin_axis(
    device const float* input [[buffer(0)]],
    device int* output [[buffer(1)]],
    constant uint& outer_size [[buffer(2)]],
    constant uint& reduce_size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < outer_size) {
        float min_val = INFINITY;
        int min_idx = 0;
        uint offset = gid * reduce_size;
        for (uint i = 0; i < reduce_size; i++) {
            float val = input[offset + i];
            if (val < min_val) {
                min_val = val;
                min_idx = int(i);
            }
        }
        output[gid] = min_idx;
    }
}
";

    #endregion

    #region Matrix Operations

    /// <summary>
    /// Matrix operation kernels including optimized GEMM.
    /// </summary>
    public const string MatrixKernels = CommonHeader + @"

// Tile size for matrix multiplication (adjust based on GPU)
constant uint TILE_SIZE = 16;

// Naive matrix multiplication (for small matrices)
kernel void matmul_naive(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint row = gid.y;
    uint col = gid.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (uint k = 0; k < K; k++) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// Mixed-precision GEMM: FP16 inputs, FP32 accumulator + FP32 output — the
// AMP standard (matches cuBLAS cublasGemmEx(CUDA_R_16F, COMPUTE_32F)). The
// half operands are packed two-per-32-bit-word by ConvertToFp16; reinterpreting
// the buffer as 'device const half*' indexes each half directly. Accumulating in
// float avoids the worst half-precision drift. One thread per output element.
kernel void matmul_fp16_fp32out(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint row = gid.y;
    uint col = gid.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (uint k = 0; k < K; k++) {
            sum += float(A[row * K + k]) * float(B[k * N + col]);
        }
        C[row * N + col] = sum;
    }
}

// The FP16 im2col conv's per-image GEMM (IFp16ConvBatchedGemmBackend): matmul_fp16_fp32out over N = batch * P
// columns, stored NCHW - column n = b * P + p of row i goes to C[(b * M + i) * P + p].
kernel void matmul_fp16_fp32out_nchw(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    constant uint& P [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint row = gid.y;
    uint col = gid.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (uint k = 0; k < K; k++) {
            sum += float(A[row * K + k]) * float(B[k * N + col]);
        }
        C[((col / P) * M + row) * P + col % P] = sum;
    }
}

// Generalized transposed FP16 GEMM for the fused matmul BACKWARD: C[Mo,No] = op(A) . op(B), half inputs,
// FP32 accumulate + FP32 output. transA/transB (0/1) select how each logical operand is read from storage
// with no materialized transpose: op(A) logical [Mo,Kc] -> transA==0 A[i*Kc+p], transA==1 A[p*Mo+i];
// op(B) logical [Kc,No] -> transB==0 B[p*No+j], transB==1 B[j*Kc+p]. With transA=0,transB=0 this is exactly
// matmul_fp16_fp32out. The two backward GEMMs are gradA[M,K]=gradC.B^T (transA=0,transB=1) and
// gradB[K,N]=A^T.gradC (transA=1,transB=0). FP16-output grads are produced by running into an FP32 scratch
// then ConvertToFp16 (mirrors Hgemm), so the kernel only ever writes FP32.
kernel void matmul_fp16_backward(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& Mo [[buffer(3)]],
    constant uint& No [[buffer(4)]],
    constant uint& Kc [[buffer(5)]],
    constant uint& transA [[buffer(6)]],
    constant uint& transB [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint row = gid.y;   // Mo index (i)
    uint col = gid.x;   // No index (j)
    if (row < Mo && col < No) {
        float sum = 0.0f;
        for (uint p = 0; p < Kc; p++) {
            uint ia = (transA == 0u) ? (row * Kc + p) : (p * Mo + row);
            uint ib = (transB == 0u) ? (p * No + col) : (col * Kc + p);
            sum += float(A[ia]) * float(B[ib]);
        }
        C[row * No + col] = sum;
    }
}

// FP16 CONV im2col (#1650/#638): fused im2col + FP32->FP16 in the TRANSPOSED [K,N] layout
// (K = channels*kernelH*kernelW, N = batch*outH*outW) so the conv becomes a plain NN GEMM
// out[outC,N] = weights[outC,K] . col[K,N] via matmul_fp16_fp32out (GemmFp16In32fOut) on the GPU
// matrix units — the industry conv-as-GEMM path (oneDNN/cuDNN/PyTorch). ONE THREAD PER col ELEMENT
// (N*K threads): n = t % N is the fastest-varying index so adjacent threads write adjacent col[t]
// addresses (coalesced) and the launch is fully occupied. The half output is written directly
// (MSL native half), matching the other FP16-native kernels. Index math is bit-identical to the
// CUDA/HIP im2col_kn_fp16hw kernels. The grid is 1-D over N*K (the host passes outH/outW).
kernel void im2col_kn_fp16hw(
    device const float* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& height [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& kernelH [[buffer(6)]],
    constant uint& kernelW [[buffer(7)]],
    constant uint& strideH [[buffer(8)]],
    constant uint& strideW [[buffer(9)]],
    constant uint& padH [[buffer(10)]],
    constant uint& padW [[buffer(11)]],
    constant uint& dilationH [[buffer(12)]],
    constant uint& dilationW [[buffer(13)]],
    constant uint& outH [[buffer(14)]],
    constant uint& outW [[buffer(15)]],
    uint t [[thread_position_in_grid]])
{
    uint N = batch * outH * outW;
    uint K = channels * kernelH * kernelW;
    if (t >= N * K) return;
    uint n = t % N;     // output position (fastest — coalesced)
    uint k = t / N;     // unrolled (c,kh,kw) row
    uint b = n / (outH * outW);
    uint rem = n % (outH * outW);
    uint oh = rem / outW;
    uint ow = rem % outW;
    uint kw = k % kernelW;
    uint kh = (k / kernelW) % kernelH;
    uint c  = k / (kernelW * kernelH);
    int ih = int(oh * strideH) - int(padH) + int(kh * dilationH);
    int iw = int(ow * strideW) - int(padW) + int(kw * dilationW);
    float val = 0.0f;
    if (ih >= 0 && ih < int(height) && iw >= 0 && iw < int(width)) {
        val = input[((b * channels + c) * height + uint(ih)) * width + uint(iw)];
    }
    output[t] = half(val);
}

// FP16-NATIVE elementwise / activation kernels (#558): read the activation DIRECTLY from a half buffer
// (MSL has a native half type), compute in FP32 in-register, write half — no FP32 buffer materialized,
// no convert transient. GPU counterpart of the CPU FP16-native emit.
kernel void fp16_gelu_native(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float x = float(input[i]);
    float z = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    z = clamp(z, -20.0f, 20.0f);
    output[i] = half(0.5f * x * (1.0f + tanh(z)));
}

kernel void fp16_relu_native(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    float x = float(input[i]);
    output[i] = half(x > 0.0f ? x : 0.0f);
}

// Residual add: out = a + b (same shape), half in/out, FP32 accumulate.
kernel void fp16_add_native(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* output [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    output[i] = half(float(a[i]) + float(b[i]));
}

// FP16-native row softmax over the last axis: ONE THREADGROUP PER ROW, FP32 max/sum reductions in
// threadgroup memory (stable: subtract row max), half in/out. Counterpart of the CUDA fp16_softmax_native.
kernel void fp16_softmax_native(
    device const half* input [[buffer(0)]],
    device half* output [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]],
    uint bs [[threads_per_threadgroup]])
{
    if (row >= rows) return;
    threadgroup float sdata[256];
    device const half* in = input + (uint)row * cols;
    device half* out = output + (uint)row * cols;
    float m = -3.4e38f;
    for (uint i = tid; i < cols; i += bs) m = max(m, float(in[i]));
    sdata[tid] = m; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = bs >> 1; s > 0; s >>= 1) { if (tid < s) sdata[tid] = max(sdata[tid], sdata[tid + s]); threadgroup_barrier(mem_flags::mem_threadgroup); }
    float rowmax = sdata[0]; threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint i = tid; i < cols; i += bs) sum += exp(float(in[i]) - rowmax);
    sdata[tid] = sum; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = bs >> 1; s > 0; s >>= 1) { if (tid < s) sdata[tid] += sdata[tid + s]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float inv = 1.0f / sdata[0]; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < cols; i += bs) out[i] = half(exp(float(in[i]) - rowmax) * inv);
}

// FP16-native row layernorm over the last axis with half gamma/beta: ONE THREADGROUP PER ROW, FP32
// mean/var reductions in threadgroup memory, half in/out; writes per-row FP32 mean + variance. Population
// variance (/cols), eps inside rsqrt. Counterpart of the CUDA fp16_layernorm_native.
kernel void fp16_layernorm_native(
    device const half* input [[buffer(0)]],
    device const half* gamma [[buffer(1)]],
    device const half* beta [[buffer(2)]],
    device half* output [[buffer(3)]],
    device float* meanOut [[buffer(4)]],
    device float* varOut [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    constant uint& cols [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]],
    uint bs [[threads_per_threadgroup]])
{
    if (row >= rows) return;
    threadgroup float sdata[256];
    device const half* in = input + (uint)row * cols;
    device half* out = output + (uint)row * cols;
    float s = 0.0f;
    for (uint i = tid; i < cols; i += bs) s += float(in[i]);
    sdata[tid] = s; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = bs >> 1; st > 0; st >>= 1) { if (tid < st) sdata[tid] += sdata[tid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float mean = sdata[0] / float(cols); threadgroup_barrier(mem_flags::mem_threadgroup);
    float vv = 0.0f;
    for (uint i = tid; i < cols; i += bs) { float d = float(in[i]) - mean; vv += d * d; }
    sdata[tid] = vv; threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = bs >> 1; st > 0; st >>= 1) { if (tid < st) sdata[tid] += sdata[tid + st]; threadgroup_barrier(mem_flags::mem_threadgroup); }
    float var = sdata[0] / float(cols); threadgroup_barrier(mem_flags::mem_threadgroup);
    float invstd = rsqrt(var + eps);
    if (tid == 0) { meanOut[row] = mean; varOut[row] = var; }
    for (uint i = tid; i < cols; i += bs) {
        float norm = (float(in[i]) - mean) * invstd;
        out[i] = half(norm * float(gamma[i]) + float(beta[i]));
    }
}

// Tiled matrix multiplication for better cache utilization
kernel void matmul_tiled(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    threadgroup float* tileA [[threadgroup(0)]],
    threadgroup float* tileB [[threadgroup(1)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 group_id [[threadgroup_position_in_grid]])
{
    uint row = group_id.y * TILE_SIZE + lid.y;
    uint col = group_id.x * TILE_SIZE + lid.x;

    float sum = 0.0f;

    // Loop over tiles
    uint numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    for (uint t = 0; t < numTiles; t++) {
        // Load tile of A into shared memory
        uint aRow = row;
        uint aCol = t * TILE_SIZE + lid.x;
        if (aRow < M && aCol < K) {
            tileA[lid.y * TILE_SIZE + lid.x] = A[aRow * K + aCol];
        } else {
            tileA[lid.y * TILE_SIZE + lid.x] = 0.0f;
        }

        // Load tile of B into shared memory
        uint bRow = t * TILE_SIZE + lid.y;
        uint bCol = col;
        if (bRow < K && bCol < N) {
            tileB[lid.y * TILE_SIZE + lid.x] = B[bRow * N + bCol];
        } else {
            tileB[lid.y * TILE_SIZE + lid.x] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Compute partial dot product
        for (uint k = 0; k < TILE_SIZE; k++) {
            sum += tileA[lid.y * TILE_SIZE + k] * tileB[k * TILE_SIZE + lid.x];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write result
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// C[M,N] = A[M,K] · Bᵀ where B is stored row-major as [N, K].
// Same TILE_SIZE-tiled algorithm as matmul_tiled but loads B with the
// rows-are-K index pattern so the K-axis stays the contracted dim.
kernel void matmul_tiled_transposed(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    constant uint& K [[buffer(5)]],
    threadgroup float* tileA [[threadgroup(0)]],
    threadgroup float* tileB [[threadgroup(1)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 group_id [[threadgroup_position_in_grid]])
{
    uint row = group_id.y * TILE_SIZE + lid.y;
    uint col = group_id.x * TILE_SIZE + lid.x;
    float sum = 0.0f;
    uint numTiles = (K + TILE_SIZE - 1) / TILE_SIZE;
    for (uint t = 0; t < numTiles; t++) {
        uint aRow = row;
        uint aCol = t * TILE_SIZE + lid.x;
        tileA[lid.y * TILE_SIZE + lid.x] = (aRow < M && aCol < K) ? A[aRow * K + aCol] : 0.0f;
        // B is [N, K] row-major, so B^T[K,N] reads as B[col, k] = B[col*K+k].
        // Thread (lid.y, lid.x) loads bRow = t*TILE+lid.y, bCol = col.
        uint bRow = t * TILE_SIZE + lid.y;
        uint bCol = col;
        tileB[lid.y * TILE_SIZE + lid.x] = (bRow < K && bCol < N) ? B[bCol * K + bRow] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE_SIZE; k++) {
            sum += tileA[lid.y * TILE_SIZE + k] * tileB[k * TILE_SIZE + lid.x];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

// Batched matrix multiplication
kernel void batch_matmul(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& batchCount [[buffer(3)]],
    constant uint& M [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    constant uint& K [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint batch = gid.z;
    uint row = gid.y;
    uint col = gid.x;

    if (batch < batchCount && row < M && col < N) {
        uint aOffset = batch * M * K;
        uint bOffset = batch * K * N;
        uint cOffset = batch * M * N;

        float sum = 0.0f;
        for (uint k = 0; k < K; k++) {
            sum += A[aOffset + row * K + k] * B[bOffset + k * N + col];
        }
        C[cOffset + row * N + col] = sum;
    }
}

// Matrix transpose
kernel void transpose(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint row = gid.y;
    uint col = gid.x;

    if (row < rows && col < cols) {
        output[col * rows + row] = input[row * cols + col];
    }
}

// Batched transpose
kernel void batched_transpose(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint b = gid.z;
    uint row = gid.y;
    uint col = gid.x;

    if (b < batch && row < rows && col < cols) {
        uint inOffset = b * rows * cols;
        uint outOffset = b * cols * rows;
        output[outOffset + col * rows + row] = input[inOffset + row * cols + col];
    }
}

// Matrix-vector multiplication: y = A * x
kernel void matvec(
    device const float* A [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < M) {
        float sum = 0.0f;
        for (uint j = 0; j < N; j++) {
            sum += A[gid * N + j] * x[j];
        }
        y[gid] = sum;
    }
}

// Outer product: C = a * b^T
kernel void outer_product(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& M [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint row = gid.y;
    uint col = gid.x;

    if (row < M && col < N) {
        C[row * N + col] = a[row] * b[col];
    }
}

// Dot product (partial - needs reduction to complete)
kernel void dot_product_partial(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    threadgroup float* shared [[threadgroup(0)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint group_id [[threadgroup_position_in_grid]],
    uint group_size [[threads_per_threadgroup]])
{
    float sum = 0.0f;
    for (uint i = gid; i < size; i += group_size * 256) {
        sum += A[i] * B[i];
    }
    shared[lid] = sum;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride_active = group_size, stride = (group_size + 1) / 2; stride > 0; stride_active = stride, stride = (stride > 1) ? (stride + 1) / 2 : 0) {
        if (lid < stride && lid + stride < stride_active) {
            shared[lid] += shared[lid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lid == 0) {
        output[group_id] = shared[0];
    }
}
";

    #endregion

    #region Normalization Operations

    /// <summary>
    /// Normalization layer kernels (BatchNorm, LayerNorm, etc.).
    /// </summary>
    public const string NormalizationKernels = CommonHeader + @"

// Batch normalization forward (inference mode)
kernel void batchnorm_forward_inference(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device const float* beta [[buffer(3)]],
    device const float* running_mean [[buffer(4)]],
    device const float* running_var [[buffer(5)]],
    constant float& epsilon [[buffer(6)]],
    constant uint& batch [[buffer(7)]],
    constant uint& channels [[buffer(8)]],
    constant uint& spatial_size [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * spatial_size;
    if (gid < total) {
        uint c = (gid / spatial_size) % channels;

        float mean = running_mean[c];
        float var = running_var[c];
        float inv_std = rsqrt(var + epsilon);

        float x = input[gid];
        float normalized = (x - mean) * inv_std;
        output[gid] = gamma[c] * normalized + beta[c];
    }
}

// Layer normalization forward
kernel void layernorm_forward(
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
    if (gid < batch) {
        uint offset = gid * norm_size;

        // Compute mean
        float sum = 0.0f;
        for (uint i = 0; i < norm_size; i++) {
            sum += input[offset + i];
        }
        float m = sum / float(norm_size);
        mean[gid] = m;

        // Compute variance
        float var_sum = 0.0f;
        for (uint i = 0; i < norm_size; i++) {
            float diff = input[offset + i] - m;
            var_sum += diff * diff;
        }
        float variance = var_sum / float(norm_size);
        float inv_std = rsqrt(variance + epsilon);
        rstd[gid] = inv_std;

        // Normalize and scale
        for (uint i = 0; i < norm_size; i++) {
            float normalized = (input[offset + i] - m) * inv_std;
            output[offset + i] = gamma[i] * normalized + beta[i];
        }
    }
}

// RMS normalization forward
kernel void rmsnorm_forward(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device float* rstd [[buffer(3)]],
    constant float& epsilon [[buffer(4)]],
    constant uint& batch [[buffer(5)]],
    constant uint& norm_size [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < batch) {
        uint offset = gid * norm_size;

        // Compute RMS
        float sum_sq = 0.0f;
        for (uint i = 0; i < norm_size; i++) {
            float val = input[offset + i];
            sum_sq += val * val;
        }
        float rms = sqrt(sum_sq / float(norm_size) + epsilon);
        float inv_rms = 1.0f / rms;
        rstd[gid] = inv_rms;

        // Normalize and scale
        for (uint i = 0; i < norm_size; i++) {
            output[offset + i] = input[offset + i] * inv_rms * gamma[i];
        }
    }
}

// Softmax forward (row-wise)
kernel void softmax_row(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& features [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < batch) {
        uint offset = gid * features;

        // Find max for numerical stability
        float max_val = -INFINITY;
        for (uint i = 0; i < features; i++) {
            max_val = max(max_val, input[offset + i]);
        }

        // Compute exp and sum
        float sum = 0.0f;
        for (uint i = 0; i < features; i++) {
            float exp_val = exp(input[offset + i] - max_val);
            output[offset + i] = exp_val;
            sum += exp_val;
        }

        // Normalize
        float inv_sum = 1.0f / sum;
        for (uint i = 0; i < features; i++) {
            output[offset + i] *= inv_sum;
        }
    }
}

// Softmax backward, one thread per row: gradInput = y * (g - sum_j g_j * y_j). The tuned slot's reference candidate
// (MetalBackend.SoftmaxBackwardReference) and the fallback when no generated row kernel is taken.
kernel void softmax_backward(
    device const float* gradOutput [[buffer(0)]],
    device const float* output [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& features [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= rows) return;
    uint offset = gid * features;
    float dot = 0.0f;
    for (uint i = 0; i < features; i++) {
        dot += gradOutput[offset + i] * output[offset + i];
    }
    for (uint i = 0; i < features; i++) {
        gradInput[offset + i] = output[offset + i] * (gradOutput[offset + i] - dot);
    }
}

// Log softmax forward
kernel void log_softmax_row(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& features [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < batch) {
        uint offset = gid * features;

        // Find max
        float max_val = -INFINITY;
        for (uint i = 0; i < features; i++) {
            max_val = max(max_val, input[offset + i]);
        }

        // Compute log-sum-exp
        float sum = 0.0f;
        for (uint i = 0; i < features; i++) {
            sum += exp(input[offset + i] - max_val);
        }
        float log_sum = log(sum) + max_val;

        // Compute log softmax
        for (uint i = 0; i < features; i++) {
            output[offset + i] = input[offset + i] - log_sum;
        }
    }
}

// L2 normalization
kernel void l2_normalize(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    constant float& epsilon [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < batch) {
        uint offset = gid * size;

        // Compute L2 norm
        float sum_sq = 0.0f;
        for (uint i = 0; i < size; i++) {
            float val = input[offset + i];
            sum_sq += val * val;
        }
        float inv_norm = rsqrt(sum_sq + epsilon);

        // Normalize
        for (uint i = 0; i < size; i++) {
            output[offset + i] = input[offset + i] * inv_norm;
        }
    }
}

// Dropout forward (with mask generation)
kernel void dropout_forward(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    device uchar* mask [[buffer(2)]],
    device const uint* random_state [[buffer(3)]],
    constant float& keep_prob [[buffer(4)]],
    constant float& scale [[buffer(5)]],
    constant uint& size [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        // Simple LCG random number generator
        uint state = random_state[gid % 1024] + gid;
        state = state * 1103515245u + 12345u;
        float rand_val = float(state & 0x7FFFFFFF) / float(0x7FFFFFFF);

        if (rand_val < keep_prob) {
            mask[gid] = 1;
            output[gid] = input[gid] * scale;
        } else {
            mask[gid] = 0;
            output[gid] = 0.0f;
        }
    }
}

// Dropout backward
kernel void dropout_backward(
    device const float* grad_output [[buffer(0)]],
    device const uchar* mask [[buffer(1)]],
    device float* grad_input [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        grad_input[gid] = mask[gid] ? grad_output[gid] * scale : 0.0f;
    }
}

// Embedding lookup
kernel void embedding_forward(
    device const int* indices [[buffer(0)]],
    device const float* weight [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& num_indices [[buffer(3)]],
    constant uint& embedding_dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint idx = gid.y;
    uint dim = gid.x;

    if (idx < num_indices && dim < embedding_dim) {
        int embed_idx = indices[idx];
        output[idx * embedding_dim + dim] = weight[embed_idx * embedding_dim + dim];
    }
}
";

    #endregion

    #region Convolution Operations

    /// <summary>
    /// Convolution and pooling operation kernels.
    /// </summary>
    public const string ConvolutionKernels = CommonHeader + ExactFloatKernels.Msl + @"

// Im2col transformation for efficient convolution
kernel void im2col(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& height [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& kernel_h [[buffer(6)]],
    constant uint& kernel_w [[buffer(7)]],
    constant uint& stride_h [[buffer(8)]],
    constant uint& stride_w [[buffer(9)]],
    constant uint& pad_h [[buffer(10)]],
    constant uint& pad_w [[buffer(11)]],
    constant uint& out_h [[buffer(12)]],
    constant uint& out_w [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint b = gid.z;
    uint out_idx = gid.y;
    uint col_idx = gid.x;

    if (b >= batch || out_idx >= out_h * out_w) return;

    uint kernel_size = kernel_h * kernel_w;
    if (col_idx >= channels * kernel_size) return;

    uint c = col_idx / kernel_size;
    uint k = col_idx % kernel_size;
    uint kh = k / kernel_w;
    uint kw = k % kernel_w;

    uint oh = out_idx / out_w;
    uint ow = out_idx % out_w;

    int ih = int(oh * stride_h + kh) - int(pad_h);
    int iw = int(ow * stride_w + kw) - int(pad_w);

    float val = 0.0f;
    if (ih >= 0 && ih < int(height) && iw >= 0 && iw < int(width)) {
        val = input[b * channels * height * width + c * height * width + ih * width + iw];
    }

    uint out_offset = b * (channels * kernel_size * out_h * out_w);
    output[out_offset + col_idx * out_h * out_w + out_idx] = val;
}

// Col2im for convolution backward
kernel void col2im(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& height [[buffer(4)]],
    constant uint& width [[buffer(5)]],
    constant uint& kernel_h [[buffer(6)]],
    constant uint& kernel_w [[buffer(7)]],
    constant uint& stride_h [[buffer(8)]],
    constant uint& stride_w [[buffer(9)]],
    constant uint& pad_h [[buffer(10)]],
    constant uint& pad_w [[buffer(11)]],
    constant uint& out_h [[buffer(12)]],
    constant uint& out_w [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint b = gid.z;
    uint c = gid.y;
    uint pixel = gid.x;

    if (b >= batch || c >= channels || pixel >= height * width) return;

    uint ih = pixel / width;
    uint iw = pixel % width;

    float sum = 0.0f;
    uint kernel_size = kernel_h * kernel_w;

    for (uint kh = 0; kh < kernel_h; kh++) {
        for (uint kw = 0; kw < kernel_w; kw++) {
            int oh = int(ih + pad_h - kh);
            int ow = int(iw + pad_w - kw);

            if (oh % stride_h == 0 && ow % stride_w == 0) {
                oh /= stride_h;
                ow /= stride_w;

                if (oh >= 0 && oh < int(out_h) && ow >= 0 && ow < int(out_w)) {
                    uint k = kh * kernel_w + kw;
                    uint col_idx = c * kernel_size + k;
                    uint out_idx = oh * out_w + ow;

                    uint in_offset = b * (channels * kernel_size * out_h * out_w);
                    sum += input[in_offset + col_idx * out_h * out_w + out_idx];
                }
            }
        }
    }

    output[b * channels * height * width + c * height * width + ih * width + iw] = sum;
}

// Max pooling 2D forward
kernel void maxpool2d_forward(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    device int* indices [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& channels [[buffer(4)]],
    constant uint& in_h [[buffer(5)]],
    constant uint& in_w [[buffer(6)]],
    constant uint& out_h [[buffer(7)]],
    constant uint& out_w [[buffer(8)]],
    constant uint& kernel_h [[buffer(9)]],
    constant uint& kernel_w [[buffer(10)]],
    constant uint& stride_h [[buffer(11)]],
    constant uint& stride_w [[buffer(12)]],
    constant uint& pad_h [[buffer(13)]],
    constant uint& pad_w [[buffer(14)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint b = gid.z / channels;
    uint c = gid.z % channels;
    uint oh = gid.y;
    uint ow = gid.x;

    if (b >= batch || oh >= out_h || ow >= out_w) return;

    int h_start = int(oh * stride_h) - int(pad_h);
    int w_start = int(ow * stride_w) - int(pad_w);
    int h_end = min(h_start + int(kernel_h), int(in_h));
    int w_end = min(w_start + int(kernel_w), int(in_w));
    h_start = max(h_start, 0);
    w_start = max(w_start, 0);

    // The CPU max-pool rule on the bits: the first in-bounds cell, then only a strictly greater one.
    uint max_bits = 0xFF800000u;
    bool have = false;
    int max_idx = 0;
    uint input_offset = b * channels * in_h * in_w + c * in_h * in_w;

    for (int h = h_start; h < h_end; h++) {
        for (int w = w_start; w < w_end; w++) {
            uint val = as_type<uint>(input[input_offset + h * in_w + w]);
            if (!have || xf_gt(val, max_bits)) {
                max_bits = val;
                max_idx = h * in_w + w;
                have = true;
            }
        }
    }

    uint out_idx = b * channels * out_h * out_w + c * out_h * out_w + oh * out_w + ow;
    output[out_idx] = as_type<float>(max_bits);
    indices[out_idx] = max_idx;
}

// Average pooling 2D forward
kernel void avgpool2d_forward(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& in_h [[buffer(4)]],
    constant uint& in_w [[buffer(5)]],
    constant uint& out_h [[buffer(6)]],
    constant uint& out_w [[buffer(7)]],
    constant uint& kernel_h [[buffer(8)]],
    constant uint& kernel_w [[buffer(9)]],
    constant uint& stride_h [[buffer(10)]],
    constant uint& stride_w [[buffer(11)]],
    constant uint& pad_h [[buffer(12)]],
    constant uint& pad_w [[buffer(13)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint b = gid.z / channels;
    uint c = gid.z % channels;
    uint oh = gid.y;
    uint ow = gid.x;

    if (b >= batch || oh >= out_h || ow >= out_w) return;

    int h_start = int(oh * stride_h) - int(pad_h);
    int w_start = int(ow * stride_w) - int(pad_w);
    int h_end = min(h_start + int(kernel_h), int(in_h) + int(pad_h));
    int w_end = min(w_start + int(kernel_w), int(in_w) + int(pad_w));
    int pool_size = (h_end - h_start) * (w_end - w_start);
    h_start = max(h_start, 0);
    w_start = max(w_start, 0);
    h_end = min(h_end, int(in_h));
    w_end = min(w_end, int(in_w));

    float sum = 0.0f;
    uint input_offset = b * channels * in_h * in_w + c * in_h * in_w;

    for (int h = h_start; h < h_end; h++) {
        for (int w = w_start; w < w_end; w++) {
            sum += input[input_offset + h * in_w + w];
        }
    }

    uint out_idx = b * channels * out_h * out_w + c * out_h * out_w + oh * out_w + ow;
    output[out_idx] = sum / float(pool_size);
}

// Global average pooling
kernel void global_avgpool(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batch [[buffer(2)]],
    constant uint& channels [[buffer(3)]],
    constant uint& spatial_size [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint b = gid.y;
    uint c = gid.x;

    if (b >= batch || c >= channels) return;

    uint offset = b * channels * spatial_size + c * spatial_size;
    float sum = 0.0f;
    for (uint i = 0; i < spatial_size; i++) {
        sum += input[offset + i];
    }
    output[b * channels + c] = sum / float(spatial_size);
}

// Transposed 2D convolution (gather form): one thread per output element, accumulating over the input
// positions that scatter into it. Mirrors the verified OpenCL/CUDA conv_transpose2d math. Output-pad
// rows/cols naturally compute 0 (no valid input maps to them) because outHeight/outWidth already encode the
// output padding, so outputPadH/outputPadW are accepted for cross-backend signature parity (OpenCL/CUDA/HIP
// declare them as the final two parameters) but need no special handling in the gather body.
// weights layout: [inChannels, outChannels, kH, kW].
kernel void conv_transpose2d(
    device const float* inp [[buffer(0)]],
    device const float* wgt [[buffer(1)]],
    device float* outp [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& inChannels [[buffer(4)]],
    constant uint& inHeight [[buffer(5)]],
    constant uint& inWidth [[buffer(6)]],
    constant uint& outChannels [[buffer(7)]],
    constant uint& outHeight [[buffer(8)]],
    constant uint& outWidth [[buffer(9)]],
    constant uint& kernelH [[buffer(10)]],
    constant uint& kernelW [[buffer(11)]],
    constant uint& strideH [[buffer(12)]],
    constant uint& strideW [[buffer(13)]],
    constant uint& padH [[buffer(14)]],
    constant uint& padW [[buffer(15)]],
    constant uint& outputPadH [[buffer(16)]],
    constant uint& outputPadW [[buffer(17)]],
    uint gid [[thread_position_in_grid]])
{
    (void)outputPadH; (void)outputPadW;
    uint total = batch * outChannels * outHeight * outWidth;
    if (gid >= total) return;
    uint idx = gid;
    uint ow = idx % outWidth;
    uint t = idx / outWidth;
    uint oh = t % outHeight;
    t = t / outHeight;
    uint oc = t % outChannels;
    uint b = t / outChannels;
    float sum = 0.0f;
    for (uint ic = 0; ic < inChannels; ic++) {
        for (uint kh = 0; kh < kernelH; kh++) {
            for (uint kw = 0; kw < kernelW; kw++) {
                int ihBase = int(oh + padH) - int(kh);
                int iwBase = int(ow + padW) - int(kw);
                if ((ihBase % int(strideH)) == 0 && (iwBase % int(strideW)) == 0) {
                    int ih = ihBase / int(strideH);
                    int iw = iwBase / int(strideW);
                    if (ih >= 0 && ih < int(inHeight) && iw >= 0 && iw < int(inWidth)) {
                        float inVal = inp[((b * inChannels + ic) * inHeight + uint(ih)) * inWidth + uint(iw)];
                        float wVal = wgt[((ic * outChannels + oc) * kernelH + kh) * kernelW + kw];
                        sum += inVal * wVal;
                    }
                }
            }
        }
    }
    outp[((b * outChannels + oc) * outHeight + oh) * outWidth + ow] = sum;
}

// ---- Pooling (issue #646): all gather-form (one thread per output element; backwards scan covering outputs so
// no atomics / zero-init are needed). Ported from the verified OpenCL pooling kernels. ----
kernel void avgpool2d(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& channels [[buffer(3)]],
    constant uint& inHeight [[buffer(4)]], constant uint& inWidth [[buffer(5)]],
    constant uint& outHeight [[buffer(6)]], constant uint& outWidth [[buffer(7)]],
    constant uint& kernelH [[buffer(8)]], constant uint& kernelW [[buffer(9)]],
    constant uint& strideH [[buffer(10)]], constant uint& strideW [[buffer(11)]],
    constant uint& padH [[buffer(12)]], constant uint& padW [[buffer(13)]],
    constant uint& countIncludePad [[buffer(14)]], uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * outHeight * outWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int ow = idx % int(outWidth); int t = idx / int(outWidth);
    int oh = t % int(outHeight); t = t / int(outHeight);
    int c = t % int(channels); int b = t / int(channels);
    float sum = 0.0f; int count = 0;
    for (int kh = 0; kh < int(kernelH); kh++) for (int kw = 0; kw < int(kernelW); kw++) {
        int ih = oh * int(strideH) - int(padH) + kh;
        int iw = ow * int(strideW) - int(padW) + kw;
        if (ih >= 0 && ih < int(inHeight) && iw >= 0 && iw < int(inWidth)) {
            sum += inp[((b * int(channels) + c) * int(inHeight) + ih) * int(inWidth) + iw]; count++;
        } else if (countIncludePad != 0u) { count++; }
    }
    int divisor = (countIncludePad != 0u) ? int(kernelH * kernelW) : max(count, 1);
    outp[((b * int(channels) + c) * int(outHeight) + oh) * int(outWidth) + ow] = sum / float(divisor);
}

kernel void avgpool2d_backward(
    device const float* gradOutput [[buffer(0)]], device float* gradInput [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& channels [[buffer(3)]],
    constant uint& inHeight [[buffer(4)]], constant uint& inWidth [[buffer(5)]],
    constant uint& outHeight [[buffer(6)]], constant uint& outWidth [[buffer(7)]],
    constant uint& kernelH [[buffer(8)]], constant uint& kernelW [[buffer(9)]],
    constant uint& strideH [[buffer(10)]], constant uint& strideW [[buffer(11)]],
    constant uint& padH [[buffer(12)]], constant uint& padW [[buffer(13)]],
    constant uint& countIncludePad [[buffer(14)]], uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * inHeight * inWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int iw = idx % int(inWidth); int t = idx / int(inWidth);
    int ih = t % int(inHeight); t = t / int(inHeight);
    int c = t % int(channels); int b = t / int(channels);
    float sum = 0.0f;
    for (int oh = 0; oh < int(outHeight); oh++) for (int ow = 0; ow < int(outWidth); ow++) {
        int hStart = oh * int(strideH) - int(padH); int wStart = ow * int(strideW) - int(padW);
        int hEnd = hStart + int(kernelH); int wEnd = wStart + int(kernelW);
        if (ih >= hStart && ih < hEnd && iw >= wStart && iw < wEnd) {
            int poolSize;
            if (countIncludePad != 0u) poolSize = int(kernelH * kernelW);
            else { int hs = max(hStart,0); int he = min(hEnd,int(inHeight)); int ws = max(wStart,0); int we = min(wEnd,int(inWidth)); poolSize = (he-hs)*(we-ws); }
            sum += gradOutput[((b * int(channels) + c) * int(outHeight) + oh) * int(outWidth) + ow] / float(max(poolSize,1));
        }
    }
    gradInput[((b * int(channels) + c) * int(inHeight) + ih) * int(inWidth) + iw] = sum;
}

kernel void maxpool2d(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]], device int* indices [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& channels [[buffer(4)]],
    constant uint& inHeight [[buffer(5)]], constant uint& inWidth [[buffer(6)]],
    constant uint& outHeight [[buffer(7)]], constant uint& outWidth [[buffer(8)]],
    constant uint& kernelH [[buffer(9)]], constant uint& kernelW [[buffer(10)]],
    constant uint& strideH [[buffer(11)]], constant uint& strideW [[buffer(12)]],
    constant uint& padH [[buffer(13)]], constant uint& padW [[buffer(14)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * outHeight * outWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int ow = idx % int(outWidth); int t = idx / int(outWidth);
    int oh = t % int(outHeight); t = t / int(outHeight);
    int c = t % int(channels); int b = t / int(channels);
    // The CPU max-pool rule on the bits: the first in-bounds cell, then only a strictly greater one (-FLT_MAX seed
    // answered -FLT_MAX for a -inf window; float compares flush subnormals under fast math).
    uint maxBits = 0xFF800000u; bool have = false; int maxIdx = 0;
    for (int kh = 0; kh < int(kernelH); kh++) for (int kw = 0; kw < int(kernelW); kw++) {
        int ih = oh * int(strideH) - int(padH) + kh; int iw = ow * int(strideW) - int(padW) + kw;
        if (ih >= 0 && ih < int(inHeight) && iw >= 0 && iw < int(inWidth)) {
            uint v = as_type<uint>(inp[((b * int(channels) + c) * int(inHeight) + ih) * int(inWidth) + iw]);
            if (!have || xf_gt(v, maxBits)) { maxBits = v; maxIdx = ih * int(inWidth) + iw; have = true; }
        }
    }
    int oIdx = ((b * int(channels) + c) * int(outHeight) + oh) * int(outWidth) + ow;
    outp[oIdx] = as_type<float>(maxBits); indices[oIdx] = maxIdx;
}

kernel void maxpool2d_backward(
    device const float* gradOutput [[buffer(0)]], device const int* indices [[buffer(1)]], device float* gradInput [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& channels [[buffer(4)]],
    constant uint& inHeight [[buffer(5)]], constant uint& inWidth [[buffer(6)]],
    constant uint& outHeight [[buffer(7)]], constant uint& outWidth [[buffer(8)]],
    constant uint& kernelH [[buffer(9)]], constant uint& kernelW [[buffer(10)]],
    constant uint& strideH [[buffer(11)]], constant uint& strideW [[buffer(12)]],
    constant uint& padH [[buffer(13)]], constant uint& padW [[buffer(14)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * inHeight * inWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int iw = idx % int(inWidth); int t = idx / int(inWidth);
    int ih = t % int(inHeight); t = t / int(inHeight);
    int c = t % int(channels); int b = t / int(channels);
    int myFlat = ih * int(inWidth) + iw;
    float sum = 0.0f;
    for (int oh = 0; oh < int(outHeight); oh++) for (int ow = 0; ow < int(outWidth); ow++) {
        int hStart = oh * int(strideH) - int(padH); int wStart = ow * int(strideW) - int(padW);
        if (ih >= hStart && ih < hStart + int(kernelH) && iw >= wStart && iw < wStart + int(kernelW)) {
            int oIdx = ((b * int(channels) + c) * int(outHeight) + oh) * int(outWidth) + ow;
            if (indices[oIdx] == myFlat) sum += gradOutput[oIdx];
        }
    }
    gradInput[idx] = sum;
}

kernel void global_avgpool2d(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& channels [[buffer(3)]],
    constant uint& height [[buffer(4)]], constant uint& width [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels;
    if (gid >= total) return;
    int idx = int(gid); int c = idx % int(channels); int b = idx / int(channels);
    float sum = 0.0f; int sp = int(height * width);
    for (int i = 0; i < sp; i++) sum += inp[(b * int(channels) + c) * sp + i];
    outp[b * int(channels) + c] = sum / float(sp);
}

kernel void global_avgpool2d_backward(
    device const float* gradOutput [[buffer(0)]], device float* gradInput [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& channels [[buffer(3)]],
    constant uint& height [[buffer(4)]], constant uint& width [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int sp = int(height * width); uint total = batch * channels * uint(sp);
    if (gid >= total) return;
    int idx = int(gid); int c = (idx / sp) % int(channels); int b = idx / (int(channels) * sp);
    gradInput[idx] = gradOutput[b * int(channels) + c] / float(sp);
}

kernel void global_maxpool2d_noidx(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& channels [[buffer(3)]],
    constant uint& height [[buffer(4)]], constant uint& width [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels;
    if (gid >= total) return;
    int idx = int(gid); int c = idx % int(channels); int b = idx / int(channels);
    // The first cell, then only a strictly greater one, on the bits (the CPU GlobalMaxPool2D).
    int sp = int(height * width);
    uint m = sp > 0 ? as_type<uint>(inp[(b * int(channels) + c) * sp]) : 0xFF800000u;
    for (int i = 1; i < sp; i++) { uint v = as_type<uint>(inp[(b * int(channels) + c) * sp + i]); if (xf_gt(v, m)) m = v; }
    outp[b * int(channels) + c] = as_type<float>(m);
}

kernel void global_maxpool2d(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]], device int* indices [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& channels [[buffer(4)]],
    constant uint& height [[buffer(5)]], constant uint& width [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels;
    if (gid >= total) return;
    int idx = int(gid); int c = idx % int(channels); int b = idx / int(channels);
    int mi = 0; int sp = int(height * width);
    uint m = sp > 0 ? as_type<uint>(inp[(b * int(channels) + c) * sp]) : 0xFF800000u;
    for (int i = 1; i < sp; i++) { uint v = as_type<uint>(inp[(b * int(channels) + c) * sp + i]); if (xf_gt(v, m)) { m = v; mi = i; } }
    outp[b * int(channels) + c] = as_type<float>(m); indices[b * int(channels) + c] = mi;
}

kernel void global_maxpool2d_backward(
    device const float* gradOutput [[buffer(0)]], device const int* indices [[buffer(1)]], device float* gradInput [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& channels [[buffer(4)]],
    constant uint& height [[buffer(5)]], constant uint& width [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    int sp = int(height * width); uint total = batch * channels * uint(sp);
    if (gid >= total) return;
    int idx = int(gid); int pos = idx % sp; int bc = idx / sp;
    gradInput[idx] = (indices[bc] == pos) ? gradOutput[bc] : 0.0f;
}

kernel void adaptive_avgpool2d(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& channels [[buffer(3)]],
    constant uint& inHeight [[buffer(4)]], constant uint& inWidth [[buffer(5)]],
    constant uint& outHeight [[buffer(6)]], constant uint& outWidth [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * outHeight * outWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int ow = idx % int(outWidth); int t = idx / int(outWidth);
    int oh = t % int(outHeight); t = t / int(outHeight);
    int c = t % int(channels); int b = t / int(channels);
    int hS = (oh * int(inHeight)) / int(outHeight); int hE = ((oh + 1) * int(inHeight)) / int(outHeight);
    int wS = (ow * int(inWidth)) / int(outWidth); int wE = ((ow + 1) * int(inWidth)) / int(outWidth);
    float sum = 0.0f; int count = 0;
    for (int ih = hS; ih < hE; ih++) for (int iw = wS; iw < wE; iw++) { sum += inp[((b * int(channels) + c) * int(inHeight) + ih) * int(inWidth) + iw]; count++; }
    outp[((b * int(channels) + c) * int(outHeight) + oh) * int(outWidth) + ow] = sum / float(max(count, 1));
}

kernel void maxpool3d(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]], device int* indices [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& channels [[buffer(4)]],
    constant uint& inDepth [[buffer(5)]], constant uint& inHeight [[buffer(6)]], constant uint& inWidth [[buffer(7)]],
    constant uint& outDepth [[buffer(8)]], constant uint& outHeight [[buffer(9)]], constant uint& outWidth [[buffer(10)]],
    constant uint& kernelD [[buffer(11)]], constant uint& kernelH [[buffer(12)]], constant uint& kernelW [[buffer(13)]],
    constant uint& strideD [[buffer(14)]], constant uint& strideH [[buffer(15)]], constant uint& strideW [[buffer(16)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * outDepth * outHeight * outWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int ow = idx % int(outWidth); int t = idx / int(outWidth);
    int oh = t % int(outHeight); t = t / int(outHeight);
    int od = t % int(outDepth); t = t / int(outDepth);
    int c = t % int(channels); int b = t / int(channels);
    uint m = 0xFF800000u; bool have = false; int mi = 0;   // first in-bounds cell, then strictly greater, on the bits
    for (int kd = 0; kd < int(kernelD); kd++) { int id = od * int(strideD) + kd; if (id >= int(inDepth)) continue;
      for (int kh = 0; kh < int(kernelH); kh++) { int ih = oh * int(strideH) + kh; if (ih >= int(inHeight)) continue;
        for (int kw = 0; kw < int(kernelW); kw++) { int iw = ow * int(strideW) + kw; if (iw >= int(inWidth)) continue;
            uint v = as_type<uint>(inp[((b * int(channels) + c) * int(inDepth) + id) * int(inHeight) * int(inWidth) + ih * int(inWidth) + iw]);
            if (!have || xf_gt(v, m)) { m = v; mi = id * int(inHeight) * int(inWidth) + ih * int(inWidth) + iw; have = true; }
        } } }
    int oIdx = ((b * int(channels) + c) * int(outDepth) + od) * int(outHeight) * int(outWidth) + oh * int(outWidth) + ow;
    outp[oIdx] = as_type<float>(m); indices[oIdx] = mi;
}

kernel void maxpool3d_backward(
    device const float* gradOutput [[buffer(0)]], device const int* indices [[buffer(1)]], device float* gradInput [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& channels [[buffer(4)]],
    constant uint& inDepth [[buffer(5)]], constant uint& inHeight [[buffer(6)]], constant uint& inWidth [[buffer(7)]],
    constant uint& outDepth [[buffer(8)]], constant uint& outHeight [[buffer(9)]], constant uint& outWidth [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * inDepth * inHeight * inWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int iw = idx % int(inWidth); int t = idx / int(inWidth);
    int ih = t % int(inHeight); t = t / int(inHeight);
    int id = t % int(inDepth); t = t / int(inDepth);
    int c = t % int(channels); int b = t / int(channels);
    int myFlat = id * int(inHeight) * int(inWidth) + ih * int(inWidth) + iw;
    int outSp = int(outDepth) * int(outHeight) * int(outWidth);
    float sum = 0.0f;
    for (int o = 0; o < outSp; o++) {
        int oIdx = (b * int(channels) + c) * outSp + o;
        if (indices[oIdx] == myFlat) sum += gradOutput[oIdx];
    }
    gradInput[idx] = sum;
}

// ---- Conv family (issue #646): gather-form ports of the verified OpenCL kernels. ----
// The convolution's epilogue: epi bit 0 adds bias[oc], bit 1 applies ReLU (r < 0 is false for NaN, which passes).
kernel void conv2d_direct(
    device const float* inp [[buffer(0)]], device const float* wgt [[buffer(1)]], device float* outp [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant uint& batch [[buffer(4)]], constant uint& inChannels [[buffer(5)]],
    constant uint& inHeight [[buffer(6)]], constant uint& inWidth [[buffer(7)]],
    constant uint& outChannels [[buffer(8)]], constant uint& outHeight [[buffer(9)]], constant uint& outWidth [[buffer(10)]],
    constant uint& kernelH [[buffer(11)]], constant uint& kernelW [[buffer(12)]],
    constant uint& strideH [[buffer(13)]], constant uint& strideW [[buffer(14)]],
    constant uint& padH [[buffer(15)]], constant uint& padW [[buffer(16)]],
    constant uint& dilationH [[buffer(17)]], constant uint& dilationW [[buffer(18)]],
    constant uint& epi [[buffer(19)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * outChannels * outHeight * outWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int ow = idx % int(outWidth); int t = idx / int(outWidth);
    int oh = t % int(outHeight); t = t / int(outHeight);
    int oc = t % int(outChannels); int b = t / int(outChannels);
    float sum = 0.0f;
    for (int ic = 0; ic < int(inChannels); ic++)
      for (int kh = 0; kh < int(kernelH); kh++)
        for (int kw = 0; kw < int(kernelW); kw++) {
            int ih = oh * int(strideH) - int(padH) + kh * int(dilationH);
            int iw = ow * int(strideW) - int(padW) + kw * int(dilationW);
            if (ih >= 0 && ih < int(inHeight) && iw >= 0 && iw < int(inWidth))
                sum += inp[((b * int(inChannels) + ic) * int(inHeight) + ih) * int(inWidth) + iw]
                     * wgt[((oc * int(inChannels) + ic) * int(kernelH) + kh) * int(kernelW) + kw];
        }
    float r = sum;
    if ((epi & 1u) != 0u) r += bias[oc];
    if ((epi & 2u) != 0u) r = (as_type<int>(r) & 0x7fffffff) > 0x7f800000 ? r : (r > 0.0f ? r : 0.0f);
    outp[((b * int(outChannels) + oc) * int(outHeight) + oh) * int(outWidth) + ow] = r;
}

kernel void conv2d_backward_input(
    device const float* gradOutput [[buffer(0)]], device const float* wgt [[buffer(1)]], device float* gradInput [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& inChannels [[buffer(4)]],
    constant uint& inHeight [[buffer(5)]], constant uint& inWidth [[buffer(6)]],
    constant uint& outChannels [[buffer(7)]], constant uint& outHeight [[buffer(8)]], constant uint& outWidth [[buffer(9)]],
    constant uint& kernelH [[buffer(10)]], constant uint& kernelW [[buffer(11)]],
    constant uint& strideH [[buffer(12)]], constant uint& strideW [[buffer(13)]],
    constant uint& padH [[buffer(14)]], constant uint& padW [[buffer(15)]],
    constant uint& dilationH [[buffer(16)]], constant uint& dilationW [[buffer(17)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * inChannels * inHeight * inWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int iw = idx % int(inWidth); int t = idx / int(inWidth);
    int ih = t % int(inHeight); t = t / int(inHeight);
    int ic = t % int(inChannels); int b = t / int(inChannels);
    float sum = 0.0f;
    for (int oc = 0; oc < int(outChannels); oc++)
      for (int kh = 0; kh < int(kernelH); kh++)
        for (int kw = 0; kw < int(kernelW); kw++) {
            int ohb = ih + int(padH) - kh * int(dilationH);
            int owb = iw + int(padW) - kw * int(dilationW);
            if ((ohb % int(strideH)) == 0 && (owb % int(strideW)) == 0) {
                int oh = ohb / int(strideH); int ow = owb / int(strideW);
                if (oh >= 0 && oh < int(outHeight) && ow >= 0 && ow < int(outWidth))
                    sum += gradOutput[((b * int(outChannels) + oc) * int(outHeight) + oh) * int(outWidth) + ow]
                         * wgt[((oc * int(inChannels) + ic) * int(kernelH) + kh) * int(kernelW) + kw];
            }
        }
    gradInput[((b * int(inChannels) + ic) * int(inHeight) + ih) * int(inWidth) + iw] = sum;
}

kernel void conv2d_backward_weights(
    device const float* inp [[buffer(0)]], device const float* gradOutput [[buffer(1)]], device float* gradKernel [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& inChannels [[buffer(4)]],
    constant uint& inHeight [[buffer(5)]], constant uint& inWidth [[buffer(6)]],
    constant uint& outChannels [[buffer(7)]], constant uint& outHeight [[buffer(8)]], constant uint& outWidth [[buffer(9)]],
    constant uint& kernelH [[buffer(10)]], constant uint& kernelW [[buffer(11)]],
    constant uint& strideH [[buffer(12)]], constant uint& strideW [[buffer(13)]],
    constant uint& padH [[buffer(14)]], constant uint& padW [[buffer(15)]],
    constant uint& dilationH [[buffer(16)]], constant uint& dilationW [[buffer(17)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = outChannels * inChannels * kernelH * kernelW;
    if (gid >= total) return;
    int idx = int(gid);
    int kw = idx % int(kernelW); int t = idx / int(kernelW);
    int kh = t % int(kernelH); t = t / int(kernelH);
    int ic = t % int(inChannels); int oc = t / int(inChannels);
    float sum = 0.0f;
    for (int b = 0; b < int(batch); b++)
      for (int oh = 0; oh < int(outHeight); oh++)
        for (int ow = 0; ow < int(outWidth); ow++) {
            int ih = oh * int(strideH) - int(padH) + kh * int(dilationH);
            int iw = ow * int(strideW) - int(padW) + kw * int(dilationW);
            if (ih >= 0 && ih < int(inHeight) && iw >= 0 && iw < int(inWidth))
                sum += inp[((b * int(inChannels) + ic) * int(inHeight) + ih) * int(inWidth) + iw]
                     * gradOutput[((b * int(outChannels) + oc) * int(outHeight) + oh) * int(outWidth) + ow];
        }
    gradKernel[((oc * int(inChannels) + ic) * int(kernelH) + kh) * int(kernelW) + kw] = sum;
}

kernel void depthwise_conv2d(
    device const float* inp [[buffer(0)]], device const float* wgt [[buffer(1)]], device float* outp [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& channels [[buffer(4)]],
    constant uint& inHeight [[buffer(5)]], constant uint& inWidth [[buffer(6)]],
    constant uint& outHeight [[buffer(7)]], constant uint& outWidth [[buffer(8)]],
    constant uint& kernelH [[buffer(9)]], constant uint& kernelW [[buffer(10)]],
    constant uint& strideH [[buffer(11)]], constant uint& strideW [[buffer(12)]],
    constant uint& padH [[buffer(13)]], constant uint& padW [[buffer(14)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * outHeight * outWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int ow = idx % int(outWidth); int t = idx / int(outWidth);
    int oh = t % int(outHeight); t = t / int(outHeight);
    int c = t % int(channels); int b = t / int(channels);
    float sum = 0.0f;
    for (int kh = 0; kh < int(kernelH); kh++)
      for (int kw = 0; kw < int(kernelW); kw++) {
          int ih = oh * int(strideH) - int(padH) + kh; int iw = ow * int(strideW) - int(padW) + kw;
          if (ih >= 0 && ih < int(inHeight) && iw >= 0 && iw < int(inWidth))
              sum += inp[((b * int(channels) + c) * int(inHeight) + ih) * int(inWidth) + iw]
                   * wgt[(c * int(kernelH) + kh) * int(kernelW) + kw];
      }
    outp[((b * int(channels) + c) * int(outHeight) + oh) * int(outWidth) + ow] = sum;
}

// Transposed conv backward input — matches the Metal CPU reference (gather per input, full out dims,
// kernel layout [inChannels, outChannels, kH, kW]).
kernel void conv_transpose2d_backward_input(
    device const float* gradOutput [[buffer(0)]], device const float* wgt [[buffer(1)]], device float* gradInput [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& inChannels [[buffer(4)]],
    constant uint& inHeight [[buffer(5)]], constant uint& inWidth [[buffer(6)]],
    constant uint& outChannels [[buffer(7)]], constant uint& outHeight [[buffer(8)]], constant uint& outWidth [[buffer(9)]],
    constant uint& kernelH [[buffer(10)]], constant uint& kernelW [[buffer(11)]],
    constant uint& strideH [[buffer(12)]], constant uint& strideW [[buffer(13)]],
    constant uint& padH [[buffer(14)]], constant uint& padW [[buffer(15)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * inChannels * inHeight * inWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int iw = idx % int(inWidth); int t = idx / int(inWidth);
    int ih = t % int(inHeight); t = t / int(inHeight);
    int ic = t % int(inChannels); int b = t / int(inChannels);
    float sum = 0.0f;
    for (int oc = 0; oc < int(outChannels); oc++)
      for (int kh = 0; kh < int(kernelH); kh++)
        for (int kw = 0; kw < int(kernelW); kw++) {
            int oh = ih * int(strideH) - int(padH) + kh; int ow = iw * int(strideW) - int(padW) + kw;
            if (oh >= 0 && oh < int(outHeight) && ow >= 0 && ow < int(outWidth))
                sum += gradOutput[((b * int(outChannels) + oc) * int(outHeight) + oh) * int(outWidth) + ow]
                     * wgt[((ic * int(outChannels) + oc) * int(kernelH) + kh) * int(kernelW) + kw];
        }
    gradInput[((b * int(inChannels) + ic) * int(inHeight) + ih) * int(inWidth) + iw] = sum;
}

// Transposed conv backward weights — matches the Metal CPU reference (full out dims; layout [inC,outC,kH,kW]).
kernel void conv_transpose2d_backward_weights(
    device const float* inp [[buffer(0)]], device const float* gradOutput [[buffer(1)]], device float* gradWeights [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& inChannels [[buffer(4)]],
    constant uint& inHeight [[buffer(5)]], constant uint& inWidth [[buffer(6)]],
    constant uint& outChannels [[buffer(7)]], constant uint& outHeight [[buffer(8)]], constant uint& outWidth [[buffer(9)]],
    constant uint& kernelH [[buffer(10)]], constant uint& kernelW [[buffer(11)]],
    constant uint& strideH [[buffer(12)]], constant uint& strideW [[buffer(13)]],
    constant uint& padH [[buffer(14)]], constant uint& padW [[buffer(15)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = inChannels * outChannels * kernelH * kernelW;
    if (gid >= total) return;
    int idx = int(gid);
    int kw = idx % int(kernelW); int t = idx / int(kernelW);
    int kh = t % int(kernelH); t = t / int(kernelH);
    int oc = t % int(outChannels); int ic = t / int(outChannels);
    float sum = 0.0f;
    for (int b = 0; b < int(batch); b++)
      for (int ih = 0; ih < int(inHeight); ih++)
        for (int iw = 0; iw < int(inWidth); iw++) {
            int oh = ih * int(strideH) - int(padH) + kh; int ow = iw * int(strideW) - int(padW) + kw;
            if (oh >= 0 && oh < int(outHeight) && ow >= 0 && ow < int(outWidth))
                sum += inp[((b * int(inChannels) + ic) * int(inHeight) + ih) * int(inWidth) + iw]
                     * gradOutput[((b * int(outChannels) + oc) * int(outHeight) + oh) * int(outWidth) + ow];
        }
    gradWeights[idx] = sum;
}

kernel void conv3d_direct(
    device const float* inp [[buffer(0)]], device const float* wgt [[buffer(1)]], device float* outp [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& inChannels [[buffer(4)]],
    constant uint& inDepth [[buffer(5)]], constant uint& inHeight [[buffer(6)]], constant uint& inWidth [[buffer(7)]],
    constant uint& outChannels [[buffer(8)]], constant uint& outDepth [[buffer(9)]], constant uint& outHeight [[buffer(10)]], constant uint& outWidth [[buffer(11)]],
    constant uint& kernelD [[buffer(12)]], constant uint& kernelH [[buffer(13)]], constant uint& kernelW [[buffer(14)]],
    constant uint& strideD [[buffer(15)]], constant uint& strideH [[buffer(16)]], constant uint& strideW [[buffer(17)]],
    constant uint& padD [[buffer(18)]], constant uint& padH [[buffer(19)]], constant uint& padW [[buffer(20)]],
    constant uint& dilationD [[buffer(21)]], constant uint& dilationH [[buffer(22)]], constant uint& dilationW [[buffer(23)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * outChannels * outDepth * outHeight * outWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int ow = idx % int(outWidth); int t = idx / int(outWidth);
    int oh = t % int(outHeight); t = t / int(outHeight);
    int od = t % int(outDepth); t = t / int(outDepth);
    int oc = t % int(outChannels); int b = t / int(outChannels);
    float sum = 0.0f;
    for (int ic = 0; ic < int(inChannels); ic++)
      for (int kd = 0; kd < int(kernelD); kd++)
        for (int kh = 0; kh < int(kernelH); kh++)
          for (int kw = 0; kw < int(kernelW); kw++) {
              int id = od * int(strideD) - int(padD) + kd * int(dilationD);
              int ih = oh * int(strideH) - int(padH) + kh * int(dilationH);
              int iw = ow * int(strideW) - int(padW) + kw * int(dilationW);
              if (id >= 0 && id < int(inDepth) && ih >= 0 && ih < int(inHeight) && iw >= 0 && iw < int(inWidth))
                  sum += inp[(((b * int(inChannels) + ic) * int(inDepth) + id) * int(inHeight) + ih) * int(inWidth) + iw]
                       * wgt[(((oc * int(inChannels) + ic) * int(kernelD) + kd) * int(kernelH) + kh) * int(kernelW) + kw];
          }
    outp[(((b * int(outChannels) + oc) * int(outDepth) + od) * int(outHeight) + oh) * int(outWidth) + ow] = sum;
}

// Unfold (Metal column layout [b, (c*kH+ki)*kW+kj, outH*outW], no dilation) — one thread per column element.
kernel void unfold(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& channels [[buffer(3)]],
    constant uint& height [[buffer(4)]], constant uint& width [[buffer(5)]],
    constant uint& kernelH [[buffer(6)]], constant uint& kernelW [[buffer(7)]],
    constant uint& strideH [[buffer(8)]], constant uint& strideW [[buffer(9)]],
    constant uint& padH [[buffer(10)]], constant uint& padW [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    int outH = (int(height) + 2 * int(padH) - int(kernelH)) / int(strideH) + 1;
    int outW = (int(width) + 2 * int(padW) - int(kernelW)) / int(strideW) + 1;
    int colLen = outH * outW; int colCh = int(channels) * int(kernelH) * int(kernelW);
    uint total = batch * uint(colCh) * uint(colLen);
    if (gid >= total) return;
    int idx = int(gid);
    int b = idx / (colCh * colLen); int r = idx % (colCh * colLen);
    int colRow = r / colLen; int pos = r % colLen;
    int oh = pos / outW; int ow = pos % outW;
    int c = colRow / (int(kernelH) * int(kernelW)); int k = colRow % (int(kernelH) * int(kernelW));
    int ki = k / int(kernelW); int kj = k % int(kernelW);
    int ih = oh * int(strideH) + ki - int(padH); int iw = ow * int(strideW) + kj - int(padW);
    float val = 0.0f;
    if (ih >= 0 && ih < int(height) && iw >= 0 && iw < int(width))
        val = inp[(b * int(channels) + c) * int(height) * int(width) + ih * int(width) + iw];
    outp[idx] = val;
}

// Fold (Metal column layout, gather per output pixel — race-free inverse of unfold's scatter).
kernel void fold(
    device const float* inp [[buffer(0)]], device float* outp [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& channels [[buffer(3)]],
    constant uint& outputH [[buffer(4)]], constant uint& outputW [[buffer(5)]],
    constant uint& kernelH [[buffer(6)]], constant uint& kernelW [[buffer(7)]],
    constant uint& strideH [[buffer(8)]], constant uint& strideW [[buffer(9)]],
    constant uint& padH [[buffer(10)]], constant uint& padW [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * channels * outputH * outputW;
    if (gid >= total) return;
    int idx = int(gid);
    int iw = idx % int(outputW); int t = idx / int(outputW);
    int ih = t % int(outputH); t = t / int(outputH);
    int c = t % int(channels); int b = t / int(channels);
    int unfoldH = (int(outputH) + 2 * int(padH) - int(kernelH)) / int(strideH) + 1;
    int unfoldW = (int(outputW) + 2 * int(padW) - int(kernelW)) / int(strideW) + 1;
    int colLen = unfoldH * unfoldW; int colCh = int(channels) * int(kernelH) * int(kernelW);
    float sum = 0.0f;
    for (int ki = 0; ki < int(kernelH); ki++)
      for (int kj = 0; kj < int(kernelW); kj++) {
          int ohn = ih - ki + int(padH); int own = iw - kj + int(padW);
          if ((ohn % int(strideH)) == 0 && (own % int(strideW)) == 0) {
              int oh = ohn / int(strideH); int ow = own / int(strideW);
              if (oh >= 0 && oh < unfoldH && ow >= 0 && ow < unfoldW) {
                  int colRow = (c * int(kernelH) + ki) * int(kernelW) + kj;
                  sum += inp[b * colCh * colLen + colRow * colLen + oh * unfoldW + ow];
              }
          }
      }
    outp[idx] = sum;
}

// ---- Locally connected conv2d (issue #646): gather-form, weights [outH,outW,outC,inC,kH,kW], no padding ----
kernel void locally_connected_conv2d(
    device const float* inp [[buffer(0)]], device const float* wgt [[buffer(1)]], device const float* bias [[buffer(2)]], device float* outp [[buffer(3)]],
    constant uint& batch [[buffer(4)]], constant uint& inChannels [[buffer(5)]],
    constant uint& inHeight [[buffer(6)]], constant uint& inWidth [[buffer(7)]],
    constant uint& outChannels [[buffer(8)]], constant uint& outHeight [[buffer(9)]], constant uint& outWidth [[buffer(10)]],
    constant uint& kernelH [[buffer(11)]], constant uint& kernelW [[buffer(12)]],
    constant uint& strideH [[buffer(13)]], constant uint& strideW [[buffer(14)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * outChannels * outHeight * outWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int ow = idx % int(outWidth); int t = idx / int(outWidth);
    int oh = t % int(outHeight); t = t / int(outHeight);
    int oc = t % int(outChannels); int b = t / int(outChannels);
    int wBase = ((oh * int(outWidth) + ow) * int(outChannels) + oc) * int(inChannels) * int(kernelH) * int(kernelW);
    float sum = bias[oc];
    for (int ic = 0; ic < int(inChannels); ic++)
      for (int kh = 0; kh < int(kernelH); kh++)
        for (int kw = 0; kw < int(kernelW); kw++) {
            int ih = oh * int(strideH) + kh; int iw = ow * int(strideW) + kw;
            if (ih >= 0 && ih < int(inHeight) && iw >= 0 && iw < int(inWidth))
                sum += inp[((b * int(inChannels) + ic) * int(inHeight) + ih) * int(inWidth) + iw]
                     * wgt[wBase + (ic * int(kernelH) + kh) * int(kernelW) + kw];
        }
    outp[((b * int(outChannels) + oc) * int(outHeight) + oh) * int(outWidth) + ow] = sum;
}

kernel void locally_connected_conv2d_backward_input(
    device const float* gradOutput [[buffer(0)]], device const float* wgt [[buffer(1)]], device float* gradInput [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& inChannels [[buffer(4)]],
    constant uint& inHeight [[buffer(5)]], constant uint& inWidth [[buffer(6)]],
    constant uint& outChannels [[buffer(7)]], constant uint& outHeight [[buffer(8)]], constant uint& outWidth [[buffer(9)]],
    constant uint& kernelH [[buffer(10)]], constant uint& kernelW [[buffer(11)]],
    constant uint& strideH [[buffer(12)]], constant uint& strideW [[buffer(13)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * inChannels * inHeight * inWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int b = idx / (int(inChannels) * int(inHeight) * int(inWidth));
    int r = idx % (int(inChannels) * int(inHeight) * int(inWidth));
    int ic = r / (int(inHeight) * int(inWidth));
    int r2 = r % (int(inHeight) * int(inWidth));
    int ih = r2 / int(inWidth); int iw = r2 % int(inWidth);
    float sum = 0.0f;
    for (int oh = 0; oh < int(outHeight); oh++)
      for (int ow = 0; ow < int(outWidth); ow++) {
          int khr = ih - oh * int(strideH); int kwr = iw - ow * int(strideW);
          if (khr >= 0 && khr < int(kernelH) && kwr >= 0 && kwr < int(kernelW)) {
              for (int oc = 0; oc < int(outChannels); oc++) {
                  float g = gradOutput[((b * int(outChannels) + oc) * int(outHeight) + oh) * int(outWidth) + ow];
                  int wIdx = (((oh * int(outWidth) + ow) * int(outChannels) + oc) * int(inChannels) + ic) * int(kernelH) * int(kernelW) + khr * int(kernelW) + kwr;
                  sum += g * wgt[wIdx];
              }
          }
      }
    gradInput[idx] = sum;
}

kernel void locally_connected_conv2d_backward_weights(
    device const float* gradOutput [[buffer(0)]], device const float* inp [[buffer(1)]], device float* gradWeights [[buffer(2)]],
    constant uint& batch [[buffer(3)]], constant uint& inChannels [[buffer(4)]],
    constant uint& inHeight [[buffer(5)]], constant uint& inWidth [[buffer(6)]],
    constant uint& outChannels [[buffer(7)]], constant uint& outHeight [[buffer(8)]], constant uint& outWidth [[buffer(9)]],
    constant uint& kernelH [[buffer(10)]], constant uint& kernelW [[buffer(11)]],
    constant uint& strideH [[buffer(12)]], constant uint& strideW [[buffer(13)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = outHeight * outWidth * outChannels * inChannels * kernelH * kernelW;
    if (gid >= total) return;
    int idx = int(gid); int tmp = idx;
    int kw = tmp % int(kernelW); tmp /= int(kernelW);
    int kh = tmp % int(kernelH); tmp /= int(kernelH);
    int ic = tmp % int(inChannels); tmp /= int(inChannels);
    int oc = tmp % int(outChannels); tmp /= int(outChannels);
    int ow = tmp % int(outWidth); tmp /= int(outWidth);
    int oh = tmp;
    int ih = oh * int(strideH) + kh; int iw = ow * int(strideW) + kw;
    float sum = 0.0f;
    if (ih >= 0 && ih < int(inHeight) && iw >= 0 && iw < int(inWidth))
        for (int b = 0; b < int(batch); b++)
            sum += gradOutput[((b * int(outChannels) + oc) * int(outHeight) + oh) * int(outWidth) + ow]
                 * inp[((b * int(inChannels) + ic) * int(inHeight) + ih) * int(inWidth) + iw];
    gradWeights[idx] = sum;
}

kernel void locally_connected_conv2d_backward_bias(
    device const float* gradOutput [[buffer(0)]], device float* gradBias [[buffer(1)]],
    constant uint& batch [[buffer(2)]], constant uint& outChannels [[buffer(3)]],
    constant uint& outHeight [[buffer(4)]], constant uint& outWidth [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= outChannels) return;
    int oc = int(gid);
    float sum = 0.0f;
    for (int b = 0; b < int(batch); b++)
      for (int oh = 0; oh < int(outHeight); oh++)
        for (int ow = 0; ow < int(outWidth); ow++)
            sum += gradOutput[((b * int(outChannels) + oc) * int(outHeight) + oh) * int(outWidth) + ow];
    gradBias[oc] = sum;
}

// ---- Deformable conv2d (DCNv2): gather-form, shared bilinear sampler ----
inline float dcnBilinear(device const float* inp, int b, int c, float h, float w, int inChannels, int inHeight, int inWidth) {
    int hl = int(floor(h)); int wl = int(floor(w)); int hh = hl + 1; int wh = wl + 1;
    float lh = h - float(hl); float lw = w - float(wl); float hhf = 1.0f - lh; float hwf = 1.0f - lw;
    float v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f;
    if (hl >= 0 && hl < inHeight && wl >= 0 && wl < inWidth) v1 = inp[((b*inChannels+c)*inHeight+hl)*inWidth+wl];
    if (hl >= 0 && hl < inHeight && wh >= 0 && wh < inWidth) v2 = inp[((b*inChannels+c)*inHeight+hl)*inWidth+wh];
    if (hh >= 0 && hh < inHeight && wl >= 0 && wl < inWidth) v3 = inp[((b*inChannels+c)*inHeight+hh)*inWidth+wl];
    if (hh >= 0 && hh < inHeight && wh >= 0 && wh < inWidth) v4 = inp[((b*inChannels+c)*inHeight+hh)*inWidth+wh];
    return hhf*hwf*v1 + hhf*lw*v2 + lh*hwf*v3 + lh*lw*v4;
}

kernel void deformable_conv2d(
    device const float* inp [[buffer(0)]], device const float* wgt [[buffer(1)]], device const float* offsets [[buffer(2)]], device const float* mask [[buffer(3)]], device float* outp [[buffer(4)]],
    constant uint& batch [[buffer(5)]], constant uint& inChannels [[buffer(6)]], constant uint& inHeight [[buffer(7)]], constant uint& inWidth [[buffer(8)]],
    constant uint& outChannels [[buffer(9)]], constant uint& outHeight [[buffer(10)]], constant uint& outWidth [[buffer(11)]], constant uint& kernelH [[buffer(12)]], constant uint& kernelW [[buffer(13)]],
    constant uint& strideH [[buffer(14)]], constant uint& strideW [[buffer(15)]], constant uint& padH [[buffer(16)]], constant uint& padW [[buffer(17)]], constant uint& dilationH [[buffer(18)]], constant uint& dilationW [[buffer(19)]], constant uint& groups [[buffer(20)]], constant uint& deformGroups [[buffer(21)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * outChannels * outHeight * outWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int ow = idx % int(outWidth); int t = idx / int(outWidth);
    int oh = t % int(outHeight); t = t / int(outHeight);
    int oc = t % int(outChannels); int b = t / int(outChannels);
    int g = oc / (int(outChannels) / int(groups));
    int dg = oc / (int(outChannels) / int(deformGroups));
    int icpg = int(inChannels) / int(groups); int ks = int(kernelH) * int(kernelW);
    int baseH = oh * int(strideH) - int(padH); int baseW = ow * int(strideW) - int(padW);
    float sum = 0.0f;
    for (int ic = 0; ic < icpg; ic++) {
        int aic = g * icpg + ic;
        for (int kh = 0; kh < int(kernelH); kh++)
          for (int kw = 0; kw < int(kernelW); kw++) {
              int ki = kh * int(kernelW) + kw;
              int oIx = ((b*int(deformGroups)+dg)*2*ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
              int oIy = ((b*int(deformGroups)+dg)*2*ks + ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
              float h = float(baseH) + float(kh*int(dilationH)) + offsets[oIx];
              float w = float(baseW) + float(kw*int(dilationW)) + offsets[oIy];
              float val = dcnBilinear(inp, b, aic, h, w, int(inChannels), int(inHeight), int(inWidth));
              int mIx = ((b*int(deformGroups)+dg)*ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
              val *= mask[mIx];
              sum += val * wgt[((oc*icpg+ic)*int(kernelH)+kh)*int(kernelW)+kw];
          }
    }
    outp[((b*int(outChannels)+oc)*int(outHeight)+oh)*int(outWidth)+ow] = sum;
}

kernel void deformable_conv2d_backward_input(
    device const float* gradOutput [[buffer(0)]], device const float* wgt [[buffer(1)]], device const float* offsets [[buffer(2)]], device const float* mask [[buffer(3)]], device float* gradInput [[buffer(4)]],
    constant uint& batch [[buffer(5)]], constant uint& inChannels [[buffer(6)]], constant uint& inHeight [[buffer(7)]], constant uint& inWidth [[buffer(8)]],
    constant uint& outChannels [[buffer(9)]], constant uint& outHeight [[buffer(10)]], constant uint& outWidth [[buffer(11)]], constant uint& kernelH [[buffer(12)]], constant uint& kernelW [[buffer(13)]],
    constant uint& strideH [[buffer(14)]], constant uint& strideW [[buffer(15)]], constant uint& padH [[buffer(16)]], constant uint& padW [[buffer(17)]], constant uint& dilationH [[buffer(18)]], constant uint& dilationW [[buffer(19)]], constant uint& groups [[buffer(20)]], constant uint& deformGroups [[buffer(21)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batch * inChannels * inHeight * inWidth;
    if (gid >= total) return;
    int idx = int(gid);
    int b = idx / (int(inChannels)*int(inHeight)*int(inWidth));
    int r1 = idx % (int(inChannels)*int(inHeight)*int(inWidth));
    int ic = r1 / (int(inHeight)*int(inWidth));
    int r2 = r1 % (int(inHeight)*int(inWidth));
    int ih = r2 / int(inWidth); int iw = r2 % int(inWidth);
    int g = ic / (int(inChannels) / int(groups));
    int icpg = int(inChannels)/int(groups); int ocpg = int(outChannels)/int(groups); int ks = int(kernelH)*int(kernelW);
    float sum = 0.0f;
    for (int oc = g*ocpg; oc < (g+1)*ocpg; oc++) {
        int dg = oc / (int(outChannels) / int(deformGroups));
        int icLocal = ic - g*icpg;
        for (int oh = 0; oh < int(outHeight); oh++)
          for (int ow = 0; ow < int(outWidth); ow++) {
              int baseH = oh*int(strideH) - int(padH); int baseW = ow*int(strideW) - int(padW);
              for (int kh = 0; kh < int(kernelH); kh++)
                for (int kw = 0; kw < int(kernelW); kw++) {
                    int ki = kh*int(kernelW) + kw;
                    int oIx = ((b*int(deformGroups)+dg)*2*ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
                    int oIy = ((b*int(deformGroups)+dg)*2*ks + ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
                    float h = float(baseH) + float(kh*int(dilationH)) + offsets[oIx];
                    float w = float(baseW) + float(kw*int(dilationW)) + offsets[oIy];
                    int hl = int(floor(h)); int wl = int(floor(w)); int hh = hl+1; int wh = wl+1;
                    float lh = h - float(hl); float lw = w - float(wl); float hhf = 1.0f-lh; float hwf = 1.0f-lw;
                    float wc = 0.0f;
                    if (ih == hl && iw == wl) wc = hhf*hwf;
                    else if (ih == hl && iw == wh) wc = hhf*lw;
                    else if (ih == hh && iw == wl) wc = lh*hwf;
                    else if (ih == hh && iw == wh) wc = lh*lw;
                    else continue;
                    float go = gradOutput[((b*int(outChannels)+oc)*int(outHeight)+oh)*int(outWidth)+ow];
                    float contrib = go * wgt[((oc*icpg+icLocal)*int(kernelH)+kh)*int(kernelW)+kw] * wc;
                    int mIx = ((b*int(deformGroups)+dg)*ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
                    contrib *= mask[mIx];
                    sum += contrib;
                }
          }
    }
    gradInput[idx] = sum;
}

kernel void deformable_conv2d_backward_weights(
    device const float* gradOutput [[buffer(0)]], device const float* inp [[buffer(1)]], device const float* offsets [[buffer(2)]], device const float* mask [[buffer(3)]], device float* gradWeights [[buffer(4)]],
    constant uint& batch [[buffer(5)]], constant uint& inChannels [[buffer(6)]], constant uint& inHeight [[buffer(7)]], constant uint& inWidth [[buffer(8)]],
    constant uint& outChannels [[buffer(9)]], constant uint& outHeight [[buffer(10)]], constant uint& outWidth [[buffer(11)]], constant uint& kernelH [[buffer(12)]], constant uint& kernelW [[buffer(13)]],
    constant uint& strideH [[buffer(14)]], constant uint& strideW [[buffer(15)]], constant uint& padH [[buffer(16)]], constant uint& padW [[buffer(17)]], constant uint& dilationH [[buffer(18)]], constant uint& dilationW [[buffer(19)]], constant uint& groups [[buffer(20)]], constant uint& deformGroups [[buffer(21)]],
    uint gid [[thread_position_in_grid]])
{
    int icpg = int(inChannels)/int(groups);
    uint total = outChannels * uint(icpg) * kernelH * kernelW;
    if (gid >= total) return;
    int idx = int(gid); int tmp = idx;
    int kw = tmp % int(kernelW); tmp /= int(kernelW);
    int kh = tmp % int(kernelH); tmp /= int(kernelH);
    int icLocal = tmp % icpg; tmp /= icpg;
    int oc = tmp;
    int g = oc / (int(outChannels)/int(groups));
    int dg = oc / (int(outChannels)/int(deformGroups));
    int ic = g*icpg + icLocal; int ks = int(kernelH)*int(kernelW); int ki = kh*int(kernelW) + kw;
    float sum = 0.0f;
    for (int b = 0; b < int(batch); b++)
      for (int oh = 0; oh < int(outHeight); oh++)
        for (int ow = 0; ow < int(outWidth); ow++) {
            int baseH = oh*int(strideH) - int(padH); int baseW = ow*int(strideW) - int(padW);
            int oIx = ((b*int(deformGroups)+dg)*2*ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
            int oIy = ((b*int(deformGroups)+dg)*2*ks + ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
            float h = float(baseH) + float(kh*int(dilationH)) + offsets[oIx];
            float w = float(baseW) + float(kw*int(dilationW)) + offsets[oIy];
            float iv = dcnBilinear(inp, b, ic, h, w, int(inChannels), int(inHeight), int(inWidth));
            int mIx = ((b*int(deformGroups)+dg)*ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
            iv *= mask[mIx];
            sum += gradOutput[((b*int(outChannels)+oc)*int(outHeight)+oh)*int(outWidth)+ow] * iv;
        }
    gradWeights[idx] = sum;
}

kernel void deformable_conv2d_backward_offset(
    device const float* gradOutput [[buffer(0)]], device const float* inp [[buffer(1)]], device const float* wgt [[buffer(2)]], device const float* offsets [[buffer(3)]], device const float* mask [[buffer(4)]], device float* gradOffsets [[buffer(5)]],
    constant uint& batch [[buffer(6)]], constant uint& inChannels [[buffer(7)]], constant uint& inHeight [[buffer(8)]], constant uint& inWidth [[buffer(9)]],
    constant uint& outChannels [[buffer(10)]], constant uint& outHeight [[buffer(11)]], constant uint& outWidth [[buffer(12)]], constant uint& kernelH [[buffer(13)]], constant uint& kernelW [[buffer(14)]],
    constant uint& strideH [[buffer(15)]], constant uint& strideW [[buffer(16)]], constant uint& padH [[buffer(17)]], constant uint& padW [[buffer(18)]], constant uint& dilationH [[buffer(19)]], constant uint& dilationW [[buffer(20)]], constant uint& groups [[buffer(21)]], constant uint& deformGroups [[buffer(22)]],
    uint gid [[thread_position_in_grid]])
{
    int ks = int(kernelH)*int(kernelW);
    uint total = batch * deformGroups * 2u * uint(ks) * outHeight * outWidth;
    if (gid >= total) return;
    int idx = int(gid); int tmp = idx;
    int ow = tmp % int(outWidth); tmp /= int(outWidth);
    int oh = tmp % int(outHeight); tmp /= int(outHeight);
    int comp = tmp % (2*ks); tmp /= (2*ks);
    int dg = tmp % int(deformGroups); tmp /= int(deformGroups);
    int b = tmp;
    int isY = comp >= ks ? 1 : 0;
    int ki = comp % ks; int kh = ki / int(kernelW); int kw = ki % int(kernelW);
    int oIx = ((b*int(deformGroups)+dg)*2*ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
    int oIy = ((b*int(deformGroups)+dg)*2*ks + ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
    int baseH = oh*int(strideH) - int(padH); int baseW = ow*int(strideW) - int(padW);
    float h = float(baseH) + float(kh*int(dilationH)) + offsets[oIx];
    float w = float(baseW) + float(kw*int(dilationW)) + offsets[oIy];
    int hl = int(floor(h)); int wl = int(floor(w)); int hh = hl+1; int wh = wl+1;
    float lh = h - float(hl); float lw = w - float(wl);
    float sum = 0.0f;
    int icpg = int(inChannels)/int(groups); int ocpg = int(outChannels)/int(groups);
    for (int oco = 0; oco < int(outChannels)/int(deformGroups); oco++) {
        int oc = dg * (int(outChannels)/int(deformGroups)) + oco;
        int g = oc / ocpg;
        float go = gradOutput[((b*int(outChannels)+oc)*int(outHeight)+oh)*int(outWidth)+ow];
        int mIx = ((b*int(deformGroups)+dg)*ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
        go *= mask[mIx];
        for (int ic = g*icpg; ic < (g+1)*icpg; ic++) {
            int icLocal = ic - g*icpg;
            float wv = wgt[((oc*icpg+icLocal)*int(kernelH)+kh)*int(kernelW)+kw];
            float v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f;
            if (hl >= 0 && hl < int(inHeight) && wl >= 0 && wl < int(inWidth)) v1 = inp[((b*int(inChannels)+ic)*int(inHeight)+hl)*int(inWidth)+wl];
            if (hl >= 0 && hl < int(inHeight) && wh >= 0 && wh < int(inWidth)) v2 = inp[((b*int(inChannels)+ic)*int(inHeight)+hl)*int(inWidth)+wh];
            if (hh >= 0 && hh < int(inHeight) && wl >= 0 && wl < int(inWidth)) v3 = inp[((b*int(inChannels)+ic)*int(inHeight)+hh)*int(inWidth)+wl];
            if (hh >= 0 && hh < int(inHeight) && wh >= 0 && wh < int(inWidth)) v4 = inp[((b*int(inChannels)+ic)*int(inHeight)+hh)*int(inWidth)+wh];
            if (isY == 0) sum += go * wv * ((1.0f-lw)*(v3-v1) + lw*(v4-v2));
            else sum += go * wv * ((1.0f-lh)*(v2-v1) + lh*(v4-v3));
        }
    }
    gradOffsets[idx] = sum;
}

kernel void deformable_conv2d_backward_mask(
    device const float* gradOutput [[buffer(0)]], device const float* inp [[buffer(1)]], device const float* wgt [[buffer(2)]], device const float* offsets [[buffer(3)]], device float* gradMask [[buffer(4)]],
    constant uint& batch [[buffer(5)]], constant uint& inChannels [[buffer(6)]], constant uint& inHeight [[buffer(7)]], constant uint& inWidth [[buffer(8)]],
    constant uint& outChannels [[buffer(9)]], constant uint& outHeight [[buffer(10)]], constant uint& outWidth [[buffer(11)]], constant uint& kernelH [[buffer(12)]], constant uint& kernelW [[buffer(13)]],
    constant uint& strideH [[buffer(14)]], constant uint& strideW [[buffer(15)]], constant uint& padH [[buffer(16)]], constant uint& padW [[buffer(17)]], constant uint& dilationH [[buffer(18)]], constant uint& dilationW [[buffer(19)]], constant uint& groups [[buffer(20)]], constant uint& deformGroups [[buffer(21)]],
    uint gid [[thread_position_in_grid]])
{
    int ks = int(kernelH)*int(kernelW);
    uint total = batch * deformGroups * uint(ks) * outHeight * outWidth;
    if (gid >= total) return;
    int idx = int(gid); int tmp = idx;
    int ow = tmp % int(outWidth); tmp /= int(outWidth);
    int oh = tmp % int(outHeight); tmp /= int(outHeight);
    int ki = tmp % ks; tmp /= ks;
    int dg = tmp % int(deformGroups); tmp /= int(deformGroups);
    int b = tmp;
    int kh = ki / int(kernelW); int kw = ki % int(kernelW);
    int oIx = ((b*int(deformGroups)+dg)*2*ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
    int oIy = ((b*int(deformGroups)+dg)*2*ks + ks + ki)*int(outHeight)*int(outWidth) + oh*int(outWidth) + ow;
    float h = float(oh*int(strideH) - int(padH)) + float(kh*int(dilationH)) + offsets[oIx];
    float w = float(ow*int(strideW) - int(padW)) + float(kw*int(dilationW)) + offsets[oIy];
    float sum = 0.0f;
    int icpg = int(inChannels)/int(groups); int ocpg = int(outChannels)/int(groups);
    for (int oco = 0; oco < int(outChannels)/int(deformGroups); oco++) {
        int oc = dg * (int(outChannels)/int(deformGroups)) + oco;
        int g = oc / ocpg;
        float go = gradOutput[((b*int(outChannels)+oc)*int(outHeight)+oh)*int(outWidth)+ow];
        for (int ic = g*icpg; ic < (g+1)*icpg; ic++) {
            int icLocal = ic - g*icpg;
            float wv = wgt[((oc*icpg+icLocal)*int(kernelH)+kh)*int(kernelW)+kw];
            sum += go * wv * dcnBilinear(inp, b, ic, h, w, int(inChannels), int(inHeight), int(inWidth));
        }
    }
    gradMask[idx] = sum;
}
";

    #endregion

    #region Attention Operations

    /// <summary>
    /// Attention mechanism kernels for transformers.
    /// </summary>
    public const string AttentionKernels = CommonHeader + @"

// Scaled dot-product attention scores: scores = Q @ K^T / sqrt(d_k)
kernel void attention_scores(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant float& scale [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint b = gid.z / heads;
    uint h = gid.z % heads;
    uint i = gid.y;
    uint j = gid.x;

    if (b >= batch || i >= seq_len || j >= seq_len) return;

    uint qk_offset = (b * heads + h) * seq_len * head_dim;
    uint score_offset = (b * heads + h) * seq_len * seq_len;

    float sum = 0.0f;
    for (uint d = 0; d < head_dim; d++) {
        sum += Q[qk_offset + i * head_dim + d] * K[qk_offset + j * head_dim + d];
    }

    scores[score_offset + i * seq_len + j] = sum * scale;
}

// Apply causal mask to attention scores
kernel void apply_causal_mask(
    device float* scores [[buffer(0)]],
    constant uint& batch_heads [[buffer(1)]],
    constant uint& seq_len [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint bh = gid.z;
    uint i = gid.y;
    uint j = gid.x;

    if (bh >= batch_heads || i >= seq_len || j >= seq_len) return;

    if (j > i) {
        scores[bh * seq_len * seq_len + i * seq_len + j] = -INFINITY;
    }
}

// Attention weighted sum: output = softmax(scores) @ V
kernel void attention_output(
    device const float* attn_weights [[buffer(0)]],
    device const float* V [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& seq_len [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint b = gid.z / heads;
    uint h = gid.z % heads;
    uint i = gid.y;
    uint d = gid.x;

    if (b >= batch || i >= seq_len || d >= head_dim) return;

    uint weight_offset = (b * heads + h) * seq_len * seq_len;
    uint v_offset = (b * heads + h) * seq_len * head_dim;
    uint out_offset = (b * heads + h) * seq_len * head_dim;

    float sum = 0.0f;
    for (uint j = 0; j < seq_len; j++) {
        sum += attn_weights[weight_offset + i * seq_len + j] * V[v_offset + j * head_dim + d];
    }

    output[out_offset + i * head_dim + d] = sum;
}

// Flash attention kernel (simplified version - compute block at a time)
kernel void flash_attention_block(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* output [[buffer(3)]],
    device float* lse [[buffer(4)]],
    constant uint& batch_heads [[buffer(5)]],
    constant uint& seq_len [[buffer(6)]],
    constant uint& head_dim [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant uint& block_size [[buffer(9)]],
    threadgroup float* shared_qkv [[threadgroup(0)]],
    uint3 group_id [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 group_size [[threads_per_threadgroup]])
{
    uint bh = group_id.z;
    uint block_i = group_id.y;
    uint block_j = group_id.x;

    if (bh >= batch_heads) return;

    uint qkv_offset = bh * seq_len * head_dim;
    uint out_offset = bh * seq_len * head_dim;

    uint i_start = block_i * block_size;
    uint j_start = block_j * block_size;

    // Simplified flash attention - each thread handles one output position
    uint local_i = lid.y;
    uint local_d = lid.x;
    uint i = i_start + local_i;

    if (i >= seq_len || local_d >= head_dim) return;

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    float output_acc = 0.0f;

    for (uint j = j_start; j < min(j_start + block_size, seq_len); j++) {
        // Compute attention score for (i, j)
        float score = 0.0f;
        for (uint d = 0; d < head_dim; d++) {
            score += Q[qkv_offset + i * head_dim + d] * K[qkv_offset + j * head_dim + d];
        }
        score *= scale;

        // Online softmax update
        float new_max = max(max_score, score);
        float exp_diff = exp(max_score - new_max);
        float exp_score = exp(score - new_max);

        output_acc = output_acc * exp_diff + exp_score * V[qkv_offset + j * head_dim + local_d];
        sum_exp = sum_exp * exp_diff + exp_score;
        max_score = new_max;
    }

    // Atomic update to output (simplified - real implementation would be more complex)
    if (sum_exp > 0.0f) {
        output[out_offset + i * head_dim + local_d] = output_acc / sum_exp;
    }
}

// Rotary position embedding (RoPE)
kernel void rope_forward(
    device float* x [[buffer(0)]],
    device const float* cos_cache [[buffer(1)]],
    device const float* sin_cache [[buffer(2)]],
    constant uint& batch_heads [[buffer(3)]],
    constant uint& seq_len [[buffer(4)]],
    constant uint& head_dim [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    uint bh = gid.z;
    uint pos = gid.y;
    uint d = gid.x;

    if (bh >= batch_heads || pos >= seq_len || d >= head_dim / 2) return;

    uint offset = bh * seq_len * head_dim + pos * head_dim;

    float cos_val = cos_cache[pos * (head_dim / 2) + d];
    float sin_val = sin_cache[pos * (head_dim / 2) + d];

    float x0 = x[offset + d];
    float x1 = x[offset + d + head_dim / 2];

    x[offset + d] = x0 * cos_val - x1 * sin_val;
    x[offset + d + head_dim / 2] = x0 * sin_val + x1 * cos_val;
}
";

    #endregion

    #region Optimizer Operations

    /// <summary>
    /// Optimizer update kernels (SGD, Adam, etc.).
    /// </summary>
    public const string OptimizerKernels = CommonHeader + @"

// SGD update: param = param - lr * grad
kernel void sgd_update(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    constant float& lr [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        param[gid] -= lr * grad[gid];
    }
}

// SGD with momentum: v = momentum * v + grad; param = param - lr * v
kernel void sgd_momentum_update(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* velocity [[buffer(2)]],
    constant float& lr [[buffer(3)]],
    constant float& momentum [[buffer(4)]],
    constant uint& size [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float v = momentum * velocity[gid] + grad[gid];
        velocity[gid] = v;
        param[gid] -= lr * v;
    }
}

// Adam update
kernel void adam_update(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* m [[buffer(2)]],
    device float* v [[buffer(3)]],
    constant float& lr [[buffer(4)]],
    constant float& beta1 [[buffer(5)]],
    constant float& beta2 [[buffer(6)]],
    constant float& epsilon [[buffer(7)]],
    constant float& beta1_t [[buffer(8)]],
    constant float& beta2_t [[buffer(9)]],
    constant uint& size [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float g = grad[gid];

        // Update biased first moment estimate
        float m_new = beta1 * m[gid] + (1.0f - beta1) * g;
        m[gid] = m_new;

        // Update biased second moment estimate
        float v_new = beta2 * v[gid] + (1.0f - beta2) * g * g;
        v[gid] = v_new;

        // Bias correction
        float m_hat = m_new / (1.0f - beta1_t);
        float v_hat = v_new / (1.0f - beta2_t);

        // Update parameter
        param[gid] -= lr * m_hat / (sqrt(v_hat) + epsilon);
    }
}

// AdamW update (weight decay decoupled)
kernel void adamw_update(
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
    if (gid < size) {
        float p = param[gid];
        float g = grad[gid];

        // Weight decay
        p -= lr * weight_decay * p;

        // Adam update
        float m_new = beta1 * m[gid] + (1.0f - beta1) * g;
        m[gid] = m_new;

        float v_new = beta2 * v[gid] + (1.0f - beta2) * g * g;
        v[gid] = v_new;

        float m_hat = m_new / (1.0f - beta1_t);
        float v_hat = v_new / (1.0f - beta2_t);

        param[gid] = p - lr * m_hat / (sqrt(v_hat) + epsilon);
    }
}

// RMSprop update
kernel void rmsprop_update(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* v [[buffer(2)]],
    constant float& lr [[buffer(3)]],
    constant float& alpha [[buffer(4)]],
    constant float& epsilon [[buffer(5)]],
    constant uint& size [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float g = grad[gid];
        float v_new = alpha * v[gid] + (1.0f - alpha) * g * g;
        v[gid] = v_new;
        param[gid] -= lr * g / (sqrt(v_new) + epsilon);
    }
}

// Lion optimizer update
kernel void lion_update(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    device float* m [[buffer(2)]],
    constant float& lr [[buffer(3)]],
    constant float& beta1 [[buffer(4)]],
    constant float& beta2 [[buffer(5)]],
    constant float& weight_decay [[buffer(6)]],
    constant uint& size [[buffer(7)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float p = param[gid];
        float g = grad[gid];
        float m_val = m[gid];

        // Compute update direction using interpolation
        float update = beta1 * m_val + (1.0f - beta1) * g;

        // Sign update
        float sign_update = (update > 0.0f) ? 1.0f : ((update < 0.0f) ? -1.0f : 0.0f);

        // Weight decay and update
        param[gid] = p - lr * (sign_update + weight_decay * p);

        // Update momentum
        m[gid] = beta2 * m_val + (1.0f - beta2) * g;
    }
}

// Proximal gradient (ISTA) update with L1 soft-thresholding.
kernel void proximal_l1_update(
    device float* param [[buffer(0)]],
    device const float* grad [[buffer(1)]],
    constant float& lr [[buffer(2)]],
    constant float& l1_strength [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float tmp = param[gid] - lr * grad[gid];
        float mag = abs(tmp) - lr * l1_strength;
        if (mag <= 0.0f) {
            param[gid] = 0.0f;
        } else {
            float sign_tmp = (tmp > 0.0f) ? 1.0f : -1.0f;
            param[gid] = sign_tmp * mag;
        }
    }
}

// Gradient clipping by norm
kernel void clip_grad_norm(
    device float* grad [[buffer(0)]],
    constant float& clip_coef [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size && clip_coef < 1.0f) {
        grad[gid] *= clip_coef;
    }
}

// Gradient clipping by value
kernel void clip_grad_value(
    device float* grad [[buffer(0)]],
    constant float& clip_value [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        grad[gid] = clamp_value(grad[gid], -clip_value, clip_value);
    }
}
";

    #endregion

    #region Loss Functions

    /// <summary>
    /// Loss function kernels.
    /// </summary>
    public const string LossKernels = CommonHeader + @"

// Mean Squared Error (MSE) loss
kernel void mse_loss(
    device const float* predictions [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float diff = predictions[gid] - targets[gid];
        output[gid] = diff * diff;
    }
}

// MSE gradient
kernel void mse_backward(
    device const float* predictions [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* grad [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        grad[gid] = scale * 2.0f * (predictions[gid] - targets[gid]);
    }
}

// Binary Cross Entropy loss
kernel void bce_loss(
    device const float* predictions [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float p = clamp_value(predictions[gid], EPSILON, 1.0f - EPSILON);
        float t = targets[gid];
        output[gid] = -(t * log(p) + (1.0f - t) * log(1.0f - p));
    }
}

// BCE gradient
kernel void bce_backward(
    device const float* predictions [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* grad [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float p = clamp_value(predictions[gid], EPSILON, 1.0f - EPSILON);
        float t = targets[gid];
        grad[gid] = scale * ((p - t) / (p * (1.0f - p)));
    }
}

// Cross Entropy loss with softmax (combined for numerical stability)
kernel void cross_entropy_loss(
    device const float* logits [[buffer(0)]],
    device const int* targets [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& num_classes [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < batch) {
        uint offset = gid * num_classes;
        int target = targets[gid];

        // Compute log-softmax
        float max_val = -INFINITY;
        for (uint c = 0; c < num_classes; c++) {
            max_val = max(max_val, logits[offset + c]);
        }

        float sum = 0.0f;
        for (uint c = 0; c < num_classes; c++) {
            sum += exp(logits[offset + c] - max_val);
        }

        float log_softmax = logits[offset + target] - max_val - log(sum);
        output[gid] = -log_softmax;
    }
}

// Cross entropy gradient
kernel void cross_entropy_backward(
    device const float* logits [[buffer(0)]],
    device const int* targets [[buffer(1)]],
    device float* grad [[buffer(2)]],
    constant float& scale [[buffer(3)]],
    constant uint& batch [[buffer(4)]],
    constant uint& num_classes [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint b = gid.y;
    uint c = gid.x;

    if (b >= batch || c >= num_classes) return;

    uint offset = b * num_classes;
    int target = targets[b];

    // Compute softmax
    float max_val = -INFINITY;
    for (uint i = 0; i < num_classes; i++) {
        max_val = max(max_val, logits[offset + i]);
    }

    float sum = 0.0f;
    for (uint i = 0; i < num_classes; i++) {
        sum += exp(logits[offset + i] - max_val);
    }

    float softmax = exp(logits[offset + c] - max_val) / sum;
    float target_val = (c == uint(target)) ? 1.0f : 0.0f;
    grad[offset + c] = scale * (softmax - target_val);
}

// Huber loss (smooth L1)
kernel void huber_loss(
    device const float* predictions [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant float& delta [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float diff = predictions[gid] - targets[gid];
        float abs_diff = abs(diff);
        if (abs_diff <= delta) {
            output[gid] = 0.5f * diff * diff;
        } else {
            output[gid] = delta * (abs_diff - 0.5f * delta);
        }
    }
}

// Huber gradient
kernel void huber_backward(
    device const float* predictions [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* grad [[buffer(2)]],
    constant float& delta [[buffer(3)]],
    constant float& scale [[buffer(4)]],
    constant uint& size [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        float diff = predictions[gid] - targets[gid];
        float abs_diff = abs(diff);
        if (abs_diff <= delta) {
            grad[gid] = scale * diff;
        } else {
            grad[gid] = scale * delta * ((diff > 0.0f) ? 1.0f : -1.0f);
        }
    }
}

// L1 Loss forward: mean(|pred - target|) per batch sample
kernel void l1_loss_batch(
    device const float* predictions [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* loss [[buffer(2)]],
    constant uint& batchSize [[buffer(3)]],
    constant uint& numFeatures [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < batchSize) {
        float sum_abs = 0.0f;
        uint base_idx = gid * numFeatures;
        for (uint f = 0; f < numFeatures; f++) {
            sum_abs += abs(predictions[base_idx + f] - targets[base_idx + f]);
        }
        loss[gid] = sum_abs / float(numFeatures);
    }
}

// Huber Loss forward: smooth L1 per batch sample
kernel void huber_loss_batch(
    device const float* predictions [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* loss [[buffer(2)]],
    constant float& delta [[buffer(3)]],
    constant uint& batchSize [[buffer(4)]],
    constant uint& numFeatures [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < batchSize) {
        float sum = 0.0f;
        uint base_idx = gid * numFeatures;
        for (uint f = 0; f < numFeatures; f++) {
            float d = predictions[base_idx + f] - targets[base_idx + f];
            float ad = abs(d);
            sum += (ad <= delta) ? (0.5f * d * d) : (delta * (ad - 0.5f * delta));
        }
        loss[gid] = sum / float(numFeatures);
    }
}

// NLL Loss forward: -log_probs[target_class] per batch sample (sparse targets as float)
kernel void nll_loss_batch(
    device const float* logProbs [[buffer(0)]],
    device const float* targets [[buffer(1)]],
    device float* loss [[buffer(2)]],
    constant uint& batchSize [[buffer(3)]],
    constant uint& numClasses [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < batchSize) {
        int tc = int(targets[gid]);
        loss[gid] = (tc >= 0 && tc < int(numClasses)) ? -logProbs[gid * numClasses + uint(tc)] : 0.0f;
    }
}
";

    #endregion

    #region Comparison and Selection

    /// <summary>
    /// Comparison and selection operation kernels.
    /// </summary>
    public const string ComparisonKernels = CommonHeader + @"

// Greater than comparison
kernel void greater_than(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = A[gid] > B[gid] ? 1.0f : 0.0f;
    }
}

// Less than comparison
kernel void less_than(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = A[gid] < B[gid] ? 1.0f : 0.0f;
    }
}

// Equal comparison
kernel void equal(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = abs(A[gid] - B[gid]) < EPSILON ? 1.0f : 0.0f;
    }
}

// Where (conditional select): C = condition ? A : B
kernel void where_kernel(
    device const float* condition [[buffer(0)]],
    device const float* A [[buffer(1)]],
    device const float* B [[buffer(2)]],
    device float* C [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        C[gid] = condition[gid] != 0.0f ? A[gid] : B[gid];
    }
}

// Not equal to scalar
kernel void not_equal_scalar(
    device const float* A [[buffer(0)]],
    device float* B [[buffer(1)]],
    constant float& scalar [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        uint ab = as_type<uint>(A[gid]);
        uint bb = as_type<uint>(scalar);
        uint aa = ab & 0x7FFFFFFFu;
        uint ba = bb & 0x7FFFFFFFu;
        bool equal = aa <= 0x7F800000u && ba <= 0x7F800000u
            && (ab == bb || ((aa | ba) == 0u));
        B[gid] = equal ? 0.0f : 1.0f;
    }
}

// TopK (simplified - finds top K values per row)
kernel void topk_values(
    device const float* input [[buffer(0)]],
    device float* values [[buffer(1)]],
    device int* indices [[buffer(2)]],
    constant uint& batch [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    constant uint& k [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= batch) return;

    uint offset = gid * size;

    // Simple selection sort for top K (not efficient for large K)
    // Production code would use a heap or parallel sort
    for (uint i = 0; i < k; i++) {
        float max_val = -INFINITY;
        int max_idx = -1;

        for (uint j = 0; j < size; j++) {
            float val = input[offset + j];
            bool already_selected = false;
            for (uint p = 0; p < i; p++) {
                if (indices[gid * k + p] == int(j)) {
                    already_selected = true;
                    break;
                }
            }
            if (!already_selected && val > max_val) {
                max_val = val;
                max_idx = int(j);
            }
        }

        values[gid * k + i] = max_val;
        indices[gid * k + i] = max_idx;
    }
}
";

    #endregion

    #region Random Number Generation

    /// <summary>
    /// Random number generation kernels.
    /// </summary>
    public const string RandomKernels = CommonHeader + @"

// Philox counter-based RNG (high quality, fast)
struct PhiloxState {
    uint4 counter;
    uint2 key;
};

inline uint mulhilo32(uint a, uint b, thread uint& hi) {
    ulong result = ulong(a) * ulong(b);
    hi = uint(result >> 32);
    return uint(result);
}

inline uint4 philox_round(uint4 counter, uint2 key) {
    uint hi0, hi1;
    uint lo0 = mulhilo32(0xD2511F53, counter.x, hi0);
    uint lo1 = mulhilo32(0xCD9E8D57, counter.z, hi1);

    return uint4(
        hi1 ^ counter.y ^ key.x,
        lo1,
        hi0 ^ counter.w ^ key.y,
        lo0
    );
}

inline uint4 philox4x32(uint4 counter, uint2 key) {
    counter = philox_round(counter, key);
    key.x += 0x9E3779B9;
    key.y += 0xBB67AE85;

    counter = philox_round(counter, key);
    key.x += 0x9E3779B9;
    key.y += 0xBB67AE85;

    counter = philox_round(counter, key);
    key.x += 0x9E3779B9;
    key.y += 0xBB67AE85;

    counter = philox_round(counter, key);
    key.x += 0x9E3779B9;
    key.y += 0xBB67AE85;

    return philox_round(counter, key);
}

inline float uint_to_uniform(uint x) {
    return float(x) * 2.3283064365386963e-10f; // x / 2^32
}

// Generate uniform random numbers [0, 1)
kernel void random_uniform(
    device float* output [[buffer(0)]],
    constant uint& seed [[buffer(1)]],
    constant uint& size [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        uint4 counter = uint4(gid, 0, 0, 0);
        uint2 key = uint2(seed, 0xDEADBEEF);
        uint4 result = philox4x32(counter, key);
        output[gid] = uint_to_uniform(result.x);
    }
}

// Generate normal random numbers using Box-Muller transform
kernel void random_normal(
    device float* output [[buffer(0)]],
    constant uint& seed [[buffer(1)]],
    constant float& mean [[buffer(2)]],
    constant float& std [[buffer(3)]],
    constant uint& size [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        uint pair_idx = gid / 2;
        bool is_second = (gid % 2) == 1;

        uint4 counter = uint4(pair_idx, 0, 0, 0);
        uint2 key = uint2(seed, 0xDEADBEEF);
        uint4 result = philox4x32(counter, key);

        float u1 = uint_to_uniform(result.x);
        float u2 = uint_to_uniform(result.y);

        // Avoid log(0)
        u1 = max(u1, 1e-7f);

        float radius = sqrt(-2.0f * log(u1));
        float theta = 2.0f * PI * u2;

        float z = is_second ? radius * sin(theta) : radius * cos(theta);
        output[gid] = mean + std * z;
    }
}

// Dropout mask generation
kernel void dropout_mask(
    device uchar* mask [[buffer(0)]],
    constant uint& seed [[buffer(1)]],
    constant float& keep_prob [[buffer(2)]],
    constant uint& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < size) {
        uint4 counter = uint4(gid, 0, 0, 0);
        uint2 key = uint2(seed, 0x12345678);
        uint4 result = philox4x32(counter, key);
        float rand = uint_to_uniform(result.x);
        mask[gid] = rand < keep_prob ? 1 : 0;
    }
}
";

    #endregion

    #region Gated Activations + Derivatives

    public static readonly string GatedActivationKernels = @"
#include <metal_stdlib>
using namespace metal;

kernel void glu_forward(device const float* input [[buffer(0)]],
                        device float* output [[buffer(1)]],
                        constant uint& outerSize [[buffer(2)]],
                        constant uint& halfDim [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    uint total = outerSize * halfDim;
    if (gid >= total) return;
    uint outer = gid / halfDim; uint d = gid % halfDim; uint fullDim = halfDim * 2;
    float value = input[outer * fullDim + d];
    float gate = input[outer * fullDim + halfDim + d];
    output[gid] = value * (1.0f / (1.0f + exp(-gate)));
}

kernel void geglu_forward(device const float* input [[buffer(0)]],
                          device float* output [[buffer(1)]],
                          constant uint& outerSize [[buffer(2)]],
                          constant uint& halfDim [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    uint total = outerSize * halfDim;
    if (gid >= total) return;
    uint outer = gid / halfDim; uint d = gid % halfDim; uint fullDim = halfDim * 2;
    float value = input[outer * fullDim + d];
    float gate = input[outer * fullDim + halfDim + d];
    // #775: activation on the GATE — out = value * GELU(gate) (was GELU(value)*gate).
    float g3 = gate * gate * gate;
    float gelu = 0.5f * gate * (1.0f + tanh(0.7978845608f * (gate + 0.044715f * g3)));
    output[gid] = value * gelu;
}

kernel void reglu_forward(device const float* input [[buffer(0)]],
                          device float* output [[buffer(1)]],
                          constant uint& outerSize [[buffer(2)]],
                          constant uint& halfDim [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    uint total = outerSize * halfDim;
    if (gid >= total) return;
    uint outer = gid / halfDim; uint d = gid % halfDim; uint fullDim = halfDim * 2;
    float value = input[outer * fullDim + d];
    float gate = input[outer * fullDim + halfDim + d];
    output[gid] = value * max(gate, 0.0f); // #775: act on gate
}

kernel void swiglu_forward(device const float* input [[buffer(0)]],
                           device float* output [[buffer(1)]],
                           constant uint& outerSize [[buffer(2)]],
                           constant uint& halfDim [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    uint total = outerSize * halfDim;
    if (gid >= total) return;
    uint outer = gid / halfDim; uint d = gid % halfDim; uint fullDim = halfDim * 2;
    float value = input[outer * fullDim + d];
    float gate = input[outer * fullDim + halfDim + d];
    float sig = 1.0f / (1.0f + exp(-gate)); // #775: act on gate
    output[gid] = value * (gate * sig);
}

kernel void relu_derivative(device const float* input [[buffer(0)]],
                            device float* output [[buffer(1)]],
                            constant uint& size [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= size) return;
    output[gid] = input[gid] > 0.0f ? 1.0f : 0.0f;
}

kernel void sigmoid_derivative(device const float* sig_out [[buffer(0)]],
                               device float* output [[buffer(1)]],
                               constant uint& size [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= size) return;
    float s = sig_out[gid]; output[gid] = s * (1.0f - s);
}

kernel void tanh_derivative(device const float* tanh_out [[buffer(0)]],
                            device float* output [[buffer(1)]],
                            constant uint& size [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= size) return;
    float t = tanh_out[gid]; output[gid] = 1.0f - t * t;
}
";

    #endregion

    #region Extended Reductions + Shape Ops

    public static readonly string ExtendedReductionKernels = @"
#include <metal_stdlib>
using namespace metal;

kernel void mean_axis(device const float* input [[buffer(0)]],
                      device float* output [[buffer(1)]],
                      constant uint& outerSize [[buffer(2)]],
                      constant uint& reduceSize [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= outerSize) return;
    float sum = 0.0f;
    uint base = gid * reduceSize;
    for (uint j = 0; j < reduceSize; j++) sum += input[base + j];
    output[gid] = sum / float(reduceSize);
}

kernel void variance_axis(device const float* input [[buffer(0)]],
                          device float* output [[buffer(1)]],
                          constant uint& outerSize [[buffer(2)]],
                          constant uint& reduceSize [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= outerSize) return;
    uint base = gid * reduceSize;
    float sum = 0.0f;
    for (uint j = 0; j < reduceSize; j++) sum += input[base + j];
    float mean = sum / float(reduceSize);
    float var_sum = 0.0f;
    for (uint j = 0; j < reduceSize; j++) { float d = input[base + j] - mean; var_sum += d * d; }
    output[gid] = var_sum / float(reduceSize);
}

kernel void std_axis(device const float* input [[buffer(0)]],
                     device float* output [[buffer(1)]],
                     constant uint& outerSize [[buffer(2)]],
                     constant uint& reduceSize [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid >= outerSize) return;
    uint base = gid * reduceSize;
    float sum = 0.0f;
    for (uint j = 0; j < reduceSize; j++) sum += input[base + j];
    float mean = sum / float(reduceSize);
    float var_sum = 0.0f;
    for (uint j = 0; j < reduceSize; j++) { float d = input[base + j] - mean; var_sum += d * d; }
    output[gid] = sqrt(var_sum / float(reduceSize));
}

kernel void norm_axis(device const float* input [[buffer(0)]],
                      device float* output [[buffer(1)]],
                      constant uint& outerSize [[buffer(2)]],
                      constant uint& reduceSize [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= outerSize) return;
    uint base = gid * reduceSize;
    float sum_sq = 0.0f;
    for (uint j = 0; j < reduceSize; j++) { float v = input[base + j]; sum_sq += v * v; }
    output[gid] = sqrt(sum_sq);
}

kernel void logsumexp_axis(device const float* input [[buffer(0)]],
                           device float* output [[buffer(1)]],
                           constant uint& outerSize [[buffer(2)]],
                           constant uint& reduceSize [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= outerSize) return;
    uint base = gid * reduceSize;
    float max_val = -INFINITY;
    for (uint j = 0; j < reduceSize; j++) max_val = max(max_val, input[base + j]);
    float sum_exp = 0.0f;
    for (uint j = 0; j < reduceSize; j++) sum_exp += exp(input[base + j] - max_val);
    output[gid] = max_val + log(sum_exp);
}

kernel void log_softmax(device const float* input [[buffer(0)]],
                        device float* output [[buffer(1)]],
                        constant uint& outerSize [[buffer(2)]],
                        constant uint& innerSize [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= outerSize) return;
    uint base = gid * innerSize;
    float max_val = -INFINITY;
    for (uint j = 0; j < innerSize; j++) max_val = max(max_val, input[base + j]);
    float sum_exp = 0.0f;
    for (uint j = 0; j < innerSize; j++) sum_exp += exp(input[base + j] - max_val);
    float log_sum = log(sum_exp);
    for (uint j = 0; j < innerSize; j++) output[base + j] = input[base + j] - max_val - log_sum;
}

kernel void eye_kernel(device float* output [[buffer(0)]],
                       constant uint& n [[buffer(1)]],
                       uint gid [[thread_position_in_grid]]) {
    if (gid >= n * n) return;
    output[gid] = (gid / n == gid % n) ? 1.0f : 0.0f;
}

kernel void one_hot_kernel(device const float* indices [[buffer(0)]],
                           device float* output [[buffer(1)]],
                           constant uint& batchSize [[buffer(2)]],
                           constant uint& numClasses [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= batchSize * numClasses) return;
    uint b = gid / numClasses; uint c = gid % numClasses;
    // The index truncated toward zero, as CUDA and OpenCL's (int) cast; uint() of a negative float is undefined, so
    // a negative (ignore-index -1) or NaN index selects nothing instead of whatever the conversion gives.
    float t = trunc(indices[b]);
    output[gid] = (t >= 0.0f && t < float(numClasses) && uint(t) == c) ? 1.0f : 0.0f;
}

kernel void outer_product(device const float* a [[buffer(0)]],
                          device const float* b [[buffer(1)]],
                          device float* output [[buffer(2)]],
                          constant uint& M [[buffer(3)]],
                          constant uint& N [[buffer(4)]],
                          uint gid [[thread_position_in_grid]]) {
    if (gid >= M * N) return;
    output[gid] = a[gid / N] * b[gid % N];
}

kernel void cosine_similarity(device const float* a [[buffer(0)]],
                              device const float* b [[buffer(1)]],
                              device float* output [[buffer(2)]],
                              constant uint& batchSize [[buffer(3)]],
                              constant uint& dim [[buffer(4)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= batchSize) return;
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (uint i = 0; i < dim; i++) {
        float ai = a[gid * dim + i]; float bi = b[gid * dim + i];
        dot += ai * bi; na += ai * ai; nb += bi * bi;
    }
    output[gid] = dot / (sqrt(na) * sqrt(nb) + 1e-8f);
}
";

    #endregion

    public static readonly string DotProductKernels = @"
#include <metal_stdlib>
using namespace metal;

// Pass 1: each threadgroup computes a partial dot product using shared memory reduction.
// output[threadgroup_id] = partial sum for that group's range of elements.
kernel void dot_product(device const float* a [[buffer(0)]],
                        device const float* b [[buffer(1)]],
                        device float* output [[buffer(2)]],
                        constant uint& size [[buffer(3)]],
                        threadgroup float* shared [[threadgroup(0)]],
                        uint gid [[thread_position_in_grid]],
                        uint lid [[thread_position_in_threadgroup]],
                        uint tgSize [[threads_per_threadgroup]],
                        uint tgId [[threadgroup_position_in_grid]]) {
    float sum = 0.0f;
    for (uint i = gid; i < size; i += tgSize * ((size + tgSize - 1) / tgSize)) {
        if (i < size) sum += a[i] * b[i];
    }
    shared[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s_active = tgSize, s = (tgSize + 1) / 2; s > 0; s_active = s, s = (s > 1) ? (s + 1) / 2 : 0) {
        if (lid < s && lid + s < s_active) shared[lid] += shared[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) output[tgId] = shared[0];
}

// Pass 2: reduce partial sums from Pass 1 into a single scalar.
kernel void reduce_partial_sums(device const float* partials [[buffer(0)]],
                                device float* output [[buffer(1)]],
                                constant uint& count [[buffer(2)]],
                                threadgroup float* shared [[threadgroup(0)]],
                                uint lid [[thread_position_in_threadgroup]],
                                uint tgSize [[threads_per_threadgroup]]) {
    float sum = 0.0f;
    for (uint i = lid; i < count; i += tgSize) sum += partials[i];
    shared[lid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s_active = tgSize, s = (tgSize + 1) / 2; s > 0; s_active = s, s = (s > 1) ? (s + 1) / 2 : 0) {
        if (lid < s && lid + s < s_active) shared[lid] += shared[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lid == 0) output[0] = shared[0];
}

kernel void batched_dot_product(device const float* a [[buffer(0)]],
                                device const float* b [[buffer(1)]],
                                device float* output [[buffer(2)]],
                                constant uint& batchSize [[buffer(3)]],
                                constant uint& dim [[buffer(4)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= batchSize) return;
    float sum = 0.0f;
    for (uint i = 0; i < dim; i++) sum += a[gid * dim + i] * b[gid * dim + i];
    output[gid] = sum;
}

// Strided dot product: computes dot(a[0..aSize-1], b[bOffset + i*bStride]) for windowed access.
kernel void strided_dot_product(device const float* a [[buffer(0)]],
                                device const float* b [[buffer(1)]],
                                device float* output [[buffer(2)]],
                                constant uint& aSize [[buffer(3)]],
                                constant uint& bSize [[buffer(4)]],
                                constant uint& bOffset [[buffer(5)]],
                                constant uint& bStride [[buffer(6)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= 1) return;
    float sum = 0.0f;
    for (uint i = 0; i < aSize; i++) {
        uint bIdx = bOffset + i * bStride;
        float bVal = (bIdx < bSize) ? b[bIdx] : 0.0f;
        sum += a[i] * bVal;
    }
    output[0] = sum;
}
";

    public const string HyperbolicKernels = CommonHeader + @"
// =================================================================
// Poincare Ball Model - Hyperbolic Geometry Operations
// =================================================================

kernel void poincare_project(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& batchSize [[buffer(2)]],
    constant uint& dim [[buffer(3)]],
    constant float& curvature [[buffer(4)]],
    constant float& epsilon [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= batchSize) return;
    uint off = gid * dim;
    float sqNorm = 0.0f;
    for (uint d = 0; d < dim; d++) sqNorm += input[off + d] * input[off + d];
    float maxNorm = 1.0f / sqrt(curvature) - epsilon;
    float maxNormSq = maxNorm * maxNorm;
    float scale = sqNorm >= maxNormSq ? maxNorm / sqrt(sqNorm) : 1.0f;
    for (uint d = 0; d < dim; d++) output[off + d] = input[off + d] * scale;
}

kernel void mobius_add(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& batchSize [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& curvature [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= batchSize) return;
    uint off = gid * dim;
    float c = curvature;
    float xSq = 0.0f, ySq = 0.0f, xy = 0.0f;
    for (uint d = 0; d < dim; d++) {
        float xv = x[off + d], yv = y[off + d];
        xSq += xv * xv; ySq += yv * yv; xy += xv * yv;
    }
    float denom = 1.0f + 2.0f * c * xy + c * c * xSq * ySq;
    denom = max(abs(denom), 1e-10f);
    float numX = 1.0f + 2.0f * c * xy + c * ySq;
    float numY = 1.0f - c * xSq;
    for (uint d = 0; d < dim; d++)
        output[off + d] = (numX * x[off + d] + numY * y[off + d]) / denom;
}

kernel void poincare_exp_map(
    device const float* basePoint [[buffer(0)]],
    device const float* tangentVec [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& batchSize [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& curvature [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= batchSize) return;
    uint off = gid * dim;
    float c = curvature;
    float sqrtC = sqrt(c);
    float bpSq = 0.0f, tvSq = 0.0f;
    for (uint d = 0; d < dim; d++) {
        bpSq += basePoint[off + d] * basePoint[off + d];
        tvSq += tangentVec[off + d] * tangentVec[off + d];
    }
    float tvNorm = sqrt(max(tvSq, 1e-20f));
    float lambda = 2.0f / max(1.0f - c * bpSq, 1e-10f);
    if (tvNorm < 1e-10f) {
        for (uint d = 0; d < dim; d++) output[off + d] = basePoint[off + d];
        return;
    }
    float t = tanh(sqrtC * lambda * tvNorm / 2.0f) / (sqrtC * tvNorm);
    float sSq = 0.0f, bs = 0.0f;
    for (uint d = 0; d < dim; d++) {
        float sv = t * tangentVec[off + d];
        sSq += sv * sv;
        bs += basePoint[off + d] * sv;
    }
    float denom = 1.0f + 2.0f * c * bs + c * c * bpSq * sSq;
    denom = max(abs(denom), 1e-10f);
    float numX = 1.0f + 2.0f * c * bs + c * sSq;
    float numY = 1.0f - c * bpSq;
    for (uint d = 0; d < dim; d++)
        output[off + d] = (numX * basePoint[off + d] + numY * t * tangentVec[off + d]) / denom;
}

kernel void poincare_distance(
    device const float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& batchSize [[buffer(3)]],
    constant uint& dim [[buffer(4)]],
    constant float& curvature [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= batchSize) return;
    uint off = gid * dim;
    float c = curvature;
    float diffSq = 0.0f, xSq = 0.0f, ySq = 0.0f;
    for (uint d = 0; d < dim; d++) {
        float diff = x[off + d] - y[off + d];
        diffSq += diff * diff;
        xSq += x[off + d] * x[off + d];
        ySq += y[off + d] * y[off + d];
    }
    float denomX = max(abs(1.0f - c * xSq), 1e-10f);
    float denomY = max(abs(1.0f - c * ySq), 1e-10f);
    float arg = max(1.0f + 2.0f * c * diffSq / (denomX * denomY), 1.0f);
    output[gid] = log(arg + sqrt(max(arg * arg - 1.0f, 0.0f))) / sqrt(c);
}
";

    public const string OctonionKernels = CommonHeader + @"
// =================================================================
// Octonion Algebra Operations
// =================================================================

kernel void octonion_multiply(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant uint& count [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= count) return;
    uint o = gid * 8;
    float a0=a[o],a1=a[o+1],a2=a[o+2],a3=a[o+3],a4=a[o+4],a5=a[o+5],a6=a[o+6],a7=a[o+7];
    float b0=b[o],b1=b[o+1],b2=b[o+2],b3=b[o+3],b4=b[o+4],b5=b[o+5],b6=b[o+6],b7=b[o+7];
    output[o+0]=a0*b0-a1*b1-a2*b2-a3*b3-a4*b4-a5*b5-a6*b6-a7*b7;
    output[o+1]=a0*b1+a1*b0+a2*b3-a3*b2+a4*b5-a5*b4-a6*b7+a7*b6;
    output[o+2]=a0*b2-a1*b3+a2*b0+a3*b1+a4*b6+a5*b7-a6*b4-a7*b5;
    output[o+3]=a0*b3+a1*b2-a2*b1+a3*b0+a4*b7-a5*b6+a6*b5-a7*b4;
    output[o+4]=a0*b4-a1*b5-a2*b6-a3*b7+a4*b0+a5*b1+a6*b2+a7*b3;
    output[o+5]=a0*b5+a1*b4-a2*b7+a3*b6-a4*b1+a5*b0-a6*b3+a7*b2;
    output[o+6]=a0*b6+a1*b7+a2*b4-a3*b5-a4*b2+a5*b3+a6*b0-a7*b1;
    output[o+7]=a0*b7-a1*b6+a2*b5+a3*b4-a4*b3-a5*b2+a6*b1+a7*b0;
}

// Octonion helper function for linear forward kernel
void oct_mul(float a0,float a1,float a2,float a3,float a4,float a5,float a6,float a7,
             float b0,float b1,float b2,float b3,float b4,float b5,float b6,float b7,
             thread float& r0,thread float& r1,thread float& r2,thread float& r3,
             thread float& r4,thread float& r5,thread float& r6,thread float& r7) {
    r0=a0*b0-a1*b1-a2*b2-a3*b3-a4*b4-a5*b5-a6*b6-a7*b7;
    r1=a0*b1+a1*b0+a2*b3-a3*b2+a4*b5-a5*b4-a6*b7+a7*b6;
    r2=a0*b2-a1*b3+a2*b0+a3*b1+a4*b6+a5*b7-a6*b4-a7*b5;
    r3=a0*b3+a1*b2-a2*b1+a3*b0+a4*b7-a5*b6+a6*b5-a7*b4;
    r4=a0*b4-a1*b5-a2*b6-a3*b7+a4*b0+a5*b1+a6*b2+a7*b3;
    r5=a0*b5+a1*b4-a2*b7+a3*b6-a4*b1+a5*b0-a6*b3+a7*b2;
    r6=a0*b6+a1*b7+a2*b4-a3*b5-a4*b2+a5*b3+a6*b0-a7*b1;
    r7=a0*b7-a1*b6+a2*b5+a3*b4-a4*b3-a5*b2+a6*b1+a7*b0;
}

kernel void octonion_linear_forward(
    device const float* input [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const float* biases [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& batchSize [[buffer(4)]],
    constant uint& inputFeatures [[buffer(5)]],
    constant uint& outputFeatures [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batchSize * outputFeatures;
    if (gid >= total) return;
    uint b = gid / outputFeatures;
    uint o = gid % outputFeatures;
    float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
    for (uint i = 0; i < inputFeatures; i++) {
        uint wi = (o * inputFeatures + i) * 8;
        uint ii = (b * inputFeatures + i) * 8;
        float r0,r1,r2,r3,r4,r5,r6,r7;
        oct_mul(weights[wi],weights[wi+1],weights[wi+2],weights[wi+3],
                weights[wi+4],weights[wi+5],weights[wi+6],weights[wi+7],
                input[ii],input[ii+1],input[ii+2],input[ii+3],
                input[ii+4],input[ii+5],input[ii+6],input[ii+7],
                r0,r1,r2,r3,r4,r5,r6,r7);
        s0+=r0;s1+=r1;s2+=r2;s3+=r3;s4+=r4;s5+=r5;s6+=r6;s7+=r7;
    }
    uint bo = o * 8;
    uint oo = (b * outputFeatures + o) * 8;
    output[oo]=s0+biases[bo]; output[oo+1]=s1+biases[bo+1];
    output[oo+2]=s2+biases[bo+2]; output[oo+3]=s3+biases[bo+3];
    output[oo+4]=s4+biases[bo+4]; output[oo+5]=s5+biases[bo+5];
    output[oo+6]=s6+biases[bo+6]; output[oo+7]=s7+biases[bo+7];
}

kernel void octonion_linear_backward_biases(
    device const float* gradOutput [[buffer(0)]],
    device float* gradBiases [[buffer(1)]],
    constant uint& batchSize [[buffer(2)]],
    constant uint& outputFeatures [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= outputFeatures) return;
    for (uint c = 0; c < 8; c++) {
        float sum = 0.0f;
        for (uint b = 0; b < batchSize; b++)
            sum += gradOutput[(b * outputFeatures + gid) * 8 + c];
        gradBiases[gid * 8 + c] = sum;
    }
}

kernel void octonion_linear_backward_input(
    device const float* gradOutput [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device float* gradInput [[buffer(2)]],
    constant uint& batchSize [[buffer(3)]],
    constant uint& inputFeatures [[buffer(4)]],
    constant uint& outputFeatures [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batchSize * inputFeatures;
    if (gid >= total) return;
    uint b = gid / inputFeatures;
    uint i = gid % inputFeatures;
    float ga0=0,ga1=0,ga2=0,ga3=0,ga4=0,ga5=0,ga6=0,ga7=0;
    for (uint o = 0; o < outputFeatures; o++) {
        uint goOff = (b * outputFeatures + o) * 8;
        uint wOff = (o * inputFeatures + i) * 8;
        float w0=weights[wOff],w1=weights[wOff+1],w2=weights[wOff+2],w3=weights[wOff+3],
              w4=weights[wOff+4],w5=weights[wOff+5],w6=weights[wOff+6],w7=weights[wOff+7];
        float g0=gradOutput[goOff],g1=gradOutput[goOff+1],g2=gradOutput[goOff+2],g3=gradOutput[goOff+3],
              g4=gradOutput[goOff+4],g5=gradOutput[goOff+5],g6=gradOutput[goOff+6],g7=gradOutput[goOff+7];
        ga0+=g0*w0+g1*w1+g2*w2+g3*w3+g4*w4+g5*w5+g6*w6+g7*w7;
        ga1+=g0*(-w1)+g1*w0+g2*w3+g3*(-w2)+g4*w5+g5*(-w4)+g6*(-w7)+g7*w6;
        ga2+=g0*(-w2)+g1*(-w3)+g2*w0+g3*w1+g4*w6+g5*w7+g6*(-w4)+g7*(-w5);
        ga3+=g0*(-w3)+g1*w2+g2*(-w1)+g3*w0+g4*w7+g5*(-w6)+g6*w5+g7*(-w4);
        ga4+=g0*(-w4)+g1*(-w5)+g2*(-w6)+g3*(-w7)+g4*w0+g5*w1+g6*w2+g7*w3;
        ga5+=g0*(-w5)+g1*w4+g2*(-w7)+g3*w6+g4*(-w1)+g5*w0+g6*(-w3)+g7*w2;
        ga6+=g0*(-w6)+g1*w7+g2*w4+g3*(-w5)+g4*(-w2)+g5*w3+g6*w0+g7*(-w1);
        ga7+=g0*(-w7)+g1*(-w6)+g2*w5+g3*w4+g4*(-w3)+g5*(-w2)+g6*w1+g7*w0;
    }
    uint giOff = (b * inputFeatures + i) * 8;
    gradInput[giOff]=ga0; gradInput[giOff+1]=ga1; gradInput[giOff+2]=ga2; gradInput[giOff+3]=ga3;
    gradInput[giOff+4]=ga4; gradInput[giOff+5]=ga5; gradInput[giOff+6]=ga6; gradInput[giOff+7]=ga7;
}

kernel void octonion_linear_forward_fused_relu(
    device const float* input [[buffer(0)]],
    device const float* weights [[buffer(1)]],
    device const float* biases [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant uint& batchSize [[buffer(4)]],
    constant uint& inputFeatures [[buffer(5)]],
    constant uint& outputFeatures [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = batchSize * outputFeatures;
    if (gid >= total) return;
    uint b = gid / outputFeatures;
    uint o = gid % outputFeatures;
    float s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0;
    for (uint i = 0; i < inputFeatures; i++) {
        uint wi = (o * inputFeatures + i) * 8;
        uint ii = (b * inputFeatures + i) * 8;
        float r0,r1,r2,r3,r4,r5,r6,r7;
        oct_mul(weights[wi],weights[wi+1],weights[wi+2],weights[wi+3],
                weights[wi+4],weights[wi+5],weights[wi+6],weights[wi+7],
                input[ii],input[ii+1],input[ii+2],input[ii+3],
                input[ii+4],input[ii+5],input[ii+6],input[ii+7],
                r0,r1,r2,r3,r4,r5,r6,r7);
        s0+=r0;s1+=r1;s2+=r2;s3+=r3;s4+=r4;s5+=r5;s6+=r6;s7+=r7;
    }
    uint bo = o * 8;
    uint oo = (b * outputFeatures + o) * 8;
    output[oo]=max(s0+biases[bo],0.0f); output[oo+1]=max(s1+biases[bo+1],0.0f);
    output[oo+2]=max(s2+biases[bo+2],0.0f); output[oo+3]=max(s3+biases[bo+3],0.0f);
    output[oo+4]=max(s4+biases[bo+4],0.0f); output[oo+5]=max(s5+biases[bo+5],0.0f);
    output[oo+6]=max(s6+biases[bo+6],0.0f); output[oo+7]=max(s7+biases[bo+7],0.0f);
}

kernel void octonion_linear_backward_weights(
    device const float* gradOutput [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device float* gradWeights [[buffer(2)]],
    constant uint& batchSize [[buffer(3)]],
    constant uint& inputFeatures [[buffer(4)]],
    constant uint& outputFeatures [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = outputFeatures * inputFeatures;
    if (gid >= total) return;
    uint o = gid / inputFeatures;
    uint i = gid % inputFeatures;
    // Full Jacobian transpose of d(w*a)/dw from octonion multiplication table
    float gw0=0,gw1=0,gw2=0,gw3=0,gw4=0,gw5=0,gw6=0,gw7=0;
    for (uint b = 0; b < batchSize; b++) {
        uint inOff = (b * inputFeatures + i) * 8;
        uint goOff = (b * outputFeatures + o) * 8;
        float a0=input[inOff],a1=input[inOff+1],a2=input[inOff+2],a3=input[inOff+3],
              a4=input[inOff+4],a5=input[inOff+5],a6=input[inOff+6],a7=input[inOff+7];
        float g0=gradOutput[goOff],g1=gradOutput[goOff+1],g2=gradOutput[goOff+2],g3=gradOutput[goOff+3],
              g4=gradOutput[goOff+4],g5=gradOutput[goOff+5],g6=gradOutput[goOff+6],g7=gradOutput[goOff+7];
        gw0+=g0*a0+g1*a1+g2*a2+g3*a3+g4*a4+g5*a5+g6*a6+g7*a7;
        gw1+=g0*(-a1)+g1*a0+g2*(-a3)+g3*a2+g4*(-a5)+g5*a4+g6*a7+g7*(-a6);
        gw2+=g0*(-a2)+g1*a3+g2*a0+g3*(-a1)+g4*(-a6)+g5*(-a7)+g6*a4+g7*a5;
        gw3+=g0*(-a3)+g1*(-a2)+g2*a1+g3*a0+g4*(-a7)+g5*a6+g6*(-a5)+g7*a4;
        gw4+=g0*(-a4)+g1*a5+g2*a6+g3*a7+g4*a0+g5*(-a1)+g6*(-a2)+g7*(-a3);
        gw5+=g0*(-a5)+g1*(-a4)+g2*a7+g3*(-a6)+g4*a1+g5*a0+g6*a3+g7*(-a2);
        gw6+=g0*(-a6)+g1*(-a7)+g2*(-a4)+g3*a5+g4*a2+g5*(-a3)+g6*a0+g7*a1;
        gw7+=g0*(-a7)+g1*a6+g2*(-a5)+g3*(-a4)+g4*a3+g5*a2+g6*(-a1)+g7*a0;
    }
    uint gwOff = (o * inputFeatures + i) * 8;
    gradWeights[gwOff]=gw0; gradWeights[gwOff+1]=gw1; gradWeights[gwOff+2]=gw2; gradWeights[gwOff+3]=gw3;
    gradWeights[gwOff+4]=gw4; gradWeights[gwOff+5]=gw5; gradWeights[gwOff+6]=gw6; gradWeights[gwOff+7]=gw7;
}
";

    #region Fused Linear Kernels

    // Paged-attention decode (P1). K/V in a physical block pool [maxBlocks, blockSize, heads, headDim];
    // a block table maps logical -> physical block id. Single-query online-softmax; headDim <= 256.
    public const string PagedAttentionKernels = CommonHeader + @"
kernel void paged_attention_decode(
    device const float* q [[buffer(0)]],
    device const float* kcache [[buffer(1)]],
    device const float* vcache [[buffer(2)]],
    device const int* blockTable [[buffer(3)]],
    device float* outbuf [[buffer(4)]],
    constant int& heads [[buffer(5)]],
    constant int& headDim [[buffer(6)]],
    constant int& blockSize [[buffer(7)]],
    constant int& seqLen [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint gid [[thread_position_in_grid]])
{
    int h = int(gid);
    if (h >= heads) return;
    float acc[256];
    for (int d = 0; d < headDim; ++d) acc[d] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int t = 0; t < seqLen; ++t) {
        int blk = blockTable[t / blockSize];
        int pos = t % blockSize;
        int base = ((blk * blockSize + pos) * heads + h) * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; ++d) dot += q[h*headDim+d] * kcache[base+d];
        float logit = dot * scale;
        float new_m = fmax(m, logit);
        float corr = exp(m - new_m);
        float p = exp(logit - new_m);
        l = l * corr + p;
        for (int d = 0; d < headDim; ++d) acc[d] = acc[d] * corr + p * vcache[base+d];
        m = new_m;
    }
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = 0; d < headDim; ++d) outbuf[h*headDim+d] = acc[d] * inv;
}

// Prefill / multi-query paged attention with causal masking. One thread per (query, head).
kernel void paged_attention_prefill(
    device const float* q [[buffer(0)]],
    device const float* kcache [[buffer(1)]],
    device const float* vcache [[buffer(2)]],
    device const int* blockTable [[buffer(3)]],
    device float* outbuf [[buffer(4)]],
    constant int& heads [[buffer(5)]],
    constant int& headDim [[buffer(6)]],
    constant int& blockSize [[buffer(7)]],
    constant int& numQueries [[buffer(8)]],
    constant int& startPos [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    int idx = int(gid);
    int total = numQueries * heads;
    if (idx >= total) return;
    int qi = idx / heads;
    int h = idx % heads;
    int keyLen = startPos + qi + 1;
    int qbase = (qi * heads + h) * headDim;
    float acc[256];
    for (int d = 0; d < headDim; ++d) acc[d] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int t = 0; t < keyLen; ++t) {
        int blk = blockTable[t / blockSize];
        int pos = t % blockSize;
        int base = ((blk * blockSize + pos) * heads + h) * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; ++d) dot += q[qbase + d] * kcache[base + d];
        float logit = dot * scale;
        float new_m = fmax(m, logit);
        float corr = exp(m - new_m);
        float p = exp(logit - new_m);
        l = l * corr + p;
        for (int d = 0; d < headDim; ++d) acc[d] = acc[d] * corr + p * vcache[base + d];
        m = new_m;
    }
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = 0; d < headDim; ++d) outbuf[qbase + d] = acc[d] * inv;
}

// GQA decode: query head h shares KV head h/(heads/kvHeads); K/V pool [maxBlocks,blockSize,kvHeads,headDim].
kernel void paged_attention_decode_gqa(
    device const float* q [[buffer(0)]],
    device const float* kcache [[buffer(1)]],
    device const float* vcache [[buffer(2)]],
    device const int* blockTable [[buffer(3)]],
    device float* outbuf [[buffer(4)]],
    constant int& heads [[buffer(5)]],
    constant int& kvHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant int& blockSize [[buffer(8)]],
    constant int& seqLen [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint gid [[thread_position_in_grid]])
{
    int h = int(gid);
    if (h >= heads) return;
    int kvHead = h / (heads / kvHeads);
    float acc[256];
    for (int d = 0; d < headDim; ++d) acc[d] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int t = 0; t < seqLen; ++t) {
        int blk = blockTable[t / blockSize];
        int pos = t % blockSize;
        int base = ((blk * blockSize + pos) * kvHeads + kvHead) * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; ++d) dot += q[h*headDim+d] * kcache[base+d];
        float logit = dot * scale;
        float new_m = fmax(m, logit);
        float corr = exp(m - new_m);
        float p = exp(logit - new_m);
        l = l * corr + p;
        for (int d = 0; d < headDim; ++d) acc[d] = acc[d] * corr + p * vcache[base+d];
        m = new_m;
    }
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = 0; d < headDim; ++d) outbuf[h*headDim+d] = acc[d] * inv;
}

// GQA prefill: causal multi-query with grouped KV heads.
kernel void paged_attention_prefill_gqa(
    device const float* q [[buffer(0)]],
    device const float* kcache [[buffer(1)]],
    device const float* vcache [[buffer(2)]],
    device const int* blockTable [[buffer(3)]],
    device float* outbuf [[buffer(4)]],
    constant int& heads [[buffer(5)]],
    constant int& kvHeads [[buffer(6)]],
    constant int& headDim [[buffer(7)]],
    constant int& blockSize [[buffer(8)]],
    constant int& numQueries [[buffer(9)]],
    constant int& startPos [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint gid [[thread_position_in_grid]])
{
    int idx = int(gid);
    int total = numQueries * heads;
    if (idx >= total) return;
    int qi = idx / heads;
    int h = idx % heads;
    int kvHead = h / (heads / kvHeads);
    int keyLen = startPos + qi + 1;
    int qbase = (qi * heads + h) * headDim;
    float acc[256];
    for (int d = 0; d < headDim; ++d) acc[d] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int t = 0; t < keyLen; ++t) {
        int blk = blockTable[t / blockSize];
        int pos = t % blockSize;
        int base = ((blk * blockSize + pos) * kvHeads + kvHead) * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; ++d) dot += q[qbase + d] * kcache[base + d];
        float logit = dot * scale;
        float new_m = fmax(m, logit);
        float corr = exp(m - new_m);
        float p = exp(logit - new_m);
        l = l * corr + p;
        for (int d = 0; d < headDim; ++d) acc[d] = acc[d] * corr + p * vcache[base + d];
        m = new_m;
    }
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = 0; d < headDim; ++d) outbuf[qbase + d] = acc[d] * inv;
}
";

    // Fused decode attention (P2, FlashDecoding). Single-query attention over contiguous K/V
    // [seqLen, kvHeads, headDim]; sequence split across threads (pass 1) then merged per head (pass 2)
    // with the online-softmax combine. GQA via kvHead = h/(heads/kvHeads). headDim <= 256.
    public const string FlashDecodeKernels = CommonHeader + @"
kernel void flash_decode_partial(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device float* partialM [[buffer(3)]],
    device float* partialL [[buffer(4)]],
    device float* partialAcc [[buffer(5)]],
    constant int& heads [[buffer(6)]],
    constant int& kvHeads [[buffer(7)]],
    constant int& headDim [[buffer(8)]],
    constant int& seqLen [[buffer(9)]],
    constant int& splits [[buffer(10)]],
    constant int& splitLen [[buffer(11)]],
    constant float& scale [[buffer(12)]],
    uint gid [[thread_position_in_grid]])
{
    int idx = int(gid);
    int total = heads * splits;
    if (idx >= total) return;
    int h = idx / splits;
    int s = idx % splits;
    int kvHead = h / (heads / kvHeads);
    int start = s * splitLen;
    int end = start + splitLen;
    if (end > seqLen) end = seqLen;
    float acc[256];
    for (int d = 0; d < headDim; ++d) acc[d] = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;
    for (int t = start; t < end; ++t) {
        int kb = (t * kvHeads + kvHead) * headDim;
        float dot = 0.0f;
        for (int d = 0; d < headDim; ++d) dot += q[h*headDim+d] * k[kb+d];
        float logit = dot * scale;
        float new_m = fmax(m, logit);
        float corr = exp(m - new_m);
        float p = exp(logit - new_m);
        l = l * corr + p;
        for (int d = 0; d < headDim; ++d) acc[d] = acc[d] * corr + p * v[kb+d];
        m = new_m;
    }
    partialM[idx] = m;
    partialL[idx] = l;
    int accBase = idx * headDim;
    for (int d = 0; d < headDim; ++d) partialAcc[accBase + d] = acc[d];
}

kernel void flash_decode_reduce(
    device const float* partialM [[buffer(0)]],
    device const float* partialL [[buffer(1)]],
    device const float* partialAcc [[buffer(2)]],
    device float* outbuf [[buffer(3)]],
    constant int& heads [[buffer(4)]],
    constant int& headDim [[buffer(5)]],
    constant int& splits [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    int h = int(gid);
    if (h >= heads) return;
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        float ms = partialM[h*splits+s];
        if (ms > m) m = ms;
    }
    float acc[256];
    for (int d = 0; d < headDim; ++d) acc[d] = 0.0f;
    float l = 0.0f;
    for (int s = 0; s < splits; ++s) {
        int idx = h*splits+s;
        float ls = partialL[idx];
        if (ls <= 0.0f) continue;
        float w = exp(partialM[idx] - m);
        l += ls * w;
        int accBase = idx * headDim;
        for (int d = 0; d < headDim; ++d) acc[d] += partialAcc[accBase + d] * w;
    }
    float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (int d = 0; d < headDim; ++d) outbuf[h*headDim+d] = acc[d] * inv;
}
";

    // Weight-only fused dequant-GEMM (P0). Contract matches FusedDequantMatmulKernels: C[M,N] =
    // act[M,K] . dequant(W[K,N]); symmetric scales, per-tensor (scaleCount==1) or per-group over flat
    // k*N. Integer weights (int8 / unpacked int4) are device const int*; fp8 uses the raw e4m3 byte.
    public const string QuantGemmKernels = CommonHeader + @"
inline float decode_e4m3(uint raw){
    uint r = raw & 0xFFu;
    if ((r & 0x7Fu) == 0x7Fu) return as_type<float>(0x7FC00000u);
    if ((r & 0x7Fu) == 0u) return 0.0f;
    uint sign=(r&0x80u)>>7, exp4=(r&0x78u)>>3, m3=(r&0x07u);
    if (exp4 == 0u) { float v = float(m3) * 0.001953125f; return sign ? -v : v; }
    int exp32=int(exp4)-7+127;
    uint bits=(sign<<31)|(uint(exp32 & 0xFF)<<23)|(m3<<20);
    return as_type<float>(bits);
}

kernel void dequant_gemm_int(
    device const float* act [[buffer(0)]],
    device const int* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* outbuf [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& groupSize [[buffer(7)]],
    constant int& scaleCount [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    int idx = int(gid);
    if (idx >= M * N) return;
    int i = idx / N; int j = idx % N;
    float acc = 0.0f;
    if (scaleCount == 1) {
        float s = scales[0];
        for (int k = 0; k < K; ++k) acc += act[i*K+k] * float(w[k*N+j]);
        acc *= s;
    } else {
        for (int k = 0; k < K; ++k) { int flat = k*N+j; acc += act[i*K+k] * float(w[flat]) * scales[flat/groupSize]; }
    }
    outbuf[idx] = acc;
}

kernel void dequant_gemm_fp8(
    device const float* act [[buffer(0)]],
    device const int* w [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* outbuf [[buffer(3)]],
    constant int& M [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& groupSize [[buffer(7)]],
    constant int& scaleCount [[buffer(8)]],
    uint gid [[thread_position_in_grid]])
{
    int idx = int(gid);
    if (idx >= M * N) return;
    int i = idx / N; int j = idx % N;
    float acc = 0.0f;
    if (scaleCount == 1) {
        float s = scales[0];
        for (int k = 0; k < K; ++k) acc += act[i*K+k] * decode_e4m3(uint(w[k*N+j]));
        acc *= s;
    } else {
        for (int k = 0; k < K; ++k) { int flat = k*N+j; acc += act[i*K+k] * decode_e4m3(uint(w[flat])) * scales[flat/groupSize]; }
    }
    outbuf[idx] = acc;
}
";

    public const string FusedLinearKernels = CommonHeader + @"
inline float act_relu(float x) { return max(x, 0.0f); }
inline float act_tanh_fn(float x) { return tanh(x); }
inline float act_gelu(float x) { return 0.5f * x * (1.0f + tanh(SQRT_2_OVER_PI * (x + GELU_COEF * x * x * x))); }
inline float act_swish(float x) { return x * sigmoid(x); }

kernel void fused_linear_relu(
    device const float* input [[buffer(0)]], device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* output [[buffer(3)]],
    constant int& batchSize [[buffer(4)]], constant int& inFeatures [[buffer(5)]],
    constant int& outFeatures [[buffer(6)]], uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= batchSize * outFeatures) return;
    int b = (int)idx / outFeatures, j = (int)idx % outFeatures;
    float sum = bias[j];
    for (int k = 0; k < inFeatures; k++) sum += input[b * inFeatures + k] * weight[k * outFeatures + j];
    output[idx] = act_relu(sum);
}

kernel void fused_linear_sigmoid(
    device const float* input [[buffer(0)]], device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* output [[buffer(3)]],
    constant int& batchSize [[buffer(4)]], constant int& inFeatures [[buffer(5)]],
    constant int& outFeatures [[buffer(6)]], uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= batchSize * outFeatures) return;
    int b = (int)idx / outFeatures, j = (int)idx % outFeatures;
    float sum = bias[j];
    for (int k = 0; k < inFeatures; k++) sum += input[b * inFeatures + k] * weight[k * outFeatures + j];
    output[idx] = sigmoid(sum);
}

kernel void fused_linear_tanh(
    device const float* input [[buffer(0)]], device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* output [[buffer(3)]],
    constant int& batchSize [[buffer(4)]], constant int& inFeatures [[buffer(5)]],
    constant int& outFeatures [[buffer(6)]], uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= batchSize * outFeatures) return;
    int b = (int)idx / outFeatures, j = (int)idx % outFeatures;
    float sum = bias[j];
    for (int k = 0; k < inFeatures; k++) sum += input[b * inFeatures + k] * weight[k * outFeatures + j];
    output[idx] = act_tanh_fn(sum);
}

kernel void fused_linear_gelu(
    device const float* input [[buffer(0)]], device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* output [[buffer(3)]],
    constant int& batchSize [[buffer(4)]], constant int& inFeatures [[buffer(5)]],
    constant int& outFeatures [[buffer(6)]], uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= batchSize * outFeatures) return;
    int b = (int)idx / outFeatures, j = (int)idx % outFeatures;
    float sum = bias[j];
    for (int k = 0; k < inFeatures; k++) sum += input[b * inFeatures + k] * weight[k * outFeatures + j];
    output[idx] = act_gelu(sum);
}

kernel void fused_linear_swish(
    device const float* input [[buffer(0)]], device const float* weight [[buffer(1)]],
    device const float* bias [[buffer(2)]], device float* output [[buffer(3)]],
    constant int& batchSize [[buffer(4)]], constant int& inFeatures [[buffer(5)]],
    constant int& outFeatures [[buffer(6)]], uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= batchSize * outFeatures) return;
    int b = (int)idx / outFeatures, j = (int)idx % outFeatures;
    float sum = bias[j];
    for (int k = 0; k < inFeatures; k++) sum += input[b * inFeatures + k] * weight[k * outFeatures + j];
    output[idx] = act_swish(sum);
}

// Backward helpers
inline float bw_relu(float grad, float preact) { return preact > 0.0f ? grad : 0.0f; }
inline float bw_sigmoid(float grad, float output) { return grad * output * (1.0f - output); }
inline float bw_tanh_fn(float grad, float output) { return grad * (1.0f - output * output); }
inline float bw_gelu(float grad, float preact) {
    float t = tanh(SQRT_2_OVER_PI * (preact + GELU_COEF * preact * preact * preact));
    float dt = SQRT_2_OVER_PI * (1.0f + 3.0f * GELU_COEF * preact * preact) * (1.0f - t * t);
    return grad * (0.5f * (1.0f + t) + 0.5f * preact * dt);
}
inline float bw_swish(float grad, float preact) {
    float sig = sigmoid(preact);
    return grad * (sig + preact * sig * (1.0f - sig));
}

// Grad input backward: gradInput[b,i] = sum_j(masked_grad[b,j] * weight[i,j])
kernel void fused_linear_relu_backward_grad_input(
    device const float* gradOutput [[buffer(0)]], device const float* weight [[buffer(1)]],
    device const float* saved [[buffer(2)]], device float* gradInput [[buffer(3)]],
    constant int& batchSize [[buffer(4)]], constant int& inFeatures [[buffer(5)]],
    constant int& outFeatures [[buffer(6)]], uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= batchSize * inFeatures) return;
    int b = (int)idx / inFeatures, i = (int)idx % inFeatures;
    float sum = 0.0f;
    for (int j = 0; j < outFeatures; j++) {
        float masked = bw_relu(gradOutput[b*outFeatures+j], saved[b*outFeatures+j]);
        sum += masked * weight[i*outFeatures+j];
    }
    gradInput[idx] = sum;
}

kernel void fused_linear_sigmoid_backward_grad_input(
    device const float* gradOutput [[buffer(0)]], device const float* weight [[buffer(1)]],
    device const float* saved [[buffer(2)]], device float* gradInput [[buffer(3)]],
    constant int& batchSize [[buffer(4)]], constant int& inFeatures [[buffer(5)]],
    constant int& outFeatures [[buffer(6)]], uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= batchSize * inFeatures) return;
    int b = (int)idx / inFeatures, i = (int)idx % inFeatures;
    float sum = 0.0f;
    for (int j = 0; j < outFeatures; j++) {
        float masked = bw_sigmoid(gradOutput[b*outFeatures+j], saved[b*outFeatures+j]);
        sum += masked * weight[i*outFeatures+j];
    }
    gradInput[idx] = sum;
}

kernel void fused_linear_tanh_backward_grad_input(
    device const float* gradOutput [[buffer(0)]], device const float* weight [[buffer(1)]],
    device const float* saved [[buffer(2)]], device float* gradInput [[buffer(3)]],
    constant int& batchSize [[buffer(4)]], constant int& inFeatures [[buffer(5)]],
    constant int& outFeatures [[buffer(6)]], uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= batchSize * inFeatures) return;
    int b = (int)idx / inFeatures, i = (int)idx % inFeatures;
    float sum = 0.0f;
    for (int j = 0; j < outFeatures; j++) {
        float masked = bw_tanh_fn(gradOutput[b*outFeatures+j], saved[b*outFeatures+j]);
        sum += masked * weight[i*outFeatures+j];
    }
    gradInput[idx] = sum;
}

kernel void fused_linear_gelu_backward_grad_input(
    device const float* gradOutput [[buffer(0)]], device const float* weight [[buffer(1)]],
    device const float* saved [[buffer(2)]], device float* gradInput [[buffer(3)]],
    constant int& batchSize [[buffer(4)]], constant int& inFeatures [[buffer(5)]],
    constant int& outFeatures [[buffer(6)]], uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= batchSize * inFeatures) return;
    int b = (int)idx / inFeatures, i = (int)idx % inFeatures;
    float sum = 0.0f;
    for (int j = 0; j < outFeatures; j++) {
        float masked = bw_gelu(gradOutput[b*outFeatures+j], saved[b*outFeatures+j]);
        sum += masked * weight[i*outFeatures+j];
    }
    gradInput[idx] = sum;
}

kernel void fused_linear_swish_backward_grad_input(
    device const float* gradOutput [[buffer(0)]], device const float* weight [[buffer(1)]],
    device const float* saved [[buffer(2)]], device float* gradInput [[buffer(3)]],
    constant int& batchSize [[buffer(4)]], constant int& inFeatures [[buffer(5)]],
    constant int& outFeatures [[buffer(6)]], uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= batchSize * inFeatures) return;
    int b = (int)idx / inFeatures, i = (int)idx % inFeatures;
    float sum = 0.0f;
    for (int j = 0; j < outFeatures; j++) {
        float masked = bw_swish(gradOutput[b*outFeatures+j], saved[b*outFeatures+j]);
        sum += masked * weight[i*outFeatures+j];
    }
    gradInput[idx] = sum;
}

// Weight gradient
kernel void fused_linear_weight_grad(
    device const float* gradOutput [[buffer(0)]], device const float* input [[buffer(1)]],
    device const float* saved [[buffer(2)]], device float* gradWeight [[buffer(3)]],
    constant int& batchSize [[buffer(4)]], constant int& inFeatures [[buffer(5)]],
    constant int& outFeatures [[buffer(6)]], constant int& activationType [[buffer(7)]],
    uint idx [[thread_position_in_grid]])
{
    int total = inFeatures * outFeatures;
    if ((int)idx >= total) return;
    int i = (int)idx / outFeatures, j = (int)idx % outFeatures;
    float sum = 0.0f;
    for (int b = 0; b < batchSize; b++) {
        float go = gradOutput[b*outFeatures+j], s = saved[b*outFeatures+j];
        float masked;
        if (activationType == 0) masked = bw_relu(go, s);
        else if (activationType == 1) masked = bw_sigmoid(go, s);
        else if (activationType == 2) masked = bw_tanh_fn(go, s);
        else if (activationType == 3) masked = bw_gelu(go, s);
        else if (activationType == 4) masked = bw_swish(go, s);
        else masked = go;
        sum += input[b*inFeatures+i] * masked;
    }
    gradWeight[idx] = sum;
}

// Bias gradient
kernel void fused_linear_bias_grad(
    device const float* gradOutput [[buffer(0)]], device const float* saved [[buffer(1)]],
    device float* gradBias [[buffer(2)]], constant int& batchSize [[buffer(3)]],
    constant int& outFeatures [[buffer(4)]], constant int& activationType [[buffer(5)]],
    uint j [[thread_position_in_grid]])
{
    if ((int)j >= outFeatures) return;
    float sum = 0.0f;
    for (int b = 0; b < batchSize; b++) {
        float go = gradOutput[b*outFeatures+(int)j], s = saved[b*outFeatures+(int)j];
        float masked;
        if (activationType == 0) masked = bw_relu(go, s);
        else if (activationType == 1) masked = bw_sigmoid(go, s);
        else if (activationType == 2) masked = bw_tanh_fn(go, s);
        else if (activationType == 3) masked = bw_gelu(go, s);
        else if (activationType == 4) masked = bw_swish(go, s);
        else masked = go;
        sum += masked;
    }
    gradBias[j] = sum;
}
";

    #endregion

    #region IoU Loss Kernels

    public const string IoULossKernels = CommonHeader + @"
inline float compute_iou_metal(float px1, float py1, float px2, float py2,
    float tx1, float ty1, float tx2, float ty2)
{
    float iW = max(0.0f, min(px2,tx2) - max(px1,tx1));
    float iH = max(0.0f, min(py2,ty2) - max(py1,ty1));
    float iA = iW * iH;
    float uA = max(0.0f,px2-px1)*max(0.0f,py2-py1) + max(0.0f,tx2-tx1)*max(0.0f,ty2-ty1) - iA + EPSILON;
    return iA / uA;
}

kernel void iou_loss(device const float* pred [[buffer(0)]], device const float* targ [[buffer(1)]],
    device float* loss [[buffer(2)]], constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    if ((int)i >= n) return;
    int o = (int)i * 4;
    loss[i] = 1.0f - compute_iou_metal(pred[o],pred[o+1],pred[o+2],pred[o+3], targ[o],targ[o+1],targ[o+2],targ[o+3]);
}

kernel void giou_loss(device const float* pred [[buffer(0)]], device const float* targ [[buffer(1)]],
    device float* loss [[buffer(2)]], constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    if ((int)i >= n) return;
    int o = (int)i * 4;
    float px1=pred[o],py1=pred[o+1],px2=pred[o+2],py2=pred[o+3];
    float tx1=targ[o],ty1=targ[o+1],tx2=targ[o+2],ty2=targ[o+3];
    float iou = compute_iou_metal(px1,py1,px2,py2,tx1,ty1,tx2,ty2);
    float iW=max(0.0f,min(px2,tx2)-max(px1,tx1)), iH=max(0.0f,min(py2,ty2)-max(py1,ty1));
    float iA=iW*iH, pA=max(0.0f,px2-px1)*max(0.0f,py2-py1), tA=max(0.0f,tx2-tx1)*max(0.0f,ty2-ty1), uA=pA+tA-iA+EPSILON;
    float eA=(max(px2,tx2)-min(px1,tx1))*(max(py2,ty2)-min(py1,ty1))+EPSILON;
    loss[i] = 1.0f - (iou - (eA-uA)/eA);
}

kernel void diou_loss(device const float* pred [[buffer(0)]], device const float* targ [[buffer(1)]],
    device float* loss [[buffer(2)]], constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    if ((int)i >= n) return;
    int o = (int)i * 4;
    float px1=pred[o],py1=pred[o+1],px2=pred[o+2],py2=pred[o+3];
    float tx1=targ[o],ty1=targ[o+1],tx2=targ[o+2],ty2=targ[o+3];
    float iou = compute_iou_metal(px1,py1,px2,py2,tx1,ty1,tx2,ty2);
    float dx=0.5f*(px1+px2)-0.5f*(tx1+tx2), dy=0.5f*(py1+py2)-0.5f*(ty1+ty2);
    float cds=dx*dx+dy*dy;
    float eDx=max(px2,tx2)-min(px1,tx1), eDy=max(py2,ty2)-min(py1,ty1);
    float ds=eDx*eDx+eDy*eDy+EPSILON;
    loss[i] = 1.0f - (iou - cds/ds);
}

kernel void ciou_loss(device const float* pred [[buffer(0)]], device const float* targ [[buffer(1)]],
    device float* loss [[buffer(2)]], constant int& n [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    if ((int)i >= n) return;
    int o = (int)i * 4;
    float px1=pred[o],py1=pred[o+1],px2=pred[o+2],py2=pred[o+3];
    float tx1=targ[o],ty1=targ[o+1],tx2=targ[o+2],ty2=targ[o+3];
    float iou = compute_iou_metal(px1,py1,px2,py2,tx1,ty1,tx2,ty2);
    float dx=0.5f*(px1+px2)-0.5f*(tx1+tx2), dy=0.5f*(py1+py2)-0.5f*(ty1+ty2);
    float cds=dx*dx+dy*dy;
    float eDx=max(px2,tx2)-min(px1,tx1), eDy=max(py2,ty2)-min(py1,ty1);
    float ds=eDx*eDx+eDy*eDy+EPSILON;
    float pw=max(px2-px1,EPSILON),ph=max(py2-py1,EPSILON),tw=max(tx2-tx1,EPSILON),th=max(ty2-ty1,EPSILON);
    float rd=atan(tw/th)-atan(pw/ph);
    float v=(4.0f/(PI*PI))*rd*rd;
    float alpha=v/(1.0f-iou+v+EPSILON);
    loss[i] = 1.0f - (iou - cds/ds - alpha*v);
}

// Analytical IoU backward
inline void compute_iou_grad_metal(float px1,float py1,float px2,float py2, float tx1,float ty1,float tx2,float ty2, float go, thread float* grad) {
    float ix1=max(px1,tx1),iy1=max(py1,ty1),ix2=min(px2,tx2),iy2=min(py2,ty2);
    float iw=max(0.0f,ix2-ix1),ih=max(0.0f,iy2-iy1),iA=iw*ih;
    float pw=max(0.0f,px2-px1),ph=max(0.0f,py2-py1),pA=pw*ph,tA=max(0.0f,tx2-tx1)*max(0.0f,ty2-ty1);
    float uA=pA+tA-iA+EPSILON; float hi=(iw>0.0f&&ih>0.0f)?1.0f:0.0f;
    float dI0=hi*(-(px1>tx1?1.0f:0.0f))*ih, dI1=hi*(-(py1>ty1?1.0f:0.0f))*iw;
    float dI2=hi*(px2<tx2?1.0f:0.0f)*ih, dI3=hi*(py2<ty2?1.0f:0.0f)*iw;
    float dU0=-ph-dI0, dU1=-pw-dI1, dU2=ph-dI2, dU3=pw-dI3;
    float uSq=uA*uA;
    grad[0]=go*(-(dI0*uA-iA*dU0)/uSq); grad[1]=go*(-(dI1*uA-iA*dU1)/uSq);
    grad[2]=go*(-(dI2*uA-iA*dU2)/uSq); grad[3]=go*(-(dI3*uA-iA*dU3)/uSq);
}

kernel void iou_loss_backward(device const float* go [[buffer(0)]], device const float* pred [[buffer(1)]],
    device const float* targ [[buffer(2)]], device float* gp [[buffer(3)]],
    constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]])
{
    if ((int)i >= n) return;
    int o = (int)i * 4;
    float grad[4];
    compute_iou_grad_metal(pred[o],pred[o+1],pred[o+2],pred[o+3], targ[o],targ[o+1],targ[o+2],targ[o+3], go[i], grad);
    gp[o]=grad[0]; gp[o+1]=grad[1]; gp[o+2]=grad[2]; gp[o+3]=grad[3];
}

kernel void giou_loss_backward(device const float* go [[buffer(0)]], device const float* pred [[buffer(1)]],
    device const float* targ [[buffer(2)]], device float* gp [[buffer(3)]],
    constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]])
{
    if ((int)i >= n) return;
    int o = (int)i * 4;
    float px1=pred[o],py1=pred[o+1],px2=pred[o+2],py2=pred[o+3];
    float tx1=targ[o],ty1=targ[o+1],tx2=targ[o+2],ty2=targ[o+3];
    float iouGrad[4]; compute_iou_grad_metal(px1,py1,px2,py2,tx1,ty1,tx2,ty2,1.0f,iouGrad);
    float encW=max(px2,tx2)-min(px1,tx1),encH=max(py2,ty2)-min(py1,ty1),encA=encW*encH+EPSILON;
    float ix1=max(px1,tx1),iy1=max(py1,ty1),ix2=min(px2,tx2),iy2=min(py2,ty2);
    float iw=max(0.0f,ix2-ix1),ih=max(0.0f,iy2-iy1),iA=iw*ih;
    float pw=px2-px1,ph=py2-py1,uA=pw*ph+(tx2-tx1)*(ty2-ty1)-iA+EPSILON;
    float hi=(iw>0.0f&&ih>0.0f)?1.0f:0.0f;
    float dI[4]={hi*(-(px1>tx1?1.0f:0.0f))*ih,hi*(-(py1>ty1?1.0f:0.0f))*iw,hi*(px2<tx2?1.0f:0.0f)*ih,hi*(py2<ty2?1.0f:0.0f)*iw};
    float dU[4]={-ph-dI[0],-pw-dI[1],ph-dI[2],pw-dI[3]};
    float dEncA[4]={-(px1<tx1?1.0f:0.0f)*encH,-(py1<ty1?1.0f:0.0f)*encW,(px2>tx2?1.0f:0.0f)*encH,(py2>ty2?1.0f:0.0f)*encW};
    float encASq=encA*encA;
    for(int c=0;c<4;c++) { float dP=-(dU[c]*encA-uA*dEncA[c])/encASq; gp[o+c]=go[i]*(-iouGrad[c]+dP); }
}

kernel void diou_loss_backward(device const float* goB [[buffer(0)]], device const float* pred [[buffer(1)]],
    device const float* targ [[buffer(2)]], device float* gp [[buffer(3)]],
    constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]])
{
    if ((int)i >= n) return;
    int o = (int)i * 4;
    float px1=pred[o],py1=pred[o+1],px2=pred[o+2],py2=pred[o+3];
    float tx1=targ[o],ty1=targ[o+1],tx2=targ[o+2],ty2=targ[o+3];
    float iouGrad[4]; compute_iou_grad_metal(px1,py1,px2,py2,tx1,ty1,tx2,ty2,1.0f,iouGrad);
    float dx=0.5f*(px1+px2)-0.5f*(tx1+tx2),dy=0.5f*(py1+py2)-0.5f*(ty1+ty2);
    float rhoSq=dx*dx+dy*dy;
    float dRho[4]={dx,dy,dx,dy};
    float encDx=max(px2,tx2)-min(px1,tx1),encDy=max(py2,ty2)-min(py1,ty1);
    float cSq=encDx*encDx+encDy*encDy+EPSILON,cSqSq=cSq*cSq;
    float dCSq[4]={2.0f*encDx*(-(px1<tx1?1.0f:0.0f)),2.0f*encDy*(-(py1<ty1?1.0f:0.0f)),2.0f*encDx*(px2>tx2?1.0f:0.0f),2.0f*encDy*(py2>ty2?1.0f:0.0f)};
    for(int c=0;c<4;c++) { float dP=(dRho[c]*cSq-rhoSq*dCSq[c])/cSqSq; gp[o+c]=goB[i]*(-iouGrad[c]+dP); }
}

kernel void ciou_loss_backward(device const float* goB [[buffer(0)]], device const float* pred [[buffer(1)]],
    device const float* targ [[buffer(2)]], device float* gp [[buffer(3)]],
    constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]])
{
    if ((int)i >= n) return;
    int o = (int)i * 4;
    float px1=pred[o],py1=pred[o+1],px2=pred[o+2],py2=pred[o+3];
    float tx1=targ[o],ty1=targ[o+1],tx2=targ[o+2],ty2=targ[o+3];
    float iouGrad[4]; compute_iou_grad_metal(px1,py1,px2,py2,tx1,ty1,tx2,ty2,1.0f,iouGrad);
    float dx=0.5f*(px1+px2)-0.5f*(tx1+tx2),dy=0.5f*(py1+py2)-0.5f*(ty1+ty2);
    float rhoSq=dx*dx+dy*dy, dRho[4]={dx,dy,dx,dy};
    float encDx=max(px2,tx2)-min(px1,tx1),encDy=max(py2,ty2)-min(py1,ty1);
    float cSq=encDx*encDx+encDy*encDy+EPSILON,cSqSq=cSq*cSq;
    float dCSq[4]={2.0f*encDx*(-(px1<tx1?1.0f:0.0f)),2.0f*encDy*(-(py1<ty1?1.0f:0.0f)),2.0f*encDx*(px2>tx2?1.0f:0.0f),2.0f*encDy*(py2>ty2?1.0f:0.0f)};
    float pw=max(px2-px1,EPSILON),ph=max(py2-py1,EPSILON),tw=max(tx2-tx1,EPSILON),th=max(ty2-ty1,EPSILON);
    float atanDiff=atan(tw/th)-atan(pw/ph), fourOverPiSq=4.0f/(PI*PI);
    float v=fourOverPiSq*atanDiff*atanDiff;
    float ix1=max(px1,tx1),iy1=max(py1,ty1),ix2=min(px2,tx2),iy2=min(py2,ty2);
    float iw=max(0.0f,ix2-ix1),ih=max(0.0f,iy2-iy1);
    float iou=iw*ih/(pw*ph+(tx2-tx1)*(ty2-ty1)-iw*ih+EPSILON);
    float alpha=v/(1.0f-iou+v+EPSILON);
    float rss=pw*pw+ph*ph, dAtanPw=ph/rss, dAtanPh=-pw/rss;
    float dV[4]={2.0f*fourOverPiSq*atanDiff*dAtanPw, 2.0f*fourOverPiSq*atanDiff*dAtanPh, 2.0f*fourOverPiSq*atanDiff*(-dAtanPw), 2.0f*fourOverPiSq*atanDiff*(-dAtanPh)};
    for(int c=0;c<4;c++) { float dDistP=(dRho[c]*cSq-rhoSq*dCSq[c])/cSqSq; gp[o+c]=goB[i]*(-iouGrad[c]+dDistP+alpha*dV[c]); }
}
";

    public const string SpectralPerfKernels = CommonHeader + @"
// atan2(y, x) with the IEEE 754 / C99 results the CPU reference (Math.Atan2) gives. This library compiles with fast
// math, under which atan2 need not return 0 for atan2(0, 0) (GLSL and WGSL drivers return -pi/2 and pi/2) nor honour
// the sign of a zero, so a zero y is resolved from the operands' sign bits: +-0 when x is +0 or positive, +-pi when
// x is -0 or negative.
static inline float ieee_atan2(float y, float x) {
    uint xBits = as_type<uint>(x);
    if (y == 0.0f && (xBits & 0x7fffffffu) <= 0x7f800000u) {
        uint ySign = as_type<uint>(y) & 0x80000000u;
        return as_type<float>((xBits & 0x80000000u) != 0u ? (ySign | 0x40490fdbu) : ySign);
    }
    // x = +-0 with a nonzero, non-NaN y is +-pi/2 by y's sign; fast-math atan2 returned -pi/2 for atan2(0.5, -0).
    uint yBits = as_type<uint>(y);
    if (x == 0.0f && (yBits & 0x7fffffffu) <= 0x7f800000u)
        return as_type<float>((yBits & 0x80000000u) | 0x3fc90fdbu);
    return atan2(y, x);
}

kernel void atan2_elementwise(
    device const float* imag [[buffer(0)]],
    device const float* real [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& n [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= n) return;
    output[idx] = ieee_atan2(imag[idx], real[idx]);
}

kernel void analytic_signal_mask(
    device const float* specReal [[buffer(0)]],
    device const float* specImag [[buffer(1)]],
    device float* outReal [[buffer(2)]],
    device float* outImag [[buffer(3)]],
    constant int& batch [[buffer(4)]],
    constant int& fftSize [[buffer(5)]],
    constant int& binLow [[buffer(6)]],
    constant int& binHigh [[buffer(7)]],
    uint idx [[thread_position_in_grid]])
{
    int total = batch * fftSize;
    if ((int)idx >= total) return;
    int k = (int)idx % fftSize;
    int halfN = fftSize >> 1;
    float gain;
    if (k == 0 || k == halfN) gain = (k < binLow || k >= binHigh) ? 0.0f : 1.0f;
    else if (k < halfN)        gain = (k < binLow || k >= binHigh) ? 0.0f : 2.0f;
    else                       gain = 0.0f;
    outReal[idx] = specReal[idx] * gain;
    outImag[idx] = specImag[idx] * gain;
}

kernel void normalize_rows_fused(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& rows [[buffer(2)]],
    constant int& cols [[buffer(3)]],
    threadgroup float* sdata [[threadgroup(0)]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockDim [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]])
{
    if ((int)row >= rows) return;
    int rowOff = (int)row * cols;
    float local_acc = 0.0f;
    for (int c = (int)tid; c < cols; c += (int)blockDim) {
        float v = input[rowOff + c];
        local_acc += v * v;
    }
    sdata[tid] = local_acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = blockDim >> 1; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float invNorm = 0.0f;
    if (sdata[0] > 0.0f) invNorm = rsqrt(sdata[0]);
    for (int c = (int)tid; c < cols; c += (int)blockDim) {
        output[rowOff + c] = input[rowOff + c] * invNorm;
    }
}

kernel void bispectrum_gather(
    device const float* specReal [[buffer(0)]],
    device const float* specImag [[buffer(1)]],
    device float* outReal [[buffer(2)]],
    device float* outImag [[buffer(3)]],
    constant int& maxF1 [[buffer(4)]],
    constant int& maxF2 [[buffer(5)]],
    uint idx [[thread_position_in_grid]])
{
    int total = maxF1 * maxF2;
    if ((int)idx >= total) return;
    int f1 = (int)idx / maxF2;
    int f2 = (int)idx % maxF2;
    int sumIdx = f1 + f2;
    float ar = specReal[f1], ai = specImag[f1];
    float br = specReal[f2], bi = specImag[f2];
    float cr = specReal[sumIdx], ci = -specImag[sumIdx];
    float abr = ar * br - ai * bi;
    float abi = ar * bi + ai * br;
    outReal[idx] = abr * cr - abi * ci;
    outImag[idx] = abr * ci + abi * cr;
}

kernel void trispectrum_gather(
    device const float* specReal [[buffer(0)]],
    device const float* specImag [[buffer(1)]],
    device float* outReal [[buffer(2)]],
    device float* outImag [[buffer(3)]],
    constant int& maxF1 [[buffer(4)]],
    constant int& maxF2 [[buffer(5)]],
    constant int& maxF3 [[buffer(6)]],
    uint idx [[thread_position_in_grid]])
{
    int total = maxF1 * maxF2 * maxF3;
    if ((int)idx >= total) return;
    int f1 = (int)idx / (maxF2 * maxF3);
    int rem = (int)idx - f1 * maxF2 * maxF3;
    int f2 = rem / maxF3;
    int f3 = rem - f2 * maxF3;
    int sumIdx = f1 + f2 + f3;
    float ar = specReal[f1], ai = specImag[f1];
    float br = specReal[f2], bi = specImag[f2];
    float cr = specReal[f3], ci = specImag[f3];
    float dr = specReal[sumIdx], di = -specImag[sumIdx];
    float t1r = ar * br - ai * bi;
    float t1i = ar * bi + ai * br;
    float t2r = t1r * cr - t1i * ci;
    float t2i = t1r * ci + t1i * cr;
    outReal[idx] = t2r * dr - t2i * di;
    outImag[idx] = t2r * di + t2i * dr;
}

kernel void cavity_bounce_inplace(
    device float* workReal [[buffer(0)]],
    device float* workImag [[buffer(1)]],
    constant int& total [[buffer(2)]],
    constant float& invN [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= total) return;
    float r = workReal[idx] * invN;
    r = clamp(r, -20.0f, 20.0f);
    workReal[idx] = tanh(r);
    workImag[idx] = 0.0f;
}

kernel void wideband_log_bin_pool(
    device const float* magBuf [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& totalSegBatch [[buffer(2)]],
    constant int& fftSize [[buffer(3)]],
    constant int& numBins [[buffer(4)]],
    constant int& usable [[buffer(5)]],
    uint outIdx [[thread_position_in_grid]])
{
    int total = totalSegBatch * numBins;
    if ((int)outIdx >= total) return;
    int seg = (int)outIdx / numBins;
    int k = (int)outIdx % numBins;
    // Logarithmic bin layout: binStart = 1 + floor(k^2 (usable-1) / numBins^2), in exact 64-bit integers. The float form
    // (k/numBins)^2 * (usable-1) truncated exact integer edges to the bin below (numBins=10, usable=101, k=7: 49 -> 48),
    // and fast-math division made it worse.
    long binDen = (long)numBins * numBins;
    int binStart = 1 + (int)((long)k * k * (usable - 1) / binDen);
    int binEnd = 1 + (int)((long)(k + 1) * (k + 1) * (usable - 1) / binDen);
    if (binEnd <= binStart) binEnd = binStart + 1;
    if (binEnd > usable) binEnd = usable;
    int magOff = seg * fftSize;
    float sum = 0.0f; int cnt = 0;
    for (int i = binStart; i < binEnd; i++) { sum += magBuf[magOff + i]; cnt++; }
    float avg = (cnt > 0) ? (sum / (float)cnt) : 0.0f;
    output[outIdx] = log(1.0f + avg);
}

kernel void mel_filterbank_apply(
    device const float* powerSpec [[buffer(0)]],
    device const float* melFilters [[buffer(1)]],
    device float* melEnergy [[buffer(2)]],
    constant int& totalSegBatch [[buffer(3)]],
    constant int& specBins [[buffer(4)]],
    constant int& melBins [[buffer(5)]],
    uint outIdx [[thread_position_in_grid]])
{
    int total = totalSegBatch * melBins;
    if ((int)outIdx >= total) return;
    int seg = (int)outIdx / melBins;
    int m = (int)outIdx % melBins;
    int powerOff = seg * specBins;
    int filtOff = m * specBins;
    float sum = 0.0f;
    for (int i = 0; i < specBins; i++)
        sum += powerSpec[powerOff + i] * melFilters[filtOff + i];
    melEnergy[outIdx] = sum;
}

kernel void mfcc_log1p(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint idx [[thread_position_in_grid]])
{
    if ((int)idx >= n) return;
    output[idx] = log(1.0f + input[idx]);
}

kernel void pac_phase_bin_mi(
    device const float* thetaPhase [[buffer(0)]],
    device const float* gammaAmp [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& batch [[buffer(3)]],
    constant int& numSamples [[buffer(4)]],
    constant int& numGammaBands [[buffer(5)]],
    constant int& gammaIdx [[buffer(6)]],
    uint b [[thread_position_in_grid]])
{
    if ((int)b >= batch) return;
    const int NUM_PHASE_BINS = 18;
    float binSum[18]; float binCount[18];
    for (int k = 0; k < NUM_PHASE_BINS; k++) { binSum[k] = 0.0f; binCount[k] = 0.0f; }
    int sampleOff = (int)b * numSamples;
    int gammaOff = (gammaIdx * batch + (int)b) * numSamples;
    for (int i = 0; i < numSamples; i++) {
        float phase = thetaPhase[sampleOff + i];
        float amp = gammaAmp[gammaOff + i];
        float fbin = (phase + 3.14159265358979f) / (2.0f * 3.14159265358979f) * (float)NUM_PHASE_BINS;
        int bin = (int)fbin;
        if (bin < 0) bin = 0;
        if (bin >= NUM_PHASE_BINS) bin = NUM_PHASE_BINS - 1;
        binSum[bin] += amp;
        binCount[bin] += 1.0f;
    }
    float totalAmp = 0.0f;
    for (int k = 0; k < NUM_PHASE_BINS; k++) {
        float avg = (binCount[k] > 0.0f) ? (binSum[k] / binCount[k]) : 0.0f;
        totalAmp += avg;
    }
    float mi = 0.0f;
    if (totalAmp > 0.0f) {
        float entropy = 0.0f;
        for (int k = 0; k < NUM_PHASE_BINS; k++) {
            float avg = (binCount[k] > 0.0f) ? (binSum[k] / binCount[k]) : 0.0f;
            float p = avg / totalAmp;
            if (p > 1e-12f) entropy -= p * log(p);
        }
        mi = (log((float)NUM_PHASE_BINS) - entropy) / log((float)NUM_PHASE_BINS);
    }
    output[(int)b * numGammaBands + gammaIdx] = mi;
}
";

    #endregion

    internal const string ElementWisePerfKernels = @"

kernel void broadcast_add_last_vec4(
    device const float4* A [[buffer(0)]],
    device const float4* B [[buffer(1)]],
    device float4* C [[buffer(2)]],
    constant uint& outer_size [[buffer(3)]],
    constant uint& inner_size4 [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.y;
    uint j = gid.x;
    if (i < outer_size && j < inner_size4) {
        uint idx = i * inner_size4 + j;
        C[idx] = A[idx] + B[j];
    }
}

kernel void broadcast_sub_last_vec4(
    device const float4* A [[buffer(0)]],
    device const float4* B [[buffer(1)]],
    device float4* C [[buffer(2)]],
    constant uint& outer_size [[buffer(3)]],
    constant uint& inner_size4 [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.y;
    uint j = gid.x;
    if (i < outer_size && j < inner_size4) {
        uint idx = i * inner_size4 + j;
        C[idx] = A[idx] - B[j];
    }
}

kernel void broadcast_mul_last_vec4(
    device const float4* A [[buffer(0)]],
    device const float4* B [[buffer(1)]],
    device float4* C [[buffer(2)]],
    constant uint& outer_size [[buffer(3)]],
    constant uint& inner_size4 [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.y;
    uint j = gid.x;
    if (i < outer_size && j < inner_size4) {
        uint idx = i * inner_size4 + j;
        C[idx] = A[idx] * B[j];
    }
}

kernel void broadcast_div_last_vec4(
    device const float4* A [[buffer(0)]],
    device const float4* B [[buffer(1)]],
    device float4* C [[buffer(2)]],
    constant uint& outer_size [[buffer(3)]],
    constant uint& inner_size4 [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint i = gid.y;
    uint j = gid.x;
    if (i < outer_size && j < inner_size4) {
        uint idx = i * inner_size4 + j;
        C[idx] = A[idx] / (B[j] + float4(1e-12f));
    }
}

inline void mtl_online_softmax_update(thread float& m, thread float& s, float x) {
    if (x > m) {
        s = (m == -INFINITY) ? 1.0f : (s * exp(m - x) + 1.0f);
        m = x;
    } else if (x != -INFINITY) {
        s += exp(x - m);
    }
}

inline void mtl_online_softmax_combine(threadgroup float& m, threadgroup float& s, float m2, float s2) {
    if (m2 == -INFINITY) return;
    if (m == -INFINITY) { m = m2; s = s2; return; }
    if (m2 > m) {
        s = s * exp(m - m2) + s2;
        m = m2;
    } else {
        s = s + s2 * exp(m2 - m);
    }
}

kernel void log_softmax_block(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant uint& outerSize [[buffer(2)]],
    constant uint& innerSize [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint bdim [[threads_per_threadgroup]])
{
    if (row >= outerSize) return;
    device const float* in_row = input + (ulong)row * innerSize;
    device float* out_row = output + (ulong)row * innerSize;
    float m = -INFINITY;
    float s = 0.0f;
    if ((innerSize & 3u) == 0u) {
        uint n4 = innerSize >> 2;
        device const float4* in4 = (device const float4*)in_row;
        for (uint i = tid; i < n4; i += bdim) {
            float4 v = in4[i];
            mtl_online_softmax_update(m, s, v.x);
            mtl_online_softmax_update(m, s, v.y);
            mtl_online_softmax_update(m, s, v.z);
            mtl_online_softmax_update(m, s, v.w);
        }
    } else {
        for (uint i = tid; i < innerSize; i += bdim) {
            mtl_online_softmax_update(m, s, in_row[i]);
        }
    }
    threadgroup float sm_m[256];
    threadgroup float sm_s[256];
    sm_m[tid] = m;
    sm_s[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = bdim >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            mtl_online_softmax_combine(sm_m[tid], sm_s[tid], sm_m[tid + stride], sm_s[tid + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_val = sm_m[0];
    float log_sum = log(sm_s[0]);
    if ((innerSize & 3u) == 0u) {
        uint n4 = innerSize >> 2;
        device const float4* in4 = (device const float4*)in_row;
        device float4* out4 = (device float4*)out_row;
        float4 vmax = float4(max_val);
        float4 vlog = float4(log_sum);
        for (uint i = tid; i < n4; i += bdim) {
            out4[i] = (in4[i] - vmax) - vlog;
        }
    } else {
        for (uint i = tid; i < innerSize; i += bdim) {
            out_row[i] = (in_row[i] - max_val) - log_sum;
        }
    }
}
";
}
