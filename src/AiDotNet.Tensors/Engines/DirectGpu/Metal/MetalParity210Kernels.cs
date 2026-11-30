// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Metal Shading Language (MSL) kernels for the parity-210 op surface.
// Mirrors CudaParity210Kernels / HipParity210Kernels in function coverage.
namespace AiDotNet.Tensors.Engines.DirectGpu.Metal
{
    /// <summary>
    /// Metal Shading Language implementations for the parity-210 kernels.
    /// Each kernel is launched with a 1-D dispatch of <c>(totalOutputElements,
    /// 1, 1)</c> (block size 256) and mirrors the semantics of the CUDA/HIP
    /// versions bit-for-bit so we can diff the three side-by-side.
    /// </summary>
    internal static class MetalParity210Kernels
    {
        public static string[] GetKernelNames() => new[]
        {
            "parity210_reflect_pad_1d","parity210_stft_mag_phase","parity210_phase_vocoder","parity210_build_spectrum","parity210_istft_from_spectrum","parity210_istft_normalize","parity210_stft_backward_frames","parity210_stft_backward_signal","parity210_stft_backward_window","parity210_logical_op","parity210_logical_not","parity210_shifted_diff","parity210_masks_to_boxes","parity210_pairwise_iou","parity210_histogramdd","parity210_gridsample_backward_input","parity210_gridsample_backward_grid","parity210_take_along_dim_f","parity210_cross3","parity210_ldexp","parity210_kron2d","parity210_search_sorted","parity210_next_after","parity210_index_write","parity210_cdist","parity210_pdist","parity210_histc","parity210_bitonic_step","parity210_copy_rows","parity210_iota_pad","parity210_bf16_to_float","parity210_int32_to_float","parity210_scatter_positions","parity210_hsoftmax_paths","parity210_isin","parity210_copy_block_2d","parity210_scatter_reduce","parity210_unfold","parity210_classify_float","parity210_zeta","parity210_polygamma","parity210_rwkv7_forward",
            "parity210_roll_1d","parity210_flip_axis","parity210_triu","parity210_tril",
            "parity210_diag_embed",
            "parity210_cumsum_axis","parity210_cumprod_axis","parity210_cummax_axis",
            "parity210_cummin_axis","parity210_logcumsumexp_axis",
            "parity210_take_linear","parity210_take_along_dim","parity210_index_add",
            "parity210_index_copy","parity210_index_fill","parity210_masked_scatter",
            "parity210_hypot","parity210_copysign","parity210_fmod","parity210_remainder",
            "parity210_float_power","parity210_log_add_exp","parity210_log_add_exp2",
            "parity210_xlogy","parity210_xlog1py",
            "parity210_erfc","parity210_erfinv","parity210_lgamma_approx","parity210_digamma",
            "parity210_i0","parity210_i1","parity210_i0e","parity210_i1e",
            "parity210_is_finite","parity210_is_nan","parity210_is_inf","parity210_nan_to_num",
            "parity210_cosine_similarity_last","parity210_cdist_l2",
            "cosine_similarity","pairwise_distance_squared",
            "parity210_clamp_min_max",
        };

        public static readonly string Source = @"
#include <metal_stdlib>
#include <metal_math>
using namespace metal;
" + ExactFloatKernels.Msl + @"

constant float PARITY210_PI = 3.14159265358979323846f;

// The Metal standard library has no erf, erfc, lgamma or log1p, and no precise::hypot, so they are written out
// here (the Vulkan Parity210 kernels do the same in GLSL). Metal does not allow recursion either.

// erfc as Numerical Recipes' Chebyshev fit, fractional error < 1.2e-7 everywhere, so the tail keeps its
// relative accuracy (1 - erf(x) would round to 0 from x ~ 4).
inline float p210_erfc(float x)
{
    float z = fabs(x);
    float t = 1.0f / (1.0f + 0.5f * z);
    float r = t * exp(-z * z - 1.26551223f + t * (1.00002368f + t * (0.37409196f + t * (0.09678418f
        + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f + t * (1.48851587f
        + t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? r : 2.0f - r;
}

// erf: its Maclaurin series near 0, where 1 - erfc would lose the relative accuracy of small results, else 1 - erfc.
inline float p210_erf(float x)
{
    if (fabs(x) < 0.5f)
    {
        float x2 = x * x;
        return 1.12837916709551257f * x * (1.0f + x2 * (-1.0f / 3.0f + x2 * (1.0f / 10.0f + x2 * (-1.0f / 42.0f
            + x2 * (1.0f / 216.0f + x2 * (-1.0f / 1320.0f))))));
    }
    return 1.0f - p210_erfc(x);
}

// log(1 + x) without the cancellation of log(1.0f + x) for small x (Goldberg's correction).
inline float p210_log1p(float x)
{
    float u = 1.0f + x;
    if (u == 1.0f) return x;
    if (isinf(u)) return u;
    return log(u) * (x / (u - 1.0f));
}

// sqrt(a^2 + b^2) without overflow or underflow in the squares; infinite if either is, even with a NaN.
inline float p210_hypot(float a, float b)
{
    float ax = fabs(a), bx = fabs(b);
    if (isinf(ax) || isinf(bx)) return INFINITY;
    if (isnan(ax) || isnan(bx)) return NAN;
    float big = max(ax, bx), small = min(ax, bx);
    if (big == 0.0f) return 0.0f;
    float r = small / big;
    return big * sqrt(1.0f + r * r);
}

// lgamma: 8-term Lanczos (g = 7) for x >= 0.5, reflection below (as the Vulkan kernels).
inline float p210_lgamma_positive(float x)
{
    const float lc[8] = { 676.5203681218851f, -1259.1392167224028f, 771.32342877765313f, -176.61502916214059f,
        12.507343278686905f, -0.13857109526572012f, 9.9843695780195716e-6f, 1.5056327351493116e-7f };
    float t = x - 1.0f;
    float hi = t + 7.5f;
    float sum = 0.99999999999980993f;
    for (int i = 0; i < 8; ++i) sum += lc[i] / (t + (float)(i + 1));
    return 0.91893853320467274f + (t + 0.5f) * log(hi) - hi + log(sum);
}

inline float p210_lgamma(float x)
{
    // +inf at +-infinity and at the poles (zero and the negative integers), as C lgamma and CUDA's. Without this the
    // reflection sees sin(pi * x) ~ 1e-7 rather than 0 at a negative integer and returns a finite value, and the
    // Lanczos sum turns +infinity into inf - inf = NaN.
    if ((as_type<uint>(x) & 0x7FFFFFFFu) == 0x7F800000u) return INFINITY;
    if (x <= 0.0f && x == floor(x)) return INFINITY;
    if (x < 0.5f) return log(PARITY210_PI / fabs(sin(PARITY210_PI * x))) - p210_lgamma_positive(1.0f - x);
    return p210_lgamma_positive(x);
}

// Local helper: positive modulo for int.
inline int p210_pmod(int a, int m) {
    int r = a % m;
    return (r < 0) ? r + m : r;
}

// ==========================================================================
// MOVEMENT
// ==========================================================================

kernel void parity210_roll_1d(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& outerSize [[buffer(2)]],
    constant int& axisSize [[buffer(3)]],
    constant int& innerSize [[buffer(4)]],
    constant int& shift [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * axisSize * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int tmp = (int)gid / innerSize;
    int a = tmp % axisSize;
    int outer = tmp / axisSize;
    int srcAxis = p210_pmod(a - shift, axisSize);
    output[gid] = input[(outer * axisSize + srcAxis) * innerSize + inner];
}

kernel void parity210_flip_axis(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& outerSize [[buffer(2)]],
    constant int& axisSize [[buffer(3)]],
    constant int& innerSize [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * axisSize * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int tmp = (int)gid / innerSize;
    int a = tmp % axisSize;
    int outer = tmp / axisSize;
    int srcAxis = axisSize - 1 - a;
    output[gid] = input[(outer * axisSize + srcAxis) * innerSize + inner];
}

kernel void parity210_triu(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& batchSize [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& cols [[buffer(4)]],
    constant int& diagonal [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int total = batchSize * rows * cols;
    if ((int)gid >= total) return;
    int col = (int)gid % cols;
    int tmp = (int)gid / cols;
    int row = tmp % rows;
    output[gid] = ((col - row) >= diagonal) ? input[gid] : 0.0f;
}

kernel void parity210_tril(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& batchSize [[buffer(2)]],
    constant int& rows [[buffer(3)]],
    constant int& cols [[buffer(4)]],
    constant int& diagonal [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int total = batchSize * rows * cols;
    if ((int)gid >= total) return;
    int col = (int)gid % cols;
    int tmp = (int)gid / cols;
    int row = tmp % rows;
    output[gid] = ((col - row) <= diagonal) ? input[gid] : 0.0f;
}

kernel void parity210_diag_embed(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& batchSize [[buffer(2)]],
    constant int& diagLen [[buffer(3)]],
    constant int& matSize [[buffer(4)]],
    constant int& offset [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int total = batchSize * matSize * matSize;
    if ((int)gid >= total) return;
    int col = (int)gid % matSize;
    int tmp = (int)gid / matSize;
    int row = tmp % matSize;
    int b = tmp / matSize;
    int diagRow = (offset >= 0) ? row : row + offset;
    int diagCol = (offset >= 0) ? col - offset : col;
    if (diagRow == diagCol && diagRow >= 0 && diagRow < diagLen)
        output[gid] = input[b * diagLen + diagRow];
    else
        output[gid] = 0.0f;
}

// ==========================================================================
// CUMULATIVE
// ==========================================================================

kernel void parity210_cumsum_axis(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& outerSize [[buffer(2)]],
    constant int& axisSize [[buffer(3)]],
    constant int& innerSize [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int outer = (int)gid / innerSize;
    int base_ = outer * axisSize * innerSize + inner;
    float acc = 0.0f;
    for (int a = 0; a < axisSize; ++a) {
        acc += input[base_ + a * innerSize];
        output[base_ + a * innerSize] = acc;
    }
}

kernel void parity210_cumprod_axis(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& outerSize [[buffer(2)]],
    constant int& axisSize [[buffer(3)]],
    constant int& innerSize [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int outer = (int)gid / innerSize;
    int base_ = outer * axisSize * innerSize + inner;
    float acc = 1.0f;
    for (int a = 0; a < axisSize; ++a) {
        acc *= input[base_ + a * innerSize];
        output[base_ + a * innerSize] = acc;
    }
}

kernel void parity210_cummax_axis(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& outerSize [[buffer(2)]],
    constant int& axisSize [[buffer(3)]],
    constant int& innerSize [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int outer = (int)gid / innerSize;
    int base_ = outer * axisSize * innerSize + inner;
    if (axisSize <= 0) return;
    // input[0], then only a strictly greater element (ScanKernels.RunningMaxFloat), decided on the bits: the GPU
    // may flush subnormals in a float compare.
    device const uint* in_ = (device const uint*)input;
    device uint* out_ = (device uint*)output;
    uint acc = in_[base_];
    out_[base_] = acc;
    for (int a = 1; a < axisSize; ++a) {
        uint v = in_[base_ + a * innerSize];
        if (xf_gt(v, acc)) acc = v;
        out_[base_ + a * innerSize] = acc;
    }
}

kernel void parity210_cummin_axis(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& outerSize [[buffer(2)]],
    constant int& axisSize [[buffer(3)]],
    constant int& innerSize [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int outer = (int)gid / innerSize;
    int base_ = outer * axisSize * innerSize + inner;
    if (axisSize <= 0) return;
    // input[0], then only a strictly smaller element (ScanKernels.RunningMinFloat), on the bits.
    device const uint* in_ = (device const uint*)input;
    device uint* out_ = (device uint*)output;
    uint acc = in_[base_];
    out_[base_] = acc;
    for (int a = 1; a < axisSize; ++a) {
        uint v = in_[base_ + a * innerSize];
        if (xf_lt(v, acc)) acc = v;
        out_[base_ + a * innerSize] = acc;
    }
}

kernel void parity210_logcumsumexp_axis(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& outerSize [[buffer(2)]],
    constant int& axisSize [[buffer(3)]],
    constant int& innerSize [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int outer = (int)gid / innerSize;
    int base_ = outer * axisSize * innerSize + inner;
    if (axisSize <= 0) return;
    // Bootstrap from input[0] so initial -INFINITY doesn't produce NaN.
    float m = input[base_];
    float s = 1.0f;
    output[base_] = m;
    for (int a = 1; a < axisSize; ++a) {
        float x = input[base_ + a * innerSize];
        // Equal infinities would produce exp(NaN); count directly so
        // [-inf,-inf] and [+inf,+inf] stay inf throughout the scan.
        if (x == m && isinf(x)) { s += 1.0f; }
        else if (x > m) { s = s * exp(m - x) + 1.0f; m = x; }
        else { s += exp(x - m); }
        output[base_ + a * innerSize] = m + log(s);
    }
}

// ==========================================================================
// INDEXING
// ==========================================================================

kernel void parity210_take_linear(
    device const float* input [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& outSize [[buffer(3)]],
    constant int& inputLinearLen [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= outSize) return;
    int pos = indices[gid];
    // PyTorch-style negative index normalization.
    if (pos < 0) pos += inputLinearLen;
    output[gid] = (pos >= 0 && pos < inputLinearLen) ? input[pos] : 0.0f;
}

kernel void parity210_take_along_dim(
    device const float* input [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& outerSize [[buffer(3)]],
    constant int& idxAxis [[buffer(4)]],
    constant int& innerSize [[buffer(5)]],
    constant int& srcAxis [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * idxAxis * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int tmp = (int)gid / innerSize;
    int i = tmp % idxAxis;
    int outer = tmp / idxAxis;
    int target = indices[gid];
    if (target < 0) target += srcAxis;
    if (target < 0 || target >= srcAxis) { output[gid] = 0.0f; return; }
    int srcIdx = (outer * srcAxis + target) * innerSize + inner;
    output[gid] = input[srcIdx];
}

// NON-DETERMINISTIC (issue #382); see parity210_index_add_deterministic below.
kernel void parity210_index_add(
    device atomic_float* output [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device const float* source [[buffer(2)]],
    constant int& outerSize [[buffer(3)]],
    constant int& dstAxis [[buffer(4)]],
    constant int& innerSize [[buffer(5)]],
    constant int& idxLen [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * idxLen * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int tmp = (int)gid / innerSize;
    int i = tmp % idxLen;
    int outer = tmp / idxLen;
    int target = indices[i];
    if (target < 0) target += dstAxis;
    if (target < 0 || target >= dstAxis) return;
    int dstPos = (outer * dstAxis + target) * innerSize + inner;
    int srcPos = (outer * idxLen + i) * innerSize + inner;
    atomic_fetch_add_explicit(&output[dstPos], source[srcPos], memory_order_relaxed);
}

// parity210_index_add — bit-deterministic variant (issue #382).
// One thread per (outer, dstTarget, inner) output cell scans idxLen in fixed order.
kernel void parity210_index_add_deterministic(
    device float* output [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device const float* source [[buffer(2)]],
    constant int& outerSize [[buffer(3)]],
    constant int& dstAxis [[buffer(4)]],
    constant int& innerSize [[buffer(5)]],
    constant int& idxLen [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * dstAxis * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int tmp = (int)gid / innerSize;
    int dstTarget = tmp % dstAxis;
    int outer = tmp / dstAxis;

    float sum = 0.0f;
    for (int i = 0; i < idxLen; i++) {
        int t = indices[i];
        if (t < 0) t += dstAxis;
        if (t == dstTarget) {
            int srcPos = (outer * idxLen + i) * innerSize + inner;
            sum += source[srcPos];
        }
    }
    int dstPos = (outer * dstAxis + dstTarget) * innerSize + inner;
    output[dstPos] += sum;
}

kernel void parity210_index_copy(
    device float* output [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device const float* source [[buffer(2)]],
    constant int& outerSize [[buffer(3)]],
    constant int& dstAxis [[buffer(4)]],
    constant int& innerSize [[buffer(5)]],
    constant int& idxLen [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * idxLen * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int tmp = (int)gid / innerSize;
    int i = tmp % idxLen;
    int outer = tmp / idxLen;
    int target = indices[i];
    if (target < 0) target += dstAxis;
    if (target < 0 || target >= dstAxis) return;
    output[(outer * dstAxis + target) * innerSize + inner] =
        source[(outer * idxLen + i) * innerSize + inner];
}

kernel void parity210_index_fill(
    device float* output [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    constant float& fillValue [[buffer(2)]],
    constant int& outerSize [[buffer(3)]],
    constant int& dstAxis [[buffer(4)]],
    constant int& innerSize [[buffer(5)]],
    constant int& idxLen [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    int total = outerSize * idxLen * innerSize;
    if ((int)gid >= total) return;
    int inner = (int)gid % innerSize;
    int tmp = (int)gid / innerSize;
    int i = tmp % idxLen;
    int outer = tmp / idxLen;
    int target = indices[i];
    if (target < 0) target += dstAxis;
    if (target < 0 || target >= dstAxis) return;
    output[(outer * dstAxis + target) * innerSize + inner] = fillValue;
}

kernel void parity210_masked_scatter(
    device float* output [[buffer(0)]],
    device const char* mask [[buffer(1)]],
    device const int* prefixSum [[buffer(2)]],
    device const float* source [[buffer(3)]],
    constant int& total [[buffer(4)]],
    constant int& sourceLen [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= total) return;
    if (mask[gid]) {
        int srcIdx = prefixSum[gid];
        // Guard against inconsistent prefix metadata or a short source.
        if (srcIdx >= 0 && srcIdx < sourceLen) output[gid] = source[srcIdx];
    }
}

// ==========================================================================
// ELEMENT-WISE BINARY
// ==========================================================================

kernel void parity210_hypot(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]], constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    out[gid] = p210_hypot(a[gid], b[gid]);
}

kernel void parity210_copysign(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]], constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    // IEngine.TensorCopysign semantics: negative only for a sign source below zero (-0 and NaN give |a|). Decided
    // on the bits, so a device that flushes subnormals in comparisons still sees -1e-45 as negative.
    uint sb = as_type<uint>(b[gid]), mag = as_type<uint>(a[gid]) & 0x7FFFFFFFu;
    uint sm = sb & 0x7FFFFFFFu;
    out[gid] = as_type<float>((sb >> 31) != 0u && sm != 0u && sm <= 0x7F800000u ? (mag | 0x80000000u) : mag);
}

kernel void parity210_fmod(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]], constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    // IEngine.TensorFmod: a zero divisor gives 0, otherwise a - trunc(a / b) * b (so an infinite divisor gives NaN).
    float av = a[gid], bv = b[gid];
    out[gid] = bv == 0.0f ? 0.0f : av - trunc(av / bv) * bv;
}

kernel void parity210_remainder(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]], constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    float av = a[gid], bv = b[gid];
    if (bv == 0.0f) { out[gid] = 0.0f; return; } // as IEngine.TensorRemainder
    float q = floor(av / bv);
    out[gid] = av - q * bv;
}

kernel void parity210_float_power(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]], constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    out[gid] = pow(a[gid], b[gid]);
}

kernel void parity210_log_add_exp(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]], constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    float av = a[gid], bv = b[gid];
    // Short-circuit equal infinities so inf-inf = NaN doesn't contaminate.
    if (av == bv && isinf(av)) { out[gid] = av; return; }
    float m = max(av, bv);
    float s = min(av, bv);
    out[gid] = m + p210_log1p(exp(s - m));
}

kernel void parity210_log_add_exp2(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]], constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    float av = a[gid], bv = b[gid];
    if (av == bv && isinf(av)) { out[gid] = av; return; }
    float m = max(av, bv);
    float s = min(av, bv);
    out[gid] = m + log2(1.0f + exp2(s - m));
}

kernel void parity210_xlogy(
    device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
    device float* out [[buffer(2)]], constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    float xv = x[gid];
    out[gid] = (xv == 0.0f) ? 0.0f : xv * log(y[gid]);
}

kernel void parity210_xlog1py(
    device const float* x [[buffer(0)]], device const float* y [[buffer(1)]],
    device float* out [[buffer(2)]], constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    float xv = x[gid];
    out[gid] = (xv == 0.0f) ? 0.0f : xv * p210_log1p(y[gid]);
}

// ==========================================================================
// ELEMENT-WISE UNARY SPECIAL
// ==========================================================================

kernel void parity210_erfc(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    output[gid] = p210_erfc(input[gid]);
}

kernel void parity210_erfinv(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    float y = input[gid];
    // Domain: [-1, 1]. Exact +/-1 -> +/-infinity; anything strictly outside is NaN.
    if (y == 1.0f) { output[gid] = INFINITY; return; }
    if (y == -1.0f) { output[gid] = -INFINITY; return; }
    if (!(y > -1.0f && y < 1.0f)) { output[gid] = NAN; return; }
    float ln = log(1.0f - y * y);
    float a = 0.147f;
    float t = 2.0f / (PARITY210_PI * a) + ln * 0.5f;
    float xs = copysign(sqrt(sqrt(t * t - ln / a) - t), y);
    for (int k = 0; k < 2; ++k) {
        float e = p210_erf(xs);
        float df = 2.0f / sqrt(PARITY210_PI) * exp(-xs * xs);
        xs -= (e - y) / df;
    }
    output[gid] = xs;
}

kernel void parity210_lgamma_approx(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    output[gid] = p210_lgamma(input[gid]);
}

kernel void parity210_digamma(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    float x = input[gid];
    float result = 0.0f;
    // Reflection for x <= 0 (avoids log of non-positive in asymptotic tail).
    // psi(x) = psi(1-x) - pi * cot(pi*x); poles at non-positive integers.
    if (x <= 0.0f) {
        if (x == floor(x)) { output[gid] = NAN; return; }
        float sp = sin(PARITY210_PI * x);
        result = -PARITY210_PI * cos(PARITY210_PI * x) / sp;
        x = 1.0f - x;
    }
    // Bounded for-loop — x += 1 on -INFINITY stays at -INFINITY.
    for (int step = 0; step < 64 && x < 6.0f; ++step) { result -= 1.0f / x; x += 1.0f; }
    float inv = 1.0f / x;
    float inv2 = inv * inv;
    result += log(x) - 0.5f * inv
            - inv2 * ((1.0f/12.0f)
              - inv2 * ((1.0f/120.0f)
                - inv2 * (1.0f/252.0f)));
    output[gid] = result;
}

inline float p210_i0(float x) {
    float ax = fabs(x);
    // Asymptotic branch is exp(ax)/sqrt(ax); at ax=+inf that's inf/inf=NaN.
    if (isinf(ax)) return INFINITY;
    if (ax < 3.75f) {
        float y = (x / 3.75f); y = y * y;
        return 1.0f + y * (3.5156229f + y * (3.0899424f + y * (1.2067492f
                + y * (0.2659732f + y * (0.0360768f + y * 0.0045813f)))));
    } else {
        float y = 3.75f / ax;
        float ans = 0.39894228f + y * (0.01328592f + y * (0.00225319f
                + y * (-0.00157565f + y * (0.00916281f + y * (-0.02057706f
                + y * (0.02635537f + y * (-0.01647633f + y * 0.00392377f)))))));
        return (exp(ax) / sqrt(ax)) * ans;
    }
}

inline float p210_i1(float x) {
    float ax = fabs(x);
    // I1 is odd: I1(+inf) = +inf, I1(-inf) = -inf.  Avoid exp/sqrt NaN.
    if (isinf(ax)) return copysign((float)INFINITY, x);
    float ans;
    if (ax < 3.75f) {
        float y = (x / 3.75f); y = y * y;
        ans = ax * (0.5f + y * (0.87890594f + y * (0.51498869f + y * (0.15084934f
                + y * (0.02658733f + y * (0.00301532f + y * 0.00032411f))))));
    } else {
        float y = 3.75f / ax;
        ans = 0.39894228f + y * (-0.03988024f + y * (-0.00362018f
                + y * (0.00163801f + y * (-0.01031555f + y * (0.02282967f
                + y * (-0.02895312f + y * (0.01787654f + y * -0.00420059f)))))));
        ans *= (exp(ax) / sqrt(ax));
    }
    return (x < 0.0f) ? -ans : ans;
}

kernel void parity210_i0(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    output[gid] = p210_i0(input[gid]);
}

kernel void parity210_i1(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    output[gid] = p210_i1(input[gid]);
}

// i0e / i1e compute their own scaled polynomials directly so the
// intermediate `exp(ax) * exp(-ax)` never overflows for large |x|.
// For |x| < 3.75 the series is already bounded; for |x| >= 3.75 the
// exp(ax) factor the helpers would produce cancels with exp(-|x|), so
// we fold the cancellation in and evaluate (1/sqrt(|x|)) * ans directly.
kernel void parity210_i0e(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    float x = input[gid];
    float ax = fabs(x);
    float ans;
    if (ax < 3.75f) {
        float y = (x / 3.75f); y = y * y;
        ans = 1.0f + y * (3.5156229f + y * (3.0899424f + y * (1.2067492f
                + y * (0.2659732f + y * (0.0360768f + y * 0.0045813f)))));
        ans = exp(-ax) * ans;
    } else {
        float y = 3.75f / ax;
        ans = 0.39894228f + y * (0.01328592f + y * (0.00225319f
                + y * (-0.00157565f + y * (0.00916281f + y * (-0.02057706f
                + y * (0.02635537f + y * (-0.01647633f + y * 0.00392377f)))))));
        // Large-|x| form already absorbs the exp(-ax) cancellation.
        ans = ans / sqrt(ax);
    }
    output[gid] = ans;
}

kernel void parity210_i1e(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    float x = input[gid];
    float ax = fabs(x);
    float ans;
    if (ax < 3.75f) {
        float y = (x / 3.75f); y = y * y;
        ans = ax * (0.5f + y * (0.87890594f + y * (0.51498869f + y * (0.15084934f
                + y * (0.02658733f + y * (0.00301532f + y * 0.00032411f))))));
        ans = exp(-ax) * ans;
    } else {
        float y = 3.75f / ax;
        ans = 0.39894228f + y * (-0.03988024f + y * (-0.00362018f
                + y * (0.00163801f + y * (-0.01031555f + y * (0.02282967f
                + y * (-0.02895312f + y * (0.01787654f + y * -0.00420059f)))))));
        ans = ans / sqrt(ax);
    }
    output[gid] = (x < 0.0f) ? -ans : ans;
}

// ==========================================================================
// PREDICATES + NUMERIC HYGIENE
// ==========================================================================

kernel void parity210_is_finite(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    float x = input[gid];
    output[gid] = (isfinite(x)) ? 1.0f : 0.0f;
}

kernel void parity210_is_nan(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    output[gid] = isnan(input[gid]) ? 1.0f : 0.0f;
}

kernel void parity210_is_inf(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]], uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    output[gid] = isinf(input[gid]) ? 1.0f : 0.0f;
}

kernel void parity210_nan_to_num(
    device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
    constant int& size [[buffer(2)]],
    constant float& nanVal [[buffer(3)]],
    constant float& posInfVal [[buffer(4)]],
    constant float& negInfVal [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    float x = input[gid];
    if (isnan(x)) output[gid] = nanVal;
    else if (isinf(x)) output[gid] = (x > 0.0f) ? posInfVal : negInfVal;
    else output[gid] = x;
}

// ==========================================================================
// PAIRWISE
// ==========================================================================

kernel void parity210_cosine_similarity_last(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& n [[buffer(3)]], constant int& d [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= n) return;
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    int base_ = (int)gid * d;
    for (int k = 0; k < d; ++k) {
        float av = a[base_ + k], bv = b[base_ + k];
        dot += av * bv; na += av * av; nb += bv * bv;
    }
    // Each norm clamped on its own (max(|a|, eps) * max(|b|, eps)), as IEngine.TensorCosineSimilarity does.
    float denom = max(sqrt(na), eps) * max(sqrt(nb), eps);
    out[gid] = dot / denom;
}

kernel void parity210_cdist_l2(
    device const float* x1 [[buffer(0)]], device const float* x2 [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& n [[buffer(3)]], constant int& m [[buffer(4)]],
    constant int& d [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int total = n * m;
    if ((int)gid >= total) return;
    int j = (int)gid % m;
    int i = (int)gid / m;
    float acc = 0.0f;
    for (int k = 0; k < d; ++k) {
        float v = x1[i * d + k] - x2[j * d + k];
        acc += v * v;
    }
    out[gid] = sqrt(acc);
}

kernel void cosine_similarity(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& batch_size [[buffer(3)]], constant int& dim [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= batch_size) return;
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    int base_ = (int)gid * dim;
    for (int k = 0; k < dim; ++k) {
        float av = a[base_ + k], bv = b[base_ + k];
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
    }
    out[gid] = dot / (sqrt(na) * sqrt(nb) + 1.0e-8f);
}

kernel void pairwise_distance_squared(
    device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& m [[buffer(3)]], constant int& n [[buffer(4)]],
    constant int& dim [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= m * n) return;
    int row = (int)gid / n;
    int col = (int)gid % n;
    float acc = 0.0f;
    for (int k = 0; k < dim; ++k) {
        float diff = a[row * dim + k] - b[col * dim + k];
        acc += diff * diff;
    }
    out[gid] = acc;
}

// ==========================================================================
// CLAMP
// ==========================================================================

kernel void parity210_clamp_min_max(
    device const float* input [[buffer(0)]],
    device const float* lo [[buffer(1)]],
    device const float* hi [[buffer(2)]],
    device float* output [[buffer(3)]],
    constant int& size [[buffer(4)]],
    constant int& hasLo [[buffer(5)]],
    constant int& hasHi [[buffer(6)]],
    uint gid [[thread_position_in_grid]])
{
    if ((int)gid >= size) return;
    // x < lo ? lo : x, then c > hi ? hi : c (the CPU clamp), on the bits.
    uint x = as_type<uint>(input[gid]);
    if (hasLo != 0) { uint l = as_type<uint>(lo[gid]); if (xf_lt(x, l)) x = l; }
    if (hasHi != 0) { uint h = as_type<uint>(hi[gid]); if (xf_gt(x, h)) x = h; }
    output[gid] = as_type<float>(x);
}

// ===== Missing-kernels audit (MSL, translated from verified CUDA-C) =====
float p210_zeta_scalar(float x, float q) {
    if (x == 1.0f) return INFINITY;
    if (q <= 0.0f && q == floor(q)) return INFINITY;
    float sum = 0.0f;
    for (int k = 0; k < 12; k++) sum += pow(q + (float)k, -x);
    float Nq = 12.0f + q; float lnNq = log(Nq);
    float cont = exp((1.0f - x) * lnNq) / (x - 1.0f);
    float halfTerm = 0.5f * exp(-x * lnNq);
    const float b2k[8] = { 1.0f/6.0f, -1.0f/30.0f, 1.0f/42.0f, -1.0f/30.0f, 5.0f/66.0f, -691.0f/2730.0f, 7.0f/6.0f, -3617.0f/510.0f };
    const float fact2k[8] = { 2.0f, 24.0f, 720.0f, 40320.0f, 3628800.0f, 479001600.0f, 87178291200.0f, 20922789888000.0f };
    float corr = 0.0f; float xPow = exp(-x * lnNq) / Nq; float invNq2 = 1.0f / (Nq * Nq); float rising = x;
    for (int j = 1; j <= 8; j++) {
        if (j > 1) { rising *= (x + 2.0f*(float)(j-1) - 2.0f) * (x + 2.0f*(float)(j-1) - 1.0f); xPow *= invNq2; }
        corr += (b2k[j-1] / fact2k[j-1]) * rising * xPow;
    }
    return sum + cont + halfTerm + corr;
}
float p210_polygamma_scalar(int n, float x) {
    if (x <= 0.0f && x == floor(x)) return INFINITY;
    float recurrence = 0.0f; float xd = x; int signN = (n & 1) == 1 ? 1 : -1;
    while (xd < 10.0f) { recurrence += (float)signN * exp(p210_lgamma((float)(n+1)) - (float)(n+1) * log(xd)); xd += 1.0f; }
    float lnX = log(xd);
    float asympt = exp(p210_lgamma((float)n) - (float)n * lnX) + 0.5f * exp(p210_lgamma((float)(n+1)) - (float)(n+1) * lnX);
    const float b2k[8] = { 1.0f/6.0f, -1.0f/30.0f, 1.0f/42.0f, -1.0f/30.0f, 5.0f/66.0f, -691.0f/2730.0f, 7.0f/6.0f, -3617.0f/510.0f };
    float invX2 = 1.0f / (xd * xd); float xPow = exp(-(float)n * lnX);
    for (int k = 1; k <= 8; k++) { xPow *= invX2; asympt += b2k[k-1] * exp(p210_lgamma((float)(2*k+n)) - p210_lgamma((float)(2*k+1))) * xPow; }
    return recurrence + (float)signN * asympt;
}

static inline void p210_atomicReduceF(device atomic_uint* a, float val, int mode) {
    uint old = atomic_load_explicit(a, memory_order_relaxed);
    bool ok = false;
    while (!ok) {
        float pf = as_type<float>(old);
        float nv = (mode==0)?(pf+val):(mode==1)?(pf*val):(mode==2)?fmax(pf,val):fmin(pf,val);
        uint des = as_type<uint>(nv);
        ok = atomic_compare_exchange_weak_explicit(a, &old, des, memory_order_relaxed, memory_order_relaxed);
    }
}

kernel void parity210_reflect_pad_1d(
    device const float* inp [[buffer(0)]],
    device float* outp [[buffer(1)]],
    constant int& batch [[buffer(2)]],
    constant int& L [[buffer(3)]],
    constant int& Lp [[buffer(4)]],
    constant int& pad [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx >= batch*Lp) return;
    int j = idx % Lp; int b = idx / Lp; int src;
    if (j < pad) src = pad - j; else if (j < pad + L) src = j - pad; else src = L - 2 - (j - pad - L);
    outp[idx] = inp[b*L + src];
}

kernel void parity210_stft_mag_phase(
    device const float* padded [[buffer(0)]],
    device const float* window [[buffer(1)]],
    device float* mag [[buffer(2)]],
    device float* phase [[buffer(3)]],
    constant int& batch [[buffer(4)]],
    constant int& Lp [[buffer(5)]],
    constant int& nFft [[buffer(6)]],
    constant int& hop [[buffer(7)]],
    constant int& numFrames [[buffer(8)]],
    constant int& numFreqs [[buffer(9)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; int total = batch*numFreqs*numFrames; if (idx >= total) return;
    int frame = idx % numFrames; int tmp = idx / numFrames; int k = tmp % numFreqs; int b = tmp / numFreqs;
    int start = frame * hop; int inOff = b * Lp; float re = 0.0f, im = 0.0f;
    // Twiddle from the integer phase m = k*i mod nFft (#1680): the angle stays in [-pi, pi] and the quarter
    // turns are exact, as an FFT's are. cos/sin of -2*pi*k*i/nFft, with |angle| up to pi*nFft, left the DC and
    // Nyquist bins of a real frame a spurious imaginary part: a wrong phase there, amplified by 1/|C| in its gradient.
    float tw = -2.0f * M_PI_F / (float)nFft; int m = 0;
    for (int i = 0; i < nFft; i++) {
        float x = padded[inOff + start + i] * window[i];
        float c; float s;
        if (m == 0) { c = 1.0f; s = 0.0f; }
        else if (2 * m == nFft) { c = -1.0f; s = 0.0f; }
        else if (4 * m == nFft) { c = 0.0f; s = -1.0f; }
        else if (4 * m == 3 * nFft) { c = 0.0f; s = 1.0f; }
        else { float t = (tw < 0.0f ? -2.0f : 2.0f) * (float)(2 * m > nFft ? m - nFft : m) / (float)nFft; c = cospi(t); s = sinpi(t); }
        re += x * c; im += x * s;
        m += k; if (m >= nFft) m -= nFft;
    }
    int outOff = b*numFreqs*numFrames + k*numFrames + frame;
    mag[outOff] = sqrt(re*re + im*im); phase[outOff] = atan2(im, re);
}

kernel void parity210_phase_vocoder(
    device const float* mag [[buffer(0)]],
    device const float* phase [[buffer(1)]],
    device float* newMag [[buffer(2)]],
    device float* newPhase [[buffer(3)]],
    constant int& leading [[buffer(4)]],
    constant int& numFrames [[buffer(5)]],
    constant int& numFreqs [[buffer(6)]],
    constant int& outFrames [[buffer(7)]],
    constant float& rate [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    // Layout is [numFreqs, numFrames] — TIME contiguous-inner, matching build_spectrum and
    // CpuEngine's vocoder. The old outer-axis reading interpolated across frequency bins.
    int idx = (int)gid; if (idx >= leading*numFreqs) return;
    int f = idx % numFreqs; int b = idx / numFreqs;
    int row = b*numFreqs*numFrames + f*numFrames;
    int outRow = b*numFreqs*outFrames + f*outFrames;
    float accPhase = 0.0f;
    for (int t = 0; t < outFrames; t++) {
        float srcT = (float)t * rate; int t0 = (int)floor(srcT);
        if (t0 > numFrames-1) t0 = numFrames-1;
        int t1 = min(t0+1, numFrames-1); float frac = srcT - (float)t0;
        float m0 = mag[row + t0]; float m1 = mag[row + t1];
        newMag[outRow + t] = (1.0f-frac)*m0 + frac*m1;
        float dp = 0.0f;
        if (t0+1 < numFrames) { dp = phase[row + t0 + 1] - phase[row + t0]; dp -= 2.0f*M_PI_F * round(dp/(2.0f*M_PI_F)); }
        accPhase += dp; newPhase[outRow + t] = accPhase;
    }
}

kernel void parity210_build_spectrum(
    device const float* mag [[buffer(0)]],
    device const float* phase [[buffer(1)]],
    device float* specRe [[buffer(2)]],
    device float* specIm [[buffer(3)]],
    constant int& batch [[buffer(4)]],
    constant int& numFreqs [[buffer(5)]],
    constant int& numFrames [[buffer(6)]],
    constant int& nFft [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx >= batch*numFrames) return;
    int frame = idx % numFrames; int b = idx / numFrames; int magOff = b*numFreqs*numFrames; int specOff = idx * nFft;
    for (int k = 0; k < nFft; k++) { specRe[specOff+k] = 0.0f; specIm[specOff+k] = 0.0f; }
    for (int k = 0; k < numFreqs && k < nFft; k++) { float m = mag[magOff + k*numFrames + frame]; float p = phase[magOff + k*numFrames + frame]; specRe[specOff+k] = m*cos(p); specIm[specOff+k] = m*sin(p); }
    for (int k = 1; k < numFreqs - 1; k++) { int dst = nFft - k; if (dst >= 0 && dst < nFft && k < nFft) { specRe[specOff+dst] = specRe[specOff+k]; specIm[specOff+dst] = -specIm[specOff+k]; } }
}

kernel void parity210_istft_from_spectrum(
    device const float* specRe [[buffer(0)]],
    device const float* specIm [[buffer(1)]],
    device const float* window [[buffer(2)]],
    device float* result [[buffer(3)]],
    device float* windowSum [[buffer(4)]],
    constant int& batch [[buffer(5)]],
    constant int& numFrames [[buffer(6)]],
    constant int& nFft [[buffer(7)]],
    constant int& hop [[buffer(8)]],
    constant int& outputLength [[buffer(9)]],
    constant int& center [[buffer(10)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; int total = batch*outputLength; if (idx >= total) return;
    int outIdx = idx % outputLength; int b = idx / outputLength; float resultAcc = 0.0f; float windowAcc = 0.0f;
    for (int frame = 0; frame < numFrames; frame++) {
        // No max(0, ..) — see CpuEngine.ISTFT: clamping SHIFTS the frames whose centre precedes sample 0
        // instead of trimming them, wrecking the head and collapsing the window sum to ~1e-8.
        int writeStart = center ? frame*hop - nFft/2 : frame*hop; int i = outIdx - writeStart;
        if (i >= 0 && i < nFft) {
            int specOff = (b*numFrames + frame) * nFft; float acc = 0.0f;
            for (int k = 0; k < nFft; k++) { float a = 2.0f*M_PI_F*(float)k*(float)i/(float)nFft; acc += specRe[specOff+k]*cos(a) - specIm[specOff+k]*sin(a); }
            float w = window[i]; resultAcc += acc*(1.0f/(float)nFft)*w; windowAcc += w*w;
        }
    }
    result[idx] = resultAcc; windowSum[idx] = windowAcc;
}

kernel void parity210_istft_normalize(
    device float* result [[buffer(0)]],
    device const float* windowSum [[buffer(1)]],
    constant int& total [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx >= total) return;
    float ws = windowSum[idx]; if (ws > 1e-8f) result[idx] = result[idx] / ws;
}

kernel void parity210_logical_op(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& mode [[buffer(3)]],
    constant int& n [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    int i = (int)gid; if (i >= n) return;
    int ba = (a[i] != 0.0f); int bb = (b[i] != 0.0f);
    int r = (mode == 0) ? (ba && bb) : (mode == 1) ? (ba || bb) : (ba != bb);
    out[i] = r ? 1.0f : 0.0f;
}

kernel void parity210_logical_not(
    device const float* a [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    int i = (int)gid; if (i >= n) return;
    out[i] = (a[i] != 0.0f) ? 0.0f : 1.0f;
}

kernel void parity210_shifted_diff(
    device const float* x [[buffer(0)]],
    device float* mask [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    int i = (int)gid; if (i >= n) return;
    mask[i] = (i == 0 || x[i] != x[i-1]) ? 1.0f : 0.0f;
}

kernel void parity210_masks_to_boxes(
    device const float* masks [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& N [[buffer(2)]],
    constant int& H [[buffer(3)]],
    constant int& W [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    int n = (int)gid; if (n >= N) return;
    int xMin = W, yMin = H, xMax = -1, yMax = -1; int planeOff = n * H * W;
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if (masks[planeOff + y*W + x] != 0.0f) { if (x<xMin)xMin=x; if (x>xMax)xMax=x; if (y<yMin)yMin=y; if (y>yMax)yMax=y; }
    int o = n * 4;
    if (xMax < 0) { out[o]=0.0f; out[o+1]=0.0f; out[o+2]=0.0f; out[o+3]=0.0f; }
    else { out[o]=(float)xMin; out[o+1]=(float)yMin; out[o+2]=(float)xMax; out[o+3]=(float)yMax; }
}

kernel void parity210_pairwise_iou(
    device const float* boxes [[buffer(0)]],
    device float* iou [[buffer(1)]],
    constant int& N [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx >= N*N) return; int j = idx % N; int i = idx / N;
    float ix1=boxes[i*4],iy1=boxes[i*4+1],ix2=boxes[i*4+2],iy2=boxes[i*4+3];
    float jx1=boxes[j*4],jy1=boxes[j*4+1],jx2=boxes[j*4+2],jy2=boxes[j*4+3];
    float ai=fmax(0.0f,ix2-ix1)*fmax(0.0f,iy2-iy1); float aj=fmax(0.0f,jx2-jx1)*fmax(0.0f,jy2-jy1);
    float iw=fmax(0.0f,fmin(ix2,jx2)-fmax(ix1,jx1)); float ih=fmax(0.0f,fmin(iy2,jy2)-fmax(iy1,jy1));
    float inter=iw*ih; float uni=ai+aj-inter; iou[idx]=(uni>0.0f)?inter/uni:0.0f;
}

kernel void parity210_histogramdd(
    device const float* samples [[buffer(0)]],
    device atomic_float* hist [[buffer(1)]],
    device const int* bins [[buffer(2)]],
    device const float* mins [[buffer(3)]],
    device const float* maxs [[buffer(4)]],
    constant int& n [[buffer(5)]],
    constant int& d [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    int i = (int)gid; if (i >= n) return; int linIdx = 0; int valid = 1;
    for (int k = 0; k < d; k++) { float v = samples[i*d + k]; float mn = mins[k]; float mx = maxs[k]; if (!(v >= mn && v <= mx)) { valid = 0; break; } int kIdx; if (v == mx) { kIdx = bins[k] - 1; } else { float width = (mx - mn) / (float)bins[k]; kIdx = (int)floor((v - mn) / width); if (kIdx >= bins[k]) kIdx = bins[k] - 1; if (kIdx < 0) kIdx = 0; } linIdx = linIdx * bins[k] + kIdx; }
    if (valid) atomic_fetch_add_explicit(&hist[linIdx], 1.0f, memory_order_relaxed);
}

kernel void parity210_gridsample_backward_input(
    device const float* gradOut [[buffer(0)]],
    device const float* grid [[buffer(1)]],
    device atomic_float* gradIn [[buffer(2)]],
    constant int& batch [[buffer(3)]],
    constant int& H [[buffer(4)]],
    constant int& W [[buffer(5)]],
    constant int& C [[buffer(6)]],
    constant int& outH [[buffer(7)]],
    constant int& outW [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; int total = batch*outH*outW*C; if (idx >= total) return;
    int ow = idx % outW; int tmp = idx / outW; int oh = tmp % outH; tmp /= outH; int c = tmp % C; int b = tmp / C;
    int gridBase = ((b*outH + oh)*outW + ow)*2; float gx = grid[gridBase]; float gy = grid[gridBase+1];
    float srcH = (gy + 1.0f) * 0.5f * (float)(H - 1); float srcW = (gx + 1.0f) * 0.5f * (float)(W - 1);
    // #1134: false for a NaN or infinite point, which passes no gradient; the bit test keeps fast math from folding it.
    // At exactly -1 the output is 0 but its derivative is not (the corner at index 0 is in range), so -1 is included.
    if (!(srcH >= -1.0f && srcH < (float)H && srcW >= -1.0f && srcW < (float)W && (as_type<uint>(srcH) & 0x7FFFFFFFu) < 0x7F800000u && (as_type<uint>(srcW) & 0x7FFFFFFFu) < 0x7F800000u)) return;
    int h0 = (int)floor(srcH); int h1 = h0 + 1; int w0 = (int)floor(srcW); int w1 = w0 + 1;
    float lh = srcH - (float)h0; float lw = srcW - (float)w0; float g = gradOut[idx];
    if (h0>=0 && h0<H && w0>=0 && w0<W) atomic_fetch_add_explicit(&gradIn[((b*C+c)*H+h0)*W+w0], g*(1.0f-lh)*(1.0f-lw), memory_order_relaxed);
    if (h0>=0 && h0<H && w1>=0 && w1<W) atomic_fetch_add_explicit(&gradIn[((b*C+c)*H+h0)*W+w1], g*(1.0f-lh)*lw, memory_order_relaxed);
    if (h1>=0 && h1<H && w0>=0 && w0<W) atomic_fetch_add_explicit(&gradIn[((b*C+c)*H+h1)*W+w0], g*lh*(1.0f-lw), memory_order_relaxed);
    if (h1>=0 && h1<H && w1>=0 && w1<W) atomic_fetch_add_explicit(&gradIn[((b*C+c)*H+h1)*W+w1], g*lh*lw, memory_order_relaxed);
}

kernel void parity210_gridsample_backward_grid(
    device const float* gradOut [[buffer(0)]],
    device const float* input [[buffer(1)]],
    device const float* grid [[buffer(2)]],
    device float* gradGrid [[buffer(3)]],
    constant int& batch [[buffer(4)]],
    constant int& H [[buffer(5)]],
    constant int& W [[buffer(6)]],
    constant int& C [[buffer(7)]],
    constant int& outH [[buffer(8)]],
    constant int& outW [[buffer(9)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx >= batch*outH*outW) return;
    int ow = idx % outW; int tmp = idx / outW; int oh = tmp % outH; int b = tmp / outH;
    int gridBase = ((b*outH+oh)*outW+ow)*2; float gx = grid[gridBase]; float gy = grid[gridBase+1];
    float srcH = (gy+1.0f)*0.5f*(float)(H-1); float srcW = (gx+1.0f)*0.5f*(float)(W-1);
    float gradGx = 0.0f; float gradGy = 0.0f;
    // #1134: false for a NaN or infinite point, which passes no gradient; the bit test keeps fast math from folding it.
    // At exactly -1 the output is 0 but its derivative is not (the corner at index 0 is in range), so -1 is included.
    if (srcH >= -1.0f && srcH < (float)H && srcW >= -1.0f && srcW < (float)W && (as_type<uint>(srcH) & 0x7FFFFFFFu) < 0x7F800000u && (as_type<uint>(srcW) & 0x7FFFFFFFu) < 0x7F800000u) {
        int h0 = (int)floor(srcH); int h1 = h0+1; int w0 = (int)floor(srcW); int w1 = w0+1;
        float lh = srcH-(float)h0; float lw = srcW-(float)w0;
        int in00 = (h0>=0&&h0<H&&w0>=0&&w0<W); int in01 = (h0>=0&&h0<H&&w1>=0&&w1<W);
        int in10 = (h1>=0&&h1<H&&w0>=0&&w0<W); int in11 = (h1>=0&&h1<H&&w1>=0&&w1<W);
        for (int c = 0; c < C; c++) {
            float v00 = in00 ? input[((b*C+c)*H+h0)*W+w0] : 0.0f; float v01 = in01 ? input[((b*C+c)*H+h0)*W+w1] : 0.0f;
            float v10 = in10 ? input[((b*C+c)*H+h1)*W+w0] : 0.0f; float v11 = in11 ? input[((b*C+c)*H+h1)*W+w1] : 0.0f;
            float dH = (1.0f-lw)*(v10-v00) + lw*(v11-v01); float dW = (1.0f-lh)*(v01-v00) + lh*(v11-v10);
            float go = gradOut[((b*C+c)*outH+oh)*outW+ow];
            gradGx += go * dW * (float)(W-1)*0.5f; gradGy += go * dH * (float)(H-1)*0.5f;
        }
    }
    gradGrid[gridBase] = gradGx; gradGrid[gridBase+1] = gradGy;
}

kernel void parity210_take_along_dim_f(
    device const float* input [[buffer(0)]],
    device const float* indices [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& outerSize [[buffer(3)]],
    constant int& axisOut [[buffer(4)]],
    constant int& innerSize [[buffer(5)]],
    constant int& axisIn [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; int total = outerSize*axisOut*innerSize; if (idx >= total) return;
    int inner = idx % innerSize; int outer = (idx / innerSize) / axisOut; int srcJ = (int)indices[idx];
    if (srcJ < 0 || srcJ >= axisIn) { output[idx] = 0.0f; return; }
    output[idx] = input[(outer * axisIn + srcJ) * innerSize + inner];
}

kernel void parity210_cross3(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& outerSize [[buffer(3)]],
    constant int& innerSize [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx >= outerSize * innerSize) return;
    int inner = idx % innerSize; int outer = idx / innerSize; int p = outer * 3 * innerSize + inner;
    float a0=a[p],a1=a[p+innerSize],a2=a[p+2*innerSize]; float b0=b[p],b1=b[p+innerSize],b2=b[p+2*innerSize];
    output[p]=a1*b2-a2*b1; output[p+innerSize]=a2*b0-a0*b2; output[p+2*innerSize]=a0*b1-a1*b0;
}

kernel void parity210_ldexp(
    device const float* input [[buffer(0)]],
    device const int* exponents [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx >= size) return; output[idx] = ldexp(input[idx], exponents[idx]);
}

kernel void parity210_kron2d(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& am [[buffer(3)]],
    constant int& an [[buffer(4)]],
    constant int& bp [[buffer(5)]],
    constant int& bq [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; int outCols = an*bq; int total=(am*bp)*outCols; if (idx>=total) return;
    int oc=idx%outCols; int orow=idx/outCols; int i=orow/bp; int k=orow%bp; int j=oc/bq; int l=oc%bq;
    output[idx] = a[i*an+j] * b[k*bq+l];
}

kernel void parity210_search_sorted(
    device const float* seq [[buffer(0)]],
    device const float* values [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& seqLen [[buffer(3)]],
    constant int& numValues [[buffer(4)]],
    constant int& right [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx >= numValues) return; float v = values[idx]; int lo=0, hi=seqLen;
    int vNan=(as_type<uint>(v)&0x7FFFFFFFu)>0x7F800000u;
    // torch.searchsorted moves right on !(seq[mid] >= v) (!(seq[mid] > v) for right), so every comparison with a NaN
    // moves right; the NaN test reads the bits so fast-math cannot fold it away.
    while (lo < hi) { int mid=(lo+hi)>>1; float s=seq[mid]; int nan=vNan||((as_type<uint>(s)&0x7FFFFFFFu)>0x7F800000u); int cond=nan||((right!=0)?(s<=v):(s<v)); if (cond) lo=mid+1; else hi=mid; }
    output[idx] = (float)lo;
}

kernel void parity210_next_after(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx >= size) return; float av=a[idx], bv=b[idx];
    uint ua=as_type<uint>(av), ub=as_type<uint>(bv);
    int aNan=(((ua>>23)&0xFFu)==0xFFu)&&((ua&0x7FFFFFu)!=0u); int bNan=(((ub>>23)&0xFFu)==0xFFu)&&((ub&0x7FFFFFu)!=0u);
    if (aNan||bNan) { output[idx]=as_type<float>(0x7FC00000u); return; }
    if (av==bv) { output[idx]=bv; return; }
    if (av==0.0f) { output[idx]=as_type<float>(bv>0.0f?0x00000001u:0x80000001u); return; }
    uint r=ua;
    if (bv>av) r=(av>0.0f)?(r+1u):(r-1u); else r=(av>0.0f)?(r-1u):(r+1u);
    output[idx]=as_type<float>(r);
}

kernel void parity210_index_write(
    device float* output [[buffer(0)]],
    device const int* indices [[buffer(1)]],
    device const float* source [[buffer(2)]],
    constant float& fillValue [[buffer(3)]],
    constant int& mode [[buffer(4)]],
    constant int& outerSize [[buffer(5)]],
    constant int& idxAxis [[buffer(6)]],
    constant int& innerSize [[buffer(7)]],
    constant int& dstAxis [[buffer(8)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; int total=outerSize*dstAxis*innerSize; if (idx>=total) return;
    int inner=idx%innerSize; int dstJ=(idx/innerSize)%dstAxis; int outer=(idx/innerSize)/dstAxis; int last=-1;
    for (int j=0;j<idxAxis;j++) if (indices[j]==dstJ) last=j;
    if (last<0) return;
    output[idx]=(mode==0)?source[(outer*idxAxis+last)*innerSize+inner]:fillValue;
}

kernel void parity210_cdist(
    device const float* x1 [[buffer(0)]],
    device const float* x2 [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& m [[buffer(3)]],
    constant int& n [[buffer(4)]],
    constant int& d [[buffer(5)]],
    constant float& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx>=m*n) return; int j=idx%n; int i=idx/n; float sum=0.0f;
    for (int k=0;k<d;k++){ float diff=fabs(x1[i*d+k]-x2[j*d+k]); if (p==1.0f) sum+=diff; else if (p==2.0f) sum+=diff*diff; else if (p==0.0f) sum+=(diff!=0.0f)?1.0f:0.0f; else if (p<0.0f) sum=(diff>sum||(as_type<uint>(diff)&0x7FFFFFFFu)>0x7F800000u)?diff:sum; else sum+=pow(diff,p); }
    output[idx]=(p==1.0f||p==0.0f||p<0.0f)?sum:(p==2.0f)?sqrt(sum):pow(sum,1.0f/p);
}

kernel void parity210_pdist(
    device const float* input [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& n [[buffer(2)]],
    constant int& d [[buffer(3)]],
    constant float& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    int flat = (int)gid; if (flat>=n*n) return; int j=flat%n; int i=flat/n; if (i>=j) return; float sum=0.0f;
    for (int k=0;k<d;k++){ float diff=fabs(input[i*d+k]-input[j*d+k]); if (p==1.0f) sum+=diff; else if (p==2.0f) sum+=diff*diff; else if (p==0.0f) sum+=(diff!=0.0f)?1.0f:0.0f; else if (p<0.0f) sum=(diff>sum||(as_type<uint>(diff)&0x7FFFFFFFu)>0x7F800000u)?diff:sum; else sum+=pow(diff,p); }
    float dist=(p==1.0f||p==0.0f||p<0.0f)?sum:(p==2.0f)?sqrt(sum):pow(sum,1.0f/p); int outIdx=i*n-(i*(i+1))/2+(j-i-1); output[outIdx]=dist;
}

kernel void parity210_histc(
    device const float* input [[buffer(0)]],
    device atomic_float* hist [[buffer(1)]],
    constant int& n [[buffer(2)]],
    constant int& bins [[buffer(3)]],
    constant float& mn [[buffer(4)]],
    constant float& mx [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx>=n) return; float x=input[idx]; if (!(x>=mn&&x<=mx)) return;
    float bw=(mx-mn)/(float)bins; int b=(int)((x-mn)/bw); if (b>=bins) b=bins-1; if (b<0) b=0; atomic_fetch_add_explicit(&hist[b], 1.0f, memory_order_relaxed);
}

// torch.sort's order as one strict total order, as CUDA's parity210_sorts_before (#1131): padding (index < 0) after
// every real element; NaN after every number ascending and before every number descending; equal values by original
// index (stable). NaN is tested on its bits, since Metal compiles with fast math.
inline int parity210_sorts_before(float va, float ia, float vb, float ib, int descending) {
    int pa = ia < 0.0f, pb = ib < 0.0f;
    if (pa != pb) return pb;
    if (pa) return 0;
    int na = (as_type<uint>(va) & 0x7FFFFFFFu) > 0x7F800000u, nb = (as_type<uint>(vb) & 0x7FFFFFFFu) > 0x7F800000u;
    if (na != nb) return descending ? na : nb;
    if (!na && va != vb) return descending ? (va > vb) : (va < vb);
    return ia < ib;
}
kernel void parity210_bitonic_step(
    device float* values [[buffer(0)]],
    device float* indices [[buffer(1)]],
    constant int& rowLen [[buffer(2)]],
    constant int& k [[buffer(3)]],
    constant int& j [[buffer(4)]],
    constant int& numRows [[buffer(5)]],
    constant int& descending [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    int gi = (int)gid; if (gi>=numRows*rowLen) return; int i=gi%rowLen; int ixj=i^j; if (ixj<=i) return;
    int base=(gi/rowLen)*rowLen; float a=values[base+i], b=values[base+ixj]; float ia=indices[base+i], ib=indices[base+ixj];
    int up=((i&k)==0);
    int doSwap = up ? parity210_sorts_before(b, ib, a, ia, descending) : parity210_sorts_before(a, ia, b, ib, descending);
    if (doSwap) { values[base+i]=b; values[base+ixj]=a; indices[base+i]=ib; indices[base+ixj]=ia; }
}

kernel void parity210_copy_rows(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int& srcRowLen [[buffer(2)]],
    constant int& dstRowLen [[buffer(3)]],
    constant int& numRows [[buffer(4)]],
    constant int& copyLen [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
    int gi = (int)gid; if (gi>=numRows*copyLen) return; int i=gi%copyLen; int r=gi/copyLen; dst[r*dstRowLen+i]=src[r*srcRowLen+i];
}

// bf16 -> fp32 (exact): element i is the low (even i) or high (odd i) 16 bits of 32-bit word i / 2.
kernel void parity210_bf16_to_float(
    device const uint* words [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    int gi = (int)gid; if (gi>=n) return; uint w = words[gi>>1];
    output[gi]=as_type<float>(((gi&1) ? (w>>16) : (w&0xFFFFu))<<16);
}

kernel void parity210_int32_to_float(
    device const int* raw [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& n [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
    int gi = (int)gid; if (gi>=n) return; output[gi]=(float)raw[gi];
}

kernel void parity210_scatter_positions(
    device float* output [[buffer(0)]],
    constant int& srcDim [[buffer(1)]],
    constant int& inner [[buffer(2)]],
    constant int& n [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    int gi = (int)gid; if (gi>=n) return; output[gi]=(float)((gi/inner)%srcDim);
}

kernel void parity210_iota_pad(
    device float* idx [[buffer(0)]],
    constant int& L [[buffer(1)]],
    constant int& P [[buffer(2)]],
    constant int& numRows [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    int gi = (int)gid; if (gi>=numRows*P) return; int i=gi%P; idx[gi]=(i<L)?(float)i:-1.0f;
}

kernel void parity210_hsoftmax_paths(
    device const float* acts [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& rows [[buffer(2)]],
    constant int& treeDepth [[buffer(3)]],
    constant int& numClasses [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx>=rows*numClasses) return; int c=idx%numClasses; int r=idx/numClasses; int gbase=r*treeDepth; float prob=1.0f; int node=1;
    for (int level=0; level<treeDepth; level++) { int sh=treeDepth-level-1; int goRight=sh<32 && (c&(1<<sh))!=0; /* a shift >= 32 is undefined, bits past 31 are 0 */ float g=1.0f/(1.0f+exp(-acts[gbase+level])); prob*=goRight?g:(1.0f-g); node=node*2+(goRight?1:0); if (node>=numClasses) break; }
    out[idx]=prob;
}

kernel void parity210_isin(
    device const float* elements [[buffer(0)]],
    device const float* sortedTest [[buffer(1)]],
    device float* mask [[buffer(2)]],
    constant int& numElements [[buffer(3)]],
    constant int& testLen [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx>=numElements) return; float v=elements[idx]; int lo=0, hi=testLen;
    while (lo<hi) { int mid=(lo+hi)>>1; if (sortedTest[mid]<v) lo=mid+1; else hi=mid; } mask[idx]=(lo<testLen&&sortedTest[lo]==v)?1.0f:0.0f;
}

kernel void parity210_copy_block_2d(
    device const float* block [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& blockRows [[buffer(2)]],
    constant int& blockCols [[buffer(3)]],
    constant int& totalCols [[buffer(4)]],
    constant int& rowOff [[buffer(5)]],
    constant int& colOff [[buffer(6)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx>=blockRows*blockCols) return; int j=idx%blockCols; int i=idx/blockCols; output[(rowOff+i)*totalCols+(colOff+j)]=block[i*blockCols+j];
}

kernel void parity210_scatter_reduce(
    device atomic_uint* output [[buffer(0)]],
    device const float* source [[buffer(1)]],
    device const int* index [[buffer(2)]],
    constant int& outerSize [[buffer(3)]],
    constant int& srcDim [[buffer(4)]],
    constant int& dstDim [[buffer(5)]],
    constant int& innerSize [[buffer(6)]],
    constant int& mode [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    int idx=(int)gid; int total=outerSize*srcDim*innerSize; if (idx>=total) return;
    int inner=idx%innerSize; int tmp=idx/innerSize; int outer=tmp/srcDim; int t=index[idx];
    if (t<0||t>=dstDim) return; p210_atomicReduceF(&output[(outer*dstDim+t)*innerSize+inner], source[idx], mode);
}

kernel void parity210_unfold(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int& outerSize [[buffer(2)]],
    constant int& dimSize [[buffer(3)]],
    constant int& innerSize [[buffer(4)]],
    constant int& nWindows [[buffer(5)]],
    constant int& size [[buffer(6)]],
    constant int& step [[buffer(7)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; int total=outerSize*nWindows*innerSize*size; if (idx>=total) return; int s=idx%size; int tmp=idx/size; int inner=tmp%innerSize; tmp/=innerSize; int w=tmp%nWindows; int outer=tmp/nWindows;
    dst[idx]=src[(outer*dimSize+(w*step+s))*innerSize+inner];
}

kernel void parity210_classify_float(
    device const float* a [[buffer(0)]],
    device float* output [[buffer(1)]],
    constant int& mode [[buffer(2)]],
    constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    int idx = (int)gid; if (idx>=size) return; uint bits=as_type<uint>(a[idx]); uint expo=(bits>>23)&0xFFu; uint mant=bits&0x7FFFFFu;
    int isNan=(expo==0xFFu)&&(mant!=0u); int isInf=(expo==0xFFu)&&(mant==0u); float r;
    if (mode==0) r=isNan?1.0f:0.0f; else if (mode==1) r=isInf?1.0f:0.0f; else r=(!isNan&&!isInf)?1.0f:0.0f; output[idx]=r;
}

kernel void parity210_zeta(
    device const float* x [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    int i = (int)gid; if (i>=size) return; out[i]=p210_zeta_scalar(x[i], q[i]);
}

kernel void parity210_polygamma(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant int& n [[buffer(2)]],
    constant int& size [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    int i = (int)gid; if (i>=size) return; out[i]=p210_polygamma_scalar(n, x[i]);
}

// RWKV-7 ""Goose"" generalized delta rule (arXiv:2503.14456 Eq. 17); see the CUDA twin for the derivation.
kernel void parity210_rwkv7_forward(
    device const float* R [[buffer(0)]],
    device const float* KAP [[buffer(1)]],
    device const float* KT [[buffer(2)]],
    device const float* V [[buffer(3)]],
    device const float* D [[buffer(4)]],
    device const float* AR [[buffer(5)]],
    device float* outp [[buffer(6)]],
    device float* Sbuf [[buffer(7)]],
    constant int& batch [[buffer(8)]],
    constant int& seqLen [[buffer(9)]],
    constant int& modelDim [[buffer(10)]],
    constant int& numHeads [[buffer(11)]],
    constant int& headDim [[buffer(12)]],
    uint gid [[thread_position_in_grid]]) {
    int bh = (int)gid; if (bh>=batch*numHeads) return; int b=bh/numHeads; int h=bh%numHeads; int hOff=h*headDim; int hh=headDim*headDim;
    device float* S=Sbuf+bh*(hh+3*headDim); device float* kh=S+hh; device float* wv=S+hh+headDim; device float* av=S+hh+2*headDim;
    for (int i=0;i<hh;i++) S[i]=0.0f;
    for (int t=0;t<seqLen;t++) {
        int baseOff=(b*seqLen+t)*modelDim+hOff;
        float ss=1e-12f; for (int ki=0;ki<headDim;ki++) { float kp=KAP[baseOff+ki]; ss+=kp*kp; }
        float invN=1.0f/sqrt(ss);
        for (int ki=0;ki<headDim;ki++) { kh[ki]=KAP[baseOff+ki]*invN; wv[ki]=exp(-0.60653065971263342f/(1.0f+exp(-D[baseOff+ki]))); av[ki]=AR[baseOff+ki]; }
        for (int vi=0;vi<headDim;vi++) {
            int srow=vi*headDim; float p=0.0f;
            for (int ki=0;ki<headDim;ki++) p+=S[srow+ki]*kh[ki];
            float vv=V[baseOff+vi]; float o=0.0f;
            for (int ki=0;ki<headDim;ki++) { float sv=S[srow+ki]*wv[ki]-p*av[ki]*kh[ki]+vv*KT[baseOff+ki]; S[srow+ki]=sv; o+=sv*R[baseOff+ki]; }
            outp[baseOff+vi]=o;
        }
    }
}
" + KernelSourceResources.Read("Spectral.stft_backward.metal");
    }
}
