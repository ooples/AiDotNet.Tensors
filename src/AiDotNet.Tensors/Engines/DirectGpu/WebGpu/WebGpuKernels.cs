// Copyright (c) CrowdTrainer LLC. All rights reserved.
// WebGPU compute kernels in WGSL (WebGPU Shading Language).
// Only available in .NET 7+ with Blazor WebAssembly.

#if NET7_0_OR_GREATER
namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

/// <summary>
/// Contains WGSL compute shader source code for tensor operations.
/// </summary>
/// <remarks>
/// <para><b>WGSL Compute Shader Model:</b></para>
/// <para>
/// WGSL compute shaders use a workgroup-based execution model:
/// </para>
/// <list type="bullet">
/// <item><b>@workgroup_size(x, y, z)</b>: Threads per workgroup</item>
/// <item><b>global_invocation_id</b>: Thread's global position</item>
/// <item><b>local_invocation_id</b>: Thread's position within workgroup</item>
/// <item><b>workgroup_id</b>: Workgroup's position in dispatch grid</item>
/// </list>
/// <para><b>Storage Buffers:</b></para>
/// <para>
/// WGSL uses storage buffers for read/write GPU memory:
/// @group(0) @binding(n) var&lt;storage, read&gt; for input
/// @group(0) @binding(n) var&lt;storage, read_write&gt; for output
/// </para>
/// </remarks>
public static class WebGpuKernels
{
    /// <summary>
    /// Common WGSL constants and utility functions.
    /// </summary>
    public const string CommonSource = @"
// WGSL Common Utilities
const PI: f32 = 3.14159265358979323846;
const E: f32 = 2.71828182845904523536;
const EPSILON: f32 = 1e-7;
const NEG_INF: f32 = -3.402823e+38;
const POS_INF: f32 = 3.402823e+38;

// Fast approximation of tanh
fn fast_tanh(x: f32) -> f32 {
    let x2 = x * x;
    let a = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let b = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    return a / b;
}

// Fast approximation of sigmoid
fn fast_sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

// GELU activation
fn gelu(x: f32) -> f32 {
    return 0.5 * x * (1.0 + tanh(sqrt(2.0 / PI) * (x + 0.044715 * x * x * x)));
}

// SiLU/Swish activation
fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}
";

    /// <summary>
    /// Element-wise operation kernels.
    /// </summary>
    public const string ElementWiseSource = ExactFloatKernels.Wgsl + @"
// Element-wise Addition
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct Params {
    size: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        C[idx] = A[idx] + B[idx];
    }
}

@compute @workgroup_size(256)
fn sub(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        C[idx] = A[idx] - B[idx];
    }
}

@compute @workgroup_size(256)
fn mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        C[idx] = A[idx] * B[idx];
    }
}

@compute @workgroup_size(256)
fn div(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        C[idx] = A[idx] / B[idx];
    }
}

@compute @workgroup_size(256)
fn maximum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // a > b ? a : b (x86 MAXPS, the CPU engine), decided and selected on the bits (ExactFloatKernels).
        C[idx] = bitcast<f32>(xf_max(bitcast<u32>(A[idx]), bitcast<u32>(B[idx])));
    }
}

@compute @workgroup_size(256)
fn minimum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // a < b ? a : b (x86 MINPS, the CPU engine), decided and selected on the bits.
        C[idx] = bitcast<f32>(xf_min(bitcast<u32>(A[idx]), bitcast<u32>(B[idx])));
    }
}

// Multiply every element of A by a DEVICE-resident scalar (B[0]) into C. WebGPU/WGSL counterpart of the
// CUDA scale_by_device_scalar. Written out-of-place (C != A) so the in-place caller copies C back to A —
// WebGPU forbids binding one buffer as both read and read_write storage.
@compute @workgroup_size(256)
fn scale_by_device_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        C[idx] = A[idx] * B[0];
    }
}
";

    /// <summary>
    /// Scalar operation kernels.
    /// </summary>
    public const string ScalarOpsSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;

struct ScalarParams {
    size: u32,
    scalar: f32,
}
@group(0) @binding(2) var<uniform> params: ScalarParams;

@compute @workgroup_size(256)
fn add_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = A[idx] + params.scalar;
    }
}

@compute @workgroup_size(256)
fn sub_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = A[idx] - params.scalar;
    }
}

@compute @workgroup_size(256)
fn mul_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = A[idx] * params.scalar;
    }
}

@compute @workgroup_size(256)
fn pow_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = A[idx];
        let exponent = params.scalar;
        // WGSL pow is undefined for a negative base. Integral exponents are
        // valid, so evaluate |x|^exponent and restore odd parity.
        if (x < 0.0) {
            if (exponent == trunc(exponent)) {
                let magnitude = pow(-x, exponent);
                let abs_exponent = abs(exponent);
                let is_odd = (abs_exponent - 2.0 * floor(abs_exponent * 0.5)) == 1.0;
                B[idx] = select(magnitude, -magnitude, is_odd);
            } else {
                B[idx] = wgsl_f32_bits(0x7fc00000u);
            }
        } else {
            B[idx] = pow(x, exponent);
        }
    }
}

@compute @workgroup_size(256)
fn clamp_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = clamp(A[idx], -params.scalar, params.scalar);
    }
}
";

    /// <summary>
    /// Fused interleaved Rotary Position Embedding (RoPE) — GPT-NeoX / LLaMA / GGML variant.
    /// Rotates each adjacent dim pair (2i, 2i+1) of every [rows, headDim] row. One invocation per (row, pair).
    /// </summary>
    public const string RopeSource = @"
@group(0) @binding(0) var<storage, read> inputBuf: array<f32>;
@group(0) @binding(1) var<storage, read> cosCache: array<f32>;
@group(0) @binding(2) var<storage, read> sinCache: array<f32>;
@group(0) @binding(3) var<storage, read_write> outputBuf: array<f32>;

struct RopeParams {
    rows: u32,
    headDim: u32,
    seqLen: u32,
    startPosition: u32,
}
@group(0) @binding(4) var<uniform> params: RopeParams;

@compute @workgroup_size(256)
fn rope_interleaved(@builtin(global_invocation_id) gid: vec3<u32>) {
    let halfDim = params.headDim / 2u;
    let g = gid.x;
    if (g >= params.rows * halfDim) {
        return;
    }
    let i = g % halfDim;
    let row = g / halfDim;
    let s = row % params.seqLen;
    let pos = params.startPosition + s;
    let baseIdx = row * params.headDim;
    let cacheIdx = pos * halfDim + i;
    let c = cosCache[cacheIdx];
    let sn = sinCache[cacheIdx];
    let xEven = inputBuf[baseIdx + 2u * i];
    let xOdd = inputBuf[baseIdx + 2u * i + 1u];
    outputBuf[baseIdx + 2u * i] = xEven * c - xOdd * sn;
    outputBuf[baseIdx + 2u * i + 1u] = xEven * sn + xOdd * c;
}
";

    /// <summary>
    /// Strided memory access operations for wavelet transforms and interleaved data.
    /// </summary>
    public const string StridedOpsSource = @"
@group(0) @binding(0) var<storage, read> SrcBuf: array<f32>;
@group(0) @binding(1) var<storage, read_write> DstBuf: array<f32>;

struct StridedParams {
    offset: u32,
    stride: u32,
    count: u32,
    _pad: u32,
}
@group(0) @binding(2) var<uniform> sparams: StridedParams;

@compute @workgroup_size(256)
fn strided_gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < sparams.count) {
        let src_idx = sparams.offset + idx * sparams.stride;
        if (src_idx < arrayLength(&SrcBuf)) {
            DstBuf[idx] = SrcBuf[src_idx];
        }
    }
}

@compute @workgroup_size(256)
fn strided_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < sparams.count) {
        let dst_idx = sparams.offset + idx * sparams.stride;
        if (dst_idx < arrayLength(&DstBuf)) {
            DstBuf[dst_idx] = SrcBuf[idx];
        }
    }
}
";

    /// <summary>
    /// Unary math operations.
    /// </summary>
    public const string UnaryMathSource = ExactFloatKernels.Wgsl + @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;

struct Params {
    size: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn sqrt_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = sqrt(A[idx]);
    }
}

@compute @workgroup_size(256)
fn exp_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = exp(A[idx]);
    }
}

@compute @workgroup_size(256)
fn log_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = log(A[idx]);
    }
}

@compute @workgroup_size(256)
fn abs_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = bitcast<f32>(bitcast<u32>(A[idx]) & 0x7FFFFFFFu);   // the sign bit cleared: never flushed
    }
}

@compute @workgroup_size(256)
fn neg_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = bitcast<f32>(bitcast<u32>(A[idx]) ^ 0x80000000u);   // IEEE negate: the sign bit flipped
    }
}

@compute @workgroup_size(256)
fn sign_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = bitcast<f32>(xf_sign(bitcast<u32>(A[idx])));   // 1, -1, or +0 for both zeros and NaN (the CPU engine)
    }
}

@compute @workgroup_size(256)
fn floor_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = floor(A[idx]);
    }
}

@compute @workgroup_size(256)
fn ceil_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = ceil(A[idx]);
    }
}

@compute @workgroup_size(256)
fn round_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = round(A[idx]);
    }
}

@compute @workgroup_size(256)
fn reciprocal_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = 1.0 / A[idx];
    }
}

@compute @workgroup_size(256)
fn square_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let v = A[idx];
        B[idx] = v * v;
    }
}

@compute @workgroup_size(256)
fn frac_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = A[idx] - floor(A[idx]);
    }
}
";

    public const string StridedDotSource = @"
@group(0) @binding(0) var<storage, read> dot_a: array<f32>;
@group(0) @binding(1) var<storage, read> dot_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> dot_output: array<f32>;
struct StridedDotParams { a_size: i32, b_size: i32, b_offset: i32, b_stride: i32 }
@group(0) @binding(3) var<uniform> dot_params: StridedDotParams;

@compute @workgroup_size(1)
fn strided_dot_product(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x != 0u) { return; }
    var sum: f32 = 0.0;
    for (var i: i32 = 0; i < dot_params.a_size; i = i + 1) {
        let b_idx = dot_params.b_offset + i * dot_params.b_stride;
        if (b_idx >= 0 && b_idx < dot_params.b_size && u32(b_idx) < arrayLength(&dot_b)) {
            sum = sum + dot_a[u32(i)] * dot_b[u32(b_idx)];
        }
    }
    dot_output[0] = sum;
}
";

    /// <summary>
    /// Trigonometric operations.
    /// </summary>
    public const string TrigSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;

struct Params {
    size: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

// sin, cos and tan to about 1 ulp for every float: the same algorithm as the Vulkan kernels
// (VulkanGlslKernels.AccurateTrigFunctions). WGSL's sin / cos / tan promise only an absolute 2^-11 inside [-pi, pi]
// (on Dawn sin(6302170) came back 0.383 for -0.048). |x| = n*pi/2 + r, |r| <= pi/4, is reduced exactly in integers
// (Payne-Hanek over the 96 bits of 2/pi that matter for x's exponent), r is rounded to float in integers, and the
// cephes minimax polynomials evaluate on [-pi/4, pi/4] with add and multiply, which WGSL rounds correctly.
var<private> ACC_TWO_OVER_PI: array<u32, 8> = array<u32, 8>(0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u,
    0xDB629599u, 0x3C439041u, 0xFE5163ABu, 0xDEBBC561u);

// a * b as (high word, low word).
fn acc_mul_wide(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu; let a1 = a >> 16u; let b0 = b & 0xFFFFu; let b1 = b >> 16u;
    let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    return vec2<u32>(p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u), (mid << 16u) | (p00 & 0xFFFFu));
}

// Word k (from the least significant) of the 128-bit product p = (p.x:p.y:p.z:p.w), zero above it.
fn acc_word(p: vec4<u32>, k: i32) -> u32 {
    if (k == 0) { return p.w; }
    if (k == 1) { return p.z; }
    if (k == 2) { return p.y; }
    if (k == 3) { return p.x; }
    return 0u;
}

// Bits [top - 32, top) of p; bits below 0 read as zero.
fn acc_bits32(p: vec4<u32>, top: i32) -> u32 {
    let lo = top - 32;
    if (lo < 0) { return acc_word(p, 0) << u32(-lo); }
    let k = lo >> 5u;
    let off = u32(lo & 31);
    if (off == 0u) { return acc_word(p, k); }
    return (acc_word(p, k) >> off) | (acc_word(p, k + 1) << (32u - off));
}

struct AccReduced { r: f32, n: u32 }

// ax = n*pi/2 + r for a finite ax > pi/4: r (|r| <= pi/4) and the quadrant n mod 4.
fn acc_reduce(ax: f32) -> AccReduced {
    let bits = bitcast<u32>(ax);
    let e = i32(bits >> 23u) - 150;                          // ax = m * 2^e, 2^23 <= m < 2^24
    let m = (bits & 0x7FFFFFu) | 0x800000u;
    // Bits of 2/pi with weight 2^-i for i < e - 1 turn m*2^e into multiples of 4: the window starts past them.
    let i0 = max(1, e - 1);
    let q = (i0 - 1) >> 5u;
    let o = u32((i0 - 1) & 31);
    var w0 = ACC_TWO_OVER_PI[q];
    var w1 = ACC_TWO_OVER_PI[q + 1];
    var w2 = ACC_TWO_OVER_PI[q + 2];
    if (o != 0u) {
        let w3 = ACC_TWO_OVER_PI[q + 3];
        w0 = (w0 << o) | (w1 >> (32u - o));
        w1 = (w1 << o) | (w2 >> (32u - o));
        w2 = (w2 << o) | (w3 >> (32u - o));
    }
    // p = m * (w0:w1:w2), and ax * 2/pi = p * 2^-s (mod 4).
    let t0 = acc_mul_wide(m, w0);
    let t1 = acc_mul_wide(m, w1);
    let t2 = acc_mul_wide(m, w2);
    let r2 = t2.x + t1.y;
    let c1 = select(0u, 1u, r2 < t2.x);
    let r1a = t1.x + t0.y;
    let c2 = select(0u, 1u, r1a < t1.x);
    let r1 = r1a + c1;
    let c3 = select(0u, 1u, r1 < r1a);
    let p = vec4<u32>(t0.x + c2 + c3, r1, r2, t2.y);
    let s = i0 + 95 - e;
    var n = acc_bits32(p, s + 32) & 3u;
    var g0 = acc_bits32(p, s);
    var g1 = acc_bits32(p, s - 32);
    var g2 = acc_bits32(p, s - 64);
    let negative = (g0 & 0x80000000u) != 0u;
    if (negative) {                                          // fraction >= 1/2: the next quadrant, with r < 0
        n = (n + 1u) & 3u;
        g2 = ~g2 + 1u;
        let b2 = select(0u, 1u, g2 == 0u);
        g1 = ~g1 + b2;
        let b1 = select(0u, 1u, b2 == 1u && g1 == 0u);
        g0 = ~g0 + b1;
    }
    var lz: i32;
    var mant: u32;
    if (g0 != 0u) {
        let z = 31u - firstLeadingBit(g0);
        if (z == 0u) { mant = g0; } else { mant = (g0 << z) | (g1 >> (32u - z)); }
        lz = i32(z);
    } else if (g1 != 0u) {
        let z = 31u - firstLeadingBit(g1);
        if (z == 0u) { mant = g1; } else { mant = (g1 << z) | (g2 >> (32u - z)); }
        lz = 32 + i32(z);
    } else if (g2 != 0u) {
        let z = 31u - firstLeadingBit(g2);
        mant = g2 << z;
        lz = 64 + i32(z);
    } else {
        return AccReduced(0.0, n);
    }
    // r = fraction * pi/2 = (ph:pl) * 2^-(63 + lz), from mant * 2^-(32 + lz) times pi/2 = 0xC90FDAA2 * 2^-31,
    // rounded to 24 bits in integers (round half to even, the low word as sticky).
    let pr = acc_mul_wide(mant, 0xC90FDAA2u);
    var ph = pr.x;
    var pl = pr.y;
    var k = 0;
    if (ph < 0x80000000u) { ph = (ph << 1u) | (pl >> 31u); pl = pl << 1u; k = 1; }
    var q24 = ph >> 8u;
    let rem = ph & 0xFFu;
    if (rem > 0x80u || (rem == 0x80u && (pl != 0u || (q24 & 1u) != 0u))) { q24 = q24 + 1u; }
    var r = ldexp(f32(q24), -(23 + lz + k));
    if (negative) { r = -r; }
    return AccReduced(r, n);
}

fn acc_sin_poly(r: f32) -> f32 { let z = r * r; return r + r * z * (-1.6666654611e-1 + z * (8.3321608736e-3 + z * -1.9515295891e-4)); }
fn acc_cos_poly(r: f32) -> f32 { let z = r * r; return 1.0 - 0.5 * z + z * z * (4.166664568298827e-2 + z * (-1.388731625493765e-3 + z * 2.443315711809948e-5)); }
fn acc_tan_poly(r: f32) -> f32 { let z = r * r; return r + r * z * (3.33331568548e-1 + z * (1.33387994085e-1 + z * (5.34112807005e-2 + z * (2.44301354525e-2 + z * (3.11992232697e-3 + z * 9.38540185543e-3))))); }

fn acc_sin(x: f32) -> f32 {
    let ux = bitcast<u32>(x) & 0x7FFFFFFFu;
    if (ux >= 0x7F800000u) { return bitcast<f32>(ux | 0x7FC00000u); }   // NaN for NaN and +-infinity
    if (ux < 0x39800000u) { return x; }                       // |x| < 2^-12: sin x rounds to x (keeps -0)
    if (ux <= 0x3F490FDBu) { return acc_sin_poly(x); }        // |x| <= pi/4
    let red = acc_reduce(bitcast<f32>(ux));
    var v = select(acc_cos_poly(red.r), acc_sin_poly(red.r), (red.n & 1u) == 0u);
    if ((red.n & 2u) != 0u) { v = -v; }
    return select(v, -v, x < 0.0);
}

fn acc_cos(x: f32) -> f32 {
    let ux = bitcast<u32>(x) & 0x7FFFFFFFu;
    if (ux >= 0x7F800000u) { return bitcast<f32>(ux | 0x7FC00000u); }
    if (ux <= 0x3F490FDBu) { return acc_cos_poly(x); }
    let red = acc_reduce(bitcast<f32>(ux));
    let v = select(acc_sin_poly(red.r), acc_cos_poly(red.r), (red.n & 1u) == 0u);
    return select(v, -v, ((red.n + 1u) & 2u) != 0u);
}

fn acc_tan(x: f32) -> f32 {
    let ux = bitcast<u32>(x) & 0x7FFFFFFFu;
    if (ux >= 0x7F800000u) { return bitcast<f32>(ux | 0x7FC00000u); }
    if (ux < 0x39800000u) { return x; }                       // |x| < 2^-12: tan x rounds to x
    if (ux <= 0x3F490FDBu) { return acc_tan_poly(x); }
    let red = acc_reduce(bitcast<f32>(ux));
    let t = acc_tan_poly(red.r);
    var v = t;
    if ((red.n & 1u) != 0u) { v = -1.0 / t; }                 // tan(r + pi/2) = -1 / tan(r)
    return select(v, -v, x < 0.0);
}

@compute @workgroup_size(256)
fn sin_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = acc_sin(A[idx]);
    }
}

@compute @workgroup_size(256)
fn cos_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = acc_cos(A[idx]);
    }
}

@compute @workgroup_size(256)
fn tan_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = acc_tan(A[idx]);
    }
}

@compute @workgroup_size(256)
fn asin_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = asin(A[idx]);
    }
}

@compute @workgroup_size(256)
fn acos_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = acos(A[idx]);
    }
}

@compute @workgroup_size(256)
fn atan_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = atan(A[idx]);
    }
}

@compute @workgroup_size(256)
fn sinh_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = sinh(A[idx]);
    }
}

@compute @workgroup_size(256)
fn cosh_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = cosh(A[idx]);
    }
}

@compute @workgroup_size(256)
fn tanh_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = tanh(A[idx]);
    }
}
";

    /// <summary>
    /// Activation function kernels.
    /// </summary>
    public const string ActivationSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;

struct Params {
    size: u32,
    alpha: f32,
    beta: f32,
}
@group(0) @binding(2) var<uniform> params: Params;

const PI: f32 = 3.14159265358979323846;

@compute @workgroup_size(256)
fn relu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // NaN passes, tested on its bits (WGSL lets an implementation assume v == v; max with NaN is its choice).
        let v = A[idx];
        B[idx] = select(max(0.0, v), v, (bitcast<u32>(v) & 0x7fffffffu) > 0x7f800000u);
    }
}

@compute @workgroup_size(256)
fn leaky_relu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = A[idx];
        B[idx] = select(params.alpha * x, x, x > 0.0);
    }
}

@compute @workgroup_size(256)
fn elu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = A[idx];
        B[idx] = select(params.alpha * (exp(x) - 1.0), x, x > 0.0);
    }
}

@compute @workgroup_size(256)
fn selu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = A[idx];
        let alpha = 1.6732632423543772;
        let scale = 1.0507009873554805;
        B[idx] = scale * select(alpha * (exp(x) - 1.0), x, x > 0.0);
    }
}

@compute @workgroup_size(256)
fn sigmoid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = 1.0 / (1.0 + exp(-A[idx]));
    }
}

@compute @workgroup_size(256)
fn swish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = A[idx];
        B[idx] = x / (1.0 + exp(-x));
    }
}

@compute @workgroup_size(256)
fn gelu_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = A[idx];
        B[idx] = 0.5 * x * (1.0 + tanh(sqrt(2.0 / PI) * (x + 0.044715 * x * x * x)));
    }
}

@compute @workgroup_size(256)
fn softplus(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // max(x, 0) + log(1 + exp(-|x|)): exp never sees a positive argument, so large x does not overflow to +inf.
        let x = A[idx];
        B[idx] = max(x, 0.0) + log(1.0 + exp(-abs(x)));
    }
}

@compute @workgroup_size(256)
fn mish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = A[idx];
        B[idx] = x * tanh(log(1.0 + exp(x)));
    }
}

@compute @workgroup_size(256)
fn hardswish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = A[idx];
        B[idx] = x * clamp(x / 6.0 + 0.5, 0.0, 1.0);
    }
}

@compute @workgroup_size(256)
fn hardsigmoid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = clamp(A[idx] / 6.0 + 0.5, 0.0, 1.0);
    }
}

@compute @workgroup_size(256)
fn relu6(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = min(max(A[idx], 0.0), 6.0);
    }
}

@compute @workgroup_size(256)
fn threshold_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // params.alpha = threshold, params.beta = the value written where x <= threshold
        B[idx] = select(params.beta, A[idx], A[idx] > params.alpha);
    }
}

@compute @workgroup_size(256)
fn soft_shrink(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // x - clamp(x, -lambda, lambda), params.alpha = lambda, with the CPU kernel's selects
        let x = A[idx];
        let c = select(x, -params.alpha, -params.alpha > x);
        B[idx] = x - select(c, params.alpha, params.alpha < c);
    }
}
";

    /// <summary>
    /// Reduction operations with workgroup shared memory.
    /// </summary>
    public const string ReductionSource = ExactFloatKernels.Wgsl + @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    size: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> shared_data: array<f32, 256>;
// max_reduce / min_reduce reduce bit patterns (ExactFloatKernels), never float values.
var<workgroup> shared_bits: array<u32, 256>;

@compute @workgroup_size(256)
fn sum_reduce(@builtin(global_invocation_id) gid: vec3<u32>,
              @builtin(local_invocation_id) lid: vec3<u32>,
              @builtin(workgroup_id) wid: vec3<u32>) {
    let idx = gid.x;
    let local_idx = lid.x;

    // Load data to shared memory
    if (idx < params.size) {
        shared_data[local_idx] = input[idx];
    } else {
        shared_data[local_idx] = 0.0;
    }
    workgroupBarrier();

    // Parallel reduction
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            shared_data[local_idx] = shared_data[local_idx] + shared_data[local_idx + stride];
        }
        workgroupBarrier();
    }

    // Write result
    if (local_idx == 0u) {
        output[wid.x] = shared_data[0];
    }
}

@compute @workgroup_size(256)
fn max_reduce(@builtin(global_invocation_id) gid: vec3<u32>,
              @builtin(local_invocation_id) lid: vec3<u32>,
              @builtin(workgroup_id) wid: vec3<u32>) {
    let idx = gid.x;
    let local_idx = lid.x;
    let IDENTITY_BITS = 0xFF800000u;   // -inf: what an absent element contributes

    if (idx < params.size) {
        // Exact on the bit patterns (ExactFloatKernels): a NaN anywhere is the result, as for NumPy, PyTorch and the CPU kernels (it wins every
        // merge below), and no float compare can flush a subnormal. Ties keep the left operand.
        let v = bitcast<u32>(input[idx]);
        shared_bits[local_idx] = select(v, 0xFFC00000u, xf_isnan(v));
    } else {
        shared_bits[local_idx] = IDENTITY_BITS;
    }
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            shared_bits[local_idx] = select(shared_bits[local_idx], shared_bits[local_idx + stride], xf_isnan(shared_bits[local_idx + stride]) || xf_gt(shared_bits[local_idx + stride], shared_bits[local_idx]));
        }
        workgroupBarrier();
    }

    if (local_idx == 0u) {
        output[wid.x] = bitcast<f32>(shared_bits[0]);
    }
}

@compute @workgroup_size(256)
fn min_reduce(@builtin(global_invocation_id) gid: vec3<u32>,
              @builtin(local_invocation_id) lid: vec3<u32>,
              @builtin(workgroup_id) wid: vec3<u32>) {
    let idx = gid.x;
    let local_idx = lid.x;
    let IDENTITY_BITS = 0x7F800000u;   // +inf

    if (idx < params.size) {
        // Exact on the bit patterns (ExactFloatKernels): a NaN anywhere is the result, as for NumPy, PyTorch and the CPU kernels (it wins every
        // merge below), and no float compare can flush a subnormal. Ties keep the left operand.
        let v = bitcast<u32>(input[idx]);
        shared_bits[local_idx] = select(v, 0xFFC00000u, xf_isnan(v));
    } else {
        shared_bits[local_idx] = IDENTITY_BITS;
    }
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            shared_bits[local_idx] = select(shared_bits[local_idx], shared_bits[local_idx + stride], xf_isnan(shared_bits[local_idx + stride]) || xf_lt(shared_bits[local_idx + stride], shared_bits[local_idx]));
        }
        workgroupBarrier();
    }

    if (local_idx == 0u) {
        output[wid.x] = bitcast<f32>(shared_bits[0]);
    }
}
";

    /// <summary>
    /// Matrix multiplication with tiling.
    /// </summary>
    public const string MatMulSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct MatMulParams {
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    beta: f32,
}
@group(0) @binding(3) var<uniform> params: MatMulParams;

const TILE_SIZE: u32 = 16u;

var<workgroup> tileA: array<array<f32, 16>, 16>;
var<workgroup> tileB: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16)
fn gemm(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(workgroup_id) wid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    let local_row = lid.y;
    let local_col = lid.x;

    var acc: f32 = 0.0;

    let num_tiles = (params.K + TILE_SIZE - 1u) / TILE_SIZE;

    for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
        // Load tiles into shared memory
        let a_row = row;
        let a_col = t * TILE_SIZE + local_col;
        if (a_row < params.M && a_col < params.K) {
            tileA[local_row][local_col] = A[a_row * params.K + a_col];
        } else {
            tileA[local_row][local_col] = 0.0;
        }

        let b_row = t * TILE_SIZE + local_row;
        let b_col = col;
        if (b_row < params.K && b_col < params.N) {
            tileB[local_row][local_col] = B[b_row * params.N + b_col];
        } else {
            tileB[local_row][local_col] = 0.0;
        }

        workgroupBarrier();

        // Compute partial dot product
        for (var k: u32 = 0u; k < TILE_SIZE; k = k + 1u) {
            acc = acc + tileA[local_row][k] * tileB[k][local_col];
        }

        workgroupBarrier();
    }

    // Write result
    if (row < params.M && col < params.N) {
        let idx = row * params.N + col;
        // beta = 0 must not read C (BLAS semantics): 0 * NaN or 0 * Inf from an uninitialized or reused buffer is NaN.
        C[idx] = select(params.alpha * acc, params.alpha * acc + params.beta * C[idx], params.beta != 0.0);
    }
}

// Simple GEMM without tiling for small matrices
@compute @workgroup_size(256)
fn gemm_simple(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.M * params.N;

    if (idx >= total) {
        return;
    }

    let row = idx / params.N;
    let col = idx % params.N;

    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < params.K; k = k + 1u) {
        acc = acc + A[row * params.K + k] * B[k * params.N + col];
    }

    // beta = 0 must not read C (BLAS semantics): 0 * NaN or 0 * Inf from an uninitialized or reused buffer is NaN.

    C[idx] = select(params.alpha * acc, params.alpha * acc + params.beta * C[idx], params.beta != 0.0);
}

// C[M,N] = A[M,K] · Bᵀ where B is stored row-major as [N, K].
// The K-axis stays the contracted dim; we just change B's index pattern
// from B[k*N + col] (B is [K,N]) to B[col*K + k] (B is [N,K]).
@compute @workgroup_size(256)
fn gemm_transposed_simple(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.M * params.N;
    if (idx >= total) {
        return;
    }
    let row = idx / params.N;
    let col = idx % params.N;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < params.K; k = k + 1u) {
        acc = acc + A[row * params.K + k] * B[col * params.K + k];
    }
    // beta = 0 must not read C (BLAS semantics): 0 * NaN or 0 * Inf from an uninitialized or reused buffer is NaN.
    C[idx] = select(params.alpha * acc, params.alpha * acc + params.beta * C[idx], params.beta != 0.0);
}

// C[M,N] = Aᵀ · B, where A is stored row-major as [K, M] and B as [K, N],
// contraction over the LEADING dim K of both. The left-operand-transposed
// companion to gemm_transposed_simple, needed for the FP16 matmul backward's
// gradB = Aᵀ·gradC term (no materialized transpose: A's index pattern changes
// from A[row*K + k] to A[k*M + row]).
@compute @workgroup_size(256)
fn gemm_lhs_transposed_simple(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.M * params.N;
    if (idx >= total) {
        return;
    }
    let row = idx / params.N;
    let col = idx % params.N;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < params.K; k = k + 1u) {
        acc = acc + A[k * params.M + row] * B[k * params.N + col];
    }
    // beta = 0 must not read C (BLAS semantics): 0 * NaN or 0 * Inf from an uninitialized or reused buffer is NaN.
    C[idx] = select(params.alpha * acc, params.alpha * acc + params.beta * C[idx], params.beta != 0.0);
}
";

    /// <summary>
    /// Softmax kernel.
    /// </summary>
    public const string SoftmaxSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    batch_size: u32,
    class_count: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> shared_max: f32;
var<workgroup> shared_sum: f32;
var<workgroup> local_data: array<f32, 256>;

@compute @workgroup_size(256)
fn softmax(@builtin(global_invocation_id) gid: vec3<u32>,
           @builtin(local_invocation_id) lid: vec3<u32>,
           @builtin(workgroup_id) wid: vec3<u32>) {
    // One workgroup per row, folded over a 2-D grid: one dimension holds at most 65535 workgroups.
    let batch_idx = wid.x + wid.y * 65535u;
    if (batch_idx >= params.batch_size) { return; }
    let local_idx = lid.x;
    let base = batch_idx * params.class_count;

    // Load and find max
    var local_max: f32 = -3.402823e+38;
    for (var i: u32 = local_idx; i < params.class_count; i = i + 256u) {
        local_max = max(local_max, input[base + i]);
    }
    local_data[local_idx] = local_max;
    workgroupBarrier();

    // Reduce to find global max
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride && local_idx + stride < 256u) {
            local_data[local_idx] = max(local_data[local_idx], local_data[local_idx + stride]);
        }
        workgroupBarrier();
    }

    if (local_idx == 0u) {
        shared_max = local_data[0];
    }
    workgroupBarrier();

    // Compute exp and sum
    var local_sum: f32 = 0.0;
    for (var i: u32 = local_idx; i < params.class_count; i = i + 256u) {
        local_sum = local_sum + exp(input[base + i] - shared_max);
    }
    local_data[local_idx] = local_sum;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride && local_idx + stride < 256u) {
            local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride];
        }
        workgroupBarrier();
    }

    if (local_idx == 0u) {
        shared_sum = local_data[0];
    }
    workgroupBarrier();

    // Write normalized output
    for (var i: u32 = local_idx; i < params.class_count; i = i + 256u) {
        output[base + i] = exp(input[base + i] - shared_max) / shared_sum;
    }
}
";

    /// <summary>
    /// Layer normalization kernel.
    /// </summary>
    public const string LayerNormSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

struct Params {
    batch_size: u32,
    feature_size: u32,
    epsilon: f32,
}
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> shared_mean: f32;
var<workgroup> shared_var: f32;
var<workgroup> local_data: array<f32, 256>;

@compute @workgroup_size(256)
fn layer_norm(@builtin(global_invocation_id) gid: vec3<u32>,
              @builtin(local_invocation_id) lid: vec3<u32>,
              @builtin(workgroup_id) wid: vec3<u32>) {
    // One workgroup per row, folded over a 2-D grid: one dimension holds at most 65535 workgroups.
    let batch_idx = wid.x + wid.y * 65535u;
    if (batch_idx >= params.batch_size) { return; }
    let local_idx = lid.x;
    let base = batch_idx * params.feature_size;

    // Compute mean
    var local_sum: f32 = 0.0;
    for (var i: u32 = local_idx; i < params.feature_size; i = i + 256u) {
        local_sum = local_sum + input[base + i];
    }
    local_data[local_idx] = local_sum;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride];
        }
        workgroupBarrier();
    }

    if (local_idx == 0u) {
        shared_mean = local_data[0] / f32(params.feature_size);
    }
    workgroupBarrier();

    // Compute variance
    var local_var: f32 = 0.0;
    for (var i: u32 = local_idx; i < params.feature_size; i = i + 256u) {
        let diff = input[base + i] - shared_mean;
        local_var = local_var + diff * diff;
    }
    local_data[local_idx] = local_var;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride];
        }
        workgroupBarrier();
    }

    if (local_idx == 0u) {
        shared_var = local_data[0] / f32(params.feature_size);
    }
    workgroupBarrier();

    // Normalize
    let inv_std = 1.0 / sqrt(shared_var + params.epsilon);
    for (var i: u32 = local_idx; i < params.feature_size; i = i + 256u) {
        let normalized = (input[base + i] - shared_mean) * inv_std;
        output[base + i] = gamma[i] * normalized + beta[i];
    }
}
";

    /// <summary>
    /// FP16-native LayerNorm (one work-group per row). Identical math to <see cref="LayerNormSource"/> but
    /// ALSO writes the per-row FP32 mean + variance (for the backward), matching the CUDA
    /// fp16_layernorm_native contract. WebGPU models FP16 as truncated-f32, so this runs the real f32 kernel
    /// on the (already-truncated) inputs and the caller re-truncates the output to FP16 precision.
    /// </summary>
    public const string Fp16LayerNormSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read_write> mean_out: array<f32>;
@group(0) @binding(5) var<storage, read_write> var_out: array<f32>;

struct Params {
    batch_size: u32,
    feature_size: u32,
    epsilon: f32,
}
@group(0) @binding(6) var<uniform> params: Params;

var<workgroup> shared_mean: f32;
var<workgroup> shared_var: f32;
var<workgroup> local_data: array<f32, 256>;

@compute @workgroup_size(256)
fn fp16_layernorm(@builtin(local_invocation_id) lid: vec3<u32>,
                  @builtin(workgroup_id) wid: vec3<u32>) {
    let batch_idx = wid.x;
    let local_idx = lid.x;
    let base = batch_idx * params.feature_size;

    var local_sum: f32 = 0.0;
    for (var i: u32 = local_idx; i < params.feature_size; i = i + 256u) {
        local_sum = local_sum + input[base + i];
    }
    local_data[local_idx] = local_sum;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) { local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride]; }
        workgroupBarrier();
    }
    if (local_idx == 0u) { shared_mean = local_data[0] / f32(params.feature_size); }
    workgroupBarrier();

    var local_var: f32 = 0.0;
    for (var i: u32 = local_idx; i < params.feature_size; i = i + 256u) {
        let diff = input[base + i] - shared_mean;
        local_var = local_var + diff * diff;
    }
    local_data[local_idx] = local_var;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) { local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride]; }
        workgroupBarrier();
    }
    if (local_idx == 0u) {
        shared_var = local_data[0] / f32(params.feature_size);
        mean_out[batch_idx] = shared_mean;
        var_out[batch_idx] = shared_var;
    }
    workgroupBarrier();

    let inv_std = 1.0 / sqrt(shared_var + params.epsilon);
    for (var i: u32 = local_idx; i < params.feature_size; i = i + 256u) {
        let normalized = (input[base + i] - shared_mean) * inv_std;
        output[base + i] = gamma[i] * normalized + beta[i];
    }
}
";

    /// <summary>
    /// Batch normalization kernel.
    /// </summary>
    public const string BatchNormSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read> running_mean: array<f32>;
@group(0) @binding(4) var<storage, read> running_var: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

struct Params {
    batch_size: u32,
    feature_size: u32,
    epsilon: f32,
}
@group(0) @binding(6) var<uniform> params: Params;

@compute @workgroup_size(256)
fn batch_norm_inference(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.feature_size;

    if (idx >= total) {
        return;
    }

    let feature_idx = idx % params.feature_size;

    let mean = running_mean[feature_idx];
    let var_val = running_var[feature_idx];
    let inv_std = 1.0 / sqrt(var_val + params.epsilon);

    let normalized = (input[idx] - mean) * inv_std;
    output[idx] = gamma[feature_idx] * normalized + beta[feature_idx];
}
";

    /// <summary>
    /// Comparison operations.
    /// </summary>
    public const string ComparisonSource = ExactFloatKernels.Wgsl + @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct Params {
    size: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn greater_than(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        C[idx] = select(0.0, 1.0, xf_gt(bitcast<u32>(A[idx]), bitcast<u32>(B[idx])));   // exact: a float compare may flush
    }
}

@compute @workgroup_size(256)
fn less_than(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        C[idx] = select(0.0, 1.0, xf_lt(bitcast<u32>(A[idx]), bitcast<u32>(B[idx])));
    }
}

@compute @workgroup_size(256)
fn equal_to(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let ab = bitcast<u32>(A[idx]);
        let bb = bitcast<u32>(B[idx]);
        let aa = ab & 0x7fffffffu;
        let ba = bb & 0x7fffffffu;
        let equal = aa <= 0x7f800000u && ba <= 0x7f800000u
            && (ab == bb || ((aa | ba) == 0u));
        C[idx] = select(0.0, 1.0, equal);
    }
}

@compute @workgroup_size(256)
fn not_equal_to(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let ab = bitcast<u32>(A[idx]);
        let bb = bitcast<u32>(B[idx]);
        let aa = ab & 0x7fffffffu;
        let ba = bb & 0x7fffffffu;
        let equal = aa <= 0x7f800000u && ba <= 0x7f800000u
            && (ab == bb || ((aa | ba) == 0u));
        C[idx] = select(1.0, 0.0, equal);
    }
}

@compute @workgroup_size(256)
fn where_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // A is condition, B is true_val, C is false_val (overwritten with result)
        let condition = A[idx];
        let true_val = B[idx];
        let false_val = C[idx];
        // condition != 0 on the bits (NaN true, either zero false); the operand passes through bit for bit.
        C[idx] = bitcast<f32>(select(bitcast<u32>(false_val), bitcast<u32>(true_val), xf_truthy(bitcast<u32>(condition))));
    }
}
";

    /// <summary>
    /// Loss function kernels.
    /// </summary>
    public const string LossSource = @"
@group(0) @binding(0) var<storage, read> predictions: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct Params {
    size: u32,
    epsilon: f32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn mse_loss(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let diff = predictions[idx] - targets[idx];
        output[idx] = diff * diff;
    }
}

@compute @workgroup_size(256)
fn mae_loss(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        output[idx] = abs(predictions[idx] - targets[idx]);
    }
}

@compute @workgroup_size(256)
fn huber_loss(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let diff = abs(predictions[idx] - targets[idx]);
        let delta = 1.0;
        if (diff < delta) {
            output[idx] = 0.5 * diff * diff;
        } else {
            output[idx] = delta * (diff - 0.5 * delta);
        }
    }
}

@compute @workgroup_size(256)
fn binary_cross_entropy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let p = clamp(predictions[idx], params.epsilon, 1.0 - params.epsilon);
        let t = targets[idx];
        output[idx] = -(t * log(p) + (1.0 - t) * log(1.0 - p));
    }
}
";

    /// <summary>
    /// Optimizer kernels (SGD, Adam, etc.).
    /// </summary>
    public const string OptimizerSource = @"
@group(0) @binding(0) var<storage, read_write> params_arr: array<f32>;
@group(0) @binding(1) var<storage, read> gradients: array<f32>;
@group(0) @binding(2) var<storage, read_write> momentum: array<f32>;
@group(0) @binding(3) var<storage, read_write> velocity: array<f32>;

struct OptimizerParams {
    size: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    t: u32,
}
@group(0) @binding(4) var<uniform> opt_params: OptimizerParams;

@compute @workgroup_size(256)
fn sgd(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx] + opt_params.weight_decay * params_arr[idx];
        params_arr[idx] = params_arr[idx] - opt_params.lr * grad;
    }
}

@compute @workgroup_size(256)
fn sgd_momentum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx] + opt_params.weight_decay * params_arr[idx];
        momentum[idx] = opt_params.beta1 * momentum[idx] + grad;
        params_arr[idx] = params_arr[idx] - opt_params.lr * momentum[idx];
    }
}

@compute @workgroup_size(256)
fn proximal_l1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let tmp = params_arr[idx] - opt_params.lr * gradients[idx];
        let mag = abs(tmp) - (opt_params.lr * opt_params.beta1);
        if (mag <= 0.0) {
            params_arr[idx] = 0.0;
        } else {
            params_arr[idx] = sign(tmp) * mag;
        }
    }
}

@compute @workgroup_size(256)
fn adam(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx] + opt_params.weight_decay * params_arr[idx];

        // Update biased first moment
        momentum[idx] = opt_params.beta1 * momentum[idx] + (1.0 - opt_params.beta1) * grad;

        // Update biased second moment
        velocity[idx] = opt_params.beta2 * velocity[idx] + (1.0 - opt_params.beta2) * grad * grad;

        // Bias correction
        let step = f32(opt_params.t);
        let m_hat = momentum[idx] / (wgsl_bias_correction(opt_params.beta1, step));
        let v_hat = velocity[idx] / (wgsl_bias_correction(opt_params.beta2, step));

        // Update parameters
        params_arr[idx] = params_arr[idx] - opt_params.lr * m_hat / (sqrt(v_hat) + opt_params.epsilon);
    }
}

@compute @workgroup_size(256)
fn adamw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx];

        // Update moments (no weight decay in gradient)
        momentum[idx] = opt_params.beta1 * momentum[idx] + (1.0 - opt_params.beta1) * grad;
        velocity[idx] = opt_params.beta2 * velocity[idx] + (1.0 - opt_params.beta2) * grad * grad;

        // Bias correction
        let step = f32(opt_params.t);
        let m_hat = momentum[idx] / (wgsl_bias_correction(opt_params.beta1, step));
        let v_hat = velocity[idx] / (wgsl_bias_correction(opt_params.beta2, step));

        // AdamW: decoupled weight decay
        params_arr[idx] = params_arr[idx] * (1.0 - opt_params.lr * opt_params.weight_decay);
        params_arr[idx] = params_arr[idx] - opt_params.lr * m_hat / (sqrt(v_hat) + opt_params.epsilon);
    }
}
" + WebGpuBiasCorrection.Wgsl;

    public const string CompressedOptimizerBf16Source = @"
@group(0) @binding(0) var<storage, read_write> params_arr: array<f32>;
@group(0) @binding(1) var<storage, read> gradients: array<f32>;
@group(0) @binding(2) var<storage, read_write> m_bits: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> v_bits: array<atomic<u32>>;

struct OptimizerParams {
    size: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    t: u32,
}
@group(0) @binding(4) var<uniform> opt_params: OptimizerParams;

fn bf16_to_float(x: u32) -> f32 {
    return bitcast<f32>(x << 16u);
}

fn float_to_bf16_rne(x: f32) -> u32 {
    let bits = bitcast<u32>(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return ((bits >> 16u) | 0x40u) & 0xffffu;
    }
    let rounding = 0x7fffu + ((bits >> 16u) & 1u);
    return ((bits + rounding) >> 16u) & 0xffffu;
}

fn load_m(idx: u32) -> u32 {
    let word = atomicLoad(&m_bits[idx >> 1u]);
    let shift = (idx & 1u) * 16u;
    return (word >> shift) & 0xffffu;
}

fn load_v(idx: u32) -> u32 {
    let word = atomicLoad(&v_bits[idx >> 1u]);
    let shift = (idx & 1u) * 16u;
    return (word >> shift) & 0xffffu;
}

fn store_m(idx: u32, value: u32) {
    let word_idx = idx >> 1u;
    let shift = (idx & 1u) * 16u;
    let mask = 0xffffu << shift;
    loop {
        let old_word = atomicLoad(&m_bits[word_idx]);
        let new_word = (old_word & ~mask) | ((value & 0xffffu) << shift);
        let result = atomicCompareExchangeWeak(&m_bits[word_idx], old_word, new_word);
        if (result.exchanged) {
            break;
        }
    }
}

fn store_v(idx: u32, value: u32) {
    let word_idx = idx >> 1u;
    let shift = (idx & 1u) * 16u;
    let mask = 0xffffu << shift;
    loop {
        let old_word = atomicLoad(&v_bits[word_idx]);
        let new_word = (old_word & ~mask) | ((value & 0xffffu) << shift);
        let result = atomicCompareExchangeWeak(&v_bits[word_idx], old_word, new_word);
        if (result.exchanged) {
            break;
        }
    }
}

@compute @workgroup_size(256)
fn adam_bf16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= opt_params.size) {
        return;
    }

    var grad = gradients[idx];
    if (opt_params.weight_decay > 0.0) {
        grad = grad + opt_params.weight_decay * params_arr[idx];
    }
    let first_step = opt_params.t <= 1u;
    let old_m = select(bf16_to_float(load_m(idx)), 0.0, first_step);
    let old_v = select(bf16_to_float(load_v(idx)), 0.0, first_step);
    let m_new = opt_params.beta1 * old_m + (1.0 - opt_params.beta1) * grad;
    let v_new = opt_params.beta2 * old_v + (1.0 - opt_params.beta2) * grad * grad;
    store_m(idx, float_to_bf16_rne(m_new));
    store_v(idx, float_to_bf16_rne(v_new));

    let m_hat = m_new / (wgsl_bias_correction(opt_params.beta1, f32(opt_params.t)));
    let v_hat = v_new / (wgsl_bias_correction(opt_params.beta2, f32(opt_params.t)));
    params_arr[idx] = params_arr[idx] - opt_params.lr * m_hat / (sqrt(v_hat) + opt_params.epsilon);
}

@compute @workgroup_size(256)
fn adamw_bf16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= opt_params.size) {
        return;
    }

    let grad = gradients[idx];
    if (opt_params.weight_decay > 0.0) {
        params_arr[idx] = params_arr[idx] * (1.0 - opt_params.lr * opt_params.weight_decay);
    }

    let first_step = opt_params.t <= 1u;
    let old_m = select(bf16_to_float(load_m(idx)), 0.0, first_step);
    let old_v = select(bf16_to_float(load_v(idx)), 0.0, first_step);
    let m_new = opt_params.beta1 * old_m + (1.0 - opt_params.beta1) * grad;
    let v_new = opt_params.beta2 * old_v + (1.0 - opt_params.beta2) * grad * grad;
    store_m(idx, float_to_bf16_rne(m_new));
    store_v(idx, float_to_bf16_rne(v_new));

    let m_hat = m_new / (wgsl_bias_correction(opt_params.beta1, f32(opt_params.t)));
    let v_hat = v_new / (wgsl_bias_correction(opt_params.beta2, f32(opt_params.t)));
    params_arr[idx] = params_arr[idx] - opt_params.lr * m_hat / (sqrt(v_hat) + opt_params.epsilon);
}
" + WebGpuBiasCorrection.Wgsl;

    public static readonly string CompressedOptimizerInt8Source = Compilation.DynamicQuantizationCodebook.KernelPrelude(Compilation.DynamicQuantizationCodebook.KernelLanguage.Wgsl) + @"
@group(0) @binding(0) var<storage, read_write> params_arr: array<f32>;
@group(0) @binding(1) var<storage, read> gradients: array<f32>;
@group(0) @binding(2) var<storage, read_write> m_quant: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> v_quant: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> m_scales: array<f32>;
@group(0) @binding(5) var<storage, read_write> v_scales: array<f32>;

struct Adam8Params {
    size: u32,
    block_size: u32,
    num_blocks: u32,
    reserved: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    one_minus_beta1: f32,
    one_minus_beta2: f32,
    bias_correction1: f32,
    bias_correction2: f32,
    weight_decay: f32,
    decoupled: u32,
    reserved1: u32,
    reserved2: u32,
}
@group(0) @binding(6) var<uniform> opt_params: Adam8Params;

var<workgroup> s_max_m: array<f32, 256>;
var<workgroup> s_max_v: array<f32, 256>;

fn load_m_byte(idx: u32) -> u32 {
    let word = atomicLoad(&m_quant[idx >> 2u]);
    let shift = (idx & 3u) * 8u;
    return (word >> shift) & 0xffu;
}

fn load_v_byte(idx: u32) -> u32 {
    let word = atomicLoad(&v_quant[idx >> 2u]);
    let shift = (idx & 3u) * 8u;
    return (word >> shift) & 0xffu;
}

fn store_m_byte(idx: u32, value: u32) {
    let word_idx = idx >> 2u;
    let shift = (idx & 3u) * 8u;
    let mask = 0xffu << shift;
    loop {
        let old_word = atomicLoad(&m_quant[word_idx]);
        let new_word = (old_word & ~mask) | ((value & 0xffu) << shift);
        let result = atomicCompareExchangeWeak(&m_quant[word_idx], old_word, new_word);
        if (result.exchanged) {
            break;
        }
    }
}

fn store_v_byte(idx: u32, value: u32) {
    let word_idx = idx >> 2u;
    let shift = (idx & 3u) * 8u;
    let mask = 0xffu << shift;
    loop {
        let old_word = atomicLoad(&v_quant[word_idx]);
        let new_word = (old_word & ~mask) | ((value & 0xffu) << shift);
        let result = atomicCompareExchangeWeak(&v_quant[word_idx], old_word, new_word);
        if (result.exchanged) {
            break;
        }
    }
}

fn round_ties_even(x: f32) -> f32 {
    let lo = floor(x);
    let frac = x - lo;
    if (frac < 0.5) {
        return lo;
    }
    if (frac > 0.5) {
        return lo + 1.0;
    }
    let lo_i = i32(lo);
    if ((lo_i % 2) == 0) {
        return lo;
    }
    return lo + 1.0;
}

@compute @workgroup_size(256)
fn adam8bit(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let blk = wid.x;
    let tid = lid.x;
    if (blk >= opt_params.num_blocks) {
        return;
    }

    let start = blk * opt_params.block_size;
    let end_idx = min(start + opt_params.block_size, opt_params.size);
    let first_step = opt_params.bias_correction1 <= opt_params.one_minus_beta1 + 0.0000001 && opt_params.bias_correction2 <= opt_params.one_minus_beta2 + 0.0000001;
    let m_scale = select(m_scales[blk], 0.0, first_step);
    let v_scale = select(v_scales[blk], 0.0, first_step);

    var loc_m = 0.0;
    var loc_v = 0.0;
    var i = start + tid;
    loop {
        if (i >= end_idx) {
            break;
        }
        let old_m = select((adam8_dec_s(load_m_byte(i)) * m_scale), 0.0, first_step);
        let old_v = select((adam8_dec_u(load_v_byte(i)) * v_scale), 0.0, first_step);
        let g = select(gradients[i] + opt_params.weight_decay * params_arr[i], gradients[i], opt_params.decoupled != 0u);
        let new_m = opt_params.beta1 * old_m + opt_params.one_minus_beta1 * g;
        let new_v = opt_params.beta2 * old_v + opt_params.one_minus_beta2 * (g * g);
        loc_m = max(loc_m, abs(new_m));
        loc_v = max(loc_v, abs(new_v));
        i = i + 256u;
    }

    s_max_m[tid] = loc_m;
    s_max_v[tid] = loc_v;
    workgroupBarrier();

    var stride = 128u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            s_max_m[tid] = max(s_max_m[tid], s_max_m[tid + stride]);
            s_max_v[tid] = max(s_max_v[tid], s_max_v[tid + stride]);
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    // Block-wise dynamic quantization: scale = block absmax, value = nearest codebook entry.
    let new_m_scale = max(s_max_m[0], 1e-30);
    let new_v_scale = max(s_max_v[0], 1e-30);
    if (tid == 0u) {
        m_scales[blk] = new_m_scale;
        v_scales[blk] = new_v_scale;
    }
    workgroupBarrier();

    var j = start + tid;
    loop {
        if (j >= end_idx) {
            break;
        }
        let old_m = select((adam8_dec_s(load_m_byte(j)) * m_scale), 0.0, first_step);
        let old_v = select((adam8_dec_u(load_v_byte(j)) * v_scale), 0.0, first_step);
        let g = select(gradients[j] + opt_params.weight_decay * params_arr[j], gradients[j], opt_params.decoupled != 0u);
        let new_m = opt_params.beta1 * old_m + opt_params.one_minus_beta1 * g;
        let new_v = opt_params.beta2 * old_v + opt_params.one_minus_beta2 * (g * g);

        let m_hat = new_m / opt_params.bias_correction1;
        let v_hat = new_v / opt_params.bias_correction2;
        params_arr[j] = select(params_arr[j], params_arr[j] * (1.0 - opt_params.lr * opt_params.weight_decay), opt_params.decoupled != 0u)
            - opt_params.lr * m_hat / (sqrt(v_hat) + opt_params.epsilon);

        store_m_byte(j, adam8_enc_s(new_m / new_m_scale));
        store_v_byte(j, adam8_enc_u(new_v / new_v_scale));
        j = j + 256u;
    }
}
";

    /// <summary>
    /// Transpose operations.
    /// </summary>
    public const string TransposeSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct TransposeParams {
    rows: u32,
    cols: u32,
}
@group(0) @binding(2) var<uniform> params: TransposeParams;

const TILE_SIZE: u32 = 16u;
var<workgroup> tile: array<array<f32, 17>, 16>;  // +1 to avoid bank conflicts

@compute @workgroup_size(16, 16)
fn transpose(@builtin(global_invocation_id) gid: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>,
             @builtin(workgroup_id) wid: vec3<u32>) {
    let x = wid.x * TILE_SIZE + lid.x;
    let y = wid.y * TILE_SIZE + lid.y;

    // Load tile
    if (x < params.cols && y < params.rows) {
        tile[lid.y][lid.x] = input[y * params.cols + x];
    }
    workgroupBarrier();

    // Write transposed
    let tx = wid.y * TILE_SIZE + lid.x;
    let ty = wid.x * TILE_SIZE + lid.y;

    if (tx < params.rows && ty < params.cols) {
        output[ty * params.rows + tx] = tile[lid.x][lid.y];
    }
}

@compute @workgroup_size(256)
fn transpose_simple(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.rows * params.cols;

    if (idx >= total) {
        return;
    }

    let row = idx / params.cols;
    let col = idx % params.cols;

    output[col * params.rows + row] = input[row * params.cols + col];
}
";

    /// <summary>
    /// Convolution operations.
    /// </summary>
    public const string ConvolutionSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> kernel: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct ConvParams {
    batch_size: u32,
    in_channels: u32,
    out_channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dilation_h: u32,
    dilation_w: u32,
}
@group(0) @binding(3) var<uniform> params: ConvParams;

@compute @workgroup_size(8, 8, 1)
fn conv2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_x = gid.x;
    let out_y = gid.y;
    let out_c = gid.z % params.out_channels;
    let batch = gid.z / params.out_channels;

    if (out_x >= params.out_width || out_y >= params.out_height || batch >= params.batch_size) {
        return;
    }

    var acc: f32 = 0.0;

    for (var ic: u32 = 0u; ic < params.in_channels; ic = ic + 1u) {
        for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
            for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
                let in_y = i32(out_y * params.stride_h + ky * params.dilation_h) - i32(params.pad_h);
                let in_x = i32(out_x * params.stride_w + kx * params.dilation_w) - i32(params.pad_w);

                if (in_y >= 0 && in_y < i32(params.in_height) && in_x >= 0 && in_x < i32(params.in_width)) {
                    let in_idx = batch * params.in_channels * params.in_height * params.in_width
                               + ic * params.in_height * params.in_width
                               + u32(in_y) * params.in_width + u32(in_x);
                    let k_idx = out_c * params.in_channels * params.kernel_height * params.kernel_width
                              + ic * params.kernel_height * params.kernel_width
                              + ky * params.kernel_width + kx;
                    acc = acc + input[in_idx] * kernel[k_idx];
                }
            }
        }
    }

    let out_idx = batch * params.out_channels * params.out_height * params.out_width
                + out_c * params.out_height * params.out_width
                + out_y * params.out_width + out_x;
    output[out_idx] = acc;
}
";

    /// <summary>
    /// Pooling operations.
    /// </summary>
    public const string PoolingSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct PoolParams {
    batch_size: u32,
    channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
}
@group(0) @binding(2) var<uniform> params: PoolParams;

@compute @workgroup_size(8, 8, 1)
fn max_pool2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_x = gid.x;
    let out_y = gid.y;
    let c = gid.z % params.channels;
    let batch = gid.z / params.channels;

    if (out_x >= params.out_width || out_y >= params.out_height || batch >= params.batch_size) {
        return;
    }

    var max_val: f32 = -3.402823e+38;

    for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
        for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
            let in_y = i32(out_y * params.stride_h + ky) - i32(params.pad_h);
            let in_x = i32(out_x * params.stride_w + kx) - i32(params.pad_w);

            if (in_y >= 0 && in_y < i32(params.in_height) && in_x >= 0 && in_x < i32(params.in_width)) {
                let in_idx = batch * params.channels * params.in_height * params.in_width
                           + c * params.in_height * params.in_width
                           + u32(in_y) * params.in_width + u32(in_x);
                max_val = max(max_val, input[in_idx]);
            }
        }
    }

    let out_idx = batch * params.channels * params.out_height * params.out_width
                + c * params.out_height * params.out_width
                + out_y * params.out_width + out_x;
    output[out_idx] = max_val;
}

@compute @workgroup_size(8, 8, 1)
fn avg_pool2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_x = gid.x;
    let out_y = gid.y;
    let c = gid.z % params.channels;
    let batch = gid.z / params.channels;

    if (out_x >= params.out_width || out_y >= params.out_height || batch >= params.batch_size) {
        return;
    }

    var sum: f32 = 0.0;
    var count: f32 = 0.0;

    for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
        for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
            let in_y = i32(out_y * params.stride_h + ky) - i32(params.pad_h);
            let in_x = i32(out_x * params.stride_w + kx) - i32(params.pad_w);

            if (in_y >= 0 && in_y < i32(params.in_height) && in_x >= 0 && in_x < i32(params.in_width)) {
                let in_idx = batch * params.channels * params.in_height * params.in_width
                           + c * params.in_height * params.in_width
                           + u32(in_y) * params.in_width + u32(in_x);
                sum = sum + input[in_idx];
                count = count + 1.0;
            }
        }
    }

    let out_idx = batch * params.channels * params.out_height * params.out_width
                + c * params.out_height * params.out_width
                + out_y * params.out_width + out_x;
    output[out_idx] = sum / max(count, 1.0);
}
";

    /// <summary>
    /// Additional unary math operations not covered by UnaryMathSource.
    /// </summary>
    public const string AdditionalUnarySource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;

struct Params {
    size: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn exp2_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = exp2(A[idx]);
    }
}

@compute @workgroup_size(256)
fn exp10_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = exp(A[idx] * 2.302585093);
    }
}

@compute @workgroup_size(256)
fn expm1_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = exp(A[idx]) - 1.0;
    }
}

@compute @workgroup_size(256)
fn log2_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = log2(A[idx]);
    }
}

@compute @workgroup_size(256)
fn log1p_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = log(1.0 + A[idx]);
    }
}

@compute @workgroup_size(256)
fn log10_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = log(A[idx]) * 0.4342944819;
    }
}

@compute @workgroup_size(256)
fn cbrt_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = A[idx];
        B[idx] = sign(x) * pow(abs(x), 0.3333333333);
    }
}

@compute @workgroup_size(256)
fn trunc_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = trunc(A[idx]);
    }
}
";

    /// <summary>
    /// Inverse hyperbolic operations (asinh, acosh, atanh).
    /// </summary>
    public const string InverseHyperbolicSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;

struct Params {
    size: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn asinh_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = asinh(A[idx]);
    }
}

@compute @workgroup_size(256)
fn acosh_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // WGSL acosh is undefined below 1 (an implementation may return any value); IEEE acosh is NaN, as on the CPU, and
        // NaN passes through (x >= 1 is false for it).
        // A var, not a constant: WGSL rejects a constant-evaluated NaN.
        var nan_bits: u32 = 0x7fc00000u;
        let x = A[idx];
        B[idx] = select(bitcast<f32>(nan_bits), acosh(x), x >= 1.0);
    }
}

@compute @workgroup_size(256)
fn atanh_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // WGSL atanh is indeterminate for |x| >= 1. IEEE atanh: NaN outside [-1, 1], +-Inf at +-1, NaN passed through
        // (a NaN fails both comparisons and lands in the last branch).
        let x = A[idx];
        let ax = abs(x);
        var y : f32;
        if (ax < 1.0) { y = atanh(x); }
        else if (ax == 1.0) { y = select(wgsl_f32_bits(0xff800000u), wgsl_f32_bits(0x7f800000u), x > 0.0); }
        else { y = wgsl_f32_bits(0x7fc00000u); }
        B[idx] = y;
    }
}
";

    /// <summary>
    /// Fill buffer with constant value.
    /// </summary>
    public const string FillSource = @"
@group(0) @binding(0) var<storage, read_write> A: array<f32>;

struct Params {
    size: u32,
    value: f32,
}
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(256)
fn fill_value(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        A[idx] = params.value;
    }
}
";

    /// <summary>
    /// Clamp operation with min and max bounds.
    /// </summary>
    public const string ClampSource = ExactFloatKernels.Wgsl + @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;

struct ClampParams {
    size: u32,
    min_val: f32,
    max_val: f32,
}
@group(0) @binding(2) var<uniform> params: ClampParams;

@compute @workgroup_size(256)
fn clamp_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // The CPU clamp (ExactFloatKernels): x < lo ? lo : x, then above hi -> hi, decided and selected on the bits. NaN
        // propagates (WGSL clamp may return a bound for it), and no float compare can flush a subnormal.
        B[idx] = bitcast<f32>(xf_clamp(bitcast<u32>(A[idx]), bitcast<u32>(params.min_val), bitcast<u32>(params.max_val)));
    }
}
";

    /// <summary>
    /// Fused multiply-add: D = A * B + C.
    /// </summary>
    public const string FmaSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read> C: array<f32>;
@group(0) @binding(3) var<storage, read_write> D: array<f32>;

struct Params {
    size: u32,
}
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256)
fn fma_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        D[idx] = fma(A[idx], B[idx], C[idx]);
    }
}
";

    /// <summary>
    /// Bias addition operations (row-wise and channel-wise).
    /// </summary>
    public const string BiasAddSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct BiasParams {
    rows: u32,
    cols: u32,
}
@group(0) @binding(3) var<uniform> params: BiasParams;

@compute @workgroup_size(256)
fn bias_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.rows * params.cols;
    if (idx < total) {
        output[idx] = input[idx] + bias[idx % params.cols];
    }
}
";

    /// <summary>
    /// Channel-wise bias addition for conv2d output (NCHW format).
    /// </summary>
    public const string Conv2DBiasAddSource = @"
@group(0) @binding(0) var<storage, read_write> output: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;

struct Params {
    batch: u32,
    channels: u32,
    spatial_size: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn conv2d_bias_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch * params.channels * params.spatial_size;
    if (idx < total) {
        let channel = (idx / params.spatial_size) % params.channels;
        output[idx] = output[idx] + bias[channel];
    }
}
";

    /// <summary>
    /// Activation function backward pass kernels.
    /// Uses 3 storage buffers: grad_output (read), forward_data (read), grad_input (write).
    /// </summary>
    public const string ActivationBackwardSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> forward_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

struct Params {
    size: u32,
    alpha: f32,
    beta: f32,
}
@group(0) @binding(3) var<uniform> params: Params;

const PI: f32 = 3.14159265358979323846;

@compute @workgroup_size(256)
fn relu_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        grad_input[idx] = grad_output[idx] * select(0.0, 1.0, forward_data[idx] > 0.0);
    }
}

@compute @workgroup_size(256)
fn leaky_relu_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        grad_input[idx] = grad_output[idx] * select(params.alpha, 1.0, forward_data[idx] > 0.0);
    }
}

@compute @workgroup_size(256)
fn elu_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = forward_data[idx];
        grad_input[idx] = grad_output[idx] * select(params.alpha * exp(x), 1.0, x > 0.0);
    }
}

@compute @workgroup_size(256)
fn selu_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = forward_data[idx];
        // alpha in params.alpha, scale in params.beta
        grad_input[idx] = grad_output[idx] * params.beta * select(params.alpha * exp(x), 1.0, x >= 0.0);
    }
}

@compute @workgroup_size(256)
fn sigmoid_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // forward_data is the sigmoid output
        let s = forward_data[idx];
        grad_input[idx] = grad_output[idx] * s * (1.0 - s);
    }
}

@compute @workgroup_size(256)
fn tanh_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // forward_data is the tanh output
        let t = forward_data[idx];
        grad_input[idx] = grad_output[idx] * (1.0 - t * t);
    }
}

@compute @workgroup_size(256)
fn swish_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = forward_data[idx];
        let s = 1.0 / (1.0 + exp(-x));
        grad_input[idx] = grad_output[idx] * (s + x * s * (1.0 - s));
    }
}

@compute @workgroup_size(256)
fn gelu_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = forward_data[idx];
        let cdf = 0.5 * (1.0 + tanh(sqrt(2.0 / PI) * (x + 0.044715 * x * x * x)));
        let pdf = 0.3989422804 * exp(-0.5 * x * x);
        grad_input[idx] = grad_output[idx] * (cdf + x * pdf);
    }
}

@compute @workgroup_size(256)
fn mish_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = forward_data[idx];
        let sp = log(1.0 + exp(x));
        let th = tanh(sp);
        let sig = 1.0 / (1.0 + exp(-x));
        grad_input[idx] = grad_output[idx] * (th + x * sig * (1.0 - th * th));
    }
}

@compute @workgroup_size(256)
fn softplus_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // sigmoid(x) from e = exp(-|x|) <= 1: 1/(1+e) for x >= 0, e/(1+e) below, so exp never overflows.
        let x = forward_data[idx];
        let e = exp(-abs(x));
        grad_input[idx] = grad_output[idx] * select(e, 1.0, x >= 0.0) / (1.0 + e);
    }
}

@compute @workgroup_size(256)
fn hardswish_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = forward_data[idx];
        var grad: f32 = 0.0;
        if (x < -3.0) { grad = 0.0; }
        else if (x > 3.0) { grad = 1.0; }
        else { grad = (2.0 * x + 3.0) / 6.0; }
        grad_input[idx] = grad_output[idx] * grad;
    }
}

@compute @workgroup_size(256)
fn hardsigmoid_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = forward_data[idx];
        grad_input[idx] = grad_output[idx] * select(0.0, 1.0 / 6.0, x > -3.0 && x < 3.0);
    }
}

@compute @workgroup_size(256)
fn hardtanh_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = forward_data[idx];
        // params.alpha = minVal, params.beta = maxVal
        grad_input[idx] = grad_output[idx] * select(0.0, 1.0, x >= params.alpha && x <= params.beta);
    }
}

@compute @workgroup_size(256)
fn relu6_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = forward_data[idx];
        grad_input[idx] = select(0.0, grad_output[idx], x > 0.0 && x < 6.0);
    }
}

@compute @workgroup_size(256)
fn threshold_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        grad_input[idx] = select(0.0, grad_output[idx], forward_data[idx] > params.alpha);
    }
}

@compute @workgroup_size(256)
fn reciprocal_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // forward_data is the reciprocal OUTPUT y = 1/x, so d(1/x)/dx = -1/x^2 = -y^2 (#775, #1680).
        let y = forward_data[idx];
        // g * y first, as its own value: y * y overflows f32 for |y| > 1.8e19 even when the derivative g * y^2 does not.
        let gy = grad_output[idx] * y;
        grad_input[idx] = -(gy * y);
    }
}
";

    /// <summary>
    /// Backward kernels for reductions and gradient routing (4 buffers).
    /// </summary>
    public const string ReductionBackward4Source = @"
@group(0) @binding(0) var<storage, read> rb_a: array<f32>;
@group(0) @binding(1) var<storage, read> rb_b: array<f32>;
@group(0) @binding(2) var<storage, read> rb_c: array<f32>;
@group(0) @binding(3) var<storage, read_write> rb_d: array<f32>;

struct RBParams {
    p0: u32,
    p1: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(4) var<uniform> rb_params: RBParams;

@compute @workgroup_size(256)
fn var_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = rb_params.p0 * rb_params.p1;
    if (idx < total) {
        let outer = idx / rb_params.p1;
        rb_d[idx] = rb_a[outer] * 2.0 * (rb_b[idx] - rb_c[outer]) / f32(rb_params.p1);
    }
}

@compute @workgroup_size(256)
fn norm_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = rb_params.p0 * rb_params.p1;
    if (idx < total) {
        let outer = idx / rb_params.p1;
        let n = max(rb_c[outer], 1e-8);
        rb_d[idx] = rb_a[outer] * rb_b[idx] / n;
    }
}

@compute @workgroup_size(256)
fn logsumexp_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = rb_params.p0 * rb_params.p1;
    if (idx < total) {
        let outer = idx / rb_params.p1;
        let softmax_val = exp(rb_b[idx] - rb_c[outer]);
        rb_d[idx] = rb_a[outer] * softmax_val;
    }
}

";

    /// <summary>Where backward needs read_write on both output buffers.</summary>
    public const string WhereBackward4Source = @"
@group(0) @binding(0) var<storage, read> wb_a: array<f32>;
@group(0) @binding(1) var<storage, read> wb_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> wb_c: array<f32>;
@group(0) @binding(3) var<storage, read_write> wb_d: array<f32>;

struct WBParams {
    p0: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(4) var<uniform> wb_params: WBParams;

@compute @workgroup_size(256)
fn where_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < wb_params.p0) {
        let cond = wb_b[idx];
        wb_c[idx] = select(0.0, wb_a[idx], cond != 0.0);
        wb_d[idx] = select(wb_a[idx], 0.0, cond != 0.0);
    }
}
";

    /// <summary>
    /// Backward kernels needing 5 buffers (StdBackward).
    /// </summary>
    public const string ReductionBackward5Source = @"
@group(0) @binding(0) var<storage, read> rb5_a: array<f32>;
@group(0) @binding(1) var<storage, read> rb5_b: array<f32>;
@group(0) @binding(2) var<storage, read> rb5_c: array<f32>;
@group(0) @binding(3) var<storage, read> rb5_d: array<f32>;
@group(0) @binding(4) var<storage, read_write> rb5_e: array<f32>;

struct RB5Params {
    p0: u32,
    p1: u32,
    pad0: u32,
    pad1: u32,
};
@group(0) @binding(5) var<uniform> rb5_params: RB5Params;

@compute @workgroup_size(256)
fn std_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = rb5_params.p0 * rb5_params.p1;
    if (idx < total) {
        let outer = idx / rb5_params.p1;
        let s = max(rb5_d[outer], 1e-8);
        rb5_e[idx] = rb5_a[outer] * (rb5_b[idx] - rb5_c[outer]) / (f32(rb5_params.p1) * s);
    }
}
";

    /// <summary>
    /// MaskedFill backward (3 buffers).
    /// </summary>
    public const string MaskedFillBackwardSource = @"
@group(0) @binding(0) var<storage, read> mfb_grad: array<f32>;
@group(0) @binding(1) var<storage, read> mfb_mask: array<f32>;
@group(0) @binding(2) var<storage, read_write> mfb_out: array<f32>;

struct MFBParams {
    size: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};
@group(0) @binding(3) var<uniform> mfb_params: MFBParams;

@compute @workgroup_size(256)
fn masked_fill_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < mfb_params.size) {
        mfb_out[idx] = select(mfb_grad[idx], 0.0, mfb_mask[idx] != 0.0);
    }
}
";

    /// <summary>Pool1D and BilinearUpsample (2 buffers: input, output).</summary>
    public const string Pool1DSource = @"
@group(0) @binding(0) var<storage, read> pool_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> pool_out: array<f32>;

struct PoolParams { batch: u32, channels: u32, inLength: u32, outLength: u32, kernelSize: u32, stride: u32, pad0: u32, pad1: u32 };
@group(0) @binding(2) var<uniform> pool_params: PoolParams;

@compute @workgroup_size(256)
fn avg_pool1d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = pool_params.batch * pool_params.channels * pool_params.outLength;
    if (idx >= total) { return; }
    let o = idx % pool_params.outLength;
    let c = (idx / pool_params.outLength) % pool_params.channels;
    let b = idx / (pool_params.outLength * pool_params.channels);
    let inOff = (b * pool_params.channels + c) * pool_params.inLength;
    var sum: f32 = 0.0; var cnt: u32 = 0;
    for (var k: u32 = 0; k < pool_params.kernelSize; k = k + 1) {
        let pos = o * pool_params.stride + k;
        if (pos < pool_params.inLength) { sum = sum + pool_in[inOff + pos]; cnt = cnt + 1; }
    }
    pool_out[idx] = select(0.0, sum / f32(cnt), cnt > 0);
}

@compute @workgroup_size(256)
fn max_pool1d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = pool_params.batch * pool_params.channels * pool_params.outLength;
    if (idx >= total) { return; }
    let o = idx % pool_params.outLength;
    let c = (idx / pool_params.outLength) % pool_params.channels;
    let b = idx / (pool_params.outLength * pool_params.channels);
    let inOff = (b * pool_params.channels + c) * pool_params.inLength;
    var maxVal: f32 = -3.402823466e+38;
    for (var k: u32 = 0; k < pool_params.kernelSize; k = k + 1) {
        let pos = o * pool_params.stride + k;
        if (pos < pool_params.inLength) { maxVal = max(maxVal, pool_in[inOff + pos]); }
    }
    pool_out[idx] = maxVal;
}
";

    /// <summary>Bilinear upsample 2D (2 buffers: input, output).</summary>
    public const string BilinearUpsample2DSource = @"
@group(0) @binding(0) var<storage, read> bu_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> bu_out: array<f32>;

struct BUParams { batch: u32, channels: u32, inH: u32, inW: u32, outH: u32, outW: u32, pad0: u32, pad1: u32 };
@group(0) @binding(2) var<uniform> bu_params: BUParams;

@compute @workgroup_size(256)
fn bilinear_upsample2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = bu_params.batch * bu_params.channels * bu_params.outH * bu_params.outW;
    if (idx >= total) { return; }
    let ow = idx % bu_params.outW;
    let oh = (idx / bu_params.outW) % bu_params.outH;
    let c = (idx / (bu_params.outW * bu_params.outH)) % bu_params.channels;
    let b = idx / (bu_params.outW * bu_params.outH * bu_params.channels);
    // align_corners=False (half-pixel centres), as CpuEngine.TensorUpsampleBilinear and PyTorch's default.
    let srcH = (f32(oh) + 0.5) * f32(bu_params.inH) / f32(bu_params.outH) - 0.5;
    let srcW = (f32(ow) + 0.5) * f32(bu_params.inW) / f32(bu_params.outW) - 0.5;
    let h0 = u32(max(0, i32(floor(srcH)))); let h1 = min(h0 + 1, bu_params.inH - 1);
    let w0 = u32(max(0, i32(floor(srcW)))); let w1 = min(w0 + 1, bu_params.inW - 1);
    let hd = max(0.0, srcH - f32(h0)); let wd = max(0.0, srcW - f32(w0));
    let base_idx = (b * bu_params.channels + c) * bu_params.inH * bu_params.inW;
    bu_out[idx] = (1-hd)*(1-wd)*bu_in[base_idx+h0*bu_params.inW+w0] + (1-hd)*wd*bu_in[base_idx+h0*bu_params.inW+w1] + hd*(1-wd)*bu_in[base_idx+h1*bu_params.inW+w0] + hd*wd*bu_in[base_idx+h1*bu_params.inW+w1];
}
";

    /// <summary>
    /// PReLU/RReLU forward kernels (3 buffers: input, alpha/noise, output).
    /// </summary>
    public const string PReluForwardSource = @"
@group(0) @binding(0) var<storage, read> pr_input: array<f32>;
@group(0) @binding(1) var<storage, read> pr_alpha: array<f32>;
@group(0) @binding(2) var<storage, read_write> pr_output: array<f32>;

struct PRParams {
    size: u32,
    alpha_size: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(3) var<uniform> pr_params: PRParams;

@compute @workgroup_size(256)
fn prelu_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < pr_params.size) {
        let x = pr_input[idx];
        let a = pr_alpha[idx % pr_params.alpha_size];
        pr_output[idx] = select(a * x, x, x >= 0.0);
    }
}

@compute @workgroup_size(256)
fn rrelu_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < pr_params.size) {
        let x = pr_input[idx];
        pr_output[idx] = select(pr_alpha[idx] * x, x, x >= 0.0);
    }
}
";

    /// <summary>
    /// PReLU/RReLU backward kernels (4 buffers: gradOutput, input, alpha/noise, gradInput).
    /// </summary>
    public const string PReluBackwardSource = @"
@group(0) @binding(0) var<storage, read> prb_grad_out: array<f32>;
@group(0) @binding(1) var<storage, read> prb_input: array<f32>;
@group(0) @binding(2) var<storage, read> prb_alpha: array<f32>;
@group(0) @binding(3) var<storage, read_write> prb_grad_in: array<f32>;

struct PRBParams {
    size: u32,
    alpha_size: u32,
    pad1: f32,
    pad2: f32,
}
@group(0) @binding(4) var<uniform> prb_params: PRBParams;

@compute @workgroup_size(256)
fn prelu_backward_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < prb_params.size) {
        let x = prb_input[idx];
        let a = prb_alpha[idx % prb_params.alpha_size];
        prb_grad_in[idx] = select(a * prb_grad_out[idx], prb_grad_out[idx], x >= 0.0);
    }
}

@compute @workgroup_size(256)
fn rrelu_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < prb_params.size) {
        let x = prb_input[idx];
        prb_grad_in[idx] = prb_grad_out[idx] * select(prb_alpha[idx], 1.0, x >= 0.0);
    }
}
";

    /// <summary>
    /// PReLU alpha backward: segmented reduction (3 buffers: gradOut, input, gradAlpha).
    /// One thread per alpha channel, loops over its segment.
    /// </summary>
    public const string PReluAlphaBackwardSource = @"
@group(0) @binding(0) var<storage, read> pab_grad_out: array<f32>;
@group(0) @binding(1) var<storage, read> pab_input: array<f32>;
@group(0) @binding(2) var<storage, read_write> pab_grad_alpha: array<f32>;

struct PABParams {
    size: u32,
    alpha_size: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(3) var<uniform> pab_params: PABParams;

@compute @workgroup_size(256)
fn prelu_backward_alpha(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= pab_params.alpha_size) { return; }
    var sum: f32 = 0.0;
    var i: u32 = c;
    loop {
        if (i >= pab_params.size) { break; }
        if (pab_input[i] < 0.0) {
            sum += pab_input[i] * pab_grad_out[i];
        }
        i += pab_params.alpha_size;
    }
    pab_grad_alpha[c] = sum;
}
";

    /// <summary>
    /// Loss function backward pass kernels.
    /// </summary>
    public const string LossBackwardSource = @"
@group(0) @binding(0) var<storage, read> predictions: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

struct LossParams {
    size: u32,
    inv_size: f32,
    param1: f32,
    param2: f32,
}
@group(0) @binding(3) var<uniform> params: LossParams;

@compute @workgroup_size(256)
fn mse_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        grad_input[idx] = 2.0 * (predictions[idx] - targets[idx]) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn mae_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        grad_input[idx] = sign(predictions[idx] - targets[idx]) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn huber_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let d = predictions[idx] - targets[idx];
        let delta = params.param1;
        if (abs(d) < delta) {
            grad_input[idx] = d / delta * params.inv_size;
        } else {
            grad_input[idx] = sign(d) * params.inv_size;
        }
    }
}

@compute @workgroup_size(256)
fn huber_delta_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let d = predictions[idx] - targets[idx];
        let delta = params.param1;
        grad_input[idx] = select(delta * sign(d), d, abs(d) <= delta) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn bce_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let p = clamp(predictions[idx], 1e-7, 1.0 - 1e-7);
        let t = targets[idx];
        grad_input[idx] = ((p - t) / (p * (1.0 - p))) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn focal_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let p = clamp(predictions[idx], 1e-7, 1.0 - 1e-7);
        let t = targets[idx];
        let alpha_param = params.param1;
        let gamma_param = params.param2;
        let pt = select(1.0 - p, p, t > 0.5);
        let sign_val = select(-1.0, 1.0, t > 0.5);
        grad_input[idx] = sign_val * alpha_param * pow(1.0 - pt, gamma_param) * (gamma_param * log(pt) / (1.0 - pt + 1e-7) - 1.0 / (pt + 1e-7)) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn logcosh_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        grad_input[idx] = tanh(predictions[idx] - targets[idx]) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn quantile_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let d = targets[idx] - predictions[idx];
        let q = params.param1;
        grad_input[idx] = select(1.0 - q, -q, d >= 0.0) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn hinge_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let p = predictions[idx];
        let t = targets[idx];
        grad_input[idx] = select(0.0, -t, t * p < 1.0) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn squared_hinge_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let p = predictions[idx];
        let t = targets[idx];
        let h = max(0.0, 1.0 - t * p);
        grad_input[idx] = select(0.0, -2.0 * h * t, h > 0.0) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn poisson_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        grad_input[idx] = (exp(predictions[idx]) - targets[idx]) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn exponential_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        grad_input[idx] = -targets[idx] * exp(-targets[idx] * predictions[idx]) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn modified_huber_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let p = predictions[idx];
        let t = targets[idx];
        let y = t * p;
        var grad: f32 = 0.0;
        if (y >= 1.0) { grad = 0.0; }
        else if (y >= -1.0) { grad = -2.0 * (1.0 - y) * t; }
        else { grad = -4.0 * t; }
        grad_input[idx] = grad * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn categorical_ce_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let p = clamp(predictions[idx], 1e-7, 1.0);
        grad_input[idx] = (-targets[idx] / p) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn charbonnier_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let d = predictions[idx] - targets[idx];
        let eps = params.param1;
        grad_input[idx] = (d / sqrt(d * d + eps * eps)) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn elastic_net_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let d = predictions[idx] - targets[idx];
        let l1w = params.param1;
        let l2w = params.param2;
        grad_input[idx] = (l1w * sign(d) + 2.0 * l2w * d) * params.inv_size;
    }
}
";

    /// <summary>
    /// Softmax backward pass kernel.
    /// </summary>
    public const string SoftmaxBackwardSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> softmax_output: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

struct Params {
    batch_size: u32,
    features: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

var<workgroup> shared_dot: f32;
var<workgroup> local_data: array<f32, 256>;

@compute @workgroup_size(256)
fn softmax_backward(@builtin(global_invocation_id) gid: vec3<u32>,
                    @builtin(local_invocation_id) lid: vec3<u32>,
                    @builtin(workgroup_id) wid: vec3<u32>) {
    // One workgroup per row, folded over a 2-D grid: one dimension holds at most 65535 workgroups.
    let batch_idx = wid.x + wid.y * 65535u;
    if (batch_idx >= params.batch_size) { return; }
    let local_idx = lid.x;
    let base = batch_idx * params.features;

    // Compute dot product of grad_output and softmax_output
    var local_dot: f32 = 0.0;
    for (var i: u32 = local_idx; i < params.features; i = i + 256u) {
        local_dot = local_dot + grad_output[base + i] * softmax_output[base + i];
    }
    local_data[local_idx] = local_dot;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride];
        }
        workgroupBarrier();
    }

    if (local_idx == 0u) {
        shared_dot = local_data[0];
    }
    workgroupBarrier();

    // grad_input = softmax_output * (grad_output - dot)
    for (var i: u32 = local_idx; i < params.features; i = i + 256u) {
        grad_input[base + i] = softmax_output[base + i] * (grad_output[base + i] - shared_dot);
    }
}
";

    /// <summary>
    /// Additional optimizer kernels (RMSProp, Adagrad, NAG, Adadelta, AMSGrad, Adamax, Lion, Nadam).
    /// </summary>
    public const string AdditionalOptimizerSource = @"
@group(0) @binding(0) var<storage, read_write> params_arr: array<f32>;
@group(0) @binding(1) var<storage, read> gradients: array<f32>;
@group(0) @binding(2) var<storage, read_write> state1: array<f32>;
@group(0) @binding(3) var<storage, read_write> state2: array<f32>;

struct OptimizerParams {
    size: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    t: u32,
    extra: f32,
}
@group(0) @binding(4) var<uniform> opt_params: OptimizerParams;

@compute @workgroup_size(256)
fn rmsprop(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx] + opt_params.weight_decay * params_arr[idx];
        // state1 = squared_avg, beta1 = rho
        state1[idx] = opt_params.beta1 * state1[idx] + (1.0 - opt_params.beta1) * grad * grad;
        params_arr[idx] = params_arr[idx] - opt_params.lr * grad / (sqrt(state1[idx]) + opt_params.epsilon);
    }
}

@compute @workgroup_size(256)
fn adagrad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx] + opt_params.weight_decay * params_arr[idx];
        state1[idx] = state1[idx] + grad * grad;
        params_arr[idx] = params_arr[idx] - opt_params.lr * grad / (sqrt(state1[idx]) + opt_params.epsilon);
    }
}

@compute @workgroup_size(256)
fn nag(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx] + opt_params.weight_decay * params_arr[idx];
        let v_prev = state1[idx];
        state1[idx] = opt_params.beta1 * state1[idx] - opt_params.lr * grad;
        params_arr[idx] = params_arr[idx] + (-opt_params.beta1 * v_prev + (1.0 + opt_params.beta1) * state1[idx]);
    }
}

@compute @workgroup_size(256)
fn adadelta(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx] + opt_params.weight_decay * params_arr[idx];
        // state1 = accum_grad, state2 = accum_update, beta1 = rho
        state1[idx] = opt_params.beta1 * state1[idx] + (1.0 - opt_params.beta1) * grad * grad;
        let update = sqrt(state2[idx] + opt_params.epsilon) / sqrt(state1[idx] + opt_params.epsilon) * grad;
        state2[idx] = opt_params.beta1 * state2[idx] + (1.0 - opt_params.beta1) * update * update;
        params_arr[idx] = params_arr[idx] - update;
    }
}

@compute @workgroup_size(256)
fn adamax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx] + opt_params.weight_decay * params_arr[idx];
        let bc1 = wgsl_bias_correction(opt_params.beta1, f32(opt_params.t));
        state1[idx] = opt_params.beta1 * state1[idx] + (1.0 - opt_params.beta1) * grad;
        state2[idx] = max(opt_params.beta2 * state2[idx], abs(grad));
        params_arr[idx] = params_arr[idx] - opt_params.lr / bc1 * state1[idx] / (state2[idx] + opt_params.epsilon);
    }
}

@compute @workgroup_size(256)
fn lion(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let update = sign(opt_params.beta1 * state1[idx] + (1.0 - opt_params.beta1) * gradients[idx]);
        params_arr[idx] = params_arr[idx] - opt_params.lr * (update + opt_params.weight_decay * params_arr[idx]);
        state1[idx] = opt_params.beta2 * state1[idx] + (1.0 - opt_params.beta2) * gradients[idx];
    }
}

@compute @workgroup_size(256)
fn nadam(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx] + opt_params.weight_decay * params_arr[idx];
        let step = f32(opt_params.t);
        let bc1 = wgsl_bias_correction(opt_params.beta1, step);
        let bc1_next = wgsl_bias_correction(opt_params.beta1, step + 1.0);
        let bc2 = wgsl_bias_correction(opt_params.beta2, step);
        state1[idx] = opt_params.beta1 * state1[idx] + (1.0 - opt_params.beta1) * grad;
        state2[idx] = opt_params.beta2 * state2[idx] + (1.0 - opt_params.beta2) * grad * grad;
        let v_hat = state2[idx] / bc2;
        // Dozat 2016 Alg. 2 (constant mu): look-ahead momentum by bc1_next, current gradient by bc1.
        params_arr[idx] = params_arr[idx] - opt_params.lr * (opt_params.beta1 * state1[idx] / bc1_next + (1.0 - opt_params.beta1) * grad / bc1) / (sqrt(v_hat) + opt_params.epsilon);
    }
}
" + WebGpuBiasCorrection.Wgsl;

    /// <summary>
    /// AMSGrad optimizer (needs 5 buffers: params, gradients, m, v, v_max).
    /// </summary>
    public const string AmsgradOptimizerSource = @"
@group(0) @binding(0) var<storage, read_write> params_arr: array<f32>;
@group(0) @binding(1) var<storage, read> gradients: array<f32>;
@group(0) @binding(2) var<storage, read_write> m: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;

struct OptimizerParams {
    size: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    t: u32,
}
@group(0) @binding(4) var<uniform> opt_params: OptimizerParams;

// Note: v_max is stored as the second half of the v buffer (offset by size)
// This avoids needing a 5th storage buffer binding
@compute @workgroup_size(256)
fn amsgrad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx] + opt_params.weight_decay * params_arr[idx];
        let step = f32(opt_params.t);
        let bc1 = wgsl_bias_correction(opt_params.beta1, step);
        let bc2 = wgsl_bias_correction(opt_params.beta2, step);
        m[idx] = opt_params.beta1 * m[idx] + (1.0 - opt_params.beta1) * grad;
        v[idx] = opt_params.beta2 * v[idx] + (1.0 - opt_params.beta2) * grad * grad;
        // v_max stored at offset size
        let vm_idx = idx + opt_params.size;
        v[vm_idx] = max(v[vm_idx], v[idx]);
        params_arr[idx] = params_arr[idx] - opt_params.lr * (m[idx] / bc1) / (sqrt(v[vm_idx] / bc2) + opt_params.epsilon);
    }
}
" + WebGpuBiasCorrection.Wgsl;

    /// <summary>
    /// AMSGrad optimizer with 5 separate storage buffers (params, gradients, m, v, v_max).
    /// Uses Dispatch5BufferAsync so uniform is at binding(5).
    /// </summary>
public const string Amsgrad5BufferOptimizerSource = @"
@group(0) @binding(0) var<storage, read_write> params_arr: array<f32>;
@group(0) @binding(1) var<storage, read> gradients: array<f32>;
@group(0) @binding(2) var<storage, read_write> m: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
@group(0) @binding(4) var<storage, read_write> v_max: array<f32>;

struct OptimizerParams {
    size: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    t: u32,
    _pad: f32,
}
@group(0) @binding(5) var<uniform> opt_params: OptimizerParams;

@compute @workgroup_size(256)
fn amsgrad5(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx] + opt_params.weight_decay * params_arr[idx];
        let step = f32(opt_params.t);
        let bc1 = wgsl_bias_correction(opt_params.beta1, step);
        let bc2 = wgsl_bias_correction(opt_params.beta2, step);
        m[idx] = opt_params.beta1 * m[idx] + (1.0 - opt_params.beta1) * grad;
        v[idx] = opt_params.beta2 * v[idx] + (1.0 - opt_params.beta2) * grad * grad;
        v_max[idx] = max(v_max[idx], v[idx]);
        params_arr[idx] = params_arr[idx] - opt_params.lr * (m[idx] / bc1) / (sqrt(v_max[idx] / bc2) + opt_params.epsilon);
    }
}
" + WebGpuBiasCorrection.Wgsl;

    /// <summary>
    /// Sparse optimizer scatter-update kernels. One invocation per non-zero gradient.
    /// Bindings: params, indices, values, state1, state2, state3, uniforms.
    /// </summary>
    public const string SparseOptimizerSource = @"
@group(0) @binding(0) var<storage, read_write> params_arr: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> state1: array<f32>;
@group(0) @binding(4) var<storage, read_write> state2: array<f32>;
@group(0) @binding(5) var<storage, read_write> state3: array<f32>;

struct OptimizerParams {
    size: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    t: u32,
    extra: f32,
    param_size: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(6) var<uniform> opt_params: OptimizerParams;

// CONTRACT: the sparse index list is expected to be UNIQUE per dispatch - the caller pre-aggregates
// (sums) gradients for repeated indices before applying them, as is standard for sparse/embedding
// gradient updates. Under that contract no two invocations touch the same param/state slot, so the
// non-atomic scatter below is race-free and matches the sequential CPU reference bit-for-bit.
// (WGSL storage atomics are u32/i32 only, so an f32 accumulate would need a bitcast CAS loop; that is
// deferred unless a duplicate-index workload is actually required.) The same contract holds for the
// CUDA/HIP/OpenCL/Metal/Vulkan sparse kernels.
fn decode_sparse_index(raw: f32) -> u32 {
    let bitcast = bitcast<i32>(raw);
    if (bitcast >= 0 && u32(bitcast) < opt_params.param_size) {
        return u32(bitcast);
    }
    // Validate in the FLOAT domain before i32(raw) - the conversion is implementation-defined for NaN/
    // Inf or out-of-range values. (raw == raw) rejects NaN; the range check rejects +/-Inf.
    if (raw == raw && raw >= 0.0 && raw < f32(opt_params.param_size) && raw == trunc(raw)) {
        return u32(raw);
    }
    return opt_params.param_size;
}

fn sparse_slot(k: u32) -> u32 {
    return decode_sparse_index(indices[k]);
}

@compute @workgroup_size(256)
fn sparse_sgd_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    var grad = values[k];
    if (opt_params.weight_decay > 0.0) { grad = grad + opt_params.weight_decay * params_arr[i]; }
    params_arr[i] = params_arr[i] - opt_params.lr * grad;
}

@compute @workgroup_size(256)
fn sparse_sgd_momentum_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    var grad = values[k];
    if (opt_params.weight_decay > 0.0) { grad = grad + opt_params.weight_decay * params_arr[i]; }
    state1[i] = opt_params.beta1 * state1[i] + grad;
    params_arr[i] = params_arr[i] - opt_params.lr * state1[i];
}

@compute @workgroup_size(256)
fn sparse_adam_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    var grad = values[k];
    if (opt_params.weight_decay > 0.0) { grad = grad + opt_params.weight_decay * params_arr[i]; }
    state1[i] = opt_params.beta1 * state1[i] + (1.0 - opt_params.beta1) * grad;
    state2[i] = opt_params.beta2 * state2[i] + (1.0 - opt_params.beta2) * grad * grad;
    let step = f32(opt_params.t);
    let m_hat = state1[i] / (wgsl_bias_correction(opt_params.beta1, step));
    let v_hat = state2[i] / (wgsl_bias_correction(opt_params.beta2, step));
    params_arr[i] = params_arr[i] - opt_params.lr * m_hat / (sqrt(v_hat) + opt_params.epsilon);
}

@compute @workgroup_size(256)
fn sparse_adamw_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    let grad = values[k];
    var p = params_arr[i];
    if (opt_params.weight_decay > 0.0) { p = p - opt_params.lr * opt_params.weight_decay * p; }
    state1[i] = opt_params.beta1 * state1[i] + (1.0 - opt_params.beta1) * grad;
    state2[i] = opt_params.beta2 * state2[i] + (1.0 - opt_params.beta2) * grad * grad;
    let step = f32(opt_params.t);
    let m_hat = state1[i] / (wgsl_bias_correction(opt_params.beta1, step));
    let v_hat = state2[i] / (wgsl_bias_correction(opt_params.beta2, step));
    params_arr[i] = p - opt_params.lr * m_hat / (sqrt(v_hat) + opt_params.epsilon);
}

@compute @workgroup_size(256)
fn sparse_rmsprop_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    var grad = values[k];
    if (opt_params.weight_decay > 0.0) { grad = grad + opt_params.weight_decay * params_arr[i]; }
    state1[i] = opt_params.beta1 * state1[i] + (1.0 - opt_params.beta1) * grad * grad;
    params_arr[i] = params_arr[i] - opt_params.lr * grad / (sqrt(state1[i]) + opt_params.epsilon);
}

@compute @workgroup_size(256)
fn sparse_adagrad_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    var grad = values[k];
    if (opt_params.weight_decay > 0.0) { grad = grad + opt_params.weight_decay * params_arr[i]; }
    state1[i] = state1[i] + grad * grad;
    params_arr[i] = params_arr[i] - opt_params.lr * grad / (sqrt(state1[i]) + opt_params.epsilon);
}

@compute @workgroup_size(256)
fn sparse_nag_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    var grad = values[k];
    if (opt_params.weight_decay > 0.0) { grad = grad + opt_params.weight_decay * params_arr[i]; }
    let v_old = state1[i];
    let v_new = opt_params.beta1 * v_old + grad;
    state1[i] = v_new;
    params_arr[i] = params_arr[i] - opt_params.lr * ((1.0 + opt_params.beta1) * v_new - opt_params.beta1 * v_old);
}

@compute @workgroup_size(256)
fn sparse_adadelta_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    var grad = values[k];
    if (opt_params.weight_decay > 0.0) { grad = grad + opt_params.weight_decay * params_arr[i]; }
    let one_minus_rho = 1.0 - opt_params.beta1;
    state1[i] = opt_params.beta1 * state1[i] + one_minus_rho * grad * grad;
    let dx = sqrt(state2[i] + opt_params.epsilon) / sqrt(state1[i] + opt_params.epsilon) * grad;
    state2[i] = opt_params.beta1 * state2[i] + one_minus_rho * dx * dx;
    params_arr[i] = params_arr[i] - dx;
}

@compute @workgroup_size(256)
fn sparse_amsgrad_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    var grad = values[k];
    if (opt_params.weight_decay > 0.0) { grad = grad + opt_params.weight_decay * params_arr[i]; }
    state1[i] = opt_params.beta1 * state1[i] + (1.0 - opt_params.beta1) * grad;
    state2[i] = opt_params.beta2 * state2[i] + (1.0 - opt_params.beta2) * grad * grad;
    state3[i] = max(state3[i], state2[i]);
    let step = f32(opt_params.t);
    let m_hat = state1[i] / (wgsl_bias_correction(opt_params.beta1, step));
    let v_hat = state3[i] / (wgsl_bias_correction(opt_params.beta2, step));
    params_arr[i] = params_arr[i] - opt_params.lr * m_hat / (sqrt(v_hat) + opt_params.epsilon);
}

@compute @workgroup_size(256)
fn sparse_adamax_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    var grad = values[k];
    if (opt_params.weight_decay > 0.0) { grad = grad + opt_params.weight_decay * params_arr[i]; }
    state1[i] = opt_params.beta1 * state1[i] + (1.0 - opt_params.beta1) * grad;
    state2[i] = max(opt_params.beta2 * state2[i], abs(grad));
    let lr_adj = opt_params.lr / (wgsl_bias_correction(opt_params.beta1, f32(opt_params.t)));
    params_arr[i] = params_arr[i] - lr_adj * state1[i] / (state2[i] + opt_params.epsilon);
}

@compute @workgroup_size(256)
fn sparse_lion_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    let grad = values[k];
    var update = sign(opt_params.beta1 * state1[i] + (1.0 - opt_params.beta1) * grad);
    if (opt_params.weight_decay > 0.0) { update = update + opt_params.weight_decay * params_arr[i]; }
    params_arr[i] = params_arr[i] - opt_params.lr * update;
    state1[i] = opt_params.beta2 * state1[i] + (1.0 - opt_params.beta2) * grad;
}

@compute @workgroup_size(256)
fn sparse_nadam_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    var grad = values[k];
    if (opt_params.weight_decay > 0.0) { grad = grad + opt_params.weight_decay * params_arr[i]; }
    state1[i] = opt_params.beta1 * state1[i] + (1.0 - opt_params.beta1) * grad;
    state2[i] = opt_params.beta2 * state2[i] + (1.0 - opt_params.beta2) * grad * grad;
    let step = f32(opt_params.t);
    let bc1 = wgsl_bias_correction(opt_params.beta1, step);
    let bc2 = wgsl_bias_correction(opt_params.beta2, step);
    let m_hat = opt_params.beta1 * state1[i] / (wgsl_bias_correction(opt_params.beta1, step + 1.0)) + (1.0 - opt_params.beta1) * grad / bc1;
    let v_hat = state2[i] / bc2;
    params_arr[i] = params_arr[i] - opt_params.lr * m_hat / (sqrt(v_hat) + opt_params.epsilon);
}

@compute @workgroup_size(256)
fn sparse_ftrl_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    let grad = values[k];
    let n_old = state2[i];
    let n_new = n_old + grad * grad;
    state2[i] = n_new;
    let sigma = (sqrt(n_new) - sqrt(n_old)) / opt_params.lr;
    state1[i] = state1[i] + grad - sigma * params_arr[i];
    if (abs(state1[i]) <= opt_params.beta1) {
        params_arr[i] = 0.0;
    } else {
        let sign_z = select(-1.0, 1.0, state1[i] > 0.0);
        params_arr[i] = (sign_z * opt_params.beta1 - state1[i]) /
            ((opt_params.extra + sqrt(n_new)) / opt_params.lr + opt_params.beta2);
    }
}

@compute @workgroup_size(256)
fn sparse_proximal_l1_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= opt_params.size) { return; }
    let i = sparse_slot(k); if (i >= opt_params.param_size) { return; }
    let p = params_arr[i] - opt_params.lr * values[k];
    let threshold = opt_params.lr * opt_params.beta1;
    if (p > threshold) {
        params_arr[i] = p - threshold;
    } else if (p < -threshold) {
        params_arr[i] = p + threshold;
    } else {
        params_arr[i] = 0.0;
    }
}
" + WebGpuBiasCorrection.Wgsl;

    /// <summary>
    /// Dropout forward and backward kernels.
    /// </summary>
    public const string DropoutSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read> mask: array<f32>;

struct DropoutParams {
    size: u32,
    scale: f32,
}
@group(0) @binding(3) var<uniform> params: DropoutParams;

@compute @workgroup_size(256)
fn dropout_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        output[idx] = input[idx] * mask[idx] * params.scale;
    }
}

@compute @workgroup_size(256)
fn dropout_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        output[idx] = input[idx] * mask[idx] * params.scale;
    }
}
";

    /// <summary>
    /// Embedding lookup and backward scatter kernels.
    /// </summary>
    public const string EmbeddingSource = @"
@group(0) @binding(0) var<storage, read> weights: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct EmbedParams {
    num_indices: u32,
    embedding_dim: u32,
}
@group(0) @binding(3) var<uniform> params: EmbedParams;

@compute @workgroup_size(256)
fn embedding_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.num_indices * params.embedding_dim;
    if (idx < total) {
        let token_idx = idx / params.embedding_dim;
        let dim_idx = idx % params.embedding_dim;
        let word_idx = bitcast<u32>(bitcast<i32>(indices[token_idx]));
        output[idx] = weights[word_idx * params.embedding_dim + dim_idx];
    }
}
";

    /// <summary>
    /// Instance normalization kernel.
    /// </summary>
    public const string InstanceNormSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

struct Params {
    batch_size: u32,
    channels: u32,
    spatial_size: u32,
    epsilon: f32,
}
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> shared_mean: f32;
var<workgroup> shared_var: f32;
var<workgroup> local_data: array<f32, 256>;

@compute @workgroup_size(256)
fn instance_norm(@builtin(global_invocation_id) gid: vec3<u32>,
                 @builtin(local_invocation_id) lid: vec3<u32>,
                 @builtin(workgroup_id) wid: vec3<u32>) {
    let instance_idx = wid.x;
    let batch = instance_idx / params.channels;
    let channel = instance_idx % params.channels;
    let local_idx = lid.x;
    let base = (batch * params.channels + channel) * params.spatial_size;

    // Compute mean
    var local_sum: f32 = 0.0;
    for (var i: u32 = local_idx; i < params.spatial_size; i = i + 256u) {
        local_sum = local_sum + input[base + i];
    }
    local_data[local_idx] = local_sum;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride];
        }
        workgroupBarrier();
    }
    if (local_idx == 0u) {
        shared_mean = local_data[0] / f32(params.spatial_size);
    }
    workgroupBarrier();

    // Compute variance
    var local_var: f32 = 0.0;
    for (var i: u32 = local_idx; i < params.spatial_size; i = i + 256u) {
        let diff = input[base + i] - shared_mean;
        local_var = local_var + diff * diff;
    }
    local_data[local_idx] = local_var;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride];
        }
        workgroupBarrier();
    }
    if (local_idx == 0u) {
        shared_var = local_data[0] / f32(params.spatial_size);
    }
    workgroupBarrier();

    // Normalize
    let inv_std = 1.0 / sqrt(shared_var + params.epsilon);
    for (var i: u32 = local_idx; i < params.spatial_size; i = i + 256u) {
        let normalized = (input[base + i] - shared_mean) * inv_std;
        output[base + i] = gamma[channel] * normalized + beta[channel];
    }
}
";

    /// <summary>
    /// RMS normalization kernel.
    /// </summary>
    public const string RMSNormSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<storage, read_write> save_rms: array<f32>;

struct Params {
    batch_size: u32,
    feature_size: u32,
    epsilon: f32,
}
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> shared_rms: f32;
var<workgroup> local_data: array<f32, 256>;

@compute @workgroup_size(256)
fn rms_norm(@builtin(global_invocation_id) gid: vec3<u32>,
            @builtin(local_invocation_id) lid: vec3<u32>,
            @builtin(workgroup_id) wid: vec3<u32>) {
    let batch_idx = wid.x;
    let local_idx = lid.x;
    let base = batch_idx * params.feature_size;

    // Compute sum of squares
    var local_sum: f32 = 0.0;
    for (var i: u32 = local_idx; i < params.feature_size; i = i + 256u) {
        let v = input[base + i];
        local_sum = local_sum + v * v;
    }
    local_data[local_idx] = local_sum;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (local_idx < stride) {
            local_data[local_idx] = local_data[local_idx] + local_data[local_idx + stride];
        }
        workgroupBarrier();
    }
    if (local_idx == 0u) {
        let rms_val = sqrt(local_data[0] / f32(params.feature_size) + params.epsilon);
        shared_rms = 1.0 / rms_val;
        save_rms[batch_idx] = rms_val;
    }
    workgroupBarrier();

    for (var i: u32 = local_idx; i < params.feature_size; i = i + 256u) {
        output[base + i] = gamma[i] * input[base + i] * shared_rms;
    }
}
";

    /// <summary>
    /// Statistics kernels: argmax, argmin along axis.
    /// </summary>
    /// <summary>
    /// #1157: row sums with a workgroup per row (sum_axis_rows) and the few-long-rows split (sum_axis_rows_split, the
    /// CUDA #1150 split). One 1-D workgroup index per row, or per (chunk, row) as row * chunks + chunk; a fixed
    /// workgroup-memory tree, so the order is deterministic.
    /// </summary>
    public const string SumAxisRowsSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    outer_size: u32,
    reduce_size: u32,
    chunks: u32,
    chunk_len: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

var<workgroup> scratch: array<f32, 256>;

fn tree_sum(lid: u32) {
    var s: u32 = 128u;
    loop {
        if (s == 0u) { break; }
        if (lid < s) { scratch[lid] = scratch[lid] + scratch[lid + s]; }
        workgroupBarrier();
        s = s >> 1u;
    }
}

@compute @workgroup_size(256)
fn sum_axis_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid3: vec3<u32>) {
    let row = wg.x;
    let lid = lid3.x;
    var sum: f32 = 0.0;
    if (row < params.outer_size) {
        let base = row * params.reduce_size;
        var i: u32 = lid;
        loop {
            if (i >= params.reduce_size) { break; }
            sum = sum + input[base + i];
            i = i + 256u;
        }
    }
    scratch[lid] = sum;
    workgroupBarrier();
    tree_sum(lid);
    if (lid == 0u && row < params.outer_size) { output[row] = scratch[0]; }
}

@compute @workgroup_size(256)
fn sum_axis_rows_split(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid3: vec3<u32>) {
    let chunk = wg.x % params.chunks;
    let row = wg.x / params.chunks;
    let lid = lid3.x;
    var sum: f32 = 0.0;
    if (row < params.outer_size) {
        let start = chunk * params.chunk_len;
        let end = min(start + params.chunk_len, params.reduce_size);
        let base = row * params.reduce_size;
        var i: u32 = start + lid;
        loop {
            if (i >= end) { break; }
            sum = sum + input[base + i];
            i = i + 256u;
        }
    }
    scratch[lid] = sum;
    workgroupBarrier();
    tree_sum(lid);
    if (lid == 0u && row < params.outer_size) { output[row * params.chunks + chunk] = scratch[0]; }
}
";

    public const string StatisticsSource = ExactFloatKernels.Wgsl + @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    outer_size: u32,
    reduce_size: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn mean_axis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.outer_size) {
        var sum: f32 = 0.0;
        for (var j: u32 = 0u; j < params.reduce_size; j = j + 1u) {
            sum = sum + input[idx * params.reduce_size + j];
        }
        output[idx] = sum / f32(params.reduce_size);
    }
}

@compute @workgroup_size(256)
fn sum_axis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.outer_size) {
        var sum: f32 = 0.0;
        for (var j: u32 = 0u; j < params.reduce_size; j = j + 1u) {
            sum = sum + input[idx * params.reduce_size + j];
        }
        output[idx] = sum;
    }
}

@compute @workgroup_size(256)
fn max_axis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.outer_size) {
        // The CPU ReduceMax scan, exact on the bits (ExactFloatKernels): from -inf (not -3.4e38), take a value only when
        // strictly greater, so the first of equal maxima is kept. A NaN anywhere in the row is the row's result.
        var max_bits: u32 = 0xFF800000u;
        for (var j: u32 = 0u; j < params.reduce_size; j = j + 1u) {
            let v = bitcast<u32>(input[idx * params.reduce_size + j]);
            if (xf_isnan(v)) {
                max_bits = v;
                break;
            }
            if (xf_gt(v, max_bits)) {
                max_bits = v;
            }
        }
        output[idx] = bitcast<f32>(max_bits);
    }
}

// The CPU arg-extremum scans, exact on the bits: start at the first element and move only on a strictly better value,
// so the first of equal extrema wins, a later NaN is skipped and a leading NaN is kept.
@compute @workgroup_size(256)
fn argmax_axis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.outer_size && params.reduce_size > 0u) {
        var max_bits: u32 = bitcast<u32>(input[idx * params.reduce_size]);
        var max_idx: u32 = 0u;
        for (var j: u32 = 1u; j < params.reduce_size; j = j + 1u) {
            let v = bitcast<u32>(input[idx * params.reduce_size + j]);
            if (xf_gt(v, max_bits)) {
                max_bits = v;
                max_idx = j;
            }
        }
        output[idx] = f32(max_idx);
    }
}

@compute @workgroup_size(256)
fn argmin_axis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.outer_size && params.reduce_size > 0u) {
        var min_bits: u32 = bitcast<u32>(input[idx * params.reduce_size]);
        var min_idx: u32 = 0u;
        for (var j: u32 = 1u; j < params.reduce_size; j = j + 1u) {
            let v = bitcast<u32>(input[idx * params.reduce_size + j]);
            if (xf_lt(v, min_bits)) {
                min_bits = v;
                min_idx = j;
            }
        }
        output[idx] = f32(min_idx);
    }
}
";

    /// <summary>
    /// Broadcast multiply operations.
    /// </summary>
    public const string BroadcastSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct Params {
    outer_size: u32,
    inner_size: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn broadcast_mul_last(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.outer_size * params.inner_size;
    if (idx < total) {
        C[idx] = A[idx] * B[idx % params.inner_size];
    }
}

@compute @workgroup_size(256)
fn broadcast_mul_first(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.outer_size * params.inner_size;
    if (idx < total) {
        C[idx] = A[idx] * B[idx / params.inner_size];
    }
}
";

    /// <summary>
    /// Gradient clipping kernels.
    /// </summary>
    public const string GradientClipSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;

struct ClipParams {
    size: u32,
    clip_value: f32,
    norm: f32,
    max_norm: f32,
}
@group(0) @binding(2) var<uniform> params: ClipParams;

@compute @workgroup_size(256)
fn clip_by_value(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        B[idx] = clamp(A[idx], -params.clip_value, params.clip_value);
    }
}

@compute @workgroup_size(256)
fn clip_by_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        if (params.norm > params.max_norm) {
            B[idx] = A[idx] * (params.max_norm / params.norm);
        } else {
            B[idx] = A[idx];
        }
    }
}
";

    /// <summary>
    /// Scatter add and gather kernels.
    /// </summary>
    public const string ScatterGatherSource = @"
@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct Params {
    num_indices: u32,
    feature_size: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.num_indices * params.feature_size;
    if (idx < total) {
        let token_idx = idx / params.feature_size;
        let feat_idx = idx % params.feature_size;
        let src_idx = bitcast<u32>(bitcast<i32>(indices[token_idx]));
        output[idx] = source[src_idx * params.feature_size + feat_idx];
    }
}
";

    /// <summary>
    /// Conv2D backward pass kernels.
    /// </summary>
    public const string Conv2DBackwardSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> kernel: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

struct ConvParams {
    batch_size: u32,
    in_channels: u32,
    out_channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dilation_h: u32,
    dilation_w: u32,
}
@group(0) @binding(3) var<uniform> params: ConvParams;

@compute @workgroup_size(8, 8, 1)
fn conv2d_backward_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let in_x = gid.x;
    let in_y = gid.y;
    let ic = gid.z % params.in_channels;
    let batch = gid.z / params.in_channels;

    if (in_x >= params.in_width || in_y >= params.in_height || batch >= params.batch_size) {
        return;
    }

    var acc: f32 = 0.0;
    for (var oc: u32 = 0u; oc < params.out_channels; oc = oc + 1u) {
        for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
            for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
                let out_y_check = i32(in_y) + i32(params.pad_h) - i32(ky * params.dilation_h);
                let out_x_check = i32(in_x) + i32(params.pad_w) - i32(kx * params.dilation_w);
                if (out_y_check >= 0 && out_x_check >= 0 &&
                    out_y_check % i32(params.stride_h) == 0 && out_x_check % i32(params.stride_w) == 0) {
                    let out_y = u32(out_y_check) / params.stride_h;
                    let out_x = u32(out_x_check) / params.stride_w;
                    if (out_y < params.out_height && out_x < params.out_width) {
                        let go_idx = batch * params.out_channels * params.out_height * params.out_width
                                   + oc * params.out_height * params.out_width
                                   + out_y * params.out_width + out_x;
                        let k_idx = oc * params.in_channels * params.kernel_height * params.kernel_width
                                  + ic * params.kernel_height * params.kernel_width
                                  + ky * params.kernel_width + kx;
                        acc = acc + grad_output[go_idx] * kernel[k_idx];
                    }
                }
            }
        }
    }

    let gi_idx = batch * params.in_channels * params.in_height * params.in_width
               + ic * params.in_height * params.in_width
               + in_y * params.in_width + in_x;
    grad_input[gi_idx] = acc;
}
";

    /// <summary>
    /// Conv2D backward kernel weight gradient.
    /// </summary>
    public const string Conv2DBackwardKernelSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_kernel: array<f32>;

struct ConvParams {
    batch_size: u32,
    in_channels: u32,
    out_channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dilation_h: u32,
    dilation_w: u32,
}
@group(0) @binding(3) var<uniform> params: ConvParams;

@compute @workgroup_size(256)
fn conv2d_backward_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.out_channels * params.in_channels * params.kernel_height * params.kernel_width;
    if (idx >= total) { return; }

    let kw = idx % params.kernel_width;
    let kh = (idx / params.kernel_width) % params.kernel_height;
    let ic = (idx / (params.kernel_width * params.kernel_height)) % params.in_channels;
    let oc = idx / (params.kernel_width * params.kernel_height * params.in_channels);

    var acc: f32 = 0.0;
    for (var n: u32 = 0u; n < params.batch_size; n = n + 1u) {
        for (var oh: u32 = 0u; oh < params.out_height; oh = oh + 1u) {
            for (var ow: u32 = 0u; ow < params.out_width; ow = ow + 1u) {
                let ih = i32(oh * params.stride_h + kh * params.dilation_h) - i32(params.pad_h);
                let iw = i32(ow * params.stride_w + kw * params.dilation_w) - i32(params.pad_w);
                if (ih >= 0 && ih < i32(params.in_height) && iw >= 0 && iw < i32(params.in_width)) {
                    let in_idx = n * params.in_channels * params.in_height * params.in_width
                               + ic * params.in_height * params.in_width
                               + u32(ih) * params.in_width + u32(iw);
                    let go_idx = n * params.out_channels * params.out_height * params.out_width
                               + oc * params.out_height * params.out_width
                               + oh * params.out_width + ow;
                    acc = acc + input[in_idx] * grad_output[go_idx];
                }
            }
        }
    }
    grad_kernel[idx] = acc;
}
";

    /// <summary>
    /// Pool backward pass kernels.
    /// </summary>
    public const string PoolBackwardSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

struct PoolParams {
    batch_size: u32,
    channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
}
@group(0) @binding(3) var<uniform> params: PoolParams;

@compute @workgroup_size(8, 8, 1)
fn avg_pool2d_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let in_x = gid.x;
    let in_y = gid.y;
    let c = gid.z % params.channels;
    let batch = gid.z / params.channels;

    if (in_x >= params.in_width || in_y >= params.in_height || batch >= params.batch_size) {
        return;
    }

    var acc: f32 = 0.0;
    for (var oh: u32 = 0u; oh < params.out_height; oh = oh + 1u) {
        for (var ow: u32 = 0u; ow < params.out_width; ow = ow + 1u) {
            let in_y_start = oh * params.stride_h;
            let in_x_start = ow * params.stride_w;
            if (in_y >= in_y_start && in_y < in_y_start + params.kernel_height &&
                in_x >= in_x_start && in_x < in_x_start + params.kernel_width) {
                let pool_size = f32(params.kernel_height * params.kernel_width);
                let go_idx = batch * params.channels * params.out_height * params.out_width
                           + c * params.out_height * params.out_width
                           + oh * params.out_width + ow;
                acc = acc + grad_output[go_idx] / pool_size;
            }
        }
    }

    let gi_idx = batch * params.channels * params.in_height * params.in_width
               + c * params.in_height * params.in_width
               + in_y * params.in_width + in_x;
    grad_input[gi_idx] = acc;
}

@compute @workgroup_size(8, 8, 1)
fn max_pool2d_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_x = gid.x;
    let out_y = gid.y;
    let c = gid.z % params.channels;
    let batch = gid.z / params.channels;

    if (out_x >= params.out_width || out_y >= params.out_height || batch >= params.batch_size) {
        return;
    }

    // Find the max input position for this output position
    var max_val: f32 = -3.402823e+38;
    var max_ih: u32 = 0u;
    var max_iw: u32 = 0u;

    for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
        for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
            let in_y = i32(out_y * params.stride_h + ky) - i32(params.pad_h);
            let in_x = i32(out_x * params.stride_w + kx) - i32(params.pad_w);
            if (in_y >= 0 && in_y < i32(params.in_height) && in_x >= 0 && in_x < i32(params.in_width)) {
                let in_idx = batch * params.channels * params.in_height * params.in_width
                           + c * params.in_height * params.in_width
                           + u32(in_y) * params.in_width + u32(in_x);
                if (input[in_idx] > max_val) {
                    max_val = input[in_idx];
                    max_ih = u32(in_y);
                    max_iw = u32(in_x);
                }
            }
        }
    }

    // Route gradient to the max position (atomic add not available, use direct write)
    let go_idx = batch * params.channels * params.out_height * params.out_width
               + c * params.out_height * params.out_width
               + out_y * params.out_width + out_x;
    let gi_idx = batch * params.channels * params.in_height * params.in_width
               + c * params.in_height * params.in_width
               + max_ih * params.in_width + max_iw;
    // Note: This has race conditions if multiple output positions map to the same max input.
    // For production, an atomic add or a different approach would be needed.
    grad_input[gi_idx] = grad_input[gi_idx] + grad_output[go_idx];
}
";

    /// <summary>
    /// Depthwise convolution 2D kernel (each channel processed independently).
    /// </summary>
    public const string DepthwiseConv2DSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> kernel: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct ConvParams {
    batch_size: u32,
    channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
}
@group(0) @binding(3) var<uniform> params: ConvParams;

@compute @workgroup_size(8, 8, 1)
fn depthwise_conv2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_x = gid.x;
    let out_y = gid.y;
    let c = gid.z % params.channels;
    let batch = gid.z / params.channels;
    if (out_x >= params.out_width || out_y >= params.out_height || batch >= params.batch_size) { return; }
    var acc: f32 = 0.0;
    for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
        for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
            let in_y = i32(out_y * params.stride_h + ky) - i32(params.pad_h);
            let in_x = i32(out_x * params.stride_w + kx) - i32(params.pad_w);
            if (in_y >= 0 && in_y < i32(params.in_height) && in_x >= 0 && in_x < i32(params.in_width)) {
                let in_idx = batch * params.channels * params.in_height * params.in_width
                           + c * params.in_height * params.in_width + u32(in_y) * params.in_width + u32(in_x);
                let k_idx = c * params.kernel_height * params.kernel_width + ky * params.kernel_width + kx;
                acc = acc + input[in_idx] * kernel[k_idx];
            }
        }
    }
    let out_idx = batch * params.channels * params.out_height * params.out_width
                + c * params.out_height * params.out_width + out_y * params.out_width + out_x;
    output[out_idx] = acc;
}
";

    /// <summary>
    /// Transposed convolution 2D kernel.
    /// </summary>
    public const string ConvTranspose2DSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> kernel: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct ConvParams {
    batch_size: u32,
    in_channels: u32,
    out_channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dilation_h: u32,
    dilation_w: u32,
}
@group(0) @binding(3) var<uniform> params: ConvParams;

@compute @workgroup_size(8, 8, 1)
fn conv_transpose2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_x = gid.x;
    let out_y = gid.y;
    let oc = gid.z % params.out_channels;
    let batch = gid.z / params.out_channels;
    if (out_x >= params.out_width || out_y >= params.out_height || batch >= params.batch_size) { return; }
    var acc: f32 = 0.0;
    for (var ic: u32 = 0u; ic < params.in_channels; ic = ic + 1u) {
        for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
            for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
                let in_y_check = i32(out_y) + i32(params.pad_h) - i32(ky);
                let in_x_check = i32(out_x) + i32(params.pad_w) - i32(kx);
                if (in_y_check >= 0 && in_x_check >= 0 &&
                    in_y_check % i32(params.stride_h) == 0 && in_x_check % i32(params.stride_w) == 0) {
                    let in_y = u32(in_y_check) / params.stride_h;
                    let in_x = u32(in_x_check) / params.stride_w;
                    if (in_y < params.in_height && in_x < params.in_width) {
                        let in_idx = batch * params.in_channels * params.in_height * params.in_width
                                   + ic * params.in_height * params.in_width + in_y * params.in_width + in_x;
                        let k_idx = ic * params.out_channels * params.kernel_height * params.kernel_width
                                  + oc * params.kernel_height * params.kernel_width + ky * params.kernel_width + kx;
                        acc = acc + input[in_idx] * kernel[k_idx];
                    }
                }
            }
        }
    }
    let out_idx = batch * params.out_channels * params.out_height * params.out_width
                + oc * params.out_height * params.out_width + out_y * params.out_width + out_x;
    output[out_idx] = acc;
}
";

    /// <summary>
    /// Max pool 2D with indices, adaptive avg pool, and global pool backward kernels.
    /// </summary>
    public const string PoolExtendedSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read_write> indices_out: array<f32>;

struct PoolParams {
    batch_size: u32,
    channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
}
@group(0) @binding(3) var<uniform> params: PoolParams;

@compute @workgroup_size(8, 8, 1)
fn max_pool2d_with_indices(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_x = gid.x;
    let out_y = gid.y;
    let c = gid.z % params.channels;
    let batch = gid.z / params.channels;
    if (out_x >= params.out_width || out_y >= params.out_height || batch >= params.batch_size) { return; }
    var max_val: f32 = -3.402823e+38;
    var max_idx: u32 = 0u;
    for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
        for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
            let in_y = i32(out_y * params.stride_h + ky) - i32(params.pad_h);
            let in_x = i32(out_x * params.stride_w + kx) - i32(params.pad_w);
            if (in_y >= 0 && in_y < i32(params.in_height) && in_x >= 0 && in_x < i32(params.in_width)) {
                let in_idx = batch * params.channels * params.in_height * params.in_width
                           + c * params.in_height * params.in_width + u32(in_y) * params.in_width + u32(in_x);
                if (input[in_idx] > max_val) {
                    max_val = input[in_idx];
                    max_idx = u32(in_y) * params.in_width + u32(in_x);
                }
            }
        }
    }
    let out_idx = batch * params.channels * params.out_height * params.out_width
                + c * params.out_height * params.out_width + out_y * params.out_width + out_x;
    output[out_idx] = max_val;
    indices_out[out_idx] = bitcast<f32>(i32(max_idx));
}
";

    /// <summary>
    /// Max pool 2D backward using saved indices.
    /// </summary>
    public const string MaxPool2DBackwardIndicesSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

struct PoolParams {
    batch_size: u32,
    channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
}
@group(0) @binding(3) var<uniform> params: PoolParams;

@compute @workgroup_size(256)
fn max_pool2d_backward_indices(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.channels * params.out_height * params.out_width;
    if (idx >= total) { return; }
    let ow = idx % params.out_width;
    let oh = (idx / params.out_width) % params.out_height;
    let c = (idx / (params.out_width * params.out_height)) % params.channels;
    let n = idx / (params.out_width * params.out_height * params.channels);
    let spatial = params.in_height * params.in_width;
    let max_pos = bitcast<u32>(bitcast<i32>(indices[idx]));
    let gi_idx = n * params.channels * spatial + c * spatial + max_pos;
    // Note: potential race condition if multiple outputs map to same input, but acceptable for gradient accumulation
    grad_input[gi_idx] = grad_input[gi_idx] + grad_output[idx];
}
";

    /// <summary>
    /// Global avg pool backward, global max pool with indices/backward, adaptive avg pool kernels.
    /// </summary>
    public const string GlobalPoolSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    outer_size: u32,
    spatial_size: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn global_avg_pool_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.outer_size * params.spatial_size;
    if (idx >= total) { return; }
    let outer = idx / params.spatial_size;
    let inv_spatial = 1.0 / f32(params.spatial_size);
    output[idx] = input[outer] * inv_spatial;
}

@compute @workgroup_size(256)
fn global_max_pool_with_indices(@builtin(global_invocation_id) gid: vec3<u32>) {
    let outer = gid.x;
    if (outer >= params.outer_size) { return; }
    let base = outer * params.spatial_size;
    var max_val: f32 = -3.402823e+38;
    var max_idx: u32 = 0u;
    for (var i: u32 = 0u; i < params.spatial_size; i = i + 1u) {
        if (input[base + i] > max_val) {
            max_val = input[base + i];
            max_idx = i;
        }
    }
    output[outer * 2u] = max_val;
    output[outer * 2u + 1u] = bitcast<f32>(i32(max_idx));
}

@compute @workgroup_size(256)
fn global_max_pool_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.outer_size * params.spatial_size;
    if (idx >= total) { return; }
    let outer = idx / params.spatial_size;
    let inner = idx % params.spatial_size;
    let max_idx = bitcast<u32>(bitcast<i32>(input[outer * 2u + 1u]));
    if (inner == max_idx) {
        output[idx] = input[outer * 2u];
    } else {
        output[idx] = 0.0;
    }
}
";

    /// <summary>
    /// Normalization backward kernels: BatchNorm, LayerNorm, InstanceNorm, GroupNorm, RMSNorm.
    /// Uses 3 storage buffers: grad_output, input_or_cache, grad_input + uniform params.
    /// </summary>
    public const string NormBackwardSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> saved_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

struct NormParams {
    outer_size: u32,
    feature_size: u32,
    epsilon: f32,
    _pad: f32,
}
@group(0) @binding(3) var<uniform> params: NormParams;

@compute @workgroup_size(256)
fn layer_norm_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.outer_size * params.feature_size;
    if (idx >= total) { return; }
    let n = idx / params.feature_size;
    let f = idx % params.feature_size;
    let base = n * params.feature_size;
    let N = f32(params.feature_size);
    // Compute mean and var from saved_data (which is the original input)
    var mean: f32 = 0.0;
    for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
        mean = mean + saved_data[base + i];
    }
    mean = mean / N;
    var variance: f32 = 0.0;
    for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
        let d = saved_data[base + i] - mean;
        variance = variance + d * d;
    }
    variance = variance / N;
    let inv_std = 1.0 / sqrt(variance + params.epsilon);
    // Compute grad sums for this sample
    var grad_mean: f32 = 0.0;
    var grad_var: f32 = 0.0;
    for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
        let go = grad_output[base + i];
        grad_mean = grad_mean + go;
        grad_var = grad_var + go * (saved_data[base + i] - mean);
    }
    let x_hat = (saved_data[idx] - mean) * inv_std;
    grad_input[idx] = inv_std * (grad_output[idx] - (grad_mean + x_hat * grad_var * inv_std) / N);
}

@compute @workgroup_size(256)
fn rms_norm_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.outer_size * params.feature_size;
    if (idx >= total) { return; }
    let n = idx / params.feature_size;
    let base = n * params.feature_size;
    let N = f32(params.feature_size);
    var rms_sq: f32 = 0.0;
    for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
        rms_sq = rms_sq + saved_data[base + i] * saved_data[base + i];
    }
    let inv_rms = 1.0 / sqrt(rms_sq / N + params.epsilon);
    var dot_sum: f32 = 0.0;
    for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
        dot_sum = dot_sum + grad_output[base + i] * saved_data[base + i];
    }
    let x = saved_data[idx];
    grad_input[idx] = inv_rms * (grad_output[idx] - x * dot_sum * inv_rms * inv_rms / N);
}
";

    /// <summary>
    /// Group normalization kernel.
    /// </summary>
    public const string GroupNormSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

struct Params {
    batch_size: u32,
    num_groups: u32,
    channels: u32,
    spatial_size: u32,
    epsilon: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
}
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256)
fn group_norm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.channels * params.spatial_size;
    if (idx >= total) { return; }
    let s = idx % params.spatial_size;
    let c = (idx / params.spatial_size) % params.channels;
    let n = idx / (params.spatial_size * params.channels);
    let ch_per_group = params.channels / params.num_groups;
    let g = c / ch_per_group;
    let group_size = ch_per_group * params.spatial_size;
    let group_base = n * params.channels * params.spatial_size + g * ch_per_group * params.spatial_size;
    // Compute group mean and variance
    var mean: f32 = 0.0;
    for (var i: u32 = 0u; i < group_size; i = i + 1u) {
        mean = mean + input[group_base + i];
    }
    mean = mean / f32(group_size);
    var variance: f32 = 0.0;
    for (var i: u32 = 0u; i < group_size; i = i + 1u) {
        let d = input[group_base + i] - mean;
        variance = variance + d * d;
    }
    variance = variance / f32(group_size);
    let inv_std = 1.0 / sqrt(variance + params.epsilon);
    let normalized = (input[idx] - mean) * inv_std;
    output[idx] = gamma[c] * normalized + beta[c];
}
";

    /// <summary>
    /// Embedding backward (gather-based scatter-add).
    /// </summary>
    public const string EmbeddingBackwardSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_embedding: array<f32>;

struct Params {
    num_indices: u32,
    embedding_dim: u32,
    vocab_size: u32,
    _pad: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn embedding_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.vocab_size * params.embedding_dim;
    if (idx >= total) { return; }
    let word = idx / params.embedding_dim;
    let dim = idx % params.embedding_dim;
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < params.num_indices; i = i + 1u) {
        let token_word = bitcast<u32>(bitcast<i32>(indices[i]));
        if (token_word == word) {
            acc = acc + grad_output[i * params.embedding_dim + dim];
        }
    }
    grad_embedding[idx] = acc;
}
";

    /// <summary>
    /// Where (conditional select), NotEqualScalar, VarAxis kernels.
    /// </summary>
    public const string ConditionalSource = ExactFloatKernels.Wgsl + @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct Params {
    size: u32,
    scalar: f32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn where_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        // A=condition, B=trueVals, C already has falseVals or we write based on condition
        // The CPU where: the condition is true when it is not +0 or -0 (a negative or NaN condition is true; > 0.5 made a
        // negative or fractional condition false), tested on the bits; the operand passes through bit for bit.
        C[idx] = bitcast<f32>(select(bitcast<u32>(C[idx]), bitcast<u32>(B[idx]), xf_truthy(bitcast<u32>(A[idx]))));
    }
}

@compute @workgroup_size(256)
fn not_equal_scalar(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let ab = bitcast<u32>(A[idx]);
        let bb = bitcast<u32>(params.scalar);
        let aa = ab & 0x7fffffffu;
        let ba = bb & 0x7fffffffu;
        let equal = aa <= 0x7f800000u && ba <= 0x7f800000u
            && (ab == bb || ((aa | ba) == 0u));
        C[idx] = select(1.0, 0.0, equal);
    }
}
";

    /// <summary>
    /// VarAxis and extended statistics kernels.
    /// </summary>
    public const string VarAxisSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    outer_size: u32,
    reduce_size: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn var_axis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let outer = gid.x;
    if (outer >= params.outer_size) { return; }
    let base = outer * params.reduce_size;
    let N = f32(params.reduce_size);
    var mean: f32 = 0.0;
    for (var i: u32 = 0u; i < params.reduce_size; i = i + 1u) {
        mean = mean + input[base + i];
    }
    mean = mean / N;
    var variance: f32 = 0.0;
    for (var i: u32 = 0u; i < params.reduce_size; i = i + 1u) {
        let d = input[base + i] - mean;
        variance = variance + d * d;
    }
    output[outer] = variance / N;
}
";

    /// <summary>
    /// Nearest neighbor upsample 2D and backward kernels.
    /// </summary>
    public const string UpsampleSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    batch_channels: u32,
    in_height: u32,
    in_width: u32,
    scale_h: u32,
    scale_w: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn nearest_upsample2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let out_h = params.in_height * params.scale_h;
    let out_w = params.in_width * params.scale_w;
    let total = params.batch_channels * out_h * out_w;
    if (idx >= total) { return; }
    let ow = idx % out_w;
    let oh = (idx / out_w) % out_h;
    let bc = idx / (out_w * out_h);
    let ih = oh / params.scale_h;
    let iw = ow / params.scale_w;
    output[idx] = input[bc * params.in_height * params.in_width + ih * params.in_width + iw];
}

@compute @workgroup_size(256)
fn nearest_upsample2d_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_channels * params.in_height * params.in_width;
    if (idx >= total) { return; }
    let iw = idx % params.in_width;
    let ih = (idx / params.in_width) % params.in_height;
    let bc = idx / (params.in_width * params.in_height);
    let out_w = params.in_width * params.scale_w;
    let out_h = params.in_height * params.scale_h;
    var acc: f32 = 0.0;
    for (var sh: u32 = 0u; sh < params.scale_h; sh = sh + 1u) {
        for (var sw: u32 = 0u; sw < params.scale_w; sw = sw + 1u) {
            let oh = ih * params.scale_h + sh;
            let ow = iw * params.scale_w + sw;
            acc = acc + input[bc * out_h * out_w + oh * out_w + ow];
        }
    }
    output[idx] = acc;
}
";

    /// <summary>
    /// Batched transpose and permute kernels.
    /// </summary>
    public const string BatchedTransposeSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Params {
    batch_size: u32,
    rows: u32,
    cols: u32,
    _pad: u32,
}
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn batched_transpose(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let mat_size = params.rows * params.cols;
    let total = params.batch_size * mat_size;
    if (idx >= total) { return; }
    let b = idx / mat_size;
    let local_idx = idx % mat_size;
    let r = local_idx / params.cols;
    let c = local_idx % params.cols;
    let out_idx = b * mat_size + c * params.rows + r;
    output[out_idx] = input[idx];
}

@compute @workgroup_size(256)
fn copy_2d_strided(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.rows * params.cols;
    if (idx >= total) { return; }
    let r = idx / params.cols;
    let c = idx % params.cols;
    // batch_size repurposed as src_stride, _pad as dst_stride
    let src_idx = r * params.batch_size + c;
    let dst_idx = r * params._pad + c;
    output[dst_idx] = input[src_idx];
}
";

    /// <summary>
    /// Cross-entropy loss and backward kernels.
    /// </summary>
    public const string CrossEntropySource = @"
@group(0) @binding(0) var<storage, read> predictions: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct Params {
    batch_size: u32,
    num_classes: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn cross_entropy_loss(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.batch_size) { return; }
    let base = b * params.num_classes;
    // Stable softmax then cross-entropy
    var max_val: f32 = -3.402823e+38;
    for (var c: u32 = 0u; c < params.num_classes; c = c + 1u) {
        max_val = max(max_val, predictions[base + c]);
    }
    var sum_exp: f32 = 0.0;
    for (var c: u32 = 0u; c < params.num_classes; c = c + 1u) {
        sum_exp = sum_exp + exp(predictions[base + c] - max_val);
    }
    let log_sum = log(sum_exp) + max_val;
    var loss: f32 = 0.0;
    for (var c: u32 = 0u; c < params.num_classes; c = c + 1u) {
        loss = loss - targets[base + c] * (predictions[base + c] - log_sum);
    }
    output[b] = loss;
}

@compute @workgroup_size(256)
fn cross_entropy_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.num_classes;
    if (idx >= total) { return; }
    let b = idx / params.num_classes;
    let c = idx % params.num_classes;
    let base = b * params.num_classes;
    // Softmax of predictions
    var max_val: f32 = -3.402823e+38;
    for (var i: u32 = 0u; i < params.num_classes; i = i + 1u) {
        max_val = max(max_val, predictions[base + i]);
    }
    var sum_exp: f32 = 0.0;
    for (var i: u32 = 0u; i < params.num_classes; i = i + 1u) {
        sum_exp = sum_exp + exp(predictions[base + i] - max_val);
    }
    let softmax_val = exp(predictions[idx] - max_val) / sum_exp;
    let inv_batch = 1.0 / f32(params.batch_size);
    output[idx] = (softmax_val - targets[idx]) * inv_batch;
}
";

    /// <summary>
    /// Scatter-add and gather operations.
    /// </summary>
    public const string ScatterGatherExtSource = @"
@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<f32>;
@group(0) @binding(2) var<storage, read_write> destination: array<f32>;

struct Params {
    num_indices: u32,
    inner_size: u32,
    dest_outer: u32,
    _pad: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn scatter_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Gather pattern: for each destination element, scan source for matching indices
    let idx = gid.x;
    let total = params.dest_outer * params.inner_size;
    if (idx >= total) { return; }
    let dest_row = idx / params.inner_size;
    let col = idx % params.inner_size;
    var acc: f32 = destination[idx];
    for (var i: u32 = 0u; i < params.num_indices; i = i + 1u) {
        let src_row = bitcast<u32>(bitcast<i32>(indices[i]));
        if (src_row == dest_row) {
            acc = acc + source[i * params.inner_size + col];
        }
    }
    destination[idx] = acc;
}

@compute @workgroup_size(256)
fn gather_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.num_indices * params.inner_size;
    if (idx >= total) { return; }
    let i = idx / params.inner_size;
    let col = idx % params.inner_size;
    let src_row_i = bitcast<i32>(indices[i]);
    if (src_row_i < 0) {
        destination[idx] = 0.0;
        return;
    }
    let src_idx = u32(src_row_i) * params.inner_size + col;
    if (src_idx >= arrayLength(&source)) {
        destination[idx] = 0.0;
        return;
    }
    destination[idx] = source[src_idx];
}
";

    public const string ScatterMeanSource = @"
@group(0) @binding(0) var<storage, read> scatter_source: array<f32>;
@group(0) @binding(1) var<storage, read> scatter_indices: array<f32>;
@group(0) @binding(2) var<storage, read_write> scatter_output: array<f32>;
@group(0) @binding(3) var<storage, read_write> scatter_counts: array<f32>;
struct ScatterMeanParams { source_size: u32, output_size: u32, feature_size: u32, _pad: u32 }
@group(0) @binding(4) var<uniform> scatter_params: ScatterMeanParams;

@compute @workgroup_size(256)
fn scatter_mean_deterministic(@builtin(global_invocation_id) gid: vec3<u32>) {
    let flat = gid.x;
    let total = scatter_params.output_size * scatter_params.feature_size;
    if (flat >= total) { return; }
    let destination_row = flat / scatter_params.feature_size;
    let column = flat % scatter_params.feature_size;
    var sum = 0.0;
    var count = 0u;
    for (var source_row = 0u; source_row < scatter_params.source_size; source_row = source_row + 1u) {
        let destination = bitcast<i32>(scatter_indices[source_row]);
        if (destination >= 0 && u32(destination) == destination_row) {
            sum = sum + scatter_source[source_row * scatter_params.feature_size + column];
            count = count + 1u;
        }
    }
    var mean = 0.0;
    if (count != 0u) { mean = sum / f32(count); }
    scatter_output[flat] = mean;
    if (column == 0u) { scatter_counts[destination_row] = f32(count); }
}
";

    /// <summary>
    /// LARS, LAMB, and FTRL optimizer kernels.
    /// LARS/LAMB use a two-pass approach: first compute norms, then update.
    /// The update pass receives pre-computed trust ratio as a uniform parameter.
    /// </summary>
    public const string LarsLambFtrlSource = @"
@group(0) @binding(0) var<storage, read_write> params_arr: array<f32>;
@group(0) @binding(1) var<storage, read> gradients: array<f32>;
@group(0) @binding(2) var<storage, read_write> state1: array<f32>;
@group(0) @binding(3) var<storage, read_write> state2: array<f32>;

struct OptimizerParams {
    size: u32,
    lr: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    t: u32,
    extra: f32,
}
@group(0) @binding(4) var<uniform> opt_params: OptimizerParams;

@compute @workgroup_size(256)
fn lamb_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        // extra = pre-computed ratio = param_norm / update_norm
        let ratio = opt_params.extra;
        let step = f32(opt_params.t);
        let bc1 = wgsl_bias_correction(opt_params.beta1, step);
        let bc2 = wgsl_bias_correction(opt_params.beta2, step);
        let grad = gradients[idx];
        state1[idx] = opt_params.beta1 * state1[idx] + (1.0 - opt_params.beta1) * grad;
        state2[idx] = opt_params.beta2 * state2[idx] + (1.0 - opt_params.beta2) * grad * grad;
        let update = (state1[idx] / bc1) / (sqrt(state2[idx] / bc2) + opt_params.epsilon) + opt_params.weight_decay * params_arr[idx];
        params_arr[idx] = params_arr[idx] - opt_params.lr * ratio * update;
    }
}

@compute @workgroup_size(256)
fn ftrl_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < opt_params.size) {
        let grad = gradients[idx];
        // state1 = z, state2 = n, beta1 = l1_reg, beta2 = l2_reg, extra = beta_param
        let sigma = (sqrt(state2[idx] + grad * grad) - sqrt(state2[idx])) / opt_params.lr;
        state1[idx] = state1[idx] + grad - sigma * params_arr[idx];
        state2[idx] = state2[idx] + grad * grad;
        if (abs(state1[idx]) <= opt_params.beta1) {
            params_arr[idx] = 0.0;
        } else {
            let sign_z = select(-1.0, 1.0, state1[idx] > 0.0);
            params_arr[idx] = -(state1[idx] - sign_z * opt_params.beta1) /
                (opt_params.beta2 + (opt_params.extra + sqrt(state2[idx])) / opt_params.lr);
        }
    }
}
" + WebGpuBiasCorrection.Wgsl;

    /// <summary>
    /// Scaled dot-product attention kernel.
    /// </summary>
    public const string AttentionSource = @"
@group(0) @binding(0) var<storage, read> query: array<f32>;
@group(0) @binding(1) var<storage, read> key: array<f32>;
@group(0) @binding(2) var<storage, read> value: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read> attention_bias: array<f32>;
@group(0) @binding(5) var<storage, read_write> attention_weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> softmax_stats: array<f32>;

struct AttentionForwardParams {
    batch_size: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    seq_q: u32,
    seq_k: u32,
    head_dim: u32,
    queries_per_kv: u32,
    is_causal: u32,
    scale: f32,
    has_bias: u32,
    bias_batch_stride: u32,
    store_weights: u32,
    store_stats: u32,
    boolean_mask_mode: u32,
    softcap: f32,
    causal_offset: i32,
    drop_threshold: u32,
    drop_seed_lo: u32,
    drop_seed_hi: u32,
    drop_keep_scale: f32,
}
@group(0) @binding(7) var<uniform> attention_params: AttentionForwardParams;

// Fused attention dropout (AiDotNet.Tensors.Engines.Autodiff.AttentionDropoutMask), the hash every backend carries:
// weight (row, col) of slice b * heads + head is kept when it reaches drop_threshold (rate * 2^32). The multiplier
// is drop_keep_scale when kept, 0 when dropped, exactly 1 with dropout off.
fn attn_drop_mix_fwd(v: u32) -> u32 {
    var x = v;
    x = x ^ (x >> 16u); x = x * 0x85EBCA6Bu; x = x ^ (x >> 13u); x = x * 0xC2B2AE35u; x = x ^ (x >> 16u);
    return x;
}
fn attn_drop_factor_fwd(slice: u32, row: u32, col: u32) -> f32 {
    if (attention_params.drop_threshold == 0u) { return 1.0; }
    var h = attention_params.drop_seed_lo ^ attn_drop_mix_fwd(attention_params.drop_seed_hi + slice * 0x9E3779B1u);
    h = attn_drop_mix_fwd(h ^ (row * 0x85EBCA77u));
    h = attn_drop_mix_fwd(h ^ (col * 0xC2B2AE3Du));
    return select(0.0, attention_params.drop_keep_scale, h >= attention_params.drop_threshold);
}
// Range-safe arithmetic for the dropout path (dropout ON only; dropout off keeps the plain expressions). WGSL does not
// guarantee Inf or NaN, so every intermediate is finite by construction and nothing tests for them. Values that can
// leave f32 range are carried as (mantissa, i32 exponent); powers of two and operand shifts act on the exponent bits
// (exact), the exponent clamped to [-126, 127] where a constant is built. An operand is shifted only once it reaches
// 2^(cap+1), so ordinary values take the plain arithmetic.
fn rs_pow2_fwd(k: i32) -> f32 { return bitcast<f32>(u32(clamp(k, -126, 127) + 127) << 23u); }
fn rs_exp_fwd(x: f32) -> i32 { return i32((bitcast<u32>(x) >> 23u) & 0xFFu) - 127; }
fn rs_mant_fwd(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    if (((b >> 23u) & 0xFFu) == 0u) { return x; }
    return bitcast<f32>((b & 0x807FFFFFu) | 0x3F000000u);
}
fn rs_mexp_fwd(x: f32) -> i32 {
    let e = (bitcast<u32>(x) >> 23u) & 0xFFu;
    if (e == 0u) { return 0; }
    return i32(e) - 126;
}
// x * 2^k on the exponent bits when x and the result are normal, otherwise by multiplication in steps.
fn rs_scale_fwd(x0: f32, k0: i32) -> f32 {
    let b = bitcast<u32>(x0);
    let e = i32((b >> 23u) & 0xFFu);
    let ne = e + k0;
    if (e != 0 && e != 255 && ne >= 1 && ne <= 254) { return bitcast<f32>((b & 0x807FFFFFu) | (u32(ne) << 23u)); }
    var x = x0;
    var k = clamp(k0, -320, 320);
    for (var i: i32 = 0; i < 3 && k > 127; i = i + 1) { x = x * rs_pow2_fwd(127); k = k - 127; }
    for (var i: i32 = 0; i < 3 && k < -126; i = i + 1) { x = x * rs_pow2_fwd(-126); k = k + 126; }
    return x * rs_pow2_fwd(k);
}
// x * 2^-a for a >= 0 on the exponent bits (a result below the normal range flushes to a signed zero).
fn rs_down_fwd(x: f32, a: i32) -> f32 {
    let b = bitcast<u32>(x);
    if (a <= 0) { return x; }
    if (i32((b >> 23u) & 0xFFu) - a >= 1) { return bitcast<f32>(b - (u32(a) << 23u)); }
    return bitcast<f32>(b & 0x80000000u);
}
fn rs_ceil_log2_fwd(n: u32) -> i32 {
    var s: i32 = 0;
    loop { if (s >= 31 || (1u << u32(s)) >= n) { break; } s = s + 1; }
    return s;
}
// The dropout forward's output from the 2^-s-scaled mean m (|m| <= max|V| / 2): (m 2^s) keep scale when clearly in
// range; otherwise decided with finite comparisons against limit = FLT_MAX / (2^s keep scale) and the error bound
// gamma_s = gamma * sum w |v| 2^-s, gamma = (2 n + 512) 2^-23 covering n-term summation plus exp and divide error:
// beyond the band the genuinely overflowing product, inside it +-FLT_MAX.
fn rs_drop_out_fwd(m: f32, s: i32, limit: f32, gamma_s: f32) -> f32 {
    let am = abs(m);
    if (am <= limit * (1.0 - 9.5367431640625e-07) || am - gamma_s > limit) {
        return (m * rs_pow2_fwd(s)) * attention_params.drop_keep_scale;
    }
    return select(bitcast<f32>(0x7F7FFFFFu), bitcast<f32>(0xFF7FFFFFu), m < 0.0);
}

fn attention_forward_excluded(b: u32, q_head: u32, q_pos: u32, k_pos: u32) -> bool {
    // Causal: query q_pos sees keys up to q_pos + causal_offset. SDPA/GQA pass the KV-cache offset seq_k - seq_q
    // (bottom-right: a decode step attends to the whole cached prefix); FlashAttention passes 0 (top-left), as the
    // CPU and CUDA/OpenCL do. Signed, so with seq_q > seq_k the first rows see no key (the u32 difference wrapped).
    if (attention_params.is_causal != 0u && i32(k_pos) > i32(q_pos) + attention_params.causal_offset) { return true; }
    if (attention_params.boolean_mask_mode == 0u) { return false; }
    var mask_base: u32 = 0u;
    if (attention_params.boolean_mask_mode == 2u) {
        mask_base = b * attention_params.bias_batch_stride
            + q_head * attention_params.seq_q * attention_params.seq_k;
    }
    return attention_bias[mask_base + q_pos * attention_params.seq_k + k_pos] == 0.0;
}

fn attention_forward_score(b: u32, q_head: u32, kv_head: u32, q_pos: u32, k_pos: u32) -> f32 {
    if (attention_forward_excluded(b, q_head, q_pos, k_pos)) { return -3.402823e+38; }

    let q_base = ((b * attention_params.num_q_heads + q_head) * attention_params.seq_q + q_pos)
        * attention_params.head_dim;
    let k_base = ((b * attention_params.num_kv_heads + kv_head) * attention_params.seq_k + k_pos)
        * attention_params.head_dim;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < attention_params.head_dim; d = d + 1u) {
        dot = dot + query[q_base + d] * key[k_base + d];
    }

    var score = dot * attention_params.scale;
    if (attention_params.softcap > 0.0) {
        score = attention_params.softcap * tanh(score / attention_params.softcap);
    }
    if (attention_params.has_bias != 0u && attention_params.boolean_mask_mode == 0u) {
        var bias_base: u32 = 0u;
        if (attention_params.bias_batch_stride != 0u) {
            bias_base = b * attention_params.bias_batch_stride;
        }
        let bias_idx = bias_base
            + q_head * attention_params.seq_q * attention_params.seq_k
            + q_pos * attention_params.seq_k + k_pos;
        score = score + attention_bias[bias_idx];
    }
    return score;
}

@compute @workgroup_size(256)
fn attention_forward_resident(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    let total_rows = attention_params.batch_size * attention_params.num_q_heads * attention_params.seq_q;
    if (row >= total_rows) { return; }

    let q_pos = row % attention_params.seq_q;
    let q_head = (row / attention_params.seq_q) % attention_params.num_q_heads;
    let b = row / (attention_params.seq_q * attention_params.num_q_heads);
    let kv_head = q_head / attention_params.queries_per_kv;

    var max_score: f32 = -3.402823e+38;
    for (var k_pos: u32 = 0u; k_pos < attention_params.seq_k; k_pos = k_pos + 1u) {
        if (!attention_forward_excluded(b, q_head, q_pos, k_pos)) {
            max_score = max(max_score, attention_forward_score(b, q_head, kv_head, q_pos, k_pos));
        }
    }

    var sum_exp: f32 = 0.0;
    for (var k_pos: u32 = 0u; k_pos < attention_params.seq_k; k_pos = k_pos + 1u) {
        if (!attention_forward_excluded(b, q_head, q_pos, k_pos)) {
            sum_exp = sum_exp + exp(attention_forward_score(b, q_head, kv_head, q_pos, k_pos) - max_score);
        }
    }

    if (attention_params.store_stats != 0u) {
        softmax_stats[row] = max_score + log(sum_exp);
    }
    if (attention_params.store_weights != 0u) {
        let weights_base = row * attention_params.seq_k;
        for (var k_pos: u32 = 0u; k_pos < attention_params.seq_k; k_pos = k_pos + 1u) {
            var weight: f32 = 0.0;
            if (!attention_forward_excluded(b, q_head, q_pos, k_pos) && sum_exp > 0.0) {
                weight = exp(attention_forward_score(b, q_head, kv_head, q_pos, k_pos) - max_score) / sum_exp;
            }
            attention_weights[weights_base + k_pos] = weight;
        }
    }

    let out_base = row * attention_params.head_dim;
    let value_head_base = (b * attention_params.num_kv_heads + kv_head)
        * attention_params.seq_k * attention_params.head_dim;
    if (attention_params.drop_threshold == 0u) {
    for (var d: u32 = 0u; d < attention_params.head_dim; d = d + 1u) {
        var result: f32 = 0.0;
        for (var k_pos: u32 = 0u; k_pos < attention_params.seq_k; k_pos = k_pos + 1u) {
            if (!attention_forward_excluded(b, q_head, q_pos, k_pos) && sum_exp > 0.0) {
                let weight = exp(attention_forward_score(b, q_head, kv_head, q_pos, k_pos) - max_score) / sum_exp;
                // Dropout drops weights from P V only; stored weights and statistics stay pre-dropout.
                result = result + weight * attn_drop_factor_fwd(row / attention_params.seq_q, q_pos, k_pos)
                    * value[value_head_base + k_pos * attention_params.head_dim + d];
            }
        }
        output[out_base + d] = result;
    }
    } else {
        // Dropout on, range-safe: the kept weights are scaled by 2^-s, s = ceil(log2 seq_k) + 1, so the sum stays below
        // max |V| / 2, and rs_drop_out_fwd applies 2^s and the keep scale.
        let s = rs_ceil_log2_fwd(attention_params.seq_k) + 1;
        let down = rs_pow2_fwd(-s);
        let limit = (bitcast<f32>(0x7F7FFFFFu) * down) / attention_params.drop_keep_scale;
        let gamma = f32(2u * attention_params.seq_k + 512u) * 1.1920928955078125e-07;
        for (var d: u32 = 0u; d < attention_params.head_dim; d = d + 1u) {
            var result: f32 = 0.0;
            var s_abs: f32 = 0.0;
            for (var k_pos: u32 = 0u; k_pos < attention_params.seq_k; k_pos = k_pos + 1u) {
                if (!attention_forward_excluded(b, q_head, q_pos, k_pos) && sum_exp > 0.0
                    && attn_drop_factor_fwd(row / attention_params.seq_q, q_pos, k_pos) > 0.0) {
                    let w = (exp(attention_forward_score(b, q_head, kv_head, q_pos, k_pos) - max_score) / sum_exp) * down;
                    let v = value[value_head_base + k_pos * attention_params.head_dim + d];
                    result = result + w * v;
                    s_abs = s_abs + w * abs(v);
                }
            }
            output[out_base + d] = rs_drop_out_fwd(result, s, limit, gamma * s_abs);
        }
    }
}
";

    /// <summary>
    /// Spatial transformer: AffineGrid and GridSample kernels.
    /// </summary>
    public const string SpatialTransformerSource = @"
@group(0) @binding(0) var<storage, read> input_a: array<f32>;
@group(0) @binding(1) var<storage, read> input_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct Params {
    batch_size: u32,
    param1: u32,
    param2: u32,
    param3: u32,
    param4: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn affine_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    // param1 = outHeight, param2 = outWidth
    let total = params.batch_size * params.param1 * params.param2;
    if (idx >= total) { return; }
    let w = idx % params.param2;
    let h = (idx / params.param2) % params.param1;
    let n = idx / (params.param2 * params.param1);
    let ny = select(2.0 * f32(h) / f32(params.param1 - 1u) - 1.0, 0.0, params.param1 <= 1u);
    let nx = select(2.0 * f32(w) / f32(params.param2 - 1u) - 1.0, 0.0, params.param2 <= 1u);
    let off = n * 6u;
    let g_idx = (n * params.param1 * params.param2 + h * params.param2 + w) * 2u;
    output[g_idx] = input_a[off] * nx + input_a[off + 1u] * ny + input_a[off + 2u];
    output[g_idx + 1u] = input_a[off + 3u] * nx + input_a[off + 4u] * ny + input_a[off + 5u];
}

@compute @workgroup_size(256)
fn grid_sample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    // param1 = channels, param2 = inHeight, param3 = inWidth, param4 = outHeight*outWidth
    let total = params.batch_size * params.param1 * params.param4;
    if (idx >= total) { return; }
    let spatial = idx % params.param4;
    let c = (idx / params.param4) % params.param1;
    let n = idx / (params.param4 * params.param1);
    let g_idx = (n * params.param4 + spatial) * 2u;
    let sx = (input_b[g_idx] + 1.0) * 0.5 * f32(params.param3 - 1u);
    let sy = (input_b[g_idx + 1u] + 1.0) * 0.5 * f32(params.param2 - 1u);
    // #1134: a NaN, infinite or out-of-int-range point samples nothing (the CPU rule); on the bits, as WGSL may assume finite floats.
    if ((bitcast<u32>(sx) & 0x7FFFFFFFu) >= 0x4EFFFFFFu || (bitcast<u32>(sy) & 0x7FFFFFFFu) >= 0x4EFFFFFFu) { output[idx] = 0.0; return; }
    let x0 = i32(floor(sx)); let y0 = i32(floor(sy));
    let fx = sx - f32(x0); let fy = sy - f32(y0);
    let in_base = (n * params.param1 + c) * params.param2 * params.param3;
    var v00: f32 = 0.0; var v01: f32 = 0.0; var v10: f32 = 0.0; var v11: f32 = 0.0;
    if (x0 >= 0 && x0 < i32(params.param3) && y0 >= 0 && y0 < i32(params.param2)) { v00 = input_a[in_base + u32(y0) * params.param3 + u32(x0)]; }
    if (x0 + 1 < i32(params.param3) && y0 >= 0 && y0 < i32(params.param2)) { v01 = input_a[in_base + u32(y0) * params.param3 + u32(x0 + 1)]; }
    if (x0 >= 0 && x0 < i32(params.param3) && y0 + 1 < i32(params.param2)) { v10 = input_a[in_base + u32(y0 + 1) * params.param3 + u32(x0)]; }
    if (x0 + 1 < i32(params.param3) && y0 + 1 < i32(params.param2)) { v11 = input_a[in_base + u32(y0 + 1) * params.param3 + u32(x0 + 1)]; }
    output[idx] = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11);
}
";

    /// <summary>
    /// FFT (DFT) compute kernel for 1D FFT.
    /// </summary>
    public const string FFTSource = @"
@group(0) @binding(0) var<storage, read> input_real: array<f32>;
@group(0) @binding(1) var<storage, read> input_imag: array<f32>;
@group(0) @binding(2) var<storage, read_write> output_real: array<f32>;
@group(0) @binding(3) var<storage, read_write> output_imag: array<f32>;

struct Params {
    n: u32,
    batch_size: u32,
    inverse: u32,
    _pad: u32,
}
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256)
fn fft_1d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.n;
    if (idx >= total) { return; }
    let b = idx / params.n;
    let k = idx % params.n;
    let off = b * params.n;
    let sign = select(-1.0, 1.0, params.inverse > 0u);
    let PI2 = 6.283185307179586;
    var sum_r: f32 = 0.0;
    var sum_i: f32 = 0.0;
    for (var j: u32 = 0u; j < params.n; j = j + 1u) {
        let angle = sign * PI2 * f32(k) * f32(j) / f32(params.n);
        let c = cos(angle);
        let s = sin(angle);
        sum_r = sum_r + input_real[off + j] * c - input_imag[off + j] * s;
        sum_i = sum_i + input_real[off + j] * s + input_imag[off + j] * c;
    }
    if (params.inverse > 0u) {
        let inv_n = 1.0 / f32(params.n);
        output_real[idx] = sum_r * inv_n;
        output_imag[idx] = sum_i * inv_n;
    } else {
        output_real[idx] = sum_r;
        output_imag[idx] = sum_i;
    }
}
";

    /// <summary>
    /// Complex number operations (magnitude, phase, polar, matvec, rotation).
    /// </summary>
    public const string ComplexOpsSource = WebGpuSpectralPerfKernels.IeeeAtan2Function + @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<storage, read_write> D: array<f32>;

struct Params {
    size: u32,
    dim: u32,
    batch_size: u32,
    _pad: u32,
}
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256)
fn complex_magnitude(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) { C[idx] = sqrt(A[idx] * A[idx] + B[idx] * B[idx]); }
}

@compute @workgroup_size(256)
fn complex_phase(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) { C[idx] = ieee_atan2(B[idx], A[idx]); }
}

@compute @workgroup_size(256)
fn polar_to_complex(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) { C[idx] = A[idx] * cos(B[idx]); D[idx] = A[idx] * sin(B[idx]); }
}

@compute @workgroup_size(256)
fn quantum_rotation(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    // A=stateReal, B=stateImag, C=outReal, D=outImag, angles stored at offset
    let total = params.batch_size * params.dim;
    if (idx >= total) { return; }
    let angle = B[idx + total]; // reuse B buffer tail for angles? No.
    // Actually for quantum rotation, we pass angles in a separate way.
    // Use a simpler approach: A=real, B=imag, angles are cos/sin pre-computed in C buffer
    // This kernel handles element-wise rotation: out = (cos*re - sin*im, sin*re + cos*im)
    let c_val = cos(A[idx + total]);
    let s_val = sin(A[idx + total]);
    C[idx] = c_val * A[idx] - s_val * B[idx];
    D[idx] = s_val * A[idx] + c_val * B[idx];
}

@compute @workgroup_size(256)
fn apply_window(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) { C[idx] = A[idx] * B[idx]; }
}
";

    public const string ComplexInterleavedMultiplySource = @"
@group(0) @binding(0) var<storage, read> cim_a: array<f32>;
@group(0) @binding(1) var<storage, read> cim_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> cim_output: array<f32>;
struct ComplexInterleavedParams { size: u32 }
@group(0) @binding(3) var<uniform> cim_params: ComplexInterleavedParams;

@compute @workgroup_size(256)
fn complex_interleaved_multiply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair = gid.x;
    if (pair >= cim_params.size) { return; }
    let idx = pair * 2u;
    let ar = cim_a[idx];
    let ai = cim_a[idx + 1u];
    let br = cim_b[idx];
    let bi = cim_b[idx + 1u];
    cim_output[idx] = ar * br - ai * bi;
    cim_output[idx + 1u] = ar * bi + ai * br;
}
";

    public const string ComplexInterleavedUnarySource = @"
@group(0) @binding(0) var<storage, read> ciu_input: array<f32>;
@group(0) @binding(1) var<storage, read_write> ciu_output: array<f32>;
struct ComplexInterleavedUnaryParams { size: u32 }
@group(0) @binding(2) var<uniform> ciu_params: ComplexInterleavedUnaryParams;

@compute @workgroup_size(256)
fn complex_interleaved_conjugate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair = gid.x;
    if (pair >= ciu_params.size) { return; }
    let idx = pair * 2u;
    ciu_output[idx] = ciu_input[idx];
    ciu_output[idx + 1u] = -ciu_input[idx + 1u];
}

@compute @workgroup_size(256)
fn complex_interleaved_magnitude(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pair = gid.x;
    if (pair >= ciu_params.size) { return; }
    let idx = pair * 2u;
    let re = ciu_input[idx];
    let im = ciu_input[idx + 1u];
    ciu_output[pair] = sqrt(re * re + im * im);
}
";

    /// <summary>
    /// RBF forward, STDP update, and trace update kernels for specialized layers.
    /// </summary>
    public const string SpecializedLayerSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> centers: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct Params {
    batch_size: u32,
    num_centers: u32,
    input_dim: u32,
    _pad: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn rbf_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.num_centers;
    if (idx >= total) { return; }
    let b = idx / params.num_centers;
    let nc = idx % params.num_centers;
    var dist: f32 = 0.0;
    for (var d: u32 = 0u; d < params.input_dim; d = d + 1u) {
        let diff = input[b * params.input_dim + d] - centers[nc * params.input_dim + d];
        dist = dist + diff * diff;
    }
    // Epsilons stored after centers in the centers buffer at offset num_centers * input_dim
    let eps_val = centers[params.num_centers * params.input_dim + nc];
    output[idx] = exp(-eps_val * dist);
}
";

    /// <summary>
    /// Hyperbolic geometry operations: Poincare project, distance, Mobius add, exp map.
    /// </summary>
    public const string HyperbolicSource = @"
@group(0) @binding(0) var<storage, read> input_a: array<f32>;
@group(0) @binding(1) var<storage, read> input_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct Params {
    batch_size: u32,
    dim: u32,
    curvature: f32,
    epsilon: f32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn poincare_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.dim;
    if (idx >= total) { return; }
    let b = idx / params.dim;
    let d = idx % params.dim;
    let off = b * params.dim;
    var norm_sq: f32 = 0.0;
    for (var i: u32 = 0u; i < params.dim; i = i + 1u) { norm_sq = norm_sq + input_a[off + i] * input_a[off + i]; }
    let max_norm = 1.0 / sqrt(params.curvature) - params.epsilon;
    let max_norm_sq = max_norm * max_norm;
    var scale = 1.0;
    if (norm_sq >= max_norm_sq) { scale = max_norm / sqrt(norm_sq); }
    output[idx] = input_a[idx] * scale;
}

@compute @workgroup_size(256)
fn poincare_distance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.batch_size) { return; }
    let off = b * params.dim;
    var diff_sq: f32 = 0.0; var x_sq: f32 = 0.0; var y_sq: f32 = 0.0;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
        let diff = input_a[off + d] - input_b[off + d];
        diff_sq = diff_sq + diff * diff;
        x_sq = x_sq + input_a[off + d] * input_a[off + d];
        y_sq = y_sq + input_b[off + d] * input_b[off + d];
    }
    let arg = 1.0 + 2.0 * params.curvature * diff_sq / ((1.0 - params.curvature * x_sq) * (1.0 - params.curvature * y_sq));
    output[b] = acosh(max(1.0, arg)) / sqrt(params.curvature);
}

@compute @workgroup_size(256)
fn mobius_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.dim;
    if (idx >= total) { return; }
    let b = idx / params.dim;
    let d = idx % params.dim;
    let off = b * params.dim;
    var x_sq: f32 = 0.0; var y_sq: f32 = 0.0; var xy: f32 = 0.0;
    for (var i: u32 = 0u; i < params.dim; i = i + 1u) {
        x_sq = x_sq + input_a[off + i] * input_a[off + i];
        y_sq = y_sq + input_b[off + i] * input_b[off + i];
        xy = xy + input_a[off + i] * input_b[off + i];
    }
    let c = params.curvature;
    var denom = 1.0 + 2.0 * c * xy + c * c * x_sq * y_sq;
    denom = max(abs(denom), 1e-10);
    output[idx] = ((1.0 + 2.0 * c * xy + c * y_sq) * input_a[idx] + (1.0 - c * x_sq) * input_b[idx]) / denom;
}
";

    /// <summary>
    /// Octonion multiply kernel.
    /// </summary>
    /// <summary>
    /// Octonion linear forward (no activation). Proper octonion matmul + bias.
    /// </summary>
    public const string OctonionLinearForwardSource = @"
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;

struct Params { batch_size: u32, input_features: u32, output_features: u32, }
@group(0) @binding(4) var<uniform> params: Params;

fn oct_mul_c(
    a0: f32, a1: f32, a2: f32, a3: f32, a4: f32, a5: f32, a6: f32, a7: f32,
    b0: f32, b1: f32, b2: f32, b3: f32, b4: f32, b5: f32, b6: f32, b7: f32,
    comp: u32
) -> f32 {
    switch comp {
        case 0u: { return a0*b0-a1*b1-a2*b2-a3*b3-a4*b4-a5*b5-a6*b6-a7*b7; }
        case 1u: { return a0*b1+a1*b0+a2*b3-a3*b2+a4*b5-a5*b4-a6*b7+a7*b6; }
        case 2u: { return a0*b2-a1*b3+a2*b0+a3*b1+a4*b6+a5*b7-a6*b4-a7*b5; }
        case 3u: { return a0*b3+a1*b2-a2*b1+a3*b0+a4*b7-a5*b6+a6*b5-a7*b4; }
        case 4u: { return a0*b4-a1*b5-a2*b6-a3*b7+a4*b0+a5*b1+a6*b2+a7*b3; }
        case 5u: { return a0*b5+a1*b4-a2*b7+a3*b6-a4*b1+a5*b0-a6*b3+a7*b2; }
        case 6u: { return a0*b6+a1*b7+a2*b4-a3*b5-a4*b2+a5*b3+a6*b0-a7*b1; }
        default: { return a0*b7-a1*b6+a2*b5+a3*b4-a4*b3-a5*b2+a6*b1+a7*b0; }
    }
}

@compute @workgroup_size(256)
fn octonion_linear_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total = params.batch_size * params.output_features;
    if (tid >= total) { return; }
    let b = tid / params.output_features;
    let o = tid % params.output_features;
    var s: array<f32, 8>;
    for (var c: u32 = 0u; c < 8u; c = c + 1u) { s[c] = 0.0; }
    for (var i: u32 = 0u; i < params.input_features; i = i + 1u) {
        let wi = (o * params.input_features + i) * 8u;
        let ii = (b * params.input_features + i) * 8u;
        let w0=wt[wi]; let w1=wt[wi+1u]; let w2=wt[wi+2u]; let w3=wt[wi+3u];
        let w4=wt[wi+4u]; let w5=wt[wi+5u]; let w6=wt[wi+6u]; let w7=wt[wi+7u];
        let a0=inp[ii]; let a1=inp[ii+1u]; let a2=inp[ii+2u]; let a3=inp[ii+3u];
        let a4=inp[ii+4u]; let a5=inp[ii+5u]; let a6=inp[ii+6u]; let a7=inp[ii+7u];
        for (var c: u32 = 0u; c < 8u; c = c + 1u) {
            s[c] = s[c] + oct_mul_c(w0,w1,w2,w3,w4,w5,w6,w7,a0,a1,a2,a3,a4,a5,a6,a7,c);
        }
    }
    let bo = o * 8u;
    let oo = (b * params.output_features + o) * 8u;
    for (var c: u32 = 0u; c < 8u; c = c + 1u) {
        outp[oo + c] = s[c] + bias[bo + c];
    }
}
";
    /// <summary>
    /// Octonion linear backward (input gradient). Column c of the Jacobian of r = w * a with
    /// respect to a, contracted with the incoming gradient. Buffers: 0=gradOutput [B*O*8],
    /// 1=weights [O*I*8], 2=gradInput [B*I*8]. One invocation per (batch, inputFeature).
    /// </summary>
    public const string OctonionLinearBackwardInputSource = @"
@group(0) @binding(0) var<storage, read> grad_out: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_in: array<f32>;

struct Params { batch_size: u32, input_features: u32, output_features: u32, }
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn octonion_linear_backward_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total = params.batch_size * params.input_features;
    if (tid >= total) { return; }
    let b = tid / params.input_features;
    let i = tid % params.input_features;
    var ga0 = 0.0; var ga1 = 0.0; var ga2 = 0.0; var ga3 = 0.0;
    var ga4 = 0.0; var ga5 = 0.0; var ga6 = 0.0; var ga7 = 0.0;
    for (var o: u32 = 0u; o < params.output_features; o = o + 1u) {
        let go = (b * params.output_features + o) * 8u;
        let wo = (o * params.input_features + i) * 8u;
        let w0=wt[wo]; let w1=wt[wo+1u]; let w2=wt[wo+2u]; let w3=wt[wo+3u];
        let w4=wt[wo+4u]; let w5=wt[wo+5u]; let w6=wt[wo+6u]; let w7=wt[wo+7u];
        let g0=grad_out[go]; let g1=grad_out[go+1u]; let g2=grad_out[go+2u]; let g3=grad_out[go+3u];
        let g4=grad_out[go+4u]; let g5=grad_out[go+5u]; let g6=grad_out[go+6u]; let g7=grad_out[go+7u];
        ga0 = ga0 + g0*w0+g1*w1+g2*w2+g3*w3+g4*w4+g5*w5+g6*w6+g7*w7;
        ga1 = ga1 + g0*(-w1)+g1*w0+g2*w3+g3*(-w2)+g4*w5+g5*(-w4)+g6*(-w7)+g7*w6;
        ga2 = ga2 + g0*(-w2)+g1*(-w3)+g2*w0+g3*w1+g4*w6+g5*w7+g6*(-w4)+g7*(-w5);
        ga3 = ga3 + g0*(-w3)+g1*w2+g2*(-w1)+g3*w0+g4*w7+g5*(-w6)+g6*w5+g7*(-w4);
        ga4 = ga4 + g0*(-w4)+g1*(-w5)+g2*(-w6)+g3*(-w7)+g4*w0+g5*w1+g6*w2+g7*w3;
        ga5 = ga5 + g0*(-w5)+g1*w4+g2*(-w7)+g3*w6+g4*(-w1)+g5*w0+g6*(-w3)+g7*w2;
        ga6 = ga6 + g0*(-w6)+g1*w7+g2*w4+g3*(-w5)+g4*(-w2)+g5*w3+g6*w0+g7*(-w1);
        ga7 = ga7 + g0*(-w7)+g1*(-w6)+g2*w5+g3*w4+g4*(-w3)+g5*(-w2)+g6*w1+g7*w0;
    }
    let gi = (b * params.input_features + i) * 8u;
    grad_in[gi]=ga0; grad_in[gi+1u]=ga1; grad_in[gi+2u]=ga2; grad_in[gi+3u]=ga3;
    grad_in[gi+4u]=ga4; grad_in[gi+5u]=ga5; grad_in[gi+6u]=ga6; grad_in[gi+7u]=ga7;
}
";

    /// <summary>
    /// Octonion linear backward (weight gradient). Column c of the Jacobian of r = w * a with
    /// respect to w, contracted with the incoming gradient. Buffers: 0=gradOutput [B*O*8],
    /// 1=input [B*I*8], 2=gradWeights [O*I*8]. One invocation per (outputFeature, inputFeature).
    /// </summary>
    public const string OctonionLinearBackwardWeightsSource = @"
@group(0) @binding(0) var<storage, read> grad_out: array<f32>;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_wt: array<f32>;

struct Params { batch_size: u32, input_features: u32, output_features: u32, }
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn octonion_linear_backward_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total = params.output_features * params.input_features;
    if (tid >= total) { return; }
    let o = tid / params.input_features;
    let i = tid % params.input_features;
    var gw0 = 0.0; var gw1 = 0.0; var gw2 = 0.0; var gw3 = 0.0;
    var gw4 = 0.0; var gw5 = 0.0; var gw6 = 0.0; var gw7 = 0.0;
    for (var b: u32 = 0u; b < params.batch_size; b = b + 1u) {
        let ii = (b * params.input_features + i) * 8u;
        let go = (b * params.output_features + o) * 8u;
        let a0=inp[ii]; let a1=inp[ii+1u]; let a2=inp[ii+2u]; let a3=inp[ii+3u];
        let a4=inp[ii+4u]; let a5=inp[ii+5u]; let a6=inp[ii+6u]; let a7=inp[ii+7u];
        let g0=grad_out[go]; let g1=grad_out[go+1u]; let g2=grad_out[go+2u]; let g3=grad_out[go+3u];
        let g4=grad_out[go+4u]; let g5=grad_out[go+5u]; let g6=grad_out[go+6u]; let g7=grad_out[go+7u];
        gw0 = gw0 + g0*a0+g1*a1+g2*a2+g3*a3+g4*a4+g5*a5+g6*a6+g7*a7;
        gw1 = gw1 + g0*(-a1)+g1*a0+g2*(-a3)+g3*a2+g4*(-a5)+g5*a4+g6*a7+g7*(-a6);
        gw2 = gw2 + g0*(-a2)+g1*a3+g2*a0+g3*(-a1)+g4*(-a6)+g5*(-a7)+g6*a4+g7*a5;
        gw3 = gw3 + g0*(-a3)+g1*(-a2)+g2*a1+g3*a0+g4*(-a7)+g5*a6+g6*(-a5)+g7*a4;
        gw4 = gw4 + g0*(-a4)+g1*a5+g2*a6+g3*a7+g4*a0+g5*(-a1)+g6*(-a2)+g7*(-a3);
        gw5 = gw5 + g0*(-a5)+g1*(-a4)+g2*a7+g3*(-a6)+g4*a1+g5*a0+g6*a3+g7*(-a2);
        gw6 = gw6 + g0*(-a6)+g1*(-a7)+g2*(-a4)+g3*a5+g4*a2+g5*(-a3)+g6*a0+g7*a1;
        gw7 = gw7 + g0*(-a7)+g1*a6+g2*(-a5)+g3*(-a4)+g4*a3+g5*a2+g6*(-a1)+g7*a0;
    }
    let gwo = (o * params.input_features + i) * 8u;
    grad_wt[gwo]=gw0; grad_wt[gwo+1u]=gw1; grad_wt[gwo+2u]=gw2; grad_wt[gwo+3u]=gw3;
    grad_wt[gwo+4u]=gw4; grad_wt[gwo+5u]=gw5; grad_wt[gwo+6u]=gw6; grad_wt[gwo+7u]=gw7;
}
";


    /// <summary>
    /// Octonion element-wise multiply kernel.
    /// </summary>
    public const string OctonionSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct Params { count: u32, }
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn octonion_multiply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.count) { return; }
    let off = i * 8u;
    let a0 = A[off]; let a1 = A[off+1u]; let a2 = A[off+2u]; let a3 = A[off+3u];
    let a4 = A[off+4u]; let a5 = A[off+5u]; let a6 = A[off+6u]; let a7 = A[off+7u];
    let b0 = B[off]; let b1 = B[off+1u]; let b2 = B[off+2u]; let b3 = B[off+3u];
    let b4 = B[off+4u]; let b5 = B[off+5u]; let b6 = B[off+6u]; let b7 = B[off+7u];
    C[off]    = a0*b0 - a1*b1 - a2*b2 - a3*b3 - a4*b4 - a5*b5 - a6*b6 - a7*b7;
    C[off+1u] = a0*b1 + a1*b0 + a2*b3 - a3*b2 + a4*b5 - a5*b4 - a6*b7 + a7*b6;
    C[off+2u] = a0*b2 - a1*b3 + a2*b0 + a3*b1 + a4*b6 + a5*b7 - a6*b4 - a7*b5;
    C[off+3u] = a0*b3 + a1*b2 - a2*b1 + a3*b0 + a4*b7 - a5*b6 + a6*b5 - a7*b4;
    C[off+4u] = a0*b4 - a1*b5 - a2*b6 - a3*b7 + a4*b0 + a5*b1 + a6*b2 + a7*b3;
    C[off+5u] = a0*b5 + a1*b4 - a2*b7 + a3*b6 - a4*b1 + a5*b0 - a6*b3 + a7*b2;
    C[off+6u] = a0*b6 + a1*b7 + a2*b4 - a3*b5 - a4*b2 + a5*b3 + a6*b0 - a7*b1;
    C[off+7u] = a0*b7 - a1*b6 + a2*b5 + a3*b4 - a4*b3 - a5*b2 + a6*b1 + a7*b0;
}
";

    /// <summary>
    /// Fused octonion linear forward + ReLU. Single kernel: matmul + bias + ReLU.
    /// </summary>
    public const string OctonionFusedSource = @"
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;

struct Params { batch_size: u32, input_features: u32, output_features: u32, }
@group(0) @binding(4) var<uniform> params: Params;

fn oct_mul_comp(
    a0: f32, a1: f32, a2: f32, a3: f32, a4: f32, a5: f32, a6: f32, a7: f32,
    b0: f32, b1: f32, b2: f32, b3: f32, b4: f32, b5: f32, b6: f32, b7: f32,
    comp: u32
) -> f32 {
    switch comp {
        case 0u: { return a0*b0-a1*b1-a2*b2-a3*b3-a4*b4-a5*b5-a6*b6-a7*b7; }
        case 1u: { return a0*b1+a1*b0+a2*b3-a3*b2+a4*b5-a5*b4-a6*b7+a7*b6; }
        case 2u: { return a0*b2-a1*b3+a2*b0+a3*b1+a4*b6+a5*b7-a6*b4-a7*b5; }
        case 3u: { return a0*b3+a1*b2-a2*b1+a3*b0+a4*b7-a5*b6+a6*b5-a7*b4; }
        case 4u: { return a0*b4-a1*b5-a2*b6-a3*b7+a4*b0+a5*b1+a6*b2+a7*b3; }
        case 5u: { return a0*b5+a1*b4-a2*b7+a3*b6-a4*b1+a5*b0-a6*b3+a7*b2; }
        case 6u: { return a0*b6+a1*b7+a2*b4-a3*b5-a4*b2+a5*b3+a6*b0-a7*b1; }
        default: { return a0*b7-a1*b6+a2*b5+a3*b4-a4*b3-a5*b2+a6*b1+a7*b0; }
    }
}

@compute @workgroup_size(256)
fn octonion_linear_fused_relu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    let total = params.batch_size * params.output_features;
    if (tid >= total) { return; }
    let b = tid / params.output_features;
    let o = tid % params.output_features;
    var s0: f32 = 0.0; var s1: f32 = 0.0; var s2: f32 = 0.0; var s3: f32 = 0.0;
    var s4: f32 = 0.0; var s5: f32 = 0.0; var s6: f32 = 0.0; var s7: f32 = 0.0;
    for (var i: u32 = 0u; i < params.input_features; i = i + 1u) {
        let wi = (o * params.input_features + i) * 8u;
        let ii = (b * params.input_features + i) * 8u;
        let w0=wt[wi]; let w1=wt[wi+1u]; let w2=wt[wi+2u]; let w3=wt[wi+3u];
        let w4=wt[wi+4u]; let w5=wt[wi+5u]; let w6=wt[wi+6u]; let w7=wt[wi+7u];
        let a0=inp[ii]; let a1=inp[ii+1u]; let a2=inp[ii+2u]; let a3=inp[ii+3u];
        let a4=inp[ii+4u]; let a5=inp[ii+5u]; let a6=inp[ii+6u]; let a7=inp[ii+7u];
        s0=s0+oct_mul_comp(w0,w1,w2,w3,w4,w5,w6,w7,a0,a1,a2,a3,a4,a5,a6,a7,0u);
        s1=s1+oct_mul_comp(w0,w1,w2,w3,w4,w5,w6,w7,a0,a1,a2,a3,a4,a5,a6,a7,1u);
        s2=s2+oct_mul_comp(w0,w1,w2,w3,w4,w5,w6,w7,a0,a1,a2,a3,a4,a5,a6,a7,2u);
        s3=s3+oct_mul_comp(w0,w1,w2,w3,w4,w5,w6,w7,a0,a1,a2,a3,a4,a5,a6,a7,3u);
        s4=s4+oct_mul_comp(w0,w1,w2,w3,w4,w5,w6,w7,a0,a1,a2,a3,a4,a5,a6,a7,4u);
        s5=s5+oct_mul_comp(w0,w1,w2,w3,w4,w5,w6,w7,a0,a1,a2,a3,a4,a5,a6,a7,5u);
        s6=s6+oct_mul_comp(w0,w1,w2,w3,w4,w5,w6,w7,a0,a1,a2,a3,a4,a5,a6,a7,6u);
        s7=s7+oct_mul_comp(w0,w1,w2,w3,w4,w5,w6,w7,a0,a1,a2,a3,a4,a5,a6,a7,7u);
    }
    let bo = o * 8u;
    let oo = (b * params.output_features + o) * 8u;
    outp[oo]    = max(s0 + bias[bo], 0.0);
    outp[oo+1u] = max(s1 + bias[bo+1u], 0.0);
    outp[oo+2u] = max(s2 + bias[bo+2u], 0.0);
    outp[oo+3u] = max(s3 + bias[bo+3u], 0.0);
    outp[oo+4u] = max(s4 + bias[bo+4u], 0.0);
    outp[oo+5u] = max(s5 + bias[bo+5u], 0.0);
    outp[oo+6u] = max(s6 + bias[bo+6u], 0.0);
    outp[oo+7u] = max(s7 + bias[bo+7u], 0.0);
}
";

    /// <summary>
    /// Quantum measurement and complex matrix-vector multiply kernels.
    /// </summary>
    public const string QuantumSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct Params {
    batch_size: u32,
    state_size: u32,
}
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn quantum_measurement(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.state_size;
    if (idx >= total) { return; }
    C[idx] = A[idx] * A[idx] + B[idx] * B[idx];
}

@compute @workgroup_size(256)
fn normalize_probabilities(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.batch_size) { return; }
    let base = b * params.state_size;
    var sum: f32 = 0.0;
    for (var s: u32 = 0u; s < params.state_size; s = s + 1u) { sum = sum + A[base + s]; }
    if (sum > 0.0) {
        for (var s: u32 = 0u; s < params.state_size; s = s + 1u) { C[base + s] = A[base + s] / sum; }
    }
}

@compute @workgroup_size(256)
fn measurement_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.batch_size) { return; }
    let base = b * params.state_size;
    var sum: f32 = 0.0;
    for (var s: u32 = 0u; s < params.state_size; s = s + 1u) { sum = sum + A[base + s] * A[base + s]; }
    C[b] = sum;
}
";

    /// <summary>
    /// STDP (Spike-Timing Dependent Plasticity) and trace update kernels for neuromorphic computing.
    /// </summary>
    public const string NeuromorphicSource = @"
@group(0) @binding(0) var<storage, read_write> weights: array<f32>;
@group(0) @binding(1) var<storage, read> pre_spikes: array<f32>;
@group(0) @binding(2) var<storage, read> post_spikes: array<f32>;
@group(0) @binding(3) var<storage, read> traces: array<f32>;

struct StdpParams {
    num_pre: u32,
    num_post: u32,
    a_plus: f32,
    a_minus: f32,
    lr: f32,
    _pad1: f32,
    _pad2: f32,
    _pad3: f32,
}
@group(0) @binding(4) var<uniform> params: StdpParams;

@compute @workgroup_size(256)
fn stdp_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.num_pre * params.num_post;
    if (idx >= total) { return; }
    let i = idx / params.num_post;
    let j = idx % params.num_post;
    // traces layout: [pre_traces(num_pre), post_traces(num_post)]
    let pre_trace = traces[i];
    let post_trace = traces[params.num_pre + j];
    var dw: f32 = 0.0;
    // LTP: when post-neuron fires, potentiate based on pre-synaptic trace
    if (post_spikes[j] > 0.5) { dw = dw + params.a_plus * pre_trace; }
    // LTD: when pre-neuron fires, depress based on post-synaptic trace
    if (pre_spikes[i] > 0.5) { dw = dw - params.a_minus * post_trace; }
    weights[idx] = weights[idx] + params.lr * dw;
}
";

    /// <summary>
    /// Trace update kernel for neuromorphic computing.
    /// </summary>
    public const string TraceUpdateSource = @"
@group(0) @binding(0) var<storage, read_write> traces: array<f32>;
@group(0) @binding(1) var<storage, read> spikes: array<f32>;

struct TraceParams {
    size: u32,
    decay: f32,
}
@group(0) @binding(2) var<uniform> params: TraceParams;

@compute @workgroup_size(256)
fn update_traces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    traces[idx] = params.decay * traces[idx] + spikes[idx];
}
";

    /// <summary>
    /// Batched matrix multiplication kernel.
    /// </summary>
    // The FP16 im2col conv's per-image GEMM (IFp16ConvBatchedGemmBackend): C[M, N] = A[M, K] . B[K, N] with N = batch * P,
    // stored NCHW - column n = b * P + p of row i goes to C[(b * M + i) * P + p]. Halves are f32 with a truncated mantissa
    // on this backend, so the operands are plain f32 arrays.
    public const string ConvGemmNchwSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct ConvGemmParams {
    M: u32,
    N: u32,
    K: u32,
    P: u32,
}
@group(0) @binding(3) var<uniform> params: ConvGemmParams;

@compute @workgroup_size(256)
fn conv_gemm_nchw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.M * params.N) { return; }
    let row = idx / params.N;
    let col = idx % params.N;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < params.K; k = k + 1u) {
        acc = acc + A[row * params.K + k] * B[k * params.N + col];
    }
    C[((col / params.P) * params.M + row) * params.P + col % params.P] = acc;
}
";

    public const string BatchedGemmSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct GemmParams {
    batch_size: u32,
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    beta: f32,
    _pad1: f32,
    _pad2: f32,
}
@group(0) @binding(3) var<uniform> params: GemmParams;

@compute @workgroup_size(256)
fn batched_gemm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let mat_size = params.M * params.N;
    let total = params.batch_size * mat_size;
    if (idx >= total) { return; }
    let b = idx / mat_size;
    let local_idx = idx % mat_size;
    let row = local_idx / params.N;
    let col = local_idx % params.N;
    let a_off = b * params.M * params.K;
    let b_off = b * params.K * params.N;
    let c_off = b * mat_size;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < params.K; k = k + 1u) {
        acc = acc + A[a_off + row * params.K + k] * B[b_off + k * params.N + col];
    }
    // beta = 0 must not read C (BLAS semantics): 0 * NaN or 0 * Inf from an uninitialized or reused buffer is NaN.
    C[c_off + local_idx] = select(params.alpha * acc, params.alpha * acc + params.beta * C[c_off + local_idx], params.beta != 0.0);
}

@compute @workgroup_size(256)
fn gemm_bias_activation(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.M * params.N;
    if (idx >= total) { return; }
    let row = idx / params.N;
    let col = idx % params.N;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < params.K; k = k + 1u) {
        acc = acc + A[row * params.K + k] * B[k * params.N + col];
    }
    // bias in C buffer (read at col), output written to C
    let biased = acc + C[col];
    // ReLU activation (alpha field used as activation flag: 0=none, 1=relu)
    C[idx] = select(biased, max(0.0, biased), params.alpha > 0.5);
}
";

    /// <summary>
    /// RNN cell kernels: LSTM and GRU forward pass.
    /// </summary>
    public const string RnnCellSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

struct RnnParams {
    batch_size: u32,
    input_size: u32,
    hidden_size: u32,
    is_gru: u32,
}
@group(0) @binding(4) var<uniform> params: RnnParams;

fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }

@compute @workgroup_size(256)
fn lstm_cell(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.hidden_size;
    if (idx >= total) { return; }
    let b = idx / params.hidden_size;
    let h = idx % params.hidden_size;
    let hs = params.hidden_size;
    let in_s = params.input_size;
    // Compute 4 gates: i, f, g, o
    // weights layout: [W_ih (4*hs x in_s), W_hh (4*hs x hs), bias (4*hs)]
    var gates: array<f32, 4>;
    for (var gate: u32 = 0u; gate < 4u; gate = gate + 1u) {
        var val: f32 = 0.0;
        // Input contribution: W_ih[gate*hs+h, :] * input[b, :]
        let w_ih_off = (gate * hs + h) * in_s;
        for (var j: u32 = 0u; j < in_s; j = j + 1u) {
            val = val + weights[w_ih_off + j] * input[b * in_s + j];
        }
        // Hidden contribution: W_hh[gate*hs+h, :] * h_prev[b, :]
        let w_hh_off = 4u * hs * in_s + (gate * hs + h) * hs;
        for (var j: u32 = 0u; j < hs; j = j + 1u) {
            val = val + weights[w_hh_off + j] * output[b * hs + j]; // output holds h_prev
        }
        // Bias
        let bias_off = 4u * hs * in_s + 4u * hs * hs + gate * hs + h;
        val = val + weights[bias_off];
        gates[gate] = val;
    }
    let i_gate = sigmoid(gates[0]);
    let f_gate = sigmoid(gates[1]);
    let g_gate = fast_tanh(gates[2]);
    let o_gate = sigmoid(gates[3]);
    // state holds cell state c_prev; update c and h
    let c_new = f_gate * state[idx] + i_gate * g_gate;
    let h_new = o_gate * fast_tanh(c_new);
    state[idx] = c_new;
    output[idx] = h_new;
}

@compute @workgroup_size(256)
fn gru_cell(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.hidden_size;
    if (idx >= total) { return; }
    let b = idx / params.hidden_size;
    let h = idx % params.hidden_size;
    let hs = params.hidden_size;
    let in_s = params.input_size;
    // Compute 3 gates: r(reset), z(update), n(new)
    var gates: array<f32, 3>;
    for (var gate: u32 = 0u; gate < 3u; gate = gate + 1u) {
        var val: f32 = 0.0;
        let w_ih_off = (gate * hs + h) * in_s;
        for (var j: u32 = 0u; j < in_s; j = j + 1u) {
            val = val + weights[w_ih_off + j] * input[b * in_s + j];
        }
        let w_hh_off = 3u * hs * in_s + (gate * hs + h) * hs;
        for (var j: u32 = 0u; j < hs; j = j + 1u) {
            val = val + weights[w_hh_off + j] * output[b * hs + j];
        }
        let bias_off = 3u * hs * in_s + 3u * hs * hs + gate * hs + h;
        val = val + weights[bias_off];
        gates[gate] = val;
    }
    let r_gate = sigmoid(gates[0]);
    let z_gate = sigmoid(gates[1]);
    // For n_gate, recompute hidden contribution with reset gate
    var n_val: f32 = 0.0;
    let w_ih_n_off = (2u * hs + h) * in_s;
    for (var j: u32 = 0u; j < in_s; j = j + 1u) {
        n_val = n_val + weights[w_ih_n_off + j] * input[b * in_s + j];
    }
    var n_hid: f32 = 0.0;
    let w_hh_n_off = 3u * hs * in_s + (2u * hs + h) * hs;
    for (var j: u32 = 0u; j < hs; j = j + 1u) {
        n_hid = n_hid + weights[w_hh_n_off + j] * output[b * hs + j];
    }
    let n_gate = fast_tanh(n_val + r_gate * n_hid);
    output[idx] = (1.0 - z_gate) * n_gate + z_gate * output[idx];
}
";

    /// <summary>
    /// Sparse operations: SpMV and sparse-dense element-wise.
    /// </summary>
    public const string SparseOpsSource = @"
@group(0) @binding(0) var<storage, read> values: array<f32>;
@group(0) @binding(1) var<storage, read> indices: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct SparseParams {
    num_rows: u32,
    num_cols: u32,
    nnz: u32,
    _pad: u32,
}
@group(0) @binding(3) var<uniform> params: SparseParams;

@compute @workgroup_size(256)
fn sparse_to_dense(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.nnz) { return; }
    // indices stored as pairs: [row0, col0, row1, col1, ...]
    let row = bitcast<u32>(bitcast<i32>(indices[idx * 2u]));
    let col = bitcast<u32>(bitcast<i32>(indices[idx * 2u + 1u]));
    if (row < params.num_rows && col < params.num_cols) {
        output[row * params.num_cols + col] = output[row * params.num_cols + col] + values[idx];
    }
}
";

    /// <summary>
    /// Permute/reorder kernel for general tensor dimension permutation.
    /// </summary>
    public const string PixelShuffleSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
struct Params { batch: u32, channels: u32, in_h: u32, in_w: u32, scale: u32, mode: u32, total: u32, _pad: u32 }
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn pixel_shuffle(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.total) { return; }
    let out_h = params.in_h * params.scale;
    let out_w = params.in_w * params.scale;
    let ow = idx % out_w;
    var temp = idx / out_w;
    let oh = temp % out_h;
    temp = temp / out_h;
    let oc = temp % params.channels;
    let batch_idx = temp / params.channels;
    let src_c = oc * params.scale * params.scale + (oh % params.scale) * params.scale + (ow % params.scale);
    output[idx] = input[((batch_idx * params.channels * params.scale * params.scale + src_c) * params.in_h + oh / params.scale) * params.in_w + ow / params.scale];
}

@compute @workgroup_size(256)
fn pixel_shuffle_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.total) { return; }
    let input_channels = params.channels * params.scale * params.scale;
    let iw = idx % params.in_w;
    var temp = idx / params.in_w;
    let ih = temp % params.in_h;
    temp = temp / params.in_h;
    let ic = temp % input_channels;
    let batch_idx = temp / input_channels;
    let oc = ic / (params.scale * params.scale);
    let sub = ic % (params.scale * params.scale);
    let out_h = params.in_h * params.scale;
    let out_w = params.in_w * params.scale;
    output[idx] = input[((batch_idx * params.channels + oc) * out_h + ih * params.scale + sub / params.scale) * out_w + iw * params.scale + sub % params.scale];
}
";

    /// <summary>Euclidean linear step used before Poincare projection.</summary>
    public const string HyperbolicLinearSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> biases: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
struct Params { batch: u32, input_features: u32, output_features: u32, }
@group(0) @binding(4) var<uniform> params: Params;

@compute @workgroup_size(256)
fn hyperbolic_linear_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= params.batch * params.output_features) { return; }
    let b = index / params.output_features;
    let o = index % params.output_features;
    var sum = biases[o];
    for (var i = 0u; i < params.input_features; i = i + 1u) {
        sum = sum + input[b * params.input_features + i] * weights[o * params.input_features + i];
    }
    output[index] = sum;
}
";

    /// <summary>Deterministic Euclidean gradients for the hyperbolic linear step.</summary>
    public const string HyperbolicLinearBackwardSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> auxiliary: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
struct Params { batch: u32, input_features: u32, output_features: u32, }
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(256)
fn hyperbolic_linear_backward_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= params.batch * params.input_features) { return; }
    let b = index / params.input_features;
    let i = index % params.input_features;
    var sum = 0.0;
    for (var o = 0u; o < params.output_features; o = o + 1u) {
        sum = sum + grad_output[b * params.output_features + o] * auxiliary[o * params.input_features + i];
    }
    result[index] = sum;
}

@compute @workgroup_size(256)
fn hyperbolic_linear_backward_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let index = gid.x;
    if (index >= params.output_features * params.input_features) { return; }
    let o = index / params.input_features;
    let i = index % params.input_features;
    var sum = 0.0;
    for (var b = 0u; b < params.batch; b = b + 1u) {
        sum = sum + grad_output[b * params.output_features + o] * auxiliary[b * params.input_features + i];
    }
    result[index] = sum;
}
";

    /// <summary>Deterministic batch reduction for the hyperbolic linear bias gradient.</summary>
    public const string HyperbolicLinearBackwardBiasSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read_write> grad_biases: array<f32>;
struct Params { batch: u32, output_features: u32, }
@group(0) @binding(2) var<uniform> params: Params;

@compute @workgroup_size(256)
fn hyperbolic_linear_backward_biases(@builtin(global_invocation_id) gid: vec3<u32>) {
    let o = gid.x;
    if (o >= params.output_features) { return; }
    var sum = 0.0;
    for (var b = 0u; b < params.batch; b = b + 1u) {
        sum = sum + grad_output[b * params.output_features + o];
    }
    grad_biases[o] = sum;
}
";

    public const string InstanceNormFullSource = @"
@group(0) @binding(0) var<storage, read> inf_input: array<f32>;
@group(0) @binding(1) var<storage, read> inf_gamma: array<f32>;
@group(0) @binding(2) var<storage, read> inf_beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> inf_output: array<f32>;
@group(0) @binding(4) var<storage, read_write> inf_mean: array<f32>;
@group(0) @binding(5) var<storage, read_write> inf_inv_var: array<f32>;
struct InstanceNormFullParams { batch: u32, channels: u32, spatial: u32, epsilon: f32 }
@group(0) @binding(6) var<uniform> inf_params: InstanceNormFullParams;

@compute @workgroup_size(256)
fn instance_norm_full(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bc = gid.x;
    if (bc >= inf_params.batch * inf_params.channels) { return; }
    let channel = bc % inf_params.channels;
    let base = bc * inf_params.spatial;
    var mean: f32 = 0.0;
    for (var s: u32 = 0u; s < inf_params.spatial; s = s + 1u) {
        mean = mean + inf_input[base + s];
    }
    mean = mean / f32(inf_params.spatial);
    var variance: f32 = 0.0;
    for (var s: u32 = 0u; s < inf_params.spatial; s = s + 1u) {
        let d = inf_input[base + s] - mean;
        variance = variance + d * d;
    }
    variance = variance / f32(inf_params.spatial);
    let inv_var = 1.0 / sqrt(variance + inf_params.epsilon);
    inf_mean[bc] = mean;
    inf_inv_var[bc] = inv_var;
    for (var s: u32 = 0u; s < inf_params.spatial; s = s + 1u) {
        inf_output[base + s] = inf_gamma[channel] * (inf_input[base + s] - mean) * inv_var + inf_beta[channel];
    }
}
";

    public const string InstanceNormBackwardDataSource = @"
@group(0) @binding(0) var<storage, read> inbd_grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> inbd_input: array<f32>;
@group(0) @binding(2) var<storage, read> inbd_gamma: array<f32>;
@group(0) @binding(3) var<storage, read> inbd_mean: array<f32>;
@group(0) @binding(4) var<storage, read> inbd_inv_var: array<f32>;
@group(0) @binding(5) var<storage, read_write> inbd_grad_input: array<f32>;
struct InstanceNormBackwardParams { batch: u32, channels: u32, spatial: u32, epsilon: f32 }
@group(0) @binding(6) var<uniform> inbd_params: InstanceNormBackwardParams;

@compute @workgroup_size(256)
fn instance_norm_backward_data(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = inbd_params.batch * inbd_params.channels * inbd_params.spatial;
    if (idx >= total) { return; }
    let bc = idx / inbd_params.spatial;
    let channel = bc % inbd_params.channels;
    let base = bc * inbd_params.spatial;
    let mean = inbd_mean[bc];
    let inv_var = inbd_inv_var[bc];
    var sum_grad: f32 = 0.0;
    var sum_grad_xhat: f32 = 0.0;
    for (var s: u32 = 0u; s < inbd_params.spatial; s = s + 1u) {
        let go = inbd_grad_output[base + s];
        let xhat = (inbd_input[base + s] - mean) * inv_var;
        sum_grad = sum_grad + go;
        sum_grad_xhat = sum_grad_xhat + go * xhat;
    }
    let xhat = (inbd_input[idx] - mean) * inv_var;
    let n = f32(inbd_params.spatial);
    inbd_grad_input[idx] = inbd_gamma[channel] * inv_var / n *
        (n * inbd_grad_output[idx] - sum_grad - xhat * sum_grad_xhat);
}
";

    public const string InstanceNormBackwardStatsSource = @"
@group(0) @binding(0) var<storage, read> inbs_grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> inbs_input: array<f32>;
@group(0) @binding(2) var<storage, read> inbs_mean: array<f32>;
@group(0) @binding(3) var<storage, read> inbs_inv_var: array<f32>;
@group(0) @binding(4) var<storage, read_write> inbs_grad_gamma: array<f32>;
@group(0) @binding(5) var<storage, read_write> inbs_grad_beta: array<f32>;
struct InstanceNormBackwardStatsParams { batch: u32, channels: u32, spatial: u32, epsilon: f32 }
@group(0) @binding(6) var<uniform> inbs_params: InstanceNormBackwardStatsParams;

@compute @workgroup_size(256)
fn instance_norm_backward_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let channel = gid.x;
    if (channel >= inbs_params.channels) { return; }
    var grad_gamma: f32 = 0.0;
    var grad_beta: f32 = 0.0;
    for (var batch: u32 = 0u; batch < inbs_params.batch; batch = batch + 1u) {
        let bc = batch * inbs_params.channels + channel;
        let base = bc * inbs_params.spatial;
        let mean = inbs_mean[bc];
        let inv_var = inbs_inv_var[bc];
        for (var s: u32 = 0u; s < inbs_params.spatial; s = s + 1u) {
            let go = inbs_grad_output[base + s];
            grad_beta = grad_beta + go;
            grad_gamma = grad_gamma + go * (inbs_input[base + s] - mean) * inv_var;
        }
    }
    inbs_grad_gamma[channel] = grad_gamma;
    inbs_grad_beta[channel] = grad_beta;
}
";

    public const string PermuteSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct PermuteParams {
    total: u32,
    ndim: u32,
    _pad1: u32,
    _pad2: u32,
    out_stride0: u32, out_stride1: u32, out_stride2: u32, out_stride3: u32,
    out_stride4: u32, out_stride5: u32, out_stride6: u32, out_stride7: u32,
    in_stride0: u32, in_stride1: u32, in_stride2: u32, in_stride3: u32,
    in_stride4: u32, in_stride5: u32, in_stride6: u32, in_stride7: u32,
    perm0: u32, perm1: u32, perm2: u32, perm3: u32,
    perm4: u32, perm5: u32, perm6: u32, perm7: u32,
}
@group(0) @binding(2) var<uniform> params: PermuteParams;

@compute @workgroup_size(256)
fn permute_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.total) { return; }
    // Decompose output index into coordinates
    var remaining = idx;
    var coords: array<u32, 8>;
    let out_strides = array<u32, 8>(params.out_stride0, params.out_stride1, params.out_stride2, params.out_stride3,
        params.out_stride4, params.out_stride5, params.out_stride6, params.out_stride7);
    let in_strides = array<u32, 8>(params.in_stride0, params.in_stride1, params.in_stride2, params.in_stride3,
        params.in_stride4, params.in_stride5, params.in_stride6, params.in_stride7);
    let perm = array<u32, 8>(params.perm0, params.perm1, params.perm2, params.perm3,
        params.perm4, params.perm5, params.perm6, params.perm7);
    for (var d: u32 = 0u; d < params.ndim; d = d + 1u) {
        coords[d] = remaining / out_strides[d];
        remaining = remaining % out_strides[d];
    }
    // Map output coords to input coords via permutation
    var in_idx: u32 = 0u;
    for (var d: u32 = 0u; d < params.ndim; d = d + 1u) {
        in_idx = in_idx + coords[d] * in_strides[perm[d]];
    }
    output[idx] = input[in_idx];
}
";

    /// <summary>
    /// Fused GEMM + Bias + Activation kernel with proper separate bias buffer.
    /// </summary>
    // Paged-attention decode (P1). K/V in a physical block pool [maxBlocks, blockSize, heads, headDim];
    // a block table maps logical -> physical block id. Single-query online-softmax; headDim <= 256.
    // Dispatched via DispatchRecurrence (5 storage buffers at 0-4, scalar uniform at 5, entry `main`).
    // scale is passed as its int32 bit pattern and recovered via bitcast (scalars are i32).
    public const string PagedAttentionDecodeSource = @"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kcache: array<f32>;
@group(0) @binding(2) var<storage, read> vcache: array<f32>;
@group(0) @binding(3) var<storage, read> blockTable: array<i32>;
@group(0) @binding(4) var<storage, read_write> outbuf: array<f32>;
struct P { heads: i32, headDim: i32, blockSize: i32, seqLen: i32, scaleBits: i32 };
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = i32(gid.x);
    if (h >= p.heads) { return; }
    let scale = bitcast<f32>(p.scaleBits);
    var acc: array<f32, 256>;
    for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = 0.0; }
    var m = -3.4e38;
    var l = 0.0;
    for (var t = 0; t < p.seqLen; t = t + 1) {
        let blk = blockTable[t / p.blockSize];
        let pos = t % p.blockSize;
        let base = ((blk * p.blockSize + pos) * p.heads + h) * p.headDim;
        var dot = 0.0;
        for (var d = 0; d < p.headDim; d = d + 1) { dot = dot + q[h * p.headDim + d] * kcache[base + d]; }
        let logit = dot * scale;
        let new_m = max(m, logit);
        let corr = exp(m - new_m);
        let pp = exp(logit - new_m);
        l = l * corr + pp;
        for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = acc[d] * corr + pp * vcache[base + d]; }
        m = new_m;
    }
    let inv = select(0.0, 1.0 / l, l > 0.0);
    for (var d = 0; d < p.headDim; d = d + 1) { outbuf[h * p.headDim + d] = acc[d] * inv; }
}
";

    // Prefill / multi-query paged attention (P1, causal). One work-item per (query, head); query qi
    // (logical position startPos+qi) attends to key positions 0..(startPos+qi). Dispatched via
    // DispatchRecurrence (5 storage buffers + i32 scalar uniform; scale passed as its int bit pattern).
    public const string PagedAttentionPrefillSource = @"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kcache: array<f32>;
@group(0) @binding(2) var<storage, read> vcache: array<f32>;
@group(0) @binding(3) var<storage, read> blockTable: array<i32>;
@group(0) @binding(4) var<storage, read_write> outbuf: array<f32>;
struct P { heads: i32, headDim: i32, blockSize: i32, numQueries: i32, startPos: i32, scaleBits: i32 };
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = i32(gid.x);
    let total = p.numQueries * p.heads;
    if (idx >= total) { return; }
    let qi = idx / p.heads;
    let h = idx % p.heads;
    let keyLen = p.startPos + qi + 1;
    let qbase = (qi * p.heads + h) * p.headDim;
    let scale = bitcast<f32>(p.scaleBits);
    var acc: array<f32, 256>;
    for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = 0.0; }
    var m = -3.4e38;
    var l = 0.0;
    for (var t = 0; t < keyLen; t = t + 1) {
        let blk = blockTable[t / p.blockSize];
        let pos = t % p.blockSize;
        let base = ((blk * p.blockSize + pos) * p.heads + h) * p.headDim;
        var dot = 0.0;
        for (var d = 0; d < p.headDim; d = d + 1) { dot = dot + q[qbase + d] * kcache[base + d]; }
        let logit = dot * scale;
        let new_m = max(m, logit);
        let corr = exp(m - new_m);
        let pp = exp(logit - new_m);
        l = l * corr + pp;
        for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = acc[d] * corr + pp * vcache[base + d]; }
        m = new_m;
    }
    let inv = select(0.0, 1.0 / l, l > 0.0);
    for (var d = 0; d < p.headDim; d = d + 1) { outbuf[qbase + d] = acc[d] * inv; }
}
";

    // GQA decode (P1): query head h shares KV head h/(heads/kvHeads); K/V pool
    // [maxBlocks, blockSize, kvHeads, headDim]. One work-item per head; headDim <= 256.
    public const string PagedAttentionDecodeGqaSource = @"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kcache: array<f32>;
@group(0) @binding(2) var<storage, read> vcache: array<f32>;
@group(0) @binding(3) var<storage, read> blockTable: array<i32>;
@group(0) @binding(4) var<storage, read_write> outbuf: array<f32>;
struct P { heads: i32, kvHeads: i32, headDim: i32, blockSize: i32, seqLen: i32, scaleBits: i32 };
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = i32(gid.x);
    if (h >= p.heads) { return; }
    let kvHead = h / (p.heads / p.kvHeads);
    let scale = bitcast<f32>(p.scaleBits);
    var acc: array<f32, 256>;
    for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = 0.0; }
    var m = -3.4e38;
    var l = 0.0;
    for (var t = 0; t < p.seqLen; t = t + 1) {
        let blk = blockTable[t / p.blockSize];
        let pos = t % p.blockSize;
        let base = ((blk * p.blockSize + pos) * p.kvHeads + kvHead) * p.headDim;
        var dot = 0.0;
        for (var d = 0; d < p.headDim; d = d + 1) { dot = dot + q[h * p.headDim + d] * kcache[base + d]; }
        let logit = dot * scale;
        let new_m = max(m, logit);
        let corr = exp(m - new_m);
        let pp = exp(logit - new_m);
        l = l * corr + pp;
        for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = acc[d] * corr + pp * vcache[base + d]; }
        m = new_m;
    }
    let inv = select(0.0, 1.0 / l, l > 0.0);
    for (var d = 0; d < p.headDim; d = d + 1) { outbuf[h * p.headDim + d] = acc[d] * inv; }
}
";

    // GQA prefill (P1, causal): query head h shares KV head h/(heads/kvHeads); K/V pool
    // [maxBlocks, blockSize, kvHeads, headDim]. One work-item per (query, head); headDim <= 256.
    public const string PagedAttentionPrefillGqaSource = @"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kcache: array<f32>;
@group(0) @binding(2) var<storage, read> vcache: array<f32>;
@group(0) @binding(3) var<storage, read> blockTable: array<i32>;
@group(0) @binding(4) var<storage, read_write> outbuf: array<f32>;
struct P { heads: i32, kvHeads: i32, headDim: i32, blockSize: i32, numQueries: i32, startPos: i32, scaleBits: i32 };
@group(0) @binding(5) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = i32(gid.x);
    let total = p.numQueries * p.heads;
    if (idx >= total) { return; }
    let qi = idx / p.heads;
    let h = idx % p.heads;
    let kvHead = h / (p.heads / p.kvHeads);
    let keyLen = p.startPos + qi + 1;
    let qbase = (qi * p.heads + h) * p.headDim;
    let scale = bitcast<f32>(p.scaleBits);
    var acc: array<f32, 256>;
    for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = 0.0; }
    var m = -3.4e38;
    var l = 0.0;
    for (var t = 0; t < keyLen; t = t + 1) {
        let blk = blockTable[t / p.blockSize];
        let pos = t % p.blockSize;
        let base = ((blk * p.blockSize + pos) * p.kvHeads + kvHead) * p.headDim;
        var dot = 0.0;
        for (var d = 0; d < p.headDim; d = d + 1) { dot = dot + q[qbase + d] * kcache[base + d]; }
        let logit = dot * scale;
        let new_m = max(m, logit);
        let corr = exp(m - new_m);
        let pp = exp(logit - new_m);
        l = l * corr + pp;
        for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = acc[d] * corr + pp * vcache[base + d]; }
        m = new_m;
    }
    let inv = select(0.0, 1.0 / l, l > 0.0);
    for (var d = 0; d < p.headDim; d = d + 1) { outbuf[qbase + d] = acc[d] * inv; }
}
";

    // Fused decode attention (P2, FlashDecoding) pass 1: per-(head, split) online-softmax partials over
    // contiguous K/V [seqLen, kvHeads, headDim]. GQA via kvHead=h/(heads/kvHeads). scale passed as i32
    // bit pattern (uniform is i32). Dispatched via DispatchRecurrence (6 storage buffers + uniform@6).
    public const string FlashDecodePartialSource = @"
@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> partialM: array<f32>;
@group(0) @binding(4) var<storage, read_write> partialL: array<f32>;
@group(0) @binding(5) var<storage, read_write> partialAcc: array<f32>;
struct P { heads: i32, kvHeads: i32, headDim: i32, seqLen: i32, splits: i32, splitLen: i32, scaleBits: i32 };
@group(0) @binding(6) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = i32(gid.x);
    let total = p.heads * p.splits;
    if (idx >= total) { return; }
    let h = idx / p.splits;
    let s = idx % p.splits;
    let kvHead = h / (p.heads / p.kvHeads);
    let start = s * p.splitLen;
    var end = start + p.splitLen;
    if (end > p.seqLen) { end = p.seqLen; }
    let scale = bitcast<f32>(p.scaleBits);
    var acc: array<f32, 256>;
    for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = 0.0; }
    var m = -3.4e38;
    var l = 0.0;
    for (var t = start; t < end; t = t + 1) {
        let kb = (t * p.kvHeads + kvHead) * p.headDim;
        var dot = 0.0;
        for (var d = 0; d < p.headDim; d = d + 1) { dot = dot + q[h * p.headDim + d] * k[kb + d]; }
        let logit = dot * scale;
        let new_m = max(m, logit);
        let corr = exp(m - new_m);
        let pp = exp(logit - new_m);
        l = l * corr + pp;
        for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = acc[d] * corr + pp * v[kb + d]; }
        m = new_m;
    }
    partialM[idx] = m;
    partialL[idx] = l;
    let accBase = idx * p.headDim;
    for (var d = 0; d < p.headDim; d = d + 1) { partialAcc[accBase + d] = acc[d]; }
}
";

    // Fused decode attention (P2, FlashDecoding) pass 2: merge per-head split partials with the
    // online-softmax combine. Dispatched via DispatchRecurrence (4 storage buffers + uniform@4).
    public const string FlashDecodeReduceSource = @"
@group(0) @binding(0) var<storage, read> partialM: array<f32>;
@group(0) @binding(1) var<storage, read> partialL: array<f32>;
@group(0) @binding(2) var<storage, read> partialAcc: array<f32>;
@group(0) @binding(3) var<storage, read_write> outbuf: array<f32>;
struct P { heads: i32, headDim: i32, splits: i32 };
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let h = i32(gid.x);
    if (h >= p.heads) { return; }
    var m = -3.4e38;
    for (var s = 0; s < p.splits; s = s + 1) {
        let ms = partialM[h * p.splits + s];
        if (ms > m) { m = ms; }
    }
    var acc: array<f32, 256>;
    for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = 0.0; }
    var l = 0.0;
    for (var s = 0; s < p.splits; s = s + 1) {
        let idx = h * p.splits + s;
        let ls = partialL[idx];
        if (ls <= 0.0) { continue; }
        let w = exp(partialM[idx] - m);
        l = l + ls * w;
        let accBase = idx * p.headDim;
        for (var d = 0; d < p.headDim; d = d + 1) { acc[d] = acc[d] + partialAcc[accBase + d] * w; }
    }
    let inv = select(0.0, 1.0 / l, l > 0.0);
    for (var d = 0; d < p.headDim; d = d + 1) { outbuf[h * p.headDim + d] = acc[d] * inv; }
}
";

    // Weight-only fused dequant-GEMM (P0). Contract matches FusedDequantMatmulKernels:
    // C[M,N]=act[M,K].dequant(W[K,N]); symmetric scales, per-tensor (scaleCount==1) or per-group
    // over flat k*N. Integer weights (int8 / unpacked int4) uploaded as array<i32>; fp8 uses raw
    // e4m3 byte + in-shader decode. Uniform struct padded to 32 bytes (WebGPU 16-byte alignment).
    public const string DequantGemmIntSource = @"
@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<i32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> outbuf: array<f32>;
struct QParams { M: u32, K: u32, N: u32, groupSize: u32, scaleCount: u32 }
@group(0) @binding(4) var<uniform> params: QParams;

@compute @workgroup_size(256)
fn dequant_gemm_int(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.M * params.N) { return; }
    let i = idx / params.N;
    let j = idx % params.N;
    var acc = 0.0;
    if (params.scaleCount == 1u) {
        let s = scales[0];
        for (var k: u32 = 0u; k < params.K; k = k + 1u) {
            acc = acc + act[i * params.K + k] * f32(W[k * params.N + j]);
        }
        acc = acc * s;
    } else {
        for (var k: u32 = 0u; k < params.K; k = k + 1u) {
            let flat = k * params.N + j;
            acc = acc + act[i * params.K + k] * f32(W[flat]) * scales[flat / params.groupSize];
        }
    }
    outbuf[idx] = acc;
}
";

    // FP8 E4M3 weight-only variant; decode matches Float8E4M3.ToFloat.
    public const string DequantGemmFp8Source = @"
@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<i32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> outbuf: array<f32>;
struct QParams { M: u32, K: u32, N: u32, groupSize: u32, scaleCount: u32 }
@group(0) @binding(4) var<uniform> params: QParams;

fn decode_e4m3(raw: u32) -> f32 {
    let r = raw & 0xFFu;
    if ((r & 0x7Fu) == 0x7Fu) { return wgsl_f32_bits(0x7FC00000u); }
    if ((r & 0x7Fu) == 0u) { return 0.0; }
    let sign = (r & 0x80u) >> 7u;
    let exp4 = (r & 0x78u) >> 3u;
    let m3 = r & 0x07u;
    if (exp4 == 0u) { let v = f32(m3) * 0.001953125; if (sign == 1u) { return -v; } return v; }
    let exp32 = i32(exp4) - 7 + 127;
    let bits = (sign << 31u) | (u32(exp32 & 0xFF) << 23u) | (m3 << 20u);
    return bitcast<f32>(bits);
}

@compute @workgroup_size(256)
fn dequant_gemm_fp8(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.M * params.N) { return; }
    let i = idx / params.N;
    let j = idx % params.N;
    var acc = 0.0;
    if (params.scaleCount == 1u) {
        let s = scales[0];
        for (var k: u32 = 0u; k < params.K; k = k + 1u) {
            acc = acc + act[i * params.K + k] * decode_e4m3(u32(W[k * params.N + j]));
        }
        acc = acc * s;
    } else {
        for (var k: u32 = 0u; k < params.K; k = k + 1u) {
            let flat = k * params.N + j;
            acc = acc + act[i * params.K + k] * decode_e4m3(u32(W[flat])) * scales[flat / params.groupSize];
        }
    }
    outbuf[idx] = acc;
}
";

    public const string FusedGemmBiasSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

struct FusedParams {
    M: u32,
    N: u32,
    K: u32,
    activation: u32,
}
@group(0) @binding(4) var<uniform> params: FusedParams;

@compute @workgroup_size(256)
fn gemm_bias_act(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.M * params.N;
    if (idx >= total) { return; }
    let row = idx / params.N;
    let col = idx % params.N;
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < params.K; k = k + 1u) {
        acc = acc + A[row * params.K + k] * B[k * params.N + col];
    }
    var val = acc + bias[col];
    if (params.activation == 1u) {
        val = max(0.0, val);
    } else if (params.activation == 2u) {
        val = 0.5 * val * (1.0 + tanh(0.7978845608 * (val + 0.044715 * val * val * val)));
    } else if (params.activation == 3u) {
        val = 1.0 / (1.0 + exp(-val));
    } else if (params.activation == 4u) {
        val = tanh(val);
    }
    output[idx] = val;
}
";

    /// <summary>
    /// Tile/repeat operations for batch and axis tiling.
    /// </summary>
    public const string TileSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct TileParams {
    inner_size: u32,
    repeats: u32,
    outer_size: u32,
    axis_size: u32,
}
@group(0) @binding(2) var<uniform> params: TileParams;

@compute @workgroup_size(256)
fn tile_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.repeats * params.inner_size;
    if (idx >= total) { return; }
    output[idx] = input[idx % params.inner_size];
}

@compute @workgroup_size(256)
fn tile_axis(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let expanded_axis = params.axis_size * params.repeats;
    let total = params.outer_size * expanded_axis * params.inner_size;
    if (idx >= total) { return; }
    let inner = idx % params.inner_size;
    let mid_idx = (idx / params.inner_size) % expanded_axis;
    let outer = idx / (expanded_axis * params.inner_size);
    let axis = mid_idx / params.repeats;
    let src_idx = (outer * params.axis_size + axis) * params.inner_size + inner;
    output[idx] = input[src_idx];
}
";

    /// <summary>
    /// Power-to-dB and dB-to-power conversion kernels.
    /// </summary>
    public const string PowerDbSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;

struct DbParams {
    size: u32,
    ref_value: f32,
    min_db: f32,
    _pad: f32,
}
@group(0) @binding(2) var<uniform> params: DbParams;

@compute @workgroup_size(256)
fn power_to_db(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    // Convert power to dB: 10 * log10(power / ref_value), clamped to min_db
    let ref_val = max(params.ref_value, 1e-10);
    let ratio = max(A[idx], 1e-10) / ref_val;
    let db_val = 10.0 * log(ratio) / log(10.0);
    B[idx] = max(db_val, params.min_db);
}

@compute @workgroup_size(256)
fn db_to_power(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    // Convert dB to power: ref_value * 10^(dB / 10)
    let ref_val = max(params.ref_value, 1e-10);
    B[idx] = ref_val * pow(10.0, A[idx] / 10.0);
}
";

    /// <summary>
    /// Capsule squash operation (2-buffer: input, output).
    /// </summary>
    public const string CapsuleSquashSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct SquashParams {
    num_capsules: u32,
    capsule_dim: u32,
    epsilon: f32,
    _pad: u32,
}
@group(0) @binding(2) var<uniform> params: SquashParams;

@compute @workgroup_size(256)
fn squash(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.num_capsules) { return; }
    let off = c * params.capsule_dim;
    var sq: f32 = 0.0;
    for (var d: u32 = 0u; d < params.capsule_dim; d = d + 1u) {
        sq = sq + input[off + d] * input[off + d];
    }
    let denominator = (1.0 + sq) * (sqrt(sq) + params.epsilon);
    let scale = select(0.0, sq / denominator, denominator != 0.0);
    for (var d: u32 = 0u; d < params.capsule_dim; d = d + 1u) {
        output[off + d] = input[off + d] * scale;
    }
}
";

    /// <summary>
    /// Capsule predictions, weighted sum, and agreement (3-buffer: A, B, C).
    /// </summary>
    public const string CapsuleOpsSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct CapsParams {
    batch_size: u32,
    input_capsules: u32,
    output_capsules: u32,
    input_dim: u32,
    output_dim: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}
@group(0) @binding(3) var<uniform> params: CapsParams;

@compute @workgroup_size(256)
fn capsule_predictions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.input_capsules * params.output_capsules * params.output_dim;
    if (idx >= total) { return; }
    let od = idx % params.output_dim;
    let j = (idx / params.output_dim) % params.output_capsules;
    let i = (idx / (params.output_dim * params.output_capsules)) % params.input_capsules;
    let b = idx / (params.output_dim * params.output_capsules * params.input_capsules);
    var sum_val: f32 = 0.0;
    for (var id: u32 = 0u; id < params.input_dim; id = id + 1u) {
        sum_val = sum_val + A[(b * params.input_capsules + i) * params.input_dim + id]
                          * B[((i * params.output_capsules + j) * params.input_dim + id) * params.output_dim + od];
    }
    C[idx] = sum_val;
}

@compute @workgroup_size(256)
fn capsule_weighted_sum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.output_capsules * params.output_dim;
    if (idx >= total) { return; }
    let d = idx % params.output_dim;
    let j = (idx / params.output_dim) % params.output_capsules;
    let b = idx / (params.output_dim * params.output_capsules);
    var sum_val: f32 = 0.0;
    for (var i: u32 = 0u; i < params.input_capsules; i = i + 1u) {
        sum_val = sum_val + A[b * params.input_capsules * params.output_capsules + i * params.output_capsules + j]
                          * B[((b * params.input_capsules + i) * params.output_capsules + j) * params.output_dim + d];
    }
    C[idx] = sum_val;
}

@compute @workgroup_size(256)
fn capsule_agreement(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.input_capsules * params.output_capsules;
    if (idx >= total) { return; }
    let j = idx % params.output_capsules;
    let i = (idx / params.output_capsules) % params.input_capsules;
    let b = idx / (params.output_capsules * params.input_capsules);
    var dot_val: f32 = 0.0;
    for (var d: u32 = 0u; d < params.output_dim; d = d + 1u) {
        dot_val = dot_val + A[((b * params.input_capsules + i) * params.output_capsules + j) * params.output_dim + d]
                          * B[(b * params.output_capsules + j) * params.output_dim + d];
    }
    C[idx] = C[idx] + dot_val;
}
";

    /// <summary>
    /// Copy with offset support.
    /// </summary>
    public const string CopyOpsSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct CopyParams {
    length: u32,
    src_offset: u32,
    dst_offset: u32,
    _pad: u32,
}
@group(0) @binding(2) var<uniform> params: CopyParams;

@compute @workgroup_size(256)
fn copy_simple(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.length) { return; }
    output[idx] = input[idx];
}

@compute @workgroup_size(256)
fn copy_offset(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.length) { return; }
    output[params.dst_offset + idx] = input[params.src_offset + idx];
}
";

    /// <summary>
    /// 2:4 structured sparsity enforcement and decompression.
    /// </summary>
    public const string Sparse2x4Source = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read_write> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct Sparse2x4Params {
    M: u32,
    K: u32,
    sparse_K: u32,
    _pad: u32,
}
@group(0) @binding(3) var<uniform> params: Sparse2x4Params;

@compute @workgroup_size(256)
fn enforce_2x4_sparsity(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let blocks_per_row = params.K / 4u;
    let total_blocks = params.M * blocks_per_row;
    if (idx >= total_blocks) { return; }
    let row = idx / blocks_per_row;
    let blk = idx % blocks_per_row;
    let base_idx = row * params.K + blk * 4u;
    var vals: array<f32, 4>;
    var abs_v: array<f32, 4>;
    var idxs: array<u32, 4> = array<u32, 4>(0u, 1u, 2u, 3u);
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        vals[i] = A[base_idx + i];
        abs_v[i] = abs(vals[i]);
    }
    for (var sweep: u32 = 0u; sweep < 3u; sweep = sweep + 1u) {
        for (var j: u32 = 0u; j < 3u - sweep; j = j + 1u) {
            if (abs_v[j] < abs_v[j + 1u]) {
                let tv = abs_v[j]; abs_v[j] = abs_v[j + 1u]; abs_v[j + 1u] = tv;
                let ti = idxs[j]; idxs[j] = idxs[j + 1u]; idxs[j + 1u] = ti;
            }
        }
    }
    let s_off = row * params.sparse_K + blk * 2u;
    B[s_off] = vals[idxs[0]];
    B[s_off + 1u] = vals[idxs[1]];
    C[s_off] = bitcast<f32>(idxs[0]);
    C[s_off + 1u] = bitcast<f32>(idxs[1]);
}

@compute @workgroup_size(256)
fn decompress_2x4_sparse(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let blocks_per_row = params.K / 4u;
    let total_blocks = params.M * blocks_per_row;
    if (idx >= total_blocks) { return; }
    let row = idx / blocks_per_row;
    let blk = idx % blocks_per_row;
    let s_off = row * params.sparse_K + blk * 2u;
    let base_idx = row * params.K + blk * 4u;
    C[base_idx] = 0.0; C[base_idx + 1u] = 0.0;
    C[base_idx + 2u] = 0.0; C[base_idx + 3u] = 0.0;
    let col0 = bitcast<u32>(B[s_off]);
    let col1 = bitcast<u32>(B[s_off + 1u]);
    C[base_idx + col0] = A[s_off];
    C[base_idx + col1] = A[s_off + 1u];
}
";

    /// <summary>
    /// CSR sparse matrix-matrix multiply (5 buffers).
    /// </summary>
    public const string CsrSpMMSource = @"
@group(0) @binding(0) var<storage, read> csr_values: array<f32>;
@group(0) @binding(1) var<storage, read> csr_col_indices: array<f32>;
@group(0) @binding(2) var<storage, read> csr_row_ptrs: array<f32>;
@group(0) @binding(3) var<storage, read> dense_B: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

struct CsrParams {
    M: u32,
    K: u32,
    N: u32,
    nnz: u32,
}
@group(0) @binding(5) var<uniform> params: CsrParams;

@compute @workgroup_size(256)
fn csr_spmm(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.M * params.N;
    if (idx >= total) { return; }
    let row = idx / params.N;
    let j = idx % params.N;
    let start = bitcast<u32>(bitcast<i32>(csr_row_ptrs[row]));
    let end = bitcast<u32>(bitcast<i32>(csr_row_ptrs[row + 1u]));
    var sum_val: f32 = 0.0;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let col = bitcast<u32>(bitcast<i32>(csr_col_indices[i]));
        sum_val = sum_val + csr_values[i] * dense_B[col * params.N + j];
    }
    output[idx] = sum_val;
}
";

    /// <summary>
    /// CSR segmented reduction operations (4 buffers: col_indices, row_ptrs, input, output).
    /// </summary>
    public const string CsrSegmentedSource = @"
@group(0) @binding(0) var<storage, read> col_indices: array<f32>;
@group(0) @binding(1) var<storage, read> row_ptrs: array<f32>;
@group(0) @binding(2) var<storage, read> input: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

struct SegParams {
    M: u32,
    K: u32,
    N: u32,
    epsilon: f32,
}
@group(0) @binding(4) var<uniform> params: SegParams;

@compute @workgroup_size(256)
fn csr_segmented_max(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.M * params.N;
    if (idx >= total) { return; }
    let row = idx / params.N;
    let j = idx % params.N;
    let start = bitcast<u32>(bitcast<i32>(row_ptrs[row]));
    let end = bitcast<u32>(bitcast<i32>(row_ptrs[row + 1u]));
    if (start >= end) { output[idx] = 0.0; return; }
    var max_val: f32 = -3.402823e+38;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let col = bitcast<u32>(bitcast<i32>(col_indices[i]));
        max_val = max(max_val, input[col * params.N + j]);
    }
    output[idx] = max_val;
}

@compute @workgroup_size(256)
fn csr_segmented_min(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.M * params.N;
    if (idx >= total) { return; }
    let row = idx / params.N;
    let j = idx % params.N;
    let start = bitcast<u32>(bitcast<i32>(row_ptrs[row]));
    let end = bitcast<u32>(bitcast<i32>(row_ptrs[row + 1u]));
    if (start >= end) { output[idx] = 0.0; return; }
    var min_val: f32 = 3.402823e+38;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let col = bitcast<u32>(bitcast<i32>(col_indices[i]));
        min_val = min(min_val, input[col * params.N + j]);
    }
    output[idx] = min_val;
}

@compute @workgroup_size(256)
fn csr_segmented_stddev(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.M * params.N;
    if (idx >= total) { return; }
    let row = idx / params.N;
    let j = idx % params.N;
    let start = bitcast<u32>(bitcast<i32>(row_ptrs[row]));
    let end = bitcast<u32>(bitcast<i32>(row_ptrs[row + 1u]));
    let count = end - start;
    if (count == 0u) { output[idx] = 0.0; return; }
    var mean_val: f32 = 0.0;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let col = bitcast<u32>(bitcast<i32>(col_indices[i]));
        mean_val = mean_val + input[col * params.N + j];
    }
    mean_val = mean_val / f32(count);
    var var_val: f32 = 0.0;
    for (var i: u32 = start; i < end; i = i + 1u) {
        let col = bitcast<u32>(bitcast<i32>(col_indices[i]));
        let d = input[col * params.N + j] - mean_val;
        var_val = var_val + d * d;
    }
    output[idx] = sqrt(var_val / f32(count) + params.epsilon);
}
";

    /// <summary>
    /// Graph scatter-add edges (5 buffers: input, src_idx, tgt_idx, edge_vals, output).
    /// </summary>
    public const string ScatterEdgesSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> src_idx: array<f32>;
@group(0) @binding(2) var<storage, read> tgt_idx: array<f32>;
@group(0) @binding(3) var<storage, read> edge_vals: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

struct EdgeParams {
    num_nodes: u32,
    num_edges: u32,
    features: u32,
    has_edge_values: u32,
}
@group(0) @binding(5) var<uniform> params: EdgeParams;

@compute @workgroup_size(256)
fn scatter_add_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.num_nodes * params.features;
    if (idx >= total) { return; }
    let t = idx / params.features;
    let f = idx % params.features;
    var acc: f32 = 0.0;
    for (var e: u32 = 0u; e < params.num_edges; e = e + 1u) {
        let tgt = bitcast<u32>(bitcast<i32>(tgt_idx[e]));
        if (tgt >= params.num_nodes) { continue; }
        if (tgt == t) {
            let src = bitcast<u32>(bitcast<i32>(src_idx[e]));
            if (src >= params.num_nodes) { continue; }
            var w: f32 = 1.0;
            if (params.has_edge_values > 0u) {
                w = edge_vals[e];
            }
            acc = acc + input[src * params.features + f] * w;
        }
    }
    output[idx] = output[idx] + acc;
}
";

    /// <summary>
    /// 3D convolution kernel.
    /// </summary>
    public const string Conv3DSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> kernel: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct Conv3DParams {
    batch: u32, in_ch: u32, in_d: u32, in_h: u32, in_w: u32,
    out_ch: u32, out_d: u32, out_h: u32, out_w: u32,
    k_d: u32, k_h: u32, k_w: u32,
    s_d: u32, s_h: u32, s_w: u32,
    p_d: u32, p_h: u32, p_w: u32,
    dil_d: u32, dil_h: u32,
    dil_w: u32, _pad1: u32, _pad2: u32, _pad3: u32,
}
@group(0) @binding(3) var<uniform> params: Conv3DParams;

@compute @workgroup_size(256)
fn conv3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let out_spatial = params.out_d * params.out_h * params.out_w;
    let total = params.batch * params.out_ch * out_spatial;
    if (idx >= total) { return; }
    let ow = idx % params.out_w;
    let oh = (idx / params.out_w) % params.out_h;
    let od = (idx / (params.out_w * params.out_h)) % params.out_d;
    let oc = (idx / out_spatial) % params.out_ch;
    let n = idx / (out_spatial * params.out_ch);
    var sum_val: f32 = 0.0;
    for (var ic: u32 = 0u; ic < params.in_ch; ic = ic + 1u) {
        for (var kd: u32 = 0u; kd < params.k_d; kd = kd + 1u) {
            let id_s = i32(od * params.s_d + kd * params.dil_d) - i32(params.p_d);
            if (id_s < 0 || u32(id_s) >= params.in_d) { continue; }
            let id = u32(id_s);
            for (var kh: u32 = 0u; kh < params.k_h; kh = kh + 1u) {
                let ih_s = i32(oh * params.s_h + kh * params.dil_h) - i32(params.p_h);
                if (ih_s < 0 || u32(ih_s) >= params.in_h) { continue; }
                let ih = u32(ih_s);
                for (var kw: u32 = 0u; kw < params.k_w; kw = kw + 1u) {
                    let iw_s = i32(ow * params.s_w + kw * params.dil_w) - i32(params.p_w);
                    if (iw_s < 0 || u32(iw_s) >= params.in_w) { continue; }
                    let iw = u32(iw_s);
                    let in_idx = (((n * params.in_ch + ic) * params.in_d + id) * params.in_h + ih) * params.in_w + iw;
                    let k_idx = (((oc * params.in_ch + ic) * params.k_d + kd) * params.k_h + kh) * params.k_w + kw;
                    sum_val = sum_val + input[in_idx] * kernel[k_idx];
                }
            }
        }
    }
    output[idx] = sum_val;
}
";

    /// <summary>
    /// 3D max pooling kernel.
    /// </summary>
    public const string Pool3DSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Pool3DParams {
    batch: u32, channels: u32,
    in_d: u32, in_h: u32, in_w: u32,
    out_d: u32, out_h: u32, out_w: u32,
    k_d: u32, k_h: u32, k_w: u32,
    s_d: u32, s_h: u32, s_w: u32,
    _pad1: u32, _pad2: u32,
}
@group(0) @binding(2) var<uniform> params: Pool3DParams;

@compute @workgroup_size(256)
fn max_pool3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let out_spatial = params.out_d * params.out_h * params.out_w;
    let total = params.batch * params.channels * out_spatial;
    if (idx >= total) { return; }
    let ow = idx % params.out_w;
    let oh = (idx / params.out_w) % params.out_h;
    let od = (idx / (params.out_w * params.out_h)) % params.out_d;
    let nc = idx / out_spatial;
    var max_val: f32 = -3.402823e+38;
    for (var kd: u32 = 0u; kd < params.k_d; kd = kd + 1u) {
        let id = od * params.s_d + kd;
        if (id >= params.in_d) { continue; }
        for (var kh: u32 = 0u; kh < params.k_h; kh = kh + 1u) {
            let ih = oh * params.s_h + kh;
            if (ih >= params.in_h) { continue; }
            for (var kw: u32 = 0u; kw < params.k_w; kw = kw + 1u) {
                let iw = ow * params.s_w + kw;
                if (iw >= params.in_w) { continue; }
                max_val = max(max_val, input[(nc * params.in_d + id) * params.in_h * params.in_w + ih * params.in_w + iw]);
            }
        }
    }
    output[idx] = select(0.0, max_val, max_val > -3.402823e+38);
}
";

    /// <summary>
    /// 3D nearest neighbor upsample and backward.
    /// </summary>
    public const string Upsample3DSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Up3DParams {
    batch_channels: u32,
    in_d: u32, in_h: u32, in_w: u32,
    scale_d: u32, scale_h: u32, scale_w: u32,
    _pad: u32,
}
@group(0) @binding(2) var<uniform> params: Up3DParams;

@compute @workgroup_size(256)
fn nearest_upsample3d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let out_d = params.in_d * params.scale_d;
    let out_h = params.in_h * params.scale_h;
    let out_w = params.in_w * params.scale_w;
    let out_spatial = out_d * out_h * out_w;
    let total = params.batch_channels * out_spatial;
    if (idx >= total) { return; }
    let ow = idx % out_w;
    let oh = (idx / out_w) % out_h;
    let od = (idx / (out_w * out_h)) % out_d;
    let nc = idx / out_spatial;
    let id = od / params.scale_d;
    let ih = oh / params.scale_h;
    let iw = ow / params.scale_w;
    output[idx] = input[(nc * params.in_d + id) * params.in_h * params.in_w + ih * params.in_w + iw];
}

@compute @workgroup_size(256)
fn nearest_upsample3d_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let in_spatial = params.in_d * params.in_h * params.in_w;
    let total = params.batch_channels * in_spatial;
    if (idx >= total) { return; }
    let iw = idx % params.in_w;
    let ih = (idx / params.in_w) % params.in_h;
    let id = (idx / (params.in_w * params.in_h)) % params.in_d;
    let nc = idx / in_spatial;
    let out_d = params.in_d * params.scale_d;
    let out_h = params.in_h * params.scale_h;
    let out_w = params.in_w * params.scale_w;
    var sum_val: f32 = 0.0;
    for (var sd: u32 = 0u; sd < params.scale_d; sd = sd + 1u) {
        for (var sh: u32 = 0u; sh < params.scale_h; sh = sh + 1u) {
            for (var sw: u32 = 0u; sw < params.scale_w; sw = sw + 1u) {
                let od = id * params.scale_d + sd;
                let oh = ih * params.scale_h + sh;
                let ow = iw * params.scale_w + sw;
                sum_val = sum_val + input[(nc * out_d + od) * out_h * out_w + oh * out_w + ow];
            }
        }
    }
    output[idx] = sum_val;
}
";

    /// <summary>
    /// Bias gradient: sum over batch and spatial per channel (2 buffers: gradOutput, gradBias).
    /// </summary>
    public const string BiasGradSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read_write> grad_bias: array<f32>;

struct BiasGradParams {
    batch: u32,
    channels: u32,
    spatial: u32,
    _pad: u32,
}
@group(0) @binding(2) var<uniform> params: BiasGradParams;

@compute @workgroup_size(256)
fn bias_grad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.channels) { return; }
    var sum_val: f32 = 0.0;
    for (var n: u32 = 0u; n < params.batch; n = n + 1u) {
        for (var s: u32 = 0u; s < params.spatial; s = s + 1u) {
            sum_val = sum_val + grad_output[(n * params.channels + c) * params.spatial + s];
        }
    }
    grad_bias[c] = sum_val;
}
";

    /// <summary>
    /// Batch normalization training mode with running stats update.
    /// </summary>
    public const string BatchNormTrainingSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read> beta: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

struct BNTrainParams {
    batch: u32,
    channels: u32,
    spatial: u32,
    epsilon: f32,
    momentum: f32,
    training: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(4) var<uniform> params: BNTrainParams;

@compute @workgroup_size(256)
fn batch_norm_train(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.channels) { return; }
    let count = params.batch * params.spatial;
    var mean_val: f32 = 0.0;
    for (var n: u32 = 0u; n < params.batch; n = n + 1u) {
        for (var s: u32 = 0u; s < params.spatial; s = s + 1u) {
            mean_val = mean_val + input[(n * params.channels + c) * params.spatial + s];
        }
    }
    mean_val = mean_val / f32(count);
    var var_val: f32 = 0.0;
    for (var n: u32 = 0u; n < params.batch; n = n + 1u) {
        for (var s: u32 = 0u; s < params.spatial; s = s + 1u) {
            let d = input[(n * params.channels + c) * params.spatial + s] - mean_val;
            var_val = var_val + d * d;
        }
    }
    var_val = var_val / f32(count);
    let inv_std = 1.0 / sqrt(var_val + params.epsilon);
    for (var n: u32 = 0u; n < params.batch; n = n + 1u) {
        for (var s: u32 = 0u; s < params.spatial; s = s + 1u) {
            let i = (n * params.channels + c) * params.spatial + s;
            output[i] = gamma[c] * (input[i] - mean_val) * inv_std + beta[c];
        }
    }
}
";

    /// <summary>
    /// Per-element loss computation (3 buffers: predictions, targets, output).
    /// Used with GPU reduction for forward loss scalar computation.
    /// </summary>
    public const string LossElementSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct LEParams {
    size: u32,
    param1: f32,
    param2: f32,
    param3: f32,
}
@group(0) @binding(3) var<uniform> params: LEParams;

@compute @workgroup_size(256)
fn mse_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let d = A[idx] - B[idx];
    C[idx] = d * d;
}

@compute @workgroup_size(256)
fn bce_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let p = clamp(A[idx], 1e-7, 1.0 - 1e-7);
    let t = B[idx];
    C[idx] = -(t * log(p) + (1.0 - t) * log(1.0 - p));
}

@compute @workgroup_size(256)
fn mae_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    C[idx] = abs(A[idx] - B[idx]);
}

@compute @workgroup_size(256)
fn smooth_l1_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let d = abs(A[idx] - B[idx]);
    let beta = params.param1;
    C[idx] = select(d - 0.5 * beta, 0.5 * d * d / beta, d < beta);
}

@compute @workgroup_size(256)
fn huber_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let d = abs(A[idx] - B[idx]);
    let delta = params.param1;
    C[idx] = select(delta * (d - 0.5 * delta), 0.5 * d * d, d <= delta);
}

@compute @workgroup_size(256)
fn hinge_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    C[idx] = max(0.0, 1.0 - B[idx] * A[idx]);
}

@compute @workgroup_size(256)
fn squared_hinge_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let h = max(0.0, 1.0 - B[idx] * A[idx]);
    C[idx] = h * h;
}

@compute @workgroup_size(256)
fn logcosh_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    C[idx] = log(cosh(A[idx] - B[idx]));
}

@compute @workgroup_size(256)
fn poisson_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    C[idx] = exp(A[idx]) - B[idx] * A[idx];
}

@compute @workgroup_size(256)
fn exponential_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    C[idx] = exp(-B[idx] * A[idx]);
}

@compute @workgroup_size(256)
fn focal_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let p = clamp(A[idx], 1e-7, 1.0 - 1e-7);
    let t = B[idx];
    let pt = select(1.0 - p, p, t > 0.5);
    C[idx] = -params.param1 * pow(1.0 - pt, params.param2) * log(pt);
}

@compute @workgroup_size(256)
fn quantile_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let d = B[idx] - A[idx];
    C[idx] = select((params.param1 - 1.0) * d, params.param1 * d, d >= 0.0);
}

@compute @workgroup_size(256)
fn modified_huber_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let y = B[idx] * A[idx];
    let h = max(0.0, 1.0 - y);
    C[idx] = select(-4.0 * y, h * h, y >= -1.0);
}

@compute @workgroup_size(256)
fn categorical_ce_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let p = clamp(A[idx], 1e-7, 1.0);
    C[idx] = -B[idx] * log(p);
}

@compute @workgroup_size(256)
fn charbonnier_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let d = A[idx] - B[idx];
    let eps = params.param1;
    C[idx] = sqrt(d * d + eps * eps);
}

@compute @workgroup_size(256)
fn elastic_net_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let d = A[idx] - B[idx];
    C[idx] = params.param1 * abs(d) + params.param2 * d * d;
}
";

    /// <summary>
    /// Cross-entropy forward: per-batch softmax + NLL (3 buffers: predictions, targets, output).
    /// </summary>
    public const string CrossEntropyForwardSource = @"
@group(0) @binding(0) var<storage, read> predictions: array<f32>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct CEFwdParams {
    batch_size: u32,
    num_classes: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(3) var<uniform> params: CEFwdParams;

@compute @workgroup_size(256)
fn cross_entropy_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.batch_size) { return; }
    let target_i = bitcast<i32>(targets[b]);
    if (target_i < 0 || u32(target_i) >= params.num_classes) {
        output[b] = wgsl_f32_bits(0x7fc00000u);
        return;
    }
    let tgt = u32(target_i);
    let base = b * params.num_classes;
    var max_val: f32 = -3.402823e+38;
    for (var c: u32 = 0u; c < params.num_classes; c = c + 1u) {
        max_val = max(max_val, predictions[base + c]);
    }
    var sum_exp: f32 = 0.0;
    for (var c: u32 = 0u; c < params.num_classes; c = c + 1u) {
        sum_exp = sum_exp + exp(predictions[base + c] - max_val);
    }
    output[b] = -(predictions[base + tgt] - max_val - log(sum_exp));
}
";

    /// <summary>
    /// Triplet and contrastive loss (4 buffers: A, B, C/labels, output).
    /// </summary>
    public const string TripletContrastiveSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read> C: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

struct TCParams {
    batch_size: u32,
    embedding_dim: u32,
    margin: f32,
    _pad: u32,
}
@group(0) @binding(4) var<uniform> params: TCParams;

@compute @workgroup_size(256)
fn triplet_loss_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.batch_size) { return; }
    var dp: f32 = 0.0;
    var dn: f32 = 0.0;
    for (var f: u32 = 0u; f < params.embedding_dim; f = f + 1u) {
        let da_p = A[b * params.embedding_dim + f] - B[b * params.embedding_dim + f];
        dp = dp + da_p * da_p;
        let da_n = A[b * params.embedding_dim + f] - C[b * params.embedding_dim + f];
        dn = dn + da_n * da_n;
    }
    output[b] = max(0.0, sqrt(dp) - sqrt(dn) + params.margin);
}

@compute @workgroup_size(256)
fn contrastive_loss_elem(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.batch_size) { return; }
    var dist: f32 = 0.0;
    for (var f: u32 = 0u; f < params.embedding_dim; f = f + 1u) {
        let d = A[b * params.embedding_dim + f] - B[b * params.embedding_dim + f];
        dist = dist + d * d;
    }
    dist = sqrt(dist);
    let label = C[b];
    let hinge = max(0.0, params.margin - dist);
    // Label 0 is a similar pair (pulled together), 1 a dissimilar one (pushed past the margin), as CUDA and OpenCL.
    output[b] = 0.5 * ((1.0 - label) * dist * dist + label * hinge * hinge);
}

@compute @workgroup_size(256)
fn triplet_loss_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.embedding_dim;
    if (idx >= total) { return; }
    let b = idx / params.embedding_dim;
    let f = idx % params.embedding_dim;
    let a_val = A[idx];
    let p_val = B[idx];
    let n_val = C[idx];
    var dp: f32 = 0.0;
    var dn: f32 = 0.0;
    for (var ff: u32 = 0u; ff < params.embedding_dim; ff = ff + 1u) {
        let da_p = A[b * params.embedding_dim + ff] - B[b * params.embedding_dim + ff];
        dp = dp + da_p * da_p;
        let da_n = A[b * params.embedding_dim + ff] - C[b * params.embedding_dim + ff];
        dn = dn + da_n * da_n;
    }
    let loss = sqrt(dp) - sqrt(dn) + params.margin;
    if (loss <= 0.0) { output[idx] = 0.0; return; }
    let inv_dp = select(0.0, 1.0 / sqrt(dp), dp > 1e-10);
    let inv_dn = select(0.0, 1.0 / sqrt(dn), dn > 1e-10);
    output[idx] = ((a_val - p_val) * inv_dp - (a_val - n_val) * inv_dn) / f32(params.batch_size);
}

@compute @workgroup_size(256)
fn triplet_grad_positive(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.embedding_dim;
    if (idx >= total) { return; }
    let b = idx / params.embedding_dim;
    let a_val = A[idx];
    let p_val = B[idx];
    var dp: f32 = 0.0;
    var dn: f32 = 0.0;
    for (var ff: u32 = 0u; ff < params.embedding_dim; ff = ff + 1u) {
        let da_p = A[b * params.embedding_dim + ff] - B[b * params.embedding_dim + ff];
        dp = dp + da_p * da_p;
        let da_n = A[b * params.embedding_dim + ff] - C[b * params.embedding_dim + ff];
        dn = dn + da_n * da_n;
    }
    let loss = sqrt(dp) - sqrt(dn) + params.margin;
    if (loss <= 0.0) { output[idx] = 0.0; return; }
    let inv_dp = select(0.0, 1.0 / sqrt(dp), dp > 1e-10);
    // gradPositive = -(a - p) / ||a - p|| / batch_size = (p - a) / ||a - p|| / batch_size
    output[idx] = -(a_val - p_val) * inv_dp / f32(params.batch_size);
}

@compute @workgroup_size(256)
fn triplet_grad_negative(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.embedding_dim;
    if (idx >= total) { return; }
    let b = idx / params.embedding_dim;
    let a_val = A[idx];
    let n_val = C[idx];
    var dp: f32 = 0.0;
    var dn: f32 = 0.0;
    for (var ff: u32 = 0u; ff < params.embedding_dim; ff = ff + 1u) {
        let da_p = A[b * params.embedding_dim + ff] - B[b * params.embedding_dim + ff];
        dp = dp + da_p * da_p;
        let da_n = A[b * params.embedding_dim + ff] - C[b * params.embedding_dim + ff];
        dn = dn + da_n * da_n;
    }
    let loss = sqrt(dp) - sqrt(dn) + params.margin;
    if (loss <= 0.0) { output[idx] = 0.0; return; }
    let inv_dn = select(0.0, 1.0 / sqrt(dn), dn > 1e-10);
    // gradNegative = (a - n) / ||a - n|| / batch_size
    output[idx] = (a_val - n_val) * inv_dn / f32(params.batch_size);
}

@compute @workgroup_size(256)
fn contrastive_loss_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.embedding_dim;
    if (idx >= total) { return; }
    let b = idx / params.embedding_dim;
    let f = idx % params.embedding_dim;
    var dist: f32 = 0.0;
    for (var ff: u32 = 0u; ff < params.embedding_dim; ff = ff + 1u) {
        let d = A[b * params.embedding_dim + ff] - B[b * params.embedding_dim + ff];
        dist = dist + d * d;
    }
    dist = sqrt(dist);
    let label = C[b];
    let diff = A[idx] - B[idx];
    var coeff: f32 = 1.0 - label;
    let hinge = params.margin - dist;
    if (hinge > 0.0 && dist > 1e-7) {
        coeff = coeff - label * hinge / dist;
    }
    output[idx] = coeff * diff / f32(params.batch_size);
}
";

    /// <summary>
    /// Top-K selection kernel (3 buffers: input, values_out, indices_out).
    /// </summary>
    public const string TopKSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> values: array<f32>;
@group(0) @binding(2) var<storage, read_write> indices: array<f32>;

struct TopKParams {
    outer_size: u32,
    reduce_size: u32,
    k: u32,
    _pad: u32,
}
@group(0) @binding(3) var<uniform> params: TopKParams;

@compute @workgroup_size(256)
fn topk_select(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.outer_size) { return; }
    let base = b * params.reduce_size;
    let out_base = b * params.k;
    // Selection sort for top-K (optimal for small K)
    for (var j: u32 = 0u; j < params.k && j < params.reduce_size; j = j + 1u) {
        var best_val: f32 = -3.402823e+38;
        var best_idx: u32 = 0u;
        for (var c: u32 = 0u; c < params.reduce_size; c = c + 1u) {
            let v = input[base + c];
            var already_selected = false;
            for (var prev: u32 = 0u; prev < j; prev = prev + 1u) {
                if (bitcast<u32>(bitcast<i32>(indices[out_base + prev])) == c) {
                    already_selected = true;
                    break;
                }
            }
            if (!already_selected && v > best_val) {
                best_val = v;
                best_idx = c;
            }
        }
        values[out_base + j] = best_val;
        indices[out_base + j] = bitcast<f32>(best_idx);
    }
}
";

    /// <summary>
    /// Complex matrix-vector multiplication (4 buffers: matReal, matImag, vec, output).
    /// vec contains interleaved [vecReal(dim), vecImag(dim)] per batch.
    /// output contains interleaved [outReal(dim), outImag(dim)] per batch.
    /// </summary>
    public const string ComplexMatVecSource = @"
@group(0) @binding(0) var<storage, read> mat_real: array<f32>;
@group(0) @binding(1) var<storage, read> mat_imag: array<f32>;
@group(0) @binding(2) var<storage, read> vec_real: array<f32>;
@group(0) @binding(3) var<storage, read> vec_imag: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_real: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_imag: array<f32>;

struct CMVParams {
    batch_size: u32,
    dim: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(6) var<uniform> params: CMVParams;

@compute @workgroup_size(256)
fn complex_mat_vec(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.dim;
    if (idx >= total) { return; }
    let b = idx / params.dim;
    let r = idx % params.dim;
    var re: f32 = 0.0;
    var im: f32 = 0.0;
    for (var c: u32 = 0u; c < params.dim; c = c + 1u) {
        let m_idx = r * params.dim + c;
        let v_idx = b * params.dim + c;
        let vr = vec_real[v_idx];
        let vi = vec_imag[v_idx];
        re = re + mat_real[m_idx] * vr - mat_imag[m_idx] * vi;
        im = im + mat_real[m_idx] * vi + mat_imag[m_idx] * vr;
    }
    out_real[b * params.dim + r] = re;
    out_imag[b * params.dim + r] = im;
}
";

    /// <summary>
    /// Poincare exponential map kernel.
    /// </summary>
    public const string PoincareExpMapSource = @"
@group(0) @binding(0) var<storage, read> base_pt: array<f32>;
@group(0) @binding(1) var<storage, read> tangent: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct PEMParams {
    batch_size: u32,
    dim: u32,
    curvature: f32,
    _pad: u32,
}
@group(0) @binding(3) var<uniform> params: PEMParams;

@compute @workgroup_size(256)
fn poincare_exp_map(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    if (b >= params.batch_size) { return; }
    let off = b * params.dim;
    var bp_sq: f32 = 0.0;
    var t_norm: f32 = 0.0;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
        bp_sq = bp_sq + base_pt[off + d] * base_pt[off + d];
        t_norm = t_norm + tangent[off + d] * tangent[off + d];
    }
    t_norm = sqrt(t_norm);
    let conformal = 2.0 / (1.0 - params.curvature * bp_sq + 1e-10);
    let th = tanh(conformal * t_norm / 2.0);
    let scale = select(th / (t_norm * sqrt(params.curvature)), 0.0, t_norm <= 1e-10);
    var s_sq: f32 = 0.0;
    var bs: f32 = 0.0;
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
        let sd = tangent[off + d] * scale;
        s_sq = s_sq + sd * sd;
        bs = bs + base_pt[off + d] * sd;
    }
    let den = max(1.0 + 2.0 * params.curvature * bs + params.curvature * params.curvature * bp_sq * s_sq, 1e-10);
    for (var d: u32 = 0u; d < params.dim; d = d + 1u) {
        let sd = tangent[off + d] * scale;
        output[off + d] = ((1.0 + 2.0 * params.curvature * bs + params.curvature * s_sq) * base_pt[off + d]
                          + (1.0 - params.curvature * bp_sq) * sd) / den;
    }
}
";

    /// <summary>
    /// Homeostasis and weight clamping kernel for STDP post-processing (2 buffers: weights in/out).
    /// </summary>
    public const string HomeostasisClampSource = @"
@group(0) @binding(0) var<storage, read_write> weights: array<f32>;
@group(0) @binding(1) var<storage, read> dummy: array<f32>;

struct HCParams {
    size: u32,
    homeostasis_rate: f32,
    min_weight: f32,
    max_weight: f32,
}
@group(0) @binding(2) var<uniform> params: HCParams;

@compute @workgroup_size(256)
fn homeostasis_clamp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    var w = weights[idx];
    w = w + params.homeostasis_rate * (0.5 - w);
    w = max(params.min_weight, min(params.max_weight, w));
    weights[idx] = w;
}
";

    /// <summary>
    /// Threshold step kernel: outputs 1.0 if input > threshold, else 0.0 (2 buffers: input, spikes_output).
    /// </summary>
    public const string ThresholdStepSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> spikes: array<f32>;

struct ThreshParams {
    size: u32,
    threshold: f32,
    _pad1: f32,
    _pad2: f32,
}
@group(0) @binding(2) var<uniform> params: ThreshParams;

@compute @workgroup_size(256)
fn threshold_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    spikes[idx] = select(0.0, 1.0, input[idx] > params.threshold);
}
";

    /// <summary>
    /// Philox counter-based RNG kernel for GPU random number generation.
    /// </summary>
    public const string PhiloxRngSource = @"
@group(0) @binding(0) var<storage, read_write> output: array<f32>;

struct RngParams {
    size: u32,
    seed_lo: u32,
    seed_hi: u32,
    mode: u32,     // 0=uniform, 1=normal, 2=bernoulli_mask
    min_val: f32,
    max_val: f32,  // For bernoulli: 1-dropout_rate threshold
    mean: f32,
    std_dev: f32,
}
@group(0) @binding(1) var<uniform> params: RngParams;

fn mulhi(a: u32, b: u32) -> u32 {
    // 32x32->64 multiply high using 16-bit halves: (aH*bH)<<32 + (aH*bL + aL*bH)<<16 + aL*bL
    let aL = a & 0xFFFFu;
    let aH = a >> 16u;
    let bL = b & 0xFFFFu;
    let bH = b >> 16u;
    let ll = aL * bL;
    let lh = aL * bH;
    let hl = aH * bL;
    let hh = aH * bH;
    let mid = (ll >> 16u) + (lh & 0xFFFFu) + (hl & 0xFFFFu);
    return hh + (lh >> 16u) + (hl >> 16u) + (mid >> 16u);
}

// One Philox4x32 round: words 0 and 2 are multiplied, and the high halves are mixed with words 1 and 3 and the key.
// Without words 1 and 3 the round is not a bijection of the counter and its outputs are biased (a 30% dropout mask
// kept 67.3% of its elements).
fn philox_round(c: vec4<u32>, key0: u32, key1: u32) -> vec4<u32> {
    let M0: u32 = 0xD2511F53u;
    let M1: u32 = 0xCD9E8D57u;
    let lo0 = c.x * M0;
    let hi0 = mulhi(c.x, M0);
    let lo1 = c.z * M1;
    let hi1 = mulhi(c.z, M1);
    return vec4<u32>(hi1 ^ c.y ^ key0, lo1, hi0 ^ c.w ^ key1, lo0);
}

fn philox4x32(counter: vec4<u32>, key: vec2<u32>) -> vec4<u32> {
    var c = counter;
    var k = key;
    for (var i: u32 = 0u; i < 10u; i = i + 1u) {
        c = philox_round(c, k.x, k.y);
        k.x = k.x + 0x9E3779B9u;
        k.y = k.y + 0xBB67AE85u;
    }
    return c;
}

fn u32_to_f32_01(x: u32) -> f32 {
    return f32(x >> 8u) / 16777216.0;
}

@compute @workgroup_size(256)
fn gpu_random(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let block = idx / 4u;
    let lane = idx % 4u;
    let counter = vec4<u32>(block, 0u, 0u, 0u);
    let key = vec2<u32>(params.seed_lo, params.seed_hi);
    let rand = philox4x32(counter, key);
    let u = u32_to_f32_01(rand[lane]);
    if (params.mode == 0u) {
        let seed = params.seed_lo ^ params.seed_hi;
        let state = idx * 747796405u + seed + 2891336453u;
        let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        let sample = (word >> 22u) ^ word;
        let uniform = f32(sample >> 8u) * (1.0 / 16777216.0);
        output[idx] = fma(uniform, params.max_val - params.min_val, params.min_val);
    } else if (params.mode == 1u) {
        // Normal via Box-Muller (use pairs)
        let pair_idx = idx / 2u;
        let pair_block = pair_idx / 2u;
        let pair_lane = pair_idx % 2u;
        let pc = vec4<u32>(pair_block, 1u, 0u, 0u);
        let pr = philox4x32(pc, key);
        let u1 = max(u32_to_f32_01(pr[pair_lane * 2u]), 1e-10);
        let u2 = u32_to_f32_01(pr[pair_lane * 2u + 1u]);
        let mag = params.std_dev * sqrt(-2.0 * log(u1));
        if (idx % 2u == 0u) {
            output[idx] = mag * cos(6.283185307 * u2) + params.mean;
        } else {
            output[idx] = mag * sin(6.283185307 * u2) + params.mean;
        }
    } else {
        // Bernoulli mask: 1 if u >= threshold, else 0
        output[idx] = select(0.0, 1.0, u >= params.max_val);
    }
}
";

    /// <summary>
    /// Strided slice/scatter kernels for RNN timestep operations.
    /// Extracts or inserts non-contiguous slices from/to batched sequence tensors.
    /// </summary>
    public const string StridedSliceSource = @"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

struct SliceParams {
    batch: u32,
    inner_size: u32,
    src_stride: u32,  // stride between batches in source
    dst_stride: u32,  // stride between batches in dest
    src_offset: u32,  // offset within each batch in source
    dst_offset: u32,  // offset within each batch in dest
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(2) var<uniform> params: SliceParams;

@compute @workgroup_size(256)
fn strided_slice(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch * params.inner_size;
    if (idx >= total) { return; }
    let b = idx / params.inner_size;
    let i = idx % params.inner_size;
    dst[b * params.dst_stride + params.dst_offset + i] = src[b * params.src_stride + params.src_offset + i];
}
";

    /// <summary>
    /// 2D strided copy with arbitrary column offset.
    /// </summary>
    public const string Copy2DStridedSource = @"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;

struct Copy2DParams {
    num_rows: u32,
    src_cols: u32,
    dst_total_cols: u32,
    dst_col_offset: u32,
}
@group(0) @binding(2) var<uniform> params: Copy2DParams;

@compute @workgroup_size(256)
fn copy_2d_strided_offset(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.num_rows * params.src_cols;
    if (idx >= total) { return; }
    let r = idx / params.src_cols;
    let c = idx % params.src_cols;
    dst[r * params.dst_total_cols + params.dst_col_offset + c] = src[r * params.src_cols + c];
}
";

    /// <summary>
    /// Interleave/deinterleave kernels for packing two arrays into alternating pairs.
    /// </summary>
    public const string InterleaveSource = @"
@group(0) @binding(0) var<storage, read> a_data: array<f32>;
@group(0) @binding(1) var<storage, read> b_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_data: array<f32>;

struct InterlParams {
    count: u32,
    mode: u32,  // 0=interleave(a,b->out), 1=deinterleave_a(src->out), 2=deinterleave_b(src->out)
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(3) var<uniform> params: InterlParams;

@compute @workgroup_size(256)
fn interleave_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.count) { return; }
    if (params.mode == 0u) {
        // Interleave: out[i*2] = a[i], out[i*2+1] = b[i]
        out_data[idx * 2u] = a_data[idx];
        out_data[idx * 2u + 1u] = b_data[idx];
    } else if (params.mode == 1u) {
        // Deinterleave A: out[i] = a_data[i*2] (a_data is the interleaved source)
        out_data[idx] = a_data[idx * 2u];
    } else {
        // Deinterleave B: out[i] = a_data[i*2+1] (a_data is the interleaved source)
        out_data[idx] = a_data[idx * 2u + 1u];
    }
}
";

    /// <summary>
    /// BatchNorm statistics kernel: computes per-channel mean and variance on GPU.
    /// </summary>
    public const string BatchNormStatsSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_mean: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_var: array<f32>;

struct BNStatsParams {
    batch: u32,
    channels: u32,
    spatial: u32,
    _pad: u32,
}
@group(0) @binding(3) var<uniform> params: BNStatsParams;

@compute @workgroup_size(256)
fn batch_norm_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.channels) { return; }
    let count = params.batch * params.spatial;
    var sum_val: f32 = 0.0;
    for (var n: u32 = 0u; n < params.batch; n = n + 1u) {
        for (var s: u32 = 0u; s < params.spatial; s = s + 1u) {
            sum_val = sum_val + input[(n * params.channels + c) * params.spatial + s];
        }
    }
    let mean_val = sum_val / f32(count);
    out_mean[c] = mean_val;
    var var_val: f32 = 0.0;
    for (var n: u32 = 0u; n < params.batch; n = n + 1u) {
        for (var s: u32 = 0u; s < params.spatial; s = s + 1u) {
            let d = input[(n * params.channels + c) * params.spatial + s] - mean_val;
            var_val = var_val + d * d;
        }
    }
    out_var[c] = var_val / f32(count);
}
";

    /// <summary>
    /// LAMB update norm kernel: computes Adam update vector norm on GPU.
    /// </summary>
    public const string LambNormSource = @"
@group(0) @binding(0) var<storage, read> m_buf: array<f32>;
@group(0) @binding(1) var<storage, read> v_buf: array<f32>;
@group(0) @binding(2) var<storage, read> grad_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> update_sq: array<f32>;

struct LambNormParams {
    size: u32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    bc1: f32,
    bc2: f32,
    weight_decay: f32,
    _pad: f32,
}
@group(0) @binding(4) var<uniform> params: LambNormParams;

@compute @workgroup_size(256)
fn lamb_update_sq(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let m_hat = (params.beta1 * m_buf[idx] + (1.0 - params.beta1) * grad_buf[idx]) / params.bc1;
    let v_hat = (params.beta2 * v_buf[idx] + (1.0 - params.beta2) * grad_buf[idx] * grad_buf[idx]) / params.bc2;
    let u = m_hat / (sqrt(v_hat) + params.epsilon);
    update_sq[idx] = u * u;
}
";

    /// <summary>
    /// One-hot encoding kernel: converts integer-encoded labels to one-hot vectors.
    /// </summary>
    public const string OneHotSource = @"
@group(0) @binding(0) var<storage, read> targets: array<f32>;
@group(0) @binding(1) var<storage, read_write> one_hot: array<f32>;

struct OneHotParams {
    batch_size: u32,
    num_classes: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(2) var<uniform> params: OneHotParams;

@compute @workgroup_size(256)
fn one_hot_encode(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.num_classes;
    if (idx >= total) { return; }
    let b = idx / params.num_classes;
    let c = idx % params.num_classes;
    let tgt = bitcast<u32>(bitcast<i32>(targets[b]));
    one_hot[idx] = select(0.0, 1.0, c == tgt);
}
";

    /// <summary>
    /// BatchNorm EMA update kernel: updates running mean/var in-place on GPU and computes saveInvVar.
    /// running_mean = (1-momentum)*running_mean + momentum*batch_mean
    /// running_var  = (1-momentum)*running_var  + momentum*batch_var
    /// save_inv_var = 1/sqrt(batch_var + epsilon)
    /// Also copies batch_mean to save_mean.
    /// </summary>
    public const string BatchNormEmaSource = @"
@group(0) @binding(0) var<storage, read> batch_mean: array<f32>;
@group(0) @binding(1) var<storage, read> batch_var: array<f32>;
@group(0) @binding(2) var<storage, read_write> running_mean: array<f32>;
@group(0) @binding(3) var<storage, read_write> running_var: array<f32>;
@group(0) @binding(4) var<storage, read_write> save_mean: array<f32>;
@group(0) @binding(5) var<storage, read_write> save_inv_var: array<f32>;

struct EmaParams {
    channels: u32,
    _pad1: u32,
    momentum: f32,
    epsilon: f32,
}
@group(0) @binding(6) var<uniform> params: EmaParams;

@compute @workgroup_size(256)
fn batch_norm_ema(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.channels) { return; }
    let bm = batch_mean[idx];
    let bv = batch_var[idx];
    let mom = params.momentum;
    running_mean[idx] = (1.0 - mom) * running_mean[idx] + mom * bm;
    running_var[idx]  = (1.0 - mom) * running_var[idx]  + mom * bv;
    save_mean[idx] = bm;
    save_inv_var[idx] = 1.0 / sqrt(bv + params.epsilon);
}
";

    /// <summary>
    /// Gets all kernel sources combined.
    /// </summary>

    /// <summary>
    /// Locally connected convolution 2D - per-position weights (unshared convolution).
    /// Weight layout: [outH, outW, outC, inC, kH, kW]
    /// </summary>
    public const string LocallyConnectedConv2DSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct LCParams {
    batch_size: u32,
    in_channels: u32,
    out_channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
}
@group(0) @binding(3) var<uniform> params: LCParams;

@compute @workgroup_size(8, 8, 1)
fn locally_connected_conv2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_x = gid.x;
    let out_y = gid.y;
    let out_c = gid.z % params.out_channels;
    let batch = gid.z / params.out_channels;

    if (out_x >= params.out_width || out_y >= params.out_height || batch >= params.batch_size) {
        return;
    }

    var acc: f32 = 0.0;
    let kernel_size = params.in_channels * params.kernel_height * params.kernel_width;
    let w_base = ((out_y * params.out_width + out_x) * params.out_channels + out_c) * kernel_size;

    for (var ic: u32 = 0u; ic < params.in_channels; ic = ic + 1u) {
        for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
            for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
                let in_y = i32(out_y * params.stride_h + ky);
                let in_x = i32(out_x * params.stride_w + kx);
                if (in_y >= 0 && in_y < i32(params.in_height) && in_x >= 0 && in_x < i32(params.in_width)) {
                    let in_idx = batch * params.in_channels * params.in_height * params.in_width
                               + ic * params.in_height * params.in_width
                               + u32(in_y) * params.in_width + u32(in_x);
                    let w_idx = w_base + ic * params.kernel_height * params.kernel_width
                              + ky * params.kernel_width + kx;
                    acc = acc + input[in_idx] * weights[w_idx];
                }
            }
        }
    }

    let out_idx = batch * params.out_channels * params.out_height * params.out_width
                + out_c * params.out_height * params.out_width
                + out_y * params.out_width + out_x;
    output[out_idx] = acc;
}
";

    /// <summary>
    /// Locally connected conv2d backward input.
    /// </summary>
    public const string LocallyConnectedConv2DBackwardInputSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

struct LCParams {
    batch_size: u32,
    in_channels: u32,
    out_channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
}
@group(0) @binding(3) var<uniform> params: LCParams;

@compute @workgroup_size(8, 8, 1)
fn lc_backward_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let in_x = gid.x;
    let in_y = gid.y;
    let ic = gid.z % params.in_channels;
    let batch = gid.z / params.in_channels;

    if (in_x >= params.in_width || in_y >= params.in_height || batch >= params.batch_size) {
        return;
    }

    var acc: f32 = 0.0;
    let kernel_size = params.in_channels * params.kernel_height * params.kernel_width;
    for (var oc: u32 = 0u; oc < params.out_channels; oc = oc + 1u) {
        for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
            for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
                let out_y_check = i32(in_y) - i32(ky);
                let out_x_check = i32(in_x) - i32(kx);
                if (out_y_check >= 0 && out_x_check >= 0 &&
                    out_y_check % i32(params.stride_h) == 0 && out_x_check % i32(params.stride_w) == 0) {
                    let out_y = u32(out_y_check) / params.stride_h;
                    let out_x = u32(out_x_check) / params.stride_w;
                    if (out_y < params.out_height && out_x < params.out_width) {
                        let go_idx = batch * params.out_channels * params.out_height * params.out_width
                                   + oc * params.out_height * params.out_width
                                   + out_y * params.out_width + out_x;
                        let w_base = ((out_y * params.out_width + out_x) * params.out_channels + oc) * kernel_size;
                        let w_idx = w_base + ic * params.kernel_height * params.kernel_width
                                  + ky * params.kernel_width + kx;
                        acc = acc + grad_output[go_idx] * weights[w_idx];
                    }
                }
            }
        }
    }

    let gi_idx = batch * params.in_channels * params.in_height * params.in_width
               + ic * params.in_height * params.in_width
               + in_y * params.in_width + in_x;
    grad_input[gi_idx] = acc;
}
";

    /// <summary>
    /// Locally connected conv2d backward weights.
    /// </summary>
    public const string LocallyConnectedConv2DBackwardWeightsSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_weights: array<f32>;

struct LCParams {
    batch_size: u32,
    in_channels: u32,
    out_channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
}
@group(0) @binding(3) var<uniform> params: LCParams;

@compute @workgroup_size(256)
fn lc_backward_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let kernel_size = params.in_channels * params.kernel_height * params.kernel_width;
    let total = params.out_height * params.out_width * params.out_channels * kernel_size;
    if (idx >= total) { return; }

    let kw = idx % params.kernel_width;
    let kh = (idx / params.kernel_width) % params.kernel_height;
    let ic = (idx / (params.kernel_width * params.kernel_height)) % params.in_channels;
    let oc = (idx / kernel_size) % params.out_channels;
    let spatial_idx = idx / (params.out_channels * kernel_size);
    let out_y = spatial_idx / params.out_width;
    let out_x = spatial_idx % params.out_width;

    var acc: f32 = 0.0;
    for (var n: u32 = 0u; n < params.batch_size; n = n + 1u) {
        let in_y = i32(out_y * params.stride_h + kh);
        let in_x = i32(out_x * params.stride_w + kw);
        if (in_y >= 0 && in_y < i32(params.in_height) && in_x >= 0 && in_x < i32(params.in_width)) {
            let in_idx = n * params.in_channels * params.in_height * params.in_width
                       + ic * params.in_height * params.in_width
                       + u32(in_y) * params.in_width + u32(in_x);
            let go_idx = n * params.out_channels * params.out_height * params.out_width
                       + oc * params.out_height * params.out_width
                       + out_y * params.out_width + out_x;
            acc = acc + input[in_idx] * grad_output[go_idx];
        }
    }
    grad_weights[idx] = acc;
}
";


    /// <summary>
    /// Deformable convolution 2D with offset-based sampling and bilinear interpolation.
    /// offsets layout: [batch, deformGroups, 2, kH, kW, outH, outW] (2 = dy, dx)
    /// mask layout:    [batch, deformGroups, kH, kW, outH, outW] (optional modulation)
    /// </summary>
    public const string DeformableConv2DSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> offsets: array<f32>;
@group(0) @binding(3) var<storage, read> mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;

struct DeformConvParams {
    batch_size: u32, in_channels: u32, out_channels: u32,
    in_height: u32, in_width: u32, out_height: u32, out_width: u32,
    kernel_height: u32, kernel_width: u32,
    stride_h: u32, stride_w: u32, pad_h: u32, pad_w: u32,
    dilation_h: u32, dilation_w: u32,
    groups: u32, deform_groups: u32, has_mask: u32,
    _pad0: u32, _pad1: u32,
}
@group(0) @binding(5) var<uniform> params: DeformConvParams;

fn bilinear_sample(n: u32, c: u32, y: f32, x: f32) -> f32 {
    let h = i32(params.in_height);
    let w = i32(params.in_width);
    let y0 = i32(floor(y));
    let x0 = i32(floor(x));
    let y1 = y0 + 1;
    let x1 = x0 + 1;
    let ly = y - f32(y0);
    let lx = x - f32(x0);
    let hy = 1.0 - ly;
    let hx = 1.0 - lx;
    var val: f32 = 0.0;
    let base = n * params.in_channels * params.in_height * params.in_width
             + c * params.in_height * params.in_width;
    if (y0 >= 0 && y0 < h && x0 >= 0 && x0 < w) { val = val + hy * hx * input[base + u32(y0) * params.in_width + u32(x0)]; }
    if (y0 >= 0 && y0 < h && x1 >= 0 && x1 < w) { val = val + hy * lx * input[base + u32(y0) * params.in_width + u32(x1)]; }
    if (y1 >= 0 && y1 < h && x0 >= 0 && x0 < w) { val = val + ly * hx * input[base + u32(y1) * params.in_width + u32(x0)]; }
    if (y1 >= 0 && y1 < h && x1 >= 0 && x1 < w) { val = val + ly * lx * input[base + u32(y1) * params.in_width + u32(x1)]; }
    return val;
}

@compute @workgroup_size(256)
fn deformable_conv2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.out_channels * params.out_height * params.out_width;
    if (idx >= total) { return; }

    let ow = idx % params.out_width;
    let oh = (idx / params.out_width) % params.out_height;
    let oc = (idx / (params.out_width * params.out_height)) % params.out_channels;
    let n = idx / (params.out_width * params.out_height * params.out_channels);

    let in_ch_per_g = params.in_channels / params.groups;
    let out_ch_per_g = params.out_channels / params.groups;
    let g = oc / out_ch_per_g;
    let in_ch_per_dg = params.in_channels / params.deform_groups;
    var acc: f32 = 0.0;

    for (var ic_local: u32 = 0u; ic_local < in_ch_per_g; ic_local = ic_local + 1u) {
        let ic = g * in_ch_per_g + ic_local;
        let dg = ic / in_ch_per_dg;
        for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
            for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
                let offset_base = (n * params.deform_groups + dg) * 2u * params.kernel_height * params.kernel_width * params.out_height * params.out_width;
                let offset_spatial = (ky * params.kernel_width + kx) * params.out_height * params.out_width + oh * params.out_width + ow;
                let offset_y = offsets[offset_base + offset_spatial];
                let offset_x = offsets[offset_base + params.kernel_height * params.kernel_width * params.out_height * params.out_width + offset_spatial];

                let base_y = f32(oh * params.stride_h) - f32(params.pad_h) + f32(ky * params.dilation_h);
                let base_x = f32(ow * params.stride_w) - f32(params.pad_w) + f32(kx * params.dilation_w);
                let sample_y = base_y + offset_y;
                let sample_x = base_x + offset_x;

                var val = bilinear_sample(n, ic, sample_y, sample_x);

                if (params.has_mask > 0u) {
                    let mask_base = (n * params.deform_groups + dg) * params.kernel_height * params.kernel_width * params.out_height * params.out_width;
                    let mask_val = mask[mask_base + (ky * params.kernel_width + kx) * params.out_height * params.out_width + oh * params.out_width + ow];
                    val = val * mask_val;
                }

                let w_idx = (oc * in_ch_per_g + ic_local) * params.kernel_height * params.kernel_width
                          + ky * params.kernel_width + kx;
                acc = acc + val * weights[w_idx];
            }
        }
    }
    output[idx] = acc;
}
";


    public const string DeformableConv2DBackwardInputSource = @"
@group(0) @binding(0) var<storage, read> dbi_grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> dbi_weights: array<f32>;
@group(0) @binding(2) var<storage, read> dbi_offsets: array<f32>;
@group(0) @binding(3) var<storage, read> dbi_mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> dbi_grad_input: array<f32>;

struct DBIParams {
    batch_size: u32, in_channels: u32, out_channels: u32,
    in_height: u32, in_width: u32, out_height: u32, out_width: u32,
    kernel_height: u32, kernel_width: u32,
    stride_h: u32, stride_w: u32, pad_h: u32, pad_w: u32,
    dilation_h: u32, dilation_w: u32,
    groups: u32, deform_groups: u32, has_mask: u32,
    _pad0: u32, _pad1: u32,
}
@group(0) @binding(5) var<uniform> dbi_p: DBIParams;

@compute @workgroup_size(256)
fn deformable_conv2d_backward_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = dbi_p.batch_size * dbi_p.in_channels * dbi_p.in_height * dbi_p.in_width;
    if (idx >= total) { return; }

    let n = idx / (dbi_p.in_channels * dbi_p.in_height * dbi_p.in_width);
    let rem1 = idx % (dbi_p.in_channels * dbi_p.in_height * dbi_p.in_width);
    let ic = rem1 / (dbi_p.in_height * dbi_p.in_width);
    let rem2 = rem1 % (dbi_p.in_height * dbi_p.in_width);
    let ih = rem2 / dbi_p.in_width;
    let iw = rem2 % dbi_p.in_width;

    let in_ch_per_g = dbi_p.in_channels / dbi_p.groups;
    let out_ch_per_g = dbi_p.out_channels / dbi_p.groups;
    let g = ic / in_ch_per_g;
    let ks = dbi_p.kernel_height * dbi_p.kernel_width;
    let ic_local = ic - g * in_ch_per_g;
    let in_ch_per_dg = dbi_p.in_channels / dbi_p.deform_groups;
    let dg = ic / in_ch_per_dg;

    var sum_grad: f32 = 0.0;
    for (var oc: u32 = g * out_ch_per_g; oc < (g + 1u) * out_ch_per_g; oc = oc + 1u) {
        for (var oh: u32 = 0u; oh < dbi_p.out_height; oh = oh + 1u) {
            for (var ow: u32 = 0u; ow < dbi_p.out_width; ow = ow + 1u) {
                let base_h = i32(oh * dbi_p.stride_h) - i32(dbi_p.pad_h);
                let base_w = i32(ow * dbi_p.stride_w) - i32(dbi_p.pad_w);
                for (var kh: u32 = 0u; kh < dbi_p.kernel_height; kh = kh + 1u) {
                    for (var kw: u32 = 0u; kw < dbi_p.kernel_width; kw = kw + 1u) {
                        let ki = kh * dbi_p.kernel_width + kw;
                        let off_base = (n * dbi_p.deform_groups + dg) * 2u * ks * dbi_p.out_height * dbi_p.out_width;
                        let off_sp = ki * dbi_p.out_height * dbi_p.out_width + oh * dbi_p.out_width + ow;
                        let off_h = dbi_offsets[off_base + off_sp];
                        let off_w = dbi_offsets[off_base + ks * dbi_p.out_height * dbi_p.out_width + off_sp];
                        let h = f32(base_h) + f32(kh * dbi_p.dilation_h) + off_h;
                        let w = f32(base_w) + f32(kw * dbi_p.dilation_w) + off_w;
                        let h0 = i32(floor(h)); let w0 = i32(floor(w));
                        let h1 = h0 + 1; let w1 = w0 + 1;
                        let lh = h - f32(h0); let lw = w - f32(w0);
                        let hh = 1.0 - lh; let hw = 1.0 - lw;
                        var wc: f32 = 0.0;
                        if (i32(ih) == h0 && i32(iw) == w0) { wc = hh * hw; }
                        else if (i32(ih) == h0 && i32(iw) == w1) { wc = hh * lw; }
                        else if (i32(ih) == h1 && i32(iw) == w0) { wc = lh * hw; }
                        else if (i32(ih) == h1 && i32(iw) == w1) { wc = lh * lw; }
                        else { continue; }
                        let go_val = dbi_grad_output[((n * dbi_p.out_channels + oc) * dbi_p.out_height + oh) * dbi_p.out_width + ow];
                        let w_idx = ((oc * in_ch_per_g + ic_local) * dbi_p.kernel_height + kh) * dbi_p.kernel_width + kw;
                        var contrib = go_val * dbi_weights[w_idx] * wc;
                        if (dbi_p.has_mask > 0u) {
                            let m_base = (n * dbi_p.deform_groups + dg) * ks * dbi_p.out_height * dbi_p.out_width;
                            contrib = contrib * dbi_mask[m_base + ki * dbi_p.out_height * dbi_p.out_width + oh * dbi_p.out_width + ow];
                        }
                        sum_grad = sum_grad + contrib;
                    }
                }
            }
        }
    }
    dbi_grad_input[idx] = sum_grad;
}
";

    public const string DeformableConv2DBackwardWeightsSource = @"
@group(0) @binding(0) var<storage, read> dbw_grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> dbw_input: array<f32>;
@group(0) @binding(2) var<storage, read> dbw_offsets: array<f32>;
@group(0) @binding(3) var<storage, read> dbw_mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> dbw_grad_weights: array<f32>;

struct DBWParams {
    batch_size: u32, in_channels: u32, out_channels: u32,
    in_height: u32, in_width: u32, out_height: u32, out_width: u32,
    kernel_height: u32, kernel_width: u32,
    stride_h: u32, stride_w: u32, pad_h: u32, pad_w: u32,
    dilation_h: u32, dilation_w: u32,
    groups: u32, deform_groups: u32, has_mask: u32,
    _pad0: u32, _pad1: u32,
}
@group(0) @binding(5) var<uniform> dbw_p: DBWParams;

fn dbw_bilinear_sample(n: u32, c: u32, y: f32, x: f32) -> f32 {
    let h = i32(dbw_p.in_height); let w = i32(dbw_p.in_width);
    let y0 = i32(floor(y)); let x0 = i32(floor(x));
    let y1 = y0 + 1; let x1 = x0 + 1;
    let ly = y - f32(y0); let lx = x - f32(x0);
    let hy = 1.0 - ly; let hx = 1.0 - lx;
    var val: f32 = 0.0;
    let base = n * dbw_p.in_channels * dbw_p.in_height * dbw_p.in_width + c * dbw_p.in_height * dbw_p.in_width;
    if (y0 >= 0 && y0 < h && x0 >= 0 && x0 < w) { val += hy * hx * dbw_input[base + u32(y0) * dbw_p.in_width + u32(x0)]; }
    if (y0 >= 0 && y0 < h && x1 >= 0 && x1 < w) { val += hy * lx * dbw_input[base + u32(y0) * dbw_p.in_width + u32(x1)]; }
    if (y1 >= 0 && y1 < h && x0 >= 0 && x0 < w) { val += ly * hx * dbw_input[base + u32(y1) * dbw_p.in_width + u32(x0)]; }
    if (y1 >= 0 && y1 < h && x1 >= 0 && x1 < w) { val += ly * lx * dbw_input[base + u32(y1) * dbw_p.in_width + u32(x1)]; }
    return val;
}

@compute @workgroup_size(256)
fn deformable_conv2d_backward_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let in_ch_per_g = dbw_p.in_channels / dbw_p.groups;
    let total_w = dbw_p.out_channels * in_ch_per_g * dbw_p.kernel_height * dbw_p.kernel_width;
    if (idx >= total_w) { return; }

    var tmp = idx;
    let kw = tmp % dbw_p.kernel_width; tmp = tmp / dbw_p.kernel_width;
    let kh = tmp % dbw_p.kernel_height; tmp = tmp / dbw_p.kernel_height;
    let ic_local = tmp % in_ch_per_g; tmp = tmp / in_ch_per_g;
    let oc = tmp;

    let g = oc / (dbw_p.out_channels / dbw_p.groups);
    let ic = g * in_ch_per_g + ic_local;
    let in_ch_per_dg = dbw_p.in_channels / dbw_p.deform_groups;
    let dg = ic / in_ch_per_dg;
    let ks = dbw_p.kernel_height * dbw_p.kernel_width;
    let ki = kh * dbw_p.kernel_width + kw;

    var sum_grad: f32 = 0.0;
    for (var b: u32 = 0u; b < dbw_p.batch_size; b = b + 1u) {
        for (var oh: u32 = 0u; oh < dbw_p.out_height; oh = oh + 1u) {
            for (var ow: u32 = 0u; ow < dbw_p.out_width; ow = ow + 1u) {
                let base_h = i32(oh * dbw_p.stride_h) - i32(dbw_p.pad_h);
                let base_w = i32(ow * dbw_p.stride_w) - i32(dbw_p.pad_w);
                let off_base = (b * dbw_p.deform_groups + dg) * 2u * ks * dbw_p.out_height * dbw_p.out_width;
                let off_sp = ki * dbw_p.out_height * dbw_p.out_width + oh * dbw_p.out_width + ow;
                let off_h = dbw_offsets[off_base + off_sp];
                let off_w = dbw_offsets[off_base + ks * dbw_p.out_height * dbw_p.out_width + off_sp];
                let h = f32(base_h) + f32(kh * dbw_p.dilation_h) + off_h;
                let w = f32(base_w) + f32(kw * dbw_p.dilation_w) + off_w;
                var input_val = dbw_bilinear_sample(b, ic, h, w);
                if (dbw_p.has_mask > 0u) {
                    let m_base = (b * dbw_p.deform_groups + dg) * ks * dbw_p.out_height * dbw_p.out_width;
                    input_val = input_val * dbw_mask[m_base + ki * dbw_p.out_height * dbw_p.out_width + oh * dbw_p.out_width + ow];
                }
                let go_val = dbw_grad_output[((b * dbw_p.out_channels + oc) * dbw_p.out_height + oh) * dbw_p.out_width + ow];
                sum_grad = sum_grad + go_val * input_val;
            }
        }
    }
    dbw_grad_weights[idx] = sum_grad;
}
";

    public const string DeformableConv2DBackwardOffsetSource = @"
@group(0) @binding(0) var<storage, read> dbo_grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> dbo_input: array<f32>;
@group(0) @binding(2) var<storage, read> dbo_weights: array<f32>;
@group(0) @binding(3) var<storage, read> dbo_offsets: array<f32>;
@group(0) @binding(4) var<storage, read> dbo_mask: array<f32>;
@group(0) @binding(5) var<storage, read_write> dbo_grad_offsets: array<f32>;

struct DBOParams {
    batch_size: u32, in_channels: u32, out_channels: u32,
    in_height: u32, in_width: u32, out_height: u32, out_width: u32,
    kernel_height: u32, kernel_width: u32,
    stride_h: u32, stride_w: u32, pad_h: u32, pad_w: u32,
    dilation_h: u32, dilation_w: u32,
    groups: u32, deform_groups: u32, has_mask: u32,
    _pad0: u32, _pad1: u32,
}
@group(0) @binding(6) var<uniform> dbo_p: DBOParams;

@compute @workgroup_size(256)
fn deformable_conv2d_backward_offset(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let ks = dbo_p.kernel_height * dbo_p.kernel_width;
    let total_off = dbo_p.batch_size * dbo_p.deform_groups * 2u * ks * dbo_p.out_height * dbo_p.out_width;
    if (idx >= total_off) { return; }

    var tmp = idx;
    let ow = tmp % dbo_p.out_width; tmp = tmp / dbo_p.out_width;
    let oh = tmp % dbo_p.out_height; tmp = tmp / dbo_p.out_height;
    let off_comp = tmp % (2u * ks); tmp = tmp / (2u * ks);
    let dg = tmp % dbo_p.deform_groups; tmp = tmp / dbo_p.deform_groups;
    let n = tmp;

    let is_y_offset = select(0u, 1u, off_comp >= ks);
    let ki = off_comp % ks;
    let kh = ki / dbo_p.kernel_width;
    let kw = ki % dbo_p.kernel_width;

    let off_base = (n * dbo_p.deform_groups + dg) * 2u * ks * dbo_p.out_height * dbo_p.out_width;
    let off_sp = ki * dbo_p.out_height * dbo_p.out_width + oh * dbo_p.out_width + ow;
    let off_h = dbo_offsets[off_base + off_sp];
    let off_w = dbo_offsets[off_base + ks * dbo_p.out_height * dbo_p.out_width + off_sp];

    let base_h = i32(oh * dbo_p.stride_h) - i32(dbo_p.pad_h);
    let base_w = i32(ow * dbo_p.stride_w) - i32(dbo_p.pad_w);
    let h = f32(base_h) + f32(kh * dbo_p.dilation_h) + off_h;
    let w = f32(base_w) + f32(kw * dbo_p.dilation_w) + off_w;

    let h0 = i32(floor(h)); let w0 = i32(floor(w));
    let h1 = h0 + 1; let w1 = w0 + 1;
    let lh = h - f32(h0); let lw = w - f32(w0);

    var sum_grad: f32 = 0.0;
    let in_ch_per_g = dbo_p.in_channels / dbo_p.groups;
    let out_ch_per_g = dbo_p.out_channels / dbo_p.groups;
    let in_ch_per_dg = dbo_p.in_channels / dbo_p.deform_groups;

    // Iterate over input channels in this deform group
    for (var ic_off: u32 = 0u; ic_off < in_ch_per_dg; ic_off = ic_off + 1u) {
        let ic = dg * in_ch_per_dg + ic_off;
        let g = ic / in_ch_per_g;
        let ic_local = ic - g * in_ch_per_g;
        var v1: f32 = 0.0; var v2: f32 = 0.0; var v3: f32 = 0.0; var v4: f32 = 0.0;
        let ib = n * dbo_p.in_channels * dbo_p.in_height * dbo_p.in_width + ic * dbo_p.in_height * dbo_p.in_width;
        if (h0 >= 0 && h0 < i32(dbo_p.in_height) && w0 >= 0 && w0 < i32(dbo_p.in_width)) { v1 = dbo_input[ib + u32(h0) * dbo_p.in_width + u32(w0)]; }
        if (h0 >= 0 && h0 < i32(dbo_p.in_height) && w1 >= 0 && w1 < i32(dbo_p.in_width)) { v2 = dbo_input[ib + u32(h0) * dbo_p.in_width + u32(w1)]; }
        if (h1 >= 0 && h1 < i32(dbo_p.in_height) && w0 >= 0 && w0 < i32(dbo_p.in_width)) { v3 = dbo_input[ib + u32(h1) * dbo_p.in_width + u32(w0)]; }
        if (h1 >= 0 && h1 < i32(dbo_p.in_height) && w1 >= 0 && w1 < i32(dbo_p.in_width)) { v4 = dbo_input[ib + u32(h1) * dbo_p.in_width + u32(w1)]; }
        for (var oc: u32 = g * out_ch_per_g; oc < (g + 1u) * out_ch_per_g; oc = oc + 1u) {
            var go_val = dbo_grad_output[((n * dbo_p.out_channels + oc) * dbo_p.out_height + oh) * dbo_p.out_width + ow];
            if (dbo_p.has_mask > 0u) {
                let m_base = (n * dbo_p.deform_groups + dg) * ks * dbo_p.out_height * dbo_p.out_width;
                go_val = go_val * dbo_mask[m_base + ki * dbo_p.out_height * dbo_p.out_width + oh * dbo_p.out_width + ow];
            }
            let w_idx = ((oc * in_ch_per_g + ic_local) * dbo_p.kernel_height + kh) * dbo_p.kernel_width + kw;
            let wv = dbo_weights[w_idx];
            if (is_y_offset == 0u) {
                sum_grad = sum_grad + go_val * wv * ((1.0 - lw) * (v3 - v1) + lw * (v4 - v2));
            } else {
                sum_grad = sum_grad + go_val * wv * ((1.0 - lh) * (v2 - v1) + lh * (v4 - v3));
            }
        }
    }
    dbo_grad_offsets[idx] = sum_grad;
}
";

    public const string DeformableConv2DBackwardMaskSource = @"
@group(0) @binding(0) var<storage, read> dbm_grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> dbm_input: array<f32>;
@group(0) @binding(2) var<storage, read> dbm_weights: array<f32>;
@group(0) @binding(3) var<storage, read> dbm_offsets: array<f32>;
@group(0) @binding(4) var<storage, read_write> dbm_grad_mask: array<f32>;

struct DBMParams {
    batch_size: u32, in_channels: u32, out_channels: u32,
    in_height: u32, in_width: u32, out_height: u32, out_width: u32,
    kernel_height: u32, kernel_width: u32,
    stride_h: u32, stride_w: u32, pad_h: u32, pad_w: u32,
    dilation_h: u32, dilation_w: u32,
    groups: u32, deform_groups: u32, has_mask: u32,
    _pad0: u32, _pad1: u32,
}
@group(0) @binding(5) var<uniform> dbm_p: DBMParams;

fn dbm_bilinear_sample(n: u32, c: u32, y: f32, x: f32) -> f32 {
    let h = i32(dbm_p.in_height); let w = i32(dbm_p.in_width);
    let y0 = i32(floor(y)); let x0 = i32(floor(x));
    let y1 = y0 + 1; let x1 = x0 + 1;
    let ly = y - f32(y0); let lx = x - f32(x0);
    let hy = 1.0 - ly; let hx = 1.0 - lx;
    var val: f32 = 0.0;
    let base = n * dbm_p.in_channels * dbm_p.in_height * dbm_p.in_width + c * dbm_p.in_height * dbm_p.in_width;
    if (y0 >= 0 && y0 < h && x0 >= 0 && x0 < w) { val += hy * hx * dbm_input[base + u32(y0) * dbm_p.in_width + u32(x0)]; }
    if (y0 >= 0 && y0 < h && x1 >= 0 && x1 < w) { val += hy * lx * dbm_input[base + u32(y0) * dbm_p.in_width + u32(x1)]; }
    if (y1 >= 0 && y1 < h && x0 >= 0 && x0 < w) { val += ly * hx * dbm_input[base + u32(y1) * dbm_p.in_width + u32(x0)]; }
    if (y1 >= 0 && y1 < h && x1 >= 0 && x1 < w) { val += ly * lx * dbm_input[base + u32(y1) * dbm_p.in_width + u32(x1)]; }
    return val;
}

@compute @workgroup_size(256)
fn deformable_conv2d_backward_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let ks = dbm_p.kernel_height * dbm_p.kernel_width;
    let total_mask = dbm_p.batch_size * dbm_p.deform_groups * ks * dbm_p.out_height * dbm_p.out_width;
    if (idx >= total_mask) { return; }

    var tmp = idx;
    let ow = tmp % dbm_p.out_width; tmp = tmp / dbm_p.out_width;
    let oh = tmp % dbm_p.out_height; tmp = tmp / dbm_p.out_height;
    let ki = tmp % ks; tmp = tmp / ks;
    let dg = tmp % dbm_p.deform_groups; tmp = tmp / dbm_p.deform_groups;
    let n = tmp;

    let kh = ki / dbm_p.kernel_width;
    let kw = ki % dbm_p.kernel_width;

    let off_base = (n * dbm_p.deform_groups + dg) * 2u * ks * dbm_p.out_height * dbm_p.out_width;
    let off_sp = ki * dbm_p.out_height * dbm_p.out_width + oh * dbm_p.out_width + ow;
    let off_h = dbm_offsets[off_base + off_sp];
    let off_w = dbm_offsets[off_base + ks * dbm_p.out_height * dbm_p.out_width + off_sp];

    let base_h = i32(oh * dbm_p.stride_h) - i32(dbm_p.pad_h);
    let base_w = i32(ow * dbm_p.stride_w) - i32(dbm_p.pad_w);
    let h = f32(base_h) + f32(kh * dbm_p.dilation_h) + off_h;
    let w = f32(base_w) + f32(kw * dbm_p.dilation_w) + off_w;

    var sum_grad: f32 = 0.0;
    let in_ch_per_g = dbm_p.in_channels / dbm_p.groups;
    let out_ch_per_g = dbm_p.out_channels / dbm_p.groups;
    let in_ch_per_dg = dbm_p.in_channels / dbm_p.deform_groups;

    // Iterate over input channels in this deform group
    for (var ic_off: u32 = 0u; ic_off < in_ch_per_dg; ic_off = ic_off + 1u) {
        let ic = dg * in_ch_per_dg + ic_off;
        let g = ic / in_ch_per_g;
        let ic_local = ic - g * in_ch_per_g;
        let iv = dbm_bilinear_sample(n, ic, h, w);
        for (var oc: u32 = g * out_ch_per_g; oc < (g + 1u) * out_ch_per_g; oc = oc + 1u) {
            let go_val = dbm_grad_output[((n * dbm_p.out_channels + oc) * dbm_p.out_height + oh) * dbm_p.out_width + ow];
            let w_idx = ((oc * in_ch_per_g + ic_local) * dbm_p.kernel_height + kh) * dbm_p.kernel_width + kw;
            let wv = dbm_weights[w_idx];
            sum_grad = sum_grad + go_val * wv * iv;
        }
    }
    dbm_grad_mask[idx] = sum_grad;
}
";

    public const string GridSampleBackwardSource = @"
@group(0) @binding(0) var<storage, read> gsb_grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> gsb_input: array<f32>;
@group(0) @binding(2) var<storage, read> gsb_grid: array<f32>;
@group(0) @binding(3) var<storage, read_write> gsb_grad_input_atomic: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> gsb_grad_grid: array<f32>;

struct GSBParams {
    batch: u32, channels: u32, in_height: u32, in_width: u32,
    out_height: u32, out_width: u32, padding_mode: u32, align_corners: u32,
}
@group(0) @binding(5) var<uniform> gsb_p: GSBParams;

fn atomic_add_f32(addr: u32, val: f32) {
    var old_val = atomicLoad(&gsb_grad_input_atomic[addr]);
    loop {
        let new_val = bitcast<u32>(bitcast<f32>(old_val) + val);
        let result = atomicCompareExchangeWeak(&gsb_grad_input_atomic[addr], old_val, new_val);
        if (result.exchanged) { break; }
        old_val = result.old_value;
    }
}

fn gsb_reflect(x: f32, lo: f32, hi: f32) -> f32 {
    let span = hi - lo;
    if (span <= 0.0) { return lo; }
    var v = x - lo;
    if (v < 0.0) { v = -v; }
    let periods = floor(v / span);
    v = v - periods * span;
    if (u32(periods) % 2u == 1u) { v = span - v; }
    return v + lo;
}

fn gsb_apply_padding(px: f32, size: u32) -> vec2<f32> {
    if (gsb_p.padding_mode == 1u) {
        // Border: clamp. Derivative is 0 when clamped, 1 when in range.
        let lo = 0.0;
        let hi = f32(size - 1u);
        if (px < lo || px > hi) {
            return vec2<f32>(clamp(px, lo, hi), 0.0);
        }
        return vec2<f32>(px, 1.0);
    } else if (gsb_p.padding_mode == 2u) {
        // Reflection: derivative is +1 or -1 depending on period parity.
        var lo: f32; var hi: f32;
        if (gsb_p.align_corners > 0u) {
            lo = 0.0; hi = f32(size - 1u);
        } else {
            lo = -0.5; hi = f32(size) - 0.5;
        }
        let span = hi - lo;
        if (span <= 0.0) { return vec2<f32>(lo, 0.0); }
        var v = px - lo;
        var sign: f32 = 1.0;
        if (v < 0.0) { v = -v; sign = -1.0; }
        let periods = floor(v / span);
        v = v - periods * span;
        if (u32(periods) % 2u == 1u) {
            v = span - v;
            sign = -sign;
        }
        return vec2<f32>(v + lo, sign);
    }
    // Zeros mode: no coordinate transform, derivative is 1.
    return vec2<f32>(px, 1.0);
}

fn gsb_in_bounds(y: i32, x: i32) -> bool {
    return y >= 0 && y < i32(gsb_p.in_height) && x >= 0 && x < i32(gsb_p.in_width);
}

fn gsb_safe_sample(in_base: u32, y: i32, x: i32) -> f32 {
    if (gsb_in_bounds(y, x)) {
        return gsb_input[in_base + u32(y) * gsb_p.in_width + u32(x)];
    }
    if (gsb_p.padding_mode == 0u) { return 0.0; }
    let cy = clamp(y, 0, i32(gsb_p.in_height) - 1);
    let cx = clamp(x, 0, i32(gsb_p.in_width) - 1);
    return gsb_input[in_base + u32(cy) * gsb_p.in_width + u32(cx)];
}

fn gsb_safe_atomic_add(in_base: u32, y: i32, x: i32, val: f32) {
    if (gsb_in_bounds(y, x)) {
        atomic_add_f32(in_base + u32(y) * gsb_p.in_width + u32(x), val);
    } else if (gsb_p.padding_mode != 0u) {
        let cy = clamp(y, 0, i32(gsb_p.in_height) - 1);
        let cx = clamp(x, 0, i32(gsb_p.in_width) - 1);
        atomic_add_f32(in_base + u32(cy) * gsb_p.in_width + u32(cx), val);
    }
}

@compute @workgroup_size(256)
fn grid_sample_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = gsb_p.batch * gsb_p.out_height * gsb_p.out_width;
    if (idx >= total) { return; }

    let ow = idx % gsb_p.out_width;
    let oh = (idx / gsb_p.out_width) % gsb_p.out_height;
    let n = idx / (gsb_p.out_width * gsb_p.out_height);

    let grid_idx = ((n * gsb_p.out_height + oh) * gsb_p.out_width + ow) * 2u;
    let gx = gsb_grid[grid_idx];
    let gy = gsb_grid[grid_idx + 1u];

    var ix: f32; var iy: f32;
    var gm_x: f32; var gm_y: f32;
    if (gsb_p.align_corners > 0u) {
        ix = (gx + 1.0) * 0.5 * f32(gsb_p.in_width - 1u);
        iy = (gy + 1.0) * 0.5 * f32(gsb_p.in_height - 1u);
        gm_x = 0.5 * f32(gsb_p.in_width - 1u);
        gm_y = 0.5 * f32(gsb_p.in_height - 1u);
    } else {
        ix = ((gx + 1.0) * f32(gsb_p.in_width) - 1.0) * 0.5;
        iy = ((gy + 1.0) * f32(gsb_p.in_height) - 1.0) * 0.5;
        gm_x = 0.5 * f32(gsb_p.in_width);
        gm_y = 0.5 * f32(gsb_p.in_height);
    }

    // Apply padding mode to coordinates with Jacobian
    // #1134: a NaN, infinite or out-of-int-range point samples nothing (the CPU rule); on the bits, as WGSL may assume finite floats.
    if ((bitcast<u32>(ix) & 0x7FFFFFFFu) >= 0x4EFFFFFFu || (bitcast<u32>(iy) & 0x7FFFFFFFu) >= 0x4EFFFFFFu) { gsb_grad_grid[grid_idx] = 0.0; gsb_grad_grid[grid_idx + 1u] = 0.0; return; }

    let pad_x = gsb_apply_padding(ix, gsb_p.in_width);
    let pad_y = gsb_apply_padding(iy, gsb_p.in_height);
    ix = pad_x.x; iy = pad_y.x;
    let dpad_x = pad_x.y; let dpad_y = pad_y.y;

    let ix0 = i32(floor(ix)); let iy0 = i32(floor(iy));
    let ix1 = ix0 + 1; let iy1 = iy0 + 1;
    let wx1 = ix - f32(ix0); let wy1 = iy - f32(iy0);
    let wx0 = 1.0 - wx1; let wy0 = 1.0 - wy1;

    var grad_grid_x: f32 = 0.0;
    var grad_grid_y: f32 = 0.0;

    for (var c: u32 = 0u; c < gsb_p.channels; c = c + 1u) {
        let out_idx = ((n * gsb_p.channels + c) * gsb_p.out_height + oh) * gsb_p.out_width + ow;
        let go = gsb_grad_output[out_idx];
        let in_base = (n * gsb_p.channels + c) * gsb_p.in_height * gsb_p.in_width;

        let v00 = gsb_safe_sample(in_base, iy0, ix0);
        let v01 = gsb_safe_sample(in_base, iy0, ix1);
        let v10 = gsb_safe_sample(in_base, iy1, ix0);
        let v11 = gsb_safe_sample(in_base, iy1, ix1);

        grad_grid_x += go * (wy0 * (v01 - v00) + wy1 * (v11 - v10)) * gm_x * dpad_x;
        grad_grid_y += go * (wx0 * (v10 - v00) + wx1 * (v11 - v01)) * gm_y * dpad_y;

        gsb_safe_atomic_add(in_base, iy0, ix0, go * wy0 * wx0);
        gsb_safe_atomic_add(in_base, iy0, ix1, go * wy0 * wx1);
        gsb_safe_atomic_add(in_base, iy1, ix0, go * wy1 * wx0);
        gsb_safe_atomic_add(in_base, iy1, ix1, go * wy1 * wx1);
    }

    gsb_grad_grid[grid_idx] = grad_grid_x;
    gsb_grad_grid[grid_idx + 1u] = grad_grid_y;
}
";

    public const string RmsNormGradGammaSource = @"
@group(0) @binding(0) var<storage, read> rng_grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> rng_input: array<f32>;
@group(0) @binding(2) var<storage, read> rng_save_rms: array<f32>;
@group(0) @binding(3) var<storage, read_write> rng_grad_gamma: array<f32>;

struct RNGParams {
    batch_size: u32,
    normalized_size: u32,
    _pad0: u32,
    _pad1: u32,
}
@group(0) @binding(4) var<uniform> rng_p: RNGParams;

@compute @workgroup_size(256)
fn rmsnorm_grad_gamma(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= rng_p.normalized_size) { return; }

    var d_gamma: f32 = 0.0;
    for (var b: u32 = 0u; b < rng_p.batch_size; b = b + 1u) {
        let idx = b * rng_p.normalized_size + i;
        let rms = rng_save_rms[b];
        let inv_rms = 1.0 / rms;
        d_gamma = d_gamma + rng_grad_output[idx] * rng_input[idx] * inv_rms;
    }
    rng_grad_gamma[i] = d_gamma;
}
";

    /// <summary>
    /// ConvTranspose2D backward w.r.t. input (equivalent to Conv2D forward with kernel).
    /// gradOutput has shape [batch, outChannels, outHeight, outWidth]
    /// kernel has shape [inChannels, outChannels, kH, kW] (note: transposed conv kernel layout)
    /// gradInput has shape [batch, inChannels, inHeight, inWidth]
    /// </summary>
    public const string ConvTranspose2DBackwardInputSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> kernel: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

struct ConvParams {
    batch_size: u32,
    in_channels: u32,
    out_channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dilation_h: u32,
    dilation_w: u32,
}
@group(0) @binding(3) var<uniform> params: ConvParams;

@compute @workgroup_size(8, 8, 1)
fn conv_transpose2d_backward_input(@builtin(global_invocation_id) gid: vec3<u32>) {
    let in_x = gid.x;
    let in_y = gid.y;
    let ic = gid.z % params.in_channels;
    let batch = gid.z / params.in_channels;

    if (in_x >= params.in_width || in_y >= params.in_height || batch >= params.batch_size) {
        return;
    }

    // ConvTranspose2D backward w.r.t. input is a regular Conv2D of gradOutput with kernel
    // gradInput[n,ic,iy,ix] = sum_oc,ky,kx gradOutput[n,oc, iy*s+ky-p, ix*s+kx-p] * kernel[ic,oc,ky,kx]
    // But we need to account for stride: only positions where (out_pos - pad + ky) is divisible by stride contribute
    var acc: f32 = 0.0;
    for (var oc: u32 = 0u; oc < params.out_channels; oc = oc + 1u) {
        for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
            for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
                // For transposed conv backward: gradInput is the input of the forward pass
                // forward: output[oy] = sum input[iy] * kernel where oy = iy*stride - pad + ky
                // backward: gradInput[iy] = sum gradOutput[oy] * kernel where oy = iy*stride - pad + ky
                let out_y = i32(in_y * params.stride_h) - i32(params.pad_h) + i32(ky);
                let out_x = i32(in_x * params.stride_w) - i32(params.pad_w) + i32(kx);
                if (out_y >= 0 && out_y < i32(params.out_height) && out_x >= 0 && out_x < i32(params.out_width)) {
                    let go_idx = batch * params.out_channels * params.out_height * params.out_width
                               + oc * params.out_height * params.out_width
                               + u32(out_y) * params.out_width + u32(out_x);
                    // kernel layout for transposed conv: [inChannels, outChannels, kH, kW]
                    let k_idx = ic * params.out_channels * params.kernel_height * params.kernel_width
                              + oc * params.kernel_height * params.kernel_width
                              + ky * params.kernel_width + kx;
                    acc = acc + grad_output[go_idx] * kernel[k_idx];
                }
            }
        }
    }

    let gi_idx = batch * params.in_channels * params.in_height * params.in_width
               + ic * params.in_height * params.in_width
               + in_y * params.in_width + in_x;
    grad_input[gi_idx] = acc;
}
";

    /// <summary>
    /// ConvTranspose2D backward w.r.t. kernel weights.
    /// dL/dW[ic,oc,ky,kx] = sum_n,oy,ox input[n,ic,iy] * gradOutput[n,oc,oy,ox]
    ///   where oy = iy*stride - pad + ky
    /// </summary>
    public const string ConvTranspose2DBackwardKernelSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> grad_output: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_kernel: array<f32>;

struct ConvParams {
    batch_size: u32,
    in_channels: u32,
    out_channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dilation_h: u32,
    dilation_w: u32,
}
@group(0) @binding(3) var<uniform> params: ConvParams;

@compute @workgroup_size(256)
fn conv_transpose2d_backward_kernel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    // Kernel layout: [inChannels, outChannels, kH, kW]
    let total = params.in_channels * params.out_channels * params.kernel_height * params.kernel_width;
    if (idx >= total) { return; }

    let kw = idx % params.kernel_width;
    let kh = (idx / params.kernel_width) % params.kernel_height;
    let oc = (idx / (params.kernel_width * params.kernel_height)) % params.out_channels;
    let ic = idx / (params.kernel_width * params.kernel_height * params.out_channels);

    var acc: f32 = 0.0;
    for (var n: u32 = 0u; n < params.batch_size; n = n + 1u) {
        for (var iy: u32 = 0u; iy < params.in_height; iy = iy + 1u) {
            for (var ix: u32 = 0u; ix < params.in_width; ix = ix + 1u) {
                let oy = i32(iy * params.stride_h) - i32(params.pad_h) + i32(kh);
                let ox = i32(ix * params.stride_w) - i32(params.pad_w) + i32(kw);
                if (oy >= 0 && oy < i32(params.out_height) && ox >= 0 && ox < i32(params.out_width)) {
                    let in_idx = n * params.in_channels * params.in_height * params.in_width
                               + ic * params.in_height * params.in_width
                               + iy * params.in_width + ix;
                    let go_idx = n * params.out_channels * params.out_height * params.out_width
                               + oc * params.out_height * params.out_width
                               + u32(oy) * params.out_width + u32(ox);
                    acc = acc + input[in_idx] * grad_output[go_idx];
                }
            }
        }
    }
    grad_kernel[idx] = acc;
}
";


    /// <summary>
    /// BatchNorm backward pass 1: compute gradGamma and gradBeta per channel.
    /// Bindings: gradOutput(0), input(1), saveMean(2), saveInvVar(3), gradGamma(4=write), gradBeta(5=write)
    /// Dispatched per channel (workSize = channels).
    /// </summary>
    public const string BatchNormBackwardStatsSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> save_mean: array<f32>;
@group(0) @binding(3) var<storage, read> save_inv_var: array<f32>;
@group(0) @binding(4) var<storage, read_write> grad_gamma: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_beta: array<f32>;

struct BNBackwardStatsParams {
    batch_size: u32,
    channels: u32,
    spatial_size: u32,
    _pad: u32,
}
@group(0) @binding(6) var<uniform> params: BNBackwardStatsParams;

@compute @workgroup_size(256)
fn batch_norm_backward_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.channels) { return; }

    let mean_c = save_mean[c];
    let inv_var_c = save_inv_var[c];

    var sum_grad: f32 = 0.0;
    var sum_grad_xhat: f32 = 0.0;
    for (var n: u32 = 0u; n < params.batch_size; n = n + 1u) {
        for (var s: u32 = 0u; s < params.spatial_size; s = s + 1u) {
            let idx = n * params.channels * params.spatial_size + c * params.spatial_size + s;
            let go = grad_output[idx];
            let x_hat = (input[idx] - mean_c) * inv_var_c;
            sum_grad = sum_grad + go;
            sum_grad_xhat = sum_grad_xhat + go * x_hat;
        }
    }
    grad_beta[c] = sum_grad;
    grad_gamma[c] = sum_grad_xhat;
}
";

    /// <summary>
    /// Packs per-channel stats from 5 separate GPU buffers into a single interleaved buffer
    /// for BatchNorm backward pass 2. Layout: [gamma, mean, invVar, sumGrad, sumGradXhat] per channel.
    /// Bindings: gamma(0), mean(1), invVar(2), gradBeta(3), gradGamma(4), packedOut(5=write)
    /// Dispatched per channel (workSize = channels).
    /// </summary>
    public const string PackBatchNormStatsSource = @"
@group(0) @binding(0) var<storage, read> gamma: array<f32>;
@group(0) @binding(1) var<storage, read> mean_buf: array<f32>;
@group(0) @binding(2) var<storage, read> inv_var: array<f32>;
@group(0) @binding(3) var<storage, read> sum_grad: array<f32>;
@group(0) @binding(4) var<storage, read> sum_grad_xhat: array<f32>;
@group(0) @binding(5) var<storage, read_write> packed_out: array<f32>;

struct PackParams {
    channels: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}
@group(0) @binding(6) var<uniform> params: PackParams;

@compute @workgroup_size(256)
fn pack_bn_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let c = gid.x;
    if (c >= params.channels) { return; }
    let base_idx = c * 5u;
    packed_out[base_idx] = gamma[c];
    packed_out[base_idx + 1u] = mean_buf[c];
    packed_out[base_idx + 2u] = inv_var[c];
    packed_out[base_idx + 3u] = sum_grad[c];
    packed_out[base_idx + 4u] = sum_grad_xhat[c];
}
";

    /// <summary>
    /// BatchNorm backward pass 2: compute gradInput using precomputed gradGamma and gradBeta.
    /// Uses a packed stats buffer: [gamma, mean, invVar, sumGrad, sumGradXhat] per channel (5 floats per channel).
    /// Bindings: gradOutput(0), input(1), packedStats(2), gradInput(3=write)
    /// Dispatched per element (workSize = batch * channels * spatialSize).
    /// </summary>
    public const string BatchNormBackwardDataSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> packed_stats: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_input: array<f32>;

struct BNBackwardDataParams {
    batch_size: u32,
    channels: u32,
    spatial_size: u32,
    _pad: u32,
}
@group(0) @binding(4) var<uniform> params: BNBackwardDataParams;

@compute @workgroup_size(256)
fn batch_norm_backward_data(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.channels * params.spatial_size;
    if (idx >= total) { return; }

    let c = (idx / params.spatial_size) % params.channels;

    // packed_stats layout: [gamma, mean, invVar, sumGrad, sumGradXhat] per channel (5 floats per channel)
    let stats_base = c * 5u;
    let gamma_c = packed_stats[stats_base];
    let mean_c = packed_stats[stats_base + 1u];
    let inv_var_c = packed_stats[stats_base + 2u];
    let sum_grad = packed_stats[stats_base + 3u];
    let sum_grad_xhat = packed_stats[stats_base + 4u];

    let N = f32(params.batch_size * params.spatial_size);
    let go = grad_output[idx];
    let x_hat = (input[idx] - mean_c) * inv_var_c;
    let scale = gamma_c * inv_var_c;
    grad_input[idx] = scale * (go - (sum_grad + x_hat * sum_grad_xhat) / N);
}
";

    /// <summary>
    /// AvgPool2D with countIncludePad support. When count_include_pad != 0,
    /// divides by kernelH*kernelW instead of only valid (non-padded) positions.
    /// Also handles backward pass with the same parameter.
    /// Uses PoolParams + 4 extra u32 fields (count_include_pad + 3 padding).
    /// </summary>
    public const string AvgPoolCountPadSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct AvgPoolParams {
    batch_size: u32,
    channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    count_include_pad: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}
@group(0) @binding(2) var<uniform> params: AvgPoolParams;

@compute @workgroup_size(8, 8, 1)
fn avg_pool2d_count_pad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_x = gid.x;
    let out_y = gid.y;
    let c = gid.z % params.channels;
    let batch = gid.z / params.channels;
    if (out_x >= params.out_width || out_y >= params.out_height || batch >= params.batch_size) { return; }
    var sum: f32 = 0.0;
    var valid_count: f32 = 0.0;
    for (var ky: u32 = 0u; ky < params.kernel_height; ky = ky + 1u) {
        for (var kx: u32 = 0u; kx < params.kernel_width; kx = kx + 1u) {
            let in_y = i32(out_y * params.stride_h + ky) - i32(params.pad_h);
            let in_x = i32(out_x * params.stride_w + kx) - i32(params.pad_w);
            if (in_y >= 0 && in_y < i32(params.in_height) && in_x >= 0 && in_x < i32(params.in_width)) {
                let in_idx = batch * params.channels * params.in_height * params.in_width
                           + c * params.in_height * params.in_width
                           + u32(in_y) * params.in_width + u32(in_x);
                sum = sum + input[in_idx];
                valid_count = valid_count + 1.0;
            }
        }
    }
    let divisor = select(max(valid_count, 1.0), f32(params.kernel_height * params.kernel_width), params.count_include_pad != 0u);
    let out_idx = batch * params.channels * params.out_height * params.out_width
                + c * params.out_height * params.out_width
                + out_y * params.out_width + out_x;
    output[out_idx] = sum / divisor;
}
";

    /// <summary>
    /// AvgPool2D backward with countIncludePad support.
    /// binding(0)=grad_output, binding(1)=dummy_input (unused), binding(2)=grad_input
    /// </summary>
    public const string AvgPoolCountPadBackwardSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> dummy_input: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_input: array<f32>;

struct AvgPoolParams {
    batch_size: u32,
    channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    kernel_height: u32,
    kernel_width: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    count_include_pad: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}
@group(0) @binding(3) var<uniform> params: AvgPoolParams;

@compute @workgroup_size(8, 8, 1)
fn avg_pool2d_backward_count_pad(@builtin(global_invocation_id) gid: vec3<u32>) {
    let in_x = gid.x;
    let in_y = gid.y;
    let c = gid.z % params.channels;
    let batch = gid.z / params.channels;
    if (in_x >= params.in_width || in_y >= params.in_height || batch >= params.batch_size) { return; }
    var acc: f32 = 0.0;
    for (var oh: u32 = 0u; oh < params.out_height; oh = oh + 1u) {
        for (var ow: u32 = 0u; ow < params.out_width; ow = ow + 1u) {
            let in_y_start_i = i32(oh * params.stride_h) - i32(params.pad_h);
            let in_x_start_i = i32(ow * params.stride_w) - i32(params.pad_w);
            let in_y_end_i = in_y_start_i + i32(params.kernel_height);
            let in_x_end_i = in_x_start_i + i32(params.kernel_width);
            if (i32(in_y) >= in_y_start_i && i32(in_y) < in_y_end_i &&
                i32(in_x) >= in_x_start_i && i32(in_x) < in_x_end_i) {
                var divisor: f32;
                if (params.count_include_pad != 0u) {
                    divisor = f32(params.kernel_height * params.kernel_width);
                } else {
                    // Count valid (non-padded) positions in this window
                    let y_lo = max(in_y_start_i, 0);
                    let y_hi = min(in_y_end_i, i32(params.in_height));
                    let x_lo = max(in_x_start_i, 0);
                    let x_hi = min(in_x_end_i, i32(params.in_width));
                    divisor = f32((y_hi - y_lo) * (x_hi - x_lo));
                }
                let go_idx = batch * params.channels * params.out_height * params.out_width
                           + c * params.out_height * params.out_width
                           + oh * params.out_width + ow;
                acc = acc + grad_output[go_idx] / max(divisor, 1.0);
            }
        }
    }
    let gi_idx = batch * params.channels * params.in_height * params.in_width
               + c * params.in_height * params.in_width
               + in_y * params.in_width + in_x;
    grad_input[gi_idx] = acc;
}
";

    /// <summary>
    /// MaxPool3D with indices tracking for backward pass.
    /// binding(0)=input, binding(1)=output, binding(2)=indices_out
    /// </summary>
    public const string Pool3DWithIndicesSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<storage, read_write> indices_out: array<f32>;

struct Pool3DParams {
    batch: u32, channels: u32,
    in_d: u32, in_h: u32, in_w: u32,
    out_d: u32, out_h: u32, out_w: u32,
    k_d: u32, k_h: u32, k_w: u32,
    s_d: u32, s_h: u32, s_w: u32,
    _pad1: u32, _pad2: u32,
}
@group(0) @binding(3) var<uniform> params: Pool3DParams;

@compute @workgroup_size(256)
fn max_pool3d_with_indices(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let out_spatial = params.out_d * params.out_h * params.out_w;
    let total = params.batch * params.channels * out_spatial;
    if (idx >= total) { return; }
    let ow = idx % params.out_w;
    let oh = (idx / params.out_w) % params.out_h;
    let od = (idx / (params.out_w * params.out_h)) % params.out_d;
    let nc = idx / out_spatial;
    let in_spatial = params.in_d * params.in_h * params.in_w;
    var max_val: f32 = -3.402823e+38;
    var max_pos: u32 = 0u;
    for (var kd: u32 = 0u; kd < params.k_d; kd = kd + 1u) {
        let id = od * params.s_d + kd;
        if (id >= params.in_d) { continue; }
        for (var kh: u32 = 0u; kh < params.k_h; kh = kh + 1u) {
            let ih = oh * params.s_h + kh;
            if (ih >= params.in_h) { continue; }
            for (var kw: u32 = 0u; kw < params.k_w; kw = kw + 1u) {
                let iw = ow * params.s_w + kw;
                if (iw >= params.in_w) { continue; }
                let flat_pos = id * params.in_h * params.in_w + ih * params.in_w + iw;
                let val = input[nc * in_spatial + flat_pos];
                if (val > max_val) {
                    max_val = val;
                    max_pos = flat_pos;
                }
            }
        }
    }
    output[idx] = select(0.0, max_val, max_val > -3.402823e+38);
    indices_out[idx] = bitcast<f32>(i32(max_pos));
}

@compute @workgroup_size(256)
fn max_pool3d_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let in_spatial = params.in_d * params.in_h * params.in_w;
    let out_spatial = params.out_d * params.out_h * params.out_w;
    let total = params.batch * params.channels * in_spatial;
    if (idx >= total) { return; }
    let bc = idx / in_spatial;
    let in_pos = idx % in_spatial;
    var sum: f32 = 0.0;
    for (var out_pos: u32 = 0u; out_pos < out_spatial; out_pos = out_pos + 1u) {
        let out_idx = bc * out_spatial + out_pos;
        if (bitcast<i32>(indices_out[out_idx]) == i32(in_pos)) {
            sum = sum + input[out_idx];
        }
    }
    output[idx] = sum;
}
";

    public const string UnfoldFold2DSource = @"
@group(0) @binding(0) var<storage, read> uf_input: array<f32>;
@group(0) @binding(1) var<storage, read_write> uf_output: array<f32>;
struct UnfoldFold2DParams {
    batch: i32, channels: i32, height: i32, width: i32,
    window_h: i32, window_w: i32, kernel_h: i32, kernel_w: i32,
    stride_h: i32, stride_w: i32, pad_h: i32, pad_w: i32,
}
@group(0) @binding(2) var<uniform> uf_params: UnfoldFold2DParams;

@compute @workgroup_size(256)
fn unfold2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = i32(gid.x);
    let window_size = uf_params.window_h * uf_params.window_w;
    let kernel_size = uf_params.kernel_h * uf_params.kernel_w;
    let total = uf_params.batch * uf_params.channels * kernel_size * window_size;
    if (idx >= total) { return; }
    let window_pos = idx % window_size;
    let col_row = (idx / window_size) % (uf_params.channels * kernel_size);
    let batch = idx / (uf_params.channels * kernel_size * window_size);
    let ow = window_pos % uf_params.window_w;
    let oh = window_pos / uf_params.window_w;
    let kw = col_row % uf_params.kernel_w;
    let kh = (col_row / uf_params.kernel_w) % uf_params.kernel_h;
    let channel = col_row / kernel_size;
    let ih = oh * uf_params.stride_h + kh - uf_params.pad_h;
    let iw = ow * uf_params.stride_w + kw - uf_params.pad_w;
    var value: f32 = 0.0;
    if (ih >= 0 && ih < uf_params.height && iw >= 0 && iw < uf_params.width) {
        let input_idx = ((batch * uf_params.channels + channel) * uf_params.height + ih) * uf_params.width + iw;
        value = uf_input[u32(input_idx)];
    }
    uf_output[gid.x] = value;
}

@compute @workgroup_size(256)
fn fold2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = i32(gid.x);
    let image_size = uf_params.height * uf_params.width;
    let total = uf_params.batch * uf_params.channels * image_size;
    if (idx >= total) { return; }
    let image_pos = idx % image_size;
    let channel = (idx / image_size) % uf_params.channels;
    let batch = idx / (uf_params.channels * image_size);
    let ih = image_pos / uf_params.width;
    let iw = image_pos % uf_params.width;
    let window_size = uf_params.window_h * uf_params.window_w;
    let col_channels = uf_params.channels * uf_params.kernel_h * uf_params.kernel_w;
    var sum: f32 = 0.0;
    for (var kh: i32 = 0; kh < uf_params.kernel_h; kh = kh + 1) {
        let oh_numer = ih + uf_params.pad_h - kh;
        if (oh_numer < 0 || oh_numer % uf_params.stride_h != 0) { continue; }
        let oh = oh_numer / uf_params.stride_h;
        if (oh >= uf_params.window_h) { continue; }
        for (var kw: i32 = 0; kw < uf_params.kernel_w; kw = kw + 1) {
            let ow_numer = iw + uf_params.pad_w - kw;
            if (ow_numer < 0 || ow_numer % uf_params.stride_w != 0) { continue; }
            let ow = ow_numer / uf_params.stride_w;
            if (ow >= uf_params.window_w) { continue; }
            let col_row = (channel * uf_params.kernel_h + kh) * uf_params.kernel_w + kw;
            let input_idx = batch * col_channels * window_size + col_row * window_size + oh * uf_params.window_w + ow;
            sum = sum + uf_input[u32(input_idx)];
        }
    }
    uf_output[gid.x] = sum;
}
";

    /// <summary>
    /// GridSample with alignCorners and paddingMode support.
    /// paddingMode: 0=zeros, 1=border (clamp), 2=reflection.
    /// alignCorners: 0=false maps [-1,1] to [-0.5, size-0.5], 1=true maps [-1,1] to [0, size-1].
    /// </summary>
    public const string GridSampleExtSource = @"
@group(0) @binding(0) var<storage, read> input_a: array<f32>;
@group(0) @binding(1) var<storage, read> input_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

struct GridSampleParams {
    batch_size: u32,
    channels: u32,
    in_height: u32,
    in_width: u32,
    out_spatial: u32,
    padding_mode: u32,
    align_corners: u32,
    _pad: u32,
}
@group(0) @binding(3) var<uniform> params: GridSampleParams;

fn grid_to_pixel(coord: f32, size: u32, align_corners: u32) -> f32 {
    if (align_corners != 0u) {
        return (coord + 1.0) * 0.5 * f32(size - 1u);
    } else {
        return ((coord + 1.0) * f32(size) - 1.0) * 0.5;
    }
}

fn reflect_coord(x: f32, lo: f32, hi: f32) -> f32 {
    // Reflect x into [lo, hi]
    let span = hi - lo;
    if (span <= 0.0) { return lo; }
    var v = x - lo;
    // Normalize to positive
    if (v < 0.0) { v = -v; }
    // Fold into range
    let periods = floor(v / span);
    v = v - periods * span;
    // If odd period, reflect
    if (u32(periods) % 2u == 1u) {
        v = span - v;
    }
    return v + lo;
}

fn apply_padding(px: f32, size: u32, padding_mode: u32, align_corners: u32) -> f32 {
    if (padding_mode == 1u) {
        // Border: clamp to valid range
        if (align_corners != 0u) {
            return clamp(px, 0.0, f32(size - 1u));
        } else {
            return clamp(px, 0.0, f32(size - 1u));
        }
    } else if (padding_mode == 2u) {
        // Reflection
        if (align_corners != 0u) {
            return reflect_coord(px, 0.0, f32(size - 1u));
        } else {
            return reflect_coord(px, -0.5, f32(size) - 0.5);
        }
    }
    // padding_mode == 0: zeros (no coord modification, bounds check at sample time)
    return px;
}

fn sample_with_padding(base_idx: u32, y: i32, x: i32, h: u32, w: u32, padding_mode: u32) -> f32 {
    if (y >= 0 && y < i32(h) && x >= 0 && x < i32(w)) {
        return input_a[base_idx + u32(y) * w + u32(x)];
    }
    if (padding_mode == 0u) {
        return 0.0;  // Zero padding
    }
    // For border/reflection, coords should already be clamped/reflected
    let cy = clamp(y, 0, i32(h) - 1);
    let cx = clamp(x, 0, i32(w) - 1);
    return input_a[base_idx + u32(cy) * w + u32(cx)];
}

@compute @workgroup_size(256)
fn grid_sample_ext(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.channels * params.out_spatial;
    if (idx >= total) { return; }
    let spatial = idx % params.out_spatial;
    let c = (idx / params.out_spatial) % params.channels;
    let n = idx / (params.out_spatial * params.channels);
    let g_idx = (n * params.out_spatial + spatial) * 2u;
    let gx = input_b[g_idx];
    let gy = input_b[g_idx + 1u];
    var px = grid_to_pixel(gx, params.in_width, params.align_corners);
    var py = grid_to_pixel(gy, params.in_height, params.align_corners);
    // #1134: a NaN, infinite or out-of-int-range point samples nothing (the CPU rule); on the bits, as WGSL may assume finite floats.
    if ((bitcast<u32>(px) & 0x7FFFFFFFu) >= 0x4EFFFFFFu || (bitcast<u32>(py) & 0x7FFFFFFFu) >= 0x4EFFFFFFu) { output[idx] = 0.0; return; }
    px = apply_padding(px, params.in_width, params.padding_mode, params.align_corners);
    py = apply_padding(py, params.in_height, params.padding_mode, params.align_corners);
    let x0 = i32(floor(px));
    let y0 = i32(floor(py));
    let fx = px - f32(x0);
    let fy = py - f32(y0);
    let in_base = (n * params.channels + c) * params.in_height * params.in_width;
    let v00 = sample_with_padding(in_base, y0, x0, params.in_height, params.in_width, params.padding_mode);
    let v01 = sample_with_padding(in_base, y0, x0 + 1, params.in_height, params.in_width, params.padding_mode);
    let v10 = sample_with_padding(in_base, y0 + 1, x0, params.in_height, params.in_width, params.padding_mode);
    let v11 = sample_with_padding(in_base, y0 + 1, x0 + 1, params.in_height, params.in_width, params.padding_mode);
    output[idx] = (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11);
}
";

    /// <summary>
    /// LayerNorm backward that computes gradGamma and gradBeta in addition to gradInput.
    /// binding(0)=grad_output, binding(1)=input, binding(2)=gamma, binding(3)=grad_input,
    /// binding(4)=grad_gamma, binding(5)=grad_beta
    /// </summary>
    // The two passes of LayerNormBackwardFullSource as separate modules (#1117). WebGPU builds a pipeline's layout from
    // the bindings its entry point uses, so binding all six buffers of the shared module to either entry point was
    // rejected ("binding index 4 not present in the bind group layout"): each pass now binds exactly what it reads and
    // writes. Both recompute the row statistics from the input and epsilon.
    public const string LayerNormBackwardDataSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> input_data: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_input: array<f32>;

struct LNParams {
    batch_size: u32,
    feature_size: u32,
    epsilon: f32,
    _pad: f32,
}
@group(0) @binding(4) var<uniform> params: LNParams;

@compute @workgroup_size(256)
fn layer_norm_backward_data(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.feature_size;
    if (idx >= total) { return; }
    let f = idx % params.feature_size;
    let base = (idx / params.feature_size) * params.feature_size;
    let N = f32(params.feature_size);
    var mean: f32 = 0.0;
    for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
        mean = mean + input_data[base + i];
    }
    mean = mean / N;
    var variance: f32 = 0.0;
    for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
        let d = input_data[base + i] - mean;
        variance = variance + d * d;
    }
    variance = variance / N;
    let inv_std = 1.0 / sqrt(variance + params.epsilon);
    var sum_dg: f32 = 0.0;
    var sum_dg_xhat: f32 = 0.0;
    for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
        let dg = gamma[i] * grad_output[base + i];
        sum_dg = sum_dg + dg;
        sum_dg_xhat = sum_dg_xhat + dg * (input_data[base + i] - mean) * inv_std;
    }
    let x_hat = (input_data[idx] - mean) * inv_std;
    grad_input[idx] = inv_std * (gamma[f] * grad_output[idx] - (sum_dg + x_hat * sum_dg_xhat) / N);
}
";

    public const string LayerNormBackwardStatsSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> input_data: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_beta: array<f32>;

struct LNParams {
    batch_size: u32,
    feature_size: u32,
    epsilon: f32,
    _pad: f32,
}
@group(0) @binding(4) var<uniform> params: LNParams;

@compute @workgroup_size(256)
fn layer_norm_backward_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= params.feature_size) { return; }
    var sum_grad_beta: f32 = 0.0;
    var sum_grad_gamma: f32 = 0.0;
    for (var n: u32 = 0u; n < params.batch_size; n = n + 1u) {
        let base = n * params.feature_size;
        var mean: f32 = 0.0;
        for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
            mean = mean + input_data[base + i];
        }
        mean = mean / f32(params.feature_size);
        var variance: f32 = 0.0;
        for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
            let d = input_data[base + i] - mean;
            variance = variance + d * d;
        }
        variance = variance / f32(params.feature_size);
        let inv_std = 1.0 / sqrt(variance + params.epsilon);
        let x_hat = (input_data[base + f] - mean) * inv_std;
        sum_grad_beta = sum_grad_beta + grad_output[base + f];
        sum_grad_gamma = sum_grad_gamma + grad_output[base + f] * x_hat;
    }
    grad_beta[f] = sum_grad_beta;
    grad_gamma[f] = sum_grad_gamma;
}
";
    public const string LayerNormBackwardFullSource = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> input_data: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_input: array<f32>;
@group(0) @binding(4) var<storage, read_write> grad_gamma: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_beta: array<f32>;

struct LNParams {
    batch_size: u32,
    feature_size: u32,
    epsilon: f32,
    _pad: f32,
}
@group(0) @binding(6) var<uniform> params: LNParams;

// Pass 1: Compute gradGamma and gradBeta by summing over the batch dimension.
// Each thread handles one feature index.
@compute @workgroup_size(256)
fn layer_norm_backward_stats(@builtin(global_invocation_id) gid: vec3<u32>) {
    let f = gid.x;
    if (f >= params.feature_size) { return; }
    var sum_grad_beta: f32 = 0.0;
    var sum_grad_gamma: f32 = 0.0;
    for (var n: u32 = 0u; n < params.batch_size; n = n + 1u) {
        let base = n * params.feature_size;
        // Compute mean and variance for this batch element
        var mean: f32 = 0.0;
        for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
            mean = mean + input_data[base + i];
        }
        mean = mean / f32(params.feature_size);
        var variance: f32 = 0.0;
        for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
            let d = input_data[base + i] - mean;
            variance = variance + d * d;
        }
        variance = variance / f32(params.feature_size);
        let inv_std = 1.0 / sqrt(variance + params.epsilon);
        let x_hat = (input_data[base + f] - mean) * inv_std;
        sum_grad_beta = sum_grad_beta + grad_output[base + f];
        sum_grad_gamma = sum_grad_gamma + grad_output[base + f] * x_hat;
    }
    grad_beta[f] = sum_grad_beta;
    grad_gamma[f] = sum_grad_gamma;
}

// Pass 2: Compute gradInput per element using the full chain rule.
// Each thread handles one element in the (batch, feature) grid.
@compute @workgroup_size(256)
fn layer_norm_backward_data(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.feature_size;
    if (idx >= total) { return; }
    let n = idx / params.feature_size;
    let f = idx % params.feature_size;
    let base = n * params.feature_size;
    let N = f32(params.feature_size);
    // Compute mean and variance
    var mean: f32 = 0.0;
    for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
        mean = mean + input_data[base + i];
    }
    mean = mean / N;
    var variance: f32 = 0.0;
    for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
        let d = input_data[base + i] - mean;
        variance = variance + d * d;
    }
    variance = variance / N;
    let inv_std = 1.0 / sqrt(variance + params.epsilon);
    // Compute sum of gamma * gradOutput and sum of gamma * gradOutput * x_hat for this sample
    var sum_dg: f32 = 0.0;
    var sum_dg_xhat: f32 = 0.0;
    for (var i: u32 = 0u; i < params.feature_size; i = i + 1u) {
        let go = grad_output[base + i];
        let x_hat_i = (input_data[base + i] - mean) * inv_std;
        sum_dg = sum_dg + gamma[i] * go;
        sum_dg_xhat = sum_dg_xhat + gamma[i] * go * x_hat_i;
    }
    let x_hat = (input_data[idx] - mean) * inv_std;
    grad_input[idx] = inv_std * (gamma[f] * grad_output[idx] - (sum_dg + x_hat * sum_dg_xhat) / N);
}
";

    /// <summary>
    /// Adaptive average pool 2D with proper per-position bin boundaries.
    /// Uses floor/ceil formula: startH = floor(oh * inH / outH), endH = ceil((oh+1) * inH / outH).
    /// </summary>
    public const string AdaptiveAvgPool2DSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct AdaptivePoolParams {
    batch_size: u32,
    channels: u32,
    in_height: u32,
    in_width: u32,
    out_height: u32,
    out_width: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(2) var<uniform> params: AdaptivePoolParams;

@compute @workgroup_size(8, 8, 1)
fn adaptive_avg_pool2d(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_x = gid.x;
    let out_y = gid.y;
    let c = gid.z % params.channels;
    let batch = gid.z / params.channels;
    if (out_x >= params.out_width || out_y >= params.out_height || batch >= params.batch_size) { return; }
    // Compute bin boundaries using floor/ceil for proper adaptive pooling
    let start_h = u32(floor(f32(out_y * params.in_height) / f32(params.out_height)));
    let end_h = u32(ceil(f32((out_y + 1u) * params.in_height) / f32(params.out_height)));
    let start_w = u32(floor(f32(out_x * params.in_width) / f32(params.out_width)));
    let end_w = u32(ceil(f32((out_x + 1u) * params.in_width) / f32(params.out_width)));
    var sum: f32 = 0.0;
    var count: f32 = 0.0;
    for (var ih: u32 = start_h; ih < end_h; ih = ih + 1u) {
        for (var iw: u32 = start_w; iw < end_w; iw = iw + 1u) {
            let in_idx = batch * params.channels * params.in_height * params.in_width
                       + c * params.in_height * params.in_width
                       + ih * params.in_width + iw;
            sum = sum + input[in_idx];
            count = count + 1.0;
        }
    }
    let out_idx = batch * params.channels * params.out_height * params.out_width
                + c * params.out_height * params.out_width
                + out_y * params.out_width + out_x;
    output[out_idx] = sum / max(count, 1.0);
}
";

    /// <summary>
    /// Attention backward kernel: computes gradients for query, key, value.
    /// 6 buffers: gradOutput, query, key, value, gradQuery (output), gradKey+gradValue combined (output).
    /// </summary>
    public const string AttentionBackwardSource = @"
@group(0) @binding(0) var<storage, read> grad_out: array<f32>;
@group(0) @binding(1) var<storage, read> query: array<f32>;
@group(0) @binding(2) var<storage, read> key: array<f32>;
@group(0) @binding(3) var<storage, read> value: array<f32>;
@group(0) @binding(4) var<storage, read_write> grad_query: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad_kv: array<f32>;

struct AttnBwdParams {
    batch_heads: u32,
    seq_len: u32,
    head_dim: u32,
    _pad: u32,
}
@group(0) @binding(6) var<uniform> params: AttnBwdParams;

@compute @workgroup_size(256)
fn attention_backward_query(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_heads * params.seq_len * params.head_dim;
    if (idx >= total) { return; }
    let d = idx % params.head_dim;
    let q_pos = (idx / params.head_dim) % params.seq_len;
    let bh = idx / (params.head_dim * params.seq_len);
    let scale = 1.0 / sqrt(f32(params.head_dim));
    let qkv_base = bh * params.seq_len * params.head_dim;
    let q_base = qkv_base + q_pos * params.head_dim;
    // Recompute attention weights for this query position
    var max_score: f32 = -3.402823e+38;
    for (var k_pos: u32 = 0u; k_pos < params.seq_len; k_pos = k_pos + 1u) {
        var dot: f32 = 0.0;
        for (var i: u32 = 0u; i < params.head_dim; i = i + 1u) {
            dot += query[q_base + i] * key[qkv_base + k_pos * params.head_dim + i];
        }
        max_score = max(max_score, dot * scale);
    }
    var sum_exp: f32 = 0.0;
    for (var k_pos: u32 = 0u; k_pos < params.seq_len; k_pos = k_pos + 1u) {
        var dot: f32 = 0.0;
        for (var i: u32 = 0u; i < params.head_dim; i = i + 1u) {
            dot += query[q_base + i] * key[qkv_base + k_pos * params.head_dim + i];
        }
        sum_exp += exp(dot * scale - max_score);
    }
    // Compute dQ[q_pos, d] = sum_k attn_weight[q_pos, k_pos] * (scale * K[k_pos, d] * dS)
    // where dS[q_pos, k_pos] = sum_d' (grad_out[q_pos, d'] * V[k_pos, d'])
    // Then dQ = sum_k softmax_grad * K[k_pos, d] * scale
    var grad_q_val: f32 = 0.0;
    for (var k_pos: u32 = 0u; k_pos < params.seq_len; k_pos = k_pos + 1u) {
        var dot: f32 = 0.0;
        for (var i: u32 = 0u; i < params.head_dim; i = i + 1u) {
            dot += query[q_base + i] * key[qkv_base + k_pos * params.head_dim + i];
        }
        let attn_w = exp(dot * scale - max_score) / sum_exp;
        // dScore = sum_d'(grad_out[q,d'] * V[k,d'])
        var d_score: f32 = 0.0;
        for (var dd: u32 = 0u; dd < params.head_dim; dd = dd + 1u) {
            d_score += grad_out[qkv_base + q_pos * params.head_dim + dd] * value[qkv_base + k_pos * params.head_dim + dd];
        }
        // Softmax backward: dAttn = attn_w * (dScore - sum_j(attn_j * dScore_j))
        // We approximate by accumulating directly: dQ += dAttn * K * scale
        // Full computation needs dAttn adjustment, but we compute dQ as:
        // dQ[d] = scale * sum_k( attn_w * d_score * K[k, d] )
        // Then subtract the weighted mean: - scale * sum_k( attn_w * weighted_sum * K[k, d] )
        grad_q_val += attn_w * d_score * key[qkv_base + k_pos * params.head_dim + d] * scale;
    }
    // Correct with softmax Jacobian: subtract attn-weighted sum
    var weighted_dscore_sum: f32 = 0.0;
    for (var k_pos: u32 = 0u; k_pos < params.seq_len; k_pos = k_pos + 1u) {
        var dot: f32 = 0.0;
        for (var i: u32 = 0u; i < params.head_dim; i = i + 1u) {
            dot += query[q_base + i] * key[qkv_base + k_pos * params.head_dim + i];
        }
        let attn_w = exp(dot * scale - max_score) / sum_exp;
        var d_score: f32 = 0.0;
        for (var dd: u32 = 0u; dd < params.head_dim; dd = dd + 1u) {
            d_score += grad_out[qkv_base + q_pos * params.head_dim + dd] * value[qkv_base + k_pos * params.head_dim + dd];
        }
        weighted_dscore_sum += attn_w * d_score;
    }
    var correction: f32 = 0.0;
    for (var k_pos: u32 = 0u; k_pos < params.seq_len; k_pos = k_pos + 1u) {
        var dot: f32 = 0.0;
        for (var i: u32 = 0u; i < params.head_dim; i = i + 1u) {
            dot += query[q_base + i] * key[qkv_base + k_pos * params.head_dim + i];
        }
        let attn_w = exp(dot * scale - max_score) / sum_exp;
        correction += attn_w * key[qkv_base + k_pos * params.head_dim + d] * scale;
    }
    grad_query[idx] = grad_q_val - weighted_dscore_sum * correction;
}

@compute @workgroup_size(256)
fn attention_backward_kv(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_heads * params.seq_len * params.head_dim;
    if (idx >= total) { return; }
    let d = idx % params.head_dim;
    let k_pos = (idx / params.head_dim) % params.seq_len;
    let bh = idx / (params.head_dim * params.seq_len);
    let scale = 1.0 / sqrt(f32(params.head_dim));
    let qkv_base = bh * params.seq_len * params.head_dim;
    // grad_kv: first half = gradKey, second half = gradValue
    // Compute gradK[k_pos, d] and gradV[k_pos, d]
    var grad_k_val: f32 = 0.0;
    var grad_v_val: f32 = 0.0;
    for (var q_pos: u32 = 0u; q_pos < params.seq_len; q_pos = q_pos + 1u) {
        let q_base = qkv_base + q_pos * params.head_dim;
        // Recompute attention weight for (q_pos, k_pos)
        var max_score: f32 = -3.402823e+38;
        for (var kk: u32 = 0u; kk < params.seq_len; kk = kk + 1u) {
            var dot: f32 = 0.0;
            for (var i: u32 = 0u; i < params.head_dim; i = i + 1u) {
                dot += query[q_base + i] * key[qkv_base + kk * params.head_dim + i];
            }
            max_score = max(max_score, dot * scale);
        }
        var sum_exp: f32 = 0.0;
        var this_exp: f32 = 0.0;
        for (var kk: u32 = 0u; kk < params.seq_len; kk = kk + 1u) {
            var dot: f32 = 0.0;
            for (var i: u32 = 0u; i < params.head_dim; i = i + 1u) {
                dot += query[q_base + i] * key[qkv_base + kk * params.head_dim + i];
            }
            let e = exp(dot * scale - max_score);
            sum_exp += e;
            if (kk == k_pos) { this_exp = e; }
        }
        let attn_w = this_exp / sum_exp;
        // dScore for softmax backward
        var d_score: f32 = 0.0;
        for (var dd: u32 = 0u; dd < params.head_dim; dd = dd + 1u) {
            d_score += grad_out[q_base + dd] * value[qkv_base + k_pos * params.head_dim + dd];
        }
        var weighted_dscore_sum: f32 = 0.0;
        for (var kk: u32 = 0u; kk < params.seq_len; kk = kk + 1u) {
            var dot2: f32 = 0.0;
            for (var i: u32 = 0u; i < params.head_dim; i = i + 1u) {
                dot2 += query[q_base + i] * key[qkv_base + kk * params.head_dim + i];
            }
            let aw = exp(dot2 * scale - max_score) / sum_exp;
            var ds: f32 = 0.0;
            for (var dd: u32 = 0u; dd < params.head_dim; dd = dd + 1u) {
                ds += grad_out[q_base + dd] * value[qkv_base + kk * params.head_dim + dd];
            }
            weighted_dscore_sum += aw * ds;
        }
        let d_attn = attn_w * (d_score - weighted_dscore_sum);
        // gradK[k_pos, d] += d_attn * Q[q_pos, d] * scale
        grad_k_val += d_attn * query[q_base + d] * scale;
        // gradV[k_pos, d] += attn_w * grad_out[q_pos, d]
        grad_v_val += attn_w * grad_out[q_base + d];
    }
    grad_kv[idx] = grad_k_val;
    grad_kv[total + idx] = grad_v_val;
}
";

    /// <summary>
    /// Fully resident attention backward for self-attention, cross-attention, and grouped-query
    /// attention. It consumes materialized weights when available or recomputes them for FlashAttention.
    /// </summary>
    public const string AttentionBackwardResidentSource = @"
@group(0) @binding(0) var<storage, read> backward_grad_out: array<f32>;
@group(0) @binding(1) var<storage, read> backward_query: array<f32>;
@group(0) @binding(2) var<storage, read> backward_key: array<f32>;
@group(0) @binding(3) var<storage, read> backward_value: array<f32>;
@group(0) @binding(4) var<storage, read> backward_weights: array<f32>;
@group(0) @binding(5) var<storage, read> backward_bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> backward_grad_primary: array<f32>;
@group(0) @binding(7) var<storage, read_write> backward_grad_secondary: array<f32>;

struct AttentionBackwardResidentParams {
    batch_size: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    seq_q: u32,
    seq_k: u32,
    head_dim: u32,
    queries_per_kv: u32,
    is_causal: u32,
    scale: f32,
    has_bias: u32,
    bias_batch_stride: u32,
    use_weights: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
    causal_offset: i32,
    drop_threshold: u32,
    drop_seed_lo: u32,
    drop_seed_hi: u32,
    drop_keep_scale: f32,
}
@group(0) @binding(8) var<uniform> backward_params: AttentionBackwardResidentParams;

// Fused attention dropout (AiDotNet.Tensors.Engines.Autodiff.AttentionDropoutMask), the hash every backend carries:
// weight (row, col) of slice b * heads + head is kept when it reaches drop_threshold (rate * 2^32). The multiplier
// is drop_keep_scale when kept, 0 when dropped, exactly 1 with dropout off.
fn attn_drop_mix_bwd(v: u32) -> u32 {
    var x = v;
    x = x ^ (x >> 16u); x = x * 0x85EBCA6Bu; x = x ^ (x >> 13u); x = x * 0xC2B2AE35u; x = x ^ (x >> 16u);
    return x;
}
fn attn_drop_factor_bwd(slice: u32, row: u32, col: u32) -> f32 {
    if (backward_params.drop_threshold == 0u) { return 1.0; }
    var h = backward_params.drop_seed_lo ^ attn_drop_mix_bwd(backward_params.drop_seed_hi + slice * 0x9E3779B1u);
    h = attn_drop_mix_bwd(h ^ (row * 0x85EBCA77u));
    h = attn_drop_mix_bwd(h ^ (col * 0xC2B2AE3Du));
    return select(0.0, backward_params.drop_keep_scale, h >= backward_params.drop_threshold);
}
// Z P dP with dropout on: the probability meets the keep scale first (Z dP alone can overflow where P Z dP - P D is
// in range), and a dropped key's dP never enters (Inf * 0 is NaN). Exactly P dP with dropout off.
fn attn_drop_weighted_bwd(p: f32, z: f32, dp: f32) -> f32 {
    if (backward_params.drop_threshold == 0u) { return p * dp; }
    return select(0.0, (p * z) * dp, z > 0.0);
}
// The unscaled dS = P (Z dP - D) in that order; exactly P (dP - D) with dropout off.
fn attn_drop_grad_score_bwd(p: f32, z: f32, dp: f32, d: f32) -> f32 {
    if (backward_params.drop_threshold == 0u) { return p * (dp - d); }
    return attn_drop_weighted_bwd(p, z, dp) - p * d;
}

fn attention_backward_resident_score(b: u32, q_head: u32, kv_head: u32, q_pos: u32, k_pos: u32) -> f32 {
    if (backward_params.is_causal != 0u && i32(k_pos) > i32(q_pos) + backward_params.causal_offset) {
        return -3.402823e+38;
    }

    let q_base = ((b * backward_params.num_q_heads + q_head) * backward_params.seq_q + q_pos)
        * backward_params.head_dim;
    let k_base = ((b * backward_params.num_kv_heads + kv_head) * backward_params.seq_k + k_pos)
        * backward_params.head_dim;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < backward_params.head_dim; d = d + 1u) {
        dot = dot + backward_query[q_base + d] * backward_key[k_base + d];
    }

    var score = dot * backward_params.scale;
    if (backward_params.has_bias != 0u) {
        var bias_base: u32 = 0u;
        if (backward_params.bias_batch_stride != 0u) {
            bias_base = b * backward_params.bias_batch_stride;
        }
        let bias_idx = bias_base
            + q_head * backward_params.seq_q * backward_params.seq_k
            + q_pos * backward_params.seq_k + k_pos;
        score = score + backward_bias[bias_idx];
    }
    return score;
}

fn attention_backward_resident_weight(
    row: u32, b: u32, q_head: u32, kv_head: u32, q_pos: u32, k_pos: u32,
    max_score: f32, sum_exp: f32) -> f32 {
    if (backward_params.use_weights != 0u) {
        return backward_weights[row * backward_params.seq_k + k_pos];
    }
    return exp(attention_backward_resident_score(b, q_head, kv_head, q_pos, k_pos) - max_score) / sum_exp;
}

// Range-safe arithmetic for the dropout path (dropout ON only; dropout off keeps the plain expressions). WGSL does not
// guarantee Inf or NaN, so every intermediate is finite by construction and nothing tests for them. Values that can
// leave f32 range are carried as (mantissa, i32 exponent); powers of two and operand shifts act on the exponent bits
// (exact), the exponent clamped to [-126, 127] where a constant is built. An operand is shifted only once it reaches
// 2^(cap+1), so ordinary values take the plain arithmetic.
fn rs_pow2_bwd(k: i32) -> f32 { return bitcast<f32>(u32(clamp(k, -126, 127) + 127) << 23u); }
fn rs_exp_bwd(x: f32) -> i32 { return i32((bitcast<u32>(x) >> 23u) & 0xFFu) - 127; }
fn rs_mant_bwd(x: f32) -> f32 {
    let b = bitcast<u32>(x);
    if (((b >> 23u) & 0xFFu) == 0u) { return x; }
    return bitcast<f32>((b & 0x807FFFFFu) | 0x3F000000u);
}
fn rs_mexp_bwd(x: f32) -> i32 {
    let e = (bitcast<u32>(x) >> 23u) & 0xFFu;
    if (e == 0u) { return 0; }
    return i32(e) - 126;
}
// x * 2^k on the exponent bits when x and the result are normal, otherwise by multiplication in steps.
fn rs_scale_bwd(x0: f32, k0: i32) -> f32 {
    let b = bitcast<u32>(x0);
    let e = i32((b >> 23u) & 0xFFu);
    let ne = e + k0;
    if (e != 0 && e != 255 && ne >= 1 && ne <= 254) { return bitcast<f32>((b & 0x807FFFFFu) | (u32(ne) << 23u)); }
    var x = x0;
    var k = clamp(k0, -320, 320);
    for (var i: i32 = 0; i < 3 && k > 127; i = i + 1) { x = x * rs_pow2_bwd(127); k = k - 127; }
    for (var i: i32 = 0; i < 3 && k < -126; i = i + 1) { x = x * rs_pow2_bwd(-126); k = k + 126; }
    return x * rs_pow2_bwd(k);
}
// x * 2^-a for a >= 0 on the exponent bits (a result below the normal range flushes to a signed zero).
fn rs_down_bwd(x: f32, a: i32) -> f32 {
    let b = bitcast<u32>(x);
    if (a <= 0) { return x; }
    if (i32((b >> 23u) & 0xFFu) - a >= 1) { return bitcast<f32>(b - (u32(a) << 23u)); }
    return bitcast<f32>(b & 0x80000000u);
}
fn rs_ceil_log2_bwd(n: u32) -> i32 {
    var s: i32 = 0;
    loop { if (s >= 31 || (1u << u32(s)) >= n) { break; } s = s + 1; }
    return s;
}
struct RsRowBwd { a_g: i32, a_v: i32, d_mant: f32, d_exp: i32, }
struct RsDsBwd { m: f32, e: i32, }
fn rs_causal_excluded_bwd(q_pos: u32, k_pos: u32) -> bool {
    return backward_params.is_causal != 0u && i32(k_pos) > i32(q_pos) + backward_params.causal_offset;
}
// Dropout backward per row: a_g / a_v shift dO and the kept keys' V (the cap keeps head_dim products times P Z weights
// summing to under 2^K, K = exponent of the keep scale + 1, below 2^124), and D = sum_kept (P Z) dP is carried as
// (mantissa, exponent). A dropped key's dP is never formed.
fn rs_row_terms_bwd(row: u32, b: u32, q_head: u32, kv_head: u32, q_pos: u32, max_score: f32, sum_exp: f32) -> RsRowBwd {
    let grad_out_base = row * backward_params.head_dim;
    let value_head_base = (b * backward_params.num_kv_heads + kv_head) * backward_params.seq_k * backward_params.head_dim;
    let slice = row / backward_params.seq_q;
    let cap = (122 - rs_ceil_log2_bwd(backward_params.head_dim) - (rs_exp_bwd(backward_params.drop_keep_scale) + 1)) / 2;
    var g_max: f32 = 0.0;
    var v_max: f32 = 0.0;
    for (var od: u32 = 0u; od < backward_params.head_dim; od = od + 1u) {
        g_max = max(g_max, abs(backward_grad_out[grad_out_base + od]));
    }
    for (var kk: u32 = 0u; kk < backward_params.seq_k; kk = kk + 1u) {
        if (rs_causal_excluded_bwd(q_pos, kk) || attn_drop_factor_bwd(slice, q_pos, kk) == 0.0) { continue; }
        for (var od: u32 = 0u; od < backward_params.head_dim; od = od + 1u) {
            v_max = max(v_max, abs(backward_value[value_head_base + kk * backward_params.head_dim + od]));
        }
    }
    var t: RsRowBwd;
    t.a_g = max(0, rs_exp_bwd(g_max) - cap);
    t.a_v = max(0, rs_exp_bwd(v_max) - cap);
    var dot: f32 = 0.0;
    for (var kk: u32 = 0u; kk < backward_params.seq_k; kk = kk + 1u) {
        let z = attn_drop_factor_bwd(slice, q_pos, kk);
        if (rs_causal_excluded_bwd(q_pos, kk) || z == 0.0) { continue; }
        let weight = attention_backward_resident_weight(row, b, q_head, kv_head, q_pos, kk, max_score, sum_exp);
        var dp: f32 = 0.0;
        for (var od: u32 = 0u; od < backward_params.head_dim; od = od + 1u) {
            dp = dp + rs_down_bwd(backward_grad_out[grad_out_base + od], t.a_g)
                * rs_down_bwd(backward_value[value_head_base + kk * backward_params.head_dim + od], t.a_v);
        }
        dot = dot + (weight * z) * dp;
    }
    t.d_exp = t.a_g + t.a_v + rs_mexp_bwd(dot);
    t.d_mant = rs_mant_bwd(dot);
    return t;
}
// dS = ((P Z) dP - P D) scale of one key with dropout on, as mantissa and exponent: the terms are aligned on the larger
// exponent (the smaller scaled down) and the attention scale is folded as its mantissa and exponent.
fn rs_key_ds_bwd(row: u32, b: u32, q_head: u32, kv_head: u32, q_pos: u32, k_pos: u32, max_score: f32, sum_exp: f32,
    t: RsRowBwd) -> RsDsBwd {
    var r: RsDsBwd;
    r.m = 0.0;
    r.e = 0;
    if (rs_causal_excluded_bwd(q_pos, k_pos)) { return r; }
    let p = attention_backward_resident_weight(row, b, q_head, kv_head, q_pos, k_pos, max_score, sum_exp);
    let z = attn_drop_factor_bwd(row / backward_params.seq_q, q_pos, k_pos);
    var a: f32 = 0.0;
    var a_exp: i32 = 0;
    if (z > 0.0) {
        let grad_out_base = row * backward_params.head_dim;
        let value_base = ((b * backward_params.num_kv_heads + kv_head) * backward_params.seq_k + k_pos) * backward_params.head_dim;
        var dp: f32 = 0.0;
        for (var od: u32 = 0u; od < backward_params.head_dim; od = od + 1u) {
            dp = dp + rs_down_bwd(backward_grad_out[grad_out_base + od], t.a_g)
                * rs_down_bwd(backward_value[value_base + od], t.a_v);
        }
        a = (p * z) * rs_mant_bwd(dp);
        a_exp = t.a_g + t.a_v + rs_mexp_bwd(dp);
    }
    let bterm = p * t.d_mant;
    var big = max(a_exp, t.d_exp);
    if (a == 0.0) { big = t.d_exp; } else if (bterm == 0.0) { big = a_exp; }
    let x = (rs_scale_bwd(a, a_exp - big) - rs_scale_bwd(bterm, t.d_exp - big)) * rs_mant_bwd(backward_params.scale);
    r.e = big + rs_mexp_bwd(backward_params.scale) + rs_mexp_bwd(x);
    r.m = rs_mant_bwd(x);
    return r;
}

@compute @workgroup_size(256)
fn attention_backward_resident_query(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = backward_params.batch_size * backward_params.num_q_heads
        * backward_params.seq_q * backward_params.head_dim;
    if (idx >= total) { return; }

    let d = idx % backward_params.head_dim;
    let row = idx / backward_params.head_dim;
    let q_pos = row % backward_params.seq_q;
    let q_head = (row / backward_params.seq_q) % backward_params.num_q_heads;
    let b = row / (backward_params.seq_q * backward_params.num_q_heads);
    let kv_head = q_head / backward_params.queries_per_kv;
    let grad_out_base = row * backward_params.head_dim;
    let value_head_base = (b * backward_params.num_kv_heads + kv_head)
        * backward_params.seq_k * backward_params.head_dim;

    var max_score: f32 = -3.402823e+38;
    var sum_exp: f32 = 0.0;
    if (backward_params.use_weights == 0u) {
        for (var k_pos: u32 = 0u; k_pos < backward_params.seq_k; k_pos = k_pos + 1u) {
            max_score = max(max_score,
                attention_backward_resident_score(b, q_head, kv_head, q_pos, k_pos));
        }
        for (var k_pos: u32 = 0u; k_pos < backward_params.seq_k; k_pos = k_pos + 1u) {
            sum_exp = sum_exp + exp(
                attention_backward_resident_score(b, q_head, kv_head, q_pos, k_pos) - max_score);
        }
    }

    if (backward_params.drop_threshold != 0u) {
        // Dropout on: each dS (scale folded) times K restored stepwise from its mantissa.
        let t = rs_row_terms_bwd(row, b, q_head, kv_head, q_pos, max_score, sum_exp);
        var grad_q_rs: f32 = 0.0;
        for (var k_pos: u32 = 0u; k_pos < backward_params.seq_k; k_pos = k_pos + 1u) {
            let ds = rs_key_ds_bwd(row, b, q_head, kv_head, q_pos, k_pos, max_score, sum_exp, t);
            grad_q_rs = grad_q_rs
                + rs_scale_bwd(ds.m * backward_key[value_head_base + k_pos * backward_params.head_dim + d], ds.e);
        }
        backward_grad_primary[idx] = grad_q_rs;
        return;
    }

    var weighted_grad_sum: f32 = 0.0;
    for (var k_pos: u32 = 0u; k_pos < backward_params.seq_k; k_pos = k_pos + 1u) {
        let weight = attention_backward_resident_weight(
            row, b, q_head, kv_head, q_pos, k_pos, max_score, sum_exp);
        var grad_weight: f32 = 0.0;
        for (var od: u32 = 0u; od < backward_params.head_dim; od = od + 1u) {
            grad_weight = grad_weight + backward_grad_out[grad_out_base + od]
                * backward_value[value_head_base + k_pos * backward_params.head_dim + od];
        }
        // With dropout (Z the multiplier): D = sum Z P dP = dO . O and dS = P (Z dP - D).
        weighted_grad_sum = weighted_grad_sum + attn_drop_weighted_bwd(
            weight, attn_drop_factor_bwd(row / backward_params.seq_q, q_pos, k_pos), grad_weight);
    }

    var grad_q: f32 = 0.0;
    for (var k_pos: u32 = 0u; k_pos < backward_params.seq_k; k_pos = k_pos + 1u) {
        let weight = attention_backward_resident_weight(
            row, b, q_head, kv_head, q_pos, k_pos, max_score, sum_exp);
        var grad_weight: f32 = 0.0;
        for (var od: u32 = 0u; od < backward_params.head_dim; od = od + 1u) {
            grad_weight = grad_weight + backward_grad_out[grad_out_base + od]
                * backward_value[value_head_base + k_pos * backward_params.head_dim + od];
        }
        let grad_score = attn_drop_grad_score_bwd(
            weight, attn_drop_factor_bwd(row / backward_params.seq_q, q_pos, k_pos), grad_weight, weighted_grad_sum);
        grad_q = grad_q + grad_score
            * backward_key[value_head_base + k_pos * backward_params.head_dim + d]
            * backward_params.scale;
    }
    backward_grad_primary[idx] = grad_q;
}

@compute @workgroup_size(256)
fn attention_backward_resident_key_value(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = backward_params.batch_size * backward_params.num_kv_heads
        * backward_params.seq_k * backward_params.head_dim;
    if (idx >= total) { return; }

    let d = idx % backward_params.head_dim;
    let k_pos = (idx / backward_params.head_dim) % backward_params.seq_k;
    let kv_head = (idx / (backward_params.head_dim * backward_params.seq_k))
        % backward_params.num_kv_heads;
    let b = idx / (backward_params.head_dim * backward_params.seq_k * backward_params.num_kv_heads);
    let first_q_head = kv_head * backward_params.queries_per_kv;
    let last_q_head = min(first_q_head + backward_params.queries_per_kv, backward_params.num_q_heads);

    var grad_k: f32 = 0.0;
    var grad_v: f32 = 0.0;
    for (var q_head = first_q_head; q_head < last_q_head; q_head = q_head + 1u) {
        for (var q_pos: u32 = 0u; q_pos < backward_params.seq_q; q_pos = q_pos + 1u) {
            let row = (b * backward_params.num_q_heads + q_head) * backward_params.seq_q + q_pos;
            let grad_out_base = row * backward_params.head_dim;
            let kv_head_base = (b * backward_params.num_kv_heads + kv_head)
                * backward_params.seq_k * backward_params.head_dim;

            var max_score: f32 = -3.402823e+38;
            var sum_exp: f32 = 0.0;
            if (backward_params.use_weights == 0u) {
                for (var kk: u32 = 0u; kk < backward_params.seq_k; kk = kk + 1u) {
                    max_score = max(max_score,
                        attention_backward_resident_score(b, q_head, kv_head, q_pos, kk));
                }
                for (var kk: u32 = 0u; kk < backward_params.seq_k; kk = kk + 1u) {
                    sum_exp = sum_exp + exp(
                        attention_backward_resident_score(b, q_head, kv_head, q_pos, kk) - max_score);
                }
            }

            if (backward_params.drop_threshold != 0u) {
                // Dropout on: dS (scale folded) times Q restored stepwise from its mantissa; dV as with dropout off.
                let t = rs_row_terms_bwd(row, b, q_head, kv_head, q_pos, max_score, sum_exp);
                let ds = rs_key_ds_bwd(row, b, q_head, kv_head, q_pos, k_pos, max_score, sum_exp, t);
                let q_idx_rs = ((b * backward_params.num_q_heads + q_head) * backward_params.seq_q + q_pos)
                    * backward_params.head_dim + d;
                grad_k = grad_k + rs_scale_bwd(ds.m * backward_query[q_idx_rs], ds.e);
                let weight_rs = attention_backward_resident_weight(
                    row, b, q_head, kv_head, q_pos, k_pos, max_score, sum_exp);
                grad_v = grad_v + weight_rs * attn_drop_factor_bwd(row / backward_params.seq_q, q_pos, k_pos)
                    * backward_grad_out[grad_out_base + d];
                continue;
            }

            var weighted_grad_sum: f32 = 0.0;
            for (var kk: u32 = 0u; kk < backward_params.seq_k; kk = kk + 1u) {
                let kk_weight = attention_backward_resident_weight(
                    row, b, q_head, kv_head, q_pos, kk, max_score, sum_exp);
                var kk_grad_weight: f32 = 0.0;
                for (var od: u32 = 0u; od < backward_params.head_dim; od = od + 1u) {
                    kk_grad_weight = kk_grad_weight + backward_grad_out[grad_out_base + od]
                        * backward_value[kv_head_base + kk * backward_params.head_dim + od];
                }
                weighted_grad_sum = weighted_grad_sum + attn_drop_weighted_bwd(
                    kk_weight, attn_drop_factor_bwd(row / backward_params.seq_q, q_pos, kk), kk_grad_weight);
            }

            let weight = attention_backward_resident_weight(
                row, b, q_head, kv_head, q_pos, k_pos, max_score, sum_exp);
            var grad_weight: f32 = 0.0;
            for (var od: u32 = 0u; od < backward_params.head_dim; od = od + 1u) {
                grad_weight = grad_weight + backward_grad_out[grad_out_base + od]
                    * backward_value[kv_head_base + k_pos * backward_params.head_dim + od];
            }
            let drop_z = attn_drop_factor_bwd(row / backward_params.seq_q, q_pos, k_pos);
            let grad_score = attn_drop_grad_score_bwd(weight, drop_z, grad_weight, weighted_grad_sum);
            let q_idx = ((b * backward_params.num_q_heads + q_head) * backward_params.seq_q + q_pos)
                * backward_params.head_dim + d;
            grad_k = grad_k + grad_score * backward_query[q_idx] * backward_params.scale;
            grad_v = grad_v + weight * drop_z * backward_grad_out[grad_out_base + d];
        }
    }

    backward_grad_primary[idx] = grad_k;
    backward_grad_secondary[idx] = grad_v;
}
";

    /// <summary>
    /// Grouped Query Attention kernel: maps Q-heads to KV-heads via head_ratio.
    /// 4 buffers: query, key, value, output.
    /// </summary>
    public const string GroupedQueryAttentionSource = @"
@group(0) @binding(0) var<storage, read> query: array<f32>;
@group(0) @binding(1) var<storage, read> key: array<f32>;
@group(0) @binding(2) var<storage, read> value: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

struct GqaParams {
    batch_size: u32,
    num_q_heads: u32,
    num_kv_heads: u32,
    seq_len: u32,
    head_dim: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}
@group(0) @binding(4) var<uniform> params: GqaParams;

@compute @workgroup_size(256)
fn grouped_query_attention(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.num_q_heads * params.seq_len * params.head_dim;
    if (idx >= total) { return; }
    let d = idx % params.head_dim;
    let q_pos = (idx / params.head_dim) % params.seq_len;
    let q_head = (idx / (params.head_dim * params.seq_len)) % params.num_q_heads;
    let b = idx / (params.head_dim * params.seq_len * params.num_q_heads);
    // Map query head to KV head: kv_head = q_head / (num_q_heads / num_kv_heads)
    let head_ratio = params.num_q_heads / params.num_kv_heads;
    let kv_head = q_head / head_ratio;
    let scale = 1.0 / sqrt(f32(params.head_dim));
    let q_base = (b * params.num_q_heads + q_head) * params.seq_len * params.head_dim + q_pos * params.head_dim;
    let kv_base = (b * params.num_kv_heads + kv_head) * params.seq_len * params.head_dim;
    // Softmax attention
    var max_score: f32 = -3.402823e+38;
    for (var k_pos: u32 = 0u; k_pos < params.seq_len; k_pos = k_pos + 1u) {
        var dot: f32 = 0.0;
        for (var i: u32 = 0u; i < params.head_dim; i = i + 1u) {
            dot += query[q_base - d + i] * key[kv_base + k_pos * params.head_dim + i];
        }
        max_score = max(max_score, dot * scale);
    }
    var sum_exp: f32 = 0.0;
    var result: f32 = 0.0;
    for (var k_pos: u32 = 0u; k_pos < params.seq_len; k_pos = k_pos + 1u) {
        var dot: f32 = 0.0;
        for (var i: u32 = 0u; i < params.head_dim; i = i + 1u) {
            dot += query[q_base - d + i] * key[kv_base + k_pos * params.head_dim + i];
        }
        let weight = exp(dot * scale - max_score);
        sum_exp += weight;
        result += weight * value[kv_base + k_pos * params.head_dim + d];
    }
    output[idx] = result / sum_exp;
}
";

    /// <summary>
    /// FP16/FP32 conversion via WGSL: truncate mantissa for FP16, reconstruct for FP32.
    /// IEEE 754 half-precision: 1 sign, 5 exponent, 10 mantissa bits.
    /// </summary>
    public const string Fp16ConvertSource = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct ConvertParams {
    size: u32,
    direction: u32, // 0 = to_fp16 (truncate), 1 = from_fp16 (passthrough)
}
@group(0) @binding(2) var<uniform> params: ConvertParams;

@compute @workgroup_size(256)
fn fp16_convert(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.size) { return; }
    let val = input[idx];
    if (params.direction == 0u) {
        // FP32 -> FP16 emulation: truncate mantissa to 10 bits
        let bits = bitcast<u32>(val);
        let sign = (bits >> 31u) & 1u;
        let exp_bits = (bits >> 23u) & 0xFFu;
        let mantissa = bits & 0x7FFFFFu;
        // Handle special cases
        if (exp_bits == 0xFFu) {
            // Inf/NaN: preserve
            output[idx] = val;
            return;
        }
        let fp16_exp_bias: i32 = 15;
        let fp32_exp_bias: i32 = 127;
        let exp_val: i32 = i32(exp_bits) - fp32_exp_bias;
        if (exp_val < -14) {
            // Underflow to zero (subnormal in FP16 range)
            output[idx] = select(-0.0, 0.0, sign == 0u);
            return;
        }
        if (exp_val > 15) {
            // Overflow to infinity
            let inf_bits = (sign << 31u) | 0x7F800000u;
            output[idx] = bitcast<f32>(inf_bits);
            return;
        }
        // Truncate mantissa: keep top 10 bits of 23-bit mantissa
        let truncated_mantissa = mantissa & 0x7FE000u; // mask off bottom 13 bits
        let result_bits = (sign << 31u) | (exp_bits << 23u) | truncated_mantissa;
        output[idx] = bitcast<f32>(result_bits);
    } else {
        // FP16 -> FP32: data is already in FP32 with truncated precision, passthrough
        output[idx] = val;
    }
}
";

    /// <summary>
    /// FUSED im2col + FP32→FP16, writing the column matrix in the TRANSPOSED [K, N] layout
    /// (K = channels·kernelH·kernelW, N = batch·outH·outW) so a conv becomes a plain NN GEMM
    /// <c>out[outC, N] = weights[outC, K] · col[K, N]</c> via <see cref="GemmFp16In32fOut"/> — the
    /// industry FP16-conv path (#1650/#638). WebGPU counterpart of the validated CUDA
    /// <c>im2col_kn_fp16hw</c> kernel: one invocation per col element (t in [0, N·K)), identical index
    /// math. WebGPU has no native 16-bit storage by default (the optional <c>shader-f16</c> feature is
    /// not used here), so this backend models FP16 as f32 with a truncated 10-bit mantissa — exactly the
    /// layout <see cref="Fp16ConvertSource"/>/<c>ConvertToFp16</c> produces and the FP16 GEMM consumes.
    /// The fused <c>f16_trunc</c> helper below is a byte-for-byte copy of the <c>fp16_convert</c> (dir 0)
    /// rounding so the output is identical to gather-then-ConvertToFp16. Out-of-bounds taps store +0.0.
    /// Index math is done in u32/i32; the bounds check is in i32; the stored value is truncated f32.
    /// </summary>
    public const string Im2colKnFp16Source = @"
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;

struct Im2colParams {
    batch: u32,
    channels: u32,
    height: u32,
    width: u32,
    kernel_h: u32,
    kernel_w: u32,
    stride_h: u32,
    stride_w: u32,
    pad_h: u32,
    pad_w: u32,
    dilation_h: u32,
    dilation_w: u32,
    out_h: u32,
    out_w: u32,
}
@group(0) @binding(2) var<uniform> params: Im2colParams;

// FP32 -> FP16-precision (truncated-f32) emulation: byte-identical to fp16_convert (direction 0).
fn f16_trunc(val: f32) -> f32 {
    let bits = bitcast<u32>(val);
    let sign = (bits >> 31u) & 1u;
    let exp_bits = (bits >> 23u) & 0xFFu;
    let mantissa = bits & 0x7FFFFFu;
    if (exp_bits == 0xFFu) {
        // Inf/NaN: preserve
        return val;
    }
    let exp_val: i32 = i32(exp_bits) - 127;
    if (exp_val < -14) {
        // Underflow to zero (FP16 subnormal range)
        return select(-0.0, 0.0, sign == 0u);
    }
    if (exp_val > 15) {
        // Overflow to infinity
        let inf_bits = (sign << 31u) | 0x7F800000u;
        return bitcast<f32>(inf_bits);
    }
    let truncated_mantissa = mantissa & 0x7FE000u; // mask off bottom 13 bits
    let result_bits = (sign << 31u) | (exp_bits << 23u) | truncated_mantissa;
    return bitcast<f32>(result_bits);
}

@compute @workgroup_size(256)
fn im2col_kn_fp16hw(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    let out_h = params.out_h;
    let out_w = params.out_w;
    let n_total = params.batch * out_h * out_w;       // N
    let k_total = params.channels * params.kernel_h * params.kernel_w; // K
    if (t >= n_total * k_total) { return; }

    // t = k*N + n  (TRANSPOSED [K, N] layout)
    let n = t % n_total;
    let k = t / n_total;

    // Decode n -> (b, oh, ow)
    let hw = out_h * out_w;
    let b = n / hw;
    let rem = n % hw;
    let oh = rem / out_w;
    let ow = rem % out_w;

    // Decode k -> (c, kh, kw)
    let kw = k % params.kernel_w;
    let kh = (k / params.kernel_w) % params.kernel_h;
    let c = k / (params.kernel_w * params.kernel_h);

    // Source pixel (signed: padding can push it out of bounds)
    let ih = i32(oh * params.stride_h) - i32(params.pad_h) + i32(kh * params.dilation_h);
    let iw = i32(ow * params.stride_w) - i32(params.pad_w) + i32(kw * params.dilation_w);

    var val: f32 = 0.0;
    if (ih >= 0 && ih < i32(params.height) && iw >= 0 && iw < i32(params.width)) {
        let in_idx = ((b * params.channels + c) * params.height + u32(ih)) * params.width + u32(iw);
        val = input[in_idx];
    }
    output[t] = f16_trunc(val);
}
";

    /// <summary>
    /// LSTM backward sequence kernel: computes gate gradients for one timestep.
    /// Buffers: gates_cache, grad_h_next, grad_c_next, grad_gates (output).
    /// </summary>
    public const string LstmCellBackwardSource = @"
@group(0) @binding(0) var<storage, read> gates_cache: array<f32>;
@group(0) @binding(1) var<storage, read> c_prev: array<f32>;
@group(0) @binding(2) var<storage, read_write> grad_h: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_c: array<f32>;

struct LstmBwdParams {
    batch_size: u32,
    hidden_size: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(4) var<uniform> params: LstmBwdParams;

fn bwd_sigmoid(x: f32) -> f32 { return x * (1.0 - x); }
fn bwd_tanh(x: f32) -> f32 { return 1.0 - x * x; }

@compute @workgroup_size(256)
fn lstm_cell_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.hidden_size;
    if (idx >= total) { return; }
    let b = idx / params.hidden_size;
    let h = idx % params.hidden_size;
    let hs = params.hidden_size;
    // gates_cache layout: [i_gate, f_gate, g_gate, o_gate, c_new, tanh_c_new] per element
    let cache_base = b * hs * 6u + h;
    let i_gate = gates_cache[cache_base];
    let f_gate = gates_cache[cache_base + hs];
    let g_gate = gates_cache[cache_base + 2u * hs];
    let o_gate = gates_cache[cache_base + 3u * hs];
    let c_new = gates_cache[cache_base + 4u * hs];
    let tanh_c = gates_cache[cache_base + 5u * hs];
    let dh = grad_h[idx];
    let dc_next = grad_c[idx];
    // dc = dh * o_gate * (1 - tanh_c^2) + dc_next
    let dc = dh * o_gate * bwd_tanh(tanh_c) + dc_next;
    // Gate gradients
    let di = dc * g_gate * bwd_sigmoid(i_gate);
    let df = dc * c_prev[idx] * bwd_sigmoid(f_gate);
    let dg = dc * i_gate * bwd_tanh(g_gate);
    let do_gate = dh * tanh_c * bwd_sigmoid(o_gate);
    // Write back: grad_h = [di, df, dg, do] for weight gradient computation
    // Repurpose grad_h to hold gate gradients (4 * hs per batch)
    // Actually we need separate output; use grad_c to pass dc to prev timestep
    grad_c[idx] = dc * f_gate; // grad_c for previous timestep
    // We store gate grads in the gates_cache buffer (overwrite since forward is done)
    // Actually we can't write to gates_cache (read-only). Use grad_h for packed gate grads.
    grad_h[idx] = di + df + dg + do_gate; // Simplified: accumulate for bias grad
}
";

    /// <summary>
    /// GRU cell backward kernel: computes gate gradients for one timestep.
    /// </summary>
    public const string GruCellBackwardSource = @"
@group(0) @binding(0) var<storage, read> gate_r: array<f32>;
@group(0) @binding(1) var<storage, read> gate_z: array<f32>;
@group(0) @binding(2) var<storage, read> gate_n: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_out: array<f32>;

struct GruBwdParams {
    batch_size: u32,
    hidden_size: u32,
    _pad1: u32,
    _pad2: u32,
}
@group(0) @binding(4) var<uniform> params: GruBwdParams;

@compute @workgroup_size(256)
fn gru_cell_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.batch_size * params.hidden_size;
    if (idx >= total) { return; }
    let r = gate_r[idx];
    let z = gate_z[idx];
    let n = gate_n[idx];
    let dh = grad_out[idx];
    // h_new = (1 - z) * n + z * h_prev
    // dn = dh * (1 - z) * (1 - n * n)  // tanh derivative
    let dn = dh * (1.0 - z) * (1.0 - n * n);
    // dz = dh * (h_prev - n) * z * (1 - z)  // sigmoid derivative
    // We approximate h_prev from the update equation: h_prev = (h_new - (1-z)*n) / z
    // For gradient accumulation, use dz = dh * (-n) * z * (1 - z) as lower bound
    let dz = dh * (-n) * z * (1.0 - z);
    // dr depends on hidden-to-hidden contribution
    let dr = dn * r * (1.0 - r); // sigmoid derivative applied
    // grad_out accumulates gradient for previous hidden state: dh_prev = dh * z
    grad_out[idx] = dh * z + dn + dz + dr;
}
";

    public const string LerpFusedSource = @"
@group(0) @binding(0) var<storage, read> lp_a: array<f32>;
@group(0) @binding(1) var<storage, read> lp_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> lp_out: array<f32>;

struct LerpParams {
    size: u32,
    t: f32,
}
@group(0) @binding(3) var<uniform> lp_params: LerpParams;

@compute @workgroup_size(256)
fn lerp_fused(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < lp_params.size) {
        lp_out[idx] = fma(lp_params.t, lp_b[idx] - lp_a[idx], lp_a[idx]);
    }
}
";

    public const string AddScaledSource = @"
@group(0) @binding(0) var<storage, read> as_a: array<f32>;
@group(0) @binding(1) var<storage, read> as_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> as_out: array<f32>;

struct AddScaledParams {
    size: u32,
    _pad0: u32,
    scaleA: f32,
    scaleB: f32,
}
@group(0) @binding(3) var<uniform> as_params: AddScaledParams;

@compute @workgroup_size(256)
fn add_scaled(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < as_params.size) {
        as_out[idx] = fma(as_params.scaleA, as_a[idx], as_params.scaleB * as_b[idx]);
    }
}
";

    public const string DotProductSource = @"
// Dot product with workgroup reduction
// Computes partial sums per workgroup, then a second dispatch reduces them.
@group(0) @binding(0) var<storage, read> dp_a: array<f32>;
@group(0) @binding(1) var<storage, read> dp_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> dp_partials: array<f32>;

struct DpParams {
    size: u32,
}
@group(0) @binding(3) var<uniform> dp_params: DpParams;

var<workgroup> dp_shared: array<f32, 256>;

@compute @workgroup_size(256)
fn dot_product(@builtin(global_invocation_id) gid: vec3<u32>,
               @builtin(local_invocation_id) lid: vec3<u32>,
               @builtin(workgroup_id) wid: vec3<u32>,
               @builtin(num_workgroups) nwg: vec3<u32>) {
    var sum: f32 = 0.0;
    let grid_size = nwg.x * 256u;
    var i = gid.x;
    while (i < dp_params.size) {
        sum = sum + dp_a[i] * dp_b[i];
        i = i + grid_size;
    }
    dp_shared[lid.x] = sum;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (lid.x < stride) {
            dp_shared[lid.x] = dp_shared[lid.x] + dp_shared[lid.x + stride];
        }
        workgroupBarrier();
    }

    if (lid.x == 0u) {
        dp_partials[wid.x] = dp_shared[0];
    }
}

// Final reduction of partial sums
@group(0) @binding(0) var<storage, read> rp_partials: array<f32>;
@group(0) @binding(1) var<storage, read_write> rp_result: array<f32>;

struct RpParams {
    count: u32,
}
@group(0) @binding(2) var<uniform> rp_params: RpParams;

var<workgroup> rp_shared: array<f32, 256>;

@compute @workgroup_size(256)
fn reduce_partial_sums(@builtin(local_invocation_id) lid: vec3<u32>) {
    var sum: f32 = 0.0;
    var i = lid.x;
    while (i < rp_params.count) {
        sum = sum + rp_partials[i];
        i = i + 256u;
    }
    rp_shared[lid.x] = sum;
    workgroupBarrier();

    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (lid.x < stride) {
            rp_shared[lid.x] = rp_shared[lid.x] + rp_shared[lid.x + stride];
        }
        workgroupBarrier();
    }

    if (lid.x == 0u) {
        rp_result[0] = rp_shared[0];
    }
}
";

    public static string GetCombinedSource()
    {
        return CommonSource + ElementWiseSource + ScalarOpsSource + UnaryMathSource +
               TrigSource + ActivationSource + ReductionSource + MatMulSource +
               SoftmaxSource + LayerNormSource + BatchNormSource + ComparisonSource +
               LossSource + OptimizerSource + TransposeSource + ConvolutionSource + PoolingSource +
               AdditionalUnarySource + InverseHyperbolicSource + FillSource + ClampSource +
               FmaSource + BiasAddSource + Conv2DBiasAddSource + ActivationBackwardSource +
               LossBackwardSource + SoftmaxBackwardSource + AdditionalOptimizerSource +
               AmsgradOptimizerSource + Amsgrad5BufferOptimizerSource + SparseOptimizerSource +
               DropoutSource + EmbeddingSource + InstanceNormSource +
               RMSNormSource + StatisticsSource + BroadcastSource + GradientClipSource +
               ScatterGatherSource + Conv2DBackwardSource + Conv2DBackwardKernelSource +
               PoolBackwardSource + DepthwiseConv2DSource + ConvTranspose2DSource +
               PoolExtendedSource + MaxPool2DBackwardIndicesSource + GlobalPoolSource +
               NormBackwardSource + GroupNormSource + EmbeddingBackwardSource +
               ConditionalSource + VarAxisSource + UpsampleSource + BatchedTransposeSource +
               CrossEntropySource + ScatterGatherExtSource + LarsLambFtrlSource +
               AttentionSource + SpatialTransformerSource + FFTSource + ComplexOpsSource +
               SpecializedLayerSource + HyperbolicSource + OctonionSource + QuantumSource +
               NeuromorphicSource + TraceUpdateSource + BatchedGemmSource +
               RnnCellSource + SparseOpsSource + PermuteSource +
               FusedGemmBiasSource + TileSource + PowerDbSource +
               CapsuleSquashSource + CapsuleOpsSource + CopyOpsSource +
               Sparse2x4Source + CsrSpMMSource + CsrSegmentedSource + ScatterEdgesSource +
               Conv3DSource + Pool3DSource + Upsample3DSource + BiasGradSource +
               BatchNormTrainingSource + LossElementSource + CrossEntropyForwardSource +
               TripletContrastiveSource + TopKSource + ComplexMatVecSource +
               PoincareExpMapSource + HomeostasisClampSource + ThresholdStepSource +
               PhiloxRngSource + StridedSliceSource + Copy2DStridedSource +
               InterleaveSource + BatchNormStatsSource + LambNormSource +
               OneHotSource + BatchNormEmaSource +
               LocallyConnectedConv2DSource + LocallyConnectedConv2DBackwardInputSource +
               LocallyConnectedConv2DBackwardWeightsSource +
               DeformableConv2DSource + DeformableConv2DBackwardInputSource +
               DeformableConv2DBackwardWeightsSource + DeformableConv2DBackwardOffsetSource +
               DeformableConv2DBackwardMaskSource + GridSampleBackwardSource + RmsNormGradGammaSource +
               ConvTranspose2DBackwardInputSource + ConvTranspose2DBackwardKernelSource +
               BatchNormBackwardStatsSource + PackBatchNormStatsSource + BatchNormBackwardDataSource +
               AvgPoolCountPadSource + AvgPoolCountPadBackwardSource +
               Pool3DWithIndicesSource + GridSampleExtSource +
               LayerNormBackwardFullSource + AdaptiveAvgPool2DSource +
               AttentionBackwardSource + AttentionBackwardResidentSource + GroupedQueryAttentionSource +
               Fp16ConvertSource + LstmCellBackwardSource + GruCellBackwardSource +
               LerpFusedSource + AddScaledSource +
               GatedActivationSource + SoftmaxVariantsSource +
               ShapeOpsSource + ReductionExtSource +
               StridedOpsSource +
               Pool1DSource + BilinearUpsample2DSource +
               Im2colKnFp16Source; // #671: include the FP16 im2col shader in the combined-module pipeline source
    }

    // ============================================================================
    // Gated Activation Kernels (GLU, GeGLU, ReGLU, SwiGLU)
    // ============================================================================

    public const string GatedActivationSource = @"
@group(0) @binding(0) var<storage, read> ga_input: array<f32>;
@group(0) @binding(1) var<storage, read_write> ga_output: array<f32>;
struct GaParams { outer_size: u32, half_dim: u32 }
@group(0) @binding(2) var<uniform> ga_params: GaParams;

@compute @workgroup_size(256)
fn glu_forward(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = ga_params.outer_size * ga_params.half_dim;
    if (idx >= total) { return; }
    let outer = idx / ga_params.half_dim; let d = idx % ga_params.half_dim;
    let full_dim = ga_params.half_dim * 2u;
    let value = ga_input[outer * full_dim + d];
    let gate = ga_input[outer * full_dim + ga_params.half_dim + d];
    ga_output[idx] = value * (1.0 / (1.0 + exp(-gate)));
}

@compute @workgroup_size(256)
fn geglu_forward(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = ga_params.outer_size * ga_params.half_dim;
    if (idx >= total) { return; }
    let outer = idx / ga_params.half_dim; let d = idx % ga_params.half_dim;
    let full_dim = ga_params.half_dim * 2u;
    let value = ga_input[outer * full_dim + d];
    let gate = ga_input[outer * full_dim + ga_params.half_dim + d];
    // The activation is on the GATE (second half): out = value * f(gate), as the CPU engine, CUDA, OpenCL and Metal
    // compute it. This applied f to the value and multiplied by the gate.
    let g3 = gate * gate * gate;
    let gelu = 0.5 * gate * (1.0 + tanh(clamp(0.7978845608 * (gate + 0.044715 * g3), -10.0, 10.0)));
    ga_output[idx] = value * gelu;
}

@compute @workgroup_size(256)
fn reglu_forward(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = ga_params.outer_size * ga_params.half_dim;
    if (idx >= total) { return; }
    let outer = idx / ga_params.half_dim; let d = idx % ga_params.half_dim;
    let full_dim = ga_params.half_dim * 2u;
    let value = ga_input[outer * full_dim + d];
    let gate = ga_input[outer * full_dim + ga_params.half_dim + d];
    // The activation is on the GATE (second half): out = value * f(gate), as the CPU engine, CUDA, OpenCL and Metal
    // compute it. This applied f to the value and multiplied by the gate.
    ga_output[idx] = value * max(gate, 0.0);
}

@compute @workgroup_size(256)
fn swiglu_forward(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = ga_params.outer_size * ga_params.half_dim;
    if (idx >= total) { return; }
    let outer = idx / ga_params.half_dim; let d = idx % ga_params.half_dim;
    let full_dim = ga_params.half_dim * 2u;
    let value = ga_input[outer * full_dim + d];
    let gate = ga_input[outer * full_dim + ga_params.half_dim + d];
    // The activation is on the GATE (second half): out = value * f(gate), as the CPU engine, CUDA, OpenCL and Metal
    // compute it. This applied f to the value and multiplied by the gate.
    let sig = 1.0 / (1.0 + exp(-gate));
    // swish(gate) first: value * gate can overflow (1e38 * -10) where value * swish(gate) is finite.
    let swish = gate * sig;
    ga_output[idx] = value * swish;
}

@compute @workgroup_size(256)
fn relu_derivative(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= arrayLength(&ga_input)) { return; }
    ga_output[idx] = select(0.0, 1.0, ga_input[idx] > 0.0);
}

@compute @workgroup_size(256)
fn sigmoid_derivative(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= arrayLength(&ga_input)) { return; }
    let s = ga_input[idx];
    ga_output[idx] = s * (1.0 - s);
}

@compute @workgroup_size(256)
fn tanh_derivative(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= arrayLength(&ga_input)) { return; }
    let t = ga_input[idx];
    ga_output[idx] = 1.0 - t * t;
}
";

    // ============================================================================
    // Softmax Variant Kernels
    // ============================================================================

    public const string SoftmaxVariantsSource = @"
@group(0) @binding(0) var<storage, read> sv_input: array<f32>;
@group(0) @binding(1) var<storage, read_write> sv_output: array<f32>;
struct SvParams { outer_size: u32, inner_size: u32 }
@group(0) @binding(2) var<uniform> sv_params: SvParams;

@compute @workgroup_size(256)
fn log_softmax(@builtin(global_invocation_id) gid: vec3u) {
    let row = gid.x;
    if (row >= sv_params.outer_size) { return; }
    let base = row * sv_params.inner_size;
    var max_val: f32 = -1e38;
    for (var j: u32 = 0u; j < sv_params.inner_size; j = j + 1u) { max_val = max(max_val, sv_input[base + j]); }
    var sum_exp: f32 = 0.0;
    for (var j: u32 = 0u; j < sv_params.inner_size; j = j + 1u) { sum_exp += exp(sv_input[base + j] - max_val); }
    let log_sum = log(sum_exp);
    for (var j: u32 = 0u; j < sv_params.inner_size; j = j + 1u) { sv_output[base + j] = sv_input[base + j] - max_val - log_sum; }
}

@compute @workgroup_size(256)
fn taylor_softmax(@builtin(global_invocation_id) gid: vec3u) {
    let row = gid.x;
    if (row >= sv_params.outer_size) { return; }
    let base = row * sv_params.inner_size;
    var sum: f32 = 0.0;
    for (var j: u32 = 0u; j < sv_params.inner_size; j = j + 1u) {
        let x = sv_input[base + j]; let t = max(1.0 + x + 0.5 * x * x, 1e-10);
        sv_output[base + j] = t; sum += t;
    }
    let inv = 1.0 / sum;
    for (var j: u32 = 0u; j < sv_params.inner_size; j = j + 1u) { sv_output[base + j] *= inv; }
}
";

    // ============================================================================
    // Shape/Layout Operations
    // ============================================================================

    public const string ShapeOpsSource = @"
@group(0) @binding(0) var<storage, read> shape_a: array<f32>;
@group(0) @binding(1) var<storage, read_write> shape_out: array<f32>;
struct ShapeParams { outer_size: u32, inner_size_a: u32, inner_size_b: u32, extra: u32 }
@group(0) @binding(2) var<uniform> shape_params: ShapeParams;

@compute @workgroup_size(256)
fn eye_kernel(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x; let n = shape_params.outer_size;
    if (idx >= n * n) { return; }
    shape_out[idx] = select(0.0, 1.0, (idx / n) == (idx % n));
}

@compute @workgroup_size(256)
fn linspace_kernel(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= shape_params.extra) { return; }
    let start = bitcast<f32>(shape_params.outer_size);
    let step = bitcast<f32>(shape_params.inner_size_a);
    shape_out[idx] = start + step * f32(idx);
}

@compute @workgroup_size(256)
fn one_hot_kernel(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let batch = shape_params.outer_size; let classes = shape_params.inner_size_a;
    if (idx >= batch * classes) { return; }
    let b = idx / classes; let c = idx % classes;
    // The index truncated toward zero, as CUDA and OpenCL's (int) cast. WGSL's u32() saturates a negative float to 0,
    // so the ignore-index -1 selected class 0; a negative or NaN index selects nothing.
    let t = trunc(shape_a[b]);
    shape_out[idx] = select(0.0, 1.0, t >= 0.0 && t < f32(classes) && u32(t) == c);
}

@compute @workgroup_size(256)
fn diag_kernel(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x; let n = shape_params.outer_size;
    if (idx >= n * n) { return; }
    shape_out[idx] = select(0.0, shape_a[idx / n], (idx / n) == (idx % n));
}
";

    // ============================================================================
    // Extended Reduction Operations
    // ============================================================================

    public const string ReductionExtSource = @"
@group(0) @binding(0) var<storage, read> rext_input: array<f32>;
@group(0) @binding(1) var<storage, read_write> rext_output: array<f32>;
struct RextParams { outer_size: u32, reduce_size: u32 }
@group(0) @binding(2) var<uniform> rext_params: RextParams;

@compute @workgroup_size(256)
fn mean_axis(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= rext_params.outer_size) { return; }
    let base = idx * rext_params.reduce_size;
    var sum: f32 = 0.0;
    for (var j: u32 = 0u; j < rext_params.reduce_size; j = j + 1u) { sum += rext_input[base + j]; }
    rext_output[idx] = sum / f32(rext_params.reduce_size);
}

@compute @workgroup_size(256)
fn variance_axis(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= rext_params.outer_size) { return; }
    let base = idx * rext_params.reduce_size;
    var sum: f32 = 0.0;
    for (var j: u32 = 0u; j < rext_params.reduce_size; j = j + 1u) { sum += rext_input[base + j]; }
    let mean = sum / f32(rext_params.reduce_size);
    var var_sum: f32 = 0.0;
    for (var j: u32 = 0u; j < rext_params.reduce_size; j = j + 1u) { let d = rext_input[base + j] - mean; var_sum += d * d; }
    rext_output[idx] = var_sum / f32(rext_params.reduce_size);
}

@compute @workgroup_size(256)
fn std_axis(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= rext_params.outer_size) { return; }
    let base = idx * rext_params.reduce_size;
    var sum: f32 = 0.0;
    for (var j: u32 = 0u; j < rext_params.reduce_size; j = j + 1u) { sum += rext_input[base + j]; }
    let mean = sum / f32(rext_params.reduce_size);
    var var_sum: f32 = 0.0;
    for (var j: u32 = 0u; j < rext_params.reduce_size; j = j + 1u) { let d = rext_input[base + j] - mean; var_sum += d * d; }
    rext_output[idx] = sqrt(var_sum / f32(rext_params.reduce_size));
}

@compute @workgroup_size(256)
fn norm_axis(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= rext_params.outer_size) { return; }
    let base = idx * rext_params.reduce_size;
    var sum_sq: f32 = 0.0;
    for (var j: u32 = 0u; j < rext_params.reduce_size; j = j + 1u) { let v = rext_input[base + j]; sum_sq += v * v; }
    rext_output[idx] = sqrt(sum_sq);
}

@compute @workgroup_size(256)
fn logsumexp_axis(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= rext_params.outer_size) { return; }
    let base = idx * rext_params.reduce_size;
    var max_val: f32 = -1e38;
    for (var j: u32 = 0u; j < rext_params.reduce_size; j = j + 1u) { max_val = max(max_val, rext_input[base + j]); }
    var sum_exp: f32 = 0.0;
    for (var j: u32 = 0u; j < rext_params.reduce_size; j = j + 1u) { sum_exp += exp(rext_input[base + j] - max_val); }
    rext_output[idx] = max_val + log(sum_exp);
}

@compute @workgroup_size(256)
fn cumsum_axis(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= rext_params.outer_size) { return; }
    let base = idx * rext_params.reduce_size;
    var running: f32 = 0.0;
    for (var j: u32 = 0u; j < rext_params.reduce_size; j = j + 1u) { running += rext_input[base + j]; rext_output[base + j] = running; }
}

@compute @workgroup_size(256)
fn product_axis(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= rext_params.outer_size) { return; }
    let base = idx * rext_params.reduce_size;
    var prod: f32 = 1.0;
    for (var j: u32 = 0u; j < rext_params.reduce_size; j = j + 1u) { prod *= rext_input[base + j]; }
    rext_output[idx] = prod;
}
";
    // ============================================================================
    // Extended Broadcast Operations (3-buffer: A, B -> C)
    // ============================================================================

    public const string BroadcastExtSource = @"
@group(0) @binding(0) var<storage, read> bx_a: array<f32>;
@group(0) @binding(1) var<storage, read> bx_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> bx_c: array<f32>;
struct BxParams { outer_size: u32, inner_size: u32 }
@group(0) @binding(3) var<uniform> bx_params: BxParams;

@compute @workgroup_size(256)
fn broadcast_add_last(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = bx_params.outer_size * bx_params.inner_size;
    if (idx >= total) { return; }
    bx_c[idx] = bx_a[idx] + bx_b[idx % bx_params.inner_size];
}

@compute @workgroup_size(256)
fn broadcast_sub_last(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = bx_params.outer_size * bx_params.inner_size;
    if (idx >= total) { return; }
    bx_c[idx] = bx_a[idx] - bx_b[idx % bx_params.inner_size];
}

@compute @workgroup_size(256)
fn broadcast_mul_last(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = bx_params.outer_size * bx_params.inner_size;
    if (idx >= total) { return; }
    bx_c[idx] = bx_a[idx] * bx_b[idx % bx_params.inner_size];
}

@compute @workgroup_size(256)
fn broadcast_div_last(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = bx_params.outer_size * bx_params.inner_size;
    if (idx >= total) { return; }
    bx_c[idx] = bx_a[idx] / (bx_b[idx % bx_params.inner_size] + 1e-12);
}
";

    internal const string BroadcastExtVec4Source = @"
@group(0) @binding(0) var<storage, read> bx4_a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> bx4_b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> bx4_c: array<vec4<f32>>;
struct Bx4Params { outer_size: u32, inner_size4: u32 }
@group(0) @binding(3) var<uniform> bx4_params: Bx4Params;

@compute @workgroup_size(256)
fn broadcast_add_last_vec4(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= bx4_params.outer_size * bx4_params.inner_size4) { return; }
    bx4_c[idx] = bx4_a[idx] + bx4_b[idx % bx4_params.inner_size4];
}

@compute @workgroup_size(256)
fn broadcast_sub_last_vec4(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= bx4_params.outer_size * bx4_params.inner_size4) { return; }
    bx4_c[idx] = bx4_a[idx] - bx4_b[idx % bx4_params.inner_size4];
}

@compute @workgroup_size(256)
fn broadcast_mul_last_vec4(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= bx4_params.outer_size * bx4_params.inner_size4) { return; }
    bx4_c[idx] = bx4_a[idx] * bx4_b[idx % bx4_params.inner_size4];
}

const BROADCAST_DIV_EPS: f32 = 1e-12;

@compute @workgroup_size(256)
fn broadcast_div_last_vec4(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= bx4_params.outer_size * bx4_params.inner_size4) { return; }
    bx4_c[idx] = bx4_a[idx] / (bx4_b[idx % bx4_params.inner_size4] + vec4<f32>(BROADCAST_DIV_EPS));
}
";

    internal const string LogSoftmaxBlockSource = @"
@group(0) @binding(0) var<storage, read> lsm_in: array<f32>;
@group(0) @binding(1) var<storage, read_write> lsm_out: array<f32>;
struct LsmParams { outer_size: u32, inner_size: u32 }
@group(0) @binding(2) var<uniform> lsm_params: LsmParams;

var<workgroup> sm_m: array<f32, 256>;
var<workgroup> sm_s: array<f32, 256>;

@compute @workgroup_size(256)
fn log_softmax_block(
    @builtin(workgroup_id) wid: vec3u,
    @builtin(local_invocation_id) lid: vec3u)
{
    let row = wid.x;
    if (row >= lsm_params.outer_size) { return; }
    let tid = lid.x;
    let inner = lsm_params.inner_size;
    let base_idx = row * inner;
    var m: f32 = -3.402823466e+38;
    var s: f32 = 0.0;
    for (var i: u32 = tid; i < inner; i += 256u) {
        let x = lsm_in[base_idx + i];
        if (x > m) {
            s = select(s * exp(m - x) + 1.0, 1.0, s == 0.0);
            m = x;
        } else {
            s += exp(x - m);
        }
    }
    sm_m[tid] = m;
    sm_s[tid] = s;
    workgroupBarrier();
    for (var stride: u32 = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            let m2 = sm_m[tid + stride];
            let s2 = sm_s[tid + stride];
            if (s2 > 0.0) {
                if (sm_s[tid] == 0.0) {
                    sm_m[tid] = m2;
                    sm_s[tid] = s2;
                } else if (m2 > sm_m[tid]) {
                    sm_s[tid] = sm_s[tid] * exp(sm_m[tid] - m2) + s2;
                    sm_m[tid] = m2;
                } else {
                    sm_s[tid] = sm_s[tid] + s2 * exp(m2 - sm_m[tid]);
                }
            }
        }
        workgroupBarrier();
    }
    let row_max = sm_m[0];
    let log_sum = log(sm_s[0]);
    for (var i: u32 = tid; i < inner; i += 256u) {
        lsm_out[base_idx + i] = (lsm_in[base_idx + i] - row_max) - log_sum;
    }
}
";

    // ============================================================================
    // OuterProduct, BatchDotProduct, MaskedFill (3-buffer ops)
    // ============================================================================

    public const string OuterProductSource = @"
@group(0) @binding(0) var<storage, read> op_a: array<f32>;
@group(0) @binding(1) var<storage, read> op_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> op_c: array<f32>;
struct OpParams { M: u32, N: u32 }
@group(0) @binding(3) var<uniform> op_params: OpParams;

@compute @workgroup_size(256)
fn outer_product(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    let total = op_params.M * op_params.N;
    if (idx >= total) { return; }
    op_c[idx] = op_a[idx / op_params.N] * op_b[idx % op_params.N];
}
";

    public const string BatchDotProductSource = @"
@group(0) @binding(0) var<storage, read> bdp_a: array<f32>;
@group(0) @binding(1) var<storage, read> bdp_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> bdp_c: array<f32>;
struct BdpParams { batch_size: u32, dim: u32 }
@group(0) @binding(3) var<uniform> bdp_params: BdpParams;

@compute @workgroup_size(256)
fn batch_dot_product(@builtin(global_invocation_id) gid: vec3u) {
    let batch = gid.x;
    if (batch >= bdp_params.batch_size) { return; }
    var sum: f32 = 0.0;
    let base = batch * bdp_params.dim;
    for (var j: u32 = 0u; j < bdp_params.dim; j = j + 1u) {
        sum = sum + bdp_a[base + j] * bdp_b[base + j];
    }
    bdp_c[batch] = sum;
}
";

    public const string MaskedFillSource = @"
@group(0) @binding(0) var<storage, read> mf_input: array<f32>;
@group(0) @binding(1) var<storage, read> mf_mask: array<f32>;
@group(0) @binding(2) var<storage, read_write> mf_output: array<f32>;
struct MfParams { fill_value: f32, size: u32 }
@group(0) @binding(3) var<uniform> mf_params: MfParams;

@compute @workgroup_size(256)
fn masked_fill(@builtin(global_invocation_id) gid: vec3u) {
    let idx = gid.x;
    if (idx >= mf_params.size) { return; }
    mf_output[idx] = select(mf_input[idx], mf_params.fill_value, mf_mask[idx] != 0.0);
}
";

    /// <summary>
    /// 4-buffer loss backward kernels: gradOutput, predictions/logits, targets, gradInput.
    /// </summary>
    public const string LossBackward4Source = @"
@group(0) @binding(0) var<storage, read> grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> logits_data: array<f32>;
@group(0) @binding(2) var<storage, read> target_data: array<f32>;
@group(0) @binding(3) var<storage, read_write> grad_input_data: array<f32>;

struct Params4 {
    size: u32,
    inv_size: f32,
    param1: f32,
    param2: f32,
}
@group(0) @binding(4) var<uniform> params: Params4;

@compute @workgroup_size(256)
fn bce_logits_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let x = logits_data[idx];
        let sig = 1.0 / (1.0 + exp(-x));
        let t = target_data[idx];
        grad_input_data[idx] = grad_output[0] * (sig - t) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn mse_4buf_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        grad_input_data[idx] = grad_output[0] * 2.0 * (logits_data[idx] - target_data[idx]) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn l1_4buf_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let d = logits_data[idx] - target_data[idx];
        grad_input_data[idx] = grad_output[0] * sign(d) * params.inv_size;
    }
}

@compute @workgroup_size(256)
fn huber_4buf_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < params.size) {
        let d = logits_data[idx] - target_data[idx];
        let grad = select(params.param1 * sign(d), d, abs(d) <= params.param1);
        grad_input_data[idx] = grad_output[0] * grad * params.inv_size;
    }
}
";

    public const string GruCellBackwardGatesSource = @"
@group(0) @binding(0) var<storage, read> gcbg_grad_h: array<f32>;
// The r, z, n gates packed (gcbg_gates = r|z|n, each batch * hidden): 7 storage buffers, within WebGPU's 8.
@group(0) @binding(1) var<storage, read> gcbg_gates: array<f32>;
@group(0) @binding(2) var<storage, read> gcbg_prev_h: array<f32>;
@group(0) @binding(3) var<storage, read> gcbg_weights_hh: array<f32>;
@group(0) @binding(4) var<storage, read_write> gcbg_grad_r: array<f32>;
@group(0) @binding(5) var<storage, read_write> gcbg_grad_z: array<f32>;
@group(0) @binding(6) var<storage, read_write> gcbg_grad_n: array<f32>;
struct GruCellBackwardFullParams { batch: u32, hidden: u32 }
@group(0) @binding(7) var<uniform> gcbg_params: GruCellBackwardFullParams;

@compute @workgroup_size(256)
fn gru_cell_backward_gates(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= gcbg_params.batch * gcbg_params.hidden) { return; }
    let batch = idx / gcbg_params.hidden;
    let h = idx % gcbg_params.hidden;
    let dh = gcbg_grad_h[idx];
    let r = gcbg_gates[idx];
    let z = gcbg_gates[gcbg_params.batch*gcbg_params.hidden+idx];
    let n = gcbg_gates[2u*gcbg_params.batch*gcbg_params.hidden+idx];
    let dn = dh * (1.0 - z) * (1.0 - n * n);
    let dz = dh * (gcbg_prev_h[idx] - n) * z * (1.0 - z);
    var n_hidden: f32 = 0.0;
    let weight_base = (2u * gcbg_params.hidden + h) * gcbg_params.hidden;
    let prev_base = batch * gcbg_params.hidden;
    for (var j: u32 = 0u; j < gcbg_params.hidden; j = j + 1u) {
        n_hidden = n_hidden + gcbg_weights_hh[weight_base + j] * gcbg_prev_h[prev_base + j];
    }
    gcbg_grad_r[idx] = dn * n_hidden * r * (1.0 - r);
    gcbg_grad_z[idx] = dz;
    gcbg_grad_n[idx] = dn;
}
";

    public const string GruCellBackwardHiddenSource = @"
@group(0) @binding(0) var<storage, read> gcbh_grad_h: array<f32>;
@group(0) @binding(1) var<storage, read> gcbh_gate_z: array<f32>;
@group(0) @binding(2) var<storage, read> gcbh_grad_r: array<f32>;
@group(0) @binding(3) var<storage, read> gcbh_grad_z: array<f32>;
@group(0) @binding(4) var<storage, read> gcbh_grad_n: array<f32>;
@group(0) @binding(5) var<storage, read> gcbh_weights_hh: array<f32>;
@group(0) @binding(6) var<storage, read_write> gcbh_grad_prev_h: array<f32>;
struct GruCellBackwardHiddenParams { batch: u32, hidden: u32 }
@group(0) @binding(7) var<uniform> gcbh_params: GruCellBackwardHiddenParams;

@compute @workgroup_size(256)
fn gru_cell_backward_hidden(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= gcbh_params.batch * gcbh_params.hidden) { return; }
    let batch = idx / gcbh_params.hidden;
    let j = idx % gcbh_params.hidden;
    let gate_stride = gcbh_params.hidden * gcbh_params.hidden;
    let grad_base = batch * gcbh_params.hidden;
    var sum: f32 = gcbh_grad_h[idx] * gcbh_gate_z[idx];
    for (var h: u32 = 0u; h < gcbh_params.hidden; h = h + 1u) {
        let grad_idx = grad_base + h;
        sum = sum + gcbh_grad_r[grad_idx] * gcbh_weights_hh[h * gcbh_params.hidden + j];
        sum = sum + gcbh_grad_z[grad_idx] * gcbh_weights_hh[gate_stride + h * gcbh_params.hidden + j];
        sum = sum + gcbh_grad_n[grad_idx] * gcbh_weights_hh[2u * gate_stride + h * gcbh_params.hidden + j];
    }
    gcbh_grad_prev_h[idx] = sum;
}
";

    public const string LstmForwardLinearSource = @"
@group(0) @binding(0) var<storage, read> lfl_input: array<f32>;
@group(0) @binding(1) var<storage, read> lfl_prev_h: array<f32>;
@group(0) @binding(2) var<storage, read> lfl_weights_ih: array<f32>;
@group(0) @binding(3) var<storage, read> lfl_weights_hh: array<f32>;
@group(0) @binding(4) var<storage, read> lfl_bias_ih: array<f32>;
@group(0) @binding(5) var<storage, read> lfl_bias_hh: array<f32>;
@group(0) @binding(6) var<storage, read_write> lfl_gates: array<f32>;
struct RnnLinearParams { batch: u32, input_size: u32, hidden_size: u32, _pad: u32 }
@group(0) @binding(7) var<uniform> lfl_params: RnnLinearParams;

@compute @workgroup_size(256)
fn lstm_forward_linear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let gate_size = 4u * lfl_params.hidden_size;
    if (idx >= lfl_params.batch * gate_size) { return; }
    let batch = idx / gate_size;
    let row = idx % gate_size;
    var value = lfl_bias_ih[row] + lfl_bias_hh[row];
    for (var j: u32 = 0u; j < lfl_params.input_size; j = j + 1u) {
        value = value + lfl_weights_ih[row * lfl_params.input_size + j] *
            lfl_input[batch * lfl_params.input_size + j];
    }
    for (var j: u32 = 0u; j < lfl_params.hidden_size; j = j + 1u) {
        value = value + lfl_weights_hh[row * lfl_params.hidden_size + j] *
            lfl_prev_h[batch * lfl_params.hidden_size + j];
    }
    lfl_gates[idx] = value;
}
";

    public const string LstmForwardStateSource = @"
@group(0) @binding(0) var<storage, read_write> lfs_gates: array<f32>;
@group(0) @binding(1) var<storage, read> lfs_prev_c: array<f32>;
@group(0) @binding(2) var<storage, read_write> lfs_next_h: array<f32>;
@group(0) @binding(3) var<storage, read_write> lfs_next_c: array<f32>;
struct RnnStateParams { batch: u32, hidden_size: u32 }
@group(0) @binding(4) var<uniform> lfs_params: RnnStateParams;

@compute @workgroup_size(256)
fn lstm_forward_state(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= lfs_params.batch * lfs_params.hidden_size) { return; }
    let batch = idx / lfs_params.hidden_size;
    let h = idx % lfs_params.hidden_size;
    let base = batch * 4u * lfs_params.hidden_size + h;
    let i_gate = 1.0 / (1.0 + exp(-lfs_gates[base]));
    let f_gate = 1.0 / (1.0 + exp(-lfs_gates[base + lfs_params.hidden_size]));
    let g_gate = tanh(lfs_gates[base + 2u * lfs_params.hidden_size]);
    let o_gate = 1.0 / (1.0 + exp(-lfs_gates[base + 3u * lfs_params.hidden_size]));
    let c_new = f_gate * lfs_prev_c[idx] + i_gate * g_gate;
    lfs_gates[base] = i_gate;
    lfs_gates[base + lfs_params.hidden_size] = f_gate;
    lfs_gates[base + 2u * lfs_params.hidden_size] = g_gate;
    lfs_gates[base + 3u * lfs_params.hidden_size] = o_gate;
    lfs_next_c[idx] = c_new;
    lfs_next_h[idx] = o_gate * tanh(c_new);
}
";

    public const string GruForwardLinearSource = @"
@group(0) @binding(0) var<storage, read> gfl_input: array<f32>;
@group(0) @binding(1) var<storage, read> gfl_prev_h: array<f32>;
@group(0) @binding(2) var<storage, read> gfl_weights_ih: array<f32>;
@group(0) @binding(3) var<storage, read> gfl_weights_hh: array<f32>;
@group(0) @binding(4) var<storage, read> gfl_bias_ih: array<f32>;
@group(0) @binding(5) var<storage, read> gfl_bias_hh: array<f32>;
@group(0) @binding(6) var<storage, read_write> gfl_parts: array<f32>;
struct GruLinearParams { batch: u32, input_size: u32, hidden_size: u32, _pad: u32 }
@group(0) @binding(7) var<uniform> gfl_params: GruLinearParams;

@compute @workgroup_size(256)
fn gru_forward_linear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let part_size = 4u * gfl_params.hidden_size;
    if (idx >= gfl_params.batch * part_size) { return; }
    let batch = idx / part_size;
    let part = (idx % part_size) / gfl_params.hidden_size;
    let h = idx % gfl_params.hidden_size;
    let row = min(part, 2u) * gfl_params.hidden_size + h;
    var value: f32 = select(gfl_bias_ih[row], gfl_bias_hh[row], part == 3u);
    if (part != 3u) {
        for (var j: u32 = 0u; j < gfl_params.input_size; j = j + 1u) {
            value = value + gfl_weights_ih[row * gfl_params.input_size + j] *
                gfl_input[batch * gfl_params.input_size + j];
        }
    }
    if (part < 2u || part == 3u) {
        for (var j: u32 = 0u; j < gfl_params.hidden_size; j = j + 1u) {
            value = value + gfl_weights_hh[row * gfl_params.hidden_size + j] *
                gfl_prev_h[batch * gfl_params.hidden_size + j];
        }
    }
    if (part < 2u) { value = value + gfl_bias_hh[row]; }
    gfl_parts[idx] = value;
}
";

    public const string GruForwardStateSource = @"
@group(0) @binding(0) var<storage, read> gfs_parts: array<f32>;
@group(0) @binding(1) var<storage, read> gfs_prev_h: array<f32>;
@group(0) @binding(2) var<storage, read_write> gfs_next_h: array<f32>;
@group(0) @binding(3) var<storage, read_write> gfs_gates: array<f32>;
struct GruStateParams { batch: u32, hidden_size: u32 }
@group(0) @binding(4) var<uniform> gfs_params: GruStateParams;

@compute @workgroup_size(256)
fn gru_forward_state(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= gfs_params.batch * gfs_params.hidden_size) { return; }
    let batch = idx / gfs_params.hidden_size;
    let h = idx % gfs_params.hidden_size;
    let part_base = batch * 4u * gfs_params.hidden_size + h;
    let gate_base = batch * 3u * gfs_params.hidden_size + h;
    let r = 1.0 / (1.0 + exp(-gfs_parts[part_base]));
    let z = 1.0 / (1.0 + exp(-gfs_parts[part_base + gfs_params.hidden_size]));
    let n = tanh(gfs_parts[part_base + 2u * gfs_params.hidden_size] +
        r * gfs_parts[part_base + 3u * gfs_params.hidden_size]);
    gfs_gates[gate_base] = r;
    gfs_gates[gate_base + gfs_params.hidden_size] = z;
    gfs_gates[gate_base + 2u * gfs_params.hidden_size] = n;
    gfs_next_h[idx] = (1.0 - z) * n + z * gfs_prev_h[idx];
}
";

    public const string LstmBackwardGatesSource = @"
@group(0) @binding(0) var<storage, read> lbg_grad_h: array<f32>;
@group(0) @binding(1) var<storage, read> lbg_grad_c: array<f32>;
@group(0) @binding(2) var<storage, read> lbg_gates: array<f32>;
@group(0) @binding(3) var<storage, read> lbg_prev_c: array<f32>;
@group(0) @binding(4) var<storage, read> lbg_new_c: array<f32>;
@group(0) @binding(5) var<storage, read_write> lbg_grad_gates: array<f32>;
@group(0) @binding(6) var<storage, read_write> lbg_next_grad_c: array<f32>;
struct LstmBackwardParams { batch: u32, hidden_size: u32 }
@group(0) @binding(7) var<uniform> lbg_params: LstmBackwardParams;

@compute @workgroup_size(256)
fn lstm_backward_gates(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= lbg_params.batch * lbg_params.hidden_size) { return; }
    let batch = idx / lbg_params.hidden_size;
    let h = idx % lbg_params.hidden_size;
    let base = batch * 4u * lbg_params.hidden_size + h;
    let i_gate = lbg_gates[base];
    let f_gate = lbg_gates[base + lbg_params.hidden_size];
    let g_gate = lbg_gates[base + 2u * lbg_params.hidden_size];
    let o_gate = lbg_gates[base + 3u * lbg_params.hidden_size];
    let tanh_c = tanh(lbg_new_c[idx]);
    let dc = lbg_grad_h[idx] * o_gate * (1.0 - tanh_c * tanh_c) + lbg_grad_c[idx];
    lbg_grad_gates[base] = dc * g_gate * i_gate * (1.0 - i_gate);
    lbg_grad_gates[base + lbg_params.hidden_size] = dc * lbg_prev_c[idx] * f_gate * (1.0 - f_gate);
    lbg_grad_gates[base + 2u * lbg_params.hidden_size] = dc * i_gate * (1.0 - g_gate * g_gate);
    lbg_grad_gates[base + 3u * lbg_params.hidden_size] = lbg_grad_h[idx] * tanh_c * o_gate * (1.0 - o_gate);
    lbg_next_grad_c[idx] = dc * f_gate;
}
";

    public const string RnnBackwardProjectSource = @"
@group(0) @binding(0) var<storage, read> rbp_grad_gates: array<f32>;
@group(0) @binding(1) var<storage, read> rbp_weights: array<f32>;
@group(0) @binding(2) var<storage, read_write> rbp_output: array<f32>;
struct RnnProjectParams { batch: u32, gate_size: u32, output_size: u32, _pad: u32 }
@group(0) @binding(3) var<uniform> rbp_params: RnnProjectParams;

@compute @workgroup_size(256)
fn rnn_backward_project(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= rbp_params.batch * rbp_params.output_size) { return; }
    let batch = idx / rbp_params.output_size;
    let column = idx % rbp_params.output_size;
    var sum: f32 = 0.0;
    for (var row: u32 = 0u; row < rbp_params.gate_size; row = row + 1u) {
        sum = sum + rbp_grad_gates[batch * rbp_params.gate_size + row] *
            rbp_weights[row * rbp_params.output_size + column];
    }
    rbp_output[idx] = sum;
}
";

    public const string LstmBackwardAccumulateSource = @"
@group(0) @binding(0) var<storage, read> lba_grad_gates: array<f32>;
@group(0) @binding(1) var<storage, read> lba_input: array<f32>;
@group(0) @binding(2) var<storage, read> lba_prev_h: array<f32>;
@group(0) @binding(3) var<storage, read_write> lba_grad_wih: array<f32>;
@group(0) @binding(4) var<storage, read_write> lba_grad_whh: array<f32>;
@group(0) @binding(5) var<storage, read_write> lba_grad_bih: array<f32>;
@group(0) @binding(6) var<storage, read_write> lba_grad_bhh: array<f32>;
struct RnnAccumulateParams { batch: u32, gate_size: u32, input_size: u32, hidden_size: u32 }
@group(0) @binding(7) var<uniform> lba_params: RnnAccumulateParams;

@compute @workgroup_size(256)
fn lstm_backward_accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let wih_size = lba_params.gate_size * lba_params.input_size;
    let whh_size = lba_params.gate_size * lba_params.hidden_size;
    if (idx < wih_size) {
        let row = idx / lba_params.input_size;
        let column = idx % lba_params.input_size;
        var sum: f32 = 0.0;
        for (var batch: u32 = 0u; batch < lba_params.batch; batch = batch + 1u) {
            sum = sum + lba_grad_gates[batch * lba_params.gate_size + row] *
                lba_input[batch * lba_params.input_size + column];
        }
        lba_grad_wih[idx] = lba_grad_wih[idx] + sum;
    }
    if (idx < whh_size) {
        let row = idx / lba_params.hidden_size;
        let column = idx % lba_params.hidden_size;
        var sum: f32 = 0.0;
        for (var batch: u32 = 0u; batch < lba_params.batch; batch = batch + 1u) {
            sum = sum + lba_grad_gates[batch * lba_params.gate_size + row] *
                lba_prev_h[batch * lba_params.hidden_size + column];
        }
        lba_grad_whh[idx] = lba_grad_whh[idx] + sum;
    }
    if (idx < lba_params.gate_size) {
        var sum: f32 = 0.0;
        for (var batch: u32 = 0u; batch < lba_params.batch; batch = batch + 1u) {
            sum = sum + lba_grad_gates[batch * lba_params.gate_size + idx];
        }
        lba_grad_bih[idx] = lba_grad_bih[idx] + sum;
        lba_grad_bhh[idx] = lba_grad_bhh[idx] + sum;
    }
}
";

    public const string GruBackwardGatesSource = @"
@group(0) @binding(0) var<storage, read> gbg_grad_h: array<f32>;
@group(0) @binding(1) var<storage, read> gbg_gates: array<f32>;
@group(0) @binding(2) var<storage, read> gbg_prev_h: array<f32>;
@group(0) @binding(3) var<storage, read> gbg_weights_hh: array<f32>;
@group(0) @binding(4) var<storage, read_write> gbg_grad_gates: array<f32>;
struct GruBackwardSequenceParams { batch: u32, hidden_size: u32 }
@group(0) @binding(5) var<uniform> gbg_params: GruBackwardSequenceParams;

@compute @workgroup_size(256)
fn gru_backward_gates(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= gbg_params.batch * gbg_params.hidden_size) { return; }
    let batch = idx / gbg_params.hidden_size;
    let h = idx % gbg_params.hidden_size;
    let gate_base = batch * 3u * gbg_params.hidden_size + h;
    let r = gbg_gates[gate_base];
    let z = gbg_gates[gate_base + gbg_params.hidden_size];
    let n = gbg_gates[gate_base + 2u * gbg_params.hidden_size];
    let dh = gbg_grad_h[idx];
    var n_hidden: f32 = 0.0;
    let weight_base = (2u * gbg_params.hidden_size + h) * gbg_params.hidden_size;
    let prev_base = batch * gbg_params.hidden_size;
    for (var j: u32 = 0u; j < gbg_params.hidden_size; j = j + 1u) {
        n_hidden = n_hidden + gbg_weights_hh[weight_base + j] * gbg_prev_h[prev_base + j];
    }
    let dn = dh * (1.0 - z) * (1.0 - n * n);
    gbg_grad_gates[gate_base] = dn * n_hidden * r * (1.0 - r);
    gbg_grad_gates[gate_base + gbg_params.hidden_size] = dh * (gbg_prev_h[idx] - n) * z * (1.0 - z);
    gbg_grad_gates[gate_base + 2u * gbg_params.hidden_size] = dn;
}
";

    public const string GruBackwardHiddenSource = @"
@group(0) @binding(0) var<storage, read> gbh_grad_h: array<f32>;
@group(0) @binding(1) var<storage, read> gbh_gates: array<f32>;
@group(0) @binding(2) var<storage, read> gbh_grad_gates: array<f32>;
@group(0) @binding(3) var<storage, read> gbh_weights_hh: array<f32>;
@group(0) @binding(4) var<storage, read_write> gbh_next_grad_h: array<f32>;
struct GruBackwardHiddenParams { batch: u32, hidden_size: u32 }
@group(0) @binding(5) var<uniform> gbh_params: GruBackwardHiddenParams;

@compute @workgroup_size(256)
fn gru_backward_hidden(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= gbh_params.batch * gbh_params.hidden_size) { return; }
    let batch = idx / gbh_params.hidden_size;
    let column = idx % gbh_params.hidden_size;
    let gate_stride = gbh_params.hidden_size * gbh_params.hidden_size;
    let grad_base = batch * 3u * gbh_params.hidden_size;
    var sum = gbh_grad_h[idx] * gbh_gates[grad_base + gbh_params.hidden_size + column];
    for (var h: u32 = 0u; h < gbh_params.hidden_size; h = h + 1u) {
        sum = sum + gbh_grad_gates[grad_base + h] * gbh_weights_hh[h * gbh_params.hidden_size + column];
        sum = sum + gbh_grad_gates[grad_base + gbh_params.hidden_size + h] *
            gbh_weights_hh[gate_stride + h * gbh_params.hidden_size + column];
        sum = sum + gbh_grad_gates[grad_base + 2u * gbh_params.hidden_size + h] *
            gbh_weights_hh[2u * gate_stride + h * gbh_params.hidden_size + column];
    }
    gbh_next_grad_h[idx] = sum;
}
";

    public const string GruBackwardAccumulateSource = @"
@group(0) @binding(0) var<storage, read> gba_grad_gates: array<f32>;
@group(0) @binding(1) var<storage, read> gba_input: array<f32>;
@group(0) @binding(2) var<storage, read> gba_prev_h: array<f32>;
@group(0) @binding(3) var<storage, read_write> gba_grad_wih: array<f32>;
@group(0) @binding(4) var<storage, read_write> gba_grad_whh: array<f32>;
@group(0) @binding(5) var<storage, read_write> gba_grad_bih: array<f32>;
@group(0) @binding(6) var<storage, read_write> gba_grad_bhh: array<f32>;
struct GruAccumulateParams { batch: u32, gate_size: u32, input_size: u32, hidden_size: u32 }
@group(0) @binding(7) var<uniform> gba_params: GruAccumulateParams;

@compute @workgroup_size(256)
fn gru_backward_accumulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let wih_size = gba_params.gate_size * gba_params.input_size;
    let whh_size = gba_params.gate_size * gba_params.hidden_size;
    if (idx < wih_size) {
        let row = idx / gba_params.input_size;
        let column = idx % gba_params.input_size;
        var sum: f32 = 0.0;
        for (var batch: u32 = 0u; batch < gba_params.batch; batch = batch + 1u) {
            sum = sum + gba_grad_gates[batch * gba_params.gate_size + row] *
                gba_input[batch * gba_params.input_size + column];
        }
        gba_grad_wih[idx] = gba_grad_wih[idx] + sum;
    }
    if (idx < whh_size) {
        let row = idx / gba_params.hidden_size;
        let column = idx % gba_params.hidden_size;
        var sum: f32 = 0.0;
        for (var batch: u32 = 0u; batch < gba_params.batch; batch = batch + 1u) {
            sum = sum + gba_grad_gates[batch * gba_params.gate_size + row] *
                gba_prev_h[batch * gba_params.hidden_size + column];
        }
        gba_grad_whh[idx] = gba_grad_whh[idx] + sum;
    }
    if (idx < gba_params.gate_size) {
        var sum: f32 = 0.0;
        for (var batch: u32 = 0u; batch < gba_params.batch; batch = batch + 1u) {
            sum = sum + gba_grad_gates[batch * gba_params.gate_size + idx];
        }
        gba_grad_bih[idx] = gba_grad_bih[idx] + sum;
        gba_grad_bhh[idx] = gba_grad_bhh[idx] + sum;
    }
}
";

    public const string CapsuleSquashBackwardSource = @"
@group(0) @binding(0) var<storage, read> csb_grad_output: array<f32>;
@group(0) @binding(1) var<storage, read> csb_input: array<f32>;
@group(0) @binding(2) var<storage, read_write> csb_grad_input: array<f32>;
struct CapsuleSquashBackwardParams { num_capsules: u32, capsule_dim: u32, epsilon: f32, _pad: u32 }
@group(0) @binding(3) var<uniform> csb_params: CapsuleSquashBackwardParams;

@compute @workgroup_size(256)
fn squash_backward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = csb_params.num_capsules * csb_params.capsule_dim;
    if (idx >= total) { return; }
    let capsule = idx / csb_params.capsule_dim;
    let base = capsule * csb_params.capsule_dim;
    var sq_norm: f32 = 0.0;
    var dot: f32 = 0.0;
    for (var d: u32 = 0u; d < csb_params.capsule_dim; d = d + 1u) {
        let x = csb_input[base + d];
        sq_norm = sq_norm + x * x;
        dot = dot + x * csb_grad_output[base + d];
    }
    let norm = sqrt(sq_norm);
    let norm_plus_epsilon = norm + csb_params.epsilon;
    let denominator = (1.0 + sq_norm) * norm_plus_epsilon;
    let valid = denominator != 0.0;
    let scale = select(0.0, sq_norm / denominator, valid);
    let coefficient = select(0.0,
        (norm + 2.0 * csb_params.epsilon - sq_norm * norm) / (denominator * denominator), valid);
    csb_grad_input[idx] = scale * csb_grad_output[idx] + coefficient * csb_input[idx] * dot;
}
";

    /// <summary>
    /// 3-buffer loss forward kernels for element-wise loss computation.
    /// </summary>
    public const string LossForwardSource = @"
@group(0) @binding(0) var<storage, read> lf_pred: array<f32>;
@group(0) @binding(1) var<storage, read> lf_target: array<f32>;
@group(0) @binding(2) var<storage, read_write> lf_loss: array<f32>;

struct LFParams {
    size: u32,
    param1: f32,
    param2: f32,
    param3: f32,
}
@group(0) @binding(3) var<uniform> lf_params: LFParams;

@compute @workgroup_size(256)
fn bce_with_logits_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < lf_params.size) {
        let x = lf_pred[idx];
        let t = lf_target[idx];
        let ax = abs(x);
        lf_loss[idx] = max(x, 0.0) - x * t + log(1.0 + exp(-ax));
    }
}

@compute @workgroup_size(256)
fn kl_div_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < lf_params.size) {
        let t = lf_target[idx];
        lf_loss[idx] = select(0.0, t * (log(t) - lf_pred[idx]), t > 0.0);
    }
}

@compute @workgroup_size(256)
fn l1_loss_forward(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx < lf_params.size) {
        lf_loss[idx] = abs(lf_pred[idx] - lf_target[idx]);
    }
}

@compute @workgroup_size(256)
fn l1_loss_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let batchSize = lf_params.size;
    let numFeatures = bitcast<u32>(lf_params.param1);
    if (b >= batchSize) { return; }
    var sum_abs: f32 = 0.0;
    let base_idx = b * numFeatures;
    for (var f: u32 = 0u; f < numFeatures; f = f + 1u) {
        sum_abs += abs(lf_pred[base_idx + f] - lf_target[base_idx + f]);
    }
    lf_loss[b] = sum_abs / f32(numFeatures);
}

@compute @workgroup_size(256)
fn huber_loss_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let batchSize = lf_params.size;
    let numFeatures = bitcast<u32>(lf_params.param1);
    let delta = lf_params.param2;
    if (b >= batchSize) { return; }
    var sum: f32 = 0.0;
    let base_idx = b * numFeatures;
    for (var f: u32 = 0u; f < numFeatures; f = f + 1u) {
        let d = lf_pred[base_idx + f] - lf_target[base_idx + f];
        let ad = abs(d);
        sum += select(delta * (ad - 0.5 * delta), 0.5 * d * d, ad <= delta);
    }
    lf_loss[b] = sum / f32(numFeatures);
}

@compute @workgroup_size(256)
fn nll_loss_batch(@builtin(global_invocation_id) gid: vec3<u32>) {
    let b = gid.x;
    let batchSize = lf_params.size;
    let numClasses = bitcast<u32>(lf_params.param1);
    if (b >= batchSize) { return; }
    let tc = i32(lf_target[b]);
    lf_loss[b] = select(0.0, -lf_pred[b * numClasses + u32(tc)], tc >= 0 && tc < i32(numClasses));
}
";

    // Fused Linear + Activation WGSL kernels
    public const string FusedLinearReLU = @"
struct Params { batchSize: u32, inFeatures: u32, outFeatures: u32, }
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.batchSize * params.outFeatures) { return; }
    let b = idx / params.outFeatures;
    let j = idx % params.outFeatures;
    var sum = bias[j];
    for (var k: u32 = 0u; k < params.inFeatures; k++) {
        sum += inp[b * params.inFeatures + k] * wt[k * params.outFeatures + j];
    }
    outp[idx] = max(sum, 0.0);
}";

    public const string FusedLinearSigmoid = @"
struct Params { batchSize: u32, inFeatures: u32, outFeatures: u32, }
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.batchSize * params.outFeatures) { return; }
    let b = idx / params.outFeatures;
    let j = idx % params.outFeatures;
    var sum = bias[j];
    for (var k: u32 = 0u; k < params.inFeatures; k++) {
        sum += inp[b * params.inFeatures + k] * wt[k * params.outFeatures + j];
    }
    outp[idx] = 1.0 / (1.0 + exp(-sum));
}";

    public const string FusedLinearTanh = @"
struct Params { batchSize: u32, inFeatures: u32, outFeatures: u32, }
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.batchSize * params.outFeatures) { return; }
    let b = idx / params.outFeatures;
    let j = idx % params.outFeatures;
    var sum = bias[j];
    for (var k: u32 = 0u; k < params.inFeatures; k++) {
        sum += inp[b * params.inFeatures + k] * wt[k * params.outFeatures + j];
    }
    outp[idx] = tanh(sum);
}";

    public const string FusedLinearGELU = @"
struct Params { batchSize: u32, inFeatures: u32, outFeatures: u32, }
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.batchSize * params.outFeatures) { return; }
    let b = idx / params.outFeatures;
    let j = idx % params.outFeatures;
    var sum = bias[j];
    for (var k: u32 = 0u; k < params.inFeatures; k++) {
        sum += inp[b * params.inFeatures + k] * wt[k * params.outFeatures + j];
    }
    outp[idx] = 0.5 * sum * (1.0 + tanh(0.7978845608 * (sum + 0.044715 * sum * sum * sum)));
}";

    public const string FusedLinearSwish = @"
struct Params { batchSize: u32, inFeatures: u32, outFeatures: u32, }
@group(0) @binding(0) var<storage, read> inp: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> bias: array<f32>;
@group(0) @binding(3) var<storage, read_write> outp: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.batchSize * params.outFeatures) { return; }
    let b = idx / params.outFeatures;
    let j = idx % params.outFeatures;
    var sum = bias[j];
    for (var k: u32 = 0u; k < params.inFeatures; k++) {
        sum += inp[b * params.inFeatures + k] * wt[k * params.outFeatures + j];
    }
    outp[idx] = sum / (1.0 + exp(-sum));
}";

    // Fused Linear Backward — Grad Input WGSL kernels (4 buffers: gradOutput, weight, saved, gradInput)
    public const string FusedLinearReLUBackwardGradInput = @"
struct Params { batchSize: u32, inFeatures: u32, outFeatures: u32, }
@group(0) @binding(0) var<storage, read> go: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> saved: array<f32>;
@group(0) @binding(3) var<storage, read_write> gi: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.batchSize * params.inFeatures) { return; }
    let b = idx / params.inFeatures; let i = idx % params.inFeatures;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < params.outFeatures; j++) {
        let g = go[b * params.outFeatures + j];
        let masked = select(0.0, g, saved[b * params.outFeatures + j] > 0.0);
        s += masked * wt[i * params.outFeatures + j];
    }
    gi[idx] = s;
}";

    public const string FusedLinearSigmoidBackwardGradInput = @"
struct Params { batchSize: u32, inFeatures: u32, outFeatures: u32, }
@group(0) @binding(0) var<storage, read> go: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> saved: array<f32>;
@group(0) @binding(3) var<storage, read_write> gi: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.batchSize * params.inFeatures) { return; }
    let b = idx / params.inFeatures; let i = idx % params.inFeatures;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < params.outFeatures; j++) {
        let g = go[b * params.outFeatures + j];
        let o = saved[b * params.outFeatures + j];
        let masked = g * o * (1.0 - o);
        s += masked * wt[i * params.outFeatures + j];
    }
    gi[idx] = s;
}";

    public const string FusedLinearTanhBackwardGradInput = @"
struct Params { batchSize: u32, inFeatures: u32, outFeatures: u32, }
@group(0) @binding(0) var<storage, read> go: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> saved: array<f32>;
@group(0) @binding(3) var<storage, read_write> gi: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.batchSize * params.inFeatures) { return; }
    let b = idx / params.inFeatures; let i = idx % params.inFeatures;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < params.outFeatures; j++) {
        let g = go[b * params.outFeatures + j];
        let o = saved[b * params.outFeatures + j];
        let masked = g * (1.0 - o * o);
        s += masked * wt[i * params.outFeatures + j];
    }
    gi[idx] = s;
}";

    public const string FusedLinearGELUBackwardGradInput = @"
struct Params { batchSize: u32, inFeatures: u32, outFeatures: u32, }
@group(0) @binding(0) var<storage, read> go: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> saved: array<f32>;
@group(0) @binding(3) var<storage, read_write> gi: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.batchSize * params.inFeatures) { return; }
    let b = idx / params.inFeatures; let i = idx % params.inFeatures;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < params.outFeatures; j++) {
        let g = go[b * params.outFeatures + j];
        let p = saved[b * params.outFeatures + j];
        let t = tanh(0.7978845608 * (p + 0.044715 * p * p * p));
        let dt = 0.7978845608 * (1.0 + 3.0 * 0.044715 * p * p) * (1.0 - t * t);
        let masked = g * (0.5 * (1.0 + t) + 0.5 * p * dt);
        s += masked * wt[i * params.outFeatures + j];
    }
    gi[idx] = s;
}";

    public const string FusedLinearSwishBackwardGradInput = @"
struct Params { batchSize: u32, inFeatures: u32, outFeatures: u32, }
@group(0) @binding(0) var<storage, read> go: array<f32>;
@group(0) @binding(1) var<storage, read> wt: array<f32>;
@group(0) @binding(2) var<storage, read> saved: array<f32>;
@group(0) @binding(3) var<storage, read_write> gi: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.batchSize * params.inFeatures) { return; }
    let b = idx / params.inFeatures; let i = idx % params.inFeatures;
    var s: f32 = 0.0;
    for (var j: u32 = 0u; j < params.outFeatures; j++) {
        let g = go[b * params.outFeatures + j];
        let p = saved[b * params.outFeatures + j];
        let sig = 1.0 / (1.0 + exp(-p));
        let masked = g * (sig + p * sig * (1.0 - sig));
        s += masked * wt[i * params.outFeatures + j];
    }
    gi[idx] = s;
}";

    // Fused Linear Backward — Weight Gradient (4 buffers: gradOutput, input, saved, gradWeight)
    // activationType: 0=ReLU, 1=Sigmoid, 2=Tanh, 3=GELU, 4=Swish
    public const string FusedLinearWeightGrad = @"
struct Params { batchSize: u32, inFeatures: u32, outFeatures: u32, activationType: u32, }
@group(0) @binding(0) var<storage, read> go: array<f32>;
@group(0) @binding(1) var<storage, read> inp: array<f32>;
@group(0) @binding(2) var<storage, read> saved: array<f32>;
@group(0) @binding(3) var<storage, read_write> gw: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

fn applyBw(g: f32, sv: f32, act: u32) -> f32 {
    if (act == 0u) { return select(0.0, g, sv > 0.0); }
    if (act == 1u) { return g * sv * (1.0 - sv); }
    if (act == 2u) { return g * (1.0 - sv * sv); }
    if (act == 3u) {
        let t = tanh(0.7978845608 * (sv + 0.044715 * sv * sv * sv));
        let dt = 0.7978845608 * (1.0 + 3.0 * 0.044715 * sv * sv) * (1.0 - t * t);
        return g * (0.5 * (1.0 + t) + 0.5 * sv * dt);
    }
    if (act == 4u) { let sig = 1.0 / (1.0 + exp(-sv)); return g * (sig + sv * sig * (1.0 - sig)); }
    return g;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = params.inFeatures * params.outFeatures;
    if (idx >= total) { return; }
    let i = idx / params.outFeatures; let j = idx % params.outFeatures;
    var s: f32 = 0.0;
    for (var b: u32 = 0u; b < params.batchSize; b++) {
        let masked = applyBw(go[b * params.outFeatures + j], saved[b * params.outFeatures + j], params.activationType);
        s += inp[b * params.inFeatures + i] * masked;
    }
    gw[idx] = s;
}";

    // Fused Linear Backward — Bias Gradient (3 buffers: gradOutput, saved, gradBias)
    public const string FusedLinearBiasGrad = @"
struct Params { batchSize: u32, outFeatures: u32, activationType: u32, }
@group(0) @binding(0) var<storage, read> go: array<f32>;
@group(0) @binding(1) var<storage, read> saved: array<f32>;
@group(0) @binding(2) var<storage, read_write> gb: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

fn applyBwBias(g: f32, sv: f32, act: u32) -> f32 {
    if (act == 0u) { return select(0.0, g, sv > 0.0); }
    if (act == 1u) { return g * sv * (1.0 - sv); }
    if (act == 2u) { return g * (1.0 - sv * sv); }
    if (act == 3u) {
        let t = tanh(0.7978845608 * (sv + 0.044715 * sv * sv * sv));
        let dt = 0.7978845608 * (1.0 + 3.0 * 0.044715 * sv * sv) * (1.0 - t * t);
        return g * (0.5 * (1.0 + t) + 0.5 * sv * dt);
    }
    if (act == 4u) { let sig = 1.0 / (1.0 + exp(-sv)); return g * (sig + sv * sig * (1.0 - sig)); }
    return g;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= params.outFeatures) { return; }
    var s: f32 = 0.0;
    for (var b: u32 = 0u; b < params.batchSize; b++) {
        s += applyBwBias(go[b * params.outFeatures + j], saved[b * params.outFeatures + j], params.activationType);
    }
    gb[j] = s;
}";

    // IoU Loss Backward WGSL kernels (4 buffers: gradOutput, predicted, target, gradPredicted)
    public const string IoULossBackward = @"
struct Params { numBoxes: u32, }
@group(0) @binding(0) var<storage, read> goB: array<f32>;
@group(0) @binding(1) var<storage, read> pred: array<f32>;
@group(0) @binding(2) var<storage, read> targ: array<f32>;
@group(0) @binding(3) var<storage, read_write> gp: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numBoxes) { return; }
    let o = i * 4u;
    let px1=pred[o]; let py1=pred[o+1u]; let px2=pred[o+2u]; let py2=pred[o+3u];
    let tx1=targ[o]; let ty1=targ[o+1u]; let tx2=targ[o+2u]; let ty2=targ[o+3u];
    let iw=max(0.0,min(px2,tx2)-max(px1,tx1)); let ih=max(0.0,min(py2,ty2)-max(py1,ty1));
    let iA=iw*ih; let pw=px2-px1; let ph=py2-py1; let pA=pw*ph; let tA=(tx2-tx1)*(ty2-ty1);
    let uA=pA+tA-iA+1e-7;
    let hi=select(0.0, 1.0, iw>0.0 && ih>0.0);
    let dI0=hi*select(0.0,-1.0,px1>tx1)*ih; let dI1=hi*select(0.0,-1.0,py1>ty1)*iw;
    let dI2=hi*select(0.0,1.0,px2<tx2)*ih; let dI3=hi*select(0.0,1.0,py2<ty2)*iw;
    let dU0=-ph-dI0; let dU1=-pw-dI1; let dU2=ph-dI2; let dU3=pw-dI3;
    let uSq=uA*uA;
    gp[o]=goB[i]*(-(dI0*uA-iA*dU0)/uSq);
    gp[o+1u]=goB[i]*(-(dI1*uA-iA*dU1)/uSq);
    gp[o+2u]=goB[i]*(-(dI2*uA-iA*dU2)/uSq);
    gp[o+3u]=goB[i]*(-(dI3*uA-iA*dU3)/uSq);
}";

    public const string GIoULossBackward = @"
struct Params { numBoxes: u32, }
@group(0) @binding(0) var<storage, read> goB: array<f32>;
@group(0) @binding(1) var<storage, read> pred: array<f32>;
@group(0) @binding(2) var<storage, read> targ: array<f32>;
@group(0) @binding(3) var<storage, read_write> gp: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numBoxes) { return; }
    let o = i * 4u;
    let px1=pred[o]; let py1=pred[o+1u]; let px2=pred[o+2u]; let py2=pred[o+3u];
    let tx1=targ[o]; let ty1=targ[o+1u]; let tx2=targ[o+2u]; let ty2=targ[o+3u];
    let iw=max(0.0,min(px2,tx2)-max(px1,tx1)); let ih=max(0.0,min(py2,ty2)-max(py1,ty1));
    let iA=iw*ih; let pw=px2-px1; let ph=py2-py1;
    let uA=pw*ph+(tx2-tx1)*(ty2-ty1)-iA+1e-7;
    let hi=select(0.0,1.0,iw>0.0&&ih>0.0);
    let dI0=hi*select(0.0,-1.0,px1>tx1)*ih; let dI1=hi*select(0.0,-1.0,py1>ty1)*iw;
    let dI2=hi*select(0.0,1.0,px2<tx2)*ih; let dI3=hi*select(0.0,1.0,py2<ty2)*iw;
    let dU0=-ph-dI0; let dU1=-pw-dI1; let dU2=ph-dI2; let dU3=pw-dI3;
    let uSq=uA*uA;
    let ig0=-(dI0*uA-iA*dU0)/uSq; let ig1=-(dI1*uA-iA*dU1)/uSq;
    let ig2=-(dI2*uA-iA*dU2)/uSq; let ig3=-(dI3*uA-iA*dU3)/uSq;
    let encW=max(px2,tx2)-min(px1,tx1); let encH=max(py2,ty2)-min(py1,ty1);
    let encA=encW*encH+1e-7; let encASq=encA*encA;
    let dEncA0=select(0.0,-1.0,px1<tx1)*encH; let dEncA1=select(0.0,-1.0,py1<ty1)*encW;
    let dEncA2=select(0.0,1.0,px2>tx2)*encH; let dEncA3=select(0.0,1.0,py2>ty2)*encW;
    let dP0=-(dU0*encA-uA*dEncA0)/encASq; let dP1=-(dU1*encA-uA*dEncA1)/encASq;
    let dP2=-(dU2*encA-uA*dEncA2)/encASq; let dP3=-(dU3*encA-uA*dEncA3)/encASq;
    gp[o]=goB[i]*(-ig0+dP0); gp[o+1u]=goB[i]*(-ig1+dP1);
    gp[o+2u]=goB[i]*(-ig2+dP2); gp[o+3u]=goB[i]*(-ig3+dP3);
}";

    public const string DIoULossBackward = @"
struct Params { numBoxes: u32, }
@group(0) @binding(0) var<storage, read> goB: array<f32>;
@group(0) @binding(1) var<storage, read> pred: array<f32>;
@group(0) @binding(2) var<storage, read> targ: array<f32>;
@group(0) @binding(3) var<storage, read_write> gp: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numBoxes) { return; }
    let o = i * 4u;
    let px1=pred[o]; let py1=pred[o+1u]; let px2=pred[o+2u]; let py2=pred[o+3u];
    let tx1=targ[o]; let ty1=targ[o+1u]; let tx2=targ[o+2u]; let ty2=targ[o+3u];
    let iw=max(0.0,min(px2,tx2)-max(px1,tx1)); let ih=max(0.0,min(py2,ty2)-max(py1,ty1));
    let iA=iw*ih; let pw=px2-px1; let ph=py2-py1;
    let uA=pw*ph+(tx2-tx1)*(ty2-ty1)-iA+1e-7;
    let hi=select(0.0,1.0,iw>0.0&&ih>0.0);
    let dI0=hi*select(0.0,-1.0,px1>tx1)*ih; let dI1=hi*select(0.0,-1.0,py1>ty1)*iw;
    let dI2=hi*select(0.0,1.0,px2<tx2)*ih; let dI3=hi*select(0.0,1.0,py2<ty2)*iw;
    let dU0=-ph-dI0; let dU1=-pw-dI1; let dU2=ph-dI2; let dU3=pw-dI3;
    let uSq=uA*uA;
    let ig0=-(dI0*uA-iA*dU0)/uSq; let ig1=-(dI1*uA-iA*dU1)/uSq;
    let ig2=-(dI2*uA-iA*dU2)/uSq; let ig3=-(dI3*uA-iA*dU3)/uSq;
    let dx=0.5*(px1+px2)-0.5*(tx1+tx2); let dy=0.5*(py1+py2)-0.5*(ty1+ty2);
    let rhoSq=dx*dx+dy*dy;
    let encDx=max(px2,tx2)-min(px1,tx1); let encDy=max(py2,ty2)-min(py1,ty1);
    let cSq=encDx*encDx+encDy*encDy+1e-7; let cSqSq=cSq*cSq;
    let dCSq0=2.0*encDx*select(0.0,-1.0,px1<tx1); let dCSq1=2.0*encDy*select(0.0,-1.0,py1<ty1);
    let dCSq2=2.0*encDx*select(0.0,1.0,px2>tx2); let dCSq3=2.0*encDy*select(0.0,1.0,py2>ty2);
    let dp0=(dx*cSq-rhoSq*dCSq0)/cSqSq; let dp1=(dy*cSq-rhoSq*dCSq1)/cSqSq;
    let dp2=(dx*cSq-rhoSq*dCSq2)/cSqSq; let dp3=(dy*cSq-rhoSq*dCSq3)/cSqSq;
    gp[o]=goB[i]*(-ig0+dp0); gp[o+1u]=goB[i]*(-ig1+dp1);
    gp[o+2u]=goB[i]*(-ig2+dp2); gp[o+3u]=goB[i]*(-ig3+dp3);
}";

    public const string CIoULossBackward = @"
struct Params { numBoxes: u32, }
@group(0) @binding(0) var<storage, read> goB: array<f32>;
@group(0) @binding(1) var<storage, read> pred: array<f32>;
@group(0) @binding(2) var<storage, read> targ: array<f32>;
@group(0) @binding(3) var<storage, read_write> gp: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numBoxes) { return; }
    let o = i * 4u;
    let px1=pred[o]; let py1=pred[o+1u]; let px2=pred[o+2u]; let py2=pred[o+3u];
    let tx1=targ[o]; let ty1=targ[o+1u]; let tx2=targ[o+2u]; let ty2=targ[o+3u];
    let iw=max(0.0,min(px2,tx2)-max(px1,tx1)); let ih=max(0.0,min(py2,ty2)-max(py1,ty1));
    let iA=iw*ih; let pw=max(px2-px1,1e-7); let ph=max(py2-py1,1e-7);
    let uA=pw*ph+max(0.0,tx2-tx1)*max(0.0,ty2-ty1)-iA+1e-7;
    let hi=select(0.0,1.0,iw>0.0&&ih>0.0);
    let dI0=hi*select(0.0,-1.0,px1>tx1)*ih; let dI1=hi*select(0.0,-1.0,py1>ty1)*iw;
    let dI2=hi*select(0.0,1.0,px2<tx2)*ih; let dI3=hi*select(0.0,1.0,py2<ty2)*iw;
    let dU0=-ph-dI0; let dU1=-pw-dI1; let dU2=ph-dI2; let dU3=pw-dI3;
    let uSq=uA*uA;
    let ig0=-(dI0*uA-iA*dU0)/uSq; let ig1=-(dI1*uA-iA*dU1)/uSq;
    let ig2=-(dI2*uA-iA*dU2)/uSq; let ig3=-(dI3*uA-iA*dU3)/uSq;
    let dx=0.5*(px1+px2)-0.5*(tx1+tx2); let dy=0.5*(py1+py2)-0.5*(ty1+ty2);
    let rhoSq=dx*dx+dy*dy;
    let encDx=max(px2,tx2)-min(px1,tx1); let encDy=max(py2,ty2)-min(py1,ty1);
    let cSq=encDx*encDx+encDy*encDy+1e-7; let cSqSq=cSq*cSq;
    let dCSq0=2.0*encDx*select(0.0,-1.0,px1<tx1); let dCSq1=2.0*encDy*select(0.0,-1.0,py1<ty1);
    let dCSq2=2.0*encDx*select(0.0,1.0,px2>tx2); let dCSq3=2.0*encDy*select(0.0,1.0,py2>ty2);
    let tw=max(tx2-tx1,1e-7); let th=max(ty2-ty1,1e-7);
    let atanDiff=atan(tw/th)-atan(pw/ph); let fourOverPiSq=4.0/(3.14159265*3.14159265);
    let v=fourOverPiSq*atanDiff*atanDiff;
    let iou=iA/uA;
    let alpha=v/(1.0-iou+v+1e-7);
    let rss=pw*pw+ph*ph; let dAtanPw=ph/rss; let dAtanPh=-pw/rss;
    let dV0=2.0*fourOverPiSq*atanDiff*dAtanPw; let dV1=2.0*fourOverPiSq*atanDiff*dAtanPh;
    let dV2=2.0*fourOverPiSq*atanDiff*(-dAtanPw); let dV3=2.0*fourOverPiSq*atanDiff*(-dAtanPh);
    let dp0=(dx*cSq-rhoSq*dCSq0)/cSqSq; let dp1=(dy*cSq-rhoSq*dCSq1)/cSqSq;
    let dp2=(dx*cSq-rhoSq*dCSq2)/cSqSq; let dp3=(dy*cSq-rhoSq*dCSq3)/cSqSq;
    gp[o]=goB[i]*(-ig0+dp0+alpha*dV0); gp[o+1u]=goB[i]*(-ig1+dp1+alpha*dV1);
    gp[o+2u]=goB[i]*(-ig2+dp2+alpha*dV2); gp[o+3u]=goB[i]*(-ig3+dp3+alpha*dV3);
}";

    // GIoU, DIoU, CIoU forward WGSL kernels
    public const string GIoULossWgsl = @"
struct Params { numBoxes: u32, }
@group(0) @binding(0) var<storage, read> pred: array<f32>;
@group(0) @binding(1) var<storage, read> targ: array<f32>;
@group(0) @binding(2) var<storage, read_write> loss: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numBoxes) { return; }
    let o = i * 4u;
    let px1=pred[o]; let py1=pred[o+1u]; let px2=pred[o+2u]; let py2=pred[o+3u];
    let tx1=targ[o]; let ty1=targ[o+1u]; let tx2=targ[o+2u]; let ty2=targ[o+3u];
    let iW=max(0.0,min(px2,tx2)-max(px1,tx1)); let iH=max(0.0,min(py2,ty2)-max(py1,ty1));
    let iA=iW*iH; let pA=max(0.0,px2-px1)*max(0.0,py2-py1); let tA=max(0.0,tx2-tx1)*max(0.0,ty2-ty1);
    let uA=pA+tA-iA+1e-7; let iou=iA/uA;
    let eA=(max(px2,tx2)-min(px1,tx1))*(max(py2,ty2)-min(py1,ty1))+1e-7;
    loss[i] = 1.0 - (iou - (eA - uA) / eA);
}";

    public const string DIoULossWgsl = @"
struct Params { numBoxes: u32, }
@group(0) @binding(0) var<storage, read> pred: array<f32>;
@group(0) @binding(1) var<storage, read> targ: array<f32>;
@group(0) @binding(2) var<storage, read_write> loss: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numBoxes) { return; }
    let o = i * 4u;
    let px1=pred[o]; let py1=pred[o+1u]; let px2=pred[o+2u]; let py2=pred[o+3u];
    let tx1=targ[o]; let ty1=targ[o+1u]; let tx2=targ[o+2u]; let ty2=targ[o+3u];
    let iW=max(0.0,min(px2,tx2)-max(px1,tx1)); let iH=max(0.0,min(py2,ty2)-max(py1,ty1));
    let iA=iW*iH; let pA=max(0.0,px2-px1)*max(0.0,py2-py1); let tA=max(0.0,tx2-tx1)*max(0.0,ty2-ty1);
    let uA=pA+tA-iA+1e-7; let iou=iA/uA;
    let dx=0.5*(px1+px2)-0.5*(tx1+tx2); let dy=0.5*(py1+py2)-0.5*(ty1+ty2);
    let cds=dx*dx+dy*dy;
    let eDx=max(px2,tx2)-min(px1,tx1); let eDy=max(py2,ty2)-min(py1,ty1);
    let ds=eDx*eDx+eDy*eDy+1e-7;
    loss[i] = 1.0 - (iou - cds / ds);
}";

    public const string CIoULossWgsl = @"
struct Params { numBoxes: u32, }
@group(0) @binding(0) var<storage, read> pred: array<f32>;
@group(0) @binding(1) var<storage, read> targ: array<f32>;
@group(0) @binding(2) var<storage, read_write> loss: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numBoxes) { return; }
    let o = i * 4u;
    let px1=pred[o]; let py1=pred[o+1u]; let px2=pred[o+2u]; let py2=pred[o+3u];
    let tx1=targ[o]; let ty1=targ[o+1u]; let tx2=targ[o+2u]; let ty2=targ[o+3u];
    let iW=max(0.0,min(px2,tx2)-max(px1,tx1)); let iH=max(0.0,min(py2,ty2)-max(py1,ty1));
    let iA=iW*iH; let pA=max(0.0,px2-px1)*max(0.0,py2-py1); let tA=max(0.0,tx2-tx1)*max(0.0,ty2-ty1);
    let uA=pA+tA-iA+1e-7; let iou=iA/uA;
    let dx=0.5*(px1+px2)-0.5*(tx1+tx2); let dy=0.5*(py1+py2)-0.5*(ty1+ty2);
    let cds=dx*dx+dy*dy;
    let eDx=max(px2,tx2)-min(px1,tx1); let eDy=max(py2,ty2)-min(py1,ty1);
    let ds=eDx*eDx+eDy*eDy+1e-7;
    let pw=max(px2-px1,1e-7); let ph=max(py2-py1,1e-7); let tw=max(tx2-tx1,1e-7); let th=max(ty2-ty1,1e-7);
    let rd=atan(tw/th)-atan(pw/ph);
    let v=(4.0/(3.14159265*3.14159265))*rd*rd;
    let alpha=v/(1.0-iou+v+1e-7);
    loss[i] = 1.0 - (iou - cds / ds - alpha * v);
}";

    // IoU Loss WGSL kernels
    public const string IoULossWgsl = @"
struct Params { numBoxes: u32, }
@group(0) @binding(0) var<storage, read> pred: array<f32>;
@group(0) @binding(1) var<storage, read> targ: array<f32>;
@group(0) @binding(2) var<storage, read_write> loss: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.numBoxes) { return; }
    let o = i * 4u;
    let px1=pred[o]; let py1=pred[o+1u]; let px2=pred[o+2u]; let py2=pred[o+3u];
    let tx1=targ[o]; let ty1=targ[o+1u]; let tx2=targ[o+2u]; let ty2=targ[o+3u];
    let iW=max(0.0, min(px2,tx2)-max(px1,tx1));
    let iH=max(0.0, min(py2,ty2)-max(py1,ty1));
    let iA=iW*iH;
    let pA=max(0.0,px2-px1)*max(0.0,py2-py1);
    let tA=max(0.0,tx2-tx1)*max(0.0,ty2-ty1);
    let uA=pA+tA-iA+1e-7;
    loss[i] = 1.0 - iA/uA;
}";

    public const string StatelessDropoutMaskSource = @"
@group(0) @binding(0) var<storage, read_write> output: array<f32>;

struct Params {
    count: u32,
    threshold: u32,
    scale: f32,
    seed: u32,
}
@group(0) @binding(1) var<uniform> params: Params;

@compute @workgroup_size(256)
fn stateless_dropout_mask(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.count) { return; }
    let state = idx * 747796405u + params.seed + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    let sample = (word >> 22u) ^ word;
    output[idx] = select(params.scale, 0.0, sample < params.threshold);
}";

    public const string SplitComplexTopKSource = @"
struct TopKParams { n: u32, k: u32, _pad0: u32, _pad1: u32 };
@group(0) @binding(0) var<storage, read> topk_in_real: array<f32>;
@group(0) @binding(1) var<storage, read> topk_in_imag: array<f32>;
@group(0) @binding(2) var<storage, read_write> topk_out_real: array<f32>;
@group(0) @binding(3) var<storage, read_write> topk_out_imag: array<f32>;
@group(0) @binding(4) var<uniform> topk_params: TopKParams;

@compute @workgroup_size(256)
fn split_complex_topk(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= topk_params.n) { return; }
    let re = topk_in_real[idx];
    let im = topk_in_imag[idx];
    let mag_sq = re * re + im * im;
    let mag_is_nan = (bitcast<u32>(mag_sq) & 0x7fffffffu) > 0x7f800000u;
    var rank = 0u;
    for (var other = 0u; other < topk_params.n; other = other + 1u) {
        let other_re = topk_in_real[other];
        let other_im = topk_in_imag[other];
        let other_mag_sq = other_re * other_re + other_im * other_im;
        let other_is_nan = (bitcast<u32>(other_mag_sq) & 0x7fffffffu) > 0x7f800000u;
        var other_before = false;
        if (mag_is_nan) {
            other_before = !other_is_nan || (other_is_nan && other < idx);
        } else {
            other_before = !other_is_nan &&
                (other_mag_sq > mag_sq || (other_mag_sq == mag_sq && other < idx));
        }
        if (other_before) { rank = rank + 1u; }
    }
    let keep = rank < topk_params.k;
    topk_out_real[idx] = select(0.0, re, keep);
    topk_out_imag[idx] = select(0.0, im, keep);
}";
}
#endif
