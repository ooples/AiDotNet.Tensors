#if NET7_0_OR_GREATER
using System;

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

/// <summary>
/// Native WebGPU Shading Language (WGSL) compute shaders for Block-128 Fast Walsh-Hadamard Transform,
/// Gaussian Lloyd-Max 4/3/2-bit Dequant-GEMV (including 128-bit coalesced INT4 fast path),
/// RMSNorm, SwiGLU, and MoE weighted accumulation.
/// </summary>
internal static class WebGpuDequantGemvMoeKernels
{
    internal const int UniformWords = 4;
    internal const string BlockRht128KernelName = "block_rht128_fp32";
    internal const string GemvLm4KernelName = "gemv_lm4_rht128";
    internal const string GemvLm4V4KernelName = "gemv_lm4_rht128_v4";
    internal const string GemvLm3KernelName = "gemv_lm3_rht128";
    internal const string GemvLm2KernelName = "gemv_lm2_rht128";
    internal const string RmsNormKernelName = "rmsnorm_fp32";
    internal const string SwiGluKernelName = "swiglu_fp32";
    internal const string MoeAccumKernelName = "moe_weighted_accum_fp32";

    internal static string[] GetKernelNames() => new[]
    {
        BlockRht128KernelName,
        GemvLm4KernelName,
        GemvLm4V4KernelName,
        GemvLm3KernelName,
        GemvLm2KernelName,
        RmsNormKernelName,
        SwiGluKernelName,
        MoeAccumKernelName
    };

    private const string ParamsDecl = "struct Params { a: i32, b: i32, c: i32, d: i32, }\n";

    private const string CentroidsLm4 = """
const c_lm4 = array<f32, 16>(
    -2.7326126, -2.0690000, -1.6180000, -1.2562500,
    -0.9424000, -0.6568000, -0.3881000, -0.1284000,
     0.1284000,  0.3881000,  0.6568000,  0.9424000,
     1.2562500,  1.6180000,  2.0690000,  2.7326126);
""";

    private const string CentroidsLm3 = """
const c_lm3 = array<f32, 8>(
    -2.1519063, -1.3439000, -0.7560000, -0.2450893,
     0.2450893,  0.7560000,  1.3439000,  2.1519063);
""";

    private const string CentroidsLm2 = """
const c_lm2 = array<f32, 4>(
    -1.5104000, -0.4528000, 0.4528000, 1.5104000);
""";

    private const string HalfLoader = """
fn load_scale_f16(groupIdx: u32) -> f32 {
    let pair = unpack2x16float(scales_u32[groupIdx >> 1u]);
    return select(pair.x, pair.y, (groupIdx & 1u) != 0u);
}
""";

    internal static readonly string BlockRht128Source = ParamsDecl + """
@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> signs_buf: array<f32>;
@group(0) @binding(2) var<storage, read> inv_diag_buf: array<f32>;
@group(0) @binding(3) var<storage, read_write> x_rot_buf: array<f32>;
@group(0) @binding(4) var<uniform> pm: Params;
var<workgroup> smem: array<f32, 128>;

@compute @workgroup_size(128)
fn block_rht128_fp32(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
    let b = wgid.x;
    if (i32(b) >= pm.b) { return; }
    let t = lid.x;
    let idx = (b << 7u) + t;
    var v = x_buf[idx] * signs_buf[t];
    if (pm.a != 0) { v = v * inv_diag_buf[idx]; }
    smem[t] = v;
    workgroupBarrier();
    var len: u32 = 1u;
    loop {
        if (len >= 128u) { break; }
        let partner = t ^ len;
        let a = smem[t];
        let p = smem[partner];
        let res = select(p - a, a + p, (t & len) == 0u);
        workgroupBarrier();
        smem[t] = res;
        workgroupBarrier();
        len = len << 1u;
    }
    x_rot_buf[idx] = smem[t] * 0.0883883476;
}
""";

    internal static readonly string GemvLm4Source = ParamsDecl + CentroidsLm4 + """
@group(0) @binding(0) var<storage, read> codes_u32: array<u32>;
@group(0) @binding(1) var<storage, read> scales_u32: array<u32>;
@group(0) @binding(2) var<storage, read> x_rot: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(4) var<uniform> pm: Params;
var<workgroup> smem: array<f32, 128>;
""" + HalfLoader + """
@compute @workgroup_size(128)
fn gemv_lm4_rht128(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let subId = tid >> 5u;
    let lane = tid & 31u;
    let row = i32((wgid.x << 2u) + subId);
    let rowActive = row < pm.a;
    var acc: f32 = 0.0;
    if (rowActive) {
        let groupsPerRow = u32(pm.b);
        let baseGroup = u32(row) * groupsPerRow;
        for (var g: u32 = 0u; g < groupsPerRow; g = g + 1u) {
            let gIdx = baseGroup + g;
            let sc = load_scale_f16(gIdx);
            let word = codes_u32[(gIdx << 4u) + (lane >> 1u)];
            let packed = select(word & 0xFFFFu, word >> 16u, (lane & 1u) != 0u);
            let xBase = (g << 7u) + (lane << 2u);
            let dot = c_lm4[packed & 15u] * x_rot[xBase]
                    + c_lm4[(packed >> 4u) & 15u] * x_rot[xBase + 1u]
                    + c_lm4[(packed >> 8u) & 15u] * x_rot[xBase + 2u]
                    + c_lm4[(packed >> 12u) & 15u] * x_rot[xBase + 3u];
            acc = acc + dot * sc;
        }
    }
    smem[tid] = acc;
    workgroupBarrier();
    var off: u32 = 16u;
    loop {
        if (off == 0u) { break; }
        if (lane < off) { smem[tid] = smem[tid] + smem[tid + off]; }
        workgroupBarrier();
        off = off >> 1u;
    }
    if (rowActive && lane == 0u) { y_out[row] = smem[tid]; }
}
""";

    internal static readonly string GemvLm4V4Source = ParamsDecl + CentroidsLm4 + """
@group(0) @binding(0) var<storage, read> codes_u4: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> scales_u32: array<u32>;
@group(0) @binding(2) var<storage, read> x_rot4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(4) var<uniform> pm: Params;
var<workgroup> smem: array<f32, 128>;
""" + HalfLoader + """
@compute @workgroup_size(128)
fn gemv_lm4_rht128_v4(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let subId = tid >> 5u;
    let lane = tid & 31u;
    let row = i32((wgid.x << 2u) + subId);
    let rowActive = row < pm.a;
    var acc: f32 = 0.0;
    if (rowActive) {
        let groupsPerRow = u32(pm.b);
        let baseGroup = u32(row) * groupsPerRow;
        let subGroup = lane >> 2u;
        for (var g: u32 = 0u; g < groupsPerRow; g = g + 8u) {
            let sc = load_scale_f16(baseGroup + g + subGroup);
            let w4 = codes_u4[((baseGroup + g) << 2u) + lane];
            var words = array<u32, 4>(w4.x, w4.y, w4.z, w4.w);
            let x4Base = (g << 5u) + (lane << 3u);
            var dot: f32 = 0.0;
            for (var wi: u32 = 0u; wi < 4u; wi = wi + 1u) {
                let w = words[wi];
                let x0 = x_rot4[x4Base + wi * 2u];
                let x1 = x_rot4[x4Base + wi * 2u + 1u];
                dot = dot + c_lm4[w & 15u] * x0.x + c_lm4[(w >> 4u) & 15u] * x0.y
                          + c_lm4[(w >> 8u) & 15u] * x0.z + c_lm4[(w >> 12u) & 15u] * x0.w
                          + c_lm4[(w >> 16u) & 15u] * x1.x + c_lm4[(w >> 20u) & 15u] * x1.y
                          + c_lm4[(w >> 24u) & 15u] * x1.z + c_lm4[(w >> 28u) & 15u] * x1.w;
            }
            acc = acc + dot * sc;
        }
    }
    smem[tid] = acc;
    workgroupBarrier();
    var off: u32 = 16u;
    loop {
        if (off == 0u) { break; }
        if (lane < off) { smem[tid] = smem[tid] + smem[tid + off]; }
        workgroupBarrier();
        off = off >> 1u;
    }
    if (rowActive && lane == 0u) { y_out[row] = smem[tid]; }
}
""";

    internal static readonly string GemvLm3Source = ParamsDecl + CentroidsLm3 + """
@group(0) @binding(0) var<storage, read> codes_u32: array<u32>;
@group(0) @binding(1) var<storage, read> scales_u32: array<u32>;
@group(0) @binding(2) var<storage, read> x_rot: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(4) var<uniform> pm: Params;
var<workgroup> smem: array<f32, 128>;
""" + HalfLoader + """
fn load_byte(byteOff: u32) -> u32 {
    return (codes_u32[byteOff >> 2u] >> ((byteOff & 3u) << 3u)) & 0xFFu;
}
@compute @workgroup_size(128)
fn gemv_lm3_rht128(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let subId = tid >> 5u;
    let lane = tid & 31u;
    let row = i32((wgid.x << 2u) + subId);
    let rowActive = row < pm.a;
    var acc: f32 = 0.0;
    if (rowActive) {
        let groupsPerRow = u32(pm.b);
        let baseGroup = u32(row) * groupsPerRow;
        let chunkOff = (lane >> 1u) * 3u;
        let baseShift = (lane & 1u) * 12u;
        for (var g: u32 = 0u; g < groupsPerRow; g = g + 1u) {
            let gIdx = baseGroup + g;
            let sc = load_scale_f16(gIdx);
            let bOff = gIdx * 48u + chunkOff;
            let packed = (load_byte(bOff) | (load_byte(bOff + 1u) << 8u) | (load_byte(bOff + 2u) << 16u)) >> baseShift;
            let xBase = (g << 7u) + (lane << 2u);
            let dot = c_lm3[packed & 7u] * x_rot[xBase]
                    + c_lm3[(packed >> 3u) & 7u] * x_rot[xBase + 1u]
                    + c_lm3[(packed >> 6u) & 7u] * x_rot[xBase + 2u]
                    + c_lm3[(packed >> 9u) & 7u] * x_rot[xBase + 3u];
            acc = acc + dot * sc;
        }
    }
    smem[tid] = acc;
    workgroupBarrier();
    var off: u32 = 16u;
    loop {
        if (off == 0u) { break; }
        if (lane < off) { smem[tid] = smem[tid] + smem[tid + off]; }
        workgroupBarrier();
        off = off >> 1u;
    }
    if (rowActive && lane == 0u) { y_out[row] = smem[tid]; }
}
""";

    internal static readonly string GemvLm2Source = ParamsDecl + CentroidsLm2 + """
@group(0) @binding(0) var<storage, read> codes_u32: array<u32>;
@group(0) @binding(1) var<storage, read> scales_u32: array<u32>;
@group(0) @binding(2) var<storage, read> x_rot: array<f32>;
@group(0) @binding(3) var<storage, read_write> y_out: array<f32>;
@group(0) @binding(4) var<uniform> pm: Params;
var<workgroup> smem: array<f32, 128>;
""" + HalfLoader + """
@compute @workgroup_size(128)
fn gemv_lm2_rht128(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let subId = tid >> 5u;
    let lane = tid & 31u;
    let row = i32((wgid.x << 2u) + subId);
    let rowActive = row < pm.a;
    var acc: f32 = 0.0;
    if (rowActive) {
        let groupsPerRow = u32(pm.b);
        let baseGroup = u32(row) * groupsPerRow;
        for (var g: u32 = 0u; g < groupsPerRow; g = g + 1u) {
            let gIdx = baseGroup + g;
            let sc = load_scale_f16(gIdx);
            let byteOff = (gIdx << 5u) + lane;
            let packed = (codes_u32[byteOff >> 2u] >> ((byteOff & 3u) << 3u)) & 0xFFu;
            let xBase = (g << 7u) + (lane << 2u);
            let dot = c_lm2[packed & 3u] * x_rot[xBase]
                    + c_lm2[(packed >> 2u) & 3u] * x_rot[xBase + 1u]
                    + c_lm2[(packed >> 4u) & 3u] * x_rot[xBase + 2u]
                    + c_lm2[(packed >> 6u) & 3u] * x_rot[xBase + 3u];
            acc = acc + dot * sc;
        }
    }
    smem[tid] = acc;
    workgroupBarrier();
    var off: u32 = 16u;
    loop {
        if (off == 0u) { break; }
        if (lane < off) { smem[tid] = smem[tid] + smem[tid + off]; }
        workgroupBarrier();
        off = off >> 1u;
    }
    if (rowActive && lane == 0u) { y_out[row] = smem[tid]; }
}
""";

    internal static readonly string RmsNormSource = ParamsDecl + """
@group(0) @binding(0) var<storage, read> x_buf: array<f32>;
@group(0) @binding(1) var<storage, read> w_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> y_buf: array<f32>;
@group(0) @binding(3) var<uniform> pm: Params;
var<workgroup> smem: array<f32, 256>;
var<workgroup> sScale: f32;
var<workgroup> sInvRms: f32;

@compute @workgroup_size(256)
fn rmsnorm_fp32(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let dim = u32(pm.a);
    let eps = bitcast<f32>(pm.b);
    var maxAbs: f32 = 0.0;
    var i = tid;
    loop {
        if (i >= dim) { break; }
        maxAbs = max(maxAbs, abs(x_buf[i]));
        i = i + 256u;
    }
    smem[tid] = maxAbs;
    workgroupBarrier();
    var off: u32 = 128u;
    loop {
        if (off == 0u) { break; }
        if (tid < off) { smem[tid] = max(smem[tid], smem[tid + off]); }
        workgroupBarrier();
        off = off >> 1u;
    }
    if (tid == 0u) {
        sScale = max(smem[0], sqrt(eps));
    }
    workgroupBarrier();
    let scale = sScale;
    let invScale = select(0.0, 1.0 / scale, scale > 0.0);
    var sum: f32 = 0.0;
    i = tid;
    loop {
        if (i >= dim) { break; }
        let s = x_buf[i] * invScale;
        sum = sum + s * s;
        i = i + 256u;
    }
    smem[tid] = sum;
    workgroupBarrier();
    off = 128u;
    loop {
        if (off == 0u) { break; }
        if (tid < off) { smem[tid] = smem[tid] + smem[tid + off]; }
        workgroupBarrier();
        off = off >> 1u;
    }
    if (tid == 0u) {
        if (scale > 0.0) {
            let epsScaled = sqrt(eps) * invScale;
            sInvRms = invScale * inverseSqrt(smem[0] / f32(dim) + epsScaled * epsScaled);
        } else {
            sInvRms = inverseSqrt(0.0);
        }
    }
    workgroupBarrier();
    let invRms = sInvRms;
    i = tid;
    loop {
        if (i >= dim) { break; }
        y_buf[i] = x_buf[i] * invRms * w_buf[i];
        i = i + 256u;
    }
}
""";

    internal static readonly string SwiGluSource = ParamsDecl + """
@group(0) @binding(0) var<storage, read> gate_buf: array<f32>;
@group(0) @binding(1) var<storage, read> up_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> pm: Params;

@compute @workgroup_size(256)
fn swiglu_fp32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (i32(idx) >= pm.a) { return; }
    let g = gate_buf[idx];
    let sig = 1.0 / (1.0 + exp(-g));
    out_buf[idx] = g * sig * up_buf[idx];
}
""";

    internal static readonly string MoeWeightedAccumSource = ParamsDecl + """
@group(0) @binding(0) var<storage, read_write> dst_buf: array<f32>;
@group(0) @binding(1) var<storage, read> expert_buf: array<f32>;
@group(0) @binding(2) var<uniform> pm: Params;

@compute @workgroup_size(256)
fn moe_weighted_accum_fp32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (i32(idx) >= pm.b) { return; }
    dst_buf[idx] = dst_buf[idx] + bitcast<f32>(pm.a) * expert_buf[idx];
}
""";

    internal static string SourceFor(string kernelName) => kernelName switch
    {
        BlockRht128KernelName => BlockRht128Source,
        GemvLm4KernelName => GemvLm4Source,
        GemvLm4V4KernelName => GemvLm4V4Source,
        GemvLm3KernelName => GemvLm3Source,
        GemvLm2KernelName => GemvLm2Source,
        RmsNormKernelName => RmsNormSource,
        SwiGluKernelName => SwiGluSource,
        MoeAccumKernelName => MoeWeightedAccumSource,
        _ => throw new ArgumentOutOfRangeException(nameof(kernelName), kernelName, "Unknown WebGPU dequant-GEMV/MoE kernel.")
    };
}
#endif
