#if NET7_0_OR_GREATER
// Copyright (c) CrowdTrainer LLC. All rights reserved.
// WGSL compute shaders for INT4 group dequantization, OCP FP8 E4M3FN 2D block-scaled
// dequantization (including subnormals), and causal depthwise Conv1D + SiLU.
// Uses portable u32 word loads and 16-byte uniform Params struct (4 i32 words).

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

internal static class WebGpuQuantDequantKernels
{
    public const int GroupSize = 256;
    public const int UniformWords = 4;

    internal const string DequantInt4KernelName = "dequant_int4_to_fp32";
    internal const string DequantFp8E4M3Scaled2DKernelName = "dequant_fp8_e4m3_scaled2d_to_fp32";
    internal const string CausalDepthwiseConv1dSiluKernelName = "causal_depthwise_conv1d_silu";

    internal static string[] GetKernelNames() => new[]
    {
        DequantInt4KernelName,
        DequantFp8E4M3Scaled2DKernelName,
        CausalDepthwiseConv1dSiluKernelName
    };

    private const string ParamsDecl = "struct Params { a: i32, b: i32, c: i32, d: i32, }";

    internal static readonly string DequantInt4Source = @"
@group(0) @binding(0) var<storage, read> w_packed: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(3) var<uniform> pm: Params;

@compute @workgroup_size(256)
fn dequant_int4_to_fp32(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let total = u32(pm.a);
    let gs = u32(pm.b);
    let stride = nwgv.x * 256u;
    var idx = gidv.x;
    loop {
        if (idx >= total) { break; }
        let byteIdx = idx >> 1u;
        let word = w_packed[byteIdx >> 2u];
        let packed = (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
        let nib = select(packed & 0xFu, (packed >> 4u) & 0xFu, (idx & 1u) != 0u);
        let q = i32(nib & 7u) - i32(nib & 8u);
        out_buf[idx] = f32(q) * scales[idx / gs];
        idx = idx + stride;
    }
}
";

    internal static readonly string DequantFp8E4M3Scaled2DSource = @"
@group(0) @binding(0) var<storage, read> w_fp8: array<u32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(3) var<uniform> pm: Params;

fn decode_ocp_fp8_e4m3_exact(r: u32) -> f32 {
    let mag = r & 0x7Fu;
    let sign = (r >> 7u) & 1u;
    if (mag == 0x7Fu) { return bitcast<f32>(select(0u, 0x7FC00000u, mag == 0x7Fu)); }
    if (mag == 0u) { return bitcast<f32>(sign << 31u); }
    let exp4 = (r >> 3u) & 0xFu;
    let m3 = r & 0x7u;
    if (exp4 == 0u) {
        let val = f32(m3) * 0.001953125f;
        return select(-val, val, sign == 0u);
    }
    let exp32 = exp4 - 7u + 127u;
    let bits = (sign << 31u) | ((exp32 & 0xFFu) << 23u) | (m3 << 20u);
    return bitcast<f32>(bits);
}

@compute @workgroup_size(256)
fn dequant_fp8_e4m3_scaled2d_to_fp32(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let rows = u32(pm.a);
    let cols = u32(pm.b);
    let br = u32(pm.c);
    let bc = u32(pm.d);
    let total = rows * cols;
    let scaleCols = 1u + (cols - 1u) / bc;
    let stride = nwgv.x * 256u;
    var idx = gidv.x;
    loop {
        if (idx >= total) { break; }
        let r = idx / cols;
        let c = idx - r * cols;
        let word = w_fp8[idx >> 2u];
        let raw = (word >> ((idx & 3u) << 3u)) & 0xFFu;
        let sr = r / br;
        let sc = c / bc;
        out_buf[idx] = decode_ocp_fp8_e4m3_exact(raw) * scales[sr * scaleCols + sc];
        idx = idx + stride;
    }
}
";

    internal static readonly string CausalDepthwiseConv1dSiluSource = @"
@group(0) @binding(0) var<storage, read> in_buf: array<f32>;
@group(0) @binding(1) var<storage, read> w_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
" + ParamsDecl + @"
@group(0) @binding(3) var<uniform> pm: Params;

@compute @workgroup_size(256)
fn causal_depthwise_conv1d_silu(
    @builtin(global_invocation_id) gidv: vec3<u32>,
    @builtin(num_workgroups) nwgv: vec3<u32>) {
    let batch = u32(pm.a);
    let seqLen = u32(pm.b);
    let channels = u32(pm.c);
    let kernelSize = pm.d;
    let total = batch * seqLen * channels;
    let stride = nwgv.x * 256u;
    var idx = gidv.x;
    loop {
        if (idx >= total) { break; }
        let c = idx % channels;
        let bt = idx / channels;
        let t = i32(bt % seqLen);
        let bBase = (bt / seqLen) * seqLen;
        let wBase = c * u32(kernelSize);
        var acc: f32 = 0.0f;
        var k: i32 = 0;
        loop {
            if (k >= kernelSize) { break; }
            let srcT = t - (kernelSize - 1 - k);
            if (srcT >= 0) {
                acc = acc + in_buf[(bBase + u32(srcT)) * channels + c] * w_buf[wBase + u32(k)];
            }
            k = k + 1;
        }
        if (acc >= 0.0f) {
            out_buf[idx] = acc / (1.0f + exp(-acc));
        } else {
            let e = exp(acc);
            out_buf[idx] = acc * e / (1.0f + e);
        }
        idx = idx + stride;
    }
}
";

    internal static string SourceFor(string name) => name switch
    {
        DequantInt4KernelName => DequantInt4Source,
        DequantFp8E4M3Scaled2DKernelName => DequantFp8E4M3Scaled2DSource,
        CausalDepthwiseConv1dSiluKernelName => CausalDepthwiseConv1dSiluSource,
        _ => throw new ArgumentOutOfRangeException(nameof(name), $"Unknown WebGPU quant/dequant kernel: {name}")
    };
}
#endif
