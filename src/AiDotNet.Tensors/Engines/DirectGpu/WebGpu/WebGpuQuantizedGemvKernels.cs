// Copyright (c) CrowdTrainer LLC. All rights reserved.
// WebGPU WGSL fused on-the-fly INT4/INT8 weight-only dequant-GEMV compute shaders
// for low-batch (M <= 4) serving decode. Uses standard array<u32> storage buffers
// and unpack2x16float / bitcast<f32> with zero optional WGSL extensions.
#if NET7_0_OR_GREATER

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

/// <summary>
/// WebGPU WGSL compute shaders for fused on-the-fly INT8 and INT4 weight-only dequant-GEMV
/// (<c>W8A32</c> / <c>W4A32</c>) optimized for low-batch (<c>M &lt;= 4</c>) serving decode.
/// </summary>
internal static class WebGpuQuantizedGemvKernels
{
    public static string[] GetKernelNames() => new[]
    {
        "webgpu_gemv_w8a32_per_row",
        "webgpu_gemv_w8a32_group",
        "webgpu_gemv_w4a32_group",
        "webgpu_gemv_w8a32_nn",
        "webgpu_gemv_w4a32_nn"
    };

    public const string GemvW8A32PerRowSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read> S: array<u32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

struct Params {
    M: u32,
    N: u32,
    K: u32,
    scalesAreFp16: u32,
    alpha: f32,
    beta: f32,
    pad0: u32,
    pad1: u32,
}
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> sRed: array<f32, 128>;

fn load_i8(byteIdx: u32) -> f32 {
    let word = W[byteIdx >> 2u];
    let b = (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
    let v = select(i32(b), i32(b) - 256, b >= 128u);
    return f32(v);
}

fn load_scale(idx: u32) -> f32 {
    if (p.scalesAreFp16 != 0u) {
        let word = S[idx >> 1u];
        let unpacked = unpack2x16float(word);
        return select(unpacked.x, unpacked.y, (idx & 1u) != 0u);
    }
    return bitcast<f32>(S[idx]);
}

@compute @workgroup_size(128)
fn webgpu_gemv_w8a32_per_row(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>)
{
    let tid = lid.x;
    let sg = tid >> 5u;
    let lane = tid & 31u;
    let n = wid.x * 4u + sg;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if (n < p.N) {
        let wBase = n * p.K;
        for (var k: u32 = lane; k < p.K; k = k + 32u) {
            let wv = load_i8(wBase + k);
            acc0 = fma(A[k], wv, acc0);
            if (p.M > 1u) { acc1 = fma(A[p.K + k], wv, acc1); }
            if (p.M > 2u) { acc2 = fma(A[2u * p.K + k], wv, acc2); }
            if (p.M > 3u) { acc3 = fma(A[3u * p.K + k], wv, acc3); }
        }
    }

    let rowScale = select(0.0, p.alpha * load_scale(n), n < p.N);
    let baseIdx = sg * 32u;

    sRed[baseIdx + lane] = acc0;
    workgroupBarrier();
    for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
        if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
        workgroupBarrier();
    }
    if (lane == 0u && n < p.N) {
        let s0 = sRed[baseIdx];
        if (p.beta == 0.0) { C[n] = rowScale * s0; } else { C[n] = fma(rowScale, s0, p.beta * C[n]); }
    }

    if (p.M > 1u) {
        sRed[baseIdx + lane] = acc1;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
            workgroupBarrier();
        }
        if (lane == 0u && n < p.N) {
            let idx = p.N + n;
            let s1 = sRed[baseIdx];
            if (p.beta == 0.0) { C[idx] = rowScale * s1; } else { C[idx] = fma(rowScale, s1, p.beta * C[idx]); }
        }
    }

    if (p.M > 2u) {
        sRed[baseIdx + lane] = acc2;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
            workgroupBarrier();
        }
        if (lane == 0u && n < p.N) {
            let idx = 2u * p.N + n;
            let s2 = sRed[baseIdx];
            if (p.beta == 0.0) { C[idx] = rowScale * s2; } else { C[idx] = fma(rowScale, s2, p.beta * C[idx]); }
        }
    }

    if (p.M > 3u) {
        sRed[baseIdx + lane] = acc3;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
            workgroupBarrier();
        }
        if (lane == 0u && n < p.N) {
            let idx = 3u * p.N + n;
            let s3 = sRed[baseIdx];
            if (p.beta == 0.0) { C[idx] = rowScale * s3; } else { C[idx] = fma(rowScale, s3, p.beta * C[idx]); }
        }
    }
}
";

    public const string GemvW8A32GroupSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read> S: array<u32>;
@group(0) @binding(3) var<storage, read> Z: array<u32>;
@group(0) @binding(4) var<storage, read_write> C: array<f32>;

struct Params {
    M: u32,
    N: u32,
    K: u32,
    groupSize: u32,
    hasZeroPoints: u32,
    scalesAreFp16: u32,
    alpha: f32,
    beta: f32,
}
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> sRed: array<f32, 128>;

fn load_i8(byteIdx: u32) -> f32 {
    let word = W[byteIdx >> 2u];
    let b = (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
    let v = select(i32(b), i32(b) - 256, b >= 128u);
    return f32(v);
}

fn load_s(idx: u32) -> f32 {
    if (p.scalesAreFp16 != 0u) {
        let word = S[idx >> 1u];
        let unpacked = unpack2x16float(word);
        return select(unpacked.x, unpacked.y, (idx & 1u) != 0u);
    }
    return bitcast<f32>(S[idx]);
}

fn load_z(idx: u32) -> f32 {
    if (p.scalesAreFp16 != 0u) {
        let word = Z[idx >> 1u];
        let unpacked = unpack2x16float(word);
        return select(unpacked.x, unpacked.y, (idx & 1u) != 0u);
    }
    return bitcast<f32>(Z[idx]);
}

@compute @workgroup_size(128)
fn webgpu_gemv_w8a32_group(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>)
{
    let tid = lid.x;
    let sg = tid >> 5u;
    let lane = tid & 31u;
    let n = wid.x * 4u + sg;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if (n < p.N && p.K > 0u && p.groupSize > 0u) {
        let groupsPerRow = 1u + (p.K - 1u) / p.groupSize;
        let scaleRowBase = n * groupsPerRow;
        let wBase = n * p.K;
        for (var k: u32 = lane; k < p.K; k = k + 32u) {
            let sIdx = scaleRowBase + (k / p.groupSize);
            let sc = load_s(sIdx);
            let zp = select(0.0, load_z(sIdx), p.hasZeroPoints != 0u);
            let wv = (load_i8(wBase + k) - zp) * sc;
            acc0 = fma(A[k], wv, acc0);
            if (p.M > 1u) { acc1 = fma(A[p.K + k], wv, acc1); }
            if (p.M > 2u) { acc2 = fma(A[2u * p.K + k], wv, acc2); }
            if (p.M > 3u) { acc3 = fma(A[3u * p.K + k], wv, acc3); }
        }
    }

    let baseIdx = sg * 32u;
    sRed[baseIdx + lane] = acc0;
    workgroupBarrier();
    for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
        if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
        workgroupBarrier();
    }
    if (lane == 0u && n < p.N) {
        let s0 = sRed[baseIdx];
        if (p.beta == 0.0) { C[n] = p.alpha * s0; } else { C[n] = fma(p.alpha, s0, p.beta * C[n]); }
    }

    if (p.M > 1u) {
        sRed[baseIdx + lane] = acc1;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
            workgroupBarrier();
        }
        if (lane == 0u && n < p.N) {
            let idx = p.N + n;
            let s1 = sRed[baseIdx];
            if (p.beta == 0.0) { C[idx] = p.alpha * s1; } else { C[idx] = fma(p.alpha, s1, p.beta * C[idx]); }
        }
    }

    if (p.M > 2u) {
        sRed[baseIdx + lane] = acc2;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
            workgroupBarrier();
        }
        if (lane == 0u && n < p.N) {
            let idx = 2u * p.N + n;
            let s2 = sRed[baseIdx];
            if (p.beta == 0.0) { C[idx] = p.alpha * s2; } else { C[idx] = fma(p.alpha, s2, p.beta * C[idx]); }
        }
    }

    if (p.M > 3u) {
        sRed[baseIdx + lane] = acc3;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
            workgroupBarrier();
        }
        if (lane == 0u && n < p.N) {
            let idx = 3u * p.N + n;
            let s3 = sRed[baseIdx];
            if (p.beta == 0.0) { C[idx] = p.alpha * s3; } else { C[idx] = fma(p.alpha, s3, p.beta * C[idx]); }
        }
    }
}
";

    public const string GemvW4A32GroupSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read> S: array<u32>;
@group(0) @binding(3) var<storage, read> Z: array<u32>;
@group(0) @binding(4) var<storage, read_write> C: array<f32>;

struct Params {
    M: u32,
    N: u32,
    K: u32,
    groupSize: u32,
    isSigned: u32,
    hasZeroPoints: u32,
    scalesAreFp16: u32,
    alpha: f32,
    beta: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> sRed: array<f32, 128>;

fn load_u8(byteIdx: u32) -> u32 {
    let word = W[byteIdx >> 2u];
    return (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
}

fn load_s(idx: u32) -> f32 {
    if (p.scalesAreFp16 != 0u) {
        let word = S[idx >> 1u];
        let unpacked = unpack2x16float(word);
        return select(unpacked.x, unpacked.y, (idx & 1u) != 0u);
    }
    return bitcast<f32>(S[idx]);
}

fn load_z(idx: u32) -> f32 {
    if (p.scalesAreFp16 != 0u) {
        let word = Z[idx >> 1u];
        let unpacked = unpack2x16float(word);
        return select(unpacked.x, unpacked.y, (idx & 1u) != 0u);
    }
    return bitcast<f32>(Z[idx]);
}

@compute @workgroup_size(128)
fn webgpu_gemv_w4a32_group(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>)
{
    let tid = lid.x;
    let sg = tid >> 5u;
    let lane = tid & 31u;
    let n = wid.x * 4u + sg;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if (n < p.N && p.K > 0u && p.groupSize > 0u) {
        let groupsPerRow = 1u + (p.K - 1u) / p.groupSize;
        let scaleRowBase = n * groupsPerRow;
        let packedRowBytes = (p.K + 1u) >> 1u;
        let wByteBase = n * packedRowBytes;
        for (var k: u32 = lane; k < p.K; k = k + 32u) {
            let b = load_u8(wByteBase + (k >> 1u));
            let nib = select(b & 0xFu, (b >> 4u) & 0xFu, (k & 1u) != 0u);
            let qf = select(f32(nib), f32(i32(nib & 7u) - i32(nib & 8u)), p.isSigned != 0u);
            let sIdx = scaleRowBase + (k / p.groupSize);
            let sc = load_s(sIdx);
            let zp = select(0.0, load_z(sIdx), p.hasZeroPoints != 0u);
            let wv = (qf - zp) * sc;
            acc0 = fma(A[k], wv, acc0);
            if (p.M > 1u) { acc1 = fma(A[p.K + k], wv, acc1); }
            if (p.M > 2u) { acc2 = fma(A[2u * p.K + k], wv, acc2); }
            if (p.M > 3u) { acc3 = fma(A[3u * p.K + k], wv, acc3); }
        }
    }

    let baseIdx = sg * 32u;
    sRed[baseIdx + lane] = acc0;
    workgroupBarrier();
    for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
        if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
        workgroupBarrier();
    }
    if (lane == 0u && n < p.N) {
        let s0 = sRed[baseIdx];
        if (p.beta == 0.0) { C[n] = p.alpha * s0; } else { C[n] = fma(p.alpha, s0, p.beta * C[n]); }
    }

    if (p.M > 1u) {
        sRed[baseIdx + lane] = acc1;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
            workgroupBarrier();
        }
        if (lane == 0u && n < p.N) {
            let idx = p.N + n;
            let s1 = sRed[baseIdx];
            if (p.beta == 0.0) { C[idx] = p.alpha * s1; } else { C[idx] = fma(p.alpha, s1, p.beta * C[idx]); }
        }
    }

    if (p.M > 2u) {
        sRed[baseIdx + lane] = acc2;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
            workgroupBarrier();
        }
        if (lane == 0u && n < p.N) {
            let idx = 2u * p.N + n;
            let s2 = sRed[baseIdx];
            if (p.beta == 0.0) { C[idx] = p.alpha * s2; } else { C[idx] = fma(p.alpha, s2, p.beta * C[idx]); }
        }
    }

    if (p.M > 3u) {
        sRed[baseIdx + lane] = acc3;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) { sRed[baseIdx + lane] = sRed[baseIdx + lane] + sRed[baseIdx + lane + off]; }
            workgroupBarrier();
        }
        if (lane == 0u && n < p.N) {
            let idx = 3u * p.N + n;
            let s3 = sRed[baseIdx];
            if (p.beta == 0.0) { C[idx] = p.alpha * s3; } else { C[idx] = fma(p.alpha, s3, p.beta * C[idx]); }
        }
    }
}
";

    public const string GemvW8A32NnSource = @"
@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> outbuf: array<f32>;

struct Params {
    M: u32,
    K: u32,
    N: u32,
    groupSize: u32,
    scaleCount: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> smem: array<f32, 256>;

fn load_i8(byteIdx: u32) -> f32 {
    let word = W[byteIdx >> 2u];
    let b = (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
    let v = select(i32(b), i32(b) - 256, b >= 128u);
    return f32(v);
}

@compute @workgroup_size(256)
fn webgpu_gemv_w8a32_nn(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>)
{
    let tid = lid.x;
    let tx = tid & 31u;
    let ty = tid >> 5u;
    let j = wid.x * 32u + tx;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if (j < p.N) {
        if (p.scaleCount == 1u) {
            for (var k: u32 = ty; k < p.K; k = k + 8u) {
                let wv = load_i8(k * p.N + j);
                acc0 = fma(act[k], wv, acc0);
                if (p.M > 1u) { acc1 = fma(act[p.K + k], wv, acc1); }
                if (p.M > 2u) { acc2 = fma(act[2u * p.K + k], wv, acc2); }
                if (p.M > 3u) { acc3 = fma(act[3u * p.K + k], wv, acc3); }
            }
        } else {
            for (var k: u32 = ty; k < p.K; k = k + 8u) {
                let flat = k * p.N + j;
                let wv = load_i8(flat) * scales[flat / p.groupSize];
                acc0 = fma(act[k], wv, acc0);
                if (p.M > 1u) { acc1 = fma(act[p.K + k], wv, acc1); }
                if (p.M > 2u) { acc2 = fma(act[2u * p.K + k], wv, acc2); }
                if (p.M > 3u) { acc3 = fma(act[3u * p.K + k], wv, acc3); }
            }
        }
    }

    let outScale = select(1.0, scales[0], p.scaleCount == 1u);

    smem[ty * 32u + tx] = acc0;
    workgroupBarrier();
    if (ty == 0u && j < p.N) {
        let sum0 = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                 + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
        outbuf[j] = sum0 * outScale;
    }

    if (p.M > 1u) {
        workgroupBarrier();
        smem[ty * 32u + tx] = acc1;
        workgroupBarrier();
        if (ty == 0u && j < p.N) {
            let sum1 = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                     + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
            outbuf[p.N + j] = sum1 * outScale;
        }
    }

    if (p.M > 2u) {
        workgroupBarrier();
        smem[ty * 32u + tx] = acc2;
        workgroupBarrier();
        if (ty == 0u && j < p.N) {
            let sum2 = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                     + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
            outbuf[2u * p.N + j] = sum2 * outScale;
        }
    }

    if (p.M > 3u) {
        workgroupBarrier();
        smem[ty * 32u + tx] = acc3;
        workgroupBarrier();
        if (ty == 0u && j < p.N) {
            let sum3 = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                     + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
            outbuf[3u * p.N + j] = sum3 * outScale;
        }
    }
}
";

    public const string GemvW4A32NnSource = @"
@group(0) @binding(0) var<storage, read> act: array<f32>;
@group(0) @binding(1) var<storage, read> W: array<u32>;
@group(0) @binding(2) var<storage, read> scales: array<f32>;
@group(0) @binding(3) var<storage, read_write> outbuf: array<f32>;

struct Params {
    M: u32,
    K: u32,
    N: u32,
    groupSize: u32,
    scaleCount: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> smem: array<f32, 256>;

fn load_u8(byteIdx: u32) -> u32 {
    let word = W[byteIdx >> 2u];
    return (word >> ((byteIdx & 3u) << 3u)) & 0xFFu;
}

@compute @workgroup_size(256)
fn webgpu_gemv_w4a32_nn(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>)
{
    let tid = lid.x;
    let tx = tid & 31u;
    let ty = tid >> 5u;
    let j = wid.x * 32u + tx;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    if (j < p.N) {
        if (p.scaleCount == 1u) {
            for (var k: u32 = ty; k < p.K; k = k + 8u) {
                let flat = k * p.N + j;
                let b = load_u8(flat >> 1u);
                let nib = select(b & 0xFu, (b >> 4u) & 0xFu, (flat & 1u) != 0u);
                let wv = f32(i32(nib & 7u) - i32(nib & 8u));
                acc0 = fma(act[k], wv, acc0);
                if (p.M > 1u) { acc1 = fma(act[p.K + k], wv, acc1); }
                if (p.M > 2u) { acc2 = fma(act[2u * p.K + k], wv, acc2); }
                if (p.M > 3u) { acc3 = fma(act[3u * p.K + k], wv, acc3); }
            }
        } else {
            for (var k: u32 = ty; k < p.K; k = k + 8u) {
                let flat = k * p.N + j;
                let b = load_u8(flat >> 1u);
                let nib = select(b & 0xFu, (b >> 4u) & 0xFu, (flat & 1u) != 0u);
                let wv = f32(i32(nib & 7u) - i32(nib & 8u)) * scales[flat / p.groupSize];
                acc0 = fma(act[k], wv, acc0);
                if (p.M > 1u) { acc1 = fma(act[p.K + k], wv, acc1); }
                if (p.M > 2u) { acc2 = fma(act[2u * p.K + k], wv, acc2); }
                if (p.M > 3u) { acc3 = fma(act[3u * p.K + k], wv, acc3); }
            }
        }
    }

    let outScale = select(1.0, scales[0], p.scaleCount == 1u);

    smem[ty * 32u + tx] = acc0;
    workgroupBarrier();
    if (ty == 0u && j < p.N) {
        let sum0 = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                 + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
        outbuf[j] = sum0 * outScale;
    }

    if (p.M > 1u) {
        workgroupBarrier();
        smem[ty * 32u + tx] = acc1;
        workgroupBarrier();
        if (ty == 0u && j < p.N) {
            let sum1 = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                     + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
            outbuf[p.N + j] = sum1 * outScale;
        }
    }

    if (p.M > 2u) {
        workgroupBarrier();
        smem[ty * 32u + tx] = acc2;
        workgroupBarrier();
        if (ty == 0u && j < p.N) {
            let sum2 = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                     + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
            outbuf[2u * p.N + j] = sum2 * outScale;
        }
    }

    if (p.M > 3u) {
        workgroupBarrier();
        smem[ty * 32u + tx] = acc3;
        workgroupBarrier();
        if (ty == 0u && j < p.N) {
            let sum3 = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                     + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
            outbuf[3u * p.N + j] = sum3 * outScale;
        }
    }
}
";
}
#endif
