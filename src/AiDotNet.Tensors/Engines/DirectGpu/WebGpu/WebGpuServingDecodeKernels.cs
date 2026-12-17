// Copyright (c) CrowdTrainer LLC. All rights reserved.
// WebGPU WGSL compute shaders for low-batch (M <= 4, S_q == 1) serving decode:
//   - Workgroup-specialized FP32 GEMV (NT and NN layouts)
//   - Fused S_q == 1 Flash-Decoding GQA/MHA online-softmax attention
//   - In-place GPU KV-cache slice scatter (K and V in one launch)
//   - Fused Residual-Add + RMSNorm (single launch, supports in-place residual update)
//   - Vectorized SwiGLU decode (interleaved and split gate/up forms)
#if NET7_0_OR_GREATER

namespace AiDotNet.Tensors.Engines.DirectGpu.WebGpu;

/// <summary>
/// WebGPU WGSL compute shaders optimized for autoregressive serving decode (<c>M &lt;= 4</c>, <c>S_q == 1</c>).
/// </summary>
internal static class WebGpuServingDecodeKernels
{
    public static string[] GetKernelNames() => new[]
    {
        "webgpu_gemv_m1_nt",
        "webgpu_gemv_m1_nn",
        "webgpu_flash_decode_gqa",
        "webgpu_kv_cache_scatter_pair",
        "webgpu_fused_residual_rmsnorm",
        "webgpu_swiglu_decode_vec4",
        "webgpu_swiglu_split_decode"
    };

    public const string GemvM1NtSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct GemvParams {
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    beta: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(3) var<uniform> p: GemvParams;

var<workgroup> sRed: array<f32, 128>;

@compute @workgroup_size(128)
fn webgpu_gemv_m1_nt(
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
        let bBase = n * p.K;
        for (var k: u32 = lane; k < p.K; k = k + 32u) {
            let bv = B[bBase + k];
            acc0 = fma(A[k], bv, acc0);
            if (p.M > 1u) { acc1 = fma(A[p.K + k], bv, acc1); }
            if (p.M > 2u) { acc2 = fma(A[2u * p.K + k], bv, acc2); }
            if (p.M > 3u) { acc3 = fma(A[3u * p.K + k], bv, acc3); }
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

    public const string GemvM1NnSource = @"
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;

struct GemvParams {
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    beta: f32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(3) var<uniform> p: GemvParams;

var<workgroup> smem: array<f32, 256>;

@compute @workgroup_size(256)
fn webgpu_gemv_m1_nn(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>)
{
    let tid = lid.x;
    let tx = tid & 31u;
    let ty = tid >> 5u;
    let n = wid.x * 32u + tx;

    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;

    if (n < p.N) {
        for (var k: u32 = ty; k < p.K; k = k + 8u) {
            let bv = B[k * p.N + n];
            acc0 = fma(A[k], bv, acc0);
            if (p.M > 1u) { acc1 = fma(A[p.K + k], bv, acc1); }
            if (p.M > 2u) { acc2 = fma(A[2u * p.K + k], bv, acc2); }
            if (p.M > 3u) { acc3 = fma(A[3u * p.K + k], bv, acc3); }
        }
    }

    smem[ty * 32u + tx] = acc0;
    workgroupBarrier();
    if (ty == 0u && n < p.N) {
        let sum = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
        if (p.beta == 0.0) { C[n] = p.alpha * sum; } else { C[n] = fma(p.alpha, sum, p.beta * C[n]); }
    }

    if (p.M > 1u) {
        workgroupBarrier();
        smem[ty * 32u + tx] = acc1;
        workgroupBarrier();
        if (ty == 0u && n < p.N) {
            let sum = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                    + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
            let idx = p.N + n;
            if (p.beta == 0.0) { C[idx] = p.alpha * sum; } else { C[idx] = fma(p.alpha, sum, p.beta * C[idx]); }
        }
    }

    if (p.M > 2u) {
        workgroupBarrier();
        smem[ty * 32u + tx] = acc2;
        workgroupBarrier();
        if (ty == 0u && n < p.N) {
            let sum = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                    + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
            let idx = 2u * p.N + n;
            if (p.beta == 0.0) { C[idx] = p.alpha * sum; } else { C[idx] = fma(p.alpha, sum, p.beta * C[idx]); }
        }
    }

    if (p.M > 3u) {
        workgroupBarrier();
        smem[ty * 32u + tx] = acc3;
        workgroupBarrier();
        if (ty == 0u && n < p.N) {
            let sum = smem[tx] + smem[32u + tx] + smem[64u + tx] + smem[96u + tx]
                    + smem[128u + tx] + smem[160u + tx] + smem[192u + tx] + smem[224u + tx];
            let idx = 3u * p.N + n;
            if (p.beta == 0.0) { C[idx] = p.alpha * sum; } else { C[idx] = fma(p.alpha, sum, p.beta * C[idx]); }
        }
    }
}
";

    public const string FlashDecodeGqaSource = @"
@group(0) @binding(0) var<storage, read> Q: array<f32>;
@group(0) @binding(1) var<storage, read> K: array<f32>;
@group(0) @binding(2) var<storage, read> V: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;

struct FlashDecodeParams {
    batch: u32,
    numHeads: u32,
    numKVHeads: u32,
    seqK: u32,
    headDim: u32,
    scale: f32,
    softcap: f32,
    pad0: u32,
}
@group(0) @binding(4) var<uniform> p: FlashDecodeParams;

var<workgroup> sDot: array<f32, 256>;
var<workgroup> sM: array<f32, 8>;
var<workgroup> sL: array<f32, 8>;
var<workgroup> sAcc: array<f32, 2048>;

@compute @workgroup_size(256)
fn webgpu_flash_decode_gqa(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>)
{
    let bh = wid.x;
    if (bh >= p.batch * p.numHeads) { return; }

    let b = bh / p.numHeads;
    let qHead = bh % p.numHeads;
    let headsPerKv = p.numHeads / p.numKVHeads;
    let kvHead = qHead / headsPerKv;

    let tid = lid.x;
    let warpId = tid >> 5u;
    let lane = tid & 31u;

    let qBase = bh * p.headDim;
    let kvBase = (b * p.numKVHeads + kvHead) * p.seqK * p.headDim;

    var qReg: array<f32, 8>;
    var accReg: array<f32, 8>;
    let numElems = (p.headDim + 31u) >> 5u;

    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        let d = lane + (i << 5u);
        if (d < p.headDim) { qReg[i] = Q[qBase + d]; } else { qReg[i] = 0.0; }
        accReg[i] = 0.0;
    }

    var m: f32 = -3.402823466e38;
    var l: f32 = 0.0;
    var hasVal: bool = false;

    let maxSteps = (p.seqK + 7u) >> 3u;
    let dotBase = warpId * 32u;
    for (var step: u32 = 0u; step < maxSteps; step = step + 1u) {
        let t = step * 8u + warpId;
        var dot: f32 = 0.0;
        if (t < p.seqK) {
            let kRow = kvBase + t * p.headDim;
            for (var i: u32 = 0u; i < numElems; i = i + 1u) {
                let d = lane + (i << 5u);
                if (d < p.headDim) {
                    dot = fma(qReg[i], K[kRow + d], dot);
                }
            }
        }
        sDot[dotBase + lane] = dot;
        workgroupBarrier();
        for (var off: u32 = 16u; off > 0u; off = off >> 1u) {
            if (lane < off) { sDot[dotBase + lane] = sDot[dotBase + lane] + sDot[dotBase + lane + off]; }
            workgroupBarrier();
        }
        if (t < p.seqK) {
            var logit = sDot[dotBase] * p.scale;
            if (p.softcap > 0.0) {
                logit = p.softcap * tanh(logit / p.softcap);
            }
            let newM = select(logit, max(m, logit), hasVal);
            let corr = select(0.0, exp(m - newM), hasVal);
            let pr = exp(logit - newM);
            let newL = l * corr + pr;
            let prevScale = select(0.0, (l * corr) / newL, newL > 0.0);
            let currScale = select(0.0, pr / newL, newL > 0.0);
            l = newL;
            m = newM;
            hasVal = true;

            let vRow = kvBase + t * p.headDim;
            for (var i: u32 = 0u; i < numElems; i = i + 1u) {
                let d = lane + (i << 5u);
                if (d < p.headDim) {
                    accReg[i] = fma(accReg[i], prevScale, currScale * V[vRow + d]);
                }
            }
        }
        workgroupBarrier();
    }

    if (lane == 0u) {
        sM[warpId] = m;
        sL[warpId] = l;
    }
    let accBase = warpId * 256u;
    for (var i: u32 = 0u; i < numElems; i = i + 1u) {
        let d = lane + (i << 5u);
        if (d < p.headDim) {
            sAcc[accBase + d] = accReg[i];
        }
    }
    workgroupBarrier();

    if (warpId == 0u) {
        var globalM: f32 = -3.402823466e38;
        var anyValid: bool = false;
        for (var w: u32 = 0u; w < 8u; w = w + 1u) {
            if (sL[w] > 0.0) {
                globalM = select(sM[w], max(globalM, sM[w]), anyValid);
                anyValid = true;
            }
        }
        var weights: array<f32, 8>;
        var globalL: f32 = 0.0;
        for (var w: u32 = 0u; w < 8u; w = w + 1u) {
            let lw = sL[w];
            if (lw > 0.0) {
                let pw = lw * exp(sM[w] - globalM);
                weights[w] = pw;
                globalL = globalL + pw;
            } else {
                weights[w] = 0.0;
            }
        }
        let invL = select(0.0, 1.0 / globalL, globalL > 0.0);
        for (var w: u32 = 0u; w < 8u; w = w + 1u) {
            weights[w] = weights[w] * invL;
        }
        for (var i: u32 = 0u; i < numElems; i = i + 1u) {
            let d = lane + (i << 5u);
            if (d < p.headDim) {
                var sum: f32 = 0.0;
                for (var w: u32 = 0u; w < 8u; w = w + 1u) {
                    if (weights[w] != 0.0) {
                        sum = fma(sAcc[w * 256u + d], weights[w], sum);
                    }
                }
                O[qBase + d] = sum;
            }
        }
    }
}
";

    public const string KvCacheScatterPairSource = @"
@group(0) @binding(0) var<storage, read> kNew: array<f32>;
@group(0) @binding(1) var<storage, read> vNew: array<f32>;
@group(0) @binding(2) var<storage, read_write> kCache: array<f32>;
@group(0) @binding(3) var<storage, read_write> vCache: array<f32>;

struct ScatterParams {
    batch: u32,
    numKVHeads: u32,
    maxSeqLen: u32,
    seqNew: u32,
    headDim: u32,
    pos: u32,
    pad0: u32,
    pad1: u32,
}
@group(0) @binding(4) var<uniform> p: ScatterParams;

@compute @workgroup_size(256)
fn webgpu_kv_cache_scatter_pair(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = p.batch * p.numKVHeads * p.seqNew * p.headDim;
    let idx = gid.x;
    if (idx >= total) { return; }

    let d = idx % p.headDim;
    let rem = idx / p.headDim;
    let s = rem % p.seqNew;
    let bh = rem / p.seqNew;

    let dst = (bh * p.maxSeqLen + (p.pos + s)) * p.headDim + d;
    kCache[dst] = kNew[idx];
    vCache[dst] = vNew[idx];
}
";

    public const string FusedResidualRmsNormSource = @"
@group(0) @binding(0) var<storage, read> residual: array<f32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> gamma: array<f32>;
@group(0) @binding(3) var<storage, read_write> residualOut: array<f32>;
@group(0) @binding(4) var<storage, read_write> normOut: array<f32>;
@group(0) @binding(5) var<storage, read_write> saveRms: array<f32>;

struct RmsParams {
    hasSaveRms: u32,
    batchSize: u32,
    normalizedSize: u32,
    epsilon: f32,
}
@group(0) @binding(6) var<uniform> p: RmsParams;

var<workgroup> sSq: array<f32, 256>;

@compute @workgroup_size(256)
fn webgpu_fused_residual_rmsnorm(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>)
{
    let row = wid.x;
    if (row >= p.batchSize) { return; }

    let tid = lid.x;
    let rowOffset = row * p.normalizedSize;

    var localSq: f32 = 0.0;
    for (var i: u32 = tid; i < p.normalizedSize; i = i + 256u) {
        let sum = residual[rowOffset + i] + x[rowOffset + i];
        residualOut[rowOffset + i] = sum;
        localSq = fma(sum, sum, localSq);
    }

    sSq[tid] = localSq;
    workgroupBarrier();
    for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
        if (tid < off) { sSq[tid] = sSq[tid] + sSq[tid + off]; }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let rms = sqrt(sSq[0] / f32(p.normalizedSize) + p.epsilon);
        sSq[0] = 1.0 / rms;
        if (p.hasSaveRms != 0u) { saveRms[row] = rms; }
    }
    workgroupBarrier();

    let invRms = sSq[0];
    for (var i: u32 = tid; i < p.normalizedSize; i = i + 256u) {
        normOut[rowOffset + i] = residualOut[rowOffset + i] * invRms * gamma[i];
    }
}
";

    public const string SwiGluDecodeVec4Source = @"
@group(0) @binding(0) var<storage, read> input4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> output4: array<vec4<f32>>;

struct SwiGluParams {
    outerSize: u32,
    halfDim: u32,
    pad0: u32,
    pad1: u32,
}
@group(0) @binding(2) var<uniform> p: SwiGluParams;

fn sd_silu(g: f32) -> f32 {
    return g / (1.0 + exp(-g));
}

@compute @workgroup_size(256)
fn webgpu_swiglu_decode_vec4(@builtin(global_invocation_id) gid: vec3<u32>) {
    let halfDim4 = p.halfDim >> 2u;
    let total4 = p.outerSize * halfDim4;
    let idx4 = gid.x;
    if (idx4 >= total4) { return; }

    let outer = idx4 / halfDim4;
    let d4 = idx4 % halfDim4;
    let fullDim4 = halfDim4 << 1u;

    let val = input4[outer * fullDim4 + d4];
    let gate = input4[outer * fullDim4 + halfDim4 + d4];
    output4[idx4] = vec4<f32>(
        val.x * sd_silu(gate.x),
        val.y * sd_silu(gate.y),
        val.z * sd_silu(gate.z),
        val.w * sd_silu(gate.w));
}
";

    public const string SwiGluSplitDecodeSource = @"
@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> outBuf: array<f32>;

struct SplitParams {
    totalElements: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}
@group(0) @binding(3) var<uniform> p: SplitParams;

@compute @workgroup_size(256)
fn webgpu_swiglu_split_decode(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= p.totalElements) { return; }
    let g = gate[idx];
    outBuf[idx] = (g / (1.0 + exp(-g))) * up[idx];
}
";
}
#endif
