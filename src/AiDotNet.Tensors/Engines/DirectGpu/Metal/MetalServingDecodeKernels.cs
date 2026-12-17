// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Metal Shading Language (MSL) serving and autoregressive decode kernels for low-batch (M <= 4, S_q == 1) inference:
//   - SIMD-group-specialized FP32 GEMV (NT and NN layouts)
//   - Fused S_q == 1 Flash-Decoding GQA/MHA online-softmax attention with zero score materialization
//   - In-place GPU KV-cache slice scatter (K and V in one launch)
//   - Fused Residual-Add + RMSNorm (single launch, supports in-place residual update)
//   - Vectorized SwiGLU decode (interleaved and split gate/up forms)

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

/// <summary>
/// Metal Shading Language kernels optimized for autoregressive serving decode (<c>M &lt;= 4</c>, <c>S_q == 1</c>).
/// </summary>
internal static class MetalServingDecodeKernels
{
    public static string[] GetKernelNames() => new[]
    {
        "metal_gemv_m1_nt",
        "metal_gemv_m1_nn",
        "metal_flash_decode_gqa",
        "metal_kv_cache_scatter_pair",
        "metal_fused_residual_rmsnorm",
        "metal_swiglu_decode_vec4",
        "metal_swiglu_split_decode"
    };

    public static string GetSource() => @"
#include <metal_stdlib>
using namespace metal;

// ===========================================================================
// 1. Threadgroup-Specialized M <= 4 Decode GEMV (NT: C[M,N] = alpha * A[M,K] * B[N,K]^T + beta * C[M,N])
// 128 threads = 4 sub-groups of 32 lanes, 1 sub-group per output column n.
// ===========================================================================
kernel void metal_gemv_m1_nt(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant float& alpha [[buffer(6)]],
    constant float& beta [[buffer(7)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float sRed[4][32];
    const uint sg = tid >> 5;
    const uint lane = tid & 31u;
    const int n = int(gid) * 4 + int(sg);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (n < N) {
        const long bBase = long(n) * long(K);
        for (int k = int(lane); k < K; k += 32) {
            float bv = B[bBase + k];
            acc0 = fma(A[k], bv, acc0);
            if (M > 1) acc1 = fma(A[long(K) + k], bv, acc1);
            if (M > 2) acc2 = fma(A[long(2) * K + k], bv, acc2);
            if (M > 3) acc3 = fma(A[long(3) * K + k], bv, acc3);
        }
    }

    sRed[sg][lane] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = 16; off > 0; off >>= 1) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u && n < N) {
        float s0 = sRed[sg][0];
        C[n] = (beta == 0.0f) ? (alpha * s0) : fma(alpha, s0, beta * C[n]);
    }

    if (M > 1) {
        sRed[sg][lane] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(N) + n;
            float s1 = sRed[sg][0];
            C[idx] = (beta == 0.0f) ? (alpha * s1) : fma(alpha, s1, beta * C[idx]);
        }
    }

    if (M > 2) {
        sRed[sg][lane] = acc2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(2) * N + n;
            float s2 = sRed[sg][0];
            C[idx] = (beta == 0.0f) ? (alpha * s2) : fma(alpha, s2, beta * C[idx]);
        }
    }

    if (M > 3) {
        sRed[sg][lane] = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u && n < N) {
            long idx = long(3) * N + n;
            float s3 = sRed[sg][0];
            C[idx] = (beta == 0.0f) ? (alpha * s3) : fma(alpha, s3, beta * C[idx]);
        }
    }
}

// ===========================================================================
// 2. Threadgroup-Specialized M <= 4 Decode GEMV (NN: C[M,N] = alpha * A[M,K] * B[K,N] + beta * C[M,N])
// Threadgroup (32, 8) = 256 threads: 32 coalesced lanes along N, 8 groups splitting K.
// ===========================================================================
kernel void metal_gemv_m1_nn(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant int& M [[buffer(3)]],
    constant int& N [[buffer(4)]],
    constant int& K [[buffer(5)]],
    constant float& alpha [[buffer(6)]],
    constant float& beta [[buffer(7)]],
    uint2 lid [[thread_position_in_threadgroup]],
    uint2 gid [[threadgroup_position_in_grid]])
{
    threadgroup float smem[8][32];
    const uint tx = lid.x;
    const uint ty = lid.y;
    const int n = int(gid.x) * 32 + int(tx);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (n < N) {
        for (int k = int(ty); k < K; k += 8) {
            float bv = B[long(k) * long(N) + n];
            acc0 = fma(A[k], bv, acc0);
            if (M > 1) acc1 = fma(A[long(K) + k], bv, acc1);
            if (M > 2) acc2 = fma(A[long(2) * K + k], bv, acc2);
            if (M > 3) acc3 = fma(A[long(3) * K + k], bv, acc3);
        }
    }

    smem[ty][tx] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ty == 0u && n < N) {
        float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                  + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        C[n] = (beta == 0.0f) ? (alpha * sum) : fma(alpha, sum, beta * C[n]);
    }

    if (M > 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[ty][tx] = acc1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u && n < N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            long idx = long(N) + n;
            C[idx] = (beta == 0.0f) ? (alpha * sum) : fma(alpha, sum, beta * C[idx]);
        }
    }

    if (M > 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[ty][tx] = acc2;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u && n < N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            long idx = long(2) * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sum) : fma(alpha, sum, beta * C[idx]);
        }
    }

    if (M > 3) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[ty][tx] = acc3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ty == 0u && n < N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            long idx = long(3) * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sum) : fma(alpha, sum, beta * C[idx]);
        }
    }
}

// ===========================================================================
// 3. Fused S_q == 1 Flash-Decoding GQA/MHA Attention Kernel
// ===========================================================================
kernel void metal_flash_decode_gqa(
    device const float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant int& batch [[buffer(4)]],
    constant int& numHeads [[buffer(5)]],
    constant int& numKVHeads [[buffer(6)]],
    constant int& seqK [[buffer(7)]],
    constant int& headDim [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    constant float& softcap [[buffer(10)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float sDot[8][32];
    threadgroup float sM[8];
    threadgroup float sL[8];
    threadgroup float sAcc[8 * 256];

    const int bh = int(gid);
    if (bh >= batch * numHeads) return;

    const int b = bh / numHeads;
    const int qHead = bh % numHeads;
    const int headsPerKv = numHeads / numKVHeads;
    const int kvHead = qHead / headsPerKv;

    const uint warpId = tid >> 5;
    const uint lane = tid & 31u;

    const long qBase = long(bh) * long(headDim);
    const long kvBase = (long(b) * long(numKVHeads) + long(kvHead)) * long(seqK) * long(headDim);

    float qReg[8];
    float accReg[8];
    const int numElems = (headDim + 31) >> 5;

    for (int i = 0; i < 8; ++i) {
        int d = int(lane) + (i << 5);
        qReg[i] = (d < headDim) ? Q[qBase + d] : 0.0f;
        accReg[i] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    const int maxSteps = (seqK + 7) >> 3;
    for (int step = 0; step < maxSteps; ++step) {
        const int t = step * 8 + int(warpId);
        float dot = 0.0f;
        if (t < seqK) {
            const long kRow = kvBase + long(t) * long(headDim);
            for (int i = 0; i < numElems; ++i) {
                int d = int(lane) + (i << 5);
                if (d < headDim) {
                    dot = fma(qReg[i], K[kRow + d], dot);
                }
            }
        }
        sDot[warpId][lane] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint off = 16; off > 0; off >>= 1) {
            if (lane < off) sDot[warpId][lane] += sDot[warpId][lane + off];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t < seqK) {
            float fullDot = sDot[warpId][0];
            float logit = fullDot * scale;
            if (softcap > 0.0f) {
                logit = softcap * tanh(logit / softcap);
            }
            float newM = fmax(m, logit);
            float corr = (m == -INFINITY) ? 0.0f : exp(m - newM);
            float p = exp(logit - newM);
            float newL = l * corr + p;
            float prevScale = (newL > 0.0f) ? ((l * corr) / newL) : 0.0f;
            float currScale = (newL > 0.0f) ? (p / newL) : 0.0f;
            l = newL;
            m = newM;

            const long vRow = kvBase + long(t) * long(headDim);
            for (int i = 0; i < numElems; ++i) {
                int d = int(lane) + (i << 5);
                if (d < headDim) {
                    accReg[i] = fma(accReg[i], prevScale, currScale * V[vRow + d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        sM[warpId] = m;
        sL[warpId] = l;
    }
    const int accBase = int(warpId) * 256;
    for (int i = 0; i < numElems; ++i) {
        int d = int(lane) + (i << 5);
        if (d < headDim) {
            sAcc[accBase + d] = accReg[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (warpId == 0u) {
        float globalM = -INFINITY;
        for (int w = 0; w < 8; ++w) {
            if (sL[w] > 0.0f) {
                globalM = fmax(globalM, sM[w]);
            }
        }
        float weights[8];
        float globalL = 0.0f;
        for (int w = 0; w < 8; ++w) {
            float lw = sL[w];
            if (lw > 0.0f) {
                float pw = lw * exp(sM[w] - globalM);
                weights[w] = pw;
                globalL += pw;
            } else {
                weights[w] = 0.0f;
            }
        }
        float invL = (globalL > 0.0f) ? (1.0f / globalL) : 0.0f;
        for (int w = 0; w < 8; ++w) {
            weights[w] *= invL;
        }
        for (int i = 0; i < numElems; ++i) {
            int d = int(lane) + (i << 5);
            if (d < headDim) {
                float sum = 0.0f;
                for (int w = 0; w < 8; ++w) {
                    if (weights[w] != 0.0f) {
                        sum = fma(sAcc[w * 256 + d], weights[w], sum);
                    }
                }
                O[qBase + d] = sum;
            }
        }
    }
}

// ===========================================================================
// 4. Zero-Allocation In-Place GPU KV-Cache Slice Scatter (K and V in one launch)
// ===========================================================================
kernel void metal_kv_cache_scatter_pair(
    device const float* kNew [[buffer(0)]],
    device const float* vNew [[buffer(1)]],
    device float* kCache [[buffer(2)]],
    device float* vCache [[buffer(3)]],
    constant int& batch [[buffer(4)]],
    constant int& numKVHeads [[buffer(5)]],
    constant int& maxSeqLen [[buffer(6)]],
    constant int& seqNew [[buffer(7)]],
    constant int& headDim [[buffer(8)]],
    constant int& pos [[buffer(9)]],
    uint idx [[thread_position_in_grid]])
{
    const long total = long(batch) * long(numKVHeads) * long(seqNew) * long(headDim);
    const long i = long(idx);
    if (i >= total) return;

    const int d = int(i % long(headDim));
    long rem = i / long(headDim);
    const int s = int(rem % long(seqNew));
    const long bh = rem / long(seqNew);

    const long dst = (bh * long(maxSeqLen) + long(pos + s)) * long(headDim) + long(d);
    kCache[dst] = kNew[i];
    vCache[dst] = vNew[i];
}

// ===========================================================================
// 5. Fused Residual-Add + RMSNorm (single launch, supports residualOut == residual)
// ===========================================================================
kernel void metal_fused_residual_rmsnorm(
    device const float* residual [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const float* gamma [[buffer(2)]],
    device float* residualOut [[buffer(3)]],
    device float* normOut [[buffer(4)]],
    device float* saveRms [[buffer(5)]],
    constant int& hasSaveRms [[buffer(6)]],
    constant int& batchSize [[buffer(7)]],
    constant int& normalizedSize [[buffer(8)]],
    constant float& epsilon [[buffer(9)]],
    uint tid [[thread_position_in_threadgroup]],
    uint lsz [[threads_per_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float sSq[256];
    const int row = int(gid);
    if (row >= batchSize) return;

    const long rowOffset = long(row) * long(normalizedSize);
    float localSq = 0.0f;
    for (int i = int(tid); i < normalizedSize; i += int(lsz)) {
        float sum = residual[rowOffset + i] + x[rowOffset + i];
        residualOut[rowOffset + i] = sum;
        localSq = fma(sum, sum, localSq);
    }

    sSq[tid] = localSq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint off = lsz >> 1; off > 0; off >>= 1) {
        if (tid < off) sSq[tid] += sSq[tid + off];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float rms = sqrt(sSq[0] / float(normalizedSize) + epsilon);
        sSq[0] = 1.0f / rms;
        if (hasSaveRms != 0) saveRms[row] = rms;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float invRms = sSq[0];
    for (int i = int(tid); i < normalizedSize; i += int(lsz)) {
        normOut[rowOffset + i] = residualOut[rowOffset + i] * invRms * gamma[i];
    }
}

// ===========================================================================
// 6. Vectorized SwiGLU Decode Kernels
// ===========================================================================
inline float metal_sd_silu(float g) {
    return g / (1.0f + exp(-g));
}

kernel void metal_swiglu_decode_vec4(
    device const float4* input [[buffer(0)]],
    device float4* output [[buffer(1)]],
    constant int& outerSize [[buffer(2)]],
    constant int& halfDim [[buffer(3)]],
    uint idx4 [[thread_position_in_grid]])
{
    const int halfDim4 = halfDim >> 2;
    const long total4 = long(outerSize) * long(halfDim4);
    const long i4 = long(idx4);
    if (i4 >= total4) return;

    const int outer = int(i4 / long(halfDim4));
    const int d4 = int(i4 % long(halfDim4));
    const int fullDim4 = halfDim4 << 1;

    float4 val = input[long(outer) * long(fullDim4) + d4];
    float4 gate = input[long(outer) * long(fullDim4) + halfDim4 + d4];

    output[i4] = float4(
        val.x * metal_sd_silu(gate.x),
        val.y * metal_sd_silu(gate.y),
        val.z * metal_sd_silu(gate.z),
        val.w * metal_sd_silu(gate.w));
}

kernel void metal_swiglu_split_decode(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* output [[buffer(2)]],
    constant int& totalElements [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    const int i = int(idx);
    if (i >= totalElements) return;
    output[i] = metal_sd_silu(gate[i]) * up[i];
}
";
}
