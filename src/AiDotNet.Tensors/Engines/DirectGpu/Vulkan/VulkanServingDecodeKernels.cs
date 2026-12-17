// Copyright (c) CrowdTrainer LLC. All rights reserved.
// Vulkan GLSL 450 compute shaders for low-batch (M <= 4, S_q == 1) serving decode:
//   - Workgroup-specialized FP32 GEMV (NT and NN layouts)
//   - Fused S_q == 1 Flash-Decoding GQA/MHA online-softmax attention
//   - In-place GPU KV-cache slice scatter (K and V in one launch)
//   - Fused Residual-Add + RMSNorm (single launch, supports in-place residual update)
//   - Vectorized SwiGLU decode (interleaved and split gate/up forms)

namespace AiDotNet.Tensors.Engines.DirectGpu.Vulkan;

/// <summary>
/// Vulkan GLSL 450 compute shaders optimized for autoregressive serving decode (<c>M &lt;= 4</c>, <c>S_q == 1</c>).
/// </summary>
internal static class VulkanServingDecodeKernels
{
    public static string[] GetKernelNames() => new[]
    {
        "vulkan_gemv_m1_nt",
        "vulkan_gemv_m1_nn",
        "vulkan_flash_decode_gqa",
        "vulkan_kv_cache_scatter_pair",
        "vulkan_fused_residual_rmsnorm",
        "vulkan_swiglu_decode_vec4",
        "vulkan_swiglu_split_decode"
    };

    public static string GemvM1Nt => @"
#version 450
layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufA { float A[]; };
layout(std430, binding = 1) readonly buffer BufB { float B[]; };
layout(std430, binding = 2) buffer BufC { float C[]; };

layout(push_constant) uniform Params {
    uint M;
    uint N;
    uint K;
    float alpha;
    float beta;
} p;

shared float sRed[4][32];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint n = gl_WorkGroupID.x * 4u + sg;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    if (n < p.N) {
        uint bBase = n * p.K;
        for (uint k = lane; k < p.K; k += 32u) {
            float bv = B[bBase + k];
            acc0 = fma(A[k], bv, acc0);
            if (p.M > 1u) acc1 = fma(A[p.K + k], bv, acc1);
            if (p.M > 2u) acc2 = fma(A[2u * p.K + k], bv, acc2);
            if (p.M > 3u) acc3 = fma(A[3u * p.K + k], bv, acc3);
        }
    }

    sRed[sg][lane] = acc0;
    barrier();
    for (uint off = 16u; off > 0u; off >>= 1u) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        barrier();
    }
    if (lane == 0u && n < p.N) {
        float s0 = sRed[sg][0];
        C[n] = (p.beta == 0.0) ? (p.alpha * s0) : fma(p.alpha, s0, p.beta * C[n]);
    }

    if (p.M > 1u) {
        sRed[sg][lane] = acc1;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = p.N + n;
            float s1 = sRed[sg][0];
            C[idx] = (p.beta == 0.0) ? (p.alpha * s1) : fma(p.alpha, s1, p.beta * C[idx]);
        }
    }

    if (p.M > 2u) {
        sRed[sg][lane] = acc2;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = 2u * p.N + n;
            float s2 = sRed[sg][0];
            C[idx] = (p.beta == 0.0) ? (p.alpha * s2) : fma(p.alpha, s2, p.beta * C[idx]);
        }
    }

    if (p.M > 3u) {
        sRed[sg][lane] = acc3;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier();
        }
        if (lane == 0u && n < p.N) {
            uint idx = 3u * p.N + n;
            float s3 = sRed[sg][0];
            C[idx] = (p.beta == 0.0) ? (p.alpha * s3) : fma(p.alpha, s3, p.beta * C[idx]);
        }
    }
}
";

    public static string GemvM1Nn => @"
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufA { float A[]; };
layout(std430, binding = 1) readonly buffer BufB { float B[]; };
layout(std430, binding = 2) buffer BufC { float C[]; };

layout(push_constant) uniform Params {
    uint M;
    uint N;
    uint K;
    float alpha;
    float beta;
} p;

shared float smem[8][32];

void main() {
    uint tid = gl_LocalInvocationID.x;
    uint tx = tid & 31u;
    uint ty = tid >> 5u;
    uint n = gl_WorkGroupID.x * 32u + tx;

    float acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
    if (n < p.N) {
        for (uint k = ty; k < p.K; k += 8u) {
            float bv = B[k * p.N + n];
            acc0 = fma(A[k], bv, acc0);
            if (p.M > 1u) acc1 = fma(A[p.K + k], bv, acc1);
            if (p.M > 2u) acc2 = fma(A[2u * p.K + k], bv, acc2);
            if (p.M > 3u) acc3 = fma(A[3u * p.K + k], bv, acc3);
        }
    }

    smem[ty][tx] = acc0;
    barrier();
    if (ty == 0u && n < p.N) {
        float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                  + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        C[n] = (p.beta == 0.0) ? (p.alpha * sum) : fma(p.alpha, sum, p.beta * C[n]);
    }

    if (p.M > 1u) {
        barrier();
        smem[ty][tx] = acc1;
        barrier();
        if (ty == 0u && n < p.N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            uint idx = p.N + n;
            C[idx] = (p.beta == 0.0) ? (p.alpha * sum) : fma(p.alpha, sum, p.beta * C[idx]);
        }
    }

    if (p.M > 2u) {
        barrier();
        smem[ty][tx] = acc2;
        barrier();
        if (ty == 0u && n < p.N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            uint idx = 2u * p.N + n;
            C[idx] = (p.beta == 0.0) ? (p.alpha * sum) : fma(p.alpha, sum, p.beta * C[idx]);
        }
    }

    if (p.M > 3u) {
        barrier();
        smem[ty][tx] = acc3;
        barrier();
        if (ty == 0u && n < p.N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            uint idx = 3u * p.N + n;
            C[idx] = (p.beta == 0.0) ? (p.alpha * sum) : fma(p.alpha, sum, p.beta * C[idx]);
        }
    }
}
";

    public static string FlashDecodeGqa => @"
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufQ { float Q[]; };
layout(std430, binding = 1) readonly buffer BufK { float K[]; };
layout(std430, binding = 2) readonly buffer BufV { float V[]; };
layout(std430, binding = 3) buffer BufO { float O[]; };

layout(push_constant) uniform Params {
    uint batch;
    uint numHeads;
    uint numKVHeads;
    uint seqK;
    uint headDim;
    float scale;
    float softcap;
} p;

shared float sDot[8][32];
shared float sM[8];
shared float sL[8];
shared float sAcc[8 * 256];

void main() {
    uint bh = gl_WorkGroupID.x;
    if (bh >= p.batch * p.numHeads) return;

    uint b = bh / p.numHeads;
    uint qHead = bh % p.numHeads;
    uint headsPerKv = p.numHeads / p.numKVHeads;
    uint kvHead = qHead / headsPerKv;

    uint tid = gl_LocalInvocationID.x;
    uint warpId = tid >> 5u;
    uint lane = tid & 31u;

    uint qBase = bh * p.headDim;
    uint kvBase = (b * p.numKVHeads + kvHead) * p.seqK * p.headDim;

    float qReg[8];
    float accReg[8];
    uint numElems = (p.headDim + 31u) >> 5u;

    for (uint i = 0u; i < 8u; ++i) {
        uint d = lane + (i << 5u);
        qReg[i] = (d < p.headDim) ? Q[qBase + d] : 0.0;
        accReg[i] = 0.0;
    }

    float m = -3.402823466e38;
    float l = 0.0;
    bool hasVal = false;

    uint maxSteps = (p.seqK + 7u) >> 3u;
    for (uint step = 0u; step < maxSteps; ++step) {
        uint t = step * 8u + warpId;
        float dot = 0.0;
        if (t < p.seqK) {
            uint kRow = kvBase + t * p.headDim;
            for (uint i = 0u; i < numElems; ++i) {
                uint d = lane + (i << 5u);
                if (d < p.headDim) {
                    dot = fma(qReg[i], K[kRow + d], dot);
                }
            }
        }
        sDot[warpId][lane] = dot;
        barrier();
        for (uint off = 16u; off > 0u; off >>= 1u) {
            if (lane < off) sDot[warpId][lane] += sDot[warpId][lane + off];
            barrier();
        }
        if (t < p.seqK) {
            float fullDot = sDot[warpId][0];
            float logit = fullDot * p.scale;
            if (p.softcap > 0.0) {
                logit = p.softcap * tanh(logit / p.softcap);
            }
            float newM = hasVal ? max(m, logit) : logit;
            float corr = hasVal ? exp(m - newM) : 0.0;
            float pr = exp(logit - newM);
            float newL = l * corr + pr;
            float prevScale = (newL > 0.0) ? ((l * corr) / newL) : 0.0;
            float currScale = (newL > 0.0) ? (pr / newL) : 0.0;
            l = newL;
            m = newM;
            hasVal = true;

            uint vRow = kvBase + t * p.headDim;
            for (uint i = 0u; i < numElems; ++i) {
                uint d = lane + (i << 5u);
                if (d < p.headDim) {
                    accReg[i] = fma(accReg[i], prevScale, currScale * V[vRow + d]);
                }
            }
        }
        barrier();
    }

    if (lane == 0u) {
        sM[warpId] = m;
        sL[warpId] = l;
    }
    uint accBase = warpId * 256u;
    for (uint i = 0u; i < numElems; ++i) {
        uint d = lane + (i << 5u);
        if (d < p.headDim) {
            sAcc[accBase + d] = accReg[i];
        }
    }
    barrier();

    if (warpId == 0u) {
        float globalM = -3.402823466e38;
        bool anyValid = false;
        for (uint w = 0u; w < 8u; ++w) {
            if (sL[w] > 0.0) {
                globalM = anyValid ? max(globalM, sM[w]) : sM[w];
                anyValid = true;
            }
        }
        float weights[8];
        float globalL = 0.0;
        for (uint w = 0u; w < 8u; ++w) {
            float lw = sL[w];
            if (lw > 0.0) {
                float pw = lw * exp(sM[w] - globalM);
                weights[w] = pw;
                globalL += pw;
            } else {
                weights[w] = 0.0;
            }
        }
        float invL = (globalL > 0.0) ? (1.0 / globalL) : 0.0;
        for (uint w = 0u; w < 8u; ++w) {
            weights[w] *= invL;
        }
        for (uint i = 0u; i < numElems; ++i) {
            uint d = lane + (i << 5u);
            if (d < p.headDim) {
                float sum = 0.0;
                for (uint w = 0u; w < 8u; ++w) {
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

    public static string KvCacheScatterPair => @"
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufKNew { float kNew[]; };
layout(std430, binding = 1) readonly buffer BufVNew { float vNew[]; };
layout(std430, binding = 2) buffer BufKCache { float kCache[]; };
layout(std430, binding = 3) buffer BufVCache { float vCache[]; };

layout(push_constant) uniform Params {
    uint batch;
    uint numKVHeads;
    uint maxSeqLen;
    uint seqNew;
    uint headDim;
    uint pos;
} p;

void main() {
    uint total = p.batch * p.numKVHeads * p.seqNew * p.headDim;
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= total) return;

    uint d = idx % p.headDim;
    uint rem = idx / p.headDim;
    uint s = rem % p.seqNew;
    uint bh = rem / p.seqNew;

    uint dst = (bh * p.maxSeqLen + (p.pos + s)) * p.headDim + d;
    kCache[dst] = kNew[idx];
    vCache[dst] = vNew[idx];
}
";

    public static string FusedResidualRmsNorm => @"
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufRes { float residual[]; };
layout(std430, binding = 1) readonly buffer BufX { float x[]; };
layout(std430, binding = 2) readonly buffer BufGamma { float gamma[]; };
layout(std430, binding = 3) buffer BufResOut { float residualOut[]; };
layout(std430, binding = 4) buffer BufNormOut { float normOut[]; };
layout(std430, binding = 5) buffer BufSaveRms { float saveRms[]; };

layout(push_constant) uniform Params {
    uint hasSaveRms;
    uint batchSize;
    uint normalizedSize;
    float epsilon;
} p;

shared float sSq[256];

void main() {
    uint row = gl_WorkGroupID.x;
    if (row >= p.batchSize) return;

    uint tid = gl_LocalInvocationID.x;
    uint rowOffset = row * p.normalizedSize;

    float localSq = 0.0;
    for (uint i = tid; i < p.normalizedSize; i += 256u) {
        float sum = residual[rowOffset + i] + x[rowOffset + i];
        residualOut[rowOffset + i] = sum;
        localSq = fma(sum, sum, localSq);
    }

    sSq[tid] = localSq;
    barrier();
    for (uint off = 128u; off > 0u; off >>= 1u) {
        if (tid < off) sSq[tid] += sSq[tid + off];
        barrier();
    }

    if (tid == 0u) {
        float rms = sqrt(sSq[0] / float(p.normalizedSize) + p.epsilon);
        sSq[0] = 1.0 / rms;
        if (p.hasSaveRms != 0u) saveRms[row] = rms;
    }
    barrier();

    float invRms = sSq[0];
    for (uint i = tid; i < p.normalizedSize; i += 256u) {
        normOut[rowOffset + i] = residualOut[rowOffset + i] * invRms * gamma[i];
    }
}
";

    public static string SwiGluDecodeVec4 => @"
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufIn { vec4 input4[]; };
layout(std430, binding = 1) writeonly buffer BufOut { vec4 output4[]; };

layout(push_constant) uniform Params {
    uint outerSize;
    uint halfDim;
} p;

float sd_silu(float g) {
    return g / (1.0 + exp(-g));
}

void main() {
    uint halfDim4 = p.halfDim >> 2u;
    uint total4 = p.outerSize * halfDim4;
    uint idx4 = gl_GlobalInvocationID.x;
    if (idx4 >= total4) return;

    uint outer = idx4 / halfDim4;
    uint d4 = idx4 % halfDim4;
    uint fullDim4 = halfDim4 << 1u;

    vec4 val = input4[outer * fullDim4 + d4];
    vec4 gate = input4[outer * fullDim4 + halfDim4 + d4];
    output4[idx4] = vec4(
        val.x * sd_silu(gate.x),
        val.y * sd_silu(gate.y),
        val.z * sd_silu(gate.z),
        val.w * sd_silu(gate.w));
}
";

    public static string SwiGluSplitDecode => @"
#version 450
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer BufGate { float gate[]; };
layout(std430, binding = 1) readonly buffer BufUp { float up[]; };
layout(std430, binding = 2) writeonly buffer BufOut { float outBuf[]; };

layout(push_constant) uniform Params {
    uint totalElements;
} p;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx >= p.totalElements) return;
    float g = gate[idx];
    outBuf[idx] = (g / (1.0 + exp(-g))) * up[idx];
}
";
}
