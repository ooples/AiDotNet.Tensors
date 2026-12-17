// Copyright (c) CrowdTrainer LLC. All rights reserved.
// OpenCL C serving and autoregressive decode kernels for low-batch (M <= 4, S_q == 1) inference:
//   - Workgroup-specialized FP32 GEMV (NT and NN layouts) with __local tree reductions
//   - Fused S_q == 1 Flash-Decoding GQA/MHA online-softmax attention with zero score materialization
//   - In-place GPU KV-cache slice scatter (K and V in one launch)
//   - Fused Residual-Add + RMSNorm (single launch, supports in-place residual update)
//   - Vectorized SwiGLU decode (interleaved and split gate/up forms)

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels
{
    /// <summary>
    /// Portable OpenCL C kernels optimized for autoregressive serving decode (<c>M &lt;= 4</c>, <c>S_q == 1</c>).
    /// Uses standard OpenCL 1.2 <c>__local</c> memory reductions with no vendor-specific extensions.
    /// </summary>
    internal static class OpenClServingDecodeKernels
    {
        public static string[] GetKernelNames() => new[]
        {
            "ocl_gemv_m1_nt",
            "ocl_gemv_m1_nn",
            "ocl_flash_decode_gqa",
            "ocl_kv_cache_scatter_pair",
            "ocl_fused_residual_rmsnorm",
            "ocl_swiglu_decode_vec4",
            "ocl_swiglu_split_decode"
        };

        public static string GetSource() => @"
// ===========================================================================
// 1. Workgroup-Specialized M <= 4 Decode GEMV (NT: C[M,N] = alpha * A[M,K] * B[N,K]^T + beta * C[M,N])
// Local size = 128 (4 sub-groups of 32 lanes), 1 sub-group per output column n.
// ===========================================================================
__kernel void ocl_gemv_m1_nt(
    __global const float* restrict A,
    __global const float* restrict B,
    __global float* restrict C,
    const int M, const int N, const int K,
    const float alpha, const float beta)
{
    __local float sRed[4][32];
    const int tid = (int)get_local_id(0);
    const int sg = tid >> 5;
    const int lane = tid & 31;
    const int n = (int)get_group_id(0) * 4 + sg;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (n < N) {
        const long bBase = (long)n * (long)K;
        for (int k = lane; k < K; k += 32) {
            float bv = B[bBase + k];
            acc0 = fma(A[k], bv, acc0);
            if (M > 1) acc1 = fma(A[(long)K + k], bv, acc1);
            if (M > 2) acc2 = fma(A[(long)2 * K + k], bv, acc2);
            if (M > 3) acc3 = fma(A[(long)3 * K + k], bv, acc3);
        }
    }

    // Reduce row 0
    sRed[sg][lane] = acc0;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = 16; off > 0; off >>= 1) {
        if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0 && n < N) {
        float s0 = sRed[sg][0];
        C[n] = (beta == 0.0f) ? (alpha * s0) : fma(alpha, s0, beta * C[n]);
    }

    if (M > 1) {
        sRed[sg][lane] = acc1;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)N + n;
            float s1 = sRed[sg][0];
            C[idx] = (beta == 0.0f) ? (alpha * s1) : fma(alpha, s1, beta * C[idx]);
        }
    }

    if (M > 2) {
        sRed[sg][lane] = acc2;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)2 * N + n;
            float s2 = sRed[sg][0];
            C[idx] = (beta == 0.0f) ? (alpha * s2) : fma(alpha, s2, beta * C[idx]);
        }
    }

    if (M > 3) {
        sRed[sg][lane] = acc3;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sRed[sg][lane] += sRed[sg][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lane == 0 && n < N) {
            long idx = (long)3 * N + n;
            float s3 = sRed[sg][0];
            C[idx] = (beta == 0.0f) ? (alpha * s3) : fma(alpha, s3, beta * C[idx]);
        }
    }
}

// ===========================================================================
// 2. Workgroup-Specialized M <= 4 Decode GEMV (NN: C[M,N] = alpha * A[M,K] * B[K,N] + beta * C[M,N])
// Local size = (32, 8) = 256 threads: 32 coalesced lanes along N, 8 groups splitting K.
// ===========================================================================
__kernel void ocl_gemv_m1_nn(
    __global const float* restrict A,
    __global const float* restrict B,
    __global float* restrict C,
    const int M, const int N, const int K,
    const float alpha, const float beta)
{
    __local float smem[8][32];
    const int tx = (int)get_local_id(0);
    const int ty = (int)get_local_id(1);
    const int n = (int)get_group_id(0) * 32 + tx;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    if (n < N) {
        for (int k = ty; k < K; k += 8) {
            float bv = B[(long)k * (long)N + n];
            acc0 = fma(A[k], bv, acc0);
            if (M > 1) acc1 = fma(A[(long)K + k], bv, acc1);
            if (M > 2) acc2 = fma(A[(long)2 * K + k], bv, acc2);
            if (M > 3) acc3 = fma(A[(long)3 * K + k], bv, acc3);
        }
    }

    smem[ty][tx] = acc0;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (ty == 0 && n < N) {
        float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                  + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        C[n] = (beta == 0.0f) ? (alpha * sum) : fma(alpha, sum, beta * C[n]);
    }

    if (M > 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        smem[ty][tx] = acc1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ty == 0 && n < N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            long idx = (long)N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sum) : fma(alpha, sum, beta * C[idx]);
        }
    }

    if (M > 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        smem[ty][tx] = acc2;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ty == 0 && n < N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            long idx = (long)2 * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sum) : fma(alpha, sum, beta * C[idx]);
        }
    }

    if (M > 3) {
        barrier(CLK_LOCAL_MEM_FENCE);
        smem[ty][tx] = acc3;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (ty == 0 && n < N) {
            float sum = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                      + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
            long idx = (long)3 * N + n;
            C[idx] = (beta == 0.0f) ? (alpha * sum) : fma(alpha, sum, beta * C[idx]);
        }
    }
}

// ===========================================================================
// 3. Fused S_q == 1 Flash-Decoding GQA/MHA Attention Kernel
// Local size = 256 (8 sub-groups of 32 lanes). Supports headDim <= 256.
// ===========================================================================
__kernel void ocl_flash_decode_gqa(
    __global const float* restrict Q,
    __global const float* restrict K,
    __global const float* restrict V,
    __global float* restrict O,
    const int batch,
    const int numHeads,
    const int numKVHeads,
    const int seqK,
    const int headDim,
    const float scale,
    const float softcap)
{
    __local float sDot[8][32];
    __local float sM[8];
    __local float sL[8];
    __local float sAcc[8 * 256];

    const int bh = (int)get_group_id(0);
    if (bh >= batch * numHeads) return;

    const int b = bh / numHeads;
    const int qHead = bh % numHeads;
    const int headsPerKv = numHeads / numKVHeads;
    const int kvHead = qHead / headsPerKv;

    const int tid = (int)get_local_id(0);
    const int warpId = tid >> 5;
    const int lane = tid & 31;

    const long qBase = (long)bh * (long)headDim;
    const long kvBase = ((long)b * (long)numKVHeads + (long)kvHead) * (long)seqK * (long)headDim;

    float qReg[8];
    float accReg[8];
    const int numElems = (headDim + 31) >> 5;

    for (int i = 0; i < 8; ++i) {
        int d = lane + (i << 5);
        qReg[i] = (d < headDim) ? Q[qBase + d] : 0.0f;
        accReg[i] = 0.0f;
    }

    float m = -INFINITY;
    float l = 0.0f;

    const int maxSteps = (seqK + 7) >> 3;
    for (int step = 0; step < maxSteps; ++step) {
        const int t = step * 8 + warpId;
        float dot = 0.0f;
        if (t < seqK) {
            const long kRow = kvBase + (long)t * (long)headDim;
            for (int i = 0; i < numElems; ++i) {
                int d = lane + (i << 5);
                if (d < headDim) {
                    dot = fma(qReg[i], K[kRow + d], dot);
                }
            }
        }
        sDot[warpId][lane] = dot;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int off = 16; off > 0; off >>= 1) {
            if (lane < off) sDot[warpId][lane] += sDot[warpId][lane + off];
            barrier(CLK_LOCAL_MEM_FENCE);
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

            const long vRow = kvBase + (long)t * (long)headDim;
            for (int i = 0; i < numElems; ++i) {
                int d = lane + (i << 5);
                if (d < headDim) {
                    accReg[i] = fma(accReg[i], prevScale, currScale * V[vRow + d]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lane == 0) {
        sM[warpId] = m;
        sL[warpId] = l;
    }
    const int accBase = warpId * 256;
    for (int i = 0; i < numElems; ++i) {
        int d = lane + (i << 5);
        if (d < headDim) {
            sAcc[accBase + d] = accReg[i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (warpId == 0) {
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
            int d = lane + (i << 5);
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
__kernel void ocl_kv_cache_scatter_pair(
    __global const float* restrict kNew,
    __global const float* restrict vNew,
    __global float* restrict kCache,
    __global float* restrict vCache,
    const int batch,
    const int numKVHeads,
    const int maxSeqLen,
    const int seqNew,
    const int headDim,
    const int pos)
{
    const long total = (long)batch * (long)numKVHeads * (long)seqNew * (long)headDim;
    const long idx = (long)get_global_id(0);
    if (idx >= total) return;

    const int d = (int)(idx % (long)headDim);
    long rem = idx / (long)headDim;
    const int s = (int)(rem % (long)seqNew);
    const long bh = rem / (long)seqNew;

    const long dst = (bh * (long)maxSeqLen + (long)(pos + s)) * (long)headDim + (long)d;
    kCache[dst] = kNew[idx];
    vCache[dst] = vNew[idx];
}

// ===========================================================================
// 5. Fused Residual-Add + RMSNorm (single launch, supports residualOut == residual)
// ===========================================================================
__kernel void ocl_fused_residual_rmsnorm(
    __global const float* residual,
    __global const float* restrict x,
    __global const float* restrict gamma,
    __global float* residualOut,
    __global float* restrict normOut,
    __global float* restrict saveRms,
    const int hasSaveRms,
    const int batchSize,
    const int normalizedSize,
    const float epsilon)
{
    __local float sSq[256];
    const int row = (int)get_group_id(0);
    if (row >= batchSize) return;

    const int tid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    const long rowOffset = (long)row * (long)normalizedSize;

    float localSq = 0.0f;
    for (int i = tid; i < normalizedSize; i += lsz) {
        float sum = residual[rowOffset + i] + x[rowOffset + i];
        residualOut[rowOffset + i] = sum;
        localSq = fma(sum, sum, localSq);
    }

    sSq[tid] = localSq;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int off = lsz >> 1; off > 0; off >>= 1) {
        if (tid < off) sSq[tid] += sSq[tid + off];
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (tid == 0) {
        float rms = sqrt(sSq[0] / (float)normalizedSize + epsilon);
        sSq[0] = 1.0f / rms;
        if (hasSaveRms != 0) saveRms[row] = rms;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float invRms = sSq[0];
    for (int i = tid; i < normalizedSize; i += lsz) {
        normOut[rowOffset + i] = residualOut[rowOffset + i] * invRms * gamma[i];
    }
}

// ===========================================================================
// 6. Vectorized SwiGLU Decode Kernels
// ===========================================================================
inline float ocl_sd_silu(float g) {
    return g / (1.0f + exp(-g));
}

__kernel void ocl_swiglu_decode_vec4(
    __global const float4* restrict input,
    __global float4* restrict output,
    const int outerSize,
    const int halfDim)
{
    const int halfDim4 = halfDim >> 2;
    const long total4 = (long)outerSize * (long)halfDim4;
    const long idx4 = (long)get_global_id(0);
    if (idx4 >= total4) return;

    const int outer = (int)(idx4 / (long)halfDim4);
    const int d4 = (int)(idx4 % (long)halfDim4);
    const int fullDim4 = halfDim4 << 1;

    float4 val = input[(long)outer * (long)fullDim4 + d4];
    float4 gate = input[(long)outer * (long)fullDim4 + halfDim4 + d4];

    output[idx4] = (float4)(
        val.x * ocl_sd_silu(gate.x),
        val.y * ocl_sd_silu(gate.y),
        val.z * ocl_sd_silu(gate.z),
        val.w * ocl_sd_silu(gate.w));
}

__kernel void ocl_swiglu_split_decode(
    __global const float* restrict gate,
    __global const float* restrict up,
    __global float* restrict output,
    const int totalElements)
{
    const int idx = (int)get_global_id(0);
    if (idx >= totalElements) return;
    output[idx] = ocl_sd_silu(gate[idx]) * up[idx];
}
";
    }
}
