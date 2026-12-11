// Copyright (c) CrowdTrainer LLC. All rights reserved.
// HIP kernels for attention operations - FlashAttention, GroupedQueryAttention, and standard attention.

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP.Kernels;

/// <summary>
/// HIP kernels for attention mechanisms used in transformer architectures.
/// Includes ScaledDotProductAttention, FlashAttention v2, and GroupedQueryAttention.
/// </summary>
internal static class HipAttentionKernels
{
    public static string GetSource()
    {
        // Note: hiprtc provides device intrinsics built-in, no includes needed
        return @"
// HIP RTC Compatibility - no includes needed, device intrinsics are built-in
#ifndef INFINITY
#define INFINITY __builtin_huge_valf()
#endif

// Tile sizes for shared-memory tiled attention
#define ATTN_BR 32   // Query tile size (threads per block)
#define ATTN_BC 32   // KV tile size
#define MAX_HEAD_DIM 128

// Fused attention dropout (AiDotNet.Tensors.Engines.Autodiff.AttentionDropoutMask): weight (row, col) of attention
// slice b*heads + h survives when a 32-bit hash of the seed and those indices reaches dropThreshold (rate * 2^32).
// The forward and the backward regenerate the same mask; every backend carries this same hash.
__device__ __forceinline__ unsigned int attn_drop_mix(unsigned int x) {
    x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16; return x;
}
__device__ __forceinline__ unsigned int attn_drop_hash(unsigned int lo, unsigned int hi, int slice, int row, int col) {
    unsigned int h = lo ^ attn_drop_mix(hi + (unsigned int)slice * 0x9E3779B1u);
    h = attn_drop_mix(h ^ ((unsigned int)row * 0x85EBCA77u));
    return attn_drop_mix(h ^ ((unsigned int)col * 0xC2B2AE3Du));
}
// 1 when the weight is kept (always, with dropout off), else 0.
__device__ __forceinline__ float attn_drop_keep(unsigned int thr, unsigned int lo, unsigned int hi, int slice, int row, int col) {
    return (thr == 0u || attn_drop_hash(lo, hi, slice, row, col) >= thr) ? 1.0f : 0.0f;
}
// The backward's multiplier Z: keepScale when kept, 0 when dropped, exactly 1 with dropout off.
__device__ __forceinline__ float attn_drop_factor(unsigned int thr, unsigned int lo, unsigned int hi, float keepScale, int slice, int row, int col) {
    return thr == 0u ? 1.0f : (attn_drop_hash(lo, hi, slice, row, col) >= thr ? keepScale : 0.0f);
}
// dS = P (Z dP - D) scale with dropout on: the probability meets the keep scale first, since Z dP alone can
// overflow where P Z dP - P D is in range, and a dropped key's dP never enters (Inf * 0 is NaN). Exactly
// P (dP - D) scale with dropout off.
__device__ __forceinline__ float attn_drop_ds(unsigned int thr, float p, float z, float dp, float d, float scale) {
    return thr == 0u ? p * (dp - d) * scale : ((z > 0.0f ? (p * z) * dp : 0.0f) - p * d) * scale;
}
// The fast dS above is out of float range only when its dP or D is (or a product of them overflows before the
// difference cancels). Then the kept key's dP and D = dO . O are reformed in double from the rows in global memory,
// (P Z) dP - P D is taken there, and only the scaled result is rounded to float. A dropped key's dP is never formed.
__device__ __noinline__ float attn_drop_ds_wide(unsigned int thr, float p, float z, float scale,
    const float* dO, const float* o, const float* v, int headDim) {
    bool kept = thr == 0u || z > 0.0f;
    double dd = 0.0, dp = 0.0;
    for (int c = 0; c < headDim; c++) dd += (double)dO[c] * (double)o[c];
    if (kept) for (int c = 0; c < headDim; c++) dp += (double)dO[c] * (double)v[c];
    double pz = (double)p * (thr == 0u ? 1.0 : (double)z);
    return (float)(((kept ? pz * dp : 0.0) - (double)p * dd) * (double)scale);
}
// attn_drop_ds, falling back to attn_drop_ds_wide when the fast value is nonfinite with dropout on; dO, o and v are the
// query's gradient and output rows and the key's value row. With dropout off it is exactly attn_drop_ds (the pre-dropout
// kernels' P (dP - D) scale, bit for bit).
__device__ __forceinline__ float attn_drop_ds_safe(unsigned int thr, float p, float z, float dp, float d, float scale,
    const float* dO, const float* o, const float* v, int headDim) {
    float ds = attn_drop_ds(thr, p, z, dp, d, scale);
    return (thr == 0u || isfinite(ds)) ? ds : attn_drop_ds_wide(thr, p, z, scale, dO, o, v, headDim);
}

// ===========================================================================
// SCALED DOT-PRODUCT ATTENTION
// One invocation owns one query row. Scores are recomputed in fixed key order,
// avoiding sequence-sized local arrays and supporting arbitrary sequence/head sizes.
// Grid: ceil(batch*numHeads*seqQ/blockDim.x), Block: implementation-selected.
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void scaled_dot_product_attention(
    const float* query,      // [batch * heads * seqQ * headDim]
    const float* key,        // [batch * heads * seqK * headDim]
    const float* value,      // [batch * heads * seqK * headDim]
    float* output,           // [batch * heads * seqQ * headDim]
    float* attentionWeights, // [batch * heads * seqQ * seqK] (optional)
    const float* mask,       // shared [seqQ * seqK] or full [batch * heads * seqQ * seqK]
    int batch,
    int numHeads,
    int seqQ,
    int seqK,
    int headDim,
    float scale,
    int isCausal,
    int maskMode,
    int storeWeights,
    float softcap,
    int numKVHeads)  // Grouped-Query Attention: <numHeads shares each KV head; == numHeads for MHA.
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int totalRows = batch * numHeads * seqQ;
    if (row >= totalRows) return;

    int qi = row % seqQ;
    int bh = row / seqQ;
    int qOffset = row * headDim;
    // GQA: map query head -> shared KV head. bh = b*numHeads + h; kvHead = h / (numHeads/numKVHeads);
    // the K/V slab for this row lives at (b*numKVHeads + kvHead). numKVHeads==numHeads collapses to bh.
    int b = bh / numHeads;
    int h = bh - b * numHeads;
    int kvGroup = numHeads / numKVHeads;
    int bkvh = b * numKVHeads + (h / kvGroup);
    int kOffset = bkvh * seqK * headDim;
    int vOffset = kOffset;
    int wOffset = row * seqK;
    int maskOffset = (maskMode == 2 ? bh * seqQ * seqK : 0) + qi * seqK;
    // Causal with a KV-cache offset: query row qi is at absolute position qi + (seqK - seqQ) (seqQ==seqK
    // collapses to ki > qi; a decode step seqQ=1<seqK attends to the whole cached prefix, not just key 0).
    int qPos = qi + (seqK - seqQ);

    // Attention-logit soft-cap (Gemma-2): softcap * tanh((score*scale)/softcap); softcap<=0 disables.
    #define ATTN_LOGIT(sc) (softcap > 0.0f ? softcap * tanhf(((sc) * scale) / softcap) : (sc) * scale)

    float rowMax = -INFINITY;
    for (int ki = 0; ki < seqK; ki++) {
        if ((isCausal && ki > qPos) || (maskMode != 0 && mask[maskOffset + ki] == 0.0f)) continue;
        float score = 0.0f;
        for (int d = 0; d < headDim; d++) {
            score += query[qOffset + d] * key[kOffset + ki * headDim + d];
        }
        rowMax = fmaxf(rowMax, ATTN_LOGIT(score));
    }

    float denominator = 0.0f;
    for (int ki = 0; ki < seqK; ki++) {
        if ((isCausal && ki > qPos) || (maskMode != 0 && mask[maskOffset + ki] == 0.0f)) continue;
        float score = 0.0f;
        for (int d = 0; d < headDim; d++) {
            score += query[qOffset + d] * key[kOffset + ki * headDim + d];
        }
        denominator += expf(ATTN_LOGIT(score) - rowMax);
    }

    float inverseDenominator = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    if (storeWeights) {
        for (int ki = 0; ki < seqK; ki++) {
            float weight = 0.0f;
            if (!((isCausal && ki > qPos) || (maskMode != 0 && mask[maskOffset + ki] == 0.0f))) {
                float score = 0.0f;
                for (int d = 0; d < headDim; d++) {
                    score += query[qOffset + d] * key[kOffset + ki * headDim + d];
                }
                weight = expf(ATTN_LOGIT(score) - rowMax) * inverseDenominator;
            }
            attentionWeights[wOffset + ki] = weight;
        }
    }

    for (int d = 0; d < headDim; d++) {
        float sum = 0.0f;
        for (int ki = 0; ki < seqK; ki++) {
            if ((isCausal && ki > qPos) || (maskMode != 0 && mask[maskOffset + ki] == 0.0f)) continue;
            float score = 0.0f;
            for (int inner = 0; inner < headDim; inner++) {
                score += query[qOffset + inner] * key[kOffset + ki * headDim + inner];
            }
            float weight = expf(ATTN_LOGIT(score) - rowMax) * inverseDenominator;
            sum += weight * value[vOffset + ki * headDim + d];
        }
        output[qOffset + d] = sum;
    }
    #undef ATTN_LOGIT
}

// ===========================================================================
// FLASH ATTENTION V2
// Tiled algorithm with shared memory for K/V. Online softmax eliminates VLA.
// Grid: (ceil(seqQ/ATTN_BR), batch*numHeads), Block: (ATTN_BR, 1)
// Shared mem: 2 * ATTN_BC * headDim floats
// ===========================================================================

__device__ __forceinline__ void flash_attention_v2_at(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    float* softmaxStats,
    int batch,
    int numHeads,
    int seqQ,
    int seqK,
    int headDim,
    float scale,
    int isCausal,
    const float* attentionBias,
    int hasBias,
    int biasBatchStride, unsigned int dropThreshold, unsigned int dropSeedLo, unsigned int dropSeedHi, float dropKeepScale, int gridStrideY)
{
    int qBase = blockIdx.x * ATTN_BR;
    int qi = qBase + threadIdx.x;
    int bh = gridStrideY;

    if (bh >= batch * numHeads) return;
    if (headDim > MAX_HEAD_DIM) return;

    extern __shared__ float smem[];
    float* Ks = smem;
    float* Vs = smem + ATTN_BC * headDim;

    int kBase = bh * seqK * headDim;
    int vBase = bh * seqK * headDim;

    int biasBase = 0;
    if (hasBias && qi < seqQ) {
        int b = bh / numHeads;
        int h = bh % numHeads;
        biasBase = b * biasBatchStride + h * seqQ * seqK + qi * seqK;
    }

    float rowMax = -INFINITY;
    float rowSum = 0.0f;
    float outAcc[MAX_HEAD_DIM];
    for (int d = 0; d < headDim; d++) outAcc[d] = 0.0f;

    for (int kvStart = 0; kvStart < seqK; kvStart += ATTN_BC) {
        int tileSize = min(ATTN_BC, seqK - kvStart);

        if (isCausal && kvStart > qBase + ATTN_BR - 1) break;

        for (int i = threadIdx.x; i < tileSize * headDim; i += ATTN_BR) {
            int row = i / headDim;
            int col = i % headDim;
            Ks[row * headDim + col] = key[kBase + (kvStart + row) * headDim + col];
        }
        for (int i = threadIdx.x; i < tileSize * headDim; i += ATTN_BR) {
            int row = i / headDim;
            int col = i % headDim;
            Vs[row * headDim + col] = value[vBase + (kvStart + row) * headDim + col];
        }
        __syncthreads();

        if (qi < seqQ) {
            int qOffset = bh * seqQ * headDim + qi * headDim;

            for (int t = 0; t < tileSize; t++) {
                int ki = kvStart + t;
                if (isCausal && ki > qi) continue;

                float score = 0.0f;
                for (int d = 0; d < headDim; d++) {
                    score += query[qOffset + d] * Ks[t * headDim + d];
                }
                score *= scale;
                if (hasBias) score += attentionBias[biasBase + ki];

                float newMax = fmaxf(rowMax, score);
                float rescale = expf(rowMax - newMax);
                float expScore = expf(score - newMax);
                rowSum = rowSum * rescale + expScore;
                float keptScore = expScore * attn_drop_keep(dropThreshold, dropSeedLo, dropSeedHi, bh, qi, ki);

                for (int d = 0; d < headDim; d++) {
                    outAcc[d] = outAcc[d] * rescale + keptScore * Vs[t * headDim + d];
                }
                rowMax = newMax;
            }
        }
        __syncthreads();
    }

    if (qi < seqQ) {
        int oOffset = bh * seqQ * headDim + qi * headDim;
        int sOffset = bh * seqQ + qi;

        float invSum = (rowSum > 0.0f) ? (1.0f / rowSum) : 0.0f;
        float outScale = dropThreshold != 0u ? dropKeepScale : 1.0f;
        bool outOfRange = false;
        if (dropThreshold == 0u) {
            for (int d = 0; d < headDim; d++) {
                output[oOffset + d] = outAcc[d] * invSum * outScale;
            }
        } else {
            for (int d = 0; d < headDim; d++) {
                float o = outAcc[d] * invSum * outScale;
                output[oOffset + d] = o;
                if (!isfinite(o)) outOfRange = true;
            }
        }
        // Dropout on only (outOfRange stays false with dropout off, which keeps the plain kernel's result).
        // The unnormalized accumulator can overflow (or meet Inf - Inf) where the output is in range. Then the row
        // is recomputed in double with normalized weights exp(s - m) / l (l the pre-dropout row sum, re-summed in
        // double), whose partial sums stay within max |V| as the weights sum to at most 1, and the keep scale is
        // applied once before the single rounding to float. K and V come from global memory; the scores are the
        // fast path's float scores. Eight output columns at a time keep the double accumulators in registers.
        if (outOfRange && rowSum > 0.0f) {
            int qOffset = bh * seqQ * headDim + qi * headDim;
            double rowSumWide = 0.0;
            for (int ki = 0; ki < seqK; ki++) {
                if (isCausal && ki > qi) break;
                float score = 0.0f;
                for (int d = 0; d < headDim; d++) score += query[qOffset + d] * key[kBase + ki * headDim + d];
                score *= scale;
                if (hasBias) score += attentionBias[biasBase + ki];
                rowSumWide += exp((double)score - (double)rowMax);
            }
            for (int d0 = 0; d0 < headDim; d0 += 8) {
                double acc[8];
                for (int j = 0; j < 8; j++) acc[j] = 0.0;
                for (int ki = 0; ki < seqK; ki++) {
                    if (isCausal && ki > qi) break;
                    if (attn_drop_keep(dropThreshold, dropSeedLo, dropSeedHi, bh, qi, ki) == 0.0f) continue;
                    float score = 0.0f;
                    for (int d = 0; d < headDim; d++) score += query[qOffset + d] * key[kBase + ki * headDim + d];
                    score *= scale;
                    if (hasBias) score += attentionBias[biasBase + ki];
                    double w = exp((double)score - (double)rowMax) / rowSumWide;
                    for (int j = 0; j < 8; j++)
                        if (d0 + j < headDim) acc[j] += w * (double)value[vBase + ki * headDim + d0 + j];
                }
                for (int j = 0; j < 8; j++)
                    if (d0 + j < headDim) output[oOffset + d0 + j] = (float)(acc[j] * (double)outScale);
            }
        }
        softmaxStats[sOffset] = rowMax + logf(fmaxf(rowSum, 1e-20f));
    }
}
extern ""C"" __global__ __launch_bounds__(256) void flash_attention_v2(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    float* softmaxStats,
    int batch,
    int numHeads,
    int seqQ,
    int seqK,
    int headDim,
    float scale,
    int isCausal,
    const float* attentionBias,
    int hasBias,
    int biasBatchStride, unsigned int dropThreshold, unsigned int dropSeedLo, unsigned int dropSeedHi, float dropKeepScale)
{
    // gridDim.y is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideY = blockIdx.y; gridStrideY < batch * numHeads; gridStrideY += gridDim.y)
        {
            flash_attention_v2_at(query, key, value, output, softmaxStats, batch, numHeads, seqQ, seqK, headDim, scale, isCausal, attentionBias, hasBias, biasBatchStride, dropThreshold, dropSeedLo, dropSeedHi, dropKeepScale, gridStrideY);
            // Shared memory is reused by the next index; no thread may overwrite it while another still reads it.
            __syncthreads();
        }
}

// ===========================================================================
// FLASH ATTENTION BACKWARD
// Uses shared memory for K/V tiles to reduce global memory reads.
// Grid: (ceil(seqQ/ATTN_BR), batch*numHeads), Block: (ATTN_BR, 1)
// Shared mem: 2 * ATTN_BC * headDim floats
// ===========================================================================

// FlashAttention backward — bit-deterministic variants (issue #382).
// Same split as CUDA: gradq (per bh, qi), gradkv (per bh, ki, d). No atomics.
__device__ __forceinline__ void flash_attention_backward_gradq_deterministic_at(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* output,
    const float* softmaxStats,
    float* gradQuery,
    int batch,
    int numHeads,
    int seqQ,
    int seqK,
    int headDim,
    float scale,
    int isCausal,
    const float* attentionBias,
    int hasBias,
    int biasBatchStride, unsigned int dropThreshold, unsigned int dropSeedLo, unsigned int dropSeedHi, float dropKeepScale, int gridStrideY)
{
    int qi = blockIdx.x * blockDim.x + threadIdx.x;
    int bh = gridStrideY;
    if (qi >= seqQ || bh >= batch * numHeads) return;

    int qOffset = bh * seqQ * headDim + qi * headDim;
    int kOffset = bh * seqK * headDim;
    int vOffset = bh * seqK * headDim;
    int gOffset = bh * seqQ * headDim + qi * headDim;
    int sOffset = bh * seqQ + qi;

    int biasBase = 0;
    if (hasBias) {
        int b = bh / numHeads;
        int h = bh % numHeads;
        biasBase = b * biasBatchStride + h * seqQ * seqK + qi * seqK;
    }

    float logsumexp = softmaxStats[sOffset];

    float doO = 0.0f;
    for (int d = 0; d < headDim; d++) {
        doO += gradOutput[gOffset + d] * output[qOffset + d];
        gradQuery[qOffset + d] = 0.0f;
    }

    for (int ki = 0; ki < seqK; ki++) {
        if (isCausal && ki > qi) continue;

        float score = 0.0f;
        for (int d = 0; d < headDim; d++) {
            score += query[qOffset + d] * key[kOffset + ki * headDim + d];
        }
        score *= scale;
        if (hasBias) score += attentionBias[biasBase + ki];

        float attnWeight = expf(score - logsumexp);

        float doV = 0.0f;
        for (int d = 0; d < headDim; d++) {
            doV += gradOutput[gOffset + d] * value[vOffset + ki * headDim + d];
        }

        float dropZ = attn_drop_factor(dropThreshold, dropSeedLo, dropSeedHi, dropKeepScale, bh, qi, ki);
        float dS = attn_drop_ds_safe(dropThreshold, attnWeight, dropZ, doV, doO, scale,
            gradOutput + gOffset, output + qOffset, value + vOffset + ki * headDim, headDim);

        for (int d = 0; d < headDim; d++) {
            gradQuery[qOffset + d] += dS * key[kOffset + ki * headDim + d];
        }
    }
}
extern ""C"" __global__ __launch_bounds__(256) void flash_attention_backward_gradq_deterministic(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* output,
    const float* softmaxStats,
    float* gradQuery,
    int batch,
    int numHeads,
    int seqQ,
    int seqK,
    int headDim,
    float scale,
    int isCausal,
    const float* attentionBias,
    int hasBias,
    int biasBatchStride, unsigned int dropThreshold, unsigned int dropSeedLo, unsigned int dropSeedHi, float dropKeepScale)
{
    // gridDim.y is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideY = blockIdx.y; gridStrideY < batch * numHeads; gridStrideY += gridDim.y)
        flash_attention_backward_gradq_deterministic_at(gradOutput, query, key, value, output, softmaxStats, gradQuery, batch, numHeads, seqQ, seqK, headDim, scale, isCausal, attentionBias, hasBias, biasBatchStride, dropThreshold, dropSeedLo, dropSeedHi, dropKeepScale, gridStrideY);
}

__device__ __forceinline__ void flash_attention_backward_gradkv_deterministic_at(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* output,
    const float* softmaxStats,
    float* gradKey,
    float* gradValue,
    int batch,
    int numHeads,
    int seqQ,
    int seqK,
    int headDim,
    float scale,
    int isCausal,
    const float* attentionBias,
    int hasBias,
    int biasBatchStride, unsigned int dropThreshold, unsigned int dropSeedLo, unsigned int dropSeedHi, float dropKeepScale, int gridStrideZ)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int ki = blockIdx.y * blockDim.y + threadIdx.y;
    int bh = gridStrideZ;
    if (d >= headDim || ki >= seqK || bh >= batch * numHeads) return;

    int kOffset = bh * seqK * headDim;
    int vOffset = bh * seqK * headDim;
    int qBase = bh * seqQ * headDim;
    int gBase = bh * seqQ * headDim;
    int sBase = bh * seqQ;

    float accV = 0.0f;
    float accK = 0.0f;

    int b = bh / numHeads;
    int h = bh % numHeads;
    int biasHeadBase = hasBias ? (b * biasBatchStride + h * seqQ * seqK) : 0;

    for (int qi = 0; qi < seqQ; qi++) {
        if (isCausal && ki > qi) continue;

        int qOffset = qBase + qi * headDim;
        int gOffset = gBase + qi * headDim;

        float logsumexp = softmaxStats[sBase + qi];
        float score = 0.0f;
        for (int dd = 0; dd < headDim; dd++) {
            score += query[qOffset + dd] * key[kOffset + ki * headDim + dd];
        }
        score *= scale;
        if (hasBias) score += attentionBias[biasHeadBase + qi * seqK + ki];

        float attnWeight = expf(score - logsumexp);

        float doO = 0.0f;
        for (int dd = 0; dd < headDim; dd++) {
            doO += gradOutput[gOffset + dd] * output[qOffset + dd];
        }
        float doV = 0.0f;
        for (int dd = 0; dd < headDim; dd++) {
            doV += gradOutput[gOffset + dd] * value[vOffset + ki * headDim + dd];
        }

        float dropZ = attn_drop_factor(dropThreshold, dropSeedLo, dropSeedHi, dropKeepScale, bh, qi, ki);
        accV += attnWeight * dropZ * gradOutput[gOffset + d];
        float dS = attn_drop_ds_safe(dropThreshold, attnWeight, dropZ, doV, doO, scale,
            gradOutput + gOffset, output + qOffset, value + vOffset + ki * headDim, headDim);
        accK += dS * query[qOffset + d];
    }

    gradValue[vOffset + ki * headDim + d] = accV;
    gradKey[kOffset + ki * headDim + d] = accK;
}
extern ""C"" __global__ __launch_bounds__(256) void flash_attention_backward_gradkv_deterministic(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* output,
    const float* softmaxStats,
    float* gradKey,
    float* gradValue,
    int batch,
    int numHeads,
    int seqQ,
    int seqK,
    int headDim,
    float scale,
    int isCausal,
    const float* attentionBias,
    int hasBias,
    int biasBatchStride, unsigned int dropThreshold, unsigned int dropSeedLo, unsigned int dropSeedHi, float dropKeepScale)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * numHeads; gridStrideZ += gridDim.z)
        flash_attention_backward_gradkv_deterministic_at(gradOutput, query, key, value, output, softmaxStats, gradKey, gradValue, batch, numHeads, seqQ, seqK, headDim, scale, isCausal, attentionBias, hasBias, biasBatchStride, dropThreshold, dropSeedLo, dropSeedHi, dropKeepScale, gridStrideZ);
}

__device__ __forceinline__ void flash_attention_backward_at(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* output,
    const float* softmaxStats,
    float* gradQuery,
    float* gradKey,
    float* gradValue,
    int batch,
    int numHeads,
    int seqQ,
    int seqK,
    int headDim,
    float scale,
    int isCausal,
    const float* attentionBias,
    int hasBias,
    int biasBatchStride, unsigned int dropThreshold, unsigned int dropSeedLo, unsigned int dropSeedHi, float dropKeepScale, int gridStrideY)
{
    int qBase = blockIdx.x * ATTN_BR;
    int qi = qBase + threadIdx.x;
    int bh = gridStrideY;

    if (bh >= batch * numHeads) return;
    if (headDim > MAX_HEAD_DIM) return;

    extern __shared__ float smem[];
    float* Ks = smem;
    float* Vs = smem + ATTN_BC * headDim;

    int kBase = bh * seqK * headDim;
    int vBase = bh * seqK * headDim;

    float logsumexp = 0.0f;
    float doO = 0.0f;
    int qOffset = 0, gOffset = 0;
    int biasBase = 0;

    if (qi < seqQ) {
        qOffset = bh * seqQ * headDim + qi * headDim;
        gOffset = bh * seqQ * headDim + qi * headDim;
        int sOffset = bh * seqQ + qi;
        logsumexp = softmaxStats[sOffset];

        if (hasBias) {
            int b = bh / numHeads;
            int h = bh % numHeads;
            biasBase = b * biasBatchStride + h * seqQ * seqK + qi * seqK;
        }

        for (int d = 0; d < headDim; d++) {
            doO += gradOutput[gOffset + d] * output[qOffset + d];
        }
    }

    for (int kvStart = 0; kvStart < seqK; kvStart += ATTN_BC) {
        int tileSize = min(ATTN_BC, seqK - kvStart);

        if (isCausal && kvStart > qBase + ATTN_BR - 1) break;

        for (int i = threadIdx.x; i < tileSize * headDim; i += ATTN_BR) {
            int row = i / headDim;
            int col = i % headDim;
            Ks[row * headDim + col] = key[kBase + (kvStart + row) * headDim + col];
        }
        for (int i = threadIdx.x; i < tileSize * headDim; i += ATTN_BR) {
            int row = i / headDim;
            int col = i % headDim;
            Vs[row * headDim + col] = value[vBase + (kvStart + row) * headDim + col];
        }
        __syncthreads();

        if (qi < seqQ) {
            for (int t = 0; t < tileSize; t++) {
                int ki = kvStart + t;
                if (isCausal && ki > qi) continue;

                float score = 0.0f;
                for (int d = 0; d < headDim; d++) {
                    score += query[qOffset + d] * Ks[t * headDim + d];
                }
                score *= scale;
                if (hasBias) score += attentionBias[biasBase + ki];

                float attnWeight = expf(score - logsumexp);
                float dropZ = attn_drop_factor(dropThreshold, dropSeedLo, dropSeedHi, dropKeepScale, bh, qi, ki);

                for (int d = 0; d < headDim; d++) {
                    atomicAdd(&gradValue[vBase + ki * headDim + d],
                              attnWeight * dropZ * gradOutput[gOffset + d]);
                }

                float doV = 0.0f;
                for (int d = 0; d < headDim; d++) {
                    doV += gradOutput[gOffset + d] * Vs[t * headDim + d];
                }

                // Range fallback reads V from global memory: the tile in Vs holds the same row.
                float dS = attn_drop_ds_safe(dropThreshold, attnWeight, dropZ, doV, doO, scale,
                    gradOutput + gOffset, output + qOffset, value + vBase + ki * headDim, headDim);

                for (int d = 0; d < headDim; d++) {
                    gradQuery[qOffset + d] += dS * Ks[t * headDim + d];
                }

                for (int d = 0; d < headDim; d++) {
                    atomicAdd(&gradKey[kBase + ki * headDim + d],
                              dS * query[qOffset + d]);
                }
            }
        }
        __syncthreads();
    }
}
extern ""C"" __global__ __launch_bounds__(256) void flash_attention_backward(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* output,
    const float* softmaxStats,
    float* gradQuery,
    float* gradKey,
    float* gradValue,
    int batch,
    int numHeads,
    int seqQ,
    int seqK,
    int headDim,
    float scale,
    int isCausal,
    const float* attentionBias,
    int hasBias,
    int biasBatchStride, unsigned int dropThreshold, unsigned int dropSeedLo, unsigned int dropSeedHi, float dropKeepScale)
{
    // gridDim.y is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideY = blockIdx.y; gridStrideY < batch * numHeads; gridStrideY += gridDim.y)
        {
            flash_attention_backward_at(gradOutput, query, key, value, output, softmaxStats, gradQuery, gradKey, gradValue, batch, numHeads, seqQ, seqK, headDim, scale, isCausal, attentionBias, hasBias, biasBatchStride, dropThreshold, dropSeedLo, dropSeedHi, dropKeepScale, gridStrideY);
            // Shared memory is reused by the next index; no thread may overwrite it while another still reads it.
            __syncthreads();
        }
}

// ===========================================================================
// GROUPED QUERY ATTENTION (GQA)
// Uses online softmax + shared memory. Eliminates float scores[1024] VLA.
// Grid: (ceil(seqQ/ATTN_BR), batch*numQHeads), Block: (ATTN_BR, 1)
// Shared mem: 2 * ATTN_BC * headDim floats
// ===========================================================================

__device__ __forceinline__ void grouped_query_attention_at(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    float* attentionWeights,
    int batch,
    int numQHeads,
    int numKVHeads,
    int queriesPerKV,
    int seqQ,
    int seqK,
    int headDim,
    float scale,
    int isCausal,
    int storeWeights, int gridStrideY)
{
    int qBase = blockIdx.x * ATTN_BR;
    int qi = qBase + threadIdx.x;
    int bqh = gridStrideY;

    if (bqh >= batch * numQHeads) return;
    if (headDim > MAX_HEAD_DIM) return;
    if (queriesPerKV <= 0 || numKVHeads <= 0) return;

    int b = bqh / numQHeads;
    int qh = bqh % numQHeads;
    int kvh = qh / queriesPerKV;
    if (kvh >= numKVHeads) return;

    extern __shared__ float smem[];
    float* Ks = smem;
    float* Vs = smem + ATTN_BC * headDim;

    int kBase = (b * numKVHeads + kvh) * seqK * headDim;
    int vBase = (b * numKVHeads + kvh) * seqK * headDim;

    // Causal with a KV-cache offset: query row qi is at absolute position qi + (seqK - seqQ),
    // matching scaled_dot_product_attention above and ScaledDotProductAttentionGqa on the CPU
    // engine. seqQ == seqK makes the offset zero and prefill is unchanged; a decode step
    // (seqQ = 1 < seqK) attends to the whole cached prefix rather than to key 0 alone.
    int qPos = qi + (seqK - seqQ);

    float rowMax = -INFINITY;
    float rowSum = 0.0f;
    float outAcc[MAX_HEAD_DIM];
    for (int d = 0; d < headDim; d++) outAcc[d] = 0.0f;

    for (int kvStart = 0; kvStart < seqK; kvStart += ATTN_BC) {
        int tileSize = min(ATTN_BC, seqK - kvStart);

        // The last query of this block sits at absolute position qBase + ATTN_BR - 1 + (seqK - seqQ),
        // so no later tile can be visible to any thread. Written from block-uniform terms rather than
        // from the per-thread qPos: this break precedes __syncthreads() below and must not diverge.
        if (isCausal && kvStart > qBase + ATTN_BR - 1 + (seqK - seqQ)) break;

        for (int i = threadIdx.x; i < tileSize * headDim; i += ATTN_BR) {
            int row = i / headDim;
            int col = i % headDim;
            Ks[row * headDim + col] = key[kBase + (kvStart + row) * headDim + col];
        }
        for (int i = threadIdx.x; i < tileSize * headDim; i += ATTN_BR) {
            int row = i / headDim;
            int col = i % headDim;
            Vs[row * headDim + col] = value[vBase + (kvStart + row) * headDim + col];
        }
        __syncthreads();

        if (qi < seqQ) {
            int qOffset = bqh * seqQ * headDim + qi * headDim;

            for (int t = 0; t < tileSize; t++) {
                int ki = kvStart + t;
                if (isCausal && ki > qPos) continue;

                float score = 0.0f;
                for (int d = 0; d < headDim; d++) {
                    score += query[qOffset + d] * Ks[t * headDim + d];
                }
                score *= scale;

                float newMax = fmaxf(rowMax, score);
                float rescale = expf(rowMax - newMax);
                float expScore = expf(score - newMax);
                rowSum = rowSum * rescale + expScore;

                for (int d = 0; d < headDim; d++) {
                    outAcc[d] = outAcc[d] * rescale + expScore * Vs[t * headDim + d];
                }
                rowMax = newMax;
            }
        }
        __syncthreads();
    }

    if (qi < seqQ) {
        int oOffset = bqh * seqQ * headDim + qi * headDim;
        float invSum = (rowSum > 0.0f) ? (1.0f / rowSum) : 0.0f;
        for (int d = 0; d < headDim; d++) {
            output[oOffset + d] = outAcc[d] * invSum;
        }

        if (storeWeights) {
            float logsumexp = rowMax + logf(fmaxf(rowSum, 1e-20f));
            int wOffset = bqh * seqQ * seqK + qi * seqK;
            int qOffset = bqh * seqQ * headDim + qi * headDim;
            for (int ki = 0; ki < seqK; ki++) {
                if (isCausal && ki > qPos) {
                    attentionWeights[wOffset + ki] = 0.0f;
                    continue;
                }
                float score = 0.0f;
                for (int d = 0; d < headDim; d++) {
                    score += query[qOffset + d] * key[kBase + ki * headDim + d];
                }
                score *= scale;
                attentionWeights[wOffset + ki] = expf(score - logsumexp);
            }
        }
    }
}
extern ""C"" __global__ __launch_bounds__(256) void grouped_query_attention(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    float* attentionWeights,
    int batch,
    int numQHeads,
    int numKVHeads,
    int queriesPerKV,
    int seqQ,
    int seqK,
    int headDim,
    float scale,
    int isCausal,
    int storeWeights)
{
    // gridDim.y is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideY = blockIdx.y; gridStrideY < batch * numQHeads; gridStrideY += gridDim.y)
        {
            grouped_query_attention_at(query, key, value, output, attentionWeights, batch, numQHeads, numKVHeads, queriesPerKV, seqQ, seqK, headDim, scale, isCausal, storeWeights, gridStrideY);
            // Shared memory is reused by the next index; no thread may overwrite it while another still reads it.
            __syncthreads();
        }
}

// ===========================================================================
// GQA BACKWARD
// Uses shared memory for K/V tiles. Eliminates float gradWeights[1024] VLA.
// Grid: (ceil(seqQ/ATTN_BR), batch*numQHeads), Block: (ATTN_BR, 1)
// Shared mem: 2 * ATTN_BC * headDim floats
// ===========================================================================

// GQA backward — bit-deterministic variants (issue #382).
__device__ __forceinline__ void grouped_query_attention_backward_gradq_deterministic_at(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* attentionWeights,
    float* gradQuery,
    int batch,
    int numQHeads,
    int numKVHeads,
    int queriesPerKV,
    int seqQ,
    int seqK,
    int headDim,
    float scale, int gridStrideY)
{
    int qi = blockIdx.x * blockDim.x + threadIdx.x;
    int bqh = gridStrideY;
    if (qi >= seqQ || bqh >= batch * numQHeads) return;

    int b = bqh / numQHeads;
    int qh = bqh % numQHeads;
    int kvh = qh / queriesPerKV;

    int qOffset = bqh * seqQ * headDim + qi * headDim;
    int kOffset = (b * numKVHeads + kvh) * seqK * headDim;
    int vOffset = (b * numKVHeads + kvh) * seqK * headDim;
    int gOffset = bqh * seqQ * headDim + qi * headDim;
    int wOffset = bqh * seqQ * seqK + qi * seqK;

    float dotProduct = 0.0f;
    for (int dd = 0; dd < headDim; dd++) gradQuery[qOffset + dd] = 0.0f;
    for (int ki = 0; ki < seqK; ki++) {
        float w = attentionWeights[wOffset + ki];
        float gw = 0.0f;
        for (int dd = 0; dd < headDim; dd++) {
            gw += gradOutput[gOffset + dd] * value[vOffset + ki * headDim + dd];
        }
        dotProduct += w * gw;
    }

    for (int ki = 0; ki < seqK; ki++) {
        float w = attentionWeights[wOffset + ki];
        float gw = 0.0f;
        for (int dd = 0; dd < headDim; dd++) {
            gw += gradOutput[gOffset + dd] * value[vOffset + ki * headDim + dd];
        }
        float gradScore = w * (gw - dotProduct) * scale;
        for (int dd = 0; dd < headDim; dd++) {
            gradQuery[qOffset + dd] += gradScore * key[kOffset + ki * headDim + dd];
        }
    }
}
extern ""C"" __global__ __launch_bounds__(256) void grouped_query_attention_backward_gradq_deterministic(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* attentionWeights,
    float* gradQuery,
    int batch,
    int numQHeads,
    int numKVHeads,
    int queriesPerKV,
    int seqQ,
    int seqK,
    int headDim,
    float scale)
{
    // gridDim.y is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideY = blockIdx.y; gridStrideY < batch * numQHeads; gridStrideY += gridDim.y)
        grouped_query_attention_backward_gradq_deterministic_at(gradOutput, query, key, value, attentionWeights, gradQuery, batch, numQHeads, numKVHeads, queriesPerKV, seqQ, seqK, headDim, scale, gridStrideY);
}

__device__ __forceinline__ void grouped_query_attention_backward_gradkv_deterministic_at(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* attentionWeights,
    float* gradKey,
    float* gradValue,
    int batch,
    int numQHeads,
    int numKVHeads,
    int queriesPerKV,
    int seqQ,
    int seqK,
    int headDim,
    float scale, int gridStrideZ)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int ki = blockIdx.y * blockDim.y + threadIdx.y;
    int bkvh = gridStrideZ;
    if (d >= headDim || ki >= seqK || bkvh >= batch * numKVHeads) return;

    int b = bkvh / numKVHeads;
    int kvh = bkvh % numKVHeads;
    int kvOffsetBase = bkvh * seqK * headDim;

    float accV = 0.0f;
    float accK = 0.0f;

    for (int qhOff = 0; qhOff < queriesPerKV; qhOff++) {
        int qh = kvh * queriesPerKV + qhOff;
        if (qh >= numQHeads) break;
        int bqh = b * numQHeads + qh;
        int qheadBase = bqh * seqQ * headDim;
        int wheadBase = bqh * seqQ * seqK;

        for (int qi = 0; qi < seqQ; qi++) {
            int qOffset = qheadBase + qi * headDim;
            int gOffset = qOffset;
            int wOffset = wheadBase + qi * seqK;

            float weight = attentionWeights[wOffset + ki];

            float dotProduct = 0.0f;
            for (int kj = 0; kj < seqK; kj++) {
                float wj = attentionWeights[wOffset + kj];
                float gwj = 0.0f;
                for (int dd = 0; dd < headDim; dd++) {
                    gwj += gradOutput[gOffset + dd] * value[kvOffsetBase + kj * headDim + dd];
                }
                dotProduct += wj * gwj;
            }
            float gw = 0.0f;
            for (int dd = 0; dd < headDim; dd++) {
                gw += gradOutput[gOffset + dd] * value[kvOffsetBase + ki * headDim + dd];
            }
            float gradScore = weight * (gw - dotProduct) * scale;

            accV += weight * gradOutput[gOffset + d];
            accK += gradScore * query[qOffset + d];
        }
    }

    gradValue[kvOffsetBase + ki * headDim + d] = accV;
    gradKey[kvOffsetBase + ki * headDim + d] = accK;
}
extern ""C"" __global__ __launch_bounds__(256) void grouped_query_attention_backward_gradkv_deterministic(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* attentionWeights,
    float* gradKey,
    float* gradValue,
    int batch,
    int numQHeads,
    int numKVHeads,
    int queriesPerKV,
    int seqQ,
    int seqK,
    int headDim,
    float scale)
{
    // gridDim.z is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideZ = blockIdx.z; gridStrideZ < batch * numKVHeads; gridStrideZ += gridDim.z)
        grouped_query_attention_backward_gradkv_deterministic_at(gradOutput, query, key, value, attentionWeights, gradKey, gradValue, batch, numQHeads, numKVHeads, queriesPerKV, seqQ, seqK, headDim, scale, gridStrideZ);
}

__device__ __forceinline__ void grouped_query_attention_backward_at(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* attentionWeights,
    float* gradQuery,
    float* gradKey,
    float* gradValue,
    int batch,
    int numQHeads,
    int numKVHeads,
    int queriesPerKV,
    int seqQ,
    int seqK,
    int headDim,
    float scale, int gridStrideY)
{
    int qBase = blockIdx.x * ATTN_BR;
    int qi = qBase + threadIdx.x;
    int bqh = gridStrideY;

    if (bqh >= batch * numQHeads) return;
    if (headDim > MAX_HEAD_DIM) return;
    if (queriesPerKV <= 0 || numKVHeads <= 0) return;

    int b_idx = bqh / numQHeads;
    int qh = bqh % numQHeads;
    int kvh = qh / queriesPerKV;
    if (kvh >= numKVHeads) return;

    extern __shared__ float smem[];
    float* Ks = smem;
    float* Vs = smem + ATTN_BC * headDim;

    int kBase = (b_idx * numKVHeads + kvh) * seqK * headDim;
    int vBase = (b_idx * numKVHeads + kvh) * seqK * headDim;

    float dotWgW = 0.0f;
    int qOffset = 0, gOffset = 0, wOffset = 0;

    if (qi < seqQ) {
        qOffset = bqh * seqQ * headDim + qi * headDim;
        gOffset = bqh * seqQ * headDim + qi * headDim;
        wOffset = bqh * seqQ * seqK + qi * seqK;
    }

    // First pass: compute dot(weights, gradWeights) using tiles
    // All threads participate in cooperative loads and barriers
    for (int kvStart = 0; kvStart < seqK; kvStart += ATTN_BC) {
        int tileSize = min(ATTN_BC, seqK - kvStart);

        for (int i = threadIdx.x; i < tileSize * headDim; i += ATTN_BR) {
            int row = i / headDim;
            int col = i % headDim;
            Vs[row * headDim + col] = value[vBase + (kvStart + row) * headDim + col];
        }
        __syncthreads();

        if (qi < seqQ) {
            for (int t = 0; t < tileSize; t++) {
                int ki = kvStart + t;
                float weight = attentionWeights[wOffset + ki];
                float gw = 0.0f;
                for (int d = 0; d < headDim; d++) {
                    gw += gradOutput[gOffset + d] * Vs[t * headDim + d];
                }
                dotWgW += weight * gw;
            }
        }
        __syncthreads();
    }

    // Second pass: compute actual gradients using tiles
    for (int kvStart = 0; kvStart < seqK; kvStart += ATTN_BC) {
        int tileSize = min(ATTN_BC, seqK - kvStart);

        for (int i = threadIdx.x; i < tileSize * headDim; i += ATTN_BR) {
            int row = i / headDim;
            int col = i % headDim;
            Ks[row * headDim + col] = key[kBase + (kvStart + row) * headDim + col];
        }
        for (int i = threadIdx.x; i < tileSize * headDim; i += ATTN_BR) {
            int row = i / headDim;
            int col = i % headDim;
            Vs[row * headDim + col] = value[vBase + (kvStart + row) * headDim + col];
        }
        __syncthreads();

        if (qi < seqQ) {
            for (int t = 0; t < tileSize; t++) {
                int ki = kvStart + t;
                float weight = attentionWeights[wOffset + ki];

                float gw = 0.0f;
                for (int d = 0; d < headDim; d++) {
                    gw += gradOutput[gOffset + d] * Vs[t * headDim + d];
                }

                float gradScore = weight * (gw - dotWgW) * scale;

                for (int d = 0; d < headDim; d++) {
                    atomicAdd(&gradValue[vBase + ki * headDim + d],
                              weight * gradOutput[gOffset + d]);
                }

                for (int d = 0; d < headDim; d++) {
                    gradQuery[qOffset + d] += gradScore * Ks[t * headDim + d];
                }

                for (int d = 0; d < headDim; d++) {
                    atomicAdd(&gradKey[kBase + ki * headDim + d],
                              gradScore * query[qOffset + d]);
                }
            }
        }
        __syncthreads();
    }
}
extern ""C"" __global__ __launch_bounds__(256) void grouped_query_attention_backward(
    const float* gradOutput,
    const float* query,
    const float* key,
    const float* value,
    const float* attentionWeights,
    float* gradQuery,
    float* gradKey,
    float* gradValue,
    int batch,
    int numQHeads,
    int numKVHeads,
    int queriesPerKV,
    int seqQ,
    int seqK,
    int headDim,
    float scale)
{
    // gridDim.y is capped at 65535; the host clamps it and this loop covers the rest.
    for (int gridStrideY = blockIdx.y; gridStrideY < batch * numQHeads; gridStrideY += gridDim.y)
        {
            grouped_query_attention_backward_at(gradOutput, query, key, value, attentionWeights, gradQuery, gradKey, gradValue, batch, numQHeads, numKVHeads, queriesPerKV, seqQ, seqK, headDim, scale, gridStrideY);
            // Shared memory is reused by the next index; no thread may overwrite it while another still reads it.
            __syncthreads();
        }
}

// ===========================================================================
// FLASH ATTENTION FORWARD (Compatibility version without stats)
// Same tiled shared-memory approach. Fixed double expf computation.
// Grid: (ceil(seqLen/ATTN_BR), batch*numHeads), Block: (ATTN_BR, 1)
// Shared mem: 2 * ATTN_BC * headDim floats
// ===========================================================================

extern ""C"" __global__ __launch_bounds__(256) void flash_attention_forward(
    const float* query,
    const float* key,
    const float* value,
    float* output,
    int batch,
    int numHeads,
    int seqLen,
    int headDim,
    float scale,
    int isCausal)
{
    int qBase = blockIdx.x * ATTN_BR;
    int qi = qBase + threadIdx.x;
    int bh = blockIdx.y;

    if (bh >= batch * numHeads) return;
    if (headDim > MAX_HEAD_DIM) return;

    extern __shared__ float forwardSmem[];   // not smem: the device helpers above declare smem with C++ linkage, and this C-linkage kernel's would clash
    float* Ks = forwardSmem;
    float* Vs = forwardSmem + ATTN_BC * headDim;

    int kBase = bh * seqLen * headDim;
    int vBase = bh * seqLen * headDim;

    float rowMax = -INFINITY;
    float rowSum = 0.0f;
    float outAcc[MAX_HEAD_DIM];
    for (int d = 0; d < headDim; d++) outAcc[d] = 0.0f;

    for (int kvStart = 0; kvStart < seqLen; kvStart += ATTN_BC) {
        int tileSize = min(ATTN_BC, seqLen - kvStart);

        if (isCausal && kvStart > qBase + ATTN_BR - 1) break;

        for (int i = threadIdx.x; i < tileSize * headDim; i += ATTN_BR) {
            int row = i / headDim;
            int col = i % headDim;
            Ks[row * headDim + col] = key[kBase + (kvStart + row) * headDim + col];
        }
        for (int i = threadIdx.x; i < tileSize * headDim; i += ATTN_BR) {
            int row = i / headDim;
            int col = i % headDim;
            Vs[row * headDim + col] = value[vBase + (kvStart + row) * headDim + col];
        }
        __syncthreads();

        if (qi < seqLen) {
            int qOffset = bh * seqLen * headDim + qi * headDim;

            for (int t = 0; t < tileSize; t++) {
                int ki = kvStart + t;
                if (isCausal && ki > qi) continue;

                float score = 0.0f;
                for (int d = 0; d < headDim; d++) {
                    score += query[qOffset + d] * Ks[t * headDim + d];
                }
                score *= scale;

                float newMax = fmaxf(rowMax, score);
                float rescale = expf(rowMax - newMax);
                float expScore = expf(score - newMax);
                rowSum = rowSum * rescale + expScore;

                for (int d = 0; d < headDim; d++) {
                    outAcc[d] = outAcc[d] * rescale + expScore * Vs[t * headDim + d];
                }
                rowMax = newMax;
            }
        }
        __syncthreads();
    }

    if (qi < seqLen) {
        int oOffset = bh * seqLen * headDim + qi * headDim;
        float invSum = (rowSum > 0.0f) ? (1.0f / rowSum) : 0.0f;
        for (int d = 0; d < headDim; d++) {
            output[oOffset + d] = outAcc[d] * invSum;
        }
    }
}

// ===========================================================================
// FUSED ROTARY POSITION EMBEDDING (RoPE) - interleaved (GPT-NeoX / LLaMA / GGML)
// One thread per (row, pair). cos/sin are [maxSeq, headDim/2], indexed by absolute position.
// ===========================================================================
extern ""C"" __global__ void rope_interleaved(
    const float* __restrict__ input,      // [rows * headDim]
    const float* __restrict__ cosCache,   // [maxSeq * halfDim]
    const float* __restrict__ sinCache,   // [maxSeq * halfDim]
    float* __restrict__ output,           // [rows * headDim]
    int rows,
    int headDim,
    int seqLen,
    int startPosition)
{
    int halfDim = headDim / 2;
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= rows * halfDim) return;

    int i = g % halfDim;
    int row = g / halfDim;
    int s = row % seqLen;
    int pos = startPosition + s;
    int baseIdx = row * headDim;
    int cacheIdx = pos * halfDim + i;

    float c = cosCache[cacheIdx];
    float sn = sinCache[cacheIdx];
    float xEven = input[baseIdx + 2 * i];
    float xOdd = input[baseIdx + 2 * i + 1];
    output[baseIdx + 2 * i] = xEven * c - xOdd * sn;
    output[baseIdx + 2 * i + 1] = xEven * sn + xOdd * c;
}
";
    }

    public static string[] GetKernelNames()
    {
        return new[]
        {
            "scaled_dot_product_attention",
            "flash_attention_v2",
            "flash_attention_backward",
            "flash_attention_backward_gradq_deterministic",
            "flash_attention_backward_gradkv_deterministic",
            "grouped_query_attention",
            "grouped_query_attention_backward",
            "grouped_query_attention_backward_gradq_deterministic",
            "grouped_query_attention_backward_gradkv_deterministic",
            "flash_attention_forward",
            "rope_interleaved"
        };
    }
}
