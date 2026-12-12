// Copyright (c) CrowdTrainer LLC. All rights reserved.
// GPU kernels for attention operations including standard attention, FlashAttention, and GQA.

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels
{
    /// <summary>
    /// GPU kernels for attention mechanisms used in transformer architectures.
    /// Includes ScaledDotProductAttention, FlashAttention, and GroupedQueryAttention.
    /// </summary>
    internal static class AttentionKernels
    {
        /// <summary>
        /// Gets all attention kernel sources.
        /// </summary>
        public static string GetSource()
        {
            return @"
// ===========================================================================
// COMPATIBILITY DEFINITIONS
// OpenCL compatibility - define NEGATIVE_INFINITY as explicit float constant
// (avoids issues with -INFINITY macro on some OpenCL drivers)
// ===========================================================================
#define NEGATIVE_INFINITY (-3.402823466e+38f)

// Fused attention dropout (AiDotNet.Tensors.Engines.Autodiff.AttentionDropoutMask): weight (row, col) of attention
// slice b*heads + h survives when a 32-bit hash of the seed and those indices reaches dropThreshold (rate * 2^32).
// The forward and the backward regenerate the same mask; every backend carries this same hash.
inline uint attn_drop_mix(uint x) {
    x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13; x *= 0xC2B2AE35u; x ^= x >> 16; return x;
}
inline uint attn_drop_hash(uint lo, uint hi, int slice, int row, int col) {
    uint h = lo ^ attn_drop_mix(hi + (uint)slice * 0x9E3779B1u);
    h = attn_drop_mix(h ^ ((uint)row * 0x85EBCA77u));
    return attn_drop_mix(h ^ ((uint)col * 0xC2B2AE3Du));
}
inline float attn_drop_keep(uint thr, uint lo, uint hi, int slice, int row, int col) {
    return (thr == 0u || attn_drop_hash(lo, hi, slice, row, col) >= thr) ? 1.0f : 0.0f;
}
inline float attn_drop_factor(uint thr, uint lo, uint hi, float keepScale, int slice, int row, int col) {
    return thr == 0u ? 1.0f : (attn_drop_hash(lo, hi, slice, row, col) >= thr ? keepScale : 0.0f);
}
// dS = P (Z dP - D) scale with dropout on: the probability meets the keep scale first, since Z dP alone can
// overflow where P Z dP - P D is in range, and a dropped key's dP never enters (Inf * 0 is NaN). Exactly
// P (dP - D) scale with dropout off.
inline float attn_drop_ds(uint thr, float p, float z, float dp, float d, float scale) {
    return thr == 0u ? p * (dp - d) * scale : ((z > 0.0f ? (p * z) * dp : 0.0f) - p * d) * scale;
}

// ---------------------------------------------------------------------------------------------------------------
// Range-safe arithmetic for the dropout path (dropout ON only; dropout off keeps the plain expressions above).
// Finite by construction: no Inf/NaN is produced or tested (these kernels build with finite-math-only flags). Values
// that can leave float range are carried as (mantissa, int exponent); every power of two is built from its exponent
// bits with the exponent clamped to [-126, 127], and a larger shift is applied in steps. Power-of-two scaling is exact
// barring underflow, and an operand is scaled only once its magnitude reaches 2^(cap+1), so ordinary values take
// bitwise the plain arithmetic.
// ---------------------------------------------------------------------------------------------------------------
inline float rs_pow2(int k) { return as_float((uint)(clamp(k, -126, 127) + 127) << 23); }
// floor(log2 |x|) of a normal x from its exponent bits; -127 for zero and subnormals.
inline int rs_exp(float x) { return (int)((as_uint(x) >> 23) & 0xFFu) - 127; }
// frexp from the bits: x = rs_mant(x) * 2^rs_mexp(x), |rs_mant| in [0.5, 1); zero and subnormals pass unchanged.
inline float rs_mant(float x) { uint b = as_uint(x); return ((b >> 23) & 0xFFu) == 0u ? x : as_float((b & 0x807FFFFFu) | 0x3F000000u); }
inline int rs_mexp(float x) { uint e = (as_uint(x) >> 23) & 0xFFu; return e == 0u ? 0 : (int)e - 126; }
// x * 2^k: on the exponent bits when x and the result are normal floats (so no fast-math reassociation can move the
// shift onto another factor), otherwise by multiplication in steps of at most 2^127 / 2^-126 (k is bounded first:
// beyond +-320 the result has left float range anyway).
inline float rs_scale(float x, int k) {
    uint b = as_uint(x);
    int e = (int)((b >> 23) & 0xFFu), ne = e + k;
    if (e != 0 && e != 255 && ne >= 1 && ne <= 254) return as_float((b & 0x807FFFFFu) | ((uint)ne << 23));
    k = clamp(k, -320, 320);
    for (int i = 0; i < 3 && k > 127; i++) { x *= rs_pow2(127); k -= 127; }
    for (int i = 0; i < 3 && k < -126; i++) { x *= rs_pow2(-126); k += 126; }
    return x * rs_pow2(k);
}
// x * 2^-a for a >= 0 on the exponent bits (exact; a result below the normal range flushes to a signed zero).
inline float rs_down(float x, int a) {
    uint b = as_uint(x);
    int e = (int)((b >> 23) & 0xFFu);
    if (a <= 0) return x;
    return e - a >= 1 ? as_float(b - ((uint)a << 23)) : as_float(b & 0x80000000u);
}
// Down-shift for a dot operand whose largest magnitude is maxAbs: 0 unless maxAbs >= 2^(cap+1).
inline int rs_shift(float maxAbs, int cap) { return max(0, rs_exp(maxAbs) - cap); }
inline float rs_maxabs(__global const float* x, int n) { float m = 0.0f; for (int c = 0; c < n; c++) m = fmax(m, fabs(x[c])); return m; }
// Operand cap: with both operands below 2^(cap+1), the n = headDim products and their sum stay below 2^(2 cap + 2 + log2 n)
// <= 2^124 (headDim <= 4096 here).
#define RS_DOT_CAP 55
// x . y with x scaled by 2^-ax and y by 2^-ay, returned as mantissa with *e = ax + ay + the sum's exponent.
inline float rs_dot(__global const float* x, int ax, __global const float* y, int ay, int n, int* e) {
    float s = 0.0f;
    for (int c = 0; c < n; c++) s += rs_down(x[c], ax) * rs_down(y[c], ay);
    *e = ax + ay + rs_mexp(s);
    return rs_mant(s);
}
// dS = ((P Z) dP - P D) scale from dP = dpm 2^dpe and D = dm 2^de (mantissas in [0.5, 1)), as mantissa with *e. The
// terms are aligned on the larger exponent (the smaller scaled down) and the scale is folded as its own mantissa and
// exponent; a dropped key (kept = 0) contributes no dP term.
inline float rs_drop_ds(int kept, float p, float z, float dpm, int dpe, float dm, int de, float scale, int* e) {
    float a = kept ? (p * z) * dpm : 0.0f, b = p * dm;
    int big = a == 0.0f ? de : (b == 0.0f ? dpe : max(dpe, de));
    float r = (rs_scale(a, dpe - big) - rs_scale(b, de - big)) * rs_mant(scale);
    *e = big + rs_mexp(scale) + rs_mexp(r);
    return rs_mant(r);
}
// One gradient contribution dS * x with dS = dsm 2^dse (|dsm| < 1, so dsm * x stays finite), restored stepwise.
inline float rs_contrib(float dsm, int dse, float x) { return rs_scale(dsm * x, dse); }
// Accumulator shift for the dropout forward: s = ceil(log2 seqK) + 1, so seqK weights <= 1 times 2^-s sum below 1/2.
inline int rs_acc_shift(int seqK) { int s = 1; while ((1 << (s - 1)) < seqK && s < 64) s++; return s; }
// The dropout forward's output from the 2^-s-scaled mean m (|m| <= max|V| / 2): (m 2^s) keepScale when that is clearly
// in range; otherwise decided with finite comparisons against limit = FLT_MAX / (2^s keepScale) and the forward error
// bound gamma * sAbs (sAbs = sum (w / l) |v| 2^-s): beyond the band it is the genuinely overflowing product, inside it
// the exact output is within the computation's error of FLT_MAX and saturates to +-FLT_MAX.
inline float rs_drop_out(float m, int s, float keepScale, float limit, float gammaS) {
    float am = fabs(m);
    if (am <= limit * (1.0f - 9.5367431640625e-07f) || am - gammaS > limit) return (m * rs_pow2(s)) * keepScale;
    return copysign(FLT_MAX, m);
}
// gamma: a generous bound on the forward's relative error against sAbs: n-term summation (2n ulp, the online rescales
// included) plus fast-math exp (at most a few hundred ulp over the exp range), divide and the limit itself (512 ulp).
inline float rs_drop_gamma(int seqK) { return (float)(2 * seqK + 512) * 1.1920928955078125e-07f; }
// The dropout backward's per-row terms: aG the dO shift, D = dO . O as mantissa with *e.
inline int rs_row_shift(__global const float* x, int n) { return rs_shift(rs_maxabs(x, n), RS_DOT_CAP); }
inline float rs_drop_row_d(__global const float* dO, int aG, __global const float* o, int n, int* e) {
    return rs_dot(dO, aG, o, rs_row_shift(o, n), n, e);
}
// dS of one key with dropout on, as mantissa with *e: a kept key's dP = dO . v is reformed range-safely; a dropped
// key's dP is never formed.
inline float rs_drop_key_ds(float p, float z, __global const float* dO, int aG, __global const float* v, int n,
    float dm, int de, float scale, int* e) {
    int kept = z > 0.0f, dpe = 0;
    float dpm = kept ? rs_dot(dO, aG, v, rs_row_shift(v, n), n, &dpe) : 0.0f;
    return rs_drop_ds(kept, p, z, dpm, dpe, dm, de, scale, e);
}

// Atomic add for float (not natively supported in OpenCL, uses CAS loop)
inline void atomic_add_float(__global float* addr, float val) {
    union {
        unsigned int u32;
        float f32;
    } next, expected, current;
    current.f32 = *addr;
    do {
        expected.f32 = current.f32;
        next.f32 = expected.f32 + val;
        current.u32 = atomic_cmpxchg((volatile __global unsigned int*)addr,
                                      expected.u32, next.u32);
    } while (current.u32 != expected.u32);
}

// ===========================================================================
// SCALED DOT-PRODUCT ATTENTION
// ===========================================================================

// Standard scaled dot-product attention
// Output: attention(Q, K, V) = softmax(Q @ K^T / scale) @ V
__kernel void scaled_dot_product_attention(
    __global const float* query,      // [batch * heads * seqQ * headDim]
    __global const float* key,        // [batch * heads * seqK * headDim]
    __global const float* value,      // [batch * heads * seqK * headDim]
    __global float* output,           // [batch * heads * seqQ * headDim]
    __global float* attentionWeights, // [batch * heads * seqQ * seqK] (optional)
    __global const float* mask,       // shared [seqQ * seqK] or full [batch * heads * seqQ * seqK]
    const int batch,
    const int numHeads,
    const int seqQ,
    const int seqK,
    const int headDim,
    const float scale,
    const int isCausal,
    const int maskMode,
    const int storeWeights,
    const float softcap,
    const int numKVHeads)  // Grouped-Query Attention: <numHeads shares each KV head; == numHeads for MHA.
{
    const int row = get_global_id(0);
    if (row >= batch * numHeads * seqQ) return;

    const int qi = row % seqQ;
    const int bh = row / seqQ;
    const int qOffset = row * headDim;
    // GQA: map query head -> shared KV head. bh = b*numHeads + h; kvHead = h / (numHeads/numKVHeads);
    // the K/V slab for this row lives at (b*numKVHeads + kvHead). numKVHeads==numHeads collapses to bh.
    const int b = bh / numHeads;
    const int h = bh - b * numHeads;
    const int kvGroup = numHeads / numKVHeads;
    const int bkvh = b * numKVHeads + (h / kvGroup);
    const int kOffset = bkvh * seqK * headDim;
    const int vOffset = bkvh * seqK * headDim;
    const int wOffset = row * seqK;
    const int maskOffset = (maskMode == 2 ? bh * seqQ * seqK : 0) + qi * seqK;
    // Causal with a KV-cache offset: query row qi sits at absolute position qi + (seqK - seqQ), so it may
    // attend to keys up to there. seqQ==seqK (prefill) collapses this to the standard ki > qi; a decode step
    // (seqQ=1 < seqK) correctly attends to the whole cached prefix instead of only key 0.
    const int qPos = qi + (seqK - seqQ);

    // Attention-logit soft-cap (Gemma-2): softcap * tanh((score*scale)/softcap); softcap<=0 disables.
    #define ATTN_LOGIT(sc) (softcap > 0.0f ? softcap * tanh(((sc) * scale) / softcap) : (sc) * scale)

    // Compute attention scores and find max for numerical stability
    float maxScore = NEGATIVE_INFINITY;
    for (int ki = 0; ki < seqK; ki++) {
        if ((isCausal && ki > qPos) || (maskMode != 0 && mask[maskOffset + ki] == 0.0f)) continue;

        float score = 0.0f;
        for (int d = 0; d < headDim; d++) {
            score += query[qOffset + d] * key[kOffset + ki * headDim + d];
        }
        score = ATTN_LOGIT(score);
        maxScore = fmax(maxScore, score);
    }

    float sumExp = 0.0f;
    for (int ki = 0; ki < seqK; ki++) {
        if ((isCausal && ki > qPos) || (maskMode != 0 && mask[maskOffset + ki] == 0.0f)) continue;

        float score = 0.0f;
        for (int d = 0; d < headDim; d++) {
            score += query[qOffset + d] * key[kOffset + ki * headDim + d];
        }
        score = ATTN_LOGIT(score);

        sumExp += exp(score - maxScore);
    }

    const float invSum = sumExp > 0.0f ? 1.0f / sumExp : 0.0f;
    if (storeWeights) {
        for (int ki = 0; ki < seqK; ki++) {
            float weight = 0.0f;
            if (!((isCausal && ki > qPos) || (maskMode != 0 && mask[maskOffset + ki] == 0.0f))) {
                float score = 0.0f;
                for (int inner = 0; inner < headDim; inner++) {
                    score += query[qOffset + inner] * key[kOffset + ki * headDim + inner];
                }
                weight = exp(ATTN_LOGIT(score) - maxScore) * invSum;
            }
            attentionWeights[wOffset + ki] = weight;
        }
    }

    for (int d = 0; d < headDim; d++) {
        float val = 0.0f;
        for (int ki = 0; ki < seqK; ki++) {
            if ((isCausal && ki > qPos) || (maskMode != 0 && mask[maskOffset + ki] == 0.0f)) continue;
            float score = 0.0f;
            for (int inner = 0; inner < headDim; inner++) {
                score += query[qOffset + inner] * key[kOffset + ki * headDim + inner];
            }
            float weight = exp(ATTN_LOGIT(score) - maxScore) * invSum;
            val += weight * value[vOffset + ki * headDim + d];
        }
        output[qOffset + d] = val;
    }
    #undef ATTN_LOGIT
}

// ===========================================================================
// FLASH ATTENTION V2
// Memory-efficient attention using online softmax and tiling
// ===========================================================================

// Block size for tiling (adjust based on GPU shared memory)
#define FLASH_BLOCK_SIZE 64

__kernel void flash_attention_v2(
    __global const float* query,          // [batch * heads * seqQ * headDim]
    __global const float* key,            // [batch * heads * seqK * headDim]
    __global const float* value,          // [batch * heads * seqK * headDim]
    __global float* output,               // [batch * heads * seqQ * headDim]
    __global float* softmaxStats,         // [batch * heads * seqQ] (log-sum-exp)
    const int batch,
    const int numHeads,
    const int seqQ,
    const int seqK,
    const int headDim,
    const float scale,
    const int isCausal,
    __global const float* attentionBias,  // optional bias (pass dummy buffer if unused)
    const int hasBias,
    const int biasBatchStride,
    const uint dropThreshold, const uint dropSeedLo, const uint dropSeedHi, const float dropKeepScale)
{
    const int bh = get_global_id(1);  // batch * head index
    const int qi = get_global_id(0);  // query position

    if (bh >= batch * numHeads || qi >= seqQ) return;

    // Offsets
    const int qOffset = bh * seqQ * headDim + qi * headDim;
    const int kOffset = bh * seqK * headDim;
    const int vOffset = bh * seqK * headDim;
    const int oOffset = bh * seqQ * headDim + qi * headDim;
    const int sOffset = bh * seqQ + qi;

    // Bias offset base
    int biasBase = 0;
    if (hasBias) {
        const int b = bh / numHeads;
        const int h = bh % numHeads;
        biasBase = b * biasBatchStride + h * seqQ * seqK + qi * seqK;
    }

    // Initialize accumulators for online softmax
    float rowMax = NEGATIVE_INFINITY;
    float rowSum = 0.0f;
    // Dropout on: each kept weight is scaled by 2^-accShift so the accumulator stays below max |V| / 2 (exactly 1 with
    // dropout off).
    const int accShift = dropThreshold != 0u ? rs_acc_shift(seqK) : 0;
    const float accDown = dropThreshold != 0u ? rs_pow2(-accShift) : 1.0f;

    // Initialize output to zero
    float outAcc[128]; // Max headDim supported
    for (int d = 0; d < headDim; d++) {
        outAcc[d] = 0.0f;
    }

    // Process key-value pairs in blocks
    for (int kvBlockStart = 0; kvBlockStart < seqK; kvBlockStart += FLASH_BLOCK_SIZE) {
        int kvBlockEnd = min(kvBlockStart + FLASH_BLOCK_SIZE, seqK);

        // Skip block if causal and all keys are after query
        if (isCausal && kvBlockStart > qi) continue;

        // Find max in this block
        float blockMax = NEGATIVE_INFINITY;
        for (int ki = kvBlockStart; ki < kvBlockEnd; ki++) {
            if (isCausal && ki > qi) continue;

            float score = 0.0f;
            for (int d = 0; d < headDim; d++) {
                score += query[qOffset + d] * key[kOffset + ki * headDim + d];
            }
            score *= scale;
            if (hasBias) score += attentionBias[biasBase + ki];
            blockMax = fmax(blockMax, score);
        }

        // New global max
        float newMax = fmax(rowMax, blockMax);

        // Rescale factor for previous accumulator
        float rescale = exp(rowMax - newMax);
        float newSum = rowSum * rescale;

        // Rescale output accumulator
        for (int d = 0; d < headDim; d++) {
            outAcc[d] *= rescale;
        }

        // Add contributions from this block
        for (int ki = kvBlockStart; ki < kvBlockEnd; ki++) {
            if (isCausal && ki > qi) continue;

            float score = 0.0f;
            for (int d = 0; d < headDim; d++) {
                score += query[qOffset + d] * key[kOffset + ki * headDim + d];
            }
            score *= scale;
            if (hasBias) score += attentionBias[biasBase + ki];

            float expScore = exp(score - newMax);
            newSum += expScore;
            float keptScore = expScore * attn_drop_keep(dropThreshold, dropSeedLo, dropSeedHi, bh, qi, ki) * accDown;

            // Accumulate weighted value
            for (int d = 0; d < headDim; d++) {
                outAcc[d] += keptScore * value[vOffset + ki * headDim + d];
            }
        }

        rowMax = newMax;
        rowSum = newSum;
    }

    // Final normalization and write output
    float invSum = 1.0f / rowSum;
    float outScale = dropThreshold != 0u ? dropKeepScale : 1.0f;
    if (dropThreshold == 0u) {
        for (int d = 0; d < headDim; d++) {
            output[oOffset + d] = outAcc[d] * invSum * outScale;
        }
    } else {
        // Dropout on: the scaled mean m = acc / l is finite; the output (m 2^s) keepScale is formed directly when it is
        // clearly in range and otherwise decided by rs_drop_out, whose error bound needs sum (w / l) |v| 2^-s, re-summed
        // here over the kept keys for that column only.
        const float limit = (FLT_MAX * accDown) / dropKeepScale;
        for (int d = 0; d < headDim; d++) {
            float m = outAcc[d] * invSum;
            if (fabs(m) <= limit * (1.0f - 9.5367431640625e-07f)) {
                output[oOffset + d] = (m * rs_pow2(accShift)) * dropKeepScale;
                continue;
            }
            float sAbs = 0.0f;
            for (int ki = 0; ki < seqK; ki++) {
                if (isCausal && ki > qi) break;
                if (attn_drop_keep(dropThreshold, dropSeedLo, dropSeedHi, bh, qi, ki) == 0.0f) continue;
                float score = 0.0f;
                for (int c = 0; c < headDim; c++) score += query[qOffset + c] * key[kOffset + ki * headDim + c];
                score *= scale;
                if (hasBias) score += attentionBias[biasBase + ki];
                sAbs += (exp(score - rowMax) * accDown) * fabs(value[vOffset + ki * headDim + d]);
            }
            output[oOffset + d] = rs_drop_out(m, accShift, dropKeepScale, limit, rs_drop_gamma(seqK) * (sAbs * invSum));
        }
    }

    // Store log-sum-exp for backward pass
    softmaxStats[sOffset] = rowMax + log(rowSum);
}

// FlashAttention backward — bit-deterministic variants (issue #382).
// The original flash_attention_backward parallelizes one work-item per (bh, qi) and
// uses atomic_add_float to accumulate into gradKey[ki] / gradValue[ki] across the
// many qi threads that touch the same ki. That is FP-non-deterministic across runs.
//
// Deterministic split into two atomic-free kernels:
//   gradq: parallelize per (bh, qi) — writes gradQuery (each thread's own qi).
//          Identical work to the atomic kernel but DOES NOT write gradKey/gradValue.
//   gradkv: parallelize per (bh, ki, d) — each work-item owns one (ki, d) cell of
//           gradKey AND gradValue, scans qi in fixed ascending order, and
//           accumulates contributions. No atomics.
// Both kernels recompute the forward scores from the saved logsumexp; total work
// doubles in deterministic mode — documented DeterministicMode trade-off.
__kernel void flash_attention_backward_gradq_deterministic(
    __global const float* gradOutput,
    __global const float* query,
    __global const float* key,
    __global const float* value,
    __global const float* output,
    __global const float* softmaxStats,
    __global float* gradQuery,
    const int batch,
    const int numHeads,
    const int seqQ,
    const int seqK,
    const int headDim,
    const float scale,
    const int isCausal,
    __global const float* attentionBias,
    const int hasBias,
    const int biasBatchStride,
    const uint dropThreshold, const uint dropSeedLo, const uint dropSeedHi, const float dropKeepScale)
{
    const int bh = get_global_id(1);
    const int qi = get_global_id(0);

    if (bh >= batch * numHeads || qi >= seqQ) return;

    const int qOffset = bh * seqQ * headDim + qi * headDim;
    const int kOffset = bh * seqK * headDim;
    const int vOffset = bh * seqK * headDim;
    const int gOffset = bh * seqQ * headDim + qi * headDim;
    const int sOffset = bh * seqQ + qi;

    int biasBase = 0;
    if (hasBias) {
        const int b = bh / numHeads;
        const int h = bh % numHeads;
        biasBase = b * biasBatchStride + h * seqQ * seqK + qi * seqK;
    }

    float logsumexp = softmaxStats[sOffset];

    float doO = 0.0f;
    for (int d = 0; d < headDim; d++) {
        doO += gradOutput[gOffset + d] * output[qOffset + d];
        gradQuery[qOffset + d] = 0.0f;
    }
    // Dropout on: the dO shift and D = dO . O in range-safe form (unused with dropout off).
    int aG = 0, dExp = 0;
    float dMant = 0.0f;
    if (dropThreshold != 0u) {
        aG = rs_row_shift(gradOutput + gOffset, headDim);
        dMant = rs_drop_row_d(gradOutput + gOffset, aG, output + qOffset, headDim, &dExp);
    }

    for (int ki = 0; ki < seqK; ki++) {
        if (isCausal && ki > qi) continue;

        float score = 0.0f;
        for (int d = 0; d < headDim; d++) {
            score += query[qOffset + d] * key[kOffset + ki * headDim + d];
        }
        score *= scale;
        if (hasBias) score += attentionBias[biasBase + ki];

        float attnWeight = exp(score - logsumexp);

        float dropZ = attn_drop_factor(dropThreshold, dropSeedLo, dropSeedHi, dropKeepScale, bh, qi, ki);
        if (dropThreshold == 0u) {
            float doV = 0.0f;
            for (int d = 0; d < headDim; d++) {
                doV += gradOutput[gOffset + d] * value[vOffset + ki * headDim + d];
            }

            float dS = attn_drop_ds(dropThreshold, attnWeight, dropZ, doV, doO, scale);

            // Only gradQuery is written here — gradKey/gradValue are produced by the
            // companion gradkv kernel.
            for (int d = 0; d < headDim; d++) {
                gradQuery[qOffset + d] += dS * key[kOffset + ki * headDim + d];
            }
        } else {
            int dsExp;
            float dsMant = rs_drop_key_ds(attnWeight, dropZ, gradOutput + gOffset, aG, value + vOffset + ki * headDim,
                headDim, dMant, dExp, scale, &dsExp);
            for (int d = 0; d < headDim; d++) {
                gradQuery[qOffset + d] += rs_contrib(dsMant, dsExp, key[kOffset + ki * headDim + d]);
            }
        }
    }
}

__kernel void flash_attention_backward_gradkv_deterministic(
    __global const float* gradOutput,
    __global const float* query,
    __global const float* key,
    __global const float* value,
    __global const float* output,
    __global const float* softmaxStats,
    __global float* gradKey,
    __global float* gradValue,
    const int batch,
    const int numHeads,
    const int seqQ,
    const int seqK,
    const int headDim,
    const float scale,
    const int isCausal,
    __global const float* attentionBias,
    const int hasBias,
    const int biasBatchStride,
    const uint dropThreshold, const uint dropSeedLo, const uint dropSeedHi, const float dropKeepScale)
{
    const int bh = get_global_id(2);
    const int ki = get_global_id(1);
    const int d = get_global_id(0);
    if (bh >= batch * numHeads || ki >= seqK || d >= headDim) return;

    const int kOffset = bh * seqK * headDim;
    const int vOffset = bh * seqK * headDim;
    const int qBase = bh * seqQ * headDim;
    const int gBase = bh * seqQ * headDim;
    const int sBase = bh * seqQ;

    float accV = 0.0f;
    float accK = 0.0f;

    int b = bh / numHeads;
    int h = bh % numHeads;
    int biasHeadBase = hasBias ? (b * biasBatchStride + h * seqQ * seqK) : 0;

    for (int qi = 0; qi < seqQ; qi++) {
        if (isCausal && ki > qi) continue;

        const int qOffset = qBase + qi * headDim;
        const int gOffset = gBase + qi * headDim;

        float logsumexp = softmaxStats[sBase + qi];
        float score = 0.0f;
        for (int dd = 0; dd < headDim; dd++) {
            score += query[qOffset + dd] * key[kOffset + ki * headDim + dd];
        }
        score *= scale;
        if (hasBias) score += attentionBias[biasHeadBase + qi * seqK + ki];

        float attnWeight = exp(score - logsumexp);

        float dropZ = attn_drop_factor(dropThreshold, dropSeedLo, dropSeedHi, dropKeepScale, bh, qi, ki);
        accV += attnWeight * dropZ * gradOutput[gOffset + d];
        if (dropThreshold == 0u) {
            float doO = 0.0f;
            for (int dd = 0; dd < headDim; dd++) {
                doO += gradOutput[gOffset + dd] * output[qOffset + dd];
            }
            float doV = 0.0f;
            for (int dd = 0; dd < headDim; dd++) {
                doV += gradOutput[gOffset + dd] * value[vOffset + ki * headDim + dd];
            }

            float dS = attn_drop_ds(dropThreshold, attnWeight, dropZ, doV, doO, scale);
            accK += dS * query[qOffset + d];
        } else {
            // Dropout on: dS range-safe as mantissa and exponent (see rs_drop_key_ds).
            int aG = rs_row_shift(gradOutput + gOffset, headDim), dExp, dsExp;
            float dMant = rs_drop_row_d(gradOutput + gOffset, aG, output + qOffset, headDim, &dExp);
            float dsMant = rs_drop_key_ds(attnWeight, dropZ, gradOutput + gOffset, aG, value + vOffset + ki * headDim,
                headDim, dMant, dExp, scale, &dsExp);
            accK += rs_contrib(dsMant, dsExp, query[qOffset + d]);
        }
    }

    gradValue[vOffset + ki * headDim + d] = accV;
    gradKey[kOffset + ki * headDim + d] = accK;
}

// FlashAttention backward pass with recomputation
__kernel void flash_attention_backward(
    __global const float* gradOutput,     // [batch * heads * seqQ * headDim]
    __global const float* query,          // [batch * heads * seqQ * headDim]
    __global const float* key,            // [batch * heads * seqK * headDim]
    __global const float* value,          // [batch * heads * seqK * headDim]
    __global const float* output,         // [batch * heads * seqQ * headDim]
    __global const float* softmaxStats,   // [batch * heads * seqQ]
    __global float* gradQuery,            // [batch * heads * seqQ * headDim]
    __global float* gradKey,              // [batch * heads * seqK * headDim]
    __global float* gradValue,            // [batch * heads * seqK * headDim]
    const int batch,
    const int numHeads,
    const int seqQ,
    const int seqK,
    const int headDim,
    const float scale,
    const int isCausal,
    __global const float* attentionBias,
    const int hasBias,
    const int biasBatchStride,
    const uint dropThreshold, const uint dropSeedLo, const uint dropSeedHi, const float dropKeepScale)
{
    const int bh = get_global_id(1);
    const int qi = get_global_id(0);

    if (bh >= batch * numHeads || qi >= seqQ) return;

    // Offsets
    const int qOffset = bh * seqQ * headDim + qi * headDim;
    const int kOffset = bh * seqK * headDim;
    const int vOffset = bh * seqK * headDim;
    const int gOffset = bh * seqQ * headDim + qi * headDim;
    const int sOffset = bh * seqQ + qi;

    int biasBase = 0;
    if (hasBias) {
        const int b = bh / numHeads;
        const int h = bh % numHeads;
        biasBase = b * biasBatchStride + h * seqQ * seqK + qi * seqK;
    }

    float logsumexp = softmaxStats[sOffset];

    // Compute dO @ O (for softmax backward)
    float doO = 0.0f;
    for (int d = 0; d < headDim; d++) {
        doO += gradOutput[gOffset + d] * output[qOffset + d];
    }
    // Dropout on: the dO shift and D = dO . O in range-safe form (unused with dropout off).
    int aG = 0, dExp = 0;
    float dMant = 0.0f;
    if (dropThreshold != 0u) {
        aG = rs_row_shift(gradOutput + gOffset, headDim);
        dMant = rs_drop_row_d(gradOutput + gOffset, aG, output + qOffset, headDim, &dExp);
    }

    // Process each key position
    for (int ki = 0; ki < seqK; ki++) {
        if (isCausal && ki > qi) continue;

        // Recompute attention score (must match forward pass exactly)
        float score = 0.0f;
        for (int d = 0; d < headDim; d++) {
            score += query[qOffset + d] * key[kOffset + ki * headDim + d];
        }
        score *= scale;
        if (hasBias) score += attentionBias[biasBase + ki];

        // Recompute attention weight
        float attnWeight = exp(score - logsumexp);
        float dropZ = attn_drop_factor(dropThreshold, dropSeedLo, dropSeedHi, dropKeepScale, bh, qi, ki);

        // Gradient w.r.t. V: attnWeight * gradOutput
        for (int d = 0; d < headDim; d++) {
            atomic_add_float(&gradValue[vOffset + ki * headDim + d],
                             attnWeight * dropZ * gradOutput[gOffset + d]);
        }

        if (dropThreshold == 0u) {
            // Compute dO @ v
            float doV = 0.0f;
            for (int d = 0; d < headDim; d++) {
                doV += gradOutput[gOffset + d] * value[vOffset + ki * headDim + d];
            }

            // dS = attnWeight * (doV - doO) * scale
            float dS = attn_drop_ds(dropThreshold, attnWeight, dropZ, doV, doO, scale);

            // Gradient w.r.t. Q: dS * K
            for (int d = 0; d < headDim; d++) {
                gradQuery[qOffset + d] += dS * key[kOffset + ki * headDim + d];
            }

            // Gradient w.r.t. K: dS * Q
            for (int d = 0; d < headDim; d++) {
                atomic_add_float(&gradKey[kOffset + ki * headDim + d],
                                 dS * query[qOffset + d]);
            }
        } else {
            // Dropout on: dS range-safe as mantissa and exponent; each dS * K and dS * Q restored stepwise.
            int dsExp;
            float dsMant = rs_drop_key_ds(attnWeight, dropZ, gradOutput + gOffset, aG, value + vOffset + ki * headDim,
                headDim, dMant, dExp, scale, &dsExp);
            for (int d = 0; d < headDim; d++) {
                gradQuery[qOffset + d] += rs_contrib(dsMant, dsExp, key[kOffset + ki * headDim + d]);
            }
            for (int d = 0; d < headDim; d++) {
                atomic_add_float(&gradKey[kOffset + ki * headDim + d], rs_contrib(dsMant, dsExp, query[qOffset + d]));
            }
        }
    }
}

// ===========================================================================
// GROUPED QUERY ATTENTION (GQA)
// Multiple query heads share the same key-value head
// ===========================================================================

__kernel void grouped_query_attention(
    __global const float* query,          // [batch * numQHeads * seqQ * headDim]
    __global const float* key,            // [batch * numKVHeads * seqK * headDim]
    __global const float* value,          // [batch * numKVHeads * seqK * headDim]
    __global float* output,               // [batch * numQHeads * seqQ * headDim]
    __global float* attentionWeights,     // [batch * numQHeads * seqQ * seqK] (optional)
    const int batch,
    const int numQHeads,
    const int numKVHeads,
    const int queriesPerKV,               // numQHeads / numKVHeads
    const int seqQ,
    const int seqK,
    const int headDim,
    const float scale,
    const int isCausal,
    const int storeWeights)
{
    const int d = get_global_id(0);       // head dimension
    const int qi = get_global_id(1);      // query position
    const int bqh = get_global_id(2);     // batch * query head

    if (d >= headDim || qi >= seqQ || bqh >= batch * numQHeads) return;

    const int b = bqh / numQHeads;
    const int qh = bqh % numQHeads;
    const int kvh = qh / queriesPerKV;    // Which KV head this query uses

    // Offsets
    const int qOffset = bqh * seqQ * headDim + qi * headDim;
    const int kOffset = (b * numKVHeads + kvh) * seqK * headDim;
    const int vOffset = (b * numKVHeads + kvh) * seqK * headDim;
    const int oOffset = bqh * seqQ * headDim + qi * headDim;
    const int wOffset = bqh * seqQ * seqK + qi * seqK;

    // Causal with a KV-cache offset: query row qi is at absolute position qi + (seqK - seqQ),
    // matching scaled_dot_product_attention above and ScaledDotProductAttentionGqa on the CPU
    // engine. seqQ == seqK makes the offset zero and prefill is unchanged; a decode step
    // (seqQ = 1 < seqK) attends to the whole cached prefix rather than to key 0 alone.
    const int qPos = qi + (seqK - seqQ);

    // Compute attention scores and softmax (only thread d=0 does this)
    if (d == 0) {
        float maxScore = NEGATIVE_INFINITY;
        float scores[1024];

        // Compute scores and find max
        for (int ki = 0; ki < seqK; ki++) {
            if (isCausal && ki > qPos) {
                scores[ki] = NEGATIVE_INFINITY;
                continue;
            }

            float score = 0.0f;
            for (int dd = 0; dd < headDim; dd++) {
                score += query[qOffset + dd] * key[kOffset + ki * headDim + dd];
            }
            score *= scale;
            scores[ki] = score;
            maxScore = fmax(maxScore, score);
        }

        // Softmax
        float sumExp = 0.0f;
        for (int ki = 0; ki < seqK; ki++) {
            float expScore = exp(scores[ki] - maxScore);
            scores[ki] = expScore;
            sumExp += expScore;
        }

        // Compute output and optionally store weights
        for (int dd = 0; dd < headDim; dd++) {
            float val = 0.0f;
            for (int ki = 0; ki < seqK; ki++) {
                float weight = scores[ki] / sumExp;
                val += weight * value[vOffset + ki * headDim + dd];
                if (storeWeights && dd == 0) {
                    attentionWeights[wOffset + ki] = weight;
                }
            }
            output[oOffset + dd] = val;
        }
    }
}

// GQA backward — bit-deterministic variants (issue #382).
// Same split strategy as flash_attention_backward_*_deterministic above:
//   gradq: per (bqh, qi) — writes gradQuery only, no atomics
//   gradkv: per (b, kvh, ki, d) — iterates the queriesPerKV query heads + all qi,
//           accumulates gradKey and gradValue with fixed (qh, qi) traversal order
__kernel void grouped_query_attention_backward_gradq_deterministic(
    __global const float* gradOutput,
    __global const float* query,
    __global const float* key,
    __global const float* value,
    __global const float* attentionWeights,
    __global float* gradQuery,
    const int batch,
    const int numQHeads,
    const int numKVHeads,
    const int queriesPerKV,
    const int seqQ,
    const int seqK,
    const int headDim,
    const float scale)
{
    const int d = get_global_id(0);
    const int qi = get_global_id(1);
    const int bqh = get_global_id(2);

    if (d >= headDim || qi >= seqQ || bqh >= batch * numQHeads) return;

    const int b = bqh / numQHeads;
    const int qh = bqh % numQHeads;
    const int kvh = qh / queriesPerKV;

    const int qOffset = bqh * seqQ * headDim + qi * headDim;
    const int kOffset = (b * numKVHeads + kvh) * seqK * headDim;
    const int vOffset = (b * numKVHeads + kvh) * seqK * headDim;
    const int gOffset = bqh * seqQ * headDim + qi * headDim;
    const int wOffset = bqh * seqQ * seqK + qi * seqK;

    // Each work-item owns one output cell gradQuery[qOffset + d].
    // dotProduct depends only on (qi, bqh) and is recomputed locally per
    // work-item — this trades headDim-x extra arithmetic for true
    // parallelism over d (the prior `if (d == 0)` gating wasted
    // headDim - 1 threads doing nothing). Writes are bit-deterministic:
    // each cell has a unique owner and uses `=`, not `+=`.
    float dotProduct = 0.0f;
    for (int ki = 0; ki < seqK; ki++) {
        float w = attentionWeights[wOffset + ki];
        float gw = 0.0f;
        for (int dd = 0; dd < headDim; dd++) {
            gw += gradOutput[gOffset + dd] * value[vOffset + ki * headDim + dd];
        }
        dotProduct += w * gw;
    }

    float acc = 0.0f;
    for (int ki = 0; ki < seqK; ki++) {
        float w = attentionWeights[wOffset + ki];
        float gw = 0.0f;
        for (int dd = 0; dd < headDim; dd++) {
            gw += gradOutput[gOffset + dd] * value[vOffset + ki * headDim + dd];
        }
        float gradScore = w * (gw - dotProduct) * scale;
        acc += gradScore * key[kOffset + ki * headDim + d];
    }
    gradQuery[qOffset + d] = acc;
}

__kernel void grouped_query_attention_backward_gradkv_deterministic(
    __global const float* gradOutput,
    __global const float* query,
    __global const float* key,
    __global const float* value,
    __global const float* attentionWeights,
    __global float* gradKey,
    __global float* gradValue,
    const int batch,
    const int numQHeads,
    const int numKVHeads,
    const int queriesPerKV,
    const int seqQ,
    const int seqK,
    const int headDim,
    const float scale)
{
    // One work-item per (b, kvh, ki, d) cell of gradKey/gradValue
    const int d = get_global_id(0);
    const int ki = get_global_id(1);
    const int bkvh = get_global_id(2);
    if (d >= headDim || ki >= seqK || bkvh >= batch * numKVHeads) return;

    const int b = bkvh / numKVHeads;
    const int kvh = bkvh % numKVHeads;
    const int kvOffsetBase = bkvh * seqK * headDim;

    float accV = 0.0f;
    float accK = 0.0f;

    for (int qhOff = 0; qhOff < queriesPerKV; qhOff++) {
        int qh = kvh * queriesPerKV + qhOff;
        // The inverse mapping qh = kvh*queriesPerKV + qhOff overshoots numQHeads when the config is
        // not perfectly divisible (the parity harness drives Q=K=3 heads with queriesPerKV=2). The CPU
        // maps each EXISTING qh forward via kvh = qh/queriesPerKV, so a qh past numQHeads simply does
        // not exist — skip it (qh increases monotonically, so break). Without this the kernel read
        // out-of-bounds query/gradOutput and produced garbage gradients (#628).
        if (qh >= numQHeads) break;
        int bqh = b * numQHeads + qh;
        int qheadBase = bqh * seqQ * headDim;
        int wheadBase = bqh * seqQ * seqK;

        for (int qi = 0; qi < seqQ; qi++) {
            int qOffset = qheadBase + qi * headDim;
            int gOffset = qOffset;
            int wOffset = wheadBase + qi * seqK;

            float weight = attentionWeights[wOffset + ki];

            // Reconstruct gradScore as in the atomic kernel.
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

    // Each (b, kvh, ki, d) cell has exactly one owning work-item that computed the FULL accumulation
    // locally, so write with `=` (not `+=`) — `+=` read the un-zeroed output buffer and added garbage.
    gradValue[kvOffsetBase + ki * headDim + d] = accV;
    gradKey[kvOffsetBase + ki * headDim + d] = accK;
}

__kernel void grouped_query_attention_backward(
    __global const float* gradOutput,     // [batch * numQHeads * seqQ * headDim]
    __global const float* query,          // [batch * numQHeads * seqQ * headDim]
    __global const float* key,            // [batch * numKVHeads * seqK * headDim]
    __global const float* value,          // [batch * numKVHeads * seqK * headDim]
    __global const float* attentionWeights, // [batch * numQHeads * seqQ * seqK]
    __global float* gradQuery,            // [batch * numQHeads * seqQ * headDim]
    __global float* gradKey,              // [batch * numKVHeads * seqK * headDim]
    __global float* gradValue,            // [batch * numKVHeads * seqK * headDim]
    const int batch,
    const int numQHeads,
    const int numKVHeads,
    const int queriesPerKV,
    const int seqQ,
    const int seqK,
    const int headDim,
    const float scale)
{
    const int d = get_global_id(0);
    const int qi = get_global_id(1);
    const int bqh = get_global_id(2);

    if (d >= headDim || qi >= seqQ || bqh >= batch * numQHeads) return;

    const int b = bqh / numQHeads;
    const int qh = bqh % numQHeads;
    const int kvh = qh / queriesPerKV;

    // Offsets
    const int qOffset = bqh * seqQ * headDim + qi * headDim;
    const int kOffset = (b * numKVHeads + kvh) * seqK * headDim;
    const int vOffset = (b * numKVHeads + kvh) * seqK * headDim;
    const int gOffset = bqh * seqQ * headDim + qi * headDim;
    const int wOffset = bqh * seqQ * seqK + qi * seqK;

    // Only thread d=0 computes gradients for this position
    if (d == 0) {
        // Compute gradients w.r.t. attention weights: gradOutput @ V^T
        float gradWeights[1024];
        for (int ki = 0; ki < seqK; ki++) {
            float sum = 0.0f;
            for (int dd = 0; dd < headDim; dd++) {
                sum += gradOutput[gOffset + dd] * value[vOffset + ki * headDim + dd];
            }
            gradWeights[ki] = sum;
        }

        // Softmax backward: gradScores = weights * (gradWeights - dot(weights, gradWeights))
        float dotProduct = 0.0f;
        for (int ki = 0; ki < seqK; ki++) {
            dotProduct += attentionWeights[wOffset + ki] * gradWeights[ki];
        }

        // Gradient w.r.t. V and compute gradScores
        for (int ki = 0; ki < seqK; ki++) {
            float weight = attentionWeights[wOffset + ki];
            float gradScore = weight * (gradWeights[ki] - dotProduct) * scale;

            // Gradient w.r.t. V (accumulated across query heads)
            for (int dd = 0; dd < headDim; dd++) {
                atomic_add_float(&gradValue[vOffset + ki * headDim + dd],
                                 weight * gradOutput[gOffset + dd]);
            }

            // Gradient w.r.t. Q
            for (int dd = 0; dd < headDim; dd++) {
                gradQuery[qOffset + dd] += gradScore * key[kOffset + ki * headDim + dd];
            }

            // Gradient w.r.t. K (accumulated across query heads)
            for (int dd = 0; dd < headDim; dd++) {
                atomic_add_float(&gradKey[kOffset + ki * headDim + dd],
                                 gradScore * query[qOffset + dd]);
            }
        }
    }
}

// ===========================================================================
// FLASH ATTENTION FORWARD (Original tiled version for compatibility)
// ===========================================================================

__kernel void flash_attention_forward(
    __global const float* query,
    __global const float* key,
    __global const float* value,
    __global float* output,
    __global const int* mask,
    const int batch,
    const int numHeads,
    const int seqLen,
    const int headDim,
    const float scale,
    const int isCausal,
    const int hasMask)
{
    const int bh = get_global_id(1);
    const int qi = get_global_id(0);

    if (bh >= batch * numHeads || qi >= seqLen) return;

    // Same as flash_attention_v2 but without storing stats
    const int qOffset = bh * seqLen * headDim + qi * headDim;
    const int kOffset = bh * seqLen * headDim;
    const int vOffset = bh * seqLen * headDim;
    const int oOffset = bh * seqLen * headDim + qi * headDim;

    float rowMax = NEGATIVE_INFINITY;
    float rowSum = 0.0f;
    float outAcc[128];
    for (int d = 0; d < headDim; d++) outAcc[d] = 0.0f;

    for (int ki = 0; ki < seqLen; ki++) {
        if (isCausal && ki > qi) continue;

        float score = 0.0f;
        for (int d = 0; d < headDim; d++) {
            score += query[qOffset + d] * key[kOffset + ki * headDim + d];
        }
        score *= scale;

        float newMax = fmax(rowMax, score);
        float rescale = exp(rowMax - newMax);
        rowSum = rowSum * rescale + exp(score - newMax);

        for (int d = 0; d < headDim; d++) {
            outAcc[d] = outAcc[d] * rescale + exp(score - newMax) * value[vOffset + ki * headDim + d];
        }
        rowMax = newMax;
    }

    float invSum = 1.0f / rowSum;
    for (int d = 0; d < headDim; d++) {
        output[oOffset + d] = outAcc[d] * invSum;
    }
}

// ===========================================================================
// FUSED ROTARY POSITION EMBEDDING (RoPE) - interleaved (GPT-NeoX / LLaMA / GGML)
// Rotates each adjacent dim pair (2i, 2i+1) of every [.., seq, headDim] row by the
// precomputed angle for (position, i). One work-item per (row, pair). Out-of-place
// (each item owns its pair exclusively, so it is also safe in place). cos/sin are
// precomputed host-side as [maxSeq, headDim/2] and indexed by absolute position.
// ===========================================================================
__kernel void rope_interleaved(
    __global const float* input,      // [rows * headDim], rows = leading * seqLen (row-major)
    __global const float* cosCache,   // [maxSeq * halfDim]
    __global const float* sinCache,   // [maxSeq * halfDim]
    __global float* output,           // [rows * headDim]
    const int rows,
    const int headDim,
    const int seqLen,
    const int startPosition)
{
    const int halfDim = headDim / 2;
    const int g = get_global_id(0);
    if (g >= rows * halfDim) return;

    const int i = g % halfDim;
    const int row = g / halfDim;
    const int s = row % seqLen;               // position within the sequence for this row
    const int pos = startPosition + s;
    const int baseIdx = row * headDim;
    const int cacheIdx = pos * halfDim + i;

    const float c = cosCache[cacheIdx];
    const float sn = sinCache[cacheIdx];
    const float xEven = input[baseIdx + 2 * i];
    const float xOdd = input[baseIdx + 2 * i + 1];

    // x'[2i]   = x[2i] * cos - x[2i+1] * sin
    // x'[2i+1] = x[2i] * sin + x[2i+1] * cos
    output[baseIdx + 2 * i] = xEven * c - xOdd * sn;
    output[baseIdx + 2 * i + 1] = xEven * sn + xOdd * c;
}
";
        }

        /// <summary>
        /// Gets the names of all kernels defined in this source.
        /// </summary>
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
}
