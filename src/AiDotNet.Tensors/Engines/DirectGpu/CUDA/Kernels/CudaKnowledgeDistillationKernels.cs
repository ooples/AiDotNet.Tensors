// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA.Kernels;

/// <summary>
/// Fused CUDA kernels for full-vocabulary knowledge distillation, sparse Top-K + tail-bucket
/// knowledge distillation, and temperature-scaled softmax Top-K extraction.
/// </summary>
internal static class CudaKnowledgeDistillationKernels
{
    public static string[] GetKernelNames() => new[]
    {
        "kd_reduce_loss_strided_f32",
        "kd_accumulate_components_f32",
        "kd_full_fwd_dense_f32",
        "kd_full_fwd_index_f32",
        "kd_full_bwd_dense_f32",
        "kd_full_bwd_index_f32",
        "kd_sparse_fwd_dense_f32",
        "kd_sparse_fwd_index_f32",
        "kd_sparse_bwd_dense_f32",
        "kd_sparse_bwd_index_f32",
        "kd_sparse_bwd_teacher_f32",
        "kd_temp_softmax_topk_f32",
        TailLogSumExpKernels.ForwardName,
        TailLogSumExpKernels.BackwardName,
    };

    public static string GetSource() => DistillationLossComponents.CKernelDefines + @"
__device__ __forceinline__ int aidn_kd_isnan(float v) {
    unsigned int bits = __float_as_uint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

__device__ __forceinline__ int aidn_kd_isneginf(float v) {
    return __float_as_uint(v) == 0xff800000u;
}

__device__ __forceinline__ int aidn_kd_nonfinite(float v) {
    return (__float_as_uint(v) & 0x7f800000u) == 0x7f800000u;
}

__device__ __forceinline__ float aidn_kd_max(float a, float b) {
    if (aidn_kd_isnan(a)) return a;
    if (aidn_kd_isnan(b)) return b;
    return (b > a) ? b : a;
}

__device__ __forceinline__ float aidn_kd_block_reduce_sum(float val, float* s_warp, int tid) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) s_warp[wid] = val;
    __syncthreads();
    float wval = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) {
        for (int offset = 4; offset > 0; offset >>= 1) {
            wval += __shfl_down_sync(0xffffffffu, wval, offset);
        }
        if (tid == 0) s_warp[0] = wval;
    }
    __syncthreads();
    float res = s_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float aidn_kd_block_reduce_max(float val, float* s_warp, int tid) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = aidn_kd_max(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    int lane = tid & 31;
    int wid = tid >> 5;
    float negInf = __uint_as_float(0xff800000u);
    if (lane == 0) s_warp[wid] = val;
    __syncthreads();
    float wval = (tid < 8) ? s_warp[tid] : negInf;
    if (wid == 0) {
        for (int offset = 4; offset > 0; offset >>= 1) {
            wval = aidn_kd_max(wval, __shfl_down_sync(0xffffffffu, wval, offset));
        }
        if (tid == 0) s_warp[0] = wval;
    }
    __syncthreads();
    float res = s_warp[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int aidn_kd_topk_before(float va, int ia, float vb, int ib) {
    if (ia < 0) return 0;
    if (ib < 0) return 1;
    int na = aidn_kd_isnan(va);
    int nb = aidn_kd_isnan(vb);
    if (na != nb) return na;
    if (!na) {
        if (va > vb) return 1;
        if (va < vb) return 0;
    }
    return (ia < ib) ? 1 : 0;
}

__device__ __forceinline__ float aidn_kd_scaled_neg_exp(float lo, float hi, float inv_temp) {
    float diff = lo - hi;
    return aidn_kd_isneginf(diff) ? ((inv_temp == 0.0f) ? 1.0f : 0.0f) : expf(diff * inv_temp);
}

extern ""C"" __global__ void kd_reduce_loss_strided_f32(
    const float* row_stats,
    float* loss_out,
    int rows,
    int stride,
    int slot)
{
    __shared__ float s_warp[8];
    int tid = (int)threadIdx.x;
    float localSum = 0.0f;
    for (int r = tid; r < rows; r += 256) {
        unsigned long long idx = (unsigned long long)r * (unsigned long long)stride + (unsigned long long)slot;
        localSum += row_stats[idx];
    }
    float total = aidn_kd_block_reduce_sum(localSum, s_warp, tid);
    if (tid == 0) {
        loss_out[0] = total / (float)rows;
    }
}

extern ""C"" __global__ void kd_accumulate_components_f32(
    const float* row_stats,
    float* accumulator,
    int rows,
    int comp_offset)
{
    __shared__ float s_warp[8];
    int tid = (int)threadIdx.x;
    // Each chunk's count is exactly representable throughout the FP32 reduction.
    for (int start = 0; start < rows; ) {
        int length = rows - start;
        if (length > KD_MAX_EXACT_COUNT) length = KD_MAX_EXACT_COUNT;
        for (int slot = 0; slot < KD_COUNT; slot++) {
            float localSum = 0.0f;
            for (int r = tid; r < length; r += 256) {
                unsigned long long cb = (unsigned long long)comp_offset + (unsigned long long)(start + r) * KD_COUNT;
                localSum += row_stats[cb + slot];
            }
            float total = aidn_kd_block_reduce_sum(localSum, s_warp, tid);
            if (tid == 0) {
                float old = accumulator[slot];
                accumulator[slot] = (slot == KD_ROWS || slot == KD_LABELED_ROWS) && total > KD_MAX_EXACT_COUNT - old
                    ? __uint_as_float(0x7fc00000u) : old + total;
            }
            __syncthreads();
        }
        start += length;
    }
}

extern ""C"" __global__ void kd_full_fwd_dense_f32(
    const float* student_logits,
    const float* teacher_logits,
    const float* dense_targets,
    float* row_stats,
    int rows,
    int cols,
    float inv_temp,
    float temp_sq,
    float alpha,
    float soft_weight,
    int has_labels,
    int comp_offset)
{
    __shared__ float s_warp[8];
    int tid = (int)threadIdx.x;
    float negInf = __uint_as_float(0xff800000u);
    float qnan = __uint_as_float(0x7fc00000u);

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        unsigned long long baseIdx = (unsigned long long)row * (unsigned long long)cols;
        unsigned long long st = (unsigned long long)row * 6ULL;

        float lmaxS = negInf;
        float lmaxT = negInf;
        for (int c = tid; c < cols; c += 256) {
            unsigned long long off = baseIdx + (unsigned long long)c;
            lmaxS = aidn_kd_max(lmaxS, student_logits[off]);
            lmaxT = aidn_kd_max(lmaxT, teacher_logits[off]);
        }
        float maxS = aidn_kd_block_reduce_max(lmaxS, s_warp, tid);
        float maxT = aidn_kd_block_reduce_max(lmaxT, s_warp, tid);

        if (aidn_kd_nonfinite(maxS) || aidn_kd_nonfinite(maxT)) {
            if (tid == 0) {
                for (int sIdx = 0; sIdx < 6; sIdx++) row_stats[st + (unsigned long long)sIdx] = qnan;
                if (comp_offset > 0) {
                    unsigned long long cb = (unsigned long long)comp_offset + (unsigned long long)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = qnan;
                    row_stats[cb + KD_HARD_CE] = (has_labels != 0) ? qnan : 0.0f;
                    row_stats[cb + KD_ENTROPY] = qnan;
                    row_stats[cb + KD_AGREEMENT] = qnan;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0) ? 1.0f : 0.0f;
                }
            }
            __syncthreads();
            continue;
        }

        float lsumST = 0.0f;
        float lsumTT = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            unsigned long long off = baseIdx + (unsigned long long)c;
            float zs = student_logits[off];
            float zt = teacher_logits[off];
            lsumST += expf((zs - maxS) * inv_temp);
            lsumTT += expf((zt - maxT) * inv_temp);
            if (has_labels != 0) lsumS1 += expf(zs - maxS);
        }
        float logSumST = logf(aidn_kd_block_reduce_sum(lsumST, s_warp, tid));
        float logSumTT = logf(aidn_kd_block_reduce_sum(lsumTT, s_warp, tid));
        float logSumS1 = (has_labels != 0) ? logf(aidn_kd_block_reduce_sum(lsumS1, s_warp, tid)) : 0.0f;

        float lkl = 0.0f;
        float lent = 0.0f;
        float lagree = 0.0f;
        float lhard = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            unsigned long long off = baseIdx + (unsigned long long)c;
            float zs = student_logits[off];
            float u = (teacher_logits[off] - maxT) * inv_temp - logSumTT;
            float pT = expf(u);
            if (comp_offset > 0) {
                if (pT > 0.0f) lent -= pT * u;
                if (student_logits[off] == maxS && teacher_logits[off] == maxT) lagree = 1.0f;
            }
            if (pT > 0.0f) {
                float v = (zs - maxS) * inv_temp - logSumST;
                lkl += pT * (u - v);
            }
            if (has_labels != 0) {
                float tv = dense_targets[off];
                if (aidn_kd_isnan(tv) || tv > 0.0f || tv < 0.0f) {
                    lhard -= tv * ((zs - maxS) - logSumS1);
                }
            }
        }
        float klRow = aidn_kd_block_reduce_sum(lkl, s_warp, tid);
        float entRow = 0.0f;
        float agreeRow = 0.0f;
        if (comp_offset > 0) {
            entRow = aidn_kd_block_reduce_sum(lent, s_warp, tid);
            agreeRow = aidn_kd_block_reduce_max(lagree, s_warp, tid);
        }
        float hardRow = (has_labels != 0) ? aidn_kd_block_reduce_sum(lhard, s_warp, tid) : 0.0f;
        if (tid == 0) {
            row_stats[st] = maxS;
            row_stats[st + 1ULL] = logSumST;
            row_stats[st + 2ULL] = maxT;
            row_stats[st + 3ULL] = logSumTT;
            row_stats[st + 4ULL] = logSumS1;
            row_stats[st + 5ULL] = soft_weight * (klRow * temp_sq) + alpha * hardRow;
            if (comp_offset > 0) {
                unsigned long long cb = (unsigned long long)comp_offset + (unsigned long long)row * KD_COUNT;
                row_stats[cb + KD_SOFT_KL] = klRow * temp_sq;
                row_stats[cb + KD_HARD_CE] = (has_labels != 0) ? hardRow : 0.0f;
                row_stats[cb + KD_ENTROPY] = entRow;
                row_stats[cb + KD_AGREEMENT] = agreeRow;
                row_stats[cb + KD_ROWS] = 1.0f;
                row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0) ? 1.0f : 0.0f;
            }
        }
        __syncthreads();
    }
}

extern ""C"" __global__ void kd_full_fwd_index_f32(
    const float* student_logits,
    const float* teacher_logits,
    const int* target_indices,
    float* row_stats,
    int rows,
    int cols,
    float inv_temp,
    float temp_sq,
    float alpha,
    float soft_weight,
    int comp_offset)
{
    __shared__ float s_warp[8];
    int tid = (int)threadIdx.x;
    float negInf = __uint_as_float(0xff800000u);
    float qnan = __uint_as_float(0x7fc00000u);

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        unsigned long long baseIdx = (unsigned long long)row * (unsigned long long)cols;
        unsigned long long st = (unsigned long long)row * 6ULL;

        float lmaxS = negInf;
        float lmaxT = negInf;
        for (int c = tid; c < cols; c += 256) {
            unsigned long long off = baseIdx + (unsigned long long)c;
            lmaxS = aidn_kd_max(lmaxS, student_logits[off]);
            lmaxT = aidn_kd_max(lmaxT, teacher_logits[off]);
        }
        float maxS = aidn_kd_block_reduce_max(lmaxS, s_warp, tid);
        float maxT = aidn_kd_block_reduce_max(lmaxT, s_warp, tid);

        if (aidn_kd_nonfinite(maxS) || aidn_kd_nonfinite(maxT)) {
            if (tid == 0) {
                for (int sIdx = 0; sIdx < 6; sIdx++) row_stats[st + (unsigned long long)sIdx] = qnan;
                if (comp_offset > 0) {
                    unsigned long long cb = (unsigned long long)comp_offset + (unsigned long long)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = qnan;
                    row_stats[cb + KD_HARD_CE] = (target_indices[row] >= 0 && target_indices[row] < cols) ? qnan : 0.0f;
                    row_stats[cb + KD_ENTROPY] = qnan;
                    row_stats[cb + KD_AGREEMENT] = qnan;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (target_indices[row] >= 0 && target_indices[row] < cols) ? 1.0f : 0.0f;
                }
            }
            __syncthreads();
            continue;
        }

        float lsumST = 0.0f;
        float lsumTT = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            unsigned long long off = baseIdx + (unsigned long long)c;
            float zs = student_logits[off];
            lsumST += expf((zs - maxS) * inv_temp);
            lsumTT += expf((teacher_logits[off] - maxT) * inv_temp);
            lsumS1 += expf(zs - maxS);
        }
        float logSumST = logf(aidn_kd_block_reduce_sum(lsumST, s_warp, tid));
        float logSumTT = logf(aidn_kd_block_reduce_sum(lsumTT, s_warp, tid));
        float logSumS1 = logf(aidn_kd_block_reduce_sum(lsumS1, s_warp, tid));

        float lkl = 0.0f;
        float lent = 0.0f;
        float lagree = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            unsigned long long off = baseIdx + (unsigned long long)c;
            float u = (teacher_logits[off] - maxT) * inv_temp - logSumTT;
            float pT = expf(u);
            if (comp_offset > 0) {
                if (pT > 0.0f) lent -= pT * u;
                if (student_logits[off] == maxS && teacher_logits[off] == maxT) lagree = 1.0f;
            }
            if (pT > 0.0f) {
                float v = (student_logits[off] - maxS) * inv_temp - logSumST;
                lkl += pT * (u - v);
            }
        }
        float klRow = aidn_kd_block_reduce_sum(lkl, s_warp, tid);
        float entRow = 0.0f;
        float agreeRow = 0.0f;
        if (comp_offset > 0) {
            entRow = aidn_kd_block_reduce_sum(lent, s_warp, tid);
            agreeRow = aidn_kd_block_reduce_max(lagree, s_warp, tid);
        }
        if (tid == 0) {
            int y = target_indices[row];
            float hardRow = (y >= 0 && y < cols)
                ? -((student_logits[baseIdx + (unsigned long long)y] - maxS) - logSumS1)
                : 0.0f;
            row_stats[st] = maxS;
            row_stats[st + 1ULL] = logSumST;
            row_stats[st + 2ULL] = maxT;
            row_stats[st + 3ULL] = logSumTT;
            row_stats[st + 4ULL] = logSumS1;
            row_stats[st + 5ULL] = soft_weight * (klRow * temp_sq) + alpha * hardRow;
            if (comp_offset > 0) {
                unsigned long long cb = (unsigned long long)comp_offset + (unsigned long long)row * KD_COUNT;
                row_stats[cb + KD_SOFT_KL] = klRow * temp_sq;
                row_stats[cb + KD_HARD_CE] = hardRow;
                row_stats[cb + KD_ENTROPY] = entRow;
                row_stats[cb + KD_AGREEMENT] = agreeRow;
                row_stats[cb + KD_ROWS] = 1.0f;
                row_stats[cb + KD_LABELED_ROWS] = (target_indices[row] >= 0 && target_indices[row] < cols) ? 1.0f : 0.0f;
            }
        }
        __syncthreads();
    }
}

extern ""C"" __global__ void kd_full_bwd_dense_f32(
    const float* student_logits,
    const float* teacher_logits,
    const float* dense_targets,
    const float* row_stats,
    const float* grad_out,
    float* grad_student,
    int rows,
    int cols,
    float temp,
    float inv_temp,
    float alpha,
    float soft_weight,
    int has_labels,
    int add_flag)
{
    __shared__ float s_warp[8];
    int tid = (int)threadIdx.x;
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = __uint_as_float(0x7fc00000u);

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        unsigned long long baseIdx = (unsigned long long)row * (unsigned long long)cols;
        unsigned long long st = (unsigned long long)row * 6ULL;
        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ULL];
        float maxT = row_stats[st + 2ULL];
        float logSumTT = row_stats[st + 3ULL];
        float logSumS1 = row_stats[st + 4ULL];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(maxT) || aidn_kd_isnan(upstream)) {
            for (int c = tid; c < cols; c += 256) {
                grad_student[baseIdx + (unsigned long long)c] = qnan;
            }
            __syncthreads();
            continue;
        }

        float rowTargetSum = 0.0f;
        if (has_labels != 0) {
            float lts = 0.0f;
            for (int c = tid; c < cols; c += 256) lts += dense_targets[baseIdx + (unsigned long long)c];
            rowTargetSum = aidn_kd_block_reduce_sum(lts, s_warp, tid);
        }

        for (int c = tid; c < cols; c += 256) {
            unsigned long long off = baseIdx + (unsigned long long)c;
            float zs = student_logits[off];
            float pST = expf((zs - maxS) * inv_temp - logSumST);
            float pTT = expf((teacher_logits[off] - maxT) * inv_temp - logSumTT);
            float g = softScale * (pST - pTT);
            if (has_labels != 0) {
                float pS1 = expf((zs - maxS) - logSumS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[off]);
            }
            if (add_flag != 0) grad_student[off] += g;
            else grad_student[off] = g;
        }
    }
}

extern ""C"" __global__ void kd_full_bwd_index_f32(
    const float* student_logits,
    const float* teacher_logits,
    const int* target_indices,
    const float* row_stats,
    const float* grad_out,
    float* grad_student,
    int rows,
    int cols,
    float temp,
    float inv_temp,
    float alpha,
    float soft_weight,
    int add_flag)
{
    int tid = (int)threadIdx.x;
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = __uint_as_float(0x7fc00000u);

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        unsigned long long baseIdx = (unsigned long long)row * (unsigned long long)cols;
        unsigned long long st = (unsigned long long)row * 6ULL;
        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ULL];
        float maxT = row_stats[st + 2ULL];
        float logSumTT = row_stats[st + 3ULL];
        float logSumS1 = row_stats[st + 4ULL];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(maxT) || aidn_kd_isnan(upstream)) {
            for (int c = tid; c < cols; c += 256) {
                grad_student[baseIdx + (unsigned long long)c] = qnan;
            }
            continue;
        }

        int y = target_indices[row];
        int valid = (y >= 0 && y < cols) ? 1 : 0;

        for (int c = tid; c < cols; c += 256) {
            unsigned long long off = baseIdx + (unsigned long long)c;
            float zs = student_logits[off];
            float pST = expf((zs - maxS) * inv_temp - logSumST);
            float pTT = expf((teacher_logits[off] - maxT) * inv_temp - logSumTT);
            float g = softScale * (pST - pTT);
            if (valid != 0) {
                float pS1 = expf((zs - maxS) - logSumS1);
                g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
            }
            if (add_flag != 0) grad_student[off] += g;
            else grad_student[off] = g;
        }
    }
}

extern ""C"" __global__ void kd_sparse_fwd_dense_f32(
    const float* student_logits,
    const float* top_probs,
    const int* top_indices,
    const float* dense_targets,
    float* row_stats,
    int rows,
    int cols,
    int k,
    float inv_temp,
    float temp_sq,
    float alpha,
    float soft_weight,
    int has_labels,
    int comp_offset)
{
    __shared__ float s_warp[8];
    __shared__ int s_topIdx[256];
    __shared__ float s_topProb[256];
    __shared__ unsigned int s_bloom[64];

    int tid = (int)threadIdx.x;
    float negInf = __uint_as_float(0xff800000u);
    float qnan = __uint_as_float(0x7fc00000u);

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        unsigned long long baseIdx = (unsigned long long)row * (unsigned long long)cols;
        unsigned long long kBase = (unsigned long long)row * (unsigned long long)k;
        unsigned long long st = (unsigned long long)row * 8ULL;

        for (int j = tid; j < k; j += 256) {
            s_topIdx[j] = top_indices[kBase + (unsigned long long)j];
            s_topProb[j] = top_probs[kBase + (unsigned long long)j];
        }
        __syncthreads();

        float lmaxS = negInf;
        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            float zs = student_logits[baseIdx + (unsigned long long)c];
            if (aidn_kd_nonfinite(zs)) {
                lmaxS = aidn_kd_max(lmaxS, zs);
            } else if (aidn_kd_isneginf(lmaxS)) {
                lmaxS = zs;
                lsumST = 1.0f;
                if (has_labels != 0) lsumS1 = 1.0f;
            } else if (zs > lmaxS) {
                lsumST = lsumST * aidn_kd_scaled_neg_exp(lmaxS, zs, inv_temp) + 1.0f;
                if (has_labels != 0) lsumS1 = lsumS1 * aidn_kd_scaled_neg_exp(lmaxS, zs, 1.0f) + 1.0f;
                lmaxS = zs;
            } else {
                lsumST += aidn_kd_scaled_neg_exp(zs, lmaxS, inv_temp);
                if (has_labels != 0) lsumS1 += aidn_kd_scaled_neg_exp(zs, lmaxS, 1.0f);
            }
        }
        float maxS = aidn_kd_block_reduce_max(lmaxS, s_warp, tid);

        if (aidn_kd_nonfinite(maxS)) {
            if (tid == 0) {
                for (int sIdx = 0; sIdx < 8; sIdx++) row_stats[st + (unsigned long long)sIdx] = qnan;
                if (comp_offset > 0) {
                    unsigned long long cb = (unsigned long long)comp_offset + (unsigned long long)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = qnan;
                    row_stats[cb + KD_HARD_CE] = (has_labels != 0) ? qnan : 0.0f;
                    row_stats[cb + KD_ENTROPY] = qnan;
                    row_stats[cb + KD_AGREEMENT] = qnan;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0) ? 1.0f : 0.0f;
                }
            }
            __syncthreads();
            continue;
        }

        float threadSumST = aidn_kd_isneginf(lmaxS) ? 0.0f : (lsumST * aidn_kd_scaled_neg_exp(lmaxS, maxS, inv_temp));
        float logSumST = logf(aidn_kd_block_reduce_sum(threadSumST, s_warp, tid));
        float logSumS1 = 0.0f;
        if (has_labels != 0) {
            float threadSumS1 = aidn_kd_isneginf(lmaxS) ? 0.0f : (lsumS1 * aidn_kd_scaled_neg_exp(lmaxS, maxS, 1.0f));
            logSumS1 = logf(aidn_kd_block_reduce_sum(threadSumS1, s_warp, tid));
        }

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        float lent = 0.0f;
        for (int j = tid; j < k; j += 256) {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            if (idx >= 0 && idx < cols) {
                int isFirst = 1;
                for (int m = 0; m < j; m++) {
                    if (s_topIdx[m] == idx) { isFirst = 0; break; }
                }
                float stuLog = (student_logits[baseIdx + (unsigned long long)idx] - maxS) * inv_temp - logSumST;
                lmT += q;
                if (isFirst != 0) lsTop += expf(stuLog);
                if (aidn_kd_isnan(q)) ltopKl = qnan;
                else if (q > 0.0f) ltopKl += q * (logf(q) - stuLog);
                if (comp_offset > 0 && (aidn_kd_isnan(q) || q > 0.0f)) lent -= q * logf(q);
            }
        }
        float mTeacher = aidn_kd_block_reduce_sum(lmT, s_warp, tid);
        float sTop = aidn_kd_block_reduce_sum(lsTop, s_warp, tid);
        float rowKl = aidn_kd_block_reduce_sum(ltopKl, s_warp, tid);
        float entRow = (comp_offset > 0) ? aidn_kd_block_reduce_sum(lent, s_warp, tid) : 0.0f;

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols) {
            qTail = aidn_kd_isnan(mTeacher) ? qnan : fmaxf(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f) {
                logSTail = logf(fastTail);
            } else {
                if (tid < 64) s_bloom[tid] = 0u;
                __syncthreads();
                if (tid == 0) {
                    for (int j = 0; j < k; j++) {
                        int idx = s_topIdx[j];
                        if (idx >= 0 && idx < cols) {
                            unsigned int h = ((unsigned int)idx * 2654435761u) >> 21u;
                            s_bloom[h >> 5u] |= (1u << (h & 31u));
                        }
                    }
                }
                __syncthreads();

                float lmaxTail = negInf;
                for (int c = tid; c < cols; c += 256) {
                    unsigned int h = ((unsigned int)c * 2654435761u) >> 21u;
                    int isTop = 0;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                        for (int j = 0; j < k; j++) {
                            if (s_topIdx[j] == c) { isTop = 1; break; }
                        }
                    }
                    if (!isTop) {
                        float l = (student_logits[baseIdx + (unsigned long long)c] - maxS) * inv_temp - logSumST;
                        lmaxTail = aidn_kd_max(lmaxTail, l);
                    }
                }
                float maxTailLog = aidn_kd_block_reduce_max(lmaxTail, s_warp, tid);
                if (!aidn_kd_isneginf(maxTailLog) && !aidn_kd_isnan(maxTailLog)) {
                    float ltailSum = 0.0f;
                    for (int c = tid; c < cols; c += 256) {
                        unsigned int h = ((unsigned int)c * 2654435761u) >> 21u;
                        int isTop = 0;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                            for (int j = 0; j < k; j++) {
                                if (s_topIdx[j] == c) { isTop = 1; break; }
                            }
                        }
                        if (!isTop) {
                            float l = (student_logits[baseIdx + (unsigned long long)c] - maxS) * inv_temp - logSumST;
                            ltailSum += expf(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + logf(aidn_kd_block_reduce_sum(ltailSum, s_warp, tid));
                } else if (aidn_kd_isnan(maxTailLog)) {
                    logSTail = qnan;
                }
            }
            if (aidn_kd_isnan(qTail)) rowKl = qnan;
            else if (qTail > 0.0f) rowKl += qTail * (logf(qTail) - logSTail);
            if (qTail > 0.0f) entRow -= qTail * logf(qTail);
        }

        float hardRow = 0.0f;
        if (has_labels != 0) {
            float lhard = 0.0f;
            for (int c = tid; c < cols; c += 256) {
                unsigned long long off = baseIdx + (unsigned long long)c;
                float tv = dense_targets[off];
                if (aidn_kd_isnan(tv) || tv > 0.0f || tv < 0.0f) {
                    lhard -= tv * ((student_logits[off] - maxS) - logSumS1);
                }
            }
            hardRow = aidn_kd_block_reduce_sum(lhard, s_warp, tid);
        }

        if (tid == 0) {
            row_stats[st] = maxS;
            row_stats[st + 1ULL] = logSumST;
            row_stats[st + 2ULL] = logSumS1;
            row_stats[st + 3ULL] = mTeacher;
            row_stats[st + 4ULL] = qTail;
            row_stats[st + 5ULL] = logSTail;
            row_stats[st + 6ULL] = soft_weight * (rowKl * temp_sq) + alpha * hardRow;
            row_stats[st + 7ULL] = 0.0f;
            if (comp_offset > 0) {
                int topIdx = -1;
                float topQ = 0.0f;
                for (int j = 0; j < k; j++) {
                    int idx = s_topIdx[j];
                    float q = s_topProb[j];
                    if (idx >= 0 && idx < cols && (topIdx < 0 || q > topQ)) { topIdx = idx; topQ = q; }
                }
                float agreeRow = (topIdx >= 0 && student_logits[baseIdx + (unsigned long long)topIdx] == maxS) ? 1.0f : 0.0f;
                if (comp_offset > 0) {
                    unsigned long long cb = (unsigned long long)comp_offset + (unsigned long long)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = rowKl * temp_sq;
                    row_stats[cb + KD_HARD_CE] = (has_labels != 0) ? hardRow : 0.0f;
                    row_stats[cb + KD_ENTROPY] = entRow;
                    row_stats[cb + KD_AGREEMENT] = agreeRow;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0) ? 1.0f : 0.0f;
                }
            }
        }
        __syncthreads();
    }
}

extern ""C"" __global__ void kd_sparse_fwd_index_f32(
    const float* student_logits,
    const float* top_probs,
    const int* top_indices,
    const int* target_indices,
    float* row_stats,
    int rows,
    int cols,
    int k,
    float inv_temp,
    float temp_sq,
    float alpha,
    float soft_weight,
    int comp_offset)
{
    __shared__ float s_warp[8];
    __shared__ int s_topIdx[256];
    __shared__ float s_topProb[256];
    __shared__ unsigned int s_bloom[64];

    int tid = (int)threadIdx.x;
    float negInf = __uint_as_float(0xff800000u);
    float qnan = __uint_as_float(0x7fc00000u);

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        unsigned long long baseIdx = (unsigned long long)row * (unsigned long long)cols;
        unsigned long long kBase = (unsigned long long)row * (unsigned long long)k;
        unsigned long long st = (unsigned long long)row * 8ULL;

        for (int j = tid; j < k; j += 256) {
            s_topIdx[j] = top_indices[kBase + (unsigned long long)j];
            s_topProb[j] = top_probs[kBase + (unsigned long long)j];
        }
        __syncthreads();

        float lmaxS = negInf;
        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            float zs = student_logits[baseIdx + (unsigned long long)c];
            if (aidn_kd_nonfinite(zs)) {
                lmaxS = aidn_kd_max(lmaxS, zs);
            } else if (aidn_kd_isneginf(lmaxS)) {
                lmaxS = zs;
                lsumST = 1.0f;
                lsumS1 = 1.0f;
            } else if (zs > lmaxS) {
                lsumST = lsumST * aidn_kd_scaled_neg_exp(lmaxS, zs, inv_temp) + 1.0f;
                lsumS1 = lsumS1 * aidn_kd_scaled_neg_exp(lmaxS, zs, 1.0f) + 1.0f;
                lmaxS = zs;
            } else {
                lsumST += aidn_kd_scaled_neg_exp(zs, lmaxS, inv_temp);
                lsumS1 += aidn_kd_scaled_neg_exp(zs, lmaxS, 1.0f);
            }
        }
        float maxS = aidn_kd_block_reduce_max(lmaxS, s_warp, tid);

        if (aidn_kd_nonfinite(maxS)) {
            if (tid == 0) {
                for (int sIdx = 0; sIdx < 8; sIdx++) row_stats[st + (unsigned long long)sIdx] = qnan;
                if (comp_offset > 0) {
                    unsigned long long cb = (unsigned long long)comp_offset + (unsigned long long)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = qnan;
                    row_stats[cb + KD_HARD_CE] = (target_indices[row] >= 0 && target_indices[row] < cols) ? qnan : 0.0f;
                    row_stats[cb + KD_ENTROPY] = qnan;
                    row_stats[cb + KD_AGREEMENT] = qnan;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (target_indices[row] >= 0 && target_indices[row] < cols) ? 1.0f : 0.0f;
                }
            }
            __syncthreads();
            continue;
        }

        float threadSumST = aidn_kd_isneginf(lmaxS) ? 0.0f : (lsumST * aidn_kd_scaled_neg_exp(lmaxS, maxS, inv_temp));
        float threadSumS1 = aidn_kd_isneginf(lmaxS) ? 0.0f : (lsumS1 * aidn_kd_scaled_neg_exp(lmaxS, maxS, 1.0f));
        float logSumST = logf(aidn_kd_block_reduce_sum(threadSumST, s_warp, tid));
        float logSumS1 = logf(aidn_kd_block_reduce_sum(threadSumS1, s_warp, tid));

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        float lent = 0.0f;
        for (int j = tid; j < k; j += 256) {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            if (idx >= 0 && idx < cols) {
                int isFirst = 1;
                for (int m = 0; m < j; m++) {
                    if (s_topIdx[m] == idx) { isFirst = 0; break; }
                }
                float stuLog = (student_logits[baseIdx + (unsigned long long)idx] - maxS) * inv_temp - logSumST;
                lmT += q;
                if (isFirst != 0) lsTop += expf(stuLog);
                if (aidn_kd_isnan(q)) ltopKl = qnan;
                else if (q > 0.0f) ltopKl += q * (logf(q) - stuLog);
                if (comp_offset > 0 && (aidn_kd_isnan(q) || q > 0.0f)) lent -= q * logf(q);
            }
        }
        float mTeacher = aidn_kd_block_reduce_sum(lmT, s_warp, tid);
        float sTop = aidn_kd_block_reduce_sum(lsTop, s_warp, tid);
        float rowKl = aidn_kd_block_reduce_sum(ltopKl, s_warp, tid);
        float entRow = (comp_offset > 0) ? aidn_kd_block_reduce_sum(lent, s_warp, tid) : 0.0f;

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols) {
            qTail = aidn_kd_isnan(mTeacher) ? qnan : fmaxf(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f) {
                logSTail = logf(fastTail);
            } else {
                if (tid < 64) s_bloom[tid] = 0u;
                __syncthreads();
                if (tid == 0) {
                    for (int j = 0; j < k; j++) {
                        int idx = s_topIdx[j];
                        if (idx >= 0 && idx < cols) {
                            unsigned int h = ((unsigned int)idx * 2654435761u) >> 21u;
                            s_bloom[h >> 5u] |= (1u << (h & 31u));
                        }
                    }
                }
                __syncthreads();

                float lmaxTail = negInf;
                for (int c = tid; c < cols; c += 256) {
                    unsigned int h = ((unsigned int)c * 2654435761u) >> 21u;
                    int isTop = 0;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                        for (int j = 0; j < k; j++) {
                            if (s_topIdx[j] == c) { isTop = 1; break; }
                        }
                    }
                    if (!isTop) {
                        float l = (student_logits[baseIdx + (unsigned long long)c] - maxS) * inv_temp - logSumST;
                        lmaxTail = aidn_kd_max(lmaxTail, l);
                    }
                }
                float maxTailLog = aidn_kd_block_reduce_max(lmaxTail, s_warp, tid);
                if (!aidn_kd_isneginf(maxTailLog) && !aidn_kd_isnan(maxTailLog)) {
                    float ltailSum = 0.0f;
                    for (int c = tid; c < cols; c += 256) {
                        unsigned int h = ((unsigned int)c * 2654435761u) >> 21u;
                        int isTop = 0;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                            for (int j = 0; j < k; j++) {
                                if (s_topIdx[j] == c) { isTop = 1; break; }
                            }
                        }
                        if (!isTop) {
                            float l = (student_logits[baseIdx + (unsigned long long)c] - maxS) * inv_temp - logSumST;
                            ltailSum += expf(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + logf(aidn_kd_block_reduce_sum(ltailSum, s_warp, tid));
                } else if (aidn_kd_isnan(maxTailLog)) {
                    logSTail = qnan;
                }
            }
            if (aidn_kd_isnan(qTail)) rowKl = qnan;
            else if (qTail > 0.0f) rowKl += qTail * (logf(qTail) - logSTail);
            if (qTail > 0.0f) entRow -= qTail * logf(qTail);
        }

        if (tid == 0) {
            int y = target_indices[row];
            float hardRow = (y >= 0 && y < cols)
                ? -((student_logits[baseIdx + (unsigned long long)y] - maxS) - logSumS1)
                : 0.0f;
            row_stats[st] = maxS;
            row_stats[st + 1ULL] = logSumST;
            row_stats[st + 2ULL] = logSumS1;
            row_stats[st + 3ULL] = mTeacher;
            row_stats[st + 4ULL] = qTail;
            row_stats[st + 5ULL] = logSTail;
            row_stats[st + 6ULL] = soft_weight * (rowKl * temp_sq) + alpha * hardRow;
            row_stats[st + 7ULL] = 0.0f;
            if (comp_offset > 0) {
                int topIdx = -1;
                float topQ = 0.0f;
                for (int j = 0; j < k; j++) {
                    int idx = s_topIdx[j];
                    float q = s_topProb[j];
                    if (idx >= 0 && idx < cols && (topIdx < 0 || q > topQ)) { topIdx = idx; topQ = q; }
                }
                float agreeRow = (topIdx >= 0 && student_logits[baseIdx + (unsigned long long)topIdx] == maxS) ? 1.0f : 0.0f;
                if (comp_offset > 0) {
                    unsigned long long cb = (unsigned long long)comp_offset + (unsigned long long)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = rowKl * temp_sq;
                    row_stats[cb + KD_HARD_CE] = hardRow;
                    row_stats[cb + KD_ENTROPY] = entRow;
                    row_stats[cb + KD_AGREEMENT] = agreeRow;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (target_indices[row] >= 0 && target_indices[row] < cols) ? 1.0f : 0.0f;
                }
            }
        }
        __syncthreads();
    }
}

extern ""C"" __global__ void kd_sparse_bwd_dense_f32(
    const float* student_logits,
    const float* top_probs,
    const int* top_indices,
    const float* dense_targets,
    const float* row_stats,
    const float* grad_out,
    float* grad_student,
    int rows,
    int cols,
    int k,
    float temp,
    float inv_temp,
    float alpha,
    float soft_weight,
    int has_labels,
    int add_flag)
{
    __shared__ float s_warp[8];
    __shared__ int s_topIdx[256];
    __shared__ float s_topProb[256];
    __shared__ float s_prevDst[256];

    int tid = (int)threadIdx.x;
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = __uint_as_float(0x7fc00000u);

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        unsigned long long baseIdx = (unsigned long long)row * (unsigned long long)cols;
        unsigned long long kBase = (unsigned long long)row * (unsigned long long)k;
        unsigned long long st = (unsigned long long)row * 8ULL;

        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ULL];
        float logSumS1 = row_stats[st + 2ULL];
        float mTeacher = row_stats[st + 3ULL];
        float qTail = row_stats[st + 4ULL];
        float logSTail = row_stats[st + 5ULL];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream)) {
            for (int c = tid; c < cols; c += 256) {
                grad_student[baseIdx + (unsigned long long)c] = qnan;
            }
            __syncthreads();
            continue;
        }

        for (int j = tid; j < k; j += 256) {
            int idx = top_indices[kBase + (unsigned long long)j];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs[kBase + (unsigned long long)j];
            s_prevDst[j] = (add_flag != 0 && idx >= 0 && idx < cols)
                ? grad_student[baseIdx + (unsigned long long)idx]
                : 0.0f;
        }
        __syncthreads();

        float totalMass = (k == cols) ? mTeacher : (mTeacher + qTail);
        int activeTail = (k < cols && qTail > 0.0f && !aidn_kd_isneginf(logSTail)) ? 1 : 0;
        int fastInvTail = (activeTail != 0 && logSTail > -80.0f && !aidn_kd_isnan(logSTail)) ? 1 : 0;
        float invSTail = (fastInvTail != 0) ? expf(-logSTail) : 0.0f;

        float rowTargetSum = 0.0f;
        if (has_labels != 0) {
            float lts = 0.0f;
            for (int c = tid; c < cols; c += 256) lts += dense_targets[baseIdx + (unsigned long long)c];
            rowTargetSum = aidn_kd_block_reduce_sum(lts, s_warp, tid);
        }

        for (int c = tid; c < cols; c += 256) {
            unsigned long long off = baseIdx + (unsigned long long)c;
            float zs = student_logits[off];
            float l = (zs - maxS) * inv_temp - logSumST;
            float pST = expf(l);
            float tailTarget = 0.0f;
            if (activeTail != 0) {
                float tailRatio = (fastInvTail != 0)
                    ? ((l - logSTail >= 2.0f) ? 7.38905609893f : (pST * invSTail))
                    : expf(fminf(l - logSTail, 2.0f));
                tailTarget = qTail * tailRatio;
            }
            float g = softScale * (totalMass * pST - tailTarget);
            if (has_labels != 0) {
                float pS1 = expf((zs - maxS) - logSumS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[off]);
            }
            if (add_flag != 0) grad_student[off] += g;
            else grad_student[off] = g;
        }
        __syncthreads();

        for (int j = tid; j < k; j += 256) {
            int c = s_topIdx[j];
            if (c >= 0 && c < cols) {
                int isFirst = 1;
                float qSum = s_topProb[j];
                for (int m = 0; m < k; m++) {
                    if (s_topIdx[m] == c) {
                        if (m < j) { isFirst = 0; break; }
                        if (m > j) { qSum += s_topProb[m]; }
                    }
                }
                if (isFirst != 0) {
                    unsigned long long off = baseIdx + (unsigned long long)c;
                    float zs = student_logits[off];
                    float pST = expf((zs - maxS) * inv_temp - logSumST);
                    float g = softScale * (totalMass * pST - qSum);
                    if (has_labels != 0) {
                        float pS1 = expf((zs - maxS) - logSumS1);
                        g += hardScale * (rowTargetSum * pS1 - dense_targets[off]);
                    }
                    grad_student[off] = s_prevDst[j] + g;
                }
            }
        }
        __syncthreads();
    }
}

extern ""C"" __global__ void kd_sparse_bwd_index_f32(
    const float* student_logits,
    const float* top_probs,
    const int* top_indices,
    const int* target_indices,
    const float* row_stats,
    const float* grad_out,
    float* grad_student,
    int rows,
    int cols,
    int k,
    float temp,
    float inv_temp,
    float alpha,
    float soft_weight,
    int add_flag)
{
    __shared__ int s_topIdx[256];
    __shared__ float s_topProb[256];
    __shared__ float s_prevDst[256];

    int tid = (int)threadIdx.x;
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = __uint_as_float(0x7fc00000u);

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        unsigned long long baseIdx = (unsigned long long)row * (unsigned long long)cols;
        unsigned long long kBase = (unsigned long long)row * (unsigned long long)k;
        unsigned long long st = (unsigned long long)row * 8ULL;

        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ULL];
        float logSumS1 = row_stats[st + 2ULL];
        float mTeacher = row_stats[st + 3ULL];
        float qTail = row_stats[st + 4ULL];
        float logSTail = row_stats[st + 5ULL];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream)) {
            for (int c = tid; c < cols; c += 256) {
                grad_student[baseIdx + (unsigned long long)c] = qnan;
            }
            __syncthreads();
            continue;
        }

        for (int j = tid; j < k; j += 256) {
            int idx = top_indices[kBase + (unsigned long long)j];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs[kBase + (unsigned long long)j];
            s_prevDst[j] = (add_flag != 0 && idx >= 0 && idx < cols)
                ? grad_student[baseIdx + (unsigned long long)idx]
                : 0.0f;
        }
        __syncthreads();

        float totalMass = (k == cols) ? mTeacher : (mTeacher + qTail);
        int activeTail = (k < cols && qTail > 0.0f && !aidn_kd_isneginf(logSTail)) ? 1 : 0;
        int fastInvTail = (activeTail != 0 && logSTail > -80.0f && !aidn_kd_isnan(logSTail)) ? 1 : 0;
        float invSTail = (fastInvTail != 0) ? expf(-logSTail) : 0.0f;
        int y = target_indices[row];
        int valid = (y >= 0 && y < cols) ? 1 : 0;

        for (int c = tid; c < cols; c += 256) {
            unsigned long long off = baseIdx + (unsigned long long)c;
            float zs = student_logits[off];
            float l = (zs - maxS) * inv_temp - logSumST;
            float pST = expf(l);
            float tailTarget = 0.0f;
            if (activeTail != 0) {
                float tailRatio = (fastInvTail != 0)
                    ? ((l - logSTail >= 2.0f) ? 7.38905609893f : (pST * invSTail))
                    : expf(fminf(l - logSTail, 2.0f));
                tailTarget = qTail * tailRatio;
            }
            float g = softScale * (totalMass * pST - tailTarget);
            if (valid != 0) {
                float pS1 = expf((zs - maxS) - logSumS1);
                g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
            }
            if (add_flag != 0) grad_student[off] += g;
            else grad_student[off] = g;
        }
        __syncthreads();

        for (int j = tid; j < k; j += 256) {
            int c = s_topIdx[j];
            if (c >= 0 && c < cols) {
                int isFirst = 1;
                float qSum = s_topProb[j];
                for (int m = 0; m < k; m++) {
                    if (s_topIdx[m] == c) {
                        if (m < j) { isFirst = 0; break; }
                        if (m > j) { qSum += s_topProb[m]; }
                    }
                }
                if (isFirst != 0) {
                    unsigned long long off = baseIdx + (unsigned long long)c;
                    float zs = student_logits[off];
                    float pST = expf((zs - maxS) * inv_temp - logSumST);
                    float g = softScale * (totalMass * pST - qSum);
                    if (valid != 0) {
                        float pS1 = expf((zs - maxS) - logSumS1);
                        g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
                    }
                    grad_student[off] = s_prevDst[j] + g;
                }
            }
        }
        __syncthreads();
    }
}

// Gradient of the sparse Top-K + tail-bucket KL with respect to the teacher's Top-K probabilities. With the
// teacher's remainder mass q_tail = 1 - sum_j q_j, dKL/dq_j = (log q_j + 1 - log p_j) - (log q_tail + 1 - log p_tail),
// p the student's temperature softmax and p_tail its mass outside the Top-K, scaled by upstream * soft_weight * T^2.
// One thread per (row, slot); the row statistics come from the sparse forward.
extern ""C"" __global__ void kd_sparse_bwd_teacher_f32(
    const float* student_logits,
    const float* top_probs,
    const int* top_indices,
    const float* row_stats,
    const float* grad_out,
    float* grad_top_probs,
    int rows,
    int cols,
    int k,
    float inv_temp,
    float soft_weight_temp_sq,
    int add_flag)
{
    float upstream = grad_out[0] / (float)rows;
    float scale = upstream * soft_weight_temp_sq;
    float qnan = __uint_as_float(0x7fc00000u);
    long long total = (long long)rows * (long long)k;
    long long stride = (long long)gridDim.x * (long long)blockDim.x;
    for (long long i = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x; i < total; i += stride) {
        int row = (int)(i / (long long)k);
        unsigned long long st = (unsigned long long)row * 8ULL;
        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ULL];
        float mTeacher = row_stats[st + 3ULL];
        float qTail = row_stats[st + 4ULL];
        float logSTail = row_stats[st + 5ULL];
        float g;
        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream)) {
            g = qnan;
        } else {
            float tailTerm = (k < cols && mTeacher < 1.0f && qTail > 0.0f) ? (logf(qTail) + 1.0f - logSTail) : 0.0f;
            float q = top_probs[i];
            int idx = top_indices[i];
            float topTerm = 0.0f;
            if (q > 0.0f && idx >= 0 && idx < cols) {
                float logP = (student_logits[(unsigned long long)row * (unsigned long long)cols + (unsigned long long)idx] - maxS) * inv_temp - logSumST;
                topTerm = logf(q) + 1.0f - logP;
            }
            g = scale * (topTerm - tailTerm);
        }
        if (add_flag != 0) grad_top_probs[i] += g;
        else grad_top_probs[i] = g;
    }
}

extern ""C"" __global__ void kd_temp_softmax_topk_f32(
    const float* logits,
    float* top_probs,
    int* top_indices,
    int rows,
    int cols,
    int k,
    float inv_temp)
{
    __shared__ float s_warp[8];
    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    __shared__ float s_winVal;
    __shared__ int s_winIdx;

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    float negInf = __uint_as_float(0xff800000u);
    float qnan = __uint_as_float(0x7fc00000u);

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        unsigned long long baseIdx = (unsigned long long)row * (unsigned long long)cols;
        float v0 = negInf, v1 = negInf, v2 = negInf, v3 = negInf;
        int i0 = -1, i1 = -1, i2 = -1, i3 = -1;
        int myTotal = 0;
        float lmax = negInf;
        float lsum = 0.0f;

        for (int c = tid; c < cols; c += 256) {
            float v = logits[baseIdx + (unsigned long long)c];
            if (aidn_kd_nonfinite(v)) {
                lmax = aidn_kd_max(lmax, v);
            } else if (aidn_kd_isneginf(lmax)) {
                lmax = v;
                lsum = 1.0f;
            } else if (v > lmax) {
                lsum = lsum * aidn_kd_scaled_neg_exp(lmax, v, inv_temp) + 1.0f;
                lmax = v;
            } else {
                lsum += aidn_kd_scaled_neg_exp(v, lmax, inv_temp);
            }
            myTotal++;
            if (aidn_kd_topk_before(v, c, v3, i3)) {
                if (aidn_kd_topk_before(v, c, v0, i0)) {
                    v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = c;
                } else if (aidn_kd_topk_before(v, c, v1, i1)) {
                    v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = c;
                } else if (aidn_kd_topk_before(v, c, v2, i2)) {
                    v3 = v2; i3 = i2; v2 = v; i2 = c;
                } else {
                    v3 = v; i3 = c;
                }
            }
        }

        float maxZ = aidn_kd_block_reduce_max(lmax, s_warp, tid);
        float logSum;
        if (aidn_kd_nonfinite(maxZ)) {
            logSum = qnan;
        } else {
            float threadSum = aidn_kd_isneginf(lmax) ? 0.0f : (lsum * aidn_kd_scaled_neg_exp(lmax, maxZ, inv_temp));
            logSum = logf(aidn_kd_block_reduce_sum(threadSum, s_warp, tid));
        }

        int popped = 0;
        unsigned long long outBase = (unsigned long long)row * (unsigned long long)k;

        for (int step = 0; step < k; step++) {
            float candVal = v0;
            int candIdx = i0;
            for (int offset = 16; offset > 0; offset >>= 1) {
                float otherVal = __shfl_down_sync(0xffffffffu, candVal, offset);
                int otherIdx = __shfl_down_sync(0xffffffffu, candIdx, offset);
                if (aidn_kd_topk_before(otherVal, otherIdx, candVal, candIdx)) {
                    candVal = otherVal;
                    candIdx = otherIdx;
                }
            }
            if (lane == 0) {
                s_val[wid] = candVal;
                s_idx[wid] = candIdx;
            }
            __syncthreads();

            if (wid == 0) {
                float wVal = (tid < 8) ? s_val[tid] : negInf;
                int wIdx = (tid < 8) ? s_idx[tid] : -1;
                for (int offset = 4; offset > 0; offset >>= 1) {
                    float otherVal = __shfl_down_sync(0xffffffffu, wVal, offset);
                    int otherIdx = __shfl_down_sync(0xffffffffu, wIdx, offset);
                    if (aidn_kd_topk_before(otherVal, otherIdx, wVal, wIdx)) {
                        wVal = otherVal;
                        wIdx = otherIdx;
                    }
                }
                if (tid == 0) {
                    s_winVal = wVal;
                    s_winIdx = wIdx;
                    top_indices[outBase + (unsigned long long)step] = wIdx;
                    top_probs[outBase + (unsigned long long)step] = (aidn_kd_isnan(wVal) || aidn_kd_isnan(logSum))
                        ? qnan
                        : (aidn_kd_isneginf(wVal) ? 0.0f : expf((wVal - maxZ) * inv_temp - logSum));
                }
            }
            __syncthreads();

            float winVal = s_winVal;
            int winIdx = s_winIdx;

            if (i0 >= 0 && i0 == winIdx) {
                v0 = v1; i0 = i1;
                v1 = v2; i1 = i2;
                v2 = v3; i2 = i3;
                v3 = negInf; i3 = -1;
                popped++;
                if (i0 < 0 && popped < myTotal) {
                    for (int c = tid; c < cols; c += 256) {
                        float v = logits[baseIdx + (unsigned long long)c];
                        if (!aidn_kd_topk_before(winVal, winIdx, v, c)) continue;
                        if (aidn_kd_topk_before(v, c, v3, i3)) {
                            if (aidn_kd_topk_before(v, c, v0, i0)) {
                                v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = c;
                            } else if (aidn_kd_topk_before(v, c, v1, i1)) {
                                v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = c;
                            } else if (aidn_kd_topk_before(v, c, v2, i2)) {
                                v3 = v2; i3 = i2; v2 = v; i2 = c;
                            } else {
                                v3 = v; i3 = c;
                            }
                        }
                    }
                }
            }
        }
    }
}
" + TailLogSumExpKernels.CudaSource;
}
