// Copyright (c) CrowdTrainer LLC. All rights reserved.

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL.Kernels;

/// <summary>
/// Fused OpenCL kernels for full-vocabulary knowledge distillation, sparse Top-K + tail-bucket
/// knowledge distillation, and temperature-scaled softmax Top-K extraction.
/// </summary>
internal static class OpenClKnowledgeDistillationKernels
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
inline int aidn_kd_isnan(float v) {
    uint bits = as_uint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

inline int aidn_kd_isneginf(float v) {
    return as_uint(v) == 0xff800000u;
}

inline int aidn_kd_nonfinite(float v) {
    return (as_uint(v) & 0x7f800000u) == 0x7f800000u;
}

inline float aidn_kd_max(float a, float b) {
    if (aidn_kd_isnan(a)) return a;
    if (aidn_kd_isnan(b)) return b;
    return (b > a) ? b : a;
}

inline float aidn_kd_wg_reduce_sum(float val, __local float* sdata, int tid, int blockSize) {
    sdata[tid] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = blockSize >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] += sdata[tid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float total = sdata[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return total;
}

inline float aidn_kd_wg_reduce_max(float val, __local float* sdata, int tid, int blockSize) {
    sdata[tid] = val;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = blockSize >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float res = sdata[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return res;
}

inline int aidn_kd_topk_before(float va, int ia, float vb, int ib) {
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

__kernel void kd_reduce_loss_strided_f32(
    __global const float* row_stats,
    __global float* loss_out,
    const int rows,
    const int stride,
    const int slot)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    float localSum = 0.0f;
    for (int r = tid; r < rows; r += blockSize) {
        ulong idx = (ulong)r * (ulong)stride + (ulong)slot;
        localSum += row_stats[idx];
    }
    float total = aidn_kd_wg_reduce_sum(localSum, sdata, tid, blockSize);
    if (tid == 0) {
        loss_out[0] = total / (float)rows;
    }
}

__kernel void kd_accumulate_components_f32(
    __global const float* row_stats,
    __global float* accumulator,
    const int rows,
    const int comp_offset)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    // Each chunk's count is exactly representable throughout the FP32 reduction.
    for (int start = 0; start < rows; ) {
        int length = rows - start;
        if (length > KD_MAX_EXACT_COUNT) length = KD_MAX_EXACT_COUNT;
        for (int slot = 0; slot < KD_COUNT; slot++) {
            float localSum = 0.0f;
            for (int r = tid; r < length; r += blockSize) {
                ulong cb = (ulong)comp_offset + (ulong)(start + r) * KD_COUNT;
                localSum += row_stats[cb + slot];
            }
            float total = aidn_kd_wg_reduce_sum(localSum, sdata, tid, blockSize);
            if (tid == 0) {
                float old = accumulator[slot];
                accumulator[slot] = (slot == KD_ROWS || slot == KD_LABELED_ROWS) && total > KD_MAX_EXACT_COUNT - old
                    ? as_float(0x7fc00000u) : old + total;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        start += length;
    }
}

__kernel void kd_full_fwd_dense_f32(
    __global const float* student_logits,
    __global const float* teacher_logits,
    __global const float* dense_targets,
    __global float* row_stats,
    const int rows,
    const int cols,
    const float inv_temp,
    const float temp_sq,
    const float alpha,
    const float soft_weight,
    const int has_labels,
    const int comp_offset)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float negInf = as_float(0xff800000u);
    float qnan = as_float(0x7fc00000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        ulong baseIdx = (ulong)row * (ulong)cols;
        ulong st = (ulong)row * 6ul;
        float lmaxS = negInf;
        float lmaxT = negInf;
        for (int c = tid; c < cols; c += blockSize) {
            ulong off = baseIdx + (ulong)c;
            lmaxS = aidn_kd_max(lmaxS, student_logits[off]);
            lmaxT = aidn_kd_max(lmaxT, teacher_logits[off]);
        }
        float maxS = aidn_kd_wg_reduce_max(lmaxS, sdata, tid, blockSize);
        float maxT = aidn_kd_wg_reduce_max(lmaxT, sdata, tid, blockSize);

        if (aidn_kd_nonfinite(maxS) || aidn_kd_nonfinite(maxT)) {
            if (tid == 0) {
                for (int sIdx = 0; sIdx < 6; sIdx++) row_stats[st + (ulong)sIdx] = qnan;
                if (comp_offset > 0) {
                    ulong cb = (ulong)comp_offset + (ulong)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = qnan;
                    row_stats[cb + KD_HARD_CE] = (has_labels != 0) ? qnan : 0.0f;
                    row_stats[cb + KD_ENTROPY] = qnan;
                    row_stats[cb + KD_AGREEMENT] = qnan;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0) ? 1.0f : 0.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            continue;
        }

        float lsumST = 0.0f;
        float lsumTT = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            ulong off = baseIdx + (ulong)c;
            float zs = student_logits[off];
            lsumST += exp((zs - maxS) * inv_temp);
            lsumTT += exp((teacher_logits[off] - maxT) * inv_temp);
            if (has_labels != 0) lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float logSumTT = log(aidn_kd_wg_reduce_sum(lsumTT, sdata, tid, blockSize));
        float logSumS1 = (has_labels != 0) ? log(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize)) : 0.0f;

        float lkl = 0.0f;
        float lent = 0.0f;
        float lagree = 0.0f;
        float lhard = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            ulong off = baseIdx + (ulong)c;
            float zs = student_logits[off];
            float u = (teacher_logits[off] - maxT) * inv_temp - logSumTT;
            float pT = exp(u);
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
        float klRow = aidn_kd_wg_reduce_sum(lkl, sdata, tid, blockSize);
        float entRow = 0.0f;
        float agreeRow = 0.0f;
        if (comp_offset > 0) {
            entRow = aidn_kd_wg_reduce_sum(lent, sdata, tid, blockSize);
            agreeRow = aidn_kd_wg_reduce_max(lagree, sdata, tid, blockSize);
        }
        float hardRow = (has_labels != 0) ? aidn_kd_wg_reduce_sum(lhard, sdata, tid, blockSize) : 0.0f;
        if (tid == 0) {
            row_stats[st] = maxS;
            row_stats[st + 1ul] = logSumST;
            row_stats[st + 2ul] = maxT;
            row_stats[st + 3ul] = logSumTT;
            row_stats[st + 4ul] = logSumS1;
            row_stats[st + 5ul] = soft_weight * (klRow * temp_sq) + alpha * hardRow;
            if (comp_offset > 0) {
                ulong cb = (ulong)comp_offset + (ulong)row * KD_COUNT;
                row_stats[cb + KD_SOFT_KL] = klRow * temp_sq;
                row_stats[cb + KD_HARD_CE] = (has_labels != 0) ? hardRow : 0.0f;
                row_stats[cb + KD_ENTROPY] = entRow;
                row_stats[cb + KD_AGREEMENT] = agreeRow;
                row_stats[cb + KD_ROWS] = 1.0f;
                row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0) ? 1.0f : 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void kd_full_fwd_index_f32(
    __global const float* student_logits,
    __global const float* teacher_logits,
    __global const int* target_indices,
    __global float* row_stats,
    const int rows,
    const int cols,
    const float inv_temp,
    const float temp_sq,
    const float alpha,
    const float soft_weight,
    const int comp_offset)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float negInf = as_float(0xff800000u);
    float qnan = as_float(0x7fc00000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        ulong baseIdx = (ulong)row * (ulong)cols;
        ulong st = (ulong)row * 6ul;
        float lmaxS = negInf;
        float lmaxT = negInf;
        for (int c = tid; c < cols; c += blockSize) {
            ulong off = baseIdx + (ulong)c;
            lmaxS = aidn_kd_max(lmaxS, student_logits[off]);
            lmaxT = aidn_kd_max(lmaxT, teacher_logits[off]);
        }
        float maxS = aidn_kd_wg_reduce_max(lmaxS, sdata, tid, blockSize);
        float maxT = aidn_kd_wg_reduce_max(lmaxT, sdata, tid, blockSize);

        if (aidn_kd_nonfinite(maxS) || aidn_kd_nonfinite(maxT)) {
            if (tid == 0) {
                for (int sIdx = 0; sIdx < 6; sIdx++) row_stats[st + (ulong)sIdx] = qnan;
                if (comp_offset > 0) {
                    ulong cb = (ulong)comp_offset + (ulong)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = qnan;
                    row_stats[cb + KD_HARD_CE] = (target_indices[row] >= 0 && target_indices[row] < cols) ? qnan : 0.0f;
                    row_stats[cb + KD_ENTROPY] = qnan;
                    row_stats[cb + KD_AGREEMENT] = qnan;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (target_indices[row] >= 0 && target_indices[row] < cols) ? 1.0f : 0.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            continue;
        }

        float lsumST = 0.0f;
        float lsumTT = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            ulong off = baseIdx + (ulong)c;
            float zs = student_logits[off];
            lsumST += exp((zs - maxS) * inv_temp);
            lsumTT += exp((teacher_logits[off] - maxT) * inv_temp);
            lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float logSumTT = log(aidn_kd_wg_reduce_sum(lsumTT, sdata, tid, blockSize));
        float logSumS1 = log(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize));

        float lkl = 0.0f;
        float lent = 0.0f;
        float lagree = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            ulong off = baseIdx + (ulong)c;
            float u = (teacher_logits[off] - maxT) * inv_temp - logSumTT;
            float pT = exp(u);
            if (comp_offset > 0) {
                if (pT > 0.0f) lent -= pT * u;
                if (student_logits[off] == maxS && teacher_logits[off] == maxT) lagree = 1.0f;
            }
            if (pT > 0.0f) {
                float v = (student_logits[off] - maxS) * inv_temp - logSumST;
                lkl += pT * (u - v);
            }
        }
        float klRow = aidn_kd_wg_reduce_sum(lkl, sdata, tid, blockSize);
        float entRow = 0.0f;
        float agreeRow = 0.0f;
        if (comp_offset > 0) {
            entRow = aidn_kd_wg_reduce_sum(lent, sdata, tid, blockSize);
            agreeRow = aidn_kd_wg_reduce_max(lagree, sdata, tid, blockSize);
        }
        if (tid == 0) {
            int y = target_indices[row];
            float hardRow = (y >= 0 && y < cols)
                ? -((student_logits[baseIdx + (ulong)y] - maxS) - logSumS1)
                : 0.0f;
            row_stats[st] = maxS;
            row_stats[st + 1ul] = logSumST;
            row_stats[st + 2ul] = maxT;
            row_stats[st + 3ul] = logSumTT;
            row_stats[st + 4ul] = logSumS1;
            row_stats[st + 5ul] = soft_weight * (klRow * temp_sq) + alpha * hardRow;
            if (comp_offset > 0) {
                ulong cb = (ulong)comp_offset + (ulong)row * KD_COUNT;
                row_stats[cb + KD_SOFT_KL] = klRow * temp_sq;
                row_stats[cb + KD_HARD_CE] = hardRow;
                row_stats[cb + KD_ENTROPY] = entRow;
                row_stats[cb + KD_AGREEMENT] = agreeRow;
                row_stats[cb + KD_ROWS] = 1.0f;
                row_stats[cb + KD_LABELED_ROWS] = (target_indices[row] >= 0 && target_indices[row] < cols) ? 1.0f : 0.0f;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void kd_full_bwd_dense_f32(
    __global const float* student_logits,
    __global const float* teacher_logits,
    __global const float* dense_targets,
    __global const float* row_stats,
    __global const float* grad_out,
    __global float* grad_student,
    const int rows,
    const int cols,
    const float temp,
    const float inv_temp,
    const float alpha,
    const float soft_weight,
    const int has_labels,
    const int add_flag)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = as_float(0x7fc00000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        ulong baseIdx = (ulong)row * (ulong)cols;
        ulong st = (ulong)row * 6ul;
        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ul];
        float maxT = row_stats[st + 2ul];
        float logSumTT = row_stats[st + 3ul];
        float logSumS1 = row_stats[st + 4ul];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(maxT) || aidn_kd_isnan(upstream)) {
            for (int c = tid; c < cols; c += blockSize) {
                grad_student[baseIdx + (ulong)c] = qnan;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            continue;
        }

        float rowTargetSum = 0.0f;
        if (has_labels != 0) {
            float lts = 0.0f;
            for (int c = tid; c < cols; c += blockSize) lts += dense_targets[baseIdx + (ulong)c];
            rowTargetSum = aidn_kd_wg_reduce_sum(lts, sdata, tid, blockSize);
        }

        for (int c = tid; c < cols; c += blockSize) {
            ulong off = baseIdx + (ulong)c;
            float zs = student_logits[off];
            float pST = exp((zs - maxS) * inv_temp - logSumST);
            float pTT = exp((teacher_logits[off] - maxT) * inv_temp - logSumTT);
            float g = softScale * (pST - pTT);
            if (has_labels != 0) {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[off]);
            }
            if (add_flag != 0) grad_student[off] += g;
            else grad_student[off] = g;
        }
    }
}

__kernel void kd_full_bwd_index_f32(
    __global const float* student_logits,
    __global const float* teacher_logits,
    __global const int* target_indices,
    __global const float* row_stats,
    __global const float* grad_out,
    __global float* grad_student,
    const int rows,
    const int cols,
    const float temp,
    const float inv_temp,
    const float alpha,
    const float soft_weight,
    const int add_flag)
{
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = as_float(0x7fc00000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        ulong baseIdx = (ulong)row * (ulong)cols;
        ulong st = (ulong)row * 6ul;
        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ul];
        float maxT = row_stats[st + 2ul];
        float logSumTT = row_stats[st + 3ul];
        float logSumS1 = row_stats[st + 4ul];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(maxT) || aidn_kd_isnan(upstream)) {
            for (int c = tid; c < cols; c += blockSize) {
                grad_student[baseIdx + (ulong)c] = qnan;
            }
            continue;
        }

        int y = target_indices[row];
        int valid = (y >= 0 && y < cols) ? 1 : 0;

        for (int c = tid; c < cols; c += blockSize) {
            ulong off = baseIdx + (ulong)c;
            float zs = student_logits[off];
            float pST = exp((zs - maxS) * inv_temp - logSumST);
            float pTT = exp((teacher_logits[off] - maxT) * inv_temp - logSumTT);
            float g = softScale * (pST - pTT);
            if (valid != 0) {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
            }
            if (add_flag != 0) grad_student[off] += g;
            else grad_student[off] = g;
        }
    }
}

__kernel void kd_sparse_fwd_dense_f32(
    __global const float* student_logits,
    __global const float* top_probs,
    __global const int* top_indices,
    __global const float* dense_targets,
    __global float* row_stats,
    const int rows,
    const int cols,
    const int k,
    const float inv_temp,
    const float temp_sq,
    const float alpha,
    const float soft_weight,
    const int has_labels,
    const int comp_offset)
{
    __local float sdata[256];
    __local int s_topIdx[256];
    __local float s_topProb[256];
    __local uint s_bloom[64];

    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float negInf = as_float(0xff800000u);
    float qnan = as_float(0x7fc00000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        ulong baseIdx = (ulong)row * (ulong)cols;
        ulong kBase = (ulong)row * (ulong)k;
        ulong st = (ulong)row * 8ul;

        for (int j = tid; j < k; j += blockSize) {
            s_topIdx[j] = top_indices[kBase + (ulong)j];
            s_topProb[j] = top_probs[kBase + (ulong)j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float lmaxS = negInf;
        for (int c = tid; c < cols; c += blockSize) {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + (ulong)c]);
        }
        float maxS = aidn_kd_wg_reduce_max(lmaxS, sdata, tid, blockSize);

        if (aidn_kd_nonfinite(maxS)) {
            if (tid == 0) {
                for (int sIdx = 0; sIdx < 8; sIdx++) row_stats[st + (ulong)sIdx] = qnan;
                if (comp_offset > 0) {
                    ulong cb = (ulong)comp_offset + (ulong)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = qnan;
                    row_stats[cb + KD_HARD_CE] = (has_labels != 0) ? qnan : 0.0f;
                    row_stats[cb + KD_ENTROPY] = qnan;
                    row_stats[cb + KD_AGREEMENT] = qnan;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0) ? 1.0f : 0.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            continue;
        }

        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + (ulong)c];
            lsumST += exp((zs - maxS) * inv_temp);
            if (has_labels != 0) lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float logSumS1 = (has_labels != 0) ? log(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize)) : 0.0f;

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        float lent = 0.0f;
        for (int j = tid; j < k; j += blockSize) {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            if (idx >= 0 && idx < cols) {
                int isFirst = 1;
                for (int m = 0; m < j; m++) {
                    if (s_topIdx[m] == idx) { isFirst = 0; break; }
                }
                float stuLog = (student_logits[baseIdx + (ulong)idx] - maxS) * inv_temp - logSumST;
                lmT += q;
                if (isFirst != 0) lsTop += exp(stuLog);
                if (aidn_kd_isnan(q)) ltopKl = qnan;
                else if (q > 0.0f) ltopKl += q * (log(q) - stuLog);
                if (comp_offset > 0 && (aidn_kd_isnan(q) || q > 0.0f)) lent -= q * log(q);
            }
        }
        float mTeacher = aidn_kd_wg_reduce_sum(lmT, sdata, tid, blockSize);
        float sTop = aidn_kd_wg_reduce_sum(lsTop, sdata, tid, blockSize);
        float rowKl = aidn_kd_wg_reduce_sum(ltopKl, sdata, tid, blockSize);
        float entRow = (comp_offset > 0) ? aidn_kd_wg_reduce_sum(lent, sdata, tid, blockSize) : 0.0f;

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols) {
            qTail = aidn_kd_isnan(mTeacher) ? qnan : fmax(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f) {
                logSTail = log(fastTail);
            } else {
                for (int b = tid; b < 64; b += blockSize) s_bloom[b] = 0u;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (tid == 0) {
                    for (int j = 0; j < k; j++) {
                        int idx = s_topIdx[j];
                        if (idx >= 0 && idx < cols) {
                            uint h = ((uint)idx * 2654435761u) >> 21u;
                            s_bloom[h >> 5u] |= (1u << (h & 31u));
                        }
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                float lmaxTail = negInf;
                for (int c = tid; c < cols; c += blockSize) {
                    uint h = ((uint)c * 2654435761u) >> 21u;
                    int isTop = 0;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                        for (int j = 0; j < k; j++) {
                            if (s_topIdx[j] == c) { isTop = 1; break; }
                        }
                    }
                    if (!isTop) {
                        float l = (student_logits[baseIdx + (ulong)c] - maxS) * inv_temp - logSumST;
                        lmaxTail = aidn_kd_max(lmaxTail, l);
                    }
                }
                float maxTailLog = aidn_kd_wg_reduce_max(lmaxTail, sdata, tid, blockSize);
                if (!aidn_kd_isneginf(maxTailLog) && !aidn_kd_isnan(maxTailLog)) {
                    float ltailSum = 0.0f;
                    for (int c = tid; c < cols; c += blockSize) {
                        uint h = ((uint)c * 2654435761u) >> 21u;
                        int isTop = 0;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                            for (int j = 0; j < k; j++) {
                                if (s_topIdx[j] == c) { isTop = 1; break; }
                            }
                        }
                        if (!isTop) {
                            float l = (student_logits[baseIdx + (ulong)c] - maxS) * inv_temp - logSumST;
                            ltailSum += exp(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + log(aidn_kd_wg_reduce_sum(ltailSum, sdata, tid, blockSize));
                } else if (aidn_kd_isnan(maxTailLog)) {
                    logSTail = qnan;
                }
            }
            if (aidn_kd_isnan(qTail)) rowKl = qnan;
            else if (qTail > 0.0f) rowKl += qTail * (log(qTail) - logSTail);
            if (qTail > 0.0f) entRow -= qTail * log(qTail);
        }

        float hardRow = 0.0f;
        if (has_labels != 0) {
            float lhard = 0.0f;
            for (int c = tid; c < cols; c += blockSize) {
                ulong off = baseIdx + (ulong)c;
                float tv = dense_targets[off];
                if (aidn_kd_isnan(tv) || tv > 0.0f || tv < 0.0f) {
                    lhard -= tv * ((student_logits[off] - maxS) - logSumS1);
                }
            }
            hardRow = aidn_kd_wg_reduce_sum(lhard, sdata, tid, blockSize);
        }

        if (tid == 0) {
            row_stats[st] = maxS;
            row_stats[st + 1ul] = logSumST;
            row_stats[st + 2ul] = logSumS1;
            row_stats[st + 3ul] = mTeacher;
            row_stats[st + 4ul] = qTail;
            row_stats[st + 5ul] = logSTail;
            row_stats[st + 6ul] = soft_weight * (rowKl * temp_sq) + alpha * hardRow;
            row_stats[st + 7ul] = 0.0f;
            if (comp_offset > 0) {
                int topIdx = -1;
                float topQ = 0.0f;
                for (int j = 0; j < k; j++) {
                    int idx = s_topIdx[j];
                    float q = s_topProb[j];
                    if (idx >= 0 && idx < cols && (topIdx < 0 || q > topQ)) { topIdx = idx; topQ = q; }
                }
                float agreeRow = (topIdx >= 0 && student_logits[baseIdx + (ulong)topIdx] == maxS) ? 1.0f : 0.0f;
                if (comp_offset > 0) {
                    ulong cb = (ulong)comp_offset + (ulong)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = rowKl * temp_sq;
                    row_stats[cb + KD_HARD_CE] = (has_labels != 0) ? hardRow : 0.0f;
                    row_stats[cb + KD_ENTROPY] = entRow;
                    row_stats[cb + KD_AGREEMENT] = agreeRow;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0) ? 1.0f : 0.0f;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void kd_sparse_fwd_index_f32(
    __global const float* student_logits,
    __global const float* top_probs,
    __global const int* top_indices,
    __global const int* target_indices,
    __global float* row_stats,
    const int rows,
    const int cols,
    const int k,
    const float inv_temp,
    const float temp_sq,
    const float alpha,
    const float soft_weight,
    const int comp_offset)
{
    __local float sdata[256];
    __local int s_topIdx[256];
    __local float s_topProb[256];
    __local uint s_bloom[64];

    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float negInf = as_float(0xff800000u);
    float qnan = as_float(0x7fc00000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        ulong baseIdx = (ulong)row * (ulong)cols;
        ulong kBase = (ulong)row * (ulong)k;
        ulong st = (ulong)row * 8ul;

        for (int j = tid; j < k; j += blockSize) {
            s_topIdx[j] = top_indices[kBase + (ulong)j];
            s_topProb[j] = top_probs[kBase + (ulong)j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float lmaxS = negInf;
        for (int c = tid; c < cols; c += blockSize) {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + (ulong)c]);
        }
        float maxS = aidn_kd_wg_reduce_max(lmaxS, sdata, tid, blockSize);

        if (aidn_kd_nonfinite(maxS)) {
            if (tid == 0) {
                for (int sIdx = 0; sIdx < 8; sIdx++) row_stats[st + (ulong)sIdx] = qnan;
                if (comp_offset > 0) {
                    ulong cb = (ulong)comp_offset + (ulong)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = qnan;
                    row_stats[cb + KD_HARD_CE] = (target_indices[row] >= 0 && target_indices[row] < cols) ? qnan : 0.0f;
                    row_stats[cb + KD_ENTROPY] = qnan;
                    row_stats[cb + KD_AGREEMENT] = qnan;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (target_indices[row] >= 0 && target_indices[row] < cols) ? 1.0f : 0.0f;
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            continue;
        }

        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + (ulong)c];
            lsumST += exp((zs - maxS) * inv_temp);
            lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float logSumS1 = log(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize));

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        float lent = 0.0f;
        for (int j = tid; j < k; j += blockSize) {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            if (idx >= 0 && idx < cols) {
                int isFirst = 1;
                for (int m = 0; m < j; m++) {
                    if (s_topIdx[m] == idx) { isFirst = 0; break; }
                }
                float stuLog = (student_logits[baseIdx + (ulong)idx] - maxS) * inv_temp - logSumST;
                lmT += q;
                if (isFirst != 0) lsTop += exp(stuLog);
                if (aidn_kd_isnan(q)) ltopKl = qnan;
                else if (q > 0.0f) ltopKl += q * (log(q) - stuLog);
                if (comp_offset > 0 && (aidn_kd_isnan(q) || q > 0.0f)) lent -= q * log(q);
            }
        }
        float mTeacher = aidn_kd_wg_reduce_sum(lmT, sdata, tid, blockSize);
        float sTop = aidn_kd_wg_reduce_sum(lsTop, sdata, tid, blockSize);
        float rowKl = aidn_kd_wg_reduce_sum(ltopKl, sdata, tid, blockSize);
        float entRow = (comp_offset > 0) ? aidn_kd_wg_reduce_sum(lent, sdata, tid, blockSize) : 0.0f;

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols) {
            qTail = aidn_kd_isnan(mTeacher) ? qnan : fmax(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f) {
                logSTail = log(fastTail);
            } else {
                for (int b = tid; b < 64; b += blockSize) s_bloom[b] = 0u;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (tid == 0) {
                    for (int j = 0; j < k; j++) {
                        int idx = s_topIdx[j];
                        if (idx >= 0 && idx < cols) {
                            uint h = ((uint)idx * 2654435761u) >> 21u;
                            s_bloom[h >> 5u] |= (1u << (h & 31u));
                        }
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);

                float lmaxTail = negInf;
                for (int c = tid; c < cols; c += blockSize) {
                    uint h = ((uint)c * 2654435761u) >> 21u;
                    int isTop = 0;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                        for (int j = 0; j < k; j++) {
                            if (s_topIdx[j] == c) { isTop = 1; break; }
                        }
                    }
                    if (!isTop) {
                        float l = (student_logits[baseIdx + (ulong)c] - maxS) * inv_temp - logSumST;
                        lmaxTail = aidn_kd_max(lmaxTail, l);
                    }
                }
                float maxTailLog = aidn_kd_wg_reduce_max(lmaxTail, sdata, tid, blockSize);
                if (!aidn_kd_isneginf(maxTailLog) && !aidn_kd_isnan(maxTailLog)) {
                    float ltailSum = 0.0f;
                    for (int c = tid; c < cols; c += blockSize) {
                        uint h = ((uint)c * 2654435761u) >> 21u;
                        int isTop = 0;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                            for (int j = 0; j < k; j++) {
                                if (s_topIdx[j] == c) { isTop = 1; break; }
                            }
                        }
                        if (!isTop) {
                            float l = (student_logits[baseIdx + (ulong)c] - maxS) * inv_temp - logSumST;
                            ltailSum += exp(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + log(aidn_kd_wg_reduce_sum(ltailSum, sdata, tid, blockSize));
                } else if (aidn_kd_isnan(maxTailLog)) {
                    logSTail = qnan;
                }
            }
            if (aidn_kd_isnan(qTail)) rowKl = qnan;
            else if (qTail > 0.0f) rowKl += qTail * (log(qTail) - logSTail);
            if (qTail > 0.0f) entRow -= qTail * log(qTail);
        }

        if (tid == 0) {
            int y = target_indices[row];
            float hardRow = (y >= 0 && y < cols)
                ? -((student_logits[baseIdx + (ulong)y] - maxS) - logSumS1)
                : 0.0f;
            row_stats[st] = maxS;
            row_stats[st + 1ul] = logSumST;
            row_stats[st + 2ul] = logSumS1;
            row_stats[st + 3ul] = mTeacher;
            row_stats[st + 4ul] = qTail;
            row_stats[st + 5ul] = logSTail;
            row_stats[st + 6ul] = soft_weight * (rowKl * temp_sq) + alpha * hardRow;
            row_stats[st + 7ul] = 0.0f;
            if (comp_offset > 0) {
                int topIdx = -1;
                float topQ = 0.0f;
                for (int j = 0; j < k; j++) {
                    int idx = s_topIdx[j];
                    float q = s_topProb[j];
                    if (idx >= 0 && idx < cols && (topIdx < 0 || q > topQ)) { topIdx = idx; topQ = q; }
                }
                float agreeRow = (topIdx >= 0 && student_logits[baseIdx + (ulong)topIdx] == maxS) ? 1.0f : 0.0f;
                if (comp_offset > 0) {
                    ulong cb = (ulong)comp_offset + (ulong)row * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = rowKl * temp_sq;
                    row_stats[cb + KD_HARD_CE] = hardRow;
                    row_stats[cb + KD_ENTROPY] = entRow;
                    row_stats[cb + KD_AGREEMENT] = agreeRow;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (target_indices[row] >= 0 && target_indices[row] < cols) ? 1.0f : 0.0f;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

__kernel void kd_sparse_bwd_dense_f32(
    __global const float* student_logits,
    __global const float* top_probs,
    __global const int* top_indices,
    __global const float* dense_targets,
    __global const float* row_stats,
    __global const float* grad_out,
    __global float* grad_student,
    const int rows,
    const int cols,
    const int k,
    const float temp,
    const float inv_temp,
    const float alpha,
    const float soft_weight,
    const int has_labels,
    const int add_flag)
{
    __local float sdata[256];
    __local int s_topIdx[256];
    __local float s_topProb[256];
    __local float s_prevDst[256];

    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = as_float(0x7fc00000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        ulong baseIdx = (ulong)row * (ulong)cols;
        ulong kBase = (ulong)row * (ulong)k;
        ulong st = (ulong)row * 8ul;

        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ul];
        float logSumS1 = row_stats[st + 2ul];
        float mTeacher = row_stats[st + 3ul];
        float qTail = row_stats[st + 4ul];
        float logSTail = row_stats[st + 5ul];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream)) {
            for (int c = tid; c < cols; c += blockSize) {
                grad_student[baseIdx + (ulong)c] = qnan;
            }
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            continue;
        }

        for (int j = tid; j < k; j += blockSize) {
            int idx = top_indices[kBase + (ulong)j];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs[kBase + (ulong)j];
            s_prevDst[j] = (add_flag != 0 && idx >= 0 && idx < cols)
                ? grad_student[baseIdx + (ulong)idx]
                : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        float totalMass = (k == cols) ? mTeacher : (mTeacher + qTail);
        int activeTail = (k < cols && qTail > 0.0f && !aidn_kd_isneginf(logSTail)) ? 1 : 0;

        float rowTargetSum = 0.0f;
        if (has_labels != 0) {
            float lts = 0.0f;
            for (int c = tid; c < cols; c += blockSize) lts += dense_targets[baseIdx + (ulong)c];
            rowTargetSum = aidn_kd_wg_reduce_sum(lts, sdata, tid, blockSize);
        }

        for (int c = tid; c < cols; c += blockSize) {
            ulong off = baseIdx + (ulong)c;
            float zs = student_logits[off];
            float l = (zs - maxS) * inv_temp - logSumST;
            float pST = exp(l);
            float tailTarget = (activeTail != 0) ? (qTail * exp(fmin(l - logSTail, 2.0f))) : 0.0f;
            float g = softScale * (totalMass * pST - tailTarget);
            if (has_labels != 0) {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[off]);
            }
            if (add_flag != 0) grad_student[off] += g;
            else grad_student[off] = g;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        for (int j = tid; j < k; j += blockSize) {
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
                    ulong off = baseIdx + (ulong)c;
                    float zs = student_logits[off];
                    float pST = exp((zs - maxS) * inv_temp - logSumST);
                    float g = softScale * (totalMass * pST - qSum);
                    if (has_labels != 0) {
                        float pS1 = exp((zs - maxS) - logSumS1);
                        g += hardScale * (rowTargetSum * pS1 - dense_targets[off]);
                    }
                    grad_student[off] = s_prevDst[j] + g;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }
}

__kernel void kd_sparse_bwd_index_f32(
    __global const float* student_logits,
    __global const float* top_probs,
    __global const int* top_indices,
    __global const int* target_indices,
    __global const float* row_stats,
    __global const float* grad_out,
    __global float* grad_student,
    const int rows,
    const int cols,
    const int k,
    const float temp,
    const float inv_temp,
    const float alpha,
    const float soft_weight,
    const int add_flag)
{
    __local int s_topIdx[256];
    __local float s_topProb[256];
    __local float s_prevDst[256];

    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = as_float(0x7fc00000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        ulong baseIdx = (ulong)row * (ulong)cols;
        ulong kBase = (ulong)row * (ulong)k;
        ulong st = (ulong)row * 8ul;

        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ul];
        float logSumS1 = row_stats[st + 2ul];
        float mTeacher = row_stats[st + 3ul];
        float qTail = row_stats[st + 4ul];
        float logSTail = row_stats[st + 5ul];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream)) {
            for (int c = tid; c < cols; c += blockSize) {
                grad_student[baseIdx + (ulong)c] = qnan;
            }
            barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
            continue;
        }

        for (int j = tid; j < k; j += blockSize) {
            int idx = top_indices[kBase + (ulong)j];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs[kBase + (ulong)j];
            s_prevDst[j] = (add_flag != 0 && idx >= 0 && idx < cols)
                ? grad_student[baseIdx + (ulong)idx]
                : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        float totalMass = (k == cols) ? mTeacher : (mTeacher + qTail);
        int activeTail = (k < cols && qTail > 0.0f && !aidn_kd_isneginf(logSTail)) ? 1 : 0;
        int y = target_indices[row];
        int valid = (y >= 0 && y < cols) ? 1 : 0;

        for (int c = tid; c < cols; c += blockSize) {
            ulong off = baseIdx + (ulong)c;
            float zs = student_logits[off];
            float l = (zs - maxS) * inv_temp - logSumST;
            float pST = exp(l);
            float tailTarget = (activeTail != 0) ? (qTail * exp(fmin(l - logSTail, 2.0f))) : 0.0f;
            float g = softScale * (totalMass * pST - tailTarget);
            if (valid != 0) {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
            }
            if (add_flag != 0) grad_student[off] += g;
            else grad_student[off] = g;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        for (int j = tid; j < k; j += blockSize) {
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
                    ulong off = baseIdx + (ulong)c;
                    float zs = student_logits[off];
                    float pST = exp((zs - maxS) * inv_temp - logSumST);
                    float g = softScale * (totalMass * pST - qSum);
                    if (valid != 0) {
                        float pS1 = exp((zs - maxS) - logSumS1);
                        g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
                    }
                    grad_student[off] = s_prevDst[j] + g;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    }
}

// Gradient of the sparse Top-K + tail-bucket KL with respect to the teacher's Top-K probabilities. With the
// teacher's remainder mass q_tail = 1 - sum_j q_j, dKL/dq_j = (log q_j + 1 - log p_j) - (log q_tail + 1 - log p_tail),
// p the student's temperature softmax and p_tail its mass outside the Top-K, scaled by upstream * soft_weight * T^2.
// One thread per (row, slot); the row statistics come from the sparse forward.
__kernel void kd_sparse_bwd_teacher_f32(
    __global const float* student_logits,
    __global const float* top_probs,
    __global const int* top_indices,
    __global const float* row_stats,
    __global const float* grad_out,
    __global float* grad_top_probs,
    int rows,
    int cols,
    int k,
    float inv_temp,
    float soft_weight_temp_sq,
    int add_flag)
{
    float upstream = grad_out[0] / (float)rows;
    float scale = upstream * soft_weight_temp_sq;
    float qnan = as_float(0x7fc00000u);
    long total = (long)rows * (long)k;
    long stride = (long)get_global_size(0);
    for (long i = (long)get_global_id(0); i < total; i += stride) {
        int row = (int)(i / (long)k);
        ulong st = (ulong)row * 8UL;
        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1UL];
        float mTeacher = row_stats[st + 3UL];
        float qTail = row_stats[st + 4UL];
        float logSTail = row_stats[st + 5UL];
        float g;
        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream)) {
            g = qnan;
        } else {
            float tailTerm = (k < cols && mTeacher < 1.0f && qTail > 0.0f) ? (log(qTail) + 1.0f - logSTail) : 0.0f;
            float q = top_probs[i];
            int idx = top_indices[i];
            float topTerm = 0.0f;
            if (q > 0.0f && idx >= 0 && idx < cols) {
                float logP = (student_logits[(ulong)row * (ulong)cols + (ulong)idx] - maxS) * inv_temp - logSumST;
                topTerm = log(q) + 1.0f - logP;
            }
            g = scale * (topTerm - tailTerm);
        }
        if (add_flag != 0) grad_top_probs[i] += g;
        else grad_top_probs[i] = g;
    }
}

__kernel void kd_temp_softmax_topk_f32(
    __global const float* logits,
    __global float* top_probs,
    __global int* top_indices,
    const int rows,
    const int cols,
    const int k,
    const float inv_temp)
{
    __local float sdata[256];
    __local float s_val[256];
    __local int s_idx[256];

    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float negInf = as_float(0xff800000u);
    float qnan = as_float(0x7fc00000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        ulong baseIdx = (ulong)row * (ulong)cols;
        float myVal[8];
        int myIdx[8];
        int myCount = 0;
        int myTotal = 0;
        float lmax = negInf;

        for (int c = tid; c < cols; c += blockSize) {
            float v = logits[baseIdx + (ulong)c];
            lmax = aidn_kd_max(lmax, v);
            myTotal++;
            if (myCount < 8 || aidn_kd_topk_before(v, c, myVal[7], myIdx[7])) {
                int pos = myCount;
                for (int j = 0; j < myCount; j++) {
                    if (aidn_kd_topk_before(v, c, myVal[j], myIdx[j])) { pos = j; break; }
                }
                if (pos < 8) {
                    int last = (myCount < 8) ? myCount : 7;
                    for (int m = last; m > pos; m--) { myVal[m] = myVal[m - 1]; myIdx[m] = myIdx[m - 1]; }
                    myVal[pos] = v;
                    myIdx[pos] = c;
                    if (myCount < 8) myCount++;
                }
            }
        }

        float maxZ = aidn_kd_wg_reduce_max(lmax, sdata, tid, blockSize);
        float logSum;
        if (aidn_kd_nonfinite(maxZ)) {
            logSum = qnan;
        } else {
            float lsum = 0.0f;
            for (int c = tid; c < cols; c += blockSize) {
                lsum += exp((logits[baseIdx + (ulong)c] - maxZ) * inv_temp);
            }
            logSum = log(aidn_kd_wg_reduce_sum(lsum, sdata, tid, blockSize));
        }

        int head = 0;
        int popped = 0;
        ulong outBase = (ulong)row * (ulong)k;

        for (int step = 0; step < k; step++) {
            if (head < myCount) {
                s_val[tid] = myVal[head];
                s_idx[tid] = myIdx[head];
            } else {
                s_val[tid] = negInf;
                s_idx[tid] = -1;
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            for (int stride = blockSize >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float bv = s_val[tid + stride];
                    int bi = s_idx[tid + stride];
                    if (aidn_kd_topk_before(bv, bi, s_val[tid], s_idx[tid])) {
                        s_val[tid] = bv;
                        s_idx[tid] = bi;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            float winVal = s_val[0];
            int winIdx = s_idx[0];
            if (tid == 0) {
                top_indices[outBase + (ulong)step] = winIdx;
                top_probs[outBase + (ulong)step] = (aidn_kd_isnan(winVal) || aidn_kd_isnan(logSum))
                    ? qnan
                    : exp((winVal - maxZ) * inv_temp - logSum);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (head < myCount && myIdx[head] == winIdx) {
                head++;
                popped++;
                if (head == myCount && popped < myTotal) {
                    head = 0;
                    myCount = 0;
                    for (int c = tid; c < cols; c += blockSize) {
                        float v = logits[baseIdx + (ulong)c];
                        if (!aidn_kd_topk_before(winVal, winIdx, v, c)) continue;
                        if (myCount < 8 || aidn_kd_topk_before(v, c, myVal[7], myIdx[7])) {
                            int pos = myCount;
                            for (int j = 0; j < myCount; j++) {
                                if (aidn_kd_topk_before(v, c, myVal[j], myIdx[j])) { pos = j; break; }
                            }
                            if (pos < 8) {
                                int last = (myCount < 8) ? myCount : 7;
                                for (int m = last; m > pos; m--) { myVal[m] = myVal[m - 1]; myIdx[m] = myIdx[m - 1]; }
                                myVal[pos] = v;
                                myIdx[pos] = c;
                                if (myCount < 8) myCount++;
                            }
                        }
                    }
                }
            }
        }
    }
}
" + TailLogSumExpKernels.OpenClSource;
}
