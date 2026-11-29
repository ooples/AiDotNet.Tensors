// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu.OpenCL;

public sealed partial class OpenClBackend : IKnowledgeDistillationBackend
{
    internal static readonly string[] KnowledgeDistillationOpenClKernelNames =
    {
        "kd_reduce_loss_strided_f32",
        "kd_full_fwd_dense_f32",
        "kd_full_fwd_index_f32",
        "kd_full_bwd_dense_f32",
        "kd_full_bwd_index_f32",
        "kd_sparse_fwd_dense_f32",
        "kd_sparse_fwd_index_f32",
        "kd_sparse_bwd_dense_f32",
        "kd_sparse_bwd_index_f32",
        "kd_temp_softmax_topk_f32",
    };

    internal const string KnowledgeDistillationOpenClSource = @"
inline int aidn_kd_isnan(float v) {
    uint bits = as_uint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

inline int aidn_kd_isneginf(float v) {
    return as_uint(v) == 0xff800000u;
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
    if (!na && va != vb) return (va > vb) ? 1 : 0;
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
        localSum += row_stats[r * stride + slot];
    }
    float total = aidn_kd_wg_reduce_sum(localSum, sdata, tid, blockSize);
    if (tid == 0) {
        loss_out[0] = total / (float)rows;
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
    const int has_labels)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float negInf = as_float(0xff800000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        float lmaxS = negInf;
        float lmaxT = negInf;
        for (int c = tid; c < cols; c += blockSize) {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + c]);
            lmaxT = aidn_kd_max(lmaxT, teacher_logits[baseIdx + c]);
        }
        float maxS = aidn_kd_wg_reduce_max(lmaxS, sdata, tid, blockSize);
        float maxT = aidn_kd_wg_reduce_max(lmaxT, sdata, tid, blockSize);
        float maxST = maxS * inv_temp;
        float maxTT = maxT * inv_temp;

        float lsumST = 0.0f;
        float lsumTT = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            lsumST += exp(zs * inv_temp - maxST);
            lsumTT += exp(teacher_logits[baseIdx + c] * inv_temp - maxTT);
            if (has_labels != 0) lsumS1 += exp(zs - maxS);
        }
        float lseST = maxST + log(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float lseTT = maxTT + log(aidn_kd_wg_reduce_sum(lsumTT, sdata, tid, blockSize));
        float lseS1 = (has_labels != 0) ? (maxS + log(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize))) : 0.0f;

        float lkl = 0.0f;
        float lhard = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            float u = teacher_logits[baseIdx + c] * inv_temp - lseTT;
            float pT = exp(u);
            if (pT > 0.0f) {
                float v = zs * inv_temp - lseST;
                lkl += pT * (u - v);
            }
            if (has_labels != 0) {
                float tv = dense_targets[baseIdx + c];
                if (tv != 0.0f) lhard -= tv * (zs - lseS1);
            }
        }
        float klRow = aidn_kd_wg_reduce_sum(lkl, sdata, tid, blockSize);
        float hardRow = (has_labels != 0) ? aidn_kd_wg_reduce_sum(lhard, sdata, tid, blockSize) : 0.0f;
        if (tid == 0) {
            int st = row * 4;
            row_stats[st] = lseST;
            row_stats[st + 1] = lseTT;
            row_stats[st + 2] = lseS1;
            row_stats[st + 3] = soft_weight * (klRow * temp_sq) + alpha * hardRow;
        }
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
    const float soft_weight)
{
    __local float sdata[256];
    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float negInf = as_float(0xff800000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        float lmaxS = negInf;
        float lmaxT = negInf;
        for (int c = tid; c < cols; c += blockSize) {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + c]);
            lmaxT = aidn_kd_max(lmaxT, teacher_logits[baseIdx + c]);
        }
        float maxS = aidn_kd_wg_reduce_max(lmaxS, sdata, tid, blockSize);
        float maxT = aidn_kd_wg_reduce_max(lmaxT, sdata, tid, blockSize);
        float maxST = maxS * inv_temp;
        float maxTT = maxT * inv_temp;

        float lsumST = 0.0f;
        float lsumTT = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            lsumST += exp(zs * inv_temp - maxST);
            lsumTT += exp(teacher_logits[baseIdx + c] * inv_temp - maxTT);
            lsumS1 += exp(zs - maxS);
        }
        float lseST = maxST + log(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float lseTT = maxTT + log(aidn_kd_wg_reduce_sum(lsumTT, sdata, tid, blockSize));
        float lseS1 = maxS + log(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize));

        float lkl = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float u = teacher_logits[baseIdx + c] * inv_temp - lseTT;
            float pT = exp(u);
            if (pT > 0.0f) {
                float v = student_logits[baseIdx + c] * inv_temp - lseST;
                lkl += pT * (u - v);
            }
        }
        float klRow = aidn_kd_wg_reduce_sum(lkl, sdata, tid, blockSize);
        if (tid == 0) {
            int y = target_indices[row];
            float hardRow = (y >= 0 && y < cols) ? -(student_logits[baseIdx + y] - lseS1) : 0.0f;
            int st = row * 4;
            row_stats[st] = lseST;
            row_stats[st + 1] = lseTT;
            row_stats[st + 2] = lseS1;
            row_stats[st + 3] = soft_weight * (klRow * temp_sq) + alpha * hardRow;
        }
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

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        int st = row * 4;
        float lseST = row_stats[st];
        float lseTT = row_stats[st + 1];
        float lseS1 = row_stats[st + 2];

        float rowTargetSum = 0.0f;
        if (has_labels != 0) {
            float lts = 0.0f;
            for (int c = tid; c < cols; c += blockSize) lts += dense_targets[baseIdx + c];
            rowTargetSum = aidn_kd_wg_reduce_sum(lts, sdata, tid, blockSize);
        }

        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            float pST = exp(zs * inv_temp - lseST);
            float pTT = exp(teacher_logits[baseIdx + c] * inv_temp - lseTT);
            float g = softScale * (pST - pTT);
            if (has_labels != 0) {
                float pS1 = exp(zs - lseS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[baseIdx + c]);
            }
            if (add_flag != 0) grad_student[baseIdx + c] += g;
            else grad_student[baseIdx + c] = g;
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

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        int st = row * 4;
        float lseST = row_stats[st];
        float lseTT = row_stats[st + 1];
        float lseS1 = row_stats[st + 2];
        int y = target_indices[row];
        int valid = (y >= 0 && y < cols) ? 1 : 0;

        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            float pST = exp(zs * inv_temp - lseST);
            float pTT = exp(teacher_logits[baseIdx + c] * inv_temp - lseTT);
            float g = softScale * (pST - pTT);
            if (valid != 0) {
                float pS1 = exp(zs - lseS1);
                g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
            }
            if (add_flag != 0) grad_student[baseIdx + c] += g;
            else grad_student[baseIdx + c] = g;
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
    const int has_labels)
{
    __local float sdata[256];
    __local int s_topIdx[256];
    __local float s_topProb[256];
    __local uint s_bloom[64];

    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float negInf = as_float(0xff800000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += blockSize) {
            s_topIdx[j] = top_indices[kBase + j];
            s_topProb[j] = top_probs[kBase + j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float lmaxS = negInf;
        for (int c = tid; c < cols; c += blockSize) {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + c]);
        }
        float maxS = aidn_kd_wg_reduce_max(lmaxS, sdata, tid, blockSize);
        float maxST = maxS * inv_temp;

        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            lsumST += exp(zs * inv_temp - maxST);
            if (has_labels != 0) lsumS1 += exp(zs - maxS);
        }
        float lseST = maxST + log(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float lseS1 = (has_labels != 0) ? (maxS + log(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize))) : 0.0f;

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        for (int j = tid; j < k; j += blockSize) {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            float stuLog = student_logits[baseIdx + idx] * inv_temp - lseST;
            lmT += q;
            lsTop += exp(stuLog);
            if (q > 0.0f) ltopKl += q * (log(q) - stuLog);
        }
        float mTeacher = aidn_kd_wg_reduce_sum(lmT, sdata, tid, blockSize);
        float sTop = aidn_kd_wg_reduce_sum(lsTop, sdata, tid, blockSize);
        float rowKl = aidn_kd_wg_reduce_sum(ltopKl, sdata, tid, blockSize);

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols) {
            qTail = fmax(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f) {
                logSTail = log(fastTail);
            } else {
                for (int b = tid; b < 64; b += blockSize) s_bloom[b] = 0u;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (tid == 0) {
                    for (int j = 0; j < k; j++) {
                        uint h = ((uint)s_topIdx[j] * 2654435761u) >> 21u;
                        s_bloom[h >> 5u] |= (1u << (h & 31u));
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
                        lmaxTail = aidn_kd_max(lmaxTail, student_logits[baseIdx + c] * inv_temp - lseST);
                    }
                }
                float maxTailLog = aidn_kd_wg_reduce_max(lmaxTail, sdata, tid, blockSize);
                if (!aidn_kd_isneginf(maxTailLog)) {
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
                            float l = student_logits[baseIdx + c] * inv_temp - lseST;
                            ltailSum += exp(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + log(aidn_kd_wg_reduce_sum(ltailSum, sdata, tid, blockSize));
                }
            }
            if (qTail > 0.0f) rowKl += qTail * (log(qTail) - logSTail);
        }

        float hardRow = 0.0f;
        if (has_labels != 0) {
            float lhard = 0.0f;
            for (int c = tid; c < cols; c += blockSize) {
                float tv = dense_targets[baseIdx + c];
                if (tv != 0.0f) lhard -= tv * (student_logits[baseIdx + c] - lseS1);
            }
            hardRow = aidn_kd_wg_reduce_sum(lhard, sdata, tid, blockSize);
        }

        if (tid == 0) {
            int st = row * 6;
            row_stats[st] = lseST;
            row_stats[st + 1] = lseS1;
            row_stats[st + 2] = mTeacher;
            row_stats[st + 3] = qTail;
            row_stats[st + 4] = logSTail;
            row_stats[st + 5] = soft_weight * (rowKl * temp_sq) + alpha * hardRow;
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
    const float soft_weight)
{
    __local float sdata[256];
    __local int s_topIdx[256];
    __local float s_topProb[256];
    __local uint s_bloom[64];

    int tid = (int)get_local_id(0);
    int blockSize = (int)get_local_size(0);
    int numGroups = (int)get_num_groups(0);
    float negInf = as_float(0xff800000u);

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += blockSize) {
            s_topIdx[j] = top_indices[kBase + j];
            s_topProb[j] = top_probs[kBase + j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float lmaxS = negInf;
        for (int c = tid; c < cols; c += blockSize) {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + c]);
        }
        float maxS = aidn_kd_wg_reduce_max(lmaxS, sdata, tid, blockSize);
        float maxST = maxS * inv_temp;

        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            lsumST += exp(zs * inv_temp - maxST);
            lsumS1 += exp(zs - maxS);
        }
        float lseST = maxST + log(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float lseS1 = maxS + log(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize));

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        for (int j = tid; j < k; j += blockSize) {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            float stuLog = student_logits[baseIdx + idx] * inv_temp - lseST;
            lmT += q;
            lsTop += exp(stuLog);
            if (q > 0.0f) ltopKl += q * (log(q) - stuLog);
        }
        float mTeacher = aidn_kd_wg_reduce_sum(lmT, sdata, tid, blockSize);
        float sTop = aidn_kd_wg_reduce_sum(lsTop, sdata, tid, blockSize);
        float rowKl = aidn_kd_wg_reduce_sum(ltopKl, sdata, tid, blockSize);

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols) {
            qTail = fmax(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f) {
                logSTail = log(fastTail);
            } else {
                for (int b = tid; b < 64; b += blockSize) s_bloom[b] = 0u;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (tid == 0) {
                    for (int j = 0; j < k; j++) {
                        uint h = ((uint)s_topIdx[j] * 2654435761u) >> 21u;
                        s_bloom[h >> 5u] |= (1u << (h & 31u));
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
                        lmaxTail = aidn_kd_max(lmaxTail, student_logits[baseIdx + c] * inv_temp - lseST);
                    }
                }
                float maxTailLog = aidn_kd_wg_reduce_max(lmaxTail, sdata, tid, blockSize);
                if (!aidn_kd_isneginf(maxTailLog)) {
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
                            float l = student_logits[baseIdx + c] * inv_temp - lseST;
                            ltailSum += exp(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + log(aidn_kd_wg_reduce_sum(ltailSum, sdata, tid, blockSize));
                }
            }
            if (qTail > 0.0f) rowKl += qTail * (log(qTail) - logSTail);
        }

        if (tid == 0) {
            int y = target_indices[row];
            float hardRow = (y >= 0 && y < cols) ? -(student_logits[baseIdx + y] - lseS1) : 0.0f;
            int st = row * 6;
            row_stats[st] = lseST;
            row_stats[st + 1] = lseS1;
            row_stats[st + 2] = mTeacher;
            row_stats[st + 3] = qTail;
            row_stats[st + 4] = logSTail;
            row_stats[st + 5] = soft_weight * (rowKl * temp_sq) + alpha * hardRow;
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

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += blockSize) {
            int idx = top_indices[kBase + j];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs[kBase + j];
            s_prevDst[j] = (add_flag != 0) ? grad_student[baseIdx + idx] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        int st = row * 6;
        float lseST = row_stats[st];
        float lseS1 = row_stats[st + 1];
        float mTeacher = row_stats[st + 2];
        float qTail = row_stats[st + 3];
        float logSTail = row_stats[st + 4];
        float totalMass = (k == cols) ? mTeacher : (mTeacher + qTail);
        int activeTail = (k < cols && qTail > 0.0f && !aidn_kd_isneginf(logSTail)) ? 1 : 0;

        float rowTargetSum = 0.0f;
        if (has_labels != 0) {
            float lts = 0.0f;
            for (int c = tid; c < cols; c += blockSize) lts += dense_targets[baseIdx + c];
            rowTargetSum = aidn_kd_wg_reduce_sum(lts, sdata, tid, blockSize);
        }

        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            float l = zs * inv_temp - lseST;
            float pST = exp(l);
            float tailTarget = (activeTail != 0) ? (qTail * exp(fmin(l - logSTail, 2.0f))) : 0.0f;
            float g = softScale * (totalMass * pST - tailTarget);
            if (has_labels != 0) {
                float pS1 = exp(zs - lseS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[baseIdx + c]);
            }
            if (add_flag != 0) grad_student[baseIdx + c] += g;
            else grad_student[baseIdx + c] = g;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        for (int j = tid; j < k; j += blockSize) {
            int c = s_topIdx[j];
            float zs = student_logits[baseIdx + c];
            float pST = exp(zs * inv_temp - lseST);
            float g = softScale * (totalMass * pST - s_topProb[j]);
            if (has_labels != 0) {
                float pS1 = exp(zs - lseS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[baseIdx + c]);
            }
            grad_student[baseIdx + c] = s_prevDst[j] + g;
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

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += blockSize) {
            int idx = top_indices[kBase + j];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs[kBase + j];
            s_prevDst[j] = (add_flag != 0) ? grad_student[baseIdx + idx] : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        int st = row * 6;
        float lseST = row_stats[st];
        float lseS1 = row_stats[st + 1];
        float mTeacher = row_stats[st + 2];
        float qTail = row_stats[st + 3];
        float logSTail = row_stats[st + 4];
        float totalMass = (k == cols) ? mTeacher : (mTeacher + qTail);
        int activeTail = (k < cols && qTail > 0.0f && !aidn_kd_isneginf(logSTail)) ? 1 : 0;
        int y = target_indices[row];
        int valid = (y >= 0 && y < cols) ? 1 : 0;

        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            float l = zs * inv_temp - lseST;
            float pST = exp(l);
            float tailTarget = (activeTail != 0) ? (qTail * exp(fmin(l - logSTail, 2.0f))) : 0.0f;
            float g = softScale * (totalMass * pST - tailTarget);
            if (valid != 0) {
                float pS1 = exp(zs - lseS1);
                g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
            }
            if (add_flag != 0) grad_student[baseIdx + c] += g;
            else grad_student[baseIdx + c] = g;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

        for (int j = tid; j < k; j += blockSize) {
            int c = s_topIdx[j];
            float zs = student_logits[baseIdx + c];
            float pST = exp(zs * inv_temp - lseST);
            float g = softScale * (totalMass * pST - s_topProb[j]);
            if (valid != 0) {
                float pS1 = exp(zs - lseS1);
                g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
            }
            grad_student[baseIdx + c] = s_prevDst[j] + g;
        }
        barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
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

    for (int row = (int)get_group_id(0); row < rows; row += numGroups) {
        int baseIdx = row * cols;
        float myVal[8];
        int myIdx[8];
        int myCount = 0;
        int myTotal = 0;
        float lmax = negInf;

        for (int c = tid; c < cols; c += blockSize) {
            float v = logits[baseIdx + c];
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
        float maxZT = maxZ * inv_temp;
        float lsum = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            lsum += exp(logits[baseIdx + c] * inv_temp - maxZT);
        }
        float lse = maxZT + log(aidn_kd_wg_reduce_sum(lsum, sdata, tid, blockSize));

        int head = 0;
        int popped = 0;
        int outBase = row * k;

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
                top_indices[outBase + step] = winIdx;
                top_probs[outBase + step] = aidn_kd_isnan(winVal) ? winVal : exp(winVal * inv_temp - lse);
            }
            barrier(CLK_LOCAL_MEM_FENCE);

            if (head < myCount && myIdx[head] == winIdx) {
                head++;
                popped++;
                if (head == myCount && popped < myTotal) {
                    head = 0;
                    myCount = 0;
                    for (int c = tid; c < cols; c += blockSize) {
                        float v = logits[baseIdx + c];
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
";

    private CompiledOpenClKdModule? _knowledgeDistillationModule;
    private object? _knowledgeDistillationLock;
    private bool _knowledgeDistillationCompileFailed;

    private object EnsureKnowledgeDistillationLock()
    {
        object? existing = Volatile.Read(ref _knowledgeDistillationLock);
        if (existing is not null)
            return existing;
        var created = new object();
        return Interlocked.CompareExchange(ref _knowledgeDistillationLock, created, null) ?? created;
    }

    private CompiledOpenClKdModule? EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? activeContext)
    {
        activeContext = _context;
        if (_disposed || !IsAvailable || activeContext is null)
            return null;

        CompiledOpenClKdModule? existing = Volatile.Read(ref _knowledgeDistillationModule);
        if (existing is not null)
            return existing;
        if (Volatile.Read(ref _knowledgeDistillationCompileFailed))
            return null;

        lock (EnsureKnowledgeDistillationLock())
        {
            activeContext = _context;
            if (_disposed || !IsAvailable || activeContext is null || _knowledgeDistillationCompileFailed)
                return null;
            if (_knowledgeDistillationModule is not null)
                return _knowledgeDistillationModule;

            try
            {
                CompiledOpenClKdModule compiled = CompileOpenClKnowledgeDistillationModule(activeContext);
                Volatile.Write(ref _knowledgeDistillationModule, compiled);
                return compiled;
            }
            catch (Exception ex)
            {
                _knowledgeDistillationCompileFailed = true;
                System.Diagnostics.Trace.TraceWarning(
                    $"OpenCL knowledge distillation kernels failed to compile: {ex.Message}");
                return null;
            }
        }
    }

    private static CompiledOpenClKdModule CompileOpenClKnowledgeDistillationModule(DirectOpenClContext context)
    {
        string source = KnowledgeDistillationOpenClSource;
        string buildFlags = OpenClBuildOptions.StrictMathFlags;
        DirectOpenClProgram? program = DirectOpenClProgram.TryCreateFromCache(context, source, buildFlags);
        if (program is null)
        {
            program = new DirectOpenClProgram(context, source);
            try
            {
                program.Build(buildFlags);
            }
            catch
            {
                program.Dispose();
                throw;
            }
        }

        var createdKernels = new List<DirectOpenClKernel>(10);
        try
        {
            DirectOpenClKernel Create(string name)
            {
                var kernel = new DirectOpenClKernel(context, program, name);
                createdKernels.Add(kernel);
                return kernel;
            }

            var compiled = new CompiledOpenClKdModule(
                program,
                Create("kd_reduce_loss_strided_f32"),
                Create("kd_full_fwd_dense_f32"),
                Create("kd_full_fwd_index_f32"),
                Create("kd_full_bwd_dense_f32"),
                Create("kd_full_bwd_index_f32"),
                Create("kd_sparse_fwd_dense_f32"),
                Create("kd_sparse_fwd_index_f32"),
                Create("kd_sparse_bwd_dense_f32"),
                Create("kd_sparse_bwd_index_f32"),
                Create("kd_temp_softmax_topk_f32"),
                createdKernels.ToArray());

            createdKernels.Clear();
            return compiled;
        }
        catch
        {
            for (int i = 0; i < createdKernels.Count; i++)
                createdKernels[i].Dispose();
            program.Dispose();
            throw;
        }
    }

    private void DisposeKnowledgeDistillationKernels()
    {
        object? gate = Volatile.Read(ref _knowledgeDistillationLock);
        if (gate is null)
            return;

        lock (gate)
        {
            CompiledOpenClKdModule? compiled = Interlocked.Exchange(ref _knowledgeDistillationModule, null);
            compiled?.Dispose();
        }
    }

    private static int ComputeOpenClKdRowGlobalSize(int rows, int localSize)
    {
        int groups = Math.Min(4096, Math.Max(1, rows));
        return groups * localSize;
    }

    private void LaunchOpenClLossReduction(DirectOpenClKernel reduceKernel, IntPtr hStats, IntPtr hLoss, int rows, int stride, int slot)
    {
        int localSize = SelectOpenClRowReductionLocalSize(reduceKernel, rows);
        uint arg = 0;
        reduceKernel.SetArg(arg++, hStats);
        reduceKernel.SetArg(arg++, hLoss);
        reduceKernel.SetArg(arg++, rows);
        reduceKernel.SetArg(arg++, stride);
        reduceKernel.SetArg(arg, slot);
        reduceKernel.Execute1D(localSize, localSize);
    }

    bool IKnowledgeDistillationBackend.TryDistillationLossForward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherLogits,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer lossOut,
        int rows,
        int cols,
        float temperature,
        float alpha)
    {
        if (rows <= 0 || cols <= 0 || !(temperature > 0f) || trueTargets is not null && trueTargetIndices is not null)
            return false;
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.ReduceLossStrided.FitsDeviceLocalMemory)
            return false;

        long total = (long)rows * cols;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, 4L * rows, nameof(rowStats));
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        bool useIndex = hasLabels && trueTargetIndices is not null;
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        IntPtr hS = GetOpenClFusedBufferHandle(context, studentLogits, nameof(studentLogits));
        IntPtr hT = GetOpenClFusedBufferHandle(context, teacherLogits, nameof(teacherLogits));
        IntPtr hStats = GetOpenClFusedBufferHandle(context, rowStats, nameof(rowStats));
        IntPtr hLoss = GetOpenClFusedBufferHandle(context, lossOut, nameof(lossOut));

        if (useIndex && trueTargetIndices is not null)
        {
            if (!mod.FullFwdIndex.FitsDeviceLocalMemory)
                return false;
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr hIdx = GetOpenClFusedBufferHandle(context, trueTargetIndices, nameof(trueTargetIndices));

            DirectOpenClKernel k = mod.FullFwdIndex;
            int localSize = SelectOpenClRowReductionLocalSize(k, cols);
            int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
            uint arg = 0;
            k.SetArg(arg++, hS);
            k.SetArg(arg++, hT);
            k.SetArg(arg++, hIdx);
            k.SetArg(arg++, hStats);
            k.SetArg(arg++, rows);
            k.SetArg(arg++, cols);
            k.SetArg(arg++, invTemp);
            k.SetArg(arg++, tempSq);
            k.SetArg(arg++, effAlpha);
            k.SetArg(arg, softWeight);
            k.Execute1D(globalSize, localSize);

            LaunchOpenClLossReduction(mod.ReduceLossStrided, hStats, hLoss, rows, 4, 3);
            return true;
        }

        if (!mod.FullFwdDense.FitsDeviceLocalMemory)
            return false;
        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));

        IntPtr hDense = hasLabels && trueTargets is not null
            ? GetOpenClFusedBufferHandle(context, trueTargets, nameof(trueTargets))
            : hS;
        int hl = hasLabels ? 1 : 0;

        DirectOpenClKernel kd = mod.FullFwdDense;
        int localSz = SelectOpenClRowReductionLocalSize(kd, cols);
        int globalSz = ComputeOpenClKdRowGlobalSize(rows, localSz);
        uint darg = 0;
        kd.SetArg(darg++, hS);
        kd.SetArg(darg++, hT);
        kd.SetArg(darg++, hDense);
        kd.SetArg(darg++, hStats);
        kd.SetArg(darg++, rows);
        kd.SetArg(darg++, cols);
        kd.SetArg(darg++, invTemp);
        kd.SetArg(darg++, tempSq);
        kd.SetArg(darg++, effAlpha);
        kd.SetArg(darg++, softWeight);
        kd.SetArg(darg, hl);
        kd.Execute1D(globalSz, localSz);

        LaunchOpenClLossReduction(mod.ReduceLossStrided, hStats, hLoss, rows, 4, 3);
        return true;
    }

    bool IKnowledgeDistillationBackend.TryDistillationLossBackward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherLogits,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradStudentLogits,
        int rows,
        int cols,
        float temperature,
        float alpha,
        bool add)
    {
        if (rows <= 0 || cols <= 0 || !(temperature > 0f) || trueTargets is not null && trueTargetIndices is not null)
            return false;
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null)
            return false;

        long total = (long)rows * cols;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, 4L * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        bool useIndex = hasLabels && trueTargetIndices is not null;
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        int addFlag = add ? 1 : 0;

        IntPtr hS = GetOpenClFusedBufferHandle(context, studentLogits, nameof(studentLogits));
        IntPtr hT = GetOpenClFusedBufferHandle(context, teacherLogits, nameof(teacherLogits));
        IntPtr hStats = GetOpenClFusedBufferHandle(context, rowStats, nameof(rowStats));
        IntPtr hGradOut = GetOpenClFusedBufferHandle(context, gradOutput, nameof(gradOutput));
        IntPtr hGradStudent = GetOpenClFusedBufferHandle(context, gradStudentLogits, nameof(gradStudentLogits));

        if (useIndex && trueTargetIndices is not null)
        {
            if (!mod.FullBwdIndex.FitsDeviceLocalMemory)
                return false;
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr hIdx = GetOpenClFusedBufferHandle(context, trueTargetIndices, nameof(trueTargetIndices));

            DirectOpenClKernel k = mod.FullBwdIndex;
            int localSize = SelectOpenClRowReductionLocalSize(k, cols);
            int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
            uint arg = 0;
            k.SetArg(arg++, hS);
            k.SetArg(arg++, hT);
            k.SetArg(arg++, hIdx);
            k.SetArg(arg++, hStats);
            k.SetArg(arg++, hGradOut);
            k.SetArg(arg++, hGradStudent);
            k.SetArg(arg++, rows);
            k.SetArg(arg++, cols);
            k.SetArg(arg++, temperature);
            k.SetArg(arg++, invTemp);
            k.SetArg(arg++, effAlpha);
            k.SetArg(arg++, softWeight);
            k.SetArg(arg, addFlag);
            k.Execute1D(globalSize, localSize);
            return true;
        }

        if (!mod.FullBwdDense.FitsDeviceLocalMemory)
            return false;
        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));

        IntPtr hDense = hasLabels && trueTargets is not null
            ? GetOpenClFusedBufferHandle(context, trueTargets, nameof(trueTargets))
            : hS;
        int hl = hasLabels ? 1 : 0;

        DirectOpenClKernel kd = mod.FullBwdDense;
        int localSz = SelectOpenClRowReductionLocalSize(kd, cols);
        int globalSz = ComputeOpenClKdRowGlobalSize(rows, localSz);
        uint darg = 0;
        kd.SetArg(darg++, hS);
        kd.SetArg(darg++, hT);
        kd.SetArg(darg++, hDense);
        kd.SetArg(darg++, hStats);
        kd.SetArg(darg++, hGradOut);
        kd.SetArg(darg++, hGradStudent);
        kd.SetArg(darg++, rows);
        kd.SetArg(darg++, cols);
        kd.SetArg(darg++, temperature);
        kd.SetArg(darg++, invTemp);
        kd.SetArg(darg++, effAlpha);
        kd.SetArg(darg++, softWeight);
        kd.SetArg(darg++, hl);
        kd.SetArg(darg, addFlag);
        kd.Execute1D(globalSz, localSz);
        return true;
    }

    bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossForward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer lossOut,
        int rows,
        int cols,
        int k,
        float temperature,
        float alpha)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || !(temperature > 0f) || trueTargets is not null && trueTargetIndices is not null)
        {
            return false;
        }
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.ReduceLossStrided.FitsDeviceLocalMemory)
            return false;

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, 6L * rows, nameof(rowStats));
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        bool useIndex = hasLabels && trueTargetIndices is not null;
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        IntPtr hS = GetOpenClFusedBufferHandle(context, studentLogits, nameof(studentLogits));
        IntPtr hQ = GetOpenClFusedBufferHandle(context, teacherTopProbs, nameof(teacherTopProbs));
        IntPtr hTopIdx = GetOpenClFusedBufferHandle(context, teacherTopIndices, nameof(teacherTopIndices));
        IntPtr hStats = GetOpenClFusedBufferHandle(context, rowStats, nameof(rowStats));
        IntPtr hLoss = GetOpenClFusedBufferHandle(context, lossOut, nameof(lossOut));

        if (useIndex && trueTargetIndices is not null)
        {
            if (!mod.SparseFwdIndex.FitsDeviceLocalMemory)
                return false;
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr hTgtIdx = GetOpenClFusedBufferHandle(context, trueTargetIndices, nameof(trueTargetIndices));

            DirectOpenClKernel kern = mod.SparseFwdIndex;
            int localSize = SelectOpenClRowReductionLocalSize(kern, Math.Max(cols, k));
            int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
            uint arg = 0;
            kern.SetArg(arg++, hS);
            kern.SetArg(arg++, hQ);
            kern.SetArg(arg++, hTopIdx);
            kern.SetArg(arg++, hTgtIdx);
            kern.SetArg(arg++, hStats);
            kern.SetArg(arg++, rows);
            kern.SetArg(arg++, cols);
            kern.SetArg(arg++, k);
            kern.SetArg(arg++, invTemp);
            kern.SetArg(arg++, tempSq);
            kern.SetArg(arg++, effAlpha);
            kern.SetArg(arg, softWeight);
            kern.Execute1D(globalSize, localSize);

            LaunchOpenClLossReduction(mod.ReduceLossStrided, hStats, hLoss, rows, 6, 5);
            return true;
        }

        if (!mod.SparseFwdDense.FitsDeviceLocalMemory)
            return false;
        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));

        IntPtr hDense = hasLabels && trueTargets is not null
            ? GetOpenClFusedBufferHandle(context, trueTargets, nameof(trueTargets))
            : hS;
        int hl = hasLabels ? 1 : 0;

        DirectOpenClKernel kd = mod.SparseFwdDense;
        int localSz = SelectOpenClRowReductionLocalSize(kd, Math.Max(cols, k));
        int globalSz = ComputeOpenClKdRowGlobalSize(rows, localSz);
        uint darg = 0;
        kd.SetArg(darg++, hS);
        kd.SetArg(darg++, hQ);
        kd.SetArg(darg++, hTopIdx);
        kd.SetArg(darg++, hDense);
        kd.SetArg(darg++, hStats);
        kd.SetArg(darg++, rows);
        kd.SetArg(darg++, cols);
        kd.SetArg(darg++, k);
        kd.SetArg(darg++, invTemp);
        kd.SetArg(darg++, tempSq);
        kd.SetArg(darg++, effAlpha);
        kd.SetArg(darg++, softWeight);
        kd.SetArg(darg, hl);
        kd.Execute1D(globalSz, localSz);

        LaunchOpenClLossReduction(mod.ReduceLossStrided, hStats, hLoss, rows, 6, 5);
        return true;
    }

    bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossBackward(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer? trueTargets,
        IGpuBuffer? trueTargetIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradStudentLogits,
        int rows,
        int cols,
        int k,
        float temperature,
        float alpha,
        bool add)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || !(temperature > 0f) || trueTargets is not null && trueTargetIndices is not null)
        {
            return false;
        }
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null)
            return false;

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, 6L * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        bool useIndex = hasLabels && trueTargetIndices is not null;
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        int addFlag = add ? 1 : 0;

        IntPtr hS = GetOpenClFusedBufferHandle(context, studentLogits, nameof(studentLogits));
        IntPtr hQ = GetOpenClFusedBufferHandle(context, teacherTopProbs, nameof(teacherTopProbs));
        IntPtr hTopIdx = GetOpenClFusedBufferHandle(context, teacherTopIndices, nameof(teacherTopIndices));
        IntPtr hStats = GetOpenClFusedBufferHandle(context, rowStats, nameof(rowStats));
        IntPtr hGradOut = GetOpenClFusedBufferHandle(context, gradOutput, nameof(gradOutput));
        IntPtr hGradStudent = GetOpenClFusedBufferHandle(context, gradStudentLogits, nameof(gradStudentLogits));

        if (useIndex && trueTargetIndices is not null)
        {
            if (!mod.SparseBwdIndex.FitsDeviceLocalMemory)
                return false;
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr hTgtIdx = GetOpenClFusedBufferHandle(context, trueTargetIndices, nameof(trueTargetIndices));

            DirectOpenClKernel kern = mod.SparseBwdIndex;
            int localSize = SelectOpenClRowReductionLocalSize(kern, Math.Max(cols, k));
            int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
            uint arg = 0;
            kern.SetArg(arg++, hS);
            kern.SetArg(arg++, hQ);
            kern.SetArg(arg++, hTopIdx);
            kern.SetArg(arg++, hTgtIdx);
            kern.SetArg(arg++, hStats);
            kern.SetArg(arg++, hGradOut);
            kern.SetArg(arg++, hGradStudent);
            kern.SetArg(arg++, rows);
            kern.SetArg(arg++, cols);
            kern.SetArg(arg++, k);
            kern.SetArg(arg++, temperature);
            kern.SetArg(arg++, invTemp);
            kern.SetArg(arg++, effAlpha);
            kern.SetArg(arg++, softWeight);
            kern.SetArg(arg, addFlag);
            kern.Execute1D(globalSize, localSize);
            return true;
        }

        if (!mod.SparseBwdDense.FitsDeviceLocalMemory)
            return false;
        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));

        IntPtr hDense = hasLabels && trueTargets is not null
            ? GetOpenClFusedBufferHandle(context, trueTargets, nameof(trueTargets))
            : hS;
        int hl = hasLabels ? 1 : 0;

        DirectOpenClKernel kd = mod.SparseBwdDense;
        int localSz = SelectOpenClRowReductionLocalSize(kd, Math.Max(cols, k));
        int globalSz = ComputeOpenClKdRowGlobalSize(rows, localSz);
        uint darg = 0;
        kd.SetArg(darg++, hS);
        kd.SetArg(darg++, hQ);
        kd.SetArg(darg++, hTopIdx);
        kd.SetArg(darg++, hDense);
        kd.SetArg(darg++, hStats);
        kd.SetArg(darg++, hGradOut);
        kd.SetArg(darg++, hGradStudent);
        kd.SetArg(darg++, rows);
        kd.SetArg(darg++, cols);
        kd.SetArg(darg++, k);
        kd.SetArg(darg++, temperature);
        kd.SetArg(darg++, invTemp);
        kd.SetArg(darg++, effAlpha);
        kd.SetArg(darg++, softWeight);
        kd.SetArg(darg++, hl);
        kd.SetArg(darg, addFlag);
        kd.Execute1D(globalSz, localSz);
        return true;
    }

    bool IKnowledgeDistillationBackend.TryTemperatureSoftmaxTopK(
        IGpuBuffer logits,
        IGpuBuffer topProbs,
        IGpuBuffer topIndices,
        int rows,
        int cols,
        int k,
        float temperature)
    {
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK || !(temperature > 0f))
            return false;
        CompiledOpenClKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded(out DirectOpenClContext? context);
        if (mod is null || context is null || !mod.TempSoftmaxTopK.FitsDeviceLocalMemory)
            return false;

        GpuBufferCapacity.Require(logits, (long)rows * cols, nameof(logits));
        GpuBufferCapacity.Require(topProbs, (long)rows * k, nameof(topProbs));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));

        IntPtr hLogits = GetOpenClFusedBufferHandle(context, logits, nameof(logits));
        IntPtr hProbs = GetOpenClFusedBufferHandle(context, topProbs, nameof(topProbs));
        IntPtr hIndices = GetOpenClFusedBufferHandle(context, topIndices, nameof(topIndices));
        float invTemp = 1f / temperature;

        DirectOpenClKernel kern = mod.TempSoftmaxTopK;
        int localSize = SelectOpenClRowReductionLocalSize(kern, cols);
        int globalSize = ComputeOpenClKdRowGlobalSize(rows, localSize);
        uint arg = 0;
        kern.SetArg(arg++, hLogits);
        kern.SetArg(arg++, hProbs);
        kern.SetArg(arg++, hIndices);
        kern.SetArg(arg++, rows);
        kern.SetArg(arg++, cols);
        kern.SetArg(arg++, k);
        kern.SetArg(arg, invTemp);
        kern.Execute1D(globalSize, localSize);
        return true;
    }

    private sealed class CompiledOpenClKdModule : IDisposable
    {
        private DirectOpenClProgram? _program;
        private DirectOpenClKernel[]? _kernels;

        internal CompiledOpenClKdModule(
            DirectOpenClProgram program,
            DirectOpenClKernel reduceLossStrided,
            DirectOpenClKernel fullFwdDense,
            DirectOpenClKernel fullFwdIndex,
            DirectOpenClKernel fullBwdDense,
            DirectOpenClKernel fullBwdIndex,
            DirectOpenClKernel sparseFwdDense,
            DirectOpenClKernel sparseFwdIndex,
            DirectOpenClKernel sparseBwdDense,
            DirectOpenClKernel sparseBwdIndex,
            DirectOpenClKernel tempSoftmaxTopK,
            DirectOpenClKernel[] kernels)
        {
            _program = program;
            ReduceLossStrided = reduceLossStrided;
            FullFwdDense = fullFwdDense;
            FullFwdIndex = fullFwdIndex;
            FullBwdDense = fullBwdDense;
            FullBwdIndex = fullBwdIndex;
            SparseFwdDense = sparseFwdDense;
            SparseFwdIndex = sparseFwdIndex;
            SparseBwdDense = sparseBwdDense;
            SparseBwdIndex = sparseBwdIndex;
            TempSoftmaxTopK = tempSoftmaxTopK;
            _kernels = kernels;
        }

        internal DirectOpenClKernel ReduceLossStrided { get; }
        internal DirectOpenClKernel FullFwdDense { get; }
        internal DirectOpenClKernel FullFwdIndex { get; }
        internal DirectOpenClKernel FullBwdDense { get; }
        internal DirectOpenClKernel FullBwdIndex { get; }
        internal DirectOpenClKernel SparseFwdDense { get; }
        internal DirectOpenClKernel SparseFwdIndex { get; }
        internal DirectOpenClKernel SparseBwdDense { get; }
        internal DirectOpenClKernel SparseBwdIndex { get; }
        internal DirectOpenClKernel TempSoftmaxTopK { get; }

        public void Dispose()
        {
            DirectOpenClKernel[]? kernels = Interlocked.Exchange(ref _kernels, null);
            if (kernels is not null)
            {
                for (int i = 0; i < kernels.Length; i++)
                    kernels[i].Dispose();
            }

            DirectOpenClProgram? prog = Interlocked.Exchange(ref _program, null);
            prog?.Dispose();
        }
    }
}
