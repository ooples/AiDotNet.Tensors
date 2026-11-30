// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu.HIP;

public sealed partial class HipBackend : IKnowledgeDistillationBackend
{
    private const string KnowledgeDistillationHipModuleName = "aidn_hip_knowledge_distillation_kernels";

    internal const string KnowledgeDistillationHipSource = @"
__device__ __forceinline__ int aidn_kd_isnan(float v) {
    unsigned int bits = __float_as_uint(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

__device__ __forceinline__ int aidn_kd_isneginf(float v) {
    return __float_as_uint(v) == 0xff800000u;
}

__device__ __forceinline__ float aidn_kd_max(float a, float b) {
    if (aidn_kd_isnan(a)) return a;
    if (aidn_kd_isnan(b)) return b;
    return (b > a) ? b : a;
}

__device__ __forceinline__ float aidn_kd_wg_reduce_sum(float val, float* sdata, int tid, int blockSize) {
    sdata[tid] = val;
    __syncthreads();
    for (int stride = blockSize >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    float total = sdata[0];
    __syncthreads();
    return total;
}

__device__ __forceinline__ float aidn_kd_wg_reduce_max(float val, float* sdata, int tid, int blockSize) {
    sdata[tid] = val;
    __syncthreads();
    for (int stride = blockSize >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + stride]);
        __syncthreads();
    }
    float res = sdata[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ int aidn_kd_topk_before(float va, int ia, float vb, int ib) {
    if (ia < 0) return 0;
    if (ib < 0) return 1;
    int na = aidn_kd_isnan(va);
    int nb = aidn_kd_isnan(vb);
    if (na != nb) return na;
    if (!na && va != vb) return (va > vb) ? 1 : 0;
    return (ia < ib) ? 1 : 0;
}

extern ""C"" __global__ void kd_reduce_loss_strided_f32(
    const float* row_stats,
    float* loss_out,
    int rows,
    int stride,
    int slot)
{
    __shared__ float sdata[256];
    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    float localSum = 0.0f;
    for (int r = tid; r < rows; r += blockSize) {
        localSum += row_stats[r * stride + slot];
    }
    float total = aidn_kd_wg_reduce_sum(localSum, sdata, tid, blockSize);
    if (tid == 0) loss_out[0] = total / (float)rows;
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
    int has_labels)
{
    __shared__ float sdata[256];
    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    float negInf = __uint_as_float(0xff800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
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
            lsumST += expf(zs * inv_temp - maxST);
            lsumTT += expf(teacher_logits[baseIdx + c] * inv_temp - maxTT);
            if (has_labels != 0) lsumS1 += expf(zs - maxS);
        }
        float lseST = maxST + logf(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float lseTT = maxTT + logf(aidn_kd_wg_reduce_sum(lsumTT, sdata, tid, blockSize));
        float lseS1 = (has_labels != 0) ? (maxS + logf(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize))) : 0.0f;

        float lkl = 0.0f;
        float lhard = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            float u = teacher_logits[baseIdx + c] * inv_temp - lseTT;
            float pT = expf(u);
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
    float soft_weight)
{
    __shared__ float sdata[256];
    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    float negInf = __uint_as_float(0xff800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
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
            lsumST += expf(zs * inv_temp - maxST);
            lsumTT += expf(teacher_logits[baseIdx + c] * inv_temp - maxTT);
            lsumS1 += expf(zs - maxS);
        }
        float lseST = maxST + logf(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float lseTT = maxTT + logf(aidn_kd_wg_reduce_sum(lsumTT, sdata, tid, blockSize));
        float lseS1 = maxS + logf(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize));

        float lkl = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float u = teacher_logits[baseIdx + c] * inv_temp - lseTT;
            float pT = expf(u);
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
    __shared__ float sdata[256];
    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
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
            float pST = expf(zs * inv_temp - lseST);
            float pTT = expf(teacher_logits[baseIdx + c] * inv_temp - lseTT);
            float g = softScale * (pST - pTT);
            if (has_labels != 0) {
                float pS1 = expf(zs - lseS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[baseIdx + c]);
            }
            if (add_flag != 0) grad_student[baseIdx + c] += g;
            else grad_student[baseIdx + c] = g;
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
    int blockSize = (int)blockDim.x;
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        int st = row * 4;
        float lseST = row_stats[st];
        float lseTT = row_stats[st + 1];
        float lseS1 = row_stats[st + 2];
        int y = target_indices[row];
        int valid = (y >= 0 && y < cols) ? 1 : 0;

        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            float pST = expf(zs * inv_temp - lseST);
            float pTT = expf(teacher_logits[baseIdx + c] * inv_temp - lseTT);
            float g = softScale * (pST - pTT);
            if (valid != 0) {
                float pS1 = expf(zs - lseS1);
                g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
            }
            if (add_flag != 0) grad_student[baseIdx + c] += g;
            else grad_student[baseIdx + c] = g;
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
    int has_labels)
{
    __shared__ float sdata[256];
    __shared__ int s_topIdx[256];
    __shared__ float s_topProb[256];
    __shared__ unsigned int s_bloom[64];

    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    float negInf = __uint_as_float(0xff800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += blockSize) {
            s_topIdx[j] = top_indices[kBase + j];
            s_topProb[j] = top_probs[kBase + j];
        }
        __syncthreads();

        float lmaxS = negInf;
        for (int c = tid; c < cols; c += blockSize) lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + c]);
        float maxS = aidn_kd_wg_reduce_max(lmaxS, sdata, tid, blockSize);
        float maxST = maxS * inv_temp;

        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            lsumST += expf(zs * inv_temp - maxST);
            if (has_labels != 0) lsumS1 += expf(zs - maxS);
        }
        float lseST = maxST + logf(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float lseS1 = (has_labels != 0) ? (maxS + logf(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize))) : 0.0f;

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        for (int j = tid; j < k; j += blockSize) {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            float stuLog = student_logits[baseIdx + idx] * inv_temp - lseST;
            lmT += q;
            lsTop += expf(stuLog);
            if (q > 0.0f) ltopKl += q * (logf(q) - stuLog);
        }
        float mTeacher = aidn_kd_wg_reduce_sum(lmT, sdata, tid, blockSize);
        float sTop = aidn_kd_wg_reduce_sum(lsTop, sdata, tid, blockSize);
        float rowKl = aidn_kd_wg_reduce_sum(ltopKl, sdata, tid, blockSize);

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols) {
            qTail = fmaxf(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f) {
                logSTail = logf(fastTail);
            } else {
                for (int b = tid; b < 64; b += blockSize) s_bloom[b] = 0u;
                __syncthreads();
                if (tid == 0) {
                    for (int j = 0; j < k; j++) {
                        unsigned int h = ((unsigned int)s_topIdx[j] * 2654435761u) >> 21u;
                        s_bloom[h >> 5u] |= (1u << (h & 31u));
                    }
                }
                __syncthreads();

                float lmaxTail = negInf;
                for (int c = tid; c < cols; c += blockSize) {
                    unsigned int h = ((unsigned int)c * 2654435761u) >> 21u;
                    int isTop = 0;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                        for (int j = 0; j < k; j++) {
                            if (s_topIdx[j] == c) { isTop = 1; break; }
                        }
                    }
                    if (!isTop) lmaxTail = aidn_kd_max(lmaxTail, student_logits[baseIdx + c] * inv_temp - lseST);
                }
                float maxTailLog = aidn_kd_wg_reduce_max(lmaxTail, sdata, tid, blockSize);
                if (!aidn_kd_isneginf(maxTailLog)) {
                    float ltailSum = 0.0f;
                    for (int c = tid; c < cols; c += blockSize) {
                        unsigned int h = ((unsigned int)c * 2654435761u) >> 21u;
                        int isTop = 0;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                            for (int j = 0; j < k; j++) {
                                if (s_topIdx[j] == c) { isTop = 1; break; }
                            }
                        }
                        if (!isTop) {
                            float l = student_logits[baseIdx + c] * inv_temp - lseST;
                            ltailSum += expf(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + logf(aidn_kd_wg_reduce_sum(ltailSum, sdata, tid, blockSize));
                }
            }
            if (qTail > 0.0f) rowKl += qTail * (logf(qTail) - logSTail);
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
    float soft_weight)
{
    __shared__ float sdata[256];
    __shared__ int s_topIdx[256];
    __shared__ float s_topProb[256];
    __shared__ unsigned int s_bloom[64];

    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    float negInf = __uint_as_float(0xff800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += blockSize) {
            s_topIdx[j] = top_indices[kBase + j];
            s_topProb[j] = top_probs[kBase + j];
        }
        __syncthreads();

        float lmaxS = negInf;
        for (int c = tid; c < cols; c += blockSize) lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + c]);
        float maxS = aidn_kd_wg_reduce_max(lmaxS, sdata, tid, blockSize);
        float maxST = maxS * inv_temp;

        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += blockSize) {
            float zs = student_logits[baseIdx + c];
            lsumST += expf(zs * inv_temp - maxST);
            lsumS1 += expf(zs - maxS);
        }
        float lseST = maxST + logf(aidn_kd_wg_reduce_sum(lsumST, sdata, tid, blockSize));
        float lseS1 = maxS + logf(aidn_kd_wg_reduce_sum(lsumS1, sdata, tid, blockSize));

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        for (int j = tid; j < k; j += blockSize) {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            float stuLog = student_logits[baseIdx + idx] * inv_temp - lseST;
            lmT += q;
            lsTop += expf(stuLog);
            if (q > 0.0f) ltopKl += q * (logf(q) - stuLog);
        }
        float mTeacher = aidn_kd_wg_reduce_sum(lmT, sdata, tid, blockSize);
        float sTop = aidn_kd_wg_reduce_sum(lsTop, sdata, tid, blockSize);
        float rowKl = aidn_kd_wg_reduce_sum(ltopKl, sdata, tid, blockSize);

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols) {
            qTail = fmaxf(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f) {
                logSTail = logf(fastTail);
            } else {
                for (int b = tid; b < 64; b += blockSize) s_bloom[b] = 0u;
                __syncthreads();
                if (tid == 0) {
                    for (int j = 0; j < k; j++) {
                        unsigned int h = ((unsigned int)s_topIdx[j] * 2654435761u) >> 21u;
                        s_bloom[h >> 5u] |= (1u << (h & 31u));
                    }
                }
                __syncthreads();

                float lmaxTail = negInf;
                for (int c = tid; c < cols; c += blockSize) {
                    unsigned int h = ((unsigned int)c * 2654435761u) >> 21u;
                    int isTop = 0;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                        for (int j = 0; j < k; j++) {
                            if (s_topIdx[j] == c) { isTop = 1; break; }
                        }
                    }
                    if (!isTop) lmaxTail = aidn_kd_max(lmaxTail, student_logits[baseIdx + c] * inv_temp - lseST);
                }
                float maxTailLog = aidn_kd_wg_reduce_max(lmaxTail, sdata, tid, blockSize);
                if (!aidn_kd_isneginf(maxTailLog)) {
                    float ltailSum = 0.0f;
                    for (int c = tid; c < cols; c += blockSize) {
                        unsigned int h = ((unsigned int)c * 2654435761u) >> 21u;
                        int isTop = 0;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u) {
                            for (int j = 0; j < k; j++) {
                                if (s_topIdx[j] == c) { isTop = 1; break; }
                            }
                        }
                        if (!isTop) {
                            float l = student_logits[baseIdx + c] * inv_temp - lseST;
                            ltailSum += expf(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + logf(aidn_kd_wg_reduce_sum(ltailSum, sdata, tid, blockSize));
                }
            }
            if (qTail > 0.0f) rowKl += qTail * (logf(qTail) - logSTail);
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
    __shared__ float sdata[256];
    __shared__ int s_topIdx[256];
    __shared__ float s_topProb[256];
    __shared__ float s_prevDst[256];

    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += blockSize) {
            int idx = top_indices[kBase + j];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs[kBase + j];
            s_prevDst[j] = (add_flag != 0) ? grad_student[baseIdx + idx] : 0.0f;
        }
        __syncthreads();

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
            float pST = expf(l);
            float tailTarget = (activeTail != 0) ? (qTail * expf(fminf(l - logSTail, 2.0f))) : 0.0f;
            float g = softScale * (totalMass * pST - tailTarget);
            if (has_labels != 0) {
                float pS1 = expf(zs - lseS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[baseIdx + c]);
            }
            if (add_flag != 0) grad_student[baseIdx + c] += g;
            else grad_student[baseIdx + c] = g;
        }
        __syncthreads();

        for (int j = tid; j < k; j += blockSize) {
            int c = s_topIdx[j];
            float zs = student_logits[baseIdx + c];
            float pST = expf(zs * inv_temp - lseST);
            float g = softScale * (totalMass * pST - s_topProb[j]);
            if (has_labels != 0) {
                float pS1 = expf(zs - lseS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[baseIdx + c]);
            }
            grad_student[baseIdx + c] = s_prevDst[j] + g;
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
    int blockSize = (int)blockDim.x;
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += blockSize) {
            int idx = top_indices[kBase + j];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs[kBase + j];
            s_prevDst[j] = (add_flag != 0) ? grad_student[baseIdx + idx] : 0.0f;
        }
        __syncthreads();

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
            float pST = expf(l);
            float tailTarget = (activeTail != 0) ? (qTail * expf(fminf(l - logSTail, 2.0f))) : 0.0f;
            float g = softScale * (totalMass * pST - tailTarget);
            if (valid != 0) {
                float pS1 = expf(zs - lseS1);
                g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
            }
            if (add_flag != 0) grad_student[baseIdx + c] += g;
            else grad_student[baseIdx + c] = g;
        }
        __syncthreads();

        for (int j = tid; j < k; j += blockSize) {
            int c = s_topIdx[j];
            float zs = student_logits[baseIdx + c];
            float pST = expf(zs * inv_temp - lseST);
            float g = softScale * (totalMass * pST - s_topProb[j]);
            if (valid != 0) {
                float pS1 = expf(zs - lseS1);
                g += hardScale * (pS1 - ((c == y) ? 1.0f : 0.0f));
            }
            grad_student[baseIdx + c] = s_prevDst[j] + g;
        }
        __syncthreads();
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
    __shared__ float sdata[256];
    __shared__ float s_val[256];
    __shared__ int s_idx[256];

    int tid = (int)threadIdx.x;
    int blockSize = (int)blockDim.x;
    float negInf = __uint_as_float(0xff800000u);

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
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
            lsum += expf(logits[baseIdx + c] * inv_temp - maxZT);
        }
        float lse = maxZT + logf(aidn_kd_wg_reduce_sum(lsum, sdata, tid, blockSize));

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
            __syncthreads();

            for (int stride = blockSize >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float bv = s_val[tid + stride];
                    int bi = s_idx[tid + stride];
                    if (aidn_kd_topk_before(bv, bi, s_val[tid], s_idx[tid])) {
                        s_val[tid] = bv;
                        s_idx[tid] = bi;
                    }
                }
                __syncthreads();
            }

            float winVal = s_val[0];
            int winIdx = s_idx[0];
            if (tid == 0) {
                top_indices[outBase + step] = winIdx;
                top_probs[outBase + step] = aidn_kd_isnan(winVal) ? winVal : expf(winVal * inv_temp - lse);
            }
            __syncthreads();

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

    private object? _kdLock;
    private CompiledHipKdModule? _kdModule;
    private bool _kdCompileFailed;

    private object EnsureKdLock()
    {
        object? existing = Volatile.Read(ref _kdLock);
        if (existing is not null)
            return existing;
        var created = new object();
        return Interlocked.CompareExchange(ref _kdLock, created, null) ?? created;
    }

    private CompiledHipKdModule? EnsureKnowledgeDistillationKernelsLoaded()
    {
        if (_disposed || !IsAvailable)
            return null;

        CompiledHipKdModule? existing = Volatile.Read(ref _kdModule);
        if (existing is not null)
            return existing;
        if (Volatile.Read(ref _kdCompileFailed))
            return null;

        lock (EnsureKdLock())
        {
            if (_disposed || !IsAvailable || _kdCompileFailed)
                return null;
            if (_kdModule is not null)
                return _kdModule;

            try
            {
                ((IThreadContextBackend)this).EnsureContextCurrent();
                var compiled = CompileHipKdModule();
                Volatile.Write(ref _kdModule, compiled);
                return compiled;
            }
            catch (Exception ex)
            {
                _kdCompileFailed = true;
                System.Diagnostics.Trace.TraceWarning(
                    $"HIP knowledge distillation kernels failed to compile: {ex.Message}");
                return null;
            }
        }
    }

    private CompiledHipKdModule CompileHipKdModule()
    {
        string preparedSource = HipKernelSourceCompatibility.Prepare(KnowledgeDistillationHipSource);
        IntPtr program = IntPtr.Zero;
        HipRtcResult rtcResult = HipNativeBindings.hiprtcCreateProgram(
            ref program, preparedSource, KnowledgeDistillationHipModuleName,
            0, IntPtr.Zero, IntPtr.Zero);
        if (rtcResult != HipRtcResult.Success)
            throw new InvalidOperationException($"hiprtcCreateProgram failed: {rtcResult}.");

        IntPtr code = IntPtr.Zero;
        IntPtr module = IntPtr.Zero;
        var registeredFunctions = new List<IntPtr>(10);
        try
        {
            string flags = !string.IsNullOrWhiteSpace(_architectureTarget)
                ? HipMfmaKernel.GetCompileFlags(_architectureTarget)
                : HipMfmaKernel.GetCompileFlags(_architecture);
            var options = new List<string>(
                flags.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries))
            {
                "-O3"
            };

            rtcResult = HipNativeBindings.hiprtcCompileProgram(
                program, options.Count, options.ToArray());
            if (rtcResult != HipRtcResult.Success)
            {
                string log = GetHipRtcLog(program);
                throw new InvalidOperationException($"HIPRTC failed to compile KD module: {rtcResult}. {log}");
            }

            UIntPtr codeSize = UIntPtr.Zero;
            rtcResult = HipNativeBindings.hiprtcGetCodeSize(program, ref codeSize);
            ulong nativeBytes = codeSize.ToUInt64();
            if (rtcResult != HipRtcResult.Success || nativeBytes == 0 || nativeBytes > int.MaxValue)
                throw new InvalidOperationException($"HIPRTC returned invalid KD code size: {nativeBytes}.");

            code = Marshal.AllocHGlobal(checked((int)nativeBytes));
            rtcResult = HipNativeBindings.hiprtcGetCode(program, code);
            if (rtcResult != HipRtcResult.Success)
                throw new InvalidOperationException($"hiprtcGetCode failed: {rtcResult}.");

            HipError loadResult = HipNativeBindings.hipModuleLoadData(ref module, code);
            if (loadResult != HipError.Success || module == IntPtr.Zero)
                throw new InvalidOperationException($"hipModuleLoadData failed: {loadResult}.");

            IntPtr Resolve(string entryPoint)
            {
                IntPtr fn = IntPtr.Zero;
                HipError err = HipNativeBindings.hipModuleGetFunction(ref fn, module, entryPoint);
                if (err != HipError.Success || fn == IntPtr.Zero)
                    throw new InvalidOperationException($"hipModuleGetFunction('{entryPoint}') failed: {err}.");
                GpuKernelDiagnostics.RegisterKernelName(fn, entryPoint);
                registeredFunctions.Add(fn);
                return fn;
            }

            var compiled = new CompiledHipKdModule(
                module,
                Resolve("kd_reduce_loss_strided_f32"),
                Resolve("kd_full_fwd_dense_f32"),
                Resolve("kd_full_fwd_index_f32"),
                Resolve("kd_full_bwd_dense_f32"),
                Resolve("kd_full_bwd_index_f32"),
                Resolve("kd_sparse_fwd_dense_f32"),
                Resolve("kd_sparse_fwd_index_f32"),
                Resolve("kd_sparse_bwd_dense_f32"),
                Resolve("kd_sparse_bwd_index_f32"),
                Resolve("kd_temp_softmax_topk_f32"),
                registeredFunctions.ToArray());

            module = IntPtr.Zero;
            registeredFunctions.Clear();
            return compiled;
        }
        finally
        {
            for (int i = 0; i < registeredFunctions.Count; i++)
                GpuKernelDiagnostics.UnregisterKernelName(registeredFunctions[i]);
            if (module != IntPtr.Zero)
                HipNativeBindings.hipModuleUnload(module);
            if (code != IntPtr.Zero)
                Marshal.FreeHGlobal(code);
            if (program != IntPtr.Zero)
                HipNativeBindings.hiprtcDestroyProgram(ref program);
        }
    }

    private void DisposeKnowledgeDistillationKernels()
    {
        object? gate = Volatile.Read(ref _kdLock);
        if (gate is null)
            return;

        lock (gate)
        {
            CompiledHipKdModule? compiled = Interlocked.Exchange(ref _kdModule, null);
            compiled?.Dispose();
        }
    }

    unsafe bool IKnowledgeDistillationBackend.TryDistillationLossForward(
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
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null)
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

        IntPtr pS = GetHipFusedBufferHandle(studentLogits, nameof(studentLogits));
        IntPtr pT = GetHipFusedBufferHandle(teacherLogits, nameof(teacherLogits));
        IntPtr pStats = GetHipFusedBufferHandle(rowStats, nameof(rowStats));
        IntPtr pLoss = GetHipFusedBufferHandle(lossOut, nameof(lossOut));
        int r = rows;
        int c = cols;
        int stride = 4;
        int slot = 3;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(256);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        if (useIndex && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr pIdx = GetHipFusedBufferHandle(trueTargetIndices, nameof(trueTargetIndices));
            void** args = stackalloc void*[10];
            args[0] = &pS; args[1] = &pT; args[2] = &pIdx; args[3] = &pStats;
            args[4] = &r; args[5] = &c; args[6] = &invTemp; args[7] = &tempSq; args[8] = &effAlpha; args[9] = &softWeight;
            LaunchKernel(mod.FullFwdIndex, gridX, blockX, args);
        }
        else
        {
            if (hasLabels && trueTargets is not null)
                GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
            IntPtr pDense = hasLabels && trueTargets is not null ? GetHipFusedBufferHandle(trueTargets, nameof(trueTargets)) : pS;
            int hl = hasLabels ? 1 : 0;
            void** args = stackalloc void*[11];
            args[0] = &pS; args[1] = &pT; args[2] = &pDense; args[3] = &pStats;
            args[4] = &r; args[5] = &c; args[6] = &invTemp; args[7] = &tempSq; args[8] = &effAlpha; args[9] = &softWeight; args[10] = &hl;
            LaunchKernel(mod.FullFwdDense, gridX, blockX, args);
        }

        void** rargs = stackalloc void*[5];
        rargs[0] = &pStats; rargs[1] = &pLoss; rargs[2] = &r; rargs[3] = &stride; rargs[4] = &slot;
        LaunchKernel(mod.ReduceLossStrided, 1, blockX, rargs);
        return true;
    }

    unsafe bool IKnowledgeDistillationBackend.TryDistillationLossBackward(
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
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null)
            return false;

        long total = (long)rows * cols;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, 4L * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        bool useIndex = hasLabels && trueTargetIndices is not null;
        float temp = temperature;
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        int addFlag = add ? 1 : 0;

        IntPtr pS = GetHipFusedBufferHandle(studentLogits, nameof(studentLogits));
        IntPtr pT = GetHipFusedBufferHandle(teacherLogits, nameof(teacherLogits));
        IntPtr pStats = GetHipFusedBufferHandle(rowStats, nameof(rowStats));
        IntPtr pGradOut = GetHipFusedBufferHandle(gradOutput, nameof(gradOutput));
        IntPtr pGradStudent = GetHipFusedBufferHandle(gradStudentLogits, nameof(gradStudentLogits));
        int r = rows;
        int c = cols;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(256);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        if (useIndex && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr pIdx = GetHipFusedBufferHandle(trueTargetIndices, nameof(trueTargetIndices));
            void** args = stackalloc void*[13];
            args[0] = &pS; args[1] = &pT; args[2] = &pIdx; args[3] = &pStats;
            args[4] = &pGradOut; args[5] = &pGradStudent; args[6] = &r; args[7] = &c;
            args[8] = &temp; args[9] = &invTemp; args[10] = &effAlpha; args[11] = &softWeight; args[12] = &addFlag;
            LaunchKernel(mod.FullBwdIndex, gridX, blockX, args);
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        IntPtr pDense = hasLabels && trueTargets is not null ? GetHipFusedBufferHandle(trueTargets, nameof(trueTargets)) : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[14];
        dargs[0] = &pS; dargs[1] = &pT; dargs[2] = &pDense; dargs[3] = &pStats;
        dargs[4] = &pGradOut; dargs[5] = &pGradStudent; dargs[6] = &r; dargs[7] = &c;
        dargs[8] = &temp; dargs[9] = &invTemp; dargs[10] = &effAlpha; dargs[11] = &softWeight; dargs[12] = &hl; dargs[13] = &addFlag;
        LaunchKernel(mod.FullBwdDense, gridX, blockX, dargs);
        return true;
    }

    unsafe bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossForward(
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
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null)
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

        IntPtr pS = GetHipFusedBufferHandle(studentLogits, nameof(studentLogits));
        IntPtr pQ = GetHipFusedBufferHandle(teacherTopProbs, nameof(teacherTopProbs));
        IntPtr pTopIdx = GetHipFusedBufferHandle(teacherTopIndices, nameof(teacherTopIndices));
        IntPtr pStats = GetHipFusedBufferHandle(rowStats, nameof(rowStats));
        IntPtr pLoss = GetHipFusedBufferHandle(lossOut, nameof(lossOut));
        int r = rows;
        int c = cols;
        int kk = k;
        int stride = 6;
        int slot = 5;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(256);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        if (useIndex && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr pTgtIdx = GetHipFusedBufferHandle(trueTargetIndices, nameof(trueTargetIndices));
            void** args = stackalloc void*[12];
            args[0] = &pS; args[1] = &pQ; args[2] = &pTopIdx; args[3] = &pTgtIdx; args[4] = &pStats;
            args[5] = &r; args[6] = &c; args[7] = &kk; args[8] = &invTemp; args[9] = &tempSq; args[10] = &effAlpha; args[11] = &softWeight;
            LaunchKernel(mod.SparseFwdIndex, gridX, blockX, args);
        }
        else
        {
            if (hasLabels && trueTargets is not null)
                GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
            IntPtr pDense = hasLabels && trueTargets is not null ? GetHipFusedBufferHandle(trueTargets, nameof(trueTargets)) : pS;
            int hl = hasLabels ? 1 : 0;
            void** args = stackalloc void*[13];
            args[0] = &pS; args[1] = &pQ; args[2] = &pTopIdx; args[3] = &pDense; args[4] = &pStats;
            args[5] = &r; args[6] = &c; args[7] = &kk; args[8] = &invTemp; args[9] = &tempSq; args[10] = &effAlpha; args[11] = &softWeight; args[12] = &hl;
            LaunchKernel(mod.SparseFwdDense, gridX, blockX, args);
        }

        void** rargs = stackalloc void*[5];
        rargs[0] = &pStats; rargs[1] = &pLoss; rargs[2] = &r; rargs[3] = &stride; rargs[4] = &slot;
        LaunchKernel(mod.ReduceLossStrided, 1, blockX, rargs);
        return true;
    }

    unsafe bool IKnowledgeDistillationBackend.TrySparseTopKDistillationLossBackward(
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
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null)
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
        float temp = temperature;
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        int addFlag = add ? 1 : 0;

        IntPtr pS = GetHipFusedBufferHandle(studentLogits, nameof(studentLogits));
        IntPtr pQ = GetHipFusedBufferHandle(teacherTopProbs, nameof(teacherTopProbs));
        IntPtr pTopIdx = GetHipFusedBufferHandle(teacherTopIndices, nameof(teacherTopIndices));
        IntPtr pStats = GetHipFusedBufferHandle(rowStats, nameof(rowStats));
        IntPtr pGradOut = GetHipFusedBufferHandle(gradOutput, nameof(gradOutput));
        IntPtr pGradStudent = GetHipFusedBufferHandle(gradStudentLogits, nameof(gradStudentLogits));
        int r = rows;
        int c = cols;
        int kk = k;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(256);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        if (useIndex && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            IntPtr pTgtIdx = GetHipFusedBufferHandle(trueTargetIndices, nameof(trueTargetIndices));
            void** args = stackalloc void*[15];
            args[0] = &pS; args[1] = &pQ; args[2] = &pTopIdx; args[3] = &pTgtIdx; args[4] = &pStats;
            args[5] = &pGradOut; args[6] = &pGradStudent; args[7] = &r; args[8] = &c; args[9] = &kk;
            args[10] = &temp; args[11] = &invTemp; args[12] = &effAlpha; args[13] = &softWeight; args[14] = &addFlag;
            LaunchKernel(mod.SparseBwdIndex, gridX, blockX, args);
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        IntPtr pDense = hasLabels && trueTargets is not null ? GetHipFusedBufferHandle(trueTargets, nameof(trueTargets)) : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[16];
        dargs[0] = &pS; dargs[1] = &pQ; dargs[2] = &pTopIdx; dargs[3] = &pDense; dargs[4] = &pStats;
        dargs[5] = &pGradOut; dargs[6] = &pGradStudent; dargs[7] = &r; dargs[8] = &c; dargs[9] = &kk;
        dargs[10] = &temp; dargs[11] = &invTemp; dargs[12] = &effAlpha; dargs[13] = &softWeight; dargs[14] = &hl; dargs[15] = &addFlag;
        LaunchKernel(mod.SparseBwdDense, gridX, blockX, dargs);
        return true;
    }

    unsafe bool IKnowledgeDistillationBackend.TryTemperatureSoftmaxTopK(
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
        CompiledHipKdModule? mod = EnsureKnowledgeDistillationKernelsLoaded();
        if (mod is null)
            return false;

        GpuBufferCapacity.Require(logits, (long)rows * cols, nameof(logits));
        GpuBufferCapacity.Require(topProbs, (long)rows * k, nameof(topProbs));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));

        IntPtr pLogits = GetHipFusedBufferHandle(logits, nameof(logits));
        IntPtr pProbs = GetHipFusedBufferHandle(topProbs, nameof(topProbs));
        IntPtr pIndices = GetHipFusedBufferHandle(topIndices, nameof(topIndices));
        int r = rows;
        int c = cols;
        int kk = k;
        float invTemp = 1f / temperature;

        ((IThreadContextBackend)this).EnsureContextCurrent();
        uint blockX = SelectHipRowReductionBlockSize(256);
        uint gridX = (uint)Math.Min(4096, Math.Max(1, rows));

        void** args = stackalloc void*[7];
        args[0] = &pLogits; args[1] = &pProbs; args[2] = &pIndices;
        args[3] = &r; args[4] = &c; args[5] = &kk; args[6] = &invTemp;
        LaunchKernel(mod.TempSoftmaxTopK, gridX, blockX, args);
        return true;
    }

    private sealed class CompiledHipKdModule : IDisposable
    {
        private IntPtr _module;
        private IntPtr[]? _functions;

        internal CompiledHipKdModule(
            IntPtr module,
            IntPtr reduceLossStrided,
            IntPtr fullFwdDense,
            IntPtr fullFwdIndex,
            IntPtr fullBwdDense,
            IntPtr fullBwdIndex,
            IntPtr sparseFwdDense,
            IntPtr sparseFwdIndex,
            IntPtr sparseBwdDense,
            IntPtr sparseBwdIndex,
            IntPtr tempSoftmaxTopK,
            IntPtr[] functions)
        {
            _module = module;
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
            _functions = functions;
        }

        internal IntPtr ReduceLossStrided { get; }
        internal IntPtr FullFwdDense { get; }
        internal IntPtr FullFwdIndex { get; }
        internal IntPtr FullBwdDense { get; }
        internal IntPtr FullBwdIndex { get; }
        internal IntPtr SparseFwdDense { get; }
        internal IntPtr SparseFwdIndex { get; }
        internal IntPtr SparseBwdDense { get; }
        internal IntPtr SparseBwdIndex { get; }
        internal IntPtr TempSoftmaxTopK { get; }

        public void Dispose()
        {
            IntPtr[]? fns = Interlocked.Exchange(ref _functions, null);
            if (fns is not null)
            {
                for (int i = 0; i < fns.Length; i++)
                {
                    if (fns[i] != IntPtr.Zero)
                        GpuKernelDiagnostics.UnregisterKernelName(fns[i]);
                }
            }

            IntPtr mod = Interlocked.Exchange(ref _module, IntPtr.Zero);
            if (mod != IntPtr.Zero)
                HipNativeBindings.hipModuleUnload(mod);
        }
    }
}
