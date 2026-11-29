// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using System.Threading;

namespace AiDotNet.Tensors.Engines.DirectGpu.CUDA;

public sealed partial class CudaBackend : IKnowledgeDistillationBackend
{
    internal const string KnowledgeDistillationCudaModuleName = "aidn_cuda_knowledge_distillation_kernels";

    internal static readonly string[] KnowledgeDistillationCudaKernelNames =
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

    internal const string KnowledgeDistillationCudaSource = @"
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
    __shared__ float s_warp[8];
    int tid = (int)threadIdx.x;
    float localSum = 0.0f;
    for (int r = tid; r < rows; r += 256) {
        localSum += row_stats[r * stride + slot];
    }
    float total = aidn_kd_block_reduce_sum(localSum, s_warp, tid);
    if (tid == 0) {
        loss_out[0] = total / (float)rows;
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
    int has_labels)
{
    __shared__ float s_warp[8];
    int tid = (int)threadIdx.x;
    float negInf = __uint_as_float(0xff800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        float lmaxS = negInf;
        float lmaxT = negInf;
        for (int c = tid; c < cols; c += 256) {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + c]);
            lmaxT = aidn_kd_max(lmaxT, teacher_logits[baseIdx + c]);
        }
        float maxS = aidn_kd_block_reduce_max(lmaxS, s_warp, tid);
        float maxT = aidn_kd_block_reduce_max(lmaxT, s_warp, tid);
        float maxST = maxS * inv_temp;
        float maxTT = maxT * inv_temp;

        float lsumST = 0.0f;
        float lsumTT = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            float zs = student_logits[baseIdx + c];
            lsumST += expf(zs * inv_temp - maxST);
            lsumTT += expf(teacher_logits[baseIdx + c] * inv_temp - maxTT);
            if (has_labels != 0) lsumS1 += expf(zs - maxS);
        }
        float lseST = maxST + logf(aidn_kd_block_reduce_sum(lsumST, s_warp, tid));
        float lseTT = maxTT + logf(aidn_kd_block_reduce_sum(lsumTT, s_warp, tid));
        float lseS1 = (has_labels != 0) ? (maxS + logf(aidn_kd_block_reduce_sum(lsumS1, s_warp, tid))) : 0.0f;

        float lkl = 0.0f;
        float lhard = 0.0f;
        for (int c = tid; c < cols; c += 256) {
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
        float klRow = aidn_kd_block_reduce_sum(lkl, s_warp, tid);
        float hardRow = (has_labels != 0) ? aidn_kd_block_reduce_sum(lhard, s_warp, tid) : 0.0f;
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
    __shared__ float s_warp[8];
    int tid = (int)threadIdx.x;
    float negInf = __uint_as_float(0xff800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        float lmaxS = negInf;
        float lmaxT = negInf;
        for (int c = tid; c < cols; c += 256) {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + c]);
            lmaxT = aidn_kd_max(lmaxT, teacher_logits[baseIdx + c]);
        }
        float maxS = aidn_kd_block_reduce_max(lmaxS, s_warp, tid);
        float maxT = aidn_kd_block_reduce_max(lmaxT, s_warp, tid);
        float maxST = maxS * inv_temp;
        float maxTT = maxT * inv_temp;

        float lsumST = 0.0f;
        float lsumTT = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            float zs = student_logits[baseIdx + c];
            lsumST += expf(zs * inv_temp - maxST);
            lsumTT += expf(teacher_logits[baseIdx + c] * inv_temp - maxTT);
            lsumS1 += expf(zs - maxS);
        }
        float lseST = maxST + logf(aidn_kd_block_reduce_sum(lsumST, s_warp, tid));
        float lseTT = maxTT + logf(aidn_kd_block_reduce_sum(lsumTT, s_warp, tid));
        float lseS1 = maxS + logf(aidn_kd_block_reduce_sum(lsumS1, s_warp, tid));

        float lkl = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            float u = teacher_logits[baseIdx + c] * inv_temp - lseTT;
            float pT = expf(u);
            if (pT > 0.0f) {
                float v = student_logits[baseIdx + c] * inv_temp - lseST;
                lkl += pT * (u - v);
            }
        }
        float klRow = aidn_kd_block_reduce_sum(lkl, s_warp, tid);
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
    __shared__ float s_warp[8];
    int tid = (int)threadIdx.x;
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
            for (int c = tid; c < cols; c += 256) lts += dense_targets[baseIdx + c];
            rowTargetSum = aidn_kd_block_reduce_sum(lts, s_warp, tid);
        }

        for (int c = tid; c < cols; c += 256) {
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

        for (int c = tid; c < cols; c += 256) {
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
    __shared__ float s_warp[8];
    __shared__ int s_topIdx[256];
    __shared__ float s_topProb[256];
    __shared__ unsigned int s_bloom[64];

    int tid = (int)threadIdx.x;
    float negInf = __uint_as_float(0xff800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += 256) {
            s_topIdx[j] = top_indices[kBase + j];
            s_topProb[j] = top_probs[kBase + j];
        }
        __syncthreads();

        float lmaxS = negInf;
        for (int c = tid; c < cols; c += 256) {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + c]);
        }
        float maxS = aidn_kd_block_reduce_max(lmaxS, s_warp, tid);
        float maxST = maxS * inv_temp;

        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            float zs = student_logits[baseIdx + c];
            lsumST += expf(zs * inv_temp - maxST);
            if (has_labels != 0) lsumS1 += expf(zs - maxS);
        }
        float lseST = maxST + logf(aidn_kd_block_reduce_sum(lsumST, s_warp, tid));
        float lseS1 = (has_labels != 0) ? (maxS + logf(aidn_kd_block_reduce_sum(lsumS1, s_warp, tid))) : 0.0f;

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        for (int j = tid; j < k; j += 256) {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            float stuLog = student_logits[baseIdx + idx] * inv_temp - lseST;
            lmT += q;
            lsTop += expf(stuLog);
            if (q > 0.0f) ltopKl += q * (logf(q) - stuLog);
        }
        float mTeacher = aidn_kd_block_reduce_sum(lmT, s_warp, tid);
        float sTop = aidn_kd_block_reduce_sum(lsTop, s_warp, tid);
        float rowKl = aidn_kd_block_reduce_sum(ltopKl, s_warp, tid);

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols) {
            qTail = fmaxf(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f) {
                logSTail = logf(fastTail);
            } else {
                if (tid < 64) s_bloom[tid] = 0u;
                __syncthreads();
                if (tid == 0) {
                    for (int j = 0; j < k; j++) {
                        unsigned int h = ((unsigned int)s_topIdx[j] * 2654435761u) >> 21u;
                        s_bloom[h >> 5u] |= (1u << (h & 31u));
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
                        lmaxTail = aidn_kd_max(lmaxTail, student_logits[baseIdx + c] * inv_temp - lseST);
                    }
                }
                float maxTailLog = aidn_kd_block_reduce_max(lmaxTail, s_warp, tid);
                if (!aidn_kd_isneginf(maxTailLog)) {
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
                            float l = student_logits[baseIdx + c] * inv_temp - lseST;
                            ltailSum += expf(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + logf(aidn_kd_block_reduce_sum(ltailSum, s_warp, tid));
                }
            }
            if (qTail > 0.0f) rowKl += qTail * (logf(qTail) - logSTail);
        }

        float hardRow = 0.0f;
        if (has_labels != 0) {
            float lhard = 0.0f;
            for (int c = tid; c < cols; c += 256) {
                float tv = dense_targets[baseIdx + c];
                if (tv != 0.0f) lhard -= tv * (student_logits[baseIdx + c] - lseS1);
            }
            hardRow = aidn_kd_block_reduce_sum(lhard, s_warp, tid);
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
    __shared__ float s_warp[8];
    __shared__ int s_topIdx[256];
    __shared__ float s_topProb[256];
    __shared__ unsigned int s_bloom[64];

    int tid = (int)threadIdx.x;
    float negInf = __uint_as_float(0xff800000u);
    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += 256) {
            s_topIdx[j] = top_indices[kBase + j];
            s_topProb[j] = top_probs[kBase + j];
        }
        __syncthreads();

        float lmaxS = negInf;
        for (int c = tid; c < cols; c += 256) {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + c]);
        }
        float maxS = aidn_kd_block_reduce_max(lmaxS, s_warp, tid);
        float maxST = maxS * inv_temp;

        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            float zs = student_logits[baseIdx + c];
            lsumST += expf(zs * inv_temp - maxST);
            lsumS1 += expf(zs - maxS);
        }
        float lseST = maxST + logf(aidn_kd_block_reduce_sum(lsumST, s_warp, tid));
        float lseS1 = maxS + logf(aidn_kd_block_reduce_sum(lsumS1, s_warp, tid));

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        for (int j = tid; j < k; j += 256) {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            float stuLog = student_logits[baseIdx + idx] * inv_temp - lseST;
            lmT += q;
            lsTop += expf(stuLog);
            if (q > 0.0f) ltopKl += q * (logf(q) - stuLog);
        }
        float mTeacher = aidn_kd_block_reduce_sum(lmT, s_warp, tid);
        float sTop = aidn_kd_block_reduce_sum(lsTop, s_warp, tid);
        float rowKl = aidn_kd_block_reduce_sum(ltopKl, s_warp, tid);

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols) {
            qTail = fmaxf(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f) {
                logSTail = logf(fastTail);
            } else {
                if (tid < 64) s_bloom[tid] = 0u;
                __syncthreads();
                if (tid == 0) {
                    for (int j = 0; j < k; j++) {
                        unsigned int h = ((unsigned int)s_topIdx[j] * 2654435761u) >> 21u;
                        s_bloom[h >> 5u] |= (1u << (h & 31u));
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
                        lmaxTail = aidn_kd_max(lmaxTail, student_logits[baseIdx + c] * inv_temp - lseST);
                    }
                }
                float maxTailLog = aidn_kd_block_reduce_max(lmaxTail, s_warp, tid);
                if (!aidn_kd_isneginf(maxTailLog)) {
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
                            float l = student_logits[baseIdx + c] * inv_temp - lseST;
                            ltailSum += expf(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + logf(aidn_kd_block_reduce_sum(ltailSum, s_warp, tid));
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
    __shared__ float s_warp[8];
    __shared__ int s_topIdx[256];
    __shared__ float s_topProb[256];
    __shared__ float s_prevDst[256];

    int tid = (int)threadIdx.x;
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += 256) {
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
            for (int c = tid; c < cols; c += 256) lts += dense_targets[baseIdx + c];
            rowTargetSum = aidn_kd_block_reduce_sum(lts, s_warp, tid);
        }

        for (int c = tid; c < cols; c += 256) {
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

        for (int j = tid; j < k; j += 256) {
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
    float upstream = grad_out[0] / (float)rows;
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        int kBase = row * k;
        for (int j = tid; j < k; j += 256) {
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

        for (int c = tid; c < cols; c += 256) {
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

        for (int j = tid; j < k; j += 256) {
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
    __shared__ float s_warp[8];
    __shared__ float s_val[256];
    __shared__ int s_idx[256];

    int tid = (int)threadIdx.x;
    float negInf = __uint_as_float(0xff800000u);

    for (int row = (int)blockIdx.x; row < rows; row += (int)gridDim.x) {
        int baseIdx = row * cols;
        float myVal[8];
        int myIdx[8];
        int myCount = 0;
        int myTotal = 0;
        float lmax = negInf;

        for (int c = tid; c < cols; c += 256) {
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

        float maxZ = aidn_kd_block_reduce_max(lmax, s_warp, tid);
        float maxZT = maxZ * inv_temp;
        float lsum = 0.0f;
        for (int c = tid; c < cols; c += 256) {
            lsum += expf(logits[baseIdx + c] * inv_temp - maxZT);
        }
        float lse = maxZT + logf(aidn_kd_block_reduce_sum(lsum, s_warp, tid));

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

            for (int stride = 128; stride > 0; stride >>= 1) {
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
                    for (int c = tid; c < cols; c += 256) {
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

    private int _knowledgeDistillationModuleCompiled;
    private readonly object _knowledgeDistillationLock = new();

    private bool EnsureKnowledgeDistillationKernelsLoaded()
    {
        if (Volatile.Read(ref _knowledgeDistillationModuleCompiled) != 0)
            return true;
        if (!IsAvailable || IsStreamCapturing())
            return false;

        lock (_knowledgeDistillationLock)
        {
            if (_knowledgeDistillationModuleCompiled != 0)
                return true;
            using var _ = PushContext();
            CuBlasNative.CheckCudaResult(
                CuBlasNative.cuDeviceGet(out int cudaDevice, DeviceOrdinal),
                "cuDeviceGet(knowledge distillation)");
            CompileKernelModule(
                cudaDevice,
                KnowledgeDistillationCudaSource,
                KnowledgeDistillationCudaModuleName,
                KnowledgeDistillationCudaKernelNames,
                useFastMath: false);
            Volatile.Write(ref _knowledgeDistillationModuleCompiled, 1);
            return true;
        }
    }

    private static uint ComputeCudaKdRowBlocks(int rows)
        => (uint)Math.Min(4096, Math.Max(1, rows));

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
        if (!EnsureKnowledgeDistillationKernelsLoaded()
            || !_kernelCache.TryGetValue("kd_reduce_loss_strided_f32", out IntPtr reduceKernel))
        {
            return false;
        }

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

        IntPtr pS = studentLogits.Handle;
        IntPtr pT = teacherLogits.Handle;
        IntPtr pStats = rowStats.Handle;
        IntPtr pLoss = lossOut.Handle;
        int r = rows;
        int c = cols;
        int stride = 4;
        int slot = 3;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        if (useIndex && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            if (!_kernelCache.TryGetValue("kd_full_fwd_index_f32", out IntPtr fwdIdx))
                return false;
            IntPtr pIdx = trueTargetIndices.Handle;
            void** args = stackalloc void*[10];
            args[0] = &pS;
            args[1] = &pT;
            args[2] = &pIdx;
            args[3] = &pStats;
            args[4] = &r;
            args[5] = &c;
            args[6] = &invTemp;
            args[7] = &tempSq;
            args[8] = &effAlpha;
            args[9] = &softWeight;

            using (PushContext())
            {
                lock (GpuDispatchLock)
                {
                    LaunchKernel3D(fwdIdx, gridX, 1, 1, 256, 1, 1, args, 0);
                    void** rargs = stackalloc void*[5];
                    rargs[0] = &pStats;
                    rargs[1] = &pLoss;
                    rargs[2] = &r;
                    rargs[3] = &stride;
                    rargs[4] = &slot;
                    LaunchKernel3D(reduceKernel, 1, 1, 1, 256, 1, 1, rargs, 0);
                }
            }
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        if (!_kernelCache.TryGetValue("kd_full_fwd_dense_f32", out IntPtr fwdDense))
            return false;

        IntPtr pDense = hasLabels && trueTargets is not null ? trueTargets.Handle : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[11];
        dargs[0] = &pS;
        dargs[1] = &pT;
        dargs[2] = &pDense;
        dargs[3] = &pStats;
        dargs[4] = &r;
        dargs[5] = &c;
        dargs[6] = &invTemp;
        dargs[7] = &tempSq;
        dargs[8] = &effAlpha;
        dargs[9] = &softWeight;
        dargs[10] = &hl;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(fwdDense, gridX, 1, 1, 256, 1, 1, dargs, 0);
                void** rargs = stackalloc void*[5];
                rargs[0] = &pStats;
                rargs[1] = &pLoss;
                rargs[2] = &r;
                rargs[3] = &stride;
                rargs[4] = &slot;
                LaunchKernel3D(reduceKernel, 1, 1, 1, 256, 1, 1, rargs, 0);
            }
        }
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
        if (!EnsureKnowledgeDistillationKernelsLoaded())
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

        IntPtr pS = studentLogits.Handle;
        IntPtr pT = teacherLogits.Handle;
        IntPtr pStats = rowStats.Handle;
        IntPtr pGradOut = gradOutput.Handle;
        IntPtr pGradStudent = gradStudentLogits.Handle;
        int r = rows;
        int c = cols;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        if (useIndex && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            if (!_kernelCache.TryGetValue("kd_full_bwd_index_f32", out IntPtr bwdIdx))
                return false;
            IntPtr pIdx = trueTargetIndices.Handle;
            void** args = stackalloc void*[13];
            args[0] = &pS;
            args[1] = &pT;
            args[2] = &pIdx;
            args[3] = &pStats;
            args[4] = &pGradOut;
            args[5] = &pGradStudent;
            args[6] = &r;
            args[7] = &c;
            args[8] = &temp;
            args[9] = &invTemp;
            args[10] = &effAlpha;
            args[11] = &softWeight;
            args[12] = &addFlag;

            using (PushContext())
            {
                lock (GpuDispatchLock)
                {
                    LaunchKernel3D(bwdIdx, gridX, 1, 1, 256, 1, 1, args, 0);
                }
            }
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        if (!_kernelCache.TryGetValue("kd_full_bwd_dense_f32", out IntPtr bwdDense))
            return false;

        IntPtr pDense = hasLabels && trueTargets is not null ? trueTargets.Handle : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[14];
        dargs[0] = &pS;
        dargs[1] = &pT;
        dargs[2] = &pDense;
        dargs[3] = &pStats;
        dargs[4] = &pGradOut;
        dargs[5] = &pGradStudent;
        dargs[6] = &r;
        dargs[7] = &c;
        dargs[8] = &temp;
        dargs[9] = &invTemp;
        dargs[10] = &effAlpha;
        dargs[11] = &softWeight;
        dargs[12] = &hl;
        dargs[13] = &addFlag;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(bwdDense, gridX, 1, 1, 256, 1, 1, dargs, 0);
            }
        }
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
        if (!EnsureKnowledgeDistillationKernelsLoaded()
            || !_kernelCache.TryGetValue("kd_reduce_loss_strided_f32", out IntPtr reduceKernel))
        {
            return false;
        }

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

        IntPtr pS = studentLogits.Handle;
        IntPtr pQ = teacherTopProbs.Handle;
        IntPtr pTopIdx = teacherTopIndices.Handle;
        IntPtr pStats = rowStats.Handle;
        IntPtr pLoss = lossOut.Handle;
        int r = rows;
        int c = cols;
        int kk = k;
        int stride = 6;
        int slot = 5;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        if (useIndex && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            if (!_kernelCache.TryGetValue("kd_sparse_fwd_index_f32", out IntPtr fwdIdx))
                return false;
            IntPtr pTgtIdx = trueTargetIndices.Handle;
            void** args = stackalloc void*[12];
            args[0] = &pS;
            args[1] = &pQ;
            args[2] = &pTopIdx;
            args[3] = &pTgtIdx;
            args[4] = &pStats;
            args[5] = &r;
            args[6] = &c;
            args[7] = &kk;
            args[8] = &invTemp;
            args[9] = &tempSq;
            args[10] = &effAlpha;
            args[11] = &softWeight;

            using (PushContext())
            {
                lock (GpuDispatchLock)
                {
                    LaunchKernel3D(fwdIdx, gridX, 1, 1, 256, 1, 1, args, 0);
                    void** rargs = stackalloc void*[5];
                    rargs[0] = &pStats;
                    rargs[1] = &pLoss;
                    rargs[2] = &r;
                    rargs[3] = &stride;
                    rargs[4] = &slot;
                    LaunchKernel3D(reduceKernel, 1, 1, 1, 256, 1, 1, rargs, 0);
                }
            }
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        if (!_kernelCache.TryGetValue("kd_sparse_fwd_dense_f32", out IntPtr fwdDense))
            return false;

        IntPtr pDense = hasLabels && trueTargets is not null ? trueTargets.Handle : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[13];
        dargs[0] = &pS;
        dargs[1] = &pQ;
        dargs[2] = &pTopIdx;
        dargs[3] = &pDense;
        dargs[4] = &pStats;
        dargs[5] = &r;
        dargs[6] = &c;
        dargs[7] = &kk;
        dargs[8] = &invTemp;
        dargs[9] = &tempSq;
        dargs[10] = &effAlpha;
        dargs[11] = &softWeight;
        dargs[12] = &hl;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(fwdDense, gridX, 1, 1, 256, 1, 1, dargs, 0);
                void** rargs = stackalloc void*[5];
                rargs[0] = &pStats;
                rargs[1] = &pLoss;
                rargs[2] = &r;
                rargs[3] = &stride;
                rargs[4] = &slot;
                LaunchKernel3D(reduceKernel, 1, 1, 1, 256, 1, 1, rargs, 0);
            }
        }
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
        if (!EnsureKnowledgeDistillationKernelsLoaded())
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

        IntPtr pS = studentLogits.Handle;
        IntPtr pQ = teacherTopProbs.Handle;
        IntPtr pTopIdx = teacherTopIndices.Handle;
        IntPtr pStats = rowStats.Handle;
        IntPtr pGradOut = gradOutput.Handle;
        IntPtr pGradStudent = gradStudentLogits.Handle;
        int r = rows;
        int c = cols;
        int kk = k;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        if (useIndex && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            if (!_kernelCache.TryGetValue("kd_sparse_bwd_index_f32", out IntPtr bwdIdx))
                return false;
            IntPtr pTgtIdx = trueTargetIndices.Handle;
            void** args = stackalloc void*[15];
            args[0] = &pS;
            args[1] = &pQ;
            args[2] = &pTopIdx;
            args[3] = &pTgtIdx;
            args[4] = &pStats;
            args[5] = &pGradOut;
            args[6] = &pGradStudent;
            args[7] = &r;
            args[8] = &c;
            args[9] = &kk;
            args[10] = &temp;
            args[11] = &invTemp;
            args[12] = &effAlpha;
            args[13] = &softWeight;
            args[14] = &addFlag;

            using (PushContext())
            {
                lock (GpuDispatchLock)
                {
                    LaunchKernel3D(bwdIdx, gridX, 1, 1, 256, 1, 1, args, 0);
                }
            }
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        if (!_kernelCache.TryGetValue("kd_sparse_bwd_dense_f32", out IntPtr bwdDense))
            return false;

        IntPtr pDense = hasLabels && trueTargets is not null ? trueTargets.Handle : pS;
        int hl = hasLabels ? 1 : 0;
        void** dargs = stackalloc void*[16];
        dargs[0] = &pS;
        dargs[1] = &pQ;
        dargs[2] = &pTopIdx;
        dargs[3] = &pDense;
        dargs[4] = &pStats;
        dargs[5] = &pGradOut;
        dargs[6] = &pGradStudent;
        dargs[7] = &r;
        dargs[8] = &c;
        dargs[9] = &kk;
        dargs[10] = &temp;
        dargs[11] = &invTemp;
        dargs[12] = &effAlpha;
        dargs[13] = &softWeight;
        dargs[14] = &hl;
        dargs[15] = &addFlag;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(bwdDense, gridX, 1, 1, 256, 1, 1, dargs, 0);
            }
        }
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
        if (!EnsureKnowledgeDistillationKernelsLoaded()
            || !_kernelCache.TryGetValue("kd_temp_softmax_topk_f32", out IntPtr kernel))
        {
            return false;
        }

        GpuBufferCapacity.Require(logits, (long)rows * cols, nameof(logits));
        GpuBufferCapacity.Require(topProbs, (long)rows * k, nameof(topProbs));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));

        IntPtr pLogits = logits.Handle;
        IntPtr pProbs = topProbs.Handle;
        IntPtr pIndices = topIndices.Handle;
        int r = rows;
        int c = cols;
        int kk = k;
        float invTemp = 1f / temperature;
        uint gridX = ComputeCudaKdRowBlocks(rows);

        void** args = stackalloc void*[7];
        args[0] = &pLogits;
        args[1] = &pProbs;
        args[2] = &pIndices;
        args[3] = &r;
        args[4] = &c;
        args[5] = &kk;
        args[6] = &invTemp;

        using (PushContext())
        {
            lock (GpuDispatchLock)
            {
                LaunchKernel3D(kernel, gridX, 1, 1, 256, 1, 1, args, 0);
            }
        }
        return true;
    }
}
