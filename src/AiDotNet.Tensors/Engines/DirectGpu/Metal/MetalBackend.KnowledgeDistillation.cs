// Copyright (c) CrowdTrainer LLC. All rights reserved.

using System;
using static AiDotNet.Tensors.Engines.DirectGpu.Metal.MetalNativeBindings;

namespace AiDotNet.Tensors.Engines.DirectGpu.Metal;

public sealed partial class MetalBackend : IKnowledgeDistillationBackend, ISparseDistillationTeacherGradientBackend
{
    bool IKnowledgeDistillationBackend.AccumulatesComponentsInForward => true;

    private const string KnowledgeDistillationLibraryName = "KnowledgeDistillationKernels";

    internal static readonly string[] KnowledgeDistillationMetalKernelNames =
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

    internal static readonly string MslKnowledgeDistillationSource = DistillationLossComponents.CKernelDefines + @"#include <metal_stdlib>
using namespace metal;

inline bool aidn_kd_isnan(float v)
{
    uint bits = as_type<uint>(v);
    return ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
}

inline bool aidn_kd_isneginf(float v)
{
    return as_type<uint>(v) == 0xff800000u;
}

inline bool aidn_kd_nonfinite(float v)
{
    return (as_type<uint>(v) & 0x7f800000u) == 0x7f800000u;
}

inline float aidn_kd_max(float a, float b)
{
    if (aidn_kd_isnan(a)) return a;
    if (aidn_kd_isnan(b)) return b;
    return (b > a) ? b : a;
}

inline float aidn_kd_tg_reduce_sum(float val, threadgroup float* sdata, uint tid, uint blockSize)
{
    sdata[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = blockSize >> 1u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] += sdata[tid + st];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = sdata[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float aidn_kd_tg_reduce_max(float val, threadgroup float* sdata, uint tid, uint blockSize)
{
    sdata[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = blockSize >> 1u; st > 0u; st >>= 1u)
    {
        if (tid < st) sdata[tid] = aidn_kd_max(sdata[tid], sdata[tid + st]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float res = sdata[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline bool aidn_kd_topk_before(float va, int ia, float vb, int ib)
{
    if (ia < 0) return false;
    if (ib < 0) return true;
    bool na = aidn_kd_isnan(va);
    bool nb = aidn_kd_isnan(vb);
    if (na != nb) return na;
    if (!na)
    {
        if (va > vb) return true;
        if (va < vb) return false;
    }
    return ia < ib;
}

kernel void kd_reduce_loss_strided_f32(
    device const float* row_stats [[buffer(0)]],
    device float* loss_out [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& stride [[buffer(3)]],
    constant uint& slot [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    if (rows == 0u) return;
    float localSum = 0.0f;
    for (uint r = tid; r < rows; r += blockSize)
    {
        ulong idx = ulong(r) * ulong(stride) + ulong(slot);
        localSum += row_stats[idx];
    }
    float total = aidn_kd_tg_reduce_sum(localSum, sdata, tid, blockSize);
    if (tid == 0u)
    {
        loss_out[0] = total / float(rows);
    }
}

kernel void kd_accumulate_components_f32(
    device const float* row_stats [[buffer(0)]],
    device float* accumulator [[buffer(1)]],
    constant uint& rows [[buffer(2)]],
    constant uint& comp_offset [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    threadgroup uint counts[256];
    for (uint slot = 0u; slot < KD_COUNT; ++slot)
    {
        if (slot == KD_ROWS || slot == KD_LABELED_ROWS)
        {
            uint count = 0u;
            for (uint r = tid; r < rows; r += blockSize)
                count += uint(row_stats[ulong(comp_offset) + ulong(r) * KD_COUNT + slot]);
            counts[tid] = count;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint stride = blockSize / 2u; stride > 0u; stride >>= 1u)
            {
                if (tid < stride) counts[tid] += counts[tid + stride];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0u)
            {
                uint n = counts[0];
                accumulator[slot] = n > KD_MAX_EXACT_COUNT || accumulator[slot] > float(KD_MAX_EXACT_COUNT - n)
                    ? as_type<float>(0x7fc00000u) : accumulator[slot] + float(n);
            }
        }
        else
        {
            float localSum = 0.0f;
            for (uint r = tid; r < rows; r += blockSize)
                localSum += row_stats[ulong(comp_offset) + ulong(r) * KD_COUNT + slot];
            float total = aidn_kd_tg_reduce_sum(localSum, sdata, tid, blockSize);
            if (tid == 0u) accumulator[slot] += total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kd_full_fwd_dense_f32(
    device const float* student_logits [[buffer(0)]],
    device const float* teacher_logits [[buffer(1)]],
    device const float* dense_targets [[buffer(2)]],
    device float* row_stats [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant float& inv_temp [[buffer(6)]],
    constant float& temp_sq [[buffer(7)]],
    constant float& alpha [[buffer(8)]],
    constant float& soft_weight [[buffer(9)]],
    constant uint& has_labels [[buffer(10)]],
    constant uint& comp_offset [[buffer(11)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint numGroups [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    if (rows == 0u || cols == 0u) return;
    float negInf = as_type<float>(0xff800000u);
    float qnan = as_type<float>(0x7fc00000u);

    for (uint row = groupIdx; row < rows; row += numGroups)
    {
        ulong baseIdx = ulong(row) * ulong(cols);
        ulong st = ulong(row) * 6ul;
        float lmaxS = negInf;
        float lmaxT = negInf;
        for (uint c = tid; c < cols; c += blockSize)
        {
            ulong off = baseIdx + ulong(c);
            lmaxS = aidn_kd_max(lmaxS, student_logits[off]);
            lmaxT = aidn_kd_max(lmaxT, teacher_logits[off]);
        }
        float maxS = aidn_kd_tg_reduce_max(lmaxS, sdata, tid, blockSize);
        float maxT = aidn_kd_tg_reduce_max(lmaxT, sdata, tid, blockSize);

        if (aidn_kd_nonfinite(maxS) || aidn_kd_nonfinite(maxT))
        {
            if (tid == 0u)
            {
                for (uint sIdx = 0u; sIdx < 6u; ++sIdx) row_stats[st + ulong(sIdx)] = qnan;
                if (comp_offset > 0u)
                {
                    ulong cb = ulong(comp_offset) + ulong(row) * KD_COUNT;
                    for (uint cIdx = 0u; cIdx < KD_ROWS; ++cIdx) row_stats[cb + ulong(cIdx)] = qnan;
                    row_stats[cb + KD_HARD_CE] = (has_labels != 0u) ? qnan : 0.0f;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0u) ? 1.0f : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        float lsumST = 0.0f;
        float lsumTT = 0.0f;
        float lsumS1 = 0.0f;
        for (uint c = tid; c < cols; c += blockSize)
        {
            ulong off = baseIdx + ulong(c);
            float zs = student_logits[off];
            lsumST += exp((zs - maxS) * inv_temp);
            lsumTT += exp((teacher_logits[off] - maxT) * inv_temp);
            if (has_labels != 0u) lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_tg_reduce_sum(lsumST, sdata, tid, blockSize));
        float logSumTT = log(aidn_kd_tg_reduce_sum(lsumTT, sdata, tid, blockSize));
        float logSumS1 = (has_labels != 0u) ? log(aidn_kd_tg_reduce_sum(lsumS1, sdata, tid, blockSize)) : 0.0f;

        float lkl = 0.0f;
        float lent = 0.0f;
        float lagree = 0.0f;
        float lhard = 0.0f;
        for (uint c = tid; c < cols; c += blockSize)
        {
            ulong off = baseIdx + ulong(c);
            float zs = student_logits[off];
            float u = (teacher_logits[off] - maxT) * inv_temp - logSumTT;
            float pT = exp(u);
            if (comp_offset > 0u)
            {
                if (pT > 0.0f) lent -= pT * u;
                if (student_logits[off] == maxS && teacher_logits[off] == maxT) lagree = 1.0f;
            }
            if (pT > 0.0f)
            {
                float v = (zs - maxS) * inv_temp - logSumST;
                lkl += pT * (u - v);
            }
            if (has_labels != 0u)
            {
                float tv = dense_targets[off];
                if (aidn_kd_isnan(tv) || tv > 0.0f || tv < 0.0f)
                {
                    lhard -= tv * ((zs - maxS) - logSumS1);
                }
            }
        }
        float klRow = aidn_kd_tg_reduce_sum(lkl, sdata, tid, blockSize);
        float entRow = 0.0f;
        float agreeRow = 0.0f;
        if (comp_offset > 0u)
        {
            entRow = aidn_kd_tg_reduce_sum(lent, sdata, tid, blockSize);
            agreeRow = aidn_kd_tg_reduce_max(lagree, sdata, tid, blockSize);
        }
        float hardRow = (has_labels != 0u) ? aidn_kd_tg_reduce_sum(lhard, sdata, tid, blockSize) : 0.0f;
        if (tid == 0u)
        {
            row_stats[st] = maxS;
            row_stats[st + 1ul] = logSumST;
            row_stats[st + 2ul] = maxT;
            row_stats[st + 3ul] = logSumTT;
            row_stats[st + 4ul] = logSumS1;
            row_stats[st + 5ul] = soft_weight * (klRow * temp_sq) + alpha * hardRow;
            if (comp_offset > 0u)
            {
                ulong cb = ulong(comp_offset) + ulong(row) * KD_COUNT;
                row_stats[cb + KD_SOFT_KL] = klRow * temp_sq;
                row_stats[cb + KD_HARD_CE] = (has_labels != 0u) ? hardRow : 0.0f;
                row_stats[cb + KD_ENTROPY] = entRow;
                row_stats[cb + KD_AGREEMENT] = agreeRow;
                row_stats[cb + KD_ROWS] = 1.0f;
                row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0u) ? 1.0f : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kd_full_fwd_index_f32(
    device const float* student_logits [[buffer(0)]],
    device const float* teacher_logits [[buffer(1)]],
    device const int* target_indices [[buffer(2)]],
    device float* row_stats [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    constant uint& cols [[buffer(5)]],
    constant float& inv_temp [[buffer(6)]],
    constant float& temp_sq [[buffer(7)]],
    constant float& alpha [[buffer(8)]],
    constant float& soft_weight [[buffer(9)]],
    constant uint& comp_offset [[buffer(10)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint numGroups [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    if (rows == 0u || cols == 0u) return;
    float negInf = as_type<float>(0xff800000u);
    float qnan = as_type<float>(0x7fc00000u);

    for (uint row = groupIdx; row < rows; row += numGroups)
    {
        ulong baseIdx = ulong(row) * ulong(cols);
        ulong st = ulong(row) * 6ul;
        float lmaxS = negInf;
        float lmaxT = negInf;
        for (uint c = tid; c < cols; c += blockSize)
        {
            ulong off = baseIdx + ulong(c);
            lmaxS = aidn_kd_max(lmaxS, student_logits[off]);
            lmaxT = aidn_kd_max(lmaxT, teacher_logits[off]);
        }
        float maxS = aidn_kd_tg_reduce_max(lmaxS, sdata, tid, blockSize);
        float maxT = aidn_kd_tg_reduce_max(lmaxT, sdata, tid, blockSize);

        if (aidn_kd_nonfinite(maxS) || aidn_kd_nonfinite(maxT))
        {
            if (tid == 0u)
            {
                for (uint sIdx = 0u; sIdx < 6u; ++sIdx) row_stats[st + ulong(sIdx)] = qnan;
                if (comp_offset > 0u)
                {
                    ulong cb = ulong(comp_offset) + ulong(row) * KD_COUNT;
                    for (uint cIdx = 0u; cIdx < KD_ROWS; ++cIdx) row_stats[cb + ulong(cIdx)] = qnan;
                    row_stats[cb + KD_HARD_CE] = (uint(target_indices[row]) < cols) ? qnan : 0.0f;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (uint(target_indices[row]) < cols) ? 1.0f : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        float lsumST = 0.0f;
        float lsumTT = 0.0f;
        float lsumS1 = 0.0f;
        for (uint c = tid; c < cols; c += blockSize)
        {
            ulong off = baseIdx + ulong(c);
            float zs = student_logits[off];
            lsumST += exp((zs - maxS) * inv_temp);
            lsumTT += exp((teacher_logits[off] - maxT) * inv_temp);
            lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_tg_reduce_sum(lsumST, sdata, tid, blockSize));
        float logSumTT = log(aidn_kd_tg_reduce_sum(lsumTT, sdata, tid, blockSize));
        float logSumS1 = log(aidn_kd_tg_reduce_sum(lsumS1, sdata, tid, blockSize));

        float lkl = 0.0f;
        float lent = 0.0f;
        float lagree = 0.0f;
        for (uint c = tid; c < cols; c += blockSize)
        {
            ulong off = baseIdx + ulong(c);
            float u = (teacher_logits[off] - maxT) * inv_temp - logSumTT;
            float pT = exp(u);
            if (comp_offset > 0u)
            {
                if (pT > 0.0f) lent -= pT * u;
                if (student_logits[off] == maxS && teacher_logits[off] == maxT) lagree = 1.0f;
            }
            if (pT > 0.0f)
            {
                float v = (student_logits[off] - maxS) * inv_temp - logSumST;
                lkl += pT * (u - v);
            }
        }
        float klRow = aidn_kd_tg_reduce_sum(lkl, sdata, tid, blockSize);
        float entRow = 0.0f;
        float agreeRow = 0.0f;
        if (comp_offset > 0u)
        {
            entRow = aidn_kd_tg_reduce_sum(lent, sdata, tid, blockSize);
            agreeRow = aidn_kd_tg_reduce_max(lagree, sdata, tid, blockSize);
        }
        if (tid == 0u)
        {
            int y = target_indices[row];
            float hardRow = (y >= 0 && uint(y) < cols)
                ? -((student_logits[baseIdx + ulong(uint(y))] - maxS) - logSumS1)
                : 0.0f;
            row_stats[st] = maxS;
            row_stats[st + 1ul] = logSumST;
            row_stats[st + 2ul] = maxT;
            row_stats[st + 3ul] = logSumTT;
            row_stats[st + 4ul] = logSumS1;
            row_stats[st + 5ul] = soft_weight * (klRow * temp_sq) + alpha * hardRow;
            if (comp_offset > 0u)
            {
                ulong cb = ulong(comp_offset) + ulong(row) * KD_COUNT;
                row_stats[cb + KD_SOFT_KL] = klRow * temp_sq;
                row_stats[cb + KD_HARD_CE] = hardRow;
                row_stats[cb + KD_ENTROPY] = entRow;
                row_stats[cb + KD_AGREEMENT] = agreeRow;
                row_stats[cb + KD_ROWS] = 1.0f;
                row_stats[cb + KD_LABELED_ROWS] = (uint(target_indices[row]) < cols) ? 1.0f : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kd_full_bwd_dense_f32(
    device const float* student_logits [[buffer(0)]],
    device const float* teacher_logits [[buffer(1)]],
    device const float* dense_targets [[buffer(2)]],
    device const float* row_stats [[buffer(3)]],
    device const float* grad_out [[buffer(4)]],
    device float* grad_student [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    constant uint& cols [[buffer(7)]],
    constant float& temp [[buffer(8)]],
    constant float& inv_temp [[buffer(9)]],
    constant float& alpha [[buffer(10)]],
    constant float& soft_weight [[buffer(11)]],
    constant uint& has_labels [[buffer(12)]],
    constant uint& add_flag [[buffer(13)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint numGroups [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    if (rows == 0u || cols == 0u) return;
    float upstream = grad_out[0] / float(rows);
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = as_type<float>(0x7fc00000u);

    for (uint row = groupIdx; row < rows; row += numGroups)
    {
        ulong baseIdx = ulong(row) * ulong(cols);
        ulong st = ulong(row) * 6ul;
        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ul];
        float maxT = row_stats[st + 2ul];
        float logSumTT = row_stats[st + 3ul];
        float logSumS1 = row_stats[st + 4ul];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(maxT) || aidn_kd_isnan(upstream))
        {
            for (uint c = tid; c < cols; c += blockSize)
            {
                grad_student[baseIdx + ulong(c)] = qnan;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        float rowTargetSum = 0.0f;
        if (has_labels != 0u)
        {
            float lts = 0.0f;
            for (uint c = tid; c < cols; c += blockSize) lts += dense_targets[baseIdx + ulong(c)];
            rowTargetSum = aidn_kd_tg_reduce_sum(lts, sdata, tid, blockSize);
        }

        for (uint c = tid; c < cols; c += blockSize)
        {
            ulong off = baseIdx + ulong(c);
            float zs = student_logits[off];
            float pST = exp((zs - maxS) * inv_temp - logSumST);
            float pTT = exp((teacher_logits[off] - maxT) * inv_temp - logSumTT);
            float g = softScale * (pST - pTT);
            if (has_labels != 0u)
            {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[off]);
            }
            if (add_flag != 0u) grad_student[off] += g;
            else grad_student[off] = g;
        }
    }
}

kernel void kd_full_bwd_index_f32(
    device const float* student_logits [[buffer(0)]],
    device const float* teacher_logits [[buffer(1)]],
    device const int* target_indices [[buffer(2)]],
    device const float* row_stats [[buffer(3)]],
    device const float* grad_out [[buffer(4)]],
    device float* grad_student [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    constant uint& cols [[buffer(7)]],
    constant float& temp [[buffer(8)]],
    constant float& inv_temp [[buffer(9)]],
    constant float& alpha [[buffer(10)]],
    constant float& soft_weight [[buffer(11)]],
    constant uint& add_flag [[buffer(12)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint numGroups [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    if (rows == 0u || cols == 0u) return;
    float upstream = grad_out[0] / float(rows);
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = as_type<float>(0x7fc00000u);

    for (uint row = groupIdx; row < rows; row += numGroups)
    {
        ulong baseIdx = ulong(row) * ulong(cols);
        ulong st = ulong(row) * 6ul;
        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ul];
        float maxT = row_stats[st + 2ul];
        float logSumTT = row_stats[st + 3ul];
        float logSumS1 = row_stats[st + 4ul];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(maxT) || aidn_kd_isnan(upstream))
        {
            for (uint c = tid; c < cols; c += blockSize)
            {
                grad_student[baseIdx + ulong(c)] = qnan;
            }
            continue;
        }

        int y = target_indices[row];
        bool valid = (y >= 0 && uint(y) < cols);
        uint yu = valid ? uint(y) : 0u;

        for (uint c = tid; c < cols; c += blockSize)
        {
            ulong off = baseIdx + ulong(c);
            float zs = student_logits[off];
            float pST = exp((zs - maxS) * inv_temp - logSumST);
            float pTT = exp((teacher_logits[off] - maxT) * inv_temp - logSumTT);
            float g = softScale * (pST - pTT);
            if (valid)
            {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (pS1 - ((c == yu) ? 1.0f : 0.0f));
            }
            if (add_flag != 0u) grad_student[off] += g;
            else grad_student[off] = g;
        }
    }
}

kernel void kd_sparse_fwd_dense_f32(
    device const float* student_logits [[buffer(0)]],
    device const float* top_probs [[buffer(1)]],
    device const int* top_indices [[buffer(2)]],
    device const float* dense_targets [[buffer(3)]],
    device float* row_stats [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    constant uint& k [[buffer(7)]],
    constant float& inv_temp [[buffer(8)]],
    constant float& temp_sq [[buffer(9)]],
    constant float& alpha [[buffer(10)]],
    constant float& soft_weight [[buffer(11)]],
    constant uint& has_labels [[buffer(12)]],
    constant uint& comp_offset [[buffer(13)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint numGroups [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    threadgroup int s_topIdx[256];
    threadgroup float s_topProb[256];
    threadgroup uint s_bloom[64];

    if (rows == 0u || cols == 0u || k == 0u) return;
    float negInf = as_type<float>(0xff800000u);
    float qnan = as_type<float>(0x7fc00000u);

    for (uint row = groupIdx; row < rows; row += numGroups)
    {
        ulong baseIdx = ulong(row) * ulong(cols);
        ulong kBase = ulong(row) * ulong(k);
        ulong st = ulong(row) * 8ul;

        for (uint j = tid; j < k; j += blockSize)
        {
            s_topIdx[j] = top_indices[kBase + ulong(j)];
            s_topProb[j] = top_probs[kBase + ulong(j)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float lmaxS = negInf;
        for (uint c = tid; c < cols; c += blockSize)
        {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + ulong(c)]);
        }
        float maxS = aidn_kd_tg_reduce_max(lmaxS, sdata, tid, blockSize);

        if (aidn_kd_nonfinite(maxS))
        {
            if (tid == 0u)
            {
                for (uint sIdx = 0u; sIdx < 8u; ++sIdx) row_stats[st + ulong(sIdx)] = qnan;
                if (comp_offset > 0u)
                {
                    ulong cb = ulong(comp_offset) + ulong(row) * KD_COUNT;
                    for (uint cIdx = 0u; cIdx < KD_ROWS; ++cIdx) row_stats[cb + ulong(cIdx)] = qnan;
                    row_stats[cb + KD_HARD_CE] = (has_labels != 0u) ? qnan : 0.0f;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0u) ? 1.0f : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (uint c = tid; c < cols; c += blockSize)
        {
            float zs = student_logits[baseIdx + ulong(c)];
            lsumST += exp((zs - maxS) * inv_temp);
            if (has_labels != 0u) lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_tg_reduce_sum(lsumST, sdata, tid, blockSize));
        float logSumS1 = (has_labels != 0u) ? log(aidn_kd_tg_reduce_sum(lsumS1, sdata, tid, blockSize)) : 0.0f;

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        float lent = 0.0f;
        for (uint j = tid; j < k; j += blockSize)
        {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            if (idx >= 0 && uint(idx) < cols)
            {
                bool isFirst = true;
                for (uint m = 0u; m < j; ++m)
                {
                    if (s_topIdx[m] == idx) { isFirst = false; break; }
                }
                float stuLog = (student_logits[baseIdx + ulong(uint(idx))] - maxS) * inv_temp - logSumST;
                lmT += q;
                if (isFirst) lsTop += exp(stuLog);
                if (aidn_kd_isnan(q)) { ltopKl = qnan; lent = qnan; }
                else if (q > 0.0f) ltopKl += q * (log(q) - stuLog);
                if (comp_offset > 0u && q > 0.0f) lent -= q * log(q);
            }
        }
        float mTeacher = aidn_kd_tg_reduce_sum(lmT, sdata, tid, blockSize);
        float sTop = aidn_kd_tg_reduce_sum(lsTop, sdata, tid, blockSize);
        float rowKl = aidn_kd_tg_reduce_sum(ltopKl, sdata, tid, blockSize);
        float entRow = (comp_offset > 0u) ? aidn_kd_tg_reduce_sum(lent, sdata, tid, blockSize) : 0.0f;

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols)
        {
            qTail = aidn_kd_isnan(mTeacher) ? qnan : fmax(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f)
            {
                logSTail = log(fastTail);
            }
            else
            {
                for (uint b = tid; b < 64u; b += blockSize) s_bloom[b] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u)
                {
                    for (uint j = 0u; j < k; ++j)
                    {
                        int idx = s_topIdx[j];
                        if (idx >= 0 && uint(idx) < cols)
                        {
                            uint h = (uint(idx) * 2654435761u) >> 21u;
                            s_bloom[h >> 5u] |= (1u << (h & 31u));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float lmaxTail = negInf;
                for (uint c = tid; c < cols; c += blockSize)
                {
                    uint h = (c * 2654435761u) >> 21u;
                    bool isTop = false;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u)
                    {
                        for (uint j = 0u; j < k; ++j)
                        {
                            if (s_topIdx[j] == int(c)) { isTop = true; break; }
                        }
                    }
                    if (!isTop)
                    {
                        float l = (student_logits[baseIdx + ulong(c)] - maxS) * inv_temp - logSumST;
                        lmaxTail = aidn_kd_max(lmaxTail, l);
                    }
                }
                float maxTailLog = aidn_kd_tg_reduce_max(lmaxTail, sdata, tid, blockSize);
                if (!aidn_kd_isneginf(maxTailLog) && !aidn_kd_isnan(maxTailLog))
                {
                    float ltailSum = 0.0f;
                    for (uint c = tid; c < cols; c += blockSize)
                    {
                        uint h = (c * 2654435761u) >> 21u;
                        bool isTop = false;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u)
                        {
                            for (uint j = 0u; j < k; ++j)
                            {
                                if (s_topIdx[j] == int(c)) { isTop = true; break; }
                            }
                        }
                        if (!isTop)
                        {
                            float l = (student_logits[baseIdx + ulong(c)] - maxS) * inv_temp - logSumST;
                            ltailSum += exp(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + log(aidn_kd_tg_reduce_sum(ltailSum, sdata, tid, blockSize));
                }
                else if (aidn_kd_isnan(maxTailLog))
                {
                    logSTail = qnan;
                }
            }
            if (aidn_kd_isnan(qTail)) rowKl = qnan;
            else if (qTail > 0.0f) rowKl += qTail * (log(qTail) - logSTail);
            if (qTail > 0.0f) entRow -= qTail * log(qTail);
        }

        float hardRow = 0.0f;
        if (has_labels != 0u)
        {
            float lhard = 0.0f;
            for (uint c = tid; c < cols; c += blockSize)
            {
                ulong off = baseIdx + ulong(c);
                float tv = dense_targets[off];
                if (aidn_kd_isnan(tv) || tv > 0.0f || tv < 0.0f)
                {
                    lhard -= tv * ((student_logits[off] - maxS) - logSumS1);
                }
            }
            hardRow = aidn_kd_tg_reduce_sum(lhard, sdata, tid, blockSize);
        }

        if (tid == 0u)
        {
            row_stats[st] = maxS;
            row_stats[st + 1ul] = logSumST;
            row_stats[st + 2ul] = logSumS1;
            row_stats[st + 3ul] = mTeacher;
            row_stats[st + 4ul] = qTail;
            row_stats[st + 5ul] = logSTail;
            row_stats[st + 6ul] = soft_weight * (rowKl * temp_sq) + alpha * hardRow;
            row_stats[st + 7ul] = 0.0f;
            if (comp_offset > 0u)
            {
                int topIdx = -1;
                float topQ = 0.0f;
                for (uint j = 0u; j < k; ++j)
                {
                    int idx = s_topIdx[j];
                    float q = s_topProb[j];
                    if (idx >= 0 && uint(idx) < cols && (topIdx < 0 || q > topQ)) { topIdx = idx; topQ = q; }
                }
                float agreeRow = (topIdx >= 0 && student_logits[baseIdx + ulong(topIdx)] == maxS) ? 1.0f : 0.0f;
                if (comp_offset > 0u)
                {
                    ulong cb = ulong(comp_offset) + ulong(row) * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = rowKl * temp_sq;
                    row_stats[cb + KD_HARD_CE] = (has_labels != 0u) ? hardRow : 0.0f;
                    row_stats[cb + KD_ENTROPY] = entRow;
                    row_stats[cb + KD_AGREEMENT] = agreeRow;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (has_labels != 0u) ? 1.0f : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kd_sparse_fwd_index_f32(
    device const float* student_logits [[buffer(0)]],
    device const float* top_probs [[buffer(1)]],
    device const int* top_indices [[buffer(2)]],
    device const int* target_indices [[buffer(3)]],
    device float* row_stats [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    constant uint& cols [[buffer(6)]],
    constant uint& k [[buffer(7)]],
    constant float& inv_temp [[buffer(8)]],
    constant float& temp_sq [[buffer(9)]],
    constant float& alpha [[buffer(10)]],
    constant float& soft_weight [[buffer(11)]],
    constant uint& comp_offset [[buffer(12)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint numGroups [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    threadgroup int s_topIdx[256];
    threadgroup float s_topProb[256];
    threadgroup uint s_bloom[64];

    if (rows == 0u || cols == 0u || k == 0u) return;
    float negInf = as_type<float>(0xff800000u);
    float qnan = as_type<float>(0x7fc00000u);

    for (uint row = groupIdx; row < rows; row += numGroups)
    {
        ulong baseIdx = ulong(row) * ulong(cols);
        ulong kBase = ulong(row) * ulong(k);
        ulong st = ulong(row) * 8ul;

        for (uint j = tid; j < k; j += blockSize)
        {
            s_topIdx[j] = top_indices[kBase + ulong(j)];
            s_topProb[j] = top_probs[kBase + ulong(j)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float lmaxS = negInf;
        for (uint c = tid; c < cols; c += blockSize)
        {
            lmaxS = aidn_kd_max(lmaxS, student_logits[baseIdx + ulong(c)]);
        }
        float maxS = aidn_kd_tg_reduce_max(lmaxS, sdata, tid, blockSize);

        if (aidn_kd_nonfinite(maxS))
        {
            if (tid == 0u)
            {
                for (uint sIdx = 0u; sIdx < 8u; ++sIdx) row_stats[st + ulong(sIdx)] = qnan;
                if (comp_offset > 0u)
                {
                    ulong cb = ulong(comp_offset) + ulong(row) * KD_COUNT;
                    for (uint cIdx = 0u; cIdx < KD_ROWS; ++cIdx) row_stats[cb + ulong(cIdx)] = qnan;
                    row_stats[cb + KD_HARD_CE] = (uint(target_indices[row]) < cols) ? qnan : 0.0f;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (uint(target_indices[row]) < cols) ? 1.0f : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        float lsumST = 0.0f;
        float lsumS1 = 0.0f;
        for (uint c = tid; c < cols; c += blockSize)
        {
            float zs = student_logits[baseIdx + ulong(c)];
            lsumST += exp((zs - maxS) * inv_temp);
            lsumS1 += exp(zs - maxS);
        }
        float logSumST = log(aidn_kd_tg_reduce_sum(lsumST, sdata, tid, blockSize));
        float logSumS1 = log(aidn_kd_tg_reduce_sum(lsumS1, sdata, tid, blockSize));

        float lmT = 0.0f;
        float lsTop = 0.0f;
        float ltopKl = 0.0f;
        float lent = 0.0f;
        for (uint j = tid; j < k; j += blockSize)
        {
            int idx = s_topIdx[j];
            float q = s_topProb[j];
            if (idx >= 0 && uint(idx) < cols)
            {
                bool isFirst = true;
                for (uint m = 0u; m < j; ++m)
                {
                    if (s_topIdx[m] == idx) { isFirst = false; break; }
                }
                float stuLog = (student_logits[baseIdx + ulong(uint(idx))] - maxS) * inv_temp - logSumST;
                lmT += q;
                if (isFirst) lsTop += exp(stuLog);
                if (aidn_kd_isnan(q)) { ltopKl = qnan; lent = qnan; }
                else if (q > 0.0f) ltopKl += q * (log(q) - stuLog);
                if (comp_offset > 0u && q > 0.0f) lent -= q * log(q);
            }
        }
        float mTeacher = aidn_kd_tg_reduce_sum(lmT, sdata, tid, blockSize);
        float sTop = aidn_kd_tg_reduce_sum(lsTop, sdata, tid, blockSize);
        float rowKl = aidn_kd_tg_reduce_sum(ltopKl, sdata, tid, blockSize);
        float entRow = (comp_offset > 0u) ? aidn_kd_tg_reduce_sum(lent, sdata, tid, blockSize) : 0.0f;

        float qTail = 0.0f;
        float logSTail = negInf;
        if (k < cols)
        {
            qTail = aidn_kd_isnan(mTeacher) ? qnan : fmax(0.0f, 1.0f - mTeacher);
            float fastTail = 1.0f - sTop;
            if (fastTail > 1e-2f)
            {
                logSTail = log(fastTail);
            }
            else
            {
                for (uint b = tid; b < 64u; b += blockSize) s_bloom[b] = 0u;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u)
                {
                    for (uint j = 0u; j < k; ++j)
                    {
                        int idx = s_topIdx[j];
                        if (idx >= 0 && uint(idx) < cols)
                        {
                            uint h = (uint(idx) * 2654435761u) >> 21u;
                            s_bloom[h >> 5u] |= (1u << (h & 31u));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                float lmaxTail = negInf;
                for (uint c = tid; c < cols; c += blockSize)
                {
                    uint h = (c * 2654435761u) >> 21u;
                    bool isTop = false;
                    if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u)
                    {
                        for (uint j = 0u; j < k; ++j)
                        {
                            if (s_topIdx[j] == int(c)) { isTop = true; break; }
                        }
                    }
                    if (!isTop)
                    {
                        float l = (student_logits[baseIdx + ulong(c)] - maxS) * inv_temp - logSumST;
                        lmaxTail = aidn_kd_max(lmaxTail, l);
                    }
                }
                float maxTailLog = aidn_kd_tg_reduce_max(lmaxTail, sdata, tid, blockSize);
                if (!aidn_kd_isneginf(maxTailLog) && !aidn_kd_isnan(maxTailLog))
                {
                    float ltailSum = 0.0f;
                    for (uint c = tid; c < cols; c += blockSize)
                    {
                        uint h = (c * 2654435761u) >> 21u;
                        bool isTop = false;
                        if ((s_bloom[h >> 5u] & (1u << (h & 31u))) != 0u)
                        {
                            for (uint j = 0u; j < k; ++j)
                            {
                                if (s_topIdx[j] == int(c)) { isTop = true; break; }
                            }
                        }
                        if (!isTop)
                        {
                            float l = (student_logits[baseIdx + ulong(c)] - maxS) * inv_temp - logSumST;
                            ltailSum += exp(l - maxTailLog);
                        }
                    }
                    logSTail = maxTailLog + log(aidn_kd_tg_reduce_sum(ltailSum, sdata, tid, blockSize));
                }
                else if (aidn_kd_isnan(maxTailLog))
                {
                    logSTail = qnan;
                }
            }
            if (aidn_kd_isnan(qTail)) rowKl = qnan;
            else if (qTail > 0.0f) rowKl += qTail * (log(qTail) - logSTail);
            if (qTail > 0.0f) entRow -= qTail * log(qTail);
        }

        if (tid == 0u)
        {
            int y = target_indices[row];
            float hardRow = (y >= 0 && uint(y) < cols)
                ? -((student_logits[baseIdx + ulong(uint(y))] - maxS) - logSumS1)
                : 0.0f;
            row_stats[st] = maxS;
            row_stats[st + 1ul] = logSumST;
            row_stats[st + 2ul] = logSumS1;
            row_stats[st + 3ul] = mTeacher;
            row_stats[st + 4ul] = qTail;
            row_stats[st + 5ul] = logSTail;
            row_stats[st + 6ul] = soft_weight * (rowKl * temp_sq) + alpha * hardRow;
            row_stats[st + 7ul] = 0.0f;
            if (comp_offset > 0u)
            {
                int topIdx = -1;
                float topQ = 0.0f;
                for (uint j = 0u; j < k; ++j)
                {
                    int idx = s_topIdx[j];
                    float q = s_topProb[j];
                    if (idx >= 0 && uint(idx) < cols && (topIdx < 0 || q > topQ)) { topIdx = idx; topQ = q; }
                }
                float agreeRow = (topIdx >= 0 && student_logits[baseIdx + ulong(topIdx)] == maxS) ? 1.0f : 0.0f;
                if (comp_offset > 0u)
                {
                    ulong cb = ulong(comp_offset) + ulong(row) * KD_COUNT;
                    row_stats[cb + KD_SOFT_KL] = rowKl * temp_sq;
                    row_stats[cb + KD_HARD_CE] = hardRow;
                    row_stats[cb + KD_ENTROPY] = entRow;
                    row_stats[cb + KD_AGREEMENT] = agreeRow;
                    row_stats[cb + KD_ROWS] = 1.0f;
                    row_stats[cb + KD_LABELED_ROWS] = (uint(target_indices[row]) < cols) ? 1.0f : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kd_sparse_bwd_dense_f32(
    device const float* student_logits [[buffer(0)]],
    device const float* top_probs [[buffer(1)]],
    device const int* top_indices [[buffer(2)]],
    device const float* dense_targets [[buffer(3)]],
    device const float* row_stats [[buffer(4)]],
    device const float* grad_out [[buffer(5)]],
    device float* grad_student [[buffer(6)]],
    constant uint& rows [[buffer(7)]],
    constant uint& cols [[buffer(8)]],
    constant uint& k [[buffer(9)]],
    constant float& temp [[buffer(10)]],
    constant float& inv_temp [[buffer(11)]],
    constant float& alpha [[buffer(12)]],
    constant float& soft_weight [[buffer(13)]],
    constant uint& has_labels [[buffer(14)]],
    constant uint& add_flag [[buffer(15)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint numGroups [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    threadgroup int s_topIdx[256];
    threadgroup float s_topProb[256];
    threadgroup float s_prevDst[256];

    if (rows == 0u || cols == 0u || k == 0u) return;
    float upstream = grad_out[0] / float(rows);
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = as_type<float>(0x7fc00000u);

    for (uint row = groupIdx; row < rows; row += numGroups)
    {
        ulong baseIdx = ulong(row) * ulong(cols);
        ulong kBase = ulong(row) * ulong(k);
        ulong st = ulong(row) * 8ul;

        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ul];
        float logSumS1 = row_stats[st + 2ul];
        float mTeacher = row_stats[st + 3ul];
        float qTail = row_stats[st + 4ul];
        float logSTail = row_stats[st + 5ul];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream))
        {
            for (uint c = tid; c < cols; c += blockSize)
            {
                grad_student[baseIdx + ulong(c)] = qnan;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            continue;
        }

        for (uint j = tid; j < k; j += blockSize)
        {
            int idx = top_indices[kBase + ulong(j)];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs[kBase + ulong(j)];
            s_prevDst[j] = (add_flag != 0u && idx >= 0 && uint(idx) < cols)
                ? grad_student[baseIdx + ulong(uint(idx))]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        float totalMass = (k == cols) ? mTeacher : (mTeacher + qTail);
        bool activeTail = (k < cols && qTail > 0.0f && !aidn_kd_isneginf(logSTail));

        float rowTargetSum = 0.0f;
        if (has_labels != 0u)
        {
            float lts = 0.0f;
            for (uint c = tid; c < cols; c += blockSize) lts += dense_targets[baseIdx + ulong(c)];
            rowTargetSum = aidn_kd_tg_reduce_sum(lts, sdata, tid, blockSize);
        }

        for (uint c = tid; c < cols; c += blockSize)
        {
            ulong off = baseIdx + ulong(c);
            float zs = student_logits[off];
            float l = (zs - maxS) * inv_temp - logSumST;
            float pST = exp(l);
            float tailTarget = activeTail ? (qTail * exp(fmin(l - logSTail, 2.0f))) : 0.0f;
            float g = softScale * (totalMass * pST - tailTarget);
            if (has_labels != 0u)
            {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (rowTargetSum * pS1 - dense_targets[off]);
            }
            if (add_flag != 0u) grad_student[off] += g;
            else grad_student[off] = g;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        for (uint j = tid; j < k; j += blockSize)
        {
            int ci = s_topIdx[j];
            if (ci >= 0 && uint(ci) < cols)
            {
                bool isFirst = true;
                float qSum = s_topProb[j];
                for (uint m = 0u; m < k; ++m)
                {
                    if (s_topIdx[m] == ci)
                    {
                        if (m < j) { isFirst = false; break; }
                        if (m > j) { qSum += s_topProb[m]; }
                    }
                }
                if (isFirst)
                {
                    ulong off = baseIdx + ulong(uint(ci));
                    float zs = student_logits[off];
                    float pST = exp((zs - maxS) * inv_temp - logSumST);
                    float g = softScale * (totalMass * pST - qSum);
                    if (has_labels != 0u)
                    {
                        float pS1 = exp((zs - maxS) - logSumS1);
                        g += hardScale * (rowTargetSum * pS1 - dense_targets[off]);
                    }
                    grad_student[off] = s_prevDst[j] + g;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

kernel void kd_sparse_bwd_index_f32(
    device const float* student_logits [[buffer(0)]],
    device const float* top_probs [[buffer(1)]],
    device const int* top_indices [[buffer(2)]],
    device const int* target_indices [[buffer(3)]],
    device const float* row_stats [[buffer(4)]],
    device const float* grad_out [[buffer(5)]],
    device float* grad_student [[buffer(6)]],
    constant uint& rows [[buffer(7)]],
    constant uint& cols [[buffer(8)]],
    constant uint& k [[buffer(9)]],
    constant float& temp [[buffer(10)]],
    constant float& inv_temp [[buffer(11)]],
    constant float& alpha [[buffer(12)]],
    constant float& soft_weight [[buffer(13)]],
    constant uint& add_flag [[buffer(14)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint numGroups [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup int s_topIdx[256];
    threadgroup float s_topProb[256];
    threadgroup float s_prevDst[256];

    if (rows == 0u || cols == 0u || k == 0u) return;
    float upstream = grad_out[0] / float(rows);
    float softScale = upstream * soft_weight * temp;
    float hardScale = upstream * alpha;
    float qnan = as_type<float>(0x7fc00000u);

    for (uint row = groupIdx; row < rows; row += numGroups)
    {
        ulong baseIdx = ulong(row) * ulong(cols);
        ulong kBase = ulong(row) * ulong(k);
        ulong st = ulong(row) * 8ul;

        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ul];
        float logSumS1 = row_stats[st + 2ul];
        float mTeacher = row_stats[st + 3ul];
        float qTail = row_stats[st + 4ul];
        float logSTail = row_stats[st + 5ul];

        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream))
        {
            for (uint c = tid; c < cols; c += blockSize)
            {
                grad_student[baseIdx + ulong(c)] = qnan;
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            continue;
        }

        for (uint j = tid; j < k; j += blockSize)
        {
            int idx = top_indices[kBase + ulong(j)];
            s_topIdx[j] = idx;
            s_topProb[j] = top_probs[kBase + ulong(j)];
            s_prevDst[j] = (add_flag != 0u && idx >= 0 && uint(idx) < cols)
                ? grad_student[baseIdx + ulong(uint(idx))]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        float totalMass = (k == cols) ? mTeacher : (mTeacher + qTail);
        bool activeTail = (k < cols && qTail > 0.0f && !aidn_kd_isneginf(logSTail));
        int y = target_indices[row];
        bool valid = (y >= 0 && uint(y) < cols);
        uint yu = valid ? uint(y) : 0u;

        for (uint c = tid; c < cols; c += blockSize)
        {
            ulong off = baseIdx + ulong(c);
            float zs = student_logits[off];
            float l = (zs - maxS) * inv_temp - logSumST;
            float pST = exp(l);
            float tailTarget = activeTail ? (qTail * exp(fmin(l - logSTail, 2.0f))) : 0.0f;
            float g = softScale * (totalMass * pST - tailTarget);
            if (valid)
            {
                float pS1 = exp((zs - maxS) - logSumS1);
                g += hardScale * (pS1 - ((c == yu) ? 1.0f : 0.0f));
            }
            if (add_flag != 0u) grad_student[off] += g;
            else grad_student[off] = g;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        for (uint j = tid; j < k; j += blockSize)
        {
            int ci = s_topIdx[j];
            if (ci >= 0 && uint(ci) < cols)
            {
                bool isFirst = true;
                float qSum = s_topProb[j];
                for (uint m = 0u; m < k; ++m)
                {
                    if (s_topIdx[m] == ci)
                    {
                        if (m < j) { isFirst = false; break; }
                        if (m > j) { qSum += s_topProb[m]; }
                    }
                }
                if (isFirst)
                {
                    ulong off = baseIdx + ulong(uint(ci));
                    float zs = student_logits[off];
                    float pST = exp((zs - maxS) * inv_temp - logSumST);
                    float g = softScale * (totalMass * pST - qSum);
                    if (valid)
                    {
                        float pS1 = exp((zs - maxS) - logSumS1);
                        g += hardScale * (pS1 - ((uint(ci) == yu) ? 1.0f : 0.0f));
                    }
                    grad_student[off] = s_prevDst[j] + g;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

// Gradient of the sparse Top-K + tail-bucket KL with respect to the teacher's Top-K probabilities. With the
// teacher's remainder mass q_tail = 1 - sum_j q_j, dKL/dq_j = (log q_j + 1 - log p_j) - (log q_tail + 1 - log p_tail),
// p the student's temperature softmax and p_tail its mass outside the Top-K, scaled by upstream * soft_weight * T^2.
// One thread per (row, slot); the row statistics come from the sparse forward.
kernel void kd_sparse_bwd_teacher_f32(
    device const float* student_logits [[buffer(0)]],
    device const float* top_probs [[buffer(1)]],
    device const int* top_indices [[buffer(2)]],
    device const float* row_stats [[buffer(3)]],
    device const float* grad_out [[buffer(4)]],
    device float* grad_top_probs [[buffer(5)]],
    constant uint& rows [[buffer(6)]],
    constant uint& cols [[buffer(7)]],
    constant uint& k [[buffer(8)]],
    constant float& inv_temp [[buffer(9)]],
    constant float& soft_weight_temp_sq [[buffer(10)]],
    constant uint& add_flag [[buffer(11)]],
    uint gid [[thread_position_in_grid]],
    uint gridSize [[threads_per_grid]])
{
    if (rows == 0u || cols == 0u || k == 0u) return;
    float upstream = grad_out[0] / float(rows);
    float scale = upstream * soft_weight_temp_sq;
    float qnan = as_type<float>(0x7fc00000u);
    ulong total = ulong(rows) * ulong(k);
    for (ulong i = ulong(gid); i < total; i += ulong(gridSize))
    {
        uint row = uint(i / ulong(k));
        ulong st = ulong(row) * 8ul;
        float maxS = row_stats[st];
        float logSumST = row_stats[st + 1ul];
        float mTeacher = row_stats[st + 3ul];
        float qTail = row_stats[st + 4ul];
        float logSTail = row_stats[st + 5ul];
        float g;
        if (aidn_kd_isnan(maxS) || aidn_kd_isnan(mTeacher) || aidn_kd_isnan(upstream))
        {
            g = qnan;
        }
        else
        {
            float tailTerm = (k < cols && mTeacher < 1.0f && qTail > 0.0f) ? (log(qTail) + 1.0f - logSTail) : 0.0f;
            float q = top_probs[i];
            int idx = top_indices[i];
            float topTerm = 0.0f;
            if (q > 0.0f && idx >= 0 && uint(idx) < cols)
            {
                float logP = (student_logits[ulong(row) * ulong(cols) + ulong(idx)] - maxS) * inv_temp - logSumST;
                topTerm = log(q) + 1.0f - logP;
            }
            g = scale * (topTerm - tailTerm);
        }
        if (add_flag != 0u) grad_top_probs[i] += g;
        else grad_top_probs[i] = g;
    }
}

kernel void kd_temp_softmax_topk_f32(
    device const float* logits [[buffer(0)]],
    device float* top_probs [[buffer(1)]],
    device int* top_indices [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& k [[buffer(5)]],
    constant float& inv_temp [[buffer(6)]],
    uint groupIdx [[threadgroup_position_in_grid]],
    uint numGroups [[threadgroups_per_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint blockSize [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    threadgroup float s_val[256];
    threadgroup int s_idx[256];

    if (rows == 0u || cols == 0u || k == 0u) return;
    float negInf = as_type<float>(0xff800000u);
    float qnan = as_type<float>(0x7fc00000u);

    for (uint row = groupIdx; row < rows; row += numGroups)
    {
        ulong baseIdx = ulong(row) * ulong(cols);
        float myVal[8];
        int myIdx[8];
        int myCount = 0;
        int myTotal = 0;
        float lmax = negInf;

        for (uint c = tid; c < cols; c += blockSize)
        {
            float v = logits[baseIdx + ulong(c)];
            int ci = int(c);
            lmax = aidn_kd_max(lmax, v);
            myTotal++;
            if (myCount < 8 || aidn_kd_topk_before(v, ci, myVal[7], myIdx[7]))
            {
                int pos = myCount;
                for (int j = 0; j < myCount; ++j)
                {
                    if (aidn_kd_topk_before(v, ci, myVal[j], myIdx[j])) { pos = j; break; }
                }
                if (pos < 8)
                {
                    int last = (myCount < 8) ? myCount : 7;
                    for (int m = last; m > pos; --m) { myVal[m] = myVal[m - 1]; myIdx[m] = myIdx[m - 1]; }
                    myVal[pos] = v;
                    myIdx[pos] = ci;
                    if (myCount < 8) myCount++;
                }
            }
        }

        float maxZ = aidn_kd_tg_reduce_max(lmax, sdata, tid, blockSize);
        float logSum;
        if (aidn_kd_nonfinite(maxZ))
        {
            logSum = qnan;
        }
        else
        {
            float lsum = 0.0f;
            for (uint c = tid; c < cols; c += blockSize)
            {
                lsum += exp((logits[baseIdx + ulong(c)] - maxZ) * inv_temp);
            }
            logSum = log(aidn_kd_tg_reduce_sum(lsum, sdata, tid, blockSize));
        }

        int head = 0;
        int popped = 0;
        ulong outBase = ulong(row) * ulong(k);

        for (uint step = 0u; step < k; ++step)
        {
            if (head < myCount)
            {
                s_val[tid] = myVal[head];
                s_idx[tid] = myIdx[head];
            }
            else
            {
                s_val[tid] = negInf;
                s_idx[tid] = -1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint st = blockSize >> 1u; st > 0u; st >>= 1u)
            {
                if (tid < st)
                {
                    float bv = s_val[tid + st];
                    int bi = s_idx[tid + st];
                    if (aidn_kd_topk_before(bv, bi, s_val[tid], s_idx[tid]))
                    {
                        s_val[tid] = bv;
                        s_idx[tid] = bi;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            float winVal = s_val[0];
            int winIdx = s_idx[0];
            if (tid == 0u)
            {
                top_indices[outBase + ulong(step)] = winIdx;
                top_probs[outBase + ulong(step)] = (aidn_kd_isnan(winVal) || aidn_kd_isnan(logSum))
                    ? qnan
                    : exp((winVal - maxZ) * inv_temp - logSum);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (head < myCount && myIdx[head] == winIdx)
            {
                head++;
                popped++;
                if (head == myCount && popped < myTotal)
                {
                    head = 0;
                    myCount = 0;
                    for (uint c = tid; c < cols; c += blockSize)
                    {
                        float v = logits[baseIdx + ulong(c)];
                        int ci = int(c);
                        if (!aidn_kd_topk_before(winVal, winIdx, v, ci)) continue;
                        if (myCount < 8 || aidn_kd_topk_before(v, ci, myVal[7], myIdx[7]))
                        {
                            int pos = myCount;
                            for (int j = 0; j < myCount; ++j)
                            {
                                if (aidn_kd_topk_before(v, ci, myVal[j], myIdx[j])) { pos = j; break; }
                            }
                            if (pos < 8)
                            {
                                int last = (myCount < 8) ? myCount : 7;
                                for (int m = last; m > pos; --m) { myVal[m] = myVal[m - 1]; myIdx[m] = myIdx[m - 1]; }
                                myVal[pos] = v;
                                myIdx[pos] = ci;
                                if (myCount < 8) myCount++;
                            }
                        }
                    }
                }
            }
        }
    }
}
" + TailLogSumExpKernels.MetalSource;

    private struct MetalKdEncoderScope : IDisposable
    {
        private readonly MetalCommandQueue _queue;
        private readonly IntPtr _commandBuffer;
        private readonly IntPtr _encoder;
        private bool _completed;

        public MetalKdEncoderScope(MetalCommandQueue queue)
        {
            _queue = queue;
            _completed = false;
            _commandBuffer = queue.CreateCommandBuffer();
            if (_commandBuffer == IntPtr.Zero)
                throw new InvalidOperationException("Failed to create Metal command buffer for knowledge distillation.");

            _encoder = queue.CreateComputeEncoder(_commandBuffer);
            if (_encoder == IntPtr.Zero)
            {
                queue.ReturnCommandBuffer(_commandBuffer);
                throw new InvalidOperationException("Failed to create Metal compute encoder for knowledge distillation.");
            }
        }

        public void SetPipelineState(IntPtr pipelineState) => MetalCommandQueue.SetPipelineState(_encoder, pipelineState);

        public void SetBuffer(MetalGpuBuffer buffer, int index)
            => MetalCommandQueue.SetBuffer(_encoder, buffer.Handle, (ulong)buffer.ByteOffset, (ulong)index);

        public void SetBytes<T>(T data, int index) where T : unmanaged
            => MetalCommandQueue.SetBytes(_encoder, data, (ulong)index);

        public void DispatchThreadgroups(MTLSize threadgroups, MTLSize threadsPerGroup)
            => MetalCommandQueue.DispatchThreadgroups(_encoder, threadgroups, threadsPerGroup);

        public void Complete() => _completed = true;

        public void Dispose()
        {
            if (_encoder != IntPtr.Zero)
            {
                MetalCommandQueue.EndEncoding(_encoder);
            }
            if (_completed && _commandBuffer != IntPtr.Zero)
            {
                MetalCommandQueue.Commit(_commandBuffer);
                MetalCommandQueue.WaitUntilCompleted(_commandBuffer);
            }
            if (_commandBuffer != IntPtr.Zero)
            {
                _queue.ReturnCommandBuffer(_commandBuffer);
            }
        }
    }

    private MetalPipelineState GetKnowledgeDistillationPipeline(string kernelName)
    {
        MetalPipelineState pipeline = _shaderLibrary.GetOrCreatePipelineState(
            KnowledgeDistillationLibraryName, MslKnowledgeDistillationSource, kernelName);
        GpuKernelDiagnostics.RegisterKernelName(pipeline.Handle, kernelName);
        return pipeline;
    }

    private static ulong ComputeMetalKdThreadgroups(int rows)
        => (ulong)Math.Min(4096, Math.Max(1, rows));

    private static bool IsInvalidMetalTemperature(float temperature)
        => float.IsNaN(temperature) || temperature <= 0f || float.IsInfinity(temperature);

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
        float alpha,
        int componentOffset,
        IGpuBuffer? inlineAccumulator)
    {
        if (!IsAvailable || rows <= 0 || cols <= 0 || IsInvalidMetalTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;

        long total = (long)rows * cols;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows, nameof(rowStats));
        if (componentOffset < 0 || (componentOffset > 0 && componentOffset < (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows))
            return false;
        if (componentOffset > 0)
            GpuBufferCapacity.Require(rowStats, (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        var mbS = AsMetalGeneratedBuffer(studentLogits, nameof(studentLogits));
        var mbT = AsMetalGeneratedBuffer(teacherLogits, nameof(teacherLogits));
        var mbStats = AsMetalGeneratedBuffer(rowStats, nameof(rowStats));
        var mbLoss = AsMetalGeneratedBuffer(lossOut, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        var reducePipe = GetKnowledgeDistillationPipeline("kd_reduce_loss_strided_f32");
        if (!TrySelectRowReductionGroupSize(reducePipe, out int reduceGroupSize))
            return false;

        ulong groups = ComputeMetalKdThreadgroups(rows);
        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            var mbIdx = AsMetalGeneratedBuffer(trueTargetIndices, nameof(trueTargetIndices));
            var fwdPipe = GetKnowledgeDistillationPipeline("kd_full_fwd_index_f32");
            if (!TrySelectRowReductionGroupSize(fwdPipe, out int groupSize))
                return false;

            using var encoder = new MetalKdEncoderScope(_commandQueue);
            encoder.SetPipelineState(fwdPipe.Handle);
            encoder.SetBuffer(mbS, 0);
            encoder.SetBuffer(mbT, 1);
            encoder.SetBuffer(mbIdx, 2);
            encoder.SetBuffer(mbStats, 3);
            encoder.SetBytes((uint)rows, 4);
            encoder.SetBytes((uint)cols, 5);
            encoder.SetBytes(invTemp, 6);
            encoder.SetBytes(tempSq, 7);
            encoder.SetBytes(effAlpha, 8);
            encoder.SetBytes(softWeight, 9);
            encoder.SetBytes((uint)componentOffset, 10);
            encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)groupSize, 1, 1));

            encoder.SetPipelineState(reducePipe.Handle);
            encoder.SetBuffer(mbStats, 0);
            encoder.SetBuffer(mbLoss, 1);
            encoder.SetBytes((uint)rows, 2);
            encoder.SetBytes((uint)KnowledgeDistillationKernelLimits.FullRowStatsStride, 3);
            encoder.SetBytes((uint)KnowledgeDistillationKernelLimits.FullRowLossSlot, 4);
            encoder.DispatchThreadgroups(new MTLSize(1, 1, 1), new MTLSize((ulong)reduceGroupSize, 1, 1));
            if (inlineAccumulator is not null && !TryEncodeKdComponentSums(encoder, mbStats, inlineAccumulator, rows, componentOffset))
                return false;
            encoder.Complete();
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        var mbDense = hasLabels && trueTargets is not null
            ? AsMetalGeneratedBuffer(trueTargets, nameof(trueTargets))
            : mbS;
        var densePipe = GetKnowledgeDistillationPipeline("kd_full_fwd_dense_f32");
        if (!TrySelectRowReductionGroupSize(densePipe, out int denseGroupSize))
            return false;

        using (var encoder = new MetalKdEncoderScope(_commandQueue))
        {
            encoder.SetPipelineState(densePipe.Handle);
            encoder.SetBuffer(mbS, 0);
            encoder.SetBuffer(mbT, 1);
            encoder.SetBuffer(mbDense, 2);
            encoder.SetBuffer(mbStats, 3);
            encoder.SetBytes((uint)rows, 4);
            encoder.SetBytes((uint)cols, 5);
            encoder.SetBytes(invTemp, 6);
            encoder.SetBytes(tempSq, 7);
            encoder.SetBytes(effAlpha, 8);
            encoder.SetBytes(softWeight, 9);
            encoder.SetBytes(hasLabels ? 1u : 0u, 10);
            encoder.SetBytes((uint)componentOffset, 11);
            encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)denseGroupSize, 1, 1));

            encoder.SetPipelineState(reducePipe.Handle);
            encoder.SetBuffer(mbStats, 0);
            encoder.SetBuffer(mbLoss, 1);
            encoder.SetBytes((uint)rows, 2);
            encoder.SetBytes((uint)KnowledgeDistillationKernelLimits.FullRowStatsStride, 3);
            encoder.SetBytes((uint)KnowledgeDistillationKernelLimits.FullRowLossSlot, 4);
            encoder.DispatchThreadgroups(new MTLSize(1, 1, 1), new MTLSize((ulong)reduceGroupSize, 1, 1));
            if (inlineAccumulator is not null && !TryEncodeKdComponentSums(encoder, mbStats, inlineAccumulator, rows, componentOffset))
                return false;
            encoder.Complete();
        }
        return true;
    }

    bool IKnowledgeDistillationBackend.TryAccumulateDistillationComponents(
        IGpuBuffer rowStats,
        int componentOffset,
        int rows,
        IGpuBuffer accumulator)
        => false; // The engine submits resident Metal accumulation with the forward pass.

    private bool TryEncodeKdComponentSums(
        MetalKdEncoderScope encoder, MetalGpuBuffer mbStats, IGpuBuffer accumulator, int rows, int componentOffset)
    {
        GpuBufferCapacity.Require(accumulator, KnowledgeDistillationKernelLimits.ComponentStride, nameof(accumulator));
        var mbAcc = AsMetalGeneratedBuffer(accumulator, nameof(accumulator));
        var pipe = GetKnowledgeDistillationPipeline("kd_accumulate_components_f32");
        if (!TrySelectRowReductionGroupSize(pipe, out int groupSize))
            return false;

        encoder.SetPipelineState(pipe.Handle);
        encoder.SetBuffer(mbStats, 0);
        encoder.SetBuffer(mbAcc, 1);
        encoder.SetBytes((uint)rows, 2);
        encoder.SetBytes((uint)componentOffset, 3);
        encoder.DispatchThreadgroups(new MTLSize(1, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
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
        if (!IsAvailable || rows <= 0 || cols <= 0 || IsInvalidMetalTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
            return false;

        long total = (long)rows * cols;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherLogits, total, nameof(teacherLogits));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.FullRowStatsStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        var mbS = AsMetalGeneratedBuffer(studentLogits, nameof(studentLogits));
        var mbT = AsMetalGeneratedBuffer(teacherLogits, nameof(teacherLogits));
        var mbStats = AsMetalGeneratedBuffer(rowStats, nameof(rowStats));
        var mbGradOut = AsMetalGeneratedBuffer(gradOutput, nameof(gradOutput));
        var mbGradStudent = AsMetalGeneratedBuffer(gradStudentLogits, nameof(gradStudentLogits));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        uint addFlag = add ? 1u : 0u;
        ulong groups = ComputeMetalKdThreadgroups(rows);

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            var mbIdx = AsMetalGeneratedBuffer(trueTargetIndices, nameof(trueTargetIndices));
            var bwdPipe = GetKnowledgeDistillationPipeline("kd_full_bwd_index_f32");
            if (!TrySelectRowReductionGroupSize(bwdPipe, out int groupSize))
                return false;

            using var encoder = new MetalKdEncoderScope(_commandQueue);
            encoder.SetPipelineState(bwdPipe.Handle);
            encoder.SetBuffer(mbS, 0);
            encoder.SetBuffer(mbT, 1);
            encoder.SetBuffer(mbIdx, 2);
            encoder.SetBuffer(mbStats, 3);
            encoder.SetBuffer(mbGradOut, 4);
            encoder.SetBuffer(mbGradStudent, 5);
            encoder.SetBytes((uint)rows, 6);
            encoder.SetBytes((uint)cols, 7);
            encoder.SetBytes(temperature, 8);
            encoder.SetBytes(invTemp, 9);
            encoder.SetBytes(effAlpha, 10);
            encoder.SetBytes(softWeight, 11);
            encoder.SetBytes(addFlag, 12);
            encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
            encoder.Complete();
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        var mbDense = hasLabels && trueTargets is not null
            ? AsMetalGeneratedBuffer(trueTargets, nameof(trueTargets))
            : mbS;
        var densePipe = GetKnowledgeDistillationPipeline("kd_full_bwd_dense_f32");
        if (!TrySelectRowReductionGroupSize(densePipe, out int denseGroupSize))
            return false;

        using (var encoder = new MetalKdEncoderScope(_commandQueue))
        {
            encoder.SetPipelineState(densePipe.Handle);
            encoder.SetBuffer(mbS, 0);
            encoder.SetBuffer(mbT, 1);
            encoder.SetBuffer(mbDense, 2);
            encoder.SetBuffer(mbStats, 3);
            encoder.SetBuffer(mbGradOut, 4);
            encoder.SetBuffer(mbGradStudent, 5);
            encoder.SetBytes((uint)rows, 6);
            encoder.SetBytes((uint)cols, 7);
            encoder.SetBytes(temperature, 8);
            encoder.SetBytes(invTemp, 9);
            encoder.SetBytes(effAlpha, 10);
            encoder.SetBytes(softWeight, 11);
            encoder.SetBytes(hasLabels ? 1u : 0u, 12);
            encoder.SetBytes(addFlag, 13);
            encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)denseGroupSize, 1, 1));
            encoder.Complete();
        }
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
        float alpha,
        int componentOffset,
        IGpuBuffer? inlineAccumulator)
    {
        if (!IsAvailable || rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || IsInvalidMetalTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows, nameof(rowStats));
        if (componentOffset < 0 || (componentOffset > 0 && componentOffset < (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows))
            return false;
        if (componentOffset > 0)
            GpuBufferCapacity.Require(rowStats, (long)componentOffset + (long)KnowledgeDistillationKernelLimits.ComponentStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(lossOut, 1, nameof(lossOut));

        var mbS = AsMetalGeneratedBuffer(studentLogits, nameof(studentLogits));
        var mbQ = AsMetalGeneratedBuffer(teacherTopProbs, nameof(teacherTopProbs));
        var mbTopIdx = AsMetalGeneratedBuffer(teacherTopIndices, nameof(teacherTopIndices));
        var mbStats = AsMetalGeneratedBuffer(rowStats, nameof(rowStats));
        var mbLoss = AsMetalGeneratedBuffer(lossOut, nameof(lossOut));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float tempSq = temperature * temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;

        var reducePipe = GetKnowledgeDistillationPipeline("kd_reduce_loss_strided_f32");
        if (!TrySelectRowReductionGroupSize(reducePipe, out int reduceGroupSize))
            return false;

        ulong groups = ComputeMetalKdThreadgroups(rows);
        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            var mbTgtIdx = AsMetalGeneratedBuffer(trueTargetIndices, nameof(trueTargetIndices));
            var fwdPipe = GetKnowledgeDistillationPipeline("kd_sparse_fwd_index_f32");
            if (!TrySelectRowReductionGroupSize(fwdPipe, out int groupSize))
                return false;

            using var encoder = new MetalKdEncoderScope(_commandQueue);
            encoder.SetPipelineState(fwdPipe.Handle);
            encoder.SetBuffer(mbS, 0);
            encoder.SetBuffer(mbQ, 1);
            encoder.SetBuffer(mbTopIdx, 2);
            encoder.SetBuffer(mbTgtIdx, 3);
            encoder.SetBuffer(mbStats, 4);
            encoder.SetBytes((uint)rows, 5);
            encoder.SetBytes((uint)cols, 6);
            encoder.SetBytes((uint)k, 7);
            encoder.SetBytes(invTemp, 8);
            encoder.SetBytes(tempSq, 9);
            encoder.SetBytes(effAlpha, 10);
            encoder.SetBytes(softWeight, 11);
            encoder.SetBytes((uint)componentOffset, 12);
            encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)groupSize, 1, 1));

            encoder.SetPipelineState(reducePipe.Handle);
            encoder.SetBuffer(mbStats, 0);
            encoder.SetBuffer(mbLoss, 1);
            encoder.SetBytes((uint)rows, 2);
            encoder.SetBytes((uint)KnowledgeDistillationKernelLimits.SparseRowStatsStride, 3);
            encoder.SetBytes((uint)KnowledgeDistillationKernelLimits.SparseRowLossSlot, 4);
            encoder.DispatchThreadgroups(new MTLSize(1, 1, 1), new MTLSize((ulong)reduceGroupSize, 1, 1));
            if (inlineAccumulator is not null && !TryEncodeKdComponentSums(encoder, mbStats, inlineAccumulator, rows, componentOffset))
                return false;
            encoder.Complete();
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        var mbDense = hasLabels && trueTargets is not null
            ? AsMetalGeneratedBuffer(trueTargets, nameof(trueTargets))
            : mbS;
        var densePipe = GetKnowledgeDistillationPipeline("kd_sparse_fwd_dense_f32");
        if (!TrySelectRowReductionGroupSize(densePipe, out int denseGroupSize))
            return false;

        using (var encoder = new MetalKdEncoderScope(_commandQueue))
        {
            encoder.SetPipelineState(densePipe.Handle);
            encoder.SetBuffer(mbS, 0);
            encoder.SetBuffer(mbQ, 1);
            encoder.SetBuffer(mbTopIdx, 2);
            encoder.SetBuffer(mbDense, 3);
            encoder.SetBuffer(mbStats, 4);
            encoder.SetBytes((uint)rows, 5);
            encoder.SetBytes((uint)cols, 6);
            encoder.SetBytes((uint)k, 7);
            encoder.SetBytes(invTemp, 8);
            encoder.SetBytes(tempSq, 9);
            encoder.SetBytes(effAlpha, 10);
            encoder.SetBytes(softWeight, 11);
            encoder.SetBytes(hasLabels ? 1u : 0u, 12);
            encoder.SetBytes((uint)componentOffset, 13);
            encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)denseGroupSize, 1, 1));

            encoder.SetPipelineState(reducePipe.Handle);
            encoder.SetBuffer(mbStats, 0);
            encoder.SetBuffer(mbLoss, 1);
            encoder.SetBytes((uint)rows, 2);
            encoder.SetBytes((uint)KnowledgeDistillationKernelLimits.SparseRowStatsStride, 3);
            encoder.SetBytes((uint)KnowledgeDistillationKernelLimits.SparseRowLossSlot, 4);
            encoder.DispatchThreadgroups(new MTLSize(1, 1, 1), new MTLSize((ulong)reduceGroupSize, 1, 1));
            if (inlineAccumulator is not null && !TryEncodeKdComponentSums(encoder, mbStats, inlineAccumulator, rows, componentOffset))
                return false;
            encoder.Complete();
        }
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
        if (!IsAvailable || rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || IsInvalidMetalTemperature(temperature) || (trueTargets is not null && trueTargetIndices is not null))
        {
            return false;
        }

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradStudentLogits, total, nameof(gradStudentLogits));

        var mbS = AsMetalGeneratedBuffer(studentLogits, nameof(studentLogits));
        var mbQ = AsMetalGeneratedBuffer(teacherTopProbs, nameof(teacherTopProbs));
        var mbTopIdx = AsMetalGeneratedBuffer(teacherTopIndices, nameof(teacherTopIndices));
        var mbStats = AsMetalGeneratedBuffer(rowStats, nameof(rowStats));
        var mbGradOut = AsMetalGeneratedBuffer(gradOutput, nameof(gradOutput));
        var mbGradStudent = AsMetalGeneratedBuffer(gradStudentLogits, nameof(gradStudentLogits));

        bool hasLabels = alpha > 0f && (trueTargets is not null || trueTargetIndices is not null);
        float invTemp = 1f / temperature;
        float effAlpha = hasLabels ? alpha : 0f;
        float softWeight = hasLabels ? (1f - alpha) : 1f;
        uint addFlag = add ? 1u : 0u;
        ulong groups = ComputeMetalKdThreadgroups(rows);

        if (hasLabels && trueTargetIndices is not null)
        {
            GpuBufferCapacity.Require(trueTargetIndices, rows, nameof(trueTargetIndices));
            var mbTgtIdx = AsMetalGeneratedBuffer(trueTargetIndices, nameof(trueTargetIndices));
            var bwdPipe = GetKnowledgeDistillationPipeline("kd_sparse_bwd_index_f32");
            if (!TrySelectRowReductionGroupSize(bwdPipe, out int groupSize))
                return false;

            using var encoder = new MetalKdEncoderScope(_commandQueue);
            encoder.SetPipelineState(bwdPipe.Handle);
            encoder.SetBuffer(mbS, 0);
            encoder.SetBuffer(mbQ, 1);
            encoder.SetBuffer(mbTopIdx, 2);
            encoder.SetBuffer(mbTgtIdx, 3);
            encoder.SetBuffer(mbStats, 4);
            encoder.SetBuffer(mbGradOut, 5);
            encoder.SetBuffer(mbGradStudent, 6);
            encoder.SetBytes((uint)rows, 7);
            encoder.SetBytes((uint)cols, 8);
            encoder.SetBytes((uint)k, 9);
            encoder.SetBytes(temperature, 10);
            encoder.SetBytes(invTemp, 11);
            encoder.SetBytes(effAlpha, 12);
            encoder.SetBytes(softWeight, 13);
            encoder.SetBytes(addFlag, 14);
            encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
            encoder.Complete();
            return true;
        }

        if (hasLabels && trueTargets is not null)
            GpuBufferCapacity.Require(trueTargets, total, nameof(trueTargets));
        var mbDense = hasLabels && trueTargets is not null
            ? AsMetalGeneratedBuffer(trueTargets, nameof(trueTargets))
            : mbS;
        var densePipe = GetKnowledgeDistillationPipeline("kd_sparse_bwd_dense_f32");
        if (!TrySelectRowReductionGroupSize(densePipe, out int denseGroupSize))
            return false;

        using (var encoder = new MetalKdEncoderScope(_commandQueue))
        {
            encoder.SetPipelineState(densePipe.Handle);
            encoder.SetBuffer(mbS, 0);
            encoder.SetBuffer(mbQ, 1);
            encoder.SetBuffer(mbTopIdx, 2);
            encoder.SetBuffer(mbDense, 3);
            encoder.SetBuffer(mbStats, 4);
            encoder.SetBuffer(mbGradOut, 5);
            encoder.SetBuffer(mbGradStudent, 6);
            encoder.SetBytes((uint)rows, 7);
            encoder.SetBytes((uint)cols, 8);
            encoder.SetBytes((uint)k, 9);
            encoder.SetBytes(temperature, 10);
            encoder.SetBytes(invTemp, 11);
            encoder.SetBytes(effAlpha, 12);
            encoder.SetBytes(softWeight, 13);
            encoder.SetBytes(hasLabels ? 1u : 0u, 14);
            encoder.SetBytes(addFlag, 15);
            encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)denseGroupSize, 1, 1));
            encoder.Complete();
        }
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
        if (!IsAvailable || rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK || IsInvalidMetalTemperature(temperature))
            return false;

        GpuBufferCapacity.Require(logits, (long)rows * cols, nameof(logits));
        GpuBufferCapacity.Require(topProbs, (long)rows * k, nameof(topProbs));
        GpuBufferCapacity.Require(topIndices, (long)rows * k, nameof(topIndices));

        var mbLogits = AsMetalGeneratedBuffer(logits, nameof(logits));
        var mbProbs = AsMetalGeneratedBuffer(topProbs, nameof(topProbs));
        var mbIndices = AsMetalGeneratedBuffer(topIndices, nameof(topIndices));
        var pipe = GetKnowledgeDistillationPipeline("kd_temp_softmax_topk_f32");
        if (!TrySelectRowReductionGroupSize(pipe, out int groupSize))
            return false;

        ulong groups = ComputeMetalKdThreadgroups(rows);
        using var encoder = new MetalKdEncoderScope(_commandQueue);
        encoder.SetPipelineState(pipe.Handle);
        encoder.SetBuffer(mbLogits, 0);
        encoder.SetBuffer(mbProbs, 1);
        encoder.SetBuffer(mbIndices, 2);
        encoder.SetBytes((uint)rows, 3);
        encoder.SetBytes((uint)cols, 4);
        encoder.SetBytes((uint)k, 5);
        encoder.SetBytes(1f / temperature, 6);
        encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
        encoder.Complete();
        return true;
    }

    /// <inheritdoc/>
    bool ISparseDistillationTeacherGradientBackend.TrySparseTopKDistillationTeacherGradient(
        IGpuBuffer studentLogits,
        IGpuBuffer teacherTopProbs,
        IGpuBuffer teacherTopIndices,
        IGpuBuffer rowStats,
        IGpuBuffer gradOutput,
        IGpuBuffer gradTeacherTopProbs,
        int rows,
        int cols,
        int k,
        float temperature,
        float softWeight,
        bool add)
    {
        if (!IsAvailable)
            return false;
        if (rows <= 0 || cols <= 0 || k <= 0 || k > cols || k > KnowledgeDistillationKernelLimits.MaxFusedTopK
            || IsInvalidMetalTemperature(temperature) || float.IsNaN(softWeight) || float.IsInfinity(softWeight))
        {
            return false;
        }

        long total = (long)rows * cols;
        long topTotal = (long)rows * k;
        GpuBufferCapacity.Require(studentLogits, total, nameof(studentLogits));
        GpuBufferCapacity.Require(teacherTopProbs, topTotal, nameof(teacherTopProbs));
        GpuBufferCapacity.Require(teacherTopIndices, topTotal, nameof(teacherTopIndices));
        GpuBufferCapacity.Require(rowStats, (long)KnowledgeDistillationKernelLimits.SparseRowStatsStride * rows, nameof(rowStats));
        GpuBufferCapacity.Require(gradOutput, 1, nameof(gradOutput));
        GpuBufferCapacity.Require(gradTeacherTopProbs, topTotal, nameof(gradTeacherTopProbs));

        var mbS = AsMetalGeneratedBuffer(studentLogits, nameof(studentLogits));
        var mbQ = AsMetalGeneratedBuffer(teacherTopProbs, nameof(teacherTopProbs));
        var mbTopIdx = AsMetalGeneratedBuffer(teacherTopIndices, nameof(teacherTopIndices));
        var mbStats = AsMetalGeneratedBuffer(rowStats, nameof(rowStats));
        var mbGradOut = AsMetalGeneratedBuffer(gradOutput, nameof(gradOutput));
        var mbGradQ = AsMetalGeneratedBuffer(gradTeacherTopProbs, nameof(gradTeacherTopProbs));
        var pipe = GetKnowledgeDistillationPipeline("kd_sparse_bwd_teacher_f32");
        if (!TrySelectRowReductionGroupSize(pipe, out int groupSize))
            return false;

        ulong groups = (ulong)Math.Min(4096L, Math.Max(1L, (topTotal + groupSize - 1L) / groupSize));
        using var encoder = new MetalKdEncoderScope(_commandQueue);
        encoder.SetPipelineState(pipe.Handle);
        encoder.SetBuffer(mbS, 0);
        encoder.SetBuffer(mbQ, 1);
        encoder.SetBuffer(mbTopIdx, 2);
        encoder.SetBuffer(mbStats, 3);
        encoder.SetBuffer(mbGradOut, 4);
        encoder.SetBuffer(mbGradQ, 5);
        encoder.SetBytes((uint)rows, 6);
        encoder.SetBytes((uint)cols, 7);
        encoder.SetBytes((uint)k, 8);
        encoder.SetBytes(1f / temperature, 9);
        encoder.SetBytes(softWeight * temperature * temperature, 10);
        encoder.SetBytes(add ? 1u : 0u, 11);
        encoder.DispatchThreadgroups(new MTLSize(groups, 1, 1), new MTLSize((ulong)groupSize, 1, 1));
        encoder.Complete();
        return true;
    }
}
